/-
  Paper6ZadorProofs.lean
  ======================
  Complete 100% pure-kernel Lean 4.36 proofs of all 15 frozen theorems in
  `Paper6ZadorSpec.lean` for Paper #6 (`research/06-barnes-wall-tower-and-64d-zador-wall/`):
    - Group 1 (Theorem 2, 5 theorems): All-m Barnes–Wall pair spectrum, 7-design closure,
      uniqueness & norm-40 divisibility obstruction, (R_32, R_48) cross-shell & B_H
      harmonic 7-design collapse, and modular form rings M_{32}^+(Gamma_0(2)) &
      M_{32}^{(3,+)}(Gamma_0(3)).
    - Group 2 (Theorem 3, 6 theorems): Sound 128-bit outward-rounded integer interval
      engine, Bernstein/Prékopa–Leindler calculus, probability-space Dawson–Sankoff /
      Chung–Erdős / 2-variable Boros–Prékopa bounds, and zero-MC lower bounds for
      BW_64, BW_128 (both unconditional monotone and Prékopa–Leindler + phase transition),
      N_64^(2), and Ne_64 (incl. sub-Poisson E_1 < 1).
    - Group 3 (Theorem 4, 4 theorems): Universal BW tower determinant, 64/64 BW_64
      generator columns in Lambda_6, Z_4-Preparata Hensel lift & Minkowski collapse
      32 -> 8, eBCH[64,51,6] exact dual enumeration & ratio 31/15, eBCH[64,16,24]
      density ratio 3^32 / 2^45 > 52, and Nebe's Ne_64 Gram matrix certificates.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Paper6ZadorDefs
import Paper6ZadorInterval

open scoped BigOperators Matrix
open Paper6Zador

/-! ### Helper: Fast Entry Evaluator for `bwGen` (Shared by Theorems 4 and 12) -/

private lemma bwSplitEquiv_symm_lt (k : ℕ) (x : Fin (2 ^ (k + 2))) (hx : x.val < 2 ^ (k + 1)) :
    (bwSplitEquiv k).symm x = Sum.inl ⟨x.val, hx⟩ := by
  rw [Equiv.symm_apply_eq]
  apply Fin.ext
  simp [bwSplitEquiv]

private lemma bwSplitEquiv_symm_ge (k : ℕ) (x : Fin (2 ^ (k + 2))) (hx : 2 ^ (k + 1) ≤ x.val) :
    (bwSplitEquiv k).symm x =
      Sum.inr ⟨x.val - 2 ^ (k + 1), by
        have := x.isLt
        have h2 : 2 ^ (k + 2) = 2 ^ (k + 1) + 2 ^ (k + 1) := by rw [pow_succ, mul_two]
        omega⟩ := by
  rw [Equiv.symm_apply_eq]
  apply Fin.ext
  simp only [bwSplitEquiv, Equiv.trans_apply, finSumFinEquiv_apply_right, finCongr_apply,
    Fin.val_cast, Fin.val_natAdd]
  omega

private lemma bwJ2Diag_apply (k : ℕ) (r c : Fin (2 ^ (k + 1))) :
    bwJ2Diag k r c =
      if r.val / 2 = c.val / 2 then
        bwJ2Block ⟨r.val % 2, Nat.mod_lt _ (by omega)⟩ ⟨c.val % 2, Nat.mod_lt _ (by omega)⟩
      else 0 := by
  induction k with
  | zero =>
    have hr : r.val < 2 := r.isLt
    have hc : c.val < 2 := c.isLt
    have hdiv : r.val / 2 = c.val / 2 := by omega
    simp only [bwJ2Diag, hdiv, ↓reduceIte]
    congr 1 <;> apply Fin.ext <;> simp [Nat.mod_eq_of_lt, hr, hc]
  | succ k ih =>
    unfold bwJ2Diag
    rw [Matrix.reindex_apply, Matrix.submatrix_apply]
    have hpow : 2 ^ (k + 2) = 2 ^ (k + 1) + 2 ^ (k + 1) := by rw [pow_succ, mul_two]
    have heven : 2 ∣ 2 ^ (k + 1) := dvd_pow_self 2 (by omega)
    by_cases hr : r.val < 2 ^ (k + 1) <;> by_cases hc : c.val < 2 ^ (k + 1)
    · rw [bwSplitEquiv_symm_lt k r hr, bwSplitEquiv_symm_lt k c hc, Matrix.fromBlocks_apply₁₁]
      exact ih ⟨r.val, hr⟩ ⟨c.val, hc⟩
    · have hc' : 2 ^ (k + 1) ≤ c.val := by omega
      rw [bwSplitEquiv_symm_lt k r hr, bwSplitEquiv_symm_ge k c hc', Matrix.fromBlocks_apply₁₂,
        Matrix.zero_apply]
      have hne : r.val / 2 ≠ c.val / 2 := by
        rcases heven with ⟨q, hq⟩; omega
      simp [hne]
    · have hr' : 2 ^ (k + 1) ≤ r.val := by omega
      rw [bwSplitEquiv_symm_ge k r hr', bwSplitEquiv_symm_lt k c hc, Matrix.fromBlocks_apply₂₁,
        Matrix.zero_apply]
      have hne : r.val / 2 ≠ c.val / 2 := by
        rcases heven with ⟨q, hq⟩; omega
      simp [hne]
    · have hr' : 2 ^ (k + 1) ≤ r.val := by omega
      have hc' : 2 ^ (k + 1) ≤ c.val := by omega
      rw [bwSplitEquiv_symm_ge k r hr', bwSplitEquiv_symm_ge k c hc', Matrix.fromBlocks_apply₂₂]
      rw [ih ⟨r.val - 2 ^ (k + 1), by omega⟩ ⟨c.val - 2 ^ (k + 1), by omega⟩]
      rcases heven with ⟨q, hq⟩
      have hdiv_iff : (r.val - 2 ^ (k + 1)) / 2 = (c.val - 2 ^ (k + 1)) / 2 ↔ r.val / 2 = c.val / 2 := by
        omega
      have hmodr : (r.val - 2 ^ (k + 1)) % 2 = r.val % 2 := by omega
      have hmodc : (c.val - 2 ^ (k + 1)) % 2 = c.val % 2 := by omega
      by_cases hdiv : r.val / 2 = c.val / 2
      · simp only [hdiv_iff.mpr hdiv, hdiv, ↓reduceIte]
        congr 1 <;> apply Fin.ext <;> simp [hmodr, hmodc]
      · simp [hdiv_iff.not.mpr hdiv, hdiv]

private lemma bwJ2Diag_mul_apply (k : ℕ) (M : Matrix (Fin (2 ^ (k + 1))) (Fin (2 ^ (k + 1))) ℤ)
    (r c : Fin (2 ^ (k + 1))) :
    let r0 := 2 * (r.val / 2)
    let hr0 : r0 < 2 ^ (k + 1) := by have := r.isLt; omega
    let hr1 : r0 + 1 < 2 ^ (k + 1) := by
      have := r.isLt
      have hev : 2 ∣ 2 ^ (k + 1) := dvd_pow_self 2 (by omega)
      rcases hev with ⟨q, hq⟩; omega
    (bwJ2Diag k * M) r c =
      if r.val % 2 == 0 then M ⟨r0, hr0⟩ c - M ⟨r0 + 1, hr1⟩ c
      else M ⟨r0, hr0⟩ c + M ⟨r0 + 1, hr1⟩ c := by
  intro r0 hr0 hr1
  rw [Matrix.mul_apply]
  let t0 : Fin (2 ^ (k + 1)) := ⟨r0, hr0⟩
  let t1 : Fin (2 ^ (k + 1)) := ⟨r0 + 1, hr1⟩
  have hne : t0 ≠ t1 := by intro h; have := congr_arg Fin.val h; dsimp [t0, t1] at this; omega
  have hsum : ∑ t : Fin (2 ^ (k + 1)), bwJ2Diag k r t * M t c =
      bwJ2Diag k r t0 * M t0 c + bwJ2Diag k r t1 * M t1 c := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ t0)]
    have ht1_mem : t1 ∈ Finset.univ.erase t0 := Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ t1⟩
    rw [← Finset.add_sum_erase _ _ ht1_mem]
    have hrest : ∑ t ∈ (Finset.univ.erase t0).erase t1, bwJ2Diag k r t * M t c = 0 := by
      refine Finset.sum_eq_zero fun t ht => ?_
      have ht1 : t ≠ t1 := (Finset.mem_erase.mp ht).1
      have ht0 : t ≠ t0 := (Finset.mem_erase.mp (Finset.mem_erase.mp ht).2).1
      rw [bwJ2Diag_apply]
      have hdiv : r.val / 2 ≠ t.val / 2 := by
        intro heq
        have hval : t.val = r0 ∨ t.val = r0 + 1 := by dsimp [r0]; omega
        rcases hval with h0 | h1
        · exact ht0 (Fin.ext h0)
        · exact ht1 (Fin.ext h1)
      simp [hdiv]
    rw [hrest, add_zero]
  rw [hsum, bwJ2Diag_apply, bwJ2Diag_apply]
  have hd0 : r.val / 2 = t0.val / 2 := by dsimp [t0, r0]; omega
  have hd1 : r.val / 2 = t1.val / 2 := by dsimp [t1, r0]; omega
  have hm0 : t0.val % 2 = 0 := by dsimp [t0, r0]; omega
  have hm1 : t1.val % 2 = 1 := by dsimp [t1, r0]; omega
  have ht0f : (⟨t0.val % 2, Nat.mod_lt _ (by omega)⟩ : Fin 2) = 0 := Fin.ext hm0
  have ht1f : (⟨t1.val % 2, Nat.mod_lt _ (by omega)⟩ : Fin 2) = 1 := Fin.ext hm1
  have h00 : bwJ2Block 0 0 = 1 := rfl
  have h01 : bwJ2Block 0 1 = -1 := rfl
  have h10 : bwJ2Block 1 0 = 1 := rfl
  have h11 : bwJ2Block 1 1 = 1 := rfl
  simp only [← hd0, ← hd1, ↓reduceIte]
  rcases (show r.val % 2 = 0 ∨ r.val % 2 = 1 by omega) with hrm | hrm
  · have hrf : (⟨r.val % 2, Nat.mod_lt _ (by omega)⟩ : Fin 2) = 0 := Fin.ext hrm
    rw [hrf, ht0f, ht1f, h00, h01]
    simp only [hrm, beq_self_eq_true, ↓reduceIte]
    dsimp only [t0, t1]; ring
  · have hrf : (⟨r.val % 2, Nat.mod_lt _ (by omega)⟩ : Fin 2) = 1 := Fin.ext hrm
    have hbf : (r.val % 2 == 0) = false := beq_false_of_ne (by omega)
    rw [hrf, ht0f, ht1f, h10, h11]
    simp only [hbf, Bool.false_eq_true, ↓reduceIte]
    dsimp only [t0, t1]; ring

private def bwGenFast : ℕ → ℕ → ℕ → ℤ
  | 0, r, c => if r == c then 1 else 0
  | k + 1, r, c =>
    let h := 2 ^ (k + 1)
    if r < h then
      if c < h then
        let r0 := 2 * (r / 2)
        if r % 2 == 0 then bwGenFast k r0 c - bwGenFast k (r0 + 1) c
        else bwGenFast k r0 c + bwGenFast k (r0 + 1) c
      else bwGenFast k r (c - h)
    else
      if c < h then 0
      else bwGenFast k (r - h) (c - h)

private lemma bwGen_eq_fast (k : ℕ) (r c : Fin (2 ^ (k + 1))) :
    bwGen k r c = bwGenFast k r.val c.val := by
  induction k with
  | zero =>
    unfold bwGen bwGenFast
    by_cases h : r = c
    · subst h; simp
    · have hne : r.val ≠ c.val := fun he => h (Fin.ext he)
      have hbf : (r.val == c.val) = false := beq_false_of_ne hne
      simp [Matrix.one_apply_ne h, hbf]
  | succ k ih =>
    unfold bwGen bwGenFast
    rw [Matrix.reindex_apply, Matrix.submatrix_apply]
    have hpow : 2 ^ (k + 2) = 2 ^ (k + 1) + 2 ^ (k + 1) := by rw [pow_succ, mul_two]
    by_cases hr : r.val < 2 ^ (k + 1) <;> by_cases hc : c.val < 2 ^ (k + 1)
    · dsimp only; simp only [hr, hc, ↓reduceIte]
      rw [bwSplitEquiv_symm_lt k r hr, bwSplitEquiv_symm_lt k c hc, Matrix.fromBlocks_apply₁₁]
      rw [bwJ2Diag_mul_apply]
      dsimp only
      rw [ih, ih]
    · have hc' : 2 ^ (k + 1) ≤ c.val := by omega
      dsimp only; simp only [hr, hc, ↓reduceIte]
      rw [bwSplitEquiv_symm_lt k r hr, bwSplitEquiv_symm_ge k c hc', Matrix.fromBlocks_apply₁₂]
      exact ih ⟨r.val, hr⟩ ⟨c.val - 2 ^ (k + 1), by omega⟩
    · have hr' : 2 ^ (k + 1) ≤ r.val := by omega
      dsimp only; simp only [hr, hc, ↓reduceIte]
      rw [bwSplitEquiv_symm_ge k r hr', bwSplitEquiv_symm_lt k c hc, Matrix.fromBlocks_apply₂₁,
        Matrix.zero_apply]
    · have hr' : 2 ^ (k + 1) ≤ r.val := by omega
      have hc' : 2 ^ (k + 1) ≤ c.val := by omega
      dsimp only; simp only [hr, hc, ↓reduceIte]
      rw [bwSplitEquiv_symm_ge k r hr', bwSplitEquiv_symm_ge k c hc', Matrix.fromBlocks_apply₂₂]
      exact ih ⟨r.val - 2 ^ (k + 1), by omega⟩ ⟨c.val - 2 ^ (k + 1), by omega⟩

/-! ### Group 1: Theorem 2 — All-m Barnes–Wall Pair Spectrum, 7-Design Closure & Modular Rings -/

private lemma qBinom2_gt (m k : ℕ) (h : m < k) : qBinom2 m k = 0 := by
  induction m generalizing k with
  | zero =>
    cases k with
    | zero => omega
    | succ k' => rfl
  | succ m ih =>
    cases k with
    | zero => omega
    | succ k' =>
      simp only [qBinom2, ih k' (by omega), ih (k' + 1) (by omega), mul_zero, add_zero]

private lemma qBinom2_self (m : ℕ) : qBinom2 m m = 1 := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [qBinom2, ih, qBinom2_gt m (m + 1) (by omega), mul_zero, add_zero]

private lemma prod_Icc_rev (m k : ℕ) (hk : k ≤ m) :
    ∏ i ∈ Finset.Icc 1 k, (2 ^ (m - i + 1) - 1) =
      ∏ j ∈ Finset.Icc (m - k + 1) m, (2 ^ j - 1) := by
  refine Finset.prod_nbij (fun i => m - i + 1) ?_ ?_ ?_ ?_
  · intro i hi
    simp only [Finset.mem_Icc] at hi ⊢
    omega
  · intro i1 hi1 i2 hi2 heq
    simp only [Finset.mem_coe, Finset.mem_Icc] at hi1 hi2
    dsimp only at heq
    omega
  · intro j hj
    simp only [Finset.mem_coe, Finset.mem_Icc] at hj
    exact ⟨m - j + 1, Finset.mem_coe.mpr (Finset.mem_Icc.mpr ⟨by omega, by omega⟩), by dsimp only; omega⟩
  · intro i _; rfl

private lemma prod_Icc_split (m k : ℕ) (hk : k ≤ m) :
    (∏ i ∈ Finset.Icc 1 k, (2 ^ (m - i + 1) - 1)) * (∏ i ∈ Finset.Icc 1 (m - k), (2 ^ i - 1)) =
      ∏ i ∈ Finset.Icc 1 m, (2 ^ i - 1) := by
  rw [prod_Icc_rev m k hk, mul_comm]
  have hdisj : Disjoint (Finset.Icc 1 (m - k)) (Finset.Icc (m - k + 1) m) := by
    rw [Finset.disjoint_left]
    intro x hx1 hx2
    simp only [Finset.mem_Icc] at hx1 hx2
    omega
  rw [← Finset.prod_union hdisj]
  congr 1
  ext x
  simp only [Finset.mem_union, Finset.mem_Icc]
  omega

private lemma prod_Icc_succ_top (n : ℕ) (f : ℕ → ℕ) :
    ∏ i ∈ Finset.Icc 1 (n + 1), f i = (∏ i ∈ Finset.Icc 1 n, f i) * f (n + 1) := by
  have hmem : n + 1 ∉ Finset.Icc 1 n := by simp
  have hunion : Finset.Icc 1 (n + 1) = insert (n + 1) (Finset.Icc 1 n) := by
    ext x; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
  rw [hunion, Finset.prod_insert hmem, mul_comm]

private lemma prod_Icc_num_shift (m k : ℕ) (hk : k ≤ m) :
    ∏ i ∈ Finset.Icc 1 (k + 1), (2 ^ (m + 1 - i + 1) - 1) =
      (2 ^ (m + 1) - 1) * ∏ i ∈ Finset.Icc 1 k, (2 ^ (m - i + 1) - 1) := by
  have hunion : Finset.Icc 1 (k + 1) = insert 1 (Finset.Icc 2 (k + 1)) := by
    ext x; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
  have hmem : 1 ∉ Finset.Icc 2 (k + 1) := by simp
  rw [hunion, Finset.prod_insert hmem]
  have h1 : m + 1 - 1 + 1 = m + 1 := by omega
  rw [h1]
  congr 1
  refine Finset.prod_nbij (fun i => i - 1) ?_ ?_ ?_ ?_
  · intro i hi; simp only [Finset.mem_Icc] at hi ⊢; omega
  · intro i1 hi1 i2 hi2 heq; simp only [Finset.mem_coe, Finset.mem_Icc] at hi1 hi2; dsimp only at heq; omega
  · intro j hj; simp only [Finset.mem_coe, Finset.mem_Icc] at hj
    exact ⟨j + 1, Finset.mem_coe.mpr (Finset.mem_Icc.mpr ⟨by omega, by omega⟩), by dsimp only; omega⟩
  · intro i hi; simp only [Finset.mem_Icc] at hi
    congr 2; omega

private lemma qBinom2_mul_denom_eq (m k : ℕ) (hk : k ≤ m) :
    qBinom2 m k * (∏ i ∈ Finset.Icc 1 k, (2 ^ i - 1)) =
      ∏ i ∈ Finset.Icc 1 k, (2 ^ (m - i + 1) - 1) := by
  induction m generalizing k with
  | zero =>
    have hk0 : k = 0 := by omega
    subst hk0; simp [qBinom2]
  | succ m ih =>
    cases k with
    | zero => simp [qBinom2]
    | succ k =>
      by_cases hkm : k = m
      · subst hkm
        rw [qBinom2_self, one_mul, prod_Icc_rev (k + 1) (k + 1) (le_refl _)]
        simp
      · have hkle : k + 1 ≤ m := by omega
        have hk_le : k ≤ m := by omega
        unfold qBinom2
        rw [add_mul, mul_assoc, ih (k + 1) hkle]
        rw [prod_Icc_succ_top k (fun i => 2 ^ i - 1), ← mul_assoc, ih k hk_le]
        rw [prod_Icc_succ_top k (fun i => 2 ^ (m - i + 1) - 1)]
        have hstep : m - (k + 1) + 1 = m - k := by omega
        rw [hstep, prod_Icc_num_shift m k hk_le]
        set P := ∏ i ∈ Finset.Icc 1 k, (2 ^ (m - i + 1) - 1)
        have hkey : (2 ^ (k + 1) - 1) + 2 ^ (k + 1) * (2 ^ (m - k) - 1) = 2 ^ (m + 1) - 1 := by
          have h1 : 1 ≤ 2 ^ (k + 1) := Nat.one_le_two_pow
          have h2 : 1 ≤ 2 ^ (m - k) := Nat.one_le_two_pow
          have h3 : 2 ^ (k + 1) * 2 ^ (m - k) = 2 ^ (m + 1) := by
            rw [← pow_add]; congr 1; omega
          zify [h1, h2, Nat.one_le_two_pow]
          have h3Z : (2 : ℤ) ^ (k + 1) * (2 : ℤ) ^ (m - k) = (2 : ℤ) ^ (m + 1) := by
            exact_mod_cast h3
          linarith
        calc
          P * (2 ^ (k + 1) - 1) + 2 ^ (k + 1) * (P * (2 ^ (m - k) - 1))
              = P * ((2 ^ (k + 1) - 1) + 2 ^ (k + 1) * (2 ^ (m - k) - 1)) := by ring
          _ = P * (2 ^ (m + 1) - 1) := by rw [hkey]
          _ = (2 ^ (m + 1) - 1) * P := mul_comm _ _

theorem qBinom2_mul_denom (m k : ℕ) (hk : k ≤ m) :
    qBinom2 m k * (∏ i ∈ Finset.Icc 1 k, (2 ^ i - 1)) =
      ∏ i ∈ Finset.Icc 1 k, (2 ^ (m - i + 1) - 1) ∧
    qBinom2 m (m - k) = qBinom2 m k := by
  refine ⟨qBinom2_mul_denom_eq m k hk, ?_⟩
  set Dk := ∏ i ∈ Finset.Icc 1 k, (2 ^ i - 1)
  set Dmk := ∏ i ∈ Finset.Icc 1 (m - k), (2 ^ i - 1)
  have hpos : 0 < Dk * Dmk := by
    have h1 : 0 < Dk := Finset.prod_pos fun i hi => by
      have hi1 : 1 ≤ i := (Finset.mem_Icc.mp hi).1
      have : 2 ≤ 2 ^ i := by
        calc 2 = 2 ^ 1 := by norm_num
        _ ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) hi1
      omega
    have h2 : 0 < Dmk := Finset.prod_pos fun i hi => by
      have hi1 : 1 ≤ i := (Finset.mem_Icc.mp hi).1
      have : 2 ≤ 2 ^ i := by
        calc 2 = 2 ^ 1 := by norm_num
        _ ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) hi1
      omega
    exact Nat.mul_pos h1 h2
  have hL : qBinom2 m (m - k) * (Dk * Dmk) = ∏ i ∈ Finset.Icc 1 m, (2 ^ i - 1) := by
    have hmul : qBinom2 m (m - k) * (Dk * Dmk) = (qBinom2 m (m - k) * Dmk) * Dk := by ring
    rw [hmul, qBinom2_mul_denom_eq m (m - k) (Nat.sub_le m k)]
    have hsub : m - (m - k) = k := Nat.sub_sub_self hk
    have hsp := prod_Icc_split m (m - k) (Nat.sub_le m k)
    rwa [hsub] at hsp
  have hR : qBinom2 m k * (Dk * Dmk) = ∏ i ∈ Finset.Icc 1 m, (2 ^ i - 1) := by
    have hmul : qBinom2 m k * (Dk * Dmk) = (qBinom2 m k * Dk) * Dmk := by ring
    rw [hmul, qBinom2_mul_denom_eq m k hk]
    exact prod_Icc_split m k hk
  exact Nat.eq_of_mul_eq_mul_right hpos (hL.trans hR.symm)

theorem bw_m3_to_m7_pair_spectrum_and_7design :
    (bwTau 3 = 240 ∧ bwPairCount 3 1 = 56 ∧ bwZeroPairCount 3 = 126 ∧
      Satisfies7DesignBW 8 240 56 0 0 126) ∧
    (bwTau 4 = 4320 ∧ bwPairCount 4 1 = 280 ∧ bwPairCount 4 2 = 1024 ∧
      bwZeroPairCount 4 = 1710 ∧ Satisfies7DesignBW 16 4320 280 1024 0 1710) ∧
    (bwTau 5 = 146880 ∧ bwPairCount 5 1 = 1240 ∧ bwPairCount 5 2 = 31744 ∧
      bwZeroPairCount 5 = 80910 ∧ Satisfies7DesignBW 32 146880 1240 31744 0 80910) ∧
    (bwTau 6 = 9694080 ∧ bwPairCount 6 1 = 5208 ∧ bwPairCount 6 2 = 666624 ∧
      bwPairCount 6 3 = 2 ^ 21 ∧ bwZeroPairCount 6 = 4156110 ∧
      Satisfies7DesignBW 64 9694080 5208 666624 (2 ^ 21) 4156110) ∧
    (bwTau 7 = 1260230400 ∧ bwPairCount 7 1 = 21336 ∧ bwPairCount 7 2 = 12094464 ∧
      bwPairCount 7 3 = 266338304 ∧ bwZeroPairCount 7 = 703322190 ∧
      Satisfies7DesignBW 128 1260230400 21336 12094464 266338304 703322190) := by
  refine ⟨⟨by decide +kernel, by decide +kernel, by decide +kernel, ?_⟩,
          ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, ?_⟩,
          ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, ?_⟩,
          ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, ?_⟩,
          ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, ?_⟩⟩ <;>
    (unfold Satisfies7DesignBW sphereMoment2 sphereMoment4 sphereMoment6; norm_num)

theorem bw64_bw128_7design_unique_and_norm40_obstruction :
    (∀ n1 n2 n3 n0 : ℚ, Satisfies7DesignBW 64 9694080 n1 n2 n3 n0 →
      n1 = 5208 ∧ n2 = 666624 ∧ n3 = (2 ^ 21 : ℚ) ∧ n0 = 4156110) ∧
    (∀ n1 n2 n3 n0 : ℚ, Satisfies7DesignBW 128 1260230400 n1 n2 n3 n0 →
      n1 = 21336 ∧ n2 = 12094464 ∧ n3 = 266338304 ∧ n0 = 703322190) ∧
    (∀ n38 : ℤ, ¬(8 ∣ n38) →
      ¬ ∃ n1 n2 n3 n0 : ℤ,
        2 + 2 * ((n1 : ℚ) + n2 + n3 + n38) + n0 = 9694080 ∧
        2 + 2 * (n1 : ℚ) * (1 / 4) + 2 * (n2 : ℚ) * (1 / 16) +
          2 * (n3 : ℚ) * (1 / 64) + 2 * (n38 : ℚ) * (9 / 64) = sphereMoment2 64 9694080 ∧
        2 + 2 * (n1 : ℚ) * (1 / 16) + 2 * (n2 : ℚ) * (1 / 256) +
          2 * (n3 : ℚ) * (1 / 4096) + 2 * (n38 : ℚ) * (81 / 4096) = sphereMoment4 64 9694080 ∧
        2 + 2 * (n1 : ℚ) * (1 / 64) + 2 * (n2 : ℚ) * (1 / 4096) +
          2 * (n3 : ℚ) * (1 / 262144) + 2 * (n38 : ℚ) * (729 / 262144) = sphereMoment6 64 9694080) := by
  refine ⟨?_, ?_, ?_⟩
  · intro n1 n2 n3 n0 ⟨h0, h2, h4, h6⟩
    unfold sphereMoment2 at h2; unfold sphereMoment4 at h4; unfold sphereMoment6 at h6
    refine ⟨by linarith, by linarith, by linarith, by linarith⟩
  · intro n1 n2 n3 n0 ⟨h0, h2, h4, h6⟩
    unfold sphereMoment2 at h2; unfold sphereMoment4 at h4; unfold sphereMoment6 at h6
    refine ⟨by linarith, by linarith, by linarith, by linarith⟩
  · intro n38 hndiv ⟨n1, n2, n3, n0, _h0, h2, h4, h6⟩
    unfold sphereMoment2 at h2; unfold sphereMoment4 at h4; unfold sphereMoment6 at h6
    have hlinQ : (8 : ℚ) * ((n1 : ℚ) - 5208) = -(n38 : ℚ) := by linarith
    have hlinZ : (8 : ℤ) * (n1 - 5208) = -n38 := by exact_mod_cast hlinQ
    exact hndiv ⟨-(n1 - 5208), by omega⟩

private lemma fin64_sum_blocks (f : Fin 64 → ℚ) :
    (∑ i : Fin 64, f i) =
      ∑ q : Fin 16,
        (f ⟨4 * q.val, by omega⟩ + f ⟨4 * q.val + 1, by omega⟩ +
         f ⟨4 * q.val + 2, by omega⟩ + f ⟨4 * q.val + 3, by omega⟩) := by
  let e : Fin 16 × Fin 4 ≃ Fin 64 := {
    toFun := fun p => ⟨4 * p.1.val + p.2.val, by omega⟩
    invFun := fun i => (⟨i.val / 4, by omega⟩, ⟨i.val % 4, by omega⟩)
    left_inv := fun ⟨q, r⟩ => by
      apply Prod.ext <;> apply Fin.ext <;> dsimp <;> omega
    right_inv := fun i => by apply Fin.ext; dsimp; omega
  }
  rw [← Equiv.sum_comp e, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [Fin.sum_univ_four]
  dsimp only [e]
  rfl

private def applyBH64Fast (x : Fin 64 → ℤ) : Fin 64 → ℤ := fun i =>
  let blk := 4 * (i.val / 4)
  let b0 : Fin 64 := ⟨blk, by omega⟩
  let b1 : Fin 64 := ⟨blk + 1, by omega⟩
  let b2 : Fin 64 := ⟨blk + 2, by omega⟩
  let b3 : Fin 64 := ⟨blk + 3, by omega⟩
  match i.val % 4 with
  | 0 => (x b0 + x b1 + x b2 + x b3) / 2
  | 1 => (x b0 - x b1 + x b2 - x b3) / 2
  | 2 => (x b0 + x b1 - x b2 - x b3) / 2
  | _ => (x b0 - x b1 - x b2 + x b3) / 2

private lemma applyBH64_int_even_check (v : Fin 64 → ℤ)
    (heven : ∀ q : Fin 16,
      (v ⟨4 * q.val, by omega⟩ + v ⟨4 * q.val + 1, by omega⟩ +
       v ⟨4 * q.val + 2, by omega⟩ + v ⟨4 * q.val + 3, by omega⟩) % 2 = 0) :
    (∀ i : Fin 64, (applyBH64 (fun r => (v r : ℚ)) i).den = 1) ∧
    (fun i : Fin 64 => (applyBH64 (fun r => (v r : ℚ)) i).num) = applyBH64Fast v := by
  have hhalf : ∀ s : ℤ, s % 2 = 0 →
      ((s : ℚ) / 2).den = 1 ∧ ((s : ℚ) / 2).num = s / 2 := by
    intro s hs
    have hmul : s = 2 * (s / 2) := by omega
    have hq : (s : ℚ) / 2 = ((s / 2 : ℤ) : ℚ) := by
      conv_lhs => rw [hmul]
      push_cast; ring
    rw [hq]
    exact ⟨Rat.den_intCast _, Rat.num_intCast _⟩
  have h1 : ∀ i : Fin 64,
      (applyBH64 (fun r => (v r : ℚ)) i).den = 1 ∧
      (applyBH64 (fun r => (v r : ℚ)) i).num = applyBH64Fast v i := by
    intro i
    have hq := heven ⟨i.val / 4, by omega⟩
    dsimp only at hq
    unfold applyBH64 applyBH64Fast
    dsimp only
    rcases (show i.val % 4 = 0 ∨ i.val % 4 = 1 ∨ i.val % 4 = 2 ∨ i.val % 4 = 3 by omega) with
      h0 | h1 | h2 | h3
    · simp only [h0]
      have hcast : ((v ⟨4 * (i.val / 4), by omega⟩ : ℚ) + (v ⟨4 * (i.val / 4) + 1, by omega⟩ : ℚ) +
          (v ⟨4 * (i.val / 4) + 2, by omega⟩ : ℚ) + (v ⟨4 * (i.val / 4) + 3, by omega⟩ : ℚ)) / 2 =
          (((v ⟨4 * (i.val / 4), by omega⟩ + v ⟨4 * (i.val / 4) + 1, by omega⟩ +
             v ⟨4 * (i.val / 4) + 2, by omega⟩ + v ⟨4 * (i.val / 4) + 3, by omega⟩ : ℤ) : ℚ)) / 2 := by
        push_cast; ring
      rw [hcast]; exact hhalf _ hq
    · simp only [h1]
      have hcast : ((v ⟨4 * (i.val / 4), by omega⟩ : ℚ) - (v ⟨4 * (i.val / 4) + 1, by omega⟩ : ℚ) +
          (v ⟨4 * (i.val / 4) + 2, by omega⟩ : ℚ) - (v ⟨4 * (i.val / 4) + 3, by omega⟩ : ℚ)) / 2 =
          (((v ⟨4 * (i.val / 4), by omega⟩ - v ⟨4 * (i.val / 4) + 1, by omega⟩ +
             v ⟨4 * (i.val / 4) + 2, by omega⟩ - v ⟨4 * (i.val / 4) + 3, by omega⟩ : ℤ) : ℚ)) / 2 := by
        push_cast; ring
      rw [hcast]; exact hhalf _ (by omega)
    · simp only [h2]
      have hcast : ((v ⟨4 * (i.val / 4), by omega⟩ : ℚ) + (v ⟨4 * (i.val / 4) + 1, by omega⟩ : ℚ) -
          (v ⟨4 * (i.val / 4) + 2, by omega⟩ : ℚ) - (v ⟨4 * (i.val / 4) + 3, by omega⟩ : ℚ)) / 2 =
          (((v ⟨4 * (i.val / 4), by omega⟩ + v ⟨4 * (i.val / 4) + 1, by omega⟩ -
             v ⟨4 * (i.val / 4) + 2, by omega⟩ - v ⟨4 * (i.val / 4) + 3, by omega⟩ : ℤ) : ℚ)) / 2 := by
        push_cast; ring
      rw [hcast]; exact hhalf _ (by omega)
    · simp only [h3]
      have hcast : ((v ⟨4 * (i.val / 4), by omega⟩ : ℚ) - (v ⟨4 * (i.val / 4) + 1, by omega⟩ : ℚ) -
          (v ⟨4 * (i.val / 4) + 2, by omega⟩ : ℚ) + (v ⟨4 * (i.val / 4) + 3, by omega⟩ : ℚ)) / 2 =
          (((v ⟨4 * (i.val / 4), by omega⟩ - v ⟨4 * (i.val / 4) + 1, by omega⟩ -
             v ⟨4 * (i.val / 4) + 2, by omega⟩ + v ⟨4 * (i.val / 4) + 3, by omega⟩ : ℤ) : ℚ)) / 2 := by
        push_cast; ring
      rw [hcast]; exact hhalf _ (by omega)
  exact ⟨fun i => (h1 i).1, funext fun i => (h1 i).2⟩

theorem bw64_r32_r48_table_moments_and_bh_invariant_collapse :
    ((bw64CrossR32R48 0 : ℚ) + 2 * ∑ k ∈ Finset.Icc 1 6, (bw64CrossR32R48 k : ℚ) = 89754255360) ∧
    (2 * ∑ k ∈ Finset.Icc 1 6, (bw64CrossR32R48 k : ℚ) * ((k : ℚ) ^ 2 / 96) =
      sphereMoment2 64 89754255360) ∧
    (2 * ∑ k ∈ Finset.Icc 1 6, (bw64CrossR32R48 k : ℚ) * ((k : ℚ) ^ 2 / 96) ^ 2 =
      sphereMoment4 64 89754255360) ∧
    (2 * ∑ k ∈ Finset.Icc 1 6, (bw64CrossR32R48 k : ℚ) * ((k : ℚ) ^ 2 / 96) ^ 3 =
      sphereMoment6 64 89754255360) ∧
    (9694080 * bw64CrossR32R48 4 = 89754255360 * 13338) ∧
    (∀ x : Fin 64 → ℚ, applyBH64 (applyBH64 x) = x ∧ symP2 (applyBH64 x) = symP2 x) ∧
    (∀ j : Fin 64,
      (∀ i : Fin 64, (applyBH64 (fun r => (bwGen 5 r j : ℚ)) i).den = 1) ∧
      inLambda6 (fun i => (applyBH64 (fun r => (bwGen 5 r j : ℚ)) i).num) = true) ∧
    (∀ a b : ℚ,
      (∀ x : Fin 64 → ℚ,
        a * symP4 (applyBH64 x) + b * symP22 (applyBH64 x) = a * symP4 x + b * symP22 x) →
      b = 2 * a ∧ ∀ x : Fin 64 → ℚ, a * symP4 x + b * symP22 x = a * symP2 x ^ 2) ∧
    (∀ a b c : ℚ,
      (∀ x : Fin 64 → ℚ,
        a * symP6 (applyBH64 x) + b * symP42 (applyBH64 x) + c * symP222 (applyBH64 x) =
          a * symP6 x + b * symP42 x + c * symP222 x) →
      b = 3 * a ∧ c = 6 * a ∧
      ∀ x : Fin 64 → ℚ,
        a * symP6 x + b * symP42 x + c * symP222 x = a * symP2 x ^ 3) := by
  have hIcc16 : Finset.Icc 1 6 = ({1, 2, 3, 4, 5, 6} : Finset ℕ) := by decide +kernel
  refine ⟨?_, ?_, ?_, ?_, by decide +kernel, ?_, ?_, ?_, ?_⟩
  · rw [hIcc16]; norm_num [bw64CrossR32R48]
  · rw [hIcc16]; unfold sphereMoment2; norm_num [bw64CrossR32R48]
  · rw [hIcc16]; unfold sphereMoment4; norm_num [bw64CrossR32R48]
  · rw [hIcc16]; unfold sphereMoment6; norm_num [bw64CrossR32R48]
  · intro x
    constructor
    · ext i
      have hblk0 : ∀ q : ℕ, 4 * q / 4 = q := fun q => by omega
      have hblk1 : ∀ q : ℕ, (4 * q + 1) / 4 = q := fun q => by omega
      have hblk2 : ∀ q : ℕ, (4 * q + 2) / 4 = q := fun q => by omega
      have hblk3 : ∀ q : ℕ, (4 * q + 3) / 4 = q := fun q => by omega
      have hmod0 : ∀ q : ℕ, (4 * q) % 4 = 0 := fun q => by omega
      have hmod1 : ∀ q : ℕ, (4 * q + 1) % 4 = 1 := fun q => by omega
      have hmod2 : ∀ q : ℕ, (4 * q + 2) % 4 = 2 := fun q => by omega
      have hmod3 : ∀ q : ℕ, (4 * q + 3) % 4 = 3 := fun q => by omega
      unfold applyBH64
      dsimp only
      simp only [hblk0, hblk1, hblk2, hblk3, hmod0, hmod1, hmod2, hmod3]
      have hilt : i.val < 64 := i.isLt
      rcases (show i.val % 4 = 0 ∨ i.val % 4 = 1 ∨ i.val % 4 = 2 ∨ i.val % 4 = 3 by omega) with
        hr | hr | hr | hr
      · simp only [hr]
        trans x ⟨4 * (i.val / 4), by omega⟩
        · ring
        · congr 1; apply Fin.ext; dsimp; omega
      · simp only [hr]
        trans x ⟨4 * (i.val / 4) + 1, by omega⟩
        · ring
        · congr 1; apply Fin.ext; dsimp; omega
      · simp only [hr]
        trans x ⟨4 * (i.val / 4) + 2, by omega⟩
        · ring
        · congr 1; apply Fin.ext; dsimp; omega
      · simp only [hr]
        trans x ⟨4 * (i.val / 4) + 3, by omega⟩
        · ring
        · congr 1; apply Fin.ext; dsimp; omega
    · unfold symP2
      rw [fin64_sum_blocks, fin64_sum_blocks]
      refine Finset.sum_congr rfl fun q _ => ?_
      unfold applyBH64
      dsimp only
      have h0 : 4 * q.val / 4 = q.val := by omega
      have h1 : (4 * q.val + 1) / 4 = q.val := by omega
      have h2 : (4 * q.val + 2) / 4 = q.val := by omega
      have h3 : (4 * q.val + 3) / 4 = q.val := by omega
      have m0 : (4 * q.val) % 4 = 0 := by omega
      have m1 : (4 * q.val + 1) % 4 = 1 := by omega
      have m2 : (4 * q.val + 2) % 4 = 2 := by omega
      have m3 : (4 * q.val + 3) % 4 = 3 := by omega
      simp only [h0, h1, h2, h3, m0, m1, m2, m3]
      ring
  · intro j
    have hcol : (fun r : Fin 64 => bwGen 5 r j) = (fun r : Fin 64 => bwGenFast 5 r.val j.val) :=
      funext fun r => bwGen_eq_fast 5 r j
    have heven_all : ∀ jj : Fin 64, ∀ q : Fin 16,
        (bwGenFast 5 (4 * q.val) jj.val + bwGenFast 5 (4 * q.val + 1) jj.val +
         bwGenFast 5 (4 * q.val + 2) jj.val + bwGenFast 5 (4 * q.val + 3) jj.val) % 2 = 0 := by
      decide +kernel
    have hlam_all : ∀ jj : Fin 64,
        inLambda6 (applyBH64Fast (fun r : Fin 64 => bwGenFast 5 r.val jj.val)) = true := by
      decide +kernel
    have hcolQ : (fun r : Fin 64 => (bwGen 5 r j : ℚ)) =
        (fun r : Fin 64 => (bwGenFast 5 r.val j.val : ℚ)) := by
      funext r; rw [bwGen_eq_fast]
    rw [hcolQ]
    have hb := applyBH64_int_even_check (fun r : Fin 64 => bwGenFast 5 r.val j.val) (heven_all j)
    refine ⟨hb.1, ?_⟩
    rw [hb.2]
    exact hlam_all j
  · intro a b hinv
    let e0 : Fin 64 → ℚ := fun i => if i.val = 0 then 1 else 0
    have he0 : symP4 e0 = 1 ∧ symP22 e0 = 0 ∧
        symP4 (applyBH64 e0) = 1 / 4 ∧ symP22 (applyBH64 e0) = 3 / 8 := by
      decide +kernel
    have h0 := hinv e0
    rw [he0.1, he0.2.1, he0.2.2.1, he0.2.2.2] at h0
    have hb : b = 2 * a := by linarith
    refine ⟨hb, fun x => ?_⟩
    rw [hb]; unfold symP22; ring
  · intro a b c hinv
    let e0 : Fin 64 → ℚ := fun i => if i.val = 0 then 1 else 0
    let e04 : Fin 64 → ℚ := fun i => if i.val = 0 ∨ i.val = 4 then 1 else 0
    have he0 : symP6 e0 = 1 ∧ symP42 e0 = 0 ∧ symP222 e0 = 0 ∧
        symP6 (applyBH64 e0) = 1 / 16 ∧ symP42 (applyBH64 e0) = 3 / 16 ∧
        symP222 (applyBH64 e0) = 1 / 16 := by
      decide +kernel
    have he04 : symP6 e04 = 2 ∧ symP42 e04 = 2 ∧ symP222 e04 = 0 ∧
        symP6 (applyBH64 e04) = 1 / 8 ∧ symP42 (applyBH64 e04) = 7 / 8 ∧
        symP222 (applyBH64 e04) = 7 / 8 := by
      decide +kernel
    have h0 := hinv e0
    have h04 := hinv e04
    rw [he0.1, he0.2.1, he0.2.2.1, he0.2.2.2.1, he0.2.2.2.2.1, he0.2.2.2.2.2] at h0
    rw [he04.1, he04.2.1, he04.2.2.1, he04.2.2.2.1, he04.2.2.2.2.1, he04.2.2.2.2.2] at h04
    have hb : b = 3 * a := by linarith
    have hc : c = 6 * a := by linarith
    refine ⟨hb, hc, fun x => ?_⟩
    rw [hb, hc]; unfold symP222 symP42; ring

theorem modular_qseries_bw64_n64_ne64 :
    (qSmul 5 (qPow 12 (thetaD4 12) 2) =
      qAdd 12 (eisensteinE4 12) (qSmul 4 (qSubst 2 12 (eisensteinE4 12)))) ∧
    (qSmul 10 (qPow 12 (theta2Mod3 12) 2) =
      qAdd 12 (eisensteinE4 12) (qSmul 9 (qSubst 3 12 (eisensteinE4 12)))) ∧
    (qCoeff (bw16Theta 3) 0 = 1 ∧ qCoeff (bw16Theta 3) 1 = 0 ∧
      qCoeff (bw16Theta 3) 2 = 4320 ∧ qCoeff (bw16Theta 3) 3 = 61440) ∧
    (qCoeff (k12Theta 3) 0 = 1 ∧ qCoeff (k12Theta 3) 1 = 0 ∧
      qCoeff (k12Theta 3) 2 = 756 ∧ qCoeff (k12Theta 3) 3 = 4032) ∧
    (qCoeff (bw64Theta 8) 0 = 1 ∧ qCoeff (bw64Theta 8) 1 = 0 ∧
      qCoeff (bw64Theta 8) 2 = 0 ∧ qCoeff (bw64Theta 8) 3 = 0 ∧
      qCoeff (bw64Theta 8) 4 = 9694080 ∧ qCoeff (bw64Theta 8) 5 = 0 ∧
      qCoeff (bw64Theta 8) 6 = 89754255360 ∧
      qCoeff (bw64Theta 8) 7 = 10164979630080 ∧
      qCoeff (bw64Theta 8) 8 = 639876527832960) ∧
    (qCoeff (n64Theta 7) 0 = 1 ∧ qCoeff (n64Theta 7) 1 = 0 ∧
      qCoeff (n64Theta 7) 2 = 0 ∧ qCoeff (n64Theta 7) 3 = 0 ∧
      qCoeff (n64Theta 7) 4 = 0 ∧ qCoeff (n64Theta 7) 5 = 310210560 ∧
      qCoeff (n64Theta 7) 6 = 85566412800 ∧
      qCoeff (n64Theta 7) 7 = 10193519001600) ∧
    (qCoeff (ne64Theta 8) 0 = 1 ∧ qCoeff (ne64Theta 8) 1 = 0 ∧
      qCoeff (ne64Theta 8) 2 = 0 ∧ qCoeff (ne64Theta 8) 3 = 0 ∧
      qCoeff (ne64Theta 8) 4 = 0 ∧ qCoeff (ne64Theta 8) 5 = 0 ∧
      qCoeff (ne64Theta 8) 6 = 138458880 ∧
      qCoeff (ne64Theta 8) 7 = 15482327040 ∧
      qCoeff (ne64Theta 8) 8 = 973804265280) ∧
    ((2 : ℚ) ^ 16 < (3 : ℚ) ^ 16 ∧ (3 : ℚ) ^ 16 < (25 / 8 : ℚ) ^ 16) := by
  refine ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, by decide +kernel, by norm_num⟩

/-! ### Group 2: Theorem 3 — Sound Interval Engine, Probability Bounds & Zero-MC Zador Bounds -/

theorem iv_engine_core_sound :
    (∀ {x y : ℝ} {a b : Iv}, Iv.Contains x a → Iv.Contains y b → Iv.Contains (x + y) (Iv.add a b)) ∧
    (∀ {x y : ℝ} {a b : Iv}, Iv.Contains x a → Iv.Contains y b → Iv.Contains (x - y) (Iv.sub a b)) ∧
    (∀ {x y : ℝ} {a b : Iv}, 0 ≤ a.1 → 0 ≤ b.1 → Iv.Contains x a → Iv.Contains y b →
      Iv.Contains (x * y) (Iv.mulNonneg a b)) ∧
    (∀ {x y : ℝ} {a b : Iv}, 0 < b.1 → Iv.Contains x a → Iv.Contains y b →
      Iv.Contains (x / y) (Iv.divPos a b)) ∧
    (∀ {x : ℝ} {a : Iv}, 0 ≤ a.1 → Iv.Contains x a → Iv.Contains (Real.sqrt x) (Iv.sqrtNonneg a)) ∧
    (∀ {x : ℝ} {a : Iv} (e : ℕ), 0 ≤ a.1 → Iv.Contains x a → Iv.Contains (x ^ e) (Iv.powNonneg a e)) ∧
    (∀ (q mPairs : ℕ), 1 ≤ q →
      Iv.Contains (Real.arctan (1 / (q : ℝ))) (Iv.atanInvQ q mPairs)) ∧
    Iv.Contains Real.pi Iv.pi ∧
    ((314159265358979323846 / 10 ^ 20 : ℝ) < Real.pi ∧
      Real.pi < (314159265358979323847 / 10 ^ 20 : ℝ)) ∧
    (∀ {z : ℝ} {zIv : Iv}, 0 ≤ zIv.1 → zIv.2 ≤ (2 : ℤ) ^ 16 * IV_SCALE →
      Iv.Contains z zIv → Iv.Contains (sinhOverZ z) (Iv.sinhOverZNonneg zIv)) := by
  refine ⟨fun ha hb => iv_add_sound ha hb,
          fun ha hb => iv_sub_sound ha hb,
          fun ha0 hb0 ha hb => iv_mul_nonneg_sound ha0 hb0 ha hb,
          fun hb0 ha hb => iv_div_pos_sound hb0 ha hb,
          fun ha0 ha => iv_sqrt_nonneg_sound ha0 ha,
          fun e ha0 ha => iv_pow_nonneg_sound ha0 ha e,
          fun q m hq => iv_atan_sound q hq m,
          iv_pi_sound,
          ?_,
          fun hz0 hzb hz => iv_sinh_over_z_sound hz0 hzb hz⟩
  have hpi := iv_pi_sound
  have hs := ivScaleR_pos
  have hloZ : (314159265358979323846 : ℤ) * IV_SCALE < (10 ^ 20 : ℤ) * Iv.pi.1 := by
    decide +kernel
  have hhiZ : (10 ^ 20 : ℤ) * Iv.pi.2 < (314159265358979323847 : ℤ) * IV_SCALE := by
    decide +kernel
  have hloR : (314159265358979323846 : ℝ) * ivScaleR < (10 ^ 20 : ℝ) * (Iv.pi.1 : ℝ) := by
    have h : ((314159265358979323846 * IV_SCALE : ℤ) : ℝ) < ((10 ^ 20 * Iv.pi.1 : ℤ) : ℝ) := by
      exact_mod_cast hloZ
    simpa only [Int.cast_mul, ivScale_cast, Int.cast_pow, Int.cast_ofNat] using h
  have hhiR : (10 ^ 20 : ℝ) * (Iv.pi.2 : ℝ) < (314159265358979323847 : ℝ) * ivScaleR := by
    have h : ((10 ^ 20 * Iv.pi.2 : ℤ) : ℝ) < ((314159265358979323847 * IV_SCALE : ℤ) : ℝ) := by
      exact_mod_cast hhiZ
    simpa only [Int.cast_mul, ivScale_cast, Int.cast_pow, Int.cast_ofNat] using h
  constructor
  · have hlt : (314159265358979323846 / 10 ^ 20 : ℝ) < (Iv.pi.1 : ℝ) / ivScaleR := by
      rw [div_lt_div_iff₀ (by positivity) hs]; linarith
    exact lt_of_lt_of_le hlt hpi.1
  · have hlt : (Iv.pi.2 : ℝ) / ivScaleR < (314159265358979323847 / 10 ^ 20 : ℝ) := by
      rw [div_lt_div_iff₀ hs (by positivity)]; linarith
    exact lt_of_le_of_lt hpi.2 hlt

theorem sphereCapI_bernstein_and_p2_calculus :
    (∀ (m : ℕ) (t : ℝ), sphereCapI m t = (1 - t) ^ (m + 1) * bernsteinSm m t) ∧
    (∀ (m : ℕ), 1 ≤ m → ∀ (t : ℝ),
      (2 * (m : ℝ) + 1) * sphereCapI m t =
        2 * (m : ℝ) * sphereCapI (m - 1) t - t * (1 - t ^ 2) ^ m) ∧
    (∀ (m : ℕ), 1 ≤ m → ∀ {cosA ξ : ℝ}, 0 < cosA → cosA < 1 → 0 ≤ ξ → ξ < cosA →
      HasDerivAt (p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA))
        (p2MarginalDeriv m (Real.sqrt (1 - cosA ^ 2) / cosA) cosA ξ) ξ) ∧
    (∀ (m : ℕ), 1 ≤ m → ∀ {cosA : ℝ}, 0 < cosA → cosA < 1 →
      AntitoneOn (p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA)) (Set.Icc (0 : ℝ) cosA)) ∧
    (∀ {f : ℝ → ℝ} {a b f' : ℝ}, a < b → ContinuousOn f (Set.Icc a b) →
      (∀ x ∈ Set.Ico a b, 0 < f x) →
      ConcaveOn ℝ (Set.Ico a b) (fun x => Real.log (f x)) →
      HasDerivAt f f' ((a + b) / 2) →
      ∫ x in a..b, f x ≤ f ((a + b) / 2) * (b - a) *
        sinhOverZ (|f' / f ((a + b) / 2)| * ((b - a) / 2))) :=
  ⟨sphereCapI_eq_bernstein,
   sphereCapI_recurrence,
   fun m hm {_ _} h0 h1 hx0 hxlt => hasDerivAt_p2Marginal m hm h0 h1 hx0 hxlt,
   fun m hm {_} h0 h1 => antitoneOn_p2Marginal m hm h0 h1,
   fun hab hcont hpos hconc hderiv =>
     log_concave_integral_le_sinh hab hcont hpos hconc hderiv⟩

private lemma integrable_indicator_one_prob {Ω : Type*} [MeasurableSpace Ω]
    (μ : MeasureTheory.Measure Ω) [MeasureTheory.IsProbabilityMeasure μ]
    {S : Set Ω} (hS : MeasurableSet S) :
    MeasureTheory.Integrable (Set.indicator S (fun _ : Ω => (1 : ℝ))) μ := by
  rw [MeasureTheory.integrable_indicator_iff hS]
  exact MeasureTheory.integrableOn_const (hs := MeasureTheory.measure_ne_top μ S)

private lemma integral_indicator_one_prob {Ω : Type*} [MeasurableSpace Ω]
    (μ : MeasureTheory.Measure Ω) [MeasureTheory.IsProbabilityMeasure μ]
    {S : Set Ω} (hS : MeasurableSet S) :
    ∫ ω, Set.indicator S (fun _ : Ω => (1 : ℝ)) ω ∂μ = (μ S).toReal := by
  simp [MeasureTheory.integral_indicator hS, MeasureTheory.measureReal_def]

private lemma integrable_finset_sum_prob {Ω ι : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Finset ι) (f : ι → Ω → ℝ) (hf : ∀ i ∈ s, MeasureTheory.Integrable (f i) μ) :
    MeasureTheory.Integrable (fun ω => ∑ i ∈ s, f i ω) μ := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a t ha ih =>
    have hfun : (fun ω => ∑ i ∈ insert a t, f i ω) = fun ω => f a ω + ∑ i ∈ t, f i ω :=
      funext fun ω => Finset.sum_insert ha
    rw [hfun]
    exact (hf a (Finset.mem_insert_self a t)).add (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))

private lemma integral_finset_sum_prob {Ω ι : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Finset ι) (f : ι → Ω → ℝ) (hf : ∀ i ∈ s, MeasureTheory.Integrable (f i) μ) :
    (∫ ω, (∑ i ∈ s, f i ω) ∂μ) = ∑ i ∈ s, ∫ ω, f i ω ∂μ := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a t ha ih =>
    have hfun : (fun ω => ∑ i ∈ insert a t, f i ω) = fun ω => f a ω + ∑ i ∈ t, f i ω :=
      funext fun ω => Finset.sum_insert ha
    rw [hfun, Finset.sum_insert ha,
        MeasureTheory.integral_add (hf a (Finset.mem_insert_self a t))
          (integrable_finset_sum_prob μ t f fun i hi => hf i (Finset.mem_insert_of_mem hi)),
        ih fun i hi => hf i (Finset.mem_insert_of_mem hi)]

theorem dawson_sankoff_chung_erdos_boros_prekopa
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    [MeasureTheory.IsProbabilityMeasure μ]
    {ι₁ ι₂ : Type*} [Fintype ι₁] [Fintype ι₂] [DecidableEq ι₁] [DecidableEq ι₂]
    (A : ι₁ → Set Ω) (hA : ∀ i, MeasurableSet (A i))
    (B : ι₂ → Set Ω) (hB : ∀ j, MeasurableSet (B j)) :
    let E1A := ∑ i : ι₁, (μ (A i)).toReal
    let E2A := (∑ i : ι₁, ∑ j : ι₁, if i ≠ j then (μ (A i ∩ A j)).toReal else 0) / 2
    let E1B := ∑ j : ι₂, (μ (B j)).toReal
    let E2B := (∑ i : ι₂, ∑ j : ι₂, if i ≠ j then (μ (B i ∩ B j)).toReal else 0) / 2
    let E2AB := ∑ i : ι₁, ∑ j : ι₂, (μ (A i ∩ B j)).toReal
    let PuA := (μ (⋃ i : ι₁, A i)).toReal
    let PuAB := (μ ((⋃ i : ι₁, A i) ∪ (⋃ j : ι₂, B j))).toReal
    (∀ k : ℕ, 1 ≤ k →
      (2 / ((k : ℝ) + 1)) * E1A - (2 / ((k : ℝ) * ((k : ℝ) + 1))) * E2A ≤ PuA) ∧
    (0 < E1A + 2 * E2A → E1A ^ 2 / (E1A + 2 * E2A) ≤ PuA) ∧
    (∀ α₁ α₂ β₁₁ β₂₂ β₁₂ : ℝ,
      (∀ n₁ n₂ : ℕ,
        α₁ * (n₁ : ℝ) + α₂ * (n₂ : ℝ) -
          β₁₁ * ((n₁ : ℝ) * ((n₁ : ℝ) - 1) / 2) -
          β₂₂ * ((n₂ : ℝ) * ((n₂ : ℝ) - 1) / 2) -
          β₁₂ * ((n₁ : ℝ) * (n₂ : ℝ)) ≤ (if 0 < n₁ + n₂ then (1 : ℝ) else 0)) →
      α₁ * E1A + α₂ * E1B - β₁₁ * E2A - β₂₂ * E2B - β₁₂ * E2AB ≤ PuAB) := by
  classical
  intro E1A E2A E1B E2B E2AB PuA PuAB
  let indA : ι₁ → Ω → ℝ := fun i => Set.indicator (A i) (fun _ => (1 : ℝ))
  let indB : ι₂ → Ω → ℝ := fun j => Set.indicator (B j) (fun _ => (1 : ℝ))
  let N1 : Ω → ℕ := fun ω => (Finset.univ.filter (fun i : ι₁ => ω ∈ A i)).card
  let N2 : Ω → ℕ := fun ω => (Finset.univ.filter (fun j : ι₂ => ω ∈ B j)).card
  let indUA : Ω → ℝ := Set.indicator (⋃ i : ι₁, A i) (fun _ => (1 : ℝ))
  let indUAB : Ω → ℝ := Set.indicator ((⋃ i : ι₁, A i) ∪ (⋃ j : ι₂, B j)) (fun _ => (1 : ℝ))
  have hN1_eq : ∀ ω, (N1 ω : ℝ) = ∑ i : ι₁, indA i ω := by
    intro ω
    dsimp only [N1, indA]
    rw [Finset.card_filter, Nat.cast_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases h : ω ∈ A i <;> simp [h]
  have hN2_eq : ∀ ω, (N2 ω : ℝ) = ∑ j : ι₂, indB j ω := by
    intro ω
    dsimp only [N2, indB]
    rw [Finset.card_filter, Nat.cast_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases h : ω ∈ B j <;> simp [h]
  have hPairA_eq : ∀ ω, (N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2 =
      (∑ i : ι₁, ∑ j : ι₁, if i ≠ j then Set.indicator (A i ∩ A j) (fun _ => (1 : ℝ)) ω else 0) / 2 := by
    intro ω
    congr 1
    have hsq : (N1 ω : ℝ) * (N1 ω : ℝ) =
        (∑ i : ι₁, indA i ω) +
          ∑ i : ι₁, ∑ j : ι₁, if i ≠ j then Set.indicator (A i ∩ A j) (fun _ => (1 : ℝ)) ω else 0 := by
      rw [hN1_eq ω, Finset.sum_mul]
      simp_rw [Finset.mul_sum]
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hsplit : ∑ j : ι₁, indA i ω * indA j ω =
          indA i ω * indA i ω + ∑ j : ι₁, if i ≠ j then indA i ω * indA j ω else 0 := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
        congr 1
        rw [Finset.sum_ite, Finset.sum_const_zero, add_zero]
        refine Finset.sum_congr ?_ (fun _ _ => rfl)
        ext j; simp [ne_comm]
      rw [hsplit]
      congr 1
      · dsimp only [indA]; by_cases h : ω ∈ A i <;> simp [h]
      · refine Finset.sum_congr rfl fun j _ => ?_
        split_ifs
        · dsimp only [indA]; by_cases hi : ω ∈ A i <;> by_cases hj : ω ∈ A j <;> simp [hi, hj]
        · rfl
    rw [← hN1_eq ω] at hsq
    linarith
  have hPairB_eq : ∀ ω, (N2 ω : ℝ) * ((N2 ω : ℝ) - 1) / 2 =
      (∑ i : ι₂, ∑ j : ι₂, if i ≠ j then Set.indicator (B i ∩ B j) (fun _ => (1 : ℝ)) ω else 0) / 2 := by
    intro ω
    congr 1
    have hsq : (N2 ω : ℝ) * (N2 ω : ℝ) =
        (∑ i : ι₂, indB i ω) +
          ∑ i : ι₂, ∑ j : ι₂, if i ≠ j then Set.indicator (B i ∩ B j) (fun _ => (1 : ℝ)) ω else 0 := by
      rw [hN2_eq ω, Finset.sum_mul]
      simp_rw [Finset.mul_sum]
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hsplit : ∑ j : ι₂, indB i ω * indB j ω =
          indB i ω * indB i ω + ∑ j : ι₂, if i ≠ j then indB i ω * indB j ω else 0 := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
        congr 1
        rw [Finset.sum_ite, Finset.sum_const_zero, add_zero]
        refine Finset.sum_congr ?_ (fun _ _ => rfl)
        ext j; simp [ne_comm]
      rw [hsplit]
      congr 1
      · dsimp only [indB]; by_cases h : ω ∈ B i <;> simp [h]
      · refine Finset.sum_congr rfl fun j _ => ?_
        split_ifs
        · dsimp only [indB]; by_cases hi : ω ∈ B i <;> by_cases hj : ω ∈ B j <;> simp [hi, hj]
        · rfl
    rw [← hN2_eq ω] at hsq
    linarith
  have hPairAB_eq : ∀ ω, (N1 ω : ℝ) * (N2 ω : ℝ) =
      ∑ i : ι₁, ∑ j : ι₂, Set.indicator (A i ∩ B j) (fun _ => (1 : ℝ)) ω := by
    intro ω
    rw [hN1_eq ω, hN2_eq ω, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [indA, indB]
    by_cases hi : ω ∈ A i <;> by_cases hj : ω ∈ B j <;> simp [hi, hj]
  have hUA_eq : ∀ ω, (if 0 < N1 ω then (1 : ℝ) else 0) = indUA ω := by
    intro ω
    dsimp only [N1, indUA]
    have hiff : 0 < (Finset.univ.filter (fun i : ι₁ => ω ∈ A i)).card ↔ ω ∈ ⋃ i : ι₁, A i := by
      rw [Finset.card_pos, Set.mem_iUnion]
      constructor
      · rintro ⟨i, hi⟩; exact ⟨i, (Finset.mem_filter.mp hi).2⟩
      · rintro ⟨i, hi⟩; exact ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩⟩
    by_cases h : ω ∈ ⋃ i : ι₁, A i
    · simp [h, hiff.mpr h]
    · simp [h, hiff.not.mpr h]
  have hUAB_eq : ∀ ω, (if 0 < N1 ω + N2 ω then (1 : ℝ) else 0) = indUAB ω := by
    intro ω
    dsimp only [N1, N2, indUAB]
    have hiff : 0 < (Finset.univ.filter (fun i : ι₁ => ω ∈ A i)).card +
        (Finset.univ.filter (fun j : ι₂ => ω ∈ B j)).card ↔
        ω ∈ (⋃ i : ι₁, A i) ∪ (⋃ j : ι₂, B j) := by
      rw [Nat.add_pos_iff_pos_or_pos, Finset.card_pos, Finset.card_pos,
        Set.mem_union, Set.mem_iUnion, Set.mem_iUnion]
      constructor
      · rintro (⟨i, hi⟩ | ⟨j, hj⟩)
        · exact Or.inl ⟨i, (Finset.mem_filter.mp hi).2⟩
        · exact Or.inr ⟨j, (Finset.mem_filter.mp hj).2⟩
      · rintro (⟨i, hi⟩ | ⟨j, hj⟩)
        · exact Or.inl ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩⟩
        · exact Or.inr ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ j, hj⟩⟩
    by_cases h : ω ∈ (⋃ i : ι₁, A i) ∪ (⋃ j : ι₂, B j)
    · simp [h, hiff.mpr h]
    · simp [h, hiff.not.mpr h]
  -- Integrability and exact expectations
  have hIntN1 : MeasureTheory.Integrable (fun ω => (N1 ω : ℝ)) μ := by
    have : (fun ω => (N1 ω : ℝ)) = fun ω => ∑ i : ι₁, indA i ω := funext hN1_eq
    rw [this]; exact integrable_finset_sum_prob μ _ _ fun i _ => integrable_indicator_one_prob μ (hA i)
  have hIntN2 : MeasureTheory.Integrable (fun ω => (N2 ω : ℝ)) μ := by
    have : (fun ω => (N2 ω : ℝ)) = fun ω => ∑ j : ι₂, indB j ω := funext hN2_eq
    rw [this]; exact integrable_finset_sum_prob μ _ _ fun j _ => integrable_indicator_one_prob μ (hB j)
  have hIntP1 : MeasureTheory.Integrable (fun ω => (N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2) μ := by
    have : (fun ω => (N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2) =
        fun ω => (∑ i : ι₁, ∑ j : ι₁, if i ≠ j then Set.indicator (A i ∩ A j) (fun _ => (1 : ℝ)) ω else 0) / 2 :=
      funext hPairA_eq
    rw [this]
    refine MeasureTheory.Integrable.div_const ?_ 2
    refine integrable_finset_sum_prob μ _ _ fun i _ =>
      integrable_finset_sum_prob μ _ _ fun j _ => by
        by_cases hij : i = j
        · simp [hij]
        · simp [hij]; exact integrable_indicator_one_prob μ ((hA i).inter (hA j))
  have hIntP2 : MeasureTheory.Integrable (fun ω => (N2 ω : ℝ) * ((N2 ω : ℝ) - 1) / 2) μ := by
    have : (fun ω => (N2 ω : ℝ) * ((N2 ω : ℝ) - 1) / 2) =
        fun ω => (∑ i : ι₂, ∑ j : ι₂, if i ≠ j then Set.indicator (B i ∩ B j) (fun _ => (1 : ℝ)) ω else 0) / 2 :=
      funext hPairB_eq
    rw [this]
    refine MeasureTheory.Integrable.div_const ?_ 2
    refine integrable_finset_sum_prob μ _ _ fun i _ =>
      integrable_finset_sum_prob μ _ _ fun j _ => by
        by_cases hij : i = j
        · simp [hij]
        · simp [hij]; exact integrable_indicator_one_prob μ ((hB i).inter (hB j))
  have hIntP12 : MeasureTheory.Integrable (fun ω => (N1 ω : ℝ) * (N2 ω : ℝ)) μ := by
    have : (fun ω => (N1 ω : ℝ) * (N2 ω : ℝ)) =
        fun ω => ∑ i : ι₁, ∑ j : ι₂, Set.indicator (A i ∩ B j) (fun _ => (1 : ℝ)) ω :=
      funext hPairAB_eq
    rw [this]
    exact integrable_finset_sum_prob μ _ _ fun i _ =>
      integrable_finset_sum_prob μ _ _ fun j _ =>
        integrable_indicator_one_prob μ ((hA i).inter (hB j))
  have hMeasUA : MeasurableSet (⋃ i : ι₁, A i) := MeasurableSet.iUnion hA
  have hMeasUAB : MeasurableSet ((⋃ i : ι₁, A i) ∪ (⋃ j : ι₂, B j)) :=
    hMeasUA.union (MeasurableSet.iUnion hB)
  have hIntUA : MeasureTheory.Integrable indUA μ := integrable_indicator_one_prob μ hMeasUA
  have hIntUAB : MeasureTheory.Integrable indUAB μ := integrable_indicator_one_prob μ hMeasUAB
  have hExpN1 : ∫ ω, (N1 ω : ℝ) ∂μ = E1A := by
    simp_rw [hN1_eq]
    rw [integral_finset_sum_prob μ _ _ fun i _ => integrable_indicator_one_prob μ (hA i)]
    refine Finset.sum_congr rfl fun i _ => integral_indicator_one_prob μ (hA i)
  have hExpN2 : ∫ ω, (N2 ω : ℝ) ∂μ = E1B := by
    simp_rw [hN2_eq]
    rw [integral_finset_sum_prob μ _ _ fun j _ => integrable_indicator_one_prob μ (hB j)]
    refine Finset.sum_congr rfl fun j _ => integral_indicator_one_prob μ (hB j)
  have hExpP1 : ∫ ω, (N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2 ∂μ = E2A := by
    simp_rw [hPairA_eq]
    rw [MeasureTheory.integral_div]
    congr 1
    rw [integral_finset_sum_prob μ _ _ fun i _ =>
      integrable_finset_sum_prob μ _ _ fun j _ => by
        by_cases hij : i = j
        · simp [hij]
        · simp [hij]; exact integrable_indicator_one_prob μ ((hA i).inter (hA j))]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_finset_sum_prob μ _ _ fun j _ => by
      by_cases hij : i = j
      · simp [hij]
      · simp [hij]; exact integrable_indicator_one_prob μ ((hA i).inter (hA j))]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases hij : i = j
    · simp [hij]
    · simp [hij]; exact integral_indicator_one_prob μ ((hA i).inter (hA j))
  have hExpP2 : ∫ ω, (N2 ω : ℝ) * ((N2 ω : ℝ) - 1) / 2 ∂μ = E2B := by
    simp_rw [hPairB_eq]
    rw [MeasureTheory.integral_div]
    congr 1
    rw [integral_finset_sum_prob μ _ _ fun i _ =>
      integrable_finset_sum_prob μ _ _ fun j _ => by
        by_cases hij : i = j
        · simp [hij]
        · simp [hij]; exact integrable_indicator_one_prob μ ((hB i).inter (hB j))]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_finset_sum_prob μ _ _ fun j _ => by
      by_cases hij : i = j
      · simp [hij]
      · simp [hij]; exact integrable_indicator_one_prob μ ((hB i).inter (hB j))]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases hij : i = j
    · simp [hij]
    · simp [hij]; exact integral_indicator_one_prob μ ((hB i).inter (hB j))
  have hExpP12 : ∫ ω, (N1 ω : ℝ) * (N2 ω : ℝ) ∂μ = E2AB := by
    simp_rw [hPairAB_eq]
    rw [integral_finset_sum_prob μ _ _ fun i _ =>
      integrable_finset_sum_prob μ _ _ fun j _ =>
        integrable_indicator_one_prob μ ((hA i).inter (hB j))]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_finset_sum_prob μ _ _ fun j _ =>
      integrable_indicator_one_prob μ ((hA i).inter (hB j))]
    refine Finset.sum_congr rfl fun j _ =>
      integral_indicator_one_prob μ ((hA i).inter (hB j))
  have hExpUA : ∫ ω, indUA ω ∂μ = PuA := integral_indicator_one_prob μ hMeasUA
  have hExpUAB : ∫ ω, indUAB ω ∂μ = PuAB := integral_indicator_one_prob μ hMeasUAB
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Dawson–Sankoff
    intro k hk
    have hk_pos : (0 : ℝ) < (k : ℝ) := by exact_mod_cast hk
    have hk1_pos : (0 : ℝ) < (k : ℝ) + 1 := by linarith
    have hpt : ∀ ω,
        (2 / ((k : ℝ) + 1)) * (N1 ω : ℝ) -
          (2 / ((k : ℝ) * ((k : ℝ) + 1))) * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2) ≤ indUA ω := by
      intro ω
      rw [← hUA_eq ω]
      set n := N1 ω
      by_cases hn : n = 0
      · simp [hn]
      · have hn_pos : 0 < n := Nat.pos_of_ne_zero hn
        simp only [hn_pos, ↓reduceIte]
        have hZ : (0 : ℤ) ≤ ((n : ℤ) - (k : ℤ)) * ((n : ℤ) - (k : ℤ) - 1) := by
          by_cases hnk : (n : ℤ) ≤ (k : ℤ)
          · exact mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
          · exact mul_nonneg (by omega) (by omega)
        have hR : (0 : ℝ) ≤ ((n : ℝ) - (k : ℝ)) * ((n : ℝ) - (k : ℝ) - 1) := by
          exact_mod_cast hZ
        have hdiff : 1 - ((2 / ((k : ℝ) + 1)) * (n : ℝ) -
            (2 / ((k : ℝ) * ((k : ℝ) + 1))) * ((n : ℝ) * ((n : ℝ) - 1) / 2)) =
            ((n : ℝ) - (k : ℝ)) * ((n : ℝ) - (k : ℝ) - 1) / ((k : ℝ) * ((k : ℝ) + 1)) := by
          field_simp [ne_of_gt hk_pos, ne_of_gt hk1_pos]; ring
        have hnn : 0 ≤ ((n : ℝ) - (k : ℝ)) * ((n : ℝ) - (k : ℝ) - 1) / ((k : ℝ) * ((k : ℝ) + 1)) :=
          div_nonneg hR (le_of_lt (mul_pos hk_pos hk1_pos))
        linarith
    have hI1 : MeasureTheory.Integrable (fun ω => (2 / ((k : ℝ) + 1)) * (N1 ω : ℝ)) μ :=
      hIntN1.const_mul (2 / ((k : ℝ) + 1))
    have hI2 : MeasureTheory.Integrable
        (fun ω => (2 / ((k : ℝ) * ((k : ℝ) + 1))) * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2)) μ :=
      hIntP1.const_mul (2 / ((k : ℝ) * ((k : ℝ) + 1)))
    have hmono : ∫ ω, ((2 / ((k : ℝ) + 1)) * (N1 ω : ℝ) -
        (2 / ((k : ℝ) * ((k : ℝ) + 1))) * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2)) ∂μ ≤
        ∫ ω, indUA ω ∂μ :=
      MeasureTheory.integral_mono (hI1.sub hI2) hIntUA hpt
    have hsub : ∫ ω, ((2 / ((k : ℝ) + 1)) * (N1 ω : ℝ) -
        (2 / ((k : ℝ) * ((k : ℝ) + 1))) * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2)) ∂μ =
        (∫ ω, (2 / ((k : ℝ) + 1)) * (N1 ω : ℝ) ∂μ) -
        (∫ ω, (2 / ((k : ℝ) * ((k : ℝ) + 1))) * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2) ∂μ) :=
      MeasureTheory.integral_sub hI1 hI2
    rw [hsub, MeasureTheory.integral_const_mul, MeasureTheory.integral_const_mul,
        hExpN1, hExpP1, hExpUA] at hmono
    exact hmono
  · -- (2) Chung–Erdős via `(1 - c * n)^2 ≥ 0`
    intro hden_pos
    set c := E1A / (E1A + 2 * E2A)
    have hpt : ∀ ω,
        (2 * c - c ^ 2) * (N1 ω : ℝ) - (2 * c ^ 2) * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2) ≤ indUA ω := by
      intro ω
      rw [← hUA_eq ω]
      set n := N1 ω
      by_cases hn : n = 0
      · simp [hn]
      · have hn_pos : 0 < n := Nat.pos_of_ne_zero hn
        simp only [hn_pos, ↓reduceIte]
        have hsq : 0 ≤ (1 - c * (n : ℝ)) ^ 2 := sq_nonneg _
        linarith
    have hI1 : MeasureTheory.Integrable (fun ω => (2 * c - c ^ 2) * (N1 ω : ℝ)) μ :=
      hIntN1.const_mul (2 * c - c ^ 2)
    have hI2 : MeasureTheory.Integrable
        (fun ω => (2 * c ^ 2) * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2)) μ :=
      hIntP1.const_mul (2 * c ^ 2)
    have hmono : ∫ ω, ((2 * c - c ^ 2) * (N1 ω : ℝ) -
        (2 * c ^ 2) * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2)) ∂μ ≤
        ∫ ω, indUA ω ∂μ :=
      MeasureTheory.integral_mono (hI1.sub hI2) hIntUA hpt
    have hsub : ∫ ω, ((2 * c - c ^ 2) * (N1 ω : ℝ) -
        (2 * c ^ 2) * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2)) ∂μ =
        (∫ ω, (2 * c - c ^ 2) * (N1 ω : ℝ) ∂μ) -
        (∫ ω, (2 * c ^ 2) * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2) ∂μ) :=
      MeasureTheory.integral_sub hI1 hI2
    rw [hsub, MeasureTheory.integral_const_mul, MeasureTheory.integral_const_mul,
        hExpN1, hExpP1, hExpUA] at hmono
    have heq : (2 * c - c ^ 2) * E1A - (2 * c ^ 2) * E2A = E1A ^ 2 / (E1A + 2 * E2A) := by
      dsimp only [c]
      field_simp [ne_of_gt hden_pos]; ring
    linarith
  · -- (3) 2-Variable Boros–Prékopa
    intro α₁ α₂ β₁₁ β₂₂ β₁₂ hpt_nat
    have hpt : ∀ ω,
        α₁ * (N1 ω : ℝ) + α₂ * (N2 ω : ℝ) -
          β₁₁ * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2) -
          β₂₂ * ((N2 ω : ℝ) * ((N2 ω : ℝ) - 1) / 2) -
          β₁₂ * ((N1 ω : ℝ) * (N2 ω : ℝ)) ≤ indUAB ω := by
      intro ω
      rw [← hUAB_eq ω]
      exact hpt_nat (N1 ω) (N2 ω)
    have hI1 : MeasureTheory.Integrable (fun ω => α₁ * (N1 ω : ℝ)) μ := hIntN1.const_mul α₁
    have hI2 : MeasureTheory.Integrable (fun ω => α₂ * (N2 ω : ℝ)) μ := hIntN2.const_mul α₂
    have hI3 : MeasureTheory.Integrable (fun ω => β₁₁ * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2)) μ :=
      hIntP1.const_mul β₁₁
    have hI4 : MeasureTheory.Integrable (fun ω => β₂₂ * ((N2 ω : ℝ) * ((N2 ω : ℝ) - 1) / 2)) μ :=
      hIntP2.const_mul β₂₂
    have hI5 : MeasureTheory.Integrable (fun ω => β₁₂ * ((N1 ω : ℝ) * (N2 ω : ℝ))) μ :=
      hIntP12.const_mul β₁₂
    have hI12 : MeasureTheory.Integrable (fun ω => α₁ * (N1 ω : ℝ) + α₂ * (N2 ω : ℝ)) μ :=
      hI1.add hI2
    have hI123 : MeasureTheory.Integrable (fun ω =>
        α₁ * (N1 ω : ℝ) + α₂ * (N2 ω : ℝ) -
          β₁₁ * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2)) μ :=
      hI12.sub hI3
    have hI1234 : MeasureTheory.Integrable (fun ω =>
        α₁ * (N1 ω : ℝ) + α₂ * (N2 ω : ℝ) -
          β₁₁ * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2) -
          β₂₂ * ((N2 ω : ℝ) * ((N2 ω : ℝ) - 1) / 2)) μ :=
      hI123.sub hI4
    have hIntLHS : MeasureTheory.Integrable (fun ω =>
        α₁ * (N1 ω : ℝ) + α₂ * (N2 ω : ℝ) -
          β₁₁ * ((N1 ω : ℝ) * ((N1 ω : ℝ) - 1) / 2) -
          β₂₂ * ((N2 ω : ℝ) * ((N2 ω : ℝ) - 1) / 2) -
          β₁₂ * ((N1 ω : ℝ) * (N2 ω : ℝ))) μ :=
      hI1234.sub hI5
    have hmono := MeasureTheory.integral_mono hIntLHS hIntUAB hpt
    rw [MeasureTheory.integral_sub hI1234 hI5,
        MeasureTheory.integral_sub hI123 hI4,
        MeasureTheory.integral_sub hI12 hI3,
        MeasureTheory.integral_add hI1 hI2,
        MeasureTheory.integral_const_mul, MeasureTheory.integral_const_mul,
        MeasureTheory.integral_const_mul, MeasureTheory.integral_const_mul,
        MeasureTheory.integral_const_mul,
        hExpN1, hExpN2, hExpP1, hExpP2, hExpP12, hExpUAB] at hmono
    exact hmono

/-! ### Shared Interval Constants & Helpers for Theorems 9, 10, 11 -/

private def normP1IvOf (d : ℕ) : Iv :=
  Iv.divPos (Iv.ofInt (doubleFactEven (d - 1) : ℤ))
    (Iv.mulIntNonneg (doubleFactOdd (d - 1) : ℤ) Iv.pi)

private def normP2IvOf (d : ℕ) : Iv :=
  Iv.divPos (Iv.ofInt (2 * (d : ℤ) - 2)) Iv.pi

private lemma normP1IvOf_sound (d : ℕ) (_hd : 1 ≤ d) :
    0 ≤ (normP1IvOf d).1 ∧
    Iv.Contains ((doubleFactEven (d - 1) : ℝ) / ((doubleFactOdd (d - 1) : ℝ) * Real.pi))
      (normP1IvOf d) := by
  have hpi := iv_pi_sound
  have hpi_pos := iv_pi_lo_pos
  have hdfo_pos : (0 : ℤ) < (doubleFactOdd (d - 1) : ℤ) := by
    have : 0 < doubleFactOdd (d - 1) := by
      unfold doubleFactOdd
      exact Finset.prod_pos fun i hi => by have := (Finset.mem_Icc.mp hi).1; omega
    exact_mod_cast this
  have hden_pos : (0 : ℤ) < (Iv.mulIntNonneg (doubleFactOdd (d - 1) : ℤ) Iv.pi).1 := by
    dsimp only [Iv.mulIntNonneg]; exact mul_pos hdfo_pos hpi_pos
  have hden_iv : Iv.Contains ((doubleFactOdd (d - 1) : ℝ) * Real.pi)
      (Iv.mulIntNonneg (doubleFactOdd (d - 1) : ℤ) Iv.pi) := by
    have h := iv_mul_int_nonneg_sound (doubleFactOdd (d - 1) : ℤ) (le_of_lt hdfo_pos) hpi
    simpa only [Int.cast_natCast] using h
  have hnum_iv : Iv.Contains (doubleFactEven (d - 1) : ℝ) (Iv.ofInt (doubleFactEven (d - 1) : ℤ)) := by
    simpa only [Int.cast_natCast] using iv_ofInt_sound (doubleFactEven (d - 1) : ℤ)
  have hdiv := iv_div_pos_sound hden_pos hnum_iv hden_iv
  have hnum0 : 0 ≤ (Iv.ofInt (doubleFactEven (d - 1) : ℤ)).1 := by
    dsimp only [Iv.ofInt]; exact mul_nonneg (Int.natCast_nonneg _) (le_of_lt ivScale_pos)
  have hden2 : 0 < (Iv.mulIntNonneg (doubleFactOdd (d - 1) : ℤ) Iv.pi).2 :=
    lt_of_lt_of_le hden_pos (iv_le_of_contains hden_iv)
  exact ⟨iv_div_pos_lo_nonneg hnum0 hden2, hdiv⟩

private lemma normP2IvOf_sound (d : ℕ) (hd : 1 ≤ d) :
    0 ≤ (normP2IvOf d).1 ∧
    Iv.Contains ((2 * (d : ℝ) - 2) / Real.pi) (normP2IvOf d) := by
  have hpi := iv_pi_sound
  have hpi_pos := iv_pi_lo_pos
  have hnum_iv : Iv.Contains (2 * (d : ℝ) - 2) (Iv.ofInt (2 * (d : ℤ) - 2)) := by
    have h := iv_ofInt_sound (2 * (d : ℤ) - 2)
    simpa only [Int.cast_sub, Int.cast_mul, Int.cast_ofNat, Int.cast_natCast] using h
  have hdiv := iv_div_pos_sound hpi_pos hnum_iv hpi
  have hnum0 : 0 ≤ (Iv.ofInt (2 * (d : ℤ) - 2)).1 := by
    dsimp only [Iv.ofInt]; exact mul_nonneg (by omega) (le_of_lt ivScale_pos)
  have hpi2 : 0 < Iv.pi.2 := lt_of_lt_of_le hpi_pos (iv_le_of_contains hpi)
  exact ⟨iv_div_pos_lo_nonneg hnum0 hpi2, hdiv⟩

private lemma rat_le_of_iv_gLo {gLo p q : ℤ} {G : ℝ}
    (hq : 0 < q) (hG : (gLo : ℝ) / ivScaleR ≤ G)
    (hcheck : p * IV_SCALE ≤ q * gLo) :
    ((p : ℝ) / (q : ℝ)) ≤ G := by
  have hs := ivScaleR_pos
  have hqR : (0 : ℝ) < (q : ℝ) := by exact_mod_cast hq
  have hR : (p : ℝ) * ivScaleR ≤ (q : ℝ) * (gLo : ℝ) := by
    have h : ((p * IV_SCALE : ℤ) : ℝ) ≤ ((q * gLo : ℤ) : ℝ) := by exact_mod_cast hcheck
    simpa only [Int.cast_mul, ivScale_cast] using h
  have hle : (p : ℝ) / (q : ℝ) ≤ (gLo : ℝ) / ivScaleR := by
    rw [div_le_div_iff₀ hqR hs]; linarith
  exact le_trans hle hG

private lemma mkIvAngleEntry_rat_sound {c : ℚ} {p q : ℤ}
    (hq : 0 < q) (hlt : -q < p) (hgt : p < q) (hc : (c : ℝ) = (p : ℝ) / (q : ℝ))
    (mult nSub : ℕ) (hpos : 0 < (mkIvAngleEntry p q mult nSub).cosA.1) :
    (mkIvAngleEntry p q mult nSub).mult = mult ∧
    -1 < (c : ℝ) ∧ (c : ℝ) < 1 ∧
    Iv.Contains (Real.sqrt ((1 + (c : ℝ)) / 2)) (mkIvAngleEntry p q mult nSub).cosA ∧
    Iv.Contains (Real.sqrt ((1 - (c : ℝ)) / 2) / Real.sqrt ((1 + (c : ℝ)) / 2))
      (mkIvAngleEntry p q mult nSub).tanA := by
  have hs := mkIvAngleEntry_sound p q hq hlt hgt mult nSub
  rw [hc]
  exact ⟨rfl, hs.1, hs.2.1, hs.2.2.1, hs.2.2.2 hpos⟩

private def checkGOpt (p q : ℤ) (o : Option ℤ) : Bool :=
  match o with
  | some gLo => p * IV_SCALE ≤ q * gLo
  | none => false

private lemma checkGOpt_sound {p q : ℤ} {o : Option ℤ} (h : checkGOpt p q o = true) :
    ∃ gLo : ℤ, o = some gLo ∧ p * IV_SCALE ≤ q * gLo := by
  cases o with
  | none => simp [checkGOpt] at h
  | some gLo => exact ⟨gLo, rfl, by simpa [checkGOpt] using h⟩

private def checkLtOpt (p q : ℤ) (o : Option ℤ) : Bool :=
  match o with
  | some s => q * s < p * IV_SCALE
  | none => false

private lemma checkLtOpt_sound {p q : ℤ} {o : Option ℤ} (h : checkLtOpt p q o = true) :
    ∃ s : ℤ, o = some s ∧ q * s < p * IV_SCALE := by
  cases o with
  | none => simp [checkLtOpt] at h
  | some s => exact ⟨s, rfl, by simpa [checkLtOpt] using h⟩

/-! #### Precomputed Literal Interval Constant Caches (Kernel-Verified via `decide +kernel` / `rfl`) -/

private def piCache : Iv := (1069028584064966747859680373161870782844, 1069028584064966747859680373161870783696)
private def fact32Cache : ℤ := 263130836933693530167218012160000000
private def fact64Cache : ℤ := 126886932185884164103433389335161480802865516174545192198801894375214704230400000000000000
private def normP1_32Cache : Iv := (1073239052251713912272723992702989170109, 1073239052251713912272723992702989170966)
private def normP2_32Cache : Iv := (6715544972067198718907938103174778769574, 6715544972067198718907938103174778774928)
private def normP1_64Cache : Iv := (1526850338576347540754322299856725788430, 1526850338576347540754322299856725789648)
private def normP2_64Cache : Iv := (13647720427104307073909680661290679434942, 13647720427104307073909680661290679445820)
private def p1_32_revCache : List Iv := [(169915390423123389265967459535812213, 169915390423123389265967459535812214), (173826430013359322819064681096806400, 173826430013359322819064681096806400), (177893840276494582870278464114090036, 177893840276494582870278464114090037), (182126763427020954144958000235569944, 182126763427020954144958000235569945), (186535060437356805724851043838197760, 186535060437356805724851043838197760), (191129383303996072239839189943595740, 191129383303996072239839189943595741), (195921256294337715646299711175692370, 195921256294337715646299711175692371), (200923167519459262768442136775135817, 200923167519459262768442136775135818), (206148672416309345796819568333973998, 206148672416309345796819568333973999), (211612511010093941252195861822580578, 211612511010093941252195861822580579), (217330741175641860842546068700091733, 217330741175641860842546068700091734), (223320890540008332761498800669308500, 223320890540008332761498800669308501), (229602130186340440612406163529982968, 229602130186340440612406163529982969), (236195473955263255903457502371077355, 236195473955263255903457502371077356), (243124007925993735823531390770610176, 243124007925993735823531390770610176), (250413155635689974611912517764617849, 250413155635689974611912517764617850), (258090985815425927784671608035082240, 258090985815425927784671608035082240), (266188570954880236118557731170283487, 266188570954880236118557731170283488), (274740406948732261482112665263754182, 274740406948732261482112665263754183), (283784906551069575701235926401985194, 283784906551069575701235926401985195), (293364982539136219172870309125458850, 293364982539136219172870309125458851), (303528740595556241508949407259688960, 303528740595556241508949407259688960), (314330307277200744897535174821844169, 314330307277200744897535174821844170), (325830825492592995285090604515900157, 325830825492592995285090604515900158), (338099659282614282804935244665119372, 338099659282614282804935244665119373), (351215862281075693665726076918169600, 351215862281075693665726076918169600), (365269981306572573853403969904354407, 365269981306572573853403969904354408), (380366289983625105981509346853672481, 380366289983625105981509346853672482), (396625579898761240079943744183187163, 396625579898761240079943744183187164), (414188682773747825894518567806738193, 414188682773747825894518567806738194), (433220962941823062372535287982676150, 433220962941823062372535287982676151), (453918115143520860875181664012424533, 453918115143520860875181664012424534), (476513744439324992094005140070774974, 476513744439324992094005140070774975), (501289419190077774777042727895826432, 501289419190077774777042727895826432), (528588218639554781589389487618214482, 528588218639554781589389487618214483), (558833319440832830858051030865789468, 558833319440832830858051030865789469), (592554014954324616323892645295893285, 592554014954324616323892645295893286), (630422984185888350424591991363079109, 630422984185888350424591991363079110), (673311095130503772729692111491615948, 673311095130503772729692111491615949), (722370480719473353416250285995021126, 722370480719473353416250285995021127), (779165040931985553392446702242842800, 779165040931985553392446702242842801), (845884311004344703534018832367881462, 845884311004344703534018832367881463), (925712354207352125772294202695239972, 925712354207352125772294202695239973), (1023505556754385222135931436415865323, 1023505556754385222135931436415865324), (1147141968965064383464929380789886414, 1147141968965064383464929380789886415), (1310506474717522691595302735487663666, 1310506474717522691595302735487663667), (1541133908156424200468182098875761827, 1541133908156424200468182098875761828), (1904565486497789907444260862491239989, 1904565486497789907444260862491239990), (2617556668622603565102881595628986241, 2617556668622603565102881595628986242), (5401307411443467674021819165583622404, 5401307411443467674021819165583622405)]
private def p1_32_tailCache : Iv := (166152233616819858988359223162043611, 166152233616819858988359223162043612)
private def p1_64_revCache : List Iv := [(93926062909521893592688579515217850, 93926062909521893592688579515217850), (95413983174093386662891140499104000, 95413983174093386662891140499104000), (96943647988007935618793427149974097, 96943647988007935618793427149974098), (98516802167328141450332276312266752, 98516802167328141450332276312266752), (100135290134141743265573456346038056, 100135290134141743265573456346038057), (101801063267911551033839727185613719, 101801063267911551033839727185613720), (103516187931318734493626904186841568, 103516187931318734493626904186841569), (105282854245282788667016243017091471, 105282854245282788667016243017091472), (107103385697593191981249463496559080, 107103385697593191981249463496559081), (108980249680814025276697671299497984, 108980249680814025276697671299497984), (110916069068078143234960308053012392, 110916069068078143234960308053012393), (112913634950375968685704248461171013, 112913634950375968685704248461171014), (114975920676330062857123212883694153, 114975920676330062857123212883694154), (117106097355668522070612119655652195, 117106097355668522070612119655652196), (119307551011196638833050895926929994, 119307551011196638833050895926929995), (121583901591657180763647826601181184, 121583901591657180763647826601181184), (123939024090242745866508001320144473, 123939024090242745866508001320144474), (126377072051627373351283795773358080, 126377072051627373351283795773358080), (128902503795380127362869817518325760, 128902503795380127362869817518325760), (131520111736938208644710643812185517, 131520111736938208644710643812185518), (134235055250713520503328919448757938, 134235055250713520503328919448757939), (137052897595569575733796511573606400, 137052897595569575733796511573606400), (139979647513556927141995232729596991, 139979647513556927141995232729596992), (143021806221841412155688217265197271, 143021806221841412155688217265197272), (146186420649485186468908252370188515, 146186420649485186468908252370188516), (149481143930563426238043881398599680, 149481143930563426238043881398599680), (152914304359907183516494252675043751, 152914304359907183516494252675043752), (156494984256361394845271862704515754, 156494984256361394845271862704515755), (160233110472163515311390767940178105, 160233110472163515311390767940178106), (164139558650543994236191243515183519, 164139558650543994236191243515183520), (168226273786027623970054050395717632, 168226273786027623970054050395717632), (172506410208238055358666515215158595, 172506410208238055358666515215158596), (176994494823402041817051475699612580, 176994494823402041817051475699612581), (181706618352336151773884037872853295, 181706618352336151773884037872853296), (186660660458724908081561598649434112, 186660660458724908081561598649434112), (191876556147218824431985445428002816, 191876556147218824431985445428002816), (197376612737001053221666554447557301, 197376612737001053221666554447557302), (203185889234433630679622184829589877, 203185889234433630679622184829589878), (209332653249431253954108488934796190, 209332653249431253954108488934796191), (215848935022233977157953009305980164, 215848935022233977157953009305980165), (222771204075425154267974825930953289, 222771204075425154267974825930953290), (230141202094892546531913483928177054, 230141202094892546531913483928177055), (238006976773379452280827486042941260, 238006976773379452280827486042941261), (246424176860177101824817119167068947, 246424176860177101824817119167068948), (255457690573030096210391691521521161, 255457690573030096210391691521521162), (265183740952267450300764024765153280, 265183740952267450300764024765153280), (275692597541156841881245305136380544, 275692597541156841881245305136380545), (287092131742947355485208065756926537, 287092131742947355485208065756926538), (299512546056964708200119868868575541, 299512546056964708200119868868575542), (313112766455277673170784855722891381, 313112766455277673170784855722891382), (328089239155585726503758992314753816, 328089239155585726503758992314753817), (344688283208724776815859120466238577, 344688283208724776815859120466238578), (363223838570677393953241743368131672, 363223838570677393953241743368131673), (384103644873106179073985432730116480, 384103644873106179073985432730116481), (407869046936845498867678732908753425, 407869046936845498867678732908753426), (435257712520626412584746088839105288, 435257712520626412584746088839105289), (467306717268134486567744669629808640, 467306717268134486567744669629808640), (505530860099050451662884068138535304, 505530860099050451662884068138535305), (552251199687617925612912645548128771, 552251199687617925612912645548128772), (611250830178464963452115655457384732, 611250830178464963452115655457384733), (689229331147734156320492549774993483, 689229331147734156320492549774993484), (799535636562355412272966652800207263, 799535636562355412272966652800207264), (974090745002686441211950212113840299, 974090745002686441211950212113840300), (1318923902794335129703002354386698494, 1318923902794335129703002354386698495), (2679388715912901287113185885289513476, 2679388715912901287113185885289513477)]
private def p1_64_tailCache : Iv := (92478235241206904810879701381415479, 92478235241206904810879701381415480)
private def bm30Cache : List Iv := [(10976850545836724627850793788121555208, 10976850545836724627850793788121555209), (10290797386721929338610119176363958007, 10290797386721929338610119176363958008), (9043428006513210630899801700441054006, 9043428006513210630899801700441054007), (7447528946540291107799836694480868005, 7447528946540291107799836694480868006), (5745236615902510283159874021456669604, 5745236615902510283159874021456669605), (4149337555929590760059909015496483603, 4149337555929590760059909015496483604), (2803606456709182945986425010470597029, 2803606456709182945986425010470597030), (1770698814763694492201952638191956018, 1770698814763694492201952638191956019), (1044258275373460854375510530215768933, 1044258275373460854375510530215768934), (574342051455403469906530791618672913, 574342051455403469906530791618672914), (294175197086913972391149917658344663, 294175197086913972391149917658344664), (140083427184244748757690436980164125, 140083427184244748757690436980164126), (61897328290712795962700425642398101, 61897328290712795962700425642398102), (25321634300746143802922901399162859, 25321634300746143802922901399162860), (9565950735837432103326429417461524, 9565950735837432103326429417461525), (3327287212465193775070062406073573, 3327287212465193775070062406073574), (1061900174191019289915977363640502, 1061900174191019289915977363640503), (309720884139047292892160064395146, 309720884139047292892160064395147), (82170846812400302195879200757896, 82170846812400302195879200757897), (19721003234976072527011008181895, 19721003234976072527011008181896), (4253549717347780348963158627467, 4253549717347780348963158627468), (817990330259188528646761274512, 817990330259188528646761274513), (138904018345899938826808518313, 138904018345899938826808518314), (20578373088281472418786447157, 20578373088281472418786447158), (2619065665781278307845547820, 2619065665781278307845547821), (280614178476565532983451552, 280614178476565532983451553), (24615278813733818682758908, 24615278813733818682758909), (1697605435429918529845441, 1697605435429918529845442), (86318920445589077788751, 86318920445589077788752), (2877297348186302592958, 2877297348186302592959), (47168808986660698245, 47168808986660698246)]
private def bm29Cache : List Iv := [(11342745564031282115445820247725607048, 11342745564031282115445820247725607049), (10610955527642167140255767328517503367, 10610955527642167140255767328517503368), (9284586086686896247723796412452815446, 9284586086686896247723796412452815447), (7596479525471096929955833428370485365, 7596479525471096929955833428370485366), (5809072578301427064083872621695077044, 5809072578301427064083872621695077045), (4149337555929590760059909015496483603, 4149337555929590760059909015496483604), (2766225037286393840039939343664322402, 2766225037286393840039939343664322403), (1719545293448298873538340673088632844, 1719545293448298873538340673088632845), (995526222522699347837986705472366383, 995526222522699347837986705472366384), (536052581358376571912762072177428052, 536052581358376571912762072177428053), (268026290679188285956381036088714026, 268026290679188285956381036088714027), (124207305436697010565152187455745524, 124207305436697010565152187455745525), (53231702330013004527922366052462367, 53231702330013004527922366052462368), (21045091618842350627318144718415354, 21045091618842350627318144718415355), (7652760588669945682661143533969219, 7652760588669945682661143533969220), (2550920196223315227553714511323073, 2550920196223315227553714511323074), (776367016241878547516347894750500, 776367016241878547516347894750501), (214739813003072789738564311313968, 214739813003072789738564311313969), (53684953250768197434641077828492, 53684953250768197434641077828493), (12051724199152044322062282777824, 12051724199152044322062282777825), (2410344839830408864412456555564, 2410344839830408864412456555565), (425354971734778034896315862746, 425354971734778034896315862747), (65439226420735082291740901961, 65439226420735082291740901962), (8642916697078218415890307806, 8642916697078218415890307807), (960324077453135379543367534, 960324077453135379543367535), (87302188859375943594851594, 87302188859375943594851595), (6235870632812567399632256, 6235870632812567399632257), (328203717516450915770118, 328203717516450915770119), (11317369569532790198969, 11317369569532790198970), (191819823212420172863, 191819823212420172864)]
private def bm62Cache : List Iv := [(5401307411443467674021819165583622404, 5401307411443467674021819165583622405), (5232516554835859309208637316659134203, 5232516554835859309208637316659134204), (4910515536076729505565028866403187483, 4910515536076729505565028866403187484), (4464105032797026823240935333093806803, 4464105032797026823240935333093806804), (3931077566194396754794256487351262707, 3931077566194396754794256487351262708), (3352977924106985467324512886270194662, 3352977924106985467324512886270194663), (2769851328610118429528945427788421677, 2769851328610118429528945427788421678), (2215881062888094743623156342230737341, 2215881062888094743623156342230737342), (1716527583927397336609487307361838786, 1716527583927397336609487307361838787), (1287395687945548002457115480521379089, 1287395687945548002457115480521379090), (934684540563206083975713979008672489, 934684540563206083975713979008672490), (656805352828198869820771985249337425, 656805352828198869820771985249337426), (446627639923175231478124949969549449, 446627639923175231478124949969549450), (293833973633667915446134835506282532, 293833973633667915446134835506282533), (186985255948697764374813077140361611, 186985255948697764374813077140361612), (115067849814583239615269585932530222, 115067849814583239615269585932530223), (68458087864372307112881905554796461, 68458087864372307112881905554796462), (39363400522014076589907095694007965, 39363400522014076589907095694007966), (21868555845563375883281719830004425, 21868555845563375883281719830004426), (11734347039082787059321898445368228, 11734347039082787059321898445368229), (6079240032295901729528212447600407, 6079240032295901729528212447600408), (3039620016147950864764106223800203, 3039620016147950864764106223800204), (1466169654847835123003863002068333, 1466169654847835123003863002068334), (681939374347830289769238605613178, 681939374347830289769238605613179), (305696960914544612655175926654183, 305696960914544612655175926654184), (132005505849462446373825968327942, 132005505849462446373825968327943), (54878693443034949616084953125099, 54878693443034949616084953125100), (21951477377213979846433981250039, 21951477377213979846433981250040), (8442875914313069171705377403861, 8442875914313069171705377403862), (3120193272680916867804161214470, 3120193272680916867804161214471), (1107165354822260824059541076102, 1107165354822260824059541076103), (376907354833110067764950153566, 376907354833110067764950153567), (122990821050804337902246892216, 122990821050804337902246892217), (38434631578376355594452153817, 38434631578376355594452153818), (11490766141988807342671262481, 11490766141988807342671262482), (3283076040568230669334646423, 3283076040568230669334646424), (895384374700426546182176297, 895384374700426546182176298), (232799937422110902007365837, 232799937422110902007365838), (57623746886661114358258870, 57623746886661114358258871), (13558528679214379849002087, 13558528679214379849002088), (3027632617688647927447068, 3027632617688647927447069), (640460746049521676959956, 640460746049521676959957), (128092149209904335391991, 128092149209904335391992), (24168330039604591583394, 24168330039604591583395), (4291572623855020935369, 4291572623855020935370), (715262103975836822561, 715262103975836822562), (111554640069625926454, 111554640069625926455), (16226129464672862029, 16226129464672862030), (2192720197928765139, 2192720197928765140), (274090024741095642, 274090024741095643), (31532480722426932, 31532480722426933), (3319208497097571, 3319208497097572), (317489508418028, 317489508418029), (27369785208450, 27369785208451), (2105368092957, 2105368092958), (142736819861, 142736819862), (8396283521, 8396283522), (419814176, 419814177), (17347693, 17347694), (568776, 568777), (13872, 13873), (223, 224), (1, 2)]
private def bm61Cache : List Iv := [(5488425272918362313925396894060777604, 5488425272918362313925396894060777605), (5314189549968573034118241437106467203, 5314189549968573034118241437106467204), (4982052703095537219485851347287313003, 4982052703095537219485851347287313004), (4522170915117487629994849684460791803, 4522170915117487629994849684460791804), (3974028986012337614237898207556453402, 3974028986012337614237898207556453403), (3380890331383630507635226833294296178, 3380890331383630507635226833294296179), (2784262625845342770993716215654126264, 2784262625845342770993716215654126265), (2219339774224548585574701331318506442, 2219339774224548585574701331318506443), (1712062111544651766014769598445704970, 1712062111544651766014769598445704971), (1278018195941782304208208291797498076, 1278018195941782304208208291797498077), (923013141513509441928150432964859721, 923013141513509441928150432964859722), (644844797495739473127885918920655422, 644844797495739473127885918920655423), (435705944253878022383706701973415825, 435705944253878022383706701973415826), (284661216912533641290688378622631672, 284661216912533641290688378622631673), (179786031734231773446750554919556845, 179786031734231773446750554919556846), (109739525863751861714250338717132100, 109739525863751861714250338717132101), (64718181919648533831480968987026623, 64718181919648533831480968987026624), (36864787169420050916666374739445545, 36864787169420050916666374739445546), (20275632943181028004166506106695049, 20275632943181028004166506106695050), (10763607611812150668878515587504779, 10763607611812150668878515587504780), (5513067313367199123084117739941472, 5513067313367199123084117739941473), (2723322407807893542728299124549402, 2723322407807893542728299124549403), (1296820194194235020346809106928286, 1296820194194235020346809106928287), (595011618512649009335594766708272, 595011618512649009335594766708273), (262912110505589097148286059708306, 262912110505589097148286059708307), (111813196421917202235477979416176, 111813196421917202235477979416177), (45741762172602491823604627942981, 45741762172602491823604627942982), (17988333438663901278945640202295, 17988333438663901278945640202296), (6795592632384140483157241854200, 6795592632384140483157241854201), (2464335789765677318068010782292, 2464335789765677318068010782293), (857160274701105154110612446014, 857160274701105154110612446015), (285720091567035051370204148671, 285720091567035051370204148672), (91187263266075016394746004895, 91187263266075016394746004896), (27836111944380794478396148862, 27836111944380794478396148863), (8118865983777731722865543418, 8118865983777731722865543419), (2259890531566997489869790436, 2259890531566997489869790437), (599562794089203415679740319, 599562794089203415679740320), (151404745982122074666601090, 151404745982122074666601091), (36337139035709297919984261, 36337139035709297919984262), (8274794037834790615441960, 8274794037834790615441961), (1784759498356523466075716, 1784759498356523466075717), (363883004519291192112524, 363883004519291192112525), (69977500869094460021639, 69977500869094460021640), (12662595395359949908677, 12662595395359949908678), (2150252048268670739209, 2150252048268670739210), (341628830098760771650, 341628830098760771651), (50611678533149743948, 50611678533149743949), (6964909889882992286, 6964909889882992287), (886443076894199018, 886443076894199019), (103817657654275560, 103817657654275561), (11123320462958095, 11123320462958096), (1082801107013619, 1082801107013620), (94982553246808, 94982553246809), (7433417210619, 7433417210620), (512649462801, 512649462802), (30671335381, 30671335382), (1559559426, 1559559427), (65527706, 65527707), (2184256, 2184257), (54155, 54156), (887, 888), (7, 8)]

private lemma piCache_eq : Iv.pi = piCache := by decide +kernel
private lemma fact32Cache_eq : (Nat.factorial 32 : ℤ) = fact32Cache := by decide +kernel
private lemma fact64Cache_eq : (Nat.factorial 64 : ℤ) = fact64Cache := by decide +kernel
private lemma normP1_32Cache_eq : normP1IvOf 32 = normP1_32Cache := by
  unfold normP1IvOf; rw [piCache_eq]; decide +kernel
private lemma normP2_32Cache_eq : normP2IvOf 32 = normP2_32Cache := by
  unfold normP2IvOf; rw [piCache_eq]; decide +kernel
private lemma normP1_64Cache_eq : normP1IvOf 64 = normP1_64Cache := by
  unfold normP1IvOf; rw [piCache_eq]; decide +kernel
private lemma normP2_64Cache_eq : normP2IvOf 64 = normP2_64Cache := by
  unfold normP2IvOf; rw [piCache_eq]; decide +kernel
private lemma p1_32_revCache_eq : (ivP1Coeffs 32 50).1 = p1_32_revCache := by decide +kernel
private lemma p1_32_tailCache_eq : (ivP1Coeffs 32 50).2 = p1_32_tailCache := by decide +kernel
private lemma p1_64_revCache_eq : (ivP1Coeffs 64 65).1 = p1_64_revCache := by decide +kernel
private lemma p1_64_tailCache_eq : (ivP1Coeffs 64 65).2 = p1_64_tailCache := by decide +kernel
private lemma bm30Cache_eq : ivBernsteinCoeffs (32 - 2) = bm30Cache := by decide +kernel
private lemma bm29Cache_eq : ivBernsteinCoeffs (32 - 3) = bm29Cache := by decide +kernel
private lemma bm30LitCache_eq : ivBernsteinCoeffs 30 = bm30Cache := bm30Cache_eq
private lemma bm29LitCache_eq : ivBernsteinCoeffs 29 = bm29Cache := bm29Cache_eq
private lemma bm62Cache_eq : ivBernsteinCoeffs (64 - 2) = bm62Cache := by decide +kernel
private lemma bm61Cache_eq : ivBernsteinCoeffs (64 - 3) = bm61Cache := by decide +kernel

private def bw64H2Cache : Iv := (481231938336009023090067544955250113854, 481231938336009023090067544955250113855)
private def bw64HCache : Iv := (404666211852346594250993303657235475948, 404666211852346594250993303657235475950)
private def bw64AnglesCache : List IvAngleEntry := [{ cosA := (294693174213430241384087455685767077316, 294693174213430241384087455685767077317), tanA := (196462116142286827589391637123844718210, 196462116142286827589391637123844718212), mult := 5208, nSub := 8 },
   { cosA := (269016831765825801719526439316123156306, 269016831765825801719526439316123156307), tanA := (263581588018567255262529657491153762702, 263581588018567255262529657491153762706), mult := 666624, nSub := 6 },
   { cosA := (255211775190703847597530955573826158592, 255211775190703847597530955573826158592), tanA := (300100839471078337358419954246233929116, 300100839471078337358419954246233929118), mult := 2097152, nSub := 4 },
   { cosA := (240615969168004511545033772477625056927, 240615969168004511545033772477625056928), tanA := (340282366920938463463374607431768211454, 340282366920938463463374607431768211458), mult := 4156110, nSub := 3 },
   { cosA := (225075629603308753018814965684675446837, 225075629603308753018814965684675446838), tanA := (385843936462815005175111369745157908862, 385843936462815005175111369745157908865), mult := 2097152, nSub := 2 },
   { cosA := (208379541855705147060497221923602346553, 208379541855705147060497221923602346554), tanA := (439302646697612092104216095818589604506, 439302646697612092104216095818589604510), mult := 666624, nSub := 1 },
   { cosA := (170141183460469231731687303715884105728, 170141183460469231731687303715884105728), tanA := (589386348426860482768174911371534154632, 589386348426860482768174911371534154634), mult := 5208, nSub := 1 }]
private def bw128H2Cache : Iv := (680564733841876926926749214863536422912, 680564733841876926926749214863536422912)
private def bw128HCache : Iv := (481231938336009023090067544955250113854, 481231938336009023090067544955250113855)
private def bw128AnglesMonoCache : List IvAngleEntry := [{ cosA := (294693174213430241384087455685767077316, 294693174213430241384087455685767077317), tanA := (196462116142286827589391637123844718210, 196462116142286827589391637123844718212), mult := 21336, nSub := 6 },
   { cosA := (269016831765825801719526439316123156306, 269016831765825801719526439316123156307), tanA := (263581588018567255262529657491153762702, 263581588018567255262529657491153762706), mult := 12094464, nSub := 5 },
   { cosA := (255211775190703847597530955573826158592, 255211775190703847597530955573826158592), tanA := (300100839471078337358419954246233929116, 300100839471078337358419954246233929118), mult := 266338304, nSub := 3 },
   { cosA := (240615969168004511545033772477625056927, 240615969168004511545033772477625056928), tanA := (340282366920938463463374607431768211454, 340282366920938463463374607431768211458), mult := 703322190, nSub := 2 },
   { cosA := (225075629603308753018814965684675446837, 225075629603308753018814965684675446838), tanA := (385843936462815005175111369745157908862, 385843936462815005175111369745157908865), mult := 266338304, nSub := 1 },
   { cosA := (208379541855705147060497221923602346553, 208379541855705147060497221923602346554), tanA := (439302646697612092104216095818589604506, 439302646697612092104216095818589604510), mult := 12094464, nSub := 1 },
   { cosA := (170141183460469231731687303715884105728, 170141183460469231731687303715884105728), tanA := (589386348426860482768174911371534154632, 589386348426860482768174911371534154634), mult := 21336, nSub := 1 }]
private def bw128AnglesLCCache : List IvAngleEntry := [{ cosA := (294693174213430241384087455685767077316, 294693174213430241384087455685767077317), tanA := (196462116142286827589391637123844718210, 196462116142286827589391637123844718212), mult := 21336, nSub := 5 },
   { cosA := (269016831765825801719526439316123156306, 269016831765825801719526439316123156307), tanA := (263581588018567255262529657491153762702, 263581588018567255262529657491153762706), mult := 12094464, nSub := 4 },
   { cosA := (255211775190703847597530955573826158592, 255211775190703847597530955573826158592), tanA := (300100839471078337358419954246233929116, 300100839471078337358419954246233929118), mult := 266338304, nSub := 3 },
   { cosA := (240615969168004511545033772477625056927, 240615969168004511545033772477625056928), tanA := (340282366920938463463374607431768211454, 340282366920938463463374607431768211458), mult := 703322190, nSub := 2 },
   { cosA := (225075629603308753018814965684675446837, 225075629603308753018814965684675446838), tanA := (385843936462815005175111369745157908862, 385843936462815005175111369745157908865), mult := 266338304, nSub := 1 },
   { cosA := (208379541855705147060497221923602346553, 208379541855705147060497221923602346554), tanA := (439302646697612092104216095818589604506, 439302646697612092104216095818589604510), mult := 12094464, nSub := 1 },
   { cosA := (170141183460469231731687303715884105728, 170141183460469231731687303715884105728), tanA := (589386348426860482768174911371534154632, 589386348426860482768174911371534154634), mult := 21336, nSub := 1 }]
private def rBoxSqrtCache : Iv := (686601411953745585014056227678980741705, 686601411953754017278192404264158322321)
private def d3Cache : Iv := (1178772696853720965536349822743068309266, 1178772696853720965536349822743068309268)
private def d2Cache : Iv := (962463876672018046180135089910500227708, 962463876672018046180135089910500227710)
private def n64H2Cache : Iv := (601539922920011278862584431194062642316, 601539922920011278862584431194062642319)
private def n64HCache : Iv := (452430578949589037439196543245966518719, 452430578949589037439196543245966518721)
private def n64A0Cache : IvAngleEntry := { cosA := (240615969168004511545033772477625056927, 240615969168004511545033772477625056928), tanA := (340282366920938463463374607431768211454, 340282366920938463463374607431768211458), mult := 1, nSub := 3 }
private def n64S1Cache : IvSymAnglePair := { cosP := (252360157474439509597133420486835991142, 252360157474439509597133420486835991144), tanP := (307796981959308212685630324160608611376, 307796981959308212685630324160608611383), cosM := (228268351193923262938454204159937863301, 228268351193923262938454204159937863303), tanM := (376196311283598926615770396196299413903, 376196311283598926615770396196299413911), nSubP := 3, nSubM := 2 }
private def n64S2Cache : IvSymAnglePair := { cosP := (263581588018567255262529657491153762704, 263581588018567255262529657491153762705), tanP := (277839389140940196080662962564803128737, 277839389140940196080662962564803128740), cosM := (215213465412660641375621151452898525045, 215213465412660641375621151452898525046), tanM := (416759083711410294120994443847204693105, 416759083711410294120994443847204693110), nSubP := 4, nSubM := 2 }
private def n64S3Cache : IvSymAnglePair := { cosP := (274344414931770621283954135052593521216, 274344414931770621283954135052593521218), tanP := (249698991812944707982661938192430992362, 249698991812944707982661938192430992368), cosM := (201313763148624958583086210651222778721, 201313763148624958583086210651222778723), tanM := (463726699081183029110657885214514700103, 463726699081183029110657885214514700112), nSubP := 4, nSubM := 2 }
private def n64S4Cache : IvSymAnglePair := { cosP := (284700654137150406366276656919177142026, 284700654137150406366276656919177142027), tanP := (222767100581991103168067664088436843275, 222767100581991103168067664088436843279), cosM := (186380328283847752823199637034188862569, 186380328283847752823199637034188862571), tanM := (519789901357979240725491216206352634311, 519789901357979240725491216206352634320), nSubP := 5, nSubM := 2 }
private def n64S5Cache : IvSymAnglePair := { cosP := (294693174213430241384087455685767077316, 294693174213430241384087455685767077317), tanP := (196462116142286827589391637123844718210, 196462116142286827589391637123844718212), cosM := (170141183460469231731687303715884105728, 170141183460469231731687303715884105728), tanM := (589386348426860482768174911371534154632, 589386348426860482768174911371534154634), nSubP := 6, nSubM := 2 }
private def ne64H2Cache : Iv := (589386348426860482768174911371534154633, 589386348426860482768174911371534154634)
private def ne64HCache : Iv := (447836780170611959457271884164356692889, 447836780170611959457271884164356692891)
private def ne64A0Cache : IvAngleEntry := { cosA := (240615969168004511545033772477625056927, 240615969168004511545033772477625056928), tanA := (340282366920938463463374607431768211454, 340282366920938463463374607431768211458), mult := 1, nSub := 2 }
private def ne64S1Cache : IvSymAnglePair := { cosP := (250441040972813145111391357645540651991, 250441040972813145111391357645540651992), tanP := (313014251532329551614151840757951213233, 313014251532329551614151840757951213238), cosM := (230372251440510783801865712007811542968, 230372251440510783801865712007811542970), tanM := (369925933629116742816724902713942342910, 369925933629116742816724902713942342915), nSubP := 2, nSubM := 1 }
private def ne64S2Cache : IvSymAnglePair := { cosP := (259894950678989620362745608103176317157, 259894950678989620362745608103176317158), tanP := (287591090212321369404408872358889683887, 287591090212321369404408872358889683890), cosM := (219651323348806046052108047909294802253, 219651323348806046052108047909294802254), tanM := (402627526297249917166172421302445557443, 402627526297249917166172421302445557448), nSubP := 2, nSubM := 1 }
private def ne64S3Cache : IvSymAnglePair := { cosP := (269016831765825801719526439316123156306, 269016831765825801719526439316123156307), tanP := (263581588018567255262529657491153762702, 263581588018567255262529657491153762706), cosM := (208379541855705147060497221923602346553, 208379541855705147060497221923602346554), tanM := (439302646697612092104216095818589604506, 439302646697612092104216095818589604510), nSubP := 2, nSubM := 1 }
private def ne64S4Cache : IvSymAnglePair := { cosP := (277839389140940196080662962564803128738, 277839389140940196080662962564803128739), tanP := (240615969168004511545033772477625056925, 240615969168004511545033772477625056929), cosM := (196462116142286827589391637123844718210, 196462116142286827589391637123844718212), tanM := (481231938336009023090067544955250113850, 481231938336009023090067544955250113858), nSubP := 2, nSubM := 1 }
private def ne64S5Cache : IvSymAnglePair := { cosP := (286390287096296217526905546796409841882, 286390287096296217526905546796409841884), tanP := (218355434025138629486068563047177063583, 218355434025138629486068563047177063588), cosM := (183773482021256874440558157487285493605, 183773482021256874440558157487285493607), tanM := (530291768346765243037595081686001440136, 530291768346765243037595081686001440147), nSubP := 3, nSubM := 1 }
private def ne64S6Cache : IvSymAnglePair := { cosP := (294693174213430241384087455685767077316, 294693174213430241384087455685767077317), tanP := (196462116142286827589391637123844718210, 196462116142286827589391637123844718212), cosM := (170141183460469231731687303715884105728, 170141183460469231731687303715884105728), tanM := (589386348426860482768174911371534154632, 589386348426860482768174911371534154634), nSubP := 3, nSubM := 1 }

private def eqIvAng (a b : IvAngleEntry) : Bool :=
  (a.cosA.1 == b.cosA.1) && (a.cosA.2 == b.cosA.2) &&
  (a.tanA.1 == b.tanA.1) && (a.tanA.2 == b.tanA.2) &&
  (a.mult == b.mult) && (a.nSub == b.nSub)

private lemma eqIvAng_sound {a b : IvAngleEntry} (h : eqIvAng a b = true) : a = b := by
  rcases a with ⟨⟨ac1, ac2⟩, ⟨at1, at2⟩, am, an⟩
  rcases b with ⟨⟨bc1, bc2⟩, ⟨bt1, bt2⟩, bm, bn⟩
  simp only [eqIvAng, Bool.and_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩
  rfl

private def eqIvAngList : List IvAngleEntry → List IvAngleEntry → Bool
  | [], [] => true
  | a :: as, b :: bs => eqIvAng a b && eqIvAngList as bs
  | _, _ => false

private lemma eqIvAngList_sound : ∀ {xs ys : List IvAngleEntry}, eqIvAngList xs ys = true → xs = ys
  | [], [], _ => rfl
  | a :: as, b :: bs, h => by
    simp only [eqIvAngList, Bool.and_eq_true] at h
    rw [eqIvAng_sound h.1, eqIvAngList_sound h.2]
  | [], _ :: _, h => by simp [eqIvAngList] at h
  | _ :: _, [], h => by simp [eqIvAngList] at h

private def eqIvSym (a b : IvSymAnglePair) : Bool :=
  (a.cosP.1 == b.cosP.1) && (a.cosP.2 == b.cosP.2) &&
  (a.tanP.1 == b.tanP.1) && (a.tanP.2 == b.tanP.2) &&
  (a.cosM.1 == b.cosM.1) && (a.cosM.2 == b.cosM.2) &&
  (a.tanM.1 == b.tanM.1) && (a.tanM.2 == b.tanM.2) &&
  (a.nSubP == b.nSubP) && (a.nSubM == b.nSubM)

private lemma eqIvSym_sound {a b : IvSymAnglePair} (h : eqIvSym a b = true) : a = b := by
  rcases a with ⟨⟨acp1, acp2⟩, ⟨atp1, atp2⟩, ⟨acm1, acm2⟩, ⟨atm1, atm2⟩, anp, anm⟩
  rcases b with ⟨⟨bcp1, bcp2⟩, ⟨btp1, btp2⟩, ⟨bcm1, bcm2⟩, ⟨btm1, btm2⟩, bnp, bnm⟩
  simp only [eqIvSym, Bool.and_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩
  rfl

private def ivVoronoiGridStepList (d : ℕ) (factD : ℤ) (piIv : Iv) (pInHiAt : Iv → Option ℤ) :
    (ℤ × ℤ) → ℤ → ℤ → List (ℤ × ℤ) → Option ((ℤ × ℤ) × ℤ × ℤ)
  | prev, fCur, intLo, [] => some (prev, fCur, intLo)
  | prev, fCur, intLo, next :: rest =>
    if fCur ≥ IV_SCALE then none
    else if 0 < next.2 then
      forceIv (Iv.ofRat prev.1 prev.2) fun tkIv =>
      forceIv (Iv.ofRat next.1 next.2) fun tk1Iv =>
      if tkIv.2 ≤ tk1Iv.1 then
        match pInHiAt tkIv with
        | none => none
        | some pInHi =>
          forceInt pInHi fun pInHi =>
          if 0 ≤ pInHi then
            forceIv (Iv.volBallEven d factD piIv tkIv) fun vk =>
            forceIv (Iv.volBallEven d factD piIv tk1Iv) fun vk1 =>
            forceInt (zCeilDiv (pInHi * max 0 (vk1.2 - vk.1)) IV_SCALE) fun dFHi =>
            forceInt (fCur + dFHi) fun fNext =>
            if fNext ≤ IV_SCALE then
              forceInt (tk1Iv.1 - tkIv.2) fun dtLo =>
              forceInt (IV_SCALE - fCur + zFloorDiv (pInHi * vk.1) IV_SCALE) fun cLo =>
              forceInt (zFloorDiv (cLo * dtLo) IV_SCALE) fun t1Lo =>
              forceIv (Iv.volIntSubEven d factD piIv tkIv) fun wk =>
              forceIv (Iv.volIntSubEven d factD piIv tk1Iv) fun wk1 =>
              forceInt (zCeilDiv (pInHi * max 0 (wk1.2 - wk.1)) IV_SCALE) fun t2Hi =>
              forceInt (intLo + max 0 (t1Lo - t2Hi)) fun intNext =>
              ivVoronoiGridStepList d factD piIv pInHiAt next fNext intNext rest
            else none
          else none
      else none
    else none

private lemma ivVoronoiGridLoop_prefix
    (d : ℕ) (factD : ℤ) (piIv : Iv) (pInHiAt : Iv → Option ℤ) :
    ∀ (xs ys : List (ℤ × ℤ)) (prev : ℤ × ℤ) (fCur intLo : ℤ)
      (last : ℤ × ℤ) (fEnd intEnd : ℤ),
      ivVoronoiGridStepList d factD piIv pInHiAt prev fCur intLo xs = some (last, fEnd, intEnd) →
      ivVoronoiGridLoop d factD piIv pInHiAt prev fCur intLo (xs ++ ys) =
        ivVoronoiGridLoop d factD piIv pInHiAt last fEnd intEnd ys := by
  intro xs
  induction xs with
  | nil =>
    intro ys prev fCur intLo last fEnd intEnd h
    simp only [ivVoronoiGridStepList, Option.some.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl, rfl⟩
    rfl
  | cons next rest ih =>
    intro ys prev fCur intLo last fEnd intEnd h
    unfold ivVoronoiGridStepList at h
    simp only [forceIv_eq, forceInt_eq] at h
    simp only [List.cons_append]
    conv_lhs => unfold ivVoronoiGridLoop; simp only [forceIv_eq, forceInt_eq]
    by_cases hf : fCur ≥ IV_SCALE
    · simp only [hf, ↓reduceIte, reduceCtorEq] at h
    · simp only [hf, ↓reduceIte] at h ⊢
      by_cases hn : 0 < next.2
      · simp only [hn, ↓reduceIte] at h ⊢
        by_cases hord : (Iv.ofRat prev.1 prev.2).2 ≤ (Iv.ofRat next.1 next.2).1
        · simp only [hord, ↓reduceIte] at h ⊢
          cases hp : pInHiAt (Iv.ofRat prev.1 prev.2) with
          | none => simp only [hp, reduceCtorEq] at h
          | some pInHi =>
            simp only [hp] at h ⊢
            by_cases hp0 : 0 ≤ pInHi
            · simp only [hp0, ↓reduceIte] at h ⊢
              by_cases hfn : fCur + zCeilDiv (pInHi * max 0 ((Iv.volBallEven d factD piIv (Iv.ofRat next.1 next.2)).2 -
                  (Iv.volBallEven d factD piIv (Iv.ofRat prev.1 prev.2)).1)) IV_SCALE ≤ IV_SCALE
              · simp only [hfn, ↓reduceIte] at h ⊢
                exact ih ys next _ _ last fEnd intEnd h
              · simp only [hfn, ↓reduceIte, reduceCtorEq] at h
            · simp only [hp0, ↓reduceIte, reduceCtorEq] at h
        · simp only [hord, ↓reduceIte, reduceCtorEq] at h
      · simp only [hn, ↓reduceIte, reduceCtorEq] at h

private def checkStepRes (k : ℤ × ℤ) (f i : ℤ) (o : Option ((ℤ × ℤ) × ℤ × ℤ)) : Bool :=
  match o with
  | some (k', f', i') => (k'.1 == k.1) && (k'.2 == k.2) && (f' == f) && (i' == i)
  | none => false

private lemma checkStepRes_sound {k : ℤ × ℤ} {f i : ℤ} {o : Option ((ℤ × ℤ) × ℤ × ℤ)}
    (h : checkStepRes k f i o = true) : o = some (k, f, i) := by
  cases o with
  | none => simp [checkStepRes] at h
  | some p =>
    rcases p with ⟨⟨k1, k2⟩, f', i'⟩
    rcases k with ⟨a1, a2⟩
    simp only [checkStepRes, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩
    rfl

private lemma voronoiCDFGridLB_cons_eq
    (d : ℕ) (factD : ℤ) (piIv h2Iv : Iv) (pInHiAt : Iv → Option ℤ)
    (t0 : ℤ × ℤ) (rest : List (ℤ × ℤ)) (f0 int0 : ℤ)
    (h1 : (0 < t0.2 && 0 ≤ t0.1) = true)
    (h2 : h2Iv.2 < (Iv.ofRat t0.1 t0.2).1)
    (hf0 : (Iv.volBallEven d factD piIv (Iv.ofRat t0.1 t0.2)).2 = f0)
    (hi0 : (Iv.ofRat t0.1 t0.2).1 - (Iv.volIntSubEven d factD piIv (Iv.ofRat t0.1 t0.2)).2 = int0) :
    Iv.voronoiCDFGridLB d factD piIv h2Iv pInHiAt (t0 :: rest) =
      match ivVoronoiGridLoop d factD piIv pInHiAt t0 f0 int0 rest with
      | none => none
      | some intTot => some (zFloorDiv intTot ((2 * d : ℕ) : ℤ)) := by
  unfold Iv.voronoiCDFGridLB
  simp only [forceIv_eq, forceInt_eq, h1, h2, hf0, hi0, ↓reduceIte]
  cases ivVoronoiGridLoop d factD piIv pInHiAt t0 f0 int0 rest <;> rfl

private def bw64Angles : List IvAngleEntry :=
  [mkIvAngleEntry 1 2 5208 8,
   mkIvAngleEntry 1 4 666624 6,
   mkIvAngleEntry 1 8 (2 ^ 21) 4,
   mkIvAngleEntry 0 1 4156110 3,
   mkIvAngleEntry (-1) 8 (2 ^ 21) 2,
   mkIvAngleEntry (-1) 4 666624 1,
   mkIvAngleEntry (-1) 2 5208 1]

private def bw64Grid : List (ℤ × ℤ) :=
  [(350, 100), (368, 100), (376, 100)] ++
  (List.range 20).map (fun k => (3820 + 6 * (k : ℤ), 1000)) ++
  (List.range 63).map (fun k => (3940 + 3 * (k : ℤ), 1000))

private def bw64H2Iv : Iv := Iv.sqrtNonneg (Iv.ofInt 2)
private def bw64HIv : Iv := Iv.sqrtNonneg bw64H2Iv

private def bw64EvalG : Option ℤ :=
  Iv.voronoiCDFGridLB 32 (Nat.factorial 32 : ℤ) Iv.pi bw64H2Iv
    (Iv.stepPInSpectrum 32 9694080 bw64HIv (normP1IvOf 32) (normP2IvOf 32)
      (ivP1Coeffs 32 50).1 (ivP1Coeffs 32 50).2
      (ivBernsteinCoeffs (32 - 2)) (ivBernsteinCoeffs (32 - 3)) true bw64Angles)
    bw64Grid

private lemma bw64H2Cache_eq : bw64H2Iv = bw64H2Cache := by decide +kernel
private lemma bw64HCache_eq : bw64HIv = bw64HCache := by
  unfold bw64HIv; rw [bw64H2Cache_eq]; decide +kernel
private lemma bw64AnglesCache_eq : bw64Angles = bw64AnglesCache :=
  eqIvAngList_sound (by decide +kernel)

private def bw64StepCached : Iv → Option ℤ :=
  Iv.stepPInSpectrum 32 9694080 bw64HCache normP1_32Cache normP2_32Cache
    p1_32_revCache p1_32_tailCache bm30Cache bm29Cache true bw64AnglesCache

private def bw64GridC1 : List (ℤ × ℤ) := bw64Grid.tail.take 20
private def bw64GridC2 : List (ℤ × ℤ) := (bw64Grid.tail.drop 20).take 20
private def bw64GridC3 : List (ℤ × ℤ) := (bw64Grid.tail.drop 40).take 20
private def bw64GridC4 : List (ℤ × ℤ) := bw64Grid.tail.drop 60

private lemma bw64Grid_split :
    bw64Grid = (350, 100) :: (bw64GridC1 ++ (bw64GridC2 ++ (bw64GridC3 ++ bw64GridC4))) := by
  decide +kernel

private def bw64F0Cache : ℤ := 2695510595749141208958475598480750841
private def bw64I0Cache : ℤ := 1190702396735856682902679166478016539249
private def bw64F1Cache : ℤ := 83116063374009052621296167713445126727
private def bw64I1Cache : ℤ := 1323898458146941973991899237207855644070
private def bw64F2Cache : ℤ := 136197482774634379481608450058025017583
private def bw64I2Cache : ℤ := 1339949673462238537004862861904865604443
private def bw64F3Cache : ℤ := 206672586047827790265851005822398574389
private def bw64I3Cache : ℤ := 1350220693337560622244969518713783594286

private lemma bw64Init_checks :
    (0 < (100 : ℤ) && 0 ≤ (350 : ℤ)) = true ∧
    bw64H2Cache.2 < (Iv.ofRat 350 100).1 ∧
    (Iv.volBallEven 32 fact32Cache piCache (Iv.ofRat 350 100)).2 = bw64F0Cache ∧
    (Iv.ofRat 350 100).1 - (Iv.volIntSubEven 32 fact32Cache piCache (Iv.ofRat 350 100)).2 = bw64I0Cache := by
  decide +kernel

private lemma bw64Chunk1_eq :
    checkStepRes (3922, 1000) bw64F1Cache bw64I1Cache
      (ivVoronoiGridStepList 32 fact32Cache piCache bw64StepCached
        (350, 100) bw64F0Cache bw64I0Cache bw64GridC1) = true := by
  decide +kernel

private lemma bw64Chunk2_eq :
    checkStepRes (3991, 1000) bw64F2Cache bw64I2Cache
      (ivVoronoiGridStepList 32 fact32Cache piCache bw64StepCached
        (3922, 1000) bw64F1Cache bw64I1Cache bw64GridC2) = true := by
  decide +kernel

private lemma bw64Chunk3_eq :
    checkStepRes (4051, 1000) bw64F3Cache bw64I3Cache
      (ivVoronoiGridStepList 32 fact32Cache piCache bw64StepCached
        (3991, 1000) bw64F2Cache bw64I2Cache bw64GridC3) = true := by
  decide +kernel

private lemma bw64Chunk4_eq :
    checkGOpt 62240544 1000000000
      (match ivVoronoiGridLoop 32 fact32Cache piCache bw64StepCached
          (4051, 1000) bw64F3Cache bw64I3Cache bw64GridC4 with
       | none => none
       | some intTot => some (zFloorDiv intTot ((2 * 32 : ℕ) : ℤ))) = true := by
  decide +kernel

private lemma bw64CheckBound_eq_true : checkGOpt 62240544 1000000000 bw64EvalG = true := by
  unfold bw64EvalG
  rw [fact32Cache_eq, piCache_eq, bw64H2Cache_eq, bw64HCache_eq,
      normP1_32Cache_eq, normP2_32Cache_eq, p1_32_revCache_eq, p1_32_tailCache_eq,
      bm30Cache_eq, bm29Cache_eq, bw64AnglesCache_eq, bw64Grid_split]
  change checkGOpt 62240544 1000000000
    (Iv.voronoiCDFGridLB 32 fact32Cache piCache bw64H2Cache bw64StepCached
      ((350, 100) :: (bw64GridC1 ++ (bw64GridC2 ++ (bw64GridC3 ++ bw64GridC4))))) = true
  rw [voronoiCDFGridLB_cons_eq 32 fact32Cache piCache bw64H2Cache bw64StepCached
        (350, 100) _ bw64F0Cache bw64I0Cache
        bw64Init_checks.1 bw64Init_checks.2.1 bw64Init_checks.2.2.1 bw64Init_checks.2.2.2,
      ivVoronoiGridLoop_prefix 32 fact32Cache piCache bw64StepCached _ _ _ _ _ _ _ _
        (checkStepRes_sound bw64Chunk1_eq),
      ivVoronoiGridLoop_prefix 32 fact32Cache piCache bw64StepCached _ _ _ _ _ _ _ _
        (checkStepRes_sound bw64Chunk2_eq),
      ivVoronoiGridLoop_prefix 32 fact32Cache piCache bw64StepCached _ _ _ _ _ _ _ _
        (checkStepRes_sound bw64Chunk3_eq)]
  exact bw64Chunk4_eq

private lemma bw64_angles_cosA_pos :
    0 < (mkIvAngleEntry 1 2 5208 8).cosA.1 ∧
    0 < (mkIvAngleEntry 1 4 666624 6).cosA.1 ∧
    0 < (mkIvAngleEntry 1 8 (2 ^ 21) 4).cosA.1 ∧
    0 < (mkIvAngleEntry 0 1 4156110 3).cosA.1 ∧
    0 < (mkIvAngleEntry (-1) 8 (2 ^ 21) 2).cosA.1 ∧
    0 < (mkIvAngleEntry (-1) 4 666624 1).cosA.1 ∧
    0 < (mkIvAngleEntry (-1) 2 5208 1).cosA.1 := by
  decide +kernel

private def liu64CLoIv : Iv := Iv.ofRat 859142273802 (10 ^ 12)
private def liu64CHiIv : Iv := Iv.ofRat 859142273803 (10 ^ 12)
private def liu64WLoIv : Iv := Iv.ofRat 329679180630 (10 ^ 12)

private lemma dfo32_eq : (doubleFactOdd 32 : ℤ) =
    112275575285571389562324404930670903477890625 := by decide +kernel

private lemma liu64_checks :
    0 < liu64WLoIv.1 ∧
    0 < (Iv.mulNonneg liu64CLoIv liu64CLoIv).1 ∧
    0 < (Iv.mulNonneg liu64CHiIv liu64CHiIv).1 ∧
    (Iv.ofRat ((2 : ℤ) ^ (2 * 32 - 1)) ((2 : ℤ) ^ (2 * 32) - 1)).2 <
      (Iv.p1Scaled4 32 (normP1IvOf 32) (ivP1Coeffs 32 50).1 (ivP1Coeffs 32 50).2 liu64CLoIv).1 ∧
    (Iv.p1Scaled4 32 (normP1IvOf 32) (ivP1Coeffs 32 50).1 (ivP1Coeffs 32 50).2 liu64CHiIv).2 <
      (Iv.ofRat ((2 : ℤ) ^ (2 * 32 - 1)) ((2 : ℤ) ^ (2 * 32) - 1)).1 ∧
    IV_SCALE < (Iv.liuWRatio 32 (doubleFactOdd 32 : ℤ) Iv.pi liu64CHiIv liu64WLoIv).1 := by
  rw [normP1_32Cache_eq, p1_32_revCache_eq, p1_32_tailCache_eq, piCache_eq, dfo32_eq]
  decide +kernel

private lemma liu64_bound :
    (∃ g, IsLiuBoundEven 32 g) ∧
    (∀ g, IsLiuBoundEven 32 g → g < (617619195 / 10000000000 : ℝ)) := by
  have hnp1 := normP1IvOf_sound 32 (by omega)
  have hchk := liu64_checks
  have hcLo_iv : Iv.Contains (859142273802 / 10 ^ 12 : ℝ) liu64CLoIv := by
    unfold liu64CLoIv
    have h := iv_ofRat_sound 859142273802 (10 ^ 12) (by norm_num)
    simpa only [Int.cast_pow, Int.cast_ofNat] using h
  have hcHi_iv : Iv.Contains (859142273803 / 10 ^ 12 : ℝ) liu64CHiIv := by
    unfold liu64CHiIv
    have h := iv_ofRat_sound 859142273803 (10 ^ 12) (by norm_num)
    simpa only [Int.cast_pow, Int.cast_ofNat] using h
  have hwLo_iv : Iv.Contains (329679180630 / 10 ^ 12 : ℝ) liu64WLoIv := by
    unfold liu64WLoIv
    have h := iv_ofRat_sound 329679180630 (10 ^ 12) (by norm_num)
    simpa only [Int.cast_pow, Int.cast_ofNat] using h
  have hcLo_nn : 0 ≤ liu64CLoIv.1 := by unfold liu64CLoIv; exact iv_ofRat_lo_nonneg (by omega) (by norm_num)
  have hcHi_nn : 0 ≤ liu64CHiIv.1 := by unfold liu64CHiIv; exact iv_ofRat_lo_nonneg (by omega) (by norm_num)
  exact liu_bound_exists_and_ub 32 50 (by omega) (by omega)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hnp1.1 hnp1.2
    hcLo_nn hcLo_iv
    hcHi_nn hcHi_iv
    hchk.1 hwLo_iv hchk.2.1 hchk.2.2.1 hchk.2.2.2.1 hchk.2.2.2.2.1 hchk.2.2.2.2.2
    (by norm_num)

theorem bw64_zero_mc_lb_062240544
    (M : VoronoiCDFModel 32)
    (hSpec : HasMinimalShellSpectrum 32 M 9694080 (Real.sqrt (Real.sqrt 2))
      [((1 / 2 : ℚ), 5208), ((1 / 4 : ℚ), 666624), ((1 / 8 : ℚ), 2 ^ 21),
       ((0 : ℚ), 4156110),
       ((-(1 / 8) : ℚ), 2 ^ 21), ((-(1 / 4) : ℚ), 666624), ((-(1 / 2) : ℚ), 5208)])
    (hLC : ∀ c ∈ ([1 / 2, 1 / 4, 1 / 8, 0, -(1 / 8), -(1 / 4), -(1 / 2)] : List ℝ),
      PrekopaLogConcave 30 c) :
    (62240544 / 1000000000 : ℝ) ≤ M.G ∧
    (∃ g, IsLiuBoundEven 32 g) ∧
    (∀ g, IsLiuBoundEven 32 g → g < (617619195 / 10000000000 : ℝ)) ∧
    (617619195 / 10000000000 : ℝ) < (62240544 / 1000000000 : ℝ) := by
  refine ⟨?_, liu64_bound.1, liu64_bound.2, by norm_num⟩
  obtain ⟨gLo, hev, hchk⟩ := checkGOpt_sound bw64CheckBound_eq_true
  unfold bw64EvalG at hev
  have hh0 : 0 < Real.sqrt (Real.sqrt 2) := Real.sqrt_pos.mpr (Real.sqrt_pos.mpr (by norm_num))
  have hh2_eq : (Real.sqrt (Real.sqrt 2)) ^ 2 = Real.sqrt 2 := Real.sq_sqrt (Real.sqrt_nonneg 2)
  have hh2_iv : Iv.Contains ((Real.sqrt (Real.sqrt 2)) ^ 2) bw64H2Iv := by
    rw [hh2_eq]
    exact iv_sqrt_nonneg_sound (by dsimp [Iv.ofInt]; exact mul_nonneg (by omega) (le_of_lt ivScale_pos))
      (by simpa using iv_ofInt_sound 2)
  have hh_iv : Iv.Contains (Real.sqrt (Real.sqrt 2)) bw64HIv :=
    iv_sqrt_nonneg_sound (iv_sqrt_nonneg_lo_nonneg _) (by rw [← hh2_eq]; exact hh2_iv)
  have hnp1 := normP1IvOf_sound 32 (by omega)
  have hnp2 := normP2IvOf_sound 32 (by omega)
  have hposA := bw64_angles_cosA_pos
  have hang : ∀ i (hi1 : i < [((1 / 2 : ℚ), 5208), ((1 / 4 : ℚ), 666624), ((1 / 8 : ℚ), 2 ^ 21),
      ((0 : ℚ), 4156110), ((-(1 / 8) : ℚ), 2 ^ 21), ((-(1 / 4) : ℚ), 666624),
      ((-(1 / 2) : ℚ), 5208)].length) (hi2 : i < bw64Angles.length),
      let cm := ([((1 / 2 : ℚ), 5208), ((1 / 4 : ℚ), 666624), ((1 / 8 : ℚ), 2 ^ 21),
        ((0 : ℚ), 4156110), ((-(1 / 8) : ℚ), 2 ^ 21), ((-(1 / 4) : ℚ), 666624),
        ((-(1 / 2) : ℚ), 5208)] : List (ℚ × ℕ))[i]
      let e := bw64Angles[i]
      e.mult = cm.2 ∧ -1 < (cm.1 : ℝ) ∧ (cm.1 : ℝ) < 1 ∧
      Iv.Contains (Real.sqrt ((1 + (cm.1 : ℝ)) / 2)) e.cosA ∧
      Iv.Contains (Real.sqrt ((1 - (cm.1 : ℝ)) / 2) / Real.sqrt ((1 + (cm.1 : ℝ)) / 2)) e.tanA ∧
      (true = true → PrekopaLogConcave (32 - 2) (cm.1 : ℝ)) := by
    intro i hi1 hi2
    have hi7 : i < 7 := hi1
    interval_cases i
    · have hs := mkIvAngleEntry_rat_sound (c := 1 / 2) (p := 1) (q := 2) (by omega) (by omega) (by omega) (by norm_num) 5208 8 hposA.1
      exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
        change PrekopaLogConcave 30 ((1 / 2 : ℚ) : ℝ)
        rw [show ((1 / 2 : ℚ) : ℝ) = 1 / 2 by norm_num]; exact hLC _ (by simp)⟩
    · have hs := mkIvAngleEntry_rat_sound (c := 1 / 4) (p := 1) (q := 4) (by omega) (by omega) (by omega) (by norm_num) 666624 6 hposA.2.1
      exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
        change PrekopaLogConcave 30 ((1 / 4 : ℚ) : ℝ)
        rw [show ((1 / 4 : ℚ) : ℝ) = 1 / 4 by norm_num]; exact hLC _ (by simp)⟩
    · have hs := mkIvAngleEntry_rat_sound (c := 1 / 8) (p := 1) (q := 8) (by omega) (by omega) (by omega) (by norm_num) (2 ^ 21) 4 hposA.2.2.1
      exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
        change PrekopaLogConcave 30 ((1 / 8 : ℚ) : ℝ)
        rw [show ((1 / 8 : ℚ) : ℝ) = 1 / 8 by norm_num]; exact hLC _ (by simp)⟩
    · have hs := mkIvAngleEntry_rat_sound (c := 0) (p := 0) (q := 1) (by omega) (by omega) (by omega) (by norm_num) 4156110 3 hposA.2.2.2.1
      exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
        change PrekopaLogConcave 30 ((0 : ℚ) : ℝ)
        rw [show ((0 : ℚ) : ℝ) = 0 by norm_num]; exact hLC _ (by simp)⟩
    · have hs := mkIvAngleEntry_rat_sound (c := -(1 / 8)) (p := -1) (q := 8) (by omega) (by omega) (by omega) (by norm_num) (2 ^ 21) 2 hposA.2.2.2.2.1
      exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
        change PrekopaLogConcave 30 ((-(1 / 8) : ℚ) : ℝ)
        rw [show ((-(1 / 8) : ℚ) : ℝ) = -(1 / 8) by norm_num]; exact hLC _ (by simp)⟩
    · have hs := mkIvAngleEntry_rat_sound (c := -(1 / 4)) (p := -1) (q := 4) (by omega) (by omega) (by omega) (by norm_num) 666624 1 hposA.2.2.2.2.2.1
      exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
        change PrekopaLogConcave 30 ((-(1 / 4) : ℚ) : ℝ)
        rw [show ((-(1 / 4) : ℚ) : ℝ) = -(1 / 4) by norm_num]; exact hLC _ (by simp)⟩
    · have hs := mkIvAngleEntry_rat_sound (c := -(1 / 2)) (p := -1) (q := 2) (by omega) (by omega) (by omega) (by norm_num) 5208 1 hposA.2.2.2.2.2.2
      exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
        change PrekopaLogConcave 30 ((-(1 / 2) : ℚ) : ℝ)
        rw [show ((-(1 / 2) : ℚ) : ℝ) = -(1 / 2) by norm_num]; exact hLC _ (by simp)⟩
  have hG := iv_voronoiCDFGridLB_sound 32 (by omega) M (le_of_lt iv_pi_lo_pos) iv_pi_sound hh2_iv
    (fun t tIv pInHi ht_gt ht_iv hstep =>
      iv_stepPInSpectrum_sound 32 50 (by omega) (by omega) (by decide +kernel) hh0 hSpec
        hh_iv hnp1.1 hnp1.2 hnp2.1 hnp2.2 rfl hang ht_gt ht_iv hstep)
    hev
  have hres := rat_le_of_iv_gLo (p := 62240544) (q := 1000000000) (by omega) hG hchk
  simpa only [Int.cast_ofNat] using hres

/-! ### Theorem 10: `BW_128` Zero-MC Bounds & Phase-Transition Inequality -/

private def bw128AnglesMono : List IvAngleEntry :=
  [mkIvAngleEntry 1 2 21336 6,
   mkIvAngleEntry 1 4 12094464 5,
   mkIvAngleEntry 1 8 266338304 3,
   mkIvAngleEntry 0 1 703322190 2,
   mkIvAngleEntry (-1) 8 266338304 1,
   mkIvAngleEntry (-1) 4 12094464 1,
   mkIvAngleEntry (-1) 2 21336 1]

private def bw128AnglesLC : List IvAngleEntry :=
  [mkIvAngleEntry 1 2 21336 5,
   mkIvAngleEntry 1 4 12094464 4,
   mkIvAngleEntry 1 8 266338304 3,
   mkIvAngleEntry 0 1 703322190 2,
   mkIvAngleEntry (-1) 8 266338304 1,
   mkIvAngleEntry (-1) 4 12094464 1,
   mkIvAngleEntry (-1) 2 21336 1]

private def bw128Grid : List (ℤ × ℤ) :=
  [(720, 100), (742, 100), (755, 100), (763, 100)] ++
  (List.range 10).map (fun k => (7680 + 10 * (k : ℤ), 1000)) ++
  (List.range 18).map (fun k => (7780 + 6 * (k : ℤ), 1000)) ++
  [(7885, 1000), (7888, 1000)]

private def bw128H2Iv : Iv := Iv.ofInt 2
private def bw128HIv : Iv := Iv.sqrtNonneg bw128H2Iv

private def bw128EvalMono : Option ℤ :=
  Iv.voronoiCDFGridLB 64 (Nat.factorial 64 : ℤ) Iv.pi bw128H2Iv
    (Iv.stepPInSpectrum 64 1260230400 bw128HIv (normP1IvOf 64) (normP2IvOf 64)
      (ivP1Coeffs 64 65).1 (ivP1Coeffs 64 65).2
      (ivBernsteinCoeffs (64 - 2)) (ivBernsteinCoeffs (64 - 3)) false bw128AnglesMono)
    bw128Grid

private def bw128EvalLC : Option ℤ :=
  Iv.voronoiCDFGridLB 64 (Nat.factorial 64 : ℤ) Iv.pi bw128H2Iv
    (Iv.stepPInSpectrum 64 1260230400 bw128HIv (normP1IvOf 64) (normP2IvOf 64)
      (ivP1Coeffs 64 65).1 (ivP1Coeffs 64 65).2
      (ivBernsteinCoeffs (64 - 2)) (ivBernsteinCoeffs (64 - 3)) true bw128AnglesLC)
    bw128Grid

private lemma bw128H2Cache_eq : bw128H2Iv = bw128H2Cache := by decide +kernel
private lemma bw128HCache_eq : bw128HIv = bw128HCache := by
  unfold bw128HIv; rw [bw128H2Cache_eq]; decide +kernel
private lemma bw128AnglesMonoCache_eq : bw128AnglesMono = bw128AnglesMonoCache :=
  eqIvAngList_sound (by decide +kernel)
private lemma bw128AnglesLCCache_eq : bw128AnglesLC = bw128AnglesLCCache :=
  eqIvAngList_sound (by decide +kernel)

private lemma bw128CheckMono_eq_true : checkGOpt 60495 1000000 bw128EvalMono = true := by
  unfold bw128EvalMono
  rw [fact64Cache_eq, piCache_eq, bw128H2Cache_eq, bw128HCache_eq,
      normP1_64Cache_eq, normP2_64Cache_eq, p1_64_revCache_eq, p1_64_tailCache_eq,
      bm62Cache_eq, bm61Cache_eq, bw128AnglesMonoCache_eq]
  decide +kernel

private def bw128StepLCCached : Iv → Option ℤ :=
  Iv.stepPInSpectrum 64 1260230400 bw128HCache normP1_64Cache normP2_64Cache
    p1_64_revCache p1_64_tailCache bm62Cache bm61Cache true bw128AnglesLCCache

private def bw128GridC1 : List (ℤ × ℤ) := bw128Grid.tail.take 16
private def bw128GridC2 : List (ℤ × ℤ) := bw128Grid.tail.drop 16

private lemma bw128Grid_split :
    bw128Grid = (720, 100) :: (bw128GridC1 ++ bw128GridC2) := by
  decide +kernel

private def bw128F0Cache : ℤ := 1304049784425863661463095880067881034
private def bw128I0Cache : ℤ := 2449888593239251302807642799811246680276
private def bw128F1Cache : ℤ := 169884572945059517491681881856667198309
private def bw128I1Cache : ℤ := 2630147750929058629736365097559955195236

private lemma bw128Init_checks :
    (0 < (100 : ℤ) && 0 ≤ (720 : ℤ)) = true ∧
    bw128H2Cache.2 < (Iv.ofRat 720 100).1 ∧
    (Iv.volBallEven 64 fact64Cache piCache (Iv.ofRat 720 100)).2 = bw128F0Cache ∧
    (Iv.ofRat 720 100).1 - (Iv.volIntSubEven 64 fact64Cache piCache (Iv.ofRat 720 100)).2 = bw128I0Cache := by
  decide +kernel

private lemma bw128LCChunk1_eq :
    checkStepRes (7792, 1000) bw128F1Cache bw128I1Cache
      (ivVoronoiGridStepList 64 fact64Cache piCache bw128StepLCCached
        (720, 100) bw128F0Cache bw128I0Cache bw128GridC1) = true := by
  decide +kernel

private lemma bw128LCChunk2_eq :
    checkGOpt 60579 1000000
      (match ivVoronoiGridLoop 64 fact64Cache piCache bw128StepLCCached
          (7792, 1000) bw128F1Cache bw128I1Cache bw128GridC2 with
       | none => none
       | some intTot => some (zFloorDiv intTot ((2 * 64 : ℕ) : ℤ))) = true := by
  decide +kernel

private lemma bw128CheckLC_eq_true : checkGOpt 60579 1000000 bw128EvalLC = true := by
  unfold bw128EvalLC
  rw [fact64Cache_eq, piCache_eq, bw128H2Cache_eq, bw128HCache_eq,
      normP1_64Cache_eq, normP2_64Cache_eq, p1_64_revCache_eq, p1_64_tailCache_eq,
      bm62Cache_eq, bm61Cache_eq, bw128AnglesLCCache_eq, bw128Grid_split]
  change checkGOpt 60579 1000000
    (Iv.voronoiCDFGridLB 64 fact64Cache piCache bw128H2Cache bw128StepLCCached
      ((720, 100) :: (bw128GridC1 ++ bw128GridC2))) = true
  rw [voronoiCDFGridLB_cons_eq 64 fact64Cache piCache bw128H2Cache bw128StepLCCached
        (720, 100) _ bw128F0Cache bw128I0Cache
        bw128Init_checks.1 bw128Init_checks.2.1 bw128Init_checks.2.2.1 bw128Init_checks.2.2.2,
      ivVoronoiGridLoop_prefix 64 fact64Cache piCache bw128StepLCCached _ _ _ _ _ _ _ _
        (checkStepRes_sound bw128LCChunk1_eq)]
  exact bw128LCChunk2_eq

private lemma bw128_angles_cosA_pos :
    0 < (mkIvAngleEntry 1 2 21336 6).cosA.1 ∧
    0 < (mkIvAngleEntry 1 4 12094464 5).cosA.1 ∧
    0 < (mkIvAngleEntry 1 8 266338304 3).cosA.1 ∧
    0 < (mkIvAngleEntry 0 1 703322190 2).cosA.1 ∧
    0 < (mkIvAngleEntry (-1) 8 266338304 1).cosA.1 ∧
    0 < (mkIvAngleEntry (-1) 4 12094464 1).cosA.1 ∧
    0 < (mkIvAngleEntry (-1) 2 21336 1).cosA.1 ∧
    0 < (mkIvAngleEntry 1 2 21336 5).cosA.1 ∧
    0 < (mkIvAngleEntry 1 4 12094464 4).cosA.1 := by
  decide +kernel

private lemma bernoulli_second_order (k : ℕ) (hk : 2 ≤ k) {x : ℝ} (hx : 0 ≤ x) :
    1 + (k : ℝ) * x + ((k : ℝ) * ((k : ℝ) - 1) / 2) * x ^ 2 ≤ (1 + x) ^ k := by
  induction k with
  | zero => omega
  | succ m ih =>
    by_cases hm : m < 2
    · have hm1 : m = 1 := by omega
      subst hm1; push_cast; nlinarith
    · have hm2 : 2 ≤ m := by omega
      have hih := ih hm2
      rw [pow_succ (1 + x) m]
      have hmul := mul_le_mul_of_nonneg_right hih (by linarith : 0 ≤ 1 + x)
      have hmR : (2 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm2
      have hcub : 0 ≤ ((m : ℝ) * ((m : ℝ) - 1) / 2) * x ^ 3 := by
        have h1 : 0 ≤ (m : ℝ) * ((m : ℝ) - 1) / 2 := by nlinarith
        exact mul_nonneg h1 (pow_nonneg hx 3)
      have hid : 1 + ((m : ℝ) + 1) * x + (((m : ℝ) + 1) * (((m : ℝ) + 1) - 1) / 2) * x ^ 2 +
          ((m : ℝ) * ((m : ℝ) - 1) / 2) * x ^ 3 =
          (1 + (m : ℝ) * x + ((m : ℝ) * ((m : ℝ) - 1) / 2) * x ^ 2) * (1 + x) := by ring
      push_cast
      linarith [hid, hmul, hcub]

private lemma unitBallVolEven_pos (d : ℕ) : 0 < unitBallVolEven d :=
  div_pos (pow_pos Real.pi_pos d) (Nat.cast_pos.mpr (Nat.factorial_pos d))

private lemma rBallEven_bracket_exact (d : ℕ) (tLo tHi : ℝ) (loIv hiIv : Iv)
    (htHi0 : 0 ≤ tHi)
    (hlo0 : 0 ≤ loIv.1) (hhi0 : 0 ≤ hiIv.1)
    (hloIv : Iv.Contains tLo loIv) (hhiIv : Iv.Contains tHi hiIv)
    (hbr1 : (Iv.volBallEven d (Nat.factorial d : ℤ) Iv.pi loIv).2 < IV_SCALE)
    (hbr2 : IV_SCALE < (Iv.volBallEven d (Nat.factorial d : ℤ) Iv.pi hiIv).1)
    (t : ℝ) (ht0 : 0 ≤ t) (hvol1 : unitBallVolEven d * t ^ d = 1) :
    tLo < t ∧ t < tHi := by
  have hs := ivScaleR_pos
  have hvol_pos : 0 < unitBallVolEven d := unitBallVolEven_pos d
  have hvLo_s := iv_volBallEven_sound d (le_of_lt iv_pi_lo_pos) hlo0 iv_pi_sound hloIv
  have hvHi_s := iv_volBallEven_sound d (le_of_lt iv_pi_lo_pos) hhi0 iv_pi_sound hhiIv
  have hvLo_lt1 : unitBallVolEven d * tLo ^ d < 1 := by
    have h1 : ((Iv.volBallEven d (Nat.factorial d : ℤ) Iv.pi loIv).2 : ℝ) / ivScaleR < 1 := by
      rw [div_lt_one hs, ← ivScale_cast]; exact_mod_cast hbr1
    exact lt_of_le_of_lt hvLo_s.2 h1
  have hvHi_gt1 : 1 < unitBallVolEven d * tHi ^ d := by
    have h1 : 1 < ((Iv.volBallEven d (Nat.factorial d : ℤ) Iv.pi hiIv).1 : ℝ) / ivScaleR := by
      rw [one_lt_div hs, ← ivScale_cast]; exact_mod_cast hbr2
    exact lt_of_lt_of_le h1 hvHi_s.1
  have ht_gt : tLo < t := by
    by_contra hle; push Not at hle
    have hp : t ^ d ≤ tLo ^ d := pow_le_pow_left₀ ht0 hle d
    have := mul_le_mul_of_nonneg_left hp (le_of_lt hvol_pos)
    linarith
  have ht_lt : t < tHi := by
    by_contra hle; push Not at hle
    have hp : tHi ^ d ≤ t ^ d := pow_le_pow_left₀ htHi0 hle d
    have := mul_le_mul_of_nonneg_left hp (le_of_lt hvol_pos)
    linarith
  exact ⟨ht_gt, ht_lt⟩

private def rB128LoIv : Iv := Iv.ofRat 7854002159151 (10 ^ 12)
private def rB128HiIv : Iv := Iv.ofRat 7854002159152 (10 ^ 12)

private lemma rB128_bracket_checks :
    (Iv.volBallEven 64 (Nat.factorial 64 : ℤ) Iv.pi rB128LoIv).2 < IV_SCALE ∧
    IV_SCALE < (Iv.volBallEven 64 (Nat.factorial 64 : ℤ) Iv.pi rB128HiIv).1 := by
  rw [fact64Cache_eq, piCache_eq]
  decide +kernel

private lemma rB128_bracket_exact :
    ∀ t : ℝ, 0 ≤ t → unitBallVolEven 64 * t ^ 64 = 1 →
      (7854002159151 / 10 ^ 12 : ℝ) < t ∧ t < (7854002159152 / 10 ^ 12 : ℝ) ∧
      t / 130 < (604154013 / 10000000000 : ℝ) := by
  intro t ht0 hvol1
  set tLo : ℝ := 7854002159151 / 10 ^ 12
  set tHi : ℝ := 7854002159152 / 10 ^ 12
  have htLo_iv : Iv.Contains tLo rB128LoIv := by
    unfold rB128LoIv
    have h := iv_ofRat_sound 7854002159151 (10 ^ 12) (by norm_num)
    simpa only [tLo, Int.cast_pow, Int.cast_ofNat] using h
  have htHi_iv : Iv.Contains tHi rB128HiIv := by
    unfold rB128HiIv
    have h := iv_ofRat_sound 7854002159152 (10 ^ 12) (by norm_num)
    simpa only [tHi, Int.cast_pow, Int.cast_ofNat] using h
  have hbr := rB128_bracket_checks
  have hbrt := rBallEven_bracket_exact 64 tLo tHi rB128LoIv rB128HiIv
    (by dsimp [tHi]; norm_num)
    (iv_ofRat_lo_nonneg (by omega) (by norm_num))
    (iv_ofRat_lo_nonneg (by omega) (by norm_num))
    htLo_iv htHi_iv hbr.1 hbr.2 t ht0 hvol1
  exact ⟨hbrt.1, hbrt.2,
    lt_trans (div_lt_div_of_pos_right hbrt.2 (by norm_num)) (by dsimp [tHi]; norm_num)⟩

private def liu128CLoIv : Iv := Iv.ofRat 861840296929 (10 ^ 12)
private def liu128CHiIv : Iv := Iv.ofRat 861840296930 (10 ^ 12)
private def liu128WLoIv : Iv := Iv.ofRat 170630073145 (10 ^ 12)

private lemma dfo64_eq : (doubleFactOdd 64 : ℤ) =
    164749260436028300985882145742271020352352323765318815064452725844663571025238239569133424206748199462890625 := by
  decide +kernel

private lemma liu128_checks :
    0 < liu128WLoIv.1 ∧
    0 < (Iv.mulNonneg liu128CLoIv liu128CLoIv).1 ∧
    0 < (Iv.mulNonneg liu128CHiIv liu128CHiIv).1 ∧
    (Iv.ofRat ((2 : ℤ) ^ (2 * 64 - 1)) ((2 : ℤ) ^ (2 * 64) - 1)).2 <
      (Iv.p1Scaled4 64 (normP1IvOf 64) (ivP1Coeffs 64 65).1 (ivP1Coeffs 64 65).2 liu128CLoIv).1 ∧
    (Iv.p1Scaled4 64 (normP1IvOf 64) (ivP1Coeffs 64 65).1 (ivP1Coeffs 64 65).2 liu128CHiIv).2 <
      (Iv.ofRat ((2 : ℤ) ^ (2 * 64 - 1)) ((2 : ℤ) ^ (2 * 64) - 1)).1 ∧
    IV_SCALE < (Iv.liuWRatio 64 (doubleFactOdd 64 : ℤ) Iv.pi liu128CHiIv liu128WLoIv).1 := by
  rw [normP1_64Cache_eq, p1_64_revCache_eq, p1_64_tailCache_eq, piCache_eq, dfo64_eq]
  decide +kernel

private lemma liu128_bound :
    (∃ g, IsLiuBoundEven 64 g) ∧
    (∀ g, IsLiuBoundEven 64 g → g < (604521865 / 10000000000 : ℝ)) := by
  have hnp1 := normP1IvOf_sound 64 (by omega)
  have hchk := liu128_checks
  have hcLo_iv : Iv.Contains (861840296929 / 10 ^ 12 : ℝ) liu128CLoIv := by
    unfold liu128CLoIv
    have h := iv_ofRat_sound 861840296929 (10 ^ 12) (by norm_num)
    simpa only [Int.cast_pow, Int.cast_ofNat] using h
  have hcHi_iv : Iv.Contains (861840296930 / 10 ^ 12 : ℝ) liu128CHiIv := by
    unfold liu128CHiIv
    have h := iv_ofRat_sound 861840296930 (10 ^ 12) (by norm_num)
    simpa only [Int.cast_pow, Int.cast_ofNat] using h
  have hwLo_iv : Iv.Contains (170630073145 / 10 ^ 12 : ℝ) liu128WLoIv := by
    unfold liu128WLoIv
    have h := iv_ofRat_sound 170630073145 (10 ^ 12) (by norm_num)
    simpa only [Int.cast_pow, Int.cast_ofNat] using h
  have hcLo_nn : 0 ≤ liu128CLoIv.1 := by unfold liu128CLoIv; exact iv_ofRat_lo_nonneg (by omega) (by norm_num)
  have hcHi_nn : 0 ≤ liu128CHiIv.1 := by unfold liu128CHiIv; exact iv_ofRat_lo_nonneg (by omega) (by norm_num)
  exact liu_bound_exists_and_ub 64 65 (by omega) (by omega)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hnp1.1 hnp1.2
    hcLo_nn hcLo_iv
    hcHi_nn hcHi_iv
    hchk.1 hwLo_iv hchk.2.1 hchk.2.2.1 hchk.2.2.2.1 hchk.2.2.2.2.1 hchk.2.2.2.2.2
    (by norm_num)

theorem bw128_zero_mc_lb_and_vol_scaling_lemma
    (M : VoronoiCDFModel 64)
    (hSpec : HasMinimalShellSpectrum 64 M 1260230400 (Real.sqrt 2)
      [((1 / 2 : ℚ), 21336), ((1 / 4 : ℚ), 12094464), ((1 / 8 : ℚ), 266338304),
       ((0 : ℚ), 703322190),
       ((-(1 / 8) : ℚ), 266338304), ((-(1 / 4) : ℚ), 12094464), ((-(1 / 2) : ℚ), 21336)]) :
    ((60495 / 1000000 : ℝ) ≤ M.G ∧
      (∀ t : ℝ, 0 ≤ t → unitBallVolEven 64 * t ^ 64 = 1 →
        (7854002159151 / 10 ^ 12 : ℝ) < t ∧ t < (7854002159152 / 10 ^ 12 : ℝ) ∧
        t / 130 < (604154013 / 10000000000 : ℝ)) ∧
      (∃ g, IsLiuBoundEven 64 g) ∧
      (∀ g, IsLiuBoundEven 64 g → g < (604521865 / 10000000000 : ℝ)) ∧
      (604154013 / 10000000000 : ℝ) < (604521865 / 10000000000 : ℝ) ∧
      (604521865 / 10000000000 : ℝ) < (60495 / 1000000 : ℝ)) ∧
    ((∀ c ∈ ([1 / 2, 1 / 4, 1 / 8, 0, -(1 / 8), -(1 / 4), -(1 / 2)] : List ℝ),
      PrekopaLogConcave 62 c) →
      (60579 / 1000000 : ℝ) ≤ M.G) ∧
    (∀ (n : ℕ), 2 ≤ n → ∀ (ε : ℝ), 0 ≤ ε → ε ≤ 1 / 4 →
      (1 - ε) ^ (-(2 : ℝ) / (n : ℝ)) - 1 ≤ (3 / (n : ℝ)) * ε) := by
  have hh0 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hh2_eq : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hh2_iv : Iv.Contains ((Real.sqrt 2) ^ 2) bw128H2Iv := by
    unfold bw128H2Iv; rw [hh2_eq]; simpa using iv_ofInt_sound 2
  have hh_iv : Iv.Contains (Real.sqrt 2) bw128HIv :=
    iv_sqrt_nonneg_sound (by dsimp [bw128H2Iv, Iv.ofInt]; exact mul_nonneg (by omega) (le_of_lt ivScale_pos))
      (by rw [← hh2_eq]; exact hh2_iv)
  have hnp1 := normP1IvOf_sound 64 (by omega)
  have hnp2 := normP2IvOf_sound 64 (by omega)
  have hposA := bw128_angles_cosA_pos
  refine ⟨⟨?_, rB128_bracket_exact, liu128_bound.1, liu128_bound.2, by norm_num, by norm_num⟩, ?_, ?_⟩
  · -- (1) Unconditional monotone lower bound (useLC = false, ZERO PrekopaLogConcave!)
    obtain ⟨gLo, hev, hchk⟩ := checkGOpt_sound bw128CheckMono_eq_true
    unfold bw128EvalMono at hev
    have hang : ∀ i (hi1 : i < [((1 / 2 : ℚ), 21336), ((1 / 4 : ℚ), 12094464), ((1 / 8 : ℚ), 266338304),
        ((0 : ℚ), 703322190), ((-(1 / 8) : ℚ), 266338304), ((-(1 / 4) : ℚ), 12094464),
        ((-(1 / 2) : ℚ), 21336)].length) (hi2 : i < bw128AnglesMono.length),
        let cm := ([((1 / 2 : ℚ), 21336), ((1 / 4 : ℚ), 12094464), ((1 / 8 : ℚ), 266338304),
          ((0 : ℚ), 703322190), ((-(1 / 8) : ℚ), 266338304), ((-(1 / 4) : ℚ), 12094464),
          ((-(1 / 2) : ℚ), 21336)] : List (ℚ × ℕ))[i]
        let e := bw128AnglesMono[i]
        e.mult = cm.2 ∧ -1 < (cm.1 : ℝ) ∧ (cm.1 : ℝ) < 1 ∧
        Iv.Contains (Real.sqrt ((1 + (cm.1 : ℝ)) / 2)) e.cosA ∧
        Iv.Contains (Real.sqrt ((1 - (cm.1 : ℝ)) / 2) / Real.sqrt ((1 + (cm.1 : ℝ)) / 2)) e.tanA ∧
        (false = true → PrekopaLogConcave (64 - 2) (cm.1 : ℝ)) := by
      intro i hi1 hi2
      have hi7 : i < 7 := hi1
      interval_cases i
      · have hs := mkIvAngleEntry_rat_sound (c := 1 / 2) (p := 1) (q := 2) (by omega) (by omega) (by omega) (by norm_num) 21336 6 hposA.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun h => by cases h⟩
      · have hs := mkIvAngleEntry_rat_sound (c := 1 / 4) (p := 1) (q := 4) (by omega) (by omega) (by omega) (by norm_num) 12094464 5 hposA.2.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun h => by cases h⟩
      · have hs := mkIvAngleEntry_rat_sound (c := 1 / 8) (p := 1) (q := 8) (by omega) (by omega) (by omega) (by norm_num) 266338304 3 hposA.2.2.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun h => by cases h⟩
      · have hs := mkIvAngleEntry_rat_sound (c := 0) (p := 0) (q := 1) (by omega) (by omega) (by omega) (by norm_num) 703322190 2 hposA.2.2.2.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun h => by cases h⟩
      · have hs := mkIvAngleEntry_rat_sound (c := -(1 / 8)) (p := -1) (q := 8) (by omega) (by omega) (by omega) (by norm_num) 266338304 1 hposA.2.2.2.2.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun h => by cases h⟩
      · have hs := mkIvAngleEntry_rat_sound (c := -(1 / 4)) (p := -1) (q := 4) (by omega) (by omega) (by omega) (by norm_num) 12094464 1 hposA.2.2.2.2.2.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun h => by cases h⟩
      · have hs := mkIvAngleEntry_rat_sound (c := -(1 / 2)) (p := -1) (q := 2) (by omega) (by omega) (by omega) (by norm_num) 21336 1 hposA.2.2.2.2.2.2.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun h => by cases h⟩
    have hG := iv_voronoiCDFGridLB_sound 64 (by omega) M (le_of_lt iv_pi_lo_pos) iv_pi_sound hh2_iv
      (fun t tIv pInHi ht_gt ht_iv hstep =>
        iv_stepPInSpectrum_sound 64 65 (by omega) (by omega) (by decide +kernel) hh0 hSpec
          hh_iv hnp1.1 hnp1.2 hnp2.1 hnp2.2 rfl hang ht_gt ht_iv hstep)
      hev
    have hres := rat_le_of_iv_gLo (p := 60495) (q := 1000000) (by omega) hG hchk
    simpa only [Int.cast_ofNat] using hres
  · -- (2) Tight Prékopa–Leindler lower bound (useLC = true)
    intro hLC
    obtain ⟨gLo, hev, hchk⟩ := checkGOpt_sound bw128CheckLC_eq_true
    unfold bw128EvalLC at hev
    have hang : ∀ i (hi1 : i < [((1 / 2 : ℚ), 21336), ((1 / 4 : ℚ), 12094464), ((1 / 8 : ℚ), 266338304),
        ((0 : ℚ), 703322190), ((-(1 / 8) : ℚ), 266338304), ((-(1 / 4) : ℚ), 12094464),
        ((-(1 / 2) : ℚ), 21336)].length) (hi2 : i < bw128AnglesLC.length),
        let cm := ([((1 / 2 : ℚ), 21336), ((1 / 4 : ℚ), 12094464), ((1 / 8 : ℚ), 266338304),
          ((0 : ℚ), 703322190), ((-(1 / 8) : ℚ), 266338304), ((-(1 / 4) : ℚ), 12094464),
          ((-(1 / 2) : ℚ), 21336)] : List (ℚ × ℕ))[i]
        let e := bw128AnglesLC[i]
        e.mult = cm.2 ∧ -1 < (cm.1 : ℝ) ∧ (cm.1 : ℝ) < 1 ∧
        Iv.Contains (Real.sqrt ((1 + (cm.1 : ℝ)) / 2)) e.cosA ∧
        Iv.Contains (Real.sqrt ((1 - (cm.1 : ℝ)) / 2) / Real.sqrt ((1 + (cm.1 : ℝ)) / 2)) e.tanA ∧
        (true = true → PrekopaLogConcave (64 - 2) (cm.1 : ℝ)) := by
      intro i hi1 hi2
      have hi7 : i < 7 := hi1
      interval_cases i
      · have hs := mkIvAngleEntry_rat_sound (c := 1 / 2) (p := 1) (q := 2) (by omega) (by omega) (by omega) (by norm_num) 21336 5 hposA.2.2.2.2.2.2.2.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
          change PrekopaLogConcave 62 ((1 / 2 : ℚ) : ℝ)
          rw [show ((1 / 2 : ℚ) : ℝ) = 1 / 2 by norm_num]; exact hLC _ (by simp)⟩
      · have hs := mkIvAngleEntry_rat_sound (c := 1 / 4) (p := 1) (q := 4) (by omega) (by omega) (by omega) (by norm_num) 12094464 4 hposA.2.2.2.2.2.2.2.2
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
          change PrekopaLogConcave 62 ((1 / 4 : ℚ) : ℝ)
          rw [show ((1 / 4 : ℚ) : ℝ) = 1 / 4 by norm_num]; exact hLC _ (by simp)⟩
      · have hs := mkIvAngleEntry_rat_sound (c := 1 / 8) (p := 1) (q := 8) (by omega) (by omega) (by omega) (by norm_num) 266338304 3 hposA.2.2.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
          change PrekopaLogConcave 62 ((1 / 8 : ℚ) : ℝ)
          rw [show ((1 / 8 : ℚ) : ℝ) = 1 / 8 by norm_num]; exact hLC _ (by simp)⟩
      · have hs := mkIvAngleEntry_rat_sound (c := 0) (p := 0) (q := 1) (by omega) (by omega) (by omega) (by norm_num) 703322190 2 hposA.2.2.2.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
          change PrekopaLogConcave 62 ((0 : ℚ) : ℝ)
          rw [show ((0 : ℚ) : ℝ) = 0 by norm_num]; exact hLC _ (by simp)⟩
      · have hs := mkIvAngleEntry_rat_sound (c := -(1 / 8)) (p := -1) (q := 8) (by omega) (by omega) (by omega) (by norm_num) 266338304 1 hposA.2.2.2.2.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
          change PrekopaLogConcave 62 ((-(1 / 8) : ℚ) : ℝ)
          rw [show ((-(1 / 8) : ℚ) : ℝ) = -(1 / 8) by norm_num]; exact hLC _ (by simp)⟩
      · have hs := mkIvAngleEntry_rat_sound (c := -(1 / 4)) (p := -1) (q := 4) (by omega) (by omega) (by omega) (by norm_num) 12094464 1 hposA.2.2.2.2.2.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
          change PrekopaLogConcave 62 ((-(1 / 4) : ℚ) : ℝ)
          rw [show ((-(1 / 4) : ℚ) : ℝ) = -(1 / 4) by norm_num]; exact hLC _ (by simp)⟩
      · have hs := mkIvAngleEntry_rat_sound (c := -(1 / 2)) (p := -1) (q := 2) (by omega) (by omega) (by omega) (by norm_num) 21336 1 hposA.2.2.2.2.2.2.1
        exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2, fun _ => by
          change PrekopaLogConcave 62 ((-(1 / 2) : ℚ) : ℝ)
          rw [show ((-(1 / 2) : ℚ) : ℝ) = -(1 / 2) by norm_num]; exact hLC _ (by simp)⟩
    have hG := iv_voronoiCDFGridLB_sound 64 (by omega) M (le_of_lt iv_pi_lo_pos) iv_pi_sound hh2_iv
      (fun t tIv pInHi ht_gt ht_iv hstep =>
        iv_stepPInSpectrum_sound 64 65 (by omega) (by omega) (by decide +kernel) hh0 hSpec
          hh_iv hnp1.1 hnp1.2 hnp2.1 hnp2.2 rfl hang ht_gt ht_iv hstep)
      hev
    have hres := rat_le_of_iv_gLo (p := 60579) (q := 1000000) (by omega) hG hchk
    simpa only [Int.cast_ofNat] using hres
  · -- (3) Elementary phase-transition inequality `(1 - ε)^{-2/n} - 1 ≤ (3/n) ε`
    intro n hn ε hε0 hε1
    have hnR : (2 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have hn_pos : (0 : ℝ) < (n : ℝ) := by linarith
    have hn_ne : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
    have h1me_pos : 0 < 1 - ε := by linarith
    set a := (1 - ε) ^ (-(2 : ℝ) / (n : ℝ))
    set b := 1 + (3 / (n : ℝ)) * ε
    have ha_pos : 0 < a := Real.rpow_pos_of_pos h1me_pos _
    have hb_pos : 0 < b := by
      have : 0 ≤ (3 / (n : ℝ)) * ε := by positivity
      linarith
    have ha_pow : a ^ n = ((1 - ε) ^ 2)⁻¹ := by
      dsimp only [a]
      rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt h1me_pos),
          div_mul_cancel₀ _ hn_ne, Real.rpow_neg (le_of_lt h1me_pos),
          show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
    have hb_ge : 1 + 3 * ε + (9 / 4 : ℝ) * ε ^ 2 ≤ b ^ n := by
      have hbern := bernoulli_second_order n hn (x := (3 / (n : ℝ)) * ε) (by positivity)
      have hterm1 : (n : ℝ) * ((3 / (n : ℝ)) * ε) = 3 * ε := by field_simp [hn_ne]
      have hterm2 : (9 / 4 : ℝ) * ε ^ 2 ≤
          ((n : ℝ) * ((n : ℝ) - 1) / 2) * ((3 / (n : ℝ)) * ε) ^ 2 := by
        have hrew : ((n : ℝ) * ((n : ℝ) - 1) / 2) * ((3 / (n : ℝ)) * ε) ^ 2 =
            (9 / 2 : ℝ) * (((n : ℝ) - 1) / (n : ℝ)) * ε ^ 2 := by
          field_simp [hn_ne]; ring
        rw [hrew]
        have hfrac : (1 / 2 : ℝ) ≤ ((n : ℝ) - 1) / (n : ℝ) := by
          rw [le_div_iff₀ hn_pos]; linarith
        nlinarith [sq_nonneg ε]
      linarith
    have hpoly : 1 ≤ (1 - ε) ^ 2 * (1 + 3 * ε + (9 / 4 : ℝ) * ε ^ 2) := by
      have hrem : (1 - ε) ^ 2 * (1 + 3 * ε + (9 / 4 : ℝ) * ε ^ 2) - 1 =
          ε * (1 - (11 / 4 : ℝ) * ε - (3 / 2 : ℝ) * ε ^ 2 + (9 / 4 : ℝ) * ε ^ 3) := by ring
      have hε2 : ε ^ 2 ≤ 1 / 16 := by nlinarith
      have hε3 : 0 ≤ ε ^ 3 := pow_nonneg hε0 3
      have hbr : 0 ≤ 1 - (11 / 4 : ℝ) * ε - (3 / 2 : ℝ) * ε ^ 2 + (9 / 4 : ℝ) * ε ^ 3 := by
        linarith
      nlinarith [mul_nonneg hε0 hbr]
    have hpow_le : a ^ n ≤ b ^ n := by
      rw [ha_pow, inv_le_iff_one_le_mul₀ (sq_pos_of_pos h1me_pos), mul_comm (b ^ n)]
      exact le_trans hpoly (mul_le_mul_of_nonneg_left hb_ge (sq_nonneg _))
    have hab : a ≤ b := le_of_pow_le_pow_left₀ (by omega : n ≠ 0) (le_of_lt hb_pos) hpow_le
    dsimp only [a, b] at hab
    linarith

/-! ### Theorem 11: `Ne_64` & `N_64^(2)` Sub-Poisson `E_1 < 1` & Zero-MC Bounds -/

private def rB64LoIv : Iv := Iv.ofRat 40712755249687 (10 ^ 13)
private def rB64HiIv : Iv := Iv.ofRat 40712755249688 (10 ^ 13)
private def rB64BoxIv : Iv := (rB64LoIv.1, rB64HiIv.2)

private lemma rBoxSqrtCache_eq : Iv.sqrtNonneg rB64BoxIv = rBoxSqrtCache := by decide +kernel

private lemma rB64_bracket_checks :
    (Iv.volBallEven 32 (Nat.factorial 32 : ℤ) Iv.pi rB64LoIv).2 < IV_SCALE ∧
    IV_SCALE < (Iv.volBallEven 32 (Nat.factorial 32 : ℤ) Iv.pi rB64HiIv).1 ∧
    0 ≤ rB64BoxIv.1 ∧
    0 < (Iv.sqrtNonneg rB64BoxIv).1 := by
  rw [fact32Cache_eq, piCache_eq, rBoxSqrtCache_eq]
  decide +kernel

private def ne64Theta14Cache : List ℤ :=
  [1, 0, 0, 0, 0, 0, 138458880, 15482327040, 973804265280, 37527682805760,
   983531592449280, 18878469131612160, 280164494820672000, 3349945087383121920,
   33324456406105624320]

private def n64Theta11Cache : List ℤ :=
  [1, 0, 0, 0, 0, 310210560, 85566412800, 10193519001600, 639806808009600,
   24647054956339200, 646042058490470400, 12399971651820748800]

private def thetaA2_14Cache : List ℤ :=
  [1, 6, 0, 6, 6, 0, 0, 12, 0, 6, 0, 0, 6, 12, 0]
private def theta2Mod3_14Cache : List ℤ :=
  [1, 12, 36, 12, 84, 72, 36, 96, 180, 12, 216, 144, 84, 168, 288]
private def euler14Cache : List ℤ :=
  [1, -1, -1, 0, 0, 1, 0, 1, 0, 0, 0, 0, -1, 0, 0]
private def delta3_14Cache : List ℤ :=
  [0, 1, -6, 9, 4, 6, -54, -40, 168, 81, -36, -564, 36, 638, 240]
private def b3_14_0Cache : List ℤ :=
  [1, 192, 17856, 1071552, 46640064, 1569149568, 42468942528, 950243430912, 17928496377792,
   289532754146496, 4049404017234048, 49516143295783680, 533590232990220480,
   5102089076646814848, 43554345925795729920]
private def b3_14_1Cache : List ℤ :=
  [0, 1, 150, 10773, 492964, 16134150, 401924430, 7918424864, 126553036440, 1670002881849,
   18426469652100, 171554796925260, 1356727681432692, 9159721512156086, 53005706162189760]
private def b3_14_2Cache : List ℤ :=
  [0, 0, 1, 108, 5454, 170660, 3694005, 58421196, 693987764, 6250279788, 42301454310,
   207111959212, 652225392486, 670290030792, -4760856640576]
private def b3_14_3Cache : List ℤ :=
  [0, 0, 0, 1, 66, 1899, 30552, 286185, 1325340, -1100223, -47768376, -188524431,
   361696426, 4469391606, 4144175640]
private def b3_14_4Cache : List ℤ :=
  [0, 0, 0, 0, 1, 24, 108, -1448, -11058, 46656, 437924, -1232016, -10033227,
   28890064, 136078284]
private def b3_14_5Cache : List ℤ :=
  [0, 0, 0, 0, 0, 1, -18, 81, 572, -7776, 28026, 40034, -719280, 2841318, -6082402]

private lemma thetaA2_14_eq : thetaA2 14 = thetaA2_14Cache := by decide +kernel
private lemma theta2Mod3_14_eq : theta2Mod3 14 = theta2Mod3_14Cache := by
  unfold theta2Mod3; rw [thetaA2_14_eq]; decide +kernel
private lemma euler14_eq : eulerSeries 14 = euler14Cache := by decide +kernel
private lemma delta3_14_eq : delta3 14 = delta3_14Cache := by
  unfold delta3; dsimp only; rw [euler14_eq]; decide +kernel
private lemma b3_14_0_eq : basisM32Gamma0_3 14 0 = b3_14_0Cache := by
  unfold basisM32Gamma0_3; rw [theta2Mod3_14_eq, delta3_14_eq]; decide +kernel
private lemma b3_14_1_eq : basisM32Gamma0_3 14 1 = b3_14_1Cache := by
  unfold basisM32Gamma0_3; rw [theta2Mod3_14_eq, delta3_14_eq]; decide +kernel
private lemma b3_14_2_eq : basisM32Gamma0_3 14 2 = b3_14_2Cache := by
  unfold basisM32Gamma0_3; rw [theta2Mod3_14_eq, delta3_14_eq]; decide +kernel
private lemma b3_14_3_eq : basisM32Gamma0_3 14 3 = b3_14_3Cache := by
  unfold basisM32Gamma0_3; rw [theta2Mod3_14_eq, delta3_14_eq]; decide +kernel
private lemma b3_14_4_eq : basisM32Gamma0_3 14 4 = b3_14_4Cache := by
  unfold basisM32Gamma0_3; rw [theta2Mod3_14_eq, delta3_14_eq]; decide +kernel
private lemma b3_14_5_eq : basisM32Gamma0_3 14 5 = b3_14_5Cache := by
  unfold basisM32Gamma0_3; rw [theta2Mod3_14_eq, delta3_14_eq]; decide +kernel

private lemma ne64Theta14_eq : ne64Theta 14 = ne64Theta14Cache := by
  unfold ne64Theta
  rw [b3_14_0_eq, b3_14_1_eq, b3_14_2_eq, b3_14_3_eq, b3_14_4_eq, b3_14_5_eq]
  decide +kernel
private lemma n64Theta11_eq : n64Theta 11 = n64Theta11Cache := by decide +kernel

private def ivE1ShellSum (normP1Iv : Iv) (p1Rev : List Iv) (p1Tail : Iv)
    (denIv rtIv : Iv) (th : List ℤ) (ks : List ℕ) : Option ℤ :=
  ks.foldlM (fun acc (k : ℕ) =>
    let qIv := Iv.divPos (Iv.ofInt (k : ℤ)) denIv
    if 0 ≤ qIv.1 then
      let cIv := Iv.divPos (Iv.sqrtNonneg qIv) rtIv
      match Iv.p1SphereEvenOpt 32 normP1Iv p1Rev p1Tail cIv with
      | none => none
      | some p1Iv => some (acc + qCoeff th k * p1Iv.2)
    else none) 0

private lemma ivE1ShellSum_sound {den t : ℝ} {normP1Iv denIv rtIv : Iv}
    (hden_pos : 0 < den) (hden_iv_pos : 0 < denIv.1) (hden_iv : Iv.Contains den denIv)
    (ht_pos : 0 < t) (hrt_iv_pos : 0 < rtIv.1) (hrt_iv : Iv.Contains (Real.sqrt t) rtIv)
    (hnorm0 : 0 ≤ normP1Iv.1)
    (hnorm : Iv.Contains ((doubleFactEven 31 : ℝ) / ((doubleFactOdd 31 : ℝ) * Real.pi)) normP1Iv)
    (th : List ℤ) :
    ∀ (ks : List ℕ) (acc tot : ℤ),
      (∀ k ∈ ks, 1 ≤ k ∧ 0 ≤ qCoeff th k) →
      ks.foldlM (fun a (k : ℕ) =>
        let qIv := Iv.divPos (Iv.ofInt (k : ℤ)) denIv
        if 0 ≤ qIv.1 then
          let cIv := Iv.divPos (Iv.sqrtNonneg qIv) rtIv
          match Iv.p1SphereEvenOpt 32 normP1Iv (ivP1Coeffs 32 50).1 (ivP1Coeffs 32 50).2 cIv with
          | none => none
          | some p1Iv => some (a + qCoeff th k * p1Iv.2)
        else none) acc = some tot →
      (acc : ℝ) / ivScaleR +
        (ks.map (fun k => (qCoeff th k : ℝ) * p1SphereEven 32 (Real.sqrt ((k : ℝ) / den) / Real.sqrt t))).sum ≤
        (tot : ℝ) / ivScaleR := by
  intro ks
  induction ks with
  | nil =>
    intro acc tot _ hev
    simp only [List.foldlM_nil, Option.pure_def, Option.some.injEq] at hev
    rw [← hev]; simp
  | cons k ks' ih =>
    intro acc tot hks hev
    simp only [List.foldlM_cons, Option.bind_eq_bind] at hev
    set qIv := Iv.divPos (Iv.ofInt (k : ℤ)) denIv
    have hq0 : 0 ≤ qIv.1 := by by_contra h; simp only [h, ↓reduceIte, Option.bind_none, reduceCtorEq] at hev
    simp only [hq0, ↓reduceIte] at hev
    set cIv := Iv.divPos (Iv.sqrtNonneg qIv) rtIv
    cases hp1 : Iv.p1SphereEvenOpt 32 normP1Iv (ivP1Coeffs 32 50).1 (ivP1Coeffs 32 50).2 cIv with
    | none => simp only [hp1, Option.bind_none, reduceCtorEq] at hev
    | some p1Iv =>
      simp only [hp1, Option.bind_some] at hev
      have hk0 := hks k (by simp)
      have hq_iv : Iv.Contains ((k : ℝ) / den) qIv :=
        iv_div_pos_sound hden_iv_pos (by simpa only [Int.cast_natCast] using iv_ofInt_sound (k : ℤ)) hden_iv
      have hsq_iv : Iv.Contains (Real.sqrt ((k : ℝ) / den)) (Iv.sqrtNonneg qIv) :=
        iv_sqrt_nonneg_sound hq0 hq_iv
      have hc_iv : Iv.Contains (Real.sqrt ((k : ℝ) / den) / Real.sqrt t) cIv :=
        iv_div_pos_sound hrt_iv_pos hsq_iv hrt_iv
      have hc_pos : 0 < Real.sqrt ((k : ℝ) / den) / Real.sqrt t :=
        div_pos (Real.sqrt_pos.mpr (div_pos (by exact_mod_cast hk0.1) hden_pos)) (Real.sqrt_pos.mpr ht_pos)
      have hp1_s := iv_p1SphereEvenOpt_sound 32 50 (by omega) (by omega) hnorm0 hnorm hc_pos hc_iv hp1
      have hih := ih (acc + qCoeff th k * p1Iv.2) tot (fun j hj => hks j (by simp [hj])) hev
      have hterm : (qCoeff th k : ℝ) * p1SphereEven 32 (Real.sqrt ((k : ℝ) / den) / Real.sqrt t) ≤
          ((qCoeff th k * p1Iv.2 : ℤ) : ℝ) / ivScaleR := by
        rw [Int.cast_mul, mul_div_assoc]
        exact mul_le_mul_of_nonneg_left hp1_s.2 (by exact_mod_cast hk0.2)
      simp only [List.map_cons, List.sum_cons]
      rw [Int.cast_add, add_div] at hih
      linarith

private def ne64E1Eval : Option ℤ :=
  ivE1ShellSum (normP1IvOf 32) (ivP1Coeffs 32 50).1 (ivP1Coeffs 32 50).2
    (Iv.mulIntNonneg 2 (Iv.sqrtNonneg (Iv.ofInt 3))) (Iv.sqrtNonneg rB64BoxIv)
    ne64Theta14Cache [6, 7, 8, 9, 10, 11, 12, 13, 14]

private def n64E1Eval : Option ℤ :=
  ivE1ShellSum (normP1IvOf 32) (ivP1Coeffs 32 50).1 (ivP1Coeffs 32 50).2
    (Iv.mulIntNonneg 2 (Iv.sqrtNonneg (Iv.ofInt 2))) (Iv.sqrtNonneg rB64BoxIv)
    n64Theta11Cache [5, 6, 7, 8, 9, 10, 11]

private lemma d3_d2_pos :
    0 < (Iv.mulIntNonneg 2 (Iv.sqrtNonneg (Iv.ofInt 3))).1 ∧
    0 < (Iv.mulIntNonneg 2 (Iv.sqrtNonneg (Iv.ofInt 2))).1 := by
  decide +kernel

private lemma d3Cache_eq : Iv.mulIntNonneg 2 (Iv.sqrtNonneg (Iv.ofInt 3)) = d3Cache := by decide +kernel
private lemma d2Cache_eq : Iv.mulIntNonneg 2 (Iv.sqrtNonneg (Iv.ofInt 2)) = d2Cache := by decide +kernel

private lemma ne64E1Check_eq_true : checkLtOpt 976 1000 ne64E1Eval = true := by
  unfold ne64E1Eval
  rw [normP1_32Cache_eq, p1_32_revCache_eq, p1_32_tailCache_eq, d3Cache_eq, rBoxSqrtCache_eq]
  decide +kernel

private lemma n64E1Check_eq_true : checkLtOpt 975 1000 n64E1Eval = true := by
  unfold n64E1Eval
  rw [normP1_32Cache_eq, p1_32_revCache_eq, p1_32_tailCache_eq, d2Cache_eq, rBoxSqrtCache_eq]
  decide +kernel

private def n64H2Iv : Iv := Iv.divPos (Iv.ofRat 5 2) (Iv.sqrtNonneg (Iv.ofInt 2))
private def n64HIv : Iv := Iv.sqrtNonneg n64H2Iv

private def n64Grid : List (ℤ × ℤ) :=
  [(375, 100), (388, 100), (395, 100)] ++
  (List.range 16).map (fun k => (3990 + 6 * (k : ℤ), 1000)) ++
  [(4082, 1000), (4084, 1000), (4086, 1000)]

private def n64EvalG : Option ℤ :=
  Iv.voronoiCDFGridLB 32 (Nat.factorial 32 : ℤ) Iv.pi n64H2Iv
    (Iv.stepPInN64Dual n64HIv (normP1IvOf 32) (normP2IvOf 32)
      (ivP1Coeffs 32 50).1 (ivP1Coeffs 32 50).2
      (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
      (mkIvAngleEntry 0 1 1 3)
      (mkIvSymAnglePair 1 10 3 2) (mkIvSymAnglePair 2 10 4 2)
      (mkIvSymAnglePair 3 10 4 2) (mkIvSymAnglePair 4 10 5 2)
      (mkIvSymAnglePair 5 10 6 2))
    n64Grid

private lemma n64H2Cache_eq : n64H2Iv = n64H2Cache := by decide +kernel
private lemma n64HCache_eq : n64HIv = n64HCache := by
  unfold n64HIv; rw [n64H2Cache_eq]; decide +kernel
private lemma n64A0Cache_eq : mkIvAngleEntry 0 1 1 3 = n64A0Cache := eqIvAng_sound (by decide +kernel)
private lemma n64S1Cache_eq : mkIvSymAnglePair 1 10 3 2 = n64S1Cache := eqIvSym_sound (by decide +kernel)
private lemma n64S2Cache_eq : mkIvSymAnglePair 2 10 4 2 = n64S2Cache := eqIvSym_sound (by decide +kernel)
private lemma n64S3Cache_eq : mkIvSymAnglePair 3 10 4 2 = n64S3Cache := eqIvSym_sound (by decide +kernel)
private lemma n64S4Cache_eq : mkIvSymAnglePair 4 10 5 2 = n64S4Cache := eqIvSym_sound (by decide +kernel)
private lemma n64S5Cache_eq : mkIvSymAnglePair 5 10 6 2 = n64S5Cache := eqIvSym_sound (by decide +kernel)

private lemma n64CheckBound_eq_true : checkGOpt 61763 1000000 n64EvalG = true := by
  unfold n64EvalG
  rw [fact32Cache_eq, piCache_eq, n64H2Cache_eq, n64HCache_eq,
      normP1_32Cache_eq, normP2_32Cache_eq, p1_32_revCache_eq, p1_32_tailCache_eq,
      bm30LitCache_eq, bm29LitCache_eq,
      n64A0Cache_eq, n64S1Cache_eq, n64S2Cache_eq, n64S3Cache_eq, n64S4Cache_eq, n64S5Cache_eq]
  decide +kernel

private def ne64H2Iv : Iv := Iv.sqrtNonneg (Iv.ofInt 3)
private def ne64HIv : Iv := Iv.sqrtNonneg ne64H2Iv

private def ne64Grid : List (ℤ × ℤ) :=
  [(375, 100), (392, 100), (400, 100)] ++
  (List.range 6).map (fun k => (4030 + 8 * (k : ℤ), 1000)) ++
  [(4075, 1000), (4077, 1000), (4079, 1000)]

private def ne64EvalG : Option ℤ :=
  Iv.voronoiCDFGridLB 32 (Nat.factorial 32 : ℤ) Iv.pi ne64H2Iv
    (Iv.stepPInNe64Dual ne64HIv (normP1IvOf 32) (normP2IvOf 32)
      (ivP1Coeffs 32 50).1 (ivP1Coeffs 32 50).2
      (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
      (mkIvAngleEntry 0 1 1 2)
      (mkIvSymAnglePair 1 12 2 1) (mkIvSymAnglePair 2 12 2 1)
      (mkIvSymAnglePair 3 12 2 1) (mkIvSymAnglePair 4 12 2 1)
      (mkIvSymAnglePair 5 12 3 1) (mkIvSymAnglePair 6 12 3 1))
    ne64Grid

private lemma ne64H2Cache_eq : ne64H2Iv = ne64H2Cache := by decide +kernel
private lemma ne64HCache_eq : ne64HIv = ne64HCache := by
  unfold ne64HIv; rw [ne64H2Cache_eq]; decide +kernel
private lemma ne64A0Cache_eq : mkIvAngleEntry 0 1 1 2 = ne64A0Cache := eqIvAng_sound (by decide +kernel)
private lemma ne64S1Cache_eq : mkIvSymAnglePair 1 12 2 1 = ne64S1Cache := eqIvSym_sound (by decide +kernel)
private lemma ne64S2Cache_eq : mkIvSymAnglePair 2 12 2 1 = ne64S2Cache := eqIvSym_sound (by decide +kernel)
private lemma ne64S3Cache_eq : mkIvSymAnglePair 3 12 2 1 = ne64S3Cache := eqIvSym_sound (by decide +kernel)
private lemma ne64S4Cache_eq : mkIvSymAnglePair 4 12 2 1 = ne64S4Cache := eqIvSym_sound (by decide +kernel)
private lemma ne64S5Cache_eq : mkIvSymAnglePair 5 12 3 1 = ne64S5Cache := eqIvSym_sound (by decide +kernel)
private lemma ne64S6Cache_eq : mkIvSymAnglePair 6 12 3 1 = ne64S6Cache := eqIvSym_sound (by decide +kernel)

private lemma ne64CheckBound_eq_true : checkGOpt 61689 1000000 ne64EvalG = true := by
  unfold ne64EvalG
  rw [fact32Cache_eq, piCache_eq, ne64H2Cache_eq, ne64HCache_eq,
      normP1_32Cache_eq, normP2_32Cache_eq, p1_32_revCache_eq, p1_32_tailCache_eq,
      bm30LitCache_eq, bm29LitCache_eq,
      ne64A0Cache_eq, ne64S1Cache_eq, ne64S2Cache_eq, ne64S3Cache_eq,
      ne64S4Cache_eq, ne64S5Cache_eq, ne64S6Cache_eq]
  decide +kernel

private lemma rB64_bracket_exact :
    ∀ t : ℝ, 0 ≤ t → unitBallVolEven 32 * t ^ 32 = 1 →
      (40712755249687 / 10 ^ 13 : ℝ) < t ∧ t < (40712755249688 / 10 ^ 13 : ℝ) := by
  intro t ht0 hvol1
  have hs := ivScaleR_pos
  have hbr := rB64_bracket_checks
  have hvol_pos : 0 < unitBallVolEven 32 := by
    unfold unitBallVolEven; have := Real.pi_pos; positivity
  set tLo : ℝ := 40712755249687 / 10 ^ 13
  set tHi : ℝ := 40712755249688 / 10 ^ 13
  have htLo_iv : Iv.Contains tLo rB64LoIv := by
    unfold rB64LoIv
    have h := iv_ofRat_sound 40712755249687 (10 ^ 13) (by positivity)
    simpa only [tLo, Int.cast_pow, Int.cast_ofNat] using h
  have htHi_iv : Iv.Contains tHi rB64HiIv := by
    unfold rB64HiIv
    have h := iv_ofRat_sound 40712755249688 (10 ^ 13) (by positivity)
    simpa only [tHi, Int.cast_pow, Int.cast_ofNat] using h
  have hrLo0 : 0 ≤ rB64LoIv.1 := iv_ofRat_lo_nonneg (by omega) (by positivity)
  have hrHi0 : 0 ≤ rB64HiIv.1 := iv_ofRat_lo_nonneg (by omega) (by positivity)
  have hvLo_s := iv_volBallEven_sound 32 (le_of_lt iv_pi_lo_pos) hrLo0 iv_pi_sound htLo_iv
  have hvHi_s := iv_volBallEven_sound 32 (le_of_lt iv_pi_lo_pos) hrHi0 iv_pi_sound htHi_iv
  have hvLo_lt1 : unitBallVolEven 32 * tLo ^ 32 < 1 := by
    have h1 : ((Iv.volBallEven 32 (Nat.factorial 32 : ℤ) Iv.pi rB64LoIv).2 : ℝ) / ivScaleR < 1 := by
      rw [div_lt_one hs, ← ivScale_cast]; exact_mod_cast hbr.1
    exact lt_of_le_of_lt hvLo_s.2 h1
  have hvHi_gt1 : 1 < unitBallVolEven 32 * tHi ^ 32 := by
    have h1 : 1 < ((Iv.volBallEven 32 (Nat.factorial 32 : ℤ) Iv.pi rB64HiIv).1 : ℝ) / ivScaleR := by
      rw [one_lt_div hs, ← ivScale_cast]; exact_mod_cast hbr.2.1
    exact lt_of_lt_of_le h1 hvHi_s.1
  have ht_gt : tLo < t := by
    by_contra hle; push Not at hle
    have hp : t ^ 32 ≤ tLo ^ 32 := pow_le_pow_left₀ ht0 hle 32
    have := mul_le_mul_of_nonneg_left hp (le_of_lt hvol_pos)
    linarith
  have ht_lt : t < tHi := by
    by_contra hle; push Not at hle
    have hp : tHi ^ 32 ≤ t ^ 32 := pow_le_pow_left₀ (by dsimp [tHi]; positivity) hle 32
    have := mul_le_mul_of_nonneg_left hp (le_of_lt hvol_pos)
    linarith
  exact ⟨ht_gt, ht_lt⟩

theorem sub_poisson_64d_all_shell_e1_bounds :
    ∀ t : ℝ, 0 ≤ t → unitBallVolEven 32 * t ^ 32 = 1 →
      ((40712755249687 / 10 ^ 13 : ℝ) < t ∧ t < (40712755249688 / 10 ^ 13 : ℝ)) ∧
      (t / 66 < (616859929 / 10000000000 : ℝ)) ∧
      (∀ k : ℕ, 15 ≤ k →
        p1SphereEven 32 (Real.sqrt ((k : ℝ) / (2 * Real.sqrt 3)) / Real.sqrt t) = 0) ∧
      ((∑ k ∈ Finset.Icc 6 14,
        (qCoeff (ne64Theta 14) k : ℝ) *
          p1SphereEven 32 (Real.sqrt ((k : ℝ) / (2 * Real.sqrt 3)) / Real.sqrt t)) < 976 / 1000) ∧
      (∀ k : ℕ, 12 ≤ k →
        p1SphereEven 32 (Real.sqrt ((k : ℝ) / (2 * Real.sqrt 2)) / Real.sqrt t) = 0) ∧
      ((∑ k ∈ Finset.Icc 5 11,
        (qCoeff (n64Theta 11) k : ℝ) *
          p1SphereEven 32 (Real.sqrt ((k : ℝ) / (2 * Real.sqrt 2)) / Real.sqrt t)) < 975 / 1000) := by
  intro t ht0 hvol1
  have hnp1 := normP1IvOf_sound 32 (by omega)
  have hs := ivScaleR_pos
  have hbr := rB64_bracket_checks
  obtain ⟨ht_gt, ht_lt⟩ := rB64_bracket_exact t ht0 hvol1
  set tLo : ℝ := 40712755249687 / 10 ^ 13
  set tHi : ℝ := 40712755249688 / 10 ^ 13
  have htLo_iv : Iv.Contains tLo rB64LoIv := by
    unfold rB64LoIv
    have h := iv_ofRat_sound 40712755249687 (10 ^ 13) (by positivity)
    simpa only [tLo, Int.cast_pow, Int.cast_ofNat] using h
  have htHi_iv : Iv.Contains tHi rB64HiIv := by
    unfold rB64HiIv
    have h := iv_ofRat_sound 40712755249688 (10 ^ 13) (by positivity)
    simpa only [tHi, Int.cast_pow, Int.cast_ofNat] using h
  have ht_pos : 0 < t := lt_trans (by dsimp [tLo]; positivity) ht_gt
  have htBox_iv : Iv.Contains t rB64BoxIv :=
    ⟨le_trans htLo_iv.1 (le_of_lt ht_gt), le_trans (le_of_lt ht_lt) htHi_iv.2⟩
  have hrt_iv : Iv.Contains (Real.sqrt t) (Iv.sqrtNonneg rB64BoxIv) :=
    iv_sqrt_nonneg_sound hbr.2.2.1 htBox_iv
  have hd3_pos_iv := d3_d2_pos.1
  have hd2_pos_iv := d3_d2_pos.2
  refine ⟨⟨ht_gt, ht_lt⟩,
    lt_trans (div_lt_div_of_pos_right ht_lt (by norm_num)) (by dsimp [tHi]; norm_num),
    ?_, ?_, ?_, ?_⟩
  · -- Ne_64 cutoff k ≥ 15
    intro k hk
    unfold p1SphereEven
    have hge1 : ¬(Real.sqrt ((k : ℝ) / (2 * Real.sqrt 3)) / Real.sqrt t < 1) := by
      rw [not_lt, one_le_div (Real.sqrt_pos.mpr ht_pos)]
      refine Real.sqrt_le_sqrt ?_
      rw [le_div_iff₀ (by positivity)]
      have hkR : (15 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
      have hsq : (t * (2 * Real.sqrt 3)) ^ 2 ≤ (k : ℝ) ^ 2 := by
        have h3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
        have h1 : (t * (2 * Real.sqrt 3)) ^ 2 = 12 * t ^ 2 := by
          rw [mul_pow, mul_pow, h3]; ring
        rw [h1]
        have ht2 : t ^ 2 ≤ tHi ^ 2 := pow_le_pow_left₀ ht0 (le_of_lt ht_lt) 2
        have hnum : 12 * tHi ^ 2 ≤ (15 : ℝ) ^ 2 := by dsimp [tHi]; norm_num
        have hk2 : (15 : ℝ) ^ 2 ≤ (k : ℝ) ^ 2 := pow_le_pow_left₀ (by norm_num) hkR 2
        linarith
      nlinarith only [hsq, mul_nonneg ht0 (by positivity : (0 : ℝ) ≤ 2 * Real.sqrt 3), hkR]
    simp only [hge1, ↓reduceIte]
  · -- Ne_64 E_1_all < 976/1000
    rw [ne64Theta14_eq]
    obtain ⟨sHi, hsum, hne_chk⟩ := checkLtOpt_sound ne64E1Check_eq_true
    unfold ne64E1Eval ivE1ShellSum at hsum
    have hd3_iv : Iv.Contains (2 * Real.sqrt 3) (Iv.mulIntNonneg 2 (Iv.sqrtNonneg (Iv.ofInt 3))) := by
      have h3 : Iv.Contains (Real.sqrt 3) (Iv.sqrtNonneg (Iv.ofInt 3)) :=
        iv_sqrt_nonneg_sound (by change 0 ≤ (3 : ℤ) * IV_SCALE; exact mul_nonneg (by omega) (le_of_lt ivScale_pos))
          (by simpa using iv_ofInt_sound 3)
      simpa using iv_mul_int_nonneg_sound 2 (by omega) h3
    have hks_ok : ∀ k ∈ ([6, 7, 8, 9, 10, 11, 12, 13, 14] : List ℕ),
        1 ≤ k ∧ 0 ≤ qCoeff ne64Theta14Cache k := by decide +kernel
    have hsnd := ivE1ShellSum_sound (by positivity : 0 < 2 * Real.sqrt 3) hd3_pos_iv hd3_iv
      ht_pos hbr.2.2.2 hrt_iv hnp1.1 hnp1.2 ne64Theta14Cache
      [6, 7, 8, 9, 10, 11, 12, 13, 14] 0 sHi hks_ok hsum
    simp only [Int.cast_zero, zero_div, zero_add] at hsnd
    have hIcc : Finset.Icc 6 14 = ({6, 7, 8, 9, 10, 11, 12, 13, 14} : Finset ℕ) := by decide +kernel
    have hsum_eq : (∑ k ∈ Finset.Icc 6 14,
        (qCoeff ne64Theta14Cache k : ℝ) *
          p1SphereEven 32 (Real.sqrt ((k : ℝ) / (2 * Real.sqrt 3)) / Real.sqrt t)) =
        (([6, 7, 8, 9, 10, 11, 12, 13, 14] : List ℕ).map (fun k =>
          (qCoeff ne64Theta14Cache k : ℝ) *
            p1SphereEven 32 (Real.sqrt ((k : ℝ) / (2 * Real.sqrt 3)) / Real.sqrt t))).sum := by
      rw [hIcc]; simp [Finset.sum_insert]
    rw [hsum_eq]
    have hlt : (sHi : ℝ) / ivScaleR < 976 / 1000 := by
      rw [div_lt_div_iff₀ hs (by norm_num)]
      have h : ((1000 * sHi : ℤ) : ℝ) < ((976 * IV_SCALE : ℤ) : ℝ) := by exact_mod_cast hne_chk
      simp only [Int.cast_mul, ivScale_cast, Int.cast_ofNat] at h
      linarith
    linarith
  · -- N_64^(2) cutoff k ≥ 12
    intro k hk
    unfold p1SphereEven
    have hge1 : ¬(Real.sqrt ((k : ℝ) / (2 * Real.sqrt 2)) / Real.sqrt t < 1) := by
      rw [not_lt, one_le_div (Real.sqrt_pos.mpr ht_pos)]
      refine Real.sqrt_le_sqrt ?_
      rw [le_div_iff₀ (by positivity)]
      have hkR : (12 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
      have hsq : (t * (2 * Real.sqrt 2)) ^ 2 ≤ (k : ℝ) ^ 2 := by
        have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
        have h1 : (t * (2 * Real.sqrt 2)) ^ 2 = 8 * t ^ 2 := by
          rw [mul_pow, mul_pow, h2]; ring
        rw [h1]
        have ht2 : t ^ 2 ≤ tHi ^ 2 := pow_le_pow_left₀ ht0 (le_of_lt ht_lt) 2
        have hnum : 8 * tHi ^ 2 ≤ (12 : ℝ) ^ 2 := by dsimp [tHi]; norm_num
        have hk2 : (12 : ℝ) ^ 2 ≤ (k : ℝ) ^ 2 := pow_le_pow_left₀ (by norm_num) hkR 2
        linarith
      nlinarith only [hsq, mul_nonneg ht0 (by positivity : (0 : ℝ) ≤ 2 * Real.sqrt 2), hkR]
    simp only [hge1, ↓reduceIte]
  · -- N_64^(2) E_1_all < 975/1000
    rw [n64Theta11_eq]
    obtain ⟨sHi, hsum, hn64_chk⟩ := checkLtOpt_sound n64E1Check_eq_true
    unfold n64E1Eval ivE1ShellSum at hsum
    have hd2_iv : Iv.Contains (2 * Real.sqrt 2) (Iv.mulIntNonneg 2 (Iv.sqrtNonneg (Iv.ofInt 2))) := by
      have h2 : Iv.Contains (Real.sqrt 2) (Iv.sqrtNonneg (Iv.ofInt 2)) :=
        iv_sqrt_nonneg_sound (by change 0 ≤ (2 : ℤ) * IV_SCALE; exact mul_nonneg (by omega) (le_of_lt ivScale_pos))
          (by simpa using iv_ofInt_sound 2)
      simpa using iv_mul_int_nonneg_sound 2 (by omega) h2
    have hks_ok : ∀ k ∈ ([5, 6, 7, 8, 9, 10, 11] : List ℕ),
        1 ≤ k ∧ 0 ≤ qCoeff n64Theta11Cache k := by decide +kernel
    have hsnd := ivE1ShellSum_sound (by positivity : 0 < 2 * Real.sqrt 2) hd2_pos_iv hd2_iv
      ht_pos hbr.2.2.2 hrt_iv hnp1.1 hnp1.2 n64Theta11Cache
      [5, 6, 7, 8, 9, 10, 11] 0 sHi hks_ok hsum
    simp only [Int.cast_zero, zero_div, zero_add] at hsnd
    have hIcc : Finset.Icc 5 11 = ({5, 6, 7, 8, 9, 10, 11} : Finset ℕ) := by decide +kernel
    have hsum_eq : (∑ k ∈ Finset.Icc 5 11,
        (qCoeff n64Theta11Cache k : ℝ) *
          p1SphereEven 32 (Real.sqrt ((k : ℝ) / (2 * Real.sqrt 2)) / Real.sqrt t)) =
        (([5, 6, 7, 8, 9, 10, 11] : List ℕ).map (fun k =>
          (qCoeff n64Theta11Cache k : ℝ) *
            p1SphereEven 32 (Real.sqrt ((k : ℝ) / (2 * Real.sqrt 2)) / Real.sqrt t))).sum := by
      rw [hIcc]; simp [Finset.sum_insert]
    rw [hsum_eq]
    have hlt : (sHi : ℝ) / ivScaleR < 975 / 1000 := by
      rw [div_lt_div_iff₀ hs (by norm_num)]
      have h : ((1000 * sHi : ℤ) : ℝ) < ((975 * IV_SCALE : ℤ) : ℝ) := by exact_mod_cast hn64_chk
      simp only [Int.cast_mul, ivScale_cast, Int.cast_ofNat] at h
      linarith
    linarith

theorem n64_2modular_zero_mc_beats_gliu64
    (M_n64 : VoronoiCDFModel 32)
    (hN64 : HasMinimalShellDesignBound 32 M_n64 310210560
      (Real.sqrt ((5 / 2 : ℝ) / Real.sqrt 2))
      [(1 / 10 : ℚ), 2 / 10, 3 / 10, 4 / 10, 5 / 10] N64DesignConstraint)
    (hLC : ∀ c ∈ ([0, 1 / 10, -(1 / 10), 2 / 10, -(2 / 10), 3 / 10, -(3 / 10),
                    4 / 10, -(4 / 10), 5 / 10, -(5 / 10)] : List ℝ),
      PrekopaLogConcave 30 c) :
    (61763 / 1000000 : ℝ) ≤ M_n64.G ∧
    (∃ g, IsLiuBoundEven 32 g) ∧
    (∀ g, IsLiuBoundEven 32 g → g < (617619195 / 10000000000 : ℝ)) ∧
    (617619195 / 10000000000 : ℝ) < (61763 / 1000000 : ℝ) := by
  refine ⟨?_, liu64_bound.1, liu64_bound.2, by norm_num⟩
  have hnp1 := normP1IvOf_sound 32 (by omega)
  have hnp2 := normP2IvOf_sound 32 (by omega)
  obtain ⟨gLo, hev, hchk⟩ := checkGOpt_sound n64CheckBound_eq_true
  unfold n64EvalG at hev
  have hh0 : 0 < Real.sqrt ((5 / 2 : ℝ) / Real.sqrt 2) :=
    Real.sqrt_pos.mpr (div_pos (by norm_num) (Real.sqrt_pos.mpr (by norm_num)))
  have hh2_eq : (Real.sqrt ((5 / 2 : ℝ) / Real.sqrt 2)) ^ 2 = (5 / 2 : ℝ) / Real.sqrt 2 :=
    Real.sq_sqrt (div_nonneg (by norm_num) (Real.sqrt_nonneg 2))
  have hsq2_pos : (0 : ℤ) < (Iv.sqrtNonneg (Iv.ofInt 2)).1 := by decide +kernel
  have hsq2_iv : Iv.Contains (Real.sqrt 2) (Iv.sqrtNonneg (Iv.ofInt 2)) :=
    iv_sqrt_nonneg_sound (by change 0 ≤ (2 : ℤ) * IV_SCALE; exact mul_nonneg (by omega) (le_of_lt ivScale_pos))
      (by simpa using iv_ofInt_sound 2)
  have hh2_iv : Iv.Contains ((Real.sqrt ((5 / 2 : ℝ) / Real.sqrt 2)) ^ 2) n64H2Iv := by
    rw [hh2_eq]
    exact iv_div_pos_sound hsq2_pos (by simpa using iv_ofRat_sound 5 2 (by omega)) hsq2_iv
  have hh2_lo : 0 ≤ n64H2Iv.1 := by decide +kernel
  have hh_iv : Iv.Contains (Real.sqrt ((5 / 2 : ℝ) / Real.sqrt 2)) n64HIv :=
    iv_sqrt_nonneg_sound hh2_lo (by rw [← hh2_eq]; exact hh2_iv)
  have hG := iv_voronoiCDFGridLB_sound 32 (by omega) M_n64 (le_of_lt iv_pi_lo_pos) iv_pi_sound hh2_iv
    (fun t tIv pInHi ht_gt ht_iv hstep =>
      iv_stepPInN64Dual_sound 50 (by omega) hh0 hN64 hLC hh_iv hnp1.1 hnp1.2 hnp2.1 hnp2.2
        ht_gt ht_iv hstep)
    hev
  have hres := rat_le_of_iv_gLo (p := 61763) (q := 1000000) (by omega) hG hchk
  simpa only [Int.cast_ofNat] using hres

theorem ne64_3modular_zero_mc_beats_gb64
    (M_ne64 : VoronoiCDFModel 32)
    (hNe64 : HasMinimalShellDesignBound 32 M_ne64 138458880
      (Real.sqrt (Real.sqrt 3))
      [(1 / 12 : ℚ), 2 / 12, 3 / 12, 4 / 12, 5 / 12, 6 / 12] Ne64DesignConstraint)
    (hLC : ∀ c ∈ ([0, 1 / 12, -(1 / 12), 2 / 12, -(2 / 12), 3 / 12, -(3 / 12),
                    4 / 12, -(4 / 12), 5 / 12, -(5 / 12), 6 / 12, -(6 / 12)] : List ℝ),
      PrekopaLogConcave 30 c) :
    (61689 / 1000000 : ℝ) ≤ M_ne64.G ∧
    (∀ t : ℝ, 0 ≤ t → unitBallVolEven 32 * t ^ 32 = 1 →
      t / 66 < (616859929 / 10000000000 : ℝ)) ∧
    (616859929 / 10000000000 : ℝ) < (61689 / 1000000 : ℝ) := by
  refine ⟨?_, fun t ht0 hvol1 => ?_, by norm_num⟩
  · have hnp1 := normP1IvOf_sound 32 (by omega)
    have hnp2 := normP2IvOf_sound 32 (by omega)
    obtain ⟨gLo, hev, hchk⟩ := checkGOpt_sound ne64CheckBound_eq_true
    unfold ne64EvalG at hev
    have hh0 : 0 < Real.sqrt (Real.sqrt 3) :=
      Real.sqrt_pos.mpr (Real.sqrt_pos.mpr (by norm_num))
    have hh2_eq : (Real.sqrt (Real.sqrt 3)) ^ 2 = Real.sqrt 3 :=
      Real.sq_sqrt (Real.sqrt_nonneg 3)
    have hh2_iv : Iv.Contains ((Real.sqrt (Real.sqrt 3)) ^ 2) ne64H2Iv := by
      rw [hh2_eq]
      exact iv_sqrt_nonneg_sound (by change 0 ≤ (3 : ℤ) * IV_SCALE; exact mul_nonneg (by omega) (le_of_lt ivScale_pos))
        (by simpa using iv_ofInt_sound 3)
    have hh_iv : Iv.Contains (Real.sqrt (Real.sqrt 3)) ne64HIv :=
      iv_sqrt_nonneg_sound (iv_sqrt_nonneg_lo_nonneg _) (by rw [← hh2_eq]; exact hh2_iv)
    have hG := iv_voronoiCDFGridLB_sound 32 (by omega) M_ne64 (le_of_lt iv_pi_lo_pos) iv_pi_sound hh2_iv
      (fun t tIv pInHi ht_gt ht_iv hstep =>
        iv_stepPInNe64Dual_sound 50 (by omega) hh0 hNe64 hLC hh_iv hnp1.1 hnp1.2 hnp2.1 hnp2.2
          ht_gt ht_iv hstep)
      hev
    have hres := rat_le_of_iv_gLo (p := 61689) (q := 1000000) (by omega) hG hchk
    simpa only [Int.cast_ofNat] using hres
  · have hlt := (rB64_bracket_exact t ht0 hvol1).2
    linarith [show (40712755249688 / 10 ^ 13 : ℝ) / 66 < (616859929 / 10000000000 : ℝ) by norm_num]

/-! ### Group 3: Theorem 4 — 64D Algebraic Landscape Certificates -/

private lemma det_bwJ2Diag (k : ℕ) :
    Matrix.det (bwJ2Diag k) = (2 : ℤ) ^ (2 ^ k) := by
  induction k with
  | zero =>
    unfold bwJ2Diag bwJ2Block
    rw [Matrix.det_fin_two]
    decide +kernel
  | succ k ih =>
    unfold bwJ2Diag
    rw [Matrix.det_reindex_self, Matrix.det_fromBlocks_zero₂₁, ih, ← pow_add]
    congr 1; ring

private lemma det_bwGen (k : ℕ) :
    Matrix.det (bwGen k) = (2 : ℤ) ^ (k * 2 ^ (k - 1)) := by
  induction k with
  | zero =>
    unfold bwGen
    simp
  | succ k ih =>
    unfold bwGen
    rw [Matrix.det_reindex_self, Matrix.det_fromBlocks_zero₂₁, Matrix.det_mul,
        det_bwJ2Diag k, ih, ← pow_add, ← pow_add]
    congr 1
    cases k with
    | zero => simp
    | succ m =>
      simp only [Nat.add_sub_cancel]
      have h2 : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [pow_succ, mul_comm]
      rw [h2]; ring

theorem bw_tower_det_and_bw64_cols_in_lambda6 :
    (∀ k : ℕ, Matrix.det (bwGen k) = (2 : ℤ) ^ (k * 2 ^ (k - 1))) ∧
    Matrix.det (bwGen 5) = (2 : ℤ) ^ 80 ∧
    (∀ j : Fin 64, inLambda6 (fun i => bwGen 5 i j) = true) := by
  refine ⟨det_bwGen, ?_, ?_⟩
  · simpa using det_bwGen 5
  · intro j
    have hcol : (fun i : Fin 64 => bwGen 5 i j) = (fun i : Fin 64 => bwGenFast 5 i.val j.val) :=
      funext fun i => bwGen_eq_fast 5 i j
    rw [hcol]
    have hall : ∀ jj : Fin 64, inLambda6 (fun i : Fin 64 => bwGenFast 5 i.val jj.val) = true := by
      decide +kernel
    exact hall j

private def pz4P1W : ℕ := 0xf1e923cdc83d1616
private def pz4P2W : ℕ := 0xb9bc79d39bbcab1f
private def pz4VBW (i : Fin 64) : ℤ :=
  (if i.val == 62 then (2 : ℤ) else if i.val == 63 then (-2 : ℤ) else 0) +
  2 * (if ((pz4P2W >>> i.val) &&& 1) == 1 then (1 : ℤ) else 0) -
  2 * (if ((pz4P1W >>> i.val) &&& 1) == 1 then (1 : ℤ) else 0)

theorem pz4_hensel_and_minkowski_collapse_32_to_8 :
    polyPowModZ4 [0, 1] 31 pz4HenselPoly = [1, 0, 0, 0, 0] ∧
    ∃ (v_bw : Fin 64 → ℤ) (p1_w p2_w : ℕ),
      inLambda6 v_bw = true ∧
      inPZ4 p1_w = true ∧
      inPZ4 p2_w = true ∧
      (fun i : Fin 64 => v_bw i + 2 * (if ((p1_w >>> i.val) &&& 1) == 1 then 1 else 0)) ≠
        (fun i : Fin 64 => 2 * (if ((p2_w >>> i.val) &&& 1) == 1 then 1 else 0)) ∧
      (∑ i : Fin 64,
        ((v_bw i + 2 * (if ((p1_w >>> i.val) &&& 1) == 1 then 1 else 0)) -
          2 * (if ((p2_w >>> i.val) &&& 1) == 1 then 1 else 0)) ^ 2) = 8 := by
  refine ⟨by decide +kernel, pz4VBW, pz4P1W, pz4P2W,
    by decide +kernel, by decide +kernel, by decide +kernel, ?_, by decide +kernel⟩
  intro h
  have h62 := congr_fun h ⟨62, by omega⟩
  have hne : pz4VBW ⟨62, by omega⟩ +
      2 * (if ((pz4P1W >>> 62) &&& 1) == 1 then (1 : ℤ) else 0) ≠
      2 * (if ((pz4P2W >>> 62) &&& 1) == 1 then (1 : ℤ) else 0) := by
    decide +kernel
  exact hne h62

private def ebch51DualGensCache : List ℕ :=
  [18446744073709551615, 18446744069414584320, 18446462603027742720,
   18374966859414961920, 17361641481138401520, 14757395258967641292,
   6148914692668172970,  3459821092891266240,  6004359585257135968,
   17341842382225304012, 9389679854624826408,  2471331023425957496,
   14940396638350998682]

private def ebch16GensCache : List ℕ :=
  [18446744073709551615, 18446744069414584320, 18446462603027742720,
   18374966859414961920, 17361641481138401520, 14757395258967641292,
   6148914692668172970,  4338075844096242492,  17085833326260340920,
   11458947709384522080, 3721437131264988672,  17141408865047197768,
   11155138828112429910, 6050240437732898476,  16265801055494607284,
   11244074933071670522]

private lemma ebch51DualGens_eq : ebch51DualGens = ebch51DualGensCache := by
  decide +kernel

private lemma ebch16Gens_eq : ebch16Gens = ebch16GensCache := by
  decide +kernel

private def pop8Fast (b : ℕ) : ℕ :=
  let x1 := (b &&& 0x55) + ((b >>> 1) &&& 0x55)
  let x2 := (x1 &&& 0x33) + ((x1 >>> 2) &&& 0x33)
  (x2 &&& 0x0f) + ((x2 >>> 4) &&& 0x0f)

private def pop8Ref (b : ℕ) : ℕ :=
  (b &&& 1) + ((b >>> 1) &&& 1) + ((b >>> 2) &&& 1) + ((b >>> 3) &&& 1) +
  ((b >>> 4) &&& 1) + ((b >>> 5) &&& 1) + ((b >>> 6) &&& 1) + ((b >>> 7) &&& 1)

private lemma pop8Fast_eq_ref : ∀ b : Fin 256, pop8Fast b.val = pop8Ref b.val ∧ pop8Fast b.val ≤ 8 := by
  decide +kernel

private def pop64ByteSum (x : ℕ) : ℕ :=
  pop8Fast (x &&& 255) + pop8Fast ((x >>> 8) &&& 255) +
  pop8Fast ((x >>> 16) &&& 255) + pop8Fast ((x >>> 24) &&& 255) +
  pop8Fast ((x >>> 32) &&& 255) + pop8Fast ((x >>> 40) &&& 255) +
  pop8Fast ((x >>> 48) &&& 255) + pop8Fast ((x >>> 56) &&& 255)

private lemma and_two_pow_sub_one (n k : ℕ) : n &&& (2 ^ k - 1) = n % 2 ^ k :=
  Nat.and_two_pow_sub_one_eq_mod n k

private lemma and_one_eq_ite_testBit (x : ℕ) :
    (x &&& 1) = if Nat.testBit x 0 then 1 else 0 := by
  rw [Nat.and_one_is_mod, Nat.testBit_zero]
  by_cases h : x % 2 = 1
  · simp [h]
  · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte]; omega

private lemma pop8Ref_and255 (n : ℕ) :
    pop8Ref (n &&& 255) =
      (n &&& 1) + ((n >>> 1) &&& 1) + ((n >>> 2) &&& 1) + ((n >>> 3) &&& 1) +
      ((n >>> 4) &&& 1) + ((n >>> 5) &&& 1) + ((n >>> 6) &&& 1) + ((n >>> 7) &&& 1) := by
  have hb : ∀ k < 8, ((n &&& 255) >>> k) &&& 1 = (n >>> k) &&& 1 := by
    intro k hk
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftRight]
    cases i with
    | zero =>
      have h255 : Nat.testBit 255 k = true := by interval_cases k <;> decide
      simp [h255]
    | succ j =>
      have h1 : Nat.testBit 1 (j + 1) = false := by rw [Nat.testBit_succ]; simp
      simp [h1]
  unfold pop8Ref
  rw [hb 1 (by omega), hb 2 (by omega), hb 3 (by omega), hb 4 (by omega),
      hb 5 (by omega), hb 6 (by omega), hb 7 (by omega)]
  have h0 : (n &&& 255) &&& 1 = n &&& 1 := by simpa using hb 0 (by omega)
  rw [h0]

private lemma popcount64_eq_byteSum (x : ℕ) : popcount64 x = pop64ByteSum x := by
  have hlt : ∀ n, n &&& 255 < 256 := fun n => by
    have := and_two_pow_sub_one n 8; norm_num at this; omega
  unfold pop64ByteSum
  rw [(pop8Fast_eq_ref ⟨_, hlt _⟩).1, (pop8Fast_eq_ref ⟨_, hlt _⟩).1,
      (pop8Fast_eq_ref ⟨_, hlt _⟩).1, (pop8Fast_eq_ref ⟨_, hlt _⟩).1,
      (pop8Fast_eq_ref ⟨_, hlt _⟩).1, (pop8Fast_eq_ref ⟨_, hlt _⟩).1,
      (pop8Fast_eq_ref ⟨_, hlt _⟩).1, (pop8Fast_eq_ref ⟨_, hlt _⟩).1]
  simp only [pop8Ref_and255, ← Nat.shiftRight_add]
  unfold popcount64
  have h64 : List.range 64 = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
    32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,
    48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63] := by decide
  rw [h64]
  simp only [List.foldl_cons, List.foldl_nil, Nat.shiftRight_zero]
  norm_num; omega

private lemma testBit_add_pow (w a b i : ℕ) (ha : a < 2 ^ w) :
    Nat.testBit (a + 2 ^ w * b) i = if i < w then Nat.testBit a i else Nat.testBit b (i - w) := by
  rw [Nat.testBit_eq_decide_div_mod_eq]
  split_ifs with hi
  · rw [Nat.testBit_eq_decide_div_mod_eq]
    have hpow : 2 ^ w = 2 ^ i * 2 ^ (w - i) := by rw [← pow_add]; congr 1; omega
    have hdiv : (a + 2 ^ w * b) / 2 ^ i = a / 2 ^ i + 2 ^ (w - i) * b := by
      rw [hpow, mul_assoc, Nat.add_mul_div_left _ _ (Nat.two_pow_pos i)]
    have h2 : 2 ∣ 2 ^ (w - i) := dvd_pow_self 2 (by omega)
    rcases h2 with ⟨q, hq⟩
    rw [hdiv, hq, mul_assoc, Nat.add_mul_mod_self_left]
  · rw [Nat.testBit_eq_decide_div_mod_eq]
    have hpow : 2 ^ i = 2 ^ w * 2 ^ (i - w) := by rw [← pow_add]; congr 1; omega
    rw [hpow, ← Nat.div_div_eq_div_mul, Nat.add_mul_div_left _ _ (Nat.two_pow_pos w),
        Nat.div_eq_of_lt ha, Nat.zero_add]

private lemma land_add_pow (w a b c d : ℕ) (ha : a < 2 ^ w) (hc : c < 2 ^ w) :
    (a + 2 ^ w * b) &&& (c + 2 ^ w * d) = (a &&& c) + 2 ^ w * (b &&& d) := by
  have hac : a &&& c < 2 ^ w := lt_of_le_of_lt Nat.and_le_left ha
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and, testBit_add_pow w a b i ha, testBit_add_pow w c d i hc, testBit_add_pow w _ _ i hac]
  split_ifs <;> simp [Nat.testBit_and]

private lemma sr_land_add_pow (w s a b c d : ℕ) (hs : s ≤ w) (ha : a < 2 ^ w) (hc : c < 2 ^ (w - s)) :
    ((a + 2 ^ w * b) >>> s) &&& (c + 2 ^ w * d) = ((a >>> s) &&& c) + 2 ^ w * ((b >>> s) &&& d) := by
  have hcw : c < 2 ^ w := lt_of_lt_of_le hc (Nat.pow_le_pow_right (by omega) (by omega))
  have hac : (a >>> s) &&& c < 2 ^ w := lt_of_le_of_lt Nat.and_le_right hcw
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and, Nat.testBit_shiftRight, testBit_add_pow w a b (s + i) ha,
      testBit_add_pow w c d i hcw, testBit_add_pow w _ _ i hac]
  by_cases hi : i < w
  · simp only [hi, ↓reduceIte, Nat.testBit_and, Nat.testBit_shiftRight]
    by_cases hsi : s + i < w
    · simp [hsi]
    · have hc0 : Nat.testBit c i = false :=
        Nat.testBit_lt_two_pow (lt_of_lt_of_le hc (Nat.pow_le_pow_right (by omega) (by omega)))
      simp [hsi, hc0]
  · have hsi : ¬(s + i < w) := by omega
    have hsub : s + i - w = s + (i - w) := by omega
    simp [hi, hsi, hsub, Nat.testBit_and, Nat.testBit_shiftRight]

private def popcount64Fast (x : ℕ) : ℕ :=
  let m1 := 0x5555555555555555
  let m2 := 0x3333333333333333
  let m4 := 0x0f0f0f0f0f0f0f0f
  let x1 := (x &&& m1) + ((x >>> 1) &&& m1)
  let x2 := (x1 &&& m2) + ((x1 >>> 2) &&& m2)
  let x3 := (x2 &&& m4) + ((x2 >>> 4) &&& m4)
  let x4 := (x3 &&& 0x00ff00ff00ff00ff) + ((x3 >>> 8) &&& 0x00ff00ff00ff00ff)
  let x5 := (x4 &&& 0x0000ffff0000ffff) + ((x4 >>> 16) &&& 0x0000ffff0000ffff)
  (x5 &&& 0xffffffff) + ((x5 >>> 32) &&& 0xffffffff)

private lemma swar_x3_step (x m1r m2r m4r : ℕ) :
    let a := x % 256
    let b := x / 256
    let m1 := 0x55 + 256 * m1r
    let m2 := 0x33 + 256 * m2r
    let m4 := 0x0f + 256 * m4r
    let x1 := (x &&& m1) + ((x >>> 1) &&& m1)
    let x2 := (x1 &&& m2) + ((x1 >>> 2) &&& m2)
    let x3 := (x2 &&& m4) + ((x2 >>> 4) &&& m4)
    let b1 := (b &&& m1r) + ((b >>> 1) &&& m1r)
    let b2 := (b1 &&& m2r) + ((b1 >>> 2) &&& m2r)
    let b3 := (b2 &&& m4r) + ((b2 >>> 4) &&& m4r)
    x3 = pop8Fast a + 256 * b3 := by
  intro a b m1 m2 m4 x1 x2 x3 b1 b2 b3
  have hx : x = a + 256 * b := (Nat.mod_add_div x 256).symm
  have ha : a < 2 ^ 8 := by dsimp [a]; omega
  set a1 := (a &&& 0x55) + ((a >>> 1) &&& 0x55)
  have h1a : a1 < 2 ^ 8 := by
    have h1 : a &&& 0x55 ≤ 0x55 := Nat.and_le_right
    have h2 : (a >>> 1) &&& 0x55 ≤ 0x55 := Nat.and_le_right
    dsimp [a1]; omega
  set a2 := (a1 &&& 0x33) + ((a1 >>> 2) &&& 0x33)
  have h2a : a2 < 2 ^ 8 := by
    have h1 : a1 &&& 0x33 ≤ 0x33 := Nat.and_le_right
    have h2 : (a1 >>> 2) &&& 0x33 ≤ 0x33 := Nat.and_le_right
    dsimp [a2]; omega
  have hx1 : x1 = a1 + 256 * b1 := by
    dsimp only [x1, a1, b1, m1]; rw [hx]
    have e1 := land_add_pow 8 a b 0x55 m1r ha (by norm_num)
    have e2 := sr_land_add_pow 8 1 a b 0x55 m1r (by omega) ha (by norm_num)
    norm_num at e1 e2; rw [e1, e2]; ring
  have hx2 : x2 = a2 + 256 * b2 := by
    dsimp only [x2, a2, b2, m2]; rw [hx1]
    have e1 := land_add_pow 8 a1 b1 0x33 m2r h1a (by norm_num)
    have e2 := sr_land_add_pow 8 2 a1 b1 0x33 m2r (by omega) h1a (by norm_num)
    norm_num at e1 e2; rw [e1, e2]; ring
  dsimp only [x3, b3, m4, pop8Fast]; rw [hx2]
  have e1 := land_add_pow 8 a2 b2 0x0f m4r h2a (by norm_num)
  have e2 := sr_land_add_pow 8 4 a2 b2 0x0f m4r (by omega) h2a (by norm_num)
  norm_num at e1 e2; rw [e1, e2]; dsimp only [a2, a1]; ring

private lemma swar_fold_bytes (a b c d e f g h : ℕ)
    (ha : a ≤ 8) (hb : b ≤ 8) (hc : c ≤ 8) (hd : d ≤ 8)
    (he : e ≤ 8) (hf : f ≤ 8) (hg : g ≤ 8) (hh : h ≤ 8) :
    let z := a + 2 ^ 8 * (b + 2 ^ 8 * (c + 2 ^ 8 * (d + 2 ^ 8 * (e + 2 ^ 8 * (f + 2 ^ 8 * (g + 2 ^ 8 * h))))))
    let z4 := (z &&& 0x00ff00ff00ff00ff) + ((z >>> 8) &&& 0x00ff00ff00ff00ff)
    let z5 := (z4 &&& 0x0000ffff0000ffff) + ((z4 >>> 16) &&& 0x0000ffff0000ffff)
    (z5 &&& 0xffffffff) + ((z5 >>> 32) &&& 0xffffffff) = a + b + c + d + e + f + g + h := by
  dsimp only
  have step : ∀ (u v m : ℕ), u ≤ 8 → (u + 2 ^ 8 * v) &&& (0xff + 2 ^ 8 * m) = u + 2 ^ 8 * (v &&& m) := fun u v m hu => by
    have e := land_add_pow 8 u v 0xff m (by omega) (by norm_num)
    have uff : u &&& 0xff = u := by have := and_two_pow_sub_one u 8; norm_num at this; omega
    rw [e, uff]
  have step0 : ∀ (u v m : ℕ), u ≤ 8 → (u + 2 ^ 8 * v) &&& (0 + 2 ^ 8 * m) = 2 ^ 8 * (v &&& m) := fun u v m hu => by
    have e := land_add_pow 8 u v 0 m (by omega) (by norm_num)
    simpa using e
  have hm8 : (0x00ff00ff00ff00ff : ℕ) = 0xff + 2 ^ 8 * (0 + 2 ^ 8 * (0xff + 2 ^ 8 * (0 + 2 ^ 8 * (0xff + 2 ^ 8 * (0 + 2 ^ 8 * (0xff + 2 ^ 8 * 0)))))) := by norm_num
  have l1 : (a + 2 ^ 8 * (b + 2 ^ 8 * (c + 2 ^ 8 * (d + 2 ^ 8 * (e + 2 ^ 8 * (f + 2 ^ 8 * (g + 2 ^ 8 * h))))))) &&& 0x00ff00ff00ff00ff =
      a + 2 ^ 16 * (c + 2 ^ 16 * (e + 2 ^ 16 * g)) := by
    rw [hm8, step _ _ _ ha, step0 _ _ _ hb, step _ _ _ hc, step0 _ _ _ hd, step _ _ _ he, step0 _ _ _ hf, step _ _ _ hg]
    simp only [Nat.and_zero]; ring
  have l2 : ((a + 2 ^ 8 * (b + 2 ^ 8 * (c + 2 ^ 8 * (d + 2 ^ 8 * (e + 2 ^ 8 * (f + 2 ^ 8 * (g + 2 ^ 8 * h))))))) >>> 8) &&& 0x00ff00ff00ff00ff =
      b + 2 ^ 16 * (d + 2 ^ 16 * (f + 2 ^ 16 * h)) := by
    have sr : (a + 2 ^ 8 * (b + 2 ^ 8 * (c + 2 ^ 8 * (d + 2 ^ 8 * (e + 2 ^ 8 * (f + 2 ^ 8 * (g + 2 ^ 8 * h))))))) >>> 8 =
        b + 2 ^ 8 * (c + 2 ^ 8 * (d + 2 ^ 8 * (e + 2 ^ 8 * (f + 2 ^ 8 * (g + 2 ^ 8 * (h + 2 ^ 8 * 0)))))) := by
      rw [Nat.shiftRight_eq_div_pow]; omega
    rw [sr, hm8, step _ _ _ hb, step0 _ _ _ hc, step _ _ _ hd, step0 _ _ _ he, step _ _ _ hf, step0 _ _ _ hg, step _ _ _ hh]
    simp only [Nat.and_zero]; ring
  rw [l1, l2]
  have z4_eq : a + 2 ^ 16 * (c + 2 ^ 16 * (e + 2 ^ 16 * g)) + (b + 2 ^ 16 * (d + 2 ^ 16 * (f + 2 ^ 16 * h))) =
      (a + b) + 2 ^ 16 * ((c + d) + 2 ^ 16 * ((e + f) + 2 ^ 16 * (g + h))) := by ring
  rw [z4_eq]
  have s16 : ∀ (u v m : ℕ), u < 2 ^ 16 → (u + 2 ^ 16 * v) &&& (0xffff + 2 ^ 16 * m) = u + 2 ^ 16 * (v &&& m) := fun u v m hu => by
    have e := land_add_pow 16 u v 0xffff m hu (by norm_num)
    have uff : u &&& 0xffff = u := by have := and_two_pow_sub_one u 16; norm_num at this; omega
    rw [e, uff]
  have s16_0 : ∀ (u v m : ℕ), u < 2 ^ 16 → (u + 2 ^ 16 * v) &&& (0 + 2 ^ 16 * m) = 2 ^ 16 * (v &&& m) := fun u v m hu => by
    have e := land_add_pow 16 u v 0 m hu (by norm_num)
    simpa using e
  have hm16 : (0x0000ffff0000ffff : ℕ) = 0xffff + 2 ^ 16 * (0 + 2 ^ 16 * (0xffff + 2 ^ 16 * 0)) := by norm_num
  have m16_1 : ((a + b) + 2 ^ 16 * ((c + d) + 2 ^ 16 * ((e + f) + 2 ^ 16 * (g + h)))) &&& 0x0000ffff0000ffff =
      (a + b) + 2 ^ 32 * (e + f) := by
    rw [hm16, s16 _ _ _ (by omega), s16_0 _ _ _ (by omega), s16 _ _ _ (by omega)]
    simp only [Nat.and_zero]; ring
  have m16_2 : (((a + b) + 2 ^ 16 * ((c + d) + 2 ^ 16 * ((e + f) + 2 ^ 16 * (g + h)))) >>> 16) &&& 0x0000ffff0000ffff =
      (c + d) + 2 ^ 32 * (g + h) := by
    have sr : ((a + b) + 2 ^ 16 * ((c + d) + 2 ^ 16 * ((e + f) + 2 ^ 16 * (g + h)))) >>> 16 =
        (c + d) + 2 ^ 16 * ((e + f) + 2 ^ 16 * ((g + h) + 2 ^ 16 * 0)) := by
      rw [Nat.shiftRight_eq_div_pow]; omega
    rw [sr, hm16, s16 _ _ _ (by omega), s16_0 _ _ _ (by omega), s16 _ _ _ (by omega)]
    simp only [Nat.and_zero]; ring
  rw [m16_1, m16_2]
  have z5_eq : (a + b) + 2 ^ 32 * (e + f) + ((c + d) + 2 ^ 32 * (g + h)) =
      (a + b + c + d) + 2 ^ 32 * (e + f + g + h) := by ring
  rw [z5_eq]
  have lo32 : ((a + b + c + d) + 2 ^ 32 * (e + f + g + h)) &&& 0xffffffff = a + b + c + d := by
    have h1 := and_two_pow_sub_one ((a + b + c + d) + 2 ^ 32 * (e + f + g + h)) 32
    rw [show (2 : ℕ) ^ 32 - 1 = 0xffffffff by norm_num] at h1
    rw [h1, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
  have hi32 : (((a + b + c + d) + 2 ^ 32 * (e + f + g + h)) >>> 32) &&& 0xffffffff = e + f + g + h := by
    have sr : ((a + b + c + d) + 2 ^ 32 * (e + f + g + h)) >>> 32 = e + f + g + h := by
      rw [Nat.shiftRight_eq_div_pow]; omega
    rw [sr]
    have h1 := and_two_pow_sub_one (e + f + g + h) 32
    norm_num at h1; rw [h1]; omega
  rw [lo32, hi32]; ring

private lemma popcount64_eq_fast (x : ℕ) : popcount64 x = popcount64Fast x := by
  rw [popcount64_eq_byteSum]
  have hmod : ∀ n, n &&& 255 = n % 256 := fun n => by
    have := and_two_pow_sub_one n 8; norm_num at this; exact this
  unfold popcount64Fast
  dsimp only
  have s0 := swar_x3_step x 0x55555555555555 0x33333333333333 0x0f0f0f0f0f0f0f
  have s1 := swar_x3_step (x / 256) 0x555555555555 0x333333333333 0x0f0f0f0f0f0f
  have s2 := swar_x3_step (x / 256 / 256) 0x5555555555 0x3333333333 0x0f0f0f0f0f
  have s3 := swar_x3_step (x / 256 / 256 / 256) 0x55555555 0x33333333 0x0f0f0f0f
  have s4 := swar_x3_step (x / 256 / 256 / 256 / 256) 0x555555 0x333333 0x0f0f0f
  have s5 := swar_x3_step (x / 256 / 256 / 256 / 256 / 256) 0x5555 0x3333 0x0f0f
  have s6 := swar_x3_step (x / 256 / 256 / 256 / 256 / 256 / 256) 0x55 0x33 0x0f
  have s7 := swar_x3_step (x / 256 / 256 / 256 / 256 / 256 / 256 / 256) 0 0 0
  dsimp only at s0 s1 s2 s3 s4 s5 s6 s7
  norm_num at s0 s1 s2 s3 s4 s5 s6 s7
  set p0 := pop8Fast (x % 256)
  set p1 := pop8Fast (x / 256 % 256)
  set p2 := pop8Fast (x / 256 / 256 % 256)
  set p3 := pop8Fast (x / 256 / 256 / 256 % 256)
  set p4 := pop8Fast (x / 256 / 256 / 256 / 256 % 256)
  set p5 := pop8Fast (x / 256 / 256 / 256 / 256 / 256 % 256)
  set p6 := pop8Fast (x / 256 / 256 / 256 / 256 / 256 / 256 % 256)
  set p7 := pop8Fast (x / 256 / 256 / 256 / 256 / 256 / 256 / 256 % 256)
  have hp0 : p0 ≤ 8 := (pop8Fast_eq_ref ⟨_, by omega⟩).2
  have hp1 : p1 ≤ 8 := (pop8Fast_eq_ref ⟨_, by omega⟩).2
  have hp2 : p2 ≤ 8 := (pop8Fast_eq_ref ⟨_, by omega⟩).2
  have hp3 : p3 ≤ 8 := (pop8Fast_eq_ref ⟨_, by omega⟩).2
  have hp4 : p4 ≤ 8 := (pop8Fast_eq_ref ⟨_, by omega⟩).2
  have hp5 : p5 ≤ 8 := (pop8Fast_eq_ref ⟨_, by omega⟩).2
  have hp6 : p6 ≤ 8 := (pop8Fast_eq_ref ⟨_, by omega⟩).2
  have hp7 : p7 ≤ 8 := (pop8Fast_eq_ref ⟨_, by omega⟩).2
  have hx3 : ((let x1 := (x &&& 0x5555555555555555) + ((x >>> 1) &&& 0x5555555555555555);
      let x2 := (x1 &&& 0x3333333333333333) + ((x1 >>> 2) &&& 0x3333333333333333);
      (x2 &&& 0x0f0f0f0f0f0f0f0f) + ((x2 >>> 4) &&& 0x0f0f0f0f0f0f0f0f))) =
      p0 + 2 ^ 8 * (p1 + 2 ^ 8 * (p2 + 2 ^ 8 * (p3 + 2 ^ 8 * (p4 + 2 ^ 8 * (p5 + 2 ^ 8 * (p6 + 2 ^ 8 * p7)))))) := by
    dsimp only; rw [s0, s1, s2, s3, s4, s5, s6, s7]; ring
  rw [hx3, swar_fold_bytes p0 p1 p2 p3 p4 p5 p6 p7 hp0 hp1 hp2 hp3 hp4 hp5 hp6 hp7]
  unfold pop64ByteSum
  dsimp only [p0, p1, p2, p3, p4, p5, p6, p7]
  simp only [hmod, Nat.shiftRight_eq_div_pow, Nat.div_div_eq_div_mul]

private abbrev Hist8 := ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ

private def ebchStepFast (acc : Hist8) (word : ℕ) : Hist8 :=
  let (c0, c24, c28, c32, c36, c40, c64, cOth) := acc
  match popcount64Fast word with
  | 0  => (c0 + 1, c24, c28, c32, c36, c40, c64, cOth)
  | 24 => (c0, c24 + 1, c28, c32, c36, c40, c64, cOth)
  | 28 => (c0, c24, c28 + 1, c32, c36, c40, c64, cOth)
  | 32 => (c0, c24, c28, c32 + 1, c36, c40, c64, cOth)
  | 36 => (c0, c24, c28, c32, c36 + 1, c40, c64, cOth)
  | 40 => (c0, c24, c28, c32, c36, c40 + 1, c64, cOth)
  | 64 => (c0, c24, c28, c32, c36, c40, c64 + 1, cOth)
  | _  => (c0, c24, c28, c32, c36, c40, c64, cOth + 1)

private def ebchWord (gens : List ℕ) (k base m : ℕ) : ℕ :=
  (List.range k).foldl (fun w j =>
    if ((m >>> j) &&& 1) == 1 then w ^^^ gens.getD j 0 else w) base

private lemma ebchWord_xor (gens : List ℕ) (k : ℕ) :
    ∀ (base g m : ℕ), ebchWord gens k (base ^^^ g) m = ebchWord gens k base m ^^^ g := by
  induction k with
  | zero => intro base g m; simp [ebchWord]
  | succ k ih =>
    intro base g m
    unfold ebchWord
    rw [List.range_succ, List.foldl_append, List.foldl_append]
    simp only [List.foldl_cons, List.foldl_nil]
    change (if ((m >>> k) &&& 1) == 1 then ebchWord gens k (base ^^^ g) m ^^^ gens.getD k 0
      else ebchWord gens k (base ^^^ g) m) =
      (if ((m >>> k) &&& 1) == 1 then ebchWord gens k base m ^^^ gens.getD k 0
      else ebchWord gens k base m) ^^^ g
    rw [ih base g m]
    split_ifs
    · rw [Nat.xor_assoc, Nat.xor_comm g (gens.getD k 0), ← Nat.xor_assoc]
    · rfl

private lemma ebchWord_add_pow (gens : List ℕ) (k : ℕ) :
    ∀ (base m : ℕ), m < 2 ^ k →
      ebchWord gens k base (m + 2 ^ k) = ebchWord gens k base m := by
  induction k with
  | zero => intro base m _; simp [ebchWord]
  | succ k ih =>
    intro base m hm
    unfold ebchWord
    rw [List.range_succ, List.foldl_append, List.foldl_append]
    simp only [List.foldl_cons, List.foldl_nil]
    have hbit : ∀ j < k + 1, (((m + 2 ^ (k + 1)) >>> j) &&& 1) = ((m >>> j) &&& 1) := by
      intro j hj
      rw [Nat.and_one_is_mod, Nat.and_one_is_mod,
          Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
      have hdvd : 2 ^ j ∣ 2 ^ (k + 1) := Nat.pow_dvd_pow 2 (by omega)
      have hq : 2 ∣ (2 ^ (k + 1) / 2 ^ j) := by
        rw [Nat.pow_div (by omega : j ≤ k + 1) (by omega)]
        exact dvd_pow_self 2 (by omega)
      rw [Nat.add_div_of_dvd_left hdvd]
      rcases hq with ⟨q, hq⟩
      rw [hq]; omega
    have hpref : ∀ (n : ℕ), n ≤ k + 1 →
        (List.range n).foldl (fun w j =>
          if (((m + 2 ^ (k + 1)) >>> j) &&& 1) == 1 then w ^^^ gens.getD j 0 else w) base =
        (List.range n).foldl (fun w j =>
          if ((m >>> j) &&& 1) == 1 then w ^^^ gens.getD j 0 else w) base := by
      intro n hn
      induction n with
      | zero => rfl
      | succ n ihn =>
        rw [List.range_succ, List.foldl_append, List.foldl_append]
        simp only [List.foldl_cons, List.foldl_nil]
        rw [ihn (by omega), hbit n (by omega)]
    rw [hpref k (by omega), hbit k (by omega)]

private def addHist8 (a b : Hist8) : Hist8 :=
  (a.1 + b.1, a.2.1 + b.2.1, a.2.2.1 + b.2.2.1, a.2.2.2.1 + b.2.2.2.1,
   a.2.2.2.2.1 + b.2.2.2.2.1, a.2.2.2.2.2.1 + b.2.2.2.2.2.1,
   a.2.2.2.2.2.2.1 + b.2.2.2.2.2.2.1, a.2.2.2.2.2.2.2 + b.2.2.2.2.2.2.2)

private lemma addHist8_assoc (a b c : Hist8) :
    addHist8 (addHist8 a b) c = addHist8 a (addHist8 b c) := by
  rcases a with ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩
  rcases b with ⟨b1, b2, b3, b4, b5, b6, b7, b8⟩
  rcases c with ⟨c1, c2, c3, c4, c5, c6, c7, c8⟩
  simp only [addHist8, Nat.add_assoc]

private lemma ebchStepFast_eq_add (acc : Hist8) (w : ℕ) :
    ebchStepFast acc w = addHist8 acc (ebchStepFast (0, 0, 0, 0, 0, 0, 0, 0) w) := by
  rcases acc with ⟨c0, c24, c28, c32, c36, c40, c64, cOth⟩
  dsimp only [ebchStepFast, addHist8]
  split <;> simp

private def ebchTreeSum (gens : List ℕ) : ℕ → ℕ → Hist8
  | 0, w => ebchStepFast (0, 0, 0, 0, 0, 0, 0, 0) w
  | k + 1, w => addHist8 (ebchTreeSum gens k w) (ebchTreeSum gens k (w ^^^ gens.getD k 0))

private lemma ebch_range_eq_treeSum (gens : List ℕ) (k : ℕ) :
    ∀ (base : ℕ) (acc : Hist8),
      (List.range (2 ^ k)).foldl (fun a m => ebchStepFast a (ebchWord gens k base m)) acc =
        addHist8 acc (ebchTreeSum gens k base) := by
  induction k with
  | zero =>
    intro base acc
    simp only [Nat.pow_zero, List.range_one, List.foldl_cons, List.foldl_nil, ebchTreeSum, ebchWord,
      List.range_zero]
    exact ebchStepFast_eq_add acc base
  | succ k ih =>
    intro base acc
    have h2 : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [pow_succ]; omega
    rw [h2, List.range_add, List.foldl_append, List.foldl_map]
    have hlo : ∀ m ∈ List.range (2 ^ k),
        ebchWord gens (k + 1) base m = ebchWord gens k base m := by
      intro m hm
      have hmlt : m < 2 ^ k := List.mem_range.mp hm
      unfold ebchWord
      rw [List.range_succ, List.foldl_append]
      simp only [List.foldl_cons, List.foldl_nil]
      have hbit0 : ((m >>> k) &&& 1) = 0 := by
        rw [Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hmlt]; rfl
      rw [hbit0]; rfl
    have hhi : ∀ m ∈ List.range (2 ^ k),
        ebchWord gens (k + 1) base (2 ^ k + m) = ebchWord gens k (base ^^^ gens.getD k 0) m := by
      intro m hm
      have hmlt : m < 2 ^ k := List.mem_range.mp hm
      unfold ebchWord
      rw [List.range_succ, List.foldl_append]
      simp only [List.foldl_cons, List.foldl_nil]
      have hbit1 : (((2 ^ k + m) >>> k) &&& 1) = 1 := by
        rw [Nat.shiftRight_eq_div_pow, Nat.add_div_of_dvd_right (dvd_refl (2 ^ k)),
            Nat.div_self (Nat.two_pow_pos k), Nat.div_eq_of_lt hmlt]; rfl
      rw [hbit1]
      change ebchWord gens k base (2 ^ k + m) ^^^ gens.getD k 0 =
        ebchWord gens k (base ^^^ gens.getD k 0) m
      rw [Nat.add_comm (2 ^ k) m, ebchWord_add_pow gens k base m hmlt, ebchWord_xor]
    have hfold_congr : ∀ (l : List ℕ) (f g : Hist8 → ℕ → Hist8) (init : Hist8),
        (∀ x ∈ l, ∀ a, f a x = g a x) → l.foldl f init = l.foldl g init := by
      intro l f g init hfg
      induction l generalizing init with
      | nil => rfl
      | cons x xs ihx =>
        simp only [List.foldl_cons]
        rw [hfg x (by simp) init]
        exact ihx _ fun y hy => hfg y (by simp [hy])
    have hpart1 : (List.range (2 ^ k)).foldl (fun a m => ebchStepFast a (ebchWord gens (k + 1) base m)) acc =
        addHist8 acc (ebchTreeSum gens k base) := by
      rw [hfold_congr (List.range (2 ^ k)) _ (fun a m => ebchStepFast a (ebchWord gens k base m)) acc
            (fun m hm a => by rw [hlo m hm])]
      exact ih base acc
    rw [hpart1]
    have hpart2 : (List.range (2 ^ k)).foldl
          (fun a m => ebchStepFast a (ebchWord gens (k + 1) base (2 ^ k + m)))
          (addHist8 acc (ebchTreeSum gens k base)) =
        addHist8 (addHist8 acc (ebchTreeSum gens k base)) (ebchTreeSum gens k (base ^^^ gens.getD k 0)) := by
      rw [hfold_congr (List.range (2 ^ k)) _
            (fun a m => ebchStepFast a (ebchWord gens k (base ^^^ gens.getD k 0) m)) _
            (fun m hm a => by rw [hhi m hm])]
      exact ih (base ^^^ gens.getD k 0) _
    rw [hpart2, addHist8_assoc]
    rfl

private def eqHist8 (a b : Hist8) : Bool :=
  (a.1 == b.1) && (a.2.1 == b.2.1) && (a.2.2.1 == b.2.2.1) && (a.2.2.2.1 == b.2.2.2.1) &&
  (a.2.2.2.2.1 == b.2.2.2.2.1) && (a.2.2.2.2.2.1 == b.2.2.2.2.2.1) &&
  (a.2.2.2.2.2.2.1 == b.2.2.2.2.2.2.1) && (a.2.2.2.2.2.2.2 == b.2.2.2.2.2.2.2)

private lemma eqHist8_sound {a b : Hist8} (h : eqHist8 a b = true) : a = b := by
  rcases a with ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩
  rcases b with ⟨b1, b2, b3, b4, b5, b6, b7, b8⟩
  simp only [eqHist8, Bool.and_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩
  rfl

private def ebchPairLeaf (word : ℕ) : Hist8 :=
  match popcount64Fast word with
  | 0  => (1, 0, 0, 0, 0, 0, 1, 0)
  | 24 => (0, 1, 0, 0, 0, 1, 0, 0)
  | 28 => (0, 0, 1, 0, 1, 0, 0, 0)
  | 32 => (0, 0, 0, 2, 0, 0, 0, 0)
  | 36 => (0, 0, 1, 0, 1, 0, 0, 0)
  | 40 => (0, 1, 0, 0, 0, 1, 0, 0)
  | 64 => (1, 0, 0, 0, 0, 0, 1, 0)
  | _  => (0, 0, 0, 0, 0, 0, 0, 2)

private lemma popcount64_xor_all1 (w : ℕ) :
    popcount64 (w ^^^ 18446744073709551615) = 64 - popcount64 w := by
  have hbit : ∀ i < 64, (((w ^^^ 18446744073709551615) >>> i) &&& 1) + ((w >>> i) &&& 1) = 1 := by
    intro i hi
    simp only [and_one_eq_ite_testBit, Nat.testBit_shiftRight, Nat.testBit_xor, Nat.add_zero]
    have hall : Nat.testBit 18446744073709551615 i = true := by
      have : (18446744073709551615 : ℕ) = 2 ^ 64 - 1 := by norm_num
      rw [this, Nat.testBit_two_pow_sub_one]; exact decide_eq_true hi
    rw [hall]; cases Nat.testBit w i <;> decide
  have hfold : ∀ (n : ℕ), n ≤ 64 →
      (List.range n).foldl (fun acc i => acc + (((w ^^^ 18446744073709551615) >>> i) &&& 1)) 0 +
      (List.range n).foldl (fun acc i => acc + ((w >>> i) &&& 1)) 0 = n := by
    intro n hn
    induction n with
    | zero => simp
    | succ k ih =>
      rw [List.range_succ, List.foldl_append, List.foldl_append]
      simp only [List.foldl_cons, List.foldl_nil]
      have hk := ih (by omega)
      have hb := hbit k (by omega)
      omega
  have h64 := hfold 64 (le_refl _)
  unfold popcount64; omega

private lemma ebchStepFast_pair_all1 (w : ℕ) :
    addHist8 (ebchStepFast (0, 0, 0, 0, 0, 0, 0, 0) w)
      (ebchStepFast (0, 0, 0, 0, 0, 0, 0, 0) (w ^^^ 18446744073709551615)) =
      ebchPairLeaf w := by
  have hcompl : popcount64Fast (w ^^^ 18446744073709551615) = 64 - popcount64Fast w := by
    rw [← popcount64_eq_fast, ← popcount64_eq_fast, popcount64_xor_all1]
  have hle : popcount64Fast w ≤ 64 := by
    rw [← popcount64_eq_fast]
    have hfold : ∀ n, (List.range n).foldl (fun acc i => acc + ((w >>> i) &&& 1)) 0 ≤ n := fun n => by
      induction n with
      | zero => simp
      | succ k ih =>
        rw [List.range_succ, List.foldl_append]; simp only [List.foldl_cons, List.foldl_nil]
        have : ((w >>> k) &&& 1) ≤ 1 := Nat.and_le_right
        omega
    exact hfold 64
  unfold ebchStepFast ebchPairLeaf
  rw [hcompl]
  generalize popcount64Fast w = p at hle ⊢
  interval_cases p <;> rfl

private def ebchTreePairSum (gens : List ℕ) : ℕ → ℕ → Hist8
  | 0, w => ebchPairLeaf w
  | k + 1, w => addHist8 (ebchTreePairSum gens k w) (ebchTreePairSum gens k (w ^^^ gens.getD (k + 1) 0))

private lemma ebchTreeSum_succ_eq_pair (gens : List ℕ) (h0 : gens.getD 0 0 = 18446744073709551615) :
    ∀ k w, ebchTreeSum gens (k + 1) w = ebchTreePairSum gens k w := by
  intro k
  induction k with
  | zero =>
    intro w
    simp only [ebchTreeSum, ebchTreePairSum, h0]
    exact ebchStepFast_pair_all1 w
  | succ k ih =>
    intro w
    rw [ebchTreeSum, ebchTreePairSum, ih, ih]

private lemma ebch51_tree_hist_eq :
    eqHist8 (ebchTreePairSum ebch51DualGensCache 12 0)
      (1, 336, 2688, 2142, 2688, 336, 1, 0) = true := by
  decide +kernel

private lemma ebch16_tree_hist_eq :
    eqHist8 (ebchTreePairSum ebch16GensCache 15 0)
      (1, 5040, 12544, 30366, 12544, 5040, 1, 0) = true := by
  decide +kernel

private abbrev Hist6 := ℕ × ℕ × ℕ × ℕ × ℕ × ℕ

private def addHist6 (a b : Hist6) : Hist6 :=
  (a.1 + b.1, a.2.1 + b.2.1, a.2.2.1 + b.2.2.1, a.2.2.2.1 + b.2.2.2.1,
   a.2.2.2.2.1 + b.2.2.2.2.1, a.2.2.2.2.2 + b.2.2.2.2.2)

private lemma addHist6_assoc (a b c : Hist6) :
    addHist6 (addHist6 a b) c = addHist6 a (addHist6 b c) := by
  rcases a with ⟨a1, a2, a3, a4, a5, a6⟩
  rcases b with ⟨b1, b2, b3, b4, b5, b6⟩
  rcases c with ⟨c1, c2, c3, c4, c5, c6⟩
  simp only [addHist6, Prod.mk.injEq]; refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

private def z4Add (a b : ℕ × ℕ) : ℕ × ℕ :=
  (a.1 ^^^ b.1, a.2 ^^^ b.2 ^^^ (a.1 &&& b.1))

private def z4Scale (c : ℕ) (g : ℕ × ℕ) : ℕ × ℕ :=
  match c % 4 with
  | 0 => (0, 0)
  | 1 => g
  | 2 => (0, g.1)
  | _ => z4Add g (0, g.1)

private def z4Coord (v : ℕ × ℕ) (j : ℕ) : ℕ :=
  ((v.1 >>> j) &&& 1) + 2 * ((v.2 >>> j) &&& 1)

private lemma z4Coord_add (a b : ℕ × ℕ) (j : ℕ) :
    z4Coord (z4Add a b) j % 4 = (z4Coord a j + z4Coord b j) % 4 := by
  unfold z4Coord z4Add; dsimp only
  simp only [and_one_eq_ite_testBit, Nat.testBit_shiftRight, Nat.testBit_xor, Nat.testBit_and, Nat.add_zero]
  cases Nat.testBit a.1 j <;> cases Nat.testBit a.2 j <;>
    cases Nat.testBit b.1 j <;> cases Nat.testBit b.2 j <;> decide

private lemma z4Coord_scale (c : ℕ) (g : ℕ × ℕ) (j : ℕ) :
    z4Coord (z4Scale c g) j % 4 = (c % 4 * z4Coord g j) % 4 := by
  have hlt : c % 4 < 4 := Nat.mod_lt c (by omega)
  unfold z4Scale
  generalize c % 4 = r at hlt ⊢
  interval_cases r
  · simp [z4Coord]
  · simp [z4Coord]
  · change z4Coord (0, g.1) j % 4 = _
    unfold z4Coord
    simp only [and_one_eq_ite_testBit, Nat.testBit_shiftRight, Nat.zero_testBit, Nat.add_zero]
    cases Nat.testBit g.1 j <;> cases Nat.testBit g.2 j <;> decide
  · change z4Coord (z4Add g (0, g.1)) j % 4 = _
    rw [z4Coord_add]
    unfold z4Coord
    simp only [and_one_eq_ite_testBit, Nat.testBit_shiftRight, Nat.zero_testBit, Nat.add_zero]
    cases Nat.testBit g.1 j <;> cases Nat.testBit g.2 j <;> decide

private lemma z4Add_comm (a b : ℕ × ℕ) : z4Add a b = z4Add b a := by
  unfold z4Add; ext1
  · exact Nat.xor_comm a.1 b.1
  · rw [Nat.xor_comm a.2 b.2, Nat.and_comm a.1 b.1]

private lemma z4Add_assoc (a b c : ℕ × ℕ) : z4Add (z4Add a b) c = z4Add a (z4Add b c) := by
  unfold z4Add; ext1
  · exact Nat.xor_assoc a.1 b.1 c.1
  · apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_xor, Nat.testBit_and]
    cases Nat.testBit a.1 i <;> cases Nat.testBit a.2 i <;>
      cases Nat.testBit b.1 i <;> cases Nat.testBit b.2 i <;>
      cases Nat.testBit c.1 i <;> cases Nat.testBit c.2 i <;> decide

private lemma z4Add_zero (a : ℕ × ℕ) : z4Add a (0, 0) = a := by
  rcases a with ⟨a1, a2⟩; unfold z4Add; simp

private lemma z4Add_lt (a b : ℕ × ℕ) (ha1 : a.1 < 2 ^ 32) (ha2 : a.2 < 2 ^ 32)
    (hb1 : b.1 < 2 ^ 32) (hb2 : b.2 < 2 ^ 32) :
    (z4Add a b).1 < 2 ^ 32 ∧ (z4Add a b).2 < 2 ^ 32 := by
  unfold z4Add; dsimp only
  exact ⟨Nat.xor_lt_two_pow ha1 hb1, Nat.xor_lt_two_pow (Nat.xor_lt_two_pow ha2 hb2)
    (lt_of_le_of_lt Nat.and_le_left ha1)⟩

private lemma z4Scale_lt (c : ℕ) (g : ℕ × ℕ) (hg1 : g.1 < 2 ^ 32) (hg2 : g.2 < 2 ^ 32) :
    (z4Scale c g).1 < 2 ^ 32 ∧ (z4Scale c g).2 < 2 ^ 32 := by
  have hlt : c % 4 < 4 := Nat.mod_lt c (by omega)
  unfold z4Scale
  generalize c % 4 = r at hlt ⊢
  interval_cases r
  · have h0 : (0 : ℕ) < 2 ^ 32 := by decide
    exact ⟨h0, h0⟩
  · exact ⟨hg1, hg2⟩
  · have h0 : (0 : ℕ) < 2 ^ 32 := by decide
    exact ⟨h0, hg1⟩
  · have h0 : (0 : ℕ) < 2 ^ 32 := by decide
    exact z4Add_lt g (0, g.1) hg1 hg2 h0 hg1

private lemma z4Lee_bitpack (v : ℕ × ℕ) (h2 : v.2 < 2 ^ 32) :
    popcount64Fast (v.2 ||| ((v.1 ^^^ v.2) <<< 32)) =
      (List.range 32).foldl (fun acc j => acc + z4Lee (z4Coord v j)) 0 := by
  rw [← popcount64_eq_fast]
  unfold popcount64
  have hsplit : List.range 64 = List.range 32 ++ (List.range 32).map (· + 32) := by decide
  set packed := v.2 ||| ((v.1 ^^^ v.2) <<< 32)
  have hp_lo : ∀ j < 32, ((packed >>> j) &&& 1) = ((v.2 >>> j) &&& 1) := by
    intro j hj
    simp only [and_one_eq_ite_testBit, packed, Nat.testBit_shiftRight, Nat.testBit_or,
      Nat.testBit_shiftLeft, Nat.add_zero]
    have hnot : ¬(32 ≤ j) := by omega
    simp [hnot]
  have hp_hi : ∀ j < 32, ((packed >>> (j + 32)) &&& 1) = (((v.1 ^^^ v.2) >>> j) &&& 1) := by
    intro j hj
    simp only [and_one_eq_ite_testBit, packed, Nat.testBit_shiftRight, Nat.testBit_or,
      Nat.testBit_shiftLeft, Nat.add_zero]
    have hv2 : Nat.testBit v.2 (j + 32) = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le h2 (Nat.pow_le_pow_right (by omega) (by omega)))
    have hge : 32 ≤ j + 32 := by omega
    have hsub : j + 32 - 32 = j := by omega
    simp [hv2, hge, hsub]
  have hfold_add : ∀ (l : List ℕ) (f g : ℕ → ℕ) (a b : ℕ),
      l.foldl (fun acc j => acc + f j) a + l.foldl (fun acc j => acc + g j) b =
        l.foldl (fun acc j => acc + (f j + g j)) (a + b) := by
    intro l f g
    induction l with
    | nil => intro a b; rfl
    | cons x xs ih =>
      intro a b; simp only [List.foldl_cons]
      have := ih (a + f x) (b + g x)
      rw [show a + f x + (b + g x) = a + b + (f x + g x) by omega] at this
      exact this
  have hfold_shift : ∀ (l : List ℕ) (f : ℕ → ℕ) (a : ℕ),
      l.foldl (fun acc j => acc + f j) a = a + l.foldl (fun acc j => acc + f j) 0 := by
    intro l f
    induction l with
    | nil => intro a; simp
    | cons x xs ih =>
      intro a; simp only [List.foldl_cons, Nat.zero_add]
      rw [ih (a + f x), ih (f x)]; omega
  rw [hsplit, List.foldl_append, List.foldl_map, hfold_shift]
  have hsum := hfold_add (List.range 32) (fun j => (packed >>> j) &&& 1)
    (fun j => (packed >>> (j + 32)) &&& 1) 0 0
  rw [Nat.zero_add] at hsum
  rw [hsum]
  have hcongr : ∀ (l : List ℕ) (f g : ℕ → ℕ) (init : ℕ),
      (∀ j ∈ l, f j = g j) → l.foldl (fun acc j => acc + f j) init = l.foldl (fun acc j => acc + g j) init := by
    intro l f g init hfg
    induction l generalizing init with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.foldl_cons, hfg x (by simp)]
      exact ih _ fun y hy => hfg y (by simp [hy])
  refine hcongr (List.range 32) _ _ 0 fun j hj => ?_
  have hjlt : j < 32 := List.mem_range.mp hj
  rw [hp_lo j hjlt, hp_hi j hjlt]
  unfold z4Lee z4Coord
  simp only [and_one_eq_ite_testBit, Nat.testBit_shiftRight, Nat.testBit_xor, Nat.add_zero]
  cases Nat.testBit v.1 j <;> cases Nat.testBit v.2 j <;> decide

private def k6PackedCache : List (ℕ × ℕ) :=
  [(4294967295, 0), (1569692226, 3459990528), (3139384452, 3254325824),
   (733082440, 432498816), (1466164880, 864997632), (2932329760, 1729995264)]

private lemma k6Packed_ok :
    k6PackedCache.length = 6 ∧
    (∀ r : Fin 6, (k6PackedCache.getD r.val (0, 0)).1 < 2 ^ 32 ∧
      (k6PackedCache.getD r.val (0, 0)).2 < 2 ^ 32) ∧
    (∀ r : Fin 6, ∀ j : Fin 32,
      z4Coord (k6PackedCache.getD r.val (0, 0)) j.val =
        (pz4ParityRows.getD r.val []).getD j.val 0 % 4) := by
  decide +kernel

private def k6StepSWAR (acc : Hist6) (v : ℕ × ℕ) : Hist6 :=
  let (c0, c28, c32, c36, c64, cOth) := acc
  match popcount64Fast (v.2 ||| ((v.1 ^^^ v.2) <<< 32)) with
  | 0  => (c0 + 1, c28, c32, c36, c64, cOth)
  | 28 => (c0, c28 + 1, c32, c36, c64, cOth)
  | 32 => (c0, c28, c32 + 1, c36, c64, cOth)
  | 36 => (c0, c28, c32, c36 + 1, c64, cOth)
  | 64 => (c0, c28, c32, c36, c64 + 1, cOth)
  | _  => (c0, c28, c32, c36, c64, cOth + 1)

private lemma k6StepSWAR_eq_add (acc : Hist6) (v : ℕ × ℕ) :
    k6StepSWAR acc v = addHist6 acc (k6StepSWAR (0, 0, 0, 0, 0, 0) v) := by
  rcases acc with ⟨c0, c28, c32, c36, c64, cOth⟩
  unfold k6StepSWAR addHist6
  dsimp only
  generalize popcount64Fast (v.2 ||| (v.1 ^^^ v.2) <<< 32) = w
  by_cases h0 : w = 0
  · subst h0; simp
  · by_cases h28 : w = 28
    · subst h28; simp
    · by_cases h32 : w = 32
      · subst h32; simp
      · by_cases h36 : w = 36
        · subst h36; simp
        · by_cases h64 : w = 64
          · subst h64; simp
          · simp only [Nat.add_zero]

private def k6WordVec (rows : List (ℕ × ℕ)) (k : ℕ) (base : ℕ × ℕ) (m : ℕ) : ℕ × ℕ :=
  (List.range k).foldl (fun v r =>
    z4Add v (z4Scale ((m >>> (2 * r)) % 4) (rows.getD r (0, 0)))) base

private lemma k6WordVec_lt (k : ℕ) (hk : k ≤ 6) (m : ℕ) :
    (k6WordVec k6PackedCache k (0, 0) m).1 < 2 ^ 32 ∧
    (k6WordVec k6PackedCache k (0, 0) m).2 < 2 ^ 32 := by
  induction k with
  | zero => simp [k6WordVec]
  | succ k ih =>
    unfold k6WordVec
    rw [List.range_succ, List.foldl_append]
    simp only [List.foldl_cons, List.foldl_nil]
    have hprev := ih (by omega)
    have hrow := k6Packed_ok.2.1 ⟨k, by omega⟩
    have hsc := z4Scale_lt ((m >>> (2 * k)) % 4) _ hrow.1 hrow.2
    exact z4Add_lt _ _ hprev.1 hprev.2 hsc.1 hsc.2

private lemma k6WordVec_coord (k : ℕ) (hk : k ≤ 6) (m : ℕ) (j : Fin 32) :
    z4Coord (k6WordVec k6PackedCache k (0, 0) m) j.val % 4 =
      ((List.range k).foldl (fun v r =>
        v + ((m >>> (2 * r)) % 4) * (pz4ParityRows.getD r []).getD j.val 0) 0) % 4 := by
  induction k with
  | zero => simp [k6WordVec, z4Coord]
  | succ k ih =>
    unfold k6WordVec
    rw [List.range_succ, List.foldl_append, List.foldl_append]
    simp only [List.foldl_cons, List.foldl_nil]
    rw [z4Coord_add, Nat.add_mod]
    change (z4Coord (k6WordVec k6PackedCache k (0, 0) m) j.val % 4 +
      z4Coord (z4Scale ((m >>> (2 * k)) % 4) (k6PackedCache.getD k (0, 0))) j.val % 4) % 4 = _
    rw [ih (by omega), z4Coord_scale]
    have hrow := k6Packed_ok.2.2 ⟨k, by omega⟩ j
    dsimp only at hrow
    rw [hrow, Nat.mod_mod]
    conv_rhs => rw [Nat.add_mod]
    congr 1; congr 1
    rw [Nat.mul_mod, Nat.mod_mod, Nat.mod_mod]
    conv_rhs => rw [Nat.mul_mod, Nat.mod_mod]

private lemma k6WordLeeWeight_eq_swar (m : ℕ) :
    k6WordLeeWeight m =
      popcount64Fast ((k6WordVec k6PackedCache 6 (0, 0) m).2 |||
        (((k6WordVec k6PackedCache 6 (0, 0) m).1 ^^^ (k6WordVec k6PackedCache 6 (0, 0) m).2) <<< 32)) := by
  have hlt := k6WordVec_lt 6 (le_refl _) m
  rw [z4Lee_bitpack _ hlt.2]
  unfold k6WordLeeWeight
  have hcongr : ∀ (l : List ℕ) (f g : ℕ → ℕ) (init : ℕ),
      (∀ j ∈ l, f j = g j) → l.foldl (fun acc j => acc + f j) init = l.foldl (fun acc j => acc + g j) init := by
    intro l f g init hfg
    induction l generalizing init with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.foldl_cons, hfg x (by simp)]
      exact ih _ fun y hy => hfg y (by simp [hy])
  refine hcongr (List.range 32) _ _ 0 fun j hj => ?_
  have hjlt : j < 32 := List.mem_range.mp hj
  unfold z4Lee
  rw [← k6WordVec_coord 6 (le_refl _) m ⟨j, hjlt⟩]

private lemma k6WordVec_add_base (rows : List (ℕ × ℕ)) (k : ℕ) :
    ∀ (base g : ℕ × ℕ) (m : ℕ),
      k6WordVec rows k (z4Add base g) m = z4Add (k6WordVec rows k base m) g := by
  induction k with
  | zero => intro base g m; simp [k6WordVec]
  | succ k ih =>
    intro base g m
    unfold k6WordVec
    rw [List.range_succ, List.foldl_append, List.foldl_append]
    simp only [List.foldl_cons, List.foldl_nil]
    change z4Add (k6WordVec rows k (z4Add base g) m) _ = z4Add (z4Add (k6WordVec rows k base m) _) g
    rw [ih base g m, z4Add_assoc, z4Add_comm g _, ← z4Add_assoc]

private lemma k6WordVec_mod_pow4 (rows : List (ℕ × ℕ)) (k : ℕ) :
    ∀ (base : ℕ × ℕ) (q m : ℕ), m < 4 ^ k →
      k6WordVec rows k base (q * 4 ^ k + m) = k6WordVec rows k base m := by
  induction k with
  | zero => intro base q m _; simp [k6WordVec]
  | succ k ih =>
    intro base q m hm
    unfold k6WordVec
    rw [List.range_succ, List.foldl_append, List.foldl_append]
    simp only [List.foldl_cons, List.foldl_nil]
    have hdig : ∀ r < k + 1, (((q * 4 ^ (k + 1) + m) >>> (2 * r)) % 4) = ((m >>> (2 * r)) % 4) := by
      intro r hr
      rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
      have h4 : (4 : ℕ) ^ (k + 1) = 2 ^ (2 * r) * (4 * 4 ^ (k - r)) := by
        have h2r : 2 ^ (2 * r) = 4 ^ r := by rw [pow_mul]; norm_num
        rw [h2r, ← pow_succ', ← pow_add]; congr 1; omega
      rw [h4, show q * (2 ^ (2 * r) * (4 * 4 ^ (k - r))) + m = m + 2 ^ (2 * r) * (4 * (q * 4 ^ (k - r))) by ring,
          Nat.add_mul_div_left _ _ (Nat.two_pow_pos (2 * r)), Nat.add_mul_mod_self_left]
    have hfold_congr : ∀ (l : List ℕ) (f g : (ℕ × ℕ) → ℕ → (ℕ × ℕ)) (init : ℕ × ℕ),
        (∀ r ∈ l, ∀ v, f v r = g v r) → l.foldl f init = l.foldl g init := by
      intro l f g init hfg
      induction l generalizing init with
      | nil => rfl
      | cons x xs ihx =>
        simp only [List.foldl_cons, hfg x (by simp)]
        exact ihx _ fun y hy => hfg y (by simp [hy])
    have h1 := hfold_congr (List.range k)
      (fun v r => z4Add v (z4Scale (((q * 4 ^ (k + 1) + m) >>> (2 * r)) % 4) (rows.getD r (0, 0))))
      (fun v r => z4Add v (z4Scale ((m >>> (2 * r)) % 4) (rows.getD r (0, 0)))) base
      (fun r hr v => by rw [hdig r (by have := List.mem_range.mp hr; omega)])
    rw [h1, hdig k (by omega)]

private def k6TreeSum (rows : List (ℕ × ℕ)) : ℕ → (ℕ × ℕ) → Hist6
  | 0, v => k6StepSWAR (0, 0, 0, 0, 0, 0) v
  | k + 1, v =>
    let g := rows.getD k (0, 0)
    let g2 := (0, g.1)
    let g3 := z4Add g g2
    addHist6 (addHist6 (k6TreeSum rows k v) (k6TreeSum rows k (z4Add v g)))
             (addHist6 (k6TreeSum rows k (z4Add v g2)) (k6TreeSum rows k (z4Add v g3)))

private lemma k6_range_eq_treeSum (rows : List (ℕ × ℕ)) (k : ℕ) :
    ∀ (base : ℕ × ℕ) (acc : Hist6),
      (List.range (4 ^ k)).foldl (fun a m => k6StepSWAR a (k6WordVec rows k base m)) acc =
        addHist6 acc (k6TreeSum rows k base) := by
  induction k with
  | zero =>
    intro base acc
    simp only [Nat.pow_zero, List.range_one, List.foldl_cons, List.foldl_nil, k6TreeSum, k6WordVec,
      List.range_zero]
    exact k6StepSWAR_eq_add acc base
  | succ k ih =>
    intro base acc
    have h4 : 4 ^ (k + 1) = ((4 ^ k + 4 ^ k) + 4 ^ k) + 4 ^ k := by rw [pow_succ]; omega
    rw [h4, List.range_add, List.foldl_append, List.foldl_map,
        List.range_add, List.foldl_append, List.foldl_map,
        List.range_add, List.foldl_append, List.foldl_map]
    have hq : ∀ (q : ℕ), q < 4 → ∀ m ∈ List.range (4 ^ k),
        k6WordVec rows (k + 1) base (q * 4 ^ k + m) =
          k6WordVec rows k (z4Add base (z4Scale q (rows.getD k (0, 0)))) m := by
      intro q hqlt m hm
      have hmlt : m < 4 ^ k := List.mem_range.mp hm
      unfold k6WordVec
      rw [List.range_succ, List.foldl_append]
      simp only [List.foldl_cons, List.foldl_nil]
      have hd : ((q * 4 ^ k + m) >>> (2 * k)) % 4 = q := by
        rw [Nat.shiftRight_eq_div_pow, show (2 : ℕ) ^ (2 * k) = 4 ^ k by rw [pow_mul]; norm_num,
            show q * 4 ^ k + m = m + 4 ^ k * q by ring,
            Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt hmlt, Nat.zero_add,
            Nat.mod_eq_of_lt hqlt]
      rw [hd]
      change z4Add (k6WordVec rows k base (q * 4 ^ k + m)) (z4Scale q (rows.getD k (0, 0))) =
        k6WordVec rows k (z4Add base (z4Scale q (rows.getD k (0, 0)))) m
      rw [k6WordVec_mod_pow4 rows k base q m hmlt, k6WordVec_add_base]
    have hfold_congr : ∀ (l : List ℕ) (f g : Hist6 → ℕ → Hist6) (init : Hist6),
        (∀ x ∈ l, ∀ a, f a x = g a x) → l.foldl f init = l.foldl g init := by
      intro l f g init hfg
      induction l generalizing init with
      | nil => rfl
      | cons x xs ihx =>
        simp only [List.foldl_cons, hfg x (by simp)]
        exact ihx _ fun y hy => hfg y (by simp [hy])
    have hp0 : (List.range (4 ^ k)).foldl (fun a m => k6StepSWAR a (k6WordVec rows (k + 1) base m)) acc =
        addHist6 acc (k6TreeSum rows k base) := by
      rw [hfold_congr (List.range (4 ^ k)) _ (fun a m => k6StepSWAR a (k6WordVec rows k base m)) acc
        (fun m hm a => by
          have := hq 0 (by omega) m hm
          simp only [Nat.zero_mul, Nat.zero_add, z4Scale, Nat.zero_mod, z4Add_zero] at this
          rw [this])]
      exact ih base acc
    rw [hp0]
    have hp1 : (List.range (4 ^ k)).foldl (fun a m => k6StepSWAR a (k6WordVec rows (k + 1) base (4 ^ k + m)))
          (addHist6 acc (k6TreeSum rows k base)) =
        addHist6 (addHist6 acc (k6TreeSum rows k base)) (k6TreeSum rows k (z4Add base (rows.getD k (0, 0)))) := by
      rw [hfold_congr (List.range (4 ^ k)) _
        (fun a m => k6StepSWAR a (k6WordVec rows k (z4Add base (rows.getD k (0, 0))) m)) _
        (fun m hm a => by
          have := hq 1 (by omega) m hm
          simp only [Nat.one_mul, z4Scale] at this
          rw [this])]
      exact ih (z4Add base (rows.getD k (0, 0))) _
    rw [hp1]
    set acc1 := addHist6 (addHist6 acc (k6TreeSum rows k base))
      (k6TreeSum rows k (z4Add base (rows.getD k (0, 0))))
    have hp2 : (List.range (4 ^ k)).foldl
          (fun a m => k6StepSWAR a (k6WordVec rows (k + 1) base (4 ^ k + 4 ^ k + m))) acc1 =
        addHist6 acc1 (k6TreeSum rows k (z4Add base (0, (rows.getD k (0, 0)).1))) := by
      rw [hfold_congr (List.range (4 ^ k)) _
        (fun a m => k6StepSWAR a (k6WordVec rows k (z4Add base (0, (rows.getD k (0, 0)).1)) m)) acc1
        (fun m hm a => by
          have := hq 2 (by omega) m hm
          rw [show 4 ^ k + 4 ^ k + m = 2 * 4 ^ k + m by omega, this]; rfl)]
      exact ih (z4Add base (0, (rows.getD k (0, 0)).1)) acc1
    rw [hp2]
    set acc2 := addHist6 acc1 (k6TreeSum rows k (z4Add base (0, (rows.getD k (0, 0)).1)))
    have hp3 : (List.range (4 ^ k)).foldl
          (fun a m => k6StepSWAR a (k6WordVec rows (k + 1) base (4 ^ k + 4 ^ k + 4 ^ k + m))) acc2 =
        addHist6 acc2 (k6TreeSum rows k (z4Add base (z4Add (rows.getD k (0, 0)) (0, (rows.getD k (0, 0)).1)))) := by
      rw [hfold_congr (List.range (4 ^ k)) _
        (fun a m => k6StepSWAR a (k6WordVec rows k (z4Add base (z4Add (rows.getD k (0, 0)) (0, (rows.getD k (0, 0)).1))) m)) acc2
        (fun m hm a => by
          have := hq 3 (by omega) m hm
          rw [show 4 ^ k + 4 ^ k + 4 ^ k + m = 3 * 4 ^ k + m by omega, this]; rfl)]
      exact ih (z4Add base (z4Add (rows.getD k (0, 0)) (0, (rows.getD k (0, 0)).1))) acc2
    rw [hp3]
    simp only [k6TreeSum, acc2, acc1, addHist6_assoc]

private def eqHist6 (a b : Hist6) : Bool :=
  (a.1 == b.1) && (a.2.1 == b.2.1) && (a.2.2.1 == b.2.2.1) &&
  (a.2.2.2.1 == b.2.2.2.1) && (a.2.2.2.2.1 == b.2.2.2.2.1) && (a.2.2.2.2.2 == b.2.2.2.2.2)

private lemma eqHist6_sound {a b : Hist6} (h : eqHist6 a b = true) : a = b := by
  rcases a with ⟨a1, a2, a3, a4, a5, a6⟩
  rcases b with ⟨b1, b2, b3, b4, b5, b6⟩
  simp only [eqHist6, Bool.and_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩
  rfl

private lemma k6_tree_hist_eq :
    eqHist6 (k6TreeSum k6PackedCache 6 (0, 0))
      (1, 1984, 126, 1984, 1, 0) = true := by
  decide +kernel

theorem ebch_k6_codes_ratio_31_15_and_cstar_density :
    (let hist51 := (List.range (2 ^ 13)).foldl (fun (acc : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ) m =>
        let word := (List.range 13).foldl (fun w j =>
          if ((m >>> j) &&& 1) == 1 then w ^^^ ebch51DualGens.getD j 0 else w) 0
        let (c0, c24, c28, c32, c36, c40, c64, cOth) := acc
        match popcount64 word with
        | 0  => (c0 + 1, c24, c28, c32, c36, c40, c64, cOth)
        | 24 => (c0, c24 + 1, c28, c32, c36, c40, c64, cOth)
        | 28 => (c0, c24, c28 + 1, c32, c36, c40, c64, cOth)
        | 32 => (c0, c24, c28, c32 + 1, c36, c40, c64, cOth)
        | 36 => (c0, c24, c28, c32, c36 + 1, c40, c64, cOth)
        | 40 => (c0, c24, c28, c32, c36, c40 + 1, c64, cOth)
        | 64 => (c0, c24, c28, c32, c36, c40, c64 + 1, cOth)
        | _  => (c0, c24, c28, c32, c36, c40, c64, cOth + 1)) (0, 0, 0, 0, 0, 0, 0, 0);
      hist51 = (1, 336, 2688, 2142, 2688, 336, 1, 0)) ∧
    (let histK6 := (List.range (4 ^ 6)).foldl (fun (acc : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ) m =>
        let (c0, c28, c32, c36, c64, cOth) := acc
        match k6WordLeeWeight m with
        | 0  => (c0 + 1, c28, c32, c36, c64, cOth)
        | 28 => (c0, c28 + 1, c32, c36, c64, cOth)
        | 32 => (c0, c28, c32 + 1, c36, c64, cOth)
        | 36 => (c0, c28, c32, c36 + 1, c64, cOth)
        | 64 => (c0, c28, c32, c36, c64 + 1, cOth)
        | _  => (c0, c28, c32, c36, c64, cOth + 1)) (0, 0, 0, 0, 0, 0);
      histK6 = (1, 1984, 126, 1984, 1, 0)) ∧
    (let dist51 := [(0, 1), (24, 336), (28, 2688), (32, 2142), (36, 2688), (40, 336), (64, 1)];
     let distK6 := [(0, 1), (28, 1984), (32, 126), (36, 1984), (64, 1)];
      (∀ k ∈ ([0, 1, 2, 3, 4, 5, 6] : List ℕ),
        macwilliamsTotal dist51 ∣ macwilliamsNum 64 k dist51 ∧
        macwilliamsTotal distK6 ∣ macwilliamsNum 64 k distK6) ∧
      macwilliamsCoeff 64 0 dist51 = 1 ∧
      macwilliamsCoeff 64 1 dist51 = 0 ∧
      macwilliamsCoeff 64 2 dist51 = 0 ∧
      macwilliamsCoeff 64 3 dist51 = 0 ∧
      macwilliamsCoeff 64 4 dist51 = 0 ∧
      macwilliamsCoeff 64 5 dist51 = 0 ∧
      macwilliamsCoeff 64 6 dist51 = 20160 ∧
      macwilliamsCoeff 64 0 distK6 = 1 ∧
      macwilliamsCoeff 64 1 distK6 = 0 ∧
      macwilliamsCoeff 64 2 distK6 = 0 ∧
      macwilliamsCoeff 64 3 distK6 = 0 ∧
      macwilliamsCoeff 64 4 distK6 = 0 ∧
      macwilliamsCoeff 64 5 distK6 = 0 ∧
      macwilliamsCoeff 64 6 distK6 = 41664 ∧
      ((macwilliamsCoeff 64 6 distK6 : ℚ) / (macwilliamsCoeff 64 6 dist51 : ℚ) = 31 / 15)) ∧
    (let hist16 := (List.range (2 ^ 16)).foldl (fun (acc : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ) m =>
        let word := (List.range 16).foldl (fun w j =>
          if ((m >>> j) &&& 1) == 1 then w ^^^ ebch16Gens.getD j 0 else w) 0
        let (c0, c24, c28, c32, c36, c40, c64, cOth) := acc
        match popcount64 word with
        | 0  => (c0 + 1, c24, c28, c32, c36, c40, c64, cOth)
        | 24 => (c0, c24 + 1, c28, c32, c36, c40, c64, cOth)
        | 28 => (c0, c24, c28 + 1, c32, c36, c40, c64, cOth)
        | 32 => (c0, c24, c28, c32 + 1, c36, c40, c64, cOth)
        | 36 => (c0, c24, c28, c32, c36 + 1, c40, c64, cOth)
        | 40 => (c0, c24, c28, c32, c36, c40 + 1, c64, cOth)
        | 64 => (c0, c24, c28, c32, c36, c40, c64 + 1, cOth)
        | _  => (c0, c24, c28, c32, c36, c40, c64, cOth + 1)) (0, 0, 0, 0, 0, 0, 0, 0);
      hist16 = (1, 5040, 12544, 30366, 12544, 5040, 1, 0)) ∧
    (∀ g ∈ ebch16Gens, ∀ h ∈ ebch51DualGens, popcount64 (g &&& h) % 2 = 0) ∧
    (∃ g1 ∈ ebch16Gens, ∃ g2 ∈ ebch16Gens, ∃ h ∈ ebch51DualGens,
      popcount64 ((g1 &&& g2) &&& h) % 2 = 1) ∧
    (let dCstar : ℕ := min 24 (min (4 * 6) 32);
     let covolCstar : ℚ := (2 : ℚ) ^ 129 / ((2 : ℚ) ^ 16 * ((2 : ℚ) ^ 64 / 4096));
     let deltaCstar : ℚ := ((dCstar : ℚ) / 4) ^ 32 / covolCstar;
     let deltaBW64 : ℚ := ((32 : ℚ) / 4) ^ 32 / (2 : ℚ) ^ 80;
      deltaCstar / deltaBW64 = (3 : ℚ) ^ 32 / (2 : ℚ) ^ 45 ∧
      (52 : ℚ) < deltaCstar / deltaBW64) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- (1) Exhaustive 2^13 enumeration of eBCH[64,51,6]^⊥
    dsimp only
    rw [ebch51DualGens_eq]
    have hstep_eq : (fun (acc : Hist8) (m : ℕ) =>
        let word := (List.range 13).foldl (fun w j =>
          if ((m >>> j) &&& 1) == 1 then w ^^^ ebch51DualGensCache.getD j 0 else w) 0
        let (c0, c24, c28, c32, c36, c40, c64, cOth) := acc
        match popcount64 word with
        | 0  => (c0 + 1, c24, c28, c32, c36, c40, c64, cOth)
        | 24 => (c0, c24 + 1, c28, c32, c36, c40, c64, cOth)
        | 28 => (c0, c24, c28 + 1, c32, c36, c40, c64, cOth)
        | 32 => (c0, c24, c28, c32 + 1, c36, c40, c64, cOth)
        | 36 => (c0, c24, c28, c32, c36 + 1, c40, c64, cOth)
        | 40 => (c0, c24, c28, c32, c36, c40 + 1, c64, cOth)
        | 64 => (c0, c24, c28, c32, c36, c40, c64 + 1, cOth)
        | _  => (c0, c24, c28, c32, c36, c40, c64, cOth + 1)) =
        (fun (acc : Hist8) (m : ℕ) => ebchStepFast acc (ebchWord ebch51DualGensCache 13 0 m)) := by
      funext acc m
      rcases acc with ⟨c0, c24, c28, c32, c36, c40, c64, cOth⟩
      dsimp only [ebchStepFast, ebchWord]
      rw [popcount64_eq_fast]
    rw [hstep_eq, ebch_range_eq_treeSum, ebchTreeSum_succ_eq_pair ebch51DualGensCache rfl 12 0,
        eqHist8_sound ebch51_tree_hist_eq]
    rfl
  · -- (2) Exhaustive 4^6 = 4096 Lee-weight enumeration of K_6
    dsimp only
    have hstep_eq : (fun (acc : Hist6) (m : ℕ) =>
        let (c0, c28, c32, c36, c64, cOth) := acc
        match k6WordLeeWeight m with
        | 0  => (c0 + 1, c28, c32, c36, c64, cOth)
        | 28 => (c0, c28 + 1, c32, c36, c64, cOth)
        | 32 => (c0, c28, c32 + 1, c36, c64, cOth)
        | 36 => (c0, c28, c32, c36 + 1, c64, cOth)
        | 64 => (c0, c28, c32, c36, c64 + 1, cOth)
        | _  => (c0, c28, c32, c36, c64, cOth + 1)) =
        (fun (acc : Hist6) (m : ℕ) => k6StepSWAR acc (k6WordVec k6PackedCache 6 (0, 0) m)) := by
      funext acc m
      rcases acc with ⟨c0, c28, c32, c36, c64, cOth⟩
      dsimp only [k6StepSWAR]
      rw [k6WordLeeWeight_eq_swar]
    rw [hstep_eq, k6_range_eq_treeSum, eqHist6_sound k6_tree_hist_eq]
    rfl
  · -- (3) Exact MacWilliams divisibility + A_0..A_6 for eBCH[64,51,6] & P_{Z_4}(6) + ratio 31/15
    dsimp only
    have hmw :
        (∀ k ∈ ([0, 1, 2, 3, 4, 5, 6] : List ℕ),
          macwilliamsTotal [(0, 1), (24, 336), (28, 2688), (32, 2142), (36, 2688), (40, 336), (64, 1)] ∣
            macwilliamsNum 64 k [(0, 1), (24, 336), (28, 2688), (32, 2142), (36, 2688), (40, 336), (64, 1)] ∧
          macwilliamsTotal [(0, 1), (28, 1984), (32, 126), (36, 1984), (64, 1)] ∣
            macwilliamsNum 64 k [(0, 1), (28, 1984), (32, 126), (36, 1984), (64, 1)]) ∧
        macwilliamsCoeff 64 0 [(0, 1), (24, 336), (28, 2688), (32, 2142), (36, 2688), (40, 336), (64, 1)] = 1 ∧
        macwilliamsCoeff 64 1 [(0, 1), (24, 336), (28, 2688), (32, 2142), (36, 2688), (40, 336), (64, 1)] = 0 ∧
        macwilliamsCoeff 64 2 [(0, 1), (24, 336), (28, 2688), (32, 2142), (36, 2688), (40, 336), (64, 1)] = 0 ∧
        macwilliamsCoeff 64 3 [(0, 1), (24, 336), (28, 2688), (32, 2142), (36, 2688), (40, 336), (64, 1)] = 0 ∧
        macwilliamsCoeff 64 4 [(0, 1), (24, 336), (28, 2688), (32, 2142), (36, 2688), (40, 336), (64, 1)] = 0 ∧
        macwilliamsCoeff 64 5 [(0, 1), (24, 336), (28, 2688), (32, 2142), (36, 2688), (40, 336), (64, 1)] = 0 ∧
        macwilliamsCoeff 64 6 [(0, 1), (24, 336), (28, 2688), (32, 2142), (36, 2688), (40, 336), (64, 1)] = 20160 ∧
        macwilliamsCoeff 64 0 [(0, 1), (28, 1984), (32, 126), (36, 1984), (64, 1)] = 1 ∧
        macwilliamsCoeff 64 1 [(0, 1), (28, 1984), (32, 126), (36, 1984), (64, 1)] = 0 ∧
        macwilliamsCoeff 64 2 [(0, 1), (28, 1984), (32, 126), (36, 1984), (64, 1)] = 0 ∧
        macwilliamsCoeff 64 3 [(0, 1), (28, 1984), (32, 126), (36, 1984), (64, 1)] = 0 ∧
        macwilliamsCoeff 64 4 [(0, 1), (28, 1984), (32, 126), (36, 1984), (64, 1)] = 0 ∧
        macwilliamsCoeff 64 5 [(0, 1), (28, 1984), (32, 126), (36, 1984), (64, 1)] = 0 ∧
        macwilliamsCoeff 64 6 [(0, 1), (28, 1984), (32, 126), (36, 1984), (64, 1)] = 41664 := by
      decide +kernel
    refine ⟨hmw.1, hmw.2.1, hmw.2.2.1, hmw.2.2.2.1, hmw.2.2.2.2.1, hmw.2.2.2.2.2.1,
      hmw.2.2.2.2.2.2.1, hmw.2.2.2.2.2.2.2.1, hmw.2.2.2.2.2.2.2.2.1,
      hmw.2.2.2.2.2.2.2.2.2.1, hmw.2.2.2.2.2.2.2.2.2.2.1, hmw.2.2.2.2.2.2.2.2.2.2.2.1,
      hmw.2.2.2.2.2.2.2.2.2.2.2.2.1, hmw.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hmw.2.2.2.2.2.2.2.2.2.2.2.2.2.2, ?_⟩
    rw [hmw.2.2.2.2.2.2.2.2.2.2.2.2.2.2, hmw.2.2.2.2.2.2.2.1]
    norm_num
  · -- (4) Exhaustive 2^16 = 65536 enumeration of eBCH[64,16,24]
    dsimp only
    rw [ebch16Gens_eq]
    have hstep_eq : (fun (acc : Hist8) (m : ℕ) =>
        let word := (List.range 16).foldl (fun w j =>
          if ((m >>> j) &&& 1) == 1 then w ^^^ ebch16GensCache.getD j 0 else w) 0
        let (c0, c24, c28, c32, c36, c40, c64, cOth) := acc
        match popcount64 word with
        | 0  => (c0 + 1, c24, c28, c32, c36, c40, c64, cOth)
        | 24 => (c0, c24 + 1, c28, c32, c36, c40, c64, cOth)
        | 28 => (c0, c24, c28 + 1, c32, c36, c40, c64, cOth)
        | 32 => (c0, c24, c28, c32 + 1, c36, c40, c64, cOth)
        | 36 => (c0, c24, c28, c32, c36 + 1, c40, c64, cOth)
        | 40 => (c0, c24, c28, c32, c36, c40 + 1, c64, cOth)
        | 64 => (c0, c24, c28, c32, c36, c40, c64 + 1, cOth)
        | _  => (c0, c24, c28, c32, c36, c40, c64, cOth + 1)) =
        (fun (acc : Hist8) (m : ℕ) => ebchStepFast acc (ebchWord ebch16GensCache 16 0 m)) := by
      funext acc m
      rcases acc with ⟨c0, c24, c28, c32, c36, c40, c64, cOth⟩
      dsimp only [ebchStepFast, ebchWord]
      rw [popcount64_eq_fast]
    rw [hstep_eq, ebch_range_eq_treeSum, ebchTreeSum_succ_eq_pair ebch16GensCache rfl 15 0,
        eqHist8_sound ebch16_tree_hist_eq]
    rfl
  · -- (5) Exact containment eBCH[64,16,24] ⊆ eBCH[64,51,6]
    rw [ebch16Gens_eq, ebch51DualGens_eq]
    decide +kernel
  · -- (6) Explicit Schur-square non-closure witness outside eBCH[64,51,6]
    rw [ebch16Gens_eq, ebch51DualGens_eq]
    refine ⟨4338075844096242492, by decide +kernel, 17085833326260340920, by decide +kernel,
      6004359585257135968, by decide +kernel, by decide +kernel⟩
  · -- (7) Construction C*(eBCH[64,16,24], P_{Z_4}(6), 4 D_64) center-density ratio vs BW_64
    dsimp only
    norm_num

/-! ### Nebe's `Ne_64` 3-Modular Inverse and Exact Integer `A · diag(wt) · Aᵀ = W · G` Certificates -/

private def ne64Inv3Blk0 : List (List ℤ) := [
  [1892],
  [261, 798],
  [-1499, -250, 1880],
  [425, 52, -451, 256],
  [-176, 74, -240, 86, 504],
  [-410, 250, 924, -177, -342, 856],
  [-442, -671, 439, -72, 45, -78, 794],
  [324, 613, 220, -55, -378, 643, -630, 1022]
]

private def ne64Inv3Blk1 : List (List ℤ) := [
  [62, 209, 126, -76, -128, 272, -129, 332, 188],
  [-41, 74, 85, 34, 8, 102, -38, 71, 10, 60],
  [-328, -495, -147, 84, 307, -499, 487, -801, -281, -54, 700],
  [-440, -173, 256, -29, 163, -47, 249, -303, -92, 21, 248, 190],
  [93, 110, -14, 15, -198, 122, -194, 226, 29, 28, -169, -87, 174],
  [768, -193, -964, 220, 83, -637, 17, -359, -156, -104, 282, -98, -43, 658],
  [541, -359, -863, 245, 179, -721, 210, -619, -260, -85, 516, 23, -84, 655, 776],
  [24, 348, 327, -122, -291, 517, -269, 584, 242, 65, -511, -142, 157, -341, -482, 470]
]

private def ne64Inv3Blk2 : List (List ℤ) := [
  [173, 49, -476, 93, 274, -423, -149, -213, -142, -37, 184, 5, -69, 261, 291, -256, 330],
  [-347, 459, 353, -92, 74, 362, -328, 413, 150, 64, -304, -12, 34, -395, -467, 257, -40, 442],
  [-314, -80, 236, -68, 97, 44, 184, -141, 5, -9, 125, 96, -90, -102, -53, -51, -35, 37, 108],
  [-360, -183, 503, -145, -123, 213, 197, 7, 25, 8, -24, 64, -1, -214, -193, 78, -155, 3, 56, 176],
  [-402, 212, 493, -133, 49, 320, -106, 260, 106, 47, -206, 41, -31, -368, -396, 174, -64, 303, 60, 83, 284],
  [473, -356, -504, 183, 20, -380, 312, -422, -137, -39, 325, 14, -63, 427, 513, -269, 58, -409, -25, -76, -311, 460],
  [166, -227, 171, -4, -294, 195, 216, 64, 54, -4, -80, -43, 52, -4, -29, 105, -241, -178, -21, 114, -94, 142, 312],
  [-165, 56, 377, -100, -171, 319, -27, 266, 113, 8, -206, -33, 44, -224, -284, 188, -169, 123, 15, 99, 121, -162, 97, 152]
]

private def ne64Inv3Blk3 : List (List ℤ) := [
  [360, 114, -99, 14, -174, 128, -142, 278, 103, 10, -250, -139, 66, 16, -76, 171, -74, -1, -75, -10, -9, 2, 100, 51, 146],
  [-125, -272, -262, 66, 284, -470, 224, -553, -223, -45, 457, 151, -124, 262, 404, -385, 236, -197, 49, -64, -137, 205, -142, -188, -172, 364],
  [-95, -187, -81, 27, 155, -247, 160, -321, -134, -10, 259, 100, -76, 118, 222, -215, 131, -125, 28, -14, -61, 124, -73, -110, -89, 208, 144],
  [91, -89, -266, 70, 177, -267, 103, -274, -88, -21, 217, 52, -89, 185, 245, -192, 132, -110, 24, -73, -87, 152, -74, -119, -59, 176, 102, 118],
  [362, -10, -159, 37, -197, 54, -23, 134, 62, -8, -132, -113, 71, 100, 39, 107, -98, -106, -67, -8, -100, 107, 154, 26, 117, -115, -69, -35, 142],
  [-291, 82, 357, -52, 42, 196, -24, 123, 26, 41, -82, 52, -17, -237, -225, 69, -37, 172, 38, 62, 171, -175, -50, 71, -26, -58, -18, -51, -76, 126],
  [270, 23, -211, 61, -65, -44, -67, 67, 16, -7, -59, -68, 36, 110, 69, 20, -1, -58, -54, -43, -69, 68, 48, -11, 56, -35, -30, -2, 66, -50, 52],
  [-61, 35, 12, 11, 65, -28, -40, 3, -22, 6, 23, 13, -11, -14, 1, -35, 54, 49, 6, -19, 36, -38, -75, -14, -27, 35, 22, 12, -44, 33, -15, 36]
]

private def ne64Inv3Blk4 : List (List ℤ) := [
  [-305, 235, 241, -72, 72, 157, -214, 204, 42, 26, -139, 15, 21, -230, -264, 96, 31, 265, 16, 11, 191, -280, -149, 67, -39, -66, -48, -66, -105, 119, -48, 45, 198],
  [149, -267, -47, 34, -136, -49, 221, -140, -28, -21, 104, 0, 5, 132, 158, -58, -90, -225, -10, 45, -146, 207, 183, -8, 29, 20, 17, 15, 94, -83, 39, -47, -156, 162],
  [98, -110, -38, 18, -96, -10, 89, -36, -4, -12, 35, -21, 25, 71, 80, -5, -58, -106, -11, 13, -81, 104, 91, 0, 24, -5, -3, 1, 61, -48, 25, -17, -81, 78, 54],
  [176, 86, -204, 47, 28, -70, -90, 34, 10, -8, -21, -49, 7, 86, 60, -7, 50, 2, -21, -65, -36, 25, -36, -31, 22, 2, -9, 21, 17, -31, 21, 7, -9, -18, 0, 36],
  [251, -172, -116, 62, -37, -65, 187, -113, -13, -9, 65, -8, -49, 133, 149, -59, -40, -177, -2, 9, -101, 200, 130, -30, 45, 21, 26, 44, 77, -57, 35, -31, -141, 114, 51, 0, 132],
  [211, 28, -178, 60, -16, -43, -34, 28, 14, -6, -11, -53, 9, 95, 78, -5, 10, -38, -22, -50, -55, 71, 16, -23, 37, -11, -13, 19, 45, -39, 31, -1, -45, 24, 24, 27, 33, 42],
  [-104, 51, -20, -3, 71, -47, -61, -32, -28, -3, 47, 20, -1, -7, 9, -39, 65, 53, 9, -29, 20, -51, -88, -22, -45, 48, 20, 14, -52, 13, -19, 21, 51, -51, -24, 6, -54, -9, 36],
  [77, -9, -33, 32, -13, 6, 21, 0, 2, 5, -1, -7, -2, 24, 25, -1, -19, -26, -6, -8, -20, 41, 33, -1, 15, -9, -5, 4, 22, -8, 10, -5, -27, 21, 12, 3, 27, 12, -12, 12]
]

private def ne64Inv3Blk5 : List (List ℤ) := [
  [23, 56, 33, -13, -44, 58, -68, 102, 24, 13, -85, -31, 36, -43, -63, 66, -15, 38, -21, 8, 25, -45, -1, 19, 30, -51, -23, -29, 13, 14, 4, 4, 21, -18, -3, 3, -15, 0, -3, -3, 18],
  [60, -66, -62, 7, 19, -72, 56, -70, -19, -19, 45, 3, -32, 67, 67, -54, 22, -60, 4, -2, -34, 55, 16, -18, -3, 37, 20, 24, 6, -21, 6, -5, -33, 24, 6, 3, 30, 3, -9, 3, -9, 18],
  [2, 31, 71, -10, -71, 95, -45, 114, 37, 11, -78, -30, 37, -54, -76, 70, -49, 35, -12, 19, 24, -41, 28, 38, 30, -69, -39, -39, 21, 13, 9, -1, 15, 3, 9, -3, -9, 6, -6, 0, 12, -12, 24],
  [175, -69, -167, 39, -10, -106, 41, -76, -25, -10, 40, -15, -6, 120, 122, -45, 19, -106, -25, -22, -80, 110, 38, -42, 20, 37, 24, 33, 40, -52, 27, -15, -72, 51, 24, 9, 51, 18, -18, 9, -6, 15, -9, 36],
  [3, -29, -30, 2, 64, -65, 44, -75, -23, -8, 48, 20, -41, 30, 42, -52, 39, -21, 16, -4, -4, 26, -22, -26, -17, 47, 30, 30, -19, 0, -9, 5, -9, -6, -9, 3, 15, -3, 0, 0, -6, 12, -15, 6, 18],
  [-26, -39, 67, -19, -66, 55, 42, 5, 12, 2, -9, 1, 21, -24, -20, 34, -58, -25, 1, 29, -14, 13, 56, 22, 12, -29, -14, -19, 26, -10, 2, -18, -24, 33, 18, -12, 12, -3, -12, 3, 0, -3, 6, 3, -9, 18],
  [-30, -22, 27, 2, 41, 1, 66, -43, 5, -5, 40, 21, -42, -5, 7, -27, -5, 0, 33, 3, 9, 18, 0, -1, -15, 16, 8, 18, -12, 7, -9, 2, -9, 3, 0, 0, 18, 3, -3, 3, -9, 6, -6, -3, 9, -3, 18],
  [68, -25, -65, 24, 14, -48, 25, -50, -22, 2, 28, 3, -8, 47, 59, -26, 16, -43, -9, -12, -30, 51, 8, -26, 4, 27, 20, 21, 11, -15, 6, -3, -30, 15, 6, 3, 24, 6, -6, 6, -3, 6, -9, 15, 6, 0, 0, 12]
]

private def ne64Inv3Blk6 : List (List ℤ) := [
  [-20, 37, 0, 0, 46, -11, -31, 2, -7, 6, -7, 11, -16, -17, -16, -9, 32, 32, 1, -9, 29, -30, -37, -7, -10, 12, 10, 6, -26, 18, -9, 8, 27, -30, -21, 0, -15, -9, 9, -3, 0, 0, -6, -6, 6, -9, 0, 0, 12],
  [-41, 37, 52, -8, 14, 39, -24, 47, 16, 7, -33, 5, -9, -46, -55, 19, -2, 48, 6, 5, 42, -46, -18, 18, -3, -19, -11, -12, -18, 27, -6, 8, 33, -24, -15, -3, -15, -9, 3, -3, 3, -3, 3, -12, 0, -6, 3, -6, 6, 12],
  [-79, -19, 116, -34, -20, 60, 27, 28, 17, 2, -24, 10, -6, -59, -65, 26, -34, 21, 15, 37, 33, -35, 18, 30, 0, -26, -13, -21, -6, 21, -9, -2, 15, 0, -3, -12, -3, -12, -6, -3, 3, 0, 6, -9, 0, 3, 3, -6, 0, 6, 12],
  [26, -44, -30, 21, 32, -42, 48, -52, -17, -5, 47, 10, -28, 35, 46, -47, 18, -30, 11, -5, -17, 40, 1, -17, -10, 31, 18, 21, -5, -5, 0, 4, -18, 12, 3, 3, 21, 6, -3, 3, -6, 9, -6, 6, 9, -6, 9, 3, 0, 0, 0, 12],
  [-87, -77, 113, -22, -31, 37, 84, -31, -4, -3, 28, 23, -3, -33, -20, -3, -44, -22, 21, 43, -2, 8, 43, 21, -12, -2, 0, -11, 1, 6, -8, -7, -12, 27, 12, -15, 12, -9, -9, 0, -3, 3, 3, -3, 0, 9, 6, -3, -6, 0, 9, 3, 18],
  [6, -59, 40, 2, -37, 14, 49, -11, -10, 3, 9, 1, 10, 0, 10, 0, -24, -37, -3, 23, -18, 29, 39, 5, 8, -4, 5, -6, 16, -3, 3, -4, -24, 27, 15, -6, 21, 0, -12, 3, 3, 3, 3, 6, 0, 6, 0, 3, -6, -3, 3, 3, 9, 12],
  [-128, -30, 82, -30, 9, 5, 35, -45, -15, -3, 38, 31, -1, -34, -15, -12, -5, 9, 18, 22, 13, -22, -12, 4, -30, 22, 12, -2, -23, 11, -17, 3, 15, -6, -3, -12, -18, -15, 9, -6, -3, -3, -3, -9, 0, 3, 0, -3, 0, 0, 3, -3, 6, 0, 12],
  [-93, 18, 47, -18, 30, 7, -11, -7, -3, 0, 8, 23, -8, -36, -33, -6, 8, 36, 12, 4, 29, -42, -28, 8, -25, 10, 2, -4, -30, 18, -13, 6, 33, -24, -15, -6, -27, -15, 12, -6, -3, -3, -3, -12, 0, -3, 0, -6, 6, 6, 3, -3, 0, -6, 6, 12]
]

private def ne64Inv3Blk7 : List (List ℤ) := [
  [40, 12, 24, 3, -21, 51, 12, 41, 27, 6, -35, -15, -3, -19, -30, 33, -33, 6, 6, 8, 6, 5, 29, 15, 23, -37, -19, -9, 19, 2, 3, -6, -12, 9, 6, 3, 18, 9, -12, 6, 3, 0, 6, 0, 0, 3, 6, 0, -3, 0, 3, 3, 3, 3, -6, -6, 12],
  [5, 43, -39, 6, 55, -17, -30, 0, 6, -3, 1, 4, -28, 2, -7, -18, 34, 30, 10, -20, 19, -21, -34, -6, -9, 8, 0, 11, -22, 6, -4, 2, 21, -24, -21, 6, -9, -3, 9, -3, -6, 3, -6, -6, 6, -9, 6, -3, 9, 6, 0, 3, -6, -9, -3, 6, 0, 18],
  [26, -14, -38, 6, 37, -31, 33, -45, -2, -7, 28, 9, -34, 26, 27, -29, 13, -17, 14, -8, -9, 27, 0, -12, -6, 20, 9, 20, -4, -9, -1, -5, -15, 6, -3, 3, 18, 3, -3, 3, -9, 9, -9, 6, 9, -3, 9, 3, 3, 0, 0, 6, 0, -3, -3, 0, 3, 9, 12],
  [44, 9, -32, 19, 20, 1, 14, 2, 15, 4, 1, -2, -20, 8, 6, -4, -2, 0, 9, -10, -1, 19, 4, -5, 7, -6, -2, 11, 4, -3, 5, -2, -12, 6, 0, 6, 18, 9, -6, 3, -3, 3, 0, 3, 3, -3, 9, 0, 0, 3, 0, 6, 0, 0, -6, -3, 6, 6, 6, 12],
  [-71, -34, 103, -33, -43, 42, 24, 15, 1, -1, -13, 4, 16, -41, -37, 22, -28, 1, 3, 35, 13, -21, 20, 21, 0, -14, -3, -20, 1, 12, -8, 0, 6, 6, 6, -12, -6, -9, -3, -3, 6, -3, 6, -6, -3, 6, -3, -3, -3, 0, 6, -3, 9, 6, 6, 0, 0, -9, -6, -6, 12],
  [2, -56, 5, -12, -44, -15, 30, -27, -13, -8, 16, -1, 17, 23, 28, -4, -14, -46, -9, 16, -31, 27, 31, 0, 3, 8, 6, -4, 17, -18, 5, -9, -24, 27, 15, -6, 9, -3, -6, 0, 0, 3, 0, 9, -3, 9, -6, 3, -6, -6, 0, -3, 6, 6, 3, -3, -3, -9, -3, -6, 6, 12],
  [-32, -39, 50, -3, -34, 18, 21, 0, -8, 9, -1, 11, 19, -19, -10, 10, -25, -16, -9, 22, -3, 4, 25, 8, 0, -5, 2, -12, 6, 4, 3, -3, -6, 18, 9, -12, 3, -6, -6, 0, 3, -3, 6, 3, -6, 6, -6, 0, -3, 0, 3, -3, 6, 6, 3, 0, -3, -9, -6, -3, 6, 6, 12],
  [54, -19, 3, 4, -55, 28, 17, 25, 12, 3, -26, -14, 17, 6, 2, 29, -37, -28, -13, 10, -16, 26, 45, 11, 24, -27, -11, -11, 31, -11, 13, -10, -27, 27, 18, -3, 21, 6, -15, 6, 3, 0, 6, 9, -6, 9, -3, 3, -6, -3, 0, -3, 3, 6, -3, -6, 3, -9, -3, 0, 3, 6, 6, 12]
]

private def ne64Inv3Lower : List (List ℤ) :=
  ne64Inv3Blk0 ++ ne64Inv3Blk1 ++ ne64Inv3Blk2 ++ ne64Inv3Blk3 ++
  ne64Inv3Blk4 ++ ne64Inv3Blk5 ++ ne64Inv3Blk6 ++ ne64Inv3Blk7

private def ne64LdltABlk0 : List (List ℤ) := [
  [12],
  [-3, 45],
  [-3, 21, 132],
  [-3, -15, 60, 90],
  [-3, -15, 60, -42, 96],
  [3, -21, -42, -30, 30, 102],
  [-3, 21, -48, 27, 9, -51, 21],
  [-6, 6, -33, -33, 24, -48, 9, 1041]
]

private def ne64LdltABlk1 : List (List ℤ) := [
  [3, -21, 48, 39, 33, 21, 3, -465, 2841],
  [-3, 21, -3, -21, -42, -42, 9, -345, 1134, 3738],
  [6, 6, -33, -33, 24, 0, -9, 408, 1275, -1374, 2340],
  [6, 6, -33, 0, -45, 39, -6, 426, -1011, -702, -600, 150],
  [3, -21, 3, -45, 45, 9, 6, -90, -21, 36, 510, -69, 192],
  [-6, -6, 33, -33, 24, 48, -3, 234, 471, 816, 969, 21, 72, 276],
  [-3, -15, 60, -9, 27, -9, 9, -471, -561, 150, -990, -45, -15, -135, 10749],
  [-3, -15, 60, 24, 3, -33, -9, 177, 423, -1131, 1110, 15, 30, 30, 5094, 25407]
]

private def ne64LdltABlk2 : List (List ℤ) := [
  [-3, 21, 42, 30, -30, -6, 0, -42, 1170, 1647, -30, 66, 12, -60, 2508, 12471, 24636],
  [3, -21, 3, 21, 42, -6, -3, -144, 591, 1422, -414, -72, -54, 114, 3570, -12618, 9135, 21273],
  [6, -6, 33, 0, -45, -9, 0, 294, -903, 1548, -498, -51, 93, -27, 825, 3678, 3837, -10377, 21438],
  [3, -21, -42, 36, 27, 39, -3, 171, -897, 726, -306, 18, 51, 51, 2919, -2856, 6429, 6363, -10710, 2826],
  [3, -21, -42, -30, -15, -27, -3, 66, -54, 1716, 636, -42, 81, 9, 2301, -2406, 10380, -5844, -10233, -1035, 2124],
  [-6, -18, 9, -3, -6, -6, -9, 366, 363, 1407, -315, -9, 12, 120, -3084, -4329, 4167, 7665, -10374, 1140, 978, 3882],
  [-6, -6, -12, -18, 9, -51, -9, -306, 1386, 465, 669, -21, 3, -9, 5151, 11277, 8055, -4179, 294, -582, 408, -1560, 1008],
  [3, 3, -39, 24, 48, -24, -9, -474, 861, 1365, 336, 33, 6, -66, -3810, 7053, -4641, 10317, -7827, 546, -543, 1389, -360, 30]
]

private def ne64LdltABlk3 : List (List ℤ) := [
  [-3, -3, -51, 39, 33, 45, 6, -195, -1260, -681, 9, 27, 39, -69, -2829, -9837, -10656, 5088, 7293, -291, 204, 1344, 117, -15, 27],
  [3, -9, -63, 21, 42, -6, -3, 213, 1056, 219, -324, -36, 48, -96, -5040, 12123, -5859, 9123, 1374, -897, 993, -111, 12, 6, 12, 84],
  [3, -21, 3, 21, 42, -6, -3, -144, 591, -1419, 768, -75, -75, 117, -2655, 3603, -9525, 4437, 7125, 552, -285, -597, 117, 6, -9, -36, 45],
  [-6, -6, -57, -3, -6, 42, -3, 192, -441, 756, -504, 9, 63, -81, -285, 6156, -2862, -4626, -7860, 903, -735, -1875, 465, 12, 3, -42, -21, 42],
  [3, 3, 51, 27, -36, -12, -9, 324, -549, 1347, 81, 9, -12, -96, -5316, -7713, 9009, -2637, 10005, 903, 678, -1218, -288, 3, -12, 42, 21, 18, 24],
  [3, -21, -42, 3, -39, -3, -3, -123, 1047, -1389, 570, 33, 81, 105, -387, 10509, -5802, -4110, 6978, 843, -489, 183, -387, -15, 3, 30, -6, 12, 9, 9],
  [-3, 21, 42, -3, -6, 18, 6, -384, 882, -1512, 1008, -18, -51, -123, -4215, 5052, -8490, -5046, 2325, 1158, 339, -609, -144, 12, 0, -27, 18, 9, -9, 3, 6],
  [6, 18, -9, 36, -18, -18, -9, -432, -309, -282, 366, -33, -6, -6, 2514, 5892, 9048, -5208, -1344, -402, -330, -1362, 462, 0, -6, -15, -18, -9, 9, -3, 3, 3]
]

private def ne64LdltABlk4 : List (List ℤ) := [
  [-5, -17, 11, 0, -15, -3, 4, -4, 161, -1223, -401, -7, -74, -54, 3398, 413, -5351, -1625, 8763, 372, 453, 1329, 276, -2, 4, -23, 20, 15, -8, -4, -2, 0, 4],
  [3, 15, -15, -6, 33, -19, 0, 105, -496, 715, -981, -18, -51, 81, 929, 7881, 8049, 7587, 5193, -1068, 705, -1467, -366, -8, 6, -12, -20, 20, 1, 1, -1, 1, 2, 6],
  [0, -12, 66, 44, -2, 22, -2, 205, -357, -335, -904, 70, -10, -26, 2430, -5909, 12314, 3738, 5082, -192, 222, -1182, -152, -13, 12, -27, -3, 1, -8, 4, -1, -1, 2, -2, 8],
  [2, -10, -20, -8, -31, -27, 3, -206, -904, -209, -365, 62, -66, 10, -3362, 10275, 9759, 4773, -8114, 944, 1028, -224, -343, 0, -5, 25, 9, 7, 7, 3, -3, 1, 2, 2, -2, 10],
  [-2, 22, -1, -40, -5, -1, -4, 95, 80, -1490, -134, -25, -25, -1, -1605, -1162, -6476, 3684, 3859, -712, -943, -455, -353, 2, -11, 13, 3, -21, 0, -4, -2, 0, 2, -2, -1, 5, 4],
  [-5, -5, -55, 0, -45, -9, 0, -182, -135, -445, 445, 74, -7, 85, -563, 10011, -12207, -8265, -2427, 162, -99, -267, 501, 2, -9, 18, 9, -18, -3, -3, -3, -1, -2, 0, -3, -5, 1, 15],
  [-1, 11, -23, 15, -15, -35, 6, -41, 696, 1242, -1095, 30, 60, 0, -4140, -10900, -11012, -3028, 493, 1163, 554, 922, -327, -6, 3, -24, -5, -10, 10, 2, 1, -1, 2, -2, -1, -3, 2, -6, 8],
  [-1, 15, 0, -33, -6, 18, 10, 347, -1041, -380, 16, -4, -3, -91, -1063, 10062, 8397, -1457, -2402, 866, 500, -704, -431, -2, 11, -28, 7, 16, -9, -1, 1, -1, -1, -3, 0, -4, -1, -7, 3, 221]
]

private def ne64LdltABlk5 : List (List ℤ) := [
  [0, -4, -23, -29, 47, 35, -10, -214, 1153, -1706, 1167, 30, -90, 98, -122, -5964, -4260, -5956, -426, -372, 960, -1380, 394, 15, 2, 35, -21, 17, -10, 2, -2, 0, 0, 2, 1, -5, 2, -6, 1, 99, 798],
  [-4, 8, 61, -24, -18, 46, -5, 271, 1324, -511, 133, -43, 49, -123, 5077, -4323, -10347, 6827, 7415, -95, 154, 1910, -189, -7, -11, 7, 14, -3, -11, 1, -1, -1, -1, -3, 0, -4, -1, -7, 3, -19, 396, 184],
  [-3, 21, -3, 12, 9, -11, 4, -417, 1256, -665, 28, -7, 1, -63, -835, 121, -7576, 9240, 2842, -862, -328, 796, -156, 13, -8, 37, 15, 5, 2, -2, -1, -1, -2, 2, -2, 2, -2, -6, -2, -30, 160, 73, 649],
  [-3, 1, 62, -17, -4, 44, 2, 257, 673, 605, 991, -43, 49, -131, 4933, -11245, 2050, 3830, -188, 518, -334, 1402, -239, -11, -1, -4, -16, -18, 4, 4, -1, 1, 1, -3, -3, -5, -1, -3, 3, 57, -83, -52, 4, 3433],
  [-5, -13, -11, 11, -38, 26, 7, -56, 1213, 491, 622, -19, -33, 23, -621, -1635, -8427, 2803, 2684, -452, 346, -490, 18, 9, 2, -34, -3, -14, 7, -1, 1, -1, 1, 3, 3, -3, -1, 5, 2, -34, -187, -13, 323, -1693, 4134],
  [-5, -17, 11, 11, 7, -37, 2, -429, 1392, -1304, 9, 27, 39, 91, 51, 3198, 4704, -2468, 1095, 822, 21, 357, -161, 14, -11, 31, 19, -13, -8, -4, 1, 1, 1, -3, -3, 3, -1, 5, 3, -31, 239, 60, 236, 59, 1833, 117],
  [-1, -1, -2, -25, -35, 33, -9, -432, -1350, 285, 611, -26, 43, 79, 2503, -1753, 361, 6523, -4460, 1367, -565, 307, 369, -15, -1, -10, 2, -4, -3, -3, 0, 0, 1, 3, -3, -1, -2, -6, 0, 36, 250, 6, -50, 1544, -617, 17, 146],
  [1, -11, -22, 0, 45, -47, 9, 96, 994, -757, -237, -9, -13, -33, -65, -9345, 10263, 1869, 2541, -1287, -234, -438, -145, 15, 1, -5, 8, -1, -6, -2, -1, -1, -1, 3, 3, 1, -2, 2, -1, -55, 146, 45, 269, -986, -1656, -20, -44, 3230]
]

private def ne64LdltABlk6 : List (List ℤ) := [
  [-5, -9, -33, 0, 30, -2, -1, 190, 507, -1275, 316, 38, 41, 129, -4555, 1647, 4806, 2810, 4287, 288, -333, 3, -420, 7, -8, 28, -21, 2, 5, -3, 0, 0, 1, 3, 0, 4, 1, 7, -3, 19, 46, 16, 112, 1370, -1717, 37, 34, -1527, 2993],
  [-4, -8, 14, -34, 37, 25, -5, -471, -1255, -1366, 169, 26, 82, -74, -4782, -5632, -8459, -8353, 4772, 1321, 283, -1561, 501, 2, -9, 18, 9, -18, -3, -3, -3, -1, -2, 2, 1, -1, 1, 7, 2, -86, -57, 38, 174, 1039, 1557, 43, -35, 11, -1039, 5451],
  [3, -13, -41, 32, 34, -30, 1, -295, -358, 749, -707, -67, 31, 67, 171, 11355, 5691, 57, -6194, -1204, -904, 1624, 384, -4, 0, 9, 8, 19, 2, -2, 2, 0, 0, -2, -1, 1, 1, 7, 4, 100, -386, -88, -248, 26, -1927, -17, 7, 903, 743, -2717, 3920],
  [-5, 19, 38, -42, 21, 25, -7, -420, 596, 737, -254, 5, 60, -36, -1844, 4717, 2966, 5982, 2328, -282, -822, -1938, -420, 7, 8, -37, 13, 9, 5, 1, -1, -1, 0, -2, -4, 4, -2, 2, -3, -1, 300, -46, 138, -1302, -418, 50, -40, -196, 14, -736, 460, 180],
  [5, -19, -38, -13, 4, 36, 8, 286, 1154, 51, -835, 4, -72, -20, -2752, -2901, 5187, -5251, -6126, -1290, 1050, 858, -425, -13, 9, -12, 8, -16, 9, 1, -1, 1, -2, -2, 2, -2, 2, -2, 0, -8, 190, -38, 10, 470, 288, -38, -62, 470, 1120, 980, -1442, -70, 82],
  [1, -3, -21, 29, -2, 14, -9, -89, 1240, 1527, -1107, 33, 6, 82, 3270, -9721, -8960, -3120, 5763, -738, 765, -447, -179, 5, 3, 0, -14, 18, -4, -4, 1, -1, -1, 1, -4, -4, -2, 6, 0, -36, -250, -6, 50, 1052, -1123, 5, 23, -1267, -717, 495, -339, -73, -41, 7],
  [-1, -9, -3, 1, 17, -35, 6, 435, 1316, 1532, 106, -7, -74, 54, -4962, -1744, -4472, -824, -7369, -944, 385, 1589, 108, -2, 12, 12, 20, 10, 11, 3, 0, 0, -1, 1, -4, 0, 1, 7, -2, 82, 373, 43, 163, 1171, -568, -34, -52, -649, -69, 1062, 462, 70, -37, 0, 119],
  [-3, 13, 41, 12, -21, 47, 8, 244, -105, 1127, 910, -52, 36, -20, 4516, -3671, 10283, 3709, 3506, -791, -101, -1009, -433, -10, 5, 35, 7, 11, 10, -2, -1, -1, -1, 3, -3, -1, 2, 6, -2, 18, 125, 3, 251, 115, -733, -31, -22, 1031, -189, -2036, -742, 42, -33, 2, -49, 80]
]

private def ne64LdltABlk7 : List (List ℤ) := [
  [-3, 13, -49, -35, 5, -15, -4, -241, 1112, -824, -44, -67, -44, -116, 3892, -10974, 4260, -2256, -3033, -753, 120, 1332, -144, 12, 0, 18, 16, 8, -8, 0, 3, 1, 2, 0, 0, -4, 1, 3, 3, -99, -135, 34, -222, 599, 630, -50, -2, -331, 139, 1244, -896, 84, -39, -1, 39, 30, 34],
  [-1, -9, 42, 30, -15, -43, -5, 5, -1329, 249, 101, -35, -45, 119, -1009, 1013, -8552, 1568, -2569, 832, 451, -829, 247, -6, -3, 21, -21, 7, 7, 3, -3, 1, -1, -3, 3, -3, -1, 5, 2, 86, 57, -38, -174, 259, 1006, -26, 19, 1210, -1240, -1085, -1129, 61, -1, 1, 42, -37, 7, 399],
  [3, -21, 48, 39, 33, -27, 9, -240, 1332, -660, 618, -18, 74, 2, 4498, -12598, -2546, -8402, 7733, -287, 376, -688, -83, 4, 7, -14, 21, 18, 3, 3, 3, 1, 0, 2, -2, 2, -2, -6, -2, -90, 259, -14, 178, -1369, -1394, 8, -43, -1605, -1385, 1407, -435, -85, -20, 0, -21, -7, -7, -161, 28],
  [-2, 10, 65, -29, -28, -20, -3, 472, -1301, -746, 1061, 37, 84, -96, 2780, 4446, 9225, 811, -7764, -1110, 312, 1056, -324, 6, 12, 39, 2, 1, -1, 3, 3, -1, 1, -3, 3, -3, -1, -3, 0, 108, -134, 17, 73, -1112, -1032, -14, -56, 806, 1096, -2034, 501, -17, -31, -2, -10, 25, -15, -5, -14, 6],
  [-1, -1, 43, -29, 47, 19, -8, 218, -967, 1793, 1000, 62, -41, -65, -181, -11139, -3117, 2709, 3444, -12, -516, 1140, -438, -2, -10, 17, -16, 17, -3, 1, 2, 0, 0, -2, -1, 5, -2, -2, 2, 58, -383, -6, -134, 841, -405, 17, -13, 1462, -1258, -1849, -1718, 18, -27, -2, -55, -24, -16, 108, 6, 2, 8],
  [0, 20, -20, 3, -39, -35, 1, -330, -424, 1268, 104, -26, -82, 46, -138, -2752, 3277, 3799, -6274, -1313, 61, -1087, 135, -6, -3, -39, -9, 3, -3, 1, -1, -1, 1, -1, -2, -2, 1, 7, -4, 76, -37, -36, 116, -1687, -800, -24, 63, -487, 1073, 1313, 1105, 83, -35, -2, -6, 32, 12, 106, -11, 3, -3, 3],
  [4, 20, 10, -29, -13, 47, 1, -232, -378, 648, -165, -66, -37, 95, 5367, -7004, 10322, -7074, 9971, 946, -299, 1289, 53, 9, -5, -29, 10, -15, 8, -4, -2, 0, 1, -3, 0, 4, -1, 1, 3, -47, 177, 50, -294, -1487, 1806, -2, 73, -292, -902, -41, -952, 28, -13, -2, 13, -24, 16, 28, 10, 0, -3, -1, 2],
  [-2, -14, 17, -35, 35, -9, -8, -335, 1252, 1777, -888, -12, -9, -17, -4469, -10243, 346, 3090, 4588, -478, -772, 328, 17, -2, 11, 32, -5, 20, 1, 1, -1, 1, 1, 1, -4, -4, -2, -2, 3, -59, 20, -74, -58, -1428, 206, -50, -35, -135, 125, -1013, 11, 81, 9, 1, 32, 5, -15, 165, 6, -2, 1, -1, -1, 1]
]

private def ne64LdltALower : List (List ℤ) :=
  ne64LdltABlk0 ++ ne64LdltABlk1 ++ ne64LdltABlk2 ++ ne64LdltABlk3 ++
  ne64LdltABlk4 ++ ne64LdltABlk5 ++ ne64LdltABlk6 ++ ne64LdltABlk7

private def ne64LdltW : ℤ := 94408356588128574414711564769202355421163001300086400

private def ne64LdltWtBlk0 : List ℤ := [
  7867363049010714534559297064100196285096916775007200, 524490869934047635637286470940013085673127785000480, 47680988175822512330662406449092098697557071363680, 95361976351645024661324812898184197395114142727360, 65561358741755954454660808867501635709140973125060, 57848257713314077459994831353677913861006740992700, 1123909007001530647794185294871456612156702396429600, 381050688930846125714251668035754064131785860800, 47882821523517094994715890703542485355525361600, 26669886145522362701711740086884819291119262400, 64759954307204301226976968877640830432538311520, 16138180613355311865762660644308094943788547230784, 9834203811263393168199121330125245356371145968759, 4275740787505823116608313621793584937552672160330, 2983352489189103486330109978923796356093128775, 518537591697527492251496267443125308320827200
]

private def ne64LdltWtBlk1 : List ℤ := [
  452489086958655870613032422369390642891749600, 540421672183451779470000223529314533161786400, 621038731034215786874844925220085494867700800, 28049590074927542323117995953730103465648830400, 47185115507399297891007815227249368965519430800, 11449865741362735346040536307075967430581994800, 144759016872943154017798209025174731086643791400, 224781801400306129558837058974291322431340479285920, 218537862472519848182202696225005452363803243750200, 24975755711145125506537450997143480270148942142880, 74927267133435376519612352991430440810446826428640, 74927267133435376519612352991430440810446826428640, 187318167833588441299030882478576102026117066071600, 1311227174835119089093216177350032714182819462501200, 2622454349670238178186432354700065428365638925002400, 7867363049010714534559297064100196285096916775007200
]

private def ne64LdltWtBlk2 : List ℤ := [
  23602089147032143603677891192300588855290750325021600, 7867363049010714534559297064100196285096916775007200, 3933681524505357267279648532050098142548458387503600, 2360208914703214360367789119230058885529075032502160, 11801044573516071801838945596150294427645375162510800, 786736304901071453455929706410019628509691677500720, 2360208914703214360367789119230058885529075032502160, 3559892782357789382153528083303256237600414830320, 267661111455472885876205119045357611849655250400, 3857811236847359202954869433197219492528726761200, 263527937596660900869541671605151614024818006800, 10593316454511856778327046513693831265780624800, 6652213235586061973037497036659212860659531200, 7612349345922316917812575775617025916881390203200, 5526774182655928721151596111064416076639913435200, 10266453590072932608950333333246593331219653440
]

private def ne64LdltWtBlk3 : List ℤ := [
  9765650975923033457294219512112613168721133760, 2893327155772463590814559624300471522194942400, 4418228661850501799646927018128220033637480920, 2675973826194120589986155463979658600373100943880, 12792460242293844771641133437561294772515311829280, 1348690808401836777353022353845747934588042875715520, 4837484965573302644738243736892926594648647330400, 9916844179425270421713399660630499519029727027320, 49584220897126352108566998303152497595148635136600, 347959444892114751639066654758964895404551825520, 59153105631659507778641331309024032218773810338400, 1123909007001530647794185294871456612156702396429600, 561954503500765323897092647435728306078351198214800, 3933681524505357267279648532050098142548458387503600, 7867363049010714534559297064100196285096916775007200, 23602089147032143603677891192300588855290750325021600
]

private def ne64LdltWt : List ℤ :=
  ne64LdltWtBlk0 ++ ne64LdltWtBlk1 ++ ne64LdltWtBlk2 ++ ne64LdltWtBlk3

private def listDot : List ℤ → List ℤ → ℤ
  | x :: xs, y :: ys => x * y + listDot xs ys
  | _, _ => 0

private lemma listDot_eq_sum : ∀ (n : ℕ) (l1 l2 : List ℤ),
    l1.length = n → l2.length = n →
    listDot l1 l2 = ∑ k : Fin n, l1.getD k.val 0 * l2.getD k.val 0
  | 0, [], [], _, _ => by simp [listDot]
  | 0, _ :: _, _, h1, _ => by simp at h1
  | 0, _, _ :: _, _, h2 => by simp at h2
  | n + 1, [], _, h1, _ => by simp at h1
  | n + 1, _, [], _, h2 => by simp at h2
  | n + 1, x :: xs, y :: ys, h1, h2 => by
    rw [Fin.sum_univ_succ]
    simp only [listDot, Fin.val_zero, List.getD_cons_zero, Fin.val_succ, List.getD_cons_succ]
    rw [listDot_eq_sum n xs ys (by simpa using h1) (by simpa using h2)]

private def listWeightedDot : List ℤ → List ℤ → List ℤ → ℤ
  | a :: as, w :: ws, b :: bs => a * w * b + listWeightedDot as ws bs
  | _, _, _ => 0

private lemma listWeightedDot_eq_sum : ∀ (n : ℕ) (la lw lb : List ℤ),
    la.length ≤ n → lb.length ≤ n → lw.length = n →
    listWeightedDot la lw lb = ∑ k : Fin n, la.getD k.val 0 * lw.getD k.val 0 * lb.getD k.val 0
  | 0, la, _, _, ha, _, _ => by
    have hnil : la = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst hnil; simp [listWeightedDot]
  | n + 1, [], _, _, _, _, _ => by simp [listWeightedDot]
  | n + 1, _ :: _, _, [], _, _, _ => by simp [listWeightedDot]
  | n + 1, _ :: _, [], _ :: _, _, _, hw => by simp at hw
  | n + 1, a :: as, w :: ws, b :: bs, ha, hb, hw => by
    rw [Fin.sum_univ_succ]
    simp only [listWeightedDot, Fin.val_zero, List.getD_cons_zero, Fin.val_succ, List.getD_cons_succ]
    rw [listWeightedDot_eq_sum n as ws bs (by simpa using ha) (by simpa using hb) (by simpa using hw)]

private def listAllIdx {α : Type*} (P : ℕ → α → Bool) : ℕ → List α → Bool
  | _, [] => true
  | idx, x :: xs => P idx x && listAllIdx P (idx + 1) xs

private lemma listAllIdx_getD {α : Type*} (d : α) (P : ℕ → α → Bool) :
    ∀ (start : ℕ) (xs : List α), listAllIdx P start xs = true →
      ∀ (k : ℕ), k < xs.length → P (start + k) (xs.getD k d) = true
  | _, [], _, _, hk => absurd hk (Nat.not_lt_zero _)
  | start, x :: xs, h, 0, _ => by
    simpa [listAllIdx] using (Bool.and_eq_true_iff.mp h).1
  | start, x :: xs, h, k + 1, hk => by
    have hrec := listAllIdx_getD d P (start + 1) xs (Bool.and_eq_true_iff.mp h).2 k (by simpa using hk)
    simpa only [List.getD_cons_succ, show start + 1 + k = start + (k + 1) from by omega] using hrec

private def symRow64 (L : List (List ℤ)) (i : ℕ) : List ℤ :=
  (List.range 64).map (fun j => symLowerGet L i j)

private def symRows64 (L : List (List ℤ)) : List (List ℤ) :=
  (List.range 64).map (symRow64 L)

private lemma symRow64_length (L : List (List ℤ)) (i : ℕ) : (symRow64 L i).length = 64 := by
  simp [symRow64]

private lemma symRow64_getD (L : List (List ℤ)) (i : ℕ) (j : ℕ) (hj : j < 64) :
    (symRow64 L i).getD j 0 = symLowerGet L i j := by
  simp [symRow64, List.getD_eq_getElem?_getD, hj]

private lemma symRows64_length (L : List (List ℤ)) : (symRows64 L).length = 64 := by
  simp [symRows64]

private lemma symRows64_getD (L : List (List ℤ)) (i : ℕ) (hi : i < 64) :
    (symRows64 L).getD i [] = symRow64 L i := by
  simp [symRows64, List.getD_eq_getElem?_getD, hi]

private def ne64Inv3Mat : Matrix (Fin 64) (Fin 64) ℤ :=
  Matrix.of fun i j => symLowerGet ne64Inv3Lower i.val j.val

private def ne64LdltAMat : Matrix (Fin 64) (Fin 64) ℤ :=
  Matrix.of fun i j => (ne64LdltALower.getD i.val []).getD j.val 0

private def ne64LdltWtFn (k : Fin 64) : ℤ :=
  ne64LdltWt.getD k.val 0

private def ne64CheckProd3I : Bool :=
  let rowsG := symRows64 ne64GramLower
  let rowsInv := symRows64 ne64Inv3Lower
  listAllIdx (fun i rG =>
    listAllIdx (fun j rInv =>
      listDot rG rInv == (if i == j then (3 : ℤ) else 0)) 0 rowsInv) 0 rowsG

private def ne64CheckLdlt : Bool :=
  (ne64LdltALower.length == 64) &&
  (ne64LdltWt.length == 64) &&
  listAllIdx (fun i row => row.length == i + 1) 0 ne64LdltALower &&
  listAllIdx (fun i rA =>
    listAllIdx (fun j rB =>
      if j ≤ i then
        listWeightedDot rA ne64LdltWt rB == ne64LdltW * symLowerGet ne64GramLower i j
      else true) 0 ne64LdltALower) 0 ne64LdltALower

private lemma ne64CheckProd3I_eq_true : ne64CheckProd3I = true := by decide +kernel
private lemma ne64CheckLdlt_eq_true : ne64CheckLdlt = true := by decide +kernel

private lemma ne64_gram_inv3_mul :
    ne64GramMat * ne64Inv3Mat = (3 : ℤ) • (1 : Matrix (Fin 64) (Fin 64) ℤ) := by
  have hchk := ne64CheckProd3I_eq_true
  unfold ne64CheckProd3I at hchk
  ext i j
  rw [Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul]
  have hrow := listAllIdx_getD [] _ 0 (symRows64 ne64GramLower) hchk i.val
    (by rw [symRows64_length]; exact i.isLt)
  simp only [Nat.zero_add, symRows64_getD _ i.val i.isLt] at hrow
  have hcell := listAllIdx_getD [] _ 0 (symRows64 ne64Inv3Lower) hrow j.val
    (by rw [symRows64_length]; exact j.isLt)
  simp only [Nat.zero_add, symRows64_getD _ j.val j.isLt, beq_iff_eq] at hcell
  rw [listDot_eq_sum 64 _ _ (symRow64_length _ _) (symRow64_length _ _)] at hcell
  have hsum : ∑ k : Fin 64, ne64GramMat i k * ne64Inv3Mat k j =
      ∑ k : Fin 64, (symRow64 ne64GramLower i.val).getD k.val 0 *
        (symRow64 ne64Inv3Lower j.val).getD k.val 0 := by
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [symRow64_getD _ _ _ k.isLt, symRow64_getD _ _ _ k.isLt]
    simp only [ne64GramMat, ne64Inv3Mat, Matrix.of_apply, symLowerGet]
    by_cases hkj : j.val ≤ k.val
    · by_cases hjk : k.val ≤ j.val
      · have heq : k.val = j.val := by omega
        simp [heq]
      · simp [hkj, hjk]
    · have hjk : k.val ≤ j.val := by omega
      simp [hkj, hjk]
  rw [hsum, hcell]
  by_cases hij : i = j
  · subst hij; simp
  · have hne : i.val ≠ j.val := fun h => hij (Fin.ext h)
    simp [Matrix.one_apply_ne hij, hne]

private lemma ne64_ldlt_facts :
    ne64LdltAMat.IsLowerTriangular ∧
    (ne64LdltAMat * Matrix.diagonal ne64LdltWtFn * ne64LdltAMatᵀ = ne64LdltW • ne64GramMat) := by
  have hchk := ne64CheckLdlt_eq_true
  unfold ne64CheckLdlt at hchk
  have h1 := Bool.and_eq_true_iff.mp hchk
  have h2 := Bool.and_eq_true_iff.mp h1.1
  have h3 := Bool.and_eq_true_iff.mp h2.1
  have hlenA : ne64LdltALower.length = 64 := by simpa using h3.1
  have hlenW : ne64LdltWt.length = 64 := by simpa using h3.2
  have hrowLen : ∀ i : ℕ, i < 64 → (ne64LdltALower.getD i []).length = i + 1 := by
    intro i hi
    have h := listAllIdx_getD [] _ 0 ne64LdltALower h2.2 i (by omega)
    simpa [Nat.zero_add] using h
  have hlower : ne64LdltAMat.IsLowerTriangular := by
    intro i j hij
    have hij' : i.val < j.val := hij
    have hge : (ne64LdltALower.getD i.val []).length ≤ j.val := by
      rw [hrowLen i.val i.isLt]; omega
    change (ne64LdltALower.getD i.val []).getD j.val 0 = 0
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none hge]
    rfl
  refine ⟨hlower, ?_⟩
  have hsym : ∀ i j : Fin 64, j.val ≤ i.val →
      ∑ k : Fin 64, ne64LdltAMat i k * ne64LdltWtFn k * ne64LdltAMat j k =
        ne64LdltW * ne64GramMat i j := by
    intro i j hji
    have hr := listAllIdx_getD [] _ 0 ne64LdltALower h1.2 i.val (by omega)
    simp only [Nat.zero_add] at hr
    have hc := listAllIdx_getD [] _ 0 ne64LdltALower hr j.val (by omega)
    simp only [Nat.zero_add, hji, ↓reduceIte, beq_iff_eq] at hc
    rw [listWeightedDot_eq_sum 64 _ _ _ (by rw [hrowLen i.val i.isLt]; omega)
      (by rw [hrowLen j.val j.isLt]; omega) hlenW] at hc
    simpa [ne64LdltAMat, ne64LdltWtFn, ne64GramMat] using hc
  ext i j
  rw [Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, Matrix.transpose_apply, Matrix.smul_apply, smul_eq_mul]
  by_cases hji : j.val ≤ i.val
  · exact hsym i j hji
  · have hij : i.val ≤ j.val := by omega
    have hswap := hsym j i hij
    have hcomm : ∑ k : Fin 64, ne64LdltAMat i k * ne64LdltWtFn k * ne64LdltAMat j k =
        ∑ k : Fin 64, ne64LdltAMat j k * ne64LdltWtFn k * ne64LdltAMat i k := by
      refine Finset.sum_congr rfl fun k _ => by ring
    have hgsym : ne64GramMat j i = ne64GramMat i j := by
      simp only [ne64GramMat, Matrix.of_apply, symLowerGet]
      simp [hij, hji]
    rw [hcomm, hswap, hgsym]

private lemma ne64_det_identities :
    0 < ne64LdltW ∧
    (∀ k : Fin 64, 0 < ne64LdltWtFn k) ∧
    (∀ i : Fin 64, 0 < ne64LdltAMat i i) ∧
    (∏ i : Fin 64, ne64LdltAMat i i) ^ 2 * (∏ k : Fin 64, ne64LdltWtFn k) =
      ne64LdltW ^ 64 * (3 : ℤ) ^ 32 ∧
    (∏ i : Fin 32, ne64LdltAMat (Fin.castAdd 32 i) (Fin.castAdd 32 i)) ^ 2 *
      (∏ k : Fin 32, ne64LdltWtFn (Fin.castAdd 32 k)) =
      (3 * ne64LdltW) ^ 32 := by
  decide +kernel

theorem ne64_gram_3elementary_level3_spd_det_and_tl32 :
    ne64GramMatᵀ = ne64GramMat ∧
    (∀ i : Fin 64, 2 ∣ ne64GramMat i i ∧ 12 ≤ ne64GramMat i i ∧ ne64GramMat i i ≤ 18) ∧
    (∃ i : Fin 64, ne64GramMat i i = 12) ∧
    (∀ x : Fin 64 → ℚ, x ≠ 0 →
      0 < ∑ i : Fin 64, ∑ j : Fin 64, x i * (ne64GramMat i j : ℚ) * x j) ∧
    Matrix.det ne64GramMat = (3 : ℤ) ^ 32 ∧
    (∃ G3 : Matrix (Fin 64) (Fin 64) ℤ,
      G3ᵀ = G3 ∧
      (∀ i : Fin 64, 2 ∣ G3 i i) ∧
      ne64GramMat * G3 = (3 : ℤ) • (1 : Matrix (Fin 64) (Fin 64) ℤ)) ∧
    (∀ i j : Fin 32, 3 ∣ ne64GramMat (Fin.castAdd 32 i) (Fin.castAdd 32 j)) ∧
    Matrix.det ne64TopLeft32 = 1 := by
  have hldlt := ne64_ldlt_facts
  have hdet := ne64_det_identities
  have h3div : ∀ i j : Fin 32, 3 ∣ ne64GramMat (Fin.castAdd 32 i) (Fin.castAdd 32 j) := by
    decide +kernel
  refine ⟨?_, by decide +kernel, ⟨⟨0, by omega⟩, by decide +kernel⟩, ?_, ?_, ?_, h3div, ?_⟩
  · -- (1) Symmetry
    ext i j
    simp only [Matrix.transpose_apply, ne64GramMat, Matrix.of_apply, symLowerGet]
    by_cases h1 : i.val ≤ j.val
    · by_cases h2 : j.val ≤ i.val
      · have heq : i.val = j.val := by omega
        simp [heq]
      · simp [h1, h2]
    · have h2 : j.val ≤ i.val := by omega
      simp [h1, h2]
  · -- (4) Strict positive definiteness via `W * x^T G x = ∑_k wt_k (A^T x)_k^2`
    intro x hx
    have hW_pos : (0 : ℚ) < (ne64LdltW : ℚ) := by exact_mod_cast hdet.1
    have hfac_entry : ∀ i j : Fin 64,
        (ne64LdltW : ℚ) * (ne64GramMat i j : ℚ) =
          ∑ k : Fin 64, (ne64LdltAMat i k : ℚ) * (ne64LdltWtFn k : ℚ) * (ne64LdltAMat j k : ℚ) := by
      intro i j
      have hZ := congr_fun (congr_fun hldlt.2 i) j
      rw [Matrix.mul_apply] at hZ
      simp only [Matrix.mul_diagonal, Matrix.transpose_apply,
        Matrix.smul_apply, smul_eq_mul] at hZ
      have hQ : ((ne64LdltW * ne64GramMat i j : ℤ) : ℚ) =
          ((∑ k : Fin 64, ne64LdltAMat i k * ne64LdltWtFn k * ne64LdltAMat j k : ℤ) : ℚ) := by
        exact_mod_cast hZ.symm
      simpa only [Int.cast_mul, Int.cast_sum] using hQ
    have hquad_eq : (ne64LdltW : ℚ) * (∑ i : Fin 64, ∑ j : Fin 64, x i * (ne64GramMat i j : ℚ) * x j) =
        ∑ k : Fin 64, (ne64LdltWtFn k : ℚ) * (∑ i : Fin 64, (ne64LdltAMat i k : ℚ) * x i) ^ 2 := by
      rw [Finset.mul_sum]
      calc
        ∑ i : Fin 64, (ne64LdltW : ℚ) * ∑ j : Fin 64, x i * (ne64GramMat i j : ℚ) * x j
            = ∑ i : Fin 64, ∑ j : Fin 64, x i * ((ne64LdltW : ℚ) * (ne64GramMat i j : ℚ)) * x j := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun j _ => by ring
        _ = ∑ i : Fin 64, ∑ j : Fin 64, ∑ k : Fin 64,
              (ne64LdltWtFn k : ℚ) * ((ne64LdltAMat i k : ℚ) * x i) * ((ne64LdltAMat j k : ℚ) * x j) := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
              rw [hfac_entry i j, Finset.mul_sum, Finset.sum_mul]
              refine Finset.sum_congr rfl fun k _ => by ring
        _ = ∑ i : Fin 64, ∑ k : Fin 64, ∑ j : Fin 64,
              (ne64LdltWtFn k : ℚ) * ((ne64LdltAMat i k : ℚ) * x i) * ((ne64LdltAMat j k : ℚ) * x j) :=
              Finset.sum_congr rfl fun _ _ => Finset.sum_comm
        _ = ∑ k : Fin 64, ∑ i : Fin 64, ∑ j : Fin 64,
              (ne64LdltWtFn k : ℚ) * ((ne64LdltAMat i k : ℚ) * x i) * ((ne64LdltAMat j k : ℚ) * x j) :=
              Finset.sum_comm
        _ = ∑ k : Fin 64, (ne64LdltWtFn k : ℚ) * (∑ i : Fin 64, (ne64LdltAMat i k : ℚ) * x i) ^ 2 := by
              refine Finset.sum_congr rfl fun k _ => ?_
              rw [sq, Finset.sum_mul]
              simp_rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    have hterm_nn : ∀ k : Fin 64,
        0 ≤ (ne64LdltWtFn k : ℚ) * (∑ i : Fin 64, (ne64LdltAMat i k : ℚ) * x i) ^ 2 := fun k =>
      mul_nonneg (by exact_mod_cast le_of_lt (hdet.2.1 k)) (sq_nonneg _)
    have hex_nz : ∃ k : Fin 64, ∑ i : Fin 64, (ne64LdltAMat i k : ℚ) * x i ≠ 0 := by
      by_contra hall
      push Not at hall
      -- Downward induction on `d = 63 - k` proves `x k = 0` for all `k`
      have hzero : ∀ d : ℕ, ∀ k : Fin 64, 63 - k.val ≤ d → x k = 0 := by
        intro d
        induction d with
        | zero =>
          intro k hk
          have hklt : k.val < 64 := k.isLt
          have hsum := hall k
          rw [Finset.sum_eq_single k] at hsum
          · have hAkk : (ne64LdltAMat k k : ℚ) ≠ 0 := by
              exact_mod_cast ne_of_gt (hdet.2.2.1 k)
            exact (mul_eq_zero.mp hsum).resolve_left hAkk
          · intro i _ hik
            have hilt : i < k := by
              have : i.val < 64 := i.isLt
              have : i.val ≠ k.val := fun h => hik (Fin.ext h)
              change i.val < k.val; omega
            rw [hldlt.1 hilt]; simp
          · intro hk'; exact absurd (Finset.mem_univ k) hk'
        | succ d ih =>
          intro k hk
          have hsum := hall k
          rw [Finset.sum_eq_single k] at hsum
          · have hAkk : (ne64LdltAMat k k : ℚ) ≠ 0 := by
              exact_mod_cast ne_of_gt (hdet.2.2.1 k)
            exact (mul_eq_zero.mp hsum).resolve_left hAkk
          · intro i _ hik
            by_cases hilt : i.val < k.val
            · rw [hldlt.1 hilt]; simp
            · have higt : k.val < i.val := by
                have : i.val ≠ k.val := fun h => hik (Fin.ext h); omega
              rw [ih i (by omega), mul_zero]
          · intro hk'; exact absurd (Finset.mem_univ k) hk'
      exact hx (funext fun k => hzero 63 k (by omega))
    obtain ⟨k0, hk0⟩ := hex_nz
    have hk0_pos : 0 < (ne64LdltWtFn k0 : ℚ) * (∑ i : Fin 64, (ne64LdltAMat i k0 : ℚ) * x i) ^ 2 :=
      mul_pos (by exact_mod_cast hdet.2.1 k0) (sq_pos_of_ne_zero hk0)
    have hrhs_pos : 0 < ∑ k : Fin 64, (ne64LdltWtFn k : ℚ) * (∑ i : Fin 64, (ne64LdltAMat i k : ℚ) * x i) ^ 2 :=
      Finset.sum_pos' (fun k _ => hterm_nn k) ⟨k0, Finset.mem_univ k0, hk0_pos⟩
    have hmul_pos : 0 < (ne64LdltW : ℚ) * (∑ i : Fin 64, ∑ j : Fin 64, x i * (ne64GramMat i j : ℚ) * x j) := by
      rw [hquad_eq]; exact hrhs_pos
    exact pos_of_mul_pos_right hmul_pos (le_of_lt hW_pos)
  · -- (5) `Matrix.det ne64GramMat = 3 ^ 32`
    have hdet_eq := congr_arg Matrix.det hldlt.2
    rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, Matrix.det_diagonal,
        Matrix.det_of_isLowerTriangular ne64LdltAMat hldlt.1,
        Matrix.det_smul, Fintype.card_fin] at hdet_eq
    have hLHS : (∏ i : Fin 64, ne64LdltAMat i i) * (∏ k : Fin 64, ne64LdltWtFn k) *
        (∏ i : Fin 64, ne64LdltAMat i i) =
        (∏ i : Fin 64, ne64LdltAMat i i) ^ 2 * (∏ k : Fin 64, ne64LdltWtFn k) := by ring
    rw [hLHS, hdet.2.2.2.1] at hdet_eq
    have hWne : ne64LdltW ^ 64 ≠ 0 := pow_ne_zero 64 (ne_of_gt hdet.1)
    exact mul_left_cancel₀ hWne hdet_eq.symm
  · -- (6) 3-modular inverse `G3`
    refine ⟨ne64Inv3Mat, ?_, by decide +kernel, ne64_gram_inv3_mul⟩
    ext i j
    simp only [Matrix.transpose_apply, ne64Inv3Mat, Matrix.of_apply, symLowerGet]
    by_cases h1 : i.val ≤ j.val
    · by_cases h2 : j.val ≤ i.val
      · have heq : i.val = j.val := by omega
        simp [heq]
      · simp [h1, h2]
    · have h2 : j.val ≤ i.val := by omega
      simp [h1, h2]
  · -- (8) Top-left `32 × 32` block `TL / 3` has `det = 1`
    let A32 : Matrix (Fin 32) (Fin 32) ℤ :=
      Matrix.of fun i j => ne64LdltAMat (Fin.castAdd 32 i) (Fin.castAdd 32 j)
    let wt32 : Fin 32 → ℤ := fun k => ne64LdltWtFn (Fin.castAdd 32 k)
    have hA32_low : A32.IsLowerTriangular := fun i j hij =>
      hldlt.1 (show (Fin.castAdd 32 i : Fin 64) < Fin.castAdd 32 j from hij)
    have hblock : A32 * Matrix.diagonal wt32 * A32ᵀ = (3 * ne64LdltW) • ne64TopLeft32 := by
      ext i j
      rw [Matrix.mul_apply]
      simp only [Matrix.mul_diagonal, Matrix.transpose_apply,
        Matrix.smul_apply, smul_eq_mul, A32, wt32, Matrix.of_apply]
      have hfull := congr_fun (congr_fun hldlt.2 (Fin.castAdd 32 i)) (Fin.castAdd 32 j)
      rw [Matrix.mul_apply] at hfull
      simp only [Matrix.mul_diagonal, Matrix.transpose_apply,
        Matrix.smul_apply, smul_eq_mul] at hfull
      have hsplit : ∑ k : Fin 64,
            ne64LdltAMat (Fin.castAdd 32 i) k * ne64LdltWtFn k * ne64LdltAMat (Fin.castAdd 32 j) k =
          ∑ k : Fin 32,
            ne64LdltAMat (Fin.castAdd 32 i) (Fin.castAdd 32 k) * ne64LdltWtFn (Fin.castAdd 32 k) *
              ne64LdltAMat (Fin.castAdd 32 j) (Fin.castAdd 32 k) := by
        rw [Fin.sum_univ_add (a := 32) (b := 32)]
        have hhi : ∑ k : Fin 32,
              ne64LdltAMat (Fin.castAdd 32 i) (Fin.natAdd 32 k) * ne64LdltWtFn (Fin.natAdd 32 k) *
                ne64LdltAMat (Fin.castAdd 32 j) (Fin.natAdd 32 k) = 0 := by
          refine Finset.sum_eq_zero fun k _ => ?_
          have hlt : (Fin.castAdd 32 i : Fin 64) < Fin.natAdd 32 k := by
            change i.val < 32 + k.val; omega
          have h0 : ne64LdltAMat (Fin.castAdd 32 i) (Fin.natAdd 32 k) = 0 := hldlt.1 hlt
          rw [h0]; simp
        rw [hhi, add_zero]
      rw [← hsplit, hfull]
      have hdvd := h3div i j
      rcases hdvd with ⟨q, hq⟩
      have htl : ne64TopLeft32 i j = q := by
        simp only [ne64TopLeft32, Matrix.of_apply, hq]
        exact Int.mul_ediv_cancel_left q (by omega)
      rw [hq, htl]; ring
    have hdet32 := congr_arg Matrix.det hblock
    rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, Matrix.det_diagonal,
        Matrix.det_of_isLowerTriangular A32 hA32_low,
        Matrix.det_smul, Fintype.card_fin] at hdet32
    have hLHS : (∏ i : Fin 32, A32 i i) * (∏ k : Fin 32, wt32 k) * (∏ i : Fin 32, A32 i i) =
        (∏ i : Fin 32, ne64LdltAMat (Fin.castAdd 32 i) (Fin.castAdd 32 i)) ^ 2 *
          (∏ k : Fin 32, ne64LdltWtFn (Fin.castAdd 32 k)) := by
      dsimp only [A32, wt32]; simp only [Matrix.of_apply]; ring
    rw [hLHS, hdet.2.2.2.2] at hdet32
    have hWne : (3 * ne64LdltW) ^ 32 ≠ 0 := pow_ne_zero 32 (by omega)
    have h1 : (3 * ne64LdltW) ^ 32 * 1 = (3 * ne64LdltW) ^ 32 * Matrix.det ne64TopLeft32 := by
      simpa [mul_one] using hdet32
    exact (mul_left_cancel₀ hWne h1).symm
