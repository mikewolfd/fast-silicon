/-
  BW16Half2NatBridgeKron.lean
  ===========================
  Stage 3 of the pure-`Init` soundness bridge:
  Proves that the `16 × 1` dense Kronecker `Rᵀ R` product (`buildA16` + `extractQ16`)
  extracts the exact same `BR_MASK`-bounded inner-product words as the reference `2 × 2`
  Kronecker `Rᵀ R` product (`a2 * b2`) for every valid `packAllRCols` output.
-/
import BW16Half2NatBridge

namespace BW16Half2

/-! ### 1. `IsRPoly`: Degree `< L` Base-`BR_MASK` Polynomials with Digits `< 2^18` -/

def IsRPoly (L x : Nat) : Prop :=
  ∃ c : Nat → Nat, (∀ k, k < L → c k < P18_1) ∧ x = polyVal BR_MASK L c

theorem isRPoly_zero : IsRPoly 0 0 :=
  ⟨fun _ => 0, fun _ h => absurd h (Nat.not_lt_zero _), rfl⟩

theorem isRPoly_concat {L1 L2 x y : Nat} (hx : IsRPoly L1 x) (hy : IsRPoly L2 y) :
    IsRPoly (L1 + L2) (x + y * BR_MASK ^ L1) := by
  rcases hx with ⟨cx, hcx, rfl⟩
  rcases hy with ⟨cy, hcy, rfl⟩
  refine ⟨fun k => if k < L1 then cx k else cy (k - L1), ?_, ?_⟩
  · intro k hk
    by_cases h : k < L1
    · simp [h, hcx k h]
    · simp [h, hcy (k - L1) (by omega)]
  · unfold polyVal
    rw [sumNat_split L1 L2]
    congr 1
    · apply sumNat_congr; intro k hk; simp [hk]
    · rw [← sumNat_mul_right]
      apply sumNat_congr; intro k hk
      have hnot : ¬ (L1 + k < L1) := by omega
      have hsub : L1 + k - L1 = k := by omega
      simp only [hnot, ↓reduceIte, hsub, Nat.pow_add, Nat.mul_assoc, Nat.mul_comm (BR_MASK ^ k) (BR_MASK ^ L1)]

theorem pow_add_nat (a m n : Nat) : Nat.pow a (m + n) = Nat.pow a m * Nat.pow a n :=
  Nat.pow_add a m n

theorem sumNat_16 (f : Nat → Nat) :
    sumNat 16 f = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 +
                  f 8 + f 9 + f 10 + f 11 + f 12 + f 13 + f 14 + f 15 := by
  simp only [sumNat, Nat.zero_add]

theorem isRPoly_concat_rev {L1 L2 x y : Nat} (hx : IsRPoly L1 x) (hy : IsRPoly L2 y) :
    IsRPoly (L1 + L2) (x * BR_MASK ^ L2 + y) := by
  rw [Nat.add_comm (x * BR_MASK ^ L2) y, Nat.add_comm L1 L2]
  exact isRPoly_concat hy hx

/-! ### 2. `unpackRChunk18To46` & `packAllRCols` Preserve `IsRPoly` -/

theorem br16_pow (k : Nat) (hk : k < 16) :
    (match k with
     | 0 => 1 | 1 => br16_1 | 2 => br16_2 | 3 => br16_3
     | 4 => br16_4 | 5 => br16_5 | 6 => br16_6 | 7 => br16_7
     | 8 => br16_8 | 9 => br16_9 | 10 => br16_10 | 11 => br16_11
     | 12 => br16_12 | 13 => br16_13 | 14 => br16_14 | _ => br16_15) = BR_MASK ^ k := by
  match k with
  | 0 => rfl
  | 1 => exact (Nat.pow_one BR_MASK).symm
  | 2 => exact pow_mul_nat 2 46 2
  | 3 => exact pow_mul_nat 2 46 3
  | 4 => exact pow_mul_nat 2 46 4
  | 5 => exact pow_mul_nat 2 46 5
  | 6 => exact pow_mul_nat 2 46 6
  | 7 => exact pow_mul_nat 2 46 7
  | 8 => exact pow_mul_nat 2 46 8
  | 9 => exact pow_mul_nat 2 46 9
  | 10 => exact pow_mul_nat 2 46 10
  | 11 => exact pow_mul_nat 2 46 11
  | 12 => exact pow_mul_nat 2 46 12
  | 13 => exact pow_mul_nat 2 46 13
  | 14 => exact pow_mul_nat 2 46 14
  | 15 => exact pow_mul_nat 2 46 15
  | _ + 16 => omega

theorem p18_pow (k : Nat) (hk : k < 16) :
    (match k with
     | 0 => 1 | 1 => p18_1 | 2 => p18_2 | 3 => p18_3
     | 4 => p18_4 | 5 => p18_5 | 6 => p18_6 | 7 => p18_7
     | 8 => p18_8 | 9 => p18_9 | 10 => p18_10 | 11 => p18_11
     | 12 => p18_12 | 13 => p18_13 | 14 => p18_14 | _ => p18_15) = P18_1 ^ k := by
  match k with
  | 0 => rfl
  | 1 => exact (Nat.pow_one P18_1).symm
  | 2 => exact pow_mul_nat 2 18 2
  | 3 => exact pow_mul_nat 2 18 3
  | 4 => exact pow_mul_nat 2 18 4
  | 5 => exact pow_mul_nat 2 18 5
  | 6 => exact pow_mul_nat 2 18 6
  | 7 => exact pow_mul_nat 2 18 7
  | 8 => exact pow_mul_nat 2 18 8
  | 9 => exact pow_mul_nat 2 18 9
  | 10 => exact pow_mul_nat 2 18 10
  | 11 => exact pow_mul_nat 2 18 11
  | 12 => exact pow_mul_nat 2 18 12
  | 13 => exact pow_mul_nat 2 18 13
  | 14 => exact pow_mul_nat 2 18 14
  | 15 => exact pow_mul_nat 2 18 15
  | _ + 16 => omega

theorem polyVal16_explicit (d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 : Nat) :
    d0 + d1 * br16_1 + d2 * br16_2 + d3 * br16_3 +
    d4 * br16_4 + d5 * br16_5 + d6 * br16_6 + d7 * br16_7 +
    d8 * br16_8 + d9 * br16_9 + d10 * br16_10 + d11 * br16_11 +
    d12 * br16_12 + d13 * br16_13 + d14 * br16_14 + d15 * br16_15 =
    polyVal BR_MASK 16 (fun k =>
      (⟨d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15⟩ : Vec16 Nat).get k) := by
  unfold polyVal
  rw [sumNat_16]
  simp only [Vec16.get, Nat.pow_zero, Nat.mul_one]
  have h1 : br16_1 = BR_MASK ^ 1 := br16_pow 1 (by omega)
  have h2 : br16_2 = BR_MASK ^ 2 := br16_pow 2 (by omega)
  have h3 : br16_3 = BR_MASK ^ 3 := br16_pow 3 (by omega)
  have h4 : br16_4 = BR_MASK ^ 4 := br16_pow 4 (by omega)
  have h5 : br16_5 = BR_MASK ^ 5 := br16_pow 5 (by omega)
  have h6 : br16_6 = BR_MASK ^ 6 := br16_pow 6 (by omega)
  have h7 : br16_7 = BR_MASK ^ 7 := br16_pow 7 (by omega)
  have h8 : br16_8 = BR_MASK ^ 8 := br16_pow 8 (by omega)
  have h9 : br16_9 = BR_MASK ^ 9 := br16_pow 9 (by omega)
  have h10 : br16_10 = BR_MASK ^ 10 := br16_pow 10 (by omega)
  have h11 : br16_11 = BR_MASK ^ 11 := br16_pow 11 (by omega)
  have h12 : br16_12 = BR_MASK ^ 12 := br16_pow 12 (by omega)
  have h13 : br16_13 = BR_MASK ^ 13 := br16_pow 13 (by omega)
  have h14 : br16_14 = BR_MASK ^ 14 := br16_pow 14 (by omega)
  have h15 : br16_15 = BR_MASK ^ 15 := br16_pow 15 (by omega)
  rw [h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]

theorem zero_fwd46_isRPoly : IsRPoly 16 ZERO_FWD46 := by
  have hsr : SR_NAT < P18_1 := by decide
  refine ⟨fun _ => SR_NAT, fun _ _ => hsr, ?_⟩
  have h := polyVal16_explicit SR_NAT SR_NAT SR_NAT SR_NAT SR_NAT SR_NAT SR_NAT SR_NAT
                               SR_NAT SR_NAT SR_NAT SR_NAT SR_NAT SR_NAT SR_NAT SR_NAT
  have hveq : polyVal BR_MASK 16 (fun _ => SR_NAT) =
      polyVal BR_MASK 16 (fun k => (⟨SR_NAT, SR_NAT, SR_NAT, SR_NAT, SR_NAT, SR_NAT, SR_NAT, SR_NAT,
        SR_NAT, SR_NAT, SR_NAT, SR_NAT, SR_NAT, SR_NAT, SR_NAT, SR_NAT⟩ : Vec16 Nat).get k) := by
    unfold polyVal; apply sumNat_congr; intro k hk
    match k with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
  rw [hveq, ← h]
  unfold ZERO_FWD46 pfS0 pfS1 pfS2 pfS3 pfS4 pfS5 pfS6 pfS7 pfS8 pfS9 pfS10 pfS11 pfS12 pfS13 pfS14
  simp only [Nat.mul_add, Nat.mul_one]
  omega

theorem unpackRChunk18To46_isRPoly (w : Nat) (hw : w < P18_16) :
    IsRPoly 16 (unpackRChunk18To46 w).1 ∧ IsRPoly 16 (unpackRChunk18To46 w).2.1 := by
  unfold unpackRChunk18To46
  split
  · exact ⟨zero_fwd46_isRPoly, zero_fwd46_isRPoly⟩
  · have hpos : 0 < P18_1 := by decide
    have hd15 : w / p18_15 < P18_1 := by
      have hmul : P18_16 = p18_15 * P18_1 := pow_add_nat 2 270 18
      rw [hmul] at hw
      exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hw)
    have hmod : ∀ x : Nat, x % P18_1 < P18_1 := fun x => Nat.mod_lt x hpos
    refine ⟨?_, ?_⟩
    · refine ⟨fun k => (⟨w % P18_1, (w / p18_1) % P18_1, (w / p18_2) % P18_1, (w / p18_3) % P18_1,
                         (w / p18_4) % P18_1, (w / p18_5) % P18_1, (w / p18_6) % P18_1, (w / p18_7) % P18_1,
                         (w / p18_8) % P18_1, (w / p18_9) % P18_1, (w / p18_10) % P18_1, (w / p18_11) % P18_1,
                         (w / p18_12) % P18_1, (w / p18_13) % P18_1, (w / p18_14) % P18_1, w / p18_15⟩ : Vec16 Nat).get k,
              ?_, polyVal16_explicit _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _⟩
      intro k hk
      match k with
      | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14 => exact hmod _
      | 15 => exact hd15
      | _ + 16 => omega
    · refine ⟨fun k => (⟨w / p18_15, (w / p18_14) % P18_1, (w / p18_13) % P18_1, (w / p18_12) % P18_1,
                         (w / p18_11) % P18_1, (w / p18_10) % P18_1, (w / p18_9) % P18_1, (w / p18_8) % P18_1,
                         (w / p18_7) % P18_1, (w / p18_6) % P18_1, (w / p18_5) % P18_1, (w / p18_4) % P18_1,
                         (w / p18_3) % P18_1, (w / p18_2) % P18_1, (w / p18_1) % P18_1, w % P18_1⟩ : Vec16 Nat).get k,
              ?_, polyVal16_explicit _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _⟩
      intro k hk
      match k with
      | 0 => exact hd15
      | 1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => exact hmod _
      | _ + 16 => omega

/-- For the final chunk `c = b` of column `j = 16*b + q` (`w < p18Bound q`), adding
    `padFwdVec.get q` / `padRevVec.get q` fills the zeroed digits `q+1..15` with `SR_NAT < P18_1`. -/
theorem unpackRChunk18To46_pad_isRPoly (q w : Nat) (hq : q < 16) (hw : w < p18Bound q) :
    IsRPoly 16 ((unpackRChunk18To46 w).1 + padFwdVec.get q) ∧
    IsRPoly 16 ((unpackRChunk18To46 w).2.1 + padRevVec.get q) := by
  have hsr_lt : SR_NAT < P18_1 := by decide
  have hpos : 0 < P18_1 := by decide
  have hmod : ∀ x : Nat, x % P18_1 < P18_1 := fun x => Nat.mod_lt x hpos
  by_cases hq15 : q = 15
  · subst hq15
    have hpf : padFwdVec.get 15 = 0 := rfl
    have hpr : padRevVec.get 15 = 0 := rfl
    rw [hpf, hpr, Nat.add_zero, Nat.add_zero]
    exact unpackRChunk18To46_isRPoly w hw
  · -- For `q < 15`, `w < p18Bound q ≤ p18_15 < ZERO_CHUNK18`, so the `== ZERO_CHUNK18` branch is false!
    have hbound_le : p18Bound q ≤ p18_15 := by
      match q with
      | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14 =>
        unfold p18Bound p18_1 p18_2 p18_3 p18_4 p18_5 p18_6 p18_7 p18_8 p18_9 p18_10 p18_11 p18_12 p18_13 p18_14 p18_15
        exact Nat.pow_le_pow_right (by omega) (by omega)
      | 15 => contradiction
      | _ + 16 => omega
    have hlt_zero : w < ZERO_CHUNK18 := by
      have h1 : p18_15 < ZERO_CHUNK18 := by
        unfold ZERO_CHUNK18 SR_NAT
        have hpos15 : 0 < p18_15 := by unfold p18_15; exact Nat.pow_pos (by omega)
        have h2 : 131072 * p18_15 ≤ 131072 * (1 + p18_1 + p18_2 + p18_3 + p18_4 + p18_5 + p18_6 + p18_7 +
                  p18_8 + p18_9 + p18_10 + p18_11 + p18_12 + p18_13 + p18_14 + p18_15) :=
          Nat.mul_le_mul_left 131072 (by omega)
        omega
      omega
    have hne : (w == ZERO_CHUNK18) = false := by
      cases hc : (w == ZERO_CHUNK18) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
    have hd_zero : ∀ k, q < k → k < 16 → w / P18_1 ^ k = 0 := by
      intro k hk1 hk2
      apply Nat.div_eq_of_lt
      have hle : p18Bound q ≤ P18_1 ^ k := by
        have hbq : p18Bound q = P18_1 ^ (q + 1) := by
          match q with
          | 0 => exact (Nat.pow_one P18_1).symm
          | 1 => exact pow_mul_nat 2 18 2
          | 2 => exact pow_mul_nat 2 18 3
          | 3 => exact pow_mul_nat 2 18 4
          | 4 => exact pow_mul_nat 2 18 5
          | 5 => exact pow_mul_nat 2 18 6
          | 6 => exact pow_mul_nat 2 18 7
          | 7 => exact pow_mul_nat 2 18 8
          | 8 => exact pow_mul_nat 2 18 9
          | 9 => exact pow_mul_nat 2 18 10
          | 10 => exact pow_mul_nat 2 18 11
          | 11 => exact pow_mul_nat 2 18 12
          | 12 => exact pow_mul_nat 2 18 13
          | 13 => exact pow_mul_nat 2 18 14
          | 14 => exact pow_mul_nat 2 18 15
          | 15 => contradiction
          | _ + 16 => omega
        rw [hbq]
        exact Nat.pow_le_pow_right (by decide) (by omega)
      omega
    have h1  : br16_1  = BR_MASK ^ 1  := br16_pow 1  (by omega)
    have h2  : br16_2  = BR_MASK ^ 2  := br16_pow 2  (by omega)
    have h3  : br16_3  = BR_MASK ^ 3  := br16_pow 3  (by omega)
    have h4  : br16_4  = BR_MASK ^ 4  := br16_pow 4  (by omega)
    have h5  : br16_5  = BR_MASK ^ 5  := br16_pow 5  (by omega)
    have h6  : br16_6  = BR_MASK ^ 6  := br16_pow 6  (by omega)
    have h7  : br16_7  = BR_MASK ^ 7  := br16_pow 7  (by omega)
    have h8  : br16_8  = BR_MASK ^ 8  := br16_pow 8  (by omega)
    have h9  : br16_9  = BR_MASK ^ 9  := br16_pow 9  (by omega)
    have h10 : br16_10 = BR_MASK ^ 10 := br16_pow 10 (by omega)
    have h11 : br16_11 = BR_MASK ^ 11 := br16_pow 11 (by omega)
    have h12 : br16_12 = BR_MASK ^ 12 := br16_pow 12 (by omega)
    have h13 : br16_13 = BR_MASK ^ 13 := br16_pow 13 (by omega)
    have h14 : br16_14 = BR_MASK ^ 14 := br16_pow 14 (by omega)
    have h15 : br16_15 = BR_MASK ^ 15 := br16_pow 15 (by omega)
    have hp1  : p18_1  = P18_1 ^ 1  := p18_pow 1  (by omega)
    have hp2  : p18_2  = P18_1 ^ 2  := p18_pow 2  (by omega)
    have hp3  : p18_3  = P18_1 ^ 3  := p18_pow 3  (by omega)
    have hp4  : p18_4  = P18_1 ^ 4  := p18_pow 4  (by omega)
    have hp5  : p18_5  = P18_1 ^ 5  := p18_pow 5  (by omega)
    have hp6  : p18_6  = P18_1 ^ 6  := p18_pow 6  (by omega)
    have hp7  : p18_7  = P18_1 ^ 7  := p18_pow 7  (by omega)
    have hp8  : p18_8  = P18_1 ^ 8  := p18_pow 8  (by omega)
    have hp9  : p18_9  = P18_1 ^ 9  := p18_pow 9  (by omega)
    have hp10 : p18_10 = P18_1 ^ 10 := p18_pow 10 (by omega)
    have hp11 : p18_11 = P18_1 ^ 11 := p18_pow 11 (by omega)
    have hp12 : p18_12 = P18_1 ^ 12 := p18_pow 12 (by omega)
    have hp13 : p18_13 = P18_1 ^ 13 := p18_pow 13 (by omega)
    have hp14 : p18_14 = P18_1 ^ 14 := p18_pow 14 (by omega)
    have hp15 : p18_15 = P18_1 ^ 15 := p18_pow 15 (by omega)
    have hpf_poly : padFwdVec.get q = polyVal BR_MASK 16 (fun k => if q < k then SR_NAT else 0) := by
      match q with
      | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14 =>
        unfold padFwdVec Vec16.get pfS0 pfS1 pfS2 pfS3 pfS4 pfS5 pfS6 pfS7 pfS8 pfS9 pfS10 pfS11 pfS12 pfS13 pfS14 polyVal
        rw [sumNat_16]
        simp only [Nat.reduceLT, ↓reduceIte, Nat.zero_add, Nat.zero_mul, Nat.add_zero, Nat.mul_add,
          h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]
        try omega
      | 15 => contradiction
      | _ + 16 => omega
    have hpr_poly : padRevVec.get q = polyVal BR_MASK 16 (fun k => if k + q < 15 then SR_NAT else 0) := by
      match q with
      | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14 =>
        unfold padRevVec Vec16.get prS0 prS1 prS2 prS3 prS4 prS5 prS6 prS7 prS8 prS9 prS10 prS11 prS12 prS13 prS14 polyVal
        rw [sumNat_16]
        simp only [Nat.reduceAdd, Nat.reduceLT, ↓reduceIte, Nat.zero_add, Nat.zero_mul, Nat.add_zero, Nat.mul_add,
          Nat.mul_one, Nat.pow_zero, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14]
      | 15 => contradiction
      | _ + 16 => omega
    unfold unpackRChunk18To46
    simp only [hne, Bool.false_eq_true, ↓reduceIte]
    have hfwd0 :
        w % P18_1 + (w / p18_1) % P18_1 * br16_1 + (w / p18_2) % P18_1 * br16_2 + (w / p18_3) % P18_1 * br16_3 +
        (w / p18_4) % P18_1 * br16_4 + (w / p18_5) % P18_1 * br16_5 + (w / p18_6) % P18_1 * br16_6 + (w / p18_7) % P18_1 * br16_7 +
        (w / p18_8) % P18_1 * br16_8 + (w / p18_9) % P18_1 * br16_9 + (w / p18_10) % P18_1 * br16_10 + (w / p18_11) % P18_1 * br16_11 +
        (w / p18_12) % P18_1 * br16_12 + (w / p18_13) % P18_1 * br16_13 + (w / p18_14) % P18_1 * br16_14 + w / p18_15 * br16_15 =
        polyVal BR_MASK 16 (fun k => if k ≤ q then (w / P18_1 ^ k) % P18_1 else 0) := by
      rw [polyVal16_explicit]
      unfold polyVal; apply sumNat_congr; intro k hk
      apply congrArg (· * BR_MASK ^ k)
      by_cases hkq : k ≤ q
      · simp only [hkq, ↓reduceIte]
        match k with
        | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14 =>
          simp only [Vec16.get, Nat.pow_zero, Nat.div_one, hp1, hp2, hp3, hp4, hp5, hp6, hp7, hp8, hp9, hp10, hp11, hp12, hp13, hp14]
        | 15 => omega
        | _ + 16 => omega
      · simp only [hkq, ↓reduceIte]
        have hz := hd_zero k (by omega) hk
        match k with
        | 0 => omega
        | 1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 =>
          simp only [Vec16.get, hp1, hp2, hp3, hp4, hp5, hp6, hp7, hp8, hp9, hp10, hp11, hp12, hp13, hp14, hp15, hz, Nat.zero_mod]
        | _ + 16 => omega
    have hrev0 :
        w / p18_15 + (w / p18_14) % P18_1 * br16_1 + (w / p18_13) % P18_1 * br16_2 + (w / p18_12) % P18_1 * br16_3 +
        (w / p18_11) % P18_1 * br16_4 + (w / p18_10) % P18_1 * br16_5 + (w / p18_9) % P18_1 * br16_6 + (w / p18_8) % P18_1 * br16_7 +
        (w / p18_7) % P18_1 * br16_8 + (w / p18_6) % P18_1 * br16_9 + (w / p18_5) % P18_1 * br16_10 + (w / p18_4) % P18_1 * br16_11 +
        (w / p18_3) % P18_1 * br16_12 + (w / p18_2) % P18_1 * br16_13 + (w / p18_1) % P18_1 * br16_14 + w % P18_1 * br16_15 =
        polyVal BR_MASK 16 (fun k => if 15 ≤ k + q then (w / P18_1 ^ (15 - k)) % P18_1 else 0) := by
      rw [polyVal16_explicit]
      unfold polyVal; apply sumNat_congr; intro k hk
      apply congrArg (· * BR_MASK ^ k)
      by_cases hkq : 15 ≤ k + q
      · simp only [hkq, ↓reduceIte]
        match k with
        | 0 => omega
        | 1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 =>
          simp only [Vec16.get, Nat.reduceSub, Nat.pow_zero, Nat.div_one, hp1, hp2, hp3, hp4, hp5, hp6, hp7, hp8, hp9, hp10, hp11, hp12, hp13, hp14]
        | _ + 16 => omega
      · simp only [hkq, ↓reduceIte]
        have hz := hd_zero (15 - k) (by omega) (by omega)
        match k with
        | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14 =>
          simp only [Vec16.get, Nat.reduceSub, hp1, hp2, hp3, hp4, hp5, hp6, hp7, hp8, hp9, hp10, hp11, hp12, hp13, hp14, hp15] at hz ⊢
          rw [hz]; try simp only [Nat.zero_mod]
        | 15 => omega
        | _ + 16 => omega
    refine ⟨?_, ?_⟩
    · rw [hfwd0, hpf_poly, ← polyVal_add]
      refine ⟨fun k => (if k ≤ q then (w / P18_1 ^ k) % P18_1 else 0) + (if q < k then SR_NAT else 0), ?_, rfl⟩
      intro k hk
      by_cases h : k ≤ q
      · have hnot : ¬ (q < k) := by omega
        simp only [h, hnot, ↓reduceIte, Nat.add_zero]; exact hmod _
      · have hgt : q < k := by omega
        simp only [h, hgt, ↓reduceIte, Nat.zero_add]; exact hsr_lt
    · rw [hrev0, hpr_poly, ← polyVal_add]
      refine ⟨fun k => (if 15 ≤ k + q then (w / P18_1 ^ (15 - k)) % P18_1 else 0) + (if k + q < 15 then SR_NAT else 0), ?_, rfl⟩
      intro k hk
      by_cases h : 15 ≤ k + q
      · have hnot : ¬ (k + q < 15) := by omega
        simp only [h, hnot, ↓reduceIte, Nat.add_zero]; exact hmod _
      · have hlt : k + q < 15 := by omega
        simp only [h, hlt, ↓reduceIte, Nat.zero_add]; exact hsr_lt

theorem powBRBlock_eq (c : Nat) (hc : c < 17) : powBRBlock c = BR_MASK ^ (16 * c) := by
  match c with
  | 0 => rfl
  | 1 => exact pow_mul_nat 2 46 16
  | 2 => exact pow_mul_nat 2 46 32
  | 3 => exact pow_mul_nat 2 46 48
  | 4 => exact pow_mul_nat 2 46 64
  | 5 => exact pow_mul_nat 2 46 80
  | 6 => exact pow_mul_nat 2 46 96
  | 7 => exact pow_mul_nat 2 46 112
  | 8 => exact pow_mul_nat 2 46 128
  | 9 => exact pow_mul_nat 2 46 144
  | 10 => exact pow_mul_nat 2 46 160
  | 11 => exact pow_mul_nat 2 46 176
  | 12 => exact pow_mul_nat 2 46 192
  | 13 => exact pow_mul_nat 2 46 208
  | 14 => exact pow_mul_nat 2 46 224
  | 15 => exact pow_mul_nat 2 46 240
  | 16 => exact pow_mul_nat 2 46 256
  | _ + 17 => omega

theorem brPow16_eq : BR_POW16 = BR_MASK ^ 16 := pow_mul_nat 2 46 16

/-- List prefix-validity predicate for a `PackedRCol` starting at row index `startRow`:
    entry `k` of `prefs` (`k < prefs.length`) satisfies `IsRPoly (16 * (startRow + k + 1))`. -/
def PrefsValid (startRow : Nat) : List (Nat × Nat) → Prop
  | [] => True
  | h :: t => IsRPoly (16 * (startRow + 1)) h.1 ∧ PrefsValid (startRow + 1) t

theorem revList_eq_reverse_append {α : Type} (xs acc : List α) :
    revList xs acc = xs.reverse ++ acc := by
  induction xs generalizing acc with
  | nil => simp [revList]
  | cons x xs ih => simp [revList, ih, List.append_assoc]

theorem prefsValid_append (startRow : Nat) (xs ys : List (Nat × Nat))
    (hx : PrefsValid startRow xs) (hy : PrefsValid (startRow + xs.length) ys) :
    PrefsValid startRow (xs ++ ys) := by
  induction xs generalizing startRow with
  | nil => simpa using hy
  | cons x xs ih =>
    simp only [List.cons_append, PrefsValid]
    refine ⟨hx.1, ih (startRow + 1) hx.2 ?_⟩
    simpa [List.length_cons, Nat.add_assoc, Nat.add_comm 1 xs.length] using hy

theorem unpackRColChunks_valid (q : Nat) (hq : q < 16) :
    ∀ (rem c : Nat) (ws : List Nat) (fp rp sp : Nat) (accRev : List (Nat × Nat)) (pc : PackedRCol),
      rem + c ≤ 17 →
      accRev.length = c →
      IsRPoly (16 * c) fp →
      IsRPoly (16 * c) rp →
      PrefsValid 0 accRev.reverse →
      unpackRColChunks q rem c ws fp rp sp accRev = some pc →
      IsRPoly (16 * (c + rem)) pc.revFull ∧ PrefsValid 0 pc.prefs ∧ pc.prefs.length = c + rem := by
  intro rem
  induction rem with
  | zero =>
    intro c ws fp rp sp accRev pc hle hlen hfp hrp hacc hu
    cases ws with
    | cons _ _ => simp [unpackRColChunks] at hu
    | nil =>
      simp only [unpackRColChunks, Option.some.injEq] at hu
      subst hu
      rw [revList_eq_reverse_append, List.append_nil]
      exact ⟨by simpa using hrp, hacc, by simp [hlen]⟩
  | succ r ih =>
    intro c ws fp rp sp accRev pc hle hlen hfp hrp hacc hu
    cases ws with
    | nil => simp [unpackRColChunks] at hu
    | cons w rest =>
      unfold unpackRColChunks at hu
      cases r with
      | zero =>
        simp only [beq_self_eq_true, ↓reduceIte] at hu
        cases rest with
        | cons _ _ => simp at hu
        | nil =>
          dsimp only at hu
          split at hu
          · rename_i hw
            have hw' : w < p18Bound q := of_decide_eq_true hw
            simp only [Option.some.injEq] at hu
            subst hu
            have ⟨hfc, hrc⟩ := unpackRChunk18To46_pad_isRPoly q w hq hw'
            have hfp' : IsRPoly (16 * (c + 1)) (fp + ((unpackRChunk18To46 w).1 + padFwdVec.get q) * powBRBlock c) := by
              rw [powBRBlock_eq c (by omega), show 16 * (c + 1) = 16 * c + 16 by omega]
              exact isRPoly_concat hfp hfc
            have hrp' : IsRPoly (16 * (c + 1)) (rp * BR_POW16 + ((unpackRChunk18To46 w).2.1 + padRevVec.get q)) := by
              rw [brPow16_eq, show 16 * (c + 1) = 16 * c + 16 by omega]
              exact isRPoly_concat_rev hrp hrc
            rw [revList_eq_reverse_append, List.append_nil, List.reverse_cons]
            refine ⟨hrp', ?_, by simp [hlen]⟩
            apply prefsValid_append 0 accRev.reverse _ hacc
            simp only [List.length_reverse, hlen, Nat.zero_add, PrefsValid]
            exact ⟨hfp', trivial⟩
          · simp at hu
      | succ r' =>
        have hne : (r' + 1 == 0) = false := rfl
        simp only [hne, Bool.false_eq_true, ↓reduceIte] at hu
        split at hu
        · rename_i hw
          have hw' : w < P18_16 := of_decide_eq_true hw
          have ⟨hfc, hrc⟩ := unpackRChunk18To46_isRPoly w hw'
          have hfp' : IsRPoly (16 * (c + 1)) (fp + (unpackRChunk18To46 w).1 * powBRBlock c) := by
            rw [powBRBlock_eq c (by omega), show 16 * (c + 1) = 16 * c + 16 by omega]
            exact isRPoly_concat hfp hfc
          have hrp' : IsRPoly (16 * (c + 1)) (rp * BR_POW16 + (unpackRChunk18To46 w).2.1) := by
            rw [brPow16_eq, show 16 * (c + 1) = 16 * c + 16 by omega]
            exact isRPoly_concat_rev hrp hrc
          have hacc' : PrefsValid 0 (((fp + (unpackRChunk18To46 w).1 * powBRBlock c,
              sp + (unpackRChunk18To46 w).2.2) :: accRev).reverse) := by
            rw [List.reverse_cons]
            apply prefsValid_append 0 accRev.reverse _ hacc
            simp only [List.length_reverse, hlen, Nat.zero_add, PrefsValid]
            exact ⟨hfp', trivial⟩
          have hres := ih (c + 1) rest _ _ _ _ pc (by omega) (by simp [hlen]) hfp' hrp' hacc' hu
          simpa [show c + 1 + (r' + 1) = c + (r' + 1 + 1) by omega] using hres
        · simp at hu

/-- Group-level polynomial validity invariant for the streaming `List (Vec16 PackedRCol)` starting at row `a`. -/
def RGroupValid (startRow b : Nat) (grp : Vec16 PackedRCol) : Prop :=
  ∀ q < 16,
    IsRPoly (16 * (b + 1)) (grp.get q).revFull ∧
    PrefsValid startRow (grp.get q).prefs ∧
    (grp.get q).prefs.length = b + 1 - startRow

def RGroupsValid (startRow : Nat) : Nat → List (Vec16 PackedRCol) → Prop
  | _, [] => True
  | b, grp :: rest => RGroupValid startRow b grp ∧ RGroupsValid startRow (b + 1) rest

theorem rGroupValid_head {a b : Nat} {grp : Vec16 PackedRCol} (h : RGroupValid a b grp) (hab : a ≤ b) :
    ∀ q < 16, IsRPoly (16 * (a + 1)) ((headGroup grp).get q).1 := by
  intro q hq
  have ⟨_, hpref, hlen⟩ := h q hq
  have hhd : (headGroup grp).get q = headCol (grp.get q) := by
    match q with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
  rw [hhd]
  unfold headCol
  cases hp : (grp.get q).prefs with
  | nil => rw [hp] at hlen; simp at hlen; omega
  | cons hd tl =>
    rw [hp] at hpref
    exact hpref.1

theorem rGroupValid_tail {a b : Nat} {grp : Vec16 PackedRCol} (h : RGroupValid a b grp) (hab : a < b) :
    RGroupValid (a + 1) b (tailGroup grp) := by
  intro q hq
  have ⟨hrev, hpref, hlen⟩ := h q hq
  have htl : (tailGroup grp).get q = tailCol (grp.get q) := by
    match q with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
  rw [htl]
  unfold tailCol
  cases hp : (grp.get q).prefs with
  | nil => rw [hp] at hlen; simp at hlen; omega
  | cons hd tl =>
    rw [hp] at hpref hlen
    dsimp only
    refine ⟨hrev, hpref.2, ?_⟩
    simp only [List.length_cons] at hlen; omega

theorem rGroupsValid_tail {a b : Nat} {grps : List (Vec16 PackedRCol)}
    (h : RGroupsValid a b grps) (hab : a < b) :
    RGroupsValid (a + 1) b (grps.map tailGroup) := by
  induction grps generalizing b with
  | nil => trivial
  | cons g rest ih =>
    simp only [List.map_cons, RGroupsValid]
    exact ⟨rGroupValid_tail h.1 hab, ih h.2 (by omega)⟩

theorem packRGroupVec_valid (b : Nat) (hb : b < 17) (g : Vec16 (List Nat)) (grp : Vec16 PackedRCol)
    (h : packRGroupVec b g = some grp) : RGroupValid 0 b grp := by
  unfold packRGroupVec at h
  have hcol : ∀ (q : Nat) (hq : q < 16) (ws : List Nat) (pc : PackedRCol),
      unpackRColChunks q (b + 1) 0 ws 0 0 0 [] = some pc →
      IsRPoly (16 * (b + 1)) pc.revFull ∧ PrefsValid 0 pc.prefs ∧ pc.prefs.length = b + 1 := by
    intro q hq ws pc hu
    simpa using unpackRColChunks_valid q hq (b + 1) 0 ws 0 0 0 [] pc (by omega) rfl isRPoly_zero isRPoly_zero trivial hu
  split at h
  · rename_i c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15
    injection h with h'; subst h'
    intro q hq
    match q with
    | 0 => exact hcol 0 (by omega) _ _ h0 | 1 => exact hcol 1 (by omega) _ _ h1
    | 2 => exact hcol 2 (by omega) _ _ h2 | 3 => exact hcol 3 (by omega) _ _ h3
    | 4 => exact hcol 4 (by omega) _ _ h4 | 5 => exact hcol 5 (by omega) _ _ h5
    | 6 => exact hcol 6 (by omega) _ _ h6 | 7 => exact hcol 7 (by omega) _ _ h7
    | 8 => exact hcol 8 (by omega) _ _ h8 | 9 => exact hcol 9 (by omega) _ _ h9
    | 10 => exact hcol 10 (by omega) _ _ h10 | 11 => exact hcol 11 (by omega) _ _ h11
    | 12 => exact hcol 12 (by omega) _ _ h12 | 13 => exact hcol 13 (by omega) _ _ h13
    | 14 => exact hcol 14 (by omega) _ _ h14 | 15 => exact hcol 15 (by omega) _ _ h15
    | _ + 16 => omega
  · simp at h

theorem packAllRCols_valid (rColsChunks : Vec17 (Vec16 (List Nat))) (rAll : List (Vec16 PackedRCol))
    (h : packAllRCols rColsChunks = some rAll) :
    RGroupsValid 0 0 rAll ∧ rAll.length = 17 := by
  unfold packAllRCols at h
  split at h
  · rename_i g0 g1 g2 g3 g4 g5 g6 g7 g8 g9 g10 g11 g12 g13 g14 g15 g16
             h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15 h16
    injection h with h'; subst h'
    refine ⟨?_, rfl⟩
    exact ⟨packRGroupVec_valid 0 (by omega) _ _ h0, packRGroupVec_valid 1 (by omega) _ _ h1,
           packRGroupVec_valid 2 (by omega) _ _ h2, packRGroupVec_valid 3 (by omega) _ _ h3,
           packRGroupVec_valid 4 (by omega) _ _ h4, packRGroupVec_valid 5 (by omega) _ _ h5,
           packRGroupVec_valid 6 (by omega) _ _ h6, packRGroupVec_valid 7 (by omega) _ _ h7,
           packRGroupVec_valid 8 (by omega) _ _ h8, packRGroupVec_valid 9 (by omega) _ _ h9,
           packRGroupVec_valid 10 (by omega) _ _ h10, packRGroupVec_valid 11 (by omega) _ _ h11,
           packRGroupVec_valid 12 (by omega) _ _ h12, packRGroupVec_valid 13 (by omega) _ _ h13,
           packRGroupVec_valid 14 (by omega) _ _ h14, packRGroupVec_valid 15 (by omega) _ _ h15,
           packRGroupVec_valid 16 (by omega) _ _ h16, trivial⟩
  · simp at h

/-! ### 3. `extractQ16` Exact Digit Projection & `16 × 1 = 2 × 2` Kronecker Equality -/

theorem extractQ16_get (prod sh sP1 : Nat) (hdvd : BR_MASK ∣ sP1) (i : Nat) (hi : i < 16) :
    (extractQ16 prod sh sP1 (sP1 * sP1) ((sP1 * sP1) * (sP1 * sP1))
      (((sP1 * sP1) * (sP1 * sP1)) * ((sP1 * sP1) * (sP1 * sP1)))).get i =
    ((prod / sh) / sP1 ^ i) % BR_MASK := by
  let q := prod / sh
  have hdvd_pow : ∀ k : Nat, 1 ≤ k → BR_MASK ∣ sP1 ^ k := by
    intro k hk
    cases k with
    | zero => omega
    | succ m =>
      rw [Nat.pow_succ]
      exact Nat.dvd_trans hdvd (Nat.dvd_mul_left sP1 (sP1 ^ m))
  have hmod_step : ∀ (x a b : Nat), BR_MASK ∣ b → (x % (a * b) / a) % BR_MASK = (x / a) % BR_MASK := by
    intro x a b hdb
    rw [Nat.mod_mul_right_div_self, Nat.mod_mod_of_dvd _ hdb]
  have hmod_direct : ∀ (x b : Nat), BR_MASK ∣ b → (x % b) % BR_MASK = x % BR_MASK :=
    fun x b hdb => Nat.mod_mod_of_dvd x hdb
  have hp2 : sP1 * sP1 = sP1 ^ 2 := by simp [Nat.pow_succ, Nat.pow_zero]
  have hp4 : (sP1 * sP1) * (sP1 * sP1) = sP1 ^ 4 := by
    rw [hp2, ← Nat.pow_add]
  have hp8 : ((sP1 * sP1) * (sP1 * sP1)) * ((sP1 * sP1) * (sP1 * sP1)) = sP1 ^ 8 := by
    rw [hp4, ← Nat.pow_add]
  rw [hp8, hp4, hp2]
  unfold extractQ16
  dsimp only
  change (⟨q % (sP1^8) % (sP1^4) % (sP1^2) % BR_MASK,
           q % (sP1^8) % (sP1^4) % (sP1^2) / sP1 % BR_MASK,
           q % (sP1^8) % (sP1^4) / (sP1^2) % BR_MASK,
           q % (sP1^8) % (sP1^4) / (sP1^2) / sP1 % BR_MASK,
           q % (sP1^8) / (sP1^4) % (sP1^2) % BR_MASK,
           q % (sP1^8) / (sP1^4) % (sP1^2) / sP1 % BR_MASK,
           q % (sP1^8) / (sP1^4) / (sP1^2) % BR_MASK,
           q % (sP1^8) / (sP1^4) / (sP1^2) / sP1 % BR_MASK,
           q / (sP1^8) % (sP1^4) % (sP1^2) % BR_MASK,
           q / (sP1^8) % (sP1^4) % (sP1^2) / sP1 % BR_MASK,
           q / (sP1^8) % (sP1^4) / (sP1^2) % BR_MASK,
           q / (sP1^8) % (sP1^4) / (sP1^2) / sP1 % BR_MASK,
           q / (sP1^8) / (sP1^4) % (sP1^2) % BR_MASK,
           q / (sP1^8) / (sP1^4) % (sP1^2) / sP1 % BR_MASK,
           q / (sP1^8) / (sP1^4) / (sP1^2) % BR_MASK,
           q / (sP1^8) / (sP1^4) / (sP1^2) / sP1 % BR_MASK⟩ : Vec16 Nat).get i = (q / sP1 ^ i) % BR_MASK
  -- Simplify each of the 16 lanes using `Nat.mod_mod_of_dvd`, `Nat.mod_mul_right_div_self`, `Nat.div_div_eq_div_mul`.
  have h1 : ∀ a b : Nat, a ≤ b → sP1 ^ a ∣ sP1 ^ b := fun a b h => Nat.pow_dvd_pow sP1 h
  have h2 : sP1 ^ 2 = sP1 * sP1 := by simp [Nat.pow_succ, Nat.pow_zero]
  have h4 : sP1 ^ 4 = sP1 ^ 2 * sP1 ^ 2 := by rw [← Nat.pow_add]
  have h8 : sP1 ^ 8 = sP1 ^ 4 * sP1 ^ 4 := by rw [← Nat.pow_add]
  match i with
  | 0 =>
    simp only [Vec16.get, Nat.pow_zero, Nat.div_one]
    rw [Nat.mod_mod_of_dvd _ (h1 2 4 (by omega)), Nat.mod_mod_of_dvd _ (h1 2 8 (by omega)),
        hmod_direct _ _ (hdvd_pow 2 (by omega))]
  | 1 =>
    simp only [Vec16.get, Nat.pow_one]
    rw [Nat.mod_mod_of_dvd _ (h1 2 4 (by omega)), Nat.mod_mod_of_dvd _ (h1 2 8 (by omega)),
        h2, hmod_step _ sP1 sP1 hdvd]
  | 2 =>
    simp only [Vec16.get]
    rw [Nat.mod_mod_of_dvd _ (h1 4 8 (by omega)), h4, hmod_step _ (sP1^2) (sP1^2) (hdvd_pow 2 (by omega))]
  | 3 =>
    simp only [Vec16.get]
    rw [Nat.mod_mod_of_dvd _ (h1 4 8 (by omega)), h4, Nat.mod_mul_right_div_self,
        h2, hmod_step _ sP1 sP1 hdvd, Nat.div_div_eq_div_mul, hp2, ← Nat.pow_succ]
  | 4 =>
    simp only [Vec16.get]
    rw [hmod_direct _ _ (hdvd_pow 2 (by omega)), h8, hmod_step _ (sP1^4) (sP1^4) (hdvd_pow 4 (by omega))]
  | 5 =>
    simp only [Vec16.get]
    rw [h2, hmod_step _ sP1 sP1 hdvd, h8, Nat.mod_mul_right_div_self,
        show sP1 ^ 4 = sP1 * sP1 ^ 3 by rw [Nat.pow_succ, Nat.mul_comm],
        hmod_step _ sP1 (sP1^3) (hdvd_pow 3 (by omega)), Nat.div_div_eq_div_mul,
        Nat.mul_comm sP1 (sP1 ^ 3), ← Nat.pow_succ, ← Nat.pow_succ]
  | 6 =>
    simp only [Vec16.get]
    rw [h8, Nat.mod_mul_right_div_self, h4, hmod_step _ (sP1^2) (sP1^2) (hdvd_pow 2 (by omega)),
        Nat.div_div_eq_div_mul, ← Nat.pow_add, ← Nat.pow_add]
  | 7 =>
    simp only [Vec16.get]
    rw [h8, Nat.mod_mul_right_div_self, h4, Nat.mod_mul_right_div_self, h2, hmod_step _ sP1 sP1 hdvd,
        Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, hp2, ← h4, ← Nat.pow_succ, ← Nat.pow_add]
  | 8 =>
    simp only [Vec16.get]
    rw [Nat.mod_mod_of_dvd _ (h1 2 4 (by omega)), hmod_direct _ _ (hdvd_pow 2 (by omega))]
  | 9 =>
    simp only [Vec16.get]
    rw [Nat.mod_mod_of_dvd _ (h1 2 4 (by omega)), h2, hmod_step _ sP1 sP1 hdvd,
        Nat.div_div_eq_div_mul, ← Nat.pow_succ]
  | 10 =>
    simp only [Vec16.get]
    rw [h4, hmod_step _ (sP1^2) (sP1^2) (hdvd_pow 2 (by omega)),
        Nat.div_div_eq_div_mul, ← Nat.pow_add]
  | 11 =>
    simp only [Vec16.get]
    rw [h4, Nat.mod_mul_right_div_self, h2, hmod_step _ sP1 sP1 hdvd,
        Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, hp2, ← Nat.pow_succ, ← Nat.pow_add]
  | 12 =>
    simp only [Vec16.get]
    rw [hmod_direct _ _ (hdvd_pow 2 (by omega)), Nat.div_div_eq_div_mul, ← Nat.pow_add]
  | 13 =>
    simp only [Vec16.get]
    rw [h2, hmod_step _ sP1 sP1 hdvd, Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul,
        ← Nat.pow_succ, ← Nat.pow_add]
  | 14 =>
    simp only [Vec16.get]
    rw [Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, ← Nat.pow_add, ← Nat.pow_add]
  | 15 =>
    simp only [Vec16.get]
    rw [Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul,
        ← Nat.pow_succ, ← Nat.pow_add, ← Nat.pow_add]
  | _ + 16 => omega

theorem buildA16_eq_sumNat (grpA : Vec16 PackedRCol) (sP : Nat) :
    buildA16 grpA sP = sumNat 16 (fun m => (grpA.get m).revFull * sP ^ m) := by
  unfold buildA16
  rw [sumNat_16]
  simp only [Vec16.get, Nat.pow_zero, Nat.mul_one, Nat.one_mul, Nat.pow_succ, Nat.add_mul, Nat.mul_assoc]
  omega

/-- Key single-row Kronecker equivalence: for any `a < 17` (`len = 16*(a+1) ≤ 272`),
    if all 16 `revFull`s in `grpA` and all 16 `fp`s in `rSliceB` satisfy `IsRPoly len`,
    then `extractQ16 (buildA16 grpA sP1 * fpB_j)` returns the EXACT SAME 16 `BR_MASK` words
    as the reference `2 × 2` Kronecker product `a2 * b2`! -/
theorem kron16x1_eq_kron2x2 (a : Nat) (ha : a < 17)
    (grpA : Vec16 PackedRCol) (rSliceB : Vec16 (Nat × Nat))
    (hA : ∀ i < 16, IsRPoly (16 * (a + 1)) (grpA.get i).revFull)
    (hB : ∀ j < 16, IsRPoly (16 * (a + 1)) (rSliceB.get j).1) :
    let len := 16 * (a + 1)
    let sP := Nat.pow 2 (WR_BITS * len)
    let sP2 := sP * sP; let sP4 := sP2 * sP2; let sP8 := sP4 * sP4
    let sQ := Nat.pow 2 (WR_BITS * (3 * len))
    let sh := Nat.pow 2 (WR_BITS * (len - 1))
    let a16 := buildA16 grpA sP
    ∀ p < 8, ∀ q < 8,
      let a2 := (grpA.get (2 * p)).revFull + (grpA.get (2 * p + 1)).revFull * sP
      let b2 := (rSliceB.get (2 * q)).1 + (rSliceB.get (2 * q + 1)).1 * sQ
      let q0 := (a2 * b2 % sQ) / sh
      let q1 := (a2 * b2 / sQ) / sh
      (extractQ16 (a16 * (rSliceB.get (2 * q)).1) sh sP sP2 sP4 sP8).get (2 * p) = q0 % BR_MASK ∧
      (extractQ16 (a16 * (rSliceB.get (2 * q)).1) sh sP sP2 sP4 sP8).get (2 * p + 1) = (q0 / sP) % BR_MASK ∧
      (extractQ16 (a16 * (rSliceB.get (2 * q + 1)).1) sh sP sP2 sP4 sP8).get (2 * p) = q1 % BR_MASK ∧
      (extractQ16 (a16 * (rSliceB.get (2 * q + 1)).1) sh sP sP2 sP4 sP8).get (2 * p + 1) = (q1 / sP) % BR_MASK := by
  intro len sP sP2 sP4 sP8 sQ sh a16 p hp q hq a2 b2 q0 q1
  have hlen_pos : 0 < len := by omega
  have hlen_le : len ≤ 272 := by omega
  have hBR_pos : 0 < BR_MASK := by unfold BR_MASK; exact Nat.pow_pos (by omega)
  have hsh_eq : sh = BR_MASK ^ (len - 1) := pow_mul_nat 2 46 (len - 1)
  have hsP_eq : sP = BR_MASK ^ len := pow_mul_nat 2 46 len
  have hsP_sh : sP = sh * BR_MASK := by
    calc sP = BR_MASK ^ ((len - 1) + 1) := by rw [hsP_eq, show (len - 1) + 1 = len by omega]
      _ = sh * BR_MASK := by rw [Nat.pow_succ, hsh_eq]
  have hsQ_eq : sQ = sP ^ 3 := by
    unfold sQ sP WR_BITS
    rw [show 46 * (3 * len) = (46 * len) * 3 by omega]
    exact pow_mul_nat 2 (46 * len) 3
  have hsh_pos : 0 < sh := by rw [hsh_eq]; exact Nat.pow_pos hBR_pos
  have hdvd : BR_MASK ∣ sP := by rw [hsP_sh]; exact Nat.dvd_mul_left BR_MASK sh
  have h0_lt_P18 : 0 < P18_1 := by decide
  have hP18_lt_BR : P18_1 < BR_MASK := by decide
  have hLDD : len * (P18_1 * P18_1) < BR_MASK := by
    have h1 : 272 * (P18_1 * P18_1) < BR_MASK := by decide
    have h2 : len * (P18_1 * P18_1) ≤ 272 * (P18_1 * P18_1) := Nat.mul_le_mul_right _ hlen_le
    omega
  -- Direct functional extraction: given `cb` for `fp_j`, choose `ca i` for each `rev_i` via Classical.choose!
  have hrow_extract : ∀ (j : Nat) (hj : j < 16),
      ∀ (cb : Nat → Nat), (∀ k, k < len → cb k < P18_1) → (rSliceB.get j).1 = polyVal BR_MASK len cb →
      ∀ (i : Nat) (hi : i < 16),
        ∀ (ca : Nat → Nat), (∀ k, k < len → ca k < P18_1) → (grpA.get i).revFull = polyVal BR_MASK len ca →
        (extractQ16 (a16 * (rSliceB.get j).1) sh sP sP2 sP4 sP8).get i = convCoeff len ca cb (len - 1) := by
    intro j hj cb hcb hbj i hi ca hca hai
    rw [extractQ16_get _ sh sP hdvd i hi]
    -- Choose `caVec m` for every `m < 16` (using `ca` at `m = i`).
    have hex : ∀ m : Nat, ∃ cm : Nat → Nat, (∀ k, k < len → cm k < P18_1) ∧
        (m < 16 → (grpA.get m).revFull = polyVal BR_MASK len cm) ∧ (m = i → cm = ca) := by
      intro m
      by_cases hm : m = i
      · subst hm; exact ⟨ca, hca, fun _ => hai, fun _ => rfl⟩
      · by_cases h16 : m < 16
        · rcases hA m h16 with ⟨cm, hcm, hmeq⟩
          exact ⟨cm, hcm, fun _ => hmeq, fun h => absurd h hm⟩
        · exact ⟨fun _ => 0, fun _ _ => h0_lt_P18, fun h => absurd h h16, fun h => absurd h hm⟩
    let caM : Nat → Nat → Nat := fun m => Classical.choose (hex m)
    have hcaM_lt : ∀ m k, k < len → caM m k < P18_1 := fun m => (Classical.choose_spec (hex m)).1
    have hcaM_eq : ∀ m, m < 16 → (grpA.get m).revFull = polyVal BR_MASK len (caM m) :=
      fun m => (Classical.choose_spec (hex m)).2.1
    have hcaM_i : caM i = ca := (Classical.choose_spec (hex i)).2.2 rfl
    let lo : Nat → Nat := fun m => polyVal BR_MASK (len - 1) (convCoeff len (caM m) cb)
    let mid : Nat → Nat := fun m => convCoeff len (caM m) cb (len - 1)
    let hiF : Nat → Nat := fun m => polyVal BR_MASK (len - 1) (fun k => convCoeff len (caM m) cb (len + k))
    have hprod : a16 * (rSliceB.get j).1 =
        0 + sumNat 16 (fun m => (lo m + mid m * sh + hiF m * (sh * BR_MASK)) * (sh * BR_MASK) ^ m) := by
      rw [Nat.zero_add, ← hsP_sh]
      unfold a16
      rw [buildA16_eq_sumNat, ← sumNat_mul_right]
      apply sumNat_congr; intro m hm
      rw [Nat.mul_right_comm, hcaM_eq m hm, hbj, hsh_eq, hsP_eq]
      exact congrArg (fun x => x * (BR_MASK ^ len) ^ m) (polyVal_mul_3part BR_MASK len hlen_pos (caM m) cb)
    have hlo0 : 0 + lo 0 < sh := by
      rw [Nat.zero_add, hsh_eq]
      apply polyVal_lt hBR_pos; intro k hk
      have h1 := convCoeff_le_count (hcaM_lt 0) hcb k
      have hklt : k < len := by omega
      simp only [hklt, ↓reduceIte] at h1
      have h2 : k + 1 ≤ len := by omega
      exact Nat.lt_of_le_of_lt (Nat.le_trans h1 (Nat.mul_le_mul_right _ h2)) hLDD
    have hpair : ∀ m, m + 1 < 16 → hiF m + lo (m + 1) < sh := by
      intro m _
      rw [hsh_eq]
      unfold hiF lo
      rw [← polyVal_add]
      apply polyVal_lt hBR_pos; intro k hk
      have h1 := convCoeff_le_count (hcaM_lt m) hcb (len + k)
      have h2 := convCoeff_le_count (hcaM_lt (m + 1)) hcb k
      have h1' : (if len + k < len then len + k + 1 else if len + k < 2 * len then 2 * len - 1 - (len + k) else 0) = len - 1 - k := by
        have ha1 : ¬(len + k < len) := by omega
        have ha2 : len + k < 2 * len := by omega
        simp only [ha1, ha2, ↓reduceIte]; omega
      have h2' : (if k < len then k + 1 else if k < 2 * len then 2 * len - 1 - k else 0) = k + 1 := by
        have hb1 : k < len := by omega
        simp only [hb1, ↓reduceIte]
      rw [h1'] at h1; rw [h2'] at h2
      have hsum : convCoeff len (caM m) cb (len + k) + convCoeff len (caM (m + 1)) cb k ≤
          (len - 1 - k) * (P18_1 * P18_1) + (k + 1) * (P18_1 * P18_1) := Nat.add_le_add h1 h2
      rw [← Nat.add_mul, show (len - 1 - k) + (k + 1) = len by omega] at hsum
      exact Nat.lt_of_le_of_lt hsum hLDD
    have hmid : ∀ m, m < 16 → mid m < BR_MASK := by
      intro m _
      have h1 := convCoeff_le_count (hcaM_lt m) hcb (len - 1)
      have hm1 : len - 1 < len := by omega
      simp only [hm1, ↓reduceIte, show len - 1 + 1 = len by omega] at h1
      exact Nat.lt_of_le_of_lt h1 hLDD
    rw [hprod, hsP_sh]
    have hk := kron_chain_extract sh BR_MASK hsh_pos hBR_pos 16 i lo mid hiF 0 hi hlo0 hpair hmid
    rw [hk]
    simp [mid, hcaM_i]
  -- Now prove the exact same `convCoeff len ca cb (len - 1)` for `a2 * b2`!
  rcases hA (2 * p) (by omega) with ⟨ca0, hca0, ha0⟩
  rcases hA (2 * p + 1) (by omega) with ⟨ca1, hca1, ha1⟩
  rcases hB (2 * q) (by omega) with ⟨cb0, hcb0, hb0⟩
  rcases hB (2 * q + 1) (by omega) with ⟨cb1, hcb1, hb1⟩
  -- Prove `a2 * (rSliceB.get (2*q)).1 < sQ` so `a2 * b2 % sQ = a2 * fp0` and `/ sQ = a2 * fp1`.
  have h2x1_lt : ∀ (cb : Nat → Nat), (∀ k, k < len → cb k < P18_1) →
      a2 * polyVal BR_MASK len cb < sQ := by
    intro cb hcb
    have h0lt : polyVal BR_MASK len ca0 < sP := by
      rw [hsP_eq]; exact polyVal_lt hBR_pos (fun k hk => Nat.lt_trans (hca0 k hk) hP18_lt_BR)
    have h1lt : polyVal BR_MASK len ca1 < sP := by
      rw [hsP_eq]; exact polyVal_lt hBR_pos (fun k hk => Nat.lt_trans (hca1 k hk) hP18_lt_BR)
    have hblt : polyVal BR_MASK len cb < sP := by
      rw [hsP_eq]; exact polyVal_lt hBR_pos (fun k hk => Nat.lt_trans (hcb k hk) hP18_lt_BR)
    have ha2_lt : a2 < sP * sP := by
      unfold a2; rw [ha0, ha1]
      have hstep : polyVal BR_MASK len ca1 + 1 ≤ sP := h1lt
      have hm := Nat.mul_le_mul_right sP hstep
      rw [Nat.add_mul, Nat.one_mul] at hm
      dsimp only [len] at h0lt hm
      omega
    have hsP_pos : 0 < sP := by rw [hsP_eq]; exact Nat.pow_pos hBR_pos
    have hprod_lt : a2 * polyVal BR_MASK len cb < (sP * sP) * sP := by
      have h1 := Nat.mul_le_mul_right (polyVal BR_MASK len cb) (Nat.le_of_lt ha2_lt)
      have h2 := Nat.mul_lt_mul_of_pos_left hblt (Nat.mul_pos hsP_pos hsP_pos)
      exact Nat.lt_of_le_of_lt h1 h2
    rw [hsQ_eq, show sP ^ 3 = sP * sP * sP by simp [Nat.pow_succ, Nat.pow_zero]]
    exact hprod_lt
  have h2x1_extract : ∀ (cb : Nat → Nat) (hcb : ∀ k, k < len → cb k < P18_1),
      ((a2 * polyVal BR_MASK len cb) / sh) % BR_MASK = convCoeff len ca0 cb (len - 1) ∧
      (((a2 * polyVal BR_MASK len cb) / sh) / sP) % BR_MASK = convCoeff len ca1 cb (len - 1) := by
    intro cb hcb
    let caM : Nat → Nat → Nat := fun m => if m == 0 then ca0 else ca1
    have hcaM_lt : ∀ m k, k < len → caM m k < P18_1 := by
      intro m k hk; by_cases hm : m = 0 <;> simp [caM, hm, hca0 k hk, hca1 k hk]
    let lo : Nat → Nat := fun m => polyVal BR_MASK (len - 1) (convCoeff len (caM m) cb)
    let mid : Nat → Nat := fun m => convCoeff len (caM m) cb (len - 1)
    let hiF : Nat → Nat := fun m => polyVal BR_MASK (len - 1) (fun k => convCoeff len (caM m) cb (len + k))
    have hprod : a2 * polyVal BR_MASK len cb =
        0 + sumNat 2 (fun m => (lo m + mid m * sh + hiF m * (sh * BR_MASK)) * (sh * BR_MASK) ^ m) := by
      rw [Nat.zero_add, ← hsP_sh]
      unfold a2
      simp only [sumNat, Nat.zero_add, Nat.pow_zero, Nat.pow_one, Nat.mul_one, Nat.add_mul]
      rw [ha0, ha1, hsh_eq, hsP_eq]
      rw [Nat.mul_right_comm (polyVal BR_MASK len ca1) (BR_MASK ^ len)]
      rw [polyVal_mul_3part BR_MASK len hlen_pos ca0 cb, polyVal_mul_3part BR_MASK len hlen_pos ca1 cb]
      simp only [lo, mid, hiF, caM, beq_self_eq_true, show ((1 : Nat) == 0) = false from rfl,
        Bool.false_eq_true, ↓reduceIte, Nat.add_mul]
    have hlo0 : 0 + lo 0 < sh := by
      rw [Nat.zero_add, hsh_eq]
      apply polyVal_lt hBR_pos; intro k hk
      have h1 := convCoeff_le_count (hcaM_lt 0) hcb k
      have hklt : k < len := by omega
      simp only [hklt, ↓reduceIte] at h1
      have h2 : k + 1 ≤ len := by omega
      exact Nat.lt_of_le_of_lt (Nat.le_trans h1 (Nat.mul_le_mul_right _ h2)) hLDD
    have hpair : ∀ m, m + 1 < 2 → hiF m + lo (m + 1) < sh := by
      intro m _
      rw [hsh_eq]; unfold hiF lo; rw [← polyVal_add]
      apply polyVal_lt hBR_pos; intro k hk
      have h1 := convCoeff_le_count (hcaM_lt m) hcb (len + k)
      have h2 := convCoeff_le_count (hcaM_lt (m + 1)) hcb k
      have h1' : (if len + k < len then len + k + 1 else if len + k < 2 * len then 2 * len - 1 - (len + k) else 0) = len - 1 - k := by
        have ha1 : ¬(len + k < len) := by omega
        have ha2 : len + k < 2 * len := by omega
        simp only [ha1, ha2, ↓reduceIte]; omega
      have h2' : (if k < len then k + 1 else if k < 2 * len then 2 * len - 1 - k else 0) = k + 1 := by
        have hb1 : k < len := by omega
        simp only [hb1, ↓reduceIte]
      rw [h1'] at h1; rw [h2'] at h2
      have hsum : convCoeff len (caM m) cb (len + k) + convCoeff len (caM (m + 1)) cb k ≤
          (len - 1 - k) * (P18_1 * P18_1) + (k + 1) * (P18_1 * P18_1) := Nat.add_le_add h1 h2
      rw [← Nat.add_mul, show (len - 1 - k) + (k + 1) = len by omega] at hsum
      exact Nat.lt_of_le_of_lt hsum hLDD
    have hmid : ∀ m, m < 2 → mid m < BR_MASK := by
      intro m _
      have h1 := convCoeff_le_count (hcaM_lt m) hcb (len - 1)
      have hm1 : len - 1 < len := by omega
      simp only [hm1, ↓reduceIte, show len - 1 + 1 = len by omega] at h1
      exact Nat.lt_of_le_of_lt h1 hLDD
    have hk0 := kron_chain_extract sh BR_MASK hsh_pos hBR_pos 2 0 lo mid hiF 0 (by omega) hlo0 hpair hmid
    have hk1 := kron_chain_extract sh BR_MASK hsh_pos hBR_pos 2 1 lo mid hiF 0 (by omega) hlo0 hpair hmid
    rw [← hprod] at hk0 hk1
    simp only [Nat.pow_zero, Nat.div_one, Nat.pow_one, ← hsP_sh, mid, caM] at hk0 hk1
    exact ⟨hk0, hk1⟩
  have hsQ_pos : 0 < sQ := by rw [hsQ_eq]; exact Nat.pow_pos (by rw [hsP_eq]; exact Nat.pow_pos hBR_pos)
  have hb2_mul : a2 * b2 = a2 * polyVal BR_MASK len cb0 + (a2 * polyVal BR_MASK len cb1) * sQ := by
    unfold b2; rw [hb0, hb1, Nat.mul_add, Nat.mul_assoc]
  have hmod_sQ : a2 * b2 % sQ = a2 * polyVal BR_MASK len cb0 := by
    rw [hb2_mul, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (h2x1_lt cb0 hcb0)]
  have hdiv_sQ : a2 * b2 / sQ = a2 * polyVal BR_MASK len cb1 := by
    rw [hb2_mul, Nat.add_mul_div_right _ _ hsQ_pos, Nat.div_eq_of_lt (h2x1_lt cb0 hcb0), Nat.zero_add]
  have hq0_eq := h2x1_extract cb0 hcb0
  have hq1_eq := h2x1_extract cb1 hcb1
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hrow_extract (2 * q) (by omega) cb0 hcb0 hb0 (2 * p) (by omega) ca0 hca0 ha0]
    unfold q0; rw [hmod_sQ, hq0_eq.1]
  · rw [hrow_extract (2 * q) (by omega) cb0 hcb0 hb0 (2 * p + 1) (by omega) ca1 hca1 ha1]
    unfold q0; rw [hmod_sQ, hq0_eq.2]
  · rw [hrow_extract (2 * q + 1) (by omega) cb1 hcb1 hb1 (2 * p) (by omega) ca0 hca0 ha0]
    unfold q1; rw [hdiv_sQ, hq1_eq.1]
  · rw [hrow_extract (2 * q + 1) (by omega) cb1 hcb1 hb1 (2 * p + 1) (by omega) ca1 hca1 ha1]
    unfold q1; rw [hdiv_sQ, hq1_eq.2]

end BW16Half2
