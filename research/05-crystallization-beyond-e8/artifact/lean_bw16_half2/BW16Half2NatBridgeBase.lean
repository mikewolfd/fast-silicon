/-
  BW16Half2NatBridgeBase.lean
  ===========================
  Stage 2 of the pure-`Init` soundness bridge:
  Proves that `buildSymBaseNat k0Num32 = some sym` implies:
    `∃ base, assembleBaseBlocks34FWHT k0Num32 = some base ∧ SymBaseRel sym base`,
  and combines Stages 0–4 to prove the master soundness contract:
    `theorem checkOrbitCertFWHT_of_nat (cert : OrbitCert) : checkOrbitCertNat cert = true → checkOrbitCertFWHT cert = true`
-/
import BW16Half2NatBridgeBody

namespace BW16Half2

/-! ### 1. `SWAR16` Exact Packing, `unpack16Bin`, and Zero-Carry Additivity -/

def pack16_56 (c : Vec16 Nat) : Nat :=
  polyVal sh56_1 16 (fun k => c.get k)

theorem sh56_pow (r : Nat) (hr : r < 16) : sh56 r = sh56_1 ^ r := by
  match r with
  | 0 => rfl
  | 1 => exact (Nat.pow_one sh56_1).symm
  | 2 => exact pow_mul_nat 2 56 2
  | 3 => exact pow_mul_nat 2 56 3
  | 4 => exact pow_mul_nat 2 56 4
  | 5 => exact pow_mul_nat 2 56 5
  | 6 => exact pow_mul_nat 2 56 6
  | 7 => exact pow_mul_nat 2 56 7
  | 8 => exact pow_mul_nat 2 56 8
  | 9 => exact pow_mul_nat 2 56 9
  | 10 => exact pow_mul_nat 2 56 10
  | 11 => exact pow_mul_nat 2 56 11
  | 12 => exact pow_mul_nat 2 56 12
  | 13 => exact pow_mul_nat 2 56 13
  | 14 => exact pow_mul_nat 2 56 14
  | 15 => exact pow_mul_nat 2 56 15
  | _ + 16 => omega

theorem polyVal_extract {B L : Nat} (hB : 0 < B) (c : Nat → Nat) (hc : ∀ k, k < L → c k < B)
    (r : Nat) (hr : r < L) :
    (polyVal B L c / B ^ r) % B = c r := by
  unfold polyVal
  rw [show L = r + (L - r) by omega, sumNat_split r (L - r)]
  rw [show L - r = 1 + (L - r - 1) by omega, sumNat_split 1 (L - r - 1)]
  simp only [sumNat, Nat.zero_add, Nat.add_zero]
  have hlow : sumNat r (fun k => c k * B ^ k) < B ^ r := polyVal_lt hB (fun k hk => hc k (by omega))
  have hhi : sumNat (L - r - 1) (fun k => c (r + (1 + k)) * B ^ (r + (1 + k))) =
      sumNat (L - r - 1) (fun k => c (r + (1 + k)) * B ^ k) * B * B ^ r := by
    rw [← sumNat_mul_right, ← sumNat_mul_right]
    apply sumNat_congr; intro k _
    rw [Nat.pow_add, Nat.pow_add, Nat.pow_one]
    simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
  rw [hhi, ← Nat.add_assoc, Nat.add_assoc (sumNat r _), ← Nat.add_mul]
  rw [Nat.add_mul_div_right _ _ (Nat.pow_pos hB), Nat.div_eq_of_lt hlow, Nat.zero_add,
      Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (hc r hr)]

theorem polyVal_extract_top {B L : Nat} (hB : 0 < B) (c : Nat → Nat) (hc : ∀ k, k < L + 1 → c k < B) :
    polyVal B (L + 1) c / B ^ L = c L := by
  unfold polyVal
  simp only [sumNat]
  have hlow : sumNat L (fun k => c k * B ^ k) < B ^ L := polyVal_lt hB (fun k hk => hc k (by omega))
  rw [Nat.add_mul_div_right _ _ (Nat.pow_pos hB), Nat.div_eq_of_lt hlow, Nat.zero_add]

theorem pack16_56_add (a b : Vec16 Nat) :
    pack16_56 (Vec16.zipWith Nat.add a b) = pack16_56 a + pack16_56 b := by
  unfold pack16_56
  rw [← polyVal_add]
  unfold polyVal; apply sumNat_congr; intro k hk
  congr 1
  match k with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega

theorem pack16_56_zero : pack16_56 (Vec16.replicate 0) = 0 := by
  unfold pack16_56 polyVal
  have h := sumNat_congr (n := 16) (f := fun k => (Vec16.replicate 0).get k * sh56_1 ^ k) (g := fun _ => 0)
    (fun k _ => by rw [vec16_get_replicate, Nat.zero_mul])
  rw [h, sumNat_const, Nat.mul_zero]

theorem pack16_56_unit (r v : Nat) (hr : r < 16) :
    pack16_56 ((Vec16.replicate 0).set r v) = v * sh56 r := by
  rw [sh56_pow r hr]
  unfold pack16_56 polyVal
  have h := sumNat_congr (n := 16) (f := fun k => ((Vec16.replicate 0).set r v).get k * sh56_1 ^ k)
    (g := fun k => if r == k then v * sh56_1 ^ r else 0)
    (fun k hk => by
      rw [vec16_get_set _ r k v hr hk, vec16_get_replicate]
      by_cases hrk : r = k
      · subst hrk; simp
      · have hne : (r == k) = false := by
          cases hc : (r == k) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hrk
        simp [hne])
  rw [h]
  have hsum : ∀ (M m x : Nat), m < M → sumNat M (fun k => if m == k then x else 0) = x := by
    intro M m x hm
    induction M with
    | zero => omega
    | succ p ih =>
      simp only [sumNat]
      by_cases hmp : m = p
      · subst hmp
        have hz : sumNat m (fun k => if m == k then x else 0) = 0 := by
          have := sumNat_congr (n := m) (f := fun k => if m == k then x else 0) (g := fun _ => 0) (fun k hk => by
            have hne : (m == k) = false := by
              cases hc : (m == k) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
            simp only [hne, Bool.false_eq_true, ↓reduceIte])
          rw [this, sumNat_const, Nat.mul_zero]
        rw [hz]; simp only [beq_self_eq_true, ↓reduceIte, Nat.zero_add]
      · have hne : (m == p) = false := by
          cases hc : (m == p) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
        rw [ih (by omega)]; simp only [hne, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
  exact hsum 16 r (v * sh56_1 ^ r) hr

def Swar16Bound (B : Nat) (pn : SWAR16) : Prop :=
  ∃ cp cn : Vec16 Nat,
    (∀ r < 16, cp.get r ≤ B ∧ cn.get r ≤ B) ∧
    pn.1 = pack16_56 cp ∧ pn.2 = pack16_56 cn

theorem swar16Bound_zero : Swar16Bound 0 swar16Zero :=
  ⟨Vec16.replicate 0, Vec16.replicate 0,
   fun r _ => by simp [vec16_get_replicate], pack16_56_zero.symm, pack16_56_zero.symm⟩

theorem swar16Bound_mono {B1 B2 : Nat} {pn : SWAR16} (h : B1 ≤ B2) (hb : Swar16Bound B1 pn) :
    Swar16Bound B2 pn := by
  rcases hb with ⟨cp, cn, hle, hp, hn⟩
  exact ⟨cp, cn, fun r hr => ⟨Nat.le_trans (hle r hr).1 h, Nat.le_trans (hle r hr).2 h⟩, hp, hn⟩

theorem swar16Bound_add {B1 B2 : Nat} {pn1 pn2 : SWAR16}
    (h1 : Swar16Bound B1 pn1) (h2 : Swar16Bound B2 pn2) :
    Swar16Bound (B1 + B2) (pn1.1 + pn2.1, pn1.2 + pn2.2) := by
  rcases h1 with ⟨cp1, cn1, hl1, hp1, hn1⟩
  rcases h2 with ⟨cp2, cn2, hl2, hp2, hn2⟩
  refine ⟨Vec16.zipWith Nat.add cp1 cp2, Vec16.zipWith Nat.add cn1 cn2, ?_, ?_, ?_⟩
  · intro r hr
    have hz : ∀ (a b : Vec16 Nat), (Vec16.zipWith Nat.add a b).get r = a.get r + b.get r := by
      intro a b; match r with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
    rw [hz, hz]
    exact ⟨Nat.add_le_add (hl1 r hr).1 (hl2 r hr).1, Nat.add_le_add (hl1 r hr).2 (hl2 r hr).2⟩
  · simp [hp1, hp2, pack16_56_add]
  · simp [hn1, hn2, pack16_56_add]

theorem swar16Bound_add_single {B D : Nat} {pn : SWAR16} (r vp vn : Nat)
    (hr : r < 16) (hvp : vp ≤ D) (hvn : vn ≤ D) (hb : Swar16Bound B pn) :
    Swar16Bound (B + D) (pn.1 + vp * sh56 r, pn.2 + vn * sh56 r) := by
  have hu : Swar16Bound D (vp * sh56 r, vn * sh56 r) := by
    refine ⟨(Vec16.replicate 0).set r vp, (Vec16.replicate 0).set r vn, ?_,
            (pack16_56_unit r vp hr).symm, (pack16_56_unit r vn hr).symm⟩
    intro k hk
    rw [vec16_get_set _ r k vp hr hk, vec16_get_set _ r k vn hr hk, vec16_get_replicate]
    split <;> omega
  exact swar16Bound_add hb hu

def Mask16Bound (M : Nat) (omask : Nat) : Prop :=
  ∃ m : Vec16 Nat, (∀ r < 16, m.get r ≤ M) ∧ omask = pack16_56 m

theorem swar16Bound_add_mask {B D M scale : Nat} {pn : SWAR16} {omask : Nat} (v : P2)
    (hvp : v.p ≤ D) (hvn : v.n ≤ D) (hm : Mask16Bound M omask) (hb : Swar16Bound B pn) :
    Swar16Bound (B + scale * D * M) (pn.1 + (scale * v.p) * omask, pn.2 + (scale * v.n) * omask) := by
  rcases hm with ⟨m, hmle, rfl⟩
  have hmul : ∀ c : Nat, c * pack16_56 m = pack16_56 (m.map (fun x => c * x)) := by
    intro c
    unfold pack16_56 polyVal
    rw [← sumNat_mul_left]
    apply sumNat_congr; intro k hk
    dsimp only; rw [vec16_get_map, Nat.mul_assoc]
  have hu : Swar16Bound (scale * D * M) ((scale * v.p) * pack16_56 m, (scale * v.n) * pack16_56 m) := by
    refine ⟨m.map (fun x => (scale * v.p) * x), m.map (fun x => (scale * v.n) * x), ?_,
            hmul (scale * v.p), hmul (scale * v.n)⟩
    intro r hr
    rw [vec16_get_map, vec16_get_map]
    exact ⟨Nat.mul_le_mul (Nat.mul_le_mul_left scale hvp) (hmle r hr),
           Nat.mul_le_mul (Nat.mul_le_mul_left scale hvn) (hmle r hr)⟩
  exact swar16Bound_add hb hu

theorem swar16ToVec16I_getNat (pn : SWAR16) (r : Nat) (hr : r < 16) :
    (swar16ToVec16I pn).getNat r =
      if r < 15 then
        Int.ofNat ((pn.1 / sh56 r) % sh56_1) - Int.ofNat ((pn.2 / sh56 r) % sh56_1)
      else
        Int.ofNat (pn.1 / sh56_15) - Int.ofNat (pn.2 / sh56_15) := by
  rcases pn with ⟨p, n⟩
  unfold swar16ToVec16I
  by_cases hz : p = 0 ∧ n = 0
  · rcases hz with ⟨rfl, rfl⟩
    have hb : ((0 == 0) && (0 == 0)) = true := rfl
    simp only [hb, ↓reduceIte, zeroVec16I]
    match r with
    | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14 => simp [Vec16I.getNat]
    | 15 => simp [Vec16I.getNat]
    | _ + 16 => omega
  · have hb : ((p == 0) && (n == 0)) = false := by
      cases hc : ((p == 0) && (n == 0)) with
      | false => rfl
      | true =>
        simp only [Bool.and_eq_true, beq_iff_eq] at hc
        exact absurd hc hz
    simp only [hb, Bool.false_eq_true, ↓reduceIte, swar16LaneDiff]
    by_cases h15 : r < 15
    · simp only [h15, ↓reduceIte]
      match r with
      | 0 => rw [show sh56 0 = 1 from rfl, Nat.div_one, Nat.div_one]; rfl
      | 1|2|3|4|5|6|7|8|9|10|11|12|13|14 => rfl
      | _ + 15 => omega
    · have hr15 : r = 15 := by omega
      subst hr15
      simp only [h15, ↓reduceIte]; rfl

theorem swar16ToVec16I_of_bound {B : Nat} {pn : SWAR16} {cp cn : Vec16 Nat}
    (hB : B < sh56_1) (hle : ∀ r < 16, cp.get r ≤ B ∧ cn.get r ≤ B)
    (hp : pn.1 = pack16_56 cp) (hn : pn.2 = pack16_56 cn) (r : Nat) (hr : r < 16) :
    (swar16ToVec16I pn).getNat r = Int.ofNat (cp.get r) - Int.ofNat (cn.get r) := by
  rw [swar16ToVec16I_getNat pn r hr, hp, hn]
  have hsh1_pos : 0 < sh56_1 := by unfold sh56_1; exact Nat.pow_pos (by omega)
  have hcp : ∀ k < 16, cp.get k < sh56_1 := fun k hk => Nat.lt_of_le_of_lt (hle k hk).1 hB
  have hcn : ∀ k < 16, cn.get k < sh56_1 := fun k hk => Nat.lt_of_le_of_lt (hle k hk).2 hB
  by_cases h15 : r < 15
  · simp only [h15, ↓reduceIte, sh56_pow r hr]
    unfold pack16_56
    rw [polyVal_extract hsh1_pos (fun k => cp.get k) hcp r hr,
        polyVal_extract hsh1_pos (fun k => cn.get k) hcn r hr]
  · have hr15 : r = 15 := by omega
    subst hr15
    simp only [h15, ↓reduceIte, show sh56_15 = sh56_1 ^ 15 from sh56_pow 15 (by omega)]
    unfold pack16_56
    rw [polyVal_extract_top hsh1_pos (fun k => cp.get k) hcp,
        polyVal_extract_top hsh1_pos (fun k => cn.get k) hcn]

theorem swar16ToVec16I_add {B1 B2 : Nat} {pn1 pn2 : SWAR16}
    (h1 : Swar16Bound B1 pn1) (h2 : Swar16Bound B2 pn2) (hsum : B1 + B2 < sh56_1) :
    swar16ToVec16I (pn1.1 + pn2.1, pn1.2 + pn2.2) =
      Vec16I.add (swar16ToVec16I pn1) (swar16ToVec16I pn2) := by
  rcases h1 with ⟨cp1, cn1, hl1, hp1, hn1⟩
  rcases h2 with ⟨cp2, cn2, hl2, hp2, hn2⟩
  have hadd := swar16Bound_add (⟨cp1, cn1, hl1, hp1, hn1⟩ : Swar16Bound B1 pn1)
                               (⟨cp2, cn2, hl2, hp2, hn2⟩ : Swar16Bound B2 pn2)
  have hcoord : ∀ r < 16,
      (swar16ToVec16I (pn1.1 + pn2.1, pn1.2 + pn2.2)).getNat r =
      (Vec16I.add (swar16ToVec16I pn1) (swar16ToVec16I pn2)).getNat r := by
    intro r hr
    have hsum_v := @swar16ToVec16I_of_bound (B1 + B2) (pn1.1 + pn2.1, pn1.2 + pn2.2)
      (Vec16.zipWith Nat.add cp1 cp2) (Vec16.zipWith Nat.add cn1 cn2) hsum
      (fun k hk => by
        have hz : ∀ (a b : Vec16 Nat), (Vec16.zipWith Nat.add a b).get k = a.get k + b.get k := by
          intro a b; match k with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
        rw [hz, hz]
        exact ⟨Nat.add_le_add (hl1 k hk).1 (hl2 k hk).1, Nat.add_le_add (hl1 k hk).2 (hl2 k hk).2⟩)
      (by dsimp only; rw [hp1, hp2, pack16_56_add]) (by dsimp only; rw [hn1, hn2, pack16_56_add]) r hr
    have hv1 := swar16ToVec16I_of_bound (by omega) hl1 hp1 hn1 r hr
    have hv2 := swar16ToVec16I_of_bound (by omega) hl2 hp2 hn2 r hr
    have hadd_get : ∀ (u v : Vec16I), (Vec16I.add u v).getNat r = u.getNat r + v.getNat r := by
      intro u v; match r with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
    have hzip : ∀ (a b : Vec16 Nat), (Vec16.zipWith Nat.add a b).get r = a.get r + b.get r := by
      intro a b; match r with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
    rw [hsum_v, hadd_get, hv1, hv2, hzip, hzip]
    simp only [Int.ofNat_eq_natCast, Int.natCast_add]; omega
  cases a : swar16ToVec16I (pn1.1 + pn2.1, pn1.2 + pn2.2)
  cases b : Vec16I.add (swar16ToVec16I pn1) (swar16ToVec16I pn2)
  have hc := fun r hr => by rw [a, b] at hcoord; exact hcoord r hr
  have h0 := hc 0 (by omega); have h1 := hc 1 (by omega); have h2 := hc 2 (by omega); have h3 := hc 3 (by omega)
  have h4 := hc 4 (by omega); have h5 := hc 5 (by omega); have h6 := hc 6 (by omega); have h7 := hc 7 (by omega)
  have h8 := hc 8 (by omega); have h9 := hc 9 (by omega); have h10 := hc 10 (by omega); have h11 := hc 11 (by omega)
  have h12 := hc 12 (by omega); have h13 := hc 13 (by omega); have h14 := hc 14 (by omega); have h15 := hc 15 (by omega)
  simp only [Vec16I.getNat] at h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15
  simp only [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]

theorem sh56_mul (a b : Nat) (hab : a + b < 16) : sh56 a * sh56 b = sh56 (a + b) := by
  rw [sh56_pow a (by omega), sh56_pow b (by omega), sh56_pow (a + b) hab, ← Nat.pow_add]

private theorem sh56_p2  : sh56_2  = sh56_1 ^ 2  := pow_mul_nat 2 56 2
private theorem sh56_p3  : sh56_3  = sh56_1 ^ 3  := pow_mul_nat 2 56 3
private theorem sh56_p4  : sh56_4  = sh56_1 ^ 4  := pow_mul_nat 2 56 4
private theorem sh56_p5  : sh56_5  = sh56_1 ^ 5  := pow_mul_nat 2 56 5
private theorem sh56_p6  : sh56_6  = sh56_1 ^ 6  := pow_mul_nat 2 56 6
private theorem sh56_p7  : sh56_7  = sh56_1 ^ 7  := pow_mul_nat 2 56 7
private theorem sh56_p8  : sh56_8  = sh56_1 ^ 8  := pow_mul_nat 2 56 8
private theorem sh56_p9  : sh56_9  = sh56_1 ^ 9  := pow_mul_nat 2 56 9
private theorem sh56_p10 : sh56_10 = sh56_1 ^ 10 := pow_mul_nat 2 56 10
private theorem sh56_p11 : sh56_11 = sh56_1 ^ 11 := pow_mul_nat 2 56 11
private theorem sh56_p12 : sh56_12 = sh56_1 ^ 12 := pow_mul_nat 2 56 12
private theorem sh56_p13 : sh56_13 = sh56_1 ^ 13 := pow_mul_nat 2 56 13
private theorem sh56_p14 : sh56_14 = sh56_1 ^ 14 := pow_mul_nat 2 56 14
private theorem sh56_p15 : sh56_15 = sh56_1 ^ 15 := pow_mul_nat 2 56 15

private theorem sh56_h2  : sh56_2 = sh56_1 * sh56_1 := by rw [sh56_p2, Nat.pow_succ, Nat.pow_one]
private theorem sh56_h3  : sh56_2 * sh56_1 = sh56_3 := by rw [sh56_p2, sh56_p3, ← Nat.pow_succ]
private theorem sh56_h4  : sh56_4 = sh56_2 * sh56_2 := by rw [sh56_p4, sh56_p2, ← Nat.pow_add]
private theorem sh56_h5  : sh56_4 * sh56_1 = sh56_5 := by rw [sh56_p4, sh56_p5, ← Nat.pow_succ]
private theorem sh56_h6  : sh56_4 * sh56_2 = sh56_6 := by rw [sh56_p4, sh56_p2, sh56_p6, ← Nat.pow_add]
private theorem sh56_h7  : sh56_4 * sh56_2 * sh56_1 = sh56_7 := by rw [sh56_h6, sh56_p6, sh56_p7, ← Nat.pow_succ]
private theorem sh56_h8  : sh56_8 = sh56_4 * sh56_4 := by rw [sh56_p8, sh56_p4, ← Nat.pow_add]
private theorem sh56_h9  : sh56_8 * sh56_1 = sh56_9 := by rw [sh56_p8, sh56_p9, ← Nat.pow_succ]
private theorem sh56_h10 : sh56_8 * sh56_2 = sh56_10 := by rw [sh56_p8, sh56_p2, sh56_p10, ← Nat.pow_add]
private theorem sh56_h11 : sh56_8 * sh56_2 * sh56_1 = sh56_11 := by rw [sh56_h10, sh56_p10, sh56_p11, ← Nat.pow_succ]
private theorem sh56_h12 : sh56_8 * sh56_4 = sh56_12 := by rw [sh56_p8, sh56_p4, sh56_p12, ← Nat.pow_add]
private theorem sh56_h13 : sh56_8 * sh56_4 * sh56_1 = sh56_13 := by rw [sh56_h12, sh56_p12, sh56_p13, ← Nat.pow_succ]
private theorem sh56_h14 : sh56_8 * sh56_4 * sh56_2 = sh56_14 := by rw [sh56_h12, sh56_p12, sh56_p2, sh56_p14, ← Nat.pow_add]
private theorem sh56_h15 : sh56_8 * sh56_4 * sh56_2 * sh56_1 = sh56_15 := by rw [sh56_h14, sh56_p14, sh56_p15, ← Nat.pow_succ]
private theorem sh56_d12 : sh56_1 ∣ sh56_2 := by rw [sh56_h2]; exact Nat.dvd_mul_right _ _
private theorem sh56_d24 : sh56_2 ∣ sh56_4 := by rw [sh56_h4]; exact Nat.dvd_mul_right _ _
private theorem sh56_d48 : sh56_4 ∣ sh56_8 := by rw [sh56_h8]; exact Nat.dvd_mul_right _ _
private theorem sh56_d14 : sh56_1 ∣ sh56_4 := Nat.dvd_trans sh56_d12 sh56_d24
private theorem sh56_d18 : sh56_1 ∣ sh56_8 := Nat.dvd_trans sh56_d14 sh56_d48
private theorem sh56_d28 : sh56_2 ∣ sh56_8 := Nat.dvd_trans sh56_d24 sh56_d48

private theorem vget0  {α} (v : Vec16 α) : v.get 0  = v.e0  := rfl
private theorem vget1  {α} (v : Vec16 α) : v.get 1  = v.e1  := rfl
private theorem vget2  {α} (v : Vec16 α) : v.get 2  = v.e2  := rfl
private theorem vget3  {α} (v : Vec16 α) : v.get 3  = v.e3  := rfl
private theorem vget4  {α} (v : Vec16 α) : v.get 4  = v.e4  := rfl
private theorem vget5  {α} (v : Vec16 α) : v.get 5  = v.e5  := rfl
private theorem vget6  {α} (v : Vec16 α) : v.get 6  = v.e6  := rfl
private theorem vget7  {α} (v : Vec16 α) : v.get 7  = v.e7  := rfl
private theorem vget8  {α} (v : Vec16 α) : v.get 8  = v.e8  := rfl
private theorem vget9  {α} (v : Vec16 α) : v.get 9  = v.e9  := rfl
private theorem vget10 {α} (v : Vec16 α) : v.get 10 = v.e10 := rfl
private theorem vget11 {α} (v : Vec16 α) : v.get 11 = v.e11 := rfl
private theorem vget12 {α} (v : Vec16 α) : v.get 12 = v.e12 := rfl
private theorem vget13 {α} (v : Vec16 α) : v.get 13 = v.e13 := rfl
private theorem vget14 {α} (v : Vec16 α) : v.get 14 = v.e14 := rfl
private theorem vget15 {α} (v : Vec16 α) : v.get 15 = v.e15 := rfl

theorem unpack16Bin_get (x r : Nat) (hr : r < 16) :
    (unpack16Bin x).get r = if r < 15 then (x / sh56 r) % sh56_1 else x / sh56_15 := by
  unfold unpack16Bin
  by_cases hx : x = 0
  · subst hx
    have h0 : Nat.beq 0 0 = true := rfl
    simp only [h0, vec16_get_replicate]
    split <;> simp
  · have hne : Nat.beq x 0 = false := by
      cases hc : Nat.beq x 0 with | false => rfl | true => exact absurd ((nat_beq_iff _ _).mp hc) hx
    rw [hne]
    match r with
    | 0 =>
      rw [vget0, show sh56 0 = 1 from rfl, Nat.div_one, if_pos (by decide)]
      dsimp only
      rw [Nat.mod_mod_of_dvd _ sh56_d24, Nat.mod_mod_of_dvd _ sh56_d28, Nat.mod_mod_of_dvd _ sh56_d12]
    | 1 =>
      rw [vget1, show sh56 1 = sh56_1 from rfl, if_pos (by decide)]
      dsimp only
      rw [Nat.mod_mod_of_dvd _ sh56_d24, Nat.mod_mod_of_dvd _ sh56_d28, sh56_h2, Nat.mod_mul_right_div_self]
    | 2 =>
      rw [vget2, show sh56 2 = sh56_2 from rfl, if_pos (by decide)]
      dsimp only
      rw [Nat.mod_mod_of_dvd _ sh56_d48, sh56_h4, Nat.mod_mul_right_div_self, Nat.mod_mod_of_dvd _ sh56_d12]
    | 3 =>
      rw [vget3, show sh56 3 = sh56_3 from rfl, if_pos (by decide)]
      dsimp only
      rw [Nat.mod_mod_of_dvd _ sh56_d48, sh56_h4, Nat.mod_mul_right_div_self, sh56_h2, Nat.mod_mul_right_div_self,
          Nat.div_div_eq_div_mul, ← sh56_h2, sh56_h3]
    | 4 =>
      rw [vget4, show sh56 4 = sh56_4 from rfl, if_pos (by decide)]
      dsimp only
      rw [Nat.mod_mod_of_dvd _ sh56_d12, sh56_h8, Nat.mod_mul_right_div_self, Nat.mod_mod_of_dvd _ sh56_d14]
    | 5 =>
      rw [vget5, show sh56 5 = sh56_5 from rfl, if_pos (by decide)]
      dsimp only
      rw [sh56_h8, Nat.mod_mul_right_div_self, Nat.mod_mod_of_dvd _ sh56_d24, sh56_h2, Nat.mod_mul_right_div_self,
          Nat.div_div_eq_div_mul, sh56_h5]
    | 6 =>
      rw [vget6, show sh56 6 = sh56_6 from rfl, if_pos (by decide)]
      dsimp only
      rw [sh56_h8, Nat.mod_mul_right_div_self, sh56_h4, Nat.mod_mul_right_div_self, Nat.mod_mod_of_dvd _ sh56_d12,
          Nat.div_div_eq_div_mul, ← sh56_h4, sh56_h6]
    | 7 =>
      rw [vget7, show sh56 7 = sh56_7 from rfl, if_pos (by decide)]
      dsimp only
      rw [sh56_h8, Nat.mod_mul_right_div_self, sh56_h4, Nat.mod_mul_right_div_self, sh56_h2, Nat.mod_mul_right_div_self,
          Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, ← Nat.mul_assoc, ← sh56_h2, ← sh56_h4, sh56_h7]
    | 8 =>
      rw [vget8, show sh56 8 = sh56_8 from rfl, if_pos (by decide)]
      dsimp only
      rw [Nat.mod_mod_of_dvd _ sh56_d24, Nat.mod_mod_of_dvd _ sh56_d12]
    | 9 =>
      rw [vget9, show sh56 9 = sh56_9 from rfl, if_pos (by decide)]
      dsimp only
      rw [Nat.mod_mod_of_dvd _ sh56_d24, sh56_h2, Nat.mod_mul_right_div_self, Nat.div_div_eq_div_mul, sh56_h9]
    | 10 =>
      rw [vget10, show sh56 10 = sh56_10 from rfl, if_pos (by decide)]
      dsimp only
      rw [sh56_h4, Nat.mod_mul_right_div_self, Nat.mod_mod_of_dvd _ sh56_d12, Nat.div_div_eq_div_mul, sh56_h10]
    | 11 =>
      rw [vget11, show sh56 11 = sh56_11 from rfl, if_pos (by decide)]
      dsimp only
      rw [sh56_h4, Nat.mod_mul_right_div_self, sh56_h2, Nat.mod_mul_right_div_self,
          Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, ← Nat.mul_assoc, ← sh56_h2, sh56_h11]
    | 12 =>
      rw [vget12, show sh56 12 = sh56_12 from rfl, if_pos (by decide)]
      dsimp only
      rw [Nat.mod_mod_of_dvd _ sh56_d12, Nat.div_div_eq_div_mul, sh56_h12]
    | 13 =>
      rw [vget13, show sh56 13 = sh56_13 from rfl, if_pos (by decide)]
      dsimp only
      rw [sh56_h2, Nat.mod_mul_right_div_self, Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, ← Nat.mul_assoc, sh56_h13]
    | 14 =>
      rw [vget14, show sh56 14 = sh56_14 from rfl, if_pos (by decide)]
      dsimp only
      rw [Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, ← Nat.mul_assoc, sh56_h14]
    | 15 =>
      rw [vget15, if_neg (by decide)]
      dsimp only
      rw [Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, ← Nat.mul_assoc, ← Nat.mul_assoc, sh56_h15]
    | _ + 16 => omega

theorem unpack1SwarBiased_sound (pn : SWAR16) (v : Vec16 Nat)
    (h : unpack1SwarBiased pn = some v) :
    ∀ r < 16, (v.get r : Int) - PB_BIAS_INT = (swar16ToVec16I pn).getNat r := by
  rcases pn with ⟨p, n⟩
  unfold unpack1SwarBiased at h
  dsimp only at h
  cases hz : (Nat.beq p 0 && Nat.beq n 0) with
  | true =>
    rw [hz] at h
    injection h with h'; subst h'
    simp only [Bool.and_eq_true, Nat.beq_eq] at hz
    rcases hz with ⟨rfl, rfl⟩
    intro r hr
    rw [swar16ToVec16I_getNat (0, 0) r hr]
    unfold zeroBiased16; rw [vec16_get_replicate]
    split <;> simp [PB_BIAS_INT]
  | false =>
    rw [hz] at h
    dsimp only at h
    cases hble :
      (Nat.ble (unpack16Bin n).e0 PB_BIAS_NAT && Nat.ble (unpack16Bin n).e1 PB_BIAS_NAT &&
       Nat.ble (unpack16Bin n).e2 PB_BIAS_NAT && Nat.ble (unpack16Bin n).e3 PB_BIAS_NAT &&
       Nat.ble (unpack16Bin n).e4 PB_BIAS_NAT && Nat.ble (unpack16Bin n).e5 PB_BIAS_NAT &&
       Nat.ble (unpack16Bin n).e6 PB_BIAS_NAT && Nat.ble (unpack16Bin n).e7 PB_BIAS_NAT &&
       Nat.ble (unpack16Bin n).e8 PB_BIAS_NAT && Nat.ble (unpack16Bin n).e9 PB_BIAS_NAT &&
       Nat.ble (unpack16Bin n).e10 PB_BIAS_NAT && Nat.ble (unpack16Bin n).e11 PB_BIAS_NAT &&
       Nat.ble (unpack16Bin n).e12 PB_BIAS_NAT && Nat.ble (unpack16Bin n).e13 PB_BIAS_NAT &&
       Nat.ble (unpack16Bin n).e14 PB_BIAS_NAT && Nat.ble (unpack16Bin n).e15 PB_BIAS_NAT) with
    | false => rw [hble] at h; contradiction
    | true =>
      rw [hble] at h
      injection h with h'; subst h'
      simp only [Bool.and_eq_true, Nat.ble_eq] at hble
      intro r hr
      rw [swar16ToVec16I_getNat (p, n) r hr]
      have hp := unpack16Bin_get p r hr
      have hn := unpack16Bin_get n r hr
      have hle_r : (unpack16Bin n).get r ≤ PB_BIAS_NAT := by
        match r with
        | 0 => exact hble.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1 | 1 => exact hble.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
        | 2 => exact hble.1.1.1.1.1.1.1.1.1.1.1.1.1.2   | 3 => exact hble.1.1.1.1.1.1.1.1.1.1.1.1.2
        | 4 => exact hble.1.1.1.1.1.1.1.1.1.1.1.2       | 5 => exact hble.1.1.1.1.1.1.1.1.1.1.2
        | 6 => exact hble.1.1.1.1.1.1.1.1.1.2           | 7 => exact hble.1.1.1.1.1.1.1.1.2
        | 8 => exact hble.1.1.1.1.1.1.1.2               | 9 => exact hble.1.1.1.1.1.1.2
        | 10 => exact hble.1.1.1.1.1.2                  | 11 => exact hble.1.1.1.1.2
        | 12 => exact hble.1.1.1.2                      | 13 => exact hble.1.1.2
        | 14 => exact hble.1.2                          | 15 => exact hble.2
        | _ + 16 => omega
      have hget : (⟨(unpack16Bin p).e0 + PB_BIAS_NAT - (unpack16Bin n).e0,
                    (unpack16Bin p).e1 + PB_BIAS_NAT - (unpack16Bin n).e1,
                    (unpack16Bin p).e2 + PB_BIAS_NAT - (unpack16Bin n).e2,
                    (unpack16Bin p).e3 + PB_BIAS_NAT - (unpack16Bin n).e3,
                    (unpack16Bin p).e4 + PB_BIAS_NAT - (unpack16Bin n).e4,
                    (unpack16Bin p).e5 + PB_BIAS_NAT - (unpack16Bin n).e5,
                    (unpack16Bin p).e6 + PB_BIAS_NAT - (unpack16Bin n).e6,
                    (unpack16Bin p).e7 + PB_BIAS_NAT - (unpack16Bin n).e7,
                    (unpack16Bin p).e8 + PB_BIAS_NAT - (unpack16Bin n).e8,
                    (unpack16Bin p).e9 + PB_BIAS_NAT - (unpack16Bin n).e9,
                    (unpack16Bin p).e10 + PB_BIAS_NAT - (unpack16Bin n).e10,
                    (unpack16Bin p).e11 + PB_BIAS_NAT - (unpack16Bin n).e11,
                    (unpack16Bin p).e12 + PB_BIAS_NAT - (unpack16Bin n).e12,
                    (unpack16Bin p).e13 + PB_BIAS_NAT - (unpack16Bin n).e13,
                    (unpack16Bin p).e14 + PB_BIAS_NAT - (unpack16Bin n).e14,
                    (unpack16Bin p).e15 + PB_BIAS_NAT - (unpack16Bin n).e15⟩ : Vec16 Nat).get r =
                  (unpack16Bin p).get r + PB_BIAS_NAT - (unpack16Bin n).get r := by
        match r with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
      rw [hget, hp, hn]
      rw [hn] at hle_r
      unfold PB_BIAS_INT
      by_cases h15 : r < 15 <;> simp only [h15, ↓reduceIte, Int.ofNat_eq_natCast] at hle_r ⊢
      · rw [Int.natCast_sub (Nat.le_trans hle_r (Nat.le_add_left _ _)), Int.natCast_add]; omega
      · rw [Int.natCast_sub (Nat.le_trans hle_r (Nat.le_add_left _ _)), Int.natCast_add]; omega

/-! ### 2. `BaseAcc` Additivity, Boundedness, and Unpack Preservation -/

def BaseAccNat.toBaseAcc (st : BaseAccNat) : BaseAcc :=
  { m0Sh   := Int.ofNat st.m0Sh.p - Int.ofNat st.m0Sh.n,
    gSh    := st.gSh, m0 := st.m0, qab := st.qab,
    g3Tri  := st.g3Tri, g3Out2 := st.g3Out2, g3Out3 := st.g3Out3,
    s4Tri  := st.s4Tri, s4Out2 := st.s4Out2, s4Out3 := st.s4Out3, s4Out4 := st.s4Out4 }

def swar16AddPair (a b : SWAR16) : SWAR16 := (a.1 + b.1, a.2 + b.2)

def BaseAccAdd (a b : BaseAcc) : BaseAcc :=
  { m0Sh   := a.m0Sh + b.m0Sh,
    gSh    := swar16AddPair a.gSh b.gSh,
    m0     := Vec16.zipWith swar16AddPair a.m0 b.m0,
    qab    := Vec16.zipWith swar16AddPair a.qab b.qab,
    g3Tri  := Vec16.zipWith (Vec16.zipWith swar16AddPair) a.g3Tri b.g3Tri,
    g3Out2 := Vec16.zipWith swar16AddPair a.g3Out2 b.g3Out2,
    g3Out3 := swar16AddPair a.g3Out3 b.g3Out3,
    s4Tri  := Vec16.zipWith (Vec16.zipWith (Vec16.zipWith swar16AddPair)) a.s4Tri b.s4Tri,
    s4Out2 := Vec16.zipWith (Vec16.zipWith swar16AddPair) a.s4Out2 b.s4Out2,
    s4Out3 := Vec16.zipWith swar16AddPair a.s4Out3 b.s4Out3,
    s4Out4 := swar16AddPair a.s4Out4 b.s4Out4 }

def Vec16SwarBound (B : Nat) (v : Vec16 SWAR16) : Prop :=
  ∀ i < 16, Swar16Bound B (v.get i)

def Mat16SwarBound (B : Nat) (m : Vec16 (Vec16 SWAR16)) : Prop :=
  ∀ i < 16, Vec16SwarBound B (m.get i)

def Ten16SwarBound (B : Nat) (t : Vec16 (Vec16 (Vec16 SWAR16))) : Prop :=
  ∀ i < 16, Mat16SwarBound B (t.get i)

structure BaseAccBounded (B : Nat) (st : BaseAcc) : Prop where
  gSh    : Swar16Bound B st.gSh
  m0     : Vec16SwarBound B st.m0
  qab    : Vec16SwarBound B st.qab
  g3Tri  : Mat16SwarBound B st.g3Tri
  g3Out2 : Vec16SwarBound B st.g3Out2
  g3Out3 : Swar16Bound B st.g3Out3
  s4Tri  : Ten16SwarBound B st.s4Tri
  s4Out2 : Mat16SwarBound B st.s4Out2
  s4Out3 : Vec16SwarBound B st.s4Out3
  s4Out4 : Swar16Bound B st.s4Out4

theorem baseAccBounded_empty : BaseAccBounded 0 BaseAcc.empty := by
  refine ⟨swar16Bound_zero, ?_, ?_, ?_, ?_, swar16Bound_zero, ?_, ?_, ?_, swar16Bound_zero⟩
  · intro i _; simp [BaseAcc.empty, vec16_get_replicate, swar16Bound_zero]
  · intro i _; simp [BaseAcc.empty, vec16_get_replicate, swar16Bound_zero]
  · intro i _ j _; simp [BaseAcc.empty, vec16_get_replicate, swar16Bound_zero]
  · intro i _; simp [BaseAcc.empty, vec16_get_replicate, swar16Bound_zero]
  · intro i _ j _ k _; simp [BaseAcc.empty, vec16_get_replicate, swar16Bound_zero]
  · intro i _ j _; simp [BaseAcc.empty, vec16_get_replicate, swar16Bound_zero]
  · intro i _; simp [BaseAcc.empty, vec16_get_replicate, swar16Bound_zero]

theorem baseAccBounded_add {B1 B2 : Nat} {a b : BaseAcc}
    (ha : BaseAccBounded B1 a) (hb : BaseAccBounded B2 b) :
    BaseAccBounded (B1 + B2) (BaseAccAdd a b) := by
  have hz : ∀ {α β γ : Type} (f : α → β → γ) (u : Vec16 α) (v : Vec16 β) (i : Nat),
      i < 16 → (Vec16.zipWith f u v).get i = f (u.get i) (v.get i) := by
    intro _ _ _ f u v i hi
    match i with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
  unfold BaseAccAdd
  refine ⟨swar16Bound_add ha.gSh hb.gSh, ?_, ?_, ?_, ?_, swar16Bound_add ha.g3Out3 hb.g3Out3,
          ?_, ?_, ?_, swar16Bound_add ha.s4Out4 hb.s4Out4⟩
  · intro i hi; rw [hz _ _ _ i hi]; exact swar16Bound_add (ha.m0 i hi) (hb.m0 i hi)
  · intro i hi; rw [hz _ _ _ i hi]; exact swar16Bound_add (ha.qab i hi) (hb.qab i hi)
  · intro i hi j hj; rw [hz _ _ _ i hi, hz _ _ _ j hj]; exact swar16Bound_add (ha.g3Tri i hi j hj) (hb.g3Tri i hi j hj)
  · intro i hi; rw [hz _ _ _ i hi]; exact swar16Bound_add (ha.g3Out2 i hi) (hb.g3Out2 i hi)
  · intro i hi j hj k hk; rw [hz _ _ _ i hi, hz _ _ _ j hj, hz _ _ _ k hk]
    exact swar16Bound_add (ha.s4Tri i hi j hj k hk) (hb.s4Tri i hi j hj k hk)
  · intro i hi j hj; rw [hz _ _ _ i hi, hz _ _ _ j hj]; exact swar16Bound_add (ha.s4Out2 i hi j hj) (hb.s4Out2 i hi j hj)
  · intro i hi; rw [hz _ _ _ i hi]; exact swar16Bound_add (ha.s4Out3 i hi) (hb.s4Out3 i hi)

theorem baseAccAdd_unpack {B1 B2 : Nat} {a b : BaseAcc}
    (ha : BaseAccBounded B1 a) (hb : BaseAccBounded B2 b) (hsum : B1 + B2 < sh56_1) :
    (BaseAccAdd a b).unpack = addBaseBlocks34 a.unpack b.unpack := by
  have hz : ∀ {α β γ : Type} (f : α → β → γ) (u : Vec16 α) (v : Vec16 β) (i : Nat),
      i < 16 → (Vec16.zipWith f u v).get i = f (u.get i) (v.get i) := by
    intro _ _ _ f u v i hi
    match i with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
  have hv1 : ∀ (u v : Vec16 SWAR16), Vec16SwarBound B1 u → Vec16SwarBound B2 v →
      (Vec16.zipWith swar16AddPair u v).map swar16ToVec16I =
      Vec16.zipWith Vec16I.add (u.map swar16ToVec16I) (v.map swar16ToVec16I) := by
    intro u v hu hv
    apply vec16_ext; intro i hi
    rw [vec16_get_map, hz _ _ _ i hi, hz _ _ _ i hi, vec16_get_map, vec16_get_map]
    exact swar16ToVec16I_add (hu i hi) (hv i hi) hsum
  have hv2 : ∀ (u v : Vec16 (Vec16 SWAR16)), Mat16SwarBound B1 u → Mat16SwarBound B2 v →
      (Vec16.zipWith (Vec16.zipWith swar16AddPair) u v).map (fun r => r.map swar16ToVec16I) =
      Vec16.zipWith (Vec16.zipWith Vec16I.add) (u.map (fun r => r.map swar16ToVec16I)) (v.map (fun r => r.map swar16ToVec16I)) := by
    intro u v hu hv
    apply vec16_ext; intro i hi
    rw [vec16_get_map, hz _ _ _ i hi, hz _ _ _ i hi, vec16_get_map, vec16_get_map]
    exact hv1 _ _ (hu i hi) (hv i hi)
  have hv3 : ∀ (u v : Vec16 (Vec16 (Vec16 SWAR16))), Ten16SwarBound B1 u → Ten16SwarBound B2 v →
      (Vec16.zipWith (Vec16.zipWith (Vec16.zipWith swar16AddPair)) u v).map (fun pl => pl.map (fun r => r.map swar16ToVec16I)) =
      Vec16.zipWith (Vec16.zipWith (Vec16.zipWith Vec16I.add))
        (u.map (fun pl => pl.map (fun r => r.map swar16ToVec16I)))
        (v.map (fun pl => pl.map (fun r => r.map swar16ToVec16I))) := by
    intro u v hu hv
    apply vec16_ext; intro i hi
    rw [vec16_get_map, hz _ _ _ i hi, hz _ _ _ i hi, vec16_get_map, vec16_get_map]
    exact hv2 _ _ (hu i hi) (hv i hi)
  unfold BaseAccAdd BaseAcc.unpack addBaseBlocks34
  dsimp only [swar16AddPair]
  rw [swar16ToVec16I_add ha.gSh hb.gSh hsum,
      hv1 _ _ ha.m0 hb.m0, hv1 _ _ ha.qab hb.qab,
      hv2 _ _ ha.g3Tri hb.g3Tri, hv1 _ _ ha.g3Out2 hb.g3Out2,
      swar16ToVec16I_add ha.g3Out3 hb.g3Out3 hsum,
      hv3 _ _ ha.s4Tri hb.s4Tri, hv2 _ _ ha.s4Out2 hb.s4Out2,
      hv1 _ _ ha.s4Out3 hb.s4Out3, swar16ToVec16I_add ha.s4Out4 hb.s4Out4 hsum]

theorem baseAccAdd_empty_right (a : BaseAcc) : BaseAccAdd a BaseAcc.empty = a := by
  have hzip : ∀ {α β γ : Type} (f : α → β → γ) (u : Vec16 α) (v : Vec16 β) (i : Nat),
      i < 16 → (Vec16.zipWith f u v).get i = f (u.get i) (v.get i) := by
    intro _ _ _ f u v i hi
    match i with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
  have hz : ∀ (u : Vec16 SWAR16), Vec16.zipWith swar16AddPair u (Vec16.replicate swar16Zero) = u := by
    intro u; apply vec16_ext; intro i hi
    rw [hzip _ _ _ i hi, vec16_get_replicate]
    simp [swar16AddPair, swar16Zero]
  have hz2 : ∀ (u : Vec16 (Vec16 SWAR16)),
      Vec16.zipWith (Vec16.zipWith swar16AddPair) u (Vec16.replicate (Vec16.replicate swar16Zero)) = u := by
    intro u; apply vec16_ext; intro i hi
    rw [hzip _ _ _ i hi, vec16_get_replicate]; exact hz _
  have hz3 : ∀ (u : Vec16 (Vec16 (Vec16 SWAR16))),
      Vec16.zipWith (Vec16.zipWith (Vec16.zipWith swar16AddPair)) u
        (Vec16.replicate (Vec16.replicate (Vec16.replicate swar16Zero))) = u := by
    intro u; apply vec16_ext; intro i hi
    rw [hzip _ _ _ i hi, vec16_get_replicate]; exact hz2 _
  cases a
  simp only [BaseAccAdd, BaseAcc.empty, hz, hz2, hz3]
  simp [swar16AddPair, swar16Zero]

theorem baseAccAdd_assoc (a b c : BaseAcc) :
    BaseAccAdd (BaseAccAdd a b) c = BaseAccAdd a (BaseAccAdd b c) := by
  have hzip : ∀ {α β γ : Type} (f : α → β → γ) (u : Vec16 α) (v : Vec16 β) (i : Nat),
      i < 16 → (Vec16.zipWith f u v).get i = f (u.get i) (v.get i) := by
    intro _ _ _ f u v i hi
    match i with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
  have hpair : ∀ x y z : SWAR16, swar16AddPair (swar16AddPair x y) z = swar16AddPair x (swar16AddPair y z) := by
    intro x y z; rcases x with ⟨x1, x2⟩; rcases y with ⟨y1, y2⟩; rcases z with ⟨z1, z2⟩
    simp [swar16AddPair, Nat.add_assoc]
  have hv1 : ∀ u v w : Vec16 SWAR16,
      Vec16.zipWith swar16AddPair (Vec16.zipWith swar16AddPair u v) w =
      Vec16.zipWith swar16AddPair u (Vec16.zipWith swar16AddPair v w) := by
    intro u v w; apply vec16_ext; intro i hi
    rw [hzip _ _ _ i hi, hzip _ _ _ i hi, hzip _ _ _ i hi, hzip _ _ _ i hi]; exact hpair _ _ _
  have hv2 : ∀ u v w : Vec16 (Vec16 SWAR16),
      Vec16.zipWith (Vec16.zipWith swar16AddPair) (Vec16.zipWith (Vec16.zipWith swar16AddPair) u v) w =
      Vec16.zipWith (Vec16.zipWith swar16AddPair) u (Vec16.zipWith (Vec16.zipWith swar16AddPair) v w) := by
    intro u v w; apply vec16_ext; intro i hi
    rw [hzip _ _ _ i hi, hzip _ _ _ i hi, hzip _ _ _ i hi, hzip _ _ _ i hi]; exact hv1 _ _ _
  have hv3 : ∀ u v w : Vec16 (Vec16 (Vec16 SWAR16)),
      Vec16.zipWith (Vec16.zipWith (Vec16.zipWith swar16AddPair))
        (Vec16.zipWith (Vec16.zipWith (Vec16.zipWith swar16AddPair)) u v) w =
      Vec16.zipWith (Vec16.zipWith (Vec16.zipWith swar16AddPair)) u
        (Vec16.zipWith (Vec16.zipWith (Vec16.zipWith swar16AddPair)) v w) := by
    intro u v w; apply vec16_ext; intro i hi
    rw [hzip _ _ _ i hi, hzip _ _ _ i hi, hzip _ _ _ i hi, hzip _ _ _ i hi]; exact hv2 _ _ _
  cases a; cases b; cases c
  simp only [BaseAccAdd, Int.add_assoc, hpair, hv1, hv2, hv3]

/-! ### 3. Concrete Weight Tables, `rm14SupportsPaired`, and `flipBit` Identities -/

def W8_MAX : Nat := 300000000000
def W12_MAX : Nat := 400000000
def B_R8 : Nat := 120 * 64 * W8_MAX
def B_SUP : Nat := 250000000000000

def vec8IntSplit (w : Vec8 Int) : Vec8 P2 :=
  ⟨intSplitP2 w.e0, intSplitP2 w.e1, intSplitP2 w.e2, intSplitP2 w.e3,
   intSplitP2 w.e4, intSplitP2 w.e5, intSplitP2 w.e6, intSplitP2 w.e7⟩

theorem packW8RevP2_vec8IntSplit (w : Vec8 Int) :
    packW8RevP2 (vec8IntSplit w) = packW8Rev w :=
  (packW8Rev_eq_packW8RevP2 w).symm

theorem w8_0m_v_eq : w8_0m_v = vec8IntSplit w8_0m := rfl
theorem w8_1m_v_eq : w8_1m_v = vec8IntSplit w8_1m := rfl
theorem w8_2m_v_eq : w8_2m_v = vec8IntSplit w8_2m := rfl
theorem w8_0p_v_eq : w8_0p_v = vec8IntSplit w8_0p := rfl
theorem w8_1p_v_eq : w8_1p_v = vec8IntSplit w8_1p := rfl
theorem w8_2p_v_eq : w8_2p_v = vec8IntSplit w8_2p := rfl

theorem w12_0m_v_eq : w12_0m_v = vec8IntSplit w12_0m := rfl
theorem w12_1m_v_eq : w12_1m_v = vec8IntSplit w12_1m := rfl
theorem w12_2m_v_eq : w12_2m_v = vec8IntSplit w12_2m := rfl
theorem w12_0p_v_eq : w12_0p_v = vec8IntSplit w12_0p := rfl
theorem w12_1p_v_eq : w12_1p_v = vec8IntSplit w12_1p := rfl
theorem w12_2p_v_eq : w12_2p_v = vec8IntSplit w12_2p := rfl

theorem w12d_0m_v_eq : ∀ d : Fin 8, w12d_0m_v.get d.val = vec8IntSplit (shiftVec8 w12_0m d.val) := by
  rintro ⟨d, hd⟩; match d with | 0|1|2|3|4|5|6|7 => dsimp only; rfl | _+8 => omega
theorem w12d_1m_v_eq : ∀ d : Fin 8, w12d_1m_v.get d.val = vec8IntSplit (shiftVec8 w12_1m d.val) := by
  rintro ⟨d, hd⟩; match d with | 0|1|2|3|4|5|6|7 => dsimp only; rfl | _+8 => omega
theorem w12d_2m_v_eq : ∀ d : Fin 8, w12d_2m_v.get d.val = vec8IntSplit (shiftVec8 w12_2m d.val) := by
  rintro ⟨d, hd⟩; match d with | 0|1|2|3|4|5|6|7 => dsimp only; rfl | _+8 => omega
theorem w12d_1p_v_eq : ∀ d : Fin 8, w12d_1p_v.get d.val = vec8IntSplit (shiftVec8 w12_1p d.val) := by
  rintro ⟨d, hd⟩; match d with | 0|1|2|3|4|5|6|7 => dsimp only; rfl | _+8 => omega
theorem w12d_2p_v_eq : ∀ d : Fin 8, w12d_2p_v.get d.val = vec8IntSplit (shiftVec8 w12_2p d.val) := by
  rintro ⟨d, hd⟩; match d with | 0|1|2|3|4|5|6|7 => dsimp only; rfl | _+8 => omega

theorem w8_0m_v_bound : WVecBound W8_MAX w8_0m_v := by unfold WVecBound; decide
theorem w8_1m_v_bound : WVecBound W8_MAX w8_1m_v := by unfold WVecBound; decide
theorem w8_2m_v_bound : WVecBound W8_MAX w8_2m_v := by unfold WVecBound; decide
theorem w8_0p_v_bound : WVecBound W8_MAX w8_0p_v := by unfold WVecBound; decide
theorem w8_1p_v_bound : WVecBound W8_MAX w8_1p_v := by unfold WVecBound; decide
theorem w8_2p_v_bound : WVecBound W8_MAX w8_2p_v := by unfold WVecBound; decide

theorem w12_0m_v_bound : WVecBound W12_MAX w12_0m_v := by unfold WVecBound; decide
theorem w12_1m_v_bound : WVecBound W12_MAX w12_1m_v := by unfold WVecBound; decide
theorem w12_2m_v_bound : WVecBound W12_MAX w12_2m_v := by unfold WVecBound; decide
theorem w12_0p_v_bound : WVecBound W12_MAX w12_0p_v := by unfold WVecBound; decide
theorem w12_1p_v_bound : WVecBound W12_MAX w12_1p_v := by unfold WVecBound; decide
theorem w12_2p_v_bound : WVecBound W12_MAX w12_2p_v := by unfold WVecBound; decide

theorem w12d_0m_v_bound : ∀ d : Fin 8, WVecBound W12_MAX (w12d_0m_v.get d.val) := by
  rintro ⟨d, hd⟩; match d with | 0|1|2|3|4|5|6|7 => dsimp only; unfold WVecBound; decide | _+8 => omega
theorem w12d_1m_v_bound : ∀ d : Fin 8, WVecBound W12_MAX (w12d_1m_v.get d.val) := by
  rintro ⟨d, hd⟩; match d with | 0|1|2|3|4|5|6|7 => dsimp only; unfold WVecBound; decide | _+8 => omega
theorem w12d_2m_v_bound : ∀ d : Fin 8, WVecBound W12_MAX (w12d_2m_v.get d.val) := by
  rintro ⟨d, hd⟩; match d with | 0|1|2|3|4|5|6|7 => dsimp only; unfold WVecBound; decide | _+8 => omega
theorem w12d_1p_v_bound : ∀ d : Fin 8, WVecBound W12_MAX (w12d_1p_v.get d.val) := by
  rintro ⟨d, hd⟩; match d with | 0|1|2|3|4|5|6|7 => dsimp only; unfold WVecBound; decide | _+8 => omega
theorem w12d_2p_v_bound : ∀ d : Fin 8, WVecBound W12_MAX (w12d_2p_v.get d.val) := by
  rintro ⟨d, hd⟩; match d with | 0|1|2|3|4|5|6|7 => dsimp only; unfold WVecBound; decide | _+8 => omega

theorem intSplitP2_sub (p n : Nat) :
    (match Nat.ble n p with | true => (⟨p - n, 0⟩ : P2) | false => ⟨0, n - p⟩) =
      intSplitP2 (Int.ofNat p - Int.ofNat n) := by
  by_cases h : n ≤ p
  · have hb : Nat.ble n p = true := (nat_ble_iff n p).mpr h
    simp only [hb]
    have hsub : Int.ofNat p - Int.ofNat n = Int.ofNat (p - n) := by
      simp only [Int.ofNat_eq_natCast]; omega
    rw [hsub]; unfold intSplitP2; cases (p - n) <;> rfl
  · have hb : Nat.ble n p = false := by
      cases hc : Nat.ble n p with | false => rfl | true => exact absurd ((nat_ble_iff n p).mp hc) h
    simp only [hb]
    have hsub : Int.ofNat p - Int.ofNat n = Int.negSucc (n - p - 1) := by
      rw [Int.negSucc_eq]; simp only [Int.ofNat_eq_natCast]; omega
    rw [hsub]; unfold intSplitP2; congr 1; omega

theorem intSplitP2_val (v : Int) : ((intSplitP2 v).p : Int) - ((intSplitP2 v).n : Int) = v := by
  cases v with
  | ofNat k =>
    cases k with
    | zero => rfl
    | succ k' => change ((k' + 1 : Nat) : Int) - 0 = (k' + 1 : Nat); exact Int.sub_zero _
  | negSucc k =>
    change (0 : Int) - ((k + 1 : Nat) : Int) = Int.negSucc k
    rw [Int.zero_sub, Int.negSucc_eq]; simp only [Int.natCast_add]; rfl

theorem sumShiftedVec8V_eq (wI : Vec8 Int) (wV : Vec8 P2) (cnt : Vec8 Nat) (W : Nat)
    (heq : wV = vec8IntSplit wI) (hb : WVecBound W wV) (hcnt : sumVec8 cnt ≤ 8) :
    packW8RevP2 (sumShiftedVec8V wV cnt) = sumShiftedVec8P2 wI cnt ∧
    WVecBound (8 * W) (sumShiftedVec8V wV cnt) := by
  subst heq
  have hsplit_val := intSplitP2_val
  have hlane : ∀ (r0 r1 r2 r3 r4 r5 r6 r7 : Int),
      (intSplitP2 r0).p ≤ W ∧ (intSplitP2 r0).n ≤ W →
      (intSplitP2 r1).p ≤ W ∧ (intSplitP2 r1).n ≤ W →
      (intSplitP2 r2).p ≤ W ∧ (intSplitP2 r2).n ≤ W →
      (intSplitP2 r3).p ≤ W ∧ (intSplitP2 r3).n ≤ W →
      (intSplitP2 r4).p ≤ W ∧ (intSplitP2 r4).n ≤ W →
      (intSplitP2 r5).p ≤ W ∧ (intSplitP2 r5).n ≤ W →
      (intSplitP2 r6).p ≤ W ∧ (intSplitP2 r6).n ≤ W →
      (intSplitP2 r7).p ≤ W ∧ (intSplitP2 r7).n ≤ W →
      let p := cnt.e0 * (intSplitP2 r0).p + cnt.e1 * (intSplitP2 r1).p + cnt.e2 * (intSplitP2 r2).p + cnt.e3 * (intSplitP2 r3).p +
               cnt.e4 * (intSplitP2 r4).p + cnt.e5 * (intSplitP2 r5).p + cnt.e6 * (intSplitP2 r6).p + cnt.e7 * (intSplitP2 r7).p
      let n := cnt.e0 * (intSplitP2 r0).n + cnt.e1 * (intSplitP2 r1).n + cnt.e2 * (intSplitP2 r2).n + cnt.e3 * (intSplitP2 r3).n +
               cnt.e4 * (intSplitP2 r4).n + cnt.e5 * (intSplitP2 r5).n + cnt.e6 * (intSplitP2 r6).n + cnt.e7 * (intSplitP2 r7).n
      (match Nat.ble n p with | true => (⟨p - n, 0⟩ : P2) | false => ⟨0, n - p⟩) =
        intSplitP2 (Int.ofNat cnt.e0 * r0 + Int.ofNat cnt.e1 * r1 + Int.ofNat cnt.e2 * r2 + Int.ofNat cnt.e3 * r3 +
                    Int.ofNat cnt.e4 * r4 + Int.ofNat cnt.e5 * r5 + Int.ofNat cnt.e6 * r6 + Int.ofNat cnt.e7 * r7) ∧
      (match Nat.ble n p with | true => (⟨p - n, 0⟩ : P2) | false => ⟨0, n - p⟩).p ≤ 8 * W ∧
      (match Nat.ble n p with | true => (⟨p - n, 0⟩ : P2) | false => ⟨0, n - p⟩).n ≤ 8 * W := by
    intro r0 r1 r2 r3 r4 r5 r6 r7 h0 h1 h2 h3 h4 h5 h6 h7 p n
    have hp_le : p ≤ 8 * W := by
      have hm : ∀ x y : Nat, y ≤ W → x * y ≤ x * W := fun x _ h => Nat.mul_le_mul_left x h
      have := hm cnt.e0 _ h0.1; have := hm cnt.e1 _ h1.1; have := hm cnt.e2 _ h2.1; have := hm cnt.e3 _ h3.1
      have := hm cnt.e4 _ h4.1; have := hm cnt.e5 _ h5.1; have := hm cnt.e6 _ h6.1; have := hm cnt.e7 _ h7.1
      have hsc : sumVec8 cnt * W ≤ 8 * W := Nat.mul_le_mul_right W hcnt
      unfold sumVec8 at hsc; simp only [Nat.add_mul] at hsc; omega
    have hn_le : n ≤ 8 * W := by
      have hm : ∀ x y : Nat, y ≤ W → x * y ≤ x * W := fun x _ h => Nat.mul_le_mul_left x h
      have := hm cnt.e0 _ h0.2; have := hm cnt.e1 _ h1.2; have := hm cnt.e2 _ h2.2; have := hm cnt.e3 _ h3.2
      have := hm cnt.e4 _ h4.2; have := hm cnt.e5 _ h5.2; have := hm cnt.e6 _ h6.2; have := hm cnt.e7 _ h7.2
      have hsc : sumVec8 cnt * W ≤ 8 * W := Nat.mul_le_mul_right W hcnt
      unfold sumVec8 at hsc; simp only [Nat.add_mul] at hsc; omega
    refine ⟨?_, by cases Nat.ble n p <;> dsimp <;> omega, by cases Nat.ble n p <;> dsimp <;> omega⟩
    rw [intSplitP2_sub]
    congr 1
    have ht : ∀ (c : Nat) (r : Int),
        Int.ofNat (c * (intSplitP2 r).p) - Int.ofNat (c * (intSplitP2 r).n) = Int.ofNat c * r := by
      intro c r
      simp only [Int.ofNat_eq_natCast, Int.natCast_mul]
      rw [← Int.mul_sub, hsplit_val r]
    have t0 := ht cnt.e0 r0; have t1 := ht cnt.e1 r1; have t2 := ht cnt.e2 r2; have t3 := ht cnt.e3 r3
    have t4 := ht cnt.e4 r4; have t5 := ht cnt.e5 r5; have t6 := ht cnt.e6 r6; have t7 := ht cnt.e7 r7
    simp only [p, n, Int.ofNat_eq_natCast, Int.natCast_add] at t0 t1 t2 t3 t4 t5 t6 t7 ⊢
    omega
  rcases hb with ⟨h0p, h0n, h1p, h1n, h2p, h2n, h3p, h3n, h4p, h4n, h5p, h5n, h6p, h6n, h7p, h7n⟩
  cases wI with | mk e0 e1 e2 e3 e4 e5 e6 e7 =>
  have l0 := hlane e0 e1 e2 e3 e4 e5 e6 e7 ⟨h0p,h0n⟩ ⟨h1p,h1n⟩ ⟨h2p,h2n⟩ ⟨h3p,h3n⟩ ⟨h4p,h4n⟩ ⟨h5p,h5n⟩ ⟨h6p,h6n⟩ ⟨h7p,h7n⟩
  have l1 := hlane e1 e2 e3 e4 e5 e6 e7 e0 ⟨h1p,h1n⟩ ⟨h2p,h2n⟩ ⟨h3p,h3n⟩ ⟨h4p,h4n⟩ ⟨h5p,h5n⟩ ⟨h6p,h6n⟩ ⟨h7p,h7n⟩ ⟨h0p,h0n⟩
  have l2 := hlane e2 e3 e4 e5 e6 e7 e0 e1 ⟨h2p,h2n⟩ ⟨h3p,h3n⟩ ⟨h4p,h4n⟩ ⟨h5p,h5n⟩ ⟨h6p,h6n⟩ ⟨h7p,h7n⟩ ⟨h0p,h0n⟩ ⟨h1p,h1n⟩
  have l3 := hlane e3 e4 e5 e6 e7 e0 e1 e2 ⟨h3p,h3n⟩ ⟨h4p,h4n⟩ ⟨h5p,h5n⟩ ⟨h6p,h6n⟩ ⟨h7p,h7n⟩ ⟨h0p,h0n⟩ ⟨h1p,h1n⟩ ⟨h2p,h2n⟩
  have l4 := hlane e4 e5 e6 e7 e0 e1 e2 e3 ⟨h4p,h4n⟩ ⟨h5p,h5n⟩ ⟨h6p,h6n⟩ ⟨h7p,h7n⟩ ⟨h0p,h0n⟩ ⟨h1p,h1n⟩ ⟨h2p,h2n⟩ ⟨h3p,h3n⟩
  have l5 := hlane e5 e6 e7 e0 e1 e2 e3 e4 ⟨h5p,h5n⟩ ⟨h6p,h6n⟩ ⟨h7p,h7n⟩ ⟨h0p,h0n⟩ ⟨h1p,h1n⟩ ⟨h2p,h2n⟩ ⟨h3p,h3n⟩ ⟨h4p,h4n⟩
  have l6 := hlane e6 e7 e0 e1 e2 e3 e4 e5 ⟨h6p,h6n⟩ ⟨h7p,h7n⟩ ⟨h0p,h0n⟩ ⟨h1p,h1n⟩ ⟨h2p,h2n⟩ ⟨h3p,h3n⟩ ⟨h4p,h4n⟩ ⟨h5p,h5n⟩
  have l7 := hlane e7 e0 e1 e2 e3 e4 e5 e6 ⟨h7p,h7n⟩ ⟨h0p,h0n⟩ ⟨h1p,h1n⟩ ⟨h2p,h2n⟩ ⟨h3p,h3n⟩ ⟨h4p,h4n⟩ ⟨h5p,h5n⟩ ⟨h6p,h6n⟩
  refine ⟨?_, ?_⟩
  · unfold sumShiftedVec8P2
    rw [packW8Rev_eq_packW8RevP2]
    exact congrArg packW8RevP2
      (congr (congr (congr (congr (congr (congr (congr (congrArg Vec8.mk l0.1) l1.1) l2.1) l3.1) l4.1) l5.1) l6.1) l7.1)
  · exact ⟨l0.2.1, l0.2.2, l1.2.1, l1.2.2, l2.2.1, l2.2.2, l3.2.1, l3.2.2,
           l4.2.1, l4.2.2, l5.2.1, l5.2.2, l6.2.1, l6.2.2, l7.2.1, l7.2.2⟩

def vec8ToList (v : Vec8 Nat) : List Nat :=
  [v.e0, v.e1, v.e2, v.e3, v.e4, v.e5, v.e6, v.e7]

def validSupportPairB (pair : Vec8 Nat × Vec8 Nat) : Bool :=
  let (s, o) := pair
  let sL := vec8ToList s
  let oL := vec8ToList o
  (s.e0 < s.e1 && s.e1 < s.e2 && s.e2 < s.e3 && s.e3 < s.e4 && s.e4 < s.e5 && s.e5 < s.e6 && s.e6 < s.e7 && s.e7 < 16) &&
  (oL == (List.range 16).filter (fun p => !sL.contains p))

theorem rm14SupportsPaired_map :
    rm14SupportsPaired.map (fun p => vec8ToList p.1) = rm14Weight8Supports := by decide

theorem rm14SupportsPaired_valid :
    rm14SupportsPaired.all validSupportPairB = true := by decide

theorem flipBit_fin8 :
    ∀ (a b c d : Fin 8), a.val ≤ b.val → b.val ≤ c.val → c.val ≤ d.val →
      let ba := bit8 a.val
      let bab := match Nat.beq b.val a.val with | true => 0 | false => ba + bit8 b.val
      let babc := match Nat.beq c.val b.val with | true => ba | false => bab + bit8 c.val
      let babcd := match Nat.beq d.val c.val with | true => bab | false => babc + bit8 d.val
      bab = flipBit ba (bit8 b.val) ∧
      babc = flipBit bab (bit8 c.val) ∧
      babcd = flipBit babc (bit8 d.val) ∧
      (a.val = b.val → babc = bit8 c.val) ∧
      (a.val ≠ b.val → b.val = c.val → babc = bit8 a.val) := by decide

/-! ### 4. `buildR8PairsNatLoopI` = `buildR8PairsLoopI` & `B_R8` Bound -/

theorem swar16AddScaledFast_eq (pn : SWAR16) (r scale : Nat) (v : Int) (hs : 0 < scale) :
    swar16AddScaledFast pn r scale (intSplitP2 v) = swar16Add pn r ((scale : Int) * v) := by
  rcases pn with ⟨p, n⟩
  unfold swar16AddScaledFast swar16Add
  cases v with
  | ofNat k =>
    cases k with
    | zero =>
      dsimp only [intSplitP2]
      have hz : (scale : Int) * Int.ofNat 0 = Int.ofNat 0 := Int.mul_zero _
      rw [hz]; simp only [Nat.mul_zero, Nat.zero_mul, Nat.add_zero]
    | succ k' =>
      have hmul : (scale : Int) * Int.ofNat (k' + 1) = Int.ofNat (scale * (k' + 1)) := by
        simp [Int.ofNat_eq_natCast]
      have hnz : scale * (k' + 1) ≠ 0 := by
        intro h; have := Nat.mul_eq_zero.mp h; omega
      rw [hmul]
      cases hval : scale * (k' + 1) with
      | zero => exact absurd hval hnz
      | succ m =>
        dsimp only [intSplitP2]
        simp only [Nat.mul_zero, Nat.zero_mul, Nat.add_zero]
        rw [← hval]
  | negSucc k =>
    have hmul : (scale : Int) * Int.negSucc k = Int.negSucc (scale * (k + 1) - 1) := by
      have hpos : 0 < scale * (k + 1) := Nat.mul_pos hs (Nat.succ_pos k)
      have h1 : ((1 : Nat) : Int) = 1 := rfl
      rw [Int.negSucc_eq, Int.negSucc_eq, Int.mul_neg]
      rw [Int.natCast_sub hpos, h1, Int.natCast_mul, Int.natCast_add, h1]; omega
    rw [hmul]
    dsimp only [intSplitP2]
    simp only [Nat.mul_zero, Nat.zero_mul, Nat.add_zero]
    have hpos : 0 < scale * (k + 1) := Nat.mul_pos hs (Nat.succ_pos k)
    rw [Nat.sub_add_cancel hpos]

theorem swar16AddNegScaledFast_eq (pn : SWAR16) (r scale : Nat) (v : Int) (hs : 0 < scale) :
    swar16AddNegScaledFast pn r scale (intSplitP2 v) = swar16Add pn r (-(scale : Int) * v) := by
  rcases pn with ⟨p, n⟩
  unfold swar16AddNegScaledFast swar16Add
  cases v with
  | ofNat k =>
    cases k with
    | zero =>
      dsimp only [intSplitP2]
      have hz : -(scale : Int) * Int.ofNat 0 = Int.ofNat 0 := Int.mul_zero _
      rw [hz]; simp only [Nat.mul_zero, Nat.zero_mul, Nat.add_zero]
    | succ k' =>
      have hmul : -(scale : Int) * Int.ofNat (k' + 1) = Int.negSucc (scale * (k' + 1) - 1) := by
        have hpos : 0 < scale * (k' + 1) := Nat.mul_pos hs (Nat.succ_pos k')
        have h1 : ((1 : Nat) : Int) = 1 := rfl
        rw [Int.negSucc_eq, Int.neg_mul]
        rw [Int.natCast_sub hpos, h1, Int.ofNat_eq_natCast, Int.natCast_mul, Int.natCast_add, h1]; omega
      rw [hmul]
      dsimp only [intSplitP2]
      simp only [Nat.mul_zero, Nat.zero_mul, Nat.add_zero]
      have hpos : 0 < scale * (k' + 1) := Nat.mul_pos hs (Nat.succ_pos k')
      rw [Nat.sub_add_cancel hpos]
  | negSucc k =>
    have hmul : -(scale : Int) * Int.negSucc k = Int.ofNat (scale * (k + 1)) := by
      rw [Int.negSucc_eq, Int.neg_mul, Int.mul_neg, Int.neg_neg]
      simp [Int.ofNat_eq_natCast]
    have hnz : scale * (k + 1) ≠ 0 := by
      intro h; have := Nat.mul_eq_zero.mp h; omega
    rw [hmul]
    cases hval : scale * (k + 1) with
    | zero => exact absurd hval hnz
    | succ m =>
      dsimp only [intSplitP2]
      simp only [Nat.mul_zero, Nat.zero_mul, Nat.add_zero]
      rw [← hval]

theorem wvecBound_get {W : Nat} {w : Vec8 P2} (hw : WVecBound W w) (r : Nat) :
    (w.get r).p ≤ W ∧ (w.get r).n ≤ W := by
  rcases hw with ⟨h0p,h0n,h1p,h1n,h2p,h2n,h3p,h3n,h4p,h4n,h5p,h5n,h6p,h6n,h7p,h7n⟩
  match r with
  | 0 => exact ⟨h0p, h0n⟩ | 1 => exact ⟨h1p, h1n⟩ | 2 => exact ⟨h2p, h2n⟩ | 3 => exact ⟨h3p, h3n⟩
  | 4 => exact ⟨h4p, h4n⟩ | 5 => exact ⟨h5p, h5n⟩ | 6 => exact ⟨h6p, h6n⟩ | _ + 7 => exact ⟨h7p, h7n⟩

theorem swar16AddScaledFast_bound {B D scale : Nat} {pn : SWAR16} {r : Nat} {v : P2}
    (hr : r < 16) (hv : v.p ≤ D ∧ v.n ≤ D) (hb : Swar16Bound B pn) :
    Swar16Bound (B + scale * D) (swar16AddScaledFast pn r scale v) := by
  unfold swar16AddScaledFast
  exact swar16Bound_add_single r (scale * v.p) (scale * v.n) hr
    (Nat.mul_le_mul_left scale hv.1) (Nat.mul_le_mul_left scale hv.2) hb

theorem swar16AddNegScaledFast_bound {B D scale : Nat} {pn : SWAR16} {r : Nat} {v : P2}
    (hr : r < 16) (hv : v.p ≤ D ∧ v.n ≤ D) (hb : Swar16Bound B pn) :
    Swar16Bound (B + scale * D) (swar16AddNegScaledFast pn r scale v) := by
  unfold swar16AddNegScaledFast
  exact swar16Bound_add_single r (scale * v.n) (scale * v.p) hr
    (Nat.mul_le_mul_left scale hv.2) (Nat.mul_le_mul_left scale hv.1) hb

theorem vec16SwarBound_modify {B B' : Nat} {v : Vec16 SWAR16} {i : Nat} {f : SWAR16 → SWAR16}
    (hB : B ≤ B') (hi : i < 16) (hv : Vec16SwarBound B v)
    (hf : ∀ x, Swar16Bound B x → Swar16Bound B' (f x)) :
    Vec16SwarBound B' (v.modify i f) := by
  intro k hk
  rw [vec16_get_modify _ i k f hi hk]
  split
  · exact hf _ (hv k hk)
  · exact swar16Bound_mono hB (hv k hk)

theorem mat16SwarBound_modify {B B' : Nat} {m : Vec16 (Vec16 SWAR16)} {i : Nat} {f : Vec16 SWAR16 → Vec16 SWAR16}
    (hB : B ≤ B') (hi : i < 16) (hm : Mat16SwarBound B m)
    (hf : ∀ x, Vec16SwarBound B x → Vec16SwarBound B' (f x)) :
    Mat16SwarBound B' (m.modify i f) := by
  intro k hk
  rw [vec16_get_modify _ i k f hi hk]
  split
  · exact hf _ (hm k hk)
  · intro j hj; exact swar16Bound_mono hB (hm k hk j hj)

theorem ten16SwarBound_modify {B B' : Nat} {t : Vec16 (Vec16 (Vec16 SWAR16))} {i : Nat}
    {f : Vec16 (Vec16 SWAR16) → Vec16 (Vec16 SWAR16)}
    (hB : B ≤ B') (hi : i < 16) (ht : Ten16SwarBound B t)
    (hf : ∀ x, Mat16SwarBound B x → Mat16SwarBound B' (f x)) :
    Ten16SwarBound B' (t.modify i f) := by
  intro k hk
  rw [vec16_get_modify _ i k f hi hk]
  split
  · exact hf _ (ht k hk)
  · intro j hj l hl; exact swar16Bound_mono hB (ht k hk j hj l hl)

def kModOf (k0Num32 : Vec16I) : Vec16 Nat :=
  ⟨mod32Int k0Num32.c0,  mod32Int k0Num32.c1,  mod32Int k0Num32.c2,  mod32Int k0Num32.c3,
   mod32Int k0Num32.c4,  mod32Int k0Num32.c5,  mod32Int k0Num32.c6,  mod32Int k0Num32.c7,
   mod32Int k0Num32.c8,  mod32Int k0Num32.c9,  mod32Int k0Num32.c10, mod32Int k0Num32.c11,
   mod32Int k0Num32.c12, mod32Int k0Num32.c13, mod32Int k0Num32.c14, mod32Int k0Num32.c15⟩

theorem kModOf_get (k0Num32 : Vec16I) (i : Nat) (hi : i < 16) :
    (kModOf k0Num32).get i = mod32Int (k0Num32.getNat i) := by
  match i with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega

theorem kNegOf_get (k0Num32 : Vec16I) (i : Nat) (hi : i < 16) :
    ((kModOf k0Num32).map negMod32).get i = mod32Int (-(k0Num32.getNat i)) := by
  rw [vec16_get_map, kModOf_get k0Num32 i hi, negMod32_mod32Int]

theorem addR8PairSignPos_sound (k0Num32 : Vec16I) (i j B : Nat) (hi : i < 16) (hj : j < 16)
    (hij : i < j) (st : BaseAccNat) (hb : BaseAccBounded B st.toBaseAcc) :
    (addR8PairSignPos (kModOf k0Num32) i j st).map BaseAccNat.toBaseAcc =
      addR8PairSign k0Num32 i j 1 st.toBaseAcc ∧
    ∀ st', addR8PairSignPos (kModOf k0Num32) i j st = some st' →
      BaseAccBounded (B + 32 * W8_MAX) st'.toBaseAcc := by
  unfold addR8PairSignPos addR8PairSign
  dsimp only
  rw [kModOf_get k0Num32 i hi, kModOf_get k0Num32 j hj]
  have hph : phaseIdx8OfMod ((2 * mod32Int (k0Num32.getNat i) + 2 * mod32Int (k0Num32.getNat j)) % 32) =
      phaseIdx8Nat (2 * k0Num32.getNat i + 2 * 1 * k0Num32.getNat j) := by
    apply phaseIdx8OfMod_eq
    have hi' := mod32Int_coe (k0Num32.getNat i)
    have hj' := mod32Int_coe (k0Num32.getNat j)
    simp only [Int.natCast_add, Int.natCast_mul, Int.ofNat_eq_natCast]; rw [hi', hj']; omega
  rw [hph]
  cases hr : phaseIdx8Nat (2 * k0Num32.getNat i + 2 * 1 * k0Num32.getNat j) with
  | none => exact ⟨rfl, fun _ h => by simp at h⟩
  | some r =>
    simp only [Option.map_some, Option.some.injEq]
    have hv0m : w8_0m_v.get r = intSplitP2 (w8_0m.get r) := by
      rw [w8_0m_v_eq]; match r with | 0|1|2|3|4|5|6|7 => rfl | _+8 => rfl
    have hv1m : w8_1m_v.get r = intSplitP2 (w8_1m.get r) := by
      rw [w8_1m_v_eq]; match r with | 0|1|2|3|4|5|6|7 => rfl | _+8 => rfl
    have hv2m : w8_2m_v.get r = intSplitP2 (w8_2m.get r) := by
      rw [w8_2m_v_eq]; match r with | 0|1|2|3|4|5|6|7 => rfl | _+8 => rfl
    have hv0p : w8_0p_v.get r = intSplitP2 (w8_0p.get r) := by
      rw [w8_0p_v_eq]; match r with | 0|1|2|3|4|5|6|7 => rfl | _+8 => rfl
    have hv1p : w8_1p_v.get r = intSplitP2 (w8_1p.get r) := by
      rw [w8_1p_v_eq]; match r with | 0|1|2|3|4|5|6|7 => rfl | _+8 => rfl
    have hv2p : w8_2p_v.get r = intSplitP2 (w8_2p.get r) := by
      rw [w8_2p_v_eq]; match r with | 0|1|2|3|4|5|6|7 => rfl | _+8 => rfl
    have hm0s : Int.ofNat (st.m0Sh.p + (intSplitP2 (w8_0p.get r)).p) -
                Int.ofNat (st.m0Sh.n + (intSplitP2 (w8_0p.get r)).n) =
                (Int.ofNat st.m0Sh.p - Int.ofNat st.m0Sh.n) + w8_0p.get r := by
      have hv := intSplitP2_val (w8_0p.get r)
      simp only [Int.ofNat_eq_natCast, Int.natCast_add]; omega
    refine ⟨?_, ?_⟩
    · unfold BaseAccNat.toBaseAcc addP2
      dsimp only
      rw [hv0m, hv1m, hv2m, hv0p, hv1p, hv2p, hm0s]
      simp only [swar16AddScaledFast_eq _ _ 2 _ (by omega), swar16AddScaledFast_eq _ _ 4 _ (by omega),
                 swar16AddScaledFast_eq _ _ 8 _ (by omega), swar16AddScaledFast_eq _ _ 16 _ (by omega)]
      rfl
    · intro st' hst'; subst hst'
      have hb0m := wvecBound_get w8_0m_v_bound r
      have hb1m := wvecBound_get w8_1m_v_bound r
      have hb2m := wvecBound_get w8_2m_v_bound r
      have hb1p := wvecBound_get w8_1p_v_bound r
      have hb2p := wvecBound_get w8_2p_v_bound r
      have hneij : i ≠ j := by omega
      have hgsh : Swar16Bound (B + 32 * W8_MAX) (swar16AddScaledFast (swar16AddScaledFast st.gSh i 2 (w8_1p_v.get r)) j 2 (w8_1p_v.get r)) :=
        swar16Bound_mono (by omega) (swar16AddScaledFast_bound (scale := 2) hj hb1p (swar16AddScaledFast_bound (scale := 2) hi hb1p hb.gSh))
      have hm0_i : Vec16SwarBound (B + 16 * W8_MAX) _ :=
        vec16SwarBound_modify (by omega) hi hb.m0 (fun row hrow =>
          swar16Bound_mono (by omega) (swar16AddScaledFast_bound (scale := 4) hj hb0m (swar16AddScaledFast_bound (scale := 4) hi hb0m hrow)))
      have hm0 : Vec16SwarBound (B + 32 * W8_MAX) _ :=
        vec16SwarBound_modify (by omega) hj hm0_i
          (fun row hrow => swar16Bound_mono (by omega) (swar16AddScaledFast_bound (scale := 4) hj hb0m hrow))
      have hqab_i : Vec16SwarBound (B + 16 * W8_MAX) _ :=
        vec16SwarBound_modify (by omega) hi hb.qab (fun row hrow =>
          swar16Bound_mono (by omega) (swar16AddScaledFast_bound (scale := 4) hj hb2p (swar16AddScaledFast_bound (scale := 4) hi hb2p hrow)))
      have hqab : Vec16SwarBound (B + 32 * W8_MAX) _ :=
        vec16SwarBound_modify (by omega) hj hqab_i
          (fun row hrow => swar16Bound_mono (by omega) (swar16AddScaledFast_bound (scale := 4) hj hb2p hrow))
      have hg3 : Mat16SwarBound (B + 32 * W8_MAX)
          ((st.g3Tri.modify i (fun pl =>
            (pl.modify i (fun cell => swar16AddScaledFast (swar16AddScaledFast cell i 8 (w8_1m_v.get r)) j 8 (w8_1m_v.get r))).modify j
              (fun cell => swar16AddScaledFast cell j 8 (w8_1m_v.get r)))).modify j
            (fun pl => pl.modify j (fun cell => swar16AddScaledFast cell j 8 (w8_1m_v.get r)))) :=
        mat16SwarBound_modify (B := B + 24 * W8_MAX) (by omega) hj
          (mat16SwarBound_modify (by omega) hi hb.g3Tri (fun pl hpl =>
            vec16SwarBound_modify (B := B + 16 * W8_MAX) (by omega) hj
              (vec16SwarBound_modify (by omega) hi hpl (fun cell hcell =>
                swar16Bound_mono (by omega) (swar16AddScaledFast_bound (scale := 8) hj hb1m (swar16AddScaledFast_bound (scale := 8) hi hb1m hcell))))
              (fun cell hcell => swar16Bound_mono (by omega) (swar16AddScaledFast_bound (scale := 8) hj hb1m hcell))))
          (fun pl hpl => vec16SwarBound_modify (by omega) hj hpl (fun cell hcell =>
            swar16Bound_mono (by omega) (swar16AddScaledFast_bound (scale := 8) hj hb1m hcell)))
      refine ⟨hgsh, hm0, hqab, hg3, ?_, swar16Bound_mono (by omega) hb.g3Out3,
              ?_, ?_, ?_, swar16Bound_mono (by omega) hb.s4Out4⟩
      · intro k hk; exact swar16Bound_mono (by omega) (hb.g3Out2 k hk)
      · intro p1 hp1 p2 hp2 p3 hp3
        dsimp only [BaseAccNat.toBaseAcc]
        rw [vec16_get_modify _ j p1 _ hj hp1]
        by_cases h1j : j = p1
        · subst h1j
          simp only [beq_self_eq_true, ↓reduceIte]
          have hni : (i == j) = false := by
            cases hc : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hneij
          rw [vec16_get_modify _ i j _ hi hp1, hni]
          simp only [Bool.false_eq_true, ↓reduceIte]
          rw [vec16_get_modify _ j p2 _ hj hp2]
          by_cases h2j : j = p2
          · subst h2j
            simp only [beq_self_eq_true, ↓reduceIte, vec16_get_modify _ j p3 _ hj hp3]
            split
            · exact swar16Bound_mono (by omega) (swar16AddScaledFast_bound hj hb2m (hb.s4Tri j hp1 j hp2 p3 hp3))
            · exact swar16Bound_mono (by omega) (hb.s4Tri j hp1 j hp2 p3 hp3)
          · have h2j' : (j == p2) = false := by
              cases hc : (j == p2) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) h2j
            simp only [h2j', Bool.false_eq_true, ↓reduceIte]
            exact swar16Bound_mono (by omega) (hb.s4Tri j hp1 p2 hp2 p3 hp3)
        · have h1j' : (j == p1) = false := by
            cases hc : (j == p1) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) h1j
          simp only [h1j', Bool.false_eq_true, ↓reduceIte, vec16_get_modify _ i p1 _ hi hp1]
          by_cases h1i : i = p1
          · subst h1i
            simp only [beq_self_eq_true, ↓reduceIte, vec16_get_modify _ j p2 _ hj hp2]
            by_cases h2j : j = p2
            · subst h2j
              have hni : (i == j) = false := by
                cases hc : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hneij
              simp only [beq_self_eq_true, ↓reduceIte, vec16_get_modify _ i j _ hi hp2, hni, Bool.false_eq_true]
              rw [vec16_get_modify _ j p3 _ hj hp3]
              split
              · exact swar16Bound_mono (by omega) (swar16AddScaledFast_bound hj hb2m (hb.s4Tri i hp1 j hp2 p3 hp3))
              · exact swar16Bound_mono (by omega) (hb.s4Tri i hp1 j hp2 p3 hp3)
            · have h2j' : (j == p2) = false := by
                cases hc : (j == p2) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) h2j
              simp only [h2j', Bool.false_eq_true, ↓reduceIte, vec16_get_modify _ i p2 _ hi hp2]
              by_cases h2i : i = p2
              · subst h2i
                simp only [beq_self_eq_true, ↓reduceIte, vec16_get_modify _ j p3 _ hj hp3]
                by_cases h3j : j = p3
                · subst h3j
                  have hni : (i == j) = false := by
                    cases hc : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hneij
                  simp only [beq_self_eq_true, ↓reduceIte, vec16_get_modify _ i j _ hi hp3, hni, Bool.false_eq_true]
                  exact swar16Bound_mono (by omega) (swar16AddScaledFast_bound hj hb2m (hb.s4Tri i hp1 i hp2 j hp3))
                · have h3j' : (j == p3) = false := by
                    cases hc : (j == p3) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) h3j
                  simp only [h3j', Bool.false_eq_true, ↓reduceIte, vec16_get_modify _ i p3 _ hi hp3]
                  split
                  · exact swar16Bound_mono (by omega) (swar16AddScaledFast_bound hj hb2m (swar16AddScaledFast_bound hi hb2m (hb.s4Tri i hp1 i hp2 p3 hp3)))
                  · exact swar16Bound_mono (by omega) (hb.s4Tri i hp1 i hp2 p3 hp3)
              · have h2i' : (i == p2) = false := by
                  cases hc : (i == p2) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) h2i
                simp only [h2i', Bool.false_eq_true, ↓reduceIte]
                exact swar16Bound_mono (by omega) (hb.s4Tri i hp1 p2 hp2 p3 hp3)
          · have h1i' : (i == p1) = false := by
              cases hc : (i == p1) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) h1i
            simp only [h1i', Bool.false_eq_true, ↓reduceIte]
            exact swar16Bound_mono (by omega) (hb.s4Tri p1 hp1 p2 hp2 p3 hp3)
      · intro k hk l hl; exact swar16Bound_mono (by omega) (hb.s4Out2 k hk l hl)
      · intro k hk; exact swar16Bound_mono (by omega) (hb.s4Out3 k hk)

theorem addR8PairSignNeg_sound (k0Num32 : Vec16I) (i j B : Nat) (hi : i < 16) (hj : j < 16)
    (hij : i < j) (st : BaseAccNat) (hb : BaseAccBounded B st.toBaseAcc) :
    (addR8PairSignNeg (kModOf k0Num32) ((kModOf k0Num32).map negMod32) i j st).map BaseAccNat.toBaseAcc =
      addR8PairSign k0Num32 i j (-1) st.toBaseAcc ∧
    ∀ st', addR8PairSignNeg (kModOf k0Num32) ((kModOf k0Num32).map negMod32) i j st = some st' →
      BaseAccBounded (B + 32 * W8_MAX) st'.toBaseAcc := by
  unfold addR8PairSignNeg addR8PairSign
  dsimp only
  rw [kModOf_get k0Num32 i hi, kNegOf_get k0Num32 j hj]
  have hph : phaseIdx8OfMod ((2 * mod32Int (k0Num32.getNat i) + 2 * mod32Int (-k0Num32.getNat j)) % 32) =
      phaseIdx8Nat (2 * k0Num32.getNat i + 2 * (-1) * k0Num32.getNat j) := by
    apply phaseIdx8OfMod_eq
    have hi' := mod32Int_coe (k0Num32.getNat i)
    have hj' := mod32Int_coe (-k0Num32.getNat j)
    simp only [Int.natCast_add, Int.natCast_mul, Int.ofNat_eq_natCast]; rw [hi', hj']; omega
  rw [hph]
  cases hr : phaseIdx8Nat (2 * k0Num32.getNat i + 2 * (-1) * k0Num32.getNat j) with
  | none => exact ⟨rfl, fun _ h => by simp at h⟩
  | some r =>
    simp only [Option.map_some, Option.some.injEq]
    have hv0m : w8_0m_v.get r = intSplitP2 (w8_0m.get r) := by
      rw [w8_0m_v_eq]; match r with | 0|1|2|3|4|5|6|7 => rfl | _+8 => rfl
    have hv1m : w8_1m_v.get r = intSplitP2 (w8_1m.get r) := by
      rw [w8_1m_v_eq]; match r with | 0|1|2|3|4|5|6|7 => rfl | _+8 => rfl
    have hv2m : w8_2m_v.get r = intSplitP2 (w8_2m.get r) := by
      rw [w8_2m_v_eq]; match r with | 0|1|2|3|4|5|6|7 => rfl | _+8 => rfl
    have hv0p : w8_0p_v.get r = intSplitP2 (w8_0p.get r) := by
      rw [w8_0p_v_eq]; match r with | 0|1|2|3|4|5|6|7 => rfl | _+8 => rfl
    have hv1p : w8_1p_v.get r = intSplitP2 (w8_1p.get r) := by
      rw [w8_1p_v_eq]; match r with | 0|1|2|3|4|5|6|7 => rfl | _+8 => rfl
    have hv2p : w8_2p_v.get r = intSplitP2 (w8_2p.get r) := by
      rw [w8_2p_v_eq]; match r with | 0|1|2|3|4|5|6|7 => rfl | _+8 => rfl
    have hm0s : Int.ofNat (st.m0Sh.p + (intSplitP2 (w8_0p.get r)).p) -
                Int.ofNat (st.m0Sh.n + (intSplitP2 (w8_0p.get r)).n) =
                (Int.ofNat st.m0Sh.p - Int.ofNat st.m0Sh.n) + w8_0p.get r := by
      have hv := intSplitP2_val (w8_0p.get r)
      simp only [Int.ofNat_eq_natCast, Int.natCast_add]; omega
    refine ⟨?_, ?_⟩
    · unfold BaseAccNat.toBaseAcc addP2
      dsimp only
      rw [hv0m, hv1m, hv2m, hv0p, hv1p, hv2p, hm0s]
      simp only [swar16AddScaledFast_eq _ _ 2 _ (by omega), swar16AddScaledFast_eq _ _ 4 _ (by omega),
                 swar16AddScaledFast_eq _ _ 8 _ (by omega), swar16AddScaledFast_eq _ _ 16 _ (by omega),
                 swar16AddNegScaledFast_eq _ _ 2 _ (by omega), swar16AddNegScaledFast_eq _ _ 4 _ (by omega),
                 swar16AddNegScaledFast_eq _ _ 8 _ (by omega), swar16AddNegScaledFast_eq _ _ 16 _ (by omega)]
      rfl
    · intro st' hst'; subst hst'
      have hb0m := wvecBound_get w8_0m_v_bound r
      have hb1m := wvecBound_get w8_1m_v_bound r
      have hb2m := wvecBound_get w8_2m_v_bound r
      have hb1p := wvecBound_get w8_1p_v_bound r
      have hb2p := wvecBound_get w8_2p_v_bound r
      have hneij : i ≠ j := by omega
      have hgsh : Swar16Bound (B + 32 * W8_MAX) _ :=
        swar16Bound_mono (by omega) (swar16AddNegScaledFast_bound (scale := 2) hj hb1p (swar16AddScaledFast_bound (scale := 2) hi hb1p hb.gSh))
      have hm0_i : Vec16SwarBound (B + 16 * W8_MAX) _ :=
        vec16SwarBound_modify (by omega) hi hb.m0 (fun row hrow =>
          swar16Bound_mono (by omega) (swar16AddNegScaledFast_bound (scale := 4) hj hb0m (swar16AddScaledFast_bound (scale := 4) hi hb0m hrow)))
      have hm0 : Vec16SwarBound (B + 32 * W8_MAX) _ :=
        vec16SwarBound_modify (by omega) hj hm0_i
          (fun row hrow => swar16Bound_mono (by omega) (swar16AddScaledFast_bound (scale := 4) hj hb0m hrow))
      have hqab_i : Vec16SwarBound (B + 16 * W8_MAX) _ :=
        vec16SwarBound_modify (by omega) hi hb.qab (fun row hrow =>
          swar16Bound_mono (by omega) (swar16AddNegScaledFast_bound (scale := 4) hj hb2p (swar16AddScaledFast_bound (scale := 4) hi hb2p hrow)))
      have hqab : Vec16SwarBound (B + 32 * W8_MAX) _ :=
        vec16SwarBound_modify (by omega) hj hqab_i
          (fun row hrow => swar16Bound_mono (by omega) (swar16AddScaledFast_bound (scale := 4) hj hb2p hrow))
      have hg3 : Mat16SwarBound (B + 32 * W8_MAX)
          ((st.g3Tri.modify i (fun pl =>
            (pl.modify i (fun cell => swar16AddNegScaledFast (swar16AddScaledFast cell i 8 (w8_1m_v.get r)) j 8 (w8_1m_v.get r))).modify j
              (fun cell => swar16AddScaledFast cell j 8 (w8_1m_v.get r)))).modify j
            (fun pl => pl.modify j (fun cell => swar16AddNegScaledFast cell j 8 (w8_1m_v.get r)))) :=
        mat16SwarBound_modify (B := B + 24 * W8_MAX) (by omega) hj
          (mat16SwarBound_modify (by omega) hi hb.g3Tri (fun pl hpl =>
            vec16SwarBound_modify (B := B + 16 * W8_MAX) (by omega) hj
              (vec16SwarBound_modify (by omega) hi hpl (fun cell hcell =>
                swar16Bound_mono (by omega) (swar16AddNegScaledFast_bound (scale := 8) hj hb1m (swar16AddScaledFast_bound (scale := 8) hi hb1m hcell))))
              (fun cell hcell => swar16Bound_mono (by omega) (swar16AddScaledFast_bound (scale := 8) hj hb1m hcell))))
          (fun pl hpl => vec16SwarBound_modify (by omega) hj hpl (fun cell hcell =>
            swar16Bound_mono (by omega) (swar16AddNegScaledFast_bound (scale := 8) hj hb1m hcell)))
      refine ⟨hgsh, hm0, hqab, hg3, ?_, swar16Bound_mono (by omega) hb.g3Out3,
              ?_, ?_, ?_, swar16Bound_mono (by omega) hb.s4Out4⟩
      · intro k hk; exact swar16Bound_mono (by omega) (hb.g3Out2 k hk)
      · intro p1 hp1 p2 hp2 p3 hp3
        dsimp only [BaseAccNat.toBaseAcc]
        rw [vec16_get_modify _ j p1 _ hj hp1]
        by_cases h1j : j = p1
        · subst h1j
          simp only [beq_self_eq_true, ↓reduceIte]
          have hni : (i == j) = false := by
            cases hc : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hneij
          rw [vec16_get_modify _ i j _ hi hp1, hni]
          simp only [Bool.false_eq_true, ↓reduceIte, vec16_get_modify _ j p2 _ hj hp2]
          by_cases h2j : j = p2
          · subst h2j
            simp only [beq_self_eq_true, ↓reduceIte, vec16_get_modify _ j p3 _ hj hp3]
            split
            · exact swar16Bound_mono (by omega) (swar16AddScaledFast_bound hj hb2m (hb.s4Tri j hp1 j hp2 p3 hp3))
            · exact swar16Bound_mono (by omega) (hb.s4Tri j hp1 j hp2 p3 hp3)
          · have h2j' : (j == p2) = false := by
              cases hc : (j == p2) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) h2j
            simp only [h2j', Bool.false_eq_true, ↓reduceIte]
            exact swar16Bound_mono (by omega) (hb.s4Tri j hp1 p2 hp2 p3 hp3)
        · have h1j' : (j == p1) = false := by
            cases hc : (j == p1) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) h1j
          simp only [h1j', Bool.false_eq_true, ↓reduceIte, vec16_get_modify _ i p1 _ hi hp1]
          by_cases h1i : i = p1
          · subst h1i
            simp only [beq_self_eq_true, ↓reduceIte, vec16_get_modify _ j p2 _ hj hp2]
            by_cases h2j : j = p2
            · subst h2j
              have hni : (i == j) = false := by
                cases hc : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hneij
              simp only [beq_self_eq_true, ↓reduceIte, vec16_get_modify _ i j _ hi hp2, hni, Bool.false_eq_true]
              rw [vec16_get_modify _ j p3 _ hj hp3]
              split
              · exact swar16Bound_mono (by omega) (swar16AddNegScaledFast_bound hj hb2m (hb.s4Tri i hp1 j hp2 p3 hp3))
              · exact swar16Bound_mono (by omega) (hb.s4Tri i hp1 j hp2 p3 hp3)
            · have h2j' : (j == p2) = false := by
                cases hc : (j == p2) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) h2j
              simp only [h2j', Bool.false_eq_true, ↓reduceIte, vec16_get_modify _ i p2 _ hi hp2]
              by_cases h2i : i = p2
              · subst h2i
                simp only [beq_self_eq_true, ↓reduceIte, vec16_get_modify _ j p3 _ hj hp3]
                by_cases h3j : j = p3
                · subst h3j
                  have hni : (i == j) = false := by
                    cases hc : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hneij
                  simp only [beq_self_eq_true, ↓reduceIte, vec16_get_modify _ i j _ hi hp3, hni, Bool.false_eq_true]
                  exact swar16Bound_mono (by omega) (swar16AddScaledFast_bound hj hb2m (hb.s4Tri i hp1 i hp2 j hp3))
                · have h3j' : (j == p3) = false := by
                    cases hc : (j == p3) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) h3j
                  simp only [h3j', Bool.false_eq_true, ↓reduceIte, vec16_get_modify _ i p3 _ hi hp3]
                  split
                  · exact swar16Bound_mono (by omega) (swar16AddNegScaledFast_bound hj hb2m (swar16AddScaledFast_bound hi hb2m (hb.s4Tri i hp1 i hp2 p3 hp3)))
                  · exact swar16Bound_mono (by omega) (hb.s4Tri i hp1 i hp2 p3 hp3)
              · have h2i' : (i == p2) = false := by
                  cases hc : (i == p2) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) h2i
                simp only [h2i', Bool.false_eq_true, ↓reduceIte]
                exact swar16Bound_mono (by omega) (hb.s4Tri i hp1 p2 hp2 p3 hp3)
          · have h1i' : (i == p1) = false := by
              cases hc : (i == p1) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) h1i
            simp only [h1i', Bool.false_eq_true, ↓reduceIte]
            exact swar16Bound_mono (by omega) (hb.s4Tri p1 hp1 p2 hp2 p3 hp3)
      · intro k hk l hl; exact swar16Bound_mono (by omega) (hb.s4Out2 k hk l hl)
      · intro k hk; exact swar16Bound_mono (by omega) (hb.s4Out3 k hk)

theorem buildR8PairsNatLoopJ_sound (k0Num32 : Vec16I) (i : Nat) (hi : i < 16) :
    ∀ rem j B st, rem + j = 16 → i < j → BaseAccBounded B st.toBaseAcc →
      (buildR8PairsNatLoopJ (kModOf k0Num32) ((kModOf k0Num32).map negMod32) i rem j st).map BaseAccNat.toBaseAcc =
        buildR8PairsLoopJ k0Num32 i rem st.toBaseAcc ∧
      ∀ st', buildR8PairsNatLoopJ (kModOf k0Num32) ((kModOf k0Num32).map negMod32) i rem j st = some st' →
        BaseAccBounded (B + rem * 64 * W8_MAX) st'.toBaseAcc := by
  intro rem
  induction rem with
  | zero =>
    intro j B st _ _ hb
    refine ⟨rfl, fun st' h => ?_⟩
    simp only [buildR8PairsNatLoopJ, Option.some.injEq] at h; subst h
    simpa using hb
  | succ r ih =>
    intro j B st hrj hij hb
    unfold buildR8PairsNatLoopJ buildR8PairsLoopJ
    have hj_eq : 16 - (r + 1) = j := by omega
    rw [hj_eq]
    simp only [hij, decide_true, ↓reduceIte]
    have hp := addR8PairSignPos_sound k0Num32 i j B hi (by omega) hij st hb
    cases h1 : addR8PairSignPos (kModOf k0Num32) i j st with
    | none =>
      rw [h1] at hp
      have h1' : addR8PairSign k0Num32 i j 1 st.toBaseAcc = none := hp.1.symm
      simp [h1']
    | some st1 =>
      rw [h1] at hp
      have h1' : addR8PairSign k0Num32 i j 1 st.toBaseAcc = some st1.toBaseAcc := hp.1.symm
      rw [h1']; dsimp only
      have hb1 := hp.2 st1 rfl
      have hn := addR8PairSignNeg_sound k0Num32 i j (B + 32 * W8_MAX) hi (by omega) hij st1 hb1
      cases h2 : addR8PairSignNeg (kModOf k0Num32) ((kModOf k0Num32).map negMod32) i j st1 with
      | none =>
        rw [h2] at hn
        have h2' : addR8PairSign k0Num32 i j (-1) st1.toBaseAcc = none := hn.1.symm
        simp [h2']
      | some st2 =>
        rw [h2] at hn
        have h2' : addR8PairSign k0Num32 i j (-1) st1.toBaseAcc = some st2.toBaseAcc := hn.1.symm
        rw [h2']; dsimp only
        have hb2 : BaseAccBounded (B + 64 * W8_MAX) st2.toBaseAcc := by
          have := hn.2 st2 rfl
          rwa [show B + 32 * W8_MAX + 32 * W8_MAX = B + 64 * W8_MAX by omega] at this
        have hrec := ih (j + 1) (B + 64 * W8_MAX) st2 (by omega) (by omega) hb2
        refine ⟨hrec.1, fun st' hst' => ?_⟩
        have hbf := hrec.2 st' hst'
        rwa [show B + 64 * W8_MAX + r * 64 * W8_MAX = B + (r + 1) * 64 * W8_MAX by
          rw [Nat.add_mul, Nat.one_mul, Nat.add_mul]; omega] at hbf

theorem buildR8PairsLoopJ_skip (k0Num32 : Vec16I) (i : Nat) :
    ∀ rem st, 15 - i ≤ rem → rem ≤ 16 →
      buildR8PairsLoopJ k0Num32 i rem st = buildR8PairsLoopJ k0Num32 i (15 - i) st := by
  intro rem
  induction rem with
  | zero =>
    intro st h1 _
    have h0 : 15 - i = 0 := by omega
    rw [h0]
  | succ r ih =>
    intro st h1 h2
    by_cases heq : r + 1 = 15 - i
    · rw [heq]
    · conv => lhs; unfold buildR8PairsLoopJ
      have hnot : ¬ (i < 16 - (r + 1)) := by omega
      simp only [hnot, decide_false, Bool.false_eq_true, ↓reduceIte]
      exact ih st (by omega) (by omega)

theorem buildR8PairsNatLoopI_sound (k0Num32 : Vec16I) :
    ∀ rem i B st, rem + i = 15 → BaseAccBounded B st.toBaseAcc →
      (buildR8PairsNatLoopI (kModOf k0Num32) ((kModOf k0Num32).map negMod32) rem i st).map BaseAccNat.toBaseAcc =
        buildR8PairsLoopI k0Num32 (rem + 1) st.toBaseAcc ∧
      ∀ st', buildR8PairsNatLoopI (kModOf k0Num32) ((kModOf k0Num32).map negMod32) rem i st = some st' →
        BaseAccBounded (B + (rem * (rem + 1) / 2) * 64 * W8_MAX) st'.toBaseAcc := by
  intro rem
  induction rem with
  | zero =>
    intro i B st hi hb
    unfold buildR8PairsNatLoopI buildR8PairsLoopI
    dsimp only
    have hi15 : 16 - 1 = 15 := rfl
    rw [hi15, buildR8PairsLoopJ_skip k0Num32 15 16 st.toBaseAcc (by omega) (by omega)]
    simp only [Nat.sub_self, buildR8PairsLoopJ, buildR8PairsLoopI]
    refine ⟨rfl, fun st' h => ?_⟩
    injection h with h'; subst h'
    simpa using hb
  | succ r ih =>
    intro i B st hi hb
    unfold buildR8PairsNatLoopI buildR8PairsLoopI
    dsimp only
    have hi_eq : 16 - (r + 1 + 1) = i := by omega
    rw [hi_eq, buildR8PairsLoopJ_skip k0Num32 i 16 st.toBaseAcc (by omega) (by omega)]
    have hj := buildR8PairsNatLoopJ_sound k0Num32 i (by omega) (15 - i) (i + 1) B st (by omega) (by omega) hb
    cases h1 : buildR8PairsNatLoopJ (kModOf k0Num32) ((kModOf k0Num32).map negMod32) i (15 - i) (i + 1) st with
    | none =>
      rw [h1] at hj
      have h1' : buildR8PairsLoopJ k0Num32 i (15 - i) st.toBaseAcc = none := hj.1.symm
      simp [h1']
    | some st1 =>
      rw [h1] at hj
      have h1' : buildR8PairsLoopJ k0Num32 i (15 - i) st.toBaseAcc = some st1.toBaseAcc := hj.1.symm
      rw [h1']
      have hb1 := hj.2 st1 rfl
      have hrec := ih (i + 1) (B + (15 - i) * 64 * W8_MAX) st1 (by omega) hb1
      refine ⟨hrec.1, fun st' hst' => ?_⟩
      have hbf := hrec.2 st' hst'
      have htri : (15 - i) + r * (r + 1) / 2 = (r + 1) * (r + 1 + 1) / 2 := by
        have h15 : 15 - i = r + 1 := by omega
        rw [h15]
        have hmul : (r + 1) * (r + 2) = 2 * (r + 1) + r * (r + 1) := by
          simp only [Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one]; omega
        rw [hmul, Nat.add_comm (2 * (r + 1)), Nat.add_mul_div_left _ _ (by omega : 0 < 2)]
        omega
      have hbound : B + (15 - i) * 64 * W8_MAX + r * (r + 1) / 2 * 64 * W8_MAX =
          B + (r + 1) * (r + 1 + 1) / 2 * 64 * W8_MAX := by
        rw [Nat.add_assoc, ← Nat.add_mul, ← Nat.add_mul, htri]
      rwa [hbound] at hbf

/-! ### 5. `buildSupportCombinedFast` = `buildSupportCombined` & `B_SUP` Bound -/

theorem mkRow8Phase8_rel
    (bM kA kB kC kLast kAn kBn kCn kLn : Nat) (bI kAI kBI kCI kLI : Int)
    (hb : (bM : Int) % 32 = ((bI % 32) + 32) % 32)
    (hA : kA = mod32Int kAI) (hB : kB = mod32Int kBI) (hC : kC = mod32Int kCI) (hL : kLast = mod32Int kLI)
    (hAn : kAn = mod32Int (-kAI)) (hBn : kBn = mod32Int (-kBI)) (hCn : kCn = mod32Int (-kCI)) (hLn : kLn = mod32Int (-kLI)) :
    (match mkRow8Phase8 bM kA kB kC kLast kAn kBn kCn kLn, mkRow8Phase bI kAI kBI kCI kLI with
     | none, none => True
     | some v8, some v56 => Vec8Rel 1 v8 v56
     | _, _ => False) := by
  have hMod : ∀ (x y z w : Int) (xM yM zM wM : Nat),
      xM = mod32Int x → yM = mod32Int y → zM = mod32Int z → wM = mod32Int w →
      phaseIdx8OfMod ((bM + xM + yM + zM + wM) % 32) = phaseIdx8Nat (bI + x + y + z + w) := by
    intro x y z w xM yM zM wM hx hy hz hw
    subst hx hy hz hw
    apply phaseIdx8OfMod_eq
    have hx' := mod32Int_coe x; have hy' := mod32Int_coe y
    have hz' := mod32Int_coe z; have hw' := mod32Int_coe w
    simp only [Int.natCast_add, Int.ofNat_eq_natCast]
    rw [hx', hy', hz', hw']
    omega
  have e0 : phaseIdx8OfMod ((bM + kA + kB + kC + kLast) % 32) = phaseIdx8Nat (bI + kAI + kBI + kCI + kLI) :=
    hMod kAI kBI kCI kLI kA kB kC kLast hA hB hC hL
  have e1 : phaseIdx8OfMod ((bM + kAn + kB + kC + kLn) % 32) = phaseIdx8Nat (bI - kAI + kBI + kCI - kLI) := by
    rw [show bI - kAI + kBI + kCI - kLI = bI + (-kAI) + kBI + kCI + (-kLI) by omega]
    exact hMod (-kAI) kBI kCI (-kLI) kAn kB kC kLn hAn hB hC hLn
  have e2 : phaseIdx8OfMod ((bM + kA + kBn + kC + kLn) % 32) = phaseIdx8Nat (bI + kAI - kBI + kCI - kLI) := by
    rw [show bI + kAI - kBI + kCI - kLI = bI + kAI + (-kBI) + kCI + (-kLI) by omega]
    exact hMod kAI (-kBI) kCI (-kLI) kA kBn kC kLn hA hBn hC hLn
  have e3 : phaseIdx8OfMod ((bM + kAn + kBn + kC + kLast) % 32) = phaseIdx8Nat (bI - kAI - kBI + kCI + kLI) := by
    rw [show bI - kAI - kBI + kCI + kLI = bI + (-kAI) + (-kBI) + kCI + kLI by omega]
    exact hMod (-kAI) (-kBI) kCI kLI kAn kBn kC kLast hAn hBn hC hL
  have e4 : phaseIdx8OfMod ((bM + kA + kB + kCn + kLn) % 32) = phaseIdx8Nat (bI + kAI + kBI - kCI - kLI) := by
    rw [show bI + kAI + kBI - kCI - kLI = bI + kAI + kBI + (-kCI) + (-kLI) by omega]
    exact hMod kAI kBI (-kCI) (-kLI) kA kB kCn kLn hA hB hCn hLn
  have e5 : phaseIdx8OfMod ((bM + kAn + kB + kCn + kLast) % 32) = phaseIdx8Nat (bI - kAI + kBI - kCI + kLI) := by
    rw [show bI - kAI + kBI - kCI + kLI = bI + (-kAI) + kBI + (-kCI) + kLI by omega]
    exact hMod (-kAI) kBI (-kCI) kLI kAn kB kCn kLast hAn hB hCn hL
  have e6 : phaseIdx8OfMod ((bM + kA + kBn + kCn + kLast) % 32) = phaseIdx8Nat (bI + kAI - kBI - kCI + kLI) := by
    rw [show bI + kAI - kBI - kCI + kLI = bI + kAI + (-kBI) + (-kCI) + kLI by omega]
    exact hMod kAI (-kBI) (-kCI) kLI kA kBn kCn kLast hA hBn hCn hL
  have e7 : phaseIdx8OfMod ((bM + kAn + kBn + kCn + kLn) % 32) = phaseIdx8Nat (bI - kAI - kBI - kCI - kLI) := by
    rw [show bI - kAI - kBI - kCI - kLI = bI + (-kAI) + (-kBI) + (-kCI) + (-kLI) by omega]
    exact hMod (-kAI) (-kBI) (-kCI) (-kLI) kAn kBn kCn kLn hAn hBn hCn hLn
  unfold mkRow8Phase8 mkRow8Phase
  rw [e0, e1, e2, e3, e4, e5, e6, e7]
  have hlt : ∀ x r, phaseIdx8Nat x = some r → r < 8 := by
    intro x r hx; unfold phaseIdx8Nat at hx; dsimp only at hx
    cases hc : (((x % 32) + 32) % 32 % 4 == 0) with
    | true => simp only [hc, ↓reduceIte, Option.some.injEq] at hx; omega
    | false => simp only [hc, Bool.false_eq_true, ↓reduceIte] at hx; contradiction
  cases h0 : phaseIdx8Nat (bI + kAI + kBI + kCI + kLI) with
  | none => trivial
  | some r0 =>
  cases h1 : phaseIdx8Nat (bI - kAI + kBI + kCI - kLI) with
  | none => trivial
  | some r1 =>
  cases h2 : phaseIdx8Nat (bI + kAI - kBI + kCI - kLI) with
  | none => trivial
  | some r2 =>
  cases h3 : phaseIdx8Nat (bI - kAI - kBI + kCI + kLI) with
  | none => trivial
  | some r3 =>
  cases h4 : phaseIdx8Nat (bI + kAI + kBI - kCI - kLI) with
  | none => trivial
  | some r4 =>
  cases h5 : phaseIdx8Nat (bI - kAI + kBI - kCI + kLI) with
  | none => trivial
  | some r5 =>
  cases h6 : phaseIdx8Nat (bI + kAI - kBI - kCI + kLI) with
  | none => trivial
  | some r6 =>
  cases h7 : phaseIdx8Nat (bI - kAI - kBI - kCI - kLI) with
  | none => trivial
  | some r7 =>
    exact ⟨p2Rel_unit r0 (hlt _ _ h0), p2Rel_unit r1 (hlt _ _ h1),
           p2Rel_unit r2 (hlt _ _ h2), p2Rel_unit r3 (hlt _ _ h3),
           p2Rel_unit r4 (hlt _ _ h4), p2Rel_unit r5 (hlt _ _ h5),
           p2Rel_unit r6 (hlt _ _ h6), p2Rel_unit r7 (hlt _ _ h7)⟩

theorem buildMat64Phase8_rel
    (s0 kA kB kC kD kE kF kLast kAn kBn kCn kDn kEn kFn kLn : Nat)
    (s0I kAI kBI kCI kDI kEI kFI kLI : Int)
    (hs0 : s0 = mod32Int s0I)
    (hA : kA = mod32Int kAI) (hB : kB = mod32Int kBI) (hC : kC = mod32Int kCI)
    (hD : kD = mod32Int kDI) (hE : kE = mod32Int kEI) (hF : kF = mod32Int kFI) (hL : kLast = mod32Int kLI)
    (hAn : kAn = mod32Int (-kAI)) (hBn : kBn = mod32Int (-kBI)) (hCn : kCn = mod32Int (-kCI))
    (hDn : kDn = mod32Int (-kDI)) (hEn : kEn = mod32Int (-kEI)) (hFn : kFn = mod32Int (-kFI)) (hLn : kLn = mod32Int (-kLI)) :
    ∀ m8, buildMat64Phase8 s0 kA kB kC kD kE kF kLast kAn kBn kCn kDn kEn kFn kLn = some m8 →
      ∃ m56, buildMat64Phase s0I kAI kBI kCI kDI kEI kFI kLI = some m56 ∧ Mat64Rel 1 m8 m56 := by
  have hBase : ∀ (d e f : Int) (dM eM fM : Nat),
      dM = mod32Int d → eM = mod32Int e → fM = mod32Int f →
      (((s0 + dM + eM + fM) % 32 : Nat) : Int) % 32 = (((s0I + d + e + f) % 32) + 32) % 32 := by
    intro d e f dM eM fM hd he hf
    subst hs0 hd he hf
    have h0 := mod32Int_coe s0I; have h1 := mod32Int_coe d
    have h2 := mod32Int_coe e; have h3 := mod32Int_coe f
    have hdm := congrArg (fun x : Nat => (x : Int)) (Nat.div_add_mod (mod32Int s0I + mod32Int d + mod32Int e + mod32Int f) 32)
    have h32 : ((32 : Nat) : Int) = 32 := rfl
    simp only [Int.natCast_add, Int.natCast_mul, h32] at hdm
    have hlt : (mod32Int s0I + mod32Int d + mod32Int e + mod32Int f) % 32 < 32 := Nat.mod_lt _ (by omega)
    omega
  have hLneg : kLast = mod32Int (-(-kLI)) := by rw [Int.neg_neg]; exact hL
  have r0 := mkRow8Phase8_rel _ kA kB kC kLast kAn kBn kCn kLn (s0I + kDI + kEI + kFI) kAI kBI kCI kLI
    (hBase kDI kEI kFI kD kE kF hD hE hF) hA hB hC hL hAn hBn hCn hLn
  have r1 := mkRow8Phase8_rel _ kA kB kC kLn kAn kBn kCn kLast (s0I - kDI + kEI + kFI) kAI kBI kCI (-kLI)
    (by rw [show s0I - kDI + kEI + kFI = s0I + (-kDI) + kEI + kFI by omega]; exact hBase (-kDI) kEI kFI kDn kE kF hDn hE hF)
    hA hB hC hLn hAn hBn hCn hLneg
  have r2 := mkRow8Phase8_rel _ kA kB kC kLn kAn kBn kCn kLast (s0I + kDI - kEI + kFI) kAI kBI kCI (-kLI)
    (by rw [show s0I + kDI - kEI + kFI = s0I + kDI + (-kEI) + kFI by omega]; exact hBase kDI (-kEI) kFI kD kEn kF hD hEn hF)
    hA hB hC hLn hAn hBn hCn hLneg
  have r3 := mkRow8Phase8_rel _ kA kB kC kLast kAn kBn kCn kLn (s0I - kDI - kEI + kFI) kAI kBI kCI kLI
    (by rw [show s0I - kDI - kEI + kFI = s0I + (-kDI) + (-kEI) + kFI by omega]; exact hBase (-kDI) (-kEI) kFI kDn kEn kF hDn hEn hF)
    hA hB hC hL hAn hBn hCn hLn
  have r4 := mkRow8Phase8_rel _ kA kB kC kLn kAn kBn kCn kLast (s0I + kDI + kEI - kFI) kAI kBI kCI (-kLI)
    (by rw [show s0I + kDI + kEI - kFI = s0I + kDI + kEI + (-kFI) by omega]; exact hBase kDI kEI (-kFI) kD kE kFn hD hE hFn)
    hA hB hC hLn hAn hBn hCn hLneg
  have r5 := mkRow8Phase8_rel _ kA kB kC kLast kAn kBn kCn kLn (s0I - kDI + kEI - kFI) kAI kBI kCI kLI
    (by rw [show s0I - kDI + kEI - kFI = s0I + (-kDI) + kEI + (-kFI) by omega]; exact hBase (-kDI) kEI (-kFI) kDn kE kFn hDn hE hFn)
    hA hB hC hL hAn hBn hCn hLn
  have r6 := mkRow8Phase8_rel _ kA kB kC kLast kAn kBn kCn kLn (s0I + kDI - kEI - kFI) kAI kBI kCI kLI
    (by rw [show s0I + kDI - kEI - kFI = s0I + kDI + (-kEI) + (-kFI) by omega]; exact hBase kDI (-kEI) (-kFI) kD kEn kFn hD hEn hFn)
    hA hB hC hL hAn hBn hCn hLn
  have r7 := mkRow8Phase8_rel _ kA kB kC kLn kAn kBn kCn kLast (s0I - kDI - kEI - kFI) kAI kBI kCI (-kLI)
    (by rw [show s0I - kDI - kEI - kFI = s0I + (-kDI) + (-kEI) + (-kFI) by omega]; exact hBase (-kDI) (-kEI) (-kFI) kDn kEn kFn hDn hEn hFn)
    hA hB hC hLn hAn hBn hCn hLneg
  intro m8 hm8
  unfold buildMat64Phase8 at hm8
  unfold buildMat64Phase
  cases h0a : mkRow8Phase8 ((s0 + kD + kE + kF) % 32) kA kB kC kLast kAn kBn kCn kLn <;> rw [h0a] at hm8 r0
  · contradiction
  cases h0b : mkRow8Phase (s0I + kDI + kEI + kFI) kAI kBI kCI kLI <;> rw [h0b] at r0
  · exact False.elim r0
  cases h1a : mkRow8Phase8 ((s0 + kDn + kE + kF) % 32) kA kB kC kLn kAn kBn kCn kLast <;> rw [h1a] at hm8 r1
  · contradiction
  cases h1b : mkRow8Phase (s0I - kDI + kEI + kFI) kAI kBI kCI (-kLI) <;> rw [h1b] at r1
  · exact False.elim r1
  cases h2a : mkRow8Phase8 ((s0 + kD + kEn + kF) % 32) kA kB kC kLn kAn kBn kCn kLast <;> rw [h2a] at hm8 r2
  · contradiction
  cases h2b : mkRow8Phase (s0I + kDI - kEI + kFI) kAI kBI kCI (-kLI) <;> rw [h2b] at r2
  · exact False.elim r2
  cases h3a : mkRow8Phase8 ((s0 + kDn + kEn + kF) % 32) kA kB kC kLast kAn kBn kCn kLn <;> rw [h3a] at hm8 r3
  · contradiction
  cases h3b : mkRow8Phase (s0I - kDI - kEI + kFI) kAI kBI kCI kLI <;> rw [h3b] at r3
  · exact False.elim r3
  cases h4a : mkRow8Phase8 ((s0 + kD + kE + kFn) % 32) kA kB kC kLn kAn kBn kCn kLast <;> rw [h4a] at hm8 r4
  · contradiction
  cases h4b : mkRow8Phase (s0I + kDI + kEI - kFI) kAI kBI kCI (-kLI) <;> rw [h4b] at r4
  · exact False.elim r4
  cases h5a : mkRow8Phase8 ((s0 + kDn + kE + kFn) % 32) kA kB kC kLast kAn kBn kCn kLn <;> rw [h5a] at hm8 r5
  · contradiction
  cases h5b : mkRow8Phase (s0I - kDI + kEI - kFI) kAI kBI kCI kLI <;> rw [h5b] at r5
  · exact False.elim r5
  cases h6a : mkRow8Phase8 ((s0 + kD + kEn + kFn) % 32) kA kB kC kLast kAn kBn kCn kLn <;> rw [h6a] at hm8 r6
  · contradiction
  cases h6b : mkRow8Phase (s0I + kDI - kEI - kFI) kAI kBI kCI kLI <;> rw [h6b] at r6
  · exact False.elim r6
  cases h7a : mkRow8Phase8 ((s0 + kDn + kEn + kFn) % 32) kA kB kC kLn kAn kBn kCn kLast <;> rw [h7a] at hm8 r7
  · contradiction
  cases h7b : mkRow8Phase (s0I - kDI - kEI - kFI) kAI kBI kCI (-kLI) <;> rw [h7b] at r7
  · exact False.elim r7
  injection hm8 with hm8'; subst hm8'
  exact ⟨_, rfl, r0, r1, r2, r3, r4, r5, r6, r7⟩

def collectOutersList (k0Num32 : Vec16I) :
    List Nat → Vec8 Nat → Vec8 Nat → List (Nat × Nat) → Option (Vec8 Nat × Vec8 Nat × List (Nat × Nat))
  | [], cnt, msk, ods => some (cnt, msk, ods)
  | pOut :: rest, cnt, msk, ods =>
    match phaseIdx8Nat (2 * k0Num32.getNat pOut) with
    | none => none
    | some dlt =>
      collectOutersList k0Num32 rest (cnt.modify dlt (· + 1)) (msk.modify dlt (· + sh56 pOut)) ((pOut, dlt) :: ods)

theorem collectOuters_eq_list (k0Num32 : Vec16I) (sup : List Nat) :
    ∀ (rem : Nat) (cnt msk : Vec8 Nat) (ods : List (Nat × Nat)), rem ≤ 16 →
      collectOuters k0Num32 sup rem cnt msk ods =
      collectOutersList k0Num32 (((List.range 16).drop (16 - rem)).filter (fun p => !sup.contains p)) cnt msk ods := by
  intro rem
  induction rem with
  | zero =>
    intro cnt msk ods _
    have hnil : (List.range 16).drop (16 - 0) = [] := rfl
    rw [hnil]; rfl
  | succ r ih =>
    intro cnt msk ods hr
    have hdrop : (List.range 16).drop (16 - (r + 1)) = (16 - (r + 1)) :: (List.range 16).drop (16 - r) := by
      have hidx : 16 - (r + 1) < (List.range 16).length := by simp; omega
      have hget : (List.range 16)[16 - (r + 1)] = 16 - (r + 1) := by simp
      have h1 := List.drop_eq_getElem_cons hidx
      rw [hget, show 16 - (r + 1) + 1 = 16 - r by omega] at h1
      exact h1
    rw [hdrop, List.filter_cons]
    unfold collectOuters
    dsimp only
    cases hc : sup.contains (16 - (r + 1)) with
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      exact ih cnt msk ods (by omega)
    | false =>
      simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte]
      unfold collectOutersList
      cases hph : phaseIdx8Nat (2 * k0Num32.getNat (16 - (r + 1))) with
      | none => rfl
      | some dlt => exact ih _ _ _ (by omega)

theorem sumVec8_modify_add1 (v : Vec8 Nat) (d : Nat) (hd : d < 8) :
    sumVec8 (v.modify d (· + 1)) = sumVec8 v + 1 := by
  cases v
  match d with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 => simp only [sumVec8, Vec8.modify]; omega
  | _ + 8 => omega

theorem vec8_get_modify {α : Type} (v : Vec8 α) (i j : Nat) (f : α → α) (hi : i < 8) (hj : j < 8) :
    (v.modify i f).get j = if i == j then f (v.get j) else v.get j := by
  match i with
  | 0|1|2|3|4|5|6|7 =>
    match j with
    | 0|1|2|3|4|5|6|7 => rfl
    | _ + 8 => omega
  | _ + 8 => omega

theorem vec8_get_replicate {α : Type} (x : α) (i : Nat) : (Vec8.replicate x).get i = x := by
  match i with | 0|1|2|3|4|5|6|7 => rfl | _ + 8 => rfl

def Swar16MaskBound (M m : Nat) : Prop :=
  ∃ c : Vec16 Nat, (∀ r < 16, c.get r ≤ M) ∧ m = pack16_56 c

theorem swar16MaskBound_zero : Swar16MaskBound 0 0 :=
  ⟨Vec16.replicate 0, fun r _ => by rw [vec16_get_replicate]; exact Nat.le_refl 0, pack16_56_zero.symm⟩

theorem swar16MaskBound_mono {M1 M2 m : Nat} (h : M1 ≤ M2) (hm : Swar16MaskBound M1 m) :
    Swar16MaskBound M2 m := by
  rcases hm with ⟨c, hc, rfl⟩
  exact ⟨c, fun r hr => Nat.le_trans (hc r hr) h, rfl⟩

theorem swar16MaskBound_add_sh56 {M m p : Nat} (hp : p < 16) (hm : Swar16MaskBound M m) :
    Swar16MaskBound (M + 1) (m + sh56 p) := by
  rcases hm with ⟨c, hc, rfl⟩
  refine ⟨Vec16.zipWith Nat.add c ((Vec16.replicate 0).set p 1), fun r hr => ?_, ?_⟩
  · have hzip : (Vec16.zipWith Nat.add c ((Vec16.replicate 0).set p 1)).get r =
        c.get r + ((Vec16.replicate 0).set p 1).get r := by
      match r with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
    rw [hzip, vec16_get_set _ p r 1 hp hr, vec16_get_replicate]
    have := hc r hr
    by_cases hpr : (p == r) = true <;> simp [hpr] <;> omega
  · rw [pack16_56_add, pack16_56_unit p 1 hp, Nat.one_mul]

theorem collectOutersNat_spec (k0Num32 : Vec16I) (supV outV : Vec8 Nat)
    (hvalid : validSupportPairB (supV, outV) = true)
    (cnt msk : Vec8 Nat) (ods : List (Nat × Nat))
    (h : collectOutersNat (kModOf k0Num32) outV = some (cnt, msk, ods)) :
    collectOuters k0Num32 (vec8ToList supV) 16 (Vec8.replicate 0) (Vec8.replicate 0) [] = some (cnt, msk, ods) ∧
    sumVec8 cnt = 8 ∧
    (∀ d < 8, Swar16MaskBound 8 (msk.get d)) ∧
    ods.length = 8 ∧
    (∀ x, x ∈ ods → x.1 < 16 ∧ x.2 < 8) := by
  unfold validSupportPairB at hvalid
  simp only [Bool.and_eq_true, beq_iff_eq] at hvalid
  rcases hvalid with ⟨_, hout⟩
  have hmem16 : ∀ p, p ∈ vec8ToList outV → p < 16 := by
    intro p hp; rw [hout] at hp; exact List.mem_range.mp (List.mem_filter.mp hp).1
  have hp0 : outV.e0 < 16 := hmem16 _ (by simp [vec8ToList])
  have hp1 : outV.e1 < 16 := hmem16 _ (by simp [vec8ToList])
  have hp2 : outV.e2 < 16 := hmem16 _ (by simp [vec8ToList])
  have hp3 : outV.e3 < 16 := hmem16 _ (by simp [vec8ToList])
  have hp4 : outV.e4 < 16 := hmem16 _ (by simp [vec8ToList])
  have hp5 : outV.e5 < 16 := hmem16 _ (by simp [vec8ToList])
  have hp6 : outV.e6 < 16 := hmem16 _ (by simp [vec8ToList])
  have hp7 : outV.e7 < 16 := hmem16 _ (by simp [vec8ToList])
  have hph : ∀ p < 16, phaseIdx8OfMod ((2 * (kModOf k0Num32).get p) % 32) =
      phaseIdx8Nat (2 * k0Num32.getNat p) := by
    intro p hp; rw [kModOf_get k0Num32 p hp]; apply phaseIdx8OfMod_eq
    have hp' := mod32Int_coe (k0Num32.getNat p)
    simp only [Int.natCast_mul, Int.ofNat_eq_natCast]; rw [hp']; omega
  have hph_lt : ∀ p r, phaseIdx8Nat (2 * k0Num32.getNat p) = some r → r < 8 := by
    intro p r hx; unfold phaseIdx8Nat at hx; dsimp only at hx
    cases hc : (((2 * k0Num32.getNat p % 32) + 32) % 32 % 4 == 0) with
    | true => simp only [hc, ↓reduceIte, Option.some.injEq] at hx; omega
    | false => simp only [hc, Bool.false_eq_true, ↓reduceIte] at hx; contradiction
  unfold collectOutersNat at h
  rw [hph _ hp0, hph _ hp1, hph _ hp2, hph _ hp3, hph _ hp4, hph _ hp5, hph _ hp6, hph _ hp7] at h
  cases h0 : phaseIdx8Nat (2 * k0Num32.getNat outV.e0) <;> rw [h0] at h
  · contradiction
  cases h1 : phaseIdx8Nat (2 * k0Num32.getNat outV.e1) <;> rw [h1] at h
  · contradiction
  cases h2 : phaseIdx8Nat (2 * k0Num32.getNat outV.e2) <;> rw [h2] at h
  · contradiction
  cases h3 : phaseIdx8Nat (2 * k0Num32.getNat outV.e3) <;> rw [h3] at h
  · contradiction
  cases h4 : phaseIdx8Nat (2 * k0Num32.getNat outV.e4) <;> rw [h4] at h
  · contradiction
  cases h5 : phaseIdx8Nat (2 * k0Num32.getNat outV.e5) <;> rw [h5] at h
  · contradiction
  cases h6 : phaseIdx8Nat (2 * k0Num32.getNat outV.e6) <;> rw [h6] at h
  · contradiction
  cases h7 : phaseIdx8Nat (2 * k0Num32.getNat outV.e7) <;> rw [h7] at h
  · contradiction
  rename_i d0 d1 d2 d3 d4 d5 d6 d7
  injection h with h'
  have hd0 := hph_lt _ _ h0; have hd1 := hph_lt _ _ h1; have hd2 := hph_lt _ _ h2; have hd3 := hph_lt _ _ h3
  have hd4 := hph_lt _ _ h4; have hd5 := hph_lt _ _ h5; have hd6 := hph_lt _ _ h6; have hd7 := hph_lt _ _ h7
  have hcol : collectOuters k0Num32 (vec8ToList supV) 16 (Vec8.replicate 0) (Vec8.replicate 0) [] =
      some (cnt, msk, ods) := by
    rw [collectOuters_eq_list k0Num32 (vec8ToList supV) 16 _ _ _ (Nat.le_refl 16)]
    simp only [Nat.sub_self, List.drop_zero, ← hout]
    simp only [vec8ToList, collectOutersList, h0, h1, h2, h3, h4, h5, h6, h7]
    exact congrArg some h'
  rcases Prod.mk.inj h' with ⟨hc_eq, hmo⟩
  rcases Prod.mk.inj hmo with ⟨hm_eq, ho_eq⟩
  have hmsk_step : ∀ (M : Nat) (v : Vec8 Nat) (d p : Nat),
      d < 8 → p < 16 → (∀ k < 8, Swar16MaskBound M (v.get k)) →
      ∀ k < 8, Swar16MaskBound (M + 1) ((v.modify d (· + sh56 p)).get k) := by
    intro M v d p hd hp hv k hk
    rw [vec8_get_modify _ d k _ hd hk]
    by_cases hdk : (d == k) = true
    · simp only [hdk, ↓reduceIte]; exact swar16MaskBound_add_sh56 hp (hv k hk)
    · simp only [hdk, ↓reduceIte]; exact swar16MaskBound_mono (by omega) (hv k hk)
  refine ⟨hcol, ?_, ?_, ?_, ?_⟩
  · rw [← hc_eq, sumVec8_modify_add1 _ _ hd7, sumVec8_modify_add1 _ _ hd6, sumVec8_modify_add1 _ _ hd5,
        sumVec8_modify_add1 _ _ hd4, sumVec8_modify_add1 _ _ hd3, sumVec8_modify_add1 _ _ hd2,
        sumVec8_modify_add1 _ _ hd1, sumVec8_modify_add1 _ _ hd0]
    rfl
  · rw [← hm_eq]
    have b0 : ∀ k < 8, Swar16MaskBound 0 ((Vec8.replicate 0).get k) := fun k _ => by
      rw [vec8_get_replicate]; exact swar16MaskBound_zero
    have b1 := hmsk_step 0 _ d0 outV.e0 hd0 hp0 b0
    have b2 := hmsk_step 1 _ d1 outV.e1 hd1 hp1 b1
    have b3 := hmsk_step 2 _ d2 outV.e2 hd2 hp2 b2
    have b4 := hmsk_step 3 _ d3 outV.e3 hd3 hp3 b3
    have b5 := hmsk_step 4 _ d4 outV.e4 hd4 hp4 b4
    have b6 := hmsk_step 5 _ d5 outV.e5 hd5 hp5 b5
    have b7 := hmsk_step 6 _ d6 outV.e6 hd6 hp6 b6
    exact hmsk_step 7 _ d7 outV.e7 hd7 hp7 b7
  · rw [← ho_eq]; rfl
  · intro x hx
    rw [← ho_eq] at hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨hp7, hd7⟩
    · exact ⟨hp6, hd6⟩
    · exact ⟨hp5, hd5⟩
    · exact ⟨hp4, hd4⟩
    · exact ⟨hp3, hd3⟩
    · exact ⟨hp2, hd2⟩
    · exact ⟨hp1, hd1⟩
    · exact ⟨hp0, hd0⟩

theorem collectActiveDlts_spec (msk : Vec8 Nat) (hmsk : ∀ d < 8, Swar16MaskBound 8 (msk.get d)) :
    ∀ k acc, k ≤ 8 → (∀ x, x ∈ acc → x.1 < 8 ∧ Swar16MaskBound 8 x.2) →
      (collectActiveDlts msk k acc).length ≤ acc.length + k ∧
      (∀ x, x ∈ collectActiveDlts msk k acc → x.1 < 8 ∧ Swar16MaskBound 8 x.2) := by
  intro k
  induction k with
  | zero => intro acc _ hacc; exact ⟨by simp [collectActiveDlts], hacc⟩
  | succ r ih =>
    intro acc hr hacc
    unfold collectActiveDlts
    cases hz : (msk.get r == 0) with
    | true =>
      simp only [hz, ↓reduceIte]
      have hrec := ih acc (by omega) hacc
      exact ⟨by omega, hrec.2⟩
    | false =>
      simp only [hz, Bool.false_eq_true, ↓reduceIte]
      have hrec := ih ((r, msk.get r) :: acc) (by omega) (fun x hx => by
        rcases List.mem_cons.mp hx with rfl | hmem
        · exact ⟨by omega, hmsk r (by omega)⟩
        · exact hacc x hmem)
      simp only [List.length_cons] at hrec
      exact ⟨by omega, hrec.2⟩

theorem swar16Bound_add_mask2 {B M D scale omask : Nat} {pn : SWAR16} {v : P2}
    (hmask : Swar16MaskBound M omask) (hv : v.p ≤ D ∧ v.n ≤ D) (hb : Swar16Bound B pn) :
    Swar16Bound (B + (scale * D) * M) (pn.1 + (scale * v.p) * omask, pn.2 + (scale * v.n) * omask) := by
  rcases hmask with ⟨c, hc, rfl⟩
  have hmul_pack : ∀ (val : Nat), val * pack16_56 c = pack16_56 (c.map (fun x => val * x)) := by
    intro val
    unfold pack16_56 polyVal
    rw [← sumNat_mul_left]
    apply sumNat_congr; intro k _
    dsimp only; rw [vec16_get_map, Nat.mul_assoc]
  have hterm : Swar16Bound ((scale * D) * M) ((scale * v.p) * pack16_56 c, (scale * v.n) * pack16_56 c) := by
    refine ⟨c.map (fun x => (scale * v.p) * x), c.map (fun x => (scale * v.n) * x), fun r hr => ?_,
            hmul_pack (scale * v.p), hmul_pack (scale * v.n)⟩
    rw [vec16_get_map, vec16_get_map]
    exact ⟨Nat.mul_le_mul (Nat.mul_le_mul_left scale hv.1) (hc r hr),
           Nat.mul_le_mul (Nat.mul_le_mul_left scale hv.2) (hc r hr)⟩
  exact swar16Bound_add hb hterm

theorem addActiveDlts8PN_sound {Bd : Nat} {d8 d56 : P2} (scale kMul : Nat)
    (wV : Vec8 (Vec8 P2)) (wP : Vec8 P2)
    (hd : P2Rel Bd d8 d56) (hBd : Bd < 256)
    (hwEq : ∀ d < 8, packW8RevP2 (wV.get d) = wP.get d)
    (hwB : ∀ d < 8, WVecBound W12_MAX (wV.get d))
    (hBW : Bd * W12_MAX < sh56_1) :
    ∀ (dlts : List (Nat × Nat)) (p0 n0 p1 n1 B : Nat),
      (∀ x, x ∈ dlts → x.1 < 8 ∧ Swar16MaskBound 8 x.2) →
      Swar16Bound B (p0 + kMul * p1, n0 + kMul * n1) →
      let res8 := addActiveDlts8PN d8 scale wV dlts p1 n1
      (p0 + kMul * res8.1, n0 + kMul * res8.2) =
        addActiveDltsPN d56 (kMul * scale) wP dlts (p0 + kMul * p1) (n0 + kMul * n1) ∧
      Swar16Bound (B + dlts.length * ((kMul * scale * (Bd * W12_MAX)) * 8))
        (p0 + kMul * res8.1, n0 + kMul * res8.2) := by
  intro dlts
  induction dlts with
  | nil =>
    intro p0 n0 p1 n1 B _ hb
    refine ⟨rfl, by simpa [addActiveDlts8PN] using hb⟩
  | cons hd_dlt tl ih =>
    intro p0 n0 p1 n1 B hdlts hb
    rcases hd_dlt with ⟨dlt, omask⟩
    have ⟨hdlt_lt, hmask⟩ := hdlts (dlt, omask) List.mem_cons_self
    have htl : ∀ x, x ∈ tl → x.1 < 8 ∧ Swar16MaskBound 8 x.2 :=
      fun x hx => hdlts x (List.mem_cons_of_mem _ hx)
    have ⟨hdot_eq, hdot_p, hdot_n⟩ :=
      dot8Scalar_eq_dotKronCancel (wV.get dlt) hd hBd (hwB dlt hdlt_lt) hBW
    rw [hwEq dlt hdlt_lt] at hdot_eq
    unfold addActiveDlts8PN addActiveDltsPN
    dsimp only
    rw [hdot_eq]
    have hp_rew : p0 + kMul * (p1 + scale * (dotKronCancel d56 (wP.get dlt)).p * omask) =
        (p0 + kMul * p1) + (kMul * scale * (dotKronCancel d56 (wP.get dlt)).p) * omask := by
      rw [Nat.mul_add]; simp only [Nat.mul_assoc]; rw [Nat.add_assoc]
    have hn_rew : n0 + kMul * (n1 + scale * (dotKronCancel d56 (wP.get dlt)).n * omask) =
        (n0 + kMul * n1) + (kMul * scale * (dotKronCancel d56 (wP.get dlt)).n) * omask := by
      rw [Nat.mul_add]; simp only [Nat.mul_assoc]; rw [Nat.add_assoc]
    have hvp : (dotKronCancel d56 (wP.get dlt)).p ≤ Bd * W12_MAX := by rw [← hdot_eq]; exact hdot_p
    have hvn : (dotKronCancel d56 (wP.get dlt)).n ≤ Bd * W12_MAX := by rw [← hdot_eq]; exact hdot_n
    have hb1 : Swar16Bound (B + (kMul * scale * (Bd * W12_MAX)) * 8)
        (p0 + kMul * (p1 + scale * (dotKronCancel d56 (wP.get dlt)).p * omask),
         n0 + kMul * (n1 + scale * (dotKronCancel d56 (wP.get dlt)).n * omask)) := by
      rw [hp_rew, hn_rew]
      exact swar16Bound_add_mask2 (scale := kMul * scale) hmask ⟨hvp, hvn⟩ hb
    have hrec := ih p0 n0 (p1 + scale * (dotKronCancel d56 (wP.get dlt)).p * omask)
      (n1 + scale * (dotKronCancel d56 (wP.get dlt)).n * omask)
      (B + (kMul * scale * (Bd * W12_MAX)) * 8) htl hb1
    refine ⟨?_, ?_⟩
    · rw [← hp_rew, ← hn_rew]; exact hrec.1
    · have hlen : (B + kMul * scale * (Bd * W12_MAX) * 8) + tl.length * (kMul * scale * (Bd * W12_MAX) * 8) =
          B + (tl.length + 1) * (kMul * scale * (Bd * W12_MAX) * 8) := by
        rw [Nat.add_mul, Nat.one_mul]; omega
      simpa only [List.length_cons, hlen] using hrec.2

theorem addOutersDiagM0QabFast_sound {d8 d56 : P2} (hd : P2Rel 128 d8 d56) :
    ∀ (ods : List (Nat × Nat)) (B : Nat) (m0 qab : Vec16 SWAR16),
      (∀ x, x ∈ ods → x.1 < 16 ∧ x.2 < 8) →
      Vec16SwarBound B m0 → Vec16SwarBound B qab →
      addOutersDiagM0QabFast d8 ods m0 qab = addOutersDiagM0Qab d56 ods m0 qab ∧
      Vec16SwarBound (B + ods.length * (4 * (128 * W12_MAX))) (addOutersDiagM0QabFast d8 ods m0 qab).1 ∧
      Vec16SwarBound (B + ods.length * (4 * (128 * W12_MAX))) (addOutersDiagM0QabFast d8 ods m0 qab).2 := by
  intro ods
  induction ods with
  | nil => intro B m0 qab _ hm hq; exact ⟨rfl, by simpa [addOutersDiagM0QabFast] using hm, by simpa [addOutersDiagM0QabFast] using hq⟩
  | cons hd_o tl ih =>
    intro B m0 qab hods hm hq
    rcases hd_o with ⟨pOut, dlt⟩
    have ⟨hpOut, hdlt⟩ := hods (pOut, dlt) List.mem_cons_self
    have htl : ∀ x, x ∈ tl → x.1 < 16 ∧ x.2 < 8 := fun x hx => hods x (List.mem_cons_of_mem _ hx)
    have hBW : 128 * W12_MAX < sh56_1 := by decide
    have h0eq : packW8RevP2 (w12d_0m_v.get dlt) = w12d_0mP.get dlt := by
      have h := w12d_0m_v_eq ⟨dlt, hdlt⟩; dsimp only at h; rw [h, packW8RevP2_vec8IntSplit]
      match dlt with | 0|1|2|3|4|5|6|7 => rfl | _+8 => omega
    have h2eq : packW8RevP2 (w12d_2p_v.get dlt) = w12d_2pP.get dlt := by
      have h := w12d_2p_v_eq ⟨dlt, hdlt⟩; dsimp only at h; rw [h, packW8RevP2_vec8IntSplit]
      match dlt with | 0|1|2|3|4|5|6|7 => rfl | _+8 => omega
    have ⟨hv0, hv0p, hv0n⟩ := dot8Scalar_eq_dotKronCancel (w12d_0m_v.get dlt) hd (by omega) (w12d_0m_v_bound ⟨dlt, hdlt⟩) hBW
    have ⟨hv2, hv2p, hv2n⟩ := dot8Scalar_eq_dotKronCancel (w12d_2p_v.get dlt) hd (by omega) (w12d_2p_v_bound ⟨dlt, hdlt⟩) hBW
    rw [h0eq] at hv0; rw [h2eq] at hv2
    unfold addOutersDiagM0QabFast addOutersDiagM0Qab
    dsimp only
    rw [hv0, hv2]
    have hm1 : Vec16SwarBound (B + 4 * (128 * W12_MAX))
        (m0.modify pOut (fun row => swar16AddMaskP2 row (sh56 pOut) 4 (dotKronCancel d56 (w12d_0mP.get dlt)))) := by
      apply vec16SwarBound_modify (by omega) hpOut hm
      intro row hrow; unfold swar16AddMaskP2
      exact swar16Bound_add_single pOut _ _ hpOut (Nat.mul_le_mul_left 4 (by rw [← hv0]; exact hv0p))
        (Nat.mul_le_mul_left 4 (by rw [← hv0]; exact hv0n)) hrow
    have hq1 : Vec16SwarBound (B + 4 * (128 * W12_MAX))
        (qab.modify pOut (fun row => swar16AddMaskP2 row (sh56 pOut) 4 (dotKronCancel d56 (w12d_2pP.get dlt)))) := by
      apply vec16SwarBound_modify (by omega) hpOut hq
      intro row hrow; unfold swar16AddMaskP2
      exact swar16Bound_add_single pOut _ _ hpOut (Nat.mul_le_mul_left 4 (by rw [← hv2]; exact hv2p))
        (Nat.mul_le_mul_left 4 (by rw [← hv2]; exact hv2n)) hrow
    have hrec := ih (B + 4 * (128 * W12_MAX)) _ _ htl hm1 hq1
    have hlen : B + 4 * (128 * W12_MAX) + tl.length * (4 * (128 * W12_MAX)) =
        B + (tl.length + 1) * (4 * (128 * W12_MAX)) := by
      rw [Nat.add_mul, Nat.one_mul]; omega
    exact ⟨hrec.1, by simpa only [List.length_cons, hlen] using hrec.2.1,
           by simpa only [List.length_cons, hlen] using hrec.2.2⟩

theorem addOutersPairM0QabFast_sound_pw {d8 d56 : P2} (sa : Nat) (hsa : sa < 16) (hd : P2Rel 128 d8 d56) :
    ∀ (ods : List (Nat × Nat)) (Bf : Nat → Nat) (m0 qab : Vec16 SWAR16),
      (∀ x, x ∈ ods → x.1 < 16 ∧ x.2 < 8) →
      (∀ k < 16, Swar16Bound (Bf k) (m0.get k)) →
      (∀ k < 16, Swar16Bound (Bf k) (qab.get k)) →
      addOutersPairM0QabFast sa d8 ods m0 qab = addOutersPairM0Qab sa d56 ods m0 qab ∧
      (∀ k < 16, Swar16Bound (Bf k + ods.length * (2 * (128 * W12_MAX))) ((addOutersPairM0QabFast sa d8 ods m0 qab).1.get k)) ∧
      (∀ k < 16, Swar16Bound (Bf k + ods.length * (2 * (128 * W12_MAX))) ((addOutersPairM0QabFast sa d8 ods m0 qab).2.get k)) := by
  intro ods
  induction ods with
  | nil => intro Bf m0 qab _ hm hq; exact ⟨rfl, fun k hk => by simpa [addOutersPairM0QabFast] using hm k hk, fun k hk => by simpa [addOutersPairM0QabFast] using hq k hk⟩
  | cons hd_o tl ih =>
    intro Bf m0 qab hods hm hq
    rcases hd_o with ⟨pOut, dlt⟩
    have ⟨hpOut, hdlt⟩ := hods (pOut, dlt) List.mem_cons_self
    have htl : ∀ x, x ∈ tl → x.1 < 16 ∧ x.2 < 8 := fun x hx => hods x (List.mem_cons_of_mem _ hx)
    have hBW : 128 * W12_MAX < sh56_1 := by decide
    have h0eq : packW8RevP2 (w12d_0m_v.get dlt) = w12d_0mP.get dlt := by
      have h := w12d_0m_v_eq ⟨dlt, hdlt⟩; dsimp only at h; rw [h, packW8RevP2_vec8IntSplit]
      match dlt with | 0|1|2|3|4|5|6|7 => rfl | _+8 => omega
    have h2eq : packW8RevP2 (w12d_2p_v.get dlt) = w12d_2pP.get dlt := by
      have h := w12d_2p_v_eq ⟨dlt, hdlt⟩; dsimp only at h; rw [h, packW8RevP2_vec8IntSplit]
      match dlt with | 0|1|2|3|4|5|6|7 => rfl | _+8 => omega
    have ⟨hv0, hv0p, hv0n⟩ := dot8Scalar_eq_dotKronCancel (w12d_0m_v.get dlt) hd (by omega) (w12d_0m_v_bound ⟨dlt, hdlt⟩) hBW
    have ⟨hv2, hv2p, hv2n⟩ := dot8Scalar_eq_dotKronCancel (w12d_2p_v.get dlt) hd (by omega) (w12d_2p_v_bound ⟨dlt, hdlt⟩) hBW
    rw [h0eq] at hv0; rw [h2eq] at hv2
    unfold addOutersPairM0QabFast addOutersPairM0Qab
    dsimp only
    rw [sort2Nat_eq, hv0, hv2]
    have hlo : (sort2 sa pOut).1 < 16 := by unfold sort2; split <;> omega
    have hhi : (sort2 sa pOut).2 < 16 := by unfold sort2; split <;> omega
    let Bf1 : Nat → Nat := fun k => Bf k + 2 * (128 * W12_MAX)
    have hm1 : ∀ k < 16, Swar16Bound (Bf1 k)
        ((m0.modify (sort2 sa pOut).1 (fun row => swar16AddMaskP2 row (sh56 (sort2 sa pOut).2) 2 (dotKronCancel d56 (w12d_0mP.get dlt)))).get k) := by
      intro k hk; rw [vec16_get_modify _ _ k _ hlo hk]
      by_cases he : ((sort2 sa pOut).1 == k) = true
      · simp only [he, ↓reduceIte]; unfold swar16AddMaskP2 Bf1
        exact swar16Bound_add_single _ _ _ hhi (Nat.mul_le_mul_left 2 (by rw [← hv0]; exact hv0p))
          (Nat.mul_le_mul_left 2 (by rw [← hv0]; exact hv0n)) (hm k hk)
      · simp only [he, Bool.false_eq_true, ↓reduceIte]; unfold Bf1; exact swar16Bound_mono (by omega) (hm k hk)
    have hq1 : ∀ k < 16, Swar16Bound (Bf1 k)
        ((qab.modify (sort2 sa pOut).1 (fun row => swar16AddMaskP2 row (sh56 (sort2 sa pOut).2) 2 (dotKronCancel d56 (w12d_2pP.get dlt)))).get k) := by
      intro k hk; rw [vec16_get_modify _ _ k _ hlo hk]
      by_cases he : ((sort2 sa pOut).1 == k) = true
      · simp only [he, ↓reduceIte]; unfold swar16AddMaskP2 Bf1
        exact swar16Bound_add_single _ _ _ hhi (Nat.mul_le_mul_left 2 (by rw [← hv2]; exact hv2p))
          (Nat.mul_le_mul_left 2 (by rw [← hv2]; exact hv2n)) (hq k hk)
      · simp only [he, Bool.false_eq_true, ↓reduceIte]; unfold Bf1; exact swar16Bound_mono (by omega) (hq k hk)
    have hrec := ih Bf1 _ _ htl hm1 hq1
    refine ⟨hrec.1, fun k hk => ?_, fun k hk => ?_⟩
    · have hlen : Bf k + 2 * (128 * W12_MAX) + tl.length * (2 * (128 * W12_MAX)) =
          Bf k + (tl.length + 1) * (2 * (128 * W12_MAX)) := by rw [Nat.add_mul, Nat.one_mul]; omega
      simpa only [Bf1, List.length_cons, hlen] using hrec.2.1 k hk
    · have hlen : Bf k + 2 * (128 * W12_MAX) + tl.length * (2 * (128 * W12_MAX)) =
          Bf k + (tl.length + 1) * (2 * (128 * W12_MAX)) := by rw [Nat.add_mul, Nat.one_mul]; omega
      simpa only [Bf1, List.length_cons, hlen] using hrec.2.2 k hk

theorem map64Dot8_eq {B W : Nat} {m8 m56 : Vec8 (Vec8 P2)} (w : Vec8 P2)
    (hm : Mat64Rel B m8 m56) (hB : B < 256) (hw : WVecBound W w) (hBW : B * W < sh56_1) :
    map64Dot8 w m8 = map64Dot (packW8RevP2 w) m56 ∧
    (∀ i j, (((map64Dot8 w m8).get i).get j).p ≤ B * W) ∧
    (∀ i j, (((map64Dot8 w m8).get i).get j).n ≤ B * W) := by
  have hv : ∀ {v8 v56 : Vec8 P2}, Vec8Rel B v8 v56 →
      mapVec8Dot8 w v8 = mapVec8P2 (packW8RevP2 w) v56 ∧
      (∀ j, ((mapVec8Dot8 w v8).get j).p ≤ B * W) ∧
      (∀ j, ((mapVec8Dot8 w v8).get j).n ≤ B * W) := by
    intro v8 v56 hrel
    rcases hrel with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
    have d0 := dot8Scalar_eq_dotKronCancel w h0 hB hw hBW
    have d1 := dot8Scalar_eq_dotKronCancel w h1 hB hw hBW
    have d2 := dot8Scalar_eq_dotKronCancel w h2 hB hw hBW
    have d3 := dot8Scalar_eq_dotKronCancel w h3 hB hw hBW
    have d4 := dot8Scalar_eq_dotKronCancel w h4 hB hw hBW
    have d5 := dot8Scalar_eq_dotKronCancel w h5 hB hw hBW
    have d6 := dot8Scalar_eq_dotKronCancel w h6 hB hw hBW
    have d7 := dot8Scalar_eq_dotKronCancel w h7 hB hw hBW
    refine ⟨?_, ?_, ?_⟩
    · unfold mapVec8Dot8 mapVec8P2; rw [d0.1, d1.1, d2.1, d3.1, d4.1, d5.1, d6.1, d7.1]
    · intro j; match j with
      | 0 => exact d0.2.1 | 1 => exact d1.2.1 | 2 => exact d2.2.1 | 3 => exact d3.2.1
      | 4 => exact d4.2.1 | 5 => exact d5.2.1 | 6 => exact d6.2.1 | _ + 7 => exact d7.2.1
    · intro j; match j with
      | 0 => exact d0.2.2 | 1 => exact d1.2.2 | 2 => exact d2.2.2 | 3 => exact d3.2.2
      | 4 => exact d4.2.2 | 5 => exact d5.2.2 | 6 => exact d6.2.2 | _ + 7 => exact d7.2.2
  rcases hm with ⟨r0, r1, r2, r3, r4, r5, r6, r7⟩
  have e0 := hv r0; have e1 := hv r1; have e2 := hv r2; have e3 := hv r3
  have e4 := hv r4; have e5 := hv r5; have e6 := hv r6; have e7 := hv r7
  refine ⟨?_, ?_, ?_⟩
  · unfold map64Dot8 map64Dot; rw [e0.1, e1.1, e2.1, e3.1, e4.1, e5.1, e6.1, e7.1]
  · intro i j; match i with
    | 0 => exact e0.2.1 j | 1 => exact e1.2.1 j | 2 => exact e2.2.1 j | 3 => exact e3.2.1 j
    | 4 => exact e4.2.1 j | 5 => exact e5.2.1 j | 6 => exact e6.2.1 j | _ + 7 => exact e7.2.1 j
  · intro i j; match i with
    | 0 => exact e0.2.2 j | 1 => exact e1.2.2 j | 2 => exact e2.2.2 j | 3 => exact e3.2.2 j
    | 4 => exact e4.2.2 j | 5 => exact e5.2.2 j | 6 => exact e6.2.2 j | _ + 7 => exact e7.2.2 j

def M_COMB : Nat := 64 * W8_MAX + 1024 * W12_MAX

theorem evalMat64R8_bound {D : Nat} (m : Vec8 (Vec8 P2)) (hm : ∀ i j, ((m.get i).get j).p ≤ D ∧ ((m.get i).get j).n ≤ D)
    (mask8 : Nat) : (evalMat64R8 m mask8).p ≤ D ∧ (evalMat64R8 m mask8).n ≤ D := by
  unfold evalMat64R8; exact hm _ _

theorem evalMat128R12_bound {D : Nat} (lo hi : Vec8 (Vec8 P2))
    (hlo : ∀ i j, ((lo.get i).get j).p ≤ D ∧ ((lo.get i).get j).n ≤ D)
    (hhi : ∀ i j, ((hi.get i).get j).p ≤ D ∧ ((hi.get i).get j).n ≤ D) (mask8 : Nat) :
    (evalMat128R12 lo hi mask8).p ≤ D ∧ (evalMat128R12 lo hi mask8).n ≤ D := by
  unfold evalMat128R12; dsimp only
  cases ((mask8 / 128) % 2 == 1) with
  | true =>
    simp only [↓reduceIte, negP2]
    cases ((127 - mask8 % 128) / 64 == 0) with
    | true => simp only [↓reduceIte]; exact ⟨(hlo _ _).2, (hlo _ _).1⟩
    | false => simp only [Bool.false_eq_true, ↓reduceIte]; exact ⟨(hhi _ _).2, (hhi _ _).1⟩
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    cases (mask8 % 128 / 64 == 0) with
    | true => simp only [↓reduceIte]; exact hlo _ _
    | false => simp only [Bool.false_eq_true, ↓reduceIte]; exact hhi _ _

theorem buildSupLoopDUnrolled_sound
    (supV : Vec8 Nat) (hsup : ∀ k < 8, supV.get k < 16)
    (h8 h12Lo h12Hi : Vec8 (Vec8 P2))
    (hb8 : ∀ i j, ((h8.get i).get j).p ≤ 64 * W8_MAX ∧ ((h8.get i).get j).n ≤ 64 * W8_MAX)
    (hbLo : ∀ i j, ((h12Lo.get i).get j).p ≤ 1024 * W12_MAX ∧ ((h12Lo.get i).get j).n ≤ 1024 * W12_MAX)
    (hbHi : ∀ i j, ((h12Hi.get i).get j).p ≤ 1024 * W12_MAX ∧ ((h12Hi.get i).get j).n ≤ 1024 * W12_MAX)
    (a b c : Nat) (hab : a ≤ b) (hbc : b ≤ c) (hc8 : c < 8)
    (p0 n0 B : Nat) (hB : Swar16Bound B (p0, n0)) :
    let supSh : Vec8 Nat := ⟨sh56 supV.e0, sh56 supV.e1, sh56 supV.e2, sh56 supV.e3,
                             sh56 supV.e4, sh56 supV.e5, sh56 supV.e6, sh56 supV.e7⟩
    let pC := comb64With128 addP2 h8 h12Lo h12Hi
    let nC := comb64With128 subP2 h8 h12Lo h12Hi
    let ba := bit8 a
    let bab := match Nat.beq b a with | true => 0 | false => ba + bit8 b
    let babc := match Nat.beq c b with | true => ba | false => bab + bit8 c
    buildSupLoopDUnrolled supSh pC.1 pC.2 nC.1 nC.2 bab babc c p0 n0 =
      buildSupLoopDPN supV h8 h12Lo h12Hi babc (8 - c) c p0 n0 ∧
    Swar16Bound (B + (8 - c) * M_COMB) (buildSupLoopDUnrolled supSh pC.1 pC.2 nC.1 nC.2 bab babc c p0 n0) := by
  intro supSh pC nC ba bab babc
  have hcomb : ∀ mask, evalComb128 pC.1 pC.2 nC.1 nC.2 mask = addP2 (evalMat64R8 h8 mask) (evalMat128R12 h12Lo h12Hi mask) :=
    fun mask => evalComb128_eq h8 h12Lo h12Hi mask
  have hcomb_b : ∀ mask, (evalComb128 pC.1 pC.2 nC.1 nC.2 mask).p ≤ M_COMB ∧ (evalComb128 pC.1 pC.2 nC.1 nC.2 mask).n ≤ M_COMB := by
    intro mask; rw [hcomb mask]; unfold addP2 M_COMB
    have b1 := evalMat64R8_bound h8 hb8 mask
    have b2 := evalMat128R12_bound h12Lo h12Hi hbLo hbHi mask
    exact ⟨Nat.add_le_add b1.1 b2.1, Nat.add_le_add b1.2 b2.2⟩
  have hstep_b : ∀ (Bp pn1 pn2 mask d : Nat), d < 8 → Swar16Bound Bp (pn1, pn2) →
      Swar16Bound (Bp + M_COMB)
        (pn1 + (evalComb128 pC.1 pC.2 nC.1 nC.2 mask).p * sh56 (supV.get d),
         pn2 + (evalComb128 pC.1 pC.2 nC.1 nC.2 mask).n * sh56 (supV.get d)) := by
    intro Bp pn1 pn2 mask d hd hbp
    exact swar16Bound_add_single (supV.get d) _ _ (hsup d hd) (hcomb_b mask).1 (hcomb_b mask).2 hbp
  have hflip_c : bab = flipBit babc (bit8 c) := by
    have hf := flipBit_fin8 ⟨a, by omega⟩ ⟨b, by omega⟩ ⟨c, hc8⟩ ⟨c, hc8⟩ hab hbc (Nat.le_refl c)
    have hcc : Nat.beq c c = true := (nat_beq_iff c c).mpr rfl
    simpa [hcc, ba, bab, babc] using hf.2.2.1
  have hflip_gt : ∀ d, c < d → d < 8 → babc + bit8 d = flipBit babc (bit8 d) := by
    intro d hcd hd8
    have hf := flipBit_fin8 ⟨a, by omega⟩ ⟨b, by omega⟩ ⟨c, hc8⟩ ⟨d, hd8⟩ hab hbc (Nat.le_of_lt hcd)
    have hne : Nat.beq d c = false := by
      cases hx : Nat.beq d c with | false => rfl | true => rw [Nat.beq_eq] at hx; omega
    simpa [hne, ba, bab, babc] using hf.2.2.1
  match c with
  | 0 =>
    dsimp only [buildSupLoopDUnrolled, supSh]
    simp only [buildSupLoopDPN, Vec8.get]
    refine ⟨?_, ?_⟩
    · rw [← hflip_c, ← hflip_gt 1 (by omega) (by omega), ← hflip_gt 2 (by omega) (by omega),
          ← hflip_gt 3 (by omega) (by omega), ← hflip_gt 4 (by omega) (by omega),
          ← hflip_gt 5 (by omega) (by omega), ← hflip_gt 6 (by omega) (by omega), ← hflip_gt 7 (by omega) (by omega)]
      simp only [hcomb, addP2, bit8]
    · have s0 := hstep_b B p0 n0 bab 0 (by omega) hB
      have s1 := hstep_b _ _ _ (babc + 2) 1 (by omega) s0
      have s2 := hstep_b _ _ _ (babc + 4) 2 (by omega) s1
      have s3 := hstep_b _ _ _ (babc + 8) 3 (by omega) s2
      have s4 := hstep_b _ _ _ (babc + 16) 4 (by omega) s3
      have s5 := hstep_b _ _ _ (babc + 32) 5 (by omega) s4
      have s6 := hstep_b _ _ _ (babc + 64) 6 (by omega) s5
      have s7 := hstep_b _ _ _ (babc + 128) 7 (by omega) s6
      exact swar16Bound_mono (by omega) s7
  | 1 =>
    dsimp only [buildSupLoopDUnrolled, supSh]
    simp only [buildSupLoopDPN, Vec8.get]
    refine ⟨?_, ?_⟩
    · rw [← hflip_c, ← hflip_gt 2 (by omega) (by omega), ← hflip_gt 3 (by omega) (by omega),
          ← hflip_gt 4 (by omega) (by omega), ← hflip_gt 5 (by omega) (by omega),
          ← hflip_gt 6 (by omega) (by omega), ← hflip_gt 7 (by omega) (by omega)]
      simp only [hcomb, addP2, bit8]
    · have s1 := hstep_b B p0 n0 bab 1 (by omega) hB
      have s2 := hstep_b _ _ _ (babc + 4) 2 (by omega) s1
      have s3 := hstep_b _ _ _ (babc + 8) 3 (by omega) s2
      have s4 := hstep_b _ _ _ (babc + 16) 4 (by omega) s3
      have s5 := hstep_b _ _ _ (babc + 32) 5 (by omega) s4
      have s6 := hstep_b _ _ _ (babc + 64) 6 (by omega) s5
      have s7 := hstep_b _ _ _ (babc + 128) 7 (by omega) s6
      exact swar16Bound_mono (by omega) s7
  | 2 =>
    dsimp only [buildSupLoopDUnrolled, supSh]
    simp only [buildSupLoopDPN, Vec8.get]
    refine ⟨?_, ?_⟩
    · rw [← hflip_c, ← hflip_gt 3 (by omega) (by omega), ← hflip_gt 4 (by omega) (by omega),
          ← hflip_gt 5 (by omega) (by omega), ← hflip_gt 6 (by omega) (by omega), ← hflip_gt 7 (by omega) (by omega)]
      simp only [hcomb, addP2, bit8]
    · have s2 := hstep_b B p0 n0 bab 2 (by omega) hB
      have s3 := hstep_b _ _ _ (babc + 8) 3 (by omega) s2
      have s4 := hstep_b _ _ _ (babc + 16) 4 (by omega) s3
      have s5 := hstep_b _ _ _ (babc + 32) 5 (by omega) s4
      have s6 := hstep_b _ _ _ (babc + 64) 6 (by omega) s5
      have s7 := hstep_b _ _ _ (babc + 128) 7 (by omega) s6
      exact swar16Bound_mono (by omega) s7
  | 3 =>
    dsimp only [buildSupLoopDUnrolled, supSh]
    simp only [buildSupLoopDPN, Vec8.get]
    refine ⟨?_, ?_⟩
    · rw [← hflip_c, ← hflip_gt 4 (by omega) (by omega), ← hflip_gt 5 (by omega) (by omega),
          ← hflip_gt 6 (by omega) (by omega), ← hflip_gt 7 (by omega) (by omega)]
      simp only [hcomb, addP2, bit8]
    · have s3 := hstep_b B p0 n0 bab 3 (by omega) hB
      have s4 := hstep_b _ _ _ (babc + 16) 4 (by omega) s3
      have s5 := hstep_b _ _ _ (babc + 32) 5 (by omega) s4
      have s6 := hstep_b _ _ _ (babc + 64) 6 (by omega) s5
      have s7 := hstep_b _ _ _ (babc + 128) 7 (by omega) s6
      exact swar16Bound_mono (by omega) s7
  | 4 =>
    dsimp only [buildSupLoopDUnrolled, supSh]
    simp only [buildSupLoopDPN, Vec8.get]
    refine ⟨?_, ?_⟩
    · rw [← hflip_c, ← hflip_gt 5 (by omega) (by omega), ← hflip_gt 6 (by omega) (by omega),
          ← hflip_gt 7 (by omega) (by omega)]
      simp only [hcomb, addP2, bit8]
    · have s4 := hstep_b B p0 n0 bab 4 (by omega) hB
      have s5 := hstep_b _ _ _ (babc + 32) 5 (by omega) s4
      have s6 := hstep_b _ _ _ (babc + 64) 6 (by omega) s5
      have s7 := hstep_b _ _ _ (babc + 128) 7 (by omega) s6
      exact swar16Bound_mono (by omega) s7
  | 5 =>
    dsimp only [buildSupLoopDUnrolled, supSh]
    simp only [buildSupLoopDPN, Vec8.get]
    refine ⟨?_, ?_⟩
    · rw [← hflip_c, ← hflip_gt 6 (by omega) (by omega), ← hflip_gt 7 (by omega) (by omega)]
      simp only [hcomb, addP2, bit8]
    · have s5 := hstep_b B p0 n0 bab 5 (by omega) hB
      have s6 := hstep_b _ _ _ (babc + 64) 6 (by omega) s5
      have s7 := hstep_b _ _ _ (babc + 128) 7 (by omega) s6
      exact swar16Bound_mono (by omega) s7
  | 6 =>
    dsimp only [buildSupLoopDUnrolled, supSh]
    simp only [buildSupLoopDPN, Vec8.get]
    refine ⟨?_, ?_⟩
    · rw [← hflip_c, ← hflip_gt 7 (by omega) (by omega)]
      simp only [hcomb, addP2, bit8]
    · have s6 := hstep_b B p0 n0 bab 6 (by omega) hB
      have s7 := hstep_b _ _ _ (babc + 128) 7 (by omega) s6
      exact swar16Bound_mono (by omega) s7
  | 7 =>
    dsimp only [buildSupLoopDUnrolled, supSh]
    simp only [buildSupLoopDPN, Vec8.get]
    refine ⟨?_, ?_⟩
    · rw [← hflip_c]; simp only [hcomb, addP2, bit8]
    · exact swar16Bound_mono (by omega) (hstep_b B p0 n0 bab 7 (by omega) hB)
  | _ + 8 => omega

theorem buildSupportCombinedFast_sound (k0Num32 : Vec16I) (pair : Vec8 Nat × Vec8 Nat)
    (hvalid : validSupportPairB pair = true)
    (B : Nat) (st : BaseAccNat) (hb : BaseAccBounded B st.toBaseAcc)
    (st' : BaseAccNat)
    (hrun : buildSupportCombinedFast (kModOf k0Num32) ((kModOf k0Num32).map negMod32) st pair = some st') :
    buildSupportCombined k0Num32 st.toBaseAcc (vec8ToList pair.1) = some st'.toBaseAcc ∧
    BaseAccBounded (B + B_SUP) st'.toBaseAcc := by
  rcases pair with ⟨supV, outV⟩
  have hvalid0 := hvalid
  unfold validSupportPairB at hvalid0
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hvalid0
  rcases hvalid0 with ⟨⟨⟨⟨⟨⟨⟨⟨hs01, hs12⟩, hs23⟩, hs34⟩, hs45⟩, hs56⟩, hs67⟩, hs7⟩, _⟩
  have hsup_lt : ∀ k < 8, supV.get k < 16 := fun k hk => by
    match k with
    | 0 => exact Nat.lt_trans hs01 (Nat.lt_trans hs12 (Nat.lt_trans hs23 (Nat.lt_trans hs34 (Nat.lt_trans hs45 (Nat.lt_trans hs56 (Nat.lt_trans hs67 hs7))))))
    | 1 => exact Nat.lt_trans hs12 (Nat.lt_trans hs23 (Nat.lt_trans hs34 (Nat.lt_trans hs45 (Nat.lt_trans hs56 (Nat.lt_trans hs67 hs7)))))
    | 2 => exact Nat.lt_trans hs23 (Nat.lt_trans hs34 (Nat.lt_trans hs45 (Nat.lt_trans hs56 (Nat.lt_trans hs67 hs7))))
    | 3 => exact Nat.lt_trans hs34 (Nat.lt_trans hs45 (Nat.lt_trans hs56 (Nat.lt_trans hs67 hs7)))
    | 4 => exact Nat.lt_trans hs45 (Nat.lt_trans hs56 (Nat.lt_trans hs67 hs7))
    | 5 => exact Nat.lt_trans hs56 (Nat.lt_trans hs67 hs7)
    | 6 => exact Nat.lt_trans hs67 hs7
    | 7 => exact hs7
    | _ + 8 => omega
  have hsup_strict : ∀ i j, i < j → j < 8 → supV.get i < supV.get j := fun i j hij hj => by
    have hstep : ∀ k < 7, supV.get k < supV.get (k + 1) := fun k hk => by
      match k with
      | 0 => exact hs01 | 1 => exact hs12 | 2 => exact hs23 | 3 => exact hs34
      | 4 => exact hs45 | 5 => exact hs56 | 6 => exact hs67 | _ + 7 => omega
    have hchain : ∀ d, i + d + 1 < 8 → supV.get i < supV.get (i + d + 1) := by
      intro d
      induction d with
      | zero => intro h; exact hstep i (by omega)
      | succ d' ih => intro h; exact Nat.lt_trans (ih (by omega)) (hstep (i + d' + 1) (by omega))
    have hj_eq : j = i + (j - i - 1) + 1 := by omega
    rw [hj_eq]; exact hchain (j - i - 1) (by omega)
  unfold buildSupportCombinedFast at hrun
  unfold buildSupportCombined
  have hlist : listToVec8Nat (vec8ToList supV) = some supV := rfl
  rw [hlist]
  dsimp only at hrun ⊢
  have hk0 := kModOf_get k0Num32 supV.e0 (hsup_lt 0 (by omega))
  have hk1 := kModOf_get k0Num32 supV.e1 (hsup_lt 1 (by omega))
  have hk2 := kModOf_get k0Num32 supV.e2 (hsup_lt 2 (by omega))
  have hk3 := kModOf_get k0Num32 supV.e3 (hsup_lt 3 (by omega))
  have hk4 := kModOf_get k0Num32 supV.e4 (hsup_lt 4 (by omega))
  have hk5 := kModOf_get k0Num32 supV.e5 (hsup_lt 5 (by omega))
  have hk6 := kModOf_get k0Num32 supV.e6 (hsup_lt 6 (by omega))
  have hk7 := kModOf_get k0Num32 supV.e7 (hsup_lt 7 (by omega))
  have hn0 := kNegOf_get k0Num32 supV.e0 (hsup_lt 0 (by omega))
  have hn1 := kNegOf_get k0Num32 supV.e1 (hsup_lt 1 (by omega))
  have hn2 := kNegOf_get k0Num32 supV.e2 (hsup_lt 2 (by omega))
  have hn3 := kNegOf_get k0Num32 supV.e3 (hsup_lt 3 (by omega))
  have hn4 := kNegOf_get k0Num32 supV.e4 (hsup_lt 4 (by omega))
  have hn5 := kNegOf_get k0Num32 supV.e5 (hsup_lt 5 (by omega))
  have hn6 := kNegOf_get k0Num32 supV.e6 (hsup_lt 6 (by omega))
  have hn7 := kNegOf_get k0Num32 supV.e7 (hsup_lt 7 (by omega))
  cases hm8 : buildMat64Phase8 ((kModOf k0Num32).get supV.e0) ((kModOf k0Num32).get supV.e1)
      ((kModOf k0Num32).get supV.e2) ((kModOf k0Num32).get supV.e3) ((kModOf k0Num32).get supV.e4)
      ((kModOf k0Num32).get supV.e5) ((kModOf k0Num32).get supV.e6) ((kModOf k0Num32).get supV.e7)
      (((kModOf k0Num32).map negMod32).get supV.e1) (((kModOf k0Num32).map negMod32).get supV.e2)
      (((kModOf k0Num32).map negMod32).get supV.e3) (((kModOf k0Num32).map negMod32).get supV.e4)
      (((kModOf k0Num32).map negMod32).get supV.e5) (((kModOf k0Num32).map negMod32).get supV.e6)
      (((kModOf k0Num32).map negMod32).get supV.e7) with
  | none => rw [hm8] at hrun; contradiction
  | some m8 =>
  cases hm12L : buildMat64Phase8 ((kModOf k0Num32).get supV.e6) ((kModOf k0Num32).get supV.e0)
      ((kModOf k0Num32).get supV.e1) ((kModOf k0Num32).get supV.e2) ((kModOf k0Num32).get supV.e3)
      ((kModOf k0Num32).get supV.e4) ((kModOf k0Num32).get supV.e5) (((kModOf k0Num32).map negMod32).get supV.e7)
      (((kModOf k0Num32).map negMod32).get supV.e0) (((kModOf k0Num32).map negMod32).get supV.e1)
      (((kModOf k0Num32).map negMod32).get supV.e2) (((kModOf k0Num32).map negMod32).get supV.e3)
      (((kModOf k0Num32).map negMod32).get supV.e4) (((kModOf k0Num32).map negMod32).get supV.e5)
      ((kModOf k0Num32).get supV.e7) with
  | none => rw [hm8, hm12L] at hrun; contradiction
  | some m12Lo =>
  cases hm12H : buildMat64Phase8 (((kModOf k0Num32).map negMod32).get supV.e6) ((kModOf k0Num32).get supV.e0)
      ((kModOf k0Num32).get supV.e1) ((kModOf k0Num32).get supV.e2) ((kModOf k0Num32).get supV.e3)
      ((kModOf k0Num32).get supV.e4) ((kModOf k0Num32).get supV.e5) ((kModOf k0Num32).get supV.e7)
      (((kModOf k0Num32).map negMod32).get supV.e0) (((kModOf k0Num32).map negMod32).get supV.e1)
      (((kModOf k0Num32).map negMod32).get supV.e2) (((kModOf k0Num32).map negMod32).get supV.e3)
      (((kModOf k0Num32).map negMod32).get supV.e4) (((kModOf k0Num32).map negMod32).get supV.e5)
      (((kModOf k0Num32).map negMod32).get supV.e7) with
  | none => rw [hm8, hm12L, hm12H] at hrun; contradiction
  | some m12Hi =>
  cases hout : collectOutersNat (kModOf k0Num32) outV with
  | none => rw [hm8, hm12L, hm12H, hout] at hrun; contradiction
  | some outRes =>
  rcases outRes with ⟨outerCnt, outerMask, outerDlts⟩
  rw [hm8, hm12L, hm12H, hout] at hrun
  injection hrun with hst'
  have ⟨m8_ref, hm8_ref, hm8_rel⟩ :=
    buildMat64Phase8_rel _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      (k0Num32.getNat supV.e0) (k0Num32.getNat supV.e1) (k0Num32.getNat supV.e2) (k0Num32.getNat supV.e3)
      (k0Num32.getNat supV.e4) (k0Num32.getNat supV.e5) (k0Num32.getNat supV.e6) (k0Num32.getNat supV.e7)
      hk0 hk1 hk2 hk3 hk4 hk5 hk6 hk7 hn1 hn2 hn3 hn4 hn5 hn6 hn7 m8 hm8
  have ⟨m12L_ref, hm12L_ref, hm12L_rel⟩ :=
    buildMat64Phase8_rel _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      (k0Num32.getNat supV.e6) (k0Num32.getNat supV.e0) (k0Num32.getNat supV.e1) (k0Num32.getNat supV.e2)
      (k0Num32.getNat supV.e3) (k0Num32.getNat supV.e4) (k0Num32.getNat supV.e5) (-(k0Num32.getNat supV.e7))
      hk6 hk0 hk1 hk2 hk3 hk4 hk5 hn7 hn0 hn1 hn2 hn3 hn4 hn5 (by rw [Int.neg_neg]; exact hk7) m12Lo hm12L
  have ⟨m12H_ref, hm12H_ref, hm12H_rel⟩ :=
    buildMat64Phase8_rel _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      (-(k0Num32.getNat supV.e6)) (k0Num32.getNat supV.e0) (k0Num32.getNat supV.e1) (k0Num32.getNat supV.e2)
      (k0Num32.getNat supV.e3) (k0Num32.getNat supV.e4) (k0Num32.getNat supV.e5) (k0Num32.getNat supV.e7)
      hn6 hk0 hk1 hk2 hk3 hk4 hk5 hk7 hn0 hn1 hn2 hn3 hn4 hn5 hn7 m12Hi hm12H
  have ⟨hout_ref, hcnt_sum, hmsk_b, hods_len, hods_mem⟩ :=
    collectOutersNat_spec k0Num32 supV outV hvalid outerCnt outerMask outerDlts hout
  rw [hm8_ref, hm12L_ref, hm12H_ref, hout_ref]
  let f8 := fwht64 m8; let f8_r := fwht64 m8_ref
  let t12Lo := fwht64 m12Lo; let t12Lo_r := fwht64 m12L_ref
  let t12Hi := fwht64 m12Hi; let t12Hi_r := fwht64 m12H_ref
  let f12Lo := add64 t12Lo t12Hi; let f12Lo_r := add64 t12Lo_r t12Hi_r
  let f12Hi := sub64 t12Lo t12Hi; let f12Hi_r := sub64 t12Lo_r t12Hi_r
  have hf8_rel : Mat64Rel 64 f8 f8_r := mat64Rel_fwht64 hm8_rel
  have hf12Lo_rel : Mat64Rel 128 f12Lo f12Lo_r := mat64Rel_add64 (mat64Rel_fwht64 hm12L_rel) (mat64Rel_fwht64 hm12H_rel)
  have hf12Hi_rel : Mat64Rel 128 f12Hi f12Hi_r := mat64Rel_sub64 (mat64Rel_fwht64 hm12L_rel) (mat64Rel_fwht64 hm12H_rel)
  let activeDlts := collectActiveDlts outerMask 8 []
  have ⟨hact_len, hact_mem⟩ := collectActiveDlts_spec outerMask hmsk_b 8 [] (Nat.le_refl 8) (fun _ h => nomatch h)
  simp only [List.length_nil, Nat.zero_add] at hact_len
  have hw12s_0m := sumShiftedVec8V_eq w12_0m w12_0m_v outerCnt W12_MAX w12_0m_v_eq w12_0m_v_bound (by omega)
  have hw12s_1m := sumShiftedVec8V_eq w12_1m w12_1m_v outerCnt W12_MAX w12_1m_v_eq w12_1m_v_bound (by omega)
  have hw12s_2m := sumShiftedVec8V_eq w12_2m w12_2m_v outerCnt W12_MAX w12_2m_v_eq w12_2m_v_bound (by omega)
  have hw12s_0p := sumShiftedVec8V_eq w12_0p w12_0p_v outerCnt W12_MAX w12_0p_v_eq w12_0p_v_bound (by omega)
  have hw12s_1p := sumShiftedVec8V_eq w12_1p w12_1p_v outerCnt W12_MAX w12_1p_v_eq w12_1p_v_bound (by omega)
  have hw12s_2p := sumShiftedVec8V_eq w12_2p w12_2p_v outerCnt W12_MAX w12_2p_v_eq w12_2p_v_bound (by omega)
  have hw8_0m_p : packW8RevP2 w8_0m_v = w8_0mP := by rw [w8_0m_v_eq, packW8RevP2_vec8IntSplit]; rfl
  have hw8_1m_p : packW8RevP2 w8_1m_v = w8_1mP := by rw [w8_1m_v_eq, packW8RevP2_vec8IntSplit]; rfl
  have hw8_2m_p : packW8RevP2 w8_2m_v = w8_2mP := by rw [w8_2m_v_eq, packW8RevP2_vec8IntSplit]; rfl
  have hw8_0p_p : packW8RevP2 w8_0p_v = w8_0pP := by rw [w8_0p_v_eq, packW8RevP2_vec8IntSplit]; rfl
  have hw8_1p_p : packW8RevP2 w8_1p_v = w8_1pP := by rw [w8_1p_v_eq, packW8RevP2_vec8IntSplit]; rfl
  have hw8_2p_p : packW8RevP2 w8_2p_v = w8_2pP := by rw [w8_2p_v_eq, packW8RevP2_vec8IntSplit]; rfl
  have hw12d_1m_p : ∀ d < 8, packW8RevP2 (w12d_1m_v.get d) = w12d_1mP.get d := fun d hd => by
    have h := w12d_1m_v_eq ⟨d, hd⟩; dsimp only at h; rw [h, packW8RevP2_vec8IntSplit]
    match d with | 0|1|2|3|4|5|6|7 => rfl | _+8 => omega
  have hw12d_2m_p : ∀ d < 8, packW8RevP2 (w12d_2m_v.get d) = w12d_2mP.get d := fun d hd => by
    have h := w12d_2m_v_eq ⟨d, hd⟩; dsimp only at h; rw [h, packW8RevP2_vec8IntSplit]
    match d with | 0|1|2|3|4|5|6|7 => rfl | _+8 => omega
  have hw12d_1p_p : ∀ d < 8, packW8RevP2 (w12d_1p_v.get d) = w12d_1pP.get d := fun d hd => by
    have h := w12d_1p_v_eq ⟨d, hd⟩; dsimp only at h; rw [h, packW8RevP2_vec8IntSplit]
    match d with | 0|1|2|3|4|5|6|7 => rfl | _+8 => omega
  have hBW8 : 64 * W8_MAX < sh56_1 := by decide
  have hBW12s : 128 * (8 * W12_MAX) < sh56_1 := by decide
  have hBW12 : 128 * W12_MAX < sh56_1 := by decide
  have hh8_1m := map64Dot8_eq w8_1m_v hf8_rel (by omega) w8_1m_v_bound hBW8
  have hh8_2m := map64Dot8_eq w8_2m_v hf8_rel (by omega) w8_2m_v_bound hBW8
  have hh12_1mL := map64Dot8_eq (sumShiftedVec8V w12_1m_v outerCnt) hf12Lo_rel (by omega) hw12s_1m.2 hBW12s
  have hh12_1mH := map64Dot8_eq (sumShiftedVec8V w12_1m_v outerCnt) hf12Hi_rel (by omega) hw12s_1m.2 hBW12s
  have hh12_2mL := map64Dot8_eq (sumShiftedVec8V w12_2m_v outerCnt) hf12Lo_rel (by omega) hw12s_2m.2 hBW12s
  have hh12_2mH := map64Dot8_eq (sumShiftedVec8V w12_2m_v outerCnt) hf12Hi_rel (by omega) hw12s_2m.2 hBW12s
  rw [hw8_1m_p] at hh8_1m; rw [hw8_2m_p] at hh8_2m
  rw [hw12s_1m.1] at hh12_1mL hh12_1mH; rw [hw12s_2m.1] at hh12_2mL hh12_2mH
  have hd0_8 : P2Rel 64 f8.e0.e0 f8_r.e0.e0 := hf8_rel.1.1
  have hd0_12 : P2Rel 128 f12Lo.e0.e0 f12Lo_r.e0.e0 := hf12Lo_rel.1.1
  have hm0p8 := dot8Scalar_eq_dotKronCancel w8_0p_v hd0_8 (by omega) w8_0p_v_bound hBW8
  have hm0p12 := dot8Scalar_eq_dotKronCancel (sumShiftedVec8V w12_0p_v outerCnt) hd0_12 (by omega) hw12s_0p.2 hBW12s
  rw [hw8_0p_p] at hm0p8; rw [hw12s_0p.1] at hm0p12
  have hgSh0 := addActiveDlts8PN_sound 2 1 w12d_1p_v w12d_1pP hd0_12 (by omega) hw12d_1p_p (fun d hd => w12d_1p_v_bound ⟨d, hd⟩) hBW12
    activeDlts 0 0 st.gSh.1 st.gSh.2 B hact_mem (by simp only [Nat.zero_add, Nat.one_mul]; exact hb.gSh)
  have hg3O3_0 := addActiveDlts8PN_sound 2 4 w12d_1m_v w12d_1mP hd0_12 (by omega) hw12d_1m_p (fun d hd => w12d_1m_v_bound ⟨d, hd⟩) hBW12
    activeDlts st.g3Out3.1 st.g3Out3.2 0 0 B hact_mem (by simp only [Nat.mul_zero, Nat.add_zero]; exact hb.g3Out3)
  have hs4O4_0 := addActiveDlts8PN_sound 4 4 w12d_2m_v w12d_2mP hd0_12 (by omega) hw12d_2m_p (fun d hd => w12d_2m_v_bound ⟨d, hd⟩) hBW12
    activeDlts st.s4Out4.1 st.s4Out4.2 0 0 B hact_mem (by simp only [Nat.mul_zero, Nat.add_zero]; exact hb.s4Out4)
  have hdiagM0Q := addOutersDiagM0QabFast_sound hd0_12 outerDlts B st.m0 st.qab hods_mem hb.m0 hb.qab
  have hmv0_8 := dot8Scalar_eq_dotKronCancel w8_0m_v hd0_8 (by omega) w8_0m_v_bound hBW8
  have hmv0_12 := dot8Scalar_eq_dotKronCancel (sumShiftedVec8V w12_0m_v outerCnt) hd0_12 (by omega) hw12s_0m.2 hBW12s
  have hqv0_8 := dot8Scalar_eq_dotKronCancel w8_2p_v hd0_8 (by omega) w8_2p_v_bound hBW8
  have hqv0_12 := dot8Scalar_eq_dotKronCancel (sumShiftedVec8V w12_2p_v outerCnt) hd0_12 (by omega) hw12s_2p.2 hBW12s
  rw [hw8_0m_p] at hmv0_8; rw [hw12s_0m.1] at hmv0_12
  rw [hw8_2p_p] at hqv0_8; rw [hw12s_2p.1] at hqv0_12
  let w12s_0m := sumShiftedVec8V w12_0m_v outerCnt
  let w12s_1m := sumShiftedVec8V w12_1m_v outerCnt
  let w12s_2m := sumShiftedVec8V w12_2m_v outerCnt
  let w12s_0p := sumShiftedVec8V w12_0p_v outerCnt
  let w12s_1p := sumShiftedVec8V w12_1p_v outerCnt
  let w12s_2p := sumShiftedVec8V w12_2p_v outerCnt
  let h8_1m := map64Dot8 w8_1m_v f8
  let h8_2m := map64Dot8 w8_2m_v f8
  let h12s_1mLo := map64Dot8 w12s_1m f12Lo
  let h12s_1mHi := map64Dot8 w12s_1m f12Hi
  let h12s_2mLo := map64Dot8 w12s_2m f12Lo
  let h12s_2mHi := map64Dot8 w12s_2m f12Hi
  let c1Pos := comb64With128 addP2 h8_1m h12s_1mLo h12s_1mHi
  let c1Neg := comb64With128 subP2 h8_1m h12s_1mLo h12s_1mHi
  let c2Pos := comb64With128 addP2 h8_2m h12s_2mLo h12s_2mHi
  let c2Neg := comb64With128 subP2 h8_2m h12s_2mLo h12s_2mHi
  let d12aVec : Vec8 P2 :=
    ⟨evalMat128B f12Lo f12Hi 1,  evalMat128B f12Lo f12Hi 2,
     evalMat128B f12Lo f12Hi 4,  evalMat128B f12Lo f12Hi 8,
     evalMat128B f12Lo f12Hi 16, evalMat128B f12Lo f12Hi 32,
     evalMat128B f12Lo f12Hi 64, evalMat128B f12Lo f12Hi 128⟩
  let act12a_2m : Vec8 SWAR16 :=
    ⟨addActiveDlts8PN d12aVec.e0 2 w12d_2m_v activeDlts 0 0,
     addActiveDlts8PN d12aVec.e1 2 w12d_2m_v activeDlts 0 0,
     addActiveDlts8PN d12aVec.e2 2 w12d_2m_v activeDlts 0 0,
     addActiveDlts8PN d12aVec.e3 2 w12d_2m_v activeDlts 0 0,
     addActiveDlts8PN d12aVec.e4 2 w12d_2m_v activeDlts 0 0,
     addActiveDlts8PN d12aVec.e5 2 w12d_2m_v activeDlts 0 0,
     addActiveDlts8PN d12aVec.e6 2 w12d_2m_v activeDlts 0 0,
     addActiveDlts8PN d12aVec.e7 2 w12d_2m_v activeDlts 0 0⟩
  let supSh : Vec8 Nat :=
    ⟨sh56 supV.e0, sh56 supV.e1, sh56 supV.e2, sh56 supV.e3,
     sh56 supV.e4, sh56 supV.e5, sh56 supV.e6, sh56 supV.e7⟩
  have hsupSh_get : ∀ k < 8, supSh.get k = sh56 (supV.get k) := fun k hk => by
    match k with | 0|1|2|3|4|5|6|7 => rfl | _+8 => omega
  have hd12a_get : ∀ k < 8, d12aVec.get k = evalMat128B f12Lo f12Hi (bit8 k) := fun k hk => by
    match k with | 0|1|2|3|4|5|6|7 => rfl | _+8 => omega
  have hact12a_get : ∀ k < 8, act12a_2m.get k = addActiveDlts8PN (evalMat128B f12Lo f12Hi (bit8 k)) 2 w12d_2m_v activeDlts 0 0 := fun k hk => by
    match k with | 0|1|2|3|4|5|6|7 => rfl | _+8 => omega
  have hset_mod : ∀ {α : Type} (v : Vec16 α) (idx : Nat) (f : α → α), idx < 16 →
      v.set idx (f (v.get idx)) = v.modify idx f := fun v idx f hidx => by
    apply vec16_ext; intro k hk
    rw [vec16_get_set _ idx k _ hidx hk, vec16_get_modify _ idx k _ hidx hk]
    cases he : (idx == k) with
    | true => simp only [he, ↓reduceIte]; rw [beq_iff_eq.mp he]
    | false => simp only [he, Bool.false_eq_true, ↓reduceIte]
  let D_ACT2 : Nat := 8 * (2 * (128 * W12_MAX) * 8)
  let D_ACT4 : Nat := 8 * (4 * (128 * W12_MAX) * 8)
  let D_ACT8 : Nat := 8 * (8 * (128 * W12_MAX) * 8)
  let D_PAIR : Nat := 8 * (2 * (128 * W12_MAX))
  let D_DIAG : Nat := 8 * (4 * (128 * W12_MAX))
  let D_CELL : Nat := 8 * M_COMB + D_ACT2
  -- Helper 1: `buildSupLoopCNat` = `buildSupLoopC` + exact disjoint-index bound.
  have hLoopC : ∀ a b, a ≤ b → b < 8 →
      let ba := bit8 a
      let bab := match Nat.beq b a with | true => 0 | false => ba + bit8 b
      ∀ rem c gp gn s4Row Bg B0, b ≤ c → rem + c = 8 →
        Swar16Bound Bg (gp, gn) →
        (∀ k < 16, Swar16Bound (if c < 8 ∧ supV.get c ≤ k then B0 else B0 + D_CELL) (s4Row.get k)) →
        buildSupLoopCNat supV supSh c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
          f12Lo f12Hi act12a_2m activeDlts a b ba bab rem c gp gn s4Row =
        buildSupLoopC supV (map64Dot w8_1mP f8_r) (map64Dot w8_2mP f8_r)
          (map64Dot (sumShiftedVec8P2 w12_1m outerCnt) f12Lo_r) (map64Dot (sumShiftedVec8P2 w12_1m outerCnt) f12Hi_r)
          (map64Dot (sumShiftedVec8P2 w12_2m outerCnt) f12Lo_r) (map64Dot (sumShiftedVec8P2 w12_2m outerCnt) f12Hi_r)
          f12Lo_r f12Hi_r activeDlts bab rem c gp gn s4Row ∧
        Swar16Bound (Bg + rem * M_COMB)
          (buildSupLoopCNat supV supSh c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
            f12Lo f12Hi act12a_2m activeDlts a b ba bab rem c gp gn s4Row).1 ∧
        Vec16SwarBound (B0 + D_CELL)
          (buildSupLoopCNat supV supSh c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
            f12Lo f12Hi act12a_2m activeDlts a b ba bab rem c gp gn s4Row).2 := by
    intro a b hab hb8 ba bab rem
    induction rem with
    | zero =>
      intro c gp gn s4Row Bg B0 _ hrc hBg hs4
      unfold buildSupLoopCNat buildSupLoopC
      refine ⟨rfl, by simpa using hBg, fun k hk => ?_⟩
      have h := hs4 k hk
      have hnot : ¬ (c < 8 ∧ supV.get c ≤ k) := by omega
      simpa [hnot] using h
    | succ r ih =>
      intro c gp gn s4Row Bg B0 hbc hrc hBg hs4
      have hc8 : c < 8 := by omega
      have hsc_lt : supV.get c < 16 := hsup_lt c hc8
      have hf := flipBit_fin8 ⟨a, by omega⟩ ⟨b, hb8⟩ ⟨c, hc8⟩ ⟨c, hc8⟩ hab hbc (Nat.le_refl c)
      have hbabc_eq : (match Nat.beq c b with | true => ba | false => bab + bit8 c) = flipBit bab (bit8 c) := by
        simpa [ba, bab] using hf.2.1
      let babc := match Nat.beq c b with | true => ba | false => bab + bit8 c
      have hgv_eq : evalComb128 c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 babc =
          addP2 (evalMat64R8 (map64Dot w8_1mP f8_r) (flipBit bab (bit8 c)))
                (evalMat128R12 (map64Dot (sumShiftedVec8P2 w12_1m outerCnt) f12Lo_r)
                               (map64Dot (sumShiftedVec8P2 w12_1m outerCnt) f12Hi_r) (flipBit bab (bit8 c))) := by
        rw [evalComb128_eq]
        dsimp only [h8_1m, h12s_1mLo, h12s_1mHi, w12s_1m, babc]
        rw [hh8_1m.1, hh12_1mL.1, hh12_1mH.1, hbabc_eq]
      have hgv_b : (evalComb128 c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 babc).p ≤ M_COMB ∧
                   (evalComb128 c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 babc).n ≤ M_COMB := by
        rw [evalComb128_eq]; unfold addP2 M_COMB
        have b1 := evalMat64R8_bound h8_1m (fun i j => ⟨hh8_1m.2.1 i j, hh8_1m.2.2 i j⟩) babc
        have b2 := evalMat128R12_bound h12s_1mLo h12s_1mHi
          (fun i j => ⟨by have h := hh12_1mL.2.1 i j; rw [← Nat.mul_assoc] at h; exact h,
                       by have h := hh12_1mL.2.2 i j; rw [← Nat.mul_assoc] at h; exact h⟩)
          (fun i j => ⟨by have h := hh12_1mH.2.1 i j; rw [← Nat.mul_assoc] at h; exact h,
                       by have h := hh12_1mH.2.2 i j; rw [← Nat.mul_assoc] at h; exact h⟩) babc
        exact ⟨Nat.add_le_add b1.1 b2.1, Nat.add_le_add b1.2 b2.2⟩
      have hstepC :
          buildSupLoopCNat supV supSh c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
            f12Lo f12Hi act12a_2m activeDlts a b ba bab (r + 1) c gp gn s4Row =
          let sc := supV.get c
          let s := supSh.get c
          let gv := evalComb128 c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 babc
          let act := addActiveDlts8PN (evalMat128B f12Lo f12Hi babc) 2 w12d_2m_v activeDlts 0 0
          let cell := s4Row.get sc
          let cell' := buildSupLoopDUnrolled supSh c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2 bab babc c (cell.1 + act.1) (cell.2 + act.2)
          buildSupLoopCNat supV supSh c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
            f12Lo f12Hi act12a_2m activeDlts a b ba bab r (c + 1) (gp + gv.p * s) (gn + gv.n * s) (s4Row.set sc cell') := by
        conv => lhs; unfold buildSupLoopCNat
        by_cases h1 : a = b
        · have hb1 : Nat.beq a b = true := (nat_beq_iff _ _).mpr h1
          have hba1 : Nat.beq b a = true := (nat_beq_iff _ _).mpr h1.symm
          cases hcb : Nat.beq c b with
          | true =>
            have hc_eq : c = a := ((nat_beq_iff _ _).mp hcb).trans h1.symm
            simp only [hb1, babc, ba, hc_eq, hact12a_get a (by omega)]
          | false =>
            simp only [hb1, hcb, hact12a_get c hc8, babc, bab, hba1, Nat.zero_add]
        · have hb1 : Nat.beq a b = false := by
            cases hx : Nat.beq a b with | false => rfl | true => exact absurd ((nat_beq_iff _ _).mp hx) h1
          by_cases h2 : b = c
          · have hb2 : Nat.beq b c = true := (nat_beq_iff _ _).mpr h2
            have hcb : Nat.beq c b = true := (nat_beq_iff _ _).mpr h2.symm
            simp only [hb1, hb2, hcb, hact12a_get a (by omega), babc, ba]
          · have hb2 : Nat.beq b c = false := by
              cases hx : Nat.beq b c with | false => rfl | true => exact absurd ((nat_beq_iff _ _).mp hx) h2
            simp only [hb1, hb2, babc]; rfl
      have hdabc_rel : P2Rel 128 (evalMat128B f12Lo f12Hi babc) (evalMat128R12 f12Lo_r f12Hi_r babc) :=
        mat64Rel_eval128B hf12Lo_rel hf12Hi_rel babc
      have hs4_c_b : Swar16Bound B0 (s4Row.get (supV.get c)) := by
        have h := hs4 (supV.get c) hsc_lt
        have hcnd : c < 8 ∧ supV.get c ≤ supV.get c := ⟨hc8, Nat.le_refl _⟩
        simpa [hcnd] using h
      have hact_c := addActiveDlts8PN_sound 2 1 w12d_2m_v w12d_2mP hdabc_rel (by omega)
        hw12d_2m_p (fun d hd => w12d_2m_v_bound ⟨d, hd⟩) hBW12 activeDlts
        (s4Row.get (supV.get c)).1 (s4Row.get (supV.get c)).2 0 0 B0 hact_mem (by simpa using hs4_c_b)
      simp only [Nat.one_mul, Nat.add_zero] at hact_c
      have hloopD := buildSupLoopDUnrolled_sound supV hsup_lt h8_2m h12s_2mLo h12s_2mHi
        (fun i j => ⟨hh8_2m.2.1 i j, hh8_2m.2.2 i j⟩)
        (fun i j => ⟨by have h := hh12_2mL.2.1 i j; rw [← Nat.mul_assoc] at h; exact h,
                     by have h := hh12_2mL.2.2 i j; rw [← Nat.mul_assoc] at h; exact h⟩)
        (fun i j => ⟨by have h := hh12_2mH.2.1 i j; rw [← Nat.mul_assoc] at h; exact h,
                     by have h := hh12_2mH.2.2 i j; rw [← Nat.mul_assoc] at h; exact h⟩)
        a b c hab hbc hc8 _ _ _ hact_c.2
      have hcell_eq :
          buildSupLoopDUnrolled supSh c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2 bab babc c
            ((s4Row.get (supV.get c)).1 + (addActiveDlts8PN (evalMat128B f12Lo f12Hi babc) 2 w12d_2m_v activeDlts 0 0).1)
            ((s4Row.get (supV.get c)).2 + (addActiveDlts8PN (evalMat128B f12Lo f12Hi babc) 2 w12d_2m_v activeDlts 0 0).2) =
          (let (cp1, cn1) := addActiveDltsP2 (evalMat128R12 f12Lo_r f12Hi_r (flipBit bab (bit8 c))) 2 w12d_2mP activeDlts (s4Row.get (supV.get c))
           buildSupLoopDPN supV (map64Dot w8_2mP f8_r)
             (map64Dot (sumShiftedVec8P2 w12_2m outerCnt) f12Lo_r) (map64Dot (sumShiftedVec8P2 w12_2m outerCnt) f12Hi_r)
             (flipBit bab (bit8 c)) (8 - c) c cp1 cn1) := by
        dsimp only [supSh, c2Pos, c2Neg, bab, babc]
        dsimp only [ba, bab, babc] at hloopD hbabc_eq hact_c
        rw [hloopD.1]
        dsimp only [h8_2m, h12s_2mLo, h12s_2mHi, w12s_2m]
        rw [hh8_2m.1, hh12_2mL.1, hh12_2mH.1, ← hbabc_eq]
        unfold addActiveDltsP2
        have hp_eq := congrArg Prod.fst hact_c.1
        have hn_eq := congrArg Prod.snd hact_c.1
        dsimp only at hp_eq hn_eq
        rw [hp_eq, hn_eq]
      have hcell_b : Swar16Bound (B0 + D_CELL)
          (buildSupLoopDUnrolled supSh c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2 bab babc c
            ((s4Row.get (supV.get c)).1 + (addActiveDlts8PN (evalMat128B f12Lo f12Hi babc) 2 w12d_2m_v activeDlts 0 0).1)
            ((s4Row.get (supV.get c)).2 + (addActiveDlts8PN (evalMat128B f12Lo f12Hi babc) 2 w12d_2m_v activeDlts 0 0).2)) := by
        have hle1 : activeDlts.length * (2 * (128 * W12_MAX) * 8) ≤ D_ACT2 := Nat.mul_le_mul_right _ hact_len
        have hle2 : (8 - c) * M_COMB ≤ 8 * M_COMB := Nat.mul_le_mul_right _ (by omega)
        exact swar16Bound_mono (by unfold D_CELL; omega) hloopD.2
      have hBg1 : Swar16Bound (Bg + M_COMB)
          (gp + (evalComb128 c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 babc).p * supSh.get c,
           gn + (evalComb128 c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 babc).n * supSh.get c) := by
        rw [hsupSh_get c hc8]
        exact swar16Bound_add_single (supV.get c) _ _ hsc_lt hgv_b.1 hgv_b.2 hBg
      have hs4_next : ∀ k < 16,
          Swar16Bound (if c + 1 < 8 ∧ supV.get (c + 1) ≤ k then B0 else B0 + D_CELL)
            ((s4Row.set (supV.get c)
              (buildSupLoopDUnrolled supSh c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2 bab babc c
                ((s4Row.get (supV.get c)).1 + (addActiveDlts8PN (evalMat128B f12Lo f12Hi babc) 2 w12d_2m_v activeDlts 0 0).1)
                ((s4Row.get (supV.get c)).2 + (addActiveDlts8PN (evalMat128B f12Lo f12Hi babc) 2 w12d_2m_v activeDlts 0 0).2))).get k) := by
        intro k hk
        rw [vec16_get_set _ (supV.get c) k _ hsc_lt hk]
        by_cases hc1 : c + 1 < 8 ∧ supV.get (c + 1) ≤ k
        · have hlt_sc : supV.get c < supV.get (c + 1) := hsup_strict c (c + 1) (by omega) hc1.1
          have hne : (supV.get c == k) = false := by
            cases hx : (supV.get c == k) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
          simp only [hc1, hne, Bool.false_eq_true, ↓reduceIte]
          have hprev := hs4 k hk
          have hc0 : c < 8 ∧ supV.get c ≤ k := ⟨hc8, by omega⟩
          simpa [hc0] using hprev
        · simp only [hc1, ↓reduceIte]
          by_cases heq : (supV.get c == k) = true
          · simp only [heq, ↓reduceIte]; exact hcell_b
          · simp only [heq, Bool.false_eq_true, ↓reduceIte]
            have hprev := hs4 k hk
            split at hprev
            · exact swar16Bound_mono (by omega) hprev
            · exact hprev
      have hrec := ih (c + 1) _ _ _ (Bg + M_COMB) B0 (by omega) (by omega) hBg1 hs4_next
      refine ⟨?_, ?_, ?_⟩
      · rw [hstepC]
        dsimp only
        rw [hrec.1]
        conv => rhs; unfold buildSupLoopC
        dsimp only
        rw [hsupSh_get c hc8, hgv_eq]
        dsimp only [addP2]
        rw [hcell_eq]
        have hmodS4 :
            s4Row.set (supV.get c)
              (let (cp1, cn1) := addActiveDltsP2 (evalMat128R12 f12Lo_r f12Hi_r (flipBit bab (bit8 c))) 2 w12d_2mP activeDlts (s4Row.get (supV.get c))
               buildSupLoopDPN supV (map64Dot w8_2mP f8_r)
                 (map64Dot (sumShiftedVec8P2 w12_2m outerCnt) f12Lo_r) (map64Dot (sumShiftedVec8P2 w12_2m outerCnt) f12Hi_r)
                 (flipBit bab (bit8 c)) (8 - c) c cp1 cn1) =
            s4Row.modify (supV.get c) (fun cell =>
              let (cp1, cn1) := addActiveDltsP2 (evalMat128R12 f12Lo_r f12Hi_r (flipBit bab (bit8 c))) 2 w12d_2mP activeDlts cell
              buildSupLoopDPN supV (map64Dot w8_2mP f8_r)
                (map64Dot (sumShiftedVec8P2 w12_2m outerCnt) f12Lo_r) (map64Dot (sumShiftedVec8P2 w12_2m outerCnt) f12Hi_r)
                (flipBit bab (bit8 c)) (8 - c) c cp1 cn1) := by
          apply vec16_ext; intro k hk
          rw [vec16_get_set _ (supV.get c) k _ hsc_lt hk, vec16_get_modify _ (supV.get c) k _ hsc_lt hk]
          cases he : (supV.get c == k) with
          | true => simp only [↓reduceIte]; rw [beq_iff_eq.mp he]
          | false => simp only [Bool.false_eq_true, ↓reduceIte]
        rw [hmodS4]
      · rw [hstepC]; dsimp only
        have hlen : Bg + M_COMB + r * M_COMB = Bg + (r + 1) * M_COMB := by rw [Nat.add_mul, Nat.one_mul]; omega
        simpa only [hlen] using hrec.2.1
      · rw [hstepC]; dsimp only; exact hrec.2.2
  -- Helper 2: `buildSupLoopBNat` = `buildSupLoopB` + exact disjoint-index bound.
  have hLoopB : ∀ a, a < 8 →
      let ba := bit8 a
      ∀ rem b m0p m0n qp qn g3Pl s4O2Pl s4Pl Bm0 Bq B0, a ≤ b → rem + b = 8 →
        Swar16Bound Bm0 (m0p, m0n) → Swar16Bound Bq (qp, qn) →
        (∀ k < 16, Swar16Bound (if b < 8 ∧ supV.get b ≤ k then B0 else B0 + D_CELL) (g3Pl.get k)) →
        (∀ k < 16, Swar16Bound (if b < 8 ∧ supV.get b ≤ k then B0 else B0 + D_ACT4) (s4O2Pl.get k)) →
        (∀ k < 16, Vec16SwarBound (if b < 8 ∧ supV.get b ≤ k then B0 else B0 + D_CELL) (s4Pl.get k)) →
        buildSupLoopBNat supV supSh f8 f12Lo f12Hi w12s_0m w12s_2p
          c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
          act12a_2m (addP2 (dot8Scalar f8.e0.e0 w8_0m_v) (dot8Scalar f12Lo.e0.e0 w12s_0m))
          (addP2 (dot8Scalar f8.e0.e0 w8_2p_v) (dot8Scalar f12Lo.e0.e0 w12s_2p))
          (addActiveDlts8PN f12Lo.e0.e0 2 w12d_1m_v activeDlts 0 0)
          (addActiveDlts8PN f12Lo.e0.e0 4 w12d_2m_v activeDlts 0 0)
          activeDlts a ba rem b m0p m0n qp qn g3Pl s4O2Pl s4Pl =
        buildSupLoopB supV f8_r f12Lo_r f12Hi_r (sumShiftedVec8P2 w12_0m outerCnt) (sumShiftedVec8P2 w12_2p outerCnt)
          (map64Dot w8_1mP f8_r) (map64Dot w8_2mP f8_r)
          (map64Dot (sumShiftedVec8P2 w12_1m outerCnt) f12Lo_r) (map64Dot (sumShiftedVec8P2 w12_1m outerCnt) f12Hi_r)
          (map64Dot (sumShiftedVec8P2 w12_2m outerCnt) f12Lo_r) (map64Dot (sumShiftedVec8P2 w12_2m outerCnt) f12Hi_r)
          activeDlts ba rem b m0p m0n qp qn g3Pl s4O2Pl s4Pl ∧
        (let res := buildSupLoopBNat supV supSh f8 f12Lo f12Hi w12s_0m w12s_2p
           c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
           act12a_2m (addP2 (dot8Scalar f8.e0.e0 w8_0m_v) (dot8Scalar f12Lo.e0.e0 w12s_0m))
           (addP2 (dot8Scalar f8.e0.e0 w8_2p_v) (dot8Scalar f12Lo.e0.e0 w12s_2p))
           (addActiveDlts8PN f12Lo.e0.e0 2 w12d_1m_v activeDlts 0 0)
           (addActiveDlts8PN f12Lo.e0.e0 4 w12d_2m_v activeDlts 0 0)
           activeDlts a ba rem b m0p m0n qp qn g3Pl s4O2Pl s4Pl
         Swar16Bound (Bm0 + rem * M_COMB) res.1 ∧
         Swar16Bound (Bq + rem * M_COMB) res.2.1 ∧
         Vec16SwarBound (B0 + D_CELL) res.2.2.1 ∧
         Vec16SwarBound (B0 + D_ACT4) res.2.2.2.1 ∧
         Mat16SwarBound (B0 + D_CELL) res.2.2.2.2) := by
    intro a ha8 ba rem
    induction rem with
    | zero =>
      intro b m0p m0n qp qn g3Pl s4O2Pl s4Pl Bm0 Bq B0 _ hrb hBm0 hBq hg3 ho2 hs4
      unfold buildSupLoopBNat buildSupLoopB
      have hnot : ∀ k, ¬ (b < 8 ∧ supV.get b ≤ k) := fun _ => by omega
      refine ⟨rfl, by simpa using hBm0, by simpa using hBq,
              fun k hk => by simpa [hnot k] using hg3 k hk,
              fun k hk => by simpa [hnot k] using ho2 k hk,
              fun k hk => by simpa [hnot k] using hs4 k hk⟩
    | succ r ih =>
      intro b m0p m0n qp qn g3Pl s4O2Pl s4Pl Bm0 Bq B0 hab hrb hBm0 hBq hg3 ho2 hs4
      have hb8 : b < 8 := by omega
      have hsb_lt : supV.get b < 16 := hsup_lt b hb8
      have hf := flipBit_fin8 ⟨a, ha8⟩ ⟨b, hb8⟩ ⟨b, hb8⟩ ⟨b, hb8⟩ hab (Nat.le_refl b) (Nat.le_refl b)
      let bab := match Nat.beq b a with | true => 0 | false => ba + bit8 b
      have hbab_eq : bab = flipBit ba (bit8 b) := by simpa [ba] using hf.1
      have hd8ab_rel : P2Rel 64 (evalMat64B f8 bab) (evalMat64R8 f8_r bab) := mat64Rel_eval64B hf8_rel bab
      have hd12ab_rel : P2Rel 128 (evalMat128B f12Lo f12Hi bab) (evalMat128R12 f12Lo_r f12Hi_r bab) :=
        mat64Rel_eval128B hf12Lo_rel hf12Hi_rel bab
      have hmv_8 := dot8Scalar_eq_dotKronCancel w8_0m_v hd8ab_rel (by omega) w8_0m_v_bound hBW8
      have hmv_12 := dot8Scalar_eq_dotKronCancel w12s_0m hd12ab_rel (by omega) hw12s_0m.2 hBW12s
      have hqv_8 := dot8Scalar_eq_dotKronCancel w8_2p_v hd8ab_rel (by omega) w8_2p_v_bound hBW8
      have hqv_12 := dot8Scalar_eq_dotKronCancel w12s_2p hd12ab_rel (by omega) hw12s_2p.2 hBW12s
      rw [hw8_0m_p] at hmv_8; rw [hw12s_0m.1] at hmv_12
      rw [hw8_2p_p] at hqv_8; rw [hw12s_2p.1] at hqv_12
      have hstepB :
          buildSupLoopBNat supV supSh f8 f12Lo f12Hi w12s_0m w12s_2p
            c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
            act12a_2m (addP2 (dot8Scalar f8.e0.e0 w8_0m_v) (dot8Scalar f12Lo.e0.e0 w12s_0m))
            (addP2 (dot8Scalar f8.e0.e0 w8_2p_v) (dot8Scalar f12Lo.e0.e0 w12s_2p))
            (addActiveDlts8PN f12Lo.e0.e0 2 w12d_1m_v activeDlts 0 0)
            (addActiveDlts8PN f12Lo.e0.e0 4 w12d_2m_v activeDlts 0 0)
            activeDlts a ba (r + 1) b m0p m0n qp qn g3Pl s4O2Pl s4Pl =
          let sb := supV.get b
          let s := supSh.get b
          let mv := addP2 (dot8Scalar (evalMat64B f8 bab) w8_0m_v) (dot8Scalar (evalMat128B f12Lo f12Hi bab) w12s_0m)
          let qv := addP2 (dot8Scalar (evalMat64B f8 bab) w8_2p_v) (dot8Scalar (evalMat128B f12Lo f12Hi bab) w12s_2p)
          let act1 := addActiveDlts8PN (evalMat128B f12Lo f12Hi bab) 2 w12d_1m_v activeDlts 0 0
          let act2 := addActiveDlts8PN (evalMat128B f12Lo f12Hi bab) 4 w12d_2m_v activeDlts 0 0
          let g3c := g3Pl.get sb
          let o2c := s4O2Pl.get sb
          let cRes := buildSupLoopCNat supV supSh c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
            f12Lo f12Hi act12a_2m activeDlts a b ba bab (8 - b) b (g3c.1 + act1.1) (g3c.2 + act1.2) (s4Pl.get sb)
          buildSupLoopBNat supV supSh f8 f12Lo f12Hi w12s_0m w12s_2p
            c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
            act12a_2m (addP2 (dot8Scalar f8.e0.e0 w8_0m_v) (dot8Scalar f12Lo.e0.e0 w12s_0m))
            (addP2 (dot8Scalar f8.e0.e0 w8_2p_v) (dot8Scalar f12Lo.e0.e0 w12s_2p))
            (addActiveDlts8PN f12Lo.e0.e0 2 w12d_1m_v activeDlts 0 0)
            (addActiveDlts8PN f12Lo.e0.e0 4 w12d_2m_v activeDlts 0 0)
            activeDlts a ba r (b + 1)
            (m0p + mv.p * s) (m0n + mv.n * s) (qp + qv.p * s) (qn + qv.n * s)
            (g3Pl.set sb cRes.1) (s4O2Pl.set sb (o2c.1 + act2.1, o2c.2 + act2.2)) (s4Pl.set sb cRes.2) := by
        conv => lhs; unfold buildSupLoopBNat
        cases hba : Nat.beq b a with
        | true => simp only [bab, hba]; rfl
        | false => simp only [bab, hba]; rfl
      rw [hstepB]
      dsimp only
      have hg3_b : Swar16Bound B0 (g3Pl.get (supV.get b)) := by
        have h := hg3 (supV.get b) hsb_lt
        have hcnd : b < 8 ∧ supV.get b ≤ supV.get b := ⟨hb8, Nat.le_refl _⟩
        simpa [hcnd] using h
      have ho2_b : Swar16Bound B0 (s4O2Pl.get (supV.get b)) := by
        have h := ho2 (supV.get b) hsb_lt
        have hcnd : b < 8 ∧ supV.get b ≤ supV.get b := ⟨hb8, Nat.le_refl _⟩
        simpa [hcnd] using h
      have hs4_b : Vec16SwarBound B0 (s4Pl.get (supV.get b)) := by
        have h := hs4 (supV.get b) hsb_lt
        have hcnd : b < 8 ∧ supV.get b ≤ supV.get b := ⟨hb8, Nat.le_refl _⟩
        simpa [hcnd] using h
      have hact1 := addActiveDlts8PN_sound 2 1 w12d_1m_v w12d_1mP hd12ab_rel (by omega)
        hw12d_1m_p (fun d hd => w12d_1m_v_bound ⟨d, hd⟩) hBW12 activeDlts
        (g3Pl.get (supV.get b)).1 (g3Pl.get (supV.get b)).2 0 0 B0 hact_mem (by simpa using hg3_b)
      have hact2 := addActiveDlts8PN_sound 4 1 w12d_2m_v w12d_2mP hd12ab_rel (by omega)
        hw12d_2m_p (fun d hd => w12d_2m_v_bound ⟨d, hd⟩) hBW12 activeDlts
        (s4O2Pl.get (supV.get b)).1 (s4O2Pl.get (supV.get b)).2 0 0 B0 hact_mem (by simpa using ho2_b)
      simp only [Nat.one_mul, Nat.add_zero] at hact1 hact2
      have hC := hLoopC a b hab hb8 (8 - b) b _ _ (s4Pl.get (supV.get b))
        (B0 + activeDlts.length * (2 * (128 * W12_MAX) * 8)) B0 (Nat.le_refl b) (by omega)
        hact1.2 (fun k hk => by split <;> first | exact hs4_b k hk | exact swar16Bound_mono (by omega) (hs4_b k hk))
      have hm0_b : Swar16Bound (Bm0 + M_COMB)
          (m0p + (addP2 (dot8Scalar (evalMat64B f8 bab) w8_0m_v) (dot8Scalar (evalMat128B f12Lo f12Hi bab) w12s_0m)).p * supSh.get b,
           m0n + (addP2 (dot8Scalar (evalMat64B f8 bab) w8_0m_v) (dot8Scalar (evalMat128B f12Lo f12Hi bab) w12s_0m)).n * supSh.get b) := by
        rw [hsupSh_get b hb8]
        exact swar16Bound_add_single (supV.get b) _ _ hsb_lt
          (by dsimp only [addP2, M_COMB]; have h1 := hmv_8.2.1; have h2 := hmv_12.2.1; rw [← Nat.mul_assoc] at h2; omega)
          (by dsimp only [addP2, M_COMB]; have h1 := hmv_8.2.2; have h2 := hmv_12.2.2; rw [← Nat.mul_assoc] at h2; omega) hBm0
      have hq_b : Swar16Bound (Bq + M_COMB)
          (qp + (addP2 (dot8Scalar (evalMat64B f8 bab) w8_2p_v) (dot8Scalar (evalMat128B f12Lo f12Hi bab) w12s_2p)).p * supSh.get b,
           qn + (addP2 (dot8Scalar (evalMat64B f8 bab) w8_2p_v) (dot8Scalar (evalMat128B f12Lo f12Hi bab) w12s_2p)).n * supSh.get b) := by
        rw [hsupSh_get b hb8]
        exact swar16Bound_add_single (supV.get b) _ _ hsb_lt
          (by dsimp only [addP2, M_COMB]; have h1 := hqv_8.2.1; have h2 := hqv_12.2.1; rw [← Nat.mul_assoc] at h2; omega)
          (by dsimp only [addP2, M_COMB]; have h1 := hqv_8.2.2; have h2 := hqv_12.2.2; rw [← Nat.mul_assoc] at h2; omega) hBq
      let cRes := buildSupLoopCNat supV supSh c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
        f12Lo f12Hi act12a_2m activeDlts a b ba bab (8 - b) b
        ((g3Pl.get (supV.get b)).1 + (addActiveDlts8PN (evalMat128B f12Lo f12Hi bab) 2 w12d_1m_v activeDlts 0 0).1)
        ((g3Pl.get (supV.get b)).2 + (addActiveDlts8PN (evalMat128B f12Lo f12Hi bab) 2 w12d_1m_v activeDlts 0 0).2)
        (s4Pl.get (supV.get b))
      let o2Cell := ((s4O2Pl.get (supV.get b)).1 + (addActiveDlts8PN (evalMat128B f12Lo f12Hi bab) 4 w12d_2m_v activeDlts 0 0).1,
                     (s4O2Pl.get (supV.get b)).2 + (addActiveDlts8PN (evalMat128B f12Lo f12Hi bab) 4 w12d_2m_v activeDlts 0 0).2)
      have hg3_cell_b : Swar16Bound (B0 + D_CELL) cRes.1 := by
        have h1 : activeDlts.length * (2 * (128 * W12_MAX) * 8) ≤ D_ACT2 := Nat.mul_le_mul_right _ hact_len
        have h2 : (8 - b) * M_COMB ≤ 8 * M_COMB := Nat.mul_le_mul_right _ (by omega)
        exact swar16Bound_mono (by unfold D_CELL; omega) hC.2.1
      have ho2_cell_b : Swar16Bound (B0 + D_ACT4) o2Cell := by
        have h1 : activeDlts.length * (4 * (128 * W12_MAX) * 8) ≤ D_ACT4 := Nat.mul_le_mul_right _ hact_len
        exact swar16Bound_mono (by omega) hact2.2
      have hg3_next : ∀ k < 16, Swar16Bound (if b + 1 < 8 ∧ supV.get (b + 1) ≤ k then B0 else B0 + D_CELL)
          ((g3Pl.set (supV.get b) cRes.1).get k) := by
        intro k hk; rw [vec16_get_set _ (supV.get b) k _ hsb_lt hk]
        by_cases hb1 : b + 1 < 8 ∧ supV.get (b + 1) ≤ k
        · have hlt := hsup_strict b (b + 1) (by omega) hb1.1
          have hne : (supV.get b == k) = false := by
            cases hx : (supV.get b == k) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
          simp only [hb1, hne, Bool.false_eq_true, ↓reduceIte]
          have hprev := hg3 k hk; have hc0 : b < 8 ∧ supV.get b ≤ k := ⟨hb8, by omega⟩; simpa [hc0] using hprev
        · simp only [hb1, ↓reduceIte]
          by_cases he : (supV.get b == k) = true
          · simp only [he, ↓reduceIte]; exact hg3_cell_b
          · simp only [he, Bool.false_eq_true, ↓reduceIte]; have hprev := hg3 k hk; split at hprev <;> first | exact swar16Bound_mono (by omega) hprev | exact hprev
      have ho2_next : ∀ k < 16, Swar16Bound (if b + 1 < 8 ∧ supV.get (b + 1) ≤ k then B0 else B0 + D_ACT4)
          ((s4O2Pl.set (supV.get b) o2Cell).get k) := by
        intro k hk; rw [vec16_get_set _ (supV.get b) k _ hsb_lt hk]
        by_cases hb1 : b + 1 < 8 ∧ supV.get (b + 1) ≤ k
        · have hlt := hsup_strict b (b + 1) (by omega) hb1.1
          have hne : (supV.get b == k) = false := by
            cases hx : (supV.get b == k) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
          simp only [hb1, hne, Bool.false_eq_true, ↓reduceIte]
          have hprev := ho2 k hk; have hc0 : b < 8 ∧ supV.get b ≤ k := ⟨hb8, by omega⟩; simpa [hc0] using hprev
        · simp only [hb1, ↓reduceIte]
          by_cases he : (supV.get b == k) = true
          · simp only [he, ↓reduceIte]; exact ho2_cell_b
          · simp only [he, Bool.false_eq_true, ↓reduceIte]; have hprev := ho2 k hk; split at hprev <;> first | exact swar16Bound_mono (by omega) hprev | exact hprev
      have hs4_next : ∀ k < 16, Vec16SwarBound (if b + 1 < 8 ∧ supV.get (b + 1) ≤ k then B0 else B0 + D_CELL)
          ((s4Pl.set (supV.get b) cRes.2).get k) := by
        intro k hk; rw [vec16_get_set _ (supV.get b) k _ hsb_lt hk]
        by_cases hb1 : b + 1 < 8 ∧ supV.get (b + 1) ≤ k
        · have hlt := hsup_strict b (b + 1) (by omega) hb1.1
          have hne : (supV.get b == k) = false := by
            cases hx : (supV.get b == k) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
          simp only [hb1, hne, Bool.false_eq_true, ↓reduceIte]
          have hprev := hs4 k hk; have hc0 : b < 8 ∧ supV.get b ≤ k := ⟨hb8, by omega⟩; simpa [hc0] using hprev
        · simp only [hb1, ↓reduceIte]
          by_cases he : (supV.get b == k) = true
          · simp only [he, ↓reduceIte]; exact hC.2.2
          · simp only [he, Bool.false_eq_true, ↓reduceIte]; have hprev := hs4 k hk; split at hprev
            · intro j hj; exact swar16Bound_mono (by omega) (hprev j hj)
            · exact hprev
      have hrec := ih (b + 1) _ _ _ _ _ _ _ (Bm0 + M_COMB) (Bq + M_COMB) B0 (by omega) (by omega)
        hm0_b hq_b hg3_next ho2_next hs4_next
      refine ⟨?_, ?_, ?_, hrec.2.2.2.1, hrec.2.2.2.2.1, hrec.2.2.2.2.2⟩
      · rw [hrec.1]
        conv => rhs; unfold buildSupLoopB
        dsimp only [cRes, o2Cell]
        rw [hC.1, hsupSh_get b hb8, hmv_8.1, hmv_12.1, hqv_8.1, hqv_12.1]
        have hp1 := congrArg Prod.fst hact1.1; have hn1 := congrArg Prod.snd hact1.1
        dsimp only at hp1 hn1
        rw [hp1, hn1, hact2.1, ← hbab_eq]
        have hmodO2 : s4O2Pl.set (supV.get b) (addActiveDltsPN (evalMat128R12 f12Lo_r f12Hi_r bab) 4 w12d_2mP activeDlts
            (s4O2Pl.get (supV.get b)).1 (s4O2Pl.get (supV.get b)).2) =
            s4O2Pl.modify (supV.get b) (addActiveDltsP2 (evalMat128R12 f12Lo_r f12Hi_r bab) 4 w12d_2mP activeDlts) := by
          exact hset_mod s4O2Pl (supV.get b) (addActiveDltsP2 _ 4 w12d_2mP activeDlts) hsb_lt
        rw [hmodO2]; rfl
      · have hlen : Bm0 + M_COMB + r * M_COMB = Bm0 + (r + 1) * M_COMB := by rw [Nat.add_mul, Nat.one_mul]; omega
        simpa only [hlen] using hrec.2.1
      · have hlen : Bq + M_COMB + r * M_COMB = Bq + (r + 1) * M_COMB := by rw [Nat.add_mul, Nat.one_mul]; omega
        simpa only [hlen] using hrec.2.2.1
  -- Helper 3: `buildSupLoopANat` = `buildSupLoopA` + exact disjoint-index bound.
  have hLoopA : ∀ rem a (stA : BaseAccNat) (BgSh Bm0 : Nat), rem + a = 8 →
      Swar16Bound BgSh stA.gSh →
      (∀ k < 16, Swar16Bound (if a < 8 ∧ supV.get a ≤ k then Bm0 else Bm0 + 8 * M_COMB) (stA.m0.get k)) →
      (∀ k < 16, Swar16Bound (if a < 8 ∧ supV.get a ≤ k then Bm0 else Bm0 + 8 * M_COMB) (stA.qab.get k)) →
      (∀ k < 16, Vec16SwarBound (if a < 8 ∧ supV.get a ≤ k then B else B + D_CELL) (stA.g3Tri.get k)) →
      (∀ k < 16, Swar16Bound (if a < 8 ∧ supV.get a ≤ k then B else B + D_ACT4) (stA.g3Out2.get k)) →
      Swar16Bound (B + B_SUP) stA.g3Out3 →
      (∀ k < 16, Mat16SwarBound (if a < 8 ∧ supV.get a ≤ k then B else B + D_CELL) (stA.s4Tri.get k)) →
      (∀ k < 16, Vec16SwarBound (if a < 8 ∧ supV.get a ≤ k then B else B + D_ACT4) (stA.s4Out2.get k)) →
      (∀ k < 16, Swar16Bound (if a < 8 ∧ supV.get a ≤ k then B else B + D_ACT8) (stA.s4Out3.get k)) →
      Swar16Bound (B + B_SUP) stA.s4Out4 →
      (buildSupLoopANat supV supSh f8 f12Lo f12Hi w12s_1p w12s_0m w12s_2p
        c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
        d12aVec act12a_2m (addP2 (dot8Scalar f8.e0.e0 w8_0m_v) (dot8Scalar f12Lo.e0.e0 w12s_0m))
        (addP2 (dot8Scalar f8.e0.e0 w8_2p_v) (dot8Scalar f12Lo.e0.e0 w12s_2p))
        (addActiveDlts8PN f12Lo.e0.e0 2 w12d_1m_v activeDlts 0 0)
        (addActiveDlts8PN f12Lo.e0.e0 4 w12d_2m_v activeDlts 0 0)
        activeDlts outerDlts rem a stA).toBaseAcc =
      buildSupLoopA supV f8_r f12Lo_r f12Hi_r
        (sumShiftedVec8P2 w12_1p outerCnt) (sumShiftedVec8P2 w12_0m outerCnt) (sumShiftedVec8P2 w12_2p outerCnt)
        (map64Dot w8_1mP f8_r) (map64Dot w8_2mP f8_r)
        (map64Dot (sumShiftedVec8P2 w12_1m outerCnt) f12Lo_r) (map64Dot (sumShiftedVec8P2 w12_1m outerCnt) f12Hi_r)
        (map64Dot (sumShiftedVec8P2 w12_2m outerCnt) f12Lo_r) (map64Dot (sumShiftedVec8P2 w12_2m outerCnt) f12Hi_r)
        activeDlts outerDlts rem a stA.toBaseAcc ∧
      (BgSh + rem * M_COMB ≤ B + B_SUP →
       Bm0 + rem * D_PAIR + 8 * M_COMB ≤ B + B_SUP →
       BaseAccBounded (B + B_SUP)
         (buildSupLoopANat supV supSh f8 f12Lo f12Hi w12s_1p w12s_0m w12s_2p
           c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
           d12aVec act12a_2m (addP2 (dot8Scalar f8.e0.e0 w8_0m_v) (dot8Scalar f12Lo.e0.e0 w12s_0m))
           (addP2 (dot8Scalar f8.e0.e0 w8_2p_v) (dot8Scalar f12Lo.e0.e0 w12s_2p))
           (addActiveDlts8PN f12Lo.e0.e0 2 w12d_1m_v activeDlts 0 0)
           (addActiveDlts8PN f12Lo.e0.e0 4 w12d_2m_v activeDlts 0 0)
           activeDlts outerDlts rem a stA).toBaseAcc) := by
    intro rem
    induction rem with
    | zero =>
      intro a stA BgSh Bm0 hra hBgSh hm0 hqab hg3 hg3o2 hg3o3 hs4 hs4o2 hs4o3 hs4o4
      unfold buildSupLoopANat buildSupLoopA
      have hnot : ∀ k, ¬ (a < 8 ∧ supV.get a ≤ k) := fun _ => by omega
      have hDcell : D_CELL ≤ B_SUP := by decide
      have hDact4 : D_ACT4 ≤ B_SUP := by decide
      have hDact8 : D_ACT8 ≤ B_SUP := by decide
      refine ⟨rfl, fun h1 h2 => ?_⟩
      exact ⟨swar16Bound_mono (B1 := BgSh) (by omega) hBgSh,
             fun k hk => swar16Bound_mono (B1 := Bm0 + 8 * M_COMB) (by omega) (by have h := hm0 k hk; simp only [hnot k, ↓reduceIte] at h; exact h),
             fun k hk => swar16Bound_mono (B1 := Bm0 + 8 * M_COMB) (by omega) (by have h := hqab k hk; simp only [hnot k, ↓reduceIte] at h; exact h),
             fun k hk j hj => swar16Bound_mono (B1 := B + D_CELL) (by omega) (by have h := hg3 k hk; simp only [hnot k, ↓reduceIte] at h; exact h j hj),
             fun k hk => swar16Bound_mono (B1 := B + D_ACT4) (by omega) (by have h := hg3o2 k hk; simp only [hnot k, ↓reduceIte] at h; exact h),
             hg3o3,
             fun k hk j hj l hl => swar16Bound_mono (B1 := B + D_CELL) (by omega) (by have h := hs4 k hk; simp only [hnot k, ↓reduceIte] at h; exact h j hj l hl),
             fun k hk j hj => swar16Bound_mono (B1 := B + D_ACT4) (by omega) (by have h := hs4o2 k hk; simp only [hnot k, ↓reduceIte] at h; exact h j hj),
             fun k hk => swar16Bound_mono (B1 := B + D_ACT8) (by omega) (by have h := hs4o3 k hk; simp only [hnot k, ↓reduceIte] at h; exact h),
             hs4o4⟩
    | succ r ih =>
      intro a stA BgSh Bm0 hra hBgSh hm0 hqab hg3 hg3o2 hg3o3 hs4 hs4o2 hs4o3 hs4o4
      unfold buildSupLoopANat buildSupLoopA
      dsimp only
      have ha8 : a < 8 := by omega
      have hsa_lt : supV.get a < 16 := hsup_lt a ha8
      have hd8a_rel : P2Rel 64 (evalMat64B f8 (bit8 a)) (evalMat64R8 f8_r (bit8 a)) := mat64Rel_eval64B hf8_rel (bit8 a)
      have hd12a_rel : P2Rel 128 (evalMat128B f12Lo f12Hi (bit8 a)) (evalMat128R12 f12Lo_r f12Hi_r (bit8 a)) :=
        mat64Rel_eval128B hf12Lo_rel hf12Hi_rel (bit8 a)
      have hgs_8 := dot8Scalar_eq_dotKronCancel w8_1p_v hd8a_rel (by omega) w8_1p_v_bound hBW8
      have hgs_12 := dot8Scalar_eq_dotKronCancel w12s_1p hd12a_rel (by omega) hw12s_1p.2 hBW12s
      rw [hw8_1p_p] at hgs_8; rw [hw12s_1p.1] at hgs_12
      have hgSh_b : Swar16Bound (BgSh + M_COMB)
          (stA.gSh.1 + (addP2 (dot8Scalar (evalMat64B f8 (bit8 a)) w8_1p_v) (dot8Scalar (d12aVec.get a) w12s_1p)).p * supSh.get a,
           stA.gSh.2 + (addP2 (dot8Scalar (evalMat64B f8 (bit8 a)) w8_1p_v) (dot8Scalar (d12aVec.get a) w12s_1p)).n * supSh.get a) := by
        rw [hd12a_get a ha8, hsupSh_get a ha8]
        exact swar16Bound_add_single (supV.get a) _ _ hsa_lt
          (by dsimp only [addP2, M_COMB]; have h1 := hgs_8.2.1; have h2 := hgs_12.2.1; rw [← Nat.mul_assoc] at h2; omega)
          (by dsimp only [addP2, M_COMB]; have h1 := hgs_8.2.2; have h2 := hgs_12.2.2; rw [← Nat.mul_assoc] at h2; omega) hBgSh
      have hg3o2_a : Swar16Bound B (stA.g3Out2.get (supV.get a)) := by
        have h := hg3o2 (supV.get a) hsa_lt; have hcnd : a < 8 ∧ supV.get a ≤ supV.get a := ⟨ha8, Nat.le_refl _⟩; simpa [hcnd] using h
      have hs4o3_a : Swar16Bound B (stA.s4Out3.get (supV.get a)) := by
        have h := hs4o3 (supV.get a) hsa_lt; have hcnd : a < 8 ∧ supV.get a ≤ supV.get a := ⟨ha8, Nat.le_refl _⟩; simpa [hcnd] using h
      have hg3_a : Vec16SwarBound B (stA.g3Tri.get (supV.get a)) := by
        have h := hg3 (supV.get a) hsa_lt; have hcnd : a < 8 ∧ supV.get a ≤ supV.get a := ⟨ha8, Nat.le_refl _⟩; simpa [hcnd] using h
      have hs4o2_a : Vec16SwarBound B (stA.s4Out2.get (supV.get a)) := by
        have h := hs4o2 (supV.get a) hsa_lt; have hcnd : a < 8 ∧ supV.get a ≤ supV.get a := ⟨ha8, Nat.le_refl _⟩; simpa [hcnd] using h
      have hs4_a : Mat16SwarBound B (stA.s4Tri.get (supV.get a)) := by
        have h := hs4 (supV.get a) hsa_lt; have hcnd : a < 8 ∧ supV.get a ≤ supV.get a := ⟨ha8, Nat.le_refl _⟩; simpa [hcnd] using h
      have hact_g3o2 := addActiveDlts8PN_sound 4 1 w12d_1m_v w12d_1mP hd12a_rel (by omega)
        hw12d_1m_p (fun d hd => w12d_1m_v_bound ⟨d, hd⟩) hBW12 activeDlts
        0 0 (stA.g3Out2.get (supV.get a)).1 (stA.g3Out2.get (supV.get a)).2 B hact_mem (by simpa using hg3o2_a)
      have hact_s4o3 := addActiveDlts8PN_sound 2 4 w12d_2m_v w12d_2mP hd12a_rel (by omega)
        hw12d_2m_p (fun d hd => w12d_2m_v_bound ⟨d, hd⟩) hBW12 activeDlts
        (stA.s4Out3.get (supV.get a)).1 (stA.s4Out3.get (supV.get a)).2 0 0 B hact_mem (by simpa using hs4o3_a)
      have hpair := addOutersPairM0QabFast_sound_pw (supV.get a) hsa_lt hd12a_rel outerDlts
        (fun k => if a < 8 ∧ supV.get a ≤ k then Bm0 else Bm0 + 8 * M_COMB) stA.m0 stA.qab hods_mem hm0 hqab
      rw [hods_len] at hpair
      have hm0_a : Swar16Bound (Bm0 + D_PAIR) ((addOutersPairM0QabFast (supV.get a) (d12aVec.get a) outerDlts stA.m0 stA.qab).1.get (supV.get a)) := by
        rw [hd12a_get a ha8]
        have h := hpair.2.1 (supV.get a) hsa_lt; have hcnd : a < 8 ∧ supV.get a ≤ supV.get a := ⟨ha8, Nat.le_refl _⟩; simpa [hcnd] using h
      have hq_a : Swar16Bound (Bm0 + D_PAIR) ((addOutersPairM0QabFast (supV.get a) (d12aVec.get a) outerDlts stA.m0 stA.qab).2.get (supV.get a)) := by
        rw [hd12a_get a ha8]
        have h := hpair.2.2 (supV.get a) hsa_lt; have hcnd : a < 8 ∧ supV.get a ≤ supV.get a := ⟨ha8, Nat.le_refl _⟩; simpa [hcnd] using h
      let m0Pair := addOutersPairM0QabFast (supV.get a) (d12aVec.get a) outerDlts stA.m0 stA.qab
      have hB_res := hLoopB a ha8 (8 - a) a
        (m0Pair.1.get (supV.get a)).1 (m0Pair.1.get (supV.get a)).2
        (m0Pair.2.get (supV.get a)).1 (m0Pair.2.get (supV.get a)).2
        (stA.g3Tri.get (supV.get a)) (stA.s4Out2.get (supV.get a)) (stA.s4Tri.get (supV.get a))
        (Bm0 + D_PAIR) (Bm0 + D_PAIR) B (Nat.le_refl a) (by omega)
        hm0_a hq_a
        (fun k hk => by split <;> first | exact hg3_a k hk | exact swar16Bound_mono (by omega) (hg3_a k hk))
        (fun k hk => by split <;> first | exact hs4o2_a k hk | exact swar16Bound_mono (by omega) (hs4o2_a k hk))
        (fun k hk => by split <;> first | exact hs4_a k hk | exact fun j hj => swar16Bound_mono (by omega) (hs4_a k hk j hj))
      let bRes := buildSupLoopBNat supV supSh f8 f12Lo f12Hi w12s_0m w12s_2p
        c1Pos.1 c1Pos.2 c1Neg.1 c1Neg.2 c2Pos.1 c2Pos.2 c2Neg.1 c2Neg.2
        act12a_2m (addP2 (dot8Scalar f8.e0.e0 w8_0m_v) (dot8Scalar f12Lo.e0.e0 w12s_0m))
        (addP2 (dot8Scalar f8.e0.e0 w8_2p_v) (dot8Scalar f12Lo.e0.e0 w12s_2p))
        (addActiveDlts8PN f12Lo.e0.e0 2 w12d_1m_v activeDlts 0 0)
        (addActiveDlts8PN f12Lo.e0.e0 4 w12d_2m_v activeDlts 0 0)
        activeDlts a (bit8 a) (8 - a) a
        (m0Pair.1.get (supV.get a)).1 (m0Pair.1.get (supV.get a)).2
        (m0Pair.2.get (supV.get a)).1 (m0Pair.2.get (supV.get a)).2
        (stA.g3Tri.get (supV.get a)) (stA.s4Out2.get (supV.get a)) (stA.s4Tri.get (supV.get a))
      -- Prepare inductive hypotheses for step `a + 1`.
      have hm0_next : ∀ k < 16, Swar16Bound (if a + 1 < 8 ∧ supV.get (a + 1) ≤ k then Bm0 + D_PAIR else (Bm0 + D_PAIR) + 8 * M_COMB)
          ((m0Pair.1.set (supV.get a) bRes.1).get k) := by
        intro k hk; rw [vec16_get_set _ (supV.get a) k _ hsa_lt hk]
        by_cases ha1 : a + 1 < 8 ∧ supV.get (a + 1) ≤ k
        · have hlt := hsup_strict a (a + 1) (by omega) ha1.1
          have hne : (supV.get a == k) = false := by
            cases hx : (supV.get a == k) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
          simp only [ha1, hne, Bool.false_eq_true, ↓reduceIte, m0Pair, hd12a_get a ha8]
          have hprev := hpair.2.1 k hk; have hc0 : a < 8 ∧ supV.get a ≤ k := ⟨ha8, by omega⟩; simpa [hc0] using hprev
        · simp only [ha1, ↓reduceIte]
          by_cases he : (supV.get a == k) = true
          · simp only [he, ↓reduceIte]
            have hle : (8 - a) * M_COMB ≤ 8 * M_COMB := Nat.mul_le_mul_right _ (by omega)
            exact swar16Bound_mono (by omega) hB_res.2.1
          · simp only [he, Bool.false_eq_true, ↓reduceIte, m0Pair, hd12a_get a ha8]
            have hprev := hpair.2.1 k hk; split at hprev <;> exact swar16Bound_mono (by omega) hprev
      have hq_next : ∀ k < 16, Swar16Bound (if a + 1 < 8 ∧ supV.get (a + 1) ≤ k then Bm0 + D_PAIR else (Bm0 + D_PAIR) + 8 * M_COMB)
          ((m0Pair.2.set (supV.get a) bRes.2.1).get k) := by
        intro k hk; rw [vec16_get_set _ (supV.get a) k _ hsa_lt hk]
        by_cases ha1 : a + 1 < 8 ∧ supV.get (a + 1) ≤ k
        · have hlt := hsup_strict a (a + 1) (by omega) ha1.1
          have hne : (supV.get a == k) = false := by
            cases hx : (supV.get a == k) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
          simp only [ha1, hne, Bool.false_eq_true, ↓reduceIte, m0Pair, hd12a_get a ha8]
          have hprev := hpair.2.2 k hk; have hc0 : a < 8 ∧ supV.get a ≤ k := ⟨ha8, by omega⟩; simpa [hc0] using hprev
        · simp only [ha1, ↓reduceIte]
          by_cases he : (supV.get a == k) = true
          · simp only [he, ↓reduceIte]
            have hle : (8 - a) * M_COMB ≤ 8 * M_COMB := Nat.mul_le_mul_right _ (by omega)
            exact swar16Bound_mono (by omega) hB_res.2.2.1
          · simp only [he, Bool.false_eq_true, ↓reduceIte, m0Pair, hd12a_get a ha8]
            have hprev := hpair.2.2 k hk; split at hprev <;> exact swar16Bound_mono (by omega) hprev
      have hg3_next : ∀ k < 16, Vec16SwarBound (if a + 1 < 8 ∧ supV.get (a + 1) ≤ k then B else B + D_CELL)
          ((stA.g3Tri.set (supV.get a) bRes.2.2.1).get k) := by
        intro k hk; rw [vec16_get_set _ (supV.get a) k _ hsa_lt hk]
        by_cases ha1 : a + 1 < 8 ∧ supV.get (a + 1) ≤ k
        · have hlt := hsup_strict a (a + 1) (by omega) ha1.1
          have hne : (supV.get a == k) = false := by
            cases hx : (supV.get a == k) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
          simp only [ha1, hne, Bool.false_eq_true, ↓reduceIte]
          have hprev := hg3 k hk; have hc0 : a < 8 ∧ supV.get a ≤ k := ⟨ha8, by omega⟩; simpa [hc0] using hprev
        · simp only [ha1, ↓reduceIte]
          by_cases he : (supV.get a == k) = true
          · simp only [he, ↓reduceIte]; exact hB_res.2.2.2.1
          · simp only [he, Bool.false_eq_true, ↓reduceIte]; have hprev := hg3 k hk; split at hprev
            · intro j hj; exact swar16Bound_mono (by omega) (hprev j hj)
            · exact hprev
      have hg3o2_next : ∀ k < 16, Swar16Bound (if a + 1 < 8 ∧ supV.get (a + 1) ≤ k then B else B + D_ACT4)
          ((stA.g3Out2.modify (supV.get a) (fun (op, on) => addActiveDlts8PN (d12aVec.get a) 4 w12d_1m_v activeDlts op on)).get k) := by
        intro k hk; rw [vec16_get_modify _ (supV.get a) k _ hsa_lt hk]
        by_cases ha1 : a + 1 < 8 ∧ supV.get (a + 1) ≤ k
        · have hlt := hsup_strict a (a + 1) (by omega) ha1.1
          have hne : (supV.get a == k) = false := by
            cases hx : (supV.get a == k) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
          simp only [ha1, hne, Bool.false_eq_true, ↓reduceIte]
          have hprev := hg3o2 k hk; have hc0 : a < 8 ∧ supV.get a ≤ k := ⟨ha8, by omega⟩; simpa [hc0] using hprev
        · simp only [ha1, ↓reduceIte]
          by_cases he : (supV.get a == k) = true
          · simp only [he, ↓reduceIte, hd12a_get a ha8]
            have he' : supV.get a = k := beq_iff_eq.mp he; subst he'
            have hle : activeDlts.length * (4 * (128 * W12_MAX) * 8) ≤ D_ACT4 := Nat.mul_le_mul_right _ hact_len
            have hb_g := hact_g3o2.2; simp only [Nat.one_mul, Nat.zero_add] at hb_g
            exact swar16Bound_mono (by omega) hb_g
          · simp only [he, Bool.false_eq_true, ↓reduceIte]; have hprev := hg3o2 k hk; split at hprev <;> first | exact swar16Bound_mono (by omega) hprev | exact hprev
      have hs4_next : ∀ k < 16, Mat16SwarBound (if a + 1 < 8 ∧ supV.get (a + 1) ≤ k then B else B + D_CELL)
          ((stA.s4Tri.set (supV.get a) bRes.2.2.2.2).get k) := by
        intro k hk; rw [vec16_get_set _ (supV.get a) k _ hsa_lt hk]
        by_cases ha1 : a + 1 < 8 ∧ supV.get (a + 1) ≤ k
        · have hlt := hsup_strict a (a + 1) (by omega) ha1.1
          have hne : (supV.get a == k) = false := by
            cases hx : (supV.get a == k) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
          simp only [ha1, hne, Bool.false_eq_true, ↓reduceIte]
          have hprev := hs4 k hk; have hc0 : a < 8 ∧ supV.get a ≤ k := ⟨ha8, by omega⟩; simpa [hc0] using hprev
        · simp only [ha1, ↓reduceIte]
          by_cases he : (supV.get a == k) = true
          · simp only [he, ↓reduceIte]; exact hB_res.2.2.2.2.2
          · simp only [he, Bool.false_eq_true, ↓reduceIte]; have hprev := hs4 k hk; split at hprev
            · intro j hj l hl; exact swar16Bound_mono (by omega) (hprev j hj l hl)
            · exact hprev
      have hs4o2_next : ∀ k < 16, Vec16SwarBound (if a + 1 < 8 ∧ supV.get (a + 1) ≤ k then B else B + D_ACT4)
          ((stA.s4Out2.set (supV.get a) bRes.2.2.2.1).get k) := by
        intro k hk; rw [vec16_get_set _ (supV.get a) k _ hsa_lt hk]
        by_cases ha1 : a + 1 < 8 ∧ supV.get (a + 1) ≤ k
        · have hlt := hsup_strict a (a + 1) (by omega) ha1.1
          have hne : (supV.get a == k) = false := by
            cases hx : (supV.get a == k) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
          simp only [ha1, hne, Bool.false_eq_true, ↓reduceIte]
          have hprev := hs4o2 k hk; have hc0 : a < 8 ∧ supV.get a ≤ k := ⟨ha8, by omega⟩; simpa [hc0] using hprev
        · simp only [ha1, ↓reduceIte]
          by_cases he : (supV.get a == k) = true
          · simp only [he, ↓reduceIte]; exact hB_res.2.2.2.2.1
          · simp only [he, Bool.false_eq_true, ↓reduceIte]; have hprev := hs4o2 k hk; split at hprev
            · intro j hj; exact swar16Bound_mono (by omega) (hprev j hj)
            · exact hprev
      have hs4o3_next : ∀ k < 16, Swar16Bound (if a + 1 < 8 ∧ supV.get (a + 1) ≤ k then B else B + D_ACT8)
          ((stA.s4Out3.modify (supV.get a) (fun (op, on) => (op + 4 * (act12a_2m.get a).1, on + 4 * (act12a_2m.get a).2))).get k) := by
        intro k hk; rw [vec16_get_modify _ (supV.get a) k _ hsa_lt hk]
        by_cases ha1 : a + 1 < 8 ∧ supV.get (a + 1) ≤ k
        · have hlt := hsup_strict a (a + 1) (by omega) ha1.1
          have hne : (supV.get a == k) = false := by
            cases hx : (supV.get a == k) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
          simp only [ha1, hne, Bool.false_eq_true, ↓reduceIte]
          have hprev := hs4o3 k hk; have hc0 : a < 8 ∧ supV.get a ≤ k := ⟨ha8, by omega⟩; simpa [hc0] using hprev
        · simp only [ha1, ↓reduceIte]
          by_cases he : (supV.get a == k) = true
          · simp only [he, ↓reduceIte, hact12a_get a ha8]
            have he' : supV.get a = k := beq_iff_eq.mp he; subst he'
            have hle : activeDlts.length * (4 * 2 * (128 * W12_MAX) * 8) ≤ D_ACT8 := Nat.mul_le_mul_right _ hact_len
            exact swar16Bound_mono (by omega) hact_s4o3.2
          · simp only [he, Bool.false_eq_true, ↓reduceIte]; have hprev := hs4o3 k hk; split at hprev <;> first | exact swar16Bound_mono (by omega) hprev | exact hprev
      let stA' : BaseAccNat := { stA with
        gSh := (stA.gSh.1 + (addP2 (dot8Scalar (evalMat64B f8 (bit8 a)) w8_1p_v) (dot8Scalar (d12aVec.get a) w12s_1p)).p * supSh.get a,
                stA.gSh.2 + (addP2 (dot8Scalar (evalMat64B f8 (bit8 a)) w8_1p_v) (dot8Scalar (d12aVec.get a) w12s_1p)).n * supSh.get a),
        m0 := m0Pair.1.set (supV.get a) bRes.1,
        qab := m0Pair.2.set (supV.get a) bRes.2.1,
        g3Tri := stA.g3Tri.set (supV.get a) bRes.2.2.1,
        g3Out2 := stA.g3Out2.modify (supV.get a) (fun (op, on) => addActiveDlts8PN (d12aVec.get a) 4 w12d_1m_v activeDlts op on),
        s4Tri := stA.s4Tri.set (supV.get a) bRes.2.2.2.2,
        s4Out2 := stA.s4Out2.set (supV.get a) bRes.2.2.2.1,
        s4Out3 := stA.s4Out3.modify (supV.get a) (fun (op, on) => (op + 4 * (act12a_2m.get a).1, on + 4 * (act12a_2m.get a).2)) }
      have hrec := ih (a + 1) stA' (BgSh + M_COMB) (Bm0 + D_PAIR) (by omega)
        hgSh_b hm0_next hq_next hg3_next hg3o2_next hg3o3 hs4_next hs4o2_next hs4o3_next hs4o4
      refine ⟨?_, fun h1 h2 => hrec.2 (by rw [Nat.add_mul, Nat.one_mul] at h1; omega) (by rw [Nat.add_mul, Nat.one_mul] at h2; omega)⟩
      rw [hrec.1]
      congr 1
      unfold BaseAccNat.toBaseAcc swar16AddP2 stA' m0Pair bRes
      dsimp only
      rw [hB_res.1]; dsimp only [m0Pair]
      rw [hd12a_get a ha8, hact12a_get a ha8, hsupSh_get a ha8, hgs_8.1, hgs_12.1, hpair.1]
      have hg3o2_eq :
          stA.g3Out2.modify (supV.get a) (fun (op, on) => addActiveDlts8PN (evalMat128B f12Lo f12Hi (bit8 a)) 4 w12d_1m_v activeDlts op on) =
          stA.g3Out2.modify (supV.get a) (addActiveDltsP2 (evalMat128R12 f12Lo_r f12Hi_r (bit8 a)) 4 w12d_1mP activeDlts) := by
        apply vec16_ext; intro k hk
        rw [vec16_get_modify _ _ k _ hsa_lt hk, vec16_get_modify _ _ k _ hsa_lt hk]
        by_cases he : (supV.get a == k) = true
        · simp only [he, ↓reduceIte]
          have he' : supV.get a = k := beq_iff_eq.mp he; subst he'
          have h := hact_g3o2.1; simp only [Nat.one_mul, Nat.zero_add] at h
          exact h
        · simp only [he, Bool.false_eq_true, ↓reduceIte]
      have hs4o3_eq :
          stA.s4Out3.modify (supV.get a) (fun (op, on) =>
            (op + 4 * (addActiveDlts8PN (evalMat128B f12Lo f12Hi (bit8 a)) 2 w12d_2m_v activeDlts 0 0).1,
             on + 4 * (addActiveDlts8PN (evalMat128B f12Lo f12Hi (bit8 a)) 2 w12d_2m_v activeDlts 0 0).2)) =
          stA.s4Out3.modify (supV.get a) (addActiveDltsP2 (evalMat128R12 f12Lo_r f12Hi_r (bit8 a)) 8 w12d_2mP activeDlts) := by
        apply vec16_ext; intro k hk
        rw [vec16_get_modify _ _ k _ hsa_lt hk, vec16_get_modify _ _ k _ hsa_lt hk]
        by_cases he : (supV.get a == k) = true
        · simp only [he, ↓reduceIte]
          have he' : supV.get a = k := beq_iff_eq.mp he; subst he'
          have h := hact_s4o3.1; simp only [Nat.mul_zero, Nat.add_zero] at h
          exact h
        · simp only [he, Bool.false_eq_true, ↓reduceIte]
      rw [hg3o2_eq, hs4o3_eq]
  -- Combine `st0` + `hLoopA` at `rem = 8, a = 0`!
  let st0 : BaseAccNat := { st with
    m0Sh := addP2 st.m0Sh (addP2 (dot8Scalar f8.e0.e0 w8_0p_v) (dot8Scalar f12Lo.e0.e0 w12s_0p)),
    gSh := addActiveDlts8PN f12Lo.e0.e0 2 w12d_1p_v activeDlts st.gSh.1 st.gSh.2,
    m0 := (addOutersDiagM0QabFast f12Lo.e0.e0 outerDlts st.m0 st.qab).1,
    qab := (addOutersDiagM0QabFast f12Lo.e0.e0 outerDlts st.m0 st.qab).2,
    g3Out3 := (st.g3Out3.1 + 4 * (addActiveDlts8PN f12Lo.e0.e0 2 w12d_1m_v activeDlts 0 0).1,
               st.g3Out3.2 + 4 * (addActiveDlts8PN f12Lo.e0.e0 2 w12d_1m_v activeDlts 0 0).2),
    s4Out4 := (st.s4Out4.1 + 4 * (addActiveDlts8PN f12Lo.e0.e0 4 w12d_2m_v activeDlts 0 0).1,
               st.s4Out4.2 + 4 * (addActiveDlts8PN f12Lo.e0.e0 4 w12d_2m_v activeDlts 0 0).2) }
  have hst0_gSh : Swar16Bound (B + D_ACT2) st0.gSh := by
    have h := hgSh0.2; simp only [Nat.one_mul, Nat.zero_add] at h
    have hle : activeDlts.length * (2 * (128 * W12_MAX) * 8) ≤ D_ACT2 := Nat.mul_le_mul_right _ hact_len
    exact swar16Bound_mono (by omega) h
  have hst0_g3o3 : Swar16Bound (B + B_SUP) st0.g3Out3 := by
    have h := hg3O3_0.2
    have hle : activeDlts.length * (4 * 2 * (128 * W12_MAX) * 8) ≤ B_SUP := by
      have h1 : activeDlts.length * (4 * 2 * (128 * W12_MAX) * 8) ≤ 8 * (4 * 2 * (128 * W12_MAX) * 8) :=
        Nat.mul_le_mul_right _ hact_len
      have h2 : 8 * (4 * 2 * (128 * W12_MAX) * 8) ≤ B_SUP := by decide
      omega
    exact swar16Bound_mono (by omega) h
  have hst0_s4o4 : Swar16Bound (B + B_SUP) st0.s4Out4 := by
    have h := hs4O4_0.2
    have hle : activeDlts.length * (4 * 4 * (128 * W12_MAX) * 8) ≤ B_SUP := by
      have h1 : activeDlts.length * (4 * 4 * (128 * W12_MAX) * 8) ≤ 8 * (4 * 4 * (128 * W12_MAX) * 8) :=
        Nat.mul_le_mul_right _ hact_len
      have h2 : 8 * (4 * 4 * (128 * W12_MAX) * 8) ≤ B_SUP := by decide
      omega
    exact swar16Bound_mono (by omega) h
  have hst0_m0 : Vec16SwarBound (B + D_DIAG) st0.m0 := by
    simpa [hods_len, D_DIAG] using hdiagM0Q.2.1
  have hst0_qab : Vec16SwarBound (B + D_DIAG) st0.qab := by
    simpa [hods_len, D_DIAG] using hdiagM0Q.2.2
  have hFin := hLoopA 8 0 st0 (B + D_ACT2) (B + D_DIAG) rfl hst0_gSh
    (fun k hk => by split <;> first | exact hst0_m0 k hk | exact swar16Bound_mono (by omega) (hst0_m0 k hk))
    (fun k hk => by split <;> first | exact hst0_qab k hk | exact swar16Bound_mono (by omega) (hst0_qab k hk))
    (fun k hk => by split <;> first | exact hb.g3Tri k hk | exact fun j hj => swar16Bound_mono (by omega) (hb.g3Tri k hk j hj))
    (fun k hk => by split <;> first | exact hb.g3Out2 k hk | exact swar16Bound_mono (by omega) (hb.g3Out2 k hk))
    hst0_g3o3
    (fun k hk => by split <;> first | exact hb.s4Tri k hk | exact fun j hj l hl => swar16Bound_mono (by omega) (hb.s4Tri k hk j hj l hl))
    (fun k hk => by split <;> first | exact hb.s4Out2 k hk | exact fun j hj => swar16Bound_mono (by omega) (hb.s4Out2 k hk j hj))
    (fun k hk => by split <;> first | exact hb.s4Out3 k hk | exact swar16Bound_mono (by omega) (hb.s4Out3 k hk))
    hst0_s4o4
  have hB1 : D_ACT2 + 8 * M_COMB ≤ B_SUP := by decide
  have hB2 : D_DIAG + 8 * D_PAIR + 8 * M_COMB ≤ B_SUP := by decide
  subst hst'
  refine ⟨?_, hFin.2 (by omega) (by omega)⟩
  congr 1
  rw [hFin.1]
  congr 1
  unfold BaseAccNat.toBaseAcc st0 addP2 addActiveDltsP2
  dsimp only
  have hm0_eq :
      Int.ofNat (st.m0Sh.p + ((dot8Scalar f8.e0.e0 w8_0p_v).p + (dot8Scalar f12Lo.e0.e0 w12s_0p).p)) -
      Int.ofNat (st.m0Sh.n + ((dot8Scalar f8.e0.e0 w8_0p_v).n + (dot8Scalar f12Lo.e0.e0 w12s_0p).n)) =
      (Int.ofNat st.m0Sh.p - Int.ofNat st.m0Sh.n) +
        Int.ofNat ((dotKronCancel f8_r.e0.e0 w8_0pP).p + (dotKronCancel f12Lo_r.e0.e0 (sumShiftedVec8P2 w12_0p outerCnt)).p) -
        Int.ofNat ((dotKronCancel f8_r.e0.e0 w8_0pP).n + (dotKronCancel f12Lo_r.e0.e0 (sumShiftedVec8P2 w12_0p outerCnt)).n) := by
    rw [hm0p8.1, hm0p12.1]; simp only [Int.ofNat_eq_natCast, Int.natCast_add]; omega
  have hgSh_eq : addActiveDlts8PN f12Lo.e0.e0 2 w12d_1p_v activeDlts st.gSh.1 st.gSh.2 =
      addActiveDltsPN f12Lo_r.e0.e0 2 w12d_1pP activeDlts st.gSh.1 st.gSh.2 := by
    have h := hgSh0.1; simp only [Nat.one_mul, Nat.zero_add] at h; exact h
  have hg3o3_eq := hg3O3_0.1; simp only [Nat.mul_zero, Nat.add_zero] at hg3o3_eq
  have hs4o4_eq := hs4O4_0.1; simp only [Nat.mul_zero, Nat.add_zero] at hs4o4_eq
  rw [hm0_eq, hgSh_eq, hg3o3_eq, hs4o4_eq, hdiagM0Q.1]

/-! ### 6. Shift-Equivariance of `buildSupportCombined` & `assembleBase1PassNat_sound` -/

theorem zipWith_vec16_get {α β γ : Type} (f : α → β → γ) (u : Vec16 α) (v : Vec16 β) (i : Nat) (hi : i < 16) :
    (Vec16.zipWith f u v).get i = f (u.get i) (v.get i) := by
  match i with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega

theorem zipWith_vec16_set {α : Type} (f : α → α → α) (u v : Vec16 α) (i : Nat) (x : α) (hi : i < 16) :
    Vec16.zipWith f u (v.set i x) = (Vec16.zipWith f u v).set i (f (u.get i) x) := by
  apply vec16_ext; intro k hk
  rw [zipWith_vec16_get f _ _ k hk, vec16_get_set _ i k _ hi hk, vec16_get_set _ i k _ hi hk, zipWith_vec16_get f _ _ k hk]
  cases he : (i == k) with
  | true => simp only [he, ↓reduceIte]; have h := beq_iff_eq.mp he; subst h; rfl
  | false => simp only [he, Bool.false_eq_true, ↓reduceIte]

theorem zipWith_vec16_modify {α : Type} (f : α → α → α) (u v : Vec16 α) (i : Nat) (g : α → α) (hi : i < 16)
    (hg : ∀ a b, f a (g b) = g (f a b)) :
    Vec16.zipWith f u (v.modify i g) = (Vec16.zipWith f u v).modify i g := by
  apply vec16_ext; intro k hk
  rw [zipWith_vec16_get f _ _ k hk, vec16_get_modify _ i k _ hi hk, vec16_get_modify _ i k _ hi hk, zipWith_vec16_get f _ _ k hk]
  cases he : (i == k) with
  | true => simp only [he, ↓reduceIte]; exact hg _ _
  | false => simp only [he, Bool.false_eq_true, ↓reduceIte]

theorem addActiveDltsPN_shift (d : P2) (scale : Nat) (wTab : Vec8 P2) :
    ∀ dlts p0 n0 p1 n1,
      addActiveDltsPN d scale wTab dlts (p0 + p1) (n0 + n1) =
        swar16AddPair (p0, n0) (addActiveDltsPN d scale wTab dlts p1 n1) := by
  intro dlts
  induction dlts with
  | nil => intro _ _ _ _; rfl
  | cons hd tl ih =>
    intro p0 n0 p1 n1
    rcases hd with ⟨dlt, omask⟩
    unfold addActiveDltsPN; dsimp only
    rw [Nat.add_assoc p0, Nat.add_assoc n0]
    exact ih p0 n0 _ _

theorem addActiveDltsP2_shift (d : P2) (scale : Nat) (wTab : Vec8 P2) (dlts : List (Nat × Nat)) (a b : SWAR16) :
    addActiveDltsP2 d scale wTab dlts (swar16AddPair a b) = swar16AddPair a (addActiveDltsP2 d scale wTab dlts b) := by
  rcases a with ⟨a1, a2⟩; rcases b with ⟨b1, b2⟩
  exact addActiveDltsPN_shift d scale wTab dlts a1 a2 b1 b2

theorem buildSupLoopDPN_shift (supV : Vec8 Nat) (h8 h12Lo h12Hi : Vec8 (Vec8 P2)) (babc : Nat) :
    ∀ rem d p0 n0 p1 n1,
      buildSupLoopDPN supV h8 h12Lo h12Hi babc rem d (p0 + p1) (n0 + n1) =
        swar16AddPair (p0, n0) (buildSupLoopDPN supV h8 h12Lo h12Hi babc rem d p1 n1) := by
  intro rem
  induction rem with
  | zero => intro _ _ _ _ _; rfl
  | succ r ih =>
    intro d p0 n0 p1 n1
    unfold buildSupLoopDPN; dsimp only
    rw [Nat.add_assoc p0, Nat.add_assoc n0]
    exact ih (d + 1) p0 n0 _ _

theorem buildSupLoopC_shift (supV : Vec8 Nat) (hsup : ∀ k < 8, supV.get k < 16)
    (h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi f12Lo f12Hi : Vec8 (Vec8 P2))
    (activeDlts : List (Nat × Nat)) (bab : Nat) :
    ∀ rem c gp0 gn0 gp1 gn1 s4a s4b, rem + c = 8 →
      buildSupLoopC supV h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi f12Lo f12Hi activeDlts bab
        rem c (gp0 + gp1) (gn0 + gn1) (Vec16.zipWith swar16AddPair s4a s4b) =
      let res := buildSupLoopC supV h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi f12Lo f12Hi activeDlts bab
        rem c gp1 gn1 s4b
      (swar16AddPair (gp0, gn0) res.1, Vec16.zipWith swar16AddPair s4a res.2) := by
  intro rem
  induction rem with
  | zero => intro _ _ _ _ _ _ _ _; rfl
  | succ r ih =>
    intro c gp0 gn0 gp1 gn1 s4a s4b hrc
    unfold buildSupLoopC; dsimp only
    have hsc : supV.get c < 16 := hsup c (by omega)
    have hmod :
        (Vec16.zipWith swar16AddPair s4a s4b).modify (supV.get c)
          (fun cell => let (cp1, cn1) := addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit bab (bit8 c))) 2 w12d_2mP activeDlts cell
                       buildSupLoopDPN supV h8_2m h12s_2mLo h12s_2mHi (flipBit bab (bit8 c)) (8 - c) c cp1 cn1) =
        Vec16.zipWith swar16AddPair s4a (s4b.modify (supV.get c)
          (fun cell => let (cp1, cn1) := addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit bab (bit8 c))) 2 w12d_2mP activeDlts cell
                       buildSupLoopDPN supV h8_2m h12s_2mLo h12s_2mHi (flipBit bab (bit8 c)) (8 - c) c cp1 cn1)) := by
      rw [← zipWith_vec16_modify swar16AddPair s4a s4b (supV.get c) _ hsc]
      intro u v
      rw [addActiveDltsP2_shift]
      rcases u with ⟨u1, u2⟩
      exact (buildSupLoopDPN_shift supV h8_2m h12s_2mLo h12s_2mHi _ (8 - c) c u1 u2 _ _).symm
    rw [hmod, Nat.add_assoc gp0, Nat.add_assoc gn0]
    exact ih (c + 1) gp0 gn0 _ _ s4a _ (by omega)

theorem buildSupLoopB_shift (supV : Vec8 Nat) (hsup : ∀ k < 8, supV.get k < 16)
    (f8 f12Lo f12Hi : Vec8 (Vec8 P2)) (w12s_0mP w12s_2pP : P2)
    (h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi : Vec8 (Vec8 P2))
    (activeDlts : List (Nat × Nat)) (ba : Nat) :
    ∀ rem b m0p0 m0n0 m0p1 m0n1 qp0 qn0 qp1 qn1 g3a g3b o2a o2b s4a s4b, rem + b = 8 →
      buildSupLoopB supV f8 f12Lo f12Hi w12s_0mP w12s_2pP h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi activeDlts ba
        rem b (m0p0 + m0p1) (m0n0 + m0n1) (qp0 + qp1) (qn0 + qn1)
        (Vec16.zipWith swar16AddPair g3a g3b) (Vec16.zipWith swar16AddPair o2a o2b)
        (Vec16.zipWith (Vec16.zipWith swar16AddPair) s4a s4b) =
      let res := buildSupLoopB supV f8 f12Lo f12Hi w12s_0mP w12s_2pP h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi activeDlts ba
        rem b m0p1 m0n1 qp1 qn1 g3b o2b s4b
      (swar16AddPair (m0p0, m0n0) res.1, swar16AddPair (qp0, qn0) res.2.1,
       Vec16.zipWith swar16AddPair g3a res.2.2.1, Vec16.zipWith swar16AddPair o2a res.2.2.2.1,
       Vec16.zipWith (Vec16.zipWith swar16AddPair) s4a res.2.2.2.2) := by
  intro rem
  induction rem with
  | zero => intro _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _; rfl
  | succ r ih =>
    intro b m0p0 m0n0 m0p1 m0n1 qp0 qn0 qp1 qn1 g3a g3b o2a o2b s4a s4b hrb
    unfold buildSupLoopB; dsimp only
    have hsb : supV.get b < 16 := hsup b (by omega)
    rw [zipWith_vec16_get swar16AddPair g3a g3b _ hsb,
        zipWith_vec16_get (Vec16.zipWith swar16AddPair) s4a s4b _ hsb,
        addActiveDltsP2_shift]
    dsimp only [swar16AddPair]
    rw [buildSupLoopC_shift supV hsup _ _ _ _ _ _ _ _ activeDlts _ (8 - b) b _ _ _ _ _ _ (by omega)]
    rw [← zipWith_vec16_modify swar16AddPair o2a o2b _ _ hsb (fun u v => (addActiveDltsP2_shift _ _ _ _ u v).symm)]
    rw [← zipWith_vec16_set swar16AddPair g3a g3b _ _ hsb,
        ← zipWith_vec16_set (Vec16.zipWith swar16AddPair) s4a s4b _ _ hsb]
    rw [Nat.add_assoc m0p0, Nat.add_assoc m0n0, Nat.add_assoc qp0, Nat.add_assoc qn0]
    exact ih (b + 1) m0p0 m0n0 _ _ qp0 qn0 _ _ g3a _ o2a _ s4a _ (by omega)

theorem addOutersDiagM0Qab_shift (d0 : P2) :
    ∀ ods m0a m0b qa qb, (∀ x, x ∈ ods → x.1 < 16) →
      addOutersDiagM0Qab d0 ods (Vec16.zipWith swar16AddPair m0a m0b) (Vec16.zipWith swar16AddPair qa qb) =
      let res := addOutersDiagM0Qab d0 ods m0b qb
      (Vec16.zipWith swar16AddPair m0a res.1, Vec16.zipWith swar16AddPair qa res.2) := by
  intro ods
  induction ods with
  | nil => intro _ _ _ _ _; rfl
  | cons hd tl ih =>
    intro m0a m0b qa qb hods
    rcases hd with ⟨pOut, dlt⟩
    have hp := hods (pOut, dlt) List.mem_cons_self
    have htl : ∀ x, x ∈ tl → x.1 < 16 := fun x hx => hods x (List.mem_cons_of_mem _ hx)
    unfold addOutersDiagM0Qab; dsimp only
    have hsw : ∀ (m s : Nat) (v : P2) (u w : SWAR16),
        swar16AddPair u (swar16AddMaskP2 w m s v) = swar16AddMaskP2 (swar16AddPair u w) m s v := by
      intro m s v u w; rcases u with ⟨u1, u2⟩; rcases w with ⟨w1, w2⟩
      unfold swar16AddPair swar16AddMaskP2; simp only [Nat.add_assoc]
    rw [← zipWith_vec16_modify swar16AddPair m0a m0b pOut _ hp (hsw _ 4 _),
        ← zipWith_vec16_modify swar16AddPair qa qb pOut _ hp (hsw _ 4 _)]
    exact ih m0a _ qa _ htl

theorem addOutersPairM0Qab_shift (sa : Nat) (hsa : sa < 16) (da : P2) :
    ∀ ods m0a m0b qa qb, (∀ x, x ∈ ods → x.1 < 16) →
      addOutersPairM0Qab sa da ods (Vec16.zipWith swar16AddPair m0a m0b) (Vec16.zipWith swar16AddPair qa qb) =
      let res := addOutersPairM0Qab sa da ods m0b qb
      (Vec16.zipWith swar16AddPair m0a res.1, Vec16.zipWith swar16AddPair qa res.2) := by
  intro ods
  induction ods with
  | nil => intro _ _ _ _ _; rfl
  | cons hd tl ih =>
    intro m0a m0b qa qb hods
    rcases hd with ⟨pOut, dlt⟩
    have hp := hods (pOut, dlt) List.mem_cons_self
    have htl : ∀ x, x ∈ tl → x.1 < 16 := fun x hx => hods x (List.mem_cons_of_mem _ hx)
    unfold addOutersPairM0Qab; dsimp only
    have hlo : (sort2 sa pOut).1 < 16 := by unfold sort2; split <;> omega
    have hsw : ∀ (m s : Nat) (v : P2) (u w : SWAR16),
        swar16AddPair u (swar16AddMaskP2 w m s v) = swar16AddMaskP2 (swar16AddPair u w) m s v := by
      intro m s v u w; rcases u with ⟨u1, u2⟩; rcases w with ⟨w1, w2⟩
      unfold swar16AddPair swar16AddMaskP2; simp only [Nat.add_assoc]
    rw [← zipWith_vec16_modify swar16AddPair m0a m0b _ _ hlo (hsw _ 2 _),
        ← zipWith_vec16_modify swar16AddPair qa qb _ _ hlo (hsw _ 2 _)]
    exact ih m0a _ qa _ htl

theorem buildSupLoopA_shift (supV : Vec8 Nat) (hsup : ∀ k < 8, supV.get k < 16)
    (f8 f12Lo f12Hi : Vec8 (Vec8 P2)) (w12s_1pP w12s_0mP w12s_2pP : P2)
    (h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi : Vec8 (Vec8 P2))
    (activeDlts outerDlts : List (Nat × Nat)) (hods : ∀ x, x ∈ outerDlts → x.1 < 16) :
    ∀ rem a st0 st1, rem + a = 8 →
      buildSupLoopA supV f8 f12Lo f12Hi w12s_1pP w12s_0mP w12s_2pP
        h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi activeDlts outerDlts rem a (BaseAccAdd st0 st1) =
      BaseAccAdd st0 (buildSupLoopA supV f8 f12Lo f12Hi w12s_1pP w12s_0mP w12s_2pP
        h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi activeDlts outerDlts rem a st1) := by
  intro rem
  induction rem with
  | zero => intro _ _ _ _; rfl
  | succ r ih =>
    intro a st0 st1 hra
    unfold buildSupLoopA
    have hsa : supV.get a < 16 := hsup a (by omega)
    have hgsh_sw : ∀ (u w : SWAR16) (idx : Nat) (v : P2),
        swar16AddP2 (swar16AddPair u w) idx v = swar16AddPair u (swar16AddP2 w idx v) := by
      intro u w idx v; rcases u with ⟨u1, u2⟩; rcases w with ⟨w1, w2⟩
      unfold swar16AddP2 swar16AddPair; simp only [Nat.add_assoc]
    dsimp only [BaseAccAdd]
    rw [hgsh_sw,
        ← zipWith_vec16_modify swar16AddPair st0.g3Out2 st1.g3Out2 _ _ hsa (fun u v => (addActiveDltsP2_shift _ _ _ _ u v).symm),
        ← zipWith_vec16_modify swar16AddPair st0.s4Out3 st1.s4Out3 _ _ hsa (fun u v => (addActiveDltsP2_shift _ _ _ _ u v).symm),
        addOutersPairM0Qab_shift (supV.get a) hsa _ outerDlts st0.m0 st1.m0 st0.qab st1.qab hods]
    dsimp only
    rw [zipWith_vec16_get swar16AddPair st0.m0 _ _ hsa,
        zipWith_vec16_get swar16AddPair st0.qab _ _ hsa,
        zipWith_vec16_get (Vec16.zipWith swar16AddPair) st0.g3Tri st1.g3Tri _ hsa,
        zipWith_vec16_get (Vec16.zipWith swar16AddPair) st0.s4Out2 st1.s4Out2 _ hsa,
        zipWith_vec16_get (Vec16.zipWith (Vec16.zipWith swar16AddPair)) st0.s4Tri st1.s4Tri _ hsa]
    dsimp only [swar16AddPair]
    rw [buildSupLoopB_shift supV hsup _ _ _ _ _ _ _ _ _ _ _ activeDlts _ (8 - a) a _ _ _ _ _ _ _ _ _ _ _ _ _ _ (by omega)]
    dsimp only
    rw [← zipWith_vec16_set swar16AddPair st0.m0 _ _ _ hsa,
        ← zipWith_vec16_set swar16AddPair st0.qab _ _ _ hsa,
        ← zipWith_vec16_set (Vec16.zipWith swar16AddPair) st0.g3Tri _ _ _ hsa,
        ← zipWith_vec16_set (Vec16.zipWith (Vec16.zipWith swar16AddPair)) st0.s4Tri _ _ _ hsa,
        ← zipWith_vec16_set (Vec16.zipWith swar16AddPair) st0.s4Out2 _ _ _ hsa]
    exact ih (a + 1) st0
      { m0Sh := st1.m0Sh,
        gSh := swar16AddP2 st1.gSh (supV.get a) (addP2 (dotKronCancel (evalMat64R8 f8 (bit8 a)) w8_1pP) (dotKronCancel (evalMat128R12 f12Lo f12Hi (bit8 a)) w12s_1pP)),
        m0 := (addOutersPairM0Qab (supV.get a) (evalMat128R12 f12Lo f12Hi (bit8 a)) outerDlts st1.m0 st1.qab).1.set (supV.get a) _,
        qab := (addOutersPairM0Qab (supV.get a) (evalMat128R12 f12Lo f12Hi (bit8 a)) outerDlts st1.m0 st1.qab).2.set (supV.get a) _,
        g3Tri := st1.g3Tri.set (supV.get a) _,
        g3Out2 := st1.g3Out2.modify (supV.get a) (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (bit8 a)) 4 w12d_1mP activeDlts),
        g3Out3 := st1.g3Out3,
        s4Tri := st1.s4Tri.set (supV.get a) _,
        s4Out2 := st1.s4Out2.set (supV.get a) _,
        s4Out3 := st1.s4Out3.modify (supV.get a) (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (bit8 a)) 8 w12d_2mP activeDlts),
        s4Out4 := st1.s4Out4 } (by omega)

theorem collectOuters_lt16 (k0Num32 : Vec16I) (sup : List Nat) :
    ∀ rem cnt msk ods res, rem ≤ 16 → (∀ x, x ∈ ods → x.1 < 16) →
      collectOuters k0Num32 sup rem cnt msk ods = some res →
      ∀ x, x ∈ res.2.2 → x.1 < 16 := by
  intro rem
  induction rem with
  | zero => intro cnt msk ods res _ hods h; unfold collectOuters at h; injection h with h'; subst h'; exact hods
  | succ r ih =>
    intro cnt msk ods res hr hods h
    unfold collectOuters at h; dsimp only at h
    split at h
    · exact ih cnt msk ods res (by omega) hods h
    · cases hph : phaseIdx8Nat (2 * k0Num32.getNat (16 - (r + 1))) <;> rw [hph] at h
      · contradiction
      · exact ih _ _ _ res (by omega) (fun x hx => by
          rcases List.mem_cons.mp hx with rfl | hmem
          · omega
          · exact hods x hmem) h

theorem buildSupportCombined_shift (k0Num32 : Vec16I) (sup : List Nat) (hsup : ∀ p, p ∈ sup → p < 16) (st : BaseAcc) :
    buildSupportCombined k0Num32 st sup =
    (buildSupportCombined k0Num32 BaseAcc.empty sup).map (BaseAccAdd st) := by
  unfold buildSupportCombined
  cases hlist : listToVec8Nat sup with
  | none => rfl
  | some supV =>
    have hsupV : ∀ k < 8, supV.get k < 16 := by
      rcases sup with _ | ⟨s0, _ | ⟨s1, _ | ⟨s2, _ | ⟨s3, _ | ⟨s4, _ | ⟨s5, _ | ⟨s6, _ | ⟨s7, _ | ⟨_, _⟩⟩⟩⟩⟩⟩⟩⟩⟩ <;>
        try (simp [listToVec8Nat] at hlist)
      subst hlist
      intro k hk
      match k with
      | 0 => exact hsup s0 (by simp) | 1 => exact hsup s1 (by simp)
      | 2 => exact hsup s2 (by simp) | 3 => exact hsup s3 (by simp)
      | 4 => exact hsup s4 (by simp) | 5 => exact hsup s5 (by simp)
      | 6 => exact hsup s6 (by simp) | 7 => exact hsup s7 (by simp)
      | _ + 8 => omega
    dsimp only
    cases buildMat64Phase (k0Num32.getNat supV.e0) (k0Num32.getNat supV.e1) (k0Num32.getNat supV.e2)
      (k0Num32.getNat supV.e3) (k0Num32.getNat supV.e4) (k0Num32.getNat supV.e5) (k0Num32.getNat supV.e6) (k0Num32.getNat supV.e7) with
    | none => rfl
    | some m8 =>
    cases buildMat64Phase (k0Num32.getNat supV.e6) (k0Num32.getNat supV.e0) (k0Num32.getNat supV.e1)
      (k0Num32.getNat supV.e2) (k0Num32.getNat supV.e3) (k0Num32.getNat supV.e4) (k0Num32.getNat supV.e5) (-k0Num32.getNat supV.e7) with
    | none => rfl
    | some m12Lo =>
    cases buildMat64Phase (-k0Num32.getNat supV.e6) (k0Num32.getNat supV.e0) (k0Num32.getNat supV.e1)
      (k0Num32.getNat supV.e2) (k0Num32.getNat supV.e3) (k0Num32.getNat supV.e4) (k0Num32.getNat supV.e5) (k0Num32.getNat supV.e7) with
    | none => rfl
    | some m12Hi =>
    cases hout : collectOuters k0Num32 sup 16 (Vec8.replicate 0) (Vec8.replicate 0) [] with
    | none => rfl
    | some outRes =>
    rcases outRes with ⟨outerCnt, outerMask, outerDlts⟩
    have hods : ∀ x, x ∈ outerDlts → x.1 < 16 := collectOuters_lt16 k0Num32 sup 16 _ _ _ _ (Nat.le_refl 16) (fun _ h => False.elim (List.not_mem_nil h)) hout
    simp only [Option.map_some]
    congr 1
    rw [← buildSupLoopA_shift supV hsupV _ _ _ _ _ _ _ _ _ _ _ _ _ outerDlts hods 8 0 st _ rfl]
    congr 1
    have hEmp : st = BaseAccAdd st BaseAcc.empty := (baseAccAdd_empty_right st).symm
    conv => lhs; rw [hEmp]
    dsimp only [BaseAccAdd]
    rw [addActiveDltsP2_shift, addActiveDltsP2_shift, addActiveDltsP2_shift,
        addOutersDiagM0Qab_shift _ outerDlts st.m0 BaseAcc.empty.m0 st.qab BaseAcc.empty.qab hods]
    dsimp only [BaseAcc.empty]
    have hm0 : st.m0Sh + 0 + Int.ofNat (addP2 (dotKronCancel (fwht64 m8).e0.e0 w8_0pP) (dotKronCancel (add64 (fwht64 m12Lo) (fwht64 m12Hi)).e0.e0 (sumShiftedVec8P2 w12_0p outerCnt))).p -
        Int.ofNat (addP2 (dotKronCancel (fwht64 m8).e0.e0 w8_0pP) (dotKronCancel (add64 (fwht64 m12Lo) (fwht64 m12Hi)).e0.e0 (sumShiftedVec8P2 w12_0p outerCnt))).n =
        st.m0Sh + (0 + Int.ofNat (addP2 (dotKronCancel (fwht64 m8).e0.e0 w8_0pP) (dotKronCancel (add64 (fwht64 m12Lo) (fwht64 m12Hi)).e0.e0 (sumShiftedVec8P2 w12_0p outerCnt))).p -
        Int.ofNat (addP2 (dotKronCancel (fwht64 m8).e0.e0 w8_0pP) (dotKronCancel (add64 (fwht64 m12Lo) (fwht64 m12Hi)).e0.e0 (sumShiftedVec8P2 w12_0p outerCnt))).n) := by omega
    rw [hm0]

theorem foldlOpt_append {α β : Type} (f : β → α → Option β) (l1 l2 : List α) :
    ∀ acc, foldlOpt f (l1 ++ l2) acc =
      match foldlOpt f l1 acc with | none => none | some acc1 => foldlOpt f l2 acc1 := by
  induction l1 with
  | nil => intro acc; rfl
  | cons a tl ih =>
    intro acc
    change (match f acc a with | none => none | some acc' => foldlOpt f (tl ++ l2) acc') =
           (match (match f acc a with | none => none | some acc' => foldlOpt f tl acc') with
            | none => none | some acc1 => foldlOpt f l2 acc1)
    cases f acc a with
    | none => rfl
    | some acc' => exact ih acc'

theorem foldlOpt_buildSupport_shift (k0Num32 : Vec16I) :
    ∀ (sups : List (List Nat)), (∀ s, s ∈ sups → ∀ p, p ∈ s → p < 16) →
      ∀ st, foldlOpt (buildSupportCombined k0Num32) sups st =
        (foldlOpt (buildSupportCombined k0Num32) sups BaseAcc.empty).map (BaseAccAdd st) := by
  intro sups
  induction sups with
  | nil => intro _ st; simp [foldlOpt, baseAccAdd_empty_right]
  | cons s tl ih =>
    intro hsups st
    unfold foldlOpt
    rw [buildSupportCombined_shift k0Num32 s (hsups s List.mem_cons_self) st]
    cases h1 : buildSupportCombined k0Num32 BaseAcc.empty s with
    | none => rfl
    | some st1 =>
      simp only [Option.map_some]
      rw [ih (fun x hx => hsups x (List.mem_cons_of_mem _ hx)) (BaseAccAdd st st1),
          ih (fun x hx => hsups x (List.mem_cons_of_mem _ hx)) st1]
      cases foldlOpt (buildSupportCombined k0Num32) tl BaseAcc.empty with
      | none => rfl
      | some st2 => simp only [Option.map_some, baseAccAdd_assoc]

theorem foldlOpt_buildSupportFast_sound (k0Num32 : Vec16I) :
    ∀ (pairs : List (Vec8 Nat × Vec8 Nat)), pairs.all validSupportPairB = true →
      ∀ (B : Nat) (st : BaseAccNat), BaseAccBounded B st.toBaseAcc →
        ∀ st', foldlOpt (buildSupportCombinedFast (kModOf k0Num32) ((kModOf k0Num32).map negMod32)) pairs st = some st' →
          foldlOpt (buildSupportCombined k0Num32) (pairs.map (fun p => vec8ToList p.1)) st.toBaseAcc = some st'.toBaseAcc ∧
          BaseAccBounded (B + pairs.length * B_SUP) st'.toBaseAcc := by
  intro pairs
  induction pairs with
  | nil =>
    intro _ B st hb st' h
    unfold foldlOpt at h; injection h with h'; subst h'
    exact ⟨rfl, by simpa using hb⟩
  | cons hd tl ih =>
    intro hall B st hb st' h
    simp only [List.all_cons, Bool.and_eq_true] at hall
    simp only [List.map_cons]
    unfold foldlOpt at h ⊢
    cases h1 : buildSupportCombinedFast (kModOf k0Num32) ((kModOf k0Num32).map negMod32) st hd with
    | none => rw [h1] at h; contradiction
    | some st1 =>
      rw [h1] at h
      have ⟨hstep, hb1⟩ := buildSupportCombinedFast_sound k0Num32 hd hall.1 B st hb st1 h1
      rw [hstep]
      have ⟨hrec, hbf⟩ := ih hall.2 (B + B_SUP) st1 hb1 st' h
      refine ⟨hrec, ?_⟩
      have hlen : B + B_SUP + tl.length * B_SUP = B + (tl.length + 1) * B_SUP := by
        rw [Nat.add_mul, Nat.one_mul]; omega
      simpa only [List.length_cons, hlen] using hbf

theorem rm14Weight8Supports_lt16 : ∀ s, s ∈ rm14Weight8Supports → ∀ p, p ∈ s → p < 16 := by
  have hall : (rm14Weight8Supports.all (fun s => s.all (fun p => decide (p < 16)))) = true := by decide
  intro s hs p hp
  have h1 := List.all_eq_true.mp hall s hs
  have h2 := List.all_eq_true.mp h1 p hp
  exact of_decide_eq_true h2

theorem assembleBase1PassNat_sound (k0Num32 : Vec16I) (stNat : BaseAccNat)
    (h : assembleBase1PassNat k0Num32 = some stNat) :
    ∃ base, assembleBaseBlocks34FWHT k0Num32 = some base ∧ stNat.toBaseAcc.unpack = base := by
  unfold assembleBase1PassNat at h
  change (match buildR8PairsNatLoopI (kModOf k0Num32) ((kModOf k0Num32).map negMod32) 15 0 BaseAccNat.empty with
    | none => none
    | some stP => foldlOpt (buildSupportCombinedFast (kModOf k0Num32) ((kModOf k0Num32).map negMod32)) rm14SupportsPaired stP) = some stNat at h
  have hbEmp : BaseAccBounded 0 BaseAccNat.empty.toBaseAcc := baseAccBounded_empty
  cases hr8 : buildR8PairsNatLoopI (kModOf k0Num32) ((kModOf k0Num32).map negMod32) 15 0 BaseAccNat.empty with
  | none => rw [hr8] at h; contradiction
  | some stP =>
    rw [hr8] at h; dsimp only at h
    have hr8_s := buildR8PairsNatLoopI_sound k0Num32 15 0 0 BaseAccNat.empty rfl hbEmp
    have hr8_ref : buildR8PairsLoopI k0Num32 16 BaseAcc.empty = some stP.toBaseAcc := by
      have h1 := hr8_s.1; rw [hr8] at h1; exact h1.symm
    have hbP : BaseAccBounded B_R8 stP.toBaseAcc := by
      have h1 := hr8_s.2 stP hr8; simpa [B_R8] using h1
    -- Split `rm14SupportsPaired` into the 4 exact slices `0..5, 6..13, 14..21, 22..29`.
    let p0 := rm14SupportsPaired.take 6
    let p1 := (rm14SupportsPaired.drop 6).take 8
    let p2 := (rm14SupportsPaired.drop 14).take 8
    let p3 := rm14SupportsPaired.drop 22
    have hsplit_p : rm14SupportsPaired = p0 ++ (p1 ++ (p2 ++ p3)) := rfl
    have hall0 : p0.all validSupportPairB = true := by decide
    have hall1 : p1.all validSupportPairB = true := by decide
    have hall2 : p2.all validSupportPairB = true := by decide
    have hall3 : p3.all validSupportPairB = true := by decide
    have hmap0 : p0.map (fun p => vec8ToList p.1) = rm14Weight8Supports.take 6 := by decide
    have hmap1 : p1.map (fun p => vec8ToList p.1) = (rm14Weight8Supports.drop 6).take 8 := by decide
    have hmap2 : p2.map (fun p => vec8ToList p.1) = (rm14Weight8Supports.drop 14).take 8 := by decide
    have hmap3 : p3.map (fun p => vec8ToList p.1) = rm14Weight8Supports.drop 22 := by decide
    have hlt1 : ∀ s, s ∈ (rm14Weight8Supports.drop 6).take 8 → ∀ p, p ∈ s → p < 16 :=
      fun s hs => rm14Weight8Supports_lt16 s (List.mem_of_mem_drop (List.mem_of_mem_take hs))
    have hlt2 : ∀ s, s ∈ (rm14Weight8Supports.drop 14).take 8 → ∀ p, p ∈ s → p < 16 :=
      fun s hs => rm14Weight8Supports_lt16 s (List.mem_of_mem_drop (List.mem_of_mem_take hs))
    have hlt3 : ∀ s, s ∈ rm14Weight8Supports.drop 22 → ∀ p, p ∈ s → p < 16 :=
      fun s hs => rm14Weight8Supports_lt16 s (List.mem_of_mem_drop hs)
    rw [hsplit_p, foldlOpt_append] at h
    cases hf0 : foldlOpt (buildSupportCombinedFast (kModOf k0Num32) ((kModOf k0Num32).map negMod32)) p0 stP with
    | none => rw [hf0] at h; contradiction
    | some st0N =>
      rw [hf0] at h; dsimp only at h
      rw [foldlOpt_append] at h
      have ⟨hs0_ref, hb0⟩ := foldlOpt_buildSupportFast_sound k0Num32 p0 hall0 B_R8 stP hbP st0N hf0
      rw [hmap0] at hs0_ref
      cases hf1 : foldlOpt (buildSupportCombinedFast (kModOf k0Num32) ((kModOf k0Num32).map negMod32)) p1 st0N with
      | none => rw [hf1] at h; contradiction
      | some st01N =>
        rw [hf1] at h; dsimp only at h
        rw [foldlOpt_append] at h
        -- Also run `p1` from `BaseAccNat.empty`? No, we just use `foldlOpt_buildSupport_shift` on `st0N.toBaseAcc`!
        have ⟨hs1_from, _⟩ := foldlOpt_buildSupportFast_sound k0Num32 p1 hall1 (B_R8 + p0.length * B_SUP) st0N hb0 st01N hf1
        rw [hmap1, foldlOpt_buildSupport_shift k0Num32 _ hlt1 st0N.toBaseAcc] at hs1_from
        cases hq1 : foldlOpt (buildSupportCombined k0Num32) ((rm14Weight8Supports.drop 6).take 8) BaseAcc.empty with
        | none => rw [hq1] at hs1_from; simp at hs1_from
        | some st1 =>
          rw [hq1] at hs1_from; simp only [Option.map_some, Option.some.injEq] at hs1_from
          cases hf2 : foldlOpt (buildSupportCombinedFast (kModOf k0Num32) ((kModOf k0Num32).map negMod32)) p2 st01N with
          | none => rw [hf2] at h; contradiction
          | some st012N =>
            rw [hf2] at h; dsimp only at h
            have hb01 : BaseAccBounded (B_R8 + p0.length * B_SUP + p1.length * B_SUP) st01N.toBaseAcc :=
              (foldlOpt_buildSupportFast_sound k0Num32 p1 hall1 _ st0N hb0 st01N hf1).2
            have ⟨hs2_from, hb012⟩ := foldlOpt_buildSupportFast_sound k0Num32 p2 hall2 _ st01N hb01 st012N hf2
            rw [hmap2, foldlOpt_buildSupport_shift k0Num32 _ hlt2 st01N.toBaseAcc] at hs2_from
            cases hq2 : foldlOpt (buildSupportCombined k0Num32) ((rm14Weight8Supports.drop 14).take 8) BaseAcc.empty with
            | none => rw [hq2] at hs2_from; simp at hs2_from
            | some st2 =>
              rw [hq2] at hs2_from; simp only [Option.map_some, Option.some.injEq] at hs2_from
              have ⟨hs3_from, _⟩ := foldlOpt_buildSupportFast_sound k0Num32 p3 hall3 _ st012N hb012 stNat h
              rw [hmap3, foldlOpt_buildSupport_shift k0Num32 _ hlt3 st012N.toBaseAcc] at hs3_from
              cases hq3 : foldlOpt (buildSupportCombined k0Num32) (rm14Weight8Supports.drop 22) BaseAcc.empty with
              | none => rw [hq3] at hs3_from; simp at hs3_from
              | some st3 =>
                rw [hq3] at hs3_from; simp only [Option.map_some, Option.some.injEq] at hs3_from
                -- Also get individual bounds on `st1, st2, st3` by running `foldlOpt_buildSupportFast_sound` from `empty`!
                -- Wait: we only know `foldlOpt` on `st1/st2/st3` succeeded on ref side; can we prove `BaseAccBounded` for `st1, st2, st3` directly from `BaseAccAdd`?
                -- YES! Every `BaseAccAdd a b` has `(a.gSh.1 + b.gSh.1)` ≥ `b.gSh.1`, OR even simpler:
                -- `buildSupportCombinedFast` on `BaseAccNat.empty` succeeds whenever `buildSupportCombinedFast` on `st` succeeded (because `buildSupportCombinedFast` only checks `kMod`, `kNeg`, `pair` — NEVER `st`!)!
                have hfast_indep : ∀ (pairs : List (Vec8 Nat × Vec8 Nat)) (sA sB : BaseAccNat) (sA' : BaseAccNat),
                    foldlOpt (buildSupportCombinedFast (kModOf k0Num32) ((kModOf k0Num32).map negMod32)) pairs sA = some sA' →
                    ∃ sB', foldlOpt (buildSupportCombinedFast (kModOf k0Num32) ((kModOf k0Num32).map negMod32)) pairs sB = some sB' := by
                  intro pairs
                  induction pairs with
                  | nil => intro _ sB _ _; exact ⟨sB, rfl⟩
                  | cons hd tl ih =>
                    intro sA sB sA' hrun
                    unfold foldlOpt at hrun ⊢
                    unfold buildSupportCombinedFast at hrun ⊢
                    rcases hd with ⟨sv, ov⟩
                    dsimp only at hrun ⊢
                    cases h1 : buildMat64Phase8 ((kModOf k0Num32).get sv.e0) ((kModOf k0Num32).get sv.e1)
                      ((kModOf k0Num32).get sv.e2) ((kModOf k0Num32).get sv.e3) ((kModOf k0Num32).get sv.e4)
                      ((kModOf k0Num32).get sv.e5) ((kModOf k0Num32).get sv.e6) ((kModOf k0Num32).get sv.e7)
                      (((kModOf k0Num32).map negMod32).get sv.e1) (((kModOf k0Num32).map negMod32).get sv.e2)
                      (((kModOf k0Num32).map negMod32).get sv.e3) (((kModOf k0Num32).map negMod32).get sv.e4)
                      (((kModOf k0Num32).map negMod32).get sv.e5) (((kModOf k0Num32).map negMod32).get sv.e6)
                      (((kModOf k0Num32).map negMod32).get sv.e7) with
                    | none => rw [h1] at hrun; contradiction
                    | some _ =>
                    rw [h1] at hrun
                    cases h2 : buildMat64Phase8 ((kModOf k0Num32).get sv.e6) ((kModOf k0Num32).get sv.e0)
                      ((kModOf k0Num32).get sv.e1) ((kModOf k0Num32).get sv.e2) ((kModOf k0Num32).get sv.e3)
                      ((kModOf k0Num32).get sv.e4) ((kModOf k0Num32).get sv.e5) (((kModOf k0Num32).map negMod32).get sv.e7)
                      (((kModOf k0Num32).map negMod32).get sv.e0) (((kModOf k0Num32).map negMod32).get sv.e1)
                      (((kModOf k0Num32).map negMod32).get sv.e2) (((kModOf k0Num32).map negMod32).get sv.e3)
                      (((kModOf k0Num32).map negMod32).get sv.e4) (((kModOf k0Num32).map negMod32).get sv.e5)
                      ((kModOf k0Num32).get sv.e7) with
                    | none => rw [h2] at hrun; contradiction
                    | some _ =>
                    rw [h2] at hrun
                    cases h3 : buildMat64Phase8 (((kModOf k0Num32).map negMod32).get sv.e6) ((kModOf k0Num32).get sv.e0)
                      ((kModOf k0Num32).get sv.e1) ((kModOf k0Num32).get sv.e2) ((kModOf k0Num32).get sv.e3)
                      ((kModOf k0Num32).get sv.e4) ((kModOf k0Num32).get sv.e5) ((kModOf k0Num32).get sv.e7)
                      (((kModOf k0Num32).map negMod32).get sv.e0) (((kModOf k0Num32).map negMod32).get sv.e1)
                      (((kModOf k0Num32).map negMod32).get sv.e2) (((kModOf k0Num32).map negMod32).get sv.e3)
                      (((kModOf k0Num32).map negMod32).get sv.e4) (((kModOf k0Num32).map negMod32).get sv.e5)
                      (((kModOf k0Num32).map negMod32).get sv.e7) with
                    | none => rw [h3] at hrun; contradiction
                    | some _ =>
                    rw [h3] at hrun
                    cases h4 : collectOutersNat (kModOf k0Num32) ov with
                    | none => rw [h4] at hrun; contradiction
                    | some _ => rw [h4] at hrun; exact ih _ _ sA' hrun
                have ⟨st1N, hst1N⟩ := hfast_indep p1 st0N BaseAccNat.empty st01N hf1
                have ⟨st2N, hst2N⟩ := hfast_indep p2 st01N BaseAccNat.empty st012N hf2
                have ⟨st3N, hst3N⟩ := hfast_indep p3 st012N BaseAccNat.empty stNat h
                have ⟨hs1_e, hb1⟩ := foldlOpt_buildSupportFast_sound k0Num32 p1 hall1 0 BaseAccNat.empty hbEmp st1N hst1N
                have ⟨hs2_e, hb2⟩ := foldlOpt_buildSupportFast_sound k0Num32 p2 hall2 0 BaseAccNat.empty hbEmp st2N hst2N
                have ⟨hs3_e, hb3⟩ := foldlOpt_buildSupportFast_sound k0Num32 p3 hall3 0 BaseAccNat.empty hbEmp st3N hst3N
                rw [hmap1] at hs1_e; rw [hmap2] at hs2_e; rw [hmap3] at hs3_e
                have hst1_eq : st1 = st1N.toBaseAcc := by
                  change foldlOpt (buildSupportCombined k0Num32) _ BaseAcc.empty = _ at hs1_e
                  rw [hq1] at hs1_e; injection hs1_e
                have hst2_eq : st2 = st2N.toBaseAcc := by
                  change foldlOpt (buildSupportCombined k0Num32) _ BaseAcc.empty = _ at hs2_e
                  rw [hq2] at hs2_e; injection hs2_e
                have hst3_eq : st3 = st3N.toBaseAcc := by
                  change foldlOpt (buildSupportCombined k0Num32) _ BaseAcc.empty = _ at hs3_e
                  rw [hq3] at hs3_e; injection hs3_e
                have hp0l : p0.length = 6 := rfl
                have hp1l : p1.length = 8 := rfl
                have hp2l : p2.length = 8 := rfl
                have hp3l : p3.length = 8 := rfl
                have hb1' : BaseAccBounded (8 * B_SUP) st1 := by rw [hst1_eq]; simpa only [hp1l, Nat.zero_add] using hb1
                have hb2' : BaseAccBounded (8 * B_SUP) st2 := by rw [hst2_eq]; simpa only [hp2l, Nat.zero_add] using hb2
                have hb3' : BaseAccBounded (8 * B_SUP) st3 := by rw [hst3_eq]; simpa only [hp3l, Nat.zero_add] using hb3
                have hb0' : BaseAccBounded (B_R8 + 6 * B_SUP) st0N.toBaseAcc := by simpa only [hp0l] using hb0
                -- Now assemble `assembleBaseBlocks34FWHT k0Num32`!
                have hpart0 : assembleBasePart0 k0Num32 = some st0N.toBaseAcc.unpack := by
                  unfold assembleBasePart0; rw [hr8_ref]; dsimp only; rw [hs0_ref]
                have hpart1 : assembleBasePart1 k0Num32 = some st1.unpack := by
                  unfold assembleBasePart1; rw [hq1]
                have hpart2 : assembleBasePart2 k0Num32 = some st2.unpack := by
                  unfold assembleBasePart2; rw [hq2]
                have hpart3 : assembleBasePart3 k0Num32 = some st3.unpack := by
                  unfold assembleBasePart3; rw [hq3]
                refine ⟨addBaseBlocks34 (addBaseBlocks34 st0N.toBaseAcc.unpack st1.unpack)
                          (addBaseBlocks34 st2.unpack st3.unpack), ?_, ?_⟩
                · unfold assembleBaseBlocks34FWHT; rw [hpart0, hpart1, hpart2, hpart3]
                · have htot_eq : stNat.toBaseAcc = BaseAccAdd (BaseAccAdd st0N.toBaseAcc st1) (BaseAccAdd st2 st3) := by
                    rw [← hs3_from, ← hs2_from, ← hs1_from, baseAccAdd_assoc]
                  rw [htot_eq]
                  have hlt01 : (B_R8 + 6 * B_SUP) + 8 * B_SUP < sh56_1 := by decide
                  have hlt23 : 8 * B_SUP + 8 * B_SUP < sh56_1 := by decide
                  have hltAll : ((B_R8 + 6 * B_SUP) + 8 * B_SUP) + (8 * B_SUP + 8 * B_SUP) < sh56_1 := by decide
                  have hb01' : BaseAccBounded ((B_R8 + 6 * B_SUP) + 8 * B_SUP) (BaseAccAdd st0N.toBaseAcc st1) :=
                    baseAccBounded_add hb0' hb1'
                  have hb23' : BaseAccBounded (8 * B_SUP + 8 * B_SUP) (BaseAccAdd st2 st3) :=
                    baseAccBounded_add hb2' hb3'
                  rw [baseAccAdd_unpack hb01' hb23' hltAll,
                      baseAccAdd_unpack hb0' hb1' hlt01,
                      baseAccAdd_unpack hb2' hb3' hlt23]

end BW16Half2
