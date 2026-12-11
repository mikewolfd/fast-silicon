/-
  BW16Half2NatBridgeFinal.lean
  ============================
  Stage 5 (final closure) of the pure-`Init` soundness bridge:
  Proves:
    1. `unpack1Vec16_sound`, `unpack1MatUpper_sound`, `unpack1S4TriUpper_sound`
    2. `symMat16Fast_sound`, `buildG3CanonLoopX_sound`, `buildS4CanonLoopW_sound`, `buildS4BlockSym_sound`
    3. `buildSymBaseNat_sound : buildSymBaseNat k0Num32 = some sym → ∃ base, assembleBaseBlocks34FWHT k0Num32 = some base ∧ SymBaseRel sym base`
    4. `matMulATA16Opt_sym`
    5. Master soundness contract:
       `theorem checkOrbitCertFWHT_of_nat (cert : OrbitCert) : checkOrbitCertNat cert = true → checkOrbitCertFWHT cert = true`
  ZERO Mathlib imports, ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO custom axioms.
-/
import BW16Half2NatBridgeBase

namespace BW16Half2

/-! ### 1. Biased Unpackers (`unpack1Vec16`, `unpack1MatUpper`, `unpack1S4TriUpper`) -/

theorem unpack1Vec16_sound (v : Vec16 SWAR16) (u : Vec16 (Vec16 Nat))
    (h : unpack1Vec16 v = some u) :
    ∀ i < 16, ∀ r < 16, ((u.get i).get r : Int) - PB_BIAS_INT = (swar16ToVec16I (v.get i)).getNat r := by
  unfold unpack1Vec16 at h
  split at h
  · rename_i r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12 r13 r14 r15
             h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15
    injection h with h'; subst h'
    intro i hi r hr
    match i with
    | 0 => exact unpack1SwarBiased_sound _ _ h0 r hr
    | 1 => exact unpack1SwarBiased_sound _ _ h1 r hr
    | 2 => exact unpack1SwarBiased_sound _ _ h2 r hr
    | 3 => exact unpack1SwarBiased_sound _ _ h3 r hr
    | 4 => exact unpack1SwarBiased_sound _ _ h4 r hr
    | 5 => exact unpack1SwarBiased_sound _ _ h5 r hr
    | 6 => exact unpack1SwarBiased_sound _ _ h6 r hr
    | 7 => exact unpack1SwarBiased_sound _ _ h7 r hr
    | 8 => exact unpack1SwarBiased_sound _ _ h8 r hr
    | 9 => exact unpack1SwarBiased_sound _ _ h9 r hr
    | 10 => exact unpack1SwarBiased_sound _ _ h10 r hr
    | 11 => exact unpack1SwarBiased_sound _ _ h11 r hr
    | 12 => exact unpack1SwarBiased_sound _ _ h12 r hr
    | 13 => exact unpack1SwarBiased_sound _ _ h13 r hr
    | 14 => exact unpack1SwarBiased_sound _ _ h14 r hr
    | 15 => exact unpack1SwarBiased_sound _ _ h15 r hr
    | _ + 16 => omega
  · contradiction

theorem unpack1Vec16From_sound (v : Vec16 SWAR16) :
    ∀ (rem idx : Nat) (acc u : Vec16 (Vec16 Nat)),
      idx + rem ≤ 16 →
      unpack1Vec16From v rem idx acc = some u →
      (∀ j < 16, j < idx → u.get j = acc.get j) ∧
      (∀ j, idx ≤ j → j < idx + rem → ∀ r < 16,
        ((u.get j).get r : Int) - PB_BIAS_INT = (swar16ToVec16I (v.get j)).getNat r) := by
  intro rem
  induction rem with
  | zero =>
    intro idx acc u _ h
    injection h with h'; subst h'
    exact ⟨fun _ _ _ => rfl, fun _ h1 h2 => by omega⟩
  | succ r ih =>
    intro idx acc u hle h
    unfold unpack1Vec16From at h
    cases hu : unpack1SwarBiased (v.get idx) with
    | none => rw [hu] at h; contradiction
    | some cell =>
      rw [hu] at h
      have ⟨hkeep, hnew⟩ := ih (idx + 1) (acc.set idx cell) u (by omega) h
      refine ⟨?_, ?_⟩
      · intro j hj hlt
        rw [hkeep j hj (by omega), vec16_get_set _ idx j cell (by omega) hj]
        have hne : (idx == j) = false := by
          cases hc : (idx == j) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
        simp [hne]
      · intro j hj1 hj2 k hk
        by_cases hjeq : j = idx
        · subst hjeq
          rw [hkeep j (by omega) (by omega), vec16_get_set _ j j cell (by omega) (by omega)]
          simp only [beq_self_eq_true, ↓reduceIte]
          exact unpack1SwarBiased_sound _ _ hu k hk
        · exact hnew j (by omega) (by omega) k hk

theorem unpack1MatUpper_sound (m : Vec16 (Vec16 SWAR16)) :
    ∀ (rem a : Nat) (acc u : Vec16 (Vec16 (Vec16 Nat))),
      a + rem ≤ 16 →
      unpack1MatUpper m rem a acc = some u →
      (∀ i < 16, i < a → u.get i = acc.get i) ∧
      (∀ i, a ≤ i → i < a + rem → ∀ j, i ≤ j → j < 16 → ∀ r < 16,
        (((u.get i).get j).get r : Int) - PB_BIAS_INT = (swar16ToVec16I ((m.get i).get j)).getNat r) := by
  intro rem
  induction rem with
  | zero =>
    intro a acc u _ h
    injection h with h'; subst h'
    exact ⟨fun _ _ _ => rfl, fun _ h1 h2 => by omega⟩
  | succ r ih =>
    intro a acc u hle h
    unfold unpack1MatUpper at h
    cases hrow : unpack1Vec16From (m.get a) (16 - a) a zeroBiasedMat16 with
    | none => rw [hrow] at h; contradiction
    | some row =>
      rw [hrow] at h
      have ⟨hkeep, hnew⟩ := ih (a + 1) (acc.set a row) u (by omega) h
      have hrow_spec := (unpack1Vec16From_sound (m.get a) (16 - a) a zeroBiasedMat16 row (by omega) hrow).2
      refine ⟨?_, ?_⟩
      · intro i hi hlt
        rw [hkeep i hi (by omega), vec16_get_set _ a i row (by omega) hi]
        have hne : (a == i) = false := by
          cases hc : (a == i) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
        simp [hne]
      · intro i hi1 hi2 j hj1 hj2 k hk
        by_cases hieq : i = a
        · subst hieq
          rw [hkeep i (by omega) (by omega), vec16_get_set _ i i row (by omega) (by omega)]
          simp only [beq_self_eq_true, ↓reduceIte]
          exact hrow_spec j hj1 (by omega) k hk
        · exact hnew i (by omega) (by omega) j hj1 hj2 k hk

theorem unpack1MatUpperFrom_sound (m : Vec16 (Vec16 SWAR16)) :
    ∀ (rem b : Nat) (acc u : Vec16 (Vec16 (Vec16 Nat))),
      b + rem ≤ 16 →
      unpack1MatUpperFrom m rem b acc = some u →
      (∀ i < 16, i < b → u.get i = acc.get i) ∧
      (∀ i, b ≤ i → i < b + rem → ∀ j, i ≤ j → j < 16 → ∀ r < 16,
        (((u.get i).get j).get r : Int) - PB_BIAS_INT = (swar16ToVec16I ((m.get i).get j)).getNat r) := by
  intro rem
  induction rem with
  | zero =>
    intro b acc u _ h
    injection h with h'; subst h'
    exact ⟨fun _ _ _ => rfl, fun _ h1 h2 => by omega⟩
  | succ r ih =>
    intro b acc u hle h
    unfold unpack1MatUpperFrom at h
    cases hrow : unpack1Vec16From (m.get b) (16 - b) b zeroBiasedMat16 with
    | none => rw [hrow] at h; contradiction
    | some row =>
      rw [hrow] at h
      have ⟨hkeep, hnew⟩ := ih (b + 1) (acc.set b row) u (by omega) h
      have hrow_spec := (unpack1Vec16From_sound (m.get b) (16 - b) b zeroBiasedMat16 row (by omega) hrow).2
      refine ⟨?_, ?_⟩
      · intro i hi hlt
        rw [hkeep i hi (by omega), vec16_get_set _ b i row (by omega) hi]
        have hne : (b == i) = false := by
          cases hc : (b == i) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
        simp [hne]
      · intro i hi1 hi2 j hj1 hj2 k hk
        by_cases hieq : i = b
        · subst hieq
          rw [hkeep i (by omega) (by omega), vec16_get_set _ i i row (by omega) (by omega)]
          simp only [beq_self_eq_true, ↓reduceIte]
          exact hrow_spec j hj1 (by omega) k hk
        · exact hnew i (by omega) (by omega) j hj1 hj2 k hk

theorem unpack1S4TriUpper_sound (t : Vec16 (Vec16 (Vec16 SWAR16))) :
    ∀ (rem a : Nat) (acc u : Vec16 (Vec16 (Vec16 (Vec16 Nat)))),
      a + rem ≤ 16 →
      unpack1S4TriUpper t rem a acc = some u →
      (∀ i < 16, i < a → u.get i = acc.get i) ∧
      (∀ i, a ≤ i → i < a + rem → ∀ j, i ≤ j → j < 16 → ∀ k, j ≤ k → k < 16 → ∀ r < 16,
        ((((u.get i).get j).get k).get r : Int) - PB_BIAS_INT =
          (swar16ToVec16I (((t.get i).get j).get k)).getNat r) := by
  intro rem
  induction rem with
  | zero =>
    intro a acc u _ h
    injection h with h'; subst h'
    exact ⟨fun _ _ _ => rfl, fun _ h1 h2 => by omega⟩
  | succ r ih =>
    intro a acc u hle h
    unfold unpack1S4TriUpper at h
    cases hpl : unpack1MatUpperFrom (t.get a) (16 - a) a (Vec16.replicate zeroBiasedMat16) with
    | none => rw [hpl] at h; contradiction
    | some pl =>
      rw [hpl] at h
      have ⟨hkeep, hnew⟩ := ih (a + 1) (acc.set a pl) u (by omega) h
      have hpl_spec := (unpack1MatUpperFrom_sound (t.get a) (16 - a) a (Vec16.replicate zeroBiasedMat16) pl (by omega) hpl).2
      refine ⟨?_, ?_⟩
      · intro i hi hlt
        rw [hkeep i hi (by omega), vec16_get_set _ a i pl (by omega) hi]
        have hne : (a == i) = false := by
          cases hc : (a == i) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
        simp [hne]
      · intro i hi1 hi2 j hj1 hj2 k hk1 hk2 q hq
        by_cases hieq : i = a
        · subst hieq
          rw [hkeep i (by omega) (by omega), vec16_get_set _ i i pl (by omega) (by omega)]
          simp only [beq_self_eq_true, ↓reduceIte]
          exact hpl_spec j hj1 (by omega) k hk1 hk2 q hq
        · exact hnew i (by omega) (by omega) j hj1 hj2 k hk1 hk2 q hq

/-! ### 2. `symMat16Fast`, `buildG3Canon`, `buildS4Canon`, `buildS4BlockSym` -/

theorem symMat16Fast_get (m : Vec16 (Vec16 Nat)) (i j : Nat) (hi : i < 16) (hj : j < 16) :
    ((symMat16Fast m).get i).get j = if i ≤ j then (m.get i).get j else (m.get j).get i := by
  have hrow : (symMat16Fast m).get i =
      let g (k : Nat) : Nat := match Nat.ble i k with | true => (m.get i).get k | false => (m.get k).get i
      ⟨g 0, g 1, g 2, g 3, g 4, g 5, g 6, g 7, g 8, g 9, g 10, g 11, g 12, g 13, g 14, g 15⟩ := by
    match i with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
  rw [hrow]
  have hcell : (let g (k : Nat) : Nat := match Nat.ble i k with | true => (m.get i).get k | false => (m.get k).get i
      (⟨g 0, g 1, g 2, g 3, g 4, g 5, g 6, g 7, g 8, g 9, g 10, g 11, g 12, g 13, g 14, g 15⟩ : Vec16 Nat)).get j =
      (match Nat.ble i j with | true => (m.get i).get j | false => (m.get j).get i) := by
    match j with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
  rw [hcell]
  by_cases hle : i ≤ j
  · have hb : Nat.ble i j = true := (nat_ble_iff i j).mpr hle
    simp [hb, hle]
  · have hb : Nat.ble i j = false := by
      cases hc : Nat.ble i j with | false => rfl | true => exact absurd ((nat_ble_iff i j).mp hc) hle
    simp [hb, hle]

/-- Canonical unbiased `g3` formula for already-sorted `x ≤ y ≤ z`. -/
def g3SortedFormula (b : BaseBlocks34) (x y z : Nat) : Int :=
  let v0 := ((b.g3Tri.get y).get z).getNat x
  let v1 := if y != x then v0 + ((b.g3Tri.get x).get z).getNat y else v0
  let v2 := if z != y then v1 + ((b.g3Tri.get x).get y).getNat z else v1
  let v3 := if x == y && y != z then v2 + (b.g3Out2.get z).getNat x else v2
  let v4 := if y == z && x != y then v3 + (b.g3Out2.get x).getNat y else v3
  if x == y && y == z then v4 + b.g3Out3.getNat x else v4

theorem buildG3CanonRowZ_sound (bu : BaseUnpacked) (b : BaseBlocks34)
    (hg3Tri : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ r < 16,
      (((bu.g3Tri.get i).get j).get r : Int) - PB_BIAS_INT = ((b.g3Tri.get i).get j).getNat r)
    (hg3O2 : ∀ i < 16, ∀ r < 16, ((bu.g3Out2.get i).get r : Int) - PB_BIAS_INT = (b.g3Out2.get i).getNat r)
    (hg3O3 : ∀ r < 16, (bu.g3Out3.get r : Int) - PB_BIAS_INT = b.g3Out3.getNat r)
    (x y : Nat) (hx : x < 16) (hy : y < 16) (hxy : x ≤ y) :
    ∀ (rem z : Nat) (acc : Vec16 Nat),
      y ≤ z → z + rem ≤ 16 →
      let out := buildG3CanonRowZ bu x y (bu.g3Tri.get y) (bu.g3Tri.get x) ((bu.g3Tri.get x).get y) rem z acc
      (∀ k < 16, k < z → out.get k = acc.get k) ∧
      (∀ k, z ≤ k → k < z + rem → (out.get k : Int) - (G3_BIAS_NAT : Int) = g3SortedFormula b x y k) := by
  intro rem
  induction rem with
  | zero =>
    intro z acc _ _
    exact ⟨fun _ _ _ => rfl, fun _ h1 h2 => by omega⟩
  | succ r ih =>
    intro z acc hyz hle
    have hz : z < 16 := by omega
    dsimp only [buildG3CanonRowZ]
    refine ⟨?_, ?_⟩
    · intro k hk hlt
      rw [(ih (z + 1) _ (by omega) (by omega)).1 k hk (by omega), vec16_get_set _ z k _ hz hk]
      have hne : (z == k) = false := by
        cases hc : (z == k) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
      simp [hne]
    · intro k hk1 hk2
      by_cases hkz : k = z
      · subst hkz
        rw [(ih (k + 1) _ (by omega) (by omega)).1 k hz (by omega), vec16_get_set _ k k _ hz hz]
        simp only [beq_self_eq_true, ↓reduceIte]
        have hv0 := hg3Tri y hy k hyz hz x hx
        have hv1 := hg3Tri x hx k (by omega) hz y hy
        have hv2 := hg3Tri x hx y hxy hy k hz
        have ho2zk := hg3O2 k hz x hx
        have ho2xy := hg3O2 x hx y hy
        have ho3x := hg3O3 x hx
        unfold g3SortedFormula
        have hbias : (G3_BIAS_NAT : Int) = 3 * PB_BIAS_INT := by
          unfold G3_BIAS_NAT PB_BIAS_INT; simp only [Int.natCast_mul, Int.ofNat_eq_natCast]; omega
        rw [hbias]
        by_cases h1 : x = y
        · subst h1
          have hb1 : Nat.beq x x = true := (nat_beq_iff _ _).mpr rfl
          by_cases h2 : x = k
          · subst h2
            simp only [hb1, beq_self_eq_true, bne_self_eq_false, Bool.false_eq_true, Bool.and_self,
              Bool.and_false, ↓reduceIte, Int.natCast_add]
            unfold PB_BIAS_INT at hv0 ho3x ⊢; simp only [Int.ofNat_eq_natCast] at hv0 ho3x ⊢; omega
          · have hb2 : Nat.beq x k = false := by
              cases hc : Nat.beq x k with | false => rfl | true => exact absurd ((nat_beq_iff _ _).mp hc) h2
            have hb2' : (x == k) = false := hb2
            have hne2 : (k != x) = true := by
              cases hc : (k != x) with | true => rfl | false => simp [bne] at hc; omega
            have hne2' : (x != k) = true := by
              cases hc : (x != k) with | true => rfl | false => simp [bne] at hc; omega
            simp only [hb1, hb2, hb2', hne2, hne2', beq_self_eq_true, bne_self_eq_false,
              Bool.false_eq_true, Bool.and_true, Bool.and_false, ↓reduceIte, Int.natCast_add]
            omega
        · have hb1 : Nat.beq x y = false := by
            cases hc : Nat.beq x y with | false => rfl | true => exact absurd ((nat_beq_iff _ _).mp hc) h1
          have hb1' : (x == y) = false := hb1
          have hne1 : (y != x) = true := by
            cases hc : (y != x) with | true => rfl | false => simp [bne] at hc; omega
          have hne1' : (x != y) = true := by
            cases hc : (x != y) with | true => rfl | false => simp [bne] at hc; omega
          by_cases h2 : y = k
          · subst h2
            have hb2 : Nat.beq y y = true := (nat_beq_iff _ _).mpr rfl
            simp only [hb1, hb1', hb2, hne1, hne1', beq_self_eq_true, bne_self_eq_false,
              Bool.false_eq_true, Bool.false_and, Bool.and_true, ↓reduceIte, Int.natCast_add]
            omega
          · have hb2 : Nat.beq y k = false := by
              cases hc : Nat.beq y k with | false => rfl | true => exact absurd ((nat_beq_iff _ _).mp hc) h2
            have hb2' : (y == k) = false := hb2
            have hne2 : (k != y) = true := by
              cases hc : (k != y) with | true => rfl | false => simp [bne] at hc; omega
            simp only [hb1, hb1', hb2, hb2', hne1, hne2, Bool.false_eq_true, Bool.false_and,
              ↓reduceIte, Int.natCast_add]
            omega
      · exact (ih (z + 1) _ (by omega) (by omega)).2 k (by omega) (by omega)

theorem buildG3CanonLoopY_sound (bu : BaseUnpacked) (b : BaseBlocks34)
    (hg3Tri : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ r < 16,
      (((bu.g3Tri.get i).get j).get r : Int) - PB_BIAS_INT = ((b.g3Tri.get i).get j).getNat r)
    (hg3O2 : ∀ i < 16, ∀ r < 16, ((bu.g3Out2.get i).get r : Int) - PB_BIAS_INT = (b.g3Out2.get i).getNat r)
    (hg3O3 : ∀ r < 16, (bu.g3Out3.get r : Int) - PB_BIAS_INT = b.g3Out3.getNat r)
    (x : Nat) (hx : x < 16) :
    ∀ (rem y : Nat) (acc : Vec16 (Vec16 Nat)),
      x ≤ y → y + rem ≤ 16 →
      let out := buildG3CanonLoopY bu x (bu.g3Tri.get x) rem y acc
      (∀ j < 16, j < y → out.get j = acc.get j) ∧
      (∀ j, y ≤ j → j < y + rem → ∀ k, j ≤ k → k < 16 →
        ((out.get j).get k : Int) - (G3_BIAS_NAT : Int) = g3SortedFormula b x j k) := by
  intro rem
  induction rem with
  | zero => intro y acc _ _; exact ⟨fun _ _ _ => rfl, fun _ h1 h2 => by omega⟩
  | succ r ih =>
    intro y acc hxy hle
    have hy : y < 16 := by omega
    let rZ := buildG3CanonRowZ bu x y (bu.g3Tri.get y) (bu.g3Tri.get x) ((bu.g3Tri.get x).get y) (16 - y) y (Vec16.replicate 0)
    have hrZ := (buildG3CanonRowZ_sound bu b hg3Tri hg3O2 hg3O3 x y hx hy hxy (16 - y) y (Vec16.replicate 0) (Nat.le_refl _) (by omega)).2
    have hrec := ih (y + 1) (acc.set y rZ) (by omega) (by omega)
    dsimp only [buildG3CanonLoopY]
    refine ⟨?_, ?_⟩
    · intro j hj hlt
      rw [hrec.1 j hj (by omega), vec16_get_set _ y j rZ hy hj]
      have hne : (y == j) = false := by
        cases hc : (y == j) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
      simp [hne]
    · intro j hj1 hj2 k hk1 hk2
      by_cases hjy : j = y
      · subst hjy
        rw [hrec.1 j hy (by omega), vec16_get_set _ j j rZ hy hy]
        simp only [beq_self_eq_true, ↓reduceIte]
        exact hrZ k hk1 (by omega)
      · exact hrec.2 j (by omega) (by omega) k hk1 hk2

theorem buildG3CanonLoopX_sound (bu : BaseUnpacked) (b : BaseBlocks34)
    (hg3Tri : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ r < 16,
      (((bu.g3Tri.get i).get j).get r : Int) - PB_BIAS_INT = ((b.g3Tri.get i).get j).getNat r)
    (hg3O2 : ∀ i < 16, ∀ r < 16, ((bu.g3Out2.get i).get r : Int) - PB_BIAS_INT = (b.g3Out2.get i).getNat r)
    (hg3O3 : ∀ r < 16, (bu.g3Out3.get r : Int) - PB_BIAS_INT = b.g3Out3.getNat r) :
    ∀ (rem x : Nat) (acc : Vec16 (Vec16 (Vec16 Nat))),
      x + rem ≤ 16 →
      let out := buildG3CanonLoopX bu rem x acc
      (∀ i < 16, i < x → out.get i = acc.get i) ∧
      (∀ i, x ≤ i → i < x + rem → ∀ j, i ≤ j → j < 16 → ∀ k, j ≤ k → k < 16 →
        (((out.get i).get j).get k : Int) - (G3_BIAS_NAT : Int) = g3SortedFormula b i j k) := by
  intro rem
  induction rem with
  | zero => intro x acc _; exact ⟨fun _ _ _ => rfl, fun _ h1 h2 => by omega⟩
  | succ r ih =>
    intro x acc hle
    have hx : x < 16 := by omega
    let pl := buildG3CanonLoopY bu x (bu.g3Tri.get x) (16 - x) x (Vec16.replicate (Vec16.replicate 0))
    have hpl := (buildG3CanonLoopY_sound bu b hg3Tri hg3O2 hg3O3 x hx (16 - x) x (Vec16.replicate (Vec16.replicate 0)) (Nat.le_refl _) (by omega)).2
    have hrec := ih (x + 1) (acc.set x pl) (by omega)
    dsimp only [buildG3CanonLoopX]
    refine ⟨?_, ?_⟩
    · intro i hi hlt
      rw [hrec.1 i hi (by omega), vec16_get_set _ x i pl hx hi]
      have hne : (x == i) = false := by
        cases hc : (x == i) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
      simp [hne]
    · intro i hi1 hi2 j hj1 hj2 k hk1 hk2
      by_cases hix : i = x
      · subst hix
        rw [hrec.1 i hx (by omega), vec16_get_set _ i i pl hx hx]
        simp only [beq_self_eq_true, ↓reduceIte]
        exact hpl j hj1 (by omega) k hk1 hk2
      · exact hrec.2 i (by omega) (by omega) j hj1 hj2 k hk1 hk2

private theorem sort2_eq_min_max (a b : Nat) : sort2 a b = (min a b, max a b) := by
  unfold sort2
  by_cases h : a ≤ b
  · simp [h, Nat.min_eq_left h, Nat.max_eq_right h]
  · have hle : b ≤ a := by omega
    simp [h, Nat.min_eq_right hle, Nat.max_eq_left hle]

theorem sort3_ordered (a b c : Nat) (ha : a < 16) (hb : b < 16) (hc : c < 16) :
    let (x, y, z) := sort3 a b c
    x ≤ y ∧ y ≤ z ∧ z < 16 := by
  unfold sort3
  simp only [sort2_eq_min_max]
  omega

theorem getG3Entry_sound (g3C : Vec16 (Vec16 (Vec16 Nat))) (b : BaseBlocks34)
    (hC : ∀ x < 16, ∀ y, x ≤ y → y < 16 → ∀ z, y ≤ z → z < 16 →
      (((g3C.get x).get y).get z : Int) - (G3_BIAS_NAT : Int) = g3SortedFormula b x y z)
    (bIdx i j : Nat) (hb : bIdx < 16) (hi : i < 16) (hj : j < 16) :
    (getG3Entry g3C bIdx i j : Int) - (G3_BIAS_NAT : Int) = b.getG3 bIdx i j := by
  unfold getG3Entry BaseBlocks34.getG3
  rw [sort3Nat_eq]
  have hord := sort3_ordered bIdx i j hb hi hj
  rcases h : sort3 bIdx i j with ⟨x, ⟨y, z⟩⟩
  rw [h] at hord
  exact hC x (by omega) y hord.1 (by omega) z hord.2.1 hord.2.2

/-- Canonical unbiased `s4` formula for already-sorted `w ≤ x ≤ y ≤ z`. -/
def s4SortedFormula (b : BaseBlocks34) (w x y z : Nat) : Int :=
  let v0 := (((b.s4Tri.get x).get y).get z).getNat w
  let v1 := if x != w then v0 + (((b.s4Tri.get w).get y).get z).getNat x else v0
  let v2 := if y != x then v1 + (((b.s4Tri.get w).get x).get z).getNat y else v1
  let v3 := if z != y then v2 + (((b.s4Tri.get w).get x).get y).getNat z else v2
  let v4 := if w == x && x != y then v3 + ((b.s4Out2.get y).get z).getNat w else v3
  let v5 := if x == y && w != x && y != z then v4 + ((b.s4Out2.get w).get z).getNat x else v4
  let v6 := if y == z && x != y then v5 + ((b.s4Out2.get w).get x).getNat y else v5
  let v7 := if w == x && x == y && y != z then v6 + (b.s4Out3.get z).getNat w else v6
  let v8 := if w != x && x == y && y == z then v7 + (b.s4Out3.get w).getNat x else v7
  if w == x && x == y && y == z then v8 + b.s4Out4.getNat w else v8

theorem buildS4CanonLoopZ_sound (bu : BaseUnpacked) (b : BaseBlocks34)
    (hs4Tri : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ k, j ≤ k → k < 16 → ∀ r < 16,
      ((((bu.s4Tri.get i).get j).get k).get r : Int) - PB_BIAS_INT = (((b.s4Tri.get i).get j).get k).getNat r)
    (hs4O2 : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ r < 16,
      (((bu.s4Out2.get i).get j).get r : Int) - PB_BIAS_INT = ((b.s4Out2.get i).get j).getNat r)
    (hs4O3 : ∀ i < 16, ∀ r < 16, ((bu.s4Out3.get i).get r : Int) - PB_BIAS_INT = (b.s4Out3.get i).getNat r)
    (hs4O4 : ∀ r < 16, (bu.s4Out4.get r : Int) - PB_BIAS_INT = b.s4Out4.getNat r)
    (w x y : Nat) (hw : w < 16) (hx : x < 16) (hy : y < 16) (hwx : w ≤ x) (hxy : x ≤ y) :
    ∀ (rem z : Nat) (acc : Vec16 Nat),
      y ≤ z → z + rem ≤ 16 →
      let out := buildS4CanonLoopZ bu w x y ((bu.s4Tri.get x).get y) ((bu.s4Tri.get w).get y)
        ((bu.s4Tri.get w).get x) (bu.s4Out2.get y) (bu.s4Out2.get w) (((bu.s4Tri.get w).get x).get y) rem z acc
      (∀ k < 16, k < z → out.get k = acc.get k) ∧
      (∀ k, z ≤ k → k < z + rem → (out.get k : Int) - (S4_BIAS_NAT : Int) = s4SortedFormula b w x y k) := by
  intro rem
  induction rem with
  | zero => intro z acc _ _; exact ⟨fun _ _ _ => rfl, fun _ h1 h2 => by omega⟩
  | succ r ih =>
    intro z acc hyz hle
    have hz : z < 16 := by omega
    dsimp only [buildS4CanonLoopZ]
    refine ⟨?_, ?_⟩
    · intro k hk hlt
      rw [(ih (z + 1) _ (by omega) (by omega)).1 k hk (by omega), vec16_get_set _ z k _ hz hk]
      have hne : (z == k) = false := by
        cases hc : (z == k) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
      simp [hne]
    · intro k hk1 hk2
      by_cases hkz : k = z
      · subst hkz
        rw [(ih (k + 1) _ (by omega) (by omega)).1 k hz (by omega), vec16_get_set _ k k _ hz hz]
        simp only [beq_self_eq_true, ↓reduceIte]
        have hv0 := hs4Tri x hx y hxy hy k hyz hz w hw
        have hv1 := hs4Tri w hw y (by omega) hy k hyz hz x hx
        have hv2 := hs4Tri w hw x hwx hx k (by omega) hz y hy
        have hv3 := hs4Tri w hw x hwx hx y hxy hy k hz
        have ho2yz := hs4O2 y hy k hyz hz w hw
        have ho2wz := hs4O2 w hw k (by omega) hz x hx
        have ho2wx := hs4O2 w hw x hwx hx y hy
        have ho3zw := hs4O3 k hz w hw
        have ho3wx := hs4O3 w hw x hx
        have ho4w := hs4O4 w hw
        have hbias : (S4_BIAS_NAT : Int) = 4 * PB_BIAS_INT := by
          unfold S4_BIAS_NAT PB_BIAS_INT; simp only [Int.natCast_mul, Int.ofNat_eq_natCast]; omega
        rw [hbias]
        unfold s4SortedFormula
        have hneq_b : ∀ a c : Nat, a ≠ c → Nat.beq a c = false := fun a c h => by
          cases hc : Nat.beq a c with | false => rfl | true => exact absurd ((nat_beq_iff _ _).mp hc) h
        have hbne_t : ∀ a c : Nat, a ≠ c → (a != c) = true := fun a c h => by
          cases hc : (a != c) with | true => rfl | false => simp [bne] at hc; exact absurd hc h
        by_cases h1 : w = x
        · subst h1
          have hb1 : Nat.beq w w = true := (nat_beq_iff _ _).mpr rfl
          by_cases h2 : w = y
          · subst h2
            by_cases h3 : w = k
            · subst h3
              simp only [hb1, beq_self_eq_true, bne_self_eq_false, Bool.false_eq_true,
                Bool.and_self, Bool.and_false, Bool.false_and, ↓reduceIte, Int.natCast_add, Int.natCast_mul]
              unfold PB_BIAS_INT at hv0 ho4w ⊢; simp only [Int.ofNat_eq_natCast] at hv0 ho4w ⊢; omega
            · have hb3 := hneq_b w k h3
              have hne3 := hbne_t k w (fun h => h3 h.symm)
              have hne3' := hbne_t w k h3
              simp only [hb1, hb3, hne3, hne3', beq_self_eq_true, bne_self_eq_false,
                show (w == k) = false from hb3, Bool.false_eq_true, Bool.and_true, Bool.and_false,
                Bool.true_and, Bool.false_and, ↓reduceIte, Int.natCast_add]
              unfold PB_BIAS_INT at hv0 hv3 ho3zw ⊢; simp only [Int.ofNat_eq_natCast] at hv0 hv3 ho3zw ⊢; omega
          · have hb2 := hneq_b w y h2
            have hne2 := hbne_t y w (fun h => h2 h.symm)
            have hne2' := hbne_t w y h2
            by_cases h3 : y = k
            · subst h3
              have hb3 : Nat.beq y y = true := (nat_beq_iff _ _).mpr rfl
              simp only [hb1, hb2, hb3, hne2, hne2', beq_self_eq_true, bne_self_eq_false,
                show (w == y) = false from hb2, Bool.false_eq_true, Bool.and_true, Bool.and_false,
                Bool.true_and, Bool.false_and, ↓reduceIte, Int.natCast_add]
              omega
            · have hb3 := hneq_b y k h3
              have hne3 := hbne_t k y (fun h => h3 h.symm)
              simp only [hb1, hb2, hb3, hne2, hne2', hne3, beq_self_eq_true, bne_self_eq_false,
                show (w == y) = false from hb2, show (y == k) = false from hb3,
                Bool.false_eq_true, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and,
                ↓reduceIte, Int.natCast_add]
              omega
        · have hb1 := hneq_b w x h1
          have hne1 := hbne_t x w (fun h => h1 h.symm)
          have hne1' := hbne_t w x h1
          by_cases h2 : x = y
          · subst h2
            have hb2 : Nat.beq x x = true := (nat_beq_iff _ _).mpr rfl
            by_cases h3 : x = k
            · subst h3
              simp only [hb1, hb2, hne1, hne1', beq_self_eq_true, bne_self_eq_false,
                show (w == x) = false from hb1, Bool.false_eq_true, Bool.and_true, Bool.and_false,
                Bool.true_and, Bool.false_and, ↓reduceIte, Int.natCast_add]
              unfold PB_BIAS_INT at hv0 hv1 ho3wx ⊢; simp only [Int.ofNat_eq_natCast] at hv0 hv1 ho3wx ⊢; omega
            · have hb3 := hneq_b x k h3
              have hne3 := hbne_t k x (fun h => h3 h.symm)
              have hne3' := hbne_t x k h3
              simp only [hb1, hb2, hb3, hne1, hne1', hne3, hne3', beq_self_eq_true, bne_self_eq_false,
                show (w == x) = false from hb1, show (x == k) = false from hb3,
                Bool.false_eq_true, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and,
                ↓reduceIte, Int.natCast_add]
              omega
          · have hb2 := hneq_b x y h2
            have hne2 := hbne_t y x (fun h => h2 h.symm)
            have hne2' := hbne_t x y h2
            by_cases h3 : y = k
            · subst h3
              have hb3 : Nat.beq y y = true := (nat_beq_iff _ _).mpr rfl
              simp only [hb1, hb2, hb3, hne1, hne2, hne2', beq_self_eq_true, bne_self_eq_false,
                show (w == x) = false from hb1, show (x == y) = false from hb2,
                Bool.false_eq_true, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and,
                ↓reduceIte, Int.natCast_add]
              omega
            · have hb3 := hneq_b y k h3
              have hne3 := hbne_t k y (fun h => h3 h.symm)
              simp only [hb1, hb2, hb3, hne1, hne2, hne3, beq_self_eq_true, bne_self_eq_false,
                show (w == x) = false from hb1, show (x == y) = false from hb2,
                show (y == k) = false from hb3, Bool.false_eq_true, Bool.and_true, Bool.and_false,
                Bool.true_and, Bool.false_and, ↓reduceIte, Int.natCast_add]
              omega
      · exact (ih (z + 1) _ (by omega) (by omega)).2 k (by omega) (by omega)

theorem buildS4CanonLoopY_sound (bu : BaseUnpacked) (b : BaseBlocks34)
    (hs4Tri : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ k, j ≤ k → k < 16 → ∀ r < 16,
      ((((bu.s4Tri.get i).get j).get k).get r : Int) - PB_BIAS_INT = (((b.s4Tri.get i).get j).get k).getNat r)
    (hs4O2 : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ r < 16,
      (((bu.s4Out2.get i).get j).get r : Int) - PB_BIAS_INT = ((b.s4Out2.get i).get j).getNat r)
    (hs4O3 : ∀ i < 16, ∀ r < 16, ((bu.s4Out3.get i).get r : Int) - PB_BIAS_INT = (b.s4Out3.get i).getNat r)
    (hs4O4 : ∀ r < 16, (bu.s4Out4.get r : Int) - PB_BIAS_INT = b.s4Out4.getNat r)
    (w x : Nat) (hw : w < 16) (hx : x < 16) (hwx : w ≤ x) :
    ∀ (rem y : Nat) (acc : Vec16 (Vec16 Nat)),
      x ≤ y → y + rem ≤ 16 →
      let out := buildS4CanonLoopY bu w x (bu.s4Tri.get x) (bu.s4Tri.get w) ((bu.s4Tri.get w).get x) (bu.s4Out2.get w) rem y acc
      (∀ j < 16, j < y → out.get j = acc.get j) ∧
      (∀ j, y ≤ j → j < y + rem → ∀ k, j ≤ k → k < 16 →
        ((out.get j).get k : Int) - (S4_BIAS_NAT : Int) = s4SortedFormula b w x j k) := by
  intro rem
  induction rem with
  | zero => intro y acc _ _; exact ⟨fun _ _ _ => rfl, fun _ h1 h2 => by omega⟩
  | succ r ih =>
    intro y acc hxy hle
    have hy : y < 16 := by omega
    let rZ := buildS4CanonLoopZ bu w x y ((bu.s4Tri.get x).get y) ((bu.s4Tri.get w).get y)
      ((bu.s4Tri.get w).get x) (bu.s4Out2.get y) (bu.s4Out2.get w) (((bu.s4Tri.get w).get x).get y)
      (16 - y) y (Vec16.replicate 0)
    have hrZ := (buildS4CanonLoopZ_sound bu b hs4Tri hs4O2 hs4O3 hs4O4 w x y hw hx hy hwx hxy (16 - y) y (Vec16.replicate 0) (Nat.le_refl _) (by omega)).2
    have hrec := ih (y + 1) (acc.set y rZ) (by omega) (by omega)
    dsimp only [buildS4CanonLoopY]
    refine ⟨?_, ?_⟩
    · intro j hj hlt
      rw [hrec.1 j hj (by omega), vec16_get_set _ y j rZ hy hj]
      have hne : (y == j) = false := by
        cases hc : (y == j) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
      simp [hne]
    · intro j hj1 hj2 k hk1 hk2
      by_cases hjy : j = y
      · subst hjy
        rw [hrec.1 j hy (by omega), vec16_get_set _ j j rZ hy hy]
        simp only [beq_self_eq_true, ↓reduceIte]
        exact hrZ k hk1 (by omega)
      · exact hrec.2 j (by omega) (by omega) k hk1 hk2

theorem buildS4CanonLoopX_sound (bu : BaseUnpacked) (b : BaseBlocks34)
    (hs4Tri : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ k, j ≤ k → k < 16 → ∀ r < 16,
      ((((bu.s4Tri.get i).get j).get k).get r : Int) - PB_BIAS_INT = (((b.s4Tri.get i).get j).get k).getNat r)
    (hs4O2 : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ r < 16,
      (((bu.s4Out2.get i).get j).get r : Int) - PB_BIAS_INT = ((b.s4Out2.get i).get j).getNat r)
    (hs4O3 : ∀ i < 16, ∀ r < 16, ((bu.s4Out3.get i).get r : Int) - PB_BIAS_INT = (b.s4Out3.get i).getNat r)
    (hs4O4 : ∀ r < 16, (bu.s4Out4.get r : Int) - PB_BIAS_INT = b.s4Out4.getNat r)
    (w : Nat) (hw : w < 16) :
    ∀ (rem x : Nat) (acc : Vec16 (Vec16 (Vec16 Nat))),
      w ≤ x → x + rem ≤ 16 →
      let out := buildS4CanonLoopX bu w (bu.s4Tri.get w) (bu.s4Out2.get w) rem x acc
      (∀ i < 16, i < x → out.get i = acc.get i) ∧
      (∀ i, x ≤ i → i < x + rem → ∀ j, i ≤ j → j < 16 → ∀ k, j ≤ k → k < 16 →
        (((out.get i).get j).get k : Int) - (S4_BIAS_NAT : Int) = s4SortedFormula b w i j k) := by
  intro rem
  induction rem with
  | zero => intro x acc _ _; exact ⟨fun _ _ _ => rfl, fun _ h1 h2 => by omega⟩
  | succ r ih =>
    intro x acc hwx hle
    have hx : x < 16 := by omega
    let rY := buildS4CanonLoopY bu w x (bu.s4Tri.get x) (bu.s4Tri.get w) ((bu.s4Tri.get w).get x) (bu.s4Out2.get w)
      (16 - x) x (Vec16.replicate (Vec16.replicate 0))
    have hrY := (buildS4CanonLoopY_sound bu b hs4Tri hs4O2 hs4O3 hs4O4 w x hw hx hwx (16 - x) x (Vec16.replicate (Vec16.replicate 0)) (Nat.le_refl _) (by omega)).2
    have hrec := ih (x + 1) (acc.set x rY) (by omega) (by omega)
    dsimp only [buildS4CanonLoopX]
    refine ⟨?_, ?_⟩
    · intro i hi hlt
      rw [hrec.1 i hi (by omega), vec16_get_set _ x i rY hx hi]
      have hne : (x == i) = false := by
        cases hc : (x == i) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
      simp [hne]
    · intro i hi1 hi2 j hj1 hj2 k hk1 hk2
      by_cases hix : i = x
      · subst hix
        rw [hrec.1 i hx (by omega), vec16_get_set _ i i rY hx hx]
        simp only [beq_self_eq_true, ↓reduceIte]
        exact hrY j hj1 (by omega) k hk1 hk2
      · exact hrec.2 i (by omega) (by omega) j hj1 hj2 k hk1 hk2

theorem buildS4CanonLoopW_sound (bu : BaseUnpacked) (b : BaseBlocks34)
    (hs4Tri : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ k, j ≤ k → k < 16 → ∀ r < 16,
      ((((bu.s4Tri.get i).get j).get k).get r : Int) - PB_BIAS_INT = (((b.s4Tri.get i).get j).get k).getNat r)
    (hs4O2 : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ r < 16,
      (((bu.s4Out2.get i).get j).get r : Int) - PB_BIAS_INT = ((b.s4Out2.get i).get j).getNat r)
    (hs4O3 : ∀ i < 16, ∀ r < 16, ((bu.s4Out3.get i).get r : Int) - PB_BIAS_INT = (b.s4Out3.get i).getNat r)
    (hs4O4 : ∀ r < 16, (bu.s4Out4.get r : Int) - PB_BIAS_INT = b.s4Out4.getNat r) :
    ∀ (rem w : Nat) (acc : Vec16 (Vec16 (Vec16 (Vec16 Nat)))),
      w + rem ≤ 16 →
      let out := buildS4CanonLoopW bu rem w acc
      (∀ q < 16, q < w → out.get q = acc.get q) ∧
      (∀ q, w ≤ q → q < w + rem → ∀ i, q ≤ i → i < 16 → ∀ j, i ≤ j → j < 16 → ∀ k, j ≤ k → k < 16 →
        ((((out.get q).get i).get j).get k : Int) - (S4_BIAS_NAT : Int) = s4SortedFormula b q i j k) := by
  intro rem
  induction rem with
  | zero => intro w acc _; exact ⟨fun _ _ _ => rfl, fun _ h1 h2 => by omega⟩
  | succ r ih =>
    intro w acc hle
    have hw : w < 16 := by omega
    let rX := buildS4CanonLoopX bu w (bu.s4Tri.get w) (bu.s4Out2.get w) (16 - w) w
      (Vec16.replicate (Vec16.replicate (Vec16.replicate 0)))
    have hrX := (buildS4CanonLoopX_sound bu b hs4Tri hs4O2 hs4O3 hs4O4 w hw (16 - w) w
      (Vec16.replicate (Vec16.replicate (Vec16.replicate 0))) (Nat.le_refl _) (by omega)).2
    have hrec := ih (w + 1) (acc.set w rX) (by omega)
    dsimp only [buildS4CanonLoopW]
    refine ⟨?_, ?_⟩
    · intro q hq hlt
      rw [hrec.1 q hq (by omega), vec16_get_set _ w q rX hw hq]
      have hne : (w == q) = false := by
        cases hc : (w == q) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
      simp [hne]
    · intro q hq1 hq2 i hi1 hi2 j hj1 hj2 k hk1 hk2
      by_cases hqw : q = w
      · subst hqw
        rw [hrec.1 q hw (by omega), vec16_get_set _ q q rX hw hw]
        simp only [beq_self_eq_true, ↓reduceIte]
        exact hrX i hi1 (by omega) j hj1 hj2 k hk1 hk2
      · exact hrec.2 q (by omega) (by omega) i hi1 hi2 j hj1 hj2 k hk1 hk2

theorem sort4ABLe_comm (a b i j : Nat) : sort4ABLe a b i j = sort4ABLe a b j i := by
  unfold sort4ABLe sort2
  by_cases hij : i ≤ j
  · by_cases hji : j ≤ i
    · have h : i = j := by omega
      subst h; rfl
    · simp [hij, hji]
  · have hji : j ≤ i := by omega
    simp [hij, hji]

theorem insertSorted3_eq_sort4ABLe (a b i j : Nat) (hab : a ≤ b) :
    let (u, v, w) := sort3ABLeNat a b i
    (if w ≤ j then (u, v, w, j)
     else if v ≤ j then (u, v, j, w)
     else if u ≤ j then (u, j, v, w)
     else (j, u, v, w)) = sort4ABLe a b i j := by
  rw [sort3ABLeNat_eq a b i hab]
  unfold sort3 sort4ABLe
  simp only [sort2_eq_min_max]
  by_cases h1 : max (max a b) i ≤ j
  · simp only [h1, ↓reduceIte, Prod.mk.injEq]; omega
  · simp only [h1, ↓reduceIte]
    by_cases h2 : max (min a b) (min (max a b) i) ≤ j
    · simp only [h2, ↓reduceIte, Prod.mk.injEq]; omega
    · simp only [h2, ↓reduceIte]
      by_cases h3 : min (min a b) (min (max a b) i) ≤ j
      · simp only [h3, ↓reduceIte, Prod.mk.injEq]; omega
      · simp only [h3, ↓reduceIte, Prod.mk.injEq]; omega

theorem sort4ABLe_ordered (a b i j : Nat) (ha : a < 16) (hb : b < 16) (hi : i < 16) (hj : j < 16) (hab : a ≤ b) :
    let (w, x, y, z) := sort4ABLe a b i j
    w ≤ x ∧ x ≤ y ∧ y ≤ z ∧ z < 16 := by
  unfold sort4ABLe
  simp only [sort2_eq_min_max]
  omega

theorem getS4Cell4_sound (s4C : Vec16 (Vec16 (Vec16 (Vec16 Nat)))) (b : BaseBlocks34)
    (hC : ∀ w < 16, ∀ x, w ≤ x → x < 16 → ∀ y, x ≤ y → y < 16 → ∀ z, y ≤ z → z < 16 →
      ((((s4C.get w).get x).get y).get z : Int) - (S4_BIAS_NAT : Int) = s4SortedFormula b w x y z)
    (aIdx bIdx i j : Nat) (ha : aIdx < 16) (hb : bIdx < 16) (hi : i < 16) (hj : j < 16) (hab : aIdx ≤ bIdx) :
    let (u, v, w) := sort3ABLeNat aIdx bIdx i
    (getS4Cell4 s4C (s4C.get u) ((s4C.get u).get v) (((s4C.get u).get v).get w) u v w j : Int) -
      (S4_BIAS_NAT : Int) = b.getS4ABLe aIdx bIdx i j := by
  have hins := insertSorted3_eq_sort4ABLe aIdx bIdx i j hab
  have hord := sort4ABLe_ordered aIdx bIdx i j ha hb hi hj hab
  rcases h3 : sort3ABLeNat aIdx bIdx i with ⟨u, ⟨v, w⟩⟩
  rw [h3] at hins
  have hcell_eq :
      getS4Cell4 s4C (s4C.get u) ((s4C.get u).get v) (((s4C.get u).get v).get w) u v w j =
      let (w0, x0, y0, z0) := sort4ABLe aIdx bIdx i j
      (((s4C.get w0).get x0).get y0).get z0 := by
    rw [← hins]
    unfold getS4Cell4
    by_cases hwj : w ≤ j
    · have hb1 : Nat.ble w j = true := (nat_ble_iff w j).mpr hwj
      simp [hb1, hwj]
    · have hb1 : Nat.ble w j = false := by
        cases hc : Nat.ble w j with | false => rfl | true => exact absurd ((nat_ble_iff w j).mp hc) hwj
      by_cases hvj : v ≤ j
      · have hb2 : Nat.ble v j = true := (nat_ble_iff v j).mpr hvj
        simp [hb1, hb2, hwj, hvj]
      · have hb2 : Nat.ble v j = false := by
          cases hc : Nat.ble v j with | false => rfl | true => exact absurd ((nat_ble_iff v j).mp hc) hvj
        by_cases huj : u ≤ j
        · have hb3 : Nat.ble u j = true := (nat_ble_iff u j).mpr huj
          simp [hb1, hb2, hb3, hwj, hvj, huj]
        · have hb3 : Nat.ble u j = false := by
            cases hc : Nat.ble u j with | false => rfl | true => exact absurd ((nat_ble_iff u j).mp hc) huj
          simp [hb1, hb2, hb3, hwj, hvj, huj]
  dsimp only
  rw [hcell_eq]
  unfold BaseBlocks34.getS4ABLe
  rcases h4 : sort4ABLe aIdx bIdx i j with ⟨w0, ⟨x0, ⟨y0, z0⟩⟩⟩
  rw [h4] at hord
  exact hC w0 (by omega) x0 hord.1 (by omega) y0 hord.2.1 (by omega) z0 hord.2.2.1 hord.2.2.2

theorem getS4Cell4_15 (s4C : Vec16 (Vec16 (Vec16 (Vec16 Nat)))) (b : BaseBlocks34)
    (hC : ∀ w < 16, ∀ x, w ≤ x → x < 16 → ∀ y, x ≤ y → y < 16 → ∀ z, y ≤ z → z < 16 →
      ((((s4C.get w).get x).get y).get z : Int) - (S4_BIAS_NAT : Int) = s4SortedFormula b w x y z)
    (aIdx bIdx i : Nat) (ha : aIdx < 16) (hb : bIdx < 16) (hi : i < 16) (hab : aIdx ≤ bIdx) :
    let (u, v, w) := sort3ABLeNat aIdx bIdx i
    ((((s4C.get u).get v).get w).e15 : Int) - (S4_BIAS_NAT : Int) = b.getS4ABLe aIdx bIdx i 15 := by
  have h15 := getS4Cell4_sound s4C b hC aIdx bIdx i 15 ha hb hi (by omega) hab
  have hord := sort3_ordered aIdx bIdx i ha hb hi
  rw [← sort3ABLeNat_eq aIdx bIdx i hab] at hord
  rcases h3 : sort3ABLeNat aIdx bIdx i with ⟨u, ⟨v, w⟩⟩
  rw [h3] at h15 hord
  have hw15 : Nat.ble w 15 = true := (nat_ble_iff w 15).mpr (by omega)
  dsimp only at h15 ⊢
  unfold getS4Cell4 at h15
  simp only [hw15, Vec16.get] at h15
  exact h15

theorem getS4ABLe_comm (b : BaseBlocks34) (aIdx bIdx i j : Nat) :
    b.getS4ABLe aIdx bIdx i j = b.getS4ABLe aIdx bIdx j i := by
  unfold BaseBlocks34.getS4ABLe
  rw [sort4ABLe_comm]

private def s4CellSpec (s4C : Vec16 (Vec16 (Vec16 (Vec16 Nat)))) (aIdx bIdx p q : Nat) : Nat :=
  let (u, v, w) := sort3ABLeNat aIdx bIdx p
  let pl := s4C.get u; let r := pl.get v; let c := r.get w
  if q == 15 then c.e15 else getS4Cell4 s4C pl r c u v w q

private theorem buildS4BlockSym_get (s4C : Vec16 (Vec16 (Vec16 (Vec16 Nat)))) (aIdx bIdx i j : Nat)
    (hi : i < 16) (hj : j < 16) :
    ((buildS4BlockSym s4C aIdx bIdx).get j).get i = s4CellSpec s4C aIdx bIdx (min i j) (max i j) := by
  match j with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 =>
    match i with
    | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl
    | _ + 16 => omega
  | _ + 16 => omega

theorem buildS4BlockSym_sound (s4C : Vec16 (Vec16 (Vec16 (Vec16 Nat)))) (b : BaseBlocks34)
    (hC : ∀ w < 16, ∀ x, w ≤ x → x < 16 → ∀ y, x ≤ y → y < 16 → ∀ z, y ≤ z → z < 16 →
      ((((s4C.get w).get x).get y).get z : Int) - (S4_BIAS_NAT : Int) = s4SortedFormula b w x y z)
    (aIdx bIdx : Nat) (ha : aIdx < 16) (hb : bIdx < 16) (hab : aIdx ≤ bIdx)
    (i j : Nat) (hi : i < 16) (hj : j < 16) :
    (((buildS4BlockSym s4C aIdx bIdx).get j).get i : Int) - (S4_BIAS_NAT : Int) = b.getS4ABLe aIdx bIdx i j := by
  rw [buildS4BlockSym_get s4C aIdx bIdx i j hi hj]
  have hcell : ∀ p q, p < 16 → q < 16 →
      (s4CellSpec s4C aIdx bIdx p q : Int) - (S4_BIAS_NAT : Int) = b.getS4ABLe aIdx bIdx p q := by
    intro p q hp hq
    unfold s4CellSpec
    by_cases hq15 : q = 15
    · subst hq15
      simp only [beq_self_eq_true, ↓reduceIte]
      exact getS4Cell4_15 s4C b hC aIdx bIdx p ha hb hp hab
    · have hne : (q == 15) = false := by
        cases hc : (q == 15) with | false => rfl | true => rw [beq_iff_eq] at hc; exact absurd hc hq15
      simp only [hne, Bool.false_eq_true, ↓reduceIte]
      exact getS4Cell4_sound s4C b hC aIdx bIdx p q ha hb hp hq hab
  by_cases hij : i ≤ j
  · rw [Nat.min_eq_left hij, Nat.max_eq_right hij]
    exact hcell i j hi hj
  · have hji : j ≤ i := by omega
    rw [Nat.min_eq_right hji, Nat.max_eq_left hji, getS4ABLe_comm b aIdx bIdx i j]
    exact hcell j i hj hi

/-! ### 3. `buildSymBaseNat_sound` & `matMulATA16Opt_sym` -/

theorem buildSymBaseNat_sound (k0Num32 : Vec16I) (sym : SymBaseNat)
    (h : buildSymBaseNat k0Num32 = some sym) :
    ∃ base, assembleBaseBlocks34FWHT k0Num32 = some base ∧ SymBaseRel sym base := by
  unfold buildSymBaseNat at h
  cases hasm : assembleBase1PassNat k0Num32 with
  | none => rw [hasm] at h; contradiction
  | some q =>
    rw [hasm] at h
    dsimp only at h
    have ⟨base, hbase_asm, hbase_eq⟩ := assembleBase1PassNat_sound k0Num32 q hasm
    cases hm0ble : Nat.ble q.m0Sh.n PB_BIAS_NAT with
    | false => rw [hm0ble] at h; contradiction
    | true =>
      rw [hm0ble] at h
      have hm0le : q.m0Sh.n ≤ PB_BIAS_NAT := (nat_ble_iff _ _).mp hm0ble
      dsimp only at h
      split at h
      · rename_i gShB m0U qabU g3TriU g3O2U g3O3U s4TriU s4O2U s4O3U s4O4U
                 hgSh hm0 hqab hg3Tri hg3O2 hg3O3 hs4Tri hs4O2 hs4O3 hs4O4
        injection h with h'; subst h'
        refine ⟨base, hbase_asm, ?_⟩
        have hgSh_s := unpack1SwarBiased_sound _ _ hgSh
        have hm0_s := unpack1Vec16_sound _ _ hm0
        have hqab_s := unpack1Vec16_sound _ _ hqab
        have hg3Tri_s := (unpack1MatUpper_sound _ 16 0 _ _ (by omega) hg3Tri).2
        have hg3O2_s := unpack1Vec16_sound _ _ hg3O2
        have hg3O3_s := unpack1SwarBiased_sound _ _ hg3O3
        have hs4Tri_s := (unpack1S4TriUpper_sound _ 16 0 _ _ (by omega) hs4Tri).2
        have hs4O2_s := (unpack1MatUpper_sound _ 16 0 _ _ (by omega) hs4O2).2
        have hs4O3_s := unpack1Vec16_sound _ _ hs4O3
        have hs4O4_s := unpack1SwarBiased_sound _ _ hs4O4
        have hg3Tri_b : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ r < 16,
            (((g3TriU.get i).get j).get r : Int) - PB_BIAS_INT = ((base.g3Tri.get i).get j).getNat r := by
          intro i hi j hij hj r hr
          rw [← hbase_eq]
          simp only [BaseAcc.unpack, BaseAccNat.toBaseAcc, vec16_get_map]
          exact hg3Tri_s i (Nat.zero_le _) hi j hij hj r hr
        have hg3O2_b : ∀ i < 16, ∀ r < 16,
            ((g3O2U.get i).get r : Int) - PB_BIAS_INT = (base.g3Out2.get i).getNat r := by
          intro i hi r hr
          rw [← hbase_eq]
          simp only [BaseAcc.unpack, BaseAccNat.toBaseAcc, vec16_get_map]
          exact hg3O2_s i hi r hr
        have hg3O3_b : ∀ r < 16, (g3O3U.get r : Int) - PB_BIAS_INT = base.g3Out3.getNat r := by
          intro r hr
          rw [← hbase_eq]
          exact hg3O3_s r hr
        have hs4Tri_b : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ k, j ≤ k → k < 16 → ∀ r < 16,
            ((((s4TriU.get i).get j).get k).get r : Int) - PB_BIAS_INT = (((base.s4Tri.get i).get j).get k).getNat r := by
          intro i hi j hij hj k hjk hk r hr
          rw [← hbase_eq]
          simp only [BaseAcc.unpack, BaseAccNat.toBaseAcc, vec16_get_map]
          exact hs4Tri_s i (Nat.zero_le _) hi j hij hj k hjk hk r hr
        have hs4O2_b : ∀ i < 16, ∀ j, i ≤ j → j < 16 → ∀ r < 16,
            (((s4O2U.get i).get j).get r : Int) - PB_BIAS_INT = ((base.s4Out2.get i).get j).getNat r := by
          intro i hi j hij hj r hr
          rw [← hbase_eq]
          simp only [BaseAcc.unpack, BaseAccNat.toBaseAcc, vec16_get_map]
          exact hs4O2_s i (Nat.zero_le _) hi j hij hj r hr
        have hs4O3_b : ∀ i < 16, ∀ r < 16,
            ((s4O3U.get i).get r : Int) - PB_BIAS_INT = (base.s4Out3.get i).getNat r := by
          intro i hi r hr
          rw [← hbase_eq]
          simp only [BaseAcc.unpack, BaseAccNat.toBaseAcc, vec16_get_map]
          exact hs4O3_s i hi r hr
        have hs4O4_b : ∀ r < 16, (s4O4U.get r : Int) - PB_BIAS_INT = base.s4Out4.getNat r := by
          intro r hr
          rw [← hbase_eq]
          exact hs4O4_s r hr
        let bu : BaseUnpacked :=
          { g3Tri := g3TriU, g3Out2 := g3O2U, g3Out3 := g3O3U,
            s4Tri := s4TriU, s4Out2 := s4O2U, s4Out3 := s4O3U, s4Out4 := s4O4U }
        have hg3C := (buildG3CanonLoopX_sound bu base hg3Tri_b hg3O2_b hg3O3_b 16 0
          (Vec16.replicate (Vec16.replicate (Vec16.replicate 0))) (by omega)).2
        have hs4C := (buildS4CanonLoopW_sound bu base hs4Tri_b hs4O2_b hs4O3_b hs4O4_b 16 0
          (Vec16.replicate (Vec16.replicate (Vec16.replicate (Vec16.replicate 0)))) (by omega)).2
        refine { m0Sh := ?_, gSh := ?_, m0 := ?_, qab := ?_, g3 := ?_, s4 := ?_ }
        · rw [← hbase_eq]; simp only [BaseAcc.unpack, BaseAccNat.toBaseAcc]
          unfold PB_BIAS_INT
          have hle : q.m0Sh.n ≤ q.m0Sh.p + PB_BIAS_NAT := by omega
          rw [Int.natCast_sub hle, Int.natCast_add]
          simp only [Int.ofNat_eq_natCast]; omega
        · intro i hi
          rw [← hbase_eq]; simp only [BaseAcc.unpack, BaseAccNat.toBaseAcc]
          exact hgSh_s i hi
        · intro i hi j hj
          rw [symMat16Fast_get m0U i j hi hj, ← hbase_eq]
          unfold BaseBlocks34.getM0
          simp only [BaseAcc.unpack, BaseAccNat.toBaseAcc, vec16_get_map]
          by_cases hle : i ≤ j
          · simp only [hle, decide_true, ↓reduceIte]; exact hm0_s i hi j hj
          · simp only [hle, decide_false, Bool.false_eq_true, ↓reduceIte]; exact hm0_s j hj i hi
        · intro i hi j hj
          rw [symMat16Fast_get qabU i j hi hj, ← hbase_eq]
          unfold BaseBlocks34.getQab
          simp only [BaseAcc.unpack, BaseAccNat.toBaseAcc, vec16_get_map]
          by_cases hle : i ≤ j
          · simp only [hle, decide_true, ↓reduceIte]; exact hqab_s i hi j hj
          · simp only [hle, decide_false, Bool.false_eq_true, ↓reduceIte]; exact hqab_s j hj i hi
        · intro bIdx hb i hi j hj
          exact getG3Entry_sound _ base (fun x hx y hxy hy z hyz hz => hg3C x (Nat.zero_le _) hx y hxy hy z hyz hz) bIdx i j hb hi hj
        · intro aIdx ha bIdx hb hab i hi j hj
          exact buildS4BlockSym_sound _ base (fun w hw x hwx hx y hxy hy z hyz hz => hs4C w (Nat.zero_le _) hw x hwx hx y hxy hy z hyz hz) aIdx bIdx ha hb hab i j hi hj
      · contradiction

/-! ### 4. Master Soundness Theorem (`checkOrbitCertFWHT_of_nat`) -/

/-- **MASTER SOUNDNESS CONTRACT (`fs-qq05`):**
    If the GMP-native pure-`Nat` checker `checkOrbitCertNat cert` returns `true`, then
    the reference `BW16Half2CertKernel.checkOrbitCertFWHT cert` ALSO returns `true`.
    Composes directly with Track 1's `bw16_half2_orbit_cert_sound` with ZERO signature drift! -/
theorem checkOrbitCertFWHT_of_nat (cert : OrbitCert)
    (h : checkOrbitCertNat cert = true) :
    checkOrbitCertFWHT cert = true := by
  unfold checkOrbitCertNat at h
  cases hchk : (checkK0InL5 cert.k0Num32 && Nat.ble (2 * cert.bRBits) 35) with
  | false => rw [hchk] at h; contradiction
  | true =>
    rw [hchk] at h
    dsimp only at h
    have hchk_ref : (checkK0InL5 cert.k0Num32 && decide (2 * cert.bRBits ≤ 35)) = true := by
      simp only [Bool.and_eq_true, Nat.ble_eq] at hchk
      simp only [Bool.and_eq_true, decide_eq_true_eq]
      exact hchk
    split at h
    · rename_i sym sig20 gam20 facetPairs nByRow rAll hsym_opt hsig_opt hgam_opt hfac_opt hn_opt hr_opt
      have ⟨base, hbase_asm, hsymRel⟩ := buildSymBaseNat_sound cert.k0Num32 sym hsym_opt
      have hgam_ref : (if cert.useClip then matMulATA16Opt cert.aGamPacked else some zeroMat16I) = some gam20 := by
        cases hc : cert.useClip <;> simp [hc] at hgam_opt ⊢ <;> exact hgam_opt
      have hgamSym : ∀ i < 16, ∀ j < 16, (gam20.get i).getNat j = (gam20.get j).getNat i := by
        cases hc : cert.useClip
        · simp only [hc] at hgam_opt
          injection hgam_opt with h'; subst h'
          intro i hi j hj
          unfold zeroMat16I zeroVec16I
          rw [vec16_get_replicate, vec16_get_replicate]
          have hz : ∀ k < 16, (⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩ : Vec16I).getNat k = 0 := fun k hk => by
            match k with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
          rw [hz j hj, hz i hi]
        · simp only [hc] at hgam_opt
          exact matMulATA16Opt_sym cert.aGamPacked gam20 hgam_opt
      split at h
      · rename_i sig20B gam20B facetPairsB hsigB hgamB hfacB
        have ⟨hrValid, _⟩ := packAllRCols_valid cert.rColsChunks rAll hr_opt
        let c00Pair : Nat × Nat :=
          match dot16 cert.k0Num32 cert.k0Num32 - 226 with
          | Int.ofNat k => (k, 0)
          | Int.negSucc k => (0, k + 1)
        have hc00 : (c00Pair.1 : Int) - (c00Pair.2 : Int) = dot16 cert.k0Num32 cert.k0Num32 - 226 := by
          unfold c00Pair
          cases dot16 cert.k0Num32 cert.k0Num32 - 226 with
          | ofNat k => simp
          | negSucc k => simp [Int.negSucc_eq]
        have hc00_excl : c00Pair.1 = 0 ∨ c00Pair.2 = 0 := by
          unfold c00Pair
          cases dot16 cert.k0Num32 cert.k0Num32 - 226 with
          | ofNat k => exact Or.inr rfl
          | negSucc k => exact Or.inl rfl
        cases hrows : procOuterRowsNat sym cert.k0Num32 c00Pair.1 c00Pair.2 cert.useClip
            sig20B gam20B facetPairsB nByRow (Nat.pow 2 (35 - 2 * cert.bRBits))
            17 0 rAll (Vec17.replicate (Vec16.replicate 0)) with
        | none =>
          change (procOuterRowsNat sym cert.k0Num32 c00Pair.1 c00Pair.2 cert.useClip
            sig20B gam20B facetPairsB nByRow (Nat.pow 2 (35 - 2 * cert.bRBits))
            17 0 rAll (Vec17.replicate (Vec16.replicate 0))).isSome = true at h
          rw [hrows] at h; contradiction
        | some offVOut =>
          have href := procOuterRowsNat_sound sym base hsymRel cert.k0Num32 c00Pair.1 c00Pair.2
            cert.useClip hc00 hc00_excl sig20 gam20 sig20B gam20B hsigB hgamB hgamSym
            facetPairs facetPairsB hfacB nByRow (Nat.pow 2 (35 - 2 * cert.bRBits))
            17 0 rAll (Vec17.replicate (Vec16.replicate 0)) offVOut (by omega) hrValid hrows
          unfold checkOrbitCertFWHT checkOrbitCertWithBase
          simp only [hbase_asm, hchk_ref, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
            hsig_opt, hgam_ref, hfac_opt, hn_opt, hr_opt, href, Option.isSome_some]
      · contradiction
    · contradiction

end BW16Half2
