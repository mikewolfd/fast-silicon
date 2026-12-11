/-
  BW16Half2NatBridgeBody.lean
  ===========================
  Stage 4 of the pure-`Init` soundness bridge:
  Proves that `procOuterRowsNat` returns the exact same `Option (Vec17 (Vec16 Nat))` as
  `procOuterRows` whenever `SymBaseRel sym base`, `RGroupsValid 0 0 rAll`, and the biased
  matrix/facet conversions succeed.
-/
import BW16Half2NatBridgeKron

namespace BW16Half2

/-! ### 1. Shared `SymBaseRel` Contract & `Vec16`/`Vec17` Extensionality -/

structure SymBaseRel (sym : SymBaseNat) (base : BaseBlocks34) : Prop where
  m0Sh : (sym.m0ShB : Int) - PB_BIAS_INT = base.m0Sh
  gSh  : ∀ i < 16, (sym.gShB.get i : Int) - PB_BIAS_INT = base.gSh.getNat i
  m0   : ∀ i < 16, ∀ j < 16, ((sym.m0Sym.get i).get j : Int) - PB_BIAS_INT = base.getM0 i j
  qab  : ∀ i < 16, ∀ j < 16, ((sym.qabSym.get i).get j : Int) - PB_BIAS_INT = base.getQab i j
  g3   : ∀ bIdx < 16, ∀ i < 16, ∀ j < 16,
           (getG3Entry sym.g3Canon bIdx i j : Int) - (G3_BIAS_NAT : Int) = base.getG3 bIdx i j
  s4   : ∀ aIdx < 16, ∀ bIdx < 16, aIdx ≤ bIdx → ∀ i < 16, ∀ j < 16,
           (((buildS4BlockSym sym.s4Canon aIdx bIdx).get j).get i : Int) - (S4_BIAS_NAT : Int) =
             base.getS4ABLe aIdx bIdx i j

theorem vec16_ext {α : Type} {a b : Vec16 α} (h : ∀ i < 16, a.get i = b.get i) : a = b := by
  cases a; cases b
  have h0 := h 0 (by omega); have h1 := h 1 (by omega); have h2 := h 2 (by omega); have h3 := h 3 (by omega)
  have h4 := h 4 (by omega); have h5 := h 5 (by omega); have h6 := h 6 (by omega); have h7 := h 7 (by omega)
  have h8 := h 8 (by omega); have h9 := h 9 (by omega); have h10 := h 10 (by omega); have h11 := h 11 (by omega)
  have h12 := h 12 (by omega); have h13 := h 13 (by omega); have h14 := h 14 (by omega); have h15 := h 15 (by omega)
  simp only [Vec16.get] at h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15
  simp only [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]

theorem vec16_get_set {α : Type} (v : Vec16 α) (i j : Nat) (x : α) (hi : i < 16) (hj : j < 16) :
    (v.set i x).get j = if i == j then x else v.get j := by
  match i with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 =>
    match j with
    | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl
    | _ + 16 => omega
  | _ + 16 => omega

theorem vec16_get_modify {α : Type} (v : Vec16 α) (i j : Nat) (f : α → α) (hi : i < 16) (hj : j < 16) :
    (v.modify i f).get j = if i == j then f (v.get j) else v.get j := by
  match i with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 =>
    match j with
    | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl
    | _ + 16 => omega
  | _ + 16 => omega

theorem vec16_get_replicate {α : Type} (x : α) (i : Nat) : (Vec16.replicate x).get i = x := by
  match i with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _ + 16 => rfl

theorem vec16_get_map {α β : Type} (f : α → β) (v : Vec16 α) (i : Nat) :
    (v.map f).get i = f (v.get i) := by
  match i with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _ + 16 => rfl

theorem vec16I_getNat_of_vec16Int (v : Vec16 Int) (j : Nat) (hj : j < 16) :
    (vec16IntToVec16I v).getNat j = v.get j := by
  match j with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _ + 16 => omega

/-! ### 2. Pure Biased-`Nat` Cell Lemmas & `checkDiagDomVec16Nat` -/

theorem absDiffNat_eq_of_int_sub_eq {p1 n1 p2 n2 : Nat}
    (h : (p1 : Int) - (n1 : Int) = (p2 : Int) - (n2 : Int)) :
    absDiffNat p1 n1 = absDiffNat p2 n2 := by
  unfold absDiffNat; omega

theorem absDiffNat_mul2_sub_add (a b c e d : Nat) (h : c ≤ b) :
    absDiffNat (a + 2 * (b - c) + e) d = absDiffNat (a + 2 * b + e) (d + 2 * c) := by
  unfold absDiffNat; omega

theorem subNat_eq_of_int_sub_eq {p1 n1 p2 n2 : Nat}
    (h : (p1 : Int) - (n1 : Int) = (p2 : Int) - (n2 : Int)) :
    p1 - n1 = p2 - n2 := by
  omega

theorem cellAbsOff_int_spec (didj shift biasNat : Nat) (h : Int)
    (hasN : Bool) (nBiased qVal sumAB pos neg : Nat)
    (heq : (pos : Int) - (neg : Int) =
      (didj : Int) * (h + if hasN then (nBiased : Int) - (N_BIAS_NAT : Int) else 0) +
      ((SR_NAT * sumAB * shift : Nat) : Int) - (((qVal + biasNat) * shift : Nat) : Int)) :
    absDiffNat pos neg = cellAbsOff didj shift biasNat h hasN nBiased qVal sumAB := by
  unfold cellAbsOff
  cases hasN with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero] at heq ⊢
    cases h with
    | ofNat k =>
      apply absDiffNat_eq_of_int_sub_eq
      rw [heq]; simp only [Int.natCast_add, Int.natCast_mul, Int.ofNat_eq_natCast]; omega
    | negSucc k =>
      apply absDiffNat_eq_of_int_sub_eq
      rw [heq]
      have hmul : (didj : Int) * Int.negSucc k = -(((didj * (k + 1) : Nat) : Int)) := by
        simp [Int.negSucc_eq, Int.mul_neg, Int.natCast_mul, Int.natCast_add]
      rw [hmul]; simp only [Int.natCast_add, Int.natCast_mul]; omega
  | true =>
    simp only [↓reduceIte] at heq ⊢
    cases h with
    | ofNat k =>
      apply absDiffNat_eq_of_int_sub_eq
      rw [heq, Int.mul_add, Int.mul_sub]
      simp only [Int.natCast_add, Int.natCast_mul, Int.ofNat_eq_natCast]; omega
    | negSucc k =>
      apply absDiffNat_eq_of_int_sub_eq
      rw [heq, Int.mul_add, Int.mul_sub]
      have hmul : (didj : Int) * Int.negSucc k = -(((didj * (k + 1) : Nat) : Int)) := by
        simp [Int.negSucc_eq, Int.mul_neg, Int.natCast_mul, Int.natCast_add]
      rw [hmul]; simp only [Int.natCast_add, Int.natCast_mul]; omega

theorem cellPosDiag_int_spec (didj shift biasNat : Nat) (h : Int)
    (qVal sumAB pos neg : Nat)
    (heq : (pos : Int) - (neg : Int) =
      (didj : Int) * h +
      ((SR_NAT * sumAB * shift : Nat) : Int) - (((qVal + biasNat) * shift : Nat) : Int)) :
    pos - neg = cellPosDiag didj shift biasNat h qVal sumAB := by
  unfold cellPosDiag
  cases h with
  | ofNat k =>
    apply subNat_eq_of_int_sub_eq
    rw [heq]; simp only [Int.natCast_add, Int.natCast_mul, Int.ofNat_eq_natCast]; omega
  | negSucc k =>
    apply subNat_eq_of_int_sub_eq
    rw [heq]
    have hmul : (didj : Int) * Int.negSucc k = -(((didj * (k + 1) : Nat) : Int)) := by
      simp [Int.negSucc_eq, Int.mul_neg, Int.natCast_mul, Int.natCast_add]
    rw [hmul]; simp only [Int.natCast_add, Int.natCast_mul]; omega

theorem checkDiagDomVec16Nat_eq (d o : Vec16 Nat) :
    checkDiagDomVec16Nat d o = checkDiagDomVec16 d o := by
  unfold checkDiagDomVec16Nat checkDiagDomVec16
  have h : ∀ a b : Nat, Nat.blt a b = decide (a < b) := by
    intro a b
    by_cases hab : a < b
    · simp [hab, (nat_blt_iff a b).mpr hab]
    · have hbf : Nat.blt a b = false := by
        cases hc : Nat.blt a b with | false => rfl | true => exact absurd ((nat_blt_iff a b).mp hc) hab
      simp [hab, hbf]
  simp only [h]

/-! ### 3. Symmetry of `matMulATA16Opt`, Biased Matrix/Facet Specs, and `unpackNBlockToCols` -/

def Mat16Sym {α : Type} (m : Vec16 (Vec16 α)) : Prop :=
  ∀ i < 16, ∀ j < 16, (m.get i).get j = (m.get j).get i

theorem ata16SetSym_sym (m : Vec16 (Vec16 Int)) (i j : Nat) (v : Int)
    (hi : i < 16) (hj : j < 16) (hm : Mat16Sym m) :
    Mat16Sym (ata16SetSym m i j v) := by
  intro r hr c hc
  unfold ata16SetSym
  by_cases hij : i = j
  · subst hij
    simp only [beq_self_eq_true, ↓reduceIte]
    rw [vec16_get_modify _ i r _ hi hr, vec16_get_modify _ i c _ hi hc]
    by_cases hir : i = r <;> by_cases hic : i = c
    · subst hir; subst hic; simp
    · subst hir
      have hne : (i == c) = false := by
        cases hc' : (i == c) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hic
      simp only [beq_self_eq_true, hne, ↓reduceIte, Bool.false_eq_true]
      rw [vec16_get_set _ i c v hi hc, hne]; simp [hm i hr c hc]
    · subst hic
      have hne : (i == r) = false := by
        cases hr' : (i == r) with | false => rfl | true => exact absurd (beq_iff_eq.mp hr') hir
      simp only [beq_self_eq_true, hne, ↓reduceIte, Bool.false_eq_true]
      rw [vec16_get_set _ i r v hi hr, hne]; simp [hm r hr i hc]
    · have hnr : (i == r) = false := by
        cases hr' : (i == r) with | false => rfl | true => exact absurd (beq_iff_eq.mp hr') hir
      have hnc : (i == c) = false := by
        cases hc' : (i == c) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hic
      simp only [hnr, hnc, Bool.false_eq_true, ↓reduceIte]
      exact hm r hr c hc
  · have hneij : (i == j) = false := by
      cases hc' : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hij
    simp only [hneij, Bool.false_eq_true, ↓reduceIte]
    rw [vec16_get_modify _ j r _ hj hr, vec16_get_modify _ j c _ hj hc]
    by_cases hjr : j = r <;> by_cases hjc : j = c
    · subst hjr; subst hjc
      simp only [beq_self_eq_true, ↓reduceIte]
    · subst hjr
      have hnc : (j == c) = false := by
        cases hc' : (j == c) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hjc
      simp only [beq_self_eq_true, hnc, ↓reduceIte, Bool.false_eq_true]
      rw [vec16_get_set _ i c v hi hc, vec16_get_modify _ i c _ hi hc, vec16_get_modify _ i j _ hi hj]
      by_cases hic : i = c
      · subst hic
        simp only [beq_self_eq_true, ↓reduceIte, vec16_get_set _ j j v hj hj]
      · have hnic : (i == c) = false := by
          cases hc' : (i == c) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hic
        simp only [hnic, hneij, Bool.false_eq_true, ↓reduceIte]
        exact hm j hr c hc
    · subst hjc
      have hnr : (j == r) = false := by
        cases hr' : (j == r) with | false => rfl | true => exact absurd (beq_iff_eq.mp hr') hjr
      simp only [beq_self_eq_true, hnr, ↓reduceIte, Bool.false_eq_true]
      rw [vec16_get_set _ i r v hi hr, vec16_get_modify _ i r _ hi hr, vec16_get_modify _ i j _ hi hj]
      by_cases hir : i = r
      · subst hir
        simp only [beq_self_eq_true, ↓reduceIte, vec16_get_set _ j j v hj hj]
      · have hnir : (i == r) = false := by
          cases hr' : (i == r) with | false => rfl | true => exact absurd (beq_iff_eq.mp hr') hir
        simp only [hnir, hneij, Bool.false_eq_true, ↓reduceIte]
        exact hm r hr j hc
    · have hnr : (j == r) = false := by
        cases hr' : (j == r) with | false => rfl | true => exact absurd (beq_iff_eq.mp hr') hjr
      have hnc : (j == c) = false := by
        cases hc' : (j == c) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hjc
      simp only [hnr, hnc, Bool.false_eq_true, ↓reduceIte]
      rw [vec16_get_modify _ i r _ hi hr, vec16_get_modify _ i c _ hi hc]
      by_cases hir : i = r <;> by_cases hic : i = c
      · subst hir; subst hic; simp
      · subst hir
        have hnic : (i == c) = false := by
          cases hc' : (i == c) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hic
        simp only [beq_self_eq_true, hnic, ↓reduceIte, Bool.false_eq_true]
        rw [vec16_get_set _ j c v hj hc, hnc]; simp [hm i hr c hc]
      · subst hic
        have hnir : (i == r) = false := by
          cases hr' : (i == r) with | false => rfl | true => exact absurd (beq_iff_eq.mp hr') hir
        simp only [beq_self_eq_true, hnir, ↓reduceIte, Bool.false_eq_true]
        rw [vec16_get_set _ j r v hj hr, hnr]; simp [hm r hr i hc]
      · have hnir : (i == r) = false := by
          cases hr' : (i == r) with | false => rfl | true => exact absurd (beq_iff_eq.mp hr') hir
        have hnic : (i == c) = false := by
          cases hc' : (i == c) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hic
        simp only [hnir, hnic, Bool.false_eq_true, ↓reduceIte]
        exact hm r hr c hc

theorem ata16LoopQ_sym (fwd : Vec16 Nat) (csum : Vec16 Int) (p a2 : Nat) (hp : p < 8) :
    ∀ rem q acc, rem + q ≤ 8 → Mat16Sym acc → Mat16Sym (ata16LoopQ fwd csum p a2 rem q acc) := by
  intro rem
  induction rem with
  | zero => intro q acc _ h; exact h
  | succ r ih =>
    intro q acc hle hsym
    unfold ata16LoopQ
    dsimp only
    apply ih (q + 1) _ (by omega)
    split
    · exact ata16SetSym_sym _ _ _ _ (by omega) (by omega)
        (ata16SetSym_sym _ _ _ _ (by omega) (by omega)
          (ata16SetSym_sym _ _ _ _ (by omega) (by omega) hsym))
    · exact ata16SetSym_sym _ _ _ _ (by omega) (by omega)
        (ata16SetSym_sym _ _ _ _ (by omega) (by omega)
          (ata16SetSym_sym _ _ _ _ (by omega) (by omega)
            (ata16SetSym_sym _ _ _ _ (by omega) (by omega) hsym)))

theorem ata16LoopP_sym (fwd rev : Vec16 Nat) (csum : Vec16 Int) :
    ∀ rem p acc, rem + p ≤ 8 → Mat16Sym acc → Mat16Sym (ata16LoopP fwd rev csum rem p acc) := by
  intro rem
  induction rem with
  | zero => intro p acc _ h; exact h
  | succ r ih =>
    intro p acc hle hsym
    unfold ata16LoopP
    exact ih (p + 1) _ (by omega) (ata16LoopQ_sym fwd csum p _ (by omega) (8 - p) p acc (by omega) hsym)

theorem matMulATA16Opt_sym (aColsPacked : List Nat) (m : Vec16 Vec16I)
    (h : matMulATA16Opt aColsPacked = some m) :
    ∀ i < 16, ∀ j < 16, (m.get i).getNat j = (m.get j).getNat i := by
  unfold matMulATA16Opt at h
  cases hu : unpackAColsLoop 16 0 aColsPacked (Vec16.replicate 0) (Vec16.replicate 0) (Vec16.replicate (0 : Int)) with
  | none => simp [hu] at h
  | some tup =>
    simp only [hu, Option.some.injEq] at h
    subst h
    have hzero : Mat16Sym (Vec16.replicate (Vec16.replicate (0 : Int))) := by
      intro i _ j _; simp [vec16_get_replicate]
    have hsym := ata16LoopP_sym tup.1 tup.2.1 tup.2.2 8 0 _ (by omega) hzero
    intro i hi j hj
    rw [vec16_get_map, vec16_get_map, vec16I_getNat_of_vec16Int _ j hj, vec16I_getNat_of_vec16Int _ i hi]
    exact hsym i hi j hj

theorem zeroMat16I_sym : ∀ i < 16, ∀ j < 16, (zeroMat16I.get i).getNat j = (zeroMat16I.get j).getNat i := by
  intro i hi j hj
  unfold zeroMat16I
  rw [vec16_get_replicate, vec16_get_replicate]
  have hz : ∀ k < 16, zeroVec16I.getNat k = 0 := fun k hk => by
    match k with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
  rw [hz j hj, hz i hi]

theorem intToBiasedOpt_sound (bias : Nat) (x : Int) (n : Nat) (h : intToBiasedOpt bias x = some n) :
    (n : Int) - (bias : Int) = x := by
  unfold intToBiasedOpt at h
  cases x with
  | ofNat k =>
    simp only [Option.some.injEq] at h; subst h
    simp only [Int.natCast_add, Int.ofNat_eq_natCast]; omega
  | negSucc k =>
    dsimp only at h
    cases hle : Nat.ble (k + 1) bias with
    | true =>
      rw [hle] at h
      have hle' : k + 1 ≤ bias := (nat_ble_iff _ _).mp hle
      simp only [Option.some.injEq] at h; subst h
      rw [Int.negSucc_eq]; omega
    | false =>
      rw [hle] at h; contradiction

theorem vec16IToBiasedOpt_sound (bias : Nat) (v : Vec16I) (vb : Vec16 Nat)
    (h : vec16IToBiasedOpt bias v = some vb) :
    ∀ j < 16, (vb.get j : Int) - (bias : Int) = v.getNat j := by
  unfold vec16IToBiasedOpt at h
  split at h
  · rename_i d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15
             h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15
    injection h with h'; subst h'
    intro j hj
    match j with
    | 0 => exact intToBiasedOpt_sound bias _ _ h0   | 1 => exact intToBiasedOpt_sound bias _ _ h1
    | 2 => exact intToBiasedOpt_sound bias _ _ h2   | 3 => exact intToBiasedOpt_sound bias _ _ h3
    | 4 => exact intToBiasedOpt_sound bias _ _ h4   | 5 => exact intToBiasedOpt_sound bias _ _ h5
    | 6 => exact intToBiasedOpt_sound bias _ _ h6   | 7 => exact intToBiasedOpt_sound bias _ _ h7
    | 8 => exact intToBiasedOpt_sound bias _ _ h8   | 9 => exact intToBiasedOpt_sound bias _ _ h9
    | 10 => exact intToBiasedOpt_sound bias _ _ h10 | 11 => exact intToBiasedOpt_sound bias _ _ h11
    | 12 => exact intToBiasedOpt_sound bias _ _ h12 | 13 => exact intToBiasedOpt_sound bias _ _ h13
    | 14 => exact intToBiasedOpt_sound bias _ _ h14 | 15 => exact intToBiasedOpt_sound bias _ _ h15
    | _ + 16 => omega
  · simp at h

theorem mat16IToBiasedOpt_sound (bias : Nat) (m : Vec16 Vec16I) (mb : Vec16 (Vec16 Nat))
    (h : mat16IToBiasedOpt bias m = some mb) :
    ∀ i < 16, ∀ j < 16, ((mb.get i).get j : Int) - (bias : Int) = (m.get i).getNat j := by
  unfold mat16IToBiasedOpt at h
  split at h
  · rename_i r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12 r13 r14 r15
             h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15
    injection h with h'; subst h'
    intro i hi j hj
    match i with
    | 0 => exact vec16IToBiasedOpt_sound bias _ _ h0 j hj   | 1 => exact vec16IToBiasedOpt_sound bias _ _ h1 j hj
    | 2 => exact vec16IToBiasedOpt_sound bias _ _ h2 j hj   | 3 => exact vec16IToBiasedOpt_sound bias _ _ h3 j hj
    | 4 => exact vec16IToBiasedOpt_sound bias _ _ h4 j hj   | 5 => exact vec16IToBiasedOpt_sound bias _ _ h5 j hj
    | 6 => exact vec16IToBiasedOpt_sound bias _ _ h6 j hj   | 7 => exact vec16IToBiasedOpt_sound bias _ _ h7 j hj
    | 8 => exact vec16IToBiasedOpt_sound bias _ _ h8 j hj   | 9 => exact vec16IToBiasedOpt_sound bias _ _ h9 j hj
    | 10 => exact vec16IToBiasedOpt_sound bias _ _ h10 j hj | 11 => exact vec16IToBiasedOpt_sound bias _ _ h11 j hj
    | 12 => exact vec16IToBiasedOpt_sound bias _ _ h12 j hj | 13 => exact vec16IToBiasedOpt_sound bias _ _ h13 j hj
    | 14 => exact vec16IToBiasedOpt_sound bias _ _ h14 j hj | 15 => exact vec16IToBiasedOpt_sound bias _ _ h15 j hj
    | _ + 16 => omega
  · simp at h

theorem sumFacetM0PN_sound (i j : Nat) (hi : i < 16) (hj : j < 16) :
    ∀ (fps : List (Vec16I × Vec16 Vec16I)) (fpsB : List (Vec16I × Vec16 (Vec16 Nat))) (p n : Nat) (acc : Int),
      convertFacetsBiased fps = some fpsB →
      ((sumFacetM0PN i j fpsB p n).1 : Int) - ((sumFacetM0PN i j fpsB p n).2 : Int) =
        ((p : Int) - (n : Int)) - (sumFacetM0Entry i j fps acc - acc) := by
  intro fps
  induction fps with
  | nil =>
    intro fpsB p n acc hc
    simp only [convertFacetsBiased, Option.some.injEq] at hc
    subst hc
    simp [sumFacetM0PN, sumFacetM0Entry]
  | cons hd tl ih =>
    intro fpsB p n acc hc
    rcases hd with ⟨w, lam20⟩
    unfold convertFacetsBiased at hc
    cases hm : mat16IToBiasedOpt A_BIAS_NAT lam20 with
    | none => simp [hm] at hc
    | some lamB =>
      cases ht : convertFacetsBiased tl with
      | none => simp [hm, ht] at hc
      | some rest' =>
        simp only [hm, ht, Option.some.injEq] at hc
        subst hc
        unfold sumFacetM0PN sumFacetM0Entry
        have hlam := mat16IToBiasedOpt_sound A_BIAS_NAT lam20 lamB hm i hi j hj
        have hstep := ih rest' (p + 2048 * A_BIAS_NAT) (n + 2048 * (lamB.get i).get j)
          (acc + (lam20.get i).getNat j * 2048) ht
        rw [hstep]
        have hdiff : ((2048 * A_BIAS_NAT : Nat) : Int) - ((2048 * (lamB.get i).get j : Nat) : Int) =
            -((lam20.get i).getNat j * 2048) := by
          rw [← hlam]; simp only [Int.natCast_add, Int.natCast_mul, Int.ofNat_eq_natCast]; omega
        simp only [Int.natCast_add, Int.natCast_mul, Int.ofNat_eq_natCast]; omega

theorem sumFacetColPN_sound (aIdx bIdx i j : Nat) (hi : i < 16) (hj : j < 16) :
    ∀ (fps : List (Vec16I × Vec16 Vec16I)) (fpsB : List (Vec16I × Vec16 (Vec16 Nat))) (p n : Nat) (acc : Int),
      convertFacetsBiased fps = some fpsB →
      ((sumFacetColPN i j (filterBlockFacetsNat aIdx bIdx fpsB) p n).1 : Int) -
      ((sumFacetColPN i j (filterBlockFacetsNat aIdx bIdx fpsB) p n).2 : Int) =
        ((p : Int) - (n : Int)) + (sumFacetEntry i j (filterBlockFacets aIdx bIdx fps) acc - acc) := by
  intro fps
  induction fps with
  | nil =>
    intro fpsB p n acc hc
    simp only [convertFacetsBiased, Option.some.injEq] at hc
    subst hc
    simp [filterBlockFacetsNat, filterBlockFacets, sumFacetColPN, sumFacetEntry]
  | cons hd tl ih =>
    intro fpsB p n acc hc
    rcases hd with ⟨w, lam20⟩
    unfold convertFacetsBiased at hc
    cases hm : mat16IToBiasedOpt A_BIAS_NAT lam20 with
    | none => simp [hm] at hc
    | some lamB =>
      cases ht : convertFacetsBiased tl with
      | none => simp [hm, ht] at hc
      | some rest' =>
        simp only [hm, ht, Option.some.injEq] at hc
        subst hc
        unfold filterBlockFacetsNat filterBlockFacets
        have hlam := mat16IToBiasedOpt_sound A_BIAS_NAT lam20 lamB hm i hi j hj
        by_cases hzero : w.getNat aIdx = 0 ∨ w.getNat bIdx = 0
        · have hprod0 : (w.getNat aIdx * w.getNat bIdx) * 32768 = 0 := by
            rcases hzero with h1 | h1 <;> simp [h1]
          have hcond : (w.getNat aIdx == 0 || w.getNat bIdx == 0) = true := by
            rcases hzero with h1 | h1 <;> simp [h1]
          simp only [hprod0, hcond, ↓reduceIte]
          exact ih rest' p n acc ht
        · have hwa : w.getNat aIdx ≠ 0 := fun h => hzero (Or.inl h)
          have hwb : w.getNat bIdx ≠ 0 := fun h => hzero (Or.inr h)
          have hcond : (w.getNat aIdx == 0 || w.getNat bIdx == 0) = false := by
            have hb1 : (w.getNat aIdx == 0) = false := by
              cases h1 : (w.getNat aIdx == 0) with | false => rfl | true => exact absurd (beq_iff_eq.mp h1) hwa
            have hb2 : (w.getNat bIdx == 0) = false := by
              cases h2 : (w.getNat bIdx == 0) with | false => rfl | true => exact absurd (beq_iff_eq.mp h2) hwb
            simp [hb1, hb2]
          simp only [hcond, Bool.false_eq_true, ↓reduceIte]
          have hnz : (w.getNat aIdx * w.getNat bIdx) * 32768 ≠ 0 := by
            intro heq
            have h1 := Int.mul_eq_zero.mp heq
            rcases h1 with h2 | h3
            · rcases Int.mul_eq_zero.mp h2 with h4 | h5
              · exact hwa h4
              · exact hwb h5
            · omega
          cases hcof : (w.getNat aIdx * w.getNat bIdx) * 32768 with
          | ofNat k =>
            cases k with
            | zero => exact absurd hcof hnz
            | succ k' =>
              unfold sumFacetColPN sumFacetEntry
              have hne : Nat.beq (k' + 1) 0 = false := rfl
              simp only [hne]
              rw [ih rest' _ _ (acc + Int.ofNat (k' + 1) * (lam20.get i).getNat j) ht]
              have hterm : (((k' + 1) * (lamB.get i).get j : Nat) : Int) - (((k' + 1) * A_BIAS_NAT : Nat) : Int) =
                  ((k' + 1 : Nat) : Int) * (lam20.get i).getNat j := by
                rw [← hlam, Int.mul_sub]; simp only [Int.natCast_mul]
              simp only [Int.natCast_add, Int.ofNat_eq_natCast] at hterm ⊢; omega
          | negSucc k =>
            unfold sumFacetColPN sumFacetEntry
            have heq0 : Nat.beq 0 0 = true := rfl
            simp only [heq0]
            rw [ih rest' _ _ (acc + Int.negSucc k * (lam20.get i).getNat j) ht]
            have hterm : (((k + 1) * A_BIAS_NAT : Nat) : Int) - (((k + 1) * (lamB.get i).get j : Nat) : Int) =
                Int.negSucc k * (lam20.get i).getNat j := by
              rw [← hlam, Int.negSucc_eq, Int.neg_mul, Int.mul_sub]
              have h1 : (((k + 1) * A_BIAS_NAT : Nat) : Int) = ((k : Int) + 1) * (A_BIAS_NAT : Int) := by
                simp [Int.natCast_mul, Int.natCast_add]
              have h2 : (((k + 1) * (lamB.get i).get j : Nat) : Int) = ((k : Int) + 1) * ((lamB.get i).get j : Int) := by
                simp [Int.natCast_mul, Int.natCast_add]
              omega
            simp only [Int.natCast_add] at ⊢; omega

private theorem unpackNBlockToColsFrom_q0 (u0 u1 u2 u3 u4 u5 u6 u7 : Vec16 Nat)
    (i j : Nat) (hi : i < 16) (hj : j < 4) :
    ((unpackNBlockToColsFrom u0 u1 u2 u3 u4 u5 u6 u7).get j).get i =
      getNBlkEntryBiased ⟨u0, u1, u2, u3, u4, u5, u6, u7⟩ true i j := by
  rw [unpackNBlockToColsFrom.eq_def, getNBlkEntryBiased.eq_def]
  match j with
  | 0 | 1 | 2 | 3 =>
    match i with
    | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 =>
      simp only [Vec16.get.eq_def, Vec8.get.eq_def, triOff16, Bool.not_true, Bool.false_or,
        beq_iff_eq, decide_eq_true_eq]
      simp
    | _ + 16 => omega
  | _ + 4 => omega

private theorem unpackNBlockToColsFrom_q1 (u0 u1 u2 u3 u4 u5 u6 u7 : Vec16 Nat)
    (i j : Nat) (hi : i < 16) (hj1 : 4 ≤ j) (hj2 : j < 8) :
    ((unpackNBlockToColsFrom u0 u1 u2 u3 u4 u5 u6 u7).get j).get i =
      getNBlkEntryBiased ⟨u0, u1, u2, u3, u4, u5, u6, u7⟩ true i j := by
  rw [unpackNBlockToColsFrom.eq_def, getNBlkEntryBiased.eq_def]
  match j with
  | 4 | 5 | 6 | 7 =>
    match i with
    | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 =>
      simp only [Vec16.get.eq_def, Vec8.get.eq_def, triOff16, Bool.not_true, Bool.false_or,
        beq_iff_eq, decide_eq_true_eq]
      simp
    | _ + 16 => omega
  | 0 | 1 | 2 | 3 | _ + 8 => omega

private theorem unpackNBlockToColsFrom_q2 (u0 u1 u2 u3 u4 u5 u6 u7 : Vec16 Nat)
    (i j : Nat) (hi : i < 16) (hj1 : 8 ≤ j) (hj2 : j < 12) :
    ((unpackNBlockToColsFrom u0 u1 u2 u3 u4 u5 u6 u7).get j).get i =
      getNBlkEntryBiased ⟨u0, u1, u2, u3, u4, u5, u6, u7⟩ true i j := by
  rw [unpackNBlockToColsFrom.eq_def, getNBlkEntryBiased.eq_def]
  match j with
  | 8 | 9 | 10 | 11 =>
    match i with
    | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 =>
      simp only [Vec16.get.eq_def, Vec8.get.eq_def, triOff16, Bool.not_true, Bool.false_or,
        beq_iff_eq, decide_eq_true_eq]
      simp
    | _ + 16 => omega
  | 0|1|2|3|4|5|6|7 | _ + 12 => omega

private theorem unpackNBlockToColsFrom_q3 (u0 u1 u2 u3 u4 u5 u6 u7 : Vec16 Nat)
    (i j : Nat) (hi : i < 16) (hj1 : 12 ≤ j) (hj2 : j < 16) :
    ((unpackNBlockToColsFrom u0 u1 u2 u3 u4 u5 u6 u7).get j).get i =
      getNBlkEntryBiased ⟨u0, u1, u2, u3, u4, u5, u6, u7⟩ true i j := by
  rw [unpackNBlockToColsFrom.eq_def, getNBlkEntryBiased.eq_def]
  match j with
  | 12 | 13 | 14 | 15 =>
    match i with
    | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 =>
      simp only [Vec16.get.eq_def, Vec8.get.eq_def, triOff16, Bool.not_true, Bool.false_or,
        beq_iff_eq, decide_eq_true_eq]
      simp
    | _ + 16 => omega
  | 0|1|2|3|4|5|6|7|8|9|10|11 | _ + 16 => omega

theorem unpackNBlockToCols_eq (packed : Nat) (i j : Nat) (hi : i < 16) (hj : j < 16) :
    ((unpackNBlockToCols packed).get j).get i =
      getNBlkEntryBiased (unpackNBlockRaw packed) true i j := by
  unfold unpackNBlockToCols unpackNBlockRaw
  by_cases h4 : j < 4
  · exact unpackNBlockToColsFrom_q0 _ _ _ _ _ _ _ _ i j hi h4
  · by_cases h8 : j < 8
    · exact unpackNBlockToColsFrom_q1 _ _ _ _ _ _ _ _ i j hi (by omega) h8
    · by_cases h12 : j < 12
      · exact unpackNBlockToColsFrom_q2 _ _ _ _ _ _ _ _ i j hi (by omega) h12
      · exact unpackNBlockToColsFrom_q3 _ _ _ _ _ _ _ _ i j hi (by omega) hj

/-! ### 4. Decoupled Matrix-Sum Specifications for Off-Diagonal & Diagonal Block Loops -/

def rowSum16 (e : Nat → Nat → Nat) (i : Nat) : Nat := sumNat 16 (fun j => e i j)
def colSum16 (e : Nat → Nat → Nat) (j : Nat) : Nat := sumNat 16 (fun i => e i j)

theorem procOffBlockLoopQ_spec
    (base : BaseBlocks34) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (blkFacets : List (Int × Vec16 Vec16I)) (hasN : Bool) (nBlk : Vec8 (Vec16 Nat))
    (a b : Nat) (qabVal gShB kaClip : Int) (didj shift biasNat sP sQ sh : Nat)
    (rSliceB : Vec16 (Nat × Nat)) (p a2 sumA0 sumA1 : Nat) (e : Nat → Nat → Nat)
    (he : ∀ q < 8,
      let i0 := 2 * p; let i1 := i0 + 1; let j0 := 2 * q; let j1 := j0 + 1
      let (fpB0, sumB0) := rSliceB.get j0; let (fpB1, sumB1) := rSliceB.get j1
      let b2 := fpB0 + fpB1 * sQ; let prod := a2 * b2
      let q0 := (prod % sQ) / sh; let q1 := (prod / sQ) / sh
      let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a b qabVal gShB kaClip
      cellAbsOff didj shift biasNat (evalH i0 j0) hasN (getNBlkEntryBiased nBlk hasN i0 j0) (q0 % BR_MASK) (sumA0 + sumB0) = e i0 j0 ∧
      cellAbsOff didj shift biasNat (evalH i1 j0) hasN (getNBlkEntryBiased nBlk hasN i1 j0) ((q0 / sP) % BR_MASK) (sumA1 + sumB0) = e i1 j0 ∧
      cellAbsOff didj shift biasNat (evalH i0 j1) hasN (getNBlkEntryBiased nBlk hasN i0 j1) (q1 % BR_MASK) (sumA0 + sumB1) = e i0 j1 ∧
      cellAbsOff didj shift biasNat (evalH i1 j1) hasN (getNBlkEntryBiased nBlk hasN i1 j1) ((q1 / sP) % BR_MASK) (sumA1 + sumB1) = e i1 j1) :
    ∀ rem q oa0 oa1 offB, rem + q = 8 →
      let res := procOffBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
        a b qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceB p a2 sumA0 sumA1 rem q oa0 oa1 offB
      res.1 = oa0 + sumNat (2 * rem) (fun k => e (2 * p) (2 * q + k)) ∧
      res.2.1 = oa1 + sumNat (2 * rem) (fun k => e (2 * p + 1) (2 * q + k)) ∧
      (∀ j < 16, res.2.2.get j = offB.get j + if 2 * q ≤ j then e (2 * p) j + e (2 * p + 1) j else 0) := by
  intro rem
  induction rem with
  | zero =>
    intro q oa0 oa1 offB hq
    simp only [procOffBlockLoopQ, Nat.mul_zero, sumNat, Nat.add_zero, true_and]
    intro j hj
    have hnot : ¬ (2 * q ≤ j) := by omega
    simp [hnot]
  | succ r ih =>
    intro q oa0 oa1 offB hq
    unfold procOffBlockLoopQ
    have hq_all := he q (by omega)
    rcases hrb0 : rSliceB.get (2 * q) with ⟨fpB0, sumB0⟩
    rcases hrb1 : rSliceB.get (2 * q + 1) with ⟨fpB1, sumB1⟩
    dsimp only at hq_all ⊢
    rcases hq_all with ⟨h00, h10, h01, h11⟩
    rw [h00, h10, h01, h11]
    have hrec := ih (q + 1) (oa0 + e (2 * p) (2 * q) + e (2 * p) (2 * q + 1))
                            (oa1 + e (2 * p + 1) (2 * q) + e (2 * p + 1) (2 * q + 1))
                            ((offB.modify (2 * q) (· + (e (2 * p) (2 * q) + e (2 * p + 1) (2 * q)))).modify
                              (2 * q + 1) (· + (e (2 * p) (2 * q + 1) + e (2 * p + 1) (2 * q + 1)))) (by omega)
    refine ⟨?_, ?_, ?_⟩
    · rw [hrec.1]
      have hsplit : sumNat (2 * (r + 1)) (fun k => e (2 * p) (2 * q + k)) =
          e (2 * p) (2 * q) + e (2 * p) (2 * q + 1) +
          sumNat (2 * r) (fun k => e (2 * p) (2 * (q + 1) + k)) := by
        rw [show 2 * (r + 1) = 2 + 2 * r by omega, sumNat_split 2 (2 * r)]
        simp only [sumNat, Nat.zero_add, Nat.add_zero]
        congr 1; apply sumNat_congr; intro k _; congr 1; omega
      rw [hsplit]; omega
    · rw [hrec.2.1]
      have hsplit : sumNat (2 * (r + 1)) (fun k => e (2 * p + 1) (2 * q + k)) =
          e (2 * p + 1) (2 * q) + e (2 * p + 1) (2 * q + 1) +
          sumNat (2 * r) (fun k => e (2 * p + 1) (2 * (q + 1) + k)) := by
        rw [show 2 * (r + 1) = 2 + 2 * r by omega, sumNat_split 2 (2 * r)]
        simp only [sumNat, Nat.zero_add, Nat.add_zero]
        congr 1; apply sumNat_congr; intro k _; congr 1; omega
      rw [hsplit]; omega
    · intro j hj
      rw [hrec.2.2 j hj]
      rw [vec16_get_modify _ (2 * q + 1) j _ (by omega) hj,
          vec16_get_modify _ (2 * q) j _ (by omega) hj]
      by_cases hj0 : 2 * q = j
      · subst hj0
        have h1 : (2 * q + 1 == 2 * q) = false := by
          cases hc : (2 * q + 1 == 2 * q) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
        have h2 : ¬ (2 * (q + 1) ≤ 2 * q) := by omega
        simp [h1, h2]
      · by_cases hj1 : 2 * q + 1 = j
        · subst hj1
          have h1 : (2 * q == 2 * q + 1) = false := by
            cases hc : (2 * q == 2 * q + 1) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
          have h2 : ¬ (2 * (q + 1) ≤ 2 * q + 1) := by omega
          have h3 : 2 * q ≤ 2 * q + 1 := by omega
          simp [h1, h2, h3]
        · have h1 : (2 * q == j) = false := by
            cases hc : (2 * q == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hj0
          have h2 : (2 * q + 1 == j) = false := by
            cases hc : (2 * q + 1 == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hj1
          have hiff : (2 * (q + 1) ≤ j) ↔ (2 * q ≤ j) := by omega
          simp [h1, h2, hiff]

theorem procOffBlockLoopP_spec
    (base : BaseBlocks34) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (blkFacets : List (Int × Vec16 Vec16I)) (hasN : Bool) (nBlk : Vec8 (Vec16 Nat))
    (a b : Nat) (qabVal gShB kaClip : Int) (didj shift biasNat sP sQ sh : Nat)
    (rGrpA : Vec16 PackedRCol) (rSliceA rSliceB : Vec16 (Nat × Nat)) (e : Nat → Nat → Nat)
    (he : ∀ p < 8, ∀ q < 8,
      let i0 := 2 * p; let i1 := i0 + 1; let j0 := 2 * q; let j1 := j0 + 1
      let a2 := (rGrpA.get i0).revFull + (rGrpA.get i1).revFull * sP
      let sumA0 := (rSliceA.get i0).2; let sumA1 := (rSliceA.get i1).2
      let (fpB0, sumB0) := rSliceB.get j0; let (fpB1, sumB1) := rSliceB.get j1
      let b2 := fpB0 + fpB1 * sQ; let prod := a2 * b2
      let q0 := (prod % sQ) / sh; let q1 := (prod / sQ) / sh
      let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a b qabVal gShB kaClip
      cellAbsOff didj shift biasNat (evalH i0 j0) hasN (getNBlkEntryBiased nBlk hasN i0 j0) (q0 % BR_MASK) (sumA0 + sumB0) = e i0 j0 ∧
      cellAbsOff didj shift biasNat (evalH i1 j0) hasN (getNBlkEntryBiased nBlk hasN i1 j0) ((q0 / sP) % BR_MASK) (sumA1 + sumB0) = e i1 j0 ∧
      cellAbsOff didj shift biasNat (evalH i0 j1) hasN (getNBlkEntryBiased nBlk hasN i0 j1) (q1 % BR_MASK) (sumA0 + sumB1) = e i0 j1 ∧
      cellAbsOff didj shift biasNat (evalH i1 j1) hasN (getNBlkEntryBiased nBlk hasN i1 j1) ((q1 / sP) % BR_MASK) (sumA1 + sumB1) = e i1 j1) :
    ∀ rem p offA offB, rem + p = 8 →
      let res := procOffBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
        a b qabVal gShB kaClip didj shift biasNat sP sQ sh rGrpA rSliceA rSliceB rem p offA offB
      (∀ i < 16, res.1.get i = offA.get i + if 2 * p ≤ i then rowSum16 e i else 0) ∧
      (∀ j < 16, res.2.get j = offB.get j + sumNat (2 * rem) (fun k => e (2 * p + k) j)) := by
  intro rem
  induction rem with
  | zero =>
    intro p offA offB hp
    simp only [procOffBlockLoopP, sumNat, Nat.add_zero]
    refine ⟨fun i hi => ?_, fun _ _ => trivial⟩
    have hnot : ¬ (2 * p ≤ i) := by omega
    simp [hnot]
  | succ r ih =>
    intro p offA offB hp
    unfold procOffBlockLoopP
    have hq := procOffBlockLoopQ_spec base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
      a b qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceB p
      ((rGrpA.get (2 * p)).revFull + (rGrpA.get (2 * p + 1)).revFull * sP)
      (rSliceA.get (2 * p)).2 (rSliceA.get (2 * p + 1)).2 e (he p (by omega))
      8 0 (offA.get (2 * p)) (offA.get (2 * p + 1)) offB rfl
    let qres := procOffBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
      a b qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceB p
      ((rGrpA.get (2 * p)).revFull + (rGrpA.get (2 * p + 1)).revFull * sP)
      (rSliceA.get (2 * p)).2 (rSliceA.get (2 * p + 1)).2 8 0 (offA.get (2 * p)) (offA.get (2 * p + 1)) offB
    have hrec := ih (p + 1) ((offA.set (2 * p) qres.1).set (2 * p + 1) qres.2.1) qres.2.2 (by omega)
    refine ⟨?_, ?_⟩
    · intro i hi
      rw [hrec.1 i hi, vec16_get_set _ (2 * p + 1) i _ (by omega) hi, vec16_get_set _ (2 * p) i _ (by omega) hi]
      by_cases hi0 : 2 * p = i
      · subst hi0
        have h1 : (2 * p + 1 == 2 * p) = false := by
          cases hc : (2 * p + 1 == 2 * p) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
        have h2 : ¬ (2 * (p + 1) ≤ 2 * p) := by omega
        simp only [h1, h2, beq_self_eq_true, ↓reduceIte, Bool.false_eq_true, Nat.add_zero]
        simpa [rowSum16] using hq.1
      · by_cases hi1 : 2 * p + 1 = i
        · subst hi1
          have h2 : ¬ (2 * (p + 1) ≤ 2 * p + 1) := by omega
          have h3 : 2 * p ≤ 2 * p + 1 := by omega
          simp only [beq_self_eq_true, h2, h3, ↓reduceIte, Nat.add_zero]
          simpa [rowSum16] using hq.2.1
        · have h1 : (2 * p == i) = false := by
            cases hc : (2 * p == i) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hi0
          have h2 : (2 * p + 1 == i) = false := by
            cases hc : (2 * p + 1 == i) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hi1
          have hiff : (2 * (p + 1) ≤ i) ↔ (2 * p ≤ i) := by omega
          simp [h1, h2, hiff]
    · intro j hj
      rw [hrec.2 j hj, hq.2.2 j hj]
      simp only [Nat.mul_zero, Nat.zero_le, ↓reduceIte]
      have hsplit : sumNat (2 * (r + 1)) (fun k => e (2 * p + k) j) =
          e (2 * p) j + e (2 * p + 1) j + sumNat (2 * r) (fun k => e (2 * (p + 1) + k) j) := by
        rw [show 2 * (r + 1) = 2 + 2 * r by omega, sumNat_split 2 (2 * r)]
        simp only [sumNat, Nat.zero_add, Nat.add_zero]
        congr 1; apply sumNat_congr; intro k _; congr 1; omega
      rw [hsplit]; omega

theorem procOffBlockColsLoop_spec
    (evalCol : Nat → Nat → Nat → Vec16 Nat → Vec16 Nat → Nat × Vec16 Nat)
    (rSliceB : Vec16 (Nat × Nat)) (hasN : Bool) (nCols : Vec16 (Vec16 Nat))
    (e : Nat → Nat → Nat)
    (he : ∀ j < 16, ∀ oa : Vec16 Nat,
      let (fp, sb) := rSliceB.get j
      let res := evalCol j fp sb (match hasN with | true => nCols.get j | false => zeroNCol16) oa
      res.1 = colSum16 e j ∧
      ∀ i < 16, res.2.get i = oa.get i + e i j) :
    ∀ rem j offA offB, rem + j = 16 →
      let res := procOffBlockColsLoop evalCol rSliceB hasN nCols rem j offA offB
      (∀ i < 16, res.1.get i = offA.get i + sumNat rem (fun t => e i (j + t))) ∧
      (∀ k < 16, res.2.get k = offB.get k + if j ≤ k then colSum16 e k else 0) := by
  cases hasN
  · intro rem
    induction rem with
    | zero =>
      intro j offA offB hj
      simp only [procOffBlockColsLoop, sumNat, Nat.add_zero]
      refine ⟨fun _ _ => trivial, fun k hk => ?_⟩
      have hnot : ¬ (j ≤ k) := by omega
      simp [hnot]
    | succ r ih =>
      intro j offA offB hj
      unfold procOffBlockColsLoop
      have hs := he j (by omega) offA
      rcases hrj : rSliceB.get j with ⟨fp, sb⟩
      rw [hrj] at hs
      dsimp only at hs ⊢
      have hrec := ih (j + 1) (evalCol j fp sb zeroNCol16 offA).2
        (offB.modify j (· + (evalCol j fp sb zeroNCol16 offA).1)) (by omega)
      refine ⟨?_, ?_⟩
      · intro i hi
        rw [hrec.1 i hi, hs.2 i hi]
        have hsplit : sumNat (r + 1) (fun t => e i (j + t)) = e i j + sumNat r (fun t => e i (j + 1 + t)) := by
          rw [sumNat_succ_zero]; simp only [Nat.add_zero]
          congr 1; apply sumNat_congr; intro t _; congr 1; omega
        rw [hsplit]; omega
      · intro k hk
        rw [hrec.2 k hk, vec16_get_modify _ j k _ (by omega) hk]
        by_cases hjk : j = k
        · subst hjk
          have h1 : ¬ (j + 1 ≤ j) := by omega
          simp only [beq_self_eq_true, h1, Nat.le_refl, ↓reduceIte, Nat.add_zero, hs.1]
        · have hne : (j == k) = false := by
            cases hc : (j == k) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hjk
          have hiff : (j + 1 ≤ k) ↔ (j ≤ k) := by omega
          simp [hne, hiff]
  · intro rem
    induction rem with
    | zero =>
      intro j offA offB hj
      simp only [procOffBlockColsLoop, sumNat, Nat.add_zero]
      refine ⟨fun _ _ => trivial, fun k hk => ?_⟩
      have hnot : ¬ (j ≤ k) := by omega
      simp [hnot]
    | succ r ih =>
      intro j offA offB hj
      unfold procOffBlockColsLoop
      have hs := he j (by omega) offA
      rcases hrj : rSliceB.get j with ⟨fp, sb⟩
      rw [hrj] at hs
      dsimp only at hs ⊢
      have hrec := ih (j + 1) (evalCol j fp sb (nCols.get j) offA).2
        (offB.modify j (· + (evalCol j fp sb (nCols.get j) offA).1)) (by omega)
      refine ⟨?_, ?_⟩
      · intro i hi
        rw [hrec.1 i hi, hs.2 i hi]
        have hsplit : sumNat (r + 1) (fun t => e i (j + t)) = e i j + sumNat r (fun t => e i (j + 1 + t)) := by
          rw [sumNat_succ_zero]; simp only [Nat.add_zero]
          congr 1; apply sumNat_congr; intro t _; congr 1; omega
        rw [hsplit]; omega
      · intro k hk
        rw [hrec.2 k hk, vec16_get_modify _ j k _ (by omega) hk]
        by_cases hjk : j = k
        · subst hjk
          have h1 : ¬ (j + 1 ≤ j) := by omega
          simp only [beq_self_eq_true, h1, Nat.le_refl, ↓reduceIte, Nat.add_zero, hs.1]
        · have hne : (j == k) = false := by
            cases hc : (j == k) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hjk
          have hiff : (j + 1 ≤ k) ↔ (j ≤ k) := by omega
          simp [hne, hiff]

theorem procOffBlockColsGen_spec
    (evalCol : Nat → Nat → Nat → Vec16 Nat → Vec16 Nat → Nat × Vec16 Nat)
    (rSliceB : Vec16 (Nat × Nat)) (hasN : Bool) (nCols : Vec16 (Vec16 Nat))
    (offA offB : Vec16 Nat) (e : Nat → Nat → Nat)
    (he : ∀ j < 16, ∀ oa : Vec16 Nat,
      let (fp, sb) := rSliceB.get j
      let res := evalCol j fp sb (match hasN with | true => nCols.get j | false => zeroNCol16) oa
      res.1 = colSum16 e j ∧
      ∀ i < 16, res.2.get i = oa.get i + e i j) :
    let res := procOffBlockColsGen evalCol rSliceB hasN nCols offA offB
    (∀ i < 16, res.1.get i = offA.get i + rowSum16 e i) ∧
    (∀ j < 16, res.2.get j = offB.get j + colSum16 e j) := by
  have h := procOffBlockColsLoop_spec evalCol rSliceB hasN nCols e he 16 0 offA offB rfl
  refine ⟨fun i hi => by simpa [procOffBlockColsGen, rowSum16] using h.1 i hi,
          fun j hj => by simpa [procOffBlockColsGen] using h.2 j hj⟩

theorem procOffBlockFastNat_sound
    (s4Cols : Vec16 (Vec16 Nat)) (qabB : Nat)
    (srShift shift cOff sP1 sP2 sP4 sP8 sh a16 : Nat)
    (sumA : Vec16 Nat) (rSliceB : Vec16 (Nat × Nat))
    (hasN : Bool) (nCols : Vec16 (Vec16 Nat))
    (offA offB resA resB : Vec16 Nat)
    (h : procOffBlockFastNat s4Cols qabB srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA rSliceB hasN nCols offA offB =
         some (resA, resB)) :
    (∀ j < 16, qabB ≤ (s4Cols.get j).get j + PB_BIAS_NAT) ∧
    (resA, resB) = procOffBlockColsGen
      (fun j fpB sumB nCol oa =>
        let col := s4Cols.get j
        evalCol16OffZeroBranch (col.set j (col.get j + PB_BIAS_NAT - qabB))
          srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA fpB sumB nCol oa)
      rSliceB hasN nCols offA offB := by
  unfold procOffBlockFastNat at h
  cases hd :
    (Nat.ble qabB (s4Cols.e0.e0 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e1.e1 + PB_BIAS_NAT) &&
     Nat.ble qabB (s4Cols.e2.e2 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e3.e3 + PB_BIAS_NAT) &&
     Nat.ble qabB (s4Cols.e4.e4 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e5.e5 + PB_BIAS_NAT) &&
     Nat.ble qabB (s4Cols.e6.e6 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e7.e7 + PB_BIAS_NAT) &&
     Nat.ble qabB (s4Cols.e8.e8 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e9.e9 + PB_BIAS_NAT) &&
     Nat.ble qabB (s4Cols.e10.e10 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e11.e11 + PB_BIAS_NAT) &&
     Nat.ble qabB (s4Cols.e12.e12 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e13.e13 + PB_BIAS_NAT) &&
     Nat.ble qabB (s4Cols.e14.e14 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e15.e15 + PB_BIAS_NAT)) with
  | false => rw [hd] at h; contradiction
  | true =>
    rw [hd] at h
    injection h with h'
    simp only [Bool.and_eq_true, Nat.ble_eq] at hd
    rcases hd with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨d0, d1⟩, d2⟩, d3⟩, d4⟩, d5⟩, d6⟩, d7⟩, d8⟩, d9⟩, d10⟩, d11⟩, d12⟩, d13⟩, d14⟩, d15⟩
    refine ⟨fun j hj => ?_, h'.symm⟩
    match j with
    | 0 => exact d0 | 1 => exact d1 | 2 => exact d2 | 3 => exact d3
    | 4 => exact d4 | 5 => exact d5 | 6 => exact d6 | 7 => exact d7
    | 8 => exact d8 | 9 => exact d9 | 10 => exact d10 | 11 => exact d11
    | 12 => exact d12 | 13 => exact d13 | 14 => exact d14 | 15 => exact d15
    | _ + 16 => omega

/-- Symmetric upper-triangle off-diagonal row sum `∑_{i < k} e i k + ∑_{k < j < 16} e k j`. -/
def diagBlockOffSum (e : Nat → Nat → Nat) (k : Nat) : Nat :=
  sumNat k (fun i => e i k) + sumNat (16 - (k + 1)) (fun t => e k (k + 1 + t))

theorem procDiagBlockLoopQ_spec
    (base : BaseBlocks34) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (blkFacets : List (Int × Vec16 Vec16I))
    (a : Nat) (qabVal gShB kaClip : Int) (didj shift biasNat sP sQ sh : Nat)
    (rSliceA : Vec16 (Nat × Nat)) (p a2 sumA0 sumA1 : Nat) (hp : p < 8) (d : Nat → Nat) (e : Nat → Nat → Nat)
    (hd :
      let i0 := 2 * p; let i1 := i0 + 1
      let (fpB0, sumB0) := rSliceA.get i0; let (fpB1, sumB1) := rSliceA.get i1
      let b2 := fpB0 + fpB1 * sQ; let prod := a2 * b2
      let q0 := (prod % sQ) / sh; let q1 := (prod / sQ) / sh
      let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a a qabVal gShB kaClip
      cellPosDiag didj shift biasNat (evalH i0 i0) (q0 % BR_MASK) (sumA0 + sumB0) = d i0 ∧
      cellPosDiag didj shift biasNat (evalH i1 i1) ((q1 / sP) % BR_MASK) (sumA1 + sumB1) = d i1 ∧
      cellAbsOff didj shift biasNat (evalH i0 i1) false N_BIAS_NAT (q1 % BR_MASK) (sumA0 + sumB1) = e i0 i1)
    (he : ∀ q, p < q → q < 8 →
      let i0 := 2 * p; let i1 := i0 + 1; let j0 := 2 * q; let j1 := j0 + 1
      let (fpB0, sumB0) := rSliceA.get j0; let (fpB1, sumB1) := rSliceA.get j1
      let b2 := fpB0 + fpB1 * sQ; let prod := a2 * b2
      let q0 := (prod % sQ) / sh; let q1 := (prod / sQ) / sh
      let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a a qabVal gShB kaClip
      cellAbsOff didj shift biasNat (evalH i0 j0) false N_BIAS_NAT (q0 % BR_MASK) (sumA0 + sumB0) = e i0 j0 ∧
      cellAbsOff didj shift biasNat (evalH i1 j0) false N_BIAS_NAT ((q0 / sP) % BR_MASK) (sumA1 + sumB0) = e i1 j0 ∧
      cellAbsOff didj shift biasNat (evalH i0 j1) false N_BIAS_NAT (q1 % BR_MASK) (sumA0 + sumB1) = e i0 j1 ∧
      cellAbsOff didj shift biasNat (evalH i1 j1) false N_BIAS_NAT ((q1 / sP) % BR_MASK) (sumA1 + sumB1) = e i1 j1) :
    ∀ rem q diagA oa0 oa1 offA, p ≤ q → rem + q = 8 →
      let res := procDiagBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets
        a qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceA p a2 sumA0 sumA1 rem q diagA oa0 oa1 offA
      (∀ k < 16, res.1.get k = if p == q && (k == 2 * p || k == 2 * p + 1) then d k else diagA.get k) ∧
      res.2.1 = oa0 + (if p == q then e (2 * p) (2 * p + 1) + sumNat (2 * (rem - 1)) (fun t => e (2 * p) (2 * (p + 1) + t))
                       else sumNat (2 * rem) (fun t => e (2 * p) (2 * q + t))) ∧
      res.2.2.1 = oa1 + (if p == q then e (2 * p) (2 * p + 1) + sumNat (2 * (rem - 1)) (fun t => e (2 * p + 1) (2 * (p + 1) + t))
                         else sumNat (2 * rem) (fun t => e (2 * p + 1) (2 * q + t))) ∧
      (∀ k < 16, res.2.2.2.get k = offA.get k +
        if (if p == q then 2 * (p + 1) else 2 * q) ≤ k then e (2 * p) k + e (2 * p + 1) k else 0) := by
  intro rem
  induction rem with
  | zero =>
    intro q diagA oa0 oa1 offA hpq hq
    have hne : (p == q) = false := by
      cases hc : (p == q) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
    simp only [procDiagBlockLoopQ, hne, Bool.false_and, Bool.false_eq_true, ↓reduceIte,
      sumNat, Nat.add_zero]
    refine ⟨fun _ _ => trivial, trivial, trivial, fun k hk => ?_⟩
    have hnot : ¬ (2 * q ≤ k) := by omega
    simp [hnot]
  | succ r ih =>
    intro q diagA oa0 oa1 offA hpq hq
    unfold procDiagBlockLoopQ
    by_cases hpq' : p = q
    · subst hpq'
      have hd' := hd
      rcases hra0 : rSliceA.get (2 * p) with ⟨fpB0, sumB0⟩
      rcases hra1 : rSliceA.get (2 * p + 1) with ⟨fpB1, sumB1⟩
      dsimp only at hd' ⊢
      simp only [beq_self_eq_true, ↓reduceIte]
      rw [hd'.1, hd'.2.1, hd'.2.2]
      have hrec := ih (p + 1) ((diagA.set (2 * p) (d (2 * p))).set (2 * p + 1) (d (2 * p + 1)))
        (oa0 + e (2 * p) (2 * p + 1)) (oa1 + e (2 * p) (2 * p + 1)) offA (by omega) (by omega)
      have hne : (p == p + 1) = false := by
        cases hc : (p == p + 1) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
      simp only [hne, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hrec
      refine ⟨?_, ?_, ?_, ?_⟩
      · intro k hk
        rw [hrec.1 k hk, vec16_get_set _ (2 * p + 1) k _ (by omega) hk, vec16_get_set _ (2 * p) k _ (by omega) hk]
        by_cases hk1 : k = 2 * p + 1
        · subst hk1; simp
        · by_cases hk0 : k = 2 * p
          · subst hk0
            have hne1 : (2 * p + 1 == 2 * p) = false := by
              cases hc : (2 * p + 1 == 2 * p) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
            simp [hne1]
          · have hne0 : (2 * p == k) = false := by
              cases hc : (2 * p == k) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
            have hne1 : (2 * p + 1 == k) = false := by
              cases hc : (2 * p + 1 == k) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
            have hne0' : (k == 2 * p) = false := by
              cases hc : (k == 2 * p) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
            have hne1' : (k == 2 * p + 1) = false := by
              cases hc : (k == 2 * p + 1) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
            simp [hne0, hne1, hne0', hne1']
      · rw [hrec.2.1]; simp only [Nat.add_sub_cancel]; omega
      · rw [hrec.2.2.1]; simp only [Nat.add_sub_cancel]; omega
      · intro k hk; exact hrec.2.2.2 k hk
    · have hne : (p == q) = false := by
        cases hc : (p == q) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hpq'
      have hq_all := he q (by omega) (by omega)
      rcases hra0 : rSliceA.get (2 * q) with ⟨fpB0, sumB0⟩
      rcases hra1 : rSliceA.get (2 * q + 1) with ⟨fpB1, sumB1⟩
      dsimp only at hq_all ⊢
      rcases hq_all with ⟨h00, h10, h01, h11⟩
      simp only [hne, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
      rw [h00, h10, h01, h11]
      have hrec := ih (q + 1) diagA
        (oa0 + e (2 * p) (2 * q) + e (2 * p) (2 * q + 1))
        (oa1 + e (2 * p + 1) (2 * q) + e (2 * p + 1) (2 * q + 1))
        ((offA.modify (2 * q) (· + (e (2 * p) (2 * q) + e (2 * p + 1) (2 * q)))).modify
          (2 * q + 1) (· + (e (2 * p) (2 * q + 1) + e (2 * p + 1) (2 * q + 1)))) (by omega) (by omega)
      have hne' : (p == q + 1) = false := by
        cases hc : (p == q + 1) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
      simp only [hne', Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hrec
      refine ⟨hrec.1, ?_, ?_, ?_⟩
      · rw [hrec.2.1]
        have hsplit : sumNat (2 * (r + 1)) (fun t => e (2 * p) (2 * q + t)) =
            e (2 * p) (2 * q) + e (2 * p) (2 * q + 1) +
            sumNat (2 * r) (fun t => e (2 * p) (2 * (q + 1) + t)) := by
          rw [show 2 * (r + 1) = 2 + 2 * r by omega, sumNat_split 2 (2 * r)]
          simp only [sumNat, Nat.zero_add, Nat.add_zero]
          congr 1; apply sumNat_congr; intro t _; congr 1; omega
        rw [hsplit]; omega
      · rw [hrec.2.2.1]
        have hsplit : sumNat (2 * (r + 1)) (fun t => e (2 * p + 1) (2 * q + t)) =
            e (2 * p + 1) (2 * q) + e (2 * p + 1) (2 * q + 1) +
            sumNat (2 * r) (fun t => e (2 * p + 1) (2 * (q + 1) + t)) := by
          rw [show 2 * (r + 1) = 2 + 2 * r by omega, sumNat_split 2 (2 * r)]
          simp only [sumNat, Nat.zero_add, Nat.add_zero]
          congr 1; apply sumNat_congr; intro t _; congr 1; omega
        rw [hsplit]; omega
      · intro k hk
        rw [hrec.2.2.2 k hk, vec16_get_modify _ (2 * q + 1) k _ (by omega) hk,
            vec16_get_modify _ (2 * q) k _ (by omega) hk]
        by_cases hk0 : 2 * q = k
        · subst hk0
          have h1 : (2 * q + 1 == 2 * q) = false := by
            cases hc : (2 * q + 1 == 2 * q) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
          have h2 : ¬ (2 * (q + 1) ≤ 2 * q) := by omega
          simp [h1, h2]
        · by_cases hk1 : 2 * q + 1 = k
          · subst hk1
            have h1 : (2 * q == 2 * q + 1) = false := by
              cases hc : (2 * q == 2 * q + 1) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
            have h2 : ¬ (2 * (q + 1) ≤ 2 * q + 1) := by omega
            have h3 : 2 * q ≤ 2 * q + 1 := by omega
            simp [h1, h2, h3]
          · have h1 : (2 * q == k) = false := by
              cases hc : (2 * q == k) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hk0
            have h2 : (2 * q + 1 == k) = false := by
              cases hc : (2 * q + 1 == k) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hk1
            have hiff : (2 * (q + 1) ≤ k) ↔ (2 * q ≤ k) := by omega
            simp [h1, h2, hiff]

theorem procDiagBlockLoopP_spec
    (base : BaseBlocks34) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (blkFacets : List (Int × Vec16 Vec16I))
    (a : Nat) (qabVal gShB kaClip : Int) (didj shift biasNat sP sQ sh : Nat)
    (rGrpA : Vec16 PackedRCol) (rSliceA : Vec16 (Nat × Nat))
    (d : Nat → Nat) (e : Nat → Nat → Nat)
    (hd : ∀ p < 8,
      let i0 := 2 * p; let i1 := i0 + 1
      let a2 := (rGrpA.get i0).revFull + (rGrpA.get i1).revFull * sP
      let sumA0 := (rSliceA.get i0).2; let sumA1 := (rSliceA.get i1).2
      let (fpB0, sumB0) := rSliceA.get i0; let (fpB1, sumB1) := rSliceA.get i1
      let b2 := fpB0 + fpB1 * sQ; let prod := a2 * b2
      let q0 := (prod % sQ) / sh; let q1 := (prod / sQ) / sh
      let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a a qabVal gShB kaClip
      cellPosDiag didj shift biasNat (evalH i0 i0) (q0 % BR_MASK) (sumA0 + sumB0) = d i0 ∧
      cellPosDiag didj shift biasNat (evalH i1 i1) ((q1 / sP) % BR_MASK) (sumA1 + sumB1) = d i1 ∧
      cellAbsOff didj shift biasNat (evalH i0 i1) false N_BIAS_NAT (q1 % BR_MASK) (sumA0 + sumB1) = e i0 i1)
    (he : ∀ p < 8, ∀ q, p < q → q < 8 →
      let i0 := 2 * p; let i1 := i0 + 1; let j0 := 2 * q; let j1 := j0 + 1
      let a2 := (rGrpA.get i0).revFull + (rGrpA.get i1).revFull * sP
      let sumA0 := (rSliceA.get i0).2; let sumA1 := (rSliceA.get i1).2
      let (fpB0, sumB0) := rSliceA.get j0; let (fpB1, sumB1) := rSliceA.get j1
      let b2 := fpB0 + fpB1 * sQ; let prod := a2 * b2
      let q0 := (prod % sQ) / sh; let q1 := (prod / sQ) / sh
      let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a a qabVal gShB kaClip
      cellAbsOff didj shift biasNat (evalH i0 j0) false N_BIAS_NAT (q0 % BR_MASK) (sumA0 + sumB0) = e i0 j0 ∧
      cellAbsOff didj shift biasNat (evalH i1 j0) false N_BIAS_NAT ((q0 / sP) % BR_MASK) (sumA1 + sumB0) = e i1 j0 ∧
      cellAbsOff didj shift biasNat (evalH i0 j1) false N_BIAS_NAT (q1 % BR_MASK) (sumA0 + sumB1) = e i0 j1 ∧
      cellAbsOff didj shift biasNat (evalH i1 j1) false N_BIAS_NAT ((q1 / sP) % BR_MASK) (sumA1 + sumB1) = e i1 j1) :
    ∀ rem p diagA offA, rem + p = 8 →
      let res := procDiagBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacets
        a qabVal gShB kaClip didj shift biasNat sP sQ sh rGrpA rSliceA rem p diagA offA
      (∀ k < 16, res.1.get k = if 2 * p ≤ k then d k else diagA.get k) ∧
      (∀ k < 16, res.2.get k = offA.get k +
        if 2 * p ≤ k then sumNat (k - 2 * p) (fun t => e (2 * p + t) k) + sumNat (16 - (k + 1)) (fun t => e k (k + 1 + t))
        else 0) := by
  intro rem
  induction rem with
  | zero =>
    intro p diagA offA hp
    simp only [procDiagBlockLoopP]
    refine ⟨fun k hk => by have : ¬ (2 * p ≤ k) := (by omega); simp [this],
            fun k hk => by have : ¬ (2 * p ≤ k) := (by omega); simp [this]⟩
  | succ r ih =>
    intro p diagA offA hp
    unfold procDiagBlockLoopP
    have hq := procDiagBlockLoopQ_spec base c00Num useClip sig20 gam20 facetPairs blkFacets
      a qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceA p
      ((rGrpA.get (2 * p)).revFull + (rGrpA.get (2 * p + 1)).revFull * sP)
      (rSliceA.get (2 * p)).2 (rSliceA.get (2 * p + 1)).2 (by omega) d e (hd p (by omega)) (he p (by omega))
      (8 - p) p diagA (offA.get (2 * p)) (offA.get (2 * p + 1)) offA (Nat.le_refl p) (by omega)
    let qres := procDiagBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets
      a qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceA p
      ((rGrpA.get (2 * p)).revFull + (rGrpA.get (2 * p + 1)).revFull * sP)
      (rSliceA.get (2 * p)).2 (rSliceA.get (2 * p + 1)).2 (8 - p) p diagA (offA.get (2 * p)) (offA.get (2 * p + 1)) offA
    have hrec := ih (p + 1) qres.1 ((qres.2.2.2.set (2 * p) qres.2.1).set (2 * p + 1) qres.2.2.1) (by omega)
    have hq1 : ∀ k < 16, qres.1.get k = if p == p && (k == 2 * p || k == 2 * p + 1) then d k else diagA.get k := hq.1
    have hq21 : qres.2.1 = offA.get (2 * p) + (if p == p then e (2 * p) (2 * p + 1) + sumNat (2 * (8 - p - 1)) (fun t => e (2 * p) (2 * (p + 1) + t)) else sumNat (2 * (8 - p)) (fun t => e (2 * p) (2 * p + t))) := hq.2.1
    have hq221 : qres.2.2.1 = offA.get (2 * p + 1) + (if p == p then e (2 * p) (2 * p + 1) + sumNat (2 * (8 - p - 1)) (fun t => e (2 * p + 1) (2 * (p + 1) + t)) else sumNat (2 * (8 - p)) (fun t => e (2 * p + 1) (2 * p + t))) := hq.2.2.1
    have hq222 : ∀ k < 16, qres.2.2.2.get k = offA.get k + if (if p == p then 2 * (p + 1) else 2 * p) ≤ k then e (2 * p) k + e (2 * p + 1) k else 0 := hq.2.2.2
    refine ⟨?_, ?_⟩
    · intro k hk
      rw [hrec.1 k hk]
      by_cases hge : 2 * (p + 1) ≤ k
      · have hge' : 2 * p ≤ k := by omega
        simp [hge, hge']
      · simp only [hge, ↓reduceIte, hq1 k hk, beq_self_eq_true, Bool.true_and]
        by_cases hge' : 2 * p ≤ k
        · have hor : (k == 2 * p || k == 2 * p + 1) = true := by
            by_cases hk0 : k = 2 * p
            · simp [hk0]
            · have hk1 : k = 2 * p + 1 := by omega
              simp [hk1]
          simp [hge', hor]
        · have hor : (k == 2 * p || k == 2 * p + 1) = false := by
            have h0 : (k == 2 * p) = false := by
              cases hc : (k == 2 * p) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
            have h1 : (k == 2 * p + 1) = false := by
              cases hc : (k == 2 * p + 1) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
            simp [h0, h1]
          simp [hge', hor]
    · intro k hk
      rw [hrec.2 k hk, vec16_get_set _ (2 * p + 1) k _ (by omega) hk, vec16_get_set _ (2 * p) k _ (by omega) hk]
      by_cases hk0 : k = 2 * p
      · subst hk0
        have h1 : ¬ (2 * (p + 1) ≤ 2 * p) := by omega
        have h2 : (2 * p + 1 == 2 * p) = false := by
          cases hc : (2 * p + 1 == 2 * p) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
        simp only [h1, h2, beq_self_eq_true, Nat.le_refl, ↓reduceIte, Bool.false_eq_true, Nat.add_zero, Nat.sub_self, sumNat, Nat.zero_add]
        have hpp : (p == p) = true := beq_self_eq_true p
        rw [hq21]; simp only [hpp, ↓reduceIte]
        have hsplit : sumNat (16 - (2 * p + 1)) (fun t => e (2 * p) (2 * p + 1 + t)) =
            e (2 * p) (2 * p + 1) + sumNat (2 * (8 - p - 1)) (fun t => e (2 * p) (2 * (p + 1) + t)) := by
          rw [show 16 - (2 * p + 1) = 1 + 2 * (8 - p - 1) by omega, sumNat_split 1 _]
          simp only [sumNat, Nat.zero_add, Nat.add_zero]
          congr 1; apply sumNat_congr; intro t _; congr 1; omega
        rw [hsplit]
      · by_cases hk1 : k = 2 * p + 1
        · subst hk1
          have h1 : ¬ (2 * (p + 1) ≤ 2 * p + 1) := by omega
          have h2 : 2 * p ≤ 2 * p + 1 := by omega
          simp only [h1, h2, beq_self_eq_true, ↓reduceIte, Nat.add_zero]
          have hpp : (p == p) = true := beq_self_eq_true p
          rw [hq221]; simp only [hpp, ↓reduceIte]
          have hsub : 2 * p + 1 - 2 * p = 1 := by omega
          have hlen : 16 - (2 * p + 1 + 1) = 2 * (8 - p - 1) := by omega
          rw [hsub, hlen]
          simp only [sumNat, Nat.zero_add, Nat.add_zero]
          have hc : sumNat (2 * (8 - p - 1)) (fun t => e (2 * p + 1) (2 * (p + 1) + t)) =
              sumNat (2 * (8 - p - 1)) (fun t => e (2 * p + 1) (2 * p + 1 + 1 + t)) := by
            apply sumNat_congr; intro t _; congr 1
          rw [hc]
        · have hne0 : (2 * p == k) = false := by
            cases hc : (2 * p == k) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
          have hne1 : (2 * p + 1 == k) = false := by
            cases hc : (2 * p + 1 == k) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
          simp only [hne0, hne1, Bool.false_eq_true, ↓reduceIte]
          rw [hq222 k hk]; simp only [beq_self_eq_true, ↓reduceIte]
          by_cases hge : 2 * (p + 1) ≤ k
          · have hge' : 2 * p ≤ k := by omega
            simp only [hge, hge', ↓reduceIte]
            have hsplit : sumNat (k - 2 * p) (fun t => e (2 * p + t) k) =
                e (2 * p) k + e (2 * p + 1) k + sumNat (k - 2 * (p + 1)) (fun t => e (2 * (p + 1) + t) k) := by
              rw [show k - 2 * p = 2 + (k - 2 * (p + 1)) by omega, sumNat_split 2 _]
              simp only [sumNat, Nat.zero_add, Nat.add_zero]
              congr 1; apply sumNat_congr; intro t _; congr 1; omega
            rw [hsplit]; omega
          · have hge' : ¬ (2 * p ≤ k) := by omega
            simp [hge, hge']

/-- Generic column-by-column diagonal-block loop spec (`j = 0..15`, inner `i = 0..j-1`),
    matching both `procDiagBlockRow0LoopJ` and `procDiagBlockAGe1LoopJ`! -/
theorem diagLoopI_generic
    (f : Nat → Nat) (j : Nat) (hj : j < 16) :
    ∀ (loopI : Nat → Nat → Nat → Vec16 Nat → Nat × Vec16 Nat),
      (∀ i obJ offA, loopI 0 i obJ offA = (obJ, offA)) →
      (∀ rem i obJ offA, rem + 1 + i = j →
        loopI (rem + 1) i obJ offA = loopI rem (i + 1) (obJ + f i) (offA.modify i (· + f i))) →
      ∀ rem i obJ offA, rem + i = j →
        let res := loopI rem i obJ offA
        res.1 = obJ + sumNat rem (fun t => f (i + t)) ∧
        ∀ k < 16, res.2.get k = offA.get k + if i ≤ k ∧ k < j then f k else 0 := by
  intro loopI h0 hstep rem
  induction rem with
  | zero =>
    intro i obJ offA hi
    rw [h0]
    refine ⟨by simp [sumNat], fun k hk => ?_⟩
    have hnot : ¬ (i ≤ k ∧ k < j) := by omega
    simp [hnot]
  | succ r ih =>
    intro i obJ offA hi
    rw [hstep r i obJ offA hi]
    have hrec := ih (i + 1) (obJ + f i) (offA.modify i (· + f i)) (by omega)
    refine ⟨?_, ?_⟩
    · rw [hrec.1]
      have hsplit : sumNat (r + 1) (fun t => f (i + t)) = f i + sumNat r (fun t => f (i + 1 + t)) := by
        rw [sumNat_succ_zero]; simp only [Nat.add_zero]
        congr 1; apply sumNat_congr; intro t _; congr 1; omega
      rw [hsplit]; omega
    · intro k hk
      rw [hrec.2 k hk, vec16_get_modify _ i k _ (by omega) hk]
      by_cases hik : i = k
      · subst hik
        have hnot : ¬ (i + 1 ≤ i ∧ i < j) := by omega
        have hyes : i ≤ i ∧ i < j := by omega
        simp [hnot, hyes]; omega
      · have hne : (i == k) = false := by
          cases hc : (i == k) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hik
        have hiff : (i + 1 ≤ k ∧ k < j) ↔ (i ≤ k ∧ k < j) := by omega
        simp [hne, hiff]

theorem diagLoopJ_generic
    (d : Nat → Nat) (e : Nat → Nat → Nat)
    (loopJ : Nat → Nat → Vec16 Nat → Vec16 Nat → Vec16 Nat × Vec16 Nat)
    (h0 : ∀ j diagA offA, loopJ 0 j diagA offA = (diagA, offA))
    (hstep : ∀ rem j diagA offA, rem + 1 + j = 16 →
      ∃ offA1 : Vec16 Nat,
        (∀ k < 16, offA1.get k = offA.get k + if k < j then e k j else 0) ∧
        loopJ (rem + 1) j diagA offA =
          loopJ rem (j + 1) (diagA.set j (d j)) (offA1.set j (offA.get j + sumNat j (fun i => e i j)))) :
    ∀ rem j diagA offA, rem + j = 16 →
      let res := loopJ rem j diagA offA
      (∀ k < 16, res.1.get k = if j ≤ k then d k else diagA.get k) ∧
      (∀ k < 16, res.2.get k = offA.get k +
        (if j ≤ k then sumNat k (fun i => e i k) else 0) +
        sumNat (16 - max j (k + 1)) (fun t => e k (max j (k + 1) + t))) := by
  intro rem
  induction rem with
  | zero =>
    intro j diagA offA hj
    rw [h0]
    refine ⟨fun k hk => by have : ¬ (j ≤ k) := (by omega); simp [this], fun k hk => ?_⟩
    have h1 : ¬ (j ≤ k) := by omega
    have h2 : 16 - max j (k + 1) = 0 := by omega
    simp [h1, h2, sumNat]
  | succ r ih =>
    intro j diagA offA hj
    rcases hstep r j diagA offA hj with ⟨offA1, hoff1, hloop⟩
    rw [hloop]
    have hrec := ih (j + 1) (diagA.set j (d j)) (offA1.set j (offA.get j + sumNat j (fun i => e i j))) (by omega)
    refine ⟨?_, ?_⟩
    · intro k hk
      rw [hrec.1 k hk]
      by_cases hjk : j + 1 ≤ k
      · have hjk' : j ≤ k := by omega
        simp [hjk, hjk']
      · simp only [hjk, ↓reduceIte, vec16_get_set _ j k _ (by omega) hk]
        by_cases hjk' : j = k
        · subst hjk'; simp
        · have hne : (j == k) = false := by
            cases hc : (j == k) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hjk'
          have hnot : ¬ (j ≤ k) := by omega
          simp [hne, hnot]
    · intro k hk
      rw [hrec.2 k hk, vec16_get_set _ j k _ (by omega) hk]
      by_cases hkj : k < j
      · have hne : (j == k) = false := by
          cases hc : (j == k) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
        have h1 : ¬ (j + 1 ≤ k) := by omega
        have h2 : ¬ (j ≤ k) := by omega
        have hm1 : max (j + 1) (k + 1) = j + 1 := by omega
        have hm2 : max j (k + 1) = j := by omega
        simp only [hne, h1, h2, hm1, hm2, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, hoff1 k hk, hkj]
        have hsplit : sumNat (16 - j) (fun t => e k (j + t)) =
            e k j + sumNat (16 - (j + 1)) (fun t => e k (j + 1 + t)) := by
          rw [show 16 - j = 1 + (16 - (j + 1)) by omega, sumNat_split 1 _]
          simp only [sumNat, Nat.zero_add, Nat.add_zero]
          congr 1; apply sumNat_congr; intro t _; congr 1; omega
        rw [hsplit]; omega
      · by_cases heq : j = k
        · subst heq
          have h1 : ¬ (j + 1 ≤ j) := by omega
          have hm1 : max (j + 1) (j + 1) = j + 1 := by omega
          have hm2 : max j (j + 1) = j + 1 := by omega
          simp only [beq_self_eq_true, h1, hm1, hm2, Nat.le_refl, ↓reduceIte, Nat.add_zero]
        · have hne : (j == k) = false := by
            cases hc : (j == k) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) heq
          have h1 : j + 1 ≤ k := by omega
          have h2 : j ≤ k := by omega
          have hm1 : max (j + 1) (k + 1) = k + 1 := by omega
          have hm2 : max j (k + 1) = k + 1 := by omega
          simp only [hne, h1, h2, hm1, hm2, hkj, Bool.false_eq_true, ↓reduceIte, hoff1 k hk, Nat.add_zero]

/-! ### 5. Soundness of Diagonal, Off-Diagonal, and Outer Row Sweeps -/

private theorem prod_eta2 {α β} (p : α × β) : p = (p.1, p.2) := by cases p; rfl
private theorem prod_eta3 {α β γ} (p : α × β × γ) : p = (p.1, p.2.1, p.2.2) := by
  rcases p with ⟨a, b, c⟩; rfl
private theorem prod_eta4 {α β γ δ} (p : α × β × γ × δ) : p = (p.1, p.2.1, p.2.2.1, p.2.2.2) := by
  rcases p with ⟨a, b, c, d⟩; rfl

private theorem sum16_vec16_eq (e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 e10 e11 e12 e13 e14 e15 : Nat)
    (f : Nat → Nat) (oa : Vec16 Nat)
    (h0 : e0 = f 0) (h1 : e1 = f 1) (h2 : e2 = f 2) (h3 : e3 = f 3)
    (h4 : e4 = f 4) (h5 : e5 = f 5) (h6 : e6 = f 6) (h7 : e7 = f 7)
    (h8 : e8 = f 8) (h9 : e9 = f 9) (h10 : e10 = f 10) (h11 : e11 = f 11)
    (h12 : e12 = f 12) (h13 : e13 = f 13) (h14 : e14 = f 14) (h15 : e15 = f 15) :
    let sumCol := (((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7))) +
                  (((e8 + e9) + (e10 + e11)) + ((e12 + e13) + (e14 + e15)))
    let res : Nat × Vec16 Nat :=
      (sumCol, ⟨oa.e0 + e0, oa.e1 + e1, oa.e2 + e2, oa.e3 + e3,
                oa.e4 + e4, oa.e5 + e5, oa.e6 + e6, oa.e7 + e7,
                oa.e8 + e8, oa.e9 + e9, oa.e10 + e10, oa.e11 + e11,
                oa.e12 + e12, oa.e13 + e13, oa.e14 + e14, oa.e15 + e15⟩)
    res.1 = sumNat 16 f ∧ ∀ i < 16, res.2.get i = oa.get i + f i := by
  subst h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15
  refine ⟨by rw [sumNat_16]; omega, fun i hi => by
    match i with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega⟩

private theorem procDiagBlockNat_eq
    (sym : SymBaseNat) (base : BaseBlocks34) (hsym : SymBaseRel sym base)
    (k0Num32 : Vec16I) (c00Pos c00Neg : Nat) (useClip : Bool)
    (hc00 : (c00Pos : Int) - (c00Neg : Int) = dot16 k0Num32 k0Num32 - 226)
    (hc00_excl : c00Pos = 0 ∨ c00Neg = 0)
    (sig20 gam20 : Vec16 Vec16I) (sig20B gam20B : Vec16 (Vec16 Nat))
    (hsig : mat16IToBiasedOpt A_BIAS_NAT sig20 = some sig20B)
    (hgam : mat16IToBiasedOpt A_BIAS_NAT gam20 = some gam20B)
    (facetPairs : List (Vec16I × Vec16 Vec16I))
    (facetPairsB : List (Vec16I × Vec16 (Vec16 Nat)))
    (hfac : convertFacetsBiased facetPairs = some facetPairsB)
    (shift a : Nat) (ha : a < 17)
    (grpA : Vec16 PackedRCol) (hgrpA : RGroupValid a a grpA)
    (offV : Vec17 (Vec16 Nat)) :
    let len := 16 * (a + 1)
    let sP1 := Nat.pow 2 (WR_BITS * len)
    let sP2 := sP1 * sP1
    let sP4 := sP2 * sP2
    let sP8 := sP4 * sP4
    let sQ  := Nat.pow 2 (WR_BITS * (3 * len))
    let sh  := Nat.pow 2 (WR_BITS * (len - 1))
    let biasNat := len * SR_NAT * SR_NAT
    let srShift := SR_NAT * shift
    let biasShift := biasNat * shift
    let a16 := buildA16 grpA sP1
    let rSliceA := headGroup grpA
    let sumA : Vec16 Nat := rSliceA.map Prod.snd
    (match Nat.beq a 0 with
     | true =>
       procDiagBlockRow0LoopJ sym c00Pos c00Neg useClip sig20B gam20B facetPairsB
         srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA 16 0
         (Vec16.replicate 0) offV.e0
     | false =>
       let aIdx := a - 1
       let qabDiag := (sym.qabSym.get aIdx).get aIdx
       let s4ColsDiag := buildS4BlockSym sym.s4Canon aIdx aIdx
       let blkFacetsDiag := filterBlockFacetsNat aIdx aIdx facetPairsB
       procDiagBlockAGe1LoopJ s4ColsDiag qabDiag useClip sig20B gam20B blkFacetsDiag
         srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA 16 0
         (Vec16.replicate 0) (offV.get a)) =
    procDiagBlockLoopP base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
      (if a == 0 then [] else filterBlockFacets (a - 1) (a - 1) facetPairs)
      a (if a == 0 then 0 else base.getQab (a - 1) (a - 1)) 0 0
      ((if a == 0 then 8 else 1) * (if a == 0 then 8 else 1))
      shift biasNat sP1 sQ sh grpA rSliceA 8 0 (Vec16.replicate 0) (offV.get a) := by
  intro len sP1 sP2 sP4 sP8 sQ sh biasNat srShift biasShift a16 rSliceA sumA
  have hA_poly : ∀ i < 16, IsRPoly len (grpA.get i).revFull := fun i hi => (hgrpA i hi).1
  have hSliceA_poly : ∀ j < 16, IsRPoly len (rSliceA.get j).1 := rGroupValid_head hgrpA (Nat.le_refl a)
  have hsig_e := mat16IToBiasedOpt_sound A_BIAS_NAT sig20 sig20B hsig
  have hgam_e := mat16IToBiasedOpt_sound A_BIAS_NAT gam20 gam20B hgam
  have hkron := kron16x1_eq_kron2x2 a ha grpA rSliceA hA_poly hSliceA_poly
  cases a with
  | zero =>
    simp only [beq_self_eq_true, ↓reduceIte]
    let evalH := evalBlockH35NoN base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs [] 0 0 0 0 0
    let qFn : Nat → Nat → Nat := fun i j =>
      (extractQ16 (a16 * (rSliceA.get j).1) sh sP1 sP2 sP4 sP8).get i
    let dFn : Nat → Nat := fun j =>
      cellPosDiag 64 shift biasNat (evalH j j) (qFn j j) ((rSliceA.get j).2 + (rSliceA.get j).2)
    let eFn : Nat → Nat → Nat := fun i j =>
      cellAbsOff 64 shift biasNat (evalH i j) false N_BIAS_NAT (qFn i j) ((rSliceA.get i).2 + (rSliceA.get j).2)
    have hcell0 : ∀ i < 16, ∀ j < 16,
        let m0v := (sym.m0Sym.get i).get j
        let sigv := (sig20B.get i).get j
        let (fp, fn) := sumFacetM0PN i j facetPairsB 0 0
        let (cp, cn) :=
          match useClip with
          | false => (0, 0)
          | true =>
            let gamv := (gam20B.get i).get j
            match Nat.beq c00Neg 0 with
            | true => (c00Pos * 32 * A_BIAS_NAT, c00Pos * 32 * gamv)
            | false => (c00Neg * 32 * gamv, c00Neg * 32 * A_BIAS_NAT)
        (i ≠ j →
          let posH := 2 * m0v + 3 * 256 * A_BIAS_NAT + cp + fp
          let negH := 2 * PB_BIAS_NAT + 3 * 256 * sigv + cn + fn
          absDiffNat (((sumA.get i + (rSliceA.get j).2) * srShift) + 64 * posH)
                     (biasShift + qFn i j * shift + 64 * negH) = eFn i j) ∧
        (i = j →
          let posH := 2 * m0v + 3 * 256 * A_BIAS_NAT + cp + fp
          let negH := 2 * sym.m0ShB + 3 * 256 * sigv + cn + fn
          (((sumA.get i + (rSliceA.get j).2) * srShift) + 64 * posH) -
            (biasShift + qFn i j * shift + 64 * negH) = dFn j) := by
      intro i hi j hj
      have hm0 := hsym.m0 i hi j hj
      have hm0s := hsym.m0Sh
      have hs := hsig_e i hi j hj
      have hg := hgam_e i hi j hj
      have hfp := sumFacetM0PN_sound i j hi hj facetPairs facetPairsB 0 0 0 hfac
      simp only [Int.sub_zero, Int.natCast_zero] at hfp
      have hsumA_i : sumA.get i = (rSliceA.get i).2 := vec16_get_map Prod.snd rSliceA i
      have hsr : ((sumA.get i + (rSliceA.get j).2) * srShift : Nat) = SR_NAT * ((rSliceA.get i).2 + (rSliceA.get j).2) * shift := by
        rw [hsumA_i]; unfold srShift; simp only [Nat.mul_assoc, Nat.mul_comm]
      have hqsh : biasShift + qFn i j * shift = (qFn i j + biasNat) * shift := by
        unfold biasShift; rw [Nat.add_mul, Nat.add_comm]
      rcases hfp_p : sumFacetM0PN i j facetPairsB 0 0 with ⟨fp, fn⟩
      rw [hfp_p] at hfp
      dsimp only at hfp ⊢
      have hc2 : ((2 : Nat) : Int) = 2 := rfl
      have hc3 : ((3 : Nat) : Int) = 3 := rfl
      have hc32 : ((32 : Nat) : Int) = 32 := rfl
      have hc64 : ((64 : Nat) : Int) = 64 := rfl
      have hc256 : ((256 : Nat) : Int) = 256 := rfl
      have hpb : PB_BIAS_INT = (PB_BIAS_NAT : Int) := rfl
      rw [hpb] at hm0 hm0s
      cases huc : useClip with
      | false =>
        dsimp only
        refine ⟨fun hne => ?_, fun heq => ?_⟩
        · apply cellAbsOff_int_spec 64 shift biasNat (evalH i j) false N_BIAS_NAT (qFn i j) ((rSliceA.get i).2 + (rSliceA.get j).2)
          rw [hsr, hqsh]
          have hne' : (i == j) = false := by
            cases hc' : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hne
          unfold evalH evalBlockH35NoN
          simp only [huc, beq_self_eq_true, Bool.and_self, ↓reduceIte, hne', Bool.false_eq_true, Int.sub_zero]
          simp only [Int.natCast_add, Int.natCast_mul, hc2, hc3, hc64, hc256]; omega
        · subst heq
          apply cellPosDiag_int_spec 64 shift biasNat (evalH i i) (qFn i i) ((rSliceA.get i).2 + (rSliceA.get i).2)
          rw [hsr, hqsh]
          unfold evalH evalBlockH35NoN
          simp only [huc, beq_self_eq_true, Bool.and_self, ↓reduceIte, Bool.false_eq_true]
          simp only [Int.natCast_add, Int.natCast_mul, hc2, hc3, hc64, hc256]; omega
      | true =>
        cases hc00_excl with
        | inr hn0 =>
          subst hn0
          have hc : dot16 k0Num32 k0Num32 - 226 = (c00Pos : Int) := by omega
          have hmul : (c00Pos : Int) * ((gam20.get i).getNat j) * 32 =
              (c00Pos : Int) * 32 * ((gam20B.get i).get j : Int) - (c00Pos : Int) * 32 * (A_BIAS_NAT : Int) := by
            rw [← hg, Int.mul_sub, Int.sub_mul]; simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
          dsimp only [Nat.beq]
          refine ⟨fun hne => ?_, fun heq => ?_⟩
          · apply cellAbsOff_int_spec 64 shift biasNat (evalH i j) false N_BIAS_NAT (qFn i j) ((rSliceA.get i).2 + (rSliceA.get j).2)
            rw [hsr, hqsh]
            have hne' : (i == j) = false := by
              cases hc' : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hne
            unfold evalH evalBlockH35NoN
            simp only [huc, beq_self_eq_true, Bool.and_self, ↓reduceIte, hne', Bool.false_eq_true, Int.sub_zero, hc, hmul]
            simp only [Int.natCast_add, Int.natCast_mul, hc2, hc3, hc32, hc64, hc256]; omega
          · subst heq
            apply cellPosDiag_int_spec 64 shift biasNat (evalH i i) (qFn i i) ((rSliceA.get i).2 + (rSliceA.get i).2)
            rw [hsr, hqsh]
            unfold evalH evalBlockH35NoN
            simp only [huc, beq_self_eq_true, Bool.and_self, ↓reduceIte, hc, hmul]
            simp only [Int.natCast_add, Int.natCast_mul, hc2, hc3, hc32, hc64, hc256]; omega
        | inl hp0 =>
          subst hp0
          by_cases hn0 : c00Neg = 0
          · subst hn0
            have hc : dot16 k0Num32 k0Num32 - 226 = 0 := by omega
            dsimp only [Nat.beq]
            refine ⟨fun hne => ?_, fun heq => ?_⟩
            · apply cellAbsOff_int_spec 64 shift biasNat (evalH i j) false N_BIAS_NAT (qFn i j) ((rSliceA.get i).2 + (rSliceA.get j).2)
              rw [hsr, hqsh]
              have hne' : (i == j) = false := by
                cases hc' : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hne
              unfold evalH evalBlockH35NoN
              simp only [huc, beq_self_eq_true, Bool.and_self, ↓reduceIte, hne', Bool.false_eq_true, Int.sub_zero, hc, Int.zero_mul]
              simp only [Int.natCast_add, Int.natCast_mul, hc2, hc3, hc32, hc64, hc256]; omega
            · subst heq
              apply cellPosDiag_int_spec 64 shift biasNat (evalH i i) (qFn i i) ((rSliceA.get i).2 + (rSliceA.get i).2)
              rw [hsr, hqsh]
              unfold evalH evalBlockH35NoN
              simp only [huc, beq_self_eq_true, Bool.and_self, ↓reduceIte, hc, Int.zero_mul]
              simp only [Int.natCast_add, Int.natCast_mul, hc2, hc3, hc32, hc64, hc256]; omega
          · have hb : Nat.beq c00Neg 0 = false := by
              cases hc' : Nat.beq c00Neg 0 with | false => rfl | true => exact absurd ((nat_beq_iff _ _).mp hc') hn0
            have hc : dot16 k0Num32 k0Num32 - 226 = -(c00Neg : Int) := by omega
            have hmul : -(c00Neg : Int) * ((gam20.get i).getNat j) * 32 =
                -((c00Neg : Int) * 32 * ((gam20B.get i).get j : Int) - (c00Neg : Int) * 32 * (A_BIAS_NAT : Int)) := by
              rw [← hg, Int.neg_mul, Int.neg_mul, Int.mul_sub, Int.sub_mul]
              simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
            dsimp only
            rw [hb]
            dsimp only
            refine ⟨fun hne => ?_, fun heq => ?_⟩
            · apply cellAbsOff_int_spec 64 shift biasNat (evalH i j) false N_BIAS_NAT (qFn i j) ((rSliceA.get i).2 + (rSliceA.get j).2)
              rw [hsr, hqsh]
              have hne' : (i == j) = false := by
                cases hc' : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hne
              unfold evalH evalBlockH35NoN
              simp only [huc, beq_self_eq_true, Bool.and_self, ↓reduceIte, hne', Bool.false_eq_true, Int.sub_zero, hc, hmul]
              simp only [Int.natCast_add, Int.natCast_mul, hc2, hc3, hc32, hc64, hc256]; omega
            · subst heq
              apply cellPosDiag_int_spec 64 shift biasNat (evalH i i) (qFn i i) ((rSliceA.get i).2 + (rSliceA.get i).2)
              rw [hsr, hqsh]
              unfold evalH evalBlockH35NoN
              simp only [huc, beq_self_eq_true, Bool.and_self, ↓reduceIte, hc, hmul]
              simp only [Int.natCast_add, Int.natCast_mul, hc2, hc3, hc32, hc64, hc256]; omega
    have hJ := diagLoopJ_generic dFn eFn
      (procDiagBlockRow0LoopJ sym c00Pos c00Neg useClip sig20B gam20B facetPairsB
        srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA)
      (fun _ _ _ => rfl)
      (fun rem j diagA offA hj => by
        have hI := diagLoopI_generic (fun i => eFn i j) j (by omega)
          (procDiagBlockRow0LoopI sym c00Pos c00Neg useClip sig20B gam20B facetPairsB
            srShift shift biasShift sumA j (rSliceA.get j).2 (extractQ16 (a16 * (rSliceA.get j).1) sh sP1 sP2 sP4 sP8))
          (fun _ _ _ => rfl)
          (fun remI i obJ oa hri => by
            conv => lhs; unfold procDiagBlockRow0LoopI
            have hc := (hcell0 i (by omega) j (by omega)).1 (by omega)
            exact congrArg (fun v => procDiagBlockRow0LoopI sym c00Pos c00Neg useClip sig20B gam20B facetPairsB
              srShift shift biasShift sumA j (rSliceA.get j).2 (extractQ16 (a16 * (rSliceA.get j).1) sh sP1 sP2 sP4 sP8)
              remI (i + 1) (obJ + v) (oa.modify i (· + v))) hc)
          j 0 (offA.get j) offA (by omega)
        have hdj := (hcell0 j (by omega) j (by omega)).2 rfl
        let resI := procDiagBlockRow0LoopI sym c00Pos c00Neg useClip sig20B gam20B facetPairsB
          srShift shift biasShift sumA j (rSliceA.get j).2 (extractQ16 (a16 * (rSliceA.get j).1) sh sP1 sP2 sP4 sP8)
          j 0 (offA.get j) offA
        have hres1 : resI.1 = offA.get j + sumNat j (fun i => eFn i j) := by simpa using hI.1
        refine ⟨resI.2, fun k hk => ?_, ?_⟩
        · simpa using hI.2 k hk
        · conv => lhs; unfold procDiagBlockRow0LoopJ
          exact (congrArg (fun d => procDiagBlockRow0LoopJ sym c00Pos c00Neg useClip sig20B gam20B facetPairsB
            srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA rem (j + 1)
            (diagA.set j d) (resI.2.set j resI.1)) hdj).trans
            (congrArg (fun s => procDiagBlockRow0LoopJ sym c00Pos c00Neg useClip sig20B gam20B facetPairsB
            srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA rem (j + 1)
            (diagA.set j (dFn j)) (resI.2.set j s)) hres1))
      16 0 (Vec16.replicate 0) offV.e0 rfl
    have hP := procDiagBlockLoopP_spec base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs []
      0 0 0 0 64 shift biasNat sP1 sQ sh grpA rSliceA dFn eFn
      (fun p hp => by
        have ⟨hq0, _, hq2, hq3⟩ := hkron p hp p hp
        refine ⟨congrArg (fun q => cellPosDiag 64 shift biasNat (evalH (2*p) (2*p)) q ((rSliceA.get (2*p)).2 + (rSliceA.get (2*p)).2)) hq0.symm,
                congrArg (fun q => cellPosDiag 64 shift biasNat (evalH (2*p+1) (2*p+1)) q ((rSliceA.get (2*p+1)).2 + (rSliceA.get (2*p+1)).2)) hq3.symm,
                congrArg (fun q => cellAbsOff 64 shift biasNat (evalH (2*p) (2*p+1)) false N_BIAS_NAT q ((rSliceA.get (2*p)).2 + (rSliceA.get (2*p+1)).2)) hq2.symm⟩)
      (fun p hp q hpq hq8 => by
        have ⟨hq0, hq1, hq2, hq3⟩ := hkron p hp q hq8
        refine ⟨congrArg (fun x => cellAbsOff 64 shift biasNat (evalH (2*p) (2*q)) false N_BIAS_NAT x ((rSliceA.get (2*p)).2 + (rSliceA.get (2*q)).2)) hq0.symm,
                congrArg (fun x => cellAbsOff 64 shift biasNat (evalH (2*p+1) (2*q)) false N_BIAS_NAT x ((rSliceA.get (2*p+1)).2 + (rSliceA.get (2*q)).2)) hq1.symm,
                congrArg (fun x => cellAbsOff 64 shift biasNat (evalH (2*p) (2*q+1)) false N_BIAS_NAT x ((rSliceA.get (2*p)).2 + (rSliceA.get (2*q+1)).2)) hq2.symm,
                congrArg (fun x => cellAbsOff 64 shift biasNat (evalH (2*p+1) (2*q+1)) false N_BIAS_NAT x ((rSliceA.get (2*p+1)).2 + (rSliceA.get (2*q+1)).2)) hq3.symm⟩)
      8 0 (Vec16.replicate 0) (offV.get 0) rfl
    apply Prod.ext
    · apply vec16_ext; intro k hk
      rw [hJ.1 k hk, hP.1 k hk]
    · apply vec16_ext; intro k hk
      rw [hJ.2 k hk, hP.2 k hk]
      simp only [Nat.mul_zero, Nat.zero_le, ↓reduceIte, Nat.sub_zero, Nat.zero_add, Nat.max_eq_right (Nat.zero_le _), Nat.add_assoc]
      rfl
  | succ aIdx =>
    have hne0 : Nat.beq (aIdx + 1) 0 = false := rfl
    have hne0' : ((aIdx + 1) == 0) = false := rfl
    simp only [hne0, hne0', Bool.false_eq_true, ↓reduceIte, Nat.add_sub_cancel, Nat.one_mul]
    let evalH := evalBlockH35NoN base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
      (filterBlockFacets aIdx aIdx facetPairs) (aIdx + 1) (aIdx + 1) (base.getQab aIdx aIdx) 0 0
    let qFn : Nat → Nat → Nat := fun i j =>
      (extractQ16 (a16 * (rSliceA.get j).1) sh sP1 sP2 sP4 sP8).get i
    let dFn : Nat → Nat := fun j =>
      cellPosDiag 1 shift biasNat (evalH j j) (qFn j j) ((rSliceA.get j).2 + (rSliceA.get j).2)
    let eFn : Nat → Nat → Nat := fun i j =>
      cellAbsOff 1 shift biasNat (evalH i j) false N_BIAS_NAT (qFn i j) ((rSliceA.get i).2 + (rSliceA.get j).2)
    have haIdx : aIdx < 16 := by omega
    have hqabDiag := hsym.qab aIdx haIdx aIdx haIdx
    have hcellA : ∀ i < 16, ∀ j < 16,
        let s4v := ((buildS4BlockSym sym.s4Canon aIdx aIdx).get j).get i
        let sigv := (sig20B.get i).get j
        let (gp, gn) := match useClip with | true => (32768 * A_BIAS_NAT, 32768 * (gam20B.get i).get j) | false => (0, 0)
        let (fp, fn) := sumFacetColPN i j (filterBlockFacetsNat aIdx aIdx facetPairsB) 0 0
        (i ≠ j →
          absDiffNat ((sumA.get i + (rSliceA.get j).2) * srShift + 2 * s4v + 32768 * sigv + gp + fp)
                     (biasShift + qFn i j * shift + 2 * S4_BIAS_NAT + 32768 * A_BIAS_NAT + gn + fn) = eFn i j) ∧
        (i = j →
          ((sumA.get i + (rSliceA.get j).2) * srShift + 2 * s4v + 2 * PB_BIAS_NAT + 32768 * sigv + gp + fp) -
            (biasShift + qFn i j * shift + 2 * S4_BIAS_NAT + 2 * (sym.qabSym.get aIdx).get aIdx + 32768 * A_BIAS_NAT + gn + fn) = dFn j) := by
      intro i hi j hj
      have hs4 := hsym.s4 aIdx haIdx aIdx haIdx (Nat.le_refl aIdx) i hi j hj
      have hs := hsig_e i hi j hj
      have hg := hgam_e i hi j hj
      have hfp := sumFacetColPN_sound aIdx aIdx i j hi hj facetPairs facetPairsB 0 0 0 hfac
      simp only [Int.sub_zero, Int.natCast_zero] at hfp
      have hsumA_i : sumA.get i = (rSliceA.get i).2 := vec16_get_map Prod.snd rSliceA i
      have hsr : ((sumA.get i + (rSliceA.get j).2) * srShift : Nat) = SR_NAT * ((rSliceA.get i).2 + (rSliceA.get j).2) * shift := by
        rw [hsumA_i]; unfold srShift; simp only [Nat.mul_assoc, Nat.mul_comm]
      have hqsh : biasShift + qFn i j * shift = (qFn i j + biasNat) * shift := by
        unfold biasShift; rw [Nat.add_mul, Nat.add_comm]
      rcases hfp_p : sumFacetColPN i j (filterBlockFacetsNat aIdx aIdx facetPairsB) 0 0 with ⟨fp, fn⟩
      rw [hfp_p] at hfp
      dsimp only at hfp ⊢
      have hc2 : ((2 : Nat) : Int) = 2 := rfl
      have hc32768 : ((32768 : Nat) : Int) = 32768 := rfl
      have hpb : PB_BIAS_INT = (PB_BIAS_NAT : Int) := rfl
      rw [hpb] at hqabDiag
      cases huc : useClip with
      | false =>
        dsimp only
        refine ⟨fun hne => ?_, fun heq => ?_⟩
        · apply cellAbsOff_int_spec 1 shift biasNat (evalH i j) false N_BIAS_NAT (qFn i j) ((rSliceA.get i).2 + (rSliceA.get j).2)
          rw [hsr, hqsh]
          have hne' : (i == j) = false := by
            cases hc' : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hne
          unfold evalH evalBlockH35NoN
          simp only [huc, hne0', Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.add_sub_cancel,
            beq_self_eq_true, hne', Int.sub_zero]
          simp only [Int.natCast_add, Int.natCast_mul, hc2, hc32768]; omega
        · subst heq
          apply cellPosDiag_int_spec 1 shift biasNat (evalH i i) (qFn i i) ((rSliceA.get i).2 + (rSliceA.get i).2)
          rw [hsr, hqsh]
          unfold evalH evalBlockH35NoN
          simp only [huc, hne0', Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.add_sub_cancel,
            beq_self_eq_true]
          simp only [Int.natCast_add, Int.natCast_mul, hc2, hc32768]; omega
      | true =>
        dsimp only
        refine ⟨fun hne => ?_, fun heq => ?_⟩
        · apply cellAbsOff_int_spec 1 shift biasNat (evalH i j) false N_BIAS_NAT (qFn i j) ((rSliceA.get i).2 + (rSliceA.get j).2)
          rw [hsr, hqsh]
          have hne' : (i == j) = false := by
            cases hc' : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc') hne
          unfold evalH evalBlockH35NoN
          simp only [huc, hne0', Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.add_sub_cancel,
            beq_self_eq_true, hne', Int.sub_zero]
          simp only [Int.natCast_add, Int.natCast_mul, hc2, hc32768]; omega
        · subst heq
          apply cellPosDiag_int_spec 1 shift biasNat (evalH i i) (qFn i i) ((rSliceA.get i).2 + (rSliceA.get i).2)
          rw [hsr, hqsh]
          unfold evalH evalBlockH35NoN
          simp only [huc, hne0', Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.add_sub_cancel,
            beq_self_eq_true]
          simp only [Int.natCast_add, Int.natCast_mul, hc2, hc32768]; omega
    have hJ := diagLoopJ_generic dFn eFn
      (procDiagBlockAGe1LoopJ (buildS4BlockSym sym.s4Canon aIdx aIdx) ((sym.qabSym.get aIdx).get aIdx)
        useClip sig20B gam20B (filterBlockFacetsNat aIdx aIdx facetPairsB)
        srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA)
      (fun _ _ _ => rfl)
      (fun rem j diagA offA hj => by
        have hI := diagLoopI_generic (fun i => eFn i j) j (by omega)
          (procDiagBlockAGe1LoopI ((buildS4BlockSym sym.s4Canon aIdx aIdx).get j)
            useClip sig20B gam20B (filterBlockFacetsNat aIdx aIdx facetPairsB)
            srShift shift biasShift sumA j (rSliceA.get j).2 (extractQ16 (a16 * (rSliceA.get j).1) sh sP1 sP2 sP4 sP8))
          (fun _ _ _ => rfl)
          (fun remI i obJ oa hri => by
            conv => lhs; unfold procDiagBlockAGe1LoopI
            have hc := (hcellA i (by omega) j (by omega)).1 (by omega)
            exact congrArg (fun v => procDiagBlockAGe1LoopI ((buildS4BlockSym sym.s4Canon aIdx aIdx).get j)
              useClip sig20B gam20B (filterBlockFacetsNat aIdx aIdx facetPairsB)
              srShift shift biasShift sumA j (rSliceA.get j).2 (extractQ16 (a16 * (rSliceA.get j).1) sh sP1 sP2 sP4 sP8)
              remI (i + 1) (obJ + v) (oa.modify i (· + v))) hc)
          j 0 (offA.get j) offA (by omega)
        have hdj := (hcellA j (by omega) j (by omega)).2 rfl
        let resI := procDiagBlockAGe1LoopI ((buildS4BlockSym sym.s4Canon aIdx aIdx).get j)
          useClip sig20B gam20B (filterBlockFacetsNat aIdx aIdx facetPairsB)
          srShift shift biasShift sumA j (rSliceA.get j).2 (extractQ16 (a16 * (rSliceA.get j).1) sh sP1 sP2 sP4 sP8)
          j 0 (offA.get j) offA
        have hres1 : resI.1 = offA.get j + sumNat j (fun i => eFn i j) := by simpa using hI.1
        refine ⟨resI.2, fun k hk => ?_, ?_⟩
        · simpa using hI.2 k hk
        · conv => lhs; unfold procDiagBlockAGe1LoopJ
          exact (congrArg (fun d => procDiagBlockAGe1LoopJ (buildS4BlockSym sym.s4Canon aIdx aIdx) ((sym.qabSym.get aIdx).get aIdx)
            useClip sig20B gam20B (filterBlockFacetsNat aIdx aIdx facetPairsB)
            srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA rem (j + 1)
            (diagA.set j d) (resI.2.set j resI.1)) hdj).trans
            (congrArg (fun s => procDiagBlockAGe1LoopJ (buildS4BlockSym sym.s4Canon aIdx aIdx) ((sym.qabSym.get aIdx).get aIdx)
            useClip sig20B gam20B (filterBlockFacetsNat aIdx aIdx facetPairsB)
            srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA rem (j + 1)
            (diagA.set j (dFn j)) (resI.2.set j s)) hres1))
      16 0 (Vec16.replicate 0) (offV.get (aIdx + 1)) rfl
    have hP := procDiagBlockLoopP_spec base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
      (filterBlockFacets aIdx aIdx facetPairs) (aIdx + 1) (base.getQab aIdx aIdx) 0 0 1
      shift biasNat sP1 sQ sh grpA rSliceA dFn eFn
      (fun p hp => by
        have ⟨hq0, _, hq2, hq3⟩ := hkron p hp p hp
        refine ⟨congrArg (fun q => cellPosDiag 1 shift biasNat (evalH (2*p) (2*p)) q ((rSliceA.get (2*p)).2 + (rSliceA.get (2*p)).2)) hq0.symm,
                congrArg (fun q => cellPosDiag 1 shift biasNat (evalH (2*p+1) (2*p+1)) q ((rSliceA.get (2*p+1)).2 + (rSliceA.get (2*p+1)).2)) hq3.symm,
                congrArg (fun q => cellAbsOff 1 shift biasNat (evalH (2*p) (2*p+1)) false N_BIAS_NAT q ((rSliceA.get (2*p)).2 + (rSliceA.get (2*p+1)).2)) hq2.symm⟩)
      (fun p hp q hpq hq8 => by
        have ⟨hq0, hq1, hq2, hq3⟩ := hkron p hp q hq8
        refine ⟨congrArg (fun x => cellAbsOff 1 shift biasNat (evalH (2*p) (2*q)) false N_BIAS_NAT x ((rSliceA.get (2*p)).2 + (rSliceA.get (2*q)).2)) hq0.symm,
                congrArg (fun x => cellAbsOff 1 shift biasNat (evalH (2*p+1) (2*q)) false N_BIAS_NAT x ((rSliceA.get (2*p+1)).2 + (rSliceA.get (2*q)).2)) hq1.symm,
                congrArg (fun x => cellAbsOff 1 shift biasNat (evalH (2*p) (2*q+1)) false N_BIAS_NAT x ((rSliceA.get (2*p)).2 + (rSliceA.get (2*q+1)).2)) hq2.symm,
                congrArg (fun x => cellAbsOff 1 shift biasNat (evalH (2*p+1) (2*q+1)) false N_BIAS_NAT x ((rSliceA.get (2*p+1)).2 + (rSliceA.get (2*q+1)).2)) hq3.symm⟩)
      8 0 (Vec16.replicate 0) (offV.get (aIdx + 1)) rfl
    apply Prod.ext
    · apply vec16_ext; intro k hk
      rw [hJ.1 k hk, hP.1 k hk]
    · apply vec16_ext; intro k hk
      rw [hJ.2 k hk, hP.2 k hk]
      simp only [Nat.mul_zero, Nat.zero_le, ↓reduceIte, Nat.sub_zero, Nat.zero_add, Nat.max_eq_right (Nat.zero_le _), Nat.add_assoc]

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

private theorem evalCol16OffZeroBranch_spec
    (s4ColAdj : Vec16 Nat) (srShift shift cOff sP1 sP2 sP4 sP8 sh a16 : Nat)
    (sumA : Vec16 Nat) (fpB sumB : Nat) (nCol offA : Vec16 Nat) (f : Nat → Nat)
    (hc : ∀ i < 16,
      absDiffNat ((sumA.get i + sumB) * srShift + 2 * s4ColAdj.get i + nCol.get i)
                 (cOff + (extractQ16 (a16 * fpB) sh sP1 sP2 sP4 sP8).get i * shift) = f i) :
    let res := evalCol16OffZeroBranch s4ColAdj srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA fpB sumB nCol offA
    res.1 = sumNat 16 f ∧ ∀ i < 16, res.2.get i = offA.get i + f i := by
  rw [evalCol16OffZeroBranch.eq_def]
  apply sum16_vec16_eq _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ f offA
  · have h := hc 0 (by omega); simp only [vget0] at h; exact h
  · have h := hc 1 (by omega); simp only [vget1] at h; exact h
  · have h := hc 2 (by omega); simp only [vget2] at h; exact h
  · have h := hc 3 (by omega); simp only [vget3] at h; exact h
  · have h := hc 4 (by omega); simp only [vget4] at h; exact h
  · have h := hc 5 (by omega); simp only [vget5] at h; exact h
  · have h := hc 6 (by omega); simp only [vget6] at h; exact h
  · have h := hc 7 (by omega); simp only [vget7] at h; exact h
  · have h := hc 8 (by omega); simp only [vget8] at h; exact h
  · have h := hc 9 (by omega); simp only [vget9] at h; exact h
  · have h := hc 10 (by omega); simp only [vget10] at h; exact h
  · have h := hc 11 (by omega); simp only [vget11] at h; exact h
  · have h := hc 12 (by omega); simp only [vget12] at h; exact h
  · have h := hc 13 (by omega); simp only [vget13] at h; exact h
  · have h := hc 14 (by omega); simp only [vget14] at h; exact h
  · have h := hc 15 (by omega); simp only [vget15] at h; exact h

private theorem evalCol16OffFacets_spec
    (s4Col : Vec16 Nat) (qabB : Nat)
    (blkFacets : List (Nat × Nat × Vec16 (Vec16 Nat)))
    (srShift shift cOff sP1 sP2 sP4 sP8 sh a16 : Nat)
    (sumA : Vec16 Nat) (j fpB sumB : Nat) (nCol offA : Vec16 Nat) (f : Nat → Nat)
    (hc : ∀ i < 16,
      let (fp, fn) := sumFacetColPN i j blkFacets 0 0
      let lhs0 := (sumA.get i + sumB) * srShift + 2 * s4Col.get i + nCol.get i + fp
      let rhs0 := cOff + (extractQ16 (a16 * fpB) sh sP1 sP2 sP4 sP8).get i * shift + fn
      (i = j → absDiffNat (lhs0 + 2 * PB_BIAS_NAT) (rhs0 + 2 * qabB) = f i) ∧
      (i ≠ j → absDiffNat lhs0 rhs0 = f i)) :
    let res := evalCol16OffFacets s4Col qabB blkFacets srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA j fpB sumB nCol offA
    res.1 = sumNat 16 f ∧ ∀ i < 16, res.2.get i = offA.get i + f i := by
  rw [evalCol16OffFacets.eq_def]
  apply sum16_vec16_eq _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ f offA
  · dsimp only; have h := hc 0 (by omega); rcases hfp : sumFacetColPN 0 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget0] at h; cases hij : Nat.beq 0 j with | true => exact h.1 ((nat_beq_iff 0 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 0 0).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 1 (by omega); rcases hfp : sumFacetColPN 1 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget1] at h; cases hij : Nat.beq 1 j with | true => exact h.1 ((nat_beq_iff 1 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 1 1).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 2 (by omega); rcases hfp : sumFacetColPN 2 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget2] at h; cases hij : Nat.beq 2 j with | true => exact h.1 ((nat_beq_iff 2 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 2 2).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 3 (by omega); rcases hfp : sumFacetColPN 3 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget3] at h; cases hij : Nat.beq 3 j with | true => exact h.1 ((nat_beq_iff 3 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 3 3).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 4 (by omega); rcases hfp : sumFacetColPN 4 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget4] at h; cases hij : Nat.beq 4 j with | true => exact h.1 ((nat_beq_iff 4 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 4 4).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 5 (by omega); rcases hfp : sumFacetColPN 5 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget5] at h; cases hij : Nat.beq 5 j with | true => exact h.1 ((nat_beq_iff 5 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 5 5).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 6 (by omega); rcases hfp : sumFacetColPN 6 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget6] at h; cases hij : Nat.beq 6 j with | true => exact h.1 ((nat_beq_iff 6 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 6 6).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 7 (by omega); rcases hfp : sumFacetColPN 7 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget7] at h; cases hij : Nat.beq 7 j with | true => exact h.1 ((nat_beq_iff 7 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 7 7).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 8 (by omega); rcases hfp : sumFacetColPN 8 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget8] at h; cases hij : Nat.beq 8 j with | true => exact h.1 ((nat_beq_iff 8 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 8 8).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 9 (by omega); rcases hfp : sumFacetColPN 9 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget9] at h; cases hij : Nat.beq 9 j with | true => exact h.1 ((nat_beq_iff 9 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 9 9).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 10 (by omega); rcases hfp : sumFacetColPN 10 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget10] at h; cases hij : Nat.beq 10 j with | true => exact h.1 ((nat_beq_iff 10 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 10 10).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 11 (by omega); rcases hfp : sumFacetColPN 11 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget11] at h; cases hij : Nat.beq 11 j with | true => exact h.1 ((nat_beq_iff 11 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 11 11).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 12 (by omega); rcases hfp : sumFacetColPN 12 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget12] at h; cases hij : Nat.beq 12 j with | true => exact h.1 ((nat_beq_iff 12 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 12 12).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 13 (by omega); rcases hfp : sumFacetColPN 13 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget13] at h; cases hij : Nat.beq 13 j with | true => exact h.1 ((nat_beq_iff 13 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 13 13).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 14 (by omega); rcases hfp : sumFacetColPN 14 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget14] at h; cases hij : Nat.beq 14 j with | true => exact h.1 ((nat_beq_iff 14 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 14 14).mpr rfl] at hij; contradiction)
  · dsimp only; have h := hc 15 (by omega); rcases hfp : sumFacetColPN 15 j blkFacets 0 0 with ⟨fp, fn⟩; rw [hfp] at h; dsimp only at h; simp only [vget15] at h; cases hij : Nat.beq 15 j with | true => exact h.1 ((nat_beq_iff 15 j).mp hij) | false => exact h.2 (fun he => by subst he; rw [(nat_beq_iff 15 15).mpr rfl] at hij; contradiction)

private theorem evalCol16Row0Off_spec
    (g3Canon : Vec16 (Vec16 (Vec16 Nat))) (gShBVal : Nat)
    (gam20B : Vec16 (Vec16 Nat)) (kaPos kaNeg : Nat)
    (srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 : Nat)
    (sumA : Vec16 Nat) (bIdx j fpB sumB : Nat) (nCol offA : Vec16 Nat) (f : Nat → Nat)
    (hc : ∀ i < 16,
      let g3v := getG3Entry g3Canon bIdx i j
      let gami := (gam20B.get j).get i
      let cp := if Nat.beq kaPos 0 && Nat.beq kaNeg 0 then 0 else if Nat.beq kaNeg 0 then kaPos * A_BIAS_NAT else kaNeg * gami
      let cn := if Nat.beq kaPos 0 && Nat.beq kaNeg 0 then 0 else if Nat.beq kaNeg 0 then kaPos * gami else kaNeg * A_BIAS_NAT
      let lhs0 := (sumA.get i + sumB) * srShift + 8 * (g3v + nCol.get i + cp)
      let rhs0 := (biasShift + 8 * (G3_BIAS_NAT + N_BIAS_NAT)) + (extractQ16 (a16 * fpB) sh sP1 sP2 sP4 sP8).get i * shift + 8 * cn
      (i = j → absDiffNat (lhs0 + 8 * PB_BIAS_NAT) (rhs0 + 8 * gShBVal) = f i) ∧
      (i ≠ j → absDiffNat lhs0 rhs0 = f i)) :
    let res := evalCol16Row0Off g3Canon gShBVal gam20B kaPos kaNeg srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA bIdx j fpB sumB nCol offA
    res.1 = sumNat 16 f ∧ ∀ i < 16, res.2.get i = offA.get i + f i := by
  rw [evalCol16Row0Off.eq_def]
  apply sum16_vec16_eq _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ f offA
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 0 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget0] at h ⊢; cases hij : Nat.beq 0 j with | true => dsimp only; exact h.1 ((nat_beq_iff 0 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 0 0).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 1 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget1] at h ⊢; cases hij : Nat.beq 1 j with | true => dsimp only; exact h.1 ((nat_beq_iff 1 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 1 1).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 2 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget2] at h ⊢; cases hij : Nat.beq 2 j with | true => dsimp only; exact h.1 ((nat_beq_iff 2 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 2 2).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 3 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget3] at h ⊢; cases hij : Nat.beq 3 j with | true => dsimp only; exact h.1 ((nat_beq_iff 3 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 3 3).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 4 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget4] at h ⊢; cases hij : Nat.beq 4 j with | true => dsimp only; exact h.1 ((nat_beq_iff 4 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 4 4).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 5 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget5] at h ⊢; cases hij : Nat.beq 5 j with | true => dsimp only; exact h.1 ((nat_beq_iff 5 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 5 5).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 6 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget6] at h ⊢; cases hij : Nat.beq 6 j with | true => dsimp only; exact h.1 ((nat_beq_iff 6 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 6 6).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 7 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget7] at h ⊢; cases hij : Nat.beq 7 j with | true => dsimp only; exact h.1 ((nat_beq_iff 7 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 7 7).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 8 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget8] at h ⊢; cases hij : Nat.beq 8 j with | true => dsimp only; exact h.1 ((nat_beq_iff 8 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 8 8).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 9 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget9] at h ⊢; cases hij : Nat.beq 9 j with | true => dsimp only; exact h.1 ((nat_beq_iff 9 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 9 9).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 10 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget10] at h ⊢; cases hij : Nat.beq 10 j with | true => dsimp only; exact h.1 ((nat_beq_iff 10 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 10 10).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 11 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget11] at h ⊢; cases hij : Nat.beq 11 j with | true => dsimp only; exact h.1 ((nat_beq_iff 11 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 11 11).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 12 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget12] at h ⊢; cases hij : Nat.beq 12 j with | true => dsimp only; exact h.1 ((nat_beq_iff 12 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 12 12).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 13 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget13] at h ⊢; cases hij : Nat.beq 13 j with | true => dsimp only; exact h.1 ((nat_beq_iff 13 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 13 13).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 14 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget14] at h ⊢; cases hij : Nat.beq 14 j with | true => dsimp only; exact h.1 ((nat_beq_iff 14 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 14 14).mpr rfl] at hij; contradiction))
  · dsimp only; cases h0 : Nat.beq kaPos 0 <;> cases h1 : Nat.beq kaNeg 0 <;> (have h := hc 15 (by omega); simp only [h0, h1, Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and, ↓reduceIte, Bool.false_eq_true, vget15] at h ⊢; cases hij : Nat.beq 15 j with | true => dsimp only; exact h.1 ((nat_beq_iff 15 j).mp hij) | false => dsimp only; exact h.2 (fun he => by subst he; rw [(nat_beq_iff 15 15).mpr rfl] at hij; contradiction))

private theorem procOuterLoopB_blk_row0
    (sym : SymBaseNat) (base : BaseBlocks34) (hsym : SymBaseRel sym base)
    (k0Num32 : Vec16I) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (gam20B : Vec16 (Vec16 Nat))
    (hgam : mat16IToBiasedOpt A_BIAS_NAT gam20 = some gam20B)
    (hgamSym : ∀ i < 16, ∀ j < 16, (gam20.get i).getNat j = (gam20.get j).getNat i)
    (facetPairs : List (Vec16I × Vec16 Vec16I))
    (shift b : Nat) (hb0 : 0 < b) (hb17 : b < 17)
    (grpA grpB : Vec16 PackedRCol)
    (hgrpA : RGroupValid 0 0 grpA) (hgrpB : RGroupValid 0 b grpB)
    (hasN : Bool) (nCols : Vec16 (Vec16 Nat)) (nBlk2 : Vec8 (Vec16 Nat))
    (hnEntry : ∀ i < 16, ∀ j < 16,
      ((match hasN with | true => nCols.get j | false => zeroNCol16).get i) =
        getNBlkEntryBiased nBlk2 hasN i j)
    (kaPos kaNeg : Nat)
    (hkap : (kaPos : Int) - (kaNeg : Int) = (if useClip then k0Num32.getNat (b - 1) * 1024 else 0))
    (hkap_excl : kaPos = 0 ∨ kaNeg = 0)
    (offA offB : Vec16 Nat) :
    let len := 16 * (0 + 1)
    let sP1 := Nat.pow 2 (WR_BITS * len)
    let sP2 := sP1 * sP1
    let sP4 := sP2 * sP2
    let sP8 := sP4 * sP4
    let sQ  := Nat.pow 2 (WR_BITS * (3 * len))
    let sh  := Nat.pow 2 (WR_BITS * (len - 1))
    let biasNat := len * SR_NAT * SR_NAT
    let srShift := SR_NAT * shift
    let biasShift := biasNat * shift
    let a16 := buildA16 grpA sP1
    let rSliceA := headGroup grpA
    let rSliceB := headGroup grpB
    let sumA : Vec16 Nat := rSliceA.map Prod.snd
    procOffBlockColsGen
      (evalCol16Row0Off sym.g3Canon (sym.gShB.get (b - 1)) gam20B kaPos kaNeg srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA (b - 1))
      rSliceB hasN nCols offA offB =
    procOffBlockLoopP base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs []
      hasN nBlk2 0 b 0 (base.gSh.getNat (b - 1))
      (if useClip then k0Num32.getNat (b - 1) * 1024 else 0)
      8 shift biasNat sP1 sQ sh grpA rSliceA rSliceB 8 0 offA offB := by
  intro len sP1 sP2 sP4 sP8 sQ sh biasNat srShift biasShift a16 rSliceA rSliceB sumA
  have hA_poly : ∀ i < 16, IsRPoly len (grpA.get i).revFull := fun i hi => (hgrpA i hi).1
  have hSliceB_poly : ∀ j < 16, IsRPoly len (rSliceB.get j).1 := rGroupValid_head hgrpB (by omega)
  have hkron := kron16x1_eq_kron2x2 0 (by omega) grpA rSliceB hA_poly hSliceB_poly
  have hgam_e := mat16IToBiasedOpt_sound A_BIAS_NAT gam20 gam20B hgam
  have hbIdx : b - 1 < 16 := by omega
  let kaClip := if useClip then k0Num32.getNat (b - 1) * 1024 else 0
  let evalH := evalBlockH35NoN base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs []
    0 b 0 (base.gSh.getNat (b - 1)) kaClip
  let qFn : Nat → Nat → Nat := fun i j => (extractQ16 (a16 * (rSliceB.get j).1) sh sP1 sP2 sP4 sP8).get i
  let eFn : Nat → Nat → Nat := fun i j =>
    cellAbsOff 8 shift biasNat (evalH i j) hasN (getNBlkEntryBiased nBlk2 hasN i j)
      (qFn i j) ((rSliceA.get i).2 + (rSliceB.get j).2)
  have hcol : ∀ j < 16, ∀ oa : Vec16 Nat,
      let (fp, sb) := rSliceB.get j
      let res := evalCol16Row0Off sym.g3Canon (sym.gShB.get (b - 1)) gam20B kaPos kaNeg
        srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA (b - 1) j fp sb
        (match (generalizing := false) hasN with | true => nCols.get j | false => zeroNCol16) oa
      res.1 = colSum16 eFn j ∧ ∀ i < 16, res.2.get i = oa.get i + eFn i j := by
    intro j hj oa
    unfold colSum16
    apply evalCol16Row0Off_spec sym.g3Canon (sym.gShB.get (b - 1)) gam20B kaPos kaNeg
      srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA (b - 1) j (rSliceB.get j).1 (rSliceB.get j).2
      (match (generalizing := false) hasN with | true => nCols.get j | false => zeroNCol16) oa (fun i => eFn i j)
    intro i hi
    have hg3 := hsym.g3 (b - 1) hbIdx i hi j hj
    have hgsh := hsym.gSh (b - 1) hbIdx
    have hgam_ji := hgam_e j hj i hi
    have hgam_sym := hgamSym i hi j hj
    have hni := hnEntry i hi j hj
    have hclip :
        ((if Nat.beq kaPos 0 && Nat.beq kaNeg 0 then 0 else if Nat.beq kaNeg 0 then kaPos * A_BIAS_NAT else kaNeg * (gam20B.get j).get i : Nat) : Int) -
        ((if Nat.beq kaPos 0 && Nat.beq kaNeg 0 then 0 else if Nat.beq kaNeg 0 then kaPos * (gam20B.get j).get i else kaNeg * A_BIAS_NAT : Nat) : Int) =
        -(if kaClip == 0 then 0 else kaClip * (gam20.get i).getNat j) := by
      rw [hgam_sym, ← hgam_ji]
      cases hp0 : Nat.beq kaPos 0 <;> cases hn0 : Nat.beq kaNeg 0
      · exfalso
        have hpne : kaPos ≠ 0 := fun h => by subst h; rw [(nat_beq_iff 0 0).mpr rfl] at hp0; contradiction
        have hnne : kaNeg ≠ 0 := fun h => by subst h; rw [(nat_beq_iff 0 0).mpr rfl] at hn0; contradiction
        rcases hkap_excl with h | h <;> exact absurd h (by assumption)
      · have hne0 : kaNeg = 0 := (nat_beq_iff _ _).mp hn0
        have hpne : kaPos ≠ 0 := fun h => by subst h; rw [(nat_beq_iff 0 0).mpr rfl] at hp0; contradiction
        have hka : kaClip = (kaPos : Int) := by dsimp only [kaClip]; rw [← hkap, hne0]; simp
        have hkne : (kaClip == 0) = false := by
          cases hc : (kaClip == 0) with | false => rfl | true => rw [beq_iff_eq, hka] at hc; omega
        simp only [Bool.false_and, ↓reduceIte, Bool.false_eq_true]
        rw [hkne]; simp only [Bool.false_eq_true, ↓reduceIte, hka]
        rw [Int.mul_sub]; simp only [Int.natCast_mul]; omega
      · have hpz : kaPos = 0 := (nat_beq_iff _ _).mp hp0
        have hnne : kaNeg ≠ 0 := fun h => by subst h; rw [(nat_beq_iff 0 0).mpr rfl] at hn0; contradiction
        have hka : kaClip = -(kaNeg : Int) := by dsimp only [kaClip]; rw [← hkap, hpz]; simp
        have hkne : (kaClip == 0) = false := by
          cases hc : (kaClip == 0) with | false => rfl | true => rw [beq_iff_eq, hka] at hc; omega
        simp only [Bool.and_false, ↓reduceIte, Bool.false_eq_true]
        rw [hkne]; simp only [Bool.false_eq_true, ↓reduceIte, hka]
        rw [Int.neg_mul, Int.neg_neg, Int.mul_sub]; simp only [Int.natCast_mul]
      · have hpz : kaPos = 0 := (nat_beq_iff _ _).mp hp0
        have hnz : kaNeg = 0 := (nat_beq_iff _ _).mp hn0
        have hka : kaClip = 0 := by dsimp only [kaClip]; rw [← hkap, hpz, hnz]; simp
        simp [hka]
    have hsumA_i : sumA.get i = (rSliceA.get i).2 := vec16_get_map Prod.snd rSliceA i
    have hsr : ((sumA.get i + (rSliceB.get j).2) * srShift : Nat) = SR_NAT * ((rSliceA.get i).2 + (rSliceB.get j).2) * shift := by
      rw [hsumA_i]; unfold srShift; simp only [Nat.mul_assoc, Nat.mul_comm]
    have hqsh : biasShift + qFn i j * shift = (qFn i j + biasNat) * shift := by
      unfold biasShift; rw [Nat.add_mul, Nat.add_comm]
    have hnb_zero : (if hasN then (getNBlkEntryBiased nBlk2 hasN i j : Int) - (N_BIAS_NAT : Int) else 0) =
        ((match (generalizing := false) hasN with | true => nCols.get j | false => zeroNCol16).get i : Int) - (N_BIAS_NAT : Int) := by
      rw [hni]; cases hasN <;> simp [getNBlkEntryBiased]
    have hb0' : (b == 0) = false := by
      cases hc : (b == 0) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
    have hpb : PB_BIAS_INT = (PB_BIAS_NAT : Int) := rfl
    rw [hpb] at hgsh
    have hc8 : ((8 : Nat) : Int) = 8 := rfl
    have hsr' : (((sumA.get i + (rSliceB.get j).2) * srShift : Nat) : Int) = ((SR_NAT * ((rSliceA.get i).2 + (rSliceB.get j).2) * shift : Nat) : Int) :=
      congrArg (fun x : Nat => (x : Int)) hsr
    have hqsh' : (biasShift : Int) + (qFn i j : Int) * (shift : Int) = (((qFn i j + biasNat) * shift : Nat) : Int) := by
      simpa only [Int.natCast_add, Int.natCast_mul] using congrArg (fun x : Nat => (x : Int)) hqsh
    dsimp only [qFn] at hqsh'
    refine ⟨fun hij => ?_, fun hij => ?_⟩
    · subst hij
      apply cellAbsOff_int_spec 8 shift biasNat (evalH i i) hasN (getNBlkEntryBiased nBlk2 hasN i i) (qFn i i) ((rSliceA.get i).2 + (rSliceB.get i).2)
      rw [hnb_zero]
      unfold evalH evalBlockH35NoN
      dsimp only [qFn]
      simp only [beq_self_eq_true, hb0', Bool.and_false, Bool.false_eq_true, ↓reduceIte]
      simp only [Int.natCast_add, Int.natCast_mul, hc8] at hsr' hqsh' ⊢; omega
    · have hb' : (i == j) = false := by
        cases hc : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hij
      apply cellAbsOff_int_spec 8 shift biasNat (evalH i j) hasN (getNBlkEntryBiased nBlk2 hasN i j) (qFn i j) ((rSliceA.get i).2 + (rSliceB.get j).2)
      rw [hnb_zero]
      unfold evalH evalBlockH35NoN
      dsimp only [qFn]
      simp only [beq_self_eq_true, hb0', Bool.and_false, hb', Bool.false_eq_true, ↓reduceIte, Int.sub_zero]
      simp only [Int.natCast_add, Int.natCast_mul, hc8] at hsr' hqsh' ⊢; omega
  have hGen := procOffBlockColsGen_spec _ rSliceB hasN nCols offA offB eFn hcol
  have hRef := procOffBlockLoopP_spec base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs []
    hasN nBlk2 0 b 0 (base.gSh.getNat (b - 1)) kaClip 8 shift biasNat sP1 sQ sh grpA rSliceA rSliceB eFn
    (fun p hp q hq => by
      have ⟨hq0, hq1, hq2, hq3⟩ := hkron p hp q hq
      refine ⟨congrArg (fun x => cellAbsOff 8 shift biasNat (evalH (2*p) (2*q)) hasN (getNBlkEntryBiased nBlk2 hasN (2*p) (2*q)) x ((rSliceA.get (2*p)).2 + (rSliceB.get (2*q)).2)) hq0.symm,
              congrArg (fun x => cellAbsOff 8 shift biasNat (evalH (2*p+1) (2*q)) hasN (getNBlkEntryBiased nBlk2 hasN (2*p+1) (2*q)) x ((rSliceA.get (2*p+1)).2 + (rSliceB.get (2*q)).2)) hq1.symm,
              congrArg (fun x => cellAbsOff 8 shift biasNat (evalH (2*p) (2*q+1)) hasN (getNBlkEntryBiased nBlk2 hasN (2*p) (2*q+1)) x ((rSliceA.get (2*p)).2 + (rSliceB.get (2*q+1)).2)) hq2.symm,
              congrArg (fun x => cellAbsOff 8 shift biasNat (evalH (2*p+1) (2*q+1)) hasN (getNBlkEntryBiased nBlk2 hasN (2*p+1) (2*q+1)) x ((rSliceA.get (2*p+1)).2 + (rSliceB.get (2*q+1)).2)) hq3.symm⟩)
    8 0 offA offB rfl
  apply Prod.ext
  · apply vec16_ext; intro i hi; rw [hGen.1 i hi, hRef.1 i hi]; simp
  · apply vec16_ext; intro j hj; rw [hGen.2 j hj, hRef.2 j hj]; simp [colSum16]

private theorem procOuterLoopB_blk_ge1
    (sym : SymBaseNat) (base : BaseBlocks34) (hsym : SymBaseRel sym base)
    (k0Num32 : Vec16I) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I)
    (facetPairs : List (Vec16I × Vec16 Vec16I))
    (facetPairsB : List (Vec16I × Vec16 (Vec16 Nat)))
    (hfac : convertFacetsBiased facetPairs = some facetPairsB)
    (shift aIdx b : Nat) (hab : aIdx + 1 < b) (hb17 : b < 17)
    (grpA grpB : Vec16 PackedRCol)
    (hgrpA : RGroupValid (aIdx + 1) (aIdx + 1) grpA) (hgrpB : RGroupValid (aIdx + 1) b grpB)
    (hasN : Bool) (nCols : Vec16 (Vec16 Nat)) (nBlk2 : Vec8 (Vec16 Nat))
    (hnEntry : ∀ i < 16, ∀ j < 16,
      ((match hasN with | true => nCols.get j | false => zeroNCol16).get i) =
        getNBlkEntryBiased nBlk2 hasN i j)
    (offA offB offA' offB' : Vec16 Nat) :
    let len := 16 * (aIdx + 1 + 1)
    let sP1 := Nat.pow 2 (WR_BITS * len)
    let sP2 := sP1 * sP1
    let sP4 := sP2 * sP2
    let sP8 := sP4 * sP4
    let sQ  := Nat.pow 2 (WR_BITS * (3 * len))
    let sh  := Nat.pow 2 (WR_BITS * (len - 1))
    let biasNat := len * SR_NAT * SR_NAT
    let srShift := SR_NAT * shift
    let biasShift := biasNat * shift
    let a16 := buildA16 grpA sP1
    let rSliceA := headGroup grpA
    let rSliceB := headGroup grpB
    let sumA : Vec16 Nat := rSliceA.map Prod.snd
    let qabB := (sym.qabSym.get aIdx).get (b - 1)
    let s4Cols := buildS4BlockSym sym.s4Canon aIdx (b - 1)
    let blkFacets := filterBlockFacetsNat aIdx (b - 1) facetPairsB
    let cOff := 2 * S4_BIAS_NAT + biasShift + N_BIAS_NAT
    (match blkFacets with
     | [] => procOffBlockFastNat s4Cols qabB srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA rSliceB hasN nCols offA offB
     | _ => some (procOffBlockColsGen
       (fun j fpB sumB nCol oa => evalCol16OffFacets (s4Cols.get j) qabB blkFacets srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA j fpB sumB nCol oa)
       rSliceB hasN nCols offA offB)) = some (offA', offB') →
    (offA', offB') =
    procOffBlockLoopP base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
      (filterBlockFacets aIdx (b - 1) facetPairs) hasN nBlk2 (aIdx + 1) b (base.getQab aIdx (b - 1)) 0 0 1
      shift biasNat sP1 sQ sh grpA rSliceA rSliceB 8 0 offA offB := by
  intro len sP1 sP2 sP4 sP8 sQ sh biasNat srShift biasShift a16 rSliceA rSliceB sumA qabB s4Cols blkFacets cOff hblk
  have hA_poly : ∀ i < 16, IsRPoly len (grpA.get i).revFull := fun i hi => (hgrpA i hi).1
  have hSliceB_poly : ∀ j < 16, IsRPoly len (rSliceB.get j).1 := rGroupValid_head hgrpB (by omega)
  have hkron := kron16x1_eq_kron2x2 (aIdx + 1) (by omega) grpA rSliceB hA_poly hSliceB_poly
  have haIdx : aIdx < 16 := by omega
  have hbIdx : b - 1 < 16 := by omega
  have hne0' : ((aIdx + 1) == 0) = false := rfl
  have hneAB : (aIdx == b - 1) = false := by
    cases hc : (aIdx == b - 1) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
  let evalH := evalBlockH35NoN base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
    (filterBlockFacets aIdx (b - 1) facetPairs) (aIdx + 1) b (base.getQab aIdx (b - 1)) 0 0
  let qFn : Nat → Nat → Nat := fun i j => (extractQ16 (a16 * (rSliceB.get j).1) sh sP1 sP2 sP4 sP8).get i
  let eFn : Nat → Nat → Nat := fun i j =>
    cellAbsOff 1 shift biasNat (evalH i j) hasN (getNBlkEntryBiased nBlk2 hasN i j)
      (qFn i j) ((rSliceA.get i).2 + (rSliceB.get j).2)
  have hqab := hsym.qab aIdx haIdx (b - 1) hbIdx
  have hpb : PB_BIAS_INT = (PB_BIAS_NAT : Int) := rfl
  rw [hpb] at hqab
  have hcellF : ∀ j < 16, ∀ i < 16,
      let (fp, fn) := sumFacetColPN i j blkFacets 0 0
      let lhs0 := (sumA.get i + (rSliceB.get j).2) * srShift + 2 * (s4Cols.get j).get i +
                  (match (generalizing := false) hasN with | true => nCols.get j | false => zeroNCol16).get i + fp
      let rhs0 := cOff + qFn i j * shift + fn
      (i = j → absDiffNat (lhs0 + 2 * PB_BIAS_NAT) (rhs0 + 2 * qabB) = eFn i j) ∧
      (i ≠ j → absDiffNat lhs0 rhs0 = eFn i j) := by
    intro j hj i hi
    have hs4 := hsym.s4 aIdx haIdx (b - 1) hbIdx (by omega) i hi j hj
    have hni := hnEntry i hi j hj
    have hfp := sumFacetColPN_sound aIdx (b - 1) i j hi hj facetPairs facetPairsB 0 0 0 hfac
    simp only [Int.sub_zero, Int.natCast_zero] at hfp
    have hsumA_i : sumA.get i = (rSliceA.get i).2 := vec16_get_map Prod.snd rSliceA i
    have hsr : ((sumA.get i + (rSliceB.get j).2) * srShift : Nat) = SR_NAT * ((rSliceA.get i).2 + (rSliceB.get j).2) * shift := by
      rw [hsumA_i]; unfold srShift; simp only [Nat.mul_assoc, Nat.mul_comm]
    have hqsh : biasShift + qFn i j * shift = (qFn i j + biasNat) * shift := by
      unfold biasShift; rw [Nat.add_mul, Nat.add_comm]
    have hnb_zero : (if hasN then (getNBlkEntryBiased nBlk2 hasN i j : Int) - (N_BIAS_NAT : Int) else 0) =
        ((match (generalizing := false) hasN with | true => nCols.get j | false => zeroNCol16).get i : Int) - (N_BIAS_NAT : Int) := by
      rw [hni]; cases hasN <;> simp [getNBlkEntryBiased]
    have hc2 : ((2 : Nat) : Int) = 2 := rfl
    have hsr' : (((sumA.get i + (rSliceB.get j).2) * srShift : Nat) : Int) = ((SR_NAT * ((rSliceA.get i).2 + (rSliceB.get j).2) * shift : Nat) : Int) :=
      congrArg (fun x : Nat => (x : Int)) hsr
    have hqsh' : (biasShift : Int) + (qFn i j : Int) * (shift : Int) = (((qFn i j + biasNat) * shift : Nat) : Int) := by
      simpa only [Int.natCast_add, Int.natCast_mul] using congrArg (fun x : Nat => (x : Int)) hqsh
    dsimp only [blkFacets, s4Cols, qabB] at hfp ⊢
    rcases hfp_p : sumFacetColPN i j (filterBlockFacetsNat aIdx (b - 1) facetPairsB) 0 0 with ⟨fp, fn⟩
    rw [hfp_p] at hfp; dsimp only at hfp ⊢
    refine ⟨fun hij => ?_, fun hij => ?_⟩
    · subst hij
      apply cellAbsOff_int_spec 1 shift biasNat (evalH i i) hasN (getNBlkEntryBiased nBlk2 hasN i i) (qFn i i) ((rSliceA.get i).2 + (rSliceB.get i).2)
      rw [hnb_zero]
      unfold evalH evalBlockH35NoN
      simp only [hne0', Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.add_sub_cancel,
        beq_self_eq_true, hneAB, Int.add_zero]
      unfold cOff; simp only [Int.natCast_add, Int.natCast_mul, hc2] at hsr' hqsh' ⊢; omega
    · have hb' : (i == j) = false := by
        cases hc : (i == j) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hij
      apply cellAbsOff_int_spec 1 shift biasNat (evalH i j) hasN (getNBlkEntryBiased nBlk2 hasN i j) (qFn i j) ((rSliceA.get i).2 + (rSliceB.get j).2)
      rw [hnb_zero]
      unfold evalH evalBlockH35NoN
      simp only [hne0', Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.add_sub_cancel,
        hb', hneAB, Int.sub_zero, Int.add_zero]
      unfold cOff; simp only [Int.natCast_add, Int.natCast_mul, hc2] at hsr' hqsh' ⊢; omega
  have hRef := procOffBlockLoopP_spec base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
    (filterBlockFacets aIdx (b - 1) facetPairs) hasN nBlk2 (aIdx + 1) b (base.getQab aIdx (b - 1)) 0 0 1
    shift biasNat sP1 sQ sh grpA rSliceA rSliceB eFn
    (fun p hp q hq => by
      have ⟨hq0, hq1, hq2, hq3⟩ := hkron p hp q hq
      refine ⟨congrArg (fun x => cellAbsOff 1 shift biasNat (evalH (2*p) (2*q)) hasN (getNBlkEntryBiased nBlk2 hasN (2*p) (2*q)) x ((rSliceA.get (2*p)).2 + (rSliceB.get (2*q)).2)) hq0.symm,
              congrArg (fun x => cellAbsOff 1 shift biasNat (evalH (2*p+1) (2*q)) hasN (getNBlkEntryBiased nBlk2 hasN (2*p+1) (2*q)) x ((rSliceA.get (2*p+1)).2 + (rSliceB.get (2*q)).2)) hq1.symm,
              congrArg (fun x => cellAbsOff 1 shift biasNat (evalH (2*p) (2*q+1)) hasN (getNBlkEntryBiased nBlk2 hasN (2*p) (2*q+1)) x ((rSliceA.get (2*p)).2 + (rSliceB.get (2*q+1)).2)) hq2.symm,
              congrArg (fun x => cellAbsOff 1 shift biasNat (evalH (2*p+1) (2*q+1)) hasN (getNBlkEntryBiased nBlk2 hasN (2*p+1) (2*q+1)) x ((rSliceA.get (2*p+1)).2 + (rSliceB.get (2*q+1)).2)) hq3.symm⟩)
    8 0 offA offB rfl
  cases hfb : blkFacets with
  | nil =>
    rw [hfb] at hblk
    have ⟨hdOk, hFastEq⟩ := procOffBlockFastNat_sound s4Cols qabB srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA
      rSliceB hasN nCols offA offB offA' offB' hblk
    have hcol : ∀ j < 16, ∀ oa : Vec16 Nat,
        let (fp, sb) := rSliceB.get j
        let col := s4Cols.get j
        let res := evalCol16OffZeroBranch (col.set j (col.get j + PB_BIAS_NAT - qabB))
          srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA fp sb
          (match (generalizing := false) hasN with | true => nCols.get j | false => zeroNCol16) oa
        res.1 = colSum16 eFn j ∧ ∀ i < 16, res.2.get i = oa.get i + eFn i j := by
      intro j hj oa
      unfold colSum16
      apply evalCol16OffZeroBranch_spec ((s4Cols.get j).set j ((s4Cols.get j).get j + PB_BIAS_NAT - qabB))
        srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA (rSliceB.get j).1 (rSliceB.get j).2
        (match (generalizing := false) hasN with | true => nCols.get j | false => zeroNCol16) oa (fun i => eFn i j)
      intro i hi
      have h := hcellF j hj i hi
      simp only [hfb, sumFacetColPN, Nat.add_zero] at h
      dsimp only [qFn] at h
      rw [vec16_get_set _ j i _ hj hi]
      by_cases hij : i = j
      · subst hij
        simp only [beq_self_eq_true, ↓reduceIte]
        rw [absDiffNat_mul2_sub_add _ _ _ _ _ (hdOk i hi)]
        rw [← h.1 rfl]
        exact congr (congrArg absDiffNat (by omega)) (by omega)
      · have hb' : (j == i) = false := by
          cases hc' : (j == i) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc').symm hij
        simp only [hb', Bool.false_eq_true, ↓reduceIte]
        exact h.2 hij
    have hGen := procOffBlockColsGen_spec _ rSliceB hasN nCols offA offB eFn hcol
    rw [hFastEq]
    apply Prod.ext
    · apply vec16_ext; intro i hi; rw [hGen.1 i hi, hRef.1 i hi]; simp
    · apply vec16_ext; intro j hj; rw [hGen.2 j hj, hRef.2 j hj]; simp [colSum16]
  | cons fh ft =>
    rw [hfb] at hblk
    injection hblk with hblk'
    have hcol : ∀ j < 16, ∀ oa : Vec16 Nat,
        let (fp, sb) := rSliceB.get j
        let res := evalCol16OffFacets (s4Cols.get j) qabB (fh :: ft)
          srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA j fp sb
          (match (generalizing := false) hasN with | true => nCols.get j | false => zeroNCol16) oa
        res.1 = colSum16 eFn j ∧ ∀ i < 16, res.2.get i = oa.get i + eFn i j := by
      intro j hj oa
      unfold colSum16
      apply evalCol16OffFacets_spec (s4Cols.get j) qabB (fh :: ft)
        srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA j (rSliceB.get j).1 (rSliceB.get j).2
        (match (generalizing := false) hasN with | true => nCols.get j | false => zeroNCol16) oa (fun i => eFn i j)
      intro i hi
      have h := hcellF j hj i hi
      rw [hfb] at h; dsimp only [qFn] at h; exact h
    have hGen := procOffBlockColsGen_spec _ rSliceB hasN nCols offA offB eFn hcol
    rw [← hblk']
    apply Prod.ext
    · apply vec16_ext; intro i hi; rw [hGen.1 i hi, hRef.1 i hi]; simp
    · apply vec16_ext; intro j hj; rw [hGen.2 j hj, hRef.2 j hj]; simp [colSum16]

private theorem procOuterLoopBNat_sound
    (sym : SymBaseNat) (base : BaseBlocks34) (hsym : SymBaseRel sym base)
    (k0Num32 : Vec16I) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (gam20B : Vec16 (Vec16 Nat))
    (hgam : mat16IToBiasedOpt A_BIAS_NAT gam20 = some gam20B)
    (hgamSym : ∀ i < 16, ∀ j < 16, (gam20.get i).getNat j = (gam20.get j).getNat i)
    (facetPairs : List (Vec16I × Vec16 Vec16I))
    (facetPairsB : List (Vec16I × Vec16 (Vec16 Nat)))
    (hfac : convertFacetsBiased facetPairs = some facetPairsB)
    (shift a : Nat) (ha : a < 17)
    (grpA : Vec16 PackedRCol) (hgrpA : RGroupValid a a grpA) :
    let len := 16 * (a + 1)
    let sP1 := Nat.pow 2 (WR_BITS * len)
    let sP2 := sP1 * sP1
    let sP4 := sP2 * sP2
    let sP8 := sP4 * sP4
    let sQ  := Nat.pow 2 (WR_BITS * (3 * len))
    let sh  := Nat.pow 2 (WR_BITS * (len - 1))
    let biasNat := len * SR_NAT * SR_NAT
    let srShift := SR_NAT * shift
    let biasShift := biasNat * shift
    let a16 := buildA16 grpA sP1
    let rSliceA := headGroup grpA
    let sumA : Vec16 Nat := rSliceA.map Prod.snd
    ∀ (b : Nat) (restB : List (Vec16 PackedRCol)) (nRowA : List (Nat × Nat))
      (offA : Vec16 Nat) (offV0 : Vec17 (Vec16 Nat)) (res : Vec16 Nat × Vec17 (Vec16 Nat)),
      a < b → b + restB.length ≤ 17 → RGroupsValid a b restB →
      procOuterLoopBNat sym k0Num32 useClip gam20B facetPairsB
        a srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA b restB nRowA offA offV0 = some res →
      res = procOuterLoopB base k0Num32 (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
        a (if a == 0 then 8 else 1) shift biasNat sP1 sQ sh grpA rSliceA b restB nRowA offA offV0 := by
  intro len sP1 sP2 sP4 sP8 sQ sh biasNat srShift biasShift a16 rSliceA sumA
  intro b restB
  induction restB generalizing b with
  | nil =>
    intro nRowA offA offV0 res _ _ _ h
    rw [procOuterLoopBNat.eq_def] at h
    rw [procOuterLoopB.eq_def]
    injection h with h'
    exact h'.symm
  | cons grpB restTail ih =>
    intro nRowA offA offV0 res hab hlen hvalid h
    have hb17 : b < 17 := by simp only [List.length_cons] at hlen; omega
    have hstep_row0 : a = 0 → ∀ (nNext : List (Nat × Nat)) (hasN : Bool)
        (nCols : Vec16 (Vec16 Nat)) (nBlk2 : Vec8 (Vec16 Nat)),
        (∀ i < 16, ∀ j < 16,
          ((match hasN with | true => nCols.get j | false => zeroNCol16).get i) =
            getNBlkEntryBiased nBlk2 hasN i j) →
        ∀ (kaPos kaNeg : Nat),
          ((kaPos : Int) - (kaNeg : Int) = (if useClip then k0Num32.getNat (b - 1) * 1024 else 0)) →
          (kaPos = 0 ∨ kaNeg = 0) →
          let p := procOffBlockColsGen
            (evalCol16Row0Off sym.g3Canon (sym.gShB.get (b - 1)) gam20B kaPos kaNeg srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA (b - 1))
            (headGroup grpB) hasN nCols offA (offV0.get b)
          procOuterLoopBNat sym k0Num32 useClip gam20B facetPairsB
            0 srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA
            (b + 1) restTail nNext p.1 (offV0.modify b (fun _ => p.2)) = some res →
          let q := procOffBlockLoopP base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs [] hasN nBlk2
            0 b 0 (base.gSh.getNat (b - 1)) (if useClip then k0Num32.getNat (b - 1) * 1024 else 0)
            8 shift biasNat sP1 sQ sh grpA rSliceA (headGroup grpB) 8 0 offA (offV0.get b)
          res = procOuterLoopB base k0Num32 (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
            0 8 shift biasNat sP1 sQ sh grpA rSliceA
            (b + 1) restTail nNext q.1 (offV0.modify b (fun _ => q.2)) := by
      rintro rfl nNext hasN nCols nBlk2 hnEntry kaPos kaNeg hkap hkap_excl p hstep
      have hblk := procOuterLoopB_blk_row0 sym base hsym k0Num32 useClip sig20 gam20 gam20B hgam hgamSym
        facetPairs shift b hab hb17 grpA grpB hgrpA hvalid.1 hasN nCols nBlk2 hnEntry kaPos kaNeg hkap hkap_excl offA (offV0.get b)
      have hrec := ih (b + 1) nNext _ _ res (by omega) (by simp only [List.length_cons] at hlen; omega) hvalid.2 hstep
      dsimp only [len, sP1, sP2, sP4, sP8, sQ, sh, biasNat, srShift, biasShift, a16, rSliceA, sumA, p] at hrec ⊢
      rw [hrec, hblk]; rfl
    have hstep_ge1 : ∀ aIdx, a = aIdx + 1 → ∀ (nNext : List (Nat × Nat)) (hasN : Bool)
        (nCols : Vec16 (Vec16 Nat)) (nBlk2 : Vec8 (Vec16 Nat)),
        (∀ i < 16, ∀ j < 16,
          ((match hasN with | true => nCols.get j | false => zeroNCol16).get i) =
            getNBlkEntryBiased nBlk2 hasN i j) →
        ∀ (offA' offB' : Vec16 Nat),
          (match filterBlockFacetsNat aIdx (b - 1) facetPairsB with
           | [] => procOffBlockFastNat (buildS4BlockSym sym.s4Canon aIdx (b - 1)) ((sym.qabSym.get aIdx).get (b - 1))
               srShift shift (2 * S4_BIAS_NAT + biasShift + N_BIAS_NAT) sP1 sP2 sP4 sP8 sh a16 sumA (headGroup grpB) hasN nCols offA (offV0.get b)
           | _ => some (procOffBlockColsGen
               (fun j fpB sumB nCol oa => evalCol16OffFacets ((buildS4BlockSym sym.s4Canon aIdx (b - 1)).get j)
                 ((sym.qabSym.get aIdx).get (b - 1)) (filterBlockFacetsNat aIdx (b - 1) facetPairsB)
                 srShift shift (2 * S4_BIAS_NAT + biasShift + N_BIAS_NAT) sP1 sP2 sP4 sP8 sh a16 sumA j fpB sumB nCol oa)
               (headGroup grpB) hasN nCols offA (offV0.get b))) = some (offA', offB') →
          procOuterLoopBNat sym k0Num32 useClip gam20B facetPairsB
            (aIdx + 1) srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA
            (b + 1) restTail nNext offA' (offV0.modify b (fun _ => offB')) = some res →
          let q := procOffBlockLoopP base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
            (filterBlockFacets aIdx (b - 1) facetPairs) hasN nBlk2 (aIdx + 1) b (base.getQab aIdx (b - 1)) 0 0 1
            shift biasNat sP1 sQ sh grpA rSliceA (headGroup grpB) 8 0 offA (offV0.get b)
          res = procOuterLoopB base k0Num32 (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
            (aIdx + 1) 1 shift biasNat sP1 sQ sh grpA rSliceA
            (b + 1) restTail nNext q.1 (offV0.modify b (fun _ => q.2)) := by
      rintro aIdx rfl nNext hasN nCols nBlk2 hnEntry offA' offB' hblk_opt hstep
      have hblk := procOuterLoopB_blk_ge1 sym base hsym k0Num32 useClip sig20 gam20 facetPairs facetPairsB hfac
        shift aIdx b hab hb17 grpA grpB hgrpA hvalid.1 hasN nCols nBlk2 hnEntry offA (offV0.get b) offA' offB' hblk_opt
      have hrec := ih (b + 1) nNext offA' (offV0.modify b (fun _ => offB')) res (by omega)
        (by simp only [List.length_cons] at hlen; omega) hvalid.2 hstep
      have hne0' : ((aIdx + 1) == 0) = false := rfl
      dsimp only [len, sP1, sP2, sP4, sP8, sQ, sh, biasNat, srShift, biasShift, a16, rSliceA, sumA] at hrec ⊢
      simp only [hne0', Bool.false_eq_true, ↓reduceIte] at hrec
      rw [hrec, ← hblk]
    have hkap_pair : ∀ (kp kn : Nat),
        (kp, kn) = (match useClip with
          | false => (0, 0)
          | true => match k0Num32.getNat (b - 1) with
            | Int.ofNat k => (k * 1024, 0)
            | Int.negSucc k => (0, (k + 1) * 1024)) →
        ((kp : Int) - (kn : Int) = (if useClip then k0Num32.getNat (b - 1) * 1024 else 0)) ∧ (kp = 0 ∨ kn = 0) := by
      intro kp kn hkp
      cases useClip with
      | false => simp only [Prod.mk.injEq] at hkp; rcases hkp with ⟨rfl, rfl⟩; exact ⟨rfl, Or.inl rfl⟩
      | true =>
        cases hk0 : k0Num32.getNat (b - 1) with
        | ofNat k =>
          rw [hk0] at hkp; simp only [Prod.mk.injEq] at hkp; rcases hkp with ⟨rfl, rfl⟩
          exact ⟨by simp [Int.natCast_mul], Or.inr rfl⟩
        | negSucc k =>
          rw [hk0] at hkp; simp only [Prod.mk.injEq] at hkp; rcases hkp with ⟨rfl, rfl⟩
          have h1 : ((1 : Nat) : Int) = 1 := rfl
          have h1024 : ((1024 : Nat) : Int) = 1024 := rfl
          exact ⟨by simp only [Int.natCast_zero, Int.zero_sub, Int.natCast_mul, Int.natCast_add, h1, h1024, Int.negSucc_eq, Int.neg_mul]; rfl, Or.inl rfl⟩
    rw [procOuterLoopBNat.eq_def] at h
    rw [procOuterLoopB.eq_def]
    cases a with
    | zero =>
      have h0n : Nat.beq 0 0 = true := rfl
      have h0b : (0 == 0) = true := rfl
      cases nRowA with
      | nil =>
        dsimp only at h ⊢
        have ⟨hkap, hkap_excl⟩ := hkap_pair _ _ rfl
        exact hstep_row0 rfl [] false (Vec16.replicate zeroNCol16) zeroNBlkRaw
          (fun i hi j hj => by simp [zeroNCol16, vec16_get_replicate, getNBlkEntryBiased]) _ _ hkap hkap_excl h
      | cons hd tl =>
        rcases hd with ⟨b', packed⟩
        by_cases hbb : b' = b
        · subst hbb
          have h1 : Nat.beq b' b' = true := (nat_beq_iff _ _).mpr rfl
          have h2 : (b' == b') = true := beq_self_eq_true b'
          dsimp only at h ⊢; rw [h1] at h; rw [h2]; dsimp only at h ⊢
          have ⟨hkap, hkap_excl⟩ := hkap_pair _ _ rfl
          exact hstep_row0 rfl tl true (unpackNBlockToCols packed) (unpackNBlockRaw packed)
            (fun i hi j hj => unpackNBlockToCols_eq packed i j hi hj) _ _ hkap hkap_excl h
        · have h1 : Nat.beq b' b = false := by
            cases hc : Nat.beq b' b with | false => rfl | true => exact absurd ((nat_beq_iff _ _).mp hc) hbb
          have h2 : (b' == b) = false := by
            cases hc : (b' == b) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hbb
          dsimp only at h ⊢; rw [h1] at h; rw [h2]; dsimp only at h ⊢
          have ⟨hkap, hkap_excl⟩ := hkap_pair _ _ rfl
          exact hstep_row0 rfl ((b', packed) :: tl) false (Vec16.replicate zeroNCol16) zeroNBlkRaw
            (fun i hi j hj => by simp [zeroNCol16, vec16_get_replicate, getNBlkEntryBiased]) _ _ hkap hkap_excl h
    | succ aIdx =>
      have hne0 : Nat.beq (aIdx + 1) 0 = false := rfl
      have hne0' : ((aIdx + 1) == 0) = false := rfl
      cases nRowA with
      | nil =>
        dsimp only at h ⊢
        simp only [hne0, hne0', Bool.false_eq_true, ↓reduceIte, Nat.add_sub_cancel] at h ⊢
        cases hfb : filterBlockFacetsNat aIdx (b - 1) facetPairsB with
        | nil =>
          rw [hfb] at h
          cases hfast : procOffBlockFastNat (buildS4BlockSym sym.s4Canon aIdx (b - 1)) ((sym.qabSym.get aIdx).get (b - 1))
              srShift shift (2 * S4_BIAS_NAT + biasShift + N_BIAS_NAT) sP1 sP2 sP4 sP8 sh a16 sumA (headGroup grpB)
              false (Vec16.replicate zeroNCol16) offA (offV0.get b) with
          | none => rw [hfast] at h; contradiction
          | some p =>
            rcases p with ⟨offA', offB'⟩; rw [hfast] at h
            exact hstep_ge1 aIdx rfl [] false (Vec16.replicate zeroNCol16) zeroNBlkRaw
              (fun i hi j hj => by simp [zeroNCol16, vec16_get_replicate, getNBlkEntryBiased]) offA' offB'
              (by rw [hfb]; exact hfast) h
        | cons fh ft =>
          rw [hfb] at h; dsimp only at h
          exact hstep_ge1 aIdx rfl [] false (Vec16.replicate zeroNCol16) zeroNBlkRaw
            (fun i hi j hj => by simp [zeroNCol16, vec16_get_replicate, getNBlkEntryBiased]) _ _
            (by rw [hfb]) h
      | cons hd tl =>
        rcases hd with ⟨b', packed⟩
        by_cases hbb : b' = b
        · subst hbb
          have h1 : Nat.beq b' b' = true := (nat_beq_iff _ _).mpr rfl
          have h2 : (b' == b') = true := beq_self_eq_true b'
          dsimp only at h ⊢; rw [h1] at h; rw [h2]
          simp only [hne0, hne0', Bool.false_eq_true, ↓reduceIte, Nat.add_sub_cancel] at h ⊢
          cases hfb : filterBlockFacetsNat aIdx (b' - 1) facetPairsB with
          | nil =>
            rw [hfb] at h
            cases hfast : procOffBlockFastNat (buildS4BlockSym sym.s4Canon aIdx (b' - 1)) ((sym.qabSym.get aIdx).get (b' - 1))
                srShift shift (2 * S4_BIAS_NAT + biasShift + N_BIAS_NAT) sP1 sP2 sP4 sP8 sh a16 sumA (headGroup grpB)
                true (unpackNBlockToCols packed) offA (offV0.get b') with
            | none => rw [hfast] at h; contradiction
            | some p =>
              rcases p with ⟨offA', offB'⟩; rw [hfast] at h
              exact hstep_ge1 aIdx rfl tl true (unpackNBlockToCols packed) (unpackNBlockRaw packed)
                (fun i hi j hj => unpackNBlockToCols_eq packed i j hi hj) offA' offB'
                (by rw [hfb]; exact hfast) h
          | cons fh ft =>
            rw [hfb] at h; dsimp only at h
            exact hstep_ge1 aIdx rfl tl true (unpackNBlockToCols packed) (unpackNBlockRaw packed)
              (fun i hi j hj => unpackNBlockToCols_eq packed i j hi hj) _ _
              (by rw [hfb]) h
        · have h1 : Nat.beq b' b = false := by
            cases hc : Nat.beq b' b with | false => rfl | true => exact absurd ((nat_beq_iff _ _).mp hc) hbb
          have h2 : (b' == b) = false := by
            cases hc : (b' == b) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hbb
          dsimp only at h ⊢; rw [h1] at h; rw [h2]
          simp only [hne0, hne0', Bool.false_eq_true, ↓reduceIte, Nat.add_sub_cancel] at h ⊢
          cases hfb : filterBlockFacetsNat aIdx (b - 1) facetPairsB with
          | nil =>
            rw [hfb] at h
            cases hfast : procOffBlockFastNat (buildS4BlockSym sym.s4Canon aIdx (b - 1)) ((sym.qabSym.get aIdx).get (b - 1))
                srShift shift (2 * S4_BIAS_NAT + biasShift + N_BIAS_NAT) sP1 sP2 sP4 sP8 sh a16 sumA (headGroup grpB)
                false (Vec16.replicate zeroNCol16) offA (offV0.get b) with
            | none => rw [hfast] at h; contradiction
            | some p =>
              rcases p with ⟨offA', offB'⟩; rw [hfast] at h
              exact hstep_ge1 aIdx rfl ((b', packed) :: tl) false (Vec16.replicate zeroNCol16) zeroNBlkRaw
                (fun i hi j hj => by simp [zeroNCol16, vec16_get_replicate, getNBlkEntryBiased]) offA' offB'
                (by rw [hfb]; exact hfast) h
          | cons fh ft =>
            rw [hfb] at h; dsimp only at h
            exact hstep_ge1 aIdx rfl ((b', packed) :: tl) false (Vec16.replicate zeroNCol16) zeroNBlkRaw
              (fun i hi j hj => by simp [zeroNCol16, vec16_get_replicate, getNBlkEntryBiased]) _ _
              (by rw [hfb]) h

theorem procOuterRowStepNat_sound
    (sym : SymBaseNat) (base : BaseBlocks34) (hsym : SymBaseRel sym base)
    (k0Num32 : Vec16I) (c00Pos c00Neg : Nat) (useClip : Bool)
    (hc00 : (c00Pos : Int) - (c00Neg : Int) = dot16 k0Num32 k0Num32 - 226)
    (hc00_excl : c00Pos = 0 ∨ c00Neg = 0)
    (sig20 gam20 : Vec16 Vec16I) (sig20B gam20B : Vec16 (Vec16 Nat))
    (hsig : mat16IToBiasedOpt A_BIAS_NAT sig20 = some sig20B)
    (hgam : mat16IToBiasedOpt A_BIAS_NAT gam20 = some gam20B)
    (hgamSym : ∀ i < 16, ∀ j < 16, (gam20.get i).getNat j = (gam20.get j).getNat i)
    (facetPairs : List (Vec16I × Vec16 Vec16I))
    (facetPairsB : List (Vec16I × Vec16 (Vec16 Nat)))
    (hfac : convertFacetsBiased facetPairs = some facetPairsB)
    (nByRow : Vec17 (List (Nat × Nat))) (shift a : Nat) (ha : a < 17)
    (grpA : Vec16 PackedRCol) (restA : List (Vec16 PackedRCol))
    (hgrpA : RGroupValid a a grpA) (hrestA : RGroupsValid a (a + 1) restA)
    (hlen_rest : a + 1 + restA.length ≤ 17)
    (offV offVOut : Vec17 (Vec16 Nat))
    (hStep : procOuterRowStepNat sym k0Num32 c00Pos c00Neg useClip sig20B gam20B facetPairsB nByRow shift a grpA restA offV = some offVOut) :
    procOuterRowStep base k0Num32 (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs nByRow shift a grpA restA offV = some offVOut := by
  unfold procOuterRowStepNat at hStep
  unfold procOuterRowStep
  let len := 16 * (a + 1)
  let sP1 := Nat.pow 2 (WR_BITS * len)
  let sP2 := sP1 * sP1
  let sP4 := sP2 * sP2
  let sP8 := sP4 * sP4
  let sQ  := Nat.pow 2 (WR_BITS * (3 * len))
  let sh  := Nat.pow 2 (WR_BITS * (len - 1))
  let biasNat := len * SR_NAT * SR_NAT
  let srShift := SR_NAT * shift
  let biasShift := biasNat * shift
  let a16 := buildA16 grpA sP1
  let rSliceA := headGroup grpA
  let sumA : Vec16 Nat := rSliceA.map Prod.snd
  have hdiag_eq := procDiagBlockNat_eq sym base hsym k0Num32 c00Pos c00Neg useClip hc00 hc00_excl
    sig20 gam20 sig20B gam20B hsig hgam facetPairs facetPairsB hfac shift a ha grpA hgrpA offV
  have hloopB_sound := procOuterLoopBNat_sound sym base hsym k0Num32 useClip
    sig20 gam20 gam20B hgam hgamSym facetPairs facetPairsB hfac shift a ha grpA hgrpA
  let diagNat :=
    match Nat.beq a 0 with
    | true =>
      procDiagBlockRow0LoopJ sym c00Pos c00Neg useClip sig20B gam20B facetPairsB
        srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA 16 0
        (Vec16.replicate 0) offV.e0
    | false =>
      let aIdx := a - 1
      let qabDiag := (sym.qabSym.get aIdx).get aIdx
      let s4ColsDiag := buildS4BlockSym sym.s4Canon aIdx aIdx
      let blkFacetsDiag := filterBlockFacetsNat aIdx aIdx facetPairsB
      procDiagBlockAGe1LoopJ s4ColsDiag qabDiag useClip sig20B gam20B blkFacetsDiag
        srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA 16 0
        (Vec16.replicate 0) (offV.get a)
  let qb :=
    if a == 0 then ((0 : Int), ([] : List (Int × Vec16 Vec16I)))
    else
      let aIdx := a - 1
      (base.getQab aIdx aIdx, filterBlockFacets aIdx aIdx facetPairs)
  let diagRef :=
    procDiagBlockLoopP base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
      qb.2 a qb.1 0 0
      ((if a == 0 then 8 else 1) * (if a == 0 then 8 else 1))
      shift biasNat sP1 sQ sh grpA rSliceA 8 0 (Vec16.replicate 0) (offV.get a)
  have hqb_eq : diagRef =
      procDiagBlockLoopP base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
        (if a == 0 then [] else filterBlockFacets (a - 1) (a - 1) facetPairs)
        a (if a == 0 then 0 else base.getQab (a - 1) (a - 1)) 0 0
        ((if a == 0 then 8 else 1) * (if a == 0 then 8 else 1))
        shift biasNat sP1 sQ sh grpA rSliceA 8 0 (Vec16.replicate 0) (offV.get a) := by
    cases a <;> rfl
  change (match procOuterLoopBNat sym k0Num32 useClip gam20B facetPairsB
      a srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA
      (a + 1) restA (nByRow.get a) diagNat.2 offV with
    | none => none
    | some (offAFin, offV') =>
      match checkDiagDomVec16Nat diagNat.1 offAFin with
      | true => some offV'
      | false => none) = some offVOut at hStep
  have hdiag_eq' : diagNat = diagRef := hdiag_eq.trans hqb_eq.symm
  rw [hdiag_eq'] at hStep
  cases hlb : procOuterLoopBNat sym k0Num32 useClip gam20B facetPairsB
      a srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA
      (a + 1) restA (nByRow.get a) diagRef.2 offV with
  | none => rw [hlb] at hStep; contradiction
  | some lbRes =>
    rcases lbRes with ⟨offAFin, offV'⟩
    rw [hlb] at hStep
    dsimp only at hStep
    have hlbEq := hloopB_sound (a + 1) restA (nByRow.get a) diagRef.2 offV (offAFin, offV') (by omega) hlen_rest hrestA hlb
    cases hdom : checkDiagDomVec16Nat diagRef.1 offAFin with
    | false => rw [hdom] at hStep; contradiction
    | true =>
      rw [hdom] at hStep
      injection hStep with hOut
      dsimp only
      dsimp only [diagRef, qb, len, sP1, sQ, sh, biasNat, rSliceA] at hlbEq hdom ⊢
      rw [← hlbEq, ← checkDiagDomVec16Nat_eq, hdom, hOut]
      rfl

theorem procOuterRowsNat_sound
    (sym : SymBaseNat) (base : BaseBlocks34) (hsym : SymBaseRel sym base)
    (k0Num32 : Vec16I) (c00Pos c00Neg : Nat) (useClip : Bool)
    (hc00 : (c00Pos : Int) - (c00Neg : Int) = dot16 k0Num32 k0Num32 - 226)
    (hc00_excl : c00Pos = 0 ∨ c00Neg = 0)
    (sig20 gam20 : Vec16 Vec16I) (sig20B gam20B : Vec16 (Vec16 Nat))
    (hsig : mat16IToBiasedOpt A_BIAS_NAT sig20 = some sig20B)
    (hgam : mat16IToBiasedOpt A_BIAS_NAT gam20 = some gam20B)
    (hgamSym : ∀ i < 16, ∀ j < 16, (gam20.get i).getNat j = (gam20.get j).getNat i)
    (facetPairs : List (Vec16I × Vec16 Vec16I))
    (facetPairsB : List (Vec16I × Vec16 (Vec16 Nat)))
    (hfac : convertFacetsBiased facetPairs = some facetPairsB)
    (nByRow : Vec17 (List (Nat × Nat))) (shift : Nat) :
    ∀ (rem a : Nat) (grps : List (Vec16 PackedRCol)) (offV offVOut : Vec17 (Vec16 Nat)),
      a + grps.length ≤ 17 → RGroupsValid a a grps →
      procOuterRowsNat sym k0Num32 c00Pos c00Neg useClip sig20B gam20B facetPairsB nByRow shift rem a grps offV = some offVOut →
      procOuterRows base k0Num32 (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs nByRow shift rem a grps offV = some offVOut := by
  intro rem
  induction rem with
  | zero => intro a grps offV offVOut _ _ h; exact h
  | succ r ih =>
    intro a grps offV offVOut hlen hvalid h
    cases grps with
    | nil => exact h
    | cons grpA restA =>
      unfold procOuterRowsNat at h
      unfold procOuterRows
      simp only [List.length_cons] at hlen
      cases hs : procOuterRowStepNat sym k0Num32 c00Pos c00Neg useClip sig20B gam20B facetPairsB nByRow shift a grpA restA offV with
      | none => rw [hs] at h; contradiction
      | some offV' =>
        rw [hs] at h
        have hstep := procOuterRowStepNat_sound sym base hsym k0Num32 c00Pos c00Neg useClip hc00 hc00_excl
          sig20 gam20 sig20B gam20B hsig hgam hgamSym facetPairs facetPairsB hfac nByRow shift a (by omega)
          grpA restA hvalid.1 hvalid.2 (by omega) offV offV' hs
        rw [hstep]
        exact ih (a + 1) (restA.map tailGroup) offV' offVOut
          (by simp only [List.length_map]; omega)
          (rGroupsValid_tail hvalid.2 (by omega)) h

end BW16Half2
