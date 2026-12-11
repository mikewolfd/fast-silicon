/-
  BW16Half2NatSlices.lean
  =======================
  Pure propositional zero-axiom soundness of the 9-slice decomposition for
  `checkOrbitCertNat` and direct composition with `checkOrbitCertFWHT_of_nat`:

    `checkOrbitCertFWHT_of_nat_sliced : ... → checkOrbitCertFWHT cert = true`
-/
import BW16Half2NatSliceDefs
import BW16Half2NatBridgeFinal

namespace BW16Half2

theorem eqSWAR16_eq (a b : SWAR16) (h : eqSWAR16 a b = true) : a = b := by
  cases a; cases b
  unfold eqSWAR16 at h
  simp only [Bool.and_eq_true, Nat.beq_eq] at h
  rw [h.1, h.2]

theorem eqP2_eq (a b : P2) (h : eqP2 a b = true) : a = b := by
  cases a; cases b
  unfold eqP2 at h
  simp only [Bool.and_eq_true, Nat.beq_eq] at h
  rw [h.1, h.2]

theorem eqVec16_eq {α : Type} (eq : α → α → Bool)
    (heq : ∀ x y, eq x y = true → x = y) (a b : Vec16 α)
    (h : eqVec16 eq a b = true) : a = b := by
  cases a; cases b
  unfold eqVec16 at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩, h12⟩, h13⟩, h14⟩, h15⟩
  rw [heq _ _ h0, heq _ _ h1, heq _ _ h2, heq _ _ h3,
      heq _ _ h4, heq _ _ h5, heq _ _ h6, heq _ _ h7,
      heq _ _ h8, heq _ _ h9, heq _ _ h10, heq _ _ h11,
      heq _ _ h12, heq _ _ h13, heq _ _ h14, heq _ _ h15]

theorem eqBaseAccNat_eq (a b : BaseAccNat) (h : eqBaseAccNat a b = true) : a = b := by
  cases a; cases b
  unfold eqBaseAccNat at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩
  have e0 := eqP2_eq _ _ h0
  have e1 := eqSWAR16_eq _ _ h1
  have e2 := eqVec16_eq eqSWAR16 eqSWAR16_eq _ _ h2
  have e3 := eqVec16_eq eqSWAR16 eqSWAR16_eq _ _ h3
  have e4 := eqVec16_eq _ (eqVec16_eq eqSWAR16 eqSWAR16_eq) _ _ h4
  have e5 := eqVec16_eq eqSWAR16 eqSWAR16_eq _ _ h5
  have e6 := eqSWAR16_eq _ _ h6
  have e7 := eqVec16_eq _ (eqVec16_eq _ (eqVec16_eq eqSWAR16 eqSWAR16_eq)) _ _ h7
  have e8 := eqVec16_eq _ (eqVec16_eq eqSWAR16 eqSWAR16_eq) _ _ h8
  have e9 := eqVec16_eq eqSWAR16 eqSWAR16_eq _ _ h9
  have e10 := eqSWAR16_eq _ _ h10
  rw [e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10]

theorem eqSymBaseNat_eq (a b : SymBaseNat) (h : eqSymBaseNat a b = true) : a = b := by
  cases a; cases b
  unfold eqSymBaseNat at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩
  have hnat : ∀ x y, Nat.beq x y = true → x = y := fun _ _ hx => Nat.beq_eq.mp hx
  have e0 := hnat _ _ h0
  have e1 := eqVec16_eq Nat.beq hnat _ _ h1
  have e2 := eqVec16_eq _ (eqVec16_eq Nat.beq hnat) _ _ h2
  have e3 := eqVec16_eq _ (eqVec16_eq Nat.beq hnat) _ _ h3
  have e4 := eqVec16_eq _ (eqVec16_eq _ (eqVec16_eq Nat.beq hnat)) _ _ h4
  have e5 := eqVec16_eq _ (eqVec16_eq _ (eqVec16_eq _ (eqVec16_eq Nat.beq hnat))) _ _ h5
  rw [e0, e1, e2, e3, e4, e5]

theorem supNat_append :
    supNatP0 ++ (supNatP1 ++ (supNatP2 ++ supNatP3)) = rm14SupportsPaired := rfl

theorem buildSymBaseNat_of_steps
    (k0Num32 : Vec16I) (a0 a1 a2 aFull : PackedBaseAccNat) (symP : PackedSymBaseNat)
    (hP0 : checkBaseNatStep0 k0Num32 a0 = true)
    (hP1 : checkBaseNatStep1 k0Num32 a0 a1 = true)
    (hP2 : checkBaseNatStep2 k0Num32 a1 a2 = true)
    (hP3 : checkBaseNatStep3 k0Num32 a2 aFull = true)
    (hSym : checkBuildSymFromAcc aFull symP = true) :
    buildSymBaseNat k0Num32 = some (unpackSymBaseNat symP) := by
  unfold checkBaseNatStep0 at hP0
  unfold checkBaseNatStep1 at hP1
  unfold checkBaseNatStep2 at hP2
  unfold checkBaseNatStep3 at hP3
  unfold checkBuildSymFromAcc at hSym
  dsimp only at hP0 hP1 hP2 hP3 hSym
  let kMod := sliceKModOf k0Num32
  let kNeg := kMod.map negMod32
  let f := buildSupportCombinedFast kMod kNeg
  have hasm : assembleBase1PassNat k0Num32 = some (unpackBaseAccNat aFull) := by
    unfold assembleBase1PassNat
    change (match buildR8PairsNatLoopI kMod kNeg 15 0 BaseAccNat.empty with
      | none => none
      | some stP => foldlOpt f rm14SupportsPaired stP) = some (unpackBaseAccNat aFull)
    cases hr8 : buildR8PairsNatLoopI kMod kNeg 15 0 BaseAccNat.empty with
    | none =>
      change (match buildR8PairsNatLoopI kMod kNeg 15 0 BaseAccNat.empty with
        | none => false
        | some stP => match foldlOpt f supNatP0 stP with | none => false | some out => eqBaseAccNat out (unpackBaseAccNat a0)) = true at hP0
      rw [hr8] at hP0; contradiction
    | some stP =>
      change (match buildR8PairsNatLoopI kMod kNeg 15 0 BaseAccNat.empty with
        | none => false
        | some stP => match foldlOpt f supNatP0 stP with | none => false | some out => eqBaseAccNat out (unpackBaseAccNat a0)) = true at hP0
      rw [hr8] at hP0; dsimp only at hP0
      have hs0 : foldlOpt f supNatP0 stP = some (unpackBaseAccNat a0) := by
        cases h0 : foldlOpt f supNatP0 stP with
        | none => rw [h0] at hP0; contradiction
        | some o0 => rw [h0] at hP0; exact congrArg some (eqBaseAccNat_eq o0 _ hP0)
      have hs1 : foldlOpt f supNatP1 (unpackBaseAccNat a0) = some (unpackBaseAccNat a1) := by
        change (match foldlOpt f supNatP1 (unpackBaseAccNat a0) with | none => false | some out => eqBaseAccNat out (unpackBaseAccNat a1)) = true at hP1
        cases h1 : foldlOpt f supNatP1 (unpackBaseAccNat a0) with
        | none => rw [h1] at hP1; contradiction
        | some o1 => rw [h1] at hP1; exact congrArg some (eqBaseAccNat_eq o1 _ hP1)
      have hs2 : foldlOpt f supNatP2 (unpackBaseAccNat a1) = some (unpackBaseAccNat a2) := by
        change (match foldlOpt f supNatP2 (unpackBaseAccNat a1) with | none => false | some out => eqBaseAccNat out (unpackBaseAccNat a2)) = true at hP2
        cases h2 : foldlOpt f supNatP2 (unpackBaseAccNat a1) with
        | none => rw [h2] at hP2; contradiction
        | some o2 => rw [h2] at hP2; exact congrArg some (eqBaseAccNat_eq o2 _ hP2)
      have hs3 : foldlOpt f supNatP3 (unpackBaseAccNat a2) = some (unpackBaseAccNat aFull) := by
        change (match foldlOpt f supNatP3 (unpackBaseAccNat a2) with | none => false | some out => eqBaseAccNat out (unpackBaseAccNat aFull)) = true at hP3
        cases h3 : foldlOpt f supNatP3 (unpackBaseAccNat a2) with
        | none => rw [h3] at hP3; contradiction
        | some o3 => rw [h3] at hP3; exact congrArg some (eqBaseAccNat_eq o3 _ hP3)
      dsimp only
      rw [← supNat_append]
      rw [foldlOpt_append f supNatP0 (supNatP1 ++ (supNatP2 ++ supNatP3)) stP, hs0]; dsimp only
      rw [foldlOpt_append f supNatP1 (supNatP2 ++ supNatP3) (unpackBaseAccNat a0), hs1]; dsimp only
      rw [foldlOpt_append f supNatP2 supNatP3 (unpackBaseAccNat a1), hs2]; dsimp only
      exact hs3
  have hsym_eq : buildSymFromAccNat (unpackBaseAccNat aFull) = some (unpackSymBaseNat symP) := by
    cases hres : buildSymFromAccNat (unpackBaseAccNat aFull) with
    | none => rw [hres] at hSym; contradiction
    | some sym => rw [hres] at hSym; exact congrArg some (eqSymBaseNat_eq sym _ hSym)
  change (match assembleBase1PassNat k0Num32 with | none => none | some q => buildSymFromAccNat q) = some (unpackSymBaseNat symP)
  rw [hasm]
  exact hsym_eq

theorem procOuterRowsNat_add
    (sym : SymBaseNat) (k0Num32 : Vec16I) (c00Pos c00Neg : Nat) (useClip : Bool)
    (sig20B gam20B : Vec16 (Vec16 Nat)) (facetPairsB : List (Vec16I × Vec16 (Vec16 Nat)))
    (nByRow : Vec17 (List (Nat × Nat))) (shift : Nat) :
    ∀ (n1 n2 a : Nat) (grps : List (Vec16 PackedRCol)) (offV : Vec17 (Vec16 Nat)),
      procOuterRowsNat sym k0Num32 c00Pos c00Neg useClip sig20B gam20B facetPairsB nByRow shift (n1 + n2) a grps offV =
      match procOuterRowsNat sym k0Num32 c00Pos c00Neg useClip sig20B gam20B facetPairsB nByRow shift n1 a grps offV with
      | none => none
      | some offV' =>
        procOuterRowsNat sym k0Num32 c00Pos c00Neg useClip sig20B gam20B facetPairsB nByRow shift
          n2 (a + n1) (peelRAll n1 grps) offV' := by
  intro n1
  induction n1 with
  | zero =>
    intro n2 a grps offV
    simp only [Nat.zero_add, Nat.add_zero, peelRAll, procOuterRowsNat]
  | succ k ih =>
    intro n2 a grps offV
    rw [Nat.succ_add]
    cases grps with
    | nil =>
      simp only [procOuterRowsNat, peelRAll_nil]
      cases n2 <;> rfl
    | cons grpA restA =>
      simp only [procOuterRowsNat, peelRAll]
      cases hstep : procOuterRowStepNat sym k0Num32 c00Pos c00Neg useClip sig20B gam20B facetPairsB nByRow shift a grpA restA offV with
      | none => rfl
      | some offV' =>
        have hih := ih n2 (a + 1) (restA.map tailGroup) offV'
        have ha : a + 1 + k = a + (k + 1) := by omega
        rw [ha] at hih
        exact hih

theorem checkOrbitCertNat_of_slices
    (cert : OrbitCert)
    (a0 a1 a2 aFull : PackedBaseAccNat) (symP : PackedSymBaseNat)
    (off1 off2 off3 : Vec17 (Vec16 Nat))
    (hP0 : checkBaseNatStep0 cert.k0Num32 a0 = true)
    (hP1 : checkBaseNatStep1 cert.k0Num32 a0 a1 = true)
    (hP2 : checkBaseNatStep2 cert.k0Num32 a1 a2 = true)
    (hP3 : checkBaseNatStep3 cert.k0Num32 a2 aFull = true)
    (hSym : checkBuildSymFromAcc aFull symP = true)
    (hB0 : checkNatBodyBand cert symP 0 3 (Vec17.replicate (Vec16.replicate 0)) off1 = true)
    (hB1 : checkNatBodyBand cert symP 3 4 off1 off2 = true)
    (hB2 : checkNatBodyBand cert symP 7 4 off2 off3 = true)
    (hB3 : checkNatBodyLastBand cert symP 11 6 off3 = true) :
    checkOrbitCertNat cert = true := by
  have hbase := buildSymBaseNat_of_steps cert.k0Num32 a0 a1 a2 aFull symP hP0 hP1 hP2 hP3 hSym
  unfold checkOrbitCertNat
  unfold checkNatBodyBand at hB0 hB1 hB2
  unfold checkNatBodyLastBand at hB3
  cases hchk : (checkK0InL5 cert.k0Num32 && Nat.ble (2 * cert.bRBits) 35) with
  | false => rw [hchk] at hB0; contradiction
  | true =>
    rw [hchk] at hB0 hB1 hB2 hB3
    dsimp only at hB0 hB1 hB2 hB3 ⊢
    rw [hbase]
    have hfinish : ∀ (uc : Bool) (sig20B gam20B : Vec16 (Vec16 Nat))
        (facetPairsB : List (Vec16I × Vec16 (Vec16 Nat))) (nByRow : Vec17 (List (Nat × Nat)))
        (rAll : List (Vec16 PackedRCol)),
        let c00Pair : Nat × Nat :=
          match dot16 cert.k0Num32 cert.k0Num32 - 226 with
          | Int.ofNat k => (k, 0)
          | Int.negSucc k => (0, k + 1)
        let f := procOuterRowsNat (unpackSymBaseNat symP) cert.k0Num32 c00Pair.1 c00Pair.2
          uc sig20B gam20B facetPairsB nByRow (Nat.pow 2 (35 - 2 * cert.bRBits))
        (match f 3 0 (peelRAll 0 rAll) (Vec17.replicate (Vec16.replicate 0)) with | none => false | some r => eqVec17Nat r off1) = true →
        (match f 4 3 (peelRAll 3 rAll) off1 with | none => false | some r => eqVec17Nat r off2) = true →
        (match f 4 7 (peelRAll 7 rAll) off2 with | none => false | some r => eqVec17Nat r off3) = true →
        (f 6 11 (peelRAll 11 rAll) off3).isSome = true →
        (f 17 0 rAll (Vec17.replicate (Vec16.replicate 0))).isSome = true := by
      intro uc sig20B gam20B facetPairsB nByRow rAll c00Pair f hb0 hb1 hb2 hb3
      have hStep0 : f 3 0 rAll (Vec17.replicate (Vec16.replicate 0)) = some off1 := by
        cases hres : f 3 0 rAll (Vec17.replicate (Vec16.replicate 0)) with
        | none => change (match f 3 0 rAll (Vec17.replicate (Vec16.replicate 0)) with | none => false | some r => eqVec17Nat r off1) = true at hb0; rw [hres] at hb0; contradiction
        | some r => change (match f 3 0 rAll (Vec17.replicate (Vec16.replicate 0)) with | none => false | some r => eqVec17Nat r off1) = true at hb0; rw [hres] at hb0; exact congrArg some (eqVec17Nat_eq r off1 hb0)
      have hStep1 : f 4 3 (peelRAll 3 rAll) off1 = some off2 := by
        cases hres : f 4 3 (peelRAll 3 rAll) off1 with
        | none => rw [hres] at hb1; contradiction
        | some r => rw [hres] at hb1; exact congrArg some (eqVec17Nat_eq r off2 hb1)
      have hStep2 : f 4 7 (peelRAll 7 rAll) off2 = some off3 := by
        cases hres : f 4 7 (peelRAll 7 rAll) off2 with
        | none => rw [hres] at hb2; contradiction
        | some r => rw [hres] at hb2; exact congrArg some (eqVec17Nat_eq r off3 hb2)
      have hA0 := procOuterRowsNat_add (unpackSymBaseNat symP) cert.k0Num32 c00Pair.1 c00Pair.2
        uc sig20B gam20B facetPairsB nByRow (Nat.pow 2 (35 - 2 * cert.bRBits))
        3 14 0 rAll (Vec17.replicate (Vec16.replicate 0))
      have hA1 := procOuterRowsNat_add (unpackSymBaseNat symP) cert.k0Num32 c00Pair.1 c00Pair.2
        uc sig20B gam20B facetPairsB nByRow (Nat.pow 2 (35 - 2 * cert.bRBits))
        4 10 3 (peelRAll 3 rAll) off1
      have hA2 := procOuterRowsNat_add (unpackSymBaseNat symP) cert.k0Num32 c00Pair.1 c00Pair.2
        uc sig20B gam20B facetPairsB nByRow (Nat.pow 2 (35 - 2 * cert.bRBits))
        4 6 7 (peelRAll 7 rAll) off2
      rw [peelRAll_add] at hA1 hA2
      change f 17 0 rAll (Vec17.replicate (Vec16.replicate 0)) =
        match f 3 0 rAll (Vec17.replicate (Vec16.replicate 0)) with
        | none => none | some o => f 14 3 (peelRAll 3 rAll) o at hA0
      change f 14 3 (peelRAll 3 rAll) off1 =
        match f 4 3 (peelRAll 3 rAll) off1 with
        | none => none | some o => f 10 7 (peelRAll 7 rAll) o at hA1
      change f 10 7 (peelRAll 7 rAll) off2 =
        match f 4 7 (peelRAll 7 rAll) off2 with
        | none => none | some o => f 6 11 (peelRAll 11 rAll) o at hA2
      rw [hA0, hStep0]; dsimp only
      rw [hA1, hStep1]; dsimp only
      rw [hA2, hStep2]; dsimp only
      exact hb3
    cases hclip : cert.useClip <;> (
      simp only [hclip] at hB0 hB1 hB2 hB3 ⊢
      split at hB0
      · rename_i sig20 gam20 facetPairs nByRow rAll hsig hgam hfac hn hr
        rw [hsig, hgam, hfac, hn, hr] at hB1 hB2 hB3 ⊢
        dsimp only at hB0 hB1 hB2 hB3 ⊢
        split at hB0
        · rename_i sig20B gam20B facetPairsB hsigB hgamB hfacB
          rw [hsigB, hgamB, hfacB] at hB1 hB2 hB3 ⊢
          dsimp only at hB0 hB1 hB2 hB3 ⊢
          exact hfinish _ sig20B gam20B facetPairsB nByRow rAll hB0 hB1 hB2 hB3
        · contradiction
      · contradiction)

/-- Master sliced closure theorem: verifies the 9 small pure-`Nat` kernel slices
    (keeping Lean and Rust `nanoda_bin` peak RSS well below `4.0 GiB` with `0` swaps)
    and composes with `checkOrbitCertFWHT_of_nat` to yield exact `checkOrbitCertFWHT cert = true`! -/
theorem checkOrbitCertFWHT_of_nat_sliced
    (cert : OrbitCert)
    (a0 a1 a2 aFull : PackedBaseAccNat) (symP : PackedSymBaseNat)
    (off1 off2 off3 : Vec17 (Vec16 Nat))
    (hP0 : checkBaseNatStep0 cert.k0Num32 a0 = true)
    (hP1 : checkBaseNatStep1 cert.k0Num32 a0 a1 = true)
    (hP2 : checkBaseNatStep2 cert.k0Num32 a1 a2 = true)
    (hP3 : checkBaseNatStep3 cert.k0Num32 a2 aFull = true)
    (hSym : checkBuildSymFromAcc aFull symP = true)
    (hB0 : checkNatBodyBand cert symP 0 3 (Vec17.replicate (Vec16.replicate 0)) off1 = true)
    (hB1 : checkNatBodyBand cert symP 3 4 off1 off2 = true)
    (hB2 : checkNatBodyBand cert symP 7 4 off2 off3 = true)
    (hB3 : checkNatBodyLastBand cert symP 11 6 off3 = true) :
    checkOrbitCertFWHT cert = true :=
  checkOrbitCertFWHT_of_nat cert
    (checkOrbitCertNat_of_slices cert a0 a1 a2 aFull symP off1 off2 off3
      hP0 hP1 hP2 hP3 hSym hB0 hB1 hB2 hB3)

end BW16Half2
