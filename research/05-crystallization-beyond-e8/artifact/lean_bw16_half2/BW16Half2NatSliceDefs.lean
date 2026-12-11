/-
  BW16Half2NatSliceDefs.lean
  ==========================
  Pure-Init, lightweight (zero bridge imports) checkpoint & compositional slice
  predicates for `BW16Half2CertKernelNat.checkOrbitCertNat`.

  Splits each orbit into 9 small `decide +kernel` sub-theorems:
    - 4 base-accumulation steps (`6 + 8 + 8 + 8 = 30` paired RM(1,4) supports)
    - 1 unpack + canonical tensor build step (`BaseAccNat -> SymBaseNat`)
    - 4 outer row bands (`3 + 4 + 4 + 6 = 17` outer rows)
  so both Lean 4.36 and Rust `nanoda_bin` flush `m_whnf_core_cache` between phases
  and stay comfortably below 4.0 GiB RSS with 0 swaps.
-/
import BW16Half2CertKernelNat

namespace BW16Half2

def eqSWAR16 (a b : SWAR16) : Bool :=
  Nat.beq a.1 b.1 && Nat.beq a.2 b.2

def eqP2 (a b : P2) : Bool :=
  Nat.beq a.p b.p && Nat.beq a.n b.n

def eqVec16 {α : Type} (eq : α → α → Bool) (a b : Vec16 α) : Bool :=
  eq a.e0 b.e0 && eq a.e1 b.e1 && eq a.e2 b.e2 && eq a.e3 b.e3 &&
  eq a.e4 b.e4 && eq a.e5 b.e5 && eq a.e6 b.e6 && eq a.e7 b.e7 &&
  eq a.e8 b.e8 && eq a.e9 b.e9 && eq a.e10 b.e10 && eq a.e11 b.e11 &&
  eq a.e12 b.e12 && eq a.e13 b.e13 && eq a.e14 b.e14 && eq a.e15 b.e15

def eqBaseAccNat (a b : BaseAccNat) : Bool :=
  eqP2 a.m0Sh b.m0Sh &&
  eqSWAR16 a.gSh b.gSh &&
  eqVec16 eqSWAR16 a.m0 b.m0 &&
  eqVec16 eqSWAR16 a.qab b.qab &&
  eqVec16 (eqVec16 eqSWAR16) a.g3Tri b.g3Tri &&
  eqVec16 eqSWAR16 a.g3Out2 b.g3Out2 &&
  eqSWAR16 a.g3Out3 b.g3Out3 &&
  eqVec16 (eqVec16 (eqVec16 eqSWAR16)) a.s4Tri b.s4Tri &&
  eqVec16 (eqVec16 eqSWAR16) a.s4Out2 b.s4Out2 &&
  eqVec16 eqSWAR16 a.s4Out3 b.s4Out3 &&
  eqSWAR16 a.s4Out4 b.s4Out4

def eqSymBaseNat (a b : SymBaseNat) : Bool :=
  Nat.beq a.m0ShB b.m0ShB &&
  eqVec16 Nat.beq a.gShB b.gShB &&
  eqVec16 (eqVec16 Nat.beq) a.m0Sym b.m0Sym &&
  eqVec16 (eqVec16 Nat.beq) a.qabSym b.qabSym &&
  eqVec16 (eqVec16 (eqVec16 Nat.beq)) a.g3Canon b.g3Canon &&
  eqVec16 (eqVec16 (eqVec16 (eqVec16 Nat.beq))) a.s4Canon b.s4Canon

/-- Sparse upper-triangular serialized checkpoint of `BaseAccNat`. -/
structure PackedBaseAccNat where
  m0Sh   : P2
  gSh    : SWAR16
  m0     : Vec16 SWAR16
  qab    : Vec16 SWAR16
  g3Tri  : List (Nat × Nat × SWAR16)
  g3Out2 : Vec16 SWAR16
  g3Out3 : SWAR16
  s4Tri  : List (Nat × Nat × Nat × SWAR16)
  s4Out2 : List (Nat × Nat × SWAR16)
  s4Out3 : Vec16 SWAR16
  s4Out4 : SWAR16

def unpackBaseAccNat (p : PackedBaseAccNat) : BaseAccNat :=
  let zMat : Vec16 (Vec16 SWAR16) := Vec16.replicate (Vec16.replicate (0, 0))
  let zTri : Vec16 (Vec16 (Vec16 SWAR16)) := Vec16.replicate zMat
  let g3Tri := p.g3Tri.foldl (fun acc (i, j, v) => acc.set i ((acc.get i).set j v)) zMat
  let s4Tri := p.s4Tri.foldl (fun acc (i, j, k, v) =>
    let pl := acc.get i
    let row := pl.get j
    acc.set i (pl.set j (row.set k v))) zTri
  let s4Out2 := p.s4Out2.foldl (fun acc (i, j, v) => acc.set i ((acc.get i).set j v)) zMat
  { m0Sh := p.m0Sh, gSh := p.gSh, m0 := p.m0, qab := p.qab,
    g3Tri := g3Tri, g3Out2 := p.g3Out2, g3Out3 := p.g3Out3,
    s4Tri := s4Tri, s4Out2 := s4Out2, s4Out3 := p.s4Out3, s4Out4 := p.s4Out4 }

def sh60_1 : Nat := Nat.pow 2 60
def sh60_2 : Nat := Nat.pow 2 120
def sh60_4 : Nat := Nat.pow 2 240
def sh60_8 : Nat := Nat.pow 2 480

def unpack16Bin60 (x : Nat) : Vec16 Nat :=
  match Nat.beq x 0 with
  | true => Vec16.replicate 0
  | false =>
    let lo8 := x % sh60_8;  let hi8 := x / sh60_8
    let a04 := lo8 % sh60_4; let a48 := lo8 / sh60_4
    let a8c := hi8 % sh60_4; let acf := hi8 / sh60_4
    let b02 := a04 % sh60_2; let b24 := a04 / sh60_2
    let b46 := a48 % sh60_2; let b68 := a48 / sh60_2
    let b8a := a8c % sh60_2; let bac := a8c / sh60_2
    let bce := acf % sh60_2; let bef := acf / sh60_2
    ⟨b02 % sh60_1, b02 / sh60_1, b24 % sh60_1, b24 / sh60_1,
     b46 % sh60_1, b46 / sh60_1, b68 % sh60_1, b68 / sh60_1,
     b8a % sh60_1, b8a / sh60_1, bac % sh60_1, bac / sh60_1,
     bce % sh60_1, bce / sh60_1, bef % sh60_1, bef / sh60_1⟩

/-- Compact 16×60-bit-packed serialized checkpoint of `SymBaseNat`. -/
structure PackedSymBaseNat where
  m0ShB   : Nat
  gShB    : Nat
  m0Sym   : Vec16 Nat
  qabSym  : Vec16 Nat
  g3Canon : List (Nat × Nat × Nat)
  s4Canon : List (Nat × Nat × Nat × Nat)

def unpackSymBaseNat (p : PackedSymBaseNat) : SymBaseNat :=
  let zVec : Vec16 Nat := Vec16.replicate 0
  let zMat : Vec16 (Vec16 Nat) := Vec16.replicate zVec
  let zTri : Vec16 (Vec16 (Vec16 Nat)) := Vec16.replicate zMat
  let z4   : Vec16 (Vec16 (Vec16 (Vec16 Nat))) := Vec16.replicate zTri
  let g3Canon := p.g3Canon.foldl (fun acc (x, y, pk) =>
    acc.set x ((acc.get x).set y (unpack16Bin60 pk))) zTri
  let s4Canon := p.s4Canon.foldl (fun acc (w, x, y, pk) =>
    let pl := acc.get w
    let m := pl.get x
    acc.set w (pl.set x (m.set y (unpack16Bin60 pk)))) z4
  { m0ShB := p.m0ShB,
    gShB := unpack16Bin60 p.gShB,
    m0Sym := p.m0Sym.map unpack16Bin60,
    qabSym := p.qabSym.map unpack16Bin60,
    g3Canon := g3Canon,
    s4Canon := s4Canon }

def supNatP0 : List (Vec8 Nat × Vec8 Nat) := rm14SupportsPaired.take 6
def supNatP1 : List (Vec8 Nat × Vec8 Nat) := (rm14SupportsPaired.drop 6).take 8
def supNatP2 : List (Vec8 Nat × Vec8 Nat) := (rm14SupportsPaired.drop 14).take 8
def supNatP3 : List (Vec8 Nat × Vec8 Nat) := rm14SupportsPaired.drop 22

def sliceKModOf (k0Num32 : Vec16I) : Vec16 Nat :=
  ⟨mod32Int k0Num32.c0,  mod32Int k0Num32.c1,  mod32Int k0Num32.c2,  mod32Int k0Num32.c3,
   mod32Int k0Num32.c4,  mod32Int k0Num32.c5,  mod32Int k0Num32.c6,  mod32Int k0Num32.c7,
   mod32Int k0Num32.c8,  mod32Int k0Num32.c9,  mod32Int k0Num32.c10, mod32Int k0Num32.c11,
   mod32Int k0Num32.c12, mod32Int k0Num32.c13, mod32Int k0Num32.c14, mod32Int k0Num32.c15⟩

def checkBaseNatStep0 (k0Num32 : Vec16I) (a0 : PackedBaseAccNat) : Bool :=
  let kMod := sliceKModOf k0Num32
  let kNeg := kMod.map negMod32
  match buildR8PairsNatLoopI kMod kNeg 15 0 BaseAccNat.empty with
  | none => false
  | some stP =>
    match foldlOpt (buildSupportCombinedFast kMod kNeg) supNatP0 stP with
    | none => false
    | some out => eqBaseAccNat out (unpackBaseAccNat a0)

def checkBaseNatStep1 (k0Num32 : Vec16I) (a0 a1 : PackedBaseAccNat) : Bool :=
  let kMod := sliceKModOf k0Num32
  let kNeg := kMod.map negMod32
  match foldlOpt (buildSupportCombinedFast kMod kNeg) supNatP1 (unpackBaseAccNat a0) with
  | none => false
  | some out => eqBaseAccNat out (unpackBaseAccNat a1)

def checkBaseNatStep2 (k0Num32 : Vec16I) (a1 a2 : PackedBaseAccNat) : Bool :=
  let kMod := sliceKModOf k0Num32
  let kNeg := kMod.map negMod32
  match foldlOpt (buildSupportCombinedFast kMod kNeg) supNatP2 (unpackBaseAccNat a1) with
  | none => false
  | some out => eqBaseAccNat out (unpackBaseAccNat a2)

def checkBaseNatStep3 (k0Num32 : Vec16I) (a2 aFull : PackedBaseAccNat) : Bool :=
  let kMod := sliceKModOf k0Num32
  let kNeg := kMod.map negMod32
  match foldlOpt (buildSupportCombinedFast kMod kNeg) supNatP3 (unpackBaseAccNat a2) with
  | none => false
  | some out => eqBaseAccNat out (unpackBaseAccNat aFull)

def buildSymFromAccNat (q : BaseAccNat) : Option SymBaseNat :=
  match Nat.ble q.m0Sh.n PB_BIAS_NAT with
  | false => none
  | true =>
    let m0ShB := q.m0Sh.p + PB_BIAS_NAT - q.m0Sh.n
    match unpack1SwarBiased q.gSh, unpack1Vec16 q.m0, unpack1Vec16 q.qab,
          unpack1MatUpper q.g3Tri 16 0 (Vec16.replicate zeroBiasedMat16),
          unpack1Vec16 q.g3Out2, unpack1SwarBiased q.g3Out3,
          unpack1S4TriUpper q.s4Tri 16 0 (Vec16.replicate (Vec16.replicate zeroBiasedMat16)),
          unpack1MatUpper q.s4Out2 16 0 (Vec16.replicate zeroBiasedMat16),
          unpack1Vec16 q.s4Out3, unpack1SwarBiased q.s4Out4 with
    | some gShB, some m0U, some qabU, some g3TriU, some g3O2U, some g3O3U,
      some s4TriU, some s4O2U, some s4O3U, some s4O4U =>
      let bu : BaseUnpacked := { g3Tri := g3TriU, g3Out2 := g3O2U, g3Out3 := g3O3U, s4Tri := s4TriU, s4Out2 := s4O2U, s4Out3 := s4O3U, s4Out4 := s4O4U }
      let g3C := buildG3CanonLoopX bu 16 0 (Vec16.replicate (Vec16.replicate (Vec16.replicate 0)))
      let s4C := buildS4CanonLoopW bu 16 0 (Vec16.replicate (Vec16.replicate (Vec16.replicate (Vec16.replicate 0))))
      some { m0ShB := m0ShB, gShB := gShB, m0Sym := symMat16Fast m0U, qabSym := symMat16Fast qabU, g3Canon := g3C, s4Canon := s4C }
    | _, _, _, _, _, _, _, _, _, _ => none

def checkBuildSymFromAcc (aFull : PackedBaseAccNat) (symP : PackedSymBaseNat) : Bool :=
  match buildSymFromAccNat (unpackBaseAccNat aFull) with
  | none => false
  | some sym => eqSymBaseNat sym (unpackSymBaseNat symP)

def checkNatBodyBand (cert : OrbitCert) (symP : PackedSymBaseNat)
    (aStart rem : Nat) (offIn offExpected : Vec17 (Vec16 Nat)) : Bool :=
  match checkK0InL5 cert.k0Num32 && Nat.ble (2 * cert.bRBits) 35 with
  | false => false
  | true =>
    let gamOpt : Option (Vec16 Vec16I) :=
      match cert.useClip with | true => matMulATA16Opt cert.aGamPacked | false => some zeroMat16I
    match matMulATA16Opt cert.aSigPacked, gamOpt,
          buildFacetPairs cert.facets, groupNBlocks cert.nBlocksPacked, packAllRCols cert.rColsChunks with
    | some sig20, some gam20, some facetPairs, some nByRow, some rAll =>
      match mat16IToBiasedOpt A_BIAS_NAT sig20, mat16IToBiasedOpt A_BIAS_NAT gam20,
            convertFacetsBiased facetPairs with
      | some sig20B, some gam20B, some facetPairsB =>
        let (c00Pos, c00Neg) :=
          match dot16 cert.k0Num32 cert.k0Num32 - 226 with
          | Int.ofNat k => (k, 0)
          | Int.negSucc k => (0, k + 1)
        let shift : Nat := Nat.pow 2 (35 - 2 * cert.bRBits)
        match procOuterRowsNat (unpackSymBaseNat symP) cert.k0Num32 c00Pos c00Neg cert.useClip
                sig20B gam20B facetPairsB nByRow shift rem aStart (peelRAll aStart rAll) offIn with
        | none => false
        | some offOut => eqVec17Nat offOut offExpected
      | _, _, _ => false
    | _, _, _, _, _ => false

def checkNatBodyLastBand (cert : OrbitCert) (symP : PackedSymBaseNat)
    (aStart rem : Nat) (offIn : Vec17 (Vec16 Nat)) : Bool :=
  match checkK0InL5 cert.k0Num32 && Nat.ble (2 * cert.bRBits) 35 with
  | false => false
  | true =>
    let gamOpt : Option (Vec16 Vec16I) :=
      match cert.useClip with | true => matMulATA16Opt cert.aGamPacked | false => some zeroMat16I
    match matMulATA16Opt cert.aSigPacked, gamOpt,
          buildFacetPairs cert.facets, groupNBlocks cert.nBlocksPacked, packAllRCols cert.rColsChunks with
    | some sig20, some gam20, some facetPairs, some nByRow, some rAll =>
      match mat16IToBiasedOpt A_BIAS_NAT sig20, mat16IToBiasedOpt A_BIAS_NAT gam20,
            convertFacetsBiased facetPairs with
      | some sig20B, some gam20B, some facetPairsB =>
        let (c00Pos, c00Neg) :=
          match dot16 cert.k0Num32 cert.k0Num32 - 226 with
          | Int.ofNat k => (k, 0)
          | Int.negSucc k => (0, k + 1)
        let shift : Nat := Nat.pow 2 (35 - 2 * cert.bRBits)
        (procOuterRowsNat (unpackSymBaseNat symP) cert.k0Num32 c00Pos c00Neg cert.useClip
          sig20B gam20B facetPairsB nByRow shift rem aStart (peelRAll aStart rAll) offIn).isSome
      | _, _, _ => false
    | _, _, _, _, _ => false

end BW16Half2
