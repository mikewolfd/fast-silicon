/-
  LeechT8Core.lean
  ================
  Pure-`Init` (ZERO Mathlib imports!) exact-integer core definitions for Paper #5
  Leech Lattice `Λ₂₄ = (1/√8) Λ₂₄^int` on `T₈ = (1/8) Λ₂₄`:
    1. Flat 24D integer vectors `Vec24I` with exact inner product `dot24`.
    2. Extended binary Golay code `G₂₄` via exact systematic `[I₁₂ | P₁₂]` generator
       basis (doubly-even, self-dual, 4,096 codewords, all-ones codeword included),
       plus `golayWeight_dvd_4`, `golay_self_dual`, and `isInGolay24_sound`.
    3. First-principles Conway-Sloane integer Leech lattice `InLeechInt` and
       decidable membership `isInLeechInt` with `isInLeechInt_sound`.
    4. Exact `P = 8` phase map `phase8`, dyadic zero-MC Dawson-Sankoff boxes,
       and all 20 verbatim `BW₁₆`-Half2 universal exact-dyadic (`D_ENV = 2¹⁴`)
       1D quadratic envelopes (`envR4Min/Max` on `[-1/4, 1/4]`, `envR6Min/Max` on `[-3/8, 3/8]`).
    5. Canonical constructive 98,280-vector half-shell `R₄⁺` (`552` Shape-1 +
       `759 × 64` Shape-2 octad vectors + `2048 × 24` Shape-3 half-Golay vectors).
-/
import Init

namespace LeechT8

/-! ### 1. Exact 24D Integer Vectors (`Vec24I`) -/

structure Vec24I where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int
  c4 : Int
  c5 : Int
  c6 : Int
  c7 : Int
  c8 : Int
  c9 : Int
  c10 : Int
  c11 : Int
  c12 : Int
  c13 : Int
  c14 : Int
  c15 : Int
  c16 : Int
  c17 : Int
  c18 : Int
  c19 : Int
  c20 : Int
  c21 : Int
  c22 : Int
  c23 : Int
  deriving Repr, DecidableEq

def Vec24I.zero : Vec24I :=
  ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩

def Vec24I.get (v : Vec24I) (i : Fin 24) : Int :=
  match i.val with
  | 0 => v.c0 | 1 => v.c1 | 2 => v.c2 | 3 => v.c3
  | 4 => v.c4 | 5 => v.c5 | 6 => v.c6 | 7 => v.c7
  | 8 => v.c8 | 9 => v.c9 | 10 => v.c10 | 11 => v.c11
  | 12 => v.c12 | 13 => v.c13 | 14 => v.c14 | 15 => v.c15
  | 16 => v.c16 | 17 => v.c17 | 18 => v.c18 | 19 => v.c19
  | 20 => v.c20 | 21 => v.c21 | 22 => v.c22 | _ => v.c23

def Vec24I.getNat (v : Vec24I) (i : Nat) : Int :=
  match i with
  | 0 => v.c0 | 1 => v.c1 | 2 => v.c2 | 3 => v.c3
  | 4 => v.c4 | 5 => v.c5 | 6 => v.c6 | 7 => v.c7
  | 8 => v.c8 | 9 => v.c9 | 10 => v.c10 | 11 => v.c11
  | 12 => v.c12 | 13 => v.c13 | 14 => v.c14 | 15 => v.c15
  | 16 => v.c16 | 17 => v.c17 | 18 => v.c18 | 19 => v.c19
  | 20 => v.c20 | 21 => v.c21 | 22 => v.c22 | 23 => v.c23
  | _ => 0

def Vec24I.ofFn (f : Fin 24 → Int) : Vec24I :=
  ⟨f ⟨0, by decide⟩, f ⟨1, by decide⟩, f ⟨2, by decide⟩, f ⟨3, by decide⟩, f ⟨4, by decide⟩, f ⟨5, by decide⟩,
   f ⟨6, by decide⟩, f ⟨7, by decide⟩, f ⟨8, by decide⟩, f ⟨9, by decide⟩, f ⟨10, by decide⟩, f ⟨11, by decide⟩,
   f ⟨12, by decide⟩, f ⟨13, by decide⟩, f ⟨14, by decide⟩, f ⟨15, by decide⟩, f ⟨16, by decide⟩, f ⟨17, by decide⟩,
   f ⟨18, by decide⟩, f ⟨19, by decide⟩, f ⟨20, by decide⟩, f ⟨21, by decide⟩, f ⟨22, by decide⟩, f ⟨23, by decide⟩⟩

theorem Vec24I.get_ofFn (f : Fin 24 → Int) (i : Fin 24) :
    (Vec24I.ofFn f).get i = f i := by
  rcases i with ⟨v, hv⟩
  match v, hv with
  | 0, _ => rfl
  | 1, _ => rfl
  | 2, _ => rfl
  | 3, _ => rfl
  | 4, _ => rfl
  | 5, _ => rfl
  | 6, _ => rfl
  | 7, _ => rfl
  | 8, _ => rfl
  | 9, _ => rfl
  | 10, _ => rfl
  | 11, _ => rfl
  | 12, _ => rfl
  | 13, _ => rfl
  | 14, _ => rfl
  | 15, _ => rfl
  | 16, _ => rfl
  | 17, _ => rfl
  | 18, _ => rfl
  | 19, _ => rfl
  | 20, _ => rfl
  | 21, _ => rfl
  | 22, _ => rfl
  | 23, _ => rfl
  | _ + 24, hv => exact absurd hv (by omega)

def Vec24I.add (u v : Vec24I) : Vec24I :=
  ⟨u.c0 + v.c0, u.c1 + v.c1, u.c2 + v.c2, u.c3 + v.c3, u.c4 + v.c4, u.c5 + v.c5,
   u.c6 + v.c6, u.c7 + v.c7, u.c8 + v.c8, u.c9 + v.c9, u.c10 + v.c10, u.c11 + v.c11,
   u.c12 + v.c12, u.c13 + v.c13, u.c14 + v.c14, u.c15 + v.c15, u.c16 + v.c16, u.c17 + v.c17,
   u.c18 + v.c18, u.c19 + v.c19, u.c20 + v.c20, u.c21 + v.c21, u.c22 + v.c22, u.c23 + v.c23⟩

def Vec24I.sub (u v : Vec24I) : Vec24I :=
  ⟨u.c0 - v.c0, u.c1 - v.c1, u.c2 - v.c2, u.c3 - v.c3, u.c4 - v.c4, u.c5 - v.c5,
   u.c6 - v.c6, u.c7 - v.c7, u.c8 - v.c8, u.c9 - v.c9, u.c10 - v.c10, u.c11 - v.c11,
   u.c12 - v.c12, u.c13 - v.c13, u.c14 - v.c14, u.c15 - v.c15, u.c16 - v.c16, u.c17 - v.c17,
   u.c18 - v.c18, u.c19 - v.c19, u.c20 - v.c20, u.c21 - v.c21, u.c22 - v.c22, u.c23 - v.c23⟩

def Vec24I.smul (a : Int) (v : Vec24I) : Vec24I :=
  ⟨a * v.c0, a * v.c1, a * v.c2, a * v.c3, a * v.c4, a * v.c5,
   a * v.c6, a * v.c7, a * v.c8, a * v.c9, a * v.c10, a * v.c11,
   a * v.c12, a * v.c13, a * v.c14, a * v.c15, a * v.c16, a * v.c17,
   a * v.c18, a * v.c19, a * v.c20, a * v.c21, a * v.c22, a * v.c23⟩

def Vec24I.neg (v : Vec24I) : Vec24I := Vec24I.smul (-1) v

def Vec24I.coordSum (v : Vec24I) : Int :=
  v.c0 + v.c1 + v.c2 + v.c3 + v.c4 + v.c5 + v.c6 + v.c7 +
  v.c8 + v.c9 + v.c10 + v.c11 + v.c12 + v.c13 + v.c14 + v.c15 +
  v.c16 + v.c17 + v.c18 + v.c19 + v.c20 + v.c21 + v.c22 + v.c23

def Vec24I.beq (u v : Vec24I) : Bool :=
  ((u.c0 == v.c0 && u.c1 == v.c1) && (u.c2 == v.c2 && u.c3 == v.c3)) &&
  ((u.c4 == v.c4 && u.c5 == v.c5) && (u.c6 == v.c6 && u.c7 == v.c7)) &&
  ((u.c8 == v.c8 && u.c9 == v.c9) && (u.c10 == v.c10 && u.c11 == v.c11)) &&
  ((u.c12 == v.c12 && u.c13 == v.c13) && (u.c14 == v.c14 && u.c15 == v.c15)) &&
  ((u.c16 == v.c16 && u.c17 == v.c17) && (u.c18 == v.c18 && u.c19 == v.c19)) &&
  ((u.c20 == v.c20 && u.c21 == v.c21) && (u.c22 == v.c22 && u.c23 == v.c23))

theorem Vec24I.eq_of_beq {u v : Vec24I} (h : u.beq v = true) : u = v := by
  cases u; cases v
  unfold Vec24I.beq at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, ⟨h2, h3⟩⟩, ⟨⟨h4, h5⟩, ⟨h6, h7⟩⟩⟩, ⟨⟨h8, h9⟩, ⟨h10, h11⟩⟩⟩,
                 ⟨⟨h12, h13⟩, ⟨h14, h15⟩⟩⟩, ⟨⟨h16, h17⟩, ⟨h18, h19⟩⟩⟩, ⟨⟨h20, h21⟩, ⟨h22, h23⟩⟩⟩
  simp only [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11,
             h12, h13, h14, h15, h16, h17, h18, h19, h20, h21, h22, h23]

def dot24 (u v : Vec24I) : Int :=
  u.c0 * v.c0 + u.c1 * v.c1 + u.c2 * v.c2 + u.c3 * v.c3 + u.c4 * v.c4 + u.c5 * v.c5 +
  u.c6 * v.c6 + u.c7 * v.c7 + u.c8 * v.c8 + u.c9 * v.c9 + u.c10 * v.c10 + u.c11 * v.c11 +
  u.c12 * v.c12 + u.c13 * v.c13 + u.c14 * v.c14 + u.c15 * v.c15 + u.c16 * v.c16 + u.c17 * v.c17 +
  u.c18 * v.c18 + u.c19 * v.c19 + u.c20 * v.c20 + u.c21 * v.c21 + u.c22 * v.c22 + u.c23 * v.c23

/-! ### 2. Extended Binary Golay Code `G₂₄` (`[I₁₂ | P₁₂]` Systematic Basis) -/

/-- Exact 24-bit generator rows of the extended binary Golay code `G₂₄` in systematic
    RREF `[I₁₂ | P₁₂]` form (identical 4,096 codewords to `build_g24_tables`). -/
def golayBasisMask (r : Nat) : Nat :=
  match r with
  | 0 => 11415553
  | 1 => 14442498
  | 2 => 1503236
  | 3 => 3006472
  | 4 => 6012944
  | 5 => 10072096
  | 6 => 11755584
  | 7 => 15122560
  | 8 => 6533376
  | 9 => 15290880
  | 10 => 8164352
  | _ => 14096384

/-- Exact 2^k lookup for `k < 24` (avoids `Nat.pow` inside tight bit loops). -/
def pow2_24 (k : Nat) : Nat :=
  match k with
  | 0 => 1 | 1 => 2 | 2 => 4 | 3 => 8 | 4 => 16 | 5 => 32
  | 6 => 64 | 7 => 128 | 8 => 256 | 9 => 512 | 10 => 1024 | 11 => 2048
  | 12 => 4096 | 13 => 8192 | 14 => 16384 | 15 => 32768 | 16 => 65536 | 17 => 131072
  | 18 => 262144 | 19 => 524288 | 20 => 1048576 | 21 => 2097152 | 22 => 4194304 | 23 => 8388608
  | _ => 0

def bitAt (m : Nat) (i : Nat) : Bool :=
  ((m / pow2_24 i) % 2) == 1

/-- Bit `i` of Golay generator row `r` (`r < 12`, `i < 24`). -/
def golayBasisBit (r : Nat) (i : Nat) : Bool :=
  bitAt (golayBasisMask r) i

/-- Bit `i` of the Golay codeword indexed by `u : Fin 4096` (12-bit combination of basis rows). -/
def golayGenBit (u : Nat) (i : Nat) : Bool :=
  (((if bitAt u 0 && golayBasisBit 0 i then 1 else 0) +
    (if bitAt u 1 && golayBasisBit 1 i then 1 else 0) +
    (if bitAt u 2 && golayBasisBit 2 i then 1 else 0) +
    (if bitAt u 3 && golayBasisBit 3 i then 1 else 0) +
    (if bitAt u 4 && golayBasisBit 4 i then 1 else 0) +
    (if bitAt u 5 && golayBasisBit 5 i then 1 else 0) +
    (if bitAt u 6 && golayBasisBit 6 i then 1 else 0) +
    (if bitAt u 7 && golayBasisBit 7 i then 1 else 0) +
    (if bitAt u 8 && golayBasisBit 8 i then 1 else 0) +
    (if bitAt u 9 && golayBasisBit 9 i then 1 else 0) +
    (if bitAt u 10 && golayBasisBit 10 i then 1 else 0) +
    (if bitAt u 11 && golayBasisBit 11 i then 1 else 0)) % 2) == 1

/-- Exact membership in the extended binary Golay code `G₂₄ ⊂ (Fin 24 → Bool)`. -/
def InGolay24 (c : Fin 24 → Bool) : Prop :=
  ∃ u : Fin 4096, ∀ i : Fin 24, c i = golayGenBit u.val i.val

/-- Extract the unique 12-bit systematic index from bits `0..11`. -/
def extractLow12 (c : Fin 24 → Bool) : Nat :=
  (if c ⟨0, by decide⟩ then 1 else 0) +
  (if c ⟨1, by decide⟩ then 2 else 0) +
  (if c ⟨2, by decide⟩ then 4 else 0) +
  (if c ⟨3, by decide⟩ then 8 else 0) +
  (if c ⟨4, by decide⟩ then 16 else 0) +
  (if c ⟨5, by decide⟩ then 32 else 0) +
  (if c ⟨6, by decide⟩ then 64 else 0) +
  (if c ⟨7, by decide⟩ then 128 else 0) +
  (if c ⟨8, by decide⟩ then 256 else 0) +
  (if c ⟨9, by decide⟩ then 512 else 0) +
  (if c ⟨10, by decide⟩ then 1024 else 0) +
  (if c ⟨11, by decide⟩ then 2048 else 0)

theorem extractLow12_lt (c : Fin 24 → Bool) : extractLow12 c < 4096 := by
  unfold extractLow12
  have h0 : (if c ⟨0, by decide⟩ then 1 else 0) ≤ 1 := by split <;> omega
  have h1 : (if c ⟨1, by decide⟩ then 2 else 0) ≤ 2 := by split <;> omega
  have h2 : (if c ⟨2, by decide⟩ then 4 else 0) ≤ 4 := by split <;> omega
  have h3 : (if c ⟨3, by decide⟩ then 8 else 0) ≤ 8 := by split <;> omega
  have h4 : (if c ⟨4, by decide⟩ then 16 else 0) ≤ 16 := by split <;> omega
  have h5 : (if c ⟨5, by decide⟩ then 32 else 0) ≤ 32 := by split <;> omega
  have h6 : (if c ⟨6, by decide⟩ then 64 else 0) ≤ 64 := by split <;> omega
  have h7 : (if c ⟨7, by decide⟩ then 128 else 0) ≤ 128 := by split <;> omega
  have h8 : (if c ⟨8, by decide⟩ then 256 else 0) ≤ 256 := by split <;> omega
  have h9 : (if c ⟨9, by decide⟩ then 512 else 0) ≤ 512 := by split <;> omega
  have h10 : (if c ⟨10, by decide⟩ then 1024 else 0) ≤ 1024 := by split <;> omega
  have h11 : (if c ⟨11, by decide⟩ then 2048 else 0) ≤ 2048 := by split <;> omega
  omega

/-- Decidable O(1) Golay membership check via systematic `[I₁₂ | P₁₂]` reconstruction. -/
def isInGolay24 (c : Fin 24 → Bool) : Bool :=
  let u := extractLow12 c
  (c ⟨0, by decide⟩ == golayGenBit u 0) &&
  (c ⟨1, by decide⟩ == golayGenBit u 1) &&
  (c ⟨2, by decide⟩ == golayGenBit u 2) &&
  (c ⟨3, by decide⟩ == golayGenBit u 3) &&
  (c ⟨4, by decide⟩ == golayGenBit u 4) &&
  (c ⟨5, by decide⟩ == golayGenBit u 5) &&
  (c ⟨6, by decide⟩ == golayGenBit u 6) &&
  (c ⟨7, by decide⟩ == golayGenBit u 7) &&
  (c ⟨8, by decide⟩ == golayGenBit u 8) &&
  (c ⟨9, by decide⟩ == golayGenBit u 9) &&
  (c ⟨10, by decide⟩ == golayGenBit u 10) &&
  (c ⟨11, by decide⟩ == golayGenBit u 11) &&
  (c ⟨12, by decide⟩ == golayGenBit u 12) &&
  (c ⟨13, by decide⟩ == golayGenBit u 13) &&
  (c ⟨14, by decide⟩ == golayGenBit u 14) &&
  (c ⟨15, by decide⟩ == golayGenBit u 15) &&
  (c ⟨16, by decide⟩ == golayGenBit u 16) &&
  (c ⟨17, by decide⟩ == golayGenBit u 17) &&
  (c ⟨18, by decide⟩ == golayGenBit u 18) &&
  (c ⟨19, by decide⟩ == golayGenBit u 19) &&
  (c ⟨20, by decide⟩ == golayGenBit u 20) &&
  (c ⟨21, by decide⟩ == golayGenBit u 21) &&
  (c ⟨22, by decide⟩ == golayGenBit u 22) &&
  (c ⟨23, by decide⟩ == golayGenBit u 23)

theorem isInGolay24_sound (c : Fin 24 → Bool) (h : isInGolay24 c = true) : InGolay24 c := by
  refine ⟨⟨extractLow12 c, extractLow12_lt c⟩, ?_⟩
  unfold isInGolay24 at h
  dsimp only at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  intro i
  rcases i with ⟨v, hv⟩
  match v, hv with
  | 0, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  | 1, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 2, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 3, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 4, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 5, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 6, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 7, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 8, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 9, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 10, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 11, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 12, _ => exact h.1.1.1.1.1.1.1.1.1.1.1.2
  | 13, _ => exact h.1.1.1.1.1.1.1.1.1.1.2
  | 14, _ => exact h.1.1.1.1.1.1.1.1.1.2
  | 15, _ => exact h.1.1.1.1.1.1.1.1.2
  | 16, _ => exact h.1.1.1.1.1.1.1.2
  | 17, _ => exact h.1.1.1.1.1.1.2
  | 18, _ => exact h.1.1.1.1.1.2
  | 19, _ => exact h.1.1.1.1.2
  | 20, _ => exact h.1.1.1.2
  | 21, _ => exact h.1.1.2
  | 22, _ => exact h.1.2
  | 23, _ => exact h.2
  | _ + 24, hv => exact absurd hv (by omega)

/-- Hamming weight of a 24-bit vector. -/
def boolWeight24 (c : Fin 24 → Bool) : Nat :=
  (if c ⟨0, by decide⟩ then 1 else 0) + (if c ⟨1, by decide⟩ then 1 else 0) + (if c ⟨2, by decide⟩ then 1 else 0) + (if c ⟨3, by decide⟩ then 1 else 0) + (if c ⟨4, by decide⟩ then 1 else 0) + (if c ⟨5, by decide⟩ then 1 else 0) + (if c ⟨6, by decide⟩ then 1 else 0) + (if c ⟨7, by decide⟩ then 1 else 0) +
  (if c ⟨8, by decide⟩ then 1 else 0) + (if c ⟨9, by decide⟩ then 1 else 0) + (if c ⟨10, by decide⟩ then 1 else 0) + (if c ⟨11, by decide⟩ then 1 else 0) + (if c ⟨12, by decide⟩ then 1 else 0) + (if c ⟨13, by decide⟩ then 1 else 0) + (if c ⟨14, by decide⟩ then 1 else 0) + (if c ⟨15, by decide⟩ then 1 else 0) +
  (if c ⟨16, by decide⟩ then 1 else 0) + (if c ⟨17, by decide⟩ then 1 else 0) + (if c ⟨18, by decide⟩ then 1 else 0) + (if c ⟨19, by decide⟩ then 1 else 0) + (if c ⟨20, by decide⟩ then 1 else 0) + (if c ⟨21, by decide⟩ then 1 else 0) + (if c ⟨22, by decide⟩ then 1 else 0) + (if c ⟨23, by decide⟩ then 1 else 0)

/-- Integer dot product of two 24-bit indicator vectors. -/
def boolDot24 (c d : Fin 24 → Bool) : Nat :=
  (if c ⟨0, by decide⟩ && d ⟨0, by decide⟩ then 1 else 0) + (if c ⟨1, by decide⟩ && d ⟨1, by decide⟩ then 1 else 0) + (if c ⟨2, by decide⟩ && d ⟨2, by decide⟩ then 1 else 0) + (if c ⟨3, by decide⟩ && d ⟨3, by decide⟩ then 1 else 0) + (if c ⟨4, by decide⟩ && d ⟨4, by decide⟩ then 1 else 0) + (if c ⟨5, by decide⟩ && d ⟨5, by decide⟩ then 1 else 0) +
  (if c ⟨6, by decide⟩ && d ⟨6, by decide⟩ then 1 else 0) + (if c ⟨7, by decide⟩ && d ⟨7, by decide⟩ then 1 else 0) + (if c ⟨8, by decide⟩ && d ⟨8, by decide⟩ then 1 else 0) + (if c ⟨9, by decide⟩ && d ⟨9, by decide⟩ then 1 else 0) + (if c ⟨10, by decide⟩ && d ⟨10, by decide⟩ then 1 else 0) + (if c ⟨11, by decide⟩ && d ⟨11, by decide⟩ then 1 else 0) +
  (if c ⟨12, by decide⟩ && d ⟨12, by decide⟩ then 1 else 0) + (if c ⟨13, by decide⟩ && d ⟨13, by decide⟩ then 1 else 0) + (if c ⟨14, by decide⟩ && d ⟨14, by decide⟩ then 1 else 0) + (if c ⟨15, by decide⟩ && d ⟨15, by decide⟩ then 1 else 0) + (if c ⟨16, by decide⟩ && d ⟨16, by decide⟩ then 1 else 0) + (if c ⟨17, by decide⟩ && d ⟨17, by decide⟩ then 1 else 0) +
  (if c ⟨18, by decide⟩ && d ⟨18, by decide⟩ then 1 else 0) + (if c ⟨19, by decide⟩ && d ⟨19, by decide⟩ then 1 else 0) + (if c ⟨20, by decide⟩ && d ⟨20, by decide⟩ then 1 else 0) + (if c ⟨21, by decide⟩ && d ⟨21, by decide⟩ then 1 else 0) + (if c ⟨22, by decide⟩ && d ⟨22, by decide⟩ then 1 else 0) + (if c ⟨23, by decide⟩ && d ⟨23, by decide⟩ then 1 else 0)

def golayRowFn (r : Nat) : Fin 24 → Bool := fun i => golayBasisBit r i.val

theorem golayBasis_weight_mod4 : ∀ r : Fin 12, boolWeight24 (golayRowFn r.val) % 4 = 0 := by
  decide +kernel

theorem golayBasis_pairwise_even : ∀ r s : Fin 12, boolDot24 (golayRowFn r.val) (golayRowFn s.val) % 2 = 0 := by
  decide +kernel

theorem golay_all_ones_bits : ∀ i : Fin 24, golayGenBit 4095 i.val = true := by
  decide +kernel

theorem golay_all_ones : InGolay24 (fun _ => true) :=
  ⟨⟨4095, by decide⟩, fun i => (golay_all_ones_bits i).symm⟩

private theorem nat_lin_comb {a1 b1 c1 d1 a2 b2 c2 d2 : Nat}
    (h1 : a1 + 2 * b1 = c1 + d1) (h2 : a2 + 2 * b2 = c2 + d2) :
    (a1 + a2) + 2 * (b1 + b2) = (c1 + c2) + (d1 + d2) := by omega

private theorem boolWeight24_xor_mod4 (a b : Fin 24 → Bool)
    (ha : boolWeight24 a % 4 = 0) (hb : boolWeight24 b % 4 = 0)
    (hab : boolDot24 a b % 2 = 0) :
    boolWeight24 (fun i => xor (a i) (b i)) % 4 = 0 := by
  have hpt : ∀ x y : Bool,
      (if xor x y then (1 : Nat) else 0) + 2 * (if x && y then 1 else 0) =
        (if x then 1 else 0) + (if y then 1 else 0) := by
    intro x y; cases x <;> cases y <;> rfl
  have hsum : boolWeight24 (fun i => xor (a i) (b i)) + 2 * boolDot24 a b =
      boolWeight24 a + boolWeight24 b := by
    unfold boolWeight24 boolDot24
    dsimp only
    let s := hpt (a ⟨0, by decide⟩) (b ⟨0, by decide⟩)
    let s := nat_lin_comb s (hpt (a ⟨1, by decide⟩) (b ⟨1, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨2, by decide⟩) (b ⟨2, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨3, by decide⟩) (b ⟨3, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨4, by decide⟩) (b ⟨4, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨5, by decide⟩) (b ⟨5, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨6, by decide⟩) (b ⟨6, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨7, by decide⟩) (b ⟨7, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨8, by decide⟩) (b ⟨8, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨9, by decide⟩) (b ⟨9, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨10, by decide⟩) (b ⟨10, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨11, by decide⟩) (b ⟨11, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨12, by decide⟩) (b ⟨12, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨13, by decide⟩) (b ⟨13, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨14, by decide⟩) (b ⟨14, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨15, by decide⟩) (b ⟨15, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨16, by decide⟩) (b ⟨16, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨17, by decide⟩) (b ⟨17, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨18, by decide⟩) (b ⟨18, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨19, by decide⟩) (b ⟨19, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨20, by decide⟩) (b ⟨20, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨21, by decide⟩) (b ⟨21, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨22, by decide⟩) (b ⟨22, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨23, by decide⟩) (b ⟨23, by decide⟩))
    exact s
  omega

private theorem boolDot24_xor_left_mod2 (a b c : Fin 24 → Bool)
    (hac : boolDot24 a c % 2 = 0) (hbc : boolDot24 b c % 2 = 0) :
    boolDot24 (fun i => xor (a i) (b i)) c % 2 = 0 := by
  have hpt : ∀ x y z : Bool,
      (if xor x y && z then (1 : Nat) else 0) + 2 * (if x && y && z then 1 else 0) =
        (if x && z then 1 else 0) + (if y && z then 1 else 0) := by
    intro x y z; cases x <;> cases y <;> cases z <;> rfl
  have hsum : ∃ k : Nat, boolDot24 (fun i => xor (a i) (b i)) c + 2 * k =
      boolDot24 a c + boolDot24 b c := by
    unfold boolDot24
    dsimp only
    let s := hpt (a ⟨0, by decide⟩) (b ⟨0, by decide⟩) (c ⟨0, by decide⟩)
    let s := nat_lin_comb s (hpt (a ⟨1, by decide⟩) (b ⟨1, by decide⟩) (c ⟨1, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨2, by decide⟩) (b ⟨2, by decide⟩) (c ⟨2, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨3, by decide⟩) (b ⟨3, by decide⟩) (c ⟨3, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨4, by decide⟩) (b ⟨4, by decide⟩) (c ⟨4, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨5, by decide⟩) (b ⟨5, by decide⟩) (c ⟨5, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨6, by decide⟩) (b ⟨6, by decide⟩) (c ⟨6, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨7, by decide⟩) (b ⟨7, by decide⟩) (c ⟨7, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨8, by decide⟩) (b ⟨8, by decide⟩) (c ⟨8, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨9, by decide⟩) (b ⟨9, by decide⟩) (c ⟨9, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨10, by decide⟩) (b ⟨10, by decide⟩) (c ⟨10, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨11, by decide⟩) (b ⟨11, by decide⟩) (c ⟨11, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨12, by decide⟩) (b ⟨12, by decide⟩) (c ⟨12, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨13, by decide⟩) (b ⟨13, by decide⟩) (c ⟨13, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨14, by decide⟩) (b ⟨14, by decide⟩) (c ⟨14, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨15, by decide⟩) (b ⟨15, by decide⟩) (c ⟨15, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨16, by decide⟩) (b ⟨16, by decide⟩) (c ⟨16, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨17, by decide⟩) (b ⟨17, by decide⟩) (c ⟨17, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨18, by decide⟩) (b ⟨18, by decide⟩) (c ⟨18, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨19, by decide⟩) (b ⟨19, by decide⟩) (c ⟨19, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨20, by decide⟩) (b ⟨20, by decide⟩) (c ⟨20, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨21, by decide⟩) (b ⟨21, by decide⟩) (c ⟨21, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨22, by decide⟩) (b ⟨22, by decide⟩) (c ⟨22, by decide⟩))
    let s := nat_lin_comb s (hpt (a ⟨23, by decide⟩) (b ⟨23, by decide⟩) (c ⟨23, by decide⟩))
    exact ⟨_, s⟩
  rcases hsum with ⟨_, hk⟩
  omega

private def golayPrefixBit (u : Nat) : Nat → Nat → Bool
  | 0, _ => false
  | k + 1, i => xor (golayPrefixBit u k i) (bitAt u k && golayBasisBit k i)

private theorem golayPrefixBit_12 (u : Nat) (i : Nat) :
    golayPrefixBit u 12 i = golayGenBit u i := by
  unfold golayGenBit
  simp only [golayPrefixBit]
  -- Both compute the mod-2 parity of the 12 basis terms
  have hstep : ∀ (b : Bool) (n : Nat),
      xor ((n % 2) == 1) b = (((n + (if b then 1 else 0)) % 2) == 1) := by
    intro b n
    have hmod : n % 2 = 0 ∨ n % 2 = 1 := by omega
    rcases hmod with h0 | h1
    · have h1' : (n + 1) % 2 = 1 := by omega
      cases b <;> simp [h0, h1']
    · have h0' : (n + 1) % 2 = 0 := by omega
      cases b <;> simp [h1, h0']
  have hbase : ∀ (b : Bool), xor false b = (((if b then 1 else 0) % 2) == 1) := by
    intro b; cases b <;> rfl
  rw [hbase]
  repeat rw [hstep]

private theorem golayPrefix_props (u : Nat) (k : Nat) (hk : k ≤ 12) :
    boolWeight24 (fun i => golayPrefixBit u k i.val) % 4 = 0 ∧
    (∀ s : Fin 12, boolDot24 (fun i => golayPrefixBit u k i.val) (golayRowFn s.val) % 2 = 0) := by
  induction k with
  | zero =>
    refine ⟨by rfl, ?_⟩
    intro s; simp [golayPrefixBit, boolDot24]
  | succ k ih =>
    rcases ih (by omega) with ⟨hw, hd⟩
    have hk12 : k < 12 := by omega
    by_cases hb : bitAt u k = true
    · have hfn : (fun i : Fin 24 => golayPrefixBit u (k + 1) i.val) =
          (fun i : Fin 24 => xor (golayPrefixBit u k i.val) (golayRowFn k i)) := by
        funext i; simp [golayPrefixBit, golayRowFn, hb]
      rw [hfn]
      refine ⟨boolWeight24_xor_mod4 _ _ hw (golayBasis_weight_mod4 ⟨k, hk12⟩) (hd ⟨k, hk12⟩), ?_⟩
      intro s
      exact boolDot24_xor_left_mod2 _ _ _ (hd s) (golayBasis_pairwise_even ⟨k, hk12⟩ s)
    · have hbf : bitAt u k = false := by cases h : bitAt u k <;> simp_all
      have hfn : (fun i : Fin 24 => golayPrefixBit u (k + 1) i.val) =
          (fun i : Fin 24 => golayPrefixBit u k i.val) := by
        funext i; simp [golayPrefixBit, hbf]
      rw [hfn]; exact ⟨hw, hd⟩

/-- Every Golay `G₂₄` codeword has Hamming weight divisible by 4 (doubly-even!). -/
theorem golay_weight_dvd_4 {c : Fin 24 → Bool} (hc : InGolay24 c) :
    boolWeight24 c % 4 = 0 := by
  rcases hc with ⟨u, hu⟩
  have hfn : c = (fun i : Fin 24 => golayPrefixBit u.val 12 i.val) := by
    funext i; rw [hu i, golayPrefixBit_12]
  rw [hfn]
  exact (golayPrefix_props u.val 12 (Nat.le_refl 12)).1

private theorem boolDot24_symm (a b : Fin 24 → Bool) : boolDot24 a b = boolDot24 b a := by
  unfold boolDot24; simp only [Bool.and_comm]

/-- Every pair of Golay `G₂₄` codewords is orthogonal mod 2 (self-dual!). -/
theorem golay_self_dual {c d : Fin 24 → Bool} (hc : InGolay24 c) (hd : InGolay24 d) :
    boolDot24 c d % 2 = 0 := by
  rcases hc with ⟨u, hu⟩
  rcases hd with ⟨v, hv⟩
  have hcEq : c = (fun i : Fin 24 => golayPrefixBit u.val 12 i.val) := by
    funext i; rw [hu i, golayPrefixBit_12]
  have hrow : ∀ s : Fin 12, boolDot24 c (golayRowFn s.val) % 2 = 0 := by
    rw [hcEq]; exact (golayPrefix_props u.val 12 (Nat.le_refl 12)).2
  have hstep : ∀ k ≤ 12, boolDot24 (fun i => golayPrefixBit v.val k i.val) c % 2 = 0 := by
    intro k hk
    induction k with
    | zero => simp [golayPrefixBit, boolDot24]
    | succ k ih =>
      have hk12 : k < 12 := by omega
      by_cases hb : bitAt v.val k = true
      · have hfn : (fun i : Fin 24 => golayPrefixBit v.val (k + 1) i.val) =
            (fun i : Fin 24 => xor (golayPrefixBit v.val k i.val) (golayRowFn k i)) := by
          funext i; simp [golayPrefixBit, golayRowFn, hb]
        rw [hfn]
        have hrc : boolDot24 (golayRowFn k) c % 2 = 0 := by
          rw [boolDot24_symm]; exact hrow ⟨k, hk12⟩
        exact boolDot24_xor_left_mod2 _ _ _ (ih (by omega)) hrc
      · have hbf : bitAt v.val k = false := by cases h : bitAt v.val k <;> simp_all
        have hfn : (fun i : Fin 24 => golayPrefixBit v.val (k + 1) i.val) =
            (fun i : Fin 24 => golayPrefixBit v.val k i.val) := by
          funext i; simp [golayPrefixBit, hbf]
        rw [hfn]; exact ih (by omega)
  have hdEq : d = (fun i : Fin 24 => golayPrefixBit v.val 12 i.val) := by
    funext i; rw [hv i, golayPrefixBit_12]
  rw [hdEq, boolDot24_symm]
  exact hstep 12 (Nat.le_refl 12)

/-- Complement closes `G₂₄`: if `c ∈ G₂₄` then `fun i => !c i ∈ G₂₄` (since `1²⁴ ∈ G₂₄`). -/
theorem golay_complement {c : Fin 24 → Bool} (hc : InGolay24 c) :
    InGolay24 (fun i => !(c i)) := by
  rcases hc with ⟨u, hu⟩
  refine ⟨⟨4095 - u.val, by omega⟩, ?_⟩
  intro i
  dsimp only
  rw [hu i]
  -- For `u < 4096`, `bitAt (4095 - u) r = !(bitAt u r)` for all `r < 12`
  have hbit_aux : ∀ p : Nat,
      ((4095 - u.val) / p) % 2 + (u.val / p) % 2 = 1 →
      (((4095 - u.val) / p) % 2 == 1) = !((u.val / p) % 2 == 1) := by
    intro p hp
    have hm : (u.val / p) % 2 = 0 ∨ (u.val / p) % 2 = 1 := by omega
    rcases hm with h0 | h1
    · have h1' : ((4095 - u.val) / p) % 2 = 1 := by omega
      simp [h0, h1']
    · have h0' : ((4095 - u.val) / p) % 2 = 0 := by omega
      simp [h1, h0']
  have hbit : ∀ r < 12, bitAt (4095 - u.val) r = !(bitAt u.val r) := by
    intro r hr
    have hu4096 : u.val < 4096 := u.isLt
    unfold bitAt
    match r, hr with
    | 0, _ => exact hbit_aux 1 (by omega)
    | 1, _ => exact hbit_aux 2 (by omega)
    | 2, _ => exact hbit_aux 4 (by omega)
    | 3, _ => exact hbit_aux 8 (by omega)
    | 4, _ => exact hbit_aux 16 (by omega)
    | 5, _ => exact hbit_aux 32 (by omega)
    | 6, _ => exact hbit_aux 64 (by omega)
    | 7, _ => exact hbit_aux 128 (by omega)
    | 8, _ => exact hbit_aux 256 (by omega)
    | 9, _ => exact hbit_aux 512 (by omega)
    | 10, _ => exact hbit_aux 1024 (by omega)
    | 11, _ => exact hbit_aux 2048 (by omega)
    | _ + 12, hr => exact absurd hr (by omega)
  have hsum_all := golay_all_ones_bits i
  unfold golayGenBit at hsum_all ⊢
  have h4095 : ∀ r < 12, bitAt 4095 r = true := by
    intro r hr; match r, hr with
    | 0, _ => rfl
    | 1, _ => rfl
    | 2, _ => rfl
    | 3, _ => rfl
    | 4, _ => rfl
    | 5, _ => rfl
    | 6, _ => rfl
    | 7, _ => rfl
    | 8, _ => rfl
    | 9, _ => rfl
    | 10, _ => rfl
    | 11, _ => rfl
    | _ + 12, hr => exact absurd hr (by omega)
  rw [hbit 0 (by decide)]
  have hb0 := h4095 0 (by decide)
  rw [hbit 1 (by decide)]
  have hb1 := h4095 1 (by decide)
  rw [hbit 2 (by decide)]
  have hb2 := h4095 2 (by decide)
  rw [hbit 3 (by decide)]
  have hb3 := h4095 3 (by decide)
  rw [hbit 4 (by decide)]
  have hb4 := h4095 4 (by decide)
  rw [hbit 5 (by decide)]
  have hb5 := h4095 5 (by decide)
  rw [hbit 6 (by decide)]
  have hb6 := h4095 6 (by decide)
  rw [hbit 7 (by decide)]
  have hb7 := h4095 7 (by decide)
  rw [hbit 8 (by decide)]
  have hb8 := h4095 8 (by decide)
  rw [hbit 9 (by decide)]
  have hb9 := h4095 9 (by decide)
  rw [hbit 10 (by decide)]
  have hb10 := h4095 10 (by decide)
  rw [hbit 11 (by decide)]
  have hb11 := h4095 11 (by decide)
  simp only [hb0, hb1, hb2, hb3, hb4, hb5, hb6, hb7, hb8, hb9, hb10, hb11, Bool.true_and] at hsum_all
  -- Each term `r` satisfies `(if !a && g then 1 else 0) + (if a && g then 1 else 0) = (if g then 1 else 0)`
  have hpair : ∀ a g : Bool, (if (!a && g) = true then (1 : Nat) else 0) + (if (a && g) = true then 1 else 0) = (if g = true then 1 else 0) := by
    intro a g; cases a <;> cases g <;> rfl
  have hadd2 : ∀ {a1 b1 c1 a2 b2 c2 : Nat}, a1 + b1 = c1 → a2 + b2 = c2 → (a1 + a2) + (b1 + b2) = c1 + c2 := by
    intros; omega
  let htot := hpair (bitAt u.val 0) (golayBasisBit 0 i.val)
  let htot := hadd2 htot (hpair (bitAt u.val 1) (golayBasisBit 1 i.val))
  let htot := hadd2 htot (hpair (bitAt u.val 2) (golayBasisBit 2 i.val))
  let htot := hadd2 htot (hpair (bitAt u.val 3) (golayBasisBit 3 i.val))
  let htot := hadd2 htot (hpair (bitAt u.val 4) (golayBasisBit 4 i.val))
  let htot := hadd2 htot (hpair (bitAt u.val 5) (golayBasisBit 5 i.val))
  let htot := hadd2 htot (hpair (bitAt u.val 6) (golayBasisBit 6 i.val))
  let htot := hadd2 htot (hpair (bitAt u.val 7) (golayBasisBit 7 i.val))
  let htot := hadd2 htot (hpair (bitAt u.val 8) (golayBasisBit 8 i.val))
  let htot := hadd2 htot (hpair (bitAt u.val 9) (golayBasisBit 9 i.val))
  let htot := hadd2 htot (hpair (bitAt u.val 10) (golayBasisBit 10 i.val))
  let htot := hadd2 htot (hpair (bitAt u.val 11) (golayBasisBit 11 i.val))
  simp only [beq_iff_eq] at hsum_all
  have hfin : ∀ a b c : Nat, a + b = c → c % 2 = 1 →
      (!(b % 2 == 1)) = ((a % 2) == 1) := by
    intro a b c hab hc
    have hm : b % 2 = 0 ∨ b % 2 = 1 := by omega
    rcases hm with h0 | h1
    · have ha1 : a % 2 = 1 := by omega
      simp [h0, ha1]
    · have ha0 : a % 2 = 0 := by omega
      simp [h1, ha0]
  exact hfin _ _ _ htot hsum_all

/-! ### 3. First-Principles Integer Leech Lattice `Λ₂₄^int` (`Λ₂₄ = (1/√8) Λ₂₄^int`) -/

/-- Standard Conway-Sloane integer Leech lattice `Λ₂₄^int ⊂ ℤ²⁴`:
    all coordinates share parity `m ∈ {0, 1}`, `((v_i - m)/2) mod 2` lies in `G₂₄`,
    and `∑ v_i ≡ 4m (mod 8)`. Unimodular Leech is `Λ₂₄ = (1/√8) Λ₂₄^int`. -/
def InLeechInt (v : Vec24I) : Prop :=
  ∃ (m : Bool) (c : Fin 24 → Bool) (q : Vec24I),
    InGolay24 c ∧
    (∀ i : Fin 24, v.get i = (if m then 1 else 0) + 2 * (if c i then 1 else 0) + 4 * q.get i) ∧
    ∃ k : Int, v.coordSum - 4 * (if m then 1 else 0) = 8 * k

/-- Fast decidable membership predicate for `Λ₂₄^int`. -/
def isInLeechInt (v : Vec24I) : Bool :=
  let m : Bool := (v.c0 % 2) != 0
  let mI : Int := if m then 1 else 0
  let c : Fin 24 → Bool := fun i => (((v.get i - mI) / 2) % 2) != 0
  let q : Vec24I := Vec24I.ofFn (fun i => (v.get i - mI - 2 * (if c i then 1 else 0)) / 4)
  let recon : Vec24I := Vec24I.ofFn (fun i => mI + 2 * (if c i then 1 else 0) + 4 * q.get i)
  let k : Int := (v.coordSum - 4 * mI) / 8
  isInGolay24 c && v.beq recon && (v.coordSum - 4 * mI == 8 * k)

theorem isInLeechInt_sound (v : Vec24I) (h : isInLeechInt v = true) : InLeechInt v := by
  unfold isInLeechInt at h
  dsimp only at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨hgol, hrec⟩, hsum⟩
  let m : Bool := (v.c0 % 2) != 0
  let mI : Int := if m then 1 else 0
  let c : Fin 24 → Bool := fun i => (((v.get i - mI) / 2) % 2) != 0
  let q : Vec24I := Vec24I.ofFn (fun i => (v.get i - mI - 2 * (if c i then 1 else 0)) / 4)
  refine ⟨m, c, q, isInGolay24_sound c hgol, ?_, ⟨(v.coordSum - 4 * mI) / 8, hsum⟩⟩
  have hv := Vec24I.eq_of_beq hrec
  intro i
  conv => lhs; rw [hv]
  exact Vec24I.get_ofFn _ i

/-! ### 4. Exact `P = 8` Phase Map, Dyadic Boxes & 20 Universal Quadratic Envelopes -/

def D_C : Int := 16384
def D_ENV : Int := 16384
def N_R4 : Nat := 98280
def R0_CLIP_NUM64 : Int := 677
def CO0_ORDER : Nat := 8315553613086720000

/-- Exact `P = 8` phase index `r = ((v · k₀) / 8) mod 8 ∈ Fin 8` (using Euclidean `emod`). -/
def phase8 (v k0 : Vec24I) : Fin 8 :=
  ⟨Int.toNat (((dot24 v k0) / 8) % 8), by
    have h1 : 0 ≤ ((dot24 v k0) / 8) % 8 := Int.emod_nonneg _ (by decide)
    have h2 : ((dot24 v k0) / 8) % 8 < 8 := Int.emod_lt_of_pos _ (by decide)
    omega⟩

/-- Exact dyadic numerator triple `(d0, d1, d2)` representing `(d0 + d1*y + d2*y²) / 16384`. -/
structure QuadEnv where
  d0 : Int
  d1 : Int
  d2 : Int
  deriving Repr, DecidableEq

def QuadEnv.reflect (q : QuadEnv) : QuadEnv := ⟨q.d0, -q.d1, q.d2⟩

/-- Universal `R₄⁺` minorants on `y ∈ [-1/4, +1/4]` for `r ∈ {0..7}` (`φ = rπ/4`).
    Bit-identical to `BW16Half2.envR8Min` (`universal_envelopes_50dps.json`). -/
def envR4Min (r : Fin 8) : QuadEnv :=
  match r.val with
  | 0 => ⟨0, 0, 262142⟩
  | 1 => ⟨3524, 51696, 184324⟩
  | 2 => ⟨14677, 77314, -19827⟩
  | 3 => ⟨26830, 57643, -212363⟩
  | 4 => ⟨32080, 0, -270268⟩
  | 5 => (⟨26830, 57643, -212363⟩ : QuadEnv).reflect
  | 6 => (⟨14677, 77314, -19827⟩ : QuadEnv).reflect
  | _ => (⟨3524, 51696, 184324⟩ : QuadEnv).reflect

/-- Universal `R₄⁺` majorants on `y ∈ [-1/4, +1/4]` for `r ∈ {0..7}` (`φ = rπ/4`).
    Bit-identical to `BW16Half2.envR8Max` (`universal_envelopes_50dps.json`). -/
def envR4Max (r : Fin 8) : QuadEnv :=
  match r.val with
  | 0 => ⟨0, 0, 323409⟩
  | 1 => ⟨5322, 62028, 239766⟩
  | 2 => ⟨17256, 83288, 57082⟩
  | 3 => ⟨28680, 55760, -159039⟩
  | 4 => ⟨32769, 0, -262144⟩
  | 5 => (⟨28680, 55760, -159039⟩ : QuadEnv).reflect
  | 6 => (⟨17256, 83288, 57082⟩ : QuadEnv).reflect
  | _ => (⟨5322, 62028, 239766⟩ : QuadEnv).reflect

/-- Universal `R₆⁺` minorants on `y ∈ [-3/8, +3/8]` for `r ∈ {0..7}` (`φ = rπ/4`).
    Bit-identical to `BW16Half2.envR12Min` (`universal_envelopes_50dps.json`). -/
def envR6Min (r : Fin 8) : QuadEnv :=
  match r.val with
  | 0 => ⟨0, 0, 198891⟩
  | 1 => ⟨877, 27559, 153276⟩
  | 2 => ⟨11199, 51277, -17494⟩
  | 3 => ⟨24557, 44958, -178015⟩
  | 4 => ⟨29585, 0, -211385⟩
  | 5 => (⟨24557, 44958, -178015⟩ : QuadEnv).reflect
  | 6 => (⟨11199, 51277, -17494⟩ : QuadEnv).reflect
  | _ => (⟨877, 27559, 153276⟩ : QuadEnv).reflect

/-- Universal `R₆⁺` majorants on `y ∈ [-3/8, +3/8]` for `r ∈ {0..7}` (`φ = rπ/4`).
    Bit-identical to `BW16Half2.envR12Max` (`universal_envelopes_50dps.json`). -/
def envR6Max (r : Fin 8) : QuadEnv :=
  match r.val with
  | 0 => ⟨0, 0, 323409⟩
  | 1 => ⟨6399, 53353, 213412⟩
  | 2 => ⟨19046, 63332, 67585⟩
  | 3 => ⟨30261, 35426, -120712⟩
  | 4 => ⟨32769, 0, -198892⟩
  | 5 => (⟨30261, 35426, -120712⟩ : QuadEnv).reflect
  | 6 => (⟨19046, 63332, 67585⟩ : QuadEnv).reflect
  | _ => (⟨6399, 53353, 213412⟩ : QuadEnv).reflect

/-- Exact dyadic zero-MC Dawson-Sankoff parameter box (`D_C = 2¹⁴ = 16384`, `N_R4 = 98280`):
    represents all `(W_vv4, W_I4, Δ_6)` with `W_vv4 ≥ wvvLo/D_C`, `0 ≤ W_I4 ≤ wiHi/D_C`,
    and `Δ_6 ≤ d6ScHi / (N_R4 * D_C)`. -/
structure DSBox where
  wvvLo : Nat
  wiHi  : Nat
  d6ScHi : Nat
  deriving Repr, DecidableEq

/-- Sound 3-box cover of all 8 zero-MC Dawson-Sankoff polytope vertices (tightest first). -/
def dsBox0 : DSBox := ⟨22874, 2747, 24083284⟩
def dsBox1 : DSBox := ⟨22920, 2909, 0⟩
def dsBox2 : DSBox := ⟨25331, 3114, 0⟩

/-! ### 5. Canonical Constructive 98,280-Vector Half-Shell `R₄⁺` (`leechR4Half`) -/

/-- Strictly increasing 8-element octad support in `{0..23}`. -/
structure Octad8 where
  i0 : Nat
  i1 : Nat
  i2 : Nat
  i3 : Nat
  i4 : Nat
  i5 : Nat
  i6 : Nat
  i7 : Nat
  deriving Repr, DecidableEq

def Octad8.get (o : Octad8) (t : Nat) : Nat :=
  match t with
  | 0 => o.i0 | 1 => o.i1 | 2 => o.i2 | 3 => o.i3
  | 4 => o.i4 | 5 => o.i5 | 6 => o.i6 | _ => o.i7

def Octad8.toMask (o : Octad8) : Nat :=
  pow2_24 o.i0 + pow2_24 o.i1 + pow2_24 o.i2 + pow2_24 o.i3 +
  pow2_24 o.i4 + pow2_24 o.i5 + pow2_24 o.i6 + pow2_24 o.i7

def Octad8.isValidGolayOctad (o : Octad8) : Bool :=
  (o.i0 < o.i1) && (o.i1 < o.i2) && (o.i2 < o.i3) &&
  (o.i3 < o.i4) && (o.i4 < o.i5) && (o.i5 < o.i6) &&
  (o.i6 < o.i7) && (o.i7 < 24) &&
  isInGolay24 (fun j => bitAt o.toMask j.val)

/-- All 759 canonical octads of `G₂₄` (sorted strictly increasing by mask). -/
def leechOctads : List Octad8 := [
  ⟨0, 2, 5, 8, 9, 10, 11, 12⟩,
  ⟨0, 1, 2, 3, 5, 6, 8, 13⟩,
  ⟨1, 3, 6, 9, 10, 11, 12, 13⟩,
  ⟨1, 2, 3, 4, 6, 7, 9, 14⟩,
  ⟨0, 4, 5, 7, 8, 9, 13, 14⟩,
  ⟨2, 4, 7, 10, 11, 12, 13, 14⟩,
  ⟨2, 3, 4, 5, 7, 8, 10, 15⟩,
  ⟨0, 3, 4, 7, 9, 11, 12, 15⟩,
  ⟨0, 1, 4, 6, 7, 10, 13, 15⟩,
  ⟨1, 5, 6, 8, 9, 10, 14, 15⟩,
  ⟨0, 1, 2, 6, 11, 12, 14, 15⟩,
  ⟨0, 2, 3, 9, 10, 13, 14, 15⟩,
  ⟨3, 5, 8, 11, 12, 13, 14, 15⟩,
  ⟨3, 4, 5, 6, 8, 9, 11, 16⟩,
  ⟨0, 2, 3, 4, 6, 10, 12, 16⟩,
  ⟨0, 1, 2, 4, 9, 11, 13, 16⟩,
  ⟨1, 4, 5, 8, 10, 12, 13, 16⟩,
  ⟨1, 2, 5, 7, 8, 11, 14, 16⟩,
  ⟨0, 1, 7, 9, 10, 12, 14, 16⟩,
  ⟨0, 3, 6, 7, 11, 13, 14, 16⟩,
  ⟨2, 6, 7, 9, 10, 11, 15, 16⟩,
  ⟨0, 5, 6, 7, 8, 12, 15, 16⟩,
  ⟨1, 2, 3, 7, 12, 13, 15, 16⟩,
  ⟨1, 3, 4, 10, 11, 14, 15, 16⟩,
  ⟨4, 6, 9, 12, 13, 14, 15, 16⟩,
  ⟨0, 2, 4, 6, 7, 8, 11, 17⟩,
  ⟨4, 5, 6, 7, 9, 10, 12, 17⟩,
  ⟨1, 3, 4, 5, 7, 11, 13, 17⟩,
  ⟨0, 1, 3, 8, 9, 11, 14, 17⟩,
  ⟨1, 2, 3, 5, 10, 12, 14, 17⟩,
  ⟨2, 5, 6, 9, 11, 13, 14, 17⟩,
  ⟨0, 6, 8, 10, 12, 13, 14, 17⟩,
  ⟨0, 3, 5, 6, 10, 11, 15, 17⟩,
  ⟨2, 3, 6, 8, 9, 12, 15, 17⟩,
  ⟨1, 2, 8, 10, 11, 13, 15, 17⟩,
  ⟨0, 1, 5, 9, 12, 13, 15, 17⟩,
  ⟨1, 4, 7, 8, 12, 14, 15, 17⟩,
  ⟨0, 2, 3, 5, 7, 9, 16, 17⟩,
  ⟨3, 7, 8, 10, 11, 12, 16, 17⟩,
  ⟨1, 6, 7, 8, 9, 13, 16, 17⟩,
  ⟨0, 1, 4, 5, 6, 14, 16, 17⟩,
  ⟨2, 3, 4, 8, 13, 14, 16, 17⟩,
  ⟨0, 4, 8, 9, 10, 15, 16, 17⟩,
  ⟨2, 4, 5, 11, 12, 15, 16, 17⟩,
  ⟨5, 7, 10, 13, 14, 15, 16, 17⟩,
  ⟨0, 1, 2, 3, 7, 10, 11, 18⟩,
  ⟨1, 3, 5, 7, 8, 9, 12, 18⟩,
  ⟨5, 6, 7, 8, 10, 11, 13, 18⟩,
  ⟨0, 2, 6, 7, 9, 12, 13, 18⟩,
  ⟨0, 4, 6, 9, 10, 11, 14, 18⟩,
  ⟨2, 4, 5, 6, 8, 12, 14, 18⟩,
  ⟨0, 1, 3, 4, 12, 13, 14, 18⟩,
  ⟨0, 1, 4, 5, 8, 11, 15, 18⟩,
  ⟨1, 2, 4, 9, 10, 12, 15, 18⟩,
  ⟨2, 3, 4, 6, 11, 13, 15, 18⟩,
  ⟨3, 6, 7, 10, 12, 14, 15, 18⟩,
  ⟨1, 7, 9, 11, 13, 14, 15, 18⟩,
  ⟨1, 4, 6, 7, 11, 12, 16, 18⟩,
  ⟨3, 4, 7, 9, 10, 13, 16, 18⟩,
  ⟨0, 3, 5, 8, 10, 14, 16, 18⟩,
  ⟨2, 3, 9, 11, 12, 14, 16, 18⟩,
  ⟨1, 2, 6, 10, 13, 14, 16, 18⟩,
  ⟨0, 1, 3, 6, 9, 15, 16, 18⟩,
  ⟨2, 5, 8, 9, 13, 15, 16, 18⟩,
  ⟨0, 10, 11, 12, 13, 15, 16, 18⟩,
  ⟨0, 2, 4, 7, 14, 15, 16, 18⟩,
  ⟨1, 3, 4, 6, 8, 10, 17, 18⟩,
  ⟨0, 2, 4, 5, 10, 13, 17, 18⟩,
  ⟨4, 8, 9, 11, 12, 13, 17, 18⟩,
  ⟨2, 7, 8, 9, 10, 14, 17, 18⟩,
  ⟨0, 5, 7, 11, 12, 14, 17, 18⟩,
  ⟨1, 2, 5, 6, 7, 15, 17, 18⟩,
  ⟨0, 3, 7, 8, 13, 15, 17, 18⟩,
  ⟨3, 4, 5, 9, 14, 15, 17, 18⟩,
  ⟨1, 5, 9, 10, 11, 16, 17, 18⟩,
  ⟨0, 1, 2, 8, 12, 16, 17, 18⟩,
  ⟨3, 5, 6, 12, 13, 16, 17, 18⟩,
  ⟨6, 8, 11, 14, 15, 16, 17, 18⟩,
  ⟨0, 1, 3, 4, 5, 9, 10, 19⟩,
  ⟨1, 2, 3, 4, 8, 11, 12, 19⟩,
  ⟨2, 4, 6, 8, 9, 10, 13, 19⟩,
  ⟨0, 4, 5, 6, 11, 12, 13, 19⟩,
  ⟨0, 2, 5, 6, 7, 10, 14, 19⟩,
  ⟨6, 7, 8, 9, 11, 12, 14, 19⟩,
  ⟨1, 3, 7, 8, 10, 13, 14, 19⟩,
  ⟨0, 1, 2, 7, 8, 9, 15, 19⟩,
  ⟨1, 5, 7, 10, 11, 12, 15, 19⟩,
  ⟨3, 5, 6, 7, 9, 13, 15, 19⟩,
  ⟨0, 3, 4, 6, 8, 14, 15, 19⟩,
  ⟨1, 2, 4, 5, 13, 14, 15, 19⟩,
  ⟨0, 1, 6, 8, 10, 11, 16, 19⟩,
  ⟨1, 2, 5, 6, 9, 12, 16, 19⟩,
  ⟨2, 3, 5, 10, 11, 13, 16, 19⟩,
  ⟨0, 3, 8, 9, 12, 13, 16, 19⟩,
  ⟨3, 4, 5, 7, 12, 14, 16, 19⟩,
  ⟨4, 7, 8, 11, 13, 15, 16, 19⟩,
  ⟨0, 5, 9, 11, 14, 15, 16, 19⟩,
  ⟨2, 8, 10, 12, 14, 15, 16, 19⟩,
  ⟨0, 1, 3, 6, 7, 12, 17, 19⟩,
  ⟨0, 7, 9, 10, 11, 13, 17, 19⟩,
  ⟨2, 5, 7, 8, 12, 13, 17, 19⟩,
  ⟨4, 5, 8, 10, 11, 14, 17, 19⟩,
  ⟨0, 2, 4, 9, 12, 14, 17, 19⟩,
  ⟨1, 4, 6, 9, 11, 15, 17, 19⟩,
  ⟨3, 4, 10, 12, 13, 15, 17, 19⟩,
  ⟨2, 3, 7, 11, 14, 15, 17, 19⟩,
  ⟨1, 2, 4, 7, 10, 16, 17, 19⟩,
  ⟨3, 6, 9, 10, 14, 16, 17, 19⟩,
  ⟨1, 11, 12, 13, 14, 16, 17, 19⟩,
  ⟨1, 3, 5, 8, 15, 16, 17, 19⟩,
  ⟨0, 2, 6, 13, 15, 16, 17, 19⟩,
  ⟨2, 4, 5, 7, 9, 11, 18, 19⟩,
  ⟨0, 4, 7, 8, 10, 12, 18, 19⟩,
  ⟨1, 3, 5, 6, 11, 14, 18, 19⟩,
  ⟨0, 2, 8, 11, 13, 14, 18, 19⟩,
  ⟨5, 9, 10, 12, 13, 14, 18, 19⟩,
  ⟨3, 8, 9, 10, 11, 15, 18, 19⟩,
  ⟨0, 2, 3, 5, 12, 15, 18, 19⟩,
  ⟨1, 6, 8, 12, 13, 15, 18, 19⟩,
  ⟨2, 3, 6, 7, 8, 16, 18, 19⟩,
  ⟨0, 1, 5, 7, 13, 16, 18, 19⟩,
  ⟨1, 4, 8, 9, 14, 16, 18, 19⟩,
  ⟨4, 5, 6, 10, 15, 16, 18, 19⟩,
  ⟨0, 5, 6, 8, 9, 17, 18, 19⟩,
  ⟨2, 6, 10, 11, 12, 17, 18, 19⟩,
  ⟨1, 2, 3, 9, 13, 17, 18, 19⟩,
  ⟨4, 6, 7, 13, 14, 17, 18, 19⟩,
  ⟨0, 1, 10, 14, 15, 17, 18, 19⟩,
  ⟨0, 3, 4, 11, 16, 17, 18, 19⟩,
  ⟨7, 9, 12, 15, 16, 17, 18, 19⟩,
  ⟨1, 2, 4, 5, 6, 10, 11, 20⟩,
  ⟨0, 1, 4, 6, 8, 9, 12, 20⟩,
  ⟨0, 3, 4, 8, 10, 11, 13, 20⟩,
  ⟨2, 3, 4, 5, 9, 12, 13, 20⟩,
  ⟨3, 5, 7, 9, 10, 11, 14, 20⟩,
  ⟨0, 2, 3, 7, 8, 12, 14, 20⟩,
  ⟨1, 5, 6, 7, 12, 13, 14, 20⟩,
  ⟨1, 3, 6, 7, 8, 11, 15, 20⟩,
  ⟨0, 2, 5, 7, 11, 13, 15, 20⟩,
  ⟨7, 8, 9, 10, 12, 13, 15, 20⟩,
  ⟨2, 4, 8, 9, 11, 14, 15, 20⟩,
  ⟨0, 4, 5, 10, 12, 14, 15, 20⟩,
  ⟨1, 2, 3, 8, 9, 10, 16, 20⟩,
  ⟨0, 1, 3, 5, 11, 12, 16, 20⟩,
  ⟨0, 5, 6, 9, 10, 13, 16, 20⟩,
  ⟨2, 6, 8, 11, 12, 13, 16, 20⟩,
  ⟨4, 6, 7, 8, 10, 14, 16, 20⟩,
  ⟨1, 4, 5, 7, 9, 15, 16, 20⟩,
  ⟨2, 3, 5, 6, 14, 15, 16, 20⟩,
  ⟨0, 1, 8, 13, 14, 15, 16, 20⟩,
  ⟨0, 1, 5, 7, 8, 10, 17, 20⟩,
  ⟨1, 2, 7, 9, 11, 12, 17, 20⟩,
  ⟨2, 3, 6, 7, 10, 13, 17, 20⟩,
  ⟨3, 4, 6, 11, 12, 14, 17, 20⟩,
  ⟨1, 4, 9, 10, 13, 14, 17, 20⟩,
  ⟨0, 1, 2, 3, 4, 15, 17, 20⟩,
  ⟨4, 5, 6, 8, 13, 15, 17, 20⟩,
  ⟨0, 6, 7, 9, 14, 15, 17, 20⟩,
  ⟨0, 4, 7, 12, 13, 16, 17, 20⟩,
  ⟨0, 2, 10, 11, 14, 16, 17, 20⟩,
  ⟨5, 8, 9, 12, 14, 16, 17, 20⟩,
  ⟨1, 6, 10, 12, 15, 16, 17, 20⟩,
  ⟨3, 9, 11, 13, 15, 16, 17, 20⟩,
  ⟨0, 3, 4, 5, 6, 7, 18, 20⟩,
  ⟨1, 2, 4, 7, 8, 13, 18, 20⟩,
  ⟨0, 1, 2, 5, 9, 14, 18, 20⟩,
  ⟨1, 8, 10, 11, 12, 14, 18, 20⟩,
  ⟨3, 6, 8, 9, 13, 14, 18, 20⟩,
  ⟨0, 2, 6, 8, 10, 15, 18, 20⟩,
  ⟨5, 6, 9, 11, 12, 15, 18, 20⟩,
  ⟨1, 3, 5, 10, 13, 15, 18, 20⟩,
  ⟨0, 7, 8, 9, 11, 16, 18, 20⟩,
  ⟨2, 5, 7, 10, 12, 16, 18, 20⟩,
  ⟨4, 5, 11, 13, 14, 16, 18, 20⟩,
  ⟨3, 4, 8, 12, 15, 16, 18, 20⟩,
  ⟨2, 3, 5, 8, 11, 17, 18, 20⟩,
  ⟨0, 3, 9, 10, 12, 17, 18, 20⟩,
  ⟨0, 1, 6, 11, 13, 17, 18, 20⟩,
  ⟨4, 7, 10, 11, 15, 17, 18, 20⟩,
  ⟨2, 12, 13, 14, 15, 17, 18, 20⟩,
  ⟨2, 4, 6, 9, 16, 17, 18, 20⟩,
  ⟨1, 3, 7, 14, 16, 17, 18, 20⟩,
  ⟨0, 2, 3, 6, 9, 11, 19, 20⟩,
  ⟨3, 5, 6, 8, 10, 12, 19, 20⟩,
  ⟨1, 5, 8, 9, 11, 13, 19, 20⟩,
  ⟨0, 1, 2, 10, 12, 13, 19, 20⟩,
  ⟨0, 1, 4, 7, 11, 14, 19, 20⟩,
  ⟨2, 4, 6, 7, 12, 15, 19, 20⟩,
  ⟨1, 3, 9, 12, 14, 15, 19, 20⟩,
  ⟨6, 10, 11, 13, 14, 15, 19, 20⟩,
  ⟨0, 2, 4, 5, 8, 16, 19, 20⟩,
  ⟨4, 9, 10, 11, 12, 16, 19, 20⟩,
  ⟨1, 3, 4, 6, 13, 16, 19, 20⟩,
  ⟨2, 7, 9, 13, 14, 16, 19, 20⟩,
  ⟨0, 3, 7, 10, 15, 16, 19, 20⟩,
  ⟨3, 4, 7, 8, 9, 17, 19, 20⟩,
  ⟨1, 2, 6, 8, 14, 17, 19, 20⟩,
  ⟨0, 3, 5, 13, 14, 17, 19, 20⟩,
  ⟨2, 5, 9, 10, 15, 17, 19, 20⟩,
  ⟨0, 8, 11, 12, 15, 17, 19, 20⟩,
  ⟨5, 6, 7, 11, 16, 17, 19, 20⟩,
  ⟨1, 6, 7, 9, 10, 18, 19, 20⟩,
  ⟨3, 7, 11, 12, 13, 18, 19, 20⟩,
  ⟨2, 3, 4, 10, 14, 18, 19, 20⟩,
  ⟨0, 4, 9, 13, 15, 18, 19, 20⟩,
  ⟨5, 7, 8, 14, 15, 18, 19, 20⟩,
  ⟨0, 6, 12, 14, 16, 18, 19, 20⟩,
  ⟨1, 2, 11, 15, 16, 18, 19, 20⟩,
  ⟨1, 4, 5, 12, 17, 18, 19, 20⟩,
  ⟨8, 10, 13, 16, 17, 18, 19, 20⟩,
  ⟨0, 3, 6, 7, 8, 9, 10, 21⟩,
  ⟨2, 3, 5, 6, 7, 11, 12, 21⟩,
  ⟨1, 2, 5, 7, 9, 10, 13, 21⟩,
  ⟨0, 1, 7, 8, 11, 12, 13, 21⟩,
  ⟨0, 1, 2, 4, 8, 10, 14, 21⟩,
  ⟨1, 4, 5, 9, 11, 12, 14, 21⟩,
  ⟨3, 4, 5, 6, 10, 13, 14, 21⟩,
  ⟨0, 2, 4, 5, 6, 9, 15, 21⟩,
  ⟨4, 6, 8, 10, 11, 12, 15, 21⟩,
  ⟨1, 3, 4, 8, 9, 13, 15, 21⟩,
  ⟨0, 1, 3, 5, 7, 14, 15, 21⟩,
  ⟨2, 6, 7, 8, 13, 14, 15, 21⟩,
  ⟨0, 4, 5, 7, 10, 11, 16, 21⟩,
  ⟨2, 4, 7, 8, 9, 12, 16, 21⟩,
  ⟨1, 3, 6, 8, 12, 14, 16, 21⟩,
  ⟨8, 9, 10, 11, 13, 14, 16, 21⟩,
  ⟨0, 2, 5, 12, 13, 14, 16, 21⟩,
  ⟨0, 2, 3, 8, 11, 15, 16, 21⟩,
  ⟨3, 5, 9, 10, 12, 15, 16, 21⟩,
  ⟨1, 5, 6, 11, 13, 15, 16, 21⟩,
  ⟨2, 3, 4, 9, 10, 11, 17, 21⟩,
  ⟨0, 3, 4, 5, 8, 12, 17, 21⟩,
  ⟨1, 2, 4, 6, 12, 13, 17, 21⟩,
  ⟨1, 6, 7, 10, 11, 14, 17, 21⟩,
  ⟨3, 7, 9, 12, 13, 14, 17, 21⟩,
  ⟨5, 7, 8, 9, 11, 15, 17, 21⟩,
  ⟨0, 2, 7, 10, 12, 15, 17, 21⟩,
  ⟨0, 4, 11, 13, 14, 15, 17, 21⟩,
  ⟨2, 5, 6, 8, 10, 16, 17, 21⟩,
  ⟨0, 6, 9, 11, 12, 16, 17, 21⟩,
  ⟨0, 1, 3, 10, 13, 16, 17, 21⟩,
  ⟨3, 4, 6, 7, 15, 16, 17, 21⟩,
  ⟨1, 2, 9, 14, 15, 16, 17, 21⟩,
  ⟨1, 2, 6, 8, 9, 11, 18, 21⟩,
  ⟨0, 1, 5, 6, 10, 12, 18, 21⟩,
  ⟨0, 3, 5, 9, 11, 13, 18, 21⟩,
  ⟨2, 3, 8, 10, 12, 13, 18, 21⟩,
  ⟨3, 4, 7, 8, 11, 14, 18, 21⟩,
  ⟨4, 5, 7, 12, 13, 15, 18, 21⟩,
  ⟨2, 5, 10, 11, 14, 15, 18, 21⟩,
  ⟨0, 8, 9, 12, 14, 15, 18, 21⟩,
  ⟨1, 2, 3, 4, 5, 16, 18, 21⟩,
  ⟨0, 4, 6, 8, 13, 16, 18, 21⟩,
  ⟨5, 6, 7, 9, 14, 16, 18, 21⟩,
  ⟨1, 7, 8, 10, 15, 16, 18, 21⟩,
  ⟨0, 1, 4, 7, 9, 17, 18, 21⟩,
  ⟨0, 2, 3, 6, 14, 17, 18, 21⟩,
  ⟨1, 5, 8, 13, 14, 17, 18, 21⟩,
  ⟨1, 3, 11, 12, 15, 17, 18, 21⟩,
  ⟨6, 9, 10, 13, 15, 17, 18, 21⟩,
  ⟨2, 7, 11, 13, 16, 17, 18, 21⟩,
  ⟨4, 10, 12, 14, 16, 17, 18, 21⟩,
  ⟨1, 4, 5, 6, 7, 8, 19, 21⟩,
  ⟨0, 2, 3, 4, 7, 13, 19, 21⟩,
  ⟨2, 3, 5, 8, 9, 14, 19, 21⟩,
  ⟨0, 3, 10, 11, 12, 14, 19, 21⟩,
  ⟨0, 1, 6, 9, 13, 14, 19, 21⟩,
  ⟨1, 2, 3, 6, 10, 15, 19, 21⟩,
  ⟨0, 5, 8, 10, 13, 15, 19, 21⟩,
  ⟨2, 9, 11, 12, 13, 15, 19, 21⟩,
  ⟨4, 7, 9, 10, 14, 15, 19, 21⟩,
  ⟨1, 3, 7, 9, 11, 16, 19, 21⟩,
  ⟨6, 7, 10, 12, 13, 16, 19, 21⟩,
  ⟨2, 4, 6, 11, 14, 16, 19, 21⟩,
  ⟨0, 1, 4, 12, 15, 16, 19, 21⟩,
  ⟨0, 1, 2, 5, 11, 17, 19, 21⟩,
  ⟨1, 8, 9, 10, 12, 17, 19, 21⟩,
  ⟨3, 6, 8, 11, 13, 17, 19, 21⟩,
  ⟨5, 6, 12, 14, 15, 17, 19, 21⟩,
  ⟨4, 5, 9, 13, 16, 17, 19, 21⟩,
  ⟨0, 7, 8, 14, 16, 17, 19, 21⟩,
  ⟨3, 4, 6, 9, 12, 18, 19, 21⟩,
  ⟨1, 4, 10, 11, 13, 18, 19, 21⟩,
  ⟨1, 2, 7, 12, 14, 18, 19, 21⟩,
  ⟨0, 6, 7, 11, 15, 18, 19, 21⟩,
  ⟨0, 2, 9, 10, 16, 18, 19, 21⟩,
  ⟨5, 8, 11, 12, 16, 18, 19, 21⟩,
  ⟨3, 13, 14, 15, 16, 18, 19, 21⟩,
  ⟨3, 5, 7, 10, 17, 18, 19, 21⟩,
  ⟨2, 4, 8, 15, 17, 18, 19, 21⟩,
  ⟨1, 3, 4, 7, 10, 12, 20, 21⟩,
  ⟨4, 6, 7, 9, 11, 13, 20, 21⟩,
  ⟨0, 5, 6, 8, 11, 14, 20, 21⟩,
  ⟨2, 6, 9, 10, 12, 14, 20, 21⟩,
  ⟨1, 2, 3, 11, 13, 14, 20, 21⟩,
  ⟨0, 1, 9, 10, 11, 15, 20, 21⟩,
  ⟨1, 2, 5, 8, 12, 15, 20, 21⟩,
  ⟨0, 3, 6, 12, 13, 15, 20, 21⟩,
  ⟨0, 1, 2, 6, 7, 16, 20, 21⟩,
  ⟨3, 5, 7, 8, 13, 16, 20, 21⟩,
  ⟨0, 3, 4, 9, 14, 16, 20, 21⟩,
  ⟨2, 4, 10, 13, 15, 16, 20, 21⟩,
  ⟨7, 11, 12, 14, 15, 16, 20, 21⟩,
  ⟨1, 3, 5, 6, 9, 17, 20, 21⟩,
  ⟨0, 2, 8, 9, 13, 17, 20, 21⟩,
  ⟨5, 10, 11, 12, 13, 17, 20, 21⟩,
  ⟨2, 4, 5, 7, 14, 17, 20, 21⟩,
  ⟨3, 8, 10, 14, 15, 17, 20, 21⟩,
  ⟨1, 4, 8, 11, 16, 17, 20, 21⟩,
  ⟨4, 5, 8, 9, 10, 18, 20, 21⟩,
  ⟨0, 2, 4, 11, 12, 18, 20, 21⟩,
  ⟨0, 7, 10, 13, 14, 18, 20, 21⟩,
  ⟨2, 3, 7, 9, 15, 18, 20, 21⟩,
  ⟨1, 4, 6, 14, 15, 18, 20, 21⟩,
  ⟨3, 6, 10, 11, 16, 18, 20, 21⟩,
  ⟨1, 9, 12, 13, 16, 18, 20, 21⟩,
  ⟨6, 7, 8, 12, 17, 18, 20, 21⟩,
  ⟨0, 5, 15, 16, 17, 18, 20, 21⟩,
  ⟨2, 7, 8, 10, 11, 19, 20, 21⟩,
  ⟨0, 5, 7, 9, 12, 19, 20, 21⟩,
  ⟨4, 8, 12, 13, 14, 19, 20, 21⟩,
  ⟨3, 4, 5, 11, 15, 19, 20, 21⟩,
  ⟨1, 5, 10, 14, 16, 19, 20, 21⟩,
  ⟨6, 8, 9, 15, 16, 19, 20, 21⟩,
  ⟨0, 4, 6, 10, 17, 19, 20, 21⟩,
  ⟨1, 7, 13, 15, 17, 19, 20, 21⟩,
  ⟨2, 3, 12, 16, 17, 19, 20, 21⟩,
  ⟨0, 1, 3, 8, 18, 19, 20, 21⟩,
  ⟨2, 5, 6, 13, 18, 19, 20, 21⟩,
  ⟨9, 11, 14, 17, 18, 19, 20, 21⟩,
  ⟨1, 4, 7, 8, 9, 10, 11, 22⟩,
  ⟨0, 1, 2, 4, 5, 7, 12, 22⟩,
  ⟨3, 4, 6, 7, 8, 12, 13, 22⟩,
  ⟨2, 3, 6, 8, 10, 11, 14, 22⟩,
  ⟨0, 3, 5, 6, 9, 12, 14, 22⟩,
  ⟨0, 1, 5, 10, 11, 13, 14, 22⟩,
  ⟨1, 2, 8, 9, 12, 13, 14, 22⟩,
  ⟨1, 2, 3, 5, 9, 11, 15, 22⟩,
  ⟨0, 1, 3, 8, 10, 12, 15, 22⟩,
  ⟨0, 6, 8, 9, 11, 13, 15, 22⟩,
  ⟨2, 5, 6, 10, 12, 13, 15, 22⟩,
  ⟨4, 5, 6, 7, 11, 14, 15, 22⟩,
  ⟨1, 3, 5, 6, 7, 10, 16, 22⟩,
  ⟨0, 2, 7, 8, 10, 13, 16, 22⟩,
  ⟨5, 7, 9, 11, 12, 13, 16, 22⟩,
  ⟨2, 4, 5, 9, 10, 14, 16, 22⟩,
  ⟨0, 4, 8, 11, 12, 14, 16, 22⟩,
  ⟨1, 2, 4, 6, 8, 15, 16, 22⟩,
  ⟨0, 3, 4, 5, 13, 15, 16, 22⟩,
  ⟨3, 7, 8, 9, 14, 15, 16, 22⟩,
  ⟨0, 1, 2, 6, 9, 10, 17, 22⟩,
  ⟨1, 5, 6, 8, 11, 12, 17, 22⟩,
  ⟨3, 5, 8, 9, 10, 13, 17, 22⟩,
  ⟨0, 2, 3, 11, 12, 13, 17, 22⟩,
  ⟨0, 3, 4, 7, 10, 14, 17, 22⟩,
  ⟨2, 4, 7, 9, 13, 15, 17, 22⟩,
  ⟨0, 2, 5, 8, 14, 15, 17, 22⟩,
  ⟨9, 10, 11, 12, 14, 15, 17, 22⟩,
  ⟨1, 3, 6, 13, 14, 15, 17, 22⟩,
  ⟨1, 3, 4, 9, 12, 16, 17, 22⟩,
  ⟨4, 6, 10, 11, 13, 16, 17, 22⟩,
  ⟨2, 6, 7, 12, 14, 16, 17, 22⟩,
  ⟨0, 1, 7, 11, 15, 16, 17, 22⟩,
  ⟨0, 2, 3, 4, 8, 9, 18, 22⟩,
  ⟨3, 4, 5, 10, 11, 12, 18, 22⟩,
  ⟨1, 4, 5, 6, 9, 13, 18, 22⟩,
  ⟨0, 1, 6, 7, 8, 14, 18, 22⟩,
  ⟨2, 3, 5, 7, 13, 14, 18, 22⟩,
  ⟨0, 5, 7, 9, 10, 15, 18, 22⟩,
  ⟨2, 7, 8, 11, 12, 15, 18, 22⟩,
  ⟨4, 8, 10, 13, 14, 15, 18, 22⟩,
  ⟨0, 2, 5, 6, 11, 16, 18, 22⟩,
  ⟨6, 8, 9, 10, 12, 16, 18, 22⟩,
  ⟨1, 3, 8, 11, 13, 16, 18, 22⟩,
  ⟨1, 5, 12, 14, 15, 16, 18, 22⟩,
  ⟨3, 6, 7, 9, 11, 17, 18, 22⟩,
  ⟨1, 7, 10, 12, 13, 17, 18, 22⟩,
  ⟨1, 2, 4, 11, 14, 17, 18, 22⟩,
  ⟨0, 4, 6, 12, 15, 17, 18, 22⟩,
  ⟨4, 5, 7, 8, 16, 17, 18, 22⟩,
  ⟨0, 9, 13, 14, 16, 17, 18, 22⟩,
  ⟨2, 3, 10, 15, 16, 17, 18, 22⟩,
  ⟨0, 3, 5, 7, 8, 11, 19, 22⟩,
  ⟨2, 3, 7, 9, 10, 12, 19, 22⟩,
  ⟨1, 2, 6, 7, 11, 13, 19, 22⟩,
  ⟨1, 4, 6, 10, 12, 14, 19, 22⟩,
  ⟨3, 4, 9, 11, 13, 14, 19, 22⟩,
  ⟨0, 2, 4, 10, 11, 15, 19, 22⟩,
  ⟨4, 5, 8, 9, 12, 15, 19, 22⟩,
  ⟨0, 7, 12, 13, 14, 15, 19, 22⟩,
  ⟨0, 4, 6, 7, 9, 16, 19, 22⟩,
  ⟨0, 1, 2, 3, 14, 16, 19, 22⟩,
  ⟨5, 6, 8, 13, 14, 16, 19, 22⟩,
  ⟨3, 6, 11, 12, 15, 16, 19, 22⟩,
  ⟨1, 9, 10, 13, 15, 16, 19, 22⟩,
  ⟨2, 3, 4, 5, 6, 17, 19, 22⟩,
  ⟨0, 1, 4, 8, 13, 17, 19, 22⟩,
  ⟨1, 5, 7, 9, 14, 17, 19, 22⟩,
  ⟨6, 7, 8, 10, 15, 17, 19, 22⟩,
  ⟨2, 8, 9, 11, 16, 17, 19, 22⟩,
  ⟨0, 5, 10, 12, 16, 17, 19, 22⟩,
  ⟨1, 2, 5, 8, 10, 18, 19, 22⟩,
  ⟨0, 1, 9, 11, 12, 18, 19, 22⟩,
  ⟨0, 3, 6, 10, 13, 18, 19, 22⟩,
  ⟨1, 3, 4, 7, 15, 18, 19, 22⟩,
  ⟨2, 6, 9, 14, 15, 18, 19, 22⟩,
  ⟨2, 4, 12, 13, 16, 18, 19, 22⟩,
  ⟨7, 10, 11, 14, 16, 18, 19, 22⟩,
  ⟨3, 8, 12, 14, 17, 18, 19, 22⟩,
  ⟨5, 11, 13, 15, 17, 18, 19, 22⟩,
  ⟨2, 5, 6, 7, 8, 9, 20, 22⟩,
  ⟨0, 6, 7, 10, 11, 12, 20, 22⟩,
  ⟨0, 1, 3, 7, 9, 13, 20, 22⟩,
  ⟨1, 3, 4, 5, 8, 14, 20, 22⟩,
  ⟨0, 2, 4, 6, 13, 14, 20, 22⟩,
  ⟨3, 4, 6, 9, 10, 15, 20, 22⟩,
  ⟨1, 4, 11, 12, 13, 15, 20, 22⟩,
  ⟨1, 2, 7, 10, 14, 15, 20, 22⟩,
  ⟨2, 3, 4, 7, 11, 16, 20, 22⟩,
  ⟨1, 6, 9, 11, 14, 16, 20, 22⟩,
  ⟨3, 10, 12, 13, 14, 16, 20, 22⟩,
  ⟨5, 8, 10, 11, 15, 16, 20, 22⟩,
  ⟨0, 2, 9, 12, 15, 16, 20, 22⟩,
  ⟨0, 4, 5, 9, 11, 17, 20, 22⟩,
  ⟨2, 4, 8, 10, 12, 17, 20, 22⟩,
  ⟨7, 8, 11, 13, 14, 17, 20, 22⟩,
  ⟨3, 5, 7, 12, 15, 17, 20, 22⟩,
  ⟨0, 3, 6, 8, 16, 17, 20, 22⟩,
  ⟨1, 2, 5, 13, 16, 17, 20, 22⟩,
  ⟨1, 2, 3, 6, 12, 18, 20, 22⟩,
  ⟨2, 9, 10, 11, 13, 18, 20, 22⟩,
  ⟨0, 5, 8, 12, 13, 18, 20, 22⟩,
  ⟨4, 7, 9, 12, 14, 18, 20, 22⟩,
  ⟨0, 3, 11, 14, 15, 18, 20, 22⟩,
  ⟨0, 1, 4, 10, 16, 18, 20, 22⟩,
  ⟨6, 7, 13, 15, 16, 18, 20, 22⟩,
  ⟨5, 6, 10, 14, 17, 18, 20, 22⟩,
  ⟨1, 8, 9, 15, 17, 18, 20, 22⟩,
  ⟨4, 5, 7, 10, 13, 19, 20, 22⟩,
  ⟨0, 8, 9, 10, 14, 19, 20, 22⟩,
  ⟨2, 5, 11, 12, 14, 19, 20, 22⟩,
  ⟨0, 1, 5, 6, 15, 19, 20, 22⟩,
  ⟨2, 3, 8, 13, 15, 19, 20, 22⟩,
  ⟨1, 7, 8, 12, 16, 19, 20, 22⟩,
  ⟨1, 3, 10, 11, 17, 19, 20, 22⟩,
  ⟨6, 9, 12, 13, 17, 19, 20, 22⟩,
  ⟨4, 14, 15, 16, 17, 19, 20, 22⟩,
  ⟨4, 6, 8, 11, 18, 19, 20, 22⟩,
  ⟨3, 5, 9, 16, 18, 19, 20, 22⟩,
  ⟨0, 2, 7, 17, 18, 19, 20, 22⟩,
  ⟨0, 1, 3, 4, 6, 11, 21, 22⟩,
  ⟨2, 4, 5, 8, 11, 13, 21, 22⟩,
  ⟨0, 4, 9, 10, 12, 13, 21, 22⟩,
  ⟨0, 2, 7, 9, 11, 14, 21, 22⟩,
  ⟨5, 7, 8, 10, 12, 14, 21, 22⟩,
  ⟨1, 6, 7, 9, 12, 15, 21, 22⟩,
  ⟨3, 7, 10, 11, 13, 15, 21, 22⟩,
  ⟨2, 3, 4, 12, 14, 15, 21, 22⟩,
  ⟨0, 1, 5, 8, 9, 16, 21, 22⟩,
  ⟨1, 2, 10, 11, 12, 16, 21, 22⟩,
  ⟨2, 3, 6, 9, 13, 16, 21, 22⟩,
  ⟨1, 4, 7, 13, 14, 16, 21, 22⟩,
  ⟨0, 6, 10, 14, 15, 16, 21, 22⟩,
  ⟨1, 2, 3, 7, 8, 17, 21, 22⟩,
  ⟨0, 5, 6, 7, 13, 17, 21, 22⟩,
  ⟨4, 6, 8, 9, 14, 17, 21, 22⟩,
  ⟨1, 4, 5, 10, 15, 17, 21, 22⟩,
  ⟨3, 5, 11, 14, 16, 17, 21, 22⟩,
  ⟨8, 12, 13, 15, 16, 17, 21, 22⟩,
  ⟨2, 4, 6, 7, 10, 18, 21, 22⟩,
  ⟨1, 3, 9, 10, 14, 18, 21, 22⟩,
  ⟨6, 11, 12, 13, 14, 18, 21, 22⟩,
  ⟨3, 5, 6, 8, 15, 18, 21, 22⟩,
  ⟨0, 1, 2, 13, 15, 18, 21, 22⟩,
  ⟨0, 3, 7, 12, 16, 18, 21, 22⟩,
  ⟨4, 9, 11, 15, 16, 18, 21, 22⟩,
  ⟨0, 8, 10, 11, 17, 18, 21, 22⟩,
  ⟨2, 5, 9, 12, 17, 18, 21, 22⟩,
  ⟨5, 6, 9, 10, 11, 19, 21, 22⟩,
  ⟨0, 2, 6, 8, 12, 19, 21, 22⟩,
  ⟨1, 3, 5, 12, 13, 19, 21, 22⟩,
  ⟨1, 8, 11, 14, 15, 19, 21, 22⟩,
  ⟨3, 4, 8, 10, 16, 19, 21, 22⟩,
  ⟨2, 5, 7, 15, 16, 19, 21, 22⟩,
  ⟨4, 7, 11, 12, 17, 19, 21, 22⟩,
  ⟨2, 10, 13, 14, 17, 19, 21, 22⟩,
  ⟨0, 3, 9, 15, 17, 19, 21, 22⟩,
  ⟨7, 8, 9, 13, 18, 19, 21, 22⟩,
  ⟨0, 4, 5, 14, 18, 19, 21, 22⟩,
  ⟨1, 6, 16, 17, 18, 19, 21, 22⟩,
  ⟨0, 2, 3, 5, 10, 20, 21, 22⟩,
  ⟨3, 8, 9, 11, 12, 20, 21, 22⟩,
  ⟨1, 6, 8, 10, 13, 20, 21, 22⟩,
  ⟨0, 4, 7, 8, 15, 20, 21, 22⟩,
  ⟨5, 9, 13, 14, 15, 20, 21, 22⟩,
  ⟨4, 5, 6, 12, 16, 20, 21, 22⟩,
  ⟨0, 1, 12, 14, 17, 20, 21, 22⟩,
  ⟨2, 6, 11, 15, 17, 20, 21, 22⟩,
  ⟨7, 9, 10, 16, 17, 20, 21, 22⟩,
  ⟨1, 5, 7, 11, 18, 20, 21, 22⟩,
  ⟨2, 8, 14, 16, 18, 20, 21, 22⟩,
  ⟨3, 4, 13, 17, 18, 20, 21, 22⟩,
  ⟨1, 2, 4, 9, 19, 20, 21, 22⟩,
  ⟨3, 6, 7, 14, 19, 20, 21, 22⟩,
  ⟨0, 11, 13, 16, 19, 20, 21, 22⟩,
  ⟨10, 12, 15, 18, 19, 20, 21, 22⟩,
  ⟨0, 1, 5, 6, 7, 9, 11, 23⟩,
  ⟨1, 2, 6, 7, 8, 10, 12, 23⟩,
  ⟨2, 3, 7, 8, 9, 11, 13, 23⟩,
  ⟨0, 3, 5, 7, 10, 12, 13, 23⟩,
  ⟨0, 2, 3, 4, 5, 11, 14, 23⟩,
  ⟨3, 4, 8, 9, 10, 12, 14, 23⟩,
  ⟨1, 4, 6, 8, 11, 13, 14, 23⟩,
  ⟨1, 3, 4, 5, 6, 12, 15, 23⟩,
  ⟨4, 5, 9, 10, 11, 13, 15, 23⟩,
  ⟨0, 2, 4, 8, 12, 13, 15, 23⟩,
  ⟨0, 7, 8, 10, 11, 14, 15, 23⟩,
  ⟨2, 5, 7, 9, 12, 14, 15, 23⟩,
  ⟨0, 1, 3, 4, 7, 8, 16, 23⟩,
  ⟨2, 4, 5, 6, 7, 13, 16, 23⟩,
  ⟨0, 2, 6, 8, 9, 14, 16, 23⟩,
  ⟨5, 6, 10, 11, 12, 14, 16, 23⟩,
  ⟨1, 3, 5, 9, 13, 14, 16, 23⟩,
  ⟨0, 1, 2, 5, 10, 15, 16, 23⟩,
  ⟨1, 8, 9, 11, 12, 15, 16, 23⟩,
  ⟨3, 6, 8, 10, 13, 15, 16, 23⟩,
  ⟨1, 2, 4, 5, 8, 9, 17, 23⟩,
  ⟨0, 1, 4, 10, 11, 12, 17, 23⟩,
  ⟨0, 3, 4, 6, 9, 13, 17, 23⟩,
  ⟨3, 5, 6, 7, 8, 14, 17, 23⟩,
  ⟨0, 1, 2, 7, 13, 14, 17, 23⟩,
  ⟨1, 3, 7, 9, 10, 15, 17, 23⟩,
  ⟨6, 7, 11, 12, 13, 15, 17, 23⟩,
  ⟨2, 4, 6, 10, 14, 15, 17, 23⟩,
  ⟨1, 2, 3, 6, 11, 16, 17, 23⟩,
  ⟨0, 5, 8, 11, 13, 16, 17, 23⟩,
  ⟨2, 9, 10, 12, 13, 16, 17, 23⟩,
  ⟨4, 7, 9, 11, 14, 16, 17, 23⟩,
  ⟨0, 3, 12, 14, 15, 16, 17, 23⟩,
  ⟨2, 3, 5, 6, 9, 10, 18, 23⟩,
  ⟨0, 3, 6, 8, 11, 12, 18, 23⟩,
  ⟨0, 1, 8, 9, 10, 13, 18, 23⟩,
  ⟨1, 2, 5, 11, 12, 13, 18, 23⟩,
  ⟨1, 4, 5, 7, 10, 14, 18, 23⟩,
  ⟨4, 6, 7, 8, 9, 15, 18, 23⟩,
  ⟨1, 2, 3, 8, 14, 15, 18, 23⟩,
  ⟨0, 5, 6, 13, 14, 15, 18, 23⟩,
  ⟨2, 4, 8, 10, 11, 16, 18, 23⟩,
  ⟨0, 4, 5, 9, 12, 16, 18, 23⟩,
  ⟨7, 8, 12, 13, 14, 16, 18, 23⟩,
  ⟨3, 5, 7, 11, 15, 16, 18, 23⟩,
  ⟨2, 3, 4, 7, 12, 17, 18, 23⟩,
  ⟨1, 6, 9, 12, 14, 17, 18, 23⟩,
  ⟨3, 10, 11, 13, 14, 17, 18, 23⟩,
  ⟨0, 2, 9, 11, 15, 17, 18, 23⟩,
  ⟨5, 8, 10, 12, 15, 17, 18, 23⟩,
  ⟨0, 6, 7, 10, 16, 17, 18, 23⟩,
  ⟨1, 4, 13, 15, 16, 17, 18, 23⟩,
  ⟨3, 4, 6, 7, 10, 11, 19, 23⟩,
  ⟨1, 4, 7, 9, 12, 13, 19, 23⟩,
  ⟨1, 2, 9, 10, 11, 14, 19, 23⟩,
  ⟨0, 1, 5, 8, 12, 14, 19, 23⟩,
  ⟨2, 3, 6, 12, 13, 14, 19, 23⟩,
  ⟨2, 5, 6, 8, 11, 15, 19, 23⟩,
  ⟨0, 6, 9, 10, 12, 15, 19, 23⟩,
  ⟨0, 1, 3, 11, 13, 15, 19, 23⟩,
  ⟨5, 7, 8, 9, 10, 16, 19, 23⟩,
  ⟨0, 2, 7, 11, 12, 16, 19, 23⟩,
  ⟨0, 4, 10, 13, 14, 16, 19, 23⟩,
  ⟨2, 3, 4, 9, 15, 16, 19, 23⟩,
  ⟨1, 6, 7, 14, 15, 16, 19, 23⟩,
  ⟨0, 2, 3, 8, 10, 17, 19, 23⟩,
  ⟨3, 5, 9, 11, 12, 17, 19, 23⟩,
  ⟨1, 5, 6, 10, 13, 17, 19, 23⟩,
  ⟨0, 4, 5, 7, 15, 17, 19, 23⟩,
  ⟨8, 9, 13, 14, 15, 17, 19, 23⟩,
  ⟨4, 6, 8, 12, 16, 17, 19, 23⟩,
  ⟨0, 1, 2, 4, 6, 18, 19, 23⟩,
  ⟨3, 4, 5, 8, 13, 18, 19, 23⟩,
  ⟨0, 3, 7, 9, 14, 18, 19, 23⟩,
  ⟨2, 7, 10, 13, 15, 18, 19, 23⟩,
  ⟨4, 11, 12, 14, 15, 18, 19, 23⟩,
  ⟨1, 3, 10, 12, 16, 18, 19, 23⟩,
  ⟨6, 9, 11, 13, 16, 18, 19, 23⟩,
  ⟨1, 7, 8, 11, 17, 18, 19, 23⟩,
  ⟨2, 5, 14, 16, 17, 18, 19, 23⟩,
  ⟨0, 2, 4, 7, 9, 10, 20, 23⟩,
  ⟨4, 5, 7, 8, 11, 12, 20, 23⟩,
  ⟨0, 1, 3, 6, 10, 14, 20, 23⟩,
  ⟨2, 5, 8, 10, 13, 14, 20, 23⟩,
  ⟨0, 9, 11, 12, 13, 14, 20, 23⟩,
  ⟨0, 3, 5, 8, 9, 15, 20, 23⟩,
  ⟨2, 3, 10, 11, 12, 15, 20, 23⟩,
  ⟨1, 2, 6, 9, 13, 15, 20, 23⟩,
  ⟨3, 4, 7, 13, 14, 15, 20, 23⟩,
  ⟨3, 6, 7, 9, 12, 16, 20, 23⟩,
  ⟨1, 7, 10, 11, 13, 16, 20, 23⟩,
  ⟨1, 2, 4, 12, 14, 16, 20, 23⟩,
  ⟨0, 4, 6, 11, 15, 16, 20, 23⟩,
  ⟨6, 8, 9, 10, 11, 17, 20, 23⟩,
  ⟨0, 2, 5, 6, 12, 17, 20, 23⟩,
  ⟨1, 3, 8, 12, 13, 17, 20, 23⟩,
  ⟨1, 5, 11, 14, 15, 17, 20, 23⟩,
  ⟨3, 4, 5, 10, 16, 17, 20, 23⟩,
  ⟨2, 7, 8, 15, 16, 17, 20, 23⟩,
  ⟨1, 3, 4, 9, 11, 18, 20, 23⟩,
  ⟨4, 6, 10, 12, 13, 18, 20, 23⟩,
  ⟨2, 6, 7, 11, 14, 18, 20, 23⟩,
  ⟨0, 1, 7, 12, 15, 18, 20, 23⟩,
  ⟨1, 5, 6, 8, 16, 18, 20, 23⟩,
  ⟨0, 2, 3, 13, 16, 18, 20, 23⟩,
  ⟨9, 10, 14, 15, 16, 18, 20, 23⟩,
  ⟨5, 7, 9, 13, 17, 18, 20, 23⟩,
  ⟨0, 4, 8, 14, 17, 18, 20, 23⟩,
  ⟨1, 2, 3, 5, 7, 19, 20, 23⟩,
  ⟨0, 6, 7, 8, 13, 19, 20, 23⟩,
  ⟨4, 5, 6, 9, 14, 19, 20, 23⟩,
  ⟨1, 4, 8, 10, 15, 19, 20, 23⟩,
  ⟨3, 8, 11, 14, 16, 19, 20, 23⟩,
  ⟨5, 12, 13, 15, 16, 19, 20, 23⟩,
  ⟨2, 4, 11, 13, 17, 19, 20, 23⟩,
  ⟨7, 10, 12, 14, 17, 19, 20, 23⟩,
  ⟨0, 1, 9, 16, 17, 19, 20, 23⟩,
  ⟨0, 5, 10, 11, 18, 19, 20, 23⟩,
  ⟨2, 8, 9, 12, 18, 19, 20, 23⟩,
  ⟨3, 6, 15, 17, 18, 19, 20, 23⟩,
  ⟨1, 3, 5, 8, 10, 11, 21, 23⟩,
  ⟨0, 1, 2, 3, 9, 12, 21, 23⟩,
  ⟨0, 2, 6, 10, 11, 13, 21, 23⟩,
  ⟨5, 6, 8, 9, 12, 13, 21, 23⟩,
  ⟨0, 4, 6, 7, 12, 14, 21, 23⟩,
  ⟨1, 2, 4, 7, 11, 15, 21, 23⟩,
  ⟨3, 6, 9, 11, 14, 15, 21, 23⟩,
  ⟨1, 10, 12, 13, 14, 15, 21, 23⟩,
  ⟨1, 4, 6, 9, 10, 16, 21, 23⟩,
  ⟨3, 4, 11, 12, 13, 16, 21, 23⟩,
  ⟨2, 3, 7, 10, 14, 16, 21, 23⟩,
  ⟨0, 7, 9, 13, 15, 16, 21, 23⟩,
  ⟨4, 5, 8, 14, 15, 16, 21, 23⟩,
  ⟨4, 7, 8, 10, 13, 17, 21, 23⟩,
  ⟨0, 5, 9, 10, 14, 17, 21, 23⟩,
  ⟨2, 8, 11, 12, 14, 17, 21, 23⟩,
  ⟨0, 1, 6, 8, 15, 17, 21, 23⟩,
  ⟨2, 3, 5, 13, 15, 17, 21, 23⟩,
  ⟨1, 5, 7, 12, 16, 17, 21, 23⟩,
  ⟨0, 2, 5, 7, 8, 18, 21, 23⟩,
  ⟨7, 9, 10, 11, 12, 18, 21, 23⟩,
  ⟨1, 3, 6, 7, 13, 18, 21, 23⟩,
  ⟨2, 4, 9, 13, 14, 18, 21, 23⟩,
  ⟨0, 3, 4, 10, 15, 18, 21, 23⟩,
  ⟨0, 1, 11, 14, 16, 18, 21, 23⟩,
  ⟨2, 6, 12, 15, 16, 18, 21, 23⟩,
  ⟨4, 5, 6, 11, 17, 18, 21, 23⟩,
  ⟨3, 8, 9, 16, 17, 18, 21, 23⟩,
  ⟨0, 4, 8, 9, 11, 19, 21, 23⟩,
  ⟨2, 4, 5, 10, 12, 19, 21, 23⟩,
  ⟨5, 7, 11, 13, 14, 19, 21, 23⟩,
  ⟨3, 7, 8, 12, 15, 19, 21, 23⟩,
  ⟨0, 3, 5, 6, 16, 19, 21, 23⟩,
  ⟨1, 2, 8, 13, 16, 19, 21, 23⟩,
  ⟨2, 6, 7, 9, 17, 19, 21, 23⟩,
  ⟨1, 3, 4, 14, 17, 19, 21, 23⟩,
  ⟨10, 11, 15, 16, 17, 19, 21, 23⟩,
  ⟨6, 8, 10, 14, 18, 19, 21, 23⟩,
  ⟨1, 5, 9, 15, 18, 19, 21, 23⟩,
  ⟨0, 12, 13, 17, 18, 19, 21, 23⟩,
  ⟨2, 3, 4, 6, 8, 20, 21, 23⟩,
  ⟨0, 1, 4, 5, 13, 20, 21, 23⟩,
  ⟨1, 7, 8, 9, 14, 20, 21, 23⟩,
  ⟨5, 6, 7, 10, 15, 20, 21, 23⟩,
  ⟨2, 5, 9, 11, 16, 20, 21, 23⟩,
  ⟨0, 8, 10, 12, 16, 20, 21, 23⟩,
  ⟨0, 3, 7, 11, 17, 20, 21, 23⟩,
  ⟨4, 9, 12, 15, 17, 20, 21, 23⟩,
  ⟨6, 13, 14, 16, 17, 20, 21, 23⟩,
  ⟨3, 5, 12, 14, 18, 20, 21, 23⟩,
  ⟨8, 11, 13, 15, 18, 20, 21, 23⟩,
  ⟨1, 2, 10, 17, 18, 20, 21, 23⟩,
  ⟨1, 6, 11, 12, 19, 20, 21, 23⟩,
  ⟨3, 9, 10, 13, 19, 20, 21, 23⟩,
  ⟨0, 2, 14, 15, 19, 20, 21, 23⟩,
  ⟨4, 7, 16, 18, 19, 20, 21, 23⟩,
  ⟨0, 4, 5, 6, 8, 10, 22, 23⟩,
  ⟨2, 4, 6, 9, 11, 12, 22, 23⟩,
  ⟨1, 2, 3, 4, 10, 13, 22, 23⟩,
  ⟨1, 3, 7, 11, 12, 14, 22, 23⟩,
  ⟨6, 7, 9, 10, 13, 14, 22, 23⟩,
  ⟨0, 2, 3, 6, 7, 15, 22, 23⟩,
  ⟨1, 5, 7, 8, 13, 15, 22, 23⟩,
  ⟨0, 1, 4, 9, 14, 15, 22, 23⟩,
  ⟨0, 3, 9, 10, 11, 16, 22, 23⟩,
  ⟨2, 3, 5, 8, 12, 16, 22, 23⟩,
  ⟨0, 1, 6, 12, 13, 16, 22, 23⟩,
  ⟨4, 7, 10, 12, 15, 16, 22, 23⟩,
  ⟨2, 11, 13, 14, 15, 16, 22, 23⟩,
  ⟨2, 5, 7, 10, 11, 17, 22, 23⟩,
  ⟨0, 7, 8, 9, 12, 17, 22, 23⟩,
  ⟨4, 5, 12, 13, 14, 17, 22, 23⟩,
  ⟨3, 4, 8, 11, 15, 17, 22, 23⟩,
  ⟨1, 8, 10, 14, 16, 17, 22, 23⟩,
  ⟨5, 6, 9, 15, 16, 17, 22, 23⟩,
  ⟨0, 4, 7, 11, 13, 18, 22, 23⟩,
  ⟨5, 8, 9, 11, 14, 18, 22, 23⟩,
  ⟨0, 2, 10, 12, 14, 18, 22, 23⟩,
  ⟨1, 6, 10, 11, 15, 18, 22, 23⟩,
  ⟨3, 9, 12, 13, 15, 18, 22, 23⟩,
  ⟨1, 2, 7, 9, 16, 18, 22, 23⟩,
  ⟨3, 4, 6, 14, 16, 18, 22, 23⟩,
  ⟨0, 1, 3, 5, 17, 18, 22, 23⟩,
  ⟨2, 6, 8, 13, 17, 18, 22, 23⟩,
  ⟨1, 3, 6, 8, 9, 19, 22, 23⟩,
  ⟨0, 2, 5, 9, 13, 19, 22, 23⟩,
  ⟨8, 10, 11, 12, 13, 19, 22, 23⟩,
  ⟨2, 4, 7, 8, 14, 19, 22, 23⟩,
  ⟨3, 5, 10, 14, 15, 19, 22, 23⟩,
  ⟨1, 4, 5, 11, 16, 19, 22, 23⟩,
  ⟨0, 6, 11, 14, 17, 19, 22, 23⟩,
  ⟨1, 2, 12, 15, 17, 19, 22, 23⟩,
  ⟨3, 7, 13, 16, 17, 19, 22, 23⟩,
  ⟨5, 6, 7, 12, 18, 19, 22, 23⟩,
  ⟨0, 8, 15, 16, 18, 19, 22, 23⟩,
  ⟨4, 9, 10, 17, 18, 19, 22, 23⟩,
  ⟨0, 1, 2, 8, 11, 20, 22, 23⟩,
  ⟨1, 5, 9, 10, 12, 20, 22, 23⟩,
  ⟨3, 5, 6, 11, 13, 20, 22, 23⟩,
  ⟨6, 8, 12, 14, 15, 20, 22, 23⟩,
  ⟨4, 8, 9, 13, 16, 20, 22, 23⟩,
  ⟨0, 5, 7, 14, 16, 20, 22, 23⟩,
  ⟨1, 4, 6, 7, 17, 20, 22, 23⟩,
  ⟨2, 3, 9, 14, 17, 20, 22, 23⟩,
  ⟨0, 10, 13, 15, 17, 20, 22, 23⟩,
  ⟨3, 7, 8, 10, 18, 20, 22, 23⟩,
  ⟨2, 4, 5, 15, 18, 20, 22, 23⟩,
  ⟨11, 12, 16, 17, 18, 20, 22, 23⟩,
  ⟨0, 3, 4, 12, 19, 20, 22, 23⟩,
  ⟨7, 9, 11, 15, 19, 20, 22, 23⟩,
  ⟨2, 6, 10, 16, 19, 20, 22, 23⟩,
  ⟨1, 13, 14, 18, 19, 20, 22, 23⟩,
  ⟨3, 4, 5, 7, 9, 21, 22, 23⟩,
  ⟨1, 2, 5, 6, 14, 21, 22, 23⟩,
  ⟨0, 3, 8, 13, 14, 21, 22, 23⟩,
  ⟨2, 8, 9, 10, 15, 21, 22, 23⟩,
  ⟨0, 5, 11, 12, 15, 21, 22, 23⟩,
  ⟨6, 7, 8, 11, 16, 21, 22, 23⟩,
  ⟨3, 6, 10, 12, 17, 21, 22, 23⟩,
  ⟨1, 9, 11, 13, 17, 21, 22, 23⟩,
  ⟨0, 2, 4, 16, 17, 21, 22, 23⟩,
  ⟨1, 4, 8, 12, 18, 21, 22, 23⟩,
  ⟨5, 10, 13, 16, 18, 21, 22, 23⟩,
  ⟨7, 14, 15, 17, 18, 21, 22, 23⟩,
  ⟨0, 1, 7, 10, 19, 21, 22, 23⟩,
  ⟨4, 6, 13, 15, 19, 21, 22, 23⟩,
  ⟨9, 12, 14, 16, 19, 21, 22, 23⟩,
  ⟨2, 3, 11, 18, 19, 21, 22, 23⟩,
  ⟨2, 7, 12, 13, 20, 21, 22, 23⟩,
  ⟨4, 10, 11, 14, 20, 21, 22, 23⟩,
  ⟨1, 3, 15, 16, 20, 21, 22, 23⟩,
  ⟨0, 6, 9, 18, 20, 21, 22, 23⟩,
  ⟨5, 8, 17, 19, 20, 21, 22, 23⟩
]

def octadsStrictlySortedAux : Nat → List Octad8 → Bool
  | _, [] => true
  | prev, o :: rest => (prev < o.toMask) && octadsStrictlySortedAux o.toMask rest

def octadsAllValid : List Octad8 → Bool
  | [] => true
  | o :: rest => o.isValidGolayOctad && octadsAllValid rest

theorem leechOctads_len : leechOctads.length = 759 := by decide +kernel

theorem leechOctads_sorted : octadsStrictlySortedAux 0 leechOctads = true := by decide +kernel

theorem leechOctads_all_valid : octadsAllValid leechOctads = true := by decide +kernel

/-- Shape 1 (`552` vectors): `(4², 0²²)` with first nonzero coordinate `+4`. -/
def shape1Vec (a b : Nat) (posB : Bool) : Vec24I :=
  Vec24I.ofFn (fun i => if i.val == a then 4 else if i.val == b then (if posB then 4 else -4) else 0)

/-- Parity of a 6-bit integer `s < 64` (returns `true` iff odd number of 1-bits). -/
def parity6 (s : Nat) : Bool :=
  ((s % 2 + (s / 2) % 2 + (s / 4) % 2 + (s / 8) % 2 + (s / 16) % 2 + (s / 32) % 2) % 2) == 1

/-- Sign (`±1`) on octad slot `t ∈ {0..7}` for even-sign index `s ∈ {0..63}` (`t=0` is always `+1`). -/
def octadSlotSign (s : Nat) (t : Nat) : Int :=
  match t with
  | 0 => 1
  | 1 => if s % 2 == 1 then -1 else 1
  | 2 => if (s / 2) % 2 == 1 then -1 else 1
  | 3 => if (s / 4) % 2 == 1 then -1 else 1
  | 4 => if (s / 8) % 2 == 1 then -1 else 1
  | 5 => if (s / 16) % 2 == 1 then -1 else 1
  | 6 => if (s / 32) % 2 == 1 then -1 else 1
  | _ => if parity6 s then -1 else 1

/-- Shape 2 (`759 × 64 = 48,576` vectors): `(2⁸, 0¹⁶)` on octad `o` with even sign pattern `s < 64`. -/
def shape2Vec (o : Octad8) (s : Nat) : Vec24I :=
  Vec24I.ofFn (fun i =>
    if i.val == o.i0 then 2 * octadSlotSign s 0
    else if i.val == o.i1 then 2 * octadSlotSign s 1
    else if i.val == o.i2 then 2 * octadSlotSign s 2
    else if i.val == o.i3 then 2 * octadSlotSign s 3
    else if i.val == o.i4 then 2 * octadSlotSign s 4
    else if i.val == o.i5 then 2 * octadSlotSign s 5
    else if i.val == o.i6 then 2 * octadSlotSign s 6
    else if i.val == o.i7 then 2 * octadSlotSign s 7
    else 0)

/-- Sign `b(u)_i = 1 - 2 c_i ∈ {+1, -1}` for half-Golay codeword `2*u` (`u < 2048`, `c_0 = 0`). -/
def halfGolaySign (u : Nat) (i : Nat) : Int :=
  if golayGenBit (2 * u) i then -1 else 1

/-- Shape 3 (`2048 × 24 = 49,152` vectors): `(3¹, 1²³)` for half-Golay index `u < 2048` and slot `p < 24`. -/
def shape3Vec (u p : Nat) : Vec24I :=
  Vec24I.ofFn (fun i => if i.val == p then -3 * halfGolaySign u i.val else halfGolaySign u i.val)

/-- Exact cardinality partition of `R₄⁺`: `552 + 759 * 64 + 2048 * 24 = 98,280 = N_R4`. -/
theorem r4Half_cardinality : 276 * 2 + 759 * 64 + 2048 * 24 = N_R4 := by decide +kernel

end LeechT8
