/-
  BW16Half2Core.lean
  ==================
  Pure-`Init` (ZERO Mathlib imports!) exact-integer core definitions for Paper #5 Half-2:
  16D integer vectors `Vec16I`, first-principles `BW₁₆ = RM(1, 4) + 2 D₁₆`, dyadic Hessian
  weight bounds (`D_C = 2²⁰`), and all 20 universal exact-dyadic (`D_ENV = 2¹⁴`) 1D quadratic
  envelopes (`envR8Min`, `envR8Max`, `envR12Min`, `envR12Max`).

  Keeping this module strictly Mathlib-free eliminates ~1.9 GiB of unused `.olean` memory from
  `BW16Half2CertKernel`, `BW16Half2InnerBallData`, and every exterior orbit certificate shard,
  while `BW16Half2Defs`, `BW16Half2Envelopes`, and `BW16Half2Spec` import `BW16Half2Core` and
  share the exact same types and namespace `BW16Half2`.
-/
import Init

namespace BW16Half2

/-! ### 1. Exact 16D Integer Vectors & First-Principles `BW₁₆ = RM(1, 4) + 2 D₁₆` -/

/-- Flat 16-dimensional integer vector (matches `BW16Farkas.Vec16I` verbatim). -/
structure Vec16I where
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
  deriving Repr, DecidableEq

def Vec16I.get (v : Vec16I) (i : Fin 16) : Int :=
  match i.val with
  | 0 => v.c0 | 1 => v.c1 | 2 => v.c2 | 3 => v.c3
  | 4 => v.c4 | 5 => v.c5 | 6 => v.c6 | 7 => v.c7
  | 8 => v.c8 | 9 => v.c9 | 10 => v.c10 | 11 => v.c11
  | 12 => v.c12 | 13 => v.c13 | 14 => v.c14 | _ => v.c15

/-- Total `Nat`-indexed coordinate projection (returns `0` if `i ≥ 16`; avoids `by omega` in loops). -/
def Vec16I.getNat (v : Vec16I) (i : Nat) : Int :=
  match i with
  | 0 => v.c0 | 1 => v.c1 | 2 => v.c2 | 3 => v.c3
  | 4 => v.c4 | 5 => v.c5 | 6 => v.c6 | 7 => v.c7
  | 8 => v.c8 | 9 => v.c9 | 10 => v.c10 | 11 => v.c11
  | 12 => v.c12 | 13 => v.c13 | 14 => v.c14 | 15 => v.c15
  | _ => 0

def Vec16I.add (u v : Vec16I) : Vec16I :=
  ⟨u.c0 + v.c0, u.c1 + v.c1, u.c2 + v.c2, u.c3 + v.c3,
   u.c4 + v.c4, u.c5 + v.c5, u.c6 + v.c6, u.c7 + v.c7,
   u.c8 + v.c8, u.c9 + v.c9, u.c10 + v.c10, u.c11 + v.c11,
   u.c12 + v.c12, u.c13 + v.c13, u.c14 + v.c14, u.c15 + v.c15⟩

def Vec16I.sub (u v : Vec16I) : Vec16I :=
  ⟨u.c0 - v.c0, u.c1 - v.c1, u.c2 - v.c2, u.c3 - v.c3,
   u.c4 - v.c4, u.c5 - v.c5, u.c6 - v.c6, u.c7 - v.c7,
   u.c8 - v.c8, u.c9 - v.c9, u.c10 - v.c10, u.c11 - v.c11,
   u.c12 - v.c12, u.c13 - v.c13, u.c14 - v.c14, u.c15 - v.c15⟩

def Vec16I.smul (a : Int) (v : Vec16I) : Vec16I :=
  ⟨a * v.c0, a * v.c1, a * v.c2, a * v.c3,
   a * v.c4, a * v.c5, a * v.c6, a * v.c7,
   a * v.c8, a * v.c9, a * v.c10, a * v.c11,
   a * v.c12, a * v.c13, a * v.c14, a * v.c15⟩

def Vec16I.neg (v : Vec16I) : Vec16I := Vec16I.smul (-1) v

def Vec16I.divInt (v : Vec16I) (d : Int) : Vec16I :=
  ⟨v.c0 / d, v.c1 / d, v.c2 / d, v.c3 / d,
   v.c4 / d, v.c5 / d, v.c6 / d, v.c7 / d,
   v.c8 / d, v.c9 / d, v.c10 / d, v.c11 / d,
   v.c12 / d, v.c13 / d, v.c14 / d, v.c15 / d⟩

def Vec16I.coordSum (v : Vec16I) : Int :=
  v.c0 + v.c1 + v.c2 + v.c3 + v.c4 + v.c5 + v.c6 + v.c7 +
  v.c8 + v.c9 + v.c10 + v.c11 + v.c12 + v.c13 + v.c14 + v.c15

def Vec16I.beq (u v : Vec16I) : Bool :=
  ((u.c0 == v.c0 && u.c1 == v.c1) && (u.c2 == v.c2 && u.c3 == v.c3)) &&
  ((u.c4 == v.c4 && u.c5 == v.c5) && (u.c6 == v.c6 && u.c7 == v.c7)) &&
  ((u.c8 == v.c8 && u.c9 == v.c9) && (u.c10 == v.c10 && u.c11 == v.c11)) &&
  ((u.c12 == v.c12 && u.c13 == v.c13) && (u.c14 == v.c14 && u.c15 == v.c15))

def dot16 (u v : Vec16I) : Int :=
  u.c0 * v.c0 + u.c1 * v.c1 + u.c2 * v.c2 + u.c3 * v.c3 +
  u.c4 * v.c4 + u.c5 * v.c5 + u.c6 * v.c6 + u.c7 * v.c7 +
  u.c8 * v.c8 + u.c9 * v.c9 + u.c10 * v.c10 + u.c11 * v.c11 +
  u.c12 * v.c12 + u.c13 * v.c13 + u.c14 * v.c14 + u.c15 * v.c15

/-- Affine Boolean codeword bit for `RM(1, 4) ⊂ {0, 1}^{16}`. -/
def rm14Bit (a₀ a₁ a₂ a₃ a₄ : Bool) (i : Fin 16) : Int :=
  let b0 := i.val % 2 == 1
  let b1 := (i.val / 2) % 2 == 1
  let b2 := (i.val / 4) % 2 == 1
  let b3 := (i.val / 8) % 2 == 1
  if xor a₀ (xor (a₁ && b0) (xor (a₂ && b1) (xor (a₃ && b2) (a₄ && b3)))) then 1 else 0

def rm14Codeword (a₀ a₁ a₂ a₃ a₄ : Bool) : Vec16I :=
  ⟨rm14Bit a₀ a₁ a₂ a₃ a₄ 0,  rm14Bit a₀ a₁ a₂ a₃ a₄ 1,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 2,  rm14Bit a₀ a₁ a₂ a₃ a₄ 3,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 4,  rm14Bit a₀ a₁ a₂ a₃ a₄ 5,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 6,  rm14Bit a₀ a₁ a₂ a₃ a₄ 7,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 8,  rm14Bit a₀ a₁ a₂ a₃ a₄ 9,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 10, rm14Bit a₀ a₁ a₂ a₃ a₄ 11,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 12, rm14Bit a₀ a₁ a₂ a₃ a₄ 13,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 14, rm14Bit a₀ a₁ a₂ a₃ a₄ 15⟩

def InD16 (q : Vec16I) : Prop := ∃ k : Int, q.coordSum = 2 * k

/-- First-principles Barnes-Wall lattice `BW₁₆ = RM(1, 4) + 2 D₁₆ ⊂ ℤ¹⁶`. -/
def InBW16 (w : Vec16I) : Prop :=
  ∃ (a₀ a₁ a₂ a₃ a₄ : Bool) (q : Vec16I),
    InD16 q ∧ w = Vec16I.add (rm14Codeword a₀ a₁ a₂ a₃ a₄) (Vec16I.smul 2 q)

def isInBW16 (w : Vec16I) : Bool :=
  let a₀ := (w.c0 % 2) != 0
  let a₁ := xor a₀ ((w.c1 % 2) != 0)
  let a₂ := xor a₀ ((w.c2 % 2) != 0)
  let a₃ := xor a₀ ((w.c4 % 2) != 0)
  let a₄ := xor a₀ ((w.c8 % 2) != 0)
  let c := rm14Codeword a₀ a₁ a₂ a₃ a₄
  let q := (Vec16I.sub w c).divInt 2
  let k := q.coordSum / 2
  w.beq (Vec16I.add c (Vec16I.smul 2 q)) && (q.coordSum == 2 * k)

/-- Exact Gaussian-integer similarity `Φ : ℤ¹⁶ → ℤ¹⁶` on coordinate pairs
    `(x_{2m}, x_{2m+1}) ↦ (x_{2m} - x_{2m+1}, x_{2m} + x_{2m+1})`, satisfying `BW₁₆^* = (1/4) Φ(BW₁₆)`. -/
def phiVec16 (p : Vec16I) : Vec16I :=
  ⟨p.c0 - p.c1, p.c0 + p.c1, p.c2 - p.c3, p.c2 + p.c3,
   p.c4 - p.c5, p.c4 + p.c5, p.c6 - p.c7, p.c6 + p.c7,
   p.c8 - p.c9, p.c8 + p.c9, p.c10 - p.c11, p.c10 + p.c11,
   p.c12 - p.c13, p.c12 + p.c13, p.c14 - p.c15, p.c14 + p.c15⟩

/-- Exact half-shell predicate: a duplicate-free, sign-disjoint list of `N` vectors in `BW₁₆`
    of exact squared norm `L2`. -/
def IsExactHalfShell (vecs : List Vec16I) (L2 : Int) (N : Nat) : Prop :=
  vecs.length = N ∧
  vecs.Nodup ∧
  (∀ v ∈ vecs, InBW16 v ∧ dot16 v v = L2) ∧
  (∀ v ∈ vecs, Vec16I.neg v ∉ vecs)

/-! ### 2. Sound Exact Dyadic Hessian Weight Numerators (`D_C = 2²⁰`) -/

def D_C : Int := 1048576
def cvv8LoNum  : Int := 1008256
def cI8HiNum   : Int := 376614
def cvv12LoNum : Int := 1572
def cI12HiNum  : Int := 291

/-! ### 3. Universal Exact-Dyadic (`D_ENV = 2¹⁴`) 1D Quadratic Envelopes -/

def D_ENV : Int := 16384

/-- Exact dyadic numerator triple `(d0, d1, d2)` representing `(d0 + d1*y + d2*y²) / 16384`. -/
structure QuadEnv where
  d0 : Int
  d1 : Int
  d2 : Int
  deriving Repr, DecidableEq

def QuadEnv.reflect (q : QuadEnv) : QuadEnv := ⟨q.d0, -q.d1, q.d2⟩

/-- Universal `R₈⁺` minorants on `y ∈ [-1/4, +1/4]` for `r ∈ {0..7}` (`φ = rπ/4`). -/
def envR8Min (r : Fin 8) : QuadEnv :=
  match r.val with
  | 0 => ⟨0, 0, 262142⟩
  | 1 => ⟨3524, 51696, 184324⟩
  | 2 => ⟨14677, 77314, -19827⟩
  | 3 => ⟨26830, 57643, -212363⟩
  | 4 => ⟨32080, 0, -270268⟩
  | 5 => (⟨26830, 57643, -212363⟩ : QuadEnv).reflect
  | 6 => (⟨14677, 77314, -19827⟩ : QuadEnv).reflect
  | _ => (⟨3524, 51696, 184324⟩ : QuadEnv).reflect

/-- Universal `R₈⁺` majorants on `y ∈ [-1/4, +1/4]` for `r ∈ {0..7}` (`φ = rπ/4`). -/
def envR8Max (r : Fin 8) : QuadEnv :=
  match r.val with
  | 0 => ⟨0, 0, 323409⟩
  | 1 => ⟨5322, 62028, 239766⟩
  | 2 => ⟨17256, 83288, 57082⟩
  | 3 => ⟨28680, 55760, -159039⟩
  | 4 => ⟨32769, 0, -262144⟩
  | 5 => (⟨28680, 55760, -159039⟩ : QuadEnv).reflect
  | 6 => (⟨17256, 83288, 57082⟩ : QuadEnv).reflect
  | _ => (⟨5322, 62028, 239766⟩ : QuadEnv).reflect

/-- Universal `R₁₂⁺` minorants on `y ∈ [-3/8, +3/8]` for `r ∈ {0..7}` (`φ = rπ/4`). -/
def envR12Min (r : Fin 8) : QuadEnv :=
  match r.val with
  | 0 => ⟨0, 0, 198891⟩
  | 1 => ⟨877, 27559, 153276⟩
  | 2 => ⟨11199, 51277, -17494⟩
  | 3 => ⟨24557, 44958, -178015⟩
  | 4 => ⟨29585, 0, -211385⟩
  | 5 => (⟨24557, 44958, -178015⟩ : QuadEnv).reflect
  | 6 => (⟨11199, 51277, -17494⟩ : QuadEnv).reflect
  | _ => (⟨877, 27559, 153276⟩ : QuadEnv).reflect

/-- Universal `R₁₂⁺` majorants on `y ∈ [-3/8, +3/8]` for `r ∈ {0..7}` (`φ = rπ/4`). -/
def envR12Max (r : Fin 8) : QuadEnv :=
  match r.val with
  | 0 => ⟨0, 0, 323409⟩
  | 1 => ⟨6399, 53353, 213412⟩
  | 2 => ⟨19046, 63332, 67585⟩
  | 3 => ⟨30261, 35426, -120712⟩
  | 4 => ⟨32769, 0, -198892⟩
  | 5 => (⟨30261, 35426, -120712⟩ : QuadEnv).reflect
  | 6 => (⟨19046, 63332, 67585⟩ : QuadEnv).reflect
  | _ => (⟨6399, 53353, 213412⟩ : QuadEnv).reflect

end BW16Half2
