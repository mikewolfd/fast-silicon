/-
  BW16Half2CertKernel.lean
  ========================
  Phase-C Pure-Kernel Decidable Exact-Integer Verifier for Paper #5 Half-2
  (`BW₁₆` Exterior Bloch-Hessian PSD on the 529 `L₅ = (1/16) BW₁₆` Exterior Orbits).

  Engineered specifically for Lean 4.36 `decide +kernel` + independent Rust `nanoda_bin`
  (ZERO `Array.set!`, ZERO `BTree`, ZERO `Nat.xor`, ZERO `WellFounded.fix`, ZERO `native_decide`,
   max call-stack recursion depth ≤ 30 everywhere):
    1. Flat fixed-width structures (`Vec8`, `Vec16`, `Vec17`) give `O(1)` pattern-match access.
    2. 30-support flat `Vec8 (Vec8 P2)` 56-bit-lane SWAR `Nat × Nat` Walsh-Hadamard transform
       (`fwht64` / `fwht128`) + Kronecker `Nat.mul` phase-weight contraction (`dotKronCancel`)
       computes all 32,880 `R₈⁺ ∪ R₁₂⁺` moments in O(1) recursion depth and pure native `Nat`,
       accumulating directly into 16-lane 56-bit `SWAR16` tensors (bit-identical to brute-force
       summation over `bw16R8Half` and `bw16R12Half`).
    3. Canonical packed-`Nat` certificate witnesses (`aSigPacked`, `aGamPacked`, `nBlocksPacked`,
       `rColsChunks`) reduce AST elaboration by `250×` while preserving exact mathematical
       uniqueness: every integer entry is uniquely determined by its base-`2^B` digit expansion,
       and strict upper-bound checks (`< 2^(19*16)`, `< 2^(25*120)`, `< 2^288` / `< 2^(18*(q+1))`)
       guarantee exact entry ranges and upper-triangularity with zero unchecked witness duplication.
    4. `2 × 2` triangular Kronecker GMP `Nat.mul` (`L_a = 16(a+1)`, base `2⁴⁶`, shift `2¹⁷`)
       evaluates all 37,128 upper-triangle `(Rᵀ R)_{i, j}` dot products in `9,316` native `Nat.mul`s.
-/
import BW16Half2Core

namespace BW16Half2

/-! ### 1. Flat Fixed-Width Containers (`Vec8`, `Vec16`, `Vec17`) & Sorting Helpers -/

structure Vec8 (α : Type) where
  e0 : α
  e1 : α
  e2 : α
  e3 : α
  e4 : α
  e5 : α
  e6 : α
  e7 : α

def Vec8.replicate {α : Type} (v : α) : Vec8 α :=
  ⟨v, v, v, v, v, v, v, v⟩

def Vec8.get {α : Type} (v : Vec8 α) (i : Nat) : α :=
  match i with
  | 0 => v.e0 | 1 => v.e1 | 2 => v.e2 | 3 => v.e3
  | 4 => v.e4 | 5 => v.e5 | 6 => v.e6 | _ => v.e7

def Vec8.modify {α : Type} (v : Vec8 α) (i : Nat) (f : α → α) : Vec8 α :=
  match i with
  | 0 => { v with e0 := f v.e0 } | 1 => { v with e1 := f v.e1 }
  | 2 => { v with e2 := f v.e2 } | 3 => { v with e3 := f v.e3 }
  | 4 => { v with e4 := f v.e4 } | 5 => { v with e5 := f v.e5 }
  | 6 => { v with e6 := f v.e6 } | _ => { v with e7 := f v.e7 }

structure Vec16 (α : Type) where
  e0  : α
  e1  : α
  e2  : α
  e3  : α
  e4  : α
  e5  : α
  e6  : α
  e7  : α
  e8  : α
  e9  : α
  e10 : α
  e11 : α
  e12 : α
  e13 : α
  e14 : α
  e15 : α

def Vec16.replicate {α : Type} (v : α) : Vec16 α :=
  ⟨v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v⟩

def Vec16.get {α : Type} (v : Vec16 α) (i : Nat) : α :=
  match i with
  | 0 => v.e0   | 1 => v.e1   | 2 => v.e2   | 3 => v.e3
  | 4 => v.e4   | 5 => v.e5   | 6 => v.e6   | 7 => v.e7
  | 8 => v.e8   | 9 => v.e9   | 10 => v.e10 | 11 => v.e11
  | 12 => v.e12 | 13 => v.e13 | 14 => v.e14 | _ => v.e15

def Vec16.set {α : Type} (v : Vec16 α) (i : Nat) (x : α) : Vec16 α :=
  match i with
  | 0 => { v with e0 := x }   | 1 => { v with e1 := x }
  | 2 => { v with e2 := x }   | 3 => { v with e3 := x }
  | 4 => { v with e4 := x }   | 5 => { v with e5 := x }
  | 6 => { v with e6 := x }   | 7 => { v with e7 := x }
  | 8 => { v with e8 := x }   | 9 => { v with e9 := x }
  | 10 => { v with e10 := x } | 11 => { v with e11 := x }
  | 12 => { v with e12 := x } | 13 => { v with e13 := x }
  | 14 => { v with e14 := x } | _ => { v with e15 := x }

def Vec16.modify {α : Type} (v : Vec16 α) (i : Nat) (f : α → α) : Vec16 α :=
  match i with
  | 0 => { v with e0 := f v.e0 }   | 1 => { v with e1 := f v.e1 }
  | 2 => { v with e2 := f v.e2 }   | 3 => { v with e3 := f v.e3 }
  | 4 => { v with e4 := f v.e4 }   | 5 => { v with e5 := f v.e5 }
  | 6 => { v with e6 := f v.e6 }   | 7 => { v with e7 := f v.e7 }
  | 8 => { v with e8 := f v.e8 }   | 9 => { v with e9 := f v.e9 }
  | 10 => { v with e10 := f v.e10 } | 11 => { v with e11 := f v.e11 }
  | 12 => { v with e12 := f v.e12 } | 13 => { v with e13 := f v.e13 }
  | 14 => { v with e14 := f v.e14 } | _ => { v with e15 := f v.e15 }

def Vec16.map {α β : Type} (f : α → β) (v : Vec16 α) : Vec16 β :=
  ⟨f v.e0, f v.e1, f v.e2, f v.e3, f v.e4, f v.e5, f v.e6, f v.e7,
   f v.e8, f v.e9, f v.e10, f v.e11, f v.e12, f v.e13, f v.e14, f v.e15⟩

def Vec16.zipWith {α β γ : Type} (f : α → β → γ) (a : Vec16 α) (b : Vec16 β) : Vec16 γ :=
  ⟨f a.e0 b.e0, f a.e1 b.e1, f a.e2 b.e2, f a.e3 b.e3,
   f a.e4 b.e4, f a.e5 b.e5, f a.e6 b.e6, f a.e7 b.e7,
   f a.e8 b.e8, f a.e9 b.e9, f a.e10 b.e10, f a.e11 b.e11,
   f a.e12 b.e12, f a.e13 b.e13, f a.e14 b.e14, f a.e15 b.e15⟩

structure Vec17 (α : Type) where
  e0  : α
  e1  : α
  e2  : α
  e3  : α
  e4  : α
  e5  : α
  e6  : α
  e7  : α
  e8  : α
  e9  : α
  e10 : α
  e11 : α
  e12 : α
  e13 : α
  e14 : α
  e15 : α
  e16 : α

def Vec17.replicate {α : Type} (v : α) : Vec17 α :=
  ⟨v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v⟩

def Vec17.get {α : Type} (v : Vec17 α) (i : Nat) : α :=
  match i with
  | 0 => v.e0   | 1 => v.e1   | 2 => v.e2   | 3 => v.e3
  | 4 => v.e4   | 5 => v.e5   | 6 => v.e6   | 7 => v.e7
  | 8 => v.e8   | 9 => v.e9   | 10 => v.e10 | 11 => v.e11
  | 12 => v.e12 | 13 => v.e13 | 14 => v.e14 | 15 => v.e15
  | _ => v.e16

def Vec17.modify {α : Type} (v : Vec17 α) (i : Nat) (f : α → α) : Vec17 α :=
  match i with
  | 0 => { v with e0 := f v.e0 }   | 1 => { v with e1 := f v.e1 }
  | 2 => { v with e2 := f v.e2 }   | 3 => { v with e3 := f v.e3 }
  | 4 => { v with e4 := f v.e4 }   | 5 => { v with e5 := f v.e5 }
  | 6 => { v with e6 := f v.e6 }   | 7 => { v with e7 := f v.e7 }
  | 8 => { v with e8 := f v.e8 }   | 9 => { v with e9 := f v.e9 }
  | 10 => { v with e10 := f v.e10 } | 11 => { v with e11 := f v.e11 }
  | 12 => { v with e12 := f v.e12 } | 13 => { v with e13 := f v.e13 }
  | 14 => { v with e14 := f v.e14 } | 15 => { v with e15 := f v.e15 }
  | _ => { v with e16 := f v.e16 }

def Vec17.map {α β : Type} (f : α → β) (v : Vec17 α) : Vec17 β :=
  ⟨f v.e0, f v.e1, f v.e2, f v.e3, f v.e4, f v.e5, f v.e6, f v.e7,
   f v.e8, f v.e9, f v.e10, f v.e11, f v.e12, f v.e13, f v.e14, f v.e15, f v.e16⟩

def sort2 (a b : Nat) : Nat × Nat :=
  if decide (a ≤ b) then (a, b) else (b, a)

def sort3 (a b c : Nat) : Nat × Nat × Nat :=
  let (x, y) := sort2 a b
  let (y2, z) := sort2 y c
  let (x2, y3) := sort2 x y2
  (x2, y3, z)

def sort4 (a b c d : Nat) : Nat × Nat × Nat × Nat :=
  let (x0, x1) := sort2 a b
  let (x2, x3) := sort2 c d
  let (y0, y2) := sort2 x0 x2
  let (y1, y3) := sort2 x1 x3
  let (z1, z2) := sort2 y1 y2
  (y0, z1, z2, y3)

/-- Fast `sort4` when `a ≤ b` is already known (`3` comparisons instead of `5`). -/
def sort4ABLe (a b c d : Nat) : Nat × Nat × Nat × Nat :=
  let (x2, x3) := sort2 c d
  let (y0, y2) := sort2 a x2
  let (y1, y3) := sort2 b x3
  let (z1, z2) := sort2 y1 y2
  (y0, z1, z2, y3)

/-- Toggle single bit `b = 2^d` in `m` in O(1) native `Nat` arithmetic (ZERO `Nat.xor`!). -/
def flipBit (m b : Nat) : Nat :=
  if (m / b) % 2 == 0 then m + b else m - b

def bit8 (idx : Nat) : Nat :=
  match idx with
  | 0 => 1 | 1 => 2 | 2 => 4 | 3 => 8
  | 4 => 16 | 5 => 32 | 6 => 64 | _ => 128

def zeroVec16I : Vec16I := ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩

def vec16IntToVec16I (v : Vec16 Int) : Vec16I :=
  ⟨v.e0, v.e1, v.e2, v.e3, v.e4, v.e5, v.e6, v.e7,
   v.e8, v.e9, v.e10, v.e11, v.e12, v.e13, v.e14, v.e15⟩

/-! ### 2. SWAR-8 (56-bit Kronecker phase lanes) & SWAR-16 (56-bit coordinate lanes) Primitives -/

structure P2 where
  p : Nat
  n : Nat

def negP2 (x : P2) : P2 := ⟨x.n, x.p⟩
def addP2 (a b : P2) : P2 := ⟨a.p + b.p, a.n + b.n⟩
def cancelP2 (x : P2) : P2 := ⟨x.p - x.n, x.n - x.p⟩

def sh56_0  : Nat := 1
def sh56_1  : Nat := Nat.pow 2 56
def sh56_2  : Nat := Nat.pow 2 112
def sh56_3  : Nat := Nat.pow 2 168
def sh56_4  : Nat := Nat.pow 2 224
def sh56_5  : Nat := Nat.pow 2 280
def sh56_6  : Nat := Nat.pow 2 336
def sh56_7  : Nat := Nat.pow 2 392
def sh56_8  : Nat := Nat.pow 2 448
def sh56_9  : Nat := Nat.pow 2 504
def sh56_10 : Nat := Nat.pow 2 560
def sh56_11 : Nat := Nat.pow 2 616
def sh56_12 : Nat := Nat.pow 2 672
def sh56_13 : Nat := Nat.pow 2 728
def sh56_14 : Nat := Nat.pow 2 784
def sh56_15 : Nat := Nat.pow 2 840

def sh56 (r : Nat) : Nat :=
  match r with
  | 0 => sh56_0   | 1 => sh56_1   | 2 => sh56_2   | 3 => sh56_3
  | 4 => sh56_4   | 5 => sh56_5   | 6 => sh56_6   | 7 => sh56_7
  | 8 => sh56_8   | 9 => sh56_9   | 10 => sh56_10 | 11 => sh56_11
  | 12 => sh56_12 | 13 => sh56_13 | 14 => sh56_14 | _ => sh56_15

def lane56 (r : Nat) : Nat :=
  match r with
  | 0 => sh56_0 | 1 => sh56_1 | 2 => sh56_2 | 3 => sh56_3
  | 4 => sh56_4 | 5 => sh56_5 | 6 => sh56_6 | _ => sh56_7

abbrev SWAR16 := Nat × Nat

def swar16Zero : SWAR16 := (0, 0)

def swar16Add : SWAR16 → Nat → Int → SWAR16
  | (p, n), r, v =>
    match v with
    | Int.ofNat 0 => (p, n)
    | Int.ofNat k => (p + k * sh56 r, n)
    | Int.negSucc k => (p, n + (k + 1) * sh56 r)

def swar16AddP2 : SWAR16 → Nat → P2 → SWAR16
  | (p, n), r, v =>
    let s := sh56 r
    (p + v.p * s, n + v.n * s)

def swar16AddMaskP2 : SWAR16 → Nat → Nat → P2 → SWAR16
  | (p, n), mask, scale, v =>
    (p + (scale * v.p) * mask, n + (scale * v.n) * mask)

def swar16LaneDiff (p n : Nat) : Int :=
  Int.ofNat p - Int.ofNat n

/-- Flat 1-step unpack of 16 56-bit lanes `(pos, neg)` into a flat `Vec16I` (short-circuits `(0, 0)`!). -/
def swar16ToVec16I (pn : SWAR16) : Vec16I :=
  let (p, n) := pn
  if p == 0 && n == 0 then zeroVec16I
  else
    ⟨swar16LaneDiff (p % sh56_1) (n % sh56_1),
     swar16LaneDiff ((p / sh56_1) % sh56_1) ((n / sh56_1) % sh56_1),
     swar16LaneDiff ((p / sh56_2) % sh56_1) ((n / sh56_2) % sh56_1),
     swar16LaneDiff ((p / sh56_3) % sh56_1) ((n / sh56_3) % sh56_1),
     swar16LaneDiff ((p / sh56_4) % sh56_1) ((n / sh56_4) % sh56_1),
     swar16LaneDiff ((p / sh56_5) % sh56_1) ((n / sh56_5) % sh56_1),
     swar16LaneDiff ((p / sh56_6) % sh56_1) ((n / sh56_6) % sh56_1),
     swar16LaneDiff ((p / sh56_7) % sh56_1) ((n / sh56_7) % sh56_1),
     swar16LaneDiff ((p / sh56_8) % sh56_1) ((n / sh56_8) % sh56_1),
     swar16LaneDiff ((p / sh56_9) % sh56_1) ((n / sh56_9) % sh56_1),
     swar16LaneDiff ((p / sh56_10) % sh56_1) ((n / sh56_10) % sh56_1),
     swar16LaneDiff ((p / sh56_11) % sh56_1) ((n / sh56_11) % sh56_1),
     swar16LaneDiff ((p / sh56_12) % sh56_1) ((n / sh56_12) % sh56_1),
     swar16LaneDiff ((p / sh56_13) % sh56_1) ((n / sh56_13) % sh56_1),
     swar16LaneDiff ((p / sh56_14) % sh56_1) ((n / sh56_14) % sh56_1),
     swar16LaneDiff (p / sh56_15) (n / sh56_15)⟩

/-- Pack an 8-element signed weight vector `w` into reversed 56-bit-lane `(wp, wn) : P2`
    so `∑_{r=0}^7 (p_r - n_r) * w_r` is a single pair of 448-bit Kronecker `Nat.mul`s! -/
def packW8Rev (w : Vec8 Int) : P2 :=
  let addLane (acc : P2) (v : Int) (sh : Nat) : P2 :=
    match v with
    | Int.ofNat 0 => acc
    | Int.ofNat k => ⟨acc.p + k * sh, acc.n⟩
    | Int.negSucc k => ⟨acc.p, acc.n + (k + 1) * sh⟩
  let a0 := addLane ⟨0, 0⟩ w.e0 sh56_7
  let a1 := addLane a0 w.e1 sh56_6
  let a2 := addLane a1 w.e2 sh56_5
  let a3 := addLane a2 w.e3 sh56_4
  let a4 := addLane a3 w.e4 sh56_3
  let a5 := addLane a4 w.e5 sh56_2
  let a6 := addLane a5 w.e6 sh56_1
  addLane a6 w.e7 sh56_0

/-- Pure-`Nat` Kronecker contraction of 8-lane `x : P2` against reversed weight `wRev : P2`,
    returning `(pos, neg) : P2` (`pos - neg = ∑_r (p_r - n_r) * w_r`, zero carry in 56-bit lanes)! -/
def dotKronCancel (x wRev : P2) : P2 :=
  ⟨((x.p * wRev.p + x.n * wRev.n) / sh56_7) % sh56_1,
   ((x.p * wRev.n + x.n * wRev.p) / sh56_7) % sh56_1⟩

/-! ### 3. Canonical Constructive Half-Shells `bw16R8Half` (`2,160`) & `bw16R12Half` (`30,720`) -/

def rm14Weight8Supports : List (List Nat) :=
  let bools := [false, true]
  bools.flatMap fun a0 =>
  bools.flatMap fun a1 =>
  bools.flatMap fun a2 =>
  bools.flatMap fun a3 =>
  bools.flatMap fun a4 =>
    if !(a1 || a2 || a3 || a4) then []
    else
      let sup := (List.range 16).filter fun i =>
        let b0 := i % 2 == 1
        let b1 := (i / 2) % 2 == 1
        let b2 := (i / 4) % 2 == 1
        let b3 := (i / 8) % 2 == 1
        xor a0 (xor (a1 && b0) (xor (a2 && b1) (xor (a3 && b2) (a4 && b3))))
      [sup]

def vec16OfEntries (entries : List (Nat × Int)) : Vec16I :=
  let v := entries.foldl (fun (acc : Vec16 Int) (idx, val) => acc.set idx val) (Vec16.replicate (0 : Int))
  vec16IntToVec16I v

def mkSignsR8 (b t : Nat) (prod : Int) (acc : List (Nat × Int)) : List Nat → List (Nat × Int)
  | [] => acc
  | [i7] => (i7, prod) :: acc
  | i :: rest =>
    if t == 0 then
      mkSignsR8 b 1 prod ((i, 1) :: acc) rest
    else
      let st : Int := if (b / (2 ^ (t - 1))) % 2 == 1 then -1 else 1
      mkSignsR8 b (t + 1) (prod * st) ((i, st) :: acc) rest

def mkSignsR12 (b t : Nat) (prod : Int) (acc : List (Nat × Int)) : List Nat → List (Nat × Int)
  | [] => acc
  | [i7] => (i7, -prod) :: acc
  | i :: rest =>
    let st : Int := if (b / (2 ^ t)) % 2 == 1 then -1 else 1
    mkSignsR12 b (t + 1) (prod * st) ((i, st) :: acc) rest

/-- Canonical constructive `R₈⁺` half-shell (`240` weight-2 + `1,920` weight-8 = `2,160` vectors). -/
def bw16R8Half : List Vec16I :=
  let pairs := (List.range 16).flatMap fun i =>
    (List.range 16).flatMap fun j =>
      if decide (i < j) then
        [vec16OfEntries [(i, 2), (j, 2)], vec16OfEntries [(i, 2), (j, -2)]]
      else []
  let w8 := rm14Weight8Supports.flatMap fun sup =>
    (List.range 64).map fun b =>
      vec16OfEntries (mkSignsR8 b 0 1 [] sup)
  pairs ++ w8

/-- Canonical constructive `R₁₂⁺` half-shell (`30 × 8 × 128 = 30,720` vectors). -/
def bw16R12Half : List Vec16I :=
  rm14Weight8Supports.flatMap fun sup =>
    let outers := (List.range 16).filter (fun p => !sup.contains p)
    outers.flatMap fun pOut =>
      (List.range 128).map fun b =>
        vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] sup)

/-! ### 4. Flat 30-Support `Vec8 (Vec8 P2)` SWAR FWHT & Pure-`Nat` Kronecker Base Tensor Assembly -/

def fwht8 (v : Vec8 P2) : Vec8 P2 :=
  let s0 : P2 := ⟨v.e0.p + v.e1.p, v.e0.n + v.e1.n⟩; let d0 : P2 := ⟨v.e0.p + v.e1.n, v.e0.n + v.e1.p⟩
  let s1 : P2 := ⟨v.e2.p + v.e3.p, v.e2.n + v.e3.n⟩; let d1 : P2 := ⟨v.e2.p + v.e3.n, v.e2.n + v.e3.p⟩
  let s2 : P2 := ⟨v.e4.p + v.e5.p, v.e4.n + v.e5.n⟩; let d2 : P2 := ⟨v.e4.p + v.e5.n, v.e4.n + v.e5.p⟩
  let s3 : P2 := ⟨v.e6.p + v.e7.p, v.e6.n + v.e7.n⟩; let d3 : P2 := ⟨v.e6.p + v.e7.n, v.e6.n + v.e7.p⟩
  let t0 : P2 := ⟨s0.p + s1.p, s0.n + s1.n⟩; let t2 : P2 := ⟨s0.p + s1.n, s0.n + s1.p⟩
  let t1 : P2 := ⟨d0.p + d1.p, d0.n + d1.n⟩; let t3 : P2 := ⟨d0.p + d1.n, d0.n + d1.p⟩
  let t4 : P2 := ⟨s2.p + s3.p, s2.n + s3.n⟩; let t6 : P2 := ⟨s2.p + s3.n, s2.n + s3.p⟩
  let t5 : P2 := ⟨d2.p + d3.p, d2.n + d3.n⟩; let t7 : P2 := ⟨d2.p + d3.n, d2.n + d3.p⟩
  ⟨⟨t0.p + t4.p, t0.n + t4.n⟩, ⟨t1.p + t5.p, t1.n + t5.n⟩,
   ⟨t2.p + t6.p, t2.n + t6.n⟩, ⟨t3.p + t7.p, t3.n + t7.n⟩,
   ⟨t0.p + t4.n, t0.n + t4.p⟩, ⟨t1.p + t5.n, t1.n + t5.p⟩,
   ⟨t2.p + t6.n, t2.n + t6.p⟩, ⟨t3.p + t7.n, t3.n + t7.p⟩⟩

def addVec8P2 (a b : Vec8 P2) : Vec8 P2 :=
  ⟨⟨a.e0.p + b.e0.p, a.e0.n + b.e0.n⟩, ⟨a.e1.p + b.e1.p, a.e1.n + b.e1.n⟩,
   ⟨a.e2.p + b.e2.p, a.e2.n + b.e2.n⟩, ⟨a.e3.p + b.e3.p, a.e3.n + b.e3.n⟩,
   ⟨a.e4.p + b.e4.p, a.e4.n + b.e4.n⟩, ⟨a.e5.p + b.e5.p, a.e5.n + b.e5.n⟩,
   ⟨a.e6.p + b.e6.p, a.e6.n + b.e6.n⟩, ⟨a.e7.p + b.e7.p, a.e7.n + b.e7.n⟩⟩

def subVec8P2 (a b : Vec8 P2) : Vec8 P2 :=
  ⟨⟨a.e0.p + b.e0.n, a.e0.n + b.e0.p⟩, ⟨a.e1.p + b.e1.n, a.e1.n + b.e1.p⟩,
   ⟨a.e2.p + b.e2.n, a.e2.n + b.e2.p⟩, ⟨a.e3.p + b.e3.n, a.e3.n + b.e3.p⟩,
   ⟨a.e4.p + b.e4.n, a.e4.n + b.e4.p⟩, ⟨a.e5.p + b.e5.n, a.e5.n + b.e5.p⟩,
   ⟨a.e6.p + b.e6.n, a.e6.n + b.e6.p⟩, ⟨a.e7.p + b.e7.n, a.e7.n + b.e7.p⟩⟩

def fwht64 (m : Vec8 (Vec8 P2)) : Vec8 (Vec8 P2) :=
  let r0 := fwht8 m.e0; let r1 := fwht8 m.e1; let r2 := fwht8 m.e2; let r3 := fwht8 m.e3
  let r4 := fwht8 m.e4; let r5 := fwht8 m.e5; let r6 := fwht8 m.e6; let r7 := fwht8 m.e7
  let s0 := addVec8P2 r0 r1; let d0 := subVec8P2 r0 r1
  let s1 := addVec8P2 r2 r3; let d1 := subVec8P2 r2 r3
  let s2 := addVec8P2 r4 r5; let d2 := subVec8P2 r4 r5
  let s3 := addVec8P2 r6 r7; let d3 := subVec8P2 r6 r7
  let t0 := addVec8P2 s0 s1; let t2 := subVec8P2 s0 s1
  let t1 := addVec8P2 d0 d1; let t3 := subVec8P2 d0 d1
  let t4 := addVec8P2 s2 s3; let t6 := subVec8P2 s2 s3
  let t5 := addVec8P2 d2 d3; let t7 := subVec8P2 d2 d3
  ⟨addVec8P2 t0 t4, addVec8P2 t1 t5, addVec8P2 t2 t6, addVec8P2 t3 t7,
   subVec8P2 t0 t4, subVec8P2 t1 t5, subVec8P2 t2 t6, subVec8P2 t3 t7⟩

def add64 (a b : Vec8 (Vec8 P2)) : Vec8 (Vec8 P2) :=
  ⟨addVec8P2 a.e0 b.e0, addVec8P2 a.e1 b.e1, addVec8P2 a.e2 b.e2, addVec8P2 a.e3 b.e3,
   addVec8P2 a.e4 b.e4, addVec8P2 a.e5 b.e5, addVec8P2 a.e6 b.e6, addVec8P2 a.e7 b.e7⟩

def sub64 (a b : Vec8 (Vec8 P2)) : Vec8 (Vec8 P2) :=
  ⟨subVec8P2 a.e0 b.e0, subVec8P2 a.e1 b.e1, subVec8P2 a.e2 b.e2, subVec8P2 a.e3 b.e3,
   subVec8P2 a.e4 b.e4, subVec8P2 a.e5 b.e5, subVec8P2 a.e6 b.e6, subVec8P2 a.e7 b.e7⟩

def mapVec8P2 (wRev : P2) (v : Vec8 P2) : Vec8 P2 :=
  ⟨dotKronCancel v.e0 wRev, dotKronCancel v.e1 wRev, dotKronCancel v.e2 wRev, dotKronCancel v.e3 wRev,
   dotKronCancel v.e4 wRev, dotKronCancel v.e5 wRev, dotKronCancel v.e6 wRev, dotKronCancel v.e7 wRev⟩

def map64Dot (wRev : P2) (m : Vec8 (Vec8 P2)) : Vec8 (Vec8 P2) :=
  ⟨mapVec8P2 wRev m.e0, mapVec8P2 wRev m.e1, mapVec8P2 wRev m.e2, mapVec8P2 wRev m.e3,
   mapVec8P2 wRev m.e4, mapVec8P2 wRev m.e5, mapVec8P2 wRev m.e6, mapVec8P2 wRev m.e7⟩

def phaseIdx8Nat (dot : Int) : Option Nat :=
  let m := ((dot % 32) + 32) % 32
  if m % 4 == 0 then some (m / 4).toNat else none

def mkRow8Phase (base kA kB kC kLast : Int) : Option (Vec8 P2) :=
  match phaseIdx8Nat (base + kA + kB + kC + kLast),
        phaseIdx8Nat (base - kA + kB + kC - kLast),
        phaseIdx8Nat (base + kA - kB + kC - kLast),
        phaseIdx8Nat (base - kA - kB + kC + kLast),
        phaseIdx8Nat (base + kA + kB - kC - kLast),
        phaseIdx8Nat (base - kA + kB - kC + kLast),
        phaseIdx8Nat (base + kA - kB - kC + kLast),
        phaseIdx8Nat (base - kA - kB - kC - kLast) with
  | some r0, some r1, some r2, some r3, some r4, some r5, some r6, some r7 =>
    some ⟨⟨lane56 r0, 0⟩, ⟨lane56 r1, 0⟩, ⟨lane56 r2, 0⟩, ⟨lane56 r3, 0⟩,
          ⟨lane56 r4, 0⟩, ⟨lane56 r5, 0⟩, ⟨lane56 r6, 0⟩, ⟨lane56 r7, 0⟩⟩
  | _, _, _, _, _, _, _, _ => none

def buildMat64Phase (s0 kA kB kC kD kE kF kLast : Int) : Option (Vec8 (Vec8 P2)) :=
  match mkRow8Phase (s0 + kD + kE + kF) kA kB kC ( kLast),
        mkRow8Phase (s0 - kD + kE + kF) kA kB kC (-kLast),
        mkRow8Phase (s0 + kD - kE + kF) kA kB kC (-kLast),
        mkRow8Phase (s0 - kD - kE + kF) kA kB kC ( kLast),
        mkRow8Phase (s0 + kD + kE - kF) kA kB kC (-kLast),
        mkRow8Phase (s0 - kD + kE - kF) kA kB kC ( kLast),
        mkRow8Phase (s0 + kD - kE - kF) kA kB kC ( kLast),
        mkRow8Phase (s0 - kD - kE - kF) kA kB kC (-kLast) with
  | some m0, some m1, some m2, some m3, some m4, some m5, some m6, some m7 =>
    some ⟨m0, m1, m2, m3, m4, m5, m6, m7⟩
  | _, _, _, _, _, _, _, _ => none

def mkWeightVec8 (f : Fin 8 → Int) : Vec8 Int :=
  ⟨f ⟨0, by decide⟩, f ⟨1, by decide⟩, f ⟨2, by decide⟩, f ⟨3, by decide⟩,
   f ⟨4, by decide⟩, f ⟨5, by decide⟩, f ⟨6, by decide⟩, f ⟨7, by decide⟩⟩

def w8_0m  : Vec8 Int := mkWeightVec8 fun r => cvv8LoNum  * (envR8Min r).d0
def w8_1m  : Vec8 Int := mkWeightVec8 fun r => cvv8LoNum  * (envR8Min r).d1
def w8_2m  : Vec8 Int := mkWeightVec8 fun r => cvv8LoNum  * (envR8Min r).d2
def w8_0p  : Vec8 Int := mkWeightVec8 fun r => cI8HiNum   * (envR8Max r).d0
def w8_1p  : Vec8 Int := mkWeightVec8 fun r => cI8HiNum   * (envR8Max r).d1
def w8_2p  : Vec8 Int := mkWeightVec8 fun r => cI8HiNum   * (envR8Max r).d2

def w12_0m : Vec8 Int := mkWeightVec8 fun r => cvv12LoNum * (envR12Min r).d0
def w12_1m : Vec8 Int := mkWeightVec8 fun r => cvv12LoNum * (envR12Min r).d1
def w12_2m : Vec8 Int := mkWeightVec8 fun r => cvv12LoNum * (envR12Min r).d2
def w12_0p : Vec8 Int := mkWeightVec8 fun r => cI12HiNum  * (envR12Max r).d0
def w12_1p : Vec8 Int := mkWeightVec8 fun r => cI12HiNum  * (envR12Max r).d1
def w12_2p : Vec8 Int := mkWeightVec8 fun r => cI12HiNum  * (envR12Max r).d2

def w8_0mP : P2 := packW8Rev w8_0m
def w8_1mP : P2 := packW8Rev w8_1m
def w8_2mP : P2 := packW8Rev w8_2m
def w8_0pP : P2 := packW8Rev w8_0p
def w8_1pP : P2 := packW8Rev w8_1p
def w8_2pP : P2 := packW8Rev w8_2p

def shiftVec8 (w : Vec8 Int) (dlt : Nat) : Vec8 Int :=
  ⟨w.get (dlt % 8), w.get ((1 + dlt) % 8), w.get ((2 + dlt) % 8), w.get ((3 + dlt) % 8),
   w.get ((4 + dlt) % 8), w.get ((5 + dlt) % 8), w.get ((6 + dlt) % 8), w.get ((7 + dlt) % 8)⟩

def sumShiftedVec8P2 (w : Vec8 Int) (cnt : Vec8 Nat) : P2 :=
  let entry (r : Nat) : Int :=
    Int.ofNat cnt.e0 * w.get r +
    Int.ofNat cnt.e1 * w.get ((r + 1) % 8) +
    Int.ofNat cnt.e2 * w.get ((r + 2) % 8) +
    Int.ofNat cnt.e3 * w.get ((r + 3) % 8) +
    Int.ofNat cnt.e4 * w.get ((r + 4) % 8) +
    Int.ofNat cnt.e5 * w.get ((r + 5) % 8) +
    Int.ofNat cnt.e6 * w.get ((r + 6) % 8) +
    Int.ofNat cnt.e7 * w.get ((r + 7) % 8)
  packW8Rev ⟨entry 0, entry 1, entry 2, entry 3, entry 4, entry 5, entry 6, entry 7⟩

def evalMat64R8 (m : Vec8 (Vec8 P2)) (mask8 : Nat) : P2 :=
  let m6 := (mask8 / 2) % 64
  let idx := if (mask8 / 128) % 2 == 1 then 63 - m6 else m6
  (m.get (idx / 8)).get (idx % 8)

def evalMat128R12 (lo hi : Vec8 (Vec8 P2)) (mask8 : Nat) : P2 :=
  let m7 := mask8 % 128
  if (mask8 / 128) % 2 == 1 then
    let idx := 127 - m7
    let v := if idx / 64 == 0 then (lo.get (idx / 8)).get (idx % 8) else (hi.get ((idx - 64) / 8)).get (idx % 8)
    negP2 v
  else
    if m7 / 64 == 0 then (lo.get (m7 / 8)).get (m7 % 8) else (hi.get ((m7 - 64) / 8)).get (m7 % 8)

structure BaseAcc where
  m0Sh   : Int
  gSh    : SWAR16
  m0     : Vec16 SWAR16
  qab    : Vec16 SWAR16
  g3Tri  : Vec16 (Vec16 SWAR16)
  g3Out2 : Vec16 SWAR16
  g3Out3 : SWAR16
  s4Tri  : Vec16 (Vec16 (Vec16 SWAR16))
  s4Out2 : Vec16 (Vec16 SWAR16)
  s4Out3 : Vec16 SWAR16
  s4Out4 : SWAR16

def BaseAcc.empty : BaseAcc :=
  let z1 := Vec16.replicate swar16Zero
  let z2 := Vec16.replicate z1
  let z3 := Vec16.replicate z2
  { m0Sh := 0, gSh := swar16Zero, m0 := z1, qab := z1,
    g3Tri := z2, g3Out2 := z1, g3Out3 := swar16Zero,
    s4Tri := z3, s4Out2 := z2, s4Out3 := z1, s4Out4 := swar16Zero }

/-- Unpacked flat `Vec16I` base-block tensors (all at scale `2^34`, `O(1)` lookup!). -/
structure BaseBlocks34 where
  m0Sh   : Int
  gSh    : Vec16I
  m0     : Vec16 Vec16I
  qab    : Vec16 Vec16I
  g3Tri  : Vec16 (Vec16 Vec16I)
  g3Out2 : Vec16 Vec16I
  g3Out3 : Vec16I
  s4Tri  : Vec16 (Vec16 (Vec16 Vec16I))
  s4Out2 : Vec16 (Vec16 Vec16I)
  s4Out3 : Vec16 Vec16I
  s4Out4 : Vec16I

theorem vec16I_beq_eq (a b : Vec16I) (h : a.beq b = true) : a = b := by
  cases a; cases b
  simp only [Vec16I.beq, Bool.and_eq_true, beq_iff_eq] at h
  simp [h]

def vec16Beq {α : Type} (eq : α → α → Bool) (a b : Vec16 α) : Bool :=
  (((eq a.e0 b.e0 && eq a.e1 b.e1) && (eq a.e2 b.e2 && eq a.e3 b.e3)) &&
   ((eq a.e4 b.e4 && eq a.e5 b.e5) && (eq a.e6 b.e6 && eq a.e7 b.e7))) &&
  (((eq a.e8 b.e8 && eq a.e9 b.e9) && (eq a.e10 b.e10 && eq a.e11 b.e11)) &&
   ((eq a.e12 b.e12 && eq a.e13 b.e13) && (eq a.e14 b.e14 && eq a.e15 b.e15)))

theorem vec16Beq_eq {α : Type} (eq : α → α → Bool)
    (heq : ∀ x y, eq x y = true → x = y) (a b : Vec16 α) (h : vec16Beq eq a b = true) : a = b := by
  cases a; cases b
  simp only [vec16Beq, Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨h0, h1⟩, ⟨h2, h3⟩⟩, ⟨⟨h4, h5⟩, ⟨h6, h7⟩⟩⟩, ⟨⟨⟨h8, h9⟩, ⟨h10, h11⟩⟩, ⟨⟨h12, h13⟩, ⟨h14, h15⟩⟩⟩⟩
  rw [heq _ _ h0, heq _ _ h1, heq _ _ h2, heq _ _ h3,
      heq _ _ h4, heq _ _ h5, heq _ _ h6, heq _ _ h7,
      heq _ _ h8, heq _ _ h9, heq _ _ h10, heq _ _ h11,
      heq _ _ h12, heq _ _ h13, heq _ _ h14, heq _ _ h15]

/-- Pure-`Bool` structural equality on `BaseBlocks34` (ZERO `Decidable.isTrue` proof-tree allocation!). -/
def eqBaseBlocks34 (a b : BaseBlocks34) : Bool :=
  let eq1 := vec16Beq Vec16I.beq
  let eq2 := vec16Beq eq1
  let eq3 := vec16Beq eq2
  (a.m0Sh == b.m0Sh) &&
  Vec16I.beq a.gSh b.gSh &&
  eq1 a.m0 b.m0 &&
  eq1 a.qab b.qab &&
  eq2 a.g3Tri b.g3Tri &&
  eq1 a.g3Out2 b.g3Out2 &&
  Vec16I.beq a.g3Out3 b.g3Out3 &&
  eq3 a.s4Tri b.s4Tri &&
  eq2 a.s4Out2 b.s4Out2 &&
  eq1 a.s4Out3 b.s4Out3 &&
  Vec16I.beq a.s4Out4 b.s4Out4

theorem eqBaseBlocks34_eq (a b : BaseBlocks34) (h : eqBaseBlocks34 a b = true) : a = b := by
  cases a; cases b
  simp only [eqBaseBlocks34, Bool.and_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hm0s, hgsh⟩, hm0⟩, hqab⟩, hg3t⟩, hg3o2⟩, hg3o3⟩, hs4t⟩, hs4o2⟩, hs4o3⟩, hs4o4⟩
  have h1 := vec16Beq_eq Vec16I.beq vec16I_beq_eq
  have h2 := vec16Beq_eq (vec16Beq Vec16I.beq) h1
  have h3 := vec16Beq_eq (vec16Beq (vec16Beq Vec16I.beq)) h2
  rw [hm0s, vec16I_beq_eq _ _ hgsh, h1 _ _ hm0, h1 _ _ hqab, h2 _ _ hg3t,
      h1 _ _ hg3o2, vec16I_beq_eq _ _ hg3o3, h3 _ _ hs4t, h2 _ _ hs4o2,
      h1 _ _ hs4o3, vec16I_beq_eq _ _ hs4o4]

def addBaseBlocks34 (a b : BaseBlocks34) : BaseBlocks34 :=
  { m0Sh   := a.m0Sh + b.m0Sh,
    gSh    := Vec16I.add a.gSh b.gSh,
    m0     := Vec16.zipWith Vec16I.add a.m0 b.m0,
    qab    := Vec16.zipWith Vec16I.add a.qab b.qab,
    g3Tri  := Vec16.zipWith (Vec16.zipWith Vec16I.add) a.g3Tri b.g3Tri,
    g3Out2 := Vec16.zipWith Vec16I.add a.g3Out2 b.g3Out2,
    g3Out3 := Vec16I.add a.g3Out3 b.g3Out3,
    s4Tri  := Vec16.zipWith (Vec16.zipWith (Vec16.zipWith Vec16I.add)) a.s4Tri b.s4Tri,
    s4Out2 := Vec16.zipWith (Vec16.zipWith Vec16I.add) a.s4Out2 b.s4Out2,
    s4Out3 := Vec16.zipWith Vec16I.add a.s4Out3 b.s4Out3,
    s4Out4 := Vec16I.add a.s4Out4 b.s4Out4 }

/-- Compact direct `Vec16`-indexed packed-`Nat` representation of a `BaseBlocks34` checkpoint
    (56-bit signed lanes, bias `+2^55`, `0` = `zeroVec16I`, `O(1)` direct access with ZERO `Vec16.modify`!).
    Never trusted — always verified by `decide +kernel` equality against `assembleBaseHalfA`/`B`! -/
structure PackedBase34 where
  m0Sh   : Int
  gSh    : Nat
  m0     : Vec16 Nat
  qab    : Vec16 Nat
  g3Tri  : Vec16 (Vec16 Nat)
  g3Out2 : Vec16 Nat
  g3Out3 : Nat
  s4Tri  : Vec16 (Vec16 (Vec16 Nat))
  s4Out2 : Vec16 (Vec16 Nat)
  s4Out3 : Vec16 Nat
  s4Out4 : Nat

def zRow16N : Vec16 Nat := Vec16.replicate 0
def zMat16N : Vec16 (Vec16 Nat) := Vec16.replicate zRow16N

def PB_BIAS_NAT : Nat := Nat.pow 2 55
def PB_BIAS3_NAT : Nat := 3 * PB_BIAS_NAT
def PB_BIAS_INT : Int := Int.ofNat PB_BIAS_NAT

def unpackVec16I56 (w : Nat) : Vec16I :=
  if w == 0 then zeroVec16I
  else
    let dec (d : Nat) : Int := Int.ofNat d - PB_BIAS_INT
    ⟨dec (w % sh56_1),
     dec ((w / sh56_1) % sh56_1),
     dec ((w / sh56_2) % sh56_1),
     dec ((w / sh56_3) % sh56_1),
     dec ((w / sh56_4) % sh56_1),
     dec ((w / sh56_5) % sh56_1),
     dec ((w / sh56_6) % sh56_1),
     dec ((w / sh56_7) % sh56_1),
     dec ((w / sh56_8) % sh56_1),
     dec ((w / sh56_9) % sh56_1),
     dec ((w / sh56_10) % sh56_1),
     dec ((w / sh56_11) % sh56_1),
     dec ((w / sh56_12) % sh56_1),
     dec ((w / sh56_13) % sh56_1),
     dec ((w / sh56_14) % sh56_1),
     dec (w / sh56_15)⟩

def laneVal56_0 (w : Nat) : Nat :=
  if w == 0 then PB_BIAS_NAT else w % sh56_1

def laneVal56 (w d : Nat) : Nat :=
  if w == 0 then PB_BIAS_NAT else (w / d) % sh56_1

def laneVal56Top (w : Nat) : Nat :=
  if w == 0 then PB_BIAS_NAT else w / sh56_15

def eqLaneSum4_0 (w0 w1 w2 w3 wF : Nat) : Bool :=
  (laneVal56_0 w0 + laneVal56_0 w1) + (laneVal56_0 w2 + laneVal56_0 w3) ==
  laneVal56_0 wF + PB_BIAS3_NAT

def eqLaneSum4 (w0 w1 w2 w3 wF d : Nat) : Bool :=
  (laneVal56 w0 d + laneVal56 w1 d) + (laneVal56 w2 d + laneVal56 w3 d) ==
  laneVal56 wF d + PB_BIAS3_NAT

def eqLaneSum4Top (w0 w1 w2 w3 wF : Nat) : Bool :=
  (laneVal56Top w0 + laneVal56Top w1) + (laneVal56Top w2 + laneVal56Top w3) ==
  laneVal56Top wF + PB_BIAS3_NAT

/-- Pure-`Nat` zero-short-circuiting 4-way packed sum equality (`0` `Int` allocations!). -/
def eqSum4Vec16I (w0 w1 w2 w3 wF : Nat) : Bool :=
  if w0 == 0 && w1 == 0 && w2 == 0 && w3 == 0 && wF == 0 then true
  else if w1 == 0 && w2 == 0 && w3 == 0 && w0 == wF then true
  else if w0 == 0 && w2 == 0 && w3 == 0 && w1 == wF then true
  else if w0 == 0 && w1 == 0 && w3 == 0 && w2 == wF then true
  else if w0 == 0 && w1 == 0 && w2 == 0 && w3 == wF then true
  else
    (((eqLaneSum4_0 w0 w1 w2 w3 wF && eqLaneSum4 w0 w1 w2 w3 wF sh56_1) &&
      (eqLaneSum4 w0 w1 w2 w3 wF sh56_2 && eqLaneSum4 w0 w1 w2 w3 wF sh56_3)) &&
     ((eqLaneSum4 w0 w1 w2 w3 wF sh56_4 && eqLaneSum4 w0 w1 w2 w3 wF sh56_5) &&
      (eqLaneSum4 w0 w1 w2 w3 wF sh56_6 && eqLaneSum4 w0 w1 w2 w3 wF sh56_7))) &&
    (((eqLaneSum4 w0 w1 w2 w3 wF sh56_8 && eqLaneSum4 w0 w1 w2 w3 wF sh56_9) &&
      (eqLaneSum4 w0 w1 w2 w3 wF sh56_10 && eqLaneSum4 w0 w1 w2 w3 wF sh56_11)) &&
     ((eqLaneSum4 w0 w1 w2 w3 wF sh56_12 && eqLaneSum4 w0 w1 w2 w3 wF sh56_13) &&
      (eqLaneSum4 w0 w1 w2 w3 wF sh56_14 && eqLaneSum4Top w0 w1 w2 w3 wF)))

private theorem vec16I_add_zero_left (v : Vec16I) : Vec16I.add zeroVec16I v = v := by
  cases v; simp [Vec16I.add, zeroVec16I]

private theorem vec16I_add_zero_right (v : Vec16I) : Vec16I.add v zeroVec16I = v := by
  cases v; simp [Vec16I.add, zeroVec16I]

theorem laneSum4_sound (d0 d1 d2 d3 dF : Nat)
    (h : ((d0 + d1) + (d2 + d3) == dF + PB_BIAS3_NAT) = true) :
    ((Int.ofNat d0 - PB_BIAS_INT) + (Int.ofNat d1 - PB_BIAS_INT)) +
    ((Int.ofNat d2 - PB_BIAS_INT) + (Int.ofNat d3 - PB_BIAS_INT)) =
    Int.ofNat dF - PB_BIAS_INT := by
  simp only [beq_iff_eq, PB_BIAS3_NAT, PB_BIAS_INT, Int.ofNat_eq_natCast] at h ⊢
  omega

theorem unpackVec16I56_eq_lanes (w : Nat) :
    unpackVec16I56 w =
    ⟨Int.ofNat (laneVal56_0 w) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_1) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_2) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_3) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_4) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_5) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_6) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_7) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_8) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_9) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_10) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_11) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_12) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_13) - PB_BIAS_INT,
     Int.ofNat (laneVal56 w sh56_14) - PB_BIAS_INT,
     Int.ofNat (laneVal56Top w) - PB_BIAS_INT⟩ := by
  by_cases hw : (w == 0) = true
  · simp [unpackVec16I56, laneVal56_0, laneVal56, laneVal56Top, hw, zeroVec16I, PB_BIAS_INT]
  · simp [unpackVec16I56, laneVal56_0, laneVal56, laneVal56Top, hw]

theorem eqSum4Vec16I_eq (w0 w1 w2 w3 wF : Nat)
    (h : eqSum4Vec16I w0 w1 w2 w3 wF = true) :
    Vec16I.add (Vec16I.add (unpackVec16I56 w0) (unpackVec16I56 w1))
               (Vec16I.add (unpackVec16I56 w2) (unpackVec16I56 w3)) =
    unpackVec16I56 wF := by
  unfold eqSum4Vec16I at h
  split at h
  · rename_i hc
    simp only [Bool.and_eq_true, beq_iff_eq] at hc
    rcases hc with ⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, rfl⟩
    rfl
  · split at h
    · rename_i hc
      simp only [Bool.and_eq_true, beq_iff_eq] at hc
      rcases hc with ⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩
      simp [unpackVec16I56, vec16I_add_zero_right]
    · split at h
      · rename_i hc
        simp only [Bool.and_eq_true, beq_iff_eq] at hc
        rcases hc with ⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩
        simp [unpackVec16I56, vec16I_add_zero_left, vec16I_add_zero_right]
      · split at h
        · rename_i hc
          simp only [Bool.and_eq_true, beq_iff_eq] at hc
          rcases hc with ⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩
          simp [unpackVec16I56, vec16I_add_zero_left, vec16I_add_zero_right]
        · split at h
          · rename_i hc
            simp only [Bool.and_eq_true, beq_iff_eq] at hc
            rcases hc with ⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩
            simp [unpackVec16I56, vec16I_add_zero_left, vec16I_add_zero_right]
          · simp only [Bool.and_eq_true] at h
            rcases h with ⟨⟨⟨⟨h0, h1⟩, ⟨h2, h3⟩⟩, ⟨⟨h4, h5⟩, ⟨h6, h7⟩⟩⟩,
                           ⟨⟨⟨h8, h9⟩, ⟨h10, h11⟩⟩, ⟨⟨h12, h13⟩, ⟨h14, h15⟩⟩⟩⟩
            rw [unpackVec16I56_eq_lanes w0, unpackVec16I56_eq_lanes w1,
                unpackVec16I56_eq_lanes w2, unpackVec16I56_eq_lanes w3,
                unpackVec16I56_eq_lanes wF]
            simp only [Vec16I.add,
              laneSum4_sound _ _ _ _ _ h0,  laneSum4_sound _ _ _ _ _ h1,
              laneSum4_sound _ _ _ _ _ h2,  laneSum4_sound _ _ _ _ _ h3,
              laneSum4_sound _ _ _ _ _ h4,  laneSum4_sound _ _ _ _ _ h5,
              laneSum4_sound _ _ _ _ _ h6,  laneSum4_sound _ _ _ _ _ h7,
              laneSum4_sound _ _ _ _ _ h8,  laneSum4_sound _ _ _ _ _ h9,
              laneSum4_sound _ _ _ _ _ h10, laneSum4_sound _ _ _ _ _ h11,
              laneSum4_sound _ _ _ _ _ h12, laneSum4_sound _ _ _ _ _ h13,
              laneSum4_sound _ _ _ _ _ h14, laneSum4_sound _ _ _ _ _ h15]

def vec16Sum4 {α : Type} (chk : α → α → α → α → α → Bool)
    (a0 a1 a2 a3 aF : Vec16 α) : Bool :=
  (((chk a0.e0 a1.e0 a2.e0 a3.e0 aF.e0 && chk a0.e1 a1.e1 a2.e1 a3.e1 aF.e1) &&
    (chk a0.e2 a1.e2 a2.e2 a3.e2 aF.e2 && chk a0.e3 a1.e3 a2.e3 a3.e3 aF.e3)) &&
   ((chk a0.e4 a1.e4 a2.e4 a3.e4 aF.e4 && chk a0.e5 a1.e5 a2.e5 a3.e5 aF.e5) &&
    (chk a0.e6 a1.e6 a2.e6 a3.e6 aF.e6 && chk a0.e7 a1.e7 a2.e7 a3.e7 aF.e7))) &&
  (((chk a0.e8 a1.e8 a2.e8 a3.e8 aF.e8 && chk a0.e9 a1.e9 a2.e9 a3.e9 aF.e9) &&
    (chk a0.e10 a1.e10 a2.e10 a3.e10 aF.e10 && chk a0.e11 a1.e11 a2.e11 a3.e11 aF.e11)) &&
   ((chk a0.e12 a1.e12 a2.e12 a3.e12 aF.e12 && chk a0.e13 a1.e13 a2.e13 a3.e13 aF.e13) &&
    (chk a0.e14 a1.e14 a2.e14 a3.e14 aF.e14 && chk a0.e15 a1.e15 a2.e15 a3.e15 aF.e15)))

theorem vec16Sum4_eq {α β : Type}
    (chk : α → α → α → α → α → Bool) (unp : α → β) (add : β → β → β)
    (hchk : ∀ x0 x1 x2 x3 xF, chk x0 x1 x2 x3 xF = true →
      add (add (unp x0) (unp x1)) (add (unp x2) (unp x3)) = unp xF)
    (a0 a1 a2 a3 aF : Vec16 α) (h : vec16Sum4 chk a0 a1 a2 a3 aF = true) :
    Vec16.zipWith add (Vec16.zipWith add (a0.map unp) (a1.map unp))
                      (Vec16.zipWith add (a2.map unp) (a3.map unp)) = aF.map unp := by
  cases a0; cases a1; cases a2; cases a3; cases aF
  simp only [vec16Sum4, Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨h0, h1⟩, ⟨h2, h3⟩⟩, ⟨⟨h4, h5⟩, ⟨h6, h7⟩⟩⟩,
                 ⟨⟨⟨h8, h9⟩, ⟨h10, h11⟩⟩, ⟨⟨h12, h13⟩, ⟨h14, h15⟩⟩⟩⟩
  simp only [Vec16.map, Vec16.zipWith,
    hchk _ _ _ _ _ h0, hchk _ _ _ _ _ h1, hchk _ _ _ _ _ h2, hchk _ _ _ _ _ h3,
    hchk _ _ _ _ _ h4, hchk _ _ _ _ _ h5, hchk _ _ _ _ _ h6, hchk _ _ _ _ _ h7,
    hchk _ _ _ _ _ h8, hchk _ _ _ _ _ h9, hchk _ _ _ _ _ h10, hchk _ _ _ _ _ h11,
    hchk _ _ _ _ _ h12, hchk _ _ _ _ _ h13, hchk _ _ _ _ _ h14, hchk _ _ _ _ _ h15]

def unpackBase34 (p : PackedBase34) : BaseBlocks34 :=
  { m0Sh   := p.m0Sh,
    gSh    := unpackVec16I56 p.gSh,
    m0     := p.m0.map unpackVec16I56,
    qab    := p.qab.map unpackVec16I56,
    g3Tri  := p.g3Tri.map (fun row => row.map unpackVec16I56),
    g3Out2 := p.g3Out2.map unpackVec16I56,
    g3Out3 := unpackVec16I56 p.g3Out3,
    s4Tri  := p.s4Tri.map (fun pl => pl.map (fun row => row.map unpackVec16I56)),
    s4Out2 := p.s4Out2.map (fun row => row.map unpackVec16I56),
    s4Out3 := p.s4Out3.map unpackVec16I56,
    s4Out4 := unpackVec16I56 p.s4Out4 }

def BaseAcc.unpack (acc : BaseAcc) : BaseBlocks34 :=
  { m0Sh   := acc.m0Sh,
    gSh    := swar16ToVec16I acc.gSh,
    m0     := acc.m0.map swar16ToVec16I,
    qab    := acc.qab.map swar16ToVec16I,
    g3Tri  := acc.g3Tri.map (fun row => row.map swar16ToVec16I),
    g3Out2 := acc.g3Out2.map swar16ToVec16I,
    g3Out3 := swar16ToVec16I acc.g3Out3,
    s4Tri  := acc.s4Tri.map (fun pl => pl.map (fun row => row.map swar16ToVec16I)),
    s4Out2 := acc.s4Out2.map (fun row => row.map swar16ToVec16I),
    s4Out3 := acc.s4Out3.map swar16ToVec16I,
    s4Out4 := swar16ToVec16I acc.s4Out4 }

def BaseBlocks34.getM0 (b : BaseBlocks34) (i j : Nat) : Int :=
  if decide (i ≤ j) then (b.m0.get i).getNat j else (b.m0.get j).getNat i

def BaseBlocks34.getQab (b : BaseBlocks34) (i j : Nat) : Int :=
  if decide (i ≤ j) then (b.qab.get i).getNat j else (b.qab.get j).getNat i

def BaseBlocks34.getG3 (b : BaseBlocks34) (a1 a2 a3 : Nat) : Int :=
  let (x, y, z) := sort3 a1 a2 a3
  let v0 := ((b.g3Tri.get y).get z).getNat x
  let v1 := if y != x then v0 + ((b.g3Tri.get x).get z).getNat y else v0
  let v2 := if z != y then v1 + ((b.g3Tri.get x).get y).getNat z else v1
  let v3 := if x == y && y != z then v2 + (b.g3Out2.get z).getNat x else v2
  let v4 := if y == z && x != y then v3 + (b.g3Out2.get x).getNat y else v3
  if x == y && y == z then v4 + b.g3Out3.getNat x else v4

def BaseBlocks34.getS4 (b : BaseBlocks34) (a1 a2 a3 a4 : Nat) : Int :=
  let (w, x, y, z) := sort4 a1 a2 a3 a4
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

/-- Fast `getS4` specialized to `a ≤ b` (`sort4ABLe`). -/
def BaseBlocks34.getS4ABLe (b : BaseBlocks34) (aIdx bIdx i j : Nat) : Int :=
  let (w, x, y, z) := sort4ABLe aIdx bIdx i j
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

def foldlOpt {α β : Type} (f : β → α → Option β) : List α → β → Option β
  | [], acc => some acc
  | a :: rest, acc =>
    match f acc a with
    | none => none
    | some acc' => foldlOpt f rest acc'

def addR8PairSign (k0Num32 : Vec16I) (i j : Nat) (sgn : Int) (st : BaseAcc) : Option BaseAcc :=
  let vi : Int := 2
  let vj : Int := 2 * sgn
  let dot := vi * k0Num32.getNat i + vj * k0Num32.getNat j
  match phaseIdx8Nat dot with
  | none => none
  | some r =>
    let v0m := w8_0m.get r
    let v1m := w8_1m.get r
    let v2m := w8_2m.get r
    let v0p := w8_0p.get r
    let v1p := w8_1p.get r
    let v2p := w8_2p.get r
    let vivj := vi * vj
    let gSh' := swar16Add (swar16Add st.gSh i (vi * v1p)) j (vj * v1p)
    let m0' := (st.m0.modify i (fun row => swar16Add (swar16Add row i (4 * v0m)) j (vivj * v0m))).modify j
      (fun row => swar16Add row j (4 * v0m))
    let qab' := (st.qab.modify i (fun row => swar16Add (swar16Add row i (4 * v2p)) j (vivj * v2p))).modify j
      (fun row => swar16Add row j (4 * v2p))
    let g3' := (st.g3Tri.modify i (fun pl =>
      (pl.modify i (fun cell => swar16Add (swar16Add cell i (8 * v1m)) j (4 * vj * v1m))).modify j
        (fun cell => swar16Add cell j (8 * v1m)))).modify j (fun pl =>
      pl.modify j (fun cell => swar16Add cell j ((8 * sgn) * v1m)))
    let s4' := (st.s4Tri.modify i (fun pl =>
      (pl.modify i (fun row =>
        (row.modify i (fun cell => swar16Add (swar16Add cell i (16 * v2m)) j (8 * vj * v2m))).modify j
          (fun cell => swar16Add cell j (16 * v2m)))).modify j (fun row =>
        row.modify j (fun cell => swar16Add cell j (8 * vj * v2m))))).modify j (fun pl =>
      pl.modify j (fun row =>
        row.modify j (fun cell => swar16Add cell j (16 * v2m))))
    some { st with m0Sh := st.m0Sh + v0p, gSh := gSh', m0 := m0', qab := qab', g3Tri := g3', s4Tri := s4' }

def buildR8PairsLoopJ (k0Num32 : Vec16I) (i : Nat) : Nat → BaseAcc → Option BaseAcc
  | 0, st => some st
  | rem + 1, st =>
    let j := 16 - (rem + 1)
    if decide (i < j) then
      match addR8PairSign k0Num32 i j 1 st with
      | none => none
      | some st1 =>
        match addR8PairSign k0Num32 i j (-1) st1 with
        | none => none
        | some st2 => buildR8PairsLoopJ k0Num32 i rem st2
    else
      buildR8PairsLoopJ k0Num32 i rem st

def buildR8PairsLoopI (k0Num32 : Vec16I) : Nat → BaseAcc → Option BaseAcc
  | 0, st => some st
  | rem + 1, st =>
    let i := 16 - (rem + 1)
    match buildR8PairsLoopJ k0Num32 i 16 st with
    | none => none
    | some st' => buildR8PairsLoopI k0Num32 rem st'

def w12d_0mP : Vec8 P2 := ⟨packW8Rev (shiftVec8 w12_0m 0), packW8Rev (shiftVec8 w12_0m 1), packW8Rev (shiftVec8 w12_0m 2), packW8Rev (shiftVec8 w12_0m 3), packW8Rev (shiftVec8 w12_0m 4), packW8Rev (shiftVec8 w12_0m 5), packW8Rev (shiftVec8 w12_0m 6), packW8Rev (shiftVec8 w12_0m 7)⟩
def w12d_1mP : Vec8 P2 := ⟨packW8Rev (shiftVec8 w12_1m 0), packW8Rev (shiftVec8 w12_1m 1), packW8Rev (shiftVec8 w12_1m 2), packW8Rev (shiftVec8 w12_1m 3), packW8Rev (shiftVec8 w12_1m 4), packW8Rev (shiftVec8 w12_1m 5), packW8Rev (shiftVec8 w12_1m 6), packW8Rev (shiftVec8 w12_1m 7)⟩
def w12d_2mP : Vec8 P2 := ⟨packW8Rev (shiftVec8 w12_2m 0), packW8Rev (shiftVec8 w12_2m 1), packW8Rev (shiftVec8 w12_2m 2), packW8Rev (shiftVec8 w12_2m 3), packW8Rev (shiftVec8 w12_2m 4), packW8Rev (shiftVec8 w12_2m 5), packW8Rev (shiftVec8 w12_2m 6), packW8Rev (shiftVec8 w12_2m 7)⟩
def w12d_1pP : Vec8 P2 := ⟨packW8Rev (shiftVec8 w12_1p 0), packW8Rev (shiftVec8 w12_1p 1), packW8Rev (shiftVec8 w12_1p 2), packW8Rev (shiftVec8 w12_1p 3), packW8Rev (shiftVec8 w12_1p 4), packW8Rev (shiftVec8 w12_1p 5), packW8Rev (shiftVec8 w12_1p 6), packW8Rev (shiftVec8 w12_1p 7)⟩
def w12d_2pP : Vec8 P2 := ⟨packW8Rev (shiftVec8 w12_2p 0), packW8Rev (shiftVec8 w12_2p 1), packW8Rev (shiftVec8 w12_2p 2), packW8Rev (shiftVec8 w12_2p 3), packW8Rev (shiftVec8 w12_2p 4), packW8Rev (shiftVec8 w12_2p 5), packW8Rev (shiftVec8 w12_2p 6), packW8Rev (shiftVec8 w12_2p 7)⟩

def addActiveDltsPN (d : P2) (scale : Nat) (wTab : Vec8 P2) :
    List (Nat × Nat) → Nat → Nat → SWAR16
  | [], p, n => (p, n)
  | (dlt, omask) :: rest, p, n =>
    let v := dotKronCancel d (wTab.get dlt)
    addActiveDltsPN d scale wTab rest (p + (scale * v.p) * omask) (n + (scale * v.n) * omask)

def addActiveDltsP2 (d : P2) (scale : Nat) (wTab : Vec8 P2)
    (dlts : List (Nat × Nat)) : SWAR16 → SWAR16
  | (p, n) => addActiveDltsPN d scale wTab dlts p n

def listToVec8Nat : List Nat → Option (Vec8 Nat)
  | [s0, s1, s2, s3, s4, s5, s6, s7] => some ⟨s0, s1, s2, s3, s4, s5, s6, s7⟩
  | _ => none

def buildSupLoopDPN (supV : Vec8 Nat)
    (h8_2m h12s_2mLo h12s_2mHi : Vec8 (Vec8 P2)) (babc : Nat) :
    Nat → Nat → Nat → Nat → SWAR16
  | 0, _, p, n => (p, n)
  | rem + 1, d, p, n =>
    let sd := supV.get d
    let s := sh56 sd
    let babcd := flipBit babc (bit8 d)
    let v8 := evalMat64R8 h8_2m babcd
    let v12 := evalMat128R12 h12s_2mLo h12s_2mHi babcd
    buildSupLoopDPN supV h8_2m h12s_2mLo h12s_2mHi babc rem (d + 1)
      (p + (v8.p + v12.p) * s) (n + (v8.n + v12.n) * s)

def buildSupLoopC (supV : Vec8 Nat)
    (h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi f12Lo f12Hi : Vec8 (Vec8 P2))
    (activeDlts : List (Nat × Nat)) (bab : Nat) :
    Nat → Nat → Nat → Nat → Vec16 SWAR16 → SWAR16 × Vec16 SWAR16
  | 0, _, gp, gn, s4Row => ((gp, gn), s4Row)
  | rem + 1, c, gp, gn, s4Row =>
    let sc := supV.get c
    let s := sh56 sc
    let babc := flipBit bab (bit8 c)
    let g8 := evalMat64R8 h8_1m babc
    let g12 := evalMat128R12 h12s_1mLo h12s_1mHi babc
    let dabc := evalMat128R12 f12Lo f12Hi babc
    let s4Row' := s4Row.modify sc fun cell =>
      let (cp1, cn1) := addActiveDltsP2 dabc 2 w12d_2mP activeDlts cell
      buildSupLoopDPN supV h8_2m h12s_2mLo h12s_2mHi babc (8 - c) c cp1 cn1
    buildSupLoopC supV h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi f12Lo f12Hi activeDlts bab
      rem (c + 1) (gp + (g8.p + g12.p) * s) (gn + (g8.n + g12.n) * s) s4Row'

def buildSupLoopB (supV : Vec8 Nat)
    (f8 f12Lo f12Hi : Vec8 (Vec8 P2)) (w12s_0mP w12s_2pP : P2)
    (h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi : Vec8 (Vec8 P2))
    (activeDlts : List (Nat × Nat)) (ba : Nat) :
    Nat → Nat → Nat → Nat → Nat → Nat → Vec16 SWAR16 → Vec16 SWAR16 → Vec16 (Vec16 SWAR16) →
    SWAR16 × SWAR16 × Vec16 SWAR16 × Vec16 SWAR16 × Vec16 (Vec16 SWAR16)
  | 0, _, m0p, m0n, qp, qn, g3Pl, s4O2Pl, s4Pl => ((m0p, m0n), (qp, qn), g3Pl, s4O2Pl, s4Pl)
  | rem + 1, b, m0p, m0n, qp, qn, g3Pl, s4O2Pl, s4Pl =>
    let sb := supV.get b
    let s := sh56 sb
    let bab := flipBit ba (bit8 b)
    let d8ab := evalMat64R8 f8 bab
    let d12ab := evalMat128R12 f12Lo f12Hi bab
    let mv8 := dotKronCancel d8ab w8_0mP
    let mv12 := dotKronCancel d12ab w12s_0mP
    let qv8 := dotKronCancel d8ab w8_2pP
    let qv12 := dotKronCancel d12ab w12s_2pP
    let (gp0, gn0) := addActiveDltsP2 d12ab 2 w12d_1mP activeDlts (g3Pl.get sb)
    let s4O2Pl' := s4O2Pl.modify sb (addActiveDltsP2 d12ab 4 w12d_2mP activeDlts)
    let (g3Cell', s4Row') :=
      buildSupLoopC supV h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi f12Lo f12Hi
        activeDlts bab (8 - b) b gp0 gn0 (s4Pl.get sb)
    let g3Pl' := g3Pl.set sb g3Cell'
    let s4Pl' := s4Pl.set sb s4Row'
    buildSupLoopB supV f8 f12Lo f12Hi w12s_0mP w12s_2pP
      h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi activeDlts ba
      rem (b + 1)
      (m0p + (mv8.p + mv12.p) * s) (m0n + (mv8.n + mv12.n) * s)
      (qp + (qv8.p + qv12.p) * s) (qn + (qv8.n + qv12.n) * s)
      g3Pl' s4O2Pl' s4Pl'

def addOutersPairM0Qab (sa : Nat) (da : P2) :
    List (Nat × Nat) → Vec16 SWAR16 → Vec16 SWAR16 → Vec16 SWAR16 × Vec16 SWAR16
  | [], m0, qab => (m0, qab)
  | (pOut, dlt) :: rest, m0, qab =>
    let (lo, hi) := sort2 sa pOut
    let v0 := dotKronCancel da (w12d_0mP.get dlt)
    let v2 := dotKronCancel da (w12d_2pP.get dlt)
    addOutersPairM0Qab sa da rest
      (m0.modify lo (fun row => swar16AddMaskP2 row (sh56 hi) 2 v0))
      (qab.modify lo (fun row => swar16AddMaskP2 row (sh56 hi) 2 v2))

def buildSupLoopA (supV : Vec8 Nat)
    (f8 f12Lo f12Hi : Vec8 (Vec8 P2)) (w12s_1pP w12s_0mP w12s_2pP : P2)
    (h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi : Vec8 (Vec8 P2))
    (activeDlts : List (Nat × Nat)) (outerDlts : List (Nat × Nat)) :
    Nat → Nat → BaseAcc → BaseAcc
  | 0, _, st => st
  | rem + 1, a, st =>
    let sa := supV.get a
    let ba := bit8 a
    let d8a := evalMat64R8 f8 ba
    let d12a := evalMat128R12 f12Lo f12Hi ba
    let gSh' := swar16AddP2 st.gSh sa (addP2 (dotKronCancel d8a w8_1pP) (dotKronCancel d12a w12s_1pP))
    let g3O2' := st.g3Out2.modify sa (addActiveDltsP2 d12a 4 w12d_1mP activeDlts)
    let s4O3' := st.s4Out3.modify sa (addActiveDltsP2 d12a 8 w12d_2mP activeDlts)
    let (m0_1, qab_1) := addOutersPairM0Qab sa d12a outerDlts st.m0 st.qab
    let (m0p0, m0n0) := m0_1.get sa
    let (qp0, qn0) := qab_1.get sa
    let (m0Row', qabRow', g3Pl', s4O2Pl', s4Pl') :=
      buildSupLoopB supV f8 f12Lo f12Hi w12s_0mP w12s_2pP
        h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi activeDlts ba
        (8 - a) a m0p0 m0n0 qp0 qn0 (st.g3Tri.get sa) (st.s4Out2.get sa) (st.s4Tri.get sa)
    let st' : BaseAcc := { st with
      gSh := gSh',
      m0 := m0_1.set sa m0Row',
      qab := qab_1.set sa qabRow',
      g3Tri := st.g3Tri.set sa g3Pl',
      g3Out2 := g3O2',
      s4Tri := st.s4Tri.set sa s4Pl',
      s4Out2 := st.s4Out2.set sa s4O2Pl',
      s4Out3 := s4O3' }
    buildSupLoopA supV f8 f12Lo f12Hi w12s_1pP w12s_0mP w12s_2pP
      h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi
      activeDlts outerDlts rem (a + 1) st'

def collectOuters (k0Num32 : Vec16I) (sup : List Nat) :
    Nat → Vec8 Nat → Vec8 Nat → List (Nat × Nat) → Option (Vec8 Nat × Vec8 Nat × List (Nat × Nat))
  | 0, cnt, msk, ods => some (cnt, msk, ods)
  | rem + 1, cnt, msk, ods =>
    let pOut := 16 - (rem + 1)
    if sup.contains pOut then
      collectOuters k0Num32 sup rem cnt msk ods
    else
      match phaseIdx8Nat (2 * k0Num32.getNat pOut) with
      | none => none
      | some dlt =>
        collectOuters k0Num32 sup rem
          (cnt.modify dlt (· + 1))
          (msk.modify dlt (· + sh56 pOut))
          ((pOut, dlt) :: ods)

def collectActiveDlts (msk : Vec8 Nat) : Nat → List (Nat × Nat) → List (Nat × Nat)
  | 0, acc => acc
  | d + 1, acc =>
    let m := msk.get d
    if m == 0 then collectActiveDlts msk d acc else collectActiveDlts msk d ((d, m) :: acc)

def addOutersDiagM0Qab (d0 : P2) :
    List (Nat × Nat) → Vec16 SWAR16 → Vec16 SWAR16 → Vec16 SWAR16 × Vec16 SWAR16
  | [], m0, qab => (m0, qab)
  | (pOut, dlt) :: rest, m0, qab =>
    let v0 := dotKronCancel d0 (w12d_0mP.get dlt)
    let v2 := dotKronCancel d0 (w12d_2pP.get dlt)
    addOutersDiagM0Qab d0 rest
      (m0.modify pOut (fun row => swar16AddMaskP2 row (sh56 pOut) 4 v0))
      (qab.modify pOut (fun row => swar16AddMaskP2 row (sh56 pOut) 4 v2))

def buildSupportCombined (k0Num32 : Vec16I) (st : BaseAcc) (sup : List Nat) : Option BaseAcc :=
  match listToVec8Nat sup with
  | none => none
  | some supV =>
    let k0 := k0Num32.getNat supV.e0; let k1 := k0Num32.getNat supV.e1
    let k2 := k0Num32.getNat supV.e2; let k3 := k0Num32.getNat supV.e3
    let k4 := k0Num32.getNat supV.e4; let k5 := k0Num32.getNat supV.e5
    let k6 := k0Num32.getNat supV.e6; let k7 := k0Num32.getNat supV.e7
    match buildMat64Phase k0 k1 k2 k3 k4 k5 k6 k7,
          buildMat64Phase k6 k0 k1 k2 k3 k4 k5 (-k7),
          buildMat64Phase (-k6) k0 k1 k2 k3 k4 k5 k7,
          collectOuters k0Num32 sup 16 (Vec8.replicate 0) (Vec8.replicate 0) [] with
    | some m8, some m12Lo, some m12Hi, some (outerCnt, outerMask, outerDlts) =>
      let f8 := fwht64 m8
      let t12Lo := fwht64 m12Lo
      let t12Hi := fwht64 m12Hi
      let f12Lo := add64 t12Lo t12Hi
      let f12Hi := sub64 t12Lo t12Hi
      let activeDlts := collectActiveDlts outerMask 8 []
      let w12s_0mP := sumShiftedVec8P2 w12_0m outerCnt
      let w12s_1mP := sumShiftedVec8P2 w12_1m outerCnt
      let w12s_2mP := sumShiftedVec8P2 w12_2m outerCnt
      let w12s_0pP := sumShiftedVec8P2 w12_0p outerCnt
      let w12s_1pP := sumShiftedVec8P2 w12_1p outerCnt
      let w12s_2pP := sumShiftedVec8P2 w12_2p outerCnt
      let h8_1m := map64Dot w8_1mP f8
      let h8_2m := map64Dot w8_2mP f8
      let h12s_1mLo := map64Dot w12s_1mP f12Lo
      let h12s_1mHi := map64Dot w12s_1mP f12Hi
      let h12s_2mLo := map64Dot w12s_2mP f12Lo
      let h12s_2mHi := map64Dot w12s_2mP f12Hi
      let d0_8 := f8.e0.e0
      let d0_12 := f12Lo.e0.e0
      let m0p := addP2 (dotKronCancel d0_8 w8_0pP) (dotKronCancel d0_12 w12s_0pP)
      let m0Sh' := st.m0Sh + Int.ofNat m0p.p - Int.ofNat m0p.n
      let gSh' := addActiveDltsP2 d0_12 2 w12d_1pP activeDlts st.gSh
      let g3O3' := addActiveDltsP2 d0_12 8 w12d_1mP activeDlts st.g3Out3
      let s4O4' := addActiveDltsP2 d0_12 16 w12d_2mP activeDlts st.s4Out4
      let (m0', qab') := addOutersDiagM0Qab d0_12 outerDlts st.m0 st.qab
      let st0 : BaseAcc := { st with m0Sh := m0Sh', gSh := gSh', m0 := m0', qab := qab', g3Out3 := g3O3', s4Out4 := s4O4' }
      some (buildSupLoopA supV f8 f12Lo f12Hi w12s_1pP w12s_0mP w12s_2pP
        h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi
        activeDlts outerDlts 8 0 st0)
    | _, _, _, _ => none

/-- First quarter of 30-support SWAR FWHT base assembly: `R₈⁺` weight-2 pairs + supports `0..5`. -/
def assembleBasePart0 (k0Num32 : Vec16I) : Option BaseBlocks34 :=
  match buildR8PairsLoopI k0Num32 16 BaseAcc.empty with
  | none => none
  | some st1 =>
    match foldlOpt (buildSupportCombined k0Num32) (rm14Weight8Supports.take 6) st1 with
    | none => none
    | some st0 => some st0.unpack

/-- Second quarter of 30-support SWAR FWHT base assembly: supports `6..13`. -/
def assembleBasePart1 (k0Num32 : Vec16I) : Option BaseBlocks34 :=
  match foldlOpt (buildSupportCombined k0Num32) ((rm14Weight8Supports.drop 6).take 8) BaseAcc.empty with
  | none => none
  | some st1 => some st1.unpack

/-- Third quarter of 30-support SWAR FWHT base assembly: supports `14..21`. -/
def assembleBasePart2 (k0Num32 : Vec16I) : Option BaseBlocks34 :=
  match foldlOpt (buildSupportCombined k0Num32) ((rm14Weight8Supports.drop 14).take 8) BaseAcc.empty with
  | none => none
  | some st2 => some st2.unpack

/-- Fourth quarter of 30-support SWAR FWHT base assembly: supports `22..29`. -/
def assembleBasePart3 (k0Num32 : Vec16I) : Option BaseBlocks34 :=
  match foldlOpt (buildSupportCombined k0Num32) (rm14Weight8Supports.drop 22) BaseAcc.empty with
  | none => none
  | some st3 => some st3.unpack

/-- Exact pure-kernel 30-support SWAR FWHT assembly of `BaseBlocks34` for `k0Num32 ∈ L₅`
    (sum of all 4 disjoint support slices `0..5, 6..13, 14..21, 22..29` + `R₈⁺` pairs,
     bit-identical to single-pass 30-support sum). -/
def assembleBaseBlocks34FWHT (k0Num32 : Vec16I) : Option BaseBlocks34 :=
  match assembleBasePart0 k0Num32, assembleBasePart1 k0Num32,
        assembleBasePart2 k0Num32, assembleBasePart3 k0Num32 with
  | some b0, some b1, some b2, some b3 =>
    some (addBaseBlocks34 (addBaseBlocks34 b0 b1) (addBaseBlocks34 b2 b3))
  | _, _, _, _ => none

/-! ### 5. Canonical Packed-`Nat` Certificate Structure (`OrbitCert`) -/

/-- Compact canonical packed-`Nat` exact-integer certificate for an exterior `L₅` Voronoi orbit
    `k₀ = k0Num32 / 32`. Every witness entry is uniquely determined by its base-`2^B` digit
    expansion inside `Nat`, with strict bit-width upper bounds verified by `checkOrbitCertFWHT`:
    - `aSigPacked`, `aGamPacked`, facet `aLamPacked`: `16` column `Nat`s, each `< 2^(19*16)`,
      encoding `A[k, j] + 2^18 ∈ [0, 2^19)` at bit offset `19 * k` (`k = 0..15`).
    - `nBlocksPacked`: `Vec17 (List (Nat × Nat))` where row `a` (`0 ≤ a < 17`) holds strictly
      `b`-sorted nonzero skew-PT blocks `(b, packed)` (`a < b < 17`, `≤ 16` entries/row), with
      `packed < 2^(25*120)` encoding the 120 upper entries `u[i, j] + 2^24 ∈ [0, 2^25)`.
    - `rColsChunks`: `17 × 16` (`Vec17 (Vec16 (List Nat))`) columns (`j = 16*b + q`), where column
      `(b, q)` is a list of exact length `b + 1` of 288-bit `Nat` chunks `[w_0, ..., w_b]` with
      `w_c < 2^288` (`c < b`) and `w_b < 2^(18*(q+1))`, encoding `R[16*c + t, j] + 2^17 ∈ [0, 2^18)`
      at bit offset `18 * t` (`R[k, j] = 0` for `k > j` enforced automatically!). -/
structure OrbitCert where
  oid           : Nat
  k0Num32       : Vec16I
  useClip       : Bool
  aSigPacked    : List Nat
  aGamPacked    : List Nat
  nBlocksPacked : Vec17 (List (Nat × Nat))
  facets        : List (Vec16I × List Nat)
  bRBits        : Nat
  rColsChunks   : Vec17 (Vec16 (List Nat))

/-- Exact bit-exact check that `k0Num32 = 32 * k₀` represents `k₀ ∈ (1/16) BW₁₆`. -/
def checkK0InL5 (k0Num32 : Vec16I) : Bool :=
  let allEven :=
    (k0Num32.c0 % 2 == 0) && (k0Num32.c1 % 2 == 0) && (k0Num32.c2 % 2 == 0) && (k0Num32.c3 % 2 == 0) &&
    (k0Num32.c4 % 2 == 0) && (k0Num32.c5 % 2 == 0) && (k0Num32.c6 % 2 == 0) && (k0Num32.c7 % 2 == 0) &&
    (k0Num32.c8 % 2 == 0) && (k0Num32.c9 % 2 == 0) && (k0Num32.c10 % 2 == 0) && (k0Num32.c11 % 2 == 0) &&
    (k0Num32.c12 % 2 == 0) && (k0Num32.c13 % 2 == 0) && (k0Num32.c14 % 2 == 0) && (k0Num32.c15 % 2 == 0)
  allEven && isInBW16 (k0Num32.divInt 2)

/-- Exact integer check for the 9 inner-ball `L₅` orbits: `‖k₀‖² ≤ 3/32 ⇔ ‖32 k₀‖² ≤ 96`. -/
def checkInnerBallOrbit (k0Num32 : Vec16I) : Bool :=
  checkK0InL5 k0Num32 && decide (dot16 k0Num32 k0Num32 ≤ 96)

/-! ### 6. Packed-`Nat` Unpack & `2 × 2` Kronecker GMP `Aᵀ A` (`16 × 16`, `|A| < 2¹⁸`, Base `2⁴⁴`) -/

def SA_INT   : Int := 262144
def P19_1    : Nat := Nat.pow 2 19
def P19_2    : Nat := Nat.pow 2 38
def P19_4    : Nat := Nat.pow 2 76
def P19_8    : Nat := Nat.pow 2 152
def P19_16   : Nat := Nat.pow 2 304

def BA_MASK  : Nat := Nat.pow 2 44
def BA_POW15 : Nat := Nat.pow 2 (44 * 15)
def BA_POW16 : Nat := Nat.pow 2 (44 * 16)
def BA_POW48 : Nat := Nat.pow 2 (44 * 48)
def BA_BIAS16 : Int := 16 * SA_INT * SA_INT

def ba_1  : Nat := Nat.pow 2 44
def ba_2  : Nat := Nat.pow 2 88
def ba_3  : Nat := Nat.pow 2 132
def ba_4  : Nat := Nat.pow 2 176
def ba_5  : Nat := Nat.pow 2 220
def ba_6  : Nat := Nat.pow 2 264
def ba_7  : Nat := Nat.pow 2 308
def ba_8  : Nat := Nat.pow 2 352
def ba_9  : Nat := Nat.pow 2 396
def ba_10 : Nat := Nat.pow 2 440
def ba_11 : Nat := Nat.pow 2 484
def ba_12 : Nat := Nat.pow 2 528
def ba_13 : Nat := Nat.pow 2 572
def ba_14 : Nat := Nat.pow 2 616
def ba_15 : Nat := Nat.pow 2 660

/-- Unpack 16 19-bit digits of a column `w < 2^(19*16)` into `(fwd44, rev44, sumInt)` in 15 tiny ops! -/
def unpackACol19To44 (w : Nat) : Nat × Nat × Int :=
  let wLo8 := w % P19_8;   let wHi8 := w / P19_8
  let w04 := wLo8 % P19_4; let w48 := wLo8 / P19_4
  let w8c := wHi8 % P19_4; let wcf := wHi8 / P19_4
  let w02 := w04 % P19_2;  let w24 := w04 / P19_2
  let w46 := w48 % P19_2;  let w68 := w48 / P19_2
  let w8a := w8c % P19_2;  let wac := w8c / P19_2
  let wce := wcf % P19_2;  let wef := wcf / P19_2
  let d0  := w02 % P19_1;  let d1  := w02 / P19_1
  let d2  := w24 % P19_1;  let d3  := w24 / P19_1
  let d4  := w46 % P19_1;  let d5  := w46 / P19_1
  let d6  := w68 % P19_1;  let d7  := w68 / P19_1
  let d8  := w8a % P19_1;  let d9  := w8a / P19_1
  let d10 := wac % P19_1;  let d11 := wac / P19_1
  let d12 := wce % P19_1;  let d13 := wce / P19_1
  let d14 := wef % P19_1;  let d15 := wef / P19_1
  let fwd :=
    d0 + d1 * ba_1 + d2 * ba_2 + d3 * ba_3 +
    d4 * ba_4 + d5 * ba_5 + d6 * ba_6 + d7 * ba_7 +
    d8 * ba_8 + d9 * ba_9 + d10 * ba_10 + d11 * ba_11 +
    d12 * ba_12 + d13 * ba_13 + d14 * ba_14 + d15 * ba_15
  let rev :=
    d15 + d14 * ba_1 + d13 * ba_2 + d12 * ba_3 +
    d11 * ba_4 + d10 * ba_5 + d9 * ba_6 + d8 * ba_7 +
    d7 * ba_8 + d6 * ba_9 + d5 * ba_10 + d4 * ba_11 +
    d3 * ba_12 + d2 * ba_13 + d1 * ba_14 + d0 * ba_15
  let sNat := d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7 + d8 + d9 + d10 + d11 + d12 + d13 + d14 + d15
  (fwd, rev, Int.ofNat sNat - 16 * SA_INT)

def unpackAColsLoop :
    Nat → Nat → List Nat → Vec16 Nat → Vec16 Nat → Vec16 Int →
    Option (Vec16 Nat × Vec16 Nat × Vec16 Int)
  | 0, _, [], fwd, rev, csum => some (fwd, rev, csum)
  | 0, _, _ :: _, _, _, _ => none
  | rem + 1, j, w :: rest, fwd, rev, csum =>
    if decide (w < P19_16) then
      let (f, r, s) := unpackACol19To44 w
      unpackAColsLoop rem (j + 1) rest (fwd.set j f) (rev.set j r) (csum.set j s)
    else none
  | _ + 1, _, [], _, _, _ => none

def ata16SetSym (m : Vec16 (Vec16 Int)) (i j : Nat) (v : Int) : Vec16 (Vec16 Int) :=
  let m1 := m.modify i (fun row => row.set j v)
  if i == j then m1 else m1.modify j (fun row => row.set i v)

def ata16LoopQ (fwd : Vec16 Nat) (csum : Vec16 Int) (p : Nat) (a2 : Nat) :
    Nat → Nat → Vec16 (Vec16 Int) → Vec16 (Vec16 Int)
  | 0, _, acc => acc
  | rem + 1, q, acc =>
    let j0 := 2 * q; let j1 := j0 + 1
    let i0 := 2 * p; let i1 := i0 + 1
    let b2 := fwd.get j0 + fwd.get j1 * BA_POW48
    let prod := a2 * b2
    let q0 := (prod % BA_POW48) / BA_POW15
    let q1 := (prod / BA_POW48) / BA_POW15
    let d00 : Int := Int.ofNat (q0 % BA_MASK) - SA_INT * (csum.get i0 + csum.get j0) - BA_BIAS16
    let d10 : Int := Int.ofNat ((q0 / BA_POW16) % BA_MASK) - SA_INT * (csum.get i1 + csum.get j0) - BA_BIAS16
    let d01 : Int := Int.ofNat (q1 % BA_MASK) - SA_INT * (csum.get i0 + csum.get j1) - BA_BIAS16
    let d11 : Int := Int.ofNat ((q1 / BA_POW16) % BA_MASK) - SA_INT * (csum.get i1 + csum.get j1) - BA_BIAS16
    let acc1 := ata16SetSym acc i0 j0 d00
    let acc2 := ata16SetSym acc1 i0 j1 d01
    let acc3 := ata16SetSym acc2 i1 j1 d11
    let acc4 := if p == q then acc3 else ata16SetSym acc3 i1 j0 d10
    ata16LoopQ fwd csum p a2 rem (q + 1) acc4

def ata16LoopP (fwd rev : Vec16 Nat) (csum : Vec16 Int) :
    Nat → Nat → Vec16 (Vec16 Int) → Vec16 (Vec16 Int)
  | 0, _, acc => acc
  | rem + 1, p, acc =>
    let a2 := rev.get (2 * p) + rev.get (2 * p + 1) * BA_POW16
    let acc' := ata16LoopQ fwd csum p a2 (8 - p) p acc
    ata16LoopP fwd rev csum rem (p + 1) acc'

/-- Exact `16 × 16` `Aᵀ A` from 16 packed column `Nat`s (each verified `< 2^(19*16)`). -/
def matMulATA16Opt (aColsPacked : List Nat) : Option (Vec16 Vec16I) :=
  match unpackAColsLoop 16 0 aColsPacked (Vec16.replicate 0) (Vec16.replicate 0) (Vec16.replicate (0 : Int)) with
  | none => none
  | some (fwd, rev, csum) =>
    let m := ata16LoopP fwd rev csum 8 0 (Vec16.replicate (Vec16.replicate (0 : Int)))
    some (m.map vec16IntToVec16I)

def zeroMat16I : Vec16 Vec16I := Vec16.replicate zeroVec16I

def buildFacetPairs : List (Vec16I × List Nat) → Option (List (Vec16I × Vec16 Vec16I))
  | [] => some []
  | (w, aLamPacked) :: rest =>
    if isInBW16 w && (dot16 w w == 8) then
      match matMulATA16Opt aLamPacked, buildFacetPairs rest with
      | some lam20, some rest' => some ((w, lam20) :: rest')
      | _, _ => none
    else none

/-! ### 7. Chunked Packed-`Nat` Upper-Triangular `R` Unpacking (`|R| < 2¹⁷`, Base `2⁴⁶`, Flat 1-Step!) -/

def SR_NAT  : Nat := 131072
def WR_BITS : Nat := 46
def BR_MASK : Nat := Nat.pow 2 46

def P18_1  : Nat := Nat.pow 2 18
def P18_16 : Nat := Nat.pow 2 288

def p18_1  : Nat := Nat.pow 2 18
def p18_2  : Nat := Nat.pow 2 36
def p18_3  : Nat := Nat.pow 2 54
def p18_4  : Nat := Nat.pow 2 72
def p18_5  : Nat := Nat.pow 2 90
def p18_6  : Nat := Nat.pow 2 108
def p18_7  : Nat := Nat.pow 2 126
def p18_8  : Nat := Nat.pow 2 144
def p18_9  : Nat := Nat.pow 2 162
def p18_10 : Nat := Nat.pow 2 180
def p18_11 : Nat := Nat.pow 2 198
def p18_12 : Nat := Nat.pow 2 216
def p18_13 : Nat := Nat.pow 2 234
def p18_14 : Nat := Nat.pow 2 252
def p18_15 : Nat := Nat.pow 2 270

def br16_1  : Nat := Nat.pow 2 46
def br16_2  : Nat := Nat.pow 2 92
def br16_3  : Nat := Nat.pow 2 138
def br16_4  : Nat := Nat.pow 2 184
def br16_5  : Nat := Nat.pow 2 230
def br16_6  : Nat := Nat.pow 2 276
def br16_7  : Nat := Nat.pow 2 322
def br16_8  : Nat := Nat.pow 2 368
def br16_9  : Nat := Nat.pow 2 414
def br16_10 : Nat := Nat.pow 2 460
def br16_11 : Nat := Nat.pow 2 506
def br16_12 : Nat := Nat.pow 2 552
def br16_13 : Nat := Nat.pow 2 598
def br16_14 : Nat := Nat.pow 2 644
def br16_15 : Nat := Nat.pow 2 690
def BR_POW16 : Nat := Nat.pow 2 (46 * 16)

def brBlk_1  : Nat := Nat.pow 2 (46 * 16)
def brBlk_2  : Nat := Nat.pow 2 (46 * 32)
def brBlk_3  : Nat := Nat.pow 2 (46 * 48)
def brBlk_4  : Nat := Nat.pow 2 (46 * 64)
def brBlk_5  : Nat := Nat.pow 2 (46 * 80)
def brBlk_6  : Nat := Nat.pow 2 (46 * 96)
def brBlk_7  : Nat := Nat.pow 2 (46 * 112)
def brBlk_8  : Nat := Nat.pow 2 (46 * 128)
def brBlk_9  : Nat := Nat.pow 2 (46 * 144)
def brBlk_10 : Nat := Nat.pow 2 (46 * 160)
def brBlk_11 : Nat := Nat.pow 2 (46 * 176)
def brBlk_12 : Nat := Nat.pow 2 (46 * 192)
def brBlk_13 : Nat := Nat.pow 2 (46 * 208)
def brBlk_14 : Nat := Nat.pow 2 (46 * 224)
def brBlk_15 : Nat := Nat.pow 2 (46 * 240)
def brBlk_16 : Nat := Nat.pow 2 (46 * 256)

def powBRBlock (c : Nat) : Nat :=
  match c with
  | 0 => 1        | 1 => brBlk_1  | 2 => brBlk_2  | 3 => brBlk_3
  | 4 => brBlk_4  | 5 => brBlk_5  | 6 => brBlk_6  | 7 => brBlk_7
  | 8 => brBlk_8  | 9 => brBlk_9  | 10 => brBlk_10 | 11 => brBlk_11
  | 12 => brBlk_12 | 13 => brBlk_13 | 14 => brBlk_14 | 15 => brBlk_15
  | _ => brBlk_16

/-- Precomputed `2^(18*(q+1))` upper bounds for the last chunk `c = b` of column `j = 16*b + q`. -/
def p18Bound (q : Nat) : Nat :=
  match q with
  | 0 => p18_1   | 1 => p18_2   | 2 => p18_3   | 3 => p18_4
  | 4 => p18_5   | 5 => p18_6   | 6 => p18_7   | 7 => p18_8
  | 8 => p18_9   | 9 => p18_10  | 10 => p18_11 | 11 => p18_12
  | 12 => p18_13 | 13 => p18_14 | 14 => p18_15 | _ => P18_16

/-- Chained zero-padding constants `SR_NAT * ∑_{t=q+1}^{15} B_R^t` (forward) and
    `SR_NAT * ∑_{u=0}^{14-q} B_R^u` (reversed) — O(1) constant table, ZERO loop! -/
def pfS14 : Nat := br16_15
def pfS13 : Nat := pfS14 + br16_14
def pfS12 : Nat := pfS13 + br16_13
def pfS11 : Nat := pfS12 + br16_12
def pfS10 : Nat := pfS11 + br16_11
def pfS9  : Nat := pfS10 + br16_10
def pfS8  : Nat := pfS9  + br16_9
def pfS7  : Nat := pfS8  + br16_8
def pfS6  : Nat := pfS7  + br16_7
def pfS5  : Nat := pfS6  + br16_6
def pfS4  : Nat := pfS5  + br16_5
def pfS3  : Nat := pfS4  + br16_4
def pfS2  : Nat := pfS3  + br16_3
def pfS1  : Nat := pfS2  + br16_2
def pfS0  : Nat := pfS1  + br16_1

def padFwdVec : Vec16 Nat :=
  ⟨SR_NAT * pfS0, SR_NAT * pfS1, SR_NAT * pfS2, SR_NAT * pfS3,
   SR_NAT * pfS4, SR_NAT * pfS5, SR_NAT * pfS6, SR_NAT * pfS7,
   SR_NAT * pfS8, SR_NAT * pfS9, SR_NAT * pfS10, SR_NAT * pfS11,
   SR_NAT * pfS12, SR_NAT * pfS13, SR_NAT * pfS14, 0⟩

def prS14 : Nat := 1
def prS13 : Nat := prS14 + br16_1
def prS12 : Nat := prS13 + br16_2
def prS11 : Nat := prS12 + br16_3
def prS10 : Nat := prS11 + br16_4
def prS9  : Nat := prS10 + br16_5
def prS8  : Nat := prS9  + br16_6
def prS7  : Nat := prS8  + br16_7
def prS6  : Nat := prS7  + br16_8
def prS5  : Nat := prS6  + br16_9
def prS4  : Nat := prS5  + br16_10
def prS3  : Nat := prS4  + br16_11
def prS2  : Nat := prS3  + br16_12
def prS1  : Nat := prS2  + br16_13
def prS0  : Nat := prS1  + br16_14

def padRevVec : Vec16 Nat :=
  ⟨SR_NAT * prS0, SR_NAT * prS1, SR_NAT * prS2, SR_NAT * prS3,
   SR_NAT * prS4, SR_NAT * prS5, SR_NAT * prS6, SR_NAT * prS7,
   SR_NAT * prS8, SR_NAT * prS9, SR_NAT * prS10, SR_NAT * prS11,
   SR_NAT * prS12, SR_NAT * prS13, SR_NAT * prS14, 0⟩

/-- Exact all-zero 16-entry chunk constant (`R[16*c + t, j] = 0 ⇒ d_t = SR_NAT`). -/
def ZERO_CHUNK18 : Nat :=
  SR_NAT * (1 + p18_1 + p18_2 + p18_3 + p18_4 + p18_5 + p18_6 + p18_7 +
            p18_8 + p18_9 + p18_10 + p18_11 + p18_12 + p18_13 + p18_14 + p18_15)

def ZERO_FWD46 : Nat := SR_NAT * (1 + pfS0)
def ZERO_SUM16 : Nat := 16 * SR_NAT

/-- Flat 1-step unpack of a direct 288-bit `Nat` literal chunk into `(fwd46, rev46, sumRaw)`.
    Zero nested binary-split `let`-duplication + O(1) fast path for all-zero chunks! -/
def unpackRChunk18To46 (w : Nat) : Nat × Nat × Nat :=
  if w == ZERO_CHUNK18 then (ZERO_FWD46, ZERO_FWD46, ZERO_SUM16)
  else
    let d0  := w % P18_1
    let d1  := (w / p18_1) % P18_1
    let d2  := (w / p18_2) % P18_1
    let d3  := (w / p18_3) % P18_1
    let d4  := (w / p18_4) % P18_1
    let d5  := (w / p18_5) % P18_1
    let d6  := (w / p18_6) % P18_1
    let d7  := (w / p18_7) % P18_1
    let d8  := (w / p18_8) % P18_1
    let d9  := (w / p18_9) % P18_1
    let d10 := (w / p18_10) % P18_1
    let d11 := (w / p18_11) % P18_1
    let d12 := (w / p18_12) % P18_1
    let d13 := (w / p18_13) % P18_1
    let d14 := (w / p18_14) % P18_1
    let d15 := w / p18_15
    let fwd :=
      d0 + d1 * br16_1 + d2 * br16_2 + d3 * br16_3 +
      d4 * br16_4 + d5 * br16_5 + d6 * br16_6 + d7 * br16_7 +
      d8 * br16_8 + d9 * br16_9 + d10 * br16_10 + d11 * br16_11 +
      d12 * br16_12 + d13 * br16_13 + d14 * br16_14 + d15 * br16_15
    let rev :=
      d15 + d14 * br16_1 + d13 * br16_2 + d12 * br16_3 +
      d11 * br16_4 + d10 * br16_5 + d9 * br16_6 + d8 * br16_7 +
      d7 * br16_8 + d6 * br16_9 + d5 * br16_10 + d4 * br16_11 +
      d3 * br16_12 + d2 * br16_13 + d1 * br16_14 + d0 * br16_15
    let sRaw := d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7 + d8 + d9 + d10 + d11 + d12 + d13 + d14 + d15
    (fwd, rev, sRaw)

def revList {α : Type} : List α → List α → List α
  | [], acc => acc
  | x :: xs, acc => revList xs (x :: acc)

/-- Packed single column `j = 16*b + q` with pure-`Nat` streaming prefix list
    `prefs = [(fp_0, sRaw_0), ..., (fp_b, sRaw_b)]` and reversed full base-`2^46` word `revFull`. -/
structure PackedRCol where
  prefs   : List (Nat × Nat)
  revFull : Nat

/-- Tail-recursive unpack of `b + 1` literal 288-bit chunks for column `j = 16*b + q`.
    Checks exact chunk count `b + 1`, `w_c < 2^288` for `c < b`, and `w_b < 2^(18*(q+1))`! -/
def unpackRColChunks (q : Nat) :
    Nat → Nat → List Nat → Nat → Nat → Nat → List (Nat × Nat) → Option PackedRCol
  | 0, _, [], _, rp, _, accRev => some { prefs := revList accRev [], revFull := rp }
  | 0, _, _ :: _, _, _, _, _ => none
  | _ + 1, _, [], _, _, _, _ => none
  | rem + 1, c, w :: rest, fp, rp, sp, accRev =>
    if rem == 0 then
      match rest with
      | [] =>
        if decide (w < p18Bound q) then
          let (fc0, rc0, sRaw0) := unpackRChunk18To46 w
          let fc := fc0 + padFwdVec.get q
          let rc := rc0 + padRevVec.get q
          let sRaw := sRaw0 + (15 - q) * SR_NAT
          let fp' := fp + fc * powBRBlock c
          let rp' := rp * BR_POW16 + rc
          let sp' := sp + sRaw
          some { prefs := revList ((fp', sp') :: accRev) [], revFull := rp' }
        else none
      | _ :: _ => none
    else
      if decide (w < P18_16) then
        let (fc, rc, sRaw) := unpackRChunk18To46 w
        let fp' := fp + fc * powBRBlock c
        let rp' := rp * BR_POW16 + rc
        let sp' := sp + sRaw
        unpackRColChunks q rem (c + 1) rest fp' rp' sp' ((fp', sp') :: accRev)
      else none

def packRGroupVec (b : Nat) (g : Vec16 (List Nat)) : Option (Vec16 PackedRCol) :=
  match unpackRColChunks 0  (b + 1) 0 g.e0  0 0 0 [], unpackRColChunks 1  (b + 1) 0 g.e1  0 0 0 [],
        unpackRColChunks 2  (b + 1) 0 g.e2  0 0 0 [], unpackRColChunks 3  (b + 1) 0 g.e3  0 0 0 [],
        unpackRColChunks 4  (b + 1) 0 g.e4  0 0 0 [], unpackRColChunks 5  (b + 1) 0 g.e5  0 0 0 [],
        unpackRColChunks 6  (b + 1) 0 g.e6  0 0 0 [], unpackRColChunks 7  (b + 1) 0 g.e7  0 0 0 [],
        unpackRColChunks 8  (b + 1) 0 g.e8  0 0 0 [], unpackRColChunks 9  (b + 1) 0 g.e9  0 0 0 [],
        unpackRColChunks 10 (b + 1) 0 g.e10 0 0 0 [], unpackRColChunks 11 (b + 1) 0 g.e11 0 0 0 [],
        unpackRColChunks 12 (b + 1) 0 g.e12 0 0 0 [], unpackRColChunks 13 (b + 1) 0 g.e13 0 0 0 [],
        unpackRColChunks 14 (b + 1) 0 g.e14 0 0 0 [], unpackRColChunks 15 (b + 1) 0 g.e15 0 0 0 [] with
  | some c0, some c1, some c2, some c3, some c4, some c5, some c6, some c7,
    some c8, some c9, some c10, some c11, some c12, some c13, some c14, some c15 =>
    some ⟨c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15⟩
  | _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => none

def packAllRCols (rColsChunks : Vec17 (Vec16 (List Nat))) : Option (List (Vec16 PackedRCol)) :=
  match packRGroupVec 0  rColsChunks.e0,  packRGroupVec 1  rColsChunks.e1,
        packRGroupVec 2  rColsChunks.e2,  packRGroupVec 3  rColsChunks.e3,
        packRGroupVec 4  rColsChunks.e4,  packRGroupVec 5  rColsChunks.e5,
        packRGroupVec 6  rColsChunks.e6,  packRGroupVec 7  rColsChunks.e7,
        packRGroupVec 8  rColsChunks.e8,  packRGroupVec 9  rColsChunks.e9,
        packRGroupVec 10 rColsChunks.e10, packRGroupVec 11 rColsChunks.e11,
        packRGroupVec 12 rColsChunks.e12, packRGroupVec 13 rColsChunks.e13,
        packRGroupVec 14 rColsChunks.e14, packRGroupVec 15 rColsChunks.e15,
        packRGroupVec 16 rColsChunks.e16 with
  | some g0, some g1, some g2, some g3, some g4, some g5, some g6, some g7,
    some g8, some g9, some g10, some g11, some g12, some g13, some g14, some g15, some g16 =>
    some [g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16]
  | _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => none

/-- Independent head/tail slice selectors (ZERO coupled `(head, tail)` tuple across `procOuterLoopB`!). -/
def headCol (pc : PackedRCol) : Nat × Nat :=
  match pc.prefs with
  | h :: _ => h
  | [] => (0, 0)

def tailCol (pc : PackedRCol) : PackedRCol :=
  match pc.prefs with
  | _ :: t => { pc with prefs := t }
  | [] => pc

def headGroup (grp : Vec16 PackedRCol) : Vec16 (Nat × Nat) :=
  ⟨headCol grp.e0, headCol grp.e1, headCol grp.e2, headCol grp.e3,
   headCol grp.e4, headCol grp.e5, headCol grp.e6, headCol grp.e7,
   headCol grp.e8, headCol grp.e9, headCol grp.e10, headCol grp.e11,
   headCol grp.e12, headCol grp.e13, headCol grp.e14, headCol grp.e15⟩

def tailGroup (grp : Vec16 PackedRCol) : Vec16 PackedRCol :=
  ⟨tailCol grp.e0, tailCol grp.e1, tailCol grp.e2, tailCol grp.e3,
   tailCol grp.e4, tailCol grp.e5, tailCol grp.e6, tailCol grp.e7,
   tailCol grp.e8, tailCol grp.e9, tailCol grp.e10, tailCol grp.e11,
   tailCol grp.e12, tailCol grp.e13, tailCol grp.e14, tailCol grp.e15⟩

/-! ### 8. Packed-`Nat` Pure-`Nat` Skew-PT `N` Pre-Grouping & Unpacking (`0.25s` Total!) -/

def N_SCALE    : Nat := 33554432
def N_BIAS_NAT : Nat := Nat.pow 2 49
def P25_1      : Nat := Nat.pow 2 25
def p25_1      : Nat := Nat.pow 2 25
def p25_2      : Nat := Nat.pow 2 50
def p25_3      : Nat := Nat.pow 2 75
def p25_4      : Nat := Nat.pow 2 100
def p25_5      : Nat := Nat.pow 2 125
def p25_6      : Nat := Nat.pow 2 150
def p25_7      : Nat := Nat.pow 2 175
def p25_8      : Nat := Nat.pow 2 200
def p25_9      : Nat := Nat.pow 2 225
def p25_10     : Nat := Nat.pow 2 250
def p25_11     : Nat := Nat.pow 2 275
def p25_12     : Nat := Nat.pow 2 300
def p25_13     : Nat := Nat.pow 2 325
def p25_14     : Nat := Nat.pow 2 350
def p25_15     : Nat := Nat.pow 2 375
def P25_16     : Nat := Nat.pow 2 400
def P25_32     : Nat := Nat.pow 2 800
def P25_64     : Nat := Nat.pow 2 1600
def P25_120    : Nat := Nat.pow 2 3000

def unpack16_25Nat (w : Nat) : Vec16 Nat :=
  ⟨w % P25_1, (w / p25_1) % P25_1, (w / p25_2) % P25_1, (w / p25_3) % P25_1,
   (w / p25_4) % P25_1, (w / p25_5) % P25_1, (w / p25_6) % P25_1, (w / p25_7) % P25_1,
   (w / p25_8) % P25_1, (w / p25_9) % P25_1, (w / p25_10) % P25_1, (w / p25_11) % P25_1,
   (w / p25_12) % P25_1, (w / p25_13) % P25_1, (w / p25_14) % P25_1, w / p25_15⟩

def zeroNBlkRaw : Vec8 (Vec16 Nat) := Vec8.replicate (Vec16.replicate 0)

/-- Unpack pre-validated `packed < P25_120` into 120 raw 25-bit digits `u[i,j] + 2^24` (pure `Nat`!). -/
def unpackNBlockRaw (packed : Nat) : Vec8 (Vec16 Nat) :=
  let lo4 := packed % P25_64; let hi4 := packed / P25_64
  let c01 := lo4 % P25_32;    let c23 := lo4 / P25_32
  let c45 := hi4 % P25_32;    let c67 := hi4 / P25_32
  ⟨unpack16_25Nat (c01 % P25_16), unpack16_25Nat (c01 / P25_16),
   unpack16_25Nat (c23 % P25_16), unpack16_25Nat (c23 / P25_16),
   unpack16_25Nat (c45 % P25_16), unpack16_25Nat (c45 / P25_16),
   unpack16_25Nat (c67 % P25_16), unpack16_25Nat (c67 / P25_16)⟩

/-- Validate strict ascending `a < b < 17` and `packed < P25_120` on row `a` (`≤ 16` entries). -/
def validateNRow (a : Nat) : Bool → Nat → List (Nat × Nat) → Bool
  | _, _, [] => true
  | hasPrev, prevB, (b, packed) :: rest =>
    if decide (a < b) && decide (b < 17) && decide (packed < P25_120) && (!hasPrev || decide (prevB < b)) then
      validateNRow a true b rest
    else false

def groupNBlocks (nByRow : Vec17 (List (Nat × Nat))) :
    Option (Vec17 (List (Nat × Nat))) :=
  let ok :=
    validateNRow 0 false 0 nByRow.e0 && validateNRow 1 false 0 nByRow.e1 &&
    validateNRow 2 false 0 nByRow.e2 && validateNRow 3 false 0 nByRow.e3 &&
    validateNRow 4 false 0 nByRow.e4 && validateNRow 5 false 0 nByRow.e5 &&
    validateNRow 6 false 0 nByRow.e6 && validateNRow 7 false 0 nByRow.e7 &&
    validateNRow 8 false 0 nByRow.e8 && validateNRow 9 false 0 nByRow.e9 &&
    validateNRow 10 false 0 nByRow.e10 && validateNRow 11 false 0 nByRow.e11 &&
    validateNRow 12 false 0 nByRow.e12 && validateNRow 13 false 0 nByRow.e13 &&
    validateNRow 14 false 0 nByRow.e14 && validateNRow 15 false 0 nByRow.e15 &&
    validateNRow 16 false 0 nByRow.e16
  if ok then some nByRow else none

def triOff16 (i : Nat) : Nat :=
  match i with
  | 0 => 0   | 1 => 15  | 2 => 29  | 3 => 42  | 4 => 54
  | 5 => 65  | 6 => 75  | 7 => 84  | 8 => 92  | 9 => 99
  | 10 => 105 | 11 => 110 | 12 => 114 | 13 => 117 | _ => 119

/-- Pure-`Nat` skew-symmetric lookup returning `N_blk[i, j] + 2^49` (`N_BIAS_NAT`).
    Since `d ∈ [0, 2^25)` encodes `(d - 2^24) * 2^25`:
      - `i == j` or `!hasN`: `2^49` (`0 + 2^49`)
      - `i < j`: `d * 2^25`
      - `i > j`: `(2^25 - d) * 2^25` (`-(d - 2^24) * 2^25 + 2^49`, never underflows!). -/
def getNBlkEntryBiased (nBlk : Vec8 (Vec16 Nat)) (hasN : Bool) (i j : Nat) : Nat :=
  if !hasN || i == j then N_BIAS_NAT
  else if decide (i < j) then
    let pos := triOff16 i + (j - i - 1)
    (nBlk.get (pos / 16)).get (pos % 16) * N_SCALE
  else
    let pos := triOff16 j + (i - j - 1)
    (N_SCALE - (nBlk.get (pos / 16)).get (pos % 16)) * N_SCALE

/-! ### 9. Fused Decoupled Pure-`Nat` `H_35` + `2 × 2` Triangular Kronecker `Rᵀ R` + Gershgorin -/

def filterBlockFacets (aIdx bIdx : Nat) :
    List (Vec16I × Vec16 Vec16I) → List (Int × Vec16 Vec16I)
  | [] => []
  | (w, lam20) :: rest =>
    let wa := w.getNat aIdx
    let wb := w.getNat bIdx
    if wa == 0 || wb == 0 then filterBlockFacets aIdx bIdx rest
    else ((wa * wb) * 32768, lam20) :: filterBlockFacets aIdx bIdx rest

def sumFacetEntry (i j : Nat) : List (Int × Vec16 Vec16I) → Int → Int
  | [], acc => acc
  | (coeff, lam20) :: rest, acc =>
    sumFacetEntry i j rest (acc + coeff * (lam20.get i).getNat j)

def sumFacetM0Entry (i j : Nat) : List (Vec16I × Vec16 Vec16I) → Int → Int
  | [], acc => acc
  | (_, lam20) :: rest, acc =>
    sumFacetM0Entry i j rest (acc + (lam20.get i).getNat j * 2048)

/-- Base `H_35[a,i; b,j]` excluding skew-PT `N` (which is fused directly in pure `Nat`!). -/
def evalBlockH35NoN
    (base : BaseBlocks34) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (blkFacets : List (Int × Vec16 Vec16I))
    (a b : Nat) (qabVal gShB kaClip : Int) (i j : Nat) : Int :=
  if a == 0 && b == 0 then
    let m0Base : Int := 2 * (base.getM0 i j - (if i == j then base.m0Sh else 0))
    let sigT : Int := 3 * (sig20.get i).getNat j * 256
    let clipT : Int := if useClip then c00Num * (gam20.get i).getNat j * 32 else 0
    let facT : Int := sumFacetM0Entry i j facetPairs 0
    m0Base - sigT - clipT - facT
  else if a == 0 then
    let bIdx := b - 1
    let gBase : Int := base.getG3 bIdx i j - (if i == j then gShB else 0)
    let clipT : Int := if kaClip == 0 then 0 else kaClip * (gam20.get i).getNat j
    gBase - clipT
  else
    let aIdx := a - 1
    let bIdx := b - 1
    let zBase : Int := 2 * (base.getS4ABLe aIdx bIdx i j - (if i == j then qabVal else 0))
    let diagT : Int :=
      if aIdx == bIdx then
        let s35 := (sig20.get i).getNat j * 32768
        let g35 := if useClip then (gam20.get i).getNat j * 32768 else 0
        s35 - g35
      else 0
    let facT : Int := sumFacetEntry i j blkFacets 0
    zBase + diagT + facT

/-- Branchless native-`Nat` `|lhs - rhs|` (`(lhs - rhs) + (rhs - lhs)`). -/
def absDiffNat (lhs rhs : Nat) : Nat :=
  (lhs - rhs) + (rhs - lhs)

/-- Compute pure-`Nat` off-diagonal magnitude `|didj * (h + n) - rtr * shift|` with ZERO `Int` arithmetic!
    Using `rtr = (qVal + biasNat) - SR_NAT * sumAB` and `n = nBiased - N_BIAS_NAT`:
      `e = didj * (h + nBiased - N_BIAS_NAT) + SR_NAT * sumAB * shift - (qVal + biasNat) * shift`. -/
def cellAbsOff
    (didj shift biasNat : Nat) (h : Int) (hasN : Bool) (nBiased qVal sumAB : Nat) : Nat :=
  let rPos := SR_NAT * sumAB * shift
  let rNeg := (qVal + biasNat) * shift
  let (pos0, neg0) :=
    if hasN then (rPos + didj * nBiased, rNeg + didj * N_BIAS_NAT)
    else (rPos, rNeg)
  match h with
  | Int.ofNat k => absDiffNat (pos0 + didj * k) neg0
  | Int.negSucc k => absDiffNat pos0 (neg0 + didj * (k + 1))

/-- Compute pure-`Nat` truncated positive diagonal `max(0, didj * h - rtr * shift)` (on diagonal blocks `N = 0`!).
    Exact equivalence: `offSum < lhs - rhs ⇔ (offSum : Int) < (lhs : Int) - (rhs : Int)`. -/
def cellPosDiag
    (didj shift biasNat : Nat) (h : Int) (qVal sumAB : Nat) : Nat :=
  let rPos := SR_NAT * sumAB * shift
  let rNeg := (qVal + biasNat) * shift
  match h with
  | Int.ofNat k => (rPos + didj * k) - rNeg
  | Int.negSucc k => rPos - (rNeg + didj * (k + 1))

/-- Diagonal block (`a == b`, `N = 0`) inner `q` loop (`q = p .. 7`): updates `diagA`, `oa0`, `oa1`, `offA`. -/
def procDiagBlockLoopQ
    (base : BaseBlocks34) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (blkFacets : List (Int × Vec16 Vec16I))
    (a : Nat) (qabVal gShB kaClip : Int) (didj shift biasNat sP sQ sh : Nat)
    (rSliceA : Vec16 (Nat × Nat)) (p a2 sumA0 sumA1 : Nat) :
    Nat → Nat → Vec16 Nat → Nat → Nat → Vec16 Nat →
    Vec16 Nat × Nat × Nat × Vec16 Nat
  | 0, _, diagA, oa0, oa1, offA => (diagA, oa0, oa1, offA)
  | rem + 1, q, diagA, oa0, oa1, offA =>
    let i0 := 2 * p; let i1 := i0 + 1
    let j0 := 2 * q; let j1 := j0 + 1
    let (fpB0, sumB0) := rSliceA.get j0
    let (fpB1, sumB1) := rSliceA.get j1
    let b2 := fpB0 + fpB1 * sQ
    let prod := a2 * b2
    let q0 := (prod % sQ) / sh
    let q1 := (prod / sQ) / sh
    let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a a qabVal gShB kaClip
    if p == q then
      let d00 := cellPosDiag didj shift biasNat (evalH i0 j0) (q0 % BR_MASK) (sumA0 + sumB0)
      let d11 := cellPosDiag didj shift biasNat (evalH i1 j1) ((q1 / sP) % BR_MASK) (sumA1 + sumB1)
      let a01 := cellAbsOff didj shift biasNat (evalH i0 j1) false N_BIAS_NAT (q1 % BR_MASK) (sumA0 + sumB1)
      let diagA' := (diagA.set i0 d00).set i1 d11
      procDiagBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets
        a qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceA p a2 sumA0 sumA1 rem (q + 1)
        diagA' (oa0 + a01) (oa1 + a01) offA
    else
      let a00 := cellAbsOff didj shift biasNat (evalH i0 j0) false N_BIAS_NAT (q0 % BR_MASK) (sumA0 + sumB0)
      let a10 := cellAbsOff didj shift biasNat (evalH i1 j0) false N_BIAS_NAT ((q0 / sP) % BR_MASK) (sumA1 + sumB0)
      let a01 := cellAbsOff didj shift biasNat (evalH i0 j1) false N_BIAS_NAT (q1 % BR_MASK) (sumA0 + sumB1)
      let a11 := cellAbsOff didj shift biasNat (evalH i1 j1) false N_BIAS_NAT ((q1 / sP) % BR_MASK) (sumA1 + sumB1)
      let offA' := (offA.modify j0 (· + (a00 + a10))).modify j1 (· + (a01 + a11))
      procDiagBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets
        a qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceA p a2 sumA0 sumA1 rem (q + 1)
        diagA (oa0 + a00 + a01) (oa1 + a10 + a11) offA'

def procDiagBlockLoopP
    (base : BaseBlocks34) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (blkFacets : List (Int × Vec16 Vec16I))
    (a : Nat) (qabVal gShB kaClip : Int) (didj shift biasNat sP sQ sh : Nat)
    (rGrpA : Vec16 PackedRCol) (rSliceA : Vec16 (Nat × Nat)) :
    Nat → Nat → Vec16 Nat → Vec16 Nat → Vec16 Nat × Vec16 Nat
  | 0, _, diagA, offA => (diagA, offA)
  | rem + 1, p, diagA, offA =>
    let i0 := 2 * p; let i1 := i0 + 1
    let a2 := (rGrpA.get i0).revFull + (rGrpA.get i1).revFull * sP
    let sumA0 := (rSliceA.get i0).2
    let sumA1 := (rSliceA.get i1).2
    let (diagA', oa0, oa1, offA1) :=
      procDiagBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets
        a qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceA p a2 sumA0 sumA1 (8 - p) p
        diagA (offA.get i0) (offA.get i1) offA
    let offA' := (offA1.set i0 oa0).set i1 oa1
    procDiagBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacets
      a qabVal gShB kaClip didj shift biasNat sP sQ sh rGrpA rSliceA rem (p + 1) diagA' offA'

/-- Off-diagonal block (`a < b`) inner `q` loop (`q = 0 .. 7`): updates `oa0`, `oa1`, `offB` ONLY! -/
def procOffBlockLoopQ
    (base : BaseBlocks34) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (blkFacets : List (Int × Vec16 Vec16I)) (hasN : Bool) (nBlk : Vec8 (Vec16 Nat))
    (a b : Nat) (qabVal gShB kaClip : Int) (didj shift biasNat sP sQ sh : Nat)
    (rSliceB : Vec16 (Nat × Nat)) (p a2 sumA0 sumA1 : Nat) :
    Nat → Nat → Nat → Nat → Vec16 Nat → Nat × Nat × Vec16 Nat
  | 0, _, oa0, oa1, offB => (oa0, oa1, offB)
  | rem + 1, q, oa0, oa1, offB =>
    let i0 := 2 * p; let i1 := i0 + 1
    let j0 := 2 * q; let j1 := j0 + 1
    let (fpB0, sumB0) := rSliceB.get j0
    let (fpB1, sumB1) := rSliceB.get j1
    let b2 := fpB0 + fpB1 * sQ
    let prod := a2 * b2
    let q0 := (prod % sQ) / sh
    let q1 := (prod / sQ) / sh
    let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a b qabVal gShB kaClip
    let a00 := cellAbsOff didj shift biasNat (evalH i0 j0) hasN (getNBlkEntryBiased nBlk hasN i0 j0) (q0 % BR_MASK) (sumA0 + sumB0)
    let a10 := cellAbsOff didj shift biasNat (evalH i1 j0) hasN (getNBlkEntryBiased nBlk hasN i1 j0) ((q0 / sP) % BR_MASK) (sumA1 + sumB0)
    let a01 := cellAbsOff didj shift biasNat (evalH i0 j1) hasN (getNBlkEntryBiased nBlk hasN i0 j1) (q1 % BR_MASK) (sumA0 + sumB1)
    let a11 := cellAbsOff didj shift biasNat (evalH i1 j1) hasN (getNBlkEntryBiased nBlk hasN i1 j1) ((q1 / sP) % BR_MASK) (sumA1 + sumB1)
    let offB' := (offB.modify j0 (· + (a00 + a10))).modify j1 (· + (a01 + a11))
    procOffBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
      a b qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceB p a2 sumA0 sumA1 rem (q + 1)
      (oa0 + a00 + a01) (oa1 + a10 + a11) offB'

def procOffBlockLoopP
    (base : BaseBlocks34) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (blkFacets : List (Int × Vec16 Vec16I)) (hasN : Bool) (nBlk : Vec8 (Vec16 Nat))
    (a b : Nat) (qabVal gShB kaClip : Int) (didj shift biasNat sP sQ sh : Nat)
    (rGrpA : Vec16 PackedRCol) (rSliceA rSliceB : Vec16 (Nat × Nat)) :
    Nat → Nat → Vec16 Nat → Vec16 Nat → Vec16 Nat × Vec16 Nat
  | 0, _, offA, offB => (offA, offB)
  | rem + 1, p, offA, offB =>
    let i0 := 2 * p; let i1 := i0 + 1
    let a2 := (rGrpA.get i0).revFull + (rGrpA.get i1).revFull * sP
    let sumA0 := (rSliceA.get i0).2
    let sumA1 := (rSliceA.get i1).2
    let (oa0, oa1, offB') :=
      procOffBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
        a b qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceB p a2 sumA0 sumA1 8 0
        (offA.get i0) (offA.get i1) offB
    let offA' := (offA.set i0 oa0).set i1 oa1
    procOffBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
      a b qabVal gShB kaClip didj shift biasNat sP sQ sh rGrpA rSliceA rSliceB rem (p + 1) offA' offB'

/-- Tail-recursive off-diagonal row sweep (`b = a+1 .. 16`): ZERO `Option`, ZERO `nextGrps`, ZERO `diagV`! -/
def procOuterLoopB
    (base : BaseBlocks34) (k0Num32 : Vec16I) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (a di shift biasNat sP sQ sh : Nat)
    (rGrpA : Vec16 PackedRCol) (rSliceA : Vec16 (Nat × Nat)) :
    Nat → List (Vec16 PackedRCol) → List (Nat × Nat) → Vec16 Nat → Vec17 (Vec16 Nat) →
    Vec16 Nat × Vec17 (Vec16 Nat)
  | _, [], _, offA, offV => (offA, offV)
  | b, grpB :: restB, nRowA, offA, offV =>
    let rSliceB := headGroup grpB
    let (qabVal, gShB, kaClip, blkFacets) :=
      if a == 0 then
        let bIdx := b - 1
        let ka := if useClip then k0Num32.getNat bIdx * 1024 else 0
        ((0 : Int), base.gSh.getNat bIdx, ka, ([] : List (Int × Vec16 Vec16I)))
      else
        let aIdx := a - 1; let bIdx := b - 1
        (base.getQab aIdx bIdx, 0, 0, filterBlockFacets aIdx bIdx facetPairs)
    let (nRowNext, hasN, nBlk) :=
      match nRowA with
      | (b', packed) :: nTail =>
        if b' == b then (nTail, true, unpackNBlockRaw packed)
        else (nRowA, false, zeroNBlkRaw)
      | [] => ([], false, zeroNBlkRaw)
    let (offA', offB') :=
      procOffBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
        a b qabVal gShB kaClip di shift biasNat sP sQ sh rGrpA rSliceA rSliceB
        8 0 offA (offV.get b)
    procOuterLoopB base k0Num32 c00Num useClip sig20 gam20 facetPairs a di shift biasNat sP sQ sh rGrpA rSliceA
      (b + 1) restB nRowNext offA' (offV.modify b (fun _ => offB'))

def checkDiagDomVec16 (d : Vec16 Nat) (o : Vec16 Nat) : Bool :=
  decide (o.e0 < d.e0)   && decide (o.e1 < d.e1)   &&
  decide (o.e2 < d.e2)   && decide (o.e3 < d.e3)   &&
  decide (o.e4 < d.e4)   && decide (o.e5 < d.e5)   &&
  decide (o.e6 < d.e6)   && decide (o.e7 < d.e7)   &&
  decide (o.e8 < d.e8)   && decide (o.e9 < d.e9)   &&
  decide (o.e10 < d.e10) && decide (o.e11 < d.e11) &&
  decide (o.e12 < d.e12) && decide (o.e13 < d.e13) &&
  decide (o.e14 < d.e14) && decide (o.e15 < d.e15)

/-- Advance the streaming packed-`R` group list by `k` outer rows (drop `k` groups & peel `k` slices). -/
def peelRAll : Nat → List (Vec16 PackedRCol) → List (Vec16 PackedRCol)
  | 0, grps => grps
  | _ + 1, [] => []
  | k + 1, _ :: rest => peelRAll k (rest.map tailGroup)

/-- Single outer row step `a`: computes diagonal + off-diagonal blocks for row `a`, returning
    `some offV'` if all 16 entries of row `a` satisfy strict Gershgorin diagonal dominance. -/
def procOuterRowStep
    (base : BaseBlocks34) (k0Num32 : Vec16I) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (nByRow : Vec17 (List (Nat × Nat))) (shift a : Nat)
    (grpA : Vec16 PackedRCol) (restA : List (Vec16 PackedRCol))
    (offV : Vec17 (Vec16 Nat)) : Option (Vec17 (Vec16 Nat)) :=
  let len := 16 * (a + 1)
  let sP := Nat.pow 2 (WR_BITS * len)
  let sQ := Nat.pow 2 (WR_BITS * (3 * len))
  let sh := Nat.pow 2 (WR_BITS * (len - 1))
  let biasNat : Nat := len * SR_NAT * SR_NAT
  let di : Nat := if a == 0 then 8 else 1
  let didjDiag : Nat := di * di
  let rSliceA := headGroup grpA
  let (qabDiag, blkFacetsDiag) :=
    if a == 0 then ((0 : Int), ([] : List (Int × Vec16 Vec16I)))
    else
      let aIdx := a - 1
      (base.getQab aIdx aIdx, filterBlockFacets aIdx aIdx facetPairs)
  let (diagA, offA0) :=
    procDiagBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacetsDiag
      a qabDiag 0 0 didjDiag shift biasNat sP sQ sh grpA rSliceA 8 0
      (Vec16.replicate 0) (offV.get a)
  let (offAFin, offV') :=
    procOuterLoopB base k0Num32 c00Num useClip sig20 gam20 facetPairs
      a di shift biasNat sP sQ sh grpA rSliceA
      (a + 1) restA (nByRow.get a) offA0 offV
  if checkDiagDomVec16 diagA offAFin then some offV' else none

/-- Tail-recursive outer row band sweep: runs `rem` rows starting at row `a`, checking strict
    Gershgorin diagonal dominance on each row and returning the updated `offV` on success! -/
def procOuterRows
    (base : BaseBlocks34) (k0Num32 : Vec16I) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (nByRow : Vec17 (List (Nat × Nat))) (shift : Nat) :
    Nat → Nat → List (Vec16 PackedRCol) → Vec17 (Vec16 Nat) → Option (Vec17 (Vec16 Nat))
  | 0, _, _, offV => some offV
  | _ + 1, _, [], offV => some offV
  | rem + 1, a, grpA :: restA, offV =>
    match procOuterRowStep base k0Num32 c00Num useClip sig20 gam20 facetPairs nByRow shift a grpA restA offV with
    | none => none
    | some offV' =>
      procOuterRows base k0Num32 c00Num useClip sig20 gam20 facetPairs nByRow shift
        rem (a + 1) (restA.map tailGroup) offV'

theorem procOuterRows_nil
    (base : BaseBlocks34) (k0Num32 : Vec16I) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (nByRow : Vec17 (List (Nat × Nat))) (shift n a : Nat) (offV : Vec17 (Vec16 Nat)) :
    procOuterRows base k0Num32 c00Num useClip sig20 gam20 facetPairs nByRow shift n a [] offV = some offV := by
  cases n <;> rfl

theorem peelRAll_nil (m : Nat) : peelRAll m [] = [] := by
  cases m <;> rfl

/-- Zero-axiom compositional splitting lemma for `procOuterRows`: running `m + n` rows equals
    running `m` rows and then `n` rows from the resulting `offV'`. -/
theorem procOuterRows_add
    (base : BaseBlocks34) (k0Num32 : Vec16I) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (nByRow : Vec17 (List (Nat × Nat))) (shift : Nat)
    (m n : Nat) :
    ∀ (a : Nat) (grps : List (Vec16 PackedRCol)) (offV : Vec17 (Vec16 Nat)),
      procOuterRows base k0Num32 c00Num useClip sig20 gam20 facetPairs nByRow shift (m + n) a grps offV =
      match procOuterRows base k0Num32 c00Num useClip sig20 gam20 facetPairs nByRow shift m a grps offV with
      | none => none
      | some offV' =>
        procOuterRows base k0Num32 c00Num useClip sig20 gam20 facetPairs nByRow shift n (a + m) (peelRAll m grps) offV' := by
  induction m with
  | zero =>
    intro a grps offV
    rw [Nat.zero_add, Nat.add_zero]
    rfl
  | succ m ih =>
    intro a grps offV
    cases grps with
    | nil =>
      rw [Nat.succ_add]
      simp only [procOuterRows, peelRAll_nil, procOuterRows_nil]
    | cons grpA restA =>
      rw [Nat.succ_add]
      simp only [procOuterRows, peelRAll]
      cases procOuterRowStep base k0Num32 c00Num useClip sig20 gam20 facetPairs nByRow shift a grpA restA offV with
      | none => rfl
      | some offV' =>
        simp only
        rw [show a + (m + 1) = (a + 1) + m by omega]
        exact ih (a + 1) (restA.map tailGroup) offV'

def eqVec17Nat (a b : Vec17 (Vec16 Nat)) : Bool :=
  let eq16 := vec16Beq (fun (x y : Nat) => x == y)
  (((eq16 a.e0 b.e0 && eq16 a.e1 b.e1) && (eq16 a.e2 b.e2 && eq16 a.e3 b.e3)) &&
   ((eq16 a.e4 b.e4 && eq16 a.e5 b.e5) && (eq16 a.e6 b.e6 && eq16 a.e7 b.e7))) &&
  (((eq16 a.e8 b.e8 && eq16 a.e9 b.e9) && (eq16 a.e10 b.e10 && eq16 a.e11 b.e11)) &&
   ((eq16 a.e12 b.e12 && eq16 a.e13 b.e13) && (eq16 a.e14 b.e14 && eq16 a.e15 b.e15))) &&
  eq16 a.e16 b.e16

theorem eqVec17Nat_eq (a b : Vec17 (Vec16 Nat)) (h : eqVec17Nat a b = true) : a = b := by
  cases a; cases b
  have h16 : ∀ x y, vec16Beq (fun (u v : Nat) => u == v) x y = true → x = y :=
    vec16Beq_eq (fun (u v : Nat) => u == v) (fun _ _ hxy => beq_iff_eq.mp hxy)
  simp only [eqVec17Nat, Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨h0, h1⟩, ⟨h2, h3⟩⟩, ⟨⟨h4, h5⟩, ⟨h6, h7⟩⟩⟩, ⟨⟨⟨h8, h9⟩, ⟨h10, h11⟩⟩, ⟨⟨h12, h13⟩, ⟨h14, h15⟩⟩⟩⟩, h16e⟩
  rw [h16 _ _ h0, h16 _ _ h1, h16 _ _ h2, h16 _ _ h3,
      h16 _ _ h4, h16 _ _ h5, h16 _ _ h6, h16 _ _ h7,
      h16 _ _ h8, h16 _ _ h9, h16 _ _ h10, h16 _ _ h11,
      h16 _ _ h12, h16 _ _ h13, h16 _ _ h14, h16 _ _ h15, h16 _ _ h16e]

/-- Single-orbit certificate body check given a pre-verified `BaseBlocks34` tensor. -/
def checkOrbitCertWithBase (cert : OrbitCert) (base : BaseBlocks34) : Bool :=
  if !(checkK0InL5 cert.k0Num32 && decide (2 * cert.bRBits ≤ 35)) then
    false
  else
    let gamOpt : Option (Vec16 Vec16I) :=
      if cert.useClip then matMulATA16Opt cert.aGamPacked else some zeroMat16I
    match matMulATA16Opt cert.aSigPacked, gamOpt, buildFacetPairs cert.facets,
          groupNBlocks cert.nBlocksPacked, packAllRCols cert.rColsChunks with
    | some sig20, some gam20, some facetPairs, some nByRow, some rAll =>
      let c00Num := dot16 cert.k0Num32 cert.k0Num32 - 226
      let shift : Nat := Nat.pow 2 (35 - 2 * cert.bRBits)
      let zOff := Vec17.replicate (Vec16.replicate 0)
      (procOuterRows base cert.k0Num32 c00Num cert.useClip sig20 gam20 facetPairs nByRow shift
        17 0 rAll zOff).isSome
    | _, _, _, _, _ => false

/-- Full single-orbit pure-kernel exact-integer certificate checker (ZERO `Array.set!`,
    ZERO `BTree`, ZERO `Nat.xor`, ZERO `WellFounded.fix`, 30-support SWAR FWHT base assembly,
    pre-grouped pure-`Nat` skew-PT `N`, flat 1-step chunked `R` unpack, and decoupled
    `2 × 2` triangular Kronecker GMP `Rᵀ R` pure-`Nat` Gershgorin check over all 37,128
    upper-triangle entries `0 ≤ i ≤ j < 272`)! -/
def checkOrbitCertFWHT (cert : OrbitCert) : Bool :=
  match assembleBaseBlocks34FWHT cert.k0Num32 with
  | none => false
  | some base => checkOrbitCertWithBase cert base

/-- Pure-`Bool` check for each of the 4 disjoint support slices + combined sum `p0+p1+p2+p3 = pFull`. -/
def checkBasePart0Eq (k0Num32 : Vec16I) (p : PackedBase34) : Bool :=
  match assembleBasePart0 k0Num32 with | none => false | some b => eqBaseBlocks34 b (unpackBase34 p)

def checkBasePart1Eq (k0Num32 : Vec16I) (p : PackedBase34) : Bool :=
  match assembleBasePart1 k0Num32 with | none => false | some b => eqBaseBlocks34 b (unpackBase34 p)

def checkBasePart2Eq (k0Num32 : Vec16I) (p : PackedBase34) : Bool :=
  match assembleBasePart2 k0Num32 with | none => false | some b => eqBaseBlocks34 b (unpackBase34 p)

def checkBasePart3Eq (k0Num32 : Vec16I) (p : PackedBase34) : Bool :=
  match assembleBasePart3 k0Num32 with | none => false | some b => eqBaseBlocks34 b (unpackBase34 p)

def checkBaseSum4Eq (p0 p1 p2 p3 pFull : PackedBase34) : Bool :=
  let s1 := vec16Sum4 eqSum4Vec16I
  let s2 := vec16Sum4 s1
  let s3 := vec16Sum4 s2
  ((p0.m0Sh + p1.m0Sh) + (p2.m0Sh + p3.m0Sh) == pFull.m0Sh) &&
  eqSum4Vec16I p0.gSh p1.gSh p2.gSh p3.gSh pFull.gSh &&
  s1 p0.m0 p1.m0 p2.m0 p3.m0 pFull.m0 &&
  s1 p0.qab p1.qab p2.qab p3.qab pFull.qab &&
  s2 p0.g3Tri p1.g3Tri p2.g3Tri p3.g3Tri pFull.g3Tri &&
  s1 p0.g3Out2 p1.g3Out2 p2.g3Out2 p3.g3Out2 pFull.g3Out2 &&
  eqSum4Vec16I p0.g3Out3 p1.g3Out3 p2.g3Out3 p3.g3Out3 pFull.g3Out3 &&
  s3 p0.s4Tri p1.s4Tri p2.s4Tri p3.s4Tri pFull.s4Tri &&
  s2 p0.s4Out2 p1.s4Out2 p2.s4Out2 p3.s4Out2 pFull.s4Out2 &&
  s1 p0.s4Out3 p1.s4Out3 p2.s4Out3 p3.s4Out3 pFull.s4Out3 &&
  eqSum4Vec16I p0.s4Out4 p1.s4Out4 p2.s4Out4 p3.s4Out4 pFull.s4Out4

theorem checkBaseSum4Eq_eq (p0 p1 p2 p3 pFull : PackedBase34)
    (h : checkBaseSum4Eq p0 p1 p2 p3 pFull = true) :
    addBaseBlocks34 (addBaseBlocks34 (unpackBase34 p0) (unpackBase34 p1))
                    (addBaseBlocks34 (unpackBase34 p2) (unpackBase34 p3)) =
    unpackBase34 pFull := by
  cases p0; cases p1; cases p2; cases p3; cases pFull
  simp only [checkBaseSum4Eq, Bool.and_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hm0s, hgsh⟩, hm0⟩, hqab⟩, hg3t⟩, hg3o2⟩, hg3o3⟩, hs4t⟩, hs4o2⟩, hs4o3⟩, hs4o4⟩
  have h1 := vec16Sum4_eq eqSum4Vec16I unpackVec16I56 Vec16I.add eqSum4Vec16I_eq
  have h2 := vec16Sum4_eq (vec16Sum4 eqSum4Vec16I)
    (fun r => r.map unpackVec16I56) (Vec16.zipWith Vec16I.add) h1
  have h3 := vec16Sum4_eq (vec16Sum4 (vec16Sum4 eqSum4Vec16I))
    (fun pl => pl.map (fun r => r.map unpackVec16I56)) (Vec16.zipWith (Vec16.zipWith Vec16I.add)) h2
  simp only [addBaseBlocks34, unpackBase34, hm0s,
    eqSum4Vec16I_eq _ _ _ _ _ hgsh,
    h1 _ _ _ _ _ hm0, h1 _ _ _ _ _ hqab,
    h2 _ _ _ _ _ hg3t, h1 _ _ _ _ _ hg3o2,
    eqSum4Vec16I_eq _ _ _ _ _ hg3o3,
    h3 _ _ _ _ _ hs4t, h2 _ _ _ _ _ hs4o2,
    h1 _ _ _ _ _ hs4o3,
    eqSum4Vec16I_eq _ _ _ _ _ hs4o4]

/-- Pure-`Bool` check for one outer row band `[aStart, aStart + cnt)` transitioning `offIn ↦ offOut`. -/
def checkBodyBand (cert : OrbitCert) (pFull : PackedBase34) (aStart cnt : Nat)
    (offIn offOut : Vec17 (Vec16 Nat)) : Bool :=
  if !(checkK0InL5 cert.k0Num32 && decide (2 * cert.bRBits ≤ 35)) then
    false
  else
    let gamOpt : Option (Vec16 Vec16I) :=
      if cert.useClip then matMulATA16Opt cert.aGamPacked else some zeroMat16I
    match matMulATA16Opt cert.aSigPacked, gamOpt, buildFacetPairs cert.facets,
          groupNBlocks cert.nBlocksPacked, packAllRCols cert.rColsChunks with
    | some sig20, some gam20, some facetPairs, some nByRow, some rAll =>
      let c00Num := dot16 cert.k0Num32 cert.k0Num32 - 226
      let shift : Nat := Nat.pow 2 (35 - 2 * cert.bRBits)
      match procOuterRows (unpackBase34 pFull) cert.k0Num32 c00Num cert.useClip sig20 gam20 facetPairs
              nByRow shift cnt aStart (peelRAll aStart rAll) offIn with
      | none => false
      | some offRes => eqVec17Nat offRes offOut
    | _, _, _, _, _ => false

/-- Pure-`Bool` check for the final outer row band `[aStart, 17)` (only needs `.isSome`). -/
def checkBodyLastBand (cert : OrbitCert) (pFull : PackedBase34) (aStart cnt : Nat)
    (offIn : Vec17 (Vec16 Nat)) : Bool :=
  if !(checkK0InL5 cert.k0Num32 && decide (2 * cert.bRBits ≤ 35)) then
    false
  else
    let gamOpt : Option (Vec16 Vec16I) :=
      if cert.useClip then matMulATA16Opt cert.aGamPacked else some zeroMat16I
    match matMulATA16Opt cert.aSigPacked, gamOpt, buildFacetPairs cert.facets,
          groupNBlocks cert.nBlocksPacked, packAllRCols cert.rColsChunks with
    | some sig20, some gam20, some facetPairs, some nByRow, some rAll =>
      let c00Num := dot16 cert.k0Num32 cert.k0Num32 - 226
      let shift : Nat := Nat.pow 2 (35 - 2 * cert.bRBits)
      (procOuterRows (unpackBase34 pFull) cert.k0Num32 c00Num cert.useClip sig20 gam20 facetPairs
        nByRow shift cnt aStart (peelRAll aStart rAll) offIn).isSome
    | _, _, _, _, _ => false

theorem peelRAll_add (m n : Nat) :
    ∀ grps, peelRAll n (peelRAll m grps) = peelRAll (m + n) grps := by
  induction m with
  | zero => intro grps; simp [peelRAll]
  | succ m ih =>
    intro grps
    cases grps with
    | nil => rw [Nat.succ_add]; simp [peelRAll_nil]
    | cons _ rest =>
      rw [Nat.succ_add]
      simp only [peelRAll]
      exact ih (rest.map tailGroup)

/-- Pure propositional zero-axiom master closure lemma: verifying the 4 disjoint base support slices
    (`6 + 8 + 8 + 8 = 30`), their sum `pFull`, and 6 disjoint outer row bands (`2 + 2 + 2 + 2 + 3 + 6 = 17`)
    in separate `decide +kernel` theorems flushes `m_whnf_core_cache` between every phase
    (keeping peak RSS `≤ 3.1 GiB` in Lean and `≤ 2.8 GiB` in Rust `nanoda_bin`, `0` swaps) while
    proving the exact unchanged `checkOrbitCertFWHT cert = true`! -/
theorem checkOrbitCertFWHT_of_parts_and_bands
    (cert : OrbitCert) (p0 p1 p2 p3 pFull : PackedBase34)
    (off1 off2 off3 off4 off5 : Vec17 (Vec16 Nat))
    (hP0 : checkBasePart0Eq cert.k0Num32 p0 = true)
    (hP1 : checkBasePart1Eq cert.k0Num32 p1 = true)
    (hP2 : checkBasePart2Eq cert.k0Num32 p2 = true)
    (hP3 : checkBasePart3Eq cert.k0Num32 p3 = true)
    (hSum : checkBaseSum4Eq p0 p1 p2 p3 pFull = true)
    (hB0 : checkBodyBand cert pFull 0 2 (Vec17.replicate (Vec16.replicate 0)) off1 = true)
    (hB1 : checkBodyBand cert pFull 2 2 off1 off2 = true)
    (hB2 : checkBodyBand cert pFull 4 2 off2 off3 = true)
    (hB3 : checkBodyBand cert pFull 6 2 off3 off4 = true)
    (hB4 : checkBodyBand cert pFull 8 3 off4 off5 = true)
    (hB5 : checkBodyLastBand cert pFull 11 6 off5 = true) :
    checkOrbitCertFWHT cert = true := by
  unfold checkOrbitCertFWHT assembleBaseBlocks34FWHT
  unfold checkBasePart0Eq at hP0
  unfold checkBasePart1Eq at hP1
  unfold checkBasePart2Eq at hP2
  unfold checkBasePart3Eq at hP3
  cases eq0 : assembleBasePart0 cert.k0Num32 with
  | none => simp [eq0] at hP0
  | some b0 =>
    cases eq1 : assembleBasePart1 cert.k0Num32 with
    | none => simp [eq1] at hP1
    | some b1 =>
      cases eq2 : assembleBasePart2 cert.k0Num32 with
      | none => simp [eq2] at hP2
      | some b2 =>
        cases eq3 : assembleBasePart3 cert.k0Num32 with
        | none => simp [eq3] at hP3
        | some b3 =>
          simp only [eq0] at hP0; simp only [eq1] at hP1
          simp only [eq2] at hP2; simp only [eq3] at hP3
          have hb0 := eqBaseBlocks34_eq b0 (unpackBase34 p0) hP0
          have hb1 := eqBaseBlocks34_eq b1 (unpackBase34 p1) hP1
          have hb2 := eqBaseBlocks34_eq b2 (unpackBase34 p2) hP2
          have hb3 := eqBaseBlocks34_eq b3 (unpackBase34 p3) hP3
          have hbf := checkBaseSum4Eq_eq p0 p1 p2 p3 pFull hSum
          simp only
          rw [hb0, hb1, hb2, hb3, hbf]
          unfold checkOrbitCertWithBase
          unfold checkBodyBand at hB0 hB1 hB2 hB3 hB4
          unfold checkBodyLastBand at hB5
          cases hchk : !(checkK0InL5 cert.k0Num32 && decide (2 * cert.bRBits ≤ 35)) with
          | true => simp [hchk] at hB0
          | false =>
            simp only [hchk, Bool.false_eq_true, ↓reduceIte] at hB0 hB1 hB2 hB3 hB4 hB5 ⊢
            cases hs : matMulATA16Opt cert.aSigPacked with
            | none => simp [hs] at hB0
            | some sig20 =>
              cases hg : (if cert.useClip then matMulATA16Opt cert.aGamPacked else some zeroMat16I) with
              | none => simp [hs, hg] at hB0
              | some gam20 =>
                cases hf : buildFacetPairs cert.facets with
                | none => simp [hs, hg, hf] at hB0
                | some facetPairs =>
                  cases hn : groupNBlocks cert.nBlocksPacked with
                  | none => simp [hs, hg, hf, hn] at hB0
                  | some nByRow =>
                    cases hr : packAllRCols cert.rColsChunks with
                    | none => simp [hs, hg, hf, hn, hr] at hB0
                    | some rAll =>
                      simp only [hs, hg, hf, hn, hr] at hB0 hB1 hB2 hB3 hB4 hB5 ⊢
                      let f := procOuterRows (unpackBase34 pFull) cert.k0Num32
                        (dot16 cert.k0Num32 cert.k0Num32 - 226) cert.useClip sig20 gam20
                        facetPairs nByRow (Nat.pow 2 (35 - 2 * cert.bRBits))
                      have hStep0 : f 2 0 rAll (Vec17.replicate (Vec16.replicate 0)) = some off1 := by
                        change (match f 2 0 rAll (Vec17.replicate (Vec16.replicate 0)) with | none => false | some r => eqVec17Nat r off1) = true at hB0
                        cases hres : f 2 0 rAll (Vec17.replicate (Vec16.replicate 0)) with
                        | none => simp [hres] at hB0
                        | some r => simp only [hres] at hB0; exact congrArg some (eqVec17Nat_eq r off1 hB0)
                      have hStep1 : f 2 2 (peelRAll 2 rAll) off1 = some off2 := by
                        change (match f 2 2 (peelRAll 2 rAll) off1 with | none => false | some r => eqVec17Nat r off2) = true at hB1
                        cases hres : f 2 2 (peelRAll 2 rAll) off1 with
                        | none => simp [hres] at hB1
                        | some r => simp only [hres] at hB1; exact congrArg some (eqVec17Nat_eq r off2 hB1)
                      have hStep2 : f 2 4 (peelRAll 4 rAll) off2 = some off3 := by
                        change (match f 2 4 (peelRAll 4 rAll) off2 with | none => false | some r => eqVec17Nat r off3) = true at hB2
                        cases hres : f 2 4 (peelRAll 4 rAll) off2 with
                        | none => simp [hres] at hB2
                        | some r => simp only [hres] at hB2; exact congrArg some (eqVec17Nat_eq r off3 hB2)
                      have hStep3 : f 2 6 (peelRAll 6 rAll) off3 = some off4 := by
                        change (match f 2 6 (peelRAll 6 rAll) off3 with | none => false | some r => eqVec17Nat r off4) = true at hB3
                        cases hres : f 2 6 (peelRAll 6 rAll) off3 with
                        | none => simp [hres] at hB3
                        | some r => simp only [hres] at hB3; exact congrArg some (eqVec17Nat_eq r off4 hB3)
                      have hStep4 : f 3 8 (peelRAll 8 rAll) off4 = some off5 := by
                        change (match f 3 8 (peelRAll 8 rAll) off4 with | none => false | some r => eqVec17Nat r off5) = true at hB4
                        cases hres : f 3 8 (peelRAll 8 rAll) off4 with
                        | none => simp [hres] at hB4
                        | some r => simp only [hres] at hB4; exact congrArg some (eqVec17Nat_eq r off5 hB4)
                      have hA0 := procOuterRows_add (unpackBase34 pFull) cert.k0Num32
                        (dot16 cert.k0Num32 cert.k0Num32 - 226) cert.useClip sig20 gam20
                        facetPairs nByRow (Nat.pow 2 (35 - 2 * cert.bRBits)) 2 15 0 rAll (Vec17.replicate (Vec16.replicate 0))
                      have hA1 := procOuterRows_add (unpackBase34 pFull) cert.k0Num32
                        (dot16 cert.k0Num32 cert.k0Num32 - 226) cert.useClip sig20 gam20
                        facetPairs nByRow (Nat.pow 2 (35 - 2 * cert.bRBits)) 2 13 2 (peelRAll 2 rAll) off1
                      have hA2 := procOuterRows_add (unpackBase34 pFull) cert.k0Num32
                        (dot16 cert.k0Num32 cert.k0Num32 - 226) cert.useClip sig20 gam20
                        facetPairs nByRow (Nat.pow 2 (35 - 2 * cert.bRBits)) 2 11 4 (peelRAll 4 rAll) off2
                      have hA3 := procOuterRows_add (unpackBase34 pFull) cert.k0Num32
                        (dot16 cert.k0Num32 cert.k0Num32 - 226) cert.useClip sig20 gam20
                        facetPairs nByRow (Nat.pow 2 (35 - 2 * cert.bRBits)) 2 9 6 (peelRAll 6 rAll) off3
                      have hA4 := procOuterRows_add (unpackBase34 pFull) cert.k0Num32
                        (dot16 cert.k0Num32 cert.k0Num32 - 226) cert.useClip sig20 gam20
                        facetPairs nByRow (Nat.pow 2 (35 - 2 * cert.bRBits)) 3 6 8 (peelRAll 8 rAll) off4
                      rw [peelRAll_add] at hA1 hA2 hA3 hA4
                      change (f 17 0 rAll (Vec17.replicate (Vec16.replicate 0))).isSome = true
                      change (f 6 11 (peelRAll 11 rAll) off5).isSome = true at hB5
                      change f 17 0 rAll (Vec17.replicate (Vec16.replicate 0)) =
                        match f 2 0 rAll (Vec17.replicate (Vec16.replicate 0)) with
                        | none => none | some o => f 15 2 (peelRAll 2 rAll) o at hA0
                      change f 15 2 (peelRAll 2 rAll) off1 =
                        match f 2 2 (peelRAll 2 rAll) off1 with
                        | none => none | some o => f 13 4 (peelRAll 4 rAll) o at hA1
                      change f 13 4 (peelRAll 4 rAll) off2 =
                        match f 2 4 (peelRAll 4 rAll) off2 with
                        | none => none | some o => f 11 6 (peelRAll 6 rAll) o at hA2
                      change f 11 6 (peelRAll 6 rAll) off3 =
                        match f 2 6 (peelRAll 6 rAll) off3 with
                        | none => none | some o => f 9 8 (peelRAll 8 rAll) o at hA3
                      change f 9 8 (peelRAll 8 rAll) off4 =
                        match f 3 8 (peelRAll 8 rAll) off4 with
                        | none => none | some o => f 6 11 (peelRAll 11 rAll) o at hA4
                      rw [hA0, hStep0]; simp only
                      rw [hA1, hStep1]; simp only
                      rw [hA2, hStep2]; simp only
                      rw [hA3, hStep3]; simp only
                      rw [hA4, hStep4]; simp only
                      exact hB5


/-! ### 10. Pure-`Init` Soundness Specifications for `H2-3` (`bw16_half2_orbit_cert_sound`) -/

/-! #### 10.1 Public Brute-Force Moment Definitions & Certificate Matrix API -/

/-- Exact mod-8 phase index `r ∈ {0..7}` of `dot16 v k0Num32`. -/
def phaseR8 (k0Num32 v : Vec16I) : Fin 8 :=
  let m := (((dot16 v k0Num32) % 32) + 32) % 32
  ⟨(m / 4).toNat % 8, Nat.mod_lt _ (by omega)⟩

def shellM0Sh (vecs : List Vec16I) (cIHi : Int) (eMax : Fin 8 → QuadEnv) (k0Num32 : Vec16I) : Int :=
  vecs.foldl (fun acc v => acc + cIHi * (eMax (phaseR8 k0Num32 v)).d0) 0

def shellGSh (vecs : List Vec16I) (cIHi : Int) (eMax : Fin 8 → QuadEnv) (k0Num32 : Vec16I) (a : Nat) : Int :=
  vecs.foldl (fun acc v => acc + cIHi * (eMax (phaseR8 k0Num32 v)).d1 * v.getNat a) 0

def shellQab (vecs : List Vec16I) (cIHi : Int) (eMax : Fin 8 → QuadEnv) (k0Num32 : Vec16I) (a b : Nat) : Int :=
  vecs.foldl (fun acc v => acc + cIHi * (eMax (phaseR8 k0Num32 v)).d2 * v.getNat a * v.getNat b) 0

def shellM0 (vecs : List Vec16I) (cvvLo : Int) (eMin : Fin 8 → QuadEnv) (k0Num32 : Vec16I) (i j : Nat) : Int :=
  vecs.foldl (fun acc v => acc + cvvLo * (eMin (phaseR8 k0Num32 v)).d0 * v.getNat i * v.getNat j) 0

def shellG3 (vecs : List Vec16I) (cvvLo : Int) (eMin : Fin 8 → QuadEnv) (k0Num32 : Vec16I) (a i j : Nat) : Int :=
  vecs.foldl (fun acc v => acc + cvvLo * (eMin (phaseR8 k0Num32 v)).d1 * v.getNat a * v.getNat i * v.getNat j) 0

def shellS4 (vecs : List Vec16I) (cvvLo : Int) (eMin : Fin 8 → QuadEnv) (k0Num32 : Vec16I) (a b i j : Nat) : Int :=
  vecs.foldl (fun acc v => acc + cvvLo * (eMin (phaseR8 k0Num32 v)).d2 * v.getNat a * v.getNat b * v.getNat i * v.getNat j) 0

def ataEntry (A : Fin 16 → Fin 16 → Int) (i j : Fin 16) : Int :=
  (List.finRange 16).foldl (fun acc k => acc + A k i * A k j) 0

def diagScale272 (p : Fin 272) : Int :=
  if p.val < 16 then 8 else 1

/-- Exact unscaled 272×272 symmetric certificate matrix `H35` (scale `2^35`). -/
def certMatrixH35
    (base : BaseBlocks34) (k0Num32 : Vec16I) (useClip : Bool)
    (sig20 gam20 : Fin 16 → Fin 16 → Int)
    (facets : List (Vec16I × (Fin 16 → Fin 16 → Int)))
    (N : Fin 272 → Fin 272 → Int)
    (p q : Fin 272) : Int :=
  let a := p.val / 16; let i := p.val % 16
  let b := q.val / 16; let j := q.val % 16
  let iF : Fin 16 := ⟨i, Nat.mod_lt _ (by omega)⟩
  let jF : Fin 16 := ⟨j, Nat.mod_lt _ (by omega)⟩
  let c00Num := dot16 k0Num32 k0Num32 - 226
  let basePart : Int :=
    if a == 0 && b == 0 then
      2 * (base.getM0 i j - (if i == j then base.m0Sh else 0)) -
      3 * sig20 iF jF * 256 -
      (if useClip then c00Num * gam20 iF jF * 32 else 0) -
      facets.foldl (fun acc (_, L) => acc + L iF jF * 2048) 0
    else if a == 0 then
      let bIdx := b - 1
      base.getG3 bIdx i j - (if i == j then base.gSh.getNat bIdx else 0) -
      (if useClip then (k0Num32.getNat bIdx * 1024) * gam20 iF jF else 0)
    else if b == 0 then
      let aIdx := a - 1
      base.getG3 aIdx i j - (if i == j then base.gSh.getNat aIdx else 0) -
      (if useClip then (k0Num32.getNat aIdx * 1024) * gam20 iF jF else 0)
    else
      let aIdx := a - 1; let bIdx := b - 1
      2 * (base.getS4 aIdx bIdx i j - (if i == j then base.getQab aIdx bIdx else 0)) +
      (if aIdx == bIdx then sig20 iF jF * 32768 - (if useClip then gam20 iF jF * 32768 else 0) else 0) +
      facets.foldl (fun acc (w, L) => acc + (w.getNat aIdx * w.getNat bIdx * 32768) * L iF jF) 0
  basePart + N p q

/-! #### 10.2 Generic Pure-`Init` Base-`B` Polynomial, Cauchy Product & `2×2` Kronecker Lemmas -/

private def sumNat (n : Nat) (f : Nat → Nat) : Nat :=
  match n with
  | 0 => 0
  | m + 1 => sumNat m f + f m

private def sumInt (n : Nat) (f : Nat → Int) : Int :=
  match n with
  | 0 => 0
  | m + 1 => sumInt m f + f m

private theorem sumNat_succ (n : Nat) (f : Nat → Nat) :
    sumNat (n + 1) f = sumNat n f + f n := rfl

private theorem sumInt_succ (n : Nat) (f : Nat → Int) :
    sumInt (n + 1) f = sumInt n f + f n := rfl

private theorem ofNat_add_eq (a b : Nat) :
    Int.ofNat (a + b) = Int.ofNat a + Int.ofNat b := rfl

private theorem ofNat_mul_eq (a b : Nat) :
    Int.ofNat (a * b) = Int.ofNat a * Int.ofNat b := rfl

private theorem ofNat_eq_cast (n : Nat) :
    Int.ofNat n = (n : Int) := rfl

private theorem sumNat_congr {n : Nat} {f g : Nat → Nat} (h : ∀ k, k < n → f k = g k) :
    sumNat n f = sumNat n g := by
  induction n with
  | zero => rfl
  | succ m ih =>
    unfold sumNat
    rw [ih (fun k hk => h k (by omega)), h m (by omega)]

private theorem sumNat_zero (n : Nat) : sumNat n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => unfold sumNat; rw [ih]

private theorem sumNat_add (n : Nat) (f g : Nat → Nat) :
    sumNat n (fun k => f k + g k) = sumNat n f + sumNat n g := by
  induction n with
  | zero => rfl
  | succ m ih => unfold sumNat; rw [ih]; omega

private theorem sumNat_mul_left (n c : Nat) (f : Nat → Nat) :
    sumNat n (fun k => c * f k) = c * sumNat n f := by
  induction n with
  | zero => simp [sumNat]
  | succ m ih => unfold sumNat; rw [ih, Nat.mul_add]

private theorem sumNat_mul_right (n c : Nat) (f : Nat → Nat) :
    sumNat n (fun k => f k * c) = sumNat n f * c := by
  induction n with
  | zero => simp [sumNat]
  | succ m ih => unfold sumNat; rw [ih, Nat.add_mul]

private theorem sumNat_le {n : Nat} {f g : Nat → Nat} (h : ∀ k, k < n → f k ≤ g k) :
    sumNat n f ≤ sumNat n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ m ih =>
    unfold sumNat
    exact Nat.add_le_add (ih (fun k hk => h k (by omega))) (h m (by omega))

private theorem sumNat_const (n c : Nat) : sumNat n (fun _ => c) = n * c := by
  induction n with
  | zero => simp [sumNat]
  | succ m ih => unfold sumNat; rw [ih, Nat.succ_mul]

private theorem sumNat_single (n i0 v : Nat) (hi : i0 < n) :
    sumNat n (fun k => if k = i0 then v else 0) = v := by
  induction n with
  | zero => omega
  | succ m ih =>
    unfold sumNat
    by_cases h : m = i0
    · subst h
      rw [if_pos rfl, sumNat_congr (fun k hk => if_neg (by omega)), sumNat_zero, Nat.zero_add]
    · rw [if_neg h, Nat.add_zero]
      exact ih (by omega)

private theorem sumNat_add_split (m k : Nat) (f : Nat → Nat) :
    sumNat (m + k) f = sumNat m f + sumNat k (fun j => f (m + j)) := by
  induction k with
  | zero => simp [sumNat]
  | succ r ih =>
    rw [← Nat.add_assoc, sumNat_succ, sumNat_succ, ih, Nat.add_assoc]

private theorem sumNat_baseB_lt (B : Nat) :
    ∀ (n : Nat) (f : Nat → Nat), (∀ k, k < n → f k < B) →
      sumNat n (fun k => f k * B ^ k) < B ^ n := by
  intro n
  induction n with
  | zero => intro _ _; unfold sumNat; exact Nat.zero_lt_one
  | succ m ih =>
    intro f hf
    unfold sumNat
    have h1 := ih f (fun k hk => hf k (by omega))
    have h2 : f m + 1 ≤ B := hf m (by omega)
    have h3 : (f m + 1) * B ^ m ≤ B * B ^ m := Nat.mul_le_mul_right (B ^ m) h2
    have h4 : B ^ (m + 1) = B * B ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [Nat.add_mul, Nat.one_mul] at h3
    rw [h4]
    omega

private theorem sumNat_baseB_extract (B : Nat) (hB : 0 < B) :
    ∀ (n : Nat) (f : Nat → Nat), (∀ k, k < n → f k < B) →
      ∀ j, j < n → (sumNat n (fun k => f k * B ^ k) / B ^ j) % B = f j := by
  intro n
  induction n with
  | zero => intro _ _ j hj; omega
  | succ m ih =>
    intro f hf j hj
    unfold sumNat
    by_cases hjm : j = m
    · subst hjm
      have hlt := sumNat_baseB_lt B j f (fun k hk => hf k (by omega))
      have hpos : 0 < B ^ j := Nat.pow_pos hB
      rw [Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hlt, Nat.zero_add,
          Nat.mod_eq_of_lt (hf j (by omega))]
    · have hlt_j : j < m := by omega
      have hpow : B ^ m = (B ^ (m - j - 1) * B) * B ^ j := by
        rw [← Nat.pow_succ, ← Nat.pow_add]
        congr 1; omega
      have hpos : 0 < B ^ j := Nat.pow_pos hB
      rw [hpow, ← Nat.mul_assoc, Nat.add_mul_div_right _ _ hpos,
          ← Nat.mul_assoc, Nat.add_mul_mod_self_right]
      exact ih f (fun k hk => hf k (by omega)) j hlt_j

private def convNat (La Lb : Nat) (a b : Nat → Nat) (k : Nat) : Nat :=
  sumNat La (fun i => if i ≤ k ∧ k - i < Lb then a i * b (k - i) else 0)

private theorem polyMul_eq_conv (B La Lb : Nat) (a b : Nat → Nat) :
    sumNat La (fun i => a i * B ^ i) * sumNat Lb (fun j => b j * B ^ j) =
      sumNat (La + Lb) (fun k => convNat La Lb a b k * B ^ k) := by
  induction La with
  | zero =>
    simp only [sumNat, Nat.zero_mul, Nat.zero_add]
    symm
    have hz : ∀ k, k < Lb → convNat 0 Lb a b k * B ^ k = 0 := fun k _ => by
      unfold convNat; simp [sumNat]
    rw [sumNat_congr hz, sumNat_zero]
  | succ m ih =>
    rw [sumNat_succ, Nat.add_mul, ih]
    have hsplit : sumNat (m + 1 + Lb) (fun k => convNat (m + 1) Lb a b k * B ^ k) =
        sumNat (m + Lb) (fun k => convNat m Lb a b k * B ^ k) +
        sumNat Lb (fun j => a m * b j * B ^ (m + j)) := by
      have hconv_step : ∀ k, convNat (m + 1) Lb a b k =
          convNat m Lb a b k + (if m ≤ k ∧ k - m < Lb then a m * b (k - m) else 0) :=
        fun _ => rfl
      rw [sumNat_congr (fun k _ => by rw [hconv_step k, Nat.add_mul]), sumNat_add]
      have htop0 : convNat m Lb a b (m + Lb) = 0 := by
        unfold convNat
        rw [sumNat_congr (fun i hi => by
          have : ¬ (i ≤ m + Lb ∧ m + Lb - i < Lb) := by omega
          rw [if_neg this]), sumNat_zero]
      have hl : sumNat (m + 1 + Lb) (fun k => convNat m Lb a b k * B ^ k) =
          sumNat (m + Lb) (fun k => convNat m Lb a b k * B ^ k) := by
        rw [show m + 1 + Lb = (m + Lb) + 1 by omega, sumNat_succ, htop0, Nat.zero_mul, Nat.add_zero]
      have hr : sumNat (m + 1 + Lb) (fun k => (if m ≤ k ∧ k - m < Lb then a m * b (k - m) else 0) * B ^ k) =
          sumNat Lb (fun j => a m * b j * B ^ (m + j)) := by
        rw [show m + 1 + Lb = m + (Lb + 1) by omega, sumNat_add_split m (Lb + 1)]
        have hz : sumNat m (fun k => (if m ≤ k ∧ k - m < Lb then a m * b (k - m) else 0) * B ^ k) = 0 := by
          rw [sumNat_congr (fun k hk => by
            have : ¬ (m ≤ k ∧ k - m < Lb) := by omega
            rw [if_neg this, Nat.zero_mul]), sumNat_zero]
        rw [hz, Nat.zero_add, sumNat_succ]
        have hlast : ¬ (m ≤ m + Lb ∧ m + Lb - m < Lb) := by omega
        rw [if_neg hlast, Nat.zero_mul, Nat.add_zero]
        apply sumNat_congr; intro j hj
        have hok : m ≤ m + j ∧ m + j - m < Lb := by omega
        rw [if_pos hok, Nat.add_sub_cancel_left]
      rw [hl, hr]
    rw [hsplit]
    congr 1
    rw [← sumNat_mul_left]
    apply sumNat_congr; intro j _
    rw [Nat.pow_add, Nat.mul_assoc (a m) (B ^ m), Nat.mul_comm (B ^ m) (b j * B ^ j),
        ← Nat.mul_assoc (a m) (b j * B ^ j) (B ^ m), ← Nat.mul_assoc (a m) (b j) (B ^ j),
        Nat.mul_assoc (a m * b j) (B ^ j) (B ^ m), Nat.mul_comm (B ^ j) (B ^ m)]

private theorem convNat_le_of_bound (La Lb M1 M2 : Nat) (a b : Nat → Nat)
    (ha : ∀ i, i < La → a i ≤ M1) (hb : ∀ j, j < Lb → b j ≤ M2) (k : Nat) :
    convNat La Lb a b k ≤ Lb * (M1 * M2) := by
  -- Re-index over `j = k - i < Lb`!
  unfold convNat
  have hre : sumNat La (fun i => if i ≤ k ∧ k - i < Lb then a i * b (k - i) else 0) ≤
      sumNat Lb (fun j => if j ≤ k ∧ k - j < La then a (k - j) * b j else 0) := by
    induction La with
    | zero => simp [sumNat]
    | succ m ih =>
      rw [sumNat_succ]
      have h1 := ih (fun i hi => ha i (by omega))
      by_cases hmk : m ≤ k ∧ k - m < Lb
      · have hsplit :
            sumNat Lb (fun j => if j ≤ k ∧ k - j < m + 1 then a (k - j) * b j else 0) =
            sumNat Lb (fun j => if j ≤ k ∧ k - j < m then a (k - j) * b j else 0) +
            sumNat Lb (fun j => if j = k - m then a m * b (k - m) else 0) := by
          rw [← sumNat_add]
          apply sumNat_congr; intro j hj
          by_cases hjm : j = k - m
          · subst hjm
            have hlt : k - m ≤ k ∧ k - (k - m) < m + 1 := by omega
            have hnot : ¬ (k - m ≤ k ∧ k - (k - m) < m) := by omega
            have hkm : k - (k - m) = m := by omega
            rw [if_pos hlt, if_neg hnot, if_pos rfl, hkm, Nat.zero_add]
          · have hiff : (j ≤ k ∧ k - j < m + 1) ↔ (j ≤ k ∧ k - j < m) := by omega
            simp only [hjm, ↓reduceIte, Nat.add_zero]
            by_cases hc : j ≤ k ∧ k - j < m
            · rw [if_pos (hiff.mpr hc), if_pos hc]
            · rw [if_neg (fun h => hc (hiff.mp h)), if_neg hc]
        rw [if_pos hmk, hsplit, sumNat_single Lb (k - m) _ hmk.2]
        exact Nat.add_le_add_right h1 _
      · rw [if_neg hmk, Nat.add_zero]
        refine Nat.le_trans h1 (sumNat_le fun j hj => ?_)
        by_cases hc : j ≤ k ∧ k - j < m
        · rw [if_pos hc, if_pos ⟨hc.1, by omega⟩]; exact Nat.le_refl _
        · rw [if_neg hc]; exact Nat.zero_le _
  refine Nat.le_trans hre ?_
  have hterm : sumNat Lb (fun j => if j ≤ k ∧ k - j < La then a (k - j) * b j else 0) ≤
      sumNat Lb (fun _ => M1 * M2) := by
    apply sumNat_le; intro j hj
    by_cases hc : j ≤ k ∧ k - j < La
    · rw [if_pos hc]; exact Nat.mul_le_mul (ha (k - j) hc.2) (hb j hj)
    · rw [if_neg hc]; exact Nat.zero_le _
  rw [sumNat_const] at hterm
  exact hterm

/-- Unified exact `2 × 2` Kronecker GMP multiplication theorem (proves BOTH `Aᵀ A` and `Rᵀ R`!). -/
private theorem kronecker2x2_spec
    (B L M : Nat) (hB : 0 < B) (hL : 0 < L)
    (u0 u1 v0 v1 : Nat → Nat)
    (hu0 : ∀ t, t < L → u0 t ≤ M) (hu1 : ∀ t, t < L → u1 t ≤ M)
    (hv0 : ∀ t, t < L → v0 t ≤ M) (hv1 : ∀ t, t < L → v1 t ≤ M)
    (hcarry : L * (M * M) < B) :
    let rev0 := sumNat L (fun t => u0 (L - 1 - t) * B ^ t)
    let rev1 := sumNat L (fun t => u1 (L - 1 - t) * B ^ t)
    let fwd0 := sumNat L (fun t => v0 t * B ^ t)
    let fwd1 := sumNat L (fun t => v1 t * B ^ t)
    let sP := B ^ L
    let sQ := B ^ (3 * L)
    let sh := B ^ (L - 1)
    let a2 := rev0 + rev1 * sP
    let b2 := fwd0 + fwd1 * sQ
    let prod := a2 * b2
    let q0 := (prod % sQ) / sh
    let q1 := (prod / sQ) / sh
    q0 % B = sumNat L (fun t => u0 t * v0 t) ∧
    (q0 / sP) % B = sumNat L (fun t => u1 t * v0 t) ∧
    q1 % B = sumNat L (fun t => u0 t * v1 t) ∧
    (q1 / sP) % B = sumNat L (fun t => u1 t * v1 t) := by
  intro rev0 rev1 fwd0 fwd1 sP sQ sh a2 b2 prod q0 q1
  let aComb : Nat → Nat := fun i => if i < L then u0 (L - 1 - i) else u1 (2 * L - 1 - i)
  have ha2_eq : a2 = sumNat (2 * L) (fun i => aComb i * B ^ i) := by
    rw [show 2 * L = L + L by omega, sumNat_add_split L L]
    dsimp only [a2, rev0, rev1, sP]
    congr 1
    · apply sumNat_congr; intro t ht; dsimp only [aComb]; rw [if_pos ht]
    · rw [← sumNat_mul_right]
      apply sumNat_congr; intro t ht
      dsimp only [aComb]
      have hge : ¬ (L + t < L) := by omega
      rw [if_neg hge, show 2 * L - 1 - (L + t) = L - 1 - t by omega,
          Nat.mul_assoc, ← Nat.pow_add, Nat.add_comm t L]
  have haComb_le : ∀ i, i < 2 * L → aComb i ≤ M := by
    intro i hi; dsimp only [aComb]
    by_cases h : i < L
    · rw [if_pos h]; exact hu0 _ (by omega)
    · rw [if_neg h]; exact hu1 _ (by omega)
  have hsingle : ∀ (v : Nat → Nat), (∀ t, t < L → v t ≤ M) →
      let fwd := sumNat L (fun t => v t * B ^ t)
      a2 * fwd < sQ ∧
      ((a2 * fwd) / sh) % B = sumNat L (fun t => u0 t * v t) ∧
      (((a2 * fwd) / sh) / sP) % B = sumNat L (fun t => u1 t * v t) := by
    intro v hv fwd
    have hmul : a2 * fwd = sumNat (3 * L) (fun k => convNat (2 * L) L aComb v k * B ^ k) := by
      rw [ha2_eq, show 3 * L = 2 * L + L by omega]
      exact polyMul_eq_conv B (2 * L) L aComb v
    have hcb : ∀ k, k < 3 * L → convNat (2 * L) L aComb v k < B := fun k _ =>
      Nat.lt_of_le_of_lt (convNat_le_of_bound (2 * L) L M M aComb v haComb_le hv k) hcarry
    have hlt : a2 * fwd < sQ := by
      rw [hmul]; exact sumNat_baseB_lt B (3 * L) _ hcb
    have hrev_sum : ∀ (g : Nat → Nat), sumNat L (fun t => g (L - 1 - t)) = sumNat L g := by
      intro g
      have hgen : ∀ n, n ≤ L →
          sumNat n (fun t => g (L - 1 - t)) = sumNat n (fun t => g (L - n + t)) := by
        intro n hn
        induction n with
        | zero => rfl
        | succ r ihr =>
          have h1 : sumNat (r + 1) (fun t => g (L - 1 - t)) =
              sumNat r (fun t => g (L - 1 - t)) + g (L - 1 - r) := rfl
          rw [h1, ihr (by omega)]
          have h2 : sumNat (r + 1) (fun t => g (L - (r + 1) + t)) =
              g (L - (r + 1) + 0) + sumNat r (fun t => g (L - (r + 1) + (t + 1))) := by
            have hadd := sumNat_add_split 1 r (fun t => g (L - (1 + r) + t))
            have h1r : r + 1 = 1 + r := by omega
            rw [h1r, hadd]
            rw [sumNat_succ, show sumNat 0 _ = 0 from rfl, Nat.zero_add]
            congr 1; apply sumNat_congr; intro t _; congr 1; omega
          rw [h2, Nat.add_comm]
          congr 1
          · congr 1; omega
          · apply sumNat_congr; intro t _; congr 1; omega
      have hL0 := hgen L (Nat.le_refl L)
      rw [Nat.sub_self] at hL0
      simpa using hL0
    have hd0 : ((a2 * fwd) / sh) % B = sumNat L (fun t => u0 t * v t) := by
      rw [hmul]
      have he := sumNat_baseB_extract B hB (3 * L) _ hcb (L - 1) (by omega)
      rw [he]
      unfold convNat
      rw [show 2 * L = L + L by omega, sumNat_add_split L L]
      have hhi : sumNat L (fun j => if L + j ≤ L - 1 ∧ L - 1 - (L + j) < L then aComb (L + j) * v (L - 1 - (L + j)) else 0) = 0 := by
        rw [sumNat_congr (fun j _ => if_neg (by omega)), sumNat_zero]
      rw [hhi, Nat.add_zero]
      have hlo : sumNat L (fun i => if i ≤ L - 1 ∧ L - 1 - i < L then aComb i * v (L - 1 - i) else 0) =
          sumNat L (fun i => u0 (L - 1 - i) * v (L - 1 - i)) := by
        apply sumNat_congr; intro i hi
        rw [if_pos (by omega)]; dsimp only [aComb]; rw [if_pos hi]
      rw [hlo]
      exact hrev_sum (fun t => u0 t * v t)
    have hd1 : (((a2 * fwd) / sh) / sP) % B = sumNat L (fun t => u1 t * v t) := by
      rw [Nat.div_div_eq_div_mul]
      have hpow : sh * sP = B ^ (2 * L - 1) := by
        dsimp only [sh, sP]; rw [← Nat.pow_add]; congr 1; omega
      rw [hpow, hmul]
      have he := sumNat_baseB_extract B hB (3 * L) _ hcb (2 * L - 1) (by omega)
      rw [he]
      unfold convNat
      have h2L : 2 * L = L + L := by omega
      rw [h2L, sumNat_add_split L L]
      have hlo : sumNat L (fun i => if i ≤ L + L - 1 ∧ L + L - 1 - i < L then aComb i * v (L + L - 1 - i) else 0) = 0 := by
        rw [sumNat_congr (fun i hi => if_neg (by omega)), sumNat_zero]
      rw [hlo, Nat.zero_add]
      have hhi : sumNat L (fun j => if L + j ≤ L + L - 1 ∧ L + L - 1 - (L + j) < L then aComb (L + j) * v (L + L - 1 - (L + j)) else 0) =
          sumNat L (fun j => u1 (L - 1 - j) * v (L - 1 - j)) := by
        apply sumNat_congr; intro j hj
        rw [if_pos (by omega)]
        dsimp only [aComb]
        have hge : ¬ (L + j < L) := by omega
        rw [if_neg hge, show 2 * L - 1 - (L + j) = L - 1 - j by omega, show L + L - 1 - (L + j) = L - 1 - j by omega]
      rw [hhi]
      exact hrev_sum (fun t => u1 t * v t)
    exact ⟨hlt, hd0, hd1⟩
  rcases hsingle v0 hv0 with ⟨hlt0, h00, h10⟩
  rcases hsingle v1 hv1 with ⟨_, h01, h11⟩
  have hprod : prod = a2 * fwd0 + (a2 * fwd1) * sQ := by
    dsimp only [prod, b2]; rw [Nat.mul_add, Nat.mul_assoc]
  have hsQ_pos : 0 < sQ := Nat.pow_pos hB
  have hmod : prod % sQ = a2 * fwd0 := by
    rw [hprod, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hlt0]
  have hdiv : prod / sQ = a2 * fwd1 := by
    rw [hprod, Nat.add_mul_div_right _ _ hsQ_pos, Nat.div_eq_of_lt hlt0, Nat.zero_add]
  dsimp only [q0, q1]
  rw [hmod, hdiv]
  exact ⟨h00, h10, h01, h11⟩

/-! #### 10.3 `Int` Helpers, `sumInt` & `List.finRange` Bridge -/

private theorem sumInt_congr {n : Nat} {f g : Nat → Int} (h : ∀ k, k < n → f k = g k) :
    sumInt n f = sumInt n g := by
  induction n with
  | zero => rfl
  | succ m ih => unfold sumInt; rw [ih (fun k hk => h k (by omega)), h m (by omega)]

private theorem sumInt_zero (n : Nat) : sumInt n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => unfold sumInt; rw [ih]; rfl

private theorem sumInt_add (n : Nat) (f g : Nat → Int) :
    sumInt n (fun k => f k + g k) = sumInt n f + sumInt n g := by
  induction n with
  | zero => rfl
  | succ m ih => unfold sumInt; rw [ih]; omega

private theorem sumInt_sub (n : Nat) (f g : Nat → Int) :
    sumInt n (fun k => f k - g k) = sumInt n f - sumInt n g := by
  induction n with
  | zero => rfl
  | succ m ih => unfold sumInt; rw [ih]; omega

private theorem sumInt_ofNat (n : Nat) (f : Nat → Nat) :
    Int.ofNat (sumNat n f) = sumInt n (fun k => Int.ofNat (f k)) := by
  induction n with
  | zero => rfl
  | succ m ih => rw [sumNat_succ, sumInt_succ, ofNat_add_eq, ih]

private theorem sumInt_eq_foldl_finRange (n : Nat) (f : Fin n → Int) :
    (List.finRange n).foldl (fun acc i => acc + f i) 0 =
      sumInt n (fun k => if h : k < n then f ⟨k, h⟩ else 0) := by
  induction n with
  | zero => simp [List.finRange, sumInt]
  | succ m ih =>
    rw [List.finRange_succ_last, List.foldl_append, List.foldl_cons, List.foldl_nil]
    have hmap : ∀ (l : List (Fin m)) (init : Int),
        (l.map Fin.castSucc).foldl (fun acc i => acc + f i) init =
          l.foldl (fun acc i => acc + f ⟨i.val, by omega⟩) init := by
      intro l
      induction l with
      | nil => intro _; rfl
      | cons a tl ihl => intro init; simp only [List.map_cons, List.foldl_cons]; exact ihl _
    rw [hmap (List.finRange m) 0, ih (fun i => f ⟨i.val, by omega⟩)]
    rw [sumInt_succ]
    simp only [Nat.lt_succ_self, dite_true]
    congr 1
    apply sumInt_congr; intro k hk
    have hk' : k < m + 1 := by omega
    simp only [hk, hk', dite_true]

private theorem shifted_dot_int (L S : Nat) (u v : Nat → Nat) :
    Int.ofNat (sumNat L (fun t => u t * v t)) -
      Int.ofNat S * (Int.ofNat (sumNat L u) + Int.ofNat (sumNat L v)) +
      Int.ofNat (L * S * S) =
    sumInt L (fun t => (Int.ofNat (u t) - Int.ofNat S) * (Int.ofNat (v t) - Int.ofNat S)) := by
  induction L with
  | zero => simp [sumNat, sumInt]
  | succ m ih =>
    rw [sumNat_succ, sumNat_succ, sumNat_succ, sumInt_succ]
    have hL : (m + 1) * S * S = m * S * S + S * S := by
      rw [Nat.succ_mul, Nat.add_mul]
    rw [hL]
    simp only [ofNat_add_eq, ofNat_mul_eq] at ih ⊢
    have hexp :
        (Int.ofNat (u m) - Int.ofNat S) * (Int.ofNat (v m) - Int.ofNat S) =
        Int.ofNat (u m) * Int.ofNat (v m) - Int.ofNat S * (Int.ofNat (u m) + Int.ofNat (v m)) +
          Int.ofNat S * Int.ofNat S := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_add, Int.mul_comm (Int.ofNat (u m)) (Int.ofNat S)]
      omega
    simp only [Int.mul_add] at ih hexp ⊢
    rw [hexp, ← ih]
    omega

/-! #### 10.4 `matMulATA16Opt_spec` & `buildFacetPairs_spec` -/

private theorem ba_pows :
    ba_1 = BA_MASK ^ 1 ∧ ba_2 = BA_MASK ^ 2 ∧ ba_3 = BA_MASK ^ 3 ∧ ba_4 = BA_MASK ^ 4 ∧
    ba_5 = BA_MASK ^ 5 ∧ ba_6 = BA_MASK ^ 6 ∧ ba_7 = BA_MASK ^ 7 ∧ ba_8 = BA_MASK ^ 8 ∧
    ba_9 = BA_MASK ^ 9 ∧ ba_10 = BA_MASK ^ 10 ∧ ba_11 = BA_MASK ^ 11 ∧ ba_12 = BA_MASK ^ 12 ∧
    ba_13 = BA_MASK ^ 13 ∧ ba_14 = BA_MASK ^ 14 ∧ ba_15 = BA_MASK ^ 15 ∧
    BA_POW15 = BA_MASK ^ 15 ∧ BA_POW16 = BA_MASK ^ 16 ∧ BA_POW48 = BA_MASK ^ 48 := by
  decide +kernel

private def col19Digit (w k : Nat) : Nat :=
  (w / P19_1 ^ k) % P19_1

private theorem unpackACol19To44_spec {w : Nat} (hw : w < P19_16) :
    (∀ k, k < 16 → col19Digit w k < P19_1) ∧
    (unpackACol19To44 w).1 = sumNat 16 (fun k => col19Digit w k * BA_MASK ^ k) ∧
    (unpackACol19To44 w).2.1 = sumNat 16 (fun k => col19Digit w (15 - k) * BA_MASK ^ k) ∧
    (unpackACol19To44 w).2.2 = Int.ofNat (sumNat 16 (fun k => col19Digit w k)) - 16 * SA_INT := by
  have hd_lt : ∀ k, k < 16 → col19Digit w k < P19_1 := fun k _ =>
    Nat.mod_lt _ (by decide +kernel)
  have hsplit_dig :
      let wLo8 := w % P19_8;   let wHi8 := w / P19_8
      let w04 := wLo8 % P19_4; let w48 := wLo8 / P19_4
      let w8c := wHi8 % P19_4; let wcf := wHi8 / P19_4
      let w02 := w04 % P19_2;  let w24 := w04 / P19_2
      let w46 := w48 % P19_2;  let w68 := w48 / P19_2
      let w8a := w8c % P19_2;  let wac := w8c / P19_2
      let wce := wcf % P19_2;  let wef := wcf / P19_2
      w02 % P19_1 = col19Digit w 0 ∧ w02 / P19_1 = col19Digit w 1 ∧
      w24 % P19_1 = col19Digit w 2 ∧ w24 / P19_1 = col19Digit w 3 ∧
      w46 % P19_1 = col19Digit w 4 ∧ w46 / P19_1 = col19Digit w 5 ∧
      w68 % P19_1 = col19Digit w 6 ∧ w68 / P19_1 = col19Digit w 7 ∧
      w8a % P19_1 = col19Digit w 8 ∧ w8a / P19_1 = col19Digit w 9 ∧
      wac % P19_1 = col19Digit w 10 ∧ wac / P19_1 = col19Digit w 11 ∧
      wce % P19_1 = col19Digit w 12 ∧ wce / P19_1 = col19Digit w 13 ∧
      wef % P19_1 = col19Digit w 14 ∧ wef / P19_1 = col19Digit w 15 := by
    have hp : P19_2 = P19_1 ^ 2 ∧ P19_4 = P19_1 ^ 4 ∧ P19_8 = P19_1 ^ 8 ∧ P19_16 = P19_1 ^ 16 := by
      decide +kernel
    have hbase : w = sumNat 16 (fun k => col19Digit w k * P19_1 ^ k) := by
      have hrec : ∀ (n x : Nat), x < P19_1 ^ n → x = sumNat n (fun k => ((x / P19_1 ^ k) % P19_1) * P19_1 ^ k) := by
        intro n
        induction n with
        | zero => intro x hx; unfold sumNat; rw [Nat.pow_zero] at hx; omega
        | succ m ih =>
          intro x hx
          have hq : x / P19_1 ^ m < P19_1 := by
            rw [Nat.pow_succ] at hx
            exact Nat.div_lt_of_lt_mul hx
          have hdm := Nat.div_add_mod x (P19_1 ^ m)
          have hrem_lt : x % P19_1 ^ m < P19_1 ^ m := Nat.mod_lt _ (Nat.pow_pos (by decide +kernel))
          have hsub := ih (x % P19_1 ^ m) hrem_lt
          unfold sumNat
          have hcon : sumNat m (fun k => ((x / P19_1 ^ k) % P19_1) * P19_1 ^ k) =
              sumNat m (fun k => (((x % P19_1 ^ m) / P19_1 ^ k) % P19_1) * P19_1 ^ k) := by
            apply sumNat_congr; intro k hk
            congr 1
            have hpow : P19_1 ^ m = (P19_1 ^ (m - k - 1) * P19_1) * P19_1 ^ k := by
              rw [← Nat.pow_succ, ← Nat.pow_add]; congr 1; omega
            have hx_eq : x = x % P19_1 ^ m + (x / P19_1 ^ m) * P19_1 ^ m := by
              rw [Nat.mul_comm, Nat.add_comm]; exact hdm.symm
            have hmod_step : ((x % P19_1 ^ m + (x / P19_1 ^ m) * P19_1 ^ m) / P19_1 ^ k) % P19_1 =
                ((x % P19_1 ^ m) / P19_1 ^ k) % P19_1 := by
              rw [hpow, ← Nat.mul_assoc, Nat.add_mul_div_right _ _ (Nat.pow_pos (by decide +kernel)),
                  ← Nat.mul_assoc, Nat.add_mul_mod_self_right]
            rw [← hmod_step, ← hx_eq]
          rw [hcon, ← hsub, Nat.mod_eq_of_lt hq, Nat.mul_comm (x / P19_1 ^ m)]
          rw [Nat.add_comm]; exact hdm.symm
      rw [hp.2.2.2] at hw
      exact hrec 16 w hw
    -- Express every binary-split quotient/remainder directly from `hbase` via `sumNat_baseB_lt`!
    have hsplit_pow : ∀ (n m : Nat) (g : Nat → Nat), (∀ k, k < n + m → g k < P19_1) →
        sumNat (n + m) (fun k => g k * P19_1 ^ k) % P19_1 ^ n = sumNat n (fun k => g k * P19_1 ^ k) ∧
        sumNat (n + m) (fun k => g k * P19_1 ^ k) / P19_1 ^ n = sumNat m (fun k => g (n + k) * P19_1 ^ k) := by
      intro n m g hg
      rw [sumNat_add_split n m]
      have hhi : sumNat m (fun j => g (n + j) * P19_1 ^ (n + j)) =
          sumNat m (fun j => g (n + j) * P19_1 ^ j) * P19_1 ^ n := by
        rw [← sumNat_mul_right]
        apply sumNat_congr; intro j _; rw [Nat.pow_add, Nat.mul_comm (P19_1 ^ n), Nat.mul_assoc]
      have hlo_lt := sumNat_baseB_lt P19_1 n g (fun k hk => hg k (by omega))
      have hp_pos : 0 < P19_1 ^ n := Nat.pow_pos (by decide +kernel)
      rw [hhi, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hlo_lt,
          Nat.add_mul_div_right _ _ hp_pos, Nat.div_eq_of_lt hlo_lt, Nat.zero_add]
      exact ⟨rfl, rfl⟩
    have s8 := hsplit_pow 8 8 (col19Digit w) hd_lt
    rw [← hbase, ← hp.2.2.1] at s8
    have s04 := hsplit_pow 4 4 (col19Digit w) (fun k hk => hd_lt k (by omega))
    have s8c := hsplit_pow 4 4 (fun k => col19Digit w (8 + k)) (fun k hk => hd_lt (8 + k) (by omega))
    rw [← s8.1, ← hp.2.1] at s04; rw [← s8.2, ← hp.2.1] at s8c
    have s02 := hsplit_pow 2 2 (col19Digit w) (fun k hk => hd_lt k (by omega))
    have s46 := hsplit_pow 2 2 (fun k => col19Digit w (4 + k)) (fun k hk => hd_lt (4 + k) (by omega))
    have s8a := hsplit_pow 2 2 (fun k => col19Digit w (8 + k)) (fun k hk => hd_lt (8 + k) (by omega))
    have sce := hsplit_pow 2 2 (fun k => col19Digit w (12 + k)) (fun k hk => hd_lt (12 + k) (by omega))
    have hs8c2 : sumNat 4 (fun k => col19Digit w (8 + (4 + k)) * P19_1 ^ k) =
        sumNat 4 (fun k => col19Digit w (12 + k) * P19_1 ^ k) :=
      sumNat_congr (fun k _ => by congr 2; omega)
    rw [hs8c2] at s8c
    rw [← s04.1, ← hp.1] at s02; rw [← s04.2, ← hp.1] at s46
    rw [← s8c.1, ← hp.1] at s8a; rw [← s8c.2, ← hp.1] at sce
    have sPair : ∀ (a b : Nat), a < P19_1 → b < P19_1 →
        (sumNat 2 (fun k => (if k = 0 then a else b) * P19_1 ^ k)) % P19_1 = a ∧
        (sumNat 2 (fun k => (if k = 0 then a else b) * P19_1 ^ k)) / P19_1 = b := by
      intro a b ha hb
      rw [sumNat_succ, sumNat_succ, show sumNat 0 _ = 0 from rfl]
      simp only [Nat.zero_add, Nat.pow_zero, Nat.mul_one, Nat.pow_one, ↓reduceIte,
        show ¬ (1 = 0) by omega]
      have hpos : 0 < P19_1 := by decide +kernel
      rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha,
          Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt ha, Nat.zero_add]
      exact ⟨rfl, rfl⟩
    have p2 : ∀ (off : Nat), off + 2 ≤ 16 →
        sumNat 2 (fun k => col19Digit w (off + k) * P19_1 ^ k) % P19_1 = col19Digit w off ∧
        sumNat 2 (fun k => col19Digit w (off + k) * P19_1 ^ k) / P19_1 = col19Digit w (off + 1) := by
      intro off hoff
      have heq : sumNat 2 (fun k => col19Digit w (off + k) * P19_1 ^ k) =
          sumNat 2 (fun k => (if k = 0 then col19Digit w off else col19Digit w (off + 1)) * P19_1 ^ k) := by
        apply sumNat_congr; intro k hk
        cases k with
        | zero => simp
        | succ k' =>
          have hk' : k' = 0 := by omega
          subst hk'; simp
      rw [heq]; exact sPair _ _ (hd_lt off (by omega)) (hd_lt (off + 1) (by omega))
    have q0 := p2 0 (by omega); have q2 := p2 2 (by omega)
    have q4 := p2 4 (by omega); have q6 := p2 6 (by omega)
    have q8 := p2 8 (by omega); have q10 := p2 10 (by omega)
    have q12 := p2 12 (by omega); have q14 := p2 14 (by omega)
    dsimp only
    rw [s02.1, s02.2, s46.1, s46.2, s8a.1, s8a.2, sce.1, sce.2]
    exact ⟨q0.1, q0.2, q2.1, q2.2, q4.1, q4.2, q6.1, q6.2,
           q8.1, q8.2, q10.1, q10.2, q12.1, q12.2, q14.1, q14.2⟩
  rcases hsplit_dig with ⟨e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15⟩
  have hba := ba_pows
  unfold unpackACol19To44
  dsimp only
  rw [e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15]
  have hsum16 : ∀ f : Nat → Nat, sumNat 16 f =
      f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 +
      f 8 + f 9 + f 10 + f 11 + f 12 + f 13 + f 14 + f 15 := fun _ => by
    simp only [sumNat, Nat.zero_add]
  refine ⟨hd_lt, ?_, ?_, ?_⟩
  · rw [hsum16, hba.1, hba.2.1, hba.2.2.1, hba.2.2.2.1, hba.2.2.2.2.1, hba.2.2.2.2.2.1,
        hba.2.2.2.2.2.2.1, hba.2.2.2.2.2.2.2.1, hba.2.2.2.2.2.2.2.2.1, hba.2.2.2.2.2.2.2.2.2.1,
        hba.2.2.2.2.2.2.2.2.2.2.1, hba.2.2.2.2.2.2.2.2.2.2.2.1, hba.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hba.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hba.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        Nat.pow_zero, Nat.mul_one]
  · rw [hsum16, hba.1, hba.2.1, hba.2.2.1, hba.2.2.2.1, hba.2.2.2.2.1, hba.2.2.2.2.2.1,
        hba.2.2.2.2.2.2.1, hba.2.2.2.2.2.2.2.1, hba.2.2.2.2.2.2.2.2.1, hba.2.2.2.2.2.2.2.2.2.1,
        hba.2.2.2.2.2.2.2.2.2.2.1, hba.2.2.2.2.2.2.2.2.2.2.2.1, hba.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hba.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hba.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        Nat.pow_zero, Nat.mul_one]
  · rw [hsum16]

private theorem vec16_get_set {α : Type} (v : Vec16 α) (i j : Nat) (x : α) (hi : i < 16) (hj : j < 16) :
    (v.set i x).get j = if j = i then x else v.get j := by
  cases v
  match i, j with
  | 0, 0 | 1, 1 | 2, 2 | 3, 3 | 4, 4 | 5, 5 | 6, 6 | 7, 7
  | 8, 8 | 9, 9 | 10, 10 | 11, 11 | 12, 12 | 13, 13 | 14, 14 | 15, 15 => rfl
  | 0, 1 | 0, 2 | 0, 3 | 0, 4 | 0, 5 | 0, 6 | 0, 7 | 0, 8 | 0, 9 | 0, 10 | 0, 11 | 0, 12 | 0, 13 | 0, 14 | 0, 15 => rfl
  | 1, 0 | 1, 2 | 1, 3 | 1, 4 | 1, 5 | 1, 6 | 1, 7 | 1, 8 | 1, 9 | 1, 10 | 1, 11 | 1, 12 | 1, 13 | 1, 14 | 1, 15 => rfl
  | 2, 0 | 2, 1 | 2, 3 | 2, 4 | 2, 5 | 2, 6 | 2, 7 | 2, 8 | 2, 9 | 2, 10 | 2, 11 | 2, 12 | 2, 13 | 2, 14 | 2, 15 => rfl
  | 3, 0 | 3, 1 | 3, 2 | 3, 4 | 3, 5 | 3, 6 | 3, 7 | 3, 8 | 3, 9 | 3, 10 | 3, 11 | 3, 12 | 3, 13 | 3, 14 | 3, 15 => rfl
  | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 5 | 4, 6 | 4, 7 | 4, 8 | 4, 9 | 4, 10 | 4, 11 | 4, 12 | 4, 13 | 4, 14 | 4, 15 => rfl
  | 5, 0 | 5, 1 | 5, 2 | 5, 3 | 5, 4 | 5, 6 | 5, 7 | 5, 8 | 5, 9 | 5, 10 | 5, 11 | 5, 12 | 5, 13 | 5, 14 | 5, 15 => rfl
  | 6, 0 | 6, 1 | 6, 2 | 6, 3 | 6, 4 | 6, 5 | 6, 7 | 6, 8 | 6, 9 | 6, 10 | 6, 11 | 6, 12 | 6, 13 | 6, 14 | 6, 15 => rfl
  | 7, 0 | 7, 1 | 7, 2 | 7, 3 | 7, 4 | 7, 5 | 7, 6 | 7, 8 | 7, 9 | 7, 10 | 7, 11 | 7, 12 | 7, 13 | 7, 14 | 7, 15 => rfl
  | 8, 0 | 8, 1 | 8, 2 | 8, 3 | 8, 4 | 8, 5 | 8, 6 | 8, 7 | 8, 9 | 8, 10 | 8, 11 | 8, 12 | 8, 13 | 8, 14 | 8, 15 => rfl
  | 9, 0 | 9, 1 | 9, 2 | 9, 3 | 9, 4 | 9, 5 | 9, 6 | 9, 7 | 9, 8 | 9, 10 | 9, 11 | 9, 12 | 9, 13 | 9, 14 | 9, 15 => rfl
  | 10, 0 | 10, 1 | 10, 2 | 10, 3 | 10, 4 | 10, 5 | 10, 6 | 10, 7 | 10, 8 | 10, 9 | 10, 11 | 10, 12 | 10, 13 | 10, 14 | 10, 15 => rfl
  | 11, 0 | 11, 1 | 11, 2 | 11, 3 | 11, 4 | 11, 5 | 11, 6 | 11, 7 | 11, 8 | 11, 9 | 11, 10 | 11, 12 | 11, 13 | 11, 14 | 11, 15 => rfl
  | 12, 0 | 12, 1 | 12, 2 | 12, 3 | 12, 4 | 12, 5 | 12, 6 | 12, 7 | 12, 8 | 12, 9 | 12, 10 | 12, 11 | 12, 13 | 12, 14 | 12, 15 => rfl
  | 13, 0 | 13, 1 | 13, 2 | 13, 3 | 13, 4 | 13, 5 | 13, 6 | 13, 7 | 13, 8 | 13, 9 | 13, 10 | 13, 11 | 13, 12 | 13, 14 | 13, 15 => rfl
  | 14, 0 | 14, 1 | 14, 2 | 14, 3 | 14, 4 | 14, 5 | 14, 6 | 14, 7 | 14, 8 | 14, 9 | 14, 10 | 14, 11 | 14, 12 | 14, 13 | 14, 15 => rfl
  | 15, 0 | 15, 1 | 15, 2 | 15, 3 | 15, 4 | 15, 5 | 15, 6 | 15, 7 | 15, 8 | 15, 9 | 15, 10 | 15, 11 | 15, 12 | 15, 13 | 15, 14 => rfl
  | i + 16, _ => omega
  | _, j + 16 => omega

private theorem vec16_get_modify {α : Type} (v : Vec16 α) (i j : Nat) (f : α → α) (hi : i < 16) (hj : j < 16) :
    (v.modify i f).get j = if j = i then f (v.get j) else v.get j := by
  have heq : v.modify i f = v.set i (f (v.get i)) := by
    cases v
    match i with
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 => rfl
    | _ + 16 => omega
  rw [heq, vec16_get_set v i j _ hi hj]
  by_cases h : j = i
  · subst h; simp
  · simp [h]

private theorem vec16_get_map {α β : Type} (f : α → β) (v : Vec16 α) (i : Nat) (hi : i < 16) :
    (v.map f).get i = f (v.get i) := by
  cases v
  match i with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 => rfl
  | _ + 16 => omega

private theorem vec16_get_replicate {α : Type} (x : α) (i : Nat) (hi : i < 16) :
    (Vec16.replicate x).get i = x := by
  match i with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 => rfl
  | _ + 16 => omega

private theorem vec16IntToVec16I_getNat (v : Vec16 Int) (i : Nat) (hi : i < 16) :
    (vec16IntToVec16I v).getNat i = v.get i := by
  cases v
  match i with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 => rfl
  | _ + 16 => omega

private theorem vec17_get_modify {α : Type} (v : Vec17 α) (i j : Nat) (f : α → α) (hi : i < 17) (hj : j < 17) :
    (v.modify i f).get j = if j = i then f (v.get j) else v.get j := by
  cases v
  have h1 : ∀ a b : Nat, a < 17 → b < 17 → a = b ∨ a ≠ b := fun a b _ _ => Decidable.em (a = b)
  match i with
  | 0 => match j with | 0 => rfl | 1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16 => rfl | _+17 => omega
  | 1 => match j with | 1 => rfl | 0|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16 => rfl | _+17 => omega
  | 2 => match j with | 2 => rfl | 0|1|3|4|5|6|7|8|9|10|11|12|13|14|15|16 => rfl | _+17 => omega
  | 3 => match j with | 3 => rfl | 0|1|2|4|5|6|7|8|9|10|11|12|13|14|15|16 => rfl | _+17 => omega
  | 4 => match j with | 4 => rfl | 0|1|2|3|5|6|7|8|9|10|11|12|13|14|15|16 => rfl | _+17 => omega
  | 5 => match j with | 5 => rfl | 0|1|2|3|4|6|7|8|9|10|11|12|13|14|15|16 => rfl | _+17 => omega
  | 6 => match j with | 6 => rfl | 0|1|2|3|4|5|7|8|9|10|11|12|13|14|15|16 => rfl | _+17 => omega
  | 7 => match j with | 7 => rfl | 0|1|2|3|4|5|6|8|9|10|11|12|13|14|15|16 => rfl | _+17 => omega
  | 8 => match j with | 8 => rfl | 0|1|2|3|4|5|6|7|9|10|11|12|13|14|15|16 => rfl | _+17 => omega
  | 9 => match j with | 9 => rfl | 0|1|2|3|4|5|6|7|8|10|11|12|13|14|15|16 => rfl | _+17 => omega
  | 10 => match j with | 10 => rfl | 0|1|2|3|4|5|6|7|8|9|11|12|13|14|15|16 => rfl | _+17 => omega
  | 11 => match j with | 11 => rfl | 0|1|2|3|4|5|6|7|8|9|10|12|13|14|15|16 => rfl | _+17 => omega
  | 12 => match j with | 12 => rfl | 0|1|2|3|4|5|6|7|8|9|10|11|13|14|15|16 => rfl | _+17 => omega
  | 13 => match j with | 13 => rfl | 0|1|2|3|4|5|6|7|8|9|10|11|12|14|15|16 => rfl | _+17 => omega
  | 14 => match j with | 14 => rfl | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|15|16 => rfl | _+17 => omega
  | 15 => match j with | 15 => rfl | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|16 => rfl | _+17 => omega
  | 16 => match j with | 16 => rfl | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+17 => omega
  | _ + 17 => omega

private theorem vec17_get_replicate {α : Type} (x : α) (i : Nat) (hi : i < 17) :
    (Vec17.replicate x).get i = x := by
  match i with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16 => rfl
  | _ + 17 => omega

private theorem vec8_get_modify {α : Type} (v : Vec8 α) (i j : Nat) (f : α → α) (hi : i < 8) (hj : j < 8) :
    (v.modify i f).get j = if j = i then f (v.get j) else v.get j := by
  cases v
  match i with
  | 0 => match j with | 0 => rfl | 1|2|3|4|5|6|7 => rfl | _+8 => omega
  | 1 => match j with | 1 => rfl | 0|2|3|4|5|6|7 => rfl | _+8 => omega
  | 2 => match j with | 2 => rfl | 0|1|3|4|5|6|7 => rfl | _+8 => omega
  | 3 => match j with | 3 => rfl | 0|1|2|4|5|6|7 => rfl | _+8 => omega
  | 4 => match j with | 4 => rfl | 0|1|2|3|5|6|7 => rfl | _+8 => omega
  | 5 => match j with | 5 => rfl | 0|1|2|3|4|6|7 => rfl | _+8 => omega
  | 6 => match j with | 6 => rfl | 0|1|2|3|4|5|7 => rfl | _+8 => omega
  | 7 => match j with | 7 => rfl | 0|1|2|3|4|5|6 => rfl | _+8 => omega
  | _ + 8 => omega

private theorem ba_mask_pos : 0 < BA_MASK := by decide +kernel
private theorem ba_carry_lt : 16 * (P19_1 * P19_1) < BA_MASK := by decide +kernel

private theorem ata16_kron_step
    (u0 u1 v0 v1 : Nat → Nat)
    (hu0 : ∀ t, t < 16 → u0 t ≤ P19_1) (hu1 : ∀ t, t < 16 → u1 t ≤ P19_1)
    (hv0 : ∀ t, t < 16 → v0 t ≤ P19_1) (hv1 : ∀ t, t < 16 → v1 t ≤ P19_1)
    (rev0 rev1 fwd0 fwd1 : Nat)
    (hrev0 : rev0 = sumNat 16 (fun t => u0 (15 - t) * BA_MASK ^ t))
    (hrev1 : rev1 = sumNat 16 (fun t => u1 (15 - t) * BA_MASK ^ t))
    (hfwd0 : fwd0 = sumNat 16 (fun t => v0 t * BA_MASK ^ t))
    (hfwd1 : fwd1 = sumNat 16 (fun t => v1 t * BA_MASK ^ t)) :
    let a2 := rev0 + rev1 * BA_POW16
    let b2 := fwd0 + fwd1 * BA_POW48
    let prod := a2 * b2
    let q0 := (prod % BA_POW48) / BA_POW15
    let q1 := (prod / BA_POW48) / BA_POW15
    q0 % BA_MASK = sumNat 16 (fun t => u0 t * v0 t) ∧
    (q0 / BA_POW16) % BA_MASK = sumNat 16 (fun t => u1 t * v0 t) ∧
    q1 % BA_MASK = sumNat 16 (fun t => u0 t * v1 t) ∧
    (q1 / BA_POW16) % BA_MASK = sumNat 16 (fun t => u1 t * v1 t) := by
  have hgen : ∀ (B p15 p16 p48 : Nat), 0 < B → 16 * (P19_1 * P19_1) < B →
      p15 = B ^ (16 - 1) → p16 = B ^ 16 → p48 = B ^ (3 * 16) →
      rev0 = sumNat 16 (fun t => u0 (16 - 1 - t) * B ^ t) →
      rev1 = sumNat 16 (fun t => u1 (16 - 1 - t) * B ^ t) →
      fwd0 = sumNat 16 (fun t => v0 t * B ^ t) →
      fwd1 = sumNat 16 (fun t => v1 t * B ^ t) →
      let a2 := rev0 + rev1 * p16
      let b2 := fwd0 + fwd1 * p48
      let prod := a2 * b2
      let q0 := (prod % p48) / p15
      let q1 := (prod / p48) / p15
      q0 % B = sumNat 16 (fun t => u0 t * v0 t) ∧
      (q0 / p16) % B = sumNat 16 (fun t => u1 t * v0 t) ∧
      q1 % B = sumNat 16 (fun t => u0 t * v1 t) ∧
      (q1 / p16) % B = sumNat 16 (fun t => u1 t * v1 t) := by
    intro B p15 p16 p48 hB hcar hp15 hp16 hp48 hr0 hr1 hf0 hf1
    subst hp15; subst hp16; subst hp48; subst hr0; subst hr1; subst hf0; subst hf1
    exact kronecker2x2_spec B 16 P19_1 hB (by omega) u0 u1 v0 v1 hu0 hu1 hv0 hv1 hcar
  have hba := ba_pows
  exact hgen BA_MASK BA_POW15 BA_POW16 BA_POW48 ba_mask_pos ba_carry_lt
    hba.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    hba.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    hba.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
    hrev0 hrev1 hfwd0 hfwd1

private theorem ata16SetSym_spec (m : Vec16 (Vec16 Int)) (a b x y : Nat) (v : Int)
    (ha : a < 16) (hb : b < 16) (hx : x < 16) (hy : y < 16) :
    ((ata16SetSym m a b v).get x).get y =
      if (x = a ∧ y = b) ∨ (x = b ∧ y = a) then v else (m.get x).get y := by
  unfold ata16SetSym
  by_cases hab : a = b
  · subst hab; simp only [beq_self_eq_true, ↓reduceIte]
    rw [vec16_get_modify m a x _ ha hx]
    by_cases hxa : x = a
    · subst hxa; rw [if_pos rfl, vec16_get_set _ x y _ hx hy]
      by_cases hya : y = x <;> simp [hya]
    · rw [if_neg hxa, if_neg (by intro h; rcases h with ⟨h1, _⟩ | ⟨h1, _⟩ <;> exact hxa h1)]
  · have hbf : (a == b) = false := beq_false_of_ne hab
    simp only [hbf, Bool.false_eq_true, ↓reduceIte]
    rw [vec16_get_modify _ b x _ hb hx]
    by_cases hxb : x = b
    · subst hxb; rw [if_pos rfl, vec16_get_set _ a y _ ha hy]
      by_cases hya : y = a
      · subst hya; rw [if_pos rfl, if_pos (Or.inr ⟨rfl, rfl⟩)]
      · rw [if_neg hya, vec16_get_modify m a x _ ha hx, if_neg (fun h => hab h.symm)]
        rw [if_neg (by intro h; rcases h with ⟨h1, _⟩ | ⟨_, h2⟩; exact hab h1.symm; exact hya h2)]
    · rw [if_neg hxb, vec16_get_modify m a x _ ha hx]
      by_cases hxa : x = a
      · subst hxa; rw [if_pos rfl, vec16_get_set _ b y _ hb hy]
        by_cases hyb : y = b
        · subst hyb; rw [if_pos rfl, if_pos (Or.inl ⟨rfl, rfl⟩)]
        · rw [if_neg hyb, if_neg (by intro h; rcases h with ⟨_, h2⟩ | ⟨h1, _⟩; exact hyb h2; exact hxb h1)]
      · rw [if_neg hxa, if_neg (by intro h; rcases h with ⟨h1, _⟩ | ⟨h1, _⟩; exact hxa h1; exact hxb h1)]

private theorem unpackAColsLoop_spec (rem j : Nat) (l : List Nat) (f0 r0 : Vec16 Nat) (s0 : Vec16 Int)
    (f1 r1 : Vec16 Nat) (s1 : Vec16 Int)
    (hj : j + rem = 16)
    (hEq : unpackAColsLoop rem j l f0 r0 s0 = some (f1, r1, s1)) :
    (∀ c, c < j → f1.get c = f0.get c ∧ r1.get c = r0.get c ∧ s1.get c = s0.get c) ∧
    (∀ c, j ≤ c → c < 16 →
      let w := l.getD (c - j) 0
      w < P19_16 ∧
      f1.get c = (unpackACol19To44 w).1 ∧
      r1.get c = (unpackACol19To44 w).2.1 ∧
      s1.get c = (unpackACol19To44 w).2.2) := by
  induction rem generalizing j l f0 r0 s0 with
  | zero =>
    cases l with
    | nil =>
      unfold unpackAColsLoop at hEq; injection hEq with heq
      cases heq
      exact ⟨fun _ _ => ⟨rfl, rfl, rfl⟩, fun _ hc1 hc2 => by omega⟩
    | cons _ _ => unfold unpackAColsLoop at hEq; cases hEq
  | succ r ih =>
    cases l with
    | nil => unfold unpackAColsLoop at hEq; cases hEq
    | cons w rest =>
      unfold unpackAColsLoop at hEq
      by_cases hw : w < P19_16
      · simp only [decide_eq_true hw, ↓reduceIte] at hEq
        rcases hpair : unpackACol19To44 w with ⟨fw, rw_, sw⟩
        rw [hpair] at hEq
        dsimp only at hEq
        rcases ih (j + 1) rest (f0.set j fw) (r0.set j rw_) (s0.set j sw) (by omega) hEq with ⟨hkeep, hrest⟩
        refine ⟨fun c hc => ?_, fun c hc1 hc2 => ?_⟩
        · rcases hkeep c (by omega) with ⟨hf, hr, hs⟩
          have hcj : c ≠ j := by omega
          rw [hf, hr, hs,
              vec16_get_set f0 j c fw (by omega) (by omega),
              vec16_get_set r0 j c rw_ (by omega) (by omega),
              vec16_get_set s0 j c sw (by omega) (by omega),
              if_neg hcj, if_neg hcj, if_neg hcj]
          exact ⟨rfl, rfl, rfl⟩
        · by_cases hcj : c = j
          · subst hcj
            rcases hkeep c (by omega) with ⟨hf, hr, hs⟩
            simp only [Nat.sub_self, List.getD, List.getElem?_cons_zero, Option.getD_some]
            rw [hpair, hf, hr, hs,
                vec16_get_set f0 c c fw (by omega) (by omega),
                vec16_get_set r0 c c rw_ (by omega) (by omega),
                vec16_get_set s0 c c sw (by omega) (by omega),
                if_pos rfl, if_pos rfl, if_pos rfl]
            exact ⟨hw, rfl, rfl, rfl⟩
          · have hr' := hrest c (by omega) hc2
            have hgd : (w :: rest).getD (c - j) 0 = rest.getD (c - (j + 1)) 0 := by
              have : c - j = (c - (j + 1)) + 1 := by omega
              rw [this]; rfl
            rw [hgd]; exact hr'
      · simp only [decide_eq_false hw, Bool.false_eq_true, ↓reduceIte] at hEq
        cases hEq

private theorem ata16LoopQ_spec
    (fwd rev : Vec16 Nat) (csum : Vec16 Int) (d : Nat → Nat → Nat) (A : Fin 16 → Fin 16 → Int)
    (hd_all : ∀ j, j < 16 →
      (∀ k, k < 16 → d j k ≤ P19_1) ∧
      fwd.get j = sumNat 16 (fun k => d j k * BA_MASK ^ k) ∧
      rev.get j = sumNat 16 (fun k => d j (15 - k) * BA_MASK ^ k) ∧
      csum.get j = Int.ofNat (sumNat 16 (fun k => d j k)) - 16 * SA_INT)
    (hdot_eq : ∀ (i j : Nat) (hi : i < 16) (hj : j < 16),
      Int.ofNat (sumNat 16 (fun k => d i k * d j k)) - SA_INT * (csum.get i + csum.get j) - BA_BIAS16 =
        ataEntry A ⟨i, hi⟩ ⟨j, hj⟩)
    (hata_symm : ∀ x y : Fin 16, ataEntry A x y = ataEntry A y x)
    (p rem q : Nat) (acc : Vec16 (Vec16 Int))
    (hp : p < 8) (hpq : p ≤ q) (hqr : q + rem = 8) (x y : Fin 16) :
    ((ata16LoopQ fwd csum p (rev.get (2 * p) + rev.get (2 * p + 1) * BA_POW16) rem q acc).get x.val).get y.val =
      if (x.val / 2 = p ∧ q ≤ y.val / 2) ∨ (y.val / 2 = p ∧ q ≤ x.val / 2) then
        ataEntry A x y
      else (acc.get x.val).get y.val := by
  induction rem generalizing q acc with
  | zero =>
    unfold ata16LoopQ
    have hnot : ¬ ((x.val / 2 = p ∧ q ≤ y.val / 2) ∨ (y.val / 2 = p ∧ q ≤ x.val / 2)) := by omega
    rw [if_neg hnot]
  | succ r ih =>
    unfold ata16LoopQ
    rcases ata16_kron_step
        (d (2 * p)) (d (2 * p + 1)) (d (2 * q)) (d (2 * q + 1))
        (hd_all (2 * p) (by omega)).1 (hd_all (2 * p + 1) (by omega)).1
        (hd_all (2 * q) (by omega)).1 (hd_all (2 * q + 1) (by omega)).1
        (rev.get (2 * p)) (rev.get (2 * p + 1)) (fwd.get (2 * q)) (fwd.get (2 * q + 1))
        (hd_all (2 * p) (by omega)).2.2.1 (hd_all (2 * p + 1) (by omega)).2.2.1
        (hd_all (2 * q) (by omega)).2.1 (hd_all (2 * q + 1) (by omega)).2.1 with
      ⟨hq00, hq10, hq01, hq11⟩
    dsimp only
    rw [hq00, hq10, hq01, hq11,
        hdot_eq (2 * p) (2 * q) (by omega) (by omega),
        hdot_eq (2 * p + 1) (2 * q) (by omega) (by omega),
        hdot_eq (2 * p) (2 * q + 1) (by omega) (by omega),
        hdot_eq (2 * p + 1) (2 * q + 1) (by omega) (by omega)]
    rw [ih (q + 1) _ (by omega) (by omega)]
    by_cases hnext : (x.val / 2 = p ∧ q + 1 ≤ y.val / 2) ∨ (y.val / 2 = p ∧ q + 1 ≤ x.val / 2)
    · have hnext' : (x.val / 2 = p ∧ q ≤ y.val / 2) ∨ (y.val / 2 = p ∧ q ≤ x.val / 2) := by
        rcases hnext with ⟨h1, h2⟩ | ⟨h1, h2⟩
        · exact Or.inl ⟨h1, by omega⟩
        · exact Or.inr ⟨h1, by omega⟩
      rw [if_pos hnext, if_pos hnext']
    · rw [if_neg hnext]
      have hpq_case : ∀ (a b : Nat) (v : Int) (m : Vec16 (Vec16 Int)), a < 16 → b < 16 →
          ((ata16SetSym m a b v).get x.val).get y.val =
            if (x.val = a ∧ y.val = b) ∨ (x.val = b ∧ y.val = a) then v else (m.get x.val).get y.val :=
        fun a b v m ha hb => ata16SetSym_spec m a b x.val y.val v ha hb x.isLt y.isLt
      by_cases hcur : (x.val / 2 = p ∧ y.val / 2 = q) ∨ (y.val / 2 = p ∧ x.val / 2 = q)
      · have hcur' : (x.val / 2 = p ∧ q ≤ y.val / 2) ∨ (y.val / 2 = p ∧ q ≤ x.val / 2) := by
          rcases hcur with ⟨h1, h2⟩ | ⟨h1, h2⟩
          · exact Or.inl ⟨h1, by omega⟩
          · exact Or.inr ⟨h1, by omega⟩
        rw [if_pos hcur']
        by_cases heq_pq : p = q
        · subst heq_pq
          simp only [beq_self_eq_true, ↓reduceIte]
          rw [hpq_case _ _ _ _ (by omega) (by omega),
              hpq_case _ _ _ _ (by omega) (by omega),
              hpq_case _ _ _ _ (by omega) (by omega)]
          have hx2 : x.val = 2 * p ∨ x.val = 2 * p + 1 := by omega
          have hy2 : y.val = 2 * p ∨ y.val = 2 * p + 1 := by omega
          rcases hx2 with hx0 | hx1 <;> rcases hy2 with hy0 | hy1
          · simp [hx0, hy0]; exact congr (congrArg (ataEntry A) (Fin.ext hx0.symm)) (Fin.ext hy0.symm)
          · simp [hx0, hy1]; exact congr (congrArg (ataEntry A) (Fin.ext hx0.symm)) (Fin.ext hy1.symm)
          · simp [hx1, hy0]; rw [hata_symm]; exact congr (congrArg (ataEntry A) (Fin.ext hx1.symm)) (Fin.ext hy0.symm)
          · simp [hx1, hy1]; exact congr (congrArg (ataEntry A) (Fin.ext hx1.symm)) (Fin.ext hy1.symm)
        · have hbf : (p == q) = false := beq_false_of_ne heq_pq
          simp only [hbf, Bool.false_eq_true, ↓reduceIte]
          rw [hpq_case _ _ _ _ (by omega) (by omega),
              hpq_case _ _ _ _ (by omega) (by omega),
              hpq_case _ _ _ _ (by omega) (by omega),
              hpq_case _ _ _ _ (by omega) (by omega)]
          rcases hcur with ⟨hxp, hyq⟩ | ⟨hyp, hxq⟩
          · have hx2 : x.val = 2 * p ∨ x.val = 2 * p + 1 := by omega
            have hy2 : y.val = 2 * q ∨ y.val = 2 * q + 1 := by omega
            rcases hx2 with hx0 | hx1 <;> rcases hy2 with hy0 | hy1
            · simp [hx0, hy0, show 2 * p ≠ 2 * q + 1 by omega, show 2 * p ≠ 2 * q by omega, show 2 * q ≠ 2 * p + 1 by omega]
              exact congr (congrArg (ataEntry A) (Fin.ext hx0.symm)) (Fin.ext hy0.symm)
            · simp [hx0, hy1, show 2 * p ≠ 2 * q + 1 by omega, show 2 * p ≠ 2 * q by omega, show 2 * q + 1 ≠ 2 * p + 1 by omega]
              exact congr (congrArg (ataEntry A) (Fin.ext hx0.symm)) (Fin.ext hy1.symm)
            · simp [hx1, hy0, show 2 * p + 1 ≠ 2 * q + 1 by omega, show 2 * p + 1 ≠ 2 * q by omega, show 2 * q ≠ 2 * p by omega]
              exact congr (congrArg (ataEntry A) (Fin.ext hx1.symm)) (Fin.ext hy0.symm)
            · simp [hx1, hy1, show 2 * p + 1 ≠ 2 * q + 1 by omega, show 2 * p + 1 ≠ 2 * q by omega, show 2 * q + 1 ≠ 2 * p by omega]
              exact congr (congrArg (ataEntry A) (Fin.ext hx1.symm)) (Fin.ext hy1.symm)
          · have hx2 : x.val = 2 * q ∨ x.val = 2 * q + 1 := by omega
            have hy2 : y.val = 2 * p ∨ y.val = 2 * p + 1 := by omega
            rcases hx2 with hx0 | hx1 <;> rcases hy2 with hy0 | hy1
            · simp [hx0, hy0, show 2 * q ≠ 2 * p + 1 by omega, show 2 * q ≠ 2 * p by omega, show 2 * p ≠ 2 * q + 1 by omega]
              rw [hata_symm]; exact congr (congrArg (ataEntry A) (Fin.ext hx0.symm)) (Fin.ext hy0.symm)
            · simp [hx0, hy1, show 2 * q ≠ 2 * p + 1 by omega, show 2 * q ≠ 2 * p by omega, show 2 * p + 1 ≠ 2 * q + 1 by omega]
              rw [hata_symm]; exact congr (congrArg (ataEntry A) (Fin.ext hx0.symm)) (Fin.ext hy1.symm)
            · simp [hx1, hy0, show 2 * q + 1 ≠ 2 * p + 1 by omega, show 2 * q + 1 ≠ 2 * p by omega, show 2 * p ≠ 2 * q by omega, show 2 * q ≠ 2 * p by omega]
              rw [hata_symm]; exact congr (congrArg (ataEntry A) (Fin.ext hx1.symm)) (Fin.ext hy0.symm)
            · simp [hx1, hy1, show 2 * q + 1 ≠ 2 * p + 1 by omega, show 2 * q + 1 ≠ 2 * p by omega, show 2 * p + 1 ≠ 2 * q by omega]
              rw [hata_symm]; exact congr (congrArg (ataEntry A) (Fin.ext hx1.symm)) (Fin.ext hy1.symm)
      · have hnot_cur : ¬ ((x.val / 2 = p ∧ q ≤ y.val / 2) ∨ (y.val / 2 = p ∧ q ≤ x.val / 2)) := by
          intro h
          rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
          · by_cases hq : y.val / 2 = q
            · exact hcur (Or.inl ⟨h1, hq⟩)
            · exact hnext (Or.inl ⟨h1, by omega⟩)
          · by_cases hq : x.val / 2 = q
            · exact hcur (Or.inr ⟨h1, hq⟩)
            · exact hnext (Or.inr ⟨h1, by omega⟩)
        rw [if_neg hnot_cur]
        by_cases heq_pq : p = q
        · subst heq_pq; simp only [beq_self_eq_true, ↓reduceIte]
          rw [hpq_case _ _ _ _ (by omega) (by omega),
              hpq_case _ _ _ _ (by omega) (by omega),
              hpq_case _ _ _ _ (by omega) (by omega)]
          rw [if_neg (by omega), if_neg (by omega), if_neg (by omega)]
        · have hbf : (p == q) = false := beq_false_of_ne heq_pq
          simp only [hbf, Bool.false_eq_true, ↓reduceIte]
          rw [hpq_case _ _ _ _ (by omega) (by omega),
              hpq_case _ _ _ _ (by omega) (by omega),
              hpq_case _ _ _ _ (by omega) (by omega),
              hpq_case _ _ _ _ (by omega) (by omega)]
          simp [show ¬ ((x.val = 2 * p + 1 ∧ y.val = 2 * q) ∨ (x.val = 2 * q ∧ y.val = 2 * p + 1)) by omega,
                show ¬ ((x.val = 2 * p + 1 ∧ y.val = 2 * q + 1) ∨ (x.val = 2 * q + 1 ∧ y.val = 2 * p + 1)) by omega,
                show ¬ ((x.val = 2 * p ∧ y.val = 2 * q + 1) ∨ (x.val = 2 * q + 1 ∧ y.val = 2 * p)) by omega,
                show ¬ ((x.val = 2 * p ∧ y.val = 2 * q) ∨ (x.val = 2 * q ∧ y.val = 2 * p)) by omega]

private theorem ata16LoopP_spec
    (fwd rev : Vec16 Nat) (csum : Vec16 Int) (d : Nat → Nat → Nat) (A : Fin 16 → Fin 16 → Int)
    (hd_all : ∀ j, j < 16 →
      (∀ k, k < 16 → d j k ≤ P19_1) ∧
      fwd.get j = sumNat 16 (fun k => d j k * BA_MASK ^ k) ∧
      rev.get j = sumNat 16 (fun k => d j (15 - k) * BA_MASK ^ k) ∧
      csum.get j = Int.ofNat (sumNat 16 (fun k => d j k)) - 16 * SA_INT)
    (hdot_eq : ∀ (i j : Nat) (hi : i < 16) (hj : j < 16),
      Int.ofNat (sumNat 16 (fun k => d i k * d j k)) - SA_INT * (csum.get i + csum.get j) - BA_BIAS16 =
        ataEntry A ⟨i, hi⟩ ⟨j, hj⟩)
    (hata_symm : ∀ x y : Fin 16, ataEntry A x y = ataEntry A y x)
    (rem p : Nat) (acc : Vec16 (Vec16 Int)) (hp : p + rem = 8) (x y : Fin 16) :
    ((ata16LoopP fwd rev csum rem p acc).get x.val).get y.val =
      if p ≤ x.val / 2 ∧ p ≤ y.val / 2 then ataEntry A x y else (acc.get x.val).get y.val := by
  induction rem generalizing p acc with
  | zero =>
    unfold ata16LoopP
    rw [if_neg (by omega)]
  | succ r ih =>
    unfold ata16LoopP
    rw [ih (p + 1) _ (by omega)]
    by_cases hgt : p + 1 ≤ x.val / 2 ∧ p + 1 ≤ y.val / 2
    · rw [if_pos hgt, if_pos (by omega)]
    · rw [if_neg hgt, ata16LoopQ_spec fwd rev csum d A hd_all hdot_eq hata_symm p (8 - p) p acc (by omega) (Nat.le_refl p) (by omega) x y]
      by_cases hcur : (x.val / 2 = p ∧ p ≤ y.val / 2) ∨ (y.val / 2 = p ∧ p ≤ x.val / 2)
      · rw [if_pos hcur, if_pos (by omega)]
      · rw [if_neg hcur, if_neg (by omega)]

private theorem matMulATA16Opt_none_eq {cols : List Nat}
    (hunp : unpackAColsLoop 16 0 cols (Vec16.replicate 0) (Vec16.replicate 0) (Vec16.replicate (0 : Int)) = none) :
    matMulATA16Opt cols = none := by
  unfold matMulATA16Opt; rw [hunp]

private theorem matMulATA16Opt_some_eq {cols : List Nat} {fwd rev : Vec16 Nat} {csum : Vec16 Int}
    (hunp : unpackAColsLoop 16 0 cols (Vec16.replicate 0) (Vec16.replicate 0) (Vec16.replicate (0 : Int)) =
      some (fwd, rev, csum)) :
    matMulATA16Opt cols =
      some ((ata16LoopP fwd rev csum 8 0 (Vec16.replicate (Vec16.replicate (0 : Int)))).map vec16IntToVec16I) := by
  unfold matMulATA16Opt; rw [hunp]

private theorem matMulATA16Opt_hdot (d : Nat → Nat → Nat) (csum : Vec16 Int)
    (hcsum : ∀ j, j < 16 → csum.get j = Int.ofNat (sumNat 16 (fun k => d j k)) - 16 * SA_INT)
    (i j : Nat) (hi : i < 16) (hj : j < 16) :
    let A : Fin 16 → Fin 16 → Int := fun k c => Int.ofNat (d c.val k.val) - SA_INT
    Int.ofNat (sumNat 16 (fun k => d i k * d j k)) - SA_INT * (csum.get i + csum.get j) - BA_BIAS16 =
      ataEntry A ⟨i, hi⟩ ⟨j, hj⟩ := by
  intro A
  have hiS := hcsum i hi
  have hjS := hcsum j hj
  have hshift := shifted_dot_int 16 262144 (d i) (d j)
  have hS_eq : SA_INT = Int.ofNat 262144 := rfl
  have hB_eq : BA_BIAS16 = Int.ofNat (16 * 262144 * 262144) := by
    unfold BA_BIAS16 SA_INT
    simp only [show (16 : Int) = Int.ofNat 16 from rfl, show (262144 : Int) = Int.ofNat 262144 from rfl, ← ofNat_mul_eq]
  have hlhs :
      Int.ofNat (sumNat 16 (fun k => d i k * d j k)) - SA_INT * (csum.get i + csum.get j) - BA_BIAS16 =
      Int.ofNat (sumNat 16 (fun k => d i k * d j k)) -
        Int.ofNat 262144 * (Int.ofNat (sumNat 16 (d i)) + Int.ofNat (sumNat 16 (d j))) +
        Int.ofNat (16 * 262144 * 262144) := by
    rw [hiS, hjS, hS_eq, hB_eq]
    have h32 : Int.ofNat 262144 * (Int.ofNat (sumNat 16 (d i)) - 16 * Int.ofNat 262144 +
        (Int.ofNat (sumNat 16 (d j)) - 16 * Int.ofNat 262144)) =
      Int.ofNat 262144 * (Int.ofNat (sumNat 16 (d i)) + Int.ofNat (sumNat 16 (d j))) -
        2 * Int.ofNat (16 * 262144 * 262144) := by
      have hsub : Int.ofNat (sumNat 16 (d i)) - 16 * Int.ofNat 262144 +
          (Int.ofNat (sumNat 16 (d j)) - 16 * Int.ofNat 262144) =
        (Int.ofNat (sumNat 16 (d i)) + Int.ofNat (sumNat 16 (d j))) - 32 * Int.ofNat 262144 := by omega
      rw [hsub, Int.mul_sub]
      have hconst : Int.ofNat 262144 * (32 * Int.ofNat 262144) = 2 * Int.ofNat (16 * 262144 * 262144) := by
        simp only [show (32 : Int) = Int.ofNat 32 from rfl, show (2 : Int) = Int.ofNat 2 from rfl, ← ofNat_mul_eq]
      rw [hconst]
    rw [h32]; omega
  rw [hlhs, hshift]
  unfold ataEntry
  rw [sumInt_eq_foldl_finRange 16]
  apply sumInt_congr; intro k hk
  simp only [hk, dite_true, A, hS_eq]

private theorem matMulATA16Opt_hd_all {cols : List Nat} {fwd rev : Vec16 Nat} {csum : Vec16 Int}
    (hunp : unpackAColsLoop 16 0 cols (Vec16.replicate 0) (Vec16.replicate 0) (Vec16.replicate (0 : Int)) =
      some (fwd, rev, csum)) :
    let d (j k : Nat) : Nat := col19Digit (cols.getD j 0) k
    ∀ j, j < 16 →
      (∀ k, k < 16 → d j k ≤ P19_1) ∧
      fwd.get j = sumNat 16 (fun k => d j k * BA_MASK ^ k) ∧
      rev.get j = sumNat 16 (fun k => d j (15 - k) * BA_MASK ^ k) ∧
      csum.get j = Int.ofNat (sumNat 16 (fun k => d j k)) - 16 * SA_INT := by
  have hunp_spec := (unpackAColsLoop_spec 16 0 cols _ _ _ fwd rev csum (by omega) hunp).2
  intro d j hj
  have hj0 := hunp_spec j (Nat.zero_le j) hj
  simp only [Nat.sub_zero] at hj0
  have hsp := unpackACol19To44_spec hj0.1
  refine ⟨fun k hk => Nat.le_of_lt (hsp.1 k hk), ?_, ?_, ?_⟩
  · rw [hj0.2.1]; exact hsp.2.1
  · rw [hj0.2.2.1]; exact hsp.2.2.1
  · rw [hj0.2.2.2]; exact hsp.2.2.2

private theorem matMulATA16Opt_apply
    {M : Vec16 Vec16I} {m0 : Vec16 (Vec16 Int)} {A : Fin 16 → Fin 16 → Int}
    (hM : M = m0.map vec16IntToVec16I)
    (hloop : ∀ i j : Fin 16, (m0.get i.val).get j.val =
      if 0 ≤ i.val / 2 ∧ 0 ≤ j.val / 2 then ataEntry A i j
      else ((Vec16.replicate (Vec16.replicate (0 : Int))).get i.val).get j.val) :
    ∀ i j : Fin 16, (M.get i.val).getNat j.val = ataEntry A i j := by
  intro i j
  rw [hM, vec16_get_map _ _ i.val i.isLt, vec16IntToVec16I_getNat _ j.val j.isLt, hloop i j,
      if_pos ⟨Nat.zero_le _, Nat.zero_le _⟩]

private theorem matMulATA16Opt_unpack {cols : List Nat} {M : Vec16 Vec16I}
    (h : matMulATA16Opt cols = some M) :
    ∃ fwd rev csum,
      unpackAColsLoop 16 0 cols (Vec16.replicate 0) (Vec16.replicate 0) (Vec16.replicate (0 : Int)) = some (fwd, rev, csum) := by
  cases hunp : unpackAColsLoop 16 0 cols (Vec16.replicate 0) (Vec16.replicate 0) (Vec16.replicate (0 : Int)) with
  | none => rw [matMulATA16Opt_none_eq hunp] at h; cases h
  | some triple => rcases triple with ⟨fwd, rev, csum⟩; exact ⟨fwd, rev, csum, rfl⟩

private theorem matMulATA16Opt_eq_loop {cols : List Nat} {M : Vec16 Vec16I} {fwd rev : Vec16 Nat} {csum : Vec16 Int}
    (h : matMulATA16Opt cols = some M)
    (hunp : unpackAColsLoop 16 0 cols (Vec16.replicate 0) (Vec16.replicate 0) (Vec16.replicate (0 : Int)) = some (fwd, rev, csum)) :
    M = (ata16LoopP fwd rev csum 8 0 (Vec16.replicate (Vec16.replicate (0 : Int)))).map vec16IntToVec16I := by
  have hM_some := matMulATA16Opt_some_eq hunp
  rw [hM_some] at h
  exact Option.some.inj h.symm

private theorem matMulATA16Opt_hdot_apply {cols : List Nat} {fwd rev : Vec16 Nat} {csum : Vec16 Int}
    (hunp : unpackAColsLoop 16 0 cols (Vec16.replicate 0) (Vec16.replicate 0) (Vec16.replicate (0 : Int)) = some (fwd, rev, csum)) :
    let d (j k : Nat) : Nat := col19Digit (cols.getD j 0) k
    let A : Fin 16 → Fin 16 → Int := fun k j => Int.ofNat (d j.val k.val) - SA_INT
    ∀ (i j : Nat) (hi : i < 16) (hj : j < 16),
      Int.ofNat (sumNat 16 (fun k => d i k * d j k)) - SA_INT * (csum.get i + csum.get j) - BA_BIAS16 =
        ataEntry A ⟨i, hi⟩ ⟨j, hj⟩ := by
  intro d A i j hi hj
  have hd_all := matMulATA16Opt_hd_all hunp
  exact matMulATA16Opt_hdot d csum (fun c hc => (hd_all c hc).2.2.2) i j hi hj

private theorem ataEntry_symm (A : Fin 16 → Fin 16 → Int) :
    ∀ x y : Fin 16, ataEntry A x y = ataEntry A y x := by
  intro x y; unfold ataEntry
  have hfg : ∀ (l : List (Fin 16)) (init : Int),
      l.foldl (fun acc k => acc + A k x * A k y) init =
        l.foldl (fun acc k => acc + A k y * A k x) init := by
    intro l; induction l with
    | nil => intro _; rfl
    | cons a tl iht => intro init; simp only [List.foldl_cons, Int.mul_comm (A a x) (A a y)]; exact iht _
  exact hfg _ 0

private theorem matMulATA16Opt_loopP_apply {cols : List Nat} {fwd rev : Vec16 Nat} {csum : Vec16 Int}
    (hunp : unpackAColsLoop 16 0 cols (Vec16.replicate 0) (Vec16.replicate 0) (Vec16.replicate (0 : Int)) = some (fwd, rev, csum)) :
    let d (j k : Nat) : Nat := col19Digit (cols.getD j 0) k
    let A : Fin 16 → Fin 16 → Int := fun k j => Int.ofNat (d j.val k.val) - SA_INT
    ∀ i j : Fin 16,
      ((ata16LoopP fwd rev csum 8 0 (Vec16.replicate (Vec16.replicate (0 : Int)))).get i.val).get j.val =
        if 0 ≤ i.val / 2 ∧ 0 ≤ j.val / 2 then ataEntry A i j
        else ((Vec16.replicate (Vec16.replicate (0 : Int))).get i.val).get j.val := by
  intro d A i j
  exact ata16LoopP_spec fwd rev csum d A (matMulATA16Opt_hd_all hunp)
    (matMulATA16Opt_hdot_apply hunp) (ataEntry_symm A) 8 0 (Vec16.replicate (Vec16.replicate (0 : Int))) rfl i j

theorem matMulATA16Opt_spec {cols : List Nat} {M : Vec16 Vec16I}
    (h : matMulATA16Opt cols = some M) :
    ∃ A : Fin 16 → Fin 16 → Int,
      ∀ i j : Fin 16, (M.get i.val).getNat j.val = ataEntry A i j := by
  rcases matMulATA16Opt_unpack h with ⟨fwd, rev, csum, hunp⟩
  let d (j k : Nat) : Nat := col19Digit (cols.getD j 0) k
  let A : Fin 16 → Fin 16 → Int := fun k j => Int.ofNat (d j.val k.val) - SA_INT
  exact ⟨A, matMulATA16Opt_apply (matMulATA16Opt_eq_loop h hunp) (matMulATA16Opt_loopP_apply hunp)⟩

private theorem buildFacetPairs_spec {raw : List (Vec16I × List Nat)}
    {pairs : List (Vec16I × Vec16 Vec16I)} (h : buildFacetPairs raw = some pairs) :
    ∃ facets : List (Vec16I × (Fin 16 → Fin 16 → Int)),
      (∀ f ∈ facets, isInBW16 f.1 = true ∧ dot16 f.1 f.1 = 8) ∧
      pairs.length = facets.length ∧
      (∀ k, k < facets.length →
        let fp := pairs.getD k (zeroVec16I, zeroMat16I)
        let ff := facets.getD k (zeroVec16I, fun _ _ => 0)
        fp.1 = ff.1 ∧ ∀ i j : Fin 16, (fp.2.get i.val).getNat j.val = ataEntry ff.2 i j) := by
  induction raw generalizing pairs with
  | nil =>
    unfold buildFacetPairs at h; injection h with hp; subst hp
    exact ⟨[], fun _ h => (by cases h), rfl, fun _ hk => (by cases hk)⟩
  | cons hd tl ih =>
    rcases hd with ⟨w, aLam⟩
    unfold buildFacetPairs at h
    by_cases hok : (isInBW16 w && (dot16 w w == 8)) = true
    · simp only [hok, ↓reduceIte] at h
      cases hmat : matMulATA16Opt aLam with
      | none => rw [hmat] at h; cases h
      | some lam20 =>
        cases hrest : buildFacetPairs tl with
        | none => rw [hmat, hrest] at h; cases h
        | some rest' =>
          rw [hmat, hrest] at h; injection h with hp; subst hp
          rcases matMulATA16Opt_spec hmat with ⟨A, hA⟩
          rcases ih hrest with ⟨facRest, hfacOk, hlen, hget⟩
          simp only [Bool.and_eq_true, beq_iff_eq] at hok
          refine ⟨(w, A) :: facRest, ?_, by simp [hlen], ?_⟩
          · intro f hf
            cases hf with
            | head => exact hok
            | tail _ hmem => exact hfacOk f hmem
          · intro k hk
            cases k with
            | zero =>
              dsimp only
              simp only [List.getD, List.getElem?_cons_zero, Option.getD_some, true_and]
              exact hA
            | succ k' =>
              simp only [List.length_cons] at hk
              simp only [List.getD, List.getElem?_cons_succ]
              exact hget k' (by omega)
    · simp only [hok, Bool.false_eq_true, ↓reduceIte] at h; cases h

/-! #### 10.5 Skew-PT `N` (`groupNBlocks`) & Upper-Triangular `R` (`packAllRCols`) Specs -/

private def lookupNPacked : List (Nat × Nat) → Nat → Option Nat
  | [], _ => none
  | (b', packed) :: rest, b => if b' == b then some packed else lookupNPacked rest b

private def unpackNEntryInt (packed i j : Nat) : Int :=
  let nBlk := unpackNBlockRaw packed
  if i == j then 0
  else if decide (i < j) then
    let pos := triOff16 i + (j - i - 1)
    (Int.ofNat ((nBlk.get (pos / 16)).get (pos % 16)) - 16777216) * Int.ofNat N_SCALE
  else
    let pos := triOff16 j + (i - j - 1)
    (0 : Int) - ((Int.ofNat ((nBlk.get (pos / 16)).get (pos % 16)) - 16777216) * Int.ofNat N_SCALE)

private def buildNMatrix (nByRow : Vec17 (List (Nat × Nat))) (p q : Fin 272) : Int :=
  let a := p.val / 16; let i := p.val % 16
  let b := q.val / 16; let j := q.val % 16
  if decide (a < b) then
    match lookupNPacked (nByRow.get a) b with
    | none => 0
    | some pk => unpackNEntryInt pk i j
  else if decide (b < a) then
    match lookupNPacked (nByRow.get b) a with
    | none => 0
    | some pk => unpackNEntryInt pk j i
  else 0

private theorem triOff16_pos_lt : ∀ i j, i < 16 → j < 16 → i < j →
    let pos := triOff16 i + (j - i - 1)
    pos < 120 ∧ (pos / 16 = 7 → pos % 16 < 15) := by
  have hfin : ∀ (i j : Fin 16), i.val < j.val →
      let pos := triOff16 i.val + (j.val - i.val - 1)
      pos < 120 ∧ (pos / 16 = 7 → pos % 16 < 15) := by decide +kernel
  intro i j hi hj hij
  exact hfin ⟨i, hi⟩ ⟨j, hj⟩ hij

private theorem unpackNBlockRaw_lt (packed pos : Nat) (hpos : pos < 120) :
    ((unpackNBlockRaw packed).get (pos / 16)).get (pos % 16) < N_SCALE := by
  have h15 : pos / 16 < 7 ∨ (pos / 16 = 7 ∧ pos % 16 < 8) := by omega
  have h16_lt : ∀ (w r : Nat), r < 15 → (unpack16_25Nat w).get r < N_SCALE := by
    intro w r hr
    have hP : P25_1 = N_SCALE := by decide +kernel
    unfold unpack16_25Nat
    match r with
    | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14 =>
      dsimp only [Vec16.get]; rw [hP]; exact Nat.mod_lt _ (by decide +kernel)
    | _ + 15 => omega
  have h16_top : ∀ (w : Nat), w < P25_16 → (unpack16_25Nat w).get 15 < N_SCALE := by
    intro w hw
    have hP : P25_16 = p25_15 * N_SCALE := by decide +kernel
    unfold unpack16_25Nat; dsimp only [Vec16.get]
    rw [hP] at hw
    exact Nat.div_lt_of_lt_mul hw
  have hmod16 : ∀ x : Nat, x % P25_16 < P25_16 := fun x => Nat.mod_lt _ (by decide +kernel)
  have hdiv16 : ∀ x : Nat, x < P25_32 → x / P25_16 < P25_16 := by
    intro x hx
    have hP : P25_32 = P25_16 * P25_16 := by decide +kernel
    rw [hP] at hx; exact Nat.div_lt_of_lt_mul hx
  have hmod32 : ∀ x : Nat, x % P25_32 < P25_32 := fun x => Nat.mod_lt _ (by decide +kernel)
  have hdiv32 : ∀ x : Nat, x < P25_64 → x / P25_32 < P25_32 := by
    intro x hx
    have hP : P25_64 = P25_32 * P25_32 := by decide +kernel
    rw [hP] at hx; exact Nat.div_lt_of_lt_mul hx
  have hmod64 : ∀ x : Nat, x % P25_64 < P25_64 := fun x => Nat.mod_lt _ (by decide +kernel)
  unfold unpackNBlockRaw
  rcases h15 with hlt7 | ⟨heq7, hm8⟩
  · by_cases hm15 : pos % 16 < 15
    · match hq : pos / 16 with
      | 0|1|2|3|4|5|6 => dsimp only [Vec8.get]; exact h16_lt _ _ hm15
      | _ + 7 => omega
    · have hm : pos % 16 = 15 := by omega
      rw [hm]
      match hq : pos / 16 with
      | 0 => dsimp only [Vec8.get]; exact h16_top _ (hmod16 _)
      | 1 => dsimp only [Vec8.get]; exact h16_top _ (hdiv16 _ (hmod32 _))
      | 2 => dsimp only [Vec8.get]; exact h16_top _ (hmod16 _)
      | 3 => dsimp only [Vec8.get]; exact h16_top _ (hdiv16 _ (hdiv32 _ (hmod64 _)))
      | 4 => dsimp only [Vec8.get]; exact h16_top _ (hmod16 _)
      | 5 => dsimp only [Vec8.get]; exact h16_top _ (hdiv16 _ (hmod32 _))
      | 6 => dsimp only [Vec8.get]; exact h16_top _ (hmod16 _)
      | _ + 7 => omega
  · rw [heq7]; dsimp only [Vec8.get]; exact h16_lt _ _ (by omega)

private theorem getNBlkEntryBiased_spec (packed i j : Nat) (hi : i < 16) (hj : j < 16) :
    Int.ofNat (getNBlkEntryBiased (unpackNBlockRaw packed) true i j) - Int.ofNat N_BIAS_NAT =
      unpackNEntryInt packed i j := by
  have hbias : Int.ofNat N_BIAS_NAT = 16777216 * Int.ofNat N_SCALE := by decide +kernel
  unfold getNBlkEntryBiased unpackNEntryInt
  simp only [Bool.not_true, Bool.false_or]
  by_cases hij : i = j
  · subst hij; simp only [beq_self_eq_true, ↓reduceIte]; omega
  · have hbf : (i == j) = false := beq_false_of_ne hij
    simp only [hbf, Bool.false_eq_true, ↓reduceIte]
    by_cases hlt : i < j
    · simp only [decide_eq_true hlt, ↓reduceIte]
      rw [ofNat_mul_eq, hbias, Int.sub_mul]
    · have hgt : j < i := by omega
      simp only [decide_eq_false hlt, Bool.false_eq_true, ↓reduceIte]
      have hpos := (triOff16_pos_lt j i hj hi hgt).1
      have hd_lt := unpackNBlockRaw_lt packed (triOff16 j + (i - j - 1)) hpos
      have hsub : Int.ofNat (N_SCALE - ((unpackNBlockRaw packed).get ((triOff16 j + (i - j - 1)) / 16)).get ((triOff16 j + (i - j - 1)) % 16)) =
          Int.ofNat N_SCALE - Int.ofNat (((unpackNBlockRaw packed).get ((triOff16 j + (i - j - 1)) / 16)).get ((triOff16 j + (i - j - 1)) % 16)) :=
        Int.ofNat_sub (Nat.le_of_lt hd_lt)
      rw [ofNat_mul_eq, hsub, Int.sub_mul, hbias]
      have h2 : Int.ofNat N_SCALE * Int.ofNat N_SCALE = 2 * (16777216 * Int.ofNat N_SCALE) := by decide +kernel
      rw [Int.sub_mul, h2]; omega

private theorem buildNMatrix_skewPT (nByRow : Vec17 (List (Nat × Nat)))
    (a b : Fin 17) (i j : Fin 16) :
    let r1 : Fin 272 := ⟨a.val * 16 + i.val, by omega⟩
    let c1 : Fin 272 := ⟨b.val * 16 + j.val, by omega⟩
    let r2 : Fin 272 := ⟨a.val * 16 + j.val, by omega⟩
    let c2 : Fin 272 := ⟨b.val * 16 + i.val, by omega⟩
    buildNMatrix nByRow r1 c1 = buildNMatrix nByRow c1 r1 ∧
    buildNMatrix nByRow r1 c1 = -buildNMatrix nByRow r2 c2 := by
  have hunp_skew : ∀ pk x y, unpackNEntryInt pk x y = -unpackNEntryInt pk y x := by
    intro pk x y; unfold unpackNEntryInt
    by_cases hxy : x = y
    · subst hxy; simp
    · have h1 : (x == y) = false := beq_false_of_ne hxy
      have h2 : (y == x) = false := beq_false_of_ne (fun h => hxy h.symm)
      simp only [h1, h2, Bool.false_eq_true, ↓reduceIte]
      by_cases hlt : x < y
      · have hgt : ¬ (y < x) := by omega
        simp only [decide_eq_true hlt, decide_eq_false hgt, Bool.false_eq_true, ↓reduceIte]; omega
      · have hgt : y < x := by omega
        simp only [decide_eq_false hlt, decide_eq_true hgt, Bool.false_eq_true, ↓reduceIte]; omega
  dsimp only
  unfold buildNMatrix
  have hda1 : (a.val * 16 + i.val) / 16 = a.val := by omega
  have hma1 : (a.val * 16 + i.val) % 16 = i.val := by omega
  have hdb1 : (b.val * 16 + j.val) / 16 = b.val := by omega
  have hmb1 : (b.val * 16 + j.val) % 16 = j.val := by omega
  have hda2 : (a.val * 16 + j.val) / 16 = a.val := by omega
  have hma2 : (a.val * 16 + j.val) % 16 = j.val := by omega
  have hdb2 : (b.val * 16 + i.val) / 16 = b.val := by omega
  have hmb2 : (b.val * 16 + i.val) % 16 = i.val := by omega
  simp only [hda1, hma1, hdb1, hmb1, hda2, hma2, hdb2, hmb2]
  constructor
  · by_cases hab : a.val < b.val
    · have hba : ¬ (b.val < a.val) := by omega
      simp only [decide_eq_true hab, decide_eq_false hba, Bool.false_eq_true, ↓reduceIte]
    · by_cases hba : b.val < a.val
      · simp only [decide_eq_false hab, decide_eq_true hba, Bool.false_eq_true, ↓reduceIte]
      · simp only [decide_eq_false hab, decide_eq_false hba, Bool.false_eq_true, ↓reduceIte]
  · by_cases hab : a.val < b.val
    · simp only [decide_eq_true hab, ↓reduceIte]
      cases lookupNPacked (nByRow.get a.val) b.val with
      | none => simp
      | some pk => exact hunp_skew pk i.val j.val
    · by_cases hba : b.val < a.val
      · simp only [decide_eq_false hab, decide_eq_true hba, Bool.false_eq_true, ↓reduceIte]
        cases lookupNPacked (nByRow.get b.val) a.val with
        | none => simp
        | some pk => exact hunp_skew pk j.val i.val
      · simp only [decide_eq_false hab, decide_eq_false hba, Bool.false_eq_true, ↓reduceIte]; rfl

private theorem validateNRow_strict_gt (a : Nat) (hasPrev : Bool) (prevB : Nat) (l : List (Nat × Nat))
    (hv : validateNRow a hasPrev prevB l = true) :
    ∀ p ∈ l, a < p.1 ∧ p.1 < 17 ∧ (hasPrev = true → prevB < p.1) := by
  induction l generalizing hasPrev prevB with
  | nil => intro _ h; cases h
  | cons hd tl ih =>
    rcases hd with ⟨b, pk⟩
    unfold validateNRow at hv
    by_cases hc : (decide (a < b) && decide (b < 17) && decide (pk < P25_120) && (!hasPrev || decide (prevB < b))) = true
    · simp only [hc, ↓reduceIte] at hv
      simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hc
      rcases hc with ⟨⟨⟨hab, hb17⟩, _⟩, hprev⟩
      intro p hp
      cases hp with
      | head =>
        refine ⟨hab, hb17, fun htr => ?_⟩
        rcases hprev with hf | hlt
        · rw [htr] at hf; cases hf
        · exact hlt
      | tail _ hmem =>
        rcases ih true b hv p hmem with ⟨h1, h2, h3⟩
        refine ⟨h1, h2, fun htr => ?_⟩
        have hb_lt : b < p.1 := h3 rfl
        rcases hprev with hf | hlt
        · rw [htr] at hf; cases hf
        · omega
    · simp only [hc, Bool.false_eq_true, ↓reduceIte] at hv

private theorem lookupNPacked_of_strict_gt (a : Nat) :
    ∀ (l : List (Nat × Nat)) (prevB b : Nat),
      validateNRow a true prevB l = true → b ≤ prevB →
      lookupNPacked l b = none := by
  intro l
  induction l with
  | nil => intro _ _ _ _; rfl
  | cons hd tl ih =>
    intro prevB b hv hprev
    rcases hd with ⟨b', pk⟩
    unfold validateNRow at hv
    by_cases hc : (decide (a < b') && decide (b' < 17) && decide (pk < P25_120) && (!true || decide (prevB < b'))) = true
    · simp only [hc, ↓reduceIte] at hv
      simp only [Bool.and_eq_true, Bool.not_true, Bool.false_or, decide_eq_true_eq] at hc
      unfold lookupNPacked
      have hne : (b' == b) = false := beq_false_of_ne (by omega)
      simp only [hne, Bool.false_eq_true, ↓reduceIte]
      exact ih b' b hv (by omega)
    · simp only [hc, Bool.false_eq_true, ↓reduceIte] at hv

private theorem br16_pows :
    br16_1 = BR_MASK ^ 1 ∧ br16_2 = BR_MASK ^ 2 ∧ br16_3 = BR_MASK ^ 3 ∧ br16_4 = BR_MASK ^ 4 ∧
    br16_5 = BR_MASK ^ 5 ∧ br16_6 = BR_MASK ^ 6 ∧ br16_7 = BR_MASK ^ 7 ∧ br16_8 = BR_MASK ^ 8 ∧
    br16_9 = BR_MASK ^ 9 ∧ br16_10 = BR_MASK ^ 10 ∧ br16_11 = BR_MASK ^ 11 ∧ br16_12 = BR_MASK ^ 12 ∧
    br16_13 = BR_MASK ^ 13 ∧ br16_14 = BR_MASK ^ 14 ∧ br16_15 = BR_MASK ^ 15 ∧
    BR_POW16 = BR_MASK ^ 16 := by
  decide +kernel

private theorem p18_pows :
    p18_1 = P18_1 ^ 1 ∧ p18_2 = P18_1 ^ 2 ∧ p18_3 = P18_1 ^ 3 ∧ p18_4 = P18_1 ^ 4 ∧
    p18_5 = P18_1 ^ 5 ∧ p18_6 = P18_1 ^ 6 ∧ p18_7 = P18_1 ^ 7 ∧ p18_8 = P18_1 ^ 8 ∧
    p18_9 = P18_1 ^ 9 ∧ p18_10 = P18_1 ^ 10 ∧ p18_11 = P18_1 ^ 11 ∧ p18_12 = P18_1 ^ 12 ∧
    p18_13 = P18_1 ^ 13 ∧ p18_14 = P18_1 ^ 14 ∧ p18_15 = P18_1 ^ 15 ∧
    P18_16 = P18_1 ^ 16 := by
  decide +kernel

private theorem powBRBlock_eq (c : Nat) (hc : c < 17) :
    powBRBlock c = BR_MASK ^ (16 * c) := by
  revert c hc; decide +kernel

private theorem p18Bound_eq (q : Nat) (hq : q < 16) :
    p18Bound q = P18_1 ^ (q + 1) := by
  revert q hq; decide +kernel

private theorem padVec_spec (q : Nat) (hq : q < 16) :
    padFwdVec.get q = sumNat 16 (fun t => (if t ≤ q then 0 else SR_NAT) * BR_MASK ^ t) ∧
    padRevVec.get q = sumNat 16 (fun t => (if 15 - t ≤ q then 0 else SR_NAT) * BR_MASK ^ t) := by
  revert q hq; decide +kernel

private def rChunkDigit (w t : Nat) : Nat := (w / P18_1 ^ t) % P18_1

private theorem zeroChunk18_spec :
    ZERO_FWD46 = sumNat 16 (fun t => rChunkDigit ZERO_CHUNK18 t * BR_MASK ^ t) ∧
    ZERO_FWD46 = sumNat 16 (fun t => rChunkDigit ZERO_CHUNK18 (15 - t) * BR_MASK ^ t) ∧
    ZERO_SUM16 = sumNat 16 (fun t => rChunkDigit ZERO_CHUNK18 t) := by
  decide +kernel

private theorem unpackRChunk18To46_spec {w : Nat} (hw : w < P18_16) :
    (∀ t, t < 16 → rChunkDigit w t < P18_1) ∧
    (unpackRChunk18To46 w).1 = sumNat 16 (fun t => rChunkDigit w t * BR_MASK ^ t) ∧
    (unpackRChunk18To46 w).2.1 = sumNat 16 (fun t => rChunkDigit w (15 - t) * BR_MASK ^ t) ∧
    (unpackRChunk18To46 w).2.2 = sumNat 16 (fun t => rChunkDigit w t) := by
  have hd_lt : ∀ t, t < 16 → rChunkDigit w t < P18_1 := fun t _ =>
    Nat.mod_lt _ (by decide +kernel)
  unfold unpackRChunk18To46
  by_cases hz : (w == ZERO_CHUNK18) = true
  · have hweq : w = ZERO_CHUNK18 := beq_iff_eq.mp hz
    subst hweq
    simp only [beq_self_eq_true, ↓reduceIte]
    exact ⟨hd_lt, zeroChunk18_spec.1, zeroChunk18_spec.2.1, zeroChunk18_spec.2.2⟩
  · simp only [hz, Bool.false_eq_true, ↓reduceIte]
    have hp := p18_pows
    have hbr := br16_pows
    have hd0 : w % P18_1 = rChunkDigit w 0 := by unfold rChunkDigit; simp
    have hd1 : (w / p18_1) % P18_1 = rChunkDigit w 1 := by unfold rChunkDigit; rw [hp.1]
    have hd2 : (w / p18_2) % P18_1 = rChunkDigit w 2 := by unfold rChunkDigit; rw [hp.2.1]
    have hd3 : (w / p18_3) % P18_1 = rChunkDigit w 3 := by unfold rChunkDigit; rw [hp.2.2.1]
    have hd4 : (w / p18_4) % P18_1 = rChunkDigit w 4 := by unfold rChunkDigit; rw [hp.2.2.2.1]
    have hd5 : (w / p18_5) % P18_1 = rChunkDigit w 5 := by unfold rChunkDigit; rw [hp.2.2.2.2.1]
    have hd6 : (w / p18_6) % P18_1 = rChunkDigit w 6 := by unfold rChunkDigit; rw [hp.2.2.2.2.2.1]
    have hd7 : (w / p18_7) % P18_1 = rChunkDigit w 7 := by unfold rChunkDigit; rw [hp.2.2.2.2.2.2.1]
    have hd8 : (w / p18_8) % P18_1 = rChunkDigit w 8 := by unfold rChunkDigit; rw [hp.2.2.2.2.2.2.2.1]
    have hd9 : (w / p18_9) % P18_1 = rChunkDigit w 9 := by unfold rChunkDigit; rw [hp.2.2.2.2.2.2.2.2.1]
    have hd10 : (w / p18_10) % P18_1 = rChunkDigit w 10 := by unfold rChunkDigit; rw [hp.2.2.2.2.2.2.2.2.2.1]
    have hd11 : (w / p18_11) % P18_1 = rChunkDigit w 11 := by unfold rChunkDigit; rw [hp.2.2.2.2.2.2.2.2.2.2.1]
    have hd12 : (w / p18_12) % P18_1 = rChunkDigit w 12 := by unfold rChunkDigit; rw [hp.2.2.2.2.2.2.2.2.2.2.2.1]
    have hd13 : (w / p18_13) % P18_1 = rChunkDigit w 13 := by unfold rChunkDigit; rw [hp.2.2.2.2.2.2.2.2.2.2.2.2.1]
    have hd14 : (w / p18_14) % P18_1 = rChunkDigit w 14 := by unfold rChunkDigit; rw [hp.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
    have hd15 : w / p18_15 = rChunkDigit w 15 := by
      unfold rChunkDigit
      rw [hp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
      have hlt : w / P18_1 ^ 15 < P18_1 := by
        rw [hp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2, Nat.pow_succ] at hw
        exact Nat.div_lt_of_lt_mul hw
      exact (Nat.mod_eq_of_lt hlt).symm
    have hsum16 : ∀ f : Nat → Nat, sumNat 16 f =
        f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 +
        f 8 + f 9 + f 10 + f 11 + f 12 + f 13 + f 14 + f 15 := fun _ => by
      simp only [sumNat, Nat.zero_add]
    refine ⟨hd_lt, ?_, ?_, ?_⟩
    · rw [hsum16]
      rw [hd0, hd1, hd2, hd3, hd4, hd5, hd6, hd7, hd8, hd9, hd10, hd11, hd12, hd13, hd14, hd15,
          hbr.1, hbr.2.1, hbr.2.2.1, hbr.2.2.2.1, hbr.2.2.2.2.1, hbr.2.2.2.2.2.1,
          hbr.2.2.2.2.2.2.1, hbr.2.2.2.2.2.2.2.1, hbr.2.2.2.2.2.2.2.2.1, hbr.2.2.2.2.2.2.2.2.2.1,
          hbr.2.2.2.2.2.2.2.2.2.2.1, hbr.2.2.2.2.2.2.2.2.2.2.2.1, hbr.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hbr.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hbr.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          Nat.pow_zero, Nat.mul_one]
    · rw [hsum16]
      rw [hd0, hd1, hd2, hd3, hd4, hd5, hd6, hd7, hd8, hd9, hd10, hd11, hd12, hd13, hd14, hd15,
          hbr.1, hbr.2.1, hbr.2.2.1, hbr.2.2.2.1, hbr.2.2.2.2.1, hbr.2.2.2.2.2.1,
          hbr.2.2.2.2.2.2.1, hbr.2.2.2.2.2.2.2.1, hbr.2.2.2.2.2.2.2.2.1, hbr.2.2.2.2.2.2.2.2.2.1,
          hbr.2.2.2.2.2.2.2.2.2.2.1, hbr.2.2.2.2.2.2.2.2.2.2.2.1, hbr.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hbr.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hbr.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          Nat.pow_zero, Nat.mul_one]
    · rw [hsum16]
      rw [hd0, hd1, hd2, hd3, hd4, hd5, hd6, hd7, hd8, hd9, hd10, hd11, hd12, hd13, hd14, hd15]

private theorem revList_eq {α : Type} (xs acc : List α) : revList xs acc = xs.reverse ++ acc := by
  induction xs generalizing acc with
  | nil => simp [revList]
  | cons a tl ih => simp only [revList, List.reverse_cons, List.append_assoc, List.cons_append, List.nil_append]; exact ih (a :: acc)

private def rColDigit (b q : Nat) (chunks : List Nat) (k : Nat) : Nat :=
  let c := k / 16; let t := k % 16
  if decide (c < b) then rChunkDigit (chunks.getD c 0) t
  else if c == b && decide (t ≤ q) then rChunkDigit (chunks.getD b 0) t
  else SR_NAT

private theorem rcol_step_comb_gen (B c : Nat) (g : Nat → Nat) (fp0 rp0 sp0 fc rc sRaw : Nat)
    (hfp0 : fp0 = sumNat (16 * c) (fun k => g k * B ^ k))
    (hrp0 : rp0 = sumNat (16 * c) (fun k => g (16 * c - 1 - k) * B ^ k))
    (hsp0 : sp0 = sumNat (16 * c) g)
    (hfc0 : fc = sumNat 16 (fun t => g (16 * c + t) * B ^ t))
    (hrc0 : rc = sumNat 16 (fun t => g (16 * c + (15 - t)) * B ^ t))
    (hsRaw0 : sRaw = sumNat 16 (fun t => g (16 * c + t))) :
    fp0 + fc * B ^ (16 * c) = sumNat (16 * (c + 1)) (fun k => g k * B ^ k) ∧
    rp0 * B ^ 16 + rc = sumNat (16 * (c + 1)) (fun k => g (16 * (c + 1) - 1 - k) * B ^ k) ∧
    sp0 + sRaw = sumNat (16 * (c + 1)) g := by
  have h16c : 16 * (c + 1) = 16 * c + 16 := by omega
  refine ⟨?_, ?_, ?_⟩
  · rw [h16c, sumNat_add_split (16 * c) 16, ← hfp0, hfc0, ← sumNat_mul_right]
    congr 1; apply sumNat_congr; intro t _
    rw [Nat.mul_assoc, ← Nat.pow_add, Nat.add_comm t (16 * c)]
  · rw [h16c, show 16 * c + 16 = 16 + 16 * c by omega, sumNat_add_split 16 (16 * c), Nat.add_comm]
    congr 1
    · rw [hrc0]; apply sumNat_congr; intro t ht; congr 1; congr 1; omega
    · rw [hrp0, ← sumNat_mul_right]
      apply sumNat_congr; intro k hk
      rw [Nat.mul_assoc, ← Nat.pow_add, Nat.add_comm k 16]
      congr 1; congr 1; omega
  · rw [h16c, sumNat_add_split (16 * c) 16, hsp0, hsRaw0]

private theorem unpackRColChunks_zero_nil (q c fp rp sp : Nat) (accRev : List (Nat × Nat)) :
    unpackRColChunks q 0 c [] fp rp sp accRev = some { prefs := revList accRev [], revFull := rp } := rfl

private theorem unpackRColChunks_zero_cons (q c w : Nat) (tl : List Nat) (fp rp sp : Nat) (accRev : List (Nat × Nat)) :
    unpackRColChunks q 0 c (w :: tl) fp rp sp accRev = none := rfl

private theorem unpackRColChunks_succ_nil (q r c fp rp sp : Nat) (accRev : List (Nat × Nat)) :
    unpackRColChunks q (r + 1) c [] fp rp sp accRev = none := rfl

private theorem unpackRColChunks_spec (b q : Nat) (hb : b < 17) (hq : q < 16)
    (chunks : List Nat) {pc : PackedRCol}
    (h : unpackRColChunks q (b + 1) 0 chunks 0 0 0 [] = some pc) :
    (∀ k, rColDigit b q chunks k < P18_1) ∧
    (∀ k, 16 * b + q < k → rColDigit b q chunks k = SR_NAT) ∧
    pc.prefs.length = b + 1 ∧
    (∀ a, a ≤ b →
      pc.prefs.getD a (0, 0) =
        (sumNat (16 * (a + 1)) (fun k => rColDigit b q chunks k * BR_MASK ^ k),
         sumNat (16 * (a + 1)) (fun k => rColDigit b q chunks k))) ∧
    pc.revFull = sumNat (16 * (b + 1)) (fun k => rColDigit b q chunks (16 * (b + 1) - 1 - k) * BR_MASK ^ k) := by
  have hd_lt : ∀ k, rColDigit b q chunks k < P18_1 := by
    intro k; unfold rColDigit; dsimp only
    split
    · exact Nat.mod_lt _ (by decide +kernel)
    · split
      · exact Nat.mod_lt _ (by decide +kernel)
      · decide +kernel
  have htri : ∀ k, 16 * b + q < k → rColDigit b q chunks k = SR_NAT := by
    intro k hk; unfold rColDigit
    have h1 : ¬ (k / 16 < b) := by omega
    have h2 : ¬ (k / 16 = b ∧ k % 16 ≤ q) := by omega
    simp only [decide_eq_false h1, Bool.false_eq_true, ↓reduceIte]
    have hbf : ((k / 16 == b) && decide (k % 16 ≤ q)) = false := by
      cases hc : (k / 16 == b)
      · simp
      · simp only [beq_iff_eq] at hc; simp [decide_eq_false (by omega : ¬ (k % 16 ≤ q))]
    simp [hbf]
  have hgen : ∀ (rem c : Nat) (rest : List Nat) (fp rp sp : Nat) (accRev : List (Nat × Nat)) (res : PackedRCol),
      0 < rem →
      c + rem = b + 1 →
      rest = chunks.drop c →
      fp = sumNat (16 * c) (fun k => rColDigit b q chunks k * BR_MASK ^ k) →
      rp = sumNat (16 * c) (fun k => rColDigit b q chunks (16 * c - 1 - k) * BR_MASK ^ k) →
      sp = sumNat (16 * c) (fun k => rColDigit b q chunks k) →
      accRev.length = c →
      (∀ a, a < c → (accRev.reverse).getD a (0, 0) =
        (sumNat (16 * (a + 1)) (fun k => rColDigit b q chunks k * BR_MASK ^ k),
         sumNat (16 * (a + 1)) (fun k => rColDigit b q chunks k))) →
      unpackRColChunks q rem c rest fp rp sp accRev = some res →
      res.prefs.length = b + 1 ∧
      (∀ a, a ≤ b →
        res.prefs.getD a (0, 0) =
          (sumNat (16 * (a + 1)) (fun k => rColDigit b q chunks k * BR_MASK ^ k),
           sumNat (16 * (a + 1)) (fun k => rColDigit b q chunks k))) ∧
      res.revFull = sumNat (16 * (b + 1)) (fun k => rColDigit b q chunks (16 * (b + 1) - 1 - k) * BR_MASK ^ k) := by
    intro rem
    induction rem with
    | zero => intro _ _ _ _ _ _ _ hpos; omega
    | succ r ih =>
      intro c rest fp rp sp accRev res _ hcr hrest hfp hrp hsp halen hacc hEq
      cases rest with
      | nil => rw [unpackRColChunks_succ_nil] at hEq; cases hEq
      | cons w tl =>
        have hw_get : chunks.getD c 0 = w := by
          have h1 : (chunks.drop c).getD 0 0 = w := by rw [← hrest]; rfl
          have h2 : (chunks.drop c).getD 0 0 = chunks.getD c 0 := by
            simp only [List.getD, List.getElem?_drop, Nat.add_zero]
          rw [← h2, h1]
        have htl_drop : tl = chunks.drop (c + 1) := by
          have : (chunks.drop c).tail = chunks.drop (c + 1) := by simp [List.tail_drop]
          rw [← this, ← hrest]; rfl
        have hstep_comb : ∀ (fc rc sRaw : Nat),
            fc = sumNat 16 (fun t => rColDigit b q chunks (16 * c + t) * BR_MASK ^ t) →
            rc = sumNat 16 (fun t => rColDigit b q chunks (16 * c + (15 - t)) * BR_MASK ^ t) →
            sRaw = sumNat 16 (fun t => rColDigit b q chunks (16 * c + t)) →
            fp + fc * powBRBlock c = sumNat (16 * (c + 1)) (fun k => rColDigit b q chunks k * BR_MASK ^ k) ∧
            rp * BR_POW16 + rc = sumNat (16 * (c + 1)) (fun k => rColDigit b q chunks (16 * (c + 1) - 1 - k) * BR_MASK ^ k) ∧
            sp + sRaw = sumNat (16 * (c + 1)) (fun k => rColDigit b q chunks k) := by
          intro fc rc sRaw hfc hrc hsRaw
          rw [powBRBlock_eq c (by omega), br16_pows.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
          exact rcol_step_comb_gen BR_MASK c (rColDigit b q chunks) fp rp sp fc rc sRaw hfp hrp hsp hfc hrc hsRaw
        unfold unpackRColChunks at hEq
        cases r with
        | zero =>
          have hcb : c = b := by omega
          rw [hcb] at hw_get hstep_comb halen
          simp only [beq_self_eq_true, ↓reduceIte] at hEq
          cases tl with
          | cons _ _ => cases hEq
          | nil =>
            by_cases hwb : w < p18Bound q
            · simp only [decide_eq_true hwb, ↓reduceIte] at hEq
              injection hEq with hpc
              have hw16 : w < P18_16 := by
                have hle : p18Bound q ≤ P18_16 := by
                  rw [p18Bound_eq q hq, p18_pows.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
                  exact Nat.pow_le_pow_right (by decide +kernel) (by omega)
                exact Nat.lt_of_lt_of_le hwb hle
              have hw_hi0 : ∀ t, q < t → t < 16 → rChunkDigit w t = 0 := by
                intro t hqt ht16
                unfold rChunkDigit
                have hlt : w < P18_1 ^ t := by
                  rw [p18Bound_eq q hq] at hwb
                  exact Nat.lt_of_lt_of_le hwb (Nat.pow_le_pow_right (by decide +kernel) (by omega))
                rw [Nat.div_eq_of_lt hlt]; rfl
              rcases unpackRChunk18To46_spec hw16 with ⟨_, hfc0, hrc0, hs0⟩
              have hdig_b : ∀ t, t < 16 →
                  rColDigit b q chunks (16 * b + t) = rChunkDigit w t + (if t ≤ q then 0 else SR_NAT) := by
                intro t ht
                unfold rColDigit; dsimp only
                have hd : (16 * b + t) / 16 = b := by omega
                have hm : (16 * b + t) % 16 = t := by omega
                rw [hd, hm, decide_eq_false (Nat.lt_irrefl b), if_neg (by decide), beq_self_eq_true, Bool.true_and, hw_get]
                by_cases htq : t ≤ q
                · simp [htq]
                · simp [htq, hw_hi0 t (by omega) ht]
              have hfc : (unpackRChunk18To46 w).1 + padFwdVec.get q =
                  sumNat 16 (fun t => rColDigit b q chunks (16 * b + t) * BR_MASK ^ t) := by
                rw [hfc0, (padVec_spec q hq).1, ← sumNat_add]
                apply sumNat_congr; intro t ht; rw [hdig_b t ht, Nat.add_mul]
              have hrc : (unpackRChunk18To46 w).2.1 + padRevVec.get q =
                  sumNat 16 (fun t => rColDigit b q chunks (16 * b + (15 - t)) * BR_MASK ^ t) := by
                rw [hrc0, (padVec_spec q hq).2, ← sumNat_add]
                apply sumNat_congr; intro t ht; rw [hdig_b (15 - t) (by omega), Nat.add_mul]
              have hsRaw : (unpackRChunk18To46 w).2.2 + (15 - q) * SR_NAT =
                  sumNat 16 (fun t => rColDigit b q chunks (16 * b + t)) := by
                have hpadS_all : ∀ q' : Fin 16, (15 - q'.val) * SR_NAT = sumNat 16 (fun t => if t ≤ q'.val then 0 else SR_NAT) := by
                  decide +kernel
                rw [hs0, hpadS_all ⟨q, hq⟩, ← sumNat_add]
                apply sumNat_congr; intro t ht; exact (hdig_b t ht).symm
              rcases hstep_comb _ _ _ hfc hrc hsRaw with ⟨hfp', hrp', hsp'⟩
              rw [← hpc]
              dsimp only
              rw [revList_eq, List.append_nil, List.reverse_cons]
              refine ⟨by simp [halen], ?_, hrp'⟩
              intro a ha
              by_cases hab : a = b
              · subst a
                have hlenR : accRev.reverse.length = b := by simp [halen]
                simp only [List.getD, List.getElem?_append_right (by omega : accRev.reverse.length ≤ b),
                  hlenR, Nat.sub_self, List.getElem?_cons_zero, Option.getD_some]
                rw [hcb, hfp', hsp']
              · have hlenR : accRev.reverse.length = b := by simp [halen]
                simp only [List.getD, List.getElem?_append_left (by omega : a < accRev.reverse.length)]
                exact hacc a (by omega)
            · simp only [decide_eq_false hwb, Bool.false_eq_true, ↓reduceIte] at hEq; cases hEq
        | succ r' =>
          have hcb : c < b := by omega
          simp only [show (r' + 1 == 0) = false from rfl, Bool.false_eq_true, ↓reduceIte] at hEq
          by_cases hw16 : w < P18_16
          · simp only [decide_eq_true hw16, ↓reduceIte] at hEq
            rcases unpackRChunk18To46_spec hw16 with ⟨_, hfc0, hrc0, hs0⟩
            have hdig_c : ∀ t, t < 16 → rColDigit b q chunks (16 * c + t) = rChunkDigit w t := by
              intro t ht; unfold rColDigit; dsimp only
              have hd : (16 * c + t) / 16 = c := by omega
              have hm : (16 * c + t) % 16 = t := by omega
              rw [hd, hm, decide_eq_true hcb, if_pos rfl, hw_get]
            have hfc : (unpackRChunk18To46 w).1 = sumNat 16 (fun t => rColDigit b q chunks (16 * c + t) * BR_MASK ^ t) := by
              rw [hfc0]; apply sumNat_congr; intro t ht; rw [hdig_c t ht]
            have hrc : (unpackRChunk18To46 w).2.1 = sumNat 16 (fun t => rColDigit b q chunks (16 * c + (15 - t)) * BR_MASK ^ t) := by
              rw [hrc0]; apply sumNat_congr; intro t ht; rw [hdig_c (15 - t) (by omega)]
            have hsRaw : (unpackRChunk18To46 w).2.2 = sumNat 16 (fun t => rColDigit b q chunks (16 * c + t)) := by
              rw [hs0]; apply sumNat_congr; intro t ht; rw [hdig_c t ht]
            rcases hstep_comb _ _ _ hfc hrc hsRaw with ⟨hfp', hrp', hsp'⟩
            refine ih (c + 1) tl _ _ _ _ res (by omega) (by omega) htl_drop hfp' hrp' hsp' (by simp [halen]) ?_ hEq
            intro a ha
            rw [List.reverse_cons]
            have hlenR : accRev.reverse.length = c := by simp [halen]
            by_cases hac : a = c
            · subst a
              simp only [List.getD, List.getElem?_append_right (by omega : accRev.reverse.length ≤ c),
                hlenR, Nat.sub_self, List.getElem?_cons_zero, Option.getD_some]
              rw [hfp', hsp']
            · simp only [List.getD, List.getElem?_append_left (by omega : a < accRev.reverse.length)]
              exact hacc a (by omega)
          · simp only [decide_eq_false hw16, Bool.false_eq_true, ↓reduceIte] at hEq; cases hEq
  rcases hgen (b + 1) 0 chunks 0 0 0 [] pc (by omega) (by omega) (by simp) rfl rfl rfl rfl (fun _ ha => by omega) h with
    ⟨hlen, hprefs, hrev⟩
  exact ⟨hd_lt, htri, hlen, hprefs, hrev⟩

/-! #### 10.6 `cellAbsOff_spec`, `cellPosDiag_spec`, `procOuterRows_spec` & `checkOrbitCertFWHT_spec` -/

private theorem cellAbsOff_spec (didj shift biasNat : Nat) (h : Int) (hasN : Bool)
    (nBiased qVal sumAB : Nat) :
    let nVal : Int := if hasN then Int.ofNat nBiased - Int.ofNat N_BIAS_NAT else 0
    let rtr : Int := Int.ofNat (qVal + biasNat) - Int.ofNat (SR_NAT * sumAB)
    cellAbsOff didj shift biasNat h hasN nBiased qVal sumAB =
      Int.natAbs (Int.ofNat didj * (h + nVal) - rtr * Int.ofNat shift) := by
  dsimp only
  unfold cellAbsOff absDiffNat
  have hdiff : ∀ a b : Nat, (a - b) + (b - a) = Int.natAbs (Int.ofNat a - Int.ofNat b) := by
    intro a b
    by_cases hle : a ≤ b
    · have h0 : a - b = 0 := Nat.sub_eq_zero_of_le hle
      have hsub : Int.ofNat a - Int.ofNat b = -(Int.ofNat (b - a)) := by simp only [ofNat_eq_cast]; omega
      rw [h0, Nat.zero_add, hsub, Int.natAbs_neg]; rfl
    · have hle' : b ≤ a := by omega
      have h0 : b - a = 0 := Nat.sub_eq_zero_of_le hle'
      have hsub : Int.ofNat a - Int.ofNat b = Int.ofNat (a - b) := by simp only [ofNat_eq_cast]; omega
      rw [h0, Nat.add_zero, hsub]; rfl
  have hrtr : (Int.ofNat (qVal + biasNat) - Int.ofNat (SR_NAT * sumAB)) * Int.ofNat shift =
      Int.ofNat ((qVal + biasNat) * shift) - Int.ofNat (SR_NAT * sumAB * shift) := by
    rw [Int.sub_mul, ← ofNat_mul_eq, ← ofNat_mul_eq]
  cases hasN with
  | false =>
    cases h with
    | ofNat k =>
      simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero, hrtr, hdiff]
      congr 1; simp only [ofNat_add_eq, ofNat_mul_eq]; omega
    | negSucc k =>
      have hns : Int.negSucc k = -(Int.ofNat (k + 1)) := by simp only [ofNat_eq_cast]; omega
      simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero, hrtr, hdiff, hns]
      congr 1; rw [Int.mul_neg]; simp only [ofNat_add_eq, ofNat_mul_eq]; omega
  | true =>
    cases h with
    | ofNat k =>
      simp only [↓reduceIte, hrtr, hdiff]
      congr 1; rw [Int.mul_add, Int.mul_sub]; simp only [ofNat_add_eq, ofNat_mul_eq]; omega
    | negSucc k =>
      have hns : Int.negSucc k = -(Int.ofNat (k + 1)) := by simp only [ofNat_eq_cast]; omega
      simp only [↓reduceIte, hrtr, hdiff, hns]
      congr 1; rw [Int.mul_add, Int.mul_sub, Int.mul_neg]; simp only [ofNat_add_eq, ofNat_mul_eq]; omega

private theorem cellPosDiag_spec (didj shift biasNat : Nat) (h : Int) (qVal sumAB offSum : Nat)
    (hlt : offSum < cellPosDiag didj shift biasNat h qVal sumAB) :
    let rtr : Int := Int.ofNat (qVal + biasNat) - Int.ofNat (SR_NAT * sumAB)
    Int.ofNat offSum < Int.ofNat didj * h - rtr * Int.ofNat shift := by
  dsimp only
  unfold cellPosDiag at hlt
  have hrtr : (Int.ofNat (qVal + biasNat) - Int.ofNat (SR_NAT * sumAB)) * Int.ofNat shift =
      Int.ofNat ((qVal + biasNat) * shift) - Int.ofNat (SR_NAT * sumAB * shift) := by
    rw [Int.sub_mul, ← ofNat_mul_eq, ← ofNat_mul_eq]
  rw [hrtr]
  cases h with
  | ofNat k =>
    simp only at hlt
    rw [← ofNat_mul_eq]
    simp only [ofNat_eq_cast]
    omega
  | negSucc k =>
    simp only at hlt
    have hns : Int.negSucc k = -(Int.ofNat (k + 1)) := by simp only [ofNat_eq_cast]; omega
    rw [hns, Int.mul_neg, ← ofNat_mul_eq]
    simp only [ofNat_eq_cast]
    omega

private theorem getS4ABLe_eq_getS4 (b : BaseBlocks34) (aIdx bIdx i j : Nat) (hab : aIdx ≤ bIdx) :
    b.getS4ABLe aIdx bIdx i j = b.getS4 aIdx bIdx i j := by
  unfold BaseBlocks34.getS4ABLe BaseBlocks34.getS4 sort4ABLe sort4 sort2
  simp only [decide_eq_true hab, ↓reduceIte]

private theorem sort2_comm (x y : Nat) : sort2 x y = sort2 y x := by
  unfold sort2
  by_cases hxy : x ≤ y
  · by_cases hyx : y ≤ x
    · have : x = y := by omega
      subst this; rfl
    · simp only [decide_eq_true hxy, decide_eq_false hyx, Bool.false_eq_true, ↓reduceIte]
  · have hyx : y ≤ x := by omega
    simp only [decide_eq_false hxy, decide_eq_true hyx, Bool.false_eq_true, ↓reduceIte]

private theorem sort2_eq_min_max (a b : Nat) : sort2 a b = (min a b, max a b) := by
  unfold sort2; by_cases h : a ≤ b
  · rw [decide_eq_true h, if_pos rfl]; congr 1 <;> omega
  · rw [decide_eq_false h, if_neg (by decide)]; congr 1 <;> omega

private theorem sort3_symm_23 (a i j : Nat) : sort3 a i j = sort3 a j i := by
  unfold sort3
  simp only [sort2_eq_min_max]
  refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega))

private theorem sort4_symm_34 (a b i j : Nat) : sort4 a b i j = sort4 a b j i := by
  unfold sort4; rw [sort2_comm i j]

private theorem sort4_symm_12_34 (a b i j : Nat) : sort4 a b i j = sort4 b a j i := by
  unfold sort4; rw [sort2_comm a b, sort2_comm i j]

private theorem getG3_symm (b : BaseBlocks34) (a i j : Nat) : b.getG3 a i j = b.getG3 a j i := by
  unfold BaseBlocks34.getG3; rw [sort3_symm_23]

private theorem getS4_symm_ij (b : BaseBlocks34) (aIdx bIdx i j : Nat) :
    b.getS4 aIdx bIdx i j = b.getS4 aIdx bIdx j i := by
  unfold BaseBlocks34.getS4; rw [sort4_symm_34]

private theorem getS4_symm_both (b : BaseBlocks34) (aIdx bIdx i j : Nat) :
    b.getS4 aIdx bIdx i j = b.getS4 bIdx aIdx j i := by
  unfold BaseBlocks34.getS4; rw [sort4_symm_12_34]

private theorem getM0_symm (b : BaseBlocks34) (i j : Nat) : b.getM0 i j = b.getM0 j i := by
  unfold BaseBlocks34.getM0
  by_cases hij : i ≤ j <;> by_cases hji : j ≤ i <;> simp [hij, hji]
  · have : i = j := by omega
    subst this; rfl
  · omega

private theorem getQab_symm (b : BaseBlocks34) (i j : Nat) : b.getQab i j = b.getQab j i := by
  unfold BaseBlocks34.getQab
  by_cases hij : i ≤ j <;> by_cases hji : j ≤ i <;> simp [hij, hji]
  · have : i = j := by omega
    subst this; rfl
  · omega



private theorem certMatrixH35_symm
    (base : BaseBlocks34) (k0Num32 : Vec16I) (useClip : Bool)
    (sig20 gam20 : Fin 16 → Fin 16 → Int)
    (hsig : ∀ i j, sig20 i j = sig20 j i)
    (hgam : ∀ i j, gam20 i j = gam20 j i)
    (facets : List (Vec16I × (Fin 16 → Fin 16 → Int)))
    (hfac : ∀ f ∈ facets, ∀ i j, f.2 i j = f.2 j i)
    (N : Fin 272 → Fin 272 → Int)
    (hN : ∀ p q, N p q = N q p)
    (p q : Fin 272) :
    certMatrixH35 base k0Num32 useClip sig20 gam20 facets N p q =
    certMatrixH35 base k0Num32 useClip sig20 gam20 facets N q p := by
  have hfac_m0 : ∀ i j,
      facets.foldl (fun acc (_, L) => acc + L i j * 2048) 0 =
      facets.foldl (fun acc (_, L) => acc + L j i * 2048) 0 := by
    intro i j
    have hrec : ∀ (l : List (Vec16I × (Fin 16 → Fin 16 → Int))) (init : Int),
        (∀ f ∈ l, ∀ x y, f.2 x y = f.2 y x) →
        l.foldl (fun acc (_, L) => acc + L i j * 2048) init =
        l.foldl (fun acc (_, L) => acc + L j i * 2048) init := by
      intro l; induction l with
      | nil => intro _ _; rfl
      | cons hd tl ih =>
        intro init hl
        simp only [List.foldl_cons, hl hd (List.mem_cons_self ..) i j]
        exact ih _ (fun f hf => hl f (List.mem_cons_of_mem _ hf))
    exact hrec facets 0 hfac
  have hfac_s4 : ∀ aIdx bIdx i j,
      facets.foldl (fun acc (w, L) => acc + (w.getNat aIdx * w.getNat bIdx * 32768) * L i j) 0 =
      facets.foldl (fun acc (w, L) => acc + (w.getNat bIdx * w.getNat aIdx * 32768) * L j i) 0 := by
    intro aIdx bIdx i j
    have hrec : ∀ (l : List (Vec16I × (Fin 16 → Fin 16 → Int))) (init : Int),
        (∀ f ∈ l, ∀ x y, f.2 x y = f.2 y x) →
        l.foldl (fun acc (w, L) => acc + (w.getNat aIdx * w.getNat bIdx * 32768) * L i j) init =
        l.foldl (fun acc (w, L) => acc + (w.getNat bIdx * w.getNat aIdx * 32768) * L j i) init := by
      intro l; induction l with
      | nil => intro _ _; rfl
      | cons hd tl ih =>
        intro init hl
        simp only [List.foldl_cons, hl hd (List.mem_cons_self ..) i j,
          Int.mul_comm (hd.1.getNat aIdx) (hd.1.getNat bIdx)]
        exact ih _ (fun f hf => hl f (List.mem_cons_of_mem _ hf))
    exact hrec facets 0 hfac
  unfold certMatrixH35
  dsimp only
  rw [hN p q]
  congr 1
  by_cases ha : p.val / 16 = 0 <;> by_cases hb : q.val / 16 = 0
  · simp only [ha, hb, beq_self_eq_true, Bool.and_self, ↓reduceIte]
    rw [getM0_symm, hsig, hgam, hfac_m0]
    by_cases hij : p.val % 16 = q.val % 16
    · simp [hij]
    · have h1 : (p.val % 16 == q.val % 16) = false := beq_false_of_ne hij
      have h2 : (q.val % 16 == p.val % 16) = false := beq_false_of_ne (fun h => hij h.symm)
      simp [h1, h2]
  · have hbf : (q.val / 16 == 0) = false := beq_false_of_ne hb
    simp only [ha, hbf, beq_self_eq_true, Bool.and_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    rw [getG3_symm, hgam]
    by_cases hij : p.val % 16 = q.val % 16
    · simp [hij]
    · have h1 : (p.val % 16 == q.val % 16) = false := beq_false_of_ne hij
      have h2 : (q.val % 16 == p.val % 16) = false := beq_false_of_ne (fun h => hij h.symm)
      simp [h1, h2]
  · have haf : (p.val / 16 == 0) = false := beq_false_of_ne ha
    simp only [haf, hb, beq_self_eq_true, Bool.and_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    rw [getG3_symm, hgam]
    by_cases hij : p.val % 16 = q.val % 16
    · simp [hij]
    · have h1 : (p.val % 16 == q.val % 16) = false := beq_false_of_ne hij
      have h2 : (q.val % 16 == p.val % 16) = false := beq_false_of_ne (fun h => hij h.symm)
      simp [h1, h2]
  · have haf : (p.val / 16 == 0) = false := beq_false_of_ne ha
    have hbf : (q.val / 16 == 0) = false := beq_false_of_ne hb
    simp only [haf, hbf, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    rw [getS4_symm_both, getQab_symm, hsig, hgam, hfac_s4]
    by_cases hab : p.val / 16 - 1 = q.val / 16 - 1 <;> by_cases hij : p.val % 16 = q.val % 16
    · simp [hab, hij]
    · have h1 : (p.val % 16 == q.val % 16) = false := beq_false_of_ne hij
      have h2 : (q.val % 16 == p.val % 16) = false := beq_false_of_ne (fun h => hij h.symm)
      simp [hab, h1, h2]
    · have h1 : (p.val / 16 - 1 == q.val / 16 - 1) = false := beq_false_of_ne hab
      have h2 : (q.val / 16 - 1 == p.val / 16 - 1) = false := beq_false_of_ne (fun h => hab h.symm)
      simp [h1, h2, hij]
    · have h1 : (p.val / 16 - 1 == q.val / 16 - 1) = false := beq_false_of_ne hab
      have h2 : (q.val / 16 - 1 == p.val / 16 - 1) = false := beq_false_of_ne (fun h => hab h.symm)
      have h3 : (p.val % 16 == q.val % 16) = false := beq_false_of_ne hij
      have h4 : (q.val % 16 == p.val % 16) = false := beq_false_of_ne (fun h => hij h.symm)
      simp [h1, h2, h3, h4]

private theorem evalBlockH35NoN_eq_certMatrixH35
    (base : BaseBlocks34) (k0Num32 : Vec16I) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (sigF gamF : Fin 16 → Fin 16 → Int)
    (hsig : ∀ i j : Fin 16, (sig20.get i.val).getNat j.val = sigF i j)
    (hgam : ∀ i j : Fin 16, (gam20.get i.val).getNat j.val = gamF i j)
    (facetPairs : List (Vec16I × Vec16 Vec16I))
    (facets : List (Vec16I × (Fin 16 → Fin 16 → Int)))
    (hflen : facetPairs.length = facets.length)
    (hfget : ∀ k, k < facets.length →
      let fp := facetPairs.getD k (zeroVec16I, zeroMat16I)
      let ff := facets.getD k (zeroVec16I, fun _ _ => 0)
      fp.1 = ff.1 ∧ ∀ i j : Fin 16, (fp.2.get i.val).getNat j.val = ff.2 i j)
    (a b : Nat) (ha : a < 17) (hb : b < 17) (hab : a ≤ b)
    (i j : Fin 16) :
    let qabVal := if a == 0 then 0 else base.getQab (a - 1) (b - 1)
    let gShB := if a == 0 && b != 0 then base.gSh.getNat (b - 1) else 0
    let kaClip := if a == 0 && b != 0 && useClip then k0Num32.getNat (b - 1) * 1024 else 0
    let blkFacets := if a == 0 then [] else filterBlockFacets (a - 1) (b - 1) facetPairs
    evalBlockH35NoN base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs blkFacets
      a b qabVal gShB kaClip i.val j.val =
    certMatrixH35 base k0Num32 useClip sigF gamF facets (fun _ _ => 0)
      ⟨a * 16 + i.val, by omega⟩ ⟨b * 16 + j.val, by omega⟩ := by
  have hfac_m0 :
      sumFacetM0Entry i.val j.val facetPairs 0 =
      facets.foldl (fun acc (_, L) => acc + L i j * 2048) 0 := by
    have hrec : ∀ (l1 : List (Vec16I × Vec16 Vec16I)) (l2 : List (Vec16I × (Fin 16 → Fin 16 → Int))) (init : Int),
        l1.length = l2.length →
        (∀ k, k < l2.length →
          let fp := l1.getD k (zeroVec16I, zeroMat16I)
          let ff := l2.getD k (zeroVec16I, fun _ _ => 0)
          fp.1 = ff.1 ∧ ∀ x y : Fin 16, (fp.2.get x.val).getNat y.val = ff.2 x y) →
        sumFacetM0Entry i.val j.val l1 init = l2.foldl (fun acc (_, L) => acc + L i j * 2048) init := by
      intro l1
      induction l1 with
      | nil =>
        intro l2 init hlen _; cases l2 with | nil => rfl | cons _ _ => simp at hlen
      | cons p1 t1 ih =>
        intro l2 init hlen hget
        cases l2 with
        | nil => simp at hlen
        | cons p2 t2 =>
          simp only [List.length_cons] at hlen
          have h0 := hget 0 (by simp only [List.length_cons]; omega)
          simp only [List.getD, List.getElem?_cons_zero, Option.getD_some] at h0
          unfold sumFacetM0Entry
          simp only [List.foldl_cons, h0.2 i j]
          exact ih t2 _ (by omega) (fun k hk => by
            have hk' := hget (k + 1) (by simp only [List.length_cons]; omega)
            simp only [List.getD, List.getElem?_cons_succ] at hk'
            exact hk')
    exact hrec facetPairs facets 0 hflen hfget
  have hfac_s4 : ∀ aIdx bIdx,
      sumFacetEntry i.val j.val (filterBlockFacets aIdx bIdx facetPairs) 0 =
      facets.foldl (fun acc (w, L) => acc + (w.getNat aIdx * w.getNat bIdx * 32768) * L i j) 0 := by
    intro aIdx bIdx
    have hrec : ∀ (l1 : List (Vec16I × Vec16 Vec16I)) (l2 : List (Vec16I × (Fin 16 → Fin 16 → Int))) (init : Int),
        l1.length = l2.length →
        (∀ k, k < l2.length →
          let fp := l1.getD k (zeroVec16I, zeroMat16I)
          let ff := l2.getD k (zeroVec16I, fun _ _ => 0)
          fp.1 = ff.1 ∧ ∀ x y : Fin 16, (fp.2.get x.val).getNat y.val = ff.2 x y) →
        sumFacetEntry i.val j.val (filterBlockFacets aIdx bIdx l1) init =
        l2.foldl (fun acc (w, L) => acc + (w.getNat aIdx * w.getNat bIdx * 32768) * L i j) init := by
      intro l1
      induction l1 with
      | nil =>
        intro l2 init hlen _; cases l2 with | nil => rfl | cons _ _ => simp at hlen
      | cons p1 t1 ih =>
        intro l2 init hlen hget
        cases l2 with
        | nil => simp at hlen
        | cons p2 t2 =>
          simp only [List.length_cons] at hlen
          have h0 := hget 0 (by simp only [List.length_cons]; omega)
          simp only [List.getD, List.getElem?_cons_zero, Option.getD_some] at h0
          unfold filterBlockFacets
          simp only [List.foldl_cons, ← h0.1, ← h0.2 i j]
          by_cases hz : (p1.1.getNat aIdx == 0 || p1.1.getNat bIdx == 0) = true
          · simp only [hz, ↓reduceIte]
            simp only [Bool.or_eq_true, beq_iff_eq] at hz
            have h0mul : (p1.1.getNat aIdx * p1.1.getNat bIdx * 32768) * (p1.2.get i.val).getNat j.val = 0 := by
              rcases hz with h1 | h2
              · simp [h1]
              · simp [h2]
            rw [h0mul, Int.add_zero]
            exact ih t2 init (by omega) (fun k hk => by
              have hk' := hget (k + 1) (by simp only [List.length_cons]; omega)
              simp only [List.getD, List.getElem?_cons_succ] at hk'
              exact hk')
          · simp only [hz, Bool.false_eq_true, ↓reduceIte, sumFacetEntry]
            exact ih t2 _ (by omega) (fun k hk => by
              have hk' := hget (k + 1) (by simp only [List.length_cons]; omega)
              simp only [List.getD, List.getElem?_cons_succ] at hk'
              exact hk')
    exact hrec facetPairs facets 0 hflen hfget
  dsimp only
  unfold evalBlockH35NoN certMatrixH35
  have hda : (a * 16 + i.val) / 16 = a := by omega
  have hma : (a * 16 + i.val) % 16 = i.val := by omega
  have hdb : (b * 16 + j.val) / 16 = b := by omega
  have hmb : (b * 16 + j.val) % 16 = j.val := by omega
  simp only [hda, hma, hdb, hmb, Int.add_zero]
  have hfi : ∀ h, (⟨i.val, h⟩ : Fin 16) = i := fun _ => Fin.ext rfl
  have hfj : ∀ h, (⟨j.val, h⟩ : Fin 16) = j := fun _ => Fin.ext rfl
  rw [hfi, hfj, hsig i j, hgam i j]
  by_cases ha0 : a = 0
  · subst ha0
    by_cases hb0 : b = 0
    · subst hb0
      simp only [beq_self_eq_true, Bool.and_self, ↓reduceIte, hfac_m0]
    · have hbf : (b == 0) = false := beq_false_of_ne hb0
      have hbn : (b != 0) = true := by simp [bne, hbf]
      simp only [beq_self_eq_true, hbf, hbn, Bool.and_false, Bool.and_true, Bool.true_and, ↓reduceIte]
      cases useClip
      · simp
      · by_cases hkz : (k0Num32.getNat (b - 1) * 1024 == 0) = true
        · simp only [hkz, ↓reduceIte]; simp only [beq_iff_eq] at hkz; rw [hkz]; simp
        · simp [hkz]
  · have haf : (a == 0) = false := beq_false_of_ne ha0
    have hbf : (b == 0) = false := beq_false_of_ne (by omega)
    simp only [haf, hbf, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    rw [getS4ABLe_eq_getS4 base (a - 1) (b - 1) i.val j.val (by omega), hfac_s4 (a - 1) (b - 1)]

private theorem procDiagBlockLoopP_spec
    (base : BaseBlocks34) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (blkFacets : List (Int × Vec16 Vec16I))
    (a : Nat) (qabVal gShB kaClip : Int) (didj shift biasNat : Nat)
    (rGrpA : Vec16 PackedRCol) (rSliceA : Vec16 (Nat × Nat))
    (rDig : Nat → Nat → Nat)
    (E : Nat → Nat → Int)
    (ha : a < 17)
    (hlen : biasNat = (16 * (a + 1)) * SR_NAT * SR_NAT)
    (hr_lt : ∀ i k, i < 16 → k < 16 * (a + 1) → rDig i k ≤ P18_1)
    (hr_fp : ∀ i, i < 16 →
      rSliceA.get i =
        (sumNat (16 * (a + 1)) (fun k => rDig i k * BR_MASK ^ k),
         sumNat (16 * (a + 1)) (fun k => rDig i k)))
    (hr_rev : ∀ i, i < 16 →
      (rGrpA.get i).revFull =
        sumNat (16 * (a + 1)) (fun k => rDig i (16 * (a + 1) - 1 - k) * BR_MASK ^ k))
    (hE_eq : ∀ i j, i < 16 → j < 16 →
      let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a a qabVal gShB kaClip i j
      let rtr := Int.ofNat (sumNat (16 * (a + 1)) (fun k => rDig i k * rDig j k) + biasNat) -
                 Int.ofNat (SR_NAT * (sumNat (16 * (a + 1)) (fun k => rDig i k) + sumNat (16 * (a + 1)) (fun k => rDig j k)))
      E i j = Int.ofNat didj * evalH - rtr * Int.ofNat shift)
    (hEsym : ∀ i j, i < 16 → j < 16 → E i j = E j i)
    (offInit : Vec16 Nat) :
    let L := 16 * (a + 1)
    let sP := Nat.pow 2 (WR_BITS * L)
    let sQ := Nat.pow 2 (WR_BITS * (3 * L))
    let sh := Nat.pow 2 (WR_BITS * (L - 1))
    (∀ i, i < 16 → ∀ offSum : Nat,
      offSum < (procDiagBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacets
        a qabVal gShB kaClip didj shift biasNat sP sQ sh rGrpA rSliceA 8 0 (Vec16.replicate 0) offInit).1.get i →
      Int.ofNat offSum < E i i) ∧
    (∀ i, i < 16 →
      (procDiagBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacets
        a qabVal gShB kaClip didj shift biasNat sP sQ sh rGrpA rSliceA 8 0 (Vec16.replicate 0) offInit).2.get i =
      offInit.get i + sumNat 16 (fun j => if j = i then 0 else Int.natAbs (E i j))) := by
  intro L sP sQ sh
  have hbr2 : BR_MASK = 2 ^ WR_BITS := by decide +kernel
  have hsP : sP = BR_MASK ^ L := by dsimp only [sP]; rw [hbr2, ← Nat.pow_mul]; rfl
  have hsQ : sQ = BR_MASK ^ (3 * L) := by dsimp only [sQ]; rw [hbr2, ← Nat.pow_mul]; rfl
  have hsh : sh = BR_MASK ^ (L - 1) := by dsimp only [sh]; rw [hbr2, ← Nat.pow_mul]; rfl
  have hcarry : L * (P18_1 * P18_1) < BR_MASK := by
    have hL272 : L ≤ 272 := by omega
    have h272 : 272 * (P18_1 * P18_1) < BR_MASK := by decide +kernel
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ hL272) h272
  -- Helper: evaluate a single 2×2 block `(p, q)` with `p ≤ q < 8`!
  have hq2x2 : ∀ p q, p < 8 → q < 8 →
      let i0 := 2 * p; let i1 := i0 + 1
      let j0 := 2 * q; let j1 := j0 + 1
      let a2 := (rGrpA.get i0).revFull + (rGrpA.get i1).revFull * sP
      let b2 := (rSliceA.get j0).1 + (rSliceA.get j1).1 * sQ
      let prod := a2 * b2
      let q0 := (prod % sQ) / sh
      let q1 := (prod / sQ) / sh
      q0 % BR_MASK = sumNat L (fun k => rDig i0 k * rDig j0 k) ∧
      (q0 / sP) % BR_MASK = sumNat L (fun k => rDig i1 k * rDig j0 k) ∧
      q1 % BR_MASK = sumNat L (fun k => rDig i0 k * rDig j1 k) ∧
      (q1 / sP) % BR_MASK = sumNat L (fun k => rDig i1 k * rDig j1 k) := by
    intro p q hp hq
    have hk := kronecker2x2_spec BR_MASK L P18_1 (by decide +kernel) (by omega)
      (rDig (2 * p)) (rDig (2 * p + 1)) (rDig (2 * q)) (rDig (2 * q + 1))
      (fun k hk => hr_lt _ k (by omega) hk) (fun k hk => hr_lt _ k (by omega) hk)
      (fun k hk => hr_lt _ k (by omega) hk) (fun k hk => hr_lt _ k (by omega) hk)
      hcarry
    dsimp only
    rw [hr_rev (2 * p) (by omega), hr_rev (2 * p + 1) (by omega),
        hr_fp (2 * q) (by omega), hr_fp (2 * q + 1) (by omega), hsP, hsQ, hsh]
    exact hk
  -- Inner loop Q invariant for fixed `p < 8` and `p ≤ q ≤ 8`!
  have hloopQ : ∀ (p rem q : Nat) (diag0 off0 : Vec16 Nat) (oa0_in oa1_in : Nat),
      p < 8 → p ≤ q → q + rem = 8 →
      let i0 := 2 * p; let i1 := i0 + 1
      let a2 := (rGrpA.get i0).revFull + (rGrpA.get i1).revFull * sP
      let sumA0 := (rSliceA.get i0).2; let sumA1 := (rSliceA.get i1).2
      let res := procDiagBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets
        a qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceA p a2 sumA0 sumA1 rem q diag0 oa0_in oa1_in off0
      (∀ t, t < 16 →
        if t = i0 ∨ t = i1 then
          if q = p then ∀ offSum, offSum < res.1.get t → Int.ofNat offSum < E t t
          else res.1.get t = diag0.get t
        else res.1.get t = diag0.get t) ∧
      res.2.1 = oa0_in + sumNat 16 (fun j => if q ≤ j / 2 ∧ j ≠ i0 then Int.natAbs (E i0 j) else 0) ∧
      res.2.2.1 = oa1_in + sumNat 16 (fun j => if q ≤ j / 2 ∧ j ≠ i1 then Int.natAbs (E i1 j) else 0) ∧
      (∀ j, j < 16 →
        res.2.2.2.get j = off0.get j +
          if q ≤ j / 2 ∧ p < j / 2 then Int.natAbs (E i0 j) + Int.natAbs (E i1 j) else 0) := by
    intro p rem
    induction rem with
    | zero =>
      intro q diag0 off0 oa0_in oa1_in hp hpq hqr
      unfold procDiagBlockLoopQ
      have hq8 : q = 8 := by omega
      subst hq8
      refine ⟨fun t ht => ?_, ?_, ?_, fun j hj => ?_⟩
      · by_cases ht' : t = 2 * p ∨ t = 2 * p + 1
        · rw [if_pos ht', if_neg (by omega)]
        · rw [if_neg ht']
      · rw [sumNat_congr (fun j hj => if_neg (by omega)), sumNat_zero, Nat.add_zero]
      · rw [sumNat_congr (fun j hj => if_neg (by omega)), sumNat_zero, Nat.add_zero]
      · rw [if_neg (by omega), Nat.add_zero]
    | succ r ih =>
      intro q diag0 off0 oa0_in oa1_in hp hpq hqr
      unfold procDiagBlockLoopQ
      dsimp only
      rcases hq2x2 p q hp (by omega) with ⟨hq00, hq10, hq01, hq11⟩
      have hfpA0 := hr_fp (2 * p) (by omega)
      have hfpA1 := hr_fp (2 * p + 1) (by omega)
      have hfpB0 := hr_fp (2 * q) (by omega)
      have hfpB1 := hr_fp (2 * q + 1) (by omega)
      have hsum_add : ∀ x y, x < 16 → y < 16 →
          (rSliceA.get x).2 + (rSliceA.get y).2 =
            sumNat L (fun k => rDig x k) + sumNat L (fun k => rDig y k) := by
        intro x y hx hy; rw [hr_fp x hx, hr_fp y hy]
      by_cases hpq_eq : p = q
      · subst hpq_eq
        simp only [beq_self_eq_true, ↓reduceIte]
        let prod := ((rGrpA.get (2 * p)).revFull + (rGrpA.get (2 * p + 1)).revFull * sP) *
            ((rSliceA.get (2 * p)).1 + (rSliceA.get (2 * p + 1)).1 * sQ)
        let q0 := (prod % sQ) / sh
        let q1 := (prod / sQ) / sh
        let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a a qabVal gShB kaClip
        let d00 := cellPosDiag didj shift biasNat (evalH (2 * p) (2 * p)) (q0 % BR_MASK) ((rSliceA.get (2 * p)).2 + (rSliceA.get (2 * p)).2)
        let d11 := cellPosDiag didj shift biasNat (evalH (2 * p + 1) (2 * p + 1)) ((q1 / sP) % BR_MASK) ((rSliceA.get (2 * p + 1)).2 + (rSliceA.get (2 * p + 1)).2)
        let a01 := cellAbsOff didj shift biasNat (evalH (2 * p) (2 * p + 1)) false N_BIAS_NAT (q1 % BR_MASK) ((rSliceA.get (2 * p)).2 + (rSliceA.get (2 * p + 1)).2)
        have hstep := ih (p + 1) ((diag0.set (2 * p) d00).set (2 * p + 1) d11) off0 (oa0_in + a01) (oa1_in + a01) hp (by omega) (by omega)
        dsimp only at hstep
        have ha01_eq : a01 = Int.natAbs (E (2 * p) (2 * p + 1)) := by
          dsimp only [a01, evalH, q1, prod]
          rw [hq01, hsum_add (2 * p) (2 * p + 1) (by omega) (by omega), cellAbsOff_spec]
          simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero]
          rw [← hE_eq (2 * p) (2 * p + 1) (by omega) (by omega)]
        have hsplit16 : ∀ (f : Nat → Nat),
            sumNat 16 (fun j => if p ≤ j / 2 then f j else 0) =
            f (2 * p) + f (2 * p + 1) + sumNat 16 (fun j => if p + 1 ≤ j / 2 then f j else 0) := by
          intro f
          have heq : ∀ j, j < 16 →
              (if p ≤ j / 2 then f j else 0) =
              (if j = 2 * p then f (2 * p) else 0) + (if j = 2 * p + 1 then f (2 * p + 1) else 0) +
              (if p + 1 ≤ j / 2 then f j else 0) := by
            intro j hj
            by_cases h1 : j = 2 * p
            · subst h1
              rw [if_pos (by omega), if_pos rfl, if_neg (by omega), if_neg (by omega), Nat.add_zero]
            · by_cases h2 : j = 2 * p + 1
              · subst h2
                rw [if_pos (by omega), if_neg h1, if_pos rfl, if_neg (by omega)]
                simp only [Nat.zero_add, Nat.add_zero]
              · have hiff : (p ≤ j / 2) ↔ (p + 1 ≤ j / 2) := by omega
                rw [if_neg h1, if_neg h2, Nat.zero_add]
                by_cases h3 : p + 1 ≤ j / 2
                · rw [if_pos (hiff.mpr h3), if_pos h3]
                · rw [if_neg (fun h => h3 (hiff.mp h)), if_neg h3]
          rw [sumNat_congr heq, sumNat_add, sumNat_add,
              sumNat_single 16 (2 * p) _ (by omega), sumNat_single 16 (2 * p + 1) _ (by omega)]
        refine ⟨fun t ht => ?_, ?_, ?_, fun j hj => ?_⟩
        · have ht1 := hstep.1 t ht
          by_cases ht' : t = 2 * p ∨ t = 2 * p + 1
          · rw [if_pos ht']
            rw [if_pos ht', if_neg (by omega)] at ht1
            rw [ht1]
            rcases ht' with rfl | rfl
            · rw [vec16_get_set _ (2 * p + 1) (2 * p) _ (by omega) (by omega), if_neg (by omega),
                  vec16_get_set _ (2 * p) (2 * p) _ (by omega) (by omega), if_pos rfl]
              intro offSum hlt
              dsimp only [d00, evalH, q0, prod] at hlt
              rw [hq00, hsum_add (2 * p) (2 * p) (by omega) (by omega)] at hlt
              have hres := cellPosDiag_spec didj shift biasNat _ _ _ offSum hlt
              dsimp only [L] at hres
              have hE0 := hE_eq (2 * p) (2 * p) (by omega) (by omega)
              dsimp only at hE0
              rwa [← hE0] at hres
            · rw [vec16_get_set _ (2 * p + 1) (2 * p + 1) _ (by omega) (by omega), if_pos rfl]
              intro offSum hlt
              dsimp only [d11, evalH, q1, prod] at hlt
              rw [hq11, hsum_add (2 * p + 1) (2 * p + 1) (by omega) (by omega)] at hlt
              have hres := cellPosDiag_spec didj shift biasNat _ _ _ offSum hlt
              dsimp only [L] at hres
              have hE1 := hE_eq (2 * p + 1) (2 * p + 1) (by omega) (by omega)
              dsimp only at hE1
              rwa [← hE1] at hres
          · rw [if_neg ht'] at ht1 ⊢
            rw [ht1, vec16_get_set _ (2 * p + 1) t _ (by omega) ht, if_neg (by omega),
                vec16_get_set _ (2 * p) t _ (by omega) ht, if_neg (by omega)]
        · rw [hstep.2.1, ha01_eq]
          have hs := hsplit16 (fun j => if j ≠ 2 * p then Int.natAbs (E (2 * p) j) else 0)
          rw [if_neg (by omega), if_pos (by omega), Nat.zero_add] at hs
          have heq1 : sumNat 16 (fun j => if p ≤ j / 2 ∧ j ≠ 2 * p then Int.natAbs (E (2 * p) j) else 0) =
              sumNat 16 (fun j => if p ≤ j / 2 then if j ≠ 2 * p then Int.natAbs (E (2 * p) j) else 0 else 0) :=
            sumNat_congr (fun j _ => by by_cases h1 : p ≤ j / 2 <;> by_cases h2 : j ≠ 2 * p <;> simp [h1, h2])
          have heq2 : sumNat 16 (fun j => if p + 1 ≤ j / 2 ∧ j ≠ 2 * p then Int.natAbs (E (2 * p) j) else 0) =
              sumNat 16 (fun j => if p + 1 ≤ j / 2 then if j ≠ 2 * p then Int.natAbs (E (2 * p) j) else 0 else 0) :=
            sumNat_congr (fun j _ => by by_cases h1 : p + 1 ≤ j / 2 <;> by_cases h2 : j ≠ 2 * p <;> simp [h1, h2])
          rw [heq1, hs, ← heq2]; omega
        · rw [hstep.2.2.1, ha01_eq, hEsym (2 * p) (2 * p + 1) (by omega) (by omega)]
          have hs := hsplit16 (fun j => if j ≠ 2 * p + 1 then Int.natAbs (E (2 * p + 1) j) else 0)
          rw [if_pos (by omega), if_neg (by omega), Nat.add_zero] at hs
          have heq1 : sumNat 16 (fun j => if p ≤ j / 2 ∧ j ≠ 2 * p + 1 then Int.natAbs (E (2 * p + 1) j) else 0) =
              sumNat 16 (fun j => if p ≤ j / 2 then if j ≠ 2 * p + 1 then Int.natAbs (E (2 * p + 1) j) else 0 else 0) :=
            sumNat_congr (fun j _ => by by_cases h1 : p ≤ j / 2 <;> by_cases h2 : j ≠ 2 * p + 1 <;> simp [h1, h2])
          have heq2 : sumNat 16 (fun j => if p + 1 ≤ j / 2 ∧ j ≠ 2 * p + 1 then Int.natAbs (E (2 * p + 1) j) else 0) =
              sumNat 16 (fun j => if p + 1 ≤ j / 2 then if j ≠ 2 * p + 1 then Int.natAbs (E (2 * p + 1) j) else 0 else 0) :=
            sumNat_congr (fun j _ => by by_cases h1 : p + 1 ≤ j / 2 <;> by_cases h2 : j ≠ 2 * p + 1 <;> simp [h1, h2])
          rw [heq1, hs, ← heq2]; omega
        · rw [hstep.2.2.2 j hj]
          have hiff : (p + 1 ≤ j / 2 ∧ p < j / 2) ↔ (p ≤ j / 2 ∧ p < j / 2) := by omega
          by_cases hc : p + 1 ≤ j / 2 ∧ p < j / 2
          · rw [if_pos hc, if_pos (hiff.mp hc)]
          · rw [if_neg hc, if_neg (fun h => hc (hiff.mpr h))]
      · have hbf : (p == q) = false := beq_false_of_ne hpq_eq
        simp only [hbf, Bool.false_eq_true, ↓reduceIte]
        have hp_lt_q : p < q := by omega
        let prod := ((rGrpA.get (2 * p)).revFull + (rGrpA.get (2 * p + 1)).revFull * sP) *
            ((rSliceA.get (2 * q)).1 + (rSliceA.get (2 * q + 1)).1 * sQ)
        let q0 := (prod % sQ) / sh
        let q1 := (prod / sQ) / sh
        let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a a qabVal gShB kaClip
        let a00 := cellAbsOff didj shift biasNat (evalH (2 * p) (2 * q)) false N_BIAS_NAT (q0 % BR_MASK) ((rSliceA.get (2 * p)).2 + (rSliceA.get (2 * q)).2)
        let a10 := cellAbsOff didj shift biasNat (evalH (2 * p + 1) (2 * q)) false N_BIAS_NAT ((q0 / sP) % BR_MASK) ((rSliceA.get (2 * p + 1)).2 + (rSliceA.get (2 * q)).2)
        let a01 := cellAbsOff didj shift biasNat (evalH (2 * p) (2 * q + 1)) false N_BIAS_NAT (q1 % BR_MASK) ((rSliceA.get (2 * p)).2 + (rSliceA.get (2 * q + 1)).2)
        let a11 := cellAbsOff didj shift biasNat (evalH (2 * p + 1) (2 * q + 1)) false N_BIAS_NAT ((q1 / sP) % BR_MASK) ((rSliceA.get (2 * p + 1)).2 + (rSliceA.get (2 * q + 1)).2)
        let offA' := (off0.modify (2 * q) (· + (a00 + a10))).modify (2 * q + 1) (· + (a01 + a11))
        have hstep := ih (q + 1) diag0 offA' (oa0_in + a00 + a01) (oa1_in + a10 + a11) hp (by omega) (by omega)
        dsimp only at hstep
        have ha00 : a00 = Int.natAbs (E (2 * p) (2 * q)) := by
          dsimp only [a00, evalH, q0, prod]
          rw [hq00, hsum_add (2 * p) (2 * q) (by omega) (by omega), cellAbsOff_spec]
          simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero]
          rw [← hE_eq (2 * p) (2 * q) (by omega) (by omega)]
        have ha10 : a10 = Int.natAbs (E (2 * p + 1) (2 * q)) := by
          dsimp only [a10, evalH, q0, prod]
          rw [hq10, hsum_add (2 * p + 1) (2 * q) (by omega) (by omega), cellAbsOff_spec]
          simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero]
          rw [← hE_eq (2 * p + 1) (2 * q) (by omega) (by omega)]
        have ha01 : a01 = Int.natAbs (E (2 * p) (2 * q + 1)) := by
          dsimp only [a01, evalH, q1, prod]
          rw [hq01, hsum_add (2 * p) (2 * q + 1) (by omega) (by omega), cellAbsOff_spec]
          simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero]
          rw [← hE_eq (2 * p) (2 * q + 1) (by omega) (by omega)]
        have ha11 : a11 = Int.natAbs (E (2 * p + 1) (2 * q + 1)) := by
          dsimp only [a11, evalH, q1, prod]
          rw [hq11, hsum_add (2 * p + 1) (2 * q + 1) (by omega) (by omega), cellAbsOff_spec]
          simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero]
          rw [← hE_eq (2 * p + 1) (2 * q + 1) (by omega) (by omega)]
        have hsplit16q : ∀ (f : Nat → Nat),
            sumNat 16 (fun j => if q ≤ j / 2 then f j else 0) =
            f (2 * q) + f (2 * q + 1) + sumNat 16 (fun j => if q + 1 ≤ j / 2 then f j else 0) := by
          intro f
          have heq : ∀ j, j < 16 →
              (if q ≤ j / 2 then f j else 0) =
              (if j = 2 * q then f (2 * q) else 0) + (if j = 2 * q + 1 then f (2 * q + 1) else 0) +
              (if q + 1 ≤ j / 2 then f j else 0) := by
            intro j hj
            by_cases h1 : j = 2 * q
            · subst h1
              rw [if_pos (by omega), if_pos rfl, if_neg (by omega), if_neg (by omega), Nat.add_zero]
            · by_cases h2 : j = 2 * q + 1
              · subst h2
                rw [if_pos (by omega), if_neg h1, if_pos rfl, if_neg (by omega)]
                simp only [Nat.zero_add, Nat.add_zero]
              · have hiff : (q ≤ j / 2) ↔ (q + 1 ≤ j / 2) := by omega
                rw [if_neg h1, if_neg h2, Nat.zero_add]
                by_cases h3 : q + 1 ≤ j / 2
                · rw [if_pos (hiff.mpr h3), if_pos h3]
                · rw [if_neg (fun h => h3 (hiff.mp h)), if_neg h3]
          rw [sumNat_congr heq, sumNat_add, sumNat_add,
              sumNat_single 16 (2 * q) _ (by omega), sumNat_single 16 (2 * q + 1) _ (by omega)]
        refine ⟨fun t ht => ?_, ?_, ?_, fun j hj => ?_⟩
        · have ht1 := hstep.1 t ht
          by_cases ht' : t = 2 * p ∨ t = 2 * p + 1
          · rw [if_pos ht', if_neg (by omega)] at ht1 ⊢; exact ht1
          · rw [if_neg ht'] at ht1 ⊢; exact ht1
        · rw [hstep.2.1, ha00, ha01]
          have hs := hsplit16q (fun j => if j ≠ 2 * p then Int.natAbs (E (2 * p) j) else 0)
          rw [if_pos (by omega), if_pos (by omega)] at hs
          have heq1 : sumNat 16 (fun j => if q ≤ j / 2 ∧ j ≠ 2 * p then Int.natAbs (E (2 * p) j) else 0) =
              sumNat 16 (fun j => if q ≤ j / 2 then if j ≠ 2 * p then Int.natAbs (E (2 * p) j) else 0 else 0) :=
            sumNat_congr (fun j _ => by by_cases h1 : q ≤ j / 2 <;> by_cases h2 : j ≠ 2 * p <;> simp [h1, h2])
          have heq2 : sumNat 16 (fun j => if q + 1 ≤ j / 2 ∧ j ≠ 2 * p then Int.natAbs (E (2 * p) j) else 0) =
              sumNat 16 (fun j => if q + 1 ≤ j / 2 then if j ≠ 2 * p then Int.natAbs (E (2 * p) j) else 0 else 0) :=
            sumNat_congr (fun j _ => by by_cases h1 : q + 1 ≤ j / 2 <;> by_cases h2 : j ≠ 2 * p <;> simp [h1, h2])
          rw [heq1, hs, ← heq2]; omega
        · rw [hstep.2.2.1, ha10, ha11]
          have hs := hsplit16q (fun j => if j ≠ 2 * p + 1 then Int.natAbs (E (2 * p + 1) j) else 0)
          rw [if_pos (by omega), if_pos (by omega)] at hs
          have heq1 : sumNat 16 (fun j => if q ≤ j / 2 ∧ j ≠ 2 * p + 1 then Int.natAbs (E (2 * p + 1) j) else 0) =
              sumNat 16 (fun j => if q ≤ j / 2 then if j ≠ 2 * p + 1 then Int.natAbs (E (2 * p + 1) j) else 0 else 0) :=
            sumNat_congr (fun j _ => by by_cases h1 : q ≤ j / 2 <;> by_cases h2 : j ≠ 2 * p + 1 <;> simp [h1, h2])
          have heq2 : sumNat 16 (fun j => if q + 1 ≤ j / 2 ∧ j ≠ 2 * p + 1 then Int.natAbs (E (2 * p + 1) j) else 0) =
              sumNat 16 (fun j => if q + 1 ≤ j / 2 then if j ≠ 2 * p + 1 then Int.natAbs (E (2 * p + 1) j) else 0 else 0) :=
            sumNat_congr (fun j _ => by by_cases h1 : q + 1 ≤ j / 2 <;> by_cases h2 : j ≠ 2 * p + 1 <;> simp [h1, h2])
          rw [heq1, hs, ← heq2]; omega
        · rw [hstep.2.2.2 j hj,
              vec16_get_modify _ (2 * q + 1) j _ (by omega) hj,
              vec16_get_modify _ (2 * q) j _ (by omega) hj]
          by_cases hj0 : j = 2 * q
          · subst hj0
            rw [if_neg (by omega), if_pos rfl, if_neg (by omega), if_pos (by omega), ha00, ha10, Nat.add_zero]
          · by_cases hj1 : j = 2 * q + 1
            · subst hj1
              rw [if_pos rfl, if_neg hj0, if_neg (by omega), if_pos (by omega), ha01, ha11, Nat.add_zero]
            · simp only [hj0, hj1, ↓reduceIte]
              have hiff : (q + 1 ≤ j / 2 ∧ p < j / 2) ↔ (q ≤ j / 2 ∧ p < j / 2) := by omega
              by_cases hc : q + 1 ≤ j / 2 ∧ p < j / 2
              · rw [if_pos hc, if_pos (hiff.mp hc)]
              · rw [if_neg hc, if_neg (fun h => hc (hiff.mpr h))]
  -- Outer loop P induction (`p = 0 .. 7`):
  have hloopP : ∀ (rem p : Nat) (diag0 off0 : Vec16 Nat),
      p + rem = 8 →
      let res := procDiagBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacets
        a qabVal gShB kaClip didj shift biasNat sP sQ sh rGrpA rSliceA rem p diag0 off0
      (∀ i, i < 16 → p ≤ i / 2 → ∀ offSum, offSum < res.1.get i → Int.ofNat offSum < E i i) ∧
      (∀ i, i < 16 →
        res.2.get i = off0.get i +
          if p ≤ i / 2 then
            sumNat 16 (fun j => if p ≤ j / 2 ∧ j ≠ i then Int.natAbs (E i j) else 0)
          else 0) := by
    intro rem
    induction rem with
    | zero =>
      intro p diag0 off0 hp
      unfold procDiagBlockLoopP
      refine ⟨fun i hi hpi => by omega, fun i hi => by rw [if_neg (by omega), Nat.add_zero]⟩
    | succ r ih =>
      intro p diag0 off0 hp
      unfold procDiagBlockLoopP
      dsimp only
      have hQ := hloopQ p (8 - p) p diag0 off0 (off0.get (2 * p)) (off0.get (2 * p + 1))
        (by omega) (Nat.le_refl p) (by omega)
      dsimp only at hQ
      let qRes := procDiagBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets
        a qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceA p
        ((rGrpA.get (2 * p)).revFull + (rGrpA.get (2 * p + 1)).revFull * sP)
        (rSliceA.get (2 * p)).2 (rSliceA.get (2 * p + 1)).2 (8 - p) p diag0
        (off0.get (2 * p)) (off0.get (2 * p + 1)) off0
      have hnext := ih (p + 1) qRes.1 ((qRes.2.2.2.set (2 * p) qRes.2.1).set (2 * p + 1) qRes.2.2.1) (by omega)
      dsimp only at hnext
      -- Note: `diagA` entries for `i / 2 = p` are preserved across `p + 1 .. 7`!
      have hdiag_pres : ∀ (rem' p' : Nat) (d' o' : Vec16 Nat) (i : Nat),
          p' + rem' = 8 → i < 16 → i / 2 < p' →
          (procDiagBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacets
            a qabVal gShB kaClip didj shift biasNat sP sQ sh rGrpA rSliceA rem' p' d' o').1.get i = d'.get i := by
        intro rem'
        induction rem' with
        | zero => intro _ _ _ _ _ _ _; rfl
        | succ r' ihr' =>
          intro p' d' o' i hp' hi hip
          unfold procDiagBlockLoopP; dsimp only
          rw [ihr' (p' + 1) _ _ i (by omega) hi (by omega)]
          have hq' := (hloopQ p' (8 - p') p' d' o' (o'.get (2 * p')) (o'.get (2 * p' + 1)) (by omega) (Nat.le_refl p') (by omega)).1 i hi
          have hne : ¬ (i = 2 * p' ∨ i = 2 * p' + 1) := by omega
          rw [if_neg hne] at hq'; exact hq'
      refine ⟨fun i hi hpi => ?_, fun i hi => ?_⟩
      · by_cases hip : i / 2 = p
        · rw [hdiag_pres r (p + 1) _ _ i (by omega) hi (by omega)]
          have hqi := hQ.1 i hi
          have hmem : i = 2 * p ∨ i = 2 * p + 1 := by omega
          rw [if_pos hmem, if_pos rfl] at hqi
          exact hqi
        · exact hnext.1 i hi (by omega)
      · rw [hnext.2 i hi,
            vec16_get_set _ (2 * p + 1) i _ (by omega) hi,
            vec16_get_set _ (2 * p) i _ (by omega) hi]
        by_cases hi0 : i = 2 * p
        · subst hi0
          simp only [show ¬ (2 * p = 2 * p + 1) by omega, ↓reduceIte,
            show ¬ (p + 1 ≤ 2 * p / 2) by omega, show p ≤ 2 * p / 2 by omega, Nat.add_zero]
          exact hQ.2.1
        · by_cases hi1 : i = 2 * p + 1
          · subst hi1
            simp only [hi0, ↓reduceIte,
              show ¬ (p + 1 ≤ (2 * p + 1) / 2) by omega, show p ≤ (2 * p + 1) / 2 by omega, Nat.add_zero]
            exact hQ.2.2.1
          · dsimp only [qRes]
            simp only [hi0, hi1, ↓reduceIte, hQ.2.2.2 i hi]
            by_cases hgt : p + 1 ≤ i / 2
            · rw [if_pos hgt, if_pos (by omega), if_pos (by omega)]
              -- Combine `p` row contributions (`E (2*p) i + E (2*p+1) i`) with `p+1 ≤ j/2`!
              have hsplit_p :
                  sumNat 16 (fun j => if p ≤ j / 2 ∧ j ≠ i then Int.natAbs (E i j) else 0) =
                  Int.natAbs (E (2 * p) i) + Int.natAbs (E (2 * p + 1) i) +
                  sumNat 16 (fun j => if p + 1 ≤ j / 2 ∧ j ≠ i then Int.natAbs (E i j) else 0) := by
                have heq : ∀ j, j < 16 →
                    (if p ≤ j / 2 ∧ j ≠ i then Int.natAbs (E i j) else 0) =
                    (if j = 2 * p then Int.natAbs (E (2 * p) i) else 0) +
                    (if j = 2 * p + 1 then Int.natAbs (E (2 * p + 1) i) else 0) +
                    (if p + 1 ≤ j / 2 ∧ j ≠ i then Int.natAbs (E i j) else 0) := by
                  intro j hj
                  by_cases h1 : j = 2 * p
                  · subst h1
                    rw [if_pos (by omega), if_pos rfl, if_neg (by omega), if_neg (by omega),
                        hEsym i (2 * p) hi (by omega)]
                    simp only [Nat.zero_add, Nat.add_zero]
                  · by_cases h2 : j = 2 * p + 1
                    · subst h2
                      rw [if_pos (by omega), if_neg h1, if_pos rfl, if_neg (by omega),
                          hEsym i (2 * p + 1) hi (by omega)]
                      simp only [Nat.zero_add, Nat.add_zero]
                    · rw [if_neg h1, if_neg h2, Nat.zero_add]
                      have hiff : (p ≤ j / 2 ∧ j ≠ i) ↔ (p + 1 ≤ j / 2 ∧ j ≠ i) := by omega
                      by_cases h3 : p + 1 ≤ j / 2 ∧ j ≠ i
                      · rw [if_pos (hiff.mpr h3), if_pos h3]
                      · rw [if_neg (fun h => h3 (hiff.mp h)), if_neg h3]
                rw [sumNat_congr heq, sumNat_add, sumNat_add,
                    sumNat_single 16 (2 * p) _ (by omega), sumNat_single 16 (2 * p + 1) _ (by omega)]
              rw [hsplit_p]; omega
            · rw [if_neg hgt, if_neg (by omega), if_neg (by omega), Nat.add_zero]
  have hfin := hloopP 8 0 (Vec16.replicate 0) offInit (by omega)
  refine ⟨fun i hi => hfin.1 i hi (Nat.zero_le _), fun i hi => ?_⟩
  have h2 := hfin.2 i hi
  rw [if_pos (Nat.zero_le _)] at h2
  rw [h2]
  exact congrArg (offInit.get i + ·) (sumNat_congr (fun j _ => by by_cases h : j = i <;> simp [h]))

private theorem procOffBlockLoopP_spec
    (base : BaseBlocks34) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (blkFacets : List (Int × Vec16 Vec16I)) (hasN : Bool) (nBlk : Vec8 (Vec16 Nat))
    (a b : Nat) (qabVal gShB kaClip : Int) (didj shift biasNat : Nat)
    (rGrpA : Vec16 PackedRCol) (rSliceA rSliceB : Vec16 (Nat × Nat))
    (rDigA rDigB : Nat → Nat → Nat)
    (E : Nat → Nat → Int)
    (ha : a < 17)
    (hrA_lt : ∀ i k, i < 16 → k < 16 * (a + 1) → rDigA i k ≤ P18_1)
    (hrB_lt : ∀ j k, j < 16 → k < 16 * (a + 1) → rDigB j k ≤ P18_1)
    (hrA_fp : ∀ i, i < 16 →
      rSliceA.get i =
        (sumNat (16 * (a + 1)) (fun k => rDigA i k * BR_MASK ^ k),
         sumNat (16 * (a + 1)) (fun k => rDigA i k)))
    (hrB_fp : ∀ j, j < 16 →
      rSliceB.get j =
        (sumNat (16 * (a + 1)) (fun k => rDigB j k * BR_MASK ^ k),
         sumNat (16 * (a + 1)) (fun k => rDigB j k)))
    (hrA_rev : ∀ i, i < 16 →
      (rGrpA.get i).revFull =
        sumNat (16 * (a + 1)) (fun k => rDigA i (16 * (a + 1) - 1 - k) * BR_MASK ^ k))
    (hE_eq : ∀ i j, i < 16 → j < 16 →
      let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a b qabVal gShB kaClip i j
      let nVal : Int := if hasN then Int.ofNat (getNBlkEntryBiased nBlk hasN i j) - Int.ofNat N_BIAS_NAT else 0
      let rtr := Int.ofNat (sumNat (16 * (a + 1)) (fun k => rDigA i k * rDigB j k) + biasNat) -
                 Int.ofNat (SR_NAT * (sumNat (16 * (a + 1)) (fun k => rDigA i k) + sumNat (16 * (a + 1)) (fun k => rDigB j k)))
      E i j = Int.ofNat didj * (evalH + nVal) - rtr * Int.ofNat shift)
    (offA0 offB0 : Vec16 Nat) :
    let L := 16 * (a + 1)
    let sP := Nat.pow 2 (WR_BITS * L)
    let sQ := Nat.pow 2 (WR_BITS * (3 * L))
    let sh := Nat.pow 2 (WR_BITS * (L - 1))
    (∀ i, i < 16 →
      (procOffBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
        a b qabVal gShB kaClip didj shift biasNat sP sQ sh rGrpA rSliceA rSliceB 8 0 offA0 offB0).1.get i =
      offA0.get i + sumNat 16 (fun j => Int.natAbs (E i j))) ∧
    (∀ j, j < 16 →
      (procOffBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
        a b qabVal gShB kaClip didj shift biasNat sP sQ sh rGrpA rSliceA rSliceB 8 0 offA0 offB0).2.get j =
      offB0.get j + sumNat 16 (fun i => Int.natAbs (E i j))) := by
  intro L sP sQ sh
  have hbr2 : BR_MASK = 2 ^ WR_BITS := by decide +kernel
  have hsP : sP = BR_MASK ^ L := by dsimp only [sP]; rw [hbr2, ← Nat.pow_mul]; rfl
  have hsQ : sQ = BR_MASK ^ (3 * L) := by dsimp only [sQ]; rw [hbr2, ← Nat.pow_mul]; rfl
  have hsh : sh = BR_MASK ^ (L - 1) := by dsimp only [sh]; rw [hbr2, ← Nat.pow_mul]; rfl
  have hcarry : L * (P18_1 * P18_1) < BR_MASK := by
    have hL272 : L ≤ 272 := by omega
    have h272 : 272 * (P18_1 * P18_1) < BR_MASK := by decide +kernel
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ hL272) h272
  have hq2x2 : ∀ p q, p < 8 → q < 8 →
      let i0 := 2 * p; let i1 := i0 + 1
      let j0 := 2 * q; let j1 := j0 + 1
      let a2 := (rGrpA.get i0).revFull + (rGrpA.get i1).revFull * sP
      let b2 := (rSliceB.get j0).1 + (rSliceB.get j1).1 * sQ
      let prod := a2 * b2
      let q0 := (prod % sQ) / sh
      let q1 := (prod / sQ) / sh
      q0 % BR_MASK = sumNat L (fun k => rDigA i0 k * rDigB j0 k) ∧
      (q0 / sP) % BR_MASK = sumNat L (fun k => rDigA i1 k * rDigB j0 k) ∧
      q1 % BR_MASK = sumNat L (fun k => rDigA i0 k * rDigB j1 k) ∧
      (q1 / sP) % BR_MASK = sumNat L (fun k => rDigA i1 k * rDigB j1 k) := by
    intro p q hp hq
    have hk := kronecker2x2_spec BR_MASK L P18_1 (by decide +kernel) (by omega)
      (rDigA (2 * p)) (rDigA (2 * p + 1)) (rDigB (2 * q)) (rDigB (2 * q + 1))
      (fun k hk => hrA_lt _ k (by omega) hk) (fun k hk => hrA_lt _ k (by omega) hk)
      (fun k hk => hrB_lt _ k (by omega) hk) (fun k hk => hrB_lt _ k (by omega) hk)
      hcarry
    dsimp only
    rw [hrA_rev (2 * p) (by omega), hrA_rev (2 * p + 1) (by omega),
        hrB_fp (2 * q) (by omega), hrB_fp (2 * q + 1) (by omega), hsP, hsQ, hsh]
    exact hk
  have hloopQ : ∀ (p rem q : Nat) (oa0_in oa1_in : Nat) (offB_in : Vec16 Nat),
      p < 8 → q + rem = 8 →
      let i0 := 2 * p; let i1 := i0 + 1
      let a2 := (rGrpA.get i0).revFull + (rGrpA.get i1).revFull * sP
      let sumA0 := (rSliceA.get i0).2; let sumA1 := (rSliceA.get i1).2
      let res := procOffBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
        a b qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceB p a2 sumA0 sumA1 rem q oa0_in oa1_in offB_in
      res.1 = oa0_in + sumNat 16 (fun j => if q ≤ j / 2 then Int.natAbs (E i0 j) else 0) ∧
      res.2.1 = oa1_in + sumNat 16 (fun j => if q ≤ j / 2 then Int.natAbs (E i1 j) else 0) ∧
      (∀ j, j < 16 → res.2.2.get j = offB_in.get j +
        if q ≤ j / 2 then Int.natAbs (E i0 j) + Int.natAbs (E i1 j) else 0) := by
    intro p rem
    induction rem with
    | zero =>
      intro q oa0_in oa1_in offB_in hp hqr
      unfold procOffBlockLoopQ
      refine ⟨?_, ?_, fun j hj => ?_⟩
      · rw [sumNat_congr (fun j hj => if_neg (by omega)), sumNat_zero, Nat.add_zero]
      · rw [sumNat_congr (fun j hj => if_neg (by omega)), sumNat_zero, Nat.add_zero]
      · rw [if_neg (by omega), Nat.add_zero]
    | succ r ih =>
      intro q oa0_in oa1_in offB_in hp hqr
      unfold procOffBlockLoopQ; dsimp only
      rcases hq2x2 p q hp (by omega) with ⟨hq00, hq10, hq01, hq11⟩
      have hsum_add : ∀ x y, x < 16 → y < 16 →
          (rSliceA.get x).2 + (rSliceB.get y).2 =
            sumNat L (fun k => rDigA x k) + sumNat L (fun k => rDigB y k) := by
        intro x y hx hy; rw [hrA_fp x hx, hrB_fp y hy]
      let prod := ((rGrpA.get (2 * p)).revFull + (rGrpA.get (2 * p + 1)).revFull * sP) *
          ((rSliceB.get (2 * q)).1 + (rSliceB.get (2 * q + 1)).1 * sQ)
      let q0 := (prod % sQ) / sh
      let q1 := (prod / sQ) / sh
      let evalH := evalBlockH35NoN base c00Num useClip sig20 gam20 facetPairs blkFacets a b qabVal gShB kaClip
      let a00 := cellAbsOff didj shift biasNat (evalH (2 * p) (2 * q)) hasN (getNBlkEntryBiased nBlk hasN (2 * p) (2 * q)) (q0 % BR_MASK) ((rSliceA.get (2 * p)).2 + (rSliceB.get (2 * q)).2)
      let a10 := cellAbsOff didj shift biasNat (evalH (2 * p + 1) (2 * q)) hasN (getNBlkEntryBiased nBlk hasN (2 * p + 1) (2 * q)) ((q0 / sP) % BR_MASK) ((rSliceA.get (2 * p + 1)).2 + (rSliceB.get (2 * q)).2)
      let a01 := cellAbsOff didj shift biasNat (evalH (2 * p) (2 * q + 1)) hasN (getNBlkEntryBiased nBlk hasN (2 * p) (2 * q + 1)) (q1 % BR_MASK) ((rSliceA.get (2 * p)).2 + (rSliceB.get (2 * q + 1)).2)
      let a11 := cellAbsOff didj shift biasNat (evalH (2 * p + 1) (2 * q + 1)) hasN (getNBlkEntryBiased nBlk hasN (2 * p + 1) (2 * q + 1)) ((q1 / sP) % BR_MASK) ((rSliceA.get (2 * p + 1)).2 + (rSliceB.get (2 * q + 1)).2)
      let offB' := (offB_in.modify (2 * q) (· + (a00 + a10))).modify (2 * q + 1) (· + (a01 + a11))
      have ha00 : a00 = Int.natAbs (E (2 * p) (2 * q)) := by
        dsimp only [a00, evalH, q0, prod]
        rw [hq00, hsum_add (2 * p) (2 * q) (by omega) (by omega), cellAbsOff_spec,
            ← hE_eq (2 * p) (2 * q) (by omega) (by omega)]
      have ha10 : a10 = Int.natAbs (E (2 * p + 1) (2 * q)) := by
        dsimp only [a10, evalH, q0, prod]
        rw [hq10, hsum_add (2 * p + 1) (2 * q) (by omega) (by omega), cellAbsOff_spec,
            ← hE_eq (2 * p + 1) (2 * q) (by omega) (by omega)]
      have ha01 : a01 = Int.natAbs (E (2 * p) (2 * q + 1)) := by
        dsimp only [a01, evalH, q1, prod]
        rw [hq01, hsum_add (2 * p) (2 * q + 1) (by omega) (by omega), cellAbsOff_spec,
            ← hE_eq (2 * p) (2 * q + 1) (by omega) (by omega)]
      have ha11 : a11 = Int.natAbs (E (2 * p + 1) (2 * q + 1)) := by
        dsimp only [a11, evalH, q1, prod]
        rw [hq11, hsum_add (2 * p + 1) (2 * q + 1) (by omega) (by omega), cellAbsOff_spec,
            ← hE_eq (2 * p + 1) (2 * q + 1) (by omega) (by omega)]
      have hstep := ih (q + 1) (oa0_in + a00 + a01) (oa1_in + a10 + a11) offB' hp (by omega)
      dsimp only at hstep
      have hsplit16q : ∀ (f : Nat → Nat),
          sumNat 16 (fun j => if q ≤ j / 2 then f j else 0) =
          f (2 * q) + f (2 * q + 1) + sumNat 16 (fun j => if q + 1 ≤ j / 2 then f j else 0) := by
        intro f
        have heq : ∀ j, j < 16 →
            (if q ≤ j / 2 then f j else 0) =
            (if j = 2 * q then f (2 * q) else 0) + (if j = 2 * q + 1 then f (2 * q + 1) else 0) +
            (if q + 1 ≤ j / 2 then f j else 0) := by
          intro j hj
          by_cases h1 : j = 2 * q
          · subst h1
            rw [if_pos (by omega), if_pos rfl, if_neg (by omega), if_neg (by omega), Nat.add_zero]
          · by_cases h2 : j = 2 * q + 1
            · subst h2
              rw [if_pos (by omega), if_neg h1, if_pos rfl, if_neg (by omega)]
              simp only [Nat.zero_add, Nat.add_zero]
            · have hiff : (q ≤ j / 2) ↔ (q + 1 ≤ j / 2) := by omega
              rw [if_neg h1, if_neg h2, Nat.zero_add]
              by_cases h3 : q + 1 ≤ j / 2
              · rw [if_pos (hiff.mpr h3), if_pos h3]
              · rw [if_neg (fun h => h3 (hiff.mp h)), if_neg h3]
        rw [sumNat_congr heq, sumNat_add, sumNat_add,
            sumNat_single 16 (2 * q) _ (by omega), sumNat_single 16 (2 * q + 1) _ (by omega)]
      refine ⟨?_, ?_, fun j hj => ?_⟩
      · rw [hstep.1, ha00, ha01, hsplit16q (fun j => Int.natAbs (E (2 * p) j))]; omega
      · rw [hstep.2.1, ha10, ha11, hsplit16q (fun j => Int.natAbs (E (2 * p + 1) j))]; omega
      · rw [hstep.2.2 j hj,
            vec16_get_modify _ (2 * q + 1) j _ (by omega) hj,
            vec16_get_modify _ (2 * q) j _ (by omega) hj]
        by_cases hj0 : j = 2 * q
        · subst hj0
          simp only [show ¬ (2 * q = 2 * q + 1) by omega, ↓reduceIte, ha00, ha10,
            show ¬ (q + 1 ≤ 2 * q / 2) by omega, show q ≤ 2 * q / 2 by omega, Nat.add_zero]
        · by_cases hj1 : j = 2 * q + 1
          · subst hj1
            simp only [hj0, ↓reduceIte, ha01, ha11,
              show ¬ (q + 1 ≤ (2 * q + 1) / 2) by omega, show q ≤ (2 * q + 1) / 2 by omega, Nat.add_zero]
          · simp only [hj0, hj1, ↓reduceIte]
            have hiff : (q + 1 ≤ j / 2) ↔ (q ≤ j / 2) := by omega
            by_cases hc : q + 1 ≤ j / 2
            · rw [if_pos hc, if_pos (hiff.mp hc)]
            · rw [if_neg hc, if_neg (fun h => hc (hiff.mpr h))]
  have hloopP : ∀ (rem p : Nat) (oa0 ob0 : Vec16 Nat),
      p + rem = 8 →
      let res := procOffBlockLoopP base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
        a b qabVal gShB kaClip didj shift biasNat sP sQ sh rGrpA rSliceA rSliceB rem p oa0 ob0
      (∀ i, i < 16 → res.1.get i = oa0.get i + if p ≤ i / 2 then sumNat 16 (fun j => Int.natAbs (E i j)) else 0) ∧
      (∀ j, j < 16 → res.2.get j = ob0.get j + sumNat 16 (fun i => if p ≤ i / 2 then Int.natAbs (E i j) else 0)) := by
    intro rem
    induction rem with
    | zero =>
      intro p oa0 ob0 hp
      unfold procOffBlockLoopP
      refine ⟨fun i hi => by rw [if_neg (by omega), Nat.add_zero],
              fun j hj => by rw [sumNat_congr (fun i hi => if_neg (by omega)), sumNat_zero, Nat.add_zero]⟩
    | succ r ih =>
      intro p oa0 ob0 hp
      unfold procOffBlockLoopP; dsimp only
      have hQ := hloopQ p 8 0 (oa0.get (2 * p)) (oa0.get (2 * p + 1)) ob0 (by omega) (by omega)
      dsimp only at hQ
      let qRes := procOffBlockLoopQ base c00Num useClip sig20 gam20 facetPairs blkFacets hasN nBlk
        a b qabVal gShB kaClip didj shift biasNat sP sQ sh rSliceB p
        ((rGrpA.get (2 * p)).revFull + (rGrpA.get (2 * p + 1)).revFull * sP)
        (rSliceA.get (2 * p)).2 (rSliceA.get (2 * p + 1)).2 8 0 (oa0.get (2 * p)) (oa0.get (2 * p + 1)) ob0
      have hnext := ih (p + 1) ((oa0.set (2 * p) qRes.1).set (2 * p + 1) qRes.2.1) qRes.2.2 (by omega)
      dsimp only at hnext
      refine ⟨fun i hi => ?_, fun j hj => ?_⟩
      · rw [hnext.1 i hi,
            vec16_get_set _ (2 * p + 1) i _ (by omega) hi,
            vec16_get_set _ (2 * p) i _ (by omega) hi]
        by_cases hi0 : i = 2 * p
        · subst hi0; dsimp only [qRes]
          rw [if_neg (by omega), if_pos rfl, if_neg (by omega), if_pos (by omega), Nat.add_zero, hQ.1]
          exact congrArg (oa0.get (2 * p) + ·) (sumNat_congr (fun j _ => if_pos (Nat.zero_le _)))
        · by_cases hi1 : i = 2 * p + 1
          · subst hi1; dsimp only [qRes]
            rw [if_pos rfl, if_neg (by omega), if_pos (by omega), Nat.add_zero, hQ.2.1]
            exact congrArg (oa0.get (2 * p + 1) + ·) (sumNat_congr (fun j _ => if_pos (Nat.zero_le _)))
          · simp only [hi0, hi1, ↓reduceIte]
            have hiff : (p + 1 ≤ i / 2) ↔ (p ≤ i / 2) := by omega
            by_cases hc : p + 1 ≤ i / 2
            · rw [if_pos hc, if_pos (hiff.mp hc)]
            · rw [if_neg hc, if_neg (fun h => hc (hiff.mpr h))]
      · rw [hnext.2 j hj]; dsimp only [qRes]
        rw [hQ.2.2 j hj, if_pos (Nat.zero_le _)]
        have hsplit : sumNat 16 (fun i => if p ≤ i / 2 then Int.natAbs (E i j) else 0) =
            Int.natAbs (E (2 * p) j) + Int.natAbs (E (2 * p + 1) j) +
            sumNat 16 (fun i => if p + 1 ≤ i / 2 then Int.natAbs (E i j) else 0) := by
          have heq : ∀ i, i < 16 →
              (if p ≤ i / 2 then Int.natAbs (E i j) else 0) =
              (if i = 2 * p then Int.natAbs (E (2 * p) j) else 0) +
              (if i = 2 * p + 1 then Int.natAbs (E (2 * p + 1) j) else 0) +
              (if p + 1 ≤ i / 2 then Int.natAbs (E i j) else 0) := by
            intro i hi
            by_cases h1 : i = 2 * p
            · subst h1
              rw [if_pos (by omega), if_pos rfl, if_neg (by omega), if_neg (by omega), Nat.add_zero]
            · by_cases h2 : i = 2 * p + 1
              · subst h2
                rw [if_pos (by omega), if_neg h1, if_pos rfl, if_neg (by omega)]
                simp only [Nat.zero_add, Nat.add_zero]
              · have hiff : (p ≤ i / 2) ↔ (p + 1 ≤ i / 2) := by omega
                rw [if_neg h1, if_neg h2, Nat.zero_add]
                by_cases h3 : p + 1 ≤ i / 2
                · rw [if_pos (hiff.mpr h3), if_pos h3]
                · rw [if_neg (fun h => h3 (hiff.mp h)), if_neg h3]
          rw [sumNat_congr heq, sumNat_add, sumNat_add,
              sumNat_single 16 (2 * p) _ (by omega), sumNat_single 16 (2 * p + 1) _ (by omega)]
        rw [hsplit]; omega
  have hfin := hloopP 8 0 offA0 offB0 (by omega)
  refine ⟨fun i hi => ?_, fun j hj => ?_⟩
  · have h1 := hfin.1 i hi; rw [if_pos (Nat.zero_le _)] at h1; exact h1
  · have h2 := hfin.2 j hj
    rw [h2]; exact congrArg (offB0.get j + ·) (sumNat_congr (fun i _ => if_pos (Nat.zero_le _)))

private theorem checkDiagDomVec16_spec {d o : Vec16 Nat} (h : checkDiagDomVec16 d o = true) :
    ∀ i, i < 16 → o.get i < d.get i := by
  unfold checkDiagDomVec16 at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  intro i hi
  match i with
  | 0 => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  | 1 => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 2 => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 3 => exact h.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 4 => exact h.1.1.1.1.1.1.1.1.1.1.1.2
  | 5 => exact h.1.1.1.1.1.1.1.1.1.1.2
  | 6 => exact h.1.1.1.1.1.1.1.1.1.2
  | 7 => exact h.1.1.1.1.1.1.1.1.2
  | 8 => exact h.1.1.1.1.1.1.1.2
  | 9 => exact h.1.1.1.1.1.1.2
  | 10 => exact h.1.1.1.1.1.2
  | 11 => exact h.1.1.1.1.2
  | 12 => exact h.1.1.1.2
  | 13 => exact h.1.1.2
  | 14 => exact h.1.2
  | 15 => exact h.2
  | _ + 16 => omega

private theorem nRowCur_entry_eq (nRowCur : List (Nat × Nat)) (b i j : Nat) :
    let (_, hasN, nBlk) :=
      match nRowCur with
      | (b', packed) :: nTail =>
        if b' == b then (nTail, true, unpackNBlockRaw packed)
        else (nRowCur, false, zeroNBlkRaw)
      | [] => ([], false, zeroNBlkRaw)
    (if (match nRowCur with | (b', _) :: _ => b' == b | [] => false) = true then
      Int.ofNat (getNBlkEntryBiased
        (match nRowCur with | (b', pk) :: _ => if b' == b then unpackNBlockRaw pk else zeroNBlkRaw | [] => zeroNBlkRaw)
        (match nRowCur with | (b', _) :: _ => b' == b | [] => false) i j) - Int.ofNat N_BIAS_NAT
    else 0) =
    (if hasN then Int.ofNat (getNBlkEntryBiased nBlk hasN i j) - Int.ofNat N_BIAS_NAT else 0) := by
  cases nRowCur with
  | nil => rfl
  | cons hd _ =>
    rcases hd with ⟨b', pk⟩
    cases hbb : (b' == b) <;> simp [hbb]

private theorem groupNBlocks_spec {nb : Vec17 (List (Nat × Nat))} {nByRow : Vec17 (List (Nat × Nat))}
    (hn : groupNBlocks nb = some nByRow) :
    ∀ a, a < 17 → validateNRow a false 0 (nByRow.get a) = true := by
  unfold groupNBlocks at hn
  cases hok :
    (validateNRow 0 false 0 nb.e0 && validateNRow 1 false 0 nb.e1 &&
     validateNRow 2 false 0 nb.e2 && validateNRow 3 false 0 nb.e3 &&
     validateNRow 4 false 0 nb.e4 && validateNRow 5 false 0 nb.e5 &&
     validateNRow 6 false 0 nb.e6 && validateNRow 7 false 0 nb.e7 &&
     validateNRow 8 false 0 nb.e8 && validateNRow 9 false 0 nb.e9 &&
     validateNRow 10 false 0 nb.e10 && validateNRow 11 false 0 nb.e11 &&
     validateNRow 12 false 0 nb.e12 && validateNRow 13 false 0 nb.e13 &&
     validateNRow 14 false 0 nb.e14 && validateNRow 15 false 0 nb.e15 &&
     validateNRow 16 false 0 nb.e16) with
  | false => rw [hok] at hn; simp at hn
  | true =>
    rw [hok] at hn; simp only [↓reduceIte] at hn; injection hn with hneq; subst hneq
    simp only [Bool.and_eq_true] at hok
    intro a ha
    match a with
    | 0 => exact hok.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
    | 1 => exact hok.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
    | 2 => exact hok.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
    | 3 => exact hok.1.1.1.1.1.1.1.1.1.1.1.1.1.2
    | 4 => exact hok.1.1.1.1.1.1.1.1.1.1.1.1.2
    | 5 => exact hok.1.1.1.1.1.1.1.1.1.1.1.2
    | 6 => exact hok.1.1.1.1.1.1.1.1.1.1.2
    | 7 => exact hok.1.1.1.1.1.1.1.1.1.2
    | 8 => exact hok.1.1.1.1.1.1.1.1.2
    | 9 => exact hok.1.1.1.1.1.1.1.2
    | 10 => exact hok.1.1.1.1.1.1.2
    | 11 => exact hok.1.1.1.1.1.2
    | 12 => exact hok.1.1.1.1.2
    | 13 => exact hok.1.1.1.2
    | 14 => exact hok.1.1.2
    | 15 => exact hok.1.2
    | 16 => exact hok.2
    | _ + 17 => omega

private theorem packRGroupVec_spec (b : Nat) (g : Vec16 (List Nat)) (grp : Vec16 PackedRCol)
    (hg : packRGroupVec b g = some grp) :
    ∀ q, q < 16 → unpackRColChunks q (b + 1) 0 (g.get q) 0 0 0 [] = some (grp.get q) := by
  unfold packRGroupVec at hg
  cases h0 : unpackRColChunks 0 (b + 1) 0 g.e0 0 0 0 [] with | none => simp [h0] at hg | some c0 =>
  cases h1 : unpackRColChunks 1 (b + 1) 0 g.e1 0 0 0 [] with | none => simp [h0, h1] at hg | some c1 =>
  cases h2 : unpackRColChunks 2 (b + 1) 0 g.e2 0 0 0 [] with | none => simp [h0, h1, h2] at hg | some c2 =>
  cases h3 : unpackRColChunks 3 (b + 1) 0 g.e3 0 0 0 [] with | none => simp [h0, h1, h2, h3] at hg | some c3 =>
  cases h4 : unpackRColChunks 4 (b + 1) 0 g.e4 0 0 0 [] with | none => simp [h0, h1, h2, h3, h4] at hg | some c4 =>
  cases h5 : unpackRColChunks 5 (b + 1) 0 g.e5 0 0 0 [] with | none => simp [h0, h1, h2, h3, h4, h5] at hg | some c5 =>
  cases h6 : unpackRColChunks 6 (b + 1) 0 g.e6 0 0 0 [] with | none => simp [h0, h1, h2, h3, h4, h5, h6] at hg | some c6 =>
  cases h7 : unpackRColChunks 7 (b + 1) 0 g.e7 0 0 0 [] with | none => simp [h0, h1, h2, h3, h4, h5, h6, h7] at hg | some c7 =>
  cases h8 : unpackRColChunks 8 (b + 1) 0 g.e8 0 0 0 [] with | none => simp [h0, h1, h2, h3, h4, h5, h6, h7, h8] at hg | some c8 =>
  cases h9 : unpackRColChunks 9 (b + 1) 0 g.e9 0 0 0 [] with | none => simp [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9] at hg | some c9 =>
  cases h10 : unpackRColChunks 10 (b + 1) 0 g.e10 0 0 0 [] with | none => simp [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10] at hg | some c10 =>
  cases h11 : unpackRColChunks 11 (b + 1) 0 g.e11 0 0 0 [] with | none => simp [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11] at hg | some c11 =>
  cases h12 : unpackRColChunks 12 (b + 1) 0 g.e12 0 0 0 [] with | none => simp [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12] at hg | some c12 =>
  cases h13 : unpackRColChunks 13 (b + 1) 0 g.e13 0 0 0 [] with | none => simp [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13] at hg | some c13 =>
  cases h14 : unpackRColChunks 14 (b + 1) 0 g.e14 0 0 0 [] with | none => simp [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14] at hg | some c14 =>
  cases h15 : unpackRColChunks 15 (b + 1) 0 g.e15 0 0 0 [] with | none => simp [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15] at hg | some c15 =>
  simp only [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15] at hg
  injection hg with hgv; subst hgv
  intro q hq
  match q with
  | 0 => exact h0 | 1 => exact h1 | 2 => exact h2 | 3 => exact h3
  | 4 => exact h4 | 5 => exact h5 | 6 => exact h6 | 7 => exact h7
  | 8 => exact h8 | 9 => exact h9 | 10 => exact h10 | 11 => exact h11
  | 12 => exact h12 | 13 => exact h13 | 14 => exact h14 | 15 => exact h15
  | _ + 16 => omega

private theorem packAllRCols_spec {chunks : Vec17 (Vec16 (List Nat))} {rAll : List (Vec16 PackedRCol)}
    (hr : packAllRCols chunks = some rAll) :
    rAll.length = 17 ∧
    ∀ b q, b < 17 → q < 16 →
      let rDig (b q k : Nat) : Nat := rColDigit b q ((chunks.get b).get q) k
      let pc := (rAll.getD b (Vec16.replicate ⟨[], 0⟩)).get q
      (∀ k, rDig b q k < P18_1) ∧
      (∀ k, 16 * b + q < k → rDig b q k = SR_NAT) ∧
      pc.prefs.length = b + 1 ∧
      (∀ a, a ≤ b → pc.prefs.getD a (0, 0) =
        (sumNat (16 * (a + 1)) (fun k => rDig b q k * BR_MASK ^ k),
         sumNat (16 * (a + 1)) (fun k => rDig b q k))) ∧
      pc.revFull = sumNat (16 * (b + 1)) (fun k => rDig b q (16 * (b + 1) - 1 - k) * BR_MASK ^ k) := by
  unfold packAllRCols at hr
  cases g0 : packRGroupVec 0 chunks.e0 with | none => simp [g0] at hr | some v0 =>
  cases g1 : packRGroupVec 1 chunks.e1 with | none => simp [g0, g1] at hr | some v1 =>
  cases g2 : packRGroupVec 2 chunks.e2 with | none => simp [g0, g1, g2] at hr | some v2 =>
  cases g3 : packRGroupVec 3 chunks.e3 with | none => simp [g0, g1, g2, g3] at hr | some v3 =>
  cases g4 : packRGroupVec 4 chunks.e4 with | none => simp [g0, g1, g2, g3, g4] at hr | some v4 =>
  cases g5 : packRGroupVec 5 chunks.e5 with | none => simp [g0, g1, g2, g3, g4, g5] at hr | some v5 =>
  cases g6 : packRGroupVec 6 chunks.e6 with | none => simp [g0, g1, g2, g3, g4, g5, g6] at hr | some v6 =>
  cases g7 : packRGroupVec 7 chunks.e7 with | none => simp [g0, g1, g2, g3, g4, g5, g6, g7] at hr | some v7 =>
  cases g8 : packRGroupVec 8 chunks.e8 with | none => simp [g0, g1, g2, g3, g4, g5, g6, g7, g8] at hr | some v8 =>
  cases g9 : packRGroupVec 9 chunks.e9 with | none => simp [g0, g1, g2, g3, g4, g5, g6, g7, g8, g9] at hr | some v9 =>
  cases g10 : packRGroupVec 10 chunks.e10 with | none => simp [g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10] at hr | some v10 =>
  cases g11 : packRGroupVec 11 chunks.e11 with | none => simp [g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11] at hr | some v11 =>
  cases g12 : packRGroupVec 12 chunks.e12 with | none => simp [g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12] at hr | some v12 =>
  cases g13 : packRGroupVec 13 chunks.e13 with | none => simp [g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13] at hr | some v13 =>
  cases g14 : packRGroupVec 14 chunks.e14 with | none => simp [g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14] at hr | some v14 =>
  cases g15 : packRGroupVec 15 chunks.e15 with | none => simp [g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15] at hr | some v15 =>
  cases g16 : packRGroupVec 16 chunks.e16 with | none => simp [g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16] at hr | some v16 =>
  simp only [g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16] at hr
  injection hr with hrEq; subst hrEq
  refine ⟨rfl, fun b q hb hq => ?_⟩
  match b with
  | 0 => exact unpackRColChunks_spec 0 q (by omega) hq _ (packRGroupVec_spec 0 _ _ g0 q hq)
  | 1 => exact unpackRColChunks_spec 1 q (by omega) hq _ (packRGroupVec_spec 1 _ _ g1 q hq)
  | 2 => exact unpackRColChunks_spec 2 q (by omega) hq _ (packRGroupVec_spec 2 _ _ g2 q hq)
  | 3 => exact unpackRColChunks_spec 3 q (by omega) hq _ (packRGroupVec_spec 3 _ _ g3 q hq)
  | 4 => exact unpackRColChunks_spec 4 q (by omega) hq _ (packRGroupVec_spec 4 _ _ g4 q hq)
  | 5 => exact unpackRColChunks_spec 5 q (by omega) hq _ (packRGroupVec_spec 5 _ _ g5 q hq)
  | 6 => exact unpackRColChunks_spec 6 q (by omega) hq _ (packRGroupVec_spec 6 _ _ g6 q hq)
  | 7 => exact unpackRColChunks_spec 7 q (by omega) hq _ (packRGroupVec_spec 7 _ _ g7 q hq)
  | 8 => exact unpackRColChunks_spec 8 q (by omega) hq _ (packRGroupVec_spec 8 _ _ g8 q hq)
  | 9 => exact unpackRColChunks_spec 9 q (by omega) hq _ (packRGroupVec_spec 9 _ _ g9 q hq)
  | 10 => exact unpackRColChunks_spec 10 q (by omega) hq _ (packRGroupVec_spec 10 _ _ g10 q hq)
  | 11 => exact unpackRColChunks_spec 11 q (by omega) hq _ (packRGroupVec_spec 11 _ _ g11 q hq)
  | 12 => exact unpackRColChunks_spec 12 q (by omega) hq _ (packRGroupVec_spec 12 _ _ g12 q hq)
  | 13 => exact unpackRColChunks_spec 13 q (by omega) hq _ (packRGroupVec_spec 13 _ _ g13 q hq)
  | 14 => exact unpackRColChunks_spec 14 q (by omega) hq _ (packRGroupVec_spec 14 _ _ g14 q hq)
  | 15 => exact unpackRColChunks_spec 15 q (by omega) hq _ (packRGroupVec_spec 15 _ _ g15 q hq)
  | 16 => exact unpackRColChunks_spec 16 q (by omega) hq _ (packRGroupVec_spec 16 _ _ g16 q hq)
  | _ + 17 => omega

private theorem checkOrbitCertFWHT_unpack {cert : OrbitCert} (h : checkOrbitCertFWHT cert = true) :
    ∃ (base : BaseBlocks34) (sig20 gam20 : Vec16 Vec16I)
      (facetPairs : List (Vec16I × Vec16 Vec16I))
      (nByRow : Vec17 (List (Nat × Nat)))
      (rAll : List (Vec16 PackedRCol)),
      assembleBaseBlocks34FWHT cert.k0Num32 = some base ∧
      checkK0InL5 cert.k0Num32 = true ∧
      2 * cert.bRBits ≤ 35 ∧
      matMulATA16Opt cert.aSigPacked = some sig20 ∧
      (if cert.useClip then matMulATA16Opt cert.aGamPacked else some zeroMat16I) = some gam20 ∧
      buildFacetPairs cert.facets = some facetPairs ∧
      groupNBlocks cert.nBlocksPacked = some nByRow ∧
      packAllRCols cert.rColsChunks = some rAll ∧
      (procOuterRows base cert.k0Num32 (dot16 cert.k0Num32 cert.k0Num32 - 226) cert.useClip
        sig20 gam20 facetPairs nByRow (Nat.pow 2 (35 - 2 * cert.bRBits))
        17 0 rAll (Vec17.replicate (Vec16.replicate 0))).isSome = true := by
  unfold checkOrbitCertFWHT at h
  cases hbase : assembleBaseBlocks34FWHT cert.k0Num32 with
  | none => rw [hbase] at h; cases h
  | some base =>
    rw [hbase] at h
    unfold checkOrbitCertWithBase at h
    cases hhdr : (checkK0InL5 cert.k0Num32 && decide (2 * cert.bRBits ≤ 35)) with
    | false => rw [hhdr] at h; simp at h
    | true =>
      rw [hhdr] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hhdr
      cases hsig : matMulATA16Opt cert.aSigPacked with
      | none => rw [hsig] at h; cases h
      | some sig20 =>
        cases hgam : (if cert.useClip then matMulATA16Opt cert.aGamPacked else some zeroMat16I) with
        | none => rw [hsig, hgam] at h; cases h
        | some gam20 =>
          cases hfac : buildFacetPairs cert.facets with
          | none => rw [hsig, hgam, hfac] at h; cases h
          | some facetPairs =>
            cases hn : groupNBlocks cert.nBlocksPacked with
            | none => rw [hsig, hgam, hfac, hn] at h; cases h
            | some nByRow =>
              cases hr : packAllRCols cert.rColsChunks with
              | none => rw [hsig, hgam, hfac, hn, hr] at h; cases h
              | some rAll =>
                rw [hsig, hgam, hfac, hn, hr] at h
                exact ⟨base, sig20, gam20, facetPairs, nByRow, rAll,
                  rfl, hhdr.1, hhdr.2, rfl, rfl, rfl, rfl, rfl, h⟩

private theorem peelRAll_spec (a : Nat) (grps : List (Vec16 PackedRCol)) :
    (peelRAll a grps).length = grps.length - a ∧
    ∀ d, a + d < grps.length → ∀ q, q < 16 →
      let pc := ((peelRAll a grps).getD d (Vec16.replicate ⟨[], 0⟩)).get q
      let orig := (grps.getD (a + d) (Vec16.replicate ⟨[], 0⟩)).get q
      pc.prefs = orig.prefs.drop a ∧ pc.revFull = orig.revFull := by
  induction a generalizing grps with
  | zero =>
    refine ⟨by simp [peelRAll], fun d _ q _ => by simp [peelRAll]⟩
  | succ m ih =>
    cases grps with
    | nil =>
      refine ⟨by simp [peelRAll_nil], fun d hd => by simp at hd⟩
    | cons g0 rest =>
      unfold peelRAll
      rcases ih (rest.map tailGroup) with ⟨hlen_p, hget_p⟩
      refine ⟨by rw [hlen_p]; simp, fun d hd q hq => ?_⟩
      simp only [List.length_cons] at hd
      have hmd : m + d < (rest.map tailGroup).length := by simp; omega
      rcases hget_p d hmd q hq with ⟨hp, hr'⟩
      have hget_map : ∀ (l : List (Vec16 PackedRCol)) (idx : Nat), idx < l.length →
          (l.map tailGroup).getD idx (Vec16.replicate ⟨[], 0⟩) =
            tailGroup (l.getD idx (Vec16.replicate ⟨[], 0⟩)) := by
        intro l idx hidx
        simp only [List.getD, List.getElem?_map]
        cases hge : l[idx]? with
        | none => have := List.getElem?_eq_none_iff.mp hge; omega
        | some v => simp
      have htail_get : ∀ (v : Vec16 PackedRCol), (tailGroup v).get q = tailCol (v.get q) := by
        intro v; cases v; unfold tailGroup
        match q with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
      have htail_col : ∀ (pc : PackedRCol),
          (tailCol pc).prefs = pc.prefs.drop 1 ∧ (tailCol pc).revFull = pc.revFull := by
        intro pc; cases pc with | mk prefs rf => cases prefs <;> simp [tailCol]
      rw [hget_map rest (m + d) (by omega), htail_get] at hp hr'
      have horig : ((g0 :: rest).getD (m + 1 + d) (Vec16.replicate ⟨[], 0⟩)) =
          rest.getD (m + d) (Vec16.replicate ⟨[], 0⟩) := by
        rw [show m + 1 + d = (m + d) + 1 by omega]; rfl
      rw [horig]
      rcases htail_col ((rest.getD (m + d) (Vec16.replicate ⟨[], 0⟩)).get q) with ⟨hdp, hdr⟩
      dsimp only
      rw [hp, hdp, List.drop_drop, Nat.add_comm 1 m, hr', hdr]
      exact ⟨rfl, rfl⟩

private theorem headGroup_get (grp : Vec16 PackedRCol) (q : Nat) (hq : q < 16) :
    (headGroup grp).get q = (grp.get q).prefs.getD 0 (0, 0) := by
  have hhc : ∀ pc : PackedRCol, headCol pc = pc.prefs.getD 0 (0, 0) := by
    intro pc; cases pc with | mk ps _ => cases ps <;> rfl
  cases grp; unfold headGroup
  match q with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => exact hhc _
  | _ + 16 => omega

private theorem sumInt_add_split (m k : Nat) (f : Nat → Int) :
    sumInt (m + k) f = sumInt m f + sumInt k (fun j => f (m + j)) := by
  induction k with
  | zero => simp [sumInt]
  | succ r ih => rw [← Nat.add_assoc, sumInt_succ, sumInt_succ, ih, Int.add_assoc]

private theorem rtr_trunc_eq (rDig : Nat → Nat → Nat → Nat)
    (hupper : ∀ b q, b < 17 → q < 16 → ∀ k, 16 * b + q < k → rDig b q k = SR_NAT)
    (a b i j : Nat) (ha : a < 17) (hb : b < 17) (hab : a ≤ b) (hi : i < 16) (hj : j < 16) :
    let R : Fin 272 → Fin 272 → Int :=
      fun k col => Int.ofNat (rDig (col.val / 16) (col.val % 16) k.val) - Int.ofNat SR_NAT
    let L := 16 * (a + 1)
    let p : Fin 272 := ⟨a * 16 + i, by omega⟩
    let q : Fin 272 := ⟨b * 16 + j, by omega⟩
    Int.ofNat (sumNat L (fun k => rDig a i k * rDig b j k) + L * SR_NAT * SR_NAT) -
      Int.ofNat (SR_NAT * (sumNat L (fun k => rDig a i k) + sumNat L (fun k => rDig b j k))) =
    (List.finRange 272).foldl (fun acc k => acc + R k p * R k q) 0 := by
  intro R L p q
  have hsh := shifted_dot_int L SR_NAT (rDig a i) (rDig b j)
  have hlhs :
      Int.ofNat (sumNat L (fun k => rDig a i k * rDig b j k) + L * SR_NAT * SR_NAT) -
        Int.ofNat (SR_NAT * (sumNat L (fun k => rDig a i k) + sumNat L (fun k => rDig b j k))) =
      Int.ofNat (sumNat L (fun k => rDig a i k * rDig b j k)) -
        Int.ofNat SR_NAT * (Int.ofNat (sumNat L (rDig a i)) + Int.ofNat (sumNat L (rDig b j))) +
        Int.ofNat (L * SR_NAT * SR_NAT) := by
    simp only [ofNat_add_eq, ofNat_mul_eq]
    rw [show (fun k => rDig a i k) = rDig a i from rfl, show (fun k => rDig b j k) = rDig b j from rfl]; omega
  rw [hlhs, hsh, sumInt_eq_foldl_finRange 272]
  have h272 : (272 : Nat) = L + (272 - L) := by dsimp [L]; omega
  have hsplit := sumInt_add_split L (272 - L)
    (fun k => if h : k < 272 then R ⟨k, h⟩ p * R ⟨k, h⟩ q else 0)
  have h272_sum :
      sumInt 272 (fun k => if h : k < 272 then R ⟨k, h⟩ p * R ⟨k, h⟩ q else 0) =
      sumInt L (fun k => if h : k < 272 then R ⟨k, h⟩ p * R ⟨k, h⟩ q else 0) +
      sumInt (272 - L) (fun t => if h : L + t < 272 then R ⟨L + t, h⟩ p * R ⟨L + t, h⟩ q else 0) := by
    rw [← hsplit]; exact congrArg (fun n => sumInt n _) h272
  rw [h272_sum]
  have htail0 : sumInt (272 - L) (fun t =>
      if h : L + t < 272 then R ⟨L + t, h⟩ p * R ⟨L + t, h⟩ q else 0) = 0 := by
    have hz : ∀ t, t < 272 - L →
        (if h : L + t < 272 then R ⟨L + t, h⟩ p * R ⟨L + t, h⟩ q else 0) = 0 := by
      intro t ht
      have hlt : L + t < 272 := by dsimp [L] at ht ⊢; omega
      simp only [hlt, dite_true, R, p]
      have hd1 : (a * 16 + i) / 16 = a := by omega
      have hm1 : (a * 16 + i) % 16 = i := by omega
      rw [hd1, hm1, hupper a i ha hi (L + t) (by dsimp [L]; omega), Int.sub_self, Int.zero_mul]
    rw [sumInt_congr hz, sumInt_zero]
  rw [htail0, Int.add_zero]
  apply sumInt_congr; intro k hk
  have hk272 : k < 272 := by dsimp [L] at hk; omega
  simp only [hk272, dite_true, R, p, q]
  have hd1 : (a * 16 + i) / 16 = a := by omega
  have hm1 : (a * 16 + i) % 16 = i := by omega
  have hd2 : (b * 16 + j) / 16 = b := by omega
  have hm2 : (b * 16 + j) % 16 = j := by omega
  rw [hd1, hm1, hd2, hm2]

private def offPrefixOf (E : Fin 272 → Fin 272 → Int) (a b j : Nat) : Nat :=
  sumNat a (fun a' => sumNat 16 (fun i' =>
    if h : a' < 17 ∧ b < 17 ∧ i' < 16 ∧ j < 16 then
      Int.natAbs (E ⟨a' * 16 + i', by omega⟩ ⟨b * 16 + j, by omega⟩)
    else 0))

private theorem nat_add_congr {a b c d : Nat} (h1 : a = b) (h2 : c = d) : a + c = b + d := by
  rw [h1, h2]

private theorem offAbs_split_272 (E : Fin 272 → Fin 272 → Int)
    (hEsym : ∀ p q : Fin 272, E p q = E q p)
    (a : Nat) (ha : a < 17) (p : Fin 272) (hpa : p.val / 16 = a) :
    let i := p.val % 16
    (List.finRange 272).foldl (fun acc q => if q == p then acc else acc + Int.ofNat (Int.natAbs (E p q))) (0 : Int) =
    Int.ofNat (offPrefixOf E a a i +
      sumNat 16 (fun j => if hj : j < 16 then if j = i then 0 else Int.natAbs (E p ⟨a * 16 + j, by omega⟩) else 0) +
      sumNat (17 - (a + 1)) (fun d => sumNat 16 (fun j =>
        if h : a + 1 + d < 17 ∧ j < 16 then
          Int.natAbs (E p ⟨(a + 1 + d) * 16 + j, by omega⟩)
        else 0))) := by
  intro i
  have hi : i < 16 := Nat.mod_lt _ (by omega)
  have hp_eq : p = ⟨a * 16 + i, by omega⟩ := Fin.ext (by dsimp [i]; omega)
  have hfold_272 :
      (List.finRange 272).foldl (fun acc q => if q == p then acc else acc + Int.ofNat (Int.natAbs (E p q))) (0 : Int) =
      Int.ofNat (sumNat 272 (fun q =>
        if hq : q < 272 then
          if q = p.val then 0 else Int.natAbs (E p ⟨q, hq⟩)
        else 0)) := by
    rw [sumInt_ofNat]
    have hrec : ∀ (l : List (Fin 272)) (init : Int),
        l.foldl (fun acc q => if q == p then acc else acc + Int.ofNat (Int.natAbs (E p q))) init =
        l.foldl (fun acc q => acc + (if q = p then 0 else Int.ofNat (Int.natAbs (E p q)))) init := by
      intro l; induction l with
      | nil => intro _; rfl
      | cons x tl iht =>
        intro init; simp only [List.foldl_cons]
        by_cases hxp : x = p
        · subst hxp; simp only [beq_self_eq_true, ↓reduceIte, Int.add_zero]; exact iht init
        · rw [beq_false_of_ne hxp, if_neg (by decide), if_neg hxp]; exact iht _
    rw [hrec, sumInt_eq_foldl_finRange 272]
    apply sumInt_congr; intro q hq
    simp only [hq, dite_true]
    by_cases hqp : q = p.val
    · have : (⟨q, hq⟩ : Fin 272) = p := Fin.ext hqp
      simp [hqp, this]
    · have : (⟨q, hq⟩ : Fin 272) ≠ p := fun h => hqp (congrArg Fin.val h)
      simp [hqp, this]
  rw [hfold_272]
  congr 1
  have hmul_sum : ∀ (m : Nat) (f : Nat → Nat),
      sumNat (m * 16) f = sumNat m (fun b => sumNat 16 (fun j => f (b * 16 + j))) := by
    intro m f
    induction m with
    | zero => simp [sumNat]
    | succ r ihr => rw [Nat.succ_mul, sumNat_add_split (r * 16) 16, ihr]; rfl
  have h272 : sumNat 272 (fun q => if hq : q < 272 then if q = p.val then 0 else Int.natAbs (E p ⟨q, hq⟩) else 0) =
      sumNat (17 * 16) (fun q => if hq : q < 272 then if q = p.val then 0 else Int.natAbs (E p ⟨q, hq⟩) else 0) :=
    congrArg (fun n => sumNat n _) rfl
  rw [h272, hmul_sum 17]
  have h17 : sumNat 17 (fun b => sumNat 16 (fun j =>
        if hq : b * 16 + j < 272 then if b * 16 + j = p.val then 0 else Int.natAbs (E p ⟨b * 16 + j, hq⟩) else 0)) =
      sumNat (a + (1 + (17 - (a + 1)))) (fun b => sumNat 16 (fun j =>
        if hq : b * 16 + j < 272 then if b * 16 + j = p.val then 0 else Int.natAbs (E p ⟨b * 16 + j, hq⟩) else 0)) :=
    congrArg (fun n => sumNat n _) (by omega)
  rw [h17, sumNat_add_split a (1 + (17 - (a + 1))),
      sumNat_add_split 1 (17 - (a + 1)), ← Nat.add_assoc]
  refine nat_add_congr (nat_add_congr ?_ ?_) ?_
  · unfold offPrefixOf
    apply sumNat_congr; intro a' ha'
    apply sumNat_congr; intro i' hi'
    have hlt272 : a' * 16 + i' < 272 := by omega
    have hne : a' * 16 + i' ≠ p.val := by omega
    simp only [hlt272, dite_true, if_neg hne,
      show a' < 17 ∧ a < 17 ∧ i' < 16 ∧ i < 16 by omega, and_self, ← hp_eq]
    rw [hEsym ⟨a' * 16 + i', hlt272⟩ p]
  · rw [sumNat_succ 0, show sumNat 0 _ = 0 from rfl]
    simp only [Nat.zero_add, Nat.add_zero]
    apply sumNat_congr; intro j hj
    have hlt272 : a * 16 + j < 272 := by omega
    simp only [hlt272, hj, dite_true]
    by_cases hji : j = i
    · subst hji; simp [show a * 16 + i = p.val by omega]
    · simp [hji, show a * 16 + j ≠ p.val by omega]
  · apply sumNat_congr; intro d hd
    apply sumNat_congr; intro j hj
    have hlt272 : (a + (1 + d)) * 16 + j < 272 := by omega
    have hne : (a + (1 + d)) * 16 + j ≠ p.val := by omega
    simp only [hlt272, dite_true, if_neg hne,
      show a + 1 + d < 17 ∧ j < 16 by omega]
    congr 2; apply Fin.ext; dsimp; omega

private theorem procOuterRowStep_unwrap
    (base : BaseBlocks34) (k0Num32 : Vec16I) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (nByRow : Vec17 (List (Nat × Nat))) (shiftNat a : Nat)
    (grpA : Vec16 PackedRCol) (restA : List (Vec16 PackedRCol))
    (offV offV' : Vec17 (Vec16 Nat))
    (hstep : procOuterRowStep base k0Num32 c00Num useClip sig20 gam20 facetPairs nByRow shiftNat a grpA restA offV = some offV') :
    let diNat : Nat := if a == 0 then 8 else 1
    let diagRes := procDiagBlockLoopP base c00Num useClip sig20 gam20 facetPairs
      (if a == 0 then [] else filterBlockFacets (a - 1) (a - 1) facetPairs)
      a (if a == 0 then 0 else base.getQab (a - 1) (a - 1)) 0 0 (diNat * diNat) shiftNat
      (16 * (a + 1) * SR_NAT * SR_NAT)
      (Nat.pow 2 (WR_BITS * (16 * (a + 1))))
      (Nat.pow 2 (WR_BITS * (3 * (16 * (a + 1)))))
      (Nat.pow 2 (WR_BITS * (16 * (a + 1) - 1)))
      grpA (headGroup grpA) 8 0 (Vec16.replicate 0) (offV.get a)
    let loopRes := procOuterLoopB base k0Num32 c00Num useClip sig20 gam20 facetPairs
      a diNat shiftNat (16 * (a + 1) * SR_NAT * SR_NAT)
      (Nat.pow 2 (WR_BITS * (16 * (a + 1))))
      (Nat.pow 2 (WR_BITS * (3 * (16 * (a + 1)))))
      (Nat.pow 2 (WR_BITS * (16 * (a + 1) - 1)))
      grpA (headGroup grpA) (a + 1) restA (nByRow.get a) diagRes.2 offV
    checkDiagDomVec16 diagRes.1 loopRes.1 = true ∧ loopRes.2 = offV' := by
  have hlp_step : ∀ {α β γ : Type} (p : α × β) (f : α → β → γ), (let (x, y) := p; f x y) = f p.1 p.2 :=
    fun ⟨_, _⟩ _ => rfl
  unfold procOuterRowStep at hstep
  dsimp only at hstep
  repeat rw [hlp_step] at hstep
  dsimp only
  have hstep_if :
      (if checkDiagDomVec16
        (procDiagBlockLoopP base c00Num useClip sig20 gam20 facetPairs
          (if a == 0 then [] else filterBlockFacets (a - 1) (a - 1) facetPairs)
          a (if a == 0 then 0 else base.getQab (a - 1) (a - 1)) 0 0
          ((if a == 0 then 8 else 1) * (if a == 0 then 8 else 1)) shiftNat
          (16 * (a + 1) * SR_NAT * SR_NAT)
          (Nat.pow 2 (WR_BITS * (16 * (a + 1))))
          (Nat.pow 2 (WR_BITS * (3 * (16 * (a + 1)))))
          (Nat.pow 2 (WR_BITS * (16 * (a + 1) - 1)))
          grpA (headGroup grpA) 8 0 (Vec16.replicate 0) (offV.get a)).1
        (procOuterLoopB base k0Num32 c00Num useClip sig20 gam20 facetPairs
          a (if a == 0 then 8 else 1) shiftNat
          (16 * (a + 1) * SR_NAT * SR_NAT)
          (Nat.pow 2 (WR_BITS * (16 * (a + 1))))
          (Nat.pow 2 (WR_BITS * (3 * (16 * (a + 1)))))
          (Nat.pow 2 (WR_BITS * (16 * (a + 1) - 1)))
          grpA (headGroup grpA) (a + 1) restA (nByRow.get a)
          (procDiagBlockLoopP base c00Num useClip sig20 gam20 facetPairs
            (if a == 0 then [] else filterBlockFacets (a - 1) (a - 1) facetPairs)
            a (if a == 0 then 0 else base.getQab (a - 1) (a - 1)) 0 0
            ((if a == 0 then 8 else 1) * (if a == 0 then 8 else 1)) shiftNat
            (16 * (a + 1) * SR_NAT * SR_NAT)
            (Nat.pow 2 (WR_BITS * (16 * (a + 1))))
            (Nat.pow 2 (WR_BITS * (3 * (16 * (a + 1)))))
            (Nat.pow 2 (WR_BITS * (16 * (a + 1) - 1)))
            grpA (headGroup grpA) 8 0 (Vec16.replicate 0) (offV.get a)).2
          offV).1 = true then
        some (procOuterLoopB base k0Num32 c00Num useClip sig20 gam20 facetPairs
          a (if a == 0 then 8 else 1) shiftNat
          (16 * (a + 1) * SR_NAT * SR_NAT)
          (Nat.pow 2 (WR_BITS * (16 * (a + 1))))
          (Nat.pow 2 (WR_BITS * (3 * (16 * (a + 1)))))
          (Nat.pow 2 (WR_BITS * (16 * (a + 1) - 1)))
          grpA (headGroup grpA) (a + 1) restA (nByRow.get a)
          (procDiagBlockLoopP base c00Num useClip sig20 gam20 facetPairs
            (if a == 0 then [] else filterBlockFacets (a - 1) (a - 1) facetPairs)
            a (if a == 0 then 0 else base.getQab (a - 1) (a - 1)) 0 0
            ((if a == 0 then 8 else 1) * (if a == 0 then 8 else 1)) shiftNat
            (16 * (a + 1) * SR_NAT * SR_NAT)
            (Nat.pow 2 (WR_BITS * (16 * (a + 1))))
            (Nat.pow 2 (WR_BITS * (3 * (16 * (a + 1)))))
            (Nat.pow 2 (WR_BITS * (16 * (a + 1) - 1)))
            grpA (headGroup grpA) 8 0 (Vec16.replicate 0) (offV.get a)).2
          offV).2
      else none) = some offV' := by
    cases ha0 : (a == 0) <;> simp only [ha0, Bool.false_eq_true, ↓reduceIte] at hstep ⊢ <;> exact hstep
  cases hdom : checkDiagDomVec16 _ _ with
  | false => rw [hdom] at hstep_if; simp at hstep_if
  | true =>
    rw [hdom] at hstep_if; simp only [↓reduceIte] at hstep_if
    exact ⟨rfl, Option.some.inj hstep_if⟩

private theorem procOuterLoopB_spec
    (base : BaseBlocks34) (k0Num32 : Vec16I) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (nByRow : Vec17 (List (Nat × Nat)))
    (a shiftNat : Nat) (ha17 : a < 17)
    (grpA : Vec16 PackedRCol) (restA : List (Vec16 PackedRCol))
    (rDig : Nat → Nat → Nat → Nat)
    (E : Fin 272 → Fin 272 → Int)
    (hrDig_bound : ∀ b q k, b < 17 → q < 16 → rDig b q k ≤ P18_1)
    (hgrpA_eq : ∀ q, q < 16 →
      (headGroup grpA).get q =
        (sumNat (16 * (a + 1)) (fun k => rDig a q k * BR_MASK ^ k),
         sumNat (16 * (a + 1)) (fun k => rDig a q k)) ∧
      (grpA.get q).revFull =
        sumNat (16 * (a + 1)) (fun k => rDig a q (16 * (a + 1) - 1 - k) * BR_MASK ^ k))
    (hgrpB_eq : ∀ b, a < b → b < 17 → ∀ j, j < 16 →
      (headGroup (restA.getD (b - (a + 1)) (Vec16.replicate ⟨[], 0⟩))).get j =
        (sumNat (16 * (a + 1)) (fun k => rDig b j k * BR_MASK ^ k),
         sumNat (16 * (a + 1)) (fun k => rDig b j k)))
    (hEntryOff : ∀ (b i j : Nat) (_hab : a < b) (_hb : b < 17) (_hi : i < 16) (_hj : j < 16),
      let diNat : Nat := if a == 0 then 8 else 1
      let N := buildNMatrix nByRow
      Int.ofNat diNat *
        (evalBlockH35NoN base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
          (if a == 0 then [] else filterBlockFacets (a - 1) (b - 1) facetPairs)
          a b (if a == 0 then 0 else base.getQab (a - 1) (b - 1))
          (if a == 0 then base.gSh.getNat (b - 1) else 0)
          (if a == 0 then (if useClip then k0Num32.getNat (b - 1) * 1024 else 0) else 0) i j +
        N ⟨a * 16 + i, by omega⟩ ⟨b * 16 + j, by omega⟩) -
      (Int.ofNat (sumNat (16 * (a + 1)) (fun k => rDig a i k * rDig b j k) + 16 * (a + 1) * SR_NAT * SR_NAT) -
        Int.ofNat (SR_NAT * (sumNat (16 * (a + 1)) (fun k => rDig a i k) + sumNat (16 * (a + 1)) (fun k => rDig b j k)))) *
        Int.ofNat shiftNat =
      E ⟨a * 16 + i, by omega⟩ ⟨b * 16 + j, by omega⟩)
    (b : Nat) (remB : List (Vec16 PackedRCol)) (nRowCur : List (Nat × Nat))
    (oaIn : Vec16 Nat) (ovIn : Vec17 (Vec16 Nat))
    (hab : a < b) (hblen : b + remB.length = 17)
    (hremEq : remB = restA.drop (b - (a + 1)))
    (hnVal : validateNRow a (decide (b > a + 1)) (b - 1) nRowCur = true)
    (hnLkp : ∀ b', b ≤ b' → b' < 17 → lookupNPacked nRowCur b' = lookupNPacked (nByRow.get a) b') :
    let diNat : Nat := if a == 0 then 8 else 1
    let res := procOuterLoopB base k0Num32 (dot16 k0Num32 k0Num32 - 226) useClip
      sig20 gam20 facetPairs a diNat shiftNat (16 * (a + 1) * SR_NAT * SR_NAT)
      (Nat.pow 2 (WR_BITS * (16 * (a + 1))))
      (Nat.pow 2 (WR_BITS * (3 * (16 * (a + 1)))))
      (Nat.pow 2 (WR_BITS * (16 * (a + 1) - 1)))
      grpA (headGroup grpA) b remB nRowCur oaIn ovIn
    (∀ (i : Nat) (hi : i < 16), res.1.get i = oaIn.get i +
      sumNat (17 - b) (fun d => sumNat 16 (fun j =>
        if h : b + d < 17 ∧ j < 16 then
          Int.natAbs (E ⟨a * 16 + i, by omega⟩ ⟨(b + d) * 16 + j, by omega⟩)
        else 0))) ∧
    (∀ (b' j : Nat) (hb' : b' < 17) (hj : j < 16),
      (res.2.get b').get j = (ovIn.get b').get j +
        if b ≤ b' then
          sumNat 16 (fun i =>
            if hi : i < 16 then Int.natAbs (E ⟨a * 16 + i, by omega⟩ ⟨b' * 16 + j, by omega⟩) else 0)
        else 0) := by
  let diNat : Nat := if a == 0 then 8 else 1
  let N := buildNMatrix nByRow
  induction remB generalizing b nRowCur oaIn ovIn with
  | nil =>
    simp only [List.length_nil, Nat.add_zero] at hblen
    subst hblen
    unfold procOuterLoopB
    refine ⟨fun i hi => by simp [sumNat], fun b' j hb' hj => by rw [if_neg (by omega), Nat.add_zero]⟩
  | cons grpB restB ihB =>
    simp only [List.length_cons] at hblen
    have hgrpB_fp : ∀ j, j < 16 →
        (headGroup grpB).get j =
          (sumNat (16 * (a + 1)) (fun k => rDig b j k * BR_MASK ^ k),
           sumNat (16 * (a + 1)) (fun k => rDig b j k)) := by
      intro j hj
      have hget_b : restA.getD (b - (a + 1)) (Vec16.replicate ⟨[], 0⟩) = grpB := by
        have h2 : (restA.drop (b - (a + 1))).getD 0 (Vec16.replicate ⟨[], 0⟩) = grpB := by
          rw [← hremEq]; rfl
        simp only [List.getD, List.getElem?_drop, Nat.add_zero] at h2
        exact h2
      rw [← hget_b]; exact hgrpB_eq b hab (by omega) j hj
    have hn_step :
        let (nRowNext, hasN, nBlk) :=
          match nRowCur with
          | (b', packed) :: nTail =>
            if b' == b then (nTail, true, unpackNBlockRaw packed)
            else (nRowCur, false, zeroNBlkRaw)
          | [] => ([], false, zeroNBlkRaw)
        validateNRow a true b nRowNext = true ∧
        (∀ b', b + 1 ≤ b' → b' < 17 → lookupNPacked nRowNext b' = lookupNPacked (nByRow.get a) b') ∧
        (∀ (i j : Nat) (hi : i < 16) (hj : j < 16),
          (if hasN then Int.ofNat (getNBlkEntryBiased nBlk hasN i j) - Int.ofNat N_BIAS_NAT else 0) =
            N ⟨a * 16 + i, by omega⟩ ⟨b * 16 + j, by omega⟩) := by
      have hN_lkp : ∀ (i j : Nat) (hi : i < 16) (hj : j < 16),
          N ⟨a * 16 + i, by omega⟩ ⟨b * 16 + j, by omega⟩ =
            match lookupNPacked nRowCur b with
            | none => 0
            | some pk => unpackNEntryInt pk i j := by
        intro i j hi hj
        dsimp only [N]; unfold buildNMatrix; dsimp only
        have hda : (a * 16 + i) / 16 = a := by omega
        have hma : (a * 16 + i) % 16 = i := by omega
        have hdb : (b * 16 + j) / 16 = b := by omega
        have hmb : (b * 16 + j) % 16 = j := by omega
        rw [hda, hma, hdb, hmb, decide_eq_true hab, if_pos rfl, hnLkp b (Nat.le_refl b) (by omega)]
      cases nRowCur with
      | nil =>
        refine ⟨rfl, fun b' hb' hb17 => hnLkp b' (by omega) hb17, fun i j hi hj => ?_⟩
        rw [hN_lkp i j hi hj]; rfl
      | cons hd nTail =>
        rcases hd with ⟨b', pk⟩
        unfold validateNRow at hnVal
        by_cases hvc : (decide (a < b') && decide (b' < 17) && decide (pk < P25_120) &&
            (!(decide (b > a + 1)) || decide (b - 1 < b'))) = true
        · simp only [hvc, ↓reduceIte] at hnVal
          simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
            decide_eq_true_eq, decide_eq_false_iff_not] at hvc
          have hb_le_b' : b ≤ b' := by rcases hvc.2 with h1 | h2 <;> omega
          by_cases hbb' : b' = b
          · subst hbb'
            simp only [beq_self_eq_true, ↓reduceIte]
            refine ⟨hnVal, fun c hc hc17 => ?_, fun i j hi hj => ?_⟩
            · have hl := hnLkp c (by omega) hc17
              change (if b' == c then some pk else lookupNPacked nTail c) = lookupNPacked (nByRow.get a) c at hl
              rw [beq_false_of_ne (by omega : b' ≠ c), if_neg (by decide)] at hl
              exact hl
            · rw [hN_lkp i j hi hj]
              unfold lookupNPacked; simp only [beq_self_eq_true, ↓reduceIte]
              exact getNBlkEntryBiased_spec pk i j hi hj
          · have hbf : (b' == b) = false := beq_false_of_ne hbb'
            simp only [hbf, Bool.false_eq_true, ↓reduceIte]
            have hb_lt_b' : b < b' := by omega
            have hval_next : validateNRow a true b ((b', pk) :: nTail) = true := by
              unfold validateNRow
              have hcond : (decide (a < b') && decide (b' < 17) && decide (pk < P25_120) &&
                  (!true || decide (b < b'))) = true := by
                simp only [Bool.and_eq_true, Bool.not_true, Bool.false_or, decide_eq_true_eq]
                exact ⟨⟨⟨hvc.1.1.1, hvc.1.1.2⟩, hvc.1.2⟩, hb_lt_b'⟩
              rw [hcond, if_pos rfl]; exact hnVal
            refine ⟨hval_next, fun c hc hc17 => hnLkp c (by omega) hc17, fun i j hi hj => ?_⟩
            rw [hN_lkp i j hi hj]
            unfold lookupNPacked; simp only [hbf, Bool.false_eq_true, ↓reduceIte]
            rw [lookupNPacked_of_strict_gt a nTail b' b hnVal (by omega)]
        · simp only [hvc, Bool.false_eq_true, ↓reduceIte] at hnVal
    rcases hn_step with ⟨hnNextVal, hnNextLkp, hnEntryEq⟩
    have hnNextEq :
        (match nRowCur with
         | (b', packed) :: nTail => if b' == b then (nTail, true, unpackNBlockRaw packed) else (nRowCur, false, zeroNBlkRaw)
         | [] => ([], false, zeroNBlkRaw)).1 =
        (match nRowCur with | (b', _) :: nTail => if b' == b then nTail else nRowCur | [] => []) := by
      cases nRowCur with
      | nil => rfl
      | cons hd _ => rcases hd with ⟨b', pk⟩; cases hbb : (b' == b) <;> simp [hbb]
    rw [hnNextEq] at hnNextVal hnNextLkp
    have hoff_blk := procOffBlockLoopP_spec base (dot16 k0Num32 k0Num32 - 226) useClip
      sig20 gam20 facetPairs
      (if a == 0 then [] else filterBlockFacets (a - 1) (b - 1) facetPairs)
      (match nRowCur with | (b', _) :: _ => b' == b | [] => false)
      (match nRowCur with | (b', pk) :: _ => if b' == b then unpackNBlockRaw pk else zeroNBlkRaw | [] => zeroNBlkRaw)
      a b (if a == 0 then 0 else base.getQab (a - 1) (b - 1))
      (if a == 0 then base.gSh.getNat (b - 1) else 0)
      (if a == 0 then (if useClip then k0Num32.getNat (b - 1) * 1024 else 0) else 0)
      diNat shiftNat (16 * (a + 1) * SR_NAT * SR_NAT)
      grpA (headGroup grpA) (headGroup grpB) (rDig a) (rDig b)
      (fun i j => if h : i < 16 ∧ j < 16 then E ⟨a * 16 + i, by omega⟩ ⟨b * 16 + j, by omega⟩ else 0)
      (by omega)
      (fun i k hi _ => hrDig_bound a i k ha17 hi)
      (fun j k hj _ => hrDig_bound b j k (by omega) hj)
      (fun i hi => (hgrpA_eq i hi).1)
      hgrpB_fp
      (fun i hi => (hgrpA_eq i hi).2)
      (fun i j hi hj => by
        simp only [hi, hj, and_self, dite_true]
        rw [nRowCur_entry_eq nRowCur b i j, hnEntryEq i j hi hj]
        exact (hEntryOff b i j hab (by omega) hi hj).symm)
      oaIn (ovIn.get b)
    dsimp only at hoff_blk
    have hrestB_drop : restB = restA.drop (b + 1 - (a + 1)) := by
      have h1 : (restA.drop (b - (a + 1))).tail = restA.drop (b + 1 - (a + 1)) := by
        rw [List.tail_drop]; congr 1; omega
      rw [← h1, ← hremEq]; rfl
    let offRes := procOffBlockLoopP base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
      (if a == 0 then [] else filterBlockFacets (a - 1) (b - 1) facetPairs)
      (match nRowCur with | (b', _) :: _ => b' == b | [] => false)
      (match nRowCur with | (b', pk) :: _ => if b' == b then unpackNBlockRaw pk else zeroNBlkRaw | [] => zeroNBlkRaw)
      a b (if a == 0 then 0 else base.getQab (a - 1) (b - 1))
      (if a == 0 then base.gSh.getNat (b - 1) else 0)
      (if a == 0 then (if useClip then k0Num32.getNat (b - 1) * 1024 else 0) else 0)
      diNat shiftNat (16 * (a + 1) * SR_NAT * SR_NAT)
      (Nat.pow 2 (WR_BITS * (16 * (a + 1)))) (Nat.pow 2 (WR_BITS * (3 * (16 * (a + 1)))))
      (Nat.pow 2 (WR_BITS * (16 * (a + 1) - 1))) grpA (headGroup grpA) (headGroup grpB) 8 0 oaIn (ovIn.get b)
    have hnextB := ihB (b + 1)
      (match nRowCur with | (b', _) :: nTail => if b' == b then nTail else nRowCur | [] => [])
      offRes.1 (ovIn.modify b fun _ => offRes.2) (by omega) (by omega) hrestB_drop
      (by simp only [show b + 1 > a + 1 by omega, decide_true, Nat.add_sub_cancel]; exact hnNextVal)
      hnNextLkp
    dsimp only at hnextB
    have hsplit_17b : ∀ (f : Nat → Nat),
        sumNat (17 - b) (fun d => f (b + d)) =
        f b + sumNat (17 - (b + 1)) (fun d => f (b + 1 + d)) := by
      intro f
      have h1 : 17 - b = 1 + (17 - (b + 1)) := by omega
      rw [h1, sumNat_add_split 1 (17 - (b + 1)), sumNat_succ, show sumNat 0 _ = 0 from rfl]
      simp only [Nat.zero_add, Nat.add_zero]
      congr 1; apply sumNat_congr; intro d _; congr 1; omega
    have hif_step :
        (if a == 0 then
          ((0 : Int), base.gSh.getNat (b - 1),
           (if useClip then k0Num32.getNat (b - 1) * 1024 else 0),
           ([] : List (Int × Vec16 Vec16I)))
        else
          (base.getQab (a - 1) (b - 1), (0 : Int), (0 : Int),
           filterBlockFacets (a - 1) (b - 1) facetPairs)) =
        ((if a == 0 then 0 else base.getQab (a - 1) (b - 1)),
         (if a == 0 then base.gSh.getNat (b - 1) else 0),
         (if a == 0 then (if useClip then k0Num32.getNat (b - 1) * 1024 else 0) else 0),
         (if a == 0 then [] else filterBlockFacets (a - 1) (b - 1) facetPairs)) := by
      cases (a == 0) <;> rfl
    have hmatch_step :
        (match nRowCur with
         | (b', packed) :: nTail =>
           if b' == b then (nTail, true, unpackNBlockRaw packed)
           else (nRowCur, false, zeroNBlkRaw)
         | [] => ([], false, zeroNBlkRaw)) =
        ((match nRowCur with | (b', _) :: nTail => if b' == b then nTail else nRowCur | [] => []),
         (match nRowCur with | (b', _) :: _ => b' == b | [] => false),
         (match nRowCur with | (b', pk) :: _ => if b' == b then unpackNBlockRaw pk else zeroNBlkRaw | [] => zeroNBlkRaw)) := by
      cases nRowCur with
      | nil => rfl
      | cons hd _ => rcases hd with ⟨b', pk⟩; cases hbb : (b' == b) <;> simp [hbb]
    dsimp only [offRes, diNat] at hnextB
    dsimp only [diNat] at hoff_blk
    dsimp only [diNat]
    unfold procOuterLoopB
    dsimp only
    rw [hif_step, hmatch_step]
    dsimp only
    refine ⟨fun i hi => ?_, fun b' j hb' hj => ?_⟩
    · rw [hnextB.1 i hi, hoff_blk.1 i hi,
          hsplit_17b (fun c => sumNat 16 (fun j => if h : c < 17 ∧ j < 16 then Int.natAbs (E ⟨a * 16 + i, by omega⟩ ⟨c * 16 + j, by omega⟩) else 0))]
      have hhead_eq :
          sumNat 16 (fun j => Int.natAbs (if h : i < 16 ∧ j < 16 then E ⟨a * 16 + i, by omega⟩ ⟨b * 16 + j, by omega⟩ else 0)) =
          sumNat 16 (fun j => if h : b < 17 ∧ j < 16 then Int.natAbs (E ⟨a * 16 + i, by omega⟩ ⟨b * 16 + j, by omega⟩) else 0) :=
        sumNat_congr (fun j hj => by simp [hi, hj, show b < 17 by omega])
      rw [hhead_eq]; omega
    · rw [hnextB.2 b' j hb' hj, vec17_get_modify ovIn b b' _ (by omega) hb']
      by_cases hbb' : b' = b
      · subst hbb'
        simp only [↓reduceIte, show ¬ (b' + 1 ≤ b') by omega, Nat.add_zero, Nat.le_refl]
        rw [hoff_blk.2 j hj]
        exact nat_add_congr rfl (sumNat_congr (fun i hi => by simp [hi, hj]))
      · simp only [hbb', ↓reduceIte]
        have hiff : (b + 1 ≤ b') ↔ (b ≤ b') := by omega
        by_cases hc : b + 1 ≤ b'
        · rw [if_pos hc, if_pos (hiff.mp hc)]
        · rw [if_neg hc, if_neg (fun h => hc (hiff.mpr h))]

private theorem procOuterRows_spec
    (base : BaseBlocks34) (k0Num32 : Vec16I) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (nByRow : Vec17 (List (Nat × Nat))) (rAll : List (Vec16 PackedRCol))
    (shiftNat : Nat) (rDig : Nat → Nat → Nat → Nat)
    (E : Fin 272 → Fin 272 → Int)
    (hEsym : ∀ p q : Fin 272, E p q = E q p)
    (hn_valid : ∀ a, a < 17 → validateNRow a false 0 (nByRow.get a) = true)
    (hrAll_len : rAll.length = 17)
    (hrDig_bound : ∀ b q k, b < 17 → q < 16 → rDig b q k ≤ P18_1)
    (hrAll_prefs : ∀ b q a, b < 17 → q < 16 → a ≤ b →
      ((rAll.getD b (Vec16.replicate ⟨[], 0⟩)).get q).prefs.getD a (0, 0) =
        (sumNat (16 * (a + 1)) (fun k => rDig b q k * BR_MASK ^ k),
         sumNat (16 * (a + 1)) (fun k => rDig b q k)))
    (hrAll_rev : ∀ b q, b < 17 → q < 16 →
      ((rAll.getD b (Vec16.replicate ⟨[], 0⟩)).get q).revFull =
        sumNat (16 * (b + 1)) (fun k => rDig b q (16 * (b + 1) - 1 - k) * BR_MASK ^ k))
    (hEntryDiag : ∀ (a i j : Nat) (_ha : a < 17) (_hi : i < 16) (_hj : j < 16),
      let diNat : Nat := if a == 0 then 8 else 1
      Int.ofNat (diNat * diNat) *
        evalBlockH35NoN base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
          (if a == 0 then [] else filterBlockFacets (a - 1) (a - 1) facetPairs)
          a a (if a == 0 then 0 else base.getQab (a - 1) (a - 1)) 0 0 i j -
      (Int.ofNat (sumNat (16 * (a + 1)) (fun k => rDig a i k * rDig a j k) + 16 * (a + 1) * SR_NAT * SR_NAT) -
        Int.ofNat (SR_NAT * (sumNat (16 * (a + 1)) (fun k => rDig a i k) + sumNat (16 * (a + 1)) (fun k => rDig a j k)))) *
        Int.ofNat shiftNat =
      E ⟨a * 16 + i, by omega⟩ ⟨a * 16 + j, by omega⟩)
    (hEntryOff : ∀ (a b i j : Nat) (_hab : a < b) (_hb : b < 17) (_hi : i < 16) (_hj : j < 16),
      let diNat : Nat := if a == 0 then 8 else 1
      let N := buildNMatrix nByRow
      Int.ofNat diNat *
        (evalBlockH35NoN base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
          (if a == 0 then [] else filterBlockFacets (a - 1) (b - 1) facetPairs)
          a b (if a == 0 then 0 else base.getQab (a - 1) (b - 1))
          (if a == 0 then base.gSh.getNat (b - 1) else 0)
          (if a == 0 then (if useClip then k0Num32.getNat (b - 1) * 1024 else 0) else 0) i j +
        N ⟨a * 16 + i, by omega⟩ ⟨b * 16 + j, by omega⟩) -
      (Int.ofNat (sumNat (16 * (a + 1)) (fun k => rDig a i k * rDig b j k) + 16 * (a + 1) * SR_NAT * SR_NAT) -
        Int.ofNat (SR_NAT * (sumNat (16 * (a + 1)) (fun k => rDig a i k) + sumNat (16 * (a + 1)) (fun k => rDig b j k)))) *
        Int.ofNat shiftNat =
      E ⟨a * 16 + i, by omega⟩ ⟨b * 16 + j, by omega⟩)
    (rem a : Nat) (grps : List (Vec16 PackedRCol)) (offV : Vec17 (Vec16 Nat))
    (ha : a + rem = 17)
    (hgrps : grps = peelRAll a rAll)
    (hoffV : ∀ b j, a ≤ b → b < 17 → j < 16 → (offV.get b).get j = offPrefixOf E a b j)
    (hsome : (procOuterRows base k0Num32 (dot16 k0Num32 k0Num32 - 226) useClip
      sig20 gam20 facetPairs nByRow shiftNat rem a grps offV).isSome = true) :
    ∀ p : Fin 272, a ≤ p.val / 16 →
      (List.finRange 272).foldl (fun acc q => if q == p then acc else acc + Int.ofNat (Int.natAbs (E p q))) (0 : Int) < E p p := by
  induction rem generalizing a grps offV with
  | zero => intro p hp; omega
  | succ r ih =>
    subst hgrps
    have hpa_len : (peelRAll a rAll).length = 17 - a := by
      rw [(peelRAll_spec a rAll).1, hrAll_len]
    cases hpl : peelRAll a rAll with
    | nil => rw [hpl] at hpa_len; simp at hpa_len; omega
    | cons grpA restA =>
      rw [hpl] at hsome
      unfold procOuterRows at hsome
      cases hstep : procOuterRowStep base k0Num32 (dot16 k0Num32 k0Num32 - 226) useClip
          sig20 gam20 facetPairs nByRow shiftNat a grpA restA offV with
      | none => rw [hstep] at hsome; simp at hsome
      | some offV' =>
        rw [hstep] at hsome
        have hrest_peel : restA.map tailGroup = peelRAll (a + 1) rAll := by
          have h1 : peelRAll (a + 1) rAll = peelRAll 1 (peelRAll a rAll) := by rw [peelRAll_add]
          rw [h1, hpl]; rfl
        rw [hrest_peel] at hsome
        rcases procOuterRowStep_unwrap base k0Num32 (dot16 k0Num32 k0Num32 - 226) useClip
            sig20 gam20 facetPairs nByRow shiftNat a grpA restA offV offV' hstep with ⟨hdom_bool, hoffV'_eq⟩
        have hgrpA_eq : ∀ q, q < 16 →
            (headGroup grpA).get q =
              (sumNat (16 * (a + 1)) (fun k => rDig a q k * BR_MASK ^ k),
               sumNat (16 * (a + 1)) (fun k => rDig a q k)) ∧
            (grpA.get q).revFull =
              sumNat (16 * (a + 1)) (fun k => rDig a q (16 * (a + 1) - 1 - k) * BR_MASK ^ k) := by
          intro q hq
          have hp0 := (peelRAll_spec a rAll).2 0 (by rw [hrAll_len]; omega) q hq
          rw [hpl] at hp0
          have hcons0 : ((grpA :: restA).getD 0 (Vec16.replicate ⟨[], 0⟩)) = grpA := rfl
          rw [hcons0, Nat.add_zero] at hp0
          refine ⟨?_, ?_⟩
          · rw [headGroup_get grpA q hq, hp0.1]
            have hd0 : (((rAll.getD a (Vec16.replicate ⟨[], 0⟩)).get q).prefs.drop a).getD 0 (0, 0) =
                ((rAll.getD a (Vec16.replicate ⟨[], 0⟩)).get q).prefs.getD a (0, 0) := by
              simp only [List.getD, List.getElem?_drop, Nat.add_zero]
            rw [hd0]; exact hrAll_prefs a q a (by omega) hq (Nat.le_refl a)
          · rw [hp0.2]; exact hrAll_rev a q (by omega) hq
        have hgrpB_eq : ∀ b, a < b → b < 17 → ∀ j, j < 16 →
            (headGroup (restA.getD (b - (a + 1)) (Vec16.replicate ⟨[], 0⟩))).get j =
              (sumNat (16 * (a + 1)) (fun k => rDig b j k * BR_MASK ^ k),
               sumNat (16 * (a + 1)) (fun k => rDig b j k)) := by
          intro b hab hb17 j hj
          have hpB := (peelRAll_spec a rAll).2 (b - a) (by rw [hrAll_len]; omega) j hj
          rw [hpl] at hpB
          have hget_b : ((grpA :: restA).getD (b - a) (Vec16.replicate ⟨[], 0⟩)) =
              restA.getD (b - (a + 1)) (Vec16.replicate ⟨[], 0⟩) := by
            have h1 : b - a = (b - (a + 1)) + 1 := by omega
            rw [h1]; rfl
          rw [hget_b, show a + (b - a) = b by omega] at hpB
          rw [headGroup_get _ j hj, hpB.1]
          have hd0 : (((rAll.getD b (Vec16.replicate ⟨[], 0⟩)).get j).prefs.drop a).getD 0 (0, 0) =
              ((rAll.getD b (Vec16.replicate ⟨[], 0⟩)).get j).prefs.getD a (0, 0) := by
            simp only [List.getD, List.getElem?_drop, Nat.add_zero]
          rw [hd0]; exact hrAll_prefs b j a hb17 hj (by omega)
        let diNat : Nat := if a == 0 then 8 else 1
        have hdiag_blk := procDiagBlockLoopP_spec base (dot16 k0Num32 k0Num32 - 226) useClip
          sig20 gam20 facetPairs
          (if a == 0 then [] else filterBlockFacets (a - 1) (a - 1) facetPairs)
          a (if a == 0 then 0 else base.getQab (a - 1) (a - 1)) 0 0 (diNat * diNat) shiftNat
          (16 * (a + 1) * SR_NAT * SR_NAT) grpA (headGroup grpA) (rDig a)
          (fun i j => if h : i < 16 ∧ j < 16 then E ⟨a * 16 + i, by omega⟩ ⟨a * 16 + j, by omega⟩ else 0)
          (by omega) rfl
          (fun i k hi _ => hrDig_bound a i k (by omega) hi)
          (fun i hi => (hgrpA_eq i hi).1)
          (fun i hi => (hgrpA_eq i hi).2)
          (fun i j hi hj => by simp only [hi, hj, and_self, dite_true]; exact (hEntryDiag a i j (by omega) hi hj).symm)
          (fun i j hi hj => by simp only [hi, hj, and_self, dite_true]; exact hEsym _ _)
          (offV.get a)
        dsimp only at hdiag_blk
        let diagRes := procDiagBlockLoopP base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
          (if a == 0 then [] else filterBlockFacets (a - 1) (a - 1) facetPairs)
          a (if a == 0 then 0 else base.getQab (a - 1) (a - 1)) 0 0 (diNat * diNat) shiftNat
          (16 * (a + 1) * SR_NAT * SR_NAT)
          (Nat.pow 2 (WR_BITS * (16 * (a + 1)))) (Nat.pow 2 (WR_BITS * (3 * (16 * (a + 1)))))
          (Nat.pow 2 (WR_BITS * (16 * (a + 1) - 1)))
          grpA (headGroup grpA) 8 0 (Vec16.replicate 0) (offV.get a)
        have hB := procOuterLoopB_spec base k0Num32 useClip sig20 gam20 facetPairs nByRow a shiftNat (by omega)
          grpA restA rDig E hrDig_bound hgrpA_eq hgrpB_eq
          (fun b i j hab hb17 hi hj => hEntryOff a b i j hab hb17 hi hj)
          (a + 1) restA (nByRow.get a) diagRes.2 offV (by omega)
          (by rw [hpl] at hpa_len; simp only [List.length_cons] at hpa_len; omega)
          (by simp)
          (by simp only [show ¬ (a + 1 > a + 1) by omega, decide_false]
              have hval0 := hn_valid a (by omega)
              cases hnr : nByRow.get a with
              | nil => rfl
              | cons hd _ => rcases hd with ⟨b', pk⟩; rw [hnr] at hval0; unfold validateNRow at hval0 ⊢; exact hval0)
          (fun _ _ _ => rfl)
        dsimp only at hB
        have hdom_a := checkDiagDomVec16_spec hdom_bool
        have hoffV'_inv : ∀ b' j, a + 1 ≤ b' → b' < 17 → j < 16 →
            (offV'.get b').get j = offPrefixOf E (a + 1) b' j := by
          intro b' j hb'1 hb'17 hj
          rw [← hoffV'_eq, hB.2 b' j hb'17 hj, if_pos hb'1, hoffV b' j (by omega) hb'17 hj]
          unfold offPrefixOf; rw [sumNat_succ a]
          refine nat_add_congr rfl (sumNat_congr (fun i hi => ?_))
          simp only [hi, show a < 17 ∧ b' < 17 ∧ i < 16 ∧ j < 16 by omega, and_self, dite_true]
        intro p hp
        by_cases hpa : p.val / 16 = a
        · let i := p.val % 16
          have hi : i < 16 := Nat.mod_lt _ (by omega)
          have hp_eq : p = ⟨a * 16 + i, by omega⟩ := Fin.ext (by dsimp [i]; omega)
          have hlt_int := hdiag_blk.1 i hi _ (hdom_a i hi)
          simp only [hi, and_self, dite_true, ← hp_eq] at hlt_int
          rw [offAbs_split_272 E hEsym a (by omega) p hpa]
          have hfin_eq :
              (procOuterLoopB base k0Num32 (dot16 k0Num32 k0Num32 - 226) useClip
                sig20 gam20 facetPairs a diNat shiftNat (16 * (a + 1) * SR_NAT * SR_NAT)
                (Nat.pow 2 (WR_BITS * (16 * (a + 1))))
                (Nat.pow 2 (WR_BITS * (3 * (16 * (a + 1)))))
                (Nat.pow 2 (WR_BITS * (16 * (a + 1) - 1)))
                grpA (headGroup grpA) (a + 1) restA (nByRow.get a) diagRes.2 offV).1.get i =
              offPrefixOf E a a i +
              sumNat 16 (fun j => if hj : j < 16 then if j = i then 0 else Int.natAbs (E p ⟨a * 16 + j, by omega⟩) else 0) +
              sumNat (17 - (a + 1)) (fun d => sumNat 16 (fun j =>
                if h : a + 1 + d < 17 ∧ j < 16 then
                  Int.natAbs (E p ⟨(a + 1 + d) * 16 + j, by omega⟩)
                else 0)) := by
            rw [hB.1 i hi, hdiag_blk.2 i hi, hoffV a i (Nat.le_refl a) (by omega) hi]
            refine nat_add_congr (nat_add_congr rfl ?_) ?_
            · apply sumNat_congr; intro j hj
              by_cases hji : j = i
              · simp [hji, hj]
              · simp [hji, hi, hj, ← hp_eq]
            · apply sumNat_congr; intro d hd
              apply sumNat_congr; intro j hj
              by_cases hc : a + 1 + d < 17 ∧ j < 16 <;> simp [hc, ← hp_eq]
          rw [← hfin_eq]
          exact hlt_int
        · exact ih (a + 1) (peelRAll (a + 1) rAll) offV' (by omega) rfl hoffV'_inv hsome p (by omega)

private theorem checkOrbitCert_gam_ex (useClip : Bool) (aGamPacked : List Nat) (gam20 : Vec16 Vec16I)
    (hgam : (if useClip then matMulATA16Opt aGamPacked else some zeroMat16I) = some gam20) :
    ∃ AGam : Fin 16 → Fin 16 → Int,
      ∀ i j : Fin 16, (gam20.get i.val).getNat j.val =
        (if useClip then ataEntry AGam else fun _ _ => 0) i j := by
  cases huc : useClip
  · rw [huc] at hgam; simp only [Bool.false_eq_true, ↓reduceIte] at hgam
    injection hgam with hgz; subst hgz
    refine ⟨fun _ _ => 0, fun i j => ?_⟩
    unfold zeroMat16I; rw [vec16_get_replicate _ i.val i.isLt]
    cases j with | mk jv hjv => match jv with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _+16 => omega
  · rw [huc] at hgam; simp only [↓reduceIte] at hgam
    rcases matMulATA16Opt_spec hgam with ⟨AGam, hAGam⟩
    exact ⟨AGam, hAGam⟩

private theorem checkOrbitCert_shift_eq (n : Nat) : Int.ofNat (Nat.pow 2 n) = (2 : Int) ^ n := by
  change Int.ofNat (2 ^ n) = 2 ^ n
  induction n with
  | zero => rfl
  | succ m ih => rw [Nat.pow_succ, Int.pow_succ, ofNat_mul_eq, ih]; rfl

private theorem checkOrbitCert_hHsc_symm
    (base : BaseBlocks34) (k0Num32 : Vec16I) (useClip : Bool)
    (ASig AGam : Fin 16 → Fin 16 → Int)
    (facets : List (Vec16I × (Fin 16 → Fin 16 → Int)))
    (nByRow : Vec17 (List (Nat × Nat))) :
    let sigF := ataEntry ASig
    let gamF := if useClip then ataEntry AGam else fun _ _ => 0
    let fac20 := facets.map (fun (w, A) => (w, ataEntry A))
    let N := buildNMatrix nByRow
    let H_sc (p q : Fin 272) : Int :=
      diagScale272 p * diagScale272 q * certMatrixH35 base k0Num32 useClip sigF gamF fac20 N p q
    ∀ p q : Fin 272, H_sc p q = H_sc q p := by
  intro sigF gamF fac20 N H_sc p q
  have hN_symm : ∀ x y : Fin 272, N x y = N y x := by
    intro x y
    have hsk := buildNMatrix_skewPT nByRow
      ⟨x.val / 16, by omega⟩ ⟨y.val / 16, by omega⟩
      ⟨x.val % 16, Nat.mod_lt _ (by omega)⟩ ⟨y.val % 16, Nat.mod_lt _ (by omega)⟩
    have hx_eq : (⟨(x.val / 16) * 16 + x.val % 16, by omega⟩ : Fin 272) = x := Fin.ext (by dsimp only; omega)
    have hy_eq : (⟨(y.val / 16) * 16 + y.val % 16, by omega⟩ : Fin 272) = y := Fin.ext (by dsimp only; omega)
    dsimp only at hsk; rw [hx_eq, hy_eq] at hsk; exact hsk.1
  have hH35 := certMatrixH35_symm base k0Num32 useClip sigF gamF (ataEntry_symm ASig)
    (fun i j => by cases huc : useClip <;> simp [gamF, huc, ataEntry_symm])
    fac20 (fun f hf i j => by rw [List.mem_map] at hf; rcases hf with ⟨⟨w, A⟩, _, rfl⟩; exact ataEntry_symm A i j)
    N hN_symm p q
  dsimp only [H_sc]; rw [hH35, Int.mul_comm (diagScale272 p) (diagScale272 q)]

private theorem checkOrbitCert_hEsym
    (H_sc R : Fin 272 → Fin 272 → Int) (shiftInt : Int)
    (hHsc : ∀ p q : Fin 272, H_sc p q = H_sc q p) :
    ∀ p q : Fin 272,
      H_sc p q - (List.finRange 272).foldl (fun acc k => acc + R k p * R k q) 0 * shiftInt =
      H_sc q p - (List.finRange 272).foldl (fun acc k => acc + R k q * R k p) 0 * shiftInt := by
  intro p q; rw [hHsc p q]
  have hfg : ∀ (l : List (Fin 272)) (init : Int),
      l.foldl (fun acc k => acc + R k p * R k q) init =
      l.foldl (fun acc k => acc + R k q * R k p) init := by
    intro l; induction l with
    | nil => intro _; rfl
    | cons x tl iht => intro init; simp only [List.foldl_cons, Int.mul_comm (R x p) (R x q)]; exact iht _
  rw [hfg (List.finRange 272) 0]

private theorem checkOrbitCert_entryDiag
    (base : BaseBlocks34) (k0Num32 : Vec16I) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (ASig AGam : Fin 16 → Fin 16 → Int)
    (facetPairs : List (Vec16I × Vec16 Vec16I))
    (facets : List (Vec16I × (Fin 16 → Fin 16 → Int)))
    (nByRow : Vec17 (List (Nat × Nat))) (bRBits : Nat)
    (rDig : Nat → Nat → Nat → Nat)
    (hASig : ∀ i j : Fin 16, (sig20.get i.val).getNat j.val = ataEntry ASig i j)
    (hAGam : ∀ i j : Fin 16, (gam20.get i.val).getNat j.val = (if useClip then ataEntry AGam else fun _ _ => 0) i j)
    (hflen : facetPairs.length = facets.length)
    (hfget : ∀ k, k < facets.length →
      let fp := facetPairs.getD k (zeroVec16I, zeroMat16I)
      let ff := facets.getD k (zeroVec16I, fun _ _ => 0)
      fp.1 = ff.1 ∧ ∀ i j : Fin 16, (fp.2.get i.val).getNat j.val = ataEntry ff.2 i j)
    (hupper : ∀ b q, b < 17 → q < 16 → ∀ k, 16 * b + q < k → rDig b q k = SR_NAT)
    (a i j : Nat) (ha : a < 17) (hi : i < 16) (hj : j < 16) :
    let N := buildNMatrix nByRow
    let R : Fin 272 → Fin 272 → Int :=
      fun k col => Int.ofNat (rDig (col.val / 16) (col.val % 16) k.val) - Int.ofNat SR_NAT
    let sigF := ataEntry ASig
    let gamF := if useClip then ataEntry AGam else fun _ _ => 0
    let fac20 := facets.map (fun (w, A) => (w, ataEntry A))
    let H_sc (p q : Fin 272) : Int :=
      diagScale272 p * diagScale272 q * certMatrixH35 base k0Num32 useClip sigF gamF fac20 N p q
    let diNat : Nat := if a == 0 then 8 else 1
    Int.ofNat (diNat * diNat) *
      evalBlockH35NoN base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
        (if a == 0 then [] else filterBlockFacets (a - 1) (a - 1) facetPairs)
        a a (if a == 0 then 0 else base.getQab (a - 1) (a - 1)) 0 0 i j -
    (Int.ofNat (sumNat (16 * (a + 1)) (fun k => rDig a i k * rDig a j k) + 16 * (a + 1) * SR_NAT * SR_NAT) -
      Int.ofNat (SR_NAT * (sumNat (16 * (a + 1)) (fun k => rDig a i k) + sumNat (16 * (a + 1)) (fun k => rDig a j k)))) *
      Int.ofNat (Nat.pow 2 (35 - 2 * bRBits)) =
    H_sc ⟨a * 16 + i, by omega⟩ ⟨a * 16 + j, by omega⟩ -
      (List.finRange 272).foldl (fun acc k => acc + R k ⟨a * 16 + i, by omega⟩ * R k ⟨a * 16 + j, by omega⟩) 0 *
        ((2 : Int) ^ (35 - 2 * bRBits)) := by
  intro N R sigF gamF fac20 H_sc diNat
  have hfac_match : ∀ k, k < fac20.length →
      let fp := facetPairs.getD k (zeroVec16I, zeroMat16I)
      let ff := fac20.getD k (zeroVec16I, fun _ _ => 0)
      fp.1 = ff.1 ∧ ∀ x y : Fin 16, (fp.2.get x.val).getNat y.val = ff.2 x y := by
    intro k hk; simp only [fac20, List.length_map] at hk
    have hfk := hfget k hk
    have hmap : fac20.getD k (zeroVec16I, fun _ _ => 0) =
        let ff := facets.getD k (zeroVec16I, fun _ _ => 0)
        (ff.1, ataEntry ff.2) := by
      dsimp only [fac20]; simp only [List.getD, List.getElem?_map]
      cases hge : facets[k]? with
      | none => have := List.getElem?_eq_none_iff.mp hge; omega
      | some v => rfl
    rw [hmap]; exact hfk
  have hev := evalBlockH35NoN_eq_certMatrixH35 base k0Num32 useClip
    sig20 gam20 sigF gamF hASig hAGam facetPairs fac20 (by simp [fac20, hflen]) hfac_match
    a a ha ha (Nat.le_refl a) ⟨i, hi⟩ ⟨j, hj⟩
  dsimp only at hev
  have hza : (a == 0 && a != 0) = false := by cases ha0 : (a == 0) <;> simp [bne, ha0]
  simp only [hza, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hev
  have hN0 : N ⟨a * 16 + i, by omega⟩ ⟨a * 16 + j, by omega⟩ = 0 := by
    dsimp only [N]; unfold buildNMatrix
    have h1 : (a * 16 + i) / 16 = a := by omega
    have h2 : (a * 16 + j) / 16 = a := by omega
    simp [h1, h2]
  have hH35_eq : certMatrixH35 base k0Num32 useClip sigF gamF fac20 N
      ⟨a * 16 + i, by omega⟩ ⟨a * 16 + j, by omega⟩ =
    certMatrixH35 base k0Num32 useClip sigF gamF fac20 (fun _ _ => 0)
      ⟨a * 16 + i, by omega⟩ ⟨a * 16 + j, by omega⟩ := by
    unfold certMatrixH35; dsimp only; rw [hN0, Int.add_zero]
  have hdi : ∀ x : Fin 16, diagScale272 ⟨a * 16 + x.val, by omega⟩ = Int.ofNat diNat := by
    intro x; unfold diagScale272; dsimp only [diNat]
    by_cases ha0 : a = 0
    · subst ha0; simp [x.isLt]
    · have haf : (a == 0) = false := beq_false_of_ne ha0
      have hge : ¬ (a * 16 + x.val < 16) := by omega
      simp [haf, hge]
  dsimp only [H_sc]
  rw [hH35_eq, ← hev, hdi ⟨i, hi⟩, hdi ⟨j, hj⟩, ← ofNat_mul_eq,
      rtr_trunc_eq rDig hupper a a i j ha ha (Nat.le_refl a) hi hj, checkOrbitCert_shift_eq]

private theorem checkOrbitCert_entryOff
    (base : BaseBlocks34) (k0Num32 : Vec16I) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (ASig AGam : Fin 16 → Fin 16 → Int)
    (facetPairs : List (Vec16I × Vec16 Vec16I))
    (facets : List (Vec16I × (Fin 16 → Fin 16 → Int)))
    (nByRow : Vec17 (List (Nat × Nat))) (bRBits : Nat)
    (rDig : Nat → Nat → Nat → Nat)
    (hASig : ∀ i j : Fin 16, (sig20.get i.val).getNat j.val = ataEntry ASig i j)
    (hAGam : ∀ i j : Fin 16, (gam20.get i.val).getNat j.val = (if useClip then ataEntry AGam else fun _ _ => 0) i j)
    (hflen : facetPairs.length = facets.length)
    (hfget : ∀ k, k < facets.length →
      let fp := facetPairs.getD k (zeroVec16I, zeroMat16I)
      let ff := facets.getD k (zeroVec16I, fun _ _ => 0)
      fp.1 = ff.1 ∧ ∀ i j : Fin 16, (fp.2.get i.val).getNat j.val = ataEntry ff.2 i j)
    (hupper : ∀ b q, b < 17 → q < 16 → ∀ k, 16 * b + q < k → rDig b q k = SR_NAT)
    (a b i j : Nat) (hab : a < b) (hb : b < 17) (hi : i < 16) (hj : j < 16) :
    let N := buildNMatrix nByRow
    let R : Fin 272 → Fin 272 → Int :=
      fun k col => Int.ofNat (rDig (col.val / 16) (col.val % 16) k.val) - Int.ofNat SR_NAT
    let sigF := ataEntry ASig
    let gamF := if useClip then ataEntry AGam else fun _ _ => 0
    let fac20 := facets.map (fun (w, A) => (w, ataEntry A))
    let H_sc (p q : Fin 272) : Int :=
      diagScale272 p * diagScale272 q * certMatrixH35 base k0Num32 useClip sigF gamF fac20 N p q
    let diNat : Nat := if a == 0 then 8 else 1
    Int.ofNat diNat *
      (evalBlockH35NoN base (dot16 k0Num32 k0Num32 - 226) useClip sig20 gam20 facetPairs
        (if a == 0 then [] else filterBlockFacets (a - 1) (b - 1) facetPairs)
        a b (if a == 0 then 0 else base.getQab (a - 1) (b - 1))
        (if a == 0 then base.gSh.getNat (b - 1) else 0)
        (if a == 0 then (if useClip then k0Num32.getNat (b - 1) * 1024 else 0) else 0) i j +
      N ⟨a * 16 + i, by omega⟩ ⟨b * 16 + j, by omega⟩) -
    (Int.ofNat (sumNat (16 * (a + 1)) (fun k => rDig a i k * rDig b j k) + 16 * (a + 1) * SR_NAT * SR_NAT) -
      Int.ofNat (SR_NAT * (sumNat (16 * (a + 1)) (fun k => rDig a i k) + sumNat (16 * (a + 1)) (fun k => rDig b j k)))) *
      Int.ofNat (Nat.pow 2 (35 - 2 * bRBits)) =
    H_sc ⟨a * 16 + i, by omega⟩ ⟨b * 16 + j, by omega⟩ -
      (List.finRange 272).foldl (fun acc k => acc + R k ⟨a * 16 + i, by omega⟩ * R k ⟨b * 16 + j, by omega⟩) 0 *
        ((2 : Int) ^ (35 - 2 * bRBits)) := by
  intro N R sigF gamF fac20 H_sc diNat
  have hfac_match : ∀ k, k < fac20.length →
      let fp := facetPairs.getD k (zeroVec16I, zeroMat16I)
      let ff := fac20.getD k (zeroVec16I, fun _ _ => 0)
      fp.1 = ff.1 ∧ ∀ x y : Fin 16, (fp.2.get x.val).getNat y.val = ff.2 x y := by
    intro k hk; simp only [fac20, List.length_map] at hk
    have hfk := hfget k hk
    have hmap : fac20.getD k (zeroVec16I, fun _ _ => 0) =
        let ff := facets.getD k (zeroVec16I, fun _ _ => 0)
        (ff.1, ataEntry ff.2) := by
      dsimp only [fac20]; simp only [List.getD, List.getElem?_map]
      cases hge : facets[k]? with
      | none => have := List.getElem?_eq_none_iff.mp hge; omega
      | some v => rfl
    rw [hmap]; exact hfk
  have hev := evalBlockH35NoN_eq_certMatrixH35 base k0Num32 useClip
    sig20 gam20 sigF gamF hASig hAGam facetPairs fac20 (by simp [fac20, hflen]) hfac_match
    a b (by omega) hb (by omega) ⟨i, hi⟩ ⟨j, hj⟩
  dsimp only at hev
  have hbn : (b != 0) = true := by have hbf : (b == 0) = false := beq_false_of_ne (by omega); simp [bne, hbf]
  simp only [hbn, Bool.and_true] at hev
  have hka_eq : (if a == 0 then if useClip then k0Num32.getNat (b - 1) * 1024 else 0 else 0) =
      (if a == 0 && useClip then k0Num32.getNat (b - 1) * 1024 else 0) := by
    cases (a == 0) <;> cases useClip <;> rfl
  have hdiA : diagScale272 ⟨a * 16 + i, by omega⟩ = Int.ofNat diNat := by
    unfold diagScale272; dsimp only [diNat]
    by_cases ha0 : a = 0
    · subst ha0; simp [hi]
    · have haf : (a == 0) = false := beq_false_of_ne ha0
      have hge : ¬ (a * 16 + i < 16) := by omega
      simp [haf, hge]
  have hdiB : diagScale272 ⟨b * 16 + j, by omega⟩ = 1 := by
    unfold diagScale272; dsimp only; rw [if_neg (by omega)]
  dsimp only [H_sc]
  rw [hka_eq, hev, hdiA, hdiB, Int.mul_one,
      rtr_trunc_eq rDig hupper a b i j (by omega) hb (by omega) hi hj, checkOrbitCert_shift_eq]
  unfold certMatrixH35; dsimp only; rw [Int.add_zero]

theorem checkOrbitCertFWHT_spec {cert : OrbitCert} (h : checkOrbitCertFWHT cert = true) :
    ∃ (base : BaseBlocks34)
      (ASig AGam : Fin 16 → Fin 16 → Int)
      (facets : List (Vec16I × (Fin 16 → Fin 16 → Int)))
      (N R : Fin 272 → Fin 272 → Int),
      assembleBaseBlocks34FWHT cert.k0Num32 = some base ∧
      checkK0InL5 cert.k0Num32 = true ∧
      2 * cert.bRBits ≤ 35 ∧
      (∀ f ∈ facets, isInBW16 f.1 = true ∧ dot16 f.1 f.1 = 8) ∧
      (∀ (a b : Fin 17) (i j : Fin 16),
        let r1 : Fin 272 := ⟨a.val * 16 + i.val, by omega⟩
        let c1 : Fin 272 := ⟨b.val * 16 + j.val, by omega⟩
        let r2 : Fin 272 := ⟨a.val * 16 + j.val, by omega⟩
        let c2 : Fin 272 := ⟨b.val * 16 + i.val, by omega⟩
        N r1 c1 = N c1 r1 ∧ N r1 c1 = -N r2 c2) ∧
      let sig20 := ataEntry ASig
      let gam20 := if cert.useClip then ataEntry AGam else fun _ _ => 0
      let fac20 := facets.map (fun (w, A) => (w, ataEntry A))
      let H_sc (p q : Fin 272) : Int :=
        diagScale272 p * diagScale272 q * certMatrixH35 base cert.k0Num32 cert.useClip sig20 gam20 fac20 N p q
      (∀ p q : Fin 272, H_sc p q = H_sc q p) ∧
      (∀ i : Fin 272,
        let shift : Int := 2 ^ (35 - 2 * cert.bRBits)
        let E (p q : Fin 272) : Int :=
          H_sc p q - (List.finRange 272).foldl (fun acc k => acc + R k p * R k q) 0 * shift
        let offAbs : Int :=
          (List.finRange 272).foldl (fun acc j => if j == i then acc else acc + Int.natAbs (E i j)) 0
        offAbs < E i i) := by
  rcases checkOrbitCertFWHT_unpack h with
    ⟨base, sig20, gam20, facetPairs, nByRow, rAll, hbase, hk0L5, hbR, hsig, hgam, hfac, hn, hr, h⟩
  rcases matMulATA16Opt_spec hsig with ⟨ASig, hASig⟩
  rcases checkOrbitCert_gam_ex cert.useClip cert.aGamPacked gam20 hgam with ⟨AGam, hAGam⟩
  rcases buildFacetPairs_spec hfac with ⟨facets, hfacets_ok, hflen, hfget⟩
  have hn_valid := groupNBlocks_spec hn
  have hrAll_spec := packAllRCols_spec hr
  let N := buildNMatrix nByRow
  let rDig (b q k : Nat) : Nat := rColDigit b q ((cert.rColsChunks.get b).get q) k
  let R : Fin 272 → Fin 272 → Int :=
    fun k j => Int.ofNat (rDig (j.val / 16) (j.val % 16) k.val) - Int.ofNat SR_NAT
  let sigF := ataEntry ASig
  let gamF := if cert.useClip then ataEntry AGam else fun _ _ => 0
  let fac20 := facets.map (fun (w, A) => (w, ataEntry A))
  let H_sc (p q : Fin 272) : Int :=
    diagScale272 p * diagScale272 q * certMatrixH35 base cert.k0Num32 cert.useClip sigF gamF fac20 N p q
  let E (p q : Fin 272) : Int :=
    H_sc p q - (List.finRange 272).foldl (fun acc k => acc + R k p * R k q) 0 * ((2 : Int) ^ (35 - 2 * cert.bRBits))
  have hHsc_symm := checkOrbitCert_hHsc_symm base cert.k0Num32 cert.useClip ASig AGam facets nByRow
  have hEsym := checkOrbitCert_hEsym H_sc R ((2 : Int) ^ (35 - 2 * cert.bRBits)) hHsc_symm
  refine ⟨base, ASig, AGam, facets, N, R, hbase, hk0L5, hbR, hfacets_ok,
    buildNMatrix_skewPT nByRow, hHsc_symm, fun p => ?_⟩
  exact procOuterRows_spec base cert.k0Num32 cert.useClip sig20 gam20 facetPairs nByRow rAll
    (Nat.pow 2 (35 - 2 * cert.bRBits)) rDig E hEsym hn_valid hrAll_spec.1
    (fun b q k hb hq => Nat.le_of_lt ((hrAll_spec.2 b q hb hq).1 k))
    (fun b q a hb hq hab => (hrAll_spec.2 b q hb hq).2.2.2.1 a hab)
    (fun b q hb hq => (hrAll_spec.2 b q hb hq).2.2.2.2)
    (checkOrbitCert_entryDiag base cert.k0Num32 cert.useClip sig20 gam20 ASig AGam facetPairs facets nByRow cert.bRBits rDig
      hASig hAGam hflen hfget (fun b q hb hq k hk => (hrAll_spec.2 b q hb hq).2.1 k hk))
    (checkOrbitCert_entryOff base cert.k0Num32 cert.useClip sig20 gam20 ASig AGam facetPairs facets nByRow cert.bRBits rDig
      hASig hAGam hflen hfget (fun b q hb hq k hk => (hrAll_spec.2 b q hb hq).2.1 k hk))
    17 0 rAll (Vec17.replicate (Vec16.replicate 0)) rfl rfl
    (fun b j _ hb17 hj => by rw [vec17_get_replicate _ b hb17, vec16_get_replicate _ j hj]; rfl)
    h p (Nat.zero_le _)

/-! #### 10.7 `assembleBaseBlocks34FWHT_spec`: Pure-`Init` Soundness of 30-Support SWAR FWHT Assembly -/

/-! ##### 10.7.1 `sh56` Powers, `P2Repr`, `SWAR16Repr`, `dotKronCancel_spec`, & List-Fold Algebra -/

private theorem sh56_pows :
    sh56_0 = sh56_1 ^ 0 ∧ sh56_1 = sh56_1 ^ 1 ∧ sh56_2 = sh56_1 ^ 2 ∧ sh56_3 = sh56_1 ^ 3 ∧
    sh56_4 = sh56_1 ^ 4 ∧ sh56_5 = sh56_1 ^ 5 ∧ sh56_6 = sh56_1 ^ 6 ∧ sh56_7 = sh56_1 ^ 7 ∧
    sh56_8 = sh56_1 ^ 8 ∧ sh56_9 = sh56_1 ^ 9 ∧ sh56_10 = sh56_1 ^ 10 ∧ sh56_11 = sh56_1 ^ 11 ∧
    sh56_12 = sh56_1 ^ 12 ∧ sh56_13 = sh56_1 ^ 13 ∧ sh56_14 = sh56_1 ^ 14 ∧ sh56_15 = sh56_1 ^ 15 := by
  decide +kernel

private theorem sh56_eq (r : Nat) (hr : r < 16) : sh56 r = sh56_1 ^ r := by
  revert r hr; decide +kernel

private theorem lane56_eq (r : Nat) (hr : r < 8) : lane56 r = sh56_1 ^ r := by
  revert r hr; decide +kernel

private theorem vec8_get_replicate {α : Type} (v : α) (i : Nat) (hi : i < 8) :
    (Vec8.replicate v).get i = v := by
  match i with
  | 0|1|2|3|4|5|6|7 => rfl
  | _ + 8 => omega

private def intPos : Int → Nat
  | Int.ofNat k => k
  | Int.negSucc _ => 0

private def intNeg : Int → Nat
  | Int.ofNat _ => 0
  | Int.negSucc k => k + 1

private theorem intPos_sub_intNeg (v : Int) : Int.ofNat (intPos v) - Int.ofNat (intNeg v) = v := by
  cases v with
  | ofNat k => simp [intPos, intNeg]
  | negSucc k => simp [intPos, intNeg]; omega

private theorem intPos_add_intNeg (v : Int) : intPos v + intNeg v = Int.natAbs v := by
  cases v with
  | ofNat k => simp [intPos, intNeg]
  | negSucc k => simp [intPos, intNeg]

private theorem intPos_le_natAbs (v : Int) : intPos v ≤ Int.natAbs v := by
  have := intPos_add_intNeg v; omega

private theorem intNeg_le_natAbs (v : Int) : intNeg v ≤ Int.natAbs v := by
  have := intPos_add_intNeg v; omega

private theorem swar16Add_eq (pn : SWAR16) (r : Nat) (v : Int) :
    swar16Add pn r v = (pn.1 + intPos v * sh56 r, pn.2 + intNeg v * sh56 r) := by
  rcases pn with ⟨p, n⟩
  cases v with
  | ofNat k =>
    cases k with
    | zero => unfold swar16Add intPos intNeg; dsimp only; simp only [Nat.zero_mul, Nat.add_zero]
    | succ k' => unfold swar16Add intPos intNeg; dsimp only; simp only [Nat.zero_mul, Nat.add_zero]
  | negSucc k => unfold swar16Add intPos intNeg; dsimp only; simp only [Nat.zero_mul, Nat.add_zero]

private def P2Repr (B : Nat) (x : P2) (f : Nat → Int) : Prop :=
  ∃ p n : Nat → Nat,
    sumNat 8 (fun r => p r + n r) ≤ B ∧
    (∀ r, r < 8 → Int.ofNat (p r) - Int.ofNat (n r) = f r) ∧
    x.p = sumNat 8 (fun r => p r * sh56_1 ^ r) ∧
    x.n = sumNat 8 (fun r => n r * sh56_1 ^ r)

private def P2RevRepr (B : Nat) (wRev : P2) (w : Nat → Int) : Prop :=
  ∃ wp wn : Nat → Nat,
    (∀ r, r < 8 → wp r + wn r ≤ B ∧ Int.ofNat (wp r) - Int.ofNat (wn r) = w r) ∧
    wRev.p = sumNat 8 (fun k => wp (7 - k) * sh56_1 ^ k) ∧
    wRev.n = sumNat 8 (fun k => wn (7 - k) * sh56_1 ^ k)

private def SWAR16Repr (B : Nat) (x : SWAR16) (f : Nat → Int) : Prop :=
  ∃ p n : Nat → Nat,
    (∀ r, r < 16 → p r ≤ B ∧ n r ≤ B ∧ Int.ofNat (p r) - Int.ofNat (n r) = f r) ∧
    x.1 = sumNat 16 (fun r => p r * sh56_1 ^ r) ∧
    x.2 = sumNat 16 (fun r => n r * sh56_1 ^ r)

private theorem P2Repr_congr {B : Nat} {x : P2} {f g : Nat → Int}
    (h : ∀ r, r < 8 → f r = g r) (hx : P2Repr B x f) : P2Repr B x g := by
  rcases hx with ⟨p, n, hB, hfn, hp, hn⟩
  exact ⟨p, n, hB, fun r hr => (hfn r hr).trans (h r hr), hp, hn⟩

private theorem P2Repr_mono {B1 B2 : Nat} {x : P2} {f : Nat → Int}
    (hle : B1 ≤ B2) (hx : P2Repr B1 x f) : P2Repr B2 x f := by
  rcases hx with ⟨p, n, hB, hfn, hp, hn⟩
  exact ⟨p, n, Nat.le_trans hB hle, hfn, hp, hn⟩

private theorem P2Repr_lane (r0 : Nat) (hr0 : r0 < 8) :
    P2Repr 1 ⟨lane56 r0, 0⟩ (fun r => if r = r0 then 1 else 0) := by
  refine ⟨fun r => if r = r0 then 1 else 0, fun _ => 0, ?_, ?_, ?_, ?_⟩
  · rw [sumNat_congr (fun r _ => Nat.add_zero _), sumNat_single 8 r0 1 hr0]; exact Nat.le_refl 1
  · intro r _; by_cases h : r = r0 <;> simp [h]
  · dsimp only; rw [lane56_eq r0 hr0]
    have hcon : ∀ r, r < 8 → (if r = r0 then 1 else 0) * sh56_1 ^ r = if r = r0 then sh56_1 ^ r0 else 0 := by
      intro r _; by_cases h : r = r0
      · subst h; simp
      · simp [h]
    rw [sumNat_congr hcon, sumNat_single 8 r0 (sh56_1 ^ r0) hr0]
  · dsimp only; rw [sumNat_congr (fun r _ => Nat.zero_mul _), sumNat_zero]

private theorem P2Repr_add {B1 B2 : Nat} {a b : P2} {fa fb : Nat → Int}
    (ha : P2Repr B1 a fa) (hb : P2Repr B2 b fb) :
    P2Repr (B1 + B2) ⟨a.p + b.p, a.n + b.n⟩ (fun r => fa r + fb r) := by
  rcases ha with ⟨pa, na, hBa, hfa, hpa, hna⟩
  rcases hb with ⟨pb, nb, hBb, hfb, hpb, hnb⟩
  refine ⟨fun r => pa r + pb r, fun r => na r + nb r, ?_, ?_, ?_, ?_⟩
  · rw [sumNat_congr (fun r _ => show (pa r + pb r) + (na r + nb r) = (pa r + na r) + (pb r + nb r) by omega),
        sumNat_add]
    exact Nat.add_le_add hBa hBb
  · intro r hr
    have h1 := hfa r hr; have h2 := hfb r hr
    simp only [ofNat_add_eq]; omega
  · dsimp only; rw [hpa, hpb, ← sumNat_add]
    apply sumNat_congr; intro r _; rw [Nat.add_mul]
  · dsimp only; rw [hna, hnb, ← sumNat_add]
    apply sumNat_congr; intro r _; rw [Nat.add_mul]

private theorem P2Repr_sub {B1 B2 : Nat} {a b : P2} {fa fb : Nat → Int}
    (ha : P2Repr B1 a fa) (hb : P2Repr B2 b fb) :
    P2Repr (B1 + B2) ⟨a.p + b.n, a.n + b.p⟩ (fun r => fa r - fb r) := by
  rcases ha with ⟨pa, na, hBa, hfa, hpa, hna⟩
  rcases hb with ⟨pb, nb, hBb, hfb, hpb, hnb⟩
  refine ⟨fun r => pa r + nb r, fun r => na r + pb r, ?_, ?_, ?_, ?_⟩
  · rw [sumNat_congr (fun r _ => show (pa r + nb r) + (na r + pb r) = (pa r + na r) + (pb r + nb r) by omega),
        sumNat_add]
    exact Nat.add_le_add hBa hBb
  · intro r hr
    have h1 := hfa r hr; have h2 := hfb r hr
    simp only [ofNat_add_eq]; omega
  · dsimp only; rw [hpa, hnb, ← sumNat_add]
    apply sumNat_congr; intro r _; rw [Nat.add_mul]
  · dsimp only; rw [hna, hpb, ← sumNat_add]
    apply sumNat_congr; intro r _; rw [Nat.add_mul]

private theorem P2Repr_neg {B : Nat} {a : P2} {fa : Nat → Int}
    (ha : P2Repr B a fa) : P2Repr B (negP2 a) (fun r => -fa r) := by
  rcases ha with ⟨pa, na, hBa, hfa, hpa, hna⟩
  refine ⟨na, pa, ?_, ?_, hna, hpa⟩
  · rw [sumNat_congr (fun r _ => Nat.add_comm (na r) (pa r))]; exact hBa
  · intro r hr; dsimp only; have h1 := hfa r hr; rw [← h1]; omega

private theorem packW8Rev_spec (w : Vec8 Int) (B : Nat) (hB : ∀ r, r < 8 → Int.natAbs (w.get r) ≤ B) :
    P2RevRepr B (packW8Rev w) (fun r => w.get r) := by
  have hstep : ∀ (acc : P2) (v : Int) (sh : Nat),
      (match v with | Int.ofNat 0 => acc | Int.ofNat k => ⟨acc.p + k * sh, acc.n⟩ | Int.negSucc k => ⟨acc.p, acc.n + (k + 1) * sh⟩) =
      ⟨acc.p + intPos v * sh, acc.n + intNeg v * sh⟩ := by
    intro acc v sh
    cases v with
    | ofNat k =>
      cases k with
      | zero => unfold intPos intNeg; dsimp only; simp only [Nat.zero_mul, Nat.add_zero]
      | succ k' => unfold intPos intNeg; dsimp only; simp only [Nat.zero_mul, Nat.add_zero]
    | negSucc k => unfold intPos intNeg; dsimp only; simp only [Nat.zero_mul, Nat.add_zero]
  have hsum8 : ∀ f : Nat → Nat, sumNat 8 f =
      f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 := fun _ => by
    simp only [sumNat, Nat.zero_add]
  refine ⟨fun r => intPos (w.get r), fun r => intNeg (w.get r), ?_, ?_, ?_⟩
  · intro r hr
    exact ⟨by rw [intPos_add_intNeg]; exact hB r hr, intPos_sub_intNeg (w.get r)⟩
  · unfold packW8Rev
    simp only [hstep]
    have hp := sh56_pows
    rw [hsum8]
    simp only [Vec8.get, show 7 - 0 = 7 from rfl, show 7 - 1 = 6 from rfl, show 7 - 2 = 5 from rfl,
      show 7 - 3 = 4 from rfl, show 7 - 4 = 3 from rfl, show 7 - 5 = 2 from rfl,
      show 7 - 6 = 1 from rfl, show 7 - 7 = 0 from rfl]
    rw [hp.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2.1, hp.2.2.2.2.2.1, hp.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.1, Nat.pow_one]
    omega
  · unfold packW8Rev
    simp only [hstep]
    have hp := sh56_pows
    rw [hsum8]
    simp only [Vec8.get, show 7 - 0 = 7 from rfl, show 7 - 1 = 6 from rfl, show 7 - 2 = 5 from rfl,
      show 7 - 3 = 4 from rfl, show 7 - 4 = 3 from rfl, show 7 - 5 = 2 from rfl,
      show 7 - 6 = 1 from rfl, show 7 - 7 = 0 from rfl]
    rw [hp.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2.1, hp.2.2.2.2.2.1, hp.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.1, Nat.pow_one]
    omega

private theorem dotKronCancel_spec {Bx Bw : Nat} {x wRev : P2} {f w : Nat → Int}
    (hx : P2Repr Bx x f) (hw : P2RevRepr Bw wRev w) (hcarry : Bx * Bw < sh56_1) :
    let res := dotKronCancel x wRev
    res.p ≤ Bx * Bw ∧ res.n ≤ Bx * Bw ∧
    Int.ofNat res.p - Int.ofNat res.n = sumInt 8 (fun r => f r * w r) := by
  rcases hx with ⟨p, n, hBx, hf, hxp, hxn⟩
  rcases hw with ⟨wp, wn, hBw, hwp, hwn⟩
  have hsh7 : sh56_7 = sh56_1 ^ 7 := sh56_pows.2.2.2.2.2.2.2.1
  have hsh_pos : 0 < sh56_1 := by decide +kernel
  have hwp_le : ∀ r, r < 8 → wp r ≤ Bw := fun r hr => by have := (hBw r hr).1; omega
  have hwn_le : ∀ r, r < 8 → wn r ≤ Bw := fun r hr => by have := (hBw r hr).1; omega
  have hconv_pair : ∀ (a1 a2 b1 b2 : Nat → Nat),
      (∀ r, r < 8 → b1 r ≤ Bw ∧ b2 r ≤ Bw) →
      (∀ k, k < 16 → convNat 8 8 a1 (fun t => b1 (7 - t)) k + convNat 8 8 a2 (fun t => b2 (7 - t)) k ≤
        sumNat 8 (fun i => a1 i + a2 i) * Bw) := by
    intro a1 a2 b1 b2 hb k _
    unfold convNat
    rw [← sumNat_add, ← sumNat_mul_right]
    apply sumNat_le; intro i hi
    by_cases hc : i ≤ k ∧ k - i < 8
    · rw [if_pos hc, if_pos hc, Nat.add_mul]
      have hb_ok := hb (7 - (k - i)) (by omega)
      exact Nat.add_le_add (Nat.mul_le_mul_left (a1 i) hb_ok.1) (Nat.mul_le_mul_left (a2 i) hb_ok.2)
    · rw [if_neg hc, if_neg hc]; exact Nat.zero_le _
  have hconv7 : ∀ (a b : Nat → Nat),
      convNat 8 8 a (fun t => b (7 - t)) 7 = sumNat 8 (fun r => a r * b r) := by
    intro a b; unfold convNat
    apply sumNat_congr; intro r hr
    have hc : r ≤ 7 ∧ 7 - r < 8 := by omega
    rw [if_pos hc]; dsimp only; rw [show 7 - (7 - r) = r by omega]
  have hpos_val : (dotKronCancel x wRev).p = sumNat 8 (fun r => p r * wp r) + sumNat 8 (fun r => n r * wn r) := by
    unfold dotKronCancel; dsimp only
    rw [hxp, hxn, hwp, hwn, polyMul_eq_conv, polyMul_eq_conv, ← sumNat_add]
    rw [sumNat_congr (fun k _ => (Nat.add_mul _ _ _).symm), hsh7]
    have hlt : ∀ k, k < 16 →
        convNat 8 8 p (fun t => wp (7 - t)) k + convNat 8 8 n (fun t => wn (7 - t)) k < sh56_1 := fun k hk =>
      Nat.lt_of_le_of_lt
        (Nat.le_trans (hconv_pair p n wp wn (fun r hr => ⟨hwp_le r hr, hwn_le r hr⟩) k hk)
          (Nat.mul_le_mul_right Bw hBx))
        hcarry
    rw [sumNat_baseB_extract sh56_1 hsh_pos 16 _ hlt 7 (by omega), hconv7, hconv7]
  have hneg_val : (dotKronCancel x wRev).n = sumNat 8 (fun r => p r * wn r) + sumNat 8 (fun r => n r * wp r) := by
    unfold dotKronCancel; dsimp only
    rw [hxp, hxn, hwp, hwn, polyMul_eq_conv, polyMul_eq_conv, ← sumNat_add]
    rw [sumNat_congr (fun k _ => (Nat.add_mul _ _ _).symm), hsh7]
    have hlt : ∀ k, k < 16 →
        convNat 8 8 p (fun t => wn (7 - t)) k + convNat 8 8 n (fun t => wp (7 - t)) k < sh56_1 := fun k hk =>
      Nat.lt_of_le_of_lt
        (Nat.le_trans (hconv_pair p n wn wp (fun r hr => ⟨hwn_le r hr, hwp_le r hr⟩) k hk)
          (Nat.mul_le_mul_right Bw hBx))
        hcarry
    rw [sumNat_baseB_extract sh56_1 hsh_pos 16 _ hlt 7 (by omega), hconv7, hconv7]
  refine ⟨?_, ?_, ?_⟩
  · rw [hpos_val, ← hconv7 p wp, ← hconv7 n wn]
    exact Nat.le_trans (hconv_pair p n wp wn (fun r hr => ⟨hwp_le r hr, hwn_le r hr⟩) 7 (by omega))
      (Nat.mul_le_mul_right Bw hBx)
  · rw [hneg_val, ← hconv7 p wn, ← hconv7 n wp]
    exact Nat.le_trans (hconv_pair p n wn wp (fun r hr => ⟨hwn_le r hr, hwp_le r hr⟩) 7 (by omega))
      (Nat.mul_le_mul_right Bw hBx)
  · rw [hpos_val, hneg_val, ofNat_add_eq, ofNat_add_eq,
        sumInt_ofNat, sumInt_ofNat, sumInt_ofNat, sumInt_ofNat,
        ← sumInt_add, ← sumInt_add, ← sumInt_sub]
    apply sumInt_congr; intro r hr
    rw [← hf r hr, ← (hBw r hr).2]
    simp only [ofNat_mul_eq]
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega

private theorem SWAR16Repr_congr {B : Nat} {x : SWAR16} {f g : Nat → Int}
    (h : ∀ r, r < 16 → f r = g r) (hx : SWAR16Repr B x f) : SWAR16Repr B x g := by
  rcases hx with ⟨p, n, hB, hp, hn⟩
  exact ⟨p, n, fun r hr => ⟨(hB r hr).1, (hB r hr).2.1, (hB r hr).2.2.trans (h r hr)⟩, hp, hn⟩

private theorem SWAR16Repr_mono {B1 B2 : Nat} {x : SWAR16} {f : Nat → Int}
    (hle : B1 ≤ B2) (hx : SWAR16Repr B1 x f) : SWAR16Repr B2 x f := by
  rcases hx with ⟨p, n, hB, hp, hn⟩
  exact ⟨p, n, fun r hr => ⟨Nat.le_trans (hB r hr).1 hle, Nat.le_trans (hB r hr).2.1 hle, (hB r hr).2.2⟩, hp, hn⟩

private theorem SWAR16Repr_zero : SWAR16Repr 0 swar16Zero (fun _ => 0) := by
  refine ⟨fun _ => 0, fun _ => 0, fun _ _ => ⟨Nat.le_refl 0, Nat.le_refl 0, rfl⟩, ?_, ?_⟩
  · dsimp only [swar16Zero]; rw [sumNat_congr (fun _ _ => Nat.zero_mul _), sumNat_zero]
  · dsimp only [swar16Zero]; rw [sumNat_congr (fun _ _ => Nat.zero_mul _), sumNat_zero]

private theorem SWAR16Repr_addInt {B dB : Nat} {x : SWAR16} {f : Nat → Int} {r0 : Nat} {v : Int}
    (hx : SWAR16Repr B x f) (hr0 : r0 < 16) (hv : Int.natAbs v ≤ dB) :
    SWAR16Repr (B + dB) (swar16Add x r0 v) (fun r => f r + if r = r0 then v else 0) := by
  rcases hx with ⟨p, n, hB, hp, hn⟩
  refine ⟨fun r => p r + if r = r0 then intPos v else 0,
          fun r => n r + if r = r0 then intNeg v else 0, ?_, ?_, ?_⟩
  · intro r hr
    rcases hB r hr with ⟨hpB, hnB, hfn⟩
    by_cases h : r = r0
    · subst h
      have h1 := Nat.le_trans (intPos_le_natAbs v) hv
      have h2 := Nat.le_trans (intNeg_le_natAbs v) hv
      have hsub := intPos_sub_intNeg v
      simp only [↓reduceIte, ofNat_add_eq]; exact ⟨by omega, by omega, by omega⟩
    · simp only [h, ↓reduceIte, Nat.add_zero, Int.add_zero]; exact ⟨by omega, by omega, hfn⟩
  · rw [swar16Add_eq]; dsimp only
    rw [hp, sh56_eq r0 hr0]
    have hsp : intPos v * sh56_1 ^ r0 = sumNat 16 (fun r => (if r = r0 then intPos v else 0) * sh56_1 ^ r) := by
      have hcon : ∀ r, r < 16 → (if r = r0 then intPos v else 0) * sh56_1 ^ r = if r = r0 then intPos v * sh56_1 ^ r0 else 0 := by
        intro r _; by_cases h : r = r0
        · subst h; simp
        · simp [h]
      rw [sumNat_congr hcon, sumNat_single 16 r0 (intPos v * sh56_1 ^ r0) hr0]
    rw [hsp, ← sumNat_add]
    apply sumNat_congr; intro r _; rw [Nat.add_mul]
  · rw [swar16Add_eq]; dsimp only
    rw [hn, sh56_eq r0 hr0]
    have hsn : intNeg v * sh56_1 ^ r0 = sumNat 16 (fun r => (if r = r0 then intNeg v else 0) * sh56_1 ^ r) := by
      have hcon : ∀ r, r < 16 → (if r = r0 then intNeg v else 0) * sh56_1 ^ r = if r = r0 then intNeg v * sh56_1 ^ r0 else 0 := by
        intro r _; by_cases h : r = r0
        · subst h; simp
        · simp [h]
      rw [sumNat_congr hcon, sumNat_single 16 r0 (intNeg v * sh56_1 ^ r0) hr0]
    rw [hsn, ← sumNat_add]
    apply sumNat_congr; intro r _; rw [Nat.add_mul]

private theorem SWAR16Repr_addInt2 {B dB : Nat} {x : SWAR16} {f : Nat → Int} {r0 r1 : Nat} {v0 v1 : Int}
    (hx : SWAR16Repr B x f) (hr0 : r0 < 16) (hr1 : r1 < 16) (hne : r0 ≠ r1)
    (hv0 : Int.natAbs v0 ≤ dB) (hv1 : Int.natAbs v1 ≤ dB) :
    SWAR16Repr (B + dB) (swar16Add (swar16Add x r0 v0) r1 v1)
      (fun r => f r + (if r = r0 then v0 else 0) + (if r = r1 then v1 else 0)) := by
  rcases hx with ⟨p, n, hB, hp, hn⟩
  have hstep1 := SWAR16Repr_addInt (dB := dB) ⟨p, n, hB, hp, hn⟩ hr0 hv0
  have hstep2 := SWAR16Repr_addInt (dB := dB) hstep1 hr1 hv1
  rcases hstep2 with ⟨p2, n2, _, hp2, hn2⟩
  refine ⟨fun r => p r + (if r = r0 then intPos v0 else 0) + (if r = r1 then intPos v1 else 0),
          fun r => n r + (if r = r0 then intNeg v0 else 0) + (if r = r1 then intNeg v1 else 0), ?_, ?_, ?_⟩
  · intro r hr
    rcases hB r hr with ⟨hpB, hnB, hfn⟩
    have h0p := Nat.le_trans (intPos_le_natAbs v0) hv0
    have h0n := Nat.le_trans (intNeg_le_natAbs v0) hv0
    have h1p := Nat.le_trans (intPos_le_natAbs v1) hv1
    have h1n := Nat.le_trans (intNeg_le_natAbs v1) hv1
    have hsub0 := intPos_sub_intNeg v0
    have hsub1 := intPos_sub_intNeg v1
    by_cases h0 : r = r0
    · subst h0; simp only [↓reduceIte, hne, Nat.add_zero, Int.add_zero, ofNat_add_eq]; exact ⟨by omega, by omega, by omega⟩
    · by_cases h1 : r = r1
      · subst h1; simp only [h0, ↓reduceIte, Nat.add_zero, Int.add_zero, ofNat_add_eq]; exact ⟨by omega, by omega, by omega⟩
      · simp only [h0, h1, ↓reduceIte, Nat.add_zero, Int.add_zero]; exact ⟨by omega, by omega, hfn⟩
  · rw [swar16Add_eq, swar16Add_eq]; dsimp only
    rw [hp, sh56_eq r0 hr0, sh56_eq r1 hr1]
    have hs : ∀ (a c : Nat), a < 16 → c * sh56_1 ^ a = sumNat 16 (fun r => (if r = a then c else 0) * sh56_1 ^ r) := by
      intro a c ha
      have hcon : ∀ r, r < 16 → (if r = a then c else 0) * sh56_1 ^ r = if r = a then c * sh56_1 ^ a else 0 := by
        intro r _; by_cases h : r = a
        · subst h; simp
        · simp [h]
      rw [sumNat_congr hcon, sumNat_single 16 a (c * sh56_1 ^ a) ha]
    rw [hs r0 _ hr0, hs r1 _ hr1, ← sumNat_add, ← sumNat_add]
    apply sumNat_congr; intro r _; simp only [Nat.add_mul]
  · rw [swar16Add_eq, swar16Add_eq]; dsimp only
    rw [hn, sh56_eq r0 hr0, sh56_eq r1 hr1]
    have hs : ∀ (a c : Nat), a < 16 → c * sh56_1 ^ a = sumNat 16 (fun r => (if r = a then c else 0) * sh56_1 ^ r) := by
      intro a c ha
      have hcon : ∀ r, r < 16 → (if r = a then c else 0) * sh56_1 ^ r = if r = a then c * sh56_1 ^ a else 0 := by
        intro r _; by_cases h : r = a
        · subst h; simp
        · simp [h]
      rw [sumNat_congr hcon, sumNat_single 16 a (c * sh56_1 ^ a) ha]
    rw [hs r0 _ hr0, hs r1 _ hr1, ← sumNat_add, ← sumNat_add]
    apply sumNat_congr; intro r _; simp only [Nat.add_mul]

private theorem SWAR16Repr_addScaledMask {B dB scale : Nat} {x : SWAR16} {f : Nat → Int}
    {vp vn : Nat} {v : Int} {m : Nat} {ind : Nat → Bool}
    (hx : SWAR16Repr B x f)
    (hvp : scale * vp ≤ dB) (hvn : scale * vn ≤ dB)
    (hv : Int.ofNat vp - Int.ofNat vn = v)
    (hm : m = sumNat 16 (fun r => (if ind r then 1 else 0) * sh56_1 ^ r)) :
    SWAR16Repr (B + dB) (x.1 + (scale * vp) * m, x.2 + (scale * vn) * m)
      (fun r => f r + if ind r then Int.ofNat scale * v else 0) := by
  rcases hx with ⟨p, n, hB, hp, hn⟩
  refine ⟨fun r => p r + if ind r then scale * vp else 0,
          fun r => n r + if ind r then scale * vn else 0, ?_, ?_, ?_⟩
  · intro r hr
    rcases hB r hr with ⟨hpB, hnB, hfn⟩
    cases hi : ind r
    · simp only [hi, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, Int.add_zero]
      exact ⟨by omega, by omega, hfn⟩
    · simp only [hi, ↓reduceIte, ofNat_add_eq, ofNat_mul_eq]
      refine ⟨by omega, by omega, ?_⟩
      rw [← hv, Int.mul_sub]; omega
  · dsimp only; rw [hp, hm, ← sumNat_mul_left, ← sumNat_add]
    apply sumNat_congr; intro r _
    cases ind r <;> simp [Nat.add_mul, Nat.mul_assoc]
  · dsimp only; rw [hn, hm, ← sumNat_mul_left, ← sumNat_add]
    apply sumNat_congr; intro r _
    cases ind r <;> simp [Nat.add_mul, Nat.mul_assoc]

private theorem SWAR16Repr_addSinglePN {B dB : Nat} {x : SWAR16} {f : Nat → Int}
    {r0 vp vn : Nat} {v : Int}
    (hx : SWAR16Repr B x f) (hr0 : r0 < 16)
    (hvp : vp ≤ dB) (hvn : vn ≤ dB) (hv : Int.ofNat vp - Int.ofNat vn = v) :
    SWAR16Repr (B + dB) (x.1 + vp * sh56 r0, x.2 + vn * sh56 r0)
      (fun r => f r + if r = r0 then v else 0) := by
  have hm : sh56 r0 = sumNat 16 (fun r => (if r == r0 then 1 else 0) * sh56_1 ^ r) := by
    rw [sh56_eq r0 hr0]
    have hcon : ∀ r, r < 16 → (if r == r0 then 1 else 0) * sh56_1 ^ r = if r = r0 then sh56_1 ^ r0 else 0 := by
      intro r _; by_cases h : r = r0
      · subst h; simp
      · simp [beq_false_of_ne h, h]
    rw [sumNat_congr hcon, sumNat_single 16 r0 (sh56_1 ^ r0) hr0]
  have h := SWAR16Repr_addScaledMask (scale := 1) hx (by simpa using hvp) (by simpa using hvn) hv hm
  simp only [Nat.one_mul, Int.ofNat_one, Int.one_mul] at h
  exact SWAR16Repr_congr (fun r _ => by by_cases hEq : r = r0 <;> simp [hEq]) h

private theorem swar16ToVec16I_spec {B : Nat} {x : SWAR16} {f : Nat → Int}
    (hx : SWAR16Repr B x f) (hB : B < sh56_1) :
    ∀ r, r < 16 → (swar16ToVec16I x).getNat r = f r := by
  rcases hx with ⟨p, n, hBn, hp, hn⟩
  have hsh_pos : 0 < sh56_1 := by decide +kernel
  have hltP : ∀ k, k < 16 → p k < sh56_1 := fun k hk => Nat.lt_of_le_of_lt (hBn k hk).1 hB
  have hltN : ∀ k, k < 16 → n k < sh56_1 := fun k hk => Nat.lt_of_le_of_lt (hBn k hk).2.1 hB
  have hexP : ∀ k, k < 16 → (x.1 / sh56_1 ^ k) % sh56_1 = p k := fun k hk => by
    rw [hp]; exact sumNat_baseB_extract sh56_1 hsh_pos 16 p hltP k hk
  have hexN : ∀ k, k < 16 → (x.2 / sh56_1 ^ k) % sh56_1 = n k := fun k hk => by
    rw [hn]; exact sumNat_baseB_extract sh56_1 hsh_pos 16 n hltN k hk
  have htopP : x.1 / sh56_1 ^ 15 = p 15 := by
    have hlt15 := sumNat_baseB_lt sh56_1 15 p (fun k hk => hltP k (by omega))
    have hpos15 : 0 < sh56_1 ^ 15 := Nat.pow_pos hsh_pos
    rw [hp]; unfold sumNat
    rw [Nat.add_mul_div_right _ _ hpos15, Nat.div_eq_of_lt hlt15, Nat.zero_add]
  have htopN : x.2 / sh56_1 ^ 15 = n 15 := by
    have hlt15 := sumNat_baseB_lt sh56_1 15 n (fun k hk => hltN k (by omega))
    have hpos15 : 0 < sh56_1 ^ 15 := Nat.pow_pos hsh_pos
    rw [hn]; unfold sumNat
    rw [Nat.add_mul_div_right _ _ hpos15, Nat.div_eq_of_lt hlt15, Nat.zero_add]
  intro r hr
  unfold swar16ToVec16I
  by_cases hz : (x.1 == 0 && x.2 == 0) = true
  · simp only [hz, ↓reduceIte]
    simp only [Bool.and_eq_true, beq_iff_eq] at hz
    have hpr0 : p r = 0 := by have := hexP r hr; rw [hz.1, Nat.zero_div, Nat.zero_mod] at this; exact this.symm
    have hnr0 : n r = 0 := by have := hexN r hr; rw [hz.2, Nat.zero_div, Nat.zero_mod] at this; exact this.symm
    have hfr : f r = 0 := by have := (hBn r hr).2.2; rw [hpr0, hnr0] at this; exact this.symm
    rw [hfr]
    match r with
    | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl
    | _ + 16 => omega
  · simp only [hz, Bool.false_eq_true, ↓reduceIte]
    have hpw := sh56_pows
    match r with
    | 0 => dsimp only [Vec16I.getNat, swar16LaneDiff]; have hp0 := hexP 0 (by omega); have hn0 := hexN 0 (by omega); simp only [Nat.pow_zero, Nat.div_one] at hp0 hn0; rw [hp0, hn0]; exact (hBn 0 (by omega)).2.2
    | 1 => dsimp only [Vec16I.getNat, swar16LaneDiff]; have hp1 := hexP 1 (by omega); have hn1 := hexN 1 (by omega); rw [Nat.pow_one] at hp1 hn1; rw [hp1, hn1]; exact (hBn 1 (by omega)).2.2
    | 2 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.1, hexP 2 (by omega), hexN 2 (by omega)]; exact (hBn 2 (by omega)).2.2
    | 3 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.1, hexP 3 (by omega), hexN 3 (by omega)]; exact (hBn 3 (by omega)).2.2
    | 4 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.2.1, hexP 4 (by omega), hexN 4 (by omega)]; exact (hBn 4 (by omega)).2.2
    | 5 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.2.2.1, hexP 5 (by omega), hexN 5 (by omega)]; exact (hBn 5 (by omega)).2.2
    | 6 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.2.2.2.1, hexP 6 (by omega), hexN 6 (by omega)]; exact (hBn 6 (by omega)).2.2
    | 7 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.2.2.2.2.1, hexP 7 (by omega), hexN 7 (by omega)]; exact (hBn 7 (by omega)).2.2
    | 8 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.2.2.2.2.2.1, hexP 8 (by omega), hexN 8 (by omega)]; exact (hBn 8 (by omega)).2.2
    | 9 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.2.2.2.2.2.2.1, hexP 9 (by omega), hexN 9 (by omega)]; exact (hBn 9 (by omega)).2.2
    | 10 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.2.2.2.2.2.2.2.1, hexP 10 (by omega), hexN 10 (by omega)]; exact (hBn 10 (by omega)).2.2
    | 11 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.2.2.2.2.2.2.2.2.1, hexP 11 (by omega), hexN 11 (by omega)]; exact (hBn 11 (by omega)).2.2
    | 12 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.2.2.2.2.2.2.2.2.2.1, hexP 12 (by omega), hexN 12 (by omega)]; exact (hBn 12 (by omega)).2.2
    | 13 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hexP 13 (by omega), hexN 13 (by omega)]; exact (hBn 13 (by omega)).2.2
    | 14 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hexP 14 (by omega), hexN 14 (by omega)]; exact (hBn 14 (by omega)).2.2
    | 15 => dsimp only [Vec16I.getNat, swar16LaneDiff]; rw [hpw.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2, htopP, htopN]; exact (hBn 15 (by omega)).2.2
    | _ + 16 => omega

private theorem foldl_add_int_shift {α : Type} (l : List α) (f : α → Int) (init : Int) :
    l.foldl (fun acc x => acc + f x) init = init + l.foldl (fun acc x => acc + f x) 0 := by
  induction l generalizing init with
  | nil => simp
  | cons a tl ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [ih (init + f a), ih (f a)]; omega

private theorem foldl_add_int_append {α : Type} (l1 l2 : List α) (f : α → Int) :
    (l1 ++ l2).foldl (fun acc x => acc + f x) 0 =
      l1.foldl (fun acc x => acc + f x) 0 + l2.foldl (fun acc x => acc + f x) 0 := by
  rw [List.foldl_append, foldl_add_int_shift]

private theorem foldl_add_int_map {α β : Type} (l : List α) (g : α → β) (f : β → Int) :
    (l.map g).foldl (fun acc x => acc + f x) 0 = l.foldl (fun acc x => acc + f (g x)) 0 := by
  have h : ∀ (init : Int), (l.map g).foldl (fun acc x => acc + f x) init = l.foldl (fun acc x => acc + f (g x)) init := by
    induction l with
    | nil => intro _; rfl
    | cons a tl ih => intro init; simp only [List.map_cons, List.foldl_cons]; exact ih _
  exact h 0

private theorem foldl_add_int_range (n : Nat) (f : Nat → Int) :
    (List.range n).foldl (fun acc k => acc + f k) 0 = sumInt n f := by
  induction n with
  | zero => rfl
  | succ m ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ih]; rfl

private theorem foldl_add_int_flatMap {α β : Type} (l : List α) (g : α → List β) (f : β → Int) :
    (l.flatMap g).foldl (fun acc x => acc + f x) 0 =
      l.foldl (fun acc a => acc + (g a).foldl (fun acc2 x => acc2 + f x) 0) 0 := by
  induction l with
  | nil => rfl
  | cons a tl ih =>
    simp only [List.flatMap_cons, List.foldl_cons, Int.zero_add]
    rw [foldl_add_int_append, ih, ← foldl_add_int_shift tl]

private theorem vec16I_add_getNat (a b : Vec16I) (r : Nat) (hr : r < 16) :
    (Vec16I.add a b).getNat r = a.getNat r + b.getNat r := by
  match r with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl
  | _ + 16 => omega

private theorem vec16_get_zipWith {α β γ : Type} (f : α → β → γ) (a : Vec16 α) (b : Vec16 β) (i : Nat) (hi : i < 16) :
    (Vec16.zipWith f a b).get i = f (a.get i) (b.get i) := by
  match i with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl
  | _ + 16 => omega

private theorem sort2_bounds {a b : Nat} (ha : a < 16) (hb : b < 16) :
    let (x, y) := sort2 a b
    x < 16 ∧ y < 16 ∧ x ≤ y := by
  unfold sort2; by_cases h : a ≤ b <;> simp [h] <;> omega

private theorem sort2_spec (a b : Nat) :
    (sort2 a b).1 ≤ (sort2 a b).2 ∧
    ((sort2 a b).1 = a ∧ (sort2 a b).2 = b ∨ (sort2 a b).1 = b ∧ (sort2 a b).2 = a) := by
  unfold sort2; by_cases h : a ≤ b <;> simp [h] <;> omega

private theorem sort3_bounds {a b c : Nat} (ha : a < 16) (hb : b < 16) (hc : c < 16) :
    let (x, y, z) := sort3 a b c
    x < 16 ∧ y < 16 ∧ z < 16 ∧ x ≤ y ∧ y ≤ z := by
  unfold sort3
  have h1 := sort2_spec a b; rcases hs1 : sort2 a b with ⟨x, y⟩; rw [hs1] at h1; dsimp only at h1 ⊢
  have h2 := sort2_spec y c; rcases hs2 : sort2 y c with ⟨y2, z⟩; rw [hs2] at h2; dsimp only at h2 ⊢
  have h3 := sort2_spec x y2; rcases hs3 : sort2 x y2 with ⟨x2, y3⟩; rw [hs3] at h3; dsimp only at h3 ⊢
  rcases h1 with ⟨_, h1a | h1b⟩ <;> rcases h2 with ⟨_, h2a | h2b⟩ <;> rcases h3 with ⟨_, h3a | h3b⟩ <;> omega

private theorem sort4_bounds {a b c d : Nat} (ha : a < 16) (hb : b < 16) (hc : c < 16) (hd : d < 16) :
    let (w, x, y, z) := sort4 a b c d
    w < 16 ∧ x < 16 ∧ y < 16 ∧ z < 16 ∧ w ≤ x ∧ x ≤ y ∧ y ≤ z := by
  unfold sort4
  have h1 := sort2_spec a b; rcases hs1 : sort2 a b with ⟨x0, x1⟩; rw [hs1] at h1; dsimp only at h1 ⊢
  have h2 := sort2_spec c d; rcases hs2 : sort2 c d with ⟨x2, x3⟩; rw [hs2] at h2; dsimp only at h2 ⊢
  have h3 := sort2_spec x0 x2; rcases hs3 : sort2 x0 x2 with ⟨y0, y2⟩; rw [hs3] at h3; dsimp only at h3 ⊢
  have h4 := sort2_spec x1 x3; rcases hs4 : sort2 x1 x3 with ⟨y1, y3⟩; rw [hs4] at h4; dsimp only at h4 ⊢
  have h5 := sort2_spec y1 y2; rcases hs5 : sort2 y1 y2 with ⟨z1, z2⟩; rw [hs5] at h5; dsimp only at h5 ⊢
  rcases h1 with ⟨_, h1a | h1b⟩ <;> rcases h2 with ⟨_, h2a | h2b⟩ <;>
    rcases h3 with ⟨_, h3a | h3b⟩ <;> rcases h4 with ⟨_, h4a | h4b⟩ <;>
    rcases h5 with ⟨_, h5a | h5b⟩ <;> omega

private theorem addBaseBlocks34_get_all (b1 b2 : BaseBlocks34) :
    (addBaseBlocks34 b1 b2).m0Sh = b1.m0Sh + b2.m0Sh ∧
    (∀ a, a < 16 → (addBaseBlocks34 b1 b2).gSh.getNat a = b1.gSh.getNat a + b2.gSh.getNat a) ∧
    (∀ i j, i < 16 → j < 16 → (addBaseBlocks34 b1 b2).getM0 i j = b1.getM0 i j + b2.getM0 i j) ∧
    (∀ i j, i < 16 → j < 16 → (addBaseBlocks34 b1 b2).getQab i j = b1.getQab i j + b2.getQab i j) ∧
    (∀ a i j, a < 16 → i < 16 → j < 16 → (addBaseBlocks34 b1 b2).getG3 a i j = b1.getG3 a i j + b2.getG3 a i j) ∧
    (∀ a b i j, a < 16 → b < 16 → i < 16 → j < 16 → (addBaseBlocks34 b1 b2).getS4 a b i j = b1.getS4 a b i j + b2.getS4 a b i j) := by
  refine ⟨rfl, fun a ha => vec16I_add_getNat _ _ a ha, ?_, ?_, ?_, ?_⟩
  · intro i j hi hj; unfold BaseBlocks34.getM0 addBaseBlocks34; dsimp only
    by_cases h : i ≤ j <;> simp [h, vec16_get_zipWith, vec16I_add_getNat, hi, hj]
  · intro i j hi hj; unfold BaseBlocks34.getQab addBaseBlocks34; dsimp only
    by_cases h : i ≤ j <;> simp [h, vec16_get_zipWith, vec16I_add_getNat, hi, hj]
  · intro a i j ha hi hj
    have hb := sort3_bounds ha hi hj
    unfold BaseBlocks34.getG3 addBaseBlocks34; dsimp only at hb ⊢
    rcases hs : sort3 a i j with ⟨x, y, z⟩
    rw [hs] at hb; dsimp only at hb
    rcases hb with ⟨hx, hy, hz, _, _⟩
    simp only [vec16_get_zipWith _ _ _ _ hx, vec16_get_zipWith _ _ _ _ hy, vec16_get_zipWith _ _ _ _ hz,
      vec16I_add_getNat _ _ _ hx, vec16I_add_getNat _ _ _ hy, vec16I_add_getNat _ _ _ hz]
    have hadd_ite : ∀ (c : Bool) (u1 u2 v1 v2 : Int),
        (if c then (u1 + u2) + (v1 + v2) else u1 + u2) =
        (if c then u1 + v1 else u1) + (if c then u2 + v2 else u2) := by
      intro c u1 u2 v1 v2; cases c <;> simp <;> omega
    repeat rw [hadd_ite]
  · intro a b i j ha hb hi hj
    have hbd := sort4_bounds ha hb hi hj
    unfold BaseBlocks34.getS4 addBaseBlocks34; dsimp only at hbd ⊢
    rcases hs : sort4 a b i j with ⟨w, x, y, z⟩
    rw [hs] at hbd; dsimp only at hbd
    rcases hbd with ⟨hw, hx, hy, hz, _, _, _⟩
    simp only [vec16_get_zipWith _ _ _ _ hw, vec16_get_zipWith _ _ _ _ hx,
      vec16_get_zipWith _ _ _ _ hy, vec16_get_zipWith _ _ _ _ hz,
      vec16I_add_getNat _ _ _ hw, vec16I_add_getNat _ _ _ hx,
      vec16I_add_getNat _ _ _ hy, vec16I_add_getNat _ _ _ hz]
    have hadd_ite : ∀ (c : Bool) (u1 u2 v1 v2 : Int),
        (if c then (u1 + u2) + (v1 + v2) else u1 + u2) =
        (if c then u1 + v1 else u1) + (if c then u2 + v2 else u2) := by
      intro c u1 u2 v1 v2; cases c <;> simp <;> omega
    repeat rw [hadd_ite]

/-! ##### 10.7.2 `evalG3Fields`, `evalS4Fields`, `BaseAccRepr`, & `phaseIdx8Nat_spec` -/

private def evalG3Fields (g3Tri : Nat → Nat → Nat → Int) (g3Out2 : Nat → Nat → Int) (g3Out3 : Nat → Int)
    (a1 a2 a3 : Nat) : Int :=
  let (x, y, z) := sort3 a1 a2 a3
  let v0 := g3Tri y z x
  let v1 := if y != x then v0 + g3Tri x z y else v0
  let v2 := if z != y then v1 + g3Tri x y z else v1
  let v3 := if x == y && y != z then v2 + g3Out2 z x else v2
  let v4 := if y == z && x != y then v3 + g3Out2 x y else v3
  if x == y && y == z then v4 + g3Out3 x else v4

private def evalS4Fields (s4Tri : Nat → Nat → Nat → Nat → Int)
    (s4Out2 : Nat → Nat → Nat → Int) (s4Out3 : Nat → Nat → Int) (s4Out4 : Nat → Int)
    (a1 a2 a3 a4 : Nat) : Int :=
  let (w, x, y, z) := sort4 a1 a2 a3 a4
  let v0 := s4Tri x y z w
  let v1 := if x != w then v0 + s4Tri w y z x else v0
  let v2 := if y != x then v1 + s4Tri w x z y else v1
  let v3 := if z != y then v2 + s4Tri w x y z else v2
  let v4 := if w == x && x != y then v3 + s4Out2 y z w else v3
  let v5 := if x == y && w != x && y != z then v4 + s4Out2 w z x else v4
  let v6 := if y == z && x != y then v5 + s4Out2 w x y else v5
  let v7 := if w == x && x == y && y != z then v6 + s4Out3 z w else v6
  let v8 := if w != x && x == y && y == z then v7 + s4Out3 w x else v7
  if w == x && x == y && y == z then v8 + s4Out4 w else v8

private theorem evalG3Fields_add
    (t1 t2 : Nat → Nat → Nat → Int) (o21 o22 : Nat → Nat → Int) (o31 o32 : Nat → Int)
    (a1 a2 a3 : Nat) :
    evalG3Fields (fun p q r => t1 p q r + t2 p q r) (fun p q => o21 p q + o22 p q) (fun p => o31 p + o32 p) a1 a2 a3 =
      evalG3Fields t1 o21 o31 a1 a2 a3 + evalG3Fields t2 o22 o32 a1 a2 a3 := by
  unfold evalG3Fields
  rcases sort3 a1 a2 a3 with ⟨x, y, z⟩
  dsimp only
  have hadd_ite : ∀ (c : Bool) (u1 u2 v1 v2 : Int),
      (if c then (u1 + u2) + (v1 + v2) else u1 + u2) =
      (if c then u1 + v1 else u1) + (if c then u2 + v2 else u2) := by
    intro c u1 u2 v1 v2; cases c <;> simp <;> omega
  repeat rw [hadd_ite]

private theorem evalS4Fields_add
    (t1 t2 : Nat → Nat → Nat → Nat → Int)
    (o21 o22 : Nat → Nat → Nat → Int) (o31 o32 : Nat → Nat → Int) (o41 o42 : Nat → Int)
    (a1 a2 a3 a4 : Nat) :
    evalS4Fields (fun p q r s => t1 p q r s + t2 p q r s)
      (fun p q r => o21 p q r + o22 p q r) (fun p q => o31 p q + o32 p q) (fun p => o41 p + o42 p) a1 a2 a3 a4 =
      evalS4Fields t1 o21 o31 o41 a1 a2 a3 a4 + evalS4Fields t2 o22 o32 o42 a1 a2 a3 a4 := by
  unfold evalS4Fields
  rcases sort4 a1 a2 a3 a4 with ⟨w, x, y, z⟩
  dsimp only
  have hadd_ite : ∀ (c : Bool) (u1 u2 v1 v2 : Int),
      (if c then (u1 + u2) + (v1 + v2) else u1 + u2) =
      (if c then u1 + v1 else u1) + (if c then u2 + v2 else u2) := by
    intro c u1 u2 v1 v2; cases c <;> simp <;> omega
  repeat rw [hadd_ite]

private def BaseAccRepr (B : Nat) (st : BaseAcc) (R8L R12L : List Vec16I) (k0Num32 : Vec16I) : Prop :=
  st.m0Sh = shellM0Sh R8L cI8HiNum envR8Max k0Num32 + shellM0Sh R12L cI12HiNum envR12Max k0Num32 ∧
  SWAR16Repr B st.gSh (fun a => shellGSh R8L cI8HiNum envR8Max k0Num32 a + shellGSh R12L cI12HiNum envR12Max k0Num32 a) ∧
  (∀ i, i < 16 → SWAR16Repr B (st.m0.get i) (fun j =>
    if i ≤ j then shellM0 R8L cvv8LoNum envR8Min k0Num32 i j + shellM0 R12L cvv12LoNum envR12Min k0Num32 i j else 0)) ∧
  (∀ i, i < 16 → SWAR16Repr B (st.qab.get i) (fun j =>
    if i ≤ j then shellQab R8L cI8HiNum envR8Max k0Num32 i j + shellQab R12L cI12HiNum envR12Max k0Num32 i j else 0)) ∧
  (∃ (g3TriF : Nat → Nat → Nat → Int) (g3Out2F : Nat → Nat → Int) (g3Out3F : Nat → Int),
    (∀ a b, a < 16 → b < 16 → SWAR16Repr B ((st.g3Tri.get a).get b) (fun c => g3TriF a b c)) ∧
    (∀ a, a < 16 → SWAR16Repr B (st.g3Out2.get a) (fun c => g3Out2F a c)) ∧
    SWAR16Repr B st.g3Out3 g3Out3F ∧
    (∀ a i j, a < 16 → i < 16 → j < 16 →
      evalG3Fields g3TriF g3Out2F g3Out3F a i j =
        shellG3 R8L cvv8LoNum envR8Min k0Num32 a i j + shellG3 R12L cvv12LoNum envR12Min k0Num32 a i j)) ∧
  (∃ (s4TriF : Nat → Nat → Nat → Nat → Int) (s4Out2F : Nat → Nat → Nat → Int) (s4Out3F : Nat → Nat → Int) (s4Out4F : Nat → Int),
    (∀ a b c, a < 16 → b < 16 → c < 16 → SWAR16Repr B (((st.s4Tri.get a).get b).get c) (fun d => s4TriF a b c d)) ∧
    (∀ a b, a < 16 → b < 16 → SWAR16Repr B ((st.s4Out2.get a).get b) (fun d => s4Out2F a b d)) ∧
    (∀ a, a < 16 → SWAR16Repr B (st.s4Out3.get a) (fun d => s4Out3F a d)) ∧
    SWAR16Repr B st.s4Out4 s4Out4F ∧
    (∀ a b i j, a < 16 → b < 16 → i < 16 → j < 16 →
      evalS4Fields s4TriF s4Out2F s4Out3F s4Out4F a b i j =
        shellS4 R8L cvv8LoNum envR8Min k0Num32 a b i j + shellS4 R12L cvv12LoNum envR12Min k0Num32 a b i j))

private theorem BaseAccRepr_empty (k0Num32 : Vec16I) :
    BaseAccRepr 0 BaseAcc.empty [] [] k0Num32 := by
  unfold BaseAccRepr BaseAcc.empty
  refine ⟨rfl, SWAR16Repr_zero,
    fun i hi => by rw [vec16_get_replicate _ i hi]; exact SWAR16Repr_congr (fun j _ => by by_cases h : i ≤ j <;> simp [h, shellM0]) SWAR16Repr_zero,
    fun i hi => by rw [vec16_get_replicate _ i hi]; exact SWAR16Repr_congr (fun j _ => by by_cases h : i ≤ j <;> simp [h, shellQab]) SWAR16Repr_zero,
    ⟨fun _ _ _ => 0, fun _ _ => 0, fun _ => 0,
      fun a b ha hb => by rw [vec16_get_replicate _ a ha, vec16_get_replicate _ b hb]; exact SWAR16Repr_zero,
      fun a ha => by rw [vec16_get_replicate _ a ha]; exact SWAR16Repr_zero,
      SWAR16Repr_zero,
      fun a i j _ _ _ => by unfold evalG3Fields shellG3; rcases sort3 a i j with ⟨x, y, z⟩; simp⟩,
    ⟨fun _ _ _ _ => 0, fun _ _ _ => 0, fun _ _ => 0, fun _ => 0,
      fun a b c ha hb hc => by rw [vec16_get_replicate _ a ha, vec16_get_replicate _ b hb, vec16_get_replicate _ c hc]; exact SWAR16Repr_zero,
      fun a b ha hb => by rw [vec16_get_replicate _ a ha, vec16_get_replicate _ b hb]; exact SWAR16Repr_zero,
      fun a ha => by rw [vec16_get_replicate _ a ha]; exact SWAR16Repr_zero,
      SWAR16Repr_zero,
      fun a b i j _ _ _ _ => by unfold evalS4Fields shellS4; rcases sort4 a b i j with ⟨w, x, y, z⟩; simp⟩⟩

private theorem shellM0_symm (L : List Vec16I) (c : Int) (e : Fin 8 → QuadEnv) (k0 : Vec16I) (i j : Nat) :
    shellM0 L c e k0 i j = shellM0 L c e k0 j i := by
  unfold shellM0
  have h : ∀ (init : Int), L.foldl (fun acc v => acc + c * (e (phaseR8 k0 v)).d0 * v.getNat i * v.getNat j) init =
      L.foldl (fun acc v => acc + c * (e (phaseR8 k0 v)).d0 * v.getNat j * v.getNat i) init := by
    induction L with
    | nil => intro _; rfl
    | cons v tl ih =>
      intro init; simp only [List.foldl_cons]
      have hcomm : c * (e (phaseR8 k0 v)).d0 * v.getNat i * v.getNat j =
          c * (e (phaseR8 k0 v)).d0 * v.getNat j * v.getNat i := by
        rw [Int.mul_assoc, Int.mul_comm (v.getNat i) (v.getNat j), ← Int.mul_assoc]
      rw [hcomm]; exact ih _
  exact h 0

private theorem shellQab_symm (L : List Vec16I) (c : Int) (e : Fin 8 → QuadEnv) (k0 : Vec16I) (i j : Nat) :
    shellQab L c e k0 i j = shellQab L c e k0 j i := by
  unfold shellQab
  have h : ∀ (init : Int), L.foldl (fun acc v => acc + c * (e (phaseR8 k0 v)).d2 * v.getNat i * v.getNat j) init =
      L.foldl (fun acc v => acc + c * (e (phaseR8 k0 v)).d2 * v.getNat j * v.getNat i) init := by
    induction L with
    | nil => intro _; rfl
    | cons v tl ih =>
      intro init; simp only [List.foldl_cons]
      have hcomm : c * (e (phaseR8 k0 v)).d2 * v.getNat i * v.getNat j =
          c * (e (phaseR8 k0 v)).d2 * v.getNat j * v.getNat i := by
        rw [Int.mul_assoc, Int.mul_comm (v.getNat i) (v.getNat j), ← Int.mul_assoc]
      rw [hcomm]; exact ih _
  exact h 0

private theorem BaseAccRepr_unpack {B : Nat} {st : BaseAcc} {R8L R12L : List Vec16I} {k0Num32 : Vec16I}
    (hst : BaseAccRepr B st R8L R12L k0Num32) (hB : B < sh56_1) :
    let b := st.unpack
    b.m0Sh = shellM0Sh R8L cI8HiNum envR8Max k0Num32 + shellM0Sh R12L cI12HiNum envR12Max k0Num32 ∧
    (∀ a, a < 16 → b.gSh.getNat a = shellGSh R8L cI8HiNum envR8Max k0Num32 a + shellGSh R12L cI12HiNum envR12Max k0Num32 a) ∧
    (∀ a bIdx, a < 16 → bIdx < 16 → b.getQab a bIdx = shellQab R8L cI8HiNum envR8Max k0Num32 a bIdx + shellQab R12L cI12HiNum envR12Max k0Num32 a bIdx) ∧
    (∀ i j, i < 16 → j < 16 → b.getM0 i j = shellM0 R8L cvv8LoNum envR8Min k0Num32 i j + shellM0 R12L cvv12LoNum envR12Min k0Num32 i j) ∧
    (∀ a i j, a < 16 → i < 16 → j < 16 → b.getG3 a i j = shellG3 R8L cvv8LoNum envR8Min k0Num32 a i j + shellG3 R12L cvv12LoNum envR12Min k0Num32 a i j) ∧
    (∀ a bIdx i j, a < 16 → bIdx < 16 → i < 16 → j < 16 → b.getS4 a bIdx i j = shellS4 R8L cvv8LoNum envR8Min k0Num32 a bIdx i j + shellS4 R12L cvv12LoNum envR12Min k0Num32 a bIdx i j) := by
  rcases hst with ⟨hm0Sh, hgSh, hm0, hqab, ⟨g3T, g3O2, g3O3, hg3T, hg3O2, hg3O3, hg3Ev⟩,
    ⟨s4T, s4O2, s4O3, s4O4, hs4T, hs4O2, hs4O3, hs4O4, hs4Ev⟩⟩
  refine ⟨hm0Sh, fun a ha => swar16ToVec16I_spec hgSh hB a ha, ?_, ?_, ?_, ?_⟩
  · intro i j hi hj; unfold BaseBlocks34.getQab BaseAcc.unpack; dsimp only
    by_cases hij : i ≤ j
    · simp only [decide_eq_true hij, ↓reduceIte]
      rw [vec16_get_map _ _ i hi, swar16ToVec16I_spec (hqab i hi) hB j hj, if_pos hij]
    · simp only [decide_eq_false hij, Bool.false_eq_true, ↓reduceIte]
      rw [vec16_get_map _ _ j hj, swar16ToVec16I_spec (hqab j hj) hB i hi, if_pos (by omega),
          shellQab_symm R8L _ _ _ j i, shellQab_symm R12L _ _ _ j i]
  · intro i j hi hj; unfold BaseBlocks34.getM0 BaseAcc.unpack; dsimp only
    by_cases hij : i ≤ j
    · simp only [decide_eq_true hij, ↓reduceIte]
      rw [vec16_get_map _ _ i hi, swar16ToVec16I_spec (hm0 i hi) hB j hj, if_pos hij]
    · simp only [decide_eq_false hij, Bool.false_eq_true, ↓reduceIte]
      rw [vec16_get_map _ _ j hj, swar16ToVec16I_spec (hm0 j hj) hB i hi, if_pos (by omega),
          shellM0_symm R8L _ _ _ j i, shellM0_symm R12L _ _ _ j i]
  · intro a i j ha hi hj
    rw [← hg3Ev a i j ha hi hj]
    have hbd := sort3_bounds ha hi hj
    unfold BaseBlocks34.getG3 BaseAcc.unpack evalG3Fields; dsimp only at hbd ⊢
    rcases hs : sort3 a i j with ⟨x, y, z⟩
    rw [hs] at hbd; dsimp only at hbd
    rcases hbd with ⟨hx, hy, hz, _, _⟩
    have hT : ∀ p q r, p < 16 → q < 16 → r < 16 →
        (((st.g3Tri.map (fun row : Vec16 SWAR16 => row.map swar16ToVec16I)).get p).get q).getNat r = g3T p q r :=
      fun p q r hp hq hr => by
        rw [vec16_get_map _ _ p hp, vec16_get_map _ _ q hq, swar16ToVec16I_spec (hg3T p q hp hq) hB r hr]
    have hO2 : ∀ p r, p < 16 → r < 16 → ((st.g3Out2.map swar16ToVec16I).get p).getNat r = g3O2 p r :=
      fun p r hp hr => by rw [vec16_get_map _ _ p hp, swar16ToVec16I_spec (hg3O2 p hp) hB r hr]
    have hO3 : ∀ r, r < 16 → (swar16ToVec16I st.g3Out3).getNat r = g3O3 r :=
      fun r hr => swar16ToVec16I_spec hg3O3 hB r hr
    simp only [hT y z x hy hz hx, hT x z y hx hz hy, hT x y z hx hy hz,
      hO2 z x hz hx, hO2 x y hx hy, hO3 x hx]
  · intro a bIdx i j ha hb hi hj
    rw [← hs4Ev a bIdx i j ha hb hi hj]
    have hbd := sort4_bounds ha hb hi hj
    unfold BaseBlocks34.getS4 BaseAcc.unpack evalS4Fields; dsimp only at hbd ⊢
    rcases hs : sort4 a bIdx i j with ⟨w, x, y, z⟩
    rw [hs] at hbd; dsimp only at hbd
    rcases hbd with ⟨hw, hx, hy, hz, _, _, _⟩
    have hT : ∀ p q r s, p < 16 → q < 16 → r < 16 → s < 16 →
        ((((st.s4Tri.map (fun pl : Vec16 (Vec16 SWAR16) => pl.map (fun row : Vec16 SWAR16 => row.map swar16ToVec16I))).get p).get q).get r).getNat s = s4T p q r s :=
      fun p q r s hp hq hr hs => by
        rw [vec16_get_map _ _ p hp, vec16_get_map _ _ q hq, vec16_get_map _ _ r hr,
            swar16ToVec16I_spec (hs4T p q r hp hq hr) hB s hs]
    have hO2 : ∀ p q s, p < 16 → q < 16 → s < 16 →
        (((st.s4Out2.map (fun row : Vec16 SWAR16 => row.map swar16ToVec16I)).get p).get q).getNat s = s4O2 p q s :=
      fun p q s hp hq hs => by
        rw [vec16_get_map _ _ p hp, vec16_get_map _ _ q hq, swar16ToVec16I_spec (hs4O2 p q hp hq) hB s hs]
    have hO3 : ∀ p s, p < 16 → s < 16 → ((st.s4Out3.map swar16ToVec16I).get p).getNat s = s4O3 p s :=
      fun p s hp hs => by rw [vec16_get_map _ _ p hp, swar16ToVec16I_spec (hs4O3 p hp) hB s hs]
    have hO4 : ∀ s, s < 16 → (swar16ToVec16I st.s4Out4).getNat s = s4O4 s :=
      fun s hs => swar16ToVec16I_spec hs4O4 hB s hs
    simp only [hT x y z w hx hy hz hw, hT w y z x hw hy hz hx, hT w x z y hw hx hz hy, hT w x y z hw hx hy hz,
      hO2 y z w hy hz hw, hO2 w z x hw hz hx, hO2 w x y hw hx hy, hO3 z w hz hw, hO3 w x hw hx, hO4 w hw]

private theorem phaseIdx8Nat_spec {dot : Int} {r : Nat} (h : phaseIdx8Nat dot = some r) :
    dot % 4 = 0 ∧ r < 8 ∧ (((dot % 32 + 32) % 32) / 4).toNat % 8 = r := by
  unfold phaseIdx8Nat at h
  dsimp only at h
  by_cases h4 : (((dot % 32 + 32) % 32) % 4 == 0) = true
  · simp only [h4, ↓reduceIte] at h
    injection h with hr
    simp only [beq_iff_eq] at h4
    have hm_nn : 0 ≤ (dot % 32 + 32) % 32 := by omega
    have hm_lt : (dot % 32 + 32) % 32 < 32 := by omega
    have hq_lt : (((dot % 32 + 32) % 32) / 4).toNat < 8 := by omega
    refine ⟨by omega, by omega, by rw [Nat.mod_eq_of_lt hq_lt, hr]⟩
  · simp only [h4, Bool.false_eq_true, ↓reduceIte] at h; cases h

private theorem phaseIdx8Nat_eq_phaseR8 {k0Num32 v : Vec16I} {r : Nat}
    (h : phaseIdx8Nat (dot16 v k0Num32) = some r) :
    (dot16 v k0Num32) % 4 = 0 ∧ r < 8 ∧ phaseR8 k0Num32 v = ⟨r, (phaseIdx8Nat_spec h).2.1⟩ := by
  rcases phaseIdx8Nat_spec h with ⟨hd4, hr8, hreq⟩
  refine ⟨hd4, hr8, Fin.ext ?_⟩
  unfold phaseR8; exact hreq

private theorem phaseIdx8Nat_add_shift {a b : Int} {r1 r2 : Nat}
    (h1 : phaseIdx8Nat a = some r1) (h2 : phaseIdx8Nat b = some r2) :
    (a + b) % 4 = 0 ∧
    ((((a + b) % 32 + 32) % 32) / 4).toNat % 8 = (r1 + r2) % 8 := by
  rcases phaseIdx8Nat_spec h1 with ⟨ha4, hr1, heq1⟩
  rcases phaseIdx8Nat_spec h2 with ⟨hb4, hr2, heq2⟩
  refine ⟨by omega, ?_⟩
  have hm1 : (a % 32 + 32) % 32 = 4 * Int.ofNat r1 := by simp only [ofNat_eq_cast]; omega
  have hm2 : (b % 32 + 32) % 32 = 4 * Int.ofNat r2 := by simp only [ofNat_eq_cast]; omega
  have hm12 : ((a + b) % 32 + 32) % 32 = 4 * Int.ofNat ((r1 + r2) % 8) := by
    simp only [ofNat_eq_cast] at hm1 hm2 ⊢; omega
  simp only [ofNat_eq_cast] at hm12; omega


/-! ##### 10.7.3 Weight Tables & `R₈` Weight-2 Pairs (`addR8PairSign_spec`, `buildR8PairsLoopI_spec`) -/

private theorem w8_bounds :
    ∀ r, r < 8 →
      Int.natAbs (w8_0m.get r) ≤ 300000000000 ∧
      Int.natAbs (w8_1m.get r) ≤ 300000000000 ∧
      Int.natAbs (w8_2m.get r) ≤ 300000000000 ∧
      Int.natAbs (w8_0p.get r) ≤ 300000000000 ∧
      Int.natAbs (w8_1p.get r) ≤ 300000000000 ∧
      Int.natAbs (w8_2p.get r) ≤ 300000000000 := by
  decide +kernel

private theorem w12_bounds :
    ∀ r, r < 8 →
      Int.natAbs (w12_0m.get r) ≤ 400000000 ∧
      Int.natAbs (w12_1m.get r) ≤ 400000000 ∧
      Int.natAbs (w12_2m.get r) ≤ 400000000 ∧
      Int.natAbs (w12_0p.get r) ≤ 400000000 ∧
      Int.natAbs (w12_1p.get r) ≤ 400000000 ∧
      Int.natAbs (w12_2p.get r) ≤ 400000000 := by
  decide +kernel

private theorem w8_get_eq (r : Fin 8) :
    w8_0m.get r.val = cvv8LoNum * (envR8Min r).d0 ∧
    w8_1m.get r.val = cvv8LoNum * (envR8Min r).d1 ∧
    w8_2m.get r.val = cvv8LoNum * (envR8Min r).d2 ∧
    w8_0p.get r.val = cI8HiNum  * (envR8Max r).d0 ∧
    w8_1p.get r.val = cI8HiNum  * (envR8Max r).d1 ∧
    w8_2p.get r.val = cI8HiNum  * (envR8Max r).d2 := by
  revert r; decide +kernel

private theorem w12_get_eq (r : Fin 8) :
    w12_0m.get r.val = cvv12LoNum * (envR12Min r).d0 ∧
    w12_1m.get r.val = cvv12LoNum * (envR12Min r).d1 ∧
    w12_2m.get r.val = cvv12LoNum * (envR12Min r).d2 ∧
    w12_0p.get r.val = cI12HiNum  * (envR12Max r).d0 ∧
    w12_1p.get r.val = cI12HiNum  * (envR12Max r).d1 ∧
    w12_2p.get r.val = cI12HiNum  * (envR12Max r).d2 := by
  revert r; decide +kernel

private theorem sumInt_single (n i0 : Nat) (v : Int) (hi : i0 < n) :
    sumInt n (fun k => if k = i0 then v else 0) = v := by
  induction n with
  | zero => omega
  | succ m ih =>
    unfold sumInt
    by_cases h : m = i0
    · subst h
      rw [if_pos rfl, sumInt_congr (fun k hk => if_neg (by omega)), sumInt_zero, Int.zero_add]
    · rw [if_neg h, Int.add_zero]; exact ih (by omega)

private theorem dot16_eq_sumInt16 (u v : Vec16I) :
    dot16 u v = sumInt 16 (fun k => u.getNat k * v.getNat k) := by
  have hsum16I : ∀ f : Nat → Int, sumInt 16 f =
      f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 +
      f 8 + f 9 + f 10 + f 11 + f 12 + f 13 + f 14 + f 15 := fun _ => by
    simp only [sumInt, Int.zero_add]
  unfold dot16; rw [hsum16I]; simp only [Vec16I.getNat]

private theorem vec16OfEntries_pair (i j : Nat) (vi vj : Int) (hi : i < 16) (hj : j < 16) (hij : i ≠ j) :
    ∀ k, k < 16 → (vec16OfEntries [(i, vi), (j, vj)]).getNat k =
      if k = i then vi else if k = j then vj else 0 := by
  intro k hk
  unfold vec16OfEntries
  simp only [List.foldl_cons, List.foldl_nil]
  rw [vec16IntToVec16I_getNat _ k hk, vec16_get_set _ j k vj hj hk]
  by_cases hkj : k = j
  · subst hkj
    have hki : k ≠ i := fun h => hij h.symm
    simp [hki]
  · rw [if_neg hkj, vec16_get_set _ i k vi hi hk, vec16_get_replicate _ k hk]
    by_cases hki : k = i <;> simp [hki, hkj]

private theorem dot16_pair (k0Num32 : Vec16I) (i j : Nat) (vi vj : Int)
    (hi : i < 16) (hj : j < 16) (hij : i ≠ j) :
    dot16 (vec16OfEntries [(i, vi), (j, vj)]) k0Num32 =
      vi * k0Num32.getNat i + vj * k0Num32.getNat j := by
  rw [dot16_eq_sumInt16]
  have hterm : ∀ k, k < 16 →
      (vec16OfEntries [(i, vi), (j, vj)]).getNat k * k0Num32.getNat k =
        (if k = i then vi * k0Num32.getNat i else 0) +
        (if k = j then vj * k0Num32.getNat j else 0) := by
    intro k hk
    rw [vec16OfEntries_pair i j vi vj hi hj hij k hk]
    by_cases hki : k = i
    · subst hki; simp [hij]
    · by_cases hkj : k = j
      · subst hkj; simp [hki]
      · simp [hki, hkj]
  rw [sumInt_congr hterm, sumInt_add, sumInt_single 16 i _ hi, sumInt_single 16 j _ hj]

private theorem sort3_perm_mul (f : Nat → Int) (a b c : Nat) :
    let (x, y, z) := sort3 a b c
    f x * f y * f z = f a * f b * f c := by
  have h2 : ∀ p q, let (u, v) := sort2 p q; f u * f v = f p * f q := by
    intro p q; unfold sort2; by_cases h : p ≤ q <;> simp [h, Int.mul_comm]
  unfold sort3
  have h1 := h2 a b
  rcases hs1 : sort2 a b with ⟨x, y⟩; rw [hs1] at h1; dsimp only at h1 ⊢
  have h2' := h2 y c
  rcases hs2 : sort2 y c with ⟨y2, z⟩; rw [hs2] at h2'; dsimp only at h2' ⊢
  have h3 := h2 x y2
  rcases hs3 : sort2 x y2 with ⟨x2, y3⟩; rw [hs3] at h3; dsimp only at h3 ⊢
  calc f x2 * f y3 * f z
      = (f x * f y2) * f z := by rw [h3]
    _ = f x * (f y2 * f z) := by rw [Int.mul_assoc]
    _ = f x * (f y * f c) := by rw [h2']
    _ = (f x * f y) * f c := by rw [← Int.mul_assoc]
    _ = f a * f b * f c := by rw [h1]

private theorem sort4_perm_mul (f : Nat → Int) (a b c d : Nat) :
    let (w, x, y, z) := sort4 a b c d
    f w * f x * f y * f z = f a * f b * f c * f d := by
  have h2 : ∀ p q, let (u, v) := sort2 p q; f u * f v = f p * f q := by
    intro p q; unfold sort2; by_cases h : p ≤ q <;> simp [h, Int.mul_comm]
  unfold sort4
  have h1 := h2 a b
  have h2' := h2 c d
  rcases hs1 : sort2 a b with ⟨x0, x1⟩; rw [hs1] at h1; dsimp only at h1 ⊢
  rcases hs2 : sort2 c d with ⟨x2, x3⟩; rw [hs2] at h2'; dsimp only at h2' ⊢
  have h3 := h2 x0 x2
  have h4 := h2 x1 x3
  rcases hs3 : sort2 x0 x2 with ⟨y0, y2⟩; rw [hs3] at h3; dsimp only at h3 ⊢
  rcases hs4 : sort2 x1 x3 with ⟨y1, y3⟩; rw [hs4] at h4; dsimp only at h4 ⊢
  have h5 := h2 y1 y2
  rcases hs5 : sort2 y1 y2 with ⟨z1, z2⟩; rw [hs5] at h5; dsimp only at h5 ⊢
  calc f y0 * f z1 * f z2 * f y3
      = (f y0 * (f z1 * f z2)) * f y3 := by rw [Int.mul_assoc (f y0)]
    _ = (f y0 * (f y1 * f y2)) * f y3 := by rw [h5]
    _ = (f y0 * f y2) * (f y1 * f y3) := by
          rw [Int.mul_comm (f y1) (f y2), ← Int.mul_assoc (f y0), Int.mul_assoc (f y0 * f y2)]
    _ = (f x0 * f x2) * (f x1 * f x3) := by rw [h3, h4]
    _ = (f x0 * f x1) * (f x2 * f x3) := by
          rw [Int.mul_assoc (f x0), ← Int.mul_assoc (f x2), Int.mul_comm (f x2) (f x1),
              Int.mul_assoc (f x1), ← Int.mul_assoc (f x0)]
    _ = (f a * f b) * (f c * f d) := by rw [h1, h2']
    _ = f a * f b * f c * f d := by rw [← Int.mul_assoc]

private theorem addR8PairSign_spec {k0Num32 : Vec16I} {i j : Nat} {sgn : Int} {B : Nat}
    {st st' : BaseAcc} {R8L : List Vec16I}
    (hi : i < 16) (hj : j < 16) (hij : i < j) (hsgn : sgn = 1 ∨ sgn = -1)
    (hst : BaseAccRepr B st R8L [] k0Num32)
    (hstep : addR8PairSign k0Num32 i j sgn st = some st') :
    let v := vec16OfEntries [(i, 2), (j, 2 * sgn)]
    (dot16 v k0Num32) % 4 = 0 ∧
    BaseAccRepr (B + 5000000000000) st' (R8L ++ [v]) [] k0Num32 := by
  intro v
  have hv_get : ∀ k, k < 16 → v.getNat k = if k = i then 2 else if k = j then 2 * sgn else 0 :=
    vec16OfEntries_pair i j 2 (2 * sgn) hi hj (by omega)
  have hdot : dot16 v k0Num32 = 2 * k0Num32.getNat i + (2 * sgn) * k0Num32.getNat j :=
    dot16_pair k0Num32 i j 2 (2 * sgn) hi hj (by omega)
  unfold addR8PairSign at hstep
  dsimp only at hstep
  cases hph : phaseIdx8Nat (2 * k0Num32.getNat i + (2 * sgn) * k0Num32.getNat j) with
  | none => rw [hph] at hstep; cases hstep
  | some r =>
    rw [hph] at hstep; injection hstep with hst'_eq
    have hphV : phaseIdx8Nat (dot16 v k0Num32) = some r := by rw [hdot]; exact hph
    rcases phaseIdx8Nat_eq_phaseR8 hphV with ⟨hd4, hr8, hrEq⟩
    let rF : Fin 8 := ⟨r, hr8⟩
    have hw := w8_get_eq rF
    have hwb := w8_bounds r hr8
    have hr_val : phaseR8 k0Num32 v = rF := hrEq
    have hsgn_sq : sgn * sgn = 1 := by rcases hsgn with rfl | rfl <;> rfl
    have hsgn_abs : Int.natAbs sgn = 1 := by rcases hsgn with rfl | rfl <;> rfl
    have hsgn_cube : (2 * sgn) * (2 * sgn) * (2 * sgn) = 8 * sgn := by rcases hsgn with rfl | rfl <;> rfl
    have hsgn_4 : (2 * sgn) * (2 * sgn) * (2 * sgn) * (2 * sgn) = 16 := by rcases hsgn with rfl | rfl <;> rfl
    have h2sgn_sq : (2 * sgn) * (2 * sgn) = 4 := by rcases hsgn with rfl | rfl <;> rfl
    have hnatAbs_mul : ∀ (c x : Int), Int.natAbs (c * x) = Int.natAbs c * Int.natAbs x := Int.natAbs_mul
    rcases hst with ⟨hm0Sh, hgSh, hm0, hqab, ⟨g3T, g3O2, g3O3, hg3T, hg3O2, hg3O3, hg3Ev⟩,
      ⟨s4T, s4O2, s4O3, s4O4, hs4T, hs4O2, hs4O3, hs4O4, hs4Ev⟩⟩
    refine ⟨hd4, ?_⟩
    rw [← hst'_eq]
    unfold BaseAccRepr
    dsimp only
    -- Helper bounds on `swar16Add` increments (`≤ 5_000_000_000_000`):
    have hb_v0m : Int.natAbs (w8_0m.get r) ≤ 300000000000 := hwb.1
    have hb_v1m : Int.natAbs (w8_1m.get r) ≤ 300000000000 := hwb.2.1
    have hb_v2m : Int.natAbs (w8_2m.get r) ≤ 300000000000 := hwb.2.2.1
    have hb_v1p : Int.natAbs (w8_1p.get r) ≤ 300000000000 := hwb.2.2.2.2.1
    have hb_v2p : Int.natAbs (w8_2p.get r) ≤ 300000000000 := hwb.2.2.2.2.2
    have hmul_le : ∀ (c : Int) (x : Int) (k : Nat), Int.natAbs c ≤ k → Int.natAbs x ≤ 300000000000 →
        Int.natAbs (c * x) ≤ k * 300000000000 := fun c x k hc hx => by
      rw [hnatAbs_mul]; exact Nat.mul_le_mul hc hx
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · -- `m0Sh`
      unfold shellM0Sh at hm0Sh ⊢
      rw [foldl_add_int_append]; simp only [List.foldl_cons, List.foldl_nil, Int.zero_add, hr_val] at hm0Sh ⊢
      rw [hm0Sh, hw.2.2.2.1]; omega
    · -- `gSh`
      have h1 := SWAR16Repr_addInt (dB := 600000000000) hgSh hi (hmul_le 2 _ 2 (by decide) hb_v1p)
      have h2 := SWAR16Repr_addInt (dB := 600000000000) h1 hj
        (hmul_le (2 * sgn) _ 2 (by rcases hsgn with rfl | rfl <;> decide) hb_v1p)
      refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h2)
      intro a ha
      unfold shellGSh
      rw [foldl_add_int_append]; simp only [List.foldl_cons, List.foldl_nil, Int.zero_add, hr_val, hv_get a ha, ← hw.2.2.2.2.1]
      by_cases hai : a = i
      · subst a; simp only [↓reduceIte, show i ≠ j by omega, Int.add_zero]; rw [Int.mul_comm 2]
      · by_cases haj : a = j
        · subst a; simp only [hai, ↓reduceIte, Int.add_zero]; rw [Int.mul_comm (2 * sgn)]
        · simp [hai, haj]
    · -- `m0`
      intro p hp
      rw [vec16_get_modify _ j p _ hj hp]
      by_cases hpj : p = j
      · subst p
        rw [if_pos rfl, vec16_get_modify _ i j _ hi hj, if_neg (by omega)]
        have h1 := SWAR16Repr_addInt (dB := 1200000000000) (hm0 j hj) hj (hmul_le 4 _ 4 (by decide) hb_v0m)
        refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h1)
        intro q hq
        unfold shellM0
        rw [foldl_add_int_append]; simp only [List.foldl_cons, List.foldl_nil, Int.zero_add, hr_val]
        by_cases hjq : j ≤ q
        · simp only [hjq, ↓reduceIte, hv_get j hj, hv_get q hq, show j ≠ i by omega, ← hw.1]
          dsimp only [rF]
          by_cases hqj : q = j
          · subst q; simp only [↓reduceIte, show j ≠ i by omega]
            have : w8_0m.get r * (2 * sgn) * (2 * sgn) = 4 * w8_0m.get r := by
              rw [Int.mul_assoc, h2sgn_sq, Int.mul_comm]
            rw [this]; omega
          · simp [hqj, show q ≠ i by omega]
        · simp [hjq, show q ≠ j by omega]
      · rw [if_neg hpj, vec16_get_modify _ i p _ hi hp]
        by_cases hpi : p = i
        · subst p
          rw [if_pos rfl]
          have h1 := SWAR16Repr_addInt (dB := 1200000000000) (hm0 i hi) hi (hmul_le 4 _ 4 (by decide) hb_v0m)
          have h2 := SWAR16Repr_addInt (dB := 1200000000000) h1 hj
            (hmul_le (2 * (2 * sgn)) _ 4 (by rcases hsgn with rfl | rfl <;> decide) hb_v0m)
          refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h2)
          intro q hq
          unfold shellM0
          rw [foldl_add_int_append]; simp only [List.foldl_cons, List.foldl_nil, Int.zero_add, hr_val]
          by_cases hiq : i ≤ q
          · simp only [hiq, ↓reduceIte, hv_get i hi, hv_get q hq, ← hw.1]
            dsimp only [rF]
            by_cases hqi : q = i
            · subst q; simp only [↓reduceIte, show i ≠ j by omega, Int.add_zero]
              have : w8_0m.get r * 2 * 2 = 4 * w8_0m.get r := by rw [Int.mul_assoc, Int.mul_comm]; rfl
              rw [this]
            · by_cases hqj : q = j
              · subst q; simp only [hqi, ↓reduceIte, Int.add_zero]
                have : w8_0m.get r * 2 * (2 * sgn) = 2 * (2 * sgn) * w8_0m.get r := by
                  rw [Int.mul_assoc, Int.mul_comm (w8_0m.get r)]
                rw [this]
              · simp [hqi, hqj]
          · simp [hiq, show q ≠ i by omega, show q ≠ j by omega]
        · rw [if_neg hpi]
          refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hm0 p hp))
          intro q hq
          unfold shellM0
          rw [foldl_add_int_append]; simp only [List.foldl_cons, List.foldl_nil, Int.zero_add, hr_val]
          by_cases hpq : p ≤ q
          · simp [hpq, hv_get p hp, hpi, hpj]
          · simp [hpq]
    · -- `qab` (identical to `m0` with `w8_2p`!)
      intro p hp
      rw [vec16_get_modify _ j p _ hj hp]
      by_cases hpj : p = j
      · subst p
        rw [if_pos rfl, vec16_get_modify _ i j _ hi hj, if_neg (by omega)]
        have h1 := SWAR16Repr_addInt (dB := 1200000000000) (hqab j hj) hj (hmul_le 4 _ 4 (by decide) hb_v2p)
        refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h1)
        intro q hq
        unfold shellQab
        rw [foldl_add_int_append]; simp only [List.foldl_cons, List.foldl_nil, Int.zero_add, hr_val]
        by_cases hjq : j ≤ q
        · simp only [hjq, ↓reduceIte, hv_get j hj, hv_get q hq, show j ≠ i by omega, ← hw.2.2.2.2.2]
          dsimp only [rF]
          by_cases hqj : q = j
          · subst q; simp only [↓reduceIte, show j ≠ i by omega]
            have : w8_2p.get r * (2 * sgn) * (2 * sgn) = 4 * w8_2p.get r := by
              rw [Int.mul_assoc, h2sgn_sq, Int.mul_comm]
            rw [this]; omega
          · simp [hqj, show q ≠ i by omega]
        · simp [hjq, show q ≠ j by omega]
      · rw [if_neg hpj, vec16_get_modify _ i p _ hi hp]
        by_cases hpi : p = i
        · subst p
          rw [if_pos rfl]
          have h1 := SWAR16Repr_addInt (dB := 1200000000000) (hqab i hi) hi (hmul_le 4 _ 4 (by decide) hb_v2p)
          have h2 := SWAR16Repr_addInt (dB := 1200000000000) h1 hj
            (hmul_le (2 * (2 * sgn)) _ 4 (by rcases hsgn with rfl | rfl <;> decide) hb_v2p)
          refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h2)
          intro q hq
          unfold shellQab
          rw [foldl_add_int_append]; simp only [List.foldl_cons, List.foldl_nil, Int.zero_add, hr_val]
          by_cases hiq : i ≤ q
          · simp only [hiq, ↓reduceIte, hv_get i hi, hv_get q hq, ← hw.2.2.2.2.2]
            dsimp only [rF]
            by_cases hqi : q = i
            · subst q; simp only [↓reduceIte, show i ≠ j by omega, Int.add_zero]
              have : w8_2p.get r * 2 * 2 = 4 * w8_2p.get r := by rw [Int.mul_assoc, Int.mul_comm]; rfl
              rw [this]
            · by_cases hqj : q = j
              · subst q; simp only [hqi, ↓reduceIte, Int.add_zero]
                have : w8_2p.get r * 2 * (2 * sgn) = 2 * (2 * sgn) * w8_2p.get r := by
                  rw [Int.mul_assoc, Int.mul_comm (w8_2p.get r)]
                rw [this]
              · simp [hqi, hqj]
          · simp [hiq, show q ≠ i by omega, show q ≠ j by omega]
        · rw [if_neg hpi]
          refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hqab p hp))
          intro q hq
          unfold shellQab
          rw [foldl_add_int_append]; simp only [List.foldl_cons, List.foldl_nil, Int.zero_add, hr_val]
          by_cases hpq : p ≤ q
          · simp [hpq, hv_get p hp, hpi, hpj]
          · simp [hpq]
    · -- `g3`
      let dG3 (a b c : Nat) : Int :=
        if a = i ∧ b = i ∧ c = i then 8 * w8_1m.get r
        else if a = i ∧ b = i ∧ c = j then 4 * (2 * sgn) * w8_1m.get r
        else if a = i ∧ b = j ∧ c = j then 8 * w8_1m.get r
        else if a = j ∧ b = j ∧ c = j then (8 * sgn) * w8_1m.get r
        else 0
      refine ⟨fun a b c => g3T a b c + dG3 a b c, g3O2, g3O3, ?_,
        fun a ha => SWAR16Repr_mono (by omega) (hg3O2 a ha),
        SWAR16Repr_mono (by omega) hg3O3, ?_⟩
      · intro a b ha hb
        rw [vec16_get_modify _ j a _ hj ha]
        by_cases haj : a = j
        · subst a
          rw [if_pos rfl, vec16_get_modify _ i j _ hi hj, if_neg (by omega),
              vec16_get_modify _ j b _ hj hb]
          by_cases hbj : b = j
          · subst b; rw [if_pos rfl]
            have h1 := SWAR16Repr_addInt (dB := 2400000000000) (hg3T j j hj hj) hj
              (hmul_le (8 * sgn) _ 8 (by rcases hsgn with rfl | rfl <;> decide) hb_v1m)
            refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h1)
            intro c hc; dsimp only [dG3]
            by_cases hcj : c = j <;> simp [hcj, show j ≠ i by omega]
          · rw [if_neg hbj]
            refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hg3T j b hj hb))
            intro c _; dsimp only [dG3]; simp [hbj, show j ≠ i by omega]
        · rw [if_neg haj, vec16_get_modify _ i a _ hi ha]
          by_cases hai : a = i
          · subst a; rw [if_pos rfl, vec16_get_modify _ j b _ hj hb]
            by_cases hbj : b = j
            · subst b; rw [if_pos rfl, vec16_get_modify _ i j _ hi hj, if_neg (by omega)]
              have h1 := SWAR16Repr_addInt (dB := 2400000000000) (hg3T i j hi hj) hj
                (hmul_le 8 _ 8 (by decide) hb_v1m)
              refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h1)
              intro c _; dsimp only [dG3]
              by_cases hcj : c = j <;> simp [hcj, show j ≠ i by omega, show i ≠ j by omega]
            · rw [if_neg hbj, vec16_get_modify _ i b _ hi hb]
              by_cases hbi : b = i
              · subst b; rw [if_pos rfl]
                have h1 := SWAR16Repr_addInt (dB := 2400000000000) (hg3T i i hi hi) hi
                  (hmul_le 8 _ 8 (by decide) hb_v1m)
                have h2 := SWAR16Repr_addInt (dB := 2400000000000) h1 hj
                  (hmul_le (4 * (2 * sgn)) _ 8 (by rcases hsgn with rfl | rfl <;> decide) hb_v1m)
                refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h2)
                intro c _; dsimp only [dG3]
                by_cases hci : c = i
                · subst c; simp [show i ≠ j by omega]
                · by_cases hcj : c = j
                  · subst c; simp [hci, show i ≠ j by omega, show j ≠ i by omega]
                  · simp [hci, hcj, show i ≠ j by omega]
              · rw [if_neg hbi]
                refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hg3T i b hi hb))
                intro c _; dsimp only [dG3]; simp [hbi, hbj, show i ≠ j by omega]
          · rw [if_neg hai]
            refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hg3T a b ha hb))
            intro c _; dsimp only [dG3]; simp [hai, haj]
      · intro a1 a2 a3 ha1 ha2 ha3
        have hadd := evalG3Fields_add g3T dG3 g3O2 (fun _ _ => 0) g3O3 (fun _ => 0) a1 a2 a3
        have hzero : (fun p q => g3O2 p q + 0) = g3O2 ∧ (fun p => g3O3 p + 0) = g3O3 := by
          constructor <;> funext <;> simp
        rw [hzero.1, hzero.2] at hadd
        rw [hadd, hg3Ev a1 a2 a3 ha1 ha2 ha3]
        unfold shellG3
        rw [foldl_add_int_append]; simp only [List.foldl_cons, List.foldl_nil, Int.zero_add, hr_val, ← hw.2.1]
        have hperm := sort3_perm_mul (fun k => v.getNat k) a1 a2 a3
        have hbd := sort3_bounds ha1 ha2 ha3
        unfold evalG3Fields
        rcases hs3 : sort3 a1 a2 a3 with ⟨x, y, z⟩
        rw [hs3] at hperm hbd
        dsimp only at hperm hbd ⊢
        rcases hbd with ⟨hx, hy, hz, hxy, hyz⟩
        have hmul_eq : w8_1m.get r * v.getNat a1 * v.getNat a2 * v.getNat a3 =
            w8_1m.get r * (v.getNat x * v.getNat y * v.getNat z) := by
          rw [hperm]; simp only [Int.mul_assoc]
        rw [hmul_eq, hv_get x hx, hv_get y hy, hv_get z hz]
        -- Case split on whether `x, y, z` equal `i`, `j`, or neither (using `x ≤ y ≤ z` and `i < j`)
        by_cases hxi : x = i
        · subst x
          by_cases hyi : y = i
          · subst y
            by_cases hzi : z = i
            · subst z; dsimp only [dG3]; simp [show i ≠ j by omega]; rw [Int.mul_comm (w8_1m.get r)]
            · by_cases hzj : z = j
              · subst z; dsimp only [dG3]
                have hne : (j != i) = true := by simp [bne, beq_false_of_ne (by omega : j ≠ i)]
                simp [hne, show i ≠ j by omega, show j ≠ i by omega]
                rcases hsgn with rfl | rfl <;> omega
              · dsimp only [dG3]; simp [hzi, hzj, show i ≠ j by omega]
          · by_cases hyj : y = j
            · subst y
              by_cases hzj : z = j
              · subst z; dsimp only [dG3]
                have hne : (j != i) = true := by simp [bne, beq_false_of_ne (by omega : j ≠ i)]
                simp [hne, show i ≠ j by omega, show j ≠ i by omega]
                rcases hsgn with rfl | rfl <;> omega
              · dsimp only [dG3]; simp [hzj, show j ≠ i by omega, show z ≠ i by omega]
            · dsimp only [dG3]; simp [hyi, hyj, show i ≠ j by omega]
        · by_cases hxj : x = j
          · subst x
            by_cases hyj : y = j
            · subst y
              by_cases hzj : z = j
              · subst z; dsimp only [dG3]; simp [show j ≠ i by omega]
                rcases hsgn with rfl | rfl <;> omega
              · dsimp only [dG3]; simp [hzj, show j ≠ i by omega, show z ≠ i by omega]
            · dsimp only [dG3]; simp [hyj, show j ≠ i by omega, show y ≠ i by omega, show z ≠ i by omega]
          · dsimp only [dG3]; simp [hxi, hxj, show i ≠ j by omega]
    · -- `s4`
      let dS4 (a b c d : Nat) : Int :=
        if a = i ∧ b = i ∧ c = i ∧ d = i then 16 * w8_2m.get r
        else if a = i ∧ b = i ∧ c = i ∧ d = j then 8 * (2 * sgn) * w8_2m.get r
        else if a = i ∧ b = i ∧ c = j ∧ d = j then 16 * w8_2m.get r
        else if a = i ∧ b = j ∧ c = j ∧ d = j then 8 * (2 * sgn) * w8_2m.get r
        else if a = j ∧ b = j ∧ c = j ∧ d = j then 16 * w8_2m.get r
        else 0
      refine ⟨fun a b c d => s4T a b c d + dS4 a b c d, s4O2, s4O3, s4O4, ?_,
        fun a b ha hb => SWAR16Repr_mono (by omega) (hs4O2 a b ha hb),
        fun a ha => SWAR16Repr_mono (by omega) (hs4O3 a ha),
        SWAR16Repr_mono (by omega) hs4O4, ?_⟩
      · intro a b c ha hb hc
        rw [vec16_get_modify _ j a _ hj ha]
        by_cases haj : a = j
        · subst a; rw [if_pos rfl, vec16_get_modify _ i j _ hi hj, if_neg (by omega),
              vec16_get_modify _ j b _ hj hb]
          by_cases hbj : b = j
          · subst b; rw [if_pos rfl, vec16_get_modify _ j c _ hj hc]
            by_cases hcj : c = j
            · subst c; rw [if_pos rfl]
              have h1 := SWAR16Repr_addInt (dB := 4800000000000) (hs4T j j j hj hj hj) hj
                (hmul_le 16 _ 16 (by decide) hb_v2m)
              refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h1)
              intro d _; dsimp only [dS4]; by_cases hdj : d = j <;> simp [hdj, show j ≠ i by omega]
            · rw [if_neg hcj]
              refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hs4T j j c hj hj hc))
              intro d _; dsimp only [dS4]; simp [hcj, show j ≠ i by omega]
          · rw [if_neg hbj]
            refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hs4T j b c hj hb hc))
            intro d _; dsimp only [dS4]; simp [hbj, show j ≠ i by omega]
        · rw [if_neg haj, vec16_get_modify _ i a _ hi ha]
          by_cases hai : a = i
          · subst a; rw [if_pos rfl, vec16_get_modify _ j b _ hj hb]
            by_cases hbj : b = j
            · subst b; rw [if_pos rfl, vec16_get_modify _ i j _ hi hj, if_neg (by omega),
                  vec16_get_modify _ j c _ hj hc]
              by_cases hcj : c = j
              · subst c; rw [if_pos rfl]
                have h1 := SWAR16Repr_addInt (dB := 4800000000000) (hs4T i j j hi hj hj) hj
                  (hmul_le (8 * (2 * sgn)) _ 16 (by rcases hsgn with rfl | rfl <;> decide) hb_v2m)
                refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h1)
                intro d _; dsimp only [dS4]; by_cases hdj : d = j <;> simp [hdj, show j ≠ i by omega, show i ≠ j by omega]
              · rw [if_neg hcj]
                refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hs4T i j c hi hj hc))
                intro d _; dsimp only [dS4]; simp [hcj, show j ≠ i by omega, show i ≠ j by omega]
            · rw [if_neg hbj, vec16_get_modify _ i b _ hi hb]
              by_cases hbi : b = i
              · subst b; rw [if_pos rfl, vec16_get_modify _ j c _ hj hc]
                by_cases hcj : c = j
                · subst c; rw [if_pos rfl, vec16_get_modify _ i j _ hi hj, if_neg (by omega)]
                  have h1 := SWAR16Repr_addInt (dB := 4800000000000) (hs4T i i j hi hi hj) hj
                    (hmul_le 16 _ 16 (by decide) hb_v2m)
                  refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h1)
                  intro d _; dsimp only [dS4]; by_cases hdj : d = j <;> simp [hdj, show j ≠ i by omega, show i ≠ j by omega]
                · rw [if_neg hcj, vec16_get_modify _ i c _ hi hc]
                  by_cases hci : c = i
                  · subst c; rw [if_pos rfl]
                    have h2 := SWAR16Repr_addInt2 (dB := 4800000000000) (hs4T i i i hi hi hi) hi hj (by omega)
                      (hmul_le 16 _ 16 (by decide) hb_v2m)
                      (hmul_le (8 * (2 * sgn)) _ 16 (by rcases hsgn with rfl | rfl <;> decide) hb_v2m)
                    refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h2)
                    intro d _; dsimp only [dS4]
                    by_cases hdi : d = i
                    · subst d; simp [show i ≠ j by omega]
                    · by_cases hdj : d = j
                      · subst d; simp [hdi, show i ≠ j by omega, show j ≠ i by omega]
                      · simp [hdi, hdj, show i ≠ j by omega]
                  · rw [if_neg hci]
                    refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hs4T i i c hi hi hc))
                    intro d _; dsimp only [dS4]; simp [hci, hcj, show i ≠ j by omega]
              · rw [if_neg hbi]
                refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hs4T i b c hi hb hc))
                intro d _; dsimp only [dS4]; simp [hbi, hbj, show i ≠ j by omega]
          · rw [if_neg hai]
            refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hs4T a b c ha hb hc))
            intro d _; dsimp only [dS4]; simp [hai, haj]
      · intro a1 a2 a3 a4 ha1 ha2 ha3 ha4
        have hadd := evalS4Fields_add s4T dS4 s4O2 (fun _ _ _ => 0) s4O3 (fun _ _ => 0) s4O4 (fun _ => 0) a1 a2 a3 a4
        have hzero : (fun p q r => s4O2 p q r + 0) = s4O2 ∧ (fun p q => s4O3 p q + 0) = s4O3 ∧ (fun p => s4O4 p + 0) = s4O4 := by
          refine ⟨by funext; simp, by funext; simp, by funext; simp⟩
        rw [hzero.1, hzero.2.1, hzero.2.2] at hadd
        rw [hadd, hs4Ev a1 a2 a3 a4 ha1 ha2 ha3 ha4]
        unfold shellS4
        rw [foldl_add_int_append]; simp only [List.foldl_cons, List.foldl_nil, Int.zero_add, hr_val, ← hw.2.2.1]
        have hperm := sort4_perm_mul (fun k => v.getNat k) a1 a2 a3 a4
        have hbd := sort4_bounds ha1 ha2 ha3 ha4
        unfold evalS4Fields
        rcases hs4 : sort4 a1 a2 a3 a4 with ⟨w, x, y, z⟩
        rw [hs4] at hperm hbd
        dsimp only at hperm hbd ⊢
        rcases hbd with ⟨hw', hx, hy, hz, hwx, hxy, hyz⟩
        have hmul_eq : w8_2m.get r * v.getNat a1 * v.getNat a2 * v.getNat a3 * v.getNat a4 =
            w8_2m.get r * (v.getNat w * v.getNat x * v.getNat y * v.getNat z) := by
          rw [hperm]; simp only [Int.mul_assoc]
        rw [hmul_eq, hv_get w hw', hv_get x hx, hv_get y hy, hv_get z hz]
        have hne_ji : (j != i) = true := by simp [bne, beq_false_of_ne (by omega : j ≠ i)]
        by_cases hwi : w = i
        · subst w
          by_cases hxi : x = i
          · subst x
            by_cases hyi : y = i
            · subst y
              by_cases hzi : z = i
              · subst z; dsimp only [dS4]; simp [show i ≠ j by omega]; omega
              · by_cases hzj : z = j
                · subst z; dsimp only [dS4]; simp [hne_ji, show i ≠ j by omega, show j ≠ i by omega]
                  rcases hsgn with rfl | rfl <;> omega
                · dsimp only [dS4]; simp [hzi, hzj, show i ≠ j by omega]
            · by_cases hyj : y = j
              · subst y
                by_cases hzj : z = j
                · subst z; dsimp only [dS4]; simp [hne_ji, show i ≠ j by omega, show j ≠ i by omega]
                  rcases hsgn with rfl | rfl <;> omega
                · dsimp only [dS4]; simp [hzj, show j ≠ i by omega, show z ≠ i by omega]
              · dsimp only [dS4]; simp [hyi, hyj, show i ≠ j by omega]
          · by_cases hxj : x = j
            · subst x
              by_cases hyj : y = j
              · subst y
                by_cases hzj : z = j
                · subst z; dsimp only [dS4]; simp [hne_ji, show i ≠ j by omega, show j ≠ i by omega]
                  rcases hsgn with rfl | rfl <;> omega
                · dsimp only [dS4]; simp [hzj, show j ≠ i by omega, show z ≠ i by omega]
              · dsimp only [dS4]; simp [hyj, show j ≠ i by omega, show y ≠ i by omega, show z ≠ i by omega]
            · dsimp only [dS4]; simp [hxi, hxj, show i ≠ j by omega]
        · by_cases hwj : w = j
          · subst w
            by_cases hxj : x = j
            · subst x
              by_cases hyj : y = j
              · subst y
                by_cases hzj : z = j
                · subst z; dsimp only [dS4]; simp [show j ≠ i by omega]
                  rcases hsgn with rfl | rfl <;> omega
                · dsimp only [dS4]; simp [hzj, show j ≠ i by omega, show z ≠ i by omega]
              · dsimp only [dS4]; simp [hyj, show j ≠ i by omega, show y ≠ i by omega, show z ≠ i by omega]
            · dsimp only [dS4]; simp [hxj, show j ≠ i by omega, show x ≠ i by omega, show y ≠ i by omega, show z ≠ i by omega]
          · dsimp only [dS4]; simp [hwi, hwj, show i ≠ j by omega]

private def bw16R8Pairs : List Vec16I :=
  (List.range 16).flatMap fun i =>
    (List.range 16).flatMap fun j =>
      if decide (i < j) then
        [vec16OfEntries [(i, 2), (j, 2)], vec16OfEntries [(i, 2), (j, -2)]]
      else []

private theorem list_range16_drop (k : Nat) (hk : k < 16) :
    (List.range 16).drop k = k :: (List.range 16).drop (k + 1) := by
  revert k hk; decide +kernel

private theorem buildR8PairsLoopI_spec {k0Num32 : Vec16I} {st1 : BaseAcc}
    (h : buildR8PairsLoopI k0Num32 16 BaseAcc.empty = some st1) :
    (∀ v ∈ bw16R8Pairs, (dot16 v k0Num32) % 4 = 0) ∧
    BaseAccRepr (512 * 5000000000000) st1 bw16R8Pairs [] k0Num32 := by
  have hJ : ∀ (i : Nat) (hi : i < 16) (rem : Nat) (hrem : rem ≤ 16) (B : Nat)
      (st st' : BaseAcc) (R8L : List Vec16I),
      BaseAccRepr B st R8L [] k0Num32 →
      buildR8PairsLoopJ k0Num32 i rem st = some st' →
      let extra := ((List.range 16).drop (16 - rem)).flatMap fun j =>
        if decide (i < j) then [vec16OfEntries [(i, 2), (j, 2)], vec16OfEntries [(i, 2), (j, -2)]] else []
      (∀ v ∈ extra, (dot16 v k0Num32) % 4 = 0) ∧
      BaseAccRepr (B + (2 * rem) * 5000000000000) st' (R8L ++ extra) [] k0Num32 := by
    intro i hi rem
    induction rem with
    | zero =>
      intro _ B st st' R8L hst hEq
      unfold buildR8PairsLoopJ at hEq; injection hEq with he; subst he
      have hnil : (List.range 16).drop 16 = [] := rfl
      refine ⟨by simp [hnil], ?_⟩
      simpa [hnil] using hst
    | succ r ih =>
      intro hrem B st st' R8L hst hEq
      have hj : 16 - (r + 1) < 16 := by omega
      have hdrop : (List.range 16).drop (16 - (r + 1)) = (16 - (r + 1)) :: (List.range 16).drop (16 - r) := by
        rw [list_range16_drop (16 - (r + 1)) hj]; congr 2; omega
      unfold buildR8PairsLoopJ at hEq
      dsimp only at hEq
      by_cases hij : i < 16 - (r + 1)
      · simp only [decide_eq_true hij, ↓reduceIte] at hEq
        cases h1 : addR8PairSign k0Num32 i (16 - (r + 1)) 1 st with
        | none => rw [h1] at hEq; cases hEq
        | some stA =>
          rw [h1] at hEq; dsimp only at hEq
          cases h2 : addR8PairSign k0Num32 i (16 - (r + 1)) (-1) stA with
          | none => rw [h2] at hEq; cases hEq
          | some stB =>
            rw [h2] at hEq; dsimp only at hEq
            rcases addR8PairSign_spec hi hj hij (Or.inl rfl) hst h1 with ⟨hd1, hstA⟩
            rcases addR8PairSign_spec hi hj hij (Or.inr rfl) hstA h2 with ⟨hd2, hstB⟩
            rcases ih (by omega) _ stB st' _ hstB hEq with ⟨hdRest, hst'⟩
            dsimp only at hdRest hst' ⊢
            rw [hdrop, List.flatMap_cons, decide_eq_true hij, if_pos rfl]
            refine ⟨?_, ?_⟩
            · intro v hv
              rw [List.mem_append] at hv
              rcases hv with hv2 | hvR
              · simp only [List.mem_cons, List.not_mem_nil, or_false] at hv2
                rcases hv2 with rfl | rfl
                · simpa using hd1
                · simpa using hd2
              · exact hdRest v hvR
            · have heqL : (R8L ++ [vec16OfEntries [(i, 2), (16 - (r + 1), 2 * 1)]]) ++ [vec16OfEntries [(i, 2), (16 - (r + 1), 2 * -1)]] ++
                  ((List.range 16).drop (16 - r)).flatMap (fun j => if decide (i < j) then [vec16OfEntries [(i, 2), (j, 2)], vec16OfEntries [(i, 2), (j, -2)]] else []) =
                  R8L ++ ([vec16OfEntries [(i, 2), (16 - (r + 1), 2)], vec16OfEntries [(i, 2), (16 - (r + 1), -2)]] ++
                    ((List.range 16).drop (16 - r)).flatMap (fun j => if decide (i < j) then [vec16OfEntries [(i, 2), (j, 2)], vec16OfEntries [(i, 2), (j, -2)]] else [])) := by
                simp only [List.append_assoc, List.cons_append, List.nil_append]; rfl
              rw [heqL] at hst'
              have hB : B + 5000000000000 + 5000000000000 + 2 * r * 5000000000000 = B + 2 * (r + 1) * 5000000000000 := by omega
              rw [hB] at hst'; exact hst'
      · simp only [decide_eq_false hij, Bool.false_eq_true, ↓reduceIte] at hEq
        rcases ih (by omega) B st st' R8L hst hEq with ⟨hdRest, hst'⟩
        dsimp only at hdRest hst' ⊢
        rw [hdrop, List.flatMap_cons, decide_eq_false hij, if_neg (by decide), List.nil_append]
        refine ⟨hdRest, ?_⟩
        -- Monotonicity of bound inside `BaseAccRepr`:
        have hmono : ∀ {B1 B2 stX R8X R12X}, B1 ≤ B2 → BaseAccRepr B1 stX R8X R12X k0Num32 → BaseAccRepr B2 stX R8X R12X k0Num32 := by
          intro B1 B2 stX R8X R12X hle hR
          rcases hR with ⟨h1, h2, h3, h4, ⟨g3T, g3O2, g3O3, hg1, hg2, hg3, hg4⟩, ⟨s4T, s4O2, s4O3, s4O4, hs1, hs2, hs3, hs4, hs5⟩⟩
          exact ⟨h1, SWAR16Repr_mono hle h2, fun a ha => SWAR16Repr_mono hle (h3 a ha), fun a ha => SWAR16Repr_mono hle (h4 a ha),
            ⟨g3T, g3O2, g3O3, fun a b ha hb => SWAR16Repr_mono hle (hg1 a b ha hb), fun a ha => SWAR16Repr_mono hle (hg2 a ha), SWAR16Repr_mono hle hg3, hg4⟩,
            ⟨s4T, s4O2, s4O3, s4O4, fun a b c ha hb hc => SWAR16Repr_mono hle (hs1 a b c ha hb hc), fun a b ha hb => SWAR16Repr_mono hle (hs2 a b ha hb),
             fun a ha => SWAR16Repr_mono hle (hs3 a ha), SWAR16Repr_mono hle hs4, hs5⟩⟩
        exact hmono (by omega) hst'
  have hI : ∀ (rem : Nat) (hrem : rem ≤ 16) (B : Nat) (st st' : BaseAcc) (R8L : List Vec16I),
      BaseAccRepr B st R8L [] k0Num32 →
      buildR8PairsLoopI k0Num32 rem st = some st' →
      let extra := ((List.range 16).drop (16 - rem)).flatMap fun i =>
        (List.range 16).flatMap fun j =>
          if decide (i < j) then [vec16OfEntries [(i, 2), (j, 2)], vec16OfEntries [(i, 2), (j, -2)]] else []
      (∀ v ∈ extra, (dot16 v k0Num32) % 4 = 0) ∧
      BaseAccRepr (B + (32 * rem) * 5000000000000) st' (R8L ++ extra) [] k0Num32 := by
    intro rem
    induction rem with
    | zero =>
      intro _ B st st' R8L hst hEq
      unfold buildR8PairsLoopI at hEq; injection hEq with he; subst he
      have hnil : (List.range 16).drop 16 = [] := rfl
      refine ⟨by simp [hnil], ?_⟩
      simpa [hnil] using hst
    | succ r ih =>
      intro hrem B st st' R8L hst hEq
      have hi : 16 - (r + 1) < 16 := by omega
      have hdrop : (List.range 16).drop (16 - (r + 1)) = (16 - (r + 1)) :: (List.range 16).drop (16 - r) := by
        rw [list_range16_drop (16 - (r + 1)) hi]; congr 2; omega
      unfold buildR8PairsLoopI at hEq
      dsimp only at hEq
      cases h1 : buildR8PairsLoopJ k0Num32 (16 - (r + 1)) 16 st with
      | none => rw [h1] at hEq; cases hEq
      | some stA =>
        rw [h1] at hEq
        rcases hJ (16 - (r + 1)) hi 16 (Nat.le_refl 16) B st stA R8L hst h1 with ⟨hd1, hstA⟩
        rcases ih (by omega) _ stA st' _ hstA hEq with ⟨hd2, hst'⟩
        dsimp only at hd1 hstA hd2 hst' ⊢
        simp only [Nat.sub_self, List.drop_zero] at hd1 hstA
        rw [hdrop, List.flatMap_cons]
        refine ⟨?_, ?_⟩
        · intro v hv; rw [List.mem_append] at hv
          rcases hv with h1m | h2m
          · exact hd1 v h1m
          · exact hd2 v h2m
        · rw [List.append_assoc] at hst'
          have hB : B + 2 * 16 * 5000000000000 + 32 * r * 5000000000000 = B + 32 * (r + 1) * 5000000000000 := by omega
          rw [hB] at hst'; exact hst'
  have hres := hI 16 (Nat.le_refl 16) 0 BaseAcc.empty st1 [] (BaseAccRepr_empty k0Num32) h
  dsimp only at hres
  simp only [Nat.sub_self, List.drop_zero, List.nil_append, Nat.zero_add] at hres
  exact hres


/-! ##### 10.7.4 FWHT (`fwht8_spec`, `fwht64_spec`, `evalMat64R8_spec`, `evalMat128R12_spec`) & Outers -/

private def sBit (b t : Nat) : Int :=
  if (b / 2 ^ t) % 2 == 1 then -1 else 1

private theorem sBit_pm1 (b t : Nat) : sBit b t = 1 ∨ sBit b t = -1 := by
  unfold sBit; split
  · exact Or.inr rfl
  · exact Or.inl rfl

private def bitSel (m t : Nat) (s : Int) : Int :=
  if (m / 2 ^ t) % 2 == 1 then s else 1

private def maskProd (m : Nat) (s : Nat → Int) : Int :=
  bitSel m 0 (s 0) * bitSel m 1 (s 1) * bitSel m 2 (s 2) * bitSel m 3 (s 3) *
  bitSel m 4 (s 4) * bitSel m 5 (s 5) * bitSel m 6 (s 6) * bitSel m 7 (s 7)

private theorem maskProd_zero (s : Nat → Int) : maskProd 0 s = 1 := rfl

private theorem maskProd_flipBit (m t : Nat) (s : Nat → Int)
    (hm : m < 256) (ht : t < 8) (hs : ∀ u, u < 8 → s u = 1 ∨ s u = -1) :
    flipBit m (bit8 t) < 256 ∧
    maskProd (flipBit m (bit8 t)) s = maskProd m s * s t := by
  have hbit : ∀ (x : Fin 256) (u : Fin 8),
      flipBit x.val (bit8 u.val) < 256 ∧
      (∀ k : Fin 8, ((flipBit x.val (bit8 u.val)) / 2 ^ k.val) % 2 =
        if k.val = u.val then 1 - (x.val / 2 ^ u.val) % 2 else (x.val / 2 ^ k.val) % 2) := by
    decide +kernel
  rcases hbit ⟨m, hm⟩ ⟨t, ht⟩ with ⟨hlt, hbits⟩
  refine ⟨hlt, ?_⟩
  have hsel : ∀ k, k < 8 →
      bitSel (flipBit m (bit8 t)) k (s k) =
        if k = t then bitSel m t (s t) * s t else bitSel m k (s k) := by
    intro k hk
    unfold bitSel
    rw [hbits ⟨k, hk⟩]
    by_cases hkt : k = t
    · subst k; rw [if_pos rfl]
      rcases hs t ht with h1 | h1
      · rw [h1]
        have hpar : (m / 2 ^ t) % 2 = 0 ∨ (m / 2 ^ t) % 2 = 1 := by omega
        rcases hpar with h0 | h0 <;> simp [h0]
      · rw [h1]
        have hpar : (m / 2 ^ t) % 2 = 0 ∨ (m / 2 ^ t) % 2 = 1 := by omega
        rcases hpar with h0 | h0 <;> simp [h0]
    · rw [if_neg hkt, if_neg hkt]
  unfold maskProd
  rw [hsel 0 (by omega), hsel 1 (by omega), hsel 2 (by omega), hsel 3 (by omega),
      hsel 4 (by omega), hsel 5 (by omega), hsel 6 (by omega), hsel 7 (by omega)]
  have hcm : ∀ (a b c : Int), a * c * b = a * b * c := fun a b c => by
    rw [Int.mul_assoc, Int.mul_comm c b, ← Int.mul_assoc]
  let b0 := bitSel m 0 (s 0); let b1 := bitSel m 1 (s 1); let b2 := bitSel m 2 (s 2); let b3 := bitSel m 3 (s 3)
  let b4 := bitSel m 4 (s 4); let b5 := bitSel m 5 (s 5); let b6 := bitSel m 6 (s 6); let b7 := bitSel m 7 (s 7)
  match t with
  | 0 => simp only [↓reduceIte, show (1:Nat)≠0 by omega, show (2:Nat)≠0 by omega, show (3:Nat)≠0 by omega, show (4:Nat)≠0 by omega, show (5:Nat)≠0 by omega, show (6:Nat)≠0 by omega, show (7:Nat)≠0 by omega]; rw [hcm b0 b1, hcm _ b2, hcm _ b3, hcm _ b4, hcm _ b5, hcm _ b6, hcm _ b7]
  | 1 => simp only [↓reduceIte, show (0:Nat)≠1 by omega, show (2:Nat)≠1 by omega, show (3:Nat)≠1 by omega, show (4:Nat)≠1 by omega, show (5:Nat)≠1 by omega, show (6:Nat)≠1 by omega, show (7:Nat)≠1 by omega]; rw [← Int.mul_assoc b0, hcm _ b2, hcm _ b3, hcm _ b4, hcm _ b5, hcm _ b6, hcm _ b7]
  | 2 => simp only [↓reduceIte, show (0:Nat)≠2 by omega, show (1:Nat)≠2 by omega, show (3:Nat)≠2 by omega, show (4:Nat)≠2 by omega, show (5:Nat)≠2 by omega, show (6:Nat)≠2 by omega, show (7:Nat)≠2 by omega]; rw [← Int.mul_assoc (b0 * b1), hcm _ b3, hcm _ b4, hcm _ b5, hcm _ b6, hcm _ b7]
  | 3 => simp only [↓reduceIte, show (0:Nat)≠3 by omega, show (1:Nat)≠3 by omega, show (2:Nat)≠3 by omega, show (4:Nat)≠3 by omega, show (5:Nat)≠3 by omega, show (6:Nat)≠3 by omega, show (7:Nat)≠3 by omega]; rw [← Int.mul_assoc (b0 * b1 * b2), hcm _ b4, hcm _ b5, hcm _ b6, hcm _ b7]
  | 4 => simp only [↓reduceIte, show (0:Nat)≠4 by omega, show (1:Nat)≠4 by omega, show (2:Nat)≠4 by omega, show (3:Nat)≠4 by omega, show (5:Nat)≠4 by omega, show (6:Nat)≠4 by omega, show (7:Nat)≠4 by omega]; rw [← Int.mul_assoc (b0 * b1 * b2 * b3), hcm _ b5, hcm _ b6, hcm _ b7]
  | 5 => simp only [↓reduceIte, show (0:Nat)≠5 by omega, show (1:Nat)≠5 by omega, show (2:Nat)≠5 by omega, show (3:Nat)≠5 by omega, show (4:Nat)≠5 by omega, show (6:Nat)≠5 by omega, show (7:Nat)≠5 by omega]; rw [← Int.mul_assoc (b0 * b1 * b2 * b3 * b4), hcm _ b6, hcm _ b7]
  | 6 => simp only [↓reduceIte, show (0:Nat)≠6 by omega, show (1:Nat)≠6 by omega, show (2:Nat)≠6 by omega, show (3:Nat)≠6 by omega, show (4:Nat)≠6 by omega, show (5:Nat)≠6 by omega, show (7:Nat)≠6 by omega]; rw [← Int.mul_assoc (b0 * b1 * b2 * b3 * b4 * b5), hcm _ b7]
  | 7 => simp only [↓reduceIte, show (0:Nat)≠7 by omega, show (1:Nat)≠7 by omega, show (2:Nat)≠7 by omega, show (3:Nat)≠7 by omega, show (4:Nat)≠7 by omega, show (5:Nat)≠7 by omega, show (6:Nat)≠7 by omega]; rw [← Int.mul_assoc]
  | _ + 8 => omega

private theorem maskProd_bit8 (t : Nat) (s : Nat → Int)
    (ht : t < 8) (hs : ∀ u, u < 8 → s u = 1 ∨ s u = -1) :
    bit8 t < 256 ∧ maskProd (bit8 t) s = s t := by
  have hf : flipBit 0 (bit8 t) = bit8 t := by revert t ht; decide +kernel
  have h := maskProd_flipBit 0 t s (by omega) ht hs
  rw [hf, maskProd_zero, Int.one_mul] at h
  exact h

private def chi3 (idx j : Nat) : Int :=
  bitSel idx 0 (sBit j 0) * bitSel idx 1 (sBit j 1) * bitSel idx 2 (sBit j 2)

private def chi6 (idx6 b : Nat) : Int :=
  chi3 (idx6 / 8) (b / 8) * chi3 (idx6 % 8) (b % 8)

private theorem chi6_eq_bits (idx6 b : Nat) (hi : idx6 < 64) (hb : b < 64) :
    chi6 idx6 b =
      bitSel idx6 0 (sBit b 0) * bitSel idx6 1 (sBit b 1) * bitSel idx6 2 (sBit b 2) *
      bitSel idx6 3 (sBit b 3) * bitSel idx6 4 (sBit b 4) * bitSel idx6 5 (sBit b 5) := by
  have h3 : ∀ (x y : Nat), x < 64 → y < 64 →
      (x / 8) % 2 = (x / 8) % 2 ∧ (x / 8) / 2 % 2 = (x / 16) % 2 ∧ (x / 8) / 4 % 2 = (x / 32) % 2 ∧
      (x % 8) % 2 = x % 2 ∧ (x % 8) / 2 % 2 = (x / 2) % 2 ∧ (x % 8) / 4 % 2 = (x / 4) % 2 ∧
      (y / 8) % 2 = (y / 8) % 2 ∧ (y / 8) / 2 % 2 = (y / 16) % 2 ∧ (y / 8) / 4 % 2 = (y / 32) % 2 ∧
      (y % 8) % 2 = y % 2 ∧ (y % 8) / 2 % 2 = (y / 2) % 2 ∧ (y % 8) / 4 % 2 = (y / 4) % 2 := by
    intro x y _ _; refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩
  rcases h3 idx6 b hi hb with ⟨h1, h2, h3a, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩
  unfold chi6 chi3 bitSel sBit
  simp only [Nat.pow_zero, Nat.pow_one, Nat.div_one, show (2:Nat)^2 = 4 from rfl, show (2:Nat)^3 = 8 from rfl,
    show (2:Nat)^4 = 16 from rfl, show (2:Nat)^5 = 32 from rfl,
    h1, h2, h3a, h4, h5, h6, h7, h8, h9, h10, h11, h12]
  rw [Int.mul_comm (if (idx6 / 8) % 2 == 1 then if (b / 8) % 2 == 1 then -1 else 1 else 1)]
  -- Rearrange 6 commutative factors cleanly:
  generalize (if idx6 % 2 == 1 then if b % 2 == 1 then (-1 : Int) else 1 else 1) = a0
  generalize (if (idx6 / 2) % 2 == 1 then if (b / 2) % 2 == 1 then (-1 : Int) else 1 else 1) = a1
  generalize (if (idx6 / 4) % 2 == 1 then if (b / 4) % 2 == 1 then (-1 : Int) else 1 else 1) = a2
  generalize (if (idx6 / 8) % 2 == 1 then if (b / 8) % 2 == 1 then (-1 : Int) else 1 else 1) = a3
  generalize (if (idx6 / 16) % 2 == 1 then if (b / 16) % 2 == 1 then (-1 : Int) else 1 else 1) = a4
  generalize (if (idx6 / 32) % 2 == 1 then if (b / 32) % 2 == 1 then (-1 : Int) else 1 else 1) = a5
  rw [Int.mul_comm (a4 * a3 * a5) (a0 * a1 * a2), Int.mul_comm a4 a3]
  simp only [Int.mul_assoc]

private theorem fwht8_spec {B : Nat} (v : Vec8 P2) (f : Nat → Nat → Int)
    (hv : ∀ j, j < 8 → P2Repr B (v.get j) (f j)) :
    ∀ idx, idx < 8 → P2Repr (8 * B) ((fwht8 v).get idx) (fun r => sumInt 8 (fun j => chi3 idx j * f j r)) := by
  have hv0 := hv 0 (by omega); have hv1 := hv 1 (by omega)
  have hv2 := hv 2 (by omega); have hv3 := hv 3 (by omega)
  have hv4 := hv 4 (by omega); have hv5 := hv 5 (by omega)
  have hv6 := hv 6 (by omega); have hv7 := hv 7 (by omega)
  dsimp only [Vec8.get] at hv0 hv1 hv2 hv3 hv4 hv5 hv6 hv7
  have hs0 := P2Repr_add hv0 hv1; have hd0 := P2Repr_sub hv0 hv1
  have hs1 := P2Repr_add hv2 hv3; have hd1 := P2Repr_sub hv2 hv3
  have hs2 := P2Repr_add hv4 hv5; have hd2 := P2Repr_sub hv4 hv5
  have hs3 := P2Repr_add hv6 hv7; have hd3 := P2Repr_sub hv6 hv7
  have ht0 := P2Repr_add hs0 hs1; have ht2 := P2Repr_sub hs0 hs1
  have ht1 := P2Repr_add hd0 hd1; have ht3 := P2Repr_sub hd0 hd1
  have ht4 := P2Repr_add hs2 hs3; have ht6 := P2Repr_sub hs2 hs3
  have ht5 := P2Repr_add hd2 hd3; have ht7 := P2Repr_sub hd2 hd3
  intro idx hidx
  have h8B : B + B + (B + B) + (B + B + (B + B)) ≤ 8 * B := by omega
  have hsum8I : ∀ g : Nat → Int, sumInt 8 g =
      g 0 + g 1 + g 2 + g 3 + g 4 + g 5 + g 6 + g 7 := fun _ => by
    simp only [sumInt, Int.zero_add]
  unfold fwht8
  match idx with
  | 0 => refine P2Repr_mono h8B (P2Repr_congr (fun r _ => by rw [hsum8I]; dsimp [chi3, bitSel, sBit]; omega) (P2Repr_add ht0 ht4))
  | 1 => refine P2Repr_mono h8B (P2Repr_congr (fun r _ => by rw [hsum8I]; dsimp [chi3, bitSel, sBit]; omega) (P2Repr_add ht1 ht5))
  | 2 => refine P2Repr_mono h8B (P2Repr_congr (fun r _ => by rw [hsum8I]; dsimp [chi3, bitSel, sBit]; omega) (P2Repr_add ht2 ht6))
  | 3 => refine P2Repr_mono h8B (P2Repr_congr (fun r _ => by rw [hsum8I]; dsimp [chi3, bitSel, sBit]; omega) (P2Repr_add ht3 ht7))
  | 4 => refine P2Repr_mono h8B (P2Repr_congr (fun r _ => by rw [hsum8I]; dsimp [chi3, bitSel, sBit]; omega) (P2Repr_sub ht0 ht4))
  | 5 => refine P2Repr_mono h8B (P2Repr_congr (fun r _ => by rw [hsum8I]; dsimp [chi3, bitSel, sBit]; omega) (P2Repr_sub ht1 ht5))
  | 6 => refine P2Repr_mono h8B (P2Repr_congr (fun r _ => by rw [hsum8I]; dsimp [chi3, bitSel, sBit]; omega) (P2Repr_sub ht2 ht6))
  | 7 => refine P2Repr_mono h8B (P2Repr_congr (fun r _ => by rw [hsum8I]; dsimp [chi3, bitSel, sBit]; omega) (P2Repr_sub ht3 ht7))
  | _ + 8 => omega

private theorem sumInt_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumInt n (fun k => c * f k) = c * sumInt n f := by
  induction n with
  | zero => simp [sumInt]
  | succ m ih => rw [sumInt_succ, sumInt_succ, ih, Int.mul_add]

private theorem sumInt_mul_right (n : Nat) (c : Int) (f : Nat → Int) :
    sumInt n (fun k => f k * c) = sumInt n f * c := by
  induction n with
  | zero => simp [sumInt]
  | succ m ih => rw [sumInt_succ, sumInt_succ, ih, Int.add_mul]

private theorem sumInt_64_eq_8x8 (f : Nat → Int) :
    sumInt 64 f = sumInt 8 (fun r => sumInt 8 (fun c => f (8 * r + c))) := by
  have h : ∀ m, sumInt (8 * m) f = sumInt m (fun r => sumInt 8 (fun c => f (8 * r + c))) := by
    intro m; induction m with
    | zero => rfl
    | succ k ih => rw [Nat.mul_succ, sumInt_add_split (8 * k) 8, ih]; rfl
  exact h 8

private theorem addVec8P2_get (a b : Vec8 P2) (c : Nat) (hc : c < 8) :
    (addVec8P2 a b).get c = ⟨(a.get c).p + (b.get c).p, (a.get c).n + (b.get c).n⟩ := by
  match c with
  | 0|1|2|3|4|5|6|7 => rfl
  | _ + 8 => omega

private theorem subVec8P2_get (a b : Vec8 P2) (c : Nat) (hc : c < 8) :
    (subVec8P2 a b).get c = ⟨(a.get c).p + (b.get c).n, (a.get c).n + (b.get c).p⟩ := by
  match c with
  | 0|1|2|3|4|5|6|7 => rfl
  | _ + 8 => omega

private theorem fwht64_spec (m : Vec8 (Vec8 P2)) (f : Nat → Nat → Int)
    (hm : ∀ b, b < 64 → P2Repr 1 ((m.get (b / 8)).get (b % 8)) (f b)) :
    ∀ idx6, idx6 < 64 →
      P2Repr 64 (((fwht64 m).get (idx6 / 8)).get (idx6 % 8))
        (fun r => sumInt 64 (fun b => chi6 idx6 b * f b r)) := by
  intro idx6 hi6
  let rIdx := idx6 / 8
  let cIdx := idx6 % 8
  have hrIdx : rIdx < 8 := by omega
  have hcIdx : cIdx < 8 := by omega
  -- Column `cIdx` after row-wise `fwht8`!
  let col : Vec8 P2 :=
    ⟨(fwht8 m.e0).get cIdx, (fwht8 m.e1).get cIdx, (fwht8 m.e2).get cIdx, (fwht8 m.e3).get cIdx,
     (fwht8 m.e4).get cIdx, (fwht8 m.e5).get cIdx, (fwht8 m.e6).get cIdx, (fwht8 m.e7).get cIdx⟩
  have hcol_eq : ((fwht64 m).get rIdx).get cIdx = (fwht8 col).get rIdx := by
    have ha := fun a b => addVec8P2_get a b cIdx hcIdx
    have hs := fun a b => subVec8P2_get a b cIdx hcIdx
    have h1 : ∀ (x0 x1 x2 x3 x4 x5 x6 x7 : Vec8 P2),
        let s0 := addVec8P2 x0 x1; let d0 := subVec8P2 x0 x1
        let s1 := addVec8P2 x2 x3; let d1 := subVec8P2 x2 x3
        let s2 := addVec8P2 x4 x5; let d2 := subVec8P2 x4 x5
        let s3 := addVec8P2 x6 x7; let d3 := subVec8P2 x6 x7
        let t0 := addVec8P2 s0 s1; let t2 := subVec8P2 s0 s1
        let t1 := addVec8P2 d0 d1; let t3 := subVec8P2 d0 d1
        let t4 := addVec8P2 s2 s3; let t6 := subVec8P2 s2 s3
        let t5 := addVec8P2 d2 d3; let t7 := subVec8P2 d2 d3
        ((⟨addVec8P2 t0 t4, addVec8P2 t1 t5, addVec8P2 t2 t6, addVec8P2 t3 t7,
           subVec8P2 t0 t4, subVec8P2 t1 t5, subVec8P2 t2 t6, subVec8P2 t3 t7⟩ : Vec8 (Vec8 P2)).get rIdx).get cIdx =
        (fwht8 ⟨x0.get cIdx, x1.get cIdx, x2.get cIdx, x3.get cIdx,
                x4.get cIdx, x5.get cIdx, x6.get cIdx, x7.get cIdx⟩).get rIdx := by
      intro x0 x1 x2 x3 x4 x5 x6 x7
      dsimp only
      have hr : ∀ {α : Type} (y0 y1 y2 y3 y4 y5 y6 y7 : α),
          (⟨y0, y1, y2, y3, y4, y5, y6, y7⟩ : Vec8 α).get 0 = y0 ∧
          (⟨y0, y1, y2, y3, y4, y5, y6, y7⟩ : Vec8 α).get 1 = y1 ∧
          (⟨y0, y1, y2, y3, y4, y5, y6, y7⟩ : Vec8 α).get 2 = y2 ∧
          (⟨y0, y1, y2, y3, y4, y5, y6, y7⟩ : Vec8 α).get 3 = y3 ∧
          (⟨y0, y1, y2, y3, y4, y5, y6, y7⟩ : Vec8 α).get 4 = y4 ∧
          (⟨y0, y1, y2, y3, y4, y5, y6, y7⟩ : Vec8 α).get 5 = y5 ∧
          (⟨y0, y1, y2, y3, y4, y5, y6, y7⟩ : Vec8 α).get 6 = y6 ∧
          (⟨y0, y1, y2, y3, y4, y5, y6, y7⟩ : Vec8 α).get 7 = y7 :=
        fun _ _ _ _ _ _ _ _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
      match rIdx with
      | 0 => unfold fwht8; dsimp only; rw [(hr _ _ _ _ _ _ _ _).1, (hr _ _ _ _ _ _ _ _).1]; simp only [ha, hs]
      | 1 => unfold fwht8; dsimp only; rw [(hr _ _ _ _ _ _ _ _).2.1, (hr _ _ _ _ _ _ _ _).2.1]; simp only [ha, hs]
      | 2 => unfold fwht8; dsimp only; rw [(hr _ _ _ _ _ _ _ _).2.2.1, (hr _ _ _ _ _ _ _ _).2.2.1]; simp only [ha, hs]
      | 3 => unfold fwht8; dsimp only; rw [(hr _ _ _ _ _ _ _ _).2.2.2.1, (hr _ _ _ _ _ _ _ _).2.2.2.1]; simp only [ha, hs]
      | 4 => unfold fwht8; dsimp only; rw [(hr _ _ _ _ _ _ _ _).2.2.2.2.1, (hr _ _ _ _ _ _ _ _).2.2.2.2.1]; simp only [ha, hs]
      | 5 => unfold fwht8; dsimp only; rw [(hr _ _ _ _ _ _ _ _).2.2.2.2.2.1, (hr _ _ _ _ _ _ _ _).2.2.2.2.2.1]; simp only [ha, hs]
      | 6 => unfold fwht8; dsimp only; rw [(hr _ _ _ _ _ _ _ _).2.2.2.2.2.2.1, (hr _ _ _ _ _ _ _ _).2.2.2.2.2.2.1]; simp only [ha, hs]
      | 7 => unfold fwht8; dsimp only; rw [(hr _ _ _ _ _ _ _ _).2.2.2.2.2.2.2, (hr _ _ _ _ _ _ _ _).2.2.2.2.2.2.2]; simp only [ha, hs]
      | _ + 8 => omega
    exact h1 (fwht8 m.e0) (fwht8 m.e1) (fwht8 m.e2) (fwht8 m.e3) (fwht8 m.e4) (fwht8 m.e5) (fwht8 m.e6) (fwht8 m.e7)
  have hcol_repr : ∀ i, i < 8 →
      P2Repr 8 (col.get i) (fun r => sumInt 8 (fun c => chi3 cIdx c * f (8 * i + c) r)) := by
    intro i hi
    have hrow : ∀ c, c < 8 → P2Repr 1 ((m.get i).get c) (fun r => f (8 * i + c) r) := by
      intro c hc
      have hb := hm (8 * i + c) (by omega)
      have hd : (8 * i + c) / 8 = i := by omega
      have hmo : (8 * i + c) % 8 = c := by omega
      rw [hd, hmo] at hb; exact hb
    have hfw := fwht8_spec (m.get i) (fun c r => f (8 * i + c) r) hrow cIdx hcIdx
    have hget : col.get i = (fwht8 (m.get i)).get cIdx := by
      match i with | 0|1|2|3|4|5|6|7 => rfl | _ + 8 => omega
    rw [hget]; exact hfw
  have hfinal := fwht8_spec col (fun i r => sumInt 8 (fun c => chi3 cIdx c * f (8 * i + c) r)) hcol_repr rIdx hrIdx
  rw [hcol_eq]
  refine P2Repr_congr ?_ hfinal
  intro r _
  rw [sumInt_64_eq_8x8]
  apply sumInt_congr; intro i hi
  rw [← sumInt_mul_left]
  apply sumInt_congr; intro c hc
  unfold chi6
  have hd : (8 * i + c) / 8 = i := by omega
  have hmo : (8 * i + c) % 8 = c := by omega
  rw [hd, hmo, Int.mul_assoc]

private def phaseDot64 (s0 kA kB kC kD kE kF kLast : Int) (b : Nat) : Int :=
  let sA := sBit b 0; let sB := sBit b 1; let sC := sBit b 2
  let sD := sBit b 3; let sE := sBit b 4; let sF := sBit b 5
  s0 + sA * kA + sB * kB + sC * kC + sD * kD + sE * kE + sF * kF + (sA * sB * sC * sD * sE * sF) * kLast

private theorem buildMat64Phase_spec {s0 kA kB kC kD kE kF kLast : Int} {m : Vec8 (Vec8 P2)}
    (h : buildMat64Phase s0 kA kB kC kD kE kF kLast = some m) :
    ∀ b, b < 64 →
      ∃ r, r < 8 ∧ phaseIdx8Nat (phaseDot64 s0 kA kB kC kD kE kF kLast b) = some r ∧
        P2Repr 1 ((m.get (b / 8)).get (b % 8)) (fun k => if k = r then 1 else 0) := by
  have hrow : ∀ {base kLast' : Int} {row : Vec8 P2} (hr : mkRow8Phase base kA kB kC kLast' = some row)
      (c : Nat) (hc : c < 8),
      let sA := sBit c 0; let sB := sBit c 1; let sC := sBit c 2
      ∃ r, r < 8 ∧ phaseIdx8Nat (base + sA * kA + sB * kB + sC * kC + (sA * sB * sC) * kLast') = some r ∧
        P2Repr 1 (row.get c) (fun k => if k = r then 1 else 0) := by
    intro base kLast' row hr c hc
    unfold mkRow8Phase at hr
    cases h0 : phaseIdx8Nat (base + kA + kB + kC + kLast') with | none => simp [h0] at hr | some r0 =>
    cases h1 : phaseIdx8Nat (base - kA + kB + kC - kLast') with | none => simp [h0, h1] at hr | some r1 =>
    cases h2 : phaseIdx8Nat (base + kA - kB + kC - kLast') with | none => simp [h0, h1, h2] at hr | some r2 =>
    cases h3 : phaseIdx8Nat (base - kA - kB + kC + kLast') with | none => simp [h0, h1, h2, h3] at hr | some r3 =>
    cases h4 : phaseIdx8Nat (base + kA + kB - kC - kLast') with | none => simp [h0, h1, h2, h3, h4] at hr | some r4 =>
    cases h5 : phaseIdx8Nat (base - kA + kB - kC + kLast') with | none => simp [h0, h1, h2, h3, h4, h5] at hr | some r5 =>
    cases h6 : phaseIdx8Nat (base + kA - kB - kC + kLast') with | none => simp [h0, h1, h2, h3, h4, h5, h6] at hr | some r6 =>
    cases h7 : phaseIdx8Nat (base - kA - kB - kC - kLast') with | none => simp [h0, h1, h2, h3, h4, h5, h6, h7] at hr | some r7 =>
    simp only [h0, h1, h2, h3, h4, h5, h6, h7] at hr
    injection hr with hrow_eq; subst hrow_eq
    match c with
    | 0 => refine ⟨r0, (phaseIdx8Nat_spec h0).2.1, ?_, P2Repr_lane r0 (phaseIdx8Nat_spec h0).2.1⟩; rw [← h0]; congr 1; dsimp [sBit]; omega
    | 1 => refine ⟨r1, (phaseIdx8Nat_spec h1).2.1, ?_, P2Repr_lane r1 (phaseIdx8Nat_spec h1).2.1⟩; rw [← h1]; congr 1; dsimp [sBit]; omega
    | 2 => refine ⟨r2, (phaseIdx8Nat_spec h2).2.1, ?_, P2Repr_lane r2 (phaseIdx8Nat_spec h2).2.1⟩; rw [← h2]; congr 1; dsimp [sBit]; omega
    | 3 => refine ⟨r3, (phaseIdx8Nat_spec h3).2.1, ?_, P2Repr_lane r3 (phaseIdx8Nat_spec h3).2.1⟩; rw [← h3]; congr 1; dsimp [sBit]; omega
    | 4 => refine ⟨r4, (phaseIdx8Nat_spec h4).2.1, ?_, P2Repr_lane r4 (phaseIdx8Nat_spec h4).2.1⟩; rw [← h4]; congr 1; dsimp [sBit]; omega
    | 5 => refine ⟨r5, (phaseIdx8Nat_spec h5).2.1, ?_, P2Repr_lane r5 (phaseIdx8Nat_spec h5).2.1⟩; rw [← h5]; congr 1; dsimp [sBit]; omega
    | 6 => refine ⟨r6, (phaseIdx8Nat_spec h6).2.1, ?_, P2Repr_lane r6 (phaseIdx8Nat_spec h6).2.1⟩; rw [← h6]; congr 1; dsimp [sBit]; omega
    | 7 => refine ⟨r7, (phaseIdx8Nat_spec h7).2.1, ?_, P2Repr_lane r7 (phaseIdx8Nat_spec h7).2.1⟩; rw [← h7]; congr 1; dsimp [sBit]; omega
    | _ + 8 => omega
  unfold buildMat64Phase at h
  cases hm0 : mkRow8Phase (s0 + kD + kE + kF) kA kB kC kLast with | none => simp [hm0] at h | some m0 =>
  cases hm1 : mkRow8Phase (s0 - kD + kE + kF) kA kB kC (-kLast) with | none => simp [hm0, hm1] at h | some m1 =>
  cases hm2 : mkRow8Phase (s0 + kD - kE + kF) kA kB kC (-kLast) with | none => simp [hm0, hm1, hm2] at h | some m2 =>
  cases hm3 : mkRow8Phase (s0 - kD - kE + kF) kA kB kC kLast with | none => simp [hm0, hm1, hm2, hm3] at h | some m3 =>
  cases hm4 : mkRow8Phase (s0 + kD + kE - kF) kA kB kC (-kLast) with | none => simp [hm0, hm1, hm2, hm3, hm4] at h | some m4 =>
  cases hm5 : mkRow8Phase (s0 - kD + kE - kF) kA kB kC kLast with | none => simp [hm0, hm1, hm2, hm3, hm4, hm5] at h | some m5 =>
  cases hm6 : mkRow8Phase (s0 + kD - kE - kF) kA kB kC kLast with | none => simp [hm0, hm1, hm2, hm3, hm4, hm5, hm6] at h | some m6 =>
  cases hm7 : mkRow8Phase (s0 - kD - kE - kF) kA kB kC (-kLast) with | none => simp [hm0, hm1, hm2, hm3, hm4, hm5, hm6, hm7] at h | some m7 =>
  simp only [hm0, hm1, hm2, hm3, hm4, hm5, hm6, hm7] at h
  injection h with hm_eq; subst hm_eq
  intro b hb
  have hc8 : b % 8 < 8 := by omega
  have hs0 : sBit b 0 = sBit (b % 8) 0 := by unfold sBit; rw [show b / 2 ^ 0 % 2 = (b % 8) / 2 ^ 0 % 2 by omega]
  have hs1 : sBit b 1 = sBit (b % 8) 1 := by unfold sBit; rw [show b / 2 ^ 1 % 2 = (b % 8) / 2 ^ 1 % 2 by omega]
  have hs2 : sBit b 2 = sBit (b % 8) 2 := by unfold sBit; rw [show b / 2 ^ 2 % 2 = (b % 8) / 2 ^ 2 % 2 by omega]
  have hs3 : sBit b 3 = sBit (b / 8) 0 := by unfold sBit; rw [show b / 2 ^ 3 % 2 = (b / 8) / 2 ^ 0 % 2 by omega]
  have hs4 : sBit b 4 = sBit (b / 8) 1 := by unfold sBit; rw [show b / 2 ^ 4 % 2 = (b / 8) / 2 ^ 1 % 2 by omega]
  have hs5 : sBit b 5 = sBit (b / 8) 2 := by unfold sBit; rw [show b / 2 ^ 5 % 2 = (b / 8) / 2 ^ 2 % 2 by omega]
  have hdot_eq : ∀ (base kL : Int),
      (s0 + sBit (b / 8) 0 * kD + sBit (b / 8) 1 * kE + sBit (b / 8) 2 * kF = base) →
      ((sBit (b / 8) 0 * sBit (b / 8) 1 * sBit (b / 8) 2) * kLast = kL) →
      phaseDot64 s0 kA kB kC kD kE kF kLast b =
        base + sBit (b % 8) 0 * kA + sBit (b % 8) 1 * kB + sBit (b % 8) 2 * kC +
          (sBit (b % 8) 0 * sBit (b % 8) 1 * sBit (b % 8) 2) * kL := by
    intro base kL h1 h2
    unfold phaseDot64; dsimp only; rw [hs0, hs1, hs2, hs3, hs4, hs5, ← h2, ← h1]
    have hmul : sBit (b % 8) 0 * sBit (b % 8) 1 * sBit (b % 8) 2 * sBit (b / 8) 0 * sBit (b / 8) 1 * sBit (b / 8) 2 * kLast =
        (sBit (b % 8) 0 * sBit (b % 8) 1 * sBit (b % 8) 2) * ((sBit (b / 8) 0 * sBit (b / 8) 1 * sBit (b / 8) 2) * kLast) := by
      simp only [Int.mul_assoc]
    rw [hmul]; omega
  match hq : b / 8 with
  | 0 => dsimp only [Vec8.get]; rw [hdot_eq (s0 + kD + kE + kF) kLast (by rw [hq]; unfold sBit; dsimp; omega) (by rw [hq]; unfold sBit; dsimp; omega)]; exact hrow hm0 (b % 8) hc8
  | 1 => dsimp only [Vec8.get]; rw [hdot_eq (s0 - kD + kE + kF) (-kLast) (by rw [hq]; unfold sBit; dsimp; omega) (by rw [hq]; unfold sBit; dsimp; omega)]; exact hrow hm1 (b % 8) hc8
  | 2 => dsimp only [Vec8.get]; rw [hdot_eq (s0 + kD - kE + kF) (-kLast) (by rw [hq]; unfold sBit; dsimp; omega) (by rw [hq]; unfold sBit; dsimp; omega)]; exact hrow hm2 (b % 8) hc8
  | 3 => dsimp only [Vec8.get]; rw [hdot_eq (s0 - kD - kE + kF) kLast (by rw [hq]; unfold sBit; dsimp; omega) (by rw [hq]; unfold sBit; dsimp; omega)]; exact hrow hm3 (b % 8) hc8
  | 4 => dsimp only [Vec8.get]; rw [hdot_eq (s0 + kD + kE - kF) (-kLast) (by rw [hq]; unfold sBit; dsimp; omega) (by rw [hq]; unfold sBit; dsimp; omega)]; exact hrow hm4 (b % 8) hc8
  | 5 => dsimp only [Vec8.get]; rw [hdot_eq (s0 - kD + kE - kF) kLast (by rw [hq]; unfold sBit; dsimp; omega) (by rw [hq]; unfold sBit; dsimp; omega)]; exact hrow hm5 (b % 8) hc8
  | 6 => dsimp only [Vec8.get]; rw [hdot_eq (s0 + kD - kE - kF) kLast (by rw [hq]; unfold sBit; dsimp; omega) (by rw [hq]; unfold sBit; dsimp; omega)]; exact hrow hm6 (b % 8) hc8
  | 7 => dsimp only [Vec8.get]; rw [hdot_eq (s0 - kD - kE - kF) (-kLast) (by rw [hq]; unfold sBit; dsimp; omega) (by rw [hq]; unfold sBit; dsimp; omega)]; exact hrow hm7 (b % 8) hc8
  | _ + 8 => omega

private def r8Sign (b t : Nat) : Int :=
  match t with
  | 0 => 1
  | 1 => sBit b 0 | 2 => sBit b 1 | 3 => sBit b 2
  | 4 => sBit b 3 | 5 => sBit b 4 | 6 => sBit b 5
  | _ => sBit b 0 * sBit b 1 * sBit b 2 * sBit b 3 * sBit b 4 * sBit b 5

private def r12Sign (b t : Nat) : Int :=
  match t with
  | 0 => sBit b 0 | 1 => sBit b 1 | 2 => sBit b 2 | 3 => sBit b 3
  | 4 => sBit b 4 | 5 => sBit b 5 | 6 => sBit b 6
  | _ => -(sBit b 0 * sBit b 1 * sBit b 2 * sBit b 3 * sBit b 4 * sBit b 5 * sBit b 6)

private theorem r8Sign_pm1 (b t : Nat) : r8Sign b t = 1 ∨ r8Sign b t = -1 := by
  unfold r8Sign
  match t with
  | 0 => exact Or.inl rfl
  | 1|2|3|4|5|6 => exact sBit_pm1 b _
  | _ + 7 =>
    rcases sBit_pm1 b 0 with h0 | h0 <;> rcases sBit_pm1 b 1 with h1 | h1 <;>
    rcases sBit_pm1 b 2 with h2 | h2 <;> rcases sBit_pm1 b 3 with h3 | h3 <;>
    rcases sBit_pm1 b 4 with h4 | h4 <;> rcases sBit_pm1 b 5 with h5 | h5 <;>
    simp [h0, h1, h2, h3, h4, h5]

private theorem r12Sign_pm1 (b t : Nat) : r12Sign b t = 1 ∨ r12Sign b t = -1 := by
  unfold r12Sign
  match t with
  | 0|1|2|3|4|5|6 => exact sBit_pm1 b _
  | _ + 7 =>
    rcases sBit_pm1 b 0 with h0 | h0 <;> rcases sBit_pm1 b 1 with h1 | h1 <;>
    rcases sBit_pm1 b 2 with h2 | h2 <;> rcases sBit_pm1 b 3 with h3 | h3 <;>
    rcases sBit_pm1 b 4 with h4 | h4 <;> rcases sBit_pm1 b 5 with h5 | h5 <;>
    rcases sBit_pm1 b 6 with h6 | h6 <;>
    simp [h0, h1, h2, h3, h4, h5, h6]

private theorem chi6_compl (m6 b : Nat) (hm : m6 < 64) (hb : b < 64) :
    chi6 (63 - m6) b = chi6 m6 b * (sBit b 0 * sBit b 1 * sBit b 2 * sBit b 3 * sBit b 4 * sBit b 5) := by
  rw [chi6_eq_bits (63 - m6) b (by omega) hb, chi6_eq_bits m6 b hm hb]
  have hcomp : ∀ u, u < 6 → bitSel (63 - m6) u (sBit b u) = bitSel m6 u (sBit b u) * sBit b u := by
    intro u hu
    have hbit : ((63 - m6) / 2 ^ u) % 2 = 1 - (m6 / 2 ^ u) % 2 := by
      have : ∀ (x : Fin 64) (y : Fin 6), ((63 - x.val) / 2 ^ y.val) % 2 = 1 - (x.val / 2 ^ y.val) % 2 := by decide +kernel
      exact this ⟨m6, hm⟩ ⟨u, hu⟩
    unfold bitSel; rw [hbit]
    rcases sBit_pm1 b u with hs | hs <;> rw [hs] <;>
      (have : (m6 / 2 ^ u) % 2 = 0 ∨ (m6 / 2 ^ u) % 2 = 1 := by omega) <;>
      rcases this with h0 | h0 <;> simp [h0]
  rw [hcomp 0 (by omega), hcomp 1 (by omega), hcomp 2 (by omega),
      hcomp 3 (by omega), hcomp 4 (by omega), hcomp 5 (by omega)]
  generalize bitSel m6 0 (sBit b 0) = a0; generalize sBit b 0 = s0
  generalize bitSel m6 1 (sBit b 1) = a1; generalize sBit b 1 = s1
  generalize bitSel m6 2 (sBit b 2) = a2; generalize sBit b 2 = s2
  generalize bitSel m6 3 (sBit b 3) = a3; generalize sBit b 3 = s3
  generalize bitSel m6 4 (sBit b 4) = a4; generalize sBit b 4 = s4
  generalize bitSel m6 5 (sBit b 5) = a5; generalize sBit b 5 = s5
  have hcm : ∀ (p q r : Int), p * q * r = p * r * q := fun p q r => by
    rw [Int.mul_assoc, Int.mul_comm q r, ← Int.mul_assoc]
  simp only [Int.mul_assoc]
  rw [Int.mul_comm s0 (a1 * (s1 * (a2 * (s2 * (a3 * (s3 * (a4 * (s4 * (a5 * s5)))))))))]; simp only [Int.mul_assoc]
  rw [Int.mul_comm s1 (a2 * (s2 * (a3 * (s3 * (a4 * (s4 * (a5 * (s5 * s0))))))))]; simp only [Int.mul_assoc]
  rw [Int.mul_comm s2 (a3 * (s3 * (a4 * (s4 * (a5 * (s5 * (s0 * s1)))))))]; simp only [Int.mul_assoc]
  rw [Int.mul_comm s3 (a4 * (s4 * (a5 * (s5 * (s0 * (s1 * s2))))))]; simp only [Int.mul_assoc]
  rw [Int.mul_comm s4 (a5 * (s5 * (s0 * (s1 * (s2 * s3)))))]; simp only [Int.mul_assoc]
  rw [Int.mul_comm s5 (s0 * (s1 * (s2 * (s3 * s4))))]; simp only [Int.mul_assoc]

private theorem evalMat64R8_sign (mask8 b : Nat) (hm : mask8 < 256) (hb : b < 64) :
    let m6 := (mask8 / 2) % 64
    let idx := if (mask8 / 128) % 2 == 1 then 63 - m6 else m6
    chi6 idx b = maskProd mask8 (r8Sign b) := by
  intro m6 idx
  have hm6 : m6 < 64 := Nat.mod_lt _ (by omega)
  have hb_eq : ∀ u, u < 6 → (m6 / 2 ^ u) % 2 = (mask8 / 2 ^ (u + 1)) % 2 := by
    have : ∀ (x : Fin 256) (y : Fin 6), (((x.val / 2) % 64) / 2 ^ y.val) % 2 = (x.val / 2 ^ (y.val + 1)) % 2 := by decide +kernel
    exact fun u hu => this ⟨mask8, hm⟩ ⟨u, hu⟩
  have hchi_m6 : chi6 m6 b =
      bitSel mask8 1 (r8Sign b 1) * bitSel mask8 2 (r8Sign b 2) * bitSel mask8 3 (r8Sign b 3) *
      bitSel mask8 4 (r8Sign b 4) * bitSel mask8 5 (r8Sign b 5) * bitSel mask8 6 (r8Sign b 6) := by
    rw [chi6_eq_bits m6 b hm6 hb]
    unfold bitSel r8Sign
    simp only [hb_eq 0 (by omega), hb_eq 1 (by omega), hb_eq 2 (by omega),
      hb_eq 3 (by omega), hb_eq 4 (by omega), hb_eq 5 (by omega)]
  have hb0 : bitSel mask8 0 (r8Sign b 0) = 1 := by unfold bitSel r8Sign; split <;> rfl
  unfold maskProd
  rw [hb0, Int.one_mul]
  by_cases h7 : ((mask8 / 128) % 2 == 1) = true
  · dsimp only [idx]; rw [if_pos h7, chi6_compl m6 b hm6 hb, hchi_m6]
    have h7b : bitSel mask8 7 (r8Sign b 7) = sBit b 0 * sBit b 1 * sBit b 2 * sBit b 3 * sBit b 4 * sBit b 5 := by
      unfold bitSel r8Sign; simp only [show (2:Nat)^7 = 128 from rfl, h7, ↓reduceIte]
    rw [h7b]
  · dsimp only [idx]; rw [if_neg h7, hchi_m6]
    have h7b : bitSel mask8 7 (r8Sign b 7) = 1 := by
      unfold bitSel; rw [show (2:Nat)^7 = 128 from rfl, if_neg h7]
    rw [h7b, Int.mul_one]

private theorem evalMat64R8_spec (f8 : Vec8 (Vec8 P2)) (rOf : Nat → Nat)
    (hf8 : ∀ idx6, idx6 < 64 → P2Repr 64 ((f8.get (idx6 / 8)).get (idx6 % 8))
      (fun r => sumInt 64 (fun b => chi6 idx6 b * (if r = rOf b then 1 else 0))))
    (mask8 : Nat) (hm : mask8 < 256) :
    P2Repr 64 (evalMat64R8 f8 mask8)
      (fun r => sumInt 64 (fun b => maskProd mask8 (r8Sign b) * (if r = rOf b then 1 else 0))) := by
  unfold evalMat64R8
  dsimp only
  let m6 := (mask8 / 2) % 64
  let idx := if (mask8 / 128) % 2 == 1 then 63 - m6 else m6
  have hidx : idx < 64 := by dsimp only [idx, m6]; split <;> omega
  refine P2Repr_congr ?_ (hf8 idx hidx)
  intro r _
  apply sumInt_congr; intro b hb
  rw [evalMat64R8_sign mask8 b hm hb]

private theorem evalMat128R12_spec (t12Lo t12Hi : Vec8 (Vec8 P2)) (rLo rHi : Nat → Nat)
    (hLo : ∀ idx6, idx6 < 64 → P2Repr 64 ((t12Lo.get (idx6 / 8)).get (idx6 % 8))
      (fun r => sumInt 64 (fun b => chi6 idx6 b * (if r = rLo b then 1 else 0))))
    (hHi : ∀ idx6, idx6 < 64 → P2Repr 64 ((t12Hi.get (idx6 / 8)).get (idx6 % 8))
      (fun r => sumInt 64 (fun b => chi6 idx6 b * (if r = rHi b then 1 else 0))))
    (mask8 : Nat) (hm : mask8 < 256) :
    P2Repr 128 (evalMat128R12 (add64 t12Lo t12Hi) (sub64 t12Lo t12Hi) mask8)
      (fun r => sumInt 128 (fun b =>
        maskProd mask8 (r12Sign b) * (if r = (if b < 64 then rLo b else rHi (b - 64)) then 1 else 0))) := by
  have hadd : ∀ idx6, idx6 < 64 →
      P2Repr 128 (((add64 t12Lo t12Hi).get (idx6 / 8)).get (idx6 % 8))
        (fun r => sumInt 64 (fun b => chi6 idx6 b * (if r = rLo b then 1 else 0)) +
                  sumInt 64 (fun b => chi6 idx6 b * (if r = rHi b then 1 else 0))) := by
    intro idx6 hi6
    have hget : ((add64 t12Lo t12Hi).get (idx6 / 8)).get (idx6 % 8) =
        ⟨((t12Lo.get (idx6 / 8)).get (idx6 % 8)).p + ((t12Hi.get (idx6 / 8)).get (idx6 % 8)).p,
         ((t12Lo.get (idx6 / 8)).get (idx6 % 8)).n + ((t12Hi.get (idx6 / 8)).get (idx6 % 8)).n⟩ := by
      unfold add64
      match hq : idx6 / 8 with
      | 0|1|2|3|4|5|6|7 => dsimp only [Vec8.get]; exact addVec8P2_get _ _ (idx6 % 8) (by omega)
      | _ + 8 => omega
    rw [hget]; exact P2Repr_add (hLo idx6 hi6) (hHi idx6 hi6)
  have hsub : ∀ idx6, idx6 < 64 →
      P2Repr 128 (((sub64 t12Lo t12Hi).get (idx6 / 8)).get (idx6 % 8))
        (fun r => sumInt 64 (fun b => chi6 idx6 b * (if r = rLo b then 1 else 0)) -
                  sumInt 64 (fun b => chi6 idx6 b * (if r = rHi b then 1 else 0))) := by
    intro idx6 hi6
    have hget : ((sub64 t12Lo t12Hi).get (idx6 / 8)).get (idx6 % 8) =
        ⟨((t12Lo.get (idx6 / 8)).get (idx6 % 8)).p + ((t12Hi.get (idx6 / 8)).get (idx6 % 8)).n,
         ((t12Lo.get (idx6 / 8)).get (idx6 % 8)).n + ((t12Hi.get (idx6 / 8)).get (idx6 % 8)).p⟩ := by
      unfold sub64
      match hq : idx6 / 8 with
      | 0|1|2|3|4|5|6|7 => dsimp only [Vec8.get]; exact subVec8P2_get _ _ (idx6 % 8) (by omega)
      | _ + 8 => omega
    rw [hget]; exact P2Repr_sub (hLo idx6 hi6) (hHi idx6 hi6)
  have h128_split : ∀ (g : Nat → Int),
      sumInt 128 g = sumInt 64 (fun b => g b) + sumInt 64 (fun b => g (64 + b)) :=
    fun g => sumInt_add_split 64 64 g
  have hs6_lo : ∀ b, b < 64 → sBit b 6 = 1 := by
    intro b hb; unfold sBit; have : (b / 2 ^ 6) % 2 = 0 := by omega
    rw [this]; rfl
  have hs6_hi : ∀ b, b < 64 → sBit (64 + b) 6 = -1 := by
    intro b hb; unfold sBit; have : ((64 + b) / 2 ^ 6) % 2 = 1 := by omega
    rw [this]; rfl
  have hs_mod64 : ∀ b u, b < 64 → u < 6 → sBit (64 + b) u = sBit b u := by
    intro b u hb hu; unfold sBit
    have : ∀ (x : Fin 64) (y : Fin 6), ((64 + x.val) / 2 ^ y.val) % 2 = (x.val / 2 ^ y.val) % 2 := by decide +kernel
    rw [this ⟨b, hb⟩ ⟨u, hu⟩]
  have hmp_m7 : ∀ (m7 b : Nat) (hm7 : m7 < 128) (hb : b < 64),
      bitSel m7 0 (sBit b 0) * bitSel m7 1 (sBit b 1) * bitSel m7 2 (sBit b 2) *
      bitSel m7 3 (sBit b 3) * bitSel m7 4 (sBit b 4) * bitSel m7 5 (sBit b 5) =
      chi6 (m7 % 64) b := by
    intro m7 b hm7 hb
    rw [chi6_eq_bits (m7 % 64) b (by omega) hb]
    have : ∀ (x : Fin 128) (y : Fin 6), ((x.val % 64) / 2 ^ y.val) % 2 = (x.val / 2 ^ y.val) % 2 := by decide +kernel
    unfold bitSel
    simp only [this ⟨m7, hm7⟩ ⟨0, by omega⟩, this ⟨m7, hm7⟩ ⟨1, by omega⟩, this ⟨m7, hm7⟩ ⟨2, by omega⟩,
      this ⟨m7, hm7⟩ ⟨3, by omega⟩, this ⟨m7, hm7⟩ ⟨4, by omega⟩, this ⟨m7, hm7⟩ ⟨5, by omega⟩]
  have hmp_mask : ∀ (b : Nat) (hb : b < 64),
      let m7 := mask8 % 128
      (maskProd mask8 (r12Sign b) =
        if (mask8 / 128) % 2 == 1 then
          -(chi6 ((127 - m7) % 64) b)
        else
          chi6 (m7 % 64) b) ∧
      (maskProd mask8 (r12Sign (64 + b)) =
        if (mask8 / 128) % 2 == 1 then
          -(if (127 - m7) / 64 == 0 then chi6 ((127 - m7) % 64) b else -chi6 ((127 - m7) % 64) b)
        else
          if m7 / 64 == 0 then chi6 (m7 % 64) b else -chi6 (m7 % 64) b) := by
    intro b hb m7
    have hm7 : m7 < 128 := Nat.mod_lt _ (by omega)
    have hbit7 : ∀ u, u < 7 → (m7 / 2 ^ u) % 2 = (mask8 / 2 ^ u) % 2 := by
      have : ∀ (x : Fin 256) (y : Fin 7), ((x.val % 128) / 2 ^ y.val) % 2 = (x.val / 2 ^ y.val) % 2 := by decide +kernel
      exact fun u hu => this ⟨mask8, hm⟩ ⟨u, hu⟩
    have hlo6 : bitSel mask8 0 (sBit b 0) * bitSel mask8 1 (sBit b 1) * bitSel mask8 2 (sBit b 2) *
        bitSel mask8 3 (sBit b 3) * bitSel mask8 4 (sBit b 4) * bitSel mask8 5 (sBit b 5) = chi6 (m7 % 64) b := by
      rw [← hmp_m7 m7 b hm7 hb]; unfold bitSel
      simp only [hbit7 0 (by omega), hbit7 1 (by omega), hbit7 2 (by omega),
        hbit7 3 (by omega), hbit7 4 (by omega), hbit7 5 (by omega)]
    have h127_mod : (127 - m7) % 64 = 63 - m7 % 64 := by omega
    have h127_div : ((127 - m7) / 64 == 0) = !(m7 / 64 == 0) := by
      have : m7 / 64 = 0 ∨ m7 / 64 = 1 := by omega
      rcases this with h0 | h0 <;> simp [h0, show (127 - m7) / 64 = 1 - m7 / 64 by omega]
    have hb6_lo : bitSel mask8 6 (sBit b 6) = 1 := by unfold bitSel; rw [hs6_lo b hb]; split <;> rfl
    have hb6_hi : bitSel mask8 6 (sBit (64 + b) 6) = if m7 / 64 == 0 then 1 else -1 := by
      unfold bitSel; rw [hs6_hi b hb, ← hbit7 6 (by omega), show (2:Nat)^6 = 64 from rfl]
      have : m7 / 64 = 0 ∨ m7 / 64 = 1 := by omega
      rcases this with h0 | h0 <;> simp [h0]
    constructor
    · unfold maskProd; simp only [r12Sign]
      rw [hlo6, hb6_lo, Int.mul_one]
      by_cases h7 : ((mask8 / 128) % 2 == 1) = true
      · rw [if_pos h7]
        have : bitSel mask8 7 (-(sBit b 0 * sBit b 1 * sBit b 2 * sBit b 3 * sBit b 4 * sBit b 5 * sBit b 6)) =
            -(sBit b 0 * sBit b 1 * sBit b 2 * sBit b 3 * sBit b 4 * sBit b 5) := by
          unfold bitSel; rw [show (2:Nat)^7 = 128 from rfl, h7, if_pos rfl, hs6_lo b hb, Int.mul_one]
        rw [this, h127_mod, chi6_compl (m7 % 64) b (by omega) hb, Int.mul_neg]
      · rw [if_neg h7]
        have : bitSel mask8 7 (-(sBit b 0 * sBit b 1 * sBit b 2 * sBit b 3 * sBit b 4 * sBit b 5 * sBit b 6)) = 1 := by
          unfold bitSel; rw [show (2:Nat)^7 = 128 from rfl, if_neg h7]
        rw [this, Int.mul_one]
    · unfold maskProd; simp only [r12Sign]
      simp only [hs_mod64 b 0 hb (by omega), hs_mod64 b 1 hb (by omega), hs_mod64 b 2 hb (by omega),
        hs_mod64 b 3 hb (by omega), hs_mod64 b 4 hb (by omega), hs_mod64 b 5 hb (by omega)]
      rw [hlo6, hb6_hi]
      by_cases h7 : ((mask8 / 128) % 2 == 1) = true
      · rw [if_pos h7]
        have : bitSel mask8 7 (-(sBit b 0 * sBit b 1 * sBit b 2 * sBit b 3 * sBit b 4 * sBit b 5 * sBit (64 + b) 6)) =
            sBit b 0 * sBit b 1 * sBit b 2 * sBit b 3 * sBit b 4 * sBit b 5 := by
          unfold bitSel; rw [show (2:Nat)^7 = 128 from rfl, h7, if_pos rfl, hs6_hi b hb]; omega
        rw [this, h127_mod, h127_div, chi6_compl (m7 % 64) b (by omega) hb]
        cases hq : (m7 / 64 == 0) <;> simp only [hq, Bool.not_true, Bool.not_false, Bool.false_eq_true, ↓reduceIte,
          Int.mul_one, Int.mul_neg_one, Int.neg_mul, Int.neg_neg]
      · rw [if_neg h7]
        have : bitSel mask8 7 (-(sBit b 0 * sBit b 1 * sBit b 2 * sBit b 3 * sBit b 4 * sBit b 5 * sBit (64 + b) 6)) = 1 := by
          unfold bitSel; rw [show (2:Nat)^7 = 128 from rfl, if_neg h7]
        rw [this, Int.mul_one]
        cases (m7 / 64 == 0) <;> simp
  have hneg1 : ∀ x : Int, -x = -1 * x := fun x => by omega
  unfold evalMat128R12; dsimp only
  have hm7 : mask8 % 128 < 128 := Nat.mod_lt _ (by omega)
  by_cases h7 : ((mask8 / 128) % 2 == 1) = true
  · simp only [h7, ↓reduceIte]
    by_cases hhi : ((127 - mask8 % 128) / 64 == 0) = true
    · simp only [hhi, ↓reduceIte]
      have hidx64 : 127 - mask8 % 128 < 64 := by simp only [beq_iff_eq] at hhi; omega
      have hidx_mod : (127 - mask8 % 128) % 64 = 127 - mask8 % 128 := Nat.mod_eq_of_lt hidx64
      refine P2Repr_congr ?_ (P2Repr_neg (hadd (127 - mask8 % 128) hidx64))
      intro r _
      rw [h128_split]
      have h1 : sumInt 64 (fun b => maskProd mask8 (r12Sign b) * (if r = (if b < 64 then rLo b else rHi (b - 64)) then 1 else 0)) =
          -(sumInt 64 (fun b => chi6 (127 - mask8 % 128) b * (if r = rLo b then 1 else 0))) := by
        rw [hneg1, ← sumInt_mul_left 64 (-1)]; apply sumInt_congr; intro b hb
        have hmp := (hmp_mask b hb).1; simp only [h7, ↓reduceIte, hidx_mod] at hmp
        rw [if_pos hb, hmp, Int.neg_mul, Int.neg_one_mul]
      have h2 : sumInt 64 (fun b => maskProd mask8 (r12Sign (64 + b)) * (if r = (if 64 + b < 64 then rLo (64 + b) else rHi (64 + b - 64)) then 1 else 0)) =
          -(sumInt 64 (fun b => chi6 (127 - mask8 % 128) b * (if r = rHi b then 1 else 0))) := by
        rw [hneg1, ← sumInt_mul_left 64 (-1)]; apply sumInt_congr; intro b hb
        have hmp := (hmp_mask b hb).2; simp only [h7, hhi, ↓reduceIte, hidx_mod] at hmp
        rw [if_neg (show ¬ (64 + b < 64) by omega), show 64 + b - 64 = b by omega, hmp, Int.neg_mul, Int.neg_one_mul]
      rw [h1, h2]; omega
    · simp only [hhi, Bool.false_eq_true, ↓reduceIte]
      have hidx_ge : 64 ≤ 127 - mask8 % 128 ∧ 127 - mask8 % 128 < 128 := by
        have hne : (127 - mask8 % 128) / 64 ≠ 0 := fun heq => hhi (beq_iff_eq.mpr heq)
        omega
      have hidx_mod : (127 - mask8 % 128) % 64 = (127 - mask8 % 128) - 64 := by omega
      have hmod8 : (127 - mask8 % 128) % 8 = ((127 - mask8 % 128) - 64) % 8 := by omega
      rw [hmod8]
      refine P2Repr_congr ?_ (P2Repr_neg (hsub ((127 - mask8 % 128) - 64) (by omega)))
      intro r _
      rw [h128_split]
      have h1 : sumInt 64 (fun b => maskProd mask8 (r12Sign b) * (if r = (if b < 64 then rLo b else rHi (b - 64)) then 1 else 0)) =
          -(sumInt 64 (fun b => chi6 ((127 - mask8 % 128) - 64) b * (if r = rLo b then 1 else 0))) := by
        rw [hneg1, ← sumInt_mul_left 64 (-1)]; apply sumInt_congr; intro b hb
        have hmp := (hmp_mask b hb).1; simp only [h7, ↓reduceIte, hidx_mod] at hmp
        rw [if_pos hb, hmp, Int.neg_mul, Int.neg_one_mul]
      have h2 : sumInt 64 (fun b => maskProd mask8 (r12Sign (64 + b)) * (if r = (if 64 + b < 64 then rLo (64 + b) else rHi (64 + b - 64)) then 1 else 0)) =
          sumInt 64 (fun b => chi6 ((127 - mask8 % 128) - 64) b * (if r = rHi b then 1 else 0)) := by
        apply sumInt_congr; intro b hb
        have hmp := (hmp_mask b hb).2; simp only [h7, hhi, Bool.false_eq_true, ↓reduceIte, hidx_mod] at hmp
        rw [if_neg (show ¬ (64 + b < 64) by omega), show 64 + b - 64 = b by omega, hmp, Int.neg_neg]
      rw [h1, h2]; omega
  · simp only [h7, Bool.false_eq_true, ↓reduceIte]
    by_cases hhi : ((mask8 % 128) / 64 == 0) = true
    · simp only [hhi, ↓reduceIte]
      have hm7_64 : mask8 % 128 < 64 := by simp only [beq_iff_eq] at hhi; omega
      have hm7_mod : (mask8 % 128) % 64 = mask8 % 128 := Nat.mod_eq_of_lt hm7_64
      refine P2Repr_congr ?_ (hadd (mask8 % 128) hm7_64)
      intro r _
      rw [h128_split]
      congr 1
      · apply sumInt_congr; intro b hb
        have hmp := (hmp_mask b hb).1; simp only [h7, Bool.false_eq_true, ↓reduceIte, hm7_mod] at hmp
        rw [if_pos hb, hmp]
      · apply sumInt_congr; intro b hb
        have hmp := (hmp_mask b hb).2; simp only [h7, hhi, Bool.false_eq_true, ↓reduceIte, hm7_mod] at hmp
        rw [if_neg (show ¬ (64 + b < 64) by omega), show 64 + b - 64 = b by omega, hmp]
    · simp only [hhi, Bool.false_eq_true, ↓reduceIte]
      have hm7_ge : 64 ≤ mask8 % 128 := by
        have hne : (mask8 % 128) / 64 ≠ 0 := fun heq => hhi (beq_iff_eq.mpr heq)
        omega
      have hm7_mod : (mask8 % 128) % 64 = mask8 % 128 - 64 := by omega
      have hmod8 : (mask8 % 128) % 8 = (mask8 % 128 - 64) % 8 := by omega
      rw [hmod8]
      refine P2Repr_congr ?_ (hsub (mask8 % 128 - 64) (by omega))
      intro r _
      rw [h128_split]
      have h1 : sumInt 64 (fun b => maskProd mask8 (r12Sign b) * (if r = (if b < 64 then rLo b else rHi (b - 64)) then 1 else 0)) =
          sumInt 64 (fun b => chi6 (mask8 % 128 - 64) b * (if r = rLo b then 1 else 0)) := by
        apply sumInt_congr; intro b hb
        have hmp := (hmp_mask b hb).1; simp only [h7, Bool.false_eq_true, ↓reduceIte, hm7_mod] at hmp
        rw [if_pos hb, hmp]
      have h2 : sumInt 64 (fun b => maskProd mask8 (r12Sign (64 + b)) * (if r = (if 64 + b < 64 then rLo (64 + b) else rHi (64 + b - 64)) then 1 else 0)) =
          -(sumInt 64 (fun b => chi6 (mask8 % 128 - 64) b * (if r = rHi b then 1 else 0))) := by
        rw [hneg1, ← sumInt_mul_left 64 (-1)]; apply sumInt_congr; intro b hb
        have hmp := (hmp_mask b hb).2; simp only [h7, hhi, Bool.false_eq_true, ↓reduceIte, hm7_mod] at hmp
        rw [if_neg (show ¬ (64 + b < 64) by omega), show 64 + b - 64 = b by omega, hmp, Int.neg_mul, Int.neg_one_mul]
      rw [h1, h2]; omega

private theorem collectOuters_spec {k0Num32 : Vec16I} {sup : List Nat}
    {outerCnt outerMask : Vec8 Nat} {outerDlts : List (Nat × Nat)}
    (h : collectOuters k0Num32 sup 16 (Vec8.replicate 0) (Vec8.replicate 0) [] =
      some (outerCnt, outerMask, outerDlts)) :
    (∀ p, p < 16 → sup.contains p = false → ∃ dlt, dlt < 8 ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some dlt) ∧
    (∀ d, d < 8 → outerCnt.get d = sumNat 16 (fun p =>
      if sup.contains p = false ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d then 1 else 0)) ∧
    (∀ d, d < 8 → outerMask.get d = sumNat 16 (fun p =>
      (if sup.contains p = false ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d then 1 else 0) * sh56_1 ^ p)) ∧
    (∀ (f : Nat → Nat → Int),
      outerDlts.foldl (fun acc (p, d) => acc + f p d) (0 : Int) =
        sumInt 16 (fun p => if sup.contains p = false then
          match phaseIdx8Nat (2 * k0Num32.getNat p) with | some d => f p d | none => 0
        else 0)) ∧
    (∀ p d, (p, d) ∈ outerDlts → p < 16 ∧ sup.contains p = false ∧ d < 8 ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d) ∧
    outerDlts.length ≤ 16 := by
  have hgen : ∀ (rem : Nat) (hrem : rem ≤ 16) (cnt msk : Vec8 Nat) (ods : List (Nat × Nat)),
      (∀ d, d < 8 → cnt.get d = sumNat (16 - rem) (fun p =>
        if sup.contains p = false ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d then 1 else 0)) →
      (∀ d, d < 8 → msk.get d = sumNat (16 - rem) (fun p =>
        (if sup.contains p = false ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d then 1 else 0) * sh56_1 ^ p)) →
      (∀ p, p < 16 - rem → sup.contains p = false → ∃ dlt, dlt < 8 ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some dlt) →
      (∀ (f : Nat → Nat → Int),
        ods.foldl (fun acc (p, d) => acc + f p d) (0 : Int) =
          sumInt (16 - rem) (fun p => if sup.contains p = false then
            match phaseIdx8Nat (2 * k0Num32.getNat p) with | some d => f p d | none => 0
          else 0)) →
      (∀ p d, (p, d) ∈ ods → p < 16 - rem ∧ sup.contains p = false ∧ d < 8 ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d) →
      ods.length ≤ 16 - rem →
      collectOuters k0Num32 sup rem cnt msk ods = some (outerCnt, outerMask, outerDlts) →
      (∀ p, p < 16 → sup.contains p = false → ∃ dlt, dlt < 8 ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some dlt) ∧
      (∀ d, d < 8 → outerCnt.get d = sumNat 16 (fun p =>
        if sup.contains p = false ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d then 1 else 0)) ∧
      (∀ d, d < 8 → outerMask.get d = sumNat 16 (fun p =>
        (if sup.contains p = false ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d then 1 else 0) * sh56_1 ^ p)) ∧
      (∀ (f : Nat → Nat → Int),
        outerDlts.foldl (fun acc (p, d) => acc + f p d) (0 : Int) =
          sumInt 16 (fun p => if sup.contains p = false then
            match phaseIdx8Nat (2 * k0Num32.getNat p) with | some d => f p d | none => 0
          else 0)) ∧
      (∀ p d, (p, d) ∈ outerDlts → p < 16 ∧ sup.contains p = false ∧ d < 8 ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d) ∧
      outerDlts.length ≤ 16 := by
    intro rem
    induction rem with
    | zero =>
      intro _ cnt msk ods hcnt hmsk hph hfld hmem hlen hEq
      unfold collectOuters at hEq; injection hEq with heq
      have h1 : outerCnt = cnt := (congrArg Prod.fst heq).symm
      have h2 : outerMask = msk := (congrArg (fun x => x.2.1) heq).symm
      have h3 : outerDlts = ods := (congrArg (fun x => x.2.2) heq).symm
      subst h1; subst h2; subst h3
      exact ⟨hph, hcnt, hmsk, hfld, hmem, hlen⟩
    | succ r ih =>
      intro hrem cnt msk ods hcnt hmsk hph hfld hmem hlen hEq
      have hpOut : 16 - (r + 1) < 16 := by omega
      have hstepN : 16 - r = (16 - (r + 1)) + 1 := by omega
      unfold collectOuters at hEq
      dsimp only at hEq
      cases hcon : sup.contains (16 - (r + 1)) with
      | true =>
        simp only [hcon, ↓reduceIte] at hEq
        refine ih (by omega) cnt msk ods ?_ ?_ ?_ ?_ ?_ (by omega) hEq
        · intro d hd; rw [hstepN, sumNat_succ, hcnt d hd, hcon]; simp
        · intro d hd; rw [hstepN, sumNat_succ, hmsk d hd, hcon]; simp
        · intro p hp hpf
          by_cases hpe : p = 16 - (r + 1)
          · subst hpe; rw [hcon] at hpf; cases hpf
          · exact hph p (by omega) hpf
        · intro f; rw [hstepN, sumInt_succ, hfld f, hcon]; simp
        · intro p d hm; rcases hmem p d hm with ⟨h1, h2, h3, h4⟩; exact ⟨by omega, h2, h3, h4⟩
      | false =>
        simp only [hcon, Bool.false_eq_true, ↓reduceIte] at hEq
        cases hpd : phaseIdx8Nat (2 * k0Num32.getNat (16 - (r + 1))) with
        | none => rw [hpd] at hEq; cases hEq
        | some dlt =>
          rw [hpd] at hEq; dsimp only at hEq
          have hdlt8 : dlt < 8 := (phaseIdx8Nat_spec hpd).2.1
          refine ih (by omega) (cnt.modify dlt (· + 1)) (msk.modify dlt (· + sh56 (16 - (r + 1)))) ((16 - (r + 1), dlt) :: ods)
            ?_ ?_ ?_ ?_ ?_ (by simp; omega) hEq
          · intro d hd
            rw [vec8_get_modify cnt dlt d _ hdlt8 hd, hstepN, sumNat_succ, hcnt d hd, hcon, hpd]
            by_cases hdd : d = dlt
            · subst d; simp
            · have hne : (some dlt = some d) ↔ False := by simp [show dlt ≠ d by omega]
              simp [hdd, hne]
          · intro d hd
            rw [vec8_get_modify msk dlt d _ hdlt8 hd, hstepN, sumNat_succ, hmsk d hd, hcon, hpd]
            by_cases hdd : d = dlt
            · subst d; rw [sh56_eq (16 - (r + 1)) hpOut]; simp
            · have hne : (some dlt = some d) ↔ False := by simp [show dlt ≠ d by omega]
              simp [hdd, hne]
          · intro p hp hpf
            by_cases hpe : p = 16 - (r + 1)
            · subst hpe; exact ⟨dlt, hdlt8, hpd⟩
            · exact hph p (by omega) hpf
          · intro f
            simp only [List.foldl_cons, Int.zero_add]
            rw [foldl_add_int_shift, hfld f, hstepN, sumInt_succ]
            simp only [hcon, hpd, ↓reduceIte]; omega
          · intro p d hm
            cases hm with
            | head => exact ⟨by omega, hcon, hdlt8, hpd⟩
            | tail _ hmt => rcases hmem p d hmt with ⟨h1, h2, h3, h4⟩; exact ⟨by omega, h2, h3, h4⟩
  exact hgen 16 (Nat.le_refl 16) (Vec8.replicate 0) (Vec8.replicate 0) []
    (fun d hd => by rw [vec8_get_replicate _ d hd]; rfl)
    (fun d hd => by rw [vec8_get_replicate _ d hd]; rfl)
    (fun p hp => by omega)
    (fun _ => rfl)
    (fun _ _ hm => False.elim (by cases hm))
    (by simp) h

private theorem collectActiveDlts_spec (msk : Vec8 Nat) (ind : Nat → Nat → Bool)
    (hmsk : ∀ d, d < 8 → msk.get d = sumNat 16 (fun p => (if ind d p then 1 else 0) * sh56_1 ^ p)) :
    let act := collectActiveDlts msk 8 []
    act.length ≤ 8 ∧
    (∀ d m, (d, m) ∈ act → d < 8 ∧ m = msk.get d) ∧
    (∀ (f : Nat → Int) (p : Nat), p < 16 →
      act.foldl (fun acc (d, _) => acc + (if ind d p then f d else 0)) 0 =
        sumInt 8 (fun d => if ind d p then f d else 0)) := by
  have hgen : ∀ (n : Nat) (hn : n ≤ 8) (acc : List (Nat × Nat)),
      let res := collectActiveDlts msk n acc
      res.length ≤ n + acc.length ∧
      (∀ d m, (d, m) ∈ res → (d, m) ∈ acc ∨ (d < n ∧ m = msk.get d)) ∧
      (∀ (f : Nat → Int) (p : Nat), p < 16 →
        res.foldl (fun s (d, _) => s + (if ind d p then f d else 0)) 0 =
          sumInt n (fun d => if ind d p then f d else 0) +
          acc.foldl (fun s (d, _) => s + (if ind d p then f d else 0)) 0) := by
    intro n
    induction n with
    | zero =>
      intro _ acc
      refine ⟨by simp [collectActiveDlts], fun d m h => Or.inl h, fun f p _ => by simp [collectActiveDlts, sumInt]⟩
    | succ k ih =>
      intro hn acc
      unfold collectActiveDlts; dsimp only
      by_cases hm0 : (msk.get k == 0) = true
      · simp only [hm0, ↓reduceIte]
        rcases ih (by omega) acc with ⟨hlen, hmem, hfld⟩
        have hmk0 : msk.get k = 0 := beq_iff_eq.mp hm0
        have hind0 : ∀ p, p < 16 → ind k p = false := by
          intro p hp
          have hsum := hmsk k (by omega)
          rw [hmk0] at hsum
          cases hkp : ind k p
          · rfl
          · exfalso
            have hge : sh56_1 ^ p ≤ sumNat 16 (fun q => (if ind k q then 1 else 0) * sh56_1 ^ q) := by
              have hle : sumNat 16 (fun q => if q = p then sh56_1 ^ p else 0) ≤
                  sumNat 16 (fun q => (if ind k q then 1 else 0) * sh56_1 ^ q) := by
                apply sumNat_le; intro q hq
                by_cases hqp : q = p
                · subst hqp; simp [hkp]
                · rw [if_neg hqp]; exact Nat.zero_le _
              rw [sumNat_single 16 p (sh56_1 ^ p) hp] at hle; exact hle
            have hpos : 0 < sh56_1 ^ p := Nat.pow_pos (by decide +kernel)
            omega
        refine ⟨by omega, fun d m hm => ?_, fun f p hp => ?_⟩
        · rcases hmem d m hm with ha | ⟨hd, hme⟩
          · exact Or.inl ha
          · exact Or.inr ⟨by omega, hme⟩
        · rw [hfld f p hp, sumInt_succ]; simp [hind0 p hp]
      · simp only [hm0, Bool.false_eq_true, ↓reduceIte]
        rcases ih (by omega) ((k, msk.get k) :: acc) with ⟨hlen, hmem, hfld⟩
        refine ⟨by simp at hlen; omega, fun d m hm => ?_, fun f p hp => ?_⟩
        · rcases hmem d m hm with ha | ⟨hd, hme⟩
          · cases ha with
            | head => exact Or.inr ⟨by omega, rfl⟩
            | tail _ htl => exact Or.inl htl
          · exact Or.inr ⟨by omega, hme⟩
        · rw [hfld f p hp, sumInt_succ]
          simp only [List.foldl_cons, Int.zero_add]
          rw [foldl_add_int_shift]; omega
  rcases hgen 8 (Nat.le_refl 8) [] with ⟨hlen, hmem, hfld⟩
  refine ⟨by simpa using hlen, fun d m hm => ?_, fun f p hp => by simpa using hfld f p hp⟩
  rcases hmem d m hm with ha | hok
  · cases ha
  · exact hok


/-! ##### 10.7.5 Single-Support Assembly (`buildSupportCombined_spec`) & `assembleBaseBlocks34FWHT_spec` -/

private def isValidSup : List Nat → Bool
  | [s0, s1, s2, s3, s4, s5, s6, s7] =>
    decide (s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16)
  | _ => false

private theorem rm14Weight8Supports_valid : ∀ sup ∈ rm14Weight8Supports, isValidSup sup = true := by
  decide +kernel

private theorem rm14Weight8Supports_split4 :
    rm14Weight8Supports.take 6 ++ ((rm14Weight8Supports.drop 6).take 8) ++
      ((rm14Weight8Supports.drop 14).take 8) ++ rm14Weight8Supports.drop 22 =
    rm14Weight8Supports := rfl

private theorem contains_nil_nat (x : Nat) : ([] : List Nat).contains x = false := rfl

private theorem contains_cons_nat (a : Nat) (l : List Nat) (x : Nat) :
    (a :: l).contains x = ((x == a) || l.contains x) := by
  change (match (x == a) with | true => true | false => l.contains x) = ((x == a) || l.contains x)
  cases (x == a) <;> rfl

private theorem contains8_false_iff (s0 s1 s2 s3 s4 s5 s6 s7 x : Nat) :
    ([s0, s1, s2, s3, s4, s5, s6, s7] : List Nat).contains x = false ↔
      x ≠ s0 ∧ x ≠ s1 ∧ x ≠ s2 ∧ x ≠ s3 ∧ x ≠ s4 ∧ x ≠ s5 ∧ x ≠ s6 ∧ x ≠ s7 := by
  rw [contains_cons_nat, contains_cons_nat, contains_cons_nat, contains_cons_nat,
      contains_cons_nat, contains_cons_nat, contains_cons_nat, contains_cons_nat, contains_nil_nat]
  simp only [Bool.or_false, Bool.or_eq_false_iff, beq_eq_false_iff_ne, and_assoc]

private theorem contains8_true_iff (s0 s1 s2 s3 s4 s5 s6 s7 x : Nat) :
    ([s0, s1, s2, s3, s4, s5, s6, s7] : List Nat).contains x = true ↔
      x = s0 ∨ x = s1 ∨ x = s2 ∨ x = s3 ∨ x = s4 ∨ x = s5 ∨ x = s6 ∨ x = s7 := by
  rw [contains_cons_nat, contains_cons_nat, contains_cons_nat, contains_cons_nat,
      contains_cons_nat, contains_cons_nat, contains_cons_nat, contains_cons_nat, contains_nil_nat]
  simp only [Bool.or_false, Bool.or_eq_true, beq_iff_eq, or_assoc]

private theorem vec16OfEntries_mkSignsR8 (s0 s1 s2 s3 s4 s5 s6 s7 b : Nat)
    (hord : s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16) :
    let sup := [s0, s1, s2, s3, s4, s5, s6, s7]
    let supV : Vec8 Nat := ⟨s0, s1, s2, s3, s4, s5, s6, s7⟩
    let v := vec16OfEntries (mkSignsR8 b 0 1 [] sup)
    (∀ a, a < 8 → v.getNat (supV.get a) = r8Sign b a) ∧
    (∀ p, p < 16 → sup.contains p = false → v.getNat p = 0) := by
  intro sup supV v
  have hmk : mkSignsR8 b 0 1 [] sup =
      [(s7, r8Sign b 7), (s6, r8Sign b 6), (s5, r8Sign b 5), (s4, r8Sign b 4),
       (s3, r8Sign b 3), (s2, r8Sign b 2), (s1, r8Sign b 1), (s0, r8Sign b 0)] := by
    simp [sup, mkSignsR8, r8Sign, sBit, Int.one_mul]
  have hget : ∀ p, p < 16 → v.getNat p =
      if p = s0 then r8Sign b 0
      else if p = s1 then r8Sign b 1
      else if p = s2 then r8Sign b 2
      else if p = s3 then r8Sign b 3
      else if p = s4 then r8Sign b 4
      else if p = s5 then r8Sign b 5
      else if p = s6 then r8Sign b 6
      else if p = s7 then r8Sign b 7
      else 0 := by
    intro p hp
    dsimp only [v]; rw [hmk]; unfold vec16OfEntries
    simp only [List.foldl_cons, List.foldl_nil]
    rw [vec16IntToVec16I_getNat _ p hp,
        vec16_get_set _ s0 p _ (by omega) hp, vec16_get_set _ s1 p _ (by omega) hp,
        vec16_get_set _ s2 p _ (by omega) hp, vec16_get_set _ s3 p _ (by omega) hp,
        vec16_get_set _ s4 p _ (by omega) hp, vec16_get_set _ s5 p _ (by omega) hp,
        vec16_get_set _ s6 p _ (by omega) hp, vec16_get_set _ s7 p _ (by omega) hp,
        vec16_get_replicate _ p hp]
  constructor
  · intro a ha
    have hlt : supV.get a < 16 := by
      match a with
      | 0 => simp only [supV, Vec8.get]; omega | 1 => simp only [supV, Vec8.get]; omega
      | 2 => simp only [supV, Vec8.get]; omega | 3 => simp only [supV, Vec8.get]; omega
      | 4 => simp only [supV, Vec8.get]; omega | 5 => simp only [supV, Vec8.get]; omega
      | 6 => simp only [supV, Vec8.get]; omega | 7 => simp only [supV, Vec8.get]; omega
      | _ + 8 => omega
    rw [hget (supV.get a) hlt]
    match a with
    | 0 => simp only [supV, Vec8.get]; simp
    | 1 => simp only [supV, Vec8.get]; simp [show s1 ≠ s0 by omega]
    | 2 => simp only [supV, Vec8.get]; simp [show s2 ≠ s0 by omega, show s2 ≠ s1 by omega]
    | 3 => simp only [supV, Vec8.get]; simp [show s3 ≠ s0 by omega, show s3 ≠ s1 by omega, show s3 ≠ s2 by omega]
    | 4 => simp only [supV, Vec8.get]; simp [show s4 ≠ s0 by omega, show s4 ≠ s1 by omega, show s4 ≠ s2 by omega, show s4 ≠ s3 by omega]
    | 5 => simp only [supV, Vec8.get]; simp [show s5 ≠ s0 by omega, show s5 ≠ s1 by omega, show s5 ≠ s2 by omega, show s5 ≠ s3 by omega, show s5 ≠ s4 by omega]
    | 6 => simp only [supV, Vec8.get]; simp [show s6 ≠ s0 by omega, show s6 ≠ s1 by omega, show s6 ≠ s2 by omega, show s6 ≠ s3 by omega, show s6 ≠ s4 by omega, show s6 ≠ s5 by omega]
    | 7 => simp only [supV, Vec8.get]; simp [show s7 ≠ s0 by omega, show s7 ≠ s1 by omega, show s7 ≠ s2 by omega, show s7 ≠ s3 by omega, show s7 ≠ s4 by omega, show s7 ≠ s5 by omega, show s7 ≠ s6 by omega]
    | _ + 8 => omega
  · intro p hp hcon
    rw [hget p hp]
    have hne := (contains8_false_iff s0 s1 s2 s3 s4 s5 s6 s7 p).mp hcon
    simp [hne.1, hne.2.1, hne.2.2.1, hne.2.2.2.1, hne.2.2.2.2.1, hne.2.2.2.2.2.1, hne.2.2.2.2.2.2.1, hne.2.2.2.2.2.2.2]

private theorem vec16OfEntries_mkSignsR12 (s0 s1 s2 s3 s4 s5 s6 s7 pOut b : Nat)
    (hord : s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16)
    (hpOut : pOut < 16) (hpOut_n : ([s0, s1, s2, s3, s4, s5, s6, s7] : List Nat).contains pOut = false) :
    let sup := [s0, s1, s2, s3, s4, s5, s6, s7]
    let supV : Vec8 Nat := ⟨s0, s1, s2, s3, s4, s5, s6, s7⟩
    let v := vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] sup)
    (∀ a, a < 8 → v.getNat (supV.get a) = r12Sign b a) ∧
    v.getNat pOut = 2 ∧
    (∀ p, p < 16 → sup.contains p = false → p ≠ pOut → v.getNat p = 0) := by
  intro sup supV v
  have hp_ne := (contains8_false_iff s0 s1 s2 s3 s4 s5 s6 s7 pOut).mp hpOut_n
  have hmk : mkSignsR12 b 0 1 [] sup =
      [(s7, r12Sign b 7), (s6, r12Sign b 6), (s5, r12Sign b 5), (s4, r12Sign b 4),
       (s3, r12Sign b 3), (s2, r12Sign b 2), (s1, r12Sign b 1), (s0, r12Sign b 0)] := by
    simp [sup, mkSignsR12, r12Sign, sBit, Int.one_mul]
  have hget : ∀ p, p < 16 → v.getNat p =
      if p = s0 then r12Sign b 0
      else if p = s1 then r12Sign b 1
      else if p = s2 then r12Sign b 2
      else if p = s3 then r12Sign b 3
      else if p = s4 then r12Sign b 4
      else if p = s5 then r12Sign b 5
      else if p = s6 then r12Sign b 6
      else if p = s7 then r12Sign b 7
      else if p = pOut then 2
      else 0 := by
    intro p hp
    dsimp only [v]; rw [hmk]; unfold vec16OfEntries
    simp only [List.foldl_cons, List.foldl_nil]
    rw [vec16IntToVec16I_getNat _ p hp,
        vec16_get_set _ s0 p _ (by omega) hp, vec16_get_set _ s1 p _ (by omega) hp,
        vec16_get_set _ s2 p _ (by omega) hp, vec16_get_set _ s3 p _ (by omega) hp,
        vec16_get_set _ s4 p _ (by omega) hp, vec16_get_set _ s5 p _ (by omega) hp,
        vec16_get_set _ s6 p _ (by omega) hp, vec16_get_set _ s7 p _ (by omega) hp,
        vec16_get_set _ pOut p _ hpOut hp, vec16_get_replicate _ p hp]
  refine ⟨?_, ?_, ?_⟩
  · intro a ha
    have hlt : supV.get a < 16 := by
      match a with
      | 0 => simp only [supV, Vec8.get]; omega | 1 => simp only [supV, Vec8.get]; omega
      | 2 => simp only [supV, Vec8.get]; omega | 3 => simp only [supV, Vec8.get]; omega
      | 4 => simp only [supV, Vec8.get]; omega | 5 => simp only [supV, Vec8.get]; omega
      | 6 => simp only [supV, Vec8.get]; omega | 7 => simp only [supV, Vec8.get]; omega
      | _ + 8 => omega
    rw [hget (supV.get a) hlt]
    match a with
    | 0 => simp only [supV, Vec8.get]; simp
    | 1 => simp only [supV, Vec8.get]; simp [show s1 ≠ s0 by omega]
    | 2 => simp only [supV, Vec8.get]; simp [show s2 ≠ s0 by omega, show s2 ≠ s1 by omega]
    | 3 => simp only [supV, Vec8.get]; simp [show s3 ≠ s0 by omega, show s3 ≠ s1 by omega, show s3 ≠ s2 by omega]
    | 4 => simp only [supV, Vec8.get]; simp [show s4 ≠ s0 by omega, show s4 ≠ s1 by omega, show s4 ≠ s2 by omega, show s4 ≠ s3 by omega]
    | 5 => simp only [supV, Vec8.get]; simp [show s5 ≠ s0 by omega, show s5 ≠ s1 by omega, show s5 ≠ s2 by omega, show s5 ≠ s3 by omega, show s5 ≠ s4 by omega]
    | 6 => simp only [supV, Vec8.get]; simp [show s6 ≠ s0 by omega, show s6 ≠ s1 by omega, show s6 ≠ s2 by omega, show s6 ≠ s3 by omega, show s6 ≠ s4 by omega, show s6 ≠ s5 by omega]
    | 7 => simp only [supV, Vec8.get]; simp [show s7 ≠ s0 by omega, show s7 ≠ s1 by omega, show s7 ≠ s2 by omega, show s7 ≠ s3 by omega, show s7 ≠ s4 by omega, show s7 ≠ s5 by omega, show s7 ≠ s6 by omega]
    | _ + 8 => omega
  · rw [hget pOut hpOut]
    simp [hp_ne.1, hp_ne.2.1, hp_ne.2.2.1, hp_ne.2.2.2.1, hp_ne.2.2.2.2.1, hp_ne.2.2.2.2.2.1, hp_ne.2.2.2.2.2.2.1, hp_ne.2.2.2.2.2.2.2]
  · intro p hp hcon hne_p
    rw [hget p hp]
    have hne := (contains8_false_iff s0 s1 s2 s3 s4 s5 s6 s7 p).mp hcon
    simp [hne.1, hne.2.1, hne.2.2.1, hne.2.2.2.1, hne.2.2.2.2.1, hne.2.2.2.2.2.1, hne.2.2.2.2.2.2.1, hne.2.2.2.2.2.2.2, hne_p]

private theorem dot16_supR8 (k0Num32 : Vec16I) (s0 s1 s2 s3 s4 s5 s6 s7 b : Nat)
    (hord : s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16) :
    dot16 (vec16OfEntries (mkSignsR8 b 0 1 [] [s0, s1, s2, s3, s4, s5, s6, s7])) k0Num32 =
      phaseDot64 (k0Num32.getNat s0) (k0Num32.getNat s1) (k0Num32.getNat s2) (k0Num32.getNat s3)
        (k0Num32.getNat s4) (k0Num32.getNat s5) (k0Num32.getNat s6) (k0Num32.getNat s7) b := by
  let sup := [s0, s1, s2, s3, s4, s5, s6, s7]
  let supV : Vec8 Nat := ⟨s0, s1, s2, s3, s4, s5, s6, s7⟩
  let v := vec16OfEntries (mkSignsR8 b 0 1 [] sup)
  rcases vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 b hord with ⟨hin, hout⟩
  rw [dot16_eq_sumInt16]
  have hsplit : ∀ k, k < 16 → v.getNat k * k0Num32.getNat k =
      (if k = s0 then r8Sign b 0 * k0Num32.getNat s0 else 0) +
      (if k = s1 then r8Sign b 1 * k0Num32.getNat s1 else 0) +
      (if k = s2 then r8Sign b 2 * k0Num32.getNat s2 else 0) +
      (if k = s3 then r8Sign b 3 * k0Num32.getNat s3 else 0) +
      (if k = s4 then r8Sign b 4 * k0Num32.getNat s4 else 0) +
      (if k = s5 then r8Sign b 5 * k0Num32.getNat s5 else 0) +
      (if k = s6 then r8Sign b 6 * k0Num32.getNat s6 else 0) +
      (if k = s7 then r8Sign b 7 * k0Num32.getNat s7 else 0) := by
    intro k hk
    by_cases h0 : k = s0
    · subst k; have := hin 0 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s0≠s1 by omega, show s0≠s2 by omega, show s0≠s3 by omega, show s0≠s4 by omega, show s0≠s5 by omega, show s0≠s6 by omega, show s0≠s7 by omega]
    · by_cases h1 : k = s1
      · subst k; have := hin 1 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s1≠s0 by omega, show s1≠s2 by omega, show s1≠s3 by omega, show s1≠s4 by omega, show s1≠s5 by omega, show s1≠s6 by omega, show s1≠s7 by omega]
      · by_cases h2 : k = s2
        · subst k; have := hin 2 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s2≠s0 by omega, show s2≠s1 by omega, show s2≠s3 by omega, show s2≠s4 by omega, show s2≠s5 by omega, show s2≠s6 by omega, show s2≠s7 by omega]
        · by_cases h3 : k = s3
          · subst k; have := hin 3 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s3≠s0 by omega, show s3≠s1 by omega, show s3≠s2 by omega, show s3≠s4 by omega, show s3≠s5 by omega, show s3≠s6 by omega, show s3≠s7 by omega]
          · by_cases h4 : k = s4
            · subst k; have := hin 4 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s4≠s0 by omega, show s4≠s1 by omega, show s4≠s2 by omega, show s4≠s3 by omega, show s4≠s5 by omega, show s4≠s6 by omega, show s4≠s7 by omega]
            · by_cases h5 : k = s5
              · subst k; have := hin 5 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s5≠s0 by omega, show s5≠s1 by omega, show s5≠s2 by omega, show s5≠s3 by omega, show s5≠s4 by omega, show s5≠s6 by omega, show s5≠s7 by omega]
              · by_cases h6 : k = s6
                · subst k; have := hin 6 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s6≠s0 by omega, show s6≠s1 by omega, show s6≠s2 by omega, show s6≠s3 by omega, show s6≠s4 by omega, show s6≠s5 by omega, show s6≠s7 by omega]
                · by_cases h7 : k = s7
                  · subst k; have := hin 7 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s7≠s0 by omega, show s7≠s1 by omega, show s7≠s2 by omega, show s7≠s3 by omega, show s7≠s4 by omega, show s7≠s5 by omega, show s7≠s6 by omega]
                  · have hcon : sup.contains k = false :=
                      (contains8_false_iff s0 s1 s2 s3 s4 s5 s6 s7 k).mpr ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
                    rw [hout k hk hcon]; simp [h0, h1, h2, h3, h4, h5, h6, h7]
  rw [sumInt_congr hsplit]
  repeat rw [sumInt_add]
  rw [sumInt_single 16 s0 _ (by omega), sumInt_single 16 s1 _ (by omega),
      sumInt_single 16 s2 _ (by omega), sumInt_single 16 s3 _ (by omega),
      sumInt_single 16 s4 _ (by omega), sumInt_single 16 s5 _ (by omega),
      sumInt_single 16 s6 _ (by omega), sumInt_single 16 s7 _ (by omega)]
  simp only [phaseDot64, r8Sign, Int.one_mul]

private theorem dot16_supR12 (k0Num32 : Vec16I) (s0 s1 s2 s3 s4 s5 s6 s7 pOut b : Nat)
    (hord : s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16)
    (hpOut : pOut < 16) (hpOut_n : ([s0, s1, s2, s3, s4, s5, s6, s7] : List Nat).contains pOut = false)
    (hb : b < 128) :
    dot16 (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] [s0, s1, s2, s3, s4, s5, s6, s7])) k0Num32 =
      (if b < 64 then
        phaseDot64 (k0Num32.getNat s6) (k0Num32.getNat s0) (k0Num32.getNat s1) (k0Num32.getNat s2)
          (k0Num32.getNat s3) (k0Num32.getNat s4) (k0Num32.getNat s5) (-k0Num32.getNat s7) b
      else
        phaseDot64 (-k0Num32.getNat s6) (k0Num32.getNat s0) (k0Num32.getNat s1) (k0Num32.getNat s2)
          (k0Num32.getNat s3) (k0Num32.getNat s4) (k0Num32.getNat s5) (k0Num32.getNat s7) (b - 64)) +
      2 * k0Num32.getNat pOut := by
  let sup := [s0, s1, s2, s3, s4, s5, s6, s7]
  let supV : Vec8 Nat := ⟨s0, s1, s2, s3, s4, s5, s6, s7⟩
  let v := vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] sup)
  rcases vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut b hord hpOut hpOut_n with ⟨hin, hpo, hout⟩
  have hp_ne := (contains8_false_iff s0 s1 s2 s3 s4 s5 s6 s7 pOut).mp hpOut_n
  rw [dot16_eq_sumInt16]
  have hsplit : ∀ k, k < 16 → v.getNat k * k0Num32.getNat k =
      (if k = s0 then r12Sign b 0 * k0Num32.getNat s0 else 0) +
      (if k = s1 then r12Sign b 1 * k0Num32.getNat s1 else 0) +
      (if k = s2 then r12Sign b 2 * k0Num32.getNat s2 else 0) +
      (if k = s3 then r12Sign b 3 * k0Num32.getNat s3 else 0) +
      (if k = s4 then r12Sign b 4 * k0Num32.getNat s4 else 0) +
      (if k = s5 then r12Sign b 5 * k0Num32.getNat s5 else 0) +
      (if k = s6 then r12Sign b 6 * k0Num32.getNat s6 else 0) +
      (if k = s7 then r12Sign b 7 * k0Num32.getNat s7 else 0) +
      (if k = pOut then 2 * k0Num32.getNat pOut else 0) := by
    intro k hk
    by_cases h0 : k = s0
    · subst k; have := hin 0 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s0≠s1 by omega, show s0≠s2 by omega, show s0≠s3 by omega, show s0≠s4 by omega, show s0≠s5 by omega, show s0≠s6 by omega, show s0≠s7 by omega, hp_ne.1.symm]
    · by_cases h1 : k = s1
      · subst k; have := hin 1 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s1≠s0 by omega, show s1≠s2 by omega, show s1≠s3 by omega, show s1≠s4 by omega, show s1≠s5 by omega, show s1≠s6 by omega, show s1≠s7 by omega, hp_ne.2.1.symm]
      · by_cases h2 : k = s2
        · subst k; have := hin 2 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s2≠s0 by omega, show s2≠s1 by omega, show s2≠s3 by omega, show s2≠s4 by omega, show s2≠s5 by omega, show s2≠s6 by omega, show s2≠s7 by omega, hp_ne.2.2.1.symm]
        · by_cases h3 : k = s3
          · subst k; have := hin 3 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s3≠s0 by omega, show s3≠s1 by omega, show s3≠s2 by omega, show s3≠s4 by omega, show s3≠s5 by omega, show s3≠s6 by omega, show s3≠s7 by omega, hp_ne.2.2.2.1.symm]
          · by_cases h4 : k = s4
            · subst k; have := hin 4 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s4≠s0 by omega, show s4≠s1 by omega, show s4≠s2 by omega, show s4≠s3 by omega, show s4≠s5 by omega, show s4≠s6 by omega, show s4≠s7 by omega, hp_ne.2.2.2.2.1.symm]
            · by_cases h5 : k = s5
              · subst k; have := hin 5 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s5≠s0 by omega, show s5≠s1 by omega, show s5≠s2 by omega, show s5≠s3 by omega, show s5≠s4 by omega, show s5≠s6 by omega, show s5≠s7 by omega, hp_ne.2.2.2.2.2.1.symm]
              · by_cases h6 : k = s6
                · subst k; have := hin 6 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s6≠s0 by omega, show s6≠s1 by omega, show s6≠s2 by omega, show s6≠s3 by omega, show s6≠s4 by omega, show s6≠s5 by omega, show s6≠s7 by omega, hp_ne.2.2.2.2.2.2.1.symm]
                · by_cases h7 : k = s7
                  · subst k; have := hin 7 (by omega); simp only [supV, Vec8.get] at this; rw [this]; simp [show s7≠s0 by omega, show s7≠s1 by omega, show s7≠s2 by omega, show s7≠s3 by omega, show s7≠s4 by omega, show s7≠s5 by omega, show s7≠s6 by omega, hp_ne.2.2.2.2.2.2.2.symm]
                  · by_cases hp : k = pOut
                    · subst k; rw [hpo]; simp [hp_ne.1, hp_ne.2.1, hp_ne.2.2.1, hp_ne.2.2.2.1, hp_ne.2.2.2.2.1, hp_ne.2.2.2.2.2.1, hp_ne.2.2.2.2.2.2.1, hp_ne.2.2.2.2.2.2.2]
                    · have hcon : sup.contains k = false :=
                        (contains8_false_iff s0 s1 s2 s3 s4 s5 s6 s7 k).mpr ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
                      rw [hout k hk hcon hp]; simp [h0, h1, h2, h3, h4, h5, h6, h7, hp]
  rw [sumInt_congr hsplit]
  repeat rw [sumInt_add]
  rw [sumInt_single 16 s0 _ (by omega), sumInt_single 16 s1 _ (by omega),
      sumInt_single 16 s2 _ (by omega), sumInt_single 16 s3 _ (by omega),
      sumInt_single 16 s4 _ (by omega), sumInt_single 16 s5 _ (by omega),
      sumInt_single 16 s6 _ (by omega), sumInt_single 16 s7 _ (by omega),
      sumInt_single 16 pOut _ hpOut]
  by_cases h64 : b < 64
  · rw [if_pos h64]
    have hs6 : sBit b 6 = 1 := by
      unfold sBit; have h6 : (b / 2 ^ 6) % 2 = 0 := by omega
      rw [h6]; rfl
    simp only [phaseDot64, r12Sign]; rw [hs6, Int.mul_one, Int.one_mul, Int.neg_mul, Int.mul_neg]; omega
  · rw [if_neg h64]
    have hs6 : sBit b 6 = -1 := by
      unfold sBit; have h6 : (b / 2 ^ 6) % 2 = 1 := by omega
      rw [h6]; rfl
    have hmod : ∀ u, u < 6 → sBit b u = sBit (b - 64) u := by
      have : ∀ (x : Fin 64) (y : Fin 6), ((64 + x.val) / 2 ^ y.val) % 2 = (x.val / 2 ^ y.val) % 2 := by decide +kernel
      intro u hu; unfold sBit
      have hsub := this ⟨b - 64, by omega⟩ ⟨u, hu⟩
      rw [show 64 + (b - 64) = b by omega] at hsub
      rw [hsub]
    simp only [phaseDot64, r12Sign]
    rw [hs6, hmod 0 (by omega), hmod 1 (by omega), hmod 2 (by omega), hmod 3 (by omega),
        hmod 4 (by omega), hmod 5 (by omega), Int.mul_neg_one, Int.neg_neg, Int.neg_one_mul]; omega

/-! Exact 1-line Boolean combinatorial identities for `evalG3Fields` and `evalS4Fields` on a single support! -/

private def g3HitCount (bx by' bz exy eyz : Bool) : Nat :=
  (if by' && bz && ((exy && eyz) || !bx) then 1 else 0) +
  (if !exy && bx && bz && (eyz || !by') then 1 else 0) +
  (if !eyz && bx && by' then 1 else 0) +
  (if exy && !eyz && bz && !bx then 1 else 0) +
  (if eyz && !exy && bx && !by' then 1 else 0) +
  (if exy && eyz && !bx then 1 else 0)

private def g3TwoDiffOut (bx by' bz exy eyz : Bool) : Bool :=
  (!bx && !by' && !exy) || (!bx && !bz && !(exy && eyz)) || (!by' && !bz && !eyz)

private theorem g3HitCount_exact :
    ∀ bx by' bz exy eyz : Bool,
      (exy = true → bx = by') → (eyz = true → by' = bz) →
      g3HitCount bx by' bz exy eyz = if g3TwoDiffOut bx by' bz exy eyz then 0 else 1 := by
  decide +kernel

private def s4HitCount (bw bx by' bz ewx exy eyz : Bool) : Nat :=
  (if bx && by' && bz && ((ewx && exy && eyz) || !bw) then 1 else 0) +
  (if !ewx && bw && by' && bz && ((exy && eyz) || !bx) then 1 else 0) +
  (if !exy && bw && bx && bz && (eyz || !by') then 1 else 0) +
  (if !eyz && bw && bx && by' then 1 else 0) +
  (if ewx && !exy && by' && bz && !bw then 1 else 0) +
  (if exy && !ewx && !eyz && bw && bz && !bx then 1 else 0) +
  (if eyz && !exy && bw && bx && !by' then 1 else 0) +
  (if ewx && exy && !eyz && bz && !bw then 1 else 0) +
  (if !ewx && exy && eyz && bw && !bx then 1 else 0) +
  (if ewx && exy && eyz && !bw then 1 else 0)

private def s4TwoDiffOut (bw bx by' bz ewx exy eyz : Bool) : Bool :=
  (!bw && !bx && !ewx) || (!bw && !by' && !(ewx && exy)) || (!bw && !bz && !(ewx && exy && eyz)) ||
  (!bx && !by' && !exy) || (!bx && !bz && !(exy && eyz)) || (!by' && !bz && !eyz)

private theorem s4HitCount_exact :
    ∀ bw bx by' bz ewx exy eyz : Bool,
      (ewx = true → bw = bx) → (exy = true → bx = by') → (eyz = true → by' = bz) →
      s4HitCount bw bx by' bz ewx exy eyz = if s4TwoDiffOut bw bx by' bz ewx exy eyz then 0 else 1 := by
  decide +kernel

private theorem ite_bool_mul_int (b : Bool) (v : Int) :
    (if b then v else 0) = Int.ofNat (if b then 1 else 0) * v := by
  cases b <;> simp

private theorem ite_bool_ite_mul_int (b1 b2 : Bool) (v : Int) :
    (if b1 then (if b2 then v else 0) else 0) = Int.ofNat (if b1 && b2 then 1 else 0) * v := by
  cases b1 <;> cases b2 <;> simp

private theorem evalG3Fields_sup_exact (inSup : Nat → Bool) (F : Nat → Nat → Nat → Int)
    (hSym : ∀ a b c, let (x, y, z) := sort3 a b c; F x y z = F a b c)
    (hZero2 : ∀ x y z, inSup x = false → inSup y = false → x ≠ y → F x y z = 0)
    (a1 a2 a3 : Nat) :
    evalG3Fields
      (fun p q r => if decide (p ≤ q) && inSup p && inSup q && (decide (q ≤ r) || !inSup r) then F p q r else 0)
      (fun p r => if inSup p && !inSup r then F p r r else 0)
      (fun r => if !inSup r then F r r r else 0)
      a1 a2 a3 = F a1 a2 a3 := by
  have hperm := hSym a1 a2 a3
  have hord : let (x, y, z) := sort3 a1 a2 a3; x ≤ y ∧ y ≤ z := by
    unfold sort3
    have h1 := sort2_spec a1 a2; rcases hs1 : sort2 a1 a2 with ⟨x, y⟩; rw [hs1] at h1; dsimp only at h1 ⊢
    have h2 := sort2_spec y a3; rcases hs2 : sort2 y a3 with ⟨y2, z⟩; rw [hs2] at h2; dsimp only at h2 ⊢
    have h3 := sort2_spec x y2; rcases hs3 : sort2 x y2 with ⟨x2, y3⟩; rw [hs3] at h3; dsimp only at h3 ⊢
    rcases h1 with ⟨_, h1a | h1b⟩ <;> rcases h2 with ⟨_, h2a | h2b⟩ <;> rcases h3 with ⟨_, h3a | h3b⟩ <;> omega
  unfold evalG3Fields
  rcases hs3 : sort3 a1 a2 a3 with ⟨x, y, z⟩
  rw [hs3] at hperm hord
  dsimp only at hperm hord ⊢
  rcases hord with ⟨hxy, hyz⟩
  rw [← hperm]
  let bx := inSup x; let by' := inSup y; let bz := inSup z
  let exy := (x == y); let eyz := (y == z)
  have he1 : exy = true → bx = by' := fun h => by dsimp [exy] at h; dsimp [bx, by']; rw [beq_iff_eq.mp h]
  have he2 : eyz = true → by' = bz := fun h => by dsimp [eyz] at h; dsimp [by', bz]; rw [beq_iff_eq.mp h]
  have hcnt := g3HitCount_exact bx by' bz exy eyz he1 he2
  -- Show each of the 6 terms equals `(if cond then F x y z else 0)`:
  have hf_yzx : F y z x = F x y z := by
    have h1 := hSym y z x
    have h2 : sort3 y z x = (x, y, z) := by
      unfold sort3; simp only [sort2_eq_min_max]
      refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega))
    rw [h2] at h1; exact h1.symm
  have hf_xzy : F x z y = F x y z := by
    have h1 := hSym x z y
    have h2 : sort3 x z y = (x, y, z) := by
      unfold sort3; simp only [sort2_eq_min_max]
      refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega))
    rw [h2] at h1; exact h1.symm
  have hzx : decide (z ≤ x) = (exy && eyz) := by
    dsimp [exy, eyz]
    by_cases h1 : x = y
    · subst h1; by_cases h2 : x = z
      · subst h2; simp
      · rw [decide_eq_false (by omega), beq_self_eq_true, beq_false_of_ne h2]; rfl
    · rw [decide_eq_false (by omega), beq_false_of_ne h1]; rfl
  have hzy : decide (z ≤ y) = eyz := by
    dsimp [eyz]
    by_cases h2 : y = z
    · subst h2; simp
    · rw [decide_eq_false (by omega), beq_false_of_ne h2]
  have hyx_ne : (y != x) = !exy := by
    dsimp [exy, bne]; by_cases h : x = y
    · subst h; simp
    · simp [beq_false_of_ne h, beq_false_of_ne (Ne.symm h)]
  have hzy_ne : (z != y) = !eyz := by
    dsimp [eyz, bne]; by_cases h : y = z
    · subst h; simp
    · simp [beq_false_of_ne h, beq_false_of_ne (Ne.symm h)]
  have hxy_ne : (x != y) = !exy := rfl
  have hyz_ne : (y != z) = !eyz := rfl
  have ht0 : (if decide (y ≤ z) && by' && bz && (decide (z ≤ x) || !bx) then F y z x else 0) =
      Int.ofNat (if by' && bz && ((exy && eyz) || !bx) then 1 else 0) * F x y z := by
    rw [decide_eq_true hyz, Bool.true_and, hzx, hf_yzx]; exact ite_bool_mul_int _ _
  have ht1 : (if (y != x) then (if decide (x ≤ z) && bx && bz && (decide (z ≤ y) || !by') then F x z y else 0) else 0) =
      Int.ofNat (if !exy && bx && bz && (eyz || !by') then 1 else 0) * F x y z := by
    rw [hyx_ne, decide_eq_true (Nat.le_trans hxy hyz), Bool.true_and, hzy, hf_xzy, ite_bool_ite_mul_int]
    simp only [Bool.and_assoc]
  have ht2 : (if (z != y) then (if decide (x ≤ y) && bx && by' && (decide (y ≤ z) || !bz) then F x y z else 0) else 0) =
      Int.ofNat (if !eyz && bx && by' then 1 else 0) * F x y z := by
    rw [hzy_ne, decide_eq_true hxy, decide_eq_true hyz, Bool.true_and, Bool.true_or, Bool.and_true, ite_bool_ite_mul_int]
    simp only [Bool.and_assoc]
  have ht3 : (if (x == y && y != z) then (if bz && !bx then F z x x else 0) else 0) =
      Int.ofNat (if exy && !eyz && bz && !bx then 1 else 0) * F x y z := by
    rw [hyz_ne]
    by_cases hxy' : x = y
    · subst hxy'
      have hf' : F z x x = F x x z := by
        have h1 := hSym z x x
        have h2 : sort3 z x x = (x, x, z) := by
          unfold sort3; simp only [sort2_eq_min_max]
          refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega))
        rw [h2] at h1; exact h1.symm
      dsimp only [exy]; simp only [beq_self_eq_true, Bool.true_and, hf']
      rw [ite_bool_ite_mul_int]; simp only [Bool.and_assoc]
    · have hbf : (x == y) = false := beq_false_of_ne hxy'
      simp only [exy, hbf, Bool.false_and, Bool.false_eq_true, ↓reduceIte, show Int.ofNat 0 = 0 from rfl, Int.zero_mul]
  have ht4 : (if (y == z && x != y) then (if bx && !by' then F x y y else 0) else 0) =
      Int.ofNat (if eyz && !exy && bx && !by' then 1 else 0) * F x y z := by
    rw [hxy_ne]
    by_cases hyz' : y = z
    · subst hyz'; dsimp only [eyz]; simp only [beq_self_eq_true, Bool.true_and]
      rw [ite_bool_ite_mul_int]; simp only [Bool.and_assoc]
    · have hbf : (y == z) = false := beq_false_of_ne hyz'
      simp only [eyz, hbf, Bool.false_and, Bool.false_eq_true, ↓reduceIte, show Int.ofNat 0 = 0 from rfl, Int.zero_mul]
  have ht5 : (if (x == y && y == z) then (if !bx then F x x x else 0) else 0) =
      Int.ofNat (if exy && eyz && !bx then 1 else 0) * F x y z := by
    by_cases h1 : x = y ∧ y = z
    · rcases h1 with ⟨rfl, rfl⟩; dsimp only [exy, eyz]; simp only [beq_self_eq_true, Bool.true_and, ↓reduceIte]
      exact ite_bool_mul_int _ _
    · have hbf : ((x == y) && (y == z)) = false := by
        by_cases ha : x = y
        · subst ha; rw [beq_self_eq_true, Bool.true_and, beq_false_of_ne (fun hb => h1 ⟨rfl, hb⟩)]
        · rw [beq_false_of_ne ha, Bool.false_and]
      dsimp only [exy, eyz]; rw [hbf]; simp
  have hsum : ∀ (v0 d1 d2 d3 d4 d5 : Int) (c1 c2 c3 c4 c5 : Bool),
      (let v1 := if c1 then v0 + d1 else v0
       let v2 := if c2 then v1 + d2 else v1
       let v3 := if c3 then v2 + d3 else v2
       let v4 := if c4 then v3 + d4 else v3
       if c5 then v4 + d5 else v4) =
      v0 + (if c1 then d1 else 0) + (if c2 then d2 else 0) + (if c3 then d3 else 0) +
      (if c4 then d4 else 0) + (if c5 then d5 else 0) := by
    intro v0 d1 d2 d3 d4 d5 c1 c2 c3 c4 c5
    cases c1 <;> cases c2 <;> cases c3 <;> cases c4 <;> cases c5 <;> simp <;> omega
  rw [hsum, ht0, ht1, ht2, ht3, ht4, ht5]
  have hfact : ∀ (a0 a1 a2 a3 a4 a5 : Nat) (v : Int),
      Int.ofNat a0 * v + Int.ofNat a1 * v + Int.ofNat a2 * v + Int.ofNat a3 * v + Int.ofNat a4 * v + Int.ofNat a5 * v =
      Int.ofNat (a0 + a1 + a2 + a3 + a4 + a5) * v := by
    intro a0 a1 a2 a3 a4 a5 v; simp only [ofNat_add_eq, Int.add_mul]
  rw [hfact]
  change Int.ofNat (g3HitCount bx by' bz exy eyz) * F x y z = F x y z
  rw [hcnt]
  cases h2d : g3TwoDiffOut bx by' bz exy eyz
  · simp
  · simp only [↓reduceIte, show Int.ofNat 0 = 0 from rfl, Int.zero_mul]
    symm
    unfold g3TwoDiffOut at h2d
    simp only [Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true'] at h2d
    rcases h2d with (⟨⟨hbx, hby⟩, hne⟩ | ⟨⟨hbx, hbz⟩, hne⟩) | ⟨⟨hby, hbz⟩, hne⟩
    · exact hZero2 x y z hbx hby (by dsimp [exy] at hne; exact beq_eq_false_iff_ne.mp hne)
    · rw [← hf_xzy]; exact hZero2 x z y hbx hbz (by dsimp [exy, eyz] at hne; intro hxz; have hxy_yz : x = y ∧ y = z := (by omega); simp [hxy_yz.1, hxy_yz.2] at hne)
    · rw [← hf_yzx]; exact hZero2 y z x hby hbz (by dsimp [eyz] at hne; exact beq_eq_false_iff_ne.mp hne)

private theorem evalS4Fields_sup_exact (inSup : Nat → Bool) (F : Nat → Nat → Nat → Nat → Int)
    (hSym : ∀ a b c d, let (w, x, y, z) := sort4 a b c d; F w x y z = F a b c d)
    (hZero2 : ∀ w x y z, inSup w = false → inSup x = false → w ≠ x → F w x y z = 0)
    (a1 a2 a3 a4 : Nat) :
    evalS4Fields
      (fun p q r s => if decide (p ≤ q) && decide (q ≤ r) && inSup p && inSup q && inSup r && (decide (r ≤ s) || !inSup s) then F p q r s else 0)
      (fun p q s => if decide (p ≤ q) && inSup p && inSup q && !inSup s then F p q s s else 0)
      (fun p s => if inSup p && !inSup s then F p s s s else 0)
      (fun s => if !inSup s then F s s s s else 0)
      a1 a2 a3 a4 = F a1 a2 a3 a4 := by
  have hperm := hSym a1 a2 a3 a4
  have hord : let (w, x, y, z) := sort4 a1 a2 a3 a4; w ≤ x ∧ x ≤ y ∧ y ≤ z := by
    unfold sort4
    have h1 := sort2_spec a1 a2; rcases hs1 : sort2 a1 a2 with ⟨x0, x1⟩; rw [hs1] at h1; dsimp only at h1 ⊢
    have h2 := sort2_spec a3 a4; rcases hs2 : sort2 a3 a4 with ⟨x2, x3⟩; rw [hs2] at h2; dsimp only at h2 ⊢
    have h3 := sort2_spec x0 x2; rcases hs3 : sort2 x0 x2 with ⟨y0, y2⟩; rw [hs3] at h3; dsimp only at h3 ⊢
    have h4 := sort2_spec x1 x3; rcases hs4 : sort2 x1 x3 with ⟨y1, y3⟩; rw [hs4] at h4; dsimp only at h4 ⊢
    have h5 := sort2_spec y1 y2; rcases hs5 : sort2 y1 y2 with ⟨z1, z2⟩; rw [hs5] at h5; dsimp only at h5 ⊢
    rcases h1 with ⟨_, h1a | h1b⟩ <;> rcases h2 with ⟨_, h2a | h2b⟩ <;>
      rcases h3 with ⟨_, h3a | h3b⟩ <;> rcases h4 with ⟨_, h4a | h4b⟩ <;>
      rcases h5 with ⟨_, h5a | h5b⟩ <;> omega
  unfold evalS4Fields
  rcases hs4 : sort4 a1 a2 a3 a4 with ⟨w, x, y, z⟩
  rw [hs4] at hperm hord
  dsimp only at hperm hord ⊢
  rcases hord with ⟨hwx, hxy, hyz⟩
  rw [← hperm]
  let bw := inSup w; let bx := inSup x; let by' := inSup y; let bz := inSup z
  let ewx := (w == x); let exy := (x == y); let eyz := (y == z)
  have he1 : ewx = true → bw = bx := fun h => by dsimp [ewx] at h; dsimp [bw, bx]; rw [beq_iff_eq.mp h]
  have he2 : exy = true → bx = by' := fun h => by dsimp [exy] at h; dsimp [bx, by']; rw [beq_iff_eq.mp h]
  have he3 : eyz = true → by' = bz := fun h => by dsimp [eyz] at h; dsimp [by', bz]; rw [beq_iff_eq.mp h]
  have hcnt := s4HitCount_exact bw bx by' bz ewx exy eyz he1 he2 he3
  have hF_perm : ∀ p q r s, sort4 p q r s = (w, x, y, z) → F p q r s = F w x y z := fun p q r s hp => by
    have h1 := hSym p q r s; rw [hp] at h1; exact h1.symm
  have hs4_xyzw : sort4 x y z w = (w, x, y, z) := by
    unfold sort4; simp only [sort2_eq_min_max]
    refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega)))
  have hs4_wyzx : sort4 w y z x = (w, x, y, z) := by
    unfold sort4; simp only [sort2_eq_min_max]
    refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega)))
  have hs4_wxzy : sort4 w x z y = (w, x, y, z) := by
    unfold sort4; simp only [sort2_eq_min_max]
    refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega)))
  have hzw : decide (z ≤ w) = (ewx && exy && eyz) := by
    dsimp [ewx, exy, eyz]
    by_cases h1 : w = x
    · subst h1; by_cases h2 : w = y
      · subst h2; by_cases h3 : w = z
        · subst h3; simp
        · rw [decide_eq_false (by omega), beq_self_eq_true, beq_false_of_ne h3]; rfl
      · rw [decide_eq_false (by omega), beq_self_eq_true, beq_false_of_ne h2]; rfl
    · rw [decide_eq_false (by omega), beq_false_of_ne h1]; rfl
  have hzx : decide (z ≤ x) = (exy && eyz) := by
    dsimp [exy, eyz]
    by_cases h2 : x = y
    · subst h2; by_cases h3 : x = z
      · subst h3; simp
      · rw [decide_eq_false (by omega), beq_self_eq_true, beq_false_of_ne h3]; rfl
    · rw [decide_eq_false (by omega), beq_false_of_ne h2]; rfl
  have hzy : decide (z ≤ y) = eyz := by
    dsimp [eyz]
    by_cases h3 : y = z
    · subst h3; simp
    · rw [decide_eq_false (by omega), beq_false_of_ne h3]
  have hxw_ne : (x != w) = !ewx := by
    dsimp [ewx, bne]; by_cases h : w = x
    · subst h; simp
    · simp [beq_false_of_ne h, beq_false_of_ne (Ne.symm h)]
  have hyx_ne : (y != x) = !exy := by
    dsimp [exy, bne]; by_cases h : x = y
    · subst h; simp
    · simp [beq_false_of_ne h, beq_false_of_ne (Ne.symm h)]
  have hzy_ne : (z != y) = !eyz := by
    dsimp [eyz, bne]; by_cases h : y = z
    · subst h; simp
    · simp [beq_false_of_ne h, beq_false_of_ne (Ne.symm h)]
  have hwx_ne : (w != x) = !ewx := rfl
  have hxy_ne : (x != y) = !exy := rfl
  have hyz_ne : (y != z) = !eyz := rfl
  have ht0 : (if decide (x ≤ y) && decide (y ≤ z) && bx && by' && bz && (decide (z ≤ w) || !bw) then F x y z w else 0) =
      Int.ofNat (if bx && by' && bz && ((ewx && exy && eyz) || !bw) then 1 else 0) * F w x y z := by
    rw [decide_eq_true hxy, decide_eq_true hyz, hzw, hF_perm _ _ _ _ hs4_xyzw]
    simp only [Bool.true_and]; exact ite_bool_mul_int _ _
  have ht1 : (if (x != w) then (if decide (w ≤ y) && decide (y ≤ z) && bw && by' && bz && (decide (z ≤ x) || !bx) then F w y z x else 0) else 0) =
      Int.ofNat (if !ewx && bw && by' && bz && ((exy && eyz) || !bx) then 1 else 0) * F w x y z := by
    rw [hxw_ne, decide_eq_true (Nat.le_trans hwx hxy), decide_eq_true hyz, hzx, hF_perm _ _ _ _ hs4_wyzx]
    simp only [Bool.true_and]; rw [ite_bool_ite_mul_int]; simp only [Bool.and_assoc]
  have ht2 : (if (y != x) then (if decide (w ≤ x) && decide (x ≤ z) && bw && bx && bz && (decide (z ≤ y) || !by') then F w x z y else 0) else 0) =
      Int.ofNat (if !exy && bw && bx && bz && (eyz || !by') then 1 else 0) * F w x y z := by
    rw [hyx_ne, decide_eq_true hwx, decide_eq_true (Nat.le_trans hxy hyz), hzy, hF_perm _ _ _ _ hs4_wxzy]
    simp only [Bool.true_and]; rw [ite_bool_ite_mul_int]; simp only [Bool.and_assoc]
  have ht3 : (if (z != y) then (if decide (w ≤ x) && decide (x ≤ y) && bw && bx && by' && (decide (y ≤ z) || !bz) then F w x y z else 0) else 0) =
      Int.ofNat (if !eyz && bw && bx && by' then 1 else 0) * F w x y z := by
    rw [hzy_ne, decide_eq_true hwx, decide_eq_true hxy, decide_eq_true hyz]
    simp only [Bool.true_and, Bool.true_or, Bool.and_true]; rw [ite_bool_ite_mul_int]; simp only [Bool.and_assoc]
  have ht4 : (if (w == x && x != y) then (if decide (y ≤ z) && by' && bz && !bw then F y z w w else 0) else 0) =
      Int.ofNat (if ewx && !exy && by' && bz && !bw then 1 else 0) * F w x y z := by
    rw [hxy_ne, decide_eq_true hyz, Bool.true_and]
    by_cases h : w = x
    · subst h
      have hf : F y z w w = F w w y z := hF_perm y z w w (by
        unfold sort4; simp only [sort2_eq_min_max]
        refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega))))
      dsimp only [ewx]; simp only [beq_self_eq_true, Bool.true_and, hf]
      rw [ite_bool_ite_mul_int]; simp only [Bool.and_assoc]
    · have hbf : (w == x) = false := beq_false_of_ne h
      simp only [ewx, hbf, Bool.false_and, Bool.false_eq_true, ↓reduceIte, show Int.ofNat 0 = 0 from rfl, Int.zero_mul]
  have ht5 : (if (x == y && w != x && y != z) then (if decide (w ≤ z) && bw && bz && !bx then F w z x x else 0) else 0) =
      Int.ofNat (if exy && !ewx && !eyz && bw && bz && !bx then 1 else 0) * F w x y z := by
    rw [hwx_ne, hyz_ne, decide_eq_true (Nat.le_trans hwx (Nat.le_trans hxy hyz)), Bool.true_and]
    by_cases h : x = y
    · subst h
      have hf : F w z x x = F w x x z := hF_perm w z x x (by
        unfold sort4; simp only [sort2_eq_min_max]
        refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega))))
      dsimp only [exy]; simp only [beq_self_eq_true, Bool.true_and, hf]
      rw [ite_bool_ite_mul_int]; simp only [Bool.and_assoc]
    · have hbf : (x == y) = false := beq_false_of_ne h
      simp only [exy, hbf, Bool.false_and, Bool.false_eq_true, ↓reduceIte, show Int.ofNat 0 = 0 from rfl, Int.zero_mul]
  have ht6 : (if (y == z && x != y) then (if decide (w ≤ x) && bw && bx && !by' then F w x y y else 0) else 0) =
      Int.ofNat (if eyz && !exy && bw && bx && !by' then 1 else 0) * F w x y z := by
    rw [hxy_ne, decide_eq_true hwx, Bool.true_and]
    by_cases h : y = z
    · subst h; dsimp only [eyz]; simp only [beq_self_eq_true, Bool.true_and]
      rw [ite_bool_ite_mul_int]; simp only [Bool.and_assoc]
    · have hbf : (y == z) = false := beq_false_of_ne h
      simp only [eyz, hbf, Bool.false_and, Bool.false_eq_true, ↓reduceIte, show Int.ofNat 0 = 0 from rfl, Int.zero_mul]
  have ht7 : (if (w == x && x == y && y != z) then (if bz && !bw then F z w w w else 0) else 0) =
      Int.ofNat (if ewx && exy && !eyz && bz && !bw then 1 else 0) * F w x y z := by
    rw [hyz_ne]
    by_cases h : w = x ∧ x = y
    · rcases h with ⟨rfl, rfl⟩
      have hf : F z w w w = F w w w z := hF_perm z w w w (by
        unfold sort4; simp only [sort2_eq_min_max]
        refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega))))
      dsimp only [ewx, exy]; simp only [beq_self_eq_true, Bool.true_and, hf]
      rw [ite_bool_ite_mul_int]; simp only [Bool.and_assoc]
    · have hbf : ((w == x) && (x == y)) = false := by
        by_cases ha : w = x
        · subst ha; rw [beq_self_eq_true, Bool.true_and, beq_false_of_ne (fun hb => h ⟨rfl, hb⟩)]
        · rw [beq_false_of_ne ha, Bool.false_and]
      dsimp only [ewx, exy]; rw [hbf]; simp
  have ht8 : (if (w != x && x == y && y == z) then (if bw && !bx then F w x x x else 0) else 0) =
      Int.ofNat (if !ewx && exy && eyz && bw && !bx then 1 else 0) * F w x y z := by
    rw [hwx_ne]
    by_cases h : x = y ∧ y = z
    · rcases h with ⟨rfl, rfl⟩; dsimp only [exy, eyz]; simp only [beq_self_eq_true, Bool.and_true]
      rw [ite_bool_ite_mul_int]; simp only [Bool.and_assoc]
    · have hbf : ((x == y) && (y == z)) = false := by
        by_cases ha : x = y
        · subst ha; rw [beq_self_eq_true, Bool.true_and, beq_false_of_ne (fun hb => h ⟨rfl, hb⟩)]
        · rw [beq_false_of_ne ha, Bool.false_and]
      dsimp only [exy, eyz]
      have hbf2 : (!ewx && (x == y) && (y == z)) = false := by rw [Bool.and_assoc, hbf, Bool.and_false]
      rw [hbf2]; simp
  have ht9 : (if (w == x && x == y && y == z) then (if !bw then F w w w w else 0) else 0) =
      Int.ofNat (if ewx && exy && eyz && !bw then 1 else 0) * F w x y z := by
    by_cases h : w = x ∧ x = y ∧ y = z
    · rcases h with ⟨rfl, rfl, rfl⟩; dsimp only [ewx, exy, eyz]; simp only [beq_self_eq_true, Bool.true_and, ↓reduceIte]
      exact ite_bool_mul_int _ _
    · have hbf : ((w == x) && (x == y) && (y == z)) = false := by
        by_cases ha : w = x
        · subst ha; by_cases hb : w = y
          · subst hb; rw [beq_self_eq_true, Bool.true_and, Bool.true_and, beq_false_of_ne (fun hc => h ⟨rfl, rfl, hc⟩)]
          · rw [beq_self_eq_true, Bool.true_and, beq_false_of_ne hb, Bool.false_and]
        · rw [beq_false_of_ne ha, Bool.false_and, Bool.false_and]
      dsimp only [ewx, exy, eyz]; rw [hbf]; simp
  have hsum : ∀ (v0 d1 d2 d3 d4 d5 d6 d7 d8 d9 : Int) (c1 c2 c3 c4 c5 c6 c7 c8 c9 : Bool),
      (let v1 := if c1 then v0 + d1 else v0
       let v2 := if c2 then v1 + d2 else v1
       let v3 := if c3 then v2 + d3 else v2
       let v4 := if c4 then v3 + d4 else v3
       let v5 := if c5 then v4 + d5 else v4
       let v6 := if c6 then v5 + d6 else v5
       let v7 := if c7 then v6 + d7 else v6
       let v8 := if c8 then v7 + d8 else v7
       if c9 then v8 + d9 else v8) =
      v0 + (if c1 then d1 else 0) + (if c2 then d2 else 0) + (if c3 then d3 else 0) +
      (if c4 then d4 else 0) + (if c5 then d5 else 0) + (if c6 then d6 else 0) +
      (if c7 then d7 else 0) + (if c8 then d8 else 0) + (if c9 then d9 else 0) := by
    intro v0 d1 d2 d3 d4 d5 d6 d7 d8 d9 c1 c2 c3 c4 c5 c6 c7 c8 c9
    have hstep : ∀ (a d : Int) (c : Bool), (if c then a + d else a) = a + (if c then d else 0) := by
      intro a d c; cases c <;> simp
    dsimp only
    repeat rw [hstep]
  rw [hsum, ht0, ht1, ht2, ht3, ht4, ht5, ht6, ht7, ht8, ht9]
  have hfact : ∀ (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 : Nat) (v : Int),
      Int.ofNat a0 * v + Int.ofNat a1 * v + Int.ofNat a2 * v + Int.ofNat a3 * v + Int.ofNat a4 * v +
      Int.ofNat a5 * v + Int.ofNat a6 * v + Int.ofNat a7 * v + Int.ofNat a8 * v + Int.ofNat a9 * v =
      Int.ofNat (a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9) * v := by
    intro a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 v; simp only [ofNat_add_eq, Int.add_mul]
  rw [hfact]
  change Int.ofNat (s4HitCount bw bx by' bz ewx exy eyz) * F w x y z = F w x y z
  rw [hcnt]
  cases h2d : s4TwoDiffOut bw bx by' bz ewx exy eyz
  · simp
  · simp only [↓reduceIte, show Int.ofNat 0 = 0 from rfl, Int.zero_mul]
    symm
    have hzero_pair : ∀ p q r s, sort4 p q r s = (w, x, y, z) → inSup p = false → inSup q = false → p ≠ q → F w x y z = 0 :=
      fun p q r s hp h1 h2 hne => by rw [← hF_perm p q r s hp]; exact hZero2 p q r s h1 h2 hne
    unfold s4TwoDiffOut at h2d
    simp only [Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true'] at h2d
    rcases h2d with (((((⟨⟨h1, h2⟩, hne⟩ | ⟨⟨h1, h2⟩, hne⟩) | ⟨⟨h1, h2⟩, hne⟩) | ⟨⟨h1, h2⟩, hne⟩) | ⟨⟨h1, h2⟩, hne⟩) | ⟨⟨h1, h2⟩, hne⟩)
    · exact hZero2 w x y z h1 h2 (by dsimp [ewx] at hne; exact beq_eq_false_iff_ne.mp hne)
    · exact hzero_pair w y x z (by unfold sort4; simp only [sort2_eq_min_max]; refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega)))) h1 h2
        (by dsimp [ewx, exy] at hne; intro h; have h12 : w = x ∧ x = y := (by omega); simp [h12.1, h12.2] at hne)
    · exact hzero_pair w z x y (by unfold sort4; simp only [sort2_eq_min_max]; refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega)))) h1 h2
        (by dsimp [ewx, exy, eyz] at hne; intro h; have h123 : w = x ∧ x = y ∧ y = z := (by omega); simp [h123.1, h123.2.1, h123.2.2] at hne)
    · exact hzero_pair x y w z (by unfold sort4; simp only [sort2_eq_min_max]; refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega)))) h1 h2
        (by dsimp [exy] at hne; exact beq_eq_false_iff_ne.mp hne)
    · exact hzero_pair x z w y (by unfold sort4; simp only [sort2_eq_min_max]; refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega)))) h1 h2
        (by dsimp [exy, eyz] at hne; intro h; have h23 : x = y ∧ y = z := (by omega); simp [h23.1, h23.2] at hne)
    · exact hzero_pair y z w x (by unfold sort4; simp only [sort2_eq_min_max]; refine Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (Prod.ext (by dsimp only; omega) (by dsimp only; omega)))) h1 h2
        (by dsimp [eyz] at hne; exact beq_eq_false_iff_ne.mp hne)


private theorem dotKronCancel_negP2 (x wRev : P2) :
    dotKronCancel (negP2 x) wRev = negP2 (dotKronCancel x wRev) := by
  unfold dotKronCancel negP2; dsimp only
  rw [Nat.add_comm (x.n * wRev.p) (x.p * wRev.n), Nat.add_comm (x.n * wRev.n) (x.p * wRev.p)]

private theorem map64Dot_get (wP : P2) (m : Vec8 (Vec8 P2)) (r c : Nat) (hr : r < 8) (hc : c < 8) :
    ((map64Dot wP m).get r).get c = dotKronCancel ((m.get r).get c) wP := by
  have hrow : ∀ (v : Vec8 P2),
      (⟨dotKronCancel v.e0 wP, dotKronCancel v.e1 wP, dotKronCancel v.e2 wP, dotKronCancel v.e3 wP,
        dotKronCancel v.e4 wP, dotKronCancel v.e5 wP, dotKronCancel v.e6 wP, dotKronCancel v.e7 wP⟩ : Vec8 P2).get c =
      dotKronCancel (v.get c) wP := by
    intro v
    match c with
    | 0 => rfl | 1 => rfl | 2 => rfl | 3 => rfl | 4 => rfl | 5 => rfl | 6 => rfl | 7 => rfl
    | _ + 8 => omega
  unfold map64Dot
  match r with
  | 0 => exact hrow m.e0 | 1 => exact hrow m.e1 | 2 => exact hrow m.e2 | 3 => exact hrow m.e3
  | 4 => exact hrow m.e4 | 5 => exact hrow m.e5 | 6 => exact hrow m.e6 | 7 => exact hrow m.e7
  | _ + 8 => omega

private theorem evalMat64R8_map64Dot (wP : P2) (m : Vec8 (Vec8 P2)) (mask8 : Nat) :
    evalMat64R8 (map64Dot wP m) mask8 = dotKronCancel (evalMat64R8 m mask8) wP := by
  unfold evalMat64R8; dsimp only
  let m6 := (mask8 / 2) % 64
  let idx := if (mask8 / 128) % 2 == 1 then 63 - m6 else m6
  have hidx : idx < 64 := by dsimp only [idx, m6]; split <;> omega
  exact map64Dot_get wP m (idx / 8) (idx % 8) (by omega) (by omega)

private theorem evalMat128R12_map64Dot (wP : P2) (lo hi : Vec8 (Vec8 P2)) (mask8 : Nat) :
    evalMat128R12 (map64Dot wP lo) (map64Dot wP hi) mask8 =
      dotKronCancel (evalMat128R12 lo hi mask8) wP := by
  unfold evalMat128R12; dsimp only
  let m7 := mask8 % 128
  have hm7 : m7 < 128 := Nat.mod_lt _ (by omega)
  by_cases h7 : ((mask8 / 128) % 2 == 1) = true
  · simp only [h7, ↓reduceIte]
    let idx := 127 - m7
    by_cases hhi : (idx / 64 == 0) = true
    · rw [if_pos hhi, if_pos hhi]
      have hidx64 : idx < 64 := by simp only [beq_iff_eq] at hhi; omega
      rw [map64Dot_get wP lo (idx / 8) (idx % 8) (by omega) (by omega), dotKronCancel_negP2]
    · rw [if_neg hhi, if_neg hhi]
      have hidx_ge : 64 ≤ idx ∧ idx < 128 := by
        have hne : idx / 64 ≠ 0 := fun he => hhi (beq_iff_eq.mpr he); omega
      rw [map64Dot_get wP hi ((idx - 64) / 8) (idx % 8) (by omega) (by omega), dotKronCancel_negP2]
  · simp only [h7, Bool.false_eq_true, ↓reduceIte]
    by_cases hhi : (m7 / 64 == 0) = true
    · rw [if_pos hhi, if_pos hhi]
      have hm7_64 : m7 < 64 := by simp only [beq_iff_eq] at hhi; omega
      exact map64Dot_get wP lo (m7 / 8) (m7 % 8) (by omega) (by omega)
    · rw [if_neg hhi, if_neg hhi]
      have hm7_ge : 64 ≤ m7 := by
        have hne : m7 / 64 ≠ 0 := fun he => hhi (beq_iff_eq.mpr he); omega
      exact map64Dot_get wP hi ((m7 - 64) / 8) (m7 % 8) (by omega) (by omega)

private theorem shiftVec8_get (w : Vec8 Int) (d r : Nat) (hr : r < 8) :
    (shiftVec8 w d).get r = w.get ((r + d) % 8) := by
  unfold shiftVec8
  match r with
  | 0 => change w.get (d % 8) = w.get ((0 + d) % 8); rw [Nat.zero_add]
  | 1 => rfl | 2 => rfl | 3 => rfl | 4 => rfl | 5 => rfl | 6 => rfl | 7 => rfl
  | _ + 8 => omega

private theorem w12d_pack_spec (w : Vec8 Int) (hw : ∀ r, r < 8 → Int.natAbs (w.get r) ≤ 400000000)
    (d : Nat) : P2RevRepr 400000000 (packW8Rev (shiftVec8 w d)) (fun r => w.get ((r + d) % 8)) := by
  have h1 := packW8Rev_spec (shiftVec8 w d) 400000000 (fun r hr => by
    rw [shiftVec8_get w d r hr]; exact hw _ (Nat.mod_lt _ (by omega)))
  rcases h1 with ⟨wp, wn, hBw, hp, hn⟩
  refine ⟨wp, wn, fun r hr => ?_, hp, hn⟩
  have h := hBw r hr; dsimp only at h ⊢; rw [shiftVec8_get w d r hr] at h; exact h

private theorem sumShiftedVec8P2_spec (w : Vec8 Int) (hw : ∀ r, r < 8 → Int.natAbs (w.get r) ≤ 400000000)
    (k0Num32 : Vec16I) (sup : List Nat) (outerCnt : Vec8 Nat)
    (hcnt : ∀ d, d < 8 → outerCnt.get d = sumNat 16 (fun p =>
      if sup.contains p = false ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d then 1 else 0)) :
    P2RevRepr 6400000000 (sumShiftedVec8P2 w outerCnt) (fun r =>
      sumInt 16 (fun p => if sup.contains p = false then
        match phaseIdx8Nat (2 * k0Num32.getNat p) with | some d => w.get ((r + d) % 8) | none => 0
      else 0)) := by
  let entry (r : Nat) : Int :=
    Int.ofNat outerCnt.e0 * w.get r +
    Int.ofNat outerCnt.e1 * w.get ((r + 1) % 8) +
    Int.ofNat outerCnt.e2 * w.get ((r + 2) % 8) +
    Int.ofNat outerCnt.e3 * w.get ((r + 3) % 8) +
    Int.ofNat outerCnt.e4 * w.get ((r + 4) % 8) +
    Int.ofNat outerCnt.e5 * w.get ((r + 5) % 8) +
    Int.ofNat outerCnt.e6 * w.get ((r + 6) % 8) +
    Int.ofNat outerCnt.e7 * w.get ((r + 7) % 8)
  have hentry_eq : ∀ r, r < 8 → entry r =
      sumInt 16 (fun p => if sup.contains p = false then
        match phaseIdx8Nat (2 * k0Num32.getNat p) with | some d => w.get ((r + d) % 8) | none => 0
      else 0) := by
    intro r hr
    have hr0 : (r + 0) % 8 = r := by omega
    have hsum8 : entry r = sumInt 8 (fun d => Int.ofNat (outerCnt.get d) * w.get ((r + d) % 8)) := by
      have hsum8I : ∀ g : Nat → Int, sumInt 8 g = g 0 + g 1 + g 2 + g 3 + g 4 + g 5 + g 6 + g 7 := fun _ => by
        simp only [sumInt, Int.zero_add]
      rw [hsum8I]; unfold entry; simp only [Vec8.get, hr0]
    rw [hsum8]
    have hswap : ∀ n, sumInt 8 (fun d => Int.ofNat (sumNat n (fun p =>
        if sup.contains p = false ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d then 1 else 0)) * w.get ((r + d) % 8)) =
        sumInt n (fun p => if sup.contains p = false then
          match phaseIdx8Nat (2 * k0Num32.getNat p) with | some d => w.get ((r + d) % 8) | none => 0
        else 0) := by
      intro n; induction n with
      | zero =>
        simp only [sumNat, sumInt, show Int.ofNat 0 = 0 from rfl, Int.zero_mul]
        exact sumInt_zero 8
      | succ m ih =>
        have hstep : ∀ d, d < 8 →
            Int.ofNat (sumNat (m + 1) (fun p => if sup.contains p = false ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d then 1 else 0)) * w.get ((r + d) % 8) =
            Int.ofNat (sumNat m (fun p => if sup.contains p = false ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d then 1 else 0)) * w.get ((r + d) % 8) +
            (if sup.contains m = false ∧ phaseIdx8Nat (2 * k0Num32.getNat m) = some d then w.get ((r + d) % 8) else 0) := by
          intro d _
          rw [sumNat_succ, ofNat_add_eq, Int.add_mul]
          by_cases hc : sup.contains m = false ∧ phaseIdx8Nat (2 * k0Num32.getNat m) = some d
          · rw [if_pos hc, if_pos hc]; simp
          · rw [if_neg hc, if_neg hc]; simp
        rw [sumInt_congr hstep, sumInt_add, ih]
        rw [sumInt_succ m]; congr 1
        cases hcon : sup.contains m
        · simp only [↓reduceIte]
          cases hph : phaseIdx8Nat (2 * k0Num32.getNat m) with
          | none =>
            rw [sumInt_congr (g := fun _ => (0 : Int)) (fun d _ => by simp [hph]), sumInt_zero]
          | some dlt =>
            have hdlt : dlt < 8 := (phaseIdx8Nat_spec hph).2.1
            rw [sumInt_congr (g := fun d => if d = dlt then w.get ((r + dlt) % 8) else 0) (fun d _ => by
              by_cases hdd : d = dlt
              · subst hdd; simp [hph]
              · have : (some dlt = some d) ↔ False := by simp [show dlt ≠ d by omega]
                simp [hph, this, hdd]),
              sumInt_single 8 dlt (w.get ((r + dlt) % 8)) hdlt]
        · simp only [Bool.true_eq_false, ↓reduceIte, false_and]
          exact sumInt_zero 8
    rw [sumInt_congr (fun d hd => by rw [hcnt d hd]), hswap 16]
  have hentry_abs : ∀ r, r < 8 → Int.natAbs (entry r) ≤ 6400000000 := by
    intro r hr
    rw [hentry_eq r hr]
    have hrec : ∀ n, Int.natAbs (sumInt n (fun p => if sup.contains p = false then
        match phaseIdx8Nat (2 * k0Num32.getNat p) with | some d => w.get ((r + d) % 8) | none => 0 else 0)) ≤ n * 400000000 := by
      intro n; induction n with
      | zero => simp [sumInt]
      | succ m ih =>
        rw [sumInt_succ]
        have htri : ∀ a b : Int, Int.natAbs (a + b) ≤ Int.natAbs a + Int.natAbs b := Int.natAbs_add_le
        have hterm : Int.natAbs (if sup.contains m = false then
            match phaseIdx8Nat (2 * k0Num32.getNat m) with | some d => w.get ((r + d) % 8) | none => 0 else 0) ≤ 400000000 := by
          split
          · cases phaseIdx8Nat (2 * k0Num32.getNat m) with
            | none => exact Nat.zero_le _
            | some d => exact hw _ (Nat.mod_lt _ (by omega))
          · exact Nat.zero_le _
        have := Nat.le_trans (htri _ _) (Nat.add_le_add ih hterm)
        rw [Nat.succ_mul]; exact this
    exact hrec 16
  have hget_entry : ∀ r, r < 8 →
      (⟨entry 0, entry 1, entry 2, entry 3, entry 4, entry 5, entry 6, entry 7⟩ : Vec8 Int).get r = entry r := by
    intro r hr
    match r with
    | 0 => rfl | 1 => rfl | 2 => rfl | 3 => rfl | 4 => rfl | 5 => rfl | 6 => rfl | 7 => rfl
    | _ + 8 => omega
  have hpk := packW8Rev_spec ⟨entry 0, entry 1, entry 2, entry 3, entry 4, entry 5, entry 6, entry 7⟩ 6400000000
    (fun r hr => by rw [hget_entry r hr]; exact hentry_abs r hr)
  rcases hpk with ⟨wp, wn, hBw, hp, hn⟩
  refine ⟨wp, wn, fun r hr => ?_, hp, hn⟩
  have h := hBw r hr
  dsimp only at h ⊢
  rw [hget_entry r hr, hentry_eq r hr] at h
  exact h

private theorem addActiveDltsP2_spec {B scale : Nat} {d : P2} {fd : Nat → Int}
    {wTab : Vec8 P2} {w : Vec8 Int} {k0Num32 : Vec16I} {sup : List Nat}
    {outerMask : Vec8 Nat} {cell : SWAR16} {fCell : Nat → Int}
    (hscale : scale ≤ 16)
    (hd : P2Repr 128 d fd)
    (hw : ∀ r, r < 8 → Int.natAbs (w.get r) ≤ 400000000)
    (hwTab : ∀ dlt, dlt < 8 → wTab.get dlt = packW8Rev (shiftVec8 w dlt))
    (hmsk : ∀ dlt, dlt < 8 → outerMask.get dlt = sumNat 16 (fun p =>
      (if sup.contains p = false ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some dlt then 1 else 0) * sh56_1 ^ p))
    (hcell : SWAR16Repr B cell fCell) :
    SWAR16Repr (B + 8 * scale * 51200000000) (addActiveDltsP2 d scale wTab (collectActiveDlts outerMask 8 []) cell)
      (fun p => fCell p +
        if sup.contains p = false then
          match phaseIdx8Nat (2 * k0Num32.getNat p) with
          | some dlt => Int.ofNat scale * sumInt 8 (fun r => fd r * w.get ((r + dlt) % 8))
          | none => 0
        else 0) := by
  let ind (dlt p : Nat) : Bool :=
    !sup.contains p && (match phaseIdx8Nat (2 * k0Num32.getNat p) with | some d' => d' == dlt | none => false)
  have hind_iff : ∀ dlt p, (ind dlt p = true) ↔ (sup.contains p = false ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some dlt) := by
    intro dlt p; unfold ind
    cases sup.contains p <;> cases hph : phaseIdx8Nat (2 * k0Num32.getNat p) with
    | none => simp
    | some d' => simp [beq_iff_eq]
  have hmsk' : ∀ dlt, dlt < 8 → outerMask.get dlt = sumNat 16 (fun p => (if ind dlt p then 1 else 0) * sh56_1 ^ p) := by
    intro dlt hdlt; rw [hmsk dlt hdlt]; apply sumNat_congr; intro p _
    by_cases hc : ind dlt p = true
    · rw [if_pos hc, if_pos ((hind_iff dlt p).mp hc)]
    · have hf : ind dlt p = false := by cases h : ind dlt p with | false => rfl | true => exact False.elim (hc h)
      rw [if_neg (fun h => hc ((hind_iff dlt p).mpr h)), hf, if_neg (by decide)]
  rcases collectActiveDlts_spec outerMask ind hmsk' with ⟨hlen, hmem, hfld⟩
  have hloop : ∀ (l : List (Nat × Nat)) (B0 : Nat) (cur : SWAR16) (fCur : Nat → Int),
      (∀ dlt m, (dlt, m) ∈ l → dlt < 8 ∧ m = outerMask.get dlt) →
      SWAR16Repr B0 cur fCur →
      SWAR16Repr (B0 + l.length * (scale * 51200000000)) (addActiveDltsPN d scale wTab l cur.1 cur.2)
        (fun p => fCur p + l.foldl (fun acc (dlt, _) =>
          acc + if ind dlt p then Int.ofNat scale * sumInt 8 (fun r => fd r * w.get ((r + dlt) % 8)) else 0) 0) := by
    intro l
    induction l with
    | nil =>
      intro B0 cur fCur _ hcur
      unfold addActiveDltsPN
      refine SWAR16Repr_congr (fun p _ => by simp) (SWAR16Repr_mono (by simp) hcur)
    | cons hdL tl ih =>
      intro B0 cur fCur hmemL hcur
      rcases hdL with ⟨dlt, omask⟩
      have hhd := hmemL dlt omask (List.mem_cons_self ..)
      have hw12 : P2RevRepr 400000000 (wTab.get dlt) (fun r => w.get ((r + dlt) % 8)) := by
        rw [hwTab dlt hhd.1]; exact w12d_pack_spec w hw dlt
      have hdot := dotKronCancel_spec hd hw12 (by decide +kernel)
      dsimp only at hdot
      have hom : omask = sumNat 16 (fun p => (if ind dlt p then 1 else 0) * sh56_1 ^ p) := by
        rw [hhd.2]; exact hmsk' dlt hhd.1
      have hstep := SWAR16Repr_addScaledMask (dB := scale * 51200000000) (scale := scale) hcur
        (Nat.mul_le_mul_left scale hdot.1) (Nat.mul_le_mul_left scale hdot.2.1) hdot.2.2 hom
      have hrec := ih (B0 + scale * 51200000000) _ _ (fun d' m' hm => hmemL d' m' (List.mem_cons_of_mem _ hm)) hstep
      unfold addActiveDltsPN
      refine SWAR16Repr_mono (by simp only [List.length_cons, Nat.succ_mul]; omega) (SWAR16Repr_congr ?_ hrec)
      intro p _
      simp only [List.foldl_cons, Int.zero_add]
      rw [foldl_add_int_shift tl _ (if ind dlt p then Int.ofNat scale * sumInt 8 (fun r => fd r * w.get ((r + dlt) % 8)) else 0)]; omega
  unfold addActiveDltsP2
  have hres := hloop (collectActiveDlts outerMask 8 []) B cell fCell hmem hcell
  refine SWAR16Repr_mono (by
    rw [Nat.mul_assoc 8 scale 51200000000]
    exact Nat.add_le_add_left (Nat.mul_le_mul_right (scale * 51200000000) hlen) B) (SWAR16Repr_congr ?_ hres)
  intro p hp
  rw [hfld (fun dlt => Int.ofNat scale * sumInt 8 (fun r => fd r * w.get ((r + dlt) % 8))) p hp]
  congr 1
  cases hcon : sup.contains p
  · simp only [↓reduceIte]
    cases hph : phaseIdx8Nat (2 * k0Num32.getNat p) with
    | none =>
      rw [sumInt_congr (g := fun _ => (0 : Int)) (fun dlt _ => by
        have hf : ind dlt p = false := by unfold ind; rw [hcon, hph]; rfl
        simp [hf]), sumInt_zero]
    | some d0 =>
      have hd0 : d0 < 8 := (phaseIdx8Nat_spec hph).2.1
      rw [sumInt_congr (g := fun dlt => if dlt = d0 then Int.ofNat scale * sumInt 8 (fun r => fd r * w.get ((r + d0) % 8)) else 0) (fun dlt _ => by
        by_cases he : dlt = d0
        · subst he; have ht : ind dlt p = true := by unfold ind; rw [hcon, hph]; simp
          simp [ht]
        · have hf : ind dlt p = false := by unfold ind; rw [hcon, hph]; simp [show d0 ≠ dlt by omega]
          simp [hf, he]),
        sumInt_single 8 d0 _ hd0]
  · simp only [Bool.true_eq_false, ↓reduceIte]
    rw [sumInt_congr (g := fun _ => (0 : Int)) (fun dlt _ => by
      have hf : ind dlt p = false := by unfold ind; rw [hcon]; rfl
      simp [hf]), sumInt_zero]

private def supR8Vecs (sup : List Nat) : List Vec16I :=
  (List.range 64).map fun b => vec16OfEntries (mkSignsR8 b 0 1 [] sup)

private def supR12Vecs (sup : List Nat) : List Vec16I :=
  ((List.range 16).filter (fun p => !sup.contains p)).flatMap fun pOut =>
    (List.range 128).map fun b => vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] sup)

private theorem foldl_filter_range16 (pred : Nat → Bool) (f : Nat → Int) :
    ((List.range 16).filter pred).foldl (fun acc p => acc + f p) (0 : Int) =
      sumInt 16 (fun p => if pred p then f p else 0) := by
  have hgen : ∀ (l : List Nat),
      (l.filter pred).foldl (fun acc p => acc + f p) (0 : Int) =
        l.foldl (fun acc p => acc + if pred p then f p else 0) (0 : Int) := by
    intro l; induction l with
    | nil => rfl
    | cons a tl ih =>
      simp only [List.filter_cons, List.foldl_cons, Int.zero_add]
      cases pred a
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact ih
      · simp only [↓reduceIte, List.foldl_cons, Int.zero_add]
        rw [foldl_add_int_shift (l := tl.filter pred), foldl_add_int_shift (l := tl), ih]
  rw [hgen, foldl_add_int_range]

private theorem BaseAccRepr_mono {B1 B2 : Nat} {st : BaseAcc} {R8L R12L : List Vec16I} {k0Num32 : Vec16I}
    (hle : B1 ≤ B2) (hR : BaseAccRepr B1 st R8L R12L k0Num32) : BaseAccRepr B2 st R8L R12L k0Num32 := by
  rcases hR with ⟨h1, h2, h3, h4, ⟨g3T, g3O2, g3O3, hg1, hg2, hg3, hg4⟩, ⟨s4T, s4O2, s4O3, s4O4, hs1, hs2, hs3, hs4, hs5⟩⟩
  exact ⟨h1, SWAR16Repr_mono hle h2, fun a ha => SWAR16Repr_mono hle (h3 a ha), fun a ha => SWAR16Repr_mono hle (h4 a ha),
    ⟨g3T, g3O2, g3O3, fun a b ha hb => SWAR16Repr_mono hle (hg1 a b ha hb), fun a ha => SWAR16Repr_mono hle (hg2 a ha), SWAR16Repr_mono hle hg3, hg4⟩,
    ⟨s4T, s4O2, s4O3, s4O4, fun a b c ha hb hc => SWAR16Repr_mono hle (hs1 a b c ha hb hc), fun a b ha hb => SWAR16Repr_mono hle (hs2 a b ha hb),
     fun a ha => SWAR16Repr_mono hle (hs3 a ha), SWAR16Repr_mono hle hs4, hs5⟩⟩

private theorem int_mul_rearr_1_2 (w s : Int) : w * s * 2 = 2 * (s * w) := by
  rw [Int.mul_comm w s, Int.mul_comm (s * w) 2]

private theorem int_mul_rearr_2_2 (w s1 s2 : Int) : w * s1 * s2 * 2 = 2 * (s1 * s2 * w) := by
  rw [Int.mul_assoc w s1 s2, Int.mul_comm w (s1 * s2), Int.mul_comm (s1 * s2 * w) 2]

private theorem int_mul_rearr_1_4 (w s : Int) : w * s * 2 * 2 = 4 * (s * w) := by
  rw [Int.mul_assoc (w * s) 2 2, show (2 : Int) * 2 = 4 from rfl, Int.mul_comm w s, Int.mul_comm (s * w) 4]

private theorem int_mul_rearr_0_8 (w : Int) : w * 2 * 2 * 2 = 8 * w := by
  rw [Int.mul_assoc (w * 2) 2 2, Int.mul_assoc w 2 (2 * 2), show (2 : Int) * (2 * 2) = 8 from rfl, Int.mul_comm w 8]

private theorem int_mul_rearr_3_2 (w s1 s2 s3 : Int) : w * s1 * s2 * s3 * 2 = 2 * (s1 * s2 * s3 * w) := by
  rw [Int.mul_assoc w s1 s2, Int.mul_assoc w (s1 * s2) s3, Int.mul_comm w (s1 * s2 * s3), Int.mul_comm (s1 * s2 * s3 * w) 2]

private theorem int_mul_rearr_2_4 (w s1 s2 : Int) : w * s1 * s2 * 2 * 2 = 4 * (s1 * s2 * w) := by
  rw [Int.mul_assoc (w * s1 * s2) 2 2, show (2 : Int) * 2 = 4 from rfl,
      Int.mul_assoc w s1 s2, Int.mul_comm w (s1 * s2), Int.mul_comm (s1 * s2 * w) 4]

private theorem int_mul_rearr_1_8 (w s : Int) : w * s * 2 * 2 * 2 = 8 * (s * w) := by
  rw [Int.mul_assoc (w * s * 2) 2 2, Int.mul_assoc (w * s) 2 (2 * 2), show (2 : Int) * (2 * 2) = 8 from rfl,
      Int.mul_comm w s, Int.mul_comm (s * w) 8]

private theorem int_mul_rearr_0_16 (w : Int) : w * 2 * 2 * 2 * 2 = 16 * w := by
  rw [Int.mul_assoc (w * 2 * 2) 2 2, Int.mul_assoc (w * 2) 2 (2 * 2), Int.mul_assoc w 2 (2 * (2 * 2)),
      show (2 : Int) * (2 * (2 * 2)) = 16 from rfl, Int.mul_comm w 16]

private theorem int_mul_rearr_3 (w s1 s2 s3 : Int) : w * s1 * s2 * s3 = s1 * s2 * s3 * w := by
  rw [Int.mul_assoc w s1 s2, Int.mul_assoc w (s1 * s2) s3, Int.mul_comm w (s1 * s2 * s3)]

private theorem int_mul_rearr_4 (w s1 s2 s3 s4 : Int) : w * s1 * s2 * s3 * s4 = s1 * s2 * s3 * s4 * w := by
  rw [Int.mul_assoc w s1 s2, Int.mul_assoc w (s1 * s2) s3, Int.mul_assoc w (s1 * s2 * s3) s4,
      Int.mul_comm w (s1 * s2 * s3 * s4)]

private theorem int_add9_rearr (p a0 a1 a2 a3 b0 b1 b2 b3 : Int) :
    (((p + a0) + b0) + (a1 + b1)) + ((a2 + b2) + (a3 + b3)) =
    (((p + a0) + a1) + (a2 + a3)) + ((b0 + b1) + (b2 + b3)) := by omega

private theorem int_add4_swap (a b c d : Int) :
    (a + b) + (c + d) = (a + c) + (b + d) := by omega

private theorem bool_false_or_true (b : Bool) : b = false ∨ b = true := by
  cases b <;> simp

private theorem int_add_congr {a b c d : Int} (h1 : a = b) (h2 : c = d) : a + c = b + d := by
  rw [h1, h2]

private instance instDecidableExistsRange (lo hi : Nat) (P : Nat → Prop) [∀ x, Decidable (P x)] :
    Decidable (∃ x, lo ≤ x ∧ x < hi ∧ P x) :=
  decidable_of_iff (∃ x, x < hi ∧ lo ≤ x ∧ P x)
    ⟨fun ⟨x, hlt, hle, hp⟩ => ⟨x, hle, hlt, hp⟩, fun ⟨x, hle, hlt, hp⟩ => ⟨x, hlt, hle, hp⟩⟩

set_option maxHeartbeats 800000 in
private theorem buildSupportCombined_spec {k0Num32 : Vec16I} {B : Nat} {st st' : BaseAcc}
    {R8L R12L : List Vec16I} {sup : List Nat}
    (hsup : isValidSup sup = true)
    (hst : BaseAccRepr B st R8L R12L k0Num32)
    (hstep : buildSupportCombined k0Num32 st sup = some st') :
    (∀ v ∈ supR8Vecs sup, (dot16 v k0Num32) % 4 = 0) ∧
    (∀ v ∈ supR12Vecs sup, (dot16 v k0Num32) % 4 = 0) ∧
    BaseAccRepr (B + 250000000000000) st' (R8L ++ supR8Vecs sup) (R12L ++ supR12Vecs sup) k0Num32 := by
  -- Destructure `sup = [s0, s1, s2, s3, s4, s5, s6, s7]` with strict order `s0 < ... < s7 < 16`!
  match sup with
  | [s0, s1, s2, s3, s4, s5, s6, s7] =>
    simp only [isValidSup, decide_eq_true_eq] at hsup
    let supL : List Nat := [s0, s1, s2, s3, s4, s5, s6, s7]
    let supV : Vec8 Nat := ⟨s0, s1, s2, s3, s4, s5, s6, s7⟩
    have hsupV_lt : ∀ a, a < 8 → supV.get a < 16 := by
      intro a ha
      match a with
      | 0 => simp only [supV, Vec8.get]; omega | 1 => simp only [supV, Vec8.get]; omega
      | 2 => simp only [supV, Vec8.get]; omega | 3 => simp only [supV, Vec8.get]; omega
      | 4 => simp only [supV, Vec8.get]; omega | 5 => simp only [supV, Vec8.get]; omega
      | 6 => simp only [supV, Vec8.get]; omega | 7 => simp only [supV, Vec8.get]; omega
      | _ + 8 => omega
    have hsupV_strict : ∀ a b, a < 8 → b < 8 → a < b → supV.get a < supV.get b := by
      have hstep : ∀ k, k < 7 → supV.get k < supV.get (k + 1) := by
        intro k hk
        match k with
        | 0 => exact hsup.1 | 1 => exact hsup.2.1 | 2 => exact hsup.2.2.1 | 3 => exact hsup.2.2.2.1
        | 4 => exact hsup.2.2.2.2.1 | 5 => exact hsup.2.2.2.2.2.1 | 6 => exact hsup.2.2.2.2.2.2.1
        | _ + 7 => omega
      have hrec : ∀ (d a : Nat), a + d + 1 < 8 → supV.get a < supV.get (a + d + 1) := by
        intro d; induction d with
        | zero => intro a ha; exact hstep a (by omega)
        | succ d' ih => intro a ha; exact Nat.lt_trans (ih a (by omega)) (hstep (a + d' + 1) (by omega))
      intro a b ha hb hab
      have := hrec (b - a - 1) a (by omega)
      rw [show a + (b - a - 1) + 1 = b by omega] at this
      exact this
    have hsupV_inj : ∀ a b, a < 8 → b < 8 → supV.get a = supV.get b → a = b := by
      intro a b ha hb heq
      by_cases h1 : a < b
      · have := hsupV_strict a b ha hb h1; omega
      · by_cases h2 : b < a
        · have := hsupV_strict b a hb ha h2; omega
        · omega
    have hsupV_le_iff : ∀ a b, a < 8 → b < 8 → (supV.get a ≤ supV.get b ↔ a ≤ b) := by
      intro a b ha hb; constructor
      · intro hle
        by_cases h : b < a
        · have := hsupV_strict b a hb ha h; omega
        · omega
      · intro hle
        by_cases h : a = b
        · subst h; exact Nat.le_refl _
        · exact Nat.le_of_lt (hsupV_strict a b ha hb (by omega))
    have hsup_mem_iff : ∀ p, supL.contains p = true ↔ ∃ a, a < 8 ∧ supV.get a = p := by
      intro p
      rw [contains8_true_iff]
      constructor
      · intro h
        rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · exact ⟨0, by omega, rfl⟩
        · exact ⟨1, by omega, rfl⟩
        · exact ⟨2, by omega, rfl⟩
        · exact ⟨3, by omega, rfl⟩
        · exact ⟨4, by omega, rfl⟩
        · exact ⟨5, by omega, rfl⟩
        · exact ⟨6, by omega, rfl⟩
        · exact ⟨7, by omega, rfl⟩
      · rintro ⟨a, ha, rfl⟩
        match a with
        | 0 => exact Or.inl rfl
        | 1 => exact Or.inr (Or.inl rfl)
        | 2 => exact Or.inr (Or.inr (Or.inl rfl))
        | 3 => exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))
        | 4 => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))
        | 5 => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))
        | 6 => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))
        | 7 => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))))
        | _ + 8 => omega
    have hsup_get_in : ∀ a, a < 8 → supL.contains (supV.get a) = true :=
      fun a ha => (hsup_mem_iff _).mpr ⟨a, ha, rfl⟩
    unfold buildSupportCombined at hstep
    simp only [listToVec8Nat] at hstep
    cases hm8 : buildMat64Phase (k0Num32.getNat s0) (k0Num32.getNat s1) (k0Num32.getNat s2) (k0Num32.getNat s3)
        (k0Num32.getNat s4) (k0Num32.getNat s5) (k0Num32.getNat s6) (k0Num32.getNat s7) with
    | none => simp [hm8] at hstep
    | some m8 =>
      cases hm12L : buildMat64Phase (k0Num32.getNat s6) (k0Num32.getNat s0) (k0Num32.getNat s1) (k0Num32.getNat s2)
          (k0Num32.getNat s3) (k0Num32.getNat s4) (k0Num32.getNat s5) (-k0Num32.getNat s7) with
      | none => simp [hm8, hm12L] at hstep
      | some m12Lo =>
        cases hm12H : buildMat64Phase (-k0Num32.getNat s6) (k0Num32.getNat s0) (k0Num32.getNat s1) (k0Num32.getNat s2)
            (k0Num32.getNat s3) (k0Num32.getNat s4) (k0Num32.getNat s5) (k0Num32.getNat s7) with
        | none => simp [hm8, hm12L, hm12H] at hstep
        | some m12Hi =>
          cases hout : collectOuters k0Num32 supL 16 (Vec8.replicate 0) (Vec8.replicate 0) [] with
          | none => dsimp only [supL] at hout; simp [hm8, hm12L, hm12H, hout] at hstep
          | some outT =>
            rcases outT with ⟨outerCnt, outerMask, outerDlts⟩
            have hout' : collectOuters k0Num32 [s0, s1, s2, s3, s4, s5, s6, s7] 16 (Vec8.replicate 0) (Vec8.replicate 0) [] =
                some (outerCnt, outerMask, outerDlts) := hout
            simp only [hm8, hm12L, hm12H, hout'] at hstep
            injection hstep with hst'_eq
            have hm8_sp := buildMat64Phase_spec hm8
            have hm12L_sp := buildMat64Phase_spec hm12L
            have hm12H_sp := buildMat64Phase_spec hm12H
            rcases collectOuters_spec hout with ⟨hout_ph, hout_cnt, hout_msk, hout_fld, hout_mem, hout_len⟩
            -- Phase functions for `R8` (`b < 64`), `R12` inner (`b < 128`), and `outer` (`pOut < 16`):
            let r8Of (b : Nat) : Nat :=
              match phaseIdx8Nat (phaseDot64 (k0Num32.getNat s0) (k0Num32.getNat s1) (k0Num32.getNat s2) (k0Num32.getNat s3)
                (k0Num32.getNat s4) (k0Num32.getNat s5) (k0Num32.getNat s6) (k0Num32.getNat s7) b) with
              | some r => r | none => 0
            let r12LoOf (b : Nat) : Nat :=
              match phaseIdx8Nat (phaseDot64 (k0Num32.getNat s6) (k0Num32.getNat s0) (k0Num32.getNat s1) (k0Num32.getNat s2)
                (k0Num32.getNat s3) (k0Num32.getNat s4) (k0Num32.getNat s5) (-k0Num32.getNat s7) b) with
              | some r => r | none => 0
            let r12HiOf (b : Nat) : Nat :=
              match phaseIdx8Nat (phaseDot64 (-k0Num32.getNat s6) (k0Num32.getNat s0) (k0Num32.getNat s1) (k0Num32.getNat s2)
                (k0Num32.getNat s3) (k0Num32.getNat s4) (k0Num32.getNat s5) (k0Num32.getNat s7) b) with
              | some r => r | none => 0
            let r12InOf (b : Nat) : Nat := if b < 64 then r12LoOf b else r12HiOf (b - 64)
            let dltOf (p : Nat) : Nat := match phaseIdx8Nat (2 * k0Num32.getNat p) with | some d => d | none => 0
            have hr8_ok : ∀ b, b < 64 →
                let v := vec16OfEntries (mkSignsR8 b 0 1 [] supL)
                (dot16 v k0Num32) % 4 = 0 ∧ r8Of b < 8 ∧ (phaseR8 k0Num32 v).val = r8Of b := by
              intro b hb
              rcases hm8_sp b hb with ⟨r, hr8, hph, _⟩
              have hr_def : r8Of b = r := by dsimp only [r8Of]; rw [hph]
              have hdot := dot16_supR8 k0Num32 s0 s1 s2 s3 s4 s5 s6 s7 b hsup
              have hphV : phaseIdx8Nat (dot16 (vec16OfEntries (mkSignsR8 b 0 1 [] supL)) k0Num32) = some r := by
                rw [hdot]; exact hph
              rcases phaseIdx8Nat_eq_phaseR8 hphV with ⟨hd4, _, hrEq⟩
              dsimp only; rw [hr_def, hrEq]; exact ⟨hd4, hr8, rfl⟩
            have hr12_ok : ∀ pOut b, pOut < 16 → supL.contains pOut = false → b < 128 →
                let v := vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)
                (dot16 v k0Num32) % 4 = 0 ∧ r12InOf b < 8 ∧
                (phaseR8 k0Num32 v).val = (r12InOf b + dltOf pOut) % 8 := by
              intro pOut b hpOut hpOut_n hb
              rcases hout_ph pOut hpOut hpOut_n with ⟨dlt, hdlt8, hphO⟩
              have hdlt_def : dltOf pOut = dlt := by dsimp only [dltOf]; rw [hphO]
              have hdot := dot16_supR12 k0Num32 s0 s1 s2 s3 s4 s5 s6 s7 pOut b hsup hpOut hpOut_n hb
              by_cases h64 : b < 64
              · rcases hm12L_sp b h64 with ⟨r, hr8, hphI, _⟩
                have hr_def : r12InOf b = r := by dsimp only [r12InOf, r12LoOf]; rw [if_pos h64, hphI]
                rcases phaseIdx8Nat_add_shift hphI hphO with ⟨hd4, hsh⟩
                rw [if_pos h64] at hdot
                refine ⟨by rw [hdot]; exact hd4, by rw [hr_def]; exact hr8, ?_⟩
                unfold phaseR8; dsimp only; rw [hdot, hsh, hr_def, hdlt_def]
              · rcases hm12H_sp (b - 64) (by omega) with ⟨r, hr8, hphI, _⟩
                have hr_def : r12InOf b = r := by dsimp only [r12InOf, r12HiOf]; rw [if_neg h64, hphI]
                rcases phaseIdx8Nat_add_shift hphI hphO with ⟨hd4, hsh⟩
                rw [if_neg h64] at hdot
                refine ⟨by rw [hdot]; exact hd4, by rw [hr_def]; exact hr8, ?_⟩
                unfold phaseR8; dsimp only; rw [hdot, hsh, hr_def, hdlt_def]
            -- Prove the two `% 4 = 0` claims immediately!
            have hr8_div4 : ∀ v ∈ supR8Vecs supL, (dot16 v k0Num32) % 4 = 0 := by
              intro v hv
              unfold supR8Vecs at hv
              rcases List.mem_map.mp hv with ⟨b, hb, rfl⟩
              exact (hr8_ok b (List.mem_range.mp hb)).1
            have hr12_div4 : ∀ v ∈ supR12Vecs supL, (dot16 v k0Num32) % 4 = 0 := by
              intro v hv
              unfold supR12Vecs at hv
              rcases List.mem_flatMap.mp hv with ⟨pOut, hpM, hv2⟩
              rcases List.mem_filter.mp hpM with ⟨hpR, hpC⟩
              rcases List.mem_map.mp hv2 with ⟨b, hb, rfl⟩
              have hpN : supL.contains pOut = false := by
                cases h : supL.contains pOut
                · rfl
                · rw [h] at hpC; simp at hpC
              exact (hr12_ok pOut b (List.mem_range.mp hpR) hpN (List.mem_range.mp hb)).1
            -- FWHT representations for `f8`, `f12Lo`, `f12Hi`:
            let f8 := fwht64 m8
            let t12Lo := fwht64 m12Lo
            let t12Hi := fwht64 m12Hi
            let f12Lo := add64 t12Lo t12Hi
            let f12Hi := sub64 t12Lo t12Hi
            have hf8_sp : ∀ mask8, mask8 < 256 →
                P2Repr 64 (evalMat64R8 f8 mask8)
                  (fun r => sumInt 64 (fun b => maskProd mask8 (r8Sign b) * (if r = r8Of b then 1 else 0))) := by
              have hfw := fwht64_spec m8 (fun b r => if r = r8Of b then 1 else 0) (fun b hb => by
                rcases hm8_sp b hb with ⟨r0, _, hph, hrep⟩
                have hr_def : r8Of b = r0 := by dsimp only [r8Of]; rw [hph]
                rw [hr_def]; exact hrep)
              exact fun mask8 hm => evalMat64R8_spec f8 r8Of hfw mask8 hm
            have hf12_sp : ∀ mask8, mask8 < 256 →
                P2Repr 128 (evalMat128R12 f12Lo f12Hi mask8)
                  (fun r => sumInt 128 (fun b => maskProd mask8 (r12Sign b) * (if r = r12InOf b then 1 else 0))) := by
              have hLo := fwht64_spec m12Lo (fun b r => if r = r12LoOf b then 1 else 0) (fun b hb => by
                rcases hm12L_sp b hb with ⟨r0, _, hph, hrep⟩
                have hr_def : r12LoOf b = r0 := by dsimp only [r12LoOf]; rw [hph]
                rw [hr_def]; exact hrep)
              have hHi := fwht64_spec m12Hi (fun b r => if r = r12HiOf b then 1 else 0) (fun b hb => by
                rcases hm12H_sp b hb with ⟨r0, _, hph, hrep⟩
                have hr_def : r12HiOf b = r0 := by dsimp only [r12HiOf]; rw [hph]
                rw [hr_def]; exact hrep)
              exact fun mask8 hm => evalMat128R12_spec t12Lo t12Hi r12LoOf r12HiOf hLo hHi mask8 hm
            -- Simplify `sumInt 8 (fun r => (sumInt N (fun b => c b * if r = rOf b then 1 else 0)) * g r)` = `sumInt N (fun b => c b * g (rOf b))`!
            have hcollapse : ∀ (N : Nat) (c : Nat → Int) (rOf : Nat → Nat) (g : Nat → Int),
                (∀ b, b < N → rOf b < 8) →
                sumInt 8 (fun r => sumInt N (fun b => c b * (if r = rOf b then 1 else 0)) * g r) =
                  sumInt N (fun b => c b * g (rOf b)) := by
              intro N c rOf g hrlt
              induction N with
              | zero =>
                simp only [sumInt, Int.zero_mul]; exact sumInt_zero 8
              | succ m ih =>
                have hstep : ∀ r, r < 8 →
                    sumInt (m + 1) (fun b => c b * (if r = rOf b then 1 else 0)) * g r =
                    sumInt m (fun b => c b * (if r = rOf b then 1 else 0)) * g r +
                    (if r = rOf m then c m * g (rOf m) else 0) := by
                  intro r _; rw [sumInt_succ m, Int.add_mul]
                  by_cases h : r = rOf m
                  · subst h; simp
                  · simp [h]
                rw [sumInt_congr hstep, sumInt_add, ih (fun b hb => hrlt b (by omega)),
                    sumInt_single 8 (rOf m) (c m * g (rOf m)) (hrlt m (by omega))]; rfl
            -- Exact `dotKronCancel` specifications for `R8`, `R12` single outer, and `R12` all outers:
            let R8Mom (w : Vec8 Int) (mask8 : Nat) : Int :=
              sumInt 64 (fun b => maskProd mask8 (r8Sign b) * w.get (r8Of b))
            let R12MomOut (w : Vec8 Int) (pOut mask8 : Nat) : Int :=
              sumInt 128 (fun b => maskProd mask8 (r12Sign b) * w.get ((r12InOf b + dltOf pOut) % 8))
            let R12MomAll (w : Vec8 Int) (mask8 : Nat) : Int :=
              sumInt 16 (fun pOut => if supL.contains pOut = false then R12MomOut w pOut mask8 else 0)
            have hdot8 : ∀ (w : Vec8 Int) (hw : ∀ r, r < 8 → Int.natAbs (w.get r) ≤ 300000000000) (mask8 : Nat) (hm : mask8 < 256),
                let v := dotKronCancel (evalMat64R8 f8 mask8) (packW8Rev w)
                v.p ≤ 19200000000000 ∧ v.n ≤ 19200000000000 ∧ Int.ofNat v.p - Int.ofNat v.n = R8Mom w mask8 := by
              intro w hw mask8 hm
              have h := dotKronCancel_spec (hf8_sp mask8 hm) (packW8Rev_spec w 300000000000 hw) (by decide +kernel)
              dsimp only at h ⊢
              refine ⟨h.1, h.2.1, ?_⟩
              rw [h.2.2, hcollapse 64 _ r8Of (fun r => w.get r) (fun b hb => (hr8_ok b hb).2.1)]
            have hdot12All : ∀ (w : Vec8 Int) (hw : ∀ r, r < 8 → Int.natAbs (w.get r) ≤ 400000000) (mask8 : Nat) (hm : mask8 < 256),
                let v := dotKronCancel (evalMat128R12 f12Lo f12Hi mask8) (sumShiftedVec8P2 w outerCnt)
                v.p ≤ 819200000000 ∧ v.n ≤ 819200000000 ∧ Int.ofNat v.p - Int.ofNat v.n = R12MomAll w mask8 := by
              intro w hw mask8 hm
              have h := dotKronCancel_spec (hf12_sp mask8 hm) (sumShiftedVec8P2_spec w hw k0Num32 supL outerCnt hout_cnt) (by decide +kernel)
              dsimp only at h ⊢
              refine ⟨h.1, h.2.1, ?_⟩
              have hr12_lt : ∀ b, b < 128 → r12InOf b < 8 := by
                intro b hb
                by_cases h64 : b < 64
                · rcases hm12L_sp b h64 with ⟨r, hr8, hph, _⟩; dsimp [r12InOf, r12LoOf]; rw [if_pos h64, hph]; exact hr8
                · rcases hm12H_sp (b - 64) (by omega) with ⟨r, hr8, hph, _⟩; dsimp [r12InOf, r12HiOf]; rw [if_neg h64, hph]; exact hr8
              rw [h.2.2, hcollapse 128 _ r12InOf _ hr12_lt]
              -- Swap `sumInt 128` and `sumInt 16`:
              have hswap : ∀ m, sumInt m (fun b => maskProd mask8 (r12Sign b) *
                  sumInt 16 (fun pOut => if supL.contains pOut = false then
                    match phaseIdx8Nat (2 * k0Num32.getNat pOut) with | some d => w.get ((r12InOf b + d) % 8) | none => 0 else 0)) =
                  sumInt 16 (fun pOut => if supL.contains pOut = false then
                    sumInt m (fun b => maskProd mask8 (r12Sign b) * w.get ((r12InOf b + dltOf pOut) % 8)) else 0) := by
                intro m; induction m with
                | zero =>
                  rw [show sumInt 0 _ = 0 from rfl]; symm
                  rw [sumInt_congr (g := fun _ => (0 : Int)) (fun p _ => by cases supL.contains p <;> rfl), sumInt_zero]
                | succ k ih =>
                  rw [sumInt_succ, ih, ← sumInt_mul_left, ← sumInt_add]
                  apply sumInt_congr; intro pOut hpOut
                  cases hcon : supL.contains pOut
                  · rcases hout_ph pOut hpOut hcon with ⟨dlt, _, hphO⟩
                    have hd_def : dltOf pOut = dlt := by dsimp [dltOf]; rw [hphO]
                    simp [hphO, hd_def, sumInt_succ]
                  · simp
              exact hswap 128
            have hdot12Out : ∀ (w : Vec8 Int) (hw : ∀ r, r < 8 → Int.natAbs (w.get r) ≤ 400000000)
                (pOut dlt mask8 : Nat) (hm : mask8 < 256) (hph : phaseIdx8Nat (2 * k0Num32.getNat pOut) = some dlt),
                let v := dotKronCancel (evalMat128R12 f12Lo f12Hi mask8) (packW8Rev (shiftVec8 w dlt))
                v.p ≤ 51200000000 ∧ v.n ≤ 51200000000 ∧ Int.ofNat v.p - Int.ofNat v.n = R12MomOut w pOut mask8 := by
              intro w hw pOut dlt mask8 hm hph
              have h := dotKronCancel_spec (hf12_sp mask8 hm) (w12d_pack_spec w hw dlt) (by decide +kernel)
              dsimp only at h ⊢
              have hr12_lt : ∀ b, b < 128 → r12InOf b < 8 := by
                intro b hb
                by_cases h64 : b < 64
                · rcases hm12L_sp b h64 with ⟨r, hr8, hphI, _⟩; dsimp [r12InOf, r12LoOf]; rw [if_pos h64, hphI]; exact hr8
                · rcases hm12H_sp (b - 64) (by omega) with ⟨r, hr8, hphI, _⟩; dsimp [r12InOf, r12HiOf]; rw [if_neg h64, hphI]; exact hr8
              have hd_def : dltOf pOut = dlt := by dsimp [dltOf]; rw [hph]
              refine ⟨h.1, h.2.1, ?_⟩
              rw [h.2.2, hcollapse 128 _ r12InOf _ hr12_lt]; dsimp [R12MomOut]; rw [hd_def]
            -- Connect `R8Mom` / `R12MomOut` / `R12MomAll` directly to `shell*` sums on `supR8Vecs supL` and `supR12Vecs supL`!
            have hR8_fold : ∀ (f : Vec16I → Int),
                (supR8Vecs supL).foldl (fun acc v => acc + f v) (0 : Int) =
                  sumInt 64 (fun b => f (vec16OfEntries (mkSignsR8 b 0 1 [] supL))) := by
              intro f; unfold supR8Vecs; rw [foldl_add_int_map, foldl_add_int_range]
            have hR12_fold : ∀ (f : Vec16I → Int),
                (supR12Vecs supL).foldl (fun acc v => acc + f v) (0 : Int) =
                  sumInt 16 (fun pOut => if supL.contains pOut = false then
                    sumInt 128 (fun b => f (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL))) else 0) := by
              intro f; unfold supR12Vecs
              rw [foldl_add_int_flatMap, foldl_filter_range16]
              apply sumInt_congr; intro pOut _
              cases supL.contains pOut
              · simp only [Bool.not_false, ↓reduceIte, foldl_add_int_map, foldl_add_int_range]
              · simp
            -- Helper: for any `pOut < 16` with `supL.contains pOut = false`, `sumInt 16 (fun q => if q ∉ sup then (if q = pOut then g q else 0) else 0) = g pOut`:
            have hR12_pick : ∀ (pOut : Nat) (hpOut : pOut < 16) (hpOut_n : supL.contains pOut = false) (g : Nat → Int),
                sumInt 16 (fun q => if supL.contains q = false then if q = pOut then g q else 0 else 0) = g pOut := by
              intro pOut hpOut hpOut_n g
              rw [sumInt_congr (g := fun q => if q = pOut then g pOut else 0) (fun q _ => by
                by_cases hq : q = pOut
                · subst hq; rw [hpOut_n]; simp
                · cases supL.contains q <;> simp [hq]), sumInt_single 16 pOut (g pOut) hpOut]
            -- Now evaluate each of the 6 `shell*` sums on `supR8Vecs supL` and `supR12Vecs supL` in terms of `R8Mom`, `R12MomOut`, `R12MomAll`!
            have hm0Sh_eq :
                shellM0Sh (supR8Vecs supL) cI8HiNum envR8Max k0Num32 + shellM0Sh (supR12Vecs supL) cI12HiNum envR12Max k0Num32 =
                R8Mom w8_0p 0 + R12MomAll w12_0p 0 := by
              unfold shellM0Sh; rw [hR8_fold, hR12_fold]
              dsimp only [R8Mom, R12MomAll]; refine int_add_congr ?_ ?_
              · apply sumInt_congr; intro b hb
                have hok := hr8_ok b hb; rw [maskProd_zero, Int.one_mul, ← hok.2.2, (w8_get_eq _).2.2.2.1]
              · apply sumInt_congr; intro pOut hpOut
                cases hcon : supL.contains pOut
                · simp only [↓reduceIte]; apply sumInt_congr; intro b hb
                  have hok := hr12_ok pOut b hpOut hcon hb
                  rw [maskProd_zero, Int.one_mul, ← hok.2.2, (w12_get_eq _).2.2.2.1]
                · simp
            have hgSh_in : ∀ a, a < 8 →
                shellGSh (supR8Vecs supL) cI8HiNum envR8Max k0Num32 (supV.get a) +
                shellGSh (supR12Vecs supL) cI12HiNum envR12Max k0Num32 (supV.get a) =
                R8Mom w8_1p (bit8 a) + R12MomAll w12_1p (bit8 a) := by
              intro a ha; unfold shellGSh; rw [hR8_fold, hR12_fold]
              dsimp only [R8Mom, R12MomAll]; refine int_add_congr ?_ ?_
              · apply sumInt_congr; intro b hb
                have hok := hr8_ok b hb
                have hmp := (maskProd_bit8 a (r8Sign b) ha (fun u _ => r8Sign_pm1 b u)).2
                have hv := (vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 b hsup).1 a ha
                rw [hmp, hv, ← hok.2.2, (w8_get_eq _).2.2.2.2.1, Int.mul_comm]
              · apply sumInt_congr; intro pOut hpOut
                cases hcon : supL.contains pOut
                · simp only [↓reduceIte]; apply sumInt_congr; intro b hb
                  have hok := hr12_ok pOut b hpOut hcon hb
                  have hmp := (maskProd_bit8 a (r12Sign b) ha (fun u _ => r12Sign_pm1 b u)).2
                  have hv := (vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut b hsup hpOut hcon).1 a ha
                  rw [hmp, hv, ← hok.2.2, (w12_get_eq _).2.2.2.2.1, Int.mul_comm]
                · simp
            have hgSh_out : ∀ p, p < 16 → supL.contains p = false →
                shellGSh (supR8Vecs supL) cI8HiNum envR8Max k0Num32 p +
                shellGSh (supR12Vecs supL) cI12HiNum envR12Max k0Num32 p =
                2 * R12MomOut w12_1p p 0 := by
              intro p hp hcon; unfold shellGSh; rw [hR8_fold, hR12_fold]
              have hr8_0 : sumInt 64 (fun b => cI8HiNum * (envR8Max (phaseR8 k0Num32 (vec16OfEntries (mkSignsR8 b 0 1 [] supL)))).d1 *
                  (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat p) = 0 := by
                rw [sumInt_congr (fun b _ => by rw [(vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 b hsup).2 p hp hcon, Int.mul_zero]), sumInt_zero]
              rw [hr8_0, Int.zero_add]
              have hr12_p : sumInt 16 (fun pOut => if supL.contains pOut = false then
                  sumInt 128 (fun b => cI12HiNum * (envR12Max (phaseR8 k0Num32 (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)))).d1 *
                    (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat p) else 0) =
                  sumInt 16 (fun pOut => if supL.contains pOut = false then if pOut = p then 2 * R12MomOut w12_1p pOut 0 else 0 else 0) := by
                apply sumInt_congr; intro pOut hpOut
                cases hco : supL.contains pOut
                · simp only [↓reduceIte]
                  by_cases hpe : pOut = p
                  · subst hpe; simp only [↓reduceIte]
                    dsimp only [R12MomOut]; rw [← sumInt_mul_left]; apply sumInt_congr; intro b hb
                    have hok := hr12_ok pOut b hpOut hco hb
                    have hv := (vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut b hsup hpOut hco).2.1
                    rw [hv, maskProd_zero, Int.one_mul, ← hok.2.2, (w12_get_eq _).2.2.2.2.1, Int.mul_comm]
                  · rw [if_neg hpe]
                    rw [sumInt_congr (fun b _ => by
                      rw [(vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut b hsup hpOut hco).2.2 p hp hcon (fun h => hpe h.symm), Int.mul_zero]), sumInt_zero]
                · simp
              rw [hr12_p, hR12_pick p hp hcon (fun q => 2 * R12MomOut w12_1p q 0)]
            -- Helper for 2-index, 3-index, 4-index shell sums (both `m0/qab`, `g3`, `s4`):
            have h2_in : ∀ (c8 c12 : Int) (e8 e12 : Fin 8 → QuadEnv) (w8 w12 : Vec8 Int)
                (h8w : ∀ r : Fin 8, w8.get r.val = c8 * (e8 r).d0 ∨ w8.get r.val = c8 * (e8 r).d2)
                (h12w : ∀ r : Fin 8, w12.get r.val = c12 * (e12 r).d0 ∨ w12.get r.val = c12 * (e12 r).d2)
                (sel8 : QuadEnv → Int) (sel12 : QuadEnv → Int)
                (hw8_eq : ∀ r : Fin 8, w8.get r.val = c8 * sel8 (e8 r))
                (hw12_eq : ∀ r : Fin 8, w12.get r.val = c12 * sel12 (e12 r))
                (a b : Nat) (ha : a < 8) (hb : b < 8),
                (supR8Vecs supL).foldl (fun acc v => acc + c8 * sel8 (e8 (phaseR8 k0Num32 v)) * v.getNat (supV.get a) * v.getNat (supV.get b)) 0 +
                (supR12Vecs supL).foldl (fun acc v => acc + c12 * sel12 (e12 (phaseR8 k0Num32 v)) * v.getNat (supV.get a) * v.getNat (supV.get b)) 0 =
                R8Mom w8 (flipBit (bit8 a) (bit8 b)) + R12MomAll w12 (flipBit (bit8 a) (bit8 b)) := by
              intro c8 c12 e8 e12 w8 w12 _ _ sel8 sel12 hw8_eq hw12_eq a b ha hb
              rw [hR8_fold, hR12_fold]; dsimp only [R8Mom, R12MomAll]; refine int_add_congr ?_ ?_
              · apply sumInt_congr; intro idx hidx
                have hok := hr8_ok idx hidx
                have ha1 := maskProd_bit8 a (r8Sign idx) ha (fun u _ => r8Sign_pm1 idx u)
                have hab := (maskProd_flipBit (bit8 a) b (r8Sign idx) ha1.1 hb (fun u _ => r8Sign_pm1 idx u)).2
                rw [ha1.2] at hab
                have hv := (vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 idx hsup).1
                rw [hab, hv a ha, hv b hb, ← hok.2.2, hw8_eq, Int.mul_assoc, Int.mul_comm (c8 * sel8 _)]
              · apply sumInt_congr; intro pOut hpOut
                cases hcon : supL.contains pOut
                · simp only [↓reduceIte]; apply sumInt_congr; intro idx hidx
                  have hok := hr12_ok pOut idx hpOut hcon hidx
                  have ha1 := maskProd_bit8 a (r12Sign idx) ha (fun u _ => r12Sign_pm1 idx u)
                  have hab := (maskProd_flipBit (bit8 a) b (r12Sign idx) ha1.1 hb (fun u _ => r12Sign_pm1 idx u)).2
                  rw [ha1.2] at hab
                  have hv := (vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut idx hsup hpOut hcon).1
                  rw [hab, hv a ha, hv b hb, ← hok.2.2, hw12_eq, Int.mul_assoc, Int.mul_comm (c12 * sel12 _)]
                · simp
            have h2_mix : ∀ (c8 c12 : Int) (e8 e12 : Fin 8 → QuadEnv) (w12 : Vec8 Int)
                (sel8 sel12 : QuadEnv → Int)
                (hw12_eq : ∀ r : Fin 8, w12.get r.val = c12 * sel12 (e12 r))
                (a pOut : Nat) (ha : a < 8) (hpOut : pOut < 16) (hpOut_n : supL.contains pOut = false),
                (supR8Vecs supL).foldl (fun acc v => acc + c8 * sel8 (e8 (phaseR8 k0Num32 v)) * v.getNat (supV.get a) * v.getNat pOut) 0 +
                (supR12Vecs supL).foldl (fun acc v => acc + c12 * sel12 (e12 (phaseR8 k0Num32 v)) * v.getNat (supV.get a) * v.getNat pOut) 0 =
                2 * R12MomOut w12 pOut (bit8 a) := by
              intro c8 c12 e8 e12 w12 sel8 sel12 hw12_eq a pOut ha hpOut hpOut_n
              rw [hR8_fold, hR12_fold]
              have hr8_0 : sumInt 64 (fun b => c8 * sel8 (e8 (phaseR8 k0Num32 (vec16OfEntries (mkSignsR8 b 0 1 [] supL)))) *
                  (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat (supV.get a) *
                  (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat pOut) = 0 := by
                rw [sumInt_congr (fun b _ => by rw [(vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 b hsup).2 pOut hpOut hpOut_n, Int.mul_zero]), sumInt_zero]
              rw [hr8_0, Int.zero_add]
              have hr12_p : sumInt 16 (fun q => if supL.contains q = false then
                  sumInt 128 (fun b => c12 * sel12 (e12 (phaseR8 k0Num32 (vec16OfEntries ((q, 2) :: mkSignsR12 b 0 1 [] supL)))) *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 b 0 1 [] supL)).getNat (supV.get a) *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 b 0 1 [] supL)).getNat pOut) else 0) =
                  sumInt 16 (fun q => if supL.contains q = false then if q = pOut then 2 * R12MomOut w12 q (bit8 a) else 0 else 0) := by
                apply sumInt_congr; intro q hq
                cases hco : supL.contains q
                · simp only [↓reduceIte]
                  by_cases hqe : q = pOut
                  · subst hqe; simp only [↓reduceIte]
                    dsimp only [R12MomOut]; rw [← sumInt_mul_left]; apply sumInt_congr; intro b hb
                    have hok := hr12_ok q b hq hco hb
                    have hmp := (maskProd_bit8 a (r12Sign b) ha (fun u _ => r12Sign_pm1 b u)).2
                    have hv := vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q b hsup hq hco
                    rw [hmp, hv.1 a ha, hv.2.1, ← hok.2.2, hw12_eq]
                    exact int_mul_rearr_1_2 _ _
                  · rw [if_neg hqe]
                    rw [sumInt_congr (fun b _ => by
                      rw [(vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q b hsup hq hco).2.2 pOut hpOut hpOut_n (fun h => hqe h.symm), Int.mul_zero]), sumInt_zero]
                · simp
              rw [hr12_p, hR12_pick pOut hpOut hpOut_n (fun q => 2 * R12MomOut w12 q (bit8 a))]
            have h2_out : ∀ (c8 c12 : Int) (e8 e12 : Fin 8 → QuadEnv) (w12 : Vec8 Int)
                (sel8 sel12 : QuadEnv → Int)
                (hw12_eq : ∀ r : Fin 8, w12.get r.val = c12 * sel12 (e12 r))
                (p q : Nat) (hp : p < 16) (hq : q < 16) (hp_n : supL.contains p = false) (hq_n : supL.contains q = false),
                (supR8Vecs supL).foldl (fun acc v => acc + c8 * sel8 (e8 (phaseR8 k0Num32 v)) * v.getNat p * v.getNat q) 0 +
                (supR12Vecs supL).foldl (fun acc v => acc + c12 * sel12 (e12 (phaseR8 k0Num32 v)) * v.getNat p * v.getNat q) 0 =
                if p = q then 4 * R12MomOut w12 p 0 else 0 := by
              intro c8 c12 e8 e12 w12 sel8 sel12 hw12_eq p q hp hq hp_n hq_n
              rw [hR8_fold, hR12_fold]
              have hr8_0 : sumInt 64 (fun b => c8 * sel8 (e8 (phaseR8 k0Num32 (vec16OfEntries (mkSignsR8 b 0 1 [] supL)))) *
                  (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat p *
                  (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat q) = 0 := by
                rw [sumInt_congr (fun b _ => by rw [(vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 b hsup).2 q hq hq_n, Int.mul_zero]), sumInt_zero]
              rw [hr8_0, Int.zero_add]
              by_cases hpq : p = q
              · subst hpq; simp only [↓reduceIte]
                have hr12_p : sumInt 16 (fun pOut => if supL.contains pOut = false then
                    sumInt 128 (fun b => c12 * sel12 (e12 (phaseR8 k0Num32 (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)))) *
                      (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat p *
                      (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat p) else 0) =
                    sumInt 16 (fun pOut => if supL.contains pOut = false then if pOut = p then 4 * R12MomOut w12 pOut 0 else 0 else 0) := by
                  apply sumInt_congr; intro pOut hpOut
                  cases hco : supL.contains pOut
                  · simp only [↓reduceIte]
                    by_cases hpe : pOut = p
                    · subst hpe; simp only [↓reduceIte]
                      dsimp only [R12MomOut]; rw [← sumInt_mul_left]; apply sumInt_congr; intro b hb
                      have hok := hr12_ok pOut b hpOut hco hb
                      have hv := (vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut b hsup hpOut hco).2.1
                      rw [hv, maskProd_zero, Int.one_mul, ← hok.2.2, hw12_eq, Int.mul_assoc, Int.mul_comm (c12 * sel12 _)]; rfl
                    · rw [if_neg hpe]
                      rw [sumInt_congr (fun b _ => by
                        rw [(vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut b hsup hpOut hco).2.2 p hp hp_n (fun h => hpe h.symm), Int.mul_zero]), sumInt_zero]
                  · simp
                rw [hr12_p, hR12_pick p hp hp_n (fun r => 4 * R12MomOut w12 r 0)]
              · rw [if_neg hpq]
                rw [sumInt_congr (fun pOut hpOut => by
                  cases hco : supL.contains pOut
                  · simp only [↓reduceIte]
                    rw [sumInt_congr (fun b _ => by
                      by_cases h1 : p = pOut
                      · subst h1
                        rw [(vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 p b hsup hp hco).2.2 q hq hq_n (fun h => hpq h.symm), Int.mul_zero]
                      · rw [(vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut b hsup hpOut hco).2.2 p hp hp_n h1, Int.mul_zero, Int.zero_mul]),
                      sumInt_zero]
                  · simp), sumInt_zero]
            -- Define shorthand for `G3Val` and `S4Val` of THIS support:
            let G3Val (a1 a2 a3 : Nat) : Int :=
              shellG3 (supR8Vecs supL) cvv8LoNum envR8Min k0Num32 a1 a2 a3 +
              shellG3 (supR12Vecs supL) cvv12LoNum envR12Min k0Num32 a1 a2 a3
            let S4Val (a1 a2 a3 a4 : Nat) : Int :=
              shellS4 (supR8Vecs supL) cvv8LoNum envR8Min k0Num32 a1 a2 a3 a4 +
              shellS4 (supR12Vecs supL) cvv12LoNum envR12Min k0Num32 a1 a2 a3 a4
            -- Exact formulas for `G3Val` and `S4Val` on `(in,in,in)`, `(in,in,out)`, `(in,out,out)`, `(out,out,out)` etc.!
            have hG3_iii : ∀ a b c, a < 8 → b < 8 → c < 8 →
                G3Val (supV.get a) (supV.get b) (supV.get c) =
                  R8Mom w8_1m (flipBit (flipBit (bit8 a) (bit8 b)) (bit8 c)) +
                  R12MomAll w12_1m (flipBit (flipBit (bit8 a) (bit8 b)) (bit8 c)) := by
              intro a b c ha hb hc; dsimp [G3Val]; unfold shellG3; rw [hR8_fold, hR12_fold]
              dsimp only [R8Mom, R12MomAll]; refine int_add_congr ?_ ?_
              · apply sumInt_congr; intro idx hidx
                have hok := hr8_ok idx hidx
                have ha1 := maskProd_bit8 a (r8Sign idx) ha (fun u _ => r8Sign_pm1 idx u)
                have hab := maskProd_flipBit (bit8 a) b (r8Sign idx) ha1.1 hb (fun u _ => r8Sign_pm1 idx u)
                have habc := (maskProd_flipBit _ c (r8Sign idx) hab.1 hc (fun u _ => r8Sign_pm1 idx u)).2
                rw [hab.2, ha1.2] at habc
                have hv := (vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 idx hsup).1
                rw [habc, hv a ha, hv b hb, hv c hc, ← hok.2.2, (w8_get_eq _).2.1]
                exact int_mul_rearr_3 _ _ _ _
              · apply sumInt_congr; intro pOut hpOut
                cases hcon : supL.contains pOut
                · simp only [↓reduceIte]; apply sumInt_congr; intro idx hidx
                  have hok := hr12_ok pOut idx hpOut hcon hidx
                  have ha1 := maskProd_bit8 a (r12Sign idx) ha (fun u _ => r12Sign_pm1 idx u)
                  have hab := maskProd_flipBit (bit8 a) b (r12Sign idx) ha1.1 hb (fun u _ => r12Sign_pm1 idx u)
                  have habc := (maskProd_flipBit _ c (r12Sign idx) hab.1 hc (fun u _ => r12Sign_pm1 idx u)).2
                  rw [hab.2, ha1.2] at habc
                  have hv := (vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut idx hsup hpOut hcon).1
                  rw [habc, hv a ha, hv b hb, hv c hc, ← hok.2.2, (w12_get_eq _).2.1]
                  exact int_mul_rearr_3 _ _ _ _
                · simp
            have hG3_iio : ∀ a b pOut, a < 8 → b < 8 → pOut < 16 → supL.contains pOut = false →
                G3Val (supV.get a) (supV.get b) pOut = 2 * R12MomOut w12_1m pOut (flipBit (bit8 a) (bit8 b)) := by
              intro a b pOut ha hb hpOut hpOut_n; dsimp [G3Val]; unfold shellG3; rw [hR8_fold, hR12_fold]
              have hr8_0 : sumInt 64 (fun idx => cvv8LoNum * (envR8Min (phaseR8 k0Num32 (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)))).d1 *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat (supV.get a) *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat (supV.get b) *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut) = 0 := by
                rw [sumInt_congr (fun idx _ => by rw [(vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 idx hsup).2 pOut hpOut hpOut_n, Int.mul_zero]), sumInt_zero]
              rw [hr8_0, Int.zero_add]
              have hr12_p : sumInt 16 (fun q => if supL.contains q = false then
                  sumInt 128 (fun idx => cvv12LoNum * (envR12Min (phaseR8 k0Num32 (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)))).d1 *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat (supV.get a) *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat (supV.get b) *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut) else 0) =
                  sumInt 16 (fun q => if supL.contains q = false then if q = pOut then 2 * R12MomOut w12_1m q (flipBit (bit8 a) (bit8 b)) else 0 else 0) := by
                apply sumInt_congr; intro q hq
                cases hco : supL.contains q
                · simp only [↓reduceIte]
                  by_cases hqe : q = pOut
                  · subst hqe; simp only [↓reduceIte]; dsimp [R12MomOut]; rw [← sumInt_mul_left]
                    apply sumInt_congr; intro idx hidx
                    have hok := hr12_ok q idx hq hco hidx
                    have ha1 := maskProd_bit8 a (r12Sign idx) ha (fun u _ => r12Sign_pm1 idx u)
                    have hab := (maskProd_flipBit (bit8 a) b (r12Sign idx) ha1.1 hb (fun u _ => r12Sign_pm1 idx u)).2
                    rw [ha1.2] at hab
                    have hv := vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco
                    rw [hab, hv.1 a ha, hv.1 b hb, hv.2.1, ← hok.2.2, (w12_get_eq _).2.1]
                    exact int_mul_rearr_2_2 _ _ _
                  · rw [if_neg hqe]; rw [sumInt_congr (fun idx _ => by
                      rw [(vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco).2.2 pOut hpOut hpOut_n (fun h => hqe h.symm), Int.mul_zero]), sumInt_zero]
                · simp
              rw [hr12_p, hR12_pick pOut hpOut hpOut_n (fun q => 2 * R12MomOut w12_1m q (flipBit (bit8 a) (bit8 b)))]
            have hG3_ioo : ∀ a pOut, a < 8 → pOut < 16 → supL.contains pOut = false →
                G3Val (supV.get a) pOut pOut = 4 * R12MomOut w12_1m pOut (bit8 a) := by
              intro a pOut ha hpOut hpOut_n; dsimp [G3Val]; unfold shellG3; rw [hR8_fold, hR12_fold]
              have hr8_0 : sumInt 64 (fun idx => cvv8LoNum * (envR8Min (phaseR8 k0Num32 (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)))).d1 *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat (supV.get a) *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut) = 0 := by
                rw [sumInt_congr (fun idx _ => by rw [(vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 idx hsup).2 pOut hpOut hpOut_n, Int.mul_zero]), sumInt_zero]
              rw [hr8_0, Int.zero_add]
              have hr12_p : sumInt 16 (fun q => if supL.contains q = false then
                  sumInt 128 (fun idx => cvv12LoNum * (envR12Min (phaseR8 k0Num32 (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)))).d1 *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat (supV.get a) *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut) else 0) =
                  sumInt 16 (fun q => if supL.contains q = false then if q = pOut then 4 * R12MomOut w12_1m q (bit8 a) else 0 else 0) := by
                apply sumInt_congr; intro q hq
                cases hco : supL.contains q
                · simp only [↓reduceIte]
                  by_cases hqe : q = pOut
                  · subst hqe; simp only [↓reduceIte]; dsimp [R12MomOut]; rw [← sumInt_mul_left]
                    apply sumInt_congr; intro idx hidx
                    have hok := hr12_ok q idx hq hco hidx
                    have hmp := (maskProd_bit8 a (r12Sign idx) ha (fun u _ => r12Sign_pm1 idx u)).2
                    have hv := vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco
                    rw [hmp, hv.1 a ha, hv.2.1, ← hok.2.2, (w12_get_eq _).2.1]
                    exact int_mul_rearr_1_4 _ _
                  · rw [if_neg hqe]; rw [sumInt_congr (fun idx _ => by
                      rw [(vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco).2.2 pOut hpOut hpOut_n (fun h => hqe h.symm), Int.mul_zero]), sumInt_zero]
                · simp
              rw [hr12_p, hR12_pick pOut hpOut hpOut_n (fun q => 4 * R12MomOut w12_1m q (bit8 a))]
            have hG3_ooo : ∀ pOut, pOut < 16 → supL.contains pOut = false →
                G3Val pOut pOut pOut = 8 * R12MomOut w12_1m pOut 0 := by
              intro pOut hpOut hpOut_n; dsimp [G3Val]; unfold shellG3; rw [hR8_fold, hR12_fold]
              have hr8_0 : sumInt 64 (fun idx => cvv8LoNum * (envR8Min (phaseR8 k0Num32 (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)))).d1 *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut) = 0 := by
                rw [sumInt_congr (fun idx _ => by rw [(vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 idx hsup).2 pOut hpOut hpOut_n, Int.mul_zero]), sumInt_zero]
              rw [hr8_0, Int.zero_add]
              have hr12_p : sumInt 16 (fun q => if supL.contains q = false then
                  sumInt 128 (fun idx => cvv12LoNum * (envR12Min (phaseR8 k0Num32 (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)))).d1 *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut) else 0) =
                  sumInt 16 (fun q => if supL.contains q = false then if q = pOut then 8 * R12MomOut w12_1m q 0 else 0 else 0) := by
                apply sumInt_congr; intro q hq
                cases hco : supL.contains q
                · simp only [↓reduceIte]
                  by_cases hqe : q = pOut
                  · subst hqe; simp only [↓reduceIte]; dsimp [R12MomOut]; rw [← sumInt_mul_left]
                    apply sumInt_congr; intro idx hidx
                    have hok := hr12_ok q idx hq hco hidx
                    have hv := (vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco).2.1
                    rw [hv, maskProd_zero, Int.one_mul, ← hok.2.2, (w12_get_eq _).2.1]
                    exact int_mul_rearr_0_8 _
                  · rw [if_neg hqe]; rw [sumInt_congr (fun idx _ => by
                      rw [(vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco).2.2 pOut hpOut hpOut_n (fun h => hqe h.symm), Int.mul_zero]), sumInt_zero]
                · simp
              rw [hr12_p, hR12_pick pOut hpOut hpOut_n (fun q => 8 * R12MomOut w12_1m q 0)]
            have hS4_iiii : ∀ a b c d, a < 8 → b < 8 → c < 8 → d < 8 →
                S4Val (supV.get a) (supV.get b) (supV.get c) (supV.get d) =
                  R8Mom w8_2m (flipBit (flipBit (flipBit (bit8 a) (bit8 b)) (bit8 c)) (bit8 d)) +
                  R12MomAll w12_2m (flipBit (flipBit (flipBit (bit8 a) (bit8 b)) (bit8 c)) (bit8 d)) := by
              intro a b c d ha hb hc hd; dsimp [S4Val]; unfold shellS4; rw [hR8_fold, hR12_fold]
              dsimp only [R8Mom, R12MomAll]; refine int_add_congr ?_ ?_
              · apply sumInt_congr; intro idx hidx
                have hok := hr8_ok idx hidx
                have ha1 := maskProd_bit8 a (r8Sign idx) ha (fun u _ => r8Sign_pm1 idx u)
                have hab := maskProd_flipBit (bit8 a) b (r8Sign idx) ha1.1 hb (fun u _ => r8Sign_pm1 idx u)
                have habc := maskProd_flipBit _ c (r8Sign idx) hab.1 hc (fun u _ => r8Sign_pm1 idx u)
                have habcd := (maskProd_flipBit _ d (r8Sign idx) habc.1 hd (fun u _ => r8Sign_pm1 idx u)).2
                rw [habc.2, hab.2, ha1.2] at habcd
                have hv := (vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 idx hsup).1
                rw [habcd, hv a ha, hv b hb, hv c hc, hv d hd, ← hok.2.2, (w8_get_eq _).2.2.1]
                exact int_mul_rearr_4 _ _ _ _ _
              · apply sumInt_congr; intro pOut hpOut
                cases hcon : supL.contains pOut
                · simp only [↓reduceIte]; apply sumInt_congr; intro idx hidx
                  have hok := hr12_ok pOut idx hpOut hcon hidx
                  have ha1 := maskProd_bit8 a (r12Sign idx) ha (fun u _ => r12Sign_pm1 idx u)
                  have hab := maskProd_flipBit (bit8 a) b (r12Sign idx) ha1.1 hb (fun u _ => r12Sign_pm1 idx u)
                  have habc := maskProd_flipBit _ c (r12Sign idx) hab.1 hc (fun u _ => r12Sign_pm1 idx u)
                  have habcd := (maskProd_flipBit _ d (r12Sign idx) habc.1 hd (fun u _ => r12Sign_pm1 idx u)).2
                  rw [habc.2, hab.2, ha1.2] at habcd
                  have hv := (vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut idx hsup hpOut hcon).1
                  rw [habcd, hv a ha, hv b hb, hv c hc, hv d hd, ← hok.2.2, (w12_get_eq _).2.2.1]
                  exact int_mul_rearr_4 _ _ _ _ _
                · simp
            have hS4_iiio : ∀ a b c pOut, a < 8 → b < 8 → c < 8 → pOut < 16 → supL.contains pOut = false →
                S4Val (supV.get a) (supV.get b) (supV.get c) pOut =
                  2 * R12MomOut w12_2m pOut (flipBit (flipBit (bit8 a) (bit8 b)) (bit8 c)) := by
              intro a b c pOut ha hb hc hpOut hpOut_n; dsimp [S4Val]; unfold shellS4; rw [hR8_fold, hR12_fold]
              have hr8_0 : sumInt 64 (fun idx => cvv8LoNum * (envR8Min (phaseR8 k0Num32 (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)))).d2 *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat (supV.get a) *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat (supV.get b) *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat (supV.get c) *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut) = 0 := by
                rw [sumInt_congr (fun idx _ => by rw [(vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 idx hsup).2 pOut hpOut hpOut_n, Int.mul_zero]), sumInt_zero]
              rw [hr8_0, Int.zero_add]
              have hr12_p : sumInt 16 (fun q => if supL.contains q = false then
                  sumInt 128 (fun idx => cvv12LoNum * (envR12Min (phaseR8 k0Num32 (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)))).d2 *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat (supV.get a) *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat (supV.get b) *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat (supV.get c) *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut) else 0) =
                  sumInt 16 (fun q => if supL.contains q = false then if q = pOut then 2 * R12MomOut w12_2m q (flipBit (flipBit (bit8 a) (bit8 b)) (bit8 c)) else 0 else 0) := by
                apply sumInt_congr; intro q hq
                cases hco : supL.contains q
                · simp only [↓reduceIte]
                  by_cases hqe : q = pOut
                  · subst hqe; simp only [↓reduceIte]; dsimp [R12MomOut]; rw [← sumInt_mul_left]
                    apply sumInt_congr; intro idx hidx
                    have hok := hr12_ok q idx hq hco hidx
                    have ha1 := maskProd_bit8 a (r12Sign idx) ha (fun u _ => r12Sign_pm1 idx u)
                    have hab := maskProd_flipBit (bit8 a) b (r12Sign idx) ha1.1 hb (fun u _ => r12Sign_pm1 idx u)
                    have habc := (maskProd_flipBit _ c (r12Sign idx) hab.1 hc (fun u _ => r12Sign_pm1 idx u)).2
                    rw [hab.2, ha1.2] at habc
                    have hv := vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco
                    rw [habc, hv.1 a ha, hv.1 b hb, hv.1 c hc, hv.2.1, ← hok.2.2, (w12_get_eq _).2.2.1]
                    exact int_mul_rearr_3_2 _ _ _ _
                  · rw [if_neg hqe]; rw [sumInt_congr (fun idx _ => by
                      rw [(vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco).2.2 pOut hpOut hpOut_n (fun h => hqe h.symm), Int.mul_zero]), sumInt_zero]
                · simp
              rw [hr12_p, hR12_pick pOut hpOut hpOut_n (fun q => 2 * R12MomOut w12_2m q (flipBit (flipBit (bit8 a) (bit8 b)) (bit8 c)))]
            have hS4_iioo : ∀ a b pOut, a < 8 → b < 8 → pOut < 16 → supL.contains pOut = false →
                S4Val (supV.get a) (supV.get b) pOut pOut = 4 * R12MomOut w12_2m pOut (flipBit (bit8 a) (bit8 b)) := by
              intro a b pOut ha hb hpOut hpOut_n; dsimp [S4Val]; unfold shellS4; rw [hR8_fold, hR12_fold]
              have hr8_0 : sumInt 64 (fun idx => cvv8LoNum * (envR8Min (phaseR8 k0Num32 (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)))).d2 *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat (supV.get a) *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat (supV.get b) *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut) = 0 := by
                rw [sumInt_congr (fun idx _ => by rw [(vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 idx hsup).2 pOut hpOut hpOut_n, Int.mul_zero]), sumInt_zero]
              rw [hr8_0, Int.zero_add]
              have hr12_p : sumInt 16 (fun q => if supL.contains q = false then
                  sumInt 128 (fun idx => cvv12LoNum * (envR12Min (phaseR8 k0Num32 (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)))).d2 *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat (supV.get a) *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat (supV.get b) *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut) else 0) =
                  sumInt 16 (fun q => if supL.contains q = false then if q = pOut then 4 * R12MomOut w12_2m q (flipBit (bit8 a) (bit8 b)) else 0 else 0) := by
                apply sumInt_congr; intro q hq
                cases hco : supL.contains q
                · simp only [↓reduceIte]
                  by_cases hqe : q = pOut
                  · subst hqe; simp only [↓reduceIte]; dsimp [R12MomOut]; rw [← sumInt_mul_left]
                    apply sumInt_congr; intro idx hidx
                    have hok := hr12_ok q idx hq hco hidx
                    have ha1 := maskProd_bit8 a (r12Sign idx) ha (fun u _ => r12Sign_pm1 idx u)
                    have hab := (maskProd_flipBit (bit8 a) b (r12Sign idx) ha1.1 hb (fun u _ => r12Sign_pm1 idx u)).2
                    rw [ha1.2] at hab
                    have hv := vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco
                    rw [hab, hv.1 a ha, hv.1 b hb, hv.2.1, ← hok.2.2, (w12_get_eq _).2.2.1]
                    exact int_mul_rearr_2_4 _ _ _
                  · rw [if_neg hqe]; rw [sumInt_congr (fun idx _ => by
                      rw [(vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco).2.2 pOut hpOut hpOut_n (fun h => hqe h.symm), Int.mul_zero]), sumInt_zero]
                · simp
              rw [hr12_p, hR12_pick pOut hpOut hpOut_n (fun q => 4 * R12MomOut w12_2m q (flipBit (bit8 a) (bit8 b)))]
            have hS4_iooo : ∀ a pOut, a < 8 → pOut < 16 → supL.contains pOut = false →
                S4Val (supV.get a) pOut pOut pOut = 8 * R12MomOut w12_2m pOut (bit8 a) := by
              intro a pOut ha hpOut hpOut_n; dsimp [S4Val]; unfold shellS4; rw [hR8_fold, hR12_fold]
              have hr8_0 : sumInt 64 (fun idx => cvv8LoNum * (envR8Min (phaseR8 k0Num32 (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)))).d2 *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat (supV.get a) *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut) = 0 := by
                rw [sumInt_congr (fun idx _ => by rw [(vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 idx hsup).2 pOut hpOut hpOut_n, Int.mul_zero]), sumInt_zero]
              rw [hr8_0, Int.zero_add]
              have hr12_p : sumInt 16 (fun q => if supL.contains q = false then
                  sumInt 128 (fun idx => cvv12LoNum * (envR12Min (phaseR8 k0Num32 (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)))).d2 *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat (supV.get a) *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut) else 0) =
                  sumInt 16 (fun q => if supL.contains q = false then if q = pOut then 8 * R12MomOut w12_2m q (bit8 a) else 0 else 0) := by
                apply sumInt_congr; intro q hq
                cases hco : supL.contains q
                · simp only [↓reduceIte]
                  by_cases hqe : q = pOut
                  · subst hqe; simp only [↓reduceIte]; dsimp [R12MomOut]; rw [← sumInt_mul_left]
                    apply sumInt_congr; intro idx hidx
                    have hok := hr12_ok q idx hq hco hidx
                    have hmp := (maskProd_bit8 a (r12Sign idx) ha (fun u _ => r12Sign_pm1 idx u)).2
                    have hv := vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco
                    rw [hmp, hv.1 a ha, hv.2.1, ← hok.2.2, (w12_get_eq _).2.2.1]
                    exact int_mul_rearr_1_8 _ _
                  · rw [if_neg hqe]; rw [sumInt_congr (fun idx _ => by
                      rw [(vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco).2.2 pOut hpOut hpOut_n (fun h => hqe h.symm), Int.mul_zero]), sumInt_zero]
                · simp
              rw [hr12_p, hR12_pick pOut hpOut hpOut_n (fun q => 8 * R12MomOut w12_2m q (bit8 a))]
            have hS4_oooo : ∀ pOut, pOut < 16 → supL.contains pOut = false →
                S4Val pOut pOut pOut pOut = 16 * R12MomOut w12_2m pOut 0 := by
              intro pOut hpOut hpOut_n; dsimp [S4Val]; unfold shellS4; rw [hR8_fold, hR12_fold]
              have hr8_0 : sumInt 64 (fun idx => cvv8LoNum * (envR8Min (phaseR8 k0Num32 (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)))).d2 *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut *
                  (vec16OfEntries (mkSignsR8 idx 0 1 [] supL)).getNat pOut) = 0 := by
                rw [sumInt_congr (fun idx _ => by rw [(vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 idx hsup).2 pOut hpOut hpOut_n, Int.mul_zero]), sumInt_zero]
              rw [hr8_0, Int.zero_add]
              have hr12_p : sumInt 16 (fun q => if supL.contains q = false then
                  sumInt 128 (fun idx => cvv12LoNum * (envR12Min (phaseR8 k0Num32 (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)))).d2 *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut *
                    (vec16OfEntries ((q, 2) :: mkSignsR12 idx 0 1 [] supL)).getNat pOut) else 0) =
                  sumInt 16 (fun q => if supL.contains q = false then if q = pOut then 16 * R12MomOut w12_2m q 0 else 0 else 0) := by
                apply sumInt_congr; intro q hq
                cases hco : supL.contains q
                · simp only [↓reduceIte]
                  by_cases hqe : q = pOut
                  · subst hqe; simp only [↓reduceIte]; dsimp [R12MomOut]; rw [← sumInt_mul_left]
                    apply sumInt_congr; intro idx hidx
                    have hok := hr12_ok q idx hq hco hidx
                    have hv := (vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco).2.1
                    rw [hv, maskProd_zero, Int.one_mul, ← hok.2.2, (w12_get_eq _).2.2.1]
                    exact int_mul_rearr_0_16 _
                  · rw [if_neg hqe]; rw [sumInt_congr (fun idx _ => by
                      rw [(vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 q idx hsup hq hco).2.2 pOut hpOut hpOut_n (fun h => hqe h.symm), Int.mul_zero]), sumInt_zero]
                · simp
              rw [hr12_p, hR12_pick pOut hpOut hpOut_n (fun q => 16 * R12MomOut w12_2m q 0)]
            -- Symmetry and two-distinct-outside vanishing for `G3Val` and `S4Val`:
            have hG3_sym : ∀ a1 a2 a3, let (x, y, z) := sort3 a1 a2 a3; G3Val x y z = G3Val a1 a2 a3 := by
              intro a1 a2 a3
              have hfl : ∀ (L : List Vec16I) (c : Int) (e : Fin 8 → QuadEnv),
                  let (x, y, z) := sort3 a1 a2 a3
                  shellG3 L c e k0Num32 x y z = shellG3 L c e k0Num32 a1 a2 a3 := by
                intro L c e
                rcases hsr : sort3 a1 a2 a3 with ⟨x, y, z⟩
                dsimp only; unfold shellG3
                have hrec : ∀ init, L.foldl (fun acc v => acc + c * (e (phaseR8 k0Num32 v)).d1 * v.getNat x * v.getNat y * v.getNat z) init =
                    L.foldl (fun acc v => acc + c * (e (phaseR8 k0Num32 v)).d1 * v.getNat a1 * v.getNat a2 * v.getNat a3) init := by
                  induction L with
                  | nil => intro _; rfl
                  | cons v tl ih =>
                    intro init; simp only [List.foldl_cons]
                    have hp := sort3_perm_mul (fun k => v.getNat k) a1 a2 a3
                    rw [hsr] at hp; dsimp only at hp
                    have heq : c * (e (phaseR8 k0Num32 v)).d1 * v.getNat x * v.getNat y * v.getNat z =
                        c * (e (phaseR8 k0Num32 v)).d1 * v.getNat a1 * v.getNat a2 * v.getNat a3 := by
                      simp only [Int.mul_assoc]; rw [← Int.mul_assoc (v.getNat x), hp, Int.mul_assoc]
                    rw [heq]; exact ih _
                exact hrec 0
              dsimp only [G3Val]
              have h1 := hfl (supR8Vecs supL) cvv8LoNum envR8Min
              have h2 := hfl (supR12Vecs supL) cvv12LoNum envR12Min
              rcases hs : sort3 a1 a2 a3 with ⟨x, y, z⟩; rw [hs] at h1 h2; dsimp only at h1 h2 ⊢; rw [h1, h2]
            have hS4_sym : ∀ a1 a2 a3 a4, let (w, x, y, z) := sort4 a1 a2 a3 a4; S4Val w x y z = S4Val a1 a2 a3 a4 := by
              intro a1 a2 a3 a4
              have hfl : ∀ (L : List Vec16I) (c : Int) (e : Fin 8 → QuadEnv),
                  let (w, x, y, z) := sort4 a1 a2 a3 a4
                  shellS4 L c e k0Num32 w x y z = shellS4 L c e k0Num32 a1 a2 a3 a4 := by
                intro L c e
                rcases hsr : sort4 a1 a2 a3 a4 with ⟨w, x, y, z⟩
                dsimp only; unfold shellS4
                have hrec : ∀ init, L.foldl (fun acc v => acc + c * (e (phaseR8 k0Num32 v)).d2 * v.getNat w * v.getNat x * v.getNat y * v.getNat z) init =
                    L.foldl (fun acc v => acc + c * (e (phaseR8 k0Num32 v)).d2 * v.getNat a1 * v.getNat a2 * v.getNat a3 * v.getNat a4) init := by
                  induction L with
                  | nil => intro _; rfl
                  | cons v tl ih =>
                    intro init; simp only [List.foldl_cons]
                    have hp := sort4_perm_mul (fun k => v.getNat k) a1 a2 a3 a4
                    rw [hsr] at hp; dsimp only at hp
                    have heq : c * (e (phaseR8 k0Num32 v)).d2 * v.getNat w * v.getNat x * v.getNat y * v.getNat z =
                        c * (e (phaseR8 k0Num32 v)).d2 * v.getNat a1 * v.getNat a2 * v.getNat a3 * v.getNat a4 := by
                      have hL : c * (e (phaseR8 k0Num32 v)).d2 * v.getNat w * v.getNat x * v.getNat y * v.getNat z =
                          c * (e (phaseR8 k0Num32 v)).d2 * (v.getNat w * v.getNat x * v.getNat y * v.getNat z) := by simp only [Int.mul_assoc]
                      have hR : c * (e (phaseR8 k0Num32 v)).d2 * v.getNat a1 * v.getNat a2 * v.getNat a3 * v.getNat a4 =
                          c * (e (phaseR8 k0Num32 v)).d2 * (v.getNat a1 * v.getNat a2 * v.getNat a3 * v.getNat a4) := by simp only [Int.mul_assoc]
                      rw [hL, hR, hp]
                    rw [heq]; exact ih _
                exact hrec 0
              dsimp only [S4Val]
              have h1 := hfl (supR8Vecs supL) cvv8LoNum envR8Min
              have h2 := hfl (supR12Vecs supL) cvv12LoNum envR12Min
              rcases hs : sort4 a1 a2 a3 a4 with ⟨w, x, y, z⟩; rw [hs] at h1 h2; dsimp only at h1 h2 ⊢; rw [h1, h2]
            have hG3_zero2 : ∀ x y z, supL.contains x = false → supL.contains y = false → x ≠ y → G3Val x y z = 0 := by
              intro x y z hxn hyn hxy
              have hge16 : ∀ v : Vec16I, ∀ k, 16 ≤ k → v.getNat k = 0 := by
                intro v k hk; unfold Vec16I.getNat; match k with
                | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => omega
                | _ + 16 => rfl
              dsimp [G3Val]; unfold shellG3; rw [hR8_fold, hR12_fold]
              have h1 : sumInt 64 (fun b => cvv8LoNum * (envR8Min (phaseR8 k0Num32 (vec16OfEntries (mkSignsR8 b 0 1 [] supL)))).d1 *
                  (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat x *
                  (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat y *
                  (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat z) = 0 := by
                rw [sumInt_congr (fun b _ => by
                  have hx0 : (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat x = 0 := by
                    by_cases hx16 : x < 16
                    · exact (vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 b hsup).2 x hx16 hxn
                    · exact hge16 _ x (by omega)
                  rw [hx0, Int.mul_zero, Int.zero_mul, Int.zero_mul]), sumInt_zero]
              have h2 : sumInt 16 (fun pOut => if supL.contains pOut = false then
                  sumInt 128 (fun b => cvv12LoNum * (envR12Min (phaseR8 k0Num32 (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)))).d1 *
                    (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat x *
                    (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat y *
                    (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat z) else 0) = 0 := by
                rw [sumInt_congr (fun pOut hpOut => by
                  cases hco : supL.contains pOut
                  · simp only [↓reduceIte]
                    rw [sumInt_congr (fun b _ => by
                      by_cases hxp : x = pOut
                      · have hyp : y ≠ pOut := fun h => hxy (hxp.trans h.symm)
                        have hy0 : (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat y = 0 := by
                          by_cases hy16 : y < 16
                          · exact (vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut b hsup hpOut hco).2.2 y hy16 hyn hyp
                          · exact hge16 _ y (by omega)
                        rw [hy0, Int.mul_zero, Int.zero_mul]
                      · have hx0 : (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat x = 0 := by
                          by_cases hx16 : x < 16
                          · exact (vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut b hsup hpOut hco).2.2 x hx16 hxn hxp
                          · exact hge16 _ x (by omega)
                        rw [hx0, Int.mul_zero, Int.zero_mul, Int.zero_mul]), sumInt_zero]
                  · simp), sumInt_zero]
              rw [h1, h2]; rfl
            have hS4_zero2 : ∀ w x y z, supL.contains w = false → supL.contains x = false → w ≠ x → S4Val w x y z = 0 := by
              intro w x y z hwn hxn hwx
              have hge16 : ∀ v : Vec16I, ∀ k, 16 ≤ k → v.getNat k = 0 := by
                intro v k hk; unfold Vec16I.getNat; match k with
                | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => omega
                | _ + 16 => rfl
              dsimp [S4Val]; unfold shellS4; rw [hR8_fold, hR12_fold]
              have h1 : sumInt 64 (fun b => cvv8LoNum * (envR8Min (phaseR8 k0Num32 (vec16OfEntries (mkSignsR8 b 0 1 [] supL)))).d2 *
                  (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat w *
                  (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat x *
                  (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat y *
                  (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat z) = 0 := by
                rw [sumInt_congr (fun b _ => by
                  have hw0 : (vec16OfEntries (mkSignsR8 b 0 1 [] supL)).getNat w = 0 := by
                    by_cases hw16 : w < 16
                    · exact (vec16OfEntries_mkSignsR8 s0 s1 s2 s3 s4 s5 s6 s7 b hsup).2 w hw16 hwn
                    · exact hge16 _ w (by omega)
                  rw [hw0, Int.mul_zero, Int.zero_mul, Int.zero_mul, Int.zero_mul]), sumInt_zero]
              have h2 : sumInt 16 (fun pOut => if supL.contains pOut = false then
                  sumInt 128 (fun b => cvv12LoNum * (envR12Min (phaseR8 k0Num32 (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)))).d2 *
                    (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat w *
                    (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat x *
                    (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat y *
                    (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat z) else 0) = 0 := by
                rw [sumInt_congr (fun pOut hpOut => by
                  cases hco : supL.contains pOut
                  · simp only [↓reduceIte]
                    rw [sumInt_congr (fun b _ => by
                      by_cases hwp : w = pOut
                      · have hxp : x ≠ pOut := fun h => hwx (hwp.trans h.symm)
                        have hx0 : (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat x = 0 := by
                          by_cases hx16 : x < 16
                          · exact (vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut b hsup hpOut hco).2.2 x hx16 hxn hxp
                          · exact hge16 _ x (by omega)
                        rw [hx0, Int.mul_zero, Int.zero_mul, Int.zero_mul]
                      · have hw0 : (vec16OfEntries ((pOut, 2) :: mkSignsR12 b 0 1 [] supL)).getNat w = 0 := by
                          by_cases hw16 : w < 16
                          · exact (vec16OfEntries_mkSignsR12 s0 s1 s2 s3 s4 s5 s6 s7 pOut b hsup hpOut hco).2.2 w hw16 hwn hwp
                          · exact hge16 _ w (by omega)
                        rw [hw0, Int.mul_zero, Int.zero_mul, Int.zero_mul, Int.zero_mul]), sumInt_zero]
                  · simp), sumInt_zero]
              rw [h1, h2]; rfl
            -- Abbreviations matching `buildSupportCombined`:
            let activeDlts := collectActiveDlts outerMask 8 []
            let w12s_0mP := sumShiftedVec8P2 w12_0m outerCnt
            let w12s_1mP := sumShiftedVec8P2 w12_1m outerCnt
            let w12s_2mP := sumShiftedVec8P2 w12_2m outerCnt
            let w12s_0pP := sumShiftedVec8P2 w12_0p outerCnt
            let w12s_1pP := sumShiftedVec8P2 w12_1p outerCnt
            let w12s_2pP := sumShiftedVec8P2 w12_2p outerCnt
            let h8_1m := map64Dot w8_1mP f8
            let h8_2m := map64Dot w8_2mP f8
            let h12s_1mLo := map64Dot w12s_1mP f12Lo
            let h12s_1mHi := map64Dot w12s_1mP f12Hi
            let h12s_2mLo := map64Dot w12s_2mP f12Lo
            let h12s_2mHi := map64Dot w12s_2mP f12Hi
            have hw12d_eq :
                (∀ d, d < 8 → w12d_0mP.get d = packW8Rev (shiftVec8 w12_0m d)) ∧
                (∀ d, d < 8 → w12d_1mP.get d = packW8Rev (shiftVec8 w12_1m d)) ∧
                (∀ d, d < 8 → w12d_2mP.get d = packW8Rev (shiftVec8 w12_2m d)) ∧
                (∀ d, d < 8 → w12d_1pP.get d = packW8Rev (shiftVec8 w12_1p d)) ∧
                (∀ d, d < 8 → w12d_2pP.get d = packW8Rev (shiftVec8 w12_2p d)) := by
              refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
                (intro d hd; match d with | 0 => rfl | 1 => rfl | 2 => rfl | 3 => rfl | 4 => rfl | 5 => rfl | 6 => rfl | 7 => rfl | _ + 8 => omega)
            -- Spec of `buildSupLoopDPN`, `buildSupLoopC`, `buildSupLoopB`, `addOutersDiagM0Qab`, `addOutersPairM0Qab`, `buildSupLoopA`!
            have hloopD : ∀ (a b c : Nat) (ha : a < 8) (hb : b < 8) (hc : c < 8)
                (rem d0 : Nat) (hd0 : d0 + rem = 8) (B0 : Nat) (cell : SWAR16) (fCell : Nat → Int),
                let babc := flipBit (flipBit (bit8 a) (bit8 b)) (bit8 c)
                SWAR16Repr B0 cell fCell →
                SWAR16Repr (B0 + rem * 21000000000000)
                  (buildSupLoopDPN supV h8_2m h12s_2mLo h12s_2mHi babc rem d0 cell.1 cell.2)
                  (fun p => fCell p +
                    if h : ∃ d, d0 ≤ d ∧ d < 8 ∧ supV.get d = p then
                      S4Val (supV.get a) (supV.get b) (supV.get c) p
                    else 0) := by
              intro a b c ha hb hc rem
              induction rem with
              | zero =>
                intro d0 hd0 B0 cell fCell babc hcell
                unfold buildSupLoopDPN
                refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ hcell)
                intro p _; have hno : ¬ ∃ d, d0 ≤ d ∧ d < 8 ∧ supV.get d = p := by rintro ⟨d, h1, h2, _⟩; omega
                rw [dif_neg hno, Int.add_zero]
              | succ r ih =>
                intro d0 hd0 B0 cell fCell babc hcell
                have hd0_lt : d0 < 8 := by omega
                have hsd_lt : supV.get d0 < 16 := hsupV_lt d0 hd0_lt
                have hm_babc : babc < 256 := by
                  have h1 := (maskProd_bit8 a (r8Sign 0) ha (fun u _ => r8Sign_pm1 0 u)).1
                  have h2 := (maskProd_flipBit (bit8 a) b (r8Sign 0) h1 hb (fun u _ => r8Sign_pm1 0 u)).1
                  exact (maskProd_flipBit _ c (r8Sign 0) h2 hc (fun u _ => r8Sign_pm1 0 u)).1
                have hm_babcd : flipBit babc (bit8 d0) < 256 :=
                  (maskProd_flipBit babc d0 (r8Sign 0) hm_babc hd0_lt (fun u _ => r8Sign_pm1 0 u)).1
                have hv8 := hdot8 w8_2m (fun r hr => (w8_bounds r hr).2.2.1) (flipBit babc (bit8 d0)) hm_babcd
                have hv12 := hdot12All w12_2m (fun r hr => (w12_bounds r hr).2.2.1) (flipBit babc (bit8 d0)) hm_babcd
                have hev8 : evalMat64R8 h8_2m (flipBit babc (bit8 d0)) = dotKronCancel (evalMat64R8 f8 (flipBit babc (bit8 d0))) w8_2mP :=
                  evalMat64R8_map64Dot w8_2mP f8 _
                have hev12 : evalMat128R12 h12s_2mLo h12s_2mHi (flipBit babc (bit8 d0)) =
                    dotKronCancel (evalMat128R12 f12Lo f12Hi (flipBit babc (bit8 d0))) w12s_2mP :=
                  evalMat128R12_map64Dot w12s_2mP f12Lo f12Hi _
                have hstep := SWAR16Repr_addSinglePN (dB := 21000000000000) hcell hsd_lt
                  (vp := (evalMat64R8 h8_2m (flipBit babc (bit8 d0))).p + (evalMat128R12 h12s_2mLo h12s_2mHi (flipBit babc (bit8 d0))).p)
                  (vn := (evalMat64R8 h8_2m (flipBit babc (bit8 d0))).n + (evalMat128R12 h12s_2mLo h12s_2mHi (flipBit babc (bit8 d0))).n)
                  (v := S4Val (supV.get a) (supV.get b) (supV.get c) (supV.get d0))
                  (by rw [hev8, hev12]; dsimp [w8_2mP, w12s_2mP] at *; omega)
                  (by rw [hev8, hev12]; dsimp [w8_2mP, w12s_2mP] at *; omega)
                  (by rw [hev8, hev12, ofNat_add_eq, ofNat_add_eq, hS4_iiii a b c d0 ha hb hc hd0_lt]
                      dsimp [babc, w8_2mP, w12s_2mP] at hv8 hv12 ⊢; omega)
                unfold buildSupLoopDPN
                have hrec := ih (d0 + 1) (by omega) (B0 + 21000000000000) _ _ hstep
                refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ hrec)
                intro p _
                by_cases hpe : p = supV.get d0
                · subst hpe
                  have h1 : ∃ d, d0 ≤ d ∧ d < 8 ∧ supV.get d = supV.get d0 := ⟨d0, Nat.le_refl d0, hd0_lt, rfl⟩
                  have h2 : ¬ ∃ d, d0 + 1 ≤ d ∧ d < 8 ∧ supV.get d = supV.get d0 := by
                    rintro ⟨d, hd1, hd8, heq⟩; have := hsupV_inj d d0 hd8 hd0_lt heq; omega
                  rw [if_pos rfl, dif_neg h2, dif_pos h1, Int.add_zero]
                · rw [if_neg hpe, Int.add_zero]
                  have hiff : (∃ d, d0 + 1 ≤ d ∧ d < 8 ∧ supV.get d = p) ↔ (∃ d, d0 ≤ d ∧ d < 8 ∧ supV.get d = p) := by
                    constructor
                    · rintro ⟨d, h1, h2, h3⟩; exact ⟨d, by omega, h2, h3⟩
                    · rintro ⟨d, h1, h2, h3⟩
                      by_cases hdd : d = d0
                      · subst hdd; exact False.elim (hpe h3.symm)
                      · exact ⟨d, by omega, h2, h3⟩
                  by_cases hex : ∃ d, d0 + 1 ≤ d ∧ d < 8 ∧ supV.get d = p
                  · rw [dif_pos hex, dif_pos (hiff.mp hex)]
                  · rw [dif_neg hex, dif_neg (fun h => hex (hiff.mpr h))]
            have hloopC : ∀ (a b : Nat) (ha : a < 8) (hb : b < 8) (hab : a ≤ b)
                (rem c0 : Nat) (hc0 : c0 + rem = 8) (B0 B1 : Nat) (gCell : SWAR16) (fG : Nat → Int)
                (s4Row : Vec16 SWAR16) (fS4 : Nat → Nat → Int),
                let bab := flipBit (bit8 a) (bit8 b)
                SWAR16Repr B0 gCell fG →
                (∀ p, p < 16 → SWAR16Repr (if ∃ c, c0 ≤ c ∧ c < 8 ∧ supV.get c = p then B1 else B1 + 170000000000000) (s4Row.get p) (fS4 p)) →
                let res := buildSupLoopC supV h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi f12Lo f12Hi activeDlts bab rem c0 gCell.1 gCell.2 s4Row
                SWAR16Repr (B0 + rem * 21000000000000) res.1
                  (fun p => fG p + if ∃ c, c0 ≤ c ∧ c < 8 ∧ supV.get c = p then G3Val (supV.get a) (supV.get b) p else 0) ∧
                (∀ p, p < 16 → SWAR16Repr (B1 + 170000000000000) (res.2.get p)
                  (fun q => fS4 p q +
                    if ∃ c, c0 ≤ c ∧ c < 8 ∧ supV.get c = p then
                      if decide (p ≤ q) && supL.contains q || !supL.contains q then S4Val (supV.get a) (supV.get b) p q else 0
                    else 0)) := by
              intro a b ha hb hab rem
              induction rem with
              | zero =>
                intro c0 hc0 B0 B1 gCell fG s4Row fS4 bab hg hs4
                unfold buildSupLoopC
                have hno : ∀ p, ¬ ∃ c, c0 ≤ c ∧ c < 8 ∧ supV.get c = p := fun p ⟨c, h1, h2, _⟩ => by omega
                refine ⟨SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun p _ => by simp [hno p]) hg), fun p hp => ?_⟩
                have h1 := hs4 p hp; rw [if_neg (hno p)] at h1
                exact SWAR16Repr_congr (fun q _ => by simp [hno p]) h1
              | succ r ih =>
                intro c0 hc0 B0 B1 gCell fG s4Row fS4 bab hg hs4
                have hc0_lt : c0 < 8 := by omega
                have hsc_lt : supV.get c0 < 16 := hsupV_lt c0 hc0_lt
                have hm_bab : bab < 256 :=
                  (maskProd_flipBit (bit8 a) b (r8Sign 0) (maskProd_bit8 a (r8Sign 0) ha (fun u _ => r8Sign_pm1 0 u)).1 hb (fun u _ => r8Sign_pm1 0 u)).1
                have hm_babc : flipBit bab (bit8 c0) < 256 :=
                  (maskProd_flipBit bab c0 (r8Sign 0) hm_bab hc0_lt (fun u _ => r8Sign_pm1 0 u)).1
                have hg8 := hdot8 w8_1m (fun r hr => (w8_bounds r hr).2.1) (flipBit bab (bit8 c0)) hm_babc
                have hg12 := hdot12All w12_1m (fun r hr => (w12_bounds r hr).2.1) (flipBit bab (bit8 c0)) hm_babc
                have hev8 : evalMat64R8 h8_1m (flipBit bab (bit8 c0)) = dotKronCancel (evalMat64R8 f8 (flipBit bab (bit8 c0))) w8_1mP :=
                  evalMat64R8_map64Dot w8_1mP f8 _
                have hev12 : evalMat128R12 h12s_1mLo h12s_1mHi (flipBit bab (bit8 c0)) =
                    dotKronCancel (evalMat128R12 f12Lo f12Hi (flipBit bab (bit8 c0))) w12s_1mP :=
                  evalMat128R12_map64Dot w12s_1mP f12Lo f12Hi _
                have hgStep := SWAR16Repr_addSinglePN (dB := 21000000000000) hg hsc_lt
                  (vp := (evalMat64R8 h8_1m (flipBit bab (bit8 c0))).p + (evalMat128R12 h12s_1mLo h12s_1mHi (flipBit bab (bit8 c0))).p)
                  (vn := (evalMat64R8 h8_1m (flipBit bab (bit8 c0))).n + (evalMat128R12 h12s_1mLo h12s_1mHi (flipBit bab (bit8 c0))).n)
                  (v := G3Val (supV.get a) (supV.get b) (supV.get c0))
                  (by rw [hev8, hev12]; dsimp [w8_1mP, w12s_1mP] at *; omega)
                  (by rw [hev8, hev12]; dsimp [w8_1mP, w12s_1mP] at *; omega)
                  (by rw [hev8, hev12, ofNat_add_eq, ofNat_add_eq, hG3_iii a b c0 ha hb hc0_lt]
                      dsimp [bab, w8_1mP, w12s_1mP] at hg8 hg12 ⊢; omega)
                -- Update `s4Row` at `sc`:
                have hs4_sc0 := hs4 (supV.get c0) hsc_lt
                rw [if_pos ⟨c0, Nat.le_refl c0, hc0_lt, rfl⟩] at hs4_sc0
                have hact := addActiveDltsP2_spec (scale := 2) (by omega) (hf12_sp (flipBit bab (bit8 c0)) hm_babc)
                  (fun r hr => (w12_bounds r hr).2.2.1) hw12d_eq.2.2.1 hout_msk hs4_sc0
                have hact' : SWAR16Repr (B1 + 8 * 2 * 51200000000)
                    (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit bab (bit8 c0))) 2 w12d_2mP activeDlts (s4Row.get (supV.get c0)))
                    (fun q => fS4 (supV.get c0) q + if supL.contains q = false then S4Val (supV.get a) (supV.get b) (supV.get c0) q else 0) := by
                  rw [show activeDlts = collectActiveDlts outerMask 8 [] from rfl]
                  refine SWAR16Repr_congr ?_ hact
                  intro q hq; refine int_add_congr rfl ?_
                  cases hco : supL.contains q
                  · rcases hout_ph q hq hco with ⟨dlt, _, hphO⟩
                    simp only [↓reduceIte, hphO]
                    have hr12_lt : ∀ idx, idx < 128 → r12InOf idx < 8 := by
                      intro idx hidx; by_cases h64 : idx < 64
                      · rcases hm12L_sp idx h64 with ⟨r0, hr0, hphI, _⟩; dsimp [r12InOf, r12LoOf]; rw [if_pos h64, hphI]; exact hr0
                      · rcases hm12H_sp (idx - 64) (by omega) with ⟨r0, hr0, hphI, _⟩; dsimp [r12InOf, r12HiOf]; rw [if_neg h64, hphI]; exact hr0
                    rw [hcollapse 128 _ r12InOf _ hr12_lt, hS4_iiio a b c0 q ha hb hc0_lt hq hco]
                    dsimp [R12MomOut, dltOf]; rw [hphO]
                  · simp
                have hdStep := hloopD a b c0 ha hb hc0_lt (8 - c0) c0 (by omega) (B1 + 8 * 2 * 51200000000) _ _ hact'
                have hs4_sc_done : SWAR16Repr (B1 + 170000000000000)
                    (let (cp1, cn1) := addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit bab (bit8 c0))) 2 w12d_2mP activeDlts (s4Row.get (supV.get c0))
                     buildSupLoopDPN supV h8_2m h12s_2mLo h12s_2mHi (flipBit bab (bit8 c0)) (8 - c0) c0 cp1 cn1)
                    (fun q => fS4 (supV.get c0) q +
                      if decide (supV.get c0 ≤ q) && supL.contains q || !supL.contains q then
                        S4Val (supV.get a) (supV.get b) (supV.get c0) q else 0) := by
                  refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ hdStep)
                  intro q hq
                  cases hco : supL.contains q
                  · have hno : ¬ ∃ d, c0 ≤ d ∧ d < 8 ∧ supV.get d = q := by
                      rintro ⟨d, _, hd8, rfl⟩; have := hsup_get_in d hd8; rw [hco] at this; cases this
                    simp [hco, hno]
                  · rcases (hsup_mem_iff q).mp hco with ⟨d, hd8, rfl⟩
                    have hle_iff : (∃ d', c0 ≤ d' ∧ d' < 8 ∧ supV.get d' = supV.get d) ↔ supV.get c0 ≤ supV.get d := by
                      rw [hsupV_le_iff c0 d hc0_lt hd8]
                      constructor
                      · rintro ⟨d', h1, h2, heq⟩; rw [hsupV_inj d' d h2 hd8 heq] at h1; exact h1
                      · intro h1; exact ⟨d, h1, hd8, rfl⟩
                    by_cases hle : supV.get c0 ≤ supV.get d
                    · simp [hco, hle, hle_iff.mpr hle]
                    · simp [hco, hle, (mt hle_iff.mp hle)]
                let fS4' (p q : Nat) : Int :=
                  if p = supV.get c0 then
                    fS4 (supV.get c0) q +
                    if decide (supV.get c0 ≤ q) && supL.contains q || !supL.contains q then
                      S4Val (supV.get a) (supV.get b) (supV.get c0) q else 0
                  else fS4 p q
                have hs4_next : ∀ p, p < 16 →
                    SWAR16Repr (if ∃ c, c0 + 1 ≤ c ∧ c < 8 ∧ supV.get c = p then B1 else B1 + 170000000000000)
                      ((s4Row.modify (supV.get c0) fun cell =>
                        let (cp1, cn1) := addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit bab (bit8 c0))) 2 w12d_2mP activeDlts cell
                        buildSupLoopDPN supV h8_2m h12s_2mLo h12s_2mHi (flipBit bab (bit8 c0)) (8 - c0) c0 cp1 cn1).get p) (fS4' p) := by
                  intro p hp
                  rw [vec16_get_modify s4Row (supV.get c0) p _ hsc_lt hp]
                  by_cases hpe : p = supV.get c0
                  · subst hpe
                    have hno : ¬ ∃ c, c0 + 1 ≤ c ∧ c < 8 ∧ supV.get c = supV.get c0 := by
                      rintro ⟨c, hc1, hc8, heq⟩; have := hsupV_inj c c0 hc8 hc0_lt heq; omega
                    rw [if_pos rfl, if_neg hno]; dsimp [fS4']; simp only [↓reduceIte]; exact hs4_sc_done
                  · rw [if_neg hpe]; dsimp [fS4']; simp only [hpe, ↓reduceIte]
                    have hiff : (∃ c, c0 + 1 ≤ c ∧ c < 8 ∧ supV.get c = p) ↔ (∃ c, c0 ≤ c ∧ c < 8 ∧ supV.get c = p) := by
                      constructor
                      · rintro ⟨c, h1, h2, h3⟩; exact ⟨c, by omega, h2, h3⟩
                      · rintro ⟨c, h1, h2, h3⟩
                        by_cases hcc : c = c0
                        · subst hcc; exact False.elim (hpe h3.symm)
                        · exact ⟨c, by omega, h2, h3⟩
                    have hprev := hs4 p hp
                    by_cases hex : ∃ c, c0 + 1 ≤ c ∧ c < 8 ∧ supV.get c = p
                    · rw [if_pos hex]; rw [if_pos (hiff.mp hex)] at hprev; exact hprev
                    · rw [if_neg hex]; rw [if_neg (fun h => hex (hiff.mpr h))] at hprev; exact hprev
                unfold buildSupLoopC
                rcases ih (c0 + 1) (by omega) (B0 + 21000000000000) B1 _ _ _ fS4' hgStep hs4_next with ⟨hgOut, hs4Out⟩
                refine ⟨SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ hgOut), fun p hp => SWAR16Repr_congr ?_ (hs4Out p hp)⟩
                · intro p _
                  by_cases hpe : p = supV.get c0
                  · subst hpe
                    have hno : ¬ ∃ c, c0 + 1 ≤ c ∧ c < 8 ∧ supV.get c = supV.get c0 := by
                      rintro ⟨c, hc1, hc8, heq⟩; have := hsupV_inj c c0 hc8 hc0_lt heq; omega
                    simp [hno, show ∃ c, c0 ≤ c ∧ c < 8 ∧ supV.get c = supV.get c0 from ⟨c0, Nat.le_refl c0, hc0_lt, rfl⟩]
                  · have hiff : (∃ c, c0 + 1 ≤ c ∧ c < 8 ∧ supV.get c = p) ↔ (∃ c, c0 ≤ c ∧ c < 8 ∧ supV.get c = p) := by
                      constructor
                      · rintro ⟨c, h1, h2, h3⟩; exact ⟨c, by omega, h2, h3⟩
                      · rintro ⟨c, h1, h2, h3⟩
                        by_cases hcc : c = c0
                        · subst hcc; exact False.elim (hpe h3.symm)
                        · exact ⟨c, by omega, h2, h3⟩
                    by_cases hex : ∃ c, c0 + 1 ≤ c ∧ c < 8 ∧ supV.get c = p
                    · simp [hpe, hex, hiff.mp hex]
                    · simp [hpe, hex, mt hiff.mpr hex]
                · intro q _; dsimp only [fS4']
                  by_cases hpe : p = supV.get c0
                  · subst hpe
                    have hno : ¬ ∃ c, c0 + 1 ≤ c ∧ c < 8 ∧ supV.get c = supV.get c0 := by
                      rintro ⟨c, hc1, hc8, heq⟩; have := hsupV_inj c c0 hc8 hc0_lt heq; omega
                    simp [hno, show ∃ c, c0 ≤ c ∧ c < 8 ∧ supV.get c = supV.get c0 from ⟨c0, Nat.le_refl c0, hc0_lt, rfl⟩]
                  · have hiff : (∃ c, c0 + 1 ≤ c ∧ c < 8 ∧ supV.get c = p) ↔ (∃ c, c0 ≤ c ∧ c < 8 ∧ supV.get c = p) := by
                      constructor
                      · rintro ⟨c, h1, h2, h3⟩; exact ⟨c, by omega, h2, h3⟩
                      · rintro ⟨c, h1, h2, h3⟩
                        by_cases hcc : c = c0
                        · subst hcc; exact False.elim (hpe h3.symm)
                        · exact ⟨c, by omega, h2, h3⟩
                    by_cases hex : ∃ c, c0 + 1 ≤ c ∧ c < 8 ∧ supV.get c = p
                    · simp [hpe, hex, hiff.mp hex]
                    · simp [hpe, hex, mt hiff.mpr hex]
            -- Next: `buildSupLoopB_spec`!
            have hloopB : ∀ (a : Nat) (ha : a < 8) (rem b0 : Nat) (hb0 : b0 + rem = 8) (hab0 : a ≤ b0)
                (BM BQ BG : Nat) (m0Row qabRow : SWAR16) (fM0 fQab : Nat → Int)
                (g3Pl s4O2Pl : Vec16 SWAR16) (s4Pl : Vec16 (Vec16 SWAR16))
                (fG3 fS4O2 : Nat → Nat → Int) (fS4 : Nat → Nat → Nat → Int),
                SWAR16Repr BM m0Row fM0 →
                SWAR16Repr BQ qabRow fQab →
                (∀ p, p < 16 → SWAR16Repr (if ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = p then BG else BG + 170000000000000) (g3Pl.get p) (fG3 p)) →
                (∀ p, p < 16 → SWAR16Repr (if ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = p then BG else BG + 170000000000000) (s4O2Pl.get p) (fS4O2 p)) →
                (∀ p q, p < 16 → q < 16 → SWAR16Repr (if ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = p then BG else BG + 170000000000000) ((s4Pl.get p).get q) (fS4 p q)) →
                let res :=
                  buildSupLoopB supV f8 f12Lo f12Hi w12s_0mP w12s_2pP
                    h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi activeDlts (bit8 a)
                    rem b0 m0Row.1 m0Row.2 qabRow.1 qabRow.2 g3Pl s4O2Pl s4Pl
                SWAR16Repr (BM + rem * 21000000000000) res.1
                  (fun p => fM0 p + if ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = p then
                    shellM0 (supR8Vecs supL) cvv8LoNum envR8Min k0Num32 (supV.get a) p +
                    shellM0 (supR12Vecs supL) cvv12LoNum envR12Min k0Num32 (supV.get a) p else 0) ∧
                SWAR16Repr (BQ + rem * 21000000000000) res.2.1
                  (fun p => fQab p + if ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = p then
                    shellQab (supR8Vecs supL) cI8HiNum envR8Max k0Num32 (supV.get a) p +
                    shellQab (supR12Vecs supL) cI12HiNum envR12Max k0Num32 (supV.get a) p else 0) ∧
                (∀ p, p < 16 → SWAR16Repr (BG + 170000000000000) (res.2.2.1.get p)
                  (fun q => fG3 p q + if ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = p then
                    if decide (p ≤ q) && supL.contains q || !supL.contains q then G3Val (supV.get a) p q else 0 else 0)) ∧
                (∀ p, p < 16 → SWAR16Repr (BG + 170000000000000) (res.2.2.2.1.get p)
                  (fun q => fS4O2 p q + if ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = p then
                    if !supL.contains q then S4Val (supV.get a) p q q else 0 else 0)) ∧
                (∀ p q, p < 16 → q < 16 → SWAR16Repr (BG + 170000000000000) ((res.2.2.2.2.get p).get q)
                  (fun r => fS4 p q r + if ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = p then
                    if decide (p ≤ q) && supL.contains q && (decide (q ≤ r) && supL.contains r || !supL.contains r) then
                      S4Val (supV.get a) p q r else 0 else 0)) := by
              intro a ha rem
              induction rem with
              | zero =>
                intro b0 hb0 _ BM BQ BG m0Row qabRow fM0 fQab g3Pl s4O2Pl s4Pl fG3 fS4O2 fS4 hm0 hqab hg3 hs4O2 hs4
                unfold buildSupLoopB
                have hno : ∀ p, ¬ ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = p := fun p ⟨b, h1, h2, _⟩ => by omega
                refine ⟨SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun p _ => by simp [hno p]) hm0),
                        SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun p _ => by simp [hno p]) hqab),
                        fun p hp => by have h := hg3 p hp; rw [if_neg (hno p)] at h; exact SWAR16Repr_congr (fun q _ => by simp [hno p]) h,
                        fun p hp => by have h := hs4O2 p hp; rw [if_neg (hno p)] at h; exact SWAR16Repr_congr (fun q _ => by simp [hno p]) h,
                        fun p q hp hq => by have h := hs4 p q hp hq; rw [if_neg (hno p)] at h; exact SWAR16Repr_congr (fun r _ => by simp [hno p]) h⟩
              | succ r ih =>
                intro b0 hb0 hab0 BM BQ BG m0Row qabRow fM0 fQab g3Pl s4O2Pl s4Pl fG3 fS4O2 fS4 hm0 hqab hg3 hs4O2 hs4
                have hb0_lt : b0 < 8 := by omega
                have hsb_lt : supV.get b0 < 16 := hsupV_lt b0 hb0_lt
                have hm_bab : flipBit (bit8 a) (bit8 b0) < 256 :=
                  (maskProd_flipBit (bit8 a) b0 (r8Sign 0) (maskProd_bit8 a (r8Sign 0) ha (fun u _ => r8Sign_pm1 0 u)).1 hb0_lt (fun u _ => r8Sign_pm1 0 u)).1
                -- `m0` and `qab` step:
                have hm8 := hdot8 w8_0m (fun r hr => (w8_bounds r hr).1) _ hm_bab
                have hm12 := hdot12All w12_0m (fun r hr => (w12_bounds r hr).1) _ hm_bab
                have hq8 := hdot8 w8_2p (fun r hr => (w8_bounds r hr).2.2.2.2.2) _ hm_bab
                have hq12 := hdot12All w12_2p (fun r hr => (w12_bounds r hr).2.2.2.2.2) _ hm_bab
                have hm0_val : R8Mom w8_0m (flipBit (bit8 a) (bit8 b0)) + R12MomAll w12_0m (flipBit (bit8 a) (bit8 b0)) =
                    shellM0 (supR8Vecs supL) cvv8LoNum envR8Min k0Num32 (supV.get a) (supV.get b0) +
                    shellM0 (supR12Vecs supL) cvv12LoNum envR12Min k0Num32 (supV.get a) (supV.get b0) :=
                  (h2_in cvv8LoNum cvv12LoNum envR8Min envR12Min w8_0m w12_0m
                    (fun r => Or.inl (w8_get_eq r).1) (fun r => Or.inl (w12_get_eq r).1)
                    QuadEnv.d0 QuadEnv.d0 (fun r => (w8_get_eq r).1) (fun r => (w12_get_eq r).1) a b0 ha hb0_lt).symm
                have hqab_val : R8Mom w8_2p (flipBit (bit8 a) (bit8 b0)) + R12MomAll w12_2p (flipBit (bit8 a) (bit8 b0)) =
                    shellQab (supR8Vecs supL) cI8HiNum envR8Max k0Num32 (supV.get a) (supV.get b0) +
                    shellQab (supR12Vecs supL) cI12HiNum envR12Max k0Num32 (supV.get a) (supV.get b0) :=
                  (h2_in cI8HiNum cI12HiNum envR8Max envR12Max w8_2p w12_2p
                    (fun r => Or.inr (w8_get_eq r).2.2.2.2.2) (fun r => Or.inr (w12_get_eq r).2.2.2.2.2)
                    QuadEnv.d2 QuadEnv.d2 (fun r => (w8_get_eq r).2.2.2.2.2) (fun r => (w12_get_eq r).2.2.2.2.2) a b0 ha hb0_lt).symm
                have hm0Step := SWAR16Repr_addSinglePN (dB := 21000000000000) hm0 hsb_lt
                  (vp := (dotKronCancel (evalMat64R8 f8 (flipBit (bit8 a) (bit8 b0))) w8_0mP).p +
                         (dotKronCancel (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) w12s_0mP).p)
                  (vn := (dotKronCancel (evalMat64R8 f8 (flipBit (bit8 a) (bit8 b0))) w8_0mP).n +
                         (dotKronCancel (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) w12s_0mP).n)
                  (v := shellM0 (supR8Vecs supL) cvv8LoNum envR8Min k0Num32 (supV.get a) (supV.get b0) +
                        shellM0 (supR12Vecs supL) cvv12LoNum envR12Min k0Num32 (supV.get a) (supV.get b0))
                  (by dsimp [w8_0mP, w12s_0mP] at *; omega) (by dsimp [w8_0mP, w12s_0mP] at *; omega)
                  (by rw [ofNat_add_eq, ofNat_add_eq, ← hm0_val]; dsimp [w8_0mP, w12s_0mP] at hm8 hm12 ⊢; omega)
                have hqabStep := SWAR16Repr_addSinglePN (dB := 21000000000000) hqab hsb_lt
                  (vp := (dotKronCancel (evalMat64R8 f8 (flipBit (bit8 a) (bit8 b0))) w8_2pP).p +
                         (dotKronCancel (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) w12s_2pP).p)
                  (vn := (dotKronCancel (evalMat64R8 f8 (flipBit (bit8 a) (bit8 b0))) w8_2pP).n +
                         (dotKronCancel (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) w12s_2pP).n)
                  (v := shellQab (supR8Vecs supL) cI8HiNum envR8Max k0Num32 (supV.get a) (supV.get b0) +
                        shellQab (supR12Vecs supL) cI12HiNum envR12Max k0Num32 (supV.get a) (supV.get b0))
                  (by dsimp [w8_2pP, w12s_2pP] at *; omega) (by dsimp [w8_2pP, w12s_2pP] at *; omega)
                  (by rw [ofNat_add_eq, ofNat_add_eq, ← hqab_val]; dsimp [w8_2pP, w12s_2pP] at hq8 hq12 ⊢; omega)
                -- `g3` and `s4O2` active-dlts + `buildSupLoopC`:
                have hr12_lt : ∀ idx, idx < 128 → r12InOf idx < 8 := by
                  intro idx hidx; by_cases h64 : idx < 64
                  · rcases hm12L_sp idx h64 with ⟨r0, hr0, hphI, _⟩; dsimp [r12InOf, r12LoOf]; rw [if_pos h64, hphI]; exact hr0
                  · rcases hm12H_sp (idx - 64) (by omega) with ⟨r0, hr0, hphI, _⟩; dsimp [r12InOf, r12HiOf]; rw [if_neg h64, hphI]; exact hr0
                have hg3_sb0 := hg3 (supV.get b0) hsb_lt
                rw [if_pos ⟨b0, Nat.le_refl b0, hb0_lt, rfl⟩] at hg3_sb0
                have hg3_act := addActiveDltsP2_spec (scale := 2) (by omega) (hf12_sp _ hm_bab)
                  (fun r hr => (w12_bounds r hr).2.1) hw12d_eq.2.1 hout_msk hg3_sb0
                have hg3_act' : SWAR16Repr (BG + 8 * 2 * 51200000000)
                    (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) 2 w12d_1mP activeDlts (g3Pl.get (supV.get b0)))
                    (fun q => fG3 (supV.get b0) q + if supL.contains q = false then G3Val (supV.get a) (supV.get b0) q else 0) := by
                  rw [show activeDlts = collectActiveDlts outerMask 8 [] from rfl]
                  refine SWAR16Repr_congr ?_ hg3_act; intro q hq; refine int_add_congr rfl ?_
                  cases hco : supL.contains q
                  · rcases hout_ph q hq hco with ⟨dlt, _, hphO⟩
                    simp only [↓reduceIte, hphO]
                    rw [hcollapse 128 _ r12InOf _ hr12_lt, hG3_iio a b0 q ha hb0_lt hq hco]
                    dsimp [R12MomOut, dltOf]; rw [hphO]
                  · simp
                have hs4O2_sb0 := hs4O2 (supV.get b0) hsb_lt
                rw [if_pos ⟨b0, Nat.le_refl b0, hb0_lt, rfl⟩] at hs4O2_sb0
                have hs4O2_act := addActiveDltsP2_spec (scale := 4) (by omega) (hf12_sp _ hm_bab)
                  (fun r hr => (w12_bounds r hr).2.2.1) hw12d_eq.2.2.1 hout_msk hs4O2_sb0
                have hs4O2_done : SWAR16Repr (BG + 170000000000000)
                    (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) 4 w12d_2mP activeDlts (s4O2Pl.get (supV.get b0)))
                    (fun q => fS4O2 (supV.get b0) q + if !supL.contains q then S4Val (supV.get a) (supV.get b0) q q else 0) := by
                  rw [show activeDlts = collectActiveDlts outerMask 8 [] from rfl]
                  refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ hs4O2_act); intro q hq; refine int_add_congr rfl ?_
                  cases hco : supL.contains q
                  · rcases hout_ph q hq hco with ⟨dlt, _, hphO⟩
                    simp only [↓reduceIte, hphO, Bool.not_false]
                    rw [hcollapse 128 _ r12InOf _ hr12_lt, hS4_iioo a b0 q ha hb0_lt hq hco]
                    dsimp [R12MomOut, dltOf]; rw [hphO]
                  · simp
                have hs4_sb0 : ∀ q, q < 16 →
                    SWAR16Repr (if ∃ c, b0 ≤ c ∧ c < 8 ∧ supV.get c = q then BG else BG + 170000000000000)
                      ((s4Pl.get (supV.get b0)).get q) (fS4 (supV.get b0) q) := by
                  intro q hq
                  have h := hs4 (supV.get b0) q hsb_lt hq
                  rw [if_pos ⟨b0, Nat.le_refl b0, hb0_lt, rfl⟩] at h
                  split
                  · exact h
                  · exact SWAR16Repr_mono (by omega) h
                rcases hloopC a b0 ha hb0_lt hab0 (8 - b0) b0 (by omega) (BG + 8 * 2 * 51200000000) BG _ _ _ _ hg3_act' hs4_sb0 with ⟨hg3C, hs4C⟩
                have hg3_done : SWAR16Repr (BG + 170000000000000)
                    (buildSupLoopC supV h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi f12Lo f12Hi activeDlts (flipBit (bit8 a) (bit8 b0)) (8 - b0) b0
                      (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) 2 w12d_1mP activeDlts (g3Pl.get (supV.get b0))).1
                      (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) 2 w12d_1mP activeDlts (g3Pl.get (supV.get b0))).2
                      (s4Pl.get (supV.get b0))).1
                    (fun q => fG3 (supV.get b0) q +
                      if decide (supV.get b0 ≤ q) && supL.contains q || !supL.contains q then G3Val (supV.get a) (supV.get b0) q else 0) := by
                  refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ hg3C); intro q hq
                  cases hco : supL.contains q
                  · have hno : ¬ ∃ c, b0 ≤ c ∧ c < 8 ∧ supV.get c = q := by
                      rintro ⟨c, _, hc8, rfl⟩; have := hsup_get_in c hc8; rw [hco] at this; cases this
                    simp [hco, hno]
                  · rcases (hsup_mem_iff q).mp hco with ⟨c, hc8, rfl⟩
                    have hle_iff : (∃ c', b0 ≤ c' ∧ c' < 8 ∧ supV.get c' = supV.get c) ↔ supV.get b0 ≤ supV.get c := by
                      rw [hsupV_le_iff b0 c hb0_lt hc8]; constructor
                      · rintro ⟨c', h1, h2, heq⟩; rw [hsupV_inj c' c h2 hc8 heq] at h1; exact h1
                      · intro h1; exact ⟨c, h1, hc8, rfl⟩
                    by_cases hle : supV.get b0 ≤ supV.get c
                    · simp [hco, hle, hle_iff.mpr hle]
                    · simp [hco, hle, mt hle_iff.mp hle]
                have hs4_done : ∀ q, q < 16 → SWAR16Repr (BG + 170000000000000)
                    ((buildSupLoopC supV h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi f12Lo f12Hi activeDlts (flipBit (bit8 a) (bit8 b0)) (8 - b0) b0
                      (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) 2 w12d_1mP activeDlts (g3Pl.get (supV.get b0))).1
                      (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) 2 w12d_1mP activeDlts (g3Pl.get (supV.get b0))).2
                      (s4Pl.get (supV.get b0))).2.get q)
                    (fun r => fS4 (supV.get b0) q r +
                      if decide (supV.get b0 ≤ q) && supL.contains q && (decide (q ≤ r) && supL.contains r || !supL.contains r) then
                        S4Val (supV.get a) (supV.get b0) q r else 0) := by
                  intro q hq
                  refine SWAR16Repr_congr ?_ (hs4C q hq); intro r _
                  cases hco : supL.contains q
                  · have hno : ¬ ∃ c, b0 ≤ c ∧ c < 8 ∧ supV.get c = q := by
                      rintro ⟨c, _, hc8, rfl⟩; have := hsup_get_in c hc8; rw [hco] at this; cases this
                    simp [hco, hno]
                  · rcases (hsup_mem_iff q).mp hco with ⟨c, hc8, rfl⟩
                    have hle_iff : (∃ c', b0 ≤ c' ∧ c' < 8 ∧ supV.get c' = supV.get c) ↔ supV.get b0 ≤ supV.get c := by
                      rw [hsupV_le_iff b0 c hb0_lt hc8]; constructor
                      · rintro ⟨c', h1, h2, heq⟩; rw [hsupV_inj c' c h2 hc8 heq] at h1; exact h1
                      · intro h1; exact ⟨c, h1, hc8, rfl⟩
                    by_cases hle : supV.get b0 ≤ supV.get c
                    · simp [hco, hle, hle_iff.mpr hle]
                    · simp [hco, hle, mt hle_iff.mp hle]
                -- Prepare updated `fG3'`, `fS4O2'`, `fS4'` and invoke `ih`!
                let fG3' (p q : Nat) : Int :=
                  if p = supV.get b0 then fG3 (supV.get b0) q +
                    if decide (supV.get b0 ≤ q) && supL.contains q || !supL.contains q then G3Val (supV.get a) (supV.get b0) q else 0
                  else fG3 p q
                let fS4O2' (p q : Nat) : Int :=
                  if p = supV.get b0 then fS4O2 (supV.get b0) q +
                    if !supL.contains q then S4Val (supV.get a) (supV.get b0) q q else 0
                  else fS4O2 p q
                let fS4' (p q r : Nat) : Int :=
                  if p = supV.get b0 then fS4 (supV.get b0) q r +
                    if decide (supV.get b0 ≤ q) && supL.contains q && (decide (q ≤ r) && supL.contains r || !supL.contains r) then
                      S4Val (supV.get a) (supV.get b0) q r else 0
                  else fS4 p q r
                have hiff_b : ∀ p, p ≠ supV.get b0 →
                    ((∃ b, b0 + 1 ≤ b ∧ b < 8 ∧ supV.get b = p) ↔ (∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = p)) := by
                  intro p hne; constructor
                  · rintro ⟨b, h1, h2, h3⟩; exact ⟨b, by omega, h2, h3⟩
                  · rintro ⟨b, h1, h2, h3⟩
                    by_cases hbb : b = b0
                    · subst hbb; exact False.elim (hne h3.symm)
                    · exact ⟨b, by omega, h2, h3⟩
                have hno_b0 : ¬ ∃ b, b0 + 1 ≤ b ∧ b < 8 ∧ supV.get b = supV.get b0 := by
                  rintro ⟨b, hb1, hb8, heq⟩; have := hsupV_inj b b0 hb8 hb0_lt heq; omega
                let loopCRes := buildSupLoopC supV h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi f12Lo f12Hi
                  activeDlts (flipBit (bit8 a) (bit8 b0)) (8 - b0) b0
                  (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) 2 w12d_1mP activeDlts (g3Pl.get (supV.get b0))).1
                  (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) 2 w12d_1mP activeDlts (g3Pl.get (supV.get b0))).2
                  (s4Pl.get (supV.get b0))
                let g3PlNext := g3Pl.set (supV.get b0) loopCRes.1
                let s4O2PlNext := s4O2Pl.modify (supV.get b0) (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (flipBit (bit8 a) (bit8 b0))) 4 w12d_2mP activeDlts)
                let s4PlNext := s4Pl.set (supV.get b0) loopCRes.2
                unfold buildSupLoopB
                rcases ih (b0 + 1) (by omega) (by omega) (BM + 21000000000000) (BQ + 21000000000000) BG _ _ _ _
                  g3PlNext s4O2PlNext s4PlNext fG3' fS4O2' fS4' hm0Step hqabStep
                  (fun p hp => by
                    dsimp only [g3PlNext]
                    rw [vec16_get_set _ (supV.get b0) p _ hsb_lt hp]
                    by_cases hpe : p = supV.get b0
                    · subst hpe; simp only [↓reduceIte, hno_b0, fG3']; exact hg3_done
                    · rw [if_neg hpe]; simp only [fG3', hpe, ↓reduceIte]
                      have h := hg3 p hp
                      by_cases hex : ∃ b, b0 + 1 ≤ b ∧ b < 8 ∧ supV.get b = p
                      · rw [if_pos hex]; rw [if_pos ((hiff_b p hpe).mp hex)] at h; exact h
                      · rw [if_neg hex]; rw [if_neg (mt (hiff_b p hpe).mpr hex)] at h; exact h)
                  (fun p hp => by
                    dsimp only [s4O2PlNext]
                    rw [vec16_get_modify _ (supV.get b0) p _ hsb_lt hp]
                    by_cases hpe : p = supV.get b0
                    · subst hpe; simp only [↓reduceIte, hno_b0, fS4O2']; exact hs4O2_done
                    · rw [if_neg hpe]; simp only [fS4O2', hpe, ↓reduceIte]
                      have h := hs4O2 p hp
                      by_cases hex : ∃ b, b0 + 1 ≤ b ∧ b < 8 ∧ supV.get b = p
                      · rw [if_pos hex]; rw [if_pos ((hiff_b p hpe).mp hex)] at h; exact h
                      · rw [if_neg hex]; rw [if_neg (mt (hiff_b p hpe).mpr hex)] at h; exact h)
                  (fun p q hp hq => by
                    dsimp only [s4PlNext]
                    rw [vec16_get_set _ (supV.get b0) p _ hsb_lt hp]
                    by_cases hpe : p = supV.get b0
                    · subst hpe; simp only [↓reduceIte, hno_b0, fS4']; exact hs4_done q hq
                    · rw [if_neg hpe]; simp only [fS4', hpe, ↓reduceIte]
                      have h := hs4 p q hp hq
                      by_cases hex : ∃ b, b0 + 1 ≤ b ∧ b < 8 ∧ supV.get b = p
                      · rw [if_pos hex]; rw [if_pos ((hiff_b p hpe).mp hex)] at h; exact h
                      · rw [if_neg hex]; rw [if_neg (mt (hiff_b p hpe).mpr hex)] at h; exact h)
                  with ⟨hm0O, hqabO, hg3O, hs4O2O, hs4O⟩
                refine ⟨SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ hm0O),
                        SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ hqabO),
                        fun p hp => SWAR16Repr_congr ?_ (hg3O p hp),
                        fun p hp => SWAR16Repr_congr ?_ (hs4O2O p hp),
                        fun p q hp hq => SWAR16Repr_congr ?_ (hs4O p q hp hq)⟩
                · intro p _; by_cases hpe : p = supV.get b0
                  · subst hpe; simp [hno_b0, show ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = supV.get b0 from ⟨b0, Nat.le_refl b0, hb0_lt, rfl⟩]
                  · by_cases hex : ∃ b, b0 + 1 ≤ b ∧ b < 8 ∧ supV.get b = p
                    · simp [hpe, hex, (hiff_b p hpe).mp hex]
                    · simp [hpe, hex, mt (hiff_b p hpe).mpr hex]
                · intro p _; by_cases hpe : p = supV.get b0
                  · subst hpe; simp [hno_b0, show ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = supV.get b0 from ⟨b0, Nat.le_refl b0, hb0_lt, rfl⟩]
                  · by_cases hex : ∃ b, b0 + 1 ≤ b ∧ b < 8 ∧ supV.get b = p
                    · simp [hpe, hex, (hiff_b p hpe).mp hex]
                    · simp [hpe, hex, mt (hiff_b p hpe).mpr hex]
                · intro q _; dsimp only [fG3']; by_cases hpe : p = supV.get b0
                  · subst hpe; simp [hno_b0, show ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = supV.get b0 from ⟨b0, Nat.le_refl b0, hb0_lt, rfl⟩]
                  · by_cases hex : ∃ b, b0 + 1 ≤ b ∧ b < 8 ∧ supV.get b = p
                    · simp [hpe, hex, (hiff_b p hpe).mp hex]
                    · simp [hpe, hex, mt (hiff_b p hpe).mpr hex]
                · intro q _; dsimp only [fS4O2']; by_cases hpe : p = supV.get b0
                  · subst hpe; simp [hno_b0, show ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = supV.get b0 from ⟨b0, Nat.le_refl b0, hb0_lt, rfl⟩]
                  · by_cases hex : ∃ b, b0 + 1 ≤ b ∧ b < 8 ∧ supV.get b = p
                    · simp [hpe, hex, (hiff_b p hpe).mp hex]
                    · simp [hpe, hex, mt (hiff_b p hpe).mpr hex]
                · intro r0 _; dsimp only [fS4']; by_cases hpe : p = supV.get b0
                  · subst hpe; simp [hno_b0, show ∃ b, b0 ≤ b ∧ b < 8 ∧ supV.get b = supV.get b0 from ⟨b0, Nat.le_refl b0, hb0_lt, rfl⟩]
                  · by_cases hex : ∃ b, b0 + 1 ≤ b ∧ b < 8 ∧ supV.get b = p
                    · simp [hpe, hex, (hiff_b p hpe).mp hex]
                    · simp [hpe, hex, mt (hiff_b p hpe).mpr hex]
            -- Helpers for `addOutersDiagM0Qab` and `addOutersPairM0Qab`:
            have houtDiag : ∀ (l : List (Nat × Nat)) (B0 : Nat) (m0 qab : Vec16 SWAR16) (fM fQ : Nat → Nat → Int),
                (∀ p d, (p, d) ∈ l → p < 16 ∧ supL.contains p = false ∧ d < 8 ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d) →
                (∀ i, i < 16 → SWAR16Repr B0 (m0.get i) (fM i)) →
                (∀ i, i < 16 → SWAR16Repr B0 (qab.get i) (fQ i)) →
                let res := addOutersDiagM0Qab f12Lo.e0.e0 l m0 qab
                (∀ i, i < 16 → SWAR16Repr (B0 + l.length * (4 * 51200000000)) (res.1.get i)
                  (fun j => fM i j + l.foldl (fun acc (pOut, _) => acc + if i = pOut ∧ j = pOut then 4 * R12MomOut w12_0m pOut 0 else 0) 0)) ∧
                (∀ i, i < 16 → SWAR16Repr (B0 + l.length * (4 * 51200000000)) (res.2.get i)
                  (fun j => fQ i j + l.foldl (fun acc (pOut, _) => acc + if i = pOut ∧ j = pOut then 4 * R12MomOut w12_2p pOut 0 else 0) 0)) := by
              intro l; induction l with
              | nil =>
                intro B0 m0 qab fM fQ _ hm hq; unfold addOutersDiagM0Qab
                exact ⟨fun i hi => SWAR16Repr_mono (by simp) (SWAR16Repr_congr (fun j _ => by simp) (hm i hi)),
                       fun i hi => SWAR16Repr_mono (by simp) (SWAR16Repr_congr (fun j _ => by simp) (hq i hi))⟩
              | cons hdL tl ih =>
                intro B0 m0 qab fM fQ hmemL hm hq
                rcases hdL with ⟨pOut, dlt⟩
                have hhd := hmemL pOut dlt (List.mem_cons_self ..)
                have hd0_eq : f12Lo.e0.e0 = evalMat128R12 f12Lo f12Hi 0 := rfl
                have hv0 := hdot12Out w12_0m (fun r hr => (w12_bounds r hr).1) pOut dlt 0 (by omega) hhd.2.2.2
                have hv2 := hdot12Out w12_2p (fun r hr => (w12_bounds r hr).2.2.2.2.2) pOut dlt 0 (by omega) hhd.2.2.2
                rw [← hd0_eq, ← hw12d_eq.1 dlt hhd.2.2.1] at hv0
                rw [← hd0_eq, ← hw12d_eq.2.2.2.2 dlt hhd.2.2.1] at hv2
                have hshM : sh56 pOut = sumNat 16 (fun r => (if r == pOut then 1 else 0) * sh56_1 ^ r) := by
                  rw [sh56_eq pOut hhd.1,
                      sumNat_congr (g := fun r => if r = pOut then sh56_1 ^ pOut else 0) (fun r _ => by
                        by_cases h : r = pOut
                        · subst h; simp
                        · simp [h]),
                      sumNat_single 16 pOut (sh56_1 ^ pOut) hhd.1]
                let fM1 (i j : Nat) : Int := fM i j + if i = pOut ∧ j = pOut then 4 * R12MomOut w12_0m pOut 0 else 0
                let fQ1 (i j : Nat) : Int := fQ i j + if i = pOut ∧ j = pOut then 4 * R12MomOut w12_2p pOut 0 else 0
                let m0Next := m0.modify pOut (fun row => swar16AddMaskP2 row (sh56 pOut) 4 (dotKronCancel f12Lo.e0.e0 (w12d_0mP.get dlt)))
                let qabNext := qab.modify pOut (fun row => swar16AddMaskP2 row (sh56 pOut) 4 (dotKronCancel f12Lo.e0.e0 (w12d_2pP.get dlt)))
                unfold addOutersDiagM0Qab
                rcases ih (B0 + 4 * 51200000000) m0Next qabNext fM1 fQ1 (fun p d h => hmemL p d (List.mem_cons_of_mem _ h))
                  (fun i hi => by
                    dsimp only [m0Next]
                    rw [vec16_get_modify _ pOut i _ hhd.1 hi]
                    by_cases hip : i = pOut
                    · subst hip; rw [if_pos rfl]; unfold swar16AddMaskP2
                      have hstep := SWAR16Repr_addScaledMask (dB := 4 * 51200000000) (scale := 4) (hm i hi)
                        (Nat.mul_le_mul_left 4 hv0.1) (Nat.mul_le_mul_left 4 hv0.2.1) hv0.2.2 hshM
                      exact SWAR16Repr_congr (fun j _ => by dsimp [fM1]; by_cases hjp : j = i <;> simp [hjp]) hstep
                    · rw [if_neg hip]; exact SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun j _ => by dsimp [fM1]; simp [hip]) (hm i hi)))
                  (fun i hi => by
                    dsimp only [qabNext]
                    rw [vec16_get_modify _ pOut i _ hhd.1 hi]
                    by_cases hip : i = pOut
                    · subst hip; rw [if_pos rfl]; unfold swar16AddMaskP2
                      have hstep := SWAR16Repr_addScaledMask (dB := 4 * 51200000000) (scale := 4) (hq i hi)
                        (Nat.mul_le_mul_left 4 hv2.1) (Nat.mul_le_mul_left 4 hv2.2.1) hv2.2.2 hshM
                      exact SWAR16Repr_congr (fun j _ => by dsimp [fQ1]; by_cases hjp : j = i <;> simp [hjp]) hstep
                    · rw [if_neg hip]; exact SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun j _ => by dsimp [fQ1]; simp [hip]) (hq i hi)))
                  with ⟨hmO, hqO⟩
                refine ⟨fun i hi => SWAR16Repr_mono (by simp only [List.length_cons, Nat.succ_mul]; omega) (SWAR16Repr_congr ?_ (hmO i hi)),
                        fun i hi => SWAR16Repr_mono (by simp only [List.length_cons, Nat.succ_mul]; omega) (SWAR16Repr_congr ?_ (hqO i hi))⟩
                · intro j _; dsimp [fM1]; simp only [List.foldl_cons, Int.zero_add]
                  rw [foldl_add_int_shift tl _ (if i = pOut ∧ j = pOut then 4 * R12MomOut w12_0m pOut 0 else 0)]; omega
                · intro j _; dsimp [fQ1]; simp only [List.foldl_cons, Int.zero_add]
                  rw [foldl_add_int_shift tl _ (if i = pOut ∧ j = pOut then 4 * R12MomOut w12_2p pOut 0 else 0)]; omega
            have houtPair : ∀ (a : Nat) (ha : a < 8) (l : List (Nat × Nat)) (B0 : Nat) (m0 qab : Vec16 SWAR16) (fM fQ : Nat → Nat → Int),
                (∀ p d, (p, d) ∈ l → p < 16 ∧ supL.contains p = false ∧ d < 8 ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d) →
                (∀ i, i < 16 → SWAR16Repr B0 (m0.get i) (fM i)) →
                (∀ i, i < 16 → SWAR16Repr B0 (qab.get i) (fQ i)) →
                let res := addOutersPairM0Qab (supV.get a) (evalMat128R12 f12Lo f12Hi (bit8 a)) l m0 qab
                (∀ i, i < 16 → SWAR16Repr (B0 + l.length * (2 * 51200000000)) (res.1.get i)
                  (fun j => fM i j + l.foldl (fun acc (pOut, _) => acc +
                    if (i, j) = sort2 (supV.get a) pOut then 2 * R12MomOut w12_0m pOut (bit8 a) else 0) 0)) ∧
                (∀ i, i < 16 → SWAR16Repr (B0 + l.length * (2 * 51200000000)) (res.2.get i)
                  (fun j => fQ i j + l.foldl (fun acc (pOut, _) => acc +
                    if (i, j) = sort2 (supV.get a) pOut then 2 * R12MomOut w12_2p pOut (bit8 a) else 0) 0)) := by
              intro a ha l; induction l with
              | nil =>
                intro B0 m0 qab fM fQ _ hm hq; unfold addOutersPairM0Qab
                exact ⟨fun i hi => SWAR16Repr_mono (by simp) (SWAR16Repr_congr (fun j _ => by simp) (hm i hi)),
                       fun i hi => SWAR16Repr_mono (by simp) (SWAR16Repr_congr (fun j _ => by simp) (hq i hi))⟩
              | cons hdL tl ih =>
                intro B0 m0 qab fM fQ hmemL hm hq
                rcases hdL with ⟨pOut, dlt⟩
                have hhd := hmemL pOut dlt (List.mem_cons_self ..)
                have hbit8_lt : bit8 a < 256 := (maskProd_bit8 a (r8Sign 0) ha (fun u _ => r8Sign_pm1 0 u)).1
                have hv0 := hdot12Out w12_0m (fun r hr => (w12_bounds r hr).1) pOut dlt (bit8 a) hbit8_lt hhd.2.2.2
                have hv2 := hdot12Out w12_2p (fun r hr => (w12_bounds r hr).2.2.2.2.2) pOut dlt (bit8 a) hbit8_lt hhd.2.2.2
                rw [← hw12d_eq.1 dlt hhd.2.2.1] at hv0
                rw [← hw12d_eq.2.2.2.2 dlt hhd.2.2.1] at hv2
                have hs2 := sort2_bounds (hsupV_lt a ha) hhd.1
                rcases hs2_eq : sort2 (supV.get a) pOut with ⟨lo, hi⟩
                rw [hs2_eq] at hs2; dsimp only at hs2
                have hshM : sh56 hi = sumNat 16 (fun r => (if r == hi then 1 else 0) * sh56_1 ^ r) := by
                  rw [sh56_eq hi hs2.2.1,
                      sumNat_congr (g := fun r => if r = hi then sh56_1 ^ hi else 0) (fun r _ => by
                        by_cases h : r = hi
                        · subst h; simp
                        · simp [h]),
                      sumNat_single 16 hi (sh56_1 ^ hi) hs2.2.1]
                let fM1 (i j : Nat) : Int := fM i j + if (i, j) = (lo, hi) then 2 * R12MomOut w12_0m pOut (bit8 a) else 0
                let fQ1 (i j : Nat) : Int := fQ i j + if (i, j) = (lo, hi) then 2 * R12MomOut w12_2p pOut (bit8 a) else 0
                let m0Next := m0.modify lo (fun row => swar16AddMaskP2 row (sh56 hi) 2 (dotKronCancel (evalMat128R12 f12Lo f12Hi (bit8 a)) (w12d_0mP.get dlt)))
                let qabNext := qab.modify lo (fun row => swar16AddMaskP2 row (sh56 hi) 2 (dotKronCancel (evalMat128R12 f12Lo f12Hi (bit8 a)) (w12d_2pP.get dlt)))
                unfold addOutersPairM0Qab; dsimp only; rw [hs2_eq]; dsimp only
                rcases ih (B0 + 2 * 51200000000) m0Next qabNext fM1 fQ1 (fun p d h => hmemL p d (List.mem_cons_of_mem _ h))
                  (fun i hi' => by
                    dsimp only [m0Next]
                    rw [vec16_get_modify _ lo i _ hs2.1 hi']
                    by_cases hil : i = lo
                    · subst hil; rw [if_pos rfl]; unfold swar16AddMaskP2
                      have hstep := SWAR16Repr_addScaledMask (dB := 2 * 51200000000) (scale := 2) (hm i hi')
                        (Nat.mul_le_mul_left 2 hv0.1) (Nat.mul_le_mul_left 2 hv0.2.1) hv0.2.2 hshM
                      exact SWAR16Repr_congr (fun j _ => by dsimp [fM1]; by_cases hjh : j = hi <;> simp [hjh]) hstep
                    · rw [if_neg hil]; exact SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun j _ => by dsimp [fM1]; simp [hil]) (hm i hi')))
                  (fun i hi' => by
                    dsimp only [qabNext]
                    rw [vec16_get_modify _ lo i _ hs2.1 hi']
                    by_cases hil : i = lo
                    · subst hil; rw [if_pos rfl]; unfold swar16AddMaskP2
                      have hstep := SWAR16Repr_addScaledMask (dB := 2 * 51200000000) (scale := 2) (hq i hi')
                        (Nat.mul_le_mul_left 2 hv2.1) (Nat.mul_le_mul_left 2 hv2.2.1) hv2.2.2 hshM
                      exact SWAR16Repr_congr (fun j _ => by dsimp [fQ1]; by_cases hjh : j = hi <;> simp [hjh]) hstep
                    · rw [if_neg hil]; exact SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun j _ => by dsimp [fQ1]; simp [hil]) (hq i hi')))
                  with ⟨hmO, hqO⟩
                refine ⟨fun i hi' => SWAR16Repr_mono (by simp only [List.length_cons, Nat.succ_mul]; omega) (SWAR16Repr_congr ?_ (hmO i hi')),
                        fun i hi' => SWAR16Repr_mono (by simp only [List.length_cons, Nat.succ_mul]; omega) (SWAR16Repr_congr ?_ (hqO i hi'))⟩
                · intro j _; dsimp [fM1]; simp only [List.foldl_cons, Int.zero_add, hs2_eq]
                  rw [foldl_add_int_shift tl _ (if (i, j) = (lo, hi) then 2 * R12MomOut w12_0m pOut (bit8 a) else 0)]; omega
                · intro j _; dsimp [fQ1]; simp only [List.foldl_cons, Int.zero_add, hs2_eq]
                  rw [foldl_add_int_shift tl _ (if (i, j) = (lo, hi) then 2 * R12MomOut w12_2p pOut (bit8 a) else 0)]; omega
            -- Now prove the `buildSupLoopA` invariant and close `BaseAccRepr`!
            rcases hst with ⟨hm0Sh, hgSh, hm0, hqab, ⟨g3T, g3O2, g3O3, hg3T, hg3O2, hg3O3, hg3Ev⟩,
              ⟨s4T, s4O2, s4O3, s4O4, hs4T, hs4O2, hs4O3, hs4O4, hs4Ev⟩⟩
            -- Build `st0` representation before `buildSupLoopA`:
            have hr12_lt : ∀ idx, idx < 128 → r12InOf idx < 8 := by
              intro idx hidx; by_cases h64 : idx < 64
              · rcases hm12L_sp idx h64 with ⟨r0, hr0, hphI, _⟩; dsimp [r12InOf, r12LoOf]; rw [if_pos h64, hphI]; exact hr0
              · rcases hm12H_sp (idx - 64) (by omega) with ⟨r0, hr0, hphI, _⟩; dsimp [r12InOf, r12HiOf]; rw [if_neg h64, hphI]; exact hr0
            let d0_8 := f8.e0.e0
            let d0_12 := f12Lo.e0.e0
            let m0p := addP2 (dotKronCancel d0_8 w8_0pP) (dotKronCancel d0_12 w12s_0pP)
            have hm0Sh0 : st.m0Sh + Int.ofNat m0p.p - Int.ofNat m0p.n =
                shellM0Sh (R8L ++ supR8Vecs supL) cI8HiNum envR8Max k0Num32 +
                shellM0Sh (R12L ++ supR12Vecs supL) cI12HiNum envR12Max k0Num32 := by
              have h8 := hdot8 w8_0p (fun r hr => (w8_bounds r hr).2.2.2.1) 0 (by omega)
              have h12 := hdot12All w12_0p (fun r hr => (w12_bounds r hr).2.2.2.1) 0 (by omega)
              have hd8 : d0_8 = evalMat64R8 f8 0 := rfl
              have hd12 : d0_12 = evalMat128R12 f12Lo f12Hi 0 := rfl
              unfold shellM0Sh; rw [foldl_add_int_append, foldl_add_int_append]
              dsimp only [m0p, addP2]; rw [hd8, hd12, ofNat_add_eq, ofNat_add_eq]
              dsimp only [w8_0pP, w12s_0pP] at h8 h12 ⊢
              unfold shellM0Sh at hm0Sh hm0Sh_eq; omega
            have hgSh0 : SWAR16Repr (B + 8 * 2 * 51200000000) (addActiveDltsP2 d0_12 2 w12d_1pP activeDlts st.gSh)
                (fun p => shellGSh R8L cI8HiNum envR8Max k0Num32 p + shellGSh R12L cI12HiNum envR12Max k0Num32 p +
                  if !supL.contains p then shellGSh (supR8Vecs supL) cI8HiNum envR8Max k0Num32 p + shellGSh (supR12Vecs supL) cI12HiNum envR12Max k0Num32 p else 0) := by
              rw [show d0_12 = evalMat128R12 f12Lo f12Hi 0 from rfl, show activeDlts = collectActiveDlts outerMask 8 [] from rfl]
              have h := addActiveDltsP2_spec (scale := 2) (by omega) (hf12_sp 0 (by omega))
                (fun r hr => (w12_bounds r hr).2.2.2.2.1) hw12d_eq.2.2.2.1 hout_msk hgSh
              refine SWAR16Repr_congr ?_ h; intro p hp; refine int_add_congr rfl ?_
              cases hco : supL.contains p
              · rcases hout_ph p hp hco with ⟨dlt, _, hphO⟩
                simp only [↓reduceIte, hphO, Bool.not_false]
                rw [hcollapse 128 _ r12InOf _ hr12_lt, hgSh_out p hp hco]
                dsimp [R12MomOut, dltOf]; rw [hphO]
              · simp
            have hg3O3_0 : SWAR16Repr (B + 250000000000000) (addActiveDltsP2 d0_12 8 w12d_1mP activeDlts st.g3Out3)
                (fun p => g3O3 p + if !supL.contains p then G3Val p p p else 0) := by
              rw [show d0_12 = evalMat128R12 f12Lo f12Hi 0 from rfl, show activeDlts = collectActiveDlts outerMask 8 [] from rfl]
              have h := addActiveDltsP2_spec (scale := 8) (by omega) (hf12_sp 0 (by omega))
                (fun r hr => (w12_bounds r hr).2.1) hw12d_eq.2.1 hout_msk hg3O3
              refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h); intro p hp; refine int_add_congr rfl ?_
              cases hco : supL.contains p
              · rcases hout_ph p hp hco with ⟨dlt, _, hphO⟩
                simp only [↓reduceIte, hphO, Bool.not_false]
                rw [hcollapse 128 _ r12InOf _ hr12_lt, hG3_ooo p hp hco]
                dsimp [R12MomOut, dltOf]; rw [hphO]
              · simp
            have hs4O4_0 : SWAR16Repr (B + 250000000000000) (addActiveDltsP2 d0_12 16 w12d_2mP activeDlts st.s4Out4)
                (fun p => s4O4 p + if !supL.contains p then S4Val p p p p else 0) := by
              rw [show d0_12 = evalMat128R12 f12Lo f12Hi 0 from rfl, show activeDlts = collectActiveDlts outerMask 8 [] from rfl]
              have h := addActiveDltsP2_spec (scale := 16) (by omega) (hf12_sp 0 (by omega))
                (fun r hr => (w12_bounds r hr).2.2.1) hw12d_eq.2.2.1 hout_msk hs4O4
              refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h); intro p hp; refine int_add_congr rfl ?_
              cases hco : supL.contains p
              · rcases hout_ph p hp hco with ⟨dlt, _, hphO⟩
                simp only [↓reduceIte, hphO, Bool.not_false]
                rw [hcollapse 128 _ r12InOf _ hr12_lt, hS4_oooo p hp hco]
                dsimp [R12MomOut, dltOf]; rw [hphO]
              · simp
            rcases houtDiag outerDlts B st.m0 st.qab _ _ hout_mem hm0 hqab with ⟨hm0_diag, hqab_diag⟩
            have hm0_0 : ∀ i, i < 16 → SWAR16Repr (B + 4000000000000) ((addOutersDiagM0Qab d0_12 outerDlts st.m0 st.qab).1.get i)
                (fun j => (if i ≤ j then shellM0 R8L cvv8LoNum envR8Min k0Num32 i j + shellM0 R12L cvv12LoNum envR12Min k0Num32 i j else 0) +
                  if i ≤ j ∧ supL.contains i = false ∧ supL.contains j = false then
                    shellM0 (supR8Vecs supL) cvv8LoNum envR8Min k0Num32 i j + shellM0 (supR12Vecs supL) cvv12LoNum envR12Min k0Num32 i j
                  else 0) := by
              intro i hi
              rw [show d0_12 = f12Lo.e0.e0 from rfl]
              refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hm0_diag i hi)); intro j hj; refine int_add_congr rfl ?_
              have hf := hout_fld (fun pOut _ => if i = pOut ∧ j = pOut then 4 * R12MomOut w12_0m pOut 0 else 0)
              rw [hf]
              by_cases hco : i ≤ j ∧ supL.contains i = false ∧ supL.contains j = false
              · rw [if_pos hco]
                have h2o := h2_out cvv8LoNum cvv12LoNum envR8Min envR12Min w12_0m QuadEnv.d0 QuadEnv.d0
                  (fun r => (w12_get_eq r).1) i j hi hj hco.2.1 hco.2.2
                unfold shellM0; rw [h2o]
                by_cases hij : i = j
                · subst hij; rw [if_pos rfl]
                  rw [sumInt_congr (g := fun p => if supL.contains p = false then if p = i then 4 * R12MomOut w12_0m p 0 else 0 else 0) (fun p hp => by
                    cases hc : supL.contains p
                    · rcases hout_ph p hp hc with ⟨dlt, _, hphO⟩
                      simp only [↓reduceIte, hphO]; by_cases hpi : p = i
                      · subst hpi; simp
                      · simp [show i ≠ p by omega, hpi]
                    · simp)]
                  rw [hR12_pick i hi hco.2.1 (fun q => 4 * R12MomOut w12_0m q 0)]
                · rw [if_neg hij]
                  rw [sumInt_congr (g := fun _ => (0 : Int)) (fun p _ => by
                    cases hc : supL.contains p
                    · simp only [↓reduceIte]
                      cases phaseIdx8Nat (2 * k0Num32.getNat p)
                      · rfl
                      · by_cases h1 : i = p ∧ j = p
                        · omega
                        · rw [if_neg h1]
                    · simp), sumInt_zero]
              · rw [if_neg hco]
                rw [sumInt_congr (g := fun _ => (0 : Int)) (fun p _ => by
                  cases hc : supL.contains p
                  · simp only [↓reduceIte]
                    cases phaseIdx8Nat (2 * k0Num32.getNat p)
                    · rfl
                    · by_cases h1 : i = p ∧ j = p
                      · exfalso; rcases h1 with ⟨rfl, rfl⟩; exact hco ⟨Nat.le_refl _, hc, hc⟩
                      · rw [if_neg h1]
                  · simp), sumInt_zero]
            have hqab_0 : ∀ i, i < 16 → SWAR16Repr (B + 4000000000000) ((addOutersDiagM0Qab d0_12 outerDlts st.m0 st.qab).2.get i)
                (fun j => (if i ≤ j then shellQab R8L cI8HiNum envR8Max k0Num32 i j + shellQab R12L cI12HiNum envR12Max k0Num32 i j else 0) +
                  if i ≤ j ∧ supL.contains i = false ∧ supL.contains j = false then
                    shellQab (supR8Vecs supL) cI8HiNum envR8Max k0Num32 i j + shellQab (supR12Vecs supL) cI12HiNum envR12Max k0Num32 i j
                  else 0) := by
              intro i hi
              rw [show d0_12 = f12Lo.e0.e0 from rfl]
              refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hqab_diag i hi)); intro j hj; refine int_add_congr rfl ?_
              have hf := hout_fld (fun pOut _ => if i = pOut ∧ j = pOut then 4 * R12MomOut w12_2p pOut 0 else 0)
              rw [hf]
              by_cases hco : i ≤ j ∧ supL.contains i = false ∧ supL.contains j = false
              · rw [if_pos hco]
                have h2o := h2_out cI8HiNum cI12HiNum envR8Max envR12Max w12_2p QuadEnv.d2 QuadEnv.d2
                  (fun r => (w12_get_eq r).2.2.2.2.2) i j hi hj hco.2.1 hco.2.2
                unfold shellQab; rw [h2o]
                by_cases hij : i = j
                · subst hij; rw [if_pos rfl]
                  rw [sumInt_congr (g := fun p => if supL.contains p = false then if p = i then 4 * R12MomOut w12_2p p 0 else 0 else 0) (fun p hp => by
                    cases hc : supL.contains p
                    · rcases hout_ph p hp hc with ⟨dlt, _, hphO⟩
                      simp only [↓reduceIte, hphO]; by_cases hpi : p = i
                      · subst hpi; simp
                      · simp [show i ≠ p by omega, hpi]
                    · simp)]
                  rw [hR12_pick i hi hco.2.1 (fun q => 4 * R12MomOut w12_2p q 0)]
                · rw [if_neg hij]
                  rw [sumInt_congr (g := fun _ => (0 : Int)) (fun p _ => by
                    cases hc : supL.contains p
                    · simp only [↓reduceIte]
                      cases phaseIdx8Nat (2 * k0Num32.getNat p)
                      · rfl
                      · by_cases h1 : i = p ∧ j = p
                        · omega
                        · rw [if_neg h1]
                    · simp), sumInt_zero]
              · rw [if_neg hco]
                rw [sumInt_congr (g := fun _ => (0 : Int)) (fun p _ => by
                  cases hc : supL.contains p
                  · simp only [↓reduceIte]
                    cases phaseIdx8Nat (2 * k0Num32.getNat p)
                    · rfl
                    · by_cases h1 : i = p ∧ j = p
                      · exfalso; rcases h1 with ⟨rfl, rfl⟩; exact hco ⟨Nat.le_refl _, hc, hc⟩
                      · rw [if_neg h1]
                  · simp), sumInt_zero]
            -- Loop `buildSupLoopA` invariant over `rem` (`a0 + rem = 8`):
            have hloopA : ∀ (rem a0 : Nat) (ha0 : a0 + rem = 8) (BgS BM : Nat) (cur : BaseAcc)
                (fgS : Nat → Int) (fM fQ : Nat → Nat → Int)
                (fg3T : Nat → Nat → Nat → Int) (fg3O2 : Nat → Nat → Int)
                (fs4T : Nat → Nat → Nat → Nat → Int) (fs4O2 : Nat → Nat → Nat → Int) (fs4O3 : Nat → Nat → Int),
                SWAR16Repr BgS cur.gSh fgS →
                (∀ i, i < 16 → SWAR16Repr (if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i then BM else BM + 168000000000000) (cur.m0.get i) (fM i)) →
                (∀ i, i < 16 → SWAR16Repr (if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i then BM else BM + 168000000000000) (cur.qab.get i) (fQ i)) →
                (∀ p q, p < 16 → q < 16 → SWAR16Repr (if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p then B else B + 170000000000000) ((cur.g3Tri.get p).get q) (fg3T p q)) →
                (∀ p, p < 16 → SWAR16Repr (if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p then B else B + 170000000000000) (cur.g3Out2.get p) (fg3O2 p)) →
                (∀ p q r, p < 16 → q < 16 → r < 16 → SWAR16Repr (if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p then B else B + 170000000000000) (((cur.s4Tri.get p).get q).get r) (fs4T p q r)) →
                (∀ p q, p < 16 → q < 16 → SWAR16Repr (if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p then B else B + 170000000000000) ((cur.s4Out2.get p).get q) (fs4O2 p q)) →
                (∀ p, p < 16 → SWAR16Repr (if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p then B else B + 170000000000000) (cur.s4Out3.get p) (fs4O3 p)) →
                let res := buildSupLoopA supV f8 f12Lo f12Hi w12s_1pP w12s_0mP w12s_2pP
                  h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi activeDlts outerDlts rem a0 cur
                res.m0Sh = cur.m0Sh ∧ res.g3Out3 = cur.g3Out3 ∧ res.s4Out4 = cur.s4Out4 ∧
                SWAR16Repr (BgS + rem * 21000000000000) res.gSh
                  (fun p => fgS p + if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p then
                    shellGSh (supR8Vecs supL) cI8HiNum envR8Max k0Num32 p + shellGSh (supR12Vecs supL) cI12HiNum envR12Max k0Num32 p else 0) ∧
                (∀ i, i < 16 → SWAR16Repr (BM + rem * 2000000000000 + 168000000000000) (res.m0.get i)
                  (fun j => fM i j +
                    if i ≤ j ∧ ((∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                                (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                                (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false)) then
                      shellM0 (supR8Vecs supL) cvv8LoNum envR8Min k0Num32 i j + shellM0 (supR12Vecs supL) cvv12LoNum envR12Min k0Num32 i j
                    else 0)) ∧
                (∀ i, i < 16 → SWAR16Repr (BM + rem * 2000000000000 + 168000000000000) (res.qab.get i)
                  (fun j => fQ i j +
                    if i ≤ j ∧ ((∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                                (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                                (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false)) then
                      shellQab (supR8Vecs supL) cI8HiNum envR8Max k0Num32 i j + shellQab (supR12Vecs supL) cI12HiNum envR12Max k0Num32 i j
                    else 0)) ∧
                (∀ p q, p < 16 → q < 16 → SWAR16Repr (B + 170000000000000) ((res.g3Tri.get p).get q)
                  (fun r => fg3T p q r + if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p then
                    if decide (p ≤ q) && supL.contains q && (decide (q ≤ r) && supL.contains r || !supL.contains r) then G3Val p q r else 0 else 0)) ∧
                (∀ p, p < 16 → SWAR16Repr (B + 170000000000000) (res.g3Out2.get p)
                  (fun r => fg3O2 p r + if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p then
                    if !supL.contains r then G3Val p r r else 0 else 0)) ∧
                (∀ p q r, p < 16 → q < 16 → r < 16 → SWAR16Repr (B + 170000000000000) (((res.s4Tri.get p).get q).get r)
                  (fun s => fs4T p q r s + if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p then
                    if decide (p ≤ q) && decide (q ≤ r) && supL.contains q && supL.contains r && (decide (r ≤ s) && supL.contains s || !supL.contains s) then S4Val p q r s else 0 else 0)) ∧
                (∀ p q, p < 16 → q < 16 → SWAR16Repr (B + 170000000000000) ((res.s4Out2.get p).get q)
                  (fun s => fs4O2 p q s + if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p then
                    if decide (p ≤ q) && supL.contains q && !supL.contains s then S4Val p q s s else 0 else 0)) ∧
                (∀ p, p < 16 → SWAR16Repr (B + 170000000000000) (res.s4Out3.get p)
                  (fun s => fs4O3 p s + if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p then
                    if !supL.contains s then S4Val p s s s else 0 else 0)) := by
              intro rem; induction rem with
              | zero =>
                intro a0 ha0 BgS BM cur fgS fM fQ fg3T fg3O2 fs4T fs4O2 fs4O3 hgS hm hq hg3T' hg3O2' hs4T' hs4O2' hs4O3'
                unfold buildSupLoopA
                have hno : ∀ p, ¬ ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p := fun p ⟨a, h1, h2, _⟩ => by omega
                have hno3 : ∀ i j, ¬ (i ≤ j ∧ ((∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                    (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                    (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false))) := by
                  intro i j ⟨_, h⟩; rcases h with ⟨a, h1, h2, _⟩ | ⟨a, h1, h2, _⟩ | ⟨a, h1, h2, _⟩ <;> omega
                refine ⟨rfl, rfl, rfl,
                  SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun p _ => by simp [hno p]) hgS),
                  fun i hi => by have h := hm i hi; rw [if_neg (hno i)] at h; exact SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun j _ => by rw [if_neg (hno3 i j), Int.add_zero]) h),
                  fun i hi => by have h := hq i hi; rw [if_neg (hno i)] at h; exact SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun j _ => by rw [if_neg (hno3 i j), Int.add_zero]) h),
                  fun p q hp hq => by have h := hg3T' p q hp hq; rw [if_neg (hno p)] at h; exact SWAR16Repr_congr (fun r _ => by simp [hno p]) h,
                  fun p hp => by have h := hg3O2' p hp; rw [if_neg (hno p)] at h; exact SWAR16Repr_congr (fun r _ => by simp [hno p]) h,
                  fun p q r hp hq hr => by have h := hs4T' p q r hp hq hr; rw [if_neg (hno p)] at h; exact SWAR16Repr_congr (fun s _ => by simp [hno p]) h,
                  fun p q hp hq => by have h := hs4O2' p q hp hq; rw [if_neg (hno p)] at h; exact SWAR16Repr_congr (fun s _ => by simp [hno p]) h,
                  fun p hp => by have h := hs4O3' p hp; rw [if_neg (hno p)] at h; exact SWAR16Repr_congr (fun s _ => by simp [hno p]) h⟩
              | succ r ih =>
                intro a0 ha0 BgS BM cur fgS fM fQ fg3T fg3O2 fs4T fs4O2 fs4O3 hgS hm hq hg3T' hg3O2' hs4T' hs4O2' hs4O3'
                have ha0_lt : a0 < 8 := by omega
                have hsa_lt : supV.get a0 < 16 := hsupV_lt a0 ha0_lt
                have hbit8_lt : bit8 a0 < 256 := (maskProd_bit8 a0 (r8Sign 0) ha0_lt (fun u _ => r8Sign_pm1 0 u)).1
                -- 1. `gSh` step:
                have hg8 := hdot8 w8_1p (fun r hr => (w8_bounds r hr).2.2.2.2.1) (bit8 a0) hbit8_lt
                have hg12 := hdot12All w12_1p (fun r hr => (w12_bounds r hr).2.2.2.2.1) (bit8 a0) hbit8_lt
                have hgShStep : SWAR16Repr (BgS + 21000000000000)
                    (swar16AddP2 cur.gSh (supV.get a0) (addP2 (dotKronCancel (evalMat64R8 f8 (bit8 a0)) w8_1pP)
                      (dotKronCancel (evalMat128R12 f12Lo f12Hi (bit8 a0)) w12s_1pP)))
                    (fun p => fgS p + if p = supV.get a0 then
                      shellGSh (supR8Vecs supL) cI8HiNum envR8Max k0Num32 (supV.get a0) +
                      shellGSh (supR12Vecs supL) cI12HiNum envR12Max k0Num32 (supV.get a0) else 0) := by
                  unfold swar16AddP2 addP2; dsimp only
                  exact SWAR16Repr_addSinglePN (dB := 21000000000000) hgS hsa_lt
                    (by dsimp [w8_1pP, w12s_1pP] at *; omega) (by dsimp [w8_1pP, w12s_1pP] at *; omega)
                    (by rw [ofNat_add_eq, ofNat_add_eq, hgSh_in a0 ha0_lt]; dsimp [w8_1pP, w12s_1pP] at hg8 hg12 ⊢; omega)
                -- 2. `g3Out2` and `s4Out3` at `sa`:
                have hg3O2_sa := hg3O2' (supV.get a0) hsa_lt
                rw [if_pos ⟨a0, Nat.le_refl a0, ha0_lt, rfl⟩] at hg3O2_sa
                have hg3O2_done : SWAR16Repr (B + 170000000000000)
                    (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (bit8 a0)) 4 w12d_1mP activeDlts (cur.g3Out2.get (supV.get a0)))
                    (fun s => fg3O2 (supV.get a0) s + if !supL.contains s then G3Val (supV.get a0) s s else 0) := by
                  rw [show activeDlts = collectActiveDlts outerMask 8 [] from rfl]
                  have h := addActiveDltsP2_spec (scale := 4) (by omega) (hf12_sp (bit8 a0) hbit8_lt)
                    (fun r hr => (w12_bounds r hr).2.1) hw12d_eq.2.1 hout_msk hg3O2_sa
                  refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h); intro s hs; refine int_add_congr rfl ?_
                  cases hco : supL.contains s
                  · rcases hout_ph s hs hco with ⟨dlt, _, hphO⟩
                    simp only [↓reduceIte, hphO, Bool.not_false]
                    rw [hcollapse 128 _ r12InOf _ hr12_lt, hG3_ioo a0 s ha0_lt hs hco]
                    dsimp [R12MomOut, dltOf]; rw [hphO]
                  · simp
                have hs4O3_sa := hs4O3' (supV.get a0) hsa_lt
                rw [if_pos ⟨a0, Nat.le_refl a0, ha0_lt, rfl⟩] at hs4O3_sa
                have hs4O3_done : SWAR16Repr (B + 170000000000000)
                    (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (bit8 a0)) 8 w12d_2mP activeDlts (cur.s4Out3.get (supV.get a0)))
                    (fun s => fs4O3 (supV.get a0) s + if !supL.contains s then S4Val (supV.get a0) s s s else 0) := by
                  rw [show activeDlts = collectActiveDlts outerMask 8 [] from rfl]
                  have h := addActiveDltsP2_spec (scale := 8) (by omega) (hf12_sp (bit8 a0) hbit8_lt)
                    (fun r hr => (w12_bounds r hr).2.2.1) hw12d_eq.2.2.1 hout_msk hs4O3_sa
                  refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h); intro s hs; refine int_add_congr rfl ?_
                  cases hco : supL.contains s
                  · rcases hout_ph s hs hco with ⟨dlt, _, hphO⟩
                    simp only [↓reduceIte, hphO, Bool.not_false]
                    rw [hcollapse 128 _ r12InOf _ hr12_lt, hS4_iooo a0 s ha0_lt hs hco]
                    dsimp [R12MomOut, dltOf]; rw [hphO]
                  · simp
                -- 3. `addOutersPairM0Qab` on `m0` and `qab`:
                have hm_u : ∀ i, i < 16 → SWAR16Repr (BM + 168000000000000) (cur.m0.get i) (fM i) := fun i hi => by
                  have h := hm i hi
                  split at h
                  · exact SWAR16Repr_mono (by omega) h
                  · exact h
                have hq_u : ∀ i, i < 16 → SWAR16Repr (BM + 168000000000000) (cur.qab.get i) (fQ i) := fun i hi => by
                  have h := hq i hi
                  split at h
                  · exact SWAR16Repr_mono (by omega) h
                  · exact h
                -- Track exact bound for indices `a0 ≤ a`: they start at `BM`, so after `addOutersPairM0Qab` they are `≤ BM + 2e12`!
                have hm_sa_bound : ∀ (l : List (Nat × Nat)) (B0 : Nat) (m0 qab : Vec16 SWAR16) (fM' fQ' : Nat → Nat → Int),
                    (∀ p d, (p, d) ∈ l → p < 16 ∧ supL.contains p = false ∧ d < 8 ∧ phaseIdx8Nat (2 * k0Num32.getNat p) = some d) →
                    (∀ i, i < 16 → SWAR16Repr (if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i then B0 else B0 + 168000000000000) (m0.get i) (fM' i)) →
                    (∀ i, i < 16 → SWAR16Repr (if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i then B0 else B0 + 168000000000000) (qab.get i) (fQ' i)) →
                    let res := addOutersPairM0Qab (supV.get a0) (evalMat128R12 f12Lo f12Hi (bit8 a0)) l m0 qab
                    (∀ i, i < 16 → SWAR16Repr (if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i then B0 + l.length * (2 * 51200000000) else B0 + l.length * (2 * 51200000000) + 168000000000000) (res.1.get i)
                      (fun j => fM' i j + l.foldl (fun acc (pOut, _) => acc +
                        if (i, j) = sort2 (supV.get a0) pOut then 2 * R12MomOut w12_0m pOut (bit8 a0) else 0) 0)) ∧
                    (∀ i, i < 16 → SWAR16Repr (if ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i then B0 + l.length * (2 * 51200000000) else B0 + l.length * (2 * 51200000000) + 168000000000000) (res.2.get i)
                      (fun j => fQ' i j + l.foldl (fun acc (pOut, _) => acc +
                        if (i, j) = sort2 (supV.get a0) pOut then 2 * R12MomOut w12_2p pOut (bit8 a0) else 0) 0)) := by
                  intro l; induction l with
                  | nil =>
                    intro B0 m0 qab fM' fQ' _ hm' hq'; unfold addOutersPairM0Qab
                    refine ⟨fun i hi => ?_, fun i hi => ?_⟩
                    · have h := hm' i hi
                      by_cases hex : ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i
                      · rw [if_pos hex] at h ⊢; exact SWAR16Repr_mono (by simp) (SWAR16Repr_congr (fun _ _ => by simp) h)
                      · rw [if_neg hex] at h ⊢; exact SWAR16Repr_mono (by simp) (SWAR16Repr_congr (fun _ _ => by simp) h)
                    · have h := hq' i hi
                      by_cases hex : ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i
                      · rw [if_pos hex] at h ⊢; exact SWAR16Repr_mono (by simp) (SWAR16Repr_congr (fun _ _ => by simp) h)
                      · rw [if_neg hex] at h ⊢; exact SWAR16Repr_mono (by simp) (SWAR16Repr_congr (fun _ _ => by simp) h)
                  | cons hdL tl ihL =>
                    intro B0 m0 qab fM' fQ' hmemL hm' hq'
                    rcases hdL with ⟨pOut, dlt⟩
                    have hhd := hmemL pOut dlt (List.mem_cons_self ..)
                    have hv0 := hdot12Out w12_0m (fun r hr => (w12_bounds r hr).1) pOut dlt (bit8 a0) hbit8_lt hhd.2.2.2
                    have hv2 := hdot12Out w12_2p (fun r hr => (w12_bounds r hr).2.2.2.2.2) pOut dlt (bit8 a0) hbit8_lt hhd.2.2.2
                    rw [← hw12d_eq.1 dlt hhd.2.2.1] at hv0
                    rw [← hw12d_eq.2.2.2.2 dlt hhd.2.2.1] at hv2
                    have hs2 := sort2_bounds hsa_lt hhd.1
                    rcases hs2_eq : sort2 (supV.get a0) pOut with ⟨lo, hi⟩
                    rw [hs2_eq] at hs2; dsimp only at hs2
                    have hshM : sh56 hi = sumNat 16 (fun r => (if r == hi then 1 else 0) * sh56_1 ^ r) := by
                      rw [sh56_eq hi hs2.2.1,
                          sumNat_congr (g := fun r => if r = hi then sh56_1 ^ hi else 0) (fun r _ => by
                            by_cases h : r = hi
                            · subst h; simp
                            · simp [h]),
                          sumNat_single 16 hi (sh56_1 ^ hi) hs2.2.1]
                    let fM1 (i j : Nat) : Int := fM' i j + if (i, j) = (lo, hi) then 2 * R12MomOut w12_0m pOut (bit8 a0) else 0
                    let fQ1 (i j : Nat) : Int := fQ' i j + if (i, j) = (lo, hi) then 2 * R12MomOut w12_2p pOut (bit8 a0) else 0
                    let m0Next := m0.modify lo (fun row => swar16AddMaskP2 row (sh56 hi) 2 (dotKronCancel (evalMat128R12 f12Lo f12Hi (bit8 a0)) (w12d_0mP.get dlt)))
                    let qabNext := qab.modify lo (fun row => swar16AddMaskP2 row (sh56 hi) 2 (dotKronCancel (evalMat128R12 f12Lo f12Hi (bit8 a0)) (w12d_2pP.get dlt)))
                    unfold addOutersPairM0Qab; dsimp only; rw [hs2_eq]; dsimp only
                    rcases ihL (B0 + 2 * 51200000000) m0Next qabNext fM1 fQ1 (fun p d h => hmemL p d (List.mem_cons_of_mem _ h))
                      (fun i hi' => by
                        dsimp only [m0Next]
                        rw [vec16_get_modify _ lo i _ hs2.1 hi']
                        have hcur := hm' i hi'
                        by_cases hil : i = lo
                        · subst hil; rw [if_pos rfl]; unfold swar16AddMaskP2
                          by_cases hex : ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i
                          · rw [if_pos hex] at hcur ⊢
                            have hstep := SWAR16Repr_addScaledMask (dB := 2 * 51200000000) (scale := 2) hcur
                              (Nat.mul_le_mul_left 2 hv0.1) (Nat.mul_le_mul_left 2 hv0.2.1) hv0.2.2 hshM
                            exact SWAR16Repr_congr (fun j _ => by dsimp [fM1]; by_cases hjh : j = hi <;> simp [hjh]) hstep
                          · rw [if_neg hex] at hcur ⊢
                            have hstep := SWAR16Repr_addScaledMask (dB := 2 * 51200000000) (scale := 2) hcur
                              (Nat.mul_le_mul_left 2 hv0.1) (Nat.mul_le_mul_left 2 hv0.2.1) hv0.2.2 hshM
                            exact SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun j _ => by dsimp [fM1]; by_cases hjh : j = hi <;> simp [hjh]) hstep)
                        · rw [if_neg hil]; by_cases hex : ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i
                          · rw [if_pos hex] at hcur ⊢; exact SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun j _ => by dsimp [fM1]; simp [hil]) hcur)
                          · rw [if_neg hex] at hcur ⊢; exact SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun j _ => by dsimp [fM1]; simp [hil]) hcur))
                      (fun i hi' => by
                        dsimp only [qabNext]
                        rw [vec16_get_modify _ lo i _ hs2.1 hi']
                        have hcur := hq' i hi'
                        by_cases hil : i = lo
                        · subst hil; rw [if_pos rfl]; unfold swar16AddMaskP2
                          by_cases hex : ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i
                          · rw [if_pos hex] at hcur ⊢
                            have hstep := SWAR16Repr_addScaledMask (dB := 2 * 51200000000) (scale := 2) hcur
                              (Nat.mul_le_mul_left 2 hv2.1) (Nat.mul_le_mul_left 2 hv2.2.1) hv2.2.2 hshM
                            exact SWAR16Repr_congr (fun j _ => by dsimp [fQ1]; by_cases hjh : j = hi <;> simp [hjh]) hstep
                          · rw [if_neg hex] at hcur ⊢
                            have hstep := SWAR16Repr_addScaledMask (dB := 2 * 51200000000) (scale := 2) hcur
                              (Nat.mul_le_mul_left 2 hv2.1) (Nat.mul_le_mul_left 2 hv2.2.1) hv2.2.2 hshM
                            exact SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun j _ => by dsimp [fQ1]; by_cases hjh : j = hi <;> simp [hjh]) hstep)
                        · rw [if_neg hil]; by_cases hex : ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i
                          · rw [if_pos hex] at hcur ⊢; exact SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun j _ => by dsimp [fQ1]; simp [hil]) hcur)
                          · rw [if_neg hex] at hcur ⊢; exact SWAR16Repr_mono (by omega) (SWAR16Repr_congr (fun j _ => by dsimp [fQ1]; simp [hil]) hcur))
                      with ⟨hmO, hqO⟩
                    refine ⟨fun i hi' => ?_, fun i hi' => ?_⟩
                    · have h := hmO i hi'
                      by_cases hex : ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i
                      · rw [if_pos hex] at h ⊢
                        exact SWAR16Repr_mono (by simp only [List.length_cons, Nat.succ_mul]; omega)
                          (SWAR16Repr_congr (fun j _ => by dsimp [fM1]; simp only [List.foldl_cons, Int.zero_add, hs2_eq]; rw [foldl_add_int_shift tl _ (if (i, j) = (lo, hi) then 2 * R12MomOut w12_0m pOut (bit8 a0) else 0)]; omega) h)
                      · rw [if_neg hex] at h ⊢
                        exact SWAR16Repr_mono (by simp only [List.length_cons, Nat.succ_mul]; omega)
                          (SWAR16Repr_congr (fun j _ => by dsimp [fM1]; simp only [List.foldl_cons, Int.zero_add, hs2_eq]; rw [foldl_add_int_shift tl _ (if (i, j) = (lo, hi) then 2 * R12MomOut w12_0m pOut (bit8 a0) else 0)]; omega) h)
                    · have h := hqO i hi'
                      by_cases hex : ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i
                      · rw [if_pos hex] at h ⊢
                        exact SWAR16Repr_mono (by simp only [List.length_cons, Nat.succ_mul]; omega)
                          (SWAR16Repr_congr (fun j _ => by dsimp [fQ1]; simp only [List.foldl_cons, Int.zero_add, hs2_eq]; rw [foldl_add_int_shift tl _ (if (i, j) = (lo, hi) then 2 * R12MomOut w12_2p pOut (bit8 a0) else 0)]; omega) h)
                      · rw [if_neg hex] at h ⊢
                        exact SWAR16Repr_mono (by simp only [List.length_cons, Nat.succ_mul]; omega)
                          (SWAR16Repr_congr (fun j _ => by dsimp [fQ1]; simp only [List.foldl_cons, Int.zero_add, hs2_eq]; rw [foldl_add_int_shift tl _ (if (i, j) = (lo, hi) then 2 * R12MomOut w12_2p pOut (bit8 a0) else 0)]; omega) h)
                rcases hm_sa_bound outerDlts BM cur.m0 cur.qab fM fQ hout_mem hm hq with ⟨hm1, hq1⟩
                -- Simplify the outer-pair foldl sum:
                have hpair_eval : ∀ (i j : Nat) (hi : i < 16) (hj : j < 16) (w12 : Vec8 Int) (c8 c12 : Int) (e8 e12 : Fin 8 → QuadEnv)
                    (sel8 sel12 : QuadEnv → Int) (hw12_eq : ∀ r : Fin 8, w12.get r.val = c12 * sel12 (e12 r)),
                    outerDlts.foldl (fun acc (pOut, _) => acc + if (i, j) = sort2 (supV.get a0) pOut then 2 * R12MomOut w12 pOut (bit8 a0) else 0) 0 =
                    if i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false)) then
                      (supR8Vecs supL).foldl (fun acc v => acc + c8 * sel8 (e8 (phaseR8 k0Num32 v)) * v.getNat i * v.getNat j) 0 +
                      (supR12Vecs supL).foldl (fun acc v => acc + c12 * sel12 (e12 (phaseR8 k0Num32 v)) * v.getNat i * v.getNat j) 0
                    else 0 := by
                  intro i j hi hj w12 c8 c12 e8 e12 sel8 sel12 hw12_eq
                  rw [hout_fld (fun pOut _ => if (i, j) = sort2 (supV.get a0) pOut then 2 * R12MomOut w12 pOut (bit8 a0) else 0)]
                  by_cases hcond : i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false))
                  · rw [if_pos hcond]
                    rcases hcond.2 with ⟨rfl, hjn⟩ | ⟨rfl, hin⟩
                    · rw [h2_mix c8 c12 e8 e12 w12 sel8 sel12 hw12_eq a0 j ha0_lt hj hjn]
                      rw [sumInt_congr (g := fun p => if supL.contains p = false then if p = j then 2 * R12MomOut w12 p (bit8 a0) else 0 else 0) (fun p hp => by
                        cases hc : supL.contains p
                        · rcases hout_ph p hp hc with ⟨dlt, _, hphO⟩
                          simp only [↓reduceIte, hphO]
                          by_cases hpj : p = j
                          · subst hpj; unfold sort2; simp only [decide_eq_true hcond.1, ↓reduceIte]
                          · have hne : (supV.get a0, j) ≠ sort2 (supV.get a0) p := by
                              unfold sort2; by_cases hle : supV.get a0 ≤ p
                              · simp only [decide_eq_true hle, ↓reduceIte]; intro h; exact hpj (Prod.mk.inj h).2.symm
                              · simp only [decide_eq_false hle, Bool.false_eq_true, ↓reduceIte]
                                intro h; have h1 := (Prod.mk.inj h).1; have := hsup_get_in a0 ha0_lt; rw [h1, hc] at this; cases this
                            rw [if_neg hne, if_neg hpj]
                        · simp)]
                      rw [hR12_pick j hj hjn (fun q => 2 * R12MomOut w12 q (bit8 a0))]
                    · have hswap_ij :
                          (supR8Vecs supL).foldl (fun acc v => acc + c8 * sel8 (e8 (phaseR8 k0Num32 v)) * v.getNat i * v.getNat (supV.get a0)) 0 +
                          (supR12Vecs supL).foldl (fun acc v => acc + c12 * sel12 (e12 (phaseR8 k0Num32 v)) * v.getNat i * v.getNat (supV.get a0)) 0 =
                          (supR8Vecs supL).foldl (fun acc v => acc + c8 * sel8 (e8 (phaseR8 k0Num32 v)) * v.getNat (supV.get a0) * v.getNat i) 0 +
                          (supR12Vecs supL).foldl (fun acc v => acc + c12 * sel12 (e12 (phaseR8 k0Num32 v)) * v.getNat (supV.get a0) * v.getNat i) 0 := by
                        have hcom : ∀ (L : List Vec16I) (c : Int) (e : Fin 8 → QuadEnv) (sel : QuadEnv → Int),
                            L.foldl (fun acc v => acc + c * sel (e (phaseR8 k0Num32 v)) * v.getNat i * v.getNat (supV.get a0)) 0 =
                            L.foldl (fun acc v => acc + c * sel (e (phaseR8 k0Num32 v)) * v.getNat (supV.get a0) * v.getNat i) 0 := by
                          intro L c e sel
                          have hr : ∀ init, L.foldl (fun acc v => acc + c * sel (e (phaseR8 k0Num32 v)) * v.getNat i * v.getNat (supV.get a0)) init =
                              L.foldl (fun acc v => acc + c * sel (e (phaseR8 k0Num32 v)) * v.getNat (supV.get a0) * v.getNat i) init := by
                            induction L with | nil => intro _; rfl | cons v tl ihL =>
                              intro init; simp only [List.foldl_cons]
                              rw [Int.mul_assoc (c * sel _), Int.mul_comm (v.getNat i), ← Int.mul_assoc]; exact ihL _
                          exact hr 0
                        rw [hcom, hcom]
                      rw [hswap_ij, h2_mix c8 c12 e8 e12 w12 sel8 sel12 hw12_eq a0 i ha0_lt hi hin]
                      have hne_ia : i ≠ supV.get a0 := by intro h; subst h; have := hsup_get_in a0 ha0_lt; rw [hin] at this; cases this
                      rw [sumInt_congr (g := fun p => if supL.contains p = false then if p = i then 2 * R12MomOut w12 p (bit8 a0) else 0 else 0) (fun p hp => by
                        cases hc : supL.contains p
                        · rcases hout_ph p hp hc with ⟨dlt, _, hphO⟩
                          simp only [↓reduceIte, hphO]
                          by_cases hpi : p = i
                          · subst hpi; unfold sort2
                            simp only [decide_eq_false (by omega : ¬ supV.get a0 ≤ p), Bool.false_eq_true, ↓reduceIte]
                          · have hne : (i, supV.get a0) ≠ sort2 (supV.get a0) p := by
                              unfold sort2; by_cases hle : supV.get a0 ≤ p
                              · simp only [decide_eq_true hle, ↓reduceIte]; intro h; exact hne_ia (Prod.mk.inj h).1
                              · simp only [decide_eq_false hle, Bool.false_eq_true, ↓reduceIte]; intro h; exact hpi (Prod.mk.inj h).1.symm
                            rw [if_neg hne, if_neg hpi]
                        · simp)]
                      rw [hR12_pick i hi hin (fun q => 2 * R12MomOut w12 q (bit8 a0))]
                  · rw [if_neg hcond]
                    rw [sumInt_congr (g := fun _ => (0 : Int)) (fun p _ => by
                      cases hc : supL.contains p
                      · simp only [↓reduceIte]
                        cases phaseIdx8Nat (2 * k0Num32.getNat p)
                        · rfl
                        · have hne : (i, j) ≠ sort2 (supV.get a0) p := by
                            unfold sort2; by_cases hle : supV.get a0 ≤ p
                            · simp only [decide_eq_true hle, ↓reduceIte]; intro h
                              rcases Prod.mk.inj h with ⟨h1, h2⟩; subst h1; subst h2; exact hcond ⟨hle, Or.inl ⟨rfl, hc⟩⟩
                            · simp only [decide_eq_false hle, Bool.false_eq_true, ↓reduceIte]; intro h
                              rcases Prod.mk.inj h with ⟨h1, h2⟩; subst h1; subst h2; exact hcond ⟨by omega, Or.inr ⟨rfl, hc⟩⟩
                          rw [if_neg hne]
                      · simp), sumInt_zero]
                -- 4. Call `hloopB` at `a0`!
                have hm1_sa := hm1 (supV.get a0) hsa_lt
                have hq1_sa := hq1 (supV.get a0) hsa_lt
                rw [if_pos ⟨a0, Nat.le_refl a0, ha0_lt, rfl⟩] at hm1_sa hq1_sa
                have hm1_sa' := SWAR16Repr_mono (by omega : BM + outerDlts.length * (2 * 51200000000) ≤ BM + 2000000000000) hm1_sa
                have hq1_sa' := SWAR16Repr_mono (by omega : BM + outerDlts.length * (2 * 51200000000) ≤ BM + 2000000000000) hq1_sa
                rcases hloopB a0 ha0_lt (8 - a0) a0 (by omega) (Nat.le_refl a0) (BM + 2000000000000) (BM + 2000000000000) B
                  _ _ _ _ (cur.g3Tri.get (supV.get a0)) (cur.s4Out2.get (supV.get a0)) (cur.s4Tri.get (supV.get a0))
                  (fg3T (supV.get a0)) (fs4O2 (supV.get a0)) (fs4T (supV.get a0))
                  hm1_sa' hq1_sa'
                  (fun q hq' => by
                    have h := hg3T' (supV.get a0) q hsa_lt hq'; rw [if_pos ⟨a0, Nat.le_refl a0, ha0_lt, rfl⟩] at h
                    split
                    · exact h
                    · exact SWAR16Repr_mono (by omega) h)
                  (fun q hq' => by
                    have h := hs4O2' (supV.get a0) q hsa_lt hq'; rw [if_pos ⟨a0, Nat.le_refl a0, ha0_lt, rfl⟩] at h
                    split
                    · exact h
                    · exact SWAR16Repr_mono (by omega) h)
                  (fun q r' hq' hr' => by
                    have h := hs4T' (supV.get a0) q r' hsa_lt hq' hr'; rw [if_pos ⟨a0, Nat.le_refl a0, ha0_lt, rfl⟩] at h
                    split
                    · exact h
                    · exact SWAR16Repr_mono (by omega) h)
                  with ⟨hm0B, hqabB, hg3B, hs4O2B, hs4B⟩
                -- Apply `ih` to `(a0 + 1, r)`!
                have hno_a0 : ¬ ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = supV.get a0 := by
                  rintro ⟨a, ha1, ha8, heq⟩; have := hsupV_inj a a0 ha8 ha0_lt heq; omega
                have hiff_a : ∀ p, p ≠ supV.get a0 →
                    ((∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = p) ↔ (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = p)) := by
                  intro p hne; constructor
                  · rintro ⟨a, h1, h2, h3⟩; exact ⟨a, by omega, h2, h3⟩
                  · rintro ⟨a, h1, h2, h3⟩
                    by_cases haa : a = a0
                    · subst haa; exact False.elim (hne h3.symm)
                    · exact ⟨a, by omega, h2, h3⟩
                let fgS1 (p : Nat) : Int := fgS p + if p = supV.get a0 then shellGSh (supR8Vecs supL) cI8HiNum envR8Max k0Num32 (supV.get a0) + shellGSh (supR12Vecs supL) cI12HiNum envR12Max k0Num32 (supV.get a0) else 0
                let fM1 (i j : Nat) : Int := fM i j +
                  if i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = true) ∨ (i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false)) then
                    shellM0 (supR8Vecs supL) cvv8LoNum envR8Min k0Num32 i j + shellM0 (supR12Vecs supL) cvv12LoNum envR12Min k0Num32 i j else 0
                let fQ1 (i j : Nat) : Int := fQ i j +
                  if i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = true) ∨ (i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false)) then
                    shellQab (supR8Vecs supL) cI8HiNum envR8Max k0Num32 i j + shellQab (supR12Vecs supL) cI12HiNum envR12Max k0Num32 i j else 0
                let fg3T1 (p q r' : Nat) : Int := fg3T p q r' +
                  if p = supV.get a0 then if decide (p ≤ q) && supL.contains q && (decide (q ≤ r') && supL.contains r' || !supL.contains r') then G3Val p q r' else 0 else 0
                let fg3O21 (p r' : Nat) : Int := fg3O2 p r' + if p = supV.get a0 then if !supL.contains r' then G3Val p r' r' else 0 else 0
                let fs4T1 (p q r' s : Nat) : Int := fs4T p q r' s +
                  if p = supV.get a0 then if decide (p ≤ q) && decide (q ≤ r') && supL.contains q && supL.contains r' && (decide (r' ≤ s) && supL.contains s || !supL.contains s) then S4Val p q r' s else 0 else 0
                let fs4O21 (p q s : Nat) : Int := fs4O2 p q s + if p = supV.get a0 then if decide (p ≤ q) && supL.contains q && !supL.contains s then S4Val p q s s else 0 else 0
                let fs4O31 (p s : Nat) : Int := fs4O3 p s + if p = supV.get a0 then if !supL.contains s then S4Val p s s s else 0 else 0
                let pairRes := addOutersPairM0Qab (supV.get a0) (evalMat128R12 f12Lo f12Hi (bit8 a0)) outerDlts cur.m0 cur.qab
                let loopBRes := buildSupLoopB supV f8 f12Lo f12Hi w12s_0mP w12s_2pP
                  h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi activeDlts (bit8 a0)
                  (8 - a0) a0 (pairRes.1.get (supV.get a0)).1 (pairRes.1.get (supV.get a0)).2
                  (pairRes.2.get (supV.get a0)).1 (pairRes.2.get (supV.get a0)).2
                  (cur.g3Tri.get (supV.get a0)) (cur.s4Out2.get (supV.get a0)) (cur.s4Tri.get (supV.get a0))
                let curNext : BaseAcc := { cur with
                  gSh := swar16AddP2 cur.gSh (supV.get a0) (addP2 (dotKronCancel (evalMat64R8 f8 (bit8 a0)) w8_1pP)
                    (dotKronCancel (evalMat128R12 f12Lo f12Hi (bit8 a0)) w12s_1pP)),
                  m0 := pairRes.1.set (supV.get a0) loopBRes.1,
                  qab := pairRes.2.set (supV.get a0) loopBRes.2.1,
                  g3Tri := cur.g3Tri.set (supV.get a0) loopBRes.2.2.1,
                  g3Out2 := cur.g3Out2.modify (supV.get a0) (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (bit8 a0)) 4 w12d_1mP activeDlts),
                  s4Tri := cur.s4Tri.set (supV.get a0) loopBRes.2.2.2.2,
                  s4Out2 := cur.s4Out2.set (supV.get a0) loopBRes.2.2.2.1,
                  s4Out3 := cur.s4Out3.modify (supV.get a0) (addActiveDltsP2 (evalMat128R12 f12Lo f12Hi (bit8 a0)) 8 w12d_2mP activeDlts) }
                unfold buildSupLoopA
                rcases ih (a0 + 1) (by omega) (BgS + 21000000000000) (BM + 2000000000000) curNext fgS1 fM1 fQ1 fg3T1 fg3O21 fs4T1 fs4O21 fs4O31
                  hgShStep
                  (fun i hi => by
                    dsimp only [curNext, pairRes, loopBRes]
                    rw [vec16_get_set _ (supV.get a0) i _ hsa_lt hi]
                    by_cases hia : i = supV.get a0
                    · subst hia; rw [if_pos rfl, if_neg hno_a0]
                      refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ hm0B); intro j hj
                      rw [hpair_eval (supV.get a0) j hsa_lt hj w12_0m cvv8LoNum cvv12LoNum envR8Min envR12Min QuadEnv.d0 QuadEnv.d0 (fun r => (w12_get_eq r).1)]
                      dsimp only [fM1]
                      cases hcj : supL.contains j
                      · have hnoB : ¬ ∃ b, a0 ≤ b ∧ b < 8 ∧ supV.get b = j := by
                          rintro ⟨b, _, hb8, rfl⟩; have := hsup_get_in b hb8; rw [hcj] at this; cases this
                        by_cases hle : supV.get a0 ≤ j
                        · rw [if_neg hnoB, if_pos ⟨hle, Or.inl ⟨rfl, rfl⟩⟩, if_pos ⟨hle, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩]
                          unfold shellM0; omega
                        · rw [if_neg hnoB, if_neg (fun h => hle h.1), if_neg (fun h => hle h.1)]; omega
                      · rcases (hsup_mem_iff j).mp hcj with ⟨b, hb8, rfl⟩
                        have hle_iff : (∃ b', a0 ≤ b' ∧ b' < 8 ∧ supV.get b' = supV.get b) ↔ supV.get a0 ≤ supV.get b := by
                          rw [hsupV_le_iff a0 b ha0_lt hb8]; constructor
                          · rintro ⟨b', h1, h2, heq⟩; rw [hsupV_inj b' b h2 hb8 heq] at h1; exact h1
                          · intro h1; exact ⟨b, h1, hb8, rfl⟩
                        by_cases hle : supV.get a0 ≤ supV.get b
                        · have hnoP : ¬ (supV.get a0 ≤ supV.get b ∧ ((supV.get a0 = supV.get a0 ∧ true = false) ∨
                              (supV.get b = supV.get a0 ∧ supL.contains (supV.get a0) = false))) := by
                            rintro ⟨_, ⟨_, hf⟩ | ⟨_, hf⟩⟩
                            · cases hf
                            · have := hsup_get_in a0 ha0_lt; rw [hf] at this; cases this
                          rw [if_neg hnoP, if_pos (hle_iff.mpr hle), if_pos ⟨hle, Or.inl ⟨rfl, rfl⟩⟩]; omega
                        · rw [if_neg (fun h => hle h.1), if_neg (mt hle_iff.mp hle), if_neg (fun h => hle h.1)]; omega
                    · rw [if_neg hia]
                      have h := hm1 i hi
                      have hiff_p : ∀ j,
                          (i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false))) ↔
                          (i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = true) ∨ (i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false))) :=
                        fun j => ⟨fun ⟨h1, h2⟩ => ⟨h1, Or.inr h2⟩, fun ⟨h1, h2⟩ => ⟨h1, Or.elim h2 (fun ⟨he, _⟩ => False.elim (hia he)) id⟩⟩
                      have hconv : SWAR16Repr (if ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i then BM + 2000000000000 else BM + 2000000000000 + 168000000000000)
                          ((addOutersPairM0Qab (supV.get a0) (evalMat128R12 f12Lo f12Hi (bit8 a0)) outerDlts cur.m0 cur.qab).1.get i) (fM1 i) := by
                        by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i
                        · rw [if_pos hex]; rw [if_pos ((hiff_a i hia).mp hex)] at h
                          refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h)
                          intro j hj; rw [hpair_eval i j hi hj w12_0m cvv8LoNum cvv12LoNum envR8Min envR12Min QuadEnv.d0 QuadEnv.d0 (fun r => (w12_get_eq r).1)]
                          dsimp only [fM1]
                          by_cases hp : i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false))
                          · rw [if_pos hp, if_pos ((hiff_p j).mp hp)]; rfl
                          · rw [if_neg hp, if_neg (mt (hiff_p j).mpr hp)]
                        · rw [if_neg hex]; rw [if_neg (mt (hiff_a i hia).mpr hex)] at h
                          refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h)
                          intro j hj; rw [hpair_eval i j hi hj w12_0m cvv8LoNum cvv12LoNum envR8Min envR12Min QuadEnv.d0 QuadEnv.d0 (fun r => (w12_get_eq r).1)]
                          dsimp only [fM1]
                          by_cases hp : i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false))
                          · rw [if_pos hp, if_pos ((hiff_p j).mp hp)]; rfl
                          · rw [if_neg hp, if_neg (mt (hiff_p j).mpr hp)]
                      exact hconv)
                  (fun i hi => by
                    dsimp only [curNext, pairRes, loopBRes]
                    rw [vec16_get_set _ (supV.get a0) i _ hsa_lt hi]
                    by_cases hia : i = supV.get a0
                    · subst hia; rw [if_pos rfl, if_neg hno_a0]
                      refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ hqabB); intro j hj
                      rw [hpair_eval (supV.get a0) j hsa_lt hj w12_2p cI8HiNum cI12HiNum envR8Max envR12Max QuadEnv.d2 QuadEnv.d2 (fun r => (w12_get_eq r).2.2.2.2.2)]
                      dsimp only [fQ1]
                      cases hcj : supL.contains j
                      · have hnoB : ¬ ∃ b, a0 ≤ b ∧ b < 8 ∧ supV.get b = j := by
                          rintro ⟨b, _, hb8, rfl⟩; have := hsup_get_in b hb8; rw [hcj] at this; cases this
                        by_cases hle : supV.get a0 ≤ j
                        · rw [if_neg hnoB, if_pos ⟨hle, Or.inl ⟨rfl, rfl⟩⟩, if_pos ⟨hle, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩]
                          unfold shellQab; omega
                        · rw [if_neg hnoB, if_neg (fun h => hle h.1), if_neg (fun h => hle h.1)]; omega
                      · rcases (hsup_mem_iff j).mp hcj with ⟨b, hb8, rfl⟩
                        have hle_iff : (∃ b', a0 ≤ b' ∧ b' < 8 ∧ supV.get b' = supV.get b) ↔ supV.get a0 ≤ supV.get b := by
                          rw [hsupV_le_iff a0 b ha0_lt hb8]; constructor
                          · rintro ⟨b', h1, h2, heq⟩; rw [hsupV_inj b' b h2 hb8 heq] at h1; exact h1
                          · intro h1; exact ⟨b, h1, hb8, rfl⟩
                        by_cases hle : supV.get a0 ≤ supV.get b
                        · have hnoP : ¬ (supV.get a0 ≤ supV.get b ∧ ((supV.get a0 = supV.get a0 ∧ true = false) ∨
                              (supV.get b = supV.get a0 ∧ supL.contains (supV.get a0) = false))) := by
                            rintro ⟨_, ⟨_, hf⟩ | ⟨_, hf⟩⟩
                            · cases hf
                            · have := hsup_get_in a0 ha0_lt; rw [hf] at this; cases this
                          rw [if_neg hnoP, if_pos (hle_iff.mpr hle), if_pos ⟨hle, Or.inl ⟨rfl, rfl⟩⟩]; omega
                        · rw [if_neg (fun h => hle h.1), if_neg (mt hle_iff.mp hle), if_neg (fun h => hle h.1)]; omega
                    · rw [if_neg hia]
                      have h := hq1 i hi
                      have hiff_p : ∀ j,
                          (i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false))) ↔
                          (i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = true) ∨ (i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false))) :=
                        fun j => ⟨fun ⟨h1, h2⟩ => ⟨h1, Or.inr h2⟩, fun ⟨h1, h2⟩ => ⟨h1, Or.elim h2 (fun ⟨he, _⟩ => False.elim (hia he)) id⟩⟩
                      by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i
                      · rw [if_pos hex]; rw [if_pos ((hiff_a i hia).mp hex)] at h
                        refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h)
                        intro j hj; rw [hpair_eval i j hi hj w12_2p cI8HiNum cI12HiNum envR8Max envR12Max QuadEnv.d2 QuadEnv.d2 (fun r => (w12_get_eq r).2.2.2.2.2)]
                        dsimp only [fQ1]
                        by_cases hp : i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false))
                        · rw [if_pos hp, if_pos ((hiff_p j).mp hp)]; rfl
                        · rw [if_neg hp, if_neg (mt (hiff_p j).mpr hp)]
                      · rw [if_neg hex]; rw [if_neg (mt (hiff_a i hia).mpr hex)] at h
                        refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ h)
                        intro j hj; rw [hpair_eval i j hi hj w12_2p cI8HiNum cI12HiNum envR8Max envR12Max QuadEnv.d2 QuadEnv.d2 (fun r => (w12_get_eq r).2.2.2.2.2)]
                        dsimp only [fQ1]
                        by_cases hp : i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false))
                        · rw [if_pos hp, if_pos ((hiff_p j).mp hp)]; rfl
                        · rw [if_neg hp, if_neg (mt (hiff_p j).mpr hp)])
                  (fun p q hp hq' => by
                    dsimp only [curNext, pairRes, loopBRes]
                    rw [vec16_get_set _ (supV.get a0) p _ hsa_lt hp]
                    by_cases hpa : p = supV.get a0
                    · subst hpa; rw [if_pos rfl, if_neg hno_a0]
                      refine SWAR16Repr_congr ?_ (hg3B q hq'); intro r' _; dsimp [fg3T1]; simp only [↓reduceIte]
                      cases hcq : supL.contains q
                      · have hnoB : ¬ ∃ b, a0 ≤ b ∧ b < 8 ∧ supV.get b = q := by
                          rintro ⟨b, _, hb8, rfl⟩; have := hsup_get_in b hb8; rw [hcq] at this; cases this
                        simp [hcq, hnoB]
                      · rcases (hsup_mem_iff q).mp hcq with ⟨b, hb8, rfl⟩
                        have hle_iff : (∃ b', a0 ≤ b' ∧ b' < 8 ∧ supV.get b' = supV.get b) ↔ supV.get a0 ≤ supV.get b := by
                          rw [hsupV_le_iff a0 b ha0_lt hb8]; constructor
                          · rintro ⟨b', h1, h2, heq⟩; rw [hsupV_inj b' b h2 hb8 heq] at h1; exact h1
                          · intro h1; exact ⟨b, h1, hb8, rfl⟩
                        by_cases hle : supV.get a0 ≤ supV.get b
                        · simp [hcq, hle, hle_iff.mpr hle]
                        · simp [hcq, hle, mt hle_iff.mp hle]
                    · rw [if_neg hpa]; have h := hg3T' p q hp hq'
                      by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = p
                      · rw [if_pos hex]; rw [if_pos ((hiff_a p hpa).mp hex)] at h; exact SWAR16Repr_congr (fun _ _ => by dsimp [fg3T1]; simp [hpa]) h
                      · rw [if_neg hex]; rw [if_neg (mt (hiff_a p hpa).mpr hex)] at h; exact SWAR16Repr_congr (fun _ _ => by dsimp [fg3T1]; simp [hpa]) h)
                  (fun p hp => by
                    dsimp only [curNext]
                    rw [vec16_get_modify _ (supV.get a0) p _ hsa_lt hp]
                    by_cases hpa : p = supV.get a0
                    · subst hpa; rw [if_pos rfl, if_neg hno_a0]; exact SWAR16Repr_congr (fun _ _ => by dsimp [fg3O21]; simp) hg3O2_done
                    · rw [if_neg hpa]; have h := hg3O2' p hp
                      by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = p
                      · rw [if_pos hex]; rw [if_pos ((hiff_a p hpa).mp hex)] at h; exact SWAR16Repr_congr (fun _ _ => by dsimp [fg3O21]; simp [hpa]) h
                      · rw [if_neg hex]; rw [if_neg (mt (hiff_a p hpa).mpr hex)] at h; exact SWAR16Repr_congr (fun _ _ => by dsimp [fg3O21]; simp [hpa]) h)
                  (fun p q r' hp hq' hr' => by
                    dsimp only [curNext, pairRes, loopBRes]
                    rw [vec16_get_set _ (supV.get a0) p _ hsa_lt hp]
                    by_cases hpa : p = supV.get a0
                    · subst hpa; rw [if_pos rfl, if_neg hno_a0]
                      refine SWAR16Repr_congr ?_ (hs4B q r' hq' hr'); intro s _; dsimp [fs4T1]; simp only [↓reduceIte]
                      cases hcq : supL.contains q
                      · have hnoB : ¬ ∃ b, a0 ≤ b ∧ b < 8 ∧ supV.get b = q := by
                          rintro ⟨b, _, hb8, rfl⟩; have := hsup_get_in b hb8; rw [hcq] at this; cases this
                        simp [hcq, hnoB]
                      · rcases (hsup_mem_iff q).mp hcq with ⟨b, hb8, rfl⟩
                        have hle_iff : (∃ b', a0 ≤ b' ∧ b' < 8 ∧ supV.get b' = supV.get b) ↔ supV.get a0 ≤ supV.get b := by
                          rw [hsupV_le_iff a0 b ha0_lt hb8]; constructor
                          · rintro ⟨b', h1, h2, heq⟩; rw [hsupV_inj b' b h2 hb8 heq] at h1; exact h1
                          · intro h1; exact ⟨b, h1, hb8, rfl⟩
                        by_cases hle : supV.get a0 ≤ supV.get b
                        · simp [hcq, hle, hle_iff.mpr hle, Bool.and_assoc]
                        · simp [hcq, hle, mt hle_iff.mp hle, Bool.and_assoc]
                    · rw [if_neg hpa]; have h := hs4T' p q r' hp hq' hr'
                      by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = p
                      · rw [if_pos hex]; rw [if_pos ((hiff_a p hpa).mp hex)] at h; exact SWAR16Repr_congr (fun _ _ => by dsimp [fs4T1]; simp [hpa]) h
                      · rw [if_neg hex]; rw [if_neg (mt (hiff_a p hpa).mpr hex)] at h; exact SWAR16Repr_congr (fun _ _ => by dsimp [fs4T1]; simp [hpa]) h)
                  (fun p q hp hq' => by
                    dsimp only [curNext, pairRes, loopBRes]
                    rw [vec16_get_set _ (supV.get a0) p _ hsa_lt hp]
                    by_cases hpa : p = supV.get a0
                    · subst hpa; rw [if_pos rfl, if_neg hno_a0]
                      refine SWAR16Repr_congr ?_ (hs4O2B q hq'); intro s _; dsimp [fs4O21]; simp only [↓reduceIte]
                      cases hcq : supL.contains q
                      · have hnoB : ¬ ∃ b, a0 ≤ b ∧ b < 8 ∧ supV.get b = q := by
                          rintro ⟨b, _, hb8, rfl⟩; have := hsup_get_in b hb8; rw [hcq] at this; cases this
                        simp [hcq, hnoB]
                      · rcases (hsup_mem_iff q).mp hcq with ⟨b, hb8, rfl⟩
                        have hle_iff : (∃ b', a0 ≤ b' ∧ b' < 8 ∧ supV.get b' = supV.get b) ↔ supV.get a0 ≤ supV.get b := by
                          rw [hsupV_le_iff a0 b ha0_lt hb8]; constructor
                          · rintro ⟨b', h1, h2, heq⟩; rw [hsupV_inj b' b h2 hb8 heq] at h1; exact h1
                          · intro h1; exact ⟨b, h1, hb8, rfl⟩
                        by_cases hle : supV.get a0 ≤ supV.get b
                        · simp [hcq, hle, hle_iff.mpr hle]
                        · simp [hcq, hle, mt hle_iff.mp hle]
                    · rw [if_neg hpa]; have h := hs4O2' p q hp hq'
                      by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = p
                      · rw [if_pos hex]; rw [if_pos ((hiff_a p hpa).mp hex)] at h; exact SWAR16Repr_congr (fun _ _ => by dsimp [fs4O21]; simp [hpa]) h
                      · rw [if_neg hex]; rw [if_neg (mt (hiff_a p hpa).mpr hex)] at h; exact SWAR16Repr_congr (fun _ _ => by dsimp [fs4O21]; simp [hpa]) h)
                  (fun p hp => by
                    dsimp only [curNext]
                    rw [vec16_get_modify _ (supV.get a0) p _ hsa_lt hp]
                    by_cases hpa : p = supV.get a0
                    · subst hpa; rw [if_pos rfl, if_neg hno_a0]; exact SWAR16Repr_congr (fun _ _ => by dsimp [fs4O31]; simp) hs4O3_done
                    · rw [if_neg hpa]; have h := hs4O3' p hp
                      by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = p
                      · rw [if_pos hex]; rw [if_pos ((hiff_a p hpa).mp hex)] at h; exact SWAR16Repr_congr (fun _ _ => by dsimp [fs4O31]; simp [hpa]) h
                      · rw [if_neg hex]; rw [if_neg (mt (hiff_a p hpa).mpr hex)] at h; exact SWAR16Repr_congr (fun _ _ => by dsimp [fs4O31]; simp [hpa]) h)
                  with ⟨hm0s, hg3o3, hs4o4, hgSr, hm0r, hqabr, hg3Tr, hg3O2r, hs4Tr, hs4O2r, hs4O3r⟩
                refine ⟨hm0s, hg3o3, hs4o4,
                  SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ hgSr),
                  fun i hi => SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hm0r i hi)),
                  fun i hi => SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hqabr i hi)),
                  fun p q hp hq' => SWAR16Repr_congr ?_ (hg3Tr p q hp hq'),
                  fun p hp => SWAR16Repr_congr ?_ (hg3O2r p hp),
                  fun p q r' hp hq' hr' => SWAR16Repr_congr ?_ (hs4Tr p q r' hp hq' hr'),
                  fun p q hp hq' => SWAR16Repr_congr ?_ (hs4O2r p q hp hq'),
                  fun p hp => SWAR16Repr_congr ?_ (hs4O3r p hp)⟩
                · intro p _; dsimp [fgS1]; by_cases hpa : p = supV.get a0
                  · subst hpa; simp [hno_a0, show ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = supV.get a0 from ⟨a0, Nat.le_refl a0, ha0_lt, rfl⟩]
                  · by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = p
                    · simp [hpa, hex, (hiff_a p hpa).mp hex]
                    · simp [hpa, hex, mt (hiff_a p hpa).mpr hex]
                · intro j _; dsimp [fM1]
                  by_cases h1 : i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = true) ∨ (i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false))
                  · have hno2 : ¬ (i ≤ j ∧ ((∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                        (∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                        (∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false))) := by
                      intro ⟨_, h2⟩
                      rcases h1.2 with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, hiF⟩
                      · rcases h2 with ⟨a, h1a, h2a, heq, _⟩ | ⟨a, h1a, h2a, heq, _⟩ | ⟨a, _, _, _, hiF⟩
                        · exact hno_a0 ⟨a, h1a, h2a, heq⟩
                        · exact hno_a0 ⟨a, h1a, h2a, heq⟩
                        · have := hsup_get_in a0 ha0_lt; rw [hiF] at this; cases this
                      · rcases h2 with ⟨a, h1a, h2a, heq, _⟩ | ⟨a, h1a, h2a, heq, _⟩ | ⟨a, _, _, _, hiF⟩
                        · exact hno_a0 ⟨a, h1a, h2a, heq⟩
                        · exact hno_a0 ⟨a, h1a, h2a, heq⟩
                        · have := hsup_get_in a0 ha0_lt; rw [hiF] at this; cases this
                      · rcases h2 with ⟨a, _, h2a, rfl, _⟩ | ⟨a, _, h2a, rfl, _⟩ | ⟨a, h1a, h2a, heq, _⟩
                        · have := hsup_get_in a h2a; rw [hiF] at this; cases this
                        · have := hsup_get_in a h2a; rw [hiF] at this; cases this
                        · exact hno_a0 ⟨a, h1a, h2a, heq⟩
                    have hok : i ≤ j ∧ ((∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                        (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                        (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false)) := by
                      refine ⟨h1.1, ?_⟩
                      rcases h1.2 with ⟨hi0, hj0⟩ | ⟨hi0, hj0⟩ | ⟨hj0, hi0⟩
                      · exact Or.inl ⟨a0, Nat.le_refl a0, ha0_lt, hi0.symm, hj0⟩
                      · exact Or.inr (Or.inl ⟨a0, Nat.le_refl a0, ha0_lt, hi0.symm, hj0⟩)
                      · exact Or.inr (Or.inr ⟨a0, Nat.le_refl a0, ha0_lt, hj0.symm, hi0⟩)
                    rw [if_pos h1, if_neg hno2, if_pos hok, Int.add_zero]
                  · rw [if_neg h1, Int.add_zero]
                    have hiff3 :
                        (i ≤ j ∧ ((∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                          (∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                          (∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false))) ↔
                        (i ≤ j ∧ ((∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                          (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                          (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false))) := by
                      constructor
                      · rintro ⟨hle, h⟩; refine ⟨hle, ?_⟩
                        rcases h with ⟨a, h1a, h2a, h3a, h4a⟩ | ⟨a, h1a, h2a, h3a, h4a⟩ | ⟨a, h1a, h2a, h3a, h4a⟩
                        · exact Or.inl ⟨a, by omega, h2a, h3a, h4a⟩
                        · exact Or.inr (Or.inl ⟨a, by omega, h2a, h3a, h4a⟩)
                        · exact Or.inr (Or.inr ⟨a, by omega, h2a, h3a, h4a⟩)
                      · rintro ⟨hle, h⟩; refine ⟨hle, ?_⟩
                        rcases h with ⟨a, h1a, h2a, h3a, h4a⟩ | ⟨a, h1a, h2a, h3a, h4a⟩ | ⟨a, h1a, h2a, h3a, h4a⟩
                        · by_cases haa : a = a0
                          · subst haa; exact False.elim (h1 ⟨hle, Or.inl ⟨h3a.symm, h4a⟩⟩)
                          · exact Or.inl ⟨a, by omega, h2a, h3a, h4a⟩
                        · by_cases haa : a = a0
                          · subst haa; exact False.elim (h1 ⟨hle, Or.inr (Or.inl ⟨h3a.symm, h4a⟩)⟩)
                          · exact Or.inr (Or.inl ⟨a, by omega, h2a, h3a, h4a⟩)
                        · by_cases haa : a = a0
                          · subst haa; exact False.elim (h1 ⟨hle, Or.inr (Or.inr ⟨h3a.symm, h4a⟩)⟩)
                          · exact Or.inr (Or.inr ⟨a, by omega, h2a, h3a, h4a⟩)
                    by_cases hc : i ≤ j ∧ ((∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                        (∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                        (∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false))
                    · rw [if_pos hc, if_pos (hiff3.mp hc)]
                    · rw [if_neg hc, if_neg (mt hiff3.mpr hc)]
                · intro j _; dsimp [fQ1]
                  by_cases h1 : i ≤ j ∧ ((i = supV.get a0 ∧ supL.contains j = true) ∨ (i = supV.get a0 ∧ supL.contains j = false) ∨ (j = supV.get a0 ∧ supL.contains i = false))
                  · have hno2 : ¬ (i ≤ j ∧ ((∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                        (∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                        (∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false))) := by
                      intro ⟨_, h2⟩
                      rcases h1.2 with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, hiF⟩
                      · rcases h2 with ⟨a, h1a, h2a, heq, _⟩ | ⟨a, h1a, h2a, heq, _⟩ | ⟨a, _, _, _, hiF⟩
                        · exact hno_a0 ⟨a, h1a, h2a, heq⟩
                        · exact hno_a0 ⟨a, h1a, h2a, heq⟩
                        · have := hsup_get_in a0 ha0_lt; rw [hiF] at this; cases this
                      · rcases h2 with ⟨a, h1a, h2a, heq, _⟩ | ⟨a, h1a, h2a, heq, _⟩ | ⟨a, _, _, _, hiF⟩
                        · exact hno_a0 ⟨a, h1a, h2a, heq⟩
                        · exact hno_a0 ⟨a, h1a, h2a, heq⟩
                        · have := hsup_get_in a0 ha0_lt; rw [hiF] at this; cases this
                      · rcases h2 with ⟨a, _, h2a, rfl, _⟩ | ⟨a, _, h2a, rfl, _⟩ | ⟨a, h1a, h2a, heq, _⟩
                        · have := hsup_get_in a h2a; rw [hiF] at this; cases this
                        · have := hsup_get_in a h2a; rw [hiF] at this; cases this
                        · exact hno_a0 ⟨a, h1a, h2a, heq⟩
                    have hok : i ≤ j ∧ ((∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                        (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                        (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false)) := by
                      refine ⟨h1.1, ?_⟩
                      rcases h1.2 with ⟨hi0, hj0⟩ | ⟨hi0, hj0⟩ | ⟨hj0, hi0⟩
                      · exact Or.inl ⟨a0, Nat.le_refl a0, ha0_lt, hi0.symm, hj0⟩
                      · exact Or.inr (Or.inl ⟨a0, Nat.le_refl a0, ha0_lt, hi0.symm, hj0⟩)
                      · exact Or.inr (Or.inr ⟨a0, Nat.le_refl a0, ha0_lt, hj0.symm, hi0⟩)
                    rw [if_pos h1, if_neg hno2, if_pos hok, Int.add_zero]
                  · rw [if_neg h1, Int.add_zero]
                    have hiff3 :
                        (i ≤ j ∧ ((∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                          (∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                          (∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false))) ↔
                        (i ≤ j ∧ ((∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                          (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                          (∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false))) := by
                      constructor
                      · rintro ⟨hle, h⟩; refine ⟨hle, ?_⟩
                        rcases h with ⟨a, h1a, h2a, h3a, h4a⟩ | ⟨a, h1a, h2a, h3a, h4a⟩ | ⟨a, h1a, h2a, h3a, h4a⟩
                        · exact Or.inl ⟨a, by omega, h2a, h3a, h4a⟩
                        · exact Or.inr (Or.inl ⟨a, by omega, h2a, h3a, h4a⟩)
                        · exact Or.inr (Or.inr ⟨a, by omega, h2a, h3a, h4a⟩)
                      · rintro ⟨hle, h⟩; refine ⟨hle, ?_⟩
                        rcases h with ⟨a, h1a, h2a, h3a, h4a⟩ | ⟨a, h1a, h2a, h3a, h4a⟩ | ⟨a, h1a, h2a, h3a, h4a⟩
                        · by_cases haa : a = a0
                          · subst haa; exact False.elim (h1 ⟨hle, Or.inl ⟨h3a.symm, h4a⟩⟩)
                          · exact Or.inl ⟨a, by omega, h2a, h3a, h4a⟩
                        · by_cases haa : a = a0
                          · subst haa; exact False.elim (h1 ⟨hle, Or.inr (Or.inl ⟨h3a.symm, h4a⟩)⟩)
                          · exact Or.inr (Or.inl ⟨a, by omega, h2a, h3a, h4a⟩)
                        · by_cases haa : a = a0
                          · subst haa; exact False.elim (h1 ⟨hle, Or.inr (Or.inr ⟨h3a.symm, h4a⟩)⟩)
                          · exact Or.inr (Or.inr ⟨a, by omega, h2a, h3a, h4a⟩)
                    by_cases hc : i ≤ j ∧ ((∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                        (∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                        (∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false))
                    · rw [if_pos hc, if_pos (hiff3.mp hc)]
                    · rw [if_neg hc, if_neg (mt hiff3.mpr hc)]
                · intro r' _; dsimp [fg3T1]; by_cases hpa : p = supV.get a0
                  · subst hpa; simp [hno_a0, show ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = supV.get a0 from ⟨a0, Nat.le_refl a0, ha0_lt, rfl⟩]
                  · by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = p
                    · simp [hpa, hex, (hiff_a p hpa).mp hex]
                    · simp [hpa, hex, mt (hiff_a p hpa).mpr hex]
                · intro r' _; dsimp [fg3O21]; by_cases hpa : p = supV.get a0
                  · subst hpa; simp [hno_a0, show ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = supV.get a0 from ⟨a0, Nat.le_refl a0, ha0_lt, rfl⟩]
                  · by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = p
                    · simp [hpa, hex, (hiff_a p hpa).mp hex]
                    · simp [hpa, hex, mt (hiff_a p hpa).mpr hex]
                · intro s _; dsimp [fs4T1]; by_cases hpa : p = supV.get a0
                  · subst hpa; simp [hno_a0, show ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = supV.get a0 from ⟨a0, Nat.le_refl a0, ha0_lt, rfl⟩]
                  · by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = p
                    · simp [hpa, hex, (hiff_a p hpa).mp hex]
                    · simp [hpa, hex, mt (hiff_a p hpa).mpr hex]
                · intro s _; dsimp [fs4O21]; by_cases hpa : p = supV.get a0
                  · subst hpa; simp [hno_a0, show ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = supV.get a0 from ⟨a0, Nat.le_refl a0, ha0_lt, rfl⟩]
                  · by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = p
                    · simp [hpa, hex, (hiff_a p hpa).mp hex]
                    · simp [hpa, hex, mt (hiff_a p hpa).mpr hex]
                · intro s _; dsimp [fs4O31]; by_cases hpa : p = supV.get a0
                  · subst hpa; simp [hno_a0, show ∃ a, a0 ≤ a ∧ a < 8 ∧ supV.get a = supV.get a0 from ⟨a0, Nat.le_refl a0, ha0_lt, rfl⟩]
                  · by_cases hex : ∃ a, a0 + 1 ≤ a ∧ a < 8 ∧ supV.get a = p
                    · simp [hpa, hex, (hiff_a p hpa).mp hex]
                    · simp [hpa, hex, mt (hiff_a p hpa).mpr hex]
            -- Instantiate `hloopA` at `rem = 8, a0 = 0`!
            let st0 : BaseAcc := { st with
              m0Sh := st.m0Sh + Int.ofNat m0p.p - Int.ofNat m0p.n,
              gSh := addActiveDltsP2 d0_12 2 w12d_1pP activeDlts st.gSh,
              m0 := (addOutersDiagM0Qab d0_12 outerDlts st.m0 st.qab).1,
              qab := (addOutersDiagM0Qab d0_12 outerDlts st.m0 st.qab).2,
              g3Out3 := addActiveDltsP2 d0_12 8 w12d_1mP activeDlts st.g3Out3,
              s4Out4 := addActiveDltsP2 d0_12 16 w12d_2mP activeDlts st.s4Out4 }
            have hst'_eq' : buildSupLoopA supV f8 f12Lo f12Hi w12s_1pP w12s_0mP w12s_2pP
                h8_1m h8_2m h12s_1mLo h12s_1mHi h12s_2mLo h12s_2mHi activeDlts outerDlts 8 0 st0 = st' := by
              dsimp only [supV, f8, t12Lo, t12Hi, f12Lo, f12Hi, w12s_1pP, w12s_0mP, w12s_2pP, w12s_1mP, w12s_2mP,
                w12s_0pP, h8_1m, h8_2m, h12s_1mLo, h12s_1mHi, h12s_2mLo, h12s_2mHi, activeDlts, d0_8, d0_12, m0p, st0]
              exact hst'_eq
            rcases hloopA 8 0 (by omega) (B + 8 * 2 * 51200000000) (B + 4000000000000) st0
              (fun p => shellGSh R8L cI8HiNum envR8Max k0Num32 p + shellGSh R12L cI12HiNum envR12Max k0Num32 p +
                if !supL.contains p then shellGSh (supR8Vecs supL) cI8HiNum envR8Max k0Num32 p + shellGSh (supR12Vecs supL) cI12HiNum envR12Max k0Num32 p else 0)
              (fun i j => (if i ≤ j then shellM0 R8L cvv8LoNum envR8Min k0Num32 i j + shellM0 R12L cvv12LoNum envR12Min k0Num32 i j else 0) +
                if i ≤ j ∧ supL.contains i = false ∧ supL.contains j = false then
                  shellM0 (supR8Vecs supL) cvv8LoNum envR8Min k0Num32 i j + shellM0 (supR12Vecs supL) cvv12LoNum envR12Min k0Num32 i j else 0)
              (fun i j => (if i ≤ j then shellQab R8L cI8HiNum envR8Max k0Num32 i j + shellQab R12L cI12HiNum envR12Max k0Num32 i j else 0) +
                if i ≤ j ∧ supL.contains i = false ∧ supL.contains j = false then
                  shellQab (supR8Vecs supL) cI8HiNum envR8Max k0Num32 i j + shellQab (supR12Vecs supL) cI12HiNum envR12Max k0Num32 i j else 0)
              g3T g3O2 s4T s4O2 s4O3
              hgSh0
              (fun i hi => by
                by_cases hex : ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = i
                · rw [if_pos hex]; exact hm0_0 i hi
                · rw [if_neg hex]; exact SWAR16Repr_mono (by omega) (hm0_0 i hi))
              (fun i hi => by
                by_cases hex : ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = i
                · rw [if_pos hex]; exact hqab_0 i hi
                · rw [if_neg hex]; exact SWAR16Repr_mono (by omega) (hqab_0 i hi))
              (fun p q hp hq => by
                by_cases hex : ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p
                · rw [if_pos hex]; exact hg3T p q hp hq
                · rw [if_neg hex]; exact SWAR16Repr_mono (by omega) (hg3T p q hp hq))
              (fun p hp => by
                by_cases hex : ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p
                · rw [if_pos hex]; exact hg3O2 p hp
                · rw [if_neg hex]; exact SWAR16Repr_mono (by omega) (hg3O2 p hp))
              (fun p q r hp hq hr => by
                by_cases hex : ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p
                · rw [if_pos hex]; exact hs4T p q r hp hq hr
                · rw [if_neg hex]; exact SWAR16Repr_mono (by omega) (hs4T p q r hp hq hr))
              (fun p q hp hq => by
                by_cases hex : ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p
                · rw [if_pos hex]; exact hs4O2 p q hp hq
                · rw [if_neg hex]; exact SWAR16Repr_mono (by omega) (hs4O2 p q hp hq))
              (fun p hp => by
                by_cases hex : ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p
                · rw [if_pos hex]; exact hs4O3 p hp
                · rw [if_neg hex]; exact SWAR16Repr_mono (by omega) (hs4O3 p hp))
              with ⟨hm0sF, hg3o3F, hs4o4F, hgSF, hm0F, hqabF, hg3TF, hg3O2F, hs4TF, hs4O2F, hs4O3F⟩
            refine ⟨hr8_div4, hr12_div4, ?_⟩
            rw [← hst'_eq']
            unfold BaseAccRepr
            have h0ex : ∀ p, (∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p) ↔ supL.contains p = true := by
              intro p; rw [hsup_mem_iff p]; constructor
              · rintro ⟨a, _, ha, heq⟩; exact ⟨a, ha, heq⟩
              · rintro ⟨a, ha, heq⟩; exact ⟨a, Nat.zero_le a, ha, heq⟩
            refine ⟨by rw [hm0sF]; exact hm0Sh0, ?_, ?_, ?_, ?_, ?_⟩
            · -- `gSh`
              refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ hgSF)
              intro p _; unfold shellGSh; rw [foldl_add_int_append, foldl_add_int_append]
              rcases bool_false_or_true (supL.contains p) with hcp | hcp
              · have hno : ¬ ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p := fun h => by have := (h0ex p).mp h; rw [hcp] at this; cases this
                rw [hcp, if_neg hno]; simp only [Bool.not_false, ↓reduceIte, Int.add_zero]
                dsimp only [supL]; exact int_add4_swap _ _ _ _
              · have hyes : ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p := (h0ex p).mpr hcp
                rw [hcp, if_pos hyes]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, Int.add_zero]
                dsimp only [supL]; exact int_add4_swap _ _ _ _
            · -- `m0`
              intro i hi; refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hm0F i hi))
              intro j _; unfold shellM0; rw [foldl_add_int_append, foldl_add_int_append]
              by_cases hij : i ≤ j
              · rcases bool_false_or_true (supL.contains i) with hci | hci <;>
                rcases bool_false_or_true (supL.contains j) with hcj | hcj
                · have hno3 : ¬ (i ≤ j ∧ ((∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                      (∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                      (∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false))) := by
                    rintro ⟨_, ⟨a, _, ha, rfl, _⟩ | ⟨a, _, ha, rfl, _⟩ | ⟨a, _, ha, rfl, _⟩⟩
                    · have := hsup_get_in a ha; rw [hci] at this; cases this
                    · have := hsup_get_in a ha; rw [hci] at this; cases this
                    · have := hsup_get_in a ha; rw [hcj] at this; cases this
                  rw [if_pos hij, if_pos ⟨hij, hci, hcj⟩, if_neg hno3, if_pos hij, Int.add_zero]
                  dsimp only [supL]; exact int_add4_swap _ _ _ _
                · rcases (hsup_mem_iff j).mp hcj with ⟨a, ha, rfl⟩
                  have hyes : i ≤ supV.get a ∧ ((∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = i ∧ supL.contains (supV.get a) = true) ∨
                      (∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = i ∧ supL.contains (supV.get a) = false) ∨
                      (∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = supV.get a ∧ supL.contains i = false)) :=
                    ⟨hij, Or.inr (Or.inr ⟨a, Nat.zero_le a, ha, rfl, hci⟩)⟩
                  have hnf : ¬ (i ≤ supV.get a ∧ supL.contains i = false ∧ supL.contains (supV.get a) = false) := by
                    intro h; rw [hcj] at h; cases h.2.2
                  rw [if_pos hij, if_neg hnf, if_pos hyes, if_pos hij, Int.add_zero]
                  dsimp only [supL]; exact int_add4_swap _ _ _ _
                · rcases (hsup_mem_iff i).mp hci with ⟨a, ha, rfl⟩
                  have hyes : supV.get a ≤ j ∧ ((∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = supV.get a ∧ supL.contains j = true) ∨
                      (∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = supV.get a ∧ supL.contains j = false) ∨
                      (∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = j ∧ supL.contains (supV.get a) = false)) :=
                    ⟨hij, Or.inr (Or.inl ⟨a, Nat.zero_le a, ha, rfl, hcj⟩)⟩
                  have hnf : ¬ (supV.get a ≤ j ∧ supL.contains (supV.get a) = false ∧ supL.contains j = false) := by
                    intro h; rw [hci] at h; cases h.2.1
                  rw [if_pos hij, if_neg hnf, if_pos hyes, if_pos hij, Int.add_zero]
                  dsimp only [supL]; exact int_add4_swap _ _ _ _
                · rcases (hsup_mem_iff i).mp hci with ⟨a, ha, rfl⟩
                  have hyes : supV.get a ≤ j ∧ ((∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = supV.get a ∧ supL.contains j = true) ∨
                      (∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = supV.get a ∧ supL.contains j = false) ∨
                      (∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = j ∧ supL.contains (supV.get a) = false)) :=
                    ⟨hij, Or.inl ⟨a, Nat.zero_le a, ha, rfl, hcj⟩⟩
                  have hnf : ¬ (supV.get a ≤ j ∧ supL.contains (supV.get a) = false ∧ supL.contains j = false) := by
                    intro h; rw [hci] at h; cases h.2.1
                  rw [if_pos hij, if_neg hnf, if_pos hyes, if_pos hij, Int.add_zero]
                  dsimp only [supL]; exact int_add4_swap _ _ _ _
              · rw [if_neg hij, if_neg (fun h => hij h.1), if_neg (fun h => hij h.1), if_neg hij]; rfl
            · -- `qab`
              intro i hi; refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hqabF i hi))
              intro j _; unfold shellQab; rw [foldl_add_int_append, foldl_add_int_append]
              by_cases hij : i ≤ j
              · rcases bool_false_or_true (supL.contains i) with hci | hci <;>
                rcases bool_false_or_true (supL.contains j) with hcj | hcj
                · have hno3 : ¬ (i ≤ j ∧ ((∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = true) ∨
                      (∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = i ∧ supL.contains j = false) ∨
                      (∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = j ∧ supL.contains i = false))) := by
                    rintro ⟨_, ⟨a, _, ha, rfl, _⟩ | ⟨a, _, ha, rfl, _⟩ | ⟨a, _, ha, rfl, _⟩⟩
                    · have := hsup_get_in a ha; rw [hci] at this; cases this
                    · have := hsup_get_in a ha; rw [hci] at this; cases this
                    · have := hsup_get_in a ha; rw [hcj] at this; cases this
                  rw [if_pos hij, if_pos ⟨hij, hci, hcj⟩, if_neg hno3, if_pos hij, Int.add_zero]
                  dsimp only [supL]; exact int_add4_swap _ _ _ _
                · rcases (hsup_mem_iff j).mp hcj with ⟨a, ha, rfl⟩
                  have hyes : i ≤ supV.get a ∧ ((∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = i ∧ supL.contains (supV.get a) = true) ∨
                      (∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = i ∧ supL.contains (supV.get a) = false) ∨
                      (∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = supV.get a ∧ supL.contains i = false)) :=
                    ⟨hij, Or.inr (Or.inr ⟨a, Nat.zero_le a, ha, rfl, hci⟩)⟩
                  have hnf : ¬ (i ≤ supV.get a ∧ supL.contains i = false ∧ supL.contains (supV.get a) = false) := by
                    intro h; rw [hcj] at h; cases h.2.2
                  rw [if_pos hij, if_neg hnf, if_pos hyes, if_pos hij, Int.add_zero]
                  dsimp only [supL]; exact int_add4_swap _ _ _ _
                · rcases (hsup_mem_iff i).mp hci with ⟨a, ha, rfl⟩
                  have hyes : supV.get a ≤ j ∧ ((∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = supV.get a ∧ supL.contains j = true) ∨
                      (∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = supV.get a ∧ supL.contains j = false) ∨
                      (∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = j ∧ supL.contains (supV.get a) = false)) :=
                    ⟨hij, Or.inr (Or.inl ⟨a, Nat.zero_le a, ha, rfl, hcj⟩)⟩
                  have hnf : ¬ (supV.get a ≤ j ∧ supL.contains (supV.get a) = false ∧ supL.contains j = false) := by
                    intro h; rw [hci] at h; cases h.2.1
                  rw [if_pos hij, if_neg hnf, if_pos hyes, if_pos hij, Int.add_zero]
                  dsimp only [supL]; exact int_add4_swap _ _ _ _
                · rcases (hsup_mem_iff i).mp hci with ⟨a, ha, rfl⟩
                  have hyes : supV.get a ≤ j ∧ ((∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = supV.get a ∧ supL.contains j = true) ∨
                      (∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = supV.get a ∧ supL.contains j = false) ∨
                      (∃ a', 0 ≤ a' ∧ a' < 8 ∧ supV.get a' = j ∧ supL.contains (supV.get a) = false)) :=
                    ⟨hij, Or.inl ⟨a, Nat.zero_le a, ha, rfl, hcj⟩⟩
                  have hnf : ¬ (supV.get a ≤ j ∧ supL.contains (supV.get a) = false ∧ supL.contains j = false) := by
                    intro h; rw [hci] at h; cases h.2.1
                  rw [if_pos hij, if_neg hnf, if_pos hyes, if_pos hij, Int.add_zero]
                  dsimp only [supL]; exact int_add4_swap _ _ _ _
              · rw [if_neg hij, if_neg (fun h => hij h.1), if_neg (fun h => hij h.1), if_neg hij]; rfl
            · -- `g3` via `evalG3Fields_sup_exact`!
              let dT (p q r : Nat) : Int :=
                if decide (p ≤ q) && supL.contains p && supL.contains q && (decide (q ≤ r) || !supL.contains r) then G3Val p q r else 0
              let dO2 (p r : Nat) : Int := if supL.contains p && !supL.contains r then G3Val p r r else 0
              let dO3 (r : Nat) : Int := if !supL.contains r then G3Val r r r else 0
              refine ⟨fun p q r => g3T p q r + dT p q r, fun p r => g3O2 p r + dO2 p r, fun r => g3O3 r + dO3 r, ?_, ?_, ?_, ?_⟩
              · intro p q hp hq; refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hg3TF p q hp hq))
                intro r _; dsimp only [dT]; refine int_add_congr rfl ?_
                rcases bool_false_or_true (supL.contains p) with hcp | hcp
                · have hno : ¬ ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p := fun h => by have := (h0ex p).mp h; rw [hcp] at this; cases this
                  rw [if_neg hno, hcp]; simp
                · rw [if_pos ((h0ex p).mpr hcp), hcp]
                  cases hcq : supL.contains q <;> cases hcr : supL.contains r <;>
                    by_cases h1 : p ≤ q <;> by_cases h2 : q ≤ r <;> simp [h1, h2]
              · intro p hp; refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hg3O2F p hp))
                intro r _; dsimp only [dO2]; refine int_add_congr rfl ?_
                rcases bool_false_or_true (supL.contains p) with hcp | hcp
                · have hno : ¬ ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p := fun h => by have := (h0ex p).mp h; rw [hcp] at this; cases this
                  rw [if_neg hno, hcp]; simp
                · rw [if_pos ((h0ex p).mpr hcp), hcp]; simp
              · rw [hg3o3F]; exact hg3O3_0
              · intro a i j ha hi hj
                rw [evalG3Fields_add, hg3Ev a i j ha hi hj, evalG3Fields_sup_exact supL.contains G3Val hG3_sym hG3_zero2 a i j]
                dsimp only [G3Val, supL]; unfold shellG3; rw [foldl_add_int_append, foldl_add_int_append]
                exact int_add4_swap _ _ _ _
            · -- `s4` via `evalS4Fields_sup_exact`!
              let dT (p q r s : Nat) : Int :=
                if decide (p ≤ q) && decide (q ≤ r) && supL.contains p && supL.contains q && supL.contains r && (decide (r ≤ s) || !supL.contains s) then S4Val p q r s else 0
              let dO2 (p q s : Nat) : Int := if decide (p ≤ q) && supL.contains p && supL.contains q && !supL.contains s then S4Val p q s s else 0
              let dO3 (p s : Nat) : Int := if supL.contains p && !supL.contains s then S4Val p s s s else 0
              let dO4 (s : Nat) : Int := if !supL.contains s then S4Val s s s s else 0
              refine ⟨fun p q r s => s4T p q r s + dT p q r s, fun p q s => s4O2 p q s + dO2 p q s,
                      fun p s => s4O3 p s + dO3 p s, fun s => s4O4 s + dO4 s, ?_, ?_, ?_, ?_, ?_⟩
              · intro p q r hp hq hr; refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hs4TF p q r hp hq hr))
                intro s _; dsimp only [dT]; refine int_add_congr rfl ?_
                rcases bool_false_or_true (supL.contains p) with hcp | hcp
                · have hno : ¬ ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p := fun h => by have := (h0ex p).mp h; rw [hcp] at this; cases this
                  rw [if_neg hno, hcp]; simp
                · rw [if_pos ((h0ex p).mpr hcp), hcp]
                  cases hcq : supL.contains q <;> cases hcr : supL.contains r <;> cases hcs : supL.contains s <;>
                    by_cases h1 : p ≤ q <;> by_cases h2 : q ≤ r <;> by_cases h3 : r ≤ s <;> simp [h1, h2, h3]
              · intro p q hp hq; refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hs4O2F p q hp hq))
                intro s _; dsimp only [dO2]; refine int_add_congr rfl ?_
                rcases bool_false_or_true (supL.contains p) with hcp | hcp
                · have hno : ¬ ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p := fun h => by have := (h0ex p).mp h; rw [hcp] at this; cases this
                  rw [if_neg hno, hcp]; simp
                · rw [if_pos ((h0ex p).mpr hcp), hcp]; cases hcq : supL.contains q <;> by_cases h1 : p ≤ q <;> simp [h1]
              · intro p hp; refine SWAR16Repr_mono (by omega) (SWAR16Repr_congr ?_ (hs4O3F p hp))
                intro s _; dsimp only [dO3]; refine int_add_congr rfl ?_
                rcases bool_false_or_true (supL.contains p) with hcp | hcp
                · have hno : ¬ ∃ a, 0 ≤ a ∧ a < 8 ∧ supV.get a = p := fun h => by have := (h0ex p).mp h; rw [hcp] at this; cases this
                  rw [if_neg hno, hcp]; simp
                · rw [if_pos ((h0ex p).mpr hcp), hcp]; simp
              · rw [hs4o4F]; exact hs4O4_0
              · intro a b i j ha hb hi hj
                rw [evalS4Fields_add, hs4Ev a b i j ha hb hi hj, evalS4Fields_sup_exact supL.contains S4Val hS4_sym hS4_zero2 a b i j]
                dsimp only [S4Val, supL]; unfold shellS4; rw [foldl_add_int_append, foldl_add_int_append]
                exact int_add4_swap _ _ _ _
  | [] => simp [isValidSup] at hsup
  | [_] => simp [isValidSup] at hsup
  | [_, _] => simp [isValidSup] at hsup
  | [_, _, _] => simp [isValidSup] at hsup
  | [_, _, _, _] => simp [isValidSup] at hsup
  | [_, _, _, _, _] => simp [isValidSup] at hsup
  | [_, _, _, _, _, _] => simp [isValidSup] at hsup
  | [_, _, _, _, _, _, _] => simp [isValidSup] at hsup
  | _ :: _ :: _ :: _ :: _ :: _ :: _ :: _ :: _ :: _ => simp [isValidSup] at hsup

private theorem foldlOpt_buildSupportCombined_spec (k0Num32 : Vec16I) (sups : List (List Nat))
    (hvalid : ∀ s ∈ sups, isValidSup s = true)
    (B : Nat) (st st' : BaseAcc) (R8L R12L : List Vec16I)
    (hst : BaseAccRepr B st R8L R12L k0Num32)
    (hfold : foldlOpt (buildSupportCombined k0Num32) sups st = some st') :
    (∀ v ∈ sups.flatMap supR8Vecs, (dot16 v k0Num32) % 4 = 0) ∧
    (∀ v ∈ sups.flatMap supR12Vecs, (dot16 v k0Num32) % 4 = 0) ∧
    BaseAccRepr (B + sups.length * 250000000000000) st'
      (R8L ++ sups.flatMap supR8Vecs) (R12L ++ sups.flatMap supR12Vecs) k0Num32 := by
  induction sups generalizing B st R8L R12L with
  | nil =>
    unfold foldlOpt at hfold; injection hfold with he; subst he
    refine ⟨by simp, by simp, ?_⟩; simpa using hst
  | cons sup tl ih =>
    unfold foldlOpt at hfold
    cases h1 : buildSupportCombined k0Num32 st sup with
    | none => rw [h1] at hfold; cases hfold
    | some st1 =>
      rw [h1] at hfold
      rcases buildSupportCombined_spec (hvalid sup (List.mem_cons_self ..)) hst h1 with ⟨hd8, hd12, hst1⟩
      rcases ih (fun s hs => hvalid s (List.mem_cons_of_mem _ hs)) _ st1 _ _ hst1 hfold with ⟨ht8, ht12, hst'⟩
      refine ⟨?_, ?_, ?_⟩
      · intro v hv; simp only [List.flatMap_cons, List.mem_append] at hv
        rcases hv with h | h; exact hd8 v h; exact ht8 v h
      · intro v hv; simp only [List.flatMap_cons, List.mem_append] at hv
        rcases hv with h | h; exact hd12 v h; exact ht12 v h
      · simp only [List.flatMap_cons, List.length_cons]
        rw [List.append_assoc, List.append_assoc] at hst'
        have hB : B + 250000000000000 + tl.length * 250000000000000 = B + (tl.length + 1) * 250000000000000 := by
          rw [Nat.succ_mul]; omega
        rw [hB] at hst'; exact hst'

/-- **Theorem `assembleBaseBlocks34FWHT_spec`:**
    Pure-`Init` end-to-end equivalence between the 30-support 4-quarter SWAR FWHT assembly
    `assembleBaseBlocks34FWHT` and the brute-force `bw16R8Half` (`2,160`) + `bw16R12Half` (`30,720`)
    shell moment sums! -/
theorem assembleBaseBlocks34FWHT_spec {k0Num32 : Vec16I} {base : BaseBlocks34}
    (h : assembleBaseBlocks34FWHT k0Num32 = some base) :
    (∀ v ∈ bw16R8Half, (dot16 v k0Num32) % 4 = 0) ∧
    (∀ v ∈ bw16R12Half, (dot16 v k0Num32) % 4 = 0) ∧
    base.m0Sh = shellM0Sh bw16R8Half cI8HiNum envR8Max k0Num32 + shellM0Sh bw16R12Half cI12HiNum envR12Max k0Num32 ∧
    (∀ a, a < 16 → base.gSh.getNat a = shellGSh bw16R8Half cI8HiNum envR8Max k0Num32 a + shellGSh bw16R12Half cI12HiNum envR12Max k0Num32 a) ∧
    (∀ a b, a < 16 → b < 16 → base.getQab a b = shellQab bw16R8Half cI8HiNum envR8Max k0Num32 a b + shellQab bw16R12Half cI12HiNum envR12Max k0Num32 a b) ∧
    (∀ i j, i < 16 → j < 16 → base.getM0 i j = shellM0 bw16R8Half cvv8LoNum envR8Min k0Num32 i j + shellM0 bw16R12Half cvv12LoNum envR12Min k0Num32 i j) ∧
    (∀ a i j, a < 16 → i < 16 → j < 16 → base.getG3 a i j = shellG3 bw16R8Half cvv8LoNum envR8Min k0Num32 a i j + shellG3 bw16R12Half cvv12LoNum envR12Min k0Num32 a i j) ∧
    (∀ a b i j, a < 16 → b < 16 → i < 16 → j < 16 → base.getS4 a b i j = shellS4 bw16R8Half cvv8LoNum envR8Min k0Num32 a b i j + shellS4 bw16R12Half cvv12LoNum envR12Min k0Num32 a b i j) := by
  unfold assembleBaseBlocks34FWHT at h
  cases hp0 : assembleBasePart0 k0Num32 with | none => simp [hp0] at h | some b0 =>
  cases hp1 : assembleBasePart1 k0Num32 with | none => simp [hp0, hp1] at h | some b1 =>
  cases hp2 : assembleBasePart2 k0Num32 with | none => simp [hp0, hp1, hp2] at h | some b2 =>
  cases hp3 : assembleBasePart3 k0Num32 with | none => simp [hp0, hp1, hp2, hp3] at h | some b3 =>
  simp only [hp0, hp1, hp2, hp3] at h; injection h with hbase_eq; subst hbase_eq
  let s0 := rm14Weight8Supports.take 6
  let s1 := (rm14Weight8Supports.drop 6).take 8
  let s2 := (rm14Weight8Supports.drop 14).take 8
  let s3 := rm14Weight8Supports.drop 22
  have hs_val : (∀ s ∈ s0, isValidSup s = true) ∧ (∀ s ∈ s1, isValidSup s = true) ∧
      (∀ s ∈ s2, isValidSup s = true) ∧ (∀ s ∈ s3, isValidSup s = true) := by
    have hsp := rm14Weight8Supports_split4
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro s hs; exact rm14Weight8Supports_valid s (by rw [← hsp]; simp [s0, hs])
    · intro s hs; exact rm14Weight8Supports_valid s (by rw [← hsp]; simp [s1, hs])
    · intro s hs; exact rm14Weight8Supports_valid s (by rw [← hsp]; simp [s2, hs])
    · intro s hs; exact rm14Weight8Supports_valid s (by rw [← hsp]; simp [s3, hs])
  have hslen : s0.length = 6 ∧ s1.length = 8 ∧ s2.length = 8 ∧ s3.length = 8 := by decide +kernel
  -- Part 0:
  unfold assembleBasePart0 at hp0
  cases hr8p : buildR8PairsLoopI k0Num32 16 BaseAcc.empty with | none => simp [hr8p] at hp0 | some stP =>
  rw [hr8p] at hp0
  cases hf0 : foldlOpt (buildSupportCombined k0Num32) s0 stP with | none => simp [s0] at hf0; simp [hf0] at hp0 | some st0 =>
  simp only [show rm14Weight8Supports.take 6 = s0 from rfl, hf0] at hp0; injection hp0 with hb0; subst hb0
  rcases buildR8PairsLoopI_spec hr8p with ⟨hdp, hstP⟩
  rcases foldlOpt_buildSupportCombined_spec k0Num32 s0 hs_val.1 _ stP st0 bw16R8Pairs [] hstP hf0 with ⟨hd8_0, hd12_0, hst0⟩
  have hB0 : 512 * 5000000000000 + s0.length * 250000000000000 < sh56_1 := by rw [hslen.1]; decide +kernel
  have hu0 := BaseAccRepr_unpack hst0 hB0
  -- Part 1:
  unfold assembleBasePart1 at hp1
  cases hf1 : foldlOpt (buildSupportCombined k0Num32) s1 BaseAcc.empty with | none => simp [s1] at hf1; simp [hf1] at hp1 | some st1 =>
  simp only [show (rm14Weight8Supports.drop 6).take 8 = s1 from rfl, hf1] at hp1; injection hp1 with hb1; subst hb1
  rcases foldlOpt_buildSupportCombined_spec k0Num32 s1 hs_val.2.1 0 BaseAcc.empty st1 [] [] (BaseAccRepr_empty k0Num32) hf1 with ⟨hd8_1, hd12_1, hst1⟩
  have hB1 : 0 + s1.length * 250000000000000 < sh56_1 := by rw [hslen.2.1]; decide +kernel
  have hu1 := BaseAccRepr_unpack hst1 hB1
  -- Part 2:
  unfold assembleBasePart2 at hp2
  cases hf2 : foldlOpt (buildSupportCombined k0Num32) s2 BaseAcc.empty with | none => simp [s2] at hf2; simp [hf2] at hp2 | some st2 =>
  simp only [show (rm14Weight8Supports.drop 14).take 8 = s2 from rfl, hf2] at hp2; injection hp2 with hb2; subst hb2
  rcases foldlOpt_buildSupportCombined_spec k0Num32 s2 hs_val.2.2.1 0 BaseAcc.empty st2 [] [] (BaseAccRepr_empty k0Num32) hf2 with ⟨hd8_2, hd12_2, hst2⟩
  have hB2 : 0 + s2.length * 250000000000000 < sh56_1 := by rw [hslen.2.2.1]; decide +kernel
  have hu2 := BaseAccRepr_unpack hst2 hB2
  -- Part 3:
  unfold assembleBasePart3 at hp3
  cases hf3 : foldlOpt (buildSupportCombined k0Num32) s3 BaseAcc.empty with | none => simp [s3] at hf3; simp [hf3] at hp3 | some st3 =>
  simp only [show rm14Weight8Supports.drop 22 = s3 from rfl, hf3] at hp3; injection hp3 with hb3; subst hb3
  rcases foldlOpt_buildSupportCombined_spec k0Num32 s3 hs_val.2.2.2 0 BaseAcc.empty st3 [] [] (BaseAccRepr_empty k0Num32) hf3 with ⟨hd8_3, hd12_3, hst3⟩
  have hB3 : 0 + s3.length * 250000000000000 < sh56_1 := by rw [hslen.2.2.2]; decide +kernel
  have hu3 := BaseAccRepr_unpack hst3 hB3
  -- Combine all 4 slices using `rm14Weight8Supports_split4`!
  have hr8_eq : bw16R8Half = ((bw16R8Pairs ++ s0.flatMap supR8Vecs) ++ s1.flatMap supR8Vecs) ++
      (s2.flatMap supR8Vecs ++ s3.flatMap supR8Vecs) := by
    have h1 : bw16R8Half = bw16R8Pairs ++ rm14Weight8Supports.flatMap supR8Vecs := rfl
    rw [h1, ← rm14Weight8Supports_split4]
    simp only [List.flatMap_append, List.append_assoc]; rfl
  have hr12_eq : bw16R12Half = (s0.flatMap supR12Vecs ++ s1.flatMap supR12Vecs) ++
      (s2.flatMap supR12Vecs ++ s3.flatMap supR12Vecs) := by
    have h1 : bw16R12Half = rm14Weight8Supports.flatMap supR12Vecs := rfl
    rw [h1, ← rm14Weight8Supports_split4]
    simp only [List.flatMap_append, List.append_assoc]; rfl
  simp only [List.nil_append] at hu0 hu1 hu2 hu3
  have ha01 := addBaseBlocks34_get_all st0.unpack st1.unpack
  have ha23 := addBaseBlocks34_get_all st2.unpack st3.unpack
  have haAll := addBaseBlocks34_get_all (addBaseBlocks34 st0.unpack st1.unpack) (addBaseBlocks34 st2.unpack st3.unpack)
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro v hv; rw [hr8_eq] at hv; simp only [List.mem_append] at hv
    rcases hv with ((h | h) | h) | (h | h)
    · exact hdp v h
    · exact hd8_0 v h
    · exact hd8_1 v h
    · exact hd8_2 v h
    · exact hd8_3 v h
  · intro v hv; rw [hr12_eq] at hv; simp only [List.mem_append] at hv
    rcases hv with (h | h) | (h | h)
    · exact hd12_0 v h
    · exact hd12_1 v h
    · exact hd12_2 v h
    · exact hd12_3 v h
  · rw [haAll.1, ha01.1, ha23.1, hu0.1, hu1.1, hu2.1, hu3.1, hr8_eq, hr12_eq]
    unfold shellM0Sh; simp only [foldl_add_int_append]; exact int_add9_rearr _ _ _ _ _ _ _ _ _
  · intro a ha
    rw [haAll.2.1 a ha, ha01.2.1 a ha, ha23.2.1 a ha, hu0.2.1 a ha, hu1.2.1 a ha, hu2.2.1 a ha, hu3.2.1 a ha, hr8_eq, hr12_eq]
    unfold shellGSh; simp only [foldl_add_int_append]; exact int_add9_rearr _ _ _ _ _ _ _ _ _
  · intro a b ha hb
    rw [haAll.2.2.2.1 a b ha hb, ha01.2.2.2.1 a b ha hb, ha23.2.2.2.1 a b ha hb,
        hu0.2.2.1 a b ha hb, hu1.2.2.1 a b ha hb, hu2.2.2.1 a b ha hb, hu3.2.2.1 a b ha hb, hr8_eq, hr12_eq]
    unfold shellQab; simp only [foldl_add_int_append]; exact int_add9_rearr _ _ _ _ _ _ _ _ _
  · intro i j hi hj
    rw [haAll.2.2.1 i j hi hj, ha01.2.2.1 i j hi hj, ha23.2.2.1 i j hi hj,
        hu0.2.2.2.1 i j hi hj, hu1.2.2.2.1 i j hi hj, hu2.2.2.2.1 i j hi hj, hu3.2.2.2.1 i j hi hj, hr8_eq, hr12_eq]
    unfold shellM0; simp only [foldl_add_int_append]; exact int_add9_rearr _ _ _ _ _ _ _ _ _
  · intro a i j ha hi hj
    rw [haAll.2.2.2.2.1 a i j ha hi hj, ha01.2.2.2.2.1 a i j ha hi hj, ha23.2.2.2.2.1 a i j ha hi hj,
        hu0.2.2.2.2.1 a i j ha hi hj, hu1.2.2.2.2.1 a i j ha hi hj, hu2.2.2.2.2.1 a i j ha hi hj, hu3.2.2.2.2.1 a i j ha hi hj, hr8_eq, hr12_eq]
    unfold shellG3; simp only [foldl_add_int_append]; exact int_add9_rearr _ _ _ _ _ _ _ _ _
  · intro a b i j ha hb hi hj
    rw [haAll.2.2.2.2.2 a b i j ha hb hi hj, ha01.2.2.2.2.2 a b i j ha hb hi hj, ha23.2.2.2.2.2 a b i j ha hb hi hj,
        hu0.2.2.2.2.2 a b i j ha hb hi hj, hu1.2.2.2.2.2 a b i j ha hb hi hj, hu2.2.2.2.2.2 a b i j ha hb hi hj, hu3.2.2.2.2.2 a b i j ha hb hi hj, hr8_eq, hr12_eq]
    unfold shellS4; simp only [foldl_add_int_append]; exact int_add9_rearr _ _ _ _ _ _ _ _ _

end BW16Half2
