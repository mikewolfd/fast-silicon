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
private def sort4ABLe (a b c d : Nat) : Nat × Nat × Nat × Nat :=
  let (x2, x3) := sort2 c d
  let (y0, y2) := sort2 a x2
  let (y1, y3) := sort2 b x3
  let (z1, z2) := sort2 y1 y2
  (y0, z1, z2, y3)

/-- Toggle single bit `b = 2^d` in `m` in O(1) native `Nat` arithmetic (ZERO `Nat.xor`!). -/
private def flipBit (m b : Nat) : Nat :=
  if (m / b) % 2 == 0 then m + b else m - b

private def bit8 (idx : Nat) : Nat :=
  match idx with
  | 0 => 1 | 1 => 2 | 2 => 4 | 3 => 8
  | 4 => 16 | 5 => 32 | 6 => 64 | _ => 128

private def zeroVec16I : Vec16I := ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩

private def vec16IntToVec16I (v : Vec16 Int) : Vec16I :=
  ⟨v.e0, v.e1, v.e2, v.e3, v.e4, v.e5, v.e6, v.e7,
   v.e8, v.e9, v.e10, v.e11, v.e12, v.e13, v.e14, v.e15⟩

/-! ### 2. SWAR-8 (56-bit Kronecker phase lanes) & SWAR-16 (56-bit coordinate lanes) Primitives -/

private structure P2 where
  p : Nat
  n : Nat

private def negP2 (x : P2) : P2 := ⟨x.n, x.p⟩
private def addP2 (a b : P2) : P2 := ⟨a.p + b.p, a.n + b.n⟩
private def cancelP2 (x : P2) : P2 := ⟨x.p - x.n, x.n - x.p⟩

private def sh56_0  : Nat := 1
private def sh56_1  : Nat := Nat.pow 2 56
private def sh56_2  : Nat := Nat.pow 2 112
private def sh56_3  : Nat := Nat.pow 2 168
private def sh56_4  : Nat := Nat.pow 2 224
private def sh56_5  : Nat := Nat.pow 2 280
private def sh56_6  : Nat := Nat.pow 2 336
private def sh56_7  : Nat := Nat.pow 2 392
private def sh56_8  : Nat := Nat.pow 2 448
private def sh56_9  : Nat := Nat.pow 2 504
private def sh56_10 : Nat := Nat.pow 2 560
private def sh56_11 : Nat := Nat.pow 2 616
private def sh56_12 : Nat := Nat.pow 2 672
private def sh56_13 : Nat := Nat.pow 2 728
private def sh56_14 : Nat := Nat.pow 2 784
private def sh56_15 : Nat := Nat.pow 2 840

private def sh56 (r : Nat) : Nat :=
  match r with
  | 0 => sh56_0   | 1 => sh56_1   | 2 => sh56_2   | 3 => sh56_3
  | 4 => sh56_4   | 5 => sh56_5   | 6 => sh56_6   | 7 => sh56_7
  | 8 => sh56_8   | 9 => sh56_9   | 10 => sh56_10 | 11 => sh56_11
  | 12 => sh56_12 | 13 => sh56_13 | 14 => sh56_14 | _ => sh56_15

private def lane56 (r : Nat) : Nat :=
  match r with
  | 0 => sh56_0 | 1 => sh56_1 | 2 => sh56_2 | 3 => sh56_3
  | 4 => sh56_4 | 5 => sh56_5 | 6 => sh56_6 | _ => sh56_7

abbrev SWAR16 := Nat × Nat

private def swar16Zero : SWAR16 := (0, 0)

private def swar16Add : SWAR16 → Nat → Int → SWAR16
  | (p, n), r, v =>
    match v with
    | Int.ofNat 0 => (p, n)
    | Int.ofNat k => (p + k * sh56 r, n)
    | Int.negSucc k => (p, n + (k + 1) * sh56 r)

private def swar16AddP2 : SWAR16 → Nat → P2 → SWAR16
  | (p, n), r, v =>
    let s := sh56 r
    (p + v.p * s, n + v.n * s)

private def swar16AddMaskP2 : SWAR16 → Nat → Nat → P2 → SWAR16
  | (p, n), mask, scale, v =>
    (p + (scale * v.p) * mask, n + (scale * v.n) * mask)

private def swar16LaneDiff (p n : Nat) : Int :=
  Int.ofNat p - Int.ofNat n

/-- Flat 1-step unpack of 16 56-bit lanes `(pos, neg)` into a flat `Vec16I` (short-circuits `(0, 0)`!). -/
private def swar16ToVec16I (pn : SWAR16) : Vec16I :=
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
private def packW8Rev (w : Vec8 Int) : P2 :=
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
private def dotKronCancel (x wRev : P2) : P2 :=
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

private def mkSignsR8 (b t : Nat) (prod : Int) (acc : List (Nat × Int)) : List Nat → List (Nat × Int)
  | [] => acc
  | [i7] => (i7, prod) :: acc
  | i :: rest =>
    if t == 0 then
      mkSignsR8 b 1 prod ((i, 1) :: acc) rest
    else
      let st : Int := if (b / (2 ^ (t - 1))) % 2 == 1 then -1 else 1
      mkSignsR8 b (t + 1) (prod * st) ((i, st) :: acc) rest

private def mkSignsR12 (b t : Nat) (prod : Int) (acc : List (Nat × Int)) : List Nat → List (Nat × Int)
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

private def fwht8 (v : Vec8 P2) : Vec8 P2 :=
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

private def addVec8P2 (a b : Vec8 P2) : Vec8 P2 :=
  ⟨⟨a.e0.p + b.e0.p, a.e0.n + b.e0.n⟩, ⟨a.e1.p + b.e1.p, a.e1.n + b.e1.n⟩,
   ⟨a.e2.p + b.e2.p, a.e2.n + b.e2.n⟩, ⟨a.e3.p + b.e3.p, a.e3.n + b.e3.n⟩,
   ⟨a.e4.p + b.e4.p, a.e4.n + b.e4.n⟩, ⟨a.e5.p + b.e5.p, a.e5.n + b.e5.n⟩,
   ⟨a.e6.p + b.e6.p, a.e6.n + b.e6.n⟩, ⟨a.e7.p + b.e7.p, a.e7.n + b.e7.n⟩⟩

private def subVec8P2 (a b : Vec8 P2) : Vec8 P2 :=
  ⟨⟨a.e0.p + b.e0.n, a.e0.n + b.e0.p⟩, ⟨a.e1.p + b.e1.n, a.e1.n + b.e1.p⟩,
   ⟨a.e2.p + b.e2.n, a.e2.n + b.e2.p⟩, ⟨a.e3.p + b.e3.n, a.e3.n + b.e3.p⟩,
   ⟨a.e4.p + b.e4.n, a.e4.n + b.e4.p⟩, ⟨a.e5.p + b.e5.n, a.e5.n + b.e5.p⟩,
   ⟨a.e6.p + b.e6.n, a.e6.n + b.e6.p⟩, ⟨a.e7.p + b.e7.n, a.e7.n + b.e7.p⟩⟩

private def fwht64 (m : Vec8 (Vec8 P2)) : Vec8 (Vec8 P2) :=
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

private def add64 (a b : Vec8 (Vec8 P2)) : Vec8 (Vec8 P2) :=
  ⟨addVec8P2 a.e0 b.e0, addVec8P2 a.e1 b.e1, addVec8P2 a.e2 b.e2, addVec8P2 a.e3 b.e3,
   addVec8P2 a.e4 b.e4, addVec8P2 a.e5 b.e5, addVec8P2 a.e6 b.e6, addVec8P2 a.e7 b.e7⟩

private def sub64 (a b : Vec8 (Vec8 P2)) : Vec8 (Vec8 P2) :=
  ⟨subVec8P2 a.e0 b.e0, subVec8P2 a.e1 b.e1, subVec8P2 a.e2 b.e2, subVec8P2 a.e3 b.e3,
   subVec8P2 a.e4 b.e4, subVec8P2 a.e5 b.e5, subVec8P2 a.e6 b.e6, subVec8P2 a.e7 b.e7⟩

private def mapVec8P2 (wRev : P2) (v : Vec8 P2) : Vec8 P2 :=
  ⟨dotKronCancel v.e0 wRev, dotKronCancel v.e1 wRev, dotKronCancel v.e2 wRev, dotKronCancel v.e3 wRev,
   dotKronCancel v.e4 wRev, dotKronCancel v.e5 wRev, dotKronCancel v.e6 wRev, dotKronCancel v.e7 wRev⟩

private def map64Dot (wRev : P2) (m : Vec8 (Vec8 P2)) : Vec8 (Vec8 P2) :=
  ⟨mapVec8P2 wRev m.e0, mapVec8P2 wRev m.e1, mapVec8P2 wRev m.e2, mapVec8P2 wRev m.e3,
   mapVec8P2 wRev m.e4, mapVec8P2 wRev m.e5, mapVec8P2 wRev m.e6, mapVec8P2 wRev m.e7⟩

def phaseIdx8Nat (dot : Int) : Option Nat :=
  let m := ((dot % 32) + 32) % 32
  if m % 4 == 0 then some (m / 4).toNat else none

private def mkRow8Phase (base kA kB kC kLast : Int) : Option (Vec8 P2) :=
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

private def buildMat64Phase (s0 kA kB kC kD kE kF kLast : Int) : Option (Vec8 (Vec8 P2)) :=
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

private def mkWeightVec8 (f : Fin 8 → Int) : Vec8 Int :=
  ⟨f ⟨0, by decide⟩, f ⟨1, by decide⟩, f ⟨2, by decide⟩, f ⟨3, by decide⟩,
   f ⟨4, by decide⟩, f ⟨5, by decide⟩, f ⟨6, by decide⟩, f ⟨7, by decide⟩⟩

private def w8_0m  : Vec8 Int := mkWeightVec8 fun r => cvv8LoNum  * (envR8Min r).d0
private def w8_1m  : Vec8 Int := mkWeightVec8 fun r => cvv8LoNum  * (envR8Min r).d1
private def w8_2m  : Vec8 Int := mkWeightVec8 fun r => cvv8LoNum  * (envR8Min r).d2
private def w8_0p  : Vec8 Int := mkWeightVec8 fun r => cI8HiNum   * (envR8Max r).d0
private def w8_1p  : Vec8 Int := mkWeightVec8 fun r => cI8HiNum   * (envR8Max r).d1
private def w8_2p  : Vec8 Int := mkWeightVec8 fun r => cI8HiNum   * (envR8Max r).d2

private def w12_0m : Vec8 Int := mkWeightVec8 fun r => cvv12LoNum * (envR12Min r).d0
private def w12_1m : Vec8 Int := mkWeightVec8 fun r => cvv12LoNum * (envR12Min r).d1
private def w12_2m : Vec8 Int := mkWeightVec8 fun r => cvv12LoNum * (envR12Min r).d2
private def w12_0p : Vec8 Int := mkWeightVec8 fun r => cI12HiNum  * (envR12Max r).d0
private def w12_1p : Vec8 Int := mkWeightVec8 fun r => cI12HiNum  * (envR12Max r).d1
private def w12_2p : Vec8 Int := mkWeightVec8 fun r => cI12HiNum  * (envR12Max r).d2

private def w8_0mP : P2 := packW8Rev w8_0m
private def w8_1mP : P2 := packW8Rev w8_1m
private def w8_2mP : P2 := packW8Rev w8_2m
private def w8_0pP : P2 := packW8Rev w8_0p
private def w8_1pP : P2 := packW8Rev w8_1p
private def w8_2pP : P2 := packW8Rev w8_2p

private def shiftVec8 (w : Vec8 Int) (dlt : Nat) : Vec8 Int :=
  ⟨w.get (dlt % 8), w.get ((1 + dlt) % 8), w.get ((2 + dlt) % 8), w.get ((3 + dlt) % 8),
   w.get ((4 + dlt) % 8), w.get ((5 + dlt) % 8), w.get ((6 + dlt) % 8), w.get ((7 + dlt) % 8)⟩

private def sumShiftedVec8P2 (w : Vec8 Int) (cnt : Vec8 Nat) : P2 :=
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

private def evalMat64R8 (m : Vec8 (Vec8 P2)) (mask8 : Nat) : P2 :=
  let m6 := (mask8 / 2) % 64
  let idx := if (mask8 / 128) % 2 == 1 then 63 - m6 else m6
  (m.get (idx / 8)).get (idx % 8)

private def evalMat128R12 (lo hi : Vec8 (Vec8 P2)) (mask8 : Nat) : P2 :=
  let m7 := mask8 % 128
  if (mask8 / 128) % 2 == 1 then
    let idx := 127 - m7
    let v := if idx / 64 == 0 then (lo.get (idx / 8)).get (idx % 8) else (hi.get ((idx - 64) / 8)).get (idx % 8)
    negP2 v
  else
    if m7 / 64 == 0 then (lo.get (m7 / 8)).get (m7 % 8) else (hi.get ((m7 - 64) / 8)).get (m7 % 8)

private structure BaseAcc where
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

private def BaseAcc.empty : BaseAcc :=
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

private theorem vec16I_beq_eq (a b : Vec16I) (h : a.beq b = true) : a = b := by
  cases a; cases b
  simp only [Vec16I.beq, Bool.and_eq_true, beq_iff_eq] at h
  simp [h]

private def vec16Beq {α : Type} (eq : α → α → Bool) (a b : Vec16 α) : Bool :=
  (((eq a.e0 b.e0 && eq a.e1 b.e1) && (eq a.e2 b.e2 && eq a.e3 b.e3)) &&
   ((eq a.e4 b.e4 && eq a.e5 b.e5) && (eq a.e6 b.e6 && eq a.e7 b.e7))) &&
  (((eq a.e8 b.e8 && eq a.e9 b.e9) && (eq a.e10 b.e10 && eq a.e11 b.e11)) &&
   ((eq a.e12 b.e12 && eq a.e13 b.e13) && (eq a.e14 b.e14 && eq a.e15 b.e15)))

private theorem vec16Beq_eq {α : Type} (eq : α → α → Bool)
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

private def PB_BIAS_NAT : Nat := Nat.pow 2 55
private def PB_BIAS3_NAT : Nat := 3 * PB_BIAS_NAT
private def PB_BIAS_INT : Int := Int.ofNat PB_BIAS_NAT

private def unpackVec16I56 (w : Nat) : Vec16I :=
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

private def laneVal56_0 (w : Nat) : Nat :=
  if w == 0 then PB_BIAS_NAT else w % sh56_1

private def laneVal56 (w d : Nat) : Nat :=
  if w == 0 then PB_BIAS_NAT else (w / d) % sh56_1

private def laneVal56Top (w : Nat) : Nat :=
  if w == 0 then PB_BIAS_NAT else w / sh56_15

private def eqLaneSum4_0 (w0 w1 w2 w3 wF : Nat) : Bool :=
  (laneVal56_0 w0 + laneVal56_0 w1) + (laneVal56_0 w2 + laneVal56_0 w3) ==
  laneVal56_0 wF + PB_BIAS3_NAT

private def eqLaneSum4 (w0 w1 w2 w3 wF d : Nat) : Bool :=
  (laneVal56 w0 d + laneVal56 w1 d) + (laneVal56 w2 d + laneVal56 w3 d) ==
  laneVal56 wF d + PB_BIAS3_NAT

private def eqLaneSum4Top (w0 w1 w2 w3 wF : Nat) : Bool :=
  (laneVal56Top w0 + laneVal56Top w1) + (laneVal56Top w2 + laneVal56Top w3) ==
  laneVal56Top wF + PB_BIAS3_NAT

/-- Pure-`Nat` zero-short-circuiting 4-way packed sum equality (`0` `Int` allocations!). -/
private def eqSum4Vec16I (w0 w1 w2 w3 wF : Nat) : Bool :=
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

private theorem laneSum4_sound (d0 d1 d2 d3 dF : Nat)
    (h : ((d0 + d1) + (d2 + d3) == dF + PB_BIAS3_NAT) = true) :
    ((Int.ofNat d0 - PB_BIAS_INT) + (Int.ofNat d1 - PB_BIAS_INT)) +
    ((Int.ofNat d2 - PB_BIAS_INT) + (Int.ofNat d3 - PB_BIAS_INT)) =
    Int.ofNat dF - PB_BIAS_INT := by
  simp only [beq_iff_eq, PB_BIAS3_NAT, PB_BIAS_INT, Int.ofNat_eq_natCast] at h ⊢
  omega

private theorem unpackVec16I56_eq_lanes (w : Nat) :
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

private theorem eqSum4Vec16I_eq (w0 w1 w2 w3 wF : Nat)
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

private def vec16Sum4 {α : Type} (chk : α → α → α → α → α → Bool)
    (a0 a1 a2 a3 aF : Vec16 α) : Bool :=
  (((chk a0.e0 a1.e0 a2.e0 a3.e0 aF.e0 && chk a0.e1 a1.e1 a2.e1 a3.e1 aF.e1) &&
    (chk a0.e2 a1.e2 a2.e2 a3.e2 aF.e2 && chk a0.e3 a1.e3 a2.e3 a3.e3 aF.e3)) &&
   ((chk a0.e4 a1.e4 a2.e4 a3.e4 aF.e4 && chk a0.e5 a1.e5 a2.e5 a3.e5 aF.e5) &&
    (chk a0.e6 a1.e6 a2.e6 a3.e6 aF.e6 && chk a0.e7 a1.e7 a2.e7 a3.e7 aF.e7))) &&
  (((chk a0.e8 a1.e8 a2.e8 a3.e8 aF.e8 && chk a0.e9 a1.e9 a2.e9 a3.e9 aF.e9) &&
    (chk a0.e10 a1.e10 a2.e10 a3.e10 aF.e10 && chk a0.e11 a1.e11 a2.e11 a3.e11 aF.e11)) &&
   ((chk a0.e12 a1.e12 a2.e12 a3.e12 aF.e12 && chk a0.e13 a1.e13 a2.e13 a3.e13 aF.e13) &&
    (chk a0.e14 a1.e14 a2.e14 a3.e14 aF.e14 && chk a0.e15 a1.e15 a2.e15 a3.e15 aF.e15)))

private theorem vec16Sum4_eq {α β : Type}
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

private def BaseAcc.unpack (acc : BaseAcc) : BaseBlocks34 :=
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

private def foldlOpt {α β : Type} (f : β → α → Option β) : List α → β → Option β
  | [], acc => some acc
  | a :: rest, acc =>
    match f acc a with
    | none => none
    | some acc' => foldlOpt f rest acc'

private def addR8PairSign (k0Num32 : Vec16I) (i j : Nat) (sgn : Int) (st : BaseAcc) : Option BaseAcc :=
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

private def buildR8PairsLoopJ (k0Num32 : Vec16I) (i : Nat) : Nat → BaseAcc → Option BaseAcc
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

private def buildR8PairsLoopI (k0Num32 : Vec16I) : Nat → BaseAcc → Option BaseAcc
  | 0, st => some st
  | rem + 1, st =>
    let i := 16 - (rem + 1)
    match buildR8PairsLoopJ k0Num32 i 16 st with
    | none => none
    | some st' => buildR8PairsLoopI k0Num32 rem st'

private def w12d_0mP : Vec8 P2 := ⟨packW8Rev (shiftVec8 w12_0m 0), packW8Rev (shiftVec8 w12_0m 1), packW8Rev (shiftVec8 w12_0m 2), packW8Rev (shiftVec8 w12_0m 3), packW8Rev (shiftVec8 w12_0m 4), packW8Rev (shiftVec8 w12_0m 5), packW8Rev (shiftVec8 w12_0m 6), packW8Rev (shiftVec8 w12_0m 7)⟩
private def w12d_1mP : Vec8 P2 := ⟨packW8Rev (shiftVec8 w12_1m 0), packW8Rev (shiftVec8 w12_1m 1), packW8Rev (shiftVec8 w12_1m 2), packW8Rev (shiftVec8 w12_1m 3), packW8Rev (shiftVec8 w12_1m 4), packW8Rev (shiftVec8 w12_1m 5), packW8Rev (shiftVec8 w12_1m 6), packW8Rev (shiftVec8 w12_1m 7)⟩
private def w12d_2mP : Vec8 P2 := ⟨packW8Rev (shiftVec8 w12_2m 0), packW8Rev (shiftVec8 w12_2m 1), packW8Rev (shiftVec8 w12_2m 2), packW8Rev (shiftVec8 w12_2m 3), packW8Rev (shiftVec8 w12_2m 4), packW8Rev (shiftVec8 w12_2m 5), packW8Rev (shiftVec8 w12_2m 6), packW8Rev (shiftVec8 w12_2m 7)⟩
private def w12d_1pP : Vec8 P2 := ⟨packW8Rev (shiftVec8 w12_1p 0), packW8Rev (shiftVec8 w12_1p 1), packW8Rev (shiftVec8 w12_1p 2), packW8Rev (shiftVec8 w12_1p 3), packW8Rev (shiftVec8 w12_1p 4), packW8Rev (shiftVec8 w12_1p 5), packW8Rev (shiftVec8 w12_1p 6), packW8Rev (shiftVec8 w12_1p 7)⟩
private def w12d_2pP : Vec8 P2 := ⟨packW8Rev (shiftVec8 w12_2p 0), packW8Rev (shiftVec8 w12_2p 1), packW8Rev (shiftVec8 w12_2p 2), packW8Rev (shiftVec8 w12_2p 3), packW8Rev (shiftVec8 w12_2p 4), packW8Rev (shiftVec8 w12_2p 5), packW8Rev (shiftVec8 w12_2p 6), packW8Rev (shiftVec8 w12_2p 7)⟩

private def addActiveDltsPN (d : P2) (scale : Nat) (wTab : Vec8 P2) :
    List (Nat × Nat) → Nat → Nat → SWAR16
  | [], p, n => (p, n)
  | (dlt, omask) :: rest, p, n =>
    let v := dotKronCancel d (wTab.get dlt)
    addActiveDltsPN d scale wTab rest (p + (scale * v.p) * omask) (n + (scale * v.n) * omask)

private def addActiveDltsP2 (d : P2) (scale : Nat) (wTab : Vec8 P2)
    (dlts : List (Nat × Nat)) : SWAR16 → SWAR16
  | (p, n) => addActiveDltsPN d scale wTab dlts p n

private def listToVec8Nat : List Nat → Option (Vec8 Nat)
  | [s0, s1, s2, s3, s4, s5, s6, s7] => some ⟨s0, s1, s2, s3, s4, s5, s6, s7⟩
  | _ => none

private def buildSupLoopDPN (supV : Vec8 Nat)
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

private def buildSupLoopC (supV : Vec8 Nat)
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

private def buildSupLoopB (supV : Vec8 Nat)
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

private def addOutersPairM0Qab (sa : Nat) (da : P2) :
    List (Nat × Nat) → Vec16 SWAR16 → Vec16 SWAR16 → Vec16 SWAR16 × Vec16 SWAR16
  | [], m0, qab => (m0, qab)
  | (pOut, dlt) :: rest, m0, qab =>
    let (lo, hi) := sort2 sa pOut
    let v0 := dotKronCancel da (w12d_0mP.get dlt)
    let v2 := dotKronCancel da (w12d_2pP.get dlt)
    addOutersPairM0Qab sa da rest
      (m0.modify lo (fun row => swar16AddMaskP2 row (sh56 hi) 2 v0))
      (qab.modify lo (fun row => swar16AddMaskP2 row (sh56 hi) 2 v2))

private def buildSupLoopA (supV : Vec8 Nat)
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

private def collectOuters (k0Num32 : Vec16I) (sup : List Nat) :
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

private def collectActiveDlts (msk : Vec8 Nat) : Nat → List (Nat × Nat) → List (Nat × Nat)
  | 0, acc => acc
  | d + 1, acc =>
    let m := msk.get d
    if m == 0 then collectActiveDlts msk d acc else collectActiveDlts msk d ((d, m) :: acc)

private def addOutersDiagM0Qab (d0 : P2) :
    List (Nat × Nat) → Vec16 SWAR16 → Vec16 SWAR16 → Vec16 SWAR16 × Vec16 SWAR16
  | [], m0, qab => (m0, qab)
  | (pOut, dlt) :: rest, m0, qab =>
    let v0 := dotKronCancel d0 (w12d_0mP.get dlt)
    let v2 := dotKronCancel d0 (w12d_2pP.get dlt)
    addOutersDiagM0Qab d0 rest
      (m0.modify pOut (fun row => swar16AddMaskP2 row (sh56 pOut) 4 v0))
      (qab.modify pOut (fun row => swar16AddMaskP2 row (sh56 pOut) 4 v2))

private def buildSupportCombined (k0Num32 : Vec16I) (st : BaseAcc) (sup : List Nat) : Option BaseAcc :=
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

private def SA_INT   : Int := 262144
private def P19_1    : Nat := Nat.pow 2 19
private def P19_2    : Nat := Nat.pow 2 38
private def P19_4    : Nat := Nat.pow 2 76
private def P19_8    : Nat := Nat.pow 2 152
private def P19_16   : Nat := Nat.pow 2 304

private def BA_MASK  : Nat := Nat.pow 2 44
private def BA_POW15 : Nat := Nat.pow 2 (44 * 15)
private def BA_POW16 : Nat := Nat.pow 2 (44 * 16)
private def BA_POW48 : Nat := Nat.pow 2 (44 * 48)
private def BA_BIAS16 : Int := 16 * SA_INT * SA_INT

private def ba_1  : Nat := Nat.pow 2 44
private def ba_2  : Nat := Nat.pow 2 88
private def ba_3  : Nat := Nat.pow 2 132
private def ba_4  : Nat := Nat.pow 2 176
private def ba_5  : Nat := Nat.pow 2 220
private def ba_6  : Nat := Nat.pow 2 264
private def ba_7  : Nat := Nat.pow 2 308
private def ba_8  : Nat := Nat.pow 2 352
private def ba_9  : Nat := Nat.pow 2 396
private def ba_10 : Nat := Nat.pow 2 440
private def ba_11 : Nat := Nat.pow 2 484
private def ba_12 : Nat := Nat.pow 2 528
private def ba_13 : Nat := Nat.pow 2 572
private def ba_14 : Nat := Nat.pow 2 616
private def ba_15 : Nat := Nat.pow 2 660

/-- Unpack 16 19-bit digits of a column `w < 2^(19*16)` into `(fwd44, rev44, sumInt)` in 15 tiny ops! -/
private def unpackACol19To44 (w : Nat) : Nat × Nat × Int :=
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

private def unpackAColsLoop :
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

private def ata16SetSym (m : Vec16 (Vec16 Int)) (i j : Nat) (v : Int) : Vec16 (Vec16 Int) :=
  let m1 := m.modify i (fun row => row.set j v)
  if i == j then m1 else m1.modify j (fun row => row.set i v)

private def ata16LoopQ (fwd : Vec16 Nat) (csum : Vec16 Int) (p : Nat) (a2 : Nat) :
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

private def ata16LoopP (fwd rev : Vec16 Nat) (csum : Vec16 Int) :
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

private def zeroMat16I : Vec16 Vec16I := Vec16.replicate zeroVec16I

private def buildFacetPairs : List (Vec16I × List Nat) → Option (List (Vec16I × Vec16 Vec16I))
  | [] => some []
  | (w, aLamPacked) :: rest =>
    if isInBW16 w && (dot16 w w == 8) then
      match matMulATA16Opt aLamPacked, buildFacetPairs rest with
      | some lam20, some rest' => some ((w, lam20) :: rest')
      | _, _ => none
    else none

/-! ### 7. Chunked Packed-`Nat` Upper-Triangular `R` Unpacking (`|R| < 2¹⁷`, Base `2⁴⁶`, Flat 1-Step!) -/

private def SR_NAT  : Nat := 131072
private def WR_BITS : Nat := 46
private def BR_MASK : Nat := Nat.pow 2 46

private def P18_1  : Nat := Nat.pow 2 18
private def P18_16 : Nat := Nat.pow 2 288

private def p18_1  : Nat := Nat.pow 2 18
private def p18_2  : Nat := Nat.pow 2 36
private def p18_3  : Nat := Nat.pow 2 54
private def p18_4  : Nat := Nat.pow 2 72
private def p18_5  : Nat := Nat.pow 2 90
private def p18_6  : Nat := Nat.pow 2 108
private def p18_7  : Nat := Nat.pow 2 126
private def p18_8  : Nat := Nat.pow 2 144
private def p18_9  : Nat := Nat.pow 2 162
private def p18_10 : Nat := Nat.pow 2 180
private def p18_11 : Nat := Nat.pow 2 198
private def p18_12 : Nat := Nat.pow 2 216
private def p18_13 : Nat := Nat.pow 2 234
private def p18_14 : Nat := Nat.pow 2 252
private def p18_15 : Nat := Nat.pow 2 270

private def br16_1  : Nat := Nat.pow 2 46
private def br16_2  : Nat := Nat.pow 2 92
private def br16_3  : Nat := Nat.pow 2 138
private def br16_4  : Nat := Nat.pow 2 184
private def br16_5  : Nat := Nat.pow 2 230
private def br16_6  : Nat := Nat.pow 2 276
private def br16_7  : Nat := Nat.pow 2 322
private def br16_8  : Nat := Nat.pow 2 368
private def br16_9  : Nat := Nat.pow 2 414
private def br16_10 : Nat := Nat.pow 2 460
private def br16_11 : Nat := Nat.pow 2 506
private def br16_12 : Nat := Nat.pow 2 552
private def br16_13 : Nat := Nat.pow 2 598
private def br16_14 : Nat := Nat.pow 2 644
private def br16_15 : Nat := Nat.pow 2 690
private def BR_POW16 : Nat := Nat.pow 2 (46 * 16)

private def brBlk_1  : Nat := Nat.pow 2 (46 * 16)
private def brBlk_2  : Nat := Nat.pow 2 (46 * 32)
private def brBlk_3  : Nat := Nat.pow 2 (46 * 48)
private def brBlk_4  : Nat := Nat.pow 2 (46 * 64)
private def brBlk_5  : Nat := Nat.pow 2 (46 * 80)
private def brBlk_6  : Nat := Nat.pow 2 (46 * 96)
private def brBlk_7  : Nat := Nat.pow 2 (46 * 112)
private def brBlk_8  : Nat := Nat.pow 2 (46 * 128)
private def brBlk_9  : Nat := Nat.pow 2 (46 * 144)
private def brBlk_10 : Nat := Nat.pow 2 (46 * 160)
private def brBlk_11 : Nat := Nat.pow 2 (46 * 176)
private def brBlk_12 : Nat := Nat.pow 2 (46 * 192)
private def brBlk_13 : Nat := Nat.pow 2 (46 * 208)
private def brBlk_14 : Nat := Nat.pow 2 (46 * 224)
private def brBlk_15 : Nat := Nat.pow 2 (46 * 240)
private def brBlk_16 : Nat := Nat.pow 2 (46 * 256)

private def powBRBlock (c : Nat) : Nat :=
  match c with
  | 0 => 1        | 1 => brBlk_1  | 2 => brBlk_2  | 3 => brBlk_3
  | 4 => brBlk_4  | 5 => brBlk_5  | 6 => brBlk_6  | 7 => brBlk_7
  | 8 => brBlk_8  | 9 => brBlk_9  | 10 => brBlk_10 | 11 => brBlk_11
  | 12 => brBlk_12 | 13 => brBlk_13 | 14 => brBlk_14 | 15 => brBlk_15
  | _ => brBlk_16

/-- Precomputed `2^(18*(q+1))` upper bounds for the last chunk `c = b` of column `j = 16*b + q`. -/
private def p18Bound (q : Nat) : Nat :=
  match q with
  | 0 => p18_1   | 1 => p18_2   | 2 => p18_3   | 3 => p18_4
  | 4 => p18_5   | 5 => p18_6   | 6 => p18_7   | 7 => p18_8
  | 8 => p18_9   | 9 => p18_10  | 10 => p18_11 | 11 => p18_12
  | 12 => p18_13 | 13 => p18_14 | 14 => p18_15 | _ => P18_16

/-- Chained zero-padding constants `SR_NAT * ∑_{t=q+1}^{15} B_R^t` (forward) and
    `SR_NAT * ∑_{u=0}^{14-q} B_R^u` (reversed) — O(1) constant table, ZERO loop! -/
private def pfS14 : Nat := br16_15
private def pfS13 : Nat := pfS14 + br16_14
private def pfS12 : Nat := pfS13 + br16_13
private def pfS11 : Nat := pfS12 + br16_12
private def pfS10 : Nat := pfS11 + br16_11
private def pfS9  : Nat := pfS10 + br16_10
private def pfS8  : Nat := pfS9  + br16_9
private def pfS7  : Nat := pfS8  + br16_8
private def pfS6  : Nat := pfS7  + br16_7
private def pfS5  : Nat := pfS6  + br16_6
private def pfS4  : Nat := pfS5  + br16_5
private def pfS3  : Nat := pfS4  + br16_4
private def pfS2  : Nat := pfS3  + br16_3
private def pfS1  : Nat := pfS2  + br16_2
private def pfS0  : Nat := pfS1  + br16_1

private def padFwdVec : Vec16 Nat :=
  ⟨SR_NAT * pfS0, SR_NAT * pfS1, SR_NAT * pfS2, SR_NAT * pfS3,
   SR_NAT * pfS4, SR_NAT * pfS5, SR_NAT * pfS6, SR_NAT * pfS7,
   SR_NAT * pfS8, SR_NAT * pfS9, SR_NAT * pfS10, SR_NAT * pfS11,
   SR_NAT * pfS12, SR_NAT * pfS13, SR_NAT * pfS14, 0⟩

private def prS14 : Nat := 1
private def prS13 : Nat := prS14 + br16_1
private def prS12 : Nat := prS13 + br16_2
private def prS11 : Nat := prS12 + br16_3
private def prS10 : Nat := prS11 + br16_4
private def prS9  : Nat := prS10 + br16_5
private def prS8  : Nat := prS9  + br16_6
private def prS7  : Nat := prS8  + br16_7
private def prS6  : Nat := prS7  + br16_8
private def prS5  : Nat := prS6  + br16_9
private def prS4  : Nat := prS5  + br16_10
private def prS3  : Nat := prS4  + br16_11
private def prS2  : Nat := prS3  + br16_12
private def prS1  : Nat := prS2  + br16_13
private def prS0  : Nat := prS1  + br16_14

private def padRevVec : Vec16 Nat :=
  ⟨SR_NAT * prS0, SR_NAT * prS1, SR_NAT * prS2, SR_NAT * prS3,
   SR_NAT * prS4, SR_NAT * prS5, SR_NAT * prS6, SR_NAT * prS7,
   SR_NAT * prS8, SR_NAT * prS9, SR_NAT * prS10, SR_NAT * prS11,
   SR_NAT * prS12, SR_NAT * prS13, SR_NAT * prS14, 0⟩

/-- Exact all-zero 16-entry chunk constant (`R[16*c + t, j] = 0 ⇒ d_t = SR_NAT`). -/
private def ZERO_CHUNK18 : Nat :=
  SR_NAT * (1 + p18_1 + p18_2 + p18_3 + p18_4 + p18_5 + p18_6 + p18_7 +
            p18_8 + p18_9 + p18_10 + p18_11 + p18_12 + p18_13 + p18_14 + p18_15)

private def ZERO_FWD46 : Nat := SR_NAT * (1 + pfS0)
private def ZERO_SUM16 : Nat := 16 * SR_NAT

/-- Flat 1-step unpack of a direct 288-bit `Nat` literal chunk into `(fwd46, rev46, sumRaw)`.
    Zero nested binary-split `let`-duplication + O(1) fast path for all-zero chunks! -/
private def unpackRChunk18To46 (w : Nat) : Nat × Nat × Nat :=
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

private def revList {α : Type} : List α → List α → List α
  | [], acc => acc
  | x :: xs, acc => revList xs (x :: acc)

/-- Packed single column `j = 16*b + q` with pure-`Nat` streaming prefix list
    `prefs = [(fp_0, sRaw_0), ..., (fp_b, sRaw_b)]` and reversed full base-`2^46` word `revFull`. -/
private structure PackedRCol where
  prefs   : List (Nat × Nat)
  revFull : Nat

/-- Tail-recursive unpack of `b + 1` literal 288-bit chunks for column `j = 16*b + q`.
    Checks exact chunk count `b + 1`, `w_c < 2^288` for `c < b`, and `w_b < 2^(18*(q+1))`! -/
private def unpackRColChunks (q : Nat) :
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

private def packRGroupVec (b : Nat) (g : Vec16 (List Nat)) : Option (Vec16 PackedRCol) :=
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

private def packAllRCols (rColsChunks : Vec17 (Vec16 (List Nat))) : Option (List (Vec16 PackedRCol)) :=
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
private def headCol (pc : PackedRCol) : Nat × Nat :=
  match pc.prefs with
  | h :: _ => h
  | [] => (0, 0)

private def tailCol (pc : PackedRCol) : PackedRCol :=
  match pc.prefs with
  | _ :: t => { pc with prefs := t }
  | [] => pc

private def headGroup (grp : Vec16 PackedRCol) : Vec16 (Nat × Nat) :=
  ⟨headCol grp.e0, headCol grp.e1, headCol grp.e2, headCol grp.e3,
   headCol grp.e4, headCol grp.e5, headCol grp.e6, headCol grp.e7,
   headCol grp.e8, headCol grp.e9, headCol grp.e10, headCol grp.e11,
   headCol grp.e12, headCol grp.e13, headCol grp.e14, headCol grp.e15⟩

private def tailGroup (grp : Vec16 PackedRCol) : Vec16 PackedRCol :=
  ⟨tailCol grp.e0, tailCol grp.e1, tailCol grp.e2, tailCol grp.e3,
   tailCol grp.e4, tailCol grp.e5, tailCol grp.e6, tailCol grp.e7,
   tailCol grp.e8, tailCol grp.e9, tailCol grp.e10, tailCol grp.e11,
   tailCol grp.e12, tailCol grp.e13, tailCol grp.e14, tailCol grp.e15⟩

/-! ### 8. Packed-`Nat` Pure-`Nat` Skew-PT `N` Pre-Grouping & Unpacking (`0.25s` Total!) -/

private def N_SCALE    : Nat := 33554432
private def N_BIAS_NAT : Nat := Nat.pow 2 49
private def P25_1      : Nat := Nat.pow 2 25
private def p25_1      : Nat := Nat.pow 2 25
private def p25_2      : Nat := Nat.pow 2 50
private def p25_3      : Nat := Nat.pow 2 75
private def p25_4      : Nat := Nat.pow 2 100
private def p25_5      : Nat := Nat.pow 2 125
private def p25_6      : Nat := Nat.pow 2 150
private def p25_7      : Nat := Nat.pow 2 175
private def p25_8      : Nat := Nat.pow 2 200
private def p25_9      : Nat := Nat.pow 2 225
private def p25_10     : Nat := Nat.pow 2 250
private def p25_11     : Nat := Nat.pow 2 275
private def p25_12     : Nat := Nat.pow 2 300
private def p25_13     : Nat := Nat.pow 2 325
private def p25_14     : Nat := Nat.pow 2 350
private def p25_15     : Nat := Nat.pow 2 375
private def P25_16     : Nat := Nat.pow 2 400
private def P25_32     : Nat := Nat.pow 2 800
private def P25_64     : Nat := Nat.pow 2 1600
private def P25_120    : Nat := Nat.pow 2 3000

private def unpack16_25Nat (w : Nat) : Vec16 Nat :=
  ⟨w % P25_1, (w / p25_1) % P25_1, (w / p25_2) % P25_1, (w / p25_3) % P25_1,
   (w / p25_4) % P25_1, (w / p25_5) % P25_1, (w / p25_6) % P25_1, (w / p25_7) % P25_1,
   (w / p25_8) % P25_1, (w / p25_9) % P25_1, (w / p25_10) % P25_1, (w / p25_11) % P25_1,
   (w / p25_12) % P25_1, (w / p25_13) % P25_1, (w / p25_14) % P25_1, w / p25_15⟩

private def zeroNBlkRaw : Vec8 (Vec16 Nat) := Vec8.replicate (Vec16.replicate 0)

/-- Unpack pre-validated `packed < P25_120` into 120 raw 25-bit digits `u[i,j] + 2^24` (pure `Nat`!). -/
private def unpackNBlockRaw (packed : Nat) : Vec8 (Vec16 Nat) :=
  let lo4 := packed % P25_64; let hi4 := packed / P25_64
  let c01 := lo4 % P25_32;    let c23 := lo4 / P25_32
  let c45 := hi4 % P25_32;    let c67 := hi4 / P25_32
  ⟨unpack16_25Nat (c01 % P25_16), unpack16_25Nat (c01 / P25_16),
   unpack16_25Nat (c23 % P25_16), unpack16_25Nat (c23 / P25_16),
   unpack16_25Nat (c45 % P25_16), unpack16_25Nat (c45 / P25_16),
   unpack16_25Nat (c67 % P25_16), unpack16_25Nat (c67 / P25_16)⟩

/-- Validate strict ascending `a < b < 17` and `packed < P25_120` on row `a` (`≤ 16` entries). -/
private def validateNRow (a : Nat) : Bool → Nat → List (Nat × Nat) → Bool
  | _, _, [] => true
  | hasPrev, prevB, (b, packed) :: rest =>
    if decide (a < b) && decide (b < 17) && decide (packed < P25_120) && (!hasPrev || decide (prevB < b)) then
      validateNRow a true b rest
    else false

private def groupNBlocks (nByRow : Vec17 (List (Nat × Nat))) :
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

private def triOff16 (i : Nat) : Nat :=
  match i with
  | 0 => 0   | 1 => 15  | 2 => 29  | 3 => 42  | 4 => 54
  | 5 => 65  | 6 => 75  | 7 => 84  | 8 => 92  | 9 => 99
  | 10 => 105 | 11 => 110 | 12 => 114 | 13 => 117 | _ => 119

/-- Pure-`Nat` skew-symmetric lookup returning `N_blk[i, j] + 2^49` (`N_BIAS_NAT`).
    Since `d ∈ [0, 2^25)` encodes `(d - 2^24) * 2^25`:
      - `i == j` or `!hasN`: `2^49` (`0 + 2^49`)
      - `i < j`: `d * 2^25`
      - `i > j`: `(2^25 - d) * 2^25` (`-(d - 2^24) * 2^25 + 2^49`, never underflows!). -/
private def getNBlkEntryBiased (nBlk : Vec8 (Vec16 Nat)) (hasN : Bool) (i j : Nat) : Nat :=
  if !hasN || i == j then N_BIAS_NAT
  else if decide (i < j) then
    let pos := triOff16 i + (j - i - 1)
    (nBlk.get (pos / 16)).get (pos % 16) * N_SCALE
  else
    let pos := triOff16 j + (i - j - 1)
    (N_SCALE - (nBlk.get (pos / 16)).get (pos % 16)) * N_SCALE

/-! ### 9. Fused Decoupled Pure-`Nat` `H_35` + `2 × 2` Triangular Kronecker `Rᵀ R` + Gershgorin -/

private def filterBlockFacets (aIdx bIdx : Nat) :
    List (Vec16I × Vec16 Vec16I) → List (Int × Vec16 Vec16I)
  | [] => []
  | (w, lam20) :: rest =>
    let wa := w.getNat aIdx
    let wb := w.getNat bIdx
    if wa == 0 || wb == 0 then filterBlockFacets aIdx bIdx rest
    else ((wa * wb) * 32768, lam20) :: filterBlockFacets aIdx bIdx rest

private def sumFacetEntry (i j : Nat) : List (Int × Vec16 Vec16I) → Int → Int
  | [], acc => acc
  | (coeff, lam20) :: rest, acc =>
    sumFacetEntry i j rest (acc + coeff * (lam20.get i).getNat j)

private def sumFacetM0Entry (i j : Nat) : List (Vec16I × Vec16 Vec16I) → Int → Int
  | [], acc => acc
  | (_, lam20) :: rest, acc =>
    sumFacetM0Entry i j rest (acc + (lam20.get i).getNat j * 2048)

/-- Base `H_35[a,i; b,j]` excluding skew-PT `N` (which is fused directly in pure `Nat`!). -/
private def evalBlockH35NoN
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
private def absDiffNat (lhs rhs : Nat) : Nat :=
  (lhs - rhs) + (rhs - lhs)

/-- Compute pure-`Nat` off-diagonal magnitude `|didj * (h + n) - rtr * shift|` with ZERO `Int` arithmetic!
    Using `rtr = (qVal + biasNat) - SR_NAT * sumAB` and `n = nBiased - N_BIAS_NAT`:
      `e = didj * (h + nBiased - N_BIAS_NAT) + SR_NAT * sumAB * shift - (qVal + biasNat) * shift`. -/
private def cellAbsOff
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
private def cellPosDiag
    (didj shift biasNat : Nat) (h : Int) (qVal sumAB : Nat) : Nat :=
  let rPos := SR_NAT * sumAB * shift
  let rNeg := (qVal + biasNat) * shift
  match h with
  | Int.ofNat k => (rPos + didj * k) - rNeg
  | Int.negSucc k => rPos - (rNeg + didj * (k + 1))

/-- Diagonal block (`a == b`, `N = 0`) inner `q` loop (`q = p .. 7`): updates `diagA`, `oa0`, `oa1`, `offA`. -/
private def procDiagBlockLoopQ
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

private def procDiagBlockLoopP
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
private def procOffBlockLoopQ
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

private def procOffBlockLoopP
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
private def procOuterLoopB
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

private def checkDiagDomVec16 (d : Vec16 Nat) (o : Vec16 Nat) : Bool :=
  decide (o.e0 < d.e0)   && decide (o.e1 < d.e1)   &&
  decide (o.e2 < d.e2)   && decide (o.e3 < d.e3)   &&
  decide (o.e4 < d.e4)   && decide (o.e5 < d.e5)   &&
  decide (o.e6 < d.e6)   && decide (o.e7 < d.e7)   &&
  decide (o.e8 < d.e8)   && decide (o.e9 < d.e9)   &&
  decide (o.e10 < d.e10) && decide (o.e11 < d.e11) &&
  decide (o.e12 < d.e12) && decide (o.e13 < d.e13) &&
  decide (o.e14 < d.e14) && decide (o.e15 < d.e15)

/-- Advance the streaming packed-`R` group list by `k` outer rows (drop `k` groups & peel `k` slices). -/
private def peelRAll : Nat → List (Vec16 PackedRCol) → List (Vec16 PackedRCol)
  | 0, grps => grps
  | _ + 1, [] => []
  | k + 1, _ :: rest => peelRAll k (rest.map tailGroup)

/-- Single outer row step `a`: computes diagonal + off-diagonal blocks for row `a`, returning
    `some offV'` if all 16 entries of row `a` satisfy strict Gershgorin diagonal dominance. -/
private def procOuterRowStep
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
private def procOuterRows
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

private theorem procOuterRows_nil
    (base : BaseBlocks34) (k0Num32 : Vec16I) (c00Num : Int) (useClip : Bool)
    (sig20 gam20 : Vec16 Vec16I) (facetPairs : List (Vec16I × Vec16 Vec16I))
    (nByRow : Vec17 (List (Nat × Nat))) (shift n a : Nat) (offV : Vec17 (Vec16 Nat)) :
    procOuterRows base k0Num32 c00Num useClip sig20 gam20 facetPairs nByRow shift n a [] offV = some offV := by
  cases n <;> rfl

private theorem peelRAll_nil (m : Nat) : peelRAll m [] = [] := by
  cases m <;> rfl

/-- Zero-axiom compositional splitting lemma for `procOuterRows`: running `m + n` rows equals
    running `m` rows and then `n` rows from the resulting `offV'`. -/
private theorem procOuterRows_add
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

private def eqVec17Nat (a b : Vec17 (Vec16 Nat)) : Bool :=
  let eq16 := vec16Beq (fun (x y : Nat) => x == y)
  (((eq16 a.e0 b.e0 && eq16 a.e1 b.e1) && (eq16 a.e2 b.e2 && eq16 a.e3 b.e3)) &&
   ((eq16 a.e4 b.e4 && eq16 a.e5 b.e5) && (eq16 a.e6 b.e6 && eq16 a.e7 b.e7))) &&
  (((eq16 a.e8 b.e8 && eq16 a.e9 b.e9) && (eq16 a.e10 b.e10 && eq16 a.e11 b.e11)) &&
   ((eq16 a.e12 b.e12 && eq16 a.e13 b.e13) && (eq16 a.e14 b.e14 && eq16 a.e15 b.e15))) &&
  eq16 a.e16 b.e16

private theorem eqVec17Nat_eq (a b : Vec17 (Vec16 Nat)) (h : eqVec17Nat a b = true) : a = b := by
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

private theorem peelRAll_add (m n : Nat) :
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

end BW16Half2
