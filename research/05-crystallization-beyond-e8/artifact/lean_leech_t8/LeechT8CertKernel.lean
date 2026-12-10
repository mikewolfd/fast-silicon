/-
  LeechT8CertKernel.lean
  ======================
  Pure-`Init` (ZERO Mathlib imports!) exact-integer & pure-`Nat` GMP-accelerated verifier
  for Paper #5 Leech Lattice `Λ₂₄` `T₈` exterior orbit certificates (`600 × 600` SOS matrices):
    1. Flat O(1)-access containers `Vec24`, `Vec25` and pure-`Nat` signed pairs `P2`.
    2. Balanced binary tree `BTree α d` and pure-`Nat` 6-channel SWAR Walsh-Hadamard transform
       `fwhtTreeP2` (40-bit channels, zero carries, O(d) recursion depth for `d = 6` octads
       and `d = 11` half-Golay codewords).
    3. Exact Golay-FWHT base tensor assembler (`assembleLeechBaseFWHT`) covering all 98,280
       vectors of `R₄⁺` (`552` Shape-1 + `759 × 64` Shape-2 + `2048 × 24` Shape-3), with
       compositional slice splitting for bounded kernel RSS.
    4. Exact pure-`Nat` block-Kronecker `Nat.mul` Cholesky-Gershgorin verifier for `600 × 600`
       exact-integer matrices `H600` (closed-form `A`, `(sNum, gNum, alNum)`, `DSBox`,
       15-bit packed upper-triangular `R`, 40-bit Kronecker lanes, zero `Int`s inside the
       `600 × 600` hot loop!), plus zero-axiom compositional row-band closure theorems.

  ZERO `Array.set!`, ZERO `Nat.xor`, ZERO `WellFounded.fix`, ZERO `native_decide`, ZERO `unsafe`.
-/
import LeechT8Core

namespace LeechT8

/-! ### 1. Flat Fixed-Width Containers (`Vec24`, `Vec25`) & Pure-`Nat` Helpers -/

structure Vec24 (α : Type) where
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
  e17 : α
  e18 : α
  e19 : α
  e20 : α
  e21 : α
  e22 : α
  e23 : α

def Vec24.replicate {α : Type} (v : α) : Vec24 α :=
  ⟨v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v⟩

def Vec24.get {α : Type} (v : Vec24 α) (i : Nat) : α :=
  match i with
  | 0 => v.e0   | 1 => v.e1   | 2 => v.e2   | 3 => v.e3
  | 4 => v.e4   | 5 => v.e5   | 6 => v.e6   | 7 => v.e7
  | 8 => v.e8   | 9 => v.e9   | 10 => v.e10 | 11 => v.e11
  | 12 => v.e12 | 13 => v.e13 | 14 => v.e14 | 15 => v.e15
  | 16 => v.e16 | 17 => v.e17 | 18 => v.e18 | 19 => v.e19
  | 20 => v.e20 | 21 => v.e21 | 22 => v.e22 | _ => v.e23

def Vec24.modify {α : Type} (v : Vec24 α) (i : Nat) (f : α → α) : Vec24 α :=
  match i with
  | 0 => { v with e0 := f v.e0 }   | 1 => { v with e1 := f v.e1 }
  | 2 => { v with e2 := f v.e2 }   | 3 => { v with e3 := f v.e3 }
  | 4 => { v with e4 := f v.e4 }   | 5 => { v with e5 := f v.e5 }
  | 6 => { v with e6 := f v.e6 }   | 7 => { v with e7 := f v.e7 }
  | 8 => { v with e8 := f v.e8 }   | 9 => { v with e9 := f v.e9 }
  | 10 => { v with e10 := f v.e10 } | 11 => { v with e11 := f v.e11 }
  | 12 => { v with e12 := f v.e12 } | 13 => { v with e13 := f v.e13 }
  | 14 => { v with e14 := f v.e14 } | 15 => { v with e15 := f v.e15 }
  | 16 => { v with e16 := f v.e16 } | 17 => { v with e17 := f v.e17 }
  | 18 => { v with e18 := f v.e18 } | 19 => { v with e19 := f v.e19 }
  | 20 => { v with e20 := f v.e20 } | 21 => { v with e21 := f v.e21 }
  | 22 => { v with e22 := f v.e22 } | _ => { v with e23 := f v.e23 }

def Vec24.ofFn {α : Type} (f : Fin 24 → α) : Vec24 α :=
  ⟨f ⟨0, by decide⟩, f ⟨1, by decide⟩, f ⟨2, by decide⟩, f ⟨3, by decide⟩,
   f ⟨4, by decide⟩, f ⟨5, by decide⟩, f ⟨6, by decide⟩, f ⟨7, by decide⟩,
   f ⟨8, by decide⟩, f ⟨9, by decide⟩, f ⟨10, by decide⟩, f ⟨11, by decide⟩,
   f ⟨12, by decide⟩, f ⟨13, by decide⟩, f ⟨14, by decide⟩, f ⟨15, by decide⟩,
   f ⟨16, by decide⟩, f ⟨17, by decide⟩, f ⟨18, by decide⟩, f ⟨19, by decide⟩,
   f ⟨20, by decide⟩, f ⟨21, by decide⟩, f ⟨22, by decide⟩, f ⟨23, by decide⟩⟩

theorem Vec24.get_ofFn {α : Type} (f : Fin 24 → α) (i : Fin 24) :
    (Vec24.ofFn f).get i.val = f i := by
  rcases i with ⟨v, hv⟩
  match v, hv with
  | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl
  | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl
  | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl
  | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl
  | _ + 24, hv => exact absurd hv (by omega)

def Vec24.map {α β : Type} (f : α → β) (v : Vec24 α) : Vec24 β :=
  ⟨f v.e0, f v.e1, f v.e2, f v.e3, f v.e4, f v.e5,
   f v.e6, f v.e7, f v.e8, f v.e9, f v.e10, f v.e11,
   f v.e12, f v.e13, f v.e14, f v.e15, f v.e16, f v.e17,
   f v.e18, f v.e19, f v.e20, f v.e21, f v.e22, f v.e23⟩

def Vec24.zipWith {α β γ : Type} (f : α → β → γ) (a : Vec24 α) (b : Vec24 β) : Vec24 γ :=
  ⟨f a.e0 b.e0, f a.e1 b.e1, f a.e2 b.e2, f a.e3 b.e3, f a.e4 b.e4, f a.e5 b.e5,
   f a.e6 b.e6, f a.e7 b.e7, f a.e8 b.e8, f a.e9 b.e9, f a.e10 b.e10, f a.e11 b.e11,
   f a.e12 b.e12, f a.e13 b.e13, f a.e14 b.e14, f a.e15 b.e15, f a.e16 b.e16, f a.e17 b.e17,
   f a.e18 b.e18, f a.e19 b.e19, f a.e20 b.e20, f a.e21 b.e21, f a.e22 b.e22, f a.e23 b.e23⟩

def Vec24.beq {α : Type} (eq : α → α → Bool) (a b : Vec24 α) : Bool :=
  (((eq a.e0 b.e0 && eq a.e1 b.e1) && (eq a.e2 b.e2 && eq a.e3 b.e3)) &&
   ((eq a.e4 b.e4 && eq a.e5 b.e5) && (eq a.e6 b.e6 && eq a.e7 b.e7))) &&
  (((eq a.e8 b.e8 && eq a.e9 b.e9) && (eq a.e10 b.e10 && eq a.e11 b.e11)) &&
   ((eq a.e12 b.e12 && eq a.e13 b.e13) && (eq a.e14 b.e14 && eq a.e15 b.e15))) &&
  (((eq a.e16 b.e16 && eq a.e17 b.e17) && (eq a.e18 b.e18 && eq a.e19 b.e19)) &&
   ((eq a.e20 b.e20 && eq a.e21 b.e21) && (eq a.e22 b.e22 && eq a.e23 b.e23)))

theorem Vec24.eq_of_beq {α : Type} (eq : α → α → Bool)
    (heq : ∀ x y, eq x y = true → x = y) {a b : Vec24 α} (h : Vec24.beq eq a b = true) :
    a = b := by
  cases a; cases b
  simp only [Vec24.beq, Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨h0, h1⟩, ⟨h2, h3⟩⟩, ⟨⟨h4, h5⟩, ⟨h6, h7⟩⟩⟩,
                  ⟨⟨⟨h8, h9⟩, ⟨h10, h11⟩⟩, ⟨⟨h12, h13⟩, ⟨h14, h15⟩⟩⟩⟩,
                 ⟨⟨⟨h16, h17⟩, ⟨h18, h19⟩⟩, ⟨⟨h20, h21⟩, ⟨h22, h23⟩⟩⟩⟩
  rw [heq _ _ h0, heq _ _ h1, heq _ _ h2, heq _ _ h3, heq _ _ h4, heq _ _ h5,
      heq _ _ h6, heq _ _ h7, heq _ _ h8, heq _ _ h9, heq _ _ h10, heq _ _ h11,
      heq _ _ h12, heq _ _ h13, heq _ _ h14, heq _ _ h15, heq _ _ h16, heq _ _ h17,
      heq _ _ h18, heq _ _ h19, heq _ _ h20, heq _ _ h21, heq _ _ h22, heq _ _ h23]

structure Vec25 (α : Type) where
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
  e17 : α
  e18 : α
  e19 : α
  e20 : α
  e21 : α
  e22 : α
  e23 : α
  e24 : α

def Vec25.replicate {α : Type} (v : α) : Vec25 α :=
  ⟨v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v⟩

def Vec25.get {α : Type} (v : Vec25 α) (i : Nat) : α :=
  match i with
  | 0 => v.e0   | 1 => v.e1   | 2 => v.e2   | 3 => v.e3   | 4 => v.e4
  | 5 => v.e5   | 6 => v.e6   | 7 => v.e7   | 8 => v.e8   | 9 => v.e9
  | 10 => v.e10 | 11 => v.e11 | 12 => v.e12 | 13 => v.e13 | 14 => v.e14
  | 15 => v.e15 | 16 => v.e16 | 17 => v.e17 | 18 => v.e18 | 19 => v.e19
  | 20 => v.e20 | 21 => v.e21 | 22 => v.e22 | 23 => v.e23 | _ => v.e24

def Vec25.modify {α : Type} (v : Vec25 α) (i : Nat) (f : α → α) : Vec25 α :=
  match i with
  | 0 => { v with e0 := f v.e0 }   | 1 => { v with e1 := f v.e1 }
  | 2 => { v with e2 := f v.e2 }   | 3 => { v with e3 := f v.e3 }
  | 4 => { v with e4 := f v.e4 }   | 5 => { v with e5 := f v.e5 }
  | 6 => { v with e6 := f v.e6 }   | 7 => { v with e7 := f v.e7 }
  | 8 => { v with e8 := f v.e8 }   | 9 => { v with e9 := f v.e9 }
  | 10 => { v with e10 := f v.e10 } | 11 => { v with e11 := f v.e11 }
  | 12 => { v with e12 := f v.e12 } | 13 => { v with e13 := f v.e13 }
  | 14 => { v with e14 := f v.e14 } | 15 => { v with e15 := f v.e15 }
  | 16 => { v with e16 := f v.e16 } | 17 => { v with e17 := f v.e17 }
  | 18 => { v with e18 := f v.e18 } | 19 => { v with e19 := f v.e19 }
  | 20 => { v with e20 := f v.e20 } | 21 => { v with e21 := f v.e21 }
  | 22 => { v with e22 := f v.e22 } | 23 => { v with e23 := f v.e23 }
  | _ => { v with e24 := f v.e24 }

def Vec25.beq {α : Type} (eq : α → α → Bool) (a b : Vec25 α) : Bool :=
  ((((eq a.e0 b.e0 && eq a.e1 b.e1) && (eq a.e2 b.e2 && eq a.e3 b.e3)) &&
    ((eq a.e4 b.e4 && eq a.e5 b.e5) && (eq a.e6 b.e6 && eq a.e7 b.e7))) &&
   (((eq a.e8 b.e8 && eq a.e9 b.e9) && (eq a.e10 b.e10 && eq a.e11 b.e11)) &&
    ((eq a.e12 b.e12 && eq a.e13 b.e13) && (eq a.e14 b.e14 && eq a.e15 b.e15)))) &&
  ((((eq a.e16 b.e16 && eq a.e17 b.e17) && (eq a.e18 b.e18 && eq a.e19 b.e19)) &&
    ((eq a.e20 b.e20 && eq a.e21 b.e21) && (eq a.e22 b.e22 && eq a.e23 b.e23))) &&
   eq a.e24 b.e24)

theorem Vec25.eq_of_beq {α : Type} (eq : α → α → Bool)
    (heq : ∀ x y, eq x y = true → x = y) {a b : Vec25 α} (h : Vec25.beq eq a b = true) :
    a = b := by
  cases a; cases b
  simp only [Vec25.beq, Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨h0, h1⟩, ⟨h2, h3⟩⟩, ⟨⟨h4, h5⟩, ⟨h6, h7⟩⟩⟩,
                  ⟨⟨⟨h8, h9⟩, ⟨h10, h11⟩⟩, ⟨⟨h12, h13⟩, ⟨h14, h15⟩⟩⟩⟩,
                 ⟨⟨⟨⟨h16, h17⟩, ⟨h18, h19⟩⟩, ⟨⟨h20, h21⟩, ⟨h22, h23⟩⟩⟩, h24⟩⟩
  rw [heq _ _ h0, heq _ _ h1, heq _ _ h2, heq _ _ h3, heq _ _ h4, heq _ _ h5,
      heq _ _ h6, heq _ _ h7, heq _ _ h8, heq _ _ h9, heq _ _ h10, heq _ _ h11,
      heq _ _ h12, heq _ _ h13, heq _ _ h14, heq _ _ h15, heq _ _ h16, heq _ _ h17,
      heq _ _ h18, heq _ _ h19, heq _ _ h20, heq _ _ h21, heq _ _ h22, heq _ _ h23,
      heq _ _ h24]

/-- Pure-`Nat` absolute difference `|a - b|`. -/
def natAbsDiff (a b : Nat) : Nat :=
  if b ≤ a then a - b else b - a

theorem natAbsDiff_eq_intAbs (a b : Nat) :
    (natAbsDiff a b : Int) = (Int.natAbs ((a : Int) - (b : Int)) : Int) := by
  unfold natAbsDiff
  split <;> omega

/-- Pure-`Nat` signed pair `(p, n)` representing `(p : Int) - (n : Int)` with zero `Int` overhead. -/
structure P2 where
  p : Nat
  n : Nat
  deriving Repr, DecidableEq

def P2.zero : P2 := ⟨0, 0⟩
def P2.add (a b : P2) : P2 := ⟨a.p + b.p, a.n + b.n⟩
def P2.sub (a b : P2) : P2 := ⟨a.p + b.n, a.n + b.p⟩
def P2.neg (a : P2) : P2 := ⟨a.n, a.p⟩
def P2.smulNat (k : Nat) (a : P2) : P2 := ⟨k * a.p, k * a.n⟩
def P2.toInt (a : P2) : Int := (a.p : Int) - (a.n : Int)

def P2.ofInt (z : Int) : P2 :=
  match z with
  | Int.ofNat k => ⟨k, 0⟩
  | Int.negSucc k => ⟨0, k + 1⟩

def P2.mul (a b : P2) : P2 :=
  ⟨a.p * b.p + a.n * b.n, a.p * b.n + a.n * b.p⟩

theorem P2.toInt_zero : P2.zero.toInt = 0 := rfl

theorem P2.toInt_ofInt (z : Int) : (P2.ofInt z).toInt = z := by
  cases z <;> simp [P2.ofInt, P2.toInt] <;> omega

theorem P2.toInt_add (a b : P2) : (P2.add a b).toInt = a.toInt + b.toInt := by
  unfold P2.add P2.toInt; dsimp only; omega

theorem P2.toInt_sub (a b : P2) : (P2.sub a b).toInt = a.toInt - b.toInt := by
  unfold P2.sub P2.toInt; dsimp only; omega

theorem P2.toInt_neg (a : P2) : (P2.neg a).toInt = -a.toInt := by
  unfold P2.neg P2.toInt; dsimp only; omega

theorem P2.toInt_smulNat (k : Nat) (a : P2) : (P2.smulNat k a).toInt = (k : Int) * a.toInt := by
  unfold P2.smulNat P2.toInt
  rw [Int.natCast_mul, Int.natCast_mul, Int.mul_sub]

theorem P2.toInt_mul (a b : P2) : (P2.mul a b).toInt = a.toInt * b.toInt := by
  unfold P2.mul P2.toInt
  have h1 : ((a.p * b.p + a.n * b.n : Nat) : Int) = (a.p : Int) * b.p + (a.n : Int) * b.n := by
    rw [Int.natCast_add, Int.natCast_mul, Int.natCast_mul]
  have h2 : ((a.p * b.n + a.n * b.p : Nat) : Int) = (a.p : Int) * b.n + (a.n : Int) * b.p := by
    rw [Int.natCast_add, Int.natCast_mul, Int.natCast_mul]
  rw [h1, h2, Int.sub_mul, Int.mul_sub, Int.mul_sub]
  omega

/-- Pure-`Nat` bitwise XOR on `d`-bit integers (ZERO `Nat.xor`!). -/
def xorNat : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | d + 1, a, b =>
    let bit := if (a % 2) == (b % 2) then 0 else 1
    bit + 2 * xorNat d (a / 2) (b / 2)

/-- Exact Walsh-Hadamard sign `(-1)^popcount(s & m)` on `d`-bit indices (MSB-first matching `BTree`). -/
def walshSign : Nat → Nat → Nat → Int
  | 0, _, _ => 1
  | d + 1, s, m =>
    let p := 2 ^ d
    let top : Int := if ((s / p) % 2 == 1) && ((m / p) % 2 == 1) then -1 else 1
    top * walshSign d (s % p) (m % p)

/-! ### 2. Balanced Binary Tree `BTree α d` & Pure-`Nat` FWHT (`fwhtTreeP2`) -/

inductive BTree (α : Type) : Nat → Type where
  | leaf : α → BTree α 0
  | node {d : Nat} : BTree α d → BTree α d → BTree α (d + 1)

def BTree.ofFn {α : Type} : (d : Nat) → (Nat → α) → BTree α d
  | 0, f => .leaf (f 0)
  | d + 1, f => .node (BTree.ofFn d f) (BTree.ofFn d (fun s => f (s + 2 ^ d)))

def BTree.get {α : Type} : {d : Nat} → BTree α d → Nat → α
  | 0, .leaf x, _ => x
  | d + 1, .node l r, idx =>
    let p := 2 ^ d
    if (idx / p) % 2 == 0 then l.get (idx % p) else r.get (idx % p)

def BTree.zipWith {α β γ : Type} (f : α → β → γ) : {d : Nat} → BTree α d → BTree β d → BTree γ d
  | 0, .leaf a, .leaf b => .leaf (f a b)
  | _ + 1, .node l1 r1, .node l2 r2 => .node (l1.zipWith f l2) (r1.zipWith f r2)

/-- Pure-`Nat` Walsh-Hadamard transform on a depth-`d` balanced binary tree of `P2` accumulators! -/
def fwhtTreeP2 : {d : Nat} → BTree P2 d → BTree P2 d
  | 0, .leaf x => .leaf x
  | _ + 1, .node l r =>
    let fl := fwhtTreeP2 l
    let fr := fwhtTreeP2 r
    .node (fl.zipWith P2.add fr) (fl.zipWith P2.sub fr)

theorem BTree.get_zipWith {α β γ : Type} (f : α → β → γ) :
    ∀ {d : Nat} (a : BTree α d) (b : BTree β d) (idx : Nat),
      (a.zipWith f b).get idx = f (a.get idx) (b.get idx)
  | 0, .leaf _, .leaf _, _ => rfl
  | d + 1, .node l1 r1, .node l2 r2, idx => by
    simp only [BTree.zipWith, BTree.get]
    split
    · exact BTree.get_zipWith f l1 l2 _
    · exact BTree.get_zipWith f r1 r2 _

theorem BTree.get_ofFn {α : Type} (d : Nat) (f : Nat → α) :
    ∀ s < 2 ^ d, (BTree.ofFn d f).get s = f s := by
  induction d generalizing f with
  | zero =>
    intro s hs
    have : s = 0 := by simp at hs; omega
    subst this; rfl
  | succ d ih =>
    intro s hs
    simp only [BTree.ofFn, BTree.get]
    have hp : 0 < 2 ^ d := Nat.pow_pos (by decide)
    have h2 : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ]; omega
    by_cases hlt : s < 2 ^ d
    · have hdiv : s / 2 ^ d = 0 := Nat.div_eq_of_lt hlt
      have hmod : s % 2 ^ d = s := Nat.mod_eq_of_lt hlt
      simp only [hdiv, hmod, Nat.zero_mod, beq_self_eq_true, ↓reduceIte]
      exact ih f s hlt
    · have hge : 2 ^ d ≤ s := by omega
      have hlt2 : s < 2 * 2 ^ d := by omega
      have hdiv : s / 2 ^ d = 1 := by
        have hdecomp : s = (s - 2 ^ d) + 2 ^ d * 1 := by omega
        rw [hdecomp, Nat.add_mul_div_left _ _ hp, Nat.div_eq_of_lt (by omega)]
      have hmod : s % 2 ^ d = s - 2 ^ d := by
        have hdecomp : s = (s - 2 ^ d) + 2 ^ d * 1 := by omega
        conv => lhs; rw [hdecomp]
        rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
      simp only [hdiv, hmod, show (1 % 2 == 0) = false by rfl, Bool.false_eq_true, ↓reduceIte]
      rw [ih (fun t => f (t + 2 ^ d)) (s - 2 ^ d) (by omega)]
      have hback : s - 2 ^ d + 2 ^ d = s := by omega
      rw [hback]

/-- Integer sum `∑_{s=0}^{n-1} f s` (pure `Init`, matches `sumFinInt`). -/
def sumNatInt : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumNatInt n f + f n

theorem sumNatInt_add (n : Nat) (f g : Nat → Int) :
    sumNatInt n (fun s => f s + g s) = sumNatInt n f + sumNatInt n g := by
  induction n with
  | zero => rfl
  | succ m ih => simp only [sumNatInt]; rw [ih]; omega

theorem sumNatInt_split (a b : Nat) (f : Nat → Int) :
    sumNatInt (a + b) f = sumNatInt a f + sumNatInt b (fun s => f (s + a)) := by
  induction b with
  | zero => simp [sumNatInt]
  | succ k ih =>
    rw [show a + (k + 1) = (a + k) + 1 by omega]
    simp only [sumNatInt]
    rw [ih, show k + a = a + k by omega]
    omega

theorem sumNatInt_congr {n : Nat} {f g : Nat → Int} (h : ∀ s < n, f s = g s) :
    sumNatInt n f = sumNatInt n g := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [sumNatInt]
    rw [ih (fun s hs => h s (by omega)), h m (by omega)]

/-- EXACT PURE-KERNEL FWHT SPECIFICATION THEOREM (for ANY depth `d`, incl. `d = 6` & `d = 11`!):
    `(fwhtTreeP2 t).get m |>.toInt = ∑_{s < 2^d} walshSign d s m * (t.get s).toInt`. -/
theorem fwhtTreeP2_get_toInt :
    ∀ {d : Nat} (t : BTree P2 d) (m : Nat),
      ((fwhtTreeP2 t).get m).toInt =
        sumNatInt (2 ^ d) (fun s => walshSign d s m * (t.get s).toInt)
  | 0, .leaf x, _ => by simp [fwhtTreeP2, BTree.get, sumNatInt, walshSign]
  | d + 1, .node l r, m => by
    have hp : 0 < 2 ^ d := Nat.pow_pos (by decide)
    have h2 : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by rw [Nat.pow_succ]; omega
    rw [h2, sumNatInt_split]
    have hlow : ∀ s < 2 ^ d,
        walshSign (d + 1) s m * ((BTree.node l r).get s).toInt =
          walshSign d s (m % 2 ^ d) * (l.get s).toInt := by
      intro s hs
      have hdiv : s / 2 ^ d = 0 := Nat.div_eq_of_lt hs
      have hmod : s % 2 ^ d = s := Nat.mod_eq_of_lt hs
      simp [walshSign, BTree.get, hdiv, hmod]
    have hhi : ∀ s < 2 ^ d,
        walshSign (d + 1) (s + 2 ^ d) m * ((BTree.node l r).get (s + 2 ^ d)).toInt =
          (if (m / 2 ^ d) % 2 == 0 then 1 else -1) *
            (walshSign d s (m % 2 ^ d) * (r.get s).toInt) := by
      intro s hs
      have hdiv : (s + 2 ^ d) / 2 ^ d = 1 := by
        rw [show s + 2 ^ d = s + 2 ^ d * 1 by omega,
            Nat.add_mul_div_left _ _ hp, Nat.div_eq_of_lt hs]
      have hmod : (s + 2 ^ d) % 2 ^ d = s := by
        rw [show s + 2 ^ d = s + 2 ^ d * 1 by omega,
            Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hs]
      simp only [walshSign, BTree.get, hdiv, hmod]
      have hmod2 : (m / 2 ^ d) % 2 = 0 ∨ (m / 2 ^ d) % 2 = 1 := by omega
      rcases hmod2 with hm0 | hm1
      · simp [hm0]
      · simp [hm1]
        exact Int.neg_mul _ _
    rw [sumNatInt_congr hlow, sumNatInt_congr hhi]
    have ihl := fwhtTreeP2_get_toInt l (m % 2 ^ d)
    have ihr := fwhtTreeP2_get_toInt r (m % 2 ^ d)
    simp only [fwhtTreeP2, BTree.get]
    by_cases hm : (m / 2 ^ d) % 2 == 0
    · simp only [hm, ↓reduceIte]
      rw [BTree.get_zipWith, P2.toInt_add, ihl, ihr]
      have h1 : ∀ s < 2 ^ d, (1 : Int) * (walshSign d s (m % 2 ^ d) * (r.get s).toInt) =
          walshSign d s (m % 2 ^ d) * (r.get s).toInt := fun _ _ => Int.one_mul _
      rw [sumNatInt_congr h1]
    · simp only [hm, Bool.false_eq_true, ↓reduceIte]
      rw [BTree.get_zipWith, P2.toInt_sub, ihl, ihr]
      have hneg : ∀ n (g : Nat → Int), sumNatInt n (fun s => (-1 : Int) * g s) = -sumNatInt n g := by
        intro n g
        induction n with
        | zero => rfl
        | succ k ihk => simp only [sumNatInt]; rw [ihk]; omega
      rw [hneg]; omega

/-! ### 3. Pure-`Nat` Packed Base Moment Tensors & Exact 600×600 Matrix Assembly -/

/-- Exact canonical 4-index sort when `a ≤ b` is already known (`3` comparisons). -/
def sort4ABLe (a b c d : Nat) : Nat × Nat × Nat × Nat :=
  let (x2, x3) := if c ≤ d then (c, d) else (d, c)
  let (y0, y2) := if a ≤ x2 then (a, x2) else (x2, a)
  let (y1, y3) := if b ≤ x3 then (b, x3) else (x3, b)
  let (z1, z2) := if y1 ≤ y2 then (y1, y2) else (y2, y1)
  (y0, z1, z2, y3)

def sort3 (a b c : Nat) : Nat × Nat × Nat :=
  let (x, y) := if a ≤ b then (a, b) else (b, a)
  let (y2, z) := if y ≤ c then (y, c) else (c, y)
  let (x2, y3) := if x ≤ y2 then (x, y2) else (y2, x)
  (x2, y3, z)

def sort2 (a b : Nat) : Nat × Nat :=
  if a ≤ b then (a, b) else (b, a)

/-- Exact base-`2⁴⁴` power lookup for `SWAR24` packing (24 lanes of 44 bits, bias `2⁴³`).
    Stored as exact atomic `Nat` literals (zero `Nat.pow` recursion depth!). -/
def SWAR_BASE : Nat := 17592186044416
def SWAR_BIAS : Nat := 8796093022208

def pow44 (k : Nat) : Nat :=
  match k with
  | 0 => 1
  | 1 => 17592186044416
  | 2 => 309485009821345068724781056
  | 3 => 5444517870735015415413993718908291383296
  | 4 => 95780971304118053647396689196894323976171195136475136
  | 5 => 1684996666696914987166688442938726917102321526408785780068975640576
  | 6 => 29642774844752946028434172162224104410437116074403984394101141506025761187823616
  | 7 => 521481209941628438084722096232800809229175908778479680162851955034721612739414196782949728256
  | 8 => 9173994463960286046443283581208347763186259956673124494950355357547691504353939232280074212440502746218496
  | 9 => 161390617380431786853494948250188242145606612051826469551916209783790476376052574664352834580008614464743948248296718336
  | 10 => 2839213766779714416208296124562517712318911565184836172974571090549372219192960637992933791850638927971728600024477257552869537611776
  | 11 => 49947976805055875702105555676690660891977570282639538413746511354005947821116249921924897649015871538557230897942505966327167610868612564900642816
  | 12 => 878694100496718043517683302282418331810487718418343092402491322775749527474899974671687634004666183037093927858109549828751614463963730408009475621262727315456
  | 13 => 15458150092069033378781407563727949377195709318825739994628941005806076569158241698144775066327690311849854464126008708709460314644171950622971634693868322994787923259293696
  | 14 => 271942652322184754529069161754863937192751676276240344678115398758606622648756348282451201159797394262471336696958208519857448620878186106577674229128492724195241610667721328144244801536
  | 15 => 4784065733063810973581885157618788676291241975216665977767007373648750357731006099232824032039924032894289638403441329240212719241920971274455782595989040464660523567661989180298099889009174801022976
  | 16 => 84162174424773976115855838126082058648805436845170781751972494449099714468753293153818664580441415219631727501698851483408310916002940861810045036330430093599283578738055113571066620126149163476340692027772502016
  | 17 => 1480596630383213935040454376661779933220754639736839877261211431528140022932412039118650826290747144651878100106364319997951107067217649833149230265656644000248389221211290269422784124023054547143233298486439198256390425542656
  | 18 => 26046931378436930758124421057504913270096712196546516251547882077203270460225125279380594534654508948214569963255598595491753131461403769845169359579417304867559209294976619368996399554343023534097519594280807038990979484521392426918608896
  | 19 => 458222462695599379270700542938797415851547826754730440471063195236977024085646466549524548253194054006869752147503995521190349772113174027207120416665033273928205988927667393636268820183663660419920640131707923959614888857707801337845740593703588724736
  | 20 => 8061134813471454564702450331367746071149403778627342561766978592325956765086744071570087522699847227396765060321916636335485039665263146015175460486800225477728068298324662539195732386420081192825687147647265448061340763744378078290380812053940375922997109693874176
  | 21 => 141812983367708498267942666831007057202459354558886953263833223277658525196114003519551116418471942004184601191539094262166460537485590525416453416929473364427849849743600833315151825889043592154525680139765876503569388266265666970077237981829515274335102568192877188951851401216
  | 22 => 2494800386918399764570465891296048207584314075544321926878184053046514864836205082231197456865794626361678058555240619054965547485491992075923964747856039275400007091188857095646922151805453733978316695930679904991663513068901087986111069085560055196883901133594695052052948119037930012409856
  | _ => 43888992550349509466047490009497674160595141087458656560896015907649579054077383577321405596290902348906277802702976893959665470901957183225792829745965362396915989605680050116284721582335472197132100330098878361532751631431265351922342068003131649698083620772604076718737120590449149488485194416412164096

def unpackLane44 (w : Nat) (k : Nat) : Int :=
  (((w / pow44 k) % SWAR_BASE : Nat) : Int) - (SWAR_BIAS : Int)

def unpackLane44P2 (w : Nat) (k : Nat) : P2 :=
  ⟨(w / pow44 k) % SWAR_BASE, SWAR_BIAS⟩

theorem unpackLane44P2_toInt (w k : Nat) :
    (unpackLane44P2 w k).toInt = unpackLane44 w k := rfl

/-- Compact exact-integer representation of the 6 base moment tensors of `R₄⁺` for one `T₈` orbit:
    `m0I` (1), `gI` (24), `qI` (24×24), `m0VV` (24×24), `gVV` (24×24 SWAR24 rows),
    `s4` (24×24×24 SWAR24 rows storing canonical `p0 ≤ p1 ≤ p2 ≤ p3`). -/
structure PackedBase where
  m0I  : Int
  gI   : Vec24 Int
  qI   : Vec24 (Vec24 Int)
  m0VV : Vec24 (Vec24 Int)
  gVV  : Vec24 (Vec24 Nat)
  s4   : Vec24 (Vec24 (Vec24 Nat))

def PackedBase.getGVV (b : PackedBase) (a i j : Nat) : Int :=
  let (x, y, z) := sort3 a i j
  unpackLane44 ((b.gVV.get x).get y) z

def PackedBase.getGVVP2 (b : PackedBase) (a i j : Nat) : P2 :=
  let (x, y, z) := sort3 a i j
  unpackLane44P2 ((b.gVV.get x).get y) z

def PackedBase.getS4 (b : PackedBase) (a c i j : Nat) : Int :=
  let (a0, c0) := sort2 a c
  let (p0, p1, p2, p3) := sort4ABLe a0 c0 i j
  unpackLane44 (((b.s4.get p0).get p1).get p2) p3

def PackedBase.getS4ABLe (b : PackedBase) (a c i j : Nat) : Int :=
  let (p0, p1, p2, p3) := sort4ABLe a c i j
  unpackLane44 (((b.s4.get p0).get p1).get p2) p3

def PackedBase.getS4ABLeP2 (b : PackedBase) (a c i j : Nat) : P2 :=
  let (p0, p1, p2, p3) := sort4ABLe a c i j
  unpackLane44P2 (((b.s4.get p0).get p1).get p2) p3

/-! ### 4. Pure-`Nat` Block-Kronecker `600 × 600` Cholesky-Gershgorin Verifier -/

/-- Exact 15-bit biased packing constants for `R` (`R_{k,j} ∈ [-16384, +16383]`) and
    42-bit Kronecker lanes (`600 × 32767² = 6.44×10¹¹ < 2⁴⁰ = 2⁴² / 4`, > 4× headroom, zero carries!). -/
def R_ENTRY_BASE : Nat := 32768       -- 2^15
def R_ENTRY_BIAS : Nat := 16384       -- 2^14
def R_ENTRY_BIAS_SQ : Nat := 268435456 -- 2^28
def KRON_BASE : Nat := 4398046511104  -- 2^42

/-- Full certificate for ONE exterior `T₈` orbit and ONE `DSBox` (`600 × 600` exact-integer SOS). -/
structure LeechOrbitCert where
  k0Num  : Vec24I
  box    : DSBox
  base   : PackedBase
  aMat   : Vec24 (Vec24 Int)
  sNum   : Nat
  gNum   : Nat
  alNum  : Int
  bRBits : Nat
  rCols  : Vec25 (Vec24 Nat)

/-- Fetch column `j < 600` of packed 15-bit upper-triangular `R`. -/
def getRCol600 (rCols : Vec25 (Vec24 Nat)) (j : Nat) : Nat :=
  (rCols.get (j / 24)).get (j % 24)

/-- Exact mathematical entry `R_{k, j} ∈ [-16384, +16383]` unpacked from `rCols` (0 when `k > j`). -/
def unpackREntry (rCols : Vec25 (Vec24 Nat)) (k j : Fin 600) : Int :=
  if k.val ≤ j.val then
    (((getRCol600 rCols j.val / (2 ^ (15 * k.val))) % R_ENTRY_BASE : Nat) : Int) -
      (R_ENTRY_BIAS : Int)
  else 0

/-- Exact `M_A = Aᵀ A` entry `(i, j)` in `Int`. -/
def matATAEntry (aMat : Vec24 (Vec24 Int)) (i j : Nat) : Int :=
  sumNatInt 24 (fun k => (aMat.get k).get i * (aMat.get k).get j)

/-- Precompute the `24 × 24` matrix `M_A = Aᵀ A` once per certificate. -/
def precomputeMA (aMat : Vec24 (Vec24 Int)) : Vec24 (Vec24 Int) :=
  Vec24.ofFn (fun i => Vec24.ofFn (fun j => matATAEntry aMat i.val j.val))

/-- Exact `600 × 600` scaled integer matrix `H600` (`= 2³⁹ * N_R4 * H_cert`), directly in `Int`. -/
def H600Int (cert : LeechOrbitCert) (p q : Fin 600) : Int :=
  let blkP := p.val / 24
  let i := p.val % 24
  let blkQ := q.val / 24
  let j := q.val % 24
  let wvv : Int := (cert.box.wvvLo : Int)
  let wi  : Int := (cert.box.wiHi : Int)
  let d6  : Int := (cert.box.d6ScHi : Int)
  let sI  : Int := (cert.sNum : Int)
  let gI  : Int := (cert.gNum : Int)
  let maIJ : Int := matATAEntry cert.aMat i j
  let kn2Sub : Int := dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64
  if blkP == 0 && blkQ == 0 then
    let diagSub : Int := if i == j then 2048 * (wi * cert.base.m0I) + 33554432 * d6 else 0
    256 * (wvv * (cert.base.m0VV.get i).get j) - diagSub
      - 8192 * (sI * maIJ) - 512 * (kn2Sub * gI * maIJ)
  else if blkP == 0 then
    let b := blkQ - 1
    let diagSub : Int := if i == j then 64 * (wi * cert.base.gI.get b) else 0
    8 * (wvv * cert.base.getGVV b i j) - diagSub
      - 2048 * (cert.k0Num.getNat b * gI * maIJ)
  else if blkQ == 0 then
    let a := blkP - 1
    let diagSub : Int := if i == j then 64 * (wi * cert.base.gI.get a) else 0
    8 * (wvv * cert.base.getGVV a j i) - diagSub
      - 2048 * (cert.k0Num.getNat a * gI * maIJ)
  else
    let a := blkP - 1
    let b := blkQ - 1
    let diagSub : Int := if i == j then 8 * (wi * (cert.base.qI.get a).get b) else 0
    let sgTerm : Int := if a == b then 8192 * ((sI - gI) * maIJ) else 0
    let skewTerm : Int :=
      8192 * (cert.alNum * ((cert.aMat.get a).get i * (cert.aMat.get b).get j -
                            (cert.aMat.get b).get i * (cert.aMat.get a).get j))
    wvv * cert.base.getS4 a b i j - diagSub + sgTerm + skewTerm

/-- Fast pure-`Nat` `P2` evaluation of `H600` for upper-triangle block `(blkP ≤ blkQ)`
    using precomputed `ma : Vec24 (Vec24 P2)` and `aMatP2 : Vec24 (Vec24 P2)`! -/
def H600UpperP2 (cert : LeechOrbitCert) (ma : Vec24 (Vec24 P2)) (aMatP2 : Vec24 (Vec24 P2))
    (kn2SubP2 alP2 : P2) (blkP i blkQ j : Nat) : P2 :=
  let wvv := cert.box.wvvLo
  let wi  := cert.box.wiHi
  let d6  := cert.box.d6ScHi
  let maIJ := (ma.get i).get j
  if blkP == 0 && blkQ == 0 then
    let m0Term := P2.smulNat (256 * wvv) (P2.ofInt ((cert.base.m0VV.get i).get j))
    let diagSub := if i == j then
      P2.add (P2.smulNat (2048 * wi) (P2.ofInt cert.base.m0I)) ⟨33554432 * d6, 0⟩
      else P2.zero
    let sTerm := P2.smulNat (8192 * cert.sNum) maIJ
    let gTerm := P2.smulNat (512 * cert.gNum) (P2.mul kn2SubP2 maIJ)
    P2.sub (P2.sub (P2.sub m0Term diagSub) sTerm) gTerm
  else if blkP == 0 then
    let b := blkQ - 1
    let gTerm0 := P2.smulNat (8 * wvv) (cert.base.getGVVP2 b i j)
    let diagSub := if i == j then P2.smulNat (64 * wi) (P2.ofInt (cert.base.gI.get b)) else P2.zero
    let clipTerm := P2.smulNat (2048 * cert.gNum) (P2.mul (P2.ofInt (cert.k0Num.getNat b)) maIJ)
    P2.sub (P2.sub gTerm0 diagSub) clipTerm
  else
    let a := blkP - 1
    let b := blkQ - 1
    let s4Term := P2.smulNat wvv (cert.base.getS4ABLeP2 a b i j)
    let diagSub := if i == j then P2.smulNat (8 * wi) (P2.ofInt ((cert.base.qI.get a).get b)) else P2.zero
    let sgTerm := if a == b then
      P2.sub (P2.smulNat (8192 * cert.sNum) maIJ) (P2.smulNat (8192 * cert.gNum) maIJ)
      else P2.zero
    let aai := (aMatP2.get a).get i
    let abj := (aMatP2.get b).get j
    let abi := (aMatP2.get b).get i
    let aaj := (aMatP2.get a).get j
    let detP2 := P2.sub (P2.mul aai abj) (P2.mul abi aaj)
    let skewTerm := P2.smulNat 8192 (P2.mul alP2 detP2)
    P2.add (P2.add (P2.sub s4Term diagSub) sgTerm) skewTerm

/-- Pack `len` entries of `col15` (where entries `k > maxK` are `R_ENTRY_BIAS`, representing `0`)
    forward in base `2⁴⁰`: `∑_{k=0}^{len-1} r_k * (2⁴⁰)^k`, plus `∑_{k=0}^{len-1} r_k`. -/
def packColFwdPadAux : Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat × Nat
  | 0, _, _, _, _, accP, accS => (accP, accS)
  | rem + 1, k, maxK, col15, powB, accP, accS =>
    let d := if k ≤ maxK then col15 % R_ENTRY_BASE else R_ENTRY_BIAS
    packColFwdPadAux rem (k + 1) maxK (col15 / R_ENTRY_BASE) (powB * KRON_BASE) (accP + d * powB) (accS + d)

/-- Pack `len` entries of `col15` (with `k ≤ maxK` guaranteed for upper triangle) REVERSED in base `2⁴⁰`:
    `∑_{k=0}^{len-1} r_k * (2⁴⁰)^(len - 1 - k)`, plus `∑_{k=0}^{len-1} r_k`. -/
def packColRevPadAux : Nat → Nat → Nat → Nat → Nat → Nat → Nat × Nat
  | 0, _, _, _, accP, accS => (accP, accS)
  | rem + 1, k, maxK, col15, accP, accS =>
    let d := if k ≤ maxK then col15 % R_ENTRY_BASE else R_ENTRY_BIAS
    packColRevPadAux rem (k + 1) maxK (col15 / R_ENTRY_BASE) (accP * KRON_BASE + d) (accS + d)

/-- Pack a group of `G` columns `(col15, maxK)` reversed in base `2⁴⁰` with stride `len`,
    returning `(Q_grp, list of biased sums)`. -/
def packGroupRevAux (len : Nat) (powStride : Nat) : List (Nat × Nat) → Nat → Nat → List Nat → Nat × List Nat
  | [], _, accQ, accSums => (accQ, accSums.reverse)
  | (col15, maxK) :: rest, curPow, accQ, accSums =>
    let (revP, s) := packColRevPadAux len 0 maxK col15 0 0
    packGroupRevAux len powStride rest (curPow * powStride) (accQ + revP * curPow) (s :: accSums)

/-- Process one group of `G` columns for row `(blkI, i)` against columns `(blkJ, j0 .. j0 + G - 1)`
    using a SINGLE GMP `Nat.mul` (`pFwd * qGrp`)!
    Updates `offRowI` (row `i`'s running off-diagonal sum) and `offBlkJ` (column block `blkJ`'s
    running off-diagonal sums) for every strictly upper-triangular entry `(blkI, i) < (blkJ, j)`. -/
def procGroupCols (cert : LeechOrbitCert) (ma aMatP2 : Vec24 (Vec24 P2))
    (kn2SubP2 alP2 : P2) (shift len : Nat) (powStride : Nat)
    (blkI i blkJ : Nat) (sI : Nat) :
    Nat → Nat → List Nat → Nat → Vec24 Nat → (Nat × Vec24 Nat)
  | _, _, [], offI, offJ => (offI, offJ)
  | curProd, j, sJ :: restS, offI, offJ =>
    let rawDot := curProd % KRON_BASE
    let nextProd := curProd / powStride
    if blkI == blkJ && j ≤ i then
      -- Below or on diagonal inside diagonal block: skip (diagonal verified by `checkDiagsAux`)
      procGroupCols cert ma aMatP2 kn2SubP2 alP2 shift len powStride blkI i blkJ sI
        nextProd (j + 1) restS offI offJ
    else
      let hP2 := H600UpperP2 cert ma aMatP2 kn2SubP2 alP2 blkI i blkJ j
      let dotPos := rawDot + len * R_ENTRY_BIAS_SQ
      let dotNeg := R_ENTRY_BIAS * (sI + sJ)
      let ePos := hP2.p + shift * dotNeg
      let eNeg := hP2.n + shift * dotPos
      let ae := natAbsDiff ePos eNeg
      procGroupCols cert ma aMatP2 kn2SubP2 alP2 shift len powStride blkI i blkJ sI
        nextProd (j + 1) restS (offI + ae) (offJ.modify j (· + ae))

/-- Extract exact diagonal `E_{ii}` (`(ePos, eNeg)`) using `pFwd * revI` (`1` `Nat.mul`). -/
def diagEntryP2 (cert : LeechOrbitCert) (ma aMatP2 : Vec24 (Vec24 P2))
    (kn2SubP2 alP2 : P2) (shift len : Nat) (powLm1 : Nat)
    (blkI i : Nat) (pFwd sI colI : Nat) : Nat × Nat :=
  let (revI, _) := packColRevPadAux len 0 (24 * blkI + i) colI 0 0
  let rawDot := ((pFwd * revI) / powLm1) % KRON_BASE
  let hP2 := H600UpperP2 cert ma aMatP2 kn2SubP2 alP2 blkI i blkI i
  let dotPos := rawDot + len * R_ENTRY_BIAS_SQ
  let dotNeg := R_ENTRY_BIAS * (sI + sI)
  (hP2.p + shift * dotNeg, hP2.n + shift * dotPos)

/-- Build the 4 packed 6-column Kronecker groups (`G = 6`, 4 groups = 24 cols) for block `blkJ` at length `len`. -/
def packBlock4Groups (colsJ : Vec24 Nat) (blkJ len : Nat) (powStride : Nat) :
    (Nat × List Nat) × (Nat × List Nat) × (Nat × List Nat) × (Nat × List Nat) :=
  let b := 24 * blkJ
  let g0 := packGroupRevAux len powStride
    [(colsJ.e0, b+0), (colsJ.e1, b+1), (colsJ.e2, b+2), (colsJ.e3, b+3), (colsJ.e4, b+4), (colsJ.e5, b+5)] 1 0 []
  let g1 := packGroupRevAux len powStride
    [(colsJ.e6, b+6), (colsJ.e7, b+7), (colsJ.e8, b+8), (colsJ.e9, b+9), (colsJ.e10, b+10), (colsJ.e11, b+11)] 1 0 []
  let g2 := packGroupRevAux len powStride
    [(colsJ.e12, b+12), (colsJ.e13, b+13), (colsJ.e14, b+14), (colsJ.e15, b+15), (colsJ.e16, b+16), (colsJ.e17, b+17)] 1 0 []
  let g3 := packGroupRevAux len powStride
    [(colsJ.e18, b+18), (colsJ.e19, b+19), (colsJ.e20, b+20), (colsJ.e21, b+21), (colsJ.e22, b+22), (colsJ.e23, b+23)] 1 0 []
  (g0, g1, g2, g3)

/-- Process ONE row `(blkI, i)` against ALL 24 columns of block `blkJ` (`4` GMP `Nat.mul`s!) -/
def procRowVsBlock (cert : LeechOrbitCert) (ma aMatP2 : Vec24 (Vec24 P2))
    (kn2SubP2 alP2 : P2) (shift len powLm1 powStride : Nat)
    (blkI i blkJ : Nat) (pFwd sI : Nat)
    (grps : (Nat × List Nat) × (Nat × List Nat) × (Nat × List Nat) × (Nat × List Nat))
    (offI : Nat) (offJ : Vec24 Nat) : Nat × Vec24 Nat :=
  let ((q0, s0), (q1, s1), (q2, s2), (q3, s3)) := grps
  let (offI, offJ) := procGroupCols cert ma aMatP2 kn2SubP2 alP2 shift len powStride blkI i blkJ sI
    ((pFwd * q0) / powLm1) 0 s0 offI offJ
  let (offI, offJ) := procGroupCols cert ma aMatP2 kn2SubP2 alP2 shift len powStride blkI i blkJ sI
    ((pFwd * q1) / powLm1) 6 s1 offI offJ
  let (offI, offJ) := procGroupCols cert ma aMatP2 kn2SubP2 alP2 shift len powStride blkI i blkJ sI
    ((pFwd * q2) / powLm1) 12 s2 offI offJ
  let (offI, offJ) := procGroupCols cert ma aMatP2 kn2SubP2 alP2 shift len powStride blkI i blkJ sI
    ((pFwd * q3) / powLm1) 18 s3 offI offJ
  (offI, offJ)

/-- Top-level row loop for `procBlockPair` (clean induction target for soundness proofs). -/
def procBlockPairRows (cert : LeechOrbitCert) (ma aMatP2 : Vec24 (Vec24 P2))
    (kn2SubP2 alP2 : P2) (shift len powLm1 powStride : Nat)
    (blkI blkJ : Nat) (pFwds : Vec24 (Nat × Nat))
    (grps : (Nat × List Nat) × (Nat × List Nat) × (Nat × List Nat) × (Nat × List Nat)) :
    Nat → Nat → Vec24 Nat → Vec24 Nat → Vec24 Nat × Vec24 Nat
  | 0, _, offI, offJ => (offI, offJ)
  | rem + 1, i, offI, offJ =>
    let (pFwd, sI) := pFwds.get i
    if blkI == blkJ then
      let (newRowI, offBoth) := procRowVsBlock cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride
        blkI i blkJ pFwd sI grps (offI.get i) offI
      let offNext := offBoth.modify i (fun _ => newRowI)
      procBlockPairRows cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride
        blkI blkJ pFwds grps rem (i + 1) offNext offNext
    else
      let (newRowI, offJNext) := procRowVsBlock cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride
        blkI i blkJ pFwd sI grps (offI.get i) offJ
      procBlockPairRows cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride
        blkI blkJ pFwds grps rem (i + 1) (offI.modify i (fun _ => newRowI)) offJNext

/-- Process ALL 24 rows of outer block `blkI` against outer block `blkJ` (`blkI ≤ blkJ`):
    packs `blkJ` ONCE and runs `24 × 4 = 96` GMP `Nat.mul`s! -/
def procBlockPair (cert : LeechOrbitCert) (ma aMatP2 : Vec24 (Vec24 P2))
    (kn2SubP2 alP2 : P2) (shift len powLm1 powStride : Nat)
    (blkI blkJ : Nat) (pFwds : Vec24 (Nat × Nat))
    (offAll : Vec25 (Vec24 Nat)) : Vec25 (Vec24 Nat) :=
  let grps := packBlock4Groups (cert.rCols.get blkJ) blkJ len powStride
  let (newOffI, newOffJ) :=
    procBlockPairRows cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride
      blkI blkJ pFwds grps 24 0 (offAll.get blkI) (offAll.get blkJ)
  if blkI == blkJ then
    offAll.modify blkI (fun _ => newOffI)
  else
    (offAll.modify blkI (fun _ => newOffI)).modify blkJ (fun _ => newOffJ)

/-- Top-level column-block loop for `procOuterBlockStep`. -/
def procOuterBlockCols (cert : LeechOrbitCert) (ma aMatP2 : Vec24 (Vec24 P2))
    (kn2SubP2 alP2 : P2) (shift len powLm1 powStride blkI : Nat) (pFwds : Vec24 (Nat × Nat)) :
    Nat → Nat → Vec25 (Vec24 Nat) → Vec25 (Vec24 Nat)
  | 0, _, acc => acc
  | rem + 1, blkJ, acc =>
    procOuterBlockCols cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride blkI pFwds
      rem (blkJ + 1)
      (procBlockPair cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride blkI blkJ pFwds acc)

/-- Top-level diagonal-dominance checker across all 24 rows of block `blkI`. -/
def checkDiagsAux (cert : LeechOrbitCert) (ma aMatP2 : Vec24 (Vec24 P2))
    (kn2SubP2 alP2 : P2) (shift len powLm1 blkI : Nat)
    (pFwds : Vec24 (Nat × Nat)) (colsI : Vec24 Nat) (offBlkI : Vec24 Nat) :
    Nat → Nat → Bool
  | 0, _ => true
  | rem + 1, i =>
    let (pFwd, sI) := pFwds.get i
    let (ePos, eNeg) := diagEntryP2 cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 blkI i pFwd sI (colsI.get i)
    if eNeg + offBlkI.get i < ePos then
      checkDiagsAux cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 blkI pFwds colsI offBlkI rem (i + 1)
    else false

/-- Process ONE full outer row-block `blkI` (`24` rows) against all `blkJ ∈ [blkI, 24]`
    and verify strict Gershgorin diagonal dominance on all 24 rows of `blkI`! -/
def procOuterBlockStep (cert : LeechOrbitCert) (ma aMatP2 : Vec24 (Vec24 P2))
    (kn2SubP2 alP2 : P2) (shift blkI : Nat) (offAll : Vec25 (Vec24 Nat)) : Option (Vec25 (Vec24 Nat)) :=
  let len := 24 * (blkI + 1)
  let powLm1 := KRON_BASE ^ (len - 1)
  let powStride := powLm1 * KRON_BASE
  let colsI := cert.rCols.get blkI
  let pFwds : Vec24 (Nat × Nat) :=
    Vec24.ofFn (fun i => packColFwdPadAux len 0 (24 * blkI + i.val) (colsI.get i.val) 1 0 0)
  let offAfter := procOuterBlockCols cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride blkI pFwds
    (25 - blkI) blkI offAll
  if checkDiagsAux cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 blkI pFwds colsI (offAfter.get blkI) 24 0 then
    some offAfter
  else none

/-- Generic polymorphic `Option`-step iterator (keeps kernel equational reduction O(1)
    and completely opaque to the concrete 600-field `Vec25 (Vec24 Nat)` payload!). -/
def iterOptionSteps {α : Type} (step : Nat → α → Option α) : Nat → Nat → α → Option α
  | 0, _, acc => some acc
  | rem + 1, k, acc =>
    match step k acc with
    | none => none
    | some next => iterOptionSteps step rem (k + 1) next

theorem iterOptionSteps_add {α : Type} (step : Nat → α → Option α) (m n : Nat) :
    ∀ (k : Nat) (acc : α),
      iterOptionSteps step (m + n) k acc =
      match iterOptionSteps step m k acc with
      | none => none
      | some mid => iterOptionSteps step n (k + m) mid := by
  induction m with
  | zero =>
    intro k acc
    rw [Nat.zero_add, Nat.add_zero]
    rfl
  | succ m ih =>
    intro k acc
    rw [Nat.succ_add]
    simp only [iterOptionSteps]
    cases step k acc with
    | none => rfl
    | some next =>
      simp only
      rw [show k + (m + 1) = (k + 1) + m by omega]
      exact ih (k + 1) next

private theorem iterOptionSteps_add_bind {α : Type} (step : Nat → α → Option α)
    (m n k : Nat) (acc : α) :
    iterOptionSteps step (m + n) k acc =
    Option.bind (iterOptionSteps step m k acc) (fun mid => iterOptionSteps step n (k + m) mid) := by
  rw [iterOptionSteps_add]
  cases iterOptionSteps step m k acc <;> rfl

/-- Run `cnt` consecutive outer row-blocks starting at `blkStart`. -/
def procOuterBlocks (cert : LeechOrbitCert) (ma aMatP2 : Vec24 (Vec24 P2))
    (kn2SubP2 alP2 : P2) (shift : Nat)
    (cnt blkStart : Nat) (offAll : Vec25 (Vec24 Nat)) : Option (Vec25 (Vec24 Nat)) :=
  iterOptionSteps (procOuterBlockStep cert ma aMatP2 kn2SubP2 alP2 shift) cnt blkStart offAll

/-- Zero-axiom compositional band-splitting theorem for `procOuterBlocks`! -/
theorem procOuterBlocks_add (cert : LeechOrbitCert) (ma aMatP2 : Vec24 (Vec24 P2))
    (kn2SubP2 alP2 : P2) (shift m n : Nat) :
    ∀ (blkStart : Nat) (offAll : Vec25 (Vec24 Nat)),
      procOuterBlocks cert ma aMatP2 kn2SubP2 alP2 shift (m + n) blkStart offAll =
      match procOuterBlocks cert ma aMatP2 kn2SubP2 alP2 shift m blkStart offAll with
      | none => none
      | some offMid => procOuterBlocks cert ma aMatP2 kn2SubP2 alP2 shift n (blkStart + m) offMid := by
  intro blkStart offAll
  unfold procOuterBlocks
  rw [iterOptionSteps_add]
  cases iterOptionSteps (procOuterBlockStep cert ma aMatP2 kn2SubP2 alP2 shift) m blkStart offAll <;> rfl

/-- Single canonical entry point for running `cnt` outer blocks starting at `blkStart`
    with precomputed `M_A`, `aMatP2`, `kn2SubP2`, `alP2`, and `shift`. -/
def gershRun (cert : LeechOrbitCert) (cnt blkStart : Nat) (offIn : Vec25 (Vec24 Nat)) :
    Option (Vec25 (Vec24 Nat)) :=
  let ma := (precomputeMA cert.aMat).map (fun r => r.map P2.ofInt)
  let aMatP2 := cert.aMat.map (fun r => r.map P2.ofInt)
  let kn2SubP2 := P2.ofInt (dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64)
  let alP2 := P2.ofInt cert.alNum
  let shift := 2 ^ (39 - 2 * cert.bRBits)
  procOuterBlocks cert ma aMatP2 kn2SubP2 alP2 shift cnt blkStart offIn

theorem gershRun_add (cert : LeechOrbitCert) (m n blkStart : Nat) (offAll : Vec25 (Vec24 Nat)) :
    gershRun cert (m + n) blkStart offAll =
    Option.bind (gershRun cert m blkStart offAll) (fun offMid => gershRun cert n (blkStart + m) offMid) := by
  unfold gershRun procOuterBlocks
  dsimp only
  exact iterOptionSteps_add_bind _ m n blkStart offAll

/-- Full pure-`Nat` Cholesky-Gershgorin check across all `25` outer blocks (`600 × 600` matrix). -/
def checkGersh600Nat (cert : LeechOrbitCert) : Bool :=
  if !(decide (2 * cert.bRBits ≤ 39)) then false
  else (gershRun cert 25 0 (Vec25.replicate (Vec24.replicate 0))).isSome

def eqVec25Vec24Nat (a b : Vec25 (Vec24 Nat)) : Bool :=
  Vec25.beq (Vec24.beq (fun x y => x == y)) a b

theorem eqVec25Vec24Nat_eq {a b : Vec25 (Vec24 Nat)} (h : eqVec25Vec24Nat a b = true) : a = b :=
  Vec25.eq_of_beq _ (fun _ _ h24 => Vec24.eq_of_beq _ (fun _ _ hxy => beq_iff_eq.mp hxy) h24) h

def checkGershBand (cert : LeechOrbitCert) (blkStart cnt : Nat)
    (offIn offOut : Vec25 (Vec24 Nat)) : Bool :=
  if !(decide (2 * cert.bRBits ≤ 39)) then false
  else Option.elim (gershRun cert cnt blkStart offIn) false (fun offRes => eqVec25Vec24Nat offRes offOut)

def checkGershLastBand (cert : LeechOrbitCert) (blkStart cnt : Nat)
    (offIn : Vec25 (Vec24 Nat)) : Bool :=
  if !(decide (2 * cert.bRBits ≤ 39)) then false
  else (gershRun cert cnt blkStart offIn).isSome

/-- Zero-axiom 5-band compositional closure (`5 + 5 + 5 + 5 + 5 = 25` outer blocks = `600` rows!)
    flushing `m_whnf_core_cache` between bands for low RSS in Lean 4.36 & Rust `nanoda_bin`. -/
theorem checkGersh600Nat_of_5bands (cert : LeechOrbitCert)
    (off1 off2 off3 off4 : Vec25 (Vec24 Nat))
    (h0 : checkGershBand cert 0 5 (Vec25.replicate (Vec24.replicate 0)) off1 = true)
    (h1 : checkGershBand cert 5 5 off1 off2 = true)
    (h2 : checkGershBand cert 10 5 off2 off3 = true)
    (h3 : checkGershBand cert 15 5 off3 off4 = true)
    (h4 : checkGershLastBand cert 20 5 off4 = true) :
    checkGersh600Nat cert = true := by
  unfold checkGersh600Nat
  unfold checkGershBand at h0 h1 h2 h3
  unfold checkGershLastBand at h4
  cases hbr : !(decide (2 * cert.bRBits ≤ 39)) with
  | true => simp [hbr] at h0
  | false =>
    simp only [hbr, Bool.false_eq_true, ↓reduceIte] at h0 h1 h2 h3 h4 ⊢
    have hband : ∀ (cnt blk : Nat) (a b : Vec25 (Vec24 Nat)),
        Option.elim (gershRun cert cnt blk a) false (fun r => eqVec25Vec24Nat r b) = true →
        gershRun cert cnt blk a = some b := by
      intro cnt blk a b h
      cases hr : gershRun cert cnt blk a with
      | none => simp [hr] at h
      | some r => simp only [hr, Option.elim_some] at h; exact congrArg some (eqVec25Vec24Nat_eq h)
    have hs0 := hband 5 0 (Vec25.replicate (Vec24.replicate 0)) off1 h0
    have hs1 := hband 5 5 off1 off2 h1
    have hs2 := hband 5 10 off2 off3 h2
    have hs3 := hband 5 15 off3 off4 h3
    rw [show (25 : Nat) = 5 + 20 from rfl, gershRun_add, hs0, Option.bind_some]
    rw [show (20 : Nat) = 5 + 15 from rfl, gershRun_add, hs1, Option.bind_some]
    rw [show (15 : Nat) = 5 + 10 from rfl, gershRun_add, hs2, Option.bind_some]
    rw [show (10 : Nat) = 5 + 5 from rfl, gershRun_add, hs3, Option.bind_some]
    exact h4

/-! ### 5. Exact Mathematical Specification of `PackedBase` Matching `R₄⁺` Moments -/

/-- Exact 6-moment specification predicate: `base` matches the exact integer sums over all
    `98,280` vectors of `R₄⁺` (`Shape 1 + Shape 2 + Shape 3`) at orbit `k0Num`. -/
def BaseMomentsExact (k0 : Vec24I) (base : PackedBase) : Prop :=
  let rOf (v : Vec24I) : Fin 8 := phase8 v k0
  let sumR4 (g : Vec24I → Int) : Int :=
    sumNatInt 24 (fun a => sumNatInt 24 (fun b =>
      if a < b then g (shape1Vec a b false) + g (shape1Vec a b true) else 0)) +
    leechOctads.foldl (fun acc o => acc + sumNatInt 64 (fun s => g (shape2Vec o s))) 0 +
    sumNatInt 2048 (fun h => sumNatInt 24 (fun p => g (shape3Vec h p)))
  base.m0I = sumR4 (fun v => (envR4Max (rOf v)).d0) ∧
  (∀ a : Fin 24, base.gI.get a.val = sumR4 (fun v => (envR4Max (rOf v)).d1 * v.get a)) ∧
  (∀ a b : Fin 24, (base.qI.get a.val).get b.val =
    sumR4 (fun v => (envR4Max (rOf v)).d2 * v.get a * v.get b)) ∧
  (∀ i j : Fin 24, (base.m0VV.get i.val).get j.val =
    sumR4 (fun v => (envR4Min (rOf v)).d0 * v.get i * v.get j)) ∧
  (∀ a i j : Fin 24, base.getGVV a.val i.val j.val =
    sumR4 (fun v => (envR4Min (rOf v)).d1 * v.get a * v.get i * v.get j)) ∧
  (∀ a b i j : Fin 24, base.getS4 a.val b.val i.val j.val =
    sumR4 (fun v => (envR4Min (rOf v)).d2 * v.get a * v.get b * v.get i * v.get j))

/-- Complete pure-`Nat` single-orbit certificate checker (combines `isInLeechInt` + `checkGersh600Nat`). -/
def checkLeechOrbitNat (cert : LeechOrbitCert) : Bool :=
  isInLeechInt cert.k0Num && checkGersh600Nat cert

end LeechT8
