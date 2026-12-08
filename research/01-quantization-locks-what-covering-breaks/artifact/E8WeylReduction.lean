/-
  E8WeylReduction.lean
  ====================
  Unconditional Pure-Kernel Lean 4.36 Discharge of `hweyl_reduce` for Paper #1
  (ZERO `native_decide`, ZERO `sorry`, ZERO `admit`, ZERO custom `axiom`,
   axioms strictly within `[propext, Classical.choice, Quot.sound]`).

  Proves:
    1. `E8Unconditional.hweyl_reduce_e8`: exact affine Weyl fundamental-domain
       reduction from R^8 to the Bourbaki alcove `E8Alcove` (matching
       `E8UnconditionalCert.lean` Part 1 definitionally verbatim), via:
         - Step A: Exact Conway-Sloane E_8 nearest-point algorithm (`nearestE8`)
                   mapping `k` into the Voronoi cell `V(E_8)` (`<x0, r> <= 1`).
         - Step B: Pure algebraic root-system characterization (`InE8 r ∧ ‖r‖^2 = 2
                   ↔ r ∈ ±E8PhiPos`), finite Weyl orbit `W(E_8) • x0` via root-basis
                   decomposition, and Weyl-vector maximization (`rho = (0,1,2,3,4,5,6,23)`).
         - Step C: Exact Bourbaki alcove barycentric coordinates via the exact integer
                   duality identity with Kac marks `(2, 3, 4, 6, 5, 4, 3, 2)`.
    2. `E8Unconditional.inE8_iff_blochForm_zero`: unconditional trace-positivity
       characterization `InE8 k <-> ∀ u, blochForm E8PhiPos k u = 0`.
    3. `E8Unconditional.e8_bloch_hessian_spd_of_cert_tree`: direct zero-Weyl-
       hypothesis instantiation of `E8LocalOptimality.e8_bloch_hessian_strictly_positive_definite`.
-/
import E8LocalOptimality

set_option maxRecDepth 4096
set_option maxHeartbeats 2000000

open E8LocalOptimality
open scoped BigOperators

namespace E8Unconditional

/-! ### Part 1: Concrete E_8 Positive Roots & Bourbaki Fundamental Alcove
    (Verbatim identical to `E8UnconditionalCert.lean` Part 1) -/

/-- All 28 ordered pairs (i, j) with 0 ≤ i < j < 8. -/
def d8PairsList : List (Nat × Nat) :=
  [(0,1),(0,2),(0,3),(0,4),(0,5),(0,6),(0,7),
   (1,2),(1,3),(1,4),(1,5),(1,6),(1,7),
   (2,3),(2,4),(2,5),(2,6),(2,7),
   (3,4),(3,5),(3,6),(3,7),
   (4,5),(4,6),(4,7),
   (5,6),(5,7),
   (6,7)]

def d8Pair (idx : Fin 28) : Nat × Nat :=
  d8PairsList.getD idx.1 (0, 1)

/-- Sign in {-1, +1} of bit k in a 6-bit mask `m : Fin 64` (0 -> +1, 1 -> -1). -/
def bitSign (m k : Nat) : Int :=
  if (m / (2 ^ k)) % 2 == 0 then 1 else -1

/-- Coordinate `c ∈ Fin 8` of the `m`-th half-integer positive root (scaled by 2, entries in {-1, +1}). -/
def halfIntRoot2 (m : Fin 64) (c : Fin 8) : Int :=
  if c.1 < 6 then bitSign m.1 c.1
  else if c.1 == 6 then
    bitSign m.1 0 * bitSign m.1 1 * bitSign m.1 2 *
    bitSign m.1 3 * bitSign m.1 4 * bitSign m.1 5
  else 1

/-- Coordinate `c ∈ Fin 8` of the `v`-th positive root of E_8 (scaled by 2, entries in {-2,-1,0,1,2}):
    - 0..27:   e_j + e_i  (2 at i, 2 at j)
    - 28..55:  e_j - e_i  (-2 at i, 2 at j)
    - 56..119: half-integer roots with last coord +1 and even number of -1s. -/
def e8Root2 (v : Fin 120) (c : Fin 8) : Int :=
  if h1 : v.1 < 28 then
    let (i, j) := d8Pair ⟨v.1, h1⟩
    if c.1 == i then 2 else if c.1 == j then 2 else 0
  else if h2 : v.1 < 56 then
    let (i, j) := d8Pair ⟨v.1 - 28, by omega⟩
    if c.1 == i then -2 else if c.1 == j then 2 else 0
  else
    halfIntRoot2 ⟨v.1 - 56, by omega⟩ c

/-- Concrete 120 positive roots of E_8 in `EuclideanSpace ℝ (Fin 8)`. -/
noncomputable def E8PhiPos (v : Fin 120) : Vec8 :=
  WithLp.toLp 2 (fun c : Fin 8 => (e8Root2 v c : ℝ) / 2)

/-- Numerators of the 9 Bourbaki alcove vertices scaled by `ALCOVE_DEN = 120`. -/
def e8AlcoveNum : Fin 9 → Fin 8 → Int
  | ⟨0, _⟩, _ => 0
  | ⟨1, _⟩, ⟨7, _⟩ => 120
  | ⟨1, _⟩, _ => 0
  | ⟨2, _⟩, ⟨7, _⟩ => 100
  | ⟨2, _⟩, _ => 20
  | ⟨3, _⟩, ⟨0, _⟩ => -15
  | ⟨3, _⟩, ⟨7, _⟩ => 105
  | ⟨3, _⟩, _ => 15
  | ⟨4, _⟩, ⟨0, _⟩ => 0
  | ⟨4, _⟩, ⟨1, _⟩ => 0
  | ⟨4, _⟩, ⟨7, _⟩ => 100
  | ⟨4, _⟩, _ => 20
  | ⟨5, _⟩, ⟨0, _⟩ => 0
  | ⟨5, _⟩, ⟨1, _⟩ => 0
  | ⟨5, _⟩, ⟨2, _⟩ => 0
  | ⟨5, _⟩, ⟨7, _⟩ => 96
  | ⟨5, _⟩, _ => 24
  | ⟨6, _⟩, ⟨4, _⟩ => 30
  | ⟨6, _⟩, ⟨5, _⟩ => 30
  | ⟨6, _⟩, ⟨6, _⟩ => 30
  | ⟨6, _⟩, ⟨7, _⟩ => 90
  | ⟨6, _⟩, _ => 0
  | ⟨7, _⟩, ⟨5, _⟩ => 40
  | ⟨7, _⟩, ⟨6, _⟩ => 40
  | ⟨7, _⟩, ⟨7, _⟩ => 80
  | ⟨7, _⟩, _ => 0
  | ⟨8, _⟩, ⟨6, _⟩ => 60
  | ⟨8, _⟩, ⟨7, _⟩ => 60
  | ⟨8, _⟩, _ => 0

/-- Concrete Bourbaki fundamental alcove simplex `E8Alcove : Simplex8`. -/
noncomputable def E8Alcove (r : Fin 9) : Vec8 :=
  WithLp.toLp 2 (fun c : Fin 8 => (e8AlcoveNum r c : ℝ) / 120)

/-! ### Part 2: E_8 Lattice & Exact Conway-Sloane Nearest-Point Definitions -/

/-- Integer sublattice D_8 = {z ∈ Z^8 : 2 | ∑ z_c}. -/
def InD8 (q : Vec8) : Prop :=
  ∃ z : Fin 8 → ℤ, (∀ c : Fin 8, q.ofLp c = (z c : ℝ)) ∧ Even (∑ c : Fin 8, z c)

/-- Shifted half-integer coset D_8 + (1/2) 1 = {z + 1/2 : z ∈ D_8}. -/
def InD8Half (q : Vec8) : Prop :=
  ∃ z : Fin 8 → ℤ, (∀ c : Fin 8, q.ofLp c = (z c : ℝ) + 1 / 2) ∧ Even (∑ c : Fin 8, z c)

/-- The even unimodular E_8 lattice = D_8 ∪ (D_8 + (1/2) 1). -/
def InE8 (q : Vec8) : Prop :=
  InD8 q ∨ InD8Half q

/-- Second-nearest integer to `t` (flipping parity of `round t` with minimum squared-distance penalty). -/
noncomputable def altInt (t : ℝ) : ℤ :=
  if 0 ≤ t - (round t : ℝ) then round t + 1 else round t - 1

/-- Coordinate index maximizing the rounding residual `|x c - round (x c)|`. -/
noncomputable def maxErrIdx (x : Fin 8 → ℝ) : Fin 8 :=
  (Finset.exists_max_image Finset.univ
    (fun c : Fin 8 => |x c - (round (x c) : ℝ)|) Finset.univ_nonempty).choose

/-- Exact Conway-Sloane nearest D_8 integer coordinate vector to `x : Fin 8 → ℝ`. -/
noncomputable def nearestD8Coord (x : Fin 8 → ℝ) : Fin 8 → ℤ :=
  let f : Fin 8 → ℤ := fun c => round (x c)
  if Even (∑ c : Fin 8, f c) then f
  else Function.update f (maxErrIdx x) (altInt (x (maxErrIdx x)))

/-- Nearest point in D_8 to `k : Vec8`. -/
noncomputable def nearestD8 (k : Vec8) : Vec8 :=
  WithLp.toLp 2 (fun c : Fin 8 => (nearestD8Coord (fun d => k.ofLp d) c : ℝ))

/-- Nearest point in D_8 + (1/2) 1 to `k : Vec8`. -/
noncomputable def nearestD8Half (k : Vec8) : Vec8 :=
  WithLp.toLp 2 (fun c : Fin 8 => (nearestD8Coord (fun d => k.ofLp d - 1 / 2) c : ℝ) + 1 / 2)

/-- Exact Conway-Sloane nearest E_8 lattice point to `k : Vec8`. -/
noncomputable def nearestE8 (k : Vec8) : Vec8 :=
  if ‖k - nearestD8 k‖ ≤ ‖k - nearestD8Half k‖ then nearestD8 k else nearestD8Half k

/-! ### Part 3: Bourbaki Simple Roots, Root Decoding & Weyl Action -/

/-- The 8 Bourbaki simple roots of E_8 (scaled by 2, integer entries in {-2,-1,0,1,2}):
    α_1 = (1/2, -1/2, -1/2, -1/2, -1/2, -1/2, -1/2, 1/2),
    α_2 = e_0 + e_1, α_3 = e_1 - e_0, α_4 = e_2 - e_1, ..., α_8 = e_6 - e_5. -/
def simpleRoot2 : Fin 8 → Fin 8 → Int
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨7, _⟩ => 1
  | ⟨0, _⟩, _      => -1
  | ⟨1, _⟩, ⟨0, _⟩ => 2
  | ⟨1, _⟩, ⟨1, _⟩ => 2
  | ⟨1, _⟩, _      => 0
  | ⟨2, _⟩, ⟨0, _⟩ => -2
  | ⟨2, _⟩, ⟨1, _⟩ => 2
  | ⟨2, _⟩, _      => 0
  | ⟨3, _⟩, ⟨1, _⟩ => -2
  | ⟨3, _⟩, ⟨2, _⟩ => 2
  | ⟨3, _⟩, _      => 0
  | ⟨4, _⟩, ⟨2, _⟩ => -2
  | ⟨4, _⟩, ⟨3, _⟩ => 2
  | ⟨4, _⟩, _      => 0
  | ⟨5, _⟩, ⟨3, _⟩ => -2
  | ⟨5, _⟩, ⟨4, _⟩ => 2
  | ⟨5, _⟩, _      => 0
  | ⟨6, _⟩, ⟨4, _⟩ => -2
  | ⟨6, _⟩, ⟨5, _⟩ => 2
  | ⟨6, _⟩, _      => 0
  | ⟨7, _⟩, ⟨5, _⟩ => -2
  | ⟨7, _⟩, ⟨6, _⟩ => 2
  | ⟨7, _⟩, _      => 0

/-- Concrete Bourbaki simple root α_{i+1} in `Vec8`. -/
noncomputable def simpleRoot (i : Fin 8) : Vec8 :=
  WithLp.toLp 2 (fun c : Fin 8 => (simpleRoot2 i c : ℝ) / 2)

/-- Index in `Fin 120` of each simple root `α_{i+1}` inside `E8PhiPos`. -/
def simpleRootIdx : Fin 8 → Fin 120
  | ⟨0, _⟩ => ⟨118, by omega⟩
  | ⟨1, _⟩ => ⟨0, by omega⟩
  | ⟨2, _⟩ => ⟨28, by omega⟩
  | ⟨3, _⟩ => ⟨35, by omega⟩
  | ⟨4, _⟩ => ⟨41, by omega⟩
  | ⟨5, _⟩ => ⟨46, by omega⟩
  | ⟨6, _⟩ => ⟨50, by omega⟩
  | ⟨7, _⟩ => ⟨53, by omega⟩

/-- Orthogonal reflection across the hyperplane `⟨·, simpleRoot i⟩ = 0` (since `‖α_i‖² = 2`). -/
noncomputable def simpleRefl (i : Fin 8) (x : Vec8) : Vec8 :=
  x - (inner ℝ x (simpleRoot i)) • simpleRoot i

def fin8List : List (Fin 8) := [0, 1, 2, 3, 4, 5, 6, 7]
def fin120List : List (Fin 120) := List.finRange 120

/-- Fast pure-kernel check that every `E8PhiPos v` lies in `E_8`. -/
def checkRootsInE8 : Bool :=
  fin120List.all fun v =>
    if v.1 < 56 then
      (fin8List.all fun c => e8Root2 v c % 2 == 0) &&
      ((e8Root2 v 0 / 2 + e8Root2 v 1 / 2 + e8Root2 v 2 / 2 + e8Root2 v 3 / 2 +
        e8Root2 v 4 / 2 + e8Root2 v 5 / 2 + e8Root2 v 6 / 2 + e8Root2 v 7 / 2) % 2 == 0)
    else
      (fin8List.all fun c => (e8Root2 v c - 1) % 2 == 0) &&
      (((e8Root2 v 0 - 1) / 2 + (e8Root2 v 1 - 1) / 2 + (e8Root2 v 2 - 1) / 2 + (e8Root2 v 3 - 1) / 2 +
        (e8Root2 v 4 - 1) / 2 + (e8Root2 v 5 - 1) / 2 + (e8Root2 v 6 - 1) / 2 + (e8Root2 v 7 - 1) / 2) % 2 == 0)

/-- Last nonzero coordinate of `E8PhiPos v` (always strictly positive). -/
def lastPos (v : Fin 120) : Fin 8 :=
  if h1 : v.1 < 28 then
    let j := (d8Pair ⟨v.1, h1⟩).2
    if hj : j < 8 then ⟨j, hj⟩ else 7
  else if h2 : v.1 < 56 then
    let j := (d8Pair ⟨v.1 - 28, by omega⟩).2
    if hj : j < 8 then ⟨j, hj⟩ else 7
  else 7

def checkLastPos : Bool :=
  fin120List.all fun v =>
    let lp := lastPos v
    (0 < e8Root2 v lp) &&
    (fin8List.all fun c => if lp < c then e8Root2 v c == 0 else true)

/-- Explicit left inverse of `e8Root2 : Fin 120 → (Fin 8 → Int)` proving injectivity of `E8PhiPos`. -/
def rootDecode (r : Fin 8 → Int) : Nat :=
  if r 7 == 1 then
    56 +
    (if r 0 == -1 then 1 else 0) +
    (if r 1 == -1 then 2 else 0) +
    (if r 2 == -1 then 4 else 0) +
    (if r 3 == -1 then 8 else 0) +
    (if r 4 == -1 then 16 else 0) +
    (if r 5 == -1 then 32 else 0)
  else
    let nz := fin8List.filter fun c => r c != 0
    match nz with
    | i :: j :: _ =>
      let pairIdx := i.1 * (15 - i.1) / 2 + (j.1 - i.1 - 1)
      if r i == 2 then pairIdx else 28 + pairIdx
    | _ => 0

def checkRootDecode : Bool :=
  fin120List.all fun v => rootDecode (e8Root2 v) == v.1

/-- Action of a finite word in the 8 Bourbaki simple reflections. -/
noncomputable def applyWord : List (Fin 8) → Vec8 → Vec8
  | [], x => x
  | i :: w, x => simpleRefl i (applyWord w x)

/-- The 240 signed roots `±E8PhiPos` indexed by `Bool × Fin 120`. -/
noncomputable def signedRoot (s : Bool × Fin 120) : Vec8 :=
  if s.1 then -(E8PhiPos s.2) else E8PhiPos s.2

/-- First signed root in the exact basis decomposition `e_c = (r1(c) + r2(c)) / 2`. -/
def basisRoot1 : Fin 8 → Bool × Fin 120
  | ⟨0, _⟩ => (false, ⟨0, by omega⟩)
  | ⟨1, _⟩ => (false, ⟨0, by omega⟩)
  | ⟨2, _⟩ => (false, ⟨1, by omega⟩)
  | ⟨3, _⟩ => (false, ⟨2, by omega⟩)
  | ⟨4, _⟩ => (false, ⟨3, by omega⟩)
  | ⟨5, _⟩ => (false, ⟨4, by omega⟩)
  | ⟨6, _⟩ => (false, ⟨5, by omega⟩)
  | ⟨7, _⟩ => (false, ⟨6, by omega⟩)

/-- Second signed root in the exact basis decomposition `e_c = (r1(c) + r2(c)) / 2`. -/
def basisRoot2 : Fin 8 → Bool × Fin 120
  | ⟨0, _⟩ => (true,  ⟨28, by omega⟩)
  | ⟨1, _⟩ => (false, ⟨28, by omega⟩)
  | ⟨2, _⟩ => (false, ⟨29, by omega⟩)
  | ⟨3, _⟩ => (false, ⟨30, by omega⟩)
  | ⟨4, _⟩ => (false, ⟨31, by omega⟩)
  | ⟨5, _⟩ => (false, ⟨32, by omega⟩)
  | ⟨6, _⟩ => (false, ⟨33, by omega⟩)
  | ⟨7, _⟩ => (false, ⟨34, by omega⟩)

/-- Weyl vector `ρ = ∑ ω_i = (0, 1, 2, 3, 4, 5, 6, 23)` satisfying `⟨ρ, α_i⟩ = 1` for all `i`. -/
def weylVecInt : Fin 8 → Int
  | ⟨0, _⟩ => 0
  | ⟨1, _⟩ => 1
  | ⟨2, _⟩ => 2
  | ⟨3, _⟩ => 3
  | ⟨4, _⟩ => 4
  | ⟨5, _⟩ => 5
  | ⟨6, _⟩ => 6
  | ⟨7, _⟩ => 23

noncomputable def weylVec : Vec8 :=
  WithLp.toLp 2 (fun c : Fin 8 => (weylVecInt c : ℝ))

/-- Integer Kac marks `(2, 3, 4, 6, 5, 4, 3, 2)` of the highest root `θ = ∑ m_i α_i`. -/
def kacMarkInt : Fin 8 → Int
  | ⟨0, _⟩ => 2
  | ⟨1, _⟩ => 3
  | ⟨2, _⟩ => 4
  | ⟨3, _⟩ => 6
  | ⟨4, _⟩ => 5
  | ⟨5, _⟩ => 4
  | ⟨6, _⟩ => 3
  | ⟨7, _⟩ => 2

/-- Standard basis vector `e_i` in `Vec8`. -/
noncomputable def stdBasis (i : Fin 8) : Vec8 :=
  WithLp.toLp 2 (fun c : Fin 8 => if c = i then (1 : ℝ) else 0)

end E8Unconditional

/-! ### Part 4: Proofs -/

section
open E8Unconditional E8LocalOptimality

lemma E8Unconditional.inner_vec8 (x y : Vec8) :
    inner ℝ x y = ∑ c : Fin 8, x.ofLp c * y.ofLp c := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
  refine Finset.sum_congr rfl fun c _ => ?_
  simp [mul_comm]

lemma E8Unconditional.norm_sq_vec8 (x : Vec8) :
    ‖x‖ ^ 2 = ∑ c : Fin 8, x.ofLp c * x.ofLp c := by
  rw [EuclideanSpace.norm_sq_eq]
  refine Finset.sum_congr rfl fun c _ => ?_
  simp [sq]

lemma E8Unconditional.mem_fin8List (x : Fin 8) : x ∈ fin8List := by
  fin_cases x <;> decide

lemma E8Unconditional.mem_fin120List (v : Fin 120) : v ∈ fin120List := by
  exact List.mem_finRange v

lemma E8Unconditional.e8Root2_norm_sq_int :
    ∀ v : Fin 120, ∑ c : Fin 8, (e8Root2 v c) ^ 2 = 8 := by
  decide

lemma E8Unconditional.e8PhiPos_norm_sq (v : Fin 120) : ‖E8PhiPos v‖ ^ 2 = 2 := by
  rw [EuclideanSpace.norm_sq_eq]
  have hcoord : ∀ c : Fin 8, ‖(E8PhiPos v).ofLp c‖ ^ 2 = ((e8Root2 v c : ℝ) ^ 2) / 4 := by
    intro c
    simp only [E8PhiPos, Real.norm_eq_abs, sq_abs]
    ring
  simp_rw [hcoord, ← Finset.sum_div]
  have hint : (∑ c : Fin 8, (e8Root2 v c : ℝ) ^ 2) = 8 := by
    have h := e8Root2_norm_sq_int v
    have hcast : ((∑ c : Fin 8, (e8Root2 v c) ^ 2 : Int) : ℝ) = (8 : Int) := by exact_mod_cast h
    simpa using hcast
  rw [hint]
  norm_num

lemma E8Unconditional.e8AlcoveNum_norm_sq_le :
    ∀ r : Fin 9, ∑ c : Fin 8, (e8AlcoveNum r c) ^ 2 ≤ 14400 := by
  decide

lemma E8Unconditional.e8Alcove_vertex_norm_le_one (r : Fin 9) : ‖E8Alcove r‖ ≤ 1 := by
  have hsq : ‖E8Alcove r‖ ^ 2 ≤ 1 := by
    rw [EuclideanSpace.norm_sq_eq]
    have hcoord : ∀ c : Fin 8, ‖(E8Alcove r).ofLp c‖ ^ 2 = ((e8AlcoveNum r c : ℝ) ^ 2) / 14400 := by
      intro c
      simp only [E8Alcove, Real.norm_eq_abs, sq_abs]
      ring
    simp_rw [hcoord, ← Finset.sum_div]
    have hle : (∑ c : Fin 8, (e8AlcoveNum r c : ℝ) ^ 2) ≤ 14400 := by
      have h := e8AlcoveNum_norm_sq_le r
      have hcast : ((∑ c : Fin 8, (e8AlcoveNum r c) ^ 2 : Int) : ℝ) ≤ (14400 : Int) := by exact_mod_cast h
      simpa using hcast
    linarith
  nlinarith [norm_nonneg (E8Alcove r)]

lemma E8Unconditional.e8Alcove_norm_le_one (k : Vec8) (hk : InSimplex E8Alcove k) : ‖k‖ ≤ 1 := by
  rcases hk with ⟨α, hα_nn, hα_sum, hα_comb⟩
  rw [← hα_comb]
  calc
    ‖∑ r : Fin 9, α r • E8Alcove r‖
        ≤ ∑ r : Fin 9, ‖α r • E8Alcove r‖ := norm_sum_le _ _
    _ = ∑ r : Fin 9, α r * ‖E8Alcove r‖ := by
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hα_nn r)]
    _ ≤ ∑ r : Fin 9, α r * 1 := by
        refine Finset.sum_le_sum fun r _ => mul_le_mul_of_nonneg_left (e8Alcove_vertex_norm_le_one r) (hα_nn r)
    _ = 1 := by simp [hα_sum]

/-! #### Step A Proofs: E_8 Lattice Arithmetic & Conway-Sloane Voronoi Reduction -/

lemma E8Unconditional.checkRootsInE8_ok : checkRootsInE8 = true := by
  decide +kernel

lemma E8Unconditional.inE8_e8PhiPos (v : Fin 120) : InE8 (E8PhiPos v) := by
  have h := List.all_eq_true.mp checkRootsInE8_ok v (mem_fin120List v)
  by_cases hv : v.1 < 56
  · left
    simp only [hv, ↓reduceIte, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨hmod, hsum⟩
    refine ⟨fun c => e8Root2 v c / 2, ?_, ?_⟩
    · intro c
      have hc : e8Root2 v c % 2 = 0 := by
        have h1 := List.all_eq_true.mp hmod c (mem_fin8List c)
        exact beq_iff_eq.mp h1
      have hdiv : 2 * (e8Root2 v c / 2) = e8Root2 v c := by omega
      have hcast : (2 : ℝ) * ((e8Root2 v c / 2 : ℤ) : ℝ) = (e8Root2 v c : ℝ) := by exact_mod_cast hdiv
      simp only [E8PhiPos]
      linarith
    · rw [Fin.sum_univ_eight]
      exact Int.even_iff.mpr hsum
  · right
    simp only [hv, ↓reduceIte, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨hmod, hsum⟩
    refine ⟨fun c => (e8Root2 v c - 1) / 2, ?_, ?_⟩
    · intro c
      have hc : (e8Root2 v c - 1) % 2 = 0 := by
        have h1 := List.all_eq_true.mp hmod c (mem_fin8List c)
        exact beq_iff_eq.mp h1
      have hdiv : 2 * ((e8Root2 v c - 1) / 2) + 1 = e8Root2 v c := by omega
      have hcast : (2 : ℝ) * (((e8Root2 v c - 1) / 2 : ℤ) : ℝ) + 1 = (e8Root2 v c : ℝ) := by exact_mod_cast hdiv
      simp only [E8PhiPos]
      linarith
    · rw [Fin.sum_univ_eight]
      exact Int.even_iff.mpr hsum

lemma E8Unconditional.inE8_zero : InE8 0 := by
  left
  exact ⟨fun _ => 0, fun _ => by simp, ⟨0, by simp⟩⟩

lemma E8Unconditional.inE8_neg (q : Vec8) (hq : InE8 q) : InE8 (-q) := by
  rcases hq with ⟨z, hz, hev⟩ | ⟨z, hz, hev⟩
  · left
    refine ⟨fun c => -z c, ?_, ?_⟩
    · intro c; simp [hz c]
    · rcases hev with ⟨r, hr⟩
      refine ⟨-r, ?_⟩
      rw [Finset.sum_neg_distrib, hr]
      ring
  · right
    refine ⟨fun c => -z c - 1, ?_, ?_⟩
    · intro c
      have h1 : (-q).ofLp c = -(q.ofLp c) := rfl
      rw [h1, hz c]
      push_cast
      ring
    · rcases hev with ⟨r, hr⟩
      refine ⟨-r - 4, ?_⟩
      have hsum : (∑ c : Fin 8, (-z c - 1)) = -(∑ c : Fin 8, z c) - 8 := by
        simp [Finset.sum_sub_distrib, Finset.sum_neg_distrib]
      rw [hsum, hr]
      ring

lemma E8Unconditional.inE8_add (p q : Vec8) (hp : InE8 p) (hq : InE8 q) : InE8 (p + q) := by
  rcases hp with ⟨zp, hzp, hevp⟩ | ⟨zp, hzp, hevp⟩ <;>
  rcases hq with ⟨zq, hzq, hevq⟩ | ⟨zq, hzq, hevq⟩
  · left
    refine ⟨fun c => zp c + zq c, ?_, ?_⟩
    · intro c
      have h1 : (p + q).ofLp c = p.ofLp c + q.ofLp c := rfl
      rw [h1, hzp c, hzq c]; push_cast; ring
    · rw [Finset.sum_add_distrib]; exact hevp.add hevq
  · right
    refine ⟨fun c => zp c + zq c, ?_, ?_⟩
    · intro c
      have h1 : (p + q).ofLp c = p.ofLp c + q.ofLp c := rfl
      rw [h1, hzp c, hzq c]; push_cast; ring
    · rw [Finset.sum_add_distrib]; exact hevp.add hevq
  · right
    refine ⟨fun c => zp c + zq c, ?_, ?_⟩
    · intro c
      have h1 : (p + q).ofLp c = p.ofLp c + q.ofLp c := rfl
      rw [h1, hzp c, hzq c]; push_cast; ring
    · rw [Finset.sum_add_distrib]; exact hevp.add hevq
  · left
    refine ⟨fun c => zp c + zq c + 1, ?_, ?_⟩
    · intro c
      have h1 : (p + q).ofLp c = p.ofLp c + q.ofLp c := rfl
      rw [h1, hzp c, hzq c]; push_cast; ring
    · rcases hevp with ⟨rp, hrp⟩
      rcases hevq with ⟨rq, hrq⟩
      refine ⟨rp + rq + 4, ?_⟩
      have hsum : (∑ c : Fin 8, (zp c + zq c + 1)) = (∑ c : Fin 8, zp c) + (∑ c : Fin 8, zq c) + 8 := by
        simp [Finset.sum_add_distrib]
      rw [hsum, hrp, hrq]
      ring

lemma E8Unconditional.inE8_zsmul (m : ℤ) (q : Vec8) (hq : InE8 q) : InE8 ((m : ℝ) • q) := by
  induction m using Int.induction_on with
  | zero => simp [inE8_zero]
  | succ n ih =>
    push_cast
    rw [add_smul, one_smul]
    exact inE8_add _ _ ih hq
  | pred n ih =>
    push_cast
    rw [sub_smul, one_smul, sub_eq_add_neg]
    exact inE8_add _ _ ih (inE8_neg _ hq)

lemma E8Unconditional.inE8_inner_int (p q : Vec8) (hp : InE8 p) (hq : InE8 q) :
    ∃ m : ℤ, inner ℝ p q = (m : ℝ) := by
  rw [inner_vec8]
  rcases hp with ⟨zp, hzp, hevp⟩ | ⟨zp, hzp, hevp⟩ <;>
  rcases hq with ⟨zq, hzq, hevq⟩ | ⟨zq, hzq, hevq⟩
  · refine ⟨∑ c : Fin 8, zp c * zq c, ?_⟩
    push_cast
    refine Finset.sum_congr rfl fun c _ => by rw [hzp c, hzq c]
  · rcases hevp with ⟨rp, hrp⟩
    refine ⟨(∑ c : Fin 8, zp c * zq c) + rp, ?_⟩
    have hsp : (∑ c : Fin 8, (zp c : ℝ)) = 2 * (rp : ℝ) := by
      have : ((∑ c : Fin 8, zp c : ℤ) : ℝ) = ((rp + rp : ℤ) : ℝ) := by exact_mod_cast hrp
      push_cast at this; linarith
    have hsum : (∑ c : Fin 8, p.ofLp c * q.ofLp c) =
        (∑ c : Fin 8, (zp c : ℝ) * (zq c : ℝ)) + (1 / 2 : ℝ) * (∑ c : Fin 8, (zp c : ℝ)) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun c _ => by rw [hzp c, hzq c]; ring
    rw [hsum, hsp]; push_cast; ring
  · rcases hevq with ⟨rq, hrq⟩
    refine ⟨(∑ c : Fin 8, zp c * zq c) + rq, ?_⟩
    have hsq : (∑ c : Fin 8, (zq c : ℝ)) = 2 * (rq : ℝ) := by
      have : ((∑ c : Fin 8, zq c : ℤ) : ℝ) = ((rq + rq : ℤ) : ℝ) := by exact_mod_cast hrq
      push_cast at this; linarith
    have hsum : (∑ c : Fin 8, p.ofLp c * q.ofLp c) =
        (∑ c : Fin 8, (zp c : ℝ) * (zq c : ℝ)) + (1 / 2 : ℝ) * (∑ c : Fin 8, (zq c : ℝ)) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun c _ => by rw [hzp c, hzq c]; ring
    rw [hsum, hsq]; push_cast; ring
  · rcases hevp with ⟨rp, hrp⟩
    rcases hevq with ⟨rq, hrq⟩
    refine ⟨(∑ c : Fin 8, zp c * zq c) + rp + rq + 2, ?_⟩
    have hsp : (∑ c : Fin 8, (zp c : ℝ)) = 2 * (rp : ℝ) := by
      have : ((∑ c : Fin 8, zp c : ℤ) : ℝ) = ((rp + rp : ℤ) : ℝ) := by exact_mod_cast hrp
      push_cast at this; linarith
    have hsq : (∑ c : Fin 8, (zq c : ℝ)) = 2 * (rq : ℝ) := by
      have : ((∑ c : Fin 8, zq c : ℤ) : ℝ) = ((rq + rq : ℤ) : ℝ) := by exact_mod_cast hrq
      push_cast at this; linarith
    have hsum : (∑ c : Fin 8, p.ofLp c * q.ofLp c) =
        (∑ c : Fin 8, (zp c : ℝ) * (zq c : ℝ)) +
        (1 / 2 : ℝ) * (∑ c : Fin 8, (zp c : ℝ)) +
        (1 / 2 : ℝ) * (∑ c : Fin 8, (zq c : ℝ)) +
        (∑ _c : Fin 8, (1 / 4 : ℝ)) := by
      simp_rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun c _ => by rw [hzp c, hzq c]; ring
    have hconst : (∑ _c : Fin 8, (1 / 4 : ℝ)) = 2 := by norm_num
    rw [hsum, hsp, hsq, hconst]; push_cast; ring

lemma E8Unconditional.blochForm_sub_inE8 (q : Vec8) (hq : InE8 q) (k u : Vec8) :
    blochForm E8PhiPos (k - q) u = blochForm E8PhiPos k u := by
  unfold blochForm
  refine Finset.sum_congr rfl fun v _ => ?_
  rcases inE8_inner_int q (E8PhiPos v) hq (inE8_e8PhiPos v) with ⟨m, hm⟩
  have hinner : inner ℝ (k - q) (E8PhiPos v) = inner ℝ k (E8PhiPos v) - (m : ℝ) := by
    rw [inner_sub_left, hm]
  have harg : 2 * Real.pi * inner ℝ (k - q) (E8PhiPos v) =
      2 * Real.pi * inner ℝ k (E8PhiPos v) - (m : ℝ) * (2 * Real.pi) := by
    rw [hinner]; ring
  rw [harg, Real.cos_sub_int_mul_two_pi]

lemma E8Unconditional.blochForm_eq_zero_of_inE8 (k : Vec8) (hk : InE8 k) (u : Vec8) :
    blochForm E8PhiPos k u = 0 := by
  unfold blochForm
  refine Finset.sum_eq_zero fun v _ => ?_
  rcases inE8_inner_int k (E8PhiPos v) hk (inE8_e8PhiPos v) with ⟨m, hm⟩
  have harg : 2 * Real.pi * inner ℝ k (E8PhiPos v) = (m : ℝ) * (2 * Real.pi) := by
    rw [hm]; ring
  rw [harg, Real.cos_int_mul_two_pi]
  ring

lemma E8Unconditional.sq_sub_round_le (t : ℝ) (m : ℤ) :
    (t - (round t : ℝ)) ^ 2 ≤ (t - (m : ℝ)) ^ 2 := by
  have habs : |t - (round t : ℝ)| ≤ 1 / 2 := abs_sub_round t
  rcases abs_le.mp habs with ⟨hlo, hhi⟩
  by_cases hmr : m = round t
  · rw [hmr]
  · have hlt_or_gt : m ≤ round t - 1 ∨ round t + 1 ≤ m := by omega
    rcases hlt_or_gt with hle | hge
    · have hcast : (m : ℝ) ≤ (round t : ℝ) - 1 := by exact_mod_cast hle
      nlinarith
    · have hcast : (round t : ℝ) + 1 ≤ (m : ℝ) := by exact_mod_cast hge
      nlinarith

lemma E8Unconditional.sq_sub_altInt_eq (t : ℝ) :
    (t - (altInt t : ℝ)) ^ 2 - (t - (round t : ℝ)) ^ 2 = 1 - 2 * |t - (round t : ℝ)| := by
  unfold altInt
  by_cases h : 0 ≤ t - (round t : ℝ)
  · simp only [h, ↓reduceIte, Int.cast_add, Int.cast_one, abs_of_nonneg h]
    ring
  · have hlt : t - (round t : ℝ) < 0 := lt_of_not_ge h
    simp only [h, ↓reduceIte, Int.cast_sub, Int.cast_one, abs_of_neg hlt]
    ring

lemma E8Unconditional.sq_sub_altInt_le (t : ℝ) (m : ℤ) (hm : m ≠ round t) :
    1 - 2 * |t - (round t : ℝ)| ≤ (t - (m : ℝ)) ^ 2 - (t - (round t : ℝ)) ^ 2 := by
  have habs : |t - (round t : ℝ)| ≤ 1 / 2 := abs_sub_round t
  rcases abs_le.mp habs with ⟨hlo, hhi⟩
  have hlt_or_gt : m ≤ round t - 1 ∨ round t + 1 ≤ m := by omega
  by_cases h : 0 ≤ t - (round t : ℝ)
  · rw [abs_of_nonneg h]
    rcases hlt_or_gt with hle | hge
    · have hcast : (m : ℝ) ≤ (round t : ℝ) - 1 := by exact_mod_cast hle
      nlinarith
    · have hcast : (round t : ℝ) + 1 ≤ (m : ℝ) := by exact_mod_cast hge
      nlinarith
  · have hlt : t - (round t : ℝ) < 0 := lt_of_not_ge h
    rw [abs_of_neg hlt]
    rcases hlt_or_gt with hle | hge
    · have hcast : (m : ℝ) ≤ (round t : ℝ) - 1 := by exact_mod_cast hle
      nlinarith
    · have hcast : (round t : ℝ) + 1 ≤ (m : ℝ) := by exact_mod_cast hge
      nlinarith

lemma E8Unconditional.maxErrIdx_ge (x : Fin 8 → ℝ) (c : Fin 8) :
    |x c - (round (x c) : ℝ)| ≤ |x (maxErrIdx x) - (round (x (maxErrIdx x)) : ℝ)| := by
  have hspec := (Finset.exists_max_image Finset.univ
    (fun d : Fin 8 => |x d - (round (x d) : ℝ)|) Finset.univ_nonempty).choose_spec
  exact hspec.2 c (Finset.mem_univ c)

lemma E8Unconditional.nearestD8Coord_even (x : Fin 8 → ℝ) :
    Even (∑ c : Fin 8, nearestD8Coord x c) := by
  unfold nearestD8Coord
  set f : Fin 8 → ℤ := fun c => round (x c)
  by_cases hev : Even (∑ c : Fin 8, f c)
  · simp [hev]
  · simp only [hev, ↓reduceIte]
    set c0 := maxErrIdx x
    have hsum_upd :
        (∑ c : Fin 8, Function.update f c0 (altInt (x c0)) c) =
        (∑ c : Fin 8, f c) - f c0 + altInt (x c0) := by
      have h1 := Finset.add_sum_erase Finset.univ (Function.update f c0 (altInt (x c0))) (Finset.mem_univ c0)
      have h2 := Finset.add_sum_erase Finset.univ f (Finset.mem_univ c0)
      have hrest : ∑ c ∈ Finset.univ.erase c0, Function.update f c0 (altInt (x c0)) c =
          ∑ c ∈ Finset.univ.erase c0, f c := by
        refine Finset.sum_congr rfl fun c hc => ?_
        exact Function.update_of_ne (Finset.mem_erase.mp hc).1 _ _
      rw [← h1, Function.update_self, hrest]
      linarith
    rw [hsum_upd]
    have hodd : (∑ c : Fin 8, f c) % 2 = 1 := by
      have hne : (∑ c : Fin 8, f c) % 2 ≠ 0 := fun h0 => hev (Int.even_iff.mpr h0)
      omega
    have halt : altInt (x c0) = f c0 + 1 ∨ altInt (x c0) = f c0 - 1 := by
      unfold altInt
      by_cases h : 0 ≤ x c0 - (round (x c0) : ℝ)
      · left; simp [f, h]
      · right; simp [f, h]
    rw [Int.even_iff]
    rcases halt with h1 | h1 <;> omega

lemma E8Unconditional.nearestD8Coord_optimal (x : Fin 8 → ℝ) (z : Fin 8 → ℤ)
    (hz : Even (∑ c : Fin 8, z c)) :
    (∑ c : Fin 8, (x c - (nearestD8Coord x c : ℝ)) ^ 2) ≤
    (∑ c : Fin 8, (x c - (z c : ℝ)) ^ 2) := by
  unfold nearestD8Coord
  set f : Fin 8 → ℤ := fun c => round (x c)
  by_cases hev : Even (∑ c : Fin 8, f c)
  · simp only [hev, ↓reduceIte]
    exact Finset.sum_le_sum fun c _ => sq_sub_round_le (x c) (z c)
  · simp only [hev, ↓reduceIte]
    set c0 := maxErrIdx x
    have hdiff_ne : ∃ c1 : Fin 8, z c1 ≠ f c1 := by
      by_contra hall
      push Not at hall
      have hsum_eq : (∑ c : Fin 8, z c) = ∑ c : Fin 8, f c :=
        Finset.sum_congr rfl fun c _ => hall c
      rw [hsum_eq] at hz
      exact hev hz
    rcases hdiff_ne with ⟨c1, hc1⟩
    have hlhs :
        (∑ c : Fin 8, (x c - (Function.update f c0 (altInt (x c0)) c : ℝ)) ^ 2) -
        (∑ c : Fin 8, (x c - (f c : ℝ)) ^ 2) =
        1 - 2 * |x c0 - (f c0 : ℝ)| := by
      have h1 := Finset.add_sum_erase Finset.univ
        (fun c : Fin 8 => (x c - (Function.update f c0 (altInt (x c0)) c : ℝ)) ^ 2) (Finset.mem_univ c0)
      have h2 := Finset.add_sum_erase Finset.univ
        (fun c : Fin 8 => (x c - (f c : ℝ)) ^ 2) (Finset.mem_univ c0)
      have hrest :
          ∑ c ∈ Finset.univ.erase c0, (x c - (Function.update f c0 (altInt (x c0)) c : ℝ)) ^ 2 =
          ∑ c ∈ Finset.univ.erase c0, (x c - (f c : ℝ)) ^ 2 := by
        refine Finset.sum_congr rfl fun c hc => ?_
        rw [Function.update_of_ne (Finset.mem_erase.mp hc).1]
      rw [← h1, ← h2, Function.update_self, hrest]
      have hsq := sq_sub_altInt_eq (x c0)
      dsimp [f] at *
      linarith
    have hrhs :
        1 - 2 * |x c1 - (f c1 : ℝ)| ≤
        (∑ c : Fin 8, (x c - (z c : ℝ)) ^ 2) - (∑ c : Fin 8, (x c - (f c : ℝ)) ^ 2) := by
      have h1 := Finset.add_sum_erase Finset.univ
        (fun c : Fin 8 => (x c - (z c : ℝ)) ^ 2) (Finset.mem_univ c1)
      have h2 := Finset.add_sum_erase Finset.univ
        (fun c : Fin 8 => (x c - (f c : ℝ)) ^ 2) (Finset.mem_univ c1)
      have hrest :
          ∑ c ∈ Finset.univ.erase c1, (x c - (f c : ℝ)) ^ 2 ≤
          ∑ c ∈ Finset.univ.erase c1, (x c - (z c : ℝ)) ^ 2 :=
        Finset.sum_le_sum fun c _ => sq_sub_round_le (x c) (z c)
      have hterm := sq_sub_altInt_le (x c1) (z c1) hc1
      dsimp [f] at *
      linarith
    have hmax : |x c1 - (f c1 : ℝ)| ≤ |x c0 - (f c0 : ℝ)| := maxErrIdx_ge x c1
    linarith

lemma E8Unconditional.nearestD8_inD8 (k : Vec8) : InD8 (nearestD8 k) := by
  exact ⟨nearestD8Coord (fun d => k.ofLp d), fun _ => rfl, nearestD8Coord_even _⟩

lemma E8Unconditional.nearestD8Half_inD8Half (k : Vec8) : InD8Half (nearestD8Half k) := by
  exact ⟨nearestD8Coord (fun d => k.ofLp d - 1 / 2), fun _ => rfl, nearestD8Coord_even _⟩

lemma E8Unconditional.nearestE8_inE8 (k : Vec8) : InE8 (nearestE8 k) := by
  unfold nearestE8
  by_cases h : ‖k - nearestD8 k‖ ≤ ‖k - nearestD8Half k‖
  · simp only [h, ↓reduceIte]; exact Or.inl (nearestD8_inD8 k)
  · simp only [h, ↓reduceIte]; exact Or.inr (nearestD8Half_inD8Half k)

lemma E8Unconditional.nearestD8_optimal (k q : Vec8) (hq : InD8 q) :
    ‖k - nearestD8 k‖ ≤ ‖k - q‖ := by
  rcases hq with ⟨z, hz, hev⟩
  have hsq : ‖k - nearestD8 k‖ ^ 2 ≤ ‖k - q‖ ^ 2 := by
    rw [norm_sq_vec8, norm_sq_vec8]
    have h1 : (∑ c : Fin 8, (k - nearestD8 k).ofLp c * (k - nearestD8 k).ofLp c) =
        ∑ c : Fin 8, (k.ofLp c - (nearestD8Coord (fun d => k.ofLp d) c : ℝ)) ^ 2 := by
      refine Finset.sum_congr rfl fun c _ => ?_
      have hc : (k - nearestD8 k).ofLp c = k.ofLp c - (nearestD8Coord (fun d => k.ofLp d) c : ℝ) := rfl
      rw [hc]
      ring
    have h2 : (∑ c : Fin 8, (k - q).ofLp c * (k - q).ofLp c) =
        ∑ c : Fin 8, (k.ofLp c - (z c : ℝ)) ^ 2 := by
      refine Finset.sum_congr rfl fun c _ => ?_
      have hc : (k - q).ofLp c = k.ofLp c - (z c : ℝ) := by
        change k.ofLp c - q.ofLp c = _; rw [hz c]
      rw [hc]; ring
    rw [h1, h2]
    exact nearestD8Coord_optimal (fun d => k.ofLp d) z hev
  nlinarith [norm_nonneg (k - nearestD8 k), norm_nonneg (k - q)]

lemma E8Unconditional.nearestD8Half_optimal (k q : Vec8) (hq : InD8Half q) :
    ‖k - nearestD8Half k‖ ≤ ‖k - q‖ := by
  rcases hq with ⟨z, hz, hev⟩
  have hsq : ‖k - nearestD8Half k‖ ^ 2 ≤ ‖k - q‖ ^ 2 := by
    rw [norm_sq_vec8, norm_sq_vec8]
    have h1 : (∑ c : Fin 8, (k - nearestD8Half k).ofLp c * (k - nearestD8Half k).ofLp c) =
        ∑ c : Fin 8, ((k.ofLp c - 1 / 2) - (nearestD8Coord (fun d => k.ofLp d - 1 / 2) c : ℝ)) ^ 2 := by
      refine Finset.sum_congr rfl fun c _ => ?_
      have hc : (k - nearestD8Half k).ofLp c =
          (k.ofLp c - 1 / 2) - (nearestD8Coord (fun d => k.ofLp d - 1 / 2) c : ℝ) := by
        change k.ofLp c - ((nearestD8Coord (fun d => k.ofLp d - 1 / 2) c : ℝ) + 1 / 2) = _
        ring
      rw [hc]
      ring
    have h2 : (∑ c : Fin 8, (k - q).ofLp c * (k - q).ofLp c) =
        ∑ c : Fin 8, ((k.ofLp c - 1 / 2) - (z c : ℝ)) ^ 2 := by
      refine Finset.sum_congr rfl fun c _ => ?_
      have hc : (k - q).ofLp c = (k.ofLp c - 1 / 2) - (z c : ℝ) := by
        change k.ofLp c - q.ofLp c = _; rw [hz c]; ring
      rw [hc]; ring
    rw [h1, h2]
    exact nearestD8Coord_optimal (fun d => k.ofLp d - 1 / 2) z hev
  nlinarith [norm_nonneg (k - nearestD8Half k), norm_nonneg (k - q)]

lemma E8Unconditional.nearestE8_optimal (k q : Vec8) (hq : InE8 q) :
    ‖k - nearestE8 k‖ ≤ ‖k - q‖ := by
  unfold nearestE8
  by_cases h : ‖k - nearestD8 k‖ ≤ ‖k - nearestD8Half k‖
  · simp only [h, ↓reduceIte]
    rcases hq with hq1 | hq2
    · exact nearestD8_optimal k q hq1
    · exact le_trans h (nearestD8Half_optimal k q hq2)
  · simp only [h, ↓reduceIte]
    have hlt : ‖k - nearestD8Half k‖ ≤ ‖k - nearestD8 k‖ := le_of_not_ge h
    rcases hq with hq1 | hq2
    · exact le_trans hlt (nearestD8_optimal k q hq1)
    · exact nearestD8Half_optimal k q hq2

lemma E8Unconditional.voronoi_inner_signedRoot_le_one (k : Vec8) (s : Bool × Fin 120) :
    inner ℝ (k - nearestE8 k) (signedRoot s) ≤ 1 := by
  have hr_e8 : InE8 (signedRoot s) := by
    unfold signedRoot
    cases s.1
    · exact inE8_e8PhiPos s.2
    · exact inE8_neg _ (inE8_e8PhiPos s.2)
  have hr_norm : ‖signedRoot s‖ ^ 2 = 2 := by
    unfold signedRoot
    cases s.1
    · exact e8PhiPos_norm_sq s.2
    · simp [e8PhiPos_norm_sq s.2]
  have hsum_e8 : InE8 (nearestE8 k + signedRoot s) :=
    inE8_add _ _ (nearestE8_inE8 k) hr_e8
  have hopt : ‖k - nearestE8 k‖ ≤ ‖k - (nearestE8 k + signedRoot s)‖ :=
    nearestE8_optimal k (nearestE8 k + signedRoot s) hsum_e8
  have hsub : k - (nearestE8 k + signedRoot s) = (k - nearestE8 k) - signedRoot s := by abel
  rw [hsub] at hopt
  have hsq : ‖k - nearestE8 k‖ ^ 2 ≤ ‖(k - nearestE8 k) - signedRoot s‖ ^ 2 := by
    nlinarith [norm_nonneg (k - nearestE8 k), norm_nonneg ((k - nearestE8 k) - signedRoot s)]
  have hexp : ‖(k - nearestE8 k) - signedRoot s‖ ^ 2 =
      ‖k - nearestE8 k‖ ^ 2 - 2 * inner ℝ (k - nearestE8 k) (signedRoot s) + ‖signedRoot s‖ ^ 2 :=
    norm_sub_sq_real _ _
  rw [hexp, hr_norm] at hsq
  linarith

/-! #### Step B Proofs: Pure Algebraic Root Classification, Simple Reflections & Weyl Descent -/

lemma E8Unconditional.simpleRoot2_eq_e8Root2 :
    ∀ i : Fin 8, ∀ c : Fin 8, simpleRoot2 i c = e8Root2 (simpleRootIdx i) c := by
  decide

lemma E8Unconditional.simpleRoot_eq_e8PhiPos (i : Fin 8) :
    simpleRoot i = E8PhiPos (simpleRootIdx i) := by
  ext c
  simp only [simpleRoot, E8PhiPos, simpleRoot2_eq_e8Root2]

lemma E8Unconditional.inE8_simpleRoot (i : Fin 8) : InE8 (simpleRoot i) := by
  rw [simpleRoot_eq_e8PhiPos]
  exact inE8_e8PhiPos (simpleRootIdx i)

lemma E8Unconditional.simpleRoot_norm_sq (i : Fin 8) : ‖simpleRoot i‖ ^ 2 = 2 := by
  rw [simpleRoot_eq_e8PhiPos]
  exact e8PhiPos_norm_sq (simpleRootIdx i)

lemma E8Unconditional.inner_simpleRoot_self (i : Fin 8) :
    inner ℝ (simpleRoot i) (simpleRoot i) = 2 := by
  rw [real_inner_self_eq_norm_sq, simpleRoot_norm_sq]

lemma E8Unconditional.simpleRefl_involutive (i : Fin 8) (x : Vec8) :
    simpleRefl i (simpleRefl i x) = x := by
  unfold simpleRefl
  rw [inner_sub_left, inner_smul_left, inner_simpleRoot_self]
  simp only [conj_trivial]
  module

lemma E8Unconditional.inner_simpleRefl (i : Fin 8) (x y : Vec8) :
    inner ℝ (simpleRefl i x) (simpleRefl i y) = inner ℝ x y := by
  unfold simpleRefl
  rw [inner_sub_left, inner_sub_right, inner_sub_right,
      inner_smul_left, inner_smul_right, inner_smul_left, inner_smul_right,
      inner_simpleRoot_self]
  simp only [conj_trivial, real_inner_comm (simpleRoot i) y, real_inner_comm (simpleRoot i) x]
  ring

lemma E8Unconditional.norm_simpleRefl (i : Fin 8) (x : Vec8) :
    ‖simpleRefl i x‖ = ‖x‖ := by
  have hsq : ‖simpleRefl i x‖ ^ 2 = ‖x‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq, inner_simpleRefl]
  nlinarith [norm_nonneg (simpleRefl i x), norm_nonneg x]

lemma E8Unconditional.simpleRefl_neg (i : Fin 8) (x : Vec8) :
    simpleRefl i (-x) = -(simpleRefl i x) := by
  unfold simpleRefl
  rw [inner_neg_left, neg_smul]
  abel

lemma E8Unconditional.inE8_simpleRefl (i : Fin 8) (r : Vec8) (hr : InE8 r) :
    InE8 (simpleRefl i r) := by
  unfold simpleRefl
  rcases inE8_inner_int r (simpleRoot i) hr (inE8_simpleRoot i) with ⟨m, hm⟩
  rw [hm, sub_eq_add_neg, ← neg_smul, ← Int.cast_neg]
  exact inE8_add _ _ hr (inE8_zsmul (-m) _ (inE8_simpleRoot i))

lemma E8Unconditional.d8Pair_surj :
    ∀ i j : Fin 8, i < j → ∃ idx : Fin 28, d8Pair idx = (i.1, j.1) := by
  decide

lemma E8Unconditional.prod_sgn_eq_of_zero_or_neg_one (n : ℕ) (f : Fin n → ℤ)
    (hf : ∀ i : Fin n, f i = 0 ∨ f i = -1) :
    (∏ i : Fin n, (2 * f i + 1)) = if Even (∑ i : Fin n, f i) then 1 else -1 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Fin.prod_univ_succ, Fin.sum_univ_succ]
    have ih' := ih (fun i => f i.succ) (fun i => hf i.succ)
    rw [ih']
    rcases hf 0 with h0 | h0
    · rw [h0]; simp
    · rw [h0]
      by_cases hev : Even (∑ i : Fin n, f i.succ)
      · have hnot : ¬ Even (-1 + ∑ i : Fin n, f i.succ) := by
          rw [Int.even_iff] at hev ⊢; omega
        simp [hev, hnot]
      · have hye : Even (-1 + ∑ i : Fin n, f i.succ) := by
          rw [Int.even_iff] at hev ⊢; omega
        simp [hev, hye]

lemma E8Unconditional.e8PhiPos_halfInt_pos7 (r : Vec8) (z : Fin 8 → ℤ)
    (hz : ∀ c : Fin 8, r.ofLp c = (z c : ℝ) + 1 / 2)
    (hev : Even (∑ c : Fin 8, z c))
    (h01 : ∀ c : Fin 8, z c = 0 ∨ z c = -1)
    (hz7 : z 7 = 0) :
    ∃ v : Fin 120, r = E8PhiPos v := by
  let b : Fin 6 → Nat := fun k => if z ⟨k.1, by omega⟩ = 0 then 0 else 1
  let m : Nat := b 0 + 2 * b 1 + 4 * b 2 + 8 * b 3 + 16 * b 4 + 32 * b 5
  have hb_le : ∀ k : Fin 6, b k ≤ 1 := fun k => by dsimp [b]; split_ifs <;> omega
  have hm_lt : m < 64 := by
    have := hb_le 0; have := hb_le 1; have := hb_le 2
    have := hb_le 3; have := hb_le 4; have := hb_le 5
    omega
  have hbit : ∀ k : Fin 6, bitSign m k.1 = 2 * z ⟨k.1, by omega⟩ + 1 := by
    intro k
    have h0 := hb_le 0; have h1 := hb_le 1; have h2 := hb_le 2
    have h3 := hb_le 3; have h4 := hb_le 4; have h5 := hb_le 5
    have hdiv : (m / (2 ^ k.1)) % 2 = b k := by
      fin_cases k <;> dsimp [m] <;> omega
    unfold bitSign
    rw [hdiv]
    dsimp [b]
    rcases h01 ⟨k.1, by omega⟩ with hzk | hzk <;> simp [hzk]
  have hprod : (∏ c : Fin 8, (2 * z c + 1)) = 1 := by
    rw [prod_sgn_eq_of_zero_or_neg_one 8 z h01]
    simp [hev]
  have hprod6 : bitSign m 0 * bitSign m 1 * bitSign m 2 *
      bitSign m 3 * bitSign m 4 * bitSign m 5 = 2 * z 6 + 1 := by
    have hb0 : bitSign m 0 = 2 * z 0 + 1 := hbit 0
    have hb1 : bitSign m 1 = 2 * z 1 + 1 := hbit 1
    have hb2 : bitSign m 2 = 2 * z 2 + 1 := hbit 2
    have hb3 : bitSign m 3 = 2 * z 3 + 1 := hbit 3
    have hb4 : bitSign m 4 = 2 * z 4 + 1 := hbit 4
    have hb5 : bitSign m 5 = 2 * z 5 + 1 := hbit 5
    rw [hb0, hb1, hb2, hb3, hb4, hb5]
    rw [Fin.prod_univ_eight, hz7] at hprod
    rcases h01 6 with hz6 | hz6
    · rw [hz6] at hprod ⊢; linarith
    · rw [hz6] at hprod ⊢; linarith
  refine ⟨⟨56 + m, by omega⟩, ?_⟩
  ext c
  have hroot : e8Root2 ⟨56 + m, by omega⟩ c = 2 * z c + 1 := by
    have h1 : ¬ (56 + m < 28) := by omega
    have h2 : ¬ (56 + m < 56) := by omega
    have hsub : 56 + m - 56 = m := by omega
    simp only [e8Root2, h1, h2, ↓reduceDIte, hsub, halfIntRoot2]
    fin_cases c
    · simpa using hbit 0
    · simpa using hbit 1
    · simpa using hbit 2
    · simpa using hbit 3
    · simpa using hbit 4
    · simpa using hbit 5
    · simpa using hprod6
    · simp [hz7]
  simp only [E8PhiPos, hroot, hz c]
  push_cast
  ring

/-- Pure algebraic classification of norm-2 vectors in E_8:
    every `r ∈ E_8` with `‖r‖² = 2` equals `±E8PhiPos v` for some `v : Fin 120`. -/
lemma E8Unconditional.e8PhiPos_surj_norm_sq_two (r : Vec8) (hr : InE8 r) (hnorm : ‖r‖ ^ 2 = 2) :
    ∃ v : Fin 120, r = E8PhiPos v ∨ r = -(E8PhiPos v) := by
  rcases hr with ⟨z, hz, _⟩ | ⟨z, hz, hev⟩
  · -- Integer case (D_8): ∑ (z c)^2 = 2
    have hsum_r : (∑ c : Fin 8, ((z c : ℝ) ^ 2)) = 2 := by
      rw [norm_sq_vec8] at hnorm
      have h1 : (∑ c : Fin 8, r.ofLp c * r.ofLp c) = ∑ c : Fin 8, (z c : ℝ) ^ 2 :=
        Finset.sum_congr rfl fun c _ => by rw [hz c]; ring
      linarith
    have hsum_z : (∑ c : Fin 8, (z c) ^ 2) = 2 := by
      have : ((∑ c : Fin 8, (z c) ^ 2 : ℤ) : ℝ) = ((2 : ℤ) : ℝ) := by
        push_cast; exact hsum_r
      exact_mod_cast this
    have hz_small : ∀ c : Fin 8, z c = -1 ∨ z c = 0 ∨ z c = 1 := by
      intro c
      have hle : (z c) ^ 2 ≤ 2 := by
        have h1 := Finset.single_le_sum (f := fun d : Fin 8 => (z d) ^ 2)
          (fun d _ => sq_nonneg (z d)) (Finset.mem_univ c)
        omega
      by_contra h
      have hge2 : 2 ≤ z c ∨ z c ≤ -2 := by omega
      rcases hge2 with h1 | h1 <;> nlinarith
    have ha_ex : ∃ a : Fin 8, z a ≠ 0 := by
      by_contra hall; push Not at hall
      have : (∑ c : Fin 8, (z c) ^ 2) = 0 := Finset.sum_eq_zero fun c _ => by simp [hall c]
      omega
    rcases ha_ex with ⟨a, ha⟩
    have ha_sq : (z a) ^ 2 = 1 := by rcases hz_small a with h | h | h <;> [norm_num [h]; exact absurd h ha; norm_num [h]]
    have hsum_a : (∑ c ∈ Finset.univ.erase a, (z c) ^ 2) = 1 := by
      have h1 := Finset.add_sum_erase Finset.univ (fun c : Fin 8 => (z c) ^ 2) (Finset.mem_univ a)
      omega
    have hb_ex : ∃ b ∈ Finset.univ.erase a, z b ≠ 0 := by
      by_contra hall; push Not at hall
      have : (∑ c ∈ Finset.univ.erase a, (z c) ^ 2) = 0 := Finset.sum_eq_zero fun c hc => by simp [hall c hc]
      omega
    rcases hb_ex with ⟨b, hb_mem, hb⟩
    have hba : b ≠ a := (Finset.mem_erase.mp hb_mem).1
    have hb_sq : (z b) ^ 2 = 1 := by rcases hz_small b with h | h | h <;> [norm_num [h]; exact absurd h hb; norm_num [h]]
    have hsum_ab : (∑ c ∈ (Finset.univ.erase a).erase b, (z c) ^ 2) = 0 := by
      have h1 := Finset.add_sum_erase (Finset.univ.erase a) (fun c : Fin 8 => (z c) ^ 2) hb_mem
      omega
    have hrest_zero : ∀ c : Fin 8, c ≠ a → c ≠ b → z c = 0 := by
      intro c hca hcb
      have hc_mem : c ∈ (Finset.univ.erase a).erase b :=
        Finset.mem_erase.mpr ⟨hcb, Finset.mem_erase.mpr ⟨hca, Finset.mem_univ c⟩⟩
      have hsq0 : (z c) ^ 2 = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg (fun d _ => sq_nonneg (z d))).mp hsum_ab c hc_mem
      nlinarith
    -- Order {a, b} into i < j
    have hij_ex : ∃ i j : Fin 8, i < j ∧ (z i = 1 ∨ z i = -1) ∧ (z j = 1 ∨ z j = -1) ∧
        ∀ c : Fin 8, c ≠ i → c ≠ j → z c = 0 := by
      have hza : z a = 1 ∨ z a = -1 := by rcases hz_small a with h | h | h <;> [exact Or.inr h; exact absurd h ha; exact Or.inl h]
      have hzb : z b = 1 ∨ z b = -1 := by rcases hz_small b with h | h | h <;> [exact Or.inr h; exact absurd h hb; exact Or.inl h]
      rcases lt_or_gt_of_ne hba with hlt | hgt
      · exact ⟨b, a, hlt, hzb, hza, fun c hcb hca => hrest_zero c hca hcb⟩
      · exact ⟨a, b, hgt, hza, hzb, hrest_zero⟩
    rcases hij_ex with ⟨i, j, hij, hzi, hzj, hzero⟩
    rcases d8Pair_surj i j hij with ⟨idx, hidx⟩
    have hij_ne : i.1 ≠ j.1 := by omega
    rcases hzi with hi1 | hi1 <;> rcases hzj with hj1 | hj1
    · refine ⟨⟨idx.1, by omega⟩, Or.inl ?_⟩
      ext c
      have hlt28 : idx.1 < 28 := idx.2
      simp only [E8PhiPos, e8Root2, hlt28, ↓reduceDIte, hidx, hz c]
      by_cases hci : c = i
      · subst hci; simp [hi1]
      · by_cases hcj : c = j
        · subst hcj; simp [hj1, Ne.symm hij_ne]
        · have hci' : c.1 ≠ i.1 := fun h => hci (Fin.ext h)
          have hcj' : c.1 ≠ j.1 := fun h => hcj (Fin.ext h)
          simp [hci', hcj', hzero c hci hcj]
    · refine ⟨⟨28 + idx.1, by omega⟩, Or.inr ?_⟩
      ext c
      have h1 : ¬ (28 + idx.1 < 28) := by omega
      have h2 : 28 + idx.1 < 56 := by omega
      have hsub : 28 + idx.1 - 28 = idx.1 := by omega
      have hneg : (-(E8PhiPos ⟨28 + idx.1, by omega⟩)).ofLp c = -(E8PhiPos ⟨28 + idx.1, by omega⟩).ofLp c := rfl
      rw [hneg, hz c]
      simp only [E8PhiPos, e8Root2, h1, h2, ↓reduceDIte, hsub, hidx]
      by_cases hci : c = i
      · subst hci; simp [hi1]
      · by_cases hcj : c = j
        · subst hcj; simp [hj1, Ne.symm hij_ne]
        · have hci' : c.1 ≠ i.1 := fun h => hci (Fin.ext h)
          have hcj' : c.1 ≠ j.1 := fun h => hcj (Fin.ext h)
          simp [hci', hcj', hzero c hci hcj]
    · refine ⟨⟨28 + idx.1, by omega⟩, Or.inl ?_⟩
      ext c
      have h1 : ¬ (28 + idx.1 < 28) := by omega
      have h2 : 28 + idx.1 < 56 := by omega
      have hsub : 28 + idx.1 - 28 = idx.1 := by omega
      rw [hz c]
      simp only [E8PhiPos, e8Root2, h1, h2, ↓reduceDIte, hsub, hidx]
      by_cases hci : c = i
      · subst hci; simp [hi1]
      · by_cases hcj : c = j
        · subst hcj; simp [hj1, Ne.symm hij_ne]
        · have hci' : c.1 ≠ i.1 := fun h => hci (Fin.ext h)
          have hcj' : c.1 ≠ j.1 := fun h => hcj (Fin.ext h)
          simp [hci', hcj', hzero c hci hcj]
    · refine ⟨⟨idx.1, by omega⟩, Or.inr ?_⟩
      ext c
      have hlt28 : idx.1 < 28 := idx.2
      have hneg : (-(E8PhiPos ⟨idx.1, by omega⟩)).ofLp c = -(E8PhiPos ⟨idx.1, by omega⟩).ofLp c := rfl
      rw [hneg, hz c]
      simp only [E8PhiPos, e8Root2, hlt28, ↓reduceDIte, hidx]
      by_cases hci : c = i
      · subst hci; simp [hi1]
      · by_cases hcj : c = j
        · subst hcj; simp [hj1, Ne.symm hij_ne]
        · have hci' : c.1 ≠ i.1 := fun h => hci (Fin.ext h)
          have hcj' : c.1 ≠ j.1 := fun h => hcj (Fin.ext h)
          simp [hci', hcj', hzero c hci hcj]
  · -- Half-integer case (D_8 + 1/2): ∑ (2 z c + 1)^2 = 8
    have hsum_r : (∑ c : Fin 8, (2 * (z c : ℝ) + 1) ^ 2) = 8 := by
      rw [norm_sq_vec8] at hnorm
      have h1 : 4 * (∑ c : Fin 8, r.ofLp c * r.ofLp c) = ∑ c : Fin 8, (2 * (z c : ℝ) + 1) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun c _ => by rw [hz c]; ring
      linarith
    have hsum_z : (∑ c : Fin 8, (2 * z c + 1) ^ 2) = 8 := by
      have : ((∑ c : Fin 8, (2 * z c + 1) ^ 2 : ℤ) : ℝ) = ((8 : ℤ) : ℝ) := by
        push_cast; exact hsum_r
      exact_mod_cast this
    have hge1 : ∀ c : Fin 8, 1 ≤ (2 * z c + 1) ^ 2 := fun c => by
      have hne : 2 * z c + 1 ≠ 0 := by omega
      have hpos : 0 < (2 * z c + 1) ^ 2 := sq_pos_of_ne_zero hne
      omega
    have h01 : ∀ c : Fin 8, z c = 0 ∨ z c = -1 := by
      intro c
      have hsq1 : (2 * z c + 1) ^ 2 = 1 := by
        have hsum_other : (∑ d ∈ Finset.univ.erase c, (1 : ℤ)) ≤ ∑ d ∈ Finset.univ.erase c, (2 * z d + 1) ^ 2 :=
          Finset.sum_le_sum fun d _ => hge1 d
        have hcard : (∑ _d ∈ Finset.univ.erase c, (1 : ℤ)) = 7 := by simp
        have herase := Finset.add_sum_erase Finset.univ (fun d : Fin 8 => (2 * z d + 1) ^ 2) (Finset.mem_univ c)
        have hc_ge := hge1 c
        omega
      by_contra h
      have : 1 ≤ z c ∨ z c ≤ -2 := by omega
      rcases this with h1 | h1 <;> nlinarith
    rcases h01 7 with hz7 | hz7
    · rcases e8PhiPos_halfInt_pos7 r z hz hev h01 hz7 with ⟨v, hv⟩
      exact ⟨v, Or.inl hv⟩
    · -- Negate r so coordinate 7 becomes +1/2
      let z' : Fin 8 → ℤ := fun c => -z c - 1
      have hz' : ∀ c : Fin 8, (-r).ofLp c = (z' c : ℝ) + 1 / 2 := fun c => by
        have h1 : (-r).ofLp c = -(r.ofLp c) := rfl
        rw [h1, hz c]; dsimp [z']; push_cast; ring
      have hev' : Even (∑ c : Fin 8, z' c) := by
        rcases hev with ⟨t, ht⟩
        refine ⟨-t - 4, ?_⟩
        have hsum : (∑ c : Fin 8, (-z c - 1)) = -(∑ c : Fin 8, z c) - 8 := by
          simp [Finset.sum_sub_distrib, Finset.sum_neg_distrib]
        dsimp [z']; rw [hsum, ht]; ring
      have h01' : ∀ c : Fin 8, z' c = 0 ∨ z' c = -1 := fun c => by
        dsimp [z']; rcases h01 c with h | h <;> omega
      have hz7' : z' 7 = 0 := by dsimp [z']; omega
      rcases e8PhiPos_halfInt_pos7 (-r) z' hz' hev' h01' hz7' with ⟨v, hv⟩
      exact ⟨v, Or.inr (by rw [← hv, neg_neg])⟩

lemma E8Unconditional.checkLastPos_ok : checkLastPos = true := by
  decide +kernel

lemma E8Unconditional.e8Root2_lastPos (v : Fin 120) :
    0 < e8Root2 v (lastPos v) ∧ ∀ c : Fin 8, lastPos v < c → e8Root2 v c = 0 := by
  have h := List.all_eq_true.mp checkLastPos_ok v (mem_fin120List v)
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  refine ⟨h.1, fun c hc => ?_⟩
  have h2 := List.all_eq_true.mp h.2 c (mem_fin8List c)
  simp only [hc, ↓reduceIte, beq_iff_eq] at h2
  exact h2

lemma E8Unconditional.e8PhiPos_ne_neg (v w : Fin 120) : E8PhiPos v ≠ -(E8PhiPos w) := by
  intro heq
  have hcoord : ∀ c : Fin 8, e8Root2 v c = -(e8Root2 w c) := by
    intro c
    have hc : (E8PhiPos v).ofLp c = (-(E8PhiPos w)).ofLp c := congrArg (fun x : Vec8 => x.ofLp c) heq
    have hneg : (-(E8PhiPos w)).ofLp c = -((e8Root2 w c : ℝ) / 2) := rfl
    rw [hneg] at hc
    simp only [E8PhiPos] at hc
    have : (e8Root2 v c : ℝ) = (-(e8Root2 w c) : ℤ) := by push_cast; linarith
    exact_mod_cast this
  rcases e8Root2_lastPos v with ⟨hv_pos, hv_zero⟩
  rcases e8Root2_lastPos w with ⟨hw_pos, hw_zero⟩
  rcases lt_trichotomy (lastPos v) (lastPos w) with hlt | heql | hgt
  · have h1 := hv_zero (lastPos w) hlt
    have h2 := hcoord (lastPos w)
    omega
  · have h2 := hcoord (lastPos v)
    rw [heql] at h2 hv_pos
    omega
  · have h1 := hw_zero (lastPos v) hgt
    have h2 := hcoord (lastPos v)
    omega

lemma E8Unconditional.checkRootDecode_ok : checkRootDecode = true := by
  decide +kernel

lemma E8Unconditional.e8PhiPos_injective : Function.Injective E8PhiPos := by
  intro v w heq
  have hcoord : e8Root2 v = e8Root2 w := by
    funext c
    have hc : (E8PhiPos v).ofLp c = (E8PhiPos w).ofLp c := congrArg (fun x : Vec8 => x.ofLp c) heq
    simp only [E8PhiPos] at hc
    have : (e8Root2 v c : ℝ) = (e8Root2 w c : ℝ) := by linarith
    exact_mod_cast this
  have hv := beq_iff_eq.mp (List.all_eq_true.mp checkRootDecode_ok v (mem_fin120List v))
  have hw := beq_iff_eq.mp (List.all_eq_true.mp checkRootDecode_ok w (mem_fin120List w))
  apply Fin.ext
  rw [← hv, ← hw, hcoord]

lemma E8Unconditional.simpleRefl_e8PhiPos_exists (i : Fin 8) (v : Fin 120) :
    ∃ w : Fin 120, simpleRefl i (E8PhiPos v) = E8PhiPos w ∨ simpleRefl i (E8PhiPos v) = -(E8PhiPos w) := by
  have hr_e8 : InE8 (simpleRefl i (E8PhiPos v)) := inE8_simpleRefl i _ (inE8_e8PhiPos v)
  have hr_norm : ‖simpleRefl i (E8PhiPos v)‖ ^ 2 = 2 := by
    rw [norm_simpleRefl, e8PhiPos_norm_sq]
  exact e8PhiPos_surj_norm_sq_two _ hr_e8 hr_norm

noncomputable def E8Unconditional.reflMap (i : Fin 8) (v : Fin 120) : Fin 120 :=
  (simpleRefl_e8PhiPos_exists i v).choose

lemma E8Unconditional.reflMap_spec (i : Fin 8) (v : Fin 120) :
    simpleRefl i (E8PhiPos v) = E8PhiPos (reflMap i v) ∨
    simpleRefl i (E8PhiPos v) = -(E8PhiPos (reflMap i v)) :=
  (simpleRefl_e8PhiPos_exists i v).choose_spec

lemma E8Unconditional.reflMap_involutive (i : Fin 8) (v : Fin 120) :
    reflMap i (reflMap i v) = v := by
  have h1 := reflMap_spec i v
  have h2 := reflMap_spec i (reflMap i v)
  have hcomb : E8PhiPos v = E8PhiPos (reflMap i (reflMap i v)) ∨
      E8PhiPos v = -(E8PhiPos (reflMap i (reflMap i v))) := by
    rcases h1 with h1p | h1n
    · have ha : E8PhiPos v = simpleRefl i (E8PhiPos (reflMap i v)) := by
        rw [← h1p, simpleRefl_involutive]
      rwa [← ha] at h2
    · have ha : E8PhiPos v = -(simpleRefl i (E8PhiPos (reflMap i v))) := by
        have := congrArg (simpleRefl i) h1n
        rw [simpleRefl_involutive, simpleRefl_neg] at this
        exact this
      rcases h2 with h2p | h2n
      · right; rw [ha, h2p]
      · left; rw [ha, h2n, neg_neg]
  rcases hcomb with hp | hn
  · exact (e8PhiPos_injective hp).symm
  · exact False.elim (e8PhiPos_ne_neg _ _ hn)

noncomputable def E8Unconditional.reflEquiv (i : Fin 8) : Equiv.Perm (Fin 120) where
  toFun := reflMap i
  invFun := reflMap i
  left_inv := reflMap_involutive i
  right_inv := reflMap_involutive i

lemma E8Unconditional.blochForm_simpleRefl (i : Fin 8) (k u : Vec8) :
    blochForm E8PhiPos (simpleRefl i k) (simpleRefl i u) = blochForm E8PhiPos k u := by
  unfold blochForm
  rw [← Equiv.sum_comp (reflEquiv i)]
  refine Finset.sum_congr rfl fun v _ => ?_
  have hinv_k : inner ℝ (simpleRefl i k) (E8PhiPos (reflEquiv i v)) =
      inner ℝ k (simpleRefl i (E8PhiPos (reflMap i v))) := by
    calc
      inner ℝ (simpleRefl i k) (E8PhiPos (reflEquiv i v))
          = inner ℝ (simpleRefl i (simpleRefl i k)) (simpleRefl i (E8PhiPos (reflMap i v))) :=
            (inner_simpleRefl i _ _).symm
      _ = inner ℝ k (simpleRefl i (E8PhiPos (reflMap i v))) := by rw [simpleRefl_involutive]
  have hinv_u : inner ℝ (simpleRefl i u) (E8PhiPos (reflEquiv i v)) =
      inner ℝ u (simpleRefl i (E8PhiPos (reflMap i v))) := by
    calc
      inner ℝ (simpleRefl i u) (E8PhiPos (reflEquiv i v))
          = inner ℝ (simpleRefl i (simpleRefl i u)) (simpleRefl i (E8PhiPos (reflMap i v))) :=
            (inner_simpleRefl i _ _).symm
      _ = inner ℝ u (simpleRefl i (E8PhiPos (reflMap i v))) := by rw [simpleRefl_involutive]
  rw [hinv_k, hinv_u, norm_simpleRefl]
  rcases reflMap_spec i (reflMap i v) with hp | hn
  · rw [hp, reflMap_involutive]
  · rw [hn, reflMap_involutive, inner_neg_right, inner_neg_right, mul_neg, Real.cos_neg, neg_sq]

lemma E8Unconditional.norm_applyWord (w : List (Fin 8)) (x : Vec8) :
    ‖applyWord w x‖ = ‖x‖ := by
  induction w with
  | nil => simp [applyWord]
  | cons i w ih => simp [applyWord, norm_simpleRefl, ih]

lemma E8Unconditional.inner_applyWord (w : List (Fin 8)) (x y : Vec8) :
    inner ℝ (applyWord w x) (applyWord w y) = inner ℝ x y := by
  induction w with
  | nil => simp [applyWord]
  | cons i w ih => simp [applyWord, inner_simpleRefl, ih]

lemma E8Unconditional.applyWord_append (w1 w2 : List (Fin 8)) (x : Vec8) :
    applyWord (w1 ++ w2) x = applyWord w1 (applyWord w2 x) := by
  induction w1 with
  | nil => simp [applyWord]
  | cons i w1 ih => simp [applyWord, ih]

lemma E8Unconditional.applyWord_reverse (w : List (Fin 8)) (x : Vec8) :
    applyWord w.reverse (applyWord w x) = x := by
  induction w with
  | nil => simp [applyWord]
  | cons i w ih =>
    simp only [List.reverse_cons, applyWord, applyWord_append, simpleRefl_involutive, ih]

lemma E8Unconditional.inner_applyWord_eq (w : List (Fin 8)) (x y : Vec8) :
    inner ℝ (applyWord w x) y = inner ℝ x (applyWord w.reverse y) := by
  calc
    inner ℝ (applyWord w x) y
        = inner ℝ (applyWord w.reverse (applyWord w x)) (applyWord w.reverse y) :=
          (inner_applyWord w.reverse _ _).symm
    _ = inner ℝ x (applyWord w.reverse y) := by rw [applyWord_reverse]

lemma E8Unconditional.blochForm_applyWord (w : List (Fin 8)) (k u : Vec8) :
    blochForm E8PhiPos (applyWord w k) (applyWord w u) = blochForm E8PhiPos k u := by
  induction w with
  | nil => simp [applyWord]
  | cons i w ih => simp [applyWord, blochForm_simpleRefl, ih]

lemma E8Unconditional.simpleRefl_signedRoot (i : Fin 8) (s : Bool × Fin 120) :
    ∃ s' : Bool × Fin 120, simpleRefl i (signedRoot s) = signedRoot s' := by
  rcases s with ⟨b, v⟩
  unfold signedRoot
  cases b
  · dsimp
    rcases reflMap_spec i v with hp | hn
    · exact ⟨(false, reflMap i v), hp⟩
    · exact ⟨(true, reflMap i v), hn⟩
  · dsimp
    rw [simpleRefl_neg]
    rcases reflMap_spec i v with hp | hn
    · exact ⟨(true, reflMap i v), by simp [hp]⟩
    · exact ⟨(false, reflMap i v), by simp [hn]⟩

lemma E8Unconditional.applyWord_signedRoot (w : List (Fin 8)) (s : Bool × Fin 120) :
    ∃ s' : Bool × Fin 120, applyWord w (signedRoot s) = signedRoot s' := by
  induction w with
  | nil => exact ⟨s, rfl⟩
  | cons i w ih =>
    rcases ih with ⟨s1, hs1⟩
    rcases simpleRefl_signedRoot i s1 with ⟨s2, hs2⟩
    exact ⟨s2, by simp [applyWord, hs1, hs2]⟩

lemma E8Unconditional.basisRoot_sum_int :
    ∀ c d : Fin 8,
      (if (basisRoot1 c).1 then -e8Root2 (basisRoot1 c).2 d else e8Root2 (basisRoot1 c).2 d) +
      (if (basisRoot2 c).1 then -e8Root2 (basisRoot2 c).2 d else e8Root2 (basisRoot2 c).2 d) =
      if d = c then 4 else 0 := by
  decide

lemma E8Unconditional.coord_eq_half_sum_roots (x : Vec8) (c : Fin 8) :
    x.ofLp c = (inner ℝ x (signedRoot (basisRoot1 c)) + inner ℝ x (signedRoot (basisRoot2 c))) / 2 := by
  rw [inner_vec8, inner_vec8, ← Finset.sum_add_distrib]
  have hterm : ∀ d : Fin 8,
      x.ofLp d * (signedRoot (basisRoot1 c)).ofLp d + x.ofLp d * (signedRoot (basisRoot2 c)).ofLp d =
      x.ofLp d * (if d = c then (2 : ℝ) else 0) := by
    intro d
    have hint := basisRoot_sum_int c d
    have h1 : (signedRoot (basisRoot1 c)).ofLp d =
        ((if (basisRoot1 c).1 then -e8Root2 (basisRoot1 c).2 d else e8Root2 (basisRoot1 c).2 d : Int) : ℝ) / 2 := by
      unfold signedRoot
      cases (basisRoot1 c).1
      · simp [E8PhiPos]
      · have : (-(E8PhiPos (basisRoot1 c).2)).ofLp d = -((e8Root2 (basisRoot1 c).2 d : ℝ) / 2) := rfl
        simp [this]; ring
    have h2 : (signedRoot (basisRoot2 c)).ofLp d =
        ((if (basisRoot2 c).1 then -e8Root2 (basisRoot2 c).2 d else e8Root2 (basisRoot2 c).2 d : Int) : ℝ) / 2 := by
      unfold signedRoot
      cases (basisRoot2 c).1
      · simp [E8PhiPos]
      · have : (-(E8PhiPos (basisRoot2 c).2)).ofLp d = -((e8Root2 (basisRoot2 c).2 d : ℝ) / 2) := rfl
        simp [this]; ring
    rw [h1, h2, ← mul_add, ← add_div, ← Int.cast_add, hint]
    by_cases hdc : d = c <;> simp only [hdc, ↓reduceIte, Int.cast_ofNat, Int.cast_zero] <;> ring
  simp_rw [hterm]
  rw [Finset.sum_eq_single c]
  · simp
  · intro d _ hdc; simp [hdc]
  · intro hc; exact absurd (Finset.mem_univ c) hc

lemma E8Unconditional.weylOrbit_finite (x0 : Vec8) :
    ({ y : Vec8 | ∃ w : List (Fin 8), y = applyWord w x0 }).Finite := by
  let Φ : (Fin 8 → (Bool × Fin 120) × (Bool × Fin 120)) → Vec8 :=
    fun f => WithLp.toLp 2 (fun c : Fin 8 =>
      (inner ℝ x0 (signedRoot (f c).1) + inner ℝ x0 (signedRoot (f c).2)) / 2)
  refine (Set.finite_range Φ).subset ?_
  intro y hy
  rcases hy with ⟨w, rfl⟩
  have h1 : ∀ c : Fin 8, ∃ s1 : Bool × Fin 120, applyWord w.reverse (signedRoot (basisRoot1 c)) = signedRoot s1 :=
    fun c => applyWord_signedRoot w.reverse (basisRoot1 c)
  have h2 : ∀ c : Fin 8, ∃ s2 : Bool × Fin 120, applyWord w.reverse (signedRoot (basisRoot2 c)) = signedRoot s2 :=
    fun c => applyWord_signedRoot w.reverse (basisRoot2 c)
  choose s1 hs1 using h1
  choose s2 hs2 using h2
  refine ⟨fun c => (s1 c, s2 c), ?_⟩
  ext c
  have hcoord := coord_eq_half_sum_roots (applyWord w x0) c
  rw [hcoord, inner_applyWord_eq, inner_applyWord_eq, hs1 c, hs2 c]

lemma E8Unconditional.weylVec_dot_simpleRoot2 :
    ∀ i : Fin 8, ∑ c : Fin 8, weylVecInt c * simpleRoot2 i c = 2 := by
  decide

lemma E8Unconditional.inner_weylVec_simpleRoot (i : Fin 8) :
    inner ℝ weylVec (simpleRoot i) = 1 := by
  rw [inner_vec8]
  have h1 : (∑ c : Fin 8, weylVec.ofLp c * (simpleRoot i).ofLp c) =
      (∑ c : Fin 8, (weylVecInt c : ℝ) * (simpleRoot2 i c : ℝ)) / 2 := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun c _ => by simp only [weylVec, simpleRoot]; ring
  rw [h1]
  have hcast : (∑ c : Fin 8, (weylVecInt c : ℝ) * (simpleRoot2 i c : ℝ)) = 2 := by
    have h := weylVec_dot_simpleRoot2 i
    have : ((∑ c : Fin 8, weylVecInt c * simpleRoot2 i c : Int) : ℝ) = (2 : Int) := by exact_mod_cast h
    simpa using this
  rw [hcast]
  norm_num

lemma E8Unconditional.weyl_chamber_descent (x0 : Vec8)
    (hvor : ∀ s : Bool × Fin 120, inner ℝ x0 (signedRoot s) ≤ 1) :
    ∃ w : List (Fin 8),
      (∀ i : Fin 8, 0 ≤ inner ℝ (applyWord w x0) (simpleRoot i)) ∧
      inner ℝ (applyWord w x0) (E8PhiPos (27 : Fin 120)) ≤ 1 := by
  have hfin := weylOrbit_finite x0
  let S : Finset Vec8 := hfin.toFinset
  have hne : S.Nonempty := ⟨x0, hfin.mem_toFinset.mpr ⟨[], rfl⟩⟩
  rcases Finset.exists_max_image S (fun y => inner ℝ y weylVec) hne with ⟨x, hxS, hxmax⟩
  rcases hfin.mem_toFinset.mp hxS with ⟨w, rfl⟩
  refine ⟨w, ?_, ?_⟩
  · intro i
    have hmem : simpleRefl i (applyWord w x0) ∈ S :=
      hfin.mem_toFinset.mpr ⟨i :: w, rfl⟩
    have hle := hxmax _ hmem
    have hexp : inner ℝ (simpleRefl i (applyWord w x0)) weylVec =
        inner ℝ (applyWord w x0) weylVec - inner ℝ (applyWord w x0) (simpleRoot i) := by
      unfold simpleRefl
      rw [inner_sub_left, inner_smul_left, real_inner_comm weylVec (simpleRoot i),
          inner_weylVec_simpleRoot]
      simp only [conj_trivial, mul_one]
    linarith
  · rw [inner_applyWord_eq]
    have hhigh : E8PhiPos (27 : Fin 120) = signedRoot (false, (27 : Fin 120)) := rfl
    rw [hhigh]
    rcases applyWord_signedRoot w.reverse (false, (27 : Fin 120)) with ⟨s', hs'⟩
    rw [hs']
    exact hvor s'

/-! #### Step C Proof: Exact Bourbaki Alcove Barycentric Coordinates -/

lemma E8Unconditional.kacMarkInt_pos : ∀ i : Fin 8, 0 < kacMarkInt i := by
  decide

lemma E8Unconditional.kac_highest_root_int :
    ∀ c : Fin 8, (∑ i : Fin 8, kacMarkInt i * simpleRoot2 i c) = e8Root2 (27 : Fin 120) c := by
  decide

lemma E8Unconditional.alcove_dual_int :
    ∀ c d : Fin 8,
      (∑ i : Fin 8, kacMarkInt i * e8AlcoveNum ⟨i.1 + 1, by omega⟩ c * simpleRoot2 i d) =
      if d = c then 240 else 0 := by
  decide

lemma E8Unconditional.inSimplex_e8Alcove_of_chamber (x : Vec8)
    (hdom : ∀ i : Fin 8, 0 ≤ inner ℝ x (simpleRoot i))
    (hhigh : inner ℝ x (E8PhiPos (27 : Fin 120)) ≤ 1) :
    InSimplex E8Alcove x := by
  let α : Fin 9 → ℝ := fun r =>
    match r with
    | ⟨0, _⟩ => 1 - inner ℝ x (E8PhiPos (27 : Fin 120))
    | ⟨k + 1, hk⟩ => (kacMarkInt ⟨k, by omega⟩ : ℝ) * inner ℝ x (simpleRoot ⟨k, by omega⟩)
  refine ⟨α, ?_, ?_, ?_⟩
  · intro r
    rcases r with ⟨r_val, hr⟩
    cases r_val with
    | zero => dsimp [α]; linarith
    | succ k =>
      dsimp [α]
      have hkpos : (0 : ℝ) < (kacMarkInt ⟨k, by omega⟩ : ℝ) := by
        exact_mod_cast kacMarkInt_pos ⟨k, by omega⟩
      exact mul_nonneg (le_of_lt hkpos) (hdom ⟨k, by omega⟩)
  · rw [Fin.sum_univ_succ]
    have hsum_kac :
        (∑ i : Fin 8, α i.succ) = inner ℝ x (E8PhiPos (27 : Fin 120)) := by
      have h1 : (∑ i : Fin 8, α i.succ) =
          ∑ i : Fin 8, ∑ c : Fin 8, x.ofLp c * ((kacMarkInt i : ℝ) * (simpleRoot2 i c : ℝ) / 2) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        change (kacMarkInt i : ℝ) * inner ℝ x (simpleRoot i) = _
        rw [inner_vec8, Finset.mul_sum]
        refine Finset.sum_congr rfl fun c _ => by simp only [simpleRoot]; ring
      rw [h1, Finset.sum_comm, inner_vec8]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [← Finset.mul_sum]
      have hcast : (∑ i : Fin 8, (kacMarkInt i : ℝ) * (simpleRoot2 i c : ℝ) / 2) =
          (e8Root2 (27 : Fin 120) c : ℝ) / 2 := by
        rw [← Finset.sum_div]
        have hi := kac_highest_root_int c
        have hcr : ((∑ i : Fin 8, kacMarkInt i * simpleRoot2 i c : Int) : ℝ) =
            (e8Root2 (27 : Fin 120) c : ℝ) := by exact_mod_cast hi
        push_cast at hcr
        rw [hcr]
      simp only [E8PhiPos, hcast]
    rw [hsum_kac]
    dsimp [α]
    ring
  · ext c
    have hsum_coord : ∀ s : Finset (Fin 9),
        (∑ r ∈ s, α r • E8Alcove r).ofLp c = ∑ r ∈ s, α r * (E8Alcove r).ofLp c := by
      intro s
      induction s using Finset.cons_induction with
      | empty => simp
      | cons a s ha ih =>
        rw [Finset.sum_cons, Finset.sum_cons]
        change (α a • E8Alcove a).ofLp c + (∑ r ∈ s, α r • E8Alcove r).ofLp c = _
        rw [ih]
        rfl
    rw [hsum_coord Finset.univ, Fin.sum_univ_succ]
    have hzero0 : (E8Alcove 0).ofLp c = 0 := by simp [E8Alcove, e8AlcoveNum]
    rw [hzero0, mul_zero, zero_add]
    have h1 : (∑ i : Fin 8, α i.succ * (E8Alcove i.succ).ofLp c) =
        ∑ i : Fin 8, ∑ d : Fin 8,
          x.ofLp d * ((kacMarkInt i : ℝ) * (e8AlcoveNum ⟨i.1 + 1, by omega⟩ c : ℝ) * (simpleRoot2 i d : ℝ) / 240) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      change ((kacMarkInt i : ℝ) * inner ℝ x (simpleRoot i)) * ((e8AlcoveNum ⟨i.1 + 1, by omega⟩ c : ℝ) / 120) = _
      rw [inner_vec8, Finset.mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun d _ => by simp only [simpleRoot]; ring
    rw [h1, Finset.sum_comm]
    have hinner_d : ∀ d : Fin 8,
        (∑ i : Fin 8, x.ofLp d *
          ((kacMarkInt i : ℝ) * (e8AlcoveNum ⟨i.1 + 1, by omega⟩ c : ℝ) * (simpleRoot2 i d : ℝ) / 240)) =
        if d = c then x.ofLp d else 0 := by
      intro d
      rw [← Finset.mul_sum, ← Finset.sum_div]
      have hd := alcove_dual_int c d
      have hcr : ((∑ i : Fin 8, kacMarkInt i * e8AlcoveNum ⟨i.1 + 1, by omega⟩ c * simpleRoot2 i d : Int) : ℝ) =
          ((if d = c then (240 : Int) else 0 : Int) : ℝ) := by exact_mod_cast hd
      push_cast at hcr
      by_cases hdc : d = c
      · simp only [hdc, ↓reduceIte] at hcr ⊢
        rw [hcr]; ring
      · simp only [hdc, ↓reduceIte] at hcr ⊢
        rw [hcr]; ring
    simp_rw [hinner_d]
    rw [Finset.sum_eq_single c]
    · simp
    · intro d _ hdc; simp [hdc]
    · intro hc; exact absurd (Finset.mem_univ c) hc

/-! #### Part 5: Main Theorem (`hweyl_reduce_e8`) & Unconditional Corollaries -/

/-- MAIN THEOREM (Discharges Paper #1's Final Remaining Hypothesis `hweyl_reduce`):
    Every wavevector `k ∈ ℝ⁸` either reduces via an E_8 translation and a finite Weyl
    isometry in `W(E_8)` to a nonzero point `k'` in the Bourbaki fundamental alcove
    `E8Alcove` preserving `blochForm E8PhiPos` up to an orthogonal reparametrization of `u`,
    or satisfies `blochForm E8PhiPos k u = 0` identically for all `u`. -/
theorem E8Unconditional.hweyl_reduce_e8 :
    ∀ k : Vec8, (∃ k' : Vec8, InSimplex E8Alcove k' ∧ k' ≠ 0 ∧
      ∀ u : Vec8, ∃ u' : Vec8, ‖u'‖ = ‖u‖ ∧ blochForm E8PhiPos k u = blochForm E8PhiPos k' u') ∨
      (∀ u : Vec8, blochForm E8PhiPos k u = 0) := by
  intro k
  let q := nearestE8 k
  let x0 := k - q
  by_cases hx0 : x0 = 0
  · right
    have hk_eq : k = q := sub_eq_zero.mp hx0
    rw [hk_eq]
    exact blochForm_eq_zero_of_inE8 q (nearestE8_inE8 k)
  · left
    have hvor : ∀ s : Bool × Fin 120, inner ℝ x0 (signedRoot s) ≤ 1 :=
      voronoi_inner_signedRoot_le_one k
    rcases weyl_chamber_descent x0 hvor with ⟨w, hdom, hhigh⟩
    refine ⟨applyWord w x0, inSimplex_e8Alcove_of_chamber _ hdom hhigh, ?_, ?_⟩
    · intro hzero
      have hnorm0 : ‖x0‖ = 0 := by
        rw [← norm_applyWord w x0, hzero, norm_zero]
      exact hx0 (norm_eq_zero.mp hnorm0)
    · intro u
      refine ⟨applyWord w u, norm_applyWord w u, ?_⟩
      calc
        blochForm E8PhiPos k u
            = blochForm E8PhiPos x0 u := (blochForm_sub_inE8 q (nearestE8_inE8 k) k u).symm
        _ = blochForm E8PhiPos (applyWord w x0) (applyWord w u) := (blochForm_applyWord w x0 u).symm

/-- Unconditional Trace-Positivity Characterization of the Dual Lattice Kernel:
    `k ∈ E_8` if and only if `blochForm E8PhiPos k u = 0` for all `u ∈ ℝ⁸`. -/
theorem E8Unconditional.inE8_iff_blochForm_zero (k : Vec8) :
    InE8 k ↔ ∀ u : Vec8, blochForm E8PhiPos k u = 0 := by
  constructor
  · exact blochForm_eq_zero_of_inE8 k
  · intro hzero
    have htrace0 : (∑ i : Fin 8, blochForm E8PhiPos k (stdBasis i)) = 0 :=
      Finset.sum_eq_zero fun i _ => hzero (stdBasis i)
    have hstd_norm : ∀ i : Fin 8, ‖stdBasis i‖ ^ 2 = 1 := by
      intro i
      rw [norm_sq_vec8]
      simp [stdBasis]
    have hstd_inner : ∀ (i : Fin 8) (v : Fin 120),
        inner ℝ (stdBasis i) (E8PhiPos v) = (E8PhiPos v).ofLp i := by
      intro i v
      rw [inner_vec8]
      simp [stdBasis]
    have htrace_eq :
        (∑ i : Fin 8, blochForm E8PhiPos k (stdBasis i)) =
        5138 * ∑ v : Fin 120, (1 - Real.cos (2 * Real.pi * inner ℝ k (E8PhiPos v))) := by
      unfold blochForm
      rw [Finset.sum_comm, Finset.mul_sum]
      refine Finset.sum_congr rfl fun v _ => ?_
      rw [← Finset.mul_sum]
      have hsum_v :
          (∑ i : Fin 8, (4817 * (inner ℝ (stdBasis i) (E8PhiPos v)) ^ 2 - 562 * ‖stdBasis i‖ ^ 2)) = 5138 := by
        simp_rw [hstd_inner, hstd_norm, Finset.sum_sub_distrib, ← Finset.mul_sum]
        have hsq : (∑ i : Fin 8, ((E8PhiPos v).ofLp i) ^ 2) = 2 := by
          have h := e8PhiPos_norm_sq v
          rw [norm_sq_vec8] at h
          simpa [sq] using h
        rw [hsq]
        norm_num
      rw [hsum_v]
      ring
    have hsum_cos0 : (∑ v : Fin 120, (1 - Real.cos (2 * Real.pi * inner ℝ k (E8PhiPos v)))) = 0 := by
      linarith
    have hcos_nonneg : ∀ v : Fin 120, v ∈ (Finset.univ : Finset (Fin 120)) →
        0 ≤ 1 - Real.cos (2 * Real.pi * inner ℝ k (E8PhiPos v)) := fun v _ => by
      linarith [Real.cos_le_one (2 * Real.pi * inner ℝ k (E8PhiPos v))]
    have hall_int : ∀ v : Fin 120, ∃ m : ℤ, inner ℝ k (E8PhiPos v) = (m : ℝ) := by
      intro v
      have hterm : 1 - Real.cos (2 * Real.pi * inner ℝ k (E8PhiPos v)) = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg hcos_nonneg).mp hsum_cos0 v (Finset.mem_univ v)
      have hcos1 : Real.cos (2 * Real.pi * inner ℝ k (E8PhiPos v)) = 1 := by linarith
      let t := inner ℝ k (E8PhiPos v)
      let m : ℤ := round t
      have habs : |t - (m : ℝ)| ≤ 1 / 2 := abs_sub_round t
      have hcos_r : Real.cos |2 * Real.pi * (t - (m : ℝ))| = Real.cos 0 := by
        rw [Real.cos_abs, Real.cos_zero]
        have harg : 2 * Real.pi * (t - (m : ℝ)) = 2 * Real.pi * t - (m : ℝ) * (2 * Real.pi) := by ring
        rw [harg, Real.cos_sub_int_mul_two_pi]
        exact hcos1
      have hle_pi : |2 * Real.pi * (t - (m : ℝ))| ≤ Real.pi := by
        rw [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2 * Real.pi)]
        nlinarith [Real.pi_pos]
      have hmem1 : |2 * Real.pi * (t - (m : ℝ))| ∈ Set.Icc (0 : ℝ) Real.pi :=
        ⟨abs_nonneg _, hle_pi⟩
      have hmem0 : (0 : ℝ) ∈ Set.Icc (0 : ℝ) Real.pi := ⟨le_refl 0, le_of_lt Real.pi_pos⟩
      have habs0 : |2 * Real.pi * (t - (m : ℝ))| = 0 :=
        Real.injOn_cos hmem1 hmem0 hcos_r
      have hmul0 : 2 * Real.pi * (t - (m : ℝ)) = 0 := abs_eq_zero.mp habs0
      have hpi : (2 * Real.pi : ℝ) ≠ 0 := by positivity
      have hsub0 : t - (m : ℝ) = 0 := (mul_eq_zero.mp hmul0).resolve_left hpi
      exact ⟨m, by linarith⟩
    have h_e0_add_e1 : inner ℝ k (E8PhiPos ⟨0, by omega⟩) = k.ofLp 0 + k.ofLp 1 := by
      rw [inner_vec8, Fin.sum_univ_eight]; simp only [E8PhiPos]; norm_num [e8Root2, d8Pair, d8PairsList]
    have h_e1_sub_e0 : inner ℝ k (E8PhiPos ⟨28, by omega⟩) = k.ofLp 1 - k.ofLp 0 := by
      rw [inner_vec8, Fin.sum_univ_eight]; simp only [E8PhiPos]; norm_num [e8Root2, d8Pair, d8PairsList]; ring
    have h_all_half : inner ℝ k (E8PhiPos ⟨56, by omega⟩) = (∑ c : Fin 8, k.ofLp c) / 2 := by
      rw [inner_vec8, Fin.sum_univ_eight, Fin.sum_univ_eight]
      simp only [E8PhiPos]
      norm_num [e8Root2, halfIntRoot2, bitSign]
      ring
    have hdiff_int : ∀ c : Fin 8, ∃ d : ℤ, k.ofLp c - k.ofLp 0 = (d : ℝ) := by
      intro c
      fin_cases c
      · exact ⟨0, by simp⟩
      · rcases hall_int ⟨28, by omega⟩ with ⟨m, hm⟩
        refine ⟨m, ?_⟩; rw [← hm, inner_vec8, Fin.sum_univ_eight]; simp only [E8PhiPos]; norm_num [e8Root2, d8Pair, d8PairsList]; ring
      · rcases hall_int ⟨29, by omega⟩ with ⟨m, hm⟩
        refine ⟨m, ?_⟩; rw [← hm, inner_vec8, Fin.sum_univ_eight]; simp only [E8PhiPos]; norm_num [e8Root2, d8Pair, d8PairsList]; ring
      · rcases hall_int ⟨30, by omega⟩ with ⟨m, hm⟩
        refine ⟨m, ?_⟩; rw [← hm, inner_vec8, Fin.sum_univ_eight]; simp only [E8PhiPos]; norm_num [e8Root2, d8Pair, d8PairsList]; ring
      · rcases hall_int ⟨31, by omega⟩ with ⟨m, hm⟩
        refine ⟨m, ?_⟩; rw [← hm, inner_vec8, Fin.sum_univ_eight]; simp only [E8PhiPos]; norm_num [e8Root2, d8Pair, d8PairsList]; ring
      · rcases hall_int ⟨32, by omega⟩ with ⟨m, hm⟩
        refine ⟨m, ?_⟩; rw [← hm, inner_vec8, Fin.sum_univ_eight]; simp only [E8PhiPos]; norm_num [e8Root2, d8Pair, d8PairsList]; ring
      · rcases hall_int ⟨33, by omega⟩ with ⟨m, hm⟩
        refine ⟨m, ?_⟩; rw [← hm, inner_vec8, Fin.sum_univ_eight]; simp only [E8PhiPos]; norm_num [e8Root2, d8Pair, d8PairsList]; ring
      · rcases hall_int ⟨34, by omega⟩ with ⟨m, hm⟩
        refine ⟨m, ?_⟩; rw [← hm, inner_vec8, Fin.sum_univ_eight]; simp only [E8PhiPos]; norm_num [e8Root2, d8Pair, d8PairsList]; ring
    choose d hd using hdiff_int
    rcases hall_int ⟨0, by omega⟩ with ⟨a, ha⟩
    rcases hall_int ⟨28, by omega⟩ with ⟨b, hb⟩
    rcases hall_int ⟨56, by omega⟩ with ⟨m56, hm56⟩
    have h2k0 : 2 * k.ofLp 0 = ((a - b : ℤ) : ℝ) := by
      push_cast; linarith [h_e0_add_e1, h_e1_sub_e0]
    by_cases hev : Even (a - b)
    · left
      rcases hev with ⟨z0, hz0⟩
      have hk0 : k.ofLp 0 = (z0 : ℝ) := by
        have : ((a - b : ℤ) : ℝ) = 2 * (z0 : ℝ) := by exact_mod_cast (by omega : a - b = 2 * z0)
        linarith
      refine ⟨fun c => z0 + d c, ?_, ?_⟩
      · intro c; push_cast; linarith [hd c]
      · have hsum_r : ((∑ c : Fin 8, (z0 + d c) : ℤ) : ℝ) = ((2 * m56 : ℤ) : ℝ) := by
          have h1 : (∑ c : Fin 8, k.ofLp c) = ∑ c : Fin 8, ((z0 + d c : ℤ) : ℝ) :=
            Finset.sum_congr rfl fun c _ => by push_cast; linarith [hd c]
          push_cast at h1 ⊢
          linarith [h_all_half, hm56]
        have hsum_z : (∑ c : Fin 8, (z0 + d c)) = 2 * m56 := by exact_mod_cast hsum_r
        exact ⟨m56, by simpa [two_mul] using hsum_z⟩
    · right
      have hodd : (a - b) % 2 = 1 := by
        have hne : (a - b) % 2 ≠ 0 := fun h0 => hev (Int.even_iff.mpr h0)
        omega
      let z0 : ℤ := (a - b - 1) / 2
      have hk0 : k.ofLp 0 = (z0 : ℝ) + 1 / 2 := by
        have hz0 : a - b = 2 * z0 + 1 := by omega
        have : ((a - b : ℤ) : ℝ) = 2 * (z0 : ℝ) + 1 := by exact_mod_cast hz0
        linarith
      refine ⟨fun c => z0 + d c, ?_, ?_⟩
      · intro c; push_cast; linarith [hd c]
      · have hsum_r : ((∑ c : Fin 8, (z0 + d c) : ℤ) : ℝ) = ((2 * (m56 - 2) : ℤ) : ℝ) := by
          have h1 : (∑ c : Fin 8, k.ofLp c) = (∑ c : Fin 8, ((z0 + d c : ℤ) : ℝ)) + 4 := by
            have hstep : (∑ c : Fin 8, k.ofLp c) = ∑ c : Fin 8, (((z0 + d c : ℤ) : ℝ) + 1 / 2) :=
              Finset.sum_congr rfl fun c _ => by push_cast; linarith [hd c]
            rw [hstep, Finset.sum_add_distrib]
            norm_num
          push_cast at h1 ⊢
          linarith [h_all_half, hm56]
        have hsum_z : (∑ c : Fin 8, (z0 + d c)) = 2 * (m56 - 2) := by exact_mod_cast hsum_r
        exact ⟨m56 - 2, by simpa [two_mul] using hsum_z⟩

/-- Direct Zero-Weyl-Hypothesis Instantiation of Frozen Spec
    `E8LocalOptimality.e8_bloch_hessian_strictly_positive_definite`:
    Given ANY valid certificate tree `T` on `E8Alcove` (discharged unconditionally by
    `E8Unconditional.e8_cert_tree_valid_mu15000` in `E8UnconditionalCert.lean`),
    the Bloch-wave Hessian `M(k)` is strictly positive definite for EVERY `k ∉ E_8` and `u ≠ 0`. -/
theorem E8Unconditional.e8_bloch_hessian_spd_of_cert_tree
    (T : CertTree)
    (hvalid : CertTreeValid E8PhiPos (11 / 20) 86620 15000 T E8Alcove)
    (k u : Vec8) (hk : ¬ InE8 k) (hu : u ≠ 0) :
    0 < blochForm E8PhiPos k u := by
  have hnot_dual : ¬ ∀ w : Vec8, blochForm E8PhiPos k w = 0 :=
    fun h => hk ((inE8_iff_blochForm_zero k).mpr h)
  exact e8_bloch_hessian_strictly_positive_definite E8PhiPos E8Alcove T
    hvalid e8Alcove_norm_le_one hweyl_reduce_e8 k u hu hnot_dual

end
