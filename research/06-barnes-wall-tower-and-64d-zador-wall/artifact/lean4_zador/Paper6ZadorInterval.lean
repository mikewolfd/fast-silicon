/-
  Paper6ZadorInterval.lean
  ========================
  Sound pure-kernel 128-bit outward-rounded integer interval arithmetic engine over `ℝ`,
  plus elementary calculus soundness proofs for Paper #6 Theorem 3:
    1. Core fixed-point intervals (`Iv := ℤ × ℤ`, `Iv.Contains x iv`) and proved soundness:
       `iv_ofInt_sound`, `iv_ofRat_sound`, `iv_add_sound`, `iv_sub_sound`,
       `iv_mul_nonneg_sound`, `iv_div_pos_sound`, `iv_sqrt_nonneg_sound`,
       `iv_pow_nonneg_sound`, `iv_atan_sound`, `iv_pi_sound`, `iv_sinh_over_z_sound`.
    2. Analytic calculus theorems:
       - Exact Bernstein antiderivative `sphereCapI_eq_bernstein : I_m(t) = (1 - t)^{m+1} S_m(t)`
       - Exact recurrence `sphereCapI_recurrence`
       - Exact derivative & antitonicity `hasDerivAt_p2Marginal`, `antitoneOn_p2Marginal`
       - Unconditional log-concave tangent bound `log_concave_integral_le_sinh`
       - Exact calculus Taylor enclosure `p1SphereEven_series_bounds`
    3. Sound interval evaluators for `unitBallVolEven`, `p1SphereEven`, `p2CapOverlapEven`
       (both Prékopa–Leindler log-concave and unconditional monotone), Dawson–Sankoff /
       Chung–Erdős union lower bounds, and Voronoi spherical CDF piecewise-power integration.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Paper6ZadorDefs
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue

open scoped BigOperators

namespace Paper6Zador

/-! ### 1. Core 128-Bit Pure-Integer Outward-Rounded Interval Engine -/

/-- Fixed-point binary precision `PREC = 128` bits (~38.5 decimal digits). -/
def IV_PREC : ℕ := 128

/-- Fixed-point scale `2^128` as `ℕ` and `ℤ`. -/
def IV_SCALE_NAT : ℕ := 2 ^ IV_PREC
def IV_SCALE : ℤ := (IV_SCALE_NAT : ℤ)

/-- Closed fixed-point integer interval `[lo / 2^128, hi / 2^128]`. -/
abbrev Iv := ℤ × ℤ

/-- Kernel call-by-value strictness combinator for `ℕ`: forces GMP `Int.add` reduction to a
ground `Nat` literal before invoking continuation `k`, preventing call-by-name thunk duplication. -/
def forceNat {α : Type*} (n : ℕ) (k : ℕ → α) : α :=
  match Int.add (Int.ofNat n) 0 with
  | Int.ofNat m => k m
  | Int.negSucc _ => k 0

/-- Kernel call-by-value strictness combinator for `ℤ`: forces `whnf` reduction to a ground
`Int.ofNat`/`Int.negSucc` constructor before invoking continuation `k`. -/
def forceInt {α : Type*} (x : ℤ) (k : ℤ → α) : α :=
  match x with
  | Int.ofNat n => k (Int.ofNat n)
  | Int.negSucc n => k (Int.negSucc n)

/-- Kernel call-by-value strictness combinator for `Iv := ℤ × ℤ`. -/
def forceIv {α : Type*} (iv : Iv) (k : Iv → α) : α :=
  match iv with
  | (Int.ofNat a, Int.ofNat b) => k (Int.ofNat a, Int.ofNat b)
  | (Int.ofNat a, Int.negSucc b) => k (Int.ofNat a, Int.negSucc b)
  | (Int.negSucc a, Int.ofNat b) => k (Int.negSucc a, Int.ofNat b)
  | (Int.negSucc a, Int.negSucc b) => k (Int.negSucc a, Int.negSucc b)

@[simp] lemma forceNat_eq {α : Type*} (n : ℕ) (k : ℕ → α) : forceNat n k = k n := by
  unfold forceNat; rfl

@[simp] lemma forceInt_eq {α : Type*} (x : ℤ) (k : ℤ → α) : forceInt x k = k x := by
  cases x <;> rfl

@[simp] lemma forceIv_eq {α : Type*} (iv : Iv) (k : Iv → α) : forceIv iv k = k iv := by
  rcases iv with ⟨a, b⟩; cases a <;> cases b <;> rfl

/-- Real scale factor `2^128 : ℝ` (stored as atomic integer cast to avoid 128-deep `npowRec` unfolding). -/
noncomputable def ivScaleR : ℝ := (IV_SCALE : ℝ)

/-- Soundness predicate: real `x` is enclosed by interval `iv`. -/
def Iv.Contains (x : ℝ) (iv : Iv) : Prop :=
  (iv.1 : ℝ) / ivScaleR ≤ x ∧ x ≤ (iv.2 : ℝ) / ivScaleR

/-- Exact integer Euclidean floor division `⌊a / b⌋` (for `b > 0`). -/
@[inline] def zFloorDiv (a b : ℤ) : ℤ := a / b

/-- Exact integer ceiling division `⌈a / b⌉ = -⌊(-a) / b⌋` (for `b > 0`). -/
@[inline] def zCeilDiv (a b : ℤ) : ℤ := -((-a) / b)

lemma ivScale_pos : (0 : ℤ) < IV_SCALE := by
  unfold IV_SCALE IV_SCALE_NAT IV_PREC
  decide +kernel

lemma ivScale_cast : (IV_SCALE : ℝ) = ivScaleR := rfl

lemma ivScaleR_pos : (0 : ℝ) < ivScaleR := by
  unfold ivScaleR
  exact_mod_cast ivScale_pos

lemma ivScaleR_eq_pow : ivScaleR = (2 : ℝ) ^ IV_PREC := by
  unfold ivScaleR IV_SCALE IV_SCALE_NAT
  push_cast
  rfl

lemma zFloorDiv_mul_le (a b : ℤ) (hb : 0 < b) :
    b * zFloorDiv a b ≤ a := by
  have hrem := Int.emod_nonneg a (ne_of_gt hb)
  have heq := Int.mul_ediv_add_emod a b
  unfold zFloorDiv
  linarith

private lemma int_pow_eq (n : ℕ) (a b : ℝ) :
    ∫ x in a..b, x ^ n = (b ^ (n + 1) - a ^ (n + 1)) / ((n : ℝ) + 1) := by
  have hne : ((n : ℝ) + 1) ≠ 0 := by positivity
  have hd : ∀ x : ℝ, HasDerivAt (fun t : ℝ => t ^ (n + 1) / ((n : ℝ) + 1)) (x ^ n) x := by
    intro x
    have h := (hasDerivAt_pow (n + 1) x).div_const ((n : ℝ) + 1)
    convert h using 1
    push_cast; field_simp [hne]
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hd x)
    ((continuous_pow n).intervalIntegrable a b)
  rw [hftc]; ring

private lemma cont_finset_sum {ι : Type*} (s : Finset ι) (f : ι → ℝ → ℝ)
    (hf : ∀ i ∈ s, Continuous (f i)) : Continuous (fun x => ∑ i ∈ s, f i x) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using continuous_const
  | insert a s ha ih =>
    have hfa : Continuous (f a) := hf a (Finset.mem_insert_self a s)
    have hfs : Continuous (fun x => ∑ i ∈ s, f i x) := ih fun i hi => hf i (Finset.mem_insert_of_mem hi)
    have heq : (fun x => ∑ i ∈ insert a s, f i x) = fun x => f a x + ∑ i ∈ s, f i x := by
      ext x; exact Finset.sum_insert ha
    rw [heq]; exact hfa.add hfs

private lemma int_finset_sum {ι : Type*} (s : Finset ι) (f : ι → ℝ → ℝ) (a b : ℝ)
    (hf : ∀ i ∈ s, Continuous (f i)) :
    ∫ x in a..b, (∑ i ∈ s, f i x) = ∑ i ∈ s, ∫ x in a..b, f i x := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert j s hj ih =>
    have hfj : Continuous (f j) := hf j (Finset.mem_insert_self j s)
    have hfs : Continuous (fun x => ∑ i ∈ s, f i x) :=
      cont_finset_sum s f fun i hi => hf i (Finset.mem_insert_of_mem hi)
    have heq : (fun x => ∑ i ∈ insert j s, f i x) = fun x => f j x + ∑ i ∈ s, f i x := by
      ext x; exact Finset.sum_insert hj
    rw [heq, Finset.sum_insert hj,
        intervalIntegral.integral_add (hfj.intervalIntegrable a b) (hfs.intervalIntegrable a b),
        ih fun i hi => hf i (Finset.mem_insert_of_mem hi)]

lemma le_zCeilDiv_mul (a b : ℤ) (hb : 0 < b) :
    a ≤ b * zCeilDiv a b := by
  have h := zFloorDiv_mul_le (-a) b hb
  unfold zCeilDiv zFloorDiv at *
  linarith

lemma zFloorDiv_nonneg {a b : ℤ} (ha : 0 ≤ a) (hb : 0 < b) :
    0 ≤ zFloorDiv a b :=
  Int.ediv_nonneg ha (le_of_lt hb)

lemma zCeilDiv_nonneg {a b : ℤ} (ha : 0 ≤ a) (hb : 0 < b) :
    0 ≤ zCeilDiv a b := by
  have h := le_zCeilDiv_mul a b hb
  nlinarith

/-- Exact integer embedding `n ↦ [n, n]`. -/
@[inline] def Iv.ofInt (n : ℤ) : Iv := (n * IV_SCALE, n * IV_SCALE)

/-- Outward-rounded rational embedding `p / q` (`q > 0`). -/
@[inline] def Iv.ofRat (p q : ℤ) : Iv :=
  (zFloorDiv (p * IV_SCALE) q, zCeilDiv (p * IV_SCALE) q)

/-- Outward-rounded interval addition. -/
@[inline] def Iv.add (a b : Iv) : Iv := (a.1 + b.1, a.2 + b.2)

/-- Outward-rounded interval subtraction. -/
@[inline] def Iv.sub (a b : Iv) : Iv := (a.1 - b.2, a.2 - b.1)

/-- Exact interval negation. -/
@[inline] def Iv.neg (a : Iv) : Iv := (-a.2, -a.1)

/-- Outward-rounded scaling by a nonnegative integer `k ≥ 0`. -/
@[inline] def Iv.mulIntNonneg (k : ℤ) (a : Iv) : Iv := (k * a.1, k * a.2)

/-- Outward-rounded division by a positive integer `k > 0`. -/
@[inline] def Iv.divIntPos (a : Iv) (k : ℤ) : Iv :=
  (zFloorDiv a.1 k, zCeilDiv a.2 k)

/-- Outward-rounded multiplication of nonnegative intervals (`0 ≤ a.1`, `0 ≤ b.1`). -/
@[inline] def Iv.mulNonneg (a b : Iv) : Iv :=
  (zFloorDiv (a.1 * b.1) IV_SCALE, zCeilDiv (a.2 * b.2) IV_SCALE)

/-- Outward-rounded division by a strictly positive interval (`0 < b.1`). -/
@[inline] def Iv.divPos (a b : Iv) : Iv :=
  let lo := if 0 ≤ a.1 then zFloorDiv (a.1 * IV_SCALE) b.2 else zFloorDiv (a.1 * IV_SCALE) b.1
  let hi := if 0 ≤ a.2 then zCeilDiv (a.2 * IV_SCALE) b.1 else zCeilDiv (a.2 * IV_SCALE) b.2
  (lo, hi)

/-- Fast 9-step bit-length approximation (`⌊log₂ n⌋` for `n < 2^512`, `0` for `n = 0`),
using only pure non-recursive shifts/comparisons for fast kernel reduction. -/
def natLog2Fast (n : ℕ) : ℕ :=
  let (b, r) := (0, n)
  let (b, r) := if (1 <<< 256) ≤ r then (b + 256, r >>> 256) else (b, r)
  let (b, r) := if (1 <<< 128) ≤ r then (b + 128, r >>> 128) else (b, r)
  let (b, r) := if (1 <<< 64)  ≤ r then (b + 64,  r >>> 64)  else (b, r)
  let (b, r) := if (1 <<< 32)  ≤ r then (b + 32,  r >>> 32)  else (b, r)
  let (b, r) := if (1 <<< 16)  ≤ r then (b + 16,  r >>> 16)  else (b, r)
  let (b, r) := if (1 <<< 8)   ≤ r then (b + 8,   r >>> 8)   else (b, r)
  let (b, r) := if (1 <<< 4)   ≤ r then (b + 4,   r >>> 4)   else (b, r)
  let (b, r) := if (1 <<< 2)   ≤ r then (b + 2,   r >>> 2)   else (b, r)
  if 2 ≤ r then b + 1 else b

/-- Structurally recursive Newton iteration for integer square root (zero `WellFounded.fix`). -/
def natSqrtNewton (n : ℕ) : ℕ → ℕ → ℕ
  | 0, g => g
  | fuel + 1, g =>
    forceNat ((g + n / g) / 2) fun next =>
      if next < g then natSqrtNewton n fuel next else g

/-- Kernel-fast exact integer square root: structurally recursive Newton's method
checked against `s^2 ≤ n < (s + 1)^2`, falling back to `Nat.sqrt n` only if `n ≥ 2^512`. -/
def fastNatSqrt (n : ℕ) : ℕ :=
  if n ≤ 1 then n else
  forceNat (1 <<< (natLog2Fast n / 2 + 1)) fun g0 =>
  forceNat (natSqrtNewton n 16 g0) fun s =>
  if s * s ≤ n then
    if n < (s + 1) * (s + 1) then s else Nat.sqrt n
  else Nat.sqrt n

/-- Outward-rounded square root of a nonnegative interval (`0 ≤ a.1`). -/
def Iv.sqrtNonneg (a : Iv) : Iv :=
  forceNat (fastNatSqrt (a.1.toNat * IV_SCALE_NAT)) fun loNat =>
  forceNat (a.2.toNat * IV_SCALE_NAT) fun rHi =>
  forceNat (fastNatSqrt rHi) fun sHi =>
  let hiNat := if sHi * sHi == rHi then sHi else sHi + 1
  ((loNat : ℤ), (hiNat : ℤ))

/-- Structurally recursive binary exponentiation helper for `Iv.powNonneg` (zero `WellFounded.fix`). -/
def Iv.powNonnegAux (a : Iv) : ℕ → ℕ → Iv
  | _, 0 => Iv.ofInt 1
  | 0, _ => Iv.ofInt 1
  | fuel + 1, e =>
    if e == 1 then a
    else
      forceIv (Iv.powNonnegAux a fuel (e / 2)) fun half =>
      forceIv (Iv.mulNonneg half half) fun sq =>
      if e % 2 == 0 then sq else Iv.mulNonneg sq a

/-- Outward-rounded natural power `a^e` for a nonnegative interval (`0 ≤ a.1`). -/
def Iv.powNonneg (a : Iv) (e : ℕ) : Iv :=
  Iv.powNonnegAux a e e

/-- Clamp interval lower/upper endpoints below at `0`. -/
@[inline] def Iv.clampNonneg (a : Iv) : Iv :=
  (max 0 a.1, max 0 a.2)

/-! ### 2. Proved Core Interval Soundness Lemmas -/

lemma iv_le_of_contains {x : ℝ} {iv : Iv} (h : Iv.Contains x iv) : iv.1 ≤ iv.2 := by
  have hs := ivScaleR_pos
  have hR : (iv.1 : ℝ) ≤ (iv.2 : ℝ) :=
    (div_le_div_iff_of_pos_right hs).mp (le_trans h.1 h.2)
  exact_mod_cast hR

lemma iv_ofInt_sound (n : ℤ) : Iv.Contains (n : ℝ) (Iv.ofInt n) := by
  have hs : ivScaleR ≠ 0 := ne_of_gt ivScaleR_pos
  constructor <;> simp only [Iv.ofInt, Int.cast_mul, ivScale_cast, mul_div_cancel_right₀ _ hs, le_refl]

lemma iv_ofRat_sound (p q : ℤ) (hq : 0 < q) :
    Iv.Contains ((p : ℝ) / (q : ℝ)) (Iv.ofRat p q) := by
  have hs := ivScaleR_pos
  have hqR : (0 : ℝ) < (q : ℝ) := by exact_mod_cast hq
  have hloR : (q : ℝ) * (zFloorDiv (p * IV_SCALE) q : ℝ) ≤ (p : ℝ) * ivScaleR := by
    have h1 : ((q * zFloorDiv (p * IV_SCALE) q : ℤ) : ℝ) ≤ ((p * IV_SCALE : ℤ) : ℝ) := by
      exact_mod_cast zFloorDiv_mul_le (p * IV_SCALE) q hq
    simpa only [Int.cast_mul, ivScale_cast] using h1
  have hhiR : (p : ℝ) * ivScaleR ≤ (q : ℝ) * (zCeilDiv (p * IV_SCALE) q : ℝ) := by
    have h1 : ((p * IV_SCALE : ℤ) : ℝ) ≤ ((q * zCeilDiv (p * IV_SCALE) q : ℤ) : ℝ) := by
      exact_mod_cast le_zCeilDiv_mul (p * IV_SCALE) q hq
    simpa only [Int.cast_mul, ivScale_cast] using h1
  constructor
  · change (zFloorDiv (p * IV_SCALE) q : ℝ) / ivScaleR ≤ (p : ℝ) / (q : ℝ)
    rw [div_le_div_iff₀ hs hqR]; linarith
  · change (p : ℝ) / (q : ℝ) ≤ (zCeilDiv (p * IV_SCALE) q : ℝ) / ivScaleR
    rw [div_le_div_iff₀ hqR hs]; linarith

lemma iv_ofRat_lo_nonneg {p q : ℤ} (hp : 0 ≤ p) (hq : 0 < q) :
    0 ≤ (Iv.ofRat p q).1 :=
  zFloorDiv_nonneg (mul_nonneg hp (le_of_lt ivScale_pos)) hq

lemma iv_ofRat_hi_nonneg {p q : ℤ} (hp : 0 ≤ p) (hq : 0 < q) :
    0 ≤ (Iv.ofRat p q).2 :=
  zCeilDiv_nonneg (mul_nonneg hp (le_of_lt ivScale_pos)) hq

theorem iv_add_sound {x y : ℝ} {a b : Iv} (hx : Iv.Contains x a) (hy : Iv.Contains y b) :
    Iv.Contains (x + y) (Iv.add a b) := by
  constructor <;> simp only [Iv.add, Int.cast_add, add_div] <;> linarith [hx.1, hx.2, hy.1, hy.2]

theorem iv_sub_sound {x y : ℝ} {a b : Iv} (hx : Iv.Contains x a) (hy : Iv.Contains y b) :
    Iv.Contains (x - y) (Iv.sub a b) := by
  constructor <;> simp only [Iv.sub, Int.cast_sub, sub_div] <;> linarith [hx.1, hx.2, hy.1, hy.2]

lemma iv_neg_sound {x : ℝ} {a : Iv} (hx : Iv.Contains x a) :
    Iv.Contains (-x) (Iv.neg a) := by
  constructor <;> simp only [Iv.neg, Int.cast_neg, neg_div] <;> linarith [hx.1, hx.2]

lemma iv_mul_int_nonneg_sound {x : ℝ} {a : Iv} (k : ℤ) (hk : 0 ≤ k) (hx : Iv.Contains x a) :
    Iv.Contains ((k : ℝ) * x) (Iv.mulIntNonneg k a) := by
  have hkR : (0 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
  constructor
  · simp only [Iv.mulIntNonneg, Int.cast_mul, mul_div_assoc]
    exact mul_le_mul_of_nonneg_left hx.1 hkR
  · simp only [Iv.mulIntNonneg, Int.cast_mul, mul_div_assoc]
    exact mul_le_mul_of_nonneg_left hx.2 hkR

lemma iv_div_int_pos_sound {x : ℝ} {a : Iv} (k : ℤ) (hk : 0 < k) (hx : Iv.Contains x a) :
    Iv.Contains (x / (k : ℝ)) (Iv.divIntPos a k) := by
  have hs := ivScaleR_pos
  have hkR : (0 : ℝ) < (k : ℝ) := by exact_mod_cast hk
  have hloR : (k : ℝ) * (zFloorDiv a.1 k : ℝ) ≤ (a.1 : ℝ) := by
    exact_mod_cast zFloorDiv_mul_le a.1 k hk
  have hhiR : (a.2 : ℝ) ≤ (k : ℝ) * (zCeilDiv a.2 k : ℝ) := by
    exact_mod_cast le_zCeilDiv_mul a.2 k hk
  constructor
  · change (zFloorDiv a.1 k : ℝ) / ivScaleR ≤ x / (k : ℝ)
    rw [le_div_iff₀ hkR]
    have h1 : (zFloorDiv a.1 k : ℝ) / ivScaleR * (k : ℝ) ≤ (a.1 : ℝ) / ivScaleR := by
      rw [div_mul_eq_mul_div, div_le_div_iff_of_pos_right hs]; linarith
    exact le_trans h1 hx.1
  · change x / (k : ℝ) ≤ (zCeilDiv a.2 k : ℝ) / ivScaleR
    rw [div_le_iff₀ hkR]
    have h2 : (a.2 : ℝ) / ivScaleR ≤ (zCeilDiv a.2 k : ℝ) / ivScaleR * (k : ℝ) := by
      rw [div_mul_eq_mul_div, div_le_div_iff_of_pos_right hs]; linarith
    exact le_trans hx.2 h2

theorem iv_mul_nonneg_sound {x y : ℝ} {a b : Iv}
    (ha0 : 0 ≤ a.1) (hb0 : 0 ≤ b.1) (hx : Iv.Contains x a) (hy : Iv.Contains y b) :
    Iv.Contains (x * y) (Iv.mulNonneg a b) := by
  have hs := ivScaleR_pos
  have ha1R : (0 : ℝ) ≤ (a.1 : ℝ) / ivScaleR := div_nonneg (by exact_mod_cast ha0) (le_of_lt hs)
  have hb1R : (0 : ℝ) ≤ (b.1 : ℝ) / ivScaleR := div_nonneg (by exact_mod_cast hb0) (le_of_lt hs)
  have hx0 : 0 ≤ x := le_trans ha1R hx.1
  have hy0 : 0 ≤ y := le_trans hb1R hy.1
  have hloR : ivScaleR * (zFloorDiv (a.1 * b.1) IV_SCALE : ℝ) ≤ (a.1 : ℝ) * (b.1 : ℝ) := by
    have h1 : ((IV_SCALE * zFloorDiv (a.1 * b.1) IV_SCALE : ℤ) : ℝ) ≤ ((a.1 * b.1 : ℤ) : ℝ) := by
      exact_mod_cast zFloorDiv_mul_le (a.1 * b.1) IV_SCALE ivScale_pos
    simpa only [Int.cast_mul, ivScale_cast] using h1
  have hhiR : (a.2 : ℝ) * (b.2 : ℝ) ≤ ivScaleR * (zCeilDiv (a.2 * b.2) IV_SCALE : ℝ) := by
    have h1 : ((a.2 * b.2 : ℤ) : ℝ) ≤ ((IV_SCALE * zCeilDiv (a.2 * b.2) IV_SCALE : ℤ) : ℝ) := by
      exact_mod_cast le_zCeilDiv_mul (a.2 * b.2) IV_SCALE ivScale_pos
    simpa only [Int.cast_mul, ivScale_cast] using h1
  constructor
  · change (zFloorDiv (a.1 * b.1) IV_SCALE : ℝ) / ivScaleR ≤ x * y
    have h1 : (zFloorDiv (a.1 * b.1) IV_SCALE : ℝ) / ivScaleR ≤
        ((a.1 : ℝ) / ivScaleR) * ((b.1 : ℝ) / ivScaleR) := by
      rw [div_mul_div_comm, div_le_div_iff₀ hs (mul_pos hs hs)]; nlinarith
    exact le_trans h1 (mul_le_mul hx.1 hy.1 hb1R hx0)
  · change x * y ≤ (zCeilDiv (a.2 * b.2) IV_SCALE : ℝ) / ivScaleR
    have h2 : ((a.2 : ℝ) / ivScaleR) * ((b.2 : ℝ) / ivScaleR) ≤
        (zCeilDiv (a.2 * b.2) IV_SCALE : ℝ) / ivScaleR := by
      rw [div_mul_div_comm, div_le_div_iff₀ (mul_pos hs hs) hs]; nlinarith
    exact le_trans (mul_le_mul hx.2 hy.2 hy0 (le_trans hx0 hx.2)) h2

lemma iv_mul_nonneg_lo_nonneg {a b : Iv} (ha : 0 ≤ a.1) (hb : 0 ≤ b.1) :
    0 ≤ (Iv.mulNonneg a b).1 :=
  zFloorDiv_nonneg (mul_nonneg ha hb) ivScale_pos

lemma iv_mul_nonneg_hi_nonneg {a b : Iv} (ha : 0 ≤ a.2) (hb : 0 ≤ b.2) :
    0 ≤ (Iv.mulNonneg a b).2 :=
  zCeilDiv_nonneg (mul_nonneg ha hb) ivScale_pos

theorem iv_div_pos_sound {x y : ℝ} {a b : Iv}
    (hb0 : 0 < b.1) (hx : Iv.Contains x a) (hy : Iv.Contains y b) :
    Iv.Contains (x / y) (Iv.divPos a b) := by
  have hs := ivScaleR_pos
  have hb_le : b.1 ≤ b.2 := iv_le_of_contains hy
  have hb2_pos : 0 < b.2 := lt_of_lt_of_le hb0 hb_le
  have hb1R : (0 : ℝ) < (b.1 : ℝ) := by exact_mod_cast hb0
  have hb2R : (0 : ℝ) < (b.2 : ℝ) := by exact_mod_cast hb2_pos
  have hy_pos : 0 < y := lt_of_lt_of_le (div_pos hb1R hs) hy.1
  constructor
  · change ((if 0 ≤ a.1 then zFloorDiv (a.1 * IV_SCALE) b.2
            else zFloorDiv (a.1 * IV_SCALE) b.1 : ℤ) : ℝ) / ivScaleR ≤ x / y
    rw [le_div_iff₀ hy_pos]
    by_cases ha1 : 0 ≤ a.1
    · simp only [ha1, ↓reduceIte]
      have hfl : (b.2 : ℝ) * (zFloorDiv (a.1 * IV_SCALE) b.2 : ℝ) ≤ (a.1 : ℝ) * ivScaleR := by
        have h1 : ((b.2 * zFloorDiv (a.1 * IV_SCALE) b.2 : ℤ) : ℝ) ≤ ((a.1 * IV_SCALE : ℤ) : ℝ) := by
          exact_mod_cast zFloorDiv_mul_le (a.1 * IV_SCALE) b.2 hb2_pos
        simpa only [Int.cast_mul, ivScale_cast] using h1
      have hq_nn : (0 : ℝ) ≤ (zFloorDiv (a.1 * IV_SCALE) b.2 : ℝ) := by
        exact_mod_cast zFloorDiv_nonneg (mul_nonneg ha1 (le_of_lt ivScale_pos)) hb2_pos
      have hstep1 : (zFloorDiv (a.1 * IV_SCALE) b.2 : ℝ) / ivScaleR * y ≤
          (zFloorDiv (a.1 * IV_SCALE) b.2 : ℝ) / ivScaleR * ((b.2 : ℝ) / ivScaleR) :=
        mul_le_mul_of_nonneg_left hy.2 (div_nonneg hq_nn (le_of_lt hs))
      have hstep2 : (zFloorDiv (a.1 * IV_SCALE) b.2 : ℝ) / ivScaleR * ((b.2 : ℝ) / ivScaleR) ≤
          (a.1 : ℝ) / ivScaleR := by
        rw [div_mul_div_comm, div_le_div_iff₀ (mul_pos hs hs) hs]; nlinarith
      exact le_trans (le_trans hstep1 hstep2) hx.1
    · simp only [ha1, ↓reduceIte]
      have ha1_neg : a.1 < 0 := not_le.mp ha1
      have hfl : (b.1 : ℝ) * (zFloorDiv (a.1 * IV_SCALE) b.1 : ℝ) ≤ (a.1 : ℝ) * ivScaleR := by
        have h1 : ((b.1 * zFloorDiv (a.1 * IV_SCALE) b.1 : ℤ) : ℝ) ≤ ((a.1 * IV_SCALE : ℤ) : ℝ) := by
          exact_mod_cast zFloorDiv_mul_le (a.1 * IV_SCALE) b.1 hb0
        simpa only [Int.cast_mul, ivScale_cast] using h1
      have hq_np : (zFloorDiv (a.1 * IV_SCALE) b.1 : ℝ) ≤ 0 := by
        have ha1R : (a.1 : ℝ) < 0 := by exact_mod_cast ha1_neg
        nlinarith
      have hstep1 : (zFloorDiv (a.1 * IV_SCALE) b.1 : ℝ) / ivScaleR * y ≤
          (zFloorDiv (a.1 * IV_SCALE) b.1 : ℝ) / ivScaleR * ((b.1 : ℝ) / ivScaleR) :=
        mul_le_mul_of_nonpos_left hy.1 (div_nonpos_of_nonpos_of_nonneg hq_np (le_of_lt hs))
      have hstep2 : (zFloorDiv (a.1 * IV_SCALE) b.1 : ℝ) / ivScaleR * ((b.1 : ℝ) / ivScaleR) ≤
          (a.1 : ℝ) / ivScaleR := by
        rw [div_mul_div_comm, div_le_div_iff₀ (mul_pos hs hs) hs]; nlinarith
      exact le_trans (le_trans hstep1 hstep2) hx.1
  · change x / y ≤ ((if 0 ≤ a.2 then zCeilDiv (a.2 * IV_SCALE) b.1
            else zCeilDiv (a.2 * IV_SCALE) b.2 : ℤ) : ℝ) / ivScaleR
    rw [div_le_iff₀ hy_pos]
    by_cases ha2 : 0 ≤ a.2
    · simp only [ha2, ↓reduceIte]
      have hcl : (a.2 : ℝ) * ivScaleR ≤ (b.1 : ℝ) * (zCeilDiv (a.2 * IV_SCALE) b.1 : ℝ) := by
        have h1 : ((a.2 * IV_SCALE : ℤ) : ℝ) ≤ ((b.1 * zCeilDiv (a.2 * IV_SCALE) b.1 : ℤ) : ℝ) := by
          exact_mod_cast le_zCeilDiv_mul (a.2 * IV_SCALE) b.1 hb0
        simpa only [Int.cast_mul, ivScale_cast] using h1
      have hq_nn : (0 : ℝ) ≤ (zCeilDiv (a.2 * IV_SCALE) b.1 : ℝ) := by
        exact_mod_cast zCeilDiv_nonneg (mul_nonneg ha2 (le_of_lt ivScale_pos)) hb0
      have hstep1 : (a.2 : ℝ) / ivScaleR ≤
          (zCeilDiv (a.2 * IV_SCALE) b.1 : ℝ) / ivScaleR * ((b.1 : ℝ) / ivScaleR) := by
        rw [div_mul_div_comm, div_le_div_iff₀ hs (mul_pos hs hs)]; nlinarith
      have hstep2 : (zCeilDiv (a.2 * IV_SCALE) b.1 : ℝ) / ivScaleR * ((b.1 : ℝ) / ivScaleR) ≤
          (zCeilDiv (a.2 * IV_SCALE) b.1 : ℝ) / ivScaleR * y :=
        mul_le_mul_of_nonneg_left hy.1 (div_nonneg hq_nn (le_of_lt hs))
      exact le_trans hx.2 (le_trans hstep1 hstep2)
    · simp only [ha2, ↓reduceIte]
      have ha2_neg : a.2 < 0 := not_le.mp ha2
      have hcl : (a.2 : ℝ) * ivScaleR ≤ (b.2 : ℝ) * (zCeilDiv (a.2 * IV_SCALE) b.2 : ℝ) := by
        have h1 : ((a.2 * IV_SCALE : ℤ) : ℝ) ≤ ((b.2 * zCeilDiv (a.2 * IV_SCALE) b.2 : ℤ) : ℝ) := by
          exact_mod_cast le_zCeilDiv_mul (a.2 * IV_SCALE) b.2 hb2_pos
        simpa only [Int.cast_mul, ivScale_cast] using h1
      have hq_np : (zCeilDiv (a.2 * IV_SCALE) b.2 : ℝ) ≤ 0 := by
        have hneg : 0 ≤ -(a.2 * IV_SCALE) := by nlinarith [ivScale_pos]
        have hdiv_nn : 0 ≤ (-(a.2 * IV_SCALE)) / b.2 := Int.ediv_nonneg hneg (le_of_lt hb2_pos)
        have : zCeilDiv (a.2 * IV_SCALE) b.2 ≤ 0 := by unfold zCeilDiv; omega
        exact_mod_cast this
      have hstep1 : (a.2 : ℝ) / ivScaleR ≤
          (zCeilDiv (a.2 * IV_SCALE) b.2 : ℝ) / ivScaleR * ((b.2 : ℝ) / ivScaleR) := by
        rw [div_mul_div_comm, div_le_div_iff₀ hs (mul_pos hs hs)]; nlinarith
      have hstep2 : (zCeilDiv (a.2 * IV_SCALE) b.2 : ℝ) / ivScaleR * ((b.2 : ℝ) / ivScaleR) ≤
          (zCeilDiv (a.2 * IV_SCALE) b.2 : ℝ) / ivScaleR * y :=
        mul_le_mul_of_nonpos_left hy.2 (div_nonpos_of_nonpos_of_nonneg hq_np (le_of_lt hs))
      exact le_trans hx.2 (le_trans hstep1 hstep2)

lemma iv_div_pos_lo_nonneg {a b : Iv} (ha0 : 0 ≤ a.1) (hb0 : 0 < b.2) :
    0 ≤ (Iv.divPos a b).1 := by
  simp only [Iv.divPos, ha0, ↓reduceIte]
  exact zFloorDiv_nonneg (mul_nonneg ha0 (le_of_lt ivScale_pos)) hb0

@[simp] private lemma fastNatSqrt_zero : fastNatSqrt 0 = 0 := rfl

private lemma fastNatSqrt_spec (n : ℕ) :
    fastNatSqrt n * fastNatSqrt n ≤ n ∧ n < (fastNatSqrt n + 1) * (fastNatSqrt n + 1) := by
  unfold fastNatSqrt
  simp only [forceNat_eq]
  by_cases h1 : n ≤ 1
  · simp only [h1, ↓reduceIte]
    rcases (show n = 0 ∨ n = 1 by omega) with rfl | rfl <;> decide
  · simp only [h1, ↓reduceIte]
    split_ifs with h2 h3
    · exact ⟨h2, h3⟩
    · exact ⟨Nat.sqrt_le n, Nat.lt_succ_sqrt n⟩
    · exact ⟨Nat.sqrt_le n, Nat.lt_succ_sqrt n⟩

theorem iv_sqrt_nonneg_sound {x : ℝ} {a : Iv} (ha0 : 0 ≤ a.1) (hx : Iv.Contains x a) :
    Iv.Contains (Real.sqrt x) (Iv.sqrtNonneg a) := by
  have hs := ivScaleR_pos
  have ha_le : a.1 ≤ a.2 := iv_le_of_contains hx
  have ha2_nn : 0 ≤ a.2 := le_trans ha0 ha_le
  have h1_cast : (a.1.toNat : ℝ) = (a.1 : ℝ) := by
    have : (a.1.toNat : ℤ) = a.1 := Int.toNat_of_nonneg ha0
    exact_mod_cast this
  have h2_cast : (a.2.toNat : ℝ) = (a.2 : ℝ) := by
    have : (a.2.toNat : ℤ) = a.2 := Int.toNat_of_nonneg ha2_nn
    exact_mod_cast this
  have hsn : (IV_SCALE_NAT : ℝ) = ivScaleR := by
    dsimp only [ivScaleR, IV_SCALE]
    exact (Int.cast_natCast IV_SCALE_NAT).symm
  constructor
  · unfold Iv.sqrtNonneg; simp only [forceNat_eq]
    rw [Int.cast_natCast]
    have hsqN : fastNatSqrt (a.1.toNat * IV_SCALE_NAT) * fastNatSqrt (a.1.toNat * IV_SCALE_NAT) ≤
        a.1.toNat * IV_SCALE_NAT := (fastNatSqrt_spec _).1
    have hsqR : ((fastNatSqrt (a.1.toNat * IV_SCALE_NAT) : ℝ) / ivScaleR) ^ 2 ≤ x := by
      have h1 : (fastNatSqrt (a.1.toNat * IV_SCALE_NAT) : ℝ) ^ 2 ≤ (a.1 : ℝ) * ivScaleR := by
        have hN : ((fastNatSqrt (a.1.toNat * IV_SCALE_NAT) : ℝ) * (fastNatSqrt (a.1.toNat * IV_SCALE_NAT) : ℝ)) ≤
            (a.1.toNat : ℝ) * (IV_SCALE_NAT : ℝ) := by exact_mod_cast hsqN
        rw [h1_cast, hsn, ← sq] at hN; exact hN
      have h2 : ((fastNatSqrt (a.1.toNat * IV_SCALE_NAT) : ℝ) / ivScaleR) ^ 2 ≤ (a.1 : ℝ) / ivScaleR := by
        rw [div_pow, div_le_div_iff₀ (pow_pos hs 2) hs]; nlinarith
      exact le_trans h2 hx.1
    exact Real.le_sqrt_of_sq_le hsqR
  · unfold Iv.sqrtNonneg; simp only [forceNat_eq]
    set rHi := a.2.toNat * IV_SCALE_NAT
    set sHi := fastNatSqrt rHi
    set hiNat := if sHi * sHi == rHi then sHi else sHi + 1
    rw [Int.cast_natCast]
    have hr_le : rHi ≤ hiNat * hiNat := by
      by_cases h : sHi * sHi = rHi
      · simp only [hiNat, h, beq_self_eq_true, ↓reduceIte, le_refl]
      · have hb : (sHi * sHi == rHi) = false := beq_false_of_ne h
        simp only [hiNat, hb]
        exact le_of_lt (fastNatSqrt_spec rHi).2
    have hsqR : x ≤ ((hiNat : ℝ) / ivScaleR) ^ 2 := by
      have h1 : (a.2 : ℝ) * ivScaleR ≤ (hiNat : ℝ) ^ 2 := by
        have hN : (rHi : ℝ) ≤ (hiNat : ℝ) * (hiNat : ℝ) := by exact_mod_cast hr_le
        have hr_eq : (rHi : ℝ) = (a.2 : ℝ) * ivScaleR := by
          simp only [rHi, Nat.cast_mul, h2_cast, hsn]
        rw [hr_eq, ← sq] at hN; exact hN
      have h2 : (a.2 : ℝ) / ivScaleR ≤ ((hiNat : ℝ) / ivScaleR) ^ 2 := by
        rw [div_pow, div_le_div_iff₀ hs (pow_pos hs 2)]; nlinarith
      exact le_trans hx.2 h2
    exact Real.sqrt_le_iff.mpr ⟨div_nonneg (Nat.cast_nonneg _) (le_of_lt hs), hsqR⟩

lemma iv_sqrt_nonneg_lo_nonneg (a : Iv) : 0 ≤ (Iv.sqrtNonneg a).1 := by
  simp only [Iv.sqrtNonneg, forceNat_eq]; exact Int.natCast_nonneg _

lemma iv_sqrt_nonneg_hi_nonneg (a : Iv) : 0 ≤ (Iv.sqrtNonneg a).2 := by
  simp only [Iv.sqrtNonneg, forceNat_eq]; exact Int.natCast_nonneg _

private lemma iv_pow_nonneg_aux_lo_nonneg {a : Iv} (ha0 : 0 ≤ a.1) :
    ∀ (fuel e : ℕ), 0 ≤ (Iv.powNonnegAux a fuel e).1
  | _, 0 => by simp only [Iv.powNonnegAux, Iv.ofInt, one_mul]; exact le_of_lt ivScale_pos
  | 0, _ + 1 => by simp only [Iv.powNonnegAux, Iv.ofInt, one_mul]; exact le_of_lt ivScale_pos
  | fuel + 1, e + 1 => by
    simp only [Iv.powNonnegAux, forceIv_eq]
    split_ifs
    · exact ha0
    · have hhalf := iv_pow_nonneg_aux_lo_nonneg ha0 fuel ((e + 1) / 2)
      exact iv_mul_nonneg_lo_nonneg hhalf hhalf
    · have hhalf := iv_pow_nonneg_aux_lo_nonneg ha0 fuel ((e + 1) / 2)
      exact iv_mul_nonneg_lo_nonneg (iv_mul_nonneg_lo_nonneg hhalf hhalf) ha0

private lemma iv_pow_nonneg_aux_hi_nonneg {a : Iv} (ha0 : 0 ≤ a.2) :
    ∀ (fuel e : ℕ), 0 ≤ (Iv.powNonnegAux a fuel e).2
  | _, 0 => by simp only [Iv.powNonnegAux, Iv.ofInt, one_mul]; exact le_of_lt ivScale_pos
  | 0, _ + 1 => by simp only [Iv.powNonnegAux, Iv.ofInt, one_mul]; exact le_of_lt ivScale_pos
  | fuel + 1, e + 1 => by
    simp only [Iv.powNonnegAux, forceIv_eq]
    split_ifs
    · exact ha0
    · have hhalf := iv_pow_nonneg_aux_hi_nonneg ha0 fuel ((e + 1) / 2)
      exact iv_mul_nonneg_hi_nonneg hhalf hhalf
    · have hhalf := iv_pow_nonneg_aux_hi_nonneg ha0 fuel ((e + 1) / 2)
      exact iv_mul_nonneg_hi_nonneg (iv_mul_nonneg_hi_nonneg hhalf hhalf) ha0

lemma iv_pow_nonneg_lo_nonneg {a : Iv} (ha0 : 0 ≤ a.1) (e : ℕ) :
    0 ≤ (Iv.powNonneg a e).1 :=
  iv_pow_nonneg_aux_lo_nonneg ha0 e e

lemma iv_pow_nonneg_hi_nonneg {a : Iv} (ha0 : 0 ≤ a.2) (e : ℕ) :
    0 ≤ (Iv.powNonneg a e).2 :=
  iv_pow_nonneg_aux_hi_nonneg ha0 e e

private lemma iv_pow_nonneg_aux_sound {x : ℝ} {a : Iv} (ha0 : 0 ≤ a.1) (hx : Iv.Contains x a) :
    ∀ (fuel e : ℕ), e ≤ fuel → Iv.Contains (x ^ e) (Iv.powNonnegAux a fuel e)
  | _, 0, _ => by simpa only [pow_zero, Iv.powNonnegAux, Int.cast_one] using iv_ofInt_sound 1
  | 0, _ + 1, h => by omega
  | fuel + 1, e + 1, h => by
    simp only [Iv.powNonnegAux, forceIv_eq]
    split_ifs with h1 hmod
    · have he : e + 1 = 1 := by simpa using h1
      rw [he, pow_one]; exact hx
    · have hle : (e + 1) / 2 ≤ fuel := by omega
      have ih := iv_pow_nonneg_aux_sound ha0 hx fuel ((e + 1) / 2) hle
      have hlo := iv_pow_nonneg_aux_lo_nonneg ha0 fuel ((e + 1) / 2)
      have hsq := iv_mul_nonneg_sound hlo hlo ih ih
      have heven : (e + 1) % 2 = 0 := by simpa using hmod
      have hexp : x ^ (e + 1) = x ^ ((e + 1) / 2) * x ^ ((e + 1) / 2) := by
        rw [← pow_add]; congr 1; omega
      rw [hexp]; exact hsq
    · have hle : (e + 1) / 2 ≤ fuel := by omega
      have ih := iv_pow_nonneg_aux_sound ha0 hx fuel ((e + 1) / 2) hle
      have hlo := iv_pow_nonneg_aux_lo_nonneg ha0 fuel ((e + 1) / 2)
      have hsq := iv_mul_nonneg_sound hlo hlo ih ih
      have hodd : (e + 1) % 2 = 1 := by
        have : (e + 1) % 2 ≠ 0 := by simpa using hmod
        omega
      have hexp : x ^ (e + 1) = x ^ ((e + 1) / 2) * x ^ ((e + 1) / 2) * x := by
        rw [← pow_add, ← pow_succ]; congr 1; omega
      rw [hexp]
      exact iv_mul_nonneg_sound (iv_mul_nonneg_lo_nonneg hlo hlo) ha0 hsq hx

theorem iv_pow_nonneg_sound {x : ℝ} {a : Iv} (ha0 : 0 ≤ a.1) (hx : Iv.Contains x a) (e : ℕ) :
    Iv.Contains (x ^ e) (Iv.powNonneg a e) :=
  iv_pow_nonneg_aux_sound ha0 hx e e (le_refl e)

lemma iv_clampNonneg_sound {x : ℝ} {a : Iv} (hx0 : 0 ≤ x) (hx : Iv.Contains x a) :
    Iv.Contains x (Iv.clampNonneg a) := by
  have hs := ivScaleR_pos
  constructor
  · simp only [Iv.clampNonneg]
    rcases max_cases (0 : ℤ) a.1 with ⟨h, _⟩ | ⟨h, _⟩
    · rw [h]; simp only [Int.cast_zero, zero_div]; exact hx0
    · rw [h]; exact hx.1
  · simp only [Iv.clampNonneg]
    exact le_trans hx.2 (div_le_div_of_nonneg_right (by exact_mod_cast le_max_right (0 : ℤ) a.2) (le_of_lt hs))

/-! ### 3. Sound `arctan(1/q)` & Machin `π` Interval Enclosure (`iv_atan_sound`, `iv_pi_sound`) -/

private lemma geom_alt_sum_sq (t : ℝ) :
    ∀ m : ℕ, (1 + t ^ 2) * (∑ k ∈ Finset.range (2 * m), (-1 : ℝ) ^ k * t ^ (2 * k)) =
      1 - t ^ (4 * m)
  | 0 => by simp
  | m + 1 => by
    have hsplit : 2 * (m + 1) = (2 * m + 1) + 1 := by omega
    rw [hsplit, Finset.sum_range_succ, Finset.sum_range_succ, mul_add, mul_add, geom_alt_sum_sq t m]
    have he1 : (-1 : ℝ) ^ (2 * m) = 1 := by rw [pow_mul]; norm_num
    have he2 : (-1 : ℝ) ^ (2 * m + 1) = -1 := by rw [pow_succ, he1]; norm_num
    rw [he1, he2, show 2 * (2 * m) = 4 * m from by omega,
        show 2 * (2 * m + 1) = 4 * m + 2 from by omega,
        show 4 * (m + 1) = 4 * m + 4 from by omega]
    ring

theorem arctan_alternating_bounds (x : ℝ) (hx0 : 0 ≤ x) (mPairs : ℕ) :
    (∑ k ∈ Finset.range (2 * mPairs), (-1 : ℝ) ^ k * x ^ (2 * k + 1) / (2 * k + 1 : ℝ)) ≤
      Real.arctan x ∧
    Real.arctan x ≤
      (∑ k ∈ Finset.range (2 * mPairs), (-1 : ℝ) ^ k * x ^ (2 * k + 1) / (2 * k + 1 : ℝ)) +
        x ^ (4 * mPairs + 1) / (4 * mPairs + 1 : ℝ) := by
  let P : ℝ → ℝ := fun t =>
    ∑ k ∈ Finset.range (2 * mPairs), (-1 : ℝ) ^ k * t ^ (2 * k + 1) / (2 * k + 1 : ℝ)
  let g : ℝ → ℝ := fun t => Real.arctan t - P t
  have hP_deriv : ∀ t : ℝ, HasDerivAt P
      (∑ k ∈ Finset.range (2 * mPairs), (-1 : ℝ) ^ k * t ^ (2 * k)) t := by
    intro t
    have hterm : ∀ k ∈ Finset.range (2 * mPairs),
        HasDerivAt (fun s : ℝ => (-1 : ℝ) ^ k * s ^ (2 * k + 1) / (2 * k + 1 : ℝ))
          ((-1 : ℝ) ^ k * t ^ (2 * k)) t := by
      intro k _
      have hd1 : HasDerivAt (fun s : ℝ => s ^ (2 * k + 1)) (((2 * k + 1 : ℕ) : ℝ) * t ^ (2 * k)) t :=
        hasDerivAt_pow (2 * k + 1) t
      have hd2 := (hd1.const_mul ((-1 : ℝ) ^ k)).div_const (2 * (k : ℝ) + 1)
      have hne : (2 * (k : ℝ) + 1) ≠ 0 := by positivity
      convert hd2 using 1
      push_cast; field_simp [hne]
    exact HasDerivAt.fun_sum hterm
  have hg_deriv : ∀ t : ℝ, HasDerivAt g (t ^ (4 * mPairs) / (1 + t ^ 2)) t := by
    intro t
    have hd := (Real.hasDerivAt_arctan t).sub (hP_deriv t)
    have hne : (1 + t ^ 2) ≠ 0 := by positivity
    convert hd using 1
    have hgeom := geom_alt_sum_sq t mPairs
    field_simp [hne]; linarith
  have hg0 : g 0 = 0 := by
    simp only [g, P, Real.arctan_zero, zero_sub]
    have : ∀ k ∈ Finset.range (2 * mPairs),
        (-1 : ℝ) ^ k * (0 : ℝ) ^ (2 * k + 1) / (2 * k + 1 : ℝ) = 0 := by
      intro k _; rw [zero_pow (by omega : 2 * k + 1 ≠ 0)]; ring
    rw [Finset.sum_eq_zero this, neg_zero]
  have hcont_rem : Continuous (fun t : ℝ => t ^ (4 * mPairs) / (1 + t ^ 2)) :=
    (continuous_pow _).div (continuous_const.add (continuous_pow 2)) (fun t => ne_of_gt (by positivity : (0 : ℝ) < 1 + t ^ 2))
  have hftc : ∫ t in (0 : ℝ)..x, t ^ (4 * mPairs) / (1 + t ^ 2) = g x := by
    have h := intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hg_deriv t)
      (hcont_rem.intervalIntegrable 0 x)
    rw [h, hg0, sub_zero]
  have hge0 : 0 ≤ g x := by
    rw [← hftc]
    exact intervalIntegral.integral_nonneg hx0 (fun t ht => div_nonneg (pow_nonneg ht.1 _) (by positivity))
  have hle_ub : g x ≤ x ^ (4 * mPairs + 1) / (4 * mPairs + 1 : ℝ) := by
    rw [← hftc]
    have hmono : ∫ t in (0 : ℝ)..x, t ^ (4 * mPairs) / (1 + t ^ 2) ≤
        ∫ t in (0 : ℝ)..x, t ^ (4 * mPairs) := by
      refine intervalIntegral.integral_mono_on hx0
        (hcont_rem.intervalIntegrable 0 x)
        ((continuous_pow _).intervalIntegrable 0 x) ?_
      intro t ht
      exact div_le_self (pow_nonneg ht.1 _) (by nlinarith)
    have hint_pow : ∫ t in (0 : ℝ)..x, t ^ (4 * mPairs) =
        x ^ (4 * mPairs + 1) / (4 * mPairs + 1 : ℝ) := by
      have h := int_pow_eq (4 * mPairs) 0 x
      rw [zero_pow (by omega : 4 * mPairs + 1 ≠ 0), sub_zero] at h
      push_cast at h ⊢; exact h
    linarith
  constructor <;> dsimp only [g, P] at hge0 hle_ub <;> linarith

/-- Executable 128-bit outward-rounded alternating Taylor sum for `arctan(1 / q)` (`q ≥ 1`). -/
def Iv.atanInvQAux (q : ℕ) : ℕ → ℕ → ℕ → Iv → Iv
  | 0, k, qp, acc =>
    let tail := Iv.ofRat 1 ((2 * k + 1 : ℕ) * qp : ℕ)
    (acc.1, acc.2 + tail.2)
  | rem + 1, k, qp, acc =>
    let term := Iv.ofRat 1 ((2 * k + 1 : ℕ) * qp : ℕ)
    let acc' := if k % 2 == 0 then Iv.add acc term else Iv.sub acc term
    Iv.atanInvQAux q rem (k + 1) (qp * q * q) acc'

/-- Outward-rounded 128-bit enclosure of `arctan(1 / q)` using `mPairs` alternating pairs. -/
def Iv.atanInvQ (q mPairs : ℕ) : Iv :=
  Iv.atanInvQAux q (2 * mPairs) 0 q (0, 0)

private lemma iv_atanInvQAux_sound (q : ℕ) (hq : 1 ≤ q) :
    ∀ (rem k : ℕ) (qp : ℕ), qp = q ^ (2 * k + 1) → ∀ (s : ℝ) (acc : Iv),
      Iv.Contains s acc →
      Iv.Contains
        (s + ∑ j ∈ Finset.range rem,
          (-1 : ℝ) ^ (k + j) * (1 / (q : ℝ)) ^ (2 * (k + j) + 1) / (2 * (k + j) + 1 : ℝ))
        ((Iv.atanInvQAux q rem k qp acc).1,
         (Iv.atanInvQAux q rem k qp acc).2 -
           (Iv.ofRat 1 ((2 * (k + rem) + 1 : ℕ) * q ^ (2 * (k + rem) + 1) : ℕ)).2) := by
  intro rem
  induction rem with
  | zero =>
    intro k qp hqp s acc hacc
    simp only [Iv.atanInvQAux, Finset.range_zero, Finset.sum_empty, add_zero, hqp]
    simpa [add_sub_cancel_right] using hacc
  | succ r ih =>
    intro k qp hqp s acc hacc
    have hden_pos : (0 : ℤ) < (((2 * k + 1) * qp : ℕ) : ℤ) := by
      have hqp_pos : 0 < qp := by rw [hqp]; positivity
      exact_mod_cast Nat.mul_pos (by omega) hqp_pos
    have hterm_val :
        (1 / (q : ℝ)) ^ (2 * k + 1) / (2 * (k : ℝ) + 1) =
          ((1 : ℤ) : ℝ) / ((((2 * k + 1) * qp : ℕ) : ℤ) : ℝ) := by
      have hq0 : (q : ℝ) ≠ 0 := by exact_mod_cast (by omega : q ≠ 0)
      have h2k : (2 * (k : ℝ) + 1) ≠ 0 := by positivity
      rw [hqp, one_div_pow]; push_cast; field_simp [hq0, h2k]
    have hterm_iv : Iv.Contains ((1 / (q : ℝ)) ^ (2 * k + 1) / (2 * (k : ℝ) + 1))
        (Iv.ofRat 1 ((2 * k + 1) * qp : ℕ)) := by
      rw [hterm_val]; exact iv_ofRat_sound 1 ((2 * k + 1) * qp : ℕ) hden_pos
    have hstep_iv : Iv.Contains
        (s + (-1 : ℝ) ^ k * (1 / (q : ℝ)) ^ (2 * k + 1) / (2 * (k : ℝ) + 1))
        (if k % 2 == 0 then Iv.add acc (Iv.ofRat 1 ((2 * k + 1) * qp : ℕ))
         else Iv.sub acc (Iv.ofRat 1 ((2 * k + 1) * qp : ℕ))) := by
      by_cases hev : k % 2 = 0
      · have hp : (-1 : ℝ) ^ k = 1 := by
          obtain ⟨m, rfl⟩ : ∃ m, k = 2 * m := ⟨k / 2, by omega⟩
          rw [pow_mul]; norm_num
        simp only [hev, beq_self_eq_true, ↓reduceIte, hp, one_mul]
        exact iv_add_sound hacc hterm_iv
      · have hne : (k % 2 == 0) = false := beq_false_of_ne hev
        have hp : (-1 : ℝ) ^ k = -1 := by
          obtain ⟨m, rfl⟩ : ∃ m, k = 2 * m + 1 := ⟨k / 2, by omega⟩
          rw [pow_succ, pow_mul]; norm_num
        simp only [hne, Bool.false_eq_true, ↓reduceIte, hp, neg_one_mul, neg_div]
        have : s + -((1 / (q : ℝ)) ^ (2 * k + 1) / (2 * (k : ℝ) + 1)) =
            s - (1 / (q : ℝ)) ^ (2 * k + 1) / (2 * (k : ℝ) + 1) := by ring
        rw [this]; exact iv_sub_sound hacc hterm_iv
    have hqp' : qp * q * q = q ^ (2 * (k + 1) + 1) := by
      rw [hqp, show 2 * (k + 1) + 1 = (2 * k + 1) + 2 from by omega, pow_add]; ring
    have hih := ih (k + 1) (qp * q * q) hqp'
      (s + (-1 : ℝ) ^ k * (1 / (q : ℝ)) ^ (2 * k + 1) / (2 * (k : ℝ) + 1))
      (if k % 2 == 0 then Iv.add acc (Iv.ofRat 1 ((2 * k + 1) * qp : ℕ))
       else Iv.sub acc (Iv.ofRat 1 ((2 * k + 1) * qp : ℕ)))
      hstep_iv
    have hsum_eq :
        s + ∑ j ∈ Finset.range (r + 1),
          (-1 : ℝ) ^ (k + j) * (1 / (q : ℝ)) ^ (2 * (k + j) + 1) / (2 * (k + j) + 1 : ℝ) =
        (s + (-1 : ℝ) ^ k * (1 / (q : ℝ)) ^ (2 * k + 1) / (2 * (k : ℝ) + 1)) +
        ∑ j ∈ Finset.range r,
          (-1 : ℝ) ^ (k + 1 + j) * (1 / (q : ℝ)) ^ (2 * (k + 1 + j) + 1) / (2 * (k + 1 + j) + 1 : ℝ) := by
      rw [Finset.sum_range_succ']; simp only [Nat.add_zero]
      have hcongr : ∑ j ∈ Finset.range r,
            (-1 : ℝ) ^ (k + (j + 1)) * (1 / (q : ℝ)) ^ (2 * (k + (j + 1)) + 1) / (2 * ((k : ℝ) + ((j + 1 : ℕ) : ℝ)) + 1) =
          ∑ j ∈ Finset.range r,
            (-1 : ℝ) ^ (k + 1 + j) * (1 / (q : ℝ)) ^ (2 * (k + 1 + j) + 1) / (2 * ((k : ℝ) + 1 + (j : ℝ)) + 1) := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [show k + (j + 1) = k + 1 + j from by omega]
        push_cast; ring
      rw [hcongr]; ring
    have hk_eq : k + 1 + r = k + (r + 1) := by omega
    rw [hsum_eq]; simpa only [Iv.atanInvQAux, hk_eq, Nat.cast_add, Nat.cast_one] using hih

theorem iv_atan_sound (q : ℕ) (hq : 1 ≤ q) (mPairs : ℕ) :
    Iv.Contains (Real.arctan (1 / (q : ℝ))) (Iv.atanInvQ q mPairs) := by
  have hqR : (0 : ℝ) ≤ 1 / (q : ℝ) := by positivity
  have hbounds := arctan_alternating_bounds (1 / (q : ℝ)) hqR mPairs
  have h0 : Iv.Contains (0 : ℝ) (0, 0) := by
    constructor <;> simp only [Int.cast_zero, zero_div, le_refl]
  have haux := iv_atanInvQAux_sound q hq (2 * mPairs) 0 q (by simp) 0 (0, 0) h0
  simp only [zero_add] at haux
  have hden_pos : (0 : ℤ) < (((4 * mPairs + 1) * q ^ (4 * mPairs + 1) : ℕ) : ℤ) := by
    have hqp : 0 < q ^ (4 * mPairs + 1) := by positivity
    exact_mod_cast Nat.mul_pos (by omega) hqp
  have htail_eq :
      (1 / (q : ℝ)) ^ (4 * mPairs + 1) / (4 * (mPairs : ℝ) + 1) =
        ((1 : ℤ) : ℝ) / ((((4 * mPairs + 1) * q ^ (4 * mPairs + 1) : ℕ) : ℤ) : ℝ) := by
    have hq0 : (q : ℝ) ≠ 0 := by exact_mod_cast (by omega : q ≠ 0)
    have h4m : (4 * (mPairs : ℝ) + 1) ≠ 0 := by positivity
    rw [one_div_pow]; push_cast; field_simp [hq0, h4m]
  have htail_iv := iv_ofRat_sound 1 ((4 * mPairs + 1) * q ^ (4 * mPairs + 1) : ℕ) hden_pos
  rw [← htail_eq] at htail_iv
  have h2m : 2 * (2 * mPairs) + 1 = 4 * mPairs + 1 := by omega
  rw [h2m] at haux
  set S := ∑ j ∈ Finset.range (2 * mPairs),
    (-1 : ℝ) ^ j * (1 / (q : ℝ)) ^ (2 * j + 1) / (2 * (j : ℝ) + 1)
  have hS_lo : ((Iv.atanInvQ q mPairs).1 : ℝ) / ivScaleR ≤ S := by
    simpa only [Iv.atanInvQ, S, Nat.cast_mul, Nat.cast_ofNat, Nat.cast_zero, zero_add] using haux.1
  have hS_hi : S ≤ (((Iv.atanInvQ q mPairs).2 -
      (Iv.ofRat 1 ((4 * mPairs + 1) * q ^ (4 * mPairs + 1) : ℕ)).2 : ℤ) : ℝ) / ivScaleR := by
    simpa only [Iv.atanInvQ, S, Nat.cast_mul, Nat.cast_ofNat, Nat.cast_zero, zero_add] using haux.2
  constructor
  · exact le_trans hS_lo hbounds.1
  · have hsum_hi : S + (1 / (q : ℝ)) ^ (4 * mPairs + 1) / (4 * (mPairs : ℝ) + 1) ≤
        ((Iv.atanInvQ q mPairs).2 : ℝ) / ivScaleR := by
      rw [Int.cast_sub, sub_div] at hS_hi
      linarith [htail_iv.2]
    exact le_trans hbounds.2 hsum_hi

/-- Exact Machin identity `π = 4 (4 arctan(1/5) - arctan(1/239))`. -/
theorem machin_pi_formula :
    Real.pi = 4 * (4 * Real.arctan (1 / 5) - Real.arctan (1 / 239)) := by
  have h1 : Real.arctan (1 / 5) + Real.arctan (1 / 5) = Real.arctan (5 / 12) := by
    rw [Real.arctan_add (by norm_num)]; congr 1; norm_num
  have h2 : Real.arctan (5 / 12) + Real.arctan (5 / 12) = Real.arctan (120 / 119) := by
    rw [Real.arctan_add (by norm_num)]; congr 1; norm_num
  have h3 : Real.arctan (120 / 119) + Real.arctan (-(1 / 239)) = Real.arctan 1 := by
    rw [Real.arctan_add (by norm_num)]; congr 1; norm_num
  rw [Real.arctan_neg, Real.arctan_one] at h3
  linarith

/-- Certified 128-bit outward-rounded interval enclosure of `Real.pi`. -/
def Iv.pi : Iv :=
  Iv.mulIntNonneg 4 (Iv.sub (Iv.mulIntNonneg 4 (Iv.atanInvQ 5 24)) (Iv.atanInvQ 239 8))

theorem iv_pi_sound : Iv.Contains Real.pi Iv.pi := by
  rw [machin_pi_formula]
  have h5 := iv_atan_sound 5 (by omega) 24
  have h239 := iv_atan_sound 239 (by omega) 8
  have h4a5 := iv_mul_int_nonneg_sound 4 (by omega) h5
  have hdiff := iv_sub_sound h4a5 h239
  have hmul := iv_mul_int_nonneg_sound 4 (by omega) hdiff
  simpa only [Iv.pi, Int.cast_ofNat, Nat.cast_ofNat] using hmul

lemma iv_pi_lo_pos : 0 < Iv.pi.1 := by
  decide +kernel

/-! ### 4. Sound `sinh(z)/z` Interval Enclosure (`iv_sinh_over_z_sound`) -/

/-- Continuous extension `sinhOverZ(z) = sinh(z)/z` (equal to `1` at `z = 0`). -/
noncomputable def sinhOverZ (z : ℝ) : ℝ :=
  if z = 0 then 1 else Real.sinh z / z

private lemma sinh_cosh_taylor_bounds :
    ∀ K : ℕ, ∀ w : ℝ, 0 ≤ w → w ≤ 1 →
      (∑ k ∈ Finset.range K, w ^ (2 * k) / (Nat.factorial (2 * k) : ℝ)) ≤ Real.cosh w ∧
      Real.cosh w ≤
        (∑ k ∈ Finset.range K, w ^ (2 * k) / (Nat.factorial (2 * k) : ℝ)) +
          2 * w ^ (2 * K) / (Nat.factorial (2 * K) : ℝ) ∧
      (∑ k ∈ Finset.range K, w ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ)) ≤ Real.sinh w ∧
      Real.sinh w ≤
        (∑ k ∈ Finset.range K, w ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ)) +
          2 * w ^ (2 * K + 1) / (Nat.factorial (2 * K + 1) : ℝ)
  | 0 => by
    intro w hw0 hw1
    have hexp_le : Real.exp w ≤ 2.72 := by
      have h1 : Real.exp w ≤ Real.exp 1 := Real.exp_le_exp.mpr hw1
      linarith [Real.exp_one_lt_d9]
    have hexp_neg_le : Real.exp (-w) ≤ 1 := by
      rw [← Real.exp_zero]; exact Real.exp_le_exp.mpr (by linarith)
    have hcosh_le2 : Real.cosh w ≤ 2 := by rw [Real.cosh_eq]; linarith
    have hcosh_nn : 0 ≤ Real.cosh w := by
      rw [Real.cosh_eq]; linarith [Real.exp_pos w, Real.exp_pos (-w)]
    have hsinh_nn : 0 ≤ Real.sinh w := by
      rw [Real.sinh_eq]; linarith [Real.exp_le_exp.mpr (show -w ≤ w by linarith)]
    have hsinh_le : Real.sinh w ≤ 2 * w := by
      have hftc : ∫ t in (0 : ℝ)..w, Real.cosh t = Real.sinh w := by
        have h := intervalIntegral.integral_eq_sub_of_hasDerivAt
          (fun t _ => Real.hasDerivAt_sinh t) (Real.continuous_cosh.intervalIntegrable 0 w)
        rw [Real.sinh_zero, sub_zero] at h; exact h
      rw [← hftc]
      have hmono : ∫ t in (0 : ℝ)..w, Real.cosh t ≤ ∫ _t in (0 : ℝ)..w, (2 : ℝ) := by
        refine intervalIntegral.integral_mono_on hw0 (Real.continuous_cosh.intervalIntegrable 0 w)
          (continuous_const.intervalIntegrable 0 w) ?_
        intro t ht
        have he1 : Real.exp t ≤ 2.72 := le_trans (Real.exp_le_exp.mpr (le_trans ht.2 hw1))
          (le_of_lt (lt_trans Real.exp_one_lt_d9 (by norm_num)))
        have he2 : Real.exp (-t) ≤ 1 := by
          rw [← Real.exp_zero]; exact Real.exp_le_exp.mpr (by linarith [ht.1])
        rw [Real.cosh_eq]; linarith
      rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero] at hmono
      linarith
    simp only [Finset.range_zero, Finset.sum_empty, mul_zero, zero_add, pow_zero, pow_one,
      Nat.factorial_zero, Nat.factorial_one, Nat.cast_one, div_one, mul_one]
    exact ⟨hcosh_nn, hcosh_le2, hsinh_nn, hsinh_le⟩
  | K + 1 => by
    intro w hw0 hw1
    let C : ℕ → ℝ → ℝ := fun n t =>
      ∑ k ∈ Finset.range n, t ^ (2 * k) / (Nat.factorial (2 * k) : ℝ)
    let S : ℕ → ℝ → ℝ := fun n t =>
      ∑ k ∈ Finset.range n, t ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ)
    have hC_deriv : ∀ t : ℝ, HasDerivAt (fun s => Real.cosh s - C (K + 1) s) (Real.sinh t - S K t) t := by
      intro t
      have hsum : HasDerivAt (C (K + 1)) (S K t) t := by
        have heq : C (K + 1) = fun s => (1 : ℝ) + ∑ k ∈ Finset.range K,
            s ^ (2 * (k + 1)) / (Nat.factorial (2 * (k + 1)) : ℝ) := by
          ext s; simp only [C, Finset.sum_range_succ', mul_zero, pow_zero, Nat.factorial_zero,
            Nat.cast_one, div_one]; ring
        rw [heq]
        have hterms : ∀ k ∈ Finset.range K,
            HasDerivAt (fun s : ℝ => s ^ (2 * (k + 1)) / (Nat.factorial (2 * (k + 1)) : ℝ))
              (t ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ)) t := by
          intro k _
          have hd := (hasDerivAt_pow (2 * (k + 1)) t).div_const (Nat.factorial (2 * (k + 1)) : ℝ)
          convert hd using 1
          have hfac : Nat.factorial (2 * (k + 1)) = (2 * (k + 1)) * Nat.factorial (2 * k + 1) := by
            rw [show 2 * (k + 1) = (2 * k + 1) + 1 from by omega, Nat.factorial_succ]
          have hne1 : ((2 * (k + 1) : ℕ) : ℝ) ≠ 0 := by positivity
          have hne2 : (Nat.factorial (2 * k + 1) : ℝ) ≠ 0 := by positivity
          rw [hfac, show 2 * (k + 1) - 1 = 2 * k + 1 from by omega]
          push_cast; field_simp [hne1, hne2]
        simpa [S] using (HasDerivAt.fun_sum hterms).const_add (1 : ℝ)
      exact (Real.hasDerivAt_cosh t).sub hsum
    have hC0 : Real.cosh 0 - C (K + 1) 0 = 0 := by
      simp only [C, Real.cosh_zero, Finset.sum_range_succ', mul_zero, pow_zero, Nat.factorial_zero,
        Nat.cast_one, div_one]
      have : ∀ k ∈ Finset.range K, (0 : ℝ) ^ (2 * (k + 1)) / (Nat.factorial (2 * (k + 1)) : ℝ) = 0 := by
        intro k _; rw [zero_pow (by omega)]; ring
      rw [Finset.sum_eq_zero this]; ring
    have hS_cont : Continuous (fun t => Real.sinh t - S K t) :=
      Real.continuous_sinh.sub (cont_finset_sum _ _ fun _ _ => (continuous_pow _).div_const _)
    have hC_all : ∀ t, 0 ≤ t → t ≤ 1 →
        C (K + 1) t ≤ Real.cosh t ∧
        Real.cosh t ≤ C (K + 1) t + 2 * t ^ (2 * (K + 1)) / (Nat.factorial (2 * (K + 1)) : ℝ) := by
      intro t ht0 ht1
      have hftcCt : ∫ u in (0 : ℝ)..t, (Real.sinh u - S K u) = Real.cosh t - C (K + 1) t := by
        have h := intervalIntegral.integral_eq_sub_of_hasDerivAt (fun u _ => hC_deriv u)
          (hS_cont.intervalIntegrable 0 t)
        rw [hC0, sub_zero] at h; exact h
      constructor
      · have hnn : 0 ≤ Real.cosh t - C (K + 1) t := by
          rw [← hftcCt]
          exact intervalIntegral.integral_nonneg ht0 (fun u hu => by
            linarith [(sinh_cosh_taylor_bounds K u hu.1 (le_trans hu.2 ht1)).2.2.1])
        linarith
      · have hle : Real.cosh t - C (K + 1) t ≤
            2 * t ^ (2 * (K + 1)) / (Nat.factorial (2 * (K + 1)) : ℝ) := by
          rw [← hftcCt]
          have hmono : ∫ u in (0 : ℝ)..t, (Real.sinh u - S K u) ≤
              ∫ u in (0 : ℝ)..t, (2 / (Nat.factorial (2 * K + 1) : ℝ)) * u ^ (2 * K + 1) := by
            refine intervalIntegral.integral_mono_on ht0 (hS_cont.intervalIntegrable 0 t)
              ((continuous_const.mul (continuous_pow _)).intervalIntegrable 0 t) ?_
            intro u hu
            have ihu := (sinh_cosh_taylor_bounds K u hu.1 (le_trans hu.2 ht1)).2.2.2
            dsimp only [S]
            rw [div_mul_eq_mul_div]; linarith
          rw [intervalIntegral.integral_const_mul, int_pow_eq, zero_pow (by omega), sub_zero] at hmono
          have hfac : Nat.factorial (2 * (K + 1)) = (2 * K + 2) * Nat.factorial (2 * K + 1) := by
            rw [show 2 * (K + 1) = (2 * K + 1) + 1 from by omega, Nat.factorial_succ]
          have hpow : 2 * K + 1 + 1 = 2 * (K + 1) := by omega
          have heq : 2 / (Nat.factorial (2 * K + 1) : ℝ) * (t ^ (2 * K + 1 + 1) / ((2 * K + 1 : ℕ) + 1 : ℝ)) =
              2 * t ^ (2 * (K + 1)) / (Nat.factorial (2 * (K + 1)) : ℝ) := by
            rw [hpow, hfac]
            have hne1 : (Nat.factorial (2 * K + 1) : ℝ) ≠ 0 := by positivity
            have hne2 : (2 * (K : ℝ) + 2) ≠ 0 := by positivity
            push_cast; field_simp [hne1, hne2]; ring
          linarith
        linarith
    have hS_deriv : ∀ t : ℝ, HasDerivAt (fun s => Real.sinh s - S (K + 1) s) (Real.cosh t - C (K + 1) t) t := by
      intro t
      have hsum : HasDerivAt (S (K + 1)) (C (K + 1) t) t := by
        have hterms : ∀ k ∈ Finset.range (K + 1),
            HasDerivAt (fun s : ℝ => s ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ))
              (t ^ (2 * k) / (Nat.factorial (2 * k) : ℝ)) t := by
          intro k _
          have hd := (hasDerivAt_pow (2 * k + 1) t).div_const (Nat.factorial (2 * k + 1) : ℝ)
          convert hd using 1
          rw [Nat.factorial_succ]
          have hne1 : ((2 * k + 1 : ℕ) : ℝ) ≠ 0 := by positivity
          have hne2 : (Nat.factorial (2 * k) : ℝ) ≠ 0 := by positivity
          push_cast; field_simp [hne1, hne2]
        exact HasDerivAt.fun_sum hterms
      exact (Real.hasDerivAt_sinh t).sub hsum
    have hS0 : Real.sinh 0 - S (K + 1) 0 = 0 := by
      simp only [S, Real.sinh_zero, zero_sub]
      have : ∀ k ∈ Finset.range (K + 1), (0 : ℝ) ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ) = 0 := by
        intro k _; rw [zero_pow (by omega)]; ring
      rw [Finset.sum_eq_zero this, neg_zero]
    have hC_cont : Continuous (fun t => Real.cosh t - C (K + 1) t) :=
      Real.continuous_cosh.sub (cont_finset_sum _ _ fun _ _ => (continuous_pow _).div_const _)
    have hftcS : ∫ t in (0 : ℝ)..w, (Real.cosh t - C (K + 1) t) = Real.sinh w - S (K + 1) w := by
      have h := intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hS_deriv t)
        (hC_cont.intervalIntegrable 0 w)
      rw [hS0, sub_zero] at h; exact h
    have hS_lo : S (K + 1) w ≤ Real.sinh w := by
      have hnn : 0 ≤ Real.sinh w - S (K + 1) w := by
        rw [← hftcS]
        exact intervalIntegral.integral_nonneg hw0 (fun t ht => by
          linarith [(hC_all t ht.1 (le_trans ht.2 hw1)).1])
      linarith
    have hS_hi : Real.sinh w ≤ S (K + 1) w + 2 * w ^ (2 * (K + 1) + 1) / (Nat.factorial (2 * (K + 1) + 1) : ℝ) := by
      have hle : Real.sinh w - S (K + 1) w ≤
          2 * w ^ (2 * (K + 1) + 1) / (Nat.factorial (2 * (K + 1) + 1) : ℝ) := by
        rw [← hftcS]
        have hmono : ∫ t in (0 : ℝ)..w, (Real.cosh t - C (K + 1) t) ≤
            ∫ t in (0 : ℝ)..w, (2 / (Nat.factorial (2 * (K + 1)) : ℝ)) * t ^ (2 * (K + 1)) := by
          refine intervalIntegral.integral_mono_on hw0 (hC_cont.intervalIntegrable 0 w)
            ((continuous_const.mul (continuous_pow _)).intervalIntegrable 0 w) ?_
          intro t ht
          have hct := (hC_all t ht.1 (le_trans ht.2 hw1)).2
          rw [div_mul_eq_mul_div]; linarith
        rw [intervalIntegral.integral_const_mul, int_pow_eq, zero_pow (by omega), sub_zero] at hmono
        have hfac : Nat.factorial (2 * (K + 1) + 1) = (2 * (K + 1) + 1) * Nat.factorial (2 * (K + 1)) :=
          Nat.factorial_succ _
        have heq : 2 / (Nat.factorial (2 * (K + 1)) : ℝ) *
              (w ^ (2 * (K + 1) + 1) / ((2 * (K + 1) : ℕ) + 1 : ℝ)) =
            2 * w ^ (2 * (K + 1) + 1) / (Nat.factorial (2 * (K + 1) + 1) : ℝ) := by
          rw [hfac]
          have hne1 : (Nat.factorial (2 * (K + 1)) : ℝ) ≠ 0 := by positivity
          have hne2 : (2 * ((K : ℝ) + 1) + 1) ≠ 0 := by positivity
          push_cast; field_simp [hne1, hne2]
        linarith
      linarith
    exact ⟨(hC_all w hw0 hw1).1, (hC_all w hw0 hw1).2, hS_lo, hS_hi⟩

private lemma sinhOverZ_taylor_bounds (K : ℕ) (hK : 1 ≤ K) (w : ℝ) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) :
    (∑ k ∈ Finset.range K, (w ^ 2) ^ k / (Nat.factorial (2 * k + 1) : ℝ)) ≤ sinhOverZ w ∧
    sinhOverZ w ≤
      (∑ k ∈ Finset.range K, (w ^ 2) ^ k / (Nat.factorial (2 * k + 1) : ℝ)) +
        2 * (w ^ 2) ^ K / (Nat.factorial (2 * K + 1) : ℝ) ∧
    (∑ k ∈ Finset.range K, (w ^ 2) ^ k / (Nat.factorial (2 * k) : ℝ)) ≤ Real.cosh w ∧
    Real.cosh w ≤
      (∑ k ∈ Finset.range K, (w ^ 2) ^ k / (Nat.factorial (2 * k) : ℝ)) +
        2 * (w ^ 2) ^ K / (Nat.factorial (2 * K) : ℝ) := by
  have h := sinh_cosh_taylor_bounds K w hw0 hw1
  have hpow : ∀ k : ℕ, (w ^ 2) ^ k = w ^ (2 * k) := fun k => by rw [← pow_mul]
  simp_rw [hpow]
  refine ⟨?_, ?_, h.1, h.2.1⟩
  · by_cases hw : w = 0
    · subst hw
      simp only [sinhOverZ, ↓reduceIte]
      obtain ⟨K', rfl⟩ : ∃ K', K = K' + 1 := ⟨K - 1, by omega⟩
      rw [Finset.sum_range_succ']
      simp only [mul_zero, pow_zero]
      have hz : ∀ k ∈ Finset.range K', (0 : ℝ) ^ (2 * (k + 1)) / (Nat.factorial (2 * (k + 1) + 1) : ℝ) = 0 := by
        intro k _; rw [zero_pow (by omega)]; ring
      rw [Finset.sum_eq_zero hz, zero_add]; norm_num
    · have hw_pos : 0 < w := lt_of_le_of_ne hw0 (Ne.symm hw)
      simp only [sinhOverZ, hw, ↓reduceIte, le_div_iff₀ hw_pos]
      have hmul : (∑ k ∈ Finset.range K, w ^ (2 * k) / (Nat.factorial (2 * k + 1) : ℝ)) * w =
          ∑ k ∈ Finset.range K, w ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ) := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [div_mul_eq_mul_div, pow_succ]
      rw [hmul]; exact h.2.2.1
  · by_cases hw : w = 0
    · subst hw
      simp only [sinhOverZ, ↓reduceIte]
      obtain ⟨K', rfl⟩ : ∃ K', K = K' + 1 := ⟨K - 1, by omega⟩
      rw [Finset.sum_range_succ']
      simp only [mul_zero, pow_zero]
      have hz : ∀ k ∈ Finset.range K', (0 : ℝ) ^ (2 * (k + 1)) / (Nat.factorial (2 * (k + 1) + 1) : ℝ) = 0 := by
        intro k _; rw [zero_pow (by omega)]; ring
      rw [Finset.sum_eq_zero hz, zero_add, zero_pow (by omega)]; norm_num
    · have hw_pos : 0 < w := lt_of_le_of_ne hw0 (Ne.symm hw)
      simp only [sinhOverZ, hw, ↓reduceIte, div_le_iff₀ hw_pos]
      have hmul : ((∑ k ∈ Finset.range K, w ^ (2 * k) / (Nat.factorial (2 * k + 1) : ℝ)) +
            2 * w ^ (2 * K) / (Nat.factorial (2 * K + 1) : ℝ)) * w =
          (∑ k ∈ Finset.range K, w ^ (2 * k + 1) / (Nat.factorial (2 * k + 1) : ℝ)) +
            2 * w ^ (2 * K + 1) / (Nat.factorial (2 * K + 1) : ℝ) := by
        rw [add_mul, Finset.sum_mul]
        congr 1
        · refine Finset.sum_congr rfl fun k _ => ?_; rw [div_mul_eq_mul_div, pow_succ]
        · rw [div_mul_eq_mul_div, mul_assoc, ← pow_succ]
      rw [hmul]; exact h.2.2.2

/-- Generic nonnegative Horner evaluator: folds reversed coefficients `[c_{K-1}, ..., c_0]`
starting from remainder interval `remIv` (strictly forced at every step for `O(K)` kernel reduction). -/
def ivHornerFold (xIv : Iv) : List Iv → Iv → Iv
  | [], acc => acc
  | c :: cs, acc => forceIv (Iv.add c (Iv.mulNonneg acc xIv)) fun acc' => ivHornerFold xIv cs acc'

lemma iv_hornerFold_sound (x : ℝ) (xIv : Iv) (hx0 : 0 ≤ xIv.1) (hx : Iv.Contains x xIv)
    (cR : ℕ → ℝ) (cIv : ℕ → Iv) :
    ∀ (K : ℕ) (rem : ℝ) (remIv : Iv),
      (∀ k < K, 0 ≤ (cIv k).1) →
      (∀ k < K, Iv.Contains (cR k) (cIv k)) →
      0 ≤ remIv.1 → Iv.Contains rem remIv →
      0 ≤ (ivHornerFold xIv ((List.range K).reverse.map cIv) remIv).1 ∧
      Iv.Contains ((∑ k ∈ Finset.range K, cR k * x ^ k) + rem * x ^ K)
        (ivHornerFold xIv ((List.range K).reverse.map cIv) remIv) := by
  intro K
  induction K with
  | zero =>
    intro rem remIv _ _ hrem0 hrem
    simp only [ivHornerFold, List.range_zero, List.reverse_nil, List.map_nil,
      Finset.range_zero, Finset.sum_empty, pow_zero, mul_one, zero_add]
    exact ⟨hrem0, hrem⟩
  | succ K ih =>
    intro rem remIv hc_lo hc_s hrem0 hrem
    have hrev : (List.range (K + 1)).reverse = K :: (List.range K).reverse := by
      rw [List.range_succ, List.reverse_append]; rfl
    have hstep_lo : 0 ≤ (Iv.add (cIv K) (Iv.mulNonneg remIv xIv)).1 :=
      add_nonneg (hc_lo K (Nat.lt_succ_self K)) (iv_mul_nonneg_lo_nonneg hrem0 hx0)
    have hstep_iv : Iv.Contains (cR K + rem * x) (Iv.add (cIv K) (Iv.mulNonneg remIv xIv)) :=
      iv_add_sound (hc_s K (Nat.lt_succ_self K)) (iv_mul_nonneg_sound hrem0 hx0 hrem hx)
    have hih := ih (cR K + rem * x) (Iv.add (cIv K) (Iv.mulNonneg remIv xIv))
      (fun k hk => hc_lo k (Nat.lt_succ_of_lt hk))
      (fun k hk => hc_s k (Nat.lt_succ_of_lt hk))
      hstep_lo hstep_iv
    have hsum : (∑ k ∈ Finset.range (K + 1), cR k * x ^ k) + rem * x ^ (K + 1) =
        (∑ k ∈ Finset.range K, cR k * x ^ k) + (cR K + rem * x) * x ^ K := by
      rw [Finset.sum_range_succ, pow_succ]; ring
    rw [hsum]
    simpa only [ivHornerFold, hrev, List.map_cons, forceIv_eq] using hih

lemma iv_hornerFold_lo_nonneg (xIv : Iv) (hx0 : 0 ≤ xIv.1) :
    ∀ (cs : List Iv) (remIv : Iv),
      (∀ c ∈ cs, 0 ≤ c.1) → 0 ≤ remIv.1 → 0 ≤ (ivHornerFold xIv cs remIv).1
  | [], remIv, _, hrem => by simpa [ivHornerFold] using hrem
  | c :: cs, remIv, hcs, hrem => by
    have hc : 0 ≤ c.1 := hcs c (by simp)
    have hstep : 0 ≤ (Iv.add c (Iv.mulNonneg remIv xIv)).1 :=
      add_nonneg hc (iv_mul_nonneg_lo_nonneg hrem hx0)
    simpa [ivHornerFold, forceIv_eq] using iv_hornerFold_lo_nonneg xIv hx0 cs _ (fun c' hc' => hcs c' (by simp [hc'])) hstep

lemma iv_hornerFold_hi_nonneg (xIv : Iv) (hx0 : 0 ≤ xIv.2) :
    ∀ (cs : List Iv) (remIv : Iv),
      (∀ c ∈ cs, 0 ≤ c.2) → 0 ≤ remIv.2 → 0 ≤ (ivHornerFold xIv cs remIv).2
  | [], remIv, _, hrem => by simpa [ivHornerFold] using hrem
  | c :: cs, remIv, hcs, hrem => by
    have hc : 0 ≤ c.2 := hcs c (by simp)
    have hstep : 0 ≤ (Iv.add c (Iv.mulNonneg remIv xIv)).2 :=
      add_nonneg hc (iv_mul_nonneg_hi_nonneg hrem hx0)
    simpa [ivHornerFold, forceIv_eq] using iv_hornerFold_hi_nonneg xIv hx0 cs _ (fun c' hc' => hcs c' (by simp [hc'])) hstep

/-- Halve interval `z` `p` times until `z.2 ≤ IV_SCALE` (bounded by `fuel` steps). -/
def ivHalveToUnit : ℕ → Iv → ℕ × Iv
  | 0, z => (0, z)
  | fuel + 1, z =>
    if z.2 ≤ IV_SCALE then (0, z)
    else
      let (p, w) := ivHalveToUnit fuel (Iv.divIntPos z 2)
      (p + 1, w)

/-- Precomputed 128-bit coefficients `1/(2k+1)!` and `1/(2k)!` for `K = 10` terms. -/
def ivSinhOddCoeffsRev (K : ℕ) : List Iv :=
  (List.range K).reverse.map fun k => Iv.ofRat 1 (Nat.factorial (2 * k + 1) : ℕ)

def ivSinhEvenCoeffsRev (K : ℕ) : List Iv :=
  (List.range K).reverse.map fun k => Iv.ofRat 1 (Nat.factorial (2 * k) : ℕ)

/-- Literal cached `K = 10` Taylor coefficients for `Iv.sinhOverZNonneg` (avoids repeated
factorial reduction inside kernel `decide +kernel` and `nanoda_bin`). -/
def ivSinhOdd10Cache : List Iv :=
  [(2797337219315019621968, 2797337219315019621969),
   (956689329005736710713384, 956689329005736710713385),
   (260219497489560385314040664, 260219497489560385314040665),
   (54646094472807680915948539537, 54646094472807680915948539538),
   (8524790737757998222887972167903, 8524790737757998222887972167904),
   (937726981153379804517676938469378, 937726981153379804517676938469379),
   (67516342643043345925272739569795280, 67516342643043345925272739569795281),
   (2835686391007820528861455061931401762, 2835686391007820528861455061931401763),
   (56713727820156410577229101238628035242, 56713727820156410577229101238628035243),
   (340282366920938463463374607431768211456, 340282366920938463463374607431768211456)]

def ivSinhEven10Cache : List Iv :=
  [(53149407166985372817410, 53149407166985372817411),
   (16263718593097524082127541, 16263718593097524082127542),
   (3903292462343405779710609966, 3903292462343405779710609967),
   (710399228146499851907331013991, 710399228146499851907331013992),
   (93772698115337980451767693846937, 93772698115337980451767693846938),
   (8439542830380418240659092446224410, 8439542830380418240659092446224411),
   (472614398501303421476909176988566960, 472614398501303421476909176988566961),
   (14178431955039102644307275309657008810, 14178431955039102644307275309657008811),
   (170141183460469231731687303715884105728, 170141183460469231731687303715884105728),
   (340282366920938463463374607431768211456, 340282366920938463463374607431768211456)]

def ivSinhOdd10TailHi : ℤ := 13320653425309617248
def ivSinhEven10TailHi : ℤ := 279733721931501962198

private lemma ivSinhOdd10Cache_eq : ivSinhOdd10Cache = ivSinhOddCoeffsRev 10 := by decide +kernel
private lemma ivSinhEven10Cache_eq : ivSinhEven10Cache = ivSinhEvenCoeffsRev 10 := by decide +kernel
private lemma ivSinhOdd10TailHi_eq :
    ivSinhOdd10TailHi = (Iv.mulIntNonneg 2 (Iv.ofRat 1 (Nat.factorial 21 : ℕ))).2 := by decide +kernel
private lemma ivSinhEven10TailHi_eq :
    ivSinhEven10TailHi = (Iv.mulIntNonneg 2 (Iv.ofRat 1 (Nat.factorial 20 : ℕ))).2 := by decide +kernel

/-- Strict doubling loop for `(sinh(w)/w, cosh(w), w^2)` (`O(p)` instead of `O(3^p)` in kernel `whnf`). -/
def ivSinhDoubleLoop : ℕ → Iv → Iv → Iv → Iv
  | 0, sCur, _, _ => sCur
  | p + 1, sCur, cCur, w2Cur =>
    forceIv (Iv.mulNonneg sCur cCur) fun sNext =>
    forceIv (Iv.add (Iv.mulNonneg cCur cCur) (Iv.mulNonneg w2Cur (Iv.mulNonneg sCur sCur))) fun cNext =>
    forceIv (Iv.mulIntNonneg 4 w2Cur) fun w2Next =>
    ivSinhDoubleLoop p sNext cNext w2Next

/-- Certified 128-bit outward-rounded enclosure of `sinh(z)/z` for `0 ≤ z ≤ 2^16`. -/
def Iv.sinhOverZNonneg (z : Iv) : Iv :=
  let (p, w) := ivHalveToUnit 16 z
  forceIv w fun w =>
  forceIv (Iv.mulNonneg w w) fun w2 =>
  forceIv (ivHornerFold w2 ivSinhOdd10Cache (0, ivSinhOdd10TailHi)) fun s0 =>
  forceIv (ivHornerFold w2 ivSinhEven10Cache (0, ivSinhEven10TailHi)) fun c0 =>
  ivSinhDoubleLoop p s0 c0 w2

private lemma sinhOverZ_double (w : ℝ) :
    sinhOverZ (2 * w) = sinhOverZ w * Real.cosh w ∧
    Real.cosh (2 * w) = Real.cosh w * Real.cosh w + w ^ 2 * (sinhOverZ w * sinhOverZ w) := by
  by_cases hw : w = 0
  · subst hw; simp [sinhOverZ, Real.cosh_zero]
  · have h2w : 2 * w ≠ 0 := mul_ne_zero two_ne_zero hw
    constructor
    · simp only [sinhOverZ, hw, h2w, ↓reduceIte]
      rw [show (2 : ℝ) * w = w + w from by ring, Real.sinh_add]
      field_simp [hw]
    · simp only [sinhOverZ, hw, ↓reduceIte]
      rw [show (2 : ℝ) * w = w + w from by ring, Real.cosh_add]
      field_simp [hw]

private lemma iv_halveToUnit_sound :
    ∀ (fuel : ℕ) (x : ℝ) (z : Iv),
      0 ≤ z.1 → Iv.Contains x z →
      let (p, w) := ivHalveToUnit fuel z
      0 ≤ w.1 ∧ Iv.Contains (x / (2 : ℝ) ^ p) w ∧
        (z.2 ≤ (2 : ℤ) ^ fuel * IV_SCALE → w.2 ≤ IV_SCALE)
  | 0, x, z, hz0, hx => by
    simp only [ivHalveToUnit, pow_zero, div_one, one_mul]
    exact ⟨hz0, hx, id⟩
  | fuel + 1, x, z, hz0, hx => by
    unfold ivHalveToUnit
    split_ifs with hle
    · simp only [pow_zero, div_one]; exact ⟨hz0, hx, fun _ => hle⟩
    · have hz2_lo : 0 ≤ (Iv.divIntPos z 2).1 := zFloorDiv_nonneg hz0 (by omega)
      have hz2_iv : Iv.Contains (x / 2) (Iv.divIntPos z 2) := by
        simpa using iv_div_int_pos_sound 2 (by omega) hx
      have ih := iv_halveToUnit_sound fuel (x / 2) (Iv.divIntPos z 2) hz2_lo hz2_iv
      rcases h : ivHalveToUnit fuel (Iv.divIntPos z 2) with ⟨p, w⟩
      rw [h] at ih
      refine ⟨ih.1, ?_, ?_⟩
      · rw [show x / (2 : ℝ) ^ (p + 1) = (x / 2) / (2 : ℝ) ^ p by rw [pow_succ, div_div, mul_comm]]
        exact ih.2.1
      · intro hbound
        apply ih.2.2
        change zCeilDiv z.2 2 ≤ (2 : ℤ) ^ fuel * IV_SCALE
        have h1 : z.2 ≤ 2 * ((2 : ℤ) ^ fuel * IV_SCALE) := by
          simpa [pow_succ, mul_comm, mul_left_comm, mul_assoc] using hbound
        unfold zCeilDiv; omega

private lemma iv_sinhDouble_fold_sound :
    ∀ (p : ℕ) (w : ℝ) (sIv cIv w2Iv : Iv),
      0 ≤ sIv.1 → 0 ≤ cIv.1 → 0 ≤ w2Iv.1 →
      Iv.Contains (sinhOverZ w) sIv →
      Iv.Contains (Real.cosh w) cIv →
      Iv.Contains (w ^ 2) w2Iv →
      Iv.Contains (sinhOverZ ((2 : ℝ) ^ p * w)) (ivSinhDoubleLoop p sIv cIv w2Iv) := by
  intro p
  induction p with
  | zero =>
    intro w sIv cIv w2Iv _ _ _ hs _ _
    simpa only [ivSinhDoubleLoop, pow_zero, one_mul] using hs
  | succ p ih =>
    intro w sIv cIv w2Iv hs0 hc0 hw0 hs hc hw2
    simp only [ivSinhDoubleLoop, forceIv_eq]
    have hstep := sinhOverZ_double w
    have hs1_lo : 0 ≤ (Iv.mulNonneg sIv cIv).1 := iv_mul_nonneg_lo_nonneg hs0 hc0
    have hs1 : Iv.Contains (sinhOverZ (2 * w)) (Iv.mulNonneg sIv cIv) := by
      rw [hstep.1]; exact iv_mul_nonneg_sound hs0 hc0 hs hc
    have hss_lo := iv_mul_nonneg_lo_nonneg hs0 hs0
    have hc1_lo : 0 ≤ (Iv.add (Iv.mulNonneg cIv cIv) (Iv.mulNonneg w2Iv (Iv.mulNonneg sIv sIv))).1 :=
      add_nonneg (iv_mul_nonneg_lo_nonneg hc0 hc0) (iv_mul_nonneg_lo_nonneg hw0 hss_lo)
    have hc1 : Iv.Contains (Real.cosh (2 * w))
        (Iv.add (Iv.mulNonneg cIv cIv) (Iv.mulNonneg w2Iv (Iv.mulNonneg sIv sIv))) := by
      rw [hstep.2]
      exact iv_add_sound (iv_mul_nonneg_sound hc0 hc0 hc hc)
        (iv_mul_nonneg_sound hw0 hss_lo hw2 (iv_mul_nonneg_sound hs0 hs0 hs hs))
    have hw1_lo : 0 ≤ (Iv.mulIntNonneg 4 w2Iv).1 := mul_nonneg (by omega) hw0
    have hw1 : Iv.Contains ((2 * w) ^ 2) (Iv.mulIntNonneg 4 w2Iv) := by
      rw [show (2 * w) ^ 2 = ((4 : ℤ) : ℝ) * w ^ 2 by push_cast; ring]
      exact iv_mul_int_nonneg_sound 4 (by omega) hw2
    have hih := ih (2 * w) _ _ _ hs1_lo hc1_lo hw1_lo hs1 hc1 hw1
    have hexp : (2 : ℝ) ^ (p + 1) * w = (2 : ℝ) ^ p * (2 * w) := by rw [pow_succ]; ring
    rw [hexp]; exact hih

theorem iv_sinh_over_z_sound {z : ℝ} {zIv : Iv}
    (hz0 : 0 ≤ zIv.1) (hzBound : zIv.2 ≤ (2 : ℤ) ^ 16 * IV_SCALE) (hz : Iv.Contains z zIv) :
    Iv.Contains (sinhOverZ z) (Iv.sinhOverZNonneg zIv) := by
  have hhalve := iv_halveToUnit_sound 16 z zIv hz0 hz
  unfold Iv.sinhOverZNonneg
  simp only [forceIv_eq]
  rw [ivSinhOdd10Cache_eq, ivSinhEven10Cache_eq, ivSinhOdd10TailHi_eq, ivSinhEven10TailHi_eq]
  rcases hh : ivHalveToUnit 16 zIv with ⟨p, wIv⟩
  rw [hh] at hhalve
  set w := z / (2 : ℝ) ^ p
  have hwIv_lo : 0 ≤ wIv.1 := hhalve.1
  have hwIv : Iv.Contains w wIv := hhalve.2.1
  have hwIv_hi : wIv.2 ≤ IV_SCALE := hhalve.2.2 hzBound
  have hs := ivScaleR_pos
  have hw0 : 0 ≤ w := le_trans (div_nonneg (by exact_mod_cast hwIv_lo) (le_of_lt hs)) hwIv.1
  have hw1 : w ≤ 1 := by
    have h1 : (wIv.2 : ℝ) / ivScaleR ≤ 1 := by
      rw [div_le_one hs, ← ivScale_cast]; exact_mod_cast hwIv_hi
    exact le_trans hwIv.2 h1
  have hw2_lo : 0 ≤ (Iv.mulNonneg wIv wIv).1 := iv_mul_nonneg_lo_nonneg hwIv_lo hwIv_lo
  have hw2 : Iv.Contains (w ^ 2) (Iv.mulNonneg wIv wIv) := by
    rw [sq]; exact iv_mul_nonneg_sound hwIv_lo hwIv_lo hwIv hwIv
  have htb := sinhOverZ_taylor_bounds 10 (by omega) w hw0 hw1
  -- Odd series Horner
  have hs_tail_iv : Iv.Contains (2 / (Nat.factorial 21 : ℝ))
      (Iv.mulIntNonneg 2 (Iv.ofRat 1 (Nat.factorial 21 : ℕ))) := by
    have h1 := iv_ofRat_sound 1 (Nat.factorial 21 : ℕ) (by exact_mod_cast Nat.factorial_pos 21)
    have h2 := iv_mul_int_nonneg_sound 2 (by omega) h1
    convert h2 using 1; push_cast; ring
  have hc_tail_iv : Iv.Contains (2 / (Nat.factorial 20 : ℝ))
      (Iv.mulIntNonneg 2 (Iv.ofRat 1 (Nat.factorial 20 : ℕ))) := by
    have h1 := iv_ofRat_sound 1 (Nat.factorial 20 : ℕ) (by exact_mod_cast Nat.factorial_pos 20)
    have h2 := iv_mul_int_nonneg_sound 2 (by omega) h1
    convert h2 using 1; push_cast; ring
  -- Extract exact remainder ratio `sRem = (sinhOverZ w - P_S) / (w^2)^10` (or `0` when `w = 0`)
  let PS := ∑ k ∈ Finset.range 10, (w ^ 2) ^ k / (Nat.factorial (2 * k + 1) : ℝ)
  let PC := ∑ k ∈ Finset.range 10, (w ^ 2) ^ k / (Nat.factorial (2 * k) : ℝ)
  let sRem := if w = 0 then (0 : ℝ) else (sinhOverZ w - PS) / (w ^ 2) ^ 10
  let cRem := if w = 0 then (0 : ℝ) else (Real.cosh w - PC) / (w ^ 2) ^ 10
  have hsRem_eq : sinhOverZ w = PS + sRem * (w ^ 2) ^ 10 := by
    by_cases hwz : w = 0
    · have hPS : PS = 1 := by
        dsimp only [PS]; rw [hwz, Finset.sum_range_succ']
        simp only [Nat.zero_add, mul_zero, pow_zero, Nat.factorial_one, Nat.cast_one, div_one]
        have hz : ∀ k ∈ Finset.range 9, ((0 : ℝ) ^ 2) ^ (k + 1) / (Nat.factorial (2 * (k + 1) + 1) : ℝ) = 0 := by
          intro k _; rw [zero_pow (by omega), zero_pow (by omega)]; ring
        rw [Finset.sum_eq_zero hz, zero_add]
      rw [hwz, hPS]; simp [sinhOverZ, sRem, hwz]
    · have hne : (w ^ 2) ^ 10 ≠ 0 := pow_ne_zero _ (pow_ne_zero _ hwz)
      simp only [sRem, hwz, ↓reduceIte, div_mul_cancel₀ _ hne]; ring
  have hcRem_eq : Real.cosh w = PC + cRem * (w ^ 2) ^ 10 := by
    by_cases hwz : w = 0
    · have hPC : PC = 1 := by
        dsimp only [PC]; rw [hwz, Finset.sum_range_succ']
        simp only [mul_zero, pow_zero, Nat.factorial_zero, Nat.cast_one, div_one]
        have hz : ∀ k ∈ Finset.range 9, ((0 : ℝ) ^ 2) ^ (k + 1) / (Nat.factorial (2 * (k + 1)) : ℝ) = 0 := by
          intro k _; rw [zero_pow (by omega), zero_pow (by omega)]; ring
        rw [Finset.sum_eq_zero hz, zero_add]
      rw [hwz, hPC]; simp [Real.cosh_zero, cRem, hwz]
    · have hne : (w ^ 2) ^ 10 ≠ 0 := pow_ne_zero _ (pow_ne_zero _ hwz)
      simp only [cRem, hwz, ↓reduceIte, div_mul_cancel₀ _ hne]; ring
  have hsRem_iv : Iv.Contains sRem (0, (Iv.mulIntNonneg 2 (Iv.ofRat 1 (Nat.factorial 21 : ℕ))).2) := by
    constructor
    · simp only [Int.cast_zero, zero_div]
      by_cases hwz : w = 0
      · simp [sRem, hwz]
      · simp only [sRem, hwz, ↓reduceIte]
        exact div_nonneg (by linarith [htb.1]) (pow_nonneg (sq_nonneg w) _)
    · by_cases hwz : w = 0
      · simp only [sRem, hwz, ↓reduceIte]
        exact le_trans (by positivity : (0 : ℝ) ≤ 2 / (Nat.factorial 21 : ℝ)) hs_tail_iv.2
      · simp only [sRem, hwz, ↓reduceIte]
        have hpos : 0 < (w ^ 2) ^ 10 := pow_pos (sq_pos_of_ne_zero hwz) _
        have hle : (sinhOverZ w - PS) / (w ^ 2) ^ 10 ≤ 2 / (Nat.factorial 21 : ℝ) := by
          rw [div_le_iff₀ hpos]
          have := htb.2.1; dsimp only [PS]
          linarith [div_mul_eq_mul_div (2 : ℝ) (Nat.factorial 21 : ℝ) ((w ^ 2) ^ 10)]
        exact le_trans hle hs_tail_iv.2
  have hcRem_iv : Iv.Contains cRem (0, (Iv.mulIntNonneg 2 (Iv.ofRat 1 (Nat.factorial 20 : ℕ))).2) := by
    constructor
    · simp only [Int.cast_zero, zero_div]
      by_cases hwz : w = 0
      · simp [cRem, hwz]
      · simp only [cRem, hwz, ↓reduceIte]
        exact div_nonneg (by linarith [htb.2.2.1]) (pow_nonneg (sq_nonneg w) _)
    · by_cases hwz : w = 0
      · simp only [cRem, hwz, ↓reduceIte]
        exact le_trans (by positivity : (0 : ℝ) ≤ 2 / (Nat.factorial 20 : ℝ)) hc_tail_iv.2
      · simp only [cRem, hwz, ↓reduceIte]
        have hpos : 0 < (w ^ 2) ^ 10 := pow_pos (sq_pos_of_ne_zero hwz) _
        have hle : (Real.cosh w - PC) / (w ^ 2) ^ 10 ≤ 2 / (Nat.factorial 20 : ℝ) := by
          rw [div_le_iff₀ hpos]
          have := htb.2.2.2; dsimp only [PC]
          linarith [div_mul_eq_mul_div (2 : ℝ) (Nat.factorial 20 : ℝ) ((w ^ 2) ^ 10)]
        exact le_trans hle hc_tail_iv.2
  have hs0_res := iv_hornerFold_sound (w ^ 2) (Iv.mulNonneg wIv wIv) hw2_lo hw2
    (fun k => 1 / (Nat.factorial (2 * k + 1) : ℝ))
    (fun k => Iv.ofRat 1 (Nat.factorial (2 * k + 1) : ℕ))
    10 sRem (0, (Iv.mulIntNonneg 2 (Iv.ofRat 1 (Nat.factorial 21 : ℕ))).2)
    (fun k _ => iv_ofRat_lo_nonneg (by omega) (by exact_mod_cast Nat.factorial_pos _))
    (fun k _ => by simpa using iv_ofRat_sound 1 (Nat.factorial (2 * k + 1) : ℕ) (by exact_mod_cast Nat.factorial_pos _))
    (le_refl 0) hsRem_iv
  have hc0_res := iv_hornerFold_sound (w ^ 2) (Iv.mulNonneg wIv wIv) hw2_lo hw2
    (fun k => 1 / (Nat.factorial (2 * k) : ℝ))
    (fun k => Iv.ofRat 1 (Nat.factorial (2 * k) : ℕ))
    10 cRem (0, (Iv.mulIntNonneg 2 (Iv.ofRat 1 (Nat.factorial 20 : ℕ))).2)
    (fun k _ => iv_ofRat_lo_nonneg (by omega) (by exact_mod_cast Nat.factorial_pos _))
    (fun k _ => by simpa using iv_ofRat_sound 1 (Nat.factorial (2 * k) : ℕ) (by exact_mod_cast Nat.factorial_pos _))
    (le_refl 0) hcRem_iv
  have hs0_iv : Iv.Contains (sinhOverZ w)
      (ivHornerFold (Iv.mulNonneg wIv wIv) (ivSinhOddCoeffsRev 10)
        (0, (Iv.mulIntNonneg 2 (Iv.ofRat 1 (Nat.factorial 21 : ℕ))).2)) := by
    rw [hsRem_eq]
    have hsum : (∑ k ∈ Finset.range 10, 1 / (Nat.factorial (2 * k + 1) : ℝ) * (w ^ 2) ^ k) = PS := by
      refine Finset.sum_congr rfl fun k _ => by ring
    rw [← hsum]; exact hs0_res.2
  have hc0_iv : Iv.Contains (Real.cosh w)
      (ivHornerFold (Iv.mulNonneg wIv wIv) (ivSinhEvenCoeffsRev 10)
        (0, (Iv.mulIntNonneg 2 (Iv.ofRat 1 (Nat.factorial 20 : ℕ))).2)) := by
    rw [hcRem_eq]
    have hsum : (∑ k ∈ Finset.range 10, 1 / (Nat.factorial (2 * k) : ℝ) * (w ^ 2) ^ k) = PC := by
      refine Finset.sum_congr rfl fun k _ => by ring
    rw [← hsum]; exact hc0_res.2
  have hdbl := iv_sinhDouble_fold_sound p w _ _ (Iv.mulNonneg wIv wIv)
    hs0_res.1 hc0_res.1 hw2_lo hs0_iv hc0_iv hw2
  have hzw : (2 : ℝ) ^ p * w = z := by
    dsimp only [w]; field_simp [pow_ne_zero p (two_ne_zero : (2 : ℝ) ≠ 0)]
  rw [hzw] at hdbl
  exact hdbl

/-! ### 5. Exact Bernstein Antiderivative `I_m(t)`, `p2Marginal` Derivative & Log-Concave Bound -/

/-- Telescoping exact antiderivative identity:
`I_m(t) = ∫_t^1 (1 - s^2)^m ds = (1 - t)^{m+1} S_m(t)` for ALL `m ∈ ℕ` and `t ∈ ℝ`. -/
theorem sphereCapI_eq_bernstein (m : ℕ) (t : ℝ) :
    sphereCapI m t = (1 - t) ^ (m + 1) * bernsteinSm m t := by
  let c : ℕ → ℝ := fun j =>
    ((Nat.factorial m : ℝ) ^ 2) / ((Nat.factorial (m - j) : ℝ) * (Nat.factorial (m + j + 1) : ℝ))
  let F : ℝ → ℝ := fun x =>
    ∑ j ∈ Finset.range (m + 1), c j * (1 + x) ^ (m - j) * (1 - x) ^ (m + 1 + j)
  have hF_eq : ∀ x : ℝ, F x = (1 - x) ^ (m + 1) * bernsteinSm m x := by
    intro x
    dsimp only [F, bernsteinSm, c]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [pow_add]; ring
  have hF1 : F 1 = 0 := by
    rw [hF_eq 1, sub_self, zero_pow (by omega), zero_mul]
  have hF_deriv : ∀ x : ℝ, HasDerivAt F (-((1 - x ^ 2) ^ m)) x := by
    intro x
    let A : ℕ → ℝ := fun j =>
      ((Nat.factorial m : ℝ) ^ 2) / ((Nat.factorial (m - j) : ℝ) * (Nat.factorial (m + j) : ℝ)) *
        (1 + x) ^ (m - j) * (1 - x) ^ (m + j)
    have hterm : ∀ j ∈ Finset.range (m + 1),
        HasDerivAt (fun s => c j * (1 + s) ^ (m - j) * (1 - s) ^ (m + 1 + j))
          ((if j < m then A (j + 1) else 0) - A j) x := by
      intro j hj
      have hjm : j ≤ m := Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)
      have hd1 : HasDerivAt (fun s : ℝ => (1 + s) ^ (m - j))
          (((m - j : ℕ) : ℝ) * (1 + x) ^ (m - j - 1)) x := by
        simpa [mul_one] using ((hasDerivAt_id x).const_add (1 : ℝ)).fun_pow (m - j)
      have hd2 : HasDerivAt (fun s : ℝ => (1 - s) ^ (m + 1 + j))
          (-(((m + 1 + j : ℕ) : ℝ) * (1 - x) ^ (m + j))) x := by
        have hsub : HasDerivAt (fun s : ℝ => 1 - s) (-1) x := by
          simpa using (hasDerivAt_const x (1 : ℝ)).fun_sub (hasDerivAt_id x)
        have hp := hsub.fun_pow (m + 1 + j)
        convert hp using 1
        rw [show m + 1 + j - 1 = m + j from by omega]; ring
      have hprod := (hd1.const_mul (c j)).fun_mul hd2
      convert hprod using 1
      have hterm2 : c j * (1 + x) ^ (m - j) * (-(((m + 1 + j : ℕ) : ℝ) * (1 - x) ^ (m + j))) = -A j := by
        dsimp only [c, A]
        have hfac : Nat.factorial (m + j + 1) = (m + j + 1) * Nat.factorial (m + j) := Nat.factorial_succ _
        have hne1 : (Nat.factorial (m - j) : ℝ) ≠ 0 := by positivity
        have hne2 : (Nat.factorial (m + j) : ℝ) ≠ 0 := by positivity
        have hne3 : ((m + j + 1 : ℕ) : ℝ) ≠ 0 := by positivity
        rw [hfac, show m + 1 + j = m + j + 1 from by omega]
        push_cast; field_simp [hne1, hne2, hne3]
      by_cases hlt : j < m
      · simp only [hlt, ↓reduceIte]
        have hterm1 : c j * (((m - j : ℕ) : ℝ) * (1 + x) ^ (m - j - 1)) * (1 - x) ^ (m + 1 + j) = A (j + 1) := by
          dsimp only [c, A]
          have hsub1 : m - j = (m - (j + 1)) + 1 := by omega
          have hfac : Nat.factorial (m - j) = (m - j) * Nat.factorial (m - (j + 1)) := by
            conv_lhs => rw [hsub1]
            rw [Nat.factorial_succ, ← hsub1]
          have hne1 : (Nat.factorial (m - (j + 1)) : ℝ) ≠ 0 := by positivity
          have hne2 : (Nat.factorial (m + j + 1) : ℝ) ≠ 0 := by positivity
          have hne3 : ((m - j : ℕ) : ℝ) ≠ 0 := by exact_mod_cast (by omega : m - j ≠ 0)
          rw [hfac, show m - j - 1 = m - (j + 1) from by omega,
              show m + 1 + j = m + (j + 1) from by omega,
              show m + j + 1 = m + (j + 1) from by omega]
          push_cast; field_simp [hne1, hne2, hne3]
        linarith
      · have hjeq : j = m := by omega
        subst hjeq
        simp only [lt_irrefl, ↓reduceIte, Nat.sub_self, Nat.cast_zero, zero_mul, mul_zero, zero_sub]
        rw [Nat.sub_self] at hterm2
        linarith
    have hsum_deriv := HasDerivAt.fun_sum hterm
    convert hsum_deriv using 1
    -- Telescope `∑_{j=0}^m ((if j < m then A (j+1) else 0) - A j) = -A 0`
    have htele : (∑ j ∈ Finset.range (m + 1), ((if j < m then A (j + 1) else 0) - A j)) = -A 0 := by
      rw [Finset.sum_range_succ]
      simp only [lt_irrefl, ↓reduceIte, zero_sub]
      have hpart : ∑ j ∈ Finset.range m, ((if j < m then A (j + 1) else 0) - A j) =
          ∑ j ∈ Finset.range m, (A (j + 1) - A j) := by
        refine Finset.sum_congr rfl fun j hj => ?_
        have hlt : j < m := Finset.mem_range.mp hj
        simp only [hlt, ↓reduceIte]
      rw [hpart, Finset.sum_range_sub A m]
      ring
    rw [htele]
    dsimp only [A]
    simp only [Nat.sub_zero, Nat.add_zero]
    have hne : (Nat.factorial m : ℝ) ≠ 0 := by positivity
    have hmul : (1 + x) ^ m * (1 - x) ^ m = (1 - x ^ 2) ^ m := by
      rw [← mul_pow]; congr 1; ring
    rw [mul_assoc, hmul]
    field_simp [hne]
  have hcont : Continuous (fun s : ℝ => (1 - s ^ 2) ^ m) :=
    (continuous_const.sub (continuous_pow 2)).pow m
  have hF_neg : ∀ s : ℝ, HasDerivAt (fun x => -F x) ((1 - s ^ 2) ^ m) s := fun s => by
    simpa only [neg_neg] using (hF_deriv s).fun_neg
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun s _ => hF_neg s) (hcont.intervalIntegrable t 1)
  have : sphereCapI m t = F t := by
    unfold sphereCapI
    rw [hftc, hF1]; ring
  rw [this, hF_eq t]

/-- Exact integration-by-parts recurrence for `I_m(t)`:
`(2m + 1) I_m(t) = 2m I_{m-1}(t) - t (1 - t^2)^m` for `m ≥ 1`. -/
theorem sphereCapI_recurrence (m : ℕ) (hm : 1 ≤ m) (t : ℝ) :
    (2 * (m : ℝ) + 1) * sphereCapI m t =
      2 * (m : ℝ) * sphereCapI (m - 1) t - t * (1 - t ^ 2) ^ m := by
  have hd : ∀ s : ℝ, HasDerivAt (fun x => x * (1 - x ^ 2) ^ m)
      ((2 * (m : ℝ) + 1) * (1 - s ^ 2) ^ m - 2 * (m : ℝ) * (1 - s ^ 2) ^ (m - 1)) s := by
    intro s
    have h1 : HasDerivAt (fun x : ℝ => 1 - x ^ 2) (-(2 * s)) s := by
      have := (hasDerivAt_const s (1 : ℝ)).fun_sub (hasDerivAt_pow 2 s)
      convert this using 1; ring
    have h2 : HasDerivAt (fun x : ℝ => (1 - x ^ 2) ^ m)
        ((m : ℝ) * (1 - s ^ 2) ^ (m - 1) * (-(2 * s))) s := h1.fun_pow m
    have hprod : HasDerivAt (fun x : ℝ => x * (1 - x ^ 2) ^ m)
        (1 * (1 - s ^ 2) ^ m + s * ((m : ℝ) * (1 - s ^ 2) ^ (m - 1) * (-(2 * s)))) s :=
      (hasDerivAt_id s).fun_mul h2
    convert hprod using 1
    have hsplit : (1 - s ^ 2) ^ m = (1 - s ^ 2) ^ (m - 1) * (1 - s ^ 2) := by
      rw [← pow_succ, show m - 1 + 1 = m from by omega]
    rw [hsplit]; ring
  have hc1 : Continuous (fun s : ℝ => (2 * (m : ℝ) + 1) * (1 - s ^ 2) ^ m) :=
    continuous_const.mul ((continuous_const.sub (continuous_pow 2)).pow m)
  have hc2 : Continuous (fun s : ℝ => 2 * (m : ℝ) * (1 - s ^ 2) ^ (m - 1)) :=
    continuous_const.mul ((continuous_const.sub (continuous_pow 2)).pow (m - 1))
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt (fun s _ => hd s)
    ((hc1.sub hc2).intervalIntegrable t 1)
  rw [intervalIntegral.integral_sub (hc1.intervalIntegrable t 1) (hc2.intervalIntegrable t 1),
      intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul] at hftc
  have h1 : (1 : ℝ) * (1 - (1 : ℝ) ^ 2) ^ m = 0 := by
    rw [one_pow, sub_self, zero_pow (by omega), mul_zero]
  rw [h1, zero_sub] at hftc
  unfold sphereCapI
  linarith

lemma sphereCapI_hasDerivAt (m : ℕ) (t : ℝ) :
    HasDerivAt (sphereCapI m) (-((1 - t ^ 2) ^ m)) t := by
  have hcont : Continuous (fun s : ℝ => (1 - s ^ 2) ^ m) :=
    (continuous_const.sub (continuous_pow 2)).pow m
  have h1 : HasDerivAt (fun x : ℝ => ∫ s in (1 : ℝ)..x, (1 - s ^ 2) ^ m) ((1 - t ^ 2) ^ m) t :=
    intervalIntegral.integral_hasDerivAt_right (hcont.intervalIntegrable 1 t)
      (hcont.stronglyMeasurableAtFilter _ _) hcont.continuousAt
  have heq : sphereCapI m = fun x => -(∫ s in (1 : ℝ)..x, (1 - s ^ 2) ^ m) := by
    ext x; unfold sphereCapI; rw [intervalIntegral.integral_symm]
  rw [heq]; exact h1.neg

lemma sphereCapI_pos (m : ℕ) {t : ℝ} (ht1 : t < 1) (ht_ge : -1 ≤ t) :
    0 < sphereCapI m t := by
  rw [sphereCapI_eq_bernstein]
  have h1mt : 0 < 1 - t := by linarith
  have hSm : 0 < bernsteinSm m t := by
    unfold bernsteinSm
    rw [Finset.sum_range_succ]
    have hlast_pos : 0 < (((Nat.factorial m : ℝ) ^ 2) /
        ((Nat.factorial (m - m) : ℝ) * (Nat.factorial (m + m + 1) : ℝ))) *
        (1 + t) ^ (m - m) * (1 - t) ^ m := by
      simp only [Nat.sub_self, pow_zero, mul_one]
      have hfac1 : (0 : ℝ) < (Nat.factorial m : ℝ) ^ 2 := by positivity
      have hfac2 : (0 : ℝ) < (Nat.factorial 0 : ℝ) * (Nat.factorial (m + m + 1) : ℝ) := by positivity
      exact mul_pos (div_pos hfac1 hfac2) (pow_pos h1mt m)
    have hrest_nn : 0 ≤ ∑ j ∈ Finset.range m,
        (((Nat.factorial m : ℝ) ^ 2) /
          ((Nat.factorial (m - j) : ℝ) * (Nat.factorial (m + j + 1) : ℝ))) *
          (1 + t) ^ (m - j) * (1 - t) ^ j := by
      refine Finset.sum_nonneg fun j _ => ?_
      have h1pt : 0 ≤ 1 + t := by linarith
      positivity
    linarith
  exact mul_pos (pow_pos h1mt (m + 1)) hSm

lemma sphereCapI_nonneg (m : ℕ) {t : ℝ} (ht1 : t ≤ 1) (ht_ge : -1 ≤ t) :
    0 ≤ sphereCapI m t := by
  rcases eq_or_lt_of_le ht1 with rfl | hlt
  · unfold sphereCapI; simp
  · exact le_of_lt (sphereCapI_pos m hlt ht_ge)

private lemma p2Marginal_deriv_alg (m : ℕ) (hm : 1 ≤ m)
    {cosA ξ tanA rt t Im Im1 : ℝ}
    (hcos_ne : cosA ≠ 0) (homx2_ne : 1 - ξ ^ 2 ≠ 0) (hrt_ne : rt ≠ 0)
    (hrt_sq : rt ^ 2 = 1 - ξ ^ 2) (htan_sq : tanA ^ 2 = (1 - cosA ^ 2) / cosA ^ 2)
    (ht : t = ξ * tanA / rt)
    (hrec : (2 * (m : ℝ) + 1) * Im = 2 * (m : ℝ) * Im1 - t * (1 - t ^ 2) ^ m) :
    (-(2 * (m : ℝ) + 1) * ξ * (1 - ξ ^ 2) ^ (m - 1) * rt) * Im +
      ((1 - ξ ^ 2) ^ m * rt) * ((-((1 - t ^ 2) ^ m)) * (tanA / ((1 - ξ ^ 2) * rt))) =
    -tanA * (1 - ξ ^ 2 / cosA ^ 2) ^ m -
      2 * (m : ℝ) * ξ * (1 - ξ ^ 2) ^ (m - 1) * rt * Im1 := by
  have h1mt2 : 1 - t ^ 2 = (1 - ξ ^ 2 / cosA ^ 2) / (1 - ξ ^ 2) := by
    rw [ht, div_pow, mul_pow, hrt_sq, htan_sq]
    have hcos2_ne : cosA ^ 2 ≠ 0 := pow_ne_zero 2 hcos_ne
    field_simp [homx2_ne, hcos2_ne]
    ring
  have hpow_cancel : (1 - ξ ^ 2) ^ m * (1 - t ^ 2) ^ m = (1 - ξ ^ 2 / cosA ^ 2) ^ m := by
    rw [← mul_pow, h1mt2, mul_div_cancel₀ _ homx2_ne]
  have hsplit : (1 - ξ ^ 2) ^ m = (1 - ξ ^ 2) ^ (m - 1) * (1 - ξ ^ 2) := by
    rw [← pow_succ, show m - 1 + 1 = m from by omega]
  have hterm_rec : (-(2 * (m : ℝ) + 1) * ξ * (1 - ξ ^ 2) ^ (m - 1) * rt) * Im =
      -2 * (m : ℝ) * ξ * (1 - ξ ^ 2) ^ (m - 1) * rt * Im1 +
      ξ * t * (1 - ξ ^ 2) ^ (m - 1) * rt * (1 - t ^ 2) ^ m := by
    linear_combination -ξ * (1 - ξ ^ 2) ^ (m - 1) * rt * hrec
  have ht_eq : ξ * t * rt = ξ ^ 2 * tanA := by
    rw [ht]; field_simp [hrt_ne]
  have hA : ξ * t * (1 - ξ ^ 2) ^ (m - 1) * rt * (1 - t ^ 2) ^ m =
      ξ ^ 2 * tanA * (1 - ξ ^ 2) ^ (m - 1) * (1 - t ^ 2) ^ m := by
    linear_combination (1 - ξ ^ 2) ^ (m - 1) * (1 - t ^ 2) ^ m * ht_eq
  have hB : (1 - ξ ^ 2) ^ m * rt * ((-((1 - t ^ 2) ^ m)) * (tanA / ((1 - ξ ^ 2) * rt))) =
      -tanA * (1 - ξ ^ 2) ^ (m - 1) * (1 - t ^ 2) ^ m := by
    rw [hsplit, neg_mul]; field_simp [homx2_ne, hrt_ne]
  have hrem : ξ * t * (1 - ξ ^ 2) ^ (m - 1) * rt * (1 - t ^ 2) ^ m +
      (1 - ξ ^ 2) ^ m * rt * ((-((1 - t ^ 2) ^ m)) * (tanA / ((1 - ξ ^ 2) * rt))) =
      -tanA * (1 - ξ ^ 2 / cosA ^ 2) ^ m := by
    rw [← hpow_cancel, hA, hB, hsplit]; ring
  rw [hterm_rec, add_assoc, hrem]; ring

private lemma hasDerivAt_omx2_sqrt {ξ : ℝ} (homx2_pos : 0 < 1 - ξ ^ 2) :
    HasDerivAt (fun x : ℝ => 1 - x ^ 2) (-(2 * ξ)) ξ ∧
    HasDerivAt (fun x : ℝ => Real.sqrt (1 - x ^ 2)) (-ξ / Real.sqrt (1 - ξ ^ 2)) ξ := by
  have homx2_ne : 1 - ξ ^ 2 ≠ 0 := ne_of_gt homx2_pos
  have hsq_ne : Real.sqrt (1 - ξ ^ 2) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr homx2_pos)
  have hd_omx2 : HasDerivAt (fun x : ℝ => 1 - x ^ 2) (-(2 * ξ)) ξ := by
    have h := (hasDerivAt_const ξ (1 : ℝ)).fun_sub (hasDerivAt_pow 2 ξ)
    have hd : (0 : ℝ) - ((2 : ℕ) : ℝ) * ξ ^ (2 - 1) = -(2 * ξ) := by norm_num
    rw [hd] at h; exact h
  have hd_sq : HasDerivAt (fun x : ℝ => Real.sqrt (1 - x ^ 2)) (-ξ / Real.sqrt (1 - ξ ^ 2)) ξ := by
    have h : HasDerivAt (fun x : ℝ => Real.sqrt (1 - x ^ 2))
        (1 / (2 * Real.sqrt (1 - ξ ^ 2)) * (-(2 * ξ))) ξ :=
      (Real.hasDerivAt_sqrt homx2_ne).comp ξ hd_omx2
    have hd : 1 / (2 * Real.sqrt (1 - ξ ^ 2)) * (-(2 * ξ)) = -ξ / Real.sqrt (1 - ξ ^ 2) := by
      field_simp [hsq_ne]
    rw [hd] at h; exact h
  exact ⟨hd_omx2, hd_sq⟩

private lemma hasDerivAt_p2Pref (m : ℕ) (hm : 1 ≤ m) {ξ : ℝ} (homx2_pos : 0 < 1 - ξ ^ 2) :
    HasDerivAt (fun x : ℝ => (1 - x ^ 2) ^ m * Real.sqrt (1 - x ^ 2))
      (-(2 * (m : ℝ) + 1) * ξ * (1 - ξ ^ 2) ^ (m - 1) * Real.sqrt (1 - ξ ^ 2)) ξ := by
  have hsq_ne : Real.sqrt (1 - ξ ^ 2) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr homx2_pos)
  have hsq_sq : Real.sqrt (1 - ξ ^ 2) ^ 2 = 1 - ξ ^ 2 := Real.sq_sqrt (le_of_lt homx2_pos)
  obtain ⟨hd_omx2, hd_sq⟩ := hasDerivAt_omx2_sqrt homx2_pos
  have hd_pow : HasDerivAt (fun x : ℝ => (1 - x ^ 2) ^ m)
      ((m : ℝ) * (1 - ξ ^ 2) ^ (m - 1) * (-(2 * ξ))) ξ := hd_omx2.fun_pow m
  have h := hd_pow.fun_mul hd_sq
  have hsplit : (1 - ξ ^ 2) ^ m = (1 - ξ ^ 2) ^ (m - 1) * (1 - ξ ^ 2) := by
    rw [← pow_succ, show m - 1 + 1 = m from by omega]
  have hdiv : (1 - ξ ^ 2) / Real.sqrt (1 - ξ ^ 2) = Real.sqrt (1 - ξ ^ 2) := by
    rw [div_eq_iff hsq_ne, ← sq, hsq_sq]
  have hd : ((m : ℝ) * (1 - ξ ^ 2) ^ (m - 1) * (-(2 * ξ))) * Real.sqrt (1 - ξ ^ 2) +
      (1 - ξ ^ 2) ^ m * (-ξ / Real.sqrt (1 - ξ ^ 2)) =
      -(2 * (m : ℝ) + 1) * ξ * (1 - ξ ^ 2) ^ (m - 1) * Real.sqrt (1 - ξ ^ 2) := by
    rw [hsplit]
    calc
      ((m : ℝ) * (1 - ξ ^ 2) ^ (m - 1) * -(2 * ξ)) * Real.sqrt (1 - ξ ^ 2) +
          (1 - ξ ^ 2) ^ (m - 1) * (1 - ξ ^ 2) * (-ξ / Real.sqrt (1 - ξ ^ 2))
        = ((m : ℝ) * (1 - ξ ^ 2) ^ (m - 1) * -(2 * ξ)) * Real.sqrt (1 - ξ ^ 2) +
          (1 - ξ ^ 2) ^ (m - 1) * (-ξ) * ((1 - ξ ^ 2) / Real.sqrt (1 - ξ ^ 2)) := by ring
      _ = ((m : ℝ) * (1 - ξ ^ 2) ^ (m - 1) * -(2 * ξ)) * Real.sqrt (1 - ξ ^ 2) +
          (1 - ξ ^ 2) ^ (m - 1) * (-ξ) * Real.sqrt (1 - ξ ^ 2) := by rw [hdiv]
      _ = -(2 * (m : ℝ) + 1) * ξ * (1 - ξ ^ 2) ^ (m - 1) * Real.sqrt (1 - ξ ^ 2) := by ring
  rw [hd] at h; exact h

private lemma hasDerivAt_p2Arg (tanA : ℝ) {ξ : ℝ} (homx2_pos : 0 < 1 - ξ ^ 2) :
    HasDerivAt (fun x : ℝ => x * tanA / Real.sqrt (1 - x ^ 2))
      (tanA / ((1 - ξ ^ 2) * Real.sqrt (1 - ξ ^ 2))) ξ := by
  have hsq_ne : Real.sqrt (1 - ξ ^ 2) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr homx2_pos)
  have hsq_sq : Real.sqrt (1 - ξ ^ 2) ^ 2 = 1 - ξ ^ 2 := Real.sq_sqrt (le_of_lt homx2_pos)
  have hd_sq := (hasDerivAt_omx2_sqrt homx2_pos).2
  have hnum : HasDerivAt (fun x : ℝ => x * tanA) tanA ξ := by
    have h := (hasDerivAt_id ξ).mul_const tanA
    rw [one_mul] at h; exact h
  have h := hnum.fun_div hd_sq hsq_ne
  have hnum_eq : tanA * Real.sqrt (1 - ξ ^ 2) - ξ * tanA * (-ξ / Real.sqrt (1 - ξ ^ 2)) =
      tanA / Real.sqrt (1 - ξ ^ 2) := by
    rw [eq_div_iff hsq_ne, sub_mul, mul_assoc tanA, ← sq, hsq_sq,
      mul_assoc (ξ * tanA), div_mul_cancel₀ _ hsq_ne]
    ring
  have hd : (tanA * Real.sqrt (1 - ξ ^ 2) - ξ * tanA * (-ξ / Real.sqrt (1 - ξ ^ 2))) /
      Real.sqrt (1 - ξ ^ 2) ^ 2 = tanA / ((1 - ξ ^ 2) * Real.sqrt (1 - ξ ^ 2)) := by
    rw [hsq_sq, hnum_eq, div_div, mul_comm (Real.sqrt (1 - ξ ^ 2))]
  rw [hd] at h; exact h

/-- Exact derivative of the pairwise cap marginal `p2Marginal` on `[0, cos α)`. -/
theorem hasDerivAt_p2Marginal (m : ℕ) (hm : 1 ≤ m) {cosA ξ : ℝ}
    (hcos0 : 0 < cosA) (hcos1 : cosA < 1) (hξ0 : 0 ≤ ξ) (hξlt : ξ < cosA) :
    let tanA := Real.sqrt (1 - cosA ^ 2) / cosA
    HasDerivAt (p2Marginal m tanA) (p2MarginalDeriv m tanA cosA ξ) ξ := by
  intro tanA
  have hξ1 : ξ < 1 := lt_trans hξlt hcos1
  have homx2_pos : 0 < 1 - ξ ^ 2 := by nlinarith
  have homx2_ne : 1 - ξ ^ 2 ≠ 0 := ne_of_gt homx2_pos
  have hsq_ne : Real.sqrt (1 - ξ ^ 2) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr homx2_pos)
  have hsq_sq : Real.sqrt (1 - ξ ^ 2) ^ 2 = 1 - ξ ^ 2 := Real.sq_sqrt (le_of_lt homx2_pos)
  have htan_sq : tanA ^ 2 = (1 - cosA ^ 2) / cosA ^ 2 := by
    dsimp only [tanA]; rw [div_pow, Real.sq_sqrt (by nlinarith)]
  have hd_pref := hasDerivAt_p2Pref m hm homx2_pos
  have hd_t := hasDerivAt_p2Arg tanA homx2_pos
  have hd_I : HasDerivAt (fun x : ℝ => sphereCapI m (x * tanA / Real.sqrt (1 - x ^ 2)))
      ((-((1 - (ξ * tanA / Real.sqrt (1 - ξ ^ 2)) ^ 2) ^ m)) *
        (tanA / ((1 - ξ ^ 2) * Real.sqrt (1 - ξ ^ 2)))) ξ := by
    have hc := (sphereCapI_hasDerivAt m (ξ * tanA / Real.sqrt (1 - ξ ^ 2))).comp ξ hd_t
    exact hc
  have hprod := hd_pref.fun_mul hd_I
  have hderiv_eq := p2Marginal_deriv_alg m hm (ne_of_gt hcos0) homx2_ne hsq_ne hsq_sq htan_sq rfl
    (sphereCapI_recurrence m hm (ξ * tanA / Real.sqrt (1 - ξ ^ 2)))
  rw [hderiv_eq] at hprod
  exact hprod

lemma p2Marginal_pos (m : ℕ) {cosA ξ : ℝ}
    (hcos0 : 0 < cosA) (hcos1 : cosA < 1) (hξ0 : 0 ≤ ξ) (hξlt : ξ < cosA) :
    0 < p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA) ξ := by
  unfold p2Marginal
  have hξ1 : ξ < 1 := lt_trans hξlt hcos1
  have homx2 : 0 < 1 - ξ ^ 2 := by nlinarith
  have hsq : 0 < Real.sqrt (1 - ξ ^ 2) := Real.sqrt_pos.mpr homx2
  have htan_nn : 0 ≤ Real.sqrt (1 - cosA ^ 2) / cosA := div_nonneg (Real.sqrt_nonneg _) (le_of_lt hcos0)
  have ht_nn : 0 ≤ ξ * (Real.sqrt (1 - cosA ^ 2) / cosA) / Real.sqrt (1 - ξ ^ 2) := by positivity
  have ht_lt1 : ξ * (Real.sqrt (1 - cosA ^ 2) / cosA) / Real.sqrt (1 - ξ ^ 2) < 1 := by
    rw [div_lt_one hsq]
    have hsq_lt : (ξ * (Real.sqrt (1 - cosA ^ 2) / cosA)) ^ 2 < Real.sqrt (1 - ξ ^ 2) ^ 2 := by
      rw [mul_pow, div_pow, Real.sq_sqrt (by nlinarith), Real.sq_sqrt (le_of_lt homx2)]
      have hc2 : 0 < cosA ^ 2 := sq_pos_of_pos hcos0
      have hξ2 : ξ ^ 2 < cosA ^ 2 := by nlinarith
      rw [mul_div_assoc', div_lt_iff₀ hc2]
      nlinarith
    have hnn1 : 0 ≤ ξ * (Real.sqrt (1 - cosA ^ 2) / cosA) := mul_nonneg hξ0 htan_nn
    nlinarith [hsq]
  exact mul_pos (mul_pos (pow_pos homx2 m) hsq) (sphereCapI_pos m ht_lt1 (by linarith))

lemma p2Marginal_continuousOn (m : ℕ) {cosA : ℝ} (hcos0 : 0 < cosA) (hcos1 : cosA < 1) :
    ContinuousOn (p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA)) (Set.Icc (0 : ℝ) cosA) := by
  unfold p2Marginal
  have hc1 : ContinuousOn (fun ξ : ℝ => (1 - ξ ^ 2) ^ m * Real.sqrt (1 - ξ ^ 2)) (Set.Icc 0 cosA) :=
    (((continuous_const.sub (continuous_pow 2)).pow m).mul
      (Real.continuous_sqrt.comp (continuous_const.sub (continuous_pow 2)))).continuousOn
  have hc2 : ContinuousOn (fun ξ : ℝ =>
      sphereCapI m (ξ * (Real.sqrt (1 - cosA ^ 2) / cosA) / Real.sqrt (1 - ξ ^ 2))) (Set.Icc 0 cosA) := by
    have hbern : sphereCapI m = fun t => (1 - t) ^ (m + 1) * bernsteinSm m t := by
      ext t; exact sphereCapI_eq_bernstein m t
    rw [hbern]
    have ht_cont : ContinuousOn (fun ξ : ℝ =>
        ξ * (Real.sqrt (1 - cosA ^ 2) / cosA) / Real.sqrt (1 - ξ ^ 2)) (Set.Icc 0 cosA) := by
      refine ContinuousOn.div (continuous_id.mul continuous_const).continuousOn
        (Real.continuous_sqrt.comp (continuous_const.sub (continuous_pow 2))).continuousOn ?_
      intro ξ hξ
      have : 0 < 1 - ξ ^ 2 := by nlinarith [hξ.1, hξ.2]
      exact ne_of_gt (Real.sqrt_pos.mpr this)
    have hpoly : Continuous (fun t : ℝ => (1 - t) ^ (m + 1) * bernsteinSm m t) := by
      unfold bernsteinSm
      exact ((continuous_const.sub continuous_id).pow (m + 1)).mul
        (cont_finset_sum (Finset.range (m + 1))
          (fun j (t : ℝ) => (((Nat.factorial m : ℝ) ^ 2) /
            ((Nat.factorial (m - j) : ℝ) * (Nat.factorial (m + j + 1) : ℝ))) *
            (1 + t) ^ (m - j) * (1 - t) ^ j)
          fun j _ =>
            (continuous_const.mul ((continuous_const.add continuous_id).pow (m - j))).mul
              ((continuous_const.sub continuous_id).pow j))
    exact hpoly.comp_continuousOn ht_cont
  exact hc1.mul hc2

lemma p2MarginalDeriv_nonpos (m : ℕ) (hm : 1 ≤ m) {cosA ξ : ℝ}
    (hcos0 : 0 < cosA) (hcos1 : cosA < 1) (hξ0 : 0 ≤ ξ) (hξlt : ξ < cosA) :
    p2MarginalDeriv m (Real.sqrt (1 - cosA ^ 2) / cosA) cosA ξ ≤ 0 := by
  unfold p2MarginalDeriv
  have hξ1 : ξ < 1 := lt_trans hξlt hcos1
  have homx2 : 0 < 1 - ξ ^ 2 := by nlinarith
  have hsq : 0 < Real.sqrt (1 - ξ ^ 2) := Real.sqrt_pos.mpr homx2
  have htan_nn : 0 ≤ Real.sqrt (1 - cosA ^ 2) / cosA := div_nonneg (Real.sqrt_nonneg _) (le_of_lt hcos0)
  have h1m : 0 ≤ 1 - ξ ^ 2 / cosA ^ 2 := by
    have hc2 : 0 < cosA ^ 2 := sq_pos_of_pos hcos0
    have : ξ ^ 2 / cosA ^ 2 ≤ 1 := (div_le_one hc2).mpr (by nlinarith)
    linarith
  have ht_nn : 0 ≤ ξ * (Real.sqrt (1 - cosA ^ 2) / cosA) / Real.sqrt (1 - ξ ^ 2) := by positivity
  have ht_le1 : ξ * (Real.sqrt (1 - cosA ^ 2) / cosA) / Real.sqrt (1 - ξ ^ 2) ≤ 1 := by
    rw [div_le_one hsq]
    have hsq_le : (ξ * (Real.sqrt (1 - cosA ^ 2) / cosA)) ^ 2 ≤ Real.sqrt (1 - ξ ^ 2) ^ 2 := by
      rw [mul_pow, div_pow, Real.sq_sqrt (by nlinarith), Real.sq_sqrt (le_of_lt homx2)]
      have hc2 : 0 < cosA ^ 2 := sq_pos_of_pos hcos0
      rw [mul_div_assoc', div_le_iff₀ hc2]; nlinarith
    have hnn1 : 0 ≤ ξ * (Real.sqrt (1 - cosA ^ 2) / cosA) := mul_nonneg hξ0 htan_nn
    nlinarith [hsq]
  have hI_nn : 0 ≤ sphereCapI (m - 1) (ξ * (Real.sqrt (1 - cosA ^ 2) / cosA) / Real.sqrt (1 - ξ ^ 2)) :=
    sphereCapI_nonneg (m - 1) ht_le1 (by linarith)
  have ht1 : 0 ≤ (Real.sqrt (1 - cosA ^ 2) / cosA) * (1 - ξ ^ 2 / cosA ^ 2) ^ m := by positivity
  have ht2 : 0 ≤ 2 * (m : ℝ) * ξ * (1 - ξ ^ 2) ^ (m - 1) * Real.sqrt (1 - ξ ^ 2) *
      sphereCapI (m - 1) (ξ * (Real.sqrt (1 - cosA ^ 2) / cosA) / Real.sqrt (1 - ξ ^ 2)) := by positivity
  linarith

/-- Unconditional antitonicity of the pairwise cap marginal `p2Marginal` on `[0, cos α]`. -/
theorem antitoneOn_p2Marginal (m : ℕ) (hm : 1 ≤ m) {cosA : ℝ}
    (hcos0 : 0 < cosA) (hcos1 : cosA < 1) :
    AntitoneOn (p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA)) (Set.Icc (0 : ℝ) cosA) := by
  refine antitoneOn_of_hasDerivWithinAt_nonpos
    (f' := p2MarginalDeriv m (Real.sqrt (1 - cosA ^ 2) / cosA) cosA) (convex_Icc 0 cosA)
    (p2Marginal_continuousOn m hcos0 hcos1) ?_ ?_
  · intro x hx
    rw [interior_Icc] at hx
    exact (hasDerivAt_p2Marginal m hm hcos0 hcos1 (le_of_lt hx.1) hx.2).hasDerivWithinAt
  · intro x hx
    rw [interior_Icc] at hx
    exact p2MarginalDeriv_nonpos m hm hcos0 hcos1 (le_of_lt hx.1) hx.2

/-- Unconditional log-concave tangent integral upper bound (Prékopa–Leindler quadrature rule):
for `f` continuous on `[a, b]`, positive on `[a, b)` with `0 ≤ f b`, `log ∘ f` concave on `[a, b)`,
and `HasDerivAt f f' ((a+b)/2)`,
`∫_a^b f(x) dx ≤ f(m) · (b - a) · sinh(|λ| (b - a)/2) / (|λ| (b - a)/2)` where `λ = f'(m)/f(m)`. -/
theorem log_concave_integral_le_sinh {f : ℝ → ℝ} {a b f' : ℝ}
    (hab : a < b)
    (hcont : ContinuousOn f (Set.Icc a b))
    (hpos : ∀ x ∈ Set.Ico a b, 0 < f x)
    (hconc : ConcaveOn ℝ (Set.Ico a b) (fun x => Real.log (f x)))
    (hderiv : HasDerivAt f f' ((a + b) / 2)) :
    let m := (a + b) / 2
    let h := (b - a) / 2
    let lam := f' / f m
    ∫ x in a..b, f x ≤ f m * (b - a) * sinhOverZ (|lam| * h) := by
  intro m h lam
  have hm_mem : m ∈ Set.Ico a b := ⟨by dsimp only [m]; linarith, by dsimp only [m]; linarith⟩
  have hfm_pos : 0 < f m := hpos m hm_mem
  have hlog_deriv : HasDerivAt (fun x => Real.log (f x)) lam m := by
    have hd : HasDerivAt (fun x => Real.log (f x)) ((f m)⁻¹ * f') m :=
      (Real.hasDerivAt_log (ne_of_gt hfm_pos)).comp m hderiv
    convert hd using 1
    dsimp only [lam]; ring
  have hpt_Ico : ∀ x ∈ Set.Ico a b, f x ≤ f m * Real.exp (lam * (x - m)) := by
    intro x hx
    have hlog_le : Real.log (f x) ≤ Real.log (f m) + lam * (x - m) := by
      rcases lt_trichotomy x m with hlt | rfl | hgt
      · have hsl := hconc.le_slope_of_hasDerivAt hx hm_mem hlt hlog_deriv
        rw [slope_def_field] at hsl
        have hdm : 0 < m - x := by linarith
        rw [le_div_iff₀ hdm] at hsl
        linarith
      · ring_nf; exact le_refl _
      · have hsl := hconc.slope_le_of_hasDerivAt hm_mem hx hgt hlog_deriv
        rw [slope_def_field] at hsl
        have hdm : 0 < x - m := by linarith
        rw [div_le_iff₀ hdm] at hsl
        linarith
    have hexp := Real.exp_le_exp.mpr hlog_le
    rw [Real.exp_log (hpos x hx), Real.exp_add, Real.exp_log hfm_pos] at hexp
    exact hexp
  have hint_f : IntervalIntegrable f MeasureTheory.volume a b :=
    hcont.intervalIntegrable_of_Icc (le_of_lt hab)
  have hint_e : IntervalIntegrable (fun x => f m * Real.exp (lam * (x - m))) MeasureTheory.volume a b :=
    (continuous_const.mul (Real.continuous_exp.comp (continuous_const.mul (continuous_id.sub continuous_const)))).intervalIntegrable a b
  have hmono : ∫ x in a..b, f x ≤ ∫ x in a..b, f m * Real.exp (lam * (x - m)) :=
    intervalIntegral.integral_mono_on_of_le_Ioo (le_of_lt hab) hint_f hint_e
      (fun x hx => hpt_Ico x ⟨le_of_lt hx.1, hx.2⟩)
  have heval : ∫ x in a..b, f m * Real.exp (lam * (x - m)) = f m * (b - a) * sinhOverZ (|lam| * h) := by
    rw [intervalIntegral.integral_const_mul]
    by_cases hlam : lam = 0
    · simp only [hlam, zero_mul, Real.exp_zero, abs_zero, sinhOverZ, ↓reduceIte,
        intervalIntegral.integral_const, smul_eq_mul, mul_one]
    · have hh_pos : 0 < h := by dsimp only [h]; linarith
      have habs_pos : 0 < |lam| * h := mul_pos (abs_pos.mpr hlam) hh_pos
      have habs_ne : |lam| * h ≠ 0 := ne_of_gt habs_pos
      have hd_exp : ∀ x : ℝ, HasDerivAt (fun t => Real.exp (lam * (t - m)) / lam)
          (Real.exp (lam * (x - m))) x := by
        intro x
        have h1 : HasDerivAt (fun t : ℝ => lam * (t - m)) lam x := by
          simpa using ((hasDerivAt_id x).sub_const m).const_mul lam
        have h2 := h1.exp.div_const lam
        convert h2 using 1; field_simp [hlam]
      have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hd_exp x)
        ((Real.continuous_exp.comp (continuous_const.mul (continuous_id.sub continuous_const))).intervalIntegrable a b)
      rw [hftc]
      simp only [sinhOverZ, habs_ne, ↓reduceIte]
      have hb_m : b - m = h := by dsimp only [m, h]; ring
      have ha_m : a - m = -h := by dsimp only [m, h]; ring
      rw [hb_m, ha_m]
      have hba : b - a = 2 * h := by dsimp only [h]; ring
      rw [hba, Real.sinh_eq]
      rcases lt_or_gt_of_ne hlam with hneg | hpos_l
      · rw [abs_of_neg hneg]
        have hneg_ne : -lam * h ≠ 0 := ne_of_gt (mul_pos (neg_pos.mpr hneg) hh_pos)
        have he2 : -(-lam * h) = lam * h := by ring
        have he3 : -lam * h = lam * -h := by ring
        rw [he2, he3]
        field_simp [hlam, hneg_ne]; ring
      · rw [abs_of_pos hpos_l]
        have hpos_ne : lam * h ≠ 0 := ne_of_gt (mul_pos hpos_l hh_pos)
        have he1 : lam * -h = -(lam * h) := by ring
        rw [he1]
        field_simp [hlam, hpos_ne]
  linarith

/-! ### 6. Exact Taylor Calculus Enclosure of `p1SphereEven` & Sound Interval Evaluators -/

/-- Exact rational binomial-half series coefficient `a_j = (2j-1)!! / (2j)!!`. -/
noncomputable def halfBinomR : ℕ → ℝ
  | 0 => 1
  | j + 1 => halfBinomR j * (2 * (j : ℝ) + 1) / (2 * (j : ℝ) + 2)

lemma halfBinomR_pos : ∀ j : ℕ, 0 < halfBinomR j
  | 0 => by simp [halfBinomR]
  | j + 1 => by
    unfold halfBinomR
    exact div_pos (mul_pos (halfBinomR_pos j) (by positivity)) (by positivity)

/-- Elementary 20-line calculus proof of the two-sided enclosure of `(1 - x)^{-1/2}`
for ALL `J ≥ 1` and `x ∈ [0, 1)`:
`∑_{j<J} a_j x^j ≤ (1 - x)^{-1/2} ≤ (∑_{j<J} a_j x^j) + a_J x^J / (1 - x)`. -/
theorem inv_sqrt_one_sub_bounds (J : ℕ) (hJ : 1 ≤ J) {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x < 1) :
    (∑ j ∈ Finset.range J, halfBinomR j * x ^ j) ≤ 1 / Real.sqrt (1 - x) ∧
    1 / Real.sqrt (1 - x) ≤
      (∑ j ∈ Finset.range J, halfBinomR j * x ^ j) + halfBinomR J * x ^ J / (1 - x) := by
  let P : ℝ → ℝ := fun t => ∑ j ∈ Finset.range J, halfBinomR j * t ^ j
  let g : ℝ → ℝ := fun t => Real.sqrt (1 - t) * P t
  have hP0 : P 0 = 1 := by
    obtain ⟨J', rfl⟩ : ∃ J', J = J' + 1 := ⟨J - 1, by omega⟩
    dsimp only [P]
    rw [Finset.sum_range_succ']
    have hz : ∀ k ∈ Finset.range J', halfBinomR (k + 1) * (0 : ℝ) ^ (k + 1) = 0 := by
      intro k _; rw [zero_pow (by omega), mul_zero]
    rw [Finset.sum_eq_zero hz, zero_add, pow_zero, mul_one]; rfl
  have hg0 : g 0 = 1 := by simp [g, hP0]
  have hP_deriv : ∀ t : ℝ, HasDerivAt P
      (∑ j ∈ Finset.range J, halfBinomR j * (j : ℝ) * t ^ (j - 1)) t := by
    intro t
    have hterm : ∀ j ∈ Finset.range J,
        HasDerivAt (fun s => halfBinomR j * s ^ j) (halfBinomR j * (j : ℝ) * t ^ (j - 1)) t := by
      intro j _
      have hd := (hasDerivAt_pow j t).const_mul (halfBinomR j)
      convert hd using 1; ring
    exact HasDerivAt.fun_sum hterm
  -- Key telescoping identity: `(1 - t) P'(t) - (1/2) P(t) = -J * halfBinomR J * t^{J-1}`
  have htele_P : ∀ t : ℝ,
      (1 - t) * (∑ j ∈ Finset.range J, halfBinomR j * (j : ℝ) * t ^ (j - 1)) - (1 / 2 : ℝ) * P t =
        -(J : ℝ) * halfBinomR J * t ^ (J - 1) := by
    intro t
    have hstep : ∀ n : ℕ, 1 ≤ n →
        (1 - t) * (∑ j ∈ Finset.range n, halfBinomR j * (j : ℝ) * t ^ (j - 1)) -
          (1 / 2 : ℝ) * (∑ j ∈ Finset.range n, halfBinomR j * t ^ j) =
        -(n : ℝ) * halfBinomR n * t ^ (n - 1) := by
      intro n
      induction n with
      | zero => intro h; omega
      | succ k ih =>
        intro _
        cases k with
        | zero =>
          simp only [Nat.zero_add, Finset.sum_range_one, Nat.cast_zero, pow_zero, mul_zero,
            mul_one, Nat.sub_self, halfBinomR]
          norm_num
        | succ m =>
          have hm1 : 1 ≤ m + 1 := by omega
          rw [Finset.sum_range_succ (n := m + 1), Finset.sum_range_succ (n := m + 1), mul_add, mul_add]
          have hih := ih hm1
          have hcoeff : halfBinomR (m + 1 + 1) =
              halfBinomR (m + 1) * (2 * ((m + 1 : ℕ) : ℝ) + 1) / (2 * ((m + 1 : ℕ) : ℝ) + 2) := rfl
          have hpow : t ^ (m + 1) = t * t ^ m := by rw [pow_succ]; ring
          have hne : 2 * ((m + 1 : ℕ) : ℝ) + 2 ≠ 0 := by positivity
          rw [show m + 1 - 1 = m from by omega] at hih
          rw [show m + 1 + 1 - 1 = m + 1 from by omega, show m + 1 - 1 = m from by omega]
          rw [hcoeff]
          have hident : -((m + 1 : ℕ) : ℝ) * halfBinomR (m + 1) * t ^ m +
              (1 - t) * (halfBinomR (m + 1) * ((m + 1 : ℕ) : ℝ) * t ^ m) -
              1 / 2 * (halfBinomR (m + 1) * t ^ (m + 1)) =
              -((m + 1 + 1 : ℕ) : ℝ) * (halfBinomR (m + 1) * (2 * ((m + 1 : ℕ) : ℝ) + 1) /
                (2 * ((m + 1 : ℕ) : ℝ) + 2)) * t ^ (m + 1) := by
            rw [hpow]
            push_cast
            field_simp [hne]; ring
          linarith
    exact hstep J hJ
  have hg_deriv : ∀ t ∈ Set.Icc (0 : ℝ) x,
      HasDerivAt g (-(J : ℝ) * halfBinomR J * t ^ (J - 1) / Real.sqrt (1 - t)) t := by
    intro t ht
    have ht1 : 0 < 1 - t := by linarith [ht.2]
    have hsq_pos : 0 < Real.sqrt (1 - t) := Real.sqrt_pos.mpr ht1
    have hsq_ne : Real.sqrt (1 - t) ≠ 0 := ne_of_gt hsq_pos
    have hsq_sq : Real.sqrt (1 - t) ^ 2 = 1 - t := Real.sq_sqrt (le_of_lt ht1)
    have hd_sub : HasDerivAt (fun s : ℝ => 1 - s) (-1) t := by
      simpa using (hasDerivAt_const t (1 : ℝ)).fun_sub (hasDerivAt_id t)
    have hd_sq : HasDerivAt (fun s : ℝ => Real.sqrt (1 - s)) (-(1 / (2 * Real.sqrt (1 - t)))) t := by
      have h : HasDerivAt (fun s : ℝ => Real.sqrt (1 - s))
          (1 / (2 * Real.sqrt (1 - t)) * (-1)) t :=
        (Real.hasDerivAt_sqrt (ne_of_gt ht1)).comp t hd_sub
      convert h using 1; ring
    have hprod := hd_sq.fun_mul (hP_deriv t)
    convert hprod using 1
    have htP := htele_P t
    field_simp [hsq_ne]
    rw [hsq_sq]; linarith [htP]
  have hcont_d : ContinuousOn (fun t : ℝ => (J : ℝ) * halfBinomR J * t ^ (J - 1) / Real.sqrt (1 - t))
      (Set.Icc 0 x) := by
    refine ContinuousOn.div (continuous_const.mul (continuous_pow (J - 1))).continuousOn
      (Real.continuous_sqrt.comp (continuous_const.sub continuous_id)).continuousOn ?_
    intro t ht
    exact ne_of_gt (Real.sqrt_pos.mpr (by linarith [ht.2]))
  have hftc : ∫ t in (0 : ℝ)..x, ((J : ℝ) * halfBinomR J * t ^ (J - 1) / Real.sqrt (1 - t)) =
      1 - g x := by
    have hderiv_neg : ∀ t ∈ Set.uIcc (0 : ℝ) x,
        HasDerivAt (fun s => -g s) ((J : ℝ) * halfBinomR J * t ^ (J - 1) / Real.sqrt (1 - t)) t := by
      intro t ht
      rw [Set.uIcc_of_le hx0] at ht
      convert (hg_deriv t ht).neg using 1; ring
    have h := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv_neg
      (hcont_d.intervalIntegrable_of_Icc hx0)
    rw [h, hg0]; ring
  have hsqx : 0 < Real.sqrt (1 - x) := Real.sqrt_pos.mpr (by linarith)
  constructor
  · have hnn : 0 ≤ 1 - g x := by
      rw [← hftc]
      refine intervalIntegral.integral_nonneg hx0 fun t ht => ?_
      have hpos_t : 0 < Real.sqrt (1 - t) := Real.sqrt_pos.mpr (by linarith [ht.2])
      exact div_nonneg (mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (le_of_lt (halfBinomR_pos J)))
        (pow_nonneg ht.1 _)) (le_of_lt hpos_t)
    have hg_le1 : Real.sqrt (1 - x) * P x ≤ 1 := by dsimp only [g] at hnn; linarith
    rw [le_div_iff₀ hsqx]; linarith
  · have hub : 1 - g x ≤ halfBinomR J * x ^ J / Real.sqrt (1 - x) := by
      rw [← hftc]
      have hmono : ∫ t in (0 : ℝ)..x, ((J : ℝ) * halfBinomR J * t ^ (J - 1) / Real.sqrt (1 - t)) ≤
          ∫ t in (0 : ℝ)..x, ((J : ℝ) * halfBinomR J / Real.sqrt (1 - x)) * t ^ (J - 1) := by
        refine intervalIntegral.integral_mono_on hx0 (hcont_d.intervalIntegrable_of_Icc hx0)
          ((continuous_const.mul (continuous_pow _)).intervalIntegrable 0 x) ?_
        intro t ht
        have hsq_le : Real.sqrt (1 - x) ≤ Real.sqrt (1 - t) := Real.sqrt_le_sqrt (by linarith [ht.2])
        have hnum_nn : 0 ≤ (J : ℝ) * halfBinomR J * t ^ (J - 1) :=
          mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (le_of_lt (halfBinomR_pos J))) (pow_nonneg ht.1 _)
        have h1 : (J : ℝ) * halfBinomR J * t ^ (J - 1) / Real.sqrt (1 - t) ≤
            (J : ℝ) * halfBinomR J * t ^ (J - 1) / Real.sqrt (1 - x) :=
          div_le_div_of_nonneg_left hnum_nn hsqx hsq_le
        linarith [div_mul_eq_mul_div ((J : ℝ) * halfBinomR J) (Real.sqrt (1 - x)) (t ^ (J - 1))]
      rw [intervalIntegral.integral_const_mul, int_pow_eq,
          show J - 1 + 1 = J from by omega, zero_pow (by omega), sub_zero] at hmono
      have hJne : (J : ℝ) ≠ 0 := by exact_mod_cast (by omega : J ≠ 0)
      have heq : ((J : ℝ) * halfBinomR J / Real.sqrt (1 - x)) * (x ^ J / (((J - 1 : ℕ) : ℝ) + 1)) =
          halfBinomR J * x ^ J / Real.sqrt (1 - x) := by
        have hJcast : ((J - 1 : ℕ) : ℝ) + 1 = (J : ℝ) := by
          have : (J - 1) + 1 = J := by omega
          exact_mod_cast this
        rw [hJcast]; field_simp [hJne, ne_of_gt hsqx]
      linarith
    -- Divide `1 - √(1-x) P x ≤ halfBinomR J * x^J / √(1-x)` by `√(1-x)`
    have hdiv := div_le_div_of_nonneg_right hub (le_of_lt hsqx)
    have hL : (1 - g x) / Real.sqrt (1 - x) = 1 / Real.sqrt (1 - x) - P x := by
      dsimp only [g]; field_simp [ne_of_gt hsqx]
    have hR : halfBinomR J * x ^ J / Real.sqrt (1 - x) / Real.sqrt (1 - x) =
        halfBinomR J * x ^ J / (1 - x) := by
      rw [div_div, ← sq, Real.sq_sqrt (by linarith)]
    rw [hL, hR] at hdiv
    linarith

/-- Two-sided calculus enclosure of the spherical cap integral `p1SphereEven d c`. -/
theorem p1SphereEven_series_bounds (d J : ℕ) (hd : 1 ≤ d) (hJ : 1 ≤ J)
    {c : ℝ} (hc0 : 0 < c) (hc1 : c < 1) :
    let s2 := 1 - c ^ 2
    let s := Real.sqrt s2
    let normP1 := (doubleFactEven (d - 1) : ℝ) / ((doubleFactOdd (d - 1) : ℝ) * Real.pi)
    let S := ∑ j ∈ Finset.range J, (halfBinomR j / (2 * (j : ℝ) + (2 * (d : ℝ) - 1))) * s2 ^ j
    normP1 * (s2 ^ (d - 1) * s) * S ≤ p1SphereEven d c ∧
    p1SphereEven d c ≤
      normP1 * (s2 ^ (d - 1) * s) *
        (S + (halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1))) * s2 ^ J / c ^ 2) := by
  intro s2 s normP1 S
  have hs2_pos : 0 < s2 := by dsimp only [s2]; nlinarith
  have hs_pos : 0 < s := Real.sqrt_pos.mpr hs2_pos
  have hs_sq : s ^ 2 = s2 := Real.sq_sqrt (le_of_lt hs2_pos)
  have hnorm_nn : 0 ≤ normP1 := by
    dsimp only [normP1]; have := Real.pi_pos; positivity
  unfold p1SphereEven
  simp only [hc1, ↓reduceIte]
  -- Pointwise bounds on `u^{2d-2} / √(1 - u^2)` on `[0, s]`
  have hint_orig : IntervalIntegrable (fun u : ℝ => u ^ (2 * d - 2) / Real.sqrt (1 - u ^ 2))
      MeasureTheory.volume 0 s := by
    refine ContinuousOn.intervalIntegrable_of_Icc (le_of_lt hs_pos) ?_
    refine ContinuousOn.div (continuous_pow (2 * d - 2)).continuousOn
      (Real.continuous_sqrt.comp (continuous_const.sub (continuous_pow 2))).continuousOn ?_
    intro u hu
    have hu2 : u ^ 2 ≤ s2 := by rw [← hs_sq]; exact pow_le_pow_left₀ hu.1 hu.2 2
    have h1mu2 : 0 < 1 - u ^ 2 := by dsimp only [s2] at hu2; nlinarith
    exact ne_of_gt (Real.sqrt_pos.mpr h1mu2)
  have hcont_lo : Continuous (fun u : ℝ => ∑ j ∈ Finset.range J, halfBinomR j * u ^ (2 * j + (2 * d - 2))) :=
    cont_finset_sum _ _ fun _ _ => continuous_const.mul (continuous_pow _)
  have hcont_tail : Continuous (fun u : ℝ => (halfBinomR J / c ^ 2) * u ^ (2 * J + (2 * d - 2))) :=
    continuous_const.mul (continuous_pow _)
  have hint_lo : IntervalIntegrable
      (fun u : ℝ => ∑ j ∈ Finset.range J, halfBinomR j * u ^ (2 * j + (2 * d - 2)))
      MeasureTheory.volume 0 s :=
    hcont_lo.intervalIntegrable 0 s
  have hint_hi : IntervalIntegrable
      (fun u : ℝ => (∑ j ∈ Finset.range J, halfBinomR j * u ^ (2 * j + (2 * d - 2))) +
        (halfBinomR J / c ^ 2) * u ^ (2 * J + (2 * d - 2)))
      MeasureTheory.volume 0 s :=
    (hcont_lo.add hcont_tail).intervalIntegrable 0 s
  have hlo_int : ∫ u in (0 : ℝ)..s,
      (∑ j ∈ Finset.range J, halfBinomR j * u ^ (2 * j + (2 * d - 2))) =
      (s2 ^ (d - 1) * s) * S := by
    rw [int_finset_sum (Finset.range J) (fun j (u : ℝ) => halfBinomR j * u ^ (2 * j + (2 * d - 2)))
        0 s fun j _ => continuous_const.mul (continuous_pow _)]
    dsimp only [S]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [intervalIntegral.integral_const_mul, int_pow_eq, zero_pow (by omega), sub_zero]
    have hexp : s ^ (2 * j + (2 * d - 2) + 1) = (s2 ^ (d - 1) * s) * s2 ^ j := by
      rw [show 2 * j + (2 * d - 2) + 1 = 2 * (d - 1) + 2 * j + 1 from by omega,
          pow_succ, pow_add, pow_mul, pow_mul, hs_sq]; ring
    have hden : ((2 * j + (2 * d - 2) : ℕ) : ℝ) + 1 = 2 * (j : ℝ) + (2 * (d : ℝ) - 1) := by
      have hsub : ((2 * d - 2 : ℕ) : ℝ) = 2 * (d : ℝ) - 2 := by
        have h2 : 2 ≤ 2 * d := by omega
        rw [Nat.cast_sub h2]; push_cast; ring
      push_cast [hsub]; ring
    rw [hexp, hden]; ring
  have htail_int : ∫ u in (0 : ℝ)..s, ((halfBinomR J / c ^ 2) * u ^ (2 * J + (2 * d - 2))) =
      (s2 ^ (d - 1) * s) * ((halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1))) * s2 ^ J / c ^ 2) := by
    rw [intervalIntegral.integral_const_mul, int_pow_eq, zero_pow (by omega), sub_zero]
    have hexp : s ^ (2 * J + (2 * d - 2) + 1) = (s2 ^ (d - 1) * s) * s2 ^ J := by
      rw [show 2 * J + (2 * d - 2) + 1 = 2 * (d - 1) + 2 * J + 1 from by omega,
          pow_succ, pow_add, pow_mul, pow_mul, hs_sq]; ring
    have hden : ((2 * J + (2 * d - 2) : ℕ) : ℝ) + 1 = 2 * (J : ℝ) + (2 * (d : ℝ) - 1) := by
      have hsub : ((2 * d - 2 : ℕ) : ℝ) = 2 * (d : ℝ) - 2 := by
        rw [Nat.cast_sub (by omega : 2 ≤ 2 * d)]; push_cast; ring
      push_cast [hsub]; ring
    rw [hexp, hden]; ring
  have hpt_lo : ∀ u ∈ Set.Icc (0 : ℝ) s,
      (∑ j ∈ Finset.range J, halfBinomR j * u ^ (2 * j + (2 * d - 2))) ≤
        u ^ (2 * d - 2) / Real.sqrt (1 - u ^ 2) := by
    intro u hu
    have hu2_le : u ^ 2 ≤ s2 := by rw [← hs_sq]; exact pow_le_pow_left₀ hu.1 hu.2 2
    have hu2_lt1 : u ^ 2 < 1 := by dsimp only [s2] at hu2_le; nlinarith
    have hb := (inv_sqrt_one_sub_bounds J hJ (sq_nonneg u) hu2_lt1).1
    have hmul := mul_le_mul_of_nonneg_right hb (pow_nonneg hu.1 (2 * d - 2))
    rw [Finset.sum_mul, one_div_mul_eq_div] at hmul
    convert hmul using 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [pow_add, pow_mul]; ring
  have hpt_hi : ∀ u ∈ Set.Icc (0 : ℝ) s,
      u ^ (2 * d - 2) / Real.sqrt (1 - u ^ 2) ≤
      (∑ j ∈ Finset.range J, halfBinomR j * u ^ (2 * j + (2 * d - 2))) +
        (halfBinomR J / c ^ 2) * u ^ (2 * J + (2 * d - 2)) := by
    intro u hu
    have hu2_le : u ^ 2 ≤ s2 := by rw [← hs_sq]; exact pow_le_pow_left₀ hu.1 hu.2 2
    have hu2_lt1 : u ^ 2 < 1 := by dsimp only [s2] at hu2_le; nlinarith
    have hc2_le : c ^ 2 ≤ 1 - u ^ 2 := by dsimp only [s2] at hu2_le; linarith
    have hb := (inv_sqrt_one_sub_bounds J hJ (sq_nonneg u) hu2_lt1).2
    have hrem_le : halfBinomR J * (u ^ 2) ^ J / (1 - u ^ 2) ≤ halfBinomR J * (u ^ 2) ^ J / c ^ 2 :=
      div_le_div_of_nonneg_left (mul_nonneg (le_of_lt (halfBinomR_pos J)) (pow_nonneg (sq_nonneg u) J))
        (sq_pos_of_pos hc0) hc2_le
    have htot_u : 1 / Real.sqrt (1 - u ^ 2) ≤
        (∑ j ∈ Finset.range J, halfBinomR j * (u ^ 2) ^ j) + halfBinomR J * (u ^ 2) ^ J / c ^ 2 := by
      linarith
    have hmul := mul_le_mul_of_nonneg_right htot_u (pow_nonneg hu.1 (2 * d - 2))
    rw [one_div_mul_eq_div, add_mul, Finset.sum_mul] at hmul
    refine le_trans hmul (le_of_eq ?_)
    congr 1
    · refine Finset.sum_congr rfl fun j _ => ?_; rw [pow_add, pow_mul]; ring
    · rw [pow_add, pow_mul]; ring
  have h_le1 := intervalIntegral.integral_mono_on (le_of_lt hs_pos) hint_lo hint_orig hpt_lo
  have h_le2 := intervalIntegral.integral_mono_on (le_of_lt hs_pos) hint_orig hint_hi hpt_hi
  rw [hlo_int] at h_le1
  rw [intervalIntegral.integral_add hint_lo (hcont_tail.intervalIntegrable 0 s), hlo_int, htail_int] at h_le2
  have hmul1 := mul_le_mul_of_nonneg_left h_le1 hnorm_nn
  have hmul2 := mul_le_mul_of_nonneg_left h_le2 hnorm_nn
  constructor
  · linarith
  · linarith

/-! ### 7. Sound Executable Interval Evaluators for Volume, `p_1`, `p_2`, Dawson–Sankoff & CDF -/

/-- Exact rational numerator/denominator pairs for `halfBinomR j` (`j = 0..J`) via recurrence. -/
def halfBinomFracList (J : ℕ) : List (ℕ × ℕ) :=
  let rec go : ℕ → ℕ → ℕ → ℕ → List (ℕ × ℕ)
    | 0, _, num, den => [(num, den)]
    | rem + 1, j, num, den =>
      let num' := num * (2 * j + 1)
      let den' := den * (2 * j + 2)
      let g := Nat.gcd num' den'
      (num, den) :: go rem (j + 1) (num' / g) (den' / g)
  go J 0 1 1

lemma halfBinomFracList_spec (J : ℕ) :
    ∀ k ≤ J,
      let p := (halfBinomFracList J).getD k (0, 1)
      0 < p.2 ∧ (p.1 : ℝ) / (p.2 : ℝ) = halfBinomR k := by
  have hgo : ∀ (rem j num den : ℕ), 0 < den → (num : ℝ) / (den : ℝ) = halfBinomR j →
      ∀ offset ≤ rem,
        let p := (halfBinomFracList.go rem j num den).getD offset (0, 1)
        0 < p.2 ∧ (p.1 : ℝ) / (p.2 : ℝ) = halfBinomR (j + offset) := by
    intro rem
    induction rem with
    | zero =>
      intro j num den hden hval offset hoff
      have h0 : offset = 0 := by omega
      subst h0
      simpa [halfBinomFracList.go] using ⟨hden, hval⟩
    | succ r ih =>
      intro j num den hden hval offset hoff
      cases offset with
      | zero =>
        simpa [halfBinomFracList.go] using ⟨hden, hval⟩
      | succ o =>
        set num' := num * (2 * j + 1)
        set den' := den * (2 * j + 2)
        set g := Nat.gcd num' den'
        have hden'_pos : 0 < den' := Nat.mul_pos hden (by omega)
        have hg_pos : 0 < g := Nat.gcd_pos_of_pos_right num' hden'_pos
        have hg_dvd_n : g ∣ num' := Nat.gcd_dvd_left num' den'
        have hg_dvd_d : g ∣ den' := Nat.gcd_dvd_right num' den'
        have hd_pos : 0 < den' / g := Nat.div_pos (Nat.le_of_dvd hden'_pos hg_dvd_d) hg_pos
        have hval' : ((num' / g : ℕ) : ℝ) / ((den' / g : ℕ) : ℝ) = halfBinomR (j + 1) := by
          have hgR : (g : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hg_pos
          have hn_eq : ((num' / g : ℕ) : ℝ) * (g : ℝ) = (num' : ℝ) := by
            exact_mod_cast Nat.div_mul_cancel hg_dvd_n
          have hd_eq : ((den' / g : ℕ) : ℝ) * (g : ℝ) = (den' : ℝ) := by
            exact_mod_cast Nat.div_mul_cancel hg_dvd_d
          have hrat : ((num' / g : ℕ) : ℝ) / ((den' / g : ℕ) : ℝ) = (num' : ℝ) / (den' : ℝ) := by
            rw [← hn_eq, ← hd_eq, mul_div_mul_right _ _ hgR]
          rw [hrat]
          dsimp only [num', den', halfBinomR]
          rw [← hval]
          have hdenR : (den : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hden
          push_cast; field_simp [hdenR]
        have hih := ih (j + 1) (num' / g) (den' / g) hd_pos hval' o (by omega)
        rw [show j + 1 + o = j + (o + 1) from by omega] at hih
        simpa [halfBinomFracList.go] using hih
  intro k hk
  simpa [halfBinomFracList] using hgo J 0 1 1 (by omega) (by simp [halfBinomR]) k hk

/-- Outward-rounded 128-bit ball volume `κ_{2d} · t^d = (π t)^d / d!`. -/
def Iv.volBallEven (d : ℕ) (factD : ℤ) (piIv tIv : Iv) : Iv :=
  Iv.divIntPos (Iv.powNonneg (Iv.mulNonneg piIv tIv) d) factD

lemma iv_volBallEven_sound (d : ℕ) {t : ℝ} {piIv tIv : Iv}
    (hpi0 : 0 ≤ piIv.1) (ht0 : 0 ≤ tIv.1)
    (hpi : Iv.Contains Real.pi piIv) (ht : Iv.Contains t tIv) :
    Iv.Contains (unitBallVolEven d * t ^ d) (Iv.volBallEven d (Nat.factorial d : ℤ) piIv tIv) := by
  have heq : unitBallVolEven d * t ^ d = (Real.pi * t) ^ d / ((Nat.factorial d : ℤ) : ℝ) := by
    unfold unitBallVolEven; rw [mul_pow, div_mul_eq_mul_div]; push_cast; rfl
  rw [heq]
  have hpt := iv_mul_nonneg_sound hpi0 ht0 hpi ht
  have hpt_lo := iv_mul_nonneg_lo_nonneg hpi0 ht0
  have hpow := iv_pow_nonneg_sound hpt_lo hpt d
  exact iv_div_int_pos_sound (Nat.factorial d : ℤ) (by exact_mod_cast Nat.factorial_pos d) hpow

/-- Outward-rounded 128-bit antiderivative `κ_{2d} · t^{d+1} / (d + 1)`. -/
def Iv.volIntSubEven (d : ℕ) (factD : ℤ) (piIv tIv : Iv) : Iv :=
  Iv.divIntPos (Iv.mulNonneg (Iv.volBallEven d factD piIv tIv) tIv) ((d + 1 : ℕ) : ℤ)

lemma iv_volIntSubEven_sound (d : ℕ) {t : ℝ} {piIv tIv : Iv}
    (hpi0 : 0 ≤ piIv.1) (ht0 : 0 ≤ tIv.1)
    (hpi : Iv.Contains Real.pi piIv) (ht : Iv.Contains t tIv) :
    Iv.Contains (unitBallVolEven d * t ^ (d + 1) / ((d + 1 : ℕ) : ℝ))
      (Iv.volIntSubEven d (Nat.factorial d : ℤ) piIv tIv) := by
  have hvol := iv_volBallEven_sound d hpi0 ht0 hpi ht
  have hvol_lo : 0 ≤ (Iv.volBallEven d (Nat.factorial d : ℤ) piIv tIv).1 :=
    zFloorDiv_nonneg (iv_pow_nonneg_lo_nonneg (iv_mul_nonneg_lo_nonneg hpi0 ht0) d)
      (by exact_mod_cast Nat.factorial_pos d)
  have hmul := iv_mul_nonneg_sound hvol_lo ht0 hvol ht
  have hdiv := iv_div_int_pos_sound ((d + 1 : ℕ) : ℤ) (by omega) hmul
  have heq : unitBallVolEven d * t ^ (d + 1) / ((d + 1 : ℕ) : ℝ) =
      (unitBallVolEven d * t ^ d * t) / (((d + 1 : ℕ) : ℤ) : ℝ) := by
    rw [pow_succ]; push_cast; ring
  rw [heq]; exact hdiv

/-- Precomputed 128-bit `p_1` Taylor coefficients `(coeffsRev, tailCoef)` for dimension `2d` and order `J`. -/
def ivP1Coeffs (d J : ℕ) : List Iv × Iv :=
  let fracs := halfBinomFracList J
  let cAt := fun j =>
    let p := fracs.getD j (0, 1)
    Iv.ofRat (p.1 : ℤ) ((p.2 * (2 * j + (2 * d - 1)) : ℕ) : ℤ)
  ((List.range J).reverse.map cAt, cAt J)

/-- Sound 128-bit enclosure of `p1SphereEven d c` for `c > 0` (`c ≥ 1` returns `(0, 0)`). -/
def Iv.p1SphereEven (d : ℕ) (normP1Iv : Iv) (p1CoeffsRev : List Iv) (p1TailCoef : Iv) (cIv : Iv) : Iv :=
  if cIv.1 ≥ IV_SCALE then (0, 0)
  else
    forceIv (max 0 cIv.1, min IV_SCALE cIv.2) fun cClamped =>
    forceIv (Iv.mulNonneg cClamped cClamped) fun c2 =>
    forceIv (Iv.clampNonneg (Iv.sub (Iv.ofInt 1) c2)) fun s2 =>
    if s2.2 ≤ 0 then (0, 0)
    else
      forceIv (Iv.sqrtNonneg s2) fun s =>
      forceIv (Iv.mulNonneg (Iv.powNonneg s2 (d - 1)) s) fun sNm1 =>
      forceInt (Iv.divPos p1TailCoef c2).2 fun tailHi =>
      forceIv (ivHornerFold s2 p1CoeffsRev (0, tailHi)) fun acc =>
      Iv.mulNonneg normP1Iv (Iv.mulNonneg sNm1 acc)

theorem iv_p1SphereEven_sound (d J : ℕ) (hd : 1 ≤ d) (hJ : 1 ≤ J)
    {c : ℝ} {normP1Iv cIv : Iv}
    (hnorm0 : 0 ≤ normP1Iv.1)
    (hnorm : Iv.Contains ((doubleFactEven (d - 1) : ℝ) / ((doubleFactOdd (d - 1) : ℝ) * Real.pi)) normP1Iv)
    (hc0 : 0 < c) (hc : Iv.Contains c cIv)
    (hc2_pos : cIv.1 < IV_SCALE →
      0 < (Iv.mulNonneg (max 0 cIv.1, min IV_SCALE cIv.2) (max 0 cIv.1, min IV_SCALE cIv.2)).1) :
    Iv.Contains (p1SphereEven d c)
      (Iv.p1SphereEven d normP1Iv (ivP1Coeffs d J).1 (ivP1Coeffs d J).2 cIv) := by
  have hs := ivScaleR_pos
  unfold Iv.p1SphereEven
  simp only [forceIv_eq, forceInt_eq]
  by_cases hcge : cIv.1 ≥ IV_SCALE
  · simp only [hcge, ↓reduceIte]
    have hc1 : 1 ≤ c := by
      have h1 : (1 : ℝ) ≤ (cIv.1 : ℝ) / ivScaleR := by
        rw [le_div_iff₀ hs, one_mul, ← ivScale_cast]; exact_mod_cast hcge
      exact le_trans h1 hc.1
    have hnot : ¬(c < 1) := not_lt.mpr hc1
    simp only [p1SphereEven, hnot, ↓reduceIte]
    constructor <;> simp only [Int.cast_zero, zero_div, le_refl]
  simp only [hcge, ↓reduceIte]
  push Not at hcge
  set cCl := (max 0 cIv.1, min IV_SCALE cIv.2)
  set c2 := Iv.mulNonneg cCl cCl
  set s2 := Iv.clampNonneg (Iv.sub (Iv.ofInt 1) c2)
  by_cases hs2le : s2.2 ≤ 0
  · simp only [hs2le, ↓reduceIte]
    have hc1 : 1 ≤ c := by
      by_contra hlt; push Not at hlt
      have hcCl_iv : Iv.Contains c cCl := by
        constructor
        · dsimp only [cCl]
          rcases max_cases (0 : ℤ) cIv.1 with ⟨h, _⟩ | ⟨h, _⟩
          · rw [h]; simp; exact le_of_lt hc0
          · rw [h]; exact hc.1
        · dsimp only [cCl]
          rcases min_cases IV_SCALE cIv.2 with ⟨h, _⟩ | ⟨h, _⟩
          · rw [h]; rw [ivScale_cast, div_self (ne_of_gt hs)]; exact le_of_lt hlt
          · rw [h]; exact hc.2
      have hcCl_lo : 0 ≤ cCl.1 := le_max_left _ _
      have hc2_iv : Iv.Contains (c ^ 2) c2 := by
        rw [sq]; exact iv_mul_nonneg_sound hcCl_lo hcCl_lo hcCl_iv hcCl_iv
      have hs2_iv := iv_clampNonneg_sound (by nlinarith : 0 ≤ 1 - c ^ 2)
        (iv_sub_sound (by simpa using iv_ofInt_sound 1) hc2_iv)
      have hs2_pos : 0 < 1 - c ^ 2 := by nlinarith
      have : (0 : ℝ) < (s2.2 : ℝ) / ivScaleR := lt_of_lt_of_le hs2_pos hs2_iv.2
      have h2_pos : 0 < s2.2 := by exact_mod_cast (div_pos_iff_of_pos_right hs).mp this
      omega
    have hnot : ¬(c < 1) := not_lt.mpr hc1
    simp only [p1SphereEven, hnot, ↓reduceIte]
    constructor <;> simp only [Int.cast_zero, zero_div, le_refl]
  simp only [hs2le, ↓reduceIte]
  push Not at hs2le
  have hmain_goal : Iv.Contains (p1SphereEven d c)
      (Iv.mulNonneg normP1Iv (Iv.mulNonneg (Iv.mulNonneg (Iv.powNonneg s2 (d - 1)) (Iv.sqrtNonneg s2))
        (ivHornerFold s2 (ivP1Coeffs d J).1 (0, (Iv.divPos (ivP1Coeffs d J).2 c2).2)))) := by
    set s := Iv.sqrtNonneg s2
    set sNm1 := Iv.mulNonneg (Iv.powNonneg s2 (d - 1)) s
    set tailHi := (Iv.divPos (ivP1Coeffs d J).2 c2).2
    set acc := ivHornerFold s2 (ivP1Coeffs d J).1 (0, tailHi)
    have hc2p : 0 < c2.1 := hc2_pos hcge
    have hs2_lo : 0 ≤ s2.1 := le_max_left _ _
    have hs_lo : 0 ≤ s.1 := iv_sqrt_nonneg_lo_nonneg s2
    have hsNm1_lo : 0 ≤ sNm1.1 := iv_mul_nonneg_lo_nonneg (iv_pow_nonneg_lo_nonneg hs2_lo _) hs_lo
    by_cases hc1 : c < 1
    · -- Main case `0 < c < 1`: use `p1SphereEven_series_bounds`!
      have hcCl_iv : Iv.Contains c cCl := by
        constructor
        · dsimp only [cCl]
          rcases max_cases (0 : ℤ) cIv.1 with ⟨h, _⟩ | ⟨h, _⟩
          · rw [h]; simp; exact le_of_lt hc0
          · rw [h]; exact hc.1
        · dsimp only [cCl]
          rcases min_cases IV_SCALE cIv.2 with ⟨h, _⟩ | ⟨h, _⟩
          · rw [h]; rw [ivScale_cast, div_self (ne_of_gt hs)]; exact le_of_lt hc1
          · rw [h]; exact hc.2
      have hcCl_lo : 0 ≤ cCl.1 := le_max_left _ _
      have hc2_iv : Iv.Contains (c ^ 2) c2 := by
        rw [sq]; exact iv_mul_nonneg_sound hcCl_lo hcCl_lo hcCl_iv hcCl_iv
      have hs2_iv : Iv.Contains (1 - c ^ 2) s2 :=
        iv_clampNonneg_sound (by nlinarith) (iv_sub_sound (by simpa using iv_ofInt_sound 1) hc2_iv)
      have hs_iv : Iv.Contains (Real.sqrt (1 - c ^ 2)) s := iv_sqrt_nonneg_sound hs2_lo hs2_iv
      have hsNm1_iv : Iv.Contains ((1 - c ^ 2) ^ (d - 1) * Real.sqrt (1 - c ^ 2)) sNm1 :=
        iv_mul_nonneg_sound (iv_pow_nonneg_lo_nonneg hs2_lo _) hs_lo
          (iv_pow_nonneg_sound hs2_lo hs2_iv (d - 1)) hs_iv
      have hbounds := p1SphereEven_series_bounds d J hd hJ hc0 hc1
      -- Build exact remainder ratio `rem` so `p1 = normP1 * sNm1 * (S + rem * s2^J)`
      set normR := (doubleFactEven (d - 1) : ℝ) / ((doubleFactOdd (d - 1) : ℝ) * Real.pi)
      set sNm1R := (1 - c ^ 2) ^ (d - 1) * Real.sqrt (1 - c ^ 2)
      set SR := ∑ j ∈ Finset.range J, (halfBinomR j / (2 * (j : ℝ) + (2 * (d : ℝ) - 1))) * (1 - c ^ 2) ^ j
      have hnormR_pos : 0 < normR := by
        dsimp only [normR]
        have hde : 0 < doubleFactEven (d - 1) := by
          unfold doubleFactEven; exact Finset.prod_pos fun i hi => by
            have := (Finset.mem_Icc.mp hi).1; omega
        have hdo : 0 < doubleFactOdd (d - 1) := by
          unfold doubleFactOdd; exact Finset.prod_pos fun i hi => by
            have := (Finset.mem_Icc.mp hi).1; omega
        have hpi := Real.pi_pos
        positivity
      have hs2R_pos : 0 < 1 - c ^ 2 := by nlinarith
      have hsNm1R_pos : 0 < sNm1R := mul_pos (pow_pos hs2R_pos _) (Real.sqrt_pos.mpr hs2R_pos)
      set remR := (p1SphereEven d c / (normR * sNm1R) - SR) / (1 - c ^ 2) ^ J
      have hp1_eq : p1SphereEven d c = normR * (sNm1R * (SR + remR * (1 - c ^ 2) ^ J)) := by
        have hne1 : normR * sNm1R ≠ 0 := ne_of_gt (mul_pos hnormR_pos hsNm1R_pos)
        have hne2 : (1 - c ^ 2) ^ J ≠ 0 := pow_ne_zero J (ne_of_gt hs2R_pos)
        dsimp only [remR]
        rw [div_mul_cancel₀ _ hne2]
        field_simp [hne1]
        ring
      have htail_spec := halfBinomFracList_spec J J (le_refl J)
      have htail_coef_iv : Iv.Contains (halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1)))
          (ivP1Coeffs d J).2 := by
        dsimp only [ivP1Coeffs]
        set p := (halfBinomFracList J).getD J (0, 1)
        have hden_pos : (0 : ℤ) < ((p.2 * (2 * J + (2 * d - 1)) : ℕ) : ℤ) := by
          have : 0 < p.2 := htail_spec.1
          exact_mod_cast Nat.mul_pos this (by omega)
        have hrat := iv_ofRat_sound (p.1 : ℤ) ((p.2 * (2 * J + (2 * d - 1)) : ℕ) : ℤ) hden_pos
        have heq : ((p.1 : ℤ) : ℝ) / (((p.2 * (2 * J + (2 * d - 1)) : ℕ) : ℤ) : ℝ) =
            halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1)) := by
          have hsub : ((2 * d - 1 : ℕ) : ℝ) = 2 * (d : ℝ) - 1 := by
            rw [Nat.cast_sub (by omega : 1 ≤ 2 * d)]; push_cast; ring
          rw [← htail_spec.2]
          push_cast [hsub]; rw [div_div]
        rw [heq] at hrat; exact hrat
      have htail_div_iv : Iv.Contains (halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1)) / c ^ 2)
          (Iv.divPos (ivP1Coeffs d J).2 c2) :=
        iv_div_pos_sound hc2p htail_coef_iv hc2_iv
      have hrem_iv : Iv.Contains remR (0, tailHi) := by
        have hns_pos : 0 < normR * sNm1R := mul_pos hnormR_pos hsNm1R_pos
        have hlo_div : SR ≤ p1SphereEven d c / (normR * sNm1R) := by
          rw [le_div_iff₀ hns_pos]; linarith [hbounds.1]
        have hhi_div : p1SphereEven d c / (normR * sNm1R) ≤
            SR + (halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1))) * (1 - c ^ 2) ^ J / c ^ 2 := by
          rw [div_le_iff₀ hns_pos]; linarith [hbounds.2]
        constructor
        · simp only [Int.cast_zero, zero_div]
          exact div_nonneg (by linarith) (pow_nonneg (le_of_lt hs2R_pos) J)
        · have hle : remR ≤ halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1)) / c ^ 2 := by
            dsimp only [remR]
            rw [div_le_iff₀ (pow_pos hs2R_pos J)]
            linarith [div_mul_eq_mul_div (halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1))) (c ^ 2) ((1 - c ^ 2) ^ J)]
          exact le_trans hle htail_div_iv.2
      have hhorner := iv_hornerFold_sound (1 - c ^ 2) s2 hs2_lo hs2_iv
        (fun j => halfBinomR j / (2 * (j : ℝ) + (2 * (d : ℝ) - 1)))
        (fun j => let p := (halfBinomFracList J).getD j (0, 1);
                  Iv.ofRat (p.1 : ℤ) ((p.2 * (2 * j + (2 * d - 1)) : ℕ) : ℤ))
        J remR (0, tailHi)
        (fun j hj => by
          have hsp := halfBinomFracList_spec J j (le_of_lt hj)
          exact iv_ofRat_lo_nonneg (Int.natCast_nonneg _) (by exact_mod_cast Nat.mul_pos hsp.1 (by omega)))
        (fun j hj => by
          have hsp := halfBinomFracList_spec J j (le_of_lt hj)
          set p := (halfBinomFracList J).getD j (0, 1)
          have hden_pos : (0 : ℤ) < ((p.2 * (2 * j + (2 * d - 1)) : ℕ) : ℤ) := by
            exact_mod_cast Nat.mul_pos hsp.1 (by omega)
          have hrat := iv_ofRat_sound (p.1 : ℤ) ((p.2 * (2 * j + (2 * d - 1)) : ℕ) : ℤ) hden_pos
          have heq : ((p.1 : ℤ) : ℝ) / (((p.2 * (2 * j + (2 * d - 1)) : ℕ) : ℤ) : ℝ) =
              halfBinomR j / (2 * (j : ℝ) + (2 * (d : ℝ) - 1)) := by
            have hsub : ((2 * d - 1 : ℕ) : ℝ) = 2 * (d : ℝ) - 1 := by
              rw [Nat.cast_sub (by omega : 1 ≤ 2 * d)]; push_cast; ring
            rw [← hsp.2]; push_cast [hsub]; rw [div_div]
          rw [heq] at hrat; exact hrat)
        (le_refl 0) hrem_iv
      rw [hp1_eq]
      exact iv_mul_nonneg_sound hnorm0 (iv_mul_nonneg_lo_nonneg hsNm1_lo hhorner.1) hnorm
        (iv_mul_nonneg_sound hsNm1_lo hhorner.1 hsNm1_iv hhorner.2)
    · -- Straddling case `1 ≤ c` (while `cIv.1 < IV_SCALE`): `p1SphereEven d c = 0`, and `s2.1 = 0`, so `res.1 = 0 ≤ 0 ≤ res.2`!
      simp only [p1SphereEven, hc1, ↓reduceIte]
      have hcIv2_ge : IV_SCALE ≤ cIv.2 := by
        have h1 : (1 : ℝ) ≤ (cIv.2 : ℝ) / ivScaleR := le_trans (not_lt.mp hc1) hc.2
        have h2 : ivScaleR ≤ (cIv.2 : ℝ) := by rwa [le_div_iff₀ hs, one_mul] at h1
        rw [← ivScale_cast] at h2; exact_mod_cast h2
      have hcCl2 : cCl.2 = IV_SCALE := min_eq_left hcIv2_ge
      have hc2_hi : c2.2 = IV_SCALE := by
        dsimp only [c2, Iv.mulNonneg]; rw [hcCl2]
        unfold zCeilDiv
        have hpos := ivScale_pos
        have : -(IV_SCALE * IV_SCALE) / IV_SCALE = -IV_SCALE := by
          rw [show -(IV_SCALE * IV_SCALE) = (-IV_SCALE) * IV_SCALE by ring]
          exact Int.mul_ediv_cancel (-IV_SCALE) (ne_of_gt hpos)
        rw [this, neg_neg]
      have hs2_lo0 : s2.1 = 0 := by
        dsimp only [s2, Iv.clampNonneg, Iv.sub, Iv.ofInt]
        rw [one_mul, hc2_hi, sub_self, max_self]
      have hs_lo0 : s.1 = 0 := by
        dsimp only [s, Iv.sqrtNonneg]; simp only [forceNat_eq]; rw [hs2_lo0]; simp
      have hsNm1_lo0 : sNm1.1 = 0 := by
        dsimp only [sNm1, Iv.mulNonneg]; rw [hs_lo0, mul_zero]; simp [zFloorDiv]
      have hres_lo0 : (Iv.mulNonneg normP1Iv (Iv.mulNonneg sNm1 acc)).1 = 0 := by
        dsimp only [Iv.mulNonneg]; rw [hsNm1_lo0, zero_mul]
        simp [zFloorDiv]
      have hnorm_hi : 0 ≤ normP1Iv.2 := le_trans hnorm0 (iv_le_of_contains hnorm)
      have hs2_hi : 0 ≤ s2.2 := le_max_left _ _
      have hsNm1_hi : 0 ≤ sNm1.2 :=
        iv_mul_nonneg_hi_nonneg (iv_pow_nonneg_hi_nonneg hs2_hi _) (iv_sqrt_nonneg_hi_nonneg s2)
      have htail_coef_hi : 0 ≤ (ivP1Coeffs d J).2.2 := by
        dsimp only [ivP1Coeffs]
        have hsp := halfBinomFracList_spec J J (le_refl J)
        exact iv_ofRat_hi_nonneg (Int.natCast_nonneg _) (by exact_mod_cast Nat.mul_pos hsp.1 (by omega))
      have htail_hi : 0 ≤ tailHi := by
        dsimp only [tailHi, Iv.divPos]
        simp only [htail_coef_hi, ↓reduceIte]
        exact zCeilDiv_nonneg (mul_nonneg htail_coef_hi (le_of_lt ivScale_pos)) hc2p
      have hcs_hi : ∀ iv ∈ (ivP1Coeffs d J).1, 0 ≤ iv.2 := by
        intro iv hiv
        dsimp only [ivP1Coeffs] at hiv
        rw [List.mem_map] at hiv
        rcases hiv with ⟨j, hj, rfl⟩
        rw [List.mem_reverse, List.mem_range] at hj
        have hsp := halfBinomFracList_spec J j (le_of_lt hj)
        exact iv_ofRat_hi_nonneg (Int.natCast_nonneg _) (by exact_mod_cast Nat.mul_pos hsp.1 (by omega))
      have hacc_hi : 0 ≤ acc.2 := iv_hornerFold_hi_nonneg s2 hs2_hi _ _ hcs_hi htail_hi
      have hres_hi_nn : 0 ≤ (Iv.mulNonneg normP1Iv (Iv.mulNonneg sNm1 acc)).2 :=
        iv_mul_nonneg_hi_nonneg hnorm_hi (iv_mul_nonneg_hi_nonneg hsNm1_hi hacc_hi)
      constructor
      · rw [hres_lo0]; simp
      · exact div_nonneg (by exact_mod_cast hres_hi_nn) (le_of_lt hs)
  exact hmain_goal

/-- Option-wrapped `p_1` evaluator checking its own `c^2 > 0` guard at runtime. -/
def Iv.p1SphereEvenOpt (d : ℕ) (normP1Iv : Iv) (p1CoeffsRev : List Iv) (p1TailCoef : Iv) (cIv : Iv) : Option Iv :=
  if cIv.1 ≥ IV_SCALE then some (0, 0)
  else
    let cCl := (max 0 cIv.1, min IV_SCALE cIv.2)
    let c2 := Iv.mulNonneg cCl cCl
    if 0 < c2.1 then some (Iv.p1SphereEven d normP1Iv p1CoeffsRev p1TailCoef cIv)
    else none

lemma iv_p1SphereEvenOpt_sound (d J : ℕ) (hd : 1 ≤ d) (hJ : 1 ≤ J)
    {c : ℝ} {normP1Iv cIv res : Iv}
    (hnorm0 : 0 ≤ normP1Iv.1)
    (hnorm : Iv.Contains ((doubleFactEven (d - 1) : ℝ) / ((doubleFactOdd (d - 1) : ℝ) * Real.pi)) normP1Iv)
    (hc0 : 0 < c) (hc : Iv.Contains c cIv)
    (heval : Iv.p1SphereEvenOpt d normP1Iv (ivP1Coeffs d J).1 (ivP1Coeffs d J).2 cIv = some res) :
    Iv.Contains (p1SphereEven d c) res := by
  unfold Iv.p1SphereEvenOpt at heval
  by_cases hcge : cIv.1 ≥ IV_SCALE
  · simp only [hcge, ↓reduceIte, Option.some.injEq] at heval
    rw [← heval]
    have hc1 : 1 ≤ c := by
      have h1 : (1 : ℝ) ≤ (cIv.1 : ℝ) / ivScaleR := by
        rw [le_div_iff₀ ivScaleR_pos, one_mul, ← ivScale_cast]; exact_mod_cast hcge
      exact le_trans h1 hc.1
    have hnot : ¬(c < 1) := not_lt.mpr hc1
    simp only [p1SphereEven, hnot, ↓reduceIte]
    constructor <;> simp
  · simp only [hcge, ↓reduceIte] at heval
    by_cases hc2p : 0 < (Iv.mulNonneg (max 0 cIv.1, min IV_SCALE cIv.2) (max 0 cIv.1, min IV_SCALE cIv.2)).1
    · simp only [hc2p, ↓reduceIte, Option.some.injEq] at heval
      rw [← heval]
      exact iv_p1SphereEven_sound d J hd hJ hnorm0 hnorm hc0 hc (fun _ => hc2p)
    · simp [hc2p] at heval

/-! ### 7b. Sound `O(m)` Bernstein `S_m`, `p2Marginal`, and Exact Algebraic `|λ(ξ)|` -/

/-- Precomputed 128-bit positive Bernstein coefficients for `S_m(t)`. -/
def ivBernsteinCoeffs (m : ℕ) : List Iv :=
  let fm2 : ℤ := ((Nat.factorial m * Nat.factorial m : ℕ) : ℤ)
  (List.range (m + 1)).map fun j =>
    Iv.ofRat fm2 ((Nat.factorial (m - j) * Nat.factorial (m + j + 1) : ℕ) : ℤ)

/-- `O(m)` Horner-like Bernstein accumulator:
given `acc = ∑_{i=0}^k c_i v^{k-i} u^i` and `omPow = u^k`, advances over `[c_{k+1}, ..., c_{k+r}]`. -/
def ivBernsteinStep (op om : Iv) : Iv → Iv → List Iv → Iv
  | acc, _, [] => acc
  | acc, omPow, c :: cs =>
    forceIv (Iv.mulNonneg omPow om) fun omPow' =>
    forceIv (Iv.add (Iv.mulNonneg acc op) (Iv.mulNonneg c omPow')) fun acc' =>
    ivBernsteinStep op om acc' omPow' cs

/-- Certified 128-bit evaluator for `bernsteinSm m t`. -/
def Iv.evalBernsteinSm (coeffs : List Iv) (tIv : Iv) : Iv :=
  forceIv (Iv.add (Iv.ofInt 1) tIv) fun op =>
  forceIv (Iv.clampNonneg (Iv.sub (Iv.ofInt 1) tIv)) fun om =>
  match coeffs with
  | [] => (0, 0)
  | c0 :: cs => ivBernsteinStep op om c0 (Iv.ofInt 1) cs

private lemma ivBernsteinStep_sound (u v : ℝ) (op om : Iv)
    (hop0 : 0 ≤ op.1) (hom0 : 0 ≤ om.1)
    (hop : Iv.Contains v op) (hom : Iv.Contains u om)
    (cR : ℕ → ℝ) (cIv : ℕ → Iv)
    (hc_lo : ∀ j, 0 ≤ (cIv j).1) (hc_s : ∀ j, Iv.Contains (cR j) (cIv j)) :
    ∀ (r k : ℕ) (accVal : ℝ) (accIv omPowIv : Iv),
      0 ≤ accIv.1 → 0 ≤ omPowIv.1 →
      Iv.Contains accVal accIv →
      Iv.Contains (u ^ k) omPowIv →
      let res := ivBernsteinStep op om accIv omPowIv ((List.range r).map (fun i => cIv (k + 1 + i)))
      0 ≤ res.1 ∧
      Iv.Contains (accVal * v ^ r + ∑ i ∈ Finset.range r, cR (k + 1 + i) * v ^ (r - 1 - i) * u ^ (k + 1 + i)) res := by
  intro r
  induction r with
  | zero =>
    intro k accVal accIv omPowIv hacc0 _ hacc _
    simp only [ivBernsteinStep, List.range_zero, List.map_nil, pow_zero, mul_one,
      Finset.range_zero, Finset.sum_empty, add_zero]
    exact ⟨hacc0, hacc⟩
  | succ r ih =>
    intro k accVal accIv omPowIv hacc0 homP0 hacc homP
    have hmap : (List.range (r + 1)).map (fun i => cIv (k + 1 + i)) =
        cIv (k + 1) :: (List.range r).map (fun i => cIv ((k + 1) + 1 + i)) := by
      rw [List.range_succ_eq_map, List.map_cons, List.map_map]
      congr 1
      refine List.map_congr_left fun i _ => ?_
      simp [Nat.add_comm, Nat.add_left_comm]
    have homP'_lo : 0 ≤ (Iv.mulNonneg omPowIv om).1 := iv_mul_nonneg_lo_nonneg homP0 hom0
    have homP' : Iv.Contains (u ^ (k + 1)) (Iv.mulNonneg omPowIv om) := by
      rw [pow_succ]; exact iv_mul_nonneg_sound homP0 hom0 homP hom
    have hacc'_lo : 0 ≤ (Iv.add (Iv.mulNonneg accIv op) (Iv.mulNonneg (cIv (k + 1)) (Iv.mulNonneg omPowIv om))).1 :=
      add_nonneg (iv_mul_nonneg_lo_nonneg hacc0 hop0) (iv_mul_nonneg_lo_nonneg (hc_lo (k + 1)) homP'_lo)
    have hacc' : Iv.Contains (accVal * v + cR (k + 1) * u ^ (k + 1))
        (Iv.add (Iv.mulNonneg accIv op) (Iv.mulNonneg (cIv (k + 1)) (Iv.mulNonneg omPowIv om))) :=
      iv_add_sound (iv_mul_nonneg_sound hacc0 hop0 hacc hop)
        (iv_mul_nonneg_sound (hc_lo (k + 1)) homP'_lo (hc_s (k + 1)) homP')
    have hih := ih (k + 1) (accVal * v + cR (k + 1) * u ^ (k + 1)) _ _ hacc'_lo homP'_lo hacc' homP'
    have hsum : accVal * v ^ (r + 1) +
          ∑ i ∈ Finset.range (r + 1), cR (k + 1 + i) * v ^ (r + 1 - 1 - i) * u ^ (k + 1 + i) =
        (accVal * v + cR (k + 1) * u ^ (k + 1)) * v ^ r +
          ∑ i ∈ Finset.range r, cR (k + 1 + 1 + i) * v ^ (r - 1 - i) * u ^ (k + 1 + 1 + i) := by
      rw [Finset.sum_range_succ']
      simp only [Nat.add_zero, Nat.add_sub_cancel, Nat.sub_zero]
      have hcongr : ∑ i ∈ Finset.range r, cR (k + 1 + (i + 1)) * v ^ (r - (i + 1)) * u ^ (k + 1 + (i + 1)) =
          ∑ i ∈ Finset.range r, cR (k + 1 + 1 + i) * v ^ (r - 1 - i) * u ^ (k + 1 + 1 + i) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [show k + 1 + (i + 1) = k + 1 + 1 + i from by omega,
            show r - (i + 1) = r - 1 - i from by omega]
      rw [hcongr, pow_succ']; ring
    rw [hsum]
    simpa only [hmap, ivBernsteinStep, forceIv_eq] using hih

lemma iv_evalBernsteinSm_sound (m : ℕ) {t : ℝ} {tIv : Iv}
    (_ht0 : 0 ≤ t) (ht1 : t ≤ 1) (htIv0 : 0 ≤ tIv.1) (ht : Iv.Contains t tIv) :
    0 ≤ (Iv.evalBernsteinSm (ivBernsteinCoeffs m) tIv).1 ∧
    Iv.Contains (bernsteinSm m t) (Iv.evalBernsteinSm (ivBernsteinCoeffs m) tIv) := by
  let cR : ℕ → ℝ := fun j =>
    ((Nat.factorial m : ℝ) ^ 2) / ((Nat.factorial (m - j) : ℝ) * (Nat.factorial (m + j + 1) : ℝ))
  let cIv : ℕ → Iv := fun j =>
    Iv.ofRat ((Nat.factorial m * Nat.factorial m : ℕ) : ℤ)
      ((Nat.factorial (m - j) * Nat.factorial (m + j + 1) : ℕ) : ℤ)
  have hc_lo : ∀ j, 0 ≤ (cIv j).1 := fun j =>
    iv_ofRat_lo_nonneg (Int.natCast_nonneg _)
      (by exact_mod_cast Nat.mul_pos (Nat.factorial_pos _) (Nat.factorial_pos _))
  have hc_s : ∀ j, Iv.Contains (cR j) (cIv j) := fun j => by
    have hpos : (0 : ℤ) < ((Nat.factorial (m - j) * Nat.factorial (m + j + 1) : ℕ) : ℤ) := by
      exact_mod_cast Nat.mul_pos (Nat.factorial_pos _) (Nat.factorial_pos _)
    have h := iv_ofRat_sound ((Nat.factorial m * Nat.factorial m : ℕ) : ℤ)
      ((Nat.factorial (m - j) * Nat.factorial (m + j + 1) : ℕ) : ℤ) hpos
    have heq : (((Nat.factorial m * Nat.factorial m : ℕ) : ℤ) : ℝ) /
        (((Nat.factorial (m - j) * Nat.factorial (m + j + 1) : ℕ) : ℤ) : ℝ) = cR j := by
      dsimp only [cR]; push_cast; ring
    rw [heq] at h; exact h
  have hop0 : 0 ≤ (Iv.add (Iv.ofInt 1) tIv).1 := by
    simp only [Iv.add, Iv.ofInt, one_mul]; linarith [ivScale_pos]
  have hop : Iv.Contains (1 + t) (Iv.add (Iv.ofInt 1) tIv) :=
    iv_add_sound (by simpa using iv_ofInt_sound 1) ht
  have hom0 : 0 ≤ (Iv.clampNonneg (Iv.sub (Iv.ofInt 1) tIv)).1 := le_max_left _ _
  have hom : Iv.Contains (1 - t) (Iv.clampNonneg (Iv.sub (Iv.ofInt 1) tIv)) :=
    iv_clampNonneg_sound (by linarith) (iv_sub_sound (by simpa using iv_ofInt_sound 1) ht)
  have h1_lo : 0 ≤ (Iv.ofInt 1).1 := by simp only [Iv.ofInt, one_mul]; exact le_of_lt ivScale_pos
  have h1_iv : Iv.Contains ((1 - t) ^ 0) (Iv.ofInt 1) := by
    simpa only [pow_zero, Int.cast_one] using iv_ofInt_sound 1
  have hstep := ivBernsteinStep_sound (1 - t) (1 + t) _ _ hop0 hom0 hop hom cR cIv hc_lo hc_s
    m 0 (cR 0) (cIv 0) (Iv.ofInt 1) (hc_lo 0) h1_lo (hc_s 0) h1_iv
  have hlist : ivBernsteinCoeffs m = cIv 0 :: (List.range m).map (fun i => cIv (0 + 1 + i)) := by
    unfold ivBernsteinCoeffs
    rw [List.range_succ_eq_map, List.map_cons, List.map_map]
    congr 1
    refine List.map_congr_left fun i _ => ?_
    dsimp only [Function.comp_def, cIv]
    rw [show 0 + 1 + i = i + 1 from by omega]
  have hval : cR 0 * (1 + t) ^ m +
      ∑ i ∈ Finset.range m, cR (0 + 1 + i) * (1 + t) ^ (m - 1 - i) * (1 - t) ^ (0 + 1 + i) =
      bernsteinSm m t := by
    unfold bernsteinSm
    rw [Finset.sum_range_succ']
    simp only [Nat.sub_zero, pow_zero, mul_one]
    have hcongr : ∑ i ∈ Finset.range m, cR (0 + 1 + i) * (1 + t) ^ (m - 1 - i) * (1 - t) ^ (0 + 1 + i) =
        ∑ i ∈ Finset.range m, cR (i + 1) * (1 + t) ^ (m - (i + 1)) * (1 - t) ^ (i + 1) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [show 0 + 1 + i = i + 1 from by omega, show m - 1 - i = m - (i + 1) from by omega]
    rw [hcongr, add_comm]; congr 1
  rw [Iv.evalBernsteinSm.eq_def, hlist]
  simp only [forceIv_eq]
  rw [hval] at hstep
  exact hstep

/-- Exact algebraic cancellation for `|p2MarginalDeriv / p2Marginal|` on `[0, cos α)`:
`|(f'/f)(ξ)| = (tan α · (1 + t)^m + (2m ξ / √(1 - ξ^2)) · S_{m-1}(t)) / (√(1 - ξ^2) · (1 - t) · S_m(t))`. -/
lemma p2Marginal_abs_lam_eq (m : ℕ) (hm : 1 ≤ m) {cosA ξ : ℝ}
    (hcos0 : 0 < cosA) (hcos1 : cosA < 1) (hξ0 : 0 ≤ ξ) (hξlt : ξ < cosA) :
    let tanA := Real.sqrt (1 - cosA ^ 2) / cosA
    let rt := Real.sqrt (1 - ξ ^ 2)
    let t := ξ * tanA / rt
    |p2MarginalDeriv m tanA cosA ξ / p2Marginal m tanA ξ| =
      (tanA * (1 + t) ^ m + (2 * (m : ℝ) * ξ / rt) * bernsteinSm (m - 1) t) /
        (rt * (1 - t) * bernsteinSm m t) := by
  intro tanA rt t
  have hfm_pos : 0 < p2Marginal m tanA ξ := p2Marginal_pos m hcos0 hcos1 hξ0 hξlt
  have hderiv_np : p2MarginalDeriv m tanA cosA ξ ≤ 0 := p2MarginalDeriv_nonpos m hm hcos0 hcos1 hξ0 hξlt
  have hratio_np : p2MarginalDeriv m tanA cosA ξ / p2Marginal m tanA ξ ≤ 0 :=
    div_nonpos_of_nonpos_of_nonneg hderiv_np (le_of_lt hfm_pos)
  rw [abs_of_nonpos hratio_np, ← neg_div]
  have hξ1 : ξ < 1 := lt_trans hξlt hcos1
  have homx2_pos : 0 < 1 - ξ ^ 2 := by nlinarith
  have homx2_ne : 1 - ξ ^ 2 ≠ 0 := ne_of_gt homx2_pos
  have hrt_pos : 0 < rt := Real.sqrt_pos.mpr homx2_pos
  have hrt_ne : rt ≠ 0 := ne_of_gt hrt_pos
  have hrt_sq : rt ^ 2 = 1 - ξ ^ 2 := Real.sq_sqrt (le_of_lt homx2_pos)
  have htan_nn : 0 ≤ tanA := div_nonneg (Real.sqrt_nonneg _) (le_of_lt hcos0)
  have htan_sq : tanA ^ 2 = (1 - cosA ^ 2) / cosA ^ 2 := by
    dsimp only [tanA]; rw [div_pow, Real.sq_sqrt (by nlinarith)]
  have ht_nn : 0 ≤ t := div_nonneg (mul_nonneg hξ0 htan_nn) (le_of_lt hrt_pos)
  have ht_lt1 : t < 1 := by
    dsimp only [t]; rw [div_lt_one hrt_pos]
    have hsq_lt : (ξ * tanA) ^ 2 < rt ^ 2 := by
      rw [mul_pow, htan_sq, hrt_sq]
      have hc2 : 0 < cosA ^ 2 := sq_pos_of_pos hcos0
      rw [mul_div_assoc', div_lt_iff₀ hc2]; nlinarith
    have hnn : 0 ≤ ξ * tanA := mul_nonneg hξ0 htan_nn
    nlinarith [hrt_pos]
  have h1mt_pos : 0 < 1 - t := by linarith
  have h1mt_ne : 1 - t ≠ 0 := ne_of_gt h1mt_pos
  have hSm_pos : 0 < bernsteinSm m t := by
    have hI := sphereCapI_pos m ht_lt1 (by linarith)
    rw [sphereCapI_eq_bernstein] at hI
    exact pos_of_mul_pos_right hI (pow_nonneg (le_of_lt h1mt_pos) _)
  have hSm_ne : bernsteinSm m t ≠ 0 := ne_of_gt hSm_pos
  have h1mt2 : 1 - ξ ^ 2 / cosA ^ 2 = (1 - ξ ^ 2) * (1 - t) * (1 + t) := by
    have hcos_ne : cosA ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt hcos0)
    have ht2 : t ^ 2 = ξ ^ 2 * ((1 - cosA ^ 2) / cosA ^ 2) / (1 - ξ ^ 2) := by
      dsimp only [t]; rw [div_pow, mul_pow, htan_sq, hrt_sq]
    have h1 : (1 - ξ ^ 2) * (1 - t) * (1 + t) = (1 - ξ ^ 2) * (1 - t ^ 2) := by ring
    rw [h1, ht2]
    field_simp [homx2_ne, hcos_ne]; ring
  unfold p2MarginalDeriv p2Marginal
  rw [sphereCapI_eq_bernstein m t, sphereCapI_eq_bernstein (m - 1) t,
      show m - 1 + 1 = m from by omega, h1mt2]
  have hpow1 : ((1 - ξ ^ 2) * (1 - t) * (1 + t)) ^ m =
      (1 - ξ ^ 2) ^ m * (1 - t) ^ m * (1 + t) ^ m := by
    rw [mul_pow, mul_pow]
  have hpow2 : (1 - t) ^ (m + 1) = (1 - t) ^ m * (1 - t) := pow_succ (1 - t) m
  have hpow3 : (1 - ξ ^ 2) ^ m = (1 - ξ ^ 2) ^ (m - 1) * (1 - ξ ^ 2) := by
    rw [← pow_succ, show m - 1 + 1 = m from by omega]
  have hp1_ne : (1 - ξ ^ 2) ^ (m - 1) ≠ 0 := pow_ne_zero _ homx2_ne
  have hp2_ne : (1 - t) ^ m ≠ 0 := pow_ne_zero _ h1mt_ne
  rw [hpow1, hpow2, hpow3]
  change -(-tanA * ((1 - ξ ^ 2) ^ (m - 1) * (1 - ξ ^ 2) * (1 - t) ^ m * (1 + t) ^ m) -
      2 * (m : ℝ) * ξ * (1 - ξ ^ 2) ^ (m - 1) * rt * ((1 - t) ^ m * bernsteinSm (m - 1) t)) /
    ((1 - ξ ^ 2) ^ (m - 1) * (1 - ξ ^ 2) * rt * ((1 - t) ^ m * (1 - t) * bernsteinSm m t)) =
    (tanA * (1 + t) ^ m + 2 * (m : ℝ) * ξ / rt * bernsteinSm (m - 1) t) /
      (rt * (1 - t) * bernsteinSm m t)
  field_simp [hp1_ne, homx2_ne, hrt_ne, hp2_ne, h1mt_ne, hSm_ne]
  rw [← hrt_sq]; ring

/-- Option-wrapped sound evaluator for `p2Marginal m tanA ξ`. -/
def Iv.evalP2Marginal (m : ℕ) (bm : List Iv) (tanAIv xiIv : Iv) : Option Iv :=
  if 0 ≤ xiIv.1 && 0 ≤ tanAIv.1 then
    forceIv (Iv.sub (Iv.ofInt 1) (Iv.mulNonneg xiIv xiIv)) fun omx2 =>
    if 0 < omx2.1 then
      forceIv (Iv.sqrtNonneg omx2) fun rt =>
      if 0 < rt.1 then
        forceIv (Iv.divPos (Iv.mulNonneg xiIv tanAIv) rt) fun tIv =>
        forceIv (Iv.clampNonneg (Iv.sub (Iv.ofInt 1) tIv)) fun omt =>
        forceIv (Iv.evalBernsteinSm bm tIv) fun Sm =>
        some (Iv.mulNonneg (Iv.mulNonneg (Iv.powNonneg omx2 m) rt)
          (Iv.mulNonneg (Iv.powNonneg omt (m + 1)) Sm))
      else none
    else none
  else none

/-- Option-wrapped sound evaluator for `(p2Marginal m tanA ξ, |p2MarginalDeriv / p2Marginal|)`. -/
def Iv.evalP2MarginalAndLam (m : ℕ) (bm bm1 : List Iv) (tanAIv xiIv : Iv) : Option (Iv × Iv) :=
  if 0 ≤ xiIv.1 && 0 ≤ tanAIv.1 then
    forceIv (Iv.sub (Iv.ofInt 1) (Iv.mulNonneg xiIv xiIv)) fun omx2 =>
    if 0 < omx2.1 then
      forceIv (Iv.sqrtNonneg omx2) fun rt =>
      if 0 < rt.1 then
        forceIv (Iv.divPos (Iv.mulNonneg xiIv tanAIv) rt) fun tIv =>
        forceIv (Iv.clampNonneg (Iv.sub (Iv.ofInt 1) tIv)) fun omt =>
        if 0 < omt.1 then
          forceIv (Iv.evalBernsteinSm bm tIv) fun Sm =>
          forceIv (Iv.evalBernsteinSm bm1 tIv) fun Sm1 =>
          forceIv (Iv.mulNonneg (Iv.mulNonneg (Iv.powNonneg omx2 m) rt)
            (Iv.mulNonneg (Iv.powNonneg omt (m + 1)) Sm)) fun fm =>
          forceIv (Iv.mulNonneg (Iv.mulNonneg rt omt) Sm) fun den =>
          if 0 < den.1 then
            forceIv (Iv.add (Iv.ofInt 1) tIv) fun opT =>
            forceIv (Iv.mulNonneg tanAIv (Iv.powNonneg opT m)) fun term1 =>
            forceIv (Iv.mulNonneg (Iv.divPos (Iv.mulIntNonneg ((2 * m : ℕ) : ℤ) xiIv) rt) Sm1) fun term2 =>
            forceIv (Iv.divPos (Iv.add term1 term2) den) fun lam =>
            some (fm, lam)
          else none
        else none
      else none
    else none
  else none

private lemma t_bounds_of_le_cosA {cosA ξ : ℝ}
    (hcos0 : 0 < cosA) (hcos1 : cosA < 1) (hξ0 : 0 ≤ ξ) (hξle : ξ ≤ cosA) :
    let tanA := Real.sqrt (1 - cosA ^ 2) / cosA
    0 ≤ ξ * tanA / Real.sqrt (1 - ξ ^ 2) ∧ ξ * tanA / Real.sqrt (1 - ξ ^ 2) ≤ 1 := by
  intro tanA
  have hξ1 : ξ < 1 := lt_of_le_of_lt hξle hcos1
  have homx2 : 0 < 1 - ξ ^ 2 := by nlinarith
  have hsq : 0 < Real.sqrt (1 - ξ ^ 2) := Real.sqrt_pos.mpr homx2
  have htan_nn : 0 ≤ tanA := div_nonneg (Real.sqrt_nonneg _) (le_of_lt hcos0)
  constructor
  · exact div_nonneg (mul_nonneg hξ0 htan_nn) (le_of_lt hsq)
  · rw [div_le_one hsq]
    have hsq_le : (ξ * tanA) ^ 2 ≤ Real.sqrt (1 - ξ ^ 2) ^ 2 := by
      dsimp only [tanA]
      rw [mul_pow, div_pow, Real.sq_sqrt (by nlinarith), Real.sq_sqrt (le_of_lt homx2)]
      have hc2 : 0 < cosA ^ 2 := sq_pos_of_pos hcos0
      rw [mul_div_assoc', div_le_iff₀ hc2]; nlinarith
    have hnn : 0 ≤ ξ * tanA := mul_nonneg hξ0 htan_nn
    nlinarith [hsq]

lemma iv_evalP2Marginal_sound (m : ℕ) {cosA ξ : ℝ} {tanAIv xiIv fmIv : Iv}
    (hcos0 : 0 < cosA) (hcos1 : cosA < 1) (hξ0 : 0 ≤ ξ) (hξle : ξ ≤ cosA)
    (htan : Iv.Contains (Real.sqrt (1 - cosA ^ 2) / cosA) tanAIv)
    (hxi : Iv.Contains ξ xiIv)
    (heval : Iv.evalP2Marginal m (ivBernsteinCoeffs m) tanAIv xiIv = some fmIv) :
    0 ≤ fmIv.1 ∧ Iv.Contains (p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA) ξ) fmIv := by
  unfold Iv.evalP2Marginal at heval
  simp only [forceIv_eq] at heval
  by_cases hnn : 0 ≤ xiIv.1 && 0 ≤ tanAIv.1
  · simp only [hnn, ↓reduceIte] at heval
    have hxi0 : 0 ≤ xiIv.1 := by simpa using (Bool.and_eq_true_iff.mp hnn).1
    have htan0 : 0 ≤ tanAIv.1 := by simpa using (Bool.and_eq_true_iff.mp hnn).2
    set tanA := Real.sqrt (1 - cosA ^ 2) / cosA
    set omx2 := Iv.sub (Iv.ofInt 1) (Iv.mulNonneg xiIv xiIv)
    by_cases homx2_p : 0 < omx2.1
    · simp only [homx2_p, ↓reduceIte] at heval
      set rt := Iv.sqrtNonneg omx2
      by_cases hrt_p : 0 < rt.1
      · simp only [hrt_p, ↓reduceIte, Option.some.injEq] at heval
        rw [← heval]
        set tIv := Iv.divPos (Iv.mulNonneg xiIv tanAIv) rt
        set omt := Iv.clampNonneg (Iv.sub (Iv.ofInt 1) tIv)
        set Sm := Iv.evalBernsteinSm (ivBernsteinCoeffs m) tIv
        have homx2_iv : Iv.Contains (1 - ξ ^ 2) omx2 := by
          have hsq : Iv.Contains (ξ ^ 2) (Iv.mulNonneg xiIv xiIv) := by
            rw [sq]; exact iv_mul_nonneg_sound hxi0 hxi0 hxi hxi
          exact iv_sub_sound (by simpa using iv_ofInt_sound 1) hsq
        have hrt_iv : Iv.Contains (Real.sqrt (1 - ξ ^ 2)) rt :=
          iv_sqrt_nonneg_sound (le_of_lt homx2_p) homx2_iv
        have hxt_lo : 0 ≤ (Iv.mulNonneg xiIv tanAIv).1 := iv_mul_nonneg_lo_nonneg hxi0 htan0
        have hxt_iv : Iv.Contains (ξ * tanA) (Iv.mulNonneg xiIv tanAIv) :=
          iv_mul_nonneg_sound hxi0 htan0 hxi htan
        have hrt2_p : 0 < rt.2 := lt_of_lt_of_le hrt_p (iv_le_of_contains hrt_iv)
        have ht_lo : 0 ≤ tIv.1 := iv_div_pos_lo_nonneg hxt_lo hrt2_p
        have ht_iv : Iv.Contains (ξ * tanA / Real.sqrt (1 - ξ ^ 2)) tIv :=
          iv_div_pos_sound hrt_p hxt_iv hrt_iv
        have ht_b := t_bounds_of_le_cosA hcos0 hcos1 hξ0 hξle
        have homt_lo : 0 ≤ omt.1 := le_max_left _ _
        have homt_iv : Iv.Contains (1 - ξ * tanA / Real.sqrt (1 - ξ ^ 2)) omt :=
          iv_clampNonneg_sound (by linarith [ht_b.2])
            (iv_sub_sound (by simpa using iv_ofInt_sound 1) ht_iv)
        have hSm := iv_evalBernsteinSm_sound m ht_b.1 ht_b.2 ht_lo ht_iv
        have hpref_lo : 0 ≤ (Iv.mulNonneg (Iv.powNonneg omx2 m) rt).1 :=
          iv_mul_nonneg_lo_nonneg (iv_pow_nonneg_lo_nonneg (le_of_lt homx2_p) m) (le_of_lt hrt_p)
        have hpref_iv : Iv.Contains ((1 - ξ ^ 2) ^ m * Real.sqrt (1 - ξ ^ 2))
            (Iv.mulNonneg (Iv.powNonneg omx2 m) rt) :=
          iv_mul_nonneg_sound (iv_pow_nonneg_lo_nonneg (le_of_lt homx2_p) m) (le_of_lt hrt_p)
            (iv_pow_nonneg_sound (le_of_lt homx2_p) homx2_iv m) hrt_iv
        have hI_lo : 0 ≤ (Iv.mulNonneg (Iv.powNonneg omt (m + 1)) Sm).1 :=
          iv_mul_nonneg_lo_nonneg (iv_pow_nonneg_lo_nonneg homt_lo (m + 1)) hSm.1
        have hI_iv : Iv.Contains (sphereCapI m (ξ * tanA / Real.sqrt (1 - ξ ^ 2)))
            (Iv.mulNonneg (Iv.powNonneg omt (m + 1)) Sm) := by
          rw [sphereCapI_eq_bernstein]
          exact iv_mul_nonneg_sound (iv_pow_nonneg_lo_nonneg homt_lo (m + 1)) hSm.1
            (iv_pow_nonneg_sound homt_lo homt_iv (m + 1)) hSm.2
        exact ⟨iv_mul_nonneg_lo_nonneg hpref_lo hI_lo,
          iv_mul_nonneg_sound hpref_lo hI_lo hpref_iv hI_iv⟩
      · simp [hrt_p] at heval
    · simp [homx2_p] at heval
  · simp [hnn] at heval

lemma iv_evalP2MarginalAndLam_sound (m : ℕ) (hm : 1 ≤ m) {cosA ξ : ℝ} {tanAIv xiIv fmIv lamIv : Iv}
    (hcos0 : 0 < cosA) (hcos1 : cosA < 1) (hξ0 : 0 ≤ ξ) (hξlt : ξ < cosA)
    (htan : Iv.Contains (Real.sqrt (1 - cosA ^ 2) / cosA) tanAIv)
    (hxi : Iv.Contains ξ xiIv)
    (heval : Iv.evalP2MarginalAndLam m (ivBernsteinCoeffs m) (ivBernsteinCoeffs (m - 1)) tanAIv xiIv =
      some (fmIv, lamIv)) :
    0 ≤ fmIv.1 ∧
    Iv.Contains (p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA) ξ) fmIv ∧
    0 ≤ lamIv.1 ∧
    Iv.Contains (|p2MarginalDeriv m (Real.sqrt (1 - cosA ^ 2) / cosA) cosA ξ /
      p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA) ξ|) lamIv := by
  unfold Iv.evalP2MarginalAndLam at heval
  simp only [forceIv_eq] at heval
  by_cases hnn : 0 ≤ xiIv.1 && 0 ≤ tanAIv.1
  · simp only [hnn, ↓reduceIte] at heval
    have hxi0 : 0 ≤ xiIv.1 := by simpa using (Bool.and_eq_true_iff.mp hnn).1
    have htan0 : 0 ≤ tanAIv.1 := by simpa using (Bool.and_eq_true_iff.mp hnn).2
    set tanA := Real.sqrt (1 - cosA ^ 2) / cosA
    set omx2 := Iv.sub (Iv.ofInt 1) (Iv.mulNonneg xiIv xiIv)
    by_cases homx2_p : 0 < omx2.1
    · simp only [homx2_p, ↓reduceIte] at heval
      set rt := Iv.sqrtNonneg omx2
      by_cases hrt_p : 0 < rt.1
      · simp only [hrt_p, ↓reduceIte] at heval
        set tIv := Iv.divPos (Iv.mulNonneg xiIv tanAIv) rt
        set omt := Iv.clampNonneg (Iv.sub (Iv.ofInt 1) tIv)
        by_cases homt_p : 0 < omt.1
        · simp only [homt_p, ↓reduceIte] at heval
          set Sm := Iv.evalBernsteinSm (ivBernsteinCoeffs m) tIv
          set Sm1 := Iv.evalBernsteinSm (ivBernsteinCoeffs (m - 1)) tIv
          set den := Iv.mulNonneg (Iv.mulNonneg rt omt) Sm
          by_cases hden_p : 0 < den.1
          · simp only [hden_p, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at heval
            rcases heval with ⟨rfl, rfl⟩
            have homx2_iv : Iv.Contains (1 - ξ ^ 2) omx2 := by
              have hsq : Iv.Contains (ξ ^ 2) (Iv.mulNonneg xiIv xiIv) := by
                rw [sq]; exact iv_mul_nonneg_sound hxi0 hxi0 hxi hxi
              exact iv_sub_sound (by simpa using iv_ofInt_sound 1) hsq
            have hrt_iv : Iv.Contains (Real.sqrt (1 - ξ ^ 2)) rt :=
              iv_sqrt_nonneg_sound (le_of_lt homx2_p) homx2_iv
            have hxt_lo : 0 ≤ (Iv.mulNonneg xiIv tanAIv).1 := iv_mul_nonneg_lo_nonneg hxi0 htan0
            have hxt_iv : Iv.Contains (ξ * tanA) (Iv.mulNonneg xiIv tanAIv) :=
              iv_mul_nonneg_sound hxi0 htan0 hxi htan
            have hrt2_p : 0 < rt.2 := lt_of_lt_of_le hrt_p (iv_le_of_contains hrt_iv)
            have ht_lo : 0 ≤ tIv.1 := iv_div_pos_lo_nonneg hxt_lo hrt2_p
            have ht_iv : Iv.Contains (ξ * tanA / Real.sqrt (1 - ξ ^ 2)) tIv :=
              iv_div_pos_sound hrt_p hxt_iv hrt_iv
            have ht_b := t_bounds_of_le_cosA hcos0 hcos1 hξ0 (le_of_lt hξlt)
            have homt_lo : 0 ≤ omt.1 := le_of_lt homt_p
            have homt_iv : Iv.Contains (1 - ξ * tanA / Real.sqrt (1 - ξ ^ 2)) omt :=
              iv_clampNonneg_sound (by linarith [ht_b.2])
                (iv_sub_sound (by simpa using iv_ofInt_sound 1) ht_iv)
            have hSm := iv_evalBernsteinSm_sound m ht_b.1 ht_b.2 ht_lo ht_iv
            have hSm1 := iv_evalBernsteinSm_sound (m - 1) ht_b.1 ht_b.2 ht_lo ht_iv
            have hpref_lo : 0 ≤ (Iv.mulNonneg (Iv.powNonneg omx2 m) rt).1 :=
              iv_mul_nonneg_lo_nonneg (iv_pow_nonneg_lo_nonneg (le_of_lt homx2_p) m) (le_of_lt hrt_p)
            have hpref_iv : Iv.Contains ((1 - ξ ^ 2) ^ m * Real.sqrt (1 - ξ ^ 2))
                (Iv.mulNonneg (Iv.powNonneg omx2 m) rt) :=
              iv_mul_nonneg_sound (iv_pow_nonneg_lo_nonneg (le_of_lt homx2_p) m) (le_of_lt hrt_p)
                (iv_pow_nonneg_sound (le_of_lt homx2_p) homx2_iv m) hrt_iv
            have hI_lo : 0 ≤ (Iv.mulNonneg (Iv.powNonneg omt (m + 1)) Sm).1 :=
              iv_mul_nonneg_lo_nonneg (iv_pow_nonneg_lo_nonneg homt_lo (m + 1)) hSm.1
            have hI_iv : Iv.Contains (sphereCapI m (ξ * tanA / Real.sqrt (1 - ξ ^ 2)))
                (Iv.mulNonneg (Iv.powNonneg omt (m + 1)) Sm) := by
              rw [sphereCapI_eq_bernstein]
              exact iv_mul_nonneg_sound (iv_pow_nonneg_lo_nonneg homt_lo (m + 1)) hSm.1
                (iv_pow_nonneg_sound homt_lo homt_iv (m + 1)) hSm.2
            have hfm_lo : 0 ≤ (Iv.mulNonneg (Iv.mulNonneg (Iv.powNonneg omx2 m) rt)
                (Iv.mulNonneg (Iv.powNonneg omt (m + 1)) Sm)).1 := iv_mul_nonneg_lo_nonneg hpref_lo hI_lo
            have hfm_iv : Iv.Contains (p2Marginal m tanA ξ)
                (Iv.mulNonneg (Iv.mulNonneg (Iv.powNonneg omx2 m) rt)
                  (Iv.mulNonneg (Iv.powNonneg omt (m + 1)) Sm)) :=
              iv_mul_nonneg_sound hpref_lo hI_lo hpref_iv hI_iv
            have hrt_omt_lo : 0 ≤ (Iv.mulNonneg rt omt).1 := iv_mul_nonneg_lo_nonneg (le_of_lt hrt_p) homt_lo
            have hden_iv : Iv.Contains (Real.sqrt (1 - ξ ^ 2) * (1 - ξ * tanA / Real.sqrt (1 - ξ ^ 2)) *
                bernsteinSm m (ξ * tanA / Real.sqrt (1 - ξ ^ 2))) den :=
              iv_mul_nonneg_sound hrt_omt_lo hSm.1
                (iv_mul_nonneg_sound (le_of_lt hrt_p) homt_lo hrt_iv homt_iv) hSm.2
            set opT := Iv.add (Iv.ofInt 1) tIv
            have hopT_lo : 0 ≤ opT.1 := by
              dsimp only [opT, Iv.add, Iv.ofInt]; linarith [ivScale_pos]
            have hopT_iv : Iv.Contains (1 + ξ * tanA / Real.sqrt (1 - ξ ^ 2)) opT :=
              iv_add_sound (by simpa using iv_ofInt_sound 1) ht_iv
            set term1 := Iv.mulNonneg tanAIv (Iv.powNonneg opT m)
            have ht1_lo : 0 ≤ term1.1 := iv_mul_nonneg_lo_nonneg htan0 (iv_pow_nonneg_lo_nonneg hopT_lo m)
            have ht1_iv : Iv.Contains (tanA * (1 + ξ * tanA / Real.sqrt (1 - ξ ^ 2)) ^ m) term1 :=
              iv_mul_nonneg_sound htan0 (iv_pow_nonneg_lo_nonneg hopT_lo m) htan
                (iv_pow_nonneg_sound hopT_lo hopT_iv m)
            set num2 := Iv.mulIntNonneg ((2 * m : ℕ) : ℤ) xiIv
            have hnum2_lo : 0 ≤ num2.1 := mul_nonneg (Int.natCast_nonneg _) hxi0
            have hnum2_iv : Iv.Contains (2 * (m : ℝ) * ξ) num2 := by
              have h := iv_mul_int_nonneg_sound ((2 * m : ℕ) : ℤ) (Int.natCast_nonneg _) hxi
              convert h using 1; push_cast; ring
            set q2 := Iv.divPos num2 rt
            have hq2_lo : 0 ≤ q2.1 := iv_div_pos_lo_nonneg hnum2_lo hrt2_p
            have hq2_iv : Iv.Contains (2 * (m : ℝ) * ξ / Real.sqrt (1 - ξ ^ 2)) q2 :=
              iv_div_pos_sound hrt_p hnum2_iv hrt_iv
            set term2 := Iv.mulNonneg q2 Sm1
            have ht2_lo : 0 ≤ term2.1 := iv_mul_nonneg_lo_nonneg hq2_lo hSm1.1
            have ht2_iv : Iv.Contains (2 * (m : ℝ) * ξ / Real.sqrt (1 - ξ ^ 2) *
                bernsteinSm (m - 1) (ξ * tanA / Real.sqrt (1 - ξ ^ 2))) term2 :=
              iv_mul_nonneg_sound hq2_lo hSm1.1 hq2_iv hSm1.2
            have hnum_lo : 0 ≤ (Iv.add term1 term2).1 := add_nonneg ht1_lo ht2_lo
            have hnum_iv := iv_add_sound ht1_iv ht2_iv
            have hden2_p : 0 < den.2 := lt_of_lt_of_le hden_p (iv_le_of_contains hden_iv)
            have hlam_lo : 0 ≤ (Iv.divPos (Iv.add term1 term2) den).1 :=
              iv_div_pos_lo_nonneg hnum_lo hden2_p
            have hlam_iv := iv_div_pos_sound hden_p hnum_iv hden_iv
            rw [← p2Marginal_abs_lam_eq m hm hcos0 hcos1 hξ0 hξlt] at hlam_iv
            exact ⟨hfm_lo, hfm_iv, hlam_lo, hlam_iv⟩
          · simp [hden_p] at heval
        · simp [homt_p] at heval
      · simp [hrt_p] at heval
    · simp [homx2_p] at heval
  · simp [hnn] at heval

/-! ### 7c. Sound Quadratic-Graded `p2CapOverlapEven` Upper Bounds (Log-Concave & Monotone) -/

/-- Quadratic-graded node `x_i ∈ [a, b]` for `0 ≤ i ≤ nSub` (`x_0 = a`, `x_{nSub} = b`). -/
@[inline] def quadGridNode (a b : ℤ) (nSub i : ℕ) : ℤ :=
  if i == nSub then b
  else a + zFloorDiv ((b - a) * ((i * i : ℕ) : ℤ)) ((nSub * nSub : ℕ) : ℤ)

private lemma quadGridNode_mono {a b : ℤ} (hab : a ≤ b) {nSub : ℕ} (hn : 1 ≤ nSub) :
    ∀ {i j : ℕ}, i ≤ j → j ≤ nSub → quadGridNode a b nSub i ≤ quadGridNode a b nSub j := by
  intro i j hij hjn
  have hden : (0 : ℤ) < ((nSub * nSub : ℕ) : ℤ) := by exact_mod_cast Nat.mul_pos hn hn
  have hle_b : ∀ k ≤ nSub, quadGridNode a b nSub k ≤ b := by
    intro k hkn
    unfold quadGridNode
    split_ifs
    · exact le_refl b
    · have hk2 : ((k * k : ℕ) : ℤ) ≤ ((nSub * nSub : ℕ) : ℤ) := by
        exact_mod_cast Nat.mul_le_mul hkn hkn
      have hmul : (b - a) * ((k * k : ℕ) : ℤ) ≤ (b - a) * ((nSub * nSub : ℕ) : ℤ) :=
        mul_le_mul_of_nonneg_left hk2 (sub_nonneg.mpr hab)
      have hdiv : zFloorDiv ((b - a) * ((k * k : ℕ) : ℤ)) ((nSub * nSub : ℕ) : ℤ) ≤ b - a := by
        have h1 := zFloorDiv_mul_le ((b - a) * ((k * k : ℕ) : ℤ)) ((nSub * nSub : ℕ) : ℤ) hden
        nlinarith
      linarith
  by_cases hj : j = nSub
  · rw [hj]
    have hjb : quadGridNode a b nSub nSub = b := by simp [quadGridNode]
    rw [hjb]; exact hle_b i (le_trans hij (le_trans (le_of_eq hj) (le_refl _)))
  · have hi : i ≠ nSub := by omega
    have hbi : (i == nSub) = false := beq_false_of_ne hi
    have hbj : (j == nSub) = false := beq_false_of_ne hj
    simp only [quadGridNode, hbi, hbj, Bool.false_eq_true, ↓reduceIte]
    have hmul : (b - a) * ((i * i : ℕ) : ℤ) ≤ (b - a) * ((j * j : ℕ) : ℤ) :=
      mul_le_mul_of_nonneg_left (by exact_mod_cast Nat.mul_le_mul hij hij) (sub_nonneg.mpr hab)
    have hdiv : zFloorDiv ((b - a) * ((i * i : ℕ) : ℤ)) ((nSub * nSub : ℕ) : ℤ) ≤
        zFloorDiv ((b - a) * ((j * j : ℕ) : ℤ)) ((nSub * nSub : ℕ) : ℤ) :=
      Int.ediv_le_ediv hden hmul
    linarith

private lemma quadGridNode_zero (a b : ℤ) {nSub : ℕ} (hn : 1 ≤ nSub) :
    quadGridNode a b nSub 0 = a := by
  have hne : (0 == nSub) = false := beq_false_of_ne (by omega)
  simp [quadGridNode, hne, zFloorDiv]

private lemma quadGridNode_end (a b : ℤ) (nSub : ℕ) :
    quadGridNode a b nSub nSub = b := by
  simp [quadGridNode]

/-- Single sub-interval upper bound on `∫_{xL/S}^{xR/S} p2Marginal m tanA ξ dξ`
(monotone always; when `useLC = true`, uses the log-concave midpoint tangent bound directly
whenever `zHi ≤ 4 * IV_SCALE` to skip redundant left-endpoint `evalP2Marginal` evaluation,
and falls back to `min monoHi lcHi` / `monoHi` near the steep `cos α` boundary). -/
def ivP2SubStep (m : ℕ) (bm bm1 : List Iv) (useLC : Bool) (tanAIv : Iv) (xL xR : ℤ) : Option ℤ :=
  if xR ≤ xL then some 0
  else
    forceInt (xR - xL) fun dx =>
    if useLC then
      forceIv (zFloorDiv (xL + xR) 2, zCeilDiv (xL + xR) 2) fun xmIv =>
      match Iv.evalP2MarginalAndLam m bm bm1 tanAIv xmIv with
      | some (fm, lam) =>
        forceIv fm fun fm =>
        forceIv lam fun lam =>
        forceInt (zCeilDiv dx 2) fun hHi =>
        forceInt (zCeilDiv (lam.2 * hHi) IV_SCALE) fun zHi =>
        if zHi ≤ 4 * IV_SCALE then
          forceIv (Iv.sinhOverZNonneg (0, zHi)) fun sh =>
          forceInt (zCeilDiv (zCeilDiv (fm.2 * dx) IV_SCALE * sh.2) IV_SCALE) some
        else
          match Iv.evalP2Marginal m bm tanAIv (xL, xL) with
          | none => none
          | some fL =>
            forceIv fL fun fL =>
            forceInt (zCeilDiv (fL.2 * dx) IV_SCALE) fun monoHi =>
            if zHi ≤ (2 : ℤ) ^ 16 * IV_SCALE then
              forceIv (Iv.sinhOverZNonneg (0, zHi)) fun sh =>
              forceInt (zCeilDiv (zCeilDiv (fm.2 * dx) IV_SCALE * sh.2) IV_SCALE) fun lcHi =>
              forceInt (min monoHi lcHi) some
            else some monoHi
      | none =>
        match Iv.evalP2Marginal m bm tanAIv (xL, xL) with
        | none => none
        | some fL =>
          forceIv fL fun fL =>
          forceInt (zCeilDiv (fL.2 * dx) IV_SCALE) some
    else
      match Iv.evalP2Marginal m bm tanAIv (xL, xL) with
      | none => none
      | some fL =>
        forceIv fL fun fL =>
        forceInt (zCeilDiv (fL.2 * dx) IV_SCALE) some

/-- Recursive sum of `ivP2SubStep` over `i = 0 .. k-1` on quadratic grid `[a, b]`. -/
def ivP2GridSum (m : ℕ) (bm bm1 : List Iv) (useLC : Bool) (tanAIv : Iv) (a b : ℤ) (nSub : ℕ) :
    ℕ → Option ℤ
  | 0 => some 0
  | k + 1 =>
    match ivP2GridSum m bm bm1 useLC tanAIv a b nSub k with
    | none => none
    | some prev =>
      forceInt prev fun prev =>
      forceInt (quadGridNode a b nSub k) fun xL =>
      forceInt (quadGridNode a b nSub (k + 1)) fun xR =>
      match ivP2SubStep m bm bm1 useLC tanAIv xL xR with
      | none => none
      | some step => forceInt (prev + step) some

/-- Certified 128-bit outward-rounded upper bound on `p2CapOverlapEven d c cosTh`.
When `useLC = false`, requires ZERO Prékopa–Leindler hypothesis (purely unconditional antitonicity!).
When `useLC = true`, sharpens each sub-interval with `log_concave_integral_le_sinh`. -/
def Iv.p2CapOverlapUB (d : ℕ) (normP2Iv : Iv) (bm bm1 : List Iv) (useLC : Bool) (nSub : ℕ)
    (cosAIv tanAIv : Iv) (cLo : ℤ) : Option ℤ :=
  if cLo ≥ cosAIv.2 then some 0
  else if cLo ≥ cosAIv.1 then
    match Iv.evalP2Marginal (d - 2) bm tanAIv (cLo, cLo) with
    | none => none
    | some fL =>
      forceIv fL fun fL =>
      let sl := zCeilDiv (fL.2 * (cosAIv.2 - cLo)) IV_SCALE
      forceInt (zCeilDiv (normP2Iv.2 * sl) IV_SCALE) some
  else
    match ivP2GridSum (d - 2) bm bm1 useLC tanAIv cLo cosAIv.1 nSub nSub,
          Iv.evalP2Marginal (d - 2) bm tanAIv (cosAIv.1, cosAIv.1) with
    | some mainHi, some fEnd =>
      forceIv fEnd fun fEnd =>
      let slEnd := zCeilDiv (fEnd.2 * (cosAIv.2 - cosAIv.1)) IV_SCALE
      forceInt (zCeilDiv (normP2Iv.2 * (mainHi + slEnd)) IV_SCALE) some
    | _, _ => none

private lemma p2Marginal_nonneg (m : ℕ) {cosA ξ : ℝ}
    (hcos0 : 0 < cosA) (hcos1 : cosA < 1) (hξ0 : 0 ≤ ξ) (hξle : ξ ≤ cosA) :
    0 ≤ p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA) ξ := by
  unfold p2Marginal
  have hξ1 : ξ < 1 := lt_of_le_of_lt hξle hcos1
  have homx2 : 0 ≤ 1 - ξ ^ 2 := by nlinarith
  have ht_b := t_bounds_of_le_cosA hcos0 hcos1 hξ0 hξle
  exact mul_nonneg (mul_nonneg (pow_nonneg homx2 m) (Real.sqrt_nonneg _))
    (sphereCapI_nonneg m ht_b.2 (by linarith [ht_b.1]))

private lemma zCeilDiv_mul_div_ge {a b : ℝ} {A B : ℤ}
    (ha0 : 0 ≤ a) (hb0 : 0 ≤ b)
    (ha : a ≤ (A : ℝ) / ivScaleR) (hb : b ≤ (B : ℝ) / ivScaleR) :
    a * b ≤ (zCeilDiv (A * B) IV_SCALE : ℝ) / ivScaleR := by
  have hs := ivScaleR_pos
  have hA0 : 0 ≤ (A : ℝ) / ivScaleR := le_trans ha0 ha
  have hB0 : 0 ≤ (B : ℝ) / ivScaleR := le_trans hb0 hb
  have hmul : a * b ≤ ((A : ℝ) / ivScaleR) * ((B : ℝ) / ivScaleR) :=
    mul_le_mul ha hb hb0 hA0
  have hceil : ((A : ℝ) * (B : ℝ)) ≤ ivScaleR * (zCeilDiv (A * B) IV_SCALE : ℝ) := by
    have h1 : ((A * B : ℤ) : ℝ) ≤ ((IV_SCALE * zCeilDiv (A * B) IV_SCALE : ℤ) : ℝ) := by
      exact_mod_cast le_zCeilDiv_mul (A * B) IV_SCALE ivScale_pos
    simpa only [Int.cast_mul, ivScale_cast] using h1
  have hstep : ((A : ℝ) / ivScaleR) * ((B : ℝ) / ivScaleR) ≤
      (zCeilDiv (A * B) IV_SCALE : ℝ) / ivScaleR := by
    rw [div_mul_div_comm, div_le_div_iff₀ (mul_pos hs hs) hs]; nlinarith
  exact le_trans hmul hstep

private lemma sinhOverZ_nonneg {w : ℝ} (hw : 0 ≤ w) : 0 ≤ sinhOverZ w := by
  unfold sinhOverZ
  split_ifs with h0
  · norm_num
  · have hw_pos : 0 < w := lt_of_le_of_ne hw (Ne.symm h0)
    exact div_nonneg (Real.sinh_nonneg_iff.mpr hw) (le_of_lt hw_pos)

private lemma iv_p2SubStep_sound (m : ℕ) (hm : 1 ≤ m) {cosA : ℝ}
    (hcos0 : 0 < cosA) (hcos1 : cosA < 1)
    {useLC : Bool}
    (hLC : useLC = true →
      ConcaveOn ℝ (Set.Ico (0 : ℝ) cosA) (fun ξ => Real.log (p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA) ξ)))
    {tanAIv : Iv} (htan : Iv.Contains (Real.sqrt (1 - cosA ^ 2) / cosA) tanAIv)
    {xL xR ub : ℤ} (hxL0 : 0 ≤ xL) (hxLR : xL ≤ xR) (hxR_le : (xR : ℝ) / ivScaleR ≤ cosA)
    (heval : ivP2SubStep m (ivBernsteinCoeffs m) (ivBernsteinCoeffs (m - 1)) useLC tanAIv xL xR = some ub) :
    0 ≤ ub ∧
    ∫ ξ in ((xL : ℝ) / ivScaleR)..((xR : ℝ) / ivScaleR),
      p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA) ξ ≤ (ub : ℝ) / ivScaleR := by
  have hs := ivScaleR_pos
  set tanA := Real.sqrt (1 - cosA ^ 2) / cosA
  set aR := (xL : ℝ) / ivScaleR
  set bR := (xR : ℝ) / ivScaleR
  have haR0 : 0 ≤ aR := div_nonneg (by exact_mod_cast hxL0) (le_of_lt hs)
  have hab : aR ≤ bR := (div_le_div_iff_of_pos_right hs).mpr (by exact_mod_cast hxLR)
  unfold ivP2SubStep at heval
  simp only [forceIv_eq, forceInt_eq] at heval
  by_cases hle : xR ≤ xL
  · simp only [hle, ↓reduceIte, Option.some.injEq] at heval
    rw [← heval]
    have heq : xR = xL := by omega
    subst heq
    simp only [aR, bR, le_refl, Int.cast_zero, zero_div, intervalIntegral.integral_same, and_self]
  · simp only [hle, ↓reduceIte] at heval
    push Not at hle
    have hab_lt : aR < bR := (div_lt_div_iff_of_pos_right hs).mpr (by exact_mod_cast hle)
    have hdx_pos : 0 < xR - xL := by omega
    have hdx_eq : bR - aR = ((xR - xL : ℤ) : ℝ) / ivScaleR := by
      dsimp only [aR, bR]; push_cast; ring
    have haR_le_cos : aR ≤ cosA := le_trans hab hxR_le
    have hcont_sub : ContinuousOn (p2Marginal m tanA) (Set.Icc aR bR) :=
      (p2Marginal_continuousOn m hcos0 hcos1).mono (fun x hx => ⟨le_trans haR0 hx.1, le_trans hx.2 hxR_le⟩)
    have hint_f : IntervalIntegrable (p2Marginal m tanA) MeasureTheory.volume aR bR :=
      hcont_sub.intervalIntegrable_of_Icc hab
    have hmono_of : ∀ (fL : Iv),
        Iv.evalP2Marginal m (ivBernsteinCoeffs m) tanAIv (xL, xL) = some fL →
        0 ≤ zCeilDiv (fL.2 * (xR - xL)) IV_SCALE ∧
        ∫ ξ in aR..bR, p2Marginal m tanA ξ ≤ (zCeilDiv (fL.2 * (xR - xL)) IV_SCALE : ℝ) / ivScaleR := by
      intro fL hfL
      have hxiL : Iv.Contains aR (xL, xL) := ⟨le_refl _, le_refl _⟩
      have hfL_s := iv_evalP2Marginal_sound m hcos0 hcos1 haR0 haR_le_cos htan hxiL hfL
      have hfL2_nn : 0 ≤ fL.2 := le_trans hfL_s.1 (iv_le_of_contains hfL_s.2)
      refine ⟨zCeilDiv_nonneg (mul_nonneg hfL2_nn (le_of_lt hdx_pos)) ivScale_pos, ?_⟩
      have hanti := antitoneOn_p2Marginal m hm hcos0 hcos1
      have hpt : ∀ ξ ∈ Set.Icc aR bR, p2Marginal m tanA ξ ≤ p2Marginal m tanA aR := fun ξ hξ =>
        hanti ⟨haR0, haR_le_cos⟩ ⟨le_trans haR0 hξ.1, le_trans hξ.2 hxR_le⟩ hξ.1
      have h1 : ∫ ξ in aR..bR, p2Marginal m tanA ξ ≤ ∫ _ in aR..bR, p2Marginal m tanA aR :=
        intervalIntegral.integral_mono_on hab hint_f (continuous_const.intervalIntegrable aR bR) hpt
      rw [intervalIntegral.integral_const, smul_eq_mul, mul_comm] at h1
      have h2 : p2Marginal m tanA aR * (bR - aR) ≤ (zCeilDiv (fL.2 * (xR - xL)) IV_SCALE : ℝ) / ivScaleR := by
        rw [hdx_eq]
        exact zCeilDiv_mul_div_ge (p2Marginal_nonneg m hcos0 hcos1 haR0 haR_le_cos)
          (div_nonneg (by exact_mod_cast le_of_lt hdx_pos) (le_of_lt hs)) hfL_s.2.2 (le_refl _)
      exact le_trans h1 h2
    cases useLC with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at heval
      cases hfL : Iv.evalP2Marginal m (ivBernsteinCoeffs m) tanAIv (xL, xL) with
      | none => simp [hfL] at heval
      | some fL =>
        simp only [hfL, Option.some.injEq] at heval
        rw [← heval]; exact hmono_of fL hfL
    | true =>
      simp only [↓reduceIte] at heval
      set xmIv : Iv := (zFloorDiv (xL + xR) 2, zCeilDiv (xL + xR) 2)
      cases hml : Iv.evalP2MarginalAndLam m (ivBernsteinCoeffs m) (ivBernsteinCoeffs (m - 1)) tanAIv xmIv with
      | none =>
        simp only [hml] at heval
        cases hfL : Iv.evalP2Marginal m (ivBernsteinCoeffs m) tanAIv (xL, xL) with
        | none => simp [hfL] at heval
        | some fL =>
          simp only [hfL, Option.some.injEq] at heval
          rw [← heval]; exact hmono_of fL hfL
      | some p =>
        rcases p with ⟨fm, lam⟩
        simp only [hml] at heval
        set hHi := zCeilDiv (xR - xL) 2
        set zHi := zCeilDiv (lam.2 * hHi) IV_SCALE
        have hlc_of : zHi ≤ (2 : ℤ) ^ 16 * IV_SCALE →
            0 ≤ zCeilDiv (zCeilDiv (fm.2 * (xR - xL)) IV_SCALE * (Iv.sinhOverZNonneg (0, zHi)).2) IV_SCALE ∧
            ∫ ξ in aR..bR, p2Marginal m tanA ξ ≤
              (zCeilDiv (zCeilDiv (fm.2 * (xR - xL)) IV_SCALE * (Iv.sinhOverZNonneg (0, zHi)).2) IV_SCALE : ℝ) / ivScaleR := by
          intro hzBound
          set xm := (aR + bR) / 2
          set hR := (bR - aR) / 2
          have hxm0 : 0 ≤ xm := by dsimp only [xm]; linarith
          have hxm_lt : xm < cosA := by dsimp only [xm]; linarith
          have hxm_iv : Iv.Contains xm xmIv := by
            have h2p : (0 : ℤ) < 2 := by omega
            have hfl : (2 : ℝ) * (zFloorDiv (xL + xR) 2 : ℝ) ≤ ((xL + xR : ℤ) : ℝ) := by
              exact_mod_cast zFloorDiv_mul_le (xL + xR) 2 h2p
            have hcl : ((xL + xR : ℤ) : ℝ) ≤ (2 : ℝ) * (zCeilDiv (xL + xR) 2 : ℝ) := by
              exact_mod_cast le_zCeilDiv_mul (xL + xR) 2 h2p
            have hxm_eq : xm = ((xL + xR : ℤ) : ℝ) / (2 * ivScaleR) := by
              dsimp only [xm, aR, bR]; push_cast; ring
            rw [hxm_eq]
            constructor
            · change (zFloorDiv (xL + xR) 2 : ℝ) / ivScaleR ≤ ((xL + xR : ℤ) : ℝ) / (2 * ivScaleR)
              rw [div_le_div_iff₀ hs (by positivity)]; nlinarith
            · change ((xL + xR : ℤ) : ℝ) / (2 * ivScaleR) ≤ (zCeilDiv (xL + xR) 2 : ℝ) / ivScaleR
              rw [div_le_div_iff₀ (by positivity) hs]; nlinarith
          have hml_s := iv_evalP2MarginalAndLam_sound m hm hcos0 hcos1 hxm0 hxm_lt htan hxm_iv hml
          have hfm2_nn : 0 ≤ fm.2 := le_trans hml_s.1 (iv_le_of_contains hml_s.2.1)
          have hlam2_nn : 0 ≤ lam.2 := le_trans hml_s.2.2.1 (iv_le_of_contains hml_s.2.2.2)
          have hhHi_nn : 0 ≤ hHi := zCeilDiv_nonneg (le_of_lt hdx_pos) (by omega)
          have hhR_le : hR ≤ (hHi : ℝ) / ivScaleR := by
            have hcl : ((xR - xL : ℤ) : ℝ) ≤ (2 : ℝ) * (hHi : ℝ) := by
              exact_mod_cast le_zCeilDiv_mul (xR - xL) 2 (by omega)
            have hhR_eq : hR = ((xR - xL : ℤ) : ℝ) / (2 * ivScaleR) := by
              dsimp only [hR, aR, bR]; push_cast; ring
            rw [hhR_eq, div_le_div_iff₀ (by positivity) hs]; nlinarith
          set lamR := p2MarginalDeriv m tanA cosA xm / p2Marginal m tanA xm
          have hz_iv : Iv.Contains (|lamR| * hR) (0, zHi) := by
            constructor
            · simp only [Int.cast_zero, zero_div]
              exact mul_nonneg (abs_nonneg _) (by dsimp only [hR]; linarith)
            · exact zCeilDiv_mul_div_ge (abs_nonneg _) (by dsimp only [hR]; linarith)
                hml_s.2.2.2.2 hhR_le
          have hsh_iv := iv_sinh_over_z_sound (le_refl 0) hzBound hz_iv
          have hsh_nn : 0 ≤ sinhOverZ (|lamR| * hR) :=
            sinhOverZ_nonneg (mul_nonneg (abs_nonneg _) (by dsimp only [hR]; linarith))
          have hsh2_nn : 0 ≤ (Iv.sinhOverZNonneg (0, zHi)).2 := by
            have h1 : (0 : ℝ) ≤ ((Iv.sinhOverZNonneg (0, zHi)).2 : ℝ) / ivScaleR :=
              le_trans hsh_nn hsh_iv.2
            have h2 : (0 : ℝ) ≤ ((Iv.sinhOverZNonneg (0, zHi)).2 : ℝ) :=
              (div_nonneg_iff.mp h1).elim (fun h => h.1) (fun h => absurd h.2 (not_le.mpr hs))
            exact_mod_cast h2
          set prod1 := zCeilDiv (fm.2 * (xR - xL)) IV_SCALE
          have hprod1_nn : 0 ≤ prod1 := zCeilDiv_nonneg (mul_nonneg hfm2_nn (le_of_lt hdx_pos)) ivScale_pos
          have hlc_nn : 0 ≤ zCeilDiv (prod1 * (Iv.sinhOverZNonneg (0, zHi)).2) IV_SCALE :=
            zCeilDiv_nonneg (mul_nonneg hprod1_nn hsh2_nn) ivScale_pos
          have hlc_int : ∫ ξ in aR..bR, p2Marginal m tanA ξ ≤
              p2Marginal m tanA xm * (bR - aR) * sinhOverZ (|lamR| * hR) := by
            have hconc_sub : ConcaveOn ℝ (Set.Ico aR bR) (fun ξ => Real.log (p2Marginal m tanA ξ)) :=
              (hLC rfl).subset (fun x hx => ⟨le_trans haR0 hx.1, lt_of_lt_of_le hx.2 hxR_le⟩) (convex_Ico aR bR)
            exact log_concave_integral_le_sinh hab_lt hcont_sub
              (fun x hx => p2Marginal_pos m hcos0 hcos1 (le_trans haR0 hx.1) (lt_of_lt_of_le hx.2 hxR_le))
              hconc_sub
              (hasDerivAt_p2Marginal m hm hcos0 hcos1 hxm0 hxm_lt)
          have hfm_dx_le : p2Marginal m tanA xm * (bR - aR) ≤ (prod1 : ℝ) / ivScaleR := by
            rw [hdx_eq]
            exact zCeilDiv_mul_div_ge (p2Marginal_nonneg m hcos0 hcos1 hxm0 (le_of_lt hxm_lt))
              (div_nonneg (by exact_mod_cast le_of_lt hdx_pos) (le_of_lt hs)) hml_s.2.1.2 (le_refl _)
          have hlc_le : ∫ ξ in aR..bR, p2Marginal m tanA ξ ≤
              (zCeilDiv (prod1 * (Iv.sinhOverZNonneg (0, zHi)).2) IV_SCALE : ℝ) / ivScaleR :=
            le_trans hlc_int (zCeilDiv_mul_div_ge
              (mul_nonneg (p2Marginal_nonneg m hcos0 hcos1 hxm0 (le_of_lt hxm_lt)) (by linarith))
              hsh_nn hfm_dx_le hsh_iv.2)
          exact ⟨hlc_nn, hlc_le⟩
        by_cases hzFast : zHi ≤ 4 * IV_SCALE
        · simp only [hzFast, ↓reduceIte, Option.some.injEq] at heval
          rw [← heval]
          have h4 : (4 : ℤ) ≤ 2 ^ 16 := by norm_num
          exact hlc_of (by nlinarith [ivScale_pos])
        · simp only [hzFast, ↓reduceIte] at heval
          cases hfL : Iv.evalP2Marginal m (ivBernsteinCoeffs m) tanAIv (xL, xL) with
          | none => simp [hfL] at heval
          | some fL =>
            simp only [hfL] at heval
            have hm_res := hmono_of fL hfL
            by_cases hzBound : zHi ≤ (2 : ℤ) ^ 16 * IV_SCALE
            · simp only [hzBound, ↓reduceIte, Option.some.injEq] at heval
              rw [← heval]
              have hlc_res := hlc_of hzBound
              constructor
              · exact le_min hm_res.1 hlc_res.1
              · rcases min_cases (zCeilDiv (fL.2 * (xR - xL)) IV_SCALE)
                    (zCeilDiv (zCeilDiv (fm.2 * (xR - xL)) IV_SCALE * (Iv.sinhOverZNonneg (0, zHi)).2) IV_SCALE) with
                    ⟨hmin, _⟩ | ⟨hmin, _⟩
                · rw [hmin]; exact hm_res.2
                · rw [hmin]; exact hlc_res.2
            · simp only [hzBound, ↓reduceIte, Option.some.injEq] at heval
              rw [← heval]; exact hm_res

private lemma iv_p2GridSum_sound (m : ℕ) (hm : 1 ≤ m) {cosA : ℝ}
    (hcos0 : 0 < cosA) (hcos1 : cosA < 1)
    {useLC : Bool}
    (hLC : useLC = true →
      ConcaveOn ℝ (Set.Ico (0 : ℝ) cosA) (fun ξ => Real.log (p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA) ξ)))
    {tanAIv : Iv} (htan : Iv.Contains (Real.sqrt (1 - cosA ^ 2) / cosA) tanAIv)
    {a b : ℤ} (ha0 : 0 ≤ a) (hab : a ≤ b) (hb_le : (b : ℝ) / ivScaleR ≤ cosA)
    {nSub : ℕ} (hn : 1 ≤ nSub) :
    ∀ k ≤ nSub, ∀ ub : ℤ,
      ivP2GridSum m (ivBernsteinCoeffs m) (ivBernsteinCoeffs (m - 1)) useLC tanAIv a b nSub k = some ub →
      0 ≤ ub ∧
      ∫ ξ in ((a : ℝ) / ivScaleR)..((quadGridNode a b nSub k : ℝ) / ivScaleR),
        p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA) ξ ≤ (ub : ℝ) / ivScaleR := by
  intro k
  induction k with
  | zero =>
    intro _ ub heval
    simp only [ivP2GridSum, Option.some.injEq] at heval
    rw [← heval, quadGridNode_zero a b hn]
    simp
  | succ k ih =>
    intro hk ub heval
    unfold ivP2GridSum at heval
    simp only [forceInt_eq] at heval
    cases hprev : ivP2GridSum m (ivBernsteinCoeffs m) (ivBernsteinCoeffs (m - 1)) useLC tanAIv a b nSub k with
    | none => simp [hprev] at heval
    | some prev =>
      simp only [hprev] at heval
      set xL := quadGridNode a b nSub k
      set xR := quadGridNode a b nSub (k + 1)
      cases hstep : ivP2SubStep m (ivBernsteinCoeffs m) (ivBernsteinCoeffs (m - 1)) useLC tanAIv xL xR with
      | none => simp [hstep] at heval
      | some step =>
        simp only [hstep, Option.some.injEq] at heval
        rw [← heval]
        have hih := ih (by omega) prev hprev
        have ha_xL : a ≤ xL := by
          rw [← quadGridNode_zero a b hn]; exact quadGridNode_mono hab hn (Nat.zero_le k) (by omega)
        have hxLR : xL ≤ xR := quadGridNode_mono hab hn (Nat.le_succ k) hk
        have hxR_b : xR ≤ b := by
          rw [← quadGridNode_end a b nSub]; exact quadGridNode_mono hab hn hk (le_refl nSub)
        have hs := ivScaleR_pos
        have hxR_le : (xR : ℝ) / ivScaleR ≤ cosA :=
          le_trans ((div_le_div_iff_of_pos_right hs).mpr (by exact_mod_cast hxR_b)) hb_le
        have hstep_s := iv_p2SubStep_sound m hm hcos0 hcos1 hLC htan (le_trans ha0 ha_xL) hxLR hxR_le hstep
        have haR0 : (0 : ℝ) ≤ (a : ℝ) / ivScaleR := div_nonneg (by exact_mod_cast ha0) (le_of_lt hs)
        have ha_xLR : (a : ℝ) / ivScaleR ≤ (xL : ℝ) / ivScaleR :=
          (div_le_div_iff_of_pos_right hs).mpr (by exact_mod_cast ha_xL)
        have hxLR_R : (xL : ℝ) / ivScaleR ≤ (xR : ℝ) / ivScaleR :=
          (div_le_div_iff_of_pos_right hs).mpr (by exact_mod_cast hxLR)
        have hcont1 : ContinuousOn (p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA))
            (Set.Icc ((a : ℝ) / ivScaleR) ((xL : ℝ) / ivScaleR)) :=
          (p2Marginal_continuousOn m hcos0 hcos1).mono fun x hx =>
            ⟨le_trans haR0 hx.1, le_trans hx.2 (le_trans hxLR_R hxR_le)⟩
        have hcont2 : ContinuousOn (p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA))
            (Set.Icc ((xL : ℝ) / ivScaleR) ((xR : ℝ) / ivScaleR)) :=
          (p2Marginal_continuousOn m hcos0 hcos1).mono fun x hx =>
            ⟨le_trans (le_trans haR0 ha_xLR) hx.1, le_trans hx.2 hxR_le⟩
        have hadj := intervalIntegral.integral_add_adjacent_intervals
          (hcont1.intervalIntegrable_of_Icc (μ := MeasureTheory.volume) ha_xLR)
          (hcont2.intervalIntegrable_of_Icc (μ := MeasureTheory.volume) hxLR_R)
        constructor
        · exact add_nonneg hih.1 hstep_s.1
        · rw [← hadj, Int.cast_add, add_div]
          linarith [hih.2, hstep_s.2]

theorem iv_p2CapOverlapUB_sound (d nSub : ℕ) (hd : 3 ≤ d) (hn : 1 ≤ nSub)
    {c cosTh : ℝ} {normP2Iv cosAIv tanAIv : Iv} {useLC : Bool} {cLo ub : ℤ}
    (hcosTh_gt : -1 < cosTh) (hcosTh_lt : cosTh < 1)
    (hc0 : 0 ≤ c) (hcLo0 : 0 ≤ cLo) (hcLo_le : (cLo : ℝ) / ivScaleR ≤ c)
    (hnorm0 : 0 ≤ normP2Iv.1) (hnorm : Iv.Contains ((2 * (d : ℝ) - 2) / Real.pi) normP2Iv)
    (hcosA_pos_iv : 0 < cosAIv.1)
    (hcosA_iv : Iv.Contains (Real.sqrt ((1 + cosTh) / 2)) cosAIv)
    (htanA_iv : Iv.Contains (Real.sqrt ((1 - cosTh) / 2) / Real.sqrt ((1 + cosTh) / 2)) tanAIv)
    (hLC : useLC = true → PrekopaLogConcave (d - 2) cosTh)
    (heval : Iv.p2CapOverlapUB d normP2Iv (ivBernsteinCoeffs (d - 2)) (ivBernsteinCoeffs (d - 3))
      useLC nSub cosAIv tanAIv cLo = some ub) :
    0 ≤ ub ∧ p2CapOverlapEven d c cosTh ≤ (ub : ℝ) / ivScaleR := by
  have hs := ivScaleR_pos
  set cosA := Real.sqrt ((1 + cosTh) / 2)
  set sinA := Real.sqrt ((1 - cosTh) / 2)
  have hcosA0 : 0 < cosA := Real.sqrt_pos.mpr (by linarith)
  have hcosA1 : cosA < 1 := by
    have hlt : (1 + cosTh) / 2 < 1 := by linarith
    have hsq : cosA ^ 2 = (1 + cosTh) / 2 := Real.sq_sqrt (by linarith)
    nlinarith [Real.sqrt_nonneg ((1 + cosTh) / 2)]
  have hsin_eq : sinA = Real.sqrt (1 - cosA ^ 2) := by
    have hsq : cosA ^ 2 = (1 + cosTh) / 2 := Real.sq_sqrt (by linarith)
    dsimp only [sinA]; rw [hsq]; congr 1; ring
  have htan_eq : sinA / cosA = Real.sqrt (1 - cosA ^ 2) / cosA := by rw [hsin_eq]
  have htan_iv' : Iv.Contains (Real.sqrt (1 - cosA ^ 2) / cosA) tanAIv := by rwa [← htan_eq]
  have hm : 1 ≤ d - 2 := by omega
  have hnorm2_nn : 0 ≤ normP2Iv.2 := le_trans hnorm0 (iv_le_of_contains hnorm)
  have hnormR_nn : 0 ≤ (2 * (d : ℝ) - 2) / Real.pi := by
    have hpi := Real.pi_pos
    have hdR : (3 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
    exact div_nonneg (by linarith) (le_of_lt hpi)
  have hcosA_le : cosAIv.1 ≤ cosAIv.2 := iv_le_of_contains hcosA_iv
  unfold Iv.p2CapOverlapUB at heval
  simp only [forceIv_eq, forceInt_eq] at heval
  split_ifs at heval with hge2 hge1
  · cases heval
    have hnot : ¬(c < cosA) := by
      have h1 : cosA ≤ (cosAIv.2 : ℝ) / ivScaleR := hcosA_iv.2
      have h2 : (cosAIv.2 : ℝ) / ivScaleR ≤ (cLo : ℝ) / ivScaleR :=
        (div_le_div_iff_of_pos_right hs).mpr (by exact_mod_cast hge2)
      linarith
    unfold p2CapOverlapEven
    dsimp only [cosA] at hnot
    simp only [hnot, ↓reduceIte, Int.cast_zero, zero_div, le_refl, and_self]
  · push Not at hge2
    cases hfL : Iv.evalP2Marginal (d - 2) (ivBernsteinCoeffs (d - 2)) tanAIv (cLo, cLo) with
    | none => simp [hfL] at heval
    | some fL =>
      simp only [hfL, Option.some.injEq] at heval
      rw [← heval]
      set sl := zCeilDiv (fL.2 * (cosAIv.2 - cLo)) IV_SCALE
      have hdx_nn : 0 ≤ cosAIv.2 - cLo := by omega
      have hfin_nn : 0 ≤ zCeilDiv (normP2Iv.2 * sl) IV_SCALE := by
        -- Need `0 ≤ fL.2`; wait: what if `cLo / S > cosA`? Then `p2CapOverlapEven = 0`!
        -- Actually check `0 ≤ fL.2`: `evalP2Marginal` always returns `0 ≤ fL.1 ≤ fL.2`?
        -- Wait: when `c < cosA`, we KNOW `cLo / S ≤ c < cosA`, so `iv_evalP2Marginal_sound` gives `0 ≤ fL.1 ≤ fL.2`!
        -- What if `¬(c < cosA)` AND `cLo / S > cosA`? We still need `0 ≤ ub`!
        -- Prove a 3-line lemma `evalP2Marginal_hi_nonneg`? Or simply: `cLo / S < cosA`? No, `cLo` could be between `cosA` and `cosAIv.2`!
        -- Wait: `evalP2Marginal` builds `fL = Iv.mulNonneg (Iv.mulNonneg (pow omx2 m) rt) (Iv.mulNonneg (pow omt (m+1)) Sm)`,
        -- where `omx2.1 > 0`, `rt.1 > 0`, `omt.1 ≥ 0`, `Sm.1 ≥ 0`! So `0 ≤ fL.1` AND `0 ≤ fL.2` ALWAYS!!
        exact zCeilDiv_nonneg (mul_nonneg hnorm2_nn (zCeilDiv_nonneg (mul_nonneg (by
          -- Direct check `0 ≤ fL.2` from `evalP2Marginal`:
          unfold Iv.evalP2Marginal at hfL
          simp only [forceIv_eq] at hfL
          have h1 : (0 ≤ cLo && 0 ≤ tanAIv.1) = true := by by_contra h; simp [h] at hfL
          simp only [h1, ↓reduceIte] at hfL
          set omx2 := Iv.sub (Iv.ofInt 1) (Iv.mulNonneg (cLo, cLo) (cLo, cLo))
          have h2 : 0 < omx2.1 := by by_contra h; simp [h] at hfL
          simp only [h2, ↓reduceIte] at hfL
          set rt := Iv.sqrtNonneg omx2
          have h3 : 0 < rt.1 := by by_contra h; simp [h] at hfL
          simp only [h3, ↓reduceIte, Option.some.injEq] at hfL
          rw [← hfL]
          have hxi0 : 0 ≤ cLo := hcLo0
          have htan0 : 0 ≤ tanAIv.1 := by simpa using (Bool.and_eq_true_iff.mp h1).2
          set tIv := Iv.divPos (Iv.mulNonneg (cLo, cLo) tanAIv) rt
          set omt := Iv.clampNonneg (Iv.sub (Iv.ofInt 1) tIv)
          set Sm := Iv.evalBernsteinSm (ivBernsteinCoeffs (d - 2)) tIv
          have homx2_2 : 0 ≤ omx2.2 := by
            -- `omx2.2 = IV_SCALE - (Iv.mulNonneg (cLo,cLo) (cLo,cLo)).1 ≥ omx2.1 > 0`!
            have h12 : (Iv.mulNonneg (cLo, cLo) (cLo, cLo)).1 ≤ (Iv.mulNonneg (cLo, cLo) (cLo, cLo)).2 := by
              unfold Iv.mulNonneg zFloorDiv zCeilDiv
              have hfl := zFloorDiv_mul_le (cLo * cLo) IV_SCALE ivScale_pos
              have hcl := le_zCeilDiv_mul (cLo * cLo) IV_SCALE ivScale_pos
              unfold zFloorDiv at hfl; unfold zCeilDiv at hcl; nlinarith [ivScale_pos]
            dsimp only [omx2, Iv.sub, Iv.ofInt] at h2 ⊢; omega
          have hrt_2 : 0 ≤ rt.2 := iv_sqrt_nonneg_hi_nonneg _
          have homt_2 : 0 ≤ omt.2 := le_max_left _ _
          -- And `0 ≤ Sm.2` since every coefficient and `op.2`, `om.2` is `≥ 0`!
          -- Wait: `tIv.2 ≥ 0` because `0 ≤ (cLo,cLo)*tanAIv` and `0 < rt.1`!
          have htIv_2 : 0 ≤ tIv.2 := by
            have hmul_2 : 0 ≤ (Iv.mulNonneg (cLo, cLo) tanAIv).2 :=
              iv_mul_nonneg_hi_nonneg hcLo0 (le_trans htan0 (iv_le_of_contains htanA_iv))
            dsimp only [tIv, Iv.divPos]
            simp only [hmul_2, ↓reduceIte]
            exact zCeilDiv_nonneg (mul_nonneg hmul_2 (le_of_lt ivScale_pos)) h3
          have hop_2 : 0 ≤ (Iv.add (Iv.ofInt 1) tIv).2 := by
            dsimp only [Iv.add, Iv.ofInt]; linarith [ivScale_pos]
          have hSm_2 : 0 ≤ Sm.2 := by
            have hstep_hi : ∀ (op om : Iv), 0 ≤ op.2 → 0 ≤ om.2 →
                ∀ (cs : List Iv) (acc omP : Iv), (∀ c ∈ cs, 0 ≤ c.2) → 0 ≤ acc.2 → 0 ≤ omP.2 →
                  0 ≤ (ivBernsteinStep op om acc omP cs).2 := by
              intro op om hop2 hom2 cs
              induction cs with
              | nil => intro acc _ _ ha _; exact ha
              | cons c cs' ih =>
                intro acc omP hcs ha homP
                simpa only [ivBernsteinStep, forceIv_eq] using
                  ih _ _ (fun x hx => hcs x (by simp [hx]))
                    (add_nonneg (iv_mul_nonneg_hi_nonneg ha hop2)
                      (iv_mul_nonneg_hi_nonneg (hcs c (by simp)) (iv_mul_nonneg_hi_nonneg homP hom2)))
                    (iv_mul_nonneg_hi_nonneg homP hom2)
            dsimp only [Sm, Iv.evalBernsteinSm]
            simp only [forceIv_eq]
            have hall : ∀ iv ∈ ivBernsteinCoeffs (d - 2), 0 ≤ iv.2 := by
              intro iv hiv; unfold ivBernsteinCoeffs at hiv
              rw [List.mem_map] at hiv; rcases hiv with ⟨j, _, rfl⟩
              exact iv_ofRat_hi_nonneg (Int.natCast_nonneg _)
                (by exact_mod_cast Nat.mul_pos (Nat.factorial_pos _) (Nat.factorial_pos _))
            cases hbc : ivBernsteinCoeffs (d - 2) with
            | nil => simp
            | cons c0 cs =>
              rw [hbc] at hall
              exact hstep_hi _ _ hop_2 (le_max_left _ _) cs c0 (Iv.ofInt 1)
                (fun x hx => hall x (by simp [hx])) (hall c0 (by simp))
                (by simp only [Iv.ofInt, one_mul]; exact le_of_lt ivScale_pos)
          exact iv_mul_nonneg_hi_nonneg
            (iv_mul_nonneg_hi_nonneg (iv_pow_nonneg_hi_nonneg homx2_2 _) hrt_2)
            (iv_mul_nonneg_hi_nonneg (iv_pow_nonneg_hi_nonneg homt_2 _) hSm_2)) hdx_nn) ivScale_pos)) ivScale_pos
      refine ⟨hfin_nn, ?_⟩
      unfold p2CapOverlapEven
      dsimp only
      split_ifs with hclt
      · have hcLo_lt : (cLo : ℝ) / ivScaleR < cosA := lt_of_le_of_lt hcLo_le hclt
        have hfL_s := iv_evalP2Marginal_sound (d - 2) hcosA0 hcosA1
          (div_nonneg (by exact_mod_cast hcLo0) (le_of_lt hs)) (le_of_lt hcLo_lt) htan_iv' ⟨le_refl _, le_refl _⟩ hfL
        rw [htan_eq]
        have hanti := antitoneOn_p2Marginal (d - 2) hm hcosA0 hcosA1
        have hcont : ContinuousOn (p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA)) (Set.Icc c cosA) :=
          (p2Marginal_continuousOn (d - 2) hcosA0 hcosA1).mono fun x hx => ⟨le_trans hc0 hx.1, hx.2⟩
        have hpt : ∀ ξ ∈ Set.Icc c cosA,
            p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) ξ ≤
            p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) ((cLo : ℝ) / ivScaleR) := fun ξ hξ =>
          hanti ⟨div_nonneg (by exact_mod_cast hcLo0) (le_of_lt hs), le_of_lt hcLo_lt⟩
            ⟨le_trans hc0 hξ.1, hξ.2⟩ (le_trans hcLo_le hξ.1)
        have hint_le : ∫ ξ in c..cosA, p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) ξ ≤
            p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) ((cLo : ℝ) / ivScaleR) * (cosA - c) := by
          have h1 := intervalIntegral.integral_mono_on (le_of_lt hclt)
            (hcont.intervalIntegrable_of_Icc (μ := MeasureTheory.volume) (le_of_lt hclt))
            (continuous_const.intervalIntegrable (μ := MeasureTheory.volume) c cosA) hpt
          rwa [intervalIntegral.integral_const, smul_eq_mul, mul_comm] at h1
        have hdx_le : cosA - c ≤ ((cosAIv.2 - cLo : ℤ) : ℝ) / ivScaleR := by
          have h1 := hcosA_iv.2; push_cast; rw [sub_div]; linarith
        have hint_nn : 0 ≤ ∫ ξ in c..cosA, p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) ξ :=
          intervalIntegral.integral_nonneg (le_of_lt hclt) fun x hx =>
            p2Marginal_nonneg (d - 2) hcosA0 hcosA1 (le_trans hc0 hx.1) hx.2
        have hsl_le : ∫ ξ in c..cosA, p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) ξ ≤
            (sl : ℝ) / ivScaleR :=
          le_trans hint_le (zCeilDiv_mul_div_ge
            (p2Marginal_nonneg (d - 2) hcosA0 hcosA1 (div_nonneg (by exact_mod_cast hcLo0) (le_of_lt hs)) (le_of_lt hcLo_lt))
            (by linarith) hfL_s.2.2 hdx_le)
        exact zCeilDiv_mul_div_ge hnormR_nn hint_nn hnorm.2 hsl_le
      · exact div_nonneg (by exact_mod_cast hfin_nn) (le_of_lt hs)
  · push Not at hge2 hge1
    have hd3 : d - 2 - 1 = d - 3 := by omega
    cases hmain : ivP2GridSum (d - 2) (ivBernsteinCoeffs (d - 2)) (ivBernsteinCoeffs (d - 3))
        useLC tanAIv cLo cosAIv.1 nSub nSub with
    | none => simp [hmain] at heval
    | some mainHi =>
      cases hfEnd : Iv.evalP2Marginal (d - 2) (ivBernsteinCoeffs (d - 2)) tanAIv (cosAIv.1, cosAIv.1) with
      | none => simp [hmain, hfEnd] at heval
      | some fEnd =>
        simp only [hmain, hfEnd, Option.some.injEq] at heval
        rw [← heval]
        have hLC' : useLC = true → ConcaveOn ℝ (Set.Ico (0 : ℝ) cosA)
            (fun ξ => Real.log (p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) ξ)) := by
          intro h; have := hLC h hcosTh_gt hcosTh_lt; rwa [← htan_eq]
        rw [← hd3] at hmain
        have hmain_s := iv_p2GridSum_sound (d - 2) hm hcosA0 hcosA1 hLC' htan_iv'
          hcLo0 (le_of_lt hge1) hcosA_iv.1 hn nSub (le_refl nSub) mainHi hmain
        rw [quadGridNode_end] at hmain_s
        have hcosEnd_iv : Iv.Contains ((cosAIv.1 : ℝ) / ivScaleR) (cosAIv.1, cosAIv.1) := ⟨le_refl _, le_refl _⟩
        have hfEnd_s := iv_evalP2Marginal_sound (d - 2) hcosA0 hcosA1
          (div_nonneg (by exact_mod_cast le_of_lt hcosA_pos_iv) (le_of_lt hs)) hcosA_iv.1 htan_iv'
          hcosEnd_iv hfEnd
        have hfEnd2_nn : 0 ≤ fEnd.2 := le_trans hfEnd_s.1 (iv_le_of_contains hfEnd_s.2)
        set slEnd := zCeilDiv (fEnd.2 * (cosAIv.2 - cosAIv.1)) IV_SCALE
        have hslEnd_nn : 0 ≤ slEnd := zCeilDiv_nonneg (mul_nonneg hfEnd2_nn (by omega)) ivScale_pos
        have hfin_nn : 0 ≤ zCeilDiv (normP2Iv.2 * (mainHi + slEnd)) IV_SCALE :=
          zCeilDiv_nonneg (mul_nonneg hnorm2_nn (add_nonneg hmain_s.1 hslEnd_nn)) ivScale_pos
        refine ⟨hfin_nn, ?_⟩
        unfold p2CapOverlapEven
        dsimp only
        split_ifs with hclt
        · rw [htan_eq]
          set aR := (cLo : ℝ) / ivScaleR
          set b1R := (cosAIv.1 : ℝ) / ivScaleR
          have haR0 : 0 ≤ aR := div_nonneg (by exact_mod_cast hcLo0) (le_of_lt hs)
          have hb1R0 : 0 ≤ b1R := div_nonneg (by exact_mod_cast le_of_lt hcosA_pos_iv) (le_of_lt hs)
          have ha_b1 : aR ≤ b1R := (div_le_div_iff_of_pos_right hs).mpr (by exact_mod_cast le_of_lt hge1)
          have hb1_cos : b1R ≤ cosA := hcosA_iv.1
          -- `∫_c^{cosA} f ≤ ∫_{aR}^{cosA} f = ∫_{aR}^{b1R} f + ∫_{b1R}^{cosA} f`
          have hcont_ac : ContinuousOn (p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA)) (Set.Icc aR c) :=
            (p2Marginal_continuousOn (d - 2) hcosA0 hcosA1).mono fun x hx => ⟨le_trans haR0 hx.1, le_trans hx.2 (le_of_lt hclt)⟩
          have hcont_cA : ContinuousOn (p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA)) (Set.Icc c cosA) :=
            (p2Marginal_continuousOn (d - 2) hcosA0 hcosA1).mono fun x hx => ⟨le_trans hc0 hx.1, hx.2⟩
          have hcont_ab1 : ContinuousOn (p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA)) (Set.Icc aR b1R) :=
            (p2Marginal_continuousOn (d - 2) hcosA0 hcosA1).mono fun x hx => ⟨le_trans haR0 hx.1, le_trans hx.2 hb1_cos⟩
          have hcont_b1A : ContinuousOn (p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA)) (Set.Icc b1R cosA) :=
            (p2Marginal_continuousOn (d - 2) hcosA0 hcosA1).mono fun x hx => ⟨le_trans hb1R0 hx.1, hx.2⟩
          have hsplit1 := intervalIntegral.integral_add_adjacent_intervals
            (hcont_ac.intervalIntegrable_of_Icc (μ := MeasureTheory.volume) hcLo_le)
            (hcont_cA.intervalIntegrable_of_Icc (μ := MeasureTheory.volume) (le_of_lt hclt))
          have hsplit2 := intervalIntegral.integral_add_adjacent_intervals
            (hcont_ab1.intervalIntegrable_of_Icc (μ := MeasureTheory.volume) ha_b1)
            (hcont_b1A.intervalIntegrable_of_Icc (μ := MeasureTheory.volume) hb1_cos)
          have hnn_ac : 0 ≤ ∫ ξ in aR..c, p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) ξ :=
            intervalIntegral.integral_nonneg hcLo_le fun x hx =>
              p2Marginal_nonneg (d - 2) hcosA0 hcosA1 (le_trans haR0 hx.1) (le_trans hx.2 (le_of_lt hclt))
          have hnn_cA : 0 ≤ ∫ ξ in c..cosA, p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) ξ :=
            intervalIntegral.integral_nonneg (le_of_lt hclt) fun x hx =>
              p2Marginal_nonneg (d - 2) hcosA0 hcosA1 (le_trans hc0 hx.1) hx.2
          -- Bound end-sliver `∫_{b1R}^{cosA} f ≤ slEnd / S`
          have hanti := antitoneOn_p2Marginal (d - 2) hm hcosA0 hcosA1
          have hsl_int : ∫ ξ in b1R..cosA, p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) ξ ≤
              (slEnd : ℝ) / ivScaleR := by
            have h1 : ∫ ξ in b1R..cosA, p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) ξ ≤
                ∫ _ in b1R..cosA, p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) b1R :=
              intervalIntegral.integral_mono_on hb1_cos
                (hcont_b1A.intervalIntegrable_of_Icc (μ := MeasureTheory.volume) hb1_cos)
                (continuous_const.intervalIntegrable (μ := MeasureTheory.volume) b1R cosA) fun x hx =>
                  hanti ⟨hb1R0, hb1_cos⟩ ⟨le_trans hb1R0 hx.1, hx.2⟩ hx.1
            rw [intervalIntegral.integral_const, smul_eq_mul, mul_comm] at h1
            have hdx_le : cosA - b1R ≤ ((cosAIv.2 - cosAIv.1 : ℤ) : ℝ) / ivScaleR := by
              have := hcosA_iv.2; dsimp only [b1R]; push_cast; rw [sub_div]; linarith
            exact le_trans h1 (zCeilDiv_mul_div_ge
              (p2Marginal_nonneg (d - 2) hcosA0 hcosA1 hb1R0 hb1_cos) (by linarith) hfEnd_s.2.2 hdx_le)
          have htot_le : ∫ ξ in c..cosA, p2Marginal (d - 2) (Real.sqrt (1 - cosA ^ 2) / cosA) ξ ≤
              ((mainHi + slEnd : ℤ) : ℝ) / ivScaleR := by
            rw [Int.cast_add, add_div]
            linarith [hsplit1, hsplit2, hnn_ac, hmain_s.2, hsl_int]
          exact zCeilDiv_mul_div_ge hnormR_nn hnn_cA hnorm.2 htot_le
        · exact div_nonneg (by exact_mod_cast hfin_nn) (le_of_lt hs)

/-! ### 7d. Sound Dawson–Sankoff, Closed-Form LP Duals & Voronoi CDF Piecewise Integration -/

/-- Candidate integer indices `k ≥ 1` for the Dawson–Sankoff union lower bound. -/
def ivDSCands (e1Lo e2Hi : ℤ) : List ℕ :=
  let kOpt : ℕ := if e1Lo ≤ 0 then 1 else ((2 * e2Hi) / e1Lo).toNat + 1
  [1, max 1 (kOpt - 1), kOpt, kOpt + 1]

/-- Outward-rounded lower bound for `2/(k+1) * E_1 - 2/(k(k+1)) * E_2`. -/
@[inline] def ivDSTerm (e1Lo e2Hi : ℤ) (k : ℕ) : ℤ :=
  zFloorDiv (2 * e1Lo) ((k + 1 : ℕ) : ℤ) - zCeilDiv (2 * e2Hi) ((k * (k + 1) : ℕ) : ℤ)

/-- Sound 128-bit lower bound on `P(⋃ A_i)` combining Dawson–Sankoff and Chung–Erdős. -/
def Iv.dawsonSankoffLB (e1Lo e2Hi : ℤ) : ℤ :=
  if e1Lo ≤ 0 then 0
  else
    let csLo := zFloorDiv (e1Lo * e1Lo) (e1Lo + 2 * e2Hi)
    (ivDSCands e1Lo e2Hi).foldl (fun best k => max best (ivDSTerm e1Lo e2Hi k)) (max 0 csLo)

/-- Sound 128-bit upper bound on spherical survival fraction `P_in = 1 - P(⋃ A_i)`. -/
@[inline] def Iv.pInFromE1E2 (e1Lo e2Hi : ℤ) : ℤ :=
  max 0 (min IV_SCALE (IV_SCALE - Iv.dawsonSankoffLB e1Lo e2Hi))

lemma iv_dawsonSankoffLB_sound {E1 E2 P_u : ℝ} {e1Lo e2Hi : ℤ}
    (hE1 : (e1Lo : ℝ) / ivScaleR ≤ E1)
    (hE2_nn : 0 ≤ E2) (hE2_ub : E2 ≤ (e2Hi : ℝ) / ivScaleR)
    (hPu_nn : 0 ≤ P_u)
    (hDS : ∀ k : ℕ, 1 ≤ k →
      (2 / ((k : ℝ) + 1)) * E1 - (2 / ((k : ℝ) * ((k : ℝ) + 1))) * E2 ≤ P_u)
    (hCE : 0 < E1 + 2 * E2 → E1 ^ 2 / (E1 + 2 * E2) ≤ P_u) :
    0 ≤ Iv.dawsonSankoffLB e1Lo e2Hi ∧
    (Iv.dawsonSankoffLB e1Lo e2Hi : ℝ) / ivScaleR ≤ P_u := by
  have hs := ivScaleR_pos
  unfold Iv.dawsonSankoffLB
  split_ifs with hle
  · simp [hPu_nn]
  · push Not at hle
    have he2Hi_nn : 0 ≤ e2Hi := by
      have h1 : (0 : ℝ) ≤ (e2Hi : ℝ) / ivScaleR := le_trans hE2_nn hE2_ub
      have h2 : (0 : ℝ) ≤ (e2Hi : ℝ) :=
        (div_nonneg_iff.mp h1).elim (fun h => h.1) (fun h => absurd h.2 (not_le.mpr hs))
      exact_mod_cast h2
    have hden_pos : 0 < e1Lo + 2 * e2Hi := by omega
    have hE1_pos : 0 < E1 := lt_of_lt_of_le (div_pos (by exact_mod_cast hle) hs) hE1
    set csLo := zFloorDiv (e1Lo * e1Lo) (e1Lo + 2 * e2Hi)
    have hcs_le : (csLo : ℝ) / ivScaleR ≤ P_u := by
      have hfl : ((e1Lo + 2 * e2Hi : ℤ) : ℝ) * (csLo : ℝ) ≤ ((e1Lo * e1Lo : ℤ) : ℝ) := by
        exact_mod_cast zFloorDiv_mul_le (e1Lo * e1Lo) (e1Lo + 2 * e2Hi) hden_pos
      set a := (e1Lo : ℝ) / ivScaleR
      set b := (e2Hi : ℝ) / ivScaleR
      have ha_pos : 0 < a := div_pos (by exact_mod_cast hle) hs
      have hb_nn : 0 ≤ b := div_nonneg (by exact_mod_cast he2Hi_nn) (le_of_lt hs)
      have h1 : (csLo : ℝ) / ivScaleR ≤ a ^ 2 / (a + 2 * b) := by
        have hdenR : 0 < a + 2 * b := by linarith
        rw [le_div_iff₀ hdenR]
        have hab_eq : (a + 2 * b) * ivScaleR = ((e1Lo + 2 * e2Hi : ℤ) : ℝ) := by
          dsimp only [a, b]; push_cast; field_simp [ne_of_gt hs]
        have hsq_eq : a ^ 2 * (ivScaleR * ivScaleR) = ((e1Lo * e1Lo : ℤ) : ℝ) := by
          dsimp only [a]; push_cast; field_simp [ne_of_gt hs]
        have hmul : (csLo : ℝ) / ivScaleR * (a + 2 * b) * (ivScaleR * ivScaleR) ≤ a ^ 2 * (ivScaleR * ivScaleR) := by
          have hl : (csLo : ℝ) / ivScaleR * (a + 2 * b) * (ivScaleR * ivScaleR) =
              ((e1Lo + 2 * e2Hi : ℤ) : ℝ) * (csLo : ℝ) := by
            rw [← hab_eq]; field_simp [ne_of_gt hs]
          rw [hl, hsq_eq]; exact hfl
        nlinarith [mul_pos hs hs]
      have h2 : a ^ 2 / (a + 2 * b) ≤ a ^ 2 / (a + 2 * E2) :=
        div_le_div_of_nonneg_left (sq_nonneg a) (by linarith) (by linarith)
      have h3 : a ^ 2 / (a + 2 * E2) ≤ E1 ^ 2 / (E1 + 2 * E2) := by
        rw [div_le_div_iff₀ (by linarith) (by linarith)]
        have hfac : E1 ^ 2 * (a + 2 * E2) - a ^ 2 * (E1 + 2 * E2) =
            (E1 - a) * (a * E1 + 2 * E2 * (E1 + a)) := by ring
        have hpos_fac : 0 ≤ (E1 - a) * (a * E1 + 2 * E2 * (E1 + a)) :=
          mul_nonneg (by linarith) (by nlinarith)
        linarith
      exact le_trans (le_trans (le_trans h1 h2) h3) (hCE (by linarith))
    have hterm_le : ∀ k : ℕ, 1 ≤ k → (ivDSTerm e1Lo e2Hi k : ℝ) / ivScaleR ≤ P_u := by
      intro k hk
      have hk1_p : (0 : ℤ) < ((k + 1 : ℕ) : ℤ) := by omega
      have hkk1_p : (0 : ℤ) < ((k * (k + 1) : ℕ) : ℤ) := by exact_mod_cast Nat.mul_pos hk (by omega)
      have hfl : ((k : ℝ) + 1) * (zFloorDiv (2 * e1Lo) ((k + 1 : ℕ) : ℤ) : ℝ) ≤ 2 * (e1Lo : ℝ) := by
        have h1 : ((((k + 1 : ℕ) : ℤ) * zFloorDiv (2 * e1Lo) ((k + 1 : ℕ) : ℤ) : ℤ) : ℝ) ≤
            ((2 * e1Lo : ℤ) : ℝ) := by
          exact_mod_cast zFloorDiv_mul_le (2 * e1Lo) ((k + 1 : ℕ) : ℤ) hk1_p
        have hk1 : (((k + 1 : ℕ) : ℤ) : ℝ) = (k : ℝ) + 1 := by push_cast; ring
        have h2e : ((2 * e1Lo : ℤ) : ℝ) = 2 * (e1Lo : ℝ) := by push_cast; ring
        rw [Int.cast_mul, hk1, h2e] at h1; exact h1
      have hcl : 2 * (e2Hi : ℝ) ≤ ((k : ℝ) * ((k : ℝ) + 1)) * (zCeilDiv (2 * e2Hi) ((k * (k + 1) : ℕ) : ℤ) : ℝ) := by
        have h1 : ((2 * e2Hi : ℤ) : ℝ) ≤
            ((((k * (k + 1) : ℕ) : ℤ) * zCeilDiv (2 * e2Hi) ((k * (k + 1) : ℕ) : ℤ) : ℤ) : ℝ) := by
          exact_mod_cast le_zCeilDiv_mul (2 * e2Hi) ((k * (k + 1) : ℕ) : ℤ) hkk1_p
        have hkk1 : (((k * (k + 1) : ℕ) : ℤ) : ℝ) = (k : ℝ) * ((k : ℝ) + 1) := by push_cast; ring
        have h2e : ((2 * e2Hi : ℤ) : ℝ) = 2 * (e2Hi : ℝ) := by push_cast; ring
        rw [h2e, Int.cast_mul, hkk1] at h1; exact h1
      have hkR : (0 : ℝ) < (k : ℝ) := by exact_mod_cast hk
      have hk1R : (0 : ℝ) < (k : ℝ) + 1 := by linarith
      have ht1 : (zFloorDiv (2 * e1Lo) ((k + 1 : ℕ) : ℤ) : ℝ) / ivScaleR ≤ (2 / ((k : ℝ) + 1)) * E1 := by
        have hstep1 : (zFloorDiv (2 * e1Lo) ((k + 1 : ℕ) : ℤ) : ℝ) / ivScaleR ≤
            (2 / ((k : ℝ) + 1)) * ((e1Lo : ℝ) / ivScaleR) := by
          rw [div_mul_div_comm, div_le_div_iff₀ hs (mul_pos hk1R hs)]
          nlinarith
        exact le_trans hstep1 (mul_le_mul_of_nonneg_left hE1 (by positivity))
      have ht2 : (2 / ((k : ℝ) * ((k : ℝ) + 1))) * E2 ≤
          (zCeilDiv (2 * e2Hi) ((k * (k + 1) : ℕ) : ℤ) : ℝ) / ivScaleR := by
        have hstep1 : (2 / ((k : ℝ) * ((k : ℝ) + 1))) * ((e2Hi : ℝ) / ivScaleR) ≤
            (zCeilDiv (2 * e2Hi) ((k * (k + 1) : ℕ) : ℤ) : ℝ) / ivScaleR := by
          rw [div_mul_div_comm, div_le_div_iff₀ (mul_pos (mul_pos hkR hk1R) hs) hs]
          nlinarith
        exact le_trans (mul_le_mul_of_nonneg_left hE2_ub (by positivity)) hstep1
      unfold ivDSTerm
      rw [Int.cast_sub, sub_div]
      linarith [hDS k hk]
    have hfold : ∀ (ks : List ℕ) (init : ℤ),
        (∀ k ∈ ks, 1 ≤ k) → 0 ≤ init → (init : ℝ) / ivScaleR ≤ P_u →
        let r := ks.foldl (fun best k => max best (ivDSTerm e1Lo e2Hi k)) init
        0 ≤ r ∧ (r : ℝ) / ivScaleR ≤ P_u := by
      intro ks
      induction ks with
      | nil => intro init _ h0 hle'; exact ⟨h0, hle'⟩
      | cons k ks' ih =>
        intro init hks h0 hle'
        have hk1 : 1 ≤ k := hks k (by simp)
        have hmax0 : 0 ≤ max init (ivDSTerm e1Lo e2Hi k) := le_max_of_le_left h0
        have hmax_le : ((max init (ivDSTerm e1Lo e2Hi k) : ℤ) : ℝ) / ivScaleR ≤ P_u := by
          rcases max_cases init (ivDSTerm e1Lo e2Hi k) with ⟨hm, _⟩ | ⟨hm, _⟩
          · rw [hm]; exact hle'
          · rw [hm]; exact hterm_le k hk1
        exact ih _ (fun j hj => hks j (by simp [hj])) hmax0 hmax_le
    have hcands_pos : ∀ k ∈ ivDSCands e1Lo e2Hi, 1 ≤ k := by
      intro k hk; unfold ivDSCands at hk
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
      rcases hk with rfl | rfl | rfl | rfl
      · omega
      · exact le_max_left 1 _
      · split_ifs <;> omega
      · omega
    have hinit_le : ((max 0 csLo : ℤ) : ℝ) / ivScaleR ≤ P_u := by
      rcases max_cases (0 : ℤ) csLo with ⟨hm, _⟩ | ⟨hm, _⟩
      · rw [hm]; simp [hPu_nn]
      · rw [hm]; exact hcs_le
    exact hfold (ivDSCands e1Lo e2Hi) (max 0 csLo) hcands_pos (le_max_left 0 csLo) hinit_le

lemma iv_pInFromE1E2_sound {E1 E2 P_in : ℝ} {e1Lo e2Hi : ℤ}
    (hE1 : (e1Lo : ℝ) / ivScaleR ≤ E1)
    (hE2_nn : 0 ≤ E2) (hE2_ub : E2 ≤ (e2Hi : ℝ) / ivScaleR)
    (hPin_le1 : P_in ≤ 1)
    (hDS : ∀ k : ℕ, 1 ≤ k →
      (2 / ((k : ℝ) + 1)) * E1 - (2 / ((k : ℝ) * ((k : ℝ) + 1))) * E2 ≤ 1 - P_in)
    (hCE : 0 < E1 + 2 * E2 → E1 ^ 2 / (E1 + 2 * E2) ≤ 1 - P_in) :
    0 ≤ Iv.pInFromE1E2 e1Lo e2Hi ∧
    P_in ≤ (Iv.pInFromE1E2 e1Lo e2Hi : ℝ) / ivScaleR := by
  have hs := ivScaleR_pos
  have hds := iv_dawsonSankoffLB_sound hE1 hE2_nn hE2_ub (by linarith) hDS hCE
  unfold Iv.pInFromE1E2
  constructor
  · exact le_max_left 0 _
  · have hmin : min IV_SCALE (IV_SCALE - Iv.dawsonSankoffLB e1Lo e2Hi) =
        IV_SCALE - Iv.dawsonSankoffLB e1Lo e2Hi := min_eq_right (by omega)
    rw [hmin]
    have hle1 : P_in ≤ ((IV_SCALE - Iv.dawsonSankoffLB e1Lo e2Hi : ℤ) : ℝ) / ivScaleR := by
      rw [Int.cast_sub, sub_div, ivScale_cast, div_self (ne_of_gt hs)]
      linarith [hds.2]
    have hle2 : ((IV_SCALE - Iv.dawsonSankoffLB e1Lo e2Hi : ℤ) : ℝ) / ivScaleR ≤
        ((max 0 (IV_SCALE - Iv.dawsonSankoffLB e1Lo e2Hi) : ℤ) : ℝ) / ivScaleR :=
      (div_le_div_iff_of_pos_right hs).mpr (by exact_mod_cast le_max_right 0 _)
    exact le_trans hle1 hle2

/-- Precomputed angle entry for exact-spectrum lattices (`BW_64`, `BW_128`). -/
structure IvAngleEntry where
  cosA : Iv
  tanA : Iv
  mult : ℕ
  nSub : ℕ

/-- Build an `IvAngleEntry` from an exact rational cosine `p / q` (`|p| < q`), multiplicity, and `nSub`. -/
def mkIvAngleEntry (p q : ℤ) (mult nSub : ℕ) : IvAngleEntry :=
  let cosA := Iv.sqrtNonneg (Iv.ofRat (q + p) (2 * q))
  let sinA := Iv.sqrtNonneg (Iv.ofRat (q - p) (2 * q))
  { cosA := cosA, tanA := Iv.divPos sinA cosA, mult := mult, nSub := nSub }

lemma mkIvAngleEntry_sound (p q : ℤ) (hq : 0 < q) (hlt : -q < p) (hgt : p < q) (mult nSub : ℕ) :
    -1 < ((p : ℝ) / (q : ℝ)) ∧ ((p : ℝ) / (q : ℝ)) < 1 ∧
    Iv.Contains (Real.sqrt ((1 + (p : ℝ) / (q : ℝ)) / 2)) (mkIvAngleEntry p q mult nSub).cosA ∧
    (0 < (mkIvAngleEntry p q mult nSub).cosA.1 →
      Iv.Contains (Real.sqrt ((1 - (p : ℝ) / (q : ℝ)) / 2) /
        Real.sqrt ((1 + (p : ℝ) / (q : ℝ)) / 2)) (mkIvAngleEntry p q mult nSub).tanA) := by
  set e := mkIvAngleEntry p q mult nSub
  set c : ℝ := (p : ℝ) / (q : ℝ)
  have hqR : (0 : ℝ) < (q : ℝ) := by exact_mod_cast hq
  have hp1 : -(q : ℝ) < (p : ℝ) := by exact_mod_cast hlt
  have hp2 : (p : ℝ) < (q : ℝ) := by exact_mod_cast hgt
  have hc_gt : -1 < c := by dsimp only [c]; rw [lt_div_iff₀ hqR]; linarith
  have hc_lt : c < 1 := by dsimp only [c]; rw [div_lt_iff₀ hqR]; linarith
  have h1p : (1 + c) / 2 = ((q + p : ℤ) : ℝ) / ((2 * q : ℤ) : ℝ) := by
    dsimp only [c]; push_cast; field_simp [ne_of_gt hqR]
  have h1m : (1 - c) / 2 = ((q - p : ℤ) : ℝ) / ((2 * q : ℤ) : ℝ) := by
    dsimp only [c]; push_cast; field_simp [ne_of_gt hqR]
  have hcp_lo : 0 ≤ (Iv.ofRat (q + p) (2 * q)).1 := iv_ofRat_lo_nonneg (by omega) (by omega)
  have hcm_lo : 0 ≤ (Iv.ofRat (q - p) (2 * q)).1 := iv_ofRat_lo_nonneg (by omega) (by omega)
  have hcp_iv : Iv.Contains ((1 + c) / 2) (Iv.ofRat (q + p) (2 * q)) := by
    rw [h1p]; exact iv_ofRat_sound (q + p) (2 * q) (by omega)
  have hcm_iv : Iv.Contains ((1 - c) / 2) (Iv.ofRat (q - p) (2 * q)) := by
    rw [h1m]; exact iv_ofRat_sound (q - p) (2 * q) (by omega)
  have hcos_iv : Iv.Contains (Real.sqrt ((1 + c) / 2)) e.cosA :=
    iv_sqrt_nonneg_sound hcp_lo hcp_iv
  have hsin_iv : Iv.Contains (Real.sqrt ((1 - c) / 2)) (Iv.sqrtNonneg (Iv.ofRat (q - p) (2 * q))) :=
    iv_sqrt_nonneg_sound hcm_lo hcm_iv
  exact ⟨hc_gt, hc_lt, hcos_iv, fun hpos => iv_div_pos_sound hpos hsin_iv hcos_iv⟩

/-- Per-step survival upper bound `P_in_ub(t)` for a lattice with exact pair spectrum (`BW_64`, `BW_128`). -/
def Iv.stepPInSpectrum (d : ℕ) (tau : ℕ) (hIv normP1Iv normP2Iv : Iv)
    (p1CoeffsRev : List Iv) (p1TailCoef : Iv) (bm bm1 : List Iv)
    (useLC : Bool) (angles : List IvAngleEntry) (tIv : Iv) : Option ℤ :=
  if 0 ≤ tIv.1 then
    forceIv (Iv.sqrtNonneg tIv) fun rIv =>
    if 0 < rIv.1 then
      forceIv (Iv.divPos hIv rIv) fun cIv =>
      if 0 ≤ cIv.1 then
        match Iv.p1SphereEvenOpt d normP1Iv p1CoeffsRev p1TailCoef cIv with
        | none => none
        | some p1Iv =>
          forceIv p1Iv fun p1Iv =>
          let e1Lo : ℤ := (tau : ℤ) * p1Iv.1
          let e2SumOpt : Option ℤ := angles.foldlM (fun acc e =>
            if ((0 : ℤ) < e.cosA.1) && (1 ≤ e.nSub) then
              match Iv.p2CapOverlapUB d normP2Iv bm bm1 useLC e.nSub e.cosA e.tanA cIv.1 with
              | none => none
              | some p2Hi => some (acc + (e.mult : ℤ) * p2Hi)
            else none) 0
          match e2SumOpt with
          | none => none
          | some e2Sum =>
            forceInt e2Sum fun e2Sum =>
            forceInt (((tau / 2 : ℕ) : ℤ) * e2Sum) fun e2Hi =>
            forceInt (Iv.pInFromE1E2 e1Lo e2Hi) some
      else none
    else none
  else none

private lemma foldlM_angles_sound (d : ℕ) (hd : 3 ≤ d) {c : ℝ} {normP2Iv : Iv} {useLC : Bool} {cLo : ℤ}
    (hc0 : 0 ≤ c) (hcLo0 : 0 ≤ cLo) (hcLo_le : (cLo : ℝ) / ivScaleR ≤ c)
    (hnorm0 : 0 ≤ normP2Iv.1) (hnorm : Iv.Contains ((2 * (d : ℝ) - 2) / Real.pi) normP2Iv) :
    ∀ (cosMults : List (ℚ × ℕ)) (angles : List IvAngleEntry) (acc : ℤ) (tot : ℤ),
      cosMults.length = angles.length →
      (∀ i (hi1 : i < cosMults.length) (hi2 : i < angles.length),
        let cm := cosMults[i]
        let e := angles[i]
        e.mult = cm.2 ∧
        -1 < (cm.1 : ℝ) ∧ (cm.1 : ℝ) < 1 ∧
        Iv.Contains (Real.sqrt ((1 + (cm.1 : ℝ)) / 2)) e.cosA ∧
        Iv.Contains (Real.sqrt ((1 - (cm.1 : ℝ)) / 2) / Real.sqrt ((1 + (cm.1 : ℝ)) / 2)) e.tanA ∧
        (useLC = true → PrekopaLogConcave (d - 2) (cm.1 : ℝ))) →
      angles.foldlM (fun a e =>
        if ((0 : ℤ) < e.cosA.1) && (1 ≤ e.nSub) then
          match Iv.p2CapOverlapUB d normP2Iv (ivBernsteinCoeffs (d - 2)) (ivBernsteinCoeffs (d - 3))
              useLC e.nSub e.cosA e.tanA cLo with
          | none => none
          | some p2Hi => some (a + (e.mult : ℤ) * p2Hi)
        else none) acc = some tot →
      (acc : ℝ) / ivScaleR +
        (cosMults.map (fun cm => (cm.2 : ℝ) * p2CapOverlapEven d c (cm.1 : ℝ))).sum ≤
        (tot : ℝ) / ivScaleR := by
  intro cosMults
  induction cosMults with
  | nil =>
    intro angles acc tot hlen _ hfold
    cases angles with
    | nil =>
      simp only [List.foldlM_nil, Option.pure_def, Option.some.injEq] at hfold
      rw [← hfold]; simp
    | cons _ _ => simp at hlen
  | cons cm cms ih =>
    intro angles acc tot hlen hspec hfold
    cases angles with
    | nil => simp at hlen
    | cons e es =>
      simp only [List.foldlM_cons, Option.bind_eq_bind] at hfold
      have hspec0 := hspec 0 (by simp) (by simp)
      simp only [List.getElem_cons_zero] at hspec0
      split_ifs at hfold with hguard
      · cases hp2 : Iv.p2CapOverlapUB d normP2Iv (ivBernsteinCoeffs (d - 2)) (ivBernsteinCoeffs (d - 3))
            useLC e.nSub e.cosA e.tanA cLo with
        | none => simp [hp2] at hfold
        | some p2Hi =>
          simp only [hp2, Option.bind_some] at hfold
          have hcosA_p : 0 < e.cosA.1 := by simpa using (Bool.and_eq_true_iff.mp hguard).1
          have hnSub_p : 1 ≤ e.nSub := by simpa using (Bool.and_eq_true_iff.mp hguard).2
          have hp2_s := iv_p2CapOverlapUB_sound d e.nSub hd hnSub_p hspec0.2.1 hspec0.2.2.1
            hc0 hcLo0 hcLo_le hnorm0 hnorm hcosA_p hspec0.2.2.2.1 hspec0.2.2.2.2.1 hspec0.2.2.2.2.2 hp2
          have hih := ih es (acc + (e.mult : ℤ) * p2Hi) tot (by simpa using hlen)
            (fun i hi1 hi2 => hspec (i + 1) (by simpa using hi1) (by simpa using hi2)) hfold
          have hterm : (cm.2 : ℝ) * p2CapOverlapEven d c (cm.1 : ℝ) ≤
              (((e.mult : ℤ) * p2Hi : ℤ) : ℝ) / ivScaleR := by
            rw [hspec0.1, Int.cast_mul, Int.cast_natCast, mul_div_assoc]
            exact mul_le_mul_of_nonneg_left hp2_s.2 (Nat.cast_nonneg _)
          simp only [List.map_cons, List.sum_cons]
          rw [Int.cast_add, add_div] at hih
          linarith
      · simp at hfold

theorem iv_stepPInSpectrum_sound (d J : ℕ) (hd : 3 ≤ d) (hJ : 1 ≤ J)
    {M : VoronoiCDFModel d} {tau : ℕ} (htau_even : 2 ∣ tau) {h : ℝ} (hh0 : 0 < h)
    {cosMults : List (ℚ × ℕ)} (hSpec : HasMinimalShellSpectrum d M tau h cosMults)
    {hIv normP1Iv normP2Iv : Iv} {useLC : Bool} {angles : List IvAngleEntry}
    (hh_iv : Iv.Contains h hIv)
    (hnormP1_0 : 0 ≤ normP1Iv.1)
    (hnormP1 : Iv.Contains ((doubleFactEven (d - 1) : ℝ) / ((doubleFactOdd (d - 1) : ℝ) * Real.pi)) normP1Iv)
    (hnormP2_0 : 0 ≤ normP2Iv.1)
    (hnormP2 : Iv.Contains ((2 * (d : ℝ) - 2) / Real.pi) normP2Iv)
    (hlen : cosMults.length = angles.length)
    (hang : ∀ i (hi1 : i < cosMults.length) (hi2 : i < angles.length),
      let cm := cosMults[i]
      let e := angles[i]
      e.mult = cm.2 ∧
      -1 < (cm.1 : ℝ) ∧ (cm.1 : ℝ) < 1 ∧
      Iv.Contains (Real.sqrt ((1 + (cm.1 : ℝ)) / 2)) e.cosA ∧
      Iv.Contains (Real.sqrt ((1 - (cm.1 : ℝ)) / 2) / Real.sqrt ((1 + (cm.1 : ℝ)) / 2)) e.tanA ∧
      (useLC = true → PrekopaLogConcave (d - 2) (cm.1 : ℝ)))
    {t : ℝ} {tIv : Iv} {pInHi : ℤ}
    (ht_gt : h ^ 2 < t) (ht_iv : Iv.Contains t tIv)
    (heval : Iv.stepPInSpectrum d tau hIv normP1Iv normP2Iv
      (ivP1Coeffs d J).1 (ivP1Coeffs d J).2
      (ivBernsteinCoeffs (d - 2)) (ivBernsteinCoeffs (d - 3))
      useLC angles tIv = some pInHi) :
    0 ≤ pInHi ∧ M.P_in t ≤ (pInHi : ℝ) / ivScaleR := by
  have hs := ivScaleR_pos
  unfold Iv.stepPInSpectrum at heval
  simp only [forceIv_eq, forceInt_eq] at heval
  have ht0 : 0 ≤ tIv.1 := by by_contra h; simp [h] at heval
  simp only [ht0, ↓reduceIte] at heval
  set rIv := Iv.sqrtNonneg tIv
  have hrp : 0 < rIv.1 := by by_contra h; simp [h] at heval
  simp only [hrp, ↓reduceIte] at heval
  set cIv := Iv.divPos hIv rIv
  have hc0 : 0 ≤ cIv.1 := by by_contra h; simp [h] at heval
  simp only [hc0, ↓reduceIte] at heval
  cases hp1 : Iv.p1SphereEvenOpt d normP1Iv (ivP1Coeffs d J).1 (ivP1Coeffs d J).2 cIv with
  | none => simp [hp1] at heval
  | some p1Iv =>
    simp only [hp1] at heval
    cases he2 : angles.foldlM (fun acc e =>
      if ((0 : ℤ) < e.cosA.1) && (1 ≤ e.nSub) then
        match Iv.p2CapOverlapUB d normP2Iv (ivBernsteinCoeffs (d - 2)) (ivBernsteinCoeffs (d - 3))
            useLC e.nSub e.cosA e.tanA cIv.1 with
        | none => none
        | some p2Hi => some (acc + (e.mult : ℤ) * p2Hi)
      else none) 0 with
    | none => simp only [he2, reduceCtorEq] at heval
    | some e2Sum =>
      simp only [he2, Option.some.injEq] at heval
      rw [← heval]
      have hr_iv : Iv.Contains (Real.sqrt t) rIv := iv_sqrt_nonneg_sound ht0 ht_iv
      have hc_iv : Iv.Contains (h / Real.sqrt t) cIv := iv_div_pos_sound hrp hh_iv hr_iv
      have ht_pos : 0 < t := lt_of_le_of_lt (sq_nonneg h) ht_gt
      have hc_pos : 0 < h / Real.sqrt t := div_pos hh0 (Real.sqrt_pos.mpr ht_pos)
      have hp1_s := iv_p1SphereEvenOpt_sound d J (by omega) hJ hnormP1_0 hnormP1 hc_pos hc_iv hp1
      have he2_s := foldlM_angles_sound d hd (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2
        cosMults angles 0 e2Sum hlen hang he2
      simp only [Int.cast_zero, zero_div, zero_add] at he2_s
      obtain ⟨E1, E2, hE1, hE2_nn, hE2_ub, hDS, hCE⟩ := hSpec t ht_gt
      have hE1_lo : (((tau : ℤ) * p1Iv.1 : ℤ) : ℝ) / ivScaleR ≤ E1 := by
        rw [Int.cast_mul, Int.cast_natCast, mul_div_assoc]
        exact le_trans (mul_le_mul_of_nonneg_left hp1_s.1 (Nat.cast_nonneg _)) hE1
      have htau_half : (((tau / 2 : ℕ) : ℤ) : ℝ) = (tau : ℝ) / 2 := by
        rcases htau_even with ⟨k, rfl⟩
        simp only [Nat.mul_div_right _ (by omega : 0 < 2), Int.cast_natCast, Nat.cast_mul, Nat.cast_ofNat]
        ring
      have hE2_hi : E2 ≤ ((((tau / 2 : ℕ) : ℤ) * e2Sum : ℤ) : ℝ) / ivScaleR := by
        rw [Int.cast_mul, htau_half, mul_div_assoc]
        exact le_trans hE2_ub (mul_le_mul_of_nonneg_left he2_s (by positivity))
      have hPin_le1 : M.P_in t ≤ 1 := by
        by_cases hpos : 0 < E1 + 2 * E2
        · have hce := hCE hpos
          have hnn : 0 ≤ E1 ^ 2 / (E1 + 2 * E2) := div_nonneg (sq_nonneg E1) (le_of_lt hpos)
          linarith
        · have hE1_nn : 0 ≤ E1 := by
            have hp1_nn : 0 ≤ p1SphereEven d (h / Real.sqrt t) := by
              unfold p1SphereEven
              split_ifs with hlt
              · refine mul_nonneg (by have := Real.pi_pos; positivity) ?_
                refine intervalIntegral.integral_nonneg (Real.sqrt_nonneg _) fun u hu => ?_
                exact div_nonneg (pow_nonneg hu.1 _) (Real.sqrt_nonneg _)
              · exact le_refl 0
            exact le_trans (mul_nonneg (Nat.cast_nonneg _) hp1_nn) hE1
          have hE1_0 : E1 = 0 := by linarith
          have hE2_0 : E2 = 0 := by linarith
          have hd1 := hDS 1 (le_refl 1)
          rw [hE1_0, hE2_0] at hd1; norm_num at hd1; linarith
      exact iv_pInFromE1E2_sound hE1_lo hE2_nn hE2_hi hPin_le1 hDS hCE

/-! #### Closed-Form Positive-Integer Design Duals for `N_64^(2)` (7-Design) and `Ne_64` (3-Design) -/

/-- Exact spherical 7-design moment constraint on the 6 unsigned pair classes
`cos ∈ {0, 1/10, 2/10, 3/10, 4/10, 5/10}` of `N_64^(2)` (`tau = 310210560`). -/
def N64DesignConstraint (x0 : ℝ) (xs : List ℝ) : Prop :=
  match xs with
  | [x1, x2, x3, x4, x5] =>
    x0 + 2 * (x1 + x2 + x3 + x4 + x5) = 310210558 ∧
    2 * ((1 / 10 : ℝ) ^ 2 * x1 + (2 / 10 : ℝ) ^ 2 * x2 + (3 / 10 : ℝ) ^ 2 * x3 +
         (4 / 10 : ℝ) ^ 2 * x4 + (5 / 10 : ℝ) ^ 2 * x5) = 4847038 ∧
    2 * ((1 / 10 : ℝ) ^ 4 * x1 + (2 / 10 : ℝ) ^ 4 * x2 + (3 / 10 : ℝ) ^ 4 * x3 +
         (4 / 10 : ℝ) ^ 4 * x4 + (5 / 10 : ℝ) ^ 4 * x5) = 220318 ∧
    2 * ((1 / 10 : ℝ) ^ 6 * x1 + (2 / 10 : ℝ) ^ 6 * x2 + (3 / 10 : ℝ) ^ 6 * x3 +
         (4 / 10 : ℝ) ^ 6 * x4 + (5 / 10 : ℝ) ^ 6 * x5) = 16198
  | _ => False

/-- Exact algebraic 7-design LP dual bound for `N_64^(2)` (basis `(0, 1, 2, 5)`). -/
lemma n64_7design_dual_bound {x0 x1 x2 x3 x4 x5 U0 U1 U2 U3 U4 U5 : ℝ}
    (hx3 : 0 ≤ x3) (hx4 : 0 ≤ x4)
    (hD : N64DesignConstraint x0 [x1, x2, x3, x4, x5])
    (hDual3 : 350 * U1 + 35 * U3 ≤ 448 * U0 + 160 * U2 + U5)
    (hDual4 : 840 * U1 + 35 * U4 ≤ 1134 * U0 + 300 * U2 + 8 * U5) :
    x0 * U0 + x1 * U1 + x2 * U2 + x3 * U3 + x4 * U4 + x5 * U5 ≤
      183916656 * U0 + 5390000 * U1 + 57474375 * U2 + 282576 * U5 := by
  rcases hD with ⟨h0, h2, h4, h6⟩
  have heq0 : x0 + (64 / 5 : ℝ) * x3 + (162 / 5 : ℝ) * x4 = 183916656 := by linarith
  have heq1 : x1 - 10 * x3 - 24 * x4 = 5390000 := by linarith
  have heq2 : x2 + (32 / 7 : ℝ) * x3 + (60 / 7 : ℝ) * x4 = 57474375 := by linarith
  have heq5 : x5 + (1 / 35 : ℝ) * x3 + (8 / 35 : ℝ) * x4 = 282576 := by linarith
  have hslack3 : 0 ≤ (x3 / 35) * (448 * U0 - 350 * U1 + 160 * U2 - 35 * U3 + U5) :=
    mul_nonneg (by linarith) (by linarith)
  have hslack4 : 0 ≤ (x4 / 35) * (1134 * U0 - 840 * U1 + 300 * U2 - 35 * U4 + 8 * U5) :=
    mul_nonneg (by linarith) (by linarith)
  have hident : (x0 * U0 + x1 * U1 + x2 * U2 + x3 * U3 + x4 * U4 + x5 * U5) +
      (x3 / 35) * (448 * U0 - 350 * U1 + 160 * U2 - 35 * U3 + U5) +
      (x4 / 35) * (1134 * U0 - 840 * U1 + 300 * U2 - 35 * U4 + 8 * U5) =
      183916656 * U0 + 5390000 * U1 + 57474375 * U2 + 282576 * U5 := by
    linear_combination U0 * heq0 + U1 * heq1 + U2 * heq2 + U5 * heq5
  linarith

/-- Exact spherical 3-design moment constraint on the 7 unsigned pair classes
`cos ∈ {0, 1/12, ..., 6/12}` of `Ne_64` (`tau = 138458880`). -/
def Ne64DesignConstraint (x0 : ℝ) (xs : List ℝ) : Prop :=
  match xs with
  | [x1, x2, x3, x4, x5, x6] =>
    x0 + 2 * (x1 + x2 + x3 + x4 + x5 + x6) = 138458878 ∧
    2 * ((1 / 12 : ℝ) ^ 2 * x1 + (2 / 12 : ℝ) ^ 2 * x2 + (3 / 12 : ℝ) ^ 2 * x3 +
         (4 / 12 : ℝ) ^ 2 * x4 + (5 / 12 : ℝ) ^ 2 * x5 + (6 / 12 : ℝ) ^ 2 * x6) = 2163418
  | _ => False

/-- Exact algebraic 3-design LP dual bound for `Ne_64` (basis `(0, 6)`). -/
lemma ne64_3design_dual_bound {x0 x1 x2 x3 x4 x5 x6 U0 U1 U2 U3 U4 U5 U6 : ℝ}
    (hx1 : 0 ≤ x1) (hx2 : 0 ≤ x2) (hx3 : 0 ≤ x3) (hx4 : 0 ≤ x4) (hx5 : 0 ≤ x5)
    (hD : Ne64DesignConstraint x0 [x1, x2, x3, x4, x5, x6])
    (hDual1 : 36 * U1 ≤ 70 * U0 + 1 * U6)
    (hDual2 : 36 * U2 ≤ 64 * U0 + 4 * U6)
    (hDual3 : 36 * U3 ≤ 54 * U0 + 9 * U6)
    (hDual4 : 36 * U4 ≤ 40 * U0 + 16 * U6)
    (hDual5 : 36 * U5 ≤ 22 * U0 + 25 * U6) :
    x0 * U0 + x1 * U1 + x2 * U2 + x3 * U3 + x4 * U4 + x5 * U5 + x6 * U6 ≤
      129805206 * U0 + 4326836 * U6 := by
  rcases hD with ⟨h0, h2⟩
  have heq0 : x0 + (70 / 36 : ℝ) * x1 + (64 / 36 : ℝ) * x2 + (54 / 36 : ℝ) * x3 +
      (40 / 36 : ℝ) * x4 + (22 / 36 : ℝ) * x5 = 129805206 := by linarith
  have heq6 : x6 + (1 / 36 : ℝ) * x1 + (4 / 36 : ℝ) * x2 + (9 / 36 : ℝ) * x3 +
      (16 / 36 : ℝ) * x4 + (25 / 36 : ℝ) * x5 = 4326836 := by linarith
  have hs1 : 0 ≤ (x1 / 36) * (70 * U0 + U6 - 36 * U1) := mul_nonneg (by linarith) (by linarith)
  have hs2 : 0 ≤ (x2 / 36) * (64 * U0 + 4 * U6 - 36 * U2) := mul_nonneg (by linarith) (by linarith)
  have hs3 : 0 ≤ (x3 / 36) * (54 * U0 + 9 * U6 - 36 * U3) := mul_nonneg (by linarith) (by linarith)
  have hs4 : 0 ≤ (x4 / 36) * (40 * U0 + 16 * U6 - 36 * U4) := mul_nonneg (by linarith) (by linarith)
  have hs5 : 0 ≤ (x5 / 36) * (22 * U0 + 25 * U6 - 36 * U5) := mul_nonneg (by linarith) (by linarith)
  have hident : (x0 * U0 + x1 * U1 + x2 * U2 + x3 * U3 + x4 * U4 + x5 * U5 + x6 * U6) +
      (x1 / 36) * (70 * U0 + U6 - 36 * U1) +
      (x2 / 36) * (64 * U0 + 4 * U6 - 36 * U2) +
      (x3 / 36) * (54 * U0 + 9 * U6 - 36 * U3) +
      (x4 / 36) * (40 * U0 + 16 * U6 - 36 * U4) +
      (x5 / 36) * (22 * U0 + 25 * U6 - 36 * U5) =
      129805206 * U0 + 4326836 * U6 := by
    linear_combination U0 * heq0 + U6 * heq6
  linarith

/-- Precomputed symmetric pair-cosine angles `(±p/q)` for design-LP lattices. -/
structure IvSymAnglePair where
  cosP : Iv
  tanP : Iv
  cosM : Iv
  tanM : Iv
  nSubP : ℕ
  nSubM : ℕ

def mkIvSymAnglePair (p q : ℤ) (nSubP nSubM : ℕ) : IvSymAnglePair :=
  let cP := Iv.sqrtNonneg (Iv.ofRat (q + p) (2 * q))
  let sP := Iv.sqrtNonneg (Iv.ofRat (q - p) (2 * q))
  { cosP := cP, tanP := Iv.divPos sP cP,
    cosM := sP, tanM := Iv.divPos cP sP,
    nSubP := nSubP, nSubM := nSubM }

/-- Certified per-step survival upper bound `P_in_ub(t)` for `N_64^(2)` via closed-form 7-design dual. -/
def Iv.stepPInN64Dual (hIv normP1Iv normP2Iv : Iv)
    (p1CoeffsRev : List Iv) (p1TailCoef : Iv) (bm bm1 : List Iv)
    (ang0 : IvAngleEntry) (a1 a2 a3 a4 a5 : IvSymAnglePair) (tIv : Iv) : Option ℤ :=
  if 0 ≤ tIv.1 then
    forceIv (Iv.sqrtNonneg tIv) fun rIv =>
    if 0 < rIv.1 then
      forceIv (Iv.divPos hIv rIv) fun cIv =>
      if 0 ≤ cIv.1 then
        match Iv.p1SphereEvenOpt 32 normP1Iv p1CoeffsRev p1TailCoef cIv with
        | none => none
        | some p1Iv =>
          forceIv p1Iv fun p1Iv =>
          let evalPair (a : IvSymAnglePair) : Option ℤ :=
            if 0 < a.cosP.1 && 0 < a.cosM.1 && 1 ≤ a.nSubP && 1 ≤ a.nSubM then
              match Iv.p2CapOverlapUB 32 normP2Iv bm bm1 true a.nSubP a.cosP a.tanP cIv.1,
                    Iv.p2CapOverlapUB 32 normP2Iv bm bm1 true a.nSubM a.cosM a.tanM cIv.1 with
              | some uP, some uM => forceInt (uP + uM) some
              | _, _ => none
            else none
          if 0 < ang0.cosA.1 && 1 ≤ ang0.nSub then
            match Iv.p2CapOverlapUB 32 normP2Iv bm bm1 true ang0.nSub ang0.cosA ang0.tanA cIv.1,
                  evalPair a1, evalPair a2, evalPair a3, evalPair a4, evalPair a5 with
            | some u0, some u1, some u2, some u3, some u4, some u5 =>
              forceInt u0 fun u0 => forceInt u1 fun u1 => forceInt u2 fun u2 =>
              forceInt u3 fun u3 => forceInt u4 fun u4 => forceInt u5 fun u5 =>
              if 350 * u1 + 35 * u3 ≤ 448 * u0 + 160 * u2 + u5 &&
                 840 * u1 + 35 * u4 ≤ 1134 * u0 + 300 * u2 + 8 * u5 then
                let e1Lo : ℤ := 310210560 * p1Iv.1
                let objHi : ℤ := 183916656 * u0 + 5390000 * u1 + 57474375 * u2 + 282576 * u5
                let e2Hi : ℤ := 155105280 * objHi
                forceInt (Iv.pInFromE1E2 e1Lo e2Hi) some
              else none
            | _, _, _, _, _, _ => none
          else none
      else none
    else none
  else none

/-- Certified per-step survival upper bound `P_in_ub(t)` for `Ne_64` via closed-form 3-design dual. -/
def Iv.stepPInNe64Dual (hIv normP1Iv normP2Iv : Iv)
    (p1CoeffsRev : List Iv) (p1TailCoef : Iv) (bm bm1 : List Iv)
    (ang0 : IvAngleEntry) (a1 a2 a3 a4 a5 a6 : IvSymAnglePair) (tIv : Iv) : Option ℤ :=
  if 0 ≤ tIv.1 then
    forceIv (Iv.sqrtNonneg tIv) fun rIv =>
    if 0 < rIv.1 then
      forceIv (Iv.divPos hIv rIv) fun cIv =>
      if 0 ≤ cIv.1 then
        match Iv.p1SphereEvenOpt 32 normP1Iv p1CoeffsRev p1TailCoef cIv with
        | none => none
        | some p1Iv =>
          forceIv p1Iv fun p1Iv =>
          let evalPair (a : IvSymAnglePair) : Option ℤ :=
            if 0 < a.cosP.1 && 0 < a.cosM.1 && 1 ≤ a.nSubP && 1 ≤ a.nSubM then
              match Iv.p2CapOverlapUB 32 normP2Iv bm bm1 true a.nSubP a.cosP a.tanP cIv.1,
                    Iv.p2CapOverlapUB 32 normP2Iv bm bm1 true a.nSubM a.cosM a.tanM cIv.1 with
              | some uP, some uM => forceInt (uP + uM) some
              | _, _ => none
            else none
          if 0 < ang0.cosA.1 && 1 ≤ ang0.nSub then
            match Iv.p2CapOverlapUB 32 normP2Iv bm bm1 true ang0.nSub ang0.cosA ang0.tanA cIv.1,
                  evalPair a1, evalPair a2, evalPair a3, evalPair a4, evalPair a5, evalPair a6 with
            | some u0, some u1, some u2, some u3, some u4, some u5, some u6 =>
              forceInt u0 fun u0 => forceInt u1 fun u1 => forceInt u2 fun u2 =>
              forceInt u3 fun u3 => forceInt u4 fun u4 => forceInt u5 fun u5 => forceInt u6 fun u6 =>
              if 36 * u1 ≤ 70 * u0 + u6 &&
                 36 * u2 ≤ 64 * u0 + 4 * u6 &&
                 36 * u3 ≤ 54 * u0 + 9 * u6 &&
                 36 * u4 ≤ 40 * u0 + 16 * u6 &&
                 36 * u5 ≤ 22 * u0 + 25 * u6 then
                let e1Lo : ℤ := 138458880 * p1Iv.1
                let objHi : ℤ := 129805206 * u0 + 4326836 * u6
                let e2Hi : ℤ := 69229440 * objHi
                forceInt (Iv.pInFromE1E2 e1Lo e2Hi) some
              else none
            | _, _, _, _, _, _, _ => none
          else none
      else none
    else none
  else none

private lemma evalSymPair_sound {c : ℝ} {normP2Iv : Iv} {cLo u : ℤ} {p q : ℤ} {a : IvSymAnglePair}
    (hq : 0 < q) (hp1 : -q < p) (hp2 : p < q)
    (hc0 : 0 ≤ c) (hcLo0 : 0 ≤ cLo) (hcLo_le : (cLo : ℝ) / ivScaleR ≤ c)
    (hnorm0 : 0 ≤ normP2Iv.1) (hnorm : Iv.Contains ((2 * (32 : ℝ) - 2) / Real.pi) normP2Iv)
    (ha_eq : a = mkIvSymAnglePair p q a.nSubP a.nSubM)
    (hLCp : PrekopaLogConcave 30 ((p : ℝ) / (q : ℝ)))
    (hLCm : PrekopaLogConcave 30 (-((p : ℝ) / (q : ℝ))))
    (heval : (if 0 < a.cosP.1 && 0 < a.cosM.1 && 1 ≤ a.nSubP && 1 ≤ a.nSubM then
      match Iv.p2CapOverlapUB 32 normP2Iv (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
              true a.nSubP a.cosP a.tanP cLo,
            Iv.p2CapOverlapUB 32 normP2Iv (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
              true a.nSubM a.cosM a.tanM cLo with
      | some uP, some uM => some (uP + uM)
      | _, _ => none
      else none) = some u) :
    p2CapOverlapEven 32 c ((p : ℝ) / (q : ℝ)) + p2CapOverlapEven 32 c (-((p : ℝ) / (q : ℝ))) ≤
      (u : ℝ) / ivScaleR := by
  split_ifs at heval with hg
  cases hp : Iv.p2CapOverlapUB 32 normP2Iv (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
      true a.nSubP a.cosP a.tanP cLo with
  | none => simp [hp] at heval
  | some uP =>
    cases hm : Iv.p2CapOverlapUB 32 normP2Iv (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
        true a.nSubM a.cosM a.tanM cLo with
    | none => simp [hp, hm] at heval
    | some uM =>
      simp only [hp, hm, Option.some.injEq] at heval
      rw [← heval, Int.cast_add, add_div]
      have h1 : 0 < a.cosP.1 := by
        have := (Bool.and_eq_true_iff.mp hg).1
        have := (Bool.and_eq_true_iff.mp this).1
        simpa using (Bool.and_eq_true_iff.mp this).1
      have h2 : 0 < a.cosM.1 := by
        have := (Bool.and_eq_true_iff.mp hg).1
        have := (Bool.and_eq_true_iff.mp this).1
        simpa using (Bool.and_eq_true_iff.mp this).2
      have h3 : 1 ≤ a.nSubP := by
        have := (Bool.and_eq_true_iff.mp hg).1
        simpa using (Bool.and_eq_true_iff.mp this).2
      have h4 : 1 ≤ a.nSubM := by simpa using (Bool.and_eq_true_iff.mp hg).2
      have hP_ang := mkIvAngleEntry_sound p q hq hp1 hp2 1 a.nSubP
      have hM_ang := mkIvAngleEntry_sound (-p) q hq (by omega) (by omega) 1 a.nSubM
      have hcosP_eq : a.cosP = (mkIvAngleEntry p q 1 a.nSubP).cosA := by
        rw [ha_eq]; rfl
      have htanP_eq : a.tanP = (mkIvAngleEntry p q 1 a.nSubP).tanA := by
        rw [ha_eq]; rfl
      have hcosM_eq : a.cosM = (mkIvAngleEntry (-p) q 1 a.nSubM).cosA := by
        rw [ha_eq]; unfold mkIvSymAnglePair mkIvAngleEntry
        simp only [sub_eq_add_neg]
      have htanM_eq : a.tanM = (mkIvAngleEntry (-p) q 1 a.nSubM).tanA := by
        rw [ha_eq]; unfold mkIvSymAnglePair mkIvAngleEntry
        simp only [sub_eq_add_neg, neg_neg]
      have hcosP_iv : Iv.Contains (Real.sqrt ((1 + (p : ℝ) / (q : ℝ)) / 2)) a.cosP := by
        rw [hcosP_eq]; exact hP_ang.2.2.1
      have htanP_iv : Iv.Contains (Real.sqrt ((1 - (p : ℝ) / (q : ℝ)) / 2) /
          Real.sqrt ((1 + (p : ℝ) / (q : ℝ)) / 2)) a.tanP := by
        rw [htanP_eq]; apply hP_ang.2.2.2; rwa [← hcosP_eq]
      have hneg_cast : ((-p : ℤ) : ℝ) / (q : ℝ) = -((p : ℝ) / (q : ℝ)) := by push_cast; ring
      have hcosM_iv : Iv.Contains (Real.sqrt ((1 + -((p : ℝ) / (q : ℝ))) / 2)) a.cosM := by
        rw [hcosM_eq, ← hneg_cast]; exact hM_ang.2.2.1
      have htanM_iv : Iv.Contains (Real.sqrt ((1 - -((p : ℝ) / (q : ℝ))) / 2) /
          Real.sqrt ((1 + -((p : ℝ) / (q : ℝ))) / 2)) a.tanM := by
        rw [htanM_eq, ← hneg_cast]; apply hM_ang.2.2.2; rwa [← hcosM_eq]
      have huP := iv_p2CapOverlapUB_sound 32 a.nSubP (by omega) h3 hP_ang.1 hP_ang.2.1
        hc0 hcLo0 hcLo_le hnorm0 hnorm h1 hcosP_iv htanP_iv (fun _ => hLCp) hp
      have huM := iv_p2CapOverlapUB_sound 32 a.nSubM (by omega) h4
        (by rw [← hneg_cast]; exact hM_ang.1) (by rw [← hneg_cast]; exact hM_ang.2.1)
        hc0 hcLo0 hcLo_le hnorm0 hnorm h2 hcosM_iv htanM_iv (fun _ => hLCm) hm
      linarith [huP.2, huM.2]

theorem iv_stepPInN64Dual_sound (J : ℕ) (hJ : 1 ≤ J)
    {M : VoronoiCDFModel 32} {h : ℝ} (hh0 : 0 < h)
    (hSpec : HasMinimalShellDesignBound 32 M 310210560 h
      [(1 / 10 : ℚ), 2 / 10, 3 / 10, 4 / 10, 5 / 10] N64DesignConstraint)
    (hLC : ∀ c ∈ ([0, 1 / 10, -(1 / 10), 2 / 10, -(2 / 10), 3 / 10, -(3 / 10),
                    4 / 10, -(4 / 10), 5 / 10, -(5 / 10)] : List ℝ), PrekopaLogConcave 30 c)
    {hIv normP1Iv normP2Iv : Iv}
    (hh_iv : Iv.Contains h hIv)
    (hnormP1_0 : 0 ≤ normP1Iv.1)
    (hnormP1 : Iv.Contains ((doubleFactEven 31 : ℝ) / ((doubleFactOdd 31 : ℝ) * Real.pi)) normP1Iv)
    (hnormP2_0 : 0 ≤ normP2Iv.1)
    (hnormP2 : Iv.Contains ((2 * (32 : ℝ) - 2) / Real.pi) normP2Iv)
    {n0 n1p n1m n2p n2m n3p n3m n4p n4m n5p n5m : ℕ}
    {t : ℝ} {tIv : Iv} {pInHi : ℤ}
    (ht_gt : h ^ 2 < t) (ht_iv : Iv.Contains t tIv)
    (heval : Iv.stepPInN64Dual hIv normP1Iv normP2Iv
      (ivP1Coeffs 32 J).1 (ivP1Coeffs 32 J).2
      (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
      (mkIvAngleEntry 0 1 1 n0)
      (mkIvSymAnglePair 1 10 n1p n1m) (mkIvSymAnglePair 2 10 n2p n2m)
      (mkIvSymAnglePair 3 10 n3p n3m) (mkIvSymAnglePair 4 10 n4p n4m)
      (mkIvSymAnglePair 5 10 n5p n5m) tIv = some pInHi) :
    0 ≤ pInHi ∧ M.P_in t ≤ (pInHi : ℝ) / ivScaleR := by
  have hs := ivScaleR_pos
  unfold Iv.stepPInN64Dual at heval
  simp only [forceIv_eq, forceInt_eq] at heval
  have ht0 : 0 ≤ tIv.1 := by by_contra h; simp [h] at heval
  simp only [ht0, ↓reduceIte] at heval
  set rIv := Iv.sqrtNonneg tIv
  have hrp : 0 < rIv.1 := by by_contra h; simp [h] at heval
  simp only [hrp, ↓reduceIte] at heval
  set cIv := Iv.divPos hIv rIv
  have hc0 : 0 ≤ cIv.1 := by by_contra h; simp [h] at heval
  simp only [hc0, ↓reduceIte] at heval
  cases hp1 : Iv.p1SphereEvenOpt 32 normP1Iv (ivP1Coeffs 32 J).1 (ivP1Coeffs 32 J).2 cIv with
  | none => simp [hp1] at heval
  | some p1Iv =>
    simp only [hp1] at heval
    have hn0_sub : (mkIvAngleEntry 0 1 1 n0).nSub = n0 := rfl
    rw [hn0_sub] at heval
    have hang0_g : (0 < (mkIvAngleEntry 0 1 1 n0).cosA.1 && 1 ≤ n0) = true := by
      by_contra h; simp only [h, ↓reduceIte, reduceCtorEq] at heval
    simp only [hang0_g, ↓reduceIte] at heval
    set evalPair := fun (a : IvSymAnglePair) =>
      if 0 < a.cosP.1 && 0 < a.cosM.1 && 1 ≤ a.nSubP && 1 ≤ a.nSubM then
        match Iv.p2CapOverlapUB 32 normP2Iv (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
                true a.nSubP a.cosP a.tanP cIv.1,
              Iv.p2CapOverlapUB 32 normP2Iv (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
                true a.nSubM a.cosM a.tanM cIv.1 with
        | some uP, some uM => some (uP + uM)
        | _, _ => none
      else none
    cases hu0 : Iv.p2CapOverlapUB 32 normP2Iv (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
        true n0 (mkIvAngleEntry 0 1 1 n0).cosA (mkIvAngleEntry 0 1 1 n0).tanA cIv.1 with
    | none => simp only [hu0, reduceCtorEq] at heval
    | some u0 =>
      cases hu1 : evalPair (mkIvSymAnglePair 1 10 n1p n1m) with
      | none => simp only [hu0, evalPair, hu1, reduceCtorEq] at heval
      | some u1 =>
        cases hu2 : evalPair (mkIvSymAnglePair 2 10 n2p n2m) with
        | none => simp only [hu0, evalPair, hu1, hu2, reduceCtorEq] at heval
        | some u2 =>
          cases hu3 : evalPair (mkIvSymAnglePair 3 10 n3p n3m) with
          | none => simp only [hu0, evalPair, hu1, hu2, hu3, reduceCtorEq] at heval
          | some u3 =>
            cases hu4 : evalPair (mkIvSymAnglePair 4 10 n4p n4m) with
            | none => simp only [hu0, evalPair, hu1, hu2, hu3, hu4, reduceCtorEq] at heval
            | some u4 =>
              cases hu5 : evalPair (mkIvSymAnglePair 5 10 n5p n5m) with
              | none => simp only [hu0, evalPair, hu1, hu2, hu3, hu4, hu5, reduceCtorEq] at heval
              | some u5 =>
                simp only [hu0, evalPair, hu1, hu2, hu3, hu4, hu5] at heval
                have hdual : (350 * u1 + 35 * u3 ≤ 448 * u0 + 160 * u2 + u5 &&
                    840 * u1 + 35 * u4 ≤ 1134 * u0 + 300 * u2 + 8 * u5) = true := by
                  by_contra h; simp only [h, ↓reduceIte, reduceCtorEq] at heval
                simp only [hdual, ↓reduceIte, Option.some.injEq] at heval
                rw [← heval]
                have hr_iv : Iv.Contains (Real.sqrt t) rIv := iv_sqrt_nonneg_sound ht0 ht_iv
                have hc_iv : Iv.Contains (h / Real.sqrt t) cIv := iv_div_pos_sound hrp hh_iv hr_iv
                have ht_pos : 0 < t := lt_of_le_of_lt (sq_nonneg h) ht_gt
                have hc_pos : 0 < h / Real.sqrt t := div_pos hh0 (Real.sqrt_pos.mpr ht_pos)
                have hp1_s := iv_p1SphereEvenOpt_sound 32 J (by omega) hJ hnormP1_0 hnormP1 hc_pos hc_iv hp1
                have hang0_pos : 0 < (mkIvAngleEntry 0 1 1 n0).cosA.1 := by
                  simpa using (Bool.and_eq_true_iff.mp hang0_g).1
                have hn0_pos : 1 ≤ n0 := by simpa using (Bool.and_eq_true_iff.mp hang0_g).2
                have ha0_s := mkIvAngleEntry_sound 0 1 (by omega) (by omega) (by omega) 1 n0
                have hU0 : p2CapOverlapEven 32 (h / Real.sqrt t) 0 ≤ (u0 : ℝ) / ivScaleR := by
                  have h0 := iv_p2CapOverlapUB_sound 32 n0 (by omega) hn0_pos ha0_s.1 ha0_s.2.1
                    (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 hang0_pos
                    ha0_s.2.2.1 (ha0_s.2.2.2 hang0_pos)
                    (fun _ => by simp only [Int.cast_zero, Int.cast_one, zero_div]; exact hLC 0 (by simp)) hu0
                  simpa using h0.2
                have hU1 := evalSymPair_sound (p := 1) (q := 10) (by omega) (by omega) (by omega)
                  (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 rfl
                  (by push_cast; exact hLC _ (by simp)) (by push_cast; exact hLC _ (by simp)) hu1
                have hU2 := evalSymPair_sound (p := 2) (q := 10) (by omega) (by omega) (by omega)
                  (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 rfl
                  (by push_cast; exact hLC _ (by simp)) (by push_cast; exact hLC _ (by simp)) hu2
                have hU3 := evalSymPair_sound (p := 3) (q := 10) (by omega) (by omega) (by omega)
                  (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 rfl
                  (by push_cast; exact hLC _ (by simp)) (by push_cast; exact hLC _ (by simp)) hu3
                have hU4 := evalSymPair_sound (p := 4) (q := 10) (by omega) (by omega) (by omega)
                  (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 rfl
                  (by push_cast; exact hLC _ (by simp)) (by push_cast; exact hLC _ (by simp)) hu4
                have hU5 := evalSymPair_sound (p := 5) (q := 10) (by omega) (by omega) (by omega)
                  (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 rfl
                  (by push_cast; exact hLC _ (by simp)) (by push_cast; exact hLC _ (by simp)) hu5
                obtain ⟨x0, xs, E1, E2, hx0, hxs_nn, hlen, hD, hE1, hE2_nn, hE2_ub, hDS, hCE⟩ := hSpec t ht_gt
                rcases xs with _ | ⟨x1, _ | ⟨x2, _ | ⟨x3, _ | ⟨x4, _ | ⟨x5, _ | _⟩⟩⟩⟩⟩ <;> simp at hlen
                have hx1 : 0 ≤ x1 := hxs_nn x1 (by simp)
                have hx2 : 0 ≤ x2 := hxs_nn x2 (by simp)
                have hx3 : 0 ≤ x3 := hxs_nn x3 (by simp)
                have hx4 : 0 ≤ x4 := hxs_nn x4 (by simp)
                have hx5 : 0 ≤ x5 := hxs_nn x5 (by simp)
                have hd3_int : 350 * u1 + 35 * u3 ≤ 448 * u0 + 160 * u2 + u5 := by
                  simpa using (Bool.and_eq_true_iff.mp hdual).1
                have hd4_int : 840 * u1 + 35 * u4 ≤ 1134 * u0 + 300 * u2 + 8 * u5 := by
                  simpa using (Bool.and_eq_true_iff.mp hdual).2
                have hd3_R : 350 * ((u1 : ℝ) / ivScaleR) + 35 * ((u3 : ℝ) / ivScaleR) ≤
                    448 * ((u0 : ℝ) / ivScaleR) + 160 * ((u2 : ℝ) / ivScaleR) + ((u5 : ℝ) / ivScaleR) := by
                  have hZ : ((350 * u1 + 35 * u3 : ℤ) : ℝ) ≤ ((448 * u0 + 160 * u2 + u5 : ℤ) : ℝ) := by
                    exact_mod_cast hd3_int
                  have hD := div_le_div_of_nonneg_right hZ (le_of_lt hs)
                  simp only [Int.cast_add, Int.cast_mul, Int.cast_ofNat, add_div, mul_div_assoc] at hD
                  linarith
                have hd4_R : 840 * ((u1 : ℝ) / ivScaleR) + 35 * ((u4 : ℝ) / ivScaleR) ≤
                    1134 * ((u0 : ℝ) / ivScaleR) + 300 * ((u2 : ℝ) / ivScaleR) + 8 * ((u5 : ℝ) / ivScaleR) := by
                  have hZ : ((840 * u1 + 35 * u4 : ℤ) : ℝ) ≤ ((1134 * u0 + 300 * u2 + 8 * u5 : ℤ) : ℝ) := by
                    exact_mod_cast hd4_int
                  have hD := div_le_div_of_nonneg_right hZ (le_of_lt hs)
                  simp only [Int.cast_add, Int.cast_mul, Int.cast_ofNat, add_div, mul_div_assoc] at hD
                  linarith
                have hdual_b := n64_7design_dual_bound hx3 hx4 hD hd3_R hd4_R
                simp only [List.bind_eq_flatMap, List.flatMap_cons, List.flatMap_nil, List.pure_def,
                  List.cons_append, List.nil_append, List.zipWith_cons_cons, List.zipWith_nil_left,
                  List.sum_cons, List.sum_nil, add_zero, Rat.cast_div, Rat.cast_ofNat, Rat.cast_one] at hE2_ub
                have hsum_le : x0 * p2CapOverlapEven 32 (h / Real.sqrt t) 0 +
                    (x1 * (p2CapOverlapEven 32 (h / Real.sqrt t) (1 / 10) + p2CapOverlapEven 32 (h / Real.sqrt t) (-(1 / 10))) +
                     (x2 * (p2CapOverlapEven 32 (h / Real.sqrt t) (2 / 10) + p2CapOverlapEven 32 (h / Real.sqrt t) (-(2 / 10))) +
                      (x3 * (p2CapOverlapEven 32 (h / Real.sqrt t) (3 / 10) + p2CapOverlapEven 32 (h / Real.sqrt t) (-(3 / 10))) +
                       (x4 * (p2CapOverlapEven 32 (h / Real.sqrt t) (4 / 10) + p2CapOverlapEven 32 (h / Real.sqrt t) (-(4 / 10))) +
                        x5 * (p2CapOverlapEven 32 (h / Real.sqrt t) (5 / 10) + p2CapOverlapEven 32 (h / Real.sqrt t) (-(5 / 10))))))) ≤
                    x0 * ((u0 : ℝ) / ivScaleR) + x1 * ((u1 : ℝ) / ivScaleR) + x2 * ((u2 : ℝ) / ivScaleR) +
                    x3 * ((u3 : ℝ) / ivScaleR) + x4 * ((u4 : ℝ) / ivScaleR) + x5 * ((u5 : ℝ) / ivScaleR) := by
                  have hq1 : ((1 : ℤ) : ℝ) / ((10 : ℤ) : ℝ) = (1 / 10 : ℝ) := by norm_num
                  have hq2 : ((2 : ℤ) : ℝ) / ((10 : ℤ) : ℝ) = (2 / 10 : ℝ) := by norm_num
                  have hq3 : ((3 : ℤ) : ℝ) / ((10 : ℤ) : ℝ) = (3 / 10 : ℝ) := by norm_num
                  have hq4 : ((4 : ℤ) : ℝ) / ((10 : ℤ) : ℝ) = (4 / 10 : ℝ) := by norm_num
                  have hq5 : ((5 : ℤ) : ℝ) / ((10 : ℤ) : ℝ) = (5 / 10 : ℝ) := by norm_num
                  rw [hq1] at hU1; rw [hq2] at hU2; rw [hq3] at hU3; rw [hq4] at hU4; rw [hq5] at hU5
                  linarith [mul_le_mul_of_nonneg_left hU0 hx0, mul_le_mul_of_nonneg_left hU1 hx1,
                    mul_le_mul_of_nonneg_left hU2 hx2, mul_le_mul_of_nonneg_left hU3 hx3,
                    mul_le_mul_of_nonneg_left hU4 hx4, mul_le_mul_of_nonneg_left hU5 hx5]
                have hE1_lo : ((310210560 * p1Iv.1 : ℤ) : ℝ) / ivScaleR ≤ E1 := by
                  push_cast; rw [mul_div_assoc]
                  exact le_trans (mul_le_mul_of_nonneg_left hp1_s.1 (by norm_num)) hE1
                have hE2_hi : E2 ≤ ((155105280 * (183916656 * u0 + 5390000 * u1 + 57474375 * u2 + 282576 * u5) : ℤ) : ℝ) / ivScaleR := by
                  have h1 : E2 ≤ (155105280 : ℝ) * (183916656 * ((u0 : ℝ) / ivScaleR) +
                      5390000 * ((u1 : ℝ) / ivScaleR) + 57474375 * ((u2 : ℝ) / ivScaleR) +
                      282576 * ((u5 : ℝ) / ivScaleR)) := by
                    have h2 := mul_le_mul_of_nonneg_left (le_trans hsum_le hdual_b)
                      (by norm_num : (0 : ℝ) ≤ (310210560 : ℝ) / 2)
                    linarith [hE2_ub, h2]
                  simp only [Int.cast_mul, Int.cast_add, Int.cast_ofNat, mul_div_assoc, add_div]
                  linarith
                have hPin_le1 : M.P_in t ≤ 1 := by
                  by_cases hpos : 0 < E1 + 2 * E2
                  · have hce := hCE hpos; have : 0 ≤ E1 ^ 2 / (E1 + 2 * E2) := div_nonneg (sq_nonneg E1) (le_of_lt hpos); linarith
                  · have hE1_nn : 0 ≤ E1 := le_trans (mul_nonneg (by positivity) (by
                      unfold p1SphereEven; split_ifs
                      · exact mul_nonneg (by have := Real.pi_pos; positivity)
                          (intervalIntegral.integral_nonneg (Real.sqrt_nonneg _) fun u hu => div_nonneg (pow_nonneg hu.1 _) (Real.sqrt_nonneg _))
                      · exact le_refl 0)) hE1
                    have hd1 := hDS 1 (le_refl 1)
                    have : E1 = 0 := by linarith
                    have : E2 = 0 := by linarith
                    rw [‹E1 = 0›, ‹E2 = 0›] at hd1; norm_num at hd1; linarith
                exact iv_pInFromE1E2_sound hE1_lo hE2_nn hE2_hi hPin_le1 hDS hCE

theorem iv_stepPInNe64Dual_sound (J : ℕ) (hJ : 1 ≤ J)
    {M : VoronoiCDFModel 32} {h : ℝ} (hh0 : 0 < h)
    (hSpec : HasMinimalShellDesignBound 32 M 138458880 h
      [(1 / 12 : ℚ), 2 / 12, 3 / 12, 4 / 12, 5 / 12, 6 / 12] Ne64DesignConstraint)
    (hLC : ∀ c ∈ ([0, 1 / 12, -(1 / 12), 2 / 12, -(2 / 12), 3 / 12, -(3 / 12),
                    4 / 12, -(4 / 12), 5 / 12, -(5 / 12), 6 / 12, -(6 / 12)] : List ℝ), PrekopaLogConcave 30 c)
    {hIv normP1Iv normP2Iv : Iv}
    (hh_iv : Iv.Contains h hIv)
    (hnormP1_0 : 0 ≤ normP1Iv.1)
    (hnormP1 : Iv.Contains ((doubleFactEven 31 : ℝ) / ((doubleFactOdd 31 : ℝ) * Real.pi)) normP1Iv)
    (hnormP2_0 : 0 ≤ normP2Iv.1)
    (hnormP2 : Iv.Contains ((2 * (32 : ℝ) - 2) / Real.pi) normP2Iv)
    {n0 n1p n1m n2p n2m n3p n3m n4p n4m n5p n5m n6p n6m : ℕ}
    {t : ℝ} {tIv : Iv} {pInHi : ℤ}
    (ht_gt : h ^ 2 < t) (ht_iv : Iv.Contains t tIv)
    (heval : Iv.stepPInNe64Dual hIv normP1Iv normP2Iv
      (ivP1Coeffs 32 J).1 (ivP1Coeffs 32 J).2
      (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
      (mkIvAngleEntry 0 1 1 n0)
      (mkIvSymAnglePair 1 12 n1p n1m) (mkIvSymAnglePair 2 12 n2p n2m)
      (mkIvSymAnglePair 3 12 n3p n3m) (mkIvSymAnglePair 4 12 n4p n4m)
      (mkIvSymAnglePair 5 12 n5p n5m) (mkIvSymAnglePair 6 12 n6p n6m) tIv = some pInHi) :
    0 ≤ pInHi ∧ M.P_in t ≤ (pInHi : ℝ) / ivScaleR := by
  have hs := ivScaleR_pos
  unfold Iv.stepPInNe64Dual at heval
  simp only [forceIv_eq, forceInt_eq] at heval
  have ht0 : 0 ≤ tIv.1 := by by_contra h; simp [h] at heval
  simp only [ht0, ↓reduceIte] at heval
  set rIv := Iv.sqrtNonneg tIv
  have hrp : 0 < rIv.1 := by by_contra h; simp [h] at heval
  simp only [hrp, ↓reduceIte] at heval
  set cIv := Iv.divPos hIv rIv
  have hc0 : 0 ≤ cIv.1 := by by_contra h; simp [h] at heval
  simp only [hc0, ↓reduceIte] at heval
  cases hp1 : Iv.p1SphereEvenOpt 32 normP1Iv (ivP1Coeffs 32 J).1 (ivP1Coeffs 32 J).2 cIv with
  | none => simp [hp1] at heval
  | some p1Iv =>
    simp only [hp1] at heval
    have hn0_sub : (mkIvAngleEntry 0 1 1 n0).nSub = n0 := rfl
    rw [hn0_sub] at heval
    have hang0_g : (0 < (mkIvAngleEntry 0 1 1 n0).cosA.1 && 1 ≤ n0) = true := by
      by_contra h; simp only [h, ↓reduceIte, reduceCtorEq] at heval
    simp only [hang0_g, ↓reduceIte] at heval
    set evalPair := fun (a : IvSymAnglePair) =>
      if 0 < a.cosP.1 && 0 < a.cosM.1 && 1 ≤ a.nSubP && 1 ≤ a.nSubM then
        match Iv.p2CapOverlapUB 32 normP2Iv (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
                true a.nSubP a.cosP a.tanP cIv.1,
              Iv.p2CapOverlapUB 32 normP2Iv (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
                true a.nSubM a.cosM a.tanM cIv.1 with
        | some uP, some uM => some (uP + uM)
        | _, _ => none
      else none
    cases hu0 : Iv.p2CapOverlapUB 32 normP2Iv (ivBernsteinCoeffs 30) (ivBernsteinCoeffs 29)
        true n0 (mkIvAngleEntry 0 1 1 n0).cosA (mkIvAngleEntry 0 1 1 n0).tanA cIv.1 with
    | none => simp only [hu0, reduceCtorEq] at heval
    | some u0 =>
      cases hu1 : evalPair (mkIvSymAnglePair 1 12 n1p n1m) with
      | none => simp only [hu0, evalPair, hu1, reduceCtorEq] at heval
      | some u1 =>
        cases hu2 : evalPair (mkIvSymAnglePair 2 12 n2p n2m) with
        | none => simp only [hu0, evalPair, hu1, hu2, reduceCtorEq] at heval
        | some u2 =>
          cases hu3 : evalPair (mkIvSymAnglePair 3 12 n3p n3m) with
          | none => simp only [hu0, evalPair, hu1, hu2, hu3, reduceCtorEq] at heval
          | some u3 =>
            cases hu4 : evalPair (mkIvSymAnglePair 4 12 n4p n4m) with
            | none => simp only [hu0, evalPair, hu1, hu2, hu3, hu4, reduceCtorEq] at heval
            | some u4 =>
              cases hu5 : evalPair (mkIvSymAnglePair 5 12 n5p n5m) with
              | none => simp only [hu0, evalPair, hu1, hu2, hu3, hu4, hu5, reduceCtorEq] at heval
              | some u5 =>
                cases hu6 : evalPair (mkIvSymAnglePair 6 12 n6p n6m) with
                | none => simp only [hu0, evalPair, hu1, hu2, hu3, hu4, hu5, hu6, reduceCtorEq] at heval
                | some u6 =>
                  simp only [hu0, evalPair, hu1, hu2, hu3, hu4, hu5, hu6] at heval
                  have hdual : (36 * u1 ≤ 70 * u0 + u6 &&
                      36 * u2 ≤ 64 * u0 + 4 * u6 &&
                      36 * u3 ≤ 54 * u0 + 9 * u6 &&
                      36 * u4 ≤ 40 * u0 + 16 * u6 &&
                      36 * u5 ≤ 22 * u0 + 25 * u6) = true := by
                    by_contra h; simp only [h, ↓reduceIte, reduceCtorEq] at heval
                  simp only [hdual, ↓reduceIte, Option.some.injEq] at heval
                  rw [← heval]
                  have hr_iv : Iv.Contains (Real.sqrt t) rIv := iv_sqrt_nonneg_sound ht0 ht_iv
                  have hc_iv : Iv.Contains (h / Real.sqrt t) cIv := iv_div_pos_sound hrp hh_iv hr_iv
                  have ht_pos : 0 < t := lt_of_le_of_lt (sq_nonneg h) ht_gt
                  have hc_pos : 0 < h / Real.sqrt t := div_pos hh0 (Real.sqrt_pos.mpr ht_pos)
                  have hp1_s := iv_p1SphereEvenOpt_sound 32 J (by omega) hJ hnormP1_0 hnormP1 hc_pos hc_iv hp1
                  have hang0_pos : 0 < (mkIvAngleEntry 0 1 1 n0).cosA.1 := by
                    simpa using (Bool.and_eq_true_iff.mp hang0_g).1
                  have hn0_pos : 1 ≤ n0 := by simpa using (Bool.and_eq_true_iff.mp hang0_g).2
                  have ha0_s := mkIvAngleEntry_sound 0 1 (by omega) (by omega) (by omega) 1 n0
                  have hU0 : p2CapOverlapEven 32 (h / Real.sqrt t) 0 ≤ (u0 : ℝ) / ivScaleR := by
                    have h0 := iv_p2CapOverlapUB_sound 32 n0 (by omega) hn0_pos ha0_s.1 ha0_s.2.1
                      (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 hang0_pos
                      ha0_s.2.2.1 (ha0_s.2.2.2 hang0_pos)
                      (fun _ => by simp only [Int.cast_zero, Int.cast_one, zero_div]; exact hLC 0 (by simp)) hu0
                    simpa using h0.2
                  have hU1 := evalSymPair_sound (p := 1) (q := 12) (by omega) (by omega) (by omega)
                    (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 rfl
                    (by push_cast; exact hLC _ (by simp)) (by push_cast; exact hLC _ (by simp)) hu1
                  have hU2 := evalSymPair_sound (p := 2) (q := 12) (by omega) (by omega) (by omega)
                    (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 rfl
                    (by push_cast; exact hLC _ (by simp)) (by push_cast; exact hLC _ (by simp)) hu2
                  have hU3 := evalSymPair_sound (p := 3) (q := 12) (by omega) (by omega) (by omega)
                    (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 rfl
                    (by push_cast; exact hLC _ (by simp)) (by push_cast; exact hLC _ (by simp)) hu3
                  have hU4 := evalSymPair_sound (p := 4) (q := 12) (by omega) (by omega) (by omega)
                    (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 rfl
                    (by push_cast; exact hLC _ (by simp)) (by push_cast; exact hLC _ (by simp)) hu4
                  have hU5 := evalSymPair_sound (p := 5) (q := 12) (by omega) (by omega) (by omega)
                    (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 rfl
                    (by push_cast; exact hLC _ (by simp)) (by push_cast; exact hLC _ (by simp)) hu5
                  have hU6 := evalSymPair_sound (p := 6) (q := 12) (by omega) (by omega) (by omega)
                    (le_of_lt hc_pos) hc0 hc_iv.1 hnormP2_0 hnormP2 rfl
                    (by push_cast; exact hLC _ (by simp)) (by push_cast; exact hLC _ (by simp)) hu6
                  obtain ⟨x0, xs, E1, E2, hx0, hxs_nn, hlen, hD, hE1, hE2_nn, hE2_ub, hDS, hCE⟩ := hSpec t ht_gt
                  rcases xs with _ | ⟨x1, _ | ⟨x2, _ | ⟨x3, _ | ⟨x4, _ | ⟨x5, _ | ⟨x6, _ | _⟩⟩⟩⟩⟩⟩ <;> simp at hlen
                  have hx1 : 0 ≤ x1 := hxs_nn x1 (by simp)
                  have hx2 : 0 ≤ x2 := hxs_nn x2 (by simp)
                  have hx3 : 0 ≤ x3 := hxs_nn x3 (by simp)
                  have hx4 : 0 ≤ x4 := hxs_nn x4 (by simp)
                  have hx5 : 0 ≤ x5 := hxs_nn x5 (by simp)
                  have hx6 : 0 ≤ x6 := hxs_nn x6 (by simp)
                  have hd5_int : 36 * u5 ≤ 22 * u0 + 25 * u6 := by
                    simpa using (Bool.and_eq_true_iff.mp hdual).2
                  have hdual14 := (Bool.and_eq_true_iff.mp hdual).1
                  have hd4_int : 36 * u4 ≤ 40 * u0 + 16 * u6 := by
                    simpa using (Bool.and_eq_true_iff.mp hdual14).2
                  have hdual13 := (Bool.and_eq_true_iff.mp hdual14).1
                  have hd3_int : 36 * u3 ≤ 54 * u0 + 9 * u6 := by
                    simpa using (Bool.and_eq_true_iff.mp hdual13).2
                  have hdual12 := (Bool.and_eq_true_iff.mp hdual13).1
                  have hd2_int : 36 * u2 ≤ 64 * u0 + 4 * u6 := by
                    simpa using (Bool.and_eq_true_iff.mp hdual12).2
                  have hd1_int : 36 * u1 ≤ 70 * u0 + u6 := by
                    simpa using (Bool.and_eq_true_iff.mp hdual12).1
                  have castIneq : ∀ (a b c : ℤ), a ≤ b + c →
                      (a : ℝ) / ivScaleR ≤ (b : ℝ) / ivScaleR + (c : ℝ) / ivScaleR := fun a b c hle => by
                    have hZ : (a : ℝ) ≤ ((b + c : ℤ) : ℝ) := by exact_mod_cast hle
                    have hD := div_le_div_of_nonneg_right hZ (le_of_lt hs)
                    simp only [Int.cast_add, add_div] at hD; exact hD
                  have hd1_R : 36 * ((u1 : ℝ) / ivScaleR) ≤ 70 * ((u0 : ℝ) / ivScaleR) + 1 * ((u6 : ℝ) / ivScaleR) := by
                    have h := castIneq _ _ _ hd1_int
                    simp only [Int.cast_mul, Int.cast_ofNat, mul_div_assoc] at h; linarith
                  have hd2_R : 36 * ((u2 : ℝ) / ivScaleR) ≤ 64 * ((u0 : ℝ) / ivScaleR) + 4 * ((u6 : ℝ) / ivScaleR) := by
                    have h := castIneq _ _ _ hd2_int
                    simp only [Int.cast_mul, Int.cast_ofNat, mul_div_assoc] at h; linarith
                  have hd3_R : 36 * ((u3 : ℝ) / ivScaleR) ≤ 54 * ((u0 : ℝ) / ivScaleR) + 9 * ((u6 : ℝ) / ivScaleR) := by
                    have h := castIneq _ _ _ hd3_int
                    simp only [Int.cast_mul, Int.cast_ofNat, mul_div_assoc] at h; linarith
                  have hd4_R : 36 * ((u4 : ℝ) / ivScaleR) ≤ 40 * ((u0 : ℝ) / ivScaleR) + 16 * ((u6 : ℝ) / ivScaleR) := by
                    have h := castIneq _ _ _ hd4_int
                    simp only [Int.cast_mul, Int.cast_ofNat, mul_div_assoc] at h; linarith
                  have hd5_R : 36 * ((u5 : ℝ) / ivScaleR) ≤ 22 * ((u0 : ℝ) / ivScaleR) + 25 * ((u6 : ℝ) / ivScaleR) := by
                    have h := castIneq _ _ _ hd5_int
                    simp only [Int.cast_mul, Int.cast_ofNat, mul_div_assoc] at h; linarith
                  have hdual_b := ne64_3design_dual_bound hx1 hx2 hx3 hx4 hx5 hD hd1_R hd2_R hd3_R hd4_R hd5_R
                  simp only [List.bind_eq_flatMap, List.flatMap_cons, List.flatMap_nil, List.pure_def,
                    List.cons_append, List.nil_append, List.zipWith_cons_cons, List.zipWith_nil_left,
                    List.sum_cons, List.sum_nil, add_zero, Rat.cast_div, Rat.cast_ofNat, Rat.cast_one] at hE2_ub
                  have hsum_le : x0 * p2CapOverlapEven 32 (h / Real.sqrt t) 0 +
                      (x1 * (p2CapOverlapEven 32 (h / Real.sqrt t) (1 / 12) + p2CapOverlapEven 32 (h / Real.sqrt t) (-(1 / 12))) +
                       (x2 * (p2CapOverlapEven 32 (h / Real.sqrt t) (2 / 12) + p2CapOverlapEven 32 (h / Real.sqrt t) (-(2 / 12))) +
                        (x3 * (p2CapOverlapEven 32 (h / Real.sqrt t) (3 / 12) + p2CapOverlapEven 32 (h / Real.sqrt t) (-(3 / 12))) +
                         (x4 * (p2CapOverlapEven 32 (h / Real.sqrt t) (4 / 12) + p2CapOverlapEven 32 (h / Real.sqrt t) (-(4 / 12))) +
                          (x5 * (p2CapOverlapEven 32 (h / Real.sqrt t) (5 / 12) + p2CapOverlapEven 32 (h / Real.sqrt t) (-(5 / 12))) +
                           x6 * (p2CapOverlapEven 32 (h / Real.sqrt t) (6 / 12) + p2CapOverlapEven 32 (h / Real.sqrt t) (-(6 / 12)))))))) ≤
                      x0 * ((u0 : ℝ) / ivScaleR) + x1 * ((u1 : ℝ) / ivScaleR) + x2 * ((u2 : ℝ) / ivScaleR) +
                      x3 * ((u3 : ℝ) / ivScaleR) + x4 * ((u4 : ℝ) / ivScaleR) + x5 * ((u5 : ℝ) / ivScaleR) +
                      x6 * ((u6 : ℝ) / ivScaleR) := by
                    have hq1 : ((1 : ℤ) : ℝ) / ((12 : ℤ) : ℝ) = (1 / 12 : ℝ) := by norm_num
                    have hq2 : ((2 : ℤ) : ℝ) / ((12 : ℤ) : ℝ) = (2 / 12 : ℝ) := by norm_num
                    have hq3 : ((3 : ℤ) : ℝ) / ((12 : ℤ) : ℝ) = (3 / 12 : ℝ) := by norm_num
                    have hq4 : ((4 : ℤ) : ℝ) / ((12 : ℤ) : ℝ) = (4 / 12 : ℝ) := by norm_num
                    have hq5 : ((5 : ℤ) : ℝ) / ((12 : ℤ) : ℝ) = (5 / 12 : ℝ) := by norm_num
                    have hq6 : ((6 : ℤ) : ℝ) / ((12 : ℤ) : ℝ) = (6 / 12 : ℝ) := by norm_num
                    rw [hq1] at hU1; rw [hq2] at hU2; rw [hq3] at hU3; rw [hq4] at hU4; rw [hq5] at hU5; rw [hq6] at hU6
                    linarith [mul_le_mul_of_nonneg_left hU0 hx0, mul_le_mul_of_nonneg_left hU1 hx1,
                      mul_le_mul_of_nonneg_left hU2 hx2, mul_le_mul_of_nonneg_left hU3 hx3,
                      mul_le_mul_of_nonneg_left hU4 hx4, mul_le_mul_of_nonneg_left hU5 hx5,
                      mul_le_mul_of_nonneg_left hU6 hx6]
                  have hE1_lo : ((138458880 * p1Iv.1 : ℤ) : ℝ) / ivScaleR ≤ E1 := by
                    push_cast; rw [mul_div_assoc]
                    exact le_trans (mul_le_mul_of_nonneg_left hp1_s.1 (by norm_num)) hE1
                  have hE2_hi : E2 ≤ ((69229440 * (129805206 * u0 + 4326836 * u6) : ℤ) : ℝ) / ivScaleR := by
                    have h1 : E2 ≤ (69229440 : ℝ) * (129805206 * ((u0 : ℝ) / ivScaleR) +
                        4326836 * ((u6 : ℝ) / ivScaleR)) := by
                      have h2 := mul_le_mul_of_nonneg_left (le_trans hsum_le hdual_b)
                        (by norm_num : (0 : ℝ) ≤ (138458880 : ℝ) / 2)
                      linarith [hE2_ub, h2]
                    simp only [Int.cast_mul, Int.cast_add, Int.cast_ofNat, mul_div_assoc, add_div]
                    linarith
                  have hPin_le1 : M.P_in t ≤ 1 := by
                    by_cases hpos : 0 < E1 + 2 * E2
                    · have hce := hCE hpos; have : 0 ≤ E1 ^ 2 / (E1 + 2 * E2) := div_nonneg (sq_nonneg E1) (le_of_lt hpos); linarith
                    · have hE1_nn : 0 ≤ E1 := le_trans (mul_nonneg (by positivity) (by
                        unfold p1SphereEven; split_ifs
                        · exact mul_nonneg (by have := Real.pi_pos; positivity)
                            (intervalIntegral.integral_nonneg (Real.sqrt_nonneg _) fun u hu => div_nonneg (pow_nonneg hu.1 _) (Real.sqrt_nonneg _))
                        · exact le_refl 0)) hE1
                      have hd1 := hDS 1 (le_refl 1)
                      have : E1 = 0 := by linarith
                      have : E2 = 0 := by linarith
                      rw [‹E1 = 0›, ‹E2 = 0›] at hd1; norm_num at hd1; linarith
                  exact iv_pInFromE1E2_sound hE1_lo hE2_nn hE2_hi hPin_le1 hDS hCE

/-! #### Generic Piecewise Voronoi CDF Integration Engine -/

lemma voronoi_cdf_base_bound {d : ℕ} (M : VoronoiCDFModel d) {t0 : ℝ} (ht0 : 0 ≤ t0) :
    M.F t0 ≤ unitBallVolEven d * t0 ^ d ∧
    t0 - unitBallVolEven d * t0 ^ (d + 1) / ((d + 1 : ℕ) : ℝ) ≤
      ∫ s in (0 : ℝ)..t0, (1 - M.F s) := by
  refine ⟨M.F_le_ball t0 ht0, ?_⟩
  have h1 : ∫ s in (0 : ℝ)..t0, (1 - unitBallVolEven d * s ^ d) ≤
      ∫ s in (0 : ℝ)..t0, (1 - M.F s) := by
    refine intervalIntegral.integral_mono_on ht0
      ((continuous_const.sub (continuous_const.mul (continuous_pow d))).intervalIntegrable 0 t0)
      ((continuous_const.sub M.F_cont).intervalIntegrable 0 t0) ?_
    intro s hs; linarith [M.F_le_ball s hs.1]
  have heval : ∫ s in (0 : ℝ)..t0, (1 - unitBallVolEven d * s ^ d) =
      t0 - unitBallVolEven d * t0 ^ (d + 1) / ((d + 1 : ℕ) : ℝ) := by
    have hcv : Continuous (fun s : ℝ => unitBallVolEven d * s ^ d) := continuous_const.mul (continuous_pow d)
    rw [intervalIntegral.integral_sub (continuous_const.intervalIntegrable 0 t0) (hcv.intervalIntegrable 0 t0),
        intervalIntegral.integral_const, intervalIntegral.integral_const_mul,
        int_pow_eq, zero_pow (by omega), sub_zero]
    simp only [smul_eq_mul, mul_one, sub_zero, Nat.cast_add, Nat.cast_one]
    ring
  linarith

lemma voronoi_cdf_piecewise_step_bound {d : ℕ} (M : VoronoiCDFModel d)
    {t1 t2 F1_ub P_ub : ℝ} (ht1 : 0 ≤ t1) (ht12 : t1 ≤ t2)
    (hF1 : M.F t1 ≤ F1_ub) (_hPub_nn : 0 ≤ P_ub)
    (hPin : ∀ s ∈ Set.Icc t1 t2, M.P_in s ≤ P_ub) :
    M.F t2 ≤ F1_ub + P_ub * (unitBallVolEven d * t2 ^ d - unitBallVolEven d * t1 ^ d) ∧
    (1 - F1_ub + P_ub * (unitBallVolEven d * t1 ^ d)) * (t2 - t1) -
      P_ub * (unitBallVolEven d * t2 ^ (d + 1) / ((d + 1 : ℕ) : ℝ) -
              unitBallVolEven d * t1 ^ (d + 1) / ((d + 1 : ℕ) : ℝ)) ≤
      ∫ s in t1..t2, (1 - M.F s) := by
  constructor
  · have hst := M.F_step_bound t1 t2 P_ub ht1 ht12 hPin
    linarith
  · set c := 1 - F1_ub + P_ub * (unitBallVolEven d * t1 ^ d)
    have hpt : ∀ s ∈ Set.Icc t1 t2,
        c - P_ub * (unitBallVolEven d * s ^ d) ≤ 1 - M.F s := by
      intro s hs
      have hst := M.F_step_bound t1 s P_ub ht1 hs.1 (fun u hu => hPin u ⟨hu.1, le_trans hu.2 hs.2⟩)
      dsimp only [c]; linarith
    have hcv : Continuous (fun s : ℝ => P_ub * (unitBallVolEven d * s ^ d)) :=
      continuous_const.mul (continuous_const.mul (continuous_pow d))
    have h1 : ∫ s in t1..t2, (c - P_ub * (unitBallVolEven d * s ^ d)) ≤
        ∫ s in t1..t2, (1 - M.F s) :=
      intervalIntegral.integral_mono_on ht12
        ((continuous_const.sub hcv).intervalIntegrable t1 t2)
        ((continuous_const.sub M.F_cont).intervalIntegrable t1 t2) hpt
    have heval : ∫ s in t1..t2, (c - P_ub * (unitBallVolEven d * s ^ d)) =
        c * (t2 - t1) -
        P_ub * (unitBallVolEven d * t2 ^ (d + 1) / ((d + 1 : ℕ) : ℝ) -
                unitBallVolEven d * t1 ^ (d + 1) / ((d + 1 : ℕ) : ℝ)) := by
      rw [intervalIntegral.integral_sub (continuous_const.intervalIntegrable t1 t2) (hcv.intervalIntegrable t1 t2),
          intervalIntegral.integral_const, intervalIntegral.integral_const_mul,
          intervalIntegral.integral_const_mul, int_pow_eq]
      simp only [smul_eq_mul, Nat.cast_add, Nat.cast_one]
      ring
    linarith

/-- Recursive Voronoi CDF grid fold over consecutive rational knots `(num, den)`. -/
def ivVoronoiGridLoop (d : ℕ) (factD : ℤ) (piIv : Iv) (pInHiAt : Iv → Option ℤ) :
    (ℤ × ℤ) → ℤ → ℤ → List (ℤ × ℤ) → Option ℤ
  | _, _, intLo, [] => some intLo
  | prev, fCur, intLo, next :: rest =>
    if fCur ≥ IV_SCALE then some intLo
    else if 0 < next.2 then
      forceIv (Iv.ofRat prev.1 prev.2) fun tkIv =>
      forceIv (Iv.ofRat next.1 next.2) fun tk1Iv =>
      if tkIv.2 ≤ tk1Iv.1 then
        match pInHiAt tkIv with
        | none => none
        | some pInHi =>
          forceInt pInHi fun pInHi =>
          if 0 ≤ pInHi then
            forceIv (Iv.volBallEven d factD piIv tkIv) fun vk =>
            forceIv (Iv.volBallEven d factD piIv tk1Iv) fun vk1 =>
            forceInt (zCeilDiv (pInHi * max 0 (vk1.2 - vk.1)) IV_SCALE) fun dFHi =>
            forceInt (fCur + dFHi) fun fNext =>
            if fNext ≤ IV_SCALE then
              forceInt (tk1Iv.1 - tkIv.2) fun dtLo =>
              forceInt (IV_SCALE - fCur + zFloorDiv (pInHi * vk.1) IV_SCALE) fun cLo =>
              forceInt (zFloorDiv (cLo * dtLo) IV_SCALE) fun t1Lo =>
              forceIv (Iv.volIntSubEven d factD piIv tkIv) fun wk =>
              forceIv (Iv.volIntSubEven d factD piIv tk1Iv) fun wk1 =>
              forceInt (zCeilDiv (pInHi * max 0 (wk1.2 - wk.1)) IV_SCALE) fun t2Hi =>
              forceInt (intLo + max 0 (t1Lo - t2Hi)) fun intNext =>
              ivVoronoiGridLoop d factD piIv pInHiAt next fNext intNext rest
            else some intLo
          else none
      else none
    else none

/-- Top-level certified 128-bit Voronoi NSM lower bound evaluator `G_lb_lo`. -/
def Iv.voronoiCDFGridLB (d : ℕ) (factD : ℤ) (piIv h2Iv : Iv)
    (pInHiAt : Iv → Option ℤ) (grid : List (ℤ × ℤ)) : Option ℤ :=
  match grid with
  | [] => none
  | t0 :: rest =>
    if 0 < t0.2 && 0 ≤ t0.1 then
      forceIv (Iv.ofRat t0.1 t0.2) fun t0Iv =>
      if h2Iv.2 < t0Iv.1 then
        forceIv (Iv.volBallEven d factD piIv t0Iv) fun v0 =>
        forceIv (Iv.volIntSubEven d factD piIv t0Iv) fun w0 =>
        forceInt v0.2 fun f0 =>
        forceInt (t0Iv.1 - w0.2) fun int0 =>
        match ivVoronoiGridLoop d factD piIv pInHiAt t0 f0 int0 rest with
        | none => none
        | some intTot => some (zFloorDiv intTot ((2 * d : ℕ) : ℤ))
      else none
    else none

private lemma ivVoronoiGridLoop_sound (d : ℕ) (M : VoronoiCDFModel d) {h : ℝ}
    {piIv : Iv} (hpi0 : 0 ≤ piIv.1) (hpi : Iv.Contains Real.pi piIv)
    {pInHiAt : Iv → Option ℤ}
    (hpIn : ∀ (t : ℝ) (tIv : Iv) (pInHi : ℤ),
      h ^ 2 < t → Iv.Contains t tIv → pInHiAt tIv = some pInHi →
      0 ≤ pInHi ∧ M.P_in t ≤ (pInHi : ℝ) / ivScaleR) :
    ∀ (rest : List (ℤ × ℤ)) (prev : ℤ × ℤ) (fCur intLo intTot : ℤ),
      0 < prev.2 → 0 ≤ prev.1 →
      h ^ 2 < (prev.1 : ℝ) / (prev.2 : ℝ) →
      M.F ((prev.1 : ℝ) / (prev.2 : ℝ)) ≤ (fCur : ℝ) / ivScaleR →
      (intLo : ℝ) / ivScaleR ≤ ∫ s in (0 : ℝ)..((prev.1 : ℝ) / (prev.2 : ℝ)), (1 - M.F s) →
      ivVoronoiGridLoop d (Nat.factorial d : ℤ) piIv pInHiAt prev fCur intLo rest = some intTot →
      ∃ T : ℝ, 0 ≤ T ∧ (intTot : ℝ) / ivScaleR ≤ ∫ s in (0 : ℝ)..T, (1 - M.F s) := by
  intro rest
  induction rest with
  | nil =>
    intro prev fCur intLo intTot hprev2 hprev1 _ _ hint heval
    simp only [ivVoronoiGridLoop, Option.some.injEq] at heval
    rw [← heval]
    exact ⟨(prev.1 : ℝ) / (prev.2 : ℝ), div_nonneg (by exact_mod_cast hprev1) (by exact_mod_cast le_of_lt hprev2), hint⟩
  | cons next rest' ih =>
    intro prev fCur intLo intTot hprev2 hprev1 hprev_h2 hFcur hint heval
    have hs := ivScaleR_pos
    set t1 := (prev.1 : ℝ) / (prev.2 : ℝ)
    have ht1_nn : 0 ≤ t1 := div_nonneg (by exact_mod_cast hprev1) (by exact_mod_cast le_of_lt hprev2)
    unfold ivVoronoiGridLoop at heval
    simp only [forceIv_eq, forceInt_eq] at heval
    by_cases hfge : fCur ≥ IV_SCALE
    · simp only [hfge, ↓reduceIte, Option.some.injEq] at heval
      rw [← heval]; exact ⟨t1, ht1_nn, hint⟩
    · simp only [hfge, ↓reduceIte] at heval
      have hnext2 : 0 < next.2 := by by_contra h; simp [h] at heval
      simp only [hnext2, ↓reduceIte] at heval
      set tkIv := Iv.ofRat prev.1 prev.2
      set tk1Iv := Iv.ofRat next.1 next.2
      have hord : tkIv.2 ≤ tk1Iv.1 := by by_contra h; simp [h] at heval
      simp only [hord, ↓reduceIte] at heval
      cases hp : pInHiAt tkIv with
      | none => simp [hp] at heval
      | some pInHi =>
        simp only [hp] at heval
        have hpnn : 0 ≤ pInHi := by by_contra h; simp [h] at heval
        simp only [hpnn, ↓reduceIte] at heval
        set t2 := (next.1 : ℝ) / (next.2 : ℝ)
        have htkIv : Iv.Contains t1 tkIv := iv_ofRat_sound prev.1 prev.2 hprev2
        have htk1Iv : Iv.Contains t2 tk1Iv := iv_ofRat_sound next.1 next.2 hnext2
        have htk_lo : 0 ≤ tkIv.1 := iv_ofRat_lo_nonneg hprev1 hprev2
        have htk1_lo : 0 ≤ tk1Iv.1 := le_trans htk_lo (le_trans (iv_le_of_contains htkIv) hord)
        have ht12 : t1 ≤ t2 := le_trans htkIv.2 (le_trans ((div_le_div_iff_of_pos_right hs).mpr (by exact_mod_cast hord)) htk1Iv.1)
        have hnext1 : 0 ≤ next.1 := by
          have ht2_nn : 0 ≤ t2 := le_trans ht1_nn ht12
          have hnext2R : (0 : ℝ) < (next.2 : ℝ) := by exact_mod_cast hnext2
          have : (0 : ℝ) ≤ (next.1 : ℝ) := by dsimp only [t2] at ht2_nn; exact (div_nonneg_iff.mp ht2_nn).elim (fun h => h.1) (fun h => absurd h.2 (not_le.mpr hnext2R))
          exact_mod_cast this
        have hp_s := hpIn t1 tkIv pInHi hprev_h2 htkIv hp
        have hPin_seg : ∀ s ∈ Set.Icc t1 t2, M.P_in s ≤ (pInHi : ℝ) / ivScaleR := fun s hsm =>
          le_trans (M.P_in_antitone ht1_nn (le_trans ht1_nn hsm.1) hsm.1) hp_s.2
        have hstep := voronoi_cdf_piecewise_step_bound M ht1_nn ht12 hFcur
          (div_nonneg (by exact_mod_cast hpnn) (le_of_lt hs)) hPin_seg
        set vk := Iv.volBallEven d (Nat.factorial d : ℤ) piIv tkIv
        set vk1 := Iv.volBallEven d (Nat.factorial d : ℤ) piIv tk1Iv
        set wk := Iv.volIntSubEven d (Nat.factorial d : ℤ) piIv tkIv
        set wk1 := Iv.volIntSubEven d (Nat.factorial d : ℤ) piIv tk1Iv
        have hvk_s := iv_volBallEven_sound d hpi0 htk_lo hpi htkIv
        have hvk1_s := iv_volBallEven_sound d hpi0 htk1_lo hpi htk1Iv
        have hwk_s := iv_volIntSubEven_sound d hpi0 htk_lo hpi htkIv
        have hwk1_s := iv_volIntSubEven_sound d hpi0 htk1_lo hpi htk1Iv
        have hvk_lo : 0 ≤ vk.1 := zFloorDiv_nonneg (iv_pow_nonneg_lo_nonneg (iv_mul_nonneg_lo_nonneg hpi0 htk_lo) d)
          (by exact_mod_cast Nat.factorial_pos d)
        have hvol_nn : 0 ≤ unitBallVolEven d := by
          unfold unitBallVolEven; have := Real.pi_pos; positivity
        have hdV_nn : 0 ≤ unitBallVolEven d * t2 ^ d - unitBallVolEven d * t1 ^ d :=
          sub_nonneg.mpr (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ ht1_nn ht12 d) hvol_nn)
        have hdV_le : unitBallVolEven d * t2 ^ d - unitBallVolEven d * t1 ^ d ≤
            ((max 0 (vk1.2 - vk.1) : ℤ) : ℝ) / ivScaleR := by
          have h1 : unitBallVolEven d * t2 ^ d - unitBallVolEven d * t1 ^ d ≤
              ((vk1.2 - vk.1 : ℤ) : ℝ) / ivScaleR := by
            rw [Int.cast_sub, sub_div]; linarith [hvk1_s.2, hvk_s.1]
          exact le_trans h1 ((div_le_div_iff_of_pos_right hs).mpr (by exact_mod_cast le_max_right 0 _))
        set dFHi := zCeilDiv (pInHi * max 0 (vk1.2 - vk.1)) IV_SCALE
        have hdF_le : ((pInHi : ℝ) / ivScaleR) * (unitBallVolEven d * t2 ^ d - unitBallVolEven d * t1 ^ d) ≤
            (dFHi : ℝ) / ivScaleR :=
          zCeilDiv_mul_div_ge (div_nonneg (by exact_mod_cast hpnn) (le_of_lt hs)) hdV_nn (le_refl _) hdV_le
        have hFnext_le : M.F t2 ≤ ((fCur + dFHi : ℤ) : ℝ) / ivScaleR := by
          rw [Int.cast_add, add_div]; linarith [hstep.1, hdF_le]
        by_cases hfnext : fCur + dFHi ≤ IV_SCALE
        · simp only [hfnext, ↓reduceIte] at heval
          -- Integral step bound
          set dtLo := tk1Iv.1 - tkIv.2
          set cLo := IV_SCALE - fCur + zFloorDiv (pInHi * vk.1) IV_SCALE
          set t1Lo := zFloorDiv (cLo * dtLo) IV_SCALE
          set t2Hi := zCeilDiv (pInHi * max 0 (wk1.2 - wk.1)) IV_SCALE
          have hdt_nn : 0 ≤ dtLo := by omega
          have hdt_le : (dtLo : ℝ) / ivScaleR ≤ t2 - t1 := by
            dsimp only [dtLo]; rw [Int.cast_sub, sub_div]; linarith [htk1Iv.1, htkIv.2]
          have hcLo_nn : 0 ≤ cLo := by
            have h1 : 0 < IV_SCALE - fCur := by omega
            have h2 : 0 ≤ zFloorDiv (pInHi * vk.1) IV_SCALE := zFloorDiv_nonneg (mul_nonneg hpnn hvk_lo) ivScale_pos
            omega
          have hpV_le : (zFloorDiv (pInHi * vk.1) IV_SCALE : ℝ) / ivScaleR ≤
              ((pInHi : ℝ) / ivScaleR) * (unitBallVolEven d * t1 ^ d) := by
            have hfl : ivScaleR * (zFloorDiv (pInHi * vk.1) IV_SCALE : ℝ) ≤ (pInHi : ℝ) * (vk.1 : ℝ) := by
              have h1 : ((IV_SCALE * zFloorDiv (pInHi * vk.1) IV_SCALE : ℤ) : ℝ) ≤ ((pInHi * vk.1 : ℤ) : ℝ) := by
                exact_mod_cast zFloorDiv_mul_le (pInHi * vk.1) IV_SCALE ivScale_pos
              simpa only [Int.cast_mul, ivScale_cast] using h1
            have h1 : (zFloorDiv (pInHi * vk.1) IV_SCALE : ℝ) / ivScaleR ≤
                ((pInHi : ℝ) / ivScaleR) * ((vk.1 : ℝ) / ivScaleR) := by
              rw [div_mul_div_comm, div_le_div_iff₀ hs (mul_pos hs hs)]; nlinarith
            exact le_trans h1 (mul_le_mul_of_nonneg_left hvk_s.1 (div_nonneg (by exact_mod_cast hpnn) (le_of_lt hs)))
          have hcLo_le : (cLo : ℝ) / ivScaleR ≤
              1 - (fCur : ℝ) / ivScaleR + ((pInHi : ℝ) / ivScaleR) * (unitBallVolEven d * t1 ^ d) := by
            dsimp only [cLo]
            rw [Int.cast_add, Int.cast_sub, add_div, sub_div, ivScale_cast, div_self (ne_of_gt hs)]
            linarith
          have ht1Lo_le : (t1Lo : ℝ) / ivScaleR ≤
              (1 - (fCur : ℝ) / ivScaleR + ((pInHi : ℝ) / ivScaleR) * (unitBallVolEven d * t1 ^ d)) * (t2 - t1) := by
            have hfl : ivScaleR * (t1Lo : ℝ) ≤ (cLo : ℝ) * (dtLo : ℝ) := by
              have h1 : ((IV_SCALE * t1Lo : ℤ) : ℝ) ≤ ((cLo * dtLo : ℤ) : ℝ) := by
                exact_mod_cast zFloorDiv_mul_le (cLo * dtLo) IV_SCALE ivScale_pos
              simpa only [Int.cast_mul, ivScale_cast] using h1
            have h1 : (t1Lo : ℝ) / ivScaleR ≤ ((cLo : ℝ) / ivScaleR) * ((dtLo : ℝ) / ivScaleR) := by
              rw [div_mul_div_comm, div_le_div_iff₀ hs (mul_pos hs hs)]; nlinarith
            exact le_trans h1 (mul_le_mul hcLo_le hdt_le
              (div_nonneg (by exact_mod_cast hdt_nn) (le_of_lt hs))
              (le_trans (div_nonneg (by exact_mod_cast hcLo_nn) (le_of_lt hs)) hcLo_le))
          have hdW_nn : 0 ≤ unitBallVolEven d * t2 ^ (d + 1) / ((d + 1 : ℕ) : ℝ) -
              unitBallVolEven d * t1 ^ (d + 1) / ((d + 1 : ℕ) : ℝ) :=
            sub_nonneg.mpr (div_le_div_of_nonneg_right
              (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ ht1_nn ht12 (d + 1)) hvol_nn) (by positivity))
          have hdW_le : unitBallVolEven d * t2 ^ (d + 1) / ((d + 1 : ℕ) : ℝ) -
              unitBallVolEven d * t1 ^ (d + 1) / ((d + 1 : ℕ) : ℝ) ≤
              ((max 0 (wk1.2 - wk.1) : ℤ) : ℝ) / ivScaleR := by
            have h1 : unitBallVolEven d * t2 ^ (d + 1) / ((d + 1 : ℕ) : ℝ) -
                unitBallVolEven d * t1 ^ (d + 1) / ((d + 1 : ℕ) : ℝ) ≤
                ((wk1.2 - wk.1 : ℤ) : ℝ) / ivScaleR := by
              rw [Int.cast_sub, sub_div]; linarith [hwk1_s.2, hwk_s.1]
            exact le_trans h1 ((div_le_div_iff_of_pos_right hs).mpr (by exact_mod_cast le_max_right 0 _))
          have ht2Hi_le : ((pInHi : ℝ) / ivScaleR) *
              (unitBallVolEven d * t2 ^ (d + 1) / ((d + 1 : ℕ) : ℝ) -
               unitBallVolEven d * t1 ^ (d + 1) / ((d + 1 : ℕ) : ℝ)) ≤ (t2Hi : ℝ) / ivScaleR :=
            zCeilDiv_mul_div_ge (div_nonneg (by exact_mod_cast hpnn) (le_of_lt hs)) hdW_nn (le_refl _) hdW_le
          have hseg_nn : 0 ≤ ∫ s in t1..t2, (1 - M.F s) :=
            intervalIntegral.integral_nonneg ht12 fun s _ => by linarith [M.F_le_one s]
          have hseg_le : ((max 0 (t1Lo - t2Hi) : ℤ) : ℝ) / ivScaleR ≤ ∫ s in t1..t2, (1 - M.F s) := by
            rcases max_cases (0 : ℤ) (t1Lo - t2Hi) with ⟨hm, _⟩ | ⟨hm, _⟩
            · rw [hm]; simp [hseg_nn]
            · rw [hm, Int.cast_sub, sub_div]; linarith [hstep.2, ht1Lo_le, ht2Hi_le]
          have hcontF : Continuous (fun s : ℝ => 1 - M.F s) := continuous_const.sub M.F_cont
          have hadj := intervalIntegral.integral_add_adjacent_intervals
            (hcontF.intervalIntegrable (μ := MeasureTheory.volume) 0 t1)
            (hcontF.intervalIntegrable (μ := MeasureTheory.volume) t1 t2)
          have hint_next : ((intLo + max 0 (t1Lo - t2Hi) : ℤ) : ℝ) / ivScaleR ≤
              ∫ s in (0 : ℝ)..t2, (1 - M.F s) := by
            rw [Int.cast_add, add_div, ← hadj]; linarith
          exact ih next (fCur + dFHi) (intLo + max 0 (t1Lo - t2Hi)) intTot
            hnext2 hnext1 (lt_of_lt_of_le hprev_h2 ht12) hFnext_le hint_next heval
        · simp only [hfnext, ↓reduceIte, Option.some.injEq] at heval
          rw [← heval]; exact ⟨t1, ht1_nn, hint⟩

theorem iv_voronoiCDFGridLB_sound (d : ℕ) (hd : 1 ≤ d) (M : VoronoiCDFModel d) {h : ℝ}
    {piIv h2Iv : Iv} (hpi0 : 0 ≤ piIv.1) (hpi : Iv.Contains Real.pi piIv)
    (hh2 : Iv.Contains (h ^ 2) h2Iv)
    {pInHiAt : Iv → Option ℤ}
    (hpIn : ∀ (t : ℝ) (tIv : Iv) (pInHi : ℤ),
      h ^ 2 < t → Iv.Contains t tIv → pInHiAt tIv = some pInHi →
      0 ≤ pInHi ∧ M.P_in t ≤ (pInHi : ℝ) / ivScaleR)
    {grid : List (ℤ × ℤ)} {gLo : ℤ}
    (heval : Iv.voronoiCDFGridLB d (Nat.factorial d : ℤ) piIv h2Iv pInHiAt grid = some gLo) :
    (gLo : ℝ) / ivScaleR ≤ M.G := by
  have hs := ivScaleR_pos
  unfold Iv.voronoiCDFGridLB at heval
  simp only [forceIv_eq, forceInt_eq] at heval
  cases grid with
  | nil => simp at heval
  | cons t0 rest =>
    simp only at heval
    split_ifs at heval with ht0g hh2lt
    have ht02 : 0 < t0.2 := by simpa using (Bool.and_eq_true_iff.mp ht0g).1
    have ht01 : 0 ≤ t0.1 := by simpa using (Bool.and_eq_true_iff.mp ht0g).2
    set t0Iv := Iv.ofRat t0.1 t0.2
    set v0 := Iv.volBallEven d (Nat.factorial d : ℤ) piIv t0Iv
    set w0 := Iv.volIntSubEven d (Nat.factorial d : ℤ) piIv t0Iv
    cases hloop : ivVoronoiGridLoop d (Nat.factorial d : ℤ) piIv pInHiAt t0 v0.2 (t0Iv.1 - w0.2) rest with
    | none => simp [hloop] at heval
    | some intTot =>
      simp only [hloop, Option.some.injEq] at heval
      rw [← heval]
      set t0R := (t0.1 : ℝ) / (t0.2 : ℝ)
      have ht0R_nn : 0 ≤ t0R := div_nonneg (by exact_mod_cast ht01) (by exact_mod_cast le_of_lt ht02)
      have ht0Iv_s : Iv.Contains t0R t0Iv := iv_ofRat_sound t0.1 t0.2 ht02
      have ht0Iv_lo : 0 ≤ t0Iv.1 := iv_ofRat_lo_nonneg ht01 ht02
      have hh2_lt : h ^ 2 < t0R :=
        lt_of_le_of_lt hh2.2 (lt_of_lt_of_le ((div_lt_div_iff_of_pos_right hs).mpr (by exact_mod_cast hh2lt)) ht0Iv_s.1)
      have hbase := voronoi_cdf_base_bound M ht0R_nn
      have hv0_s := iv_volBallEven_sound d hpi0 ht0Iv_lo hpi ht0Iv_s
      have hw0_s := iv_volIntSubEven_sound d hpi0 ht0Iv_lo hpi ht0Iv_s
      have hF0 : M.F t0R ≤ (v0.2 : ℝ) / ivScaleR := le_trans hbase.1 hv0_s.2
      have hint0 : ((t0Iv.1 - w0.2 : ℤ) : ℝ) / ivScaleR ≤ ∫ s in (0 : ℝ)..t0R, (1 - M.F s) := by
        rw [Int.cast_sub, sub_div]; linarith [hbase.2, ht0Iv_s.1, hw0_s.2]
      obtain ⟨T, hT_nn, hT_le⟩ := ivVoronoiGridLoop_sound d M hpi0 hpi hpIn rest t0 v0.2 (t0Iv.1 - w0.2) intTot
        ht02 ht01 hh2_lt hF0 hint0 hloop
      have hG_ge := M.G_ge_trunc T hT_nn
      have h2d_pos : (0 : ℤ) < ((2 * d : ℕ) : ℤ) := by omega
      have h2dR_pos : (0 : ℝ) < 2 * (d : ℝ) := by positivity
      have hfl : (2 * (d : ℝ)) * (zFloorDiv intTot ((2 * d : ℕ) : ℤ) : ℝ) ≤ (intTot : ℝ) := by
        have h1 : ((((2 * d : ℕ) : ℤ) * zFloorDiv intTot ((2 * d : ℕ) : ℤ) : ℤ) : ℝ) ≤ (intTot : ℝ) := by
          exact_mod_cast zFloorDiv_mul_le intTot ((2 * d : ℕ) : ℤ) h2d_pos
        have h2d : (((2 * d : ℕ) : ℤ) : ℝ) = 2 * (d : ℝ) := by push_cast; ring
        rw [Int.cast_mul, h2d] at h1; exact h1
      have hdiv : (zFloorDiv intTot ((2 * d : ℕ) : ℤ) : ℝ) / ivScaleR ≤
          (1 / (2 * (d : ℝ))) * ((intTot : ℝ) / ivScaleR) := by
        rw [one_div_mul_eq_div, div_div, div_le_div_iff₀ hs (mul_pos hs h2dR_pos)]
        nlinarith
      exact le_trans hdiv (le_trans (mul_le_mul_of_nonneg_left hT_le (by positivity)) hG_ge)

/-! ### 10. Formal Anchoring of Liu's Universal Bound `G_{Liu,univ}(2d)` (`IsLiuBoundEven`) -/

/-- Sound 128-bit enclosure of `4^d * p1SphereEven d c` for `0 < c < 1`,
keeping `4 * (1 - c^2) ≈ 1` so there is zero underflow even at `d = 64` (`n = 128`). -/
def Iv.p1Scaled4 (d : ℕ) (normP1Iv : Iv) (p1CoeffsRev : List Iv) (p1TailCoef : Iv) (cIv : Iv) : Iv :=
  forceIv (Iv.mulNonneg cIv cIv) fun c2 =>
  forceIv (Iv.clampNonneg (Iv.sub (Iv.ofInt 1) c2)) fun s2 =>
  forceIv (Iv.sqrtNonneg s2) fun s =>
  forceIv (Iv.mulIntNonneg 4 s2) fun fourS2 =>
  forceIv (Iv.mulIntNonneg 4 s) fun fourS =>
  forceIv (Iv.mulNonneg (Iv.powNonneg fourS2 (d - 1)) fourS) fun scaledSNm1 =>
  forceInt (Iv.divPos p1TailCoef c2).2 fun tailHi =>
  forceIv (ivHornerFold s2 p1CoeffsRev (0, tailHi)) fun acc =>
  Iv.mulNonneg normP1Iv (Iv.mulNonneg scaledSNm1 acc)

theorem iv_p1Scaled4_sound (d J : ℕ) (hd : 1 ≤ d) (hJ : 1 ≤ J)
    {c : ℝ} {normP1Iv cIv : Iv}
    (hnorm0 : 0 ≤ normP1Iv.1)
    (hnorm : Iv.Contains ((doubleFactEven (d - 1) : ℝ) / ((doubleFactOdd (d - 1) : ℝ) * Real.pi)) normP1Iv)
    (hc0 : 0 < c) (hc1 : c < 1) (hcLo : 0 ≤ cIv.1) (hc : Iv.Contains c cIv)
    (hc2_pos : 0 < (Iv.mulNonneg cIv cIv).1) :
    Iv.Contains ((4 : ℝ) ^ d * p1SphereEven d c)
      (Iv.p1Scaled4 d normP1Iv (ivP1Coeffs d J).1 (ivP1Coeffs d J).2 cIv) := by
  unfold Iv.p1Scaled4
  simp only [forceIv_eq, forceInt_eq]
  set c2 := Iv.mulNonneg cIv cIv
  set s2 := Iv.clampNonneg (Iv.sub (Iv.ofInt 1) c2)
  set s := Iv.sqrtNonneg s2
  set fourS2 := Iv.mulIntNonneg 4 s2
  set fourS := Iv.mulIntNonneg 4 s
  set scaledSNm1 := Iv.mulNonneg (Iv.powNonneg fourS2 (d - 1)) fourS
  set tailHi := (Iv.divPos (ivP1Coeffs d J).2 c2).2
  set acc := ivHornerFold s2 (ivP1Coeffs d J).1 (0, tailHi)
  have hc2_iv : Iv.Contains (c ^ 2) c2 := by
    rw [sq]; exact iv_mul_nonneg_sound hcLo hcLo hc hc
  have hs2_iv : Iv.Contains (1 - c ^ 2) s2 :=
    iv_clampNonneg_sound (by nlinarith) (iv_sub_sound (by simpa using iv_ofInt_sound 1) hc2_iv)
  have hs2_lo : 0 ≤ s2.1 := le_max_left _ _
  have hs_lo : 0 ≤ s.1 := iv_sqrt_nonneg_lo_nonneg s2
  have hs_iv : Iv.Contains (Real.sqrt (1 - c ^ 2)) s := iv_sqrt_nonneg_sound hs2_lo hs2_iv
  have h4s2_iv : Iv.Contains (4 * (1 - c ^ 2)) fourS2 := by
    simpa using iv_mul_int_nonneg_sound 4 (by omega) hs2_iv
  have h4s_iv : Iv.Contains (4 * Real.sqrt (1 - c ^ 2)) fourS := by
    simpa using iv_mul_int_nonneg_sound 4 (by omega) hs_iv
  have h4s2_lo : 0 ≤ fourS2.1 := mul_nonneg (by omega) hs2_lo
  have h4s_lo : 0 ≤ fourS.1 := mul_nonneg (by omega) hs_lo
  have hscaled_lo : 0 ≤ scaledSNm1.1 :=
    iv_mul_nonneg_lo_nonneg (iv_pow_nonneg_lo_nonneg h4s2_lo _) h4s_lo
  have hscaled_iv : Iv.Contains ((4 : ℝ) ^ d * ((1 - c ^ 2) ^ (d - 1) * Real.sqrt (1 - c ^ 2))) scaledSNm1 := by
    have heq : (4 : ℝ) ^ d * ((1 - c ^ 2) ^ (d - 1) * Real.sqrt (1 - c ^ 2)) =
        (4 * (1 - c ^ 2)) ^ (d - 1) * (4 * Real.sqrt (1 - c ^ 2)) := by
      rw [mul_pow]
      have hpow : (4 : ℝ) ^ d = (4 : ℝ) ^ (d - 1) * 4 := by
        conv_lhs => rw [show d = (d - 1) + 1 by omega, pow_succ]
      rw [hpow]; ring
    rw [heq]
    exact iv_mul_nonneg_sound (iv_pow_nonneg_lo_nonneg h4s2_lo _) h4s_lo
      (iv_pow_nonneg_sound h4s2_lo h4s2_iv (d - 1)) h4s_iv
  have hbounds := p1SphereEven_series_bounds d J hd hJ hc0 hc1
  set normR := (doubleFactEven (d - 1) : ℝ) / ((doubleFactOdd (d - 1) : ℝ) * Real.pi)
  set sNm1R := (1 - c ^ 2) ^ (d - 1) * Real.sqrt (1 - c ^ 2)
  set SR := ∑ j ∈ Finset.range J, (halfBinomR j / (2 * (j : ℝ) + (2 * (d : ℝ) - 1))) * (1 - c ^ 2) ^ j
  have hnormR_pos : 0 < normR := by
    dsimp only [normR]
    have hde : 0 < doubleFactEven (d - 1) := by
      unfold doubleFactEven; exact Finset.prod_pos fun i hi => by have := (Finset.mem_Icc.mp hi).1; omega
    have hdo : 0 < doubleFactOdd (d - 1) := by
      unfold doubleFactOdd; exact Finset.prod_pos fun i hi => by have := (Finset.mem_Icc.mp hi).1; omega
    have hpi := Real.pi_pos
    positivity
  have hs2R_pos : 0 < 1 - c ^ 2 := by nlinarith
  have hsNm1R_pos : 0 < sNm1R := mul_pos (pow_pos hs2R_pos _) (Real.sqrt_pos.mpr hs2R_pos)
  set remR := (p1SphereEven d c / (normR * sNm1R) - SR) / (1 - c ^ 2) ^ J
  have hp1_eq : (4 : ℝ) ^ d * p1SphereEven d c =
      normR * (((4 : ℝ) ^ d * sNm1R) * (SR + remR * (1 - c ^ 2) ^ J)) := by
    have hne1 : normR * sNm1R ≠ 0 := ne_of_gt (mul_pos hnormR_pos hsNm1R_pos)
    have hne2 : (1 - c ^ 2) ^ J ≠ 0 := pow_ne_zero J (ne_of_gt hs2R_pos)
    dsimp only [remR]
    rw [div_mul_cancel₀ _ hne2]
    field_simp [hne1]
    ring
  have htail_spec := halfBinomFracList_spec J J (le_refl J)
  have htail_coef_iv : Iv.Contains (halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1)))
      (ivP1Coeffs d J).2 := by
    dsimp only [ivP1Coeffs]
    set p := (halfBinomFracList J).getD J (0, 1)
    have hden_pos : (0 : ℤ) < ((p.2 * (2 * J + (2 * d - 1)) : ℕ) : ℤ) := by
      exact_mod_cast Nat.mul_pos htail_spec.1 (by omega)
    have hrat := iv_ofRat_sound (p.1 : ℤ) ((p.2 * (2 * J + (2 * d - 1)) : ℕ) : ℤ) hden_pos
    have heq : ((p.1 : ℤ) : ℝ) / (((p.2 * (2 * J + (2 * d - 1)) : ℕ) : ℤ) : ℝ) =
        halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1)) := by
      have hsub : ((2 * d - 1 : ℕ) : ℝ) = 2 * (d : ℝ) - 1 := by
        rw [Nat.cast_sub (by omega : 1 ≤ 2 * d)]; push_cast; ring
      rw [← htail_spec.2]; push_cast [hsub]; rw [div_div]
    rw [heq] at hrat; exact hrat
  have htail_div_iv : Iv.Contains (halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1)) / c ^ 2)
      (Iv.divPos (ivP1Coeffs d J).2 c2) :=
    iv_div_pos_sound hc2_pos htail_coef_iv hc2_iv
  have hrem_iv : Iv.Contains remR (0, tailHi) := by
    have hns_pos : 0 < normR * sNm1R := mul_pos hnormR_pos hsNm1R_pos
    have hlo_div : SR ≤ p1SphereEven d c / (normR * sNm1R) := by
      rw [le_div_iff₀ hns_pos]; linarith [hbounds.1]
    have hhi_div : p1SphereEven d c / (normR * sNm1R) ≤
        SR + (halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1))) * (1 - c ^ 2) ^ J / c ^ 2 := by
      rw [div_le_iff₀ hns_pos]; linarith [hbounds.2]
    constructor
    · simp only [Int.cast_zero, zero_div]
      exact div_nonneg (by linarith) (pow_nonneg (le_of_lt hs2R_pos) J)
    · have hle : remR ≤ halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1)) / c ^ 2 := by
        dsimp only [remR]
        rw [div_le_iff₀ (pow_pos hs2R_pos J)]
        linarith [div_mul_eq_mul_div (halfBinomR J / (2 * (J : ℝ) + (2 * (d : ℝ) - 1))) (c ^ 2) ((1 - c ^ 2) ^ J)]
      exact le_trans hle htail_div_iv.2
  have hhorner := iv_hornerFold_sound (1 - c ^ 2) s2 hs2_lo hs2_iv
    (fun j => halfBinomR j / (2 * (j : ℝ) + (2 * (d : ℝ) - 1)))
    (fun j => let p := (halfBinomFracList J).getD j (0, 1);
              Iv.ofRat (p.1 : ℤ) ((p.2 * (2 * j + (2 * d - 1)) : ℕ) : ℤ))
    J remR (0, tailHi)
    (fun j hj => by
      have hsp := halfBinomFracList_spec J j (le_of_lt hj)
      exact iv_ofRat_lo_nonneg (Int.natCast_nonneg _) (by exact_mod_cast Nat.mul_pos hsp.1 (by omega)))
    (fun j hj => by
      have hsp := halfBinomFracList_spec J j (le_of_lt hj)
      set p := (halfBinomFracList J).getD j (0, 1)
      have hden_pos : (0 : ℤ) < ((p.2 * (2 * j + (2 * d - 1)) : ℕ) : ℤ) := by
        exact_mod_cast Nat.mul_pos hsp.1 (by omega)
      have hrat := iv_ofRat_sound (p.1 : ℤ) ((p.2 * (2 * j + (2 * d - 1)) : ℕ) : ℤ) hden_pos
      have heq : ((p.1 : ℤ) : ℝ) / (((p.2 * (2 * j + (2 * d - 1)) : ℕ) : ℤ) : ℝ) =
          halfBinomR j / (2 * (j : ℝ) + (2 * (d : ℝ) - 1)) := by
        have hsub : ((2 * d - 1 : ℕ) : ℝ) = 2 * (d : ℝ) - 1 := by
          rw [Nat.cast_sub (by omega : 1 ≤ 2 * d)]; push_cast; ring
        rw [← hsp.2]; push_cast [hsub]; rw [div_div]
      rw [heq] at hrat; exact hrat)
    (le_refl 0) hrem_iv
  have hacc_eq : acc = ivHornerFold s2 ((List.range J).reverse.map fun j =>
      let p := (halfBinomFracList J).getD j (0, 1);
      Iv.ofRat (p.1 : ℤ) ((p.2 * (2 * j + (2 * d - 1)) : ℕ) : ℤ)) (0, tailHi) := rfl
  rw [← hacc_eq] at hhorner
  rw [hp1_eq]
  exact iv_mul_nonneg_sound hnorm0
    (iv_mul_nonneg_lo_nonneg hscaled_lo hhorner.1)
    hnorm
    (iv_mul_nonneg_sound hscaled_lo hhorner.1 hscaled_iv hhorner.2)

lemma p1SphereEven_strictAnti_pos (d : ℕ) {c1 c2 : ℝ}
    (hc1 : 0 < c1) (hlt : c1 < c2) (hc2 : c2 < 1) :
    p1SphereEven d c2 < p1SphereEven d c1 := by
  have hc1_lt1 : c1 < 1 := lt_trans hlt hc2
  simp only [p1SphereEven, hc1_lt1, hc2, ↓reduceIte]
  have hnorm_pos : 0 < (doubleFactEven (d - 1) : ℝ) / ((doubleFactOdd (d - 1) : ℝ) * Real.pi) := by
    have hde : 0 < doubleFactEven (d - 1) := by
      unfold doubleFactEven; exact Finset.prod_pos fun i hi => by have := (Finset.mem_Icc.mp hi).1; omega
    have hdo : 0 < doubleFactOdd (d - 1) := by
      unfold doubleFactOdd; exact Finset.prod_pos fun i hi => by have := (Finset.mem_Icc.mp hi).1; omega
    have hpi := Real.pi_pos
    positivity
  apply mul_lt_mul_of_pos_left _ hnorm_pos
  set s1 := Real.sqrt (1 - c1 ^ 2)
  set s2 := Real.sqrt (1 - c2 ^ 2)
  have hs2_pos : 0 < s2 := Real.sqrt_pos.mpr (by nlinarith)
  have hs2_lt_s1 : s2 < s1 := Real.sqrt_lt_sqrt (by nlinarith) (by nlinarith)
  have hs1_lt1 : s1 < 1 := by
    rw [Real.sqrt_lt' (by norm_num)]; nlinarith
  set g : ℝ → ℝ := fun u => u ^ (2 * d - 2) / Real.sqrt (1 - u ^ 2)
  have hg_cont : ContinuousOn g (Set.Icc 0 s1) := by
    refine ContinuousOn.div (continuousOn_pow _) (ContinuousOn.sqrt (continuousOn_const.sub (continuousOn_pow 2))) ?_
    intro u hu
    have hu2 : u ^ 2 < 1 := by nlinarith [hu.1, hu.2, hs1_lt1]
    exact ne_of_gt (Real.sqrt_pos.mpr (by linarith))
  have hint1 : IntervalIntegrable g MeasureTheory.volume 0 s2 :=
    (hg_cont.mono (Set.Icc_subset_Icc_right (le_of_lt hs2_lt_s1))).intervalIntegrable_of_Icc (le_of_lt hs2_pos)
  have hint2 : IntervalIntegrable g MeasureTheory.volume s2 s1 :=
    (hg_cont.mono (Set.Icc_subset_Icc_left (le_of_lt hs2_pos))).intervalIntegrable_of_Icc (le_of_lt hs2_lt_s1)
  have hsplit := intervalIntegral.integral_add_adjacent_intervals hint1 hint2
  have hpos_tail : 0 < ∫ u in s2..s1, g u := by
    apply intervalIntegral.integral_pos hs2_lt_s1
      (hg_cont.mono (Set.Icc_subset_Icc_left (le_of_lt hs2_pos)))
    · intro u hu
      dsimp only [g]
      have hu0 : 0 ≤ u := le_trans (le_of_lt hs2_pos) (le_of_lt hu.1)
      have hu2 : u ^ 2 < 1 := by nlinarith [hu.1, hu.2, hs1_lt1, hs2_pos]
      exact div_nonneg (pow_nonneg hu0 _) (le_of_lt (Real.sqrt_pos.mpr (by linarith)))
    · refine ⟨s2, Set.left_mem_Icc.mpr (le_of_lt hs2_lt_s1), ?_⟩
      dsimp only [g]
      have hu2 : s2 ^ 2 < 1 := by nlinarith [hs2_pos, hs2_lt_s1, hs1_lt1]
      exact div_pos (pow_pos hs2_pos _) (Real.sqrt_pos.mpr (by linarith))
  linarith

lemma p1SphereEven_continuousOn (d : ℕ) {a b : ℝ} (ha : 0 < a) (hb : b < 1) :
    ContinuousOn (p1SphereEven d) (Set.Icc a b) := by
  by_cases hab : a ≤ b
  · set sA := Real.sqrt (1 - a ^ 2)
    have hsA_lt1 : sA < 1 := by
      rw [Real.sqrt_lt' (by norm_num)]; nlinarith
    have hsA_nn : 0 ≤ sA := Real.sqrt_nonneg _
    set g : ℝ → ℝ := fun u => u ^ (2 * d - 2) / Real.sqrt (1 - u ^ 2)
    have hg_cont : ContinuousOn g (Set.Icc 0 sA) := by
      refine ContinuousOn.div (continuousOn_pow _) (ContinuousOn.sqrt (continuousOn_const.sub (continuousOn_pow 2))) ?_
      intro u hu
      have hu2 : u ^ 2 < 1 := by nlinarith [hu.1, hu.2, hsA_lt1]
      exact ne_of_gt (Real.sqrt_pos.mpr (by linarith))
    have hint_on : MeasureTheory.IntegrableOn g (Set.uIcc 0 sA) MeasureTheory.volume := by
      rw [Set.uIcc_of_le hsA_nn]; exact hg_cont.integrableOn_Icc
    have hprim : ContinuousOn (fun x => ∫ u in (0 : ℝ)..x, g u) (Set.Icc 0 sA) := by
      simpa only [Set.uIcc_of_le hsA_nn] using intervalIntegral.continuousOn_primitive_interval hint_on
    have hmap : Set.MapsTo (fun c : ℝ => Real.sqrt (1 - c ^ 2)) (Set.Icc a b) (Set.Icc 0 sA) := by
      intro c hc
      exact ⟨Real.sqrt_nonneg _, Real.sqrt_le_sqrt (by nlinarith [hc.1, hc.2, ha])⟩
    have hcomp : ContinuousOn (fun c : ℝ => ∫ u in (0 : ℝ)..(Real.sqrt (1 - c ^ 2)), g u) (Set.Icc a b) :=
      hprim.comp (ContinuousOn.sqrt (continuousOn_const.sub (continuousOn_pow 2))) hmap
    refine ((continuousOn_const (c := (doubleFactEven (d - 1) : ℝ) / ((doubleFactOdd (d - 1) : ℝ) * Real.pi))).mul hcomp).congr ?_
    intro c hc
    have hc1 : c < 1 := lt_of_le_of_lt hc.2 hb
    simp [p1SphereEven, hc1, g]
  · have hemp : Set.Icc a b = ∅ := Set.Icc_eq_empty hab
    rw [hemp]; exact continuousOn_empty _

/-- Outward-rounded enclosure of the dimensionless Liu volume ratio `w^{2d} / wLo^{2d}`
at `c = cHi`, kept `O(1)` by pairing `r^2 / wLo` inside the `(d - 1)`-th power. -/
def Iv.liuWRatio (d : ℕ) (dfoD : ℤ) (piIv cHiIv wLoIv : Iv) : Iv :=
  forceIv (Iv.mulNonneg cHiIv cHiIv) fun c2 =>
  forceIv (Iv.divPos (Iv.clampNonneg (Iv.sub (Iv.ofInt 1) c2)) c2) fun r2 =>
  forceIv (Iv.divPos r2 wLoIv) fun rw =>
  forceIv (Iv.mulNonneg piIv rw) fun q =>
  forceIv (Iv.powNonneg q (d - 1)) fun qpow =>
  let num : ℤ := ((2 : ℤ) ^ (2 * d) - 1) * (2 : ℤ) ^ d
  let den : ℤ := (d : ℤ) * dfoD
  forceIv (Iv.divIntPos (Iv.mulIntNonneg num qpow) den) fun inner =>
  Iv.mulNonneg (Iv.divPos (Iv.ofInt 1) wLoIv) (Iv.mulNonneg rw (Iv.mulNonneg inner inner))

lemma iv_liuWRatio_sound (d : ℕ) (hd : 1 ≤ d) {cHi wLo : ℝ} {piIv cHiIv wLoIv : Iv}
    (hc0 : 0 < cHi) (hc1 : cHi < 1) (hw0 : 0 < wLo)
    (hpi0 : 0 ≤ piIv.1) (hpi : Iv.Contains Real.pi piIv)
    (hcLo : 0 ≤ cHiIv.1) (hcIv : Iv.Contains cHi cHiIv)
    (hc2_pos : 0 < (Iv.mulNonneg cHiIv cHiIv).1)
    (hwLo_pos : 0 < wLoIv.1) (hwIv : Iv.Contains wLo wLoIv) :
    Iv.Contains
      (((2 * ((2 : ℝ) ^ (2 * d) - 1) * unitBallVolOdd d / (2 * (d : ℝ))) ^ 2 *
        ((1 - cHi ^ 2) / cHi ^ 2) ^ (2 * d - 1)) / wLo ^ (2 * d))
      (Iv.liuWRatio d (doubleFactOdd d : ℤ) piIv cHiIv wLoIv) := by
  unfold Iv.liuWRatio
  simp only [forceIv_eq]
  set c2 := Iv.mulNonneg cHiIv cHiIv
  set s2 := Iv.clampNonneg (Iv.sub (Iv.ofInt 1) c2)
  set r2 := Iv.divPos s2 c2
  set rwIv := Iv.divPos r2 wLoIv
  set q := Iv.mulNonneg piIv rwIv
  set qpow := Iv.powNonneg q (d - 1)
  set num : ℤ := ((2 : ℤ) ^ (2 * d) - 1) * (2 : ℤ) ^ d
  set den : ℤ := (d : ℤ) * (doubleFactOdd d : ℤ)
  set inner := Iv.divIntPos (Iv.mulIntNonneg num qpow) den
  have hc2_iv : Iv.Contains (cHi ^ 2) c2 := by
    rw [sq]; exact iv_mul_nonneg_sound hcLo hcLo hcIv hcIv
  have hs2_iv : Iv.Contains (1 - cHi ^ 2) s2 :=
    iv_clampNonneg_sound (by nlinarith) (iv_sub_sound (by simpa using iv_ofInt_sound 1) hc2_iv)
  have hs2_lo : 0 ≤ s2.1 := le_max_left _ _
  have hr2_iv : Iv.Contains ((1 - cHi ^ 2) / cHi ^ 2) r2 :=
    iv_div_pos_sound hc2_pos hs2_iv hc2_iv
  have hr2_lo : 0 ≤ r2.1 := by
    dsimp only [r2, Iv.divPos]
    simp only [hs2_lo, ↓reduceIte]
    exact zFloorDiv_nonneg (mul_nonneg hs2_lo (le_of_lt ivScale_pos)) (lt_of_lt_of_le hc2_pos (iv_le_of_contains hc2_iv))
  have hrw_iv : Iv.Contains (((1 - cHi ^ 2) / cHi ^ 2) / wLo) rwIv :=
    iv_div_pos_sound hwLo_pos hr2_iv hwIv
  have hrw_lo : 0 ≤ rwIv.1 := by
    dsimp only [rwIv, Iv.divPos]
    simp only [hr2_lo, ↓reduceIte]
    exact zFloorDiv_nonneg (mul_nonneg hr2_lo (le_of_lt ivScale_pos)) (lt_of_lt_of_le hwLo_pos (iv_le_of_contains hwIv))
  have hq_iv : Iv.Contains (Real.pi * (((1 - cHi ^ 2) / cHi ^ 2) / wLo)) q :=
    iv_mul_nonneg_sound hpi0 hrw_lo hpi hrw_iv
  have hq_lo : 0 ≤ q.1 := iv_mul_nonneg_lo_nonneg hpi0 hrw_lo
  have hqpow_iv : Iv.Contains ((Real.pi * (((1 - cHi ^ 2) / cHi ^ 2) / wLo)) ^ (d - 1)) qpow :=
    iv_pow_nonneg_sound hq_lo hq_iv (d - 1)
  have hqpow_lo : 0 ≤ qpow.1 := iv_pow_nonneg_lo_nonneg hq_lo _
  have hnum_nn : 0 ≤ num := by
    dsimp only [num]
    have h1 : (1 : ℤ) ≤ (2 : ℤ) ^ (2 * d) := one_le_pow₀ (by omega)
    exact mul_nonneg (by omega) (pow_nonneg (by omega) d)
  have hdfo_pos : 0 < doubleFactOdd d := by
    unfold doubleFactOdd; exact Finset.prod_pos fun i hi => by have := (Finset.mem_Icc.mp hi).1; omega
  have hden_pos : 0 < den := mul_pos (by omega) (by exact_mod_cast hdfo_pos)
  have hmul_iv := iv_mul_int_nonneg_sound num hnum_nn hqpow_iv
  have hinner_iv := iv_div_int_pos_sound den hden_pos hmul_iv
  have hinner_lo : 0 ≤ inner.1 :=
    zFloorDiv_nonneg (mul_nonneg hnum_nn hqpow_lo) hden_pos
  have hinv_iv : Iv.Contains (1 / wLo) (Iv.divPos (Iv.ofInt 1) wLoIv) :=
    iv_div_pos_sound hwLo_pos (by simpa using iv_ofInt_sound 1) hwIv
  have hinv_lo : 0 ≤ (Iv.divPos (Iv.ofInt 1) wLoIv).1 := by
    dsimp only [Iv.divPos, Iv.ofInt]
    have h1 : 0 ≤ (1 : ℤ) * IV_SCALE := mul_nonneg (by omega) (le_of_lt ivScale_pos)
    simp only [h1, ↓reduceIte]
    exact zFloorDiv_nonneg (mul_nonneg h1 (le_of_lt ivScale_pos)) (lt_of_lt_of_le hwLo_pos (iv_le_of_contains hwIv))
  have hsq_iv := iv_mul_nonneg_sound hinner_lo hinner_lo hinner_iv hinner_iv
  have hsq_lo := iv_mul_nonneg_lo_nonneg hinner_lo hinner_lo
  have hprod_iv := iv_mul_nonneg_sound hinv_lo (iv_mul_nonneg_lo_nonneg hrw_lo hsq_lo) hinv_iv
    (iv_mul_nonneg_sound hrw_lo hsq_lo hrw_iv hsq_iv)
  set r2R := (1 - cHi ^ 2) / cHi ^ 2
  have hd_ne : (d : ℝ) ≠ 0 := by positivity
  have hdfo_ne : (doubleFactOdd d : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hdfo_pos
  have hw_ne : wLo ≠ 0 := ne_of_gt hw0
  have halg : ((2 * ((2 : ℝ) ^ (2 * d) - 1) * unitBallVolOdd d / (2 * (d : ℝ))) ^ 2 *
      r2R ^ (2 * d - 1)) / wLo ^ (2 * d) =
      (1 / wLo) * ((r2R / wLo) *
        ((((num : ℝ) * (Real.pi * (r2R / wLo)) ^ (d - 1)) / (den : ℝ)) *
         (((num : ℝ) * (Real.pi * (r2R / wLo)) ^ (d - 1)) / (den : ℝ)))) := by
    unfold unitBallVolOdd
    have hnumR : (num : ℝ) = ((2 : ℝ) ^ (2 * d) - 1) * (2 : ℝ) ^ d := by
      dsimp only [num]; push_cast; rfl
    have hdenR : (den : ℝ) = (d : ℝ) * (doubleFactOdd d : ℝ) := by
      dsimp only [den]; push_cast; rfl
    rw [hnumR, hdenR]
    have hp1 : r2R ^ (2 * d - 1) = r2R * (r2R ^ (d - 1)) ^ 2 := by
      rw [← pow_mul, ← pow_succ']; congr 1; omega
    have hp2 : wLo ^ (2 * d) = wLo * wLo * (wLo ^ (d - 1)) ^ 2 := by
      rw [← pow_mul, mul_assoc, ← pow_succ', ← pow_succ']; congr 1; omega
    rw [hp1, hp2]
    simp only [mul_pow, div_pow]
    have hwp : wLo ^ (d - 1) ≠ 0 := pow_ne_zero (d - 1) hw_ne
    field_simp [hd_ne, hdfo_ne, hw_ne, hwp]
  rw [halg]
  exact hprod_iv

/-- Master formal theorem certifying both existence (via IVT) and a rigorous outward-rounded
upper bound `g < gCap` for Liu's universal bound `IsLiuBoundEven d g`. -/
theorem liu_bound_exists_and_ub (d J : ℕ) (hd : 1 ≤ d) (hJ : 1 ≤ J)
    {cLo cHi wLo gCap : ℝ} {normP1Iv cLoIv cHiIv wLoIv : Iv}
    (hcLo0 : 0 < cLo) (hcLt : cLo < cHi) (hcHi1 : cHi < 1) (hwLo0 : 0 < wLo)
    (hnorm0 : 0 ≤ normP1Iv.1)
    (hnorm : Iv.Contains ((doubleFactEven (d - 1) : ℝ) / ((doubleFactOdd (d - 1) : ℝ) * Real.pi)) normP1Iv)
    (hcLo_lo : 0 ≤ cLoIv.1) (hcLo_iv : Iv.Contains cLo cLoIv)
    (hcHi_lo : 0 ≤ cHiIv.1) (hcHi_iv : Iv.Contains cHi cHiIv)
    (hwLo_pos : 0 < wLoIv.1) (hwLo_iv : Iv.Contains wLo wLoIv)
    (hcLo2_pos : 0 < (Iv.mulNonneg cLoIv cLoIv).1)
    (hcHi2_pos : 0 < (Iv.mulNonneg cHiIv cHiIv).1)
    (hchk1 : (Iv.ofRat ((2 : ℤ) ^ (2 * d - 1)) ((2 : ℤ) ^ (2 * d) - 1)).2 <
      (Iv.p1Scaled4 d normP1Iv (ivP1Coeffs d J).1 (ivP1Coeffs d J).2 cLoIv).1)
    (hchk2 : (Iv.p1Scaled4 d normP1Iv (ivP1Coeffs d J).1 (ivP1Coeffs d J).2 cHiIv).2 <
      (Iv.ofRat ((2 : ℤ) ^ (2 * d - 1)) ((2 : ℤ) ^ (2 * d) - 1)).1)
    (hchk3 : IV_SCALE < (Iv.liuWRatio d (doubleFactOdd d : ℤ) Iv.pi cHiIv wLoIv).1)
    (hchk4 : (1 + ((2 * (d : ℝ) - 1) / (2 * (d : ℝ) + 1)) * ((1 - cLo ^ 2) / cLo ^ 2)) /
      ((2 * (d : ℝ) + 2) * wLo) < gCap) :
    (∃ g, IsLiuBoundEven d g) ∧ (∀ g, IsLiuBoundEven d g → g < gCap) := by
  have hs := ivScaleR_pos
  have hden2d_pos : (0 : ℤ) < (2 : ℤ) ^ (2 * d) - 1 := by
    have : (2 : ℤ) ^ 2 ≤ (2 : ℤ) ^ (2 * d) := pow_le_pow_right₀ (by omega) (by omega)
    omega
  have hden2dR_pos : (0 : ℝ) < (2 : ℝ) ^ (2 * d) - 1 := by exact_mod_cast hden2d_pos
  have htarg_iv := iv_ofRat_sound ((2 : ℤ) ^ (2 * d - 1)) ((2 : ℤ) ^ (2 * d) - 1) hden2d_pos
  have h4eq : ((4 : ℝ) ^ d) / (2 * ((2 : ℝ) ^ (2 * d) - 1)) =
      (((2 : ℤ) ^ (2 * d - 1) : ℤ) : ℝ) / ((((2 : ℤ) ^ (2 * d) - 1 : ℤ) : ℝ)) := by
    push_cast
    have h4 : (4 : ℝ) ^ d = 2 * (2 : ℝ) ^ (2 * d - 1) := by
      have h42 : (4 : ℝ) ^ d = (2 : ℝ) ^ (2 * d) := by
        rw [show (4 : ℝ) = 2 ^ 2 by norm_num, ← pow_mul]
      rw [h42]
      conv_lhs => rw [show 2 * d = (2 * d - 1) + 1 by omega, pow_succ]
      ring
    rw [h4]; field_simp [ne_of_gt hden2dR_pos]
  have hpLo_s := iv_p1Scaled4_sound d J hd hJ hnorm0 hnorm hcLo0 (lt_trans hcLt hcHi1) hcLo_lo hcLo_iv hcLo2_pos
  have hpHi_s := iv_p1Scaled4_sound d J hd hJ hnorm0 hnorm (lt_trans hcLo0 hcLt) hcHi1 hcHi_lo hcHi_iv hcHi2_pos
  have hpLo_gt : 1 / (2 * ((2 : ℝ) ^ (2 * d) - 1)) < p1SphereEven d cLo := by
    have h1 : (((Iv.ofRat ((2 : ℤ) ^ (2 * d - 1)) ((2 : ℤ) ^ (2 * d) - 1)).2 : ℝ) / ivScaleR) <
        ((Iv.p1Scaled4 d normP1Iv (ivP1Coeffs d J).1 (ivP1Coeffs d J).2 cLoIv).1 : ℝ) / ivScaleR :=
      (div_lt_div_iff_of_pos_right hs).mpr (by exact_mod_cast hchk1)
    have h2 : (4 : ℝ) ^ d / (2 * ((2 : ℝ) ^ (2 * d) - 1)) < (4 : ℝ) ^ d * p1SphereEven d cLo := by
      rw [h4eq]; exact lt_of_le_of_lt htarg_iv.2 (lt_of_lt_of_le h1 hpLo_s.1)
    have h4pos : (0 : ℝ) < (4 : ℝ) ^ d := by positivity
    rw [div_eq_mul_one_div] at h2
    exact lt_of_mul_lt_mul_left h2 (le_of_lt h4pos)
  have hpHi_lt : p1SphereEven d cHi < 1 / (2 * ((2 : ℝ) ^ (2 * d) - 1)) := by
    have h1 : ((Iv.p1Scaled4 d normP1Iv (ivP1Coeffs d J).1 (ivP1Coeffs d J).2 cHiIv).2 : ℝ) / ivScaleR <
        (((Iv.ofRat ((2 : ℤ) ^ (2 * d - 1)) ((2 : ℤ) ^ (2 * d) - 1)).1 : ℝ) / ivScaleR) :=
      (div_lt_div_iff_of_pos_right hs).mpr (by exact_mod_cast hchk2)
    have h2 : (4 : ℝ) ^ d * p1SphereEven d cHi < (4 : ℝ) ^ d / (2 * ((2 : ℝ) ^ (2 * d) - 1)) := by
      rw [h4eq]; exact lt_of_le_of_lt hpHi_s.2 (lt_of_lt_of_le h1 htarg_iv.1)
    have h4pos : (0 : ℝ) < (4 : ℝ) ^ d := by positivity
    rw [div_eq_mul_one_div] at h2
    exact lt_of_mul_lt_mul_left h2 (le_of_lt h4pos)
  have hwr_s := iv_liuWRatio_sound d hd (lt_trans hcLo0 hcLt) hcHi1 hwLo0
    (le_of_lt iv_pi_lo_pos) iv_pi_sound hcHi_lo hcHi_iv hcHi2_pos hwLo_pos hwLo_iv
  have hwr_gt1 : 1 < (((2 * ((2 : ℝ) ^ (2 * d) - 1) * unitBallVolOdd d / (2 * (d : ℝ))) ^ 2 *
      ((1 - cHi ^ 2) / cHi ^ 2) ^ (2 * d - 1)) / wLo ^ (2 * d)) := by
    have h1 : 1 < ((Iv.liuWRatio d (doubleFactOdd d : ℤ) Iv.pi cHiIv wLoIv).1 : ℝ) / ivScaleR := by
      rw [one_lt_div hs, ← ivScale_cast]; exact_mod_cast hchk3
    exact lt_of_lt_of_le h1 hwr_s.1
  constructor
  · have hcont := p1SphereEven_continuousOn d hcLo0 hcHi1
    have hmem : 1 / (2 * ((2 : ℝ) ^ (2 * d) - 1)) ∈ Set.Icc (p1SphereEven d cHi) (p1SphereEven d cLo) :=
      ⟨le_of_lt hpHi_lt, le_of_lt hpLo_gt⟩
    obtain ⟨c, hc_mem, hc_eq⟩ := intermediate_value_Icc' (le_of_lt hcLt) hcont hmem
    have hc0 : 0 < c := lt_of_lt_of_le hcLo0 hc_mem.1
    have hc1 : c < 1 := lt_of_le_of_lt hc_mem.2 hcHi1
    set rhs := (2 * ((2 : ℝ) ^ (2 * d) - 1) * unitBallVolOdd d / (2 * (d : ℝ))) ^ 2 *
        ((1 - c ^ 2) / c ^ 2) ^ (2 * d - 1)
    have hrhs_pos : 0 < rhs := by
      have hdfo_pos : 0 < doubleFactOdd d := by
        unfold doubleFactOdd; exact Finset.prod_pos fun i hi => by have := (Finset.mem_Icc.mp hi).1; omega
      have hodd_pos : 0 < unitBallVolOdd d := by
        unfold unitBallVolOdd; have := Real.pi_pos; positivity
      have hr2_pos : 0 < (1 - c ^ 2) / c ^ 2 := div_pos (by nlinarith) (sq_pos_of_pos hc0)
      positivity
    set w := rhs ^ (1 / (2 * (d : ℝ)))
    have hw0 : 0 < w := Real.rpow_pos_of_pos hrhs_pos _
    have hw_pow : w ^ (2 * d) = rhs := by
      dsimp only [w]
      rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt hrhs_pos)]
      have h2d : (1 / (2 * (d : ℝ))) * ((2 * d : ℕ) : ℝ) = 1 := by
        push_cast; field_simp [show (d : ℝ) ≠ 0 by positivity]
      rw [h2d, Real.rpow_one]
    exact ⟨_, c, w, hc0, hc1, hw0, hc_eq, hw_pow, rfl⟩
  · rintro g ⟨c, w, hc0, hc1, hw0, hc_eq, hw_pow, hg_eq⟩
    have hc_gt : cLo < c := by
      by_contra hle; push Not at hle
      rcases lt_or_eq_of_le hle with hlt | rfl
      · linarith [p1SphereEven_strictAnti_pos d hc0 hlt (lt_trans hcLt hcHi1)]
      · linarith
    have hc_lt : c < cHi := by
      by_contra hle; push Not at hle
      rcases lt_or_eq_of_le hle with hlt | rfl
      · linarith [p1SphereEven_strictAnti_pos d (lt_trans hcLo0 hcLt) hlt hc1]
      · linarith
    have hr2_gt : (1 - cHi ^ 2) / cHi ^ 2 < (1 - c ^ 2) / c ^ 2 := by
      rw [div_lt_div_iff₀ (sq_pos_of_pos (lt_trans hcLo0 hcLt)) (sq_pos_of_pos hc0)]
      nlinarith
    have hr2_lt : (1 - c ^ 2) / c ^ 2 < (1 - cLo ^ 2) / cLo ^ 2 := by
      rw [div_lt_div_iff₀ (sq_pos_of_pos hc0) (sq_pos_of_pos hcLo0)]
      nlinarith
    have hw_gt : wLo < w := by
      have hwLo_pow : wLo ^ (2 * d) <
          (2 * ((2 : ℝ) ^ (2 * d) - 1) * unitBallVolOdd d / (2 * (d : ℝ))) ^ 2 *
            ((1 - cHi ^ 2) / cHi ^ 2) ^ (2 * d - 1) := by
        rwa [one_lt_div (pow_pos hwLo0 _)] at hwr_gt1
      have hr2_pow_le : ((1 - cHi ^ 2) / cHi ^ 2) ^ (2 * d - 1) ≤
          ((1 - c ^ 2) / c ^ 2) ^ (2 * d - 1) :=
        pow_le_pow_left₀ (div_nonneg (by nlinarith) (sq_nonneg _)) (le_of_lt hr2_gt) _
      have hfac_nn : 0 ≤ (2 * ((2 : ℝ) ^ (2 * d) - 1) * unitBallVolOdd d / (2 * (d : ℝ))) ^ 2 := sq_nonneg _
      have hpow_lt : wLo ^ (2 * d) < w ^ (2 * d) := by
        rw [hw_pow]
        exact lt_of_lt_of_le hwLo_pow (mul_le_mul_of_nonneg_left hr2_pow_le hfac_nn)
      by_contra hle; push Not at hle
      have := pow_le_pow_left₀ (le_of_lt hw0) hle (2 * d)
      linarith
    have hnum_lt : 1 + ((2 * (d : ℝ) - 1) / (2 * (d : ℝ) + 1)) * ((1 - c ^ 2) / c ^ 2) <
        1 + ((2 * (d : ℝ) - 1) / (2 * (d : ℝ) + 1)) * ((1 - cLo ^ 2) / cLo ^ 2) := by
      have hcoef_pos : 0 < (2 * (d : ℝ) - 1) / (2 * (d : ℝ) + 1) := by
        have hd1 : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
        exact div_pos (by linarith) (by linarith)
      linarith [mul_lt_mul_of_pos_left hr2_lt hcoef_pos]
    have hnum_pos : 0 < 1 + ((2 * (d : ℝ) - 1) / (2 * (d : ℝ) + 1)) * ((1 - c ^ 2) / c ^ 2) := by
      have hd1 : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
      have hcoef_nn : 0 ≤ (2 * (d : ℝ) - 1) / (2 * (d : ℝ) + 1) := div_nonneg (by linarith) (by linarith)
      have hr2_nn : 0 ≤ (1 - c ^ 2) / c ^ 2 := div_nonneg (by nlinarith) (sq_nonneg _)
      linarith [mul_nonneg hcoef_nn hr2_nn]
    have hden_lt : (2 * (d : ℝ) + 2) * wLo < (2 * (d : ℝ) + 2) * w :=
      mul_lt_mul_of_pos_left hw_gt (by positivity)
    have hg_lt : g < (1 + ((2 * (d : ℝ) - 1) / (2 * (d : ℝ) + 1)) * ((1 - cLo ^ 2) / cLo ^ 2)) /
        ((2 * (d : ℝ) + 2) * wLo) := by
      rw [hg_eq]
      exact lt_trans (div_lt_div_of_pos_left hnum_pos (by positivity) hden_lt)
        (div_lt_div_of_pos_right hnum_lt (by positivity))
    exact lt_trans hg_lt hchk4

end Paper6Zador
