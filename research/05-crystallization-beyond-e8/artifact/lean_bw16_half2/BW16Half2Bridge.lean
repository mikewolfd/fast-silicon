/-
  BW16Half2Bridge.lean
  ====================
  Complete End-to-End Algebraic Soundness Bridge (`H2-3`: `bw16_half2_orbit_cert_sound`)
  for Paper #5 Half-2 (`BW₁₆` Exterior Bloch-Hessian PSD Certification).

  Proves in pure-kernel Lean 4.36 (`0 sorry`, `0 admit`, `0 native_decide`, `0 custom axioms`):
    1. `isCholeskyGershgorinCert_pos`: symmetric Cholesky + strict Gershgorin diagonal dominance
       implies strict positivity `0 < quad272R H_sc y` for every nonzero `y : Fin 272 → ℝ`.
    2. `quad272R_skewPT_zero`: every skew-partial-transpose matrix `N` vanishes identically
       on the lifted rank-1 tensor `x = lift272 u δ = (u, δ₀ u, …, δ₁₅ u)`.
    3. `shell_env_lower_bound`: applying `cvv_lo ≤ cvv_exact` and `cI_exact ≤ cI_hi` BEFORE
       the universal 1D quadratic envelopes (while `1 - cos(...) ≥ 0`) yields a sound polynomial
       lower bound at scale `2^34 = D_C * D_ENV` over both `bw16R8Half` and `bw16R12Half`.
    4. `bw16_half2_orbit_cert_sound` (bit-exact signature matching frozen `BW16Half2Spec.lean`):
       `UniversalEnvelopesSound → checkOrbitCertFWHT cert = true → 0 < blochHessianQuad ...`.
-/
import BW16Half2Defs
import BW16Half2Envelopes
import BW16Half2CertKernel
import BW16Half2Shells
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

namespace BW16Half2

/-! ### 1. Elementary `sumFin` & `List.foldl` Algebraic Helpers -/

private theorem vec16I_get_eval (v : Vec16I) :
    v.get 0 = v.c0 ∧ v.get 1 = v.c1 ∧ v.get 2 = v.c2 ∧ v.get 3 = v.c3 ∧
    v.get 4 = v.c4 ∧ v.get 5 = v.c5 ∧ v.get 6 = v.c6 ∧ v.get 7 = v.c7 ∧
    v.get 8 = v.c8 ∧ v.get 9 = v.c9 ∧ v.get 10 = v.c10 ∧ v.get 11 = v.c11 ∧
    v.get 12 = v.c12 ∧ v.get 13 = v.c13 ∧ v.get 14 = v.c14 ∧ v.get 15 = v.c15 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

private theorem real_add_congr_left {a b c : ℝ} (h : a = b) : a + c = b + c := by rw [h]

private theorem real_add4_le {B s c f : ℝ} (hs : s ≤ 0) (hc : c ≤ 0) (hf : f ≤ 0) :
    B + s + c + f ≤ B := by linarith

private theorem real_pos_of_mul_pos {a b : ℝ} (ha : 0 < a) (hab : 0 < a * b) : 0 < b :=
  pos_of_mul_pos_right hab ha.le

private theorem exists_eq_and_pos_of_pos {a : ℝ} (h : ∀ q : ℝ, a = q → 0 < q) :
    ∃ q : ℝ, q = a ∧ 0 < q :=
  ⟨a, rfl, h a rfl⟩

private theorem vec16I_getNat_fin (v : Vec16I) (i : Fin 16) : v.getNat i.val = v.get i := by
  match i with
  | ⟨0, _⟩ => rfl | ⟨1, _⟩ => rfl | ⟨2, _⟩ => rfl | ⟨3, _⟩ => rfl
  | ⟨4, _⟩ => rfl | ⟨5, _⟩ => rfl | ⟨6, _⟩ => rfl | ⟨7, _⟩ => rfl
  | ⟨8, _⟩ => rfl | ⟨9, _⟩ => rfl | ⟨10, _⟩ => rfl | ⟨11, _⟩ => rfl
  | ⟨12, _⟩ => rfl | ⟨13, _⟩ => rfl | ⟨14, _⟩ => rfl | ⟨15, _⟩ => rfl
  | ⟨_ + 16, h⟩ => omega

private theorem sumFin_congr {n : Nat} {f g : Fin n → ℝ} (h : ∀ i, f i = g i) :
    sumFin n f = sumFin n g := by
  induction n with
  | zero => rfl
  | succ m ih =>
    unfold sumFin
    rw [ih (fun i => h ⟨i.val, by omega⟩), h ⟨m, by omega⟩]

private theorem sumFin_zero (n : Nat) : sumFin n (fun _ => (0 : ℝ)) = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => unfold sumFin; rw [ih]; ring

private theorem sumFin_add {n : Nat} (f g : Fin n → ℝ) :
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    rw [ih (fun i => f ⟨i.val, by omega⟩) (fun i => g ⟨i.val, by omega⟩)]
    ring

private theorem sumFin_sub {n : Nat} (f g : Fin n → ℝ) :
    sumFin n (fun i => f i - g i) = sumFin n f - sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    rw [ih (fun i => f ⟨i.val, by omega⟩) (fun i => g ⟨i.val, by omega⟩)]
    ring

private theorem sumFin_neg {n : Nat} (f : Fin n → ℝ) :
    sumFin n (fun i => -f i) = -sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    rw [ih (fun i => f ⟨i.val, by omega⟩)]
    ring

private theorem sumFin_mul_left {n : Nat} (c : ℝ) (f : Fin n → ℝ) :
    sumFin n (fun i => c * f i) = c * sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    rw [ih (fun i => f ⟨i.val, by omega⟩)]
    ring

private theorem sumFin_mul_right {n : Nat} (f : Fin n → ℝ) (c : ℝ) :
    sumFin n (fun i => f i * c) = sumFin n f * c := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    rw [ih (fun i => f ⟨i.val, by omega⟩)]
    ring

private theorem sumFin_le {n : Nat} {f g : Fin n → ℝ} (h : ∀ i, f i ≤ g i) :
    sumFin n f ≤ sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    have h1 := ih (fun i => h ⟨i.val, by omega⟩)
    have h2 := h ⟨m, by omega⟩
    linarith

private theorem sumFin_pos_of_nonneg_exists_pos {n : Nat} {f : Fin n → ℝ}
    (hnn : ∀ i, 0 ≤ f i) (hpos : ∃ i0, 0 < f i0) : 0 < sumFin n f := by
  induction n with
  | zero => rcases hpos with ⟨i0, _⟩; exact Fin.elim0 i0
  | succ m ih =>
    unfold sumFin
    rcases hpos with ⟨i0, hi0⟩
    by_cases hlast : i0.val = m
    · have heq : i0 = ⟨m, by omega⟩ := Fin.ext hlast
      rw [heq] at hi0
      have h1 : 0 ≤ sumFin m (fun i => f ⟨i.val, by omega⟩) :=
        sumFin_nonneg (fun i => hnn ⟨i.val, by omega⟩)
      linarith
    · have hlt : i0.val < m := by omega
      have h1 : 0 < sumFin m (fun i => f ⟨i.val, by omega⟩) :=
        ih (fun i => hnn ⟨i.val, by omega⟩) ⟨⟨i0.val, hlt⟩, by simpa using hi0⟩
      have h2 : 0 ≤ f ⟨m, by omega⟩ := hnn ⟨m, by omega⟩
      linarith

private theorem sumFin_comm {m n : Nat} (f : Fin m → Fin n → ℝ) :
    sumFin m (fun i => sumFin n (fun j => f i j)) =
    sumFin n (fun j => sumFin m (fun i => f i j)) := by
  induction m with
  | zero => simp [sumFin, sumFin_zero]
  | succ k ih =>
    have h1 : sumFin (k + 1) (fun i => sumFin n (fun j => f i j)) =
        sumFin k (fun i => sumFin n (fun j => f ⟨i.val, by omega⟩ j)) +
        sumFin n (fun j => f ⟨k, by omega⟩ j) := rfl
    rw [h1, ih (fun i j => f ⟨i.val, by omega⟩ j), ← sumFin_add]
    exact sumFin_congr (fun _ => rfl)

private theorem sumFin_single {n : Nat} (i0 : Fin n) (v : ℝ) :
    sumFin n (fun j => if j = i0 then v else 0) = v := by
  induction n with
  | zero => exact Fin.elim0 i0
  | succ m ih =>
    have h1 : sumFin (m + 1) (fun j => if j = i0 then v else 0) =
        sumFin m (fun j => if (⟨j.val, by omega⟩ : Fin (m + 1)) = i0 then v else 0) +
        (if (⟨m, by omega⟩ : Fin (m + 1)) = i0 then v else 0) := rfl
    rw [h1]
    by_cases hlast : i0.val = m
    · have heq : i0 = ⟨m, by omega⟩ := Fin.ext hlast
      rw [heq]
      have hz : sumFin m (fun j => if (⟨j.val, by omega⟩ : Fin (m + 1)) = ⟨m, by omega⟩ then v else 0) = 0 := by
        rw [sumFin_congr (fun j => if_neg (by intro h; have := congrArg Fin.val h; dsimp at this; omega))]
        exact sumFin_zero m
      rw [hz]; simp
    · have hlt : i0.val < m := by omega
      have hne : (⟨m, by omega⟩ : Fin (m + 1)) ≠ i0 := by
        intro h; have := congrArg Fin.val h; dsimp at this; omega
      rw [if_neg hne, add_zero]
      have hcongr : sumFin m (fun j => if (⟨j.val, by omega⟩ : Fin (m + 1)) = i0 then v else 0) =
          sumFin m (fun j => if j = ⟨i0.val, hlt⟩ then v else 0) := by
        apply sumFin_congr; intro j
        by_cases hj : j = ⟨i0.val, hlt⟩
        · subst hj; simp
        · have hne' : (⟨j.val, by omega⟩ : Fin (m + 1)) ≠ i0 := by
            intro h; apply hj; exact Fin.ext (by simpa using congrArg Fin.val h)
          rw [if_neg hne', if_neg hj]
      rw [hcongr, ih ⟨i0.val, hlt⟩]

private theorem sumFin_cast {m n : Nat} (h : m = n) (f : Fin m → ℝ) :
    sumFin m f = sumFin n (fun i => f ⟨i.val, by omega⟩) := by
  subst h; rfl

private theorem sumFin_add_split (m k : Nat) (f : Fin (m + k) → ℝ) :
    sumFin (m + k) f =
      sumFin m (fun i => f ⟨i.val, by omega⟩) +
      sumFin k (fun j => f ⟨m + j.val, by omega⟩) := by
  induction k with
  | zero =>
    simp only [Nat.add_zero, sumFin, add_zero]
    exact sumFin_congr (fun i => rfl)
  | succ r ih =>
    have hstep : sumFin (m + (r + 1)) f =
        sumFin (m + r) (fun i => f ⟨i.val, by omega⟩) + f ⟨m + r, by omega⟩ := rfl
    have hstep2 : sumFin (r + 1) (fun j => f ⟨m + j.val, by omega⟩) =
        sumFin r (fun j => f ⟨m + j.val, by omega⟩) + f ⟨m + r, by omega⟩ := rfl
    rw [hstep, ih (fun i => f ⟨i.val, by omega⟩), hstep2]
    ring

private theorem sumFin_succ_zero (m : Nat) (f : Fin (m + 1) → ℝ) :
    sumFin (m + 1) f = f 0 + sumFin m (fun i => f ⟨i.val + 1, by omega⟩) := by
  have h := sumFin_add_split 1 m (fun i => f ⟨i.val, by omega⟩)
  have heq : sumFin (m + 1) f = sumFin (1 + m) (fun i => f ⟨i.val, by omega⟩) :=
    sumFin_cast (by omega) f
  rw [heq, h]
  have h0 : sumFin 1 (fun i => f ⟨i.val, by omega⟩) = f 0 := by
    simp only [sumFin, zero_add]; rfl
  rw [h0]
  congr 1
  apply sumFin_congr; intro i
  congr 1; apply Fin.ext; dsimp; omega

private theorem sumFin_mul_split (m k : Nat) (f : Fin (m * k) → ℝ) :
    sumFin (m * k) f =
      sumFin m (fun a => sumFin k (fun i => f ⟨a.val * k + i.val, by
        have ha := a.isLt; have hi := i.isLt
        have h1 : (a.val + 1) * k ≤ m * k := Nat.mul_le_mul_right k ha
        have h2 : (a.val + 1) * k = a.val * k + k := Nat.succ_mul a.val k
        omega⟩)) := by
  induction m with
  | zero =>
    rw [sumFin_cast (Nat.zero_mul k) f]; rfl
  | succ r ih =>
    have hcast := sumFin_cast (Nat.succ_mul r k) f
    rw [hcast, sumFin_add_split (r * k) k, ih]
    rfl

private theorem sumFin_272_eq_17_16 (f : Fin 272 → ℝ) :
    sumFin 272 f =
      sumFin 17 (fun a => sumFin 16 (fun i => f ⟨a.val * 16 + i.val, by omega⟩)) :=
  sumFin_mul_split 17 16 f

private theorem foldl_add_shift {α : Type} (l : List α) (f : α → ℝ) (init : ℝ) :
    l.foldl (fun acc x => acc + f x) init = init + l.foldl (fun acc x => acc + f x) 0 := by
  induction l generalizing init with
  | nil => simp
  | cons a tl ih =>
    simp only [List.foldl_cons, zero_add]
    rw [ih (init + f a), ih (f a)]
    ring

private theorem foldl_add_int_cast {α : Type} (l : List α) (f : α → Int) (init : Int) :
    ((l.foldl (fun acc x => acc + f x) init : Int) : ℝ) =
      l.foldl (fun acc x => acc + (f x : ℝ)) (init : ℝ) := by
  induction l generalizing init with
  | nil => simp
  | cons a tl ih =>
    simp only [List.foldl_cons]
    rw [ih (init + f a), Int.cast_add]

private theorem foldl_finRange_eq_sumFin (n : Nat) (f : Fin n → ℝ) :
    (List.finRange n).foldl (fun acc i => acc + f i) 0 = sumFin n f := by
  induction n with
  | zero => simp [List.finRange, sumFin]
  | succ m ih =>
    rw [List.finRange_succ_last, List.foldl_append, List.foldl_cons, List.foldl_nil]
    have hmap : ∀ (l : List (Fin m)) (init : ℝ),
        (l.map Fin.castSucc).foldl (fun acc i => acc + f i) init =
          l.foldl (fun acc i => acc + f ⟨i.val, by omega⟩) init := by
      intro l
      induction l with
      | nil => intro _; rfl
      | cons a tl ihl => intro init; simp only [List.map_cons, List.foldl_cons]; exact ihl _
    rw [hmap (List.finRange m) 0, ih (fun i => f ⟨i.val, by omega⟩)]
    rfl

private theorem sumFin_16_eq (f : Fin 16 → ℝ) :
    sumFin 16 f =
      f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 +
      f 8 + f 9 + f 10 + f 11 + f 12 + f 13 + f 14 + f 15 := by
  simp only [sumFin, zero_add]; rfl

private theorem dot16R_eq_sumFin16 (v : Vec16I) (x : Fin 16 → ℝ) :
    dot16R v x = sumFin 16 (fun i => (v.getNat i.val : ℝ) * x i) := by
  rw [sumFin_16_eq]
  have hv := vec16I_get_eval v
  unfold dot16R
  simp only [vec16I_getNat_fin, hv]

private theorem normSqR_eq_sumFin16 (x : Fin 16 → ℝ) :
    normSqR x = sumFin 16 (fun i => x i * x i) := by
  rw [sumFin_16_eq]; unfold normSqR inner16R; ring

private theorem inner16R_eq_sumFin16 (x y : Fin 16 → ℝ) :
    inner16R x y = sumFin 16 (fun i => x i * y i) := by
  rw [sumFin_16_eq]; unfold inner16R; ring

/-! ### 2. Symmetric Cholesky–Gershgorin Strict Positivity (`IsCholeskyGershgorinCert`) -/

private theorem gershgorin_pos (n : Nat) (E : Fin n → Fin n → Int)
    (hsymE : ∀ p q : Fin n, E p q = E q p)
    (hdom : ∀ i : Fin n,
      (List.finRange n).foldl (fun acc j => if j == i then acc else acc + Int.ofNat (Int.natAbs (E i j))) 0 < E i i)
    (y : Fin n → ℝ) (hy : ∃ i0 : Fin n, y i0 ≠ 0) :
    0 < sumFin n (fun p => sumFin n (fun q => (E p q : ℝ) * y p * y q)) := by
  let Q : ℝ := sumFin n (fun p => sumFin n (fun q => (E p q : ℝ) * y p * y q))
  have h2E :
      2 * sumFin n (fun i =>
        ((E i i : ℝ) - sumFin n (fun j => if j = i then 0 else |(E i j : ℝ)|)) * (y i) ^ 2) ≤
      2 * Q := by
    have hlhs : 2 * Q =
        sumFin n (fun i => sumFin n (fun j =>
          if j = i then 2 * (E i i : ℝ) * (y i) ^ 2 else 2 * (E i j : ℝ) * y i * y j)) := by
      dsimp only [Q]
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro i
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro j
      by_cases hij : j = i
      · subst hij; simp; ring
      · rw [if_neg hij]; ring
    have hlb :
        sumFin n (fun i => sumFin n (fun j =>
          if j = i then 2 * (E i i : ℝ) * (y i) ^ 2
          else -|(E i j : ℝ)| * ((y i) ^ 2 + (y j) ^ 2))) ≤
        2 * Q := by
      rw [hlhs]
      apply sumFin_le; intro i
      apply sumFin_le; intro j
      by_cases hij : j = i
      · simp [hij]
      · rw [if_neg hij, if_neg hij]
        exact abs_amgm_pair (E i j : ℝ) (y i) (y j)
    have hsplit :
        sumFin n (fun i => sumFin n (fun j =>
          if j = i then 2 * (E i i : ℝ) * (y i) ^ 2
          else -|(E i j : ℝ)| * ((y i) ^ 2 + (y j) ^ 2))) =
        2 * sumFin n (fun i =>
          ((E i i : ℝ) - sumFin n (fun j => if j = i then 0 else |(E i j : ℝ)|)) * (y i) ^ 2) := by
      have hterm : ∀ i j : Fin n,
          (if j = i then 2 * (E i i : ℝ) * (y i) ^ 2
           else -|(E i j : ℝ)| * ((y i) ^ 2 + (y j) ^ 2)) =
          (if j = i then 2 * (E i i : ℝ) * (y i) ^ 2 else 0) -
          (if j = i then 0 else |(E i j : ℝ)|) * (y i) ^ 2 -
          (if j = i then 0 else |(E i j : ℝ)|) * (y j) ^ 2 := by
        intro i j
        by_cases hij : j = i
        · simp [hij]
        · simp only [if_neg hij]; ring
      rw [sumFin_congr (fun i => sumFin_congr (fun j => hterm i j))]
      rw [sumFin_congr (fun i => sumFin_sub _ _), sumFin_sub]
      rw [sumFin_congr (fun i => sumFin_sub _ _), sumFin_sub]
      have hdiag : sumFin n (fun i => sumFin n (fun j => if j = i then 2 * (E i i : ℝ) * (y i) ^ 2 else 0)) =
          sumFin n (fun i => 2 * (E i i : ℝ) * (y i) ^ 2) :=
        sumFin_congr (fun i => sumFin_single i _)
      have hoff1 : sumFin n (fun i => sumFin n (fun j => (if j = i then 0 else |(E i j : ℝ)|) * (y i) ^ 2)) =
          sumFin n (fun i => sumFin n (fun j => if j = i then 0 else |(E i j : ℝ)|) * (y i) ^ 2) :=
        sumFin_congr (fun i => sumFin_mul_right _ _)
      have hoff2 : sumFin n (fun i => sumFin n (fun j => (if j = i then 0 else |(E i j : ℝ)|) * (y j) ^ 2)) =
          sumFin n (fun i => sumFin n (fun j => if j = i then 0 else |(E i j : ℝ)|) * (y i) ^ 2) := by
        rw [sumFin_comm]
        apply sumFin_congr; intro j
        rw [sumFin_mul_right]
        refine congrArg (· * (y j) ^ 2) ?_
        apply sumFin_congr; intro i
        by_cases hij : j = i
        · subst hij; simp
        · have hji : i ≠ j := fun h => hij h.symm
          rw [if_neg hij, if_neg hji, hsymE i j]
      rw [hdiag, hoff1, hoff2]
      rw [← sumFin_mul_left]
      rw [← sumFin_sub, ← sumFin_sub]
      apply sumFin_congr; intro i; ring
    rw [← hsplit]; exact hlb
  have hmargin : ∀ i : Fin n,
      0 < (E i i : ℝ) - sumFin n (fun j => if j = i then 0 else |(E i j : ℝ)|) := by
    intro i
    have hdi := hdom i
    have hoff_eq :
        (((List.finRange n).foldl (fun acc j => if j == i then acc else acc + Int.ofNat (Int.natAbs (E i j))) 0 : Int) : ℝ) =
        sumFin n (fun j => if j = i then 0 else |(E i j : ℝ)|) := by
      have hrec : ∀ (l : List (Fin n)) (init : Int),
          ((l.foldl (fun acc j => if j == i then acc else acc + Int.ofNat (Int.natAbs (E i j))) init : Int) : ℝ) =
            l.foldl (fun acc j => acc + if j = i then 0 else |(E i j : ℝ)|) (init : ℝ) := by
        intro l
        induction l with
        | nil => intro _; simp
        | cons a tl ih =>
          intro init
          simp only [List.foldl_cons]
          by_cases hai : a = i
          · subst hai
            simp only [beq_self_eq_true, ↓reduceIte, add_zero]
            exact ih init
          · have hbf : (a == i) = false := beq_false_of_ne hai
            simp only [hbf, Bool.false_eq_true, ↓reduceIte, if_neg hai]
            rw [ih (init + Int.ofNat (Int.natAbs (E i a))), Int.cast_add, Int.ofNat_eq_natCast, Int.cast_natCast, Nat.cast_natAbs, Int.cast_abs]
      rw [hrec (List.finRange n) 0, Int.cast_zero, foldl_finRange_eq_sumFin]
    have hlt : (((List.finRange n).foldl (fun acc j => if j == i then acc else acc + Int.ofNat (Int.natAbs (E i j))) 0 : Int) : ℝ) <
        (E i i : ℝ) := Int.cast_lt.mpr hdi
    rw [hoff_eq] at hlt
    exact sub_pos.mpr hlt
  have hE_pos : 0 < sumFin n (fun i =>
      ((E i i : ℝ) - sumFin n (fun j => if j = i then 0 else |(E i j : ℝ)|)) * (y i) ^ 2) := by
    apply sumFin_pos_of_nonneg_exists_pos
    · intro i; exact mul_nonneg (hmargin i).le (sq_nonneg _)
    · rcases hy with ⟨i0, hi0⟩
      exact ⟨i0, mul_pos (hmargin i0) (sq_pos_of_ne_zero hi0)⟩
  have h2Q_pos : 0 < 2 * Q := lt_of_lt_of_le (mul_pos two_pos hE_pos) h2E
  exact pos_of_mul_pos_right h2Q_pos (by norm_num)

private theorem choleskyGershgorin_pos (n : Nat) (H_sc R : Fin n → Fin n → Int) (b_r : Nat)
    (hsym : ∀ p q : Fin n, H_sc p q = H_sc q p)
    (_hb_r : 2 * b_r ≤ 35)
    (hdom : ∀ i : Fin n,
      let shift : Int := 2 ^ (35 - 2 * b_r)
      let E (p q : Fin n) : Int :=
        H_sc p q - (List.finRange n).foldl (fun acc k => acc + R k p * R k q) 0 * shift
      let offAbs : Int :=
        (List.finRange n).foldl (fun acc j => if j == i then acc else acc + Int.ofNat (Int.natAbs (E i j))) 0
      offAbs < E i i)
    (y : Fin n → ℝ) (hy : ∃ i0 : Fin n, y i0 ≠ 0)
    (q_out : ℝ) (hq_out : sumFin n (fun p => sumFin n (fun q => (H_sc p q : ℝ) * y p * y q)) = q_out) :
    0 < q_out := by
  let shift : Int := 2 ^ (35 - 2 * b_r)
  let RTR (p q : Fin n) : Int :=
    (List.finRange n).foldl (fun acc k => acc + R k p * R k q) 0
  let E (p q : Fin n) : Int := H_sc p q - RTR p q * shift
  have hshift_pos : (0 : ℝ) < (shift : ℝ) := by
    dsimp only [shift]; positivity
  have hsymRTR : ∀ p q : Fin n, RTR p q = RTR q p := by
    intro p q
    have hfg : ∀ (l : List (Fin n)) (init : Int),
        l.foldl (fun acc k => acc + R k p * R k q) init =
          l.foldl (fun acc k => acc + R k q * R k p) init := by
      intro l
      induction l with
      | nil => intro _; rfl
      | cons k tl ih => intro init; simp only [List.foldl_cons, Int.mul_comm (R k p) (R k q)]; exact ih _
    exact hfg (List.finRange n) 0
  have hsymE : ∀ p q : Fin n, E p q = E q p := fun p q => by
    dsimp only [E]; rw [hsym p q, hsymRTR p q]
  have hquad_split :
      sumFin n (fun p => sumFin n (fun q => (H_sc p q : ℝ) * y p * y q)) =
        (shift : ℝ) * sumFin n (fun k => (sumFin n (fun j => (R k j : ℝ) * y j)) ^ 2) +
        sumFin n (fun p => sumFin n (fun q => (E p q : ℝ) * y p * y q)) := by
    have hRTR_quad :
        sumFin n (fun p => sumFin n (fun q => (RTR p q : ℝ) * y p * y q)) =
        sumFin n (fun k => (sumFin n (fun j => (R k j : ℝ) * y j)) ^ 2) := by
      have hterm : ∀ p q : Fin n,
          (RTR p q : ℝ) * y p * y q =
            sumFin n (fun k => ((R k p : ℝ) * y p) * ((R k q : ℝ) * y q)) := by
        intro p q
        dsimp only [RTR]
        rw [foldl_add_int_cast, Int.cast_zero,
            show (List.finRange n).foldl (fun acc k => acc + ((R k p * R k q : Int) : ℝ)) 0 =
              sumFin n (fun k => (R k p : ℝ) * (R k q : ℝ)) by
                rw [← foldl_finRange_eq_sumFin]
                have hcon : ∀ (l : List (Fin n)) (init : ℝ),
                    l.foldl (fun acc k => acc + ((R k p * R k q : Int) : ℝ)) init =
                      l.foldl (fun acc k => acc + (R k p : ℝ) * (R k q : ℝ)) init := by
                  intro l; induction l with
                  | nil => intro _; rfl
                  | cons a tl ih => intro init; rw [List.foldl_cons, List.foldl_cons, Int.cast_mul]; exact ih _
                exact hcon _ 0]
        rw [← sumFin_mul_right, ← sumFin_mul_right]
        apply sumFin_congr; intro k; ring
      rw [sumFin_congr (fun p => sumFin_congr (fun q => hterm p q))]
      rw [sumFin_congr (fun p => sumFin_comm (fun q k => ((R k p : ℝ) * y p) * ((R k q : ℝ) * y q)))]
      rw [sumFin_comm]
      apply sumFin_congr; intro k
      rw [sumFin_congr (fun p => sumFin_mul_left ((R k p : ℝ) * y p) (fun q => (R k q : ℝ) * y q))]
      rw [sumFin_mul_right]
      ring
    rw [← hRTR_quad]
    rw [← sumFin_mul_left, ← sumFin_add]
    apply sumFin_congr; intro p
    rw [← sumFin_mul_left, ← sumFin_add]
    apply sumFin_congr; intro q
    dsimp only [E]
    push_cast; ring
  have hcho_nn : 0 ≤ (shift : ℝ) * sumFin n (fun k => (sumFin n (fun j => (R k j : ℝ) * y j)) ^ 2) :=
    mul_nonneg hshift_pos.le (sumFin_nonneg (fun k => sq_nonneg _))
  have hE_pos : 0 < sumFin n (fun p => sumFin n (fun q => (E p q : ℝ) * y p * y q)) :=
    gershgorin_pos n E hsymE hdom y hy
  have hpos : 0 < (shift : ℝ) * sumFin n (fun k => (sumFin n (fun j => (R k j : ℝ) * y j)) ^ 2) +
      sumFin n (fun p => sumFin n (fun q => (E p q : ℝ) * y p * y q)) :=
    add_pos_of_nonneg_of_pos hcho_nn hE_pos
  rw [← hquad_split, hq_out] at hpos
  exact hpos

theorem isCholeskyGershgorinCert_pos {H_sc R : Fin 272 → Fin 272 → Int} {b_r : Nat}
    (hcert : IsCholeskyGershgorinCert H_sc R b_r)
    {y : Fin 272 → ℝ} (hy : ∃ i0 : Fin 272, y i0 ≠ 0) :
    0 < quad272R H_sc y := by
  generalize hq : quad272R H_sc y = q
  have hq' : sumFin 272 (fun p => sumFin 272 (fun q => (H_sc p q : ℝ) * y p * y q)) = q := by
    unfold quad272R at hq; exact hq
  have hdom : ∀ i : Fin 272,
      let shift : Int := 2 ^ (35 - 2 * b_r)
      let E (p q : Fin 272) : Int :=
        H_sc p q - (List.finRange 272).foldl (fun acc k => acc + R k p * R k q) 0 * shift
      let offAbs : Int :=
        (List.finRange 272).foldl (fun acc j => if j == i then acc else acc + Int.ofNat (Int.natAbs (E i j))) 0
      offAbs < E i i := by
    intro i
    have hi := hcert.2.2 i
    dsimp only at hi ⊢
    simp only [Int.ofNat_eq_natCast]
    exact hi
  exact choleskyGershgorin_pos 272 H_sc R b_r hcert.1 hcert.2.1 hdom y hy q hq'

/-! ### 3. Skew-PT Nullspace & `Aᵀ A` PSD Helpers -/

theorem quad272R_skewPT_zero {N : Fin 272 → Fin 272 → Int} (hN : IsSkewPTInt N)
    (u δ : Fin 16 → ℝ) :
    quad272R N (lift272 u δ) = 0 := by
  let x := lift272 u δ
  have hx_swap : ∀ (a b : Fin 17) (i j : Fin 16),
      x ⟨a.val * 16 + i.val, by omega⟩ * x ⟨b.val * 16 + j.val, by omega⟩ =
      x ⟨a.val * 16 + j.val, by omega⟩ * x ⟨b.val * 16 + i.val, by omega⟩ := by
    intro a b i j
    have hx_block : ∀ (c : Fin 17) (k : Fin 16),
        x ⟨c.val * 16 + k.val, by omega⟩ =
          (if hc : c.val = 0 then (1 : ℝ) else δ ⟨c.val - 1, by omega⟩) * u k := by
      intro c k
      dsimp only [x]; unfold lift272
      by_cases hc : c.val = 0
      · have hlt : c.val * 16 + k.val < 16 := by omega
        rw [dif_pos hlt]
        simp only [hc, ↓reduceDIte, one_mul]
        congr 1; apply Fin.ext; dsimp; omega
      · have hge : ¬ (c.val * 16 + k.val < 16) := by omega
        rw [dif_neg hge]
        simp only [hc, ↓reduceDIte]
        have hd : (c.val * 16 + k.val - 16) / 16 = c.val - 1 := by omega
        have hm : (c.val * 16 + k.val - 16) % 16 = k.val := by omega
        congr 1
        · congr 1; apply Fin.ext; exact hd
        · congr 1; apply Fin.ext; exact hm
    rw [hx_block a i, hx_block b j, hx_block a j, hx_block b i]
    ring
  have hneg : quad272R N x = -quad272R N x := by
    have hinner : ∀ (a b : Fin 17),
        sumFin 16 (fun i => sumFin 16 (fun j =>
          (N ⟨a.val * 16 + i.val, by omega⟩ ⟨b.val * 16 + j.val, by omega⟩ : ℝ) *
          x ⟨a.val * 16 + i.val, by omega⟩ * x ⟨b.val * 16 + j.val, by omega⟩)) =
        -sumFin 16 (fun i => sumFin 16 (fun j =>
          (N ⟨a.val * 16 + i.val, by omega⟩ ⟨b.val * 16 + j.val, by omega⟩ : ℝ) *
          x ⟨a.val * 16 + i.val, by omega⟩ * x ⟨b.val * 16 + j.val, by omega⟩)) := by
      intro a b
      have hstep : ∀ (i j : Fin 16),
          (N ⟨a.val * 16 + i.val, by omega⟩ ⟨b.val * 16 + j.val, by omega⟩ : ℝ) *
          x ⟨a.val * 16 + i.val, by omega⟩ * x ⟨b.val * 16 + j.val, by omega⟩ =
          -((N ⟨a.val * 16 + j.val, by omega⟩ ⟨b.val * 16 + i.val, by omega⟩ : ℝ) *
            x ⟨a.val * 16 + j.val, by omega⟩ * x ⟨b.val * 16 + i.val, by omega⟩) := by
        intro i j
        have hsk : (N ⟨a.val * 16 + i.val, by omega⟩ ⟨b.val * 16 + j.val, by omega⟩ : ℝ) =
            -(N ⟨a.val * 16 + j.val, by omega⟩ ⟨b.val * 16 + i.val, by omega⟩ : ℝ) := by
          exact_mod_cast (hN a b i j).2
        rw [hsk, mul_assoc, hx_swap a b i j]
        ring
      calc
        sumFin 16 (fun i => sumFin 16 (fun j =>
            (N ⟨a.val * 16 + i.val, by omega⟩ ⟨b.val * 16 + j.val, by omega⟩ : ℝ) *
            x ⟨a.val * 16 + i.val, by omega⟩ * x ⟨b.val * 16 + j.val, by omega⟩))
          = sumFin 16 (fun i => sumFin 16 (fun j =>
              -((N ⟨a.val * 16 + j.val, by omega⟩ ⟨b.val * 16 + i.val, by omega⟩ : ℝ) *
                x ⟨a.val * 16 + j.val, by omega⟩ * x ⟨b.val * 16 + i.val, by omega⟩))) :=
            sumFin_congr (fun i => sumFin_congr (fun j => hstep i j))
        _ = -sumFin 16 (fun i => sumFin 16 (fun j =>
              (N ⟨a.val * 16 + j.val, by omega⟩ ⟨b.val * 16 + i.val, by omega⟩ : ℝ) *
              x ⟨a.val * 16 + j.val, by omega⟩ * x ⟨b.val * 16 + i.val, by omega⟩)) := by
            rw [sumFin_congr (fun i => sumFin_neg _), sumFin_neg]
        _ = -sumFin 16 (fun j => sumFin 16 (fun i =>
              (N ⟨a.val * 16 + j.val, by omega⟩ ⟨b.val * 16 + i.val, by omega⟩ : ℝ) *
              x ⟨a.val * 16 + j.val, by omega⟩ * x ⟨b.val * 16 + i.val, by omega⟩)) := by
            rw [sumFin_comm]
    have h272 : quad272R N x =
        sumFin 17 (fun a => sumFin 17 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
          (N ⟨a.val * 16 + i.val, by omega⟩ ⟨b.val * 16 + j.val, by omega⟩ : ℝ) *
          x ⟨a.val * 16 + i.val, by omega⟩ * x ⟨b.val * 16 + j.val, by omega⟩)))) := by
      unfold quad272R
      rw [sumFin_272_eq_17_16]
      rw [sumFin_congr (fun a => sumFin_congr (fun i => sumFin_272_eq_17_16 _))]
      rw [sumFin_congr (fun a => sumFin_comm (fun i b => sumFin 16 (fun j => _)))]
    calc
      quad272R N x
        = sumFin 17 (fun a => sumFin 17 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
            (N ⟨a.val * 16 + i.val, by omega⟩ ⟨b.val * 16 + j.val, by omega⟩ : ℝ) *
            x ⟨a.val * 16 + i.val, by omega⟩ * x ⟨b.val * 16 + j.val, by omega⟩)))) := h272
      _ = sumFin 17 (fun a => sumFin 17 (fun b => -sumFin 16 (fun i => sumFin 16 (fun j =>
            (N ⟨a.val * 16 + i.val, by omega⟩ ⟨b.val * 16 + j.val, by omega⟩ : ℝ) *
            x ⟨a.val * 16 + i.val, by omega⟩ * x ⟨b.val * 16 + j.val, by omega⟩)))) :=
          sumFin_congr (fun a => sumFin_congr (fun b => hinner a b))
      _ = -sumFin 17 (fun a => sumFin 17 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
            (N ⟨a.val * 16 + i.val, by omega⟩ ⟨b.val * 16 + j.val, by omega⟩ : ℝ) *
            x ⟨a.val * 16 + i.val, by omega⟩ * x ⟨b.val * 16 + j.val, by omega⟩)))) := by
          rw [sumFin_congr (fun a => sumFin_neg _), sumFin_neg]
      _ = -quad272R N x := by rw [← h272]
  linarith

private def quad16R (M : Fin 16 → Fin 16 → Int) (u : Fin 16 → ℝ) : ℝ :=
  sumFin 16 (fun i => sumFin 16 (fun j => (M i j : ℝ) * u i * u j))

private theorem quad16R_ata_nonneg (A : Fin 16 → Fin 16 → Int) (u : Fin 16 → ℝ) :
    0 ≤ quad16R (ataEntry A) u := by
  have heq : quad16R (ataEntry A) u =
      sumFin 16 (fun k => (sumFin 16 (fun i => (A k i : ℝ) * u i)) ^ 2) := by
    unfold quad16R
    have hterm : ∀ i j : Fin 16,
        (ataEntry A i j : ℝ) * u i * u j =
          sumFin 16 (fun k => ((A k i : ℝ) * u i) * ((A k j : ℝ) * u j)) := by
      intro i j
      unfold ataEntry
      rw [foldl_add_int_cast, Int.cast_zero]
      have hcast : (List.finRange 16).foldl (fun acc k => acc + ((A k i * A k j : Int) : ℝ)) 0 =
          sumFin 16 (fun k => (A k i : ℝ) * (A k j : ℝ)) := by
        rw [← foldl_finRange_eq_sumFin]
        have hcon : ∀ (l : List (Fin 16)) (init : ℝ),
            l.foldl (fun acc k => acc + ((A k i * A k j : Int) : ℝ)) init =
              l.foldl (fun acc k => acc + (A k i : ℝ) * (A k j : ℝ)) init := by
          intro l; induction l with
          | nil => intro _; rfl
          | cons a tl ih => intro init; rw [List.foldl_cons, List.foldl_cons, Int.cast_mul]; exact ih _
        exact hcon _ 0
      rw [hcast, ← sumFin_mul_right, ← sumFin_mul_right]
      apply sumFin_congr; intro k; ring
    rw [sumFin_congr (fun i => sumFin_congr (fun j => hterm i j))]
    rw [sumFin_congr (fun i => sumFin_comm _)]
    rw [sumFin_comm]
    apply sumFin_congr; intro k
    rw [sumFin_congr (fun i => sumFin_mul_left ((A k i : ℝ) * u i) (fun j => (A k j : ℝ) * u j))]
    rw [sumFin_mul_right]; ring
  rw [heq]
  exact sumFin_nonneg (fun k => sq_nonneg _)

/-! ### 4. Sound Envelope Lower Bound (`cvvLo / cIHi` Applied BEFORE Envelopes While `1 - cos ≥ 0`) -/

private theorem cos_two_pi_dot_phase (k0Num32 v : Vec16I) (δ : Fin 16 → ℝ)
    (hdiv4 : (dot16 v k0Num32) % 4 = 0) :
    Real.cos (2 * Real.pi * dot16R v (fun i => (k0Num32.get i : ℝ) / 32 + δ i)) =
      Real.cos (((phaseR8 k0Num32 v).val : ℝ) * Real.pi / 4 + 2 * Real.pi * dot16R v δ) := by
  have hdot : dot16R v (fun i => (k0Num32.get i : ℝ) / 32 + δ i) =
      (dot16 v k0Num32 : ℝ) / 32 + dot16R v δ := by
    have hk := vec16I_get_eval k0Num32
    unfold dot16R dot16
    simp only [hk, Int.cast_add, Int.cast_mul]; ring
  rw [hdot]
  let d := dot16 v k0Num32
  let r := (phaseR8 k0Num32 v).val
  have hd_decomp : ∃ q : Int, d = 32 * q + 4 * (r : Int) := by
    have hr_def : r = ((((d % 32 + 32) % 32) / 4).toNat) % 8 := rfl
    have hrem : (d % 32 + 32) % 32 = 4 * (r : Int) := by
      have hm_lt : (d % 32 + 32) % 32 < 32 := by omega
      have hm_nn : 0 ≤ (d % 32 + 32) % 32 := by omega
      have hm_d4 : ((d % 32 + 32) % 32) % 4 = 0 := by omega
      have hq_lt : ((d % 32 + 32) % 32) / 4 < 8 := by omega
      have hq_nn : 0 ≤ ((d % 32 + 32) % 32) / 4 := by omega
      rw [hr_def]
      omega
    refine ⟨(d - 4 * (r : Int)) / 32, ?_⟩
    omega
  rcases hd_decomp with ⟨q, hq⟩
  have harg :
      2 * Real.pi * ((d : ℝ) / 32 + dot16R v δ) =
        ((r : ℝ) * Real.pi / 4 + 2 * Real.pi * dot16R v δ) + (q : ℝ) * (2 * Real.pi) := by
    have hqR : (d : ℝ) = 32 * (q : ℝ) + 4 * (r : ℝ) := by exact_mod_cast hq
    rw [hqR]; ring
  rw [harg, Real.cos_add_int_mul_two_pi]

private theorem sumFin4_add (f g : Fin 16 → Fin 16 → Fin 16 → Fin 16 → ℝ) :
    sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => f a b i j + g a b i j)))) =
    sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => f a b i j)))) +
    sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => g a b i j)))) := by
  rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_congr (fun i => sumFin_add _ _)))]
  rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_add _ _))]
  rw [sumFin_congr (fun a => sumFin_add _ _), sumFin_add]

private theorem shell_env_lower_bound
    (L : List Vec16I) (k0Num32 : Vec16I) (cvvLo cIHi : Int) (cvvExact cIExact By : ℝ)
    (eMin eMax : Fin 8 → QuadEnv) (δ u : Fin 16 → ℝ)
    (hcvv_nn : 0 ≤ (cvvLo : ℝ))
    (hcvv_le : (cvvLo : ℝ) / (D_C : ℝ) ≤ cvvExact)
    (hcI_nn : 0 ≤ (cIHi : ℝ))
    (hcI_le : cIExact ≤ (cIHi : ℝ) / (D_C : ℝ))
    (henvL : ∀ (r : Fin 8) (y : ℝ), |y| ≤ By →
      (eMin r).evalR y ≤ 1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ∧
      1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ≤ (eMax r).evalR y)
    (hvecs : ∀ v ∈ L, (dot16 v k0Num32) % 4 = 0 ∧ |dot16R v δ| ≤ By) :
    (sumFin 16 (fun i => sumFin 16 (fun j => (shellM0 L cvvLo eMin k0Num32 i.val j.val : ℝ) * u i * u j)) +
     sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (shellG3 L cvvLo eMin k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) +
     sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (shellS4 L cvvLo eMin k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j)))))) -
    ((shellM0Sh L cIHi eMax k0Num32 : ℝ) * normSqR u +
     sumFin 16 (fun a => (shellGSh L cIHi eMax k0Num32 a.val : ℝ) * δ a * normSqR u) +
     sumFin 16 (fun a => sumFin 16 (fun b => (shellQab L cIHi eMax k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u))) ≤
    ((D_C : ℝ) * (D_ENV : ℝ)) * shellBlochQuad L cvvExact cIExact (fun i => (k0Num32.get i : ℝ) / 32 + δ i) u := by
  have hDC_pos : (0 : ℝ) < (D_C : ℝ) := by unfold D_C; norm_num
  have hDE_pos : (0 : ℝ) < (D_ENV : ℝ) := by unfold D_ENV; norm_num
  have hlhs_fold :
      (sumFin 16 (fun i => sumFin 16 (fun j => (shellM0 L cvvLo eMin k0Num32 i.val j.val : ℝ) * u i * u j)) +
       sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (shellG3 L cvvLo eMin k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) +
       sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (shellS4 L cvvLo eMin k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j)))))) -
      ((shellM0Sh L cIHi eMax k0Num32 : ℝ) * normSqR u +
       sumFin 16 (fun a => (shellGSh L cIHi eMax k0Num32 a.val : ℝ) * δ a * normSqR u) +
       sumFin 16 (fun a => sumFin 16 (fun b => (shellQab L cIHi eMax k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u))) =
      L.foldl (fun acc v =>
        let r := phaseR8 k0Num32 v
        let y := dot16R v δ
        let vu := dot16R v u
        let pMin := ((eMin r).d0 : ℝ) + ((eMin r).d1 : ℝ) * y + ((eMin r).d2 : ℝ) * y ^ 2
        let pMax := ((eMax r).d0 : ℝ) + ((eMax r).d1 : ℝ) * y + ((eMax r).d2 : ℝ) * y ^ 2
        acc + ((cvvLo : ℝ) * pMin * vu ^ 2 - (cIHi : ℝ) * pMax * normSqR u)) 0 := by
    induction L with
    | nil =>
      simp only [shellM0, shellG3, shellS4, shellM0Sh, shellGSh, shellQab, List.foldl_nil,
        Int.cast_zero, zero_mul, sumFin_zero, add_zero, sub_self]
    | cons v rest ih =>
      have hsh_cons : ∀ (f : Vec16I → Int),
          ((v :: rest).foldl (fun acc w => acc + f w) 0 : Int) =
            f v + rest.foldl (fun acc w => acc + f w) 0 := by
        intro f
        have hshift : ∀ (l : List Vec16I) (init : Int),
            l.foldl (fun acc w => acc + f w) init = init + l.foldl (fun acc w => acc + f w) 0 := by
          intro l; induction l with
          | nil => intro _; simp
          | cons a tl iht => intro init; simp only [List.foldl_cons, Int.zero_add]; rw [iht (init + f a), iht (f a)]; ring
        simp only [List.foldl_cons, Int.zero_add]
        exact hshift rest (f v)
      have hm0 : ∀ i j : Fin 16,
          (shellM0 (v :: rest) cvvLo eMin k0Num32 i.val j.val : ℝ) =
            (cvvLo : ℝ) * ((eMin (phaseR8 k0Num32 v)).d0 : ℝ) * (v.getNat i.val : ℝ) * (v.getNat j.val : ℝ) +
            (shellM0 rest cvvLo eMin k0Num32 i.val j.val : ℝ) := by
        intro i j; unfold shellM0; rw [hsh_cons]; push_cast; ring
      have hg3 : ∀ a i j : Fin 16,
          (shellG3 (v :: rest) cvvLo eMin k0Num32 a.val i.val j.val : ℝ) =
            (cvvLo : ℝ) * ((eMin (phaseR8 k0Num32 v)).d1 : ℝ) * (v.getNat a.val : ℝ) * (v.getNat i.val : ℝ) * (v.getNat j.val : ℝ) +
            (shellG3 rest cvvLo eMin k0Num32 a.val i.val j.val : ℝ) := by
        intro a i j; unfold shellG3; rw [hsh_cons]; push_cast; ring
      have hs4 : ∀ a b i j : Fin 16,
          (shellS4 (v :: rest) cvvLo eMin k0Num32 a.val b.val i.val j.val : ℝ) =
            (cvvLo : ℝ) * ((eMin (phaseR8 k0Num32 v)).d2 : ℝ) * (v.getNat a.val : ℝ) * (v.getNat b.val : ℝ) * (v.getNat i.val : ℝ) * (v.getNat j.val : ℝ) +
            (shellS4 rest cvvLo eMin k0Num32 a.val b.val i.val j.val : ℝ) := by
        intro a b i j; unfold shellS4; rw [hsh_cons]; push_cast; ring
      have hm0sh : (shellM0Sh (v :: rest) cIHi eMax k0Num32 : ℝ) =
          (cIHi : ℝ) * ((eMax (phaseR8 k0Num32 v)).d0 : ℝ) + (shellM0Sh rest cIHi eMax k0Num32 : ℝ) := by
        unfold shellM0Sh; rw [hsh_cons]; push_cast; ring
      have hgsh : ∀ a : Fin 16,
          (shellGSh (v :: rest) cIHi eMax k0Num32 a.val : ℝ) =
            (cIHi : ℝ) * ((eMax (phaseR8 k0Num32 v)).d1 : ℝ) * (v.getNat a.val : ℝ) +
            (shellGSh rest cIHi eMax k0Num32 a.val : ℝ) := by
        intro a; unfold shellGSh; rw [hsh_cons]; push_cast; ring
      have hqab : ∀ a b : Fin 16,
          (shellQab (v :: rest) cIHi eMax k0Num32 a.val b.val : ℝ) =
            (cIHi : ℝ) * ((eMax (phaseR8 k0Num32 v)).d2 : ℝ) * (v.getNat a.val : ℝ) * (v.getNat b.val : ℝ) +
            (shellQab rest cIHi eMax k0Num32 a.val b.val : ℝ) := by
        intro a b; unfold shellQab; rw [hsh_cons]; push_cast; ring
      have hvu_sq :
          sumFin 16 (fun i => sumFin 16 (fun j => (v.getNat i.val : ℝ) * (v.getNat j.val : ℝ) * u i * u j)) =
            (dot16R v u) ^ 2 := by
        rw [dot16R_eq_sumFin16, sq, ← sumFin_mul_right]
        apply sumFin_congr; intro i
        rw [← sumFin_mul_left]
        apply sumFin_congr; intro j; ring
      have hv_d : sumFin 16 (fun a => (v.getNat a.val : ℝ) * δ a) = dot16R v δ :=
        (dot16R_eq_sumFin16 v δ).symm
      have hv_d2 :
          sumFin 16 (fun a => sumFin 16 (fun b => (v.getNat a.val : ℝ) * (v.getNat b.val : ℝ) * δ a * δ b)) =
            (dot16R v δ) ^ 2 := by
        rw [dot16R_eq_sumFin16, sq, ← sumFin_mul_right]
        apply sumFin_congr; intro a
        rw [← sumFin_mul_left]
        apply sumFin_congr; intro b; ring
      have h1 :
          sumFin 16 (fun i => sumFin 16 (fun j => (shellM0 (v :: rest) cvvLo eMin k0Num32 i.val j.val : ℝ) * u i * u j)) =
          (cvvLo : ℝ) * ((eMin (phaseR8 k0Num32 v)).d0 : ℝ) * (dot16R v u) ^ 2 +
          sumFin 16 (fun i => sumFin 16 (fun j => (shellM0 rest cvvLo eMin k0Num32 i.val j.val : ℝ) * u i * u j)) := by
        have hs : ∀ i j : Fin 16,
            (shellM0 (v :: rest) cvvLo eMin k0Num32 i.val j.val : ℝ) * u i * u j =
            ((cvvLo : ℝ) * ((eMin (phaseR8 k0Num32 v)).d0 : ℝ) * (v.getNat i.val : ℝ) * (v.getNat j.val : ℝ)) * u i * u j +
            (shellM0 rest cvvLo eMin k0Num32 i.val j.val : ℝ) * u i * u j :=
          fun i j => by rw [hm0 i j]; ring
        rw [sumFin_congr (fun i => sumFin_congr (fun j => hs i j)), sumFin_congr (fun i => sumFin_add _ _), sumFin_add]
        apply real_add_congr_left
        rw [← hvu_sq, ← sumFin_mul_left]
        apply sumFin_congr; intro i; rw [← sumFin_mul_left]; apply sumFin_congr; intro j; ring
      have h2 :
          sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (shellG3 (v :: rest) cvvLo eMin k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) =
          (cvvLo : ℝ) * ((eMin (phaseR8 k0Num32 v)).d1 : ℝ) * dot16R v δ * (dot16R v u) ^ 2 +
          sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (shellG3 rest cvvLo eMin k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) := by
        have hs : ∀ a i j : Fin 16,
            (shellG3 (v :: rest) cvvLo eMin k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j) =
            ((cvvLo : ℝ) * ((eMin (phaseR8 k0Num32 v)).d1 : ℝ) * (v.getNat a.val : ℝ) * (v.getNat i.val : ℝ) * (v.getNat j.val : ℝ)) * u i * (δ a * u j) +
            (shellG3 rest cvvLo eMin k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j) :=
          fun a i j => by rw [hg3 a i j]; ring
        rw [sumFin_congr (fun a => sumFin_congr (fun i => sumFin_congr (fun j => hs a i j))),
            sumFin_congr (fun a => sumFin_congr (fun i => sumFin_add _ _)),
            sumFin_congr (fun a => sumFin_add _ _), sumFin_add]
        apply real_add_congr_left
        rw [← hv_d, ← hvu_sq, mul_assoc ((cvvLo : ℝ) * ((eMin (phaseR8 k0Num32 v)).d1 : ℝ)),
            ← sumFin_mul_right, ← sumFin_mul_left]
        apply sumFin_congr; intro a
        rw [← mul_assoc, ← sumFin_mul_left]
        apply sumFin_congr; intro i
        rw [← sumFin_mul_left]
        apply sumFin_congr; intro j; ring
      have h3 :
          sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (shellS4 (v :: rest) cvvLo eMin k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j))))) =
          (cvvLo : ℝ) * ((eMin (phaseR8 k0Num32 v)).d2 : ℝ) * (dot16R v δ) ^ 2 * (dot16R v u) ^ 2 +
          sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (shellS4 rest cvvLo eMin k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j))))) := by
        have h3_step : ∀ a b i j : Fin 16,
            (shellS4 (v :: rest) cvvLo eMin k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j) =
            ((cvvLo : ℝ) * ((eMin (phaseR8 k0Num32 v)).d2 : ℝ) * (v.getNat a.val : ℝ) * (v.getNat b.val : ℝ) * (v.getNat i.val : ℝ) * (v.getNat j.val : ℝ)) * (δ a * u i) * (δ b * u j) +
            (shellS4 rest cvvLo eMin k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j) :=
          fun a b i j => by rw [hs4 a b i j]; ring
        rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_congr (fun i => sumFin_congr (fun j => h3_step a b i j))))]
        rw [sumFin4_add]
        apply real_add_congr_left
        rw [← hv_d2, ← hvu_sq, mul_assoc ((cvvLo : ℝ) * ((eMin (phaseR8 k0Num32 v)).d2 : ℝ)),
            ← sumFin_mul_right, ← sumFin_mul_left]
        apply sumFin_congr; intro a
        rw [← sumFin_mul_right, ← sumFin_mul_left]
        apply sumFin_congr; intro b
        rw [← mul_assoc, ← sumFin_mul_left]
        apply sumFin_congr; intro i
        rw [← sumFin_mul_left]
        apply sumFin_congr; intro j; ring
      have h5 :
          sumFin 16 (fun a => (shellGSh (v :: rest) cIHi eMax k0Num32 a.val : ℝ) * δ a * normSqR u) =
          (cIHi : ℝ) * ((eMax (phaseR8 k0Num32 v)).d1 : ℝ) * dot16R v δ * normSqR u +
          sumFin 16 (fun a => (shellGSh rest cIHi eMax k0Num32 a.val : ℝ) * δ a * normSqR u) := by
        have hs : ∀ a : Fin 16,
            (shellGSh (v :: rest) cIHi eMax k0Num32 a.val : ℝ) * δ a * normSqR u =
            ((cIHi : ℝ) * ((eMax (phaseR8 k0Num32 v)).d1 : ℝ) * (v.getNat a.val : ℝ)) * δ a * normSqR u +
            (shellGSh rest cIHi eMax k0Num32 a.val : ℝ) * δ a * normSqR u :=
          fun a => by rw [hgsh a]; ring
        rw [sumFin_congr hs, sumFin_add]
        apply real_add_congr_left
        rw [← hv_d, mul_assoc, ← sumFin_mul_right, ← sumFin_mul_left]
        apply sumFin_congr; intro a; ring
      have h6 :
          sumFin 16 (fun a => sumFin 16 (fun b => (shellQab (v :: rest) cIHi eMax k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u)) =
          (cIHi : ℝ) * ((eMax (phaseR8 k0Num32 v)).d2 : ℝ) * (dot16R v δ) ^ 2 * normSqR u +
          sumFin 16 (fun a => sumFin 16 (fun b => (shellQab rest cIHi eMax k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u)) := by
        have hs : ∀ a b : Fin 16,
            (shellQab (v :: rest) cIHi eMax k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u =
            ((cIHi : ℝ) * ((eMax (phaseR8 k0Num32 v)).d2 : ℝ) * (v.getNat a.val : ℝ) * (v.getNat b.val : ℝ)) * δ a * δ b * normSqR u +
            (shellQab rest cIHi eMax k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u :=
          fun a b => by rw [hqab a b]; ring
        rw [sumFin_congr (fun a => sumFin_congr (fun b => hs a b)), sumFin_congr (fun a => sumFin_add _ _), sumFin_add]
        apply real_add_congr_left
        rw [← hv_d2, mul_assoc, ← sumFin_mul_right, ← sumFin_mul_left]
        apply sumFin_congr; intro a
        rw [← sumFin_mul_right, ← sumFin_mul_left]
        apply sumFin_congr; intro b; ring
      rw [h1, h2, h3, hm0sh, h5, h6]
      simp only [List.foldl_cons, zero_add]
      rw [foldl_add_shift rest, ← ih (fun w hw => hvecs w (List.mem_cons_of_mem _ hw))]
      ring
  rw [hlhs_fold]
  -- Compare term-by-term over `L`!
  unfold shellBlochQuad
  have hrhs_mul : ∀ (l : List Vec16I) (f : Vec16I → ℝ) (c : ℝ),
      c * l.foldl (fun acc v => acc + f v) 0 = l.foldl (fun acc v => acc + c * f v) 0 := by
    intro l f c
    induction l with
    | nil => simp
    | cons a tl ih =>
      simp only [List.foldl_cons, zero_add]
      rw [foldl_add_shift tl f, foldl_add_shift tl (fun v => c * f v), mul_add, ih]
  rw [hrhs_mul]
  have hfold_le : ∀ (l : List Vec16I) (f g : Vec16I → ℝ),
      (∀ v ∈ l, f v ≤ g v) →
      l.foldl (fun acc v => acc + f v) 0 ≤ l.foldl (fun acc v => acc + g v) 0 := by
    intro l f g hle
    induction l with
    | nil => simp
    | cons a tl ih =>
      simp only [List.foldl_cons, zero_add]
      rw [foldl_add_shift tl f, foldl_add_shift tl g]
      have ha := hle a (List.mem_cons_self ..)
      have htl := ih (fun v hv => hle v (List.mem_cons_of_mem _ hv))
      linarith
  apply hfold_le
  intro v hv
  rcases hvecs v hv with ⟨hdiv4, hy_le⟩
  set r := phaseR8 k0Num32 v
  set y := dot16R v δ
  set vu := dot16R v u
  set w := 1 - Real.cos (2 * Real.pi * dot16R v (fun i => (k0Num32.get i : ℝ) / 32 + δ i))
  have hw_eq : w = 1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) := by
    dsimp only [w, r, y]; rw [cos_two_pi_dot_phase k0Num32 v δ hdiv4]
  have hw_nn : 0 ≤ w := by
    dsimp only [w]; linarith [Real.cos_le_one (2 * Real.pi * dot16R v (fun i => (k0Num32.get i : ℝ) / 32 + δ i))]
  rcases henvL r y hy_le with ⟨hmin, hmax⟩
  rw [← hw_eq] at hmin hmax
  -- Step 1 (CRITICAL SOUNDNESS ORDER): apply `cvvLo / D_C ≤ cvvExact` & `cIExact ≤ cIHi / D_C` while `w ≥ 0`!
  have hstep1 :
      w * (((cvvLo : ℝ) / (D_C : ℝ)) * vu ^ 2 - ((cIHi : ℝ) / (D_C : ℝ)) * normSqR u) ≤
        w * (cvvExact * vu ^ 2 - cIExact * normSqR u) := by
    apply mul_le_mul_of_nonneg_left _ hw_nn
    have h1 := mul_le_mul_of_nonneg_right hcvv_le (sq_nonneg vu)
    have h2 := mul_le_mul_of_nonneg_right hcI_le (normSqR_nonneg u)
    linarith
  -- Step 2: apply `eMin ≤ w ≤ eMax` while `cvvLo / D_C ≥ 0`, `cIHi / D_C ≥ 0`, `vu² ≥ 0`, `‖u‖² ≥ 0`!
  have hstep2 :
      ((cvvLo : ℝ) / (D_C : ℝ)) * (eMin r).evalR y * vu ^ 2 -
        ((cIHi : ℝ) / (D_C : ℝ)) * (eMax r).evalR y * normSqR u ≤
      w * (((cvvLo : ℝ) / (D_C : ℝ)) * vu ^ 2 - ((cIHi : ℝ) / (D_C : ℝ)) * normSqR u) := by
    have h1 : ((cvvLo : ℝ) / (D_C : ℝ)) * (eMin r).evalR y * vu ^ 2 ≤
        ((cvvLo : ℝ) / (D_C : ℝ)) * w * vu ^ 2 := by
      have hnn : 0 ≤ ((cvvLo : ℝ) / (D_C : ℝ)) * vu ^ 2 :=
        mul_nonneg (div_nonneg hcvv_nn hDC_pos.le) (sq_nonneg vu)
      have := mul_le_mul_of_nonneg_right hmin hnn
      linarith
    have h2 : ((cIHi : ℝ) / (D_C : ℝ)) * w * normSqR u ≤
        ((cIHi : ℝ) / (D_C : ℝ)) * (eMax r).evalR y * normSqR u := by
      have hnn : 0 ≤ ((cIHi : ℝ) / (D_C : ℝ)) * normSqR u :=
        mul_nonneg (div_nonneg hcI_nn hDC_pos.le) (normSqR_nonneg u)
      have := mul_le_mul_of_nonneg_right hmax hnn
      linarith
    linarith
  have hcomb := hstep2.trans hstep1
  have hscaled := mul_le_mul_of_nonneg_left hcomb (mul_pos hDC_pos hDE_pos).le
  have hlhs_eq :
      ((D_C : ℝ) * (D_ENV : ℝ)) *
        (((cvvLo : ℝ) / (D_C : ℝ)) * (eMin r).evalR y * vu ^ 2 -
          ((cIHi : ℝ) / (D_C : ℝ)) * (eMax r).evalR y * normSqR u) =
      (cvvLo : ℝ) * (((eMin r).d0 : ℝ) + ((eMin r).d1 : ℝ) * y + ((eMin r).d2 : ℝ) * y ^ 2) * vu ^ 2 -
        (cIHi : ℝ) * (((eMax r).d0 : ℝ) + ((eMax r).d1 : ℝ) * y + ((eMax r).d2 : ℝ) * y ^ 2) * normSqR u := by
    unfold QuadEnv.evalR
    field_simp [hDC_pos.ne', hDE_pos.ne']
  rw [hlhs_eq] at hscaled
  exact hscaled

/-! ### 5. Exact Quadratic-Form Expansion of `certMatrixH35` & Theorem `H2-3` -/

set_option maxHeartbeats 600000 in
private theorem quad272R_certMatrixH35_decomp
    (base : BaseBlocks34) (k0Num32 : Vec16I) (useClip : Bool)
    (sig20 gam20 : Fin 16 → Fin 16 → Int)
    (facets : List (Vec16I × (Fin 16 → Fin 16 → Int)))
    (N : Fin 272 → Fin 272 → Int)
    (u δ : Fin 16 → ℝ) :
    quad272R (certMatrixH35 base k0Num32 useClip sig20 gam20 facets N) (lift272 u δ) =
      2 * ((sumFin 16 (fun i => sumFin 16 (fun j => (base.getM0 i.val j.val : ℝ) * u i * u j)) +
            sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (base.getG3 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) +
            sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (base.getS4 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j)))))) -
           ((base.m0Sh : ℝ) * normSqR u +
            sumFin 16 (fun a => (base.gSh.getNat a.val : ℝ) * δ a * normSqR u) +
            sumFin 16 (fun a => sumFin 16 (fun b => (base.getQab a.val b.val : ℝ) * δ a * δ b * normSqR u)))) +
      32768 * (normSqR δ - (3 : ℝ) / 128) * quad16R sig20 u +
      (if useClip then -32768 * (normSqR (fun i => (k0Num32.get i : ℝ) / 32 + δ i) - (113 : ℝ) / 512) * quad16R gam20 u else 0) +
      facets.foldl (fun acc (w, L) => acc + 32768 * ((dot16R w δ) ^ 2 - (1 : ℝ) / 16) * quad16R L u) 0 +
      quad272R N (lift272 u δ) := by
  let x := lift272 u δ
  let H0 (p q : Fin 272) : Int :=
    certMatrixH35 base k0Num32 useClip sig20 gam20 facets (fun _ _ => 0) p q
  have hsplitN : quad272R (certMatrixH35 base k0Num32 useClip sig20 gam20 facets N) x =
      quad272R H0 x + quad272R N x := by
    unfold quad272R
    rw [← sumFin_add]
    apply sumFin_congr; intro p
    rw [← sumFin_add]
    apply sumFin_congr; intro q
    dsimp only [H0]; unfold certMatrixH35
    push_cast; ring
  rw [hsplitN]
  refine congrArg (· + quad272R N x) ?_
  -- Decompose `quad272R H0 x` into the 4 block regions: (0,0), (0,1+b), (1+a,0), (1+a,1+b)
  have hx0 : ∀ i : Fin 16, x ⟨(0 : Fin 17).val * 16 + i.val, by omega⟩ = u i := fun i => by
    dsimp only [x]; unfold lift272
    have hlt : (0 : Fin 17).val * 16 + i.val < 16 := by omega
    simp only [hlt, dite_true]
    exact congrArg u (Fin.ext (by dsimp; omega))
  have h0fin : ∀ i : Fin 16, (⟨(0 : Fin 17).val * 16 + i.val, by omega⟩ : Fin 272) = ⟨i.val, by omega⟩ :=
    fun i => Fin.ext (by dsimp; omega)
  have hxS : ∀ (a i : Fin 16), x ⟨(a.val + 1) * 16 + i.val, by omega⟩ = δ a * u i := fun a i => by
    dsimp only [x]; unfold lift272
    have hge : ¬ ((a.val + 1) * 16 + i.val < 16) := by omega
    simp only [hge, dite_false]
    have hd : ((a.val + 1) * 16 + i.val - 16) / 16 = a.val := by omega
    have hm : ((a.val + 1) * 16 + i.val - 16) % 16 = i.val := by omega
    exact congrArg₂ (· * ·) (congrArg δ (Fin.ext hd)) (congrArg u (Fin.ext hm))
  have hdiag_u : ∀ (c : ℝ),
      sumFin 16 (fun i => sumFin 16 (fun j => (if i.val == j.val then c else 0) * u i * u j)) = c * normSqR u := by
    intro c
    rw [normSqR_eq_sumFin16, ← sumFin_mul_left]
    apply sumFin_congr; intro i
    have hinner : sumFin 16 (fun j => (if i.val == j.val then c else 0) * u i * u j) =
        sumFin 16 (fun j => if j = i then c * (u i * u i) else 0) := by
      apply sumFin_congr; intro j
      by_cases hij : j = i
      · subst hij; simp; ring
      · have hne : (i.val == j.val) = false := beq_false_of_ne (fun h => hij (Fin.ext h.symm))
        simp [hne, hij]
    rw [hinner, sumFin_single]
  have hfold_fac_m0 :
      ∀ (fs : List (Vec16I × (Fin 16 → Fin 16 → Int))),
      sumFin 16 (fun i => sumFin 16 (fun j =>
        ((fs.foldl (fun acc (_, L) => acc + L i j * 2048) 0 : Int) : ℝ) * u i * u j)) =
      fs.foldl (fun acc (_, L) => acc + 2048 * quad16R L u) 0 := by
    intro fs
    induction fs with
    | nil => simp [sumFin_zero]
    | cons hd tl ih =>
      rcases hd with ⟨w, L⟩
      have hstep : ∀ i j : Fin 16,
          ((((w, L) :: tl).foldl (fun acc (_, M) => acc + M i j * 2048) 0 : Int) : ℝ) * u i * u j =
            ((L i j : ℝ) * 2048) * u i * u j +
            ((tl.foldl (fun acc (_, M) => acc + M i j * 2048) 0 : Int) : ℝ) * u i * u j := by
        intro i j
        have hsh : ∀ (l : List (Vec16I × (Fin 16 → Fin 16 → Int))) (init : Int),
            l.foldl (fun acc (_, M) => acc + M i j * 2048) init =
              init + l.foldl (fun acc (_, M) => acc + M i j * 2048) 0 := by
          intro l; induction l with
          | nil => intro _; simp
          | cons p rest ihr => intro init; simp only [List.foldl_cons, Int.zero_add]; rw [ihr (init + p.2 i j * 2048), ihr (p.2 i j * 2048)]; ring
        have hcons : ((w, L) :: tl).foldl (fun acc (_, M) => acc + M i j * 2048) 0 =
            L i j * 2048 + tl.foldl (fun acc (_, M) => acc + M i j * 2048) 0 := by
          simp only [List.foldl_cons, Int.zero_add]; exact hsh tl _
        rw [hcons]; push_cast; ring
      rw [sumFin_congr (fun i => sumFin_congr (fun j => hstep i j))]
      rw [sumFin_congr (fun i => sumFin_add _ _), sumFin_add, ih]
      simp only [List.foldl_cons, zero_add]
      conv_rhs => rw [foldl_add_shift tl (fun p => 2048 * quad16R p.2 u)]
      have htl_eq : tl.foldl (fun acc (_, L) => acc + 2048 * quad16R L u) 0 =
          tl.foldl (fun acc p => acc + 2048 * quad16R p.2 u) 0 := rfl
      rw [htl_eq]
      apply real_add_congr_left
      unfold quad16R
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro i
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro j; ring
  have hfold_fac_m0 := hfold_fac_m0 facets
  have hfold_fac_s4 :
      ∀ (fs : List (Vec16I × (Fin 16 → Fin 16 → Int))),
      sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
        ((fs.foldl (fun acc (w, L) => acc + (w.getNat a.val * w.getNat b.val * 32768) * L i j) 0 : Int) : ℝ) *
          (δ a * u i) * (δ b * u j))))) =
      fs.foldl (fun acc (w, L) => acc + 32768 * (dot16R w δ) ^ 2 * quad16R L u) 0 := by
    intro fs
    induction fs with
    | nil => simp [sumFin_zero]
    | cons hd tl ih =>
      rcases hd with ⟨w, L⟩
      have hstep : ∀ a b i j : Fin 16,
          ((((w, L) :: tl).foldl (fun acc (v, M) => acc + (v.getNat a.val * v.getNat b.val * 32768) * M i j) 0 : Int) : ℝ) * (δ a * u i) * (δ b * u j) =
            ((w.getNat a.val : ℝ) * (w.getNat b.val : ℝ) * 32768 * (L i j : ℝ)) * (δ a * u i) * (δ b * u j) +
            ((tl.foldl (fun acc (v, M) => acc + (v.getNat a.val * v.getNat b.val * 32768) * M i j) 0 : Int) : ℝ) * (δ a * u i) * (δ b * u j) := by
        intro a b i j
        have hsh : ∀ (l : List (Vec16I × (Fin 16 → Fin 16 → Int))) (init : Int),
            l.foldl (fun acc (v, M) => acc + (v.getNat a.val * v.getNat b.val * 32768) * M i j) init =
              init + l.foldl (fun acc (v, M) => acc + (v.getNat a.val * v.getNat b.val * 32768) * M i j) 0 := by
          intro l; induction l with
          | nil => intro _; simp
          | cons p rest ihr =>
            intro init; simp only [List.foldl_cons, Int.zero_add]
            rw [ihr (init + p.1.getNat a.val * p.1.getNat b.val * 32768 * p.2 i j),
                ihr (p.1.getNat a.val * p.1.getNat b.val * 32768 * p.2 i j)]; ring
        have hcons : ((w, L) :: tl).foldl (fun acc (v, M) => acc + (v.getNat a.val * v.getNat b.val * 32768) * M i j) 0 =
            (w.getNat a.val * w.getNat b.val * 32768) * L i j +
            tl.foldl (fun acc (v, M) => acc + (v.getNat a.val * v.getNat b.val * 32768) * M i j) 0 := by
          simp only [List.foldl_cons, Int.zero_add]; exact hsh tl _
        rw [hcons]; push_cast; ring
      rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_congr (fun i => sumFin_congr (fun j => hstep a b i j))))]
      rw [sumFin4_add, ih]
      simp only [List.foldl_cons, zero_add]
      conv_rhs => rw [foldl_add_shift tl (fun p => 32768 * (dot16R p.1 δ) ^ 2 * quad16R p.2 u)]
      have htl_eq : tl.foldl (fun acc (w, L) => acc + 32768 * (dot16R w δ) ^ 2 * quad16R L u) 0 =
          tl.foldl (fun acc p => acc + 32768 * (dot16R p.1 δ) ^ 2 * quad16R p.2 u) 0 := rfl
      rw [htl_eq]
      apply real_add_congr_left
      have hwd2 : sumFin 16 (fun a => sumFin 16 (fun b => (w.getNat a.val : ℝ) * (w.getNat b.val : ℝ) * δ a * δ b)) =
          (dot16R w δ) ^ 2 := by
        rw [dot16R_eq_sumFin16, sq, ← sumFin_mul_right]
        apply sumFin_congr; intro a; rw [← sumFin_mul_left]; apply sumFin_congr; intro b; ring
      rw [← hwd2, mul_assoc (32768 : ℝ), ← sumFin_mul_right, ← sumFin_mul_left]
      apply sumFin_congr; intro a
      rw [← sumFin_mul_right, ← sumFin_mul_left]
      apply sumFin_congr; intro b
      unfold quad16R
      rw [← mul_assoc, ← sumFin_mul_left]
      apply sumFin_congr; intro i
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro j; ring
  have hfold_fac_s4 := hfold_fac_s4 facets
  have hfold_fac_comb :
      ∀ (fs : List (Vec16I × (Fin 16 → Fin 16 → Int))),
      fs.foldl (fun acc (w, L) => acc + 32768 * (dot16R w δ) ^ 2 * quad16R L u) 0 -
      fs.foldl (fun acc (_, L) => acc + 2048 * quad16R L u) 0 =
      fs.foldl (fun acc (w, L) => acc + 32768 * ((dot16R w δ) ^ 2 - (1 : ℝ) / 16) * quad16R L u) 0 := by
    intro fs
    induction fs with
    | nil => simp
    | cons hd tl ih =>
      rcases hd with ⟨w, L⟩
      simp only [List.foldl_cons, zero_add]
      rw [foldl_add_shift tl (fun p => 32768 * (dot16R p.1 δ) ^ 2 * quad16R p.2 u),
          foldl_add_shift tl (fun p => 2048 * quad16R p.2 u),
          foldl_add_shift tl (fun p => 32768 * ((dot16R p.1 δ) ^ 2 - (1 : ℝ) / 16) * quad16R p.2 u)]
      linarith
  have hfold_fac_comb := hfold_fac_comb facets
  have hclip_id :
      ((dot16 k0Num32 k0Num32 - 226 : Int) : ℝ) * 32 +
      2 * sumFin 16 (fun a => ((k0Num32.getNat a.val * 1024 : Int) : ℝ) * δ a) +
      32768 * normSqR δ =
      32768 * (normSqR (fun i => (k0Num32.get i : ℝ) / 32 + δ i) - (113 : ℝ) / 512) := by
    have hk0_d : sumFin 16 (fun a => ((k0Num32.getNat a.val * 1024 : Int) : ℝ) * δ a) =
        1024 * dot16R k0Num32 δ := by
      rw [dot16R_eq_sumFin16, ← sumFin_mul_left]
      apply sumFin_congr; intro a; push_cast; ring
    rw [hk0_d]
    have hexp : normSqR (fun i => (k0Num32.get i : ℝ) / 32 + δ i) =
        (dot16 k0Num32 k0Num32 : ℝ) / 1024 + dot16R k0Num32 δ / 16 + normSqR δ := by
      have hk := vec16I_get_eval k0Num32
      unfold normSqR inner16R dot16 dot16R
      simp only [hk, Int.cast_add, Int.cast_mul]; ring
    rw [hexp]; push_cast; ring
  -- Expand `quad272R H0 x` by splitting `17 = 1 + 16` on both `a` and `b`!
  unfold quad272R
  rw [sumFin_272_eq_17_16, sumFin_succ_zero]
  rw [sumFin_congr (fun a => sumFin_congr (fun i => sumFin_272_eq_17_16 _))]
  -- Also rewrite inside the `a = 0` term
  have h00_0b :
      sumFin 16 (fun i => sumFin 272 (fun q => (H0 ⟨(0 : Fin 17).val * 16 + i.val, by omega⟩ q : ℝ) * x ⟨(0 : Fin 17).val * 16 + i.val, by omega⟩ * x q)) =
      sumFin 16 (fun i => sumFin 16 (fun j => (H0 ⟨i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * u i * u j)) +
      sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (H0 ⟨i.val, by omega⟩ ⟨(b.val + 1) * 16 + j.val, by omega⟩ : ℝ) * u i * (δ b * u j)))) := by
    have h0_split : ∀ i : Fin 16,
        sumFin 272 (fun q => (H0 ⟨(0 : Fin 17).val * 16 + i.val, by omega⟩ q : ℝ) * x ⟨(0 : Fin 17).val * 16 + i.val, by omega⟩ * x q) =
        sumFin 16 (fun j => (H0 ⟨(0 : Fin 17).val * 16 + i.val, by omega⟩ ⟨(0 : Fin 17).val * 16 + j.val, by omega⟩ : ℝ) * x ⟨(0 : Fin 17).val * 16 + i.val, by omega⟩ * x ⟨(0 : Fin 17).val * 16 + j.val, by omega⟩) +
        sumFin 16 (fun b => sumFin 16 (fun j => (H0 ⟨(0 : Fin 17).val * 16 + i.val, by omega⟩ ⟨(b.val + 1) * 16 + j.val, by omega⟩ : ℝ) * x ⟨(0 : Fin 17).val * 16 + i.val, by omega⟩ * x ⟨(b.val + 1) * 16 + j.val, by omega⟩)) := by
      intro i
      rw [sumFin_272_eq_17_16, sumFin_succ_zero]
    rw [sumFin_congr h0_split, sumFin_add]
    refine congrArg₂ (· + ·) ?_ ?_
    · apply sumFin_congr; intro i; apply sumFin_congr; intro j
      rw [hx0 i, hx0 j, h0fin i, h0fin j]
    · rw [sumFin_comm]
      apply sumFin_congr; intro b; apply sumFin_congr; intro i; apply sumFin_congr; intro j
      rw [hx0 i, hxS b j, h0fin i]
  have ha0_ab :
      sumFin 16 (fun a => sumFin 16 (fun i => sumFin 17 (fun b => sumFin 16 (fun j =>
        (H0 ⟨(a.val + 1) * 16 + i.val, by omega⟩ ⟨b.val * 16 + j.val, by omega⟩ : ℝ) *
        x ⟨(a.val + 1) * 16 + i.val, by omega⟩ * x ⟨b.val * 16 + j.val, by omega⟩)))) =
      sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j =>
        (H0 ⟨(a.val + 1) * 16 + i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * (δ a * u i) * u j))) +
      sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
        (H0 ⟨(a.val + 1) * 16 + i.val, by omega⟩ ⟨(b.val + 1) * 16 + j.val, by omega⟩ : ℝ) * (δ a * u i) * (δ b * u j))))) := by
    rw [sumFin_congr (fun a => sumFin_congr (fun i => sumFin_succ_zero 16 _))]
    rw [sumFin_congr (fun a => sumFin_add _ _), sumFin_add]
    refine congrArg₂ (· + ·) ?_ ?_
    · apply sumFin_congr; intro a; apply sumFin_congr; intro i; apply sumFin_congr; intro j
      rw [hxS a i, hx0 j, h0fin j]
    · apply sumFin_congr; intro a
      rw [sumFin_comm]
      apply sumFin_congr; intro b; apply sumFin_congr; intro i; apply sumFin_congr; intro j
      rw [hxS a i, hxS b j]
  rw [h00_0b, ha0_ab]
  -- Evaluate each of the 4 block sums explicitly!
  have hblk00 :
      sumFin 16 (fun i => sumFin 16 (fun j => (H0 ⟨i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * u i * u j)) =
      2 * (sumFin 16 (fun i => sumFin 16 (fun j => (base.getM0 i.val j.val : ℝ) * u i * u j)) - (base.m0Sh : ℝ) * normSqR u) -
      768 * quad16R sig20 u -
      (if useClip then ((dot16 k0Num32 k0Num32 - 226 : Int) : ℝ) * 32 * quad16R gam20 u else 0) -
      facets.foldl (fun acc (_, L) => acc + 2048 * quad16R L u) 0 := by
    have hentry : ∀ i j : Fin 16,
        (H0 ⟨i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) =
        2 * (base.getM0 i.val j.val : ℝ) -
        (if i.val == j.val then 2 * (base.m0Sh : ℝ) else 0) -
        768 * (sig20 i j : ℝ) -
        (if useClip then ((dot16 k0Num32 k0Num32 - 226 : Int) : ℝ) * 32 * (gam20 i j : ℝ) else 0) -
        ((facets.foldl (fun acc (_, L) => acc + L i j * 2048) 0 : Int) : ℝ) := by
      intro i j
      dsimp only [H0]; unfold certMatrixH35
      have hi_div : i.val / 16 = 0 := Nat.div_eq_of_lt i.isLt
      have hj_div : j.val / 16 = 0 := Nat.div_eq_of_lt j.isLt
      have hi_mod : i.val % 16 = i.val := Nat.mod_eq_of_lt i.isLt
      have hj_mod : j.val % 16 = j.val := Nat.mod_eq_of_lt j.isLt
      simp only [hi_div, hj_div, hi_mod, hj_mod, beq_self_eq_true, Bool.and_self, ↓reduceIte, Int.add_zero, Fin.eta]
      cases useClip <;> by_cases hij : (i.val == j.val) = true <;> simp [hij] <;> ring
    have hs : ∀ i j : Fin 16,
        (H0 ⟨i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * u i * u j =
        2 * (base.getM0 i.val j.val : ℝ) * u i * u j -
        (if i.val == j.val then 2 * (base.m0Sh : ℝ) else 0) * u i * u j -
        768 * (sig20 i j : ℝ) * u i * u j -
        (if useClip then ((dot16 k0Num32 k0Num32 - 226 : Int) : ℝ) * 32 * (gam20 i j : ℝ) else 0) * u i * u j -
        ((facets.foldl (fun acc (_, L) => acc + L i j * 2048) 0 : Int) : ℝ) * u i * u j :=
      fun i j => by rw [hentry i j]; ring
    rw [sumFin_congr (fun i => sumFin_congr (fun j => hs i j))]
    rw [sumFin_congr (fun i => sumFin_sub _ _), sumFin_sub]
    rw [sumFin_congr (fun i => sumFin_sub _ _), sumFin_sub]
    rw [sumFin_congr (fun i => sumFin_sub _ _), sumFin_sub]
    rw [sumFin_congr (fun i => sumFin_sub _ _), sumFin_sub]
    rw [hdiag_u (2 * (base.m0Sh : ℝ)), hfold_fac_m0]
    have hm0_2 : sumFin 16 (fun i => sumFin 16 (fun j => 2 * (base.getM0 i.val j.val : ℝ) * u i * u j)) =
        2 * sumFin 16 (fun i => sumFin 16 (fun j => (base.getM0 i.val j.val : ℝ) * u i * u j)) := by
      rw [← sumFin_mul_left]; apply sumFin_congr; intro i; rw [← sumFin_mul_left]; apply sumFin_congr; intro j; ring
    have hsig_768 : sumFin 16 (fun i => sumFin 16 (fun j => 768 * (sig20 i j : ℝ) * u i * u j)) =
        768 * quad16R sig20 u := by
      unfold quad16R; rw [← sumFin_mul_left]; apply sumFin_congr; intro i; rw [← sumFin_mul_left]; apply sumFin_congr; intro j; ring
    have hclip_00 :
        sumFin 16 (fun i => sumFin 16 (fun j =>
          (if useClip then ((dot16 k0Num32 k0Num32 - 226 : Int) : ℝ) * 32 * (gam20 i j : ℝ) else 0) * u i * u j)) =
        (if useClip then ((dot16 k0Num32 k0Num32 - 226 : Int) : ℝ) * 32 * quad16R gam20 u else 0) := by
      cases useClip
      · simp [sumFin_zero]
      · simp only [↓reduceIte]; unfold quad16R
        rw [← sumFin_mul_left]; apply sumFin_congr; intro i; rw [← sumFin_mul_left]; apply sumFin_congr; intro j; ring
    rw [hm0_2, hsig_768, hclip_00]; ring
  have hblk0b :
      sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
        (H0 ⟨i.val, by omega⟩ ⟨(b.val + 1) * 16 + j.val, by omega⟩ : ℝ) * u i * (δ b * u j)))) =
      sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (base.getG3 b.val i.val j.val : ℝ) * u i * (δ b * u j)))) -
      sumFin 16 (fun b => (base.gSh.getNat b.val : ℝ) * δ b * normSqR u) -
      (if useClip then sumFin 16 (fun b => ((k0Num32.getNat b.val * 1024 : Int) : ℝ) * δ b) * quad16R gam20 u else 0) := by
    have hentry : ∀ b i j : Fin 16,
        (H0 ⟨i.val, by omega⟩ ⟨(b.val + 1) * 16 + j.val, by omega⟩ : ℝ) =
        (base.getG3 b.val i.val j.val : ℝ) -
        (if i.val == j.val then (base.gSh.getNat b.val : ℝ) else 0) -
        (if useClip then ((k0Num32.getNat b.val * 1024 : Int) : ℝ) * (gam20 i j : ℝ) else 0) := by
      intro b i j
      dsimp only [H0]; unfold certMatrixH35
      have hi_div : i.val / 16 = 0 := Nat.div_eq_of_lt i.isLt
      have hb_div : ((b.val + 1) * 16 + j.val) / 16 = b.val + 1 := by omega
      have hi_mod : i.val % 16 = i.val := Nat.mod_eq_of_lt i.isLt
      have hj_mod : ((b.val + 1) * 16 + j.val) % 16 = j.val := by omega
      have hb_ne : ((b.val + 1) == 0) = false := beq_false_of_ne (by omega)
      simp only [hi_div, hb_div, hi_mod, hj_mod, beq_self_eq_true, hb_ne, Bool.and_false, ↓reduceIte,
        Nat.add_sub_cancel, Int.add_zero, Fin.eta]
      cases useClip <;> by_cases hij : (i.val == j.val) = true <;> simp [hij]
    have hs : ∀ b i j : Fin 16,
        (H0 ⟨i.val, by omega⟩ ⟨(b.val + 1) * 16 + j.val, by omega⟩ : ℝ) * u i * (δ b * u j) =
        (base.getG3 b.val i.val j.val : ℝ) * u i * (δ b * u j) -
        (if i.val == j.val then (base.gSh.getNat b.val : ℝ) else 0) * u i * (δ b * u j) -
        (if useClip then ((k0Num32.getNat b.val * 1024 : Int) : ℝ) * (gam20 i j : ℝ) else 0) * u i * (δ b * u j) :=
      fun b i j => by rw [hentry b i j]; ring
    rw [sumFin_congr (fun b => sumFin_congr (fun i => sumFin_congr (fun j => hs b i j)))]
    rw [sumFin_congr (fun b => sumFin_congr (fun i => sumFin_sub _ _))]
    rw [sumFin_congr (fun b => sumFin_sub _ _), sumFin_sub]
    rw [sumFin_congr (fun b => sumFin_congr (fun i => sumFin_sub _ _))]
    rw [sumFin_congr (fun b => sumFin_sub _ _), sumFin_sub]
    refine congrArg₂ (· - ·) (congrArg₂ (· - ·) rfl ?_) ?_
    · apply sumFin_congr; intro b
      have hdb : sumFin 16 (fun i => sumFin 16 (fun j =>
          (if i.val == j.val then (base.gSh.getNat b.val : ℝ) else 0) * u i * (δ b * u j))) =
          (base.gSh.getNat b.val : ℝ) * δ b * normSqR u := by
        rw [← hdiag_u ((base.gSh.getNat b.val : ℝ) * δ b)]
        apply sumFin_congr; intro i; apply sumFin_congr; intro j
        by_cases hij : (i.val == j.val) = true
        · simp [hij]; ring
        · simp [hij]
      exact hdb
    · cases useClip
      · simp [sumFin_zero]
      · simp only [↓reduceIte]
        rw [← sumFin_mul_right]
        apply sumFin_congr; intro b
        unfold quad16R
        rw [← sumFin_mul_left]
        apply sumFin_congr; intro i
        rw [← sumFin_mul_left]
        apply sumFin_congr; intro j; ring
  have hblka0 :
      sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j =>
        (H0 ⟨(a.val + 1) * 16 + i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * (δ a * u i) * u j))) =
      sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
        (H0 ⟨i.val, by omega⟩ ⟨(b.val + 1) * 16 + j.val, by omega⟩ : ℝ) * u i * (δ b * u j)))) := by
    apply sumFin_congr; intro a
    apply sumFin_congr; intro i
    apply sumFin_congr; intro j
    have heq : H0 ⟨(a.val + 1) * 16 + i.val, by omega⟩ ⟨j.val, by omega⟩ =
        H0 ⟨i.val, by omega⟩ ⟨(a.val + 1) * 16 + j.val, by omega⟩ := by
      dsimp only [H0]; unfold certMatrixH35
      have ha_div : ((a.val + 1) * 16 + i.val) / 16 = a.val + 1 := by omega
      have ha_div2 : ((a.val + 1) * 16 + j.val) / 16 = a.val + 1 := by omega
      have hi_div : i.val / 16 = 0 := Nat.div_eq_of_lt i.isLt
      have hj_div : j.val / 16 = 0 := Nat.div_eq_of_lt j.isLt
      have hi_mod : ((a.val + 1) * 16 + i.val) % 16 = i.val := by omega
      have hj_mod : ((a.val + 1) * 16 + j.val) % 16 = j.val := by omega
      have hi_mod0 : i.val % 16 = i.val := Nat.mod_eq_of_lt i.isLt
      have hj_mod0 : j.val % 16 = j.val := Nat.mod_eq_of_lt j.isLt
      have ha_ne : ((a.val + 1) == 0) = false := beq_false_of_ne (by omega)
      simp only [ha_div, ha_div2, hi_div, hj_div, hi_mod, hj_mod, hi_mod0, hj_mod0,
        ha_ne, beq_self_eq_true, Bool.and_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte,
        Nat.add_sub_cancel, Fin.eta]
    rw [heq]; ring
  have hblkab :
      sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
        (H0 ⟨(a.val + 1) * 16 + i.val, by omega⟩ ⟨(b.val + 1) * 16 + j.val, by omega⟩ : ℝ) * (δ a * u i) * (δ b * u j))))) =
      2 * (sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (base.getS4 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j))))) -
           sumFin 16 (fun a => sumFin 16 (fun b => (base.getQab a.val b.val : ℝ) * δ a * δ b * normSqR u))) +
      32768 * normSqR δ * quad16R sig20 u -
      (if useClip then 32768 * normSqR δ * quad16R gam20 u else 0) +
      facets.foldl (fun acc (w, L) => acc + 32768 * (dot16R w δ) ^ 2 * quad16R L u) 0 := by
    have hentry : ∀ a b i j : Fin 16,
        (H0 ⟨(a.val + 1) * 16 + i.val, by omega⟩ ⟨(b.val + 1) * 16 + j.val, by omega⟩ : ℝ) =
        2 * (base.getS4 a.val b.val i.val j.val : ℝ) -
        (if i.val == j.val then 2 * (base.getQab a.val b.val : ℝ) else 0) +
        (if a.val == b.val then 32768 * (sig20 i j : ℝ) else 0) -
        (if a.val == b.val then (if useClip then 32768 * (gam20 i j : ℝ) else 0) else 0) +
        ((facets.foldl (fun acc (w, L) => acc + (w.getNat a.val * w.getNat b.val * 32768) * L i j) 0 : Int) : ℝ) := by
      intro a b i j
      dsimp only [H0]; unfold certMatrixH35
      have ha_div : ((a.val + 1) * 16 + i.val) / 16 = a.val + 1 := by omega
      have hb_div : ((b.val + 1) * 16 + j.val) / 16 = b.val + 1 := by omega
      have hi_mod : ((a.val + 1) * 16 + i.val) % 16 = i.val := by omega
      have hj_mod : ((b.val + 1) * 16 + j.val) % 16 = j.val := by omega
      have ha_ne : ((a.val + 1) == 0) = false := beq_false_of_ne (by omega)
      have hb_ne : ((b.val + 1) == 0) = false := beq_false_of_ne (by omega)
      simp only [ha_div, hb_div, hi_mod, hj_mod, ha_ne, hb_ne, Bool.false_and,
        Nat.add_sub_cancel, Int.add_zero, Fin.eta]
      cases useClip <;> by_cases hab : (a.val == b.val) = true <;> by_cases hij : (i.val == j.val) = true <;>
        simp [hab, hij] <;> ring
    have hs : ∀ a b i j : Fin 16,
        (H0 ⟨(a.val + 1) * 16 + i.val, by omega⟩ ⟨(b.val + 1) * 16 + j.val, by omega⟩ : ℝ) * (δ a * u i) * (δ b * u j) =
        2 * (base.getS4 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j) -
        (if i.val == j.val then 2 * (base.getQab a.val b.val : ℝ) else 0) * (δ a * u i) * (δ b * u j) +
        (if a.val == b.val then 32768 * (sig20 i j : ℝ) else 0) * (δ a * u i) * (δ b * u j) -
        (if a.val == b.val then (if useClip then 32768 * (gam20 i j : ℝ) else 0) else 0) * (δ a * u i) * (δ b * u j) +
        ((facets.foldl (fun acc (w, L) => acc + (w.getNat a.val * w.getNat b.val * 32768) * L i j) 0 : Int) : ℝ) * (δ a * u i) * (δ b * u j) :=
      fun a b i j => by rw [hentry a b i j]; ring
    rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_congr (fun i => sumFin_congr (fun j => hs a b i j))))]
    rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_congr (fun i => sumFin_add _ _)))]
    rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_add _ _))]
    rw [sumFin_congr (fun a => sumFin_add _ _), sumFin_add, hfold_fac_s4]
    apply real_add_congr_left
    rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_congr (fun i => sumFin_sub _ _)))]
    rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_sub _ _))]
    rw [sumFin_congr (fun a => sumFin_sub _ _), sumFin_sub]
    rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_congr (fun i => sumFin_add _ _)))]
    rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_add _ _))]
    rw [sumFin_congr (fun a => sumFin_add _ _), sumFin_add]
    rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_congr (fun i => sumFin_sub _ _)))]
    rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_sub _ _))]
    rw [sumFin_congr (fun a => sumFin_sub _ _), sumFin_sub]
    have hs4_2 :
        sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
          2 * (base.getS4 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j))))) =
        2 * sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
          (base.getS4 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j))))) := by
      rw [← sumFin_mul_left]; apply sumFin_congr; intro a
      rw [← sumFin_mul_left]; apply sumFin_congr; intro b
      rw [← sumFin_mul_left]; apply sumFin_congr; intro i
      rw [← sumFin_mul_left]; apply sumFin_congr; intro j; ring
    have hqab_2 :
        sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
          (if i.val == j.val then 2 * (base.getQab a.val b.val : ℝ) else 0) * (δ a * u i) * (δ b * u j))))) =
        2 * sumFin 16 (fun a => sumFin 16 (fun b => (base.getQab a.val b.val : ℝ) * δ a * δ b * normSqR u)) := by
      rw [← sumFin_mul_left]; apply sumFin_congr; intro a
      rw [← sumFin_mul_left]; apply sumFin_congr; intro b
      have h1 := hdiag_u (2 * (base.getQab a.val b.val : ℝ) * δ a * δ b)
      have heq : sumFin 16 (fun i => sumFin 16 (fun j =>
          (if i.val == j.val then 2 * (base.getQab a.val b.val : ℝ) else 0) * (δ a * u i) * (δ b * u j))) =
          sumFin 16 (fun i => sumFin 16 (fun j =>
            (if i.val == j.val then 2 * (base.getQab a.val b.val : ℝ) * δ a * δ b else 0) * u i * u j)) := by
        apply sumFin_congr; intro i; apply sumFin_congr; intro j
        by_cases hij : (i.val == j.val) = true
        · simp [hij]; ring
        · simp [hij]
      rw [heq, h1]; ring
    have hdiag_blk : ∀ (M : Fin 16 → Fin 16 → Int),
        sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
          (if a.val == b.val then 32768 * (M i j : ℝ) else 0) * (δ a * u i) * (δ b * u j))))) =
        32768 * normSqR δ * quad16R M u := by
      intro M
      rw [normSqR_eq_sumFin16, mul_assoc (32768 : ℝ), ← sumFin_mul_right, ← sumFin_mul_left]
      apply sumFin_congr; intro a
      have hb_single :
          sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
            (if a.val == b.val then 32768 * (M i j : ℝ) else 0) * (δ a * u i) * (δ b * u j)))) =
          sumFin 16 (fun b => if b = a then 32768 * (δ a * δ a * quad16R M u) else 0) := by
        apply sumFin_congr; intro b
        by_cases hab : b = a
        · subst hab; simp only [beq_self_eq_true, ↓reduceIte]
          unfold quad16R
          rw [← mul_assoc, ← sumFin_mul_left]; apply sumFin_congr; intro i
          rw [← sumFin_mul_left]; apply sumFin_congr; intro j; ring
        · have hne : (a.val == b.val) = false := beq_false_of_ne (fun h => hab (Fin.ext h.symm))
          simp [hne, hab, sumFin_zero]
      rw [hb_single, sumFin_single]
    have hgam_ab :
        sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j =>
          (if a.val == b.val then (if useClip then 32768 * (gam20 i j : ℝ) else 0) else 0) * (δ a * u i) * (δ b * u j))))) =
        (if useClip then 32768 * normSqR δ * quad16R gam20 u else 0) := by
      cases useClip
      · simp [sumFin_zero]
      · simp only [↓reduceIte]; exact hdiag_blk gam20
    rw [hs4_2, hqab_2, hdiag_blk sig20, hgam_ab]; ring
  rw [hblka0, hblk00, hblk0b, hblkab]
  cases useClip
  · simp only [Bool.false_eq_true, ↓reduceIte]; linarith [hfold_fac_comb]
  · simp only [↓reduceIte]
    have hc := congrArg (fun z => z * quad16R gam20 u) hclip_id
    linarith [hfold_fac_comb, hc]

private theorem checkOrbitCertFWHT_pos_quad
    {cert : OrbitCert} (hchk : checkOrbitCertFWHT cert = true)
    (δ u : Fin 16 → ℝ)
    (hy_nz : ∃ i0 : Fin 272, lift272 u δ i0 / (diagScale272 i0 : ℝ) ≠ 0) :
    ∃ (base : BaseBlocks34) (ASig AGam : Fin 16 → Fin 16 → Int)
      (facets : List (Vec16I × (Fin 16 → Fin 16 → Int))) (N : Fin 272 → Fin 272 → Int) (q35 : ℝ),
      assembleBaseBlocks34FWHT cert.k0Num32 = some base ∧
      (∀ f ∈ facets, isInBW16 f.1 = true ∧ dot16 f.1 f.1 = 8) ∧
      IsSkewPTInt N ∧
      q35 = quad272R
        (certMatrixH35 base cert.k0Num32 cert.useClip (ataEntry ASig)
          (if cert.useClip then ataEntry AGam else fun _ _ => 0)
          (facets.map (fun (w, A) => (w, ataEntry A))) N)
        (lift272 u δ) ∧
      0 < q35 := by
  have ⟨base, ASig, AGam, facets, N, R, hrest⟩ := checkOrbitCertFWHT_spec hchk
  let sig20 := ataEntry ASig
  let gam20 := if cert.useClip then ataEntry AGam else fun _ _ => 0
  let fac20 := facets.map (fun (w, A) => (w, ataEntry A))
  let H35 := certMatrixH35 base cert.k0Num32 cert.useClip sig20 gam20 fac20 N
  let H_sc (p q : Fin 272) : Int := diagScale272 p * diagScale272 q * H35 p q
  let y : Fin 272 → ℝ := fun p => lift272 u δ p / (diagScale272 p : ℝ)
  have hscale_eq : quad272R H_sc y = quad272R H35 (lift272 u δ) := by
    unfold quad272R
    apply sumFin_congr; intro p
    apply sumFin_congr; intro q
    have hdp : (diagScale272 p : ℝ) ≠ 0 := by unfold diagScale272; split <;> norm_num
    have hdq : (diagScale272 q : ℝ) ≠ 0 := by unfold diagScale272; split <;> norm_num
    dsimp only [H_sc, y]
    push_cast
    field_simp [hdp, hdq]
  have hq_ex : ∃ q35 : ℝ, q35 = quad272R H35 (lift272 u δ) ∧ 0 < q35 :=
    exists_eq_and_pos_of_pos fun q35 hq35 => by
      have hq_sc : sumFin 272 (fun p => sumFin 272 (fun q => (H_sc p q : ℝ) * y p * y q)) = q35 := by
        change quad272R H_sc y = q35
        rw [hscale_eq, hq35]
      exact choleskyGershgorin_pos 272 H_sc R cert.bRBits
        hrest.2.2.2.2.2.1 hrest.2.2.1 hrest.2.2.2.2.2.2 y hy_nz q35 hq_sc
  rcases hq_ex with ⟨q35, hq35_eq, hq35_pos⟩
  exact ⟨base, ASig, AGam, facets, N, q35, hrest.1, hrest.2.2.2.1, hrest.2.2.2.2.1, hq35_eq, hq35_pos⟩

/-- Generalized `bhq`-parameterized form of `bw16_half2_orbit_cert_sound` (avoids Lean 4.36
    `Real.lt` whnf unfolding of `blochHessianQuad bw16R8Half` when composed in downstream proofs). -/
theorem bw16_half2_orbit_cert_sound_eq
    (henv : UniversalEnvelopesSound)
    (cert : OrbitCert)
    (hchk : checkOrbitCertFWHT cert = true)
    (δ u : Fin 16 → ℝ)
    (hV : InVoronoiL5 δ)
    (hδ : normSqR δ ≤ (3 : ℝ) / 128)
    (hclip : ((47 : ℝ) / 100) ^ 2 ≤ normSqR (fun i => (cert.k0Num32.get i : ℝ) / 32 + δ i))
    (hu : normSqR u > 0)
    (bhq : ℝ)
    (hbhq : blochHessianQuad bw16R8Half bw16R12Half (fun i => (cert.k0Num32.get i : ℝ) / 32 + δ i) u = bhq) :
    0 < bhq := by
  let x := lift272 u δ
  let y : Fin 272 → ℝ := fun p => x p / (diagScale272 p : ℝ)
  -- 1. `y ≠ 0` from `normSqR u > 0`
  have hy_nz : ∃ i0 : Fin 272, y i0 ≠ 0 := by
    by_contra hall
    have hu0 : ∀ i : Fin 16, u i = 0 := by
      intro i
      by_contra hui
      apply hall
      refine ⟨⟨i.val, by omega⟩, ?_⟩
      dsimp only [y, x]
      unfold lift272 diagScale272
      simp only [i.isLt, dite_true, ↓reduceIte, Int.cast_ofNat, ne_eq, div_eq_zero_iff, OfNat.ofNat_ne_zero, or_false]
      exact hui
    have hnorm0 : normSqR u = 0 := by
      have hz : ∀ i : Fin 16, u i * u i = 0 := fun i => by rw [hu0 i]; ring
      rw [normSqR_eq_sumFin16, sumFin_congr hz, sumFin_zero]
    linarith
  -- 2. Strict positivity of unscaled `quad272R H35 x` (isolating `List.finRange 272`)
  have ⟨base, ASig, AGam, facets, N, q35, hbase_eq, hfacets_ok, hN_skew, hq35_eq, hq35_pos⟩ :=
    checkOrbitCertFWHT_pos_quad hchk δ u hy_nz
  have ⟨hr8_div4, hr12_div4, hm0Sh, hgSh, hqab, hm0, hg3, hs4⟩ := assembleBaseBlocks34FWHT_spec hbase_eq
  let sig20 := ataEntry ASig
  let gam20 := if cert.useClip then ataEntry AGam else fun _ _ => 0
  let fac20 := facets.map (fun (w, A) => (w, ataEntry A))
  let H35 := certMatrixH35 base cert.k0Num32 cert.useClip sig20 gam20 fac20 N
  -- 3. Expand `quad272R H35 x` and show S-procedure ≤ 0, skew-PT = 0, base ≤ 2^35 * blochHessianQuad!
  have hdecomp := quad272R_certMatrixH35_decomp base cert.k0Num32 cert.useClip sig20 gam20 fac20 N u δ
  have hN_zero : quad272R N x = 0 := quad272R_skewPT_zero hN_skew u δ
  have hsig_le : 32768 * (normSqR δ - (3 : ℝ) / 128) * quad16R sig20 u ≤ 0 :=
    mul_nonpos_of_nonpos_of_nonneg (by linarith) (quad16R_ata_nonneg ASig u)
  have hclip_le :
      (if cert.useClip then
        -32768 * (normSqR (fun i => (cert.k0Num32.get i : ℝ) / 32 + δ i) - (113 : ℝ) / 512) * quad16R gam20 u
      else 0) ≤ 0 := by
    cases huc : cert.useClip
    · simp
    · simp only [↓reduceIte, gam20, huc]
      have hge : 0 ≤ normSqR (fun i => (cert.k0Num32.get i : ℝ) / 32 + δ i) - (113 : ℝ) / 512 := by
        linarith [clip_sq_dyadic_le]
      exact mul_nonpos_of_nonpos_of_nonneg (by linarith) (quad16R_ata_nonneg AGam u)
  have hfac_le :
      fac20.foldl (fun acc (w, L) => acc + 32768 * ((dot16R w δ) ^ 2 - (1 : ℝ) / 16) * quad16R L u) 0 ≤ 0 := by
    have hrec : ∀ (l : List (Vec16I × (Fin 16 → Fin 16 → Int))),
        (∀ f ∈ l, isInBW16 f.1 = true ∧ dot16 f.1 f.1 = 8) →
        (l.map (fun (w, A) => (w, ataEntry A))).foldl
          (fun acc (w, L) => acc + 32768 * ((dot16R w δ) ^ 2 - (1 : ℝ) / 16) * quad16R L u) 0 ≤ 0 := by
      intro l hl
      induction l with
      | nil => simp
      | cons hd tl ih =>
        rcases hd with ⟨w, A⟩
        simp only [List.map_cons, List.foldl_cons, zero_add]
        rw [foldl_add_shift]
        have hhd := hl (w, A) (List.mem_cons_self ..)
        have hbw : InBW16 w := isInBW16_sound w hhd.1
        have hdot := inVoronoiL5_abs_dot_le hV hbw
        rw [hhd.2] at hdot
        have habs : |dot16R w δ| ≤ (1 : ℝ) / 4 := by linarith
        have hsq : (dot16R w δ) ^ 2 ≤ (1 : ℝ) / 16 := by
          nlinarith [sq_abs (dot16R w δ), abs_nonneg (dot16R w δ)]
        have hterm : 32768 * ((dot16R w δ) ^ 2 - (1 : ℝ) / 16) * quad16R (ataEntry A) u ≤ 0 :=
          mul_nonpos_of_nonpos_of_nonneg (by linarith) (quad16R_ata_nonneg A u)
        have htl := ih (fun f hf => hl f (List.mem_cons_of_mem _ hf))
        linarith
    exact hrec facets hfacets_ok
  -- 5. Shell envelope lower bounds for `bw16R8Half` & `bw16R12Half`
  have hsh := bw16_half2_canonical_shells_exact
  have hr8_vecs : ∀ v ∈ bw16R8Half, (dot16 v cert.k0Num32) % 4 = 0 ∧ |dot16R v δ| ≤ (1 : ℝ) / 4 := by
    intro v hv
    have hmem := hsh.1.2.2.1 v hv
    have hdot := inVoronoiL5_abs_dot_le hV hmem.1
    rw [hmem.2] at hdot
    exact ⟨hr8_div4 v hv, by linarith⟩
  have hr12_vecs : ∀ v ∈ bw16R12Half, (dot16 v cert.k0Num32) % 4 = 0 ∧ |dot16R v δ| ≤ (3 : ℝ) / 8 := by
    intro v hv
    have hmem := hsh.2.2.2.1 v hv
    have hdot := inVoronoiL5_abs_dot_le hV hmem.1
    rw [hmem.2] at hdot
    exact ⟨hr12_div4 v hv, by linarith⟩
  have hlb8 := shell_env_lower_bound bw16R8Half cert.k0Num32 cvv8LoNum cI8HiNum cvv8Exact cI8Exact
    ((1 : ℝ) / 4) envR8Min envR8Max δ u
    (by unfold cvv8LoNum; norm_num) cvv8Lo_le_exact
    (by unfold cI8HiNum; norm_num) cI8Exact_le_hi
    henv.1 hr8_vecs
  have hlb12 := shell_env_lower_bound bw16R12Half cert.k0Num32 cvv12LoNum cI12HiNum cvv12Exact cI12Exact
    ((3 : ℝ) / 8) envR12Min envR12Max δ u
    (by unfold cvv12LoNum; norm_num) cvv12Lo_le_exact
    (by unfold cI12HiNum; norm_num) cI12Exact_le_hi
    henv.2 hr12_vecs
  have hbase_le :
      (sumFin 16 (fun i => sumFin 16 (fun j => (base.getM0 i.val j.val : ℝ) * u i * u j)) +
       sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (base.getG3 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) +
       sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (base.getS4 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j)))))) -
      ((base.m0Sh : ℝ) * normSqR u +
       sumFin 16 (fun a => (base.gSh.getNat a.val : ℝ) * δ a * normSqR u) +
       sumFin 16 (fun a => sumFin 16 (fun b => (base.getQab a.val b.val : ℝ) * δ a * δ b * normSqR u))) ≤
      ((D_C : ℝ) * (D_ENV : ℝ)) * blochHessianQuad bw16R8Half bw16R12Half (fun i => (cert.k0Num32.get i : ℝ) / 32 + δ i) u := by
    have hm0_sum :
        sumFin 16 (fun i => sumFin 16 (fun j => (base.getM0 i.val j.val : ℝ) * u i * u j)) =
        sumFin 16 (fun i => sumFin 16 (fun j => (shellM0 bw16R8Half cvv8LoNum envR8Min cert.k0Num32 i.val j.val : ℝ) * u i * u j)) +
        sumFin 16 (fun i => sumFin 16 (fun j => (shellM0 bw16R12Half cvv12LoNum envR12Min cert.k0Num32 i.val j.val : ℝ) * u i * u j)) := by
      have hs : ∀ i j : Fin 16, (base.getM0 i.val j.val : ℝ) * u i * u j =
          (shellM0 bw16R8Half cvv8LoNum envR8Min cert.k0Num32 i.val j.val : ℝ) * u i * u j +
          (shellM0 bw16R12Half cvv12LoNum envR12Min cert.k0Num32 i.val j.val : ℝ) * u i * u j :=
        fun i j => by rw [hm0 i.val j.val i.isLt j.isLt]; push_cast; ring
      rw [sumFin_congr (fun i => sumFin_congr (fun j => hs i j)), sumFin_congr (fun i => sumFin_add _ _), sumFin_add]
    have hg3_sum :
        sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (base.getG3 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) =
        sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (shellG3 bw16R8Half cvv8LoNum envR8Min cert.k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) +
        sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (shellG3 bw16R12Half cvv12LoNum envR12Min cert.k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) := by
      have hs : ∀ a i j : Fin 16, (base.getG3 a.val i.val j.val : ℝ) * u i * (δ a * u j) =
          (shellG3 bw16R8Half cvv8LoNum envR8Min cert.k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j) +
          (shellG3 bw16R12Half cvv12LoNum envR12Min cert.k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j) :=
        fun a i j => by rw [hg3 a.val i.val j.val a.isLt i.isLt j.isLt]; push_cast; ring
      rw [sumFin_congr (fun a => sumFin_congr (fun i => sumFin_congr (fun j => hs a i j))),
          sumFin_congr (fun a => sumFin_congr (fun i => sumFin_add _ _)), sumFin_congr (fun a => sumFin_add _ _), sumFin_add]
    have hs4_sum :
        sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (base.getS4 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j))))) =
        sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (shellS4 bw16R8Half cvv8LoNum envR8Min cert.k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j))))) +
        sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (shellS4 bw16R12Half cvv12LoNum envR12Min cert.k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j))))) := by
      have hs : ∀ a b i j : Fin 16, (base.getS4 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j) =
          (shellS4 bw16R8Half cvv8LoNum envR8Min cert.k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j) +
          (shellS4 bw16R12Half cvv12LoNum envR12Min cert.k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j) :=
        fun a b i j => by rw [hs4 a.val b.val i.val j.val a.isLt b.isLt i.isLt j.isLt]; push_cast; ring
      rw [sumFin_congr (fun a => sumFin_congr (fun b => sumFin_congr (fun i => sumFin_congr (fun j => hs a b i j)))), sumFin4_add]
    have hgsh_sum :
        sumFin 16 (fun a => (base.gSh.getNat a.val : ℝ) * δ a * normSqR u) =
        sumFin 16 (fun a => (shellGSh bw16R8Half cI8HiNum envR8Max cert.k0Num32 a.val : ℝ) * δ a * normSqR u) +
        sumFin 16 (fun a => (shellGSh bw16R12Half cI12HiNum envR12Max cert.k0Num32 a.val : ℝ) * δ a * normSqR u) := by
      have hs : ∀ a : Fin 16, (base.gSh.getNat a.val : ℝ) * δ a * normSqR u =
          (shellGSh bw16R8Half cI8HiNum envR8Max cert.k0Num32 a.val : ℝ) * δ a * normSqR u +
          (shellGSh bw16R12Half cI12HiNum envR12Max cert.k0Num32 a.val : ℝ) * δ a * normSqR u :=
        fun a => by rw [hgSh a.val a.isLt]; push_cast; ring
      rw [sumFin_congr hs, sumFin_add]
    have hqab_sum :
        sumFin 16 (fun a => sumFin 16 (fun b => (base.getQab a.val b.val : ℝ) * δ a * δ b * normSqR u)) =
        sumFin 16 (fun a => sumFin 16 (fun b => (shellQab bw16R8Half cI8HiNum envR8Max cert.k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u)) +
        sumFin 16 (fun a => sumFin 16 (fun b => (shellQab bw16R12Half cI12HiNum envR12Max cert.k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u)) := by
      have hs : ∀ a b : Fin 16, (base.getQab a.val b.val : ℝ) * δ a * δ b * normSqR u =
          (shellQab bw16R8Half cI8HiNum envR8Max cert.k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u +
          (shellQab bw16R12Half cI12HiNum envR12Max cert.k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u :=
        fun a b => by rw [hqab a.val b.val a.isLt b.isLt]; push_cast; ring
      rw [sumFin_congr (fun a => sumFin_congr (fun b => hs a b)), sumFin_congr (fun a => sumFin_add _ _), sumFin_add]
    have hm0sh_sum : (base.m0Sh : ℝ) =
        (shellM0Sh bw16R8Half cI8HiNum envR8Max cert.k0Num32 : ℝ) +
        (shellM0Sh bw16R12Half cI12HiNum envR12Max cert.k0Num32 : ℝ) := by
      rw [hm0Sh]; push_cast; ring
    unfold blochHessianQuad
    rw [hm0_sum, hg3_sum, hs4_sum, hm0sh_sum, hgsh_sum, hqab_sum]
    have hsum_le := add_le_add hlb8 hlb12
    have hmul_dist : ((D_C : ℝ) * (D_ENV : ℝ)) *
        (shellBlochQuad bw16R8Half cvv8Exact cI8Exact (fun i => (cert.k0Num32.get i : ℝ) / 32 + δ i) u +
         shellBlochQuad bw16R12Half cvv12Exact cI12Exact (fun i => (cert.k0Num32.get i : ℝ) / 32 + δ i) u) =
        ((D_C : ℝ) * (D_ENV : ℝ)) * shellBlochQuad bw16R8Half cvv8Exact cI8Exact (fun i => (cert.k0Num32.get i : ℝ) / 32 + δ i) u +
        ((D_C : ℝ) * (D_ENV : ℝ)) * shellBlochQuad bw16R12Half cvv12Exact cI12Exact (fun i => (cert.k0Num32.get i : ℝ) / 32 + δ i) u := by ring
    rw [hmul_dist]
    have hrearr :
        (sumFin 16 (fun i => sumFin 16 (fun j => (shellM0 bw16R8Half cvv8LoNum envR8Min cert.k0Num32 i.val j.val : ℝ) * u i * u j)) +
         sumFin 16 (fun i => sumFin 16 (fun j => (shellM0 bw16R12Half cvv12LoNum envR12Min cert.k0Num32 i.val j.val : ℝ) * u i * u j)) +
         (sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (shellG3 bw16R8Half cvv8LoNum envR8Min cert.k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) +
          sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (shellG3 bw16R12Half cvv12LoNum envR12Min cert.k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j))))) +
         (sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (shellS4 bw16R8Half cvv8LoNum envR8Min cert.k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j))))) +
          sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (shellS4 bw16R12Half cvv12LoNum envR12Min cert.k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j))))))) -
        (((shellM0Sh bw16R8Half cI8HiNum envR8Max cert.k0Num32 : ℝ) + (shellM0Sh bw16R12Half cI12HiNum envR12Max cert.k0Num32 : ℝ)) * normSqR u +
         (sumFin 16 (fun a => (shellGSh bw16R8Half cI8HiNum envR8Max cert.k0Num32 a.val : ℝ) * δ a * normSqR u) +
          sumFin 16 (fun a => (shellGSh bw16R12Half cI12HiNum envR12Max cert.k0Num32 a.val : ℝ) * δ a * normSqR u)) +
         (sumFin 16 (fun a => sumFin 16 (fun b => (shellQab bw16R8Half cI8HiNum envR8Max cert.k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u)) +
          sumFin 16 (fun a => sumFin 16 (fun b => (shellQab bw16R12Half cI12HiNum envR12Max cert.k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u)))) =
        ((sumFin 16 (fun i => sumFin 16 (fun j => (shellM0 bw16R8Half cvv8LoNum envR8Min cert.k0Num32 i.val j.val : ℝ) * u i * u j)) +
          sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (shellG3 bw16R8Half cvv8LoNum envR8Min cert.k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) +
          sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (shellS4 bw16R8Half cvv8LoNum envR8Min cert.k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j)))))) -
         ((shellM0Sh bw16R8Half cI8HiNum envR8Max cert.k0Num32 : ℝ) * normSqR u +
          sumFin 16 (fun a => (shellGSh bw16R8Half cI8HiNum envR8Max cert.k0Num32 a.val : ℝ) * δ a * normSqR u) +
          sumFin 16 (fun a => sumFin 16 (fun b => (shellQab bw16R8Half cI8HiNum envR8Max cert.k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u)))) +
        ((sumFin 16 (fun i => sumFin 16 (fun j => (shellM0 bw16R12Half cvv12LoNum envR12Min cert.k0Num32 i.val j.val : ℝ) * u i * u j)) +
          sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (shellG3 bw16R12Half cvv12LoNum envR12Min cert.k0Num32 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) +
          sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (shellS4 bw16R12Half cvv12LoNum envR12Min cert.k0Num32 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j)))))) -
         ((shellM0Sh bw16R12Half cI12HiNum envR12Max cert.k0Num32 : ℝ) * normSqR u +
          sumFin 16 (fun a => (shellGSh bw16R12Half cI12HiNum envR12Max cert.k0Num32 a.val : ℝ) * δ a * normSqR u) +
          sumFin 16 (fun a => sumFin 16 (fun b => (shellQab bw16R12Half cI12HiNum envR12Max cert.k0Num32 a.val b.val : ℝ) * δ a * δ b * normSqR u)))) := by ring
    rw [hrearr]
    exact hsum_le
  have hpos_final : 0 < (2 * ((D_C : ℝ) * (D_ENV : ℝ))) * bhq := by
    have h2base : 2 * ((sumFin 16 (fun i => sumFin 16 (fun j => (base.getM0 i.val j.val : ℝ) * u i * u j)) +
          sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (base.getG3 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) +
          sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (base.getS4 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j)))))) -
         ((base.m0Sh : ℝ) * normSqR u +
          sumFin 16 (fun a => (base.gSh.getNat a.val : ℝ) * δ a * normSqR u) +
          sumFin 16 (fun a => sumFin 16 (fun b => (base.getQab a.val b.val : ℝ) * δ a * δ b * normSqR u)))) ≤
        (2 * ((D_C : ℝ) * (D_ENV : ℝ))) * bhq := by
      have := mul_le_mul_of_nonneg_left hbase_le (by norm_num : (0 : ℝ) ≤ 2)
      rw [← mul_assoc, hbhq] at this
      exact this
    have h35_le : q35 ≤
        2 * ((sumFin 16 (fun i => sumFin 16 (fun j => (base.getM0 i.val j.val : ℝ) * u i * u j)) +
          sumFin 16 (fun a => sumFin 16 (fun i => sumFin 16 (fun j => (base.getG3 a.val i.val j.val : ℝ) * u i * (δ a * u j)))) +
          sumFin 16 (fun a => sumFin 16 (fun b => sumFin 16 (fun i => sumFin 16 (fun j => (base.getS4 a.val b.val i.val j.val : ℝ) * (δ a * u i) * (δ b * u j)))))) -
         ((base.m0Sh : ℝ) * normSqR u +
          sumFin 16 (fun a => (base.gSh.getNat a.val : ℝ) * δ a * normSqR u) +
          sumFin 16 (fun a => sumFin 16 (fun b => (base.getQab a.val b.val : ℝ) * δ a * δ b * normSqR u)))) := by
      have hq35_eq' : q35 = quad272R H35 x := hq35_eq
      rw [hq35_eq', hdecomp, hN_zero, add_zero]
      exact real_add4_le hsig_le hclip_le hfac_le
    exact lt_of_lt_of_le hq35_pos (h35_le.trans h2base)
  have hsc_pos : (0 : ℝ) < 2 * ((D_C : ℝ) * (D_ENV : ℝ)) := by unfold D_C D_ENV; norm_num
  exact real_pos_of_mul_pos hsc_pos hpos_final

/-- **Theorem H2-3 (Single-Orbit End-to-End Algebraic Soundness Bridge — ZERO Unbound Hypotheses):**
    Bit-exact signature matching frozen `BW16Half2Spec.lean`! -/
theorem bw16_half2_orbit_cert_sound
    (henv : UniversalEnvelopesSound)
    (cert : OrbitCert)
    (hchk : checkOrbitCertFWHT cert = true) :
    ∀ (δ u : Fin 16 → ℝ),
      InVoronoiL5 δ →
      normSqR δ ≤ (3 : ℝ) / 128 →
      ((47 : ℝ) / 100) ^ 2 ≤ normSqR (fun i => (cert.k0Num32.get i : ℝ) / 32 + δ i) →
      normSqR u > 0 →
      0 < blochHessianQuad bw16R8Half bw16R12Half (fun i => (cert.k0Num32.get i : ℝ) / 32 + δ i) u := by
  intro δ u hV hδ hclip hu
  generalize hbhq : blochHessianQuad bw16R8Half bw16R12Half (fun i => (cert.k0Num32.get i : ℝ) / 32 + δ i) u = bhq
  exact bw16_half2_orbit_cert_sound_eq henv cert hchk δ u hV hδ hclip hu bhq hbhq

end BW16Half2
