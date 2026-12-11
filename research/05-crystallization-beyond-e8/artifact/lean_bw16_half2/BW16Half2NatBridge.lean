/-
  BW16Half2NatBridge.lean
  =======================
  Pure-`Init` (ZERO Mathlib imports, ZERO `sorry`, ZERO custom axioms) soundness bridge
  foundations (Stages 0 & 1):
    - Stage 0: `Bool.casesOn` arithmetic, sorting, phase index, and `comb64With128`/`evalComb128`
    - Stage 1a: General base-`B` polynomials & zero-carry Kronecker extraction (`kron_chain_extract`)
    - Stage 1b: 8-bit-lane FWHT (`P2Rel`/`Vec8Rel`/`Mat64Rel`) & exact `dot8Scalar = dotKronCancel`
-/
import BW16Half2CertKernelNat

namespace BW16Half2

/-! ### Stage 0: `Bool.casesOn` Arithmetic, Sorting, Phase, and `comb64With128` Equivalences -/

theorem nat_ble_iff (a b : Nat) : Nat.ble a b = true ↔ a ≤ b := by
  simp

theorem nat_beq_iff (a b : Nat) : Nat.beq a b = true ↔ a = b := by
  simp

theorem nat_blt_iff (a b : Nat) : Nat.blt a b = true ↔ a < b := by
  unfold Nat.blt
  rw [Nat.ble_eq]
  omega

theorem sort2Nat_eq (a b : Nat) : sort2Nat a b = sort2 a b := by
  unfold sort2Nat sort2
  by_cases h : a ≤ b
  · have hb : Nat.ble a b = true := (nat_ble_iff a b).mpr h
    simp [hb, h]
  · have hb : Nat.ble a b = false := by
      cases h' : Nat.ble a b with | false => rfl | true => exact absurd ((nat_ble_iff a b).mp h') h
    simp [hb, h]

theorem sort3ABLeNat_eq (a b c : Nat) (hab : a ≤ b) : sort3ABLeNat a b c = sort3 a b c := by
  unfold sort3ABLeNat sort3 sort2
  by_cases hbc : b ≤ c
  · have hb1 : Nat.ble b c = true := (nat_ble_iff b c).mpr hbc
    simp [hab, hbc, hb1]
  · have hb1 : Nat.ble b c = false := by
      cases h' : Nat.ble b c with | false => rfl | true => exact absurd ((nat_ble_iff b c).mp h') hbc
    by_cases hac : a ≤ c
    · have hb2 : Nat.ble a c = true := (nat_ble_iff a c).mpr hac
      simp [hab, hbc, hac, hb1, hb2]
    · have hb2 : Nat.ble a c = false := by
        cases h' : Nat.ble a c with | false => rfl | true => exact absurd ((nat_ble_iff a c).mp h') hac
      simp [hab, hbc, hac, hb1, hb2]

theorem sort3Nat_eq (a b c : Nat) : sort3Nat a b c = sort3 a b c := by
  unfold sort3Nat
  rw [sort2Nat_eq]
  unfold sort2
  by_cases hab : a ≤ b
  · simp [hab, sort3ABLeNat_eq a b c hab]
  · have hba : b ≤ a := by omega
    simp only [hab, decide_false, Bool.false_eq_true, ↓reduceIte]
    rw [sort3ABLeNat_eq b a c hba]
    unfold sort3 sort2
    simp [hab, hba]

theorem evalMat64B_eq (m : Vec8 (Vec8 P2)) (mask8 : Nat) :
    evalMat64B m mask8 = evalMat64R8 m mask8 := by
  unfold evalMat64B evalMat64R8
  dsimp only
  cases h : Nat.beq ((mask8 / 128) % 2) 1 with
  | true =>
    have h' : ((mask8 / 128) % 2 == 1) = true := h
    simp only [h', ↓reduceIte]
  | false =>
    have h' : ((mask8 / 128) % 2 == 1) = false := h
    simp only [h', Bool.false_eq_true, ↓reduceIte]

theorem evalMat128B_eq (lo hi : Vec8 (Vec8 P2)) (mask8 : Nat) :
    evalMat128B lo hi mask8 = evalMat128R12 lo hi mask8 := by
  unfold evalMat128B evalMat128R12
  dsimp only
  cases h1 : Nat.beq ((mask8 / 128) % 2) 1 with
  | true =>
    have h1' : ((mask8 / 128) % 2 == 1) = true := h1
    simp only [h1', ↓reduceIte]
    cases h2 : Nat.beq ((127 - mask8 % 128) / 64) 0 with
    | true =>
      have h2' : ((127 - mask8 % 128) / 64 == 0) = true := h2
      simp only [h2', ↓reduceIte]
    | false =>
      have h2' : ((127 - mask8 % 128) / 64 == 0) = false := h2
      simp only [h2', Bool.false_eq_true, ↓reduceIte]
  | false =>
    have h1' : ((mask8 / 128) % 2 == 1) = false := h1
    simp only [h1', Bool.false_eq_true, ↓reduceIte]
    cases h2 : Nat.beq (mask8 % 128 / 64) 0 with
    | true =>
      have h2' : (mask8 % 128 / 64 == 0) = true := h2
      simp only [h2', ↓reduceIte]
    | false =>
      have h2' : (mask8 % 128 / 64 == 0) = false := h2
      simp only [h2', Bool.false_eq_true, ↓reduceIte]

theorem combRowPair_get_0 (addFn : P2 → P2 → P2) (h8r rEven rOdd : Vec8 P2) (c : Nat) (hc : c < 8) :
    (combRowPair addFn h8r rEven rOdd).1.get c = addFn (h8r.get (c / 2)) (rEven.get c) := by
  match c with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 => rfl
  | _ + 8 => omega

theorem combRowPair_get_1 (addFn : P2 → P2 → P2) (h8r rEven rOdd : Vec8 P2) (c : Nat) (hc : c < 8) :
    (combRowPair addFn h8r rEven rOdd).2.get c = addFn (h8r.get (4 + c / 2)) (rOdd.get c) := by
  match c with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 => rfl
  | _ + 8 => omega

theorem comb64With128_get_lo (addFn : P2 → P2 → P2) (h8 h12Lo h12Hi : Vec8 (Vec8 P2))
    (idx : Nat) (hidx : idx < 64) :
    ((comb64With128 addFn h8 h12Lo h12Hi).1.get (idx / 8)).get (idx % 8) =
    addFn ((h8.get ((idx / 2) / 8)).get ((idx / 2) % 8)) ((h12Lo.get (idx / 8)).get (idx % 8)) := by
  have hc : idx % 8 < 8 := Nat.mod_lt _ (by omega)
  have hr : idx / 8 < 8 := by omega
  have hm6r : (idx / 2) / 8 = (idx / 8) / 2 := by omega
  have hm6c : (idx / 2) % 8 = 4 * ((idx / 8) % 2) + (idx % 8) / 2 := by omega
  rw [hm6r, hm6c]
  generalize hr_eq : idx / 8 = r at hr ⊢
  generalize hc_eq : idx % 8 = c at hc ⊢
  match r with
  | 0 => rw [show 4 * (0 % 2) = 0 from rfl, Nat.zero_add]; exact combRowPair_get_0 addFn h8.e0 h12Lo.e0 h12Lo.e1 c hc
  | 1 => exact combRowPair_get_1 addFn h8.e0 h12Lo.e0 h12Lo.e1 c hc
  | 2 => rw [show 4 * (2 % 2) = 0 from rfl, Nat.zero_add]; exact combRowPair_get_0 addFn h8.e1 h12Lo.e2 h12Lo.e3 c hc
  | 3 => exact combRowPair_get_1 addFn h8.e1 h12Lo.e2 h12Lo.e3 c hc
  | 4 => rw [show 4 * (4 % 2) = 0 from rfl, Nat.zero_add]; exact combRowPair_get_0 addFn h8.e2 h12Lo.e4 h12Lo.e5 c hc
  | 5 => exact combRowPair_get_1 addFn h8.e2 h12Lo.e4 h12Lo.e5 c hc
  | 6 => rw [show 4 * (6 % 2) = 0 from rfl, Nat.zero_add]; exact combRowPair_get_0 addFn h8.e3 h12Lo.e6 h12Lo.e7 c hc
  | 7 => exact combRowPair_get_1 addFn h8.e3 h12Lo.e6 h12Lo.e7 c hc
  | _ + 8 => omega

theorem comb64With128_get_hi (addFn : P2 → P2 → P2) (h8 h12Lo h12Hi : Vec8 (Vec8 P2))
    (idx : Nat) (hlo : 64 ≤ idx) (hhi : idx < 128) :
    ((comb64With128 addFn h8 h12Lo h12Hi).2.get ((idx - 64) / 8)).get (idx % 8) =
    addFn ((h8.get ((idx / 2) / 8)).get ((idx / 2) % 8)) ((h12Hi.get ((idx - 64) / 8)).get (idx % 8)) := by
  have hc : idx % 8 < 8 := Nat.mod_lt _ (by omega)
  have hr : idx / 8 < 16 := by omega
  have hr8 : 8 ≤ idx / 8 := by omega
  have hm6r : (idx / 2) / 8 = (idx / 8) / 2 := by omega
  have hm6c : (idx / 2) % 8 = 4 * ((idx / 8) % 2) + (idx % 8) / 2 := by omega
  have hsub64 : (idx - 64) / 8 = idx / 8 - 8 := by omega
  rw [hsub64, hm6r, hm6c]
  generalize hr_eq : idx / 8 = r at hr hr8 ⊢
  generalize hc_eq : idx % 8 = c at hc ⊢
  match r with
  | 8  => rw [show 4 * (8 % 2) = 0 from rfl, Nat.zero_add]; exact combRowPair_get_0 addFn h8.e4 h12Hi.e0 h12Hi.e1 c hc
  | 9  => exact combRowPair_get_1 addFn h8.e4 h12Hi.e0 h12Hi.e1 c hc
  | 10 => rw [show 4 * (10 % 2) = 0 from rfl, Nat.zero_add]; exact combRowPair_get_0 addFn h8.e5 h12Hi.e2 h12Hi.e3 c hc
  | 11 => exact combRowPair_get_1 addFn h8.e5 h12Hi.e2 h12Hi.e3 c hc
  | 12 => rw [show 4 * (12 % 2) = 0 from rfl, Nat.zero_add]; exact combRowPair_get_0 addFn h8.e6 h12Hi.e4 h12Hi.e5 c hc
  | 13 => exact combRowPair_get_1 addFn h8.e6 h12Hi.e4 h12Hi.e5 c hc
  | 14 => rw [show 4 * (14 % 2) = 0 from rfl, Nat.zero_add]; exact combRowPair_get_0 addFn h8.e7 h12Hi.e6 h12Hi.e7 c hc
  | 15 => exact combRowPair_get_1 addFn h8.e7 h12Hi.e6 h12Hi.e7 c hc
  | 0|1|2|3|4|5|6|7 => omega
  | _ + 16 => omega

theorem evalComb128_eq (h8 h12Lo h12Hi : Vec8 (Vec8 P2)) (mask8 : Nat) :
    evalComb128
      (comb64With128 addP2 h8 h12Lo h12Hi).1 (comb64With128 addP2 h8 h12Lo h12Hi).2
      (comb64With128 subP2 h8 h12Lo h12Hi).1 (comb64With128 subP2 h8 h12Lo h12Hi).2
      mask8 =
    addP2 (evalMat64R8 h8 mask8) (evalMat128R12 h12Lo h12Hi mask8) := by
  unfold evalComb128 evalMat64R8 evalMat128R12
  dsimp only
  have hm7 : mask8 % 128 < 128 := Nat.mod_lt _ (by omega)
  have hm6_0 : (mask8 / 2) % 64 = (mask8 % 128) / 2 := by omega
  have hm6_1 : 63 - (mask8 / 2) % 64 = (127 - mask8 % 128) / 2 := by omega
  cases hbit : Nat.beq ((mask8 / 128) % 2) 1 with
  | true =>
    have hbeq : ((mask8 / 128) % 2 == 1) = true := hbit
    simp only [hbeq, ↓reduceIte]
    cases h64 : Nat.beq ((127 - mask8 % 128) / 64) 0 with
    | true =>
      have h64' : ((127 - mask8 % 128) / 64 == 0) = true := h64
      have hlt : 127 - mask8 % 128 < 64 := by have := (nat_beq_iff _ _).mp h64; omega
      simp only [h64', ↓reduceIte]
      rw [comb64With128_get_lo subP2 h8 h12Lo h12Hi (127 - mask8 % 128) hlt, ← hm6_1]; rfl
    | false =>
      have h64' : ((127 - mask8 % 128) / 64 == 0) = false := h64
      have hne : (127 - mask8 % 128) / 64 ≠ 0 := fun h0 => by
        have ht : Nat.beq ((127 - mask8 % 128) / 64) 0 = true := (nat_beq_iff _ _).mpr h0
        rw [h64] at ht; contradiction
      have hge : 64 ≤ 127 - mask8 % 128 := by omega
      simp only [h64', Bool.false_eq_true, ↓reduceIte]
      rw [comb64With128_get_hi subP2 h8 h12Lo h12Hi (127 - mask8 % 128) hge (by omega), ← hm6_1]; rfl
  | false =>
    have hbeq : ((mask8 / 128) % 2 == 1) = false := hbit
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
    cases h64 : Nat.beq ((mask8 % 128) / 64) 0 with
    | true =>
      have h64' : ((mask8 % 128) / 64 == 0) = true := h64
      have hlt : mask8 % 128 < 64 := by have := (nat_beq_iff _ _).mp h64; omega
      simp only [h64', ↓reduceIte]
      rw [comb64With128_get_lo addP2 h8 h12Lo h12Hi (mask8 % 128) hlt, ← hm6_0]
    | false =>
      have h64' : ((mask8 % 128) / 64 == 0) = false := h64
      have hne : (mask8 % 128) / 64 ≠ 0 := fun h0 => by
        have ht : Nat.beq ((mask8 % 128) / 64) 0 = true := (nat_beq_iff _ _).mpr h0
        rw [h64] at ht; contradiction
      have hge : 64 ≤ mask8 % 128 := by omega
      simp only [h64', Bool.false_eq_true, ↓reduceIte]
      rw [comb64With128_get_hi addP2 h8 h12Lo h12Hi (mask8 % 128) hge hm7, ← hm6_0]

theorem mod32Int_lt (x : Int) : mod32Int x < 32 := by
  unfold mod32Int; omega

theorem mod32Int_coe (x : Int) : (mod32Int x : Int) = ((x % 32) + 32) % 32 := by
  unfold mod32Int; omega

theorem negMod32_mod32Int (x : Int) : negMod32 (mod32Int x) = mod32Int (-x) := by
  unfold negMod32 mod32Int; omega

theorem phaseIdx8OfMod_eq (m : Nat) (x : Int) (hm : (m : Int) % 32 = ((x % 32) + 32) % 32) :
    phaseIdx8OfMod (m % 32) = phaseIdx8Nat x := by
  unfold phaseIdx8OfMod phaseIdx8Nat
  dsimp only
  have h1 : m % 32 = (((x % 32) + 32) % 32).toNat := by omega
  have h2 : Nat.beq (m % 32 % 4) 0 = ((((x % 32) + 32) % 32) % 4 == 0) := by
    by_cases h : m % 32 % 4 = 0
    · have h' : (((x % 32) + 32) % 32) % 4 = 0 := by omega
      rw [h, h']; rfl
    · have h' : (((x % 32) + 32) % 32) % 4 ≠ 0 := by omega
      have hb1 : Nat.beq (m % 32 % 4) 0 = false := by
        cases hc : Nat.beq (m % 32 % 4) 0 with
        | false => rfl
        | true => exact absurd ((nat_beq_iff _ _).mp hc) h
      have hb2 : ((((x % 32) + 32) % 32) % 4 == 0) = false := by
        cases hc : ((((x % 32) + 32) % 32) % 4 == 0) with
        | false => rfl
        | true => exact absurd (beq_iff_eq.mp hc) h'
      rw [hb1, hb2]
  rw [h2]
  cases hc : ((((x % 32) + 32) % 32) % 4 == 0) with
  | true =>
    simp only [↓reduceIte]
    congr 1
    rw [h1]
    omega
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]

theorem phaseIdx8OfMod_lt (m r : Nat) (hm : m < 32) (hr : phaseIdx8OfMod m = some r) : r < 8 := by
  unfold phaseIdx8OfMod at hr
  cases hc : Nat.beq (m % 4) 0 with
  | true =>
    rw [hc] at hr
    injection hr with hr'
    omega
  | false =>
    rw [hc] at hr
    contradiction

/-! ### Stage 1a: General Base-`B` Polynomials & Kronecker Extraction (8-Lane & `16 × 1` `Rᵀ R`) -/

/-- Exact `Nat` sum `∑_{k=0}^{n-1} f k`. -/
def sumNat (n : Nat) (f : Nat → Nat) : Nat :=
  match n with
  | 0 => 0
  | k + 1 => sumNat k f + f k

theorem sumNat_congr {n : Nat} {f g : Nat → Nat} (h : ∀ k, k < n → f k = g k) :
    sumNat n f = sumNat n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumNat]
    rw [ih (fun j hj => h j (by omega)), h k (by omega)]

theorem sumNat_add (n : Nat) (f g : Nat → Nat) :
    sumNat n (fun k => f k + g k) = sumNat n f + sumNat n g := by
  induction n with
  | zero => simp [sumNat]
  | succ k ih => simp only [sumNat, ih]; omega

theorem sumNat_mul_right (n : Nat) (f : Nat → Nat) (c : Nat) :
    sumNat n (fun k => f k * c) = sumNat n f * c := by
  induction n with
  | zero => simp [sumNat]
  | succ k ih => simp only [sumNat, ih, Nat.add_mul]

theorem sumNat_mul_left (n : Nat) (c : Nat) (f : Nat → Nat) :
    sumNat n (fun k => c * f k) = c * sumNat n f := by
  induction n with
  | zero => simp [sumNat]
  | succ k ih => simp only [sumNat, ih, Nat.mul_add]

theorem sumNat_le_sum {n : Nat} {f g : Nat → Nat} (h : ∀ k, k < n → f k ≤ g k) :
    sumNat n f ≤ sumNat n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ k ih =>
    simp only [sumNat]
    exact Nat.add_le_add (ih (fun j hj => h j (by omega))) (h k (by omega))

theorem sumNat_const (n c : Nat) : sumNat n (fun _ => c) = n * c := by
  induction n with
  | zero => simp [sumNat]
  | succ k ih => simp only [sumNat, ih, Nat.succ_mul]

theorem sumNat_split (m n : Nat) (f : Nat → Nat) :
    sumNat (m + n) f = sumNat m f + sumNat n (fun k => f (m + k)) := by
  induction n with
  | zero => simp [sumNat]
  | succ k ih =>
    rw [Nat.add_succ, sumNat, ih, sumNat]
    omega

theorem sumNat_succ_zero (n : Nat) (f : Nat → Nat) :
    sumNat (n + 1) f = f 0 + sumNat n (fun k => f (k + 1)) := by
  have h := sumNat_split 1 n f
  rw [Nat.add_comm 1 n] at h
  simp only [sumNat, Nat.zero_add] at h
  rw [sumNat, h]
  congr 1
  exact sumNat_congr (fun k _ => by rw [Nat.add_comm])

theorem sumNat_swap (m n : Nat) (f : Nat → Nat → Nat) :
    sumNat m (fun i => sumNat n (fun j => f i j)) =
    sumNat n (fun j => sumNat m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumNat]
    induction n with
    | zero => rfl
    | succ k ih => simp only [sumNat, ← ih]
  | succ k ih =>
    simp only [sumNat, ih, ← sumNat_add]

theorem sumNat_indicator (M m x : Nat) (hm : m < M) :
    sumNat M (fun v => if v == m then x else 0) = x := by
  induction M with
  | zero => omega
  | succ p ih =>
    simp only [sumNat]
    by_cases hmp : m = p
    · subst hmp
      have hz : sumNat m (fun v => if v == m then x else 0) = 0 := by
        have h := sumNat_congr (n := m) (f := fun v => if v == m then x else 0) (g := fun _ => 0)
          (fun v hv => by
            have hne : (v == m) = false := by
              cases hc : (v == m) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
            simp only [hne, Bool.false_eq_true, ↓reduceIte])
        rw [h, sumNat_const, Nat.mul_zero]
      rw [hz]
      simp only [beq_self_eq_true, ↓reduceIte, Nat.zero_add]
    · have hne : (p == m) = false := by
        cases hc : (p == m) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
      rw [ih (by omega)]
      simp only [hne, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]

theorem sumNat_indicator_left (M m x : Nat) (hm : m < M) :
    sumNat M (fun v => if m == v then x else 0) = x := by
  have h := sumNat_congr (n := M) (f := fun v => if m == v then x else 0)
    (g := fun v => if v == m then x else 0)
    (fun v _ => by
      by_cases hv : m = v
      · subst hv; simp only [beq_self_eq_true, ↓reduceIte]
      · have h1 : (m == v) = false := by
          cases hc : (m == v) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hv
        have h2 : (v == m) = false := by
          cases hc : (v == m) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc).symm hv
        simp only [h1, h2, Bool.false_eq_true, ↓reduceIte])
  rw [h]
  exact sumNat_indicator M m x hm

/-- Base-`B` degree `< L` polynomial evaluation `∑_{k=0}^{L-1} c k * B^k`. -/
def polyVal (B L : Nat) (c : Nat → Nat) : Nat :=
  sumNat L (fun k => c k * B ^ k)

theorem polyVal_lt {B L : Nat} {c : Nat → Nat} (_hB : 0 < B) (hc : ∀ k, k < L → c k < B) :
    polyVal B L c < B ^ L := by
  induction L with
  | zero => simp [polyVal, sumNat]
  | succ k ih =>
    unfold polyVal at ih ⊢
    simp only [sumNat]
    have h1 : sumNat k (fun j => c j * B ^ j) < B ^ k := ih (fun j hj => hc j (by omega))
    have h2 : c k + 1 ≤ B := hc k (by omega)
    have h3 : (c k + 1) * B ^ k ≤ B * B ^ k := Nat.mul_le_mul_right (B ^ k) h2
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm B (B ^ k), ← Nat.pow_succ] at h3
    have h4 : sumNat k (fun j => c j * B ^ j) + c k * B ^ k < c k * B ^ k + B ^ k := by
      rw [Nat.add_comm (c k * B ^ k) (B ^ k)]
      exact Nat.add_lt_add_right h1 (c k * B ^ k)
    exact Nat.lt_of_lt_of_le h4 h3

theorem polyVal_add (B L : Nat) (a b : Nat → Nat) :
    polyVal B L (fun k => a k + b k) = polyVal B L a + polyVal B L b := by
  unfold polyVal
  rw [← sumNat_add]
  exact sumNat_congr (fun k _ => Nat.add_mul (a k) (b k) (B ^ k))

/-- Exact convolution coefficient for degree `< L` base-`B` polynomials. -/
def convCoeff (L : Nat) (a b : Nat → Nat) (t : Nat) : Nat :=
  sumNat L (fun u => sumNat L (fun v => if u + v == t then a u * b v else 0))

theorem polyVal_mul_eq_conv (B L : Nat) (a b : Nat → Nat) :
    polyVal B L a * polyVal B L b = polyVal B (2 * L) (convCoeff L a b) := by
  unfold polyVal convCoeff
  have h1 : sumNat L (fun u => a u * B ^ u) * sumNat L (fun v => b v * B ^ v) =
      sumNat L (fun u => sumNat L (fun v => (a u * b v) * B ^ (u + v))) := by
    rw [← sumNat_mul_right]
    apply sumNat_congr; intro u _
    rw [← sumNat_mul_left]
    apply sumNat_congr; intro v _
    rw [Nat.pow_add]
    simp only [Nat.mul_assoc, Nat.mul_left_comm]
  rw [h1]
  have h2 : ∀ u v : Nat, u < L → v < L →
      (a u * b v) * B ^ (u + v) =
      sumNat (2 * L) (fun t => (if u + v == t then a u * b v else 0) * B ^ t) := by
    intro u v hu hv
    have hlt : u + v < 2 * L := by omega
    rw [← sumNat_indicator_left (2 * L) (u + v) ((a u * b v) * B ^ (u + v)) hlt]
    apply sumNat_congr; intro t _
    by_cases heq : u + v = t
    · subst heq; simp only [beq_self_eq_true, ↓reduceIte]
    · have hne : (u + v == t) = false := by
        cases hc : (u + v == t) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) heq
      simp only [hne, Bool.false_eq_true, ↓reduceIte, Nat.zero_mul]
  have h3 : sumNat L (fun u => sumNat L (fun v => (a u * b v) * B ^ (u + v))) =
      sumNat L (fun u => sumNat L (fun v => sumNat (2 * L) (fun t => (if u + v == t then a u * b v else 0) * B ^ t))) := by
    apply sumNat_congr; intro u hu
    apply sumNat_congr; intro v hv
    exact h2 u v hu hv
  rw [h3]
  have hswap1 :
      sumNat L (fun u => sumNat L (fun v => sumNat (2 * L) (fun t => (if u + v == t then a u * b v else 0) * B ^ t))) =
      sumNat L (fun u => sumNat (2 * L) (fun t => sumNat L (fun v => (if u + v == t then a u * b v else 0) * B ^ t))) := by
    apply sumNat_congr; intro u _
    exact sumNat_swap L (2 * L) _
  rw [hswap1, sumNat_swap L (2 * L)]
  apply sumNat_congr; intro t _
  rw [← sumNat_mul_right]
  apply sumNat_congr; intro u _
  rw [← sumNat_mul_right]

theorem convCoeff_top_zero (L : Nat) (a b : Nat → Nat) :
    convCoeff L a b (2 * L - 1) = 0 := by
  unfold convCoeff
  have hz : ∀ u < L, sumNat L (fun v => if u + v == 2 * L - 1 then a u * b v else 0) = 0 := by
    intro u hu
    have h := sumNat_congr (n := L) (f := fun v => if u + v == 2 * L - 1 then a u * b v else 0) (g := fun _ => 0)
      (fun v hv => by
        have hne : (u + v == 2 * L - 1) = false := by
          cases hc : (u + v == 2 * L - 1) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
        simp only [hne, Bool.false_eq_true, ↓reduceIte])
    rw [h, sumNat_const, Nat.mul_zero]
  have h := sumNat_congr (n := L) (g := fun _ => 0) hz
  rw [h, sumNat_const, Nat.mul_zero]

theorem convCoeff_mid (L : Nat) (a b : Nat → Nat) :
    convCoeff L a b (L - 1) = sumNat L (fun u => a u * b (L - 1 - u)) := by
  unfold convCoeff
  apply sumNat_congr; intro u hu
  have hlt : L - 1 - u < L := by omega
  have hmatch : ∀ v < L, (if u + v == L - 1 then a u * b v else 0) =
      (if v == L - 1 - u then a u * b (L - 1 - u) else 0) := by
    intro v _
    by_cases hv : v = L - 1 - u
    · subst hv
      have heq : u + (L - 1 - u) = L - 1 := by omega
      simp only [heq, beq_self_eq_true, ↓reduceIte]
    · have hne1 : (u + v == L - 1) = false := by
        cases hc : (u + v == L - 1) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
      have hne2 : (v == L - 1 - u) = false := by
        cases hc : (v == L - 1 - u) with | false => rfl | true => exact absurd (beq_iff_eq.mp hc) hv
      simp only [hne1, hne2, Bool.false_eq_true, ↓reduceIte]
  rw [sumNat_congr hmatch]
  exact sumNat_indicator L (L - 1 - u) (a u * b (L - 1 - u)) hlt

theorem convCoeff_le_count {L D : Nat} {a b : Nat → Nat}
    (ha : ∀ k, k < L → a k < D) (hb : ∀ k, k < L → b k < D) (t : Nat) :
    convCoeff L a b t ≤
      (if t < L then t + 1 else if t < 2 * L then 2 * L - 1 - t else 0) * (D * D) := by
  unfold convCoeff
  have hterm : ∀ u < L, sumNat L (fun v => if u + v == t then a u * b v else 0) ≤
      if u ≤ t ∧ t < u + L then D * D else 0 := by
    intro u hu
    by_cases hrange : u ≤ t ∧ t < u + L
    · have hlt : t - u < L := by omega
      have hmatch : ∀ v < L, (if u + v == t then a u * b v else 0) ≤
          if v == t - u then D * D else 0 := by
        intro v hv
        by_cases hv' : v = t - u
        · subst hv'
          have heq : u + (t - u) = t := by omega
          simp only [heq, beq_self_eq_true, ↓reduceIte]
          exact Nat.le_of_lt (Nat.mul_lt_mul_of_lt_of_lt (ha u hu) (hb (t - u) hlt))
        · have hne1 : (u + v == t) = false := by
            cases hc : (u + v == t) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
          simp only [hne1, Bool.false_eq_true, ↓reduceIte]
          exact Nat.zero_le _
      calc sumNat L (fun v => if u + v == t then a u * b v else 0)
          ≤ sumNat L (fun v => if v == t - u then D * D else 0) := sumNat_le_sum hmatch
        _ = D * D := sumNat_indicator L (t - u) (D * D) hlt
        _ = if u ≤ t ∧ t < u + L then D * D else 0 := by simp [hrange]
    · have hz : ∀ v < L, (if u + v == t then a u * b v else 0) = 0 := by
        intro v hv
        have hne : (u + v == t) = false := by
          cases hc : (u + v == t) with | false => rfl | true => rw [beq_iff_eq] at hc; omega
        simp only [hne, Bool.false_eq_true, ↓reduceIte]
      rw [sumNat_congr hz, sumNat_const, Nat.mul_zero]
      exact Nat.zero_le _
  have h1 := sumNat_le_sum hterm
  have hcnt : sumNat L (fun u => if u ≤ t ∧ t < u + L then D * D else 0) =
      sumNat L (fun u => if u ≤ t ∧ t < u + L then 1 else 0) * (D * D) := by
    rw [← sumNat_mul_right]
    apply sumNat_congr; intro u _
    by_cases h : u ≤ t ∧ t < u + L <;> simp [h]
  rw [hcnt] at h1
  have hcL : sumNat L (fun u => if u ≤ t ∧ t < u + L then 1 else 0) ≤
      if t < L then t + 1 else if t < 2 * L then 2 * L - 1 - t else 0 := by
    by_cases htl : t < L
    · simp only [htl, ↓reduceIte]
      have hsub : ∀ M, M ≤ L → sumNat M (fun u => if u ≤ t ∧ t < u + L then 1 else 0) ≤
          if M ≤ t + 1 then M else t + 1 := by
        intro M hML
        induction M with
        | zero => simp [sumNat]
        | succ k ih =>
          simp only [sumNat]
          have ih' := ih (by omega)
          by_cases hcond : k ≤ t ∧ t < k + L
          · simp [hcond]
            by_cases h1 : k ≤ t + 1 <;> by_cases h2 : k ≤ t <;>
              simp [h1, h2] at ih' ⊢ <;> omega
          · simp [hcond]
            by_cases h1 : k ≤ t + 1 <;> by_cases h2 : k ≤ t <;>
              simp [h1, h2] at ih' ⊢ <;> omega
      have := hsub L (Nat.le_refl L)
      split at this <;> omega
    · simp only [htl, ↓reduceIte]
      by_cases ht2 : t < 2 * L
      · simp only [ht2, ↓reduceIte]
        have hsub : ∀ M, M ≤ L → sumNat M (fun u => if u ≤ t ∧ t < u + L then 1 else 0) ≤
            if t + 1 ≤ M + L then M + L - (t + 1) else 0 := by
          intro M hML
          induction M with
          | zero => simp only [sumNat, Nat.zero_add]; split <;> omega
          | succ k ih =>
            simp only [sumNat]
            have ih' := ih (by omega)
            by_cases hcond : k ≤ t ∧ t < k + L
            · simp [hcond]
              by_cases h1 : t + 1 ≤ k + L <;> by_cases h2 : t + 1 ≤ k + 1 + L <;>
                simp [h1, h2] at ih' ⊢ <;> omega
            · simp [hcond]
              by_cases h1 : t + 1 ≤ k + L <;> by_cases h2 : t + 1 ≤ k + 1 + L <;>
                simp [h1, h2] at ih' ⊢ <;> omega
        have := hsub L (Nat.le_refl L)
        split at this <;> omega
      · simp only [ht2, ↓reduceIte]
        have hz : ∀ u < L, (if u ≤ t ∧ t < u + L then 1 else 0) = 0 := by
          intro u hu
          have hn : ¬(u ≤ t ∧ t < u + L) := by omega
          simp [hn]
        rw [sumNat_congr hz, sumNat_const, Nat.mul_zero]
        exact Nat.le_refl 0
  exact Nat.le_trans h1 (Nat.mul_le_mul_right (D * D) hcL)

/-- Exact 3-part decomposition `polyVal B L a * polyVal B L b = lo + mid * B^(L-1) + hi * B^L`. -/
theorem polyVal_mul_3part (B L : Nat) (hL : 0 < L) (a b : Nat → Nat) :
    polyVal B L a * polyVal B L b =
      polyVal B (L - 1) (convCoeff L a b) +
      convCoeff L a b (L - 1) * B ^ (L - 1) +
      polyVal B (L - 1) (fun k => convCoeff L a b (L + k)) * B ^ L := by
  rw [polyVal_mul_eq_conv]
  unfold polyVal
  have h2L : 2 * L = (L - 1) + 1 + (L - 1) + 1 := by omega
  have htop : (L - 1) + 1 + (L - 1) = 2 * L - 1 := by omega
  rw [h2L, sumNat, htop, convCoeff_top_zero, Nat.zero_mul, Nat.add_zero]
  rw [show 2 * L - 1 = ((L - 1) + 1) + (L - 1) by omega]
  rw [sumNat_split ((L - 1) + 1) (L - 1)]
  rw [sumNat]
  congr 1
  rw [← sumNat_mul_right]
  apply sumNat_congr; intro k _
  have hk : (L - 1) + 1 + k = L + k := by omega
  rw [hk, Nat.pow_add, Nat.mul_assoc, Nat.mul_comm (B ^ k) (B ^ L)]

/-- Master zero-carry chain extraction theorem for dense Kronecker products of ANY width `n`
    (instantiated at `n = 16` for `16 × 1` `buildA16`/`extractQ16`, AND at `n = 2` for `2 × 2`!). -/
theorem kron_chain_extract (sh B : Nat) (hsh : 0 < sh) (hB : 0 < B) :
    ∀ (n i : Nat) (lo mid hi : Nat → Nat) (prevHi : Nat),
      i < n →
      prevHi + lo 0 < sh →
      (∀ m, m + 1 < n → hi m + lo (m + 1) < sh) →
      (∀ m, m < n → mid m < B) →
      ((prevHi + sumNat n (fun m => (lo m + mid m * sh + hi m * (sh * B)) * (sh * B) ^ m))
        / sh / (sh * B) ^ i) % B = mid i := by
  intro n
  induction n with
  | zero => intro i _ _ _ _ hi; omega
  | succ k ih =>
    intro i lo mid hi prevHi hi_lt hprev hpair hmid
    let sP := sh * B
    have hsP : 0 < sP := Nat.mul_pos hsh hB
    rw [sumNat_succ_zero]
    simp only [Nat.pow_zero, Nat.mul_one]
    have hsplit :
        prevHi + (lo 0 + mid 0 * sh + hi 0 * sP +
          sumNat k (fun m => (lo (m + 1) + mid (m + 1) * sh + hi (m + 1) * sP) * sP ^ (m + 1))) =
        ((prevHi + lo 0) + mid 0 * sh) +
          (hi 0 + sumNat k (fun m => (lo (m + 1) + mid (m + 1) * sh + hi (m + 1) * sP) * sP ^ m)) * sP := by
      have hfactor :
          sumNat k (fun m => (lo (m + 1) + mid (m + 1) * sh + hi (m + 1) * sP) * sP ^ (m + 1)) =
          sumNat k (fun m => (lo (m + 1) + mid (m + 1) * sh + hi (m + 1) * sP) * sP ^ m) * sP := by
        rw [← sumNat_mul_right]
        apply sumNat_congr; intro m _
        rw [Nat.pow_succ, Nat.mul_assoc]
      rw [hfactor, Nat.add_mul]; omega
    change ((prevHi + (lo 0 + mid 0 * sh + hi 0 * sP +
      sumNat k (fun m => (lo (m + 1) + mid (m + 1) * sh + hi (m + 1) * sP) * sP ^ (m + 1)))) / sh / sP ^ i) % B = mid i
    rw [hsplit]
    have hblk_lt : (prevHi + lo 0) + mid 0 * sh < sP := by
      have hm0 : mid 0 + 1 ≤ B := hmid 0 (by omega)
      have h1 : (mid 0 + 1) * sh ≤ B * sh := Nat.mul_le_mul_right sh hm0
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm B sh] at h1
      change (prevHi + lo 0) + mid 0 * sh < sh * B
      omega
    cases i with
    | zero =>
      simp only [Nat.pow_zero, Nat.div_one]
      have hrewrite :
          ((prevHi + lo 0) + mid 0 * sh) +
            (hi 0 + sumNat k (fun m => (lo (m + 1) + mid (m + 1) * sh + hi (m + 1) * sP) * sP ^ m)) * (sh * B) =
          (prevHi + lo 0) + (mid 0 +
            (hi 0 + sumNat k (fun m => (lo (m + 1) + mid (m + 1) * sh + hi (m + 1) * sP) * sP ^ m)) * B) * sh := by
        simp only [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm sh B]; omega
      change (((prevHi + lo 0) + mid 0 * sh) +
        (hi 0 + sumNat k (fun m => (lo (m + 1) + mid (m + 1) * sh + hi (m + 1) * sP) * sP ^ m)) * (sh * B)) / sh % B = mid 0
      rw [hrewrite, Nat.add_mul_div_right _ _ hsh, Nat.div_eq_of_lt hprev, Nat.zero_add,
          Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (hmid 0 (by omega))]
    | succ j =>
      have hdiv_swap : ∀ X : Nat, X / sh / sP ^ (j + 1) = X / sP / sh / sP ^ j := by
        intro X
        rw [Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul]
        congr 1
        rw [Nat.pow_succ]
        calc sh * (sP ^ j * sP) = sh * (sP * sP ^ j) := by rw [Nat.mul_comm (sP ^ j) sP]
          _ = (sh * sP) * sP ^ j := by rw [← Nat.mul_assoc]
          _ = (sP * sh) * sP ^ j := by rw [Nat.mul_comm sh sP]
          _ = sP * (sh * sP ^ j) := by rw [Nat.mul_assoc]
      rw [hdiv_swap, Nat.add_mul_div_right _ _ hsP, Nat.div_eq_of_lt hblk_lt, Nat.zero_add]
      exact ih j (fun m => lo (m + 1)) (fun m => mid (m + 1)) (fun m => hi (m + 1)) (hi 0)
        (by omega) (hpair 0 (by omega))
        (fun m hm => hpair (m + 1) (by omega))
        (fun m hm => hmid (m + 1) (by omega))

/-! ### Stage 1b: 8-Bit-Lane FWHT & `dot8Scalar` = 56-Bit-Lane FWHT & `dotKronCancel` -/

def pack8Vec (c : Vec8 Nat) : Nat :=
  c.e0 + c.e1 * 256 + c.e2 * 65536 + c.e3 * 16777216 +
  c.e4 * 4294967296 + c.e5 * 1099511627776 +
  c.e6 * 281474976710656 + c.e7 * 72057594037927936

def pack56Vec (c : Vec8 Nat) : Nat :=
  c.e0 * sh56_0 + c.e1 * sh56_1 + c.e2 * sh56_2 + c.e3 * sh56_3 +
  c.e4 * sh56_4 + c.e5 * sh56_5 + c.e6 * sh56_6 + c.e7 * sh56_7

def sumVec8 (c : Vec8 Nat) : Nat :=
  c.e0 + c.e1 + c.e2 + c.e3 + c.e4 + c.e5 + c.e6 + c.e7

def addVec8Nat (a b : Vec8 Nat) : Vec8 Nat :=
  ⟨a.e0 + b.e0, a.e1 + b.e1, a.e2 + b.e2, a.e3 + b.e3,
   a.e4 + b.e4, a.e5 + b.e5, a.e6 + b.e6, a.e7 + b.e7⟩

theorem pack8Vec_add (a b : Vec8 Nat) :
    pack8Vec (addVec8Nat a b) = pack8Vec a + pack8Vec b := by
  cases a; cases b; unfold pack8Vec addVec8Nat; dsimp only; simp only [Nat.add_mul]; omega

theorem pack56Vec_add (a b : Vec8 Nat) :
    pack56Vec (addVec8Nat a b) = pack56Vec a + pack56Vec b := by
  cases a; cases b; unfold pack56Vec addVec8Nat; dsimp only; simp only [Nat.add_mul]; omega

theorem sumVec8_add (a b : Vec8 Nat) :
    sumVec8 (addVec8Nat a b) = sumVec8 a + sumVec8 b := by
  cases a; cases b; unfold sumVec8 addVec8Nat; dsimp only; omega

def P2Rel (B : Nat) (x8 x56 : P2) : Prop :=
  ∃ cp cn : Vec8 Nat,
    sumVec8 cp + sumVec8 cn ≤ B ∧
    x8 = ⟨pack8Vec cp, pack8Vec cn⟩ ∧
    x56 = ⟨pack56Vec cp, pack56Vec cn⟩

def Vec8Rel (B : Nat) (a b : Vec8 P2) : Prop :=
  P2Rel B a.e0 b.e0 ∧ P2Rel B a.e1 b.e1 ∧ P2Rel B a.e2 b.e2 ∧ P2Rel B a.e3 b.e3 ∧
  P2Rel B a.e4 b.e4 ∧ P2Rel B a.e5 b.e5 ∧ P2Rel B a.e6 b.e6 ∧ P2Rel B a.e7 b.e7

def Mat64Rel (B : Nat) (a b : Vec8 (Vec8 P2)) : Prop :=
  Vec8Rel B a.e0 b.e0 ∧ Vec8Rel B a.e1 b.e1 ∧ Vec8Rel B a.e2 b.e2 ∧ Vec8Rel B a.e3 b.e3 ∧
  Vec8Rel B a.e4 b.e4 ∧ Vec8Rel B a.e5 b.e5 ∧ Vec8Rel B a.e6 b.e6 ∧ Vec8Rel B a.e7 b.e7

theorem p2Rel_unit (r : Nat) (hr : r < 8) : P2Rel 1 ⟨lane8 r, 0⟩ ⟨lane56 r, 0⟩ := by
  match r with
  | 0 =>
    refine ⟨⟨1,0,0,0,0,0,0,0⟩, ⟨0,0,0,0,0,0,0,0⟩, by decide, rfl, ?_⟩
    unfold pack56Vec lane56; dsimp only; simp only [Nat.zero_mul, Nat.one_mul, Nat.add_zero]
  | 1 =>
    refine ⟨⟨0,1,0,0,0,0,0,0⟩, ⟨0,0,0,0,0,0,0,0⟩, by decide, rfl, ?_⟩
    unfold pack56Vec lane56; dsimp only; simp only [Nat.zero_mul, Nat.one_mul, Nat.zero_add, Nat.add_zero]
  | 2 =>
    refine ⟨⟨0,0,1,0,0,0,0,0⟩, ⟨0,0,0,0,0,0,0,0⟩, by decide, rfl, ?_⟩
    unfold pack56Vec lane56; dsimp only; simp only [Nat.zero_mul, Nat.one_mul, Nat.zero_add, Nat.add_zero]
  | 3 =>
    refine ⟨⟨0,0,0,1,0,0,0,0⟩, ⟨0,0,0,0,0,0,0,0⟩, by decide, rfl, ?_⟩
    unfold pack56Vec lane56; dsimp only; simp only [Nat.zero_mul, Nat.one_mul, Nat.zero_add, Nat.add_zero]
  | 4 =>
    refine ⟨⟨0,0,0,0,1,0,0,0⟩, ⟨0,0,0,0,0,0,0,0⟩, by decide, rfl, ?_⟩
    unfold pack56Vec lane56; dsimp only; simp only [Nat.zero_mul, Nat.one_mul, Nat.zero_add, Nat.add_zero]
  | 5 =>
    refine ⟨⟨0,0,0,0,0,1,0,0⟩, ⟨0,0,0,0,0,0,0,0⟩, by decide, rfl, ?_⟩
    unfold pack56Vec lane56; dsimp only; simp only [Nat.zero_mul, Nat.one_mul, Nat.zero_add, Nat.add_zero]
  | 6 =>
    refine ⟨⟨0,0,0,0,0,0,1,0⟩, ⟨0,0,0,0,0,0,0,0⟩, by decide, rfl, ?_⟩
    unfold pack56Vec lane56; dsimp only; simp only [Nat.zero_mul, Nat.one_mul, Nat.zero_add, Nat.add_zero]
  | 7 =>
    refine ⟨⟨0,0,0,0,0,0,0,1⟩, ⟨0,0,0,0,0,0,0,0⟩, by decide, rfl, ?_⟩
    unfold pack56Vec lane56; dsimp only; simp only [Nat.zero_mul, Nat.one_mul, Nat.zero_add, Nat.add_zero]
  | _ + 8 => omega

theorem p2Rel_add {B1 B2 : Nat} {a8 a56 b8 b56 : P2}
    (ha : P2Rel B1 a8 a56) (hb : P2Rel B2 b8 b56) :
    P2Rel (B1 + B2) ⟨a8.p + b8.p, a8.n + b8.n⟩ ⟨a56.p + b56.p, a56.n + b56.n⟩ := by
  rcases ha with ⟨ap, an, hsa, rfl, rfl⟩
  rcases hb with ⟨bp, bn, hsb, rfl, rfl⟩
  refine ⟨addVec8Nat ap bp, addVec8Nat an bn, ?_, ?_, ?_⟩
  · rw [sumVec8_add, sumVec8_add]; omega
  · simp [pack8Vec_add]
  · simp [pack56Vec_add]

theorem p2Rel_sub {B1 B2 : Nat} {a8 a56 b8 b56 : P2}
    (ha : P2Rel B1 a8 a56) (hb : P2Rel B2 b8 b56) :
    P2Rel (B1 + B2) ⟨a8.p + b8.n, a8.n + b8.p⟩ ⟨a56.p + b56.n, a56.n + b56.p⟩ := by
  rcases ha with ⟨ap, an, hsa, rfl, rfl⟩
  rcases hb with ⟨bp, bn, hsb, rfl, rfl⟩
  refine ⟨addVec8Nat ap bn, addVec8Nat an bp, ?_, ?_, ?_⟩
  · rw [sumVec8_add, sumVec8_add]; omega
  · simp [pack8Vec_add]
  · simp [pack56Vec_add]

theorem p2Rel_neg {B : Nat} {a8 a56 : P2} (ha : P2Rel B a8 a56) :
    P2Rel B (negP2 a8) (negP2 a56) := by
  rcases ha with ⟨ap, an, hsa, rfl, rfl⟩
  exact ⟨an, ap, by omega, rfl, rfl⟩

theorem vec8Rel_add {B1 B2 : Nat} {a8 a56 b8 b56 : Vec8 P2}
    (ha : Vec8Rel B1 a8 a56) (hb : Vec8Rel B2 b8 b56) :
    Vec8Rel (B1 + B2) (addVec8P2 a8 b8) (addVec8P2 a56 b56) := by
  rcases ha with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
  rcases hb with ⟨g0, g1, g2, g3, g4, g5, g6, g7⟩
  exact ⟨p2Rel_add h0 g0, p2Rel_add h1 g1, p2Rel_add h2 g2, p2Rel_add h3 g3,
         p2Rel_add h4 g4, p2Rel_add h5 g5, p2Rel_add h6 g6, p2Rel_add h7 g7⟩

theorem vec8Rel_sub {B1 B2 : Nat} {a8 a56 b8 b56 : Vec8 P2}
    (ha : Vec8Rel B1 a8 a56) (hb : Vec8Rel B2 b8 b56) :
    Vec8Rel (B1 + B2) (subVec8P2 a8 b8) (subVec8P2 a56 b56) := by
  rcases ha with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
  rcases hb with ⟨g0, g1, g2, g3, g4, g5, g6, g7⟩
  exact ⟨p2Rel_sub h0 g0, p2Rel_sub h1 g1, p2Rel_sub h2 g2, p2Rel_sub h3 g3,
         p2Rel_sub h4 g4, p2Rel_sub h5 g5, p2Rel_sub h6 g6, p2Rel_sub h7 g7⟩

theorem vec8Rel_fwht8 {B : Nat} {v8 v56 : Vec8 P2} (hv : Vec8Rel B v8 v56) :
    Vec8Rel (8 * B) (fwht8 v8) (fwht8 v56) := by
  rcases hv with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
  unfold fwht8
  have s0 := p2Rel_add h0 h1; have d0 := p2Rel_sub h0 h1
  have s1 := p2Rel_add h2 h3; have d1 := p2Rel_sub h2 h3
  have s2 := p2Rel_add h4 h5; have d2 := p2Rel_sub h4 h5
  have s3 := p2Rel_add h6 h7; have d3 := p2Rel_sub h6 h7
  have t0 := p2Rel_add s0 s1; have t2 := p2Rel_sub s0 s1
  have t1 := p2Rel_add d0 d1; have t3 := p2Rel_sub d0 d1
  have t4 := p2Rel_add s2 s3; have t6 := p2Rel_sub s2 s3
  have t5 := p2Rel_add d2 d3; have t7 := p2Rel_sub d2 d3
  have hB : ((B + B) + (B + B)) + ((B + B) + (B + B)) = 8 * B := by omega
  rw [← hB]
  exact ⟨p2Rel_add t0 t4, p2Rel_add t1 t5, p2Rel_add t2 t6, p2Rel_add t3 t7,
         p2Rel_sub t0 t4, p2Rel_sub t1 t5, p2Rel_sub t2 t6, p2Rel_sub t3 t7⟩

theorem mat64Rel_fwht64 {B : Nat} {m8 m56 : Vec8 (Vec8 P2)} (hm : Mat64Rel B m8 m56) :
    Mat64Rel (64 * B) (fwht64 m8) (fwht64 m56) := by
  rcases hm with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
  unfold fwht64
  have r0 := vec8Rel_fwht8 h0; have r1 := vec8Rel_fwht8 h1
  have r2 := vec8Rel_fwht8 h2; have r3 := vec8Rel_fwht8 h3
  have r4 := vec8Rel_fwht8 h4; have r5 := vec8Rel_fwht8 h5
  have r6 := vec8Rel_fwht8 h6; have r7 := vec8Rel_fwht8 h7
  have s0 := vec8Rel_add r0 r1; have d0 := vec8Rel_sub r0 r1
  have s1 := vec8Rel_add r2 r3; have d1 := vec8Rel_sub r2 r3
  have s2 := vec8Rel_add r4 r5; have d2 := vec8Rel_sub r4 r5
  have s3 := vec8Rel_add r6 r7; have d3 := vec8Rel_sub r6 r7
  have t0 := vec8Rel_add s0 s1; have t2 := vec8Rel_sub s0 s1
  have t1 := vec8Rel_add d0 d1; have t3 := vec8Rel_sub d0 d1
  have t4 := vec8Rel_add s2 s3; have t6 := vec8Rel_sub s2 s3
  have t5 := vec8Rel_add d2 d3; have t7 := vec8Rel_sub d2 d3
  have hB : ((8 * B + 8 * B) + (8 * B + 8 * B)) + ((8 * B + 8 * B) + (8 * B + 8 * B)) = 64 * B := by omega
  rw [← hB]
  exact ⟨vec8Rel_add t0 t4, vec8Rel_add t1 t5, vec8Rel_add t2 t6, vec8Rel_add t3 t7,
         vec8Rel_sub t0 t4, vec8Rel_sub t1 t5, vec8Rel_sub t2 t6, vec8Rel_sub t3 t7⟩

theorem mat64Rel_add64 {B1 B2 : Nat} {a8 a56 b8 b56 : Vec8 (Vec8 P2)}
    (ha : Mat64Rel B1 a8 a56) (hb : Mat64Rel B2 b8 b56) :
    Mat64Rel (B1 + B2) (add64 a8 b8) (add64 a56 b56) := by
  rcases ha with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
  rcases hb with ⟨g0, g1, g2, g3, g4, g5, g6, g7⟩
  exact ⟨vec8Rel_add h0 g0, vec8Rel_add h1 g1, vec8Rel_add h2 g2, vec8Rel_add h3 g3,
         vec8Rel_add h4 g4, vec8Rel_add h5 g5, vec8Rel_add h6 g6, vec8Rel_add h7 g7⟩

theorem mat64Rel_sub64 {B1 B2 : Nat} {a8 a56 b8 b56 : Vec8 (Vec8 P2)}
    (ha : Mat64Rel B1 a8 a56) (hb : Mat64Rel B2 b8 b56) :
    Mat64Rel (B1 + B2) (sub64 a8 b8) (sub64 a56 b56) := by
  rcases ha with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
  rcases hb with ⟨g0, g1, g2, g3, g4, g5, g6, g7⟩
  exact ⟨vec8Rel_sub h0 g0, vec8Rel_sub h1 g1, vec8Rel_sub h2 g2, vec8Rel_sub h3 g3,
         vec8Rel_sub h4 g4, vec8Rel_sub h5 g5, vec8Rel_sub h6 g6, vec8Rel_sub h7 g7⟩

theorem vec8Rel_get {B : Nat} {a b : Vec8 P2} (h : Vec8Rel B a b) (i : Nat) :
    P2Rel B (a.get i) (b.get i) := by
  rcases h with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
  match i with
  | 0 => exact h0 | 1 => exact h1 | 2 => exact h2 | 3 => exact h3
  | 4 => exact h4 | 5 => exact h5 | 6 => exact h6 | _ + 7 => exact h7

theorem mat64Rel_get {B : Nat} {a b : Vec8 (Vec8 P2)} (h : Mat64Rel B a b) (i j : Nat) :
    P2Rel B ((a.get i).get j) ((b.get i).get j) := by
  rcases h with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
  match i with
  | 0 => exact vec8Rel_get h0 j | 1 => exact vec8Rel_get h1 j
  | 2 => exact vec8Rel_get h2 j | 3 => exact vec8Rel_get h3 j
  | 4 => exact vec8Rel_get h4 j | 5 => exact vec8Rel_get h5 j
  | 6 => exact vec8Rel_get h6 j | _ + 7 => exact vec8Rel_get h7 j

theorem mat64Rel_eval64B {B : Nat} {m8 m56 : Vec8 (Vec8 P2)}
    (hm : Mat64Rel B m8 m56) (mask8 : Nat) :
    P2Rel B (evalMat64B m8 mask8) (evalMat64R8 m56 mask8) := by
  rw [evalMat64B_eq]; unfold evalMat64R8; exact mat64Rel_get hm _ _

theorem mat64Rel_eval128B {B : Nat} {lo8 hi8 lo56 hi56 : Vec8 (Vec8 P2)}
    (hlo : Mat64Rel B lo8 lo56) (hhi : Mat64Rel B hi8 hi56) (mask8 : Nat) :
    P2Rel B (evalMat128B lo8 hi8 mask8) (evalMat128R12 lo56 hi56 mask8) := by
  rw [evalMat128B_eq]; unfold evalMat128R12; dsimp only
  cases ((mask8 / 128) % 2 == 1) with
  | true =>
    simp only [↓reduceIte]
    apply p2Rel_neg
    cases ((127 - mask8 % 128) / 64 == 0) with
    | true => simp only [↓reduceIte]; exact mat64Rel_get hlo _ _
    | false => simp only [Bool.false_eq_true, ↓reduceIte]; exact mat64Rel_get hhi _ _
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    cases (mask8 % 128 / 64 == 0) with
    | true => simp only [↓reduceIte]; exact mat64Rel_get hlo _ _
    | false => simp only [Bool.false_eq_true, ↓reduceIte]; exact mat64Rel_get hhi _ _

def intSplitP2 (v : Int) : P2 :=
  match v with
  | Int.ofNat 0 => ⟨0, 0⟩
  | Int.ofNat k => ⟨k, 0⟩
  | Int.negSucc k => ⟨0, k + 1⟩

def packW8RevP2 (w : Vec8 P2) : P2 :=
  ⟨w.e0.p * sh56_7 + w.e1.p * sh56_6 + w.e2.p * sh56_5 + w.e3.p * sh56_4 +
   w.e4.p * sh56_3 + w.e5.p * sh56_2 + w.e6.p * sh56_1 + w.e7.p * sh56_0,
   w.e0.n * sh56_7 + w.e1.n * sh56_6 + w.e2.n * sh56_5 + w.e3.n * sh56_4 +
   w.e4.n * sh56_3 + w.e5.n * sh56_2 + w.e6.n * sh56_1 + w.e7.n * sh56_0⟩

def WVecBound (W : Nat) (w : Vec8 P2) : Prop :=
  w.e0.p ≤ W ∧ w.e0.n ≤ W ∧ w.e1.p ≤ W ∧ w.e1.n ≤ W ∧
  w.e2.p ≤ W ∧ w.e2.n ≤ W ∧ w.e3.p ≤ W ∧ w.e3.n ≤ W ∧
  w.e4.p ≤ W ∧ w.e4.n ≤ W ∧ w.e5.p ≤ W ∧ w.e5.n ≤ W ∧
  w.e6.p ≤ W ∧ w.e6.n ≤ W ∧ w.e7.p ≤ W ∧ w.e7.n ≤ W

theorem packW8Rev_eq_packW8RevP2 (w : Vec8 Int) :
    packW8Rev w = packW8RevP2 ⟨intSplitP2 w.e0, intSplitP2 w.e1, intSplitP2 w.e2, intSplitP2 w.e3,
                               intSplitP2 w.e4, intSplitP2 w.e5, intSplitP2 w.e6, intSplitP2 w.e7⟩ := by
  cases w with | mk e0 e1 e2 e3 e4 e5 e6 e7 =>
  have h : ∀ (f : P2 → Int → Nat → P2),
      (∀ acc v sh, f acc v sh = ⟨acc.p + (intSplitP2 v).p * sh, acc.n + (intSplitP2 v).n * sh⟩) →
      f (f (f (f (f (f (f (f ⟨0, 0⟩ e0 sh56_7) e1 sh56_6) e2 sh56_5) e3 sh56_4) e4 sh56_3) e5 sh56_2) e6 sh56_1) e7 sh56_0 =
      packW8RevP2 ⟨intSplitP2 e0, intSplitP2 e1, intSplitP2 e2, intSplitP2 e3,
                   intSplitP2 e4, intSplitP2 e5, intSplitP2 e6, intSplitP2 e7⟩ := by
    intro f hf
    simp only [hf, packW8RevP2, Nat.zero_add]
  exact h (fun acc v sh =>
    match v with
    | Int.ofNat 0 => acc
    | Int.ofNat k => ⟨acc.p + k * sh, acc.n⟩
    | Int.negSucc k => ⟨acc.p, acc.n + (k + 1) * sh⟩) (by
      intro acc v sh
      cases acc with | mk ap an =>
      cases v with
      | ofNat k =>
        cases k with
        | zero => dsimp only [intSplitP2]; simp only [Nat.zero_mul, Nat.add_zero]
        | succ m => dsimp only [intSplitP2]; simp only [Nat.zero_mul, Nat.add_zero]
      | negSucc k => dsimp only [intSplitP2]; simp only [Nat.zero_mul, Nat.add_zero])

theorem unpack2_mod_div (B a b : Nat) (hB : 0 < B) (ha : a < B) :
    (a + b * B) % B = a ∧ (a + b * B) / B = b := by
  constructor
  · rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha]
  · rw [Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt ha, Nat.zero_add]

theorem pack8Vec_unpack (c : Vec8 Nat) (hc : sumVec8 c < 256) :
    let x := pack8Vec c
    let lo4 := x % 4294967296; let hi4 := x / 4294967296
    let a0 := lo4 % 65536; let a1 := lo4 / 65536
    let a2 := hi4 % 65536; let a3 := hi4 / 65536
    a0 % 256 = c.e0 ∧ a0 / 256 = c.e1 ∧ a1 % 256 = c.e2 ∧ a1 / 256 = c.e3 ∧
    a2 % 256 = c.e4 ∧ a2 / 256 = c.e5 ∧ a3 % 256 = c.e6 ∧ a3 / 256 = c.e7 := by
  cases c with | mk p0 p1 p2 p3 p4 p5 p6 p7 =>
  dsimp only [sumVec8] at hc
  dsimp only [pack8Vec]
  have hp0 : p0 < 256 := by omega
  have hp1 : p1 < 256 := by omega
  have hp2 : p2 < 256 := by omega
  have hp3 : p3 < 256 := by omega
  have hp4 : p4 < 256 := by omega
  have hp5 : p5 < 256 := by omega
  have hp6 : p6 < 256 := by omega
  have hp7 : p7 < 256 := by omega
  let q0 := p0 + p1 * 256
  let q1 := p2 + p3 * 256
  let q2 := p4 + p5 * 256
  let q3 := p6 + p7 * 256
  have hq0 : q0 < 65536 := by omega
  have hq1 : q1 < 65536 := by omega
  have hq2 : q2 < 65536 := by omega
  have hq3 : q3 < 65536 := by omega
  let wLo := q0 + q1 * 65536
  let wHi := q2 + q3 * 65536
  have hwLo : wLo < 4294967296 := by omega
  have hpack :
      p0 + p1 * 256 + p2 * 65536 + p3 * 16777216 +
      p4 * 4294967296 + p5 * 1099511627776 +
      p6 * 281474976710656 + p7 * 72057594037927936 =
      wLo + wHi * 4294967296 := by
    have hc1 : (256 : Nat) * 65536 = 16777216 := rfl
    have hc2 : (256 : Nat) * 4294967296 = 1099511627776 := rfl
    have hc3 : (65536 : Nat) * 4294967296 = 281474976710656 := rfl
    have hc4 : (256 : Nat) * (65536 * 4294967296) = 72057594037927936 := rfl
    show p0 + p1 * 256 + p2 * 65536 + p3 * 16777216 +
      p4 * 4294967296 + p5 * 1099511627776 +
      p6 * 281474976710656 + p7 * 72057594037927936 =
      (p0 + p1 * 256 + (p2 + p3 * 256) * 65536) +
      (p4 + p5 * 256 + (p6 + p7 * 256) * 65536) * 4294967296
    simp only [Nat.add_mul, Nat.mul_assoc, hc1, hc2, hc3, hc4, Nat.add_assoc]
  rw [hpack]
  have ⟨hlo, hhi⟩ := unpack2_mod_div 4294967296 wLo wHi (by omega) hwLo
  rw [hlo, hhi]
  have ⟨ha0, ha1⟩ := unpack2_mod_div 65536 q0 q1 (by omega) hq0
  have ⟨ha2, ha3⟩ := unpack2_mod_div 65536 q2 q3 (by omega) hq2
  rw [ha0, ha1, ha2, ha3]
  have ⟨b0, b1⟩ := unpack2_mod_div 256 p0 p1 (by omega) hp0
  have ⟨b2, b3⟩ := unpack2_mod_div 256 p2 p3 (by omega) hp2
  have ⟨b4, b5⟩ := unpack2_mod_div 256 p4 p5 (by omega) hp4
  have ⟨b6, b7⟩ := unpack2_mod_div 256 p6 p7 (by omega) hp6
  exact ⟨b0, b1, b2, b3, b4, b5, b6, b7⟩

theorem dot8Scalar_eq_sum {cp cn : Vec8 Nat} (w : Vec8 P2)
    (hcp : sumVec8 cp < 256) (hcn : sumVec8 cn < 256) :
    dot8Scalar ⟨pack8Vec cp, pack8Vec cn⟩ w =
    ⟨(cp.e0 * w.e0.p + cn.e0 * w.e0.n) + (cp.e1 * w.e1.p + cn.e1 * w.e1.n) +
     (cp.e2 * w.e2.p + cn.e2 * w.e2.n) + (cp.e3 * w.e3.p + cn.e3 * w.e3.n) +
     (cp.e4 * w.e4.p + cn.e4 * w.e4.n) + (cp.e5 * w.e5.p + cn.e5 * w.e5.n) +
     (cp.e6 * w.e6.p + cn.e6 * w.e6.n) + (cp.e7 * w.e7.p + cn.e7 * w.e7.n),
     (cp.e0 * w.e0.n + cn.e0 * w.e0.p) + (cp.e1 * w.e1.n + cn.e1 * w.e1.p) +
     (cp.e2 * w.e2.n + cn.e2 * w.e2.p) + (cp.e3 * w.e3.n + cn.e3 * w.e3.p) +
     (cp.e4 * w.e4.n + cn.e4 * w.e4.p) + (cp.e5 * w.e5.n + cn.e5 * w.e5.p) +
     (cp.e6 * w.e6.n + cn.e6 * w.e6.p) + (cp.e7 * w.e7.n + cn.e7 * w.e7.p)⟩ := by
  have ⟨hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7⟩ := pack8Vec_unpack cp hcp
  have ⟨hn0, hn1, hn2, hn3, hn4, hn5, hn6, hn7⟩ := pack8Vec_unpack cn hcn
  unfold dot8Scalar
  dsimp only at hp0 hp1 hp2 hp3 hp4 hp5 hp6 hp7 hn0 hn1 hn2 hn3 hn4 hn5 hn6 hn7 ⊢
  rw [hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7, hn0, hn1, hn2, hn3, hn4, hn5, hn6, hn7]

theorem pow_mul_nat (a m n : Nat) : Nat.pow a (m * n) = Nat.pow a m ^ n :=
  Nat.pow_mul a m n

theorem sh56_pow0 : sh56_0 = sh56_1 ^ 0 := rfl
theorem sh56_pow1 : sh56_1 = sh56_1 ^ 1 := (Nat.pow_one sh56_1).symm
theorem sh56_pow2 : sh56_2 = sh56_1 ^ 2 := pow_mul_nat 2 56 2
theorem sh56_pow3 : sh56_3 = sh56_1 ^ 3 := pow_mul_nat 2 56 3
theorem sh56_pow4 : sh56_4 = sh56_1 ^ 4 := pow_mul_nat 2 56 4
theorem sh56_pow5 : sh56_5 = sh56_1 ^ 5 := pow_mul_nat 2 56 5
theorem sh56_pow6 : sh56_6 = sh56_1 ^ 6 := pow_mul_nat 2 56 6
theorem sh56_pow7 : sh56_7 = sh56_1 ^ 7 := pow_mul_nat 2 56 7

theorem sumNat_8 (f : Nat → Nat) :
    sumNat 8 f = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 := by
  simp only [sumNat, Nat.zero_add]

theorem pack56Vec_eq_polyVal (c : Vec8 Nat) :
    pack56Vec c = polyVal sh56_1 8 (fun k => c.get k) := by
  cases c with | mk c0 c1 c2 c3 c4 c5 c6 c7 =>
  unfold pack56Vec polyVal
  rw [sumNat_8]
  simp only [Vec8.get, sh56_pow0, sh56_pow2, sh56_pow3, sh56_pow4, sh56_pow5, sh56_pow6, sh56_pow7, Nat.pow_one]

theorem packW8RevP2_eq_polyVal (w : Vec8 P2) :
    packW8RevP2 w =
    ⟨polyVal sh56_1 8 (fun k => (w.get (7 - k)).p),
     polyVal sh56_1 8 (fun k => (w.get (7 - k)).n)⟩ := by
  cases w with | mk w0 w1 w2 w3 w4 w5 w6 w7 =>
  unfold packW8RevP2 polyVal
  rw [sumNat_8, sumNat_8]
  simp only [Vec8.get, Nat.reduceSub, sh56_pow0, sh56_pow2, sh56_pow3, sh56_pow4, sh56_pow5, sh56_pow6, sh56_pow7, Nat.pow_one]
  congr 1 <;> omega

/-- Exact equality `dot8Scalar x8 w = dotKronCancel x56 (packW8RevP2 w)` PLUS explicit upper bound! -/
theorem dot8Scalar_eq_dotKronCancel {B W : Nat} {x8 x56 : P2} (w : Vec8 P2)
    (hx : P2Rel B x8 x56) (hB : B < 256) (hw : WVecBound W w) (hBW : B * W < sh56_1) :
    dot8Scalar x8 w = dotKronCancel x56 (packW8RevP2 w) ∧
    (dot8Scalar x8 w).p ≤ B * W ∧ (dot8Scalar x8 w).n ≤ B * W := by
  rcases hx with ⟨cp, cn, hsum, rfl, rfl⟩
  have hcp_lt : sumVec8 cp < 256 := by omega
  have hcn_lt : sumVec8 cn < 256 := by omega
  rw [dot8Scalar_eq_sum w hcp_lt hcn_lt]
  have hsh1_pos : 0 < sh56_1 := Nat.pow_pos (by omega : 0 < 2)
  have hconv_pair : ∀ (wp wn : Vec8 Nat),
      (∀ k < 8, wp.get k ≤ W ∧ wn.get k ≤ W) →
      ((pack56Vec cp * polyVal sh56_1 8 (fun k => wp.get (7 - k)) +
        pack56Vec cn * polyVal sh56_1 8 (fun k => wn.get (7 - k))) / sh56_7) % sh56_1 =
      (cp.e0 * wp.e0 + cn.e0 * wn.e0) + (cp.e1 * wp.e1 + cn.e1 * wn.e1) +
      (cp.e2 * wp.e2 + cn.e2 * wn.e2) + (cp.e3 * wp.e3 + cn.e3 * wn.e3) +
      (cp.e4 * wp.e4 + cn.e4 * wn.e4) + (cp.e5 * wp.e5 + cn.e5 * wn.e5) +
      (cp.e6 * wp.e6 + cn.e6 * wn.e6) + (cp.e7 * wp.e7 + cn.e7 * wn.e7) := by
    intro wp wn hwn
    rw [pack56Vec_eq_polyVal cp, pack56Vec_eq_polyVal cn]
    rw [polyVal_mul_3part sh56_1 8 (by omega), polyVal_mul_3part sh56_1 8 (by omega)]
    let c1 := convCoeff 8 (fun k => cp.get k) (fun k => wp.get (7 - k))
    let c2 := convCoeff 8 (fun k => cn.get k) (fun k => wn.get (7 - k))
    have hc_le : ∀ t, c1 t + c2 t ≤ (sumVec8 cp + sumVec8 cn) * W := by
      intro t
      have hsub : ∀ (a c : Vec8 Nat), (∀ k < 8, c.get k ≤ W) →
          convCoeff 8 (fun k => a.get k) (fun k => c.get (7 - k)) t ≤ sumVec8 a * W := by
        intro a c hc
        unfold convCoeff
        have h1 : ∀ u < 8, sumNat 8 (fun v => if u + v == t then a.get u * c.get (7 - v) else 0) ≤ a.get u * W := by
          intro u hu
          by_cases hr : u ≤ t ∧ t < u + 8
          · have hlt : t - u < 8 := by omega
            have hm : ∀ v < 8, (if u + v == t then a.get u * c.get (7 - v) else 0) ≤
                if v == t - u then a.get u * W else 0 := by
              intro v hv
              by_cases hv' : v = t - u
              · subst hv'
                have heq : u + (t - u) = t := by omega
                simp only [heq, beq_self_eq_true, ↓reduceIte]
                exact Nat.mul_le_mul_left (a.get u) (hc (7 - (t - u)) (by omega))
              · have hne : (u + v == t) = false := by
                  cases hx : (u + v == t) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
                simp only [hne, Bool.false_eq_true, ↓reduceIte]
                exact Nat.zero_le _
            calc sumNat 8 (fun v => if u + v == t then a.get u * c.get (7 - v) else 0)
                ≤ sumNat 8 (fun v => if v == t - u then a.get u * W else 0) := sumNat_le_sum hm
              _ = a.get u * W := sumNat_indicator 8 (t - u) (a.get u * W) hlt
          · have hz : ∀ v < 8, (if u + v == t then a.get u * c.get (7 - v) else 0) = 0 := by
              intro v hv
              have hne : (u + v == t) = false := by
                cases hx : (u + v == t) with | false => rfl | true => rw [beq_iff_eq] at hx; omega
              simp only [hne, Bool.false_eq_true, ↓reduceIte]
            rw [sumNat_congr hz, sumNat_const, Nat.mul_zero]; exact Nat.zero_le _
        calc sumNat 8 (fun u => sumNat 8 (fun v => if u + v == t then a.get u * c.get (7 - v) else 0))
            ≤ sumNat 8 (fun u => a.get u * W) := sumNat_le_sum h1
          _ = sumNat 8 (fun u => a.get u) * W := sumNat_mul_right 8 _ W
          _ = sumVec8 a * W := by
            rw [sumNat_8]; cases a; rfl
      have hs1 := hsub cp wp (fun k hk => (hwn k hk).1)
      have hs2 := hsub cn wn (fun k hk => (hwn k hk).2)
      rw [Nat.add_mul]; exact Nat.add_le_add hs1 hs2
    have hlt_all : ∀ t, c1 t + c2 t < sh56_1 := fun t =>
      Nat.lt_of_le_of_lt (Nat.le_trans (hc_le t) (Nat.mul_le_mul_right W hsum)) hBW
    have hlo_lt : polyVal sh56_1 7 (fun k => c1 k + c2 k) < sh56_1 ^ 7 :=
      polyVal_lt hsh1_pos (fun k _ => hlt_all k)
    have hrearr :
        (polyVal sh56_1 7 c1 + c1 7 * sh56_1 ^ 7 + polyVal sh56_1 7 (fun k => c1 (8 + k)) * sh56_1 ^ 8) +
        (polyVal sh56_1 7 c2 + c2 7 * sh56_1 ^ 7 + polyVal sh56_1 7 (fun k => c2 (8 + k)) * sh56_1 ^ 8) =
        polyVal sh56_1 7 (fun k => c1 k + c2 k) +
        ((c1 7 + c2 7) +
          (polyVal sh56_1 7 (fun k => c1 (8 + k)) + polyVal sh56_1 7 (fun k => c2 (8 + k))) * sh56_1) * sh56_1 ^ 7 := by
      rw [polyVal_add]
      have h8 : sh56_1 ^ 8 = sh56_1 * sh56_1 ^ 7 := by rw [Nat.pow_succ, Nat.mul_comm]
      rw [h8]
      simp only [Nat.add_mul, Nat.mul_assoc]
      omega
    change ((polyVal sh56_1 7 c1 + c1 7 * sh56_1 ^ 7 + polyVal sh56_1 7 (fun k => c1 (8 + k)) * sh56_1 ^ 8) +
            (polyVal sh56_1 7 c2 + c2 7 * sh56_1 ^ 7 + polyVal sh56_1 7 (fun k => c2 (8 + k)) * sh56_1 ^ 8)) / sh56_7 % sh56_1 = _
    rw [hrearr, sh56_pow7, Nat.add_mul_div_right _ _ (Nat.pow_pos hsh1_pos),
        Nat.div_eq_of_lt hlo_lt, Nat.zero_add, Nat.add_mul_mod_self_right,
        Nat.mod_eq_of_lt (hlt_all 7)]
    change convCoeff 8 (fun k => cp.get k) (fun k => wp.get (7 - k)) 7 +
           convCoeff 8 (fun k => cn.get k) (fun k => wn.get (7 - k)) 7 = _
    rw [convCoeff_mid, convCoeff_mid, sumNat_8, sumNat_8]
    cases cp; cases cn; cases wp; cases wn
    simp only [Vec8.get, Nat.reduceSub]
    omega
  have hwp : ∀ k < 8, (⟨w.e0.p, w.e1.p, w.e2.p, w.e3.p, w.e4.p, w.e5.p, w.e6.p, w.e7.p⟩ : Vec8 Nat).get k ≤ W ∧
                      (⟨w.e0.n, w.e1.n, w.e2.n, w.e3.n, w.e4.n, w.e5.n, w.e6.n, w.e7.n⟩ : Vec8 Nat).get k ≤ W := by
    rcases hw with ⟨h0p, h0n, h1p, h1n, h2p, h2n, h3p, h3n, h4p, h4n, h5p, h5n, h6p, h6n, h7p, h7n⟩
    intro k hk
    match k with
    | 0 => exact ⟨h0p, h0n⟩ | 1 => exact ⟨h1p, h1n⟩ | 2 => exact ⟨h2p, h2n⟩ | 3 => exact ⟨h3p, h3n⟩
    | 4 => exact ⟨h4p, h4n⟩ | 5 => exact ⟨h5p, h5n⟩ | 6 => exact ⟨h6p, h6n⟩ | 7 => exact ⟨h7p, h7n⟩
    | _ + 8 => omega
  have hwn : ∀ k < 8, (⟨w.e0.n, w.e1.n, w.e2.n, w.e3.n, w.e4.n, w.e5.n, w.e6.n, w.e7.n⟩ : Vec8 Nat).get k ≤ W ∧
                      (⟨w.e0.p, w.e1.p, w.e2.p, w.e3.p, w.e4.p, w.e5.p, w.e6.p, w.e7.p⟩ : Vec8 Nat).get k ≤ W :=
    fun k hk => ⟨(hwp k hk).2, (hwp k hk).1⟩
  have heq :
      (⟨(cp.e0 * w.e0.p + cn.e0 * w.e0.n) + (cp.e1 * w.e1.p + cn.e1 * w.e1.n) +
        (cp.e2 * w.e2.p + cn.e2 * w.e2.n) + (cp.e3 * w.e3.p + cn.e3 * w.e3.n) +
        (cp.e4 * w.e4.p + cn.e4 * w.e4.n) + (cp.e5 * w.e5.p + cn.e5 * w.e5.n) +
        (cp.e6 * w.e6.p + cn.e6 * w.e6.n) + (cp.e7 * w.e7.p + cn.e7 * w.e7.n),
        (cp.e0 * w.e0.n + cn.e0 * w.e0.p) + (cp.e1 * w.e1.n + cn.e1 * w.e1.p) +
        (cp.e2 * w.e2.n + cn.e2 * w.e2.p) + (cp.e3 * w.e3.n + cn.e3 * w.e3.p) +
        (cp.e4 * w.e4.n + cn.e4 * w.e4.p) + (cp.e5 * w.e5.n + cn.e5 * w.e5.p) +
        (cp.e6 * w.e6.n + cn.e6 * w.e6.p) + (cp.e7 * w.e7.n + cn.e7 * w.e7.p)⟩ : P2) =
      dotKronCancel ⟨pack56Vec cp, pack56Vec cn⟩ (packW8RevP2 w) := by
    unfold dotKronCancel
    rw [packW8RevP2_eq_polyVal w]
    dsimp only
    have hp := hconv_pair ⟨w.e0.p, w.e1.p, w.e2.p, w.e3.p, w.e4.p, w.e5.p, w.e6.p, w.e7.p⟩
                          ⟨w.e0.n, w.e1.n, w.e2.n, w.e3.n, w.e4.n, w.e5.n, w.e6.n, w.e7.n⟩ hwp
    have hn := hconv_pair ⟨w.e0.n, w.e1.n, w.e2.n, w.e3.n, w.e4.n, w.e5.n, w.e6.n, w.e7.n⟩
                          ⟨w.e0.p, w.e1.p, w.e2.p, w.e3.p, w.e4.p, w.e5.p, w.e6.p, w.e7.p⟩ hwn
    have hpolyP : polyVal sh56_1 8 (fun k => (w.get (7 - k)).p) =
        polyVal sh56_1 8 (fun k => (⟨w.e0.p, w.e1.p, w.e2.p, w.e3.p, w.e4.p, w.e5.p, w.e6.p, w.e7.p⟩ : Vec8 Nat).get (7 - k)) := by
      unfold polyVal; apply sumNat_congr; intro k hk
      match k with | 0|1|2|3|4|5|6|7 => rfl | _+8 => omega
    have hpolyN : polyVal sh56_1 8 (fun k => (w.get (7 - k)).n) =
        polyVal sh56_1 8 (fun k => (⟨w.e0.n, w.e1.n, w.e2.n, w.e3.n, w.e4.n, w.e5.n, w.e6.n, w.e7.n⟩ : Vec8 Nat).get (7 - k)) := by
      unfold polyVal; apply sumNat_congr; intro k hk
      match k with | 0|1|2|3|4|5|6|7 => rfl | _+8 => omega
    rw [hpolyP, hpolyN, hp, hn]
  refine ⟨heq, ?_, ?_⟩
  · rcases hw with ⟨h0p, h0n, h1p, h1n, h2p, h2n, h3p, h3n, h4p, h4n, h5p, h5n, h6p, h6n, h7p, h7n⟩
    have hm : ∀ x y : Nat, y ≤ W → x * y ≤ x * W := fun x _ h => Nat.mul_le_mul_left x h
    have := hm cp.e0 w.e0.p h0p; have := hm cn.e0 w.e0.n h0n
    have := hm cp.e1 w.e1.p h1p; have := hm cn.e1 w.e1.n h1n
    have := hm cp.e2 w.e2.p h2p; have := hm cn.e2 w.e2.n h2n
    have := hm cp.e3 w.e3.p h3p; have := hm cn.e3 w.e3.n h3n
    have := hm cp.e4 w.e4.p h4p; have := hm cn.e4 w.e4.n h4n
    have := hm cp.e5 w.e5.p h5p; have := hm cn.e5 w.e5.n h5n
    have := hm cp.e6 w.e6.p h6p; have := hm cn.e6 w.e6.n h6n
    have := hm cp.e7 w.e7.p h7p; have := hm cn.e7 w.e7.n h7n
    have hle : (sumVec8 cp + sumVec8 cn) * W ≤ B * W := Nat.mul_le_mul_right W hsum
    unfold sumVec8 at hle; simp only [Nat.add_mul] at hle; dsimp only; omega
  · rcases hw with ⟨h0p, h0n, h1p, h1n, h2p, h2n, h3p, h3n, h4p, h4n, h5p, h5n, h6p, h6n, h7p, h7n⟩
    have hm : ∀ x y : Nat, y ≤ W → x * y ≤ x * W := fun x _ h => Nat.mul_le_mul_left x h
    have := hm cp.e0 w.e0.n h0n; have := hm cn.e0 w.e0.p h0p
    have := hm cp.e1 w.e1.n h1n; have := hm cn.e1 w.e1.p h1p
    have := hm cp.e2 w.e2.n h2n; have := hm cn.e2 w.e2.p h2p
    have := hm cp.e3 w.e3.n h3n; have := hm cn.e3 w.e3.p h3p
    have := hm cp.e4 w.e4.n h4n; have := hm cn.e4 w.e4.p h4p
    have := hm cp.e5 w.e5.n h5n; have := hm cn.e5 w.e5.p h5p
    have := hm cp.e6 w.e6.n h6n; have := hm cn.e6 w.e6.p h6p
    have := hm cp.e7 w.e7.n h7n; have := hm cn.e7 w.e7.p h7p
    have hle : (sumVec8 cp + sumVec8 cn) * W ≤ B * W := Nat.mul_le_mul_right W hsum
    unfold sumVec8 at hle; simp only [Nat.add_mul] at hle; dsimp only; omega

end BW16Half2
