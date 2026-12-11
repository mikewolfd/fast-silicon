/-
  BW16Half2Shells.lean
  ====================
  Pure-kernel Lean 4.36 proofs of:
    - H2-0 (`bw16_half2_canonical_shells_exact`):
        `IsExactHalfShell bw16R8Half 8 2160 ∧ IsExactHalfShell bw16R12Half 12 30720`
    - Full shell exhaustiveness (resolving Phase-C Blind Referee P2 and powering
      `Aut(BW₁₆)`-invariance of `blochHessianQuad` in H2-4):
        `bw16R8Half_exhaustive`  (`|S₈(BW₁₆)| = 4,320`)
        `bw16R12Half_exhaustive` (`|S₁₂(BW₁₆)| = 61,440`)
    - H2-2 (`bw16_half2_inner_ball_9_orbits`):
        Every orbit in `bw16L5InnerBallOrbits` lies strictly inside `‖k₀ + δ‖² < (47/100)²`.
-/
import BW16Half2Defs
import BW16Half2CertKernel
import BW16Half2InnerBallData
import Mathlib.Data.List.Nodup
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.Push

namespace BW16Half2

/-! ### 1. Basic `Vec16I` / `Vec16` Coordinate & `vec16OfEntries` Lemmas -/

theorem Vec16I.ext_getNat {u v : Vec16I}
    (h : ∀ i : Nat, i < 16 → u.getNat i = v.getNat i) : u = v := by
  cases u; cases v
  have h0  := h 0  (by omega); have h1  := h 1  (by omega)
  have h2  := h 2  (by omega); have h3  := h 3  (by omega)
  have h4  := h 4  (by omega); have h5  := h 5  (by omega)
  have h6  := h 6  (by omega); have h7  := h 7  (by omega)
  have h8  := h 8  (by omega); have h9  := h 9  (by omega)
  have h10 := h 10 (by omega); have h11 := h 11 (by omega)
  have h12 := h 12 (by omega); have h13 := h 13 (by omega)
  have h14 := h 14 (by omega); have h15 := h 15 (by omega)
  dsimp [Vec16I.getNat] at h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15
  subst h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15
  rfl

theorem Vec16I.getNat_eq_get (v : Vec16I) (i : Fin 16) : v.getNat i.val = v.get i := by
  rcases i with ⟨val, hlt⟩
  interval_cases val <;> rfl

theorem Vec16I.getNat_neg (v : Vec16I) (i : Nat) : (Vec16I.neg v).getNat i = -v.getNat i := by
  cases v
  match i with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 =>
    simp [Vec16I.neg, Vec16I.smul, Vec16I.getNat]
  | n + 16 => simp [Vec16I.getNat]

theorem Vec16I.neg_neg (v : Vec16I) : Vec16I.neg (Vec16I.neg v) = v := by
  cases v
  simp only [Vec16I.neg, Vec16I.smul]
  congr 1 <;> omega

theorem Vec16.get_set_eq {α : Type} (v : Vec16 α) (i j : Nat) (x : α)
    (hi : i < 16) (hj : j < 16) :
    (v.set i x).get j = if j = i then x else v.get j := by
  cases v
  interval_cases i <;> interval_cases j <;> rfl

theorem Vec16.get_replicate {α : Type} (x : α) (i : Nat) :
    (Vec16.replicate x).get i = x := by
  match i with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | _ + 16 => rfl

private def lookupEntry (entries : List (Nat × Int)) (idx : Nat) : Int :=
  entries.foldl (fun acc (k, val) => if idx = k then val else acc) 0

private theorem foldl_vec16_set_get (entries : List (Nat × Int)) (acc : Vec16 Int)
    (j : Nat) (hj : j < 16) (hvalid : ∀ p ∈ entries, p.1 < 16) :
    (entries.foldl (fun (a : Vec16 Int) (p : Nat × Int) => a.set p.1 p.2) acc).get j =
    entries.foldl (fun a p => if j = p.1 then p.2 else a) (acc.get j) := by
  induction entries generalizing acc with
  | nil => rfl
  | cons p rest ih =>
    simp only [List.foldl_cons]
    have hp : p.1 < 16 := hvalid p (List.mem_cons_self ..)
    have hrest : ∀ q ∈ rest, q.1 < 16 := fun q hq => hvalid q (List.mem_cons_of_mem _ hq)
    rw [ih (acc.set p.1 p.2) hrest, Vec16.get_set_eq acc p.1 j p.2 hp hj]

private theorem vec16OfEntries_getNat (entries : List (Nat × Int))
    (j : Nat) (hj : j < 16) (hvalid : ∀ p ∈ entries, p.1 < 16) :
    (vec16OfEntries entries).getNat j = lookupEntry entries j := by
  unfold vec16OfEntries lookupEntry
  dsimp only
  set v0 := entries.foldl (fun (acc : Vec16 Int) (p : Nat × Int) => acc.set p.1 p.2) (Vec16.replicate 0)
  have hv_eq : (⟨v0.e0, v0.e1, v0.e2, v0.e3, v0.e4, v0.e5, v0.e6, v0.e7,
      v0.e8, v0.e9, v0.e10, v0.e11, v0.e12, v0.e13, v0.e14, v0.e15⟩ : Vec16I).getNat j = v0.get j := by
    cases v0; interval_cases j <;> rfl
  change (⟨v0.e0, v0.e1, v0.e2, v0.e3, v0.e4, v0.e5, v0.e6, v0.e7,
      v0.e8, v0.e9, v0.e10, v0.e11, v0.e12, v0.e13, v0.e14, v0.e15⟩ : Vec16I).getNat j = _
  rw [hv_eq, foldl_vec16_set_get entries (Vec16.replicate 0) j hj hvalid, Vec16.get_replicate]

private theorem lookupEntry_of_nodup {entries : List (Nat × Int)} {k : Nat} {v : Int}
    (hnd : (entries.map Prod.fst).Nodup) (hmem : (k, v) ∈ entries) :
    lookupEntry entries k = v := by
  unfold lookupEntry
  have hstay : ∀ (l : List (Nat × Int)) (init : Int),
      (∀ q ∈ l, k ≠ q.1) →
      l.foldl (fun acc p => if k = p.1 then p.2 else acc) init = init := by
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons q r2 ih2 =>
      intro init hnot
      simp only [List.foldl_cons]
      have hneq : k ≠ q.1 := hnot q (List.mem_cons_self ..)
      simp only [hneq, ↓reduceIte]
      exact ih2 init (fun w hw => hnot w (List.mem_cons_of_mem _ hw))
  have hgen : ∀ (l : List (Nat × Int)) (init : Int),
      (l.map Prod.fst).Nodup → (k, v) ∈ l →
      l.foldl (fun acc p => if k = p.1 then p.2 else acc) init = v := by
    intro l
    induction l with
    | nil => intro _ _ hm; cases hm
    | cons p rest ih =>
      intro init hnd' hm
      simp only [List.map_cons, List.nodup_cons] at hnd'
      simp only [List.foldl_cons]
      rcases List.mem_cons.mp hm with rfl | hrest
      · simp only [↓reduceIte]
        apply hstay rest v
        intro q hq heq
        have hq1 : q.1 ∈ rest.map Prod.fst := List.mem_map.mpr ⟨q, hq, rfl⟩
        exact hnd'.1 (heq ▸ hq1)
      · exact ih _ hnd'.2 hrest
  exact hgen entries 0 hnd hmem

private theorem lookupEntry_eq_zero {entries : List (Nat × Int)} {k : Nat}
    (hnot : k ∉ entries.map Prod.fst) :
    lookupEntry entries k = 0 := by
  unfold lookupEntry
  have hgen : ∀ (l : List (Nat × Int)) (init : Int),
      k ∉ l.map Prod.fst →
      l.foldl (fun acc p => if k = p.1 then p.2 else acc) init = init := by
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons p rest ih =>
      intro init hnot'
      simp only [List.map_cons, List.mem_cons, not_or] at hnot'
      simp only [List.foldl_cons, hnot'.1, ↓reduceIte]
      exact ih init hnot'.2
  exact hgen entries 0 hnot

private theorem list_contains_true_iff {α : Type} [DecidableEq α] (l : List α) (a : α) :
    l.contains a = true ↔ a ∈ l := by
  induction l with
  | nil => simp [List.contains, List.elem]
  | cons x xs ih =>
    change (match a == x with | true => true | false => xs.contains a) = true ↔ a ∈ x :: xs
    cases h : (a == x)
    · simp only [List.mem_cons]
      have hne : a ≠ x := fun heq => by rw [beq_iff_eq.mpr heq] at h; cases h
      constructor
      · intro hx; exact Or.inr (ih.mp hx)
      · intro hx; rcases hx with rfl | hx; exact absurd rfl hne; exact ih.mpr hx
    · simp [beq_iff_eq.mp h]

private theorem list_not_contains_true_iff {α : Type} [DecidableEq α] (l : List α) (a : α) :
    (!l.contains a) = true ↔ a ∉ l := by
  rw [← list_contains_true_iff]
  cases l.contains a <;> simp

private theorem Vec16I.getNat_add_smul2 (u q : Vec16I) (i : Nat) (hi : i < 16) :
    (Vec16I.add u (Vec16I.smul 2 q)).getNat i = u.getNat i + 2 * q.getNat i := by
  cases u; cases q; interval_cases i <;> rfl

private theorem Vec16I.getNat_sub_div2 (u v : Vec16I) (i : Nat) (hi : i < 16) :
    ((Vec16I.sub u v).divInt 2).getNat i = (u.getNat i - v.getNat i) / 2 := by
  cases u; cases v; interval_cases i <;> rfl

private theorem dot16_eq_sum16 (v : Vec16I) :
    dot16 v v = (List.range 16).foldl (fun acc i => acc + v.getNat i * v.getNat i) 0 := by
  cases v
  simp only [dot16, Vec16I.getNat, List.range, List.range.loop, List.foldl]
  ring

private theorem coordSum_eq_sum16 (v : Vec16I) :
    v.coordSum = (List.range 16).foldl (fun acc i => acc + v.getNat i) 0 := by
  cases v
  simp only [Vec16I.coordSum, Vec16I.getNat, List.range, List.range.loop, List.foldl]
  omega

/-! ### 2. Exact `rm14Weight8Supports` Combinatorial Properties (30 Supports) -/

/-- Explicit boolean support of an `RM(1,4)` codeword. -/
private def rm14Supp (a0 a1 a2 a3 a4 : Bool) : List Nat :=
  (List.range 16).filter fun i =>
    let b0 := i % 2 == 1
    let b1 := (i / 2) % 2 == 1
    let b2 := (i / 4) % 2 == 1
    let b3 := (i / 8) % 2 == 1
    xor a0 (xor (a1 && b0) (xor (a2 && b1) (xor (a3 && b2) (a4 && b3))))

private theorem rm14Bit_eq_one_iff (a0 a1 a2 a3 a4 : Bool) (i : Fin 16) :
    rm14Bit a0 a1 a2 a3 a4 i = 1 ↔ i.val ∈ rm14Supp a0 a1 a2 a3 a4 := by
  revert a0 a1 a2 a3 a4 i
  decide +kernel

private theorem rm14Codeword_getNat (a0 a1 a2 a3 a4 : Bool) (i : Nat) (hi : i < 16) :
    (rm14Codeword a0 a1 a2 a3 a4).getNat i = if i ∈ rm14Supp a0 a1 a2 a3 a4 then 1 else 0 := by
  revert a0 a1 a2 a3 a4
  interval_cases i <;> decide +kernel

private theorem rm14Weight8Supports_len : rm14Weight8Supports.length = 30 := by
  decide +kernel

private theorem rm14Weight8Supports_nodup : rm14Weight8Supports.Nodup := by
  decide +kernel

private theorem rm14Weight8Supports_valid :
    rm14Weight8Supports.all (fun sup =>
      (sup.length == 8) &&
      (sup.all (fun i => decide (i < 16))) &&
      (List.Pairwise (· < ·) sup |> decide)) = true := by
  decide +kernel

private theorem rm14Weight8Supports_mem_iff (sup : List Nat) :
    sup ∈ rm14Weight8Supports ↔
      ∃ a0 a1 a2 a3 a4 : Bool, (a1 || a2 || a3 || a4) = true ∧ sup = rm14Supp a0 a1 a2 a3 a4 := by
  constructor
  · intro hmem
    -- Finite check over all 30 elements of rm14Weight8Supports
    have hall : rm14Weight8Supports.all (fun s =>
        [false, true].any fun a0 =>
        [false, true].any fun a1 =>
        [false, true].any fun a2 =>
        [false, true].any fun a3 =>
        [false, true].any fun a4 =>
          (a1 || a2 || a3 || a4) && (s == rm14Supp a0 a1 a2 a3 a4)) = true := by
      decide +kernel
    have hs := List.all_eq_true.mp hall sup hmem
    simp only [List.any_eq_true, List.mem_cons, List.not_mem_nil, or_false,
               Bool.and_eq_true, beq_iff_eq] at hs
    rcases hs with ⟨a0, _, a1, _, a2, _, a3, _, a4, _, hne, heq⟩
    exact ⟨a0, a1, a2, a3, a4, hne, heq⟩
  · rintro ⟨a0, a1, a2, a3, a4, hne, rfl⟩
    have hall : ∀ b0 b1 b2 b3 b4 : Bool,
        (b1 || b2 || b3 || b4) = true → rm14Supp b0 b1 b2 b3 b4 ∈ rm14Weight8Supports := by
      decide +kernel
    exact hall a0 a1 a2 a3 a4 hne

private theorem rm14Weight8Supports_outers_len :
    rm14Weight8Supports.all (fun sup => ((List.range 16).filter (fun p => !sup.contains p)).length == 8) = true := by
  decide +kernel

private theorem sup_eq_eight {sup : List Nat} (hs : sup ∈ rm14Weight8Supports) :
    ∃ s0 s1 s2 s3 s4 s5 s6 s7 : Nat,
      sup = [s0, s1, s2, s3, s4, s5, s6, s7] ∧
      s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16 := by
  have h := List.all_eq_true.mp rm14Weight8Supports_valid sup hs
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true] at h
  rcases h with ⟨⟨hlen, hlt⟩, hpw⟩
  match sup, hlen with
  | [s0, s1, s2, s3, s4, s5, s6, s7], _ =>
    simp only [List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false,
               forall_eq_or_imp, forall_eq] at hpw
    have h7 : s7 < 16 := hlt s7 (by simp)
    exact ⟨s0, s1, s2, s3, s4, s5, s6, s7, rfl,
      hpw.1.1, hpw.2.1.1, hpw.2.2.1.1, hpw.2.2.2.1.1,
      hpw.2.2.2.2.1.1, hpw.2.2.2.2.2.1.1, hpw.2.2.2.2.2.2.1, h7⟩

/-! ### 3. Public Definitional Twins of `mkSignsR8` / `mkSignsR12` on Length-8 Lists -/

private def bitSign (b k : Nat) : Int :=
  if (b / (2 ^ k)) % 2 == 1 then -1 else 1

private def entriesR8 (b : Nat) (s0 s1 s2 s3 s4 s5 s6 s7 : Nat) : List (Nat × Int) :=
  let st1 := bitSign b 0
  let st2 := bitSign b 1
  let st3 := bitSign b 2
  let st4 := bitSign b 3
  let st5 := bitSign b 4
  let st6 := bitSign b 5
  let p := (((((1 * st1) * st2) * st3) * st4) * st5) * st6
  [(s7, p), (s6, st6), (s5, st5), (s4, st4), (s3, st3), (s2, st2), (s1, st1), (s0, 1)]

private def entriesR12 (b : Nat) (s0 s1 s2 s3 s4 s5 s6 s7 : Nat) : List (Nat × Int) :=
  let st0 := bitSign b 0
  let st1 := bitSign b 1
  let st2 := bitSign b 2
  let st3 := bitSign b 3
  let st4 := bitSign b 4
  let st5 := bitSign b 5
  let st6 := bitSign b 6
  let p := ((((((1 * st0) * st1) * st2) * st3) * st4) * st5) * st6
  [(s7, -p), (s6, st6), (s5, st5), (s4, st4), (s3, st3), (s2, st2), (s1, st1), (s0, st0)]

private def bw16R8Pairs : List Vec16I :=
  (List.range 16).flatMap fun i =>
    (List.range 16).flatMap fun j =>
      if decide (i < j) then
        [vec16OfEntries [(i, 2), (j, 2)], vec16OfEntries [(i, 2), (j, -2)]]
      else []

private def bw16R8W8Pub : List Vec16I :=
  rm14Weight8Supports.flatMap fun sup =>
    match sup with
    | [s0, s1, s2, s3, s4, s5, s6, s7] =>
      (List.range 64).map fun b => vec16OfEntries (entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7)
    | _ => []

private def bw16R12Pub : List Vec16I :=
  rm14Weight8Supports.flatMap fun sup =>
    match sup with
    | [s0, s1, s2, s3, s4, s5, s6, s7] =>
      let outers := (List.range 16).filter (fun p => !([s0, s1, s2, s3, s4, s5, s6, s7].contains p))
      outers.flatMap fun pOut =>
        (List.range 128).map fun b =>
          vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7)
    | _ => []

private theorem bw16R8Half_eq_pub : bw16R8Half = bw16R8Pairs ++ bw16R8W8Pub := by
  unfold bw16R8Half bw16R8Pairs bw16R8W8Pub
  apply congrArg (List.append _)
  apply List.flatMap_congr
  intro sup hs
  rcases sup_eq_eight hs with ⟨s0, s1, s2, s3, s4, s5, s6, s7, rfl, _⟩
  rfl

private theorem bw16R12Half_eq_pub : bw16R12Half = bw16R12Pub := by
  unfold bw16R12Half bw16R12Pub
  apply List.flatMap_congr
  intro sup hs
  rcases sup_eq_eight hs with ⟨s0, s1, s2, s3, s4, s5, s6, s7, rfl, _⟩
  rfl

/-! ### 4. Bit-Sign Arithmetic & Vector Coordinate Characterization -/

private theorem bitSign_eq_one_or_neg_one (b k : Nat) :
    bitSign b k = 1 ∨ bitSign b k = -1 := by
  unfold bitSign
  split <;> simp

private theorem bitSign_sq (b k : Nat) : bitSign b k * bitSign b k = 1 := by
  rcases bitSign_eq_one_or_neg_one b k with h | h <;> rw [h] <;> norm_num

private theorem sign_prod_sq {x y : Int} (hx : x = 1 ∨ x = -1) (hy : y = 1 ∨ y = -1) :
    x * y = 1 ∨ x * y = -1 := by
  rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> simp

private theorem neg_one_count_parity (s0 s1 s2 s3 s4 s5 s6 s7 : Int)
    (h0 : s0 = 1 ∨ s0 = -1) (h1 : s1 = 1 ∨ s1 = -1) (h2 : s2 = 1 ∨ s2 = -1)
    (h3 : s3 = 1 ∨ s3 = -1) (h4 : s4 = 1 ∨ s4 = -1) (h5 : s5 = 1 ∨ s5 = -1)
    (h6 : s6 = 1 ∨ s6 = -1) (h7 : s7 = 1 ∨ s7 = -1) :
    ((s0 - 1) / 2 + (s1 - 1) / 2 + (s2 - 1) / 2 + (s3 - 1) / 2 +
     (s4 - 1) / 2 + (s5 - 1) / 2 + (s6 - 1) / 2 + (s7 - 1) / 2) % 2 =
      if s0 * s1 * s2 * s3 * s4 * s5 * s6 * s7 = 1 then 0 else 1 := by
  rcases h0 with rfl | rfl <;> rcases h1 with rfl | rfl <;>
  rcases h2 with rfl | rfl <;> rcases h3 with rfl | rfl <;>
  rcases h4 with rfl | rfl <;> rcases h5 with rfl | rfl <;>
  rcases h6 with rfl | rfl <;> rcases h7 with rfl | rfl <;> decide

private theorem sum_range16_eq_of_support {f : Nat → Int} (l : List Nat)
    (hl_nd : l.Nodup) (hl_lt : ∀ i ∈ l, i < 16)
    (hzero : ∀ i, i < 16 → i ∉ l → f i = 0) :
    (List.range 16).foldl (fun acc i => acc + f i) 0 =
    l.foldl (fun acc i => acc + f i) 0 := by
  -- Prove via Finset/list sum? Keep zero-Finset: foldl over any subset of range 16!
  have hfold_add : ∀ (xs : List Nat) (init : Int),
      xs.foldl (fun acc i => acc + f i) init = init + xs.foldl (fun acc i => acc + f i) 0 := by
    intro xs
    induction xs with
    | nil => intro init; simp only [List.foldl_nil]; omega
    | cons x rest ih =>
      intro init
      simp only [List.foldl_cons, Int.zero_add]
      rw [ih (init + f x), ih (f x)]
      omega
  have hsum_sub : ∀ (xs ys : List Nat), xs.Nodup → ys.Nodup →
      (∀ y ∈ ys, y ∈ xs) → (∀ x ∈ xs, x ∉ ys → f x = 0) →
      xs.foldl (fun acc i => acc + f i) 0 = ys.foldl (fun acc i => acc + f i) 0 := by
    intro xs
    induction xs with
    | nil =>
      intro ys _ _ hsub _
      cases ys with
      | nil => rfl
      | cons y _ => exact absurd (hsub y (List.mem_cons_self ..)) (by simp)
    | cons x rest ih =>
      intro ys hnd_x hnd_y hsub hz
      simp only [List.nodup_cons] at hnd_x
      simp only [List.foldl_cons, Int.zero_add]
      rw [hfold_add rest (f x)]
      by_cases hx : x ∈ ys
      · -- remove x from ys using List.erase
        have hperm_sum : ∀ (zs : List Nat), zs.Nodup → x ∈ zs →
            zs.foldl (fun acc i => acc + f i) 0 =
              f x + (zs.erase x).foldl (fun acc i => acc + f i) 0 := by
          intro zs
          induction zs with
          | nil => intro _ h; cases h
          | cons z r2 ih2 =>
            intro hnd_z hmem
            simp only [List.nodup_cons] at hnd_z
            simp only [List.foldl_cons, Int.zero_add]
            by_cases hzx : z = x
            · subst hzx
              rw [List.erase_cons_head, hfold_add r2 (f z)]
            · have hbe : (z == x) = false := beq_false_of_ne hzx
              simp only [List.erase_cons, hbe, Bool.false_eq_true, ↓reduceIte, List.foldl_cons, Int.zero_add]
              have hmem' : x ∈ r2 := by
                rcases List.mem_cons.mp hmem with rfl | hr
                · exact absurd rfl hzx
                · exact hr
              rw [hfold_add r2 (f z), hfold_add (r2.erase x) (f z), ih2 hnd_z.2 hmem']
              omega
        rw [hperm_sum ys hnd_y hx]
        congr 1
        apply ih (ys.erase x) hnd_x.2 (List.Nodup.erase x hnd_y)
        · intro y hy
          have hy_ne : y ≠ x := fun heq => by
            subst heq
            exact (List.Nodup.not_mem_erase hnd_y) hy
          have hy_ys : y ∈ ys := List.mem_of_mem_erase hy
          rcases List.mem_cons.mp (hsub y hy_ys) with rfl | hrest
          · exact absurd rfl hy_ne
          · exact hrest
        · intro r hr hnot
          apply hz r (List.mem_cons_of_mem _ hr)
          intro hry
          have hrx : r ≠ x := fun heq => hnd_x.1 (heq ▸ hr)
          exact hnot ((List.mem_erase_of_ne hrx).mpr hry)
      · have hfx : f x = 0 := hz x (List.mem_cons_self ..) hx
        rw [hfx, Int.zero_add]
        apply ih ys hnd_x.2 hnd_y
        · intro y hy
          rcases List.mem_cons.mp (hsub y hy) with rfl | hr
          · exact absurd hy hx
          · exact hr
        · intro r hr hnot
          exact hz r (List.mem_cons_of_mem _ hr) hnot
  apply hsum_sub (List.range 16) l List.nodup_range hl_nd
  · intro y hy; exact List.mem_range.mpr (hl_lt y hy)
  · intro x hx hnot; exact hzero x (List.mem_range.mp hx) hnot

private theorem bits_unique_of_eq {n b1 b2 : Nat} (hb1 : b1 < 2 ^ n) (hb2 : b2 < 2 ^ n)
    (h : ∀ k, k < n → (b1 / (2 ^ k)) % 2 = (b2 / (2 ^ k)) % 2) : b1 = b2 := by
  induction n generalizing b1 b2 with
  | zero => simp at hb1 hb2; omega
  | succ m ih =>
    have h0 := h 0 (Nat.zero_lt_succ m)
    simp only [Nat.pow_zero, Nat.div_one] at h0
    have hdiv : b1 / 2 = b2 / 2 := by
      apply ih (b1 := b1 / 2) (b2 := b2 / 2)
      · rw [Nat.pow_succ] at hb1; omega
      · rw [Nat.pow_succ] at hb2; omega
      · intro k hk
        have hk' := h (k + 1) (Nat.add_lt_add_right hk 1)
        rw [Nat.pow_succ', ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul] at hk'
        exact hk'
    omega

private theorem bitSign_eq_iff (b1 b2 k : Nat) :
    bitSign b1 k = bitSign b2 k ↔ (b1 / (2 ^ k)) % 2 = (b2 / (2 ^ k)) % 2 := by
  unfold bitSign
  have h1 : (b1 / 2 ^ k) % 2 < 2 := Nat.mod_lt _ (by omega)
  have h2 : (b2 / 2 ^ k) % 2 < 2 := Nat.mod_lt _ (by omega)
  by_cases c1 : (b1 / 2 ^ k) % 2 = 1 <;> by_cases c2 : (b2 / 2 ^ k) % 2 = 1 <;>
    simp [c1, c2] <;> omega

/-! ### 5. Exact Length, Membership, Norm², `InBW16`, `Nodup`, and Sign-Disjointness of `bw16R8Half` -/

private theorem bw16R8Pairs_len : bw16R8Pairs.length = 240 := by
  decide +kernel

private theorem bw16R8W8Pub_len : bw16R8W8Pub.length = 1920 := by
  unfold bw16R8W8Pub
  rw [List.length_flatMap]
  have hmap : rm14Weight8Supports.map (fun sup =>
      (match sup with
      | [s0, s1, s2, s3, s4, s5, s6, s7] =>
        (List.range 64).map fun b => vec16OfEntries (entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7)
      | _ => []).length) = rm14Weight8Supports.map (fun _ => 64) := by
    apply List.map_congr_left
    intro sup hs
    rcases sup_eq_eight hs with ⟨s0, s1, s2, s3, s4, s5, s6, s7, rfl, _⟩
    simp [List.length_map, List.length_range]
  rw [hmap]
  have hsum : (rm14Weight8Supports.map (fun _ => 64)).sum = 1920 := by decide +kernel
  exact hsum

private theorem bw16R8Half_len : bw16R8Half.length = 2160 := by
  rw [bw16R8Half_eq_pub, List.length_append, bw16R8Pairs_len, bw16R8W8Pub_len]

private theorem bw16R12Half_len : bw16R12Half.length = 30720 := by
  rw [bw16R12Half_eq_pub]
  unfold bw16R12Pub
  rw [List.length_flatMap]
  have hmap : rm14Weight8Supports.map (fun sup =>
      (match sup with
      | [s0, s1, s2, s3, s4, s5, s6, s7] =>
        let outers := (List.range 16).filter (fun p => !([s0, s1, s2, s3, s4, s5, s6, s7].contains p))
        outers.flatMap fun pOut =>
          (List.range 128).map fun b =>
            vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7)
      | _ => []).length) = rm14Weight8Supports.map (fun _ => 1024) := by
    apply List.map_congr_left
    intro sup hs
    have hout := List.all_eq_true.mp rm14Weight8Supports_outers_len sup hs
    simp only [beq_iff_eq] at hout
    rcases sup_eq_eight hs with ⟨s0, s1, s2, s3, s4, s5, s6, s7, rfl, _⟩
    dsimp only
    rw [List.length_flatMap]
    have hm2 : (((List.range 16).filter (fun p => !([s0, s1, s2, s3, s4, s5, s6, s7].contains p))).map
        (fun pOut => ((List.range 128).map fun b =>
          vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7)).length)) =
        (((List.range 16).filter (fun p => !([s0, s1, s2, s3, s4, s5, s6, s7].contains p))).map (fun _ => 128)) := by
      apply List.map_congr_left
      intro pOut _
      simp [List.length_map, List.length_range]
    have hsc : ∀ (l : List Nat) (c : Nat), (l.map (fun _ => c)).sum = l.length * c := by
      intro l c; induction l with | nil => simp | cons _ r ih => simp [Nat.succ_mul, Nat.add_comm]
    rw [hm2, hsc, hout]
  rw [hmap]
  have hsum : (rm14Weight8Supports.map (fun _ => 1024)).sum = 30720 := by decide +kernel
  exact hsum

private theorem bw16R8Pairs_all_bw16_norm8 :
    bw16R8Pairs.all (fun v => isInBW16 v && (dot16 v v == 8)) = true := by
  decide +kernel

private theorem bw16R8Pairs_nodup : bw16R8Pairs.Nodup := by
  decide +kernel

private theorem bw16R8Pairs_sign_disjoint :
    bw16R8Pairs.all (fun v => !bw16R8Pairs.contains (Vec16I.neg v)) = true := by
  decide +kernel

private theorem bw16R8Pairs_all_even :
    bw16R8Pairs.all (fun v =>
      (List.range 16).all (fun i => v.getNat i % 2 == 0)) = true := by
  decide +kernel

private theorem pairwise_eight_of_ord {s0 s1 s2 s3 s4 s5 s6 s7 : Nat}
    (hord : s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16) :
    List.Pairwise (· < ·) [s0, s1, s2, s3, s4, s5, s6, s7] := by
  rcases hord with ⟨h01, h12, h23, h34, h45, h56, h67, _⟩
  simp only [List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false,
    forall_eq_or_imp, forall_eq, List.Pairwise.nil, and_true]
  refine ⟨⟨h01, by omega, by omega, by omega, by omega, by omega, by omega⟩,
          ⟨h12, by omega, by omega, by omega, by omega, by omega⟩,
          ⟨h23, by omega, by omega, by omega, by omega⟩,
          ⟨h34, by omega, by omega, by omega⟩,
          ⟨h45, by omega, by omega⟩,
          ⟨h56, by omega⟩, h67, fun _ h => False.elim h⟩

private theorem nodup_eight_of_ord {s0 s1 s2 s3 s4 s5 s6 s7 : Nat}
    (hord : s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16) :
    ([s0, s1, s2, s3, s4, s5, s6, s7] : List Nat).Nodup :=
  (pairwise_eight_of_ord hord).imp (fun h => Nat.ne_of_lt h)

private theorem nodup_eight_rev_of_ord {s0 s1 s2 s3 s4 s5 s6 s7 : Nat}
    (hord : s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16) :
    ([s7, s6, s5, s4, s3, s2, s1, s0] : List Nat).Nodup :=
  List.nodup_reverse.mpr (nodup_eight_of_ord hord)

/-- Coordinate formula for an `R₈` weight-8 vector. -/
private theorem vec_r8w8_coords (b s0 s1 s2 s3 s4 s5 s6 s7 : Nat)
    (hord : s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16) :
    let v := vec16OfEntries (entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7)
    let st1 := bitSign b 0; let st2 := bitSign b 1; let st3 := bitSign b 2
    let st4 := bitSign b 3; let st5 := bitSign b 4; let st6 := bitSign b 5
    let p := (((((1 * st1) * st2) * st3) * st4) * st5) * st6
    v.getNat s0 = 1 ∧ v.getNat s1 = st1 ∧ v.getNat s2 = st2 ∧ v.getNat s3 = st3 ∧
    v.getNat s4 = st4 ∧ v.getNat s5 = st5 ∧ v.getNat s6 = st6 ∧ v.getNat s7 = p ∧
    (∀ k, k < 16 → k ∉ [s0, s1, s2, s3, s4, s5, s6, s7] → v.getNat k = 0) := by
  have hnd : ((entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7).map Prod.fst).Nodup :=
    nodup_eight_rev_of_ord hord
  rcases hord with ⟨h01, h12, h23, h34, h45, h56, h67, h7lt⟩
  have hval : ∀ q ∈ entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7, q.1 < 16 := by
    intro q hq
    simp only [entriesR8, List.mem_cons, List.not_mem_nil, or_false] at hq
    rcases hq with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR8])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR8])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR8])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR8])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR8])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR8])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR8])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR8])
  · intro k hk hnot
    rw [vec16OfEntries_getNat _ _ hk hval]
    apply lookupEntry_eq_zero
    simp only [entriesR8, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false]
    simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hnot
    rcases hnot with ⟨n0, n1, n2, n3, n4, n5, n6, n7⟩
    omega

/-- Coordinate formula for an `R₁₂` vector. -/
private theorem vec_r12_coords (pOut b s0 s1 s2 s3 s4 s5 s6 s7 : Nat)
    (hpOut_lt : pOut < 16)
    (hpOut_not : pOut ∉ [s0, s1, s2, s3, s4, s5, s6, s7])
    (hord : s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16) :
    let v := vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7)
    let st0 := bitSign b 0; let st1 := bitSign b 1; let st2 := bitSign b 2
    let st3 := bitSign b 3; let st4 := bitSign b 4; let st5 := bitSign b 5; let st6 := bitSign b 6
    let p := ((((((1 * st0) * st1) * st2) * st3) * st4) * st5) * st6
    v.getNat pOut = 2 ∧
    v.getNat s0 = st0 ∧ v.getNat s1 = st1 ∧ v.getNat s2 = st2 ∧ v.getNat s3 = st3 ∧
    v.getNat s4 = st4 ∧ v.getNat s5 = st5 ∧ v.getNat s6 = st6 ∧ v.getNat s7 = -p ∧
    (∀ k, k < 16 → k ≠ pOut → k ∉ [s0, s1, s2, s3, s4, s5, s6, s7] → v.getNat k = 0) := by
  have hnd_rev := nodup_eight_rev_of_ord hord
  rcases hord with ⟨h01, h12, h23, h34, h45, h56, h67, h7lt⟩
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hpOut_not
  rcases hpOut_not with ⟨p0, p1, p2, p3, p4, p5, p6, p7⟩
  have hval : ∀ q ∈ (pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7, q.1 < 16 := by
    intro q hq
    simp only [entriesR12, List.mem_cons, List.not_mem_nil, or_false] at hq
    rcases hq with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
  have hnd : (((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7).map Prod.fst).Nodup := by
    simp only [entriesR12, List.map_cons, List.map_nil]
    rw [List.nodup_cons]
    refine ⟨?_, hnd_rev⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false, not_or]
    exact ⟨p7, p6, p5, p4, p3, p2, p1, p0⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [vec16OfEntries_getNat _ _ hpOut_lt hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR12])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR12])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR12])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR12])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR12])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR12])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR12])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR12])
  · rw [vec16OfEntries_getNat _ _ (by omega) hval]
    exact lookupEntry_of_nodup hnd (by simp [entriesR12])
  · intro k hk hkp hnot
    rw [vec16OfEntries_getNat _ _ hk hval]
    apply lookupEntry_eq_zero
    simp only [entriesR12, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false]
    simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hnot
    rcases hnot with ⟨n0, n1, n2, n3, n4, n5, n6, n7⟩
    omega

private theorem inBW16_of_coords_r8w8 {v : Vec16I} {sup : List Nat}
    (hs : sup ∈ rm14Weight8Supports)
    {s0 s1 s2 s3 s4 s5 s6 s7 : Nat} (hsup : sup = [s0, s1, s2, s3, s4, s5, s6, s7])
    (hord : s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16)
    (hsgn : (v.getNat s0 = 1 ∨ v.getNat s0 = -1) ∧
            (v.getNat s1 = 1 ∨ v.getNat s1 = -1) ∧
            (v.getNat s2 = 1 ∨ v.getNat s2 = -1) ∧
            (v.getNat s3 = 1 ∨ v.getNat s3 = -1) ∧
            (v.getNat s4 = 1 ∨ v.getNat s4 = -1) ∧
            (v.getNat s5 = 1 ∨ v.getNat s5 = -1) ∧
            (v.getNat s6 = 1 ∨ v.getNat s6 = -1) ∧
            (v.getNat s7 = 1 ∨ v.getNat s7 = -1))
    (hprod : v.getNat s0 * v.getNat s1 * v.getNat s2 * v.getNat s3 *
             v.getNat s4 * v.getNat s5 * v.getNat s6 * v.getNat s7 = 1)
    (hzero : ∀ k, k < 16 → k ∉ sup → v.getNat k = 0) :
    InBW16 v ∧ dot16 v v = 8 := by
  rcases (rm14Weight8Supports_mem_iff sup).mp hs with ⟨a0, a1, a2, a3, a4, _, hsupEq⟩
  let c := rm14Codeword a0 a1 a2 a3 a4
  let q := (Vec16I.sub v c).divInt 2
  have hnd : sup.Nodup := hsup ▸ nodup_eight_of_ord hord
  rcases hord with ⟨h01, h12, h23, h34, h45, h56, h67, h7lt⟩
  have hlt : ∀ i ∈ sup, i < 16 := by
    rw [hsup]; intro i hi; simp only [List.mem_cons, List.not_mem_nil, or_false] at hi; omega
  have hq_coord : ∀ i, i < 16 →
      q.getNat i = if i ∈ sup then (v.getNat i - 1) / 2 else 0 := by
    intro i hi
    have hc := rm14Codeword_getNat a0 a1 a2 a3 a4 i hi
    rw [← hsupEq] at hc
    have hq_def : q.getNat i = (v.getNat i - c.getNat i) / 2 := Vec16I.getNat_sub_div2 v c i hi
    rw [hq_def, hc]
    by_cases hmem : i ∈ sup
    · simp [hmem]
    · simp [hmem, hzero i hi hmem]
  have hv_eq : v = Vec16I.add c (Vec16I.smul 2 q) := by
    apply Vec16I.ext_getNat
    intro i hi
    have hc := rm14Codeword_getNat a0 a1 a2 a3 a4 i hi
    rw [← hsupEq] at hc
    rw [Vec16I.getNat_add_smul2 c q i hi, hc, hq_coord i hi]
    by_cases hmem : i ∈ sup
    · simp only [hmem, ↓reduceIte]
      rw [hsup] at hmem
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · rcases hsgn.1 with h | h <;> rw [h] <;> decide
      · rcases hsgn.2.1 with h | h <;> rw [h] <;> decide
      · rcases hsgn.2.2.1 with h | h <;> rw [h] <;> decide
      · rcases hsgn.2.2.2.1 with h | h <;> rw [h] <;> decide
      · rcases hsgn.2.2.2.2.1 with h | h <;> rw [h] <;> decide
      · rcases hsgn.2.2.2.2.2.1 with h | h <;> rw [h] <;> decide
      · rcases hsgn.2.2.2.2.2.2.1 with h | h <;> rw [h] <;> decide
      · rcases hsgn.2.2.2.2.2.2.2 with h | h <;> rw [h] <;> decide
    · simp [hmem, hzero i hi hmem]
  have hq_sum : q.coordSum % 2 = 0 := by
    rw [coordSum_eq_sum16]
    rw [sum_range16_eq_of_support sup hnd hlt (fun i hi hnot => by rw [hq_coord i hi]; simp [hnot])]
    rw [hsup]
    simp only [List.foldl_cons, List.foldl_nil, Int.zero_add]
    have hq0 := hq_coord s0 (by omega); have hq1 := hq_coord s1 (by omega)
    have hq2 := hq_coord s2 (by omega); have hq3 := hq_coord s3 (by omega)
    have hq4 := hq_coord s4 (by omega); have hq5 := hq_coord s5 (by omega)
    have hq6 := hq_coord s6 (by omega); have hq7 := hq_coord s7 (by omega)
    simp only [hsup, List.mem_cons, true_or, or_true, ↓reduceIte] at hq0 hq1 hq2 hq3 hq4 hq5 hq6 hq7
    rw [hq0, hq1, hq2, hq3, hq4, hq5, hq6, hq7]
    have hp := neg_one_count_parity (v.getNat s0) (v.getNat s1) (v.getNat s2) (v.getNat s3)
      (v.getNat s4) (v.getNat s5) (v.getNat s6) (v.getNat s7)
      hsgn.1 hsgn.2.1 hsgn.2.2.1 hsgn.2.2.2.1 hsgn.2.2.2.2.1 hsgn.2.2.2.2.2.1 hsgn.2.2.2.2.2.2.1 hsgn.2.2.2.2.2.2.2
    rw [hprod] at hp
    simpa using hp
  constructor
  · refine ⟨a0, a1, a2, a3, a4, q, ⟨q.coordSum / 2, ?_⟩, hv_eq⟩
    have hdiv := Int.mul_ediv_add_emod q.coordSum 2
    omega
  · rw [dot16_eq_sum16]
    rw [sum_range16_eq_of_support sup hnd hlt (fun i hi hnot => by rw [hzero i hi hnot]; rfl)]
    rw [hsup]
    simp only [List.foldl_cons, List.foldl_nil, Int.zero_add]
    rcases hsgn.1 with h0 | h0 <;> rcases hsgn.2.1 with h1 | h1 <;>
    rcases hsgn.2.2.1 with h2 | h2 <;> rcases hsgn.2.2.2.1 with h3 | h3 <;>
    rcases hsgn.2.2.2.2.1 with h4 | h4 <;> rcases hsgn.2.2.2.2.2.1 with h5 | h5 <;>
    rcases hsgn.2.2.2.2.2.2.1 with h6 | h6 <;> rcases hsgn.2.2.2.2.2.2.2 with h7 | h7 <;>
    simp [h0, h1, h2, h3, h4, h5, h6, h7]

private theorem inBW16_of_coords_r12 {v : Vec16I} {sup : List Nat} {pOut : Nat}
    (hs : sup ∈ rm14Weight8Supports)
    {s0 s1 s2 s3 s4 s5 s6 s7 : Nat} (hsup : sup = [s0, s1, s2, s3, s4, s5, s6, s7])
    (hord : s0 < s1 ∧ s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5 ∧ s5 < s6 ∧ s6 < s7 ∧ s7 < 16)
    (hpOut_lt : pOut < 16) (hpOut_not : pOut ∉ sup)
    (hpOut_val : v.getNat pOut = 2)
    (hsgn : (v.getNat s0 = 1 ∨ v.getNat s0 = -1) ∧
            (v.getNat s1 = 1 ∨ v.getNat s1 = -1) ∧
            (v.getNat s2 = 1 ∨ v.getNat s2 = -1) ∧
            (v.getNat s3 = 1 ∨ v.getNat s3 = -1) ∧
            (v.getNat s4 = 1 ∨ v.getNat s4 = -1) ∧
            (v.getNat s5 = 1 ∨ v.getNat s5 = -1) ∧
            (v.getNat s6 = 1 ∨ v.getNat s6 = -1) ∧
            (v.getNat s7 = 1 ∨ v.getNat s7 = -1))
    (hprod : v.getNat s0 * v.getNat s1 * v.getNat s2 * v.getNat s3 *
             v.getNat s4 * v.getNat s5 * v.getNat s6 * v.getNat s7 = -1)
    (hzero : ∀ k, k < 16 → k ≠ pOut → k ∉ sup → v.getNat k = 0) :
    InBW16 v ∧ dot16 v v = 12 := by
  rcases (rm14Weight8Supports_mem_iff sup).mp hs with ⟨a0, a1, a2, a3, a4, _, hsupEq⟩
  let c := rm14Codeword a0 a1 a2 a3 a4
  let q := (Vec16I.sub v c).divInt 2
  have hnd : (pOut :: sup).Nodup := List.nodup_cons.mpr ⟨hpOut_not, hsup ▸ nodup_eight_of_ord hord⟩
  rcases hord with ⟨h01, h12, h23, h34, h45, h56, h67, h7lt⟩
  have hlt : ∀ i ∈ pOut :: sup, i < 16 := by
    intro i hi
    rcases List.mem_cons.mp hi with rfl | h2
    · exact hpOut_lt
    · rw [hsup] at h2; simp only [List.mem_cons, List.not_mem_nil, or_false] at h2; omega
  have hq_coord : ∀ i, i < 16 →
      q.getNat i = if i = pOut then 1 else if i ∈ sup then (v.getNat i - 1) / 2 else 0 := by
    intro i hi
    have hc := rm14Codeword_getNat a0 a1 a2 a3 a4 i hi
    rw [← hsupEq] at hc
    have hq_def : q.getNat i = (v.getNat i - c.getNat i) / 2 := Vec16I.getNat_sub_div2 v c i hi
    rw [hq_def, hc]
    by_cases hpe : i = pOut
    · subst hpe; simp [hpOut_not, hpOut_val]
    · simp only [hpe, ↓reduceIte]
      by_cases hmem : i ∈ sup
      · simp [hmem]
      · simp [hmem, hzero i hi hpe hmem]
  have hv_eq : v = Vec16I.add c (Vec16I.smul 2 q) := by
    apply Vec16I.ext_getNat
    intro i hi
    have hc := rm14Codeword_getNat a0 a1 a2 a3 a4 i hi
    rw [← hsupEq] at hc
    rw [Vec16I.getNat_add_smul2 c q i hi, hc, hq_coord i hi]
    by_cases hpe : i = pOut
    · subst hpe; simp [hpOut_not, hpOut_val]
    · simp only [hpe, ↓reduceIte]
      by_cases hmem : i ∈ sup
      · simp only [hmem, ↓reduceIte]
        rw [hsup] at hmem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
        rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · rcases hsgn.1 with h | h <;> rw [h] <;> decide
        · rcases hsgn.2.1 with h | h <;> rw [h] <;> decide
        · rcases hsgn.2.2.1 with h | h <;> rw [h] <;> decide
        · rcases hsgn.2.2.2.1 with h | h <;> rw [h] <;> decide
        · rcases hsgn.2.2.2.2.1 with h | h <;> rw [h] <;> decide
        · rcases hsgn.2.2.2.2.2.1 with h | h <;> rw [h] <;> decide
        · rcases hsgn.2.2.2.2.2.2.1 with h | h <;> rw [h] <;> decide
        · rcases hsgn.2.2.2.2.2.2.2 with h | h <;> rw [h] <;> decide
      · simp [hmem, hzero i hi hpe hmem]
  have hq_sum : q.coordSum % 2 = 0 := by
    rw [coordSum_eq_sum16]
    rw [sum_range16_eq_of_support (pOut :: sup) hnd hlt (fun i hi hnot => by
      simp only [List.mem_cons, not_or] at hnot
      rw [hq_coord i hi]; simp [hnot.1, hnot.2])]
    rw [hsup]
    simp only [List.foldl_cons, List.foldl_nil, Int.zero_add]
    have hqp := hq_coord pOut hpOut_lt
    simp only [↓reduceIte] at hqp
    have hne : ∀ k ∈ [s0, s1, s2, s3, s4, s5, s6, s7], k ≠ pOut := fun k hk heq =>
      hpOut_not (hsup ▸ heq ▸ hk)
    have hq0 := hq_coord s0 (by omega); have hq1 := hq_coord s1 (by omega)
    have hq2 := hq_coord s2 (by omega); have hq3 := hq_coord s3 (by omega)
    have hq4 := hq_coord s4 (by omega); have hq5 := hq_coord s5 (by omega)
    have hq6 := hq_coord s6 (by omega); have hq7 := hq_coord s7 (by omega)
    simp only [hsup, hne s0 (by simp), hne s1 (by simp), hne s2 (by simp), hne s3 (by simp),
      hne s4 (by simp), hne s5 (by simp), hne s6 (by simp), hne s7 (by simp),
      List.mem_cons, true_or, or_true, ↓reduceIte] at hq0 hq1 hq2 hq3 hq4 hq5 hq6 hq7
    rw [hqp, hq0, hq1, hq2, hq3, hq4, hq5, hq6, hq7]
    have hp := neg_one_count_parity (v.getNat s0) (v.getNat s1) (v.getNat s2) (v.getNat s3)
      (v.getNat s4) (v.getNat s5) (v.getNat s6) (v.getNat s7)
      hsgn.1 hsgn.2.1 hsgn.2.2.1 hsgn.2.2.2.1 hsgn.2.2.2.2.1 hsgn.2.2.2.2.2.1 hsgn.2.2.2.2.2.2.1 hsgn.2.2.2.2.2.2.2
    rw [hprod] at hp
    simp only [show ((-1 : Int) = 1) = False by decide, ↓reduceIte] at hp
    omega
  constructor
  · refine ⟨a0, a1, a2, a3, a4, q, ⟨q.coordSum / 2, ?_⟩, hv_eq⟩
    have hdiv := Int.mul_ediv_add_emod q.coordSum 2
    omega
  · rw [dot16_eq_sum16]
    rw [sum_range16_eq_of_support (pOut :: sup) hnd hlt (fun i hi hnot => by
      simp only [List.mem_cons, not_or] at hnot
      rw [hzero i hi hnot.1 hnot.2]; rfl)]
    rw [hsup]
    simp only [List.foldl_cons, List.foldl_nil, Int.zero_add, hpOut_val]
    rcases hsgn.1 with h0 | h0 <;> rcases hsgn.2.1 with h1 | h1 <;>
    rcases hsgn.2.2.1 with h2 | h2 <;> rcases hsgn.2.2.2.1 with h3 | h3 <;>
    rcases hsgn.2.2.2.2.1 with h4 | h4 <;> rcases hsgn.2.2.2.2.2.1 with h5 | h5 <;>
    rcases hsgn.2.2.2.2.2.2.1 with h6 | h6 <;> rcases hsgn.2.2.2.2.2.2.2 with h7 | h7 <;>
    simp [h0, h1, h2, h3, h4, h5, h6, h7]

private theorem bw16R8W8Pub_mem_props {v : Vec16I} (hv : v ∈ bw16R8W8Pub) :
    InBW16 v ∧ dot16 v v = 8 ∧
    (∃ sup ∈ rm14Weight8Supports, ∃ b < 64,
      (∀ k, k < 16 → (v.getNat k % 2 ≠ 0 ↔ k ∈ sup)) ∧
      (match sup with | s0 :: _ => v.getNat s0 = 1 | [] => False)) := by
  unfold bw16R8W8Pub at hv
  rw [List.mem_flatMap] at hv
  rcases hv with ⟨sup, hs, hv2⟩
  rcases sup_eq_eight hs with ⟨s0, s1, s2, s3, s4, s5, s6, s7, hsup, hord⟩
  rw [hsup] at hv2
  simp only [List.mem_map, List.mem_range] at hv2
  rcases hv2 with ⟨b, hb, rfl⟩
  have hc := vec_r8w8_coords b s0 s1 s2 s3 s4 s5 s6 s7 hord
  rcases hc with ⟨hc0, hc1, hc2, hc3, hc4, hc5, hc6, hc7, hcz⟩
  have h1 := bitSign_eq_one_or_neg_one b 0
  have h2 := bitSign_eq_one_or_neg_one b 1
  have h3 := bitSign_eq_one_or_neg_one b 2
  have h4 := bitSign_eq_one_or_neg_one b 3
  have h5 := bitSign_eq_one_or_neg_one b 4
  have h6 := bitSign_eq_one_or_neg_one b 5
  have hp : (((((1 * bitSign b 0) * bitSign b 1) * bitSign b 2) * bitSign b 3) * bitSign b 4) * bitSign b 5 = 1 ∨
      (((((1 * bitSign b 0) * bitSign b 1) * bitSign b 2) * bitSign b 3) * bitSign b 4) * bitSign b 5 = -1 := by
    rcases h1 with e1 | e1 <;> rcases h2 with e2 | e2 <;> rcases h3 with e3 | e3 <;>
    rcases h4 with e4 | e4 <;> rcases h5 with e5 | e5 <;> rcases h6 with e6 | e6 <;>
    simp [e1, e2, e3, e4, e5, e6]
  have hprod : (vec16OfEntries (entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s0 *
      (vec16OfEntries (entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s1 *
      (vec16OfEntries (entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s2 *
      (vec16OfEntries (entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s3 *
      (vec16OfEntries (entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s4 *
      (vec16OfEntries (entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s5 *
      (vec16OfEntries (entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s6 *
      (vec16OfEntries (entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s7 = 1 := by
    rw [hc0, hc1, hc2, hc3, hc4, hc5, hc6, hc7]
    rcases h1 with e1 | e1 <;> rcases h2 with e2 | e2 <;> rcases h3 with e3 | e3 <;>
    rcases h4 with e4 | e4 <;> rcases h5 with e5 | e5 <;> rcases h6 with e6 | e6 <;>
    simp [e1, e2, e3, e4, e5, e6]
  have hbw := inBW16_of_coords_r8w8 hs hsup hord
    ⟨Or.inl hc0, hc1 ▸ h1, hc2 ▸ h2, hc3 ▸ h3, hc4 ▸ h4, hc5 ▸ h5, hc6 ▸ h6, hc7 ▸ hp⟩
    hprod (fun k hk hnot => hcz k hk (hsup ▸ hnot))
  refine ⟨hbw.1, hbw.2, sup, hs, b, hb, ?_, ?_⟩
  · intro k hk
    rw [hsup]
    constructor
    · intro hodd
      by_contra hnot
      rw [hcz k hk hnot] at hodd
      exact hodd rfl
    · intro hmem
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · rw [hc0]; decide
      · rw [hc1]; rcases h1 with e | e <;> rw [e] <;> decide
      · rw [hc2]; rcases h2 with e | e <;> rw [e] <;> decide
      · rw [hc3]; rcases h3 with e | e <;> rw [e] <;> decide
      · rw [hc4]; rcases h4 with e | e <;> rw [e] <;> decide
      · rw [hc5]; rcases h5 with e | e <;> rw [e] <;> decide
      · rw [hc6]; rcases h6 with e | e <;> rw [e] <;> decide
      · rw [hc7]; rcases hp with e | e <;> rw [e] <;> decide
  · rw [hsup]; exact hc0

private theorem list_nodup_flatMap_of_inj {α β : Type} {l : List α} {f : α → List β}
    (hl : l.Nodup)
    (hf : ∀ a ∈ l, (f a).Nodup)
    (hdisj : ∀ a1 ∈ l, ∀ a2 ∈ l, a1 ≠ a2 → ∀ b, b ∈ f a1 → b ∉ f a2) :
    (l.flatMap f).Nodup := by
  induction l with
  | nil => simp
  | cons a rest ih =>
    simp only [List.nodup_cons] at hl
    simp only [List.flatMap_cons, List.nodup_append]
    refine ⟨hf a (List.mem_cons_self ..), ?_, ?_⟩
    · apply ih hl.2
      · intro x hx; exact hf x (List.mem_cons_of_mem _ hx)
      · intro a1 h1 a2 h2 hne; exact hdisj a1 (List.mem_cons_of_mem _ h1) a2 (List.mem_cons_of_mem _ h2) hne
    · intro b hba b2 hbr heq
      subst heq
      rw [List.mem_flatMap] at hbr
      rcases hbr with ⟨a2, ha2, hb2⟩
      have hne : a ≠ a2 := fun h => hl.1 (h ▸ ha2)
      exact hdisj a (List.mem_cons_self ..) a2 (List.mem_cons_of_mem _ ha2) hne b hba hb2

private theorem sup_eq_of_odd_coords {sup1 sup2 : List Nat}
    (h1 : sup1 ∈ rm14Weight8Supports) (h2 : sup2 ∈ rm14Weight8Supports)
    (heq : ∀ k, k < 16 → (k ∈ sup1 ↔ k ∈ sup2)) : sup1 = sup2 := by
  rcases sup_eq_eight h1 with ⟨a0, a1, a2, a3, a4, a5, a6, a7, rfl, ha⟩
  rcases sup_eq_eight h2 with ⟨b0, b1, b2, b3, b4, b5, b6, b7, rfl, hb⟩
  have haux : ∀ (l1 l2 : List Nat),
      List.Pairwise (· < ·) l1 → List.Pairwise (· < ·) l2 →
      (∀ x, x ∈ l1 ↔ x ∈ l2) → l1 = l2 := by
    intro l1
    induction l1 with
    | nil =>
      intro l2 _ _ hiff
      cases l2 with
      | nil => rfl
      | cons y _ => exact absurd ((hiff y).mpr (List.mem_cons_self ..)) (by simp)
    | cons x r1 ih =>
      intro l2 hp1 hp2 hiff
      cases l2 with
      | nil => exact absurd ((hiff x).mp (List.mem_cons_self ..)) (by simp)
      | cons y r2 =>
        simp only [List.pairwise_cons] at hp1 hp2
        have hx_in : x ∈ y :: r2 := (hiff x).mp (List.mem_cons_self ..)
        have hy_in : y ∈ x :: r1 := (hiff y).mpr (List.mem_cons_self ..)
        have hxy : x = y := by
          rcases List.mem_cons.mp hx_in with h | hr
          · exact h
          · rcases List.mem_cons.mp hy_in with h | hr2
            · exact h.symm
            · have := hp2.1 x hr; have := hp1.1 y hr2; omega
        subst hxy
        congr 1
        apply ih r2 hp1.2 hp2.2
        intro z
        constructor
        · intro hz
          have hzx : x < z := hp1.1 z hz
          rcases List.mem_cons.mp ((hiff z).mp (List.mem_cons_of_mem _ hz)) with rfl | hr2
          · omega
          · exact hr2
        · intro hz
          have hzx : x < z := hp2.1 z hz
          rcases List.mem_cons.mp ((hiff z).mpr (List.mem_cons_of_mem _ hz)) with rfl | hr1
          · omega
          · exact hr1
  apply haux
  · exact pairwise_eight_of_ord ha
  · exact pairwise_eight_of_ord hb
  · intro x
    rcases ha with ⟨_, _, _, _, _, _, _, ha7⟩
    rcases hb with ⟨_, _, _, _, _, _, _, hb7⟩
    by_cases hx : x < 16
    · exact heq x hx
    · constructor <;> (intro hm; simp only [List.mem_cons, List.not_mem_nil, or_false] at hm; omega)

private theorem bw16R8W8Pub_nodup : bw16R8W8Pub.Nodup := by
  unfold bw16R8W8Pub
  apply list_nodup_flatMap_of_inj rm14Weight8Supports_nodup
  · intro sup hs
    rcases sup_eq_eight hs with ⟨s0, s1, s2, s3, s4, s5, s6, s7, rfl, hord⟩
    apply List.Nodup.map_on _ List.nodup_range
    intro b1 hb1 b2 hb2 heq
    rw [List.mem_range] at hb1 hb2
    have c1 := vec_r8w8_coords b1 s0 s1 s2 s3 s4 s5 s6 s7 hord
    have c2 := vec_r8w8_coords b2 s0 s1 s2 s3 s4 s5 s6 s7 hord
    apply bits_unique_of_eq (n := 6) hb1 hb2
    intro k hk
    rw [← bitSign_eq_iff]
    interval_cases k
    · rw [← c1.2.1, ← c2.2.1, heq]
    · rw [← c1.2.2.1, ← c2.2.2.1, heq]
    · rw [← c1.2.2.2.1, ← c2.2.2.2.1, heq]
    · rw [← c1.2.2.2.2.1, ← c2.2.2.2.2.1, heq]
    · rw [← c1.2.2.2.2.2.1, ← c2.2.2.2.2.2.1, heq]
    · rw [← c1.2.2.2.2.2.2.1, ← c2.2.2.2.2.2.2.1, heq]
  · intro sup1 hs1 sup2 hs2 hne v hv1 hv2
    rcases sup_eq_eight hs1 with ⟨a0, a1, a2, a3, a4, a5, a6, a7, rfl, ho1⟩
    rcases sup_eq_eight hs2 with ⟨b0, b1, b2, b3, b4, b5, b6, b7, rfl, ho2⟩
    simp only [List.mem_map, List.mem_range] at hv1 hv2
    rcases hv1 with ⟨x1, _, rfl⟩
    rcases hv2 with ⟨x2, _, heq⟩
    have c1 := vec_r8w8_coords x1 a0 a1 a2 a3 a4 a5 a6 a7 ho1
    have c2 := vec_r8w8_coords x2 b0 b1 b2 b3 b4 b5 b6 b7 ho2
    apply hne
    apply sup_eq_of_odd_coords hs1 hs2
    intro k hk
    have hodd1 : (vec16OfEntries (entriesR8 x1 a0 a1 a2 a3 a4 a5 a6 a7)).getNat k % 2 ≠ 0 ↔
        k ∈ [a0, a1, a2, a3, a4, a5, a6, a7] := by
      constructor
      · intro ho; by_contra hn; rw [c1.2.2.2.2.2.2.2.2 k hk hn] at ho; exact ho rfl
      · intro hm
        have h1 := bitSign_eq_one_or_neg_one x1 0; have h2 := bitSign_eq_one_or_neg_one x1 1
        have h3 := bitSign_eq_one_or_neg_one x1 2; have h4 := bitSign_eq_one_or_neg_one x1 3
        have h5 := bitSign_eq_one_or_neg_one x1 4; have h6 := bitSign_eq_one_or_neg_one x1 5
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · rw [c1.1]; decide
        · rw [c1.2.1]; rcases h1 with e | e <;> rw [e] <;> decide
        · rw [c1.2.2.1]; rcases h2 with e | e <;> rw [e] <;> decide
        · rw [c1.2.2.2.1]; rcases h3 with e | e <;> rw [e] <;> decide
        · rw [c1.2.2.2.2.1]; rcases h4 with e | e <;> rw [e] <;> decide
        · rw [c1.2.2.2.2.2.1]; rcases h5 with e | e <;> rw [e] <;> decide
        · rw [c1.2.2.2.2.2.2.1]; rcases h6 with e | e <;> rw [e] <;> decide
        · rw [c1.2.2.2.2.2.2.2.1]
          rcases h1 with e1 | e1 <;> rcases h2 with e2 | e2 <;> rcases h3 with e3 | e3 <;>
          rcases h4 with e4 | e4 <;> rcases h5 with e5 | e5 <;> rcases h6 with e6 | e6 <;>
          simp [e1, e2, e3, e4, e5, e6]
    have hodd2 : (vec16OfEntries (entriesR8 x2 b0 b1 b2 b3 b4 b5 b6 b7)).getNat k % 2 ≠ 0 ↔
        k ∈ [b0, b1, b2, b3, b4, b5, b6, b7] := by
      constructor
      · intro ho; by_contra hn; rw [c2.2.2.2.2.2.2.2.2 k hk hn] at ho; exact ho rfl
      · intro hm
        have h1 := bitSign_eq_one_or_neg_one x2 0; have h2 := bitSign_eq_one_or_neg_one x2 1
        have h3 := bitSign_eq_one_or_neg_one x2 2; have h4 := bitSign_eq_one_or_neg_one x2 3
        have h5 := bitSign_eq_one_or_neg_one x2 4; have h6 := bitSign_eq_one_or_neg_one x2 5
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · rw [c2.1]; decide
        · rw [c2.2.1]; rcases h1 with e | e <;> rw [e] <;> decide
        · rw [c2.2.2.1]; rcases h2 with e | e <;> rw [e] <;> decide
        · rw [c2.2.2.2.1]; rcases h3 with e | e <;> rw [e] <;> decide
        · rw [c2.2.2.2.2.1]; rcases h4 with e | e <;> rw [e] <;> decide
        · rw [c2.2.2.2.2.2.1]; rcases h5 with e | e <;> rw [e] <;> decide
        · rw [c2.2.2.2.2.2.2.1]; rcases h6 with e | e <;> rw [e] <;> decide
        · rw [c2.2.2.2.2.2.2.2.1]
          rcases h1 with e1 | e1 <;> rcases h2 with e2 | e2 <;> rcases h3 with e3 | e3 <;>
          rcases h4 with e4 | e4 <;> rcases h5 with e5 | e5 <;> rcases h6 with e6 | e6 <;>
          simp [e1, e2, e3, e4, e5, e6]
    rw [← hodd1, ← hodd2, heq]

private theorem bw16R8Half_isExactHalfShell : IsExactHalfShell bw16R8Half 8 2160 := by
  refine ⟨bw16R8Half_len, ?_, ?_, ?_⟩
  · -- Nodup
    rw [bw16R8Half_eq_pub, List.nodup_append]
    refine ⟨bw16R8Pairs_nodup, bw16R8W8Pub_nodup, ?_⟩
    intro v1 hv1 v2 hv2 heq
    subst heq
    have hev := List.all_eq_true.mp bw16R8Pairs_all_even v1 hv1
    rcases (bw16R8W8Pub_mem_props hv2).2.2 with ⟨sup, hs, _, _, hodd, _⟩
    rcases sup_eq_eight hs with ⟨s0, _, _, _, _, _, _, _, hsup, hord⟩
    have h0 := (hodd s0 (by omega)).mpr (by rw [hsup]; simp)
    have h0e := List.all_eq_true.mp hev s0 (List.mem_range.mpr (by omega))
    simp only [beq_iff_eq] at h0e
    exact h0 h0e
  · -- All in BW16 and norm² = 8
    intro v hv
    rw [bw16R8Half_eq_pub, List.mem_append] at hv
    rcases hv with hp | hw
    · have h := List.all_eq_true.mp bw16R8Pairs_all_bw16_norm8 v hp
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      exact ⟨isInBW16_sound v h.1, h.2⟩
    · have h := bw16R8W8Pub_mem_props hw
      exact ⟨h.1, h.2.1⟩
  · -- Sign-disjoint
    intro v hv hneg
    rw [bw16R8Half_eq_pub, List.mem_append] at hv hneg
    rcases hv with hp | hw
    · rcases hneg with hnp | hnw
      · have h := List.all_eq_true.mp bw16R8Pairs_sign_disjoint v hp
        exact (list_not_contains_true_iff _ _).mp h hnp
      · have hev := List.all_eq_true.mp bw16R8Pairs_all_even v hp
        rcases (bw16R8W8Pub_mem_props hnw).2.2 with ⟨sup, hs, _, _, hodd, _⟩
        rcases sup_eq_eight hs with ⟨s0, _, _, _, _, _, _, _, hsup, hord⟩
        have h0 := (hodd s0 (by omega)).mpr (by rw [hsup]; simp)
        rw [Vec16I.getNat_neg] at h0
        have h0e := List.all_eq_true.mp hev s0 (List.mem_range.mpr (by omega))
        simp only [beq_iff_eq] at h0e
        omega
    · rcases hneg with hnp | hnw
      · have hev := List.all_eq_true.mp bw16R8Pairs_all_even (Vec16I.neg v) hnp
        rcases (bw16R8W8Pub_mem_props hw).2.2 with ⟨sup, hs, _, _, hodd, _⟩
        rcases sup_eq_eight hs with ⟨s0, _, _, _, _, _, _, _, hsup, hord⟩
        have h0 := (hodd s0 (by omega)).mpr (by rw [hsup]; simp)
        have h0e := List.all_eq_true.mp hev s0 (List.mem_range.mpr (by omega))
        rw [Vec16I.getNat_neg] at h0e
        simp only [beq_iff_eq] at h0e
        omega
      · rcases (bw16R8W8Pub_mem_props hw).2.2 with ⟨sup1, hs1, _, _, hodd1, hfirst1⟩
        rcases (bw16R8W8Pub_mem_props hnw).2.2 with ⟨sup2, hs2, _, _, hodd2, hfirst2⟩
        have hseq : sup1 = sup2 := by
          apply sup_eq_of_odd_coords hs1 hs2
          intro k hk
          rw [← hodd1 k hk, ← hodd2 k hk, Vec16I.getNat_neg]
          omega
        subst hseq
        rcases sup_eq_eight hs1 with ⟨s0, _, _, _, _, _, _, _, hsup, _⟩
        rw [hsup] at hfirst1 hfirst2
        dsimp only at hfirst1 hfirst2
        rw [Vec16I.getNat_neg] at hfirst2
        omega

/-! ### 6. Exact `IsExactHalfShell` for `bw16R12Half` (`30,720`) -/

private theorem bw16R12Pub_mem_props {v : Vec16I} (hv : v ∈ bw16R12Pub) :
    InBW16 v ∧ dot16 v v = 12 ∧
    (∃ sup ∈ rm14Weight8Supports, ∃ pOut < 16,
      pOut ∉ sup ∧ v.getNat pOut = 2 ∧
      (∀ k, k < 16 → v.getNat k ≠ -2) ∧
      (∀ k, k < 16 → (v.getNat k % 2 ≠ 0 ↔ k ∈ sup))) := by
  unfold bw16R12Pub at hv
  rw [List.mem_flatMap] at hv
  rcases hv with ⟨sup, hs, hv2⟩
  rcases sup_eq_eight hs with ⟨s0, s1, s2, s3, s4, s5, s6, s7, hsup, hord⟩
  rw [hsup] at hv2
  rw [List.mem_flatMap] at hv2
  rcases hv2 with ⟨pOut, hpOut, hv3⟩
  simp only [List.mem_filter, List.mem_range, list_not_contains_true_iff] at hpOut
  simp only [List.mem_map, List.mem_range] at hv3
  rcases hv3 with ⟨b, hb, rfl⟩
  have hc := vec_r12_coords pOut b s0 s1 s2 s3 s4 s5 s6 s7 hpOut.1 hpOut.2 hord
  rcases hc with ⟨hcp, hc0, hc1, hc2, hc3, hc4, hc5, hc6, hc7, hcz⟩
  have h0 := bitSign_eq_one_or_neg_one b 0; have h1 := bitSign_eq_one_or_neg_one b 1
  have h2 := bitSign_eq_one_or_neg_one b 2; have h3 := bitSign_eq_one_or_neg_one b 3
  have h4 := bitSign_eq_one_or_neg_one b 4; have h5 := bitSign_eq_one_or_neg_one b 5
  have h6 := bitSign_eq_one_or_neg_one b 6
  have hp : -(((((((1 * bitSign b 0) * bitSign b 1) * bitSign b 2) * bitSign b 3) * bitSign b 4) * bitSign b 5) * bitSign b 6) = 1 ∨
      -(((((((1 * bitSign b 0) * bitSign b 1) * bitSign b 2) * bitSign b 3) * bitSign b 4) * bitSign b 5) * bitSign b 6) = -1 := by
    rcases h0 with e0 | e0 <;> rcases h1 with e1 | e1 <;> rcases h2 with e2 | e2 <;>
    rcases h3 with e3 | e3 <;> rcases h4 with e4 | e4 <;> rcases h5 with e5 | e5 <;>
    rcases h6 with e6 | e6 <;> simp [e0, e1, e2, e3, e4, e5, e6]
  have hprod : (vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s0 *
      (vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s1 *
      (vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s2 *
      (vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s3 *
      (vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s4 *
      (vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s5 *
      (vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s6 *
      (vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7)).getNat s7 = -1 := by
    rw [hc0, hc1, hc2, hc3, hc4, hc5, hc6, hc7]
    rcases h0 with e0 | e0 <;> rcases h1 with e1 | e1 <;> rcases h2 with e2 | e2 <;>
    rcases h3 with e3 | e3 <;> rcases h4 with e4 | e4 <;> rcases h5 with e5 | e5 <;>
    rcases h6 with e6 | e6 <;> simp [e0, e1, e2, e3, e4, e5, e6]
  have hbw := inBW16_of_coords_r12 hs hsup hord hpOut.1 (hsup ▸ hpOut.2) hcp
    ⟨hc0 ▸ h0, hc1 ▸ h1, hc2 ▸ h2, hc3 ▸ h3, hc4 ▸ h4, hc5 ▸ h5, hc6 ▸ h6, hc7 ▸ hp⟩
    hprod (fun k hk hkp hnot => hcz k hk hkp (hsup ▸ hnot))
  refine ⟨hbw.1, hbw.2, sup, hs, pOut, hpOut.1, hsup ▸ hpOut.2, hcp, ?_, ?_⟩
  · intro k hk
    by_cases hkp : k = pOut
    · subst hkp; rw [hcp]; decide
    · by_cases hm : k ∈ [s0, s1, s2, s3, s4, s5, s6, s7]
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · rw [hc0]; rcases h0 with e | e <;> rw [e] <;> decide
        · rw [hc1]; rcases h1 with e | e <;> rw [e] <;> decide
        · rw [hc2]; rcases h2 with e | e <;> rw [e] <;> decide
        · rw [hc3]; rcases h3 with e | e <;> rw [e] <;> decide
        · rw [hc4]; rcases h4 with e | e <;> rw [e] <;> decide
        · rw [hc5]; rcases h5 with e | e <;> rw [e] <;> decide
        · rw [hc6]; rcases h6 with e | e <;> rw [e] <;> decide
        · rw [hc7]; rcases hp with e | e <;> rw [e] <;> decide
      · rw [hcz k hk hkp hm]; decide
  · intro k hk
    rw [hsup]
    constructor
    · intro hodd
      by_contra hnot
      by_cases hkp : k = pOut
      · subst hkp; rw [hcp] at hodd; exact hodd rfl
      · rw [hcz k hk hkp hnot] at hodd; exact hodd rfl
    · intro hm
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · rw [hc0]; rcases h0 with e | e <;> rw [e] <;> decide
      · rw [hc1]; rcases h1 with e | e <;> rw [e] <;> decide
      · rw [hc2]; rcases h2 with e | e <;> rw [e] <;> decide
      · rw [hc3]; rcases h3 with e | e <;> rw [e] <;> decide
      · rw [hc4]; rcases h4 with e | e <;> rw [e] <;> decide
      · rw [hc5]; rcases h5 with e | e <;> rw [e] <;> decide
      · rw [hc6]; rcases h6 with e | e <;> rw [e] <;> decide
      · rw [hc7]; rcases hp with e | e <;> rw [e] <;> decide

private theorem bw16R12Pub_nodup : bw16R12Pub.Nodup := by
  unfold bw16R12Pub
  apply list_nodup_flatMap_of_inj rm14Weight8Supports_nodup
  · intro sup hs
    rcases sup_eq_eight hs with ⟨s0, s1, s2, s3, s4, s5, s6, s7, rfl, hord⟩
    apply list_nodup_flatMap_of_inj (List.Nodup.filter _ List.nodup_range)
    · intro pOut hpOut
      simp only [List.mem_filter, List.mem_range, list_not_contains_true_iff] at hpOut
      apply List.Nodup.map_on _ List.nodup_range
      intro b1 hb1 b2 hb2 heq
      rw [List.mem_range] at hb1 hb2
      have c1 := vec_r12_coords pOut b1 s0 s1 s2 s3 s4 s5 s6 s7 hpOut.1 hpOut.2 hord
      have c2 := vec_r12_coords pOut b2 s0 s1 s2 s3 s4 s5 s6 s7 hpOut.1 hpOut.2 hord
      apply bits_unique_of_eq (n := 7) hb1 hb2
      intro k hk
      rw [← bitSign_eq_iff]
      interval_cases k
      · rw [← c1.2.1, ← c2.2.1, heq]
      · rw [← c1.2.2.1, ← c2.2.2.1, heq]
      · rw [← c1.2.2.2.1, ← c2.2.2.2.1, heq]
      · rw [← c1.2.2.2.2.1, ← c2.2.2.2.2.1, heq]
      · rw [← c1.2.2.2.2.2.1, ← c2.2.2.2.2.2.1, heq]
      · rw [← c1.2.2.2.2.2.2.1, ← c2.2.2.2.2.2.2.1, heq]
      · rw [← c1.2.2.2.2.2.2.2.1, ← c2.2.2.2.2.2.2.2.1, heq]
    · intro p1 hp1 p2 hp2 hne v hv1 hv2
      simp only [List.mem_filter, List.mem_range, list_not_contains_true_iff] at hp1 hp2
      simp only [List.mem_map, List.mem_range] at hv1 hv2
      rcases hv1 with ⟨b1, _, rfl⟩
      rcases hv2 with ⟨b2, _, heq⟩
      have c1 := vec_r12_coords p1 b1 s0 s1 s2 s3 s4 s5 s6 s7 hp1.1 hp1.2 hord
      have c2 := vec_r12_coords p2 b2 s0 s1 s2 s3 s4 s5 s6 s7 hp2.1 hp2.2 hord
      have hval1 : (vec16OfEntries ((p1, 2) :: entriesR12 b1 s0 s1 s2 s3 s4 s5 s6 s7)).getNat p1 = 2 := c1.1
      have hval2 : (vec16OfEntries ((p2, 2) :: entriesR12 b2 s0 s1 s2 s3 s4 s5 s6 s7)).getNat p1 = 0 :=
        c2.2.2.2.2.2.2.2.2.2 p1 hp1.1 hne hp1.2
      rw [← heq] at hval1
      omega
  · intro sup1 hs1 sup2 hs2 hne v hv1 hv2
    rcases sup_eq_eight hs1 with ⟨a0, a1, a2, a3, a4, a5, a6, a7, rfl, ho1⟩
    rcases sup_eq_eight hs2 with ⟨b0, b1, b2, b3, b4, b5, b6, b7, rfl, ho2⟩
    rw [List.mem_flatMap] at hv1 hv2
    rcases hv1 with ⟨p1, hp1, hv1'⟩
    rcases hv2 with ⟨p2, hp2, hv2'⟩
    simp only [List.mem_filter, List.mem_range, list_not_contains_true_iff] at hp1 hp2
    simp only [List.mem_map, List.mem_range] at hv1' hv2'
    rcases hv1' with ⟨x1, _, rfl⟩
    rcases hv2' with ⟨x2, _, heq⟩
    apply hne
    apply sup_eq_of_odd_coords hs1 hs2
    intro k hk
    have hodd_gen : ∀ (p x t0 t1 t2 t3 t4 t5 t6 t7 : Nat)
        (hplt : p < 16) (hpnot : p ∉ [t0, t1, t2, t3, t4, t5, t6, t7])
        (ho : t0 < t1 ∧ t1 < t2 ∧ t2 < t3 ∧ t3 < t4 ∧ t4 < t5 ∧ t5 < t6 ∧ t6 < t7 ∧ t7 < 16),
        (vec16OfEntries ((p, 2) :: entriesR12 x t0 t1 t2 t3 t4 t5 t6 t7)).getNat k % 2 ≠ 0 ↔
          k ∈ [t0, t1, t2, t3, t4, t5, t6, t7] := by
      intro p x t0 t1 t2 t3 t4 t5 t6 t7 hplt hpnot ho
      have cc := vec_r12_coords p x t0 t1 t2 t3 t4 t5 t6 t7 hplt hpnot ho
      have b0 := bitSign_eq_one_or_neg_one x 0; have b1 := bitSign_eq_one_or_neg_one x 1
      have b2 := bitSign_eq_one_or_neg_one x 2; have b3 := bitSign_eq_one_or_neg_one x 3
      have b4 := bitSign_eq_one_or_neg_one x 4; have b5 := bitSign_eq_one_or_neg_one x 5
      have b6 := bitSign_eq_one_or_neg_one x 6
      constructor
      · intro hodd
        by_contra hnot
        by_cases hkp : k = p
        · subst hkp; rw [cc.1] at hodd; exact hodd rfl
        · rw [cc.2.2.2.2.2.2.2.2.2 k hk hkp hnot] at hodd; exact hodd rfl
      · intro hm
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · rw [cc.2.1]; rcases b0 with e | e <;> rw [e] <;> decide
        · rw [cc.2.2.1]; rcases b1 with e | e <;> rw [e] <;> decide
        · rw [cc.2.2.2.1]; rcases b2 with e | e <;> rw [e] <;> decide
        · rw [cc.2.2.2.2.1]; rcases b3 with e | e <;> rw [e] <;> decide
        · rw [cc.2.2.2.2.2.1]; rcases b4 with e | e <;> rw [e] <;> decide
        · rw [cc.2.2.2.2.2.2.1]; rcases b5 with e | e <;> rw [e] <;> decide
        · rw [cc.2.2.2.2.2.2.2.1]; rcases b6 with e | e <;> rw [e] <;> decide
        · rw [cc.2.2.2.2.2.2.2.2.1]
          rcases b0 with e0 | e0 <;> rcases b1 with e1 | e1 <;> rcases b2 with e2 | e2 <;>
          rcases b3 with e3 | e3 <;> rcases b4 with e4 | e4 <;> rcases b5 with e5 | e5 <;>
          rcases b6 with e6 | e6 <;> simp [e0, e1, e2, e3, e4, e5, e6]
    rw [← hodd_gen p1 x1 a0 a1 a2 a3 a4 a5 a6 a7 hp1.1 hp1.2 ho1,
        ← hodd_gen p2 x2 b0 b1 b2 b3 b4 b5 b6 b7 hp2.1 hp2.2 ho2, heq]

private theorem bw16R12Half_isExactHalfShell : IsExactHalfShell bw16R12Half 12 30720 := by
  refine ⟨bw16R12Half_len, ?_, ?_, ?_⟩
  · rw [bw16R12Half_eq_pub]; exact bw16R12Pub_nodup
  · intro v hv
    rw [bw16R12Half_eq_pub] at hv
    have h := bw16R12Pub_mem_props hv
    exact ⟨h.1, h.2.1⟩
  · intro v hv hneg
    rw [bw16R12Half_eq_pub] at hv hneg
    rcases (bw16R12Pub_mem_props hv).2.2 with ⟨_, _, pOut, hpLt, _, hval, _, _⟩
    rcases (bw16R12Pub_mem_props hneg).2.2 with ⟨_, _, _, _, _, _, hnoNeg2, _⟩
    have h1 := hnoNeg2 pOut hpLt
    rw [Vec16I.getNat_neg, hval] at h1
    exact h1 rfl

/-- **Theorem H2-0** (bit-exact signature match to `BW16Half2Spec.bw16_half2_canonical_shells_exact`):
    The canonical constructive half-shells `bw16R8Half` (`2,160`) and `bw16R12Half` (`30,720`)
    are exact duplicate-free, sign-disjoint half-shells of `BW₁₆`. -/
theorem bw16_half2_canonical_shells_exact :
    IsExactHalfShell bw16R8Half 8 2160 ∧ IsExactHalfShell bw16R12Half 12 30720 :=
  ⟨bw16R8Half_isExactHalfShell, bw16R12Half_isExactHalfShell⟩

/-! ### 7. Full Shell Exhaustiveness (Resolving Blind Referee P2 & Powering `Aut(BW₁₆)` Invariance) -/

private theorem int_sq_mod2 (z : Int) : (z * z) % 2 = z % 2 := by
  have h := Int.emod_nonneg z (by omega : (2 : Int) ≠ 0)
  have h2 := Int.emod_lt_of_pos z (by omega : (0 : Int) < 2)
  have hd := Int.mul_ediv_add_emod z 2
  set q := z / 2
  set r := z % 2
  have hsq : z * z = 2 * (2 * q * q + 2 * q * r) + r * r := by
    have : z = 2 * q + r := by omega
    rw [this]; ring
  rw [hsq]
  have hr : r = 0 ∨ r = 1 := by omega
  rcases hr with hr | hr <;> rw [hr] <;> omega

private theorem dot16_mod2_eq_coordSum (q : Vec16I) : dot16 q q % 2 = q.coordSum % 2 := by
  rcases q with ⟨c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15⟩
  unfold dot16 Vec16I.coordSum
  have e0 := int_sq_mod2 c0; have e1 := int_sq_mod2 c1
  have e2 := int_sq_mod2 c2; have e3 := int_sq_mod2 c3
  have e4 := int_sq_mod2 c4; have e5 := int_sq_mod2 c5
  have e6 := int_sq_mod2 c6; have e7 := int_sq_mod2 c7
  have e8 := int_sq_mod2 c8; have e9 := int_sq_mod2 c9
  have e10 := int_sq_mod2 c10; have e11 := int_sq_mod2 c11
  have e12 := int_sq_mod2 c12; have e13 := int_sq_mod2 c13
  have e14 := int_sq_mod2 c14; have e15 := int_sq_mod2 c15
  have ha : ∀ a b c d : Int, a % 2 = c % 2 → b % 2 = d % 2 → (a + b) % 2 = (c + d) % 2 :=
    fun _ _ _ _ h1 h2 => by omega
  exact ha _ _ _ _ (ha _ _ _ _ (ha _ _ _ _ (ha _ _ _ _ (ha _ _ _ _ (ha _ _ _ _ (ha _ _ _ _
    (ha _ _ _ _ (ha _ _ _ _ (ha _ _ _ _ (ha _ _ _ _ (ha _ _ _ _ (ha _ _ _ _ (ha _ _ _ _
    (ha _ _ _ _ e0 e1) e2) e3) e4) e5) e6) e7) e8) e9) e10) e11) e12) e13) e14) e15

private theorem odd_sq_ge_one (z : Int) (h : z % 2 ≠ 0) : 1 ≤ z * z := by
  have hne : z ≤ -1 ∨ 1 ≤ z := by
    by_contra hc
    have hz0 : z = 0 := by omega
    exact h (by rw [hz0]; rfl)
  rcases hne with h1 | h1 <;> nlinarith

private theorem odd_sq_ge_nine_of_ne (z : Int) (h : z % 2 ≠ 0) (h1 : z ≠ 1) (h2 : z ≠ -1) :
    9 ≤ z * z := by
  have habs : z ≤ -3 ∨ 3 ≤ z := by omega
  rcases habs with habs | habs <;> nlinarith

private theorem mem_bw16R8Pairs_of_two_entries {v : Vec16I} {i j : Nat} {s : Int}
    (hi : i < 16) (hj : j < 16) (hij : i < j) (hs : s = 1 ∨ s = -1)
    (hvi : v.getNat i = 2) (hvj : v.getNat j = 2 * s)
    (hzero : ∀ k, k < 16 → k ≠ i → k ≠ j → v.getNat k = 0) :
    v ∈ bw16R8Pairs := by
  have heq : v = vec16OfEntries [(i, 2), (j, 2 * s)] := by
    apply Vec16I.ext_getNat
    intro k hk
    have hval : ∀ p ∈ ([(i, 2), (j, 2 * s)] : List (Nat × Int)), p.1 < 16 := by
      intro p hp; simp at hp; rcases hp with rfl | rfl <;> omega
    have hnd : (([(i, 2), (j, 2 * s)] : List (Nat × Int)).map Prod.fst).Nodup := by
      simp; omega
    rw [vec16OfEntries_getNat _ k hk hval]
    by_cases hki : k = i
    · subst hki; rw [hvi]; exact (lookupEntry_of_nodup hnd (by simp)).symm
    · by_cases hkj : k = j
      · subst hkj; rw [hvj]; exact (lookupEntry_of_nodup hnd (by simp)).symm
      · rw [hzero k hk hki hkj]
        exact (lookupEntry_eq_zero (by simp [hki, hkj])).symm
  rw [heq]
  unfold bw16R8Pairs
  rw [List.mem_flatMap]
  refine ⟨i, List.mem_range.mpr hi, ?_⟩
  rw [List.mem_flatMap]
  refine ⟨j, List.mem_range.mpr hj, ?_⟩
  simp only [decide_eq_true hij, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false]
  rcases hs with rfl | rfl
  · left; rfl
  · right; rfl

private theorem vec16_normSq_two_dichotomy (q : Vec16I) (hq : dot16 q q = 2) :
    ∃ i j : Nat, ∃ si sj : Int,
      i < j ∧ j < 16 ∧ (si = 1 ∨ si = -1) ∧ (sj = 1 ∨ sj = -1) ∧
      q.getNat i = si ∧ q.getNat j = sj ∧
      (∀ k, k < 16 → k ≠ i → k ≠ j → q.getNat k = 0) := by
  -- Every coordinate satisfies q_k^2 <= 2 => q_k in {-1, 0, 1}, and sum of squares = 2!
  have hsq_nonneg : ∀ k, 0 ≤ q.getNat k * q.getNat k := fun k => mul_self_nonneg _
  have hle2 : ∀ k, k < 16 → q.getNat k * q.getNat k ≤ 2 := by
    intro k hk
    rcases q with ⟨c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15⟩
    dsimp [dot16] at hq
    have s0 := mul_self_nonneg c0; have s1 := mul_self_nonneg c1
    have s2 := mul_self_nonneg c2; have s3 := mul_self_nonneg c3
    have s4 := mul_self_nonneg c4; have s5 := mul_self_nonneg c5
    have s6 := mul_self_nonneg c6; have s7 := mul_self_nonneg c7
    have s8 := mul_self_nonneg c8; have s9 := mul_self_nonneg c9
    have s10 := mul_self_nonneg c10; have s11 := mul_self_nonneg c11
    have s12 := mul_self_nonneg c12; have s13 := mul_self_nonneg c13
    have s14 := mul_self_nonneg c14; have s15 := mul_self_nonneg c15
    interval_cases k <;> simp only [Vec16I.getNat] <;> omega
  have hsmall : ∀ k, k < 16 → q.getNat k = -1 ∨ q.getNat k = 0 ∨ q.getNat k = 1 := by
    intro k hk
    have h2 := hle2 k hk
    by_contra hc
    have : q.getNat k ≤ -2 ∨ 2 ≤ q.getNat k := by omega
    rcases this with h | h <;> nlinarith
  -- Collect nonzero indices
  let nzs := (List.range 16).filter (fun k => q.getNat k != 0)
  have hnd : nzs.Nodup := List.Nodup.filter _ List.nodup_range
  have hpw : List.Pairwise (· < ·) nzs := by
    have hr : List.Pairwise (· < ·) (List.range 16) := by decide +kernel
    exact List.Pairwise.filter _ hr
  have hsum_nz : nzs.length = 2 := by
    have hsum : dot16 q q = nzs.foldl (fun acc k => acc + q.getNat k * q.getNat k) 0 := by
      rw [dot16_eq_sum16]
      apply sum_range16_eq_of_support nzs hnd
      · intro k hk; exact List.mem_range.mp (List.mem_filter.mp hk).1
      · intro k hk hnot
        have hq0 : q.getNat k = 0 := by
          by_contra hne
          apply hnot
          exact List.mem_filter.mpr ⟨List.mem_range.mpr hk, bne_iff_ne.mpr hne⟩
        rw [hq0]; rfl
    have hones : ∀ l : List Nat, (∀ k ∈ l, q.getNat k * q.getNat k = 1) →
        l.foldl (fun acc k => acc + q.getNat k * q.getNat k) 0 = (l.length : Int) := by
      intro l
      have hgen : ∀ (init : Int), (∀ k ∈ l, q.getNat k * q.getNat k = 1) →
          l.foldl (fun acc k => acc + q.getNat k * q.getNat k) init = init + l.length := by
        induction l with
        | nil => intro init _; simp
        | cons x r ih =>
          intro init hall
          simp only [List.foldl_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
          rw [hall x (List.mem_cons_self ..), ih (init + 1) (fun y hy => hall y (List.mem_cons_of_mem _ hy))]
          omega
      intro hall; simpa using hgen 0 hall
    have hall1 : ∀ k ∈ nzs, q.getNat k * q.getNat k = 1 := by
      intro k hk
      have h1 := List.mem_filter.mp hk
      have hne : q.getNat k ≠ 0 := bne_iff_ne.mp h1.2
      rcases hsmall k (List.mem_range.mp h1.1) with h | h | h
      · rw [h]; rfl
      · exact absurd h hne
      · rw [h]; rfl
    rw [hones nzs hall1] at hsum
    omega
  match hnzs : nzs, hsum_nz with
  | [i, j], _ =>
    have hij : i < j := by simp at hpw; exact hpw
    have hi_mem : i ∈ nzs := hnzs ▸ List.mem_cons_self ..
    have hj_mem : j ∈ nzs := hnzs ▸ List.mem_cons_of_mem _ (List.mem_cons_self ..)
    have hi_f := List.mem_filter.mp hi_mem
    have hj_f := List.mem_filter.mp hj_mem
    have hi_lt : i < 16 := List.mem_range.mp hi_f.1
    have hj_lt : j < 16 := List.mem_range.mp hj_f.1
    have hi_ne : q.getNat i ≠ 0 := bne_iff_ne.mp hi_f.2
    have hj_ne : q.getNat j ≠ 0 := bne_iff_ne.mp hj_f.2
    have hsi : q.getNat i = 1 ∨ q.getNat i = -1 := by
      rcases hsmall i hi_lt with h | h | h <;> [exact Or.inr h; exact absurd h hi_ne; exact Or.inl h]
    have hsj : q.getNat j = 1 ∨ q.getNat j = -1 := by
      rcases hsmall j hj_lt with h | h | h <;> [exact Or.inr h; exact absurd h hj_ne; exact Or.inl h]
    refine ⟨i, j, q.getNat i, q.getNat j, hij, hj_lt, hsi, hsj, rfl, rfl, ?_⟩
    intro k hk hki hkj
    by_contra hne
    have hmem : k ∈ nzs := List.mem_filter.mpr ⟨List.mem_range.mpr hk, bne_iff_ne.mpr hne⟩
    rw [hnzs] at hmem
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with rfl | rfl <;> contradiction

private theorem vec16_normSq_one_dichotomy (q : Vec16I) (hq : dot16 q q = 1) :
    ∃ p : Nat, ∃ sp : Int,
      p < 16 ∧ (sp = 1 ∨ sp = -1) ∧ q.getNat p = sp ∧
      (∀ k, k < 16 → k ≠ p → q.getNat k = 0) := by
  have hle1 : ∀ k, k < 16 → q.getNat k * q.getNat k ≤ 1 := by
    intro k hk
    rcases q with ⟨c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15⟩
    dsimp [dot16] at hq
    have s0 := mul_self_nonneg c0; have s1 := mul_self_nonneg c1
    have s2 := mul_self_nonneg c2; have s3 := mul_self_nonneg c3
    have s4 := mul_self_nonneg c4; have s5 := mul_self_nonneg c5
    have s6 := mul_self_nonneg c6; have s7 := mul_self_nonneg c7
    have s8 := mul_self_nonneg c8; have s9 := mul_self_nonneg c9
    have s10 := mul_self_nonneg c10; have s11 := mul_self_nonneg c11
    have s12 := mul_self_nonneg c12; have s13 := mul_self_nonneg c13
    have s14 := mul_self_nonneg c14; have s15 := mul_self_nonneg c15
    interval_cases k <;> simp only [Vec16I.getNat] <;> omega
  have hsmall : ∀ k, k < 16 → q.getNat k = -1 ∨ q.getNat k = 0 ∨ q.getNat k = 1 := by
    intro k hk
    have h1 := hle1 k hk
    by_contra hc
    have : q.getNat k ≤ -2 ∨ 2 ≤ q.getNat k := by omega
    rcases this with h | h <;> nlinarith
  let nzs := (List.range 16).filter (fun k => q.getNat k != 0)
  have hnd : nzs.Nodup := List.Nodup.filter _ List.nodup_range
  have hsum_nz : nzs.length = 1 := by
    have hsum : dot16 q q = nzs.foldl (fun acc k => acc + q.getNat k * q.getNat k) 0 := by
      rw [dot16_eq_sum16]
      apply sum_range16_eq_of_support nzs hnd
      · intro k hk; exact List.mem_range.mp (List.mem_filter.mp hk).1
      · intro k hk hnot
        have hq0 : q.getNat k = 0 := by
          by_contra hne
          exact hnot (List.mem_filter.mpr ⟨List.mem_range.mpr hk, bne_iff_ne.mpr hne⟩)
        rw [hq0]; rfl
    have hones : ∀ l : List Nat, (∀ k ∈ l, q.getNat k * q.getNat k = 1) →
        l.foldl (fun acc k => acc + q.getNat k * q.getNat k) 0 = (l.length : Int) := by
      intro l
      have hgen : ∀ (init : Int), (∀ k ∈ l, q.getNat k * q.getNat k = 1) →
          l.foldl (fun acc k => acc + q.getNat k * q.getNat k) init = init + l.length := by
        induction l with
        | nil => intro init _; simp
        | cons x r ih =>
          intro init hall
          simp only [List.foldl_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
          rw [hall x (List.mem_cons_self ..), ih (init + 1) (fun y hy => hall y (List.mem_cons_of_mem _ hy))]
          omega
      intro hall; simpa using hgen 0 hall
    have hall1 : ∀ k ∈ nzs, q.getNat k * q.getNat k = 1 := by
      intro k hk
      have h1 := List.mem_filter.mp hk
      have hne : q.getNat k ≠ 0 := bne_iff_ne.mp h1.2
      rcases hsmall k (List.mem_range.mp h1.1) with h | h | h
      · rw [h]; rfl
      · exact absurd h hne
      · rw [h]; rfl
    rw [hones nzs hall1] at hsum
    omega
  match hnzs : nzs, hsum_nz with
  | [p], _ =>
    have hp_f := List.mem_filter.mp (hnzs ▸ List.mem_cons_self ..)
    have hp_lt : p < 16 := List.mem_range.mp hp_f.1
    have hp_ne : q.getNat p ≠ 0 := bne_iff_ne.mp hp_f.2
    have hsp : q.getNat p = 1 ∨ q.getNat p = -1 := by
      rcases hsmall p hp_lt with h | h | h <;> [exact Or.inr h; exact absurd h hp_ne; exact Or.inl h]
    refine ⟨p, q.getNat p, hp_lt, hsp, rfl, ?_⟩
    intro k hk hkp
    by_contra hne
    have hmem : k ∈ nzs := List.mem_filter.mpr ⟨List.mem_range.mpr hk, bne_iff_ne.mpr hne⟩
    rw [hnzs] at hmem
    simp at hmem
    exact hkp hmem

private theorem mk_bits6 (s1 s2 s3 s4 s5 s6 : Int)
    (h1 : s1 = 1 ∨ s1 = -1) (h2 : s2 = 1 ∨ s2 = -1) (h3 : s3 = 1 ∨ s3 = -1)
    (h4 : s4 = 1 ∨ s4 = -1) (h5 : s5 = 1 ∨ s5 = -1) (h6 : s6 = 1 ∨ s6 = -1) :
    ∃ b < 64, bitSign b 0 = s1 ∧ bitSign b 1 = s2 ∧ bitSign b 2 = s3 ∧
              bitSign b 3 = s4 ∧ bitSign b 4 = s5 ∧ bitSign b 5 = s6 := by
  let d1 : Nat := if s1 == -1 then 1 else 0
  let d2 : Nat := if s2 == -1 then 1 else 0
  let d3 : Nat := if s3 == -1 then 1 else 0
  let d4 : Nat := if s4 == -1 then 1 else 0
  let d5 : Nat := if s5 == -1 then 1 else 0
  let d6 : Nat := if s6 == -1 then 1 else 0
  have hd : ∀ s : Int, s = 1 ∨ s = -1 →
      (if s == -1 then (1 : Nat) else 0) < 2 ∧
      (if (if s == -1 then (1 : Nat) else 0) == 1 then (-1 : Int) else 1) = s := by
    intro s hs; rcases hs with rfl | rfl <;> decide
  have e1 := hd s1 h1; have e2 := hd s2 h2; have e3 := hd s3 h3
  have e4 := hd s4 h4; have e5 := hd s5 h5; have e6 := hd s6 h6
  let b : Nat := d1 + 2 * d2 + 4 * d3 + 8 * d4 + 16 * d5 + 32 * d6
  refine ⟨b, by omega, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold bitSign; rw [show (b / 2 ^ 0) % 2 = d1 by omega]; exact e1.2
  · unfold bitSign; rw [show (b / 2 ^ 1) % 2 = d2 by omega]; exact e2.2
  · unfold bitSign; rw [show (b / 2 ^ 2) % 2 = d3 by omega]; exact e3.2
  · unfold bitSign; rw [show (b / 2 ^ 3) % 2 = d4 by omega]; exact e4.2
  · unfold bitSign; rw [show (b / 2 ^ 4) % 2 = d5 by omega]; exact e5.2
  · unfold bitSign; rw [show (b / 2 ^ 5) % 2 = d6 by omega]; exact e6.2

private theorem mk_bits7 (s0 s1 s2 s3 s4 s5 s6 : Int)
    (h0 : s0 = 1 ∨ s0 = -1) (h1 : s1 = 1 ∨ s1 = -1) (h2 : s2 = 1 ∨ s2 = -1)
    (h3 : s3 = 1 ∨ s3 = -1) (h4 : s4 = 1 ∨ s4 = -1) (h5 : s5 = 1 ∨ s5 = -1)
    (h6 : s6 = 1 ∨ s6 = -1) :
    ∃ b < 128, bitSign b 0 = s0 ∧ bitSign b 1 = s1 ∧ bitSign b 2 = s2 ∧
               bitSign b 3 = s3 ∧ bitSign b 4 = s4 ∧ bitSign b 5 = s5 ∧ bitSign b 6 = s6 := by
  let d0 : Nat := if s0 == -1 then 1 else 0
  let d1 : Nat := if s1 == -1 then 1 else 0
  let d2 : Nat := if s2 == -1 then 1 else 0
  let d3 : Nat := if s3 == -1 then 1 else 0
  let d4 : Nat := if s4 == -1 then 1 else 0
  let d5 : Nat := if s5 == -1 then 1 else 0
  let d6 : Nat := if s6 == -1 then 1 else 0
  have hd : ∀ s : Int, s = 1 ∨ s = -1 →
      (if s == -1 then (1 : Nat) else 0) < 2 ∧
      (if (if s == -1 then (1 : Nat) else 0) == 1 then (-1 : Int) else 1) = s := by
    intro s hs; rcases hs with rfl | rfl <;> decide
  have e0 := hd s0 h0; have e1 := hd s1 h1; have e2 := hd s2 h2; have e3 := hd s3 h3
  have e4 := hd s4 h4; have e5 := hd s5 h5; have e6 := hd s6 h6
  let b : Nat := d0 + 2 * d1 + 4 * d2 + 8 * d3 + 16 * d4 + 32 * d5 + 64 * d6
  refine ⟨b, by omega, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold bitSign; rw [show (b / 2 ^ 0) % 2 = d0 by omega]; exact e0.2
  · unfold bitSign; rw [show (b / 2 ^ 1) % 2 = d1 by omega]; exact e1.2
  · unfold bitSign; rw [show (b / 2 ^ 2) % 2 = d2 by omega]; exact e2.2
  · unfold bitSign; rw [show (b / 2 ^ 3) % 2 = d3 by omega]; exact e3.2
  · unfold bitSign; rw [show (b / 2 ^ 4) % 2 = d4 by omega]; exact e4.2
  · unfold bitSign; rw [show (b / 2 ^ 5) % 2 = d5 by omega]; exact e5.2
  · unfold bitSign; rw [show (b / 2 ^ 6) % 2 = d6 by omega]; exact e6.2

private theorem sum_range16_ge_subset {f : Nat → Int} (hf : ∀ i, i < 16 → 0 ≤ f i)
    (l : List Nat) (hnd : l.Nodup) (hlt : ∀ i ∈ l, i < 16) :
    l.foldl (fun acc i => acc + f i) 0 ≤ (List.range 16).foldl (fun acc i => acc + f i) 0 := by
  let g : Nat → Int := fun i => if i ∈ l then f i else 0
  have h1 : (List.range 16).foldl (fun acc i => acc + g i) 0 =
      l.foldl (fun acc i => acc + f i) 0 := by
    rw [sum_range16_eq_of_support l hnd hlt (fun i _ hnot => by simp [g, hnot])]
    have hgen : ∀ (xs : List Nat) (init : Int), (∀ x ∈ xs, x ∈ l) →
        xs.foldl (fun acc i => acc + g i) init = xs.foldl (fun acc i => acc + f i) init := by
      intro xs
      induction xs with
      | nil => intro _ _; rfl
      | cons x rest ih =>
        intro init hall
        simp only [List.foldl_cons, g, hall x (List.mem_cons_self ..), ↓reduceIte]
        exact ih _ (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    exact hgen l 0 (fun _ h => h)
  rw [← h1]
  have hle : ∀ (xs : List Nat) (a b : Int), a ≤ b → (∀ x ∈ xs, x < 16) →
      xs.foldl (fun acc i => acc + g i) a ≤ xs.foldl (fun acc i => acc + f i) b := by
    intro xs
    induction xs with
    | nil => intro a b hab _; exact hab
    | cons x rest ih =>
      intro a b hab hall
      simp only [List.foldl_cons]
      apply ih _ _ _ (fun y hy => hall y (List.mem_cons_of_mem _ hy))
      have hgx : g x ≤ f x := by
        dsimp [g]; split
        · exact le_refl _
        · exact hf x (hall x (List.mem_cons_self ..))
      omega
  exact hle (List.range 16) 0 0 (le_refl 0) (fun x hx => List.mem_range.mp hx)

private theorem sum_range16_split_sup (f : Nat → Int) (sup : List Nat)
    (hnd : sup.Nodup) (hlt : ∀ i ∈ sup, i < 16) :
    (List.range 16).foldl (fun acc i => acc + f i) 0 =
    sup.foldl (fun acc i => acc + f i) 0 +
    ((List.range 16).filter (fun i => !sup.contains i)).foldl (fun acc i => acc + f i) 0 := by
  let f1 : Nat → Int := fun i => if i ∈ sup then f i else 0
  let f2 : Nat → Int := fun i => if i ∈ sup then 0 else f i
  have hadd : ∀ (xs : List Nat) (a b : Int),
      xs.foldl (fun acc i => acc + f i) (a + b) =
      xs.foldl (fun acc i => acc + f1 i) a + xs.foldl (fun acc i => acc + f2 i) b := by
    intro xs
    induction xs with
    | nil => intro _ _; rfl
    | cons x rest ih =>
      intro a b
      simp only [List.foldl_cons]
      have hfx : f x = f1 x + f2 x := by dsimp [f1, f2]; split <;> omega
      have hstep : a + b + f x = (a + f1 x) + (b + f2 x) := by omega
      rw [hstep, ih (a + f1 x) (b + f2 x)]
  have h0 := hadd (List.range 16) 0 0
  simp only [Int.zero_add] at h0
  rw [h0]
  congr 1
  · rw [sum_range16_eq_of_support sup hnd hlt (fun i _ hnot => by simp [f1, hnot])]
    have hgen : ∀ (xs : List Nat) (init : Int), (∀ x ∈ xs, x ∈ sup) →
        xs.foldl (fun acc i => acc + f1 i) init = xs.foldl (fun acc i => acc + f i) init := by
      intro xs; induction xs with
      | nil => intro _ _; rfl
      | cons x r ih =>
        intro init hall
        simp only [List.foldl_cons, f1, hall x (List.mem_cons_self ..), ↓reduceIte]
        exact ih _ (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    exact hgen sup 0 (fun _ h => h)
  · let outers := (List.range 16).filter (fun i => !sup.contains i)
    have hnd_o : outers.Nodup := List.Nodup.filter _ List.nodup_range
    have hlt_o : ∀ i ∈ outers, i < 16 := fun i hi => List.mem_range.mp (List.mem_filter.mp hi).1
    rw [sum_range16_eq_of_support outers hnd_o hlt_o (fun i hi hnot => by
      have hm : i ∈ sup := by
        by_contra hns
        exact hnot (List.mem_filter.mpr ⟨List.mem_range.mpr hi, (list_not_contains_true_iff _ _).mpr hns⟩)
      simp [f2, hm])]
    have hgen : ∀ (xs : List Nat) (init : Int), (∀ x ∈ xs, x ∉ sup) →
        xs.foldl (fun acc i => acc + f2 i) init = xs.foldl (fun acc i => acc + f i) init := by
      intro xs; induction xs with
      | nil => intro _ _; rfl
      | cons x r ih =>
        intro init hall
        simp only [List.foldl_cons, f2, hall x (List.mem_cons_self ..), ↓reduceIte]
        exact ih _ (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    exact hgen outers 0 (fun x hx => (list_not_contains_true_iff _ _).mp (List.mem_filter.mp hx).2)

/-- Full exhaustiveness of `bw16R8Half`: EVERY norm²-8 vector of `BW₁₆` lies in `bw16R8Half` or `-bw16R8Half`. -/
theorem bw16R8Half_exhaustive (v : Vec16I) (hv : InBW16 v) (hn : dot16 v v = 8) :
    v ∈ bw16R8Half ∨ Vec16I.neg v ∈ bw16R8Half := by
  rw [bw16R8Half_eq_pub]
  rcases hv with ⟨a0, a1, a2, a3, a4, q, ⟨kq, hqSum⟩, hvEq⟩
  by_cases hnonconst : (a1 || a2 || a3 || a4) = true
  · -- Weight-8 RM(1,4) codeword!
    let sup := rm14Supp a0 a1 a2 a3 a4
    have hs : sup ∈ rm14Weight8Supports :=
      (rm14Weight8Supports_mem_iff sup).mpr ⟨a0, a1, a2, a3, a4, hnonconst, rfl⟩
    rcases sup_eq_eight hs with ⟨s0, s1, s2, s3, s4, s5, s6, s7, hsup, hord⟩
    have hnd : sup.Nodup := hsup ▸ nodup_eight_of_ord hord
    have hlt : ∀ i ∈ sup, i < 16 := by
      rcases hord with ⟨h01, h12, h23, h34, h45, h56, h67, h7lt⟩
      rw [hsup]; intro i hi; simp only [List.mem_cons, List.not_mem_nil, or_false] at hi; omega
    have hv_coord : ∀ i, i < 16 →
        v.getNat i = (if i ∈ sup then 1 else 0) + 2 * q.getNat i := by
      intro i hi
      rw [hvEq, Vec16I.getNat_add_smul2 _ q i hi, rm14Codeword_getNat a0 a1 a2 a3 a4 i hi]
    have hodd_sup : ∀ i ∈ sup, v.getNat i % 2 ≠ 0 := by
      intro i hi
      rw [hv_coord i (hlt i hi)]; simp [hi]
    have hsq_ge1 : ∀ i ∈ sup, 1 ≤ v.getNat i * v.getNat i := fun i hi =>
      odd_sq_ge_one _ (hodd_sup i hi)
    -- Split dot16 v v = sum over sup + sum over outers!
    have hsplit := sum_range16_split_sup (fun i => v.getNat i * v.getNat i) sup hnd hlt
    rw [← dot16_eq_sum16, hn] at hsplit
    have hout_nonneg : 0 ≤ ((List.range 16).filter (fun i => !sup.contains i)).foldl
        (fun acc i => acc + v.getNat i * v.getNat i) 0 := by
      have hgen : ∀ (xs : List Nat) (a : Int), 0 ≤ a →
          0 ≤ xs.foldl (fun acc i => acc + v.getNat i * v.getNat i) a := by
        intro xs; induction xs with
        | nil => intro _ ha; exact ha
        | cons x r ih =>
          intro a ha; simp only [List.foldl_cons]
          exact ih _ (by have := mul_self_nonneg (v.getNat x); omega)
      exact hgen _ 0 (le_refl 0)
    have hsup_eq8 : sup.foldl (fun acc i => acc + v.getNat i * v.getNat i) 0 = 8 ∧
        ((List.range 16).filter (fun i => !sup.contains i)).foldl
          (fun acc i => acc + v.getNat i * v.getNat i) 0 = 0 := by
      rw [hsup] at hsplit hout_nonneg ⊢
      simp only [List.foldl_cons, List.foldl_nil, Int.zero_add] at hsplit ⊢
      have g0 := hsq_ge1 s0 (by rw [hsup]; simp); have g1 := hsq_ge1 s1 (by rw [hsup]; simp)
      have g2 := hsq_ge1 s2 (by rw [hsup]; simp); have g3 := hsq_ge1 s3 (by rw [hsup]; simp)
      have g4 := hsq_ge1 s4 (by rw [hsup]; simp); have g5 := hsq_ge1 s5 (by rw [hsup]; simp)
      have g6 := hsq_ge1 s6 (by rw [hsup]; simp); have g7 := hsq_ge1 s7 (by rw [hsup]; simp)
      omega
    -- Therefore EVERY coord in sup has v_i^2 = 1 (i.e. ±1) and EVERY coord outside sup is 0!
    have hpm : ∀ i ∈ sup, v.getNat i = 1 ∨ v.getNat i = -1 := by
      intro i hi
      by_contra hne
      push_neg at hne
      have h9 := odd_sq_ge_nine_of_ne _ (hodd_sup i hi) hne.1 hne.2
      have h8 := hsup_eq8.1
      rw [hsup] at h8 hi
      simp only [List.foldl_cons, List.foldl_nil, Int.zero_add] at h8
      have g0 := hsq_ge1 s0 (by rw [hsup]; simp); have g1 := hsq_ge1 s1 (by rw [hsup]; simp)
      have g2 := hsq_ge1 s2 (by rw [hsup]; simp); have g3 := hsq_ge1 s3 (by rw [hsup]; simp)
      have g4 := hsq_ge1 s4 (by rw [hsup]; simp); have g5 := hsq_ge1 s5 (by rw [hsup]; simp)
      have g6 := hsq_ge1 s6 (by rw [hsup]; simp); have g7 := hsq_ge1 s7 (by rw [hsup]; simp)
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hi
      rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
    have hout_zero : ∀ k, k < 16 → k ∉ sup → v.getNat k = 0 := by
      intro k hk hnot
      have hmem : k ∈ (List.range 16).filter (fun i => !sup.contains i) :=
        List.mem_filter.mpr ⟨List.mem_range.mpr hk, (list_not_contains_true_iff _ _).mpr hnot⟩
      have hle : ∀ (xs : List Nat) (a : Int), 0 ≤ a → k ∈ xs →
          v.getNat k * v.getNat k ≤ xs.foldl (fun acc i => acc + v.getNat i * v.getNat i) a := by
        intro xs; induction xs with
        | nil => intro _ _ hm; cases hm
        | cons x r ih =>
          intro a ha hm
          simp only [List.foldl_cons]
          rcases List.mem_cons.mp hm with rfl | hr
          · have hmono : ∀ (ys : List Nat) (c : Int),
                c ≤ ys.foldl (fun acc i => acc + v.getNat i * v.getNat i) c := by
              intro ys; induction ys with
              | nil => intro _; exact le_refl _
              | cons y r2 ih2 =>
                intro c; simp only [List.foldl_cons]
                have := mul_self_nonneg (v.getNat y)
                exact le_trans (by omega) (ih2 _)
            exact le_trans (by omega) (hmono r _)
          · exact ih _ (by have := mul_self_nonneg (v.getNat x); omega) hr
      have hsq0 : v.getNat k * v.getNat k ≤ 0 := hsup_eq8.2 ▸ hle _ 0 (le_refl 0) hmem
      nlinarith
    -- Check product of signs on sup is +1 (from q.coordSum = 2 * kq)!
    have hq_zero_out : ∀ k, k < 16 → k ∉ sup → q.getNat k = 0 := by
      intro k hk hnot
      have hc := hv_coord k hk; rw [hout_zero k hk hnot] at hc; simp [hnot] at hc; omega
    have hq_sup : ∀ i ∈ sup, q.getNat i = (v.getNat i - 1) / 2 := by
      intro i hi
      have hc := hv_coord i (hlt i hi); simp [hi] at hc; omega
    have hprod1 : v.getNat s0 * v.getNat s1 * v.getNat s2 * v.getNat s3 *
        v.getNat s4 * v.getNat s5 * v.getNat s6 * v.getNat s7 = 1 := by
      have hqs : q.coordSum % 2 = 0 := by rw [hqSum]; omega
      rw [coordSum_eq_sum16, sum_range16_eq_of_support sup hnd hlt hq_zero_out] at hqs
      rw [hsup] at hqs
      simp only [List.foldl_cons, List.foldl_nil, Int.zero_add] at hqs
      rw [hq_sup s0 (by rw [hsup]; simp), hq_sup s1 (by rw [hsup]; simp),
          hq_sup s2 (by rw [hsup]; simp), hq_sup s3 (by rw [hsup]; simp),
          hq_sup s4 (by rw [hsup]; simp), hq_sup s5 (by rw [hsup]; simp),
          hq_sup s6 (by rw [hsup]; simp), hq_sup s7 (by rw [hsup]; simp)] at hqs
      have hp := neg_one_count_parity (v.getNat s0) (v.getNat s1) (v.getNat s2) (v.getNat s3)
        (v.getNat s4) (v.getNat s5) (v.getNat s6) (v.getNat s7)
        (hpm s0 (by rw [hsup]; simp)) (hpm s1 (by rw [hsup]; simp))
        (hpm s2 (by rw [hsup]; simp)) (hpm s3 (by rw [hsup]; simp))
        (hpm s4 (by rw [hsup]; simp)) (hpm s5 (by rw [hsup]; simp))
        (hpm s6 (by rw [hsup]; simp)) (hpm s7 (by rw [hsup]; simp))
      rw [hqs] at hp
      by_contra hne
      simp [hne] at hp
    -- Helper: any vector w with w_s0 = 1, w_si in {±1}, prod = 1, 0 outside sup is in bw16R8W8Pub!
    have hmem_w8 : ∀ w : Vec16I, w.getNat s0 = 1 →
        (w.getNat s1 = 1 ∨ w.getNat s1 = -1) → (w.getNat s2 = 1 ∨ w.getNat s2 = -1) →
        (w.getNat s3 = 1 ∨ w.getNat s3 = -1) → (w.getNat s4 = 1 ∨ w.getNat s4 = -1) →
        (w.getNat s5 = 1 ∨ w.getNat s5 = -1) → (w.getNat s6 = 1 ∨ w.getNat s6 = -1) →
        (w.getNat s7 = 1 ∨ w.getNat s7 = -1) →
        w.getNat s0 * w.getNat s1 * w.getNat s2 * w.getNat s3 *
          w.getNat s4 * w.getNat s5 * w.getNat s6 * w.getNat s7 = 1 →
        (∀ k, k < 16 → k ∉ sup → w.getNat k = 0) →
        w ∈ bw16R8W8Pub := by
      intro w hw0 hw1 hw2 hw3 hw4 hw5 hw6 hw7 hwp hwz
      rcases mk_bits6 (w.getNat s1) (w.getNat s2) (w.getNat s3) (w.getNat s4) (w.getNat s5) (w.getNat s6)
        hw1 hw2 hw3 hw4 hw5 hw6 with ⟨b, hb, eb1, eb2, eb3, eb4, eb5, eb6⟩
      have heqw : w = vec16OfEntries (entriesR8 b s0 s1 s2 s3 s4 s5 s6 s7) := by
        apply Vec16I.ext_getNat
        intro k hk
        have cc := vec_r8w8_coords b s0 s1 s2 s3 s4 s5 s6 s7 hord
        by_cases hkm : k ∈ sup
        · rw [hsup] at hkm
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hkm
          rcases hkm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          · rw [hw0, cc.1]
          · rw [cc.2.1, eb1]
          · rw [cc.2.2.1, eb2]
          · rw [cc.2.2.2.1, eb3]
          · rw [cc.2.2.2.2.1, eb4]
          · rw [cc.2.2.2.2.2.1, eb5]
          · rw [cc.2.2.2.2.2.2.1, eb6]
          · rw [cc.2.2.2.2.2.2.2.1, eb1, eb2, eb3, eb4, eb5, eb6]
            rw [hw0] at hwp
            have hp6 : (((((1 * w.getNat s1) * w.getNat s2) * w.getNat s3) * w.getNat s4) * w.getNat s5) * w.getNat s6 = 1 ∨
                (((((1 * w.getNat s1) * w.getNat s2) * w.getNat s3) * w.getNat s4) * w.getNat s5) * w.getNat s6 = -1 :=
              sign_prod_sq (sign_prod_sq (sign_prod_sq (sign_prod_sq (sign_prod_sq (sign_prod_sq (Or.inl rfl) hw1) hw2) hw3) hw4) hw5) hw6
            rcases hp6 with h6 | h6 <;> rcases hw7 with h7 | h7 <;>
              (rw [h6, h7] at hwp ⊢; try omega)
        · rw [hwz k hk hkm, cc.2.2.2.2.2.2.2.2 k hk (hsup ▸ hkm)]
      rw [heqw]
      unfold bw16R8W8Pub
      rw [List.mem_flatMap]
      refine ⟨sup, hs, ?_⟩
      rw [hsup]
      exact List.mem_map.mpr ⟨b, List.mem_range.mpr hb, rfl⟩
    rcases hpm s0 (by rw [hsup]; simp) with h0 | h0
    · left; rw [List.mem_append]; right
      exact hmem_w8 v h0
        (hpm s1 (by rw [hsup]; simp)) (hpm s2 (by rw [hsup]; simp))
        (hpm s3 (by rw [hsup]; simp)) (hpm s4 (by rw [hsup]; simp))
        (hpm s5 (by rw [hsup]; simp)) (hpm s6 (by rw [hsup]; simp))
        (hpm s7 (by rw [hsup]; simp)) hprod1 hout_zero
    · right; rw [List.mem_append]; right
      have hneg_pm : ∀ i ∈ sup, (Vec16I.neg v).getNat i = 1 ∨ (Vec16I.neg v).getNat i = -1 := by
        intro i hi; rw [Vec16I.getNat_neg]
        rcases hpm i hi with h | h <;> rw [h] <;> simp
      refine hmem_w8 (Vec16I.neg v) (by rw [Vec16I.getNat_neg, h0]; rfl)
        (hneg_pm s1 (by rw [hsup]; simp)) (hneg_pm s2 (by rw [hsup]; simp))
        (hneg_pm s3 (by rw [hsup]; simp)) (hneg_pm s4 (by rw [hsup]; simp))
        (hneg_pm s5 (by rw [hsup]; simp)) (hneg_pm s6 (by rw [hsup]; simp))
        (hneg_pm s7 (by rw [hsup]; simp)) ?_ ?_
      · simp only [Vec16I.getNat_neg]
        have : (-v.getNat s0) * (-v.getNat s1) * (-v.getNat s2) * (-v.getNat s3) *
            (-v.getNat s4) * (-v.getNat s5) * (-v.getNat s6) * (-v.getNat s7) =
            v.getNat s0 * v.getNat s1 * v.getNat s2 * v.getNat s3 *
            v.getNat s4 * v.getNat s5 * v.getNat s6 * v.getNat s7 := by ring
        rw [this, hprod1]
      · intro k hk hnot; rw [Vec16I.getNat_neg, hout_zero k hk hnot]; rfl
  · -- Constant codeword (a1 = a2 = a3 = a4 = false)!
    have ha1 : a1 = false := by cases a1 <;> simp at hnonconst ⊢
    have ha2 : a2 = false := by cases a2 <;> simp [ha1] at hnonconst ⊢
    have ha3 : a3 = false := by cases a3 <;> simp [ha1, ha2] at hnonconst ⊢
    have ha4 : a4 = false := by cases a4 <;> simp [ha1, ha2, ha3] at hnonconst ⊢
    subst ha1 ha2 ha3 ha4
    cases a0
    · -- c = 0 => v = 2*q, dot16 q q = 2!
      have hv2q : v = Vec16I.smul 2 q := by
        have hcz : rm14Codeword false false false false false = ⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩ := by
          decide +kernel
        rw [hvEq, hcz]; cases q
        simp only [Vec16I.add, Vec16I.smul]
        congr 1 <;> omega
      have hq2 : dot16 q q = 2 := by
        have h4 : dot16 (Vec16I.smul 2 q) (Vec16I.smul 2 q) = 4 * dot16 q q := by
          cases q; unfold dot16 Vec16I.smul; ring
        rw [hv2q, h4] at hn; omega
      rcases vec16_normSq_two_dichotomy q hq2 with ⟨i, j, si, sj, hij, hjlt, hsi, hsj, hqi, hqj, hqz⟩
      have hv_get : ∀ k, v.getNat k = 2 * q.getNat k := by
        intro k; rw [hv2q]; cases q; match k with
        | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 => rfl
        | n + 16 => simp [Vec16I.getNat]
      rcases hsi with rfl | rfl
      · left; rw [List.mem_append]; left
        exact mem_bw16R8Pairs_of_two_entries (by omega) hjlt hij hsj
          (by rw [hv_get i, hqi]; rfl) (by rw [hv_get j, hqj])
          (fun k hk hki hkj => by rw [hv_get k, hqz k hk hki hkj]; rfl)
      · right; rw [List.mem_append]; left
        have hnsj : -sj = 1 ∨ -sj = -1 := by rcases hsj with rfl | rfl <;> simp
        exact mem_bw16R8Pairs_of_two_entries (by omega) hjlt hij hnsj
          (by rw [Vec16I.getNat_neg, hv_get i, hqi]; rfl)
          (by rw [Vec16I.getNat_neg, hv_get j, hqj]; ring)
          (fun k hk hki hkj => by rw [Vec16I.getNat_neg, hv_get k, hqz k hk hki hkj]; rfl)
    · -- c = (1,...,1) => all 16 coords odd => dot16 v v >= 16, contradicting 8!
      exfalso
      have hall_odd : ∀ i, i < 16 → 1 ≤ v.getNat i * v.getNat i := by
        intro i hi
        apply odd_sq_ge_one
        rw [hvEq, Vec16I.getNat_add_smul2 _ q i hi]
        have h1 : (rm14Codeword true false false false false).getNat i = 1 := by
          interval_cases i <;> decide +kernel
        rw [h1]; omega
      cases v; dsimp [dot16] at hn
      have g0 := hall_odd 0 (by omega); have g1 := hall_odd 1 (by omega)
      have g2 := hall_odd 2 (by omega); have g3 := hall_odd 3 (by omega)
      have g4 := hall_odd 4 (by omega); have g5 := hall_odd 5 (by omega)
      have g6 := hall_odd 6 (by omega); have g7 := hall_odd 7 (by omega)
      have g8 := hall_odd 8 (by omega); have g9 := hall_odd 9 (by omega)
      have g10 := hall_odd 10 (by omega); have g11 := hall_odd 11 (by omega)
      have g12 := hall_odd 12 (by omega); have g13 := hall_odd 13 (by omega)
      have g14 := hall_odd 14 (by omega); have g15 := hall_odd 15 (by omega)
      simp only [Vec16I.getNat] at g0 g1 g2 g3 g4 g5 g6 g7 g8 g9 g10 g11 g12 g13 g14 g15
      omega

/-- Full exhaustiveness of `bw16R12Half`: EVERY norm²-12 vector of `BW₁₆` lies in `bw16R12Half` or `-bw16R12Half`. -/
theorem bw16R12Half_exhaustive (v : Vec16I) (hv : InBW16 v) (hn : dot16 v v = 12) :
    v ∈ bw16R12Half ∨ Vec16I.neg v ∈ bw16R12Half := by
  rw [bw16R12Half_eq_pub]
  rcases hv with ⟨a0, a1, a2, a3, a4, q, ⟨kq, hqSum⟩, hvEq⟩
  by_cases hnonconst : (a1 || a2 || a3 || a4) = true
  · -- Weight-8 RM(1,4) codeword!
    let sup := rm14Supp a0 a1 a2 a3 a4
    have hs : sup ∈ rm14Weight8Supports :=
      (rm14Weight8Supports_mem_iff sup).mpr ⟨a0, a1, a2, a3, a4, hnonconst, rfl⟩
    rcases sup_eq_eight hs with ⟨s0, s1, s2, s3, s4, s5, s6, s7, hsup, hord⟩
    have hnd : sup.Nodup := hsup ▸ nodup_eight_of_ord hord
    have hlt : ∀ i ∈ sup, i < 16 := by
      rcases hord with ⟨h01, h12, h23, h34, h45, h56, h67, h7lt⟩
      rw [hsup]; intro i hi; simp only [List.mem_cons, List.not_mem_nil, or_false] at hi; omega
    have hv_coord : ∀ i, i < 16 →
        v.getNat i = (if i ∈ sup then 1 else 0) + 2 * q.getNat i := by
      intro i hi
      rw [hvEq, Vec16I.getNat_add_smul2 _ q i hi, rm14Codeword_getNat a0 a1 a2 a3 a4 i hi]
    have hodd_sup : ∀ i ∈ sup, v.getNat i % 2 ≠ 0 := by
      intro i hi; rw [hv_coord i (hlt i hi)]; simp [hi]
    have hsq_ge1 : ∀ i ∈ sup, 1 ≤ v.getNat i * v.getNat i := fun i hi =>
      odd_sq_ge_one _ (hodd_sup i hi)
    have hsplit := sum_range16_split_sup (fun i => v.getNat i * v.getNat i) sup hnd hlt
    rw [← dot16_eq_sum16, hn] at hsplit
    have hout_nonneg : 0 ≤ ((List.range 16).filter (fun i => !sup.contains i)).foldl
        (fun acc i => acc + v.getNat i * v.getNat i) 0 := by
      have hgen : ∀ (xs : List Nat) (a : Int), 0 ≤ a →
          0 ≤ xs.foldl (fun acc i => acc + v.getNat i * v.getNat i) a := by
        intro xs; induction xs with
        | nil => intro _ ha; exact ha
        | cons x r ih =>
          intro a ha; simp only [List.foldl_cons]
          exact ih _ (by have := mul_self_nonneg (v.getNat x); omega)
      exact hgen _ 0 (le_refl 0)
    -- Every coord in sup must be ±1 (otherwise >= 9 + 7 = 16 > 12)!
    have hpm : ∀ i ∈ sup, v.getNat i = 1 ∨ v.getNat i = -1 := by
      intro i hi
      by_contra hne
      push_neg at hne
      have h9 := odd_sq_ge_nine_of_ne _ (hodd_sup i hi) hne.1 hne.2
      rw [hsup] at hsplit hout_nonneg hi
      simp only [List.foldl_cons, List.foldl_nil, Int.zero_add] at hsplit
      have g0 := hsq_ge1 s0 (by rw [hsup]; simp); have g1 := hsq_ge1 s1 (by rw [hsup]; simp)
      have g2 := hsq_ge1 s2 (by rw [hsup]; simp); have g3 := hsq_ge1 s3 (by rw [hsup]; simp)
      have g4 := hsq_ge1 s4 (by rw [hsup]; simp); have g5 := hsq_ge1 s5 (by rw [hsup]; simp)
      have g6 := hsq_ge1 s6 (by rw [hsup]; simp); have g7 := hsq_ge1 s7 (by rw [hsup]; simp)
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hi
      rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
    -- Therefore sum over sup = 8, so sum over outers = 4!
    have hsup_eq8 : sup.foldl (fun acc i => acc + v.getNat i * v.getNat i) 0 = 8 := by
      rw [hsup]; simp only [List.foldl_cons, List.foldl_nil, Int.zero_add]
      have f1 : ∀ i ∈ sup, v.getNat i * v.getNat i = 1 := fun i hi => by
        rcases hpm i hi with h | h <;> rw [h] <;> rfl
      rw [f1 s0 (by rw [hsup]; simp), f1 s1 (by rw [hsup]; simp),
          f1 s2 (by rw [hsup]; simp), f1 s3 (by rw [hsup]; simp),
          f1 s4 (by rw [hsup]; simp), f1 s5 (by rw [hsup]; simp),
          f1 s6 (by rw [hsup]; simp), f1 s7 (by rw [hsup]; simp)]
      rfl
    have hout_eq4 : ((List.range 16).filter (fun i => !sup.contains i)).foldl
        (fun acc i => acc + v.getNat i * v.getNat i) 0 = 4 := by omega
    -- Build q_out = q restricted to outers! Its norm² is 1!
    let qOut : Vec16I :=
      ⟨if 0 ∈ sup then 0 else q.c0, if 1 ∈ sup then 0 else q.c1,
       if 2 ∈ sup then 0 else q.c2, if 3 ∈ sup then 0 else q.c3,
       if 4 ∈ sup then 0 else q.c4, if 5 ∈ sup then 0 else q.c5,
       if 6 ∈ sup then 0 else q.c6, if 7 ∈ sup then 0 else q.c7,
       if 8 ∈ sup then 0 else q.c8, if 9 ∈ sup then 0 else q.c9,
       if 10 ∈ sup then 0 else q.c10, if 11 ∈ sup then 0 else q.c11,
       if 12 ∈ sup then 0 else q.c12, if 13 ∈ sup then 0 else q.c13,
       if 14 ∈ sup then 0 else q.c14, if 15 ∈ sup then 0 else q.c15⟩
    have hqOut_get : ∀ i, i < 16 → qOut.getNat i = if i ∈ sup then 0 else q.getNat i := by
      intro i hi; dsimp only [qOut]; cases q; interval_cases i <;> rfl
    have hqOut_norm1 : dot16 qOut qOut = 1 := by
      have h4 : 4 * dot16 qOut qOut = 4 := by
        rw [dot16_eq_sum16]
        let outers := (List.range 16).filter (fun i => !sup.contains i)
        have hnd_o : outers.Nodup := List.Nodup.filter _ List.nodup_range
        have hlt_o : ∀ i ∈ outers, i < 16 := fun i hi => List.mem_range.mp (List.mem_filter.mp hi).1
        rw [sum_range16_eq_of_support outers hnd_o hlt_o (fun i hi hnot => by
          have hm : i ∈ sup := by
            by_contra hns; exact hnot (List.mem_filter.mpr ⟨List.mem_range.mpr hi, (list_not_contains_true_iff _ _).mpr hns⟩)
          rw [hqOut_get i hi]; simp [hm])]
        have hmul4 : ∀ (xs : List Nat) (a : Int), (∀ x ∈ xs, x < 16 ∧ x ∉ sup) →
            4 * xs.foldl (fun acc i => acc + qOut.getNat i * qOut.getNat i) a =
            xs.foldl (fun acc i => acc + v.getNat i * v.getNat i) (4 * a) := by
          intro xs; induction xs with
          | nil => intro _ _; rfl
          | cons x r ih =>
            intro a hall
            simp only [List.foldl_cons]
            have hx := hall x (List.mem_cons_self ..)
            have hqox := hqOut_get x hx.1; simp [hx.2] at hqox
            have hvx := hv_coord x hx.1; simp [hx.2] at hvx
            have hstep : 4 * (a + qOut.getNat x * qOut.getNat x) = 4 * a + v.getNat x * v.getNat x := by
              rw [hqox, hvx]; ring
            rw [ih _ (fun y hy => hall y (List.mem_cons_of_mem _ hy)), hstep]
        have h := hmul4 outers 0 (fun x hx => by
          have hf := List.mem_filter.mp hx
          exact ⟨List.mem_range.mp hf.1, (list_not_contains_true_iff _ _).mp hf.2⟩)
        simp only [Int.mul_zero] at h
        rw [h]; exact hout_eq4
      omega
    rcases vec16_normSq_one_dichotomy qOut hqOut_norm1 with ⟨pOut, sp, hpLt, hsp, hqOutP, hqOutZ⟩
    have hpNotSup : pOut ∉ sup := by
      intro hmem
      have := hqOut_get pOut hpLt
      simp [hmem] at this
      rw [hqOutP] at this
      rcases hsp with rfl | rfl <;> omega
    have hqP : q.getNat pOut = sp := by
      have := hqOut_get pOut hpLt; simp [hpNotSup] at this; rw [← this, hqOutP]
    have hvP : v.getNat pOut = 2 * sp := by
      have := hv_coord pOut hpLt; simp [hpNotSup] at this; rw [this, hqP]
    have hqOut_zero_other : ∀ k, k < 16 → k ≠ pOut → k ∉ sup → q.getNat k = 0 := by
      intro k hk hkp hns
      have := hqOut_get k hk; simp [hns] at this; rw [← this, hqOutZ k hk hkp]
    have hv_zero_other : ∀ k, k < 16 → k ≠ pOut → k ∉ sup → v.getNat k = 0 := by
      intro k hk hkp hns
      have := hv_coord k hk; simp [hns] at this; rw [this, hqOut_zero_other k hk hkp hns]; rfl
    -- Check product of signs on sup is -1 (since q_pOut = ±1 is odd and q.coordSum is even)!
    have hq_sup : ∀ i ∈ sup, q.getNat i = (v.getNat i - 1) / 2 := by
      intro i hi; have hc := hv_coord i (hlt i hi); simp [hi] at hc; omega
    have hprodNeg1 : v.getNat s0 * v.getNat s1 * v.getNat s2 * v.getNat s3 *
        v.getNat s4 * v.getNat s5 * v.getNat s6 * v.getNat s7 = -1 := by
      have hqs : q.coordSum % 2 = 0 := by rw [hqSum]; omega
      have hnd2 : (pOut :: sup).Nodup := List.nodup_cons.mpr ⟨hpNotSup, hnd⟩
      have hlt2 : ∀ i ∈ pOut :: sup, i < 16 := fun i hi => by
        rcases List.mem_cons.mp hi with rfl | h2; exact hpLt; exact hlt i h2
      rw [coordSum_eq_sum16, sum_range16_eq_of_support (pOut :: sup) hnd2 hlt2 (fun k hk hnot => by
        simp only [List.mem_cons, not_or] at hnot; exact hqOut_zero_other k hk hnot.1 hnot.2)] at hqs
      rw [hsup] at hqs
      simp only [List.foldl_cons, List.foldl_nil, Int.zero_add, hqP] at hqs
      rw [hq_sup s0 (by rw [hsup]; simp), hq_sup s1 (by rw [hsup]; simp),
          hq_sup s2 (by rw [hsup]; simp), hq_sup s3 (by rw [hsup]; simp),
          hq_sup s4 (by rw [hsup]; simp), hq_sup s5 (by rw [hsup]; simp),
          hq_sup s6 (by rw [hsup]; simp), hq_sup s7 (by rw [hsup]; simp)] at hqs
      have hp := neg_one_count_parity (v.getNat s0) (v.getNat s1) (v.getNat s2) (v.getNat s3)
        (v.getNat s4) (v.getNat s5) (v.getNat s6) (v.getNat s7)
        (hpm s0 (by rw [hsup]; simp)) (hpm s1 (by rw [hsup]; simp))
        (hpm s2 (by rw [hsup]; simp)) (hpm s3 (by rw [hsup]; simp))
        (hpm s4 (by rw [hsup]; simp)) (hpm s5 (by rw [hsup]; simp))
        (hpm s6 (by rw [hsup]; simp)) (hpm s7 (by rw [hsup]; simp))
      have hsp_odd : sp % 2 = 1 := by rcases hsp with rfl | rfl <;> decide
      have hsum_odd : ((v.getNat s0 - 1) / 2 + (v.getNat s1 - 1) / 2 + (v.getNat s2 - 1) / 2 +
          (v.getNat s3 - 1) / 2 + (v.getNat s4 - 1) / 2 + (v.getNat s5 - 1) / 2 +
          (v.getNat s6 - 1) / 2 + (v.getNat s7 - 1) / 2) % 2 = 1 := by omega
      rw [hsum_odd] at hp
      have hne1 : v.getNat s0 * v.getNat s1 * v.getNat s2 * v.getNat s3 *
          v.getNat s4 * v.getNat s5 * v.getNat s6 * v.getNat s7 ≠ 1 := by
        intro heq; simp [heq] at hp
      have hpm_prod : v.getNat s0 * v.getNat s1 * v.getNat s2 * v.getNat s3 *
          v.getNat s4 * v.getNat s5 * v.getNat s6 * v.getNat s7 = 1 ∨
          v.getNat s0 * v.getNat s1 * v.getNat s2 * v.getNat s3 *
          v.getNat s4 * v.getNat s5 * v.getNat s6 * v.getNat s7 = -1 :=
        sign_prod_sq (sign_prod_sq (sign_prod_sq (sign_prod_sq (sign_prod_sq (sign_prod_sq (sign_prod_sq
          (hpm s0 (by rw [hsup]; simp)) (hpm s1 (by rw [hsup]; simp)))
          (hpm s2 (by rw [hsup]; simp))) (hpm s3 (by rw [hsup]; simp)))
          (hpm s4 (by rw [hsup]; simp))) (hpm s5 (by rw [hsup]; simp)))
          (hpm s6 (by rw [hsup]; simp))) (hpm s7 (by rw [hsup]; simp))
      rcases hpm_prod with h1 | hm1
      · exact absurd h1 hne1
      · exact hm1
    -- Helper: any vector w with w_pOut = 2, w_si in {±1}, prod = -1, 0 elsewhere is in bw16R12Pub!
    have hmem_r12 : ∀ w : Vec16I, w.getNat pOut = 2 →
        (w.getNat s0 = 1 ∨ w.getNat s0 = -1) → (w.getNat s1 = 1 ∨ w.getNat s1 = -1) →
        (w.getNat s2 = 1 ∨ w.getNat s2 = -1) → (w.getNat s3 = 1 ∨ w.getNat s3 = -1) →
        (w.getNat s4 = 1 ∨ w.getNat s4 = -1) → (w.getNat s5 = 1 ∨ w.getNat s5 = -1) →
        (w.getNat s6 = 1 ∨ w.getNat s6 = -1) → (w.getNat s7 = 1 ∨ w.getNat s7 = -1) →
        w.getNat s0 * w.getNat s1 * w.getNat s2 * w.getNat s3 *
          w.getNat s4 * w.getNat s5 * w.getNat s6 * w.getNat s7 = -1 →
        (∀ k, k < 16 → k ≠ pOut → k ∉ sup → w.getNat k = 0) →
        w ∈ bw16R12Pub := by
      intro w hwp2 hw0 hw1 hw2 hw3 hw4 hw5 hw6 hw7 hwp hwz
      rcases mk_bits7 (w.getNat s0) (w.getNat s1) (w.getNat s2) (w.getNat s3)
        (w.getNat s4) (w.getNat s5) (w.getNat s6) hw0 hw1 hw2 hw3 hw4 hw5 hw6 with
        ⟨b, hb, eb0, eb1, eb2, eb3, eb4, eb5, eb6⟩
      have heqw : w = vec16OfEntries ((pOut, 2) :: entriesR12 b s0 s1 s2 s3 s4 s5 s6 s7) := by
        apply Vec16I.ext_getNat
        intro k hk
        have cc := vec_r12_coords pOut b s0 s1 s2 s3 s4 s5 s6 s7 hpLt (hsup ▸ hpNotSup) hord
        have hwp' : ((((((1 * w.getNat s0) * w.getNat s1) * w.getNat s2) * w.getNat s3) * w.getNat s4) * w.getNat s5) * w.getNat s6 * w.getNat s7 = -1 := by
          simpa [Int.one_mul] using hwp
        by_cases hkp : k = pOut
        · subst hkp; rw [hwp2, cc.1]
        · by_cases hkm : k ∈ sup
          · rw [hsup] at hkm
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hkm
            rcases hkm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
            · rw [cc.2.1, eb0]
            · rw [cc.2.2.1, eb1]
            · rw [cc.2.2.2.1, eb2]
            · rw [cc.2.2.2.2.1, eb3]
            · rw [cc.2.2.2.2.2.1, eb4]
            · rw [cc.2.2.2.2.2.2.1, eb5]
            · rw [cc.2.2.2.2.2.2.2.1, eb6]
            · rw [cc.2.2.2.2.2.2.2.2.1, eb0, eb1, eb2, eb3, eb4, eb5, eb6]
              have hp7 : ((((((1 * w.getNat s0) * w.getNat s1) * w.getNat s2) * w.getNat s3) * w.getNat s4) * w.getNat s5) * w.getNat s6 = 1 ∨
                  ((((((1 * w.getNat s0) * w.getNat s1) * w.getNat s2) * w.getNat s3) * w.getNat s4) * w.getNat s5) * w.getNat s6 = -1 :=
                sign_prod_sq (sign_prod_sq (sign_prod_sq (sign_prod_sq (sign_prod_sq (sign_prod_sq (sign_prod_sq (Or.inl rfl) hw0) hw1) hw2) hw3) hw4) hw5) hw6
              rcases hp7 with h7p | h7p <;> rcases hw7 with h7 | h7 <;>
                (rw [h7p, h7] at hwp' ⊢; try omega)
          · rw [hwz k hk hkp hkm, cc.2.2.2.2.2.2.2.2.2 k hk hkp (hsup ▸ hkm)]
      rw [heqw]
      unfold bw16R12Pub
      rw [List.mem_flatMap]
      refine ⟨sup, hs, ?_⟩
      rw [hsup]
      rw [List.mem_flatMap]
      refine ⟨pOut, List.mem_filter.mpr ⟨List.mem_range.mpr hpLt, (list_not_contains_true_iff _ _).mpr (hsup ▸ hpNotSup)⟩, ?_⟩
      exact List.mem_map.mpr ⟨b, List.mem_range.mpr hb, rfl⟩
    rcases hsp with rfl | rfl
    · left
      exact hmem_r12 v hvP
        (hpm s0 (by rw [hsup]; simp)) (hpm s1 (by rw [hsup]; simp))
        (hpm s2 (by rw [hsup]; simp)) (hpm s3 (by rw [hsup]; simp))
        (hpm s4 (by rw [hsup]; simp)) (hpm s5 (by rw [hsup]; simp))
        (hpm s6 (by rw [hsup]; simp)) (hpm s7 (by rw [hsup]; simp)) hprodNeg1 hv_zero_other
    · right
      have hneg_pm : ∀ i ∈ sup, (Vec16I.neg v).getNat i = 1 ∨ (Vec16I.neg v).getNat i = -1 := by
        intro i hi; rw [Vec16I.getNat_neg]
        rcases hpm i hi with h | h <;> rw [h] <;> simp
      refine hmem_r12 (Vec16I.neg v) (by rw [Vec16I.getNat_neg, hvP]; rfl)
        (hneg_pm s0 (by rw [hsup]; simp)) (hneg_pm s1 (by rw [hsup]; simp))
        (hneg_pm s2 (by rw [hsup]; simp)) (hneg_pm s3 (by rw [hsup]; simp))
        (hneg_pm s4 (by rw [hsup]; simp)) (hneg_pm s5 (by rw [hsup]; simp))
        (hneg_pm s6 (by rw [hsup]; simp)) (hneg_pm s7 (by rw [hsup]; simp)) ?_ ?_
      · simp only [Vec16I.getNat_neg]
        have : (-v.getNat s0) * (-v.getNat s1) * (-v.getNat s2) * (-v.getNat s3) *
            (-v.getNat s4) * (-v.getNat s5) * (-v.getNat s6) * (-v.getNat s7) =
            v.getNat s0 * v.getNat s1 * v.getNat s2 * v.getNat s3 *
            v.getNat s4 * v.getNat s5 * v.getNat s6 * v.getNat s7 := by ring
        rw [this, hprodNeg1]
      · intro k hk hkp hnot; rw [Vec16I.getNat_neg, hv_zero_other k hk hkp hnot]; rfl
  · -- Constant codeword (a1 = a2 = a3 = a4 = false): impossible for norm² = 12!
    exfalso
    have ha1 : a1 = false := by cases a1 <;> simp at hnonconst ⊢
    have ha2 : a2 = false := by cases a2 <;> simp [ha1] at hnonconst ⊢
    have ha3 : a3 = false := by cases a3 <;> simp [ha1, ha2] at hnonconst ⊢
    have ha4 : a4 = false := by cases a4 <;> simp [ha1, ha2, ha3] at hnonconst ⊢
    subst ha1 ha2 ha3 ha4
    cases a0
    · -- c = 0 => v = 2*q, dot16 q q = 3, impossible since q in D16 has even dot16 q q!
      have hv2q : v = Vec16I.smul 2 q := by
        have hcz : rm14Codeword false false false false false = ⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩ := by
          decide +kernel
        rw [hvEq, hcz]; cases q
        simp only [Vec16I.add, Vec16I.smul]
        congr 1 <;> omega
      have hq3 : dot16 q q = 3 := by
        have h4 : dot16 (Vec16I.smul 2 q) (Vec16I.smul 2 q) = 4 * dot16 q q := by
          cases q; unfold dot16 Vec16I.smul; ring
        rw [hv2q, h4] at hn; omega
      have hmod := dot16_mod2_eq_coordSum q
      rw [hq3, hqSum] at hmod
      omega
    · -- c = (1,...,1) => all 16 coords odd => dot16 v v >= 16, contradicting 12!
      have hall_odd : ∀ i, i < 16 → 1 ≤ v.getNat i * v.getNat i := by
        intro i hi
        apply odd_sq_ge_one
        rw [hvEq, Vec16I.getNat_add_smul2 _ q i hi]
        have h1 : (rm14Codeword true false false false false).getNat i = 1 := by
          interval_cases i <;> decide +kernel
        rw [h1]; omega
      cases v; dsimp [dot16] at hn
      have g0 := hall_odd 0 (by omega); have g1 := hall_odd 1 (by omega)
      have g2 := hall_odd 2 (by omega); have g3 := hall_odd 3 (by omega)
      have g4 := hall_odd 4 (by omega); have g5 := hall_odd 5 (by omega)
      have g6 := hall_odd 6 (by omega); have g7 := hall_odd 7 (by omega)
      have g8 := hall_odd 8 (by omega); have g9 := hall_odd 9 (by omega)
      have g10 := hall_odd 10 (by omega); have g11 := hall_odd 11 (by omega)
      have g12 := hall_odd 12 (by omega); have g13 := hall_odd 13 (by omega)
      have g14 := hall_odd 14 (by omega); have g15 := hall_odd 15 (by omega)
      simp only [Vec16I.getNat] at g0 g1 g2 g3 g4 g5 g6 g7 g8 g9 g10 g11 g12 g13 g14 g15
      omega

/-! ### 8. Theorem H2-2 (`bw16_half2_inner_ball_9_orbits`) -/

private theorem normSqR_div32 (v : Vec16I) :
    normSqR (fun i => (v.get i : ℝ) / 32) = (dot16 v v : ℝ) / 1024 := by
  have hget :
      (v.get 0 : ℝ) = (v.c0 : ℝ) ∧ (v.get 1 : ℝ) = (v.c1 : ℝ) ∧
      (v.get 2 : ℝ) = (v.c2 : ℝ) ∧ (v.get 3 : ℝ) = (v.c3 : ℝ) ∧
      (v.get 4 : ℝ) = (v.c4 : ℝ) ∧ (v.get 5 : ℝ) = (v.c5 : ℝ) ∧
      (v.get 6 : ℝ) = (v.c6 : ℝ) ∧ (v.get 7 : ℝ) = (v.c7 : ℝ) ∧
      (v.get 8 : ℝ) = (v.c8 : ℝ) ∧ (v.get 9 : ℝ) = (v.c9 : ℝ) ∧
      (v.get 10 : ℝ) = (v.c10 : ℝ) ∧ (v.get 11 : ℝ) = (v.c11 : ℝ) ∧
      (v.get 12 : ℝ) = (v.c12 : ℝ) ∧ (v.get 13 : ℝ) = (v.c13 : ℝ) ∧
      (v.get 14 : ℝ) = (v.c14 : ℝ) ∧ (v.get 15 : ℝ) = (v.c15 : ℝ) :=
    ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  unfold normSqR inner16R dot16
  dsimp only
  rcases hget with ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩
  rw [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]
  simp only [Int.cast_add, Int.cast_mul]
  ring

/-- **Theorem H2-2** (bit-exact signature match to `BW16Half2Spec.bw16_half2_inner_ball_9_orbits`):
    Every one of the 9 exact inner-ball `L₅` orbits in `bw16L5InnerBallOrbits` satisfies
    `‖k₀ + δ‖² ≤ 27/128 < (47/100)²` for all `δ` with `‖δ‖² ≤ 3/128`. -/
theorem bw16_half2_inner_ball_9_orbits :
    ∀ k0 ∈ bw16L5InnerBallOrbits, ∀ δ : Fin 16 → ℝ,
      normSqR δ ≤ (3 : ℝ) / 128 →
      normSqR (fun i => (k0.get i : ℝ) / 32 + δ i) < ((47 : ℝ) / 100) ^ 2 := by
  intro k0 hk0 δ hδ
  have hok := List.all_eq_true.mp bw16L5InnerBallOrbits_all_ok k0 hk0
  unfold checkInnerBallOrbit at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  have hle : normSqR (fun i => (k0.get i : ℝ) / 32) ≤ (3 : ℝ) / 32 := by
    rw [normSqR_div32]
    have h96 : (dot16 k0 k0 : ℝ) ≤ (96 : ℝ) := by exact_mod_cast hok.2
    linarith
  exact innerBall_cover_of_normSq_le_3_32 (fun i => (k0.get i : ℝ) / 32) δ hle hδ

end BW16Half2
