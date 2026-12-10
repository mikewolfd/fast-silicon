/-
  BW16FarkasShard.lean
  ====================
  Unconditional Pure-Kernel Lean 4.36 Discharge of the 100-Dual BW₁₆ F_{v₁₂} Farkas Shard
  with Formal First-Principles `BW₁₆` / `F_{v₁₂}(BW₁₆)` Geometric Binding
  (ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO custom `axiom`;
   axioms strictly within `[propext, Classical.choice, Quot.sound]`).
-/
import BW16FarkasShardDefs
import BW16FarkasShardData

set_option maxRecDepth 4096
set_option maxHeartbeats 2000000

open BW16Farkas

private theorem bw16FarkasChunk0_ok : bw16FarkasChunk0.all checkFarkasCert = true := by
  decide +kernel

private theorem bw16FarkasChunk1_ok : bw16FarkasChunk1.all checkFarkasCert = true := by
  decide +kernel

private theorem bw16FarkasChunk2_ok : bw16FarkasChunk2.all checkFarkasCert = true := by
  decide +kernel

private theorem bw16FarkasChunk3_ok : bw16FarkasChunk3.all checkFarkasCert = true := by
  decide +kernel

private theorem bw16FarkasChunk4_ok : bw16FarkasChunk4.all checkFarkasCert = true := by
  decide +kernel

theorem bw16_farkas_shard100_all_valid :
    bw16FarkasShard100.length = 100 ∧ bw16FarkasShard100.all checkFarkasCert = true := by
  constructor
  · decide +kernel
  · unfold bw16FarkasShard100
    simp only [List.all_append, bw16FarkasChunk0_ok, bw16FarkasChunk1_ok,
      bw16FarkasChunk2_ok, bw16FarkasChunk3_ok, bw16FarkasChunk4_ok, Bool.and_self]

theorem bw16_farkas_shard100_all_f12_bound :
    bw16FarkasShard100.all checkBW16F12Binding = true := by
  rw [List.all_eq_true]
  intro c hc
  have hvalid : checkFarkasCert c = true :=
    List.all_eq_true.mp bw16_farkas_shard100_all_valid.2 c hc
  rw [checkFarkasCert_eq_binding_and_algebraic, Bool.and_eq_true] at hvalid
  exact hvalid.1

theorem bw16_farkas_shard100_sound :
    ∀ c ∈ bw16FarkasShard100, FarkasCertSound c := by
  intro c hc
  exact checkFarkasCert_sound c (List.all_eq_true.mp bw16_farkas_shard100_all_valid.2 c hc)
