/-
  BW16Half2CertKernelNat.lean (Pass 3)
  ====================================
  Ultra-Fast GMP-Native Pure-`Nat` Verifier for Paper #5 Half-2 (`BW₁₆` Exterior Bloch-Hessian PSD).
  Pure `Init` (ZERO Mathlib imports, ZERO `Int` in hot loops, ZERO `@ite` in inner loops).
-/
import BW16Half2CertKernel

namespace BW16Half2

/-! ### 1. Constants, `Bool.casesOn` Helpers & Pre-Paired Tables -/

def A_BIAS_NAT : Nat := Nat.pow 2 43
def A_BIAS_INT : Int := Int.ofNat A_BIAS_NAT
def S4_BIAS_NAT : Nat := 4 * PB_BIAS_NAT
def G3_BIAS_NAT : Nat := 3 * PB_BIAS_NAT

def zeroBiased16 : Vec16 Nat := Vec16.replicate PB_BIAS_NAT
def zeroBiasedMat16 : Vec16 (Vec16 Nat) := Vec16.replicate zeroBiased16
def zeroNCol16 : Vec16 Nat := Vec16.replicate N_BIAS_NAT

def lane8 (r : Nat) : Nat :=
  match r with
  | 0 => 1 | 1 => 256 | 2 => 65536 | 3 => 16777216
  | 4 => 4294967296 | 5 => 1099511627776 | 6 => 281474976710656 | _ => 72057594037927936

def mod32Int (x : Int) : Nat := (((x % 32) + 32) % 32).toNat
def negMod32 (m : Nat) : Nat := (32 - m) % 32
def phaseIdx8OfMod (m : Nat) : Option Nat :=
  match Nat.beq (m % 4) 0 with | true => some (m / 4) | false => none

def sort2Nat (a b : Nat) : Nat × Nat :=
  match Nat.ble a b with | true => (a, b) | false => (b, a)

def sort3ABLeNat (a b c : Nat) : Nat × Nat × Nat :=
  match Nat.ble b c with
  | true => (a, b, c)
  | false => match Nat.ble a c with | true => (a, c, b) | false => (c, a, b)

def sort3Nat (a b c : Nat) : Nat × Nat × Nat :=
  let (x, y) := sort2Nat a b
  sort3ABLeNat x y c

def rm14SupportsPaired : List (Vec8 Nat × Vec8 Nat) := [
  (⟨8, 9, 10, 11, 12, 13, 14, 15⟩, ⟨0, 1, 2, 3, 4, 5, 6, 7⟩),
  (⟨4, 5, 6, 7, 12, 13, 14, 15⟩, ⟨0, 1, 2, 3, 8, 9, 10, 11⟩),
  (⟨4, 5, 6, 7, 8, 9, 10, 11⟩, ⟨0, 1, 2, 3, 12, 13, 14, 15⟩),
  (⟨2, 3, 6, 7, 10, 11, 14, 15⟩, ⟨0, 1, 4, 5, 8, 9, 12, 13⟩),
  (⟨2, 3, 6, 7, 8, 9, 12, 13⟩, ⟨0, 1, 4, 5, 10, 11, 14, 15⟩),
  (⟨2, 3, 4, 5, 10, 11, 12, 13⟩, ⟨0, 1, 6, 7, 8, 9, 14, 15⟩),
  (⟨2, 3, 4, 5, 8, 9, 14, 15⟩, ⟨0, 1, 6, 7, 10, 11, 12, 13⟩),
  (⟨1, 3, 5, 7, 9, 11, 13, 15⟩, ⟨0, 2, 4, 6, 8, 10, 12, 14⟩),
  (⟨1, 3, 5, 7, 8, 10, 12, 14⟩, ⟨0, 2, 4, 6, 9, 11, 13, 15⟩),
  (⟨1, 3, 4, 6, 9, 11, 12, 14⟩, ⟨0, 2, 5, 7, 8, 10, 13, 15⟩),
  (⟨1, 3, 4, 6, 8, 10, 13, 15⟩, ⟨0, 2, 5, 7, 9, 11, 12, 14⟩),
  (⟨1, 2, 5, 6, 9, 10, 13, 14⟩, ⟨0, 3, 4, 7, 8, 11, 12, 15⟩),
  (⟨1, 2, 5, 6, 8, 11, 12, 15⟩, ⟨0, 3, 4, 7, 9, 10, 13, 14⟩),
  (⟨1, 2, 4, 7, 9, 10, 12, 15⟩, ⟨0, 3, 5, 6, 8, 11, 13, 14⟩),
  (⟨1, 2, 4, 7, 8, 11, 13, 14⟩, ⟨0, 3, 5, 6, 9, 10, 12, 15⟩),
  (⟨0, 1, 2, 3, 4, 5, 6, 7⟩, ⟨8, 9, 10, 11, 12, 13, 14, 15⟩),
  (⟨0, 1, 2, 3, 8, 9, 10, 11⟩, ⟨4, 5, 6, 7, 12, 13, 14, 15⟩),
  (⟨0, 1, 2, 3, 12, 13, 14, 15⟩, ⟨4, 5, 6, 7, 8, 9, 10, 11⟩),
  (⟨0, 1, 4, 5, 8, 9, 12, 13⟩, ⟨2, 3, 6, 7, 10, 11, 14, 15⟩),
  (⟨0, 1, 4, 5, 10, 11, 14, 15⟩, ⟨2, 3, 6, 7, 8, 9, 12, 13⟩),
  (⟨0, 1, 6, 7, 8, 9, 14, 15⟩, ⟨2, 3, 4, 5, 10, 11, 12, 13⟩),
  (⟨0, 1, 6, 7, 10, 11, 12, 13⟩, ⟨2, 3, 4, 5, 8, 9, 14, 15⟩),
  (⟨0, 2, 4, 6, 8, 10, 12, 14⟩, ⟨1, 3, 5, 7, 9, 11, 13, 15⟩),
  (⟨0, 2, 4, 6, 9, 11, 13, 15⟩, ⟨1, 3, 5, 7, 8, 10, 12, 14⟩),
  (⟨0, 2, 5, 7, 8, 10, 13, 15⟩, ⟨1, 3, 4, 6, 9, 11, 12, 14⟩),
  (⟨0, 2, 5, 7, 9, 11, 12, 14⟩, ⟨1, 3, 4, 6, 8, 10, 13, 15⟩),
  (⟨0, 3, 4, 7, 8, 11, 12, 15⟩, ⟨1, 2, 5, 6, 9, 10, 13, 14⟩),
  (⟨0, 3, 4, 7, 9, 10, 13, 14⟩, ⟨1, 2, 5, 6, 8, 11, 12, 15⟩),
  (⟨0, 3, 5, 6, 8, 11, 13, 14⟩, ⟨1, 2, 4, 7, 9, 10, 12, 15⟩),
  (⟨0, 3, 5, 6, 9, 10, 12, 15⟩, ⟨1, 2, 4, 7, 8, 11, 13, 14⟩)
]

def w8_0m_v : Vec8 P2 := ⟨⟨0, 0⟩, ⟨3553094144, 0⟩, ⟨14798173312, 0⟩, ⟨27051508480, 0⟩, ⟨32344852480, 0⟩, ⟨27051508480, 0⟩, ⟨14798173312, 0⟩, ⟨3553094144, 0⟩⟩
def w8_1m_v : Vec8 P2 := ⟨⟨0, 0⟩, ⟨52122802176, 0⟩, ⟨77952304384, 0⟩, ⟨58118900608, 0⟩, ⟨0, 0⟩, ⟨0, 58118900608⟩, ⟨0, 77952304384⟩, ⟨0, 52122802176⟩⟩
def w8_2m_v : Vec8 P2 := ⟨⟨264306244352, 0⟩, ⟨185845778944, 0⟩, ⟨0, 19990691712⟩, ⟨0, 214116268928⟩, ⟨0, 272499332608⟩, ⟨0, 214116268928⟩, ⟨0, 19990691712⟩, ⟨185845778944, 0⟩⟩
def w8_0p_v : Vec8 P2 := ⟨⟨0, 0⟩, ⟨2004339708, 0⟩, ⟨6498851184, 0⟩, ⟨10801289520, 0⟩, ⟨12341264166, 0⟩, ⟨10801289520, 0⟩, ⟨6498851184, 0⟩, ⟨2004339708, 0⟩⟩
def w8_1p_v : Vec8 P2 := ⟨⟨0, 0⟩, ⟨23360613192, 0⟩, ⟨31367426832, 0⟩, ⟨20999996640, 0⟩, ⟨0, 0⟩, ⟨0, 20999996640⟩, ⟨0, 31367426832⟩, ⟨0, 23360613192⟩⟩
def w8_2p_v : Vec8 P2 := ⟨⟨121800357126, 0⟩, ⟨90299232324, 0⟩, ⟨21497880348, 0⟩, ⟨0, 59896313946⟩, ⟨0, 98727100416⟩, ⟨0, 59896313946⟩, ⟨21497880348, 0⟩, ⟨90299232324, 0⟩⟩
def w12_0m_v : Vec8 P2 := ⟨⟨0, 0⟩, ⟨1378644, 0⟩, ⟨17604828, 0⟩, ⟨38603604, 0⟩, ⟨46507620, 0⟩, ⟨38603604, 0⟩, ⟨17604828, 0⟩, ⟨1378644, 0⟩⟩
def w12_1m_v : Vec8 P2 := ⟨⟨0, 0⟩, ⟨43322748, 0⟩, ⟨80607444, 0⟩, ⟨70673976, 0⟩, ⟨0, 0⟩, ⟨0, 70673976⟩, ⟨0, 80607444⟩, ⟨0, 43322748⟩⟩
def w12_2m_v : Vec8 P2 := ⟨⟨312656652, 0⟩, ⟨240949872, 0⟩, ⟨0, 27500568⟩, ⟨0, 279839580⟩, ⟨0, 332297220⟩, ⟨0, 279839580⟩, ⟨0, 27500568⟩, ⟨240949872, 0⟩⟩
def w12_0p_v : Vec8 P2 := ⟨⟨0, 0⟩, ⟨1862109, 0⟩, ⟨5542386, 0⟩, ⟨8805951, 0⟩, ⟨9535779, 0⟩, ⟨8805951, 0⟩, ⟨5542386, 0⟩, ⟨1862109, 0⟩⟩
def w12_1p_v : Vec8 P2 := ⟨⟨0, 0⟩, ⟨15525723, 0⟩, ⟨18429612, 0⟩, ⟨10308966, 0⟩, ⟨0, 0⟩, ⟨0, 10308966⟩, ⟨0, 18429612⟩, ⟨0, 15525723⟩⟩
def w12_2p_v : Vec8 P2 := ⟨⟨94112019, 0⟩, ⟨62102892, 0⟩, ⟨19667235, 0⟩, ⟨0, 35127192⟩, ⟨0, 57877572⟩, ⟨0, 35127192⟩, ⟨19667235, 0⟩, ⟨62102892, 0⟩⟩
def w12d_0m_v : Vec8 (Vec8 P2) :=
  ⟨⟨⟨0, 0⟩, ⟨1378644, 0⟩, ⟨17604828, 0⟩, ⟨38603604, 0⟩, ⟨46507620, 0⟩, ⟨38603604, 0⟩, ⟨17604828, 0⟩, ⟨1378644, 0⟩⟩,
   ⟨⟨1378644, 0⟩, ⟨17604828, 0⟩, ⟨38603604, 0⟩, ⟨46507620, 0⟩, ⟨38603604, 0⟩, ⟨17604828, 0⟩, ⟨1378644, 0⟩, ⟨0, 0⟩⟩,
   ⟨⟨17604828, 0⟩, ⟨38603604, 0⟩, ⟨46507620, 0⟩, ⟨38603604, 0⟩, ⟨17604828, 0⟩, ⟨1378644, 0⟩, ⟨0, 0⟩, ⟨1378644, 0⟩⟩,
   ⟨⟨38603604, 0⟩, ⟨46507620, 0⟩, ⟨38603604, 0⟩, ⟨17604828, 0⟩, ⟨1378644, 0⟩, ⟨0, 0⟩, ⟨1378644, 0⟩, ⟨17604828, 0⟩⟩,
   ⟨⟨46507620, 0⟩, ⟨38603604, 0⟩, ⟨17604828, 0⟩, ⟨1378644, 0⟩, ⟨0, 0⟩, ⟨1378644, 0⟩, ⟨17604828, 0⟩, ⟨38603604, 0⟩⟩,
   ⟨⟨38603604, 0⟩, ⟨17604828, 0⟩, ⟨1378644, 0⟩, ⟨0, 0⟩, ⟨1378644, 0⟩, ⟨17604828, 0⟩, ⟨38603604, 0⟩, ⟨46507620, 0⟩⟩,
   ⟨⟨17604828, 0⟩, ⟨1378644, 0⟩, ⟨0, 0⟩, ⟨1378644, 0⟩, ⟨17604828, 0⟩, ⟨38603604, 0⟩, ⟨46507620, 0⟩, ⟨38603604, 0⟩⟩,
   ⟨⟨1378644, 0⟩, ⟨0, 0⟩, ⟨1378644, 0⟩, ⟨17604828, 0⟩, ⟨38603604, 0⟩, ⟨46507620, 0⟩, ⟨38603604, 0⟩, ⟨17604828, 0⟩⟩⟩
def w12d_1m_v : Vec8 (Vec8 P2) :=
  ⟨⟨⟨0, 0⟩, ⟨43322748, 0⟩, ⟨80607444, 0⟩, ⟨70673976, 0⟩, ⟨0, 0⟩, ⟨0, 70673976⟩, ⟨0, 80607444⟩, ⟨0, 43322748⟩⟩,
   ⟨⟨43322748, 0⟩, ⟨80607444, 0⟩, ⟨70673976, 0⟩, ⟨0, 0⟩, ⟨0, 70673976⟩, ⟨0, 80607444⟩, ⟨0, 43322748⟩, ⟨0, 0⟩⟩,
   ⟨⟨80607444, 0⟩, ⟨70673976, 0⟩, ⟨0, 0⟩, ⟨0, 70673976⟩, ⟨0, 80607444⟩, ⟨0, 43322748⟩, ⟨0, 0⟩, ⟨43322748, 0⟩⟩,
   ⟨⟨70673976, 0⟩, ⟨0, 0⟩, ⟨0, 70673976⟩, ⟨0, 80607444⟩, ⟨0, 43322748⟩, ⟨0, 0⟩, ⟨43322748, 0⟩, ⟨80607444, 0⟩⟩,
   ⟨⟨0, 0⟩, ⟨0, 70673976⟩, ⟨0, 80607444⟩, ⟨0, 43322748⟩, ⟨0, 0⟩, ⟨43322748, 0⟩, ⟨80607444, 0⟩, ⟨70673976, 0⟩⟩,
   ⟨⟨0, 70673976⟩, ⟨0, 80607444⟩, ⟨0, 43322748⟩, ⟨0, 0⟩, ⟨43322748, 0⟩, ⟨80607444, 0⟩, ⟨70673976, 0⟩, ⟨0, 0⟩⟩,
   ⟨⟨0, 80607444⟩, ⟨0, 43322748⟩, ⟨0, 0⟩, ⟨43322748, 0⟩, ⟨80607444, 0⟩, ⟨70673976, 0⟩, ⟨0, 0⟩, ⟨0, 70673976⟩⟩,
   ⟨⟨0, 43322748⟩, ⟨0, 0⟩, ⟨43322748, 0⟩, ⟨80607444, 0⟩, ⟨70673976, 0⟩, ⟨0, 0⟩, ⟨0, 70673976⟩, ⟨0, 80607444⟩⟩⟩
def w12d_2m_v : Vec8 (Vec8 P2) :=
  ⟨⟨⟨312656652, 0⟩, ⟨240949872, 0⟩, ⟨0, 27500568⟩, ⟨0, 279839580⟩, ⟨0, 332297220⟩, ⟨0, 279839580⟩, ⟨0, 27500568⟩, ⟨240949872, 0⟩⟩,
   ⟨⟨240949872, 0⟩, ⟨0, 27500568⟩, ⟨0, 279839580⟩, ⟨0, 332297220⟩, ⟨0, 279839580⟩, ⟨0, 27500568⟩, ⟨240949872, 0⟩, ⟨312656652, 0⟩⟩,
   ⟨⟨0, 27500568⟩, ⟨0, 279839580⟩, ⟨0, 332297220⟩, ⟨0, 279839580⟩, ⟨0, 27500568⟩, ⟨240949872, 0⟩, ⟨312656652, 0⟩, ⟨240949872, 0⟩⟩,
   ⟨⟨0, 279839580⟩, ⟨0, 332297220⟩, ⟨0, 279839580⟩, ⟨0, 27500568⟩, ⟨240949872, 0⟩, ⟨312656652, 0⟩, ⟨240949872, 0⟩, ⟨0, 27500568⟩⟩,
   ⟨⟨0, 332297220⟩, ⟨0, 279839580⟩, ⟨0, 27500568⟩, ⟨240949872, 0⟩, ⟨312656652, 0⟩, ⟨240949872, 0⟩, ⟨0, 27500568⟩, ⟨0, 279839580⟩⟩,
   ⟨⟨0, 279839580⟩, ⟨0, 27500568⟩, ⟨240949872, 0⟩, ⟨312656652, 0⟩, ⟨240949872, 0⟩, ⟨0, 27500568⟩, ⟨0, 279839580⟩, ⟨0, 332297220⟩⟩,
   ⟨⟨0, 27500568⟩, ⟨240949872, 0⟩, ⟨312656652, 0⟩, ⟨240949872, 0⟩, ⟨0, 27500568⟩, ⟨0, 279839580⟩, ⟨0, 332297220⟩, ⟨0, 279839580⟩⟩,
   ⟨⟨240949872, 0⟩, ⟨312656652, 0⟩, ⟨240949872, 0⟩, ⟨0, 27500568⟩, ⟨0, 279839580⟩, ⟨0, 332297220⟩, ⟨0, 279839580⟩, ⟨0, 27500568⟩⟩⟩
def w12d_1p_v : Vec8 (Vec8 P2) :=
  ⟨⟨⟨0, 0⟩, ⟨15525723, 0⟩, ⟨18429612, 0⟩, ⟨10308966, 0⟩, ⟨0, 0⟩, ⟨0, 10308966⟩, ⟨0, 18429612⟩, ⟨0, 15525723⟩⟩,
   ⟨⟨15525723, 0⟩, ⟨18429612, 0⟩, ⟨10308966, 0⟩, ⟨0, 0⟩, ⟨0, 10308966⟩, ⟨0, 18429612⟩, ⟨0, 15525723⟩, ⟨0, 0⟩⟩,
   ⟨⟨18429612, 0⟩, ⟨10308966, 0⟩, ⟨0, 0⟩, ⟨0, 10308966⟩, ⟨0, 18429612⟩, ⟨0, 15525723⟩, ⟨0, 0⟩, ⟨15525723, 0⟩⟩,
   ⟨⟨10308966, 0⟩, ⟨0, 0⟩, ⟨0, 10308966⟩, ⟨0, 18429612⟩, ⟨0, 15525723⟩, ⟨0, 0⟩, ⟨15525723, 0⟩, ⟨18429612, 0⟩⟩,
   ⟨⟨0, 0⟩, ⟨0, 10308966⟩, ⟨0, 18429612⟩, ⟨0, 15525723⟩, ⟨0, 0⟩, ⟨15525723, 0⟩, ⟨18429612, 0⟩, ⟨10308966, 0⟩⟩,
   ⟨⟨0, 10308966⟩, ⟨0, 18429612⟩, ⟨0, 15525723⟩, ⟨0, 0⟩, ⟨15525723, 0⟩, ⟨18429612, 0⟩, ⟨10308966, 0⟩, ⟨0, 0⟩⟩,
   ⟨⟨0, 18429612⟩, ⟨0, 15525723⟩, ⟨0, 0⟩, ⟨15525723, 0⟩, ⟨18429612, 0⟩, ⟨10308966, 0⟩, ⟨0, 0⟩, ⟨0, 10308966⟩⟩,
   ⟨⟨0, 15525723⟩, ⟨0, 0⟩, ⟨15525723, 0⟩, ⟨18429612, 0⟩, ⟨10308966, 0⟩, ⟨0, 0⟩, ⟨0, 10308966⟩, ⟨0, 18429612⟩⟩⟩
def w12d_2p_v : Vec8 (Vec8 P2) :=
  ⟨⟨⟨94112019, 0⟩, ⟨62102892, 0⟩, ⟨19667235, 0⟩, ⟨0, 35127192⟩, ⟨0, 57877572⟩, ⟨0, 35127192⟩, ⟨19667235, 0⟩, ⟨62102892, 0⟩⟩,
   ⟨⟨62102892, 0⟩, ⟨19667235, 0⟩, ⟨0, 35127192⟩, ⟨0, 57877572⟩, ⟨0, 35127192⟩, ⟨19667235, 0⟩, ⟨62102892, 0⟩, ⟨94112019, 0⟩⟩,
   ⟨⟨19667235, 0⟩, ⟨0, 35127192⟩, ⟨0, 57877572⟩, ⟨0, 35127192⟩, ⟨19667235, 0⟩, ⟨62102892, 0⟩, ⟨94112019, 0⟩, ⟨62102892, 0⟩⟩,
   ⟨⟨0, 35127192⟩, ⟨0, 57877572⟩, ⟨0, 35127192⟩, ⟨19667235, 0⟩, ⟨62102892, 0⟩, ⟨94112019, 0⟩, ⟨62102892, 0⟩, ⟨19667235, 0⟩⟩,
   ⟨⟨0, 57877572⟩, ⟨0, 35127192⟩, ⟨19667235, 0⟩, ⟨62102892, 0⟩, ⟨94112019, 0⟩, ⟨62102892, 0⟩, ⟨19667235, 0⟩, ⟨0, 35127192⟩⟩,
   ⟨⟨0, 35127192⟩, ⟨19667235, 0⟩, ⟨62102892, 0⟩, ⟨94112019, 0⟩, ⟨62102892, 0⟩, ⟨19667235, 0⟩, ⟨0, 35127192⟩, ⟨0, 57877572⟩⟩,
   ⟨⟨19667235, 0⟩, ⟨62102892, 0⟩, ⟨94112019, 0⟩, ⟨62102892, 0⟩, ⟨19667235, 0⟩, ⟨0, 35127192⟩, ⟨0, 57877572⟩, ⟨0, 35127192⟩⟩,
   ⟨⟨62102892, 0⟩, ⟨94112019, 0⟩, ⟨62102892, 0⟩, ⟨19667235, 0⟩, ⟨0, 35127192⟩, ⟨0, 57877572⟩, ⟨0, 35127192⟩, ⟨19667235, 0⟩⟩⟩

/-! ### 2. Unboxed 8-Bit-Lane FWHT, `dot8Scalar` & Pre-Combined `h8 + h12s` Lookup Tables -/

def mkRow8Phase8 (base kA kB kC kLast kAn kBn kCn kLn : Nat) : Option (Vec8 P2) :=
  match phaseIdx8OfMod ((base + kA + kB + kC + kLast) % 32),
        phaseIdx8OfMod ((base + kAn + kB + kC + kLn) % 32),
        phaseIdx8OfMod ((base + kA + kBn + kC + kLn) % 32),
        phaseIdx8OfMod ((base + kAn + kBn + kC + kLast) % 32),
        phaseIdx8OfMod ((base + kA + kB + kCn + kLn) % 32),
        phaseIdx8OfMod ((base + kAn + kB + kCn + kLast) % 32),
        phaseIdx8OfMod ((base + kA + kBn + kCn + kLast) % 32),
        phaseIdx8OfMod ((base + kAn + kBn + kCn + kLn) % 32) with
  | some r0, some r1, some r2, some r3, some r4, some r5, some r6, some r7 =>
    some ⟨⟨lane8 r0, 0⟩, ⟨lane8 r1, 0⟩, ⟨lane8 r2, 0⟩, ⟨lane8 r3, 0⟩,
          ⟨lane8 r4, 0⟩, ⟨lane8 r5, 0⟩, ⟨lane8 r6, 0⟩, ⟨lane8 r7, 0⟩⟩
  | _, _, _, _, _, _, _, _ => none

def buildMat64Phase8 (s0 kA kB kC kD kE kF kLast kAn kBn kCn kDn kEn kFn kLn : Nat) :
    Option (Vec8 (Vec8 P2)) :=
  match mkRow8Phase8 ((s0 + kD + kE + kF) % 32) kA kB kC kLast kAn kBn kCn kLn,
        mkRow8Phase8 ((s0 + kDn + kE + kF) % 32) kA kB kC kLn kAn kBn kCn kLast,
        mkRow8Phase8 ((s0 + kD + kEn + kF) % 32) kA kB kC kLn kAn kBn kCn kLast,
        mkRow8Phase8 ((s0 + kDn + kEn + kF) % 32) kA kB kC kLast kAn kBn kCn kLn,
        mkRow8Phase8 ((s0 + kD + kE + kFn) % 32) kA kB kC kLn kAn kBn kCn kLast,
        mkRow8Phase8 ((s0 + kDn + kE + kFn) % 32) kA kB kC kLast kAn kBn kCn kLn,
        mkRow8Phase8 ((s0 + kD + kEn + kFn) % 32) kA kB kC kLast kAn kBn kCn kLn,
        mkRow8Phase8 ((s0 + kDn + kEn + kFn) % 32) kA kB kC kLn kAn kBn kCn kLast with
  | some m0, some m1, some m2, some m3, some m4, some m5, some m6, some m7 =>
    some ⟨m0, m1, m2, m3, m4, m5, m6, m7⟩
  | _, _, _, _, _, _, _, _ => none

def sumShiftedVec8V (w : Vec8 P2) (cnt : Vec8 Nat) : Vec8 P2 :=
  let lane (r0 r1 r2 r3 r4 r5 r6 r7 : P2) : P2 :=
    let p := cnt.e0 * r0.p + cnt.e1 * r1.p + cnt.e2 * r2.p + cnt.e3 * r3.p +
             cnt.e4 * r4.p + cnt.e5 * r5.p + cnt.e6 * r6.p + cnt.e7 * r7.p
    let n := cnt.e0 * r0.n + cnt.e1 * r1.n + cnt.e2 * r2.n + cnt.e3 * r3.n +
             cnt.e4 * r4.n + cnt.e5 * r5.n + cnt.e6 * r6.n + cnt.e7 * r7.n
    match Nat.ble n p with | true => ⟨p - n, 0⟩ | false => ⟨0, n - p⟩
  ⟨lane w.e0 w.e1 w.e2 w.e3 w.e4 w.e5 w.e6 w.e7,
   lane w.e1 w.e2 w.e3 w.e4 w.e5 w.e6 w.e7 w.e0,
   lane w.e2 w.e3 w.e4 w.e5 w.e6 w.e7 w.e0 w.e1,
   lane w.e3 w.e4 w.e5 w.e6 w.e7 w.e0 w.e1 w.e2,
   lane w.e4 w.e5 w.e6 w.e7 w.e0 w.e1 w.e2 w.e3,
   lane w.e5 w.e6 w.e7 w.e0 w.e1 w.e2 w.e3 w.e4,
   lane w.e6 w.e7 w.e0 w.e1 w.e2 w.e3 w.e4 w.e5,
   lane w.e7 w.e0 w.e1 w.e2 w.e3 w.e4 w.e5 w.e6⟩

def dot8Scalar (x : P2) (w : Vec8 P2) : P2 :=
  let xp := x.p; let xn := x.n
  let xpLo := xp % 4294967296; let xpHi := xp / 4294967296
  let xp01 := xpLo % 65536;    let xp23 := xpLo / 65536
  let xp45 := xpHi % 65536;    let xp67 := xpHi / 65536
  let xnLo := xn % 4294967296; let xnHi := xn / 4294967296
  let xn01 := xnLo % 65536;    let xn23 := xnLo / 65536
  let xn45 := xnHi % 65536;    let xn67 := xnHi / 65536
  let xp0 := xp01 % 256; let xp1 := xp01 / 256; let xp2 := xp23 % 256; let xp3 := xp23 / 256
  let xp4 := xp45 % 256; let xp5 := xp45 / 256; let xp6 := xp67 % 256; let xp7 := xp67 / 256
  let xn0 := xn01 % 256; let xn1 := xn01 / 256; let xn2 := xn23 % 256; let xn3 := xn23 / 256
  let xn4 := xn45 % 256; let xn5 := xn45 / 256; let xn6 := xn67 % 256; let xn7 := xn67 / 256
  let p :=
    (xp0 * w.e0.p + xn0 * w.e0.n) + (xp1 * w.e1.p + xn1 * w.e1.n) +
    (xp2 * w.e2.p + xn2 * w.e2.n) + (xp3 * w.e3.p + xn3 * w.e3.n) +
    (xp4 * w.e4.p + xn4 * w.e4.n) + (xp5 * w.e5.p + xn5 * w.e5.n) +
    (xp6 * w.e6.p + xn6 * w.e6.n) + (xp7 * w.e7.p + xn7 * w.e7.n)
  let n :=
    (xp0 * w.e0.n + xn0 * w.e0.p) + (xp1 * w.e1.n + xn1 * w.e1.p) +
    (xp2 * w.e2.n + xn2 * w.e2.p) + (xp3 * w.e3.n + xn3 * w.e3.p) +
    (xp4 * w.e4.n + xn4 * w.e4.p) + (xp5 * w.e5.n + xn5 * w.e5.p) +
    (xp6 * w.e6.n + xn6 * w.e6.p) + (xp7 * w.e7.n + xn7 * w.e7.p)
  ⟨p, n⟩

def mapVec8Dot8 (w : Vec8 P2) (v : Vec8 P2) : Vec8 P2 :=
  ⟨dot8Scalar v.e0 w, dot8Scalar v.e1 w, dot8Scalar v.e2 w, dot8Scalar v.e3 w,
   dot8Scalar v.e4 w, dot8Scalar v.e5 w, dot8Scalar v.e6 w, dot8Scalar v.e7 w⟩

def map64Dot8 (w : Vec8 P2) (m : Vec8 (Vec8 P2)) : Vec8 (Vec8 P2) :=
  ⟨mapVec8Dot8 w m.e0, mapVec8Dot8 w m.e1, mapVec8Dot8 w m.e2, mapVec8Dot8 w m.e3,
   mapVec8Dot8 w m.e4, mapVec8Dot8 w m.e5, mapVec8Dot8 w m.e6, mapVec8Dot8 w m.e7⟩

/-- Combine 64-entry `h8` (indexed by `idx/2`) and 128-entry `(h12Lo, h12Hi)` (indexed by `idx`)
    into a single `(posLo, posHi, negLo, negHi)` table so `evalComb128` does ONE lookup instead of TWO! -/
def combRowPair (addFn : P2 → P2 → P2) (h8r : Vec8 P2) (rEven rOdd : Vec8 P2) : Vec8 P2 × Vec8 P2 :=
  (⟨addFn h8r.e0 rEven.e0, addFn h8r.e0 rEven.e1, addFn h8r.e1 rEven.e2, addFn h8r.e1 rEven.e3,
    addFn h8r.e2 rEven.e4, addFn h8r.e2 rEven.e5, addFn h8r.e3 rEven.e6, addFn h8r.e3 rEven.e7⟩,
   ⟨addFn h8r.e4 rOdd.e0,  addFn h8r.e4 rOdd.e1,  addFn h8r.e5 rOdd.e2,  addFn h8r.e5 rOdd.e3,
    addFn h8r.e6 rOdd.e4,  addFn h8r.e6 rOdd.e5,  addFn h8r.e7 rOdd.e6,  addFn h8r.e7 rOdd.e7⟩)

def comb64With128 (addFn : P2 → P2 → P2) (h8 h12Lo h12Hi : Vec8 (Vec8 P2)) :
    Vec8 (Vec8 P2) × Vec8 (Vec8 P2) :=
  let (l0, l1) := combRowPair addFn h8.e0 h12Lo.e0 h12Lo.e1
  let (l2, l3) := combRowPair addFn h8.e1 h12Lo.e2 h12Lo.e3
  let (l4, l5) := combRowPair addFn h8.e2 h12Lo.e4 h12Lo.e5
  let (l6, l7) := combRowPair addFn h8.e3 h12Lo.e6 h12Lo.e7
  let (h0, h1) := combRowPair addFn h8.e4 h12Hi.e0 h12Hi.e1
  let (h2, h3) := combRowPair addFn h8.e5 h12Hi.e2 h12Hi.e3
  let (h4, h5) := combRowPair addFn h8.e6 h12Hi.e4 h12Hi.e5
  let (h6, h7) := combRowPair addFn h8.e7 h12Hi.e6 h12Hi.e7
  (⟨l0, l1, l2, l3, l4, l5, l6, l7⟩, ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩)

def subP2 (a b : P2) : P2 := ⟨a.p + b.n, a.n + b.p⟩

def evalComb128 (posLo posHi negLo negHi : Vec8 (Vec8 P2)) (mask8 : Nat) : P2 :=
  let m7 := mask8 % 128
  match Nat.beq ((mask8 / 128) % 2) 1 with
  | true =>
    let idx := 127 - m7
    match Nat.beq (idx / 64) 0 with
    | true => (negLo.get (idx / 8)).get (idx % 8)
    | false => (negHi.get ((idx - 64) / 8)).get (idx % 8)
  | false =>
    match Nat.beq (m7 / 64) 0 with
    | true => (posLo.get (m7 / 8)).get (m7 % 8)
    | false => (posHi.get ((m7 - 64) / 8)).get (m7 % 8)

def evalMat64B (m : Vec8 (Vec8 P2)) (mask8 : Nat) : P2 :=
  let m6 := (mask8 / 2) % 64
  let idx := match Nat.beq ((mask8 / 128) % 2) 1 with | true => 63 - m6 | false => m6
  (m.get (idx / 8)).get (idx % 8)

def evalMat128B (lo hi : Vec8 (Vec8 P2)) (mask8 : Nat) : P2 :=
  let m7 := mask8 % 128
  match Nat.beq ((mask8 / 128) % 2) 1 with
  | true =>
    let idx := 127 - m7
    let v := match Nat.beq (idx / 64) 0 with
      | true => (lo.get (idx / 8)).get (idx % 8)
      | false => (hi.get ((idx - 64) / 8)).get (idx % 8)
    negP2 v
  | false =>
    match Nat.beq (m7 / 64) 0 with
    | true => (lo.get (m7 / 8)).get (m7 % 8)
    | false => (hi.get ((m7 - 64) / 8)).get (m7 % 8)

def addActiveDlts8PN (d : P2) (scale : Nat) (wTab : Vec8 (Vec8 P2)) :
    List (Nat × Nat) → Nat → Nat → SWAR16
  | [], p, n => (p, n)
  | (dlt, omask) :: rest, p, n =>
    let v := dot8Scalar d (wTab.get dlt)
    addActiveDlts8PN d scale wTab rest (p + (scale * v.p) * omask) (n + (scale * v.n) * omask)

/-! ### 3. 1-Pass 30-Support Pure-`Nat` Base Assembly (Pre-Combined `comb128` + Unrolled `LoopD`!) -/

structure BaseAccNat where
  m0Sh   : P2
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

def BaseAccNat.empty : BaseAccNat :=
  let z1 := Vec16.replicate swar16Zero
  let z2 := Vec16.replicate z1
  let z3 := Vec16.replicate z2
  { m0Sh := ⟨0, 0⟩, gSh := swar16Zero, m0 := z1, qab := z1,
    g3Tri := z2, g3Out2 := z1, g3Out3 := swar16Zero,
    s4Tri := z3, s4Out2 := z2, s4Out3 := z1, s4Out4 := swar16Zero }

def swar16AddScaledFast (pn : SWAR16) (r scale : Nat) (v : P2) : SWAR16 :=
  let s := sh56 r
  (pn.1 + (scale * v.p) * s, pn.2 + (scale * v.n) * s)

def swar16AddNegScaledFast (pn : SWAR16) (r scale : Nat) (v : P2) : SWAR16 :=
  let s := sh56 r
  (pn.1 + (scale * v.n) * s, pn.2 + (scale * v.p) * s)

def addR8PairSignPos (kMod : Vec16 Nat) (i j : Nat) (st : BaseAccNat) : Option BaseAccNat :=
  let dotM := (2 * kMod.get i + 2 * kMod.get j) % 32
  match phaseIdx8OfMod dotM with
  | none => none
  | some r =>
    let v0m := w8_0m_v.get r; let v1m := w8_1m_v.get r; let v2m := w8_2m_v.get r
    let v0p := w8_0p_v.get r; let v1p := w8_1p_v.get r; let v2p := w8_2p_v.get r
    let gSh' := swar16AddScaledFast (swar16AddScaledFast st.gSh i 2 v1p) j 2 v1p
    let m0' := (st.m0.modify i (fun row => swar16AddScaledFast (swar16AddScaledFast row i 4 v0m) j 4 v0m)).modify j
      (fun row => swar16AddScaledFast row j 4 v0m)
    let qab' := (st.qab.modify i (fun row => swar16AddScaledFast (swar16AddScaledFast row i 4 v2p) j 4 v2p)).modify j
      (fun row => swar16AddScaledFast row j 4 v2p)
    let g3' := (st.g3Tri.modify i (fun pl =>
      (pl.modify i (fun cell => swar16AddScaledFast (swar16AddScaledFast cell i 8 v1m) j 8 v1m)).modify j
        (fun cell => swar16AddScaledFast cell j 8 v1m))).modify j (fun pl =>
      pl.modify j (fun cell => swar16AddScaledFast cell j 8 v1m))
    let s4' := (st.s4Tri.modify i (fun pl =>
      (pl.modify i (fun row =>
        (row.modify i (fun cell => swar16AddScaledFast (swar16AddScaledFast cell i 16 v2m) j 16 v2m)).modify j
          (fun cell => swar16AddScaledFast cell j 16 v2m))).modify j (fun row =>
        row.modify j (fun cell => swar16AddScaledFast cell j 16 v2m)))).modify j (fun pl =>
      pl.modify j (fun row =>
        row.modify j (fun cell => swar16AddScaledFast cell j 16 v2m)))
    some { st with m0Sh := addP2 st.m0Sh v0p, gSh := gSh', m0 := m0', qab := qab', g3Tri := g3', s4Tri := s4' }

def addR8PairSignNeg (kMod kNeg : Vec16 Nat) (i j : Nat) (st : BaseAccNat) : Option BaseAccNat :=
  let dotM := (2 * kMod.get i + 2 * kNeg.get j) % 32
  match phaseIdx8OfMod dotM with
  | none => none
  | some r =>
    let v0m := w8_0m_v.get r; let v1m := w8_1m_v.get r; let v2m := w8_2m_v.get r
    let v0p := w8_0p_v.get r; let v1p := w8_1p_v.get r; let v2p := w8_2p_v.get r
    let gSh' := swar16AddNegScaledFast (swar16AddScaledFast st.gSh i 2 v1p) j 2 v1p
    let m0' := (st.m0.modify i (fun row => swar16AddNegScaledFast (swar16AddScaledFast row i 4 v0m) j 4 v0m)).modify j
      (fun row => swar16AddScaledFast row j 4 v0m)
    let qab' := (st.qab.modify i (fun row => swar16AddNegScaledFast (swar16AddScaledFast row i 4 v2p) j 4 v2p)).modify j
      (fun row => swar16AddScaledFast row j 4 v2p)
    let g3' := (st.g3Tri.modify i (fun pl =>
      (pl.modify i (fun cell => swar16AddNegScaledFast (swar16AddScaledFast cell i 8 v1m) j 8 v1m)).modify j
        (fun cell => swar16AddScaledFast cell j 8 v1m))).modify j (fun pl =>
      pl.modify j (fun cell => swar16AddNegScaledFast cell j 8 v1m))
    let s4' := (st.s4Tri.modify i (fun pl =>
      (pl.modify i (fun row =>
        (row.modify i (fun cell => swar16AddNegScaledFast (swar16AddScaledFast cell i 16 v2m) j 16 v2m)).modify j
          (fun cell => swar16AddScaledFast cell j 16 v2m))).modify j (fun row =>
        row.modify j (fun cell => swar16AddNegScaledFast cell j 16 v2m)))).modify j (fun pl =>
      pl.modify j (fun row =>
        row.modify j (fun cell => swar16AddScaledFast cell j 16 v2m)))
    some { st with m0Sh := addP2 st.m0Sh v0p, gSh := gSh', m0 := m0', qab := qab', g3Tri := g3', s4Tri := s4' }

def buildR8PairsNatLoopJ (kMod kNeg : Vec16 Nat) (i : Nat) : Nat → Nat → BaseAccNat → Option BaseAccNat
  | 0, _, st => some st
  | rem + 1, j, st =>
    match addR8PairSignPos kMod i j st with
    | none => none
    | some st1 =>
      match addR8PairSignNeg kMod kNeg i j st1 with
      | none => none
      | some st2 => buildR8PairsNatLoopJ kMod kNeg i rem (j + 1) st2

def buildR8PairsNatLoopI (kMod kNeg : Vec16 Nat) : Nat → Nat → BaseAccNat → Option BaseAccNat
  | 0, _, st => some st
  | rem + 1, i, st =>
    match buildR8PairsNatLoopJ kMod kNeg i (15 - i) (i + 1) st with
    | none => none
    | some st' => buildR8PairsNatLoopI kMod kNeg rem (i + 1) st'

def collectOutersNat (kMod : Vec16 Nat) (outV : Vec8 Nat) :
    Option (Vec8 Nat × Vec8 Nat × List (Nat × Nat)) :=
  match phaseIdx8OfMod ((2 * kMod.get outV.e0) % 32),
        phaseIdx8OfMod ((2 * kMod.get outV.e1) % 32),
        phaseIdx8OfMod ((2 * kMod.get outV.e2) % 32),
        phaseIdx8OfMod ((2 * kMod.get outV.e3) % 32),
        phaseIdx8OfMod ((2 * kMod.get outV.e4) % 32),
        phaseIdx8OfMod ((2 * kMod.get outV.e5) % 32),
        phaseIdx8OfMod ((2 * kMod.get outV.e6) % 32),
        phaseIdx8OfMod ((2 * kMod.get outV.e7) % 32) with
  | some d0, some d1, some d2, some d3, some d4, some d5, some d6, some d7 =>
    let cnt := ((((((((Vec8.replicate 0).modify d0 (· + 1)).modify d1 (· + 1)).modify d2 (· + 1)).modify d3 (· + 1)).modify
      d4 (· + 1)).modify d5 (· + 1)).modify d6 (· + 1)).modify d7 (· + 1)
    let msk := ((((((((Vec8.replicate 0).modify d0 (· + sh56 outV.e0)).modify d1 (· + sh56 outV.e1)).modify
      d2 (· + sh56 outV.e2)).modify d3 (· + sh56 outV.e3)).modify d4 (· + sh56 outV.e4)).modify
      d5 (· + sh56 outV.e5)).modify d6 (· + sh56 outV.e6)).modify d7 (· + sh56 outV.e7)
    let ods := [(outV.e7, d7), (outV.e6, d6), (outV.e5, d5), (outV.e4, d4),
                (outV.e3, d3), (outV.e2, d2), (outV.e1, d1), (outV.e0, d0)]
    some (cnt, msk, ods)
  | _, _, _, _, _, _, _, _ => none

/-- Unrolled `d = c..7` inner accumulator (ZERO `Vec8.get`, ZERO `bit8`, ZERO `flipBit`, single `evalComb128`!). -/
def buildSupLoopDUnrolled
    (supSh : Vec8 Nat) (c2PosLo c2PosHi c2NegLo c2NegHi : Vec8 (Vec8 P2))
    (bab babc c p0 n0 : Nat) : SWAR16 :=
  let vC := evalComb128 c2PosLo c2PosHi c2NegLo c2NegHi bab
  let step (p n mask s : Nat) : SWAR16 :=
    let v := evalComb128 c2PosLo c2PosHi c2NegLo c2NegHi mask
    (p + v.p * s, n + v.n * s)
  match c with
  | 0 =>
    let p := p0 + vC.p * supSh.e0; let n := n0 + vC.n * supSh.e0
    let (p, n) := step p n (babc + 2)   supSh.e1
    let (p, n) := step p n (babc + 4)   supSh.e2
    let (p, n) := step p n (babc + 8)   supSh.e3
    let (p, n) := step p n (babc + 16)  supSh.e4
    let (p, n) := step p n (babc + 32)  supSh.e5
    let (p, n) := step p n (babc + 64)  supSh.e6
    step p n (babc + 128) supSh.e7
  | 1 =>
    let p := p0 + vC.p * supSh.e1; let n := n0 + vC.n * supSh.e1
    let (p, n) := step p n (babc + 4)   supSh.e2
    let (p, n) := step p n (babc + 8)   supSh.e3
    let (p, n) := step p n (babc + 16)  supSh.e4
    let (p, n) := step p n (babc + 32)  supSh.e5
    let (p, n) := step p n (babc + 64)  supSh.e6
    step p n (babc + 128) supSh.e7
  | 2 =>
    let p := p0 + vC.p * supSh.e2; let n := n0 + vC.n * supSh.e2
    let (p, n) := step p n (babc + 8)   supSh.e3
    let (p, n) := step p n (babc + 16)  supSh.e4
    let (p, n) := step p n (babc + 32)  supSh.e5
    let (p, n) := step p n (babc + 64)  supSh.e6
    step p n (babc + 128) supSh.e7
  | 3 =>
    let p := p0 + vC.p * supSh.e3; let n := n0 + vC.n * supSh.e3
    let (p, n) := step p n (babc + 16)  supSh.e4
    let (p, n) := step p n (babc + 32)  supSh.e5
    let (p, n) := step p n (babc + 64)  supSh.e6
    step p n (babc + 128) supSh.e7
  | 4 =>
    let p := p0 + vC.p * supSh.e4; let n := n0 + vC.n * supSh.e4
    let (p, n) := step p n (babc + 32)  supSh.e5
    let (p, n) := step p n (babc + 64)  supSh.e6
    step p n (babc + 128) supSh.e7
  | 5 =>
    let p := p0 + vC.p * supSh.e5; let n := n0 + vC.n * supSh.e5
    let (p, n) := step p n (babc + 64)  supSh.e6
    step p n (babc + 128) supSh.e7
  | 6 =>
    let p := p0 + vC.p * supSh.e6; let n := n0 + vC.n * supSh.e6
    step p n (babc + 128) supSh.e7
  | _ => (p0 + vC.p * supSh.e7, n0 + vC.n * supSh.e7)

def buildSupLoopCNat
    (supV supSh : Vec8 Nat)
    (c1PosLo c1PosHi c1NegLo c1NegHi c2PosLo c2PosHi c2NegLo c2NegHi f12Lo f12Hi : Vec8 (Vec8 P2))
    (act12a_2m : Vec8 SWAR16) (activeDlts : List (Nat × Nat))
    (a b ba bab : Nat) :
    Nat → Nat → Nat → Nat → Vec16 SWAR16 → SWAR16 × Vec16 SWAR16
  | 0, _, gp, gn, s4Row => ((gp, gn), s4Row)
  | rem + 1, c, gp, gn, s4Row =>
    let sc := supV.get c
    let s := supSh.get c
    let babc := match Nat.beq c b with | true => ba | false => bab + bit8 c
    let gv := evalComb128 c1PosLo c1PosHi c1NegLo c1NegHi babc
    let (ap, an) :=
      match Nat.beq a b with
      | true => act12a_2m.get c
      | false =>
        match Nat.beq b c with
        | true => act12a_2m.get a
        | false =>
          let dabc := evalMat128B f12Lo f12Hi babc
          addActiveDlts8PN dabc 2 w12d_2m_v activeDlts 0 0
    let (cp0, cn0) := s4Row.get sc
    let cell' := buildSupLoopDUnrolled supSh c2PosLo c2PosHi c2NegLo c2NegHi bab babc c (cp0 + ap) (cn0 + an)
    buildSupLoopCNat supV supSh c1PosLo c1PosHi c1NegLo c1NegHi c2PosLo c2PosHi c2NegLo c2NegHi
      f12Lo f12Hi act12a_2m activeDlts a b ba bab rem (c + 1)
      (gp + gv.p * s) (gn + gv.n * s) (s4Row.set sc cell')

def buildSupLoopBNat
    (supV supSh : Vec8 Nat)
    (f8 f12Lo f12Hi : Vec8 (Vec8 P2)) (w12s_0m w12s_2p : Vec8 P2)
    (c1PosLo c1PosHi c1NegLo c1NegHi c2PosLo c2PosHi c2NegLo c2NegHi : Vec8 (Vec8 P2))
    (act12a_2m : Vec8 SWAR16) (mv0 qv0 : P2) (act0_1m act0_2m : SWAR16)
    (activeDlts : List (Nat × Nat)) (a ba : Nat) :
    Nat → Nat → Nat → Nat → Nat → Nat → Vec16 SWAR16 → Vec16 SWAR16 → Vec16 (Vec16 SWAR16) →
    SWAR16 × SWAR16 × Vec16 SWAR16 × Vec16 SWAR16 × Vec16 (Vec16 SWAR16)
  | 0, _, m0p, m0n, qp, qn, g3Pl, s4O2Pl, s4Pl => ((m0p, m0n), (qp, qn), g3Pl, s4O2Pl, s4Pl)
  | rem + 1, b, m0p, m0n, qp, qn, g3Pl, s4O2Pl, s4Pl =>
    let sb := supV.get b
    let s := supSh.get b
    let (bab, mv, qv, (a1p, a1n), (a2p, a2n)) :=
      match Nat.beq b a with
      | true => (0, mv0, qv0, act0_1m, act0_2m)
      | false =>
        let bab' := ba + bit8 b
        let d8ab := evalMat64B f8 bab'
        let d12ab := evalMat128B f12Lo f12Hi bab'
        let mv8 := dot8Scalar d8ab w8_0m_v
        let mv12 := dot8Scalar d12ab w12s_0m
        let qv8 := dot8Scalar d8ab w8_2p_v
        let qv12 := dot8Scalar d12ab w12s_2p
        (bab', ⟨mv8.p + mv12.p, mv8.n + mv12.n⟩, ⟨qv8.p + qv12.p, qv8.n + qv12.n⟩,
         addActiveDlts8PN d12ab 2 w12d_1m_v activeDlts 0 0,
         addActiveDlts8PN d12ab 4 w12d_2m_v activeDlts 0 0)
    let (gp00, gn00) := g3Pl.get sb
    let (o2p, o2n) := s4O2Pl.get sb
    let (g3Cell', s4Row') :=
      buildSupLoopCNat supV supSh c1PosLo c1PosHi c1NegLo c1NegHi c2PosLo c2PosHi c2NegLo c2NegHi
        f12Lo f12Hi act12a_2m activeDlts a b ba bab (8 - b) b (gp00 + a1p) (gn00 + a1n) (s4Pl.get sb)
    buildSupLoopBNat supV supSh f8 f12Lo f12Hi w12s_0m w12s_2p
      c1PosLo c1PosHi c1NegLo c1NegHi c2PosLo c2PosHi c2NegLo c2NegHi
      act12a_2m mv0 qv0 act0_1m act0_2m activeDlts a ba rem (b + 1)
      (m0p + mv.p * s) (m0n + mv.n * s) (qp + qv.p * s) (qn + qv.n * s)
      (g3Pl.set sb g3Cell') (s4O2Pl.set sb (o2p + a2p, o2n + a2n)) (s4Pl.set sb s4Row')

def addOutersPairM0QabFast (sa : Nat) (da : P2) :
    List (Nat × Nat) → Vec16 SWAR16 → Vec16 SWAR16 → Vec16 SWAR16 × Vec16 SWAR16
  | [], m0, qab => (m0, qab)
  | (pOut, dlt) :: rest, m0, qab =>
    let (lo, hi) := sort2Nat sa pOut
    let hsh := sh56 hi
    let v0 := dot8Scalar da (w12d_0m_v.get dlt)
    let v2 := dot8Scalar da (w12d_2p_v.get dlt)
    addOutersPairM0QabFast sa da rest
      (m0.modify lo (fun row => swar16AddMaskP2 row hsh 2 v0))
      (qab.modify lo (fun row => swar16AddMaskP2 row hsh 2 v2))

def addOutersDiagM0QabFast (d0 : P2) :
    List (Nat × Nat) → Vec16 SWAR16 → Vec16 SWAR16 → Vec16 SWAR16 × Vec16 SWAR16
  | [], m0, qab => (m0, qab)
  | (pOut, dlt) :: rest, m0, qab =>
    let psh := sh56 pOut
    let v0 := dot8Scalar d0 (w12d_0m_v.get dlt)
    let v2 := dot8Scalar d0 (w12d_2p_v.get dlt)
    addOutersDiagM0QabFast d0 rest
      (m0.modify pOut (fun row => swar16AddMaskP2 row psh 4 v0))
      (qab.modify pOut (fun row => swar16AddMaskP2 row psh 4 v2))

def buildSupLoopANat
    (supV supSh : Vec8 Nat)
    (f8 f12Lo f12Hi : Vec8 (Vec8 P2)) (w12s_1p w12s_0m w12s_2p : Vec8 P2)
    (c1PosLo c1PosHi c1NegLo c1NegHi c2PosLo c2PosHi c2NegLo c2NegHi : Vec8 (Vec8 P2))
    (d12aVec : Vec8 P2) (act12a_2m : Vec8 SWAR16) (mv0 qv0 : P2) (act0_1m act0_2m : SWAR16)
    (activeDlts outerDlts : List (Nat × Nat)) :
    Nat → Nat → BaseAccNat → BaseAccNat
  | 0, _, st => st
  | rem + 1, a, st =>
    let sa := supV.get a
    let ba := bit8 a
    let d8a := evalMat64B f8 ba
    let d12a := d12aVec.get a
    let shA := supSh.get a
    let gs := addP2 (dot8Scalar d8a w8_1p_v) (dot8Scalar d12a w12s_1p)
    let gSh' := (st.gSh.1 + gs.p * shA, st.gSh.2 + gs.n * shA)
    let g3O2' := st.g3Out2.modify sa (fun (op, on) => addActiveDlts8PN d12a 4 w12d_1m_v activeDlts op on)
    let (a2p, a2n) := act12a_2m.get a
    let s4O3' := st.s4Out3.modify sa (fun (op, on) => (op + 4 * a2p, on + 4 * a2n))
    let (m0_1, qab_1) := addOutersPairM0QabFast sa d12a outerDlts st.m0 st.qab
    let (m0p0, m0n0) := m0_1.get sa
    let (qp0, qn0) := qab_1.get sa
    let (m0Row', qabRow', g3Pl', s4O2Pl', s4Pl') :=
      buildSupLoopBNat supV supSh f8 f12Lo f12Hi w12s_0m w12s_2p
        c1PosLo c1PosHi c1NegLo c1NegHi c2PosLo c2PosHi c2NegLo c2NegHi
        act12a_2m mv0 qv0 act0_1m act0_2m activeDlts a ba (8 - a) a m0p0 m0n0 qp0 qn0
        (st.g3Tri.get sa) (st.s4Out2.get sa) (st.s4Tri.get sa)
    let st' : BaseAccNat := { st with
      gSh := gSh', m0 := m0_1.set sa m0Row', qab := qab_1.set sa qabRow',
      g3Tri := st.g3Tri.set sa g3Pl', g3Out2 := g3O2',
      s4Tri := st.s4Tri.set sa s4Pl', s4Out2 := st.s4Out2.set sa s4O2Pl', s4Out3 := s4O3' }
    buildSupLoopANat supV supSh f8 f12Lo f12Hi w12s_1p w12s_0m w12s_2p
      c1PosLo c1PosHi c1NegLo c1NegHi c2PosLo c2PosHi c2NegLo c2NegHi
      d12aVec act12a_2m mv0 qv0 act0_1m act0_2m activeDlts outerDlts rem (a + 1) st'

def buildSupportCombinedFast (kMod kNeg : Vec16 Nat) (st : BaseAccNat) (pair : Vec8 Nat × Vec8 Nat) :
    Option BaseAccNat :=
  let (supV, outV) := pair
  let k0 := kMod.get supV.e0; let k1 := kMod.get supV.e1
  let k2 := kMod.get supV.e2; let k3 := kMod.get supV.e3
  let k4 := kMod.get supV.e4; let k5 := kMod.get supV.e5
  let k6 := kMod.get supV.e6; let k7 := kMod.get supV.e7
  let n0 := kNeg.get supV.e0; let n1 := kNeg.get supV.e1
  let n2 := kNeg.get supV.e2; let n3 := kNeg.get supV.e3
  let n4 := kNeg.get supV.e4; let n5 := kNeg.get supV.e5
  let n6 := kNeg.get supV.e6; let n7 := kNeg.get supV.e7
  match buildMat64Phase8 k0 k1 k2 k3 k4 k5 k6 k7 n1 n2 n3 n4 n5 n6 n7,
        buildMat64Phase8 k6 k0 k1 k2 k3 k4 k5 n7 n0 n1 n2 n3 n4 n5 k7,
        buildMat64Phase8 n6 k0 k1 k2 k3 k4 k5 k7 n0 n1 n2 n3 n4 n5 n7,
        collectOutersNat kMod outV with
  | some m8, some m12Lo, some m12Hi, some (outerCnt, outerMask, outerDlts) =>
    let f8 := fwht64 m8
    let t12Lo := fwht64 m12Lo
    let t12Hi := fwht64 m12Hi
    let f12Lo := add64 t12Lo t12Hi
    let f12Hi := sub64 t12Lo t12Hi
    let activeDlts := collectActiveDlts outerMask 8 []
    let w12s_0m := sumShiftedVec8V w12_0m_v outerCnt
    let w12s_1m := sumShiftedVec8V w12_1m_v outerCnt
    let w12s_2m := sumShiftedVec8V w12_2m_v outerCnt
    let w12s_0p := sumShiftedVec8V w12_0p_v outerCnt
    let w12s_1p := sumShiftedVec8V w12_1p_v outerCnt
    let w12s_2p := sumShiftedVec8V w12_2p_v outerCnt
    let h8_1m := map64Dot8 w8_1m_v f8
    let h8_2m := map64Dot8 w8_2m_v f8
    let h12s_1mLo := map64Dot8 w12s_1m f12Lo
    let h12s_1mHi := map64Dot8 w12s_1m f12Hi
    let h12s_2mLo := map64Dot8 w12s_2m f12Lo
    let h12s_2mHi := map64Dot8 w12s_2m f12Hi
    let (c1PosLo, c1PosHi) := comb64With128 addP2 h8_1m h12s_1mLo h12s_1mHi
    let (c1NegLo, c1NegHi) := comb64With128 subP2 h8_1m h12s_1mLo h12s_1mHi
    let (c2PosLo, c2PosHi) := comb64With128 addP2 h8_2m h12s_2mLo h12s_2mHi
    let (c2NegLo, c2NegHi) := comb64With128 subP2 h8_2m h12s_2mLo h12s_2mHi
    let d0_8 := f8.e0.e0
    let d0_12 := f12Lo.e0.e0
    let m0Sh' := addP2 st.m0Sh (addP2 (dot8Scalar d0_8 w8_0p_v) (dot8Scalar d0_12 w12s_0p))
    let gSh' := addActiveDlts8PN d0_12 2 w12d_1p_v activeDlts st.gSh.1 st.gSh.2
    let act0_1m := addActiveDlts8PN d0_12 2 w12d_1m_v activeDlts 0 0
    let act0_2m := addActiveDlts8PN d0_12 4 w12d_2m_v activeDlts 0 0
    let g3O3' := (st.g3Out3.1 + 4 * act0_1m.1, st.g3Out3.2 + 4 * act0_1m.2)
    let s4O4' := (st.s4Out4.1 + 4 * act0_2m.1, st.s4Out4.2 + 4 * act0_2m.2)
    let (m0', qab') := addOutersDiagM0QabFast d0_12 outerDlts st.m0 st.qab
    let mv0 := addP2 (dot8Scalar d0_8 w8_0m_v) (dot8Scalar d0_12 w12s_0m)
    let qv0 := addP2 (dot8Scalar d0_8 w8_2p_v) (dot8Scalar d0_12 w12s_2p)
    let d12aVec : Vec8 P2 :=
      ⟨evalMat128B f12Lo f12Hi 1,  evalMat128B f12Lo f12Hi 2,
       evalMat128B f12Lo f12Hi 4,  evalMat128B f12Lo f12Hi 8,
       evalMat128B f12Lo f12Hi 16, evalMat128B f12Lo f12Hi 32,
       evalMat128B f12Lo f12Hi 64, evalMat128B f12Lo f12Hi 128⟩
    let act12a_2m : Vec8 SWAR16 :=
      ⟨addActiveDlts8PN d12aVec.e0 2 w12d_2m_v activeDlts 0 0,
       addActiveDlts8PN d12aVec.e1 2 w12d_2m_v activeDlts 0 0,
       addActiveDlts8PN d12aVec.e2 2 w12d_2m_v activeDlts 0 0,
       addActiveDlts8PN d12aVec.e3 2 w12d_2m_v activeDlts 0 0,
       addActiveDlts8PN d12aVec.e4 2 w12d_2m_v activeDlts 0 0,
       addActiveDlts8PN d12aVec.e5 2 w12d_2m_v activeDlts 0 0,
       addActiveDlts8PN d12aVec.e6 2 w12d_2m_v activeDlts 0 0,
       addActiveDlts8PN d12aVec.e7 2 w12d_2m_v activeDlts 0 0⟩
    let supSh : Vec8 Nat :=
      ⟨sh56 supV.e0, sh56 supV.e1, sh56 supV.e2, sh56 supV.e3,
       sh56 supV.e4, sh56 supV.e5, sh56 supV.e6, sh56 supV.e7⟩
    let st0 : BaseAccNat := { st with m0Sh := m0Sh', gSh := gSh', m0 := m0', qab := qab', g3Out3 := g3O3', s4Out4 := s4O4' }
    some (buildSupLoopANat supV supSh f8 f12Lo f12Hi w12s_1p w12s_0m w12s_2p
      c1PosLo c1PosHi c1NegLo c1NegHi c2PosLo c2PosHi c2NegLo c2NegHi
      d12aVec act12a_2m mv0 qv0 act0_1m act0_2m activeDlts outerDlts 8 0 st0)
  | _, _, _, _ => none

def assembleBase1PassNat (k0Num32 : Vec16I) : Option BaseAccNat :=
  let kMod : Vec16 Nat :=
    ⟨mod32Int k0Num32.c0,  mod32Int k0Num32.c1,  mod32Int k0Num32.c2,  mod32Int k0Num32.c3,
     mod32Int k0Num32.c4,  mod32Int k0Num32.c5,  mod32Int k0Num32.c6,  mod32Int k0Num32.c7,
     mod32Int k0Num32.c8,  mod32Int k0Num32.c9,  mod32Int k0Num32.c10, mod32Int k0Num32.c11,
     mod32Int k0Num32.c12, mod32Int k0Num32.c13, mod32Int k0Num32.c14, mod32Int k0Num32.c15⟩
  let kNeg : Vec16 Nat := kMod.map negMod32
  match buildR8PairsNatLoopI kMod kNeg 15 0 BaseAccNat.empty with
  | none => none
  | some stP => foldlOpt (buildSupportCombinedFast kMod kNeg) rm14SupportsPaired stP

/-! ### 4. Binary-Split 1-Pass `SWAR16` Unpack & Fast `s4Canon` / `g3Canon` -/

def unpack16Bin (x : Nat) : Vec16 Nat :=
  match Nat.beq x 0 with
  | true => Vec16.replicate 0
  | false =>
    let lo8 := x % sh56_8;  let hi8 := x / sh56_8
    let a04 := lo8 % sh56_4; let a48 := lo8 / sh56_4
    let a8c := hi8 % sh56_4; let acf := hi8 / sh56_4
    let b02 := a04 % sh56_2; let b24 := a04 / sh56_2
    let b46 := a48 % sh56_2; let b68 := a48 / sh56_2
    let b8a := a8c % sh56_2; let bac := a8c / sh56_2
    let bce := acf % sh56_2; let bef := acf / sh56_2
    ⟨b02 % sh56_1, b02 / sh56_1, b24 % sh56_1, b24 / sh56_1,
     b46 % sh56_1, b46 / sh56_1, b68 % sh56_1, b68 / sh56_1,
     b8a % sh56_1, b8a / sh56_1, bac % sh56_1, bac / sh56_1,
     bce % sh56_1, bce / sh56_1, bef % sh56_1, bef / sh56_1⟩

def unpack1SwarBiased (pn : SWAR16) : Option (Vec16 Nat) :=
  let (p, n) := pn
  match Nat.beq p 0 && Nat.beq n 0 with
  | true => some zeroBiased16
  | false =>
    let pv := unpack16Bin p
    let nv := unpack16Bin n
    let ok :=
      Nat.ble nv.e0 PB_BIAS_NAT && Nat.ble nv.e1 PB_BIAS_NAT && Nat.ble nv.e2 PB_BIAS_NAT && Nat.ble nv.e3 PB_BIAS_NAT &&
      Nat.ble nv.e4 PB_BIAS_NAT && Nat.ble nv.e5 PB_BIAS_NAT && Nat.ble nv.e6 PB_BIAS_NAT && Nat.ble nv.e7 PB_BIAS_NAT &&
      Nat.ble nv.e8 PB_BIAS_NAT && Nat.ble nv.e9 PB_BIAS_NAT && Nat.ble nv.e10 PB_BIAS_NAT && Nat.ble nv.e11 PB_BIAS_NAT &&
      Nat.ble nv.e12 PB_BIAS_NAT && Nat.ble nv.e13 PB_BIAS_NAT && Nat.ble nv.e14 PB_BIAS_NAT && Nat.ble nv.e15 PB_BIAS_NAT
    match ok with
    | true =>
      some ⟨pv.e0 + PB_BIAS_NAT - nv.e0, pv.e1 + PB_BIAS_NAT - nv.e1, pv.e2 + PB_BIAS_NAT - nv.e2, pv.e3 + PB_BIAS_NAT - nv.e3,
            pv.e4 + PB_BIAS_NAT - nv.e4, pv.e5 + PB_BIAS_NAT - nv.e5, pv.e6 + PB_BIAS_NAT - nv.e6, pv.e7 + PB_BIAS_NAT - nv.e7,
            pv.e8 + PB_BIAS_NAT - nv.e8, pv.e9 + PB_BIAS_NAT - nv.e9, pv.e10 + PB_BIAS_NAT - nv.e10, pv.e11 + PB_BIAS_NAT - nv.e11,
            pv.e12 + PB_BIAS_NAT - nv.e12, pv.e13 + PB_BIAS_NAT - nv.e13, pv.e14 + PB_BIAS_NAT - nv.e14, pv.e15 + PB_BIAS_NAT - nv.e15⟩
    | false => none

def unpack1Vec16 (v : Vec16 SWAR16) : Option (Vec16 (Vec16 Nat)) :=
  match unpack1SwarBiased v.e0,  unpack1SwarBiased v.e1,  unpack1SwarBiased v.e2,  unpack1SwarBiased v.e3,
        unpack1SwarBiased v.e4,  unpack1SwarBiased v.e5,  unpack1SwarBiased v.e6,  unpack1SwarBiased v.e7,
        unpack1SwarBiased v.e8,  unpack1SwarBiased v.e9,  unpack1SwarBiased v.e10, unpack1SwarBiased v.e11,
        unpack1SwarBiased v.e12, unpack1SwarBiased v.e13, unpack1SwarBiased v.e14, unpack1SwarBiased v.e15 with
  | some r0, some r1, some r2, some r3, some r4, some r5, some r6, some r7,
    some r8, some r9, some r10, some r11, some r12, some r13, some r14, some r15 =>
    some ⟨r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15⟩
  | _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => none

def unpack1Vec16From (v : Vec16 SWAR16) : Nat → Nat → Vec16 (Vec16 Nat) → Option (Vec16 (Vec16 Nat))
  | 0, _, acc => some acc
  | rem + 1, idx, acc =>
    match unpack1SwarBiased (v.get idx) with
    | none => none
    | some cell => unpack1Vec16From v rem (idx + 1) (acc.set idx cell)

def unpack1MatUpper (m : Vec16 (Vec16 SWAR16)) :
    Nat → Nat → Vec16 (Vec16 (Vec16 Nat)) → Option (Vec16 (Vec16 (Vec16 Nat)))
  | 0, _, acc => some acc
  | rem + 1, a, acc =>
    match unpack1Vec16From (m.get a) (16 - a) a zeroBiasedMat16 with
    | none => none
    | some row => unpack1MatUpper m rem (a + 1) (acc.set a row)

def unpack1MatUpperFrom (m : Vec16 (Vec16 SWAR16)) :
    Nat → Nat → Vec16 (Vec16 (Vec16 Nat)) → Option (Vec16 (Vec16 (Vec16 Nat)))
  | 0, _, acc => some acc
  | rem + 1, b, acc =>
    match unpack1Vec16From (m.get b) (16 - b) b zeroBiasedMat16 with
    | none => none
    | some row => unpack1MatUpperFrom m rem (b + 1) (acc.set b row)

def unpack1S4TriUpper (t : Vec16 (Vec16 (Vec16 SWAR16))) :
    Nat → Nat → Vec16 (Vec16 (Vec16 (Vec16 Nat))) → Option (Vec16 (Vec16 (Vec16 (Vec16 Nat))))
  | 0, _, acc => some acc
  | rem + 1, a, acc =>
    match unpack1MatUpperFrom (t.get a) (16 - a) a (Vec16.replicate zeroBiasedMat16) with
    | none => none
    | some pl => unpack1S4TriUpper t rem (a + 1) (acc.set a pl)

def symMat16Fast (m : Vec16 (Vec16 Nat)) : Vec16 (Vec16 Nat) :=
  let mkRow (i : Nat) : Vec16 Nat :=
    let g (j : Nat) : Nat := match Nat.ble i j with | true => (m.get i).get j | false => (m.get j).get i
    ⟨g 0, g 1, g 2, g 3, g 4, g 5, g 6, g 7, g 8, g 9, g 10, g 11, g 12, g 13, g 14, g 15⟩
  ⟨mkRow 0, mkRow 1, mkRow 2, mkRow 3, mkRow 4, mkRow 5, mkRow 6, mkRow 7,
   mkRow 8, mkRow 9, mkRow 10, mkRow 11, mkRow 12, mkRow 13, mkRow 14, mkRow 15⟩

structure BaseUnpacked where
  g3Tri  : Vec16 (Vec16 (Vec16 Nat))
  g3Out2 : Vec16 (Vec16 Nat)
  g3Out3 : Vec16 Nat
  s4Tri  : Vec16 (Vec16 (Vec16 (Vec16 Nat)))
  s4Out2 : Vec16 (Vec16 (Vec16 Nat))
  s4Out3 : Vec16 (Vec16 Nat)
  s4Out4 : Vec16 Nat

def buildG3CanonRowZ (bu : BaseUnpacked) (x y : Nat) (rowY rowX : Vec16 (Vec16 Nat)) (cellXY : Vec16 Nat) :
    Nat → Nat → Vec16 Nat → Vec16 Nat
  | 0, _, acc => acc
  | rem + 1, z, acc =>
    let v0 := (rowY.get z).get x
    let v :=
      match Nat.beq x y with
      | true =>
        match Nat.beq y z with
        | true => v0 + bu.g3Out3.get x + PB_BIAS_NAT
        | false => v0 + cellXY.get z + (bu.g3Out2.get z).get x
      | false =>
        let v1 := v0 + (rowX.get z).get y
        match Nat.beq y z with
        | true => v1 + (bu.g3Out2.get x).get y
        | false => v1 + cellXY.get z
    buildG3CanonRowZ bu x y rowY rowX cellXY rem (z + 1) (acc.set z v)

def buildG3CanonLoopY (bu : BaseUnpacked) (x : Nat) (rowX : Vec16 (Vec16 Nat)) :
    Nat → Nat → Vec16 (Vec16 Nat) → Vec16 (Vec16 Nat)
  | 0, _, acc => acc
  | rem + 1, y, acc =>
    let rZ := buildG3CanonRowZ bu x y (bu.g3Tri.get y) rowX (rowX.get y) (16 - y) y (Vec16.replicate 0)
    buildG3CanonLoopY bu x rowX rem (y + 1) (acc.set y rZ)

def buildG3CanonLoopX (bu : BaseUnpacked) : Nat → Nat → Vec16 (Vec16 (Vec16 Nat)) → Vec16 (Vec16 (Vec16 Nat))
  | 0, _, acc => acc
  | rem + 1, x, acc =>
    let pl := buildG3CanonLoopY bu x (bu.g3Tri.get x) (16 - x) x (Vec16.replicate (Vec16.replicate 0))
    buildG3CanonLoopX bu rem (x + 1) (acc.set x pl)

def buildS4CanonLoopZ (bu : BaseUnpacked) (w x y : Nat)
    (s4XY s4WY s4WX o2Y o2W : Vec16 (Vec16 Nat)) (cWXY : Vec16 Nat) :
    Nat → Nat → Vec16 Nat → Vec16 Nat
  | 0, _, acc => acc
  | rem + 1, z, acc =>
    let v0 := (s4XY.get z).get w
    let v :=
      match Nat.beq w x with
      | true =>
        match Nat.beq x y with
        | true =>
          match Nat.beq y z with
          | true => v0 + bu.s4Out4.get w + 2 * PB_BIAS_NAT
          | false => v0 + cWXY.get z + (bu.s4Out3.get z).get w + PB_BIAS_NAT
        | false =>
          let v2 := v0 + (s4WX.get z).get y + (o2Y.get z).get w
          match Nat.beq y z with
          | true => v2 + (o2W.get x).get y
          | false => v2 + cWXY.get z
      | false =>
        let v1 := v0 + (s4WY.get z).get x
        match Nat.beq x y with
        | true =>
          match Nat.beq y z with
          | true => v1 + (bu.s4Out3.get w).get x + PB_BIAS_NAT
          | false => v1 + cWXY.get z + (o2W.get z).get x
        | false =>
          let v2 := v1 + (s4WX.get z).get y
          match Nat.beq y z with
          | true => v2 + (o2W.get x).get y
          | false => v2 + cWXY.get z
    buildS4CanonLoopZ bu w x y s4XY s4WY s4WX o2Y o2W cWXY rem (z + 1) (acc.set z v)

def buildS4CanonLoopY (bu : BaseUnpacked) (w x : Nat)
    (plX plW : Vec16 (Vec16 (Vec16 Nat))) (s4WX o2W : Vec16 (Vec16 Nat)) :
    Nat → Nat → Vec16 (Vec16 Nat) → Vec16 (Vec16 Nat)
  | 0, _, acc => acc
  | rem + 1, y, acc =>
    let rZ := buildS4CanonLoopZ bu w x y (plX.get y) (plW.get y) s4WX (bu.s4Out2.get y) o2W (s4WX.get y) (16 - y) y (Vec16.replicate 0)
    buildS4CanonLoopY bu w x plX plW s4WX o2W rem (y + 1) (acc.set y rZ)

def buildS4CanonLoopX (bu : BaseUnpacked) (w : Nat) (plW : Vec16 (Vec16 (Vec16 Nat))) (o2W : Vec16 (Vec16 Nat)) :
    Nat → Nat → Vec16 (Vec16 (Vec16 Nat)) → Vec16 (Vec16 (Vec16 Nat))
  | 0, _, acc => acc
  | rem + 1, x, acc =>
    let rY := buildS4CanonLoopY bu w x (bu.s4Tri.get x) plW (plW.get x) o2W (16 - x) x (Vec16.replicate (Vec16.replicate 0))
    buildS4CanonLoopX bu w plW o2W rem (x + 1) (acc.set x rY)

def buildS4CanonLoopW (bu : BaseUnpacked) :
    Nat → Nat → Vec16 (Vec16 (Vec16 (Vec16 Nat))) → Vec16 (Vec16 (Vec16 (Vec16 Nat)))
  | 0, _, acc => acc
  | rem + 1, w, acc =>
    let rX := buildS4CanonLoopX bu w (bu.s4Tri.get w) (bu.s4Out2.get w) (16 - w) w (Vec16.replicate (Vec16.replicate (Vec16.replicate 0)))
    buildS4CanonLoopW bu rem (w + 1) (acc.set w rX)

structure SymBaseNat where
  m0ShB   : Nat
  gShB    : Vec16 Nat
  m0Sym   : Vec16 (Vec16 Nat)
  qabSym  : Vec16 (Vec16 Nat)
  g3Canon : Vec16 (Vec16 (Vec16 Nat))
  s4Canon : Vec16 (Vec16 (Vec16 (Vec16 Nat)))

def buildSymBaseNat (k0Num32 : Vec16I) : Option SymBaseNat :=
  match assembleBase1PassNat k0Num32 with
  | none => none
  | some q =>
    match Nat.ble q.m0Sh.n PB_BIAS_NAT with
    | false => none
    | true =>
      let m0ShB := q.m0Sh.p + PB_BIAS_NAT - q.m0Sh.n
      match unpack1SwarBiased q.gSh, unpack1Vec16 q.m0, unpack1Vec16 q.qab,
            unpack1MatUpper q.g3Tri 16 0 (Vec16.replicate zeroBiasedMat16),
            unpack1Vec16 q.g3Out2, unpack1SwarBiased q.g3Out3,
            unpack1S4TriUpper q.s4Tri 16 0 (Vec16.replicate (Vec16.replicate zeroBiasedMat16)),
            unpack1MatUpper q.s4Out2 16 0 (Vec16.replicate zeroBiasedMat16),
            unpack1Vec16 q.s4Out3, unpack1SwarBiased q.s4Out4 with
      | some gShB, some m0U, some qabU, some g3TriU, some g3O2U, some g3O3U,
        some s4TriU, some s4O2U, some s4O3U, some s4O4U =>
        let bu : BaseUnpacked := { g3Tri := g3TriU, g3Out2 := g3O2U, g3Out3 := g3O3U, s4Tri := s4TriU, s4Out2 := s4O2U, s4Out3 := s4O3U, s4Out4 := s4O4U }
        let g3C := buildG3CanonLoopX bu 16 0 (Vec16.replicate (Vec16.replicate (Vec16.replicate 0)))
        let s4C := buildS4CanonLoopW bu 16 0 (Vec16.replicate (Vec16.replicate (Vec16.replicate (Vec16.replicate 0))))
        some { m0ShB := m0ShB, gShB := gShB, m0Sym := symMat16Fast m0U, qabSym := symMat16Fast qabU, g3Canon := g3C, s4Canon := s4C }
      | _, _, _, _, _, _, _, _, _, _ => none

/-! ### 5. Biased `Int → Nat` Conversion & Direct `N` Column Unpacker -/

def intToBiasedOpt (bias : Nat) (x : Int) : Option Nat :=
  match x with
  | Int.ofNat k => some (bias + k)
  | Int.negSucc k => match Nat.ble (k + 1) bias with | true => some (bias - (k + 1)) | false => none

def vec16IToBiasedOpt (bias : Nat) (v : Vec16I) : Option (Vec16 Nat) :=
  match intToBiasedOpt bias v.c0,  intToBiasedOpt bias v.c1,  intToBiasedOpt bias v.c2,  intToBiasedOpt bias v.c3,
        intToBiasedOpt bias v.c4,  intToBiasedOpt bias v.c5,  intToBiasedOpt bias v.c6,  intToBiasedOpt bias v.c7,
        intToBiasedOpt bias v.c8,  intToBiasedOpt bias v.c9,  intToBiasedOpt bias v.c10, intToBiasedOpt bias v.c11,
        intToBiasedOpt bias v.c12, intToBiasedOpt bias v.c13, intToBiasedOpt bias v.c14, intToBiasedOpt bias v.c15 with
  | some d0, some d1, some d2, some d3, some d4, some d5, some d6, some d7,
    some d8, some d9, some d10, some d11, some d12, some d13, some d14, some d15 =>
    some ⟨d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15⟩
  | _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => none

def mat16IToBiasedOpt (bias : Nat) (m : Vec16 Vec16I) : Option (Vec16 (Vec16 Nat)) :=
  match vec16IToBiasedOpt bias m.e0,  vec16IToBiasedOpt bias m.e1,  vec16IToBiasedOpt bias m.e2,  vec16IToBiasedOpt bias m.e3,
        vec16IToBiasedOpt bias m.e4,  vec16IToBiasedOpt bias m.e5,  vec16IToBiasedOpt bias m.e6,  vec16IToBiasedOpt bias m.e7,
        vec16IToBiasedOpt bias m.e8,  vec16IToBiasedOpt bias m.e9,  vec16IToBiasedOpt bias m.e10, vec16IToBiasedOpt bias m.e11,
        vec16IToBiasedOpt bias m.e12, vec16IToBiasedOpt bias m.e13, vec16IToBiasedOpt bias m.e14, vec16IToBiasedOpt bias m.e15 with
  | some r0, some r1, some r2, some r3, some r4, some r5, some r6, some r7,
    some r8, some r9, some r10, some r11, some r12, some r13, some r14, some r15 =>
    some ⟨r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15⟩
  | _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => none

def convertFacetsBiased : List (Vec16I × Vec16 Vec16I) → Option (List (Vec16I × Vec16 (Vec16 Nat)))
  | [] => some []
  | (w, lam20) :: rest =>
    match mat16IToBiasedOpt A_BIAS_NAT lam20, convertFacetsBiased rest with
    | some lamB, some rest' => some ((w, lamB) :: rest')
    | _, _ => none

def filterBlockFacetsNat (aIdx bIdx : Nat) :
    List (Vec16I × Vec16 (Vec16 Nat)) → List (Nat × Nat × Vec16 (Vec16 Nat))
  | [] => []
  | (w, lamB) :: rest =>
    let coeff := (w.getNat aIdx * w.getNat bIdx) * 32768
    match coeff with
    | Int.ofNat 0 => filterBlockFacetsNat aIdx bIdx rest
    | Int.ofNat k => (k, 0, lamB) :: filterBlockFacetsNat aIdx bIdx rest
    | Int.negSucc k => (0, k + 1, lamB) :: filterBlockFacetsNat aIdx bIdx rest

def unpackNBlockToColsFrom (u0 u1 u2 u3 u4 u5 u6 u7 : Vec16 Nat) : Vec16 (Vec16 Nat) :=
  let col0 : Vec16 Nat := ⟨N_BIAS_NAT, (N_SCALE - u0.e0) * N_SCALE, (N_SCALE - u0.e1) * N_SCALE, (N_SCALE - u0.e2) * N_SCALE, (N_SCALE - u0.e3) * N_SCALE, (N_SCALE - u0.e4) * N_SCALE, (N_SCALE - u0.e5) * N_SCALE, (N_SCALE - u0.e6) * N_SCALE, (N_SCALE - u0.e7) * N_SCALE, (N_SCALE - u0.e8) * N_SCALE, (N_SCALE - u0.e9) * N_SCALE, (N_SCALE - u0.e10) * N_SCALE, (N_SCALE - u0.e11) * N_SCALE, (N_SCALE - u0.e12) * N_SCALE, (N_SCALE - u0.e13) * N_SCALE, (N_SCALE - u0.e14) * N_SCALE⟩
  let col1 : Vec16 Nat := ⟨u0.e0 * N_SCALE, N_BIAS_NAT, (N_SCALE - u0.e15) * N_SCALE, (N_SCALE - u1.e0) * N_SCALE, (N_SCALE - u1.e1) * N_SCALE, (N_SCALE - u1.e2) * N_SCALE, (N_SCALE - u1.e3) * N_SCALE, (N_SCALE - u1.e4) * N_SCALE, (N_SCALE - u1.e5) * N_SCALE, (N_SCALE - u1.e6) * N_SCALE, (N_SCALE - u1.e7) * N_SCALE, (N_SCALE - u1.e8) * N_SCALE, (N_SCALE - u1.e9) * N_SCALE, (N_SCALE - u1.e10) * N_SCALE, (N_SCALE - u1.e11) * N_SCALE, (N_SCALE - u1.e12) * N_SCALE⟩
  let col2 : Vec16 Nat := ⟨u0.e1 * N_SCALE, u0.e15 * N_SCALE, N_BIAS_NAT, (N_SCALE - u1.e13) * N_SCALE, (N_SCALE - u1.e14) * N_SCALE, (N_SCALE - u1.e15) * N_SCALE, (N_SCALE - u2.e0) * N_SCALE, (N_SCALE - u2.e1) * N_SCALE, (N_SCALE - u2.e2) * N_SCALE, (N_SCALE - u2.e3) * N_SCALE, (N_SCALE - u2.e4) * N_SCALE, (N_SCALE - u2.e5) * N_SCALE, (N_SCALE - u2.e6) * N_SCALE, (N_SCALE - u2.e7) * N_SCALE, (N_SCALE - u2.e8) * N_SCALE, (N_SCALE - u2.e9) * N_SCALE⟩
  let col3 : Vec16 Nat := ⟨u0.e2 * N_SCALE, u1.e0 * N_SCALE, u1.e13 * N_SCALE, N_BIAS_NAT, (N_SCALE - u2.e10) * N_SCALE, (N_SCALE - u2.e11) * N_SCALE, (N_SCALE - u2.e12) * N_SCALE, (N_SCALE - u2.e13) * N_SCALE, (N_SCALE - u2.e14) * N_SCALE, (N_SCALE - u2.e15) * N_SCALE, (N_SCALE - u3.e0) * N_SCALE, (N_SCALE - u3.e1) * N_SCALE, (N_SCALE - u3.e2) * N_SCALE, (N_SCALE - u3.e3) * N_SCALE, (N_SCALE - u3.e4) * N_SCALE, (N_SCALE - u3.e5) * N_SCALE⟩
  let col4 : Vec16 Nat := ⟨u0.e3 * N_SCALE, u1.e1 * N_SCALE, u1.e14 * N_SCALE, u2.e10 * N_SCALE, N_BIAS_NAT, (N_SCALE - u3.e6) * N_SCALE, (N_SCALE - u3.e7) * N_SCALE, (N_SCALE - u3.e8) * N_SCALE, (N_SCALE - u3.e9) * N_SCALE, (N_SCALE - u3.e10) * N_SCALE, (N_SCALE - u3.e11) * N_SCALE, (N_SCALE - u3.e12) * N_SCALE, (N_SCALE - u3.e13) * N_SCALE, (N_SCALE - u3.e14) * N_SCALE, (N_SCALE - u3.e15) * N_SCALE, (N_SCALE - u4.e0) * N_SCALE⟩
  let col5 : Vec16 Nat := ⟨u0.e4 * N_SCALE, u1.e2 * N_SCALE, u1.e15 * N_SCALE, u2.e11 * N_SCALE, u3.e6 * N_SCALE, N_BIAS_NAT, (N_SCALE - u4.e1) * N_SCALE, (N_SCALE - u4.e2) * N_SCALE, (N_SCALE - u4.e3) * N_SCALE, (N_SCALE - u4.e4) * N_SCALE, (N_SCALE - u4.e5) * N_SCALE, (N_SCALE - u4.e6) * N_SCALE, (N_SCALE - u4.e7) * N_SCALE, (N_SCALE - u4.e8) * N_SCALE, (N_SCALE - u4.e9) * N_SCALE, (N_SCALE - u4.e10) * N_SCALE⟩
  let col6 : Vec16 Nat := ⟨u0.e5 * N_SCALE, u1.e3 * N_SCALE, u2.e0 * N_SCALE, u2.e12 * N_SCALE, u3.e7 * N_SCALE, u4.e1 * N_SCALE, N_BIAS_NAT, (N_SCALE - u4.e11) * N_SCALE, (N_SCALE - u4.e12) * N_SCALE, (N_SCALE - u4.e13) * N_SCALE, (N_SCALE - u4.e14) * N_SCALE, (N_SCALE - u4.e15) * N_SCALE, (N_SCALE - u5.e0) * N_SCALE, (N_SCALE - u5.e1) * N_SCALE, (N_SCALE - u5.e2) * N_SCALE, (N_SCALE - u5.e3) * N_SCALE⟩
  let col7 : Vec16 Nat := ⟨u0.e6 * N_SCALE, u1.e4 * N_SCALE, u2.e1 * N_SCALE, u2.e13 * N_SCALE, u3.e8 * N_SCALE, u4.e2 * N_SCALE, u4.e11 * N_SCALE, N_BIAS_NAT, (N_SCALE - u5.e4) * N_SCALE, (N_SCALE - u5.e5) * N_SCALE, (N_SCALE - u5.e6) * N_SCALE, (N_SCALE - u5.e7) * N_SCALE, (N_SCALE - u5.e8) * N_SCALE, (N_SCALE - u5.e9) * N_SCALE, (N_SCALE - u5.e10) * N_SCALE, (N_SCALE - u5.e11) * N_SCALE⟩
  let col8 : Vec16 Nat := ⟨u0.e7 * N_SCALE, u1.e5 * N_SCALE, u2.e2 * N_SCALE, u2.e14 * N_SCALE, u3.e9 * N_SCALE, u4.e3 * N_SCALE, u4.e12 * N_SCALE, u5.e4 * N_SCALE, N_BIAS_NAT, (N_SCALE - u5.e12) * N_SCALE, (N_SCALE - u5.e13) * N_SCALE, (N_SCALE - u5.e14) * N_SCALE, (N_SCALE - u5.e15) * N_SCALE, (N_SCALE - u6.e0) * N_SCALE, (N_SCALE - u6.e1) * N_SCALE, (N_SCALE - u6.e2) * N_SCALE⟩
  let col9 : Vec16 Nat := ⟨u0.e8 * N_SCALE, u1.e6 * N_SCALE, u2.e3 * N_SCALE, u2.e15 * N_SCALE, u3.e10 * N_SCALE, u4.e4 * N_SCALE, u4.e13 * N_SCALE, u5.e5 * N_SCALE, u5.e12 * N_SCALE, N_BIAS_NAT, (N_SCALE - u6.e3) * N_SCALE, (N_SCALE - u6.e4) * N_SCALE, (N_SCALE - u6.e5) * N_SCALE, (N_SCALE - u6.e6) * N_SCALE, (N_SCALE - u6.e7) * N_SCALE, (N_SCALE - u6.e8) * N_SCALE⟩
  let col10 : Vec16 Nat := ⟨u0.e9 * N_SCALE, u1.e7 * N_SCALE, u2.e4 * N_SCALE, u3.e0 * N_SCALE, u3.e11 * N_SCALE, u4.e5 * N_SCALE, u4.e14 * N_SCALE, u5.e6 * N_SCALE, u5.e13 * N_SCALE, u6.e3 * N_SCALE, N_BIAS_NAT, (N_SCALE - u6.e9) * N_SCALE, (N_SCALE - u6.e10) * N_SCALE, (N_SCALE - u6.e11) * N_SCALE, (N_SCALE - u6.e12) * N_SCALE, (N_SCALE - u6.e13) * N_SCALE⟩
  let col11 : Vec16 Nat := ⟨u0.e10 * N_SCALE, u1.e8 * N_SCALE, u2.e5 * N_SCALE, u3.e1 * N_SCALE, u3.e12 * N_SCALE, u4.e6 * N_SCALE, u4.e15 * N_SCALE, u5.e7 * N_SCALE, u5.e14 * N_SCALE, u6.e4 * N_SCALE, u6.e9 * N_SCALE, N_BIAS_NAT, (N_SCALE - u6.e14) * N_SCALE, (N_SCALE - u6.e15) * N_SCALE, (N_SCALE - u7.e0) * N_SCALE, (N_SCALE - u7.e1) * N_SCALE⟩
  let col12 : Vec16 Nat := ⟨u0.e11 * N_SCALE, u1.e9 * N_SCALE, u2.e6 * N_SCALE, u3.e2 * N_SCALE, u3.e13 * N_SCALE, u4.e7 * N_SCALE, u5.e0 * N_SCALE, u5.e8 * N_SCALE, u5.e15 * N_SCALE, u6.e5 * N_SCALE, u6.e10 * N_SCALE, u6.e14 * N_SCALE, N_BIAS_NAT, (N_SCALE - u7.e2) * N_SCALE, (N_SCALE - u7.e3) * N_SCALE, (N_SCALE - u7.e4) * N_SCALE⟩
  let col13 : Vec16 Nat := ⟨u0.e12 * N_SCALE, u1.e10 * N_SCALE, u2.e7 * N_SCALE, u3.e3 * N_SCALE, u3.e14 * N_SCALE, u4.e8 * N_SCALE, u5.e1 * N_SCALE, u5.e9 * N_SCALE, u6.e0 * N_SCALE, u6.e6 * N_SCALE, u6.e11 * N_SCALE, u6.e15 * N_SCALE, u7.e2 * N_SCALE, N_BIAS_NAT, (N_SCALE - u7.e5) * N_SCALE, (N_SCALE - u7.e6) * N_SCALE⟩
  let col14 : Vec16 Nat := ⟨u0.e13 * N_SCALE, u1.e11 * N_SCALE, u2.e8 * N_SCALE, u3.e4 * N_SCALE, u3.e15 * N_SCALE, u4.e9 * N_SCALE, u5.e2 * N_SCALE, u5.e10 * N_SCALE, u6.e1 * N_SCALE, u6.e7 * N_SCALE, u6.e12 * N_SCALE, u7.e0 * N_SCALE, u7.e3 * N_SCALE, u7.e5 * N_SCALE, N_BIAS_NAT, (N_SCALE - u7.e7) * N_SCALE⟩
  let col15 : Vec16 Nat := ⟨u0.e14 * N_SCALE, u1.e12 * N_SCALE, u2.e9 * N_SCALE, u3.e5 * N_SCALE, u4.e0 * N_SCALE, u4.e10 * N_SCALE, u5.e3 * N_SCALE, u5.e11 * N_SCALE, u6.e2 * N_SCALE, u6.e8 * N_SCALE, u6.e13 * N_SCALE, u7.e1 * N_SCALE, u7.e4 * N_SCALE, u7.e6 * N_SCALE, u7.e7 * N_SCALE, N_BIAS_NAT⟩
  ⟨col0, col1, col2, col3, col4, col5, col6, col7, col8, col9, col10, col11, col12, col13, col14, col15⟩

def unpackNBlockToCols (packed : Nat) : Vec16 (Vec16 Nat) :=
  let lo4 := packed % P25_64; let hi4 := packed / P25_64
  let c01 := lo4 % P25_32;    let c23 := lo4 / P25_32
  let c45 := hi4 % P25_32;    let c67 := hi4 / P25_32
  unpackNBlockToColsFrom
    (unpack16_25Nat (c01 % P25_16)) (unpack16_25Nat (c01 / P25_16))
    (unpack16_25Nat (c23 % P25_16)) (unpack16_25Nat (c23 / P25_16))
    (unpack16_25Nat (c45 % P25_16)) (unpack16_25Nat (c45 / P25_16))
    (unpack16_25Nat (c67 % P25_16)) (unpack16_25Nat (c67 / P25_16))

/-! ### 6. Compact Symmetric `s4` Block Builder & Zero-Branch `16 × 1` Dense Kronecker Gershgorin -/

def buildA16 (grpA : Vec16 PackedRCol) (sP : Nat) : Nat :=
  let a := grpA.e15.revFull * sP + grpA.e14.revFull
  let a := a * sP + grpA.e13.revFull
  let a := a * sP + grpA.e12.revFull
  let a := a * sP + grpA.e11.revFull
  let a := a * sP + grpA.e10.revFull
  let a := a * sP + grpA.e9.revFull
  let a := a * sP + grpA.e8.revFull
  let a := a * sP + grpA.e7.revFull
  let a := a * sP + grpA.e6.revFull
  let a := a * sP + grpA.e5.revFull
  let a := a * sP + grpA.e4.revFull
  let a := a * sP + grpA.e3.revFull
  let a := a * sP + grpA.e2.revFull
  let a := a * sP + grpA.e1.revFull
  a * sP + grpA.e0.revFull

def extractQ16 (prod sh sP1 sP2 sP4 sP8 : Nat) : Vec16 Nat :=
  let qAll := prod / sh
  let qLo8 := qAll % sP8; let qHi8 := qAll / sP8
  let q04 := qLo8 % sP4;  let q48 := qLo8 / sP4
  let q8c := qHi8 % sP4;  let qcf := qHi8 / sP4
  let q02 := q04 % sP2;   let q24 := q04 / sP2
  let q46 := q48 % sP2;   let q68 := q48 / sP2
  let q8a := q8c % sP2;   let qac := q8c / sP2
  let qce := qcf % sP2;   let qef := qcf / sP2
  ⟨q02 % BR_MASK, (q02 / sP1) % BR_MASK, q24 % BR_MASK, (q24 / sP1) % BR_MASK,
   q46 % BR_MASK, (q46 / sP1) % BR_MASK, q68 % BR_MASK, (q68 / sP1) % BR_MASK,
   q8a % BR_MASK, (q8a / sP1) % BR_MASK, qac % BR_MASK, (qac / sP1) % BR_MASK,
   qce % BR_MASK, (qce / sP1) % BR_MASK, qef % BR_MASK, (qef / sP1) % BR_MASK⟩

def getS4Cell4 (s4C : Vec16 (Vec16 (Vec16 (Vec16 Nat))))
    (plU : Vec16 (Vec16 (Vec16 Nat))) (rowUV : Vec16 (Vec16 Nat)) (cellUVW : Vec16 Nat)
    (u v w j : Nat) : Nat :=
  match Nat.ble w j with
  | true => cellUVW.get j
  | false =>
    match Nat.ble v j with
    | true => (rowUV.get j).get w
    | false =>
      match Nat.ble u j with
      | true => ((plU.get j).get v).get w
      | false => (((s4C.get j).get u).get v).get w

def buildS4BlockSym (s4C : Vec16 (Vec16 (Vec16 (Vec16 Nat)))) (aIdx bIdx : Nat) : Vec16 (Vec16 Nat) :=
  let (u0, v0, w0) := sort3ABLeNat aIdx bIdx 0
  let pl0 := s4C.get u0; let r0 := pl0.get v0; let c0 := r0.get w0
  let m_0_0 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 0; let m_0_1 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 1; let m_0_2 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 2; let m_0_3 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 3
  let m_0_4 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 4; let m_0_5 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 5; let m_0_6 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 6; let m_0_7 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 7
  let m_0_8 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 8; let m_0_9 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 9; let m_0_10 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 10; let m_0_11 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 11
  let m_0_12 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 12; let m_0_13 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 13; let m_0_14 := getS4Cell4 s4C pl0 r0 c0 u0 v0 w0 14; let m_0_15 := c0.e15
  let (u1, v1, w1) := sort3ABLeNat aIdx bIdx 1
  let pl1 := s4C.get u1; let r1 := pl1.get v1; let c1 := r1.get w1
  let m_1_1 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 1; let m_1_2 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 2; let m_1_3 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 3; let m_1_4 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 4
  let m_1_5 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 5; let m_1_6 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 6; let m_1_7 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 7; let m_1_8 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 8
  let m_1_9 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 9; let m_1_10 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 10; let m_1_11 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 11; let m_1_12 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 12
  let m_1_13 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 13; let m_1_14 := getS4Cell4 s4C pl1 r1 c1 u1 v1 w1 14; let m_1_15 := c1.e15
  let (u2, v2, w2) := sort3ABLeNat aIdx bIdx 2
  let pl2 := s4C.get u2; let r2 := pl2.get v2; let c2 := r2.get w2
  let m_2_2 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 2; let m_2_3 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 3; let m_2_4 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 4; let m_2_5 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 5
  let m_2_6 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 6; let m_2_7 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 7; let m_2_8 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 8; let m_2_9 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 9
  let m_2_10 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 10; let m_2_11 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 11; let m_2_12 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 12; let m_2_13 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 13
  let m_2_14 := getS4Cell4 s4C pl2 r2 c2 u2 v2 w2 14; let m_2_15 := c2.e15
  let (u3, v3, w3) := sort3ABLeNat aIdx bIdx 3
  let pl3 := s4C.get u3; let r3 := pl3.get v3; let c3 := r3.get w3
  let m_3_3 := getS4Cell4 s4C pl3 r3 c3 u3 v3 w3 3; let m_3_4 := getS4Cell4 s4C pl3 r3 c3 u3 v3 w3 4; let m_3_5 := getS4Cell4 s4C pl3 r3 c3 u3 v3 w3 5; let m_3_6 := getS4Cell4 s4C pl3 r3 c3 u3 v3 w3 6
  let m_3_7 := getS4Cell4 s4C pl3 r3 c3 u3 v3 w3 7; let m_3_8 := getS4Cell4 s4C pl3 r3 c3 u3 v3 w3 8; let m_3_9 := getS4Cell4 s4C pl3 r3 c3 u3 v3 w3 9; let m_3_10 := getS4Cell4 s4C pl3 r3 c3 u3 v3 w3 10
  let m_3_11 := getS4Cell4 s4C pl3 r3 c3 u3 v3 w3 11; let m_3_12 := getS4Cell4 s4C pl3 r3 c3 u3 v3 w3 12; let m_3_13 := getS4Cell4 s4C pl3 r3 c3 u3 v3 w3 13; let m_3_14 := getS4Cell4 s4C pl3 r3 c3 u3 v3 w3 14
  let m_3_15 := c3.e15
  let (u4, v4, w4) := sort3ABLeNat aIdx bIdx 4
  let pl4 := s4C.get u4; let r4 := pl4.get v4; let c4 := r4.get w4
  let m_4_4 := getS4Cell4 s4C pl4 r4 c4 u4 v4 w4 4; let m_4_5 := getS4Cell4 s4C pl4 r4 c4 u4 v4 w4 5; let m_4_6 := getS4Cell4 s4C pl4 r4 c4 u4 v4 w4 6; let m_4_7 := getS4Cell4 s4C pl4 r4 c4 u4 v4 w4 7
  let m_4_8 := getS4Cell4 s4C pl4 r4 c4 u4 v4 w4 8; let m_4_9 := getS4Cell4 s4C pl4 r4 c4 u4 v4 w4 9; let m_4_10 := getS4Cell4 s4C pl4 r4 c4 u4 v4 w4 10; let m_4_11 := getS4Cell4 s4C pl4 r4 c4 u4 v4 w4 11
  let m_4_12 := getS4Cell4 s4C pl4 r4 c4 u4 v4 w4 12; let m_4_13 := getS4Cell4 s4C pl4 r4 c4 u4 v4 w4 13; let m_4_14 := getS4Cell4 s4C pl4 r4 c4 u4 v4 w4 14; let m_4_15 := c4.e15
  let (u5, v5, w5) := sort3ABLeNat aIdx bIdx 5
  let pl5 := s4C.get u5; let r5 := pl5.get v5; let c5 := r5.get w5
  let m_5_5 := getS4Cell4 s4C pl5 r5 c5 u5 v5 w5 5; let m_5_6 := getS4Cell4 s4C pl5 r5 c5 u5 v5 w5 6; let m_5_7 := getS4Cell4 s4C pl5 r5 c5 u5 v5 w5 7; let m_5_8 := getS4Cell4 s4C pl5 r5 c5 u5 v5 w5 8
  let m_5_9 := getS4Cell4 s4C pl5 r5 c5 u5 v5 w5 9; let m_5_10 := getS4Cell4 s4C pl5 r5 c5 u5 v5 w5 10; let m_5_11 := getS4Cell4 s4C pl5 r5 c5 u5 v5 w5 11; let m_5_12 := getS4Cell4 s4C pl5 r5 c5 u5 v5 w5 12
  let m_5_13 := getS4Cell4 s4C pl5 r5 c5 u5 v5 w5 13; let m_5_14 := getS4Cell4 s4C pl5 r5 c5 u5 v5 w5 14; let m_5_15 := c5.e15
  let (u6, v6, w6) := sort3ABLeNat aIdx bIdx 6
  let pl6 := s4C.get u6; let r6 := pl6.get v6; let c6 := r6.get w6
  let m_6_6 := getS4Cell4 s4C pl6 r6 c6 u6 v6 w6 6; let m_6_7 := getS4Cell4 s4C pl6 r6 c6 u6 v6 w6 7; let m_6_8 := getS4Cell4 s4C pl6 r6 c6 u6 v6 w6 8; let m_6_9 := getS4Cell4 s4C pl6 r6 c6 u6 v6 w6 9
  let m_6_10 := getS4Cell4 s4C pl6 r6 c6 u6 v6 w6 10; let m_6_11 := getS4Cell4 s4C pl6 r6 c6 u6 v6 w6 11; let m_6_12 := getS4Cell4 s4C pl6 r6 c6 u6 v6 w6 12; let m_6_13 := getS4Cell4 s4C pl6 r6 c6 u6 v6 w6 13
  let m_6_14 := getS4Cell4 s4C pl6 r6 c6 u6 v6 w6 14; let m_6_15 := c6.e15
  let (u7, v7, w7) := sort3ABLeNat aIdx bIdx 7
  let pl7 := s4C.get u7; let r7 := pl7.get v7; let c7 := r7.get w7
  let m_7_7 := getS4Cell4 s4C pl7 r7 c7 u7 v7 w7 7; let m_7_8 := getS4Cell4 s4C pl7 r7 c7 u7 v7 w7 8; let m_7_9 := getS4Cell4 s4C pl7 r7 c7 u7 v7 w7 9; let m_7_10 := getS4Cell4 s4C pl7 r7 c7 u7 v7 w7 10
  let m_7_11 := getS4Cell4 s4C pl7 r7 c7 u7 v7 w7 11; let m_7_12 := getS4Cell4 s4C pl7 r7 c7 u7 v7 w7 12; let m_7_13 := getS4Cell4 s4C pl7 r7 c7 u7 v7 w7 13; let m_7_14 := getS4Cell4 s4C pl7 r7 c7 u7 v7 w7 14
  let m_7_15 := c7.e15
  let (u8, v8, w8) := sort3ABLeNat aIdx bIdx 8
  let pl8 := s4C.get u8; let r8 := pl8.get v8; let c8 := r8.get w8
  let m_8_8 := getS4Cell4 s4C pl8 r8 c8 u8 v8 w8 8; let m_8_9 := getS4Cell4 s4C pl8 r8 c8 u8 v8 w8 9; let m_8_10 := getS4Cell4 s4C pl8 r8 c8 u8 v8 w8 10; let m_8_11 := getS4Cell4 s4C pl8 r8 c8 u8 v8 w8 11
  let m_8_12 := getS4Cell4 s4C pl8 r8 c8 u8 v8 w8 12; let m_8_13 := getS4Cell4 s4C pl8 r8 c8 u8 v8 w8 13; let m_8_14 := getS4Cell4 s4C pl8 r8 c8 u8 v8 w8 14; let m_8_15 := c8.e15
  let (u9, v9, w9) := sort3ABLeNat aIdx bIdx 9
  let pl9 := s4C.get u9; let r9 := pl9.get v9; let c9 := r9.get w9
  let m_9_9 := getS4Cell4 s4C pl9 r9 c9 u9 v9 w9 9; let m_9_10 := getS4Cell4 s4C pl9 r9 c9 u9 v9 w9 10; let m_9_11 := getS4Cell4 s4C pl9 r9 c9 u9 v9 w9 11; let m_9_12 := getS4Cell4 s4C pl9 r9 c9 u9 v9 w9 12
  let m_9_13 := getS4Cell4 s4C pl9 r9 c9 u9 v9 w9 13; let m_9_14 := getS4Cell4 s4C pl9 r9 c9 u9 v9 w9 14; let m_9_15 := c9.e15
  let (u10, v10, w10) := sort3ABLeNat aIdx bIdx 10
  let pl10 := s4C.get u10; let r10 := pl10.get v10; let c10 := r10.get w10
  let m_10_10 := getS4Cell4 s4C pl10 r10 c10 u10 v10 w10 10; let m_10_11 := getS4Cell4 s4C pl10 r10 c10 u10 v10 w10 11; let m_10_12 := getS4Cell4 s4C pl10 r10 c10 u10 v10 w10 12; let m_10_13 := getS4Cell4 s4C pl10 r10 c10 u10 v10 w10 13
  let m_10_14 := getS4Cell4 s4C pl10 r10 c10 u10 v10 w10 14; let m_10_15 := c10.e15
  let (u11, v11, w11) := sort3ABLeNat aIdx bIdx 11
  let pl11 := s4C.get u11; let r11 := pl11.get v11; let c11 := r11.get w11
  let m_11_11 := getS4Cell4 s4C pl11 r11 c11 u11 v11 w11 11; let m_11_12 := getS4Cell4 s4C pl11 r11 c11 u11 v11 w11 12; let m_11_13 := getS4Cell4 s4C pl11 r11 c11 u11 v11 w11 13; let m_11_14 := getS4Cell4 s4C pl11 r11 c11 u11 v11 w11 14
  let m_11_15 := c11.e15
  let (u12, v12, w12) := sort3ABLeNat aIdx bIdx 12
  let pl12 := s4C.get u12; let r12 := pl12.get v12; let c12 := r12.get w12
  let m_12_12 := getS4Cell4 s4C pl12 r12 c12 u12 v12 w12 12; let m_12_13 := getS4Cell4 s4C pl12 r12 c12 u12 v12 w12 13; let m_12_14 := getS4Cell4 s4C pl12 r12 c12 u12 v12 w12 14; let m_12_15 := c12.e15
  let (u13, v13, w13) := sort3ABLeNat aIdx bIdx 13
  let pl13 := s4C.get u13; let r13 := pl13.get v13; let c13 := r13.get w13
  let m_13_13 := getS4Cell4 s4C pl13 r13 c13 u13 v13 w13 13; let m_13_14 := getS4Cell4 s4C pl13 r13 c13 u13 v13 w13 14; let m_13_15 := c13.e15
  let (u14, v14, w14) := sort3ABLeNat aIdx bIdx 14
  let pl14 := s4C.get u14; let r14 := pl14.get v14; let c14 := r14.get w14
  let m_14_14 := getS4Cell4 s4C pl14 r14 c14 u14 v14 w14 14; let m_14_15 := c14.e15
  let (u15, v15, w15) := sort3ABLeNat aIdx bIdx 15
  let pl15 := s4C.get u15; let r15 := pl15.get v15; let c15 := r15.get w15
  let m_15_15 := c15.e15
  let col0 : Vec16 Nat := ⟨m_0_0, m_0_1, m_0_2, m_0_3, m_0_4, m_0_5, m_0_6, m_0_7, m_0_8, m_0_9, m_0_10, m_0_11, m_0_12, m_0_13, m_0_14, m_0_15⟩
  let col1 : Vec16 Nat := ⟨m_0_1, m_1_1, m_1_2, m_1_3, m_1_4, m_1_5, m_1_6, m_1_7, m_1_8, m_1_9, m_1_10, m_1_11, m_1_12, m_1_13, m_1_14, m_1_15⟩
  let col2 : Vec16 Nat := ⟨m_0_2, m_1_2, m_2_2, m_2_3, m_2_4, m_2_5, m_2_6, m_2_7, m_2_8, m_2_9, m_2_10, m_2_11, m_2_12, m_2_13, m_2_14, m_2_15⟩
  let col3 : Vec16 Nat := ⟨m_0_3, m_1_3, m_2_3, m_3_3, m_3_4, m_3_5, m_3_6, m_3_7, m_3_8, m_3_9, m_3_10, m_3_11, m_3_12, m_3_13, m_3_14, m_3_15⟩
  let col4 : Vec16 Nat := ⟨m_0_4, m_1_4, m_2_4, m_3_4, m_4_4, m_4_5, m_4_6, m_4_7, m_4_8, m_4_9, m_4_10, m_4_11, m_4_12, m_4_13, m_4_14, m_4_15⟩
  let col5 : Vec16 Nat := ⟨m_0_5, m_1_5, m_2_5, m_3_5, m_4_5, m_5_5, m_5_6, m_5_7, m_5_8, m_5_9, m_5_10, m_5_11, m_5_12, m_5_13, m_5_14, m_5_15⟩
  let col6 : Vec16 Nat := ⟨m_0_6, m_1_6, m_2_6, m_3_6, m_4_6, m_5_6, m_6_6, m_6_7, m_6_8, m_6_9, m_6_10, m_6_11, m_6_12, m_6_13, m_6_14, m_6_15⟩
  let col7 : Vec16 Nat := ⟨m_0_7, m_1_7, m_2_7, m_3_7, m_4_7, m_5_7, m_6_7, m_7_7, m_7_8, m_7_9, m_7_10, m_7_11, m_7_12, m_7_13, m_7_14, m_7_15⟩
  let col8 : Vec16 Nat := ⟨m_0_8, m_1_8, m_2_8, m_3_8, m_4_8, m_5_8, m_6_8, m_7_8, m_8_8, m_8_9, m_8_10, m_8_11, m_8_12, m_8_13, m_8_14, m_8_15⟩
  let col9 : Vec16 Nat := ⟨m_0_9, m_1_9, m_2_9, m_3_9, m_4_9, m_5_9, m_6_9, m_7_9, m_8_9, m_9_9, m_9_10, m_9_11, m_9_12, m_9_13, m_9_14, m_9_15⟩
  let col10 : Vec16 Nat := ⟨m_0_10, m_1_10, m_2_10, m_3_10, m_4_10, m_5_10, m_6_10, m_7_10, m_8_10, m_9_10, m_10_10, m_10_11, m_10_12, m_10_13, m_10_14, m_10_15⟩
  let col11 : Vec16 Nat := ⟨m_0_11, m_1_11, m_2_11, m_3_11, m_4_11, m_5_11, m_6_11, m_7_11, m_8_11, m_9_11, m_10_11, m_11_11, m_11_12, m_11_13, m_11_14, m_11_15⟩
  let col12 : Vec16 Nat := ⟨m_0_12, m_1_12, m_2_12, m_3_12, m_4_12, m_5_12, m_6_12, m_7_12, m_8_12, m_9_12, m_10_12, m_11_12, m_12_12, m_12_13, m_12_14, m_12_15⟩
  let col13 : Vec16 Nat := ⟨m_0_13, m_1_13, m_2_13, m_3_13, m_4_13, m_5_13, m_6_13, m_7_13, m_8_13, m_9_13, m_10_13, m_11_13, m_12_13, m_13_13, m_13_14, m_13_15⟩
  let col14 : Vec16 Nat := ⟨m_0_14, m_1_14, m_2_14, m_3_14, m_4_14, m_5_14, m_6_14, m_7_14, m_8_14, m_9_14, m_10_14, m_11_14, m_12_14, m_13_14, m_14_14, m_14_15⟩
  let col15 : Vec16 Nat := ⟨m_0_15, m_1_15, m_2_15, m_3_15, m_4_15, m_5_15, m_6_15, m_7_15, m_8_15, m_9_15, m_10_15, m_11_15, m_12_15, m_13_15, m_14_15, m_15_15⟩
  ⟨col0, col1, col2, col3, col4, col5, col6, col7, col8, col9, col10, col11, col12, col13, col14, col15⟩

def getG3Entry (g3Canon : Vec16 (Vec16 (Vec16 Nat))) (bIdx i j : Nat) : Nat :=
  let (x, y, z) := sort3Nat bIdx i j
  ((g3Canon.get x).get y).get z

def sumFacetColPN (i j : Nat) : List (Nat × Nat × Vec16 (Vec16 Nat)) → Nat → Nat → Nat × Nat
  | [], p, n => (p, n)
  | (cp, cn, lamB) :: rest, p, n =>
    let lv := (lamB.get i).get j
    match Nat.beq cp 0 with
    | true => sumFacetColPN i j rest (p + cn * A_BIAS_NAT) (n + cn * lv)
    | false => sumFacetColPN i j rest (p + cp * lv) (n + cp * A_BIAS_NAT)

def sumFacetM0PN (i j : Nat) : List (Vec16I × Vec16 (Vec16 Nat)) → Nat → Nat → Nat × Nat
  | [], p, n => (p, n)
  | (_, lamB) :: rest, p, n =>
    sumFacetM0PN i j rest (p + 2048 * A_BIAS_NAT) (n + 2048 * (lamB.get i).get j)

def evalCol16OffZeroBranch
    (s4Col : Vec16 Nat)
    (srShift shift cOff sP1 sP2 sP4 sP8 sh a16 : Nat)
    (sumA : Vec16 Nat) (fpB sumB : Nat)
    (nCol offA : Vec16 Nat) : Nat × Vec16 Nat :=
  let qs := extractQ16 (a16 * fpB) sh sP1 sP2 sP4 sP8
  let e0 := absDiffNat ((sumA.e0 + sumB) * srShift + 2 * s4Col.e0 + nCol.e0) (cOff + qs.e0 * shift)
  let e1 := absDiffNat ((sumA.e1 + sumB) * srShift + 2 * s4Col.e1 + nCol.e1) (cOff + qs.e1 * shift)
  let e2 := absDiffNat ((sumA.e2 + sumB) * srShift + 2 * s4Col.e2 + nCol.e2) (cOff + qs.e2 * shift)
  let e3 := absDiffNat ((sumA.e3 + sumB) * srShift + 2 * s4Col.e3 + nCol.e3) (cOff + qs.e3 * shift)
  let e4 := absDiffNat ((sumA.e4 + sumB) * srShift + 2 * s4Col.e4 + nCol.e4) (cOff + qs.e4 * shift)
  let e5 := absDiffNat ((sumA.e5 + sumB) * srShift + 2 * s4Col.e5 + nCol.e5) (cOff + qs.e5 * shift)
  let e6 := absDiffNat ((sumA.e6 + sumB) * srShift + 2 * s4Col.e6 + nCol.e6) (cOff + qs.e6 * shift)
  let e7 := absDiffNat ((sumA.e7 + sumB) * srShift + 2 * s4Col.e7 + nCol.e7) (cOff + qs.e7 * shift)
  let e8 := absDiffNat ((sumA.e8 + sumB) * srShift + 2 * s4Col.e8 + nCol.e8) (cOff + qs.e8 * shift)
  let e9 := absDiffNat ((sumA.e9 + sumB) * srShift + 2 * s4Col.e9 + nCol.e9) (cOff + qs.e9 * shift)
  let e10 := absDiffNat ((sumA.e10 + sumB) * srShift + 2 * s4Col.e10 + nCol.e10) (cOff + qs.e10 * shift)
  let e11 := absDiffNat ((sumA.e11 + sumB) * srShift + 2 * s4Col.e11 + nCol.e11) (cOff + qs.e11 * shift)
  let e12 := absDiffNat ((sumA.e12 + sumB) * srShift + 2 * s4Col.e12 + nCol.e12) (cOff + qs.e12 * shift)
  let e13 := absDiffNat ((sumA.e13 + sumB) * srShift + 2 * s4Col.e13 + nCol.e13) (cOff + qs.e13 * shift)
  let e14 := absDiffNat ((sumA.e14 + sumB) * srShift + 2 * s4Col.e14 + nCol.e14) (cOff + qs.e14 * shift)
  let e15 := absDiffNat ((sumA.e15 + sumB) * srShift + 2 * s4Col.e15 + nCol.e15) (cOff + qs.e15 * shift)
  let sumCol := (((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7))) +
                (((e8 + e9) + (e10 + e11)) + ((e12 + e13) + (e14 + e15)))
  (sumCol, ⟨offA.e0 + e0, offA.e1 + e1, offA.e2 + e2, offA.e3 + e3,
            offA.e4 + e4, offA.e5 + e5, offA.e6 + e6, offA.e7 + e7,
            offA.e8 + e8, offA.e9 + e9, offA.e10 + e10, offA.e11 + e11,
            offA.e12 + e12, offA.e13 + e13, offA.e14 + e14, offA.e15 + e15⟩)

def procOffBlockColsLoop
    (evalCol : Nat → Nat → Nat → Vec16 Nat → Vec16 Nat → Nat × Vec16 Nat)
    (rSliceB : Vec16 (Nat × Nat)) (hasN : Bool) (nCols : Vec16 (Vec16 Nat)) :
    Nat → Nat → Vec16 Nat → Vec16 Nat → Vec16 Nat × Vec16 Nat
  | 0, _, offA, offB => (offA, offB)
  | rem + 1, j, offA, offB =>
    let (fp, sb) := rSliceB.get j
    let nCol := match hasN with | true => nCols.get j | false => zeroNCol16
    let (c, oa') := evalCol j fp sb nCol offA
    procOffBlockColsLoop evalCol rSliceB hasN nCols rem (j + 1) oa' (offB.modify j (· + c))

def procOffBlockColsGen
    (evalCol : Nat → Nat → Nat → Vec16 Nat → Vec16 Nat → Nat × Vec16 Nat)
    (rSliceB : Vec16 (Nat × Nat)) (hasN : Bool) (nCols : Vec16 (Vec16 Nat))
    (offA offB : Vec16 Nat) : Vec16 Nat × Vec16 Nat :=
  procOffBlockColsLoop evalCol rSliceB hasN nCols 16 0 offA offB

def procOffBlockFastNat
    (s4Cols : Vec16 (Vec16 Nat)) (qabB : Nat)
    (srShift shift cOff sP1 sP2 sP4 sP8 sh a16 : Nat)
    (sumA : Vec16 Nat) (rSliceB : Vec16 (Nat × Nat))
    (hasN : Bool) (nCols : Vec16 (Vec16 Nat))
    (offA offB : Vec16 Nat) : Option (Vec16 Nat × Vec16 Nat) :=
  let dOk :=
    Nat.ble qabB (s4Cols.e0.e0 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e1.e1 + PB_BIAS_NAT) &&
    Nat.ble qabB (s4Cols.e2.e2 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e3.e3 + PB_BIAS_NAT) &&
    Nat.ble qabB (s4Cols.e4.e4 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e5.e5 + PB_BIAS_NAT) &&
    Nat.ble qabB (s4Cols.e6.e6 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e7.e7 + PB_BIAS_NAT) &&
    Nat.ble qabB (s4Cols.e8.e8 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e9.e9 + PB_BIAS_NAT) &&
    Nat.ble qabB (s4Cols.e10.e10 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e11.e11 + PB_BIAS_NAT) &&
    Nat.ble qabB (s4Cols.e12.e12 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e13.e13 + PB_BIAS_NAT) &&
    Nat.ble qabB (s4Cols.e14.e14 + PB_BIAS_NAT) && Nat.ble qabB (s4Cols.e15.e15 + PB_BIAS_NAT)
  match dOk with
  | false => none
  | true =>
    some (procOffBlockColsGen
      (fun j fpB sumB nCol oa =>
        let col := s4Cols.get j
        evalCol16OffZeroBranch (col.set j (col.get j + PB_BIAS_NAT - qabB))
          srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA fpB sumB nCol oa)
      rSliceB hasN nCols offA offB)

def evalCol16OffFacets
    (s4Col : Vec16 Nat) (qabB : Nat)
    (blkFacets : List (Nat × Nat × Vec16 (Vec16 Nat)))
    (srShift shift cOff sP1 sP2 sP4 sP8 sh a16 : Nat)
    (sumA : Vec16 Nat) (j fpB sumB : Nat)
    (nCol offA : Vec16 Nat) : Nat × Vec16 Nat :=
  let qs := extractQ16 (a16 * fpB) sh sP1 sP2 sP4 sP8
  let qab2 := 2 * qabB; let pb2 := 2 * PB_BIAS_NAT
  let cell (i s4v sumAi ni qi : Nat) : Nat :=
    let (fp, fn) := sumFacetColPN i j blkFacets 0 0
    let lhs0 := (sumAi + sumB) * srShift + 2 * s4v + ni + fp
    let rhs0 := cOff + qi * shift + fn
    match Nat.beq i j with | true => absDiffNat (lhs0 + pb2) (rhs0 + qab2) | false => absDiffNat lhs0 rhs0
  let e0 := cell 0 s4Col.e0 sumA.e0 nCol.e0 qs.e0; let e1 := cell 1 s4Col.e1 sumA.e1 nCol.e1 qs.e1
  let e2 := cell 2 s4Col.e2 sumA.e2 nCol.e2 qs.e2; let e3 := cell 3 s4Col.e3 sumA.e3 nCol.e3 qs.e3
  let e4 := cell 4 s4Col.e4 sumA.e4 nCol.e4 qs.e4; let e5 := cell 5 s4Col.e5 sumA.e5 nCol.e5 qs.e5
  let e6 := cell 6 s4Col.e6 sumA.e6 nCol.e6 qs.e6; let e7 := cell 7 s4Col.e7 sumA.e7 nCol.e7 qs.e7
  let e8 := cell 8 s4Col.e8 sumA.e8 nCol.e8 qs.e8; let e9 := cell 9 s4Col.e9 sumA.e9 nCol.e9 qs.e9
  let e10 := cell 10 s4Col.e10 sumA.e10 nCol.e10 qs.e10; let e11 := cell 11 s4Col.e11 sumA.e11 nCol.e11 qs.e11
  let e12 := cell 12 s4Col.e12 sumA.e12 nCol.e12 qs.e12; let e13 := cell 13 s4Col.e13 sumA.e13 nCol.e13 qs.e13
  let e14 := cell 14 s4Col.e14 sumA.e14 nCol.e14 qs.e14; let e15 := cell 15 s4Col.e15 sumA.e15 nCol.e15 qs.e15
  let sumCol := (((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7))) +
                (((e8 + e9) + (e10 + e11)) + ((e12 + e13) + (e14 + e15)))
  (sumCol, ⟨offA.e0 + e0, offA.e1 + e1, offA.e2 + e2, offA.e3 + e3,
            offA.e4 + e4, offA.e5 + e5, offA.e6 + e6, offA.e7 + e7,
            offA.e8 + e8, offA.e9 + e9, offA.e10 + e10, offA.e11 + e11,
            offA.e12 + e12, offA.e13 + e13, offA.e14 + e14, offA.e15 + e15⟩)

def evalCol16Row0Off
    (g3Canon : Vec16 (Vec16 (Vec16 Nat))) (gShBVal : Nat)
    (gam20B : Vec16 (Vec16 Nat)) (kaPos kaNeg : Nat)
    (srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 : Nat)
    (sumA : Vec16 Nat) (bIdx j fpB sumB : Nat)
    (nCol offA : Vec16 Nat) : Nat × Vec16 Nat :=
  let qs := extractQ16 (a16 * fpB) sh sP1 sP2 sP4 sP8
  let gamCol := gam20B.get j
  let cNegBase := biasShift + 8 * (G3_BIAS_NAT + N_BIAS_NAT)
  let cell (i sumAi ni qi gami : Nat) : Nat :=
    let g3v := getG3Entry g3Canon bIdx i j
    let (cp, cn) :=
      match Nat.beq kaPos 0 && Nat.beq kaNeg 0 with
      | true => (0, 0)
      | false =>
        match Nat.beq kaNeg 0 with
        | true => (kaPos * A_BIAS_NAT, kaPos * gami)
        | false => (kaNeg * gami, kaNeg * A_BIAS_NAT)
    let lhs0 := (sumAi + sumB) * srShift + 8 * (g3v + ni + cp)
    let rhs0 := cNegBase + qi * shift + 8 * cn
    match Nat.beq i j with
    | true => absDiffNat (lhs0 + 8 * PB_BIAS_NAT) (rhs0 + 8 * gShBVal)
    | false => absDiffNat lhs0 rhs0
  let e0 := cell 0 sumA.e0 nCol.e0 qs.e0 gamCol.e0; let e1 := cell 1 sumA.e1 nCol.e1 qs.e1 gamCol.e1
  let e2 := cell 2 sumA.e2 nCol.e2 qs.e2 gamCol.e2; let e3 := cell 3 sumA.e3 nCol.e3 qs.e3 gamCol.e3
  let e4 := cell 4 sumA.e4 nCol.e4 qs.e4 gamCol.e4; let e5 := cell 5 sumA.e5 nCol.e5 qs.e5 gamCol.e5
  let e6 := cell 6 sumA.e6 nCol.e6 qs.e6 gamCol.e6; let e7 := cell 7 sumA.e7 nCol.e7 qs.e7 gamCol.e7
  let e8 := cell 8 sumA.e8 nCol.e8 qs.e8 gamCol.e8; let e9 := cell 9 sumA.e9 nCol.e9 qs.e9 gamCol.e9
  let e10 := cell 10 sumA.e10 nCol.e10 qs.e10 gamCol.e10; let e11 := cell 11 sumA.e11 nCol.e11 qs.e11 gamCol.e11
  let e12 := cell 12 sumA.e12 nCol.e12 qs.e12 gamCol.e12; let e13 := cell 13 sumA.e13 nCol.e13 qs.e13 gamCol.e13
  let e14 := cell 14 sumA.e14 nCol.e14 qs.e14 gamCol.e14; let e15 := cell 15 sumA.e15 nCol.e15 qs.e15 gamCol.e15
  let sumCol := (((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7))) +
                (((e8 + e9) + (e10 + e11)) + ((e12 + e13) + (e14 + e15)))
  (sumCol, ⟨offA.e0 + e0, offA.e1 + e1, offA.e2 + e2, offA.e3 + e3,
            offA.e4 + e4, offA.e5 + e5, offA.e6 + e6, offA.e7 + e7,
            offA.e8 + e8, offA.e9 + e9, offA.e10 + e10, offA.e11 + e11,
            offA.e12 + e12, offA.e13 + e13, offA.e14 + e14, offA.e15 + e15⟩)


def procDiagBlockRow0LoopI
    (sym : SymBaseNat) (c00Pos c00Neg : Nat) (useClip : Bool)
    (sig20B gam20B : Vec16 (Vec16 Nat)) (facetPairsB : List (Vec16I × Vec16 (Vec16 Nat)))
    (srShift shift biasShift : Nat) (sumA : Vec16 Nat)
    (j sumB : Nat) (qs : Vec16 Nat) :
    Nat → Nat → Nat → Vec16 Nat → Nat × Vec16 Nat
  | 0, _, obJ, offA => (obJ, offA)
  | rem + 1, i, obJ, offA =>
    let m0v := (sym.m0Sym.get i).get j
    let sigv := (sig20B.get i).get j
    let (fp, fn) := sumFacetM0PN i j facetPairsB 0 0
    let (cp, cn) :=
      match useClip with
      | false => (0, 0)
      | true =>
        let gamv := (gam20B.get i).get j
        match Nat.beq c00Neg 0 with
        | true => (c00Pos * 32 * A_BIAS_NAT, c00Pos * 32 * gamv)
        | false => (c00Neg * 32 * gamv, c00Neg * 32 * A_BIAS_NAT)
    let posH := 2 * m0v + 3 * 256 * A_BIAS_NAT + cp + fp
    let negH := 2 * PB_BIAS_NAT + 3 * 256 * sigv + cn + fn
    let lhs := (sumA.get i + sumB) * srShift + 64 * posH
    let rhs := biasShift + qs.get i * shift + 64 * negH
    let ae := absDiffNat lhs rhs
    procDiagBlockRow0LoopI sym c00Pos c00Neg useClip sig20B gam20B facetPairsB
      srShift shift biasShift sumA j sumB qs rem (i + 1) (obJ + ae) (offA.modify i (· + ae))

def procDiagBlockRow0LoopJ
    (sym : SymBaseNat) (c00Pos c00Neg : Nat) (useClip : Bool)
    (sig20B gam20B : Vec16 (Vec16 Nat)) (facetPairsB : List (Vec16I × Vec16 (Vec16 Nat)))
    (srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 : Nat)
    (sumA : Vec16 Nat) (rSliceA : Vec16 (Nat × Nat)) :
    Nat → Nat → Vec16 Nat → Vec16 Nat → Vec16 Nat × Vec16 Nat
  | 0, _, diagA, offA => (diagA, offA)
  | rem + 1, j, diagA, offA =>
    let (fpB, sumB) := rSliceA.get j
    let qs := extractQ16 (a16 * fpB) sh sP1 sP2 sP4 sP8
    let m0v := (sym.m0Sym.get j).get j
    let sigv := (sig20B.get j).get j
    let (fp, fn) := sumFacetM0PN j j facetPairsB 0 0
    let (cp, cn) :=
      match useClip with
      | false => (0, 0)
      | true =>
        let gamv := (gam20B.get j).get j
        match Nat.beq c00Neg 0 with
        | true => (c00Pos * 32 * A_BIAS_NAT, c00Pos * 32 * gamv)
        | false => (c00Neg * 32 * gamv, c00Neg * 32 * A_BIAS_NAT)
    let posH := 2 * m0v + 3 * 256 * A_BIAS_NAT + cp + fp
    let negH := 2 * sym.m0ShB + 3 * 256 * sigv + cn + fn
    let lhs := (sumA.get j + sumB) * srShift + 64 * posH
    let rhs := biasShift + qs.get j * shift + 64 * negH
    let dJJ := lhs - rhs
    let (obJ, offA1) :=
      procDiagBlockRow0LoopI sym c00Pos c00Neg useClip sig20B gam20B facetPairsB
        srShift shift biasShift sumA j sumB qs j 0 (offA.get j) offA
    procDiagBlockRow0LoopJ sym c00Pos c00Neg useClip sig20B gam20B facetPairsB
      srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA rem (j + 1)
      (diagA.set j dJJ) (offA1.set j obJ)

def procDiagBlockAGe1LoopI
    (s4Col : Vec16 Nat)
    (useClip : Bool) (sig20B gam20B : Vec16 (Vec16 Nat))
    (blkFacets : List (Nat × Nat × Vec16 (Vec16 Nat)))
    (srShift shift biasShift : Nat) (sumA : Vec16 Nat) (j sumB : Nat) (qs : Vec16 Nat) :
    Nat → Nat → Nat → Vec16 Nat → Nat × Vec16 Nat
  | 0, _, obJ, offA => (obJ, offA)
  | rem + 1, i, obJ, offA =>
    let s4v := s4Col.get i
    let sigv := (sig20B.get i).get j
    let (gp, gn) := match useClip with | true => (32768 * A_BIAS_NAT, 32768 * (gam20B.get i).get j) | false => (0, 0)
    let (fp, fn) := sumFacetColPN i j blkFacets 0 0
    let lhs := (sumA.get i + sumB) * srShift + 2 * s4v + 32768 * sigv + gp + fp
    let rhs := biasShift + qs.get i * shift + 2 * S4_BIAS_NAT + 32768 * A_BIAS_NAT + gn + fn
    let ae := absDiffNat lhs rhs
    procDiagBlockAGe1LoopI s4Col useClip sig20B gam20B blkFacets
      srShift shift biasShift sumA j sumB qs rem (i + 1) (obJ + ae) (offA.modify i (· + ae))

def procDiagBlockAGe1LoopJ
    (s4Cols : Vec16 (Vec16 Nat)) (qabB : Nat)
    (useClip : Bool) (sig20B gam20B : Vec16 (Vec16 Nat))
    (blkFacets : List (Nat × Nat × Vec16 (Vec16 Nat)))
    (srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 : Nat)
    (sumA : Vec16 Nat) (rSliceA : Vec16 (Nat × Nat)) :
    Nat → Nat → Vec16 Nat → Vec16 Nat → Vec16 Nat × Vec16 Nat
  | 0, _, diagA, offA => (diagA, offA)
  | rem + 1, j, diagA, offA =>
    let (fpB, sumB) := rSliceA.get j
    let qs := extractQ16 (a16 * fpB) sh sP1 sP2 sP4 sP8
    let s4Col := s4Cols.get j
    let s4jj := s4Col.get j
    let sigjj := (sig20B.get j).get j
    let (gp, gn) := match useClip with | true => (32768 * A_BIAS_NAT, 32768 * (gam20B.get j).get j) | false => (0, 0)
    let (fp, fn) := sumFacetColPN j j blkFacets 0 0
    let lhs := (sumA.get j + sumB) * srShift + 2 * s4jj + 2 * PB_BIAS_NAT + 32768 * sigjj + gp + fp
    let rhs := biasShift + qs.get j * shift + 2 * S4_BIAS_NAT + 2 * qabB + 32768 * A_BIAS_NAT + gn + fn
    let dJJ := lhs - rhs
    let (obJ, offA1) :=
      procDiagBlockAGe1LoopI s4Col useClip sig20B gam20B blkFacets
        srShift shift biasShift sumA j sumB qs j 0 (offA.get j) offA
    procDiagBlockAGe1LoopJ s4Cols qabB useClip sig20B gam20B blkFacets
      srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA rem (j + 1)
      (diagA.set j dJJ) (offA1.set j obJ)

def procOuterLoopBNat
    (sym : SymBaseNat) (k0Num32 : Vec16I) (useClip : Bool)
    (gam20B : Vec16 (Vec16 Nat)) (facetPairsB : List (Vec16I × Vec16 (Vec16 Nat)))
    (a srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 : Nat)
    (sumA : Vec16 Nat) :
    Nat → List (Vec16 PackedRCol) → List (Nat × Nat) → Vec16 Nat → Vec17 (Vec16 Nat) →
    Option (Vec16 Nat × Vec17 (Vec16 Nat))
  | _, [], _, offA, offV => some (offA, offV)
  | b, grpB :: restB, nRowA, offA, offV =>
    let rSliceB := headGroup grpB
    let (nRowNext, hasN, nCols) :=
      match nRowA with
      | (b', packed) :: nTail =>
        match Nat.beq b' b with
        | true => (nTail, true, unpackNBlockToCols packed)
        | false => (nRowA, false, Vec16.replicate zeroNCol16)
      | [] => ([], false, Vec16.replicate zeroNCol16)
    let blkOpt : Option (Vec16 Nat × Vec16 Nat) :=
      match Nat.beq a 0 with
      | true =>
        let bIdx := b - 1
        let (kaPos, kaNeg) :=
          match useClip with
          | false => (0, 0)
          | true =>
            match k0Num32.getNat bIdx with
            | Int.ofNat k => (k * 1024, 0)
            | Int.negSucc k => (0, (k + 1) * 1024)
        some (procOffBlockColsGen
          (evalCol16Row0Off sym.g3Canon (sym.gShB.get bIdx) gam20B kaPos kaNeg srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA bIdx)
          rSliceB hasN nCols offA (offV.get b))
      | false =>
        let aIdx := a - 1; let bIdx := b - 1
        let qabB := (sym.qabSym.get aIdx).get bIdx
        let s4Cols := buildS4BlockSym sym.s4Canon aIdx bIdx
        let blkFacets := filterBlockFacetsNat aIdx bIdx facetPairsB
        let cOff := 2 * S4_BIAS_NAT + biasShift + N_BIAS_NAT
        match blkFacets with
        | [] =>
          procOffBlockFastNat s4Cols qabB srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA rSliceB hasN nCols offA (offV.get b)
        | _ =>
          some (procOffBlockColsGen
            (fun j fpB sumB nCol oa => evalCol16OffFacets (s4Cols.get j) qabB blkFacets srShift shift cOff sP1 sP2 sP4 sP8 sh a16 sumA j fpB sumB nCol oa)
            rSliceB hasN nCols offA (offV.get b))
    match blkOpt with
    | none => none
    | some (offA', offB') =>
      procOuterLoopBNat sym k0Num32 useClip gam20B facetPairsB
        a srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA
        (b + 1) restB nRowNext offA' (offV.modify b (fun _ => offB'))

def checkDiagDomVec16Nat (d o : Vec16 Nat) : Bool :=
  Nat.blt o.e0 d.e0   && Nat.blt o.e1 d.e1   && Nat.blt o.e2 d.e2   && Nat.blt o.e3 d.e3   &&
  Nat.blt o.e4 d.e4   && Nat.blt o.e5 d.e5   && Nat.blt o.e6 d.e6   && Nat.blt o.e7 d.e7   &&
  Nat.blt o.e8 d.e8   && Nat.blt o.e9 d.e9   && Nat.blt o.e10 d.e10 && Nat.blt o.e11 d.e11 &&
  Nat.blt o.e12 d.e12 && Nat.blt o.e13 d.e13 && Nat.blt o.e14 d.e14 && Nat.blt o.e15 d.e15

def procOuterRowStepNat
    (sym : SymBaseNat) (k0Num32 : Vec16I) (c00Pos c00Neg : Nat) (useClip : Bool)
    (sig20B gam20B : Vec16 (Vec16 Nat)) (facetPairsB : List (Vec16I × Vec16 (Vec16 Nat)))
    (nByRow : Vec17 (List (Nat × Nat))) (shift a : Nat)
    (grpA : Vec16 PackedRCol) (restA : List (Vec16 PackedRCol))
    (offV : Vec17 (Vec16 Nat)) : Option (Vec17 (Vec16 Nat)) :=
  let len := 16 * (a + 1)
  let sP1 := Nat.pow 2 (WR_BITS * len)
  let sP2 := sP1 * sP1
  let sP4 := sP2 * sP2
  let sP8 := sP4 * sP4
  let sh  := Nat.pow 2 (WR_BITS * (len - 1))
  let biasNat : Nat := len * SR_NAT * SR_NAT
  let srShift := SR_NAT * shift
  let biasShift := biasNat * shift
  let a16 := buildA16 grpA sP1
  let rSliceA := headGroup grpA
  let sumA : Vec16 Nat := rSliceA.map Prod.snd
  let (diagA, offA0) :=
    match Nat.beq a 0 with
    | true =>
      procDiagBlockRow0LoopJ sym c00Pos c00Neg useClip sig20B gam20B facetPairsB
        srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA 16 0
        (Vec16.replicate 0) offV.e0
    | false =>
      let aIdx := a - 1
      let qabDiag := (sym.qabSym.get aIdx).get aIdx
      let s4ColsDiag := buildS4BlockSym sym.s4Canon aIdx aIdx
      let blkFacetsDiag := filterBlockFacetsNat aIdx aIdx facetPairsB
      procDiagBlockAGe1LoopJ s4ColsDiag qabDiag useClip sig20B gam20B blkFacetsDiag
        srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA rSliceA 16 0
        (Vec16.replicate 0) (offV.get a)
  match procOuterLoopBNat sym k0Num32 useClip gam20B facetPairsB
          a srShift shift biasShift sP1 sP2 sP4 sP8 sh a16 sumA
          (a + 1) restA (nByRow.get a) offA0 offV with
  | none => none
  | some (offAFin, offV') =>
    match checkDiagDomVec16Nat diagA offAFin with | true => some offV' | false => none

def procOuterRowsNat
    (sym : SymBaseNat) (k0Num32 : Vec16I) (c00Pos c00Neg : Nat) (useClip : Bool)
    (sig20B gam20B : Vec16 (Vec16 Nat)) (facetPairsB : List (Vec16I × Vec16 (Vec16 Nat)))
    (nByRow : Vec17 (List (Nat × Nat))) (shift : Nat) :
    Nat → Nat → List (Vec16 PackedRCol) → Vec17 (Vec16 Nat) → Option (Vec17 (Vec16 Nat))
  | 0, _, _, offV => some offV
  | _ + 1, _, [], offV => some offV
  | rem + 1, a, grpA :: restA, offV =>
    match procOuterRowStepNat sym k0Num32 c00Pos c00Neg useClip sig20B gam20B facetPairsB nByRow shift a grpA restA offV with
    | none => none
    | some offV' =>
      procOuterRowsNat sym k0Num32 c00Pos c00Neg useClip sig20B gam20B facetPairsB nByRow shift
        rem (a + 1) (restA.map tailGroup) offV'

/-! ### 7. Top-Level Pure-`Nat` Orbit Certificate Checker -/

def checkOrbitCertNat (cert : OrbitCert) : Bool :=
  match checkK0InL5 cert.k0Num32 && Nat.ble (2 * cert.bRBits) 35 with
  | false => false
  | true =>
    let gamOpt : Option (Vec16 Vec16I) :=
      match cert.useClip with | true => matMulATA16Opt cert.aGamPacked | false => some zeroMat16I
    match buildSymBaseNat cert.k0Num32, matMulATA16Opt cert.aSigPacked, gamOpt,
          buildFacetPairs cert.facets, groupNBlocks cert.nBlocksPacked, packAllRCols cert.rColsChunks with
    | some sym, some sig20, some gam20, some facetPairs, some nByRow, some rAll =>
      match mat16IToBiasedOpt A_BIAS_NAT sig20, mat16IToBiasedOpt A_BIAS_NAT gam20,
            convertFacetsBiased facetPairs with
      | some sig20B, some gam20B, some facetPairsB =>
        let (c00Pos, c00Neg) :=
          match dot16 cert.k0Num32 cert.k0Num32 - 226 with
          | Int.ofNat k => (k, 0)
          | Int.negSucc k => (0, k + 1)
        let shift : Nat := Nat.pow 2 (35 - 2 * cert.bRBits)
        let zOff := Vec17.replicate (Vec16.replicate 0)
        (procOuterRowsNat sym cert.k0Num32 c00Pos c00Neg cert.useClip sig20B gam20B facetPairsB
          nByRow shift 17 0 rAll zOff).isSome
      | _, _, _ => false
    | _, _, _, _, _, _ => false

end BW16Half2
