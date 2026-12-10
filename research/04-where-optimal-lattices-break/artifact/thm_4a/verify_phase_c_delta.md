# Theorem 4A — Phase-C Delta Verification Report (`4A-Verify`)

**Verdict:** **PASS** — **0 P0**, **0 P1**, **0 P2 remaining** (all Phase-B P1/P2 findings closed and independently verified).  
**Resource Discipline:** Strictly sequential, 1 CPU core, peak RSS `63.1 MiB` (`16s` total delta suite). All producer artifacts verified unmodified via SHA-256.  
**Supporting Artifacts:** [verify_phase_c_delta.py](scratch/thm_4a_32d_zador/verify_phase_c_delta.py), [verify_phase_c_delta_results.json](scratch/thm_4a_32d_zador/verify_phase_c_delta_results.json).

---

## 1. Stage-0 Bit-for-Bit Integrity — **PASS**

All four Stage-0 artifacts remain byte-for-byte unchanged from Phase B:
- `verify_l5_algebraic_stdlib.py`: `bce14cc49037a69cce87754f52f69b6193ff44d93ccc15cd78786e196a774ec4`
- `frozen_branching_q.json`: `faf67794b1e9a6aa2720b6dcb4ea5e49fc09e7b4496b240db844d8b279165c47`
- `verify_l5_algebraic_receipt.json`: `9e4f271342ed4ab6d29b4d28abc28e8dddddb7426fdf1f0945bfa04cd2f2c895`
- `frozen_witnesses_q.json`: `ae575bd81a9ad14e07b81af286c23e2193478d8482bd593ab9da83c8f1ac93de`

---

## 2. Updated AST & `fe_upward_inputs.bin` Trust-Boundary Audit — **PASS**

- **[certify_l5_deg12_50dps.py](scratch/thm_4a_32d_zador/certify_l5_deg12_50dps.py):**
  - Zero top-level `numpy` import; sole `import numpy` and all `np` references strictly inside the non-`--verify-only` `else:` block.
  - Zero `+ mp.mpf("1e-30")` harmonic slack; harmonic inclusion now uses exact rational `nh_cur = sum(1 for th in ts_h_q if th <= ts_r_q[k - 1])` with explicit assertions.
  - Explicit strict monotonicity assertions on `ts_r_q` and `ts_h_q`, exact integer `(ts_r_q[0] ** 16) * (1 << 43) > (6 ** 16)`, load-time `verify_branching_parseval_and_psd_q(br)`, and `assert rq_lo <= mp.mpf(1)` (no silent clamping).
  - Zero `mp.nstr`; all serialized UBs/LBs use exact integer-arithmetic `_fmt_directed_dec_q` with `assert Fraction(s) >= q` (UB) / `assert Fraction(s) <= q` (LB) and `< 1 ulp` tightness.
- **[prep_fe_upward_inputs.py](scratch/thm_4a_32d_zador/prep_fe_upward_inputs.py) & `fe_upward_inputs.bin` (`18d5a65a...`):**
  - 100% self-contained (`collections, fractions, json, math, numpy, pathlib, struct, time`): zero `alg_*` imports, zero `sys.path` mutations, zero external (`ART_DIR`/`/research/`) reads; reads strictly from `frozen_branching_q.json` and `verify_l5_algebraic_receipt.json` and re-verifies exact-$\mathbb{Q}$ Parseval/block-SPD/j-PSD at load time.
  - `build_exact_q_monomials` uses zero `numpy` and zero raw `float`.
  - Independent binary parse verified **`169/169`** `v0_gram_dd` and **`61,264/61,264`** shell `m0h`/`mhh` `dd_iv` terms across all 14 shells strictly enclose independently derived exact `Fraction` values, plus strict `ts_r`/`ts_h` ordering and harmonic ball inclusion.

---

## 3. Clean Rebuild & Replay of Updated [cert_l5_fe_upward.c](scratch/thm_4a_32d_zador/cert_l5_fe_upward.c) — **PASS**

- **Build:** `clang -O3 -Wall -Wextra -Werror -frounding-math -fno-fast-math -ffp-contract=off` $\to$ **0 warnings, 0 errors**.
- **Execution:** `13.755 s`, `63.05 MiB` peak RSS (`66,142,208` bytes), 1 CPU core.
- **Self-Tests:** `FPCR(scalar+FMA+NEON)=PASS`, `Machin_pi=PASS`, `SCALE_L5^16=PASS`, `Parseval/SPD=PASS`, `DirFmt=PASS`.
- **Parity & Strict Subset Containment:**
  - `dd_subset_f64_mismatches = 0 / 281,961` and `dd_intersect_f64_mismatches = 0 / 281,961` across all 16 rows (`0` non-positive Rayleigh denominators).
  - Exact serialized decimal-string match to [receipt_l5_fe_upward.json](scratch/thm_4a_32d_zador/receipt_l5_fe_upward.json) on every non-timing/RSS field, including `compact_ALL13` `F_end_lo = 0.999975807246`, `fine_ALL13` 105-bit `G_L5_chord_ub = 0.066426148630656`, and `G_X5_chord_ub = 0.066426140441744`.

---

## 4. Fast Targeted Negative Controls — **ALL PASS**

| Control | Sabotage / Check | Observed Outcome | Status |
|---|---|---|---|
| **NC-1b (i)** | Sign-flip `Gamma_q["U4_U4"]["24"]["0"]` in copied `frozen_branching_q.json` (`certify_l5_deg12_50dps.py --verify-only` under `BlockNumpy`) | Rejected AT LOAD TIME in `0.080 s` (`rc=1`, `AssertionError: R_24 single-orbit equality FAIL for U4`) | **PASS** |
| **NC-1b (ii)** | Sign-flip `Gamma_q["U4_U4"]["32"]["0"]` (`--verify-only` under `BlockNumpy`) | Rejected AT LOAD TIME in `0.085 s` (`rc=1`, `AssertionError: shell_mean CS FAIL for U4 n2=32`) | **PASS** |
| **NC-1b (iii)** | Negate `v0_gram_q["U4_U4"]` (`--verify-only` under `BlockNumpy`) | Rejected AT LOAD TIME in `0.074 s` (`rc=1`, `AssertionError: Exact-Q v0_gram block SPD failed at pivot 0`) | **PASS** |
| **NC-1c (i)** | Sign-flip single `mhh` term (`U4_U4`, `n2=24`) in copied `fe_upward_inputs.bin` (`cert_l5_fe_upward`) | Rejected AT LOAD TIME in `0.008 s` (`rc=12`, `FATAL: S31 Parseval check failed at n2=24 pair=(0,0)`) | **PASS** |
| **NC-1c (ii)** | Negate `v0_gram_dd[0][0]` in copied `fe_upward_inputs.bin` (`cert_l5_fe_upward`) | Rejected AT LOAD TIME in `0.008 s` (`rc=12`, `FATAL: v0_gram_dd[0][0] not strictly positive!`) | **PASS** |
| **NC-1c (iii)** | Swap `ts_h[0]` and `ts_h[1]` in copied `fe_upward_inputs.bin` (`cert_l5_fe_upward`) | Rejected AT LOAD TIME in `0.008 s` (`rc=7`, `FATAL: ts_h not strictly increasing on load at j=1`) | **PASS** |
| **NC-5** | Exact `Fraction` directed-rounding check on ALL printed UBs/LBs in BOTH receipts | **0 slips:** in `receipt_l5_deg12_50dps.json`, every 20-sig-fig UB strictly $\ge$ 44-dps UB (`< 1e-21` gap) and every barrier LB/UB + `R_cov_unit_sq` verified against independent 65-dps `mpmath.iv`; in `receipt_l5_fe_upward.json`, all `128/128` UBs $\ge$ round-to-nearest (`59` bumped UP) and all `16/16` LBs $\le$ round-to-nearest (`10` bumped DOWN, e.g. `compact_ALL13` `F_end_lo` `0.999975807247 -> 0.999975807246`), with 53-bit strictly enclosing 105-bit over exact `Fraction` on all 7 ladder rungs | **PASS** |
