# Theorem 4A — Phase B Independent Verification Report (`4A-Verify`)

**Verdict:** **PASS** — **0 P0 defects**, **0 P1 defects**, **3 P2 defense-in-depth hardening notes** (none affecting soundness of the frozen proof chain).  
**Integrity:** All **10 frozen producer artifacts** were verified byte-for-byte unmodified via SHA-256 before and after verification.  
**Resource Discipline:** Every stage ran strictly sequentially on 1 CPU core with peak RSS $\le 170.4\text{ MiB}$ and 0 swaps (`41.2 MiB` pure-$\mathbb{Q}$, `63.1 MiB` C `FE_UPWARD`, `170.4 MiB` 55-dps `mpmath.iv`).

**Phase-B Verification Artifacts:**
- AST audit + independent zero-float algebraic spot-check: [verify_phase_b_ast_and_algebra.py](scratch/thm_4a_32d_zador/verify_phase_b_ast_and_algebra.py), [verify_phase_b_ast_algebra_results.json](scratch/thm_4a_32d_zador/verify_phase_b_ast_algebra_results.json)
- Deliberate negative-control suite: [verify_phase_b_neg_controls.py](scratch/thm_4a_32d_zador/verify_phase_b_neg_controls.py), [verify_phase_b_neg_controls_results.json](scratch/thm_4a_32d_zador/verify_phase_b_neg_controls_results.json)
- Machine-readable Phase-B receipt: [verify_phase_b_receipt.json](scratch/thm_4a_32d_zador/verify_phase_b_receipt.json)

---

## 1. Strict AST & Trust-Boundary Audit — **PASS**

### 1.1 [verify_l5_algebraic_stdlib.py](scratch/thm_4a_32d_zador/verify_l5_algebraic_stdlib.py) (`python3 -S -B`)
- **Imports:** Strictly Python stdlib (`collections`, `fractions`, `itertools`, `json`, `math`, `pathlib`, `time`). Zero third-party imports (`numpy`, `scipy`, `mpmath`, `sympy`).
- **Zero-Float Purity:** `0` floating-point or complex literals, `0` `float(...)` calls, `0` non-integer `math.*` calls (only integer `math.comb`, `math.factorial`). Every `/` AST `BinOp` (`9` total) was explicitly inspected: `3` are `Path / str` joins and `6` are exact `Fraction / Fraction` divisions (`0` `int / int` float divisions).

### 1.2 [certify_l5_deg12_50dps.py](scratch/thm_4a_32d_zador/certify_l5_deg12_50dps.py) (`--verify-only`)
- **Zero-NumPy Gate:** `numpy` is NOT imported at top level; the sole `import numpy as np` and all `np` references live strictly inside the `if args.verify_only: ... else:` block (lines 853–896).
- **Interval Flow:** Every certified numerical bound flows strictly through `mpmath.iv` outward-rounded endpoints `lo_mpf` (`x.a._mpi_[0]`) and `hi_mpf` (`x.b._mpi_[1]`). The only `float(...)` calls reachable in `--verify-only` mode are diagnostic interval-width logs (lines 843, 932) and the untrusted convex-hull vertex selector (line 382), whose chord bounds are strictly verified in 55-dps `mpmath.iv` (lines 398–404).
- **Frozen Witness Grid Check:** In [frozen_witnesses_q.json](scratch/thm_4a_32d_zador/frozen_witnesses_q.json), both `ts_r_after_pack_q` and `ts_h_q` are strictly increasing, `ts_r_after_pack_q[0] > 6 * 2^{-43/16}` (verified over exact integers via `ts_r[0]^16 * 2^43 > 6^16`), every witness length matches exact rational harmonic inclusion `ts_h_q[j] <= ts_r_q[k-1]`, and the minimum positive gap `min{t_h - t_r > 0}` is `33/10000 = 0.0033 >> 1e-30`.

### 1.3 [prep_fe_upward_inputs.py](scratch/thm_4a_32d_zador/prep_fe_upward_inputs.py) $\to$ `fe_upward_inputs.bin` $\to$ [cert_l5_fe_upward.c](scratch/thm_4a_32d_zador/cert_l5_fe_upward.c) Trust Boundary
- **Exact-$\mathbb{Q}$ Polynomial Tables:** `build_exact_q_monomials` uses ZERO `numpy` and ZERO raw `float` arithmetic; every `dd_iv` enclosure is asserted over exact `Fraction` in `frac_to_dd_iv`.
- **Direct Binary Audit:** Parsing `fe_upward_inputs.bin` independently from scratch verified that:
  - All **`169/169`** `v0_gram_dd` intervals and all **`61,264/61,264`** `m0h`/`mhh` polynomial term intervals across all **14 shells** (`n2 = 24..128`) strictly enclose independently computed exact `Fraction` values derived from [frozen_branching_q.json](scratch/thm_4a_32d_zador/frozen_branching_q.json) using the closed-form Gegenbauer series.
  - `alg_deg12_plusA_branching_gold_q.json`, `alg_deg12_plusA_branching_ns_q.json`, and `frozen_branching_q.json` are identical over $\mathbb{Q}$ (differing only in `basis` display order of `A8, A10, A12`).
  - `ts_r` and `ts_h` in both binary configs (`compact_Gr71_Gh22`, `fine_Gr141_Gh30`) are strictly increasing, `ts_r[1] > t_pack`, and every witness obeys `ts_h[j] <= ts_r[k]`.
- **C Engine Trust & `dd_iv` Soundness:**
  - `cert_l5_fe_upward.c` overwrites `t_r[0]` with self-certified `6.0 * g_SCALE_L5_DD` (ignoring `ts_r[0]` from Python), enforces `ts_r` strict ordering (`exit 7`), harmonic ball support inclusion (`exit 9`), and non-truncation `d_max_shell.lo > 2 * R_cov_hi` (`exit 6`).
  - Both hardcoded `R_cov_int2_ub` binary64 literals (`27.276238698707` and `27.101396044467`) were proved over exact binary64 rationals to strictly exceed the proved pure-$\mathbb{Q}$ upper bounds (`272762386987063/10^13` and `135506980222331/(5*10^12)`).
  - Mathematical audit of `quick_two_sum_up` (Sterbenz across all 4 sign cases under `FE_UPWARD`), `two_prod_up` (`fma`), `dd_add_up`, `dd_mul_up`, `dd_div_pos_up`, AM-GM `dd_sqrt_up/dn`, and `build_J_cap_table_dd` (including negative and zero-straddling caps) confirmed every inequality holds unconditionally.

---

## 2. Independent From-Scratch Zero-Float Algebraic Spot-Check — **PASS**

Executed in `1,199 ms` under `python3 -S -B` with zero code imported from producer scripts:
- **Explicit Lattice Shells:** Reconstructed $\mathbb{F}_{32} = \mathbb{F}_2[x]/(x^5 + x^2 + 1)$, $C_{\mathrm{gold}}^\perp$, $C_{\mathrm{ns}}^\perp$, $E$ (`64`), $A$ (`1,984`, with $4A \subset R_{32}$), $B$ (`2,048` $\subset R_{32}$), and all **`31,744`** explicit 32D integer vectors of $R_{24}(L_5)$ and **`31,744`** of $R_{24}(L_5^{(x^5)})$. Verified on every single vector: `in_L(v) == True`, `||v||^2 == 24`, and $Q_6(v) = -64$.
- **Exact $R_{24}$ Shell Means (All 13 Harmonics):** Computed directly from explicit primal vectors using an independent closed-form Gegenbauer formula (no recurrence, no MacWilliams transform) — **100% exact `Fraction` match** against [frozen_branching_q.json](scratch/thm_4a_32d_zador/frozen_branching_q.json) across all 13 harmonics (including `U4 = 1024/11`, `U6 = -4864/231`, `Z6 = 77824/64449`, `Z8 = 195328/98901`, `D8 = 26432/10989`, `A8 = 655232/340659`, `Z12 = 72597174272/36099665199`, `D12 = 976384/4792203`, `A12 = 32781184/148558293`) and exact Gold $=$ NS equality.
- **Brunn–Minkowski Beta-Chord Identity:** Verified both symbolically across all 33 monomials $g_a^j g_b^{32-j}$ via exact Beta integrals and on 5 concrete rational test tuples via direct binomial expansion.
- **Covering-Radius Inequalities ($w \in \{0, 1, 2, 3, 4\}$):** Verified exact multivariate polynomial non-negativity for Lemma 2.1 ($w=3$) and Lemma 2.2 ($w=4$), independently enumerated all `2,048` syndromes and all `201,376` weight-5 masks for both codes, reproduced $\alpha_{\mathrm{gold}} = 15/64$ and $\alpha_{\mathrm{ns}} = 9/37$, and matched the exact pure-$\mathbb{Q}$ minimax slacks in [verify_l5_algebraic_receipt.json](scratch/thm_4a_32d_zador/verify_l5_algebraic_receipt.json) bit-for-bit.

---

## 3. Live Independent Replays & Cross-Engine Consistency — **PASS**

| Replay | Engine / Mode | Wall Time | Peak RSS | Result |
|---|---|---:|---:|---|
| **Replay 1** | `python3 -S -B verify_l5_algebraic_stdlib.py` (isolated dir) | `128.08 s` | `41.2 MiB` | **PASS** — 100% SHA-256 match on `frozen_branching_q.json` (`faf67794...`) & exact match on all non-timing receipt fields |
| **Replay 2** | Clean `clang -O3 -Wall -Wextra -Werror -frounding-math -fno-fast-math -ffp-contract=off` (`0` warnings) + run | `13.76 s` | `63.1 MiB` | **PASS** — FPCR self-test PASS, `0/281,961` containment mismatches, exact match on all non-timing/RSS fields of `receipt_l5_fe_upward.json` (`G(L_5) <= 0.066426148631`, `G(L_5^(x^5)) <= 0.066426140442`) |
| **Replay 3** | `python3 -B certify_l5_deg12_50dps.py --verify-only` under hard runtime `BlockNumpy` `sys.meta_path` guard | `313.16 s` | `170.4 MiB` | **PASS** — `numpy` NEVER imported (`"numpy" not in sys.modules`), bit-for-bit match to `receipt_l5_deg12_50dps.json` (`G(L_5) <= 0.066433037221854603638`, `G(L_5^(x^5)) <= 0.066433027252683125752`, max Rayleigh width `2.23e-45`) |

**Cross-Engine Consistency Verified:**
- Monotone refinement for $L_5$:
  `0.066458980612` (`C 105b dim=335`) `>` `0.066457778949` (`C 105b dim=357`) `>` `0.066433037222` (`55-dps dim=391`) `>` `0.066427364008` (`C 105b dim=501`) `>` `0.066426150527` (`C 53b dim=531`) `>` `0.066426148631` (`C 105b dim=531`) `>` `~0.065315` (`MC`).
- Same strict ordering for $L_5^{(x^5)}$ (`0.066458971 > 0.066433027 > 0.066426140 > 0.065315`) and pure-`W2` (`0.066533166 > 0.066501747 > 0.066487704 > 0.066426149`).
- Across all 7 fine harmonic-ladder rungs, 105-bit bounds strictly decrease with degree and 53-bit `f64_iv` encloses 105-bit `dd_iv` (`0/281,961` mismatches, `0` non-positive Rayleigh denominators).

---

## 4. Deliberate Negative Controls — **ALL 4 PASS**

| ID | Sabotage Applied | Observed Outcome | Status |
|---|---|---|---|
| **NC-1** | Sign-flip & `2x` scale on `Gamma_q["U4_U4"]["24"]["0"]` | Exact-$\mathbb{Q}$ Parseval & PSD check **CAUGHT** sign-flip (`1` Parseval + `13` PSD fails) and `2x` scale (`1` Parseval fail). Downstream C/mp50 do not re-check Parseval on load (C emitted spurious `0.066258` on hand-corrupted binary $\to$ logged as **P2-1**). | **PASS** |
| **NC-2** | Claim $R_{\mathrm{cov,int}}^2 = 27.0$ for $L_5$ and $L_5^{(x^5)}$, and $26.0$ for $L_5$ | **REJECTED** cleanly (`rc=1`): `7047/256 > 27` ($L_5$), `20133/740 > 27` ($L_5^{(x^5)}$), and `(32-26)^2 <= 32` assertion failure ($26.0$). | **PASS** |
| **NC-3** | Sabotage `set_round_up()` (and separately `set_round_dn()`) to `FE_TONEAREST` in C copy | **IMMEDIATELY ABORTED** (`rc=1`, `FATAL: Hardware FPCR directed-rounding self-test FAILED!`, no receipt written). | **PASS** |
| **NC-4a** | Truncated shell table (`max_n2 = 96 < 4*R_cov_int^2`) | **HARD ABORT** in both `mp50` (`rc=1`, `Shell table truncated before 2*R_cov!`) and C (`rc=5` on `n_sh=10`; `rc=6`, `shell truncation check failed` on `last n2=96`). | **PASS** |
| **NC-4b** | Out-of-order radial grid `ts_r` (swapped entries) | **HARD ABORT** in C (`rc=7`, `ts_r not strictly increasing at k=6`) and `mp50` (`rc=1`, line 422 `assert dr.a >= 0`). | **PASS** |
| **NC-4c** | Invalid witness (`nh_cur` exceeds `B(0, r_k)` in C; wrong length in `mp50`) | **HARD ABORT** in C (`rc=9`, `harmonic ball exceeds B(0, r_k)!`) and `mp50` (`rc=1`, line 912 `assert len(w_q) == len(idxs)`). | **PASS** |
| **NC-4d** | Corrupted negative diagonal `v0_gram["U4_U4"] = -1e6` (non-PSD `M_global`) | `mp50`: **HARD ABORT** (`rc=1`, `Non-positive Rayleigh at k=9, den=-9.06e6`). C: flagged `14/16` harmonic rows with `ray_den_nonpos_count > 0` (60/130 radii) and safely degraded `F_w2` to `0.0` (conservative `G_ub = 0.067508`). | **PASS** |

---

## 5. Defect Summary & P2 Hardening Recommendations

- **P0 (Soundness / Proof Failure):** **NONE.**
- **P1 (Reproducibility / Trust-Boundary Violation):** **NONE.**
- **P2 (Optional Defense-in-Depth Hardening for Future Revisions):**
  1. **P2-1 (Tamper-Evident Downstream Load):** Have `certify_l5_deg12_50dps.py --verify-only` re-verify exact-$\mathbb{Q}$ Parseval/PSD on `frozen_branching_q.json` at load time (and pin SHA-256 of `fe_upward_inputs.bin` / `frozen_branching_q.json`) so standalone execution on hand-edited inputs fails fast.
  2. **P2-2 (Strict Input & Invariant Assertions):** In `certify_l5_deg12_50dps.py` line 905, replace `rh.b <= rs_r_iv[k].a + mp.mpf("1e-30")` with exact rational `ts_h_q[j] <= ts_r_q[k-1]`; assert `ts_h` is strictly increasing on load in both `certify_l5_deg12_50dps.py` and `cert_l5_fe_upward.c`; and assert `lo(rq_iv) <= 1` rather than clamping `min(1, lo(rq_iv))`.
  3. **P2-3 (Directed-Upward Text Formatting):** Format final receipt decimal strings with explicit upward rounding (currently benign by `> 10^8` ULPs relative to every headline claim in `PROOF_THEOREM_4A.md` and `comp_fe_upward_report.md`).
