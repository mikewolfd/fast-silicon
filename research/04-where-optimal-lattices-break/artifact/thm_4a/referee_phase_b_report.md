# Phase-B Adversarial Blind Referee Report — Theorem 4A (`4A-Ref`)

**Verdict:** **`REVISE_P1`**  
**Fatal / Soundness Bugs (P0):** **`0`** (every core mathematical theorem and both certified NSM upper-bound engines — Engine 1 `0.06643304` and Engine 2 `0.06642615` — survived hostile mathematical, assembly-level, exact-`Fraction`, brute-force $R_{24}/R_{32}$, and cross-engine verification with **zero soundness failures**).  
**Major Rigor / Integration Gaps (P1):** **`5`** (directed-rounding error on one Theorem 4A.3 lower bound + round-to-nearest JSON receipt formatting; Engine 2 omitted from `PROOF_THEOREM_4A.md`; heuristic/unfrozen items placed inside Theorem 4A.3 Part A; unfrozen dependency leakage in `prep_fe_upward_inputs.py`; ad-hoc `+1e-30` support-inclusion tolerance in `certify_l5_deg12_50dps.py`).  
**Minor Polish (P2):** **`4`**.

---

## 1. Executive Audit Summary (Independent Verification Matrix)

All checks were conducted blind from the Frozen Specification and frozen on-disk artifacts using standalone referee probes (`ref_probe_1_algebra.py`, `ref_probe_2_c_audit.c`, `ref_probe_2_verify.py`, `ref_probe_3_end_to_end.py`) on 1 CPU core (`< 150 MiB` RAM):

| Audit Target | Independent Referee Test | Outcome |
|---|---|---|
| `verify_l5_algebraic_stdlib.py` zero-float claim | Full Python AST walk (`float`/`complex` literals, `float()`/`sqrt`, third-party imports, all 9 `/` ops) | **PASS** (`0` floats, `0` third-party imports, all `/` strictly `Fraction` or `Path`) |
| **Theorem 4A.1** (Covering radius $R_{\mathrm{cov,int}}^2$) | Independent GF(32) code build, exhaustive 2,048-syndrome & $w_5^{(\mathrm{ov}\le 1)}$ ratio recomputation (`15/64`, `9/37`), plus **6,212** adversarial/corner $X \in \mathbb{R}^{32}$ trials with explicit lattice-membership & Step-2 bound checks | **PASS** (`0` counterexamples; max observed `19.998 <= 27.1014`) |
| **Theorem 4A.2** MacWilliams engine (Terms 1–4, incl. $p=1$ odd shell!) | Independent C brute-force enumeration of ALL **31,744** $R_{24}$ vectors and ALL **2,432,448** $R_{32}$ vectors (`1,984` type-A + `1,349,120` wt-8 even + `1,081,344` $p=1$ odd) for both $L_5$ and $L_5^{(x^5)}$ | **PASS** (exact `Fraction` match: 13/13 $R_{24}$ `shell_means_q`, 18/18 E/A/B $R_{24}$+$R_{32}$ `shell_means_q`, ALL $j=0\dots 8$ of $\Gamma_j(32)$ for `(U4,D8),(U6,D8),(U8,D8)`; `GOLD === NS` bit-for-bit) |
| **Theorem 4A.2** $S^{30}$ rotational contraction & 32D 2-ball overlap | Direct 2D Gauss-Legendre + 32-pt trapezoidal $S^{30}$ quadrature (`(4,4)..(8,12)`) + unequal-radii 2D cylindrical quadrature on `0-h`, `h1-h2`, and swapped `(b,a)` [`val_ba`] | **PASS** (`rel_err <= 2.8e-34` on $S^{30}$; `rel_err <= 2.7e-45` on full 32D 2-ball overlaps) |
| **Engine 2** C `FE_UPWARD` `dd_iv` soundness & compiler codegen | Apple Clang 21 arm64 `-S` disassembly inspection (`-O3 -frounding-math -fno-fast-math -ffp-contract=off`) + **20,000** adversarial `dd_t` edge cases $\times$ 5 ops = **100,000** exact Python `Fraction` inequalities | **PASS** (`0 / 100,000` soundness violations; Clang emits strict non-contracted `fadd`/`fsub`/`fmul`/`fnmsub`/`fneg`, zero constant-folding) |
| **Engine 2** input integrity, rebuild & **Engine 1 vs Engine 2** parity | Verified all **61,264** polynomial terms + **169** `v0_gram` entries in `fe_upward_inputs.bin` against exact $\mathbb{Q}$ from `frozen_branching_q.json`; fresh C recompile+replay (`14.24s`, `63.1 MiB`, 0 warnings); 1-to-1 55-dps `mpmath.iv` vs 105-bit C `FE_UPWARD` on `compact_ALL13` (`dim=357`) | **PASS** (`0` diffs on rebuild; `3.13e-16` cross-engine agreement on full `G_W2_only_L5_chord_ub`) |
| **Theorem 4A.3** Core barriers | Algebraic proof audit ($p=0$ restriction, $\mathbf{1}_B \in \mathrm{proj}_B C^\perp$, mod-8 index-2 surjectivity, exact-sequence det, conditional uniformity), 400 random 16+16 splits, 60-dps independent check of all constants | **PARTIAL (`P1-1`, `P1-3`)** — algebra sound, but `0.074270930495` rounded UP a LB & Part A mixes heuristic/unfrozen items |

---

## 2. Detailed Findings (Severity-Sorted)

### P0 — Fatal / Soundness Bugs
*None found (`0`).*

Specifically, the highest-risk potential P0 failure mode — `TwoSum` / `TwoProd` error-free transforms called while `FE_UPWARD` is active in `cert_l5_fe_upward.c` — was audited line-by-line, at the arm64 assembly level, and against 100,000 exact `Fraction` checks. The implementation does **not** use Knuth's 6-op `TwoSum` (which breaks under `FE_UPWARD`); instead it uses magnitude-ordered `quick_two_sum_up` (`|a| >= |b|`, where Sterbenz's Lemma makes `t = s - a` exact in all four sign quadrants under `FE_UPWARD`, guaranteeing `s + e >= a + b` in $\mathbb{R}$) together with single-rounding IEEE-754 `fma` (`fnmsub`) in `two_prod_up` (`p + e >= a * b`), yielding a sound monotone upper-bound inequality chain for `dd_add_up`, `dd_mul_up`, `dd_div_pos_up`, `dd_sqrt_up`, and `dd_min_dn`.

---

### P1 — Major Rigor, Integration, and Scope-Boundary Gaps

#### **[P1-1] Lower Bound Rounded UP in Theorem 4A.3(2b) + Round-to-Nearest Receipt Serialization in Both Engines**
- **Evidence:**
  1. `PROOF_THEOREM_4A.md:172` states:
     $$G_{\mathrm{seq}}(A, B) \ge \cosh\!\left(\frac{11\ln 2}{16}\right) G(B_{16}) \ge \mathbf{0.074270930495}.$$
     Independent 60-dps evaluation (matching `receipt_l5_deg12_50dps.json:75`) gives `0.07427093049494760649676...`, which is **strictly less** than `0.074270930495` (`diff = -5.24e-14`). Rounding a proved lower bound upward makes the printed inequality literally false.
  2. `cert_l5_fe_upward.c:2300` executes `set_round_near()` **before** serializing `receipt_l5_fe_upward.json` (`cert_l5_fe_upward.c:2343-2355`). Because `%.12f` / `%.15f` then rounds to nearest, lower bounds can round up and upper bounds can round down at the last printed digit. Probe 3 directly caught this on `compact_ALL13` (`receipt_l5_fe_upward.json:14`): exact 55-dps `F_end = 0.999975807246816414`, whereas the receipt prints `"F_end_lo": 0.999975807247` (strictly **above** the true value). While the 12-digit headline numbers in `comp_fe_upward_report.md:10` (`0.066426148631`, `0.066426140442`) safely round up from the 15-digit receipt values, the receipt's own 15-digit `*_ub` fields are not outward-rounded.
  3. `certify_l5_deg12_50dps.py:1001-1004` uses `mp.nstr(..., 20)` (round-to-nearest) for `"G_ub_50dps"` and `"R_cov_unit_sq_ub_50dps"`, and lines `1020-1025` re-parse that nearest-rounded string for the `< 0.066450` assertion instead of asserting directly on `G_ub_hi`. Furthermore, `PROOF_THEOREM_4A.md:9` claims *"certifying $\ge 50$ digits with max interval width $2.23 \times 10^{-45}$"* (and `receipt_l5_deg12_50dps.json:44-59` uses `*_50dps` keys), whereas width `2.23e-45` certifies **44–45 digits** (not $\ge 50$) and only 20 nearest-rounded digits are emitted.
- **Required Fix:**
  - Fix `PROOF_THEOREM_4A.md:172` to `0.074270930494`.
  - Use explicit directed decimal formatting (ceiling for UBs, floor for LBs — e.g. keep `FE_UPWARD` active for UB `fprintf` and `FE_DOWNWARD` for LB `fprintf` in `cert_l5_fe_upward.c`, and exact upward/downward decimal rounding in `certify_l5_deg12_50dps.py`), and assert directly on `G_ub_hi` rather than the formatted string.
  - Correct `PROOF_THEOREM_4A.md:9` to state `55-dps internal / >= 44 certified digits` (or increase `IV_DPS` to `65` if $\ge 50$ certified digits is required) and emit full certified precision.

#### **[P1-2] `PROOF_THEOREM_4A.md` Completely Omits Frozen Engine 2 (`cert_l5_fe_upward.c`, `0.06642615`)**
- **Evidence:**
  - `PROOF_THEOREM_4A.md:4-7`, `PROOF_THEOREM_4A.md:117-127`, and `PROOF_THEOREM_4A.md:193-210` only present Engine 1 (`certify_l5_deg12_50dps.py`, 12 harmonics omitting `U8`, `G_r=79, G_h=26, dim=391`, `G(L_5) <= 0.066433037222`, `G(L_5^(x^5)) <= 0.066433027253`) and contain **zero mention** of the frozen independent hardware C `FE_UPWARD` certifier (`cert_l5_fe_upward.c`, `prep_fe_upward_inputs.py`, `receipt_l5_fe_upward.json`, `comp_fe_upward_report.md`), which certifies the tighter all-13-harmonic record `G(L_5) <= 0.066426148631` / `G(L_5^(x^5)) <= 0.066426140442` (`fine_Gr141_Gh30`, `dim=531`) plus pure 53-bit IEEE-754 `double` `FE_UPWARD` (`0.066426150527` / `0.066426142337`).
  - Conversely, `PROOF_THEOREM_4A.md:138` and `PROOF_THEOREM_4A.md:183` cite non-frozen scripts (`alg_eval_deg12_plusA.py`, `alg_decoders_trellis.py`).
- **Required Fix:** Integrate Engine 2 (`prep_fe_upward_inputs.py` + `cert_l5_fe_upward.c` + `receipt_l5_fe_upward.json`) into the header, Theorem 4A.2 statement/proof, and Section 5 reproducibility commands of `PROOF_THEOREM_4A.md`, explicitly distinguishing the two grids/engines and noting their `3.13e-16` cross-engine parity.

#### **[P1-3] Heuristic, Proxy, and Unfrozen Claims Embedded Inside Theorem 4A.3 Part A ("Unconditional Zero-MC Proved Barriers")**
- **Evidence:** Section 4 Part A (`PROOF_THEOREM_4A.md:157-184`) is titled *"Unconditional Zero-MC Proved Barriers (Pure $\mathbb{Z}/\mathbb{Q}$ & 50-dps `mpmath.iv`)"* and states **Theorem 4A.3 (Unconditional Structural Barriers)**, yet includes three non-theorem / unfrozen items directly inside the theorem:
  1. `PROOF_THEOREM_4A.md:181` (Item 3(b)): *"Exact binomial sub-Poissonian matching to $L_5$'s true pair-overlap ratio confirms $d=3$ still gives $0.065532 > G_{\mathrm{Zador}}(32)$, placing the isotropic moment threshold at $d \ge 4$, i.e., 8-ball overlaps."* This is a proxy model (not a proved lower bound on $L_5$'s true $d=3$ moment bound) and is not produced by any frozen certifier.
  2. `PROOF_THEOREM_4A.md:182` (Item 3(c), *"Second-Moment Harmonic Degree Barrier"*): Extrapolating geometric decay of marginal `W2` drops (`~0.5x` per `+2` degrees) to *"placing the full second-moment `W2` asymptote around $\sim 0.06635$–$0.06640$"* is an **empirical/heuristic extrapolation**, NOT an unconditional proved barrier. Moreover, its cited drops (`deg 10: -0.000133`, `deg 12: -0.000064`) do **not** match the frozen C `FE_UPWARD` degree ladder in `receipt_l5_fe_upward.json:15-21` (`G_W2_only_L5_chord_ub` drops are `deg 4: -0.0003572`, `deg 6: -0.0005696`, `deg 8: -0.0002499`, **`deg 10: -0.0001434`**, **`deg 12: -0.0000727`**), and the Funk–Hecke variance percentages (`67.9%–83.2%`) are not produced by any frozen artifact.
  3. `PROOF_THEOREM_4A.md:183` (Item 3(d)): Cites `alg_decoders_trellis.py` (`G = 0.0767367` / `0.0773067`), which is outside the frozen verification pipeline.
- **Required Fix:** Move all heuristic/proxy items (binomial sub-Poissonian proxy, Funk–Hecke variance decomposition, geometric `W2` asymptote extrapolation) strictly out of Theorem 4A.3 Part A into a clearly segregated *"Analytic Proxy & Diagnostic Evidence"* subsection; reconcile the degree-ladder drops with `receipt_l5_fe_upward.json`; and either integrate Item 3(d) into `verify_l5_algebraic_stdlib.py` or move it out of the frozen theorem statement.

#### **[P1-4] Unfrozen Dependency Leakage in `prep_fe_upward_inputs.py`**
- **Evidence:**
  - `prep_fe_upward_inputs.py:34-36` imports three non-frozen scripts (`alg_exact_zonal_branching`, `alg_eval_deg12_global_gram`, `alg_route4a2_audit`).
  - `prep_fe_upward_inputs.py:91` reads external `ART_DIR / "exact_theta_series.json"`.
  - `prep_fe_upward_inputs.py:271-272` loads non-frozen `alg_deg12_plusA_branching_{gold,ns}_q.json` instead of `frozen_branching_q.json` (the output of `verify_l5_algebraic_stdlib.py`).
  - Probe 1 independently verified that `alg_deg12_plusA_branching_{gold,ns}_q.json` matches `frozen_branching_q.json` identically over exact `Fraction` (differing only in the ordering of `A8, A10, A12` in `basis`), and that all `61,264` polynomial terms + `169` `v0_gram` entries in `fe_upward_inputs.bin` strictly enclose exact $\mathbb{Q}$ from `frozen_branching_q.json`. Thus the frozen binary is mathematically sound, but the build script breaks self-contained frozen provenance.
- **Required Fix:** Update `prep_fe_upward_inputs.py` to read strictly from `frozen_branching_q.json` (verifying `isospectral_L5_and_L5_x5_deg12 == True` and reading `theta_int_norm2_8k` from it) and inline the pure-$\mathbb{Q}$ `gegenbauer_coeffs_q` / `solid_gegenbauer_poly_q` helpers so it has zero imports from non-frozen `alg_*` scripts.

#### **[P1-5] Ad-Hoc `+ 1e-30` Slack in Harmonic Support Containment Check (`certify_l5_deg12_50dps.py:866, 905`)**
- **Evidence:** `certify_l5_deg12_50dps.py:866` and `certify_l5_deg12_50dps.py:905` compute the number of active harmonic balls inside $B(0, r_k)$ via:
  ```python
  nh_cur = sum(1 for rh in rs_h_iv if rh.b <= rs_r_iv[k].a + mp.mpf("1e-30"))
  ```
  Adding a `+1e-30` slack to an interval containment test is formally unsound in general: any grid with $0 < r_h - r_k < 10^{-30}$ would include a harmonic ball outside $B(0, r_k)$, invalidating Cauchy–Schwarz. Probe 1 verified that on `frozen_witnesses_q.json`, exact rational containment `ts_h_q[j] <= ts_r_q[k - 1]` holds for every witness (`bad_support = []`), so the frozen receipt is unaffected.
- **Required Fix:** Replace lines 866 and 905 with the exact rational test `nh_cur = sum(1 for th in ts_h_q if th <= ts_r_q[k - 1])` (matching `cert_l5_fe_upward.c:1839`, which checks `t_h[j].hi <= t_r[k].lo` with zero slack).

---

### P2 — Minor Polish & Precision Notes

1. **[P2-1] Imprecise convexity/strictness phrasing in Theorem 4A.3(3a) (`PROOF_THEOREM_4A.md:178`):** The Rayleigh functional $K \mapsto (\int K)^2 / \mathbb{E}[S_K^2]$ is homogeneous of degree 0 and therefore not concave on all $K$; it is **quasi-concave** on $\{\int K = c > 0\}$ (equivalently $\mathbb{E}[S_K^2]$ is convex in $K$ while $\int K$ is linear and $\mathrm{Aut}(L)$-invariant). Also replace *"strictly dominated"* with *"dominated ($\ge$)"* (equality holds when $K$ is already $\mathrm{Aut}(L)$-invariant).
2. **[P2-2] "Containment" vs "Intersection" in `comp_fe_upward_report.md:19,32` & `cert_l5_fe_upward.c:2068-2075`:** Line 2074 (`M[idx].lo > dd_hi || M[idx].hi < dd_lo`) checks **non-empty interval intersection**, not strict subset containment (`dd_iv ⊆ f64_iv`). Rename to *"interval intersection consistency"* (or check strict subset containment if intended).
3. **[P2-3] Defensive guards in `cert_l5_fe_upward.c:1104, 1114, 1675, 2126-2132`:**
   - `run_config_f64_iv` (`lines 2126-2132`) omits the `t_h[j].hi > t_r[k].lo` witness-support check present in `run_config_dd_iv:1838-1842` (safe only because `run_config_dd_iv` runs first on the same config). Duplicate the guard in `run_config_f64_iv`.
   - The fast-zero skip `lo.hi == 0.0 && hi.hi == 0.0` (`lines 1104, 1114, 1675`) relies on IEEE-754 gradual underflow guaranteeing `two_sum_up` never returns `(0.0, nonzero)`; checking all four limbs (`lo.lo == 0.0 && hi.lo == 0.0`) removes the implicit invariant.
4. **[P2-4] Minor comment/label inaccuracies:**
   - `cert_l5_fe_upward.c:1886` comment states `27.1013960444661 <= 27.101396044467`, whereas the proved rational (`verify_l5_algebraic_stdlib.py:1831`) is `135506980222331 / (5 * 10^12) = 27.1013960444662` (the actual C literal `27.101396044467` still strictly exceeds `27.1013960444662` by `+7.98e-13`).
   - `PROOF_THEOREM_4A.md:123` writes *"to the true NSM $\approx 0.065315$"* — reword to *"Paper #4's MC estimate $\approx 0.065315$"* to keep empirical estimates cleanly distinguished from proved values.
   - `PROOF_THEOREM_4A.md:132` describes 5 coordinate blocks `(A_m, B_m, C_m^+, C_m^-, D_m)` under the heading *"Collapsed 4-Block MacWilliams Branching"* (clarify: 4 support blocks + complement $D_m$).

---

## 3. Standalone Referee Probes Retained in `scratch/thm_4a_32d_zador/`

- `ref_probe_1_algebra.py` — AST zero-float audit, independent GF(32) & Theorem 4A.1 syndrome/w5/adversarial search (6,212 trials), direct $R_{24}$ exact-`Fraction` check, `fe_upward_inputs.bin` exact-$\mathbb{Q}$ enclosure audit, `frozen_witnesses_q.json` support check, random 16+16 split HNF rank audit, and 60-dps barrier rounding audit.
- `ref_probe_2_c_audit.c` & `ref_probe_2_verify.py` — 20,000-case (100,000-inequality) exact-`Fraction` stress test of `cert_l5_fe_upward.c`'s `FE_UPWARD` `dd_t` primitives, full brute-force $R_{24}$ + $R_{32}$ (including all `1,081,344` $p=1$ odd vectors) exact `__int128` moment & $\Gamma_j$ check, and direct $S^{30}$ quadrature audit.
- `ref_probe_3_end_to_end.py` — Independent 2D cylindrical quadrature of full 32D unequal-radii two-ball overlaps (`0-h`, `h1-h2`, swapped `val_ba`) and full 1-to-1 cross-engine parity check (55-dps `mpmath.iv` vs 105-bit C `FE_UPWARD` on `compact_ALL13`, agreement `3.13e-16`).
- `ref_probe_4_phase_c.py` — Phase-C automated audit: AST hygiene & zero-`alg_*` check, 50,170-case exact-`Fraction` stress test of Python `fmt_ub_dec`/`fmt_lb_dec`, 8,000-case exact-`Fraction` stress test of C `fmt_dd_fixed_up`/`fmt_dd_fixed_dn`/`fmt_dd_sci_up`, exact-$\mathbb{Q}$ enclosure audit of regenerated `fe_upward_inputs.bin` (61,264 terms + 169 `v0_gram`), and exact-`Fraction` cross-check of all bounds, margins, and 7-rung ladder drops across `PROOF_THEOREM_4A.md`, `receipt_l5_deg12_50dps.json`, and `receipt_l5_fe_upward.json`.

---

# Phase-C Re-Audit Sign-Off (`4A-Ref`)

**Final Verdict:** **`ACCEPT`**  
**Remaining P0 (Fatal/Soundness):** **`0`**  
**Remaining P1 (Major Rigor/Gap):** **`0`** (all 5 Phase-B P1 findings cleanly closed)  
**Remaining P2 (Minor Polish):** **`0`** (all 4 Phase-B P2 items + load-time hardening cleanly closed)

## Phase-C Verification Matrix

| Item | Target Files & Lines | Independent Phase-C Referee Check | Status |
|---|---|---|---|
| **P1-1** (Directed decimal rounding & precision honesty) | `certify_l5_deg12_50dps.py:68-162, 1240-1277`; `cert_l5_fe_upward.c:362-466, 2603-2635`; `build_fe_upward_report.py:12-30`; `receipt_l5_deg12_50dps.json`; `receipt_l5_fe_upward.json:16`; `PROOF_THEOREM_4A.md:193` | **50,170 / 50,170** exact-`Fraction` checks on Python `fmt_ub_dec`/`fmt_lb_dec` (`0` failures); **8,000 / 8,000** (`2,000 × 4`) exact-`Fraction` checks on C `fmt_dd_fixed_up`/`fmt_dd_fixed_dn`/`fmt_dd_sci_up` compiled under `-frounding-math` (`0` failures); internal interval assertions compare `mpf` endpoints directly (no string re-parse); verified `F_end_lo = 0.999975807246`, `0.074270930494`, `>= 44` certified digits, `G_ub_44dps`, and all 16 rows of `comp_fe_upward_report.md` strictly outward-rounded vs `receipt_l5_fe_upward.json` | **CLOSED / PASS** |
| **P1-2** (Dual-engine integration) | `PROOF_THEOREM_4A.md:1-269` | Verified complete integration of Stage 0 (`verify_l5_algebraic_stdlib.py`), Engine 1 (`0.066433037221854603638` / `...027252683125753`, `dim=391`, 12 harmonics), and Engine 2 (`0.066426148630656` / `...140441744`, `dim=531`, ALL 13 harmonics + pure 53-bit `double` `FE_UPWARD` `0.066426150527` / `...142338` + `3.13e-16` parity on `compact_ALL13`); **0** unfrozen `alg_*` references in `PROOF_THEOREM_4A.md` | **CLOSED / PASS** |
| **P1-3** (Theorem 4A.3 Part A vs Section 4.2 segregation & Markov–Krein proof) | `PROOF_THEOREM_4A.md:178-238` | Audited every claim in Section 4.1 (all 5 items are strictly proved zero-MC theorems, including the 3-line Markov–Krein odd-moment / 3-ball collapse proof at lines 209–211: positive leading coeff $\implies \lim_{x\to-\infty} q(x) = -\infty \implies$ root $-1/\alpha < 0 \implies q(x) = (1+\alpha x) r(x)$ with $0 \le r(n) \le q(n)$ on $\mathbb{Z}_{\ge 0}$, airtight); all heuristic/proxy/empirical items cleanly segregated in Section 4.2 (`(Non-Theorem)`) with 7-rung certified pure-`W2` ladder drops reconciled to exact `Fraction` differences of `receipt_l5_fe_upward.json` | **CLOSED / PASS** |
| **P1-4** (`prep_fe_upward_inputs.py` frozen self-containment) | `prep_fe_upward_inputs.py:1-824`, `fe_upward_inputs.bin` | AST check confirmed imports strictly stdlib + `numpy`, **0** `alg_*` imports/non-docstring literals, **0** `ART_DIR`, reads strictly `frozen_branching_q.json` & `verify_l5_algebraic_receipt.json` with pure-$\mathbb{Q}$ Parseval/SPD/PSD checks; regenerated `fe_upward_inputs.bin` strictly encloses exact $\mathbb{Q}$ across all **61,264** polynomial terms and **169** `v0_gram` entries (`0` violations) | **CLOSED / PASS** |
| **P1-5** (Exact harmonic support & load-time guards) | `certify_l5_deg12_50dps.py:259-331, 1057-1142` | Confirmed exact rational test `sum(1 for th in ts_h_q if th <= ts_r_q[k - 1])` (zero `+1e-30` slack, zero `mp.nstr`), exact rational grid monotonicity + packing-radius check, `rq_lo <= 1` assertions, and load-time pure-$\mathbb{Q}$ Parseval/block-SPD/$j$-PSD verification | **CLOSED / PASS** |
| **P2-1..P2-4 & C Hardening** | `cert_l5_fe_upward.c:351-353, 1161-1265, 2140, 2186-2203, 2334-2432`; `PROOF_THEOREM_4A.md`; `comp_fe_upward_report.md` | Fresh recompile (`clang -O3 -Wall -Wextra -Werror -frounding-math -fno-fast-math -ffp-contract=off`) passed with **0 warnings**; fresh single-core replay (`13.79s`, `63.1 MiB` RSS) matched `receipt_l5_fe_upward.json` **bit-for-bit across all non-timing fields** (`0` diffs); verified strict subset containment `M_dd ⊆ M_f64` (`dd_subset_f64_mismatches = 0 / 281,961`), duplicated guards in `run_config_f64_iv`, 4-limb `ddi_is_exact_zero`, fixed `27.1013960444662` comment, quasi-concave/dominated phrasing, Paper #4 MC attribution, and 4+1 block clarification. **Live negative tamper tests:** perturbing `v0_gram` OR perturbing a single `mhh` term by `+1e-8` both triggered `verify_loaded_branching_dd` immediate abort with **exit code 12** (`v0_gram_dd asymmetry` / `S31 Parseval check failed at n2=24`) | **CLOSED / PASS** |

*(Trivial non-blocking note: two internal source comments at `cert_l5_fe_upward.c:1393` and `cert_l5_fe_upward.c:1445` still mention historical names `alg_eval_deg12_plusA` and `alg_route4a2_audit` purely as comments; there is zero runtime, build, receipt, or documentation dependency.)*

## Sign-Off Statement

Theorem 4A (`Theorem 4A.1`, `Theorem 4A.2` across both independent engines, and `Theorem 4A.3` Part A vs Section 4.2 diagnostics) is **mathematically sound, computationally verified end-to-end with strict outward rounding and zero shell truncation / zero Monte Carlo / zero uncertified quadrature, and completely self-contained across its frozen artifact chain**. Phase-C Re-Audit Verdict: **`ACCEPT`**.
