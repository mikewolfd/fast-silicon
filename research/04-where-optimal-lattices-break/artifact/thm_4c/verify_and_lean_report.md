# Theorem 4C — Independent Verification Ledger & `4C-Lean` Lean 4.36 Spec (`4C-Verify`)

**Role:** `4C-Verify` (Zero-Float Verifier & `4C-Lean` Spec Engineer)  
**Caller:** `4C-Lead` (`af7ac519-caa5-42ab-8f2c-d7a6d1692833`)  
**Workspace:** `scratch/thm_4c_leech_allp/` (strictly READ-ONLY on `packages/`, `research/`, `docs/`, `.tickets/`)  
**Hardware & Resource Compliance:** Single CPU core, `0` GPU touch, `< 130 MiB` peak RAM per run, host swap improved `22,203.56 MiB -> 21,666.12 MiB` (`-537.44 MiB` delta).

**Deliverables produced by `4C-Verify`:**
- [audit_21_orbits.py](scratch/thm_4c_leech_allp/audit_21_orbits.py) (pure Python stdlib, exact $\mathbb{Q}$, zero SciPy/NumPy/float64)
- [audit_21_orbits_receipt.json](scratch/thm_4c_leech_allp/audit_21_orbits_receipt.json)
- [verify_and_lean_report.md](scratch/thm_4c_leech_allp/verify_and_lean_report.md) (this report)

---

## Executive Verdict

- **Phase A Independent Verification (Mission V1):** **PASS** across all 5 scripts/binaries and algebraic derivations.
  - **P0 (soundness / rounding / math bugs):** **`0`**
  - **P1 (verification gap / missing invariant):** **`0`**
  - **P2 (minor prose/metadata/defensive hygiene):** **`3`** (detailed in §1.4; none affect soundness of any certified inequality).
- **21-Orbit Exact-$\mathbb{Q}$ Census Audit (Mission V2.1):** **PASS** — all 307 orbits independently recomputed in exact $\mathbb{Q}$, `g | |Aut(diagram)|` on `307/307`, $\sum_{307} V_P = 1$, $\sum_{307} 24!\,\mathrm{vol}(P)/g = 74613 = 24!/|\mathrm{Co}_0|$, and the exact 21 uncounted orbits (`6` deep + `15` shallow, `|Aut(diag)| > 10^6`) sum identically to **`719/162792`** (`0.441667%`).
- **Lean 4.36 Readiness (`4C-Lean`, Mission V2.2):** Local toolchain `leanprover/lean4:v4.36.0` (`arm64-apple-darwin24.6.0`) confirmed live. All 21 uncounted orbits partition cleanly into **5 classical algebraic families** (Binary Golay/$M_{24}$, Ternary Golay/$2.M_{12}$, Octacode/$\mathrm{AGL}_3(2)$, Hexacode/$3.S_6+\mathrm{AGL}_2(3)$, and two small-quotient glue codes), making pure-kernel upper bounds $g_0(P) \le g(P)$ genuinely tractable in Lean 4.36. Wave 2 requires importing (or reconstructing) Shimada's 307 explicit vertex records (`newcompdataLeechHoles.txt`, `844,388` bytes, not redistributed in McCullough's Zenodo archive).

---

# Part I — Independent Verification & Replay Ledger (Mission V1)

## 1.1 Master Replay Scorecard

| Artifact Replayed / Audited | Epistemic Tier | SciPy / NumPy | Exit | Wall Time | Key Independently Verified Result | Verdict |
|---|---|---:|---:|---:|---|:---:|
| [certify_explicit_p0_80dps.py](scratch/thm_4c_leech_allp/certify_explicit_p0_80dps.py) | **Tier U** | `False` / `False` | `0` | `25.38 s` | Siegel mass residual `0`; 23/23 universal laws (`2H(H+1)`, `7H/3`, `5H/2`); `P_0 = 4,282,353` (naive `4,667,599`), `margin_lb = +5.237539e+54`; 4/4 NCs fail closed; `30.81 MiB` RSS | **PASS** |
| [certify_mccullough_cont_80dps.py](scratch/thm_4c_leech_allp/certify_mccullough_cont_80dps.py) | **Tier C** | `False` / `False` | `0` | `0.173 s` | `22/22` SHA-256 + `4/4` MD5 pass; `(0, 200]` (`min M_1sh >= +0.072178`), `[200, 202]` (`>= +0.071487`), CS bootstrap `(0, 214]` (`>= +0.015496`); 4/4 NCs fail closed | **PASS** |
| [test_gegenbauer_scipy_free.py](scratch/thm_4c_leech_allp/test_gegenbauer_scipy_free.py) | **Tier U** | `False` / `True` | `0` | `0.18 s` | Unit check vs exact-$\mathbb{Q}$ sum: `2.914e-15`; all 5 harmonic blocks (`0-12`, `0-16`, `12-12`, `12-16`, `16-16`) match 40×36 2D Gauss–Legendre with `max rel err = 2.180e-14 < 1e-13` | **PASS** |
| [verify_theta6_exact_q.py](scratch/thm_4c_leech_allp/verify_theta6_exact_q.py) | **Tier C** | `False` / `False` | `0` | `39.48 s` | `U_top(n) == mu_n` identically in exact $\mathbb{Q}$ for `n = 0..20`; exact $\theta_6^{(2)}$ (`64/67` digits) reproduces [theta6_exact_q_receipt.json](scratch/thm_4c_leech_allp/theta6_exact_q_receipt.json) bit-for-bit; `theta_6` strictly increasing on `n = 0..20` | **PASS** |
| [face_rec_iv.c](scratch/thm_4c_leech_allp/face_rec_iv.c) + `face_rec_iv` + `dag_iv.bin` | **Tier C** | C (`0` FMA) | `0` | `< 1 s` (`N=1000`) | `objdump -d`: **`0` FMA**, no FP hoisting across `fesetround`; `dag_iv.bin` exact-$\mathbb{Q}$ verified on all `24,334` nodes & `274,846` edges; `101/101` exact $\mu_n$ enclosed; `M_1sh` flips strictly in `(692, 694)`; `--drop-j6` NC fails closed at `[692, 694]` | **PASS** |

---

## 1.2 Audit of Tier U Explicit $P_0$ (`certify_explicit_p0_80dps.py` & `alg_report.md`)

### Code & Zero-Float / 80-dps Hygiene Audit
- **Dependencies:** Pure Python stdlib + `mpmath.iv` (`iv.dps = 80`). Confirmed `"scipy" not in sys.modules` and `"numpy" not in sys.modules` at process exit.
- **Exact-$\mathbb{Q}$ geometry:** All 50 irreducible rank $\le 25$ ADE Cartan matrices inverted via exact rational Gauss–Jordan with Sylvester positive-pivot SPD certification; Freudenthal–de Vries identity $W(R) = \frac{r H (H+1)}{12}$ checked directly (`W(D_25) = 4900`, `W(R)/r < 196` for all other 49 atoms); exact Smith–Minkowski–Siegel mass formula $M_{24} = \frac{1}{|\mathrm{Co}_0|} + \sum_{\mathcal{N}=1}^{23} \frac{1}{g_0 g_1 g_2}$ verified with residual `0`; exact polar-simplex Gram matrices $G$ verified via $G m = 0$ and independent diagonal cross-check $G_{bb} = W(\widetilde{R}_i \setminus \{b\})$.
- **80-dps Interval Soundness (`certify_p0_iv`):**
  - Condition M1 (`comp_log_deriv.b < 0`) verifies strict decrease of $E_{\mathrm{comp}}(q)$ for all real $q \ge Q_0$.
  - $R_6$ lower bound uses $\ln(1 - x) \ge -x(1 + \frac{T_6}{2(Q_0 - T_6)})$ on $[0, T_6/Q_0]$ and monotonicity of $(1 - t/q)^{q/2}$ in $q \ge Q_0$.
  - $R_4$ upper bound applies the convex chord inequality (Edmundson–Madansky) $e^{\alpha z} \le 1 + \frac{z}{M_K}(e^{\alpha M_K} - 1)$ on $[0, M_K]$, splits $[0, q\delta_h]$ into 60 fixed bins $[T_{j-1}, T_j]$ plus tail $[T_{\max}, q\delta_h]$ with $\beta_{K,j}, \beta_{K,\mathrm{tail}} > 0$ asserted on lower endpoints (`beta.a > 0`), and checks `iv_lo(margin) > 0` (`max_rel_iv_width = 3.85e-76`).

### Independent First-Principles Algebraic Spot-Checks of [alg_report.md](scratch/thm_4c_leech_allp/alg_report.md)
1. **Eq. (1.1) Pure 23D Facet-Integral Identity:** Substituting $25(p+24) a_{24,p} = 48(p+22)$ and $\int_{\mathcal{P}_v} \|x\|_2^q\,dx = \frac{\rho_v}{24+q} \int_{F_v} \|\xi\|_2^q\,d\mathcal{H}^{23}(\xi)$ into $\kappa_p = \frac{25p(p+24)}{14352}[a_{24,p}(E_{p-2} + \frac{1}{2} E_{p-2}^{(6)}) - E_p]$ gives $(48 + 24) - 25\|\xi\|_2^2 = 72 - 25\|\xi\|_2^2$ on $R_6$ and $48 - 25\|\xi\|_2^2$ on $R_4$, matching Eq. (1.1) identically. On $r^2 \in [0, 2]$, $72 - 25r^2 \ge 22$ and $25r^2 - 48 \le 2$ (Eq. (1.2)). **Verified.**
2. **Lemmas 1.1–1.3 (Second-Closest Gap, Tangent-Cone Validity, Barycentric Separation $\|h' - h\|_2 \ge \sqrt{2/(H H')}$):**
   - From $\sum_a m_{1,a}(v_{1,a} - h) = 0$ with $v_{1,a_0} = 0$, $H h \in \Lambda_{24}$, so $H(\|v - h\|_2^2 - 2) = H\|v\|_2^2 - 2\langle v, Hh\rangle \in 2\mathbb{Z} \implies \|v - h\|_2^2 - 2 \ge 2/H$ for $v \notin V(h)$.
   - Expanding $\|h - su - v\|_2^2 - \|h - su\|_2^2 = \gamma + 2s\langle v, u\rangle = \gamma + 2s + 2s\langle v - h, u\rangle$ with $\langle h, u\rangle = 1$ gives $\varphi_s'(\gamma) = \frac{\gamma + 4 - 2s}{4(2+\gamma)^{3/2}} > 0$ for $s < 2$, hence strict interior validity for $s < \frac{1}{H(2H+1)}$.
   - For $h' \ne h$, summing $m'_{i,a}(\|v'_{i,a} - h\|_2^2 - 2)$ over a component of $h'$ kills the cross-term via $\sum m'_{i,a}(v'_{i,a} - h') = 0$, leaving $H'\|h' - h\|_2^2 \ge 1 \cdot (2/H) \implies \|h' - h\|_2 \ge \sqrt{2/(H H')}$. With $\delta_h = \frac{1}{92(H+1)}$, $s\|u\|_2 \le \frac{1}{46\sqrt{2}}\sqrt{\frac{H}{H+1}} < \frac{1}{46\sqrt{2}}$, proving strict pairwise disjointness and slab-edge gap $\frac{2(92-H)}{92^2(H+1)} \ge \frac{1}{4324} > \frac{1}{4900}$. **Verified.**
3. **Eq. (1.14) $D_{25}$ Polar-Simplex Needle Identity:**
   Since $4900 = 4 \cdot 1225$ and $1{,}324{,}225 = 1225 \cdot 1081$ ($1081 = 23 \cdot 47$):
   $$\frac{1}{4900} + \frac{36}{1{,}324{,}225} = \frac{1081 + 144}{4 \cdot 1225 \cdot 1081} = \frac{1225}{4 \cdot 1225 \cdot 1081} = \frac{1}{4324} = \frac{1}{W(D_{24})}.$$
   **Verified.**
4. **Cross-Codebase Normalization Check ($W_{\mathrm{tot,cell}}$ & $C_{\Lambda_{24}}$ vs `face_rec_iv`):**
   Re-derived $\mathrm{Vol}_{r_i}(\Delta_i^\circ) = \frac{H^{r_i}}{r_i! \sqrt{\det C(R_i)} \prod m_{i,a}}$, coarea factor $\frac{\rho_v}{\|h_\perp\|_2}\mathcal{H}^{22}(K_{h,v}) = \frac{W(h;0)}{22!\,2^{23}}\omega_v$, and total asymptotic constant $C_{\Lambda_{24}} \approx 2.2435 \times 10^{59}$. At $p = 300{,}000$, leading asymptotic $C_{\Lambda_{24}} p^{-24} \approx 7.94 \times 10^{-73}$ matches `face_rec_iv`'s exact enclosure `E_tilde_lo = 9.56e-73` (within the expected $O(H/p)$ finite-$p$ Laplace factor), independently validating the absolute normalization across two completely separate codebases. **Verified.**

---

## 1.3 Audit of Tier C Continuous `(0, 200+]`, SciPy-Free Gegenbauer, Exact $\theta_6$, & Hardware-Directed-Rounding C Engine

### `certify_mccullough_cont_80dps.py`, `test_gegenbauer_scipy_free.py`, & `verify_theta6_exact_q.py`
- **Zero SciPy:** Confirmed `"scipy" not in sys.modules` across all three scripts (`certify_mccullough_cont_80dps.py` and `verify_theta6_exact_q.py` also load zero NumPy).
- **Zenodo integrity:** All `22/22` SHA-256 hashes in `CHECKSUMS.sha256` and `4/4` archive MD5s match.
- **Cauchy–Schwarz extension past $p = 200$:** Independently audited every index in the nonnegative-measure inequality $(2\mu_k - \mu_{k+1})^2 \le (2\mu_{k-1} - \mu_k)(2\mu_{k+1} - \mu_{k+2}) \implies \delta_{k+1} \ge \frac{\delta_k^2}{2 - \delta_k}\frac{2 - \delta_{k-1}}{\delta_{k-1}}$, monotonicity of $x \mapsto x^2/(2-x)$ on $(0, 2)$, and $\delta_{k-1} \le \delta_{99}$ for $k \ge 100$. Every interval direction in `mpmath.iv` is sound, certifying `(0, 200]`, `[200, 202]`, and `(0, 214]` with 4/4 negative controls failing closed.
- **Exact $J_6(2n) = 6 U_{a_2}(n)$ derivation from `face_recursion.py`:** For $E_6 = ((\text{'a'}, 2),)$ ($d = 23$, $C = \begin{pmatrix}2 & -1\\ -1 & 2\end{pmatrix}$, $\det C = 3$, $\eta = 2$, $s = 2 - 1/2 = 3/2 = \rho_6^2$, $\kappa = \sqrt{6}$), each translation class of $a_2$ edges accounts for two opposite Voronoi facets $\{F_v, F_{-v}\}$ ($v \in R_6$), giving $\rho_6 \sum_{v \in R_6} \int_{F_v} \|x\|_2^{2n}\,d\mathcal{H}^{23} = 2\sqrt{3/2}\cdot\sqrt{6}\,U_{a_2}(n) = 6 U_{a_2}(n)$ identically. Similarly $4 U_{a_1+a_1}(n) = J_4(2n)$. Exact $\mathbb{Q}$ replay confirmed $U_{\mathrm{top}}(n) = \mu_n$ for all $n = 0..20$ and bit-for-bit reproduction of:
  $$\theta_6^{(2)}(\Lambda_{24}) = \frac{5323254120527173693192751584957322152467991245554687460456203189}{1435236563124288467959092237346364790692301297271162368000000000000} \approx 0.003708973320007450.$$

### Deep Audit of `face_rec_iv.c`, `face_rec_iv`, and `dag_iv.bin`
1. **Source & Subtraction-Free DAG Recurrence (`sweep_step`):**
   - `#pragma STDC FENV_ACCESS ON` at line 33; compiled with `-O2 -frounding-math -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`.
   - Under $\widetilde{U}_S(n) := 2^{-n} U_S(n) > 0$: shallow nodes satisfy $\widetilde{U}_S(n) = (s_S/2)\widetilde{U}_S(n-1)$; proper faces satisfy $(d_S + 2n)\widetilde{U}_S(n) = b_S + n s_S \widetilde{U}_S(n-1) + \sum_{e < i} c_{SE} \widetilde{U}_E(n)$.
   - **ZERO subtractions** anywhere in `sweep_step`; every operand is nonnegative; every edge satisfies `e < i` (topological order verified at load time); `(double)di + 2.0 * (double)n` is an exact binary64 integer for all $n < 2^{51}$.
   - Runtime ARM64 FENV self-test (`verify_hardware_fenv_liveness`) proves active `FE_DOWNWARD`/`FE_UPWARD` (1-ULP gap on `1/3`, `1 + 1e-17`, `1 - 1e-17`) AND non-Flush-To-Zero (`FTZ == 0`: `FE_UPWARD(DBL_TRUE_MIN * 0.5) == DBL_TRUE_MIN`), ensuring upper bounds never prematurely flush underflowing shallow-hole states to zero.
2. **Line-by-Line Rounding-Direction Audit of Continuous Real-$p$ Log-Convexity (`cont_cert_down`, `point_cert_down`, `point_cert_up`, `ratio_up`):**
   - **Mathematical validity on $p \in [2k, 2k+2]$ ($k = n - 1 \ge 1$):** Writing $p - 2 = 2k - 2t$ ($t \in [0, 1]$), log-convexity of $J_6(q)$ on $[2k-2, 2k+2]$ gives $J_6(2k-2t) \ge J_6(2k)(J_6(2k)/J_6(2k+2))^t$, while log-convexity of $E(q)$ on $[2k-2, 2k]$ gives $E(2k-2t) \le E(2k)^{1-t} E(2k-2)^t$. Dividing yields:
     $$\frac{J_6(p-2)}{E(p-2)} \ge \min\!\left(\frac{J_6(2k)}{E(2k)},\; \frac{J_6(2k)}{J_6(2k+2)}\cdot\frac{J_6(2k)}{E(2k-2)}\right) = \min\!\left(\frac{\widetilde{J}_6(2k)}{\widetilde{E}(2k)},\; \frac{\widetilde{J}_6(2k)}{\widetilde{J}_6(2k+2)}\cdot\frac{\widetilde{J}_6(2k)}{\widetilde{E}(2k-2)}\right),$$
     with the scaling powers $2^k \cdot 2^k / (2^{k+1} \cdot 2^{k-1}) = 1$ cancelling **identically**! Combined with $a_{24,p} \ge a_{24,2k}$, $\frac{24}{25(p+24)} \ge \frac{24}{25(2k+26)}$, and $\frac{E(p)}{E(p-2)} \le \frac{E(2k+2)}{E(2k)} = 2\frac{\widetilde{E}(2k+2)}{\widetilde{E}(2k)}$, the formula in `cont_cert_down` is **100% sound with ZERO monotonicity assumption on $\theta_6^{(p)}$**.
   - **Rounding directions checked for every single arithmetic op:**
     - `ratio_up(snap.E_hi, s_k.E_lo)` runs under active `FE_UPWARD` $\implies$ valid upper bound `r_hi` on $E(2k+2)/E(2k)$.
     - `set_round_checked(FE_DOWNWARD)` switches mode before calling `point_cert_down` and `cont_cert_down`.
     - Inside `cont_cert_down`: `48*(p_lo+22)`, `25*(p_lo+24)`, `25*(p_lo+26)` are all exact integers $< 2^{53}$ for every `uint32_t k`; every division (`a_lo`, `cJ_lo`, `r1_lo = s_k.J6_lo / s_k.E_hi`, `qa_lo = s_k.J6_lo / s_kp1.J6_hi`, `qb_lo = s_k.J6_lo / s_km1.E_hi`), multiplication (`r2_lo`, `termJ_lo`), addition (`sum_lo`), and final subtraction (`sum_lo - ratio_kp1_hi`) rounds strictly DOWNWARD on positive finite operands (`cur_E_lo > 1e-280`, `cur_J6_lo > 1e-280`, `isfinite(*_hi)` already enforced). **ZERO rounding-direction bugs.**
3. **ARM64 Disassembly Audit (`objdump -d face_rec_iv`):**
   - **FMA instruction count** (`fmadd|fmsub|fnmadd|fnmsub|fmla|fmls|fmlal|fmlsl`): **`0`** across the entire binary.
   - Verified separate `noinline` symbols `<_sweep_step>`, `<_scale6_up>` (merged with identical `scale6_down` by ICF — still `noinline` and called under active mode), `<_ratio_up>`, `<_point_cert_down>`, `<_cont_cert_down>`, `<_point_cert_up>`, `<_set_round_checked>`.
   - Inspected exact instructions of `<_sweep_step>` and `<_cont_cert_down>`: strictly scalar `fmul`/`fadd`/`fdiv`/`fsub`; zero precomputed compile-time reciprocals; exact `_main` call sequence (`_set_round_checked` strictly brackets every FP phase with zero hoisting).
4. **Exact-$\mathbb{Q}$ Binary Audit of `dag_iv.bin` & Live Spot-Replay:**
   - Independently loaded `dag_iv.bin` (`7,249,004` bytes) and verified `Fraction(lo) <= q <= Fraction(hi)` against `face_recursion.build()` on **every single node (`24,334/24,334`) and every single edge (`274,846/274,846`)**.
   - Live spot-replay `./face_rec_iv dag_iv.bin 1000 ...` (`< 1 s`): `999/999` continuous intervals `[2, 2000]` passed (`min_M_cont_lo = +0.062101`); literal exact-$\mathbb{Q}$ containment `Fraction(E_tilde_lo) <= mu_n / 2^n <= Fraction(E_tilde_hi)` passed on **all `101/101` McCullough moments ($n = 0..100$)**; exact `M_1sh` sign flip confirmed strictly in **`(692, 694)`** (`+4.308e-5` at `p = 692`, `-1.023e-4` at `p = 694`).
   - Live negative control `./face_rec_iv dag_iv.bin 400 ... --drop-j6`: failed closed cleanly starting at `[692, 694]` (`54` failed intervals up to `p = 800`).
   - **Scaling headroom note:** At `p = 4,282,354 > P_0 = 4,282,353`, $\widetilde{E}(p) \approx C_{\Lambda_{24}} p^{-24} \approx 1.4 \times 10^{-100} \gg 10^{-280}$ (no binary64 underflow!) and relative width stabilizes at `~2.4e-11`; running `face_rec_iv` to `N_max = 2,141,177` requires `~28 min` on 1 CPU core (`< 20 MiB` RAM) to close the **entire** positive half-line `(0, \infty)` in Tier C with zero gap.

---

## 1.4 Findings Summary (P0 / P1 / P2)

- **P0 (Critical / Soundness):** **None (`0`).**
- **P1 (Major / Verification Gap):** **None (`0`).**
- **P2 (Minor Hygiene / Metadata / Prose — 3 items):**
  1. **P2-1 ([comp_report.md](scratch/thm_4c_leech_allp/comp_report.md#L145-L154), Table 3.3 `E_tilde_lo` column):** Five rows of the diagnostic rightmost column `E_tilde_lo` differ from [face_rec_bridge_receipt.json](scratch/thm_4c_leech_allp/face_rec_bridge_receipt.json) (`p = 694`: `8.25e-13` vs `8.44e-13`; `p = 1,000`: `1.45e-15` vs `2.44e-15`; `p = 10,000`: `1.05e-36` vs `2.63e-36`; `p = 40,000`: `1.20e-51` vs `5.64e-51`; `p = 200,000`: `4.10e-68` vs `1.82e-68`). All certified columns (`theta_6_lo`, `M_1sh_ub`, `M_true_lo`, `M_cont_lo`, `rel_width_E`, `rel_width_J6`) match the receipt verbatim.
  2. **P2-2 ([run_face_rec_bridge.py](scratch/thm_4c_leech_allp/run_face_rec_bridge.py#L421) / [face_rec_bridge_receipt.json](scratch/thm_4c_leech_allp/face_rec_bridge_receipt.json#L49-L52)):** `"continuous_certified_range": [0.0, 300000.0]` overstates the standalone C engine's lower endpoint: `face_rec_iv` certifies `[2.0, 300000.0]` (`149,999` intervals `[2k, 2k+2]` for `k = 1..149,999`), while `(0, 2]` is certified separately by `certify_mccullough_cont_80dps.py`. The union covers `(0, 300,000]`, but the C receipt field should document `[2.0, 300000.0]` (or explicitly state `"combined_with_C1_range": [0.0, 300000.0]`).
  3. **P2-3 ([face_rec_iv.c](scratch/thm_4c_leech_allp/face_rec_iv.c#L202-L206) & [L561](scratch/thm_4c_leech_allp/face_rec_iv.c#L561)):** `load_dag()` does not explicitly assert `top_idx < M`, `idx_a1a1 < M`, `idx_a2 < M` (all valid in `dag_iv.bin`), and `--j6-scale` uses scalar `c6_factor = 6.0 * j6_scale` rather than an outward bracket (exact for production `1.0` and NC-3 `0.5`, only relevant for arbitrary non-dyadic test flags).

---

# Part II — Exact-$\mathbb{Q}$ Audit of McCullough's 21 Uncounted Orbits (Mission V2.1)

Executed [audit_21_orbits.py](scratch/thm_4c_leech_allp/audit_21_orbits.py) (`0.018 s`, `19.41 MiB` peak RSS, pure stdlib, zero float64) against `data/leech_hole_census.json` and `logs/pod_summary.json` (saved to [audit_21_orbits_receipt.json](scratch/thm_4c_leech_allp/audit_21_orbits_receipt.json)).

## 2.1 Global 307-Orbit Exact-$\mathbb{Q}$ Verification

- **Orbit counts:** `307` total = `23` deep + `284` shallow; `286` orbits satisfy $|\mathrm{Aut}(\mathrm{diag})| \le 10^6$ (largest counted: deep `A6^4` with $|\mathrm{Aut}| = 921{,}984$, shallow `d6 d4^4 a1^3` with $|\mathrm{Aut}| = 373{,}248$), and **exact 21 orbits** satisfy $|\mathrm{Aut}(\mathrm{diag})| > 10^6$, matching `LEECH_VORONOI_MOMENTS.tex:338` and `logs/pod_summary.json` 1-to-1.
- **Exact invariants on all `307/307` orbits:** Independently recomputed `vertices`, `det C`, `radius2`, and `svol = 24! vol(P)` from Dynkin components; verified `|Co_0| % g == 0` AND Lagrange's theorem **`|Aut(diagram)| % g == 0`** on all `307/307` orbits.
- **Repeated diagrams (4 pairs, all shallow):** `a17 d7 a1` (`|Aut|=4`, `g=1,2`), `a17 a8` (`|Aut|=4`, `g=2,2`), `a9^2 a4 a3` (`|Aut|=32`, `g=4,2`), `a11 d7 a3 a2^2` (`|Aut|=64`, `g=2,2`). Total bijections across all 4 orbit-separation checks = **`104`**.
- **Exact volume-sum completeness:**
  $$\sum_{i=1}^{307} V_{P_i} = 1, \qquad \sum_{i=1}^{307} \frac{24!\,\mathrm{vol}(P_i)}{g(P_i)} = 74{,}613 = \frac{24!}{|\mathrm{Co}_0|},$$
  splitting into `23` deep orbits = $\frac{7692871529}{46599442560}$ (`16.508505%`) and `284` shallow orbits = $\frac{38906571031}{46599442560}$ (`83.491494%`).
- **Exact 21-orbit uncounted volume share:**
  $$\sum_{P \in \mathcal{U}_{21}} V_P = \mathbf{\frac{719}{162{,}792}} \quad (0.441667\%), \qquad \sum_{P \in \mathcal{U}_{21}} \frac{\mathrm{svol}(P)}{g(P)} = \frac{7909}{24},$$
  splitting into **6 deep orbits** $= \frac{1{,}206{,}407{,}183}{326{,}196{,}097{,}920}$ (`0.369841%`) and **15 shallow orbits** $= \frac{234{,}296{,}257}{326{,}196{,}097{,}920}$ (`0.071826%`).

## 2.2 Complete Exact-$\mathbb{Q}$ Table of All 21 Uncounted Orbits

| # | Kind | Diagram | $g$ (BCQ) | Factored $g$ | $|\mathrm{Aut}(\mathrm{diag})|$ | $|\mathrm{Aut}| / g$ | $N_{\mathrm{dom}} = |\mathrm{Co}_0|/g$ | Exact Volume Share $V_P$ | Share % |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|
| 18 | deep | `A5^4 D4` | `3,456` | $2^7 \cdot 3^3$ | `11,943,936` | `3,456` | `2,406,120,837,120,000` | `54/24871` | `0.217120%` |
| 19 | deep | `D4^6` | `138,240` | $2^{10}\cdot 3^3\cdot 5$ | `137,594,142,720` | `995,328` | `60,153,020,928,000` | `36/124355` | `0.028949%` |
| 20 | deep | `A4^6` | `30,000` | $2^4\cdot 3\cdot 5^4$ | `720,000,000` | `24,000` | `277,185,120,436,224` | `3125/3581424` | `0.087255%` |
| 21 | deep | `A3^8` | `688,128` | $2^{15}\cdot 3\cdot 7$ | `676,457,349,120` | `983,040` | `12,084,312,240,000` | `512/1566873` | `0.032676%` |
| 22 | deep | `A2^12` | `138,568,320` | $2^7\cdot 3^9\cdot 5\cdot 11$ | `1.0427e+18` (`19d`) | `7,524,679,680` | `60,010,496,000` | `6561/175091840` | `0.003747%` |
| 23 | deep | `A1^24` | `1,002,795,171,840` | $2^{22}\cdot 3^3\cdot 5\cdot 7\cdot 11\cdot 23$ | `1.0409e+31` (`32d`) | `1.0380e+19` | `8,292,375` | `16384/17838849105` | `0.000091%` |
| 288 | shallow | `d5 d4^5` | `120` | $2^3\cdot 3\cdot 5$ | `1,866,240` | `15,552` | `69,296,280,109,056,000` | `16/223839` | `0.007147%` |
| 293 | shallow | `a5 a2^10` | `720` | $2^4\cdot 3^2\cdot 5$ | `7,431,782,400` | `10,321,920` | `11,549,380,018,176,000` | `27/397936` | `0.006785%` |
| 294 | shallow | `d4^6 a1` | `2,160` | $2^4\cdot 3^3\cdot 5$ | `33,592,320` | `15,552` | `3,849,793,339,392,000` | `52/10072755` | `0.000516%` |
| 295 | shallow | `d4^5 a2 a1^3` | `360` | $2^3\cdot 3^2\cdot 5$ | `11,197,440` | `31,104` | `23,098,760,036,352,000` | `8/159885` | `0.005003%` |
| 296 | shallow | `d4^4 a3 a1^6` | `144` | $2^4\cdot 3^2$ | `44,789,760` | `311,040` | `57,746,900,090,880,000` | `128/671517` | `0.019061%` |
| 297 | shallow | `d4^4 a1^9` | `432` | $2^4\cdot 3^3$ | `11,287,019,520` | `26,127,360` | `19,248,966,696,960,000` | `16/183141` | `0.008736%` |
| 298 | shallow | `d4 a3^7` | `336` | $2^4\cdot 3\cdot 7$ | `3,870,720` | `11,520` | `24,748,671,467,520,000` | `16/223839` | `0.007147%` |
| 299 | shallow | `d4 a1^21` | `120,960` | $2^7\cdot 3^3\cdot 5\cdot 7$ | `3.0655e+20` (`21d`) | `2.5343e+15` | `68,746,309,632,000` | `16/10072755` | `0.000158%` |
| 301 | shallow | `a4 a3^7` | `168` | $2^3\cdot 3\cdot 7$ | `1,290,240` | `7,680` | `49,497,342,935,040,000` | `80/522291` | `0.015317%` |
| 302 | shallow | `a3^8 a1` | `2,688` | $2^7\cdot 3\cdot 7$ | `10,321,920` | `3,840` | `3,093,583,933,440,000` | `2/174097` | `0.001148%` |
| 303 | shallow | `a3 a2^11` | `7,920` | $2^4\cdot 3^2\cdot 5\cdot 11$ | `163,499,212,800` | `20,643,840` | `1,049,943,638,016,000` | `81/10943240` | `0.000740%` |
| 304 | shallow | `a3 a1^22` | `887,040` | $2^8\cdot 3^2\cdot 5\cdot 7\cdot 11$ | `2.2480e+21` (`22d`) | `2.5343e+15` | `9,374,496,768,000` | `64/258534045` | `0.000024%` |
| 305 | shallow | `a2^12 a1` | `190,080` | $2^7\cdot 3^3\cdot 5\cdot 11$ | `1,961,990,553,600` | `10,321,920` | `43,747,651,584,000` | `9/25013120` | `0.000035%` |
| 306 | shallow | `a2 a1^23` | `10,200,960` | $2^7\cdot 3^2\cdot 5\cdot 7\cdot 11\cdot 23$ | `5.1704e+22` (`23d`) | `5.0685e+15` | `815,173,632,000` | `16/660698115` | `0.000002%` |
| 307 | shallow | `a1^25` | `244,823,040` | $2^{10}\cdot 3^3\cdot 5\cdot 7\cdot 11\cdot 23$ | `1.5511e+25` (`26d`) | `6.3357e+16` | `33,965,568,000` | `4/3567769821` | `0.000000%` |

*(Exact integer `|Aut(diag)|` and `|Aut|/g` for all 21 orbits are stored verbatim as arbitrary-precision decimal strings in [audit_21_orbits_receipt.json](scratch/thm_4c_leech_allp/audit_21_orbits_receipt.json).)*

---

# Part III — Concrete `4C-Lean` Lean 4.36 Formalization Spec (Mission V2.2)

## 3.1 Verified Repo Lean 4.36 Conventions

Checked `$HOME/.elan/bin/lean --version` inside [artifact/](research/01-quantization-locks-what-covering-breaks/artifact/) (`lakefile.toml`, `lean-toolchain`, `E8UnconditionalSpec.lean`, `SCOPE.md`):
- **Toolchain:** `leanprover/lean4:v4.36.0` (`arm64-apple-darwin24.6.0`, Release) with Mathlib `rev = "v4.36.0"`, `pp.unicode.fun = true`, `relaxedAutoImplicit = false`.
- **Audit Contract (matching `E8UnconditionalSpec.lean` & `comparator_challenge_unconditional.json`):**
  1. Freeze all theorem signatures verbatim in a standalone `*Spec.lean` challenge module (`sorry` stubs only in `*Spec.lean`, checked by `leanprover/comparator` + `audit_lean_proof.py`).
  2. Implementation modules discharge every spec theorem with **zero `sorry`**, **zero `admit`**, **zero custom `axiom`**, **zero `native_decide` / `Lean.ofReduceBool`** (pure-kernel `decide +kernel` only!), and `#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`.

## 3.2 Five-Pillar Theorem Architecture (Tier C $\to$ Tier L)

A crucial algebraic simplification for Lean 4.36 follows directly from McCullough's Proposition 4 (`LEECH_VORONOI_MOMENTS.tex:332–336`):
$$1 \;\ge\; \sum_{i=1}^{307} \frac{|\mathrm{Co}_0|}{g_0(P_i)}\,\mathrm{vol}(P_i) \;\ge\; \frac{|\mathrm{Co}_0|}{8{,}315{,}553{,}613{,}086{,}720{,}000} \cdot \underbrace{\sum_{i=1}^{307} \frac{8{,}315{,}553{,}613{,}086{,}720{,}000}{g(P_i)}\,\mathrm{vol}(P_i)}_{=\,1}.$$
**Key Consequence:** To prove completeness of the 307-orbit census AND exactness of all 307 stabilizer orders $g_0(P_i) = g(P_i)$ AND the exact order $|\mathrm{Co}_0| = 8{,}315{,}553{,}613{,}086{,}720{,}000$, Lean ONLY needs:
1. The **LOWER bound** $|\mathrm{Co}_0| \ge 8{,}315{,}553{,}613{,}086{,}720{,}000$ (no upper-bound classification of $\mathrm{Co}_0$ required!), AND
2. The **UPPER bounds** $g_0(P_i) \le g(P_i)$ on the 307 explicit holes!

### Frozen Lean 4.36 Target Signatures (`LeechCensusSpec.lean` & `LeechAllPSpec.lean`)

```lean
-- Pillar 1: Concrete Leech Lattice & Constructive Lower Bound on |Co_0|
theorem leech_even_unimodular_no_roots :
    IsEvenUnimodular LeechGram ∧ (∀ v : Fin 24 → ℤ, v ≠ 0 → 4 ≤ quadForm LeechGram v)

theorem co0_order_ge :
    8315553613086720000 ≤ Fintype.card (LatticeAut LeechGram)

-- Pillar 2: 307 Explicit Empty-Sphere Holes & Pairwise Orbit Separation (4 repeated diagrams)
theorem shimada_307_holes_valid :
    ∀ i : Fin 307, IsDelaunayCell LeechGram (ShimadaHole i) ∧
      HoleVol24Fact (ShimadaHole i) = CensusSvol i

theorem shimada_307_orbits_distinct :
    ∀ i j : Fin 307, i ≠ j → ¬ AffineEquiv LeechGram (ShimadaHole i) (ShimadaHole j)

-- Pillar 3: Stabilizer Upper Bounds g_0(P_i) <= g(P_i) (286 small + 21 algebraic)
theorem stab_le_census_286_small (i : Fin 307) (hi : AutDiagOrder i ≤ 10 ^ 6) :
    Fintype.card (AffStab LeechGram (ShimadaHole i)) ≤ CensusG i

theorem stab_le_census_21_uncounted (i : Fin 307) (hi : 10 ^ 6 < AutDiagOrder i) :
    Fintype.card (AffStab LeechGram (ShimadaHole i)) ≤ CensusG i

-- Pillar 4: Volume-Sum Completeness -> Exact 307-Orbit Census + Exact Face Recursion -> G(Lambda_24)
theorem census_vol_sum_exact :
    (∑ i : Fin 307, (CensusSvol i : ℚ) / (CensusG i : ℚ)) = 74613

theorem leech_307_census_complete :
    Fintype.card (LatticeAut LeechGram) = 8315553613086720000 ∧
    (∀ i : Fin 307, Fintype.card (AffStab LeechGram (ShimadaHole i)) = CensusG i) ∧
    (∀ H : DelaunayCell LeechGram, ∃ i : Fin 307, AffineEquiv LeechGram H (ShimadaHole i))

theorem leech_second_moment_exact :
    G_Leech = 6022536213741804790809317826112645378684000906384932948582864589596667 /
              91594187937568227682480250056104371187817773698577816576000000000000000

-- Pillar 5: Theorem 4C All-p Upgrade
theorem leech_kappa_pos_high_p_tier_u :
    ∀ p : ℝ, (4282353 : ℝ) ≤ p → 0 < kappa_p_Leech p

theorem leech_kappa_pos_all_p_tier_l :
    ∀ p : ℝ, 0 < p → 0 < kappa_p_Leech p
```

---

## 3.3 Exact 5-Group Algebraic Breakdown of the 21 Uncounted Orbits for Lean 4.36

A central discovery of our exact-$\mathbb{Q}$ audit is that **all 21 uncounted orbits collapse into just 5 algebraic mechanisms** (4 classical error-correcting code / Steiner-system chains + 2 small-quotient glue codes), requiring **zero** heavy finite-group-theory Mathlib imports!

### Group I — Binary Golay Code $\mathcal{G}_{24}$ & Mathieu Chain $M_{24} \supset M_{23} \supset M_{22}:2 \supset M_{21}:S_3$ (1 deep + 4 shallow = **5 orbits**)
- **Orbits:** `#23 A1^24` ($g = 2^{12}|M_{24}|$), `#307 a1^25` ($g = |M_{24}|$), `#306 a2 a1^23` ($g = |M_{23}|$), `#304 a3 a1^22` ($g = 2|M_{22}| = |M_{24}|/\binom{24}{2}$), `#299 d4 a1^21` ($g = 6|M_{21}| = |M_{24}|/\binom{24}{3}$).
- **Lean 4.36 Upper-Bound Engine (~150 LOC, zero group-theory library):**
  1. Prove the single reusable theorem **`card_aut_G24_le : Fintype.card (CodeAut G24) ≤ 244823040`** in pure-kernel Lean via `759 * 20160 * 16 = 244,823,040`:
     - Count weight-8 codewords (octads) = `759` (`decide`).
     - Fix one concrete octad $O_0$ and one point $r_0 \notin O_0$: prove by `decide` that the 16 points outside $O_0$ have pairwise distinct 4-subset octad-intersection signatures with $r_0$ on $O_0$, so the pointwise stabilizer of $O_0$ has size $\le 16$.
     - Prove by `decide` on the 16 choices of $\sigma(r_0) \notin O_0$ that the single transposition $\tau = (6, 7)$ of $O_0$ fixing $\{0,\dots,5\}$ does **not** extend to $\mathrm{Aut}(\mathcal{G}_{24})$. By Lagrange's theorem on $S_8$, any proper subgroup of $S_8$ has index $\ge 2$, hence $|\mathrm{Im}(\mathrm{Stab}_{\mathrm{set}}(O_0) \to S(O_0))| \le 8!/2 = 20{,}160$!
  2. For `#23 A1^24`: kernel of $\mathrm{Stab} \to S_{24}$ consists of component swaps whose support lies in $\mathcal{G}_{24}$ (size $\le 2^{12}$); image preserves $\mathcal{G}_{24}$ ($\le |M_{24}|$).
  3. For `#307 a1^25`: the unique apex vertex $v_0$ is distinguished by parity of half-sums of 8-subsets in $\Lambda_{24}$ (0 half-integral 8-subsets shifted from $v_a$ vs 759 octads shifted from $v_0$), embedding $\mathrm{Stab} \hookrightarrow \mathrm{Aut}(\mathcal{G}_{24})$.
  4. For `#306, #304, #299`: the 23 / 22 / 21 isolated $a_1$ vertices inherit the punctured Steiner systems $S(4,7,23)$ / $S(3,6,22)$ / $S(2,5,21)$, embedding their stabilizers directly into the 1-, 2-, and 3-point setwise stabilizers of $\mathcal{G}_{24}$ ($\le |M_{24}|/24$, $|M_{24}|/276$, $|M_{24}|/2024$), with the $a_2$/$a_3$/$d_4$ component action uniquely determined (no free kernel after fixing the $a_1$ vertices).

### Group II — Ternary Golay Code $\mathcal{G}_{12}$ & Mathieu Chain $2.M_{12} \supset M_{11} \supset M_{10}$ (1 deep + 3 shallow = **4 orbits**)
- **Orbits:** `#22 A2^12` ($g = 3^6 \cdot 2 |M_{12}|$), `#305 a2^12 a1` ($g = 2|M_{12}|$), `#303 a3 a2^11` ($g = |M_{11}|$), `#293 a5 a2^10` ($g = |M_{10}| = 720$).
- **Lean 4.36 Upper-Bound Engine (~100 LOC, zero search):**
  1. Prove **`card_aut_S5612_le : Fintype.card (DesignAut S5612) ≤ 95040`** using $12 \cdot 11 \cdot 10 \cdot 9 \cdot 8 = 95{,}040$: fixing 5 points $\{0,1,2,3,4\}$ fixes the 6th point $p_5$ of their unique hexad, and the 15 pairs of the remaining 6 points are uniquely labeled by which 4-subset of $\{0,\dots,4,p_5\}$ completes them to a hexad (`decide`), forcing the pointwise stabilizer of 5 points to be trivial!
  2. Monomial sign kernel on $\mathcal{G}_{12}$ has size $\le 2$ (fixing sign at coordinate 0 determines all others via connected weight-6 supports).
  3. `#22 A2^12` adds the $3^6 = 729$ glue-code translations; `#305` kills translations via the $a_1$ vertex; `#303` and `#293` embed into the 1- and 2-point stabilizers of $2.M_{12}$ ($190{,}080 / 24 = 7{,}920$ and $7{,}920 / 11 = 720$).

### Group III — Octacode / Extended Hamming Code $H_8$ & $\mathrm{AGL}_3(\mathbb{F}_2)$ Chain (1 deep + 3 shallow = **4 orbits**)
- **Orbits:** `#21 A3^8` ($g = 2^8 \cdot 2 \cdot 1344$), `#302 a3^8 a1` ($g = 2 \cdot 1344$), `#298 d4 a3^7` ($g = 2 \cdot 168$), `#301 a4 a3^7` ($g = 168$).
- **Lean 4.36 Upper-Bound Engine (~80 LOC):**
  1. Prove **`card_aut_H8_le ≤ 1344`** via affine frames in $\mathbb{F}_2^3$: an automorphism of the 14 weight-4 codewords of $H_8$ is uniquely determined by the images of 4 non-coplanar points (`8 * 7 * 6 * 4 = 1,344` choices, checked by `decide`).
  2. `#21 A3^8` has glue code of order $2^8 = 256$ over $\mathbb{Z}/4\mathbb{Z}$ and sign kernel $\le 2$; `#302 a3^8 a1` drops translations; `#298` and `#301` fix 1 of the 8 coordinates, restricting the 7 $a_3$ components to $\mathrm{Aut}(\mathrm{PG}(2,2)) = \mathrm{GL}_3(2)$ (order `7 * 6 * 4 = 168`, with sign factor `2` vs `1` determined by the $d_4$ vs $a_4$ component). *(Note: `#301` has $|\mathrm{Aut}| = 1.29\times 10^6$ and `#298` has $3.87\times 10^6$, barely above McCullough's $10^6$ cutoff.)*

### Group IV — Hexacode $\mathcal{H}_6 \subset \mathbb{F}_4^6$ ($3.S_6$) & Affine Plane $\mathrm{AGL}_2(\mathbb{F}_3)$ (1 deep + 5 shallow = **6 orbits**)
- **Orbits:** `#19 D4^6` ($g = 64 \cdot 3 \cdot 720$), `#294 d4^6 a1` ($g = 3 \cdot 720 = 2{,}160$), `#295 d4^5 a2 a1^3` ($g = 360 = 2160/6$), `#288 d5 d4^5` ($g = 120 = 360/3$), `#296 d4^4 a3 a1^6` ($g = 144 = 2160/\binom{6}{2}$), `#297 d4^4 a1^9` ($g = 432 = |\mathrm{AGL}_2(\mathbb{F}_3)|$).
- **Lean 4.36 Upper-Bound Engine (~120 LOC):**
  1. For $\mathcal{H}_6$ (`[6, 3, 4]_4` MDS code): every coordinate permutation $\sigma \in S_6$ ($720$ choices) uniquely fixes the $\mathbb{F}_4$-semilinear scalings on all 6 coordinates up to a single global scalar in $\mathbb{F}_4^\times$ (order 3), giving $|\mathrm{MonAut}(\mathcal{H}_6)| \le 3 \cdot 720 = 2{,}160$ (`720` permutations $\times$ tiny linear check by `decide`).
  2. `#19 D4^6` adds the $4^3 = 64$ hexacode translations; `#294` drops translations; `#295`, `#288`, `#296` restrict to 1-point (`2160/6 = 360`), 1-point+fixed-scalar (`120`), and 2-point setwise (`2160/15 = 144`) stabilizers of $\mathcal{H}_6$. *(Note: `#288` has $|\mathrm{Aut}| = 1.87\times 10^6$.)*
  3. `#297 d4^4 a1^9`: the 9 $a_1$ vertices form the affine plane $\mathbb{F}_3^2$ (12 affine lines of 3 points grouped into 4 parallel classes indexed by the 4 $d_4$ components and their 3 leaves). Fixing an affine frame of 3 non-collinear points in $\mathbb{F}_3^2$ has `9 * 8 * 6 = 432` choices and uniquely determines the action on all 9 $a_1$'s and all 4 $d_4$'s!

### Group V — Direct Small-Quotient Glue Codes (2 deep orbits)
- **Orbits:** `#18 A5^4 D4` ($g = 72 \cdot 2 \cdot 24 = 3{,}456$) and `#20 A4^6` ($g = 125 \cdot 2 \cdot 120 = 30{,}000$).
- **Lean 4.36 Upper-Bound Engine (~60 LOC):**
  - Quotienting out the component translation group $\prod A(R_i)$ (where the lattice intersection is the glue code $G_{\mathrm{glue}}$ of order $g_\infty = 72$ resp. $125$) reduces the finite automorphism search space from `1.19e7` / `7.20e8` down to **`2,304`** (`2^4 * 6 * 4!`) for `#18 A5^4 D4` and **`46,080`** (`2^6 * 6!`, or `240` using 3-coordinate basis determination on the $[6,3,4]_5$ MDS glue code) for `#20 A4^6` — directly `decide`-able in Lean 4.36!

---

## 3.4 Honest Data, Compute, & Effort Dependency Ledger for Wave 2 `4C-Lean`

| Component | Status in Hand Now | Missing External / Engineering Dependency for Wave 2 `4C-Lean` | Estimated Effort (Lean 4.36) |
|---|---|---|---|
| **Census metadata & exact-$\mathbb{Q}$ volume identity (`sum = 74613`)** | **IN HAND** (`mccullough_zenodo/data/leech_hole_census.json`, CC-BY-4.0) | None — directly `decide`-able in `< 10 ms`. | `< 1` day (~150 LOC) |
| **Pillar 1: Leech $\Lambda_{24}$ from $\mathcal{G}_{24}$ + $|\mathrm{Co}_0| \ge 8.315\times 10^{18}$** | **IN HAND** (self-contained Golay construction in `code/lattice.py` + `LEECH_VORONOI_MOMENTS.tex:275`) | Constructive proof of $|2^{12}:M_{24}| \ge 1.003\times 10^{12}$ + 4-orbit cross transitivity of Conway's involution $\zeta_T$ (`8,292,375` crosses). | ~3–5 days (~600 LOC) |
| **Pillar 2: 307 explicit hole coordinates + empty-sphere certificates** | **NOT IN ZENODO** (`README.txt:143`: McCullough does not redistribute Shimada's file) | Must obtain **Shimada's `newcompdataLeechHoles.txt`** (`844,388` bytes, SHA-256 `92062a8375cb2fdc31c50af1207ac0b6fd58d434e3cb3f1ebf2efc9281a8dcfa`, from Shimada's webpage or arXiv:1502.02099v3 source) — OR independently synthesize 307 representatives in Golay coordinates. Empty-sphere check per hole is cleanest in Lean via the branch-free **8,192 Golay-coset rounding lower bound** (or LLL/Fincke-Pohst certificate trees). | ~1–2 weeks (~1,500 LOC + sharded data files) |
| **Pillar 3a: 21 uncounted orbit upper bounds $g_0 \le g$** | **BLUEPRINT COMPLETE** (§3.3 above; 5 algebraic groups, zero heavy Mathlib group theory) | Extract explicit code/Steiner incidence witnesses from each of the 21 Shimada coordinate records. | ~5–7 days (~700 LOC) |
| **Pillar 3b: 286 small-orbit upper bounds $g_0 \le g$ + 4 distinctness pairs** | **ALGORITHM IN HAND** (`code/catalogue.py`; 4 pairs = only 104 bijections total) | Generate pruned backtracking / glue-quotient certificate trees for the 286 small orbits (avoiding raw `921,984`-node loops in the Lean kernel; glue quotient collapses `A6^4` to `384`). | ~4–6 days (~600 LOC + cert data) |
| **Pillar 4: Face recursion $\to$ exact $G(\Lambda_{24})$ & $\mu_0 \dots \mu_{100}$** | **DAG & EXACT $\mathbb{Q}$ IN HAND** (`code/face_recursion.py`, `24,334` nodes, `274,846` edges) | Formalize divergence-theorem face identity + check 1 step ($n=0, 1$) of exact rational DAG for $G(\Lambda_{24})$ and $\theta_6^{(2)}$ (feasible in Lean kernel via sharded rational certificates; full $n=0..100$ exact $\mathbb{Q}$ is large-bignum heavy, so CRT mod primes as in `flag_recursion.py` or bounded-precision dyadic intervals is preferred). | ~1–2 weeks (for $G(\Lambda_{24})$ & $\theta_6^{(2)}$) |
| **Pillar 5: Theorem 4C All-$p$ Upgrade (`(0, \infty)`)** | **Tier U `[4.28M, \infty)` & Tier C `(0, 300k]` PROVED** | **Honest kernel-compute bottleneck:** Formalizing Tier U `P_0 = 4,282,353` in Lean 4.36 is very clean (~1 week: 23 Niemeier exact $\mathbb{Q}$ + 50 ADE atoms + 60-bin dyadic $\mathcal{T}_{23}$). However, replaying **`2.14 million` steps** of a 24,334-node DAG directly inside Lean's pure kernel (`decide +kernel`, zero `native_decide`) is **computationally prohibitive** (~$5.9 \times 10^{11}$ edge ops). Closing `(0, 4.28M]` inside pure-kernel Lean requires either: (a) lowering Tier C $P_0$ drastically using a tighter census-backed asymptotic/Laplace tail (eliminating the $D_{25}$ floor bottleneck), OR (b) compressing the DAG transfer operator $T(n)$ / using verified matrix power-doubling on the dominant spectral block, OR (c) keeping the `(0, 4.28M]` bridge as a formally-specified verified-C / Frama-C / VST artifact while formalizing Pillars 1–4 + Tier U `[P_0, \infty)` in Lean 4.36. | Tier U $P_0$: ~1 week; Full `(0, P_0]` in pure kernel: needs algorithmic compression (a) or (b) |

---

## 3.5 Recommended Next Action for `4C-Lead`

1. **Immediate Phase C / Wrap-up (Optional, `< 5 min`):** Fix the 3 minor P2 items (`comp_report.md` Table 3.3 `E_tilde_lo` transcription at 5 rows, `face_rec_bridge_receipt.json` range label `[2.0, 300000.0]` vs combined `(0, 300000]`, and `load_dag` index bounds checks).
2. **Immediate Tier C All-$p$ Closure Option (`~28 min`, 1 CPU core, `< 20 MiB` RAM):** Running the already-verified, 0-FMA `./face_rec_iv dag_iv.bin 2141177 ...` closes **`(0, 4,282,354]`**, overlapping our unconditional Tier U **`[4,282,353, \infty)`** by `1.0` and delivering a **zero-gap, zero-MC, zero-SciPy Tier C proof of $\kappa_p(\Lambda_{24}) > 0$ for EVERY real $p \in (0, \infty)$**!
3. **Wave 2 `4C-Lean` Pivot:** Launch `4C-Lean` cleanly on **Pillars 1–4** (importing Shimada's `newcompdataLeechHoles.txt` with verified SHA-256 `92062a83...a8dcfa`, discharging all 21 uncounted orbit bounds via the 5 algebraic groups in §3.3, proving $|\mathrm{Co}_0| \ge 8.315\times 10^{18}$, upgrading both McCullough's exact $G(\Lambda_{24})$ and our Tier C census base to **Tier L** pure-kernel Lean 4.36 theorems), plus **Tier U `P_0 = 4,282,353`** in Lean 4.36.


---

# Part IV — Independent Verification of Tier-C DAG Inductive Tail (`P_0^DAG = 280,002`, Zero-Gap All-$p$ Closure)

Following `4C-Comp`'s Mission C2.3 closure ([dump_dag_state.c](scratch/thm_4c_leech_allp/dump_dag_state.c), [certify_dag_tail_iv.py](scratch/thm_4c_leech_allp/certify_dag_tail_iv.py), [dag_tail_receipt.json](scratch/thm_4c_leech_allp/dag_tail_receipt.json)), `4C-Verify` performed a full source, ARM64 disassembly, algebraic, and live 80-dps replay audit.

## 4.1 Disassembly & Hardware Rounding Audit (`dump_dag_state`)
- **Source check ([dump_dag_state.c](scratch/thm_4c_leech_allp/dump_dag_state.c)):** `#pragma STDC FENV_ACCESS ON`, exact linearity split (`term_lo/hi = 0` in `deep` mode, `b_lo/hi = 0` in `shallow` mode), zero subtractions in `noinline` `sweep_step`, `__asm__ volatile("" ::: "memory")` barriers around `fesetround`/`fegetround`, runtime `FE_DOWNWARD`/`FE_UPWARD` liveness (`1/3`) and non-FTZ (`DBL_TRUE_MIN * 0.5 == DBL_TRUE_MIN` under `FE_UPWARD`) self-test, and finiteness / nonnegativity / `U_lo <= U_hi` check on all `24,334` dumped states.
- **ARM64 disassembly (`objdump -d dump_dag_state`):**
  - **FMA instruction count** (`fmadd|fmsub|fnmadd|fnmsub|fmla|fmls|fmlal|fmlsl`): **`0`**.
  - Separate `noinline` `<_sweep_step>`, `<_set_round_checked>`, `<_verify_fenv_liveness>` symbols verified; `<_main>` strictly brackets every downward and upward `<_sweep_step>` call with `<_set_round_checked>` (zero FP hoisting).

## 4.2 First-Principles Verification of Rising-Factorial DAG Induction & Real-$p$ Hölder Tail
1. **Exact Rising-Factorial Scaling Identity:** With $P_d(n) := (n+1)(n+2)\cdots(n+d) = (n+d)!/n!$, $P_0(n) = 1$, we have identically $P_d(n) = (n+d)P_{d-1}(n)$ and $n\,P_{d-1}(n) = P_d(n-1)$. Using the verified grading $d_E = d_S - 1$ on all `274,846` edges and $b_S \ne 0 \implies d_S = 1$, multiplying $(2n + d_S)\widetilde{U}_S(n) = b_S + n s_S \widetilde{U}_S(n-1) + \sum_E c_{SE}\widetilde{U}_E(n)$ by $P_{d_S - 1}(n)$ converts $W_S(n) := P_{d_S}(n)\widetilde{U}_S(n)$ into the exact recurrence:
   $$\left(2 - \frac{d_S}{n + d_S}\right) W_S(n) = b_S + s_S\,W_S(n-1) + \sum_{d_E \ge 1} c_{SE}\,W_E(n) + \sum_{d_E = 0} c_{SE}\,\mathrm{term}_E\left(\frac{s_E}{2}\right)^n.$$
   **Verified.**
2. **Shallow Exponential Induction ($Z_S(n) := r_*^{-n} W_S^{\mathrm{sh}}(n) \le \overline{Z}_S$, $r_* = 9799/9800$):** Since $\max_{d_E=0} s_E = 9799/4900 = 2 r_*$, $(s_E/(2r_*))^n \le (s_E/(2r_*))^{N_0+1}$ for all $n \ge N_0 + 1$. With $\rho_{\mathrm{sh}, S} = 2 - \frac{d_S}{N_0 + 1 + d_S} - \frac{s_S}{r_*}$, `min_rho_sh_lo = +2.004573e-5 > 0` at $N_0 = 140{,}000$, closing the topological induction cleanly. **Verified.**
3. **4th-Order Deep Expansion ($W_S^{\mathrm{deep}}(n) = A_S + B_S/n + C_S/n^2 + D_S/n^3 + \Delta_S(n)$):** Independently verified the exact finite-difference identities (zero Taylor truncation error):
   - $\frac{d}{n+d}\Pi_S(n)$ yields exact residual $\frac{d D_S - d^2 C_S + d^3 B_S - d^4 A_S}{n^3(n+d)}$ (bounded in $n^4|\cdot|$ by $|\mathrm{alt}_S|$ since $\frac{n}{n+d} < 1$).
   - $\frac{1}{n-1} - (\frac{1}{n} + \frac{1}{n^2} + \frac{1}{n^3}) = \frac{1}{n^3(n-1)}$, $\frac{1}{(n-1)^2} - (\frac{1}{n^2} + \frac{2}{n^3}) = \frac{3n-2}{n^3(n-1)^2}$, and $\frac{1}{(n-1)^3} - \frac{1}{n^3} = \frac{3n^2 - 3n + 1}{n^3(n-1)^3}$; multiplying each by $n^4$ yields strictly decreasing functions of $n \ge N_0 + 1$ (`f1_iv`, `f2_iv`, `f3_iv`).
   - Exact cancellation of $n^0, n^{-1}, n^{-2}, n^{-3}$ reproduces lines 209–212 (`Ai, Bi, Ci, Di`) verbatim, and the 4th-order contraction denominator $\rho_S^{(4)} = \frac{1}{\eta_S} - \frac{d_S}{N_0+1+d_S} - s_S\bigl((\frac{N_0+1}{N_0})^4 - 1\bigr)$ has `min_rho4_lo = +1.669877e-4 > 0`. **Verified.**
4. **Continuous Real-$p$ Tail Hölder Bound ($\forall p \in [2k, 2k+2],\; k \ge N_0 + 1 \iff p \ge 280{,}002$):**
   - Exact rising-factorial prefactors satisfy $\frac{k+1}{k+25} < 1$, $\frac{k+24}{2k+26} = \frac{1}{2}\frac{k+24}{k+13} > \frac{1}{2}$, and $\frac{1}{2k+26}\frac{k+24}{k+1}\frac{P_{24}(k-1)}{P_{23}(k)} = \frac{1}{2}\frac{k^2+24k}{k^2+14k+13} > \frac{1}{2}$ for all $k \ge 2$.
   - Certified dominance checks (`b_a2/(N0+1) > b_top/N0`, same for `c, d`, plus `b_top*(N0+1)^3 > m_top`) guarantee $\psi_{a_2}(k) > \psi_{\mathrm{top}}(k-1) > \psi_{\mathrm{top}}(k) > 1$ and $\phi_{\mathrm{top}}^-(k) > 1$ for all $k \ge N_0 + 1$ (and $\phi_{\mathrm{top}}^+(k-1) > \psi_{\mathrm{top}}(k-1) > 1$ at $k - 1 = N_0$).
   - Every error bound (`eps_E_hi`, `eps_J1_hi`, `eps_J2a_hi`, `eps_J2b_hi`), lower factor (`lam_J_lo`), and final margin `M_tail_lo` rounds strictly in the conservative outward direction in 80-dps `mpmath.iv`. Since $p + 22 \le 2k + 24 < 2k + 26$, $\theta_6^{(p)} \ge \theta_6^{(\infty)}\lambda_J \ge 0.120732258 > 1/12$ also holds rigorously for all real $p \ge 280{,}002$. **Verified.**

## 4.3 Live 80-dps Replay & Zero-Gap Overlap Confirmation
Re-ran `python3 -B certify_dag_tail_iv.py` (exit `0`, `69.17 s`, single core, `scipy=False`, `numpy=False`):
- **Linearity cross-check at $n = 100{,}000$ ($p = 200{,}000$):** exact containment `U_deep_lo <= U_tot_hi` and `U_tot_lo <= U_deep_hi + U_sh_hi` PASSED.
- **Asymptotic limit check:** `6*A[a2]/(2*A[top]) = 0.12306305194176456198162189847766182` (`width = 8.35e-80`), matching exact $\theta_6^{(\infty)}$.
- **Certified tail margin ($\forall$ real $p \ge 280{,}002$):** **`M_true(p) >= +0.01930411246004076253499 > 0`** (`theta_6^(p) >= 0.12073225812722703434`).
- **Strict Zero-Gap Overlap:** `[280,002, 300,000]` (width **`19,998`**, $P_0^{\mathrm{DAG}} / p_{\mathrm{low}} = \mathbf{0.93334 < 1.0}$), uniting C1 `(0, 2]`, C2.2 `[2, 300,000]`, and C2.3 `[280,002, \infty)` into a **complete zero-gap, zero-MC, zero-SciPy Tier C proof of $\kappa_p(\Lambda_{24}) > 0$ for EVERY continuous real $p \in (0, \infty)$**!
- **Negative Controls (3/3 failed closed):** NC-1 (`N0 = 15,000`) failed closed at `shallow_contraction` (`-7.263e-6 <= 0`); NC-2 (`c6_scale = 1/2`) failed closed (`M_tail_lb = -0.038647 < 0`); NC-3 (`+10%` corrupted `U_deep_hi[top]`) failed closed (`M_tail_lb = -0.484899 < 0`).
- **Verdict:** **PASS — `0` P0, `0` P1** (same minor P2 metadata note as P2-2: `"bridge_range": [0.0, 300000.0]` is the union of C1 `(0, 2]` + C2.2 `[2, 300000]`). Furthermore, cutting the Tier-C asymptotic tail threshold `15.3x` (`4,282,353 -> 280,002`, `N_0 = 140,000`) directly shrinks the step count needed for any future pure-kernel `4C-Lean` all-$p$ closure by `15.3x`!
