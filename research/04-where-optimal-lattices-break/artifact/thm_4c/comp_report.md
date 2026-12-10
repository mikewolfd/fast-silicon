# 4C-Comp Engineering & Certification Report
**Role:** `4C-Comp` (80-dps `mpmath.iv` & Directed-Rounding C / SciPy-Free Engineer)  
**Scope:** Missions C1 & C2 for Theorem 4C (`Leech Lambda_24` all-$p$ bridge)  
**Environment:** Apple Silicon `arm64`, single-core CPU only (`0` GPU touch, `0` SciPy, `< 122 MiB` peak RAM for C1/C2.1/C2.2 and `<= 8.83 MiB` for `dump_dag_state`; `320.1 MiB` peak RSS / `310.4 MiB` peak memory footprint for 80-dps `certify_dag_tail_iv.py`, `0` swaps)

---

## Executive Summary

1. **Mission C1 (Zenodo Integrity + 80-dps Continuous `(0, 200+]` + SciPy-Free Gegenbauer Fix):**
   - Verified **22/22 SHA-256 hashes** (`CHECKSUMS.sha256`) and **4/4 archive MD5s** of McCullough's Zenodo record (`doi:10.5281/zenodo.23324990` / version `10.5281/zenodo.23324991`, CC-BY-4.0).
   - Certified $M_{\mathrm{1sh}}(p) > 0$ (hence $\kappa_p(\Lambda_{24}) > 0$) for **all continuous real $p \in (0, 200]$** in 80-dps outward-rounded `mpmath.iv` AND exact $\mathbb{Q}$ (`min M_1sh >= +0.072177970476807` on `[198, 200]`; `min kappa_p >= +0.01633270` on `[2, 200]`), plus `[200, 202]` (`M_1sh >= +0.071486950940949`) and an iterative Cauchy–Schwarz $R_{\mathrm{cov}}^2 = 2$ bootstrap reaching **`(0, 214]`** using only $\mu_0 \dots \mu_{100}$ (`0.21s`, `28.5 MiB` peak RAM).
   - Built a pure-NumPy/Python three-term Gegenbauer recurrence drop-in replacement for `certify_leech_59_80dps.py:821` (`ZERO` SciPy; `"scipy" not in sys.modules` asserted), matching the independent explicit $\mathbb{Q}$ hypergeometric sum to `2.914e-15` and cross-checking **all 5 closed-form 80-dps harmonic blocks (`0-12`, `0-16`, `12-12`, `12-16`, `16-16`)** against 40×36 2D Gauss–Legendre quadrature to **`max rel err = 2.180e-14 (< 1e-13)`** (`0.23s`, `31.0 MiB` peak RAM).

2. **Mission C2 (Exact $\mathbb{Q}$ $\theta_6^{(2n+2)}$ Extraction + Hardware-Directed-Rounding C Bridge to `p = 300,000`):**
   - Verified algebraically and in exact $\mathbb{Q}$ that McCullough's top face-recursion equation splits identically into norm-4 and norm-6 23D facet contributions:
     $$(24 + 2n)\, U_{\mathrm{top}}(n) = 4\, U_{a_1+a_1}(n) + 6\, U_{a_2}(n) = J_4(2n) + J_6(2n), \qquad \theta_6^{(2n+2)}(\Lambda_{24}) = \frac{6\, U_{a_2}(n)}{(24 + 2n)\, U_{\mathrm{top}}(n)}.$$
   - Computed exact rational $\theta_6^{(2n+2)}(\Lambda_{24})$, $J_6(2n)$, $M_{\mathrm{true}}(2n+2)$, and $\kappa_{2n+2}(\Lambda_{24})$ for all $n = 0 \dots 20$ ($p = 2, 4, \dots, 42$), matching `data/leech_moments.csv` identically in exact $\mathbb{Q}$ (`21.15s`, `121.3 MiB` peak RAM). In particular, the exact rational norm-6 pyramid volume fraction is (64 digits over 67 digits, lowest terms):
     $$\theta_6(\Lambda_{24}) = \theta_6^{(2)}(\Lambda_{24}) = \frac{5323254120527173693192751584957322152467991245554687460456203189}{1435236563124288467959092237346364790692301297271162368000000000000} = 0.0037089733200074495883\ldots$$
     agreeing with Paper #5's exact-CVP Monte Carlo (`0.003750 +/- 0.000112`) at **`+0.37 sigma`**.
   - Built a subtraction-free ARM64 hardware-directed-rounding C interval engine (`face_rec_iv.c`, `-O2 -frounding-math -fno-fast-math -ffp-contract=off`, `#pragma STDC FENV_ACCESS ON`, **`0` FMA instructions** verified by `objdump -d`, runtime `FE_DOWNWARD`/`FE_UPWARD` + `FTZ=0` self-tests).
   - Exported all 24,334 nodes and 274,846 edges with **exact-$\mathbb{Q}$ (`Fraction(lo) <= q <= Fraction(hi)`) + 80-dps `mpmath.iv`** outward binary64 enclosures (`dag_iv.bin`, `7.25 MB`).
   - Certified **$M_{\mathrm{true}}(p) > 0$ (hence $\kappa_p(\Lambda_{24}) > 0$) for EVERY continuous real $p \in [2, 300{,}000]$** via standalone `face_rec_iv` (`149,999 / 149,999` continuous intervals `[2k, 2k+2]` passed, `0` failures, `min M_true >= +0.040051301013335 > 0`, `126.4s` C runtime, `111.3 MiB` peak Python+C RSS, `0` swaps); combined with `(0, 2]` from Mission C1 (`certify_mccullough_cont_80dps.py`, and unconditionally Paper #4 Theorem 3(b)), this certifies **`(0, 300,000]`**.

3. **Mission C2.3 (HISTORIC ZERO-GAP ALL-$p \in (0, \infty)$ CLOSURE IN TIER C):**
   - By exact linearity of the positive face recursion ($\widetilde{U}_S = \widetilde{U}_S^{\mathrm{deep}} + \widetilde{U}_S^{\mathrm{sh}}$) and rising-factorial rescaling $W_S(n) = P_{d_S}(n)\,\widetilde{U}_S^{\mathrm{deep}}(n)$ ($P_d(n) = (n+1)\cdots(n+d)$), we proved a 100%-rigorous 80-dps `mpmath.iv` **4th-order deep + exponential shallow DAG induction** anchored at $N_0 = 140{,}000$ (using hardware-directed-rounding base states dumped by hardened `dump_dag_state.c`, `0` FMA, `8.83 MiB` peak RSS, with SHA-256 provenance recorded in `dag_tail_receipt.json`).
   - **Certified ALL continuous real $p \ge P_0^{\mathrm{DAG}} = 2 N_0 + 2 = 280{,}002$:**
     $$M_{\mathrm{true}}(p) \ge \mathbf{+0.01930411246004076 > 0}, \qquad \theta_6^{(p)}(\Lambda_{24}) \ge \mathbf{0.120732258127227 > \tfrac{1}{12}} \qquad \forall\text{ real } p \in [280{,}002, \infty).$$
   - **Strict Zero-Gap Overlap:** `(0, 2]` (C1) $\cup$ `[2, 300,000]` (C2.2) = `(0, 300,000]`, intersecting `[280,002, \infty)` (C2.3) on **`[280,002, 300,000]`** (overlap width **`19,998`**, $P_0^{\mathrm{DAG}} / p_{\mathrm{low}} = 0.93334 < 1.0$), certifying **$\kappa_p(\Lambda_{24}) > 0$ for EVERY continuous real $p \in (0, \infty)$** in Tier C!
   - **Key geometric findings:**
     - Exact single-shell zero crossing lies strictly in **`(692, 694)`**: $M_{\mathrm{1sh}}(692) \in [+4.308\times 10^{-5}, +4.308\times 10^{-5}] > 0$ and $M_{\mathrm{1sh}}(694) \in [-1.023\times 10^{-4}, -1.023\times 10^{-4}] < 0$.
     - **$\theta_6^{(p)}(\Lambda_{24})$ is non-monotonic!** Driven by the $D_{25}$ shallow-hole basin ($R_{\mathrm{sh}}^2 = 2 - 1/4900$, $\overline{\theta}_6(D_{25}) = 0.141147$), $\theta_6^{(p)}$ overshoots the deep-hole asymptote $\theta_6^{(\infty)} = 0.12306305$ near $p \approx 4{,}050$, peaks at **`theta_6 = 0.13974348` at `p = 40,084`**, and then descends smoothly back toward `0.12306305` (reaching `0.12473215` at `p = 300,000`).
     - Relative interval width peaks at `3.65e-11` around `p = 100,000` (during the $D_{25}$ shallow-hole transition) and then **shrinks and stabilizes at `~2.4e-11`** (`> 10.5` exact digits) once the constant deep-hole source $b_S$ dominates!

---

## Epistemic Dependency Tier Disclosure

> **STRICT TIER SEPARATION:** Every result derived from `data/leech_hole_census.json`, `data/leech_moments.csv`, or `code/face_recursion.py` (Missions C1.1, C1.2, C2.1, C2.2, C2.3) belongs to **Tier C (307-Hole-Census-Backed, Zero-MC)**.
>
> Per McCullough's Proposition 4 (`LEECH_VORONOI_MOMENTS.tex`, §6.3), completeness of the Borcherds–Conway–Queen / Shimada 307-hole census reduces rigorously to $|\mathrm{Co}_0| = 8{,}315{,}553{,}613{,}086{,}720{,}000$, Shimada's 307 explicit coordinate/empty-sphere records (including the 286 counted orbit stabilizers checked via `catalogue.py`), plus **21 uncounted orbit stabilizer upper bounds $g_0(P) \le g(P)$** (6 deep-hole orbits + 15 shallow-hole orbits, collectively covering $719/162792 \approx 0.44\%$ of $\mathbb{R}^{24}$). Discharging those 21 uncounted stabilizer upper bounds $g_0(P) \le g(P)$ in Lean 4 (`4C-Lean`) closes the **uncounted-stabilizer gap** in McCullough's Proposition 4 (leaving only $|\mathrm{Co}_0|$ and Shimada's 307 coordinate/empty-sphere checks in `catalogue.py` for full census completeness, and requiring Lean kernel verification of the recursion/tail bounds themselves if full pure-kernel **Tier L** discharge of Theorem 4C-II is sought).
>
> Mission C1.3 (`test_gegenbauer_scipy_free.py`) is **Tier U (Unconditional / Zero-Census)**: it depends only on the exact rational harmonic branching coefficients of Paper #4 and closed-form solid-harmonic integration.

**Zenodo Citation & Integrity:**
- Author: Jared McCullough (ORCID `0009-0000-7894-9345`), *"The radial moments of the Voronoi cell of the Leech lattice"*, October 2026.
- Concept DOI: `10.5281/zenodo.23324990` | Version DOI: `10.5281/zenodo.23324991` | License: `CC-BY-4.0`.
- Checksums: **22/22** extracted files verified against `CHECKSUMS.sha256` (`data/leech_moments.csv` SHA-256 `3c13f4b6...df1cf66`, `data/leech_hole_census.json` SHA-256 `d85ce83e...49a2d57`, `code/face_recursion.py` SHA-256 `1b0f430c...1324fc`) and **4/4** top-level Zenodo archives verified against API MD5 metadata.

---

## 1. Mission C1: Continuous Real-$p$ Certification on `(0, 200+]` & SciPy-Free Gegenbauer Fix

### 1.1 Exact Continuous Real-$p$ Proof from $\mu_0 \dots \mu_{100}$
Let $T = \|x\|_2^2$ on $\mathcal{V}(\Lambda_{24})$ ($\mathrm{Vol}(\mathcal{V}) = 1$, $0 \le T \le R_{\mathrm{cov}}^2 = 2$), and $E_q = \mathbb{E}[T^{q/2}]$ for all real $q > -24$.
1. By Hölder's inequality, $q \mapsto \log E_q$ is convex on $(-24, \infty)$, so its step-2 difference quotient $\frac{1}{2}\log(E_p/E_{p-2})$ is **monotonically non-decreasing** for all real $p > 0$. Therefore, on every interval $[2n, 2n+2]$ ($n = 0, \dots, 99$, with $(0, 2]$ for $n = 0$):
   $$\frac{E_p}{E_{p-2}} \le \frac{E_{2n+2}}{E_{2n}} = \frac{\mu_{n+1}}{\mu_n}.$$
   (At $n = 0$, this matches Paper #4's Chebyshev / Jensen–Lyapunov inequality $E_p \le E_2 E_{p-2}$.)
2. Since $a_{24,p} = \frac{48(p+22)}{25(p+24)} = \frac{48}{25}\left(1 - \frac{2}{p+24}\right)$ is strictly increasing on $(0, \infty)$:
   $$M_{\mathrm{1sh}}(p) = a_{24,p} - \frac{E_p}{E_{p-2}} \ge a_{24, 2n} - \frac{\mu_{n+1}}{\mu_n} \qquad \forall p \in [2n, 2n+2].$$
   We also cross-checked this against the piecewise-linear forward+backward secant kink refinement on every $[2n, 2n+2]$ ($n \ge 2$) in 80-dps `mpmath.iv`.
3. **Cauchy–Schwarz $R_{\mathrm{cov}}^2 = 2$ extension past $p = 200$:** Because $d\nu_k = (2 - T)T^{k-1}\,dx$ is a positive measure, Cauchy–Schwarz gives $(2\mu_k - \mu_{k+1})^2 \le (2\mu_{k-1} - \mu_k)(2\mu_{k+1} - \mu_{k+2})$. Setting $\delta_k = 2 - \mu_{k+1}/\mu_k$ (positive and non-increasing in $k$):
   $$\delta_{k+1} \ge \frac{\delta_k^2}{2 - \delta_k}\cdot\frac{2 - \delta_{k-1}}{\delta_{k-1}}.$$
   At $k = 99$, exact $\mu_{98}, \mu_{99}, \mu_{100}$ directly bound $\mu_{101}/\mu_{100} \le 1.83137019191619403$, certifying `[200, 202]` with $M_{\mathrm{1sh}} \ge +0.071486950940949$. Iterating with $\delta_{k-1} \le \delta_{99}$ extends single-shell continuous certification to **`(0, 214]`** (`M_1sh >= +0.0154965` on `[212, 214]`) using only $\mu_0 \dots \mu_{100}$.

| Interval | Method A lb (80-dps) | Method B Kink lb (80-dps) | $\kappa_p$ lb (80-dps) |
|---|---:|---:|---:|
| `(0, 2]` | `+0.18194278496879928962` | `+0.18194278496879928962` | $> 0\;\forall p > 0$ |
| `[2, 4]` | `+0.18174223330712794985` | `+0.18174223330712794985` | `+0.0163327000121245` |
| `[40, 42]` | `+0.15237006833078111992` | `+0.15305044211929231354` | `+9270.94908557002` |
| `[98, 100]` | `+0.11313715463493330331` | `+0.11332746487535313072` | `+315493786455.086` |
| `[198, 200]` | `+0.072177970476807154796` | `+0.07223586688517416436` | `+4.87277077599172e+24` |
| `[200, 202]` (CS) | `+0.07148695094094882396792729` | — | $> 0$ |
| `[212, 214]` (CS boot) | `+0.015496483243824270347` | — | $> 0$ |

**Negative Controls (C1):** All 4 failed closed: (NC-1) artificial threshold $a = 1.50$ gives `-0.078057` on `(0, 2]` and `-0.330525` on `[198, 200]`; (NC-2) pointwise $M_{\mathrm{1sh}}(2n)$ is strictly decreasing across all $n = 1 \dots 100$ (`0.194250 -> 0.072332`); (NC-3) $+5\%$ corrupted $\mu_{100}$ fails closed on `[198, 200]` (`-0.019348 < 0`); (NC-4) Cauchy–Schwarz bootstrap stops cleanly at `[214, 216]` (`-0.024677 <= 0`).

### 1.2 SciPy-Free Gegenbauer Fix (`test_gegenbauer_scipy_free.py`)
Replacing `from scipy.special import eval_gegenbauer` in `certify_leech_59_80dps.py:821` with the 12-line pure-NumPy/Python three-term recurrence `eval_gegenbauer_scipy_free(n, alpha, x)` eliminates the SciPy dependency completely (`"scipy" not in sys.modules` asserted):

| Block | 80-dps Closed-Form Midpoint | 40×36 2D Quadrature (SciPy-Free) | Rel. Error |
|---|---:|---:|---:|
| `0-12` | `+2.321905779061838e-08` | `+2.321905779061787e-08` | `2.180e-14` |
| `0-16` | `-2.292502081583812e-08` | `-2.292502081583829e-08` | `7.649e-15` |
| `12-12` | `+3.990497022893148e+00` | `+3.990497022893193e+00` | `1.113e-14` |
| `12-16` | `-5.888537108002919e+01` | `-5.888537108002993e+01` | `1.255e-14` |
| `16-16` | `+1.078696452463450e+03` | `+1.078696452463472e+03` | `2.108e-14` |

Unit check against the independent explicit rational closed-form sum: `max rel err = 2.914e-15`.

---

## 2. Mission C2.1: Exact $\mathbb{Q}$ Verification of $\theta_6^{(2n+2)}$ and $\kappa_{2n+2}$ (`n = 0..20`)

At the top vertex type $S_{\mathrm{top}} = ((\text{'a'}, 1),)$ ($d = 24, s = 0, \kappa = 1$), `face_recursion.build()` produces exactly two incoming facet links:
- $E_4 = ((\text{'a'}, 1), (\text{'a'}, 1))$ ($d = 23, s = 1 = \rho_4^2$, $\kappa = 2$, $c_{\mathrm{top}, E_4} = 4$): since $\kappa_{E_4} U_{E_4}(n) = \frac{1}{2}\sum_{v \in R_4} I_{F_v}(n)$, we have $4\, U_{E_4}(n) = \rho_4 \sum_{v \in R_4} \int_{F_v} \|x\|^{2n}\,d\mathcal{H}^{23} = J_4(2n)$.
- $E_6 = ((\text{'a'}, 2),)$ ($d = 23, s = 3/2 = \rho_6^2$, $\kappa = \sqrt{6}$, $c_{\mathrm{top}, E_6} = 6$): since $\kappa_{E_6} U_{E_6}(n) = \frac{1}{2}\sum_{v \in R_6} I_{F_v}(n)$, we have $6\, U_{E_6}(n) = \sqrt{3/2} \sum_{v \in R_6} \int_{F_v} \|x\|^{2n}\,d\mathcal{H}^{23} = J_6(2n)$.

Across all $n = 0 \dots 20$ ($p = 2, 4, \dots, 42$), `verify_theta6_exact_q.py` confirmed:
- $U_{\mathrm{top}}(n) = \mu_n$ identically in exact $\mathbb{Q}$ against `data/leech_moments.csv` (21/21).
- $(24 + 2n) U_{\mathrm{top}}(n) = J_4(2n) + J_6(2n)$ and the curvature bracket cancellation $a_{24,p}(1 + \tfrac{1}{2}\theta_6^{(p)})E_{p-2} - E_p = a_{24,p}E_{p-2} + \frac{24}{25(p+24)}J_6(p-2) - E_p$ identically in exact $\mathbb{Q}$ (21/21).

| $n$ | $p = 2n+2$ | Exact $\theta_6^{(p)}(\Lambda_{24})$ | PT-MCMC $\theta_6^{(p)}$ | $z(\theta_6)$ | Exact $M_{\mathrm{true}}(p)$ | Exact $\kappa_p(\Lambda_{24})$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2 | `0.003708973320` | `0.00334375` | `-1.21` | `0.1975371982` | `0.017892862160` |
| 4 | 10 | `0.004555042426` | `0.00450000` | `-0.15` | `0.1901445757` | `0.729765046451` |
| 9 | 20 | `0.005718682622` | `0.00559375` | `-0.19` | `0.1806385024` | `21.06758804447` |
| 14 | 30 | `0.006987777238` | `0.00703125` | `+0.08` | `0.1717590671` | `476.7162235517` |
| 20 | 42 | `0.008630237045` | `0.00884375` | `+0.32` | `0.1622222163` | `18212.40430026` |

(Full exact rational numerators/denominators for all $n = 0 \dots 20$ are recorded in `theta6_exact_q_receipt.json`.)

---

## 3. Mission C2.2: Hardware-Directed-Rounding C Face-Recursion Bridge to `p = 300,000`

### 3.1 Subtraction-Free Rescaled Recursion & Continuous Real-$p$ Bound
Setting $\widetilde{U}_S(n) := 2^{-n} U_S(n) > 0$, the face recursion becomes strictly positive with **zero subtractions**:
- Shallow holes ($d_S = 0$): $\widetilde{U}_S(0) = \mathrm{term}_S$, $\widetilde{U}_S(n) = (s_S / 2)\, \widetilde{U}_S(n-1)$.
- Proper faces ($d_S > 0$): $(d_S + 2n)\, \widetilde{U}_S(n) = b_S + n\, s_S\, \widetilde{U}_S(n-1) + \sum_{E} c_{SE}\, \widetilde{U}_E(n)$, where $d_S + 2n$ and $n$ are exact integers $< 2^{53}$ and every edge satisfies $e < i$ in topological order.

**Continuous real-$p$ lower bound on EVERY $[2k, 2k+2]$ ($k \ge 1$, ZERO monotonicity assumption on $\theta_6^{(p)}$!):**
Because both $q \mapsto \log E_q$ and $q \mapsto \log J_6(q)$ are convex (log-moment functions of positive measures on $\mathcal{V}$ and $\bigcup_{v \in R_6} F_v$), for every $p = 2k + 2t \in [2k, 2k+2]$ ($t \in [0, 1]$):
- Backward secant of $\log J_6$ from $[2k, 2k+2]$ at $q = 2k - 2 + 2t$: $\log J_6(q) \ge (2-t)\log J_6(2k) - (1-t)\log J_6(2k+2)$.
- Chord of $\log E$ on $[2k-2, 2k]$: $\log E_q \le (1-t)\log E_{2k-2} + t\log E_{2k}$.
- Subtracting yields a convex combination of two endpoints (in which $2^{2k}$ cancels identically!):
  $$\frac{J_6(p-2)}{E_{p-2}} \ge \min\left(\frac{\widetilde{J}_6(2k)}{\widetilde{E}_{2k}},\; \frac{\widetilde{J}_6(2k)}{\widetilde{J}_6(2k+2)}\cdot\frac{\widetilde{J}_6(2k)}{\widetilde{E}_{2k-2}}\right).$$
- Combining with $a_{24,p} \ge a_{24,2k}$, $\frac{24}{25(p+24)} \ge \frac{24}{25(2k+26)}$, and $\frac{E_p}{E_{p-2}} \le 2\,\frac{\widetilde{E}_{2k+2}}{\widetilde{E}_{2k}}$ gives:
  $$M_{\mathrm{true}}(p) \ge \frac{48(2k+22)}{25(2k+24)} + \frac{24}{25(2k+26)}\min\left(\frac{\widetilde{J}_6(2k)}{\widetilde{E}_{2k}},\;\frac{\widetilde{J}_6(2k)}{\widetilde{J}_6(2k+2)}\cdot\frac{\widetilde{J}_6(2k)}{\widetilde{E}_{2k-2}}\right) - 2\,\frac{\widetilde{E}_{2k+2}}{\widetilde{E}_{2k}} \qquad \forall p \in [2k, 2k+2].$$
  Crucially, computing $\widetilde{J}_6(2k)/\widetilde{J}_6(2k+2)$ and $\widetilde{J}_6(2k)/\widetilde{E}_{2k-2}$ **before** multiplying avoids squaring small numbers and keeps every intermediate factor $O(1)$–$O(k)$.

### 3.2 ARM64 Compiler, 0-FMA, FENV Liveness & Subnormal FTZ=0 Audit
- **Compile command:** `cc -O2 -frounding-math -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -o face_rec_iv face_rec_iv.c -lm` (`0` warnings).
- **Disassembly audit (`objdump -d` + `nm -u`):**
  - FMA instruction count (`fmadd|fmsub|fnmadd|fnmsub|fmla|fmls|fmlal|fmlsl`): **`0`**.
  - Separate `__attribute__((noinline))` functions `<_sweep_step>`, `<_cont_cert_down>`, `<_point_cert_down>`, `<_point_cert_up>`, `<_set_round_checked>` with `__asm__ volatile("" ::: "memory")` barriers bracketing every `fesetround` / `fegetround` check.
  - Inner loop of `_sweep_step` emits strictly scalar `fmul` + `fadd` + `fdiv`.
- **Runtime hardware self-test (fail-closed before step `n=0`):**
  - `FE_UPWARD(1/3) - FE_DOWNWARD(1/3) = 5.55111512312578270e-17` (exact 1 ULP).
  - `1.0 + 1e-17` and `1.0 - 1e-17` verify directional rounding for both addition and subtraction.
  - Subnormal non-FTZ check (`FPCR.FZ == 0`): `FE_DOWNWARD(DBL_TRUE_MIN * 0.5) == 0.0` and `FE_UPWARD(DBL_TRUE_MIN * 0.5) == 4.94065645841246544e-324 == DBL_TRUE_MIN` — proving soundness even when decaying shallow-hole states underflow to `0.0` (lo) / `DBL_TRUE_MIN` (hi).
- **DAG coefficient export (`dag_iv.bin`, `7,249,004` bytes):** Every single node (`24,334`) and edge (`274,846`, of which `4,684` are exact binary64 floats) verified via BOTH exact rational containment `Fraction(lo) <= q <= Fraction(hi)` and 80-dps `mpmath.iv`.

### 3.3 Exact-$\mathbb{Q}$ Cross-Checks, Milestones & Relative Interval Widths
- **Exact-$\mathbb{Q}$ Enclosure Check 1:** `Fraction(E_tilde_lo[n]) <= mu_n / 2^n <= Fraction(E_tilde_hi[n])` holds literally for **101 / 101** McCullough moments ($n = 0 \dots 100$; max rel width `3.121e-13`).
- **Exact-$\mathbb{Q}$ Enclosure Check 2:** Literal containment holds for **21 / 21** exact rational $J_6(2n)/2^n$ and $\theta_6^{(2n+2)}$ ($n = 0 \dots 20$, $p = 2 \dots 42$; max rel width on $J_6$: `8.555e-14`).
- **PT-MCMC Cross-Check 3:** Compared against all **25 rungs** in `leech_pt_allp_bridge.json` ($p \in [2, 10{,}000]$); exact $\theta_6^{(p)}$ tracks PT-MCMC closely across all 25 rungs (`|z(th6)| <= 2.361` everywhere, max at `p = 1,000`; note Paper #5's PT-MCMC table has a `-6.012 sigma` `M_true` discrepancy at `p = 260`, where exact `M_true = 0.095723` vs PT-MCMC `0.092478`).

| $p$ | $\theta_6^{(p)}$ lb | $M_{\mathrm{1sh}}(p)$ ub | $M_{\mathrm{true}}(p)$ lb | $M_{\mathrm{cont}}([p-2, p])$ lb | $\mathrm{rel\_width}(\widetilde{E})$ | $\mathrm{rel\_width}(\widetilde{J}_6)$ | $\widetilde{E}_{\mathrm{lo}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | `0.0334358619` | `+0.07233241` | `+0.1041442450` | `+0.1034212076` | `3.12e-13` | `3.13e-13` | `2.330e-06` |
| **692** | `0.0767905221` | **`+0.00004308`** | `+0.0735560644` | `+0.0732308730` | `1.21e-12` | `1.19e-12` | `8.814e-13` |
| **694** | `0.0768940191` | **`-0.00010230`** | `+0.0735103380` | `+0.0731858713` | `1.21e-12` | `1.20e-12` | `8.438e-13` |
| 1,000 | `0.0894812030` | `-0.01725843` | `+0.0684757503` | `+0.0682341866` | `1.77e-12` | `1.75e-12` | `2.437e-15` |
| 10,000 | `0.1329828868` | `-0.07094460` | `+0.0566934985` | `+0.0566663003` | `1.06e-11` | `1.06e-11` | `2.627e-36` |
| 40,000 | `0.1397433802` | `-0.07759174` | `+0.0565552037` | `+0.0565484832` | `2.66e-11` | `2.72e-11` | `5.637e-51` |
| *(peak 40,084)* | **`0.1397434758`** | — | — | — | — | — | — |
| 100,000 | `0.1335283802` | `-0.07902903` | `+0.0491556530` | `+0.0491532919` | **`3.50e-11`** | **`3.64e-11`** | `5.646e-61` |
| 200,000 | `0.1260885295` | `-0.07953062` | `+0.0415131540` | `+0.0415119948` | `2.61e-11` | `2.72e-11` | `1.818e-68` |
| **300,000** | **`0.1247321505`** | `-0.07968998` | **`+0.0400520859`** | **`+0.0400513010`** | `2.41e-11` | `2.49e-11` | `9.559e-73` |
| $\infty$ (exact) | `0.1230630519` | `-0.08000000` | `+0.0381405299` | — | — | — | — |

### 3.4 Deliberate Negative Controls (C2.2 — ALL 4 FAILED CLOSED)
1. **NC-1 (`--drop-j6`, single-shell only to `p = 1000`):** Fails closed starting at interval **`[692, 694]`** (`154` failed intervals up to `p = 1000`).
2. **NC-2 (`--a-scale 0.95`, 5% threshold reduction to `p = 2000`):** Fails closed starting at **`[242, 244]`** (`min M_cont_lo = -0.039040 < 0`).
3. **NC-3 (`--j6-scale 0.5`, halving $J_6$ so $\theta_6^{(\infty)} \approx 0.0615 < 1/12$ to `p = 10,000`):** Fails closed starting at **`[3938, 3940]`** (`min M_cont_lo = -0.007139 < 0`).
4. **NC-4 (1% downward perturbation on a top DAG edge):** Immediately caught by exact-$\mathbb{Q}$ $\mu_n$ enclosure check at **`n = 0`**.

---

## 4. Mission C2.3: DAG-Inductive Asymptotic Tail & Zero-Gap All-$p \in (0, \infty)$ Closure (Tier C)

*(Every inequality below is written out explicitly for line-by-line audit by `4C-Verify` and `4C-Ref`; all constants and inequalities are verified in 80-dps outward-rounded `mpmath.iv` by `certify_dag_tail_iv.py`.)*

### 4.1 Exact Linearity Split & Rising-Factorial Reduction
Verified structural DAG invariants on all 24,334 types / 274,846 edges:
- Every edge $E \to S$ satisfies $d_E = d_S - 1$ and $E < S$ (strict topological grading).
- Every nonzero deep-facet source $b_S$ satisfies $d_S = 1$ (384 deep-facet types).
- The 24,334 types partition into `280` shallow terminal holes ($d=0$, with $\max_{d_P=0} s_P = s_{D_{25}} = 2 - 1/4900 = 9799/4900$), `20,434` deep-reachable proper faces ($d \ge 1$), and `3,620` shallow-only proper faces ($d \ge 1$, where $\widetilde{U}_S^{\mathrm{deep}}(n) \equiv 0$).

By linearity of the nonnegative recursion, $\widetilde{U}_S(n) = \widetilde{U}_S^{\mathrm{deep}}(n) + \widetilde{U}_S^{\mathrm{sh}}(n)$ with both terms $\ge 0$:
- $\widetilde{U}^{\mathrm{deep}}$ sets $\mathrm{term}_P \equiv 0$ and keeps $b_S$;
- $\widetilde{U}^{\mathrm{sh}}$ sets $b_S \equiv 0$ and keeps $\mathrm{term}_P$.

Define the rising factorial $P_d(n) := \frac{(n+d)!}{n!} = \prod_{j=1}^d (n+j)$ ($P_0(n) = 1$). It satisfies the exact identities:
$$(d + 2n) P_{d-1}(n) = \left(2 - \frac{d}{n+d}\right) P_d(n), \qquad n\, P_{d-1}(n) = P_d(n-1).$$
Multiplying the $\widetilde{U}^{\mathrm{deep}}$ and $\widetilde{U}^{\mathrm{sh}}$ recurrences by $P_{d_S - 1}(n)$ (noting $P_{d_S - 1}(n) = 1$ whenever $d_S = 1$, which is the only level where $b_S \ne 0$ or $d_E = 0$ edges enter) eliminates **every** $(n/(n-1))^{d_S}$ factor identically:
1. **Deep part** $W_S(n) := P_{d_S}(n)\,\widetilde{U}_S^{\mathrm{deep}}(n)$ ($d_S \ge 1, n \ge 1$):
   $$\left(2 - \frac{d_S}{n + d_S}\right) W_S(n) = s_S\, W_S(n - 1) + \sum_{d_E \ge 1} c_{SE}\, W_E(n) + b_S. \tag{D}$$
2. **Shallow transient** $Z_S(n) := r_*^{-n}\, P_{d_S}(n)\,\widetilde{U}_S^{\mathrm{sh}}(n)$ with $r_* := \frac{9799}{9800} = \max_{d_P=0} \frac{s_P}{2}$ ($d_S \ge 1, n \ge 1$):
   $$\left(2 - \frac{d_S}{n + d_S}\right) Z_S(n) = \frac{s_S}{r_*}\, Z_S(n - 1) + \sum_{d_E \ge 1} c_{SE}\, Z_E(n) + \sum_{d_E = 0} c_{SE}\,\mathrm{term}_E\left(\frac{s_E}{2 r_*}\right)^n. \tag{S}$$

### 4.2 Base-State Extraction (`dump_dag_state.c`, $N_0 = 140{,}000$)
- Compiled with identical strict rounding flags (`0` FMA verified by `objdump -d`, `_fesetround`/`_fegetround` imported, full DAG header/CSR/topological/finiteness validation, explicit `fwrite` checks, and full runtime ARM64 `div`/`add`/`sub`/`mul` FENV + `FTZ=0` self-test passing).
- Shallow dump (`FE_UPWARD` only, `52.8s`, `8.69 MiB` peak RSS) and deep dump (`FE_DOWNWARD` + `FE_UPWARD`, `101.1s`, `8.83 MiB` peak RSS) executed to $N_0 = 140{,}000$; SHA-256 provenance digests of `dag_iv.bin`, `state_shallow_140k.bin`, and `state_deep_140k.bin` are recorded and cross-checked in `dag_tail_receipt.json`.
- **Exact linearity cross-check at $n = 100{,}000$ ($p = 200{,}000$) against `face_rec_samples.tsv` for BOTH `top` (`E_tilde`) AND `a2` (`J6_tilde = 6 * U[a2]`):**
  - `top` (`E_tilde`): `U_deep[top] = [1.816055923759e-68, 1.816055923801e-68]`, `U_sh_hi[top] = 2.261669e-71`, sum `= 1.81831759268e-68` vs C2.2 `E_tilde = [1.818317592636e-68, 1.818317592683e-68]`;
  - `a2` (`J6_tilde`): `6*U_deep[a2] = [4.579215199004e-64, 4.579215199114e-64]`, `6*U_sh_hi[a2] = 6.712919e-67`, sum `= 4.58592811803e-64` vs C2.2 `J6_tilde = [4.585928117929e-64, 4.585928118053e-64]`;
  - Both exact rational containment inequalities `U_deep_lo <= U_tot_hi` and `U_tot_lo <= U_deep_hi + U_sh_hi` verified in `certify_dag_tail_iv.py`!
- Every dumped binary64 float is lifted to an **exact rational point interval** via `Fraction(x)` in 80-dps `mpmath.iv`.

### 4.3 One-Pass Shallow-Hole Inductive Bound ($\overline{Z}_S$, ALL $n \ge N_0$)
For all $d_S \ge 1$ and $n \ge N_0 + 1$, $0 < s_E/(2 r_*) \le 1$ implies $(s_E/(2 r_*))^n \le (s_E/(2 r_*))^{N_0+1}$, and $2 - \frac{d_S}{n+d_S} \ge 2 - \frac{d_S}{N_0 + 1 + d_S}$.
Verify $\rho_S^{\mathrm{sh}}(N_0) := 2 - \frac{d_S}{N_0 + 1 + d_S} - \frac{s_S}{r_*} > 0$ at all 24,054 nodes (`min_rho_sh_lo = 2.00457e-5 > 0` at $N_0 = 140{,}000$). Defining in one bottom-up pass:
$$\overline{Z}_S := \max\left(r_*^{-N_0} P_{d_S}(N_0)\, U_{\mathrm{sh}}^{\mathrm{hi}}[S],\; \frac{\sum_{d_E = 0} c_{SE}\,\mathrm{term}_E\left(\frac{s_E}{2 r_*}\right)^{N_0 + 1} + \sum_{d_E \ge 1} c_{SE}\,\overline{Z}_E}{\rho_S^{\mathrm{sh}}(N_0)}\right)$$
proves by induction on $(n, i)$ that $0 \le P_{d_S}(n)\,\widetilde{U}_S^{\mathrm{sh}}(n) \le \overline{Z}_S\, r_*^n$ for **all** $n \ge N_0$ and all $d_S \ge 1$.
At $N_0 = 140{,}000$, this yields $\overline{Z}_{\mathrm{top}} r_*^{N_0} / A_{\mathrm{top}} \le 2.9125 \times 10^{-5}$ and $\overline{Z}_{a_2} r_*^{N_0} / A_{a_2} \le 3.5017 \times 10^{-5}$.

### 4.4 One-Pass 4th-Order Deep-Hole Inductive Envelope ($M_S^{(4)}$, ALL $n \ge N_0$)
For all 20,434 deep-reachable nodes, define exact asymptotic coefficients in topological order using $2 - s_S = 1/\eta_S$:
$$A_S = \eta_S\!\left(b_S + \sum c_{SE} A_E\right),\quad B_S = \eta_S\!\left(d_S A_S + \sum c_{SE} B_E\right),\quad C_S = \eta_S\!\left((s_S + d_S)B_S - d_S^2 A_S + \sum c_{SE} C_E\right),$$
$$D_S = \eta_S\!\left(s_S B_S + (2 s_S + d_S)C_S - d_S^2 B_S + d_S^3 A_S + \sum c_{SE} D_E\right).$$
*(80-dps verification: $\frac{6 A_{a_2}}{2 A_{\mathrm{top}}} = 0.12306305194176456198162189847766182\ldots$ with 80-dps interval width $8.35469 \times 10^{-80} < 10^{-75}$; `certify_dag_tail_iv.py` directly asserts exact-$\mathbb{Q}$ containment of $\theta_6^{(\infty)} = 775607743029880384086470706 / 6302523225223689273758408905$ inside the 80-dps `mpmath.iv` interval!)*

Writing $W_S(n) = A_S + \frac{B_S}{n} + \frac{C_S}{n^2} + \frac{D_S}{n^3} + \Delta_S(n)$ and applying the **exact** partial-fraction identities (for $n \ge 2$):
- $\frac{d}{n+d} = \frac{d}{n} - \frac{d^2}{n^2} + \frac{d^3}{n^3} - \frac{d^4}{n^3(n+d)}$,
- $\frac{1}{n-1} = \frac{1}{n} + \frac{1}{n^2} + \frac{1}{n^3} + \frac{1}{n^3(n-1)}$, $\quad \frac{1}{(n-1)^2} = \frac{1}{n^2} + \frac{2}{n^3} + \frac{3n-2}{n^3(n-1)^2}$, $\quad \frac{1}{(n-1)^3} = \frac{1}{n^3} + \frac{3n^2-3n+1}{n^3(n-1)^3}$,

all $O(1), O(n^{-1}), O(n^{-2}), O(n^{-3})$ terms cancel identically in (D), leaving the **exact residual equation**:
$$\left(2 - \frac{d_S}{n + d_S}\right)\Delta_S(n) = s_S\,\Delta_S(n - 1) + \sum_{d_E \ge 1} c_{SE}\,\Delta_E(n) + R_S^{(4)}(n),$$
$$R_S^{(4)}(n) := \frac{s_S B_S}{n^3(n-1)} + \frac{s_S C_S (3n-2)}{n^3(n-1)^2} + \frac{s_S D_S (3n^2-3n+1)}{n^3(n-1)^3} + \frac{d_S D_S - d_S^2 C_S + d_S^3 B_S - d_S^4 A_S}{n^3(n+d_S)}.$$
For all $n \ge N_0 + 1$, writing $u = n - 1 \ge N_0$: $\frac{n}{n-1} = 1 + \frac{1}{u}$, $\frac{n(3n-2)}{(n-1)^2} = 3 + \frac{4}{u} + \frac{1}{u^2}$, and $\frac{n(3n^2-3n+1)}{(n-1)^3} = 3 + \frac{6}{u} + \frac{4}{u^2} + \frac{1}{u^3}$ are all strictly decreasing in $n$, while $\frac{n}{n+d_S} < 1$, giving an explicit uniform bound $n^4 |R_S^{(4)}(n)| \le \bar{r}_S^{(4)}(N_0)$. Likewise,
$$\rho_S^{(4)}(N_0) := \frac{1}{\eta_S} - \frac{d_S}{N_0 + 1 + d_S} - s_S\left[\left(\frac{N_0 + 1}{N_0}\right)^4 - 1\right] \le 2 - \frac{d_S}{n + d_S} - s_S\left(\frac{n}{n-1}\right)^4 \qquad \forall\, n \ge N_0 + 1$$
is verified strictly positive across all 20,434 deep-reachable nodes (`min_rho4_lo = 1.66988e-4 > 0` at $N_0 = 140{,}000$). Defining in one bottom-up pass:
$$M_S^{(4)} := \max\left(N_0^4\, \bigl|\Delta_S(N_0)\bigr|^{\mathrm{hi}},\; \frac{\bar{r}_S^{(4)}(N_0) + \sum_{d_E \ge 1} c_{SE}\, M_E^{(4)}}{\rho_S^{(4)}(N_0)}\right)$$
proves by induction on $(n, i)$ that $|\Delta_S(n)| \le M_S^{(4)} / n^4$ for **all** $n \ge N_0$. At $N_0 = 140{,}000$: $M_{\mathrm{top}}^{(4)}/(N_0^4 A_{\mathrm{top}}) \le 0.0041318$ and $M_{a_2}^{(4)}/(N_0^4 A_{a_2}) \le 0.0049449$.

### 4.5 Single Finite Continuous All-Real-$p \ge 280{,}002$ Certificate & Zero-Gap Closure
Setting $\phi_S(k) := P_{d_S}(k)\,\widetilde{U}_S(k) / A_S$, normalized coefficients $b_S' = B_S/A_S, c_S' = C_S/A_S, d_S' = D_S/A_S, m_S' = M_S^{(4)}/A_S, z_S' = \overline{Z}_S/A_S$, and $\psi_S(k) := 1 + b_S'/k + c_S'/k^2 + d_S'/k^3$:
- Verified in 80-dps `mpmath.iv` at $N_0 = 140{,}000$:
  - $b_{a_2}'/(N_0+1) > b_{\mathrm{top}}'/N_0$, $c_{a_2}'/(N_0+1)^2 > c_{\mathrm{top}}'/N_0^2$, $d_{a_2}'/(N_0+1)^3 > d_{\mathrm{top}}'/N_0^3$ (hence $\psi_{a_2}(k) > \psi_{\mathrm{top}}(k-1) > \psi_{\mathrm{top}}(k) \ge 1$ for every $k \ge N_0 + 1$);
  - $b_{\mathrm{top}}'(N_0+1)^3 > m_{\mathrm{top}}'$ (hence $\phi_{\mathrm{top}}^-(k) > 1$ for every $k \ge N_0 + 1$).
- Substituting into the exact continuous real-$p$ inequality on $[2k, 2k+2]$ (Section 3.1) for every $k \ge N_0 + 1$ (covering ALL real $p \ge P_0^{\mathrm{DAG}} := 2 N_0 + 2 = 280{,}002$), using exact rising-factorial cancellations $\frac{P_{24}(k)}{P_{24}(k+1)} = \frac{k+1}{k+25} < 1$, $\frac{2(k+24)}{2k+26} > 1$, and $\frac{2k(k+24)}{(2k+26)(k+1)} > 1$ (for $k \ge 2$):
  - $\varepsilon_E = \frac{2 m_{\mathrm{top}}'}{(N_0+1)^4} + z_{\mathrm{top}}' r_*^{N_0+2} \le 0.00829257$,
  - $\varepsilon_{J1} = \frac{m_{a_2}' + m_{\mathrm{top}}'}{(N_0+1)^4} + z_{\mathrm{top}}' r_*^{N_0+1} \le 0.00910559$,
  - $\varepsilon_{J2a} = \frac{2 m_{a_2}'}{(N_0+1)^4} + z_{a_2}' r_*^{N_0+2} \le 0.00992449$, $\quad \varepsilon_{J2b} = \frac{m_{a_2}'}{(N_0+1)^4} + \frac{m_{\mathrm{top}}'}{N_0^4} + z_{\mathrm{top}}' r_*^{N_0} \le 0.00910571$,
  - $\lambda_J = \min(1 - \varepsilon_{J1},\; (1 - \varepsilon_{J2a})(1 - \varepsilon_{J2b})) \ge 0.981060165681244$.
- Therefore, for **EVERY continuous real $p \in [280{,}002, \infty)$**:
  $$M_{\mathrm{true}}(p) \ge \frac{48(2 N_0 + 24)}{25(2 N_0 + 26)} + \frac{24}{25}\,\theta_6^{(\infty)}\,\lambda_J - 2(1 + \varepsilon_E) \ge \mathbf{+0.01930411246004076 > 0}!$$
- **Combined Tier C Global Theorem:**
  - `(0, 300,000]` (Mission C1 + C2.2 directed-rounding C bridge): $M_{\mathrm{true}}(p) \ge +0.040051301013 > 0$ on `[2, 300,000]` and $> +0.18194278$ on `(0, 2]`.
  - `[280,002, \infty)` (Mission C2.3 80-dps DAG inductive tail): $M_{\mathrm{true}}(p) \ge +0.019304112460 > 0$.
  - **Overlap:** `[280,002, 300,000]` (width `19,998`, $P_0^{\mathrm{DAG}}/p_{\mathrm{low}} = 0.93334 < 1.0$) $\implies$ **$\kappa_p(\Lambda_{24}) > 0$ for EVERY continuous real $p \in (0, \infty)$** (Tier C, zero Monte Carlo, zero SciPy, zero gap!).

### 4.6 Deliberate Negative Controls (C2.3 — ALL 3 FAILED CLOSED)
1. **NC-1 (`N_0 = 15,000` too small):** Failed closed at `shallow_contraction` (`node 1303`, `min_rho_sh_lo = -7.263e-6 <= 0`).
2. **NC-2 (`c6_scale = 1/2` $\implies \theta_6^{(\infty)} \approx 0.0615 < 1/12$):** Failed closed (`M_true_tail_lb = -0.038647 < 0`).
3. **NC-3 (`+10%` corrupted base state `U_deep_hi[top]` at $N_0 = 140{,}000$):** Failed closed (`M_true_tail_lb = -0.484899 < 0`).

---

## 5. Resource Footprint & Deliverables Inventory

All files written strictly under `scratch/thm_4c_leech_allp/`:
- `certify_mccullough_cont_80dps.py` + `mccullough_cont_receipt.json` (`0.21s`, `28.5 MiB` peak RAM)
- `test_gegenbauer_scipy_free.py` (`0.23s`, `31.0 MiB` peak RAM)
- `verify_theta6_exact_q.py` + `theta6_exact_q_receipt.json` (`21.15s`, `121.3 MiB` peak RAM)
- `face_rec_iv.c` + `face_rec_iv` + `dag_iv.bin` + `run_face_rec_bridge.py` + `face_rec_samples.tsv` + `face_rec_bridge_receipt.json` (`160.3s` total / `126.4s` hardened C engine for `p in [2, 300,000]`, `111.3 MiB` peak RSS)
- `dump_dag_state.c` + `dump_dag_state` + `state_shallow_140k.bin` + `state_deep_140k.bin` (`52.8s`/`8.69 MiB` shallow + `101.1s`/`8.83 MiB` deep from hardened binary; SHA-256 digests recorded in `dag_tail_receipt.json`)
- `certify_dag_tail_iv.py` + `dag_tail_receipt.json` (`70.2s` total / `21.0s` production 80-dps induction + 3 NCs, `320.1 MiB` peak RSS / `310.4 MiB` peak memory footprint, `0` swaps)
- `comp_report.md` (this report)

**Hardware & Swap Audit:** Single CPU core, `0` GPU touch, `0` swaps across every single run; during Phase C remediation replay, host swap usage improved from `22180.56M used` down to `22140.56M used` (`-40.00 MiB` net swap delta).
