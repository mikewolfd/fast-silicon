# Theorem 4A — Exact Covering Radii, Dual-Engine Degree-12 Multi-Harmonic NSM Record, and Multi-Paradigm Complexity Barriers for $L_5$ and $L_5^{(x^5)}$ in $\mathbb{R}^{32}$

**Authors:** Theorem 4A Research Team (`4A-Alg`, `4A-Comp`, `4A-Fix`)  
**Frozen Verification Artifacts (Strictly Self-Contained — Zero Unfrozen Dependencies):**
- **Stage 0 — Pure-$\mathbb{Z}/\mathbb{Q}$ Zero-Float Algebraic Verifier:** [verify_l5_algebraic_stdlib.py](scratch/thm_4a_32d_zador/verify_l5_algebraic_stdlib.py) (`python3 -S -B`, zero third-party imports, AST-audited zero floats) $\to$ [verify_l5_algebraic_receipt.json](scratch/thm_4a_32d_zador/verify_l5_algebraic_receipt.json), [frozen_branching_q.json](scratch/thm_4a_32d_zador/frozen_branching_q.json)
- **Engine 1 — 55-dps Outward-Rounded `mpmath.iv` Certifier ($\ge 44$ Certified Digits, Zero-NumPy Replay):** [certify_l5_deg12_50dps.py](scratch/thm_4a_32d_zador/certify_l5_deg12_50dps.py), [frozen_witnesses_q.json](scratch/thm_4a_32d_zador/frozen_witnesses_q.json), [receipt_l5_deg12_50dps.json](scratch/thm_4a_32d_zador/receipt_l5_deg12_50dps.json)
- **Engine 2 — Hardware C `FE_UPWARD` 105-bit `dd_iv` & 53-bit `double` Certifier (Zero `libm` Transcendentals, Zero `mpmath`):** [prep_fe_upward_inputs.py](scratch/thm_4a_32d_zador/prep_fe_upward_inputs.py), [cert_l5_fe_upward.c](scratch/thm_4a_32d_zador/cert_l5_fe_upward.c), [receipt_l5_fe_upward.json](scratch/thm_4a_32d_zador/receipt_l5_fe_upward.json), [comp_fe_upward_report.md](scratch/thm_4a_32d_zador/comp_fe_upward_report.md)

> **Rigor Boundary:** Every theorem, inequality, and numerical bound proved in Sections 1–4.1 uses **zero Monte Carlo, zero uncertified numerical quadrature, and zero shell truncation**, verified by two fully independent outward-rounded interval engines on top of exact pure-$\mathbb{Z}/\mathbb{Q}$ (`Fraction`) algebra:
> 1. **Engine 1 (`certify_l5_deg12_50dps.py`):** 55-dps internal outward-rounded `mpmath.iv` arithmetic certifying **$\ge 44$ decimal digits** (`max Rayleigh width = 2.23e-45`, zero `numpy` in `--verify-only` mode).
> 2. **Engine 2 (`cert_l5_fe_upward.c`):** 105-bit hardware-directed-rounding double-double (`dd_iv`, `FE_UPWARD`/`FE_DOWNWARD`) arithmetic certifying **$\ge 19$ decimal digits** (`max Rayleigh denominator relative width = 2.79e-22`, zero `libm` transcendentals, zero `mpmath`), plus pure 53-bit IEEE-754 `double` `FE_UPWARD` with verified strict subset containment (`0 / 281,961` matrix mismatches).
>
> Every decimal upper bound printed in both frozen JSON receipts and in this document is strictly **rounded upward** (`>=` binary interval upper endpoint), and every lower bound is strictly **rounded downward** (`<=` binary interval lower endpoint). Non-theorem proxy models, harmonic-ladder extrapolations, and empirical Gate G1/G2 decoder screening from `4A-Comp` are strictly segregated in Section 4.2.

---

## 1. Algebraic Preliminaries: $C_{\mathrm{gold}}$, $C_{\mathrm{ns}}$, $L_5$, and $L_5^{(x^5)}$

Identify the 32 coordinates with $\mathbb{F}_{32} = \mathbb{F}_2[x]/(x^5 + x^2 + 1)$ via binary representation $i = \sum_{b=0}^4 i_b 2^b \leftrightarrow \sum_{b=0}^4 i_b x^b \in \mathbb{F}_{32}$, and let $\mathrm{Tr}: \mathbb{F}_{32} \to \mathbb{F}_2$ denote the absolute trace $\mathrm{Tr}(z) = \sum_{r=0}^4 z^{2^r}$. Define the two dual extended BCH / Kasami-type binary codes of length 32 and dimension 11:
$$C_{\mathrm{gold}}^\perp = \mathrm{span}_{\mathbb{F}_2}\!\left\{\mathbf{1},\; (\mathrm{Tr}(a z))_{z \in \mathbb{F}_{32}},\; (\mathrm{Tr}(a z^3))_{z \in \mathbb{F}_{32}} : a \in \mathbb{F}_{32}\right\},$$
$$C_{\mathrm{ns}}^\perp = \mathrm{span}_{\mathbb{F}_2}\!\left\{\mathbf{1},\; (\mathrm{Tr}(a z))_{z \in \mathbb{F}_{32}},\; (\mathrm{Tr}(a z^5))_{z \in \mathbb{F}_{32}} : a \in \mathbb{F}_{32}\right\},$$
and let $C_{\mathrm{gold}} = (C_{\mathrm{gold}}^\perp)^\perp = \mathrm{eBCH}[32, 21, 6]$ and $C_{\mathrm{ns}} = (C_{\mathrm{ns}}^\perp)^\perp = \mathrm{eBCH}_{\mathrm{ns}}[32, 11, 12]^\perp$.

**Proposition 1.1 (Exact Code & Lattice Invariants — Verified Pure $\mathbb{Z}$).**
1. Both $C_{\mathrm{gold}}^\perp$ and $C_{\mathrm{ns}}^\perp$ are doubly even, self-orthogonal $[32, 11, 12]$ binary codes strictly contained in $\mathrm{RM}(2, 5)$ with $\mathbf{1} \in C^\perp \subset \mathrm{RM}(2, 5) \subset C$, sharing the identical dual weight enumerator $\{0:1,\; 12:496,\; 16:1054,\; 20:496,\; 32:1\}$ and (by exact MacWilliams transform) the identical primal weight enumerator with $d_{\min}(C) = 6$ and $A_6(C) = 992$.
2. Define the integer lattices $L_5 = \Lambda(C_{\mathrm{gold}})$ and $L_5^{(x^5)} = \Lambda(C_{\mathrm{ns}})$ by
   $$\Lambda(C) := \left\{x \in \mathbb{Z}^{32} : \exists\, p \in \{0, 1\},\; x \equiv p\mathbf{1} \pmod 2,\; \frac{x - p\mathbf{1}}{2} \bmod 2 \in C,\; \sum_{i=1}^{32} x_i \equiv 0 \pmod 8\right\}.$$
   Then $\Lambda(C)$ is closed under addition (since $\mathbf{1} \in C$ and $\sum \mathbf{1} = 32 \equiv 0 \pmod 8$), has exact determinant
   $$\det(L_5) = \det\!\left(L_5^{(x^5)}\right) = 2^{43} = 8{,}796{,}093{,}022{,}208$$
   (verified directly by exact integer Hermite Normal Form in [verify_l5_algebraic_stdlib.py](scratch/thm_4a_32d_zador/verify_l5_algebraic_stdlib.py)), and unit-covolume squared-norm scaling factor $\alpha := \det(L)^{-2/32} = 2^{-43/16}$.
3. By the exact 4-term MacWilliams theta identity over the `2,048` codewords of $C^\perp$, $L_5$ and $L_5^{(x^5)}$ have identical theta series $\Theta_L(q) = \sum_{m \ge 0} N_{8m} q^{8m}$ through $\mathrm{norm}^2 = 128$, with minimal norm$^2 = 24$ ($\tau = N_{24} = 31{,}744$), second shell $N_{32} = 2{,}432{,}448$, packing radius $r_{\mathrm{pack,unit}}^2 = 6 \cdot 2^{-43/16}$, and all shells supported on $8\mathbb{Z}_{\ge 0}$.

*Proof.* Every assertion is re-derived from $\mathbb{F}_{32}$ and certified over exact integers in [verify_l5_algebraic_stdlib.py](scratch/thm_4a_32d_zador/verify_l5_algebraic_stdlib.py) ([verify_l5_algebraic_receipt.json](scratch/thm_4a_32d_zador/verify_l5_algebraic_receipt.json)). $\square$

---

## 2. Theorem 4A.1 — Exact Deterministic Covering-Radius Tightening

**Theorem 4A.1 (Sharp Construction $\mathrm{B}^+$ Covering-Radius Bounds).**
*Let $R_{\mathrm{cov,int}}^2(L) = \sup_{X \in \mathbb{R}^{32}} \min_{v \in L} \|X - v\|^2$ and $R_{\mathrm{cov,unit}}^2(L) = 2^{-43/16} R_{\mathrm{cov,int}}^2(L)$. Then:*
1. *(Elementary 5-Line Pure-$w \le 4$ Bound — Both Lattices):*
   $$R_{\mathrm{cov,int}}^2(L_5),\; R_{\mathrm{cov,int}}^2\!\left(L_5^{(x^5)}\right) \le 28 \quad\Longrightarrow\quad R_{\mathrm{cov,unit}}^2 \le 28 \cdot 2^{-43/16} < 4.34650235.$$
2. *(Sharpened $w \le 4 + w_5^{(\mathrm{ov}\le 1)}$ Bound — Pure-$\mathbb{Q}$ Certified):*
   $$R_{\mathrm{cov,int}}^2(L_5) \le \frac{272{,}762{,}386{,}987{,}063}{10^{13}} \le 27.27623870 \quad\Longrightarrow\quad R_{\mathrm{cov,unit}}^2(L_5) \le 4.2341512640,$$
   $$R_{\mathrm{cov,int}}^2\!\left(L_5^{(x^5)}\right) \le \frac{135{,}506{,}980{,}222{,}331}{5 \cdot 10^{12}} \le 27.10139605 \quad\Longrightarrow\quad R_{\mathrm{cov,unit}}^2\!\left(L_5^{(x^5)}\right) \le 4.2070100495,$$
   *slashing Paper #4's sublattice bound ($R_{\mathrm{cov,int}}^2 \le 48$, $R_{\mathrm{cov,unit}}^2 \le 7.45114688$) by **43.2%** ($L_5$) and **43.5%** ($L_5^{(x^5)}$).*

### Proof of Theorem 4A.1

**Step 1 (Reduction to $[-2, 2]^{32}$ and Two-Half Duality).**
For any $X \in \mathbb{R}^{32}$, let $k_i = \mathrm{round}(X_i / 4) \in \mathbb{Z}$ and set $X' = X - 4k \in [-2, 2]^{32}$. A vector $v \in \Lambda(C)$ satisfies $v' = v - 4k \in \Lambda(C) + 4\epsilon e_0$ where $\epsilon = (\sum_{i=1}^{32} k_i) \bmod 2 \in \{0, 1\}$, i.e., $v'$ obeys the exact same parity $p \in \{0, 1\}$ and mod-$4$ code membership $(v' - p\mathbf{1})/2 \bmod 2 \in C$, with $\sum v'_i \equiv 4\epsilon \pmod 8$. Because the proof below bounds the worst-case 4-parity ($\sum v'_i \equiv 0$ or $4 \pmod 8$), any upper bound on $[-2, 2]^{32}$ applies unconditionally to all $X \in \mathbb{R}^{32}$.

For each $p \in \{0, 1\}$ and each coordinate $i \in \{1, \dots, 32\}$, let $u_i^{(p)}$ be the nearest integer $\equiv p \pmod 2$ to $X'_i$, with residual distance $Z_i^{(p)} := |X'_i - u_i^{(p)}| \in [0, 1]$ and bit $b_i^{(p)} := ((u_i^{(p)} - p)/2) \bmod 2 \in \{0, 1\}$. For every $X'_i \in [-2, 2]$:
- $Z_i^{(1)} = |\,|X'_i| - 1\,|$ and $Z_i^{(0)} = \min(|X'_i|, 2 - |X'_i|) = 1 - |\,|X'_i| - 1\,|$, hence
  $$Z_i^{(0)} + Z_i^{(1)} = 1 \qquad \forall\, i = 1, \dots, 32.$$
- Therefore $\sum_{i=1}^{32} Z_i^{(0)} + \sum_{i=1}^{32} Z_i^{(1)} = 32$. Choose $p \in \{0, 1\}$ such that
  $$S := \sum_{i=1}^{32} Z_i^{(p)} \le 16.$$
  Writing $Z_i = Z_i^{(p)} \in [0, 1]$ and $Z_{\max} = \max_i Z_i \le 1$, we obtain
  $$Q := \sum_{i=1}^{32} Z_i^2 \le Z_{\max} \sum_{i=1}^{32} Z_i \le 16 Z_{\max} \le 16.$$

**Step 2 (Exact Coordinate Flip & Parity-Repair Cost Formulas).**
Fix this half $p$ and let $s = H b^{(p)} \in \mathbb{F}_2^{11}$ be the syndrome of $b^{(p)}$. To move coordinate $i$ to a valid integer $\equiv p \pmod 2$:
- Keeping bit $b_i$ unchanged has base squared error $Z_i^2$; flipping $4$-parity on an unflipped coordinate ($u_i \mapsto u_i \pm 4$, choosing the nearer direction) increases squared error by $(4 - Z_i)^2 - Z_i^2 = 16 - 8 Z_i$.
- Flipping bit $b_i \mapsto 1 - b_i$ ($u_i \mapsto u_i \pm 2$) has cheaper direction cost $(2 - Z_i)^2 - Z_i^2 = 4 - 4 Z_i$, and opposite-sign direction (which reverses $\sum v'_i \bmod 8$ relative to the cheaper flip) cost $(2 + Z_i)^2 - Z_i^2 = 4 + 4 Z_i$ — an exact parity-repair penalty of $+8 Z_i$.

Consequently, for any coset leader $L \subset \{1, \dots, 32\}$ of syndrome $s$ ($L \neq \emptyset$, with $|L| = w$ and sorted values $0 \le z_1 \le \dots \le z_w \le 1$), flipping all $i \in L$ via their cheaper $\pm 2$ shifts and (if the resulting $\sum v'_i \not\equiv 4\epsilon \pmod 8$) switching the single minimum-$Z$ coordinate $z_1$ to its opposite-sign $\pm 2$ shift yields a valid vector $v' \in \Lambda(C) + 4\epsilon e_0$ of total squared distance at most
$$E(L) \le Q + F_w(z_1, \dots, z_w), \qquad F_w(z_1, \dots, z_w) := 4w - 4 \sum_{r=1}^w z_r + 8 z_1.$$

**Step 3 (Exact Algebraic Cost Inequalities).**
- **Lemma 2.1 ($w = 3$).** For all $0 \le z_1 \le z_2 \le z_3$, writing $z_2 = z_1 + a, z_3 = z_1 + b$ ($a, b \ge 0$):
  $$3(z_2 + z_3 - z_1)^2 - (z_1^2 + z_2^2 + z_3^2) = 2 a^2 + 2 b^2 + 6 a b + 4 z_1 a + 4 z_1 b \ge 0,$$
  hence $F_3(z) = 12 - 4(z_2 + z_3 - z_1) \le 12 - \frac{4}{\sqrt{3}}\sqrt{z_1^2 + z_2^2 + z_3^2}$.
- **Lemma 2.2 ($w = 4$).** For all $0 \le z_1 \le z_2 \le z_3 \le z_4$, writing $z_r = z_1 + a_r$ ($r = 2, 3, 4$; $a_r \ge 0$, $S_a = a_2 + a_3 + a_4$):
  $$(z_2 + z_3 + z_4 - z_1)^2 - \sum_{r=1}^4 z_r^2 = (2 z_1 + S_a)^2 - \bigl(4 z_1^2 + 2 z_1 S_a + \sum_{r=2}^4 a_r^2\bigr) = 2 z_1 S_a + 2(a_2 a_3 + a_2 a_4 + a_3 a_4) \ge 0,$$
  hence $F_4(z) = 16 - 4(z_2 + z_3 + z_4 - z_1) \le 16 - 4\sqrt{\sum_{r=1}^4 z_r^2}$.
- **Lemma 2.3 ($w = 5$).** For all $0 \le z_1 \le \dots \le z_5 \le 1$, since $z_1 \le \frac{1}{5}\sum_{r=1}^5 z_r$ and $z_r \ge z_r^2$:
  $$F_5(z) = 20 - 4 \sum_{r=1}^5 z_r + 8 z_1 \le 20 - \frac{12}{5} \sum_{r=1}^5 z_r \le 20 - \frac{12}{5} \sum_{r=1}^5 z_r^2.$$

**Step 4 (Exact Syndrome Combinatorics & Case Exhaustion).**
Exhaustive enumeration over all `2,048` syndromes of both $C_{\mathrm{gold}}$ and $C_{\mathrm{ns}}$ in [verify_l5_algebraic_stdlib.py](scratch/thm_4a_32d_zador/verify_l5_algebraic_stdlib.py) certifies covering radius $\rho(C) = 4$ with identical coset-leader weight distribution $\{0:1,\; 1:32,\; 2:496,\; 3:992,\; 4:527\}$ and:
- **Case $w = 0$:** Take $L = \emptyset$. If 4-parity is wrong, repair the coordinate attaining $Z_{\max}$ by $\pm 4$:
  $$E \le Q + (16 - 8 Z_{\max}) \le 16 Z_{\max} + 16 - 8 Z_{\max} = 16 + 8 Z_{\max} \le 24.$$
- **Case $w = 1$:** Unique leader $L = \{i_0\}$ gives $E \le Q + 4 + 4 Z_{i_0} \le 16 + 8 = 24$.
- **Case $w = 2$:** Unique leader $L = \{i_1, i_2\}$ ($Z_{i_1} \le Z_{i_2}$) gives $E \le Q + 8 - 4(Z_{i_2} - Z_{i_1}) \le 16 + 8 = 24$.
- **Case $w = 4$:** Every single one of the `527` weight-4 cosets of **both** $C_{\mathrm{gold}}$ and $C_{\mathrm{ns}}$ possesses `40` weight-4 leaders in which **every coordinate $i \in \{1, \dots, 32\}$ has exact degree $5$** (while their maximum disjoint packings split sharply: $\{8: 527\}$ for $C_{\mathrm{gold}}$ vs $\{6: 496,\; 8: 31\}$ for $C_{\mathrm{ns}}$). Averaging $\sum_{i \in L} Z_i^2$ uniformly over all `40` leaders yields $\frac{1}{40}\sum_{L \in \mathcal{L}_4}\sum_{i \in L} Z_i^2 = \frac{5}{40} Q = Q/8$, so some $L \in \mathcal{L}_4$ satisfies $\sum_{i \in L} Z_i^2 \ge Q/8$. By Lemma 2.2,
  $$E \le Q + 16 - 4\sqrt{Q/8} = 16 + Q - \sqrt{2Q} \le 32 - 4\sqrt{2} < 26.34315$$
  (since $t \mapsto 16 + t^2 - \sqrt{2}\,t$ is convex on $t = \sqrt{Q} \in [0, 4]$ and attains its maximum at $t = 4$).
- **Case $w = 3$ (Part 1 — Pure $w \le 4$):** For any weight-3 leader $L$, $F_3(z) = 12 - 4(z_2 + z_3 - z_1) \le 12$, so $E \le Q + 12 \le 28$. Together with $w \in \{0, 1, 2, 4\} \le 26.35 < 28$, this immediately proves Part 1 ($R_{\mathrm{cov,int}}^2 \le 28$).
- **Case $w = 3$ (Part 2 — Sharpened $w_3 + w_5^{(\mathrm{ov}\le 1)}$ Pure-$\mathbb{Q}$ Bound):** Exhaustive verification across all `992` weight-3 cosets of both codes establishes:
  1. Every weight-3 coset has `5` **pairwise-disjoint** weight-3 leaders whose union $U_{15}$ has $|U_{15}| = 15$ (complement $V_{17}$, $|V_{17}| = 17$). Setting $q_1 = \sum_{i \in U_{15}} Z_i^2$ and $q_2 = \sum_{i \in V_{17}} Z_i^2$ ($q_1, q_2 \ge 0$, $q_1 + q_2 = Q \le 16$), some $L \in \mathcal{L}_3$ has $\sum_{i \in L} Z_i^2 \ge q_1 / 5$, so by Lemma 2.1,
     $$E \le q_1 + q_2 + 12 - \frac{4}{\sqrt{3}}\sqrt{\frac{q_1}{5}} \le 28 - 4\sqrt{\frac{q_1}{15}}.$$
  2. Assigning weight $w_0$ ($w_0 = 3/2$ for $C_{\mathrm{gold}}$, $w_0 = 5/3$ for $C_{\mathrm{ns}}$) to each weight-5 coset leader disjoint from $U_{15}$ (`ov = 0`) and weight $1$ to each weight-5 leader with $|L \cap U_{15}| = 1$ (`ov = 1`), every coordinate $i \in V_{17}$ across all `992/992` weight-3 cosets achieves weighted fractional coverage at least
     $$\alpha_{\mathrm{gold}} = \frac{15}{64} = 0.234375, \qquad \alpha_{\mathrm{ns}} = \frac{9}{37} \approx 0.243243.$$
     By Lemma 2.3 and weighted averaging over $\mathcal{L}_5^{(\mathrm{ov}\le 1)}$, there exists a weight-5 leader $L$ with $F_5(Z_L) \le 20 - \frac{12}{5}\alpha q_2$, so writing $a := \frac{12}{5}\alpha \in (0, 1)$,
     $$E \le 20 + q_1 + (1 - a) q_2 \le 20 + q_1 + (1 - a)(16 - q_1) = 36 - 16 a + a q_1.$$
  3. **Pure-$\mathbb{Q}$ (Zero-`sqrt`) Two-Case Certificate:** For any rational candidate $B \in [24, 28]$ satisfying $(32 - B)^2 \le 32$ (which certifies $w = 4 \le 32 - 4\sqrt{2} \le B$), set $q_1^* := \frac{15}{16}(28 - B)^2 \in \mathbb{Q}$. If $q_1^* \le 16$ and $36 - 16 a + a q_1^* \le B$, then:
     - Whenever $q_1 \ge q_1^*$, we have $4\sqrt{q_1/15} \ge 28 - B \implies E \le 28 - 4\sqrt{q_1/15} \le B$;
     - Whenever $q_1 \le q_1^*$, we have $E \le 36 - 16 a + a q_1 \le 36 - 16 a + a q_1^* \le B$.

  Exact `Fraction` verification in [verify_l5_algebraic_stdlib.py](scratch/thm_4a_32d_zador/verify_l5_algebraic_stdlib.py) certifies these inequalities with positive slack for $B_{\mathrm{gold}} = 272762386987063/10^{13}$ and $B_{\mathrm{ns}} = 135506980222331/(5 \cdot 10^{12})$, and 55-dps outward-rounded scaling by $2^{-43/16}$ in [certify_l5_deg12_50dps.py](scratch/thm_4a_32d_zador/certify_l5_deg12_50dps.py) yields the unit-covolume bounds (`4.2341512639961876749` and `4.2070100494897212680`). $\square$

---

## 3. Theorem 4A.2 — Degree-12 Multi-Harmonic Isospectrality & Dual-Engine Deterministic NSM Record

### 3.1 Four Transitive Zonal Families & Exact Pure-$\mathbb{Q}$ All-Shell Branching

For an $\mathrm{Aut}(L)$-transitive finite set $\mathcal{F} \subset \mathbb{R}^{32}\setminus\{0\}$ of common norm$^2 = D_{\mathcal{F}}$, define the $\mathrm{Aut}(L)$-invariant solid harmonic of even degree $k$:
$$f_{\mathcal{F}, k}(y) := \frac{\|y\|^k}{|\mathcal{F}|} \sum_{u \in \mathcal{F}} P_k^{(32)}\!\left(\frac{y \cdot u}{\|y\|\,\|u\|}\right), \qquad P_k^{(32)}(t) := \frac{C_k^{(15)}(t)}{C_k^{(15)}(1)}.$$
We employ four $\mathrm{Aut}(L)$-transitive families (all aligned with or living inside the first two shells of both $L_5$ and $L_5^{(x^5)}$):
1. **Coordinate axes $E = \{\pm e_i\}$** (`64` vectors, $D_E = 1$): monomial harmonics `U4, U6, U8`.
2. **Minimal shell $R = R_{24}(L)$** (`31,744` vectors, $D_R = 24$, $\pm 2$ on $w_6(C)$ with odd minus signs): `Z6, Z8, Z10, Z12` (noting $Z_4 = \frac{8}{93}U_4$ and $\mathrm{span}\{U_6, Z_6\} = \mathrm{span}\{U_6, Q_6\} = H_6^{\mathrm{Aut}(L)}$).
3. **Dual-$C^\perp$ subshell $B = \{1 - 2h : h \in C^\perp\} \subset R_{32}(L)$** (`2,048` vectors, $D_B = 32$): `D8, D10, D12` (`D8` captures the $+5.93\sigma$ $Q_8$ mode on $R_{32}$).
4. **$4 D_{32}$-root subshell $A = \{(\pm 4, \pm 4, 0^{30})\} \subset R_{32}(L)$** (`1,984` vectors, scaled to $D_A = 2$): `A8, A10, A12` ($89.9\%$–$99.92\%$ orthogonal to $\{U, Z, D\}$, adding $+6.01\sigma, -13.37\sigma, +25.88\sigma$ orthogonal SNR on $R_{32}$).

By the $S^{31} \to S^{30}$ Gegenbauer addition theorem, for any pair $(f_1, f_2)$ of degrees $(k_1, k_2)$ and any lattice vector $v \neq 0$ with axis $\hat{v} = v / \|v\|$, averaging over the transverse sphere $S^{30} \perp \hat{v}$ gives the exact polynomial rotational contraction (for $y_1 = z_1 \hat{v} + \rho w$, $y_2 = z_2 \hat{v} + \rho w$):
$$\mathbb{E}_{w \in S^{30}}\!\left[f_1(y_1)\, f_2(y_2)\right] = \sum_{j=0}^{\min(k_1, k_2)} \gamma_j^{(f_1, f_2)}(\hat{v})\, Q_{k_1, j}(z_1, \rho^2)\, Q_{k_2, j}(z_2, \rho^2)\, \rho^{2j},$$
where $Q_{k, j}(z, u) := (z^2 + u)^{(k-j)/2} C_{k-j}^{(15+j)}(z/\sqrt{z^2 + u}) \in \mathbb{Q}[z, u]$ is a polynomial with exact rational coefficients, and $\gamma_j^{(f_1, f_2)}(\hat{v})$ is a polynomial in $(u_1\cdot\hat{v},\, u_2\cdot\hat{v},\, u_1\cdot u_2)$ averaged over $(u_1, u_2) \in \mathcal{F}_1 \times \mathcal{F}_2$. Summing over any lattice shell $R_{8m}(L)$ yields the exact shell branching coefficient
$$\Gamma_j^{(f_1, f_2)}(8m) := \sum_{v \in R_{8m}(L)} \gamma_j^{(f_1, f_2)}(\hat{v}) \in \mathbb{Q}.$$

**Theorem 4A.2 (Exact Degree-12 Isospectrality & Dual-Engine Deterministic NSM Record).**
1. *(Exact Pure-$\mathbb{Q}$ Degree-12 Isospectrality):* Across all **13 harmonics** $\{U_4, U_6, Z_6, U_8, Z_8, D_8, A_8, Z_{10}, D_{10}, A_{10}, Z_{12}, D_{12}, A_{12}\}$, all `91` unordered pairs, and all `14` shells $\mathrm{norm}^2 \in \{24, 32, \dots, 128\}$, the exact rational $S^{31}$ inner products $\langle f_1, f_2 \rangle_{S^{31}}$, exact shell sums $\sum_{v \in R_{8m}} f(\hat{v})$, and exact rotational branching tensors $\Gamma_j^{(f_1, f_2)}(8m) \in \mathbb{Q}$ of $L_5$ and $L_5^{(x^5)}$ are **identically equal over $\mathbb{Q}$**.
2. *(Certified Dual-Engine Deterministic NSM Upper Bounds — Zero MC, Zero Uncertified Quadrature, Zero Shell Truncation):*
   - **Engine 2 — Hardware C `FE_UPWARD` (105-bit `dd_iv`, all 13 harmonics, Fine Grid $G_r = 141, G_h = 30, \dim = 531$, zero `libm` transcendentals, zero `mpmath` — [receipt_l5_fe_upward.json](scratch/thm_4a_32d_zador/receipt_l5_fe_upward.json)):**
     $$G(L_5) \le \mathbf{0.066426148631} < 0.0664262 < G_{\mathrm{Zador}}(32) + 0.001,$$
     $$G\!\left(L_5^{(x^5)}\right) \le \mathbf{0.066426140442} < 0.0664262 < G_{\mathrm{Zador}}(32) + 0.001$$
     (exact 15-decimal outward-rounded receipt bounds `0.066426148630656` and `0.066426140441744`; pure `W2` alone with zero `W3_int` certifies $G(L_5) \le 0.066487703680$; using the elementary 5-line $R_{\mathrm{cov,int}}^2 \le 28$ certifies $G(L_5) \le 0.066426182445$). Pure 53-bit IEEE-754 `double` `FE_UPWARD` on the same `dim = 531` grid independently certifies $G(L_5) \le 0.066426150527$ and $G(L_5^{(x^5)}) \le 0.066426142338$ in `0.52s` with `0 / 281,961` strict subset containment mismatches (`M_dd ⊆ M_f64`).
   - **Engine 1 — 55-dps `mpmath.iv` ($\ge 44$ certified digits, 12 harmonics omitting `U8`, Sweet-Spot Grid $G_r = 79, G_h = 26, \dim = 391$, zero-`numpy` `--verify-only` replay — [receipt_l5_deg12_50dps.json](scratch/thm_4a_32d_zador/receipt_l5_deg12_50dps.json)):**
     $$G(L_5) \le \mathbf{0.066433037221854603638} < 0.066450 < G_{\mathrm{Zador}}(32) + 0.001,$$
     $$G\!\left(L_5^{(x^5)}\right) \le \mathbf{0.066433027252683125753} < 0.066450 < G_{\mathrm{Zador}}(32) + 0.001$$
     (44-digit outward-rounded UBs `0.066433037221854603637908902919305149273142401` and `0.066433027252683125752121166119479434591612498`; pure `W2` alone certifies $G(L_5) \le 0.066501746903820899431$).

| Engine & Precision | Grid & Harmonics | `G_ub(L_5)` (strict UB) | `G_ub(L_5^(x^5))` (strict UB) | Pure `W2` `G_ub(L_5)` | Gap vs $G_{\mathrm{Zador}}(32)$ |
|---|---|---:|---:|---:|---:|
| **Engine 2 (105-bit C `dd_iv` `FE_UPWARD`)** | Fine `G_r=141, G_h=30`, **ALL 13** (`dim=531`) | **`0.066426148631`** | **`0.066426140442`** | `0.066487703680` | `<= +0.00097372` |
| **Engine 2 (53-bit C `double` `FE_UPWARD`)** | Fine `G_r=141, G_h=30`, **ALL 13** (`dim=531`) | `0.066426150527` | `0.066426142338` | `0.066487705634` | `<= +0.00097372` |
| **Engine 1 (55-dps `mpmath.iv`, $\ge 44$ digits)** | Sweet-Spot `G_r=79, G_h=26`, 12 harm (`dim=391`) | **`0.066433037222`** | **`0.066433027253`** | `0.066501746904` | `<= +0.00098061` |
| **Engine 2 (105-bit C `dd_iv`, parity grid)** | Compact `G_r=71, G_h=22`, **ALL 13** (`dim=357`) | `0.066457778949` | `0.066457769109` | `0.066531901412` | `<= +0.00100535` |

In particular, **both** lattices are deterministically certified (with headline Engine 2 bounds; Engine 1 margins in parentheses) strictly below:
- Paper #4's proved bound (`0.0678486011`) by **`>= 0.00142245`** (`>= 0.00141556`), closing **`~56.1%`** (`~55.9%`) of Paper #4's gap to Paper #4's exact-CVP Monte Carlo estimate (`~0.065315`),
- Agrell–Allen's (2023) `0.06720` benchmark by **`>= 0.00077385`** (`>= 0.00076696`, i.e., `>= 1.15%`),
- The index-2 proper sublattice sphere-bound floor $2^{1/16} G(B_{32}) \ge 0.066485097442$ by **`>= 0.00005894`** (`>= 0.00005206`), and
- $G_{\mathrm{Zador}}(32) + 0.001 \approx 0.06645243$ by **`>= 0.00002628`** (`>= 0.00001939`).

### Proof of Theorem 4A.2

**Part 1 (Pure-$\mathbb{Q}$ Collapsed 4-Support-Block MacWilliams Branching).**
For each of the 10 unordered family pairs $(\mathcal{F}_1, \mathcal{F}_2)$ among $\{E, R, B, A\}$, $\mathrm{Aut}(L)$-transitivity fixes one representative $u_1 \in \mathcal{F}_1$ and decomposes $\mathcal{F}_2$ into $\mathrm{Stab}_{\mathrm{Aut}(L)}(u_1) \times \{\pm u_2\}$ orbits (e.g., `290` orbits on $R_{24} \times R_{24}$ collapsing into `8` block configurations). Every pair $(u_1, u_2)$ partitions the 32 coordinates into **4 support blocks** $(A_m, B_m, C_m^+, C_m^-)$ (encoding support membership and relative sign on $\mathrm{supp}(u_1) \cup \mathrm{supp}(u_2)$) **plus the complement block $D_m$** (coordinates outside both supports). The bivariate moments $\sum_{v \in R_{8m}(L)} (u_1 \cdot v)^a (u_2 \cdot v)^b$ are then computed over exact integers via the 4-term MacWilliams dual expansion over the `2,048` codewords of $C^\perp$ (using exact dual complex summation for Term 2 whenever $|S| > 14$, and exact primal nullspace summation when $|S| \le 14$) with sparse $q$-polynomial arithmetic truncated only at $q^{128}$.

Running [verify_l5_algebraic_stdlib.py](scratch/thm_4a_32d_zador/verify_l5_algebraic_stdlib.py) independently for $C_{\mathrm{gold}}$ and $C_{\mathrm{ns}}$ certifies over exact $\mathbb{Z}/\mathbb{Q}$:
- Exact $(0, 0)$ shell-count checks across all 10 family pairs $\times$ 14 shells,
- Exact rational Parseval identities $\sum_{j=0}^k \Gamma_j^{(f_1, f_2)}(8m)\,\|\psi_{k, j}\|^2 = N_{8m}(L)\,\langle f_1, f_2 \rangle_{S^{31}}$ and Cauchy–Schwarz PSD checks $(\Gamma_j^{(1,2)})^2 \le \Gamma_j^{(1,1)} \Gamma_j^{(2,2)}$ across all `91 × 14` shell-pairs for both lattices, and
- Exact bit-for-bit `Fraction` equality between $L_5$ and $L_5^{(x^5)}$ (`v0_gram_q`, `shell_means_q`, `Gamma_q`), written to [frozen_branching_q.json](scratch/thm_4a_32d_zador/frozen_branching_q.json).
(Independent Phase-B verification additionally cross-checked all `31,744` explicit primal vectors of $R_{24}$ and all `2,432,448` explicit vectors of $R_{32}$ for both $L_5$ and $L_5^{(x^5)}$ over exact $\mathbb{Z}/\mathbb{Q}$ with zero discrepancy.)

**Part 2 (Primal Multi-Harmonic Global Gram Matrix + `W3_int` + Exact Subtraction-Free BM Chord Integral — Two Independent Engines).**
Let $F_L(r) = \mathrm{Vol}(B(0, r) \cap \mathcal{V}(0))$ be the Voronoi radial CDF of unit-covolume $L \in \{L_5, L_5^{(x^5)}\}$. Since $F_L(r) = \int_{\mathbb{R}^{32}/L} \mathbf{1}_{\{\exists\, v \in L:\, \|y - v\| \le r\}}\,dy$, any measurable function $K_r: \mathbb{R}^{32} \to \mathbb{R}$ supported in $B(0, r)$ with $\mathbb{E}[S_K] = \int_{B(0, r)} K_r(y)\,dy > 0$ (where $S_K(y) := \sum_{v \in L} K_r(y - v)$) satisfies by Cauchy–Schwarz on $\mathbb{R}^{32}/L$:
$$F_L(r) = \mathbb{P}(S_K \neq 0) \ge \frac{(\mathbb{E}[S_K])^2}{\mathbb{E}[S_K^2]} = \frac{\bigl(\int_{B(0, r)} K_r(y)\,dy\bigr)^2}{\sum_{v \in L} \int_{B(0, r) \cap B(v, r)} K_r(y)\, K_r(y - v)\,dy}.$$
Take $K_r$ in the span of radial ball indicators $\phi_{0, a}(y) = \mathbf{1}_{B(0, r_a)}(y)$ ($r_a \le r$) and harmonic-weighted balls $\phi_{h, b}(y) = f_h(y)\,\mathbf{1}_{B(0, \rho_b)}(y)$ ($\rho_b \le r$, strictly verified via exact rational $t_{h,b} \le t_{r,k}$ in Engine 1 and interval $t_{h,b}^{\mathrm{hi}} \le t_{r,k}^{\mathrm{lo}}$ in Engine 2).

1. **Zero-Quadrature Exact Cap Integrals:** For every active pair $(r_a, r_b)$ and every shell $R_{8m}(L)$ with $d = \sqrt{8m\,\alpha} < r_a + r_b$, the two-ball intersection splits along the radical hyperplane $x_{\mathrm{mid}} = (d^2 + r_a^2 - r_b^2)/(2d)$ into two spherical caps with normalized heights $c_a = x_{\mathrm{mid}}/r_a$ and $c_b = (d - x_{\mathrm{mid}})/r_b$. On both grids ($t \in [t_{\mathrm{pack}}, 13/4]$), only shells with $\mathrm{norm}^2 \in \{24, 32, 40, 48, 56, 64, 72, 80\}$ are active for harmonic overlaps (and zero truncation up to $2 R_{\mathrm{cov,ub}}$ is asserted explicitly at runtime: $d_{\mathrm{lo}}(128) > 2 R_{\mathrm{cov,hi}}$). Each monomial cap integral reduces in closed form to the strictly-positive table
   $$J[p][M] = \int_c^1 t^p (1 - t^2)^{M + 1/2}\,dt \qquad (M = 15 + q,\; 0 \le q \le 12,\; 0 \le p \le 24 - 2q),$$
   evaluated with zero cancellation via strictly-positive hypergeometric series with exact geometric remainder enclosure for larger $c$ and Wallis/$\arcsin$ recurrences for smaller $c$ (and strictly-positive upward recursion in $p$ with zero subtractions).
2. **Engine 1 (`certify_l5_deg12_50dps.py`, 55-dps `mpmath.iv`, `dim = 391`, 12 harmonics):** On load, re-verifies exact pure-$\mathbb{Q}$ Parseval, block-SPD, $j$-by-$j$ PSD, and shell-mean Cauchy–Schwarz on [frozen_branching_q.json](scratch/thm_4a_32d_zador/frozen_branching_q.json) (`0.10s`, zero `numpy`), asserts strict monotonicity of `ts_r_q`, `ts_h_q`, and exact `ts_r_q[0] > t_pack`, and evaluates the frozen rational Rayleigh witness vectors $w_k \in \mathbb{Q}^{m_k}$ ([frozen_witnesses_q.json](scratch/thm_4a_32d_zador/frozen_witnesses_q.json)) strictly in 55-dps `mpmath.iv` (zero interval matrix inversion, `max Rayleigh width = 2.23e-45`, asserting `lo(rq_iv) <= 1`). On the 25 low-radius nodes where exact closed-form `W3_int` ($M_{\mathrm{bins}} = 32$) exceeds `W2`, it takes $\max(F_{\mathrm{W2,lb}}, F_{\mathrm{W3,lb}})$.
3. **Engine 2 (`prep_fe_upward_inputs.py` + `cert_l5_fe_upward.c`, hardware `FE_UPWARD` 105-bit `dd_iv` & 53-bit `double`, `dim = 531`, ALL 13 harmonics):**
   - [prep_fe_upward_inputs.py](scratch/thm_4a_32d_zador/prep_fe_upward_inputs.py) reads strictly from frozen [frozen_branching_q.json](scratch/thm_4a_32d_zador/frozen_branching_q.json) and [verify_l5_algebraic_receipt.json](scratch/thm_4a_32d_zador/verify_l5_algebraic_receipt.json), re-verifies exact-$\mathbb{Q}$ Parseval/PSD, and outward-rounds every polynomial coefficient to `dd_iv` using exact `Fraction.from_float` assertions (`lo_hi + lo_lo <= q <= hi_hi + hi_lo`).
   - [cert_l5_fe_upward.c](scratch/thm_4a_32d_zador/cert_l5_fe_upward.c) (compiled with `clang -O3 -Wall -Wextra -Werror -frounding-math -fno-fast-math -ffp-contract=off`, 0 warnings) runs a mandatory hardware FPCR self-test (scalar `+,-,*,/`, `fma`, and AArch64 NEON), self-certifies $\pi$ via Machin's formula (`width <= 2.32e-30`) and $\alpha = 2^{-43/16}$ via 4 nested AM-GM square roots verified by 4 squarings enclosing exact `ldexp(1.0, -43)` (`width <= 3.08e-32`), verifies exact load-time 105-bit `dd_iv` block-Cholesky SPD of `v0_gram`, $S^{31}$-orthogonality of all `14 × 13` `m0h` polynomials, and all `14 × 91 = 1,274` exact $S^{31}$ Parseval identities $\mathbb{E}_{S^{31}}[P_{i_1,i_2}^{(n_2)}(z,z,1-z^2)] = N_{n_2}\langle f_{i_1}, f_{i_2}\rangle_{S^{31}}$, builds `M_global` and `W3_int` ($M_{\mathrm{bins}} = 64$) in both 105-bit `dd_iv` and independent 53-bit `double` `FE_UPWARD`, and verifies strict subset containment `M_dd ⊆ M_f64` across all `281,961 / 281,961` matrix entries (`0` mismatches). All receipt decimals are formatted while `FE_UPWARD` is active via exact integer-digit `ceil`/`floor` with runtime `dd_t` self-checks.
   - **Cross-Engine Parity:** Independent 1-to-1 evaluation of the shared `compact_ALL13` (`dim = 357`) grid in 55-dps `mpmath.iv` vs 105-bit hardware C `FE_UPWARD` agrees to **`3.13e-16`** on `G_W2_only_L5_chord_ub`.
4. **Brunn–Minkowski Concavity & Exact Subtraction-Free Beta-Chord Integration:** Since the Voronoi cell $\mathcal{V}(0)$ is convex, by the Brunn–Minkowski theorem $g(r) := F_L(r)^{1/32}$ is concave on $[0, R_{\mathrm{cov,ub}}]$ with $g(R_{\mathrm{cov,ub}}) = 1$ (as $R_{\mathrm{cov,ub}} \ge R_{\mathrm{cov,unit}}(L)$ by Theorem 4A.1). Taking the verified outward-rounded upper concave hull gives lower bounds $g_k \le g(r_k)$ (using 5 nested AM-GM lower square roots in C, zero `pow`/`log`/`exp`). On every grid interval $[r_a, r_b]$ (and on the tail $[r_{\mathrm{end}}, R_{\mathrm{cov,ub}}]$ with $g(R_{\mathrm{cov,ub}}) = 1$), concavity gives $F_L(r_a + s\,\Delta r) \ge ((1 - s) g_a + s g_b)^{32}$ for all $s \in [0, 1]$, which integrates **exactly in closed form with zero subtractions**:
   $$\int_{r_a}^{r_b} F_L(r)\,2r\,dr \ge 2\,\Delta r \left(\frac{r_a}{33}\sum_{j=0}^{32} g_a^j g_b^{32-j} + \frac{\Delta r}{33 \cdot 34}\sum_{j=0}^{32}(33 - j)\,g_a^j g_b^{32-j}\right).$$
   Combining the exact analytic $[0, r_{\mathrm{pack}}^2]$ integral $I_0 = r_{\mathrm{pack}}^2 - V_{32} r_{\mathrm{pack}}^{34}/17$ with the verified chord sum and exact BM chord tail ($I_{\mathrm{tail}}/32 \le 3.03 \times 10^{-7}$ in Engine 2; $\le 3.69 \times 10^{-7}$ in Engine 1) inside $G(L) = \frac{1}{32}\int_0^{R_{\mathrm{cov,ub}}^2} (1 - F_L(\sqrt{t}))\,dt$ proves every bound in [receipt_l5_fe_upward.json](scratch/thm_4a_32d_zador/receipt_l5_fe_upward.json) and [receipt_l5_deg12_50dps.json](scratch/thm_4a_32d_zador/receipt_l5_deg12_50dps.json). $\square$

---

## 4. Multi-Paradigm Complexity Barriers Against Breaking $G_{\mathrm{Zador}}(32)$

### 4.1 Theorem 4A.3 — Unconditional Zero-MC Proved Barriers (Pure $\mathbb{Z}/\mathbb{Q}$ & 55-dps `mpmath.iv`)

**Theorem 4A.3 (Unconditional Structural Barriers for $L_5$ and $L_5^{(x^5)}$).**
*Let $L \in \{L_5, L_5^{(x^5)}\}$ and $G_{\mathrm{Zador}}(32) = \frac{\Gamma(17)^{1/16}\,\Gamma(17/16)}{32\pi} \in [0.06545243179499842742458342,\; 0.06545243179499842742458343]$.*

1. **(Proper Sublattice Kill — Certified 55-dps):** For **every** proper full-rank sublattice $\Lambda' \subsetneq L$ (index $m = [L : \Lambda'] \ge 2$), the suboptimal decoder that quantizes to $\Lambda'$ has normalized second moment
   $$G_{\Lambda'}(L) := \frac{\mathbb{E}_{X \sim \mathcal{V}(\Lambda')}[\|X\|^2]}{32\,\det(L)^{2/32}} = m^{1/16} G(\Lambda') \ge 2^{1/16} G(B_{32}) \ge \mathbf{0.066485097442} > G_{\mathrm{Zador}}(32),$$
   exceeding $G_{\mathrm{Zador}}(32)$ by $> +0.001032$ (and strictly worse than both our certified Engine 2 upper bound `0.06642615` and Engine 1 upper bound `0.06643304` on $L$).
   *Proof.* By the sphere bound $G(\Lambda') \ge G(B_{32}) = \Gamma(17)^{1/16}/(34\pi)$ and $\det(\Lambda') = m\det(L)$, we have $G_{\Lambda'}(L) = m^{2/32} G(\Lambda') \ge 2^{1/16} G(B_{32})$, certified with strict downward decimal rounding in [certify_l5_deg12_50dps.py](scratch/thm_4a_32d_zador/certify_l5_deg12_50dps.py) (`>= 0.066485097442012900870`). $\square$

2. **(Universal Griesmer Trellis Lower Bound & 16+16 Sequential Projection-Fiber Kill — Proved Pure $\mathbb{Z}$ + 55-dps):**
   - *(a) Universal Trellis Bound:* For **every** coordinate permutation $\pi \in S_{32}$, the minimal trellis of $C \in \{C_{\mathrm{gold}}, C_{\mathrm{ns}}\}$ satisfies midpoint state complexity
     $$s_{16}(C; \pi) = s_{16}(C^\perp; \pi) \ge 9 \qquad (2^9 = 512\text{ states}).$$
     This bound is tight: the standard affine $\mathbb{F}_2^5$ hyperplane ordering attains $s_{16} = 9$ ($s_{\max} = 10$, yielding the tightest 16+16 half-sublattice $L_{16,\mathrm{past}}$ of $\det = 2^{27}$ and index $[L : L_{16,\mathrm{past}}^{\oplus 2}] = 2{,}048$), whereas the BCH cyclic ordering has $s_{16} = s_{\max} = 11$ (`2,048` states).
   - *(b) Universal 16+16 Sequential Projection-Fiber Kill:* For **every** $\binom{32}{16}$ coordinate partition $(A, B)$ of $\{1, \dots, 32\}$, **every** sequential 16+16 decoder that first quantizes $x_A \in \mathbb{R}^{16}$ in the projection lattice $\pi_A(L)$ and then quantizes $x_B \in \mathbb{R}^{16}$ in the resulting shifted fiber $L_{\mathrm{fut}}(B) + s(q_A)$ satisfies
     $$G_{\mathrm{seq}}(A, B) \ge \cosh\!\left(\frac{11 \ln 2}{16}\right) G(B_{16}) \ge \mathbf{0.074270930494} > G_{\mathrm{Zador}}(32).$$
   *Proof.* Since $C^\perp = [32, 11, 12]$ has minimum distance $12$, the Griesmer bound for a binary $[n, 2, 12]$ code is $N(2, 12) = 12 + \lceil 12/2 \rceil = 18 > 16$. Hence for every partition $(A, B)$ with $|A| = |B| = 16$, the shortened subcodes $C^\perp_{\mathrm{past}}(A)$ (supported in $A$) and $C^\perp_{\mathrm{fut}}(B)$ (supported in $B$) each have dimension $\le 1$. By Forney's trellis identity, $s_{16}(C^\perp) = 11 - \dim C^\perp_{\mathrm{past}}(A) - \dim C^\perp_{\mathrm{fut}}(B) \ge 9$. Moreover, $L_{\mathrm{fut}}(B) = L \cap (\{0\}^A \times \mathbb{R}^B)$ consists of even vectors with $(x_B/2) \bmod 2 \in C_{\mathrm{fut}}(B) = (\mathrm{proj}_B C^\perp)^\perp$ and $\sum x_{B,i} \equiv 0 \pmod 8$. Since $\mathrm{rank}(\mathrm{proj}_B C^\perp) = 11 - \dim C^\perp_{\mathrm{past}}(A) \ge 10$, we have $\dim C_{\mathrm{fut}}(B) \le 6$, so $\det(L_{\mathrm{fut}}(B)) = 2^{16} \cdot 2^{\mathrm{rank}(\mathrm{proj}_B C^\perp)} \cdot 2 \ge 2^{27}$ and by the exact sequence $0 \to L_{\mathrm{fut}}(B) \to L \to \pi_A(L) \to 0$, $\det(\pi_A(L)) = 2^{43} / \det(L_{\mathrm{fut}}(B)) \le 2^{16}$. Because $x_B \bmod L_{\mathrm{fut}}(B)$ is uniform on $\mathbb{R}^{16}/L_{\mathrm{fut}}(B)$ given $x_A$, the two 16D sphere bounds give
   $$G_{\mathrm{seq}} \ge \frac{16 G(B_{16})\bigl(\det(\pi_A(L))^{1/8} + \det(L_{\mathrm{fut}}(B))^{1/8}\bigr)}{32 \cdot 2^{43/16}} = G(B_{16})\cosh\!\left(\frac{(\log_2\det L_{\mathrm{fut}}(B) - 21.5)\ln 2}{8}\right) \ge \cosh\!\left(\frac{11 \ln 2}{16}\right) G(B_{16}),$$
   verified in [verify_l5_algebraic_stdlib.py](scratch/thm_4a_32d_zador/verify_l5_algebraic_stdlib.py) and certified strictly downward in [certify_l5_deg12_50dps.py](scratch/thm_4a_32d_zador/certify_l5_deg12_50dps.py) (`>= 0.074270930494947606496`). $\square$

3. **($\mathrm{Aut}(L)$-Symmetrization Dominance for Second-Moment `W2` Kernels):**
   For any measurable kernel $K \in L^2(B(0, r))$ with $\int_{B(0, r)} K(y)\,dy = c > 0$, let $\bar{K}(y) := \frac{1}{|\mathrm{Aut}(L)|}\sum_{g \in \mathrm{Aut}(L)} K(g y)$ be its $\mathrm{Aut}(L)$-invariant symmetrization. Then
   $$\frac{(\int \bar{K})^2}{\mathbb{E}[S_{\bar{K}}^2]} \ge \frac{(\int K)^2}{\mathbb{E}[S_K^2]}.$$
   In particular, every $16+16$ or $4 \times 8$ block-norm `W2` kernel $K(\|y_1\|, \|y_2\|)$ is dominated ($\ge$) by its $\mathrm{Aut}(L)$-invariant symmetrization (which projects entirely into radial functions plus $\mathrm{Aut}(L)$-invariant solid harmonics).
   *Proof.* Because $L$ and $B(0, r)$ are $\mathrm{Aut}(L)$-invariant, $\int \bar{K} = \int K = c$ (linear and $\mathrm{Aut}(L)$-invariant) while $K \mapsto \mathbb{E}[S_K^2] = \int_{\mathbb{R}^{32}/L} (\sum_{v \in L} K(y - v))^2\,dy$ is convex and $\mathrm{Aut}(L)$-invariant (equivalently $K \mapsto (\int K)^2 / \mathbb{E}[S_K^2]$ is quasi-concave on $\{\int K = c > 0\}$). By Jensen's inequality / Cauchy–Schwarz over $g \in \mathrm{Aut}(L)$, $\mathbb{E}[S_{\bar{K}}^2] \le \frac{1}{|\mathrm{Aut}(L)|}\sum_{g \in \mathrm{Aut}(L)} \mathbb{E}[S_{K \circ g}^2] = \mathbb{E}[S_K^2]$, yielding the claim. $\square$

4. **(Poisson Charlier $d = 1, 2, 3$ Lower-Bound Floors — Certified 55-dps):**
   For the Poisson($V(r)$) benchmark, exact closed-form ($d = 1$) and rigorous 55-dps right-Riemann lower bounds ($d = 2, 3$) on $G_{\mathrm{Pois}, d}(32) = \frac{G_{\mathrm{Zador}}(32)}{\Gamma(17/16)}\int_0^\infty \bigl(\sum_{j=0}^d u^{16j}/j!\bigr)^{-1}\,du$ certify ([receipt_l5_deg12_50dps.json](scratch/thm_4a_32d_zador/receipt_l5_deg12_50dps.json)):
   $$G_{\mathrm{Pois}, 1}(32) \ge \mathbf{0.06808211}, \qquad G_{\mathrm{Pois}, 2}(32) \ge \mathbf{0.06598514}, \qquad G_{\mathrm{Pois}, 3}(32) \ge \mathbf{0.06558468} > G_{\mathrm{Zador}}(32).$$
   *Proof.* For $d = 1$, $\frac{1}{16}\int_0^\infty \lambda^{-15/16}(1+\lambda)^{-1}\,d\lambda = \frac{\pi}{16\sin(\pi/16)}$ is exact. For $d = 2, 3$, $u \mapsto (\sum_{j=0}^d u^{16j}/j!)^{-1}$ is strictly positive and strictly decreasing on $[0, \infty)$, so every finite right-Riemann sum on $[0, U_{\max}]$ is an unconditional lower bound on $\int_0^\infty$, evaluated strictly outward in [certify_l5_deg12_50dps.py](scratch/thm_4a_32d_zador/certify_l5_deg12_50dps.py). $\square$

5. **(Markov–Krein Odd-Moment / $3$-Ball Collapse — Exact Algebraic Barrier):**
   For **any** non-negative integer-valued count $N = |L \cap B(y, r)| \in \mathbb{Z}_{\ge 0}$ and **any** integer $d \ge 1$, every polynomial upper bound $q(N) \ge \mathbf{1}_{N=0}$ of odd degree $2d + 1$ valid on $\mathbb{Z}_{\ge 0}$ (i.e., $q(0) = 1$ and $q(n) \ge 0$ for all $n \in \mathbb{Z}_{\ge 0}$) is pointwise dominated on $\mathbb{Z}_{\ge 0}$ by an even-degree polynomial $r(N) \ge \mathbf{1}_{N=0}$ of degree $2d$ ($q(n) \ge r(n) \ge 0$ for all $n \in \mathbb{Z}_{\ge 0}$). In particular ($d = 1$), adding 3-ball moments $\mathbb{E}[N^3]$ alone cannot improve any 2-ball polynomial lower bound on $F_L(r) = \mathbb{P}(N \ge 1)$: improving past 2-ball bounds requires at least **4-ball** moments ($\mathbb{E}[N^4]$), and improving past 6-ball bounds requires **8-ball** moments ($\mathbb{E}[N^8]$).
   *Proof.* Let $q$ have odd degree $2d + 1$ with $q(0) = 1$ and $q(n) \ge 0$ for all $n \in \mathbb{Z}_{\ge 0}$. Then the leading coefficient of $q$ is strictly positive (else $q(n) \to -\infty$ as $n \to +\infty$), so $\lim_{x \to -\infty} q(x) = -\infty$. Since $q(0) = 1 > 0$, the Intermediate Value Theorem gives a strictly negative real root $-1/\alpha < 0$ ($\alpha > 0$). Factoring $q(x) = (1 + \alpha x)\,r(x)$ produces a degree-$2d$ polynomial $r$ with $r(0) = 1$. For every $n \in \mathbb{Z}_{\ge 0}$, $1 + \alpha n \ge 1 > 0$, hence $r(n) = q(n)/(1 + \alpha n) \ge 0$ and $q(n) = (1 + \alpha n)\,r(n) \ge r(n)$, so $\mathbb{E}[1 - q(N)] \le \mathbb{E}[1 - r(N)]$. $\square$

---

### 4.2 Quantitative Diagnostics, Structural Projections & Empirical 123-Decoder Gate G1/G2 Screen (Non-Theorem)

*The items in this subsection provide quantitative structural context explaining why breaking $G_{\mathrm{Zador}}(32)$ deterministically remains beyond current analytic and decoder-integration budgets; except for the certified 7-rung harmonic ladder numbers from [receipt_l5_fe_upward.json](scratch/thm_4a_32d_zador/receipt_l5_fe_upward.json), all projections, proxy models, and empirical MC screenings below are **diagnostic evidence only** and are **NOT** used in Theorems 4A.1–4A.3:*

1. **Reconciled 7-Rung Certified Harmonic Ladder & Asymptote Projection ([receipt_l5_fe_upward.json](scratch/thm_4a_32d_zador/receipt_l5_fe_upward.json), Fine Grid `G_r=141, G_h=30`, 105-bit `dd_iv`):**

   | Rung | Harmonics Added | Dim | Certified `G_L5_chord_ub` | Certified `G_W2_only_L5_chord_ub` | Marginal Pure-`W2` Drop |
   |---|---|---:|---:|---:|---:|
   | `0_radial_H0` | Radial $H_0$ only | 141 | `0.067507098985615` | `0.067880510332520` | — |
   | `1_deg4_U4` | `+ U4` (deg 4) | 171 | `0.067306663223831` | `0.067523268855962` | `-0.0003572` |
   | `2_deg6_U4U6Z6` | `+ U6, Z6` (deg 6) | 231 | `0.066794021879474` | `0.066953659930711` | `-0.0005696` |
   | `3_deg8_plusA8` | `+ Z8, D8, A8` (deg 8) | 321 | `0.066603347417905` | `0.066703745527116` | `-0.0002499` |
   | `4_deg10_10harm` | `+ Z10, D10, A10` (deg 10) | 411 | `0.066495019031079` | `0.066560360078888` | `-0.0001434` |
   | `5_deg12_12harm` | `+ Z12, D12, A12` (deg 12) | 501 | `0.066427364007894` | `0.066488985327365` | `-0.0000714` |
   | `6_deg12_ALL13` | `+ U8` (all 13 harmonics) | 531 | `0.066426148630656` | `0.066487703679748` | `-0.0000013` |

   *(Diagnostic extrapolation — non-theorem):* Across degrees $6 \to 8 \to 10 \to 12$, marginal pure-`W2` drops decay roughly geometrically by $\approx 0.5\times$ per $+2$ degrees (`-0.0005696` $\to$ `-0.0002499` $\to$ `-0.0001434` $\to$ `-0.0000714`, or `-0.0000727` including `U8`), heuristically projecting a full second-moment `W2` asymptote around $\sim 0.06635$–$0.06642$ ($\approx +0.0009$ above $G_{\mathrm{Zador}}(32)$).
2. **Minimal-Shell Funk–Hecke Variance Diagnostic (Non-Theorem):** Exploratory Funk–Hecke spectral decomposition of the minimal-shell $R_{24}$ cap indicator on $S^{31}$ indicates that harmonic degrees $\le 12$ capture $67.9\%$–$83.2\%$ of the indicator variance at $t \in [2.05, 2.50]$, while capturing $\ge 95\%$ requires degrees $\ge 28$–$34$ (where $\dim H_{32}^{\mathrm{Aut}(L)} > 10^6$).
3. **Sub-Poissonian Binomial Moment Proxy (Non-Theorem):** Matching a binomial proxy to $L_5$'s true pair-overlap ratio $\rho_2(r) = \mathbb{E}_{L_5}[N(N-1)] / V(r)^2$ yields a diagnostic $d = 3$ (6-ball) bound of `~0.065532 > G_Zador(32)`, indicating that isotropic moment bounds on $L_5$ likely require $d \ge 4$ (8-ball intersections in $\mathbb{R}^{32}$).
4. **Exploratory Fixed-Half Disjoint-Leader Integration (Non-Theorem):** Exploratory exact-rational Irwin–Hall integration of single-half Construction $\mathrm{B}^+$ disjoint-leader decoding with 4-parity filtering gives `G ≈ 0.0767367` ($L_5$) and `0.0773067` ($L_5^{(x^5)}$).
5. **Empirical 123-Decoder Gate G1/G2 Screen (`4A-Comp`, [comp_pregate_report.md](scratch/thm_4a_32d_zador/comp_pregate_report.md) — Non-Theorem):** Paired exact-CVP Monte Carlo kill-screen diagnostics (`N = 50,000` samples, `500/500` NEON-FWHT cross-checks, `0` errors) across **123** full-covolume suboptimal decoders spanning Construction $\mathrm{B}^+$ (syndrome leaders, OSD, Chase), 16+16 $L_{16,\mathrm{past}}^{\oplus 2}$ top-$K$ / threshold / quantized decoders, $4 \times 8$D $(4 E_8)^{\oplus 4}$ beam decoders, and 2-stage $L_0$-vs-$L_5$ decoders:
   - **39/123** clear $G_{\mathrm{Zador}}(32)$, and **0/39** admit deterministic exact integration within $\le 24$ CPU-hours (minimum sufficient-statistic cardinalities $\ge 10^{19}$–$10^{38}$).
   - Sharp structural thresholds: single-half exact CVP (`sum Z <= 16`) fails Zador by `+0.000599` ($G = 0.066051$); parity-decoupled exact code CVP fails by `+0.004167` ($G = 0.069619$); symmetric 16+16 top-$K$ crosses Zador only at $K \ge 18$ (step $h \le 0.25$); OSD-2 coordinate quantization requires $B \ge 16$ bins/coord ($\ge 16^{32} \approx 3.4 \times 10^{38}$ cells).

---

## 5. Exact Self-Contained Reproducibility & Verification Commands

All frozen deliverables run single-core on CPU (`< 300 MiB` RAM, zero GPU, zero unfrozen dependencies):

1. **Stage 0 — Pure-$\mathbb{Z}/\mathbb{Q}$ Zero-Float Algebraic Verification (~4.7 min, `41 MiB` RAM, AST-audited zero floats):**
   ```bash
   python3 -S -B scratch/thm_4a_32d_zador/verify_l5_algebraic_stdlib.py
   ```
   Produces `frozen_branching_q.json` and `verify_l5_algebraic_receipt.json`.

2. **Engine 2 — Independent Hardware C `FE_UPWARD` 105-bit `dd_iv` & 53-bit `double` Certification (~23 s total, `63 MiB` RAM, ALL 13 harmonics `dim = 531`):**
   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
     python3 -B scratch/thm_4a_32d_zador/prep_fe_upward_inputs.py
   clang -O3 -Wall -Wextra -Werror -frounding-math -fno-fast-math -ffp-contract=off \
     scratch/thm_4a_32d_zador/cert_l5_fe_upward.c -lm -o scratch/thm_4a_32d_zador/cert_l5_fe_upward
   ./scratch/thm_4a_32d_zador/cert_l5_fe_upward \
     -i scratch/thm_4a_32d_zador/fe_upward_inputs.bin \
     -o scratch/thm_4a_32d_zador/receipt_l5_fe_upward.json
   python3 -B scratch/thm_4a_32d_zador/build_fe_upward_report.py
   ```
   Produces `fe_upward_inputs.bin`, `receipt_l5_fe_upward.json`, and `comp_fe_upward_report.md`.

3. **Engine 1 — Zero-NumPy 55-dps Outward-Rounded `mpmath.iv` Witness Replay (~5.1 min, `170 MiB` RAM, $\ge 44$ certified digits, 12 harmonics `dim = 391`):**
   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
     python3 -B scratch/thm_4a_32d_zador/certify_l5_deg12_50dps.py --verify-only
   ```
   Produces `receipt_l5_deg12_50dps.json` (omit `--verify-only` to also regenerate `frozen_witnesses_q.json`).
