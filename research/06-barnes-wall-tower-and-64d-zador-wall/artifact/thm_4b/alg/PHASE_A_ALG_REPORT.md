# Theorem 4B — Phase A Algebraic & Coding Prover Report (`4B-Alg`)

All algebraic invariants, determinants, unimodular transformations, Sylvester positive-definiteness checks, Hermite Normal Forms (HNFs), finite-field minimum distances, carry-closure identities, and curve-point bounds below are certified in **100% exact integer, rational, or finite-field arithmetic** (`sympy.ZZ`/`QQ`, Python `int`, `fractions.Fraction`, and exact C bit-sliced enumeration). Zero float approximations were trusted for algebraic claims.

**Frozen 64D Benchmarks (`BOARD.md`):**
- $BW_{64}$: $\gamma = 4\sqrt{2} \approx 5.65685425$, $G(BW_{64}) = 0.06320454 \pm 0.00001233$
- $L_D(\mathrm{eBCH}_{16}, \mathrm{eBCH}_{51})$: $\gamma = 6.26564269$, $G(L_D) = 0.06253423 \pm 0.00001105$
- $\mathrm{Ne}_{64}$: $\det G = 3^{32}$, $\min = 12$, $\gamma = 4\sqrt{3} \approx 6.92820323$, $\tau = 138{,}458{,}880$

---

## Deliverable 1 — Exact Structure, 3-Modular Involution $M$, Automorphisms & Decoding Frame of $\mathrm{Ne}_{64}$

Verified end-to-end in `7.26s` by [ne64_algebraic_analysis.py](scratch/thm_4b_64d_wall/alg/ne64_algebraic_analysis.py), emitting [ne64_algebraic_receipt.json](scratch/thm_4b_64d_wall/alg/ne64_algebraic_receipt.json) and [ne64_automorphisms.json](scratch/thm_4b_64d_wall/alg/ne64_automorphisms.json).

### 1.1 Exact Gram Forensics & $32+32$ Block Decomposition
Parsing the exact $64\times 64$ Gram matrix $G$ from [CQ64b.html](scratch/dp_wave1_screens/CQ64b.html):
- $G$ is symmetric, even, strictly positive-definite (exact rational $LDL^T$ pivots from `12` down to `1/4`), with exact determinant $\det G = 3^{32} = 1{,}853{,}020{,}188{,}851{,}841$.
- $G^* := 3 G^{-1}$ is an exact integer matrix satisfying $G G^* = 3 I_{64}$.
- Writing $G = \begin{pmatrix} 3A & B \\ B^T & C \end{pmatrix}$ in $32+32$ blocks:
  - **$L_0 = \mathrm{span}(v_0, \dots, v_{31})$** has exact Gram $3A$, where $A$ is an **extremal even unimodular 32D lattice**: $\det A = 1$, all diagonal entries equal `4`, unpruned SE confirms `0` norm-2 vectors, $\min(A) = 4$, and exact kissing number $\tau(A) = 146{,}880$ (`73,440` pairs).
  - The Schur complement $A_2 := C - \frac{1}{3} B^T A^{-1} B$ is an exact integer extremal even unimodular 32D lattice ($\det A_2 = 1$, $\min = 4$, $\tau = 146{,}880$), with an explicit unimodular isometry $P_0 \in \mathrm{GL}_{32}(\mathbb{Z})$ ($\det P_0 = 1$) certifying $P_0^T A_2 P_0 = A$.
  - The orthogonal complement $L_1 := L_0^\perp \cap \mathrm{Ne}_{64}$ has exact Gram $3 A_1$ ($\det A_1 = 1$, $\min A_1 = 4$, $\tau(A_1) = 146{,}880$).
  - The orthogonal direct sum $L_0 \oplus L_1 \subset \mathrm{Ne}_{64}$ has exact gluing index $[\mathrm{Ne}_{64} : L_0 \oplus L_1] = 3^{16} = 43{,}046{,}721$, glued via 16-dimensional totally isotropic mod-3 subspaces $K_0 = \ker(B^T \bmod 3) \subset A/3A$ and $K_1 = \ker(B \bmod 3) \subset A_2/3A_2$.

### 1.2 Explicit Unimodular 3-Modular Involutions $M$ & $\sqrt{-3}$-Endomorphism $S$
Constructed via the exact 32-dimensional $\mathbb{Q}$-commutant of the lifted $\mathrm{SL}_2(17)$ action:
- **Skew-symmetric 3-modular similarity ($S, M$):** Explicit $S \in \mathbb{Z}^{64\times 64}$ (`max|S| = 28`) satisfying exact
  $$S^2 = -3 I_{64}, \qquad S^T G S = 3 G, \qquad S^T G + G S = 0, \qquad 3 \mid G S.$$
  Its unimodular dual-similarity matrix $M := \frac{1}{3} G S \in \mathrm{GL}_{64}(\mathbb{Z})$ is **skew-symmetric**, extraordinarily sparse/small (**`max|M| = 3`**), has exact $\det M = +1$, and certifies the exact 3-modular isometry
  $$M^T (3 G^{-1}) M = G.$$
- **Symmetric 3-modular involution ($S_{\mathrm{sym}}, M_{\mathrm{sym}}$):** Explicit $S_{\mathrm{sym}} \in \mathbb{Z}^{64\times 64}$ (`max|S_sym| = 49`, serialized in `ne64_algebraic_receipt.json`) with $S_{\mathrm{sym}}^2 = +3 I_{64}$, $S_{\mathrm{sym}}^T G S_{\mathrm{sym}} = 3 G$, giving symmetric $M_{\mathrm{sym}} := \frac{1}{3} G S_{\mathrm{sym}} \in \mathrm{GL}_{64}(\mathbb{Z})$ with **`max|M_sym| = 4`**, $\det M_{\mathrm{sym}} = +1$, and $M_{\mathrm{sym}}^T (3 G^{-1}) M_{\mathrm{sym}} = G$.
- **$\mathbb{Z}[\omega]$-module structure vs Fricke involution:** Programmatically verified over all 720 elements of $\mathrm{SL}_2(9)$: $\mathrm{Ne}_{64}$ admits exactly `40` Eisenstein automorphisms $\omega \in \operatorname{Aut}(\mathrm{Ne}_{64})$ ($\omega^2 + \omega + I = 0$), proving $\mathrm{Ne}_{64}$ is a free $\mathbb{Z}[\omega]$-lattice of rank 32, and `0/40` satisfy $3 \mid G(I + 2\omega)$ (`2 \nmid (S - I)` explicitly verified). Instead $S$ acts as the outer Fricke involution programmatically verified to normalize $\mathrm{SL}_2(9)$ ($S^{-1} h S \in \mathrm{SL}_2(9)$) and map $\mathrm{Ne}_{64} \to 3\mathrm{Ne}_{64}^*$.

### 1.3 Certified Automorphism Subgroup — 6× Larger Than `CQ64b.html`
By exact BFS group closure in $\mathrm{GL}_{64}(\mathbb{Z})$:
- **Certified subgroup:** $\mathrm{SL}_2(17) \circ \mathrm{SL}_2(9) \cong \mathrm{SL}_2(17) \circ 2.A_6$ of exact order **$1{,}762{,}560$** (**6× larger** than the $\mathrm{SL}_2(17) \circ \mathrm{SL}_2(5)$ subgroup of order $293{,}760$ noted in `CQ64b.html`), with $|\mathrm{SL}_2(17)| = 4{,}896$, $|\mathrm{SL}_2(9)| = 720$ (exact $2.A_6$ order spectrum `{1:1, 2:1, 3:80, 4:90, 5:144, 6:80, 8:180, 10:144}`), central intersection $\{\pm I_{64}\}$, and $L_0$ orbit size `20` under $\mathrm{SL}_2(9)$.
- **Saved for `4B-Comp`:** 4 exact generators plus **16 curated low-entry automorphisms** mixing $L_0$ and $L_1$ in [ne64_automorphisms.json](scratch/thm_4b_64d_wall/alg/ne64_automorphisms.json) for multi-basis BKZ and isotropic norm-12 bank diversification.

### 1.4 Proved Orthogonal Decoding-Frame Obstruction
For **any** orthogonal sublattice decomposition $\Lambda_1 \oplus \dots \oplus \Lambda_m \subseteq \mathrm{Ne}_{64}$ with block dimensions $\sum d_i = 64$, $\min(\Lambda_i) \ge 12$ implies $\det(\Lambda_i) \ge (12/\gamma_{d_i})^{d_i}$, forcing the exact coset-index lower bound
$$[\mathrm{Ne}_{64} : \bigoplus_i \Lambda_i] \ge \prod_{i=1}^m \left(\frac{12}{\sqrt{3}\,\gamma_{d_i}}\right)^{d_i/2}.$$

| Orthogonal Split | Block $\gamma_d$ Bound | Exact / Proved Index Lower Bound | Tractable Exact Coset Enum? |
| :--- | :--- | :--- | :--- |
| $32 + 32$ | $\gamma_{32} \le 4.13$ (Cohn–Elkies) | $\ge 15{,}468{,}854$ (exact floor; exact $3^{16} = 43{,}046{,}721$ attained by $L_0 \oplus L_1$) | **No** (intractable vs pruned SE / variational CVP) |
| $16 \times 4$ | $\gamma_{16} \le 2.95$ (Cohn–Elkies) | $\ge 733{,}762{,}118{,}115$ (exact floor) | **No** |
| $8 \times 8$ | $\gamma_8 = 2$ (exact, $E_8$) | $\ge 2^{32} \cdot 3^{16} = 184{,}884{,}258{,}895{,}036{,}416$ | **No** |
| $2 \times 32$ | $\gamma_2 = 2/\sqrt{3}$ (exact, $A_2$) | $\ge 6^{32} \approx 7.959 \times 10^{24}$ | **No** |

**Implication for `4B-Comp`:** Exact coset enumeration over any orthogonal block frame in $\mathrm{Ne}_{64}$ is provably intractable; the winning computational levers are multi-basis BKZ/variational decoding augmented by our explicit $\mathrm{SL}_2(17) \circ \mathrm{SL}_2(9)$ automorphisms and the sparse 3-modular involution $M$ (`max|M| = 3`).

---

## Deliverable 2 — Pincer 4B-ii: Eisenstein Construction-D Obstructions & Breakthrough Coprime CRT 64D Lattices

Verified end-to-end in `4.09s` by [eisenstein_search.py](scratch/thm_4b_64d_wall/alg/eisenstein_search.py), emitting [eisenstein_candidates.json](scratch/thm_4b_64d_wall/alg/eisenstein_candidates.json) and [eisenstein_receipt.json](scratch/thm_4b_64d_wall/alg/eisenstein_receipt.json).

### 2.1 Exact Carry-Closure Laws in $\mathbb{Z}[\omega]$
1. **$\mathbb{Z}[\omega]/2$ (2-level $\mathbb{F}_4$ Construction D):** Verified exhaustively on all 16 pairs $(a, b) \in \mathbb{F}_4^2$ for canonical lifts $\phi: \{0,1,\omega,\omega^2\} \to \{0, 1, \omega, -1-\omega\}$:
   $$\phi(a) + \phi(b) \equiv \phi(a \oplus b) + 2\phi((a\cdot b)^2) \pmod{4\mathbb{Z}[\omega]}.$$
   Hence $L = \phi(C_0) + 2\phi(C_1) + 4\mathbb{Z}[\omega]^{32}$ is a genuine lattice iff $(C_0 \star C_0)^{(2)} \subseteq C_1$, with $d_{\min}^2 = \min(d_0, 4 d_1, 16)$ and $\gamma = \frac{d_{\min}^2}{8\sqrt{3}} 2^{(k_0 + k_1)/16}$.
2. **$\mathbb{Z}[\omega]/\theta^3$ (Ternary $\theta = 1 + 2\omega = \sqrt{-3}$ Construction D):** Verified exhaustively on all 9 pairs $(a, b) \in \mathbb{F}_3^2$ for balanced lifts $\psi: \{0,1,2\} \to \{0,1,-1\}$ ($\theta^2 = -3, \theta^3 = -3\theta$):
   $$\psi(a) + \psi(b) = \psi(a +_{\mathbb{F}_3} b) + \theta^2 \psi(a b (a + b)) \quad \text{(EXACT in }\mathbb{Z}[\omega]\text{)}.$$
   The carry **skips Level 1 ($\theta$)** and lands directly on Level 2 ($\theta^2$):
   - **2-level $L_2^{(3)}(C_0, C_1) = \psi(C_0) + \theta\psi(C_1) + 3\mathbb{Z}[\omega]^{32}$:** Genuine $\mathbb{Z}$-lattice for **any** $C_0, C_1 \subseteq \mathbb{F}_3^{32}$ (**zero** Schur closure required; $\mathbb{Z}[\omega]$-lattice iff $C_0 \subseteq C_1$).
   - **3-level $L_3^{(3)}(C_0, C_1, C_2) = \psi(C_0) + \theta\psi(C_1) + \theta^2\psi(C_2) + \theta^3\mathbb{Z}[\omega]^{32}$:** Genuine $\mathbb{Z}$-lattice iff **$C_0^{\star 3} \subseteq C_2$** (**zero** closure constraint on $C_1$), confirmed by exact $n=4$ HNF witness (`det` collapses from $3^{10}$ to $3^7 = 2187$ when $C_2 = \{0\}$ and equals exact $3^7$ when $C_2 = C_0^{\star 3}$).

### 2.2 Family A — Sharp Proved Obstructions for 2-Level $\mathbb{F}_4$-Eisenstein Construction D
- **Exact $d_{\min}^2$ feasibility table:** $d_{\min}^2 \in \{20, 24\}$ are impossible ($4\mathbb{Z}[\omega]^{32}$ has norm 16). Beating $\gamma(BW_{64}) = 5.656854$ requires:
  - $d_{\min}^2 = 16$: $d_1 \ge 4 \implies k_1 \le 27$ (max cap/ovoid in $\mathrm{PG}(3,4)$ is $q^2 + 1 = 17 < 32$; Bose 1947, Qvist 1952, Barlotti 1955), forcing $k_0 + k_1 \ge 37 \implies k_0 \ge 10$ with $\dim(C_0 \star C_0) \le 27$.
  - $d_{\min}^2 = 12$: $d_1 \ge 3 \implies k_1 \le 28$ (Hamming), forcing $k_0 + k_1 \ge 44 \implies k_0 \ge 16$.
  - $d_{\min}^2 = 8$: $d_1 \ge 2 \implies k_1 \le 31$, forcing $k_0 + k_1 \ge 53 \implies k_0 \ge 22$.
- **Ruled-out Schur-low-rank $\mathbb{F}_4$ families:**
  - $\mathrm{RM}_{\mathbb{F}_4}(1,5) = [32, 6, 16]_4$: $\dim(C_0 \star C_0) = 16 \implies \gamma \le 4.8233$.
  - Weighted affine evaluation on $\mathbb{F}_4^2 \times \mathbb{F}_2$: $[32, 7, 12]_4$ ($\dim(C_0\star C_0)=16 \implies \gamma \le 3.7776$).
  - **Linear 2-part Plotkin $(u \mid u+v)$ exact Griesmer ceilings** (3-part Plotkin $(u\mid u+v\mid u+\omega v)$ requires $3 \mid n$, impossible at $n=32$):
    - $d_{\min}^2 = 16$: $k_U \le 8$ ($[16,k_U,8]_4$), $k_V \le 1$ ($[16,k_V,16]_4$) $\implies k_0 \le 9 < 10$, $\gamma \le 5.492712 < \gamma(BW_{64})$;
    - $d_{\min}^2 = 12$: $k_U \le 10$ ($[16,k_U,6]_4$), $k_V \le 3$ ($[16,k_V,12]_4$) $\implies k_0 \le 13 < 16$, $\gamma \le 5.115876 < \gamma(BW_{64})$;
    - $d_{\min}^2 = 8$: $k_U \le 13$ ($[16,k_U,4]_4$), $k_V \le 8$ ($[16,k_V,8]_4$) $\implies k_0 \le 21 < 22$, $\gamma \le 5.492712 < \gamma(BW_{64})$.
  - **Exact Rational Oesterlé + Riemann–Roch + Non-Hyperelliptic Strict Clifford AG Curve Obstruction:**
    1. *Exact Rational Serre–Oesterlé Genus Bound:* Using the exact rational Fejér–Riesz sum-of-squares certificate $a = [4, 7, 7, 4]$ ($\|a\|^2 = 130$, $c = [21/26, 28/65, 8/65] \ge 0$, $\Psi(2) = 281/65$, $\Psi(1/2) = 137/260$), Serre–Oesterlé proves in exact $\mathbb{Q}$-arithmetic:
       $$N_4(12) \le 1 + \frac{12 + 281/65}{137/260} = \frac{4381}{137} \approx 31.978 < 32 \implies N_4(g) \le 31 \quad \forall g \le 12.$$
       Therefore every smooth projective curve $X/\mathbb{F}_4$ with $\#X(\mathbb{F}_4) \ge 32$ has genus **$g \ge 13$** ($2g - 2 \ge 24$).
    2. *Goppa Designed-Distance Obstruction:* For every length-32 $\mathbb{F}_4$ AG code $C_L(D, G)$ whose **Goppa designed distance** $d^* := 32 - \deg G$ satisfies $d^* \ge d_0$ (and equivalently for dual codes $C_\Omega(D, G)$ with $d^*_\Omega := \deg G - (2g-2) \ge d_0$), Clifford's theorem and Riemann–Roch unconditionally force:
       - $d^* \ge 16 \implies \deg G \le 16 < 24 \implies k_0 \le \lfloor 16/2 \rfloor + 1 = 9 < 10$;
       - $d^* \ge 12 \implies \deg G \le 20 < 24 \implies k_0 \le \lfloor 20/2 \rfloor + 1 = 11 < 16$;
       - $d^* \ge 8 \implies \deg G \le 24 \implies k_0 \le \max(13, 24 + 1 - 13) = 13 < 22$.
    3. *Non-Hyperelliptic Strict Clifford Refinement ($d_0 = 16$):* Any degree-$d$ morphism $X \to \mathbb{P}^1_{\mathbb{F}_4}$ gives $\#X(\mathbb{F}_4) \le d \cdot \#\mathbb{P}^1(\mathbb{F}_4) = 5d$, so $\#X(\mathbb{F}_4) \ge 32$ forces $\mathrm{gonality}_{\mathbb{F}_4}(X) \ge \lceil 32/5 \rceil = 7 > 2$ ($X$ is strictly **non-hyperelliptic**). Strict Clifford ($\ell(G) \le \lfloor (\deg G - 1)/2 \rfloor + 1$ for $0 < \deg G < 2g - 2$) pushes the unconditional $d_0 = 16$ obstruction to every divisor of degree **$\deg G \le 18$** ($k_0 \le \lfloor 17/2 \rfloor + 1 = 9 < 10$). Because Goppa's bound $d(C_L) \ge d^*$ is only a lower bound on actual distance, this does **not** eliminate hypothetical high-surplus AG divisors with $\deg G \ge 19$ ($d^* \le 13$, actual-vs-designed surplus $d(C_L) - d^* \ge 3$) that simultaneously keep $\dim(C_0 \star C_0) \le 27$ despite $\deg(2G) \ge 38 > 32$.

### 2.3 Family B — Pure Ternary $\theta = \sqrt{-3}$ Eisenstein Construction D Benchmarks
- Over $\mathbb{F}_3$, $\gcd(32, 3) = 1$ so cyclic $x^{32} - 1$ (9 irreducible factors of degrees `1,1,2,2,2,4,4,8,8`) and negacyclic $x^{32} + 1$ (two degree-16 factors) are semisimple with zero repeated-root degeneracy, but their minimum distances peak at $[32, 8, 10]_3$ and $[32, 16, 3]_3$.
- Using punctured-3 + shortened-1 Pless $S_{36}$ (`[32, 17, 9]_3`) and ternary Hamming (`[32, 28, 3]_3` containing $\mathbf{1}$), exact HNF + Bareiss PD + BKZ-20 + 200k-node SE harvest certify:
  - **Pure 3-level ternary $L_3^{(3)}(\langle\mathbf{1}\rangle, [32, 17, 9]_3, [32, 28, 3]_3)$:** exact $\det G_0 = 3^{132}$, $d_{\min}^2 = 27$ (`d_min_sq_G0 = 54`), $\gamma = 5.60184608$ (`-0.97%` vs $BW_{64}$; reaching $[32, 18, 9]_3$ would hit $\gamma = 5.7975$).
  - **Pure 2-level ternary $L_2^{(3)}([32, 17, 9]_3, [32, 28, 3]_3)$:** exact $\det G_0 = 3^{70}$, $d_{\min}^2 = 9$ (`d_min_sq_G0 = 18`), $\gamma = 5.41278943$.

### 2.4 Family C (Breakthrough) — Zero-Schur Coprime CRT Eisenstein Lattices Beating $BW_{64}$
Because $\gcd(\theta, 2) = 1$ in $\mathbb{Z}[\omega]$ (and $3 - 2 = 1$), intersecting a mod-$\theta^a$ ternary Eisenstein lattice with a mod-2 quaternary Eisenstein lattice via exact CRT ($L^{(3)} \cap L^{(4)} = 2 L^{(3)} + 3 L^{(4)}$) **eliminates ALL Schur-square carry obstructions completely**:
- **Modulus $2\theta$ (`M1`):** $L_1^{(3)}(C_3) \cap L_1^{(4)}(C_4)$ is a **pure $\mathbb{Z}[\omega]$-lattice** (admitting an exact order-3 automorphism $W \in \mathrm{GL}_{64}(\mathbb{Z})$ with $W^2 + W + I = 0$, $W^T G_0 W = G_0$) with exact $\det(G_0) = 2^{128 - 4 k_4} \cdot 3^{96 - 2 k_3}$ and general lower bound $d_{\min}^2 \ge \min(12, 4 d_3, 3 d_4, \max(d_3, d_4))$.
- **Modulus $6 = 2\theta^2$ (`M2`):** $L_2^{(3)}(C_{30}, C_{31}) \cap L_1^{(4)}(C_4)$ is a genuine $\mathbb{Z}$-lattice with zero carry closure, exact $\det(G_0) = 2^{128 - 4 k_4} \cdot 3^{160 - 2 k_{30} - 2 k_{31}}$, and general lower bound $d_{\min}^2 \ge \min(36, 9 d_4, 12 d_{31}, 4 d_{30}, 3\max(d_{31}, d_4), \max(d_{30}, d_4))$.
- On each of the 5 saved champion lattices below, exact equality $d_{\min}^2(G_0) = 2 d_{\min,\mathrm{Eis}}^2$ (`24` or `30`) is proved by combining the algebraic lower bound with an explicit minimal-norm diagonal basis vector of $G_0$ (`min_diag_G0 == d_min_sq_G0`), plus self-contained `B_red_basis` matrices serialized in `eisenstein_candidates.json` and exact component-code certificates (including exact bit-sliced Brouwer–Zimmermann $d_H(S_{36}) = 12$, explicit `B15 * B15inv == I_15` over $\mathbb{F}_4$, and explicit weight-9/12 codeword witnesses for `p3s1` and extended Paley $\widehat{Q}_{29}$).

All **5 certified 64D champion lattices** saved in [eisenstein_candidates.json](scratch/thm_4b_64d_wall/alg/eisenstein_candidates.json) beat $\gamma(BW_{64}) = 5.65685425$ and passed exact component-code $d_H$, exact $64\times 64$ ZZ HNF, exact unimodular BKZ-24 reduction ($|\det U| = 1$, $U^T G_{\text{raw}} U = G_0$), exact Bareiss Sylvester PD, and independent 500k-node SE short-vector verification confirming zero vectors below `d_min_sq_G0`:

| # | Candidate Name | Construction | $\mathbb{Z}[\omega]$-mod? | Exact $\det(G_0)$ | `d_min_sq` (`G0` / Eis) | Exact `scale_factor` | Exact $\gamma$ | vs $BW_{64}$ | BKZ-24 `diag` / `GSO` | SE Pairs @ `d_min` |
| :-: | :--- | :--- | :-: | :--- | :-: | :-: | :-: | :-: | :--- | :-: |
| 1 | `crt_m1_b_pless36_cap44_minA4` | $L_1^{(3)}(\text{short } S_{36}\ \{0,1,2,3\} [32,14,12]_3) \cap L_1^{(4)}(\mathrm{PG}(4,4)\ \text{cap s19 } [32,27,4]_4)$ | **Yes** (`W` saved) | $2^{20}\cdot 3^{68}$ | `24` / `12` | `255.38370355` | **`6.01447931`** | **`+6.32%`** | `[24, 42]` / `24.0..1.5` | `1,789` (0 shorter) |
| 2 | `crt_m1_b_pless36_split_cap44_s17` | $L_1^{(3)}(\text{short } S_{36}\ \{0,1,18,19\} [32,14,12]_3) \cap L_1^{(4)}(\mathrm{PG}(4,4)\ \text{cap s17 } [32,27,4]_4)$ | **Yes** (`W` saved) | $2^{20}\cdot 3^{68}$ | `24` / `12` | `255.38370355` | **`6.01447931`** | **`+6.32%`** | `[24, 42]` / `24.0..1.5` | `1,711` (0 shorter) |
| 3 | `crt_m2_12_pless36_cap53` | $L_2^{(3)}(\text{short } S_{36} [32,14,12]_3,\ \mathrm{PG}(5,3)\ \text{cap } [32,26,4]_3) \cap L_1^{(4)}([32,31,2]_4)$ | No | $2^{4}\cdot 3^{80}$ | `24` / `12` | `263.87358479` | **`5.82096916`** | **`+2.90%`** | `[24, 36]` / `24.0..1.5` | `728` (0 shorter) |
| 4 | `crt_m1_a_hamming3_paley29` | $L_1^{(3)}(\text{Hamming } [32,28,3]_3) \cap L_1^{(4)}(\text{Ext Paley } \widehat{Q}_{29} [32,15,12]_4)$ | **Yes** (`W` saved) | $2^{68}\cdot 3^{40}$ | `24` / `12` | `265.59820070` | **`5.78317171`** | **`+2.23%`** | `[24, 40]` / `24.0..3.0` | `1,146` (0 shorter) |
| 5 | `crt_m2_15_pless48_d5` | $L_2^{(3)}(\text{short } S_{48} [32,9,15]_3,\ [32,24,5]_3) \cap L_1^{(4)}([32,31,2]_4)$ | No | $2^{4}\cdot 3^{94}$ | `30` / `15` | `335.55691392` | **`5.72183114`** | **`+1.15%`** | `[30, 54]` / `30.0..1.5` | `1,360` (0 shorter) |

**Highlights for `4B-Comp`:**
- Candidates #1 and #2 achieve **$\gamma = 6.01447931$** (`+6.32%` above $BW_{64}$, halfway to $L_D = 6.2656$) with exact order-3 Eisenstein automorphisms `W` saved in JSON.
- Candidate #3 (`M2-12`, $\gamma = 5.8210$) has the tightest BKZ-24 diagonal spread (`[24, 36]`, ratio `1.5×`) and lowest harvested short-vector count (`728` pairs), making it a strong low-kissing-number NSM probe.
- Candidate #4 (`M1-A`, $\gamma = 5.7832$) flips the prime balance to quaternary-dominant ($2^{68}\cdot 3^{40}$) via Hermitian self-dual Paley $\widehat{Q}_{29}$ (`[30, 15, 12]_4` extended to full support) and exhibits the highest tail GSO ($B_{63} = 3.00$, twice as high as Candidates #1–#3).
- Candidate #5 (`M2-15`, $\gamma = 5.7218$) demonstrates the CRT tower beating $BW_{64}$ at higher norm $d_{\min}^2 = 15$ (`d_min_sq_G0 = 30`) via Pless $S_{48}$ shortened on the support of a weight-15 codeword plus 1 coordinate (`[32, 9, 15]_3`) paired with an exact `[32, 24, 5]_3` code.

---

## Deliverable Artifact Index (All Inside `scratch/thm_4b_64d_wall/alg/`)
- [ne64_algebraic_analysis.py](scratch/thm_4b_64d_wall/alg/ne64_algebraic_analysis.py) — Deliverable 1 self-verifying exact script (`7.26s`, exit 0)
- [ne64_algebraic_receipt.json](scratch/thm_4b_64d_wall/alg/ne64_algebraic_receipt.json) — Exact Gram forensics, $32+32$ block invariants, $S$, $M$, $S_{\mathrm{sym}}$, $M_{\mathrm{sym}}$, $\mathrm{SL}_2(17)\circ\mathrm{SL}_2(9)$ proof, and orthogonal-frame index bounds
- [ne64_automorphisms.json](scratch/thm_4b_64d_wall/alg/ne64_automorphisms.json) — Exact generators + 16 curated low-entry automorphisms of $\mathrm{Ne}_{64}$ for `4B-Comp`
- [eisenstein_search.py](scratch/thm_4b_64d_wall/alg/eisenstein_search.py) — Deliverable 2 self-verifying exact script (`4.09s`, exit 0)
- [eisenstein_candidates.json](scratch/thm_4b_64d_wall/alg/eisenstein_candidates.json) — 5 BKZ-24 reduced, exact-certified 64D integer Gram matrices `G0` (`+1.15%` to `+6.32%` above $BW_{64}$), exact `det_formula`, `scale_factor`, `d_min_sq`, `gamma`, and exact $\omega$-automorphisms `W`
- [eisenstein_receipt.json](scratch/thm_4b_64d_wall/alg/eisenstein_receipt.json) — Complete exact carry proofs, Family A obstructions (including exact rational Oesterlé certificate), Family B benchmarks, and Family C diagnostics
- [PHASE_A_ALG_REPORT.md](scratch/thm_4b_64d_wall/alg/PHASE_A_ALG_REPORT.md) — This report
