# Theorem 4C — Algebraic & Asymptotic Proof Report (`4C-Alg`)

**Scope:**
- **Mission A1:** First explicit, airtight, zero-census (**Tier U**) finite certified $P_0 < \infty$ replacing Paper #4 Theorem 4(c)'s existential $\exists P_0 < \infty$, proved for **all real** $p \ge P_0$ in exact $\mathbb{Q}$ + 80-dps outward-rounded `mpmath.iv` (with sharpened Edmundson–Madansky within-cell bounds, naive comparison, 4 deliberate negative controls, and a strictly separated **Tier C** shallow-hole audit).
- **Mission A2:** Rigorous quantitative feasibility analysis of whether a **Tier U (zero-census, zero-MC)** deterministic 23D facet lower bound on $\theta_6^{(p)}(\Lambda_{24})$ can certify $\kappa_p(\Lambda_{24}) > 0$ strictly past $p > 698$ and achieve $P_0 / p_{\mathrm{low}} < 5\times$.

**Deliverables (all in `scratch/thm_4c_leech_allp/`):**
- Standalone verifier: [certify_explicit_p0_80dps.py](scratch/thm_4c_leech_allp/certify_explicit_p0_80dps.py) (pure stdlib + 80-dps `mpmath.iv`, zero SciPy, zero NumPy, zero float64 bounds, zero quadrature).
- Machine-readable receipt: [explicit_p0_receipt.json](scratch/thm_4c_leech_allp/explicit_p0_receipt.json).
- This self-contained proof document: [alg_report.md](scratch/thm_4c_leech_allp/alg_report.md).

---

## Executive Summary & Epistemic Dependency Ledger

| Result | Epistemic Tier | Certified Value / Verdict | Key Notes |
|---|---|---|---|
| **Explicit finite $P_0$ (Sharpened Edmundson–Madansky)** | **Tier U (Unconditional, Zero-Census)** | **$P_0 = 4{,}282{,}353$** (clean milestone $4{,}282{,}500$) | Valid for **all real $p \ge 4{,}282{,}353$**; within **655** (`0.0153%`) of the absolute Tier U complement floor $4{,}281{,}698$; `max_rel_iv_width = 3.85e-76`. |
| **Explicit finite $P_0$ (Naive uniform $\|u\|^2 \le M_K$)** | **Tier U (Unconditional, Zero-Census)** | **$P_0^{\mathrm{naive}} = 4{,}667{,}599$** | Edmundson–Madansky cuts $P_0$ by $-385{,}246$ (`-8.25%`) and slashes within-cell $R_4$ excess $32.6\times$ (`+54.31% -> +1.67%`). |
| **Universal 23-Niemeier polar-simplex laws** | **Tier U (Exact $\mathbb{Q}$)** | $\max_{K_h}\|u\|_2^2 = 2H(H+1)$; $\overline{\mathbb{E}}_{R_4}[\|u\|_2^2] = \frac{7}{3}H$; $\overline{\mathbb{E}}_{R_6}[\|u\|_2^2] = \frac{5}{2}H$ | Proved in exact $\mathbb{Q}$ across all 23/23 Niemeier orbits ($H \ge 3$ for $R_6$). |
| **Shallow-hole inclusion effect on $P_0$** | **Tier C (Strictly Separated)** | **Hurts $P_0$** ($\max_{K_{D_{25}}}\|u\|_2^2 = \frac{1{,}324{,}225}{36} \approx 36{,}784.03$) | Exact $\mathbb{Q}$ identity $\frac{1}{W(D_{25})} + \frac{1}{\max_{K_{D_{25}}}\|u\|_2^2} = \frac{1}{4324} = \frac{1}{W(D_{24})}$ caps any $D_{25}$ slab-edge gain at $13\%$ while inflating within-cell scale $8.51\times$. |
| **Mission A2: Can Tier U alone cross $p > 698$ with $P_0/p_{\mathrm{low}} < 5\times$?** | **Tier U Feasibility Verdict** | **NO (two-sided $8$–$58$ order-of-magnitude barrier)** | Lower side ($E_{p-2}^{(6)}$) misses by $10^{31}\times$ (inscribed ball) and $10^{11}\times$–$10^{32}\times$ (deep-hole slabs) at $p=700$; upper side ($E_p - a_{24,p}E_{p-2}$) overshoots by $1.8 \times 10^8\times$ (BM/harmonic at $p=700$) and $2.5 \times 10^{58}\times$ (complement at $p = P_0/5$). |

**Strict Epistemic Separation:**
- Every theorem and inequality in Sections 1.1–1.6 (**Tier U**) depends **ONLY** on: (a) $\Lambda_{24}$ being an even unimodular lattice of minimal squared norm $4$, covering radius squared $R_{\mathrm{cov}}^2 = 2$, Voronoi-relevant shells $R(\Lambda_{24}) = R_4 \cup R_6$, and isotropic curvature identity (Paper #4 Theorem 1); (b) Conway–Parker–Sloane's classification of the 23 Niemeier deep-hole orbits (self-checked in exact $\mathbb{Q}$ via the Smith–Minkowski–Siegel mass formula $M_{24}$, residual $0$); and (c) elementary rank-$25$ finite simply-laced (ADE) Cartan classification. **Zero** dependence on Borcherds–Conway–Queen's 284 shallow-hole census, Shimada's coordinates, McCullough's moments, or Monte Carlo.
- Section 1.7 (**Tier C**) and the ground-truth comparison columns of Part II are strictly isolated from Tier U.

---

# Part I — Complete Self-Contained Proof of Explicit Certified $P_0 = 4{,}282{,}353$ (Mission A1, Tier U)

## 1.1 Pure 23D Facet-Integral Representation of $\kappa_p(\Lambda_{24})$

Let $\Lambda_{24} \subset \mathbb{R}^{24}$ be the unit-covolume Leech lattice ($\mathrm{Vol}(\mathcal{V}(\Lambda_{24})) = 1$, $R_{\mathrm{cov}}^2 = 2$, $R(\Lambda_{24}) = R_4 \cup R_6$ with $\rho_4^2 = 1$, $\rho_6^2 = 3/2$). By Paper #4 Theorem 1 (Eqs. `eq:kp-vol` and `eq:kp-facet`), for every real $p > 0$:
$$\kappa_p(\Lambda_{24}) = \frac{25p(24+p)}{14352}\left[a_{24,p}\left(E_{p-2}(\Lambda_{24}) + \frac{1}{2} E_{p-2}^{(6)}(\Lambda_{24})\right) - E_p(\Lambda_{24})\right], \qquad a_{24,p} := \frac{48(p+22)}{25(p+24)},$$
where $14352 = 24 \cdot 23 \cdot 26$, $E_q(\Lambda_{24}) := \int_{\mathcal{V}(\Lambda_{24})} \|x\|_2^q\,dx$, and $E_{p-2}^{(6)}(\Lambda_{24}) := \sum_{v \in R_6} \int_{\mathcal{P}_v} \|x\|_2^{p-2}\,dx$.

Applying the exact global radial pyramid identity $\int_{\mathcal{P}_v} \|x\|_2^q\,dx = \frac{\rho_v}{24 + q} \int_{F_v} \|\xi\|_2^q\,d\mathcal{H}^{23}(\xi)$ to each Voronoi facet $F_v \subset \partial \mathcal{V}(\Lambda_{24})$ ($v \in R_4 \cup R_6$) converts the bracket directly into a pure 23D facet integral:
$$\kappa_p(\Lambda_{24}) = \frac{p}{14352}\,\Psi(p),$$
where
$$\Psi(p) := \sum_{v \in R_6} \rho_6 \int_{F_v} \|\xi\|_2^{p-2}\bigl(72 - 25\|\xi\|_2^2\bigr)\,d\mathcal{H}^{23}(\xi) + \sum_{v \in R_4} \rho_4 \int_{F_v} \|\xi\|_2^{p-2}\bigl(48 - 25\|\xi\|_2^2\bigr)\,d\mathcal{H}^{23}(\xi). \tag{1.1}$$
*(Algebraic check: $25(p+24) a_{24,p} = 48(p+22)$, so $48(p+22)(E_{p-2} + \frac{1}{2}E_{p-2}^{(6)}) - 25(p+24)E_p = \sum_{v \in R_4} \rho_4 \int_{F_v} \|\xi\|_2^{p-2}(48 - 25\|\xi\|_2^2) + \sum_{v \in R_6} \rho_6 \int_{F_v} \|\xi\|_2^{p-2}(72 - 25\|\xi\|_2^2)$.)*

Define the two pointwise facet integrands on $r^2 := \|\xi\|_2^2 \in [0, 2]$:
$$f_6(r^2) := (r^2)^{(p-2)/2}(72 - 25 r^2), \qquad f_4(r^2) := (r^2)^{(p-2)/2}(48 - 25 r^2).$$
Because $\|\xi\|_2^2 \le R_{\mathrm{cov}}^2 = 2$ everywhere on $\mathcal{V}(\Lambda_{24})$, we have the exact pointwise bounds for every $p > 2$ and every $r^2 \in [0, 2]$:
$$f_6(r^2) \ge 22\,(r^2)^{(p-2)/2} > 0, \qquad -f_4(r^2) = (r^2)^{(p-2)/2}(25 r^2 - 48) \le 2\,(r^2)^{(p-2)/2}. \tag{1.2}$$
*(Notice $-f_4(r^2) \le 2(r^2)^{(p-2)/2}$ holds for ALL $r^2 \in [0, 2]$, including $r^2 < 48/25$ where $-f_4(r^2) < 0 \le 2(r^2)^{(p-2)/2}$.)*

**Why the pure facet representation (1.1) strictly dominates the volume representation:**
On the complement $\mathcal{K}_\delta$ where $\|\xi\|_2^2 \le 2 - \eta_\delta$, the total $R_4$-weighted facet area satisfies $\sum_{v \in R_4} \rho_4 \mathcal{H}^{23}(F_v) \le \sum_{v \in R(\Lambda_{24})} \rho_v \mathcal{H}^{23}(F_v) = 24\,\mathrm{Vol}(\mathcal{V}(\Lambda_{24})) = 24$, independent of $p$. Dividing by the asymptotic leading scale $25(p+24) \cdot 0.03814\,C_{\Lambda_{24}}\,2^{(p-2)/2} p^{-24} \propto p^{-23}$ improves the complement-to-signal prefactor over the naive volume bound $\frac{2}{25}\mathrm{Vol}(\mathcal{K}_\delta)(2-\eta_\delta)^{(p-2)/2}$ by a factor of $\frac{25(p+24)}{600} \approx p/24$, shaving $\approx 265{,}000$ directly off $P_0$ (`4.547M -> 4.282M`).

---

## 1.2 Exact $\mathbb{Q}$ Polar-Simplex Geometry Across All 23 Niemeier Deep Holes

Let $\mathcal{H}_0 := \{h \in \mathcal{V}(\Lambda_{24}) : \|h\|_2^2 = 2\}$ be the finite set of all deep-hole vertices of $\mathcal{V}(\Lambda_{24})$. Every $h \in \mathcal{H}_0$ has $0 \in V(h) := \{v \in \Lambda_{24} : \|v - h\|_2^2 = 2\}$.

By Conway–Parker–Sloane, the translation classes $\mathcal{H}_{\mathcal{N}}$ of deep holes in $\mathbb{R}^{24}/\Lambda_{24}$ form exactly $23$ $\mathrm{Co}_0$-orbits in bijection with the $23$ Niemeier root systems $R = R_1 \oplus \dots \oplus R_k$ ($\sum_{i=1}^k r_i = 24$) of uniform Coxeter number $H = H(\mathcal{N}) \in \{2, \dots, 46\}$, with orbit size $N_{\mathrm{holes}}(\mathcal{N}) = |\mathrm{Co}_0| / (g_\infty g_1 g_2)$ where $g_\infty = \prod_{i=1}^k \sqrt{\det C(R_i)}$.

**Exact Orbit Bijection:** Fixing representatives $h_1, \dots, h_{N_{\mathrm{holes}}(\mathcal{N})}$ for the distinct translation classes in $\mathcal{H}_{\mathcal{N}}$, every deep hole $h \in \mathcal{H}_0$ of type $\mathcal{N}$ has a unique representation $h = h_m - v$ with $m \in \{1, \dots, N_{\mathrm{holes}}(\mathcal{N})\}$ and $v \in \Lambda_{24}$. Moreover, $h_m - v \in \mathcal{V}(\Lambda_{24}) \iff \|h_m - v\|_2^2 = \min_{w \in \Lambda_{24}} \|h_m - v - w\|_2^2 = 2 \iff v \in V(h_m)$. Thus $(m, v) \mapsto h_m - v$ is an exact bijection onto $\{h \in \mathcal{H}_0 : h \text{ of type }\mathcal{N}\}$, with local Voronoi geometry congruent (via translation by $+v$) to corner $v \in V(h_m)$.

**Orthogonal Polar-Simplex Decomposition:** For a deep hole $h \in \mathcal{H}_0$ of type $\mathcal{N}$, shifting $q_v := v - h$ splits $\mathbb{R}^{24} = U_1 \oplus_\perp \dots \oplus_\perp U_k$ ($\dim U_i = r_i$) such that the $r_i + 1$ vectors $\{q_{i,0}, \dots, q_{i,r_i}\} \subset U_i$ have Gram matrix equal to the extended ADE Cartan matrix $C(\widetilde{R}_i)$, with positive Kac marks $m_{i,a} \in \mathbb{Z}_{>0}$ satisfying:
$$\sum_{a=0}^{r_i} m_{i,a} q_{i,a} = 0, \qquad \sum_{a=0}^{r_i} m_{i,a} = H, \qquad (r_i - 1)\sum_{a=0}^{r_i} m_{i,a}^2 = H(H - 2).$$
Labeling the component containing $v_* = 0$ as component $1$, node $a_0$ (so $h = -q_{1,a_0} \in U_1$), the tangent cone is $C_h(0) = \{w \in \mathbb{R}^{24} : \langle w, v \rangle \ge 0 \;\forall v \in V(h)\setminus\{0\}\}$ and its unit-height slice $K_h(0) := \{u \in C_h(0) : \langle h, u \rangle = 1\}$ factors orthogonally as:
$$K_h(0) = F_{1, a_0} \times \prod_{i=2}^k \Delta_i^\circ, \qquad \Delta_i^\circ := \bigl\{z \in U_i : \langle q_{i,a}, z \rangle \ge -1 \;\forall a = 0, \dots, r_i\bigr\},$$
with $F_{1,a_0} := \Delta_1^\circ \cap \{\langle q_{1,a_0}, z \rangle = -1\}$.

**Exact Polar-Simplex Vertices & Gram Matrix:** Each $\Delta_i^\circ \subset U_i$ is an $r_i$-simplex whose $r_i + 1$ vertices $z^{(0)}, \dots, z^{(r_i)} \in U_i$ are uniquely defined by:
$$\langle q_{i,a}, z^{(b)} \rangle = -1 \quad (a \ne b), \qquad \langle q_{i,b}, z^{(b)} \rangle = \frac{H}{m_{i,b}} - 1.$$
Deleting row and column $b$ from $C(\widetilde{R}_i)$ yields the $r_i \times r_i$ symmetric positive-definite Cartan matrix $C^{(-b)} = C(\widetilde{R}_i \setminus \{b\})$, so writing $z^{(b)} = \sum_{a \ne b} \alpha_a q_{i,a}$ gives $C^{(-b)} \alpha = -\mathbf{1}$, hence the exact diagonal formula:
$$\|z^{(b)}\|_2^2 = \mathbf{1}^\top \bigl(C^{(-b)}\bigr)^{-1} \mathbf{1} = W(\widetilde{R}_i \setminus \{b\}). \tag{1.3}$$
At any mark-$1$ affine node ($m_{i,b} = 1$), $\widetilde{R}_i \setminus \{b\} = R_i$, and by the Freudenthal–de Vries strange formula (verified directly in exact $\mathbb{Q}$ for every component in [certify_explicit_p0_80dps.py](scratch/thm_4c_leech_allp/certify_explicit_p0_80dps.py)):
$$\max_{b \in \{0, \dots, r_i\}} \|z^{(b)}\|_2^2 = W(R_i) = \frac{r_i H (H + 1)}{12}.$$
Every face $F_{1,a_0}$ is the $(r_1 - 1)$-simplex $\operatorname{conv}\{z^{(b)} : b \ne a_0\}$. Every 22D Voronoi facet slice $K_{h,v}(0) := K_h(0) \cap v^\perp$ ($v \in V(h) \cap (R_4 \cup R_6)$) is likewise a Cartesian product of orthogonal simplices:
- If $v = v_{1,b_0}$ ($b_0 \ne a_0$, $r_1 \ge 2$): $K_{h,v}(0) = F_{1, a_0, b_0} \times \prod_{j \ge 2} \Delta_j^\circ$ (omitting both $z^{(a_0)}$ and $z^{(b_0)}$ on component $1$; norm-$6$ iff $C(\widetilde{R}_1)_{a_0, b_0} = -1$, else norm-$4$).
- If $v = v_{j, b_0}$ ($j \ge 2$, always norm-$4$): $K_{h,v}(0) = F_{1, a_0} \times F_{j, b_0} \times \prod_{\ell \notin \{1, j\}} \Delta_\ell^\circ$.

Because $u \mapsto \|u\|_2^2$ is convex and $U_1, \dots, U_k$ are pairwise orthogonal, the maximum of $\|u\|_2^2$ on any product of simplices is the sum of component vertex maxima, and the uniform second moment on an $(m-1)$-simplex $S = \operatorname{conv}(z^{(i_1)}, \dots, z^{(i_m)})$ with vertex Gram matrix $G_{ab} = \langle z^{(a)}, z^{(b)} \rangle$ is given exactly by the Dirichlet$(1,\dots,1)$ identity:
$$\mathbb{E}_{z \sim S}[\|z\|_2^2] = \frac{1}{m(m+1)}\left(\sum_{a \in I} G_{aa} + \sum_{a, b \in I} G_{ab}\right). \tag{1.4}$$

**Proposition 1.1 (Universal 23-Niemeier Polar-Simplex Laws — Certified Exact $\mathbb{Q}$):**
Across all $23$ Niemeier deep-hole orbits $\mathcal{N}$ (verified in [certify_explicit_p0_80dps.py](scratch/thm_4c_leech_allp/certify_explicit_p0_80dps.py) with exact Smith–Minkowski–Siegel residual $M_{24} - (\frac{1}{|\mathrm{Co}_0|} + \sum_{\mathcal{N}} \frac{1}{g_0 g_1 g_2}) = 0$, exact $G m = 0$, and exact diagonal cross-check $G_{bb} = W(\widetilde{R}_i \setminus \{b\})$):
1. **Universal Maximum:** $\displaystyle M_h(\mathcal{N}) := \max_{v_* \in V(h)} \max_{u \in K_h(v_*)} \|u\|_2^2 = \sum_{i=1}^k \frac{r_i H(H+1)}{12} = 2 H(\mathcal{N})\bigl(H(\mathcal{N}) + 1\bigr)$ ($23/23$ orbits).
2. **Universal Facet-Weighted Second Moments:** Weighting each corner $(h, v_*)$ by $W(h; v_*)$ and each facet $v \in V(h)\setminus\{0\}$ by $\omega_v(h; v_*)$ (Section 1.5),
   $$\overline{\mathbb{E}}_{R_4}(\mathcal{N})\bigl[\|u\|_2^2\bigr] = \frac{7}{3}\,H(\mathcal{N}) \quad (23/23 \text{ orbits}), \qquad \overline{\mathbb{E}}_{R_6}(\mathcal{N})\bigl[\|u\|_2^2\bigr] = \frac{5}{2}\,H(\mathcal{N}) \quad (22/22 \text{ orbits with } H \ge 3).$$
   In particular, the ratio $\overline{\mathbb{E}}_{R_4}[\|u\|_2^2] / M_h = \frac{7}{6(H+1)}$ drops to $\frac{7}{282} \approx 0.02482$ on the dominant $D_{24}$ orbit ($40.3\times$ smaller than the worst-case vertex $M_{D_{24}} = 4324$).

### Exact 23-Niemeier Polar-Simplex & Slab Geometry Table (from [explicit_p0_receipt.json](scratch/thm_4c_leech_allp/explicit_p0_receipt.json))

| Niemeier $\mathcal{N}$ | $H$ | $M_h = 2H(H+1)$ | $\delta_h = \frac{1}{92(H+1)}$ | Slab-Edge Gap $2\delta_h - M_h\delta_h^2$ | $\min/\max \mathbb{E}_{K_h}[\|u\|_2^2]$ | $\overline{\mathbb{E}}_{R_4}[\|u\|_2^2] = \frac{7}{3}H$ | $\overline{\mathbb{E}}_{R_6}[\|u\|_2^2] = \frac{5}{2}H$ | $\overline{\theta}_6(\mathcal{N})$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $D_{24}$ | 46 | `4324` | `1/4324` | `1/4324` ($> 1/4900$) | `93.7633` / `103.0400` | `322/3` (`107.333`) | `115` | `66/529` |
| $D_{16}E_8$ | 30 | `1860` | `1/2852` | `1/2116` | `49.5139` / `67.0588` | `70` | `75` | `14/115` |
| $E_8^3$ | 30 | `1860` | `1/2852` | `1/2116` | `49.5139` / `67.0139` | `70` | `75` | `14/115` |
| $A_{24}$ | 25 | `1300` | `1/2392` | `67/110032` | `325/6` (`54.1667`) | `175/3` (`58.333`) | `125/2` (`62.5`) | `3/25` |
| $D_{12}^2$ | 22 | `1012` | `1/2116` | `35/48668` | `45.5513` / `49.0769` | `154/3` (`51.333`) | `55` | `30/253` |
| $A_{17}E_7$ | 18 | `684` | `1/1748` | `37/40204` | `35.1964` / `40.0179` | `42` | `45` | `8/69` |
| $D_{10}E_7^2$ | 18 | `684` | `1/1748` | `37/40204` | `35.1964` / `40.0909` | `42` | `45` | `8/69` |
| $A_{15}D_9$ | 16 | `544` | `1/1564` | `19/17986` | `33.4222` / `35.5556` | `112/3` (`37.333`) | `40` | `21/184` |
| $D_8^3$ | 14 | `420` | `1/1380` | `13/10580` | `29.3611` / `31.1111` | `98/3` (`32.667`) | `35` | `18/161` |
| $A_{12}^2$ | 13 | `364` | `1/1288` | `79/59248` | `169/6` (`28.1667`) | `91/3` (`30.333`) | `65/2` (`32.5`) | `33/299` |
| $A_{11}D_7E_6$ | 12 | `312` | `1/1196` | `10/6877` | `24.8571` / `26.5714` | `28` | `30` | `5/46` |
| $E_6^4$ | 12 | `312` | `1/1196` | `10/6877` | `24.8571` / `26.5714` | `28` | `30` | `5/46` |
| $A_9^2D_6$ | 10 | `220` | `1/1012` | `41/23276` | `21.1905` / `22.1429` | `70/3` (`23.333`) | `25` | `12/115` |
| $D_6^4$ | 10 | `220` | `1/1012` | `41/23276` | `21.1905` / `22.1429` | `70/3` (`23.333`) | `25` | `12/115` |
| $A_8^3$ | 9 | `180` | `1/920` | `83/42320` | `39/2` (`19.5000`) | `21` | `45/2` (`22.5`) | `7/69` |
| $A_7^2D_5^2$ | 8 | `144` | `1/828` | `7/3174` | `17.0667` / `17.6000` | `56/3` (`18.667`) | `20` | `9/92` |
| $A_6^4$ | 7 | `112` | `1/736` | `85/33856` | `91/6` (`15.1667`) | `49/3` (`16.333`) | `35/2` (`17.5`) | `15/161` |
| $A_5^4D_4$ | 6 | `84` | `1/644` | `43/14812` | `12.9000` / `13.2000` | `14` | `15` | `2/23` |
| $D_4^6$ | 6 | `84` | `1/644` | `43/14812` | `12.9000` / `13.2000` | `14` | `15` | `2/23` |
| $A_4^6$ | 5 | `60` | `1/552` | `29/8464` | `65/6` (`10.8333`) | `35/3` (`11.667`) | `25/2` (`12.5`) | `9/115` |
| $A_3^8$ | 4 | `40` | `1/460` | `11/2645` | `26/3` (`8.6667`) | `28/3` (`9.333`) | `10` | `3/46` |
| $A_2^{12}$ | 3 | `24` | `1/368` | `89/16928` | `13/2` (`6.5000`) | `7` | `15/2` (`7.5`) | `1/23` |
| $A_1^{24}$ | 2 | `12` | `1/276` | `15/2116` | `13/3` (`4.3333`) | `14/3` (`4.667`) | — | `0` |

---

## 1.3 Airtight Tangent-Cone Validity & Strict Pairwise Disjointness

For every deep hole $h \in \mathcal{H}_0$ of Coxeter number $H = H(h) \in \{2, \dots, 46\}$, define the closed slab:
$$S_{\delta_h}(h) := \bigl\{h - s u : u \in K_h(0),\; 0 \le s \le \delta_h\bigr\}, \qquad \delta_h := \frac{1}{92(H + 1)}. \tag{1.5}$$

### Lemma 1.1 (Exact Second-Closest Lattice Vector Gap)
*For every deep hole $h \in \mathcal{H}_0$ with Coxeter number $H$, we have $H h \in \Lambda_{24}$ and, for every lattice vector $v \in \Lambda_{24} \setminus V(h)$,*
$$\|v - h\|_2^2 - 2 \ge \frac{2}{H}.$$

**Proof.** In component $1$ (containing $v_{1,a_0} = 0$), the extended Cartan nullspace relation $\sum_{a=0}^{r_1} m_{1,a}(v_{1,a} - h) = 0$ rearranges to $H h = \sum_{a \ne a_0} m_{1,a} v_{1,a}$. Since $v_{1,a} \in \Lambda_{24}$ and $m_{1,a} \in \mathbb{Z}$, we have $H h \in \Lambda_{24}$. Now take any $v \in \Lambda_{24}$. Because $\Lambda_{24}$ is even ($\|v\|_2^2 \in 2\mathbb{Z}$) and integral ($\langle v, H h \rangle \in \mathbb{Z}$),
$$H\bigl(\|v - h\|_2^2 - 2\bigr) = H\bigl(\|v\|_2^2 - 2\langle v, h \rangle\bigr) = H\|v\|_2^2 - 2\langle v, Hh \rangle \in 2\mathbb{Z}.$$
Since $R_{\mathrm{cov}}^2 = 2$, any $v \in \Lambda_{24} \setminus V(h)$ satisfies $\|v - h\|_2^2 > 2$, so $H(\|v - h\|_2^2 - 2) \ge 2$, i.e. $\|v - h\|_2^2 - 2 \ge 2/H$. $\square$

### Lemma 1.2 (Tangent-Cone Validity & Exact Local Facet Identity)
*If $0 < \delta_h < \frac{1}{H(2H+1)}$, then for every $x = h - s u \in S_{\delta_h}(h)$ and every $v \in \Lambda_{24} \setminus V(h)$, we have strictly $\|x - v\|_2^2 > \|x\|_2^2$. Consequently:*
1. $S_{\delta_h}(h) = \mathcal{V}(\Lambda_{24}) \cap \{x \in \mathbb{R}^{24} : \langle h, x \rangle \ge 2 - \delta_h\}$.
2. *For every $v \in R(\Lambda_{24})$, $F_v \cap S_{\delta_h}(h) = \emptyset$ if $v \notin V(h)$, and $F_v \cap S_{\delta_h}(h) = \{h - s u : u \in K_{h,v}(0),\; 0 \le s \le \delta_h\}$ if $v \in V(h)\setminus\{0\}$.*

**Proof.** Let $x = h - s u \in S_{\delta_h}(h)$ ($u \in K_h(0)$, $0 \le s \le \delta_h$) and $v \in \Lambda_{24} \setminus V(h)$. Set $\gamma := \|v - h\|_2^2 - 2$; by Lemma 1.1, $\gamma \ge \gamma_0 := 2/H$. Expanding around $h$ ($\|h\|_2^2 = 2$, $\langle h, u \rangle = 1$):
$$\|x - v\|_2^2 - \|x\|_2^2 = \|(h - v) - s u\|_2^2 - \|h - s u\|_2^2 = \gamma + 2 s \langle v, u \rangle = \gamma + 2s + 2s\langle v - h, u \rangle.$$
By Cauchy–Schwarz, $|\langle v - h, u \rangle| \le \|v - h\|_2 \|u\|_2 = \sqrt{2 + \gamma}\,\|u\|_2$, so $\|x - v\|_2^2 - \|x\|_2^2 > 0$ holds whenever
$$s\|u\|_2 < \frac{\gamma + 2s}{2\sqrt{2 + \gamma}} =: \varphi_s(\gamma).$$
Since $s \le \delta_h < \frac{1}{H(2H+1)} \le \frac{1}{10} < 2$, we have $\varphi_s'(\gamma) = \frac{\gamma + 4 - 2s}{4(2 + \gamma)^{3/2}} > 0$ for all $\gamma \ge 0$. Thus $\inf_{\gamma \ge 2/H} \varphi_s(\gamma) = \varphi_s(2/H) = \frac{1/H + s}{\sqrt{2(H+1)/H}}$. Meanwhile, by Proposition 1.1, $\|u\|_2 \le \sqrt{M_h} = \sqrt{2 H (H+1)}$. Therefore,
$$s\|u\|_2 \le s\sqrt{2 H(H+1)} < \frac{1/H + s}{\sqrt{2(H+1)/H}} \iff 2 s (H + 1) < \frac{1}{H} + s \iff s < \frac{1}{H(2H+1)},$$
which holds for all $s \in [0, \delta_h]$.

This proves $S_{\delta_h}(h) \subseteq \mathcal{V}(\Lambda_{24})$ (as $x \in h - C_h(0)$ already satisfies $\|x - v\|_2^2 \ge \|x\|_2^2$ for all $v \in V(h)$). Conversely, every $x \in \mathcal{V}(\Lambda_{24})$ satisfies $\langle x, v \rangle \le \frac{1}{2}\|v\|_2^2 = \langle h, v \rangle$ for all $v \in V(h)\setminus\{0\}$, i.e., $\mathcal{V}(\Lambda_{24}) \subseteq h - C_h(0)$; moreover, by Cauchy–Schwarz, $\langle h, x \rangle \le \|h\|_2 \|x\|_2 \le 2$ (since $\|h\|_2^2 = 2$ and $\|x\|_2^2 \le R_{\mathrm{cov}}^2 = 2$), so $s := 2 - \langle h, x \rangle \ge 0$ (with $s = 0 \iff x = h$). Intersecting with $\{\langle h, x \rangle \ge 2 - \delta_h\}$ gives $S_{\delta_h}(h) = \mathcal{V}(\Lambda_{24}) \cap \{\langle h, x \rangle \ge 2 - \delta_h\}$, and strictness $\|x - v\|_2^2 > \|x\|_2^2$ for $v \notin V(h)$ proves claim (2). $\square$

### Lemma 1.3 (Barycentric Separation & Strict Pairwise Disjointness)
*For any two distinct deep holes $h, h' \in \mathcal{H}_0$ with Coxeter numbers $H, H' \in \{2, \dots, 46\}$:*
$$\|h' - h\|_2^2 \ge \frac{2}{H H'} \ge \frac{2}{46^2}. \tag{1.6}$$
*Moreover, with the universal slab thickness $\delta_h := \frac{1}{92(H+1)}$:*
1. $\delta_h < \frac{1}{H(2H+1)}$ *(Lemma 1.2 holds strictly for all $23$ orbits).*
2. *The closed slabs $\{S_{\delta_h}(h) : h \in \mathcal{H}_0\}$ are strictly pairwise disjoint: $S_{\delta_h}(h) \cap S_{\delta_{h'}}(h') = \emptyset$ for all $h \ne h'$.*
3. *Every slab-edge point $x = h - \delta_h u$ ($u \in K_h(0)$) satisfies $2 - \|x\|_2^2 \ge \frac{1}{4324} > \frac{1}{4900}$, and every $x = h - s u \in S_{\delta_h}(h)$ satisfies $s\|u\|_2^2 \le \delta_h M_h \le 1 < 2$, hence $\|x\|_2^2 \le 2$.*

**Proof.** Pick any component $i \in \{1, \dots, k'\}$ of $h'$ with vertices $v'_{i,a} \in V(h')$ and Kac marks $m'_{i,a} \in \mathbb{Z}_{>0}$ ($\sum_{a=0}^{r'_i} m'_{i,a} = H'$, $\sum_{a=0}^{r'_i} m'_{i,a}(v'_{i,a} - h') = 0$). Expanding $\|v'_{i,a} - h\|_2^2 = \|(v'_{i,a} - h') + (h' - h)\|_2^2$ and summing with weights $m'_{i,a}$ kills the cross-term identically:
$$\sum_{a=0}^{r'_i} m'_{i,a}\bigl(\|v'_{i,a} - h\|_2^2 - 2\bigr) = \sum_{a=0}^{r'_i} m'_{i,a}\bigl(\|v'_{i,a} - h'\|_2^2 - 2\bigr) + 2\Bigl\langle \sum_{a=0}^{r'_i} m'_{i,a}(v'_{i,a} - h'),\; h' - h \Bigr\rangle + H'\|h' - h\|_2^2 = H'\|h' - h\|_2^2.$$
Because $h' \ne h$, the right-hand side is strictly positive, so at least one vertex $v'_{i,a}$ lies in $\Lambda_{24} \setminus V(h)$ (every other term has $\|v'_{i,b} - h\|_2^2 - 2 \ge 0$ since $R_{\mathrm{cov}}^2 = 2$). Applying Lemma 1.1 to that vertex and $m'_{i,a} \ge 1$ yields $H'\|h' - h\|_2^2 \ge \frac{2}{H}$, proving (1.6).

Now verify (1)–(3) for $\delta_h = \frac{1}{92(H+1)}$ and $1 \le H \le 46$:
1. $92(H+1) - H(2H+1) = (46 - H)(2H + 1) + 46 > 0$, so $\delta_h < \frac{1}{H(2H+1)}$.
2. For any $x = h - s u \in S_{\delta_h}(h)$,
   $$\|x - h\|_2 = s\|u\|_2 \le \delta_h \sqrt{M_h} = \frac{\sqrt{2 H (H+1)}}{92(H+1)} = \frac{1}{46\sqrt{2}}\sqrt{\frac{H}{H+1}} < \frac{1}{46\sqrt{2}}.$$
   Hence if $x \in S_{\delta_h}(h) \cap S_{\delta_{h'}}(h')$ with $h \ne h'$, the triangle inequality yields $\|h' - h\|_2 \le \|x - h\|_2 + \|x - h'\|_2 < \frac{\sqrt{2}}{46} \le \sqrt{\frac{2}{H H'}}$, contradicting (1.6).
3. For any $u \in K_h(0)$, $2 - \|h - \delta_h u\|_2^2 = 2\delta_h - \delta_h^2\|u\|_2^2 \ge 2\delta_h - M_h\delta_h^2 = \frac{2(92 - H)}{92^2(H+1)}$, which is strictly decreasing in $H \in [2, 46]$ and achieves its minimum at $H = 46$: $\frac{2 \cdot 46}{92^2 \cdot 47} = \frac{1}{4324} > \frac{1}{4900}$. Finally, $\delta_h M_h = \frac{2H(H+1)}{92(H+1)} = \frac{H}{46} \le 1 < 2$. $\square$

---

## 1.4 Tier U (Zero-Census) Shallow-Hole Bound & Complement $\mathcal{K}_\delta$

### Lemma 1.4 (Unconditional Shallow-Hole Radius Bound — Zero 284-Orbit Census)
*Every shallow hole (non-deep vertex) $x_*$ of $\mathcal{V}(\Lambda_{24})$ satisfies*
$$\|x_*\|_2^2 \le 2 - \frac{1}{4900} = \frac{9799}{4900}. \tag{1.7}$$
*(This proof assumes neither simpliciality of $V(x_*)$ nor $x_* \in \operatorname{conv}(V(x_*))$, and uses zero shallow-hole orbit tables.)*

**Proof.** Let $x_* \in \mathcal{V}(\Lambda_{24})$ be a vertex with $R^2 := \|x_*\|_2^2 < 2$ and Delaunay vertex set $V(x_*) := \{v \in \Lambda_{24} : \|v - x_*\|_2^2 = R^2\}$. Since $x_*$ is a vertex of the 24-dimensional polytope $\mathcal{V}(\Lambda_{24})$, $\operatorname{aff}(V(x_*)) = \mathbb{R}^{24}$, so we may choose an affinely independent subset $S = \{v_1, \dots, v_{25}\} \subseteq V(x_*)$ of size $25$.

For any $i \ne j$ in $S$, the triangle inequality gives $\|v_i - v_j\|_2 \le \|v_i - x_*\|_2 + \|v_j - x_*\|_2 = 2R < 2\sqrt{2}$, so $\|v_i - v_j\|_2^2 < 8$. Since $\Lambda_{24}$ is even with minimal squared norm $4$, $\|v_i - v_j\|_2^2 \in \{4, 6\}$. Forming the $25 \times 25$ Gram matrix $G_{ij} := \langle v_i - x_*, v_j - x_* \rangle = R^2 - \frac{1}{2}\|v_i - v_j\|_2^2$ ($i \ne j$), $G_{ii} = R^2$, we obtain the exact matrix decomposition:
$$C_S := G_S + (2 - R^2)\mathbf{1}\mathbf{1}^\top \in \mathbb{Z}^{25 \times 25}, \qquad (C_S)_{ii} = 2, \quad (C_S)_{ij} \in \{0, -1\} \;\; (i \ne j).$$
Both $G_S \succeq 0$ and $(2 - R^2)\mathbf{1}\mathbf{1}^\top \succeq 0$ (as $2 - R^2 > 0$). If $C_S u = 0$ for some $u \in \mathbb{R}^{25}$, then $0 = u^\top G_S u + (2 - R^2)(\mathbf{1}^\top u)^2$ forces $G_S u = 0$ (i.e., $\sum_{i=1}^{25} u_i(v_i - x_*) = 0$) and $\mathbf{1}^\top u = 0$, hence $\sum_{i=1}^{25} u_i v_i = 0$ and $\sum_{i=1}^{25} u_i = 0$; by affine independence of $S$, $u = 0$. Therefore **$C_S \succ 0$ is strictly positive definite**.

A symmetric positive-definite integer matrix with diagonal $2$ and off-diagonal entries in $\{0, -1\}$ is the Cartan matrix of a finite simply-laced (ADE) root system $\Delta = R_1 \oplus \dots \oplus R_k$ of total rank $\sum_{i=1}^k r_i = 25$. Since $S \subset \mathbb{R}^{24}$ has $25$ vectors, $\operatorname{rank}(G_S) \le 24$, so $\det(G_S) = 0$. By the Matrix Determinant Lemma:
$$0 = \det\bigl(C_S - (2 - R^2)\mathbf{1}\mathbf{1}^\top\bigr) = \det(C_S)\cdot\Bigl(1 - (2 - R^2)\,\mathbf{1}^\top C_S^{-1} \mathbf{1}\Bigr) \implies 2 - R^2 = \frac{1}{W(\Delta)},$$
where $W(\Delta) := \mathbf{1}^\top C_S^{-1} \mathbf{1} = \sum_{i=1}^k W(R_i)$. Evaluating $W(R) = \frac{r H (H+1)}{12}$ across all $50$ irreducible finite ADE atoms of rank $r \le 25$ (explicitly verified by exact $\mathbb{Q}$ Gauss–Jordan inversion with Sylvester SPD pivot checks in [certify_explicit_p0_80dps.py](scratch/thm_4c_leech_allp/certify_explicit_p0_80dps.py)):
- $W(A_r)/r = \frac{(r+1)(r+2)}{12} \le \frac{26 \cdot 27}{12} = 58.5 < 196$ ($1 \le r \le 25$),
- $W(E_6)/6 = 13$, $W(E_7)/7 = 28.5$, $W(E_8)/8 = 77.5$ (all $< 196$),
- $W(D_r)/r = \frac{(r-1)(2r-1)}{6} \le \frac{24 \cdot 49}{6} = 196$ ($4 \le r \le 25$), with equality uniquely at $R = D_{25}$.

Summing over components gives $W(\Delta) = \sum_{i=1}^k W(R_i) \le 196 \sum_{i=1}^k r_i = 196 \cdot 25 = 4900$, proving $R^2 = 2 - \frac{1}{W(\Delta)} \le 2 - \frac{1}{4900}$. $\square$

### Lemma 1.5 (Complement Polytope $\mathcal{K}_\delta$ & Exact Negative Floor)
*Define the complement polytope*
$$\mathcal{K}_\delta := \mathcal{V}(\Lambda_{24}) \cap \bigcap_{h \in \mathcal{H}_0} \bigl\{x \in \mathbb{R}^{24} : \langle h, x \rangle \le 2 - \delta_h\bigr\}.$$
*Then $\max_{x \in \mathcal{K}_\delta} \|x\|_2^2 \le 2 - \eta_\delta$ with $\eta_\delta := \frac{1}{4900}$, and for every real $p \ge 2$:*
$$\Psi_{\mathcal{K}_\delta}(p) := \sum_{v \in R_6} \rho_6 \int_{F_v \cap \mathcal{K}_\delta} f_6(\|\xi\|_2^2)\,d\mathcal{H}^{23}(\xi) + \sum_{v \in R_4} \rho_4 \int_{F_v \cap \mathcal{K}_\delta} f_4(\|\xi\|_2^2)\,d\mathcal{H}^{23}(\xi) \ge -24(2 - 25\eta_\delta)(2 - \eta_\delta)^{(p-2)/2}. \tag{1.8}$$

**Proof.** $\mathcal{K}_\delta$ is a compact convex polytope, so the convex function $x \mapsto \|x\|_2^2$ attains its maximum on $\mathcal{K}_\delta$ at an extreme point (vertex) $x_*$. By Lemma 1.3(2), the closed slabs $S_{\delta_h}(h) = \mathcal{V}(\Lambda_{24}) \cap \{\langle h, x \rangle \ge 2 - \delta_h\}$ are strictly pairwise disjoint, so no two slab hyperplanes $H_h := \{\langle h, x \rangle = 2 - \delta_h\}$ intersect inside $\mathcal{V}(\Lambda_{24})$. Thus any vertex $x_*$ of $\mathcal{K}_\delta$ falls into one of two cases:
- **Case A ($x_* \notin \bigcup_{h} H_h$):** All active constraints at $x_*$ are Voronoi facets of $\mathcal{V}(\Lambda_{24})$, so $x_*$ is a vertex of $\mathcal{V}(\Lambda_{24})$ with $\langle h, x_* \rangle < 2 - \delta_h < 2$ for all $h \in \mathcal{H}_0$, i.e., a shallow hole. By Lemma 1.4, $\|x_*\|_2^2 \le 2 - 1/4900$.
- **Case B ($x_* \in H_h$ for a unique $h \in \mathcal{H}_0$):** Since $\mathcal{K}_\delta \cap H_h = S_{\delta_h}(h) \cap H_h = \{h - \delta_h u : u \in K_h(0)\}$ is a face of $\mathcal{K}_\delta$, $x_*$ must be an extreme point of this face, i.e., $x_* = h - \delta_h u$ for $u \in \operatorname{vert}(K_h(0))$. By Lemma 1.3(3), $\|x_*\|_2^2 \le 2 - 1/4324 < 2 - 1/4900$.

Hence $\max_{x \in \mathcal{K}_\delta} \|x\|_2^2 \le 2 - \eta_\delta$ ($\eta_\delta = 1/4900$). Now in $\Psi_{\mathcal{K}_\delta}(p)$, drop the strictly nonnegative $R_6$ sum ($f_6 \ge 0$). On $F_v \cap \mathcal{K}_\delta$ ($v \in R_4$), $r^2 = \|\xi\|_2^2 \in [0, 2 - \eta_\delta]$ satisfies $-f_4(r^2) \le \max(0, (r^2)^{(p-2)/2}(25 r^2 - 48)) \le (2 - \eta_\delta)^{(p-2)/2}(2 - 25\eta_\delta)$ (as $2 - \eta_\delta > 48/25$ and both factors are nonnegative and nondecreasing on $[48/25, 2 - \eta_\delta]$). Finally, $\sum_{v \in R_4} \rho_4 \mathcal{H}^{23}(F_v \cap \mathcal{K}_\delta) \le \sum_{v \in R(\Lambda_{24})} \rho_v \mathcal{H}^{23}(F_v) = 24\,\mathrm{Vol}(\mathcal{V}(\Lambda_{24})) = 24$, yielding (1.8). $\square$

---

## 1.5 Within-Cell Facet Bounds, Edmundson–Madansky Sharpening, & Real-$p$ Monotonicity

By Lemmas 1.2 and 1.3, each Voronoi facet $F_v$ partitions (up to 22D boundaries of $\mathcal{H}^{23}$-measure zero) into $F_v = \bigl(\bigsqcup_{h \in \mathcal{H}_0 : v \in V(h)} (F_v \cap S_{\delta_h}(h))\bigr) \sqcup (F_v \cap \mathcal{K}_\delta)$.

On each active facet slab $F_v \cap S_{\delta_h}(h) = \{h - s u : s \in [0, \delta_h],\; u \in K_{h,v}(0)\}$, let $h_\perp := h - \frac{1}{2} v \in v^\perp$ ($\|h_\perp\|_2 = \sqrt{2 - \rho_v^2}$). Slicing $C_h(0) \cap v^\perp$ by $\langle h_\perp, w \rangle = s$ gives coarea factor $1/\|h_\perp\|_2$, so
$$\rho_v\,d\mathcal{H}^{23}(\xi) = \frac{\rho_v}{\|h_\perp\|_2}\,\mathcal{H}^{22}\bigl(K_{h,v}(0)\bigr)\,s^{22}\,ds\,d\mu_{K_{h,v}}(u),$$
where $\mu_{K_{h,v}}$ is the uniform probability measure on $K_{h,v}(0)$. As in Paper #4 Theorem 4 Steps 2–3, the distance from $p_0 := h/2 \in K_h(0)$ to the 22-face $K_{h,v}(0)$ inside $\{u : \langle h, u \rangle = 1\}$ is $d(p_0, K_{h,v}(0)) = \frac{\rho_v}{\sqrt{2}\|h_\perp\|_2}$, hence
$$\frac{\rho_v}{\|h_\perp\|_2}\,\mathcal{H}^{22}\bigl(K_{h,v}(0)\bigr) = 23\sqrt{2}\,\mathrm{Vol}_{23}\bigl(\operatorname{conv}(\{p_0\} \cup K_{h,v}(0))\bigr) = \frac{W(h; 0)}{22!\,2^{23}}\,\omega_v(h; 0),$$
where $W(h; 0) = 2^{24}\cdot 23!\,\frac{r_1 m_{1,a_0}}{H}\prod_{i=1}^k \mathrm{Vol}_{r_i}(\Delta_i^\circ)$ and the exact barycentric facet shares are:
$$\omega_{v_{1,b_0}} = \begin{cases} \frac{3(r_1 - 1) m_{1,b_0}}{46 H} & (b_0 \sim a_0,\; v \in R_6), \\ \frac{(r_1 - 1) m_{1,b_0}}{23 H} & (b_0 \not\sim a_0,\; v \in R_4), \end{cases} \qquad \omega_{v_{j,b_0}} = \frac{r_j m_{j,b_0}}{23 H} \;\; (j \ge 2,\; v \in R_4),$$
satisfying $\sum_{v \in V(h) \cap (R_4 \cup R_6)} \omega_v(h; 0) = 1$ identically (verified in exact $\mathbb{Q}$ for every corner of every orbit).

Now set $q := p - 2 > 0$, substitute $t := q s \in [0, q\delta_h]$, and normalize the entire inequality $\Psi(p) > 0$ by dividing by $2^{q/2} q^{-23} > 0$:
$$\widetilde{\Psi}(q) := 2^{-q/2} q^{23} \Psi(q + 2) \ge \sum_{\mathcal{N}=1}^{23} \sum_{(v_*, v) \in R_6} w_{h, v_*, v}\, \widetilde{I}_6(h, v_*, v; q) - \sum_{\mathcal{N}=1}^{23} \sum_{(v_*, v) \in R_4} w_{h, v_*, v}\, \widetilde{I}_4^{\mathrm{mag}}(h, v_*, v; q) - E_{\mathrm{comp}}(q), \tag{1.9}$$
where $w_{h,v_*,v} := N_{\mathrm{holes}}(\mathcal{N})\,W(h_{\mathcal{N}}; v_*)\,\omega_v(h_{\mathcal{N}}; v_*)$, $\sum w = C_{\Lambda_{24}}$, $\sum_{R_6} w = \theta_6^{(\infty)} C_{\Lambda_{24}}$, and:
- $\displaystyle E_{\mathrm{comp}}(q) := 24(2 - 25\eta_\delta)\,q^{23}\left(1 - \frac{\eta_\delta}{2}\right)^{q/2}$,
- $\displaystyle \widetilde{I}_6(K; q) := \frac{22}{22!\,2^{23}}\int_0^{q\delta_h} t^{22}\,\mathbb{E}_{u \sim K}\!\left[\left(1 - \frac{t}{q} + \frac{t^2\|u\|_2^2}{2 q^2}\right)^{q/2}\right] dt$,
- $\displaystyle \widetilde{I}_4^{\mathrm{mag}}(K; q) := \frac{2}{22!\,2^{23}}\int_0^{q\delta_h} t^{22}\,\mathbb{E}_{u \sim K}\!\left[\left(1 - \frac{t}{q} + \frac{t^2\|u\|_2^2}{2 q^2}\right)^{q/2}\right] dt$.

Define the elementary normalized upper incomplete Gamma tail $\mathcal{T}_{23}(a) := \frac{\Gamma(23, a)}{22!} = e^{-a}\sum_{k=0}^{22}\frac{a^k}{k!}$, which satisfies the exact integral identity $\frac{1}{22!\,2^{23}}\int_a^b t^{22} e^{-\beta t}\,dt = (2\beta)^{-23}\bigl(\mathcal{T}_{23}(\beta a) - \mathcal{T}_{23}(\beta b)\bigr)$ for every $\beta > 0$ and $0 \le a \le b \le \infty$.

Fix a candidate certification threshold $P_0 > 2$, $Q_0 := P_0 - 2$, and parameters $0 < T_6 \le Q_0 \delta_{\min}$, $0 = T_0 < T_1 < \dots < T_L = T_{\max} \le Q_0 \delta_{\min}$ (with $\delta_{\min} = 1/4324$). We bound each of the three terms in (1.9) **uniformly for all real $q \ge Q_0$**:

1. **Complement Term $E_{\mathrm{comp}}(q)$ (Condition M1):**
   $\frac{d}{dq}\ln E_{\mathrm{comp}}(q) = \frac{23}{q} + \frac{1}{2}\ln(1 - \eta_\delta/2)$. Whenever $\frac{23}{Q_0} + \frac{1}{2}\ln(1 - \eta_\delta/2) < 0$ (verified directly in 80-dps `mpmath.iv`; holds for all $Q_0 > 450{,}800$), $E_{\mathrm{comp}}(q)$ is strictly decreasing on $[Q_0, \infty)$, so:
   $$E_{\mathrm{comp}}(q) \le E_{\mathrm{comp}}(Q_0) \qquad \forall \text{ real } q \ge Q_0. \tag{1.10}$$

2. **$R_6$ Facet Lower Bound (Condition M2):**
   Since $\frac{t^2\|u\|_2^2}{2 q^2} \ge 0$ and $[0, T_6] \subseteq [0, Q_0 \delta_h] \subseteq [0, q\delta_h]$ for all $q \ge Q_0$:
   $$\left(1 - \frac{t}{q} + \frac{t^2\|u\|_2^2}{2 q^2}\right)^{q/2} \ge \left(1 - \frac{t}{q}\right)^{q/2} \ge \left(1 - \frac{t}{Q_0}\right)^{Q_0/2} \qquad \forall t \in [0, T_6],\; \forall q \ge Q_0.$$
   *(Proof of monotonicity in $q$: setting $x = t/q \in (0, 1)$, $\frac{d}{dq}\bigl[\frac{q}{2}\ln(1 - t/q)\bigr] = \frac{1}{2}\bigl(\ln(1 - x) + \frac{x}{1-x}\bigr) > 0$, because $h(x) := \ln(1-x) + \frac{x}{1-x}$ satisfies $h(0)=0$ and $h'(x) = \frac{x}{(1-x)^2} > 0$.)*
   Next, for $x = t/Q_0 \in [0, T_6/Q_0] \subset [0, 1)$, $\ln(1 - x) = -x - x^2 \sum_{m=0}^\infty \frac{x^m}{m+2} \ge -x - \frac{x^2}{2(1-x)} \ge -x\bigl(1 + \frac{T_6}{2(Q_0 - T_6)}\bigr)$. Multiplying by $Q_0/2$ yields $(1 - t/Q_0)^{Q_0/2} \ge e^{-\beta_6 t}$ with $\beta_6 := \frac{1}{2}\bigl(1 + \frac{T_6}{2(Q_0 - T_6)}\bigr)$, hence for every real $q \ge Q_0$:
   $$\widetilde{I}_6(K; q) \ge 22\,(2\beta_6)^{-23}\bigl(1 - \mathcal{T}_{23}(\beta_6 T_6)\bigr). \tag{1.11}$$

3. **$R_4$ Facet Upper Bound via Edmundson–Madansky Sharpening (Condition M3):**
   For every $t \in [0, q\delta_h]$ (so $s = t/q \in [0, \delta_h]$) and $u \in K$, using $\ln(1 - s) \le -s$ and $\ln(1 + y) \le y$ ($y \ge 0$):
   $$\left(1 - \frac{t}{q} + \frac{t^2\|u\|_2^2}{2 q^2}\right)^{q/2} = \left(1 - \frac{t}{q}\right)^{q/2}\left(1 + \frac{t^2\|u\|_2^2}{2 q^2(1 - t/q)}\right)^{q/2} \le e^{-t/2}\exp\!\left(\frac{t^2\|u\|_2^2}{4 q(1 - \delta_h)}\right).$$
   Set $\alpha := \frac{t^2}{4 q(1 - \delta_h)} \ge 0$, $M_K := \max_{u \in K}\|u\|_2^2$, and $\mu_K := \mathbb{E}_{u \sim K}[\|u\|_2^2]$. Because $z \mapsto e^{\alpha z}$ is convex on $[0, M_K]$, the **Edmundson–Madansky chord inequality** gives pointwise for every $z \in [0, M_K]$:
   $$e^{\alpha z} \le 1 + \frac{e^{\alpha M_K} - 1}{M_K}\,z \implies \mathbb{E}_{u \sim K}\!\left[e^{\alpha\|u\|_2^2}\right] \le 1 + \frac{\mu_K}{M_K}\bigl(e^{\alpha M_K} - 1\bigr). \tag{1.12}$$
   *(Setting $\mu_K / M_K \mapsto 1$ recovers the naive uniform bound $\mathbb{E}_K[e^{\alpha\|u\|_2^2}] \le e^{\alpha M_K}$.)*

   Integrating the "$1$" term gives $\frac{1}{22!\,2^{23}}\int_0^{q\delta_h} t^{22} e^{-t/2}\,dt \le 1$ (independent of $q$). For the excess integral $\frac{1}{22!\,2^{23}}\int_0^{q\delta_h} t^{22} e^{-t/2}(e^{\alpha M_K} - 1)\,dt$, split $[0, q\delta_h] = \bigcup_{j=1}^L [T_{j-1}, T_j] \cup [T_L, q\delta_h]$:
   - **On each fixed bin $[T_{j-1}, T_j]$ ($j = 1, \dots, L$):** for all real $q \ge Q_0$ and $t \in [T_{j-1}, T_j]$, $\alpha M_K \le \gamma_{K, j}\,t$ with $\gamma_{K, j} := \frac{T_j M_K}{4 Q_0 (1 - \delta_h)}$. Provided $\beta_{K, j} := \frac{1}{2} - \gamma_{K, j} > 0$,
     $$\frac{1}{22!\,2^{23}}\int_{T_{j-1}}^{T_j} t^{22} e^{-t/2}(e^{\alpha M_K} - 1)\,dt \le (2\beta_{K,j})^{-23}\bigl(\mathcal{T}_{23}(\beta_{K,j} T_{j-1}) - \mathcal{T}_{23}(\beta_{K,j} T_j)\bigr) - \bigl(\mathcal{T}_{23}(T_{j-1}/2) - \mathcal{T}_{23}(T_j/2)\bigr).$$
   - **On the tail $[T_L, q\delta_h]$:** for all real $q \ge Q_0$ and $t \in [T_L, q\delta_h]$, we have $t/q \le \delta_h$, so $\alpha M_K = \frac{t}{q}\cdot\frac{M_K}{4(1-\delta_h)}\,t \le \gamma_{K,\mathrm{tail}}\,t$ with $\gamma_{K,\mathrm{tail}} := \frac{\delta_h M_K}{4(1 - \delta_h)}$. Since $M_K \le M_h = 2H(H+1)$ and $\delta_h = \frac{1}{92(H+1)}$, we have $\delta_h M_K \le \delta_h M_h = \frac{H}{46}$, hence $\gamma_{K,\mathrm{tail}} \le \frac{H/46}{4(1 - \frac{1}{92(H+1)})} = \frac{H(H+1)}{2(92H + 91)}$, which is strictly increasing on $H \in [2, 46]$ and attains its joint maximum at $H = 46$ (where $\delta_h M_h = 1$ and $\delta_h = 1/4324$), giving $\gamma_{K,\mathrm{tail}} \le \frac{1}{4(1 - 1/4324)} < 0.25006 < \frac{1}{2}$. Hence $\beta_{K,\mathrm{tail}} := \frac{1}{2} - \gamma_{K,\mathrm{tail}} > 0.24994 > 0$, and dropping $-1$ and extending $[T_L, q\delta_h]$ to $[T_L, \infty)$ gives the $q$-independent bound:
     $$\frac{1}{22!\,2^{23}}\int_{T_L}^{q\delta_h} t^{22} e^{-t/2}(e^{\alpha M_K} - 1)\,dt \le (2\beta_{K,\mathrm{tail}})^{-23}\,\mathcal{T}_{23}(\beta_{K,\mathrm{tail}} T_L).$$

   Summing over all bins and the tail yields an explicit elementary upper bound $\operatorname{Excess}_{Q_0}(H, M_K)$ that depends only on $(H, M_K)$ (only $21$ distinct classes across all $23$ Niemeier orbits!), giving for **every real $q \ge Q_0$**:
   $$\sum_{R_4} w_K\,\widetilde{I}_4^{\mathrm{mag}}(K; q) \le 2\sum_{(H, M_K)} \left[\Bigl(\sum_{K \in (H, M_K)} w_K\Bigr) + \Bigl(\sum_{K \in (H, M_K)} w_K \frac{\mu_K}{M_K}\Bigr)\operatorname{Excess}_{Q_0}(H, M_K)\right]. \tag{1.13}$$

---

## 1.6 80-dps Outward-Rounded `mpmath.iv` Certification & Negative Controls

Executing `python3 -B certify_explicit_p0_80dps.py` (exact `fractions.Fraction` + 80-dps outward-rounded `mpmath.iv`, $L = 60$ uniform bins on $[0, 300]$, $T_6 = 160$, single CPU core, `31.77 MiB` peak RSS, `0.0 MiB` swap delta, `48.81 s` total wall time; matching [explicit_p0_receipt.json](scratch/thm_4c_leech_allp/explicit_p0_receipt.json)) certifies:

### Theorem 1.6 (First Explicit Unconditional Finite $P_0$ for $\Lambda_{24}$ — Tier U)
*For every real $p \ge P_0 = \mathbf{4{,}282{,}353}$, the Leech lattice $\Lambda_{24}$ is a strict local minimizer of the $L^p$ quantization functional ($\kappa_p(\Lambda_{24}) > 0$).*

| Configuration (`n_bins=60, T_max=300, T6=160`) | $P_0$ | Certified? | $\widetilde{\Psi}_{\mathrm{lb}}(Q_0)$ (80-dps `iv` lower) | $R_4 / R_{4,\infty}$ (ub) | $R_6$ Factor (lb) | Complement Error (ub) | Max Rel IV Width |
|---|---:|:---:|---:|---:|---:|---:|---:|
| **Tier U Sharpened (minimal)** | **`4,282,353`** | **PASS** | **`+5.237539e+54`** | `1.016682` | `0.999570` | `2.070882e+59` | `3.85e-76` |
| Tier U Sharpened ($P_0 - 1$ sharpness check) | `4,282,352` | FAIL | `-4.218827e+54` | `1.016682` | `0.999570` | `2.070977e+59` | `3.85e-76` |
| **Tier U Sharpened (clean milestone)** | **`4,282,500`** | **PASS** | **`+1.390642e+57`** | `1.016681` | `0.999570` | `2.057031e+59` | `3.83e-76` |
| **Tier U Naive Uniform** ($\mu_K/M_K \mapsto 1$) | **`4,667,599`** | **PASS** | **`+4.478584e+52`** | `1.543053` | `0.999606` | `4.364552e+51` | `1.09e-78` |
| Tier U Naive Uniform ($P_0^{\mathrm{naive}} - 1$) | `4,667,598` | FAIL | `-1.641394e+52` | `1.543053` | `0.999606` | `4.364753e+51` | `1.08e-78` |

*Auxiliary monotonicity bounds verified at $P_0 = 4{,}282{,}353$:*
- Complement log-derivative: $\frac{23}{Q_0} + \frac{1}{2}\ln(1 - \frac{1}{9800}) \le -4.5652 \times 10^{-5} < 0$.
- Minimum bin decay rate: $\min \beta_{K,j} \ge 0.424253 > 0$; minimum tail decay rate: $\min \beta_{K,\mathrm{tail}} \ge 0.249942 > 0$.
- Comparison with absolute Tier U complement floor: solving $24(2 - \frac{25}{4900}) q^{23}(1 - \frac{1}{9800})^{q/2} = (24\theta_6^{(\infty)} - 2) C_{\Lambda_{24}}$ (zero within-cell remainder) yields $p_{\mathrm{floor}} = 4{,}281{,}698.2$. Our sharpened Tier U certificate $P_0 = 4{,}282{,}353$ lies within **655 units (`0.0153%`)** of this fundamental floor.

**Four Deliberate Negative Controls (4/4 Passed / Failed Closed):**
1. **NC1 (`p = 4,200,000 < P_0`):** Fails closed with $\widetilde{\Psi}_{\mathrm{ub}} = -8.6453 \times 10^{60} < 0$.
2. **NC2 (Artificial subcritical $\theta_6 = 2/25 = 0.08 < 1/12$ at $p = 10^9$):** Fails closed with $\widetilde{\Psi}_{\mathrm{ub}} = -1.7970 \times 10^{58} < 0$ (even with complement error $4.65 \times 10^{-21951}$).
3. **NC3 (Corrupted $D_{24}$ group order $g_2: 1 \to 2$):** Caught immediately by exact $\mathbb{Q}$ Smith–Minkowski–Siegel mass formula ($M_{24}$ residual $\ne 0$).
4. **NC4 (Oversized slab radius $\delta_{D_{24}} = 1/4000 > 1/4278$):** Caught simultaneously by both Lemma 1.2 ($\delta < \frac{1}{46 \cdot 93}$) and Lemma 1.3 ($\delta^2 M_{D_{24}} < \frac{1}{4232}$).

---

## 1.7 Optional Tier C Shallow-Hole Audit (Strictly Separated from Tier U)

Could incorporating the top shallow holes from Borcherds–Conway–Queen's 307-hole census (`data/leech_hole_census.json`, CC-BY-4.0) reduce $P_0$ by carving slabs around $D_{25}$ ($R^2 = 9799/4900 = 2 - 1/4900$), $D_{24}A_1$ ($R^2 = 17296/8649 = 2 - 2/8649$), etc.?

**Exact $\mathbb{Q}$ Obstruction (Verified in `certify_explicit_p0_80dps.py`):**
For the top shallow hole $D_{25}$, $W(D_{25}) = 4900$ and the exact polar-simplex squared-norm maximum over corners $v_* \in V(h_{D_{25}})$ (matching Proposition 1.1's definition of $M_h$) is
$$\max_{v_* \in V(h_{D_{25}})} \max_{u \in K_{D_{25}}(v_*)} \|u\|_2^2 = \frac{1{,}324{,}225}{36} \approx 36{,}784.027778 = 8.506944 \times M_{D_{24}}$$
*(specifically, the maximum is attained at the unique non-fork leaf node $b = 0$ of $D_{25}$, so $24$ of the $25$ corners $a_0 \ne 0$ attain $1{,}324{,}225/36$, whereas the single leaf corner $a_0 = 0$ has $\max_{b \ne 0} \|z^{(b)}\|_2^2 = 37{,}195{,}900/2209 \approx 16{,}838.34$)*.
Minimizing the slab-edge squared norm $\max_{v_*, u \in K_{D_{25}}(v_*)} \|h_{D_{25}} - \delta u\|_2^2 = R_{D_{25}}^2 - 2\delta + \delta^2 \max_{K_{D_{25}}}\|u\|_2^2$ over **all** $\delta \ge 0$ (even ignoring all lattice validity and disjointness constraints!) yields the exact $\mathbb{Q}$ identity:
$$\min_{\delta \ge 0} \max_{u \in K_{D_{25}}} \|h_{D_{25}} - \delta u\|_2^2 = 2 - \left(\frac{1}{W(D_{25})} + \frac{1}{\max_{u \in K_{D_{25}}}\|u\|_2^2}\right) = 2 - \left(\frac{1}{4900} + \frac{36}{1{,}324{,}225}\right) = \mathbf{2 - \frac{1}{4324}} = 2 - \frac{1}{W(D_{24})}. \tag{1.14}$$

**Geometric Interpretation:** The extremal ray of $K_{D_{25}}$ (with $\|u\|_2^2 = 36784.03$) is literally the 1D Voronoi edge joining $h_{D_{25}}$ directly to an adjacent $D_{24}$ deep hole $h_{D_{24}}$ across the circumcenter of their shared $D_{24}$ 23-simplex face (at squared radius $2 - 1/4324$). Consequently:
1. Carving a hyperplane slab around $D_{25}$ can **at most** move $\eta_\delta$ from $1/4900$ to $1/4324$ (a $13\%$ improvement in the complement exponent), while the lattice denominator $W(D_{25}) = 4900$ forces a tangent-cone validity thickness $\delta_{\max}(D_{25}) \lesssim \frac{1}{4900 \sqrt{2 \cdot 36784}} \approx 7.5 \times 10^{-7}$, requiring $p \gtrsim 48 / (7.5 \times 10^{-7}) \approx 6.4 \times 10^7$ just to capture $D_{25}$'s Laplace peak — **$15\times$ worse than our Tier U bound $P_0 = 4{,}282{,}353$**.
2. Even with the full 284-shallow-hole census, **41** shallow-hole orbits lie above $R^2 > 1.999$ ($2 - R^2 < 1/1000$) and **259** lie above $R^2 > 1.990$, all connected by high-norm Voronoi ridges. Local shallow-hole slab carving therefore **hurts** rather than helps $P_0$; our Tier U deep-hole certificate $P_0 = 4{,}282{,}353$ is both unconditional and near-optimal for local slab methods.

---

# Part II — Mission A2: Feasibility of a Tier U (Zero-Census) 23D Facet Lower Bound Past $p > 698$

## 2.1 The Certification Requirement Past $p > 698$

Because the single-shell curvature minorant $M_{\mathrm{1sh}}(p) = a_{24,p} - E_p/E_{p-2}$ crosses zero near $p \approx 698$ (`+0.00875` at $p=580$, `-0.00384` at $p=750$ in Paper #5's exact-CVP PT table), certifying $\kappa_p(\Lambda_{24}) > 0$ at any $p > 698$ requires proving:
$$\frac{1}{2}\,a_{24,p}\,E_{p-2}^{(6)}(\Lambda_{24}) > E_p(\Lambda_{24}) - a_{24,p}\,E_{p-2}(\Lambda_{24}). \tag{2.1}$$
Crucially, (2.1) is **two-sided**: without the 307-hole census (Tier U), one must simultaneously produce:
1. A deterministic **lower bound** on $E_{p-2}^{(6)}(\Lambda_{24}) = \frac{\rho_6}{p+22}\sum_{v \in R_6} \int_{F_v} \|\xi\|_2^{p-2}\,d\mathcal{H}^{23}(\xi)$, **and**
2. A deterministic **upper bound** on the net deficit $E_p(\Lambda_{24}) - a_{24,p} E_{p-2}(\Lambda_{24})$ that is strictly smaller than that lower bound.

Furthermore, meeting Team 4C's promotion criterion ($P_0 / p_{\mathrm{low}} < 5\times$) with our certified Tier U $P_0 = 4{,}282{,}353$ requires certifying $\kappa_p(\Lambda_{24}) > 0$ all the way up to **$p_{\mathrm{low}} > P_0 / 5 = 856{,}471$**.

---

## 2.2 Quantitative Evaluation of All Tier U Mechanisms

### Mechanism (i): Localized Deep-Hole Slabs $S_{\delta_h}(h) \cap F_v$ ($v \in R_6$) Across All 23 Niemeier Deep Holes

Our 23 pairwise disjoint deep-hole slabs give an exact Tier U lower bound on $E_{p-2}^{(6)}(\Lambda_{24})$ for every $p > 2$:
$$E_{p-2}^{(6),\,\mathrm{slab}} = \frac{1}{p+22}\sum_{\mathcal{N}=1}^{23} \sum_{(v_*, v) \in R_6} \frac{w_{h,v_*,v}}{22!\,2^{23}}\,2^{q/2} q^{-23}\int_0^{q\delta_h} t^{22}\,\mathbb{E}_{K}\!\left[\left(1 - \frac{t}{q} + \frac{t^2\|u\|_2^2}{2q^2}\right)^{q/2}\right] dt.$$
Even taking the optimistic upper envelope $(1 - t/q)^{q/2} \le e^{-t/2}$ on the slab integral, the Gamma integrand $t^{22} e^{-t/2}$ peaks at $t = 44$, whereas on the dominant $D_{24}$ orbit ($\delta_{D_{24}} = 1/4324$), $q \delta_{D_{24}} = 698/4324 = 0.161 \ll 44$ at $p = 700$, and $q\delta_{D_{24}} = 2.312 \ll 44$ at $p = 10{,}000$. Even relaxing to single-orbit maximal tangent-cone radii $\delta_h^{\max} = \frac{1}{H(2H+1)}$ (which are not pairwise disjoint across small-$H$ orbits), $E_{p-2}^{(6),\,\mathrm{slab}} / E_{p-2}$ is:
- At $p = 700$: $\le \mathbf{6.43 \times 10^{-33}}$ (disjoint slabs) and $\le \mathbf{9.88 \times 10^{-12}}$ (non-disjoint $\delta_h^{\max}$), versus true $\theta_6^{(700)} \approx 0.080$ — **short by $10$ to $31$ orders of magnitude**.
- At $p = 10{,}000$: $\le \mathbf{2.25 \times 10^{-13}}$ (disjoint) and $\le \mathbf{7.09 \times 10^{-6}}$ ($\delta_h^{\max}$).
- The 23 deep-hole slabs only recover $> 50\%$ of the deep-hole asymptotic $E_{p-2}^{(6)}$ above $p \gtrsim 180{,}000$ (reaching $93\%$ at $p = 250{,}000$ and $100\%$ by $p = 856{,}471$).

### Mechanism (ii): Inscribed $\mathrm{Co}_3$-Symmetric Balls & Polytopes Inside $F_{v_6}$

From Paper #5 Lemma `lem:leech-ds` and an exhaustive check of all $(\|w\|_2^2, \langle w, v_6 \rangle)$ pairs in $R_4 \cup R_6$, the $552 = 2 \times 276$ norm-$4$ neighbors with $\langle w, v_6 \rangle = 3$ bound $F_{v_6}^0 \subset v_6^\perp$ at exact distance $d_w = 1/\sqrt{10}$ (all other $R_4 \cup R_6$ facets lie at distance $\sqrt{3/10}$ or $1/\sqrt{2}$). Thus the maximal inscribed 23D ball is exact:
$$B_{23}\!\left(0, \frac{1}{\sqrt{10}}\right) \subset F_{v_6}^0, \qquad \mathrm{Vol}_{23}\!\left(B_{23}(1/\sqrt{10})\right) = \frac{2\pi^{23/2}}{23\,\Gamma(23/2)}\,10^{-23/2} \approx 1.2050 \times 10^{-14}.$$
Summing over all $N_6 = 16{,}773{,}120$ norm-$6$ pyramids gives total inscribed-ball volume share $\frac{\rho_6 N_6}{24}\mathrm{Vol}_{23}(B_{23}(1/\sqrt{10})) \approx 1.0314 \times 10^{-8}$, and **every** point in this ball satisfies $\|x\|_2^2 \le \rho_6^2 + r_{\mathrm{in}}^2 = \frac{3}{2} + \frac{1}{10} = \mathbf{1.60} < 2$. Consequently,
$$\frac{E_{p-2}^{(6),\,\mathrm{ball}}}{E_{p-2}(\Lambda_{24})} \le \frac{\rho_6 N_6\,\mathrm{Vol}_{23}(B_{23}(1/\sqrt{10}))}{(p+22)\,E_{p-2}(\Lambda_{24}) / 2^{(p-2)/2}} \cdot \left(\frac{1.60}{2}\right)^{(p-2)/2},$$
which decays exponentially as $0.8^{(p-2)/2}$ relative to $2^{(p-2)/2}$: at $p = 200$ it is $\le 1.12 \times 10^{-13}$ (against exact McCullough $E_{198}$); at $p = 700$ it collapses to $\mathbf{\le 6.77 \times 10^{-32}}$; at $p = 1000$ to $\mathbf{\le 4.50 \times 10^{-44}}$.

**What about inscribed $\mathrm{Co}_3$-symmetric polytopes $Q_{\mathrm{in}} = \operatorname{conv}(\text{deep holes on } F_{v_6}) \subset F_{v_6}$ reaching $\|x\|_2^2 = 2$?**
Even if one could compute the exact 23D radial integral over an inscribed polytope — indeed, **even if an oracle supplied the exact full $E_{p-2}^{(6)}(\Lambda_{24})$ with zero loss** — Tier U STILL fails catastrophically on the **upper-bound** side of (2.1), as shown next.

### Mechanism (iii): The Fundamental Tier U Upper-Bound Wall on $E_p - a_{24,p} E_{p-2}$

Without the 307-hole census, there are only two known deterministic Tier U upper bounds on $E_p - a_{24,p} E_{p-2}$:
1. **Solid-harmonic / radial $W_2$ + Brunn–Minkowski bound** (best current Tier U construction: 39D `H_0 + U_{12} + U_{16} + U_{18} + U_{20}`, `fs_25va_receipt.md`, giving $F_{\mathrm{lb}}(1.80) = 0.939658$, $F_{\mathrm{lb}}(2.00) = 0.994075$):
   Linear Brunn–Minkowski interpolation of $r \mapsto F(r)^{1/24}$ on $[\sqrt{1.80}, \sqrt{2}]$ forces survival $1 - F_{\mathrm{BM}}(r) = \Theta(\sqrt{2} - r)^1$ instead of the true Leech boundary decay $\Theta((\sqrt{2} - r)^{24})$. Integrating $\int_{\sqrt{a_{24,p}}}^{\sqrt{2}} (1 - F_{\mathrm{BM}}(r))\frac{d}{dr}[r^{p-2}(r^2 - a_{24,p})]\,dr$ yields an upper bound on $(E_p - a_{24,p} E_{p-2}) / 2^{(p-2)/2}$ that overshoots the **entire** true $E_{p-2}/2^{(p-2)/2}$ by **$184\times$ at $p = 200$**, **$1.80 \times 10^8\times$ at $p = 700$**, and **$4.09 \times 10^{10}\times$ at $p = 1000$**.
2. **Deep-hole complement bound** (23 Niemeier deep-hole slabs + Tier U shallow-hole bound $R_{\mathrm{sh}}^2 \le 2 - 1/4900$):
   The complement upper bound $\frac{24(2 - 25/4900)}{25(p+24)}(1 - \frac{1}{9800})^{(p-2)/2}$ overshoots the entire true $E_{p-2}/2^{(p-2)/2}$ by **$3.34 \times 10^9\times$ at $p = 700$**, **$6.72 \times 10^{31}\times$ at $p = 10{,}000$**, and **$2.54 \times 10^{58}\times$ at $p = P_0 / 5 = 856{,}471$** — dropping below the true norm-$6$ signal only at $p = 4{,}281{,}698$.

### Summary Quantitative Table for Mission A2

*(Ground-truth $E_{p-2}/2^{(p-2)/2}$ reference uses exact McCullough `leech_moments.csv` for $p \le 200$, exact-CVP PT chaining from $E_{200}$ for $p \in \{700, 1000, 10{,}000\}$, and exact $C_{\Lambda_{24}}(p-2)^{-24}$ for $p \ge 100{,}000$.)*

| $p$ | Ref $E_{p-2}/2^{(p-2)/2}$ | Inscribed Ball $E_{p-2}^{(6),\,\mathrm{ball}} / E_{p-2}$ (ub) | 23 Deep-Hole Slabs $E_{p-2}^{(6),\,\mathrm{slab}} / E_{p-2}$ (disj / $\delta_{\max}$) | Best Tier U BM/Harmonic UB on $(E_p - a E_{p-2}) / E_{p-2}$ | Tier U Complement UB on $(E_p - a E_{p-2}) / E_{p-2}$ |
|---:|---:|---:|---:|---:|---:|
| `60` | `5.72e-3` | `8.17e-10` | `< 1e-50` | `0.246` (1-sh cert stops ~59) | `3.98` |
| `200` | `2.55e-6` | `1.12e-13` | `< 1e-40` | **`1.84e+2`** | `3.33e+3` |
| **`700`** | `7.64e-13` | **`6.77e-32`** | **`6.43e-33` / `9.88e-12`** | **`1.80e+8`** | **`3.34e+9`** |
| `1,000` | `2.36e-15` | `4.50e-44` | `1.15e-30` / `5.63e-11` | **`4.09e+10`** | `7.54e+11` |
| `10,000` | `1.71e-36` | `5.10e-460` | `2.25e-13` / `7.09e-6` | `> 1e+30` | `6.72e+31` |
| `100,000` | `2.25e-61` | `4.35e-4797` | `0.0129` / `0.0425` | `> 1e+50` | `5.19e+53` |
| **`856,471` ($P_0/5$)** | `9.24e-84` | `1.92e-41430` | **`0.1231` / `0.1231`** (100% captured) | `> 1e+75` | **`2.54e+58`** |
| **`4,282,353` ($P_0$)** | `1.55e-100` | `1.68e-207415` | **`0.1231` / `0.1231`** | `> 1e+90` | **`0.0369`** (**CERTIFIED!**) |

---

## 2.3 Crisp Verdict for Mission A2 & Strategic Pivot Implication

**VERDICT: NO.** A Tier U (zero-census, zero-MC) 23D facet lower bound **cannot** certify $\kappa_p(\Lambda_{24}) > 0$ past $p > 698$ and **cannot** achieve $P_0 / p_{\mathrm{low}} < 5\times$.

1. At $p = 700$, both Tier U lower-bound mechanisms on $E_{p-2}^{(6)}$ fail by $10$–$32$ orders of magnitude, because $E_{698}(\Lambda_{24})$ is physically concentrated on the bulk shallow-hole plateau $\|x\|_2^2 \approx 1.92$ (far above the inscribed ball cap $1.60$ and far below the deep-hole slab width $\delta_{D_{24}} = 1/4324$).
2. Even with an oracle giving the exact $E_{p-2}^{(6)}$, Tier U upper bounds on $E_p - a_{24,p} E_{p-2}$ fail by **$1.8 \times 10^8\times$ at $p = 700$** (Brunn–Minkowski linear tail vs true degree-$24$ tail) and by **$2.5 \times 10^{58}\times$ at $p = P_0 / 5 = 856{,}471$** (the hard exponential wall set by $R_{\mathrm{sh}}^2 \le 2 - 1/4900$).
3. **Strategic Implication for Team 4C:** Our Tier U work delivers the **first explicit, unconditional, 80-dps certified finite $P_0 = 4{,}282{,}353$** (closing Paper #4 Theorem 4(c)'s existential gap completely without any census). Bridging the finite window $(59.0, 4{,}282{,}353)$ past $p > 698$ strictly requires the **307-hole face-recursion architecture** (**Tier C**). Discharging McCullough's 21 uncounted orbit stabilizer upper bounds $g_0(P) \le g(P)$ in Lean 4.36 closes the **uncounted-stabilizer gap** in McCullough's Proposition 4 (leaving only $|\mathrm{Co}_0|$ and Shimada's 307 coordinate/empty-sphere checks in `catalogue.py` for full census completeness, and requiring Lean kernel verification of the recursion/tail bounds themselves if full pure-kernel **Tier L** discharge of Theorem 4C-II is sought).
