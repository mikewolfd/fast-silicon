# Fast-Silicon Research Style Examples & Rewrite Cookbook

Concrete, ground-truth examples backing [`STYLE_GUIDE.md`](STYLE_GUIDE.md), organized into three parts:

- **Part I:** Annotated verbatim excerpts from the highest-cited arXiv/OpenAlex exemplars across both tracks (showing *why* their exact sentences work).
- **Part II:** Side-by-side **Before → After** rewrites applied directly to our real `fast-silicon` manuscripts (Papers 2–7), preserving 100% of our mathematical rigor and Lean 4 credibility while slashing length and cognitive friction.
- **Part III:** Copy-paste, offline-compilable LaTeX patterns ready for `templates/common/fs_macros.tex`.

---

## Part I — Annotated Dissections of Top-Cited Exemplars

### 1.1 Abstracts: How 1,000+ Citation Papers Execute the 5-Move Arc Under 1,920 Characters

#### Track A Exemplar 1 — Cohn, Kumar, Miller, Radchenko & Viazovska (2022, *Annals of Mathematics*, 168 cites, `arXiv:1902.05438`) — **185 words / 1,228 chars**
> **[Move 1 — Main Theorem in Sentence 1]** *"We prove that the $E_8$ root lattice and the Leech lattice are universally optimal among point configurations in Euclidean spaces of dimensions $8$ and $24$, respectively."*  
> **[Move 2 — Plain-English Translation]** *"In other words, they minimize energy for every potential function that is a completely monotonic function of squared distance (for example, inverse power laws or Gaussians), which is a strong form of robustness not previously known for any configuration in more than one dimension."*  
> **[Move 3 — Significance]** *"This theorem implies their recently shown optimality as sphere packings, and broadly generalizes it to allow for long-range interactions."*  
> **[Move 4 — Proof Mechanism]** *"The proof uses sharp linear programming bounds for energy. To construct the optimal auxiliary functions used to attain these bounds, we prove a new interpolation theorem, which is of independent interest... To prove this theorem, we construct an interpolation basis using integral transforms of quasimodular forms..."*

**Why it works:** Notice what is **absent**—the paper is 100+ pages long with a massive interval-arithmetic computer-assisted positivity proof, yet the abstract contains **zero** interval leaf counts, **zero** digit precisions, and **zero** software names. A mathematician reading the abstract immediately knows the theorem, its plain-English meaning, and the conceptual tool.

#### Track A Exemplar 2 — Agrell & Allen (2023, *IEEE Trans. Info. Theory*, 32 cites, `arXiv:2202.09605`) — **212 words / 1,321 chars**
> **[Plain Setup]** *"A lattice quantizer approximates an arbitrary real-valued source vector with a vector taken from a specific discrete lattice. The quantization error is the difference between the source vector and the lattice vector."*  
> **[Classical Anchor]** *"In a classic 1996 paper, Zamir and Feder show that the globally optimal lattice quantizer (which minimizes the mean square error) has white quantization error..."*  
> **[Main Generalization + Concrete Payoff]** *"We generalize the theorem, showing that the same property holds (i) for any lattice whose mean square error cannot be decreased by a small perturbation... and (ii) for an optimal product of lattices... Using these tools... we construct improved lattice quantizers in dimensions 13 to 15, 17 to 23, and 25 to 48."*

**Why it works:** For *IEEE Trans. Information Theory*, opening with a 2-sentence plain-English definition makes a specialized lattice geometry paper accessible to coding theorists, signal-processing engineers, and ML researchers alike.

#### Track B Exemplar 1 — FlashAttention (Dao et al., *NeurIPS 2022*, 6,781 cites, `arXiv:2205.14135`) — **239 words / 1,654 chars**
> **[1. Bottleneck]** *"Transformers are slow and memory-hungry on long sequences, since the time and memory complexity of self-attention are quadratic in sequence length."*  
> **[2. Why Prior Work Fails]** *"Approximate attention methods have attempted to address this problem by trading off model quality to reduce the compute complexity, but often do not achieve wall-clock speedup."*  
> **[3. Italicized Missing Principle]** *"We argue that a missing principle is making attention algorithms \textit{IO-aware}---accounting for reads and writes between levels of GPU memory."*  
> **[4. Method]** *"We propose FlashAttention, an IO-aware exact attention algorithm that uses tiling to reduce the number of memory reads/writes between GPU high bandwidth memory (HBM) and GPU on-chip SRAM."*  
> **[5. 3 Headline Results]** Three crisp numbers (BERT-large 15% faster than MLPerf; GPT-2 3× faster; 64K context) — **zero** micro-benchmark footnotes.

#### Track B Exemplar 2 — QuaRot (Ashkboos et al., *NeurIPS 2024*, 1,040 cites, `arXiv:2404.00456`) — **154 words / 1,010 chars**
> *"We introduce QuaRot, a new \emph{Qua}ntization scheme based on \emph{Rot}ations, which is able to quantize LLMs end-to-end, including all weights, activations, and KV cache in 4 bits. QuaRot rotates LLMs in a way that removes outliers from the hidden state without changing the output, making quantization easier. This \emph{computational invariance} is applied to the hidden state (residual) of the LLM... Our 4-bit quantized LLaMA2-70B model has losses of at most 0.47 WikiText-2 perplexity and retains 99\% of the zero-shot performance... Code is available at github.com/spcl/QuaRot."*

**Why it works:** **154 words.** One italicized principle (*computational invariance*), **two** headline numbers (`0.47` PPL, `99%` retention), one code link. Every sentence is under 28 words.

#### Track B Exemplar 3 — Conformal Risk Control (Angelopoulos et al., *ICLR 2024*, 417 cites, `arXiv:2208.02814`) — **88 words / 635 chars**
> *"We extend conformal prediction to control the expected value of any monotone loss function. The algorithm generalizes split conformal prediction together with its coverage guarantee. Like conformal prediction, the conformal risk control procedure is tight up to an $\mathcal{O}(1/n)$ factor. We also introduce extensions of the idea to distribution shift, quantile risk control, multiple and adversarial risk control, and expectations of U-statistics. Worked examples from computer vision and natural language processing demonstrate the usage of our algorithm to bound the false negative rate, graph distance, and token-level F1-score."*

**Why it works:** Direct reference model for **Paper 8** (*Gated VLMs & Attention Hallucination*): zero hype, razor-sharp theorem scope, 88 words.

---

### 1.2 Eternal Theorem Statements vs. Computer-Assisted Verification

Compare how top-cited papers keep `\begin{theorem}` timeless and push computational verification to a dedicated section:

- **Cohn et al. (2022, *Annals*, Theorem 1 — 65 words):**
  > *"The $E_8$ root lattice and the Leech lattice are universally optimal in $\mathbb{R}^8$ and $\mathbb{R}^{24}$, respectively. Furthermore, they are unique among periodic configurations, in the following sense. Let $\mathcal{C}$ be $E_8$ or the Leech lattice, and let $\mathcal{C}'$ be any periodic configuration in the same dimension with the same density. If there exists a completely monotonic function of squared distance $p$ such that $E_p(\mathcal{C}') = E_p(\mathcal{C}) < \infty$, then $\mathcal{C}'$ is isometric to $\mathcal{C}$."*
  - Then, **60 pages later** in Section 6: *"We have no simple proof of these inequalities, but we will outline below how we have proved them by mathematically rigorous computer calculations... Interval arithmetic provides rigorous upper and lower bounds on the values of a function over a given interval."*
- **FlashAttention (2022, *NeurIPS*, Theorem 1 — 28 words):**
  > *"Algorithm 1 returns $\mathbf{O} = \mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ with $O(N^2 d)$ FLOPs and requires $O(N)$ additional memory beyond inputs and output."*
- **Conformal Risk Control (2024, *ICLR*, Theorem 1 — 32 words):**
  > *"Assume that $L_i(\lambda)$ is non-increasing in $\lambda$, right-continuous, and $L_i(\lambda_{\max}) \le \alpha$, $\sup_\lambda L_i(\lambda) \le B < \infty$ almost surely. Then $\mathbb{E}[L_{n+1}(\hat{\lambda})] \le \alpha$."*

---

### 1.3 Takeaway-First Figure & Table Captions

- **SmoothQuant (ICML 2023, Table 1):**
  > *"Among different activation quantization schemes, only per-channel quantization preserves the accuracy, but it is \emph{not} compatible (marked in \textgray{gray}) with INT8 \texttt{GEMM} kernels. We report the average accuracy on WinoGrande, HellaSwag, PIQA, and LAMBADA."*
  - **Pattern:** Sentence 1 = **the conclusion**. Visual cue (`\textgray{gray}`) explicitly explained in caption. Sentence 2 = benchmark setup.
- **AWQ (MLSys 2024 Best Paper, Table 2):**
  > *"Statistics when multiplying the 1\% salient channels by $s>1$. Scaling up the salient channels significantly improves the perplexity (23.54 to 11.92)... However, the best perplexity is achieved at $s=2$, since further increasing $s$ will increase the quantization error for \emph{non-salient} channels."*
  - **Pattern:** Explicitly explains the U-shaped trade-off directly inside the caption so skimmers absorb the paper's key insight without reading surrounding prose.
- **FlashAttention (NeurIPS 2022, Figure 1):**
  > *"\textbf{Left:} FlashAttention uses tiling to prevent materialization of the large $N \times N$ attention matrix (dotted box) on (relatively) slow GPU HBM... \textbf{Right:} Speedup over the PyTorch implementation of attention on GPT-2."*
  - **Pattern:** Bold `\textbf{Left:}` / `\textbf{Right:}` panel markers pairing **mechanism** (Left) with **proof of payoff** (Right) on Page 1.

---

## Part II — Applied "Before → After" Rewrites on Our Actual Papers

### Rewrite 1 — Paper 6 Abstract (`06-barnes-wall-tower-and-64d-zador-wall`)
**Diagnosis:** Current abstract is **1,088 words / 9,256 characters** (**4.8×** over arXiv's 1,920-char limit), mixing core mathematical theorems with Wave 2 solver timings (`10.01 s`, `665,424 nodes`, `3,029,355 NDJSON lines`, `9/9 negative controls`, `48-basis BKZ-44`).

- **BEFORE (excerpt of 1,088-word / 9,256-char original):**
  > *"The Barnes--Wall lattices $BW_{2^m}$ form the canonical dyadic bridge... Third, feeding these exact spectra into outward-rounded Prékopa--Leindler Dawson--Sankoff bounds proves without Monte Carlo that $G(BW_{64}) \ge 0.062240544255$ (replayed via 192-bit pure-stdlib integer intervals with zero third-party packages and 9/9 deliberate negative controls)... Wave 2 further deepens $BW_{64}$'s exact-CVP escape valley via the Clifford $\mathrm{Cl}_{3,0}$ block-4 strain `BW64_k3_cliff_iso1` to $\Delta G = -0.00035059 \pm 8.34\times 10^{-6}$ ($-42.02\sigma$ at $N=100,000$...) ... passing `leanchecker-paranoid` and independent Rust kernel `nanoda_bin` across 3,029,355 NDJSON lines with 0 errors..."*

- **AFTER — arXiv-Safe & *IEEE TIT* / *DCG*-Ready (**186 words / 1,351 characters** — **6.9× tighter**, zero loss of headline results):**
  > *"The Barnes--Wall lattices $BW_{2^m}$ link sphere packing, Reed--Muller codes, and Euclidean vector quantization. While $E_8 = BW_8$ and $BW_{16}$ are strict local minimizers of the normalized second moment $G(\Lambda)$ and $BW_{32}$ flips into a strict local maximum above Zador's bound, the quantization geometry of $BW_{2^m}$ for $m \ge 6$---and whether algebraic 64D lattices or nonlinear packings can beat Zador's 64D floor $G_{\mathrm{Zador}}(64) \approx 0.062526$---has remained open. We resolve the tower analytically and computationally across all $m \ge 2$. First, we prove that $\Aut(BW_{2^m})$ acts absolutely irreducibly on traceless strains for every $m \ge 2$, locking every $BW_{2^m}$ to a single isotropic curvature eigenvalue. Second, combining exact minimal-shell inner-product spectra with outward-rounded Dawson--Sankoff bounds yields zero-Monte-Carlo lower bounds on $G(BW_{64})$ and $G(BW_{128})$ surpassing the Conway--Sloane simplex bound, while proving a sharp Minimal-Shell Phase-Transition Theorem showing why minimal-shell bounds peak at $m = 6$ and never cross Zador. Third, exact-CVP experiments reveal $BW_{64}$ as a steep strict local maximum ($+55\sigma$ above Zador) admitting deep Clifford-involutory strain valleys, whereas across $90+$ algebraic $64$D lattices and Preparata/Goethals packings our best constructions saturate right at Zador's floor. All exact algebraic and interval theorems are backed by standalone zero-dependency verifiers and a pure-kernel Lean~4 formalization."*

**Where the removed details go:**
- `192-bit pure-stdlib` / `115-dps` / `3,029,355 NDJSON lines` → Section 7 (*Verification Hierarchy Table*)
- `BW64_k3_cliff_iso1`, `100k` CRN receipts, `90+` lattice family scores → Section 5–6 tables and Figure 3!

---

### Rewrite 2 — Paper 5 Theorem Purity (`05-crystallization-beyond-e8`, Theorem 1)
**Diagnosis:** Current `Theorem 1` embeds 210 words of computational receipts (`4,427 orbits`, `33,558 primal witnesses`, `17,690 exterior 272x272 S-procedure/skew-PT balls`, `global minimum margin +0.9999999720`) inside `\begin{theorem}...\end{theorem}`.

- **BEFORE (290 words inside `\begin{theorem}`):**
  > *"(1) The 15D norm-12 Voronoi facet $F_{v_{12}}$ has 4,427 $\Stab(v_{12})$-orbits, 8,239,670,738 proper faces, 26,160 vertices... certified over $\Q$ with 33,558 strict primal interior witnesses, 18 exact 828-inequality vertex checks, and 1,007/1,007 exact $\Q$ Farkas dual certificates (0 uncertified float64 prunings). (2) For every $k \in \R^{16} \setminus BW_{16}^*$, $M_{BW_{16}}(k) \succ 0$, certified across all 12,997 $\Aut(BW_{16})$-orbits of $T_8$ in 17,765 16D balls (75 50-digit 6-design ball-pruned leaves... plus 17,690 exterior 272x272 S-procedure/skew-PT balls verified via hardware directed-rounding C Rump--Gershgorin...)"*

- **AFTER — Eternal Theorem Statement (**58 words**) + Separated Verification Proposition (Cohn et al. 2022 Pattern):**
  ```latex
  \begin{theorem}[Unconditional Periodic Local Crystallization of $BW_{16}$]
    \label{thm:bw16-cryst}
    Let $BW_{16} \subset \R^{16}$ be the $16$-dimensional Barnes--Wall lattice.
    For every wavevector $k \in \R^{16} \setminus BW_{16}^*$, the $16\times 16$
    optical Bloch-Hessian $M_{BW_{16}}(k)$ of the quantization energy $G$ is
    strictly positive definite.
    Consequently, for every finite-index sublattice $L \le BW_{16}$, the
    configuration $BW_{16}$ is a strict local minimizer of $G$ (modulo rigid
    motions and uniform scaling) among all $L$-periodic point configurations
    of equal density.
  \end{theorem}
  ```
  Followed immediately by a 2-sentence signpost: *"Theorem~\ref{thm:bw16-cryst} follows from exact rational moments of the norm-$12$ facet $F_{v_{12}}$ (Section~\ref{sec:bw16-moments}) combined with a finite branch-and-bound positivity certificate over $T_8 = \tfrac{1}{8}BW_{16}^*/BW_{16}^*$ (Section~\ref{sec:verification}, Table~\ref{tab:cert-ledger})."*

---

### Rewrite 3 — Paper 3 Abstract & Missing Hero Figure (`03-keys-arent-spheres`)
**Diagnosis:** Current abstract is **458 words / 4,527 characters** (**2.4×** arXiv limit) and contains 15+ parenthetical benchmark numbers (`5.57x vs. tuned ns=32 kv_i8 / 10.69x vs. ns=8 / 8.02x vs. BF16... 4,938,255 NDJSON lines`), while Section 1 has **0 figures**.

- **BEFORE (458 words / 4,527 chars):** Packs Regime 1/2/3 formulas, 6 kernel variants, 5 model names, 18 benchmark numbers, and `nanoda_bin` NDJSON line counts into two dense paragraphs.

- **AFTER — FlashAttention / KVQuant-Grade Abstract (**193 words / 1,387 characters**):**
  > *"Autoregressive decoding at $64\text{K}$--$128\text{K}$ context lengths is memory-bandwidth bound, yet naive 1-bit KV-cache hashing collapses long-context retrieval by treating anisotropic attention keys as uniform spheres. Auditing three production model families (\texttt{Llama-3.1}, \texttt{Qwen3.5}, \texttt{Qwen4}) reveals that post-RoPE keys occupy varying-radius multiplicative cones whose axial variance survives additive mean-centering and inflates 1-bit collision errors exponentially. We introduce \emph{Causal Rank-1 Cone Deflation}, a training-free, zero-calibration scheme that peels each key's query-weighted dominant axis into a single 8-bit scalar before Haar-rotated 1-bit hashing, packing every key into one aligned 32-byte cache line ($8{\times}$--$16{\times}$ compression) and composing orthogonally with pre-RoPE carrier stripping and 4-bit rotated KV caches. Paired with a register-fused Metal scoring kernel and exact 11-bit histogram top-$k$ selection (\texttt{Hist11Exact}), our cache eliminates $64\text{K}$--$128\text{K}$ out-of-memory crashes on unified-memory Apple Silicon, delivers $4.5{\times}$--$15.7{\times}$ attention speedups ($+26\%$--$30\%$ live $32\text{K}$ decode throughput), and preserves $100\%$ leak-free retrieval accuracy. We also prove sharp random-geometry capacity ceilings, document two regimes where deflation does not apply, and verify all 28 theoretical results in pure-kernel Lean~4."*

- **Recommended Page 1–2 Dual-Panel Hero Figure 1 for Paper 3:**
  - **Left Panel:** 3-regime geometric schematic contrasting (1) Pre-RoPE additive carrier, (2) Post-RoPE additive offset, and (3) Varying-radius multiplicative cone → 32-byte `ulong4` layout (`FP8 a_j | UFP8 w_j | 240-bit Haar code`).
  - **Right Panel:** 128K Recall@64 vs. Attention Speedup Pareto chart showing Naive GW (`0.5%`), Centered RaBitQ (`84.4%`), and Composed `ConeDeflate + Hist11Exact` (`100.0%` at `15.7×`, zero OOM).

---

### Rewrite 4 — Paper 2 Inline Notation Soup & Missing Algorithm (`02-routers-cut-your-bits-in-half`)
**Diagnosis:** Section 2.1 packs 12 distinct mathematical definitions into a single 90-word paragraph, and the $6\text{--}12\,$s Hutchinson KKT calibrator has **no numbered algorithm block**.

- **BEFORE (Section 2.1, line 109 — 90-word single sentence):**
  > *"For context $x\in\mathcal{X}$, let $z(\cdot;x):\mathbb{R}^P\to\mathbb{R}^V$ be the logit map, $\psi(z):=\ln\sum_{y=1}^V e^{z_y}$, $p(z):=\nabla\psi(z)$, $p_\theta(\cdot|x):=p(z(\theta;x))$, $H_z(p):=\mathrm{diag}(p)-pp^\top$ the logit Fisher matrix, $\overline{D}_{\mathrm{KL}}(\theta\|\phi):=\mathbb{E}_{x\sim\mathcal{D}}[D_{\mathrm{KL}}(p_\theta(\cdot|x)\|p_\phi(\cdot|x))]$, $F(\theta):=\mathbb{E}_x[J_z(\theta;x)^\top H_z(z(\theta;x)) J_z(\theta;x)]$ with blocks $F_{\ell m}(\theta)$, and $\mathrm{osc}(v):=\max_y v_y - \min_y v_y$."*

- **AFTER:** Replace that 90-word sentence with:
  1. **A 6-row RaBitQ-style Notation Table** (`z, \psi, p_\theta, H_z, \overline{D}_{\mathrm{KL}}, F_{\ell m}, \mathrm{osc}`) right at the top of Section 2.1, plus 1 crisp connecting sentence (*"Table~\ref{tab:notation} summarizes our notation for parameters, logits, and Fisher information."*).
  2. **Algorithm 1 (`Hutchinson KKT Mixed-Precision Allocator`, 12 lines)** in Section 4 showing the exact $O(V)$ FP32-hook trace probe and discrete KKT bit-budget assignment so any practitioner can implement the 6-second pass in 20 lines of MLX/PyTorch.

---

### Rewrite 5 — Paper 7 Abstract (`07-bit-depth-beats-cardinality`)
**Diagnosis:** Paper 7 already has our cleanest structure and 4 Okabe–Ito vector figures—the only major gap vs. top-cited *SIGIR*/*ICML*/*NeurIPS* exemplars is its **379-word / 3,710-char** abstract (1.9× arXiv limit) and putting Figure 1 in Section 2 instead of Page 1–2.

- **AFTER — arXiv-Safe & *ICML*/*SIGIR*-Ready Abstract (**181 words / 1,318 characters**):**
  > *"Shrinking multi-vector \texttt{MaxSim} retrieval indexes forces a trade-off between discarding document vectors (\emph{cardinality thinning}) and lowering per-vector precision (\emph{bit-depth quantization}), while geometric pruning promises exact query acceleration without scoring every token. We prove two sharp impossibility boundaries governing these regimes and validate them across four multi-vector encoders and 15 public retrieval benchmarks. First, our \emph{Spectral--Popoviciu Wall} bounds the worst-case distortion of any $k$-vector surrogate directly from each document's residual singular value $\sigma_k(R)/\sqrt{n_d}$, explaining why token pooling succeeds on low-rank redundancy yet drops $8.5$--$20.6\,\mathrm{pp}$ nDCG@10 on multi-topic documents, whereas full-cardinality 2-bit lattice quantization preserves accuracy within $-0.34$ to $+0.16\,\mathrm{pp}$ at $7.1{\times}$--$7.9{\times}$ compression. Second, we prove a $37.07^\circ$ Shannon angular floor showing why deterministic 1-bit exact pruning stalls ($0.64{\times}$--$0.85{\times}$), while probabilistic quantization bounds achieve $2.76{\times}$--$5.35{\times}$ NEON speedups at $1.000$ empirical Recall@10. All core proofs are verified by standalone zero-dependency scripts."*

---

### Rewrite 6 — Paper 4 Title & 180-Word Intro Sentence (`04-where-optimal-lattices-break`)
- **Paper 6 Title BEFORE (23 words):** *The Barnes–Wall Quantizer Tower Beyond Dimension 32: All-$m$ Strain Rigidity, Zero-Monte-Carlo Bounds from the Norm Spectrum, Bent-Strain Escape, and the 64D Zador–Poisson Floor*
- **Paper 6 Title AFTER (11 words):** *The Barnes–Wall Quantizer Tower: Strain Rigidity and the 64D Zador Floor*
- **Paper 4 Intro Sentence BEFORE (184 words in 1 sentence, line 110):** Packs single-shell trichotomy + $D_4$/$E_8$ 24/45 digits + Leech 80-digit $U_{12}+U_{16}$ + Coxeter law + Tier U `4,282,353` + Tier C census into one unbroken breath.
- **Paper 4 Intro AFTER (3 sentences, 25 words avg):**
  > *"Along exponent $p$, we prove a sharp single-shell curvature trichotomy at $R_{\mathrm{cov}}/\rho = \sqrt{2n/(n+1)}$: lattices below the threshold stay strictly locally optimal for all $p > 0$, whereas those above it flip simultaneously along all volume-preserving strains at a unique critical exponent $p_*(\Lambda)$. This pinpoints exact phase transitions at $p_*(D_4) \approx 30.59$ and $p_*(E_8) \approx 141.71$. By contrast, combining $80$-digit solid spherical harmonics with an exact $23$-Niemeier deep-hole asymptotic analysis proves that the Leech lattice $\Lambda_{24}$ stays strictly locally optimal across all $p \in (0, \infty)$."*

---

## Part III — Copy-Paste LaTeX Pattern Cookbook

All patterns below use **only** packages from `templates/common/fs_macros.tex` (100% arXiv-safe, `lint_latex.py --strict` compliant, and offline `tectonic -C` verified).

### Pattern 1 — Dual-Panel Page 1–2 Hero Figure (Track B)
```latex
\begin{figure*}[t]
  \centering
  \begin{minipage}[c]{0.48\textwidth}
    \centering
    \includegraphics[width=\linewidth]{figures/fig1_left_mechanism.pdf}
  \end{minipage}\hfill
  \begin{minipage}[c]{0.48\textwidth}
    \centering
    \includegraphics[width=\linewidth]{figures/fig1_right_pareto.pdf}
  \end{minipage}
  \caption{\textbf{One-sentence headline takeaway in bold.}
    \textbf{Left:} Mechanism diagram showing how our method removes the failure mode.
    \textbf{Right:} Accuracy vs.\ latency Pareto frontier showing our $X{\times}$ gain.}
  \label{fig:hero}
\end{figure*}
```

### Pattern 2 — Clean Theorem + Intuition Lead-In + Proof Sketch (Track B)
```latex
% 1-2 sentences of plain-English intuition BEFORE the theorem:
When keys concentrate on a varying-radius cone, additive mean-centering leaves an
irreducible axial variance floor; peeling the rank-1 projection removes it identically.

\begin{theorem}[Cone Variance Floor and Rank-1 Deflation]
  \label{thm:cone}
  Let $k_t = r_t(\kappa\hat{\mu} + v_t)/\sqrt{\kappa^2 + 1}$ with independent $r_t > 0$
  and isotropic $v_t \perp \hat{\mu}$. Then any static offset $\mu \in \R^d$ leaves
  post-centering axial-to-transverse variance ratio at least
  $(d-1)\kappa^2(1 - \E[r_t]^2/\E[r_t^2])$, whereas storing $a_t = \langle k_t, \hat{\mu}\rangle$
  eliminates the axial term identically.
\end{theorem}

\begin{proofsketch}
  Decompose $k_t - \mu$ along $\hat{\mu}$ and $\hat{\mu}^\perp$; minimizing over
  $\langle\mu,\hat{\mu}\rangle$ leaves $\frac{\kappa^2}{\kappa^2+1}\Var(r_t)$, while
  explicit $a_t$ restricts 1-bit hashing to the isotropic subspace $\hat{\mu}^\perp$.
  See Appendix~\ref{app:proofs} for the complete proof.
\end{proofsketch}
```

### Pattern 3 — RaBitQ-Style Notation Table
```latex
\begin{table}[t]
  \centering
  \caption{\textbf{Summary of notation.}}
  \label{tab:notation}
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{@{}lp{0.68\linewidth}@{}}
    \toprule
    \textbf{Symbol} & \textbf{Definition} \\
    \midrule
    $\Lambda \subset \R^n$ & Unit-covolume Bravais lattice ($\det \Lambda = 1$). \\
    $\calV(\Lambda)$ & Closed fundamental Voronoi cell around the origin. \\
    $G_p(\Lambda)$ & Normalized $L^p$ quantization constant $\frac{1}{n}\int_{\calV(\Lambda)}\|x\|_2^p\,dx$. \\
    \bottomrule
  \end{tabular}
\end{table}
```

### Pattern 4 — Zero-Dependency Algorithm Box with Hardware Comments
```latex
\begin{fsalgorithm}{Fast Hutchinson KKT Bit Allocation}\label{alg:kkt}
  \noindent\algkw{Require:} Model weights $\{\theta_\ell\}_{\ell=1}^L$, calibration set $\calD$, bit budget $\bar{b}$.\\
  \algkw{Ensure:} Per-block bit widths $\{b_\ell\}_{\ell=1}^L$ minimizing chord KL bound.
  \begin{enumerate}[label=\arabic*:,leftmargin=1.6em,itemsep=1pt,topsep=3pt]
    \item \algkw{for} $\ell = 1, \dots, L$ \algkw{do}
    \item \quad Estimate block Fisher trace $\hat{t}_\ell$ via $K$ Rademacher probes \algcomment{$O(V)$ FP32 hook}
    \item \algkw{end for}
    \item Solve discrete KKT allocation $b_\ell^\star \gets \argmin_{\sum n_\ell b_\ell \le \bar{b}P} \sum_\ell \hat{t}_\ell 2^{-2b_\ell}$ \algcomment{$<1\,$ms CPU}
    \item \algkw{return} $\{b_\ell^\star\}_{\ell=1}^L$ \algcomment{Stacks on AWQ / GPTQ}
  \end{enumerate}
\end{fsalgorithm}
```

### Pattern 5 — SmoothQuant / AWQ-Style Main Comparison Table
```latex
\begin{table*}[t]
  \centering
  \caption{\textbf{Headline comparison across model scales.}
    Rows in \textgray{gray} represent full-precision or hardware-incompatible baselines.
    \best{Bold} marks best compressed method; \second{underline} marks second-best.}
  \label{tab:main}
  \footnotesize
  \setlength{\tabcolsep}{5pt}
  \begin{tabular}{@{}lcccc@{}}
    \toprule
    \textbf{Method} & \textbf{Bits/Param} & \textbf{MATH-500 ($\uparrow$)} & \textbf{KL ($\downarrow$)} & \textbf{Decode Tok/s ($\uparrow$)} \\
    \midrule
    \textgray{FP16 / BF16 Baseline} & \textgray{16.0} & \textgray{76.0\%} & \textgray{0.000} & \textgray{OOM / 28.4} \\
    \midrule
    RTN 3-bit & 3.0 & 58.2\% $\pm$ 1.8\% & 0.142 & \second{63.1} \\
    AWQ 3-bit~\citep{lin2024awq} & 3.0 & \second{68.4\% $\pm$ 1.5\%} & \second{0.071} & 62.9 \\
    \ours{AWQ + KKT (Ours)} & \ours{3.2} & \ours{74.0\% $\pm$ 1.3\%} & \ours{0.026} & \ours{62.5} \\
    \bottomrule
  \end{tabular}
\end{table*}
```

### Pattern 6 — Separated 3-Tier Verification & Lean 4 Audit Ledger
```latex
\begin{table}[t]
  \centering
  \caption{\textbf{Verification hierarchy.} Strict separation between pure-kernel proofs,
    outward-rounded interval certificates, and exact-CVP statistical evidence.}
  \label{tab:verify-tiers}
  \footnotesize
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{@{}llll@{}}
    \toprule
    \textbf{Theorem / Claim} & \textbf{Assurance Tier} & \textbf{Engine} & \textbf{One-Command Replay} \\
    \midrule
    Theorems~1--2 & Tier~1 (Pure Kernel) & Lean~4.36 (0 \texttt{sorry}) & \texttt{lake build MainProofs} \\
    \ours{Lemma~3.2 (Bounds)} & \ours{Tier~2 (Outward IV)} & \ours{80-dps \texttt{mpmath.iv}} & \texttt{python3 -S verify\_stdlib.py} \\
    \textgray{Sec.~5 ($32$D CVP)} & \textgray{Tier~3 (Exact-CVP MC)} & \textgray{$N=220\text{k}$, $0$ fallbacks} & \textgray{\texttt{python3 verify\_cvp.py}} \\
    \bottomrule
  \end{tabular}
\end{table}
```

### Pattern 7 — Honest Negative Boundaries & AI-Assistance Disclosure
```latex
\paragraph{Honest Negative Boundaries.}
Our method is not universal; three regimes delimit its scope:
\begin{enumerate}[leftmargin=*,nosep]
  \item \textbf{Failure regime 1:} Concise empirical condition and measured threshold.
  \item \textbf{Failure regime 2:} Clear architectural boundary where a simpler baseline wins.
\end{enumerate}

\section*{Acknowledgments and AI-Assistance Disclosure}
We thank [collaborators]. Portions of theorem exploration, proof drafting, and verification
scripting were assisted by AI research tools; all formal statements and numerical claims were
independently verified by standalone deterministic scripts and pure-kernel Lean~4 checks.
```
