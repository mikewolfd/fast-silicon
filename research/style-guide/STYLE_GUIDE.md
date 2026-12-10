# Fast-Silicon Research Style Guide

An empirically derived writing, structure, visual, and LaTeX standard calibrated from the **51 most cited and topically closest papers** on OpenAlex and arXiv (including full `.tex` source analysis of **22 landmark exemplars**) and directly benchmarked against `fast-silicon` Papers 1–8.

> **Core Thesis:** Our manuscripts already possess rare, world-class technical depth—unconditional theorems, pure-kernel Lean 4 formalizations, zero-float stdlib verifiers, and hardware-verified Apple Silicon kernels. The gap between a dense technical monograph and a **1,000+ citation canonical paper** is never rigor; it is **progressive disclosure**: making the central idea unmistakable in 60 seconds, keeping theorems timeless, and cleanly separating mathematical claims from computational verification receipts.

---

## 1. Empirical Gap Analysis: Top-Cited Exemplars vs. Our Papers 1–7

Analyzing the raw LaTeX sources of 22 top-cited exemplars alongside our 7 completed manuscripts reveals **five high-leverage structural gaps**:

1. **Abstract Bloat (Universal Blocker):** Every single one of the 22 top-cited exemplars fits comfortably under arXiv's hard **1,920-character** abstract limit (Track A max: 1,321 chars; Track B max: 1,717 chars; overall median: ~200 words). By contrast, **0 of our 7 papers** currently fit under 1,920 characters (range: **2,445–9,256 chars**, up to **4.8×** over arXiv's submission ceiling), largely because multi-wave experimental and Lean/NDJSON verification receipts accumulated inside the abstract.
2. **Missing Page 1–2 Hero Figure (`Figure 1`):** **73% (11/15)** of top-cited Track B papers (FlashAttention, SmoothQuant, AWQ, QuaRot, QuIP#, KVQuant, KIVI, StreamingLLM, Gated Attention, MUVERA, GPTQ) place a self-explanatory **Hero Figure 1** directly inside Section 1 on Page 1 or 2. Even Track A's IEEE TIT lattice quantizer twin (Agrell & Allen 2023) opens with a geometric Voronoi diagram. Currently, **0 of our 7 papers** place a figure in Section 1, and **4 of 7** (Papers 1, 3, 4, 5) have **zero figures**.
3. **Receipt Accretion Inside Theorem Statements:** In *Annals of Mathematics* (Cohn et al. 2022, `1902.05438`), *NeurIPS* (FlashAttention, `2205.14135`), *SIGMOD* (RaBitQ, `2405.12497`), and *ICLR* (Conformal Risk Control, `2208.02814`), **theorem statements are pure, eternal mathematical claims (30–90 words)**. Computer-assisted proof parameters (interval leaf counts, rounding modes, NDJSON line counts, blind-referee pass banners, Wave 1/Wave 2 history) live in a dedicated **Verification Architecture** section or **Audit Receipt Table**—never inside `\begin{theorem}...\end{theorem}` or the Abstract.
4. **Inline Notation Walls & Missing Pseudocode:** Track B exemplars that combine theory with kernels or quantizers (FlashAttention, GPTQ, QuIP#, TurboQuant, RaBitQ) pair a compact **Notation Table** (RaBitQ Table 1) with **1–3 numbered `algorithm` blocks** (12–20 lines with colored inline comments). Our Track B papers currently pack setup symbols into 90-word prose sentences and include **0 `algorithm` blocks**.
5. **Main-Body vs. Appendix Discipline:** Top-cited Track B papers hold their main text to **3.7k–7.7k words (8–10 pages)** while placing **1.4k–11.1k words** (complete proofs, extended ablations, kernel specs, audit receipts) in the Appendix (`FlashAttention`: 5.8k main / 11.1k appendix; `KVQuant`: 6.4k main / 8.0k appendix). Only 2 of 15 Track B exemplars put full proofs in the main body; 13 of 15 use **1-paragraph proof sketches** in main text and move full proofs to the Appendix.

---

## 2. Universal Craft Rules (Both Tracks)

### 2.1 Titles: Memorable Hook + Exact Scope

| Track | Exemplar Target | Proven Formula | Exemplars |
| :--- | :--- | :--- | :--- |
| **Track A (Math / IT)** | **5–12 words** | `[Crisp Phenomenon or Object]` or `[Sharp Contrast]: [2–3 Core Objects]` | *The sphere packing problem in dimension 8* (7w); *On the Best Lattice Quantizers* (5w); *Universal optimality of the $E_8$ and Leech lattices and interpolation formulas* (12w) |
| **Track B (ML / Systems)** | **6–12 words** | `[Memorable Name / 3–4 Word Thesis]: [Mechanism] for [Domain]` | *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (8w); *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* (8w); *Bit-Depth Beats Cardinality: Spectral Limits of Multi-Vector Compression* (9w) |

**Rules:**
- **Cap titles at ≤14 words.** Never enumerate 4+ sub-results in a subtitle (avoid comma-chained laundry lists like Paper 6's 23-word title).
- Keep your **signature hook before the colon** (*Quantization Locks What Covering Breaks*, *Routers Cut Your Bits in Half*, *Keys Aren't Spheres*, *Bit-Depth Beats Cardinality*)—these hooks are already stronger and more memorable than average ML titles. Trim only the subtitle after the colon.

---

### 2.2 Abstracts: The Hard 1,920-Character / 5-Move Law

Every abstract MUST satisfy **both** a hard machine ceiling and a clean 5-move narrative arc:

- **Hard ceiling:** **≤ 1,850 characters** (leaving safety margin under arXiv's 1,920-character submission limit) and **140–225 words** (single unbroken paragraph; no `enumerate` lists inside `\begin{abstract}`).
- **Zero Micro-Receipt Rule:** Ban wave labels (`Wave 2`), solver micro-timings (`10.01 s`, `83.33 s`), NDJSON line counts, leaf counts (`17,765 leaves`), blind-referee banners (`0 P0 / 0 P1`), hardware RAM/swap micro-details (`+0.0 MiB swap`), and parenthetical secondary ablations from the abstract. Put them in the **Reproducibility & Verification** section and **Tables**.
- **The 5-Move Abstract Blueprint (5–7 sentences total):**
  1. **Context & Bottleneck (1 sentence):** State the fundamental problem in plain English (no unexplained acronyms).
  2. **Why Existing Theory/Methods Break (1 sentence):** Name the exact geometric, statistical, or hardware failure mode.
  3. **Core Principle / Central Thesis (1–2 sentences):** State the *one* unifying mechanism or theorem—italicize the signature concept (e.g., *\emph{IO-aware}*, *\emph{computational invariance}*, *\emph{periodic local crystallization}*).
  4. **Main Results (1–2 sentences):** Report at most **3–4 headline quantitative or theoretical numbers** (the numbers you want quoted in future papers' Related Work).
  5. **Verification & Artifacts (1 short sentence):** One crisp sentence noting independent code, exact verifiers, or Lean 4 formalization—no line counts or runtime breakdown.

---

### 2.3 Section 1 (Introduction): Win the Reader in Two Pages

| Element | Track A (Math / IT) | Track B (ML / Systems) |
| :--- | :--- | :--- |
| **Target length** | **600–1,600 words** (1.5–3 pages before Section 2; split long surveys into Section 2 Background) | **600–1,200 words** (1.2–1.8 pages, ending on Page 2) |
| **Opening sentence** | Clear mathematical question or plain-English definition (Cohn+ 2022: *"What is the best way to arrange a discrete set of points in $\mathbb{R}^d$?"*; Agrell & Allen 2023: *"Lattices are regular arrays of points in $\mathbb{R}^n$."*) | Concrete empirical bottleneck with 1 anchoring scale figure (FlashAttention, KVQuant, ColBERT) |
| **Hero Figure 1** | Recommended on Page 2 (Voronoi cell, phase diagram, or scaling curve) | **Mandatory on Page 1–2** (dual-panel: **Left** = problem/mechanism schematic; **Right** = headline Pareto or speedup plot) |
| **Contributions** | 2–4 clean theorem statements or bullet summary (1–2 sentences each) + explicit **Organization of the paper** paragraph | 3–4 crisp `\textbf{Bold Label.}` bullets (2–3 sentences max each, matching FlashAttention / Gated Attention) |
| **Practical Takeaways** | Keep a tight 3-bullet `\paragraph{What This Means in Practice.}` (our existing signature strength—just cap each bullet at 2 lines!) | Keep a tight 3-bullet practical takeaway or integrate directly into Contributions to avoid duplicating the same 4 points twice |

**Anti-pattern to eliminate:** Never write the same four points three times in a row (Abstract → Contributions → *What This Means in Practice*). If you keep *What This Means in Practice* (which is a great differentiator for practitioner readership), write Contributions in **method/theorem terms** and Practical Takeaways as **3 one-sentence engineering rules of thumb**—zero repeated numbers!

---

### 2.4 Theorems, Definitions, Proof Sketches & Verification Separation

This is the single highest-impact craft rule from *Annals of Mathematics* (Cohn+ 2022), *NeurIPS* (FlashAttention), *SIGMOD* (RaBitQ), and *ICLR* (Conformal Risk Control):

1. **Intuition → Formal Statement → Proof Sketch (or Proof) → Verification Receipt:**
   - **Before the theorem (2–3 sentences):** State in plain English *what* the theorem says and *why* it is surprising or sharp.
   - **Inside `\begin{theorem}` (30–90 words):** State **only** the mathematical hypotheses and conclusions. Zero mentions of Python/C libraries, `FE_UPWARD`, `mpmath` digit counts, leaf counts, NDJSON lines, or `nanoda_bin`.
   - **Immediately after the theorem:**
     - *Track A:* Give a 3–5 line **Proof strategy** before diving into lemmas, or refer to the dedicated **Computer-Assisted Verification** section (following Cohn et al. 2022 Section 6: *"We have no simple proof of these inequalities, but we prove them by mathematically rigorous interval arithmetic..."*).
     - *Track B:* Give a **1-paragraph Proof Sketch** highlighting the key inequality or geometric mechanism, and point to `Appendix~\ref{app:proofs}` for the full derivation.
2. **Always Use Formal `\begin{definition}` for Core Objects:** Our Papers 1–7 currently define core objects inline inside prose (`0` `\begin{definition}` blocks). Top Track A papers (`Cohn & Kumar 2007`, `Cohn+ 2022`, `Coulangeon & Schürmann 2012`) box key definitions (`\begin{definition}`) so readers can jump back from Section 5 to Section 2 effortlessly.
3. **Never Hide Notation in 90-Word Prose Sentences:** Whenever a paper introduces ≥8 core symbols, include a **compact 2-column Notation Table** (modeled on RaBitQ Table 1) at the top of Section 2!

---

### 2.5 Visual Storytelling: Figures, Algorithms & Tables

#### Figures
- **Page 1–2 Hero Figure (`Figure 1`) Archetypes** (observed in 11/15 Track B exemplars):
  1. **Before/After Geometry Split** (*SmoothQuant*, *QuaRot*): Left = raw anisotropic/outlier distribution; Right = after our transformation (outliers/cones flattened). Ideal for Papers 2, 3, 8.
  2. **Mechanism + Speedup/Pareto Dual Panel** (*FlashAttention*, *KVQuant*, *Gated Attention*): Left = hardware/memory-hierarchy or architecture diagram; Right = headline quality-vs-latency or speedup bar chart. Ideal for Papers 2, 3, 7.
  3. **Phase Diagram / Structural Landscape** (*ColBERT*, *Paper 7*): 2D regime map showing exact theoretical boundary line overlaid with empirical points. Ideal for Papers 4, 5, 6, 7.
- **Color Palette (Okabe–Ito Colorblind-Safe Standard):** Keep our Paper 7 standard across *all* papers—never rainbow/jet colormaps, never red-vs-green without distinct line styles/markers:
  - Primary Accent (Ours): `#0072B2` (Deep Blue)
  - Contrast / Wall / Failure: `#D55E00` (Vermillion)
  - Secondary Baseline: `#009E73` (Bluish Green)
  - Highlight / Caution: `#E69F00` (Amber)
  - Muted / Reference / Incompatible: `#7F7F7F` (Neutral Gray)
- **Self-Contained Takeaway Captions:** Every figure and table caption follows **Bold Lead-In → Takeaway First → Setup Details**:
  > `\textbf{Causal cone deflation restores 1-bit attention recall.} \textbf{Left:} Raw post-RoPE keys concentrate 65\% of energy along a varying-radius cone, collapsing Goemans--Williamson recall to 0.5\%. \textbf{Right:} Peeling rank-1 projection $a_j$ into FP8 before Haar-rotated 1-bit hashing matches BF16 recall at $8\times$--$16\times$ lower key memory.`
- **Vector Graphics Only:** Export matplotlib/TikZ figures as vector `.pdf` with embedded fonts (`pdf.fonttype = 42`, `ps.fonttype = 42`), matching paper font family and legible ≥8pt axis labels at final printed width.

#### Tables
- **Booktabs Only:** `\toprule`, `\midrule`, `\bottomrule`—**zero vertical rules** (`|`).
- **Visual Hierarchy (borrowed from SmoothQuant, AWQ, QuaRot):**
  - Highlight **our method's rows** with a subtle tint (`\rowcolor{fsHighlight}`, `#EEF5FC`).
  - De-emphasize **infeasible / oracle / hardware-incompatible baselines** with `\textgray{...}` (`#7A7A7A`), just like SmoothQuant Table 1.
  - **Bold** the best number in each column (`\best{...}`) and **underline** the second-best (`\second{...}`) when comparing ≥4 methods.
  - Always put direction arrows in column headers (`KL $\downarrow$`, `nDCG@10 $\uparrow$`, `Tok/s $\uparrow$`, `G(\Lambda) $\downarrow$`).
  - Report uncertainty (`$\pm$` SE or 95% CI) on every stochastic/sampled metric; separate exact/zero-MC bounds clearly from sampled estimates (e.g., via a `Cert.` column: `Exact`, `IV-80d`, `CVP-MC`).
  - Avoid extreme `\resizebox` shrinking below ~85% width (which makes fonts illegible); instead split wide tables or abbreviate headers cleanly.

#### Algorithms (Track B Essential)
- Any paper introducing an algorithm, calibrator, quantizer, or fused GPU/SIMD kernel MUST include a **12–22 line `algorithm` block** using `algorithm` + `algorithmic` (or `algpseudocode`), with:
  - Explicit **Input** / **Output** / **Memory footprint** lines,
  - Concise blue inline comments (`\algcomment{O(1) register FMA}`) explaining *why* each line avoids DRAM traffic or numerical error (modeled on TurboQuant Algorithm 1 & FlashAttention Algorithm 2).

---

### 2.6 Prose Clarity, Rhythm & Citation Discipline

1. **Sentence Length Ceiling:** Target **18–26 words** average sentence length in prose; **never exceed ~40 words** in an Introduction or Abstract sentence. (Our Paper 4 lines 110–111 contained 180-word sentences—splitting them into 3–4 crisp sentences dramatically increases readability.)
2. **Plain First, Formal Second:** Introduce every mathematical concept with a 1-sentence physical or geometric intuition before the display equation.
3. **One Idea per Paragraph:** Keep paragraphs to **4–7 lines** (two-column) or **5–8 lines** (single-column). Use `\paragraph{Sharp Signpost.}` sparingly (at most 1–2 per subsection).
4. **Honest Negative Boundaries (Keep & Elevate!):** Our papers' *Honest Negative Results / Boundaries* subsections are a huge trust signal for senior referees (echoing FlashAttention's *Limitations* and Gated Attention's *Limitations*). Keep them concise (3–4 bullet points, 2 lines each) and position them right before the Conclusion.
5. **AI-Assistance & Verification Disclosure:** Keep our transparent *Acknowledgments and AI-Assistance Disclosure* section at the end of the main text (before References or Appendix)—do **not** let AI-model names or referee-audit tallies bleed into the Abstract, Section 1, or Theorem statements.
6. **Citation Style Consistency:**
   - **Track A (IEEE TIT / Math):** Numeric brackets `\cite{conway1982voronoi}` (`plain` / `IEEEtran` / `amsalpha`), exact theorem/section pinpoints (`\cite[Thm.~4]{zador1982asymptotic}`).
   - **Track B (NeurIPS / ICML / ICLR / SIGIR):** Author–year `\citep{...}` / `\citet{...}` (`natbib` with `abbrvnat` / `plainnat`), citing published conference proceedings over arXiv preprints whenever available.

---

## 3. Track A Playbook: Math, Information Theory & Discrete Geometry

*Target venues: IEEE Transactions on Information Theory, Discrete & Computational Geometry, Annals / JAMS / IMRN (for Papers 1, 4, 5, 6).*

### Recommended Section Blueprint
1. **Title & Abstract** (≤12w title; 140–210w / ≤1,500-char abstract)
2. **Section 1: Introduction and Main Results** (1.5–3 pp.)
   - *1.1 Problem & Context* (plain-English hook + 1–2 display definitions)
   - *1.2 Main Theorems* (clean eternal `\begin{theorem}` statements—zero implementation receipts!)
   - *1.3 Overview of Proof Techniques & Organization* (explicit section roadmap + Figure 1 schematic/phase diagram)
   - *1.4 Related Literature* (concise 1–2 paragraph contrast; move exhaustive comparisons to remarks)
3. **Section 2: Preliminaries and Notation**
   - Formal `\begin{definition}` blocks + compact **Notation Table** + known baseline propositions (clearly attributed, e.g., Zamir–Feder 1996, Conway–Sloane 1982).
4. **Sections 3–5: Analytic Structure & Core Proofs**
   - Present the conceptual algebra/geometry/harmonic analysis cleanly in human-readable theorems and lemmas, clearly isolating any finite inequality or case enumeration delegated to rigorous computation (exact Cohn et al. 2022 pattern).
5. **Section 6: Rigorous Computer-Assisted Verification & Formalization**
   - **Verification Hierarchy Table** separating:
     - *Tier 1 (Pure Kernel / Exact Rational)*: Lean 4.36 theorems + zero-float stdlib verifiers
     - *Tier 2 (Outward-Rounded Interval Arithmetic)*: `mpmath.iv` / C `FE_UPWARD` (0-FMA) bounds
     - *Tier 3 (Certified Exact-CVP Statistical Evidence)*: sample size $N$, SE, $z$-score, 0 fallbacks
   - One-command replay block + negative controls summary.
6. **Section 7: Open Problems & Conclusion** (2–4 sharp open questions—see Cohn et al. 2022 Section 7!)
7. **Acknowledgments and AI-Assistance Disclosure**
8. **Appendices (Optional for lengthy enumerations / auxiliary tables / Lean spec mapping)**

### Venue-Switch Notes
- **arXiv preprint (default template):** `\documentclass[11pt]{article}` with `geometry` (`1in` margins), `microtype`, `cleveref`, `booktabs`, `hyperref`.
- **IEEE TIT submission:** Swap class to `\documentclass[journal,twoside,twocolumn]{IEEEtran}` (or `draftclsnofoot,onecolumn,12pt` for review), keep `amsmath`/`amssymb`/`amsthm`/`booktabs`/`graphicx`, and start Section 1 with `\IEEEPARstart{...}{...}` (as in Agrell & Allen 2023).
- **DCG / Pure Math submission:** Swap class to `\documentclass[11pt]{amsart}` (as in Coulangeon & Schürmann 2012).

---

## 4. Track B Playbook: ML Systems, Quantization, Retrieval & VLMs

*Target venues: NeurIPS, ICML, ICLR, MLSys, SIGIR, SIGMOD (for Papers 2, 3, 7, 8).*

### Recommended 9-Page Main-Body Blueprint (+ Unlimited Appendix)
| Section | Page Budget | Required Elements |
| :--- | :---: | :--- |
| **Title + Abstract** | 0.4 pp. | ≤12w title; 160–225w (≤1,750 chars) abstract; zero micro-receipts |
| **1. Introduction** | 1.3 pp. | Bottleneck hook → 3-sentence diagnosis → **Hero Figure 1 (Page 1–2!)** → 3–4 crisp Contribution bullets → Positioning Table (optional if compact) |
| **2. Background & Failure Diagnosis** | 1.0 pp. | Compact **Notation Table** + empirical diagnostic figure/table proving *why* naive methods break (modeled on SmoothQuant Fig. 2 & AWQ Table 1) |
| **3. Theory & Method** | 2.3 pp. | 2–3 clean **Theorems** (each 30–80w + 1-paragraph **Proof Sketch**, full proofs in Appendix) + **Algorithm 1** pseudocode (12–20 lines) |
| **4. Hardware / Systems Architecture** | 1.0 pp. | Roofline / memory-hierarchy diagram or byte-layout figure + fused kernel design (zero-sync dispatch, register tiling, zero-copy gather) |
| **5. Experiments** | 2.3 pp. | Setup (models, tasks, hardware, baselines) → **Main Comparison Table** (with `\highlightrow`, `\textgray`, bold/underline, CIs) → **Pareto / Scaling Figure** → **Ablation Table** (component-by-component) |
| **6. Related Work, Limitations & Conclusion** | 0.7 pp. | Tight Related Work + **Honest Negative Boundaries** (3 bullets) + 1-paragraph Conclusion + Reproducibility/Artifact pointer |
| **Appendix A–E (Unlimited)** | 6–15 pp. | **A:** Complete Self-Contained Proofs; **B:** Kernel / Bit-Layout / Hardware Specs; **C:** Extended Per-Task Tables & Ablations; **D:** Pure-Kernel Lean 4 Verification Ledger & Replay Commands |

---

## 5. Pre-Submission Quality & Hygiene Gate

Before publishing any manuscript to arXiv or submitting to a venue, verify every box:

- [ ] **Abstract ceiling:** `≤ 1,920` raw characters (target `1,100–1,750` chars, `150–225` words), single paragraph, zero wave/NDJSON/referee micro-receipts.
- [ ] **Title discipline:** `≤ 14` words, clean hook + scoped subtitle.
- [ ] **Page 1–2 visual anchor:** Hero `Figure 1` present in Section 1 (Track B mandatory; Track A strongly recommended), vector PDF/TikZ, Okabe–Ito palette, takeaway-first caption.
- [ ] **Theorem purity:** Every `\begin{theorem}` states pure math only; computational/Lean verification receipts live in the Verification Table or Appendix.
- [ ] **Notation & Algorithm hygiene:** ≥8 symbols summarized in a Notation Table; every new algorithm/kernel has a numbered `algorithm` block.
- [ ] **Main-body budget:** Track B main body fits ~8–10 pages (proofs and extended ablations cleanly in Appendix); Track A Intro ≤ 3 pages.
- [ ] **Automated lints pass:**
  - `tectonic main.tex` compiles with **0 errors**, **0 undefined references/citations**, and **0 overfull hbox > 10pt**.
  - `lint_latex.py --strict main.tex references.bib` passes with **0 errors, 0 warnings** (arXiv-safe packages only, 0 unused BibTeX entries).
  - `make leak-check` passes with **0 leaks** (no personal paths, no home tilde shortcuts, no private hostnames).
