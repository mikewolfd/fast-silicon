# Manuscript Style Guide, LaTeX Templates & Worked Examples

## Table of Contents
1. [Empirical Benchmark: 51 Top-Cited OpenAlex & arXiv Papers](#1-empirical-benchmark-51-top-cited-openalex--arxiv-papers)
2. [Five Structural Gaps Separating Lab Ledgers From Canonical Papers](#2-five-structural-gaps-separating-lab-ledgers-from-canonical-papers)
3. [Universal Craft Rules (Titles, Abstracts, Theorems, Figures, Tables)](#3-universal-craft-rules-titles-abstracts-theorems-figures-tables)
4. [Track A Playbook — Pure Math, Information Theory & Discrete Geometry](#4-track-a-playbook--pure-math-information-theory--discrete-geometry)
5. [Track B Playbook — ML Theory, Quantization, Systems & Retrieval](#5-track-b-playbook--ml-theory-quantization-systems--retrieval)
6. [Annotated Exemplar Excerpts & Before-to-After Rewrites](#6-annotated-exemplar-excerpts--before-to-after-rewrites)
7. [Copy-Paste LaTeX Pattern Cookbook & Bundled Templates](#7-copy-paste-latex-pattern-cookbook--bundled-templates)
8. [Using `scripts/check_manuscript_style.py`](#8-using-scriptscheck_manuscript_stylepy)

---

## 1. Empirical Benchmark: 51 Top-Cited OpenAlex & arXiv Papers

These rules are calibrated from live OpenAlex citation counts and full LaTeX source inspection of **22 top-cited arXiv exemplars** across two primary research tracks (queried via `literature-search-openalex` and `literature-search-arxiv`, December 2026):

| Metric | Track A Exemplars (`n = 7`) | Track B Exemplars (`n = 15`) | Hard Target Gate |
| --- | --- | --- | --- |
| **Title length** | 5–10 words (median 7) | 4–14 words (median 9) | `<= 14` words |
| **Abstract length** | 25–212w (max **1,321 chars**) | 88–242w (max **1,717 chars**) | `<= 1,850` chars (arXiv hard limit `1,920`) |
| **arXiv 1,920-char compliance** | **7 / 7 (100%)** | **15 / 15 (100%)** | **100% required** |
| **Intro length** | 188–1,524w (median 705w\*) | 467–1,517w (median 1,011w) | Track A `<= 2,000w`; Track B `<= 1,400w` |
| **Hero Figure 1 in Section 1** | 1 / 7 (optional; 2–6 figs in IEEE TIT) | **11 / 15 (73%)** on Page 1–2 | Track B **mandatory**; Track A recommended |
| **Main-body word budget** | 1.4k–11.8k (IEEE TIT: 7.7k–11.8k) | **3.7k–7.7k** (median 5.9k, 8–10 pp.) | Track B `<= 8k` main + unlimited Appendix |
| **Main-body algorithms** | 0 | **1–3** for kernels/quantizers | Mandatory for any new algorithm/kernel |
| **Main-body full proofs** | Core analytic proofs in main text; computer verification separated | **0 full proofs in 13 / 15** (1-para sketch in main; full proofs in Appendix) | Never clutter Track B main text with full derivations |

\*Excludes the 100-page *Annals* monograph of Cohn et al. (2022), whose intro is 6,776w yet whose abstract is still only 185w (1,228 chars).

### Core Verified Exemplar Corpus (22 Full-TeX Sources + Key Landmarks)

- **Track A — Math, Coding/Information Theory & Discrete Geometry (*Annals*, *JAMS*, *IMRN*, *IEEE TIT*):**
  - Viazovska (2017, *Annals*, 569c): `https://arxiv.org/abs/1603.04246` · `https://doi.org/10.4007/annals.2017.185.3.7`
  - Cohn, Kumar, Miller, Radchenko & Viazovska (2017, *Annals*, 466c): `https://arxiv.org/abs/1603.06518` · `https://doi.org/10.4007/annals.2017.185.3.8`
  - Cohn, Kumar, Miller, Radchenko & Viazovska (2022, *Annals*, 168c): `https://arxiv.org/abs/1902.05438` · `https://doi.org/10.4007/annals.2022.196.3.3`
  - Cohn & Kumar (2007, *JAMS*, 485c): `https://arxiv.org/abs/math/0607446` · `https://doi.org/10.1090/s0894-0347-06-00546-7`
  - Coulangeon & Schürmann (2012, *IMRN*, 35c): `https://arxiv.org/abs/1005.4373` · `https://doi.org/10.1093/imrn/rnr048`
  - Agrell & Allen (2023, *IEEE TIT*, 32c): `https://arxiv.org/abs/2202.09605` · `https://doi.org/10.1109/tit.2023.3291313`
  - Wilson, Narayanan, Pfister & Sprintson (2010, *IEEE TIT*, 469c): `https://arxiv.org/abs/0805.0012` · `https://doi.org/10.1109/tit.2010.2068750`
  - Foundational non-arXiv benchmarks: Du–Faber–Gunzburger (1999, *SIAM Rev.*, 2,708c, `10.1137/s0036144599352836`); Agrell–Eriksson–Vardy–Zeger (2002, *IEEE TIT*, 1,574c, `10.1109/tit.2002.800499`); Gersho (1979, *IEEE TIT*, 990c, `10.1109/tit.1979.1056067`); Forney (1988, *IEEE TIT*, 723c, `10.1109/18.21246`); Zador (1982, *IEEE TIT*, 647c, `10.1109/tit.1982.1056490`); Conway & Sloane (1982, *IEEE TIT*, 495c / 371c, `10.1109/tit.1982.1056484` / `10.1109/tit.1982.1056483`); Zamir & Feder (1996, *IEEE TIT*, 360c, `10.1109/18.508838`); Barnes & Sloane (1983, 110c, `10.1137/0604005`).
- **Track B — ML Theory, Quantization, KV-Cache, Retrieval & Reliability (*NeurIPS*, *ICML*, *ICLR*, *MLSys*, *SIGIR*, *SIGMOD*):**
  - FlashAttention (Dao et al., *NeurIPS 2022*, 6,781c): `https://arxiv.org/abs/2205.14135`
  - GPTQ (Frantar et al., *ICLR 2023*, 3,594c): `https://arxiv.org/abs/2210.17323`
  - ColBERT (Khattab & Zaharia, *SIGIR 2020*, 3,238c): `https://arxiv.org/abs/2004.12832`
  - StreamingLLM (Xiao et al., *ICLR 2024*, 3,179c): `https://arxiv.org/abs/2309.17453`
  - SmoothQuant (Xiao et al., *ICML 2023*, 2,429c): `https://arxiv.org/abs/2211.10438`
  - AWQ (Lin et al., *MLSys 2024 Best Paper*, 1,434c): `https://arxiv.org/abs/2306.00978`
  - QuaRot (Ashkboos et al., *NeurIPS 2024*, 1,040c): `https://arxiv.org/abs/2404.00456`
  - KVQuant (Hooper et al., *NeurIPS 2024*, 1,002c): `https://arxiv.org/abs/2401.18079`
  - Gated Attention (Qiu et al., *NeurIPS 2025*, 509c): `https://arxiv.org/abs/2505.06708`
  - Conformal Risk Control (Angelopoulos et al., *ICLR 2024*, 417c): `https://arxiv.org/abs/2208.02814`
  - RaBitQ (Gao & Long, *SIGMOD 2024*, 285c): `https://arxiv.org/abs/2405.12497`
  - TurboQuant (Zandieh et al., *ICLR 2026*, 209c): `https://arxiv.org/abs/2504.19874`
  - MUVERA (Dhulipala et al., *NeurIPS 2024*, 47c): `https://arxiv.org/abs/2405.19504`
  - KIVI (Liu et al., *ICML 2024*, 47c): `https://arxiv.org/abs/2402.02750`
  - QuIP# (Tseng et al., *ICML 2024*, 24c): `https://arxiv.org/abs/2402.04396`

---

## 2. Five Structural Gaps Separating Lab Ledgers From Canonical Papers

When formal proofs, Lean 4 discharges, and multi-wave computational certificates are iterated over several research cycles, five recurring manuscript pathologies emerge:

1. **Abstract Receipt Accretion:** Appending Wave 1/Wave 2 updates, leaf counts (`17,765 leaves`), solver runtimes (`10.01 s`), NDJSON line counts, and referee pass banners (`0 P0 / 0 P1`) pushes abstracts to 3,000–9,000+ characters, violating arXiv's hard 1,920-character limit and obscuring the core contribution.
2. **Receipt-Polluted Theorem Statements:** Embedding implementation mechanics (`FE_UPWARD`, `mpmath.iv`, `python3 -S`, `nanoda_bin`, `float64 LP`) inside `\begin{theorem}...\end{theorem}` dates and bloats mathematical results that should read as timeless 30–90 word statements (compare Cohn et al. 2022 Theorem 1, 65 words).
3. **Missing Visual Entry Point (`Figure 1`):** Omitting a Page 1–2 Hero Figure forces readers to parse 10 pages of algebra before grasping the geometric mechanism or Pareto win.
4. **Inline Notation Walls & Missing Pseudocode:** Defining 10+ symbols inside a single 90-word prose sentence and omitting numbered algorithm boxes makes theorems and kernels unnecessarily hard to audit or reproduce.
5. **Conflated Main Body & Appendix:** Dumping full algebraic proofs, extended per-task tables, and Lean/interval audit ledgers directly into the main text inflates ML/Systems papers past the 8–10 page conference budget.

---

## 3. Universal Craft Rules (Titles, Abstracts, Theorems, Figures, Tables)

### Titles
- **Cap at `<= 14` words** (median 7–9 words in top-cited papers).
- Use `[Memorable Hook / Thesis]: [Crisp Scope]` — never chain 4+ sub-results into a comma-separated subtitle.

### Abstracts (Hard 1,920-Char / 5-Move Law)
- **Single paragraph**, **140–225 words**, **strictly `<= 1,850` characters** (no `enumerate` lists inside `\begin{abstract}`).
- **Zero Micro-Receipt Rule:** Keep Wave labels, leaf counts, NDJSON counts, solver timings, blind-referee scores, and secondary ablations **out** of the abstract; place them in the Verification Hierarchy Table / Appendix.
- **5-Move Cadence (5–7 sentences):**
  1. *Context & Bottleneck* (1 plain-English sentence).
  2. *Why Existing Theory/Methods Break* (1 sentence naming the exact failure mode).
  3. *Core Principle* (1–2 sentences italicizing the signature concept, e.g., *\emph{IO-aware}*, *\emph{computational invariance}*).
  4. *Main Results* (1–2 sentences with at most **3–4 quotable numbers or theorems**).
  5. *Verification & Code* (1 short sentence noting standalone verifiers / Lean 4 formalization — no line counts).

### Theorems, Definitions & Verification Separation
- **Intuition → Formal Statement → Proof Sketch (or Proof) → Verification Receipt:**
  - Lead into every major theorem with 1–2 plain-English sentences explaining what it says and why it is sharp.
  - Keep `\begin{theorem}` to **30–90 words of pure math**. Put computer-assisted interval/Lean/exact-CVP details in a dedicated **Verification Hierarchy Table** partitioning every claim into:
    - **Tier 1 (Pure Kernel / Exact Rational):** Pure-kernel Lean 4 (`0 sorry`, `0 native_decide`, standard axioms only) + zero-float stdlib verifiers.
    - **Tier 2 (Outward-Rounded Interval Arithmetic):** High-precision `mpmath.iv` or 0-FMA C `FE_UPWARD` bounds.
    - **Tier 3 (Certified Exact-CVP / Statistical Evidence):** Exact sample count $N$, SE, $z$-score, `0` fallbacks.
- Use formal `\begin{definition}` environments for core objects and a **2-column Notation Table** (RaBitQ Table 1 pattern) whenever a section introduces `>= 8` symbols.

### Figures, Algorithms & Tables
- **Page 1–2 Hero Figure (`Figure 1`):** Dual-panel archetype for Track B (Left = mechanism/geometry schematic; Right = headline Pareto or speedup plot); conceptual phase diagram or Voronoi geometry for Track A.
- **Okabe–Ito Colorblind-Safe Palette:** `#0072B2` (Ours/Primary), `#D55E00` (Failure/Wall), `#009E73` (Secondary/Pass), `#E69F00` (Caution/Boundary), `#6E6E6E` (Muted/Incompatible). Vector `.pdf` / TikZ only.
- **Takeaway-First Captions:** `\textbf{Bold conclusion first.} \textbf{Left:} ... \textbf{Right:} ...` (SmoothQuant / AWQ / FlashAttention convention).
- **Tables (`booktabs` only, zero vertical rules):** Highlight our rows (`\ours{...}` or `\rowcolor{fsHighlight}`), mute oracle/hardware-incompatible baselines (`\textgray{...}`), **bold** best and \underline{underline} second-best, include direction arrows (`$\uparrow$`/`$\downarrow$`) and uncertainty (`$\pm$ SE`).
- **Algorithms:** Every new algorithm, calibrator, or kernel gets a 12–20 line numbered algorithm block with explicit `Require`/`Ensure` and colored inline hardware/complexity comments (`// O(1) register FMA`).

### Prose & Honest Boundaries
- Target **18–26 words/sentence** in prose; split any sentence exceeding `~45` words.
- Include a concise **Honest Negative Boundaries / Limitations** subsection right before the Conclusion.
- Keep **Acknowledgments and AI-Assistance Disclosure** cleanly at the end of main text — never bleed AI-assistant names or audit banners into the Abstract or Theorem statements.

---

## 4. Track A Playbook — Pure Math, Information Theory & Discrete Geometry

*Target venues: IEEE Transactions on Information Theory, Discrete & Computational Geometry, Annals / JAMS / IMRN.*

1. **Title & Abstract** (`<= 12w` title; `140–210w` / `<= 1,500`-char abstract; plain-English opening for *IEEE TIT*).
2. **Section 1: Introduction and Main Results** (1.5–3 pp.): Opening question/definition → Hero Figure 1 (phase diagram or Voronoi schematic) → clean eternal Theorem statements → **Proof Strategy & Organization** roadmap → concise Related Literature contrast.
3. **Section 2: Preliminaries & Notation:** Compact Notation Table + formal `\begin{definition}` blocks + attributed baseline propositions (e.g., Zamir–Feder 1996, Conway–Sloane 1982).
4. **Sections 3–5: Analytic Structure & Core Proofs:** Isolate human-readable algebra/geometry/harmonic analysis from finite computer-assisted inequalities (exact Cohn et al. 2022 separation).
5. **Section 6: Rigorous Computer-Assisted Verification & Formalization:** 3-Tier Verification Hierarchy Table, negative controls, and one-command replay commands.
6. **Section 7: Open Problems, Conclusion & AI-Assistance Disclosure.**

---

## 5. Track B Playbook — ML Theory, Quantization, Systems & Retrieval

*Target venues: NeurIPS, ICML, ICLR, MLSys, SIGIR, SIGMOD (8–10 page main body + unlimited Appendix).*

| Section | Budget | Key Elements |
| --- | :---: | --- |
| **Title + Abstract** | 0.4 pp. | `<= 12w` title; `160–225w` (`<= 1,750` chars) abstract; zero micro-receipts |
| **1. Introduction** | 1.3 pp. | Bottleneck hook → failure diagnosis → **Dual-Panel Hero Figure 1 (Page 1–2)** → 3 crisp Contributions |
| **2. Background & Diagnosis** | 1.0 pp. | Compact **Notation Table** + diagnostic observation proving why naive methods break |
| **3. Theory & Method** | 2.3 pp. | Clean **Theorems** (30–80w) + **1-paragraph Proof Sketches** (full proofs → Appendix A) + **Algorithm 1** |
| **4. Hardware / Systems** | 1.0 pp. | Cache-line / register layout, roofline, fused kernel dispatch |
| **5. Experiments** | 2.3 pp. | Setup → **Main Comparison Table** (`\textgray` + `\ours` + bold/underline + CIs) → Pareto/Scaling plot → Ablation |
| **6. Related Work, Boundaries & Conclusion** | 0.7 pp. | Concise positioning + **Honest Negative Boundaries** (2–3 bullets) + Conclusion + AI Disclosure |
| **Appendices A–D** | Unlimited | **A:** Complete Self-Contained Proofs; **B:** Kernel/Bit Specs; **C:** Per-Task Tables; **D:** Pure-Kernel Lean 4 Ledger |

---

## 6. Annotated Exemplar Excerpts & Before-to-After Rewrites

### Verbatim Exemplar Anchors
- **Cohn et al. (2022, *Annals*, Theorem 1 — 65w):** *"The $E_8$ root lattice and the Leech lattice are universally optimal in $\mathbb{R}^8$ and $\mathbb{R}^{24}$, respectively. Furthermore, they are unique among periodic configurations..."* — Zero mention of interval arithmetic inside the theorem; the computer-assisted positivity section appears 60 pages later.
- **FlashAttention (2022, *NeurIPS*, Abstract — 239w):** Bottleneck → why approximate methods miss wall-clock speedups → italicized missing principle (*IO-aware*) → tiling mechanism → 3 headline speedups. **Theorem 1 is 28 words.**
- **QuaRot (2024, *NeurIPS*, Abstract — 154w):** One italicized core concept (*computational invariance*), two headline numbers (`0.47` PPL, `99%` retention), code link.
- **Conformal Risk Control (2024, *ICLR*, Abstract — 88w; Theorem 1 — 32w):** Sharp monotone-loss guarantee in 3 lines, followed immediately by worked examples.
- **SmoothQuant (2023, *ICML*, Table 1 Caption):** *"Among different activation quantization schemes, only per-channel quantization preserves the accuracy, but it is \emph{not} compatible (marked in \textgray{gray}) with INT8 \texttt{GEMM} kernels."*

### Concrete Before → After Anti-Pattern Rewrites

1. **Bloated Abstract (`1,088w / 9,256 chars`) → arXiv-Safe Abstract (`186w / 1,351 chars`):**
   - *Strip out:* Wave 1/Wave 2 chronology, `192-bit` / `115-dps` precision labels, `9/9 negative controls`, `48-basis BKZ-44`, `3,029,355 NDJSON lines`.
   - *Keep:* Problem framing, the 3 headline theorems/discoveries (all-$m$ irreducibility, Minimal-Shell Phase-Transition Theorem, $BW_{64}$ `+55σ` maximum vs. 64D Zador floor), and 1 closing sentence pointing to zero-dependency + Lean 4 verifiers.
2. **Receipt-Embedded Theorem (`290w`) → Eternal Theorem (`58w`) + Verification Pointer:**
   - *Before:* Packs `4,427 orbits`, `33,558 primal witnesses`, `1,007 Farkas duals`, `17,690 272×272 S-procedure balls`, and `FE_UPWARD` inside `\begin{theorem}`.
   - *After:* `\begin{theorem}` states strictly: *"For every $k \in \mathbb{R}^{16} \setminus BW_{16}^*$, the optical Bloch-Hessian $M_{BW_{16}}(k)$ is strictly positive definite; hence $BW_{16}$ is a strict local minimizer of $G$ among all periodic configurations."* All orbit/ball/Farkas/Lean receipts move to Section 6 Table 2.
3. **90-Word Inline Symbol Wall → RaBitQ-Style Notation Table + Algorithm 1:**
   - Replace comma-chained 12-symbol prose definitions with a 6-row `booktabs` Notation Table and a 12-line `fsalgorithm` block showing exact $O(V)$ runtime/memory costs in blue inline comments.

---

## 7. Copy-Paste LaTeX Pattern Cookbook & Bundled Templates

This skill ships self-contained, offline-compilable (`tectonic -C`) and arXiv-safe LaTeX templates under `assets/templates/`:

- `assets/templates/common/fs_macros.tex` — Okabe–Ito color palette (`fsBlue`, `fsVermillion`, `fsGreen`, `fsAmber`, `fsGray`), table helpers (`\textgray`, `\ours`, `\best`, `\second`), `proofsketch` environment, and zero-dependency `fsalgorithm` box.
- `assets/templates/track-a-math-it/{main.tex, references.bib}` — Track A Math / Information Theory / Discrete Geometry preprint skeleton (with `IEEEtran` and `amsart` switch notes, TikZ phase diagram, eternal theorems, Notation Table, and 3-Tier Verification Hierarchy Table).
- `assets/templates/track-b-ml-systems/{main.tex, references.bib}` — Track B ML Theory + Hardware Systems two-column skeleton (dual-panel Page 1–2 TikZ Hero Figure 1, Notation Table, clean Theorem + Proof Sketch, `fsalgorithm` block, SmoothQuant/AWQ-style Main Table, Honest Negative Boundaries, and Appendix Proofs + Lean 4 Ledger).

```bash
# Compile either template offline with zero network fetches:
tectonic -C assets/templates/track-a-math-it/main.tex
tectonic -C assets/templates/track-b-ml-systems/main.tex
```

---

## 8. Using `scripts/check_manuscript_style.py`

Run the pure-stdlib style auditor before publishing any manuscript or arXiv submission:

```bash
# Track A (Math / Information Theory / Discrete Geometry)
python3 -S -B scripts/check_manuscript_style.py --track a path/to/main.tex

# Track B (ML Theory + Hardware Systems)
python3 -S -B scripts/check_manuscript_style.py --track b path/to/main.tex

# Strict mode (non-zero exit on any FAIL or WARN)
python3 -S -B scripts/check_manuscript_style.py --track b --strict path/to/main.tex
```

Checks performed deterministically (zero third-party dependencies):
1. **arXiv Abstract Gate (`FAIL`):** Raw abstract character count `<= 1,920` (warns above `1,800` chars / `250` words), forbids `enumerate`/`itemize` inside `\begin{abstract}`, flags micro-receipt leaks (`NDJSON`, `Wave 2`, `0 P0`, `FE_UPWARD`, `nanoda_bin`, `blind-referee`).
2. **Title Length (`WARN`):** Flags titles `> 14` words.
3. **Theorem Purity (`WARN`/`FAIL`):** Audits every `\begin{theorem}` for bloat (`> 140` words) or embedded solver/verification receipts (`FE_UPWARD`, `mpmath`, `float64`, `NDJSON`, `nanoda_bin`, `python3`, `GiB`).
4. **Visual & Algorithmic Density:** Checks Page 1–2 Hero `Figure 1` presence in Section 1 (mandatory for Track B), total figures (`>= 1`), formal `\begin{definition}` or Notation Table presence, and `algorithm`/`fsalgorithm` presence on Track B.
5. **Main-Body vs. Appendix Discipline & Prose Rhythm:** Reports main-body vs. Appendix word split, Track B full `\begin{proof}` count in main text, and flags prose sentences exceeding `65` words in Abstract/Introduction.
