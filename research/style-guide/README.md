# Fast-Silicon Research Style Guide, Templates & Examples

An empirically grounded writing guide, ready-to-compile LaTeX templates, and annotated examples derived from the **most cited and topically closest papers** across both tracks of [`fast-silicon`](../README.md) research:

- **Track A — Pure Mathematics, Information Theory & Discrete Geometry** (Papers 1, 4, 5, 6 → *IEEE Trans. Info. Theory*, *Discrete & Computational Geometry*, *Annals of Mathematics* / *JAMS* / *IMRN* benchmarks).
- **Track B — ML Systems, Quantization, KV-Cache Compression, Multi-Vector Retrieval & VLM Reliability** (Papers 2, 3, 7, 8 → *NeurIPS*, *ICML*, *ICLR*, *MLSys*, *SIGIR*, *SIGMOD* benchmarks).

> **Data Sources & Methodology:** Literature discovery and citation verification used both **`literature-search-openalex`** (OpenAlex scholarly graph, live citation counts and DOIs queried December 2026) and **`literature-search-arxiv`** (arXiv API metadata plus full LaTeX source inspection of 22 top-cited exemplar papers across both tracks). Every paper URL used in producing this guide is cataloged in the verified corpus ledger below.

---

## Directory Contents

| File | Purpose |
| :--- | :--- |
| [`STYLE_GUIDE.md`](STYLE_GUIDE.md) | Empirical gap analysis against our Papers 1–7, universal writing/visual/typographic rules, and track-specific playbooks (Track A Math/IT & Track B ML/Systems) |
| [`EXAMPLES.md`](EXAMPLES.md) | Verbatim dissections of top-cited exemplars, concrete **Before → After** rewrites of our real manuscripts (Papers 2–7), and a copy-paste LaTeX pattern cookbook |
| [`templates/common/fs_macros.tex`](templates/common/fs_macros.tex) | Shared arXiv-safe & offline-Tectonic semantic macros, Okabe–Ito colorblind-safe palette, zero-dependency `fsalgorithm` box, and SmoothQuant/AWQ table helpers |
| [`templates/track-a-math-it/main.tex`](templates/track-a-math-it/main.tex) | Ready-to-compile Track A LaTeX template (Math / Info Theory / Discrete Geometry) + self-contained `references.bib` + compiled [`main.pdf`](templates/track-a-math-it/main.pdf) |
| [`templates/track-b-ml-systems/main.tex`](templates/track-b-ml-systems/main.tex) | Ready-to-compile Track B LaTeX template (ML Theory + Hardware Systems) + self-contained `references.bib` + compiled [`main.pdf`](templates/track-b-ml-systems/main.pdf) |

---

## Quickstart (Start a New Paper)

Copy the matching track template into a new directory under `research/`, keep `fs_macros.tex` alongside it (or relative to `../style-guide/templates/common/`), and verify with `tectonic` and our strict linter:

```bash
# Track A (Math / Information Theory / Discrete Geometry — offline-safe)
tectonic -C research/style-guide/templates/track-a-math-it/main.tex

# Track B (ML Systems / Quantization / Retrieval / VLMs — offline-safe)
tectonic -C research/style-guide/templates/track-b-ml-systems/main.tex

# Strict LaTeX, BibTeX, arXiv-package, and privacy leak lint
python3 research/07-bit-depth-beats-cardinality/lint_latex.py --strict \
  research/style-guide/templates/track-a-math-it/main.tex \
  research/style-guide/templates/track-a-math-it/references.bib

python3 research/07-bit-depth-beats-cardinality/lint_latex.py --strict \
  research/style-guide/templates/track-b-ml-systems/main.tex \
  research/style-guide/templates/track-b-ml-systems/references.bib
```

---

## Empirical Scorecard: Top-Cited Exemplars vs. Our Current Drafts

Measured directly from the raw `.tex` source trees of **22 top-cited arXiv exemplars** (7 Track A, 15 Track B) compared against our **7 completed manuscripts** (`research/01`–`07`):

| Structural Dimension | Track A Exemplars (`n=7`) | Our Track A (Papers 1, 4, 5, 6) | Track B Exemplars (`n=15`) | Our Track B (Papers 2, 3, 7) |
| :--- | :--- | :--- | :--- | :--- |
| **Title length** | **5–10 words** (median 7) | 9–23 words (Paper 6: 23w) | **4–14 words** (median 9) | 14–16 words |
| **Abstract length** | **25–212w** (max **1,321 chars**) | **299–1,088w** (**2,445–9,256 chars**) | **88–242w** (max **1,717 chars**) | **329–458w** (**2,947–4,527 chars**) |
| **arXiv 1,920-char compliance** | **7 / 7 (100%)** | **0 / 4 (0%)** | **15 / 15 (100%)** | **0 / 3 (0%)** |
| **Intro length** | **188–1,524w** (median 705w\*) | 2,176–4,706w (3–6× median) | **467–1,517w** (median 1,011w) | 552–1,298w (on target) |
| **Hero Figure 1 in Section 1** | 1 / 7 (optional) | 0 / 4 (**3 / 4 have 0 figs**) | **11 / 15 (73%)** | **0 / 3** (Paper 3 has 0 figs) |
| **Main-body word budget** | 1.4k–11.8k (IEEE TIT: 7.7k–11.8k) | ~14k–27k (0 appendix split) | **3.7k–7.7k** (median 5.9k) | ~9k–17k main + 3.5k–9k app |
| **Main-body figures** | 0–6 (IEEE TIT: 2–6) | 0–3 (median 0) | **2–8** (median 4–5) | 0–4 |
| **Main-body algorithms** | 0 | 0 | **1–3** (for kernels/quantizers) | **0 / 3** |
| **Main-body full proofs** | Core proofs in main text; computational verification separated | Receipts embedded inside theorem statements | **0 full proofs in 13 / 15** (1-para sketches; full proofs in Appendix) | Papers 2–3 in Appendix; Paper 7 has 2 in main |

\*Excludes the 100-page *Annals of Mathematics* monograph of Cohn et al. (2022), whose intro is 6,776w yet whose abstract is still just 185w (1,228 chars).

---

## Verified Benchmark Corpus & Source URL Ledger (51 Papers)

All citation counts below were verified live via OpenAlex (`literature-search-openalex`) in December 2026. Entries marked **[TeX]** had their full arXiv LaTeX source downloaded and analyzed via `literature-search-arxiv`.

### Cluster 1 — Lattice Quantization, Sphere Packing, Voronoi Geometry & Crystallization (Papers 1, 4, 5, 6)

| Cites | Year | Paper | Venue | Source URLs (arXiv / DOI / OpenAlex) |
| ---: | :---: | :--- | :--- | :--- |
| 2,708 | 1999 | Du, Faber & Gunzburger — *Centroidal Voronoi Tessellations: Applications and Algorithms* | *SIAM Review* | https://doi.org/10.1137/s0036144599352836 · https://openalex.org/W2051752778 |
| 1,574 | 2002 | Agrell, Eriksson, Vardy & Zeger — *Closest point search in lattices* | *IEEE TIT* | https://doi.org/10.1109/tit.2002.800499 · https://openalex.org/W2140940105 |
| 990 | 1979 | Gersho — *Asymptotically optimal block quantization* | *IEEE TIT* | https://doi.org/10.1109/tit.1979.1056067 · https://openalex.org/W2142228262 |
| 723 | 1988 | Forney — *Coset codes. II. Binary lattices and related codes* | *IEEE TIT* | https://doi.org/10.1109/18.21246 · https://openalex.org/W2168226105 |
| 647 | 1982 | Zador — *Asymptotic quantization error of continuous signals and the quantization dimension* | *IEEE TIT* | https://doi.org/10.1109/tit.1982.1056490 · https://openalex.org/W2089419199 |
| 569 | 2017 | **[TeX]** Viazovska — *The sphere packing problem in dimension 8* | *Annals of Math.* | https://arxiv.org/abs/1603.04246 · https://doi.org/10.4007/annals.2017.185.3.7 · https://openalex.org/W2301261742 |
| 495 | 1982 | Conway & Sloane — *Fast quantizing and decoding and algorithms for lattice quantizers and codes* | *IEEE TIT* | https://doi.org/10.1109/tit.1982.1056484 · https://openalex.org/W2119352491 |
| 485 | 2007 | **[TeX]** Cohn & Kumar — *Universally optimal distribution of points on spheres* | *JAMS* | https://arxiv.org/abs/math/0607446 · https://doi.org/10.1090/s0894-0347-06-00546-7 · https://openalex.org/W1879145692 |
| 469 | 2010 | **[TeX]** Wilson, Narayanan, Pfister & Sprintson — *Joint Physical Layer Coding and Network Coding for Bidirectional Relaying* | *IEEE TIT* | https://arxiv.org/abs/0805.0012 · https://doi.org/10.1109/tit.2010.2068750 · https://openalex.org/W2147355810 |
| 466 | 2017 | **[TeX]** Cohn, Kumar, Miller, Radchenko & Viazovska — *The sphere packing problem in dimension 24* | *Annals of Math.* | https://arxiv.org/abs/1603.06518 · https://doi.org/10.4007/annals.2017.185.3.8 · https://openalex.org/W3100495456 |
| 442 | 2003 | Cohn & Elkies — *New upper bounds on sphere packings I* | *Annals of Math.* | https://doi.org/10.4007/annals.2003.157.689 · https://openalex.org/W3104302389 |
| 371 | 1982 | Conway & Sloane — *Voronoi regions of lattices, second moments of polytopes, and quantization* | *IEEE TIT* | https://doi.org/10.1109/tit.1982.1056483 · https://openalex.org/W2029495080 |
| 360 | 1996 | Zamir & Feder — *On lattice quantization noise* | *IEEE TIT* | https://doi.org/10.1109/18.508838 · https://openalex.org/W2129344187 |
| 168 | 2022 | **[TeX]** Cohn, Kumar, Miller, Radchenko & Viazovska — *Universal optimality of the $E_8$ and Leech lattices and interpolation formulas* | *Annals of Math.* | https://arxiv.org/abs/1902.05438 · https://doi.org/10.4007/annals.2022.196.3.3 · https://openalex.org/W2913291429 |
| 110 | 1983 | Barnes & Sloane — *The Optimal Lattice Quantizer in Three Dimensions* | *SIAM J. Alg. Disc.* | https://doi.org/10.1137/0604005 · https://openalex.org/W2059347291 |
| 35 | 2012 | **[TeX]** Coulangeon & Schürmann — *Energy Minimization, Periodic Sets and Spherical Designs* | *IMRN* | https://arxiv.org/abs/1005.4373 · https://doi.org/10.1093/imrn/rnr048 · https://openalex.org/W2148739324 |
| 32 | 2023 | **[TeX]** Agrell & Allen — *On the Best Lattice Quantizers* | *IEEE TIT* | https://arxiv.org/abs/2202.09605 · https://doi.org/10.1109/tit.2023.3291313 · https://openalex.org/W4382809751 |
| 7 | 2023 | Pook-Kolb, Agrell & Allen — *The Voronoi Region of the Barnes–Wall Lattice $\Lambda_{16}$* | *IEEE JSAIT* | https://doi.org/10.1109/jsait.2023.3276897 · https://openalex.org/W4377007872 |

### Cluster 2 — LLM, MoE & Lattice-Codebook Quantization (Paper 2)

| Cites | Year | Paper | Venue | Source URLs (arXiv / DOI / OpenAlex) |
| ---: | :---: | :--- | :--- | :--- |
| 9,006 | 2023 | Dettmers et al. — *QLoRA: Efficient Finetuning of Quantized LLMs* | *NeurIPS* | https://doi.org/10.52202/075280-0441 · https://openalex.org/W7133233472 |
| 3,594 | 2023 | **[TeX]** Frantar et al. — *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* | *ICLR* | https://arxiv.org/abs/2210.17323 · https://doi.org/10.48550/arxiv.2210.17323 · https://openalex.org/W4307934016 |
| 3,063 | 2022 | Dettmers et al. — *LLM.int8(): 8-Bit Matrix Multiplication for Transformers at Scale* | *NeurIPS* | https://doi.org/10.52202/068431-2198 · https://openalex.org/W7133198810 |
| 2,429 | 2023 | **[TeX]** Xiao et al. — *SmoothQuant: Accurate and Efficient Post-Training Quantization for LLMs* | *ICML* | https://arxiv.org/abs/2211.10438 · https://doi.org/10.48550/arxiv.2211.10438 · https://openalex.org/W4309591680 |
| 1,434\* | 2024 | **[TeX]** Lin et al. — *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* | *MLSys Best Paper* | https://arxiv.org/abs/2306.00978 · https://doi.org/10.48550/arxiv.2306.00978 · https://openalex.org/W4379260375 |
| 1,040 | 2024 | **[TeX]** Ashkboos et al. — *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* | *NeurIPS* | https://arxiv.org/abs/2404.00456 · https://doi.org/10.52202/079017-3180 · https://openalex.org/W4415796210 |
| 730 | 2025 | Liu et al. — *SpinQuant: LLM Quantization with Learned Rotations* | *ICLR* | https://arxiv.org/abs/2405.16406 · https://doi.org/10.48550/arxiv.2405.16406 · https://openalex.org/W4399115604 |
| 589 | 2024 | Dettmers et al. — *SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression* | *ICLR* | https://arxiv.org/abs/2306.03078 · https://doi.org/10.48550/arxiv.2306.03078 · https://openalex.org/W4379548477 |
| 412 | 2023 | Chee et al. — *QuIP: 2-Bit Quantization of Large Language Models With Guarantees* | *NeurIPS* | https://arxiv.org/abs/2307.13304 · https://doi.org/10.48550/arxiv.2307.13304 · https://openalex.org/W4385326807 |
| 94 | 2025 | Huang et al. — *Mixture Compressor for Mixture-of-Experts LLMs Gains More* | *ICLR* | https://arxiv.org/abs/2410.06270 · https://doi.org/10.48550/arxiv.2410.06270 · https://openalex.org/W4403344761 |
| 24\* | 2024 | **[TeX]** Tseng et al. — *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks* | *ICML* | https://arxiv.org/abs/2402.04396 · https://openalex.org/W7238633347 |

### Cluster 3 — KV-Cache Compression, Attention Geometry & IO-Aware Kernels (Paper 3)

| Cites | Year | Paper | Venue | Source URLs (arXiv / DOI / OpenAlex) |
| ---: | :---: | :--- | :--- | :--- |
| 8,324 | 2023 | Su et al. — *RoFormer: Enhanced Transformer with Rotary Position Embedding* | *Neurocomputing* | https://arxiv.org/abs/2104.09864 · https://doi.org/10.1016/j.neucom.2023.127063 · https://openalex.org/W4388979610 |
| 6,781 | 2022 | **[TeX]** Dao et al. — *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* | *NeurIPS* | https://arxiv.org/abs/2205.14135 · https://doi.org/10.52202/068431-1189 · https://openalex.org/W7133227460 |
| 3,950 | 2024 | Dao — *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* | *ICLR* | https://arxiv.org/abs/2307.08691 · https://doi.org/10.48550/arxiv.2307.08691 · https://openalex.org/W4384648639 |
| 2,157 | 2023 | Zhang et al. — *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of LLMs* | *NeurIPS* | https://doi.org/10.52202/075280-1506 · https://openalex.org/W7133224090 |
| 1,002 | 2024 | **[TeX]** Hooper et al. — *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization* | *NeurIPS* | https://arxiv.org/abs/2401.18079 · https://doi.org/10.52202/079017-0040 · https://openalex.org/W4415799217 |
| 209 | 2026 | **[TeX]** Zandieh et al. — *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate* | *ICLR* | https://arxiv.org/abs/2504.19874 · https://doi.org/10.48550/arxiv.2504.19874 · https://openalex.org/W4416915242 |
| 83 | 2025 | Zandieh, Daliri & Han — *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead* | *AAAI* | https://arxiv.org/abs/2406.03482 · https://doi.org/10.1609/aaai.v39i24.34773 · https://openalex.org/W4409363627 |
| 47\* | 2024 | **[TeX]** Liu et al. — *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache* | *ICML* | https://arxiv.org/abs/2402.02750 · https://openalex.org/W4391591383 |

### Cluster 4 — Multi-Vector Retrieval (ColBERT/MaxSim) & Quantized ANNS (Paper 7)

| Cites | Year | Paper | Venue | Source URLs (arXiv / DOI / OpenAlex) |
| ---: | :---: | :--- | :--- | :--- |
| 8,122 | 2019 | Johnson, Douze & Jégou — *Billion-Scale Similarity Search with GPUs (FAISS)* | *IEEE TBD* | https://arxiv.org/abs/1702.08734 · https://doi.org/10.1109/tbdata.2019.2921572 · https://openalex.org/W2593864460 |
| 4,322 | 2011 | Jégou, Douze & Schmid — *Product Quantization for Nearest Neighbor Search* | *IEEE TPAMI* | https://doi.org/10.1109/tpami.2010.57 · https://openalex.org/W2124509324 |
| 4,062 | 2018 | Malkov & Yashunin — *Efficient and Robust ANNS Using HNSW Graphs* | *IEEE TPAMI* | https://arxiv.org/abs/1603.09320 · https://doi.org/10.1109/tpami.2018.2889473 · https://openalex.org/W2963469388 |
| 3,238\* | 2020 | **[TeX]** Khattab & Zaharia — *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT* | *SIGIR* | https://arxiv.org/abs/2004.12832 · https://doi.org/10.1145/3397271.3401075 · https://openalex.org/W3021397474 |
| 1,007\* | 2022 | Santhanam et al. — *ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction* | *NAACL* | https://arxiv.org/abs/2112.01488 · https://doi.org/10.18653/v1/2022.naacl-main.272 · https://openalex.org/W3217305727 |
| 684 | 2025 | Faysse et al. — *ColPali: Efficient Document Retrieval with Vision Language Models* | *ICLR* | https://arxiv.org/abs/2407.01449 · https://doi.org/10.48550/arxiv.2407.01449 · https://openalex.org/W4400373146 |
| 647 | 2020 | Guo et al. — *Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN)* | *ICML* | https://arxiv.org/abs/1908.10396 · https://openalex.org/W3034696692 |
| 285 | 2024 | **[TeX]** Gao & Long — *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for ANNS* | *SIGMOD* | https://arxiv.org/abs/2405.12497 · https://doi.org/10.1145/3654970 · https://openalex.org/W4399175194 |
| 260 | 2022 | Santhanam et al. — *PLAID: An Efficient Engine for Late Interaction Retrieval* | *CIKM* | https://arxiv.org/abs/2205.09707 · https://doi.org/10.1145/3511808.3557325 · https://openalex.org/W4306317212 |
| 185 | 2026 | Weller et al. — *On the Theoretical Limitations of Embedding-Based Retrieval (LIMIT)* | *ICLR* | https://arxiv.org/abs/2508.21038 · https://doi.org/10.48550/arxiv.2508.21038 · https://openalex.org/W4414451943 |
| 47\* | 2024 | **[TeX]** Dhulipala et al. — *MUVERA: Multi-Vector Retrieval via Fixed Dimensional Encodings* | *NeurIPS* | https://arxiv.org/abs/2405.19504 · https://doi.org/10.52202/079017-3204 · https://openalex.org/W4415796011 |

### Cluster 5 — VLM Hallucination, Attention Sinks, Gated Attention & Conformal Risk Control (Paper 8)

| Cites | Year | Paper | Venue | Source URLs (arXiv / DOI / OpenAlex) |
| ---: | :---: | :--- | :--- | :--- |
| 3,179 | 2024 | **[TeX]** Xiao et al. — *Efficient Streaming Language Models with Attention Sinks* | *ICLR* | https://arxiv.org/abs/2309.17453 · https://doi.org/10.48550/arxiv.2309.17453 · https://openalex.org/W4387294617 |
| 509 | 2025 | **[TeX]** Qiu et al. — *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free* | *NeurIPS* | https://arxiv.org/abs/2505.06708 · https://doi.org/10.52202/085713-3345 · https://openalex.org/W4417514206 |
| 417 | 2024 | **[TeX]** Angelopoulos et al. — *Conformal Risk Control* | *ICLR* | https://arxiv.org/abs/2208.02814 · https://doi.org/10.48550/arxiv.2208.02814 · https://openalex.org/W4290055968 |

\*OpenAlex splits preprint vs. proceedings records on several works (e.g., AWQ also has 737 cites on GetMobile; ColBERT +328 on arXiv; ColBERTv2 +309 on arXiv; MUVERA +40 on arXiv); only the single primary record's verified count is shown above.
