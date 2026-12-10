# Multimodal Geometry, JEPA World Models, Retrieval Ceilings & Agent Memory

First-principles synthesis of native-resolution visual encoders, predictive
latent world models (JEPA) vs pixel/token reconstruction, theoretical bounds of
neural retrieval embeddings, long-context failure geometry, and non-parametric
agent memory through late 2026. All arXiv IDs verified via
`literature-search-arxiv`. (For symbolic RDF/OWL/SHACL semantics, sealed SQLite
packs, and ANN serving infrastructure, stack with `kg-search-topology`.)

---

## 1. Dynamic-Resolution Vision & Native Multimodal Architectures

Forcing heterogeneous images, dense document scans, and videos into fixed
224x224 or 336x336 square crops destroys aspect ratio, small-font legibility,
and spatial token efficiency. Four architectural invariants replaced fixed-crop
CLIP pipelines:

1. **Sequence-Packed Native Resolution (`NaViT`)** ([2307.06304](https://arxiv.org/abs/2307.06304), Dehghani et al., 2023): Packs patches from variable-resolution, arbitrary-aspect-ratio images into single sequences with block-diagonal attention masks and factorized 2D positional embeddings, allowing flexible compute-vs-resolution scaling at inference.
2. **Naive Dynamic Resolution + 3D `M-RoPE`** ([Qwen2-VL, 2409.12191](https://arxiv.org/abs/2409.12191), Wang et al., Sep 2024): Maps images directly to dynamic visual token counts (avoiding clumsy tile-stitching heuristics) and splits rotary channels into three orthogonal axes **(temporal, height, width)** so 1D text, 2D spatial grids, and 3D video share one unified relative-geometry attention operator.
3. **Unified Multi-Objective Vision Encoders (`SigLIP 2`)** ([2502.14786](https://arxiv.org/abs/2502.14786), Tschannen et al., Feb 2025): Contrastive-only encoders (CLIP/SigLIP-1) excel at global bag-of-concepts matching but produce weak dense spatial/localization features. `SigLIP 2` unifies sigmoid contrastive loss, captioning pretraining, self-distillation, masked prediction, and native aspect-ratio preservation into one encoder.
4. **Continuous Diffusion + Autoregressive Early Fusion (`Transfusion`)** ([2408.11039](https://arxiv.org/abs/2408.11039), Zhou et al., Meta, Aug 2024): Discretizing images into VQ tokens bottlenecks fidelity and wastes vocabulary capacity. `Transfusion` trains a single Transformer backbone with next-token cross-entropy on text and continuous flow/diffusion loss on image patches (bidirectional within an image, causal across sequence), outperforming discrete-token unified models at matched FLOPs.
5. **Optical 2D Context Compression (`DeepSeek-OCR` & `DeepSeek-OCR 2`)** ([2510.18234](https://arxiv.org/abs/2510.18234), Oct 2025; [2601.20552](https://arxiv.org/abs/2601.20552), Jan 2026): Tests an audacious information-density inversion: rendering long textual documents as 2D visual tokens compresses context dramatically into far fewer visual embeddings, with `DeepSeek-OCR 2` adding **Visual Causal Flow** (causal visual token reordering) inside `DeepEncoder V2` to align 2D reading order with LLM decoding. **Uniform-scaling & OCR grounding caveats:** Zero-training 2D spatial reverse water-filling ($f_k \sim 1/h_k$) crashes VLM OCR accuracy `-22.8..-34.1 pp` by crushing math subscripts and slicing 2-column prose (`fs-b8d6`) — keep uniform page scaling unless the VLM is natively trained on variable-DPI bands; and on sigmoid-gated OCR VLMs (`OvisOCR3`), zero-pass attention visual-grounding mass (`alpha_vis`) sits at chance (`AUROC 0.5037`, `fs-2vja`) — use Split-Conformal Risk Control on `min_window_margin` instead.
6. **Adaptive Parallel Context Encoding (`APE` & `PEVLM`)** ([2502.05431](https://arxiv.org/abs/2502.05431), Yang et al., Feb 2025; [PEVLM, 2506.19651](https://arxiv.org/abs/2506.19651) / `W4414684435`, Jun 2025): Compresses multi-document / multi-page prefill by encoding chunks in parallel with shared prefixes and overlapping positions to cure sliding-window starvation (e.g., `W=512` on `Gemma-4-E2B`). **Critical calibration rule:** Overlapping parallel positions misalign attention unless paired with **shared prefix + attention temperature + scale factor**, and parallel windows degrade multi-step CoT ([2305.15262](https://arxiv.org/abs/2305.15262)) — restrict parallel encoding strictly to 1-pass Choice / extraction prompts.

---

## 2. JEPA & Predictive Latent World Models vs Pixel/Token Reconstruction

### The Information-Theoretic Flaw of Generative Pixel/Token World Models
Autoregressive video/pixel predictors and masked-pixel autoencoders (MAE)
allocate enormous capacity to predicting high-entropy, unpredictable stochastic
details (exact leaf flutter, water ripples, texture grain, surface phrasing).
Because pixel MSE averages over multimodal futures, generative world models
either blur or burn massive diffusion compute reconstructing irrelevant noise.

### The JEPA Invariant: Predict Abstract Latent State, Discard Unpredictable Noise
A **Joint-Embedding Predictive Architecture (JEPA)** maps context $x$ and target
$y$ into a shared latent space via encoders $E_\theta(x), E_{\bar{\theta}}(y)$
and trains a predictor $P_\phi(E_\theta(x), z)$ to predict $E_{\bar{\theta}}(y)$
conditioned on latent/action variables $z$, allowing the encoder to **discard
unpredictable nuisance dimensions**:

| Milestone | Verified Source | Key Architectural / Theoretical Advance | Empirical & Structural Payoff |
| --- | --- | --- | --- |
| **I-JEPA** | [2301.08243](https://arxiv.org/abs/2301.08243) (Assran et al., 2023) | Predicts abstract image-block embeddings from context blocks without pixel decoding or hand-crafted augmentations | Strong semantic linear-probe features at fraction of MAE/DINO compute; relied on EMA teacher + stop-grad to avoid collapse |
| **V-JEPA 2** | [2506.09985](https://arxiv.org/abs/2506.09985) (Assran et al., Jun 2025) | Action-free pretraining on >1M hours of internet video + post-trained **action-conditioned world model (`V-JEPA 2-AC`)** | Zero-shot robotic pick-and-place / manipulation planning via MPC in latent space from image goals |
| **LeJEPA (`SIGReg`)** | [2511.08544](https://arxiv.org/abs/2511.08544) (Balestriero & LeCun, Nov 2025) | Proves **isotropic Gaussian** is the optimal embedding distribution minimizing downstream prediction risk; introduces **Sketched Isotropic Gaussian Regularization (`SIGReg`)** | Eliminates *all* SSL anti-collapse heuristics (no stop-grad, no EMA teacher-student, no fragile schedulers) in ~50 LOC, linear time/memory, 79% ImageNet-1k frozen ViT-H/14 |
| **VL-JEPA** | [2512.10942](https://arxiv.org/abs/2512.10942) (Chen, Shukor, LeCun et al., Dec 2025) | Vision-language JEPA predicting **continuous embeddings of target text** instead of autoregressive tokens; invokes lightweight text decoder only selectively | Matches/beats token-space VLMs with **50% fewer trainable parameters**; **selective decoding cuts decode ops 2.85x**; beats CLIP/SigLIP2 on 8 video cls + 8 retrieval sets |
| **V-JEPA 2.1** | [2603.14482](https://arxiv.org/abs/2603.14482) (Mur-Labadia et al., Mar 2026) | Dense predictive loss over *both* visible and masked tokens + **deep multi-layer self-supervision** + unified image/video tokenizer | Unlocks dense spatial/depth/navigation features previously weak in pure top-layer global JEPAs |

**Critical Failure Mode & Boundary:** Pure latent JEPAs deliberately discard
unpredictable surface syntax. For tasks demanding *exact verbatim/symbolic
extraction* (exact JSON numbers, legal citations, OCR spelling), JEPA latents
must be paired with a selective token-level decoder or high-resolution symbolic
grounding rather than used standalone.

---

## 3. Neural Retrieval Representation Geometry & Theoretical Ceilings

### The Single-Vector Sign-Rank Barrier (`LIMIT`)
- **On the Theoretical Limitations of Embedding-Based Retrieval** ([2508.21038](https://arxiv.org/abs/2508.21038), Weller, Boratko, Naim, Lee, Google DeepMind, Aug 2025): Connects dense dot-product retrieval to learning-theoretic **sign-rank**. A fixed embedding dimension $d$ strictly caps the combinatorial number of distinct top-$k$ document subsets expressible by *any* query vector, **even when optimizing unconstrained free embeddings directly on the test set**.
- On the realistic **LIMIT** stress benchmark (simple multi-attribute combinations), SOTA single-vector models collapse regardless of parameter scale or training corpus. **First-principles rule:** never expect larger single-vector bi-encoders to solve arbitrary compositional, logical, or negation queries.

### Four Verified Escapes From the Single-Vector Bottleneck
1. **Multi-Vector Late Interaction (`MaxSim`)**:
   - **ColBERTv2** ([2112.01488](https://arxiv.org/abs/2112.01488), Santhanam et al.) stores per-token embeddings compressed 6-10x via centroid residuals, computing $\sum_{i \in Q} \max_{j \in D} q_i^\top d_j$ to preserve fine-grained compositional matching far beyond single-vector sign-rank. **Practical contextual-chunking win:** Even without training a dedicated ColBERT model, splitting `4K` contextual encoder outputs into contextual 256-char sub-chunks (retaining document header prefixes inside each 4K window) escapes single-vector averaging collapse (`LegalBench-RAG` `+7.17 pp` at zero extra encoding cost), and adding margin-gated 1-pass `GenRM` with neighbor spans lifts precision further (`+9.51 pp`), whereas reranking with isolated-snippet encoders strips document context and regresses both `LegalBench` and `NanoSciFact`.
   - **ColPali** ([2407.01449](https://arxiv.org/abs/2407.01449), Faysse et al., Jun 2024) applies `MaxSim` directly over VLM image-patch embeddings of entire document pages, eliminating brittle PDF layout/OCR/chunking losses on charts and tables (`ViDoRe`).
2. **Corpus-Contextualized Document Encoding:** Standard bi-encoders embed each chunk in isolation, losing anaphora and corpus contrast. **Contextual Document Embeddings (`CDE`)** ([2410.02525](https://arxiv.org/abs/2410.02525), Morris & Rush, Oct 2024) conditions document encoding on neighboring corpus samples via a 2-stage encoder + intra-batch contrastive objective; **Late Chunking** ([2409.04701](https://arxiv.org/abs/2409.04701), Gunther et al., Sep 2024) runs a long-context encoder over the full document *before* pooling span chunks, retaining cross-paragraph entity resolution at near-zero extra cost.
3. **Multi-Granularity Nested Geometry (`MRL`)**: **Matryoshka Representation Learning** ([2205.13147](https://arxiv.org/abs/2205.13147), Kusupati et al., 2022) trains nested prefix losses so coarse-to-fine truncation works cleanly (strictly verify a checkpoint was MRL-trained before truncating dimensions).
4. **Reasoning-Intensive Retrieval (`BRIGHT`) & Cross-Encoders:** **BRIGHT** ([2407.12883](https://arxiv.org/abs/2407.12883), Su et al., Jul 2024) demonstrates that when relevance requires multi-step logic, theorem matching, or bug-to-spec mapping rather than lexical/semantic overlap, all surface bi-encoders fail; combining query-time CoT expansion/reformulation with full cross-attention rerankers or generative verifiers ([2408.15240](https://arxiv.org/abs/2408.15240)) is mandatory.

### Late-2026 Compressed Retrieval, Fusion & Reranking Laws
1. **Bit-Depth Lattice Quantization + Unbiased RaBitQ + SIMD FastScan Beat Cardinality Coresets:** Trying to prune a document's chunk vectors into $k$ extreme-support coresets hits two hard walls — the high-D $\sqrt{2}$ vertex-vs-centroid covering gap and **Popoviciu's spectral wall** ($d_H \ge \sigma_k(R)/\sqrt{n_d}$, killing `0/434` cells when doc effective rank `5.3–11.2 > k`, `fs-abhs`) — while mixed-bit Berger water-filling across MRL bands loses `-2.90 pp` and `1.28×–2.31×` speed to uniform codecs (`fs-5c9v`). Instead, **keep all chunk vectors and compress bit-depth** via `FWHT` + **unbiased RaBitQ rescaling** ($s_{\mathrm{unb}} = \|d_c\|^2 / \langle d_c, \hat d\rangle$, [RaBitQ 2405.12497](https://arxiv.org/abs/2405.12497), `fs-nwnd`: `pq4d_c16` `+2..+12 pp` R@10, `e8_2b` `3.8×` lower RMSE at `0 B`) + register-LUT SIMD FastScan (**`E8Q`/`E8Q-FS`**, [2612.06162](https://arxiv.org/abs/2612.06162), Dec 2026: `+77.8%` QPS @ `99.07%` recall; `.vpack v3` `l5_r4`/`pq4d_c16` with `FP32` MaxSim LUTs).
2. **Fixed `TMM+CC`, Thin-QR Bottlenecks & `embedding_rank` Diagnostics:** Across 2,434 multi-encoder evaluations, score-shape correlation $r$ flips sign across encoders (`+0.0666` BGE vs `-0.0806` Emb2), causing query-adaptive EB-SNR fusion and PWM-GPD EVT to trail fixed **`TMM+CC`** ([2210.11934](https://arxiv.org/abs/2210.11934), `theoretical_mins=(None, 0.0)`, `+0.94..+1.33 pp` nDCG@10, `1.45×` faster than RRF, `fs-zcda`). Audit effective embedding rank via **`embedding_rank`** ([2612.02850](https://arxiv.org/abs/2612.02850), `fs-79mn`) and exploit exact linear rank bottlenecks (`512 -> 768`) with `0 B` static FP64 **thin-QR (`Q_512`)** behind a fail-closed `vectorSpace` ABI guard (`2.38e-7` parity, `-33%` RAM, `fs-8sy6`).
3. **Distilled `MarginMSE + CROQ` Query Cascades & 1-Pass Listwise `A..H` `GenRM`:** Exact Cauchy–Schwarz $L_2$-ball query cascades are vacuous (`~15.5×` candidate bloat, `fs-fkme`); use `MarginMSE`/listwise-KL student distillation paired with `CROQ` uncertainty + BM25-disagreement cascades (`97.6%` of 24L hybrid teacher at `15–20%` escalation). For RAG and OCR page reranking, **1-pass listwise `A..H` `GenRM`** (`fs-eh4q`: `+7.5 pp` Hit@1, `2.86×` faster than pointwise Yes/No) dominates pointwise judging, with an optional `1+1` Choice-then-Verify pass for No-Gold abstention (note **`VERDI`**, [2605.11334](https://arxiv.org/abs/2605.11334), warns of answer-token probability saturation on reasoning judges).

---

## 4. Long-Context Pathology vs Memory-Augmented Agents

### Advertised Context Window != Effective Context Window
- **Lost in the Middle** ([2307.03172](https://arxiv.org/abs/2307.03172), Liu et al.): Exposed U-shaped primacy/recency accuracy cliffs where mid-context retrieval drops below closed-book baselines.
- **RULER** ([2404.06654](https://arxiv.org/abs/2404.06654), Hsieh et al., Apr 2024): Moving beyond toy single-needle NIAH to multi-hop variable tracking, multi-needle retrieval, and frequency aggregation reveals most models degrade well below half their advertised window.
- **NoLiMa** ([2502.05167](https://arxiv.org/abs/2502.05167), Modarressi et al., Feb 2025): Removes literal lexical overlap between query and needle, forcing latent semantic association; effective context drops sharply even on models scoring >99% on standard NIAH.
- **Global Log-Length Attention Scaling (`Sink-Inversion Law`) & Full-Prefill vs. Cached-Haystack Confound:** Scaling all attention logits by $s(L) > 1$ ([SSMax, 2501.19399](https://arxiv.org/abs/2501.19399)) sharpens literal NIAH when $z_{\text{needle}} > z_{\text{sink}}$ yet **inverts non-literal `NoLiMa` (`-42%`) whenever $z_{\text{sink}} > z_{\text{needle}}$**; Bruce ([W7223573784](https://openalex.org/W7223573784), `doi:10.5281/zenodo.23541962`, Oct 2026) proves a unified $\log N$ sink-dilution law showing sink-exempt (`j >= n_sinks`) scaling trades retrieval against abstention and warns against stacking tempering onto YaRN. Always verify long-context attention/indexer promotions with **full uncached prefill+decode** rather than cached-haystack decode-only sweeps (`fs-hp3y`, `fs-xmi1` originally gated `rb2_112_32b` to `L >= 32,768` until `fs-4v6l` added `transient_bf16_prefill=True, jensen_beta=0.0`, verifying `32/32` full-prefill `NoLiMa` parity and promoting `B=1` auto-enable to **`L >= 8,192`** with `8.00×` smaller indexer RAM).
- **Context Rot:** Even when retrieval succeeds, filling context with noisy/stale tool outputs degrades instruction precision and reasoning quality monotonically.

### Non-Parametric & Asynchronous Agent Memory (Why Weight Editing Fails)
- **Why Parametric Weight Editing Fails at Scale** ([2401.07453](https://arxiv.org/abs/2401.07453), Gupta et al., Jan 2024): Sequential factual edits via `ROME`/`MEMIT` enter a gradual forgetting phase followed by abrupt **catastrophic forgetting** that destroys general language competence. Never use rank-1 parametric weight editing as a continual agent memory store.
- **Hierarchical Virtual Context (`MemGPT`)** ([2310.08560](https://arxiv.org/abs/2310.08560), Packer et al., 2023): Treats the LLM context window like OS main RAM and external stores as disk, letting the agent explicitly page, summarize, and evict working memory via tool calls.
- **Associative Non-Parametric Continual Memory (`HippoRAG 2`)** ([2502.14802](https://arxiv.org/abs/2502.14802), Gutierrez et al., Feb 2025): Combines an open knowledge graph with full passage nodes, Personalized PageRank multi-hop associative linking, and LLM recognition-memory filtering, achieving continual factual integration without forgetting or flattening relational structure into isolated chunks. (Note: guard PPR against hub supernode capture on dense vocabularies; see `kg-search-topology`.)
- **Sleep-Time Compute** ([2504.13171](https://arxiv.org/abs/2504.13171), Lin et al., Letta/UC Berkeley, Apr 2025): Inverts the test-time-only compute assumption by running asynchronous background reasoning during idle intervals to transform raw context $c \to c'$ (pre-computing inferences, cross-linking entities, pruning context rot), slashing online latency and amortizing reasoning FLOPs across multiple future queries.

---

## Verified Reference URLs (arXiv)
- https://arxiv.org/abs/2112.01488 | https://arxiv.org/abs/2205.13147 | https://arxiv.org/abs/2301.08243 | https://arxiv.org/abs/2307.03172
- https://arxiv.org/abs/2307.06304 | https://arxiv.org/abs/2310.08560 | https://arxiv.org/abs/2401.07453 | https://arxiv.org/abs/2404.06654
- https://arxiv.org/abs/2407.01449 | https://arxiv.org/abs/2407.12883 | https://arxiv.org/abs/2408.11039 | https://arxiv.org/abs/2408.15240
- https://arxiv.org/abs/2409.04701 | https://arxiv.org/abs/2409.12191 | https://arxiv.org/abs/2410.02525 | https://arxiv.org/abs/2502.05167
- https://arxiv.org/abs/2502.14786 | https://arxiv.org/abs/2502.14802 | https://arxiv.org/abs/2504.13171 | https://arxiv.org/abs/2506.09985
- https://arxiv.org/abs/2508.21038 | https://arxiv.org/abs/2510.18234 | https://arxiv.org/abs/2511.08544 | https://arxiv.org/abs/2512.10942
- https://arxiv.org/abs/2601.20552 | https://arxiv.org/abs/2603.14482 | https://arxiv.org/abs/2210.11934 | https://arxiv.org/abs/2305.15262
- https://arxiv.org/abs/2405.12497 | https://arxiv.org/abs/2501.19399 | https://arxiv.org/abs/2502.05431 | https://arxiv.org/abs/2506.19651
- https://arxiv.org/abs/2605.11334 | https://arxiv.org/abs/2612.02850 | https://arxiv.org/abs/2612.06162 | https://openalex.org/W7223573784
