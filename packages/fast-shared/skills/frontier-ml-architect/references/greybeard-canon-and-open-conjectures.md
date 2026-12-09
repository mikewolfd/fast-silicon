# Greybeard Classical Canon, Adjacent-Field Algebra & Open Conjectures

When modern ML baselines already saturate hardware ceilings (e.g., native kernels
hitting `>= 95%` of physical DRAM bandwidth or MMA TFLOPS), iterating inside the
last 24 months of H100-centric arXiv preprints yields diminishing returns. Use
this playbook to widen the top of the hypothesis funnel with **1940s–1990s
bandwidth-starved theory**, **adjacent-field algebra**, and **open mathematical
conjectures**, then funnel bets through a ruthless **real-weight kill-fast and
constraint-flip gauntlet**.

---

## Part 1: The 10-Step Physics-Wall Ideation, Kill-Flip & Post-Win Novelty Loop

Run this loop whenever a baseline is pinned to a physical ceiling (`Bytes / BW`,
SRAM capacity, or sequential step latency):

1. **Pin the Irreducible Physics Ceiling First:** Measure actual DRAM bandwidth,
   usable pre-swap working set, OS page-cache boundary, and compute-vs-BW knee on
   the target silicon. Confirm the baseline already saturates that ceiling before
   inventing new math (never write clever algebra to beat a sloppy baseline).
2. **Start With a Naive Reframing ("Dumb Question"):** Strip away ML conventions
   and ask an unconstrained systems question (e.g., *"Can we compute directly on
   compressed vectors like homomorphic encryption without the encryption?"*).
3. **Decompose the Runtime Equation Into Orthogonal Axes:** Force bets into
   disjoint levers so survivors *multiply* when stacked instead of fighting over
   the same bottleneck:
   - *Axis A — Information density per bit read* (vector/lattice geometry)
   - *Axis B — Conditional / progressive byte skipping* (don't read zero/tail bytes)
   - *Axis C — Compressed-domain compute* (inner products without full decompression)
   - *Axis D — Amortization per sweep* (more output tokens or queries per weight read)
4. **Strip Adjacent High-Constraint Fields to Pure Algebra:** Ask which field
   faces an *even harsher* version of your constraint (e.g., FHE, where unpacking
   is cryptographically forbidden) and steal only its noiseless algebraic tricks.
5. **Raid the 1940s–1990s Greybeard Canon:** Mine telecom, DSP, coding theory,
   and combinatorics built for starving bandwidth, tiny registers/SRAM, and cheap
   bitwise ALU — conditions that mirror modern consumer UMA and edge silicon far
   better than H100 HBM ratios.
6. **Map Open & Incomplete Mathematical Conjectures Onto the Bottleneck:**
   Identify which unproven theorems sit directly on your wall. Open conjectures
   separate *hard impossibility barriers* from *unexplored constructive space*,
   and real neural weights carry extra structure (isotropic after `FWHT`, low-rank
   cones, Zipf routing, sparse activation energy) that admits practical wins even
   when the worst-case general conjecture remains unsolved.
7. **Pair Classic Theory With Modern Conditioning + Silicon Screening:** Almost
   no 1970s–90s theorem works raw on heavy-tailed Transformer tensors. Pair it
   with a conditioning transform (`FWHT-64` Walsh-Hadamard pre-rotation, rank-1
   cone deflation, per-layer sensitivity KKT) and screen upfront for GPU physics:
   *stateless register ALU* vs *serial dependency*, *0-byte/small SRAM* vs *LUT
   thrash*, and *zero host-GPU syncs*.
8. **Run a Pre-Registered Kill-Fast Gauntlet on Real Weights (Plus "Good-Luck"
   Hardware Receipts):**
   - *Stage 0 (~5 min, zero custom kernels):* Test 8–12 bets simultaneously on
     **real checkpoint weights and live activations** (synthetic Gaussians hide
     nonlinearity blowups, router ties, and residual rotation). Kill ~60–70% here.
   - *Stage 1 (Pipelined pure-GPU race, `chain_ops >= 32`, paired `ABBA`):* Race
     survivors against native kernels with chained GPU ops so fixed host-sync
     floors (`~150–200 µs`) cannot mask real gains or fake ties. If a Stage-0
     accuracy kill already has a compiled prototype kernel, run it **once** to
     harvest secondary silicon laws (e.g., exact stateless integer ALU ops hidden
     behind DRAM latency).
   - *Stage 2 (Isolated subprocess E2E):* Score `docs/s × blind_OOD_accuracy`
     alongside OS physical peak memory and zero swap delta.
9. **Flip Kills Across Silicon & Domains (`/steal`), Then Lock Into Memory:**
   Never treat a kill as wasted effort. Ask three forensic questions on every
   `KILL`:
   - *What exact physical constraint killed it?*
   - *Does shifting silicon compute-to-BW ratio flip it (e.g., Base vs Pro/Max)?*
   - *Where else in the stack (dense vs MoE, JSON vs prose, retrieval vs weights)
     does that killer constraint vanish?*
   Immediately write the kill, root cause, and **delta-condition to re-test**
   into the Dead-Ends Registry so future waves start smarter.
10. **Run the Post-Win Novelty Gate & Subagent Literature Harvest:**
   Do not stop at `PROMOTE` on a major breakthrough. Ask ruthlessly whether the
   win is routine engineering or genuinely original research that others would
   care about — and if it could be original, spawn a subagent using
   `literature-search-arxiv` + `literature-search-openalex` to return a hard
   `PROPOSAL` or `DENIAL` *while* harvesting new ideas to build on and freshly
   documented mistakes to avoid (see Part 5 below).

---

## Part 2: 1940s–1990s Greybeard Canon & Adjacent-Field Transfer Matrix

| Era / Source | Classical / Adjacent Mechanism | Modern Conditioning Needed | GPU / Silicon Survival Rule | Empirical Lesson & Domain-Flip Pattern |
| --- | --- | --- | --- | --- |
| **1982–83 / 2026** | **Conway–Sloane Algebraic Lattices** (`E8`, Leech $\Lambda_{24}$; Sabin–Gray Gain-Shape VQ `1984`; `EPTQ` factored $E_8$ [W7225111754](https://openalex.org/W7225111754)), **32D Zador-Breaking $L_5$** (Gold-$x^3$ dual-BCH $\sqrt{8}\Lambda_{B^+}(C_{\mathrm{Gold}})^*$), & **64D Construction D $L_D(C_0^{(14)}/\mathrm{eBCH}_{16}, \mathrm{eBCH}_{51})$** | `FWHT-64` (or **zero-FWHT diagonal-$H_{ii}$ / $LDL^T$-$D_{ii}$ weighted CVP + `ESG_d`** `-44%..-68%` KL, `+2.5–10.9%` decode, `CurveTQ` [2610.09212](https://arxiv.org/abs/2610.09212), or online post-gate random-sign `RHT-4096` for correlated `o_proj`) + mandatory 6-bit log-ratio sub-gain on $L_5$ (`0` extra bytes) + zero-byte FP16 scale sign-bit companding (`E8-2b WC1_C` `-20%..-31%` KL; `L5` `w3[15]` dual-grid `-10.2%/-19.9%` 32L KL, `fs-esam`; `.vpack m4w` `+0.42/+0.95 pp` R@10) + $L_\infty$ box Minkowski gauge on `L5-R5` (`+0.10 dB`, `0 B`) + Plotkin–Dumer `B2_4x2` / decoupled $8\times 8$ quarter-FHT encoder (`42,900×` faster: `35 days -> 46 s` for 4B) or `128`-FWHT + $\mathbb{F}_{64}$ algebraic Chase-BCH on `L_D^(14)` (`172.7K vec/s` = `11.05M w/s`, within `+0.005–0.017 dB` of exact MITM CVP). *KILLED: Intra-block Walsh-flattening (`-0.067..+0.043 dB`); Block-64 `LDLQ` on un-rotated `o_proj`; `L5-R3` sub-3b ladders (`-1.14 dB` vs `E8-2b`); `E8-3b` companding (`+8.4%..+18.3%` KL).* | **Stateless pure-register decode** (`B_sep`, zero TG-SRAM, zero barriers; cache-line-aligned `cl1152` `bp32` for `E8-2b`; watch `k_lanes` divisibility on `K=2560` -> `k_lanes=8`); pair prefill/batched GEMM with **zero-`tg_x` padded-`Ws` scalar-register `NAXTile`** (`BM=64/128` Dense `1.44×–1.57×`, MoE `BM=16` `1.15×–1.33×` beating native `MLX-Q3` `1.26×–1.30×`; restrict `MPP::matmul2d` strictly to aligned `M == BM`). **Raw modulo flat-torus wrapping (`-2.45..-2.54 dB`, `FMP-1`) and inline $Q_{2E_8}$ Voronoi shaping (`50.7 GB/s` vs `126.9 GB/s`) both FAIL `M=1` QMV** (`~110–123` lane-cycles/8D vs Apple10's `49.1` DRAM budget); `Q_{2E_8}` amortizes `<= 20%` at `M_eff >= 27` (`~B=32`) NAX or `Q >= 38` batched `.vpack`. | **Major Win + Silicon Boundary:** `L5-R4`/`R5` + 6b sub-gain hits `121–132 GB/s` on M5 (`1.08×–1.28×` vs E8 & MLX `Q2/Q3/Q4`, `-28.2%` KL vs MLX-Q3 at `-0.5 bpw`), `E8-2b WC1_C` hits `129 GB/s`, and GPU `.vpack v3 l5_r4` lifts R@10 `+10.4 pp` (`2.66×–2.95×` Q-tiled `fs-7hvx`). Radial-clamped `L5-V3.0` (`+0.56..+0.715 dB`, `-11.5%` KL vs `L5-R4`) and 64D **`LD14-V`** (MLP-only `LDLQ64` `+0.91–1.26 dB H` vs `E8`, `+0.13–0.30 dB H_RD` vs `L5-V`; `N=20K Q=1024` `.vpack` `LD14-V3.25 1a` `+3.20/+3.79 pp R@10` over `l5_r4`) are **killed for `M=1` QMV & un-rotated `o_proj`** and preserved strictly for **MLP-only batched/prefill tiled GEMM (`M_eff >= 32`)** and **batched-query (`Q >= 32`) `.vpack` ETL**. |
| **1982 / 1990 / 2026** | **Ungerboeck Set-Partitioning + Marcellin–Fischer Coset Trellis (`TCQ-16`)** → **`CPTC` + `CurveTQ`** ([2611.22019](https://arxiv.org/abs/2611.22019), [2610.09212](https://arxiv.org/abs/2610.09212)) → **Zero-IMUL Bit-Sliced `XOR-Trellis`** ([2610.00432](https://arxiv.org/abs/2610.00432)) & **`Proteus`** ([W7238642678](https://openalex.org/W7238642678)) | Offline `0.82s` diagonal-$H_{ii}$ / $LDL^T$-$D_{ii}$ GPU Viterbi (`CurveTQ` — also flagging per-block trellis start states `+1–3 pts` and factored sub-block scaling; `50.9s` `L=12` / `1.65 min` `L=14` for 3.57B weights) eliminates online Hadamard and LDLQ; pair `XOR-Trellis` with per-layer adaptive RHT guard (App. D). | **Serial `TCQ-16` (`0.15×–0.42×`) AND `CPTC` `simd_shuffle`/`2×16b IMUL` are KILLED on Apple10 `M=1`:** `64B` `simd_shuffle` saturates cross-lane shuffle (`24.0–30.7 GB/s`) and stripped `2×16b IMUL` caps at `58.6–69.6 GB/s` (`207.8–246 Gw/s` vs `426.7 Gw/s` needed for `120 GB/s` at `2.25 bpw`). Apple `M=1` decoders MUST be lookup-free & zero-IMUL: word-parallel bit-sliced **`XOR-Trellis`** (and `Proteus` lookup-free compute codes) decodes 16 weights in `0.56` bitwise ops/weight (`0` IMUL, `0` `simd_shuffle`, `0` TG-SRAM; page-align 1 KiB LUT to 4 KiB to eliminate M5 slab aliasing `+10.7 GB/s`). | **PROMOTED on Apple Silicon:** **`XOR-Trellis`** (`2.25 bpw`, `L=14`, `115–120 GB/s` M5 = `1.26×–1.33×` vs `FWHT64+L5-R4`, `RES32 75.61 mnats` in `1.65 min` GPU Viterbi); fused `BM=32` NAX tile-dequant **KILLED** (`0.775×`) → use decoupled BF16 dequant → native MLX GEMM for `M >= 16` (gated strictly to `avg_tok_per_exp >= 8` on MoE to prevent multi-GiB full-E expansion OOM). |
| **1948 / 1993** | **Shannon Procedural Random Codebooks (`Philox` PRNG) + OMP** | `FWHT-64` pre-rotation. | Strictly loses SQNR to optimal algebraic lattices (`-1.15 dB` vs `E8` at higher bit-rate), **but** stateless `Philox` kernel proved `<= 8` register int ops/8w hide behind DRAM latency (`0.96×–1.01×`). | Valuable **"run for good luck" receipt**: proves stateless algebraic register decoders pay zero runtime ALU tax on UMA GPUs. |
| **1969 / 1971** | **Strassen–Winograd Sub-Cubic Matrix Multiplication** ([DropKS, 2612.03052](https://arxiv.org/abs/2612.03052), Dec 2026) | Peel outlier rows + fold 4-bit/8-bit dequantization into adjacent additions for large prefill matrices ($\ge 2048 \times 2048$). | **Strict Ridge-Point Boundary:** Extra DRAM traffic (`6MK+3.125KN+6MN` bytes unfused) loses on H100s AND makes unfused 1-level Strassen `< 1.0×` (`0.42×–0.965×`) across all LLM shapes on high-ridge Apple10 Base M5 NAX (`122–203 FLOP/B`); wins `8.5%–20%` strictly with custom fused dequant-into-add Metal kernels on lower-ridge M1–M4 Max (`25–40 FLOP/B`). | Textbook **Silicon Compute-to-BW Flip**: verify the exact chip ridge point and fused-add elimination before porting sub-cubic GEMM wrappers. |
| **1970 / 1974** | **Method of Four Russians / Peled–Liu Distributed Arithmetic** (bit-plane LUTs) + **Homomorphic `4D-PQ` / `64-QAM`** + **$E_8$ FastScan (`E8Q`, [2612.06162](https://arxiv.org/abs/2612.06162))** | Orthogonal pre-rotation + offline K-means / residual additive or $E_8$-root codebooks. | **Fails high-fan-out MoE** (`0.37×–0.74×`): per-expert SRAM LUT thrash + split bit-planes lose to fused SIMD affine decode (and Four-Russians TG LUT lost `1.12×–1.32×` to pure-register `B_sep` on `L5`). | **Classic Domain Flip:** Move `4D-PQ` (`C=16`) or training-free 1-bit/0.5-bpd **`E8Q` FastScan LUTs** (`+77.8%` QPS @ `99.07%` recall) to **retrieval**, where `T[g,c]` builds *once per query* across `250K` docs (`16×` smaller, `4.5×–5.2×` faster than FP16 at exact recall). |
| **1971** | **Berger Reverse Water-Filling** (progressive bit allocation across skewed weights / layers) | Match packed mixed-bit budgets to multi-domain Zipf-KKT (`oQ3.25e`) or layer-importance PLE tiers (`I8/Q6 + Q4 + Q2-g64`). | **Math wins on layer/expert granularity; bit-plane storage (`0.62×`) & intra-vector/spatial band splitting fail:** Always realize via **native packed mixed-bit tensors + offline permutation** (`n_hot` split `gather_qmm` / zero-copy `_layer_idx_mx`), never bit-planes or masked dual calls (`1.86×–2.32×` slower). | **Proven Production Win + Empirical Kills:** `oQ3.25e` cuts `KL_free` `2.8×–2.9×` while running *faster* than uniform Q3 (`0.859×` M4P / `0.913×` M5 prefill); 3-tier `FP16`-scale PLE cuts multilingual OOD KL `40%–46%` (`bits >= 6..8` only). **Both MRL 128D-band (`fs-5c9v`) and 2D spatial pre-ViT (`fs-b8d6`) reverse water-filling are empirically KILLED** (dominated by uniform `.vpack` / uniform page scaling); only block-level 2.50 bpw `L5` PCS remains open. |
| **1960s / 2001** | **Bilateral Ruiz Matrix Equilibration** (iterative row/column norm balancing; [2612.01267](https://arxiv.org/abs/2612.01267)) | Exact-scale row-blockwise `int8_blk32`/`int8_ef4` are already algebraically invariant to left scaling $D_L$, while column scaling $D_R \neq \alpha I$ breaks single-key GDN delta updates (requiring a bi-orthogonal update) and creates non-normal transition spikes ($\lVert\tilde{P}_t\rVert_2$ up to `73.5×` vs `1.0`). | **KILLED on live `int8_blk32`/`int8_ef4` GDN states (`FMP-5`):** regressed skewed live output SQNR `-0.26..-0.91 dB` while production `int8_ef4` dominates `11×–101×` (`+21 dB`, `min_cos >= 0.9998`) with zero non-normal blowup. | **Narrow Static Scope Only:** Keep production `int8_ef4` for live GDN state (reserve $D_R$-only equilibration strictly for one-shot per-head INT8 / non-`ef4` static snapshots); never combine with global or 4-bit `Forget Faster` $\kappa=2$ decay (`fs-8dlb`, `FMP-5` KILL). |
| **1995** | **Goemans–Williamson 1-Bit Random Hyperplane Sketching** (`XOR + popcount`) | **Causal Rank-1 Cone Deflation** (strip shared mean/cone axis before sign hashing; never pre-RoPE carrier alone without `e0`) + `FWHT` + DC term; never put `precise::cos`, 32-word unroll, or L1-spilling `4bQ` inside token loops. | Saturates 1-bit ALU (`15.7×–16×` smaller) on large `16K–256K` sweeps; pair with 4D zero-copy `Q8/Q4-QuaRot` sparse gather (`0` `_sparse` copies); auto-bypass Stage-1 on tiny corpora (`n_docs <= top_r`). | **Strong Win + KV Boundary:** `100%` 64K Needle@64 (`2.2×–5.8×` vs BF16 KV; `9.1×–12.1×` 32K SDPA); `4.4×–5.6×` vs FP16 / `25×` vs INT8 `MaxSim` at `1.0000` recall; paired with single-buffer V-only `k_eq_v` (`-50%` KV RAM, `2.04×` M5 BF16), zero-trig `D=512` `Defl496-Q4-64B` (`5.57×` vs `kv_i8`), and `Sink4/8+Hot32` BF16 windows (`-47%..-57%` `Q4-QuaRot` KL) fused inline into Split-K GQA Metal FlashDecoding (`3.06×–3.33×` vs prod, `2.14×–2.53×` vs BF16); paged `L5-R4` V, 3-bit V, and Token-FWHT V are **KILLED**. |
| **1949 / 1972 / 1988 / 1995** | **Von Neumann–Ulam / DKM Monte-Carlo Sampling**, **Cover / Kanerva / Plate CDMA & Holographic Superposition**, **Temporal Sigma-Delta (`dx_t`)** | Audited directly on real Transformer activations and nonlinearities. | **Hard Math Kills on Real Weights:** `SiLU` amplifies CDMA crosstalk (`-7..-11 dB`); unbiased MC variance crushes SQNR (`1.3–5.2 dB`); consecutive residual states rotate `~90°/tok` (`norm(dx)/norm(x) ≈ 0.92`). | Why **Stage-0 real-weight math screening** is mandatory: synthetic linear toys hide `SiLU` blowup and token-to-token vector rotation. |
| **1845 / 1965** | **Jacobi / Anderson Fixed-Point Parallel Iteration** | Lossless verification + grammar/n-gram carry-over. | **Fails high-fan-out MoE** (`0.50×–0.63×`): coupon-collector expert fan-out makes `T=4` verify `2.02×` slower than `T=1`, exceeding parallel carry-over acceptance. | Keep multi-token parallel verify (`PLD` / `MTP`) on **dense models** or amortized low-fan-out regimes where verify cost stays near `1.1×–1.4×`. |
| **Adjacent (FHE)** | **Noiseless FHE Algebra:** `CKKS` SIMD slot packing, `TFHE` programmable LUTs, `BGV` modulus-switching chain | Drop all LWE cryptographic noise; keep only pure ring/slot/LUT mechanics. | `CKKS` `half4` LUT packing drives `4` batch items per weight byte; `TFHE` bakes non-uniform companding/scaling into query LUTs for `0` inner-loop ops; modulus chain mirrors sensitivity mixed-bit schedules. | Always mine high-constraint adjacent fields (crypto, telecom, HPC, databases) for structural tricks after stripping their domain-specific tax. |

---

## Part 3: Open & Incomplete Mathematical Conjectures Radar

Before declaring a ceiling "impossible," map the bottleneck to the nearest
**unsolved or incomplete theorem**. Even when the worst-case general conjecture
stays open, real neural networks live in structured sub-manifolds where
constructive breakthroughs are immediately testable:

| # | Open / Incomplete Mathematical Frontier | Core Unresolved Question | Direct ML Systems Bottleneck | Practical Constructive Lever Today |
| --- | --- | --- | --- | --- |
| **1** | **Online Matrix-Vector Preprocessing (`OMv`) Conjecture** *(Henzinger et al. 2015; Larsen–Williams 2017 cell-probe upper bound $O(N^2 / 2^{\Omega(\sqrt{\log N})})$)* | Given fixed weight matrix $W$ and unlimited offline preprocessing, can arbitrary $Wx$ queries run in truly sub-quadratic memory reads $O(N^{2-\delta})$? | **The DRAM bandwidth speed-of-light** for $B=1$ LLM decode (`Params × Bits / BW`). | Exploit **approximate $\epsilon$-`OMv` on structured activations**: decoupled 3-pass `hi2`/`lo2` nibble-half splitting (`H2-v2`, `1.36×–1.63×` dense MLP) and column-major live `SwiGLU` `down_proj` skipping (`1.41×–4.52×`, `0.0%` flips under JSON schema) physically skip DRAM bytes — noting dense `FWHT` rotations destroy post-activation column sparsity. |
| **2** | **Gersho's Conjecture (1979) & Optimal `16D`/`32D`/`64D` Quantizer Lattices** *(Global Gersho stays open; Oct–Nov 2026 solved 3D BCC [2610.28547](https://arxiv.org/abs/2610.28547)/[2610.39705](https://arxiv.org/abs/2610.39705)/[2611.09523](https://arxiv.org/abs/2611.09523), global 4D $D_4$ [2611.00100](https://arxiv.org/abs/2611.00100), $BW_{2^m}$ Clifford norm spectrum [2610.15288](https://arxiv.org/abs/2610.15288), and finite-$n$ random-lattice NSM Voronoi spherical CDF bounds [Ordentlich, IEEE TIT Mar 2026, W7133237629](https://openalex.org/W7133237629); Dec 2026 proofs established **zero-hypothesis full-$\mathbb{R}^8$ pure-kernel Lean 4.36 $E_8$ crystallization** (`decide +kernel`, 180 leaves, 0 `sorry`/axioms), **unconditional 16D $BW_{16}$ & zero-MC 24D $\Lambda_{24}$ periodic crystallization** (1,007 exact $\mathbb{Q}$ Farkas duals + 17,765 BZ balls; 39,608 `FE_UPWARD` 0-FMA C Cholesky checks; exact $p_*(BW_{16}) = 81.50 \pm 0.15$), Leech $\Lambda_{24}$ **Case A $p \to \infty$** exact 23-Niemeier Coxeter-number law `+0.03814 > 0` + 80-dps `(0, 59.0]` tightening $G(\Lambda_{24}) \le 0.066187$, **all-$m$ $BW_{2^m}$ minimal-shell phase-transition & Preparata dichotomy** (1-shell beats $G_{\mathrm{CS}}$ iff $m \in \{3..6\}$, $G_{\mathrm{Liu,univ}}$ iff $m \in \{3..8\}$, never $G_{\mathrm{Zador}}$; $\mathbb{Z}_4$-linear Preparata $\dim\ker=27$ collapses $d_{\min}^2: 32 \to 8$ vs BLW $\dim\ker=47$ $d_{\min}^2=24$), **two non-isometric, isospectral 32D Zador-breaking strict 527D local minimizers** ($L_5$ Gold-$x^3$ `G = 0.065315 ± 7e-6` AND $L_5^{(x^5)}$ narrow-sense `eBCH_ns[32,11,12]` `G = 0.06531421 ± 2.85e-6`, `-48.50σ` vs Zador, `c_diag=+467.2σ`, `c_off=+40.4σ`, tied `<0.021%`), and 64D saturation across 90+ binary/$\mathbb{Z}_4$ lattices at `0.062526` + sub-Poisson $\mathrm{Ne}_{64}$/$N_{64}^{(2)}$ (`E1_all = 0.975 < 1`))* | What is the minimum-MSE space-filling lattice quantizer $G_d$, where does spherical-design symmetry invert from minimum to maximum, and do stateless GPU-width (`32D`/`64D`) quantizers beat box-clipping? | **Sub-3-bit model compression** without lookup-table RAM or quality collapse (`16 GB` / `24 GB` consumer devices). | **Production today:** Deploy **`L5-R4`/`R5` ($L_\infty$ box gauge + `w3[15]` dual-grid) + 6-bit sub-gain** (`3.00`/`4.00 bpw`, `B_sep` `121–132 GB/s`, `-28.2%` KL vs MLX-Q3) + zero-`tg_x` padded-`Ws` **`NAXTile`** (`1.44×–1.57×` prefill), **`XOR-Trellis` (`2.25 bpw`, `0.56` bit-ops/w, `115–120 GB/s`)**, and **`E8-2b WC1_C`** (`129 GB/s`, `-20%..-31%` KL, zero-FWHT weighted CVP + `ESG_d` `-44%..-68%` KL). **Hardware boundaries:** Raw modulo wrapping (`-2.45..-2.54 dB`), inline `M=1` Voronoi (`50.7 GB/s`), `CPTC` `simd_shuffle`/`2×IMUL` (`24–69.6 GB/s`), and fused `BM=32` NAX trellis (`0.775×`) are **KILLED** → use decoupled BF16 dequant → native MLX GEMM for `M >= 16` (`avg_tok_per_exp >= 8` on MoE) and reserve `L5-V3.0` / `LD14-V` strictly for `M_eff >= 32` MLP GEMM & batched `.vpack`. **Open math frontiers:** (1) Leech $\Lambda_{24}$ finite bridge `(59.0, P_0)` (reconciling McCullough `W7221575304` radial moments & Bachoc et al. `2502.08819` cold-spot obstruction); (2) 64D non-binary sub-Poisson $\mathrm{Ne}_{64}$/$N_{64}^{(2)}$ certified variational upper-bound decoding against both $G_{\mathrm{Zador}}(64)$ and Ordentlich (`W7133237629`) + off-diagonal `BW_hybrid_sym` strain (`-9.08σ`). |
| **3** | **Tight Constructive Approximate Sign-Rank & Sketching Bounds** *(Forster 2002; `LIMIT` [2508.21038](https://arxiv.org/abs/2508.21038); `openai/math` Fam. 119 Lean-verified binary bias loss)* | How many compositional multi-constraint attention/retrieval subsets can a $d$-dim or 1-bit sign sketch separate before collision? | **Ultra-long `16K–128K` KV shortlisting & compressed neural retrieval** (`NoLiMa`, `MQAR`, `LIMIT`). | Exact Forster does *not* bind sparse top-$k$ ($k \le 64, d=128$); the practical `k ≈ 12` cliff is **random-geometry margin capacity** $k^\star \approx (D-1)/(z^2+1)$. Remove anisotropic bias first — separating pre-RoPE constant positional carriers ([CarrierKV, 2611.26857](https://arxiv.org/abs/2611.26857)) from varying post-RoPE multiplicative cones via **Causal Rank-1 Cone Deflation** (never carrier alone without `e0`; solving [RaBitQCache's 2606.31519](https://arxiv.org/abs/2606.31519) breakdown; Fam. 119 proves nonzero bit bias loses `13%–32%` capacity → `100%` 64K Needle@64 at `32 B/key`), apply **Analytical $\Sigma^{-1}$ Cross-Plane Whitening** (`99.8%` @ `k=16` vs `0%` FP32 at `0` extra KV bytes), and escalate multi-constraint queries to compressed **`MaxSim`** (`1bQ` or `l5_r4`, never L1-spilling `4bQ`). |
| **4** | **Non-Asymptotic *Functional* Rate-Distortion Theory** *(Beyond Shannon 1959 L2/MSE; Sason–Verdú [1508.00335](https://arxiv.org/abs/1508.00335) Thm. 9; `openai/math` Fam. 101 log-concave floor & Fam. 374 Lean Brenier $1/3$-stability)* | What closed-form law maps weight bit-rate $R_l$ in a deep nonlinear network to end-to-end KL divergence, router flips, or **CoT Token Inflation** ([2606.25519](https://arxiv.org/abs/2606.25519))? | **Optimal mixed-bit allocation & Hessian calibration** across layers and MoE experts without brute-force sweeps. | Replace vacuous $C^2$ bounds with the **singularity-free Hellinger-geodesic bound** + Hilbert Efron–Stein additivity. MoE router flips obey a tight two-sided **`3 dB/bit` ($\Theta(2^{-R})$) law** + 1-ULP `BF16` tie cliff (explaining [2611.12634](https://arxiv.org/abs/2611.12634) & [2612.02954](https://arxiv.org/abs/2612.02954)); joint 40-layer flips saturate (`0.062×`) and drown out tiny `Q4_g32` `FP16`-scale gains (`FP16` group scales cross over strictly at **`bits >= 6..8`** where step $\le$ BF16 `0.78%` ULP). On calibration, single-pass `LDLQ` + ridge `d=0.10` (`-10.5%` to `-19.2%` held-out KL vs `d=0.01`) saturates input-only $H_{\mathrm{in}}$; **marginal `FastKron`** ([2608.06291](https://arxiv.org/abs/2608.06291), `-11.3%` R4 / `-25.6%` R3), **`r=32` `SRR`** ([2602.02001](https://arxiv.org/abs/2602.02001), `0/9`), and **learned Givens-butterfly rotations** (`-0.01..+0.03 dB` vs free `FWHT`) are **KILLED** (`fs-qp6p`, `FMP-5`) because high-dim $H_{\mathrm{out}}$ overfits and breaks $(x_t, g_t)$ coupling (and 256E MoE routers are high-rank $r_{\mathrm{eff}}/m = 0.64\text{–}0.96$). **Next lever:** **`FlipFlop` Block-OAS (`2609.14706`) and `Energy-Ordered LDLQ` are KILLED** (Bonferroni `p=0.177`, `-18.7%` cliff, `10×` slower); the winning levers are **multi-domain `H_in` + ridge `d = 0.10–0.20` (`N_cal >= K`, `-17%..-35%` single-layer KL at `1.00×` speed)**, **zero-FWHT diagonal-$H_{ii}$ weighted CVP + lattice-matched `ESG_d` (`-44%..-68%` KL, `+2.5–10.9%` decode)**, `6.17s` scalar `KronQ` trace ranking (`Spearman 0.400 -> 0.867`), `0.82s` diagonal-$H_{ii}$ GPU Viterbi (`XOR-Trellis`), and `0 B` fixed `FWHT`/`RHT-4096`. Keep routers `FP32`, Fisher hooks in `FP32`, and allocate via **Forking-Token Hutchinson** (dense) or **offline-permuted Zipf-KKT (`oQ3.25e`) + `RTAQ` `</think>` experts** ([2611.37751](https://arxiv.org/abs/2611.37751)). |
| **5** | **Exact Parallel-Step Complexity of Sequence Sampling** *(Beyond worst-case $\mathsf{TC}^0$ vs $\mathsf{NC}^1$ vs $\mathsf{P}$; binary $V=2$ adaptive Pólya-urn bound $\Omega(\sqrt{L/\epsilon})$)* | What minimum sequential depth $K^*(L, \epsilon)$ characterizes parallelizable coarse-to-fine generation without independence stutter (`"and and"`)? | **Breaking 1-token-per-sweep generation** (`Block/Set Diffusion`, `NCM-Draft`, `MTP`, `PLD`). | Match parallelism to **mutual-information structure, draft-to-verify cost ratio $r$, and hardware fan-out**: **full-model quantized self-speculation (`3b/2b -> 4b`) is mathematically dead** (`3b/4b` $r=0.801$ caps speedup `< 1.25×` even at $\alpha=1.0$, `2b` PTQ acceptance collapses net gain to `0.89×–1.09×`, and nested $2L_5 \subset L_5$ hits a $\ge 0.97\text{ dB}$ non-rep-tile barrier). Draft heads MUST cost $r \ll 0.1$ (`1`-layer `MTP` `~0.03×`/tok, `PLD`, or **non-negative $r$-state HMM leaf heads** `NCM-Draft` $A_j, E_j \ge 0$ + **Drop-Max Gini** early stop `+22%–41%` TPF). **Frozen-Gumbel Jacobi** needs non-causal anchor seeding + **Drop-First Gini** (`97%` oracle). Keep parallel verify on dense / low-fan-out regimes. |

---

## Part 3B: Tapped-Out Ceilings → Next Mathematical Opportunity Ledger

When an optimization track stalls, distinguish **engineering slack** from a **hard mathematical obstruction**. Each tapped-out frontier below exposes the exact next mathematical lever worth attacking:

| Tapped-Out Frontier | Exact Mathematical / Physical Obstruction | Next Mathematical Opportunity Revealed |
| :--- | :--- | :--- |
| **Extremal Unimodular Spherical-Design Lattices ($BW_{32}$, $BW_{64}$), 32D $L_5$ / $L_5^{(x^5)}$ Twins, & 64D Binary / $\mathbb{Z}_4$-Linear Code Towers** | Spherical 7-design rigidity turns $BW_{2^m}$ ($m \ge 5$, incl. $BW_{32}$, $BW_{64}$ `-19.29σ`) into **strict local maxima** in moduli space, with 1-shell bounds beating $G_{\mathrm{CS}}$ iff $m \in \{3..6\}$ and never $G_{\mathrm{Zador}}$. **Both 32D twins are RESOLVED:** Gold-$x^3$ $L_5$ (`G = 0.065315 ± 7e-6`) and narrow-sense `eBCH_ns[32,11,12]` $L_5^{(x^5)}$ (`G = 0.06531421 ± 2.85e-6`, `-48.50σ` vs Zador, `c_diag=+467.2σ`, `c_off=+40.4σ`) are unconditionally non-isometric, exactly isospectral strict 527D local minimizers tied within `<0.021%`. In 64D, 90+ binary & $\mathbb{Z}_4$-linear families saturate Zador's floor (`0.062526`, with $\mathbb{Z}_4$ Preparata collapsing $d_{\min}^2: 32 \to 8$ vs BLW `24`). | **Non-binary 64D & Leech `(59.0, P_0)` bridge:** (1) In 64D, push exact CVP/decoding on proved **sub-Poisson** non-binary extremal lattices $\mathrm{Ne}_{64}$/$N_{64}^{(2)}$ (`E1_all = 0.975 < 1`, `>= 0.0617815 > G_Liu(64)`) alongside off-diagonal **`BW_hybrid_sym`** strain (`1.54×` deeper, `-9.08σ`); (2) **Zero-hypothesis pure-kernel Lean 4.36 $E_8$**, **unconditional 16D $BW_{16}$**, and **zero-MC 24D $\Lambda_{24}$ periodic crystallization + Case A ($p \to \infty$)** are all PROVED, narrowing Leech to the finite `(59.0, P_0)` bridge. |
| **Hypercube Box-Clipped Lattices (`L5-R3`), Raw Modulo Torus Wrapping, Inline $M=1$ Decode CVP (`L5-V`/`LD14-V`), Fused `BM=32` NAX Trellis, & `CPTC` `2×IMUL`/`simd_shuffle` on Apple10 `M=1`** | Box-clipping `L5-R3` hits 2-bit overload (`-1.14 dB` vs `E8-2b`); raw modulo flat-torus wrapping collapses real weights **`-2.45..-2.54 dB`**; inline $Q_{2E_8}$ Voronoi shaping (`L5-V`/`LD14-V`) hits Apple10's `49.1` lane-cycle/8D `M=1` ALU wall (`50.7 GB/s` vs `126.9 GB/s` `L5-R4`); `CPTC` ([2611.22019](https://arxiv.org/abs/2611.22019)) saturates Apple10 cross-lane shuffle (`24–30.7 GB/s`) and `2×16b IMUL` (`58.6–69.6 GB/s`); and fused `BM=32` NAX tile-dequant lost (`0.775×`). | **Zero-IMUL Bit-Sliced `M=1` + Zero-`tg_x` `NAXTile` + Decoupled `M >= 16`:** Deploy promoted **`XOR-Trellis`** (`0.56` bit-ops/w, `115–120 GB/s`, decoupled BF16 → native GEMM gated to `avg_tok_per_exp >= 8` on MoE), zero-`tg_x` padded-`Ws` **`NAXTile`** (`1.44×–1.57×`), and zero-byte sign-bit companding (`E8-2b WC1_C`, `L5` `w3[15]`); keep radial-clamped `L5-V3.0` and 64D **`LD14-V`** strictly for `M_eff >= 32` MLP GEMM and batched-query `.vpack` ETL. |
| **Input-Only $H_{\mathrm{in}}$, Marginal `FastKron`, `FlipFlop` Block-OAS, `Energy-Ordered LDLQ`, `r=32` `SRR`, Learned Givens-Butterfly, & Live Bilateral Ruiz GDN** | Single-pass `LDLQ` + ridge `d=0.10–0.20` saturates $H_{\mathrm{in}}$; marginal `FastKron` ([2608.06291](https://arxiv.org/abs/2608.06291)) and **`FlipFlop` Block-OAS** ([2609.14706](https://arxiv.org/abs/2609.14706), Bonferroni `p=0.177`, `-18.7%` cliff, `10×` slower) fail over damped multi-domain `H_in`; `Energy-Ordered LDLQ` moves KL `-0.10%`; `r=32` `SRR` (`0/9`) and learned Givens-butterfly (`-0.01..+0.03 dB` vs free `FWHT`) fail; and live Bilateral Ruiz GDN ([2612.01267](https://arxiv.org/abs/2612.01267)) is redundant on $D_L$ and non-normal on $D_R$ (`73.5×` norm spike). | **Damped Multi-Domain `H_in` + Zero-FWHT Weighted CVP + `int8_ef4`:** Use multi-domain full-rank `H_in` (`N_cal >= K`) with ridge **`d = 0.10–0.20`** (`-17%..-35%` single-layer KL at `1.00×` speed) or **zero-FWHT diagonal-$H_{ii}$ weighted CVP + lattice-matched `ESG_d`** (`-44%..-68%` KL, `+2.5–10.9%` decode), `6.17s` scalar `KronQ` layer sensitivity (`Spearman 0.867`), `FP32` MoE routers, and production `int8_ef4` (L0 FP32) for live GDN state. |
| **Full-Model Quantized Self-Speculation (`3b/2b -> 4b`), Stateful Per-Token Dynamic-Bit Decoding, Correlated Intra-`<think>` Martingale Stopping, & Global / 4-Bit `Forget Faster` ($\kappa=2$)** | Draft-to-verify ratio $r \approx 0.80$ caps `3b->4b` speedup `< 1.25×` even at $\alpha=1.0$; `2b` PTQ acceptance collapses net gain; non-rep-tile nested $2L_5 \subset L_5$ pays $\ge 0.97\text{ dB}$; per-token dynamic switching contaminates GDN/KV state (`16.7%` flips); correlated intra-`<think>` martingale probes violate Ville's inequality (`0.33–0.80` Type-I error at $\alpha=0.05$); and global or 4-bit `Forget Faster` ($\kappa=2$, [2611.40077](https://arxiv.org/abs/2611.40077)) erases `63%` of long-memory GDN heads (`-24.5 dB` 4K SNR, `-57.81 pp` Cat-4 / `-13.33 pp` MATH-500). | **Sub-10% Cost Drafters & Uncorrupted-State Stopping:** Keep GDN decay untouched ($\kappa=1.0$); concentrate on `r ~ 0.03` native 1-layer `MTP`, `PLD+ff_q` (`1.74×–3.76×` lossless `B <= 4`), non-negative $r$-state HMM leaf heads (`NCM-Draft`), **`DEER+CALM`** boundary exits (`+50..+58 pp` MATH-500), and exact unbeatable majority / windowed ESC for $k \ge 8$ voting. |
| **Post-Hoc Low-Rank `PLE` Compression, PWM-GPD EVT / Lossy `MaxSim` Thinners / Per-Corpus PCA `.vpack v4`, `ColdLMHead` Norm Envelopes, & VQA Ablations on OCR** | Associative embedding tables are high-rank; PWM-GPD EVT trails `TMM+CC` (`1D`); convex-hull `MaxSim` prunes `0%`, lossy thinners drop `-0.89..-5.84 pp`, and Python `SiftMax` runs `150×–309×` slower than NEON INT8; per-corpus PCA `.vpack v4` hides `EmbeddingGemma-2`'s exact rank-512 bottleneck and blows `32 KiB` TG SRAM (`fs-8sy6`); Cauchy–Schwarz norm envelopes on `248K` `ColdLMHead` skip `0.0%` (`1C-wc`); and VQA image ablations invert on OCR (`fs-iopi`). | Keep associative tables **full-rank with `FP16` scales (`bits >= 6..8`)** and `ColdLMHead.wired_bytes == 0`; use **`TMM+CC`** ([2210.11934](https://arxiv.org/abs/2210.11934)) for hybrid fusion, `0 B` static canonical thin-QR **`Q_512`** (`emb2_q512_qr_v1` + fail-closed `vectorSpace` ABI guard, `fs-8sy6`) for rank-deficient encoders, register-resident **`1bQ`/`l5_r4` `MaxSim`**, and **`min_window_margin` + cross-engine disagreement** for OCR. |

---

## Part 4: Post-Kill Forensic Flip Checklist (Bridge to `/steal`)

Before archiving any Stage-0 or Stage-1 `KILL`, answer three mandatory questions:

1. **Secondary Hardware Receipt Check:** If a kernel is already built for a math-killed method (e.g., `Philox`), run one quick paired micro-benchmark anyway — it may measure a reusable silicon invariant (such as exact free register-ALU budget hidden behind DRAM latency).
2. **Silicon Compute-to-BW Ratio Flip Check:** Classify the kill by bottleneck:
   - *Pure math / quality kill* → stays dead on every chip.
   - *ALU or SRAM-LUT bound kill* → gets **worse** on higher-BW chips (e.g., Base → Pro/Max/Ultra where DRAM scales faster than ALU/byte).
   - *Pure DRAM-byte skipper* → scales **up** linearly with wider memory buses.
   - *Compute-saving / extra-traffic algorithm (e.g., Strassen–Winograd `DropKS` [2612.03052](https://arxiv.org/abs/2612.03052))* → loses on compute-heavy datacenter GPUs (H100), **flips to a win** on balanced-ratio unified-memory silicon (Apple M1–M4) at $\ge 2048 \times 2048$.
3. **Cross-Domain & Slice Constraint Flip Check:** Name the exact killer constraint and scan sibling workloads where it disappears:
   - *Per-expert LUT thrash (`256E` MoE)* → vanishes in **retrieval** (`1` query LUT over `250K` docs).
   - *Macro open-ended token flips (prose synonyms)* → vanishes under **grammar-constrained JSON** (`0.0%` flips).
   - *Single-shader register spill (`hi2 + lo2 + up`)* → vanishes when **decoupled into 3 bandwidth-optimal passes**.
   - *Custom tile built for exotic codec (`E8` NAX `BK=64`)* → steals back onto **standard affine `3/4-bit` models**.
   - *`B = 1` QMV vs. `B = 16..32` shared-prefix GEMM regime flip:* At `B >= 16`, every decode step becomes a batched GEMM where dequant ALU amortizes $1/B$ and KV/GDN state overtakes weights (flipping zero-`tg_x` NAX tiles, `4b` `L5-R5`, batched `Hist11Exact`, Hydragen shared-prefix KV, and `ReplaySSM` rings to P0) — while `B = 1` weight-skipping collapses via union sparsity ($1-(1-s)^B \to 82\%\text{–}97\%$) and sub-3b cap-hits explode via batch-max stragglers ($1-(1-p)^B \to 44\%\text{–}69\%$).

---

## Part 5: Post-Win Novelty Gate & Subagent Literature Harvest

After any `PROMOTE` receipt (or unexpected empirical discovery), run a fast
**anti-hype novelty filter** before either shipping quietly or opening a
publication track.

### 1. The "Would Anyone Else Care?" Self-Filter (Run Before Spawning a Subagent)

| Routine Engineering — Ship Quietly (Skip Literature Audit) | Potentially Original — Spawn Subagent Audit |
| --- | --- |
| Tuning tile sizes, loop unrolls, threadgroup counts, or batch thresholds for one chip/SDK. | A **new mathematical bound, theorem, proof technique, or exact failure law** (e.g., `3 dB/bit` MoE router flips, $E_8$/$\Lambda_{24}$ local optimality). |
| Removing obvious glue overhead (Python copies, host syncs, padding waste, missing cache reuse). | A **structurally new mechanism** that breaks a real accuracy, recall, or scaling cliff missed by current SOTA (e.g., multiplicative-cone deflation beyond additive centering). |
| Porting a known published method faithfully to Metal/MLX/ANE with expected speedups. | A **counter-intuitive empirical falsification** of widely accepted field assumptions on real frontier checkpoints (e.g., kurtosis/U-shape failing, BF16 tie-cliff flip saturation, H100 dead end flipping into a UMA win). |
| Minor constant-factor cleanups (`1.03×–1.10×`) with no transfer beyond one repo. | A **clean cross-domain synthesis** yielding step-function accuracy or Pareto gains transferable across model families or hardware tiers. |

### 2. Subagent Deep-Review Protocol (`literature-search-arxiv` + `literature-search-openalex`)

When a win clears the filter above, invoke a dedicated subagent (`invoke_subagent`)
with **both** `literature-search-arxiv` and `literature-search-openalex` and
require four concrete outputs:

1. **Exhaustive Dual-Index Search + Full-Text PDF Verification:** Query multiple
   synonyms, mathematical formulations, and adversarial keywords across arXiv
   and OpenAlex (respecting API rate limits). **Never stop at abstracts** for
   the top 3–5 closest matches — download and read the exact theorem statements,
   equations, and ablations in the PDFs (catching exact formula overlaps like
   Sason–Verdú Theorem 9 vs `c_H(ω)` before any draft is written).
2. **Blunt Verdict — `PROPOSAL` or `DENIAL`:**
   - **`PROPOSAL`:** Explicitly partitions *100% unscooped claims* vs *overlapping
     sub-claims requiring citation/reframing*, names target venue, lists the
     closest prior art to beat in a contrast table, and specifies the minimal
     missing experiments/receipts needed to make it referee-proof.
   - **`DENIAL`:** Plainly states why it is already known, too incremental, or
     pure systems tuning — *"ship the engineering win, log the prior art, do not
     write a paper."*
3. **Opportunity Harvest (Zero Wasted Expeditions):** Regardless of `PROPOSAL`
   or `DENIAL`, extract **two actionable lists** from the papers read:
   - **New Things to Try / Implement / Build On:** Concrete mechanisms worth
     prototyping across *both accuracy and performance* (explicitly filtered
     against our Dead-Ends Registry).
   - **Mistakes, Traps & Failure Modes to Learn From:** Newly documented bugs,
     precision pitfalls (e.g., BF16 backward hook errors, blind post-RoPE KV
     rotation regressions, sub-$kL$ LRU cliffs), or falsified assumptions to fold
     directly back into `/frontier-ml-architect`, dead-ends registries, and
     follow-up experiment tickets.
4. **Verified Source Ledger:** Return exact verified arXiv/OpenAlex URLs and
   remind the caller of API terms and individual paper licenses.
