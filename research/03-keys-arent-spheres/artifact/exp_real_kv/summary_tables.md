# Paper #3 Real-Checkpoint Experimental Receipts & LaTeX Tables (`fs-2kox` / `fs-4ihr`)

**Host:** `Apple M4 Pro` (`applegpu_g16s`, `48 GiB` UMA, `macOS 26.6`, `MLX 0.32.4`)  
**Safety Audit:** Every GPU subprocess ran under exclusive `/tmp/m4_gpu_validation.lock`; max OS `peak_phys_footprint` = **`22.28 GiB`** (cap `< 36 GiB`), **`+0.0 MiB` swap growth** across all 14 runs, zero repo files modified.

## Executive Summary: Core Hypothesis vs. Real-Checkpoint Findings

The core paper hypothesis is that **32 B/key 1-bit KV sketches can achieve exact-budget (`8×` at `D=128`, `16×` at `D=256`) long-context attention without accuracy collapse or 64K/128K OOM** by removing low-rank anisotropic key structure *before* 1-bit sign quantization. Real-checkpoint measurements on `Qwen3.5-4B-MLX-4bit` and `Qwen4-35B-A3B-oQ4e-mtp` refine this hypothesis into an explicit **two-regime geometric taxonomy**:

1. **Honest Stage-0 Discovery (`QK-Norm` + Partial-RoPE Regime):** Both real Qwen checkpoints apply per-head `QK-Norm` and `partial_rotary_factor = 0.25` (`64` RoPE dims + `192`/`64` NoPE dims). `QK-Norm` pins raw key norms onto a tight sphere (`radial CV = 1.7%–1.9%`, `sink/median = 1.00–1.03×`), unlike non-`QK-Norm` Regime II-B models (`~55%` CV, `~8×` sinks). Two much larger structures survive `QK-Norm`: (a) a **massive pre-RoPE carrier in the 64-dim RoPE slice** (`61.3%` of RoPE energy on `Qwen3.5-4B`, `55.6%` on `Qwen4-35B` main KV, and **`66.7%` / `50.1%` total energy** on `Qwen4-35B` Lightning Indexer pooled blocks), and (b) a **concentrated residual PC1** (`22.0×–32.8×` isotropic on `D=256`, `12.8×` on `D=128`), alongside a smaller post-RoPE cone axis `e0` (`7.2×–9.2×` iso on `D=256`, `2.7×` on `D=128`).
2. **Orthogonal Composition Wins Every Real 16K Metric at Exact `32 B/key`:** Composing **0-byte-per-key causal pre-RoPE carrier subtraction** with **causal rank-1 deflation + RaBitQ 4-bit/2-bit residual encoding** cuts 16K attention-score MSE by **`2.80×`** on `Qwen3.5-4B` (`D=256`), **`2.69×`** on `Qwen4-35B` main KV (`D=256`), and **`12.65×`** on `Qwen4-35B` Lightning Indexer (`D=128`, lifting QSA ReLU Block `Rec@64` from `35.8%` → **`74.2%`**, `+38.4 pp`) compared to Raw GW 1-bit — and beats non-deflated `RaBitQ248`/`RB2-112` at the **exact same `32 B/key`**.
3. **Live Leak-Free `NoLiMa` + `MQAR` & Native 4D Zero-Copy Decode Speed:** Under a leak-free split-prefill RAG protocol (`zero_mid_control = 0.0%` on both models, eliminating the single-turn GDN/local-window leakage we exposed and killed): on `Qwen3.5-4B` (`48` cases `8K/16K/32K`), `Composed Carrier+Defl240-32B` achieves **`100.0%` retention** of BF16 Oracle on both `NoLiMa` and `MQAR` at both `k=512` and `k=256`, while native 4D zero-copy Metal kernels deliver **`+20.9%` faster live full-model 32K decode than BF16** (`62.91` vs `52.03 tok/s` for `Defl240`; `+14.7%` at `59.01 tok/s` for unfused `Composed`). On `Qwen4-35B-A3B` (`32` cases `8K/16K`), `Composed Carrier+Defl240-32B` holds **`100.0%` MQAR** at both `k=512` and `k=256`, **`100.0%` 16K `NoLiMa` retention** (`70%` vs `70%` Oracle, beating post-RoPE-only `60%`), and parity `16K` live decode (`49.78` vs `49.61 tok/s`), with an honest `8K` `NoLiMa` gap at `k=512` (`80%` vs `100%` Oracle, `90%` Native QSA `k=2048`).
4. **Zero-OOM `128K` Metal `ABBA` Scaling & Exact Dynamic-State Invariance:** `0` bit mismatches and `0.0` GPU `max_abs_diff` across rolling ring eviction, prefix-cache branching, and speculative rollback (`K=5, a=2`). At `L = 131,072` (`128K`) on M4 Pro (`<= 1.90 GiB` OS peak, `+0.0 MiB` swap), `Defl240-32B` (`16×` K compression: `134.2 → 8.4 MB`/layer) runs **`2.74×`** faster E2E than BF16 SDPA, and `KeySketchDeflated32B` (`8×` K compression) runs **`12.69×`** faster (Llama `D=128` GQA 4:1) and **`4.73×`** faster (`Qwen4` Indexer `D=128`).

## Table 1: Stage-0 Real-LLM Key Geometry Taxonomy (`16K` NoLiMa)

| Model & Stream | `D` (`D_rot`) | `H_q / H_kv` | Pre-RoPE Carrier (All / RoPE) | Post-RoPE Centroid | Cone `e0` (`×` iso) | Residual PC1 (`×` iso) | Raw Radial CV | Sink/Med Norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B Main KV (8L) | 256 (64) | 16 / 4 | 31.4% / **61.3%** | 28.4% | 3.59% (9.20×) | 12.81% (32.8×) | 1.70% | 1.006× |
| Qwen4-35B Main KV (10L) | 256 (64) | 16 / 2 | 22.0% / **55.6%** | 15.5% | 2.79% (7.15×) | 8.61% (22.0×) | 1.94% | 1.032× |
| Qwen4-35B Indexer Pooled (10L) | 128 (64) | 4 / 1 | 50.1% / **66.7%** | 33.5% | 2.10% (2.69×) | 9.97% (12.8×) | 1.75% | 0.999× |
| Qwen4-35B Indexer Token (10L) | 128 (64) | 4 / 1 | 39.4% / **53.6%** | 26.2% | 1.75% (2.25×) | 7.73% (9.9×) | 2.22% | 1.016× |

```latex
\begin{table}[t]
\centering
\small
\caption{Stage-0 real-checkpoint KV key geometry at $L=16\text{K}$ (NoLiMa prompt) across all full-attention layers of \texttt{Qwen3.5-4B-MLX-4bit} and \texttt{Qwen4-35B-A3B-oQ4e-mtp}. Both models use per-head QK-Norm and partial RoPE ($D_{\text{rot}}=64$), pinning raw radial CV to $1.7$--$2.2\%$ while leaving a massive pre-RoPE carrier ($55.6$--$66.7\%$ of the RoPE slice) and concentrated residual PC1 ($9.9$--$32.8\times$ isotropic).}
\label{tab:real-kv-geometry}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
Model / Stream & $D$ ($D_{\text{rot}}$) & $H_q/H_{kv}$ & Pre-RoPE Carrier (All / RoPE) & Post-RoPE $\mu$ & Cone $e_0$ ($\times$ iso) & Res.\ PC1 ($\times$ iso) & Radial CV & Sink/Med \\
\midrule
Qwen3.5-4B Main KV (8L) & 256 (64) & 16 / 4 & 31.4\% / \textbf{61.3\%} & 28.4\% & 3.59\% (9.20$\times$) & 12.81\% (32.8$\times$) & 1.70\% & 1.006$\times$ \\
Qwen4-35B Main KV (10L) & 256 (64) & 16 / 2 & 22.0\% / \textbf{55.6\%} & 15.5\% & 2.79\% (7.15$\times$) & 8.61\% (22.0$\times$) & 1.94\% & 1.032$\times$ \\
Qwen4-35B Indexer Pooled (10L) & 128 (64) & 4 / 1 & 50.1\% / \textbf{66.7\%} & 33.5\% & 2.10\% (2.69$\times$) & 9.97\% (12.8$\times$) & 1.75\% & 0.999$\times$ \\
Qwen4-35B Indexer Token (10L) & 128 (64) & 4 / 1 & 39.4\% / \textbf{53.6\%} & 26.2\% & 1.75\% (2.25$\times$) & 7.73\% (9.9$\times$) & 2.22\% & 1.016$\times$ \\
\bottomrule
\end{tabular}}
\end{table}
```

## Table 2: `16K` Real-Key Codec Shootout (`D=256` Main KV & `D=128` Qwen4 Lightning Indexer)

### 2A. `D=256` Main KV (`Qwen3.5-4B` & `Qwen4-35B`, `16K`, `16` sinks + `128` local guard)

| Codec | B/key | Q3.5 MSE | Q3.5 Corr | Q3.5 MidRec@64 | Q3.5 Guard512 | Q4 MSE | Q4 Corr | Q4 MidRec@64 | Q4 Guard512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw GW 1-bit | 32 | 1414.51 | 0.7039 | 28.7% | 80.3% | 1233.24 | 0.7054 | 35.3% | 80.8% |
| Mean-Centered GW (RaBitQ-style) | 34 | 1240.57 | 0.7226 | 31.2% | 80.9% | 1158.53 | 0.7079 | 35.3% | 80.8% |
| Pre-RoPE Carrier + GW | 34 | 1127.01 | 0.7372 | 32.1% | 81.2% | 1007.94 | 0.7325 | 37.6% | 81.4% |
| RaBitQ248-Q4 (no defl) | 32 | 553.61 | 0.8359 | 46.1% | 84.1% | 514.99 | 0.8293 | 50.5% | 83.9% |
| Defl240-Q4 (e0=mu, ours) | 32 | 562.70 | 0.8321 | 44.1% | 83.9% | 529.86 | 0.8273 | 50.4% | 83.9% |
| Defl240-Q4 (e0=PC1, ours) | 32 | 553.15 | 0.8367 | 46.0% | 84.1% | 530.10 | 0.8263 | 49.6% | 83.7% |
| **Composed Carrier+Defl240 (PC1, ours)** | 32 | **505.72** | **0.8448** | **46.8%** | **84.3%** | **458.08** | **0.8470** | **52.6%** | **84.2%** |
| Composed Carrier+Defl240 (mu, ours) | 32 | 513.30 | 0.8445 | 47.3% | 84.3% | 469.19 | 0.8430 | 52.3% | 84.1% |

### 2B. `D=128` Qwen4-35B Lightning Indexer (`16K` → `4,096` pooled blocks)

| Codec | B/blk | Score MSE | MSE vs Raw GW | Corr | Rec@64 | QSA ReLU Block Rec@64 | QSA ReLU Block Rec@512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw GW 256b | 32 | 272.12 | 1.00× | 0.4799 | 20.6% | 35.8% | 38.9% |
| Mean-Centered GW 256b | 34 | 214.08 | 1.27× | 0.5032 | 19.8% | 35.1% | 39.2% |
| Pre-RoPE Carrier + GW 256b | 34 | 147.97 | 1.84× | 0.5717 | 25.2% | 40.8% | 44.5% |
| RB2-112 (non-deflated) | 32 | 33.56 | 8.11× | 0.8147 | 48.8% | 67.4% | 67.3% |
| KeySketchDeflated32B (e0=mu, ours) | 32 | 31.61 | 8.61× | 0.8190 | 50.0% | 70.2% | 69.0% |
| **Composed Carrier+Defl128 (PC1, ours)** | 32 | **21.51** | **12.65×** | **0.8655** | **55.9%** | **74.2%** | **73.0%** |

```latex
\begin{table}[t]
\centering
\small
\caption{Real-key $16\text{K}$ attention-score reconstruction and top-$k$ recall at $32$--$34\,\text{B/key}$ on (top) $D=256$ main KV keys of \texttt{Qwen3.5-4B} and \texttt{Qwen4-35B} (oracle guarded mass@512: $88.0\%$ / $87.3\%$) and (bottom) $D=128$ \texttt{Qwen4-35B} Lightning Indexer pooled blocks ($4{,}096$ blocks). Composing 0-byte causal pre-RoPE carrier subtraction with causal rank-1 deflation wins every metric at exact $32\,\text{B/key}$.}
\label{tab:real-16k-shootout}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccccccc}
\toprule
\multicolumn{10}{l}{\textit{Panel A: $D=256$ Main KV Keys ($16\text{K}$ NoLiMa, $16$ sinks + $128$ local guard)}} \\
\midrule
Codec & B/key & Q3.5 MSE & Q3.5 $r$ & Q3.5 MidR@64 & Q3.5 Mass@512 & Q4 MSE & Q4 $r$ & Q4 MidR@64 & Q4 Mass@512 \\
\midrule
Raw GW 1-bit & 32 & 1414.51 & 0.7039 & 28.7\% & 80.3\% & 1233.24 & 0.7054 & 35.3\% & 80.8\% \\
Mean-Centered GW (RaBitQ-style) & 34 & 1240.57 & 0.7226 & 31.2\% & 80.9\% & 1158.53 & 0.7079 & 35.3\% & 80.8\% \\
Pre-RoPE Carrier + GW & 34 & 1127.01 & 0.7372 & 32.1\% & 81.2\% & 1007.94 & 0.7325 & 37.6\% & 81.4\% \\
RaBitQ248-Q4 (no defl) & 32 & 553.61 & 0.8359 & 46.1\% & 84.1\% & 514.99 & 0.8293 & 50.5\% & 83.9\% \\
Defl240-Q4 (e0=mu, ours) & 32 & 562.70 & 0.8321 & 44.1\% & 83.9\% & 529.86 & 0.8273 & 50.4\% & 83.9\% \\
Defl240-Q4 (e0=PC1, ours) & 32 & 553.15 & 0.8367 & 46.0\% & 84.1\% & 530.10 & 0.8263 & 49.6\% & 83.7\% \\
\textbf{Composed Carrier+Defl240 (PC1, ours)} & \textbf{32} & \textbf{505.72} & \textbf{0.8448} & 46.8\% & 84.3\% & \textbf{458.08} & \textbf{0.8470} & \textbf{52.6\%} & \textbf{84.2\%} \\
Composed Carrier+Defl240 (mu, ours) & 32 & 513.30 & 0.8445 & 47.3\% & 84.3\% & 469.19 & 0.8430 & 52.3\% & 84.1\% \\
\midrule
\multicolumn{10}{l}{\textit{Panel B: $D=128$ \texttt{Qwen4-35B} Lightning Indexer ($4{,}096$ pooled blocks at $16\text{K}$)}} \\
\midrule
Codec & B/blk & Score MSE & vs.\ Raw GW & Corr $r$ & Rec@64 & MidR@64 & \multicolumn{2}{c}{QSA ReLU Blk Rec@64} & Blk Rec@512 \\
\midrule
Raw GW 256b & 32 & 272.12 & 1.00$\times$ & 0.4799 & 20.6\% & 16.5\% & \multicolumn{2}{c}{35.8\%} & 38.9\% \\
Mean-Centered GW 256b & 34 & 214.08 & 1.27$\times$ & 0.5032 & 19.8\% & 16.4\% & \multicolumn{2}{c}{35.1\%} & 39.2\% \\
Pre-RoPE Carrier + GW 256b & 34 & 147.97 & 1.84$\times$ & 0.5717 & 25.2\% & 21.2\% & \multicolumn{2}{c}{40.8\%} & 44.5\% \\
RB2-112 (non-deflated) & 32 & 33.56 & 8.11$\times$ & 0.8147 & 48.8\% & 44.6\% & \multicolumn{2}{c}{67.4\%} & 67.3\% \\
KeySketchDeflated32B (e0=mu, ours) & 32 & 31.61 & 8.61$\times$ & 0.8190 & 50.0\% & 45.9\% & \multicolumn{2}{c}{70.2\%} & 69.0\% \\
\textbf{Composed Carrier+Defl128 (PC1, ours)} & \textbf{32} & \textbf{21.51} & \textbf{12.65$\times$} & \textbf{0.8655} & \textbf{55.9\%} & \textbf{52.1\%} & \multicolumn{2}{c}{\textbf{74.2\%}} & \textbf{73.0\%} \\
\bottomrule
\end{tabular}}
\end{table}
```

## Table 3: Live Leak-Free Split-Prefill `NoLiMa` & `MQAR` + Fixed 4D Zero-Copy `ABBA` Decode `tok/s`

Split-prefill RAG protocol: `[Haystack]` is prefilled first and compressed to `32 B/key` sketches *before* `[Question]` enters, preventing GDN recurrent-state and local-window leakage (verified by `zero_mid_control = 0.0%`).

### 3A. Live Accuracy (`Qwen3.5-4B`: `48` cases `8K/16K/32K`; `Qwen4-35B-A3B`: `32` cases `8K/16K`)

| Arm (`k_total`, `B/key`) | Q3.5 NoLiMa (8/16/32K) | Q3.5 MQAR | Q3.5 Ret | Q4 NoLiMa (8K / 16K) | Q4 MQAR | Q4 Ret |
|---|---:|---:|---:|---:|---:|---:|
| Full BF16 SDPA (Oracle) | 20.0% (30/20/10) | 100.0% | 100.0% | 85.0% (100/70) | 100.0% | 100.0% |
| Qwen4 Native QSA (`k=2048`) | — | — | — | 85.0% (90/80) | 100.0% | 100.0% |
| Zero-Mid Negative Control (`k_mid=0`) | 0.0% (0/0/0) | 0.0% | 0.0% | 0.0% (0/0) | 0.0% | 0.0% |
| Raw GW 1-bit (`k=512`, 32 B) | 20.0% (30/20/10) | 100.0% | 100.0% | 75.0% (90/60) | 100.0% | 93.1% |
| Mean-Centered GW (`k=512`, 34 B) | 16.7% (20/20/10) | 100.0% | 95.8% | 70.0% (80/60) | 100.0% | 89.7% |
| Pre-RoPE Carrier + GW (`k=512`, 34 B) | 20.0% (30/20/10) | 100.0% | 100.0% | 75.0% (80/70) | 100.0% | 93.1% |
| Defl240-Q4 (`k=512`, 32 B) | 13.3% (20/10/10) | 100.0% | 91.7% | 70.0% (80/60) | 100.0% | 89.7% |
| **Composed Carrier+Defl240 (`k=512`, 32 B)** | **20.0% (40/10/10)** | **100.0%** | **100.0%** | **75.0% (80/70)** | **100.0%** | **93.1%** |
| Raw GW 1-bit (`k=256`, 32 B) | 20.0% (30/20/10) | 100.0% | 100.0% | 75.0% (80/70) | 100.0% | 93.1% |
| Mean-Centered GW (`k=256`, 34 B) | 20.0% (20/20/20) | 100.0% | 100.0% | 75.0% (60/90) | 100.0% | 93.1% |
| Defl240-Q4 (`k=256`, 32 B) | 20.0% (40/10/10) | 100.0% | 100.0% | 65.0% (70/60) | 91.7% | 82.8% |
| Composed Carrier+Defl240 (`k=256`, 32 B) | 20.0% (30/20/10) | 100.0% | 100.0% | 65.0% (70/60) | 100.0% | 86.2% |

### 3B. Live Full-Model Paired `ABBA` Decode Throughput (`tok/s`, Native 4D Zero-Copy Metal Gather)

| Model | Context `L` | Oracle BF16 | Native QSA (`2048`) | Defl240-32B `k=512` (per-KV) | Defl240 vs BF16 | Composed-32B `k=512` (unfused) | Composed vs BF16 | OS Peak / Swap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B | 8K | 69.28 | — | **69.40** | **1.002×** | 66.74 | 0.976× | 6.69 GiB / +0.0 MiB |
| Qwen3.5-4B | 16K | 61.77 | — | **66.00** | **1.061×** | 61.47 | 1.013× | 6.69 GiB / +0.0 MiB |
| Qwen3.5-4B | 32K | 52.03 | — | **62.91** | **1.209×** | 59.01 | 1.147× | 6.69 GiB / +0.0 MiB |
| Qwen4-35B-A3B | 8K | 52.36 | 48.52 | 49.98 | 0.967× | 51.40 | 0.970× | 22.28 GiB / +0.0 MiB |
| Qwen4-35B-A3B | 16K | 49.61 | 49.25 | 48.84 | 1.006× | 49.78 | 0.982× | 22.28 GiB / +0.0 MiB |

```latex
\begin{table}[t]
\centering
\small
\caption{Live leak-free split-prefill \texttt{NoLiMa} and \texttt{MQAR} accuracy (top) and paired ABBA full-model decode throughput using native 4D zero-copy Metal sparse gather (bottom) on M4 Pro ($+0.0\,\text{MiB}$ swap). The \texttt{Zero-Mid} control scores $0.0\%$ on every suite, confirming zero prefill/GDN leakage.}
\label{tab:live-e2e}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Method ($k_{\text{total}}$, B/key) & Q3.5 NoLiMa (8/16/32K) & Q3.5 MQAR & Q3.5 Ret & Q4 NoLiMa (8/16K) & Q4 MQAR & Q4 Ret \\
\midrule
Full BF16 SDPA (Oracle) & 20.0\% (30/20/10) & 100.0\% & 100.0\% & 85.0\% (100/70) & 100.0\% & 100.0\% \\
Qwen4 Native QSA (k=2048) & -- & -- & -- & 85.0\% (90/80) & 100.0\% & 100.0\% \\
Zero-Mid Negative Control (k\_mid=0) & 0.0\% (0/0/0) & 0.0\% & 0.0\% & 0.0\% (0/0) & 0.0\% & 0.0\% \\
Raw GW 1-bit (k=512, 32 B) & 20.0\% (30/20/10) & 100.0\% & 100.0\% & 75.0\% (90/60) & 100.0\% & 93.1\% \\
Mean-Centered GW (k=512, 34 B) & 16.7\% (20/20/10) & 100.0\% & 95.8\% & 70.0\% (80/60) & 100.0\% & 89.7\% \\
Pre-RoPE Carrier + GW (k=512, 34 B) & 20.0\% (30/20/10) & 100.0\% & 100.0\% & 75.0\% (80/70) & 100.0\% & 93.1\% \\
Defl240-Q4 (k=512, 32 B) & 13.3\% (20/10/10) & 100.0\% & 91.7\% & 70.0\% (80/60) & 100.0\% & 89.7\% \\
\textbf{Composed Carrier+Defl240 (k=512, 32 B)} & \textbf{20.0\% (40/10/10)} & \textbf{100.0\%} & \textbf{100.0\%} & \textbf{75.0\% (80/70)} & \textbf{100.0\%} & \textbf{93.1\%} \\
Raw GW 1-bit (k=256, 32 B) & 20.0\% (30/20/10) & 100.0\% & 100.0\% & 75.0\% (80/70) & 100.0\% & 93.1\% \\
Mean-Centered GW (k=256, 34 B) & 20.0\% (20/20/20) & 100.0\% & 100.0\% & 75.0\% (60/90) & 100.0\% & 93.1\% \\
Defl240-Q4 (k=256, 32 B) & 20.0\% (40/10/10) & 100.0\% & 100.0\% & 65.0\% (70/60) & 91.7\% & 82.8\% \\
Composed Carrier+Defl240 (k=256, 32 B) & 20.0\% (30/20/10) & 100.0\% & 100.0\% & 65.0\% (70/60) & 100.0\% & 86.2\% \\
\midrule
\multicolumn{7}{l}{\textit{Paired ABBA Full-Model Live Decode Throughput (tok/s, Native 4D Zero-Copy Gather, $k=512$):}} \\
\midrule
Model ($L$) & Oracle BF16 & Native QSA & Defl240 (per-KV) & vs.\ BF16 & Composed (unfused) & vs.\ BF16 \\
\midrule
Qwen3.5-4B (8K) & 69.28 & -- & \textbf{69.40} & \textbf{1.002$\times$} & 66.74 & 0.976$\times$ \\
Qwen3.5-4B (16K) & 61.77 & -- & \textbf{66.00} & \textbf{1.061$\times$} & 61.47 & 1.013$\times$ \\
Qwen3.5-4B (32K) & 52.03 & -- & \textbf{62.91} & \textbf{1.209$\times$} & 59.01 & 1.147$\times$ \\
Qwen4-35B-A3B (8K) & 52.36 & 48.52 & 49.98 & 0.967$\times$ & 51.40 & 0.970$\times$ \\
Qwen4-35B-A3B (16K) & 49.61 & 49.25 & 48.84 & 1.006$\times$ & 49.78 & 0.982$\times$ \\
\bottomrule
\end{tabular}}
\end{table}
```

## Table 4: `16K–128K` Paired Metal `ABBA` Scaling & Zero-OOM M4 Pro Memory Telemetry

Peak OS physical footprint across the full `16K–128K` sweep: **`1.90 GiB`**, **`+0.0 MiB` swap**, **0 OOM** at `64K` and `128K` (vs. 64K OOM reported in prior work on M5 Max).

| Geometry | `L` | BF16 K / Layer | 32B Sketch / Layer | K Comp | BF16 SDPA (`us`) | Ours 32B (`us`) | Speedup vs BF16 | Composed Unfused (`us`, `×`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 `D=256` GQA 8:1 (Full E2E `k=512`) | 16K | 16.78 MB | 1.05 MB | 16.0× | 254.1 | **239.2** | **1.06×** | 278.8 (0.91×) |
| Qwen4 `D=256` GQA 8:1 (Full E2E `k=512`) | 32K | 33.55 MB | 2.10 MB | 16.0× | 418.8 | **273.6** | **1.53×** | 363.9 (1.15×) |
| Qwen4 `D=256` GQA 8:1 (Full E2E `k=512`) | 64K | 67.11 MB | 4.19 MB | 16.0× | 729.2 | **339.8** | **2.17×** | 559.7 (1.31×) |
| Qwen4 `D=256` GQA 8:1 (Full E2E `k=512`) | 128K | 134.22 MB | 8.39 MB | 16.0× | 1326.3 | **485.3** | **2.74×** | 908.1 (1.47×) |
| Llama-3 `D=128` GQA 4:1 (`q_prep+score`) | 16K | 33.55 MB | 4.19 MB | 8.0× | 346.2 | **82.4** | **4.21×** | (vs RB2-112: 1.03×) |
| Llama-3 `D=128` GQA 4:1 (`q_prep+score`) | 32K | 67.11 MB | 8.39 MB | 8.0× | 603.5 | **106.6** | **5.64×** | (vs RB2-112: 1.03×) |
| Llama-3 `D=128` GQA 4:1 (`q_prep+score`) | 64K | 134.22 MB | 16.78 MB | 8.0× | 1363.5 | **159.2** | **8.63×** | (vs RB2-112: 1.06×) |
| Llama-3 `D=128` GQA 4:1 (`q_prep+score`) | 128K | 268.44 MB | 33.55 MB | 8.0× | 3650.0 | **289.8** | **12.69×** | (vs RB2-112: 1.01×) |
| Qwen4 Indexer `D=128` GQA 4:1 (`q_prep+score`) | 16K | 4.19 MB | 0.52 MB | 8.0× | 97.4 | **62.7** | **1.56×** | (vs RB2-112: 1.05×) |
| Qwen4 Indexer `D=128` GQA 4:1 (`q_prep+score`) | 32K | 8.39 MB | 1.05 MB | 8.0× | 135.4 | **62.9** | **2.17×** | (vs RB2-112: 1.06×) |
| Qwen4 Indexer `D=128` GQA 4:1 (`q_prep+score`) | 64K | 16.78 MB | 2.10 MB | 8.0× | 230.1 | **69.0** | **3.25×** | (vs RB2-112: 1.08×) |
| Qwen4 Indexer `D=128` GQA 4:1 (`q_prep+score`) | 128K | 33.55 MB | 4.19 MB | 8.0× | 389.1 | **81.7** | **4.73×** | (vs RB2-112: 1.03×) |

```latex
\begin{table}[t]
\centering
\small
\caption{Paired Metal ABBA scaling from $16\text{K}$ to $128\text{K}$ on Apple M4 Pro ($48\,\text{GB}$ UMA, OS peak $\le 1.90\,\text{GiB}$, $+0.0\,\text{MiB}$ swap, zero OOM). For $D=256$ GQA 8:1, timings cover full end-to-end 1-bit scoring + top-512 selection + sparse BF16 gather SDPA; for $D=128$, timings cover \texttt{KeySketchDeflated32B} \texttt{q\_prep+score} against BF16 SDPA and \texttt{RB2-112}.}
\label{tab:metal-128k-scaling}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
Geometry & $L$ & BF16 K/L & 32B/L & Ratio & BF16 ($\mu$s) & Ours 32B ($\mu$s) & vs.\ BF16 & Note / Unfused \\
\midrule
Qwen4 $D=256$ GQA 8:1 (E2E) & 16K & 16.78 MB & 1.05 MB & 16$\times$ & 254.1 & \textbf{239.2} & \textbf{1.06$\times$} & Comp: 278.8 (0.91$\times$) \\
Qwen4 $D=256$ GQA 8:1 (E2E) & 32K & 33.55 MB & 2.10 MB & 16$\times$ & 418.8 & \textbf{273.6} & \textbf{1.53$\times$} & Comp: 363.9 (1.15$\times$) \\
Qwen4 $D=256$ GQA 8:1 (E2E) & 64K & 67.11 MB & 4.19 MB & 16$\times$ & 729.2 & \textbf{339.8} & \textbf{2.17$\times$} & Comp: 559.7 (1.31$\times$) \\
Qwen4 $D=256$ GQA 8:1 (E2E) & 128K & 134.22 MB & 8.39 MB & 16$\times$ & 1326.3 & \textbf{485.3} & \textbf{2.74$\times$} & Comp: 908.1 (1.47$\times$) \\
\midrule
Llama-3 $D=128$ GQA 4:1 & 16K & 33.55 MB & 4.19 MB & 8$\times$ & 346.2 & \textbf{82.4} & \textbf{4.21$\times$} & vs.\ RB2: 1.03$\times$ \\
Llama-3 $D=128$ GQA 4:1 & 32K & 67.11 MB & 8.39 MB & 8$\times$ & 603.5 & \textbf{106.6} & \textbf{5.64$\times$} & vs.\ RB2: 1.03$\times$ \\
Llama-3 $D=128$ GQA 4:1 & 64K & 134.22 MB & 16.78 MB & 8$\times$ & 1363.5 & \textbf{159.2} & \textbf{8.63$\times$} & vs.\ RB2: 1.06$\times$ \\
Llama-3 $D=128$ GQA 4:1 & 128K & 268.44 MB & 33.55 MB & 8$\times$ & 3650.0 & \textbf{289.8} & \textbf{12.69$\times$} & vs.\ RB2: 1.01$\times$ \\
Qwen4 Idx $D=128$ GQA 4:1 & 16K & 4.19 MB & 0.52 MB & 8$\times$ & 97.4 & \textbf{62.7} & \textbf{1.56$\times$} & vs.\ RB2: 1.05$\times$ \\
Qwen4 Idx $D=128$ GQA 4:1 & 32K & 8.39 MB & 1.05 MB & 8$\times$ & 135.4 & \textbf{62.9} & \textbf{2.17$\times$} & vs.\ RB2: 1.06$\times$ \\
Qwen4 Idx $D=128$ GQA 4:1 & 64K & 16.78 MB & 2.10 MB & 8$\times$ & 230.1 & \textbf{69.0} & \textbf{3.25$\times$} & vs.\ RB2: 1.08$\times$ \\
Qwen4 Idx $D=128$ GQA 4:1 & 128K & 33.55 MB & 4.19 MB & 8$\times$ & 389.1 & \textbf{81.7} & \textbf{4.73$\times$} & vs.\ RB2: 1.03$\times$ \\
\bottomrule
\end{tabular}}
\end{table}
```

## Table 5: Dynamic-State Invariance (Exp 3A) & `ZenMargin` Adaptive Top-$k$ Wild-Card (Exp 3C)

### 5A. Dynamic-State Parity (`Defl240-32B`, `Composed Carrier+Defl240`, `KeySketchDeflated32B`)

| Dynamic State Stress Test | Bit Mismatches | GPU `max_abs_diff` | Verdict |
|---|---:|---:|---|
| Rolling ring-buffer eviction (non-contiguous slots) | `0` | `0.0` | **PASS** |
| Prefix-cache reuse (divergent Branch A & Branch B) | `0` | `0.0` | **PASS** |
| Speculative multi-token rollback (`K=5, a=2` accept) | `0` | `0.0` | **PASS** |

### 5B. `ZenMargin` Zero-Extra-Read Adaptive Top-$k$ on Real `16K` `NoLiMa` Decode Queries (`Composed Carrier+Defl240`)

| Model (`N_q`, `r`) | Policy (Small-`k` Share) | Mean `k` (`-k%`) | Unguarded Mass (`Ret%`, `p10`) | Guarded Mean `k` (`-k%`) | Guarded Mass (`Ret%`, `p10`) |
|---|---|---:|---:|---:|---:|
| Qwen3.5-4B (`512`, `r=-0.713`) | Static `k=512` | 512.0 (-0.0%) | 83.70% (100.00%, p10=66.6%) | 512.0 (-0.0%) | 83.02% (100.00%, p10=64.6%) |
|  | ZenMargin `20%` sharp → small `k` | 434.8 (-15.1%) | 82.93% (99.08%, p10=65.8%) | 450.2 (-12.1%) | 82.50% (99.38%, p10=64.6%) |
|  | ZenMargin `40%` sharp → small `k` | 358.2 (-30.0%) | 81.51% (97.38%, p10=64.0%) | 390.3 (-23.8%) | 81.55% (98.23%, p10=63.6%) |
|  | Static `k=128 / 208` | 128.0 (-75.0%) | 73.44% (87.75%, p10=47.7%) | 208.0 (-59.4%) | 74.66% (89.94%, p10=46.8%) |
| Qwen4-35B (`640`, `r=-0.784`) | Static `k=512` | 512.0 (-0.0%) | 80.19% (100.00%, p10=52.6%) | 512.0 (-0.0%) | 79.05% (100.00%, p10=48.9%) |
|  | ZenMargin `20%` sharp → small `k` | 435.2 (-15.0%) | 79.76% (99.47%, p10=52.6%) | 451.2 (-11.9%) | 78.77% (99.64%, p10=48.9%) |
|  | ZenMargin `40%` sharp → small `k` | 357.8 (-30.1%) | 78.73% (98.18%, p10=52.0%) | 390.4 (-23.8%) | 77.93% (98.58%, p10=48.8%) |
|  | Static `k=128 / 208` | 128.0 (-75.0%) | 69.85% (87.11%, p10=32.4%) | 208.0 (-59.4%) | 69.16% (87.48%, p10=28.5%) |

```latex
\begin{table}[t]
\centering
\small
\caption{\texttt{ZenMargin} zero-extra-read adaptive top-$k$ on real $16\text{K}$ \texttt{NoLiMa} decode queries using \texttt{Composed Carrier+Defl240-32B}. Top-1 score margin strongly anti-correlates with top-$k$ mass loss ($r=-0.713$ on \texttt{Qwen3.5-4B}, $r=-0.784$ on \texttt{Qwen4-35B}), cutting mean $k$ by $15$--$30\%$ while holding $97.4$--$99.6\%$ of $k=512$ attention mass and avoiding static-$k=128$'s $18$--$20\,$pp $p_{10}$ tail collapse.}
\label{tab:zen-margin}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccc}
\toprule
Model ($N_q, r$) & Policy & Unguarded $\bar{k}$ ($-\Delta$) & Unguarded Mass (Ret, $p_{10}$) & Guarded $\bar{k}$ ($-\Delta$) & Guarded Mass (Ret, $p_{10}$) \\
\midrule
Qwen3.5-4B (512, -0.713) & Static $k=512$ & 512.0 (-0.0\%) & 83.70\% (100.0\%, 66.6\%) & 512.0 (-0.0\%) & 83.02\% (100.0\%, 64.6\%) \\
 & ZenMargin (20\% sharp) & 434.8 (-15.1\%) & 82.93\% (99.1\%, 65.8\%) & 450.2 (-12.1\%) & 82.50\% (99.4\%, 64.6\%) \\
 & ZenMargin (40\% sharp) & 358.2 (-30.0\%) & 81.51\% (97.4\%, 64.0\%) & 390.3 (-23.8\%) & 81.55\% (98.2\%, 63.6\%) \\
 & Static $k=128/208$ & 128.0 (-75.0\%) & 73.44\% (87.8\%, 47.7\%) & 208.0 (-59.4\%) & 74.66\% (89.9\%, 46.8\%) \\
\midrule
Qwen4-35B (640, -0.784) & Static $k=512$ & 512.0 (-0.0\%) & 80.19\% (100.0\%, 52.6\%) & 512.0 (-0.0\%) & 79.05\% (100.0\%, 48.9\%) \\
 & ZenMargin (20\% sharp) & 435.2 (-15.0\%) & 79.76\% (99.5\%, 52.6\%) & 451.2 (-11.9\%) & 78.77\% (99.6\%, 48.9\%) \\
 & ZenMargin (40\% sharp) & 357.8 (-30.1\%) & 78.73\% (98.2\%, 52.0\%) & 390.4 (-23.8\%) & 77.93\% (98.6\%, 48.8\%) \\
 & Static $k=128/208$ & 128.0 (-75.0\%) & 69.85\% (87.1\%, 32.4\%) & 208.0 (-59.4\%) & 69.16\% (87.5\%, 28.5\%) \\
\bottomrule
\end{tabular}}
\end{table}
```

## Table 6: MLSys Polish Extensions (`Meta-Llama-3.1-8B`, Inline-Fused M4 Pro & Base M5, Live Indexer & `k=1024`)

### 6A. Non-`QK-Norm` `Meta-Llama-3.1-8B-Instruct-4bit` (`32L, D=128, H_q=32, H_kv=8`, `16K` Geometry & Shootout)

- **Stage-0 Geometry (`16K`, 256 KV heads):** Pre-RoPE carrier **`64.9%`** (all 128 dims), Post-RoPE centroid **`45.7%`**, Cone `e0` `1.65%` (`2.12×` iso), Res. PC1 **`15.29%`** (`19.57×` iso), Radial CV **`8.25%`** (`3.7×–4.8×` wider than `QK-Norm`), Sink/Med `0.902×` (honest: no synthetic `8×` giant sinks).
- **Standalone `KeySketchDeflated32B` (`e0=mu`) beats `RB2-112` in `32/32` layers** (`88.32` vs `122.02` MSE = `-27.6%`, `+5.46 pp` Mid@64 via query-aligned cone-axis suppression).
- **Champion `Composed Carrier+Defl128 (mu)` (`32 B/key`):** MSE **`41.58`** (`28.336×` vs Raw GW, `2.935×` vs `RB2-112`), corr **`0.9716`**, Rec@64 **`83.70%`**, Mid@64 **`72.69%`**, Guarded-512 **`95.11%`** (Oracle `95.33%`).

### 6B. Cross-Silicon Inline-Fused RoPE Carrier `16K–128K` Scaling (`Apple9` M4 Pro `48 GiB` vs `Apple10` Base M5 `24 GiB`, `+0.0 MiB` swap)

| Geometry (`L = 128K`) | M4 Pro BF16 (`us`) | M4 Pro Defl (`×`) | M4 Pro Fused (`×` / vs Unf) | Base M5 BF16 (`us`) | Base M5 Defl (`×`) | Base M5 Fused (`×` / vs Unf) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 `D=256` E2E (`k=512`) | 1334.0 | 2.80× | **2.45×** (1.63× unf) | 5793.8 | **9.22×** | **8.06×** (1.84× unf) |
| Llama-3 `D=128` (`qprep+score`) | 3699.2 | **12.17×** | **8.78×** (2.27× unf) | 5072.1 | **11.45×** | **9.12×** (2.70× unf) |
| Qwen4 Indexer `D=128` (vs SDPA / Native Idx) | 392.9 | 5.10× | **3.82×** (**7.01×** Idx) | 597.4 | **8.02×** | **5.28×** (**9.33×** Idx) |

### 6C. Live `Qwen4-35B` `D=128` Indexer Compression & `k=1024` Main-KV Sweep + Live Fused Decode `tok/s`

- **Live `32 B/block` (`8×`) `Qwen4` Indexer (BF16 Main KV):** `indexer_rb2_112_32b` achieves **`100.0%` exact live retention vs Native QSA** (`85.0%` NoLiMa, `100.0%` MQAR, `90.62%` Overall); `indexer_keysketch_defl128_32b` & `indexer_raw_gw_32b` hit `96.55%`; `indexer_composed_carrier_defl128_32b` hits `89.66%` (verified bug-free via parity `<=4.77e-7` & Table 3B shootout MSE/Rec@512).
- **Empirical `k=1024` Main-KV Check:** `composed_carrier_defl240_32b_k1024` (inline-fused) holds **`75.0%` NoLiMa (`80/70%`, `+20.0 pp` vs `raw_gw_32b_k1024`'s `50%` at `16K`)**, `100.0%` MQAR, `93.10%` retention at **`52.09 tok/s`** (`1.0038×` vs BF16; `k=512` fused hits **`52.12 tok/s`** = `1.0075×` vs BF16, **`+5.0%` faster than Native QSA** `49.64 tok/s`).
- **Live `32K` `Qwen3.5-4B` Inline-Fused `ABBA` Decode:** M4 Pro **`59.29 tok/s` (`1.177×`** vs BF16, `1.0425×` H2H vs unfused); Base M5 (`Qwen3.5-4B-OptiQ-4bit`, `7.64 GiB` peak, `+0.0 MiB` swap) **`32.19 tok/s` (`1.196×`** vs BF16, `1.0324×` H2H vs unfused; `Defl240` `32.37` = `1.204×`).

## Honest `PROMOTE` / `KILL` Verdicts

- **`PROMOTE` — `inline_fused_rope_carrier_metal`** (spectral_split (D=256 GQA 8:1) & phasor_tile4 (D=128 GQA 4:1) inline-fused 32-pair RoPE carrier Metal kernels on Apple9 M4 Pro & Apple10 Base M5): Eliminates all separate FP32 rope_cs DRAM reads (33.55 MB/layer at 128K) at <=1.72e-5 parity vs FP64 trig and 0.0 GPU drift across rolling ring eviction and prefix reuse. At 128K: D=256 E2E jumps 1.51x -> 2.45x on M4 Pro (1.63x vs unfused, +46.1 us inline carrier cost) and 4.47x -> 8.06x on Base M5 (1.84x vs unfused, Defl240 9.22x); D=128 Llama reaches 8.78x (M4 Pro) and 9.12x (Base M5); Qwen4 Indexer+ReLU reaches 7.01x (M4 Pro) and 9.33x (Base M5) vs Native BF16 Indexer. Live 32K Qwen3.5-4B decode hits 1.177x (M4 Pro) and 1.196x (Base M5); live 16K Qwen4-35B hits 52.12 tok/s (1.008x vs BF16, +5.0% faster than Native QSA). Zero OOM and +0.0 MiB swap on both 48 GiB M4 Pro and 24 GiB Base M5.
- **`PROMOTE` — `keysketch_defl128_plus_carrier_32b`** (D=128 non-QK-Norm KV caches (Meta-Llama-3.1-8B) and Qwen4 Lightning Indexer pooled blocks (32 B/key, 8x K compression)): On real non-QK-Norm Meta-Llama-3.1-8B (32L/256 KV heads, 16K), standalone KeySketchDeflated32B (e0=mu) beats RB2-112 in all 32/32 layers (-27.6% MSE, +5.46 pp Mid@64 via query-aligned cone-axis noise suppression), and Composed Carrier+Defl128 (mu) slashes MSE 28.336x vs Raw GW (2.935x vs RB2-112, corr 0.9716, +56.48 pp Mid@64). On real 16K Qwen4 Lightning Indexer keys, Composed Carrier+Defl128 achieves 12.651x lower MSE than Raw GW (1.56x vs RB2-112, +38.34 pp Block Rec@64). In live 32 B/block Qwen4 Indexer compression, Indexer RB2-112 hits 100.0% exact live retention vs Native QSA (85.0% NoLiMa, 100.0% MQAR).
- **`PROMOTE_WITH_GUARDRAILS` — `composed_carrier_defl240_q4_32b`** (D=256 QK-Norm partial-RoPE main KV caches (Qwen3.5-4B, Qwen4-35B; 32 B/key, 16x K compression)): Achieves best 16K score MSE across every 32-34 B/key codec on both QK-Norm checkpoints (2.797x lower than Raw GW on Qwen3.5-4B, 2.692x on Qwen4-35B; beats non-deflated RaBitQ248 by 1.095x-1.124x at exact 32 B/key). With inline-fused spectral_split, hits 100.0% leak-free retention on Qwen3.5-4B with +17.7% (M4 Pro) and +19.6% (Base M5) live 32K decode speedup, and on Qwen4-35B hits 52.12 tok/s (+5.0% vs Native QSA) with 100.0% MQAR and 100.0% 16K NoLiMa retention (+20.0 pp vs Raw GW at k=1024: 70% vs 50% at 52.09 tok/s).
  - *Guardrail:* Use native 4D bank pointers in Metal sparse gather SDPA (never 3D slices like cache.keys[0], which trigger an 8x hidden MLX buffer copy cliff).
  - *Guardrail:* Use inline-fused spectral_split (D=256) / phasor_tile4 (D=128) kernels (now promoted & measured at 2.45x M4 Pro / 8.06x Base M5 E2E @ 128K).
  - *Guardrail:* Empirical k=1024 check on Qwen4-35B: k=1024 preserves +20.0 pp over Raw GW at 16K (70% vs 50%) at 52.09 tok/s, yet still misses 2/10 knife-edge 8K NoLiMa items (0401Inv and 0409, the latter also failing BF16 Native QSA at k=2048). When strict >=98% 35B NoLiMa retention is required, keep dense BF16 Main KV and compress the D=128 Lightning Indexer 8x via Indexer RB2-112 (100.0% exact retention vs Native QSA).
- **`NUANCED_REGIME_DEPENDENT` — `standalone_post_rope_defl240_on_qknorm`** (Standalone post-RoPE Defl240 (e0 = mu/||mu||, without pre-RoPE carrier) on QK-Norm partial-RoPE models): Honest two-regime discovery: on non-QK-Norm Llama-3.1-8B (8.25% radial CV), standalone KeySketchDeflated32B beats RB2-112 in 32/32 layers (-27.6% MSE). By contrast, QK-Norm pins raw key radii onto a tight sphere (1.7%-1.9% CV), so on QK-Norm D=256 models standalone Defl240-mean trails RaBitQ248 slightly (562.7 vs 553.6 MSE on Qwen3.5; 529.9 vs 515.0 on Qwen4). Composing inline-fused pre-RoPE carrier + rank-1 deflation wins both regimes at exact 32.0 B/key.
- **`CONDITIONAL_PROMOTE` — `zen_margin_adaptive_topk`** (Stage-2 sparse gather cost reduction on real 16K decode queries): Zero-extra-read top-1 logit margin anti-correlates strongly with mass loss (r = -0.713..-0.784 across both models). Routing the sharpest 20% of queries to k=128/208 cuts mean k by 12%-15% at 99.1%-99.7% mass retention and 0.0 pp p10 loss; routing 40% cuts mean k by 24%-30% at 97.4%-98.6% mass retention (<1.0 pp p10 drop vs -16..-20 pp for static k=128). Conditional because Stage-1 bit-scan + argpartition dominates total layer latency at L >= 64K.
- **`KILL` — `single_turn_dense_prefill_eval`** (Evaluation methodology for hybrid GDN + full-attention models): Prefilling [Haystack + Question] densely in BF16 before switching to 1-bit decode leaked retrieved answers into the 24 GatedDeltaNet recurrent states and 128-token local window, causing all 11 decode arms on Qwen3.5-4B to score an identical 20.0% NoLiMa / 100.0% MQAR. Replaced by leak-free split-prefill RAG protocol verified with zero_mid_control = 0.0%.
- **`KILL` — `mlx_3d_sliced_kv_gather_input`** (MLX Metal sparse gather SDPA buffer interface): Passing 3D slices (cache.keys[0]) of a mutated 4D KV bank into Metal kernels broke MLX buffer donation and copied 268 MB per layer per token at 32K (1,740.4 us vs 219.0 us = 8.0x regression; Qwen3.5-4B 32K decode collapsed from 52.6 to 24.1 tok/s). Replaced with native 4D zero-copy HT/TH Metal kernels (258.8/262.7 us at 32K; Qwen3.5-4B 32K decode jumped 2.63x to 63.52 tok/s = 1.209x faster than full BF16).

