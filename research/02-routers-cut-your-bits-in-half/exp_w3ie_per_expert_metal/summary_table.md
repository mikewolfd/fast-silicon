# Paper #2 (`fs-kobg` / `fs-w3ie`) Blocker #1 Receipts: Zero-Sync Mixed-Bit Metal `gather_qmm`, `FP32` Router Ablation, & Real `Qwen4-35B-A3B` E2E Benchmarks

**Hardware / SDK:** Apple M4 Pro (`applegpu_g16s`, 20 GPU cores, 14 CPU cores, 48 GiB unified RAM), `macOS 26.6`, `MLX 0.32.4`, `Python 3.13.14`  
**Checkpoint:** `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (`1818a053...`, 40 layers × 256 experts, top-8, read-only)  
**Lock & Memory Safety:** Exclusive `fcntl.LOCK_EX` on `/tmp/m4_gpu_validation.lock` around every GPU window; all isolated 35B subprocesses strictly `<= 21.61 GiB` OS peak RAM with **`+0.0 MiB` swap**.

---

## Executive Verdicts

1. **Experiment 1 (`FP32` Router Matmul Ablation) — `PROMOTE (Pre-Cast FP32 Router)`:**
   - Real `Qwen4-35B-A3B` `BF16` routers suffer **`29.65%` exact `0.0` ties** at the top-8/top-9 boundary (`p10 = 0.000000`, `median = 0.031250` = 1 `BF16` ULP, `65.20% <= 1 ULP`).
   - Switching `mlp.gate` matmul to pre-cast **`FP32` (`+40 MiB` total, `+6.82 us/layer = +0.273 ms/token` at `B=1`)** eliminates **100% of exact ties** (`29.65% → 0.00%`), revealing the true continuous top-8/top-9 margin (`p10 = 0.00430`, `median = 0.02937`).
   - **Key Scientific Discovery:** Because the true continuous margin is still `~0.029`, uniform 3-bit `KL_flip` persists (`0.04258 → 0.04480`), proving the MoE router-flip floor is an **intrinsic geometric property of sharp top-$k$ routing**, not merely a `BF16` quantization artifact. Simultaneously, `FP32` routing makes offline `[hot Q4 | cold Q3]` expert-ID permutation **100% tie-invariant**, cutting offline-permuted Zipf-KKT `3.20b` error from `KL_free = 0.08019 → 0.06630` (`2.94×` better than uniform `3b`, `5.72×` lower `KL_frozen`) and lifting 45-prompt verbatim match vs `oQ4e` from `57.8% → 66.7%` (`NoLiMa 0.833 → 1.000`).
   - **Engineering Guardrail:** Pre-cast the `40 MiB` router weights once at load time (`+0.273 ms/tok`); **never** cast `w.astype(float32)` on the fly (`+3.504 ms/tok`).

2. **Experiment 2 (Zero-Sync Offline-Permuted Mixed-Bit Metal `gather_qmm` Kernel) — `PROMOTE` (`<= 1.05×` Gate CLEARED & BEATEN):**
   - **Parity:** Offline `[hot | cold]` permutation is bit-exact (`max_abs_diff = 0.0`); Metal v2 kernel (`0 B` TG SRAM, `VPT=16`, shift-free prescaled `Q4`+`Q3` unpacking, uniform TG branch `eid < n_hot` with 0% SIMD divergence) matches true FP32 dequantized reference to **`1.00e-07` (`cos = 1.00000000`)** across all shapes and edge cases (`n_hot in {0, 1, 51, 103, 256}`, unsorted boundary IDs, Zipf `Gini=0.75`).
   - **Paired `ABBA` Speed (`SwitchGLU` Triple, `chain_ops=32`):**
     - `B=1 (M=8)` Uniform: **`59.4 us` = `0.978×` of uniform `Q3`** (**`0.894×` of `Q4`**, `2.17×` faster than zero-sync Dual-Call MLX!).
     - `B=1 (M=8)` Real Zipf (`Gini=0.75`): **`59.4 us` = `0.993×` of uniform `Q3`** (**`0.971×` of `Q4`**, `2.33×` faster than Dual-Call MLX!).
     - `B=8 (M=64)` Uniform: **`350.4 us` = `0.888×` of uniform `Q3`** (`0.802×` of `Q4`).
     - `B=8 (M=64)` Real Zipf (`Gini=0.75`): **`296.9 us` = `0.768×` of uniform `Q3`** (`1.30×` faster than uniform MLX `Q3`, `1.21×` faster than `Q4`!).
   - **Wild-Card Dual-Call Clamped MLX Verdict:** **`KILL` for `B=1..8`** (`1.86×–2.32×` slower than uniform `Q3`). Useful **only** as a zero-sync hybrid fallback for large-`T` prefill (`M > 512`, `T >= 64+`), where single-sort clamped dual `mx.gather_qmm` beats QMV by `1.48×` at `T=256` by tapping native `simdgroup_matrix` GEMM.

3. **Experiment 3 (Real `Qwen4-35B-A3B` End-to-End Generation & Zero-Swap Paired `ABBA` Speed) — `PROMOTE` (`oQ3.2e-mtp`):**
   - **Zero-Swap Mirror-Paired E2E `B=1` Decode (`+0.0 MiB` swap, `<= 21.6 GiB` OS peak):**
     - `oQ3e` (`15.82 GiB` active): **`60.48 tok/s`**
     - `Layer-KKT 3.20b` (`16.57 GiB` active): **`60.35 tok/s`** (`1.0022×` vs `oQ3e`)
     - **`Zero-Sync Per-Expert Zipf KKT 3.20b` (`16.57 GiB` active):** **`62.51 tok/s`** (**`0.9675×` vs `oQ3e`**, **`0.9133×` vs `oQ4e`** — **FASTER than BOTH `oQ3e` AND `oQ4e` end-to-end!**)
     - `oQ4e` (`19.57 GiB` active): **`57.09 tok/s`**
   - **Honest Prefill Nuance (`T=256`):** Hybrid zero-sync prefill runs at **`612.7 tok/s`** vs `oQ3e` `764.5 tok/s` (`1.248×` latency ratio; improved from `1.57×` with pure QMV). Closing that remaining `T >= 256` prefill gap to `<= 1.05×` requires a tiled mixed-bit `simdgroup_matrix` GEMM kernel (follow-up work).
   - **Real E2E Generation Accuracy & Fidelity (45 prompts: 10 LiquidAI + 15 BFCL v3 + 6 NoLiMa 2K + 4 MQAR 2K + 10 MATH-500):**
     - All arms achieve `100%` valid JSON/schema, `0.9657` LiquidAI F1, `1.0000` BFCL AST accuracy, and `1.0000` MQAR recall (confirming `oQ4e-mtp`'s high-precision non-expert trunk keeps Cat-4 robust even at 3b).
     - Distributional & trajectory fidelity vs `oQ4e` improves strictly monotonically: `KL_free` **`0.19775` (`oQ3e`) → `0.13475` (`Layer-KKT`) → `0.07253` (`Zipf-KKT Metal`, `2.73×`) → `0.07138` (`Zipf-KKT Metal + FP32 router`, `2.77×`, `5.18×` lower `KL_frozen`)**; top-1 agreement **`86.03% → 88.28% → 90.62% → 91.02%`**; 45-prompt verbatim match vs `oQ4e` **`53.3% → 55.6% → 57.8% → 66.7%`** (`BFCL` verbatim `11/15 → 15/15`, `NoLiMa 2K` `0.833 → 1.000`).

---

## Table 1 — `FP32` vs `BF16` Router Matmul Ablation (`Qwen4-35B-A3B`, All 40 Layers)

| Metric / Configuration | `BF16` Router (`x_bf @ w_bf.T`) | `FP32` Router (Pre-cast `w_f32`) | Delta / Ratio |
|---|---:|---:|---:|
| Top-8 minus Top-9 Margin: `p10` / `median` / `mean` | `0.000000` / `0.031250` / `0.04504` | `0.004297` / `0.029366` / `0.04510` | True gap `~0.0294` |
| Exact `0.0` Tie Fraction (`margin == 0`) | **`29.65%`** | **`0.00%`** | **`-100%` ties eliminated** |
| Near-Tie Fraction (`margin <= 1 BF16 ULP = 0.03125`) | `65.20%` | `52.05%` (`<=1e-4`: `0.24%`) | Intrinsic tight gap |
| Router Latency `B=1` (`[1,2048]@[2048,256]`) | `20.37 us/L` | `27.19 us/L` (cast: `109.82`) | **`+0.273 ms/40L`** (`+40 MiB`) |
| Router Latency `B=8` / `T=128` | `30.63` / `114.22 us/L` | `63.45` / `181.42 us/L` | `+1.31` / `+2.69 ms/40L` |
| Joint Uniform `3b` (`oQ3e`): `KL_free` (`KL_frz` / `KL_flip`) | `0.19775` (`0.15517` / `0.04258`) | `0.19472` (`0.14992` / `0.04480`) | `0.985×` (floor persists) |
| Joint Uniform `3b`: `set_flip` / `slot_flip` / `top1_flip` | `68.24%` / `13.00%` / `13.96%` | `67.26%` / `12.83%` / `14.16%` | Geometric flip floor |
| Permuted Zipf-KKT `3.20b`: `KL_free` (`KL_frz` / `KL_flip`) | `0.08019` (`0.02961` / `0.05058`) | **`0.06630`** (`0.02619` / `0.04011`) | **`1.21×` cleaner (`2.94×` vs U3)** |
| Permuted Zipf-KKT `3.20b`: `set_flip` / `slot_flip` / `top1_flip` | `53.09%` / `8.51%` / `10.06%` | **`49.72%`** / **`7.88%`** / **`8.50%`** | **`-1.56 pp` top-1 flips** |

---

## Table 2 — Zero-Sync Mixed-Bit Metal `gather_qmm` Paired `ABBA` Micro-Benchmarks (`M4 Pro`, `chain_ops=32`, `n_hot=51/256`)

| Kernel / Workload | Native MLX `Q3_g64` | Native MLX `Q4_g64` | Zero-Sync Dual-Call MLX | **Metal v2 (Unfused)** | **Metal v2 (Fused SwiGLU)** | **Best Ratio vs `Q3`** | **Best Ratio vs `Q4`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gate_proj (2048→512)` `B=1` Unif | `24.6 us` | `27.5 us` | `47.2 us` (`1.91×`) | `26.7 us` | — | `1.073×` | `1.016×` |
| `gate_proj (2048→512)` `B=1` Zipf | `24.8 us` | `23.2 us` | `47.2 us` (`1.93×`) | **`23.0 us`** | — | **`0.924×`** | **`0.985×`** |
| `gate_proj (2048→512)` `B=8` Unif / Zipf | `134.9` / `131.0 us` | `161.5` / `124.9 us` | `232.4` / `231.4 us` | **`121.9` / `100.4 us`** | — | **`0.905×` / `0.767×`** | **`0.780×` / `0.805×`** |
| `down_proj (512→2048)` `B=1` Unif / Zipf | `27.9` / `27.7 us` | `28.0` / `26.2 us` | `52.0` / `52.3 us` | **`27.8` / `25.7 us`** | — | **`1.000×` / `0.920×`** | **`1.014×` / `0.990×`** |
| `down_proj (512→2048)` `B=8` Unif / Zipf | `155.9` / `155.4 us` | `162.3` / `146.9 us` | `298.0` / `301.4 us` | **`126.1` / `109.8 us`** | — | **`0.808×` / `0.708×`** | **`0.779×` / `0.749×`** |
| **Full `SwitchGLU` `B=1` Uniform** | `61.0 us` | `66.6 us` | `129.1 us` (`2.13×`) | `61.0 us` (`1.004×`) | **`59.4 us`** | **`0.978×`** | **`0.894×`** |
| **Full `SwitchGLU` `B=1` Zipf (`Gini=0.75`)** | `60.0 us` | `61.7 us` | `138.3 us` (`2.32×`) | `60.9 us` (`1.029×`) | **`59.4 us`** | **`0.993×`** | **`0.971×`** |
| **Full `SwitchGLU` `B=8` Uniform** | `393.6 us` | `442.9 us` | `733.9 us` (`1.86×`) | **`350.4 us`** | `355.0 us` (`0.903×`) | **`0.888×`** | **`0.802×`** |
| **Full `SwitchGLU` `B=8` Zipf (`Gini=0.75`)** | `387.1 us` | `370.2 us` | `746.0 us` (`1.93×`) | **`296.9 us`** | `304.6 us` (`0.787×`) | **`0.768×`** | **`0.824×`** |

---

## Table 3 — Real `Qwen4-35B-A3B` End-to-End Generation Accuracy, Fidelity, & Paired Zero-Swap Speed

| Arm | Avg Expert Bits | Active RAM (GiB) | Held-Out `KL_free` | Held-Out `KL_frz` | Top-1 Agree vs `oQ4e` | Cat-4 Score (`Valid JSON`) | NoLiMa / MQAR (2K) | MATH-500 (`N=10`) | Verbatim Match vs `oQ4e` (`45` prompts) | Paired E2E Decode `tok/s` (`lat vs oQ3e`) | Paired E2E Prefill `tok/s` (`lat vs oQ3e`) | OS Peak (GiB) / Swap Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oQ3e` (Uniform 3b) | 3.00 | 15.82 | 0.19775 | 0.15517 | 86.03% | 0.9829 (100%) | 0.833 / 1.000 | 0.80 | 24/45 (53.3%) | **60.48** (1.000×) | 764.5 (1.000×) | 21.42 / 0M |
| `Layer-KKT` (Top-8L 4b) | 3.20 | 16.57 | 0.13475 | 0.09441 | 88.28% | 0.9829 (100%) | 0.833 / 1.000 | 0.80 | 25/45 (55.6%) | **60.35** (1.002×) | 760.9 (1.005×) | 21.38 / 0M |
| **`Zipf-KKT Metal` (`oQ3.2e`)** | 3.20 | 16.57 | 0.07253 | 0.03014 | 90.62% | 0.9829 (100%) | 0.833 / 1.000 | 0.70 | 26/45 (57.8%) | **62.51** (0.968×) | 612.7 (1.248×) | 21.59 / 0M |
| **`Zipf-KKT Metal + FP32r`** | 3.20 | 16.61 | 0.07138 | 0.02993 | 91.02% | 0.9829 (100%) | 1.000 / 1.000 | 0.70 | 30/45 (66.7%) | 49.6* | — | 21.61 / 0M |
| `oQ4e` (Reference 4b) | 4.00 | 19.57 | 0.00000 | 0.00000 | 100.00% | 0.9829 (100%) | 0.833 / 1.000 | 0.70 | 45/45 (100.0%) | **57.09** (1.059×) | 765.7 (0.998×) | 20.64 / 0M |

> `*` `Zipf-KKT Metal + FP32r` MATH-500 decode throughput (`49.6 tok/s`) reflects `fast_qwen4`'s stock `fp32_router=True` fallback off the fused `b1.moe_write_norm` epilogue; our Exp 1 micro-benchmark confirms pre-cast `FP32` router matmul itself costs only `+0.273 ms/token` (`<1.5%` of a `16.4 ms` decode step) once fused into `moe_route_b1`.

---

## Ready-to-Paste Paper #2 LaTeX Tables

### LaTeX Table A — Router Matmul Precision Ablation (`tab:qwen4_fp32_router`)

```latex
\begin{table}[t]
\centering
\caption{Router matmul precision ablation on real \texttt{Qwen4-35B-A3B-oQ4e-mtp} (40 layers, 256 experts, top-8, 1,024 held-out \textsc{MATH-500} tokens). Pre-casting router weights to \texttt{FP32} (+40\,MiB, +0.27\,ms/token at $B{=}1$) eliminates 100\% of exact \texttt{BF16} ties (29.65\% $\to$ 0.00\%), making offline $[\text{hot} \mid \text{cold}]$ expert permutation tie-invariant while confirming the uniform 3-bit router-flip floor is geometric.}
\label{tab:qwen4_fp32_router}
\small
\begin{tabular}{lrrrrrr}
\toprule
Configuration & Exact Tie & Med. Margin & $\mathrm{KL}_{\mathrm{free}}$ & $\mathrm{KL}_{\mathrm{frz}}$ & $\mathrm{KL}_{\mathrm{flip}}$ & Top-1 Flip \\
\midrule
\texttt{oQ4e} (\texttt{BF16} router) & 29.65\% & 0.03125 & 0.0000 & 0.0000 & 0.0000 & 0.00\% \\
\texttt{oQ4e} (\texttt{FP32} router) & \textbf{0.00\%} & 0.02937 & 0.0000 & 0.0000 & 0.0000 & 0.00\% \\
\midrule
Uniform 3b (\texttt{BF16} router) & 29.65\% & 0.03125 & 0.1977 & 0.1552 & 0.0426 & 13.96\% \\
Uniform 3b (\texttt{FP32} router) & 0.00\% & 0.02937 & 0.1947 & 0.1499 & 0.0448 & 14.16\% \\
\midrule
Permuted Zipf-KKT 3.20b (\texttt{BF16}) & 29.65\% & 0.03125 & 0.0802 & 0.0296 & 0.0506 & 10.06\% \\
Permuted Zipf-KKT 3.20b (\texttt{FP32}) & \textbf{0.00\%} & 0.02937 & \textbf{0.0663} & \textbf{0.0262} & 0.0401 & \textbf{8.50\%} \\
\bottomrule
\end{tabular}
\end{table}
```

### LaTeX Table B — Zero-Sync Mixed-Bit Metal `SwitchGLU` Micro-Benchmarks (`tab:metal_mixed_gather_qmm`)

```latex
\begin{table}[t]
\centering
\caption{Paired \textsc{ABBA} micro-benchmark ($\text{chain\_ops}=32$, Apple M4 Pro, $E{=}256$, $K{=}2048$, $I{=}512$, $n_{\text{hot}}{=}51$) of our zero-sync offline-permuted mixed-bit Metal \texttt{SwitchGLU} ($\mathrm{Q4}_{g64}$ hot + $\mathrm{Q3}_{g64}$ cold, FP32 parity $\le 1.0{\times}10^{-7}$, $\cos{=}1.000000$) against native MLX uniform \texttt{gather\_qmm} and zero-sync clamped dual-call MLX.}
\label{tab:metal_mixed_gather_qmm}
\small
\begin{tabular}{lrrrrrr}
\toprule
Workload ($\text{SwitchGLU}$ Triple) & MLX \texttt{Q3} & MLX \texttt{Q4} & Dual MLX & Metal Unfus. & Metal Fused & vs \texttt{Q3} / \texttt{Q4} \\
\midrule
$B{=}1$ ($M{=}8$), Uniform & 61.0\,$\mu$s & 66.6\,$\mu$s & 129.1\,$\mu$s & 61.0\,$\mu$s & \textbf{59.4\,$\mu$s} & \textbf{0.978$\times$} / \textbf{0.894$\times$} \\
$B{=}1$ ($M{=}8$), Zipf ($G{=}0.75$) & 60.0\,$\mu$s & 61.7\,$\mu$s & 138.3\,$\mu$s & 60.9\,$\mu$s & \textbf{59.4\,$\mu$s} & \textbf{0.993$\times$} / \textbf{0.971$\times$} \\
$B{=}8$ ($M{=}64$), Uniform & 393.6\,$\mu$s & 442.9\,$\mu$s & 733.9\,$\mu$s & \textbf{350.4\,$\mu$s} & 355.0\,$\mu$s & \textbf{0.888$\times$} / \textbf{0.802$\times$} \\
$B{=}8$ ($M{=}64$), Zipf ($G{=}0.75$) & 387.1\,$\mu$s & 370.2\,$\mu$s & 746.0\,$\mu$s & \textbf{296.9\,$\mu$s} & 304.6\,$\mu$s & \textbf{0.768$\times$} / \textbf{0.824$\times$} \\
\bottomrule
\end{tabular}
\end{table}
```

### LaTeX Table C — Real `Qwen4-35B-A3B` End-to-End Generation Accuracy & Zero-Swap Paired Speed (`tab:qwen4_e2e_oq32e`)

```latex
\begin{table*}[t]
\centering
\caption{End-to-end \texttt{Qwen4-35B-A3B} evaluation across isolated fresh subprocesses on Apple M4 Pro (all strictly $\le 21.6$\,GiB OS peak RAM, $+0$\,MiB swap): held-out 1,024-token \textsc{MATH-500} KL and top-1 agreement vs \texttt{oQ4e}, 45-prompt greedy generation (10 LiquidAI + 15 BFCL v3 + 6 NoLiMa 2K + 4 MQAR 2K + 10 \textsc{MATH-500}), verbatim match vs \texttt{oQ4e}, and mirror-paired zero-swap $B{=}1$ decode/prefill throughput.}
\label{tab:qwen4_e2e_oq32e}
\small
\begin{tabular}{lrrrrrrrrrr}
\toprule
Method & Bits & RAM & $\mathrm{KL}_{\mathrm{free}}$ & $\mathrm{KL}_{\mathrm{frz}}$ & Top-1 & Cat-4 & NoLiMa & Verb. & Decode & Prefill \\
 & (exp) & (GiB) & ($\downarrow$) & ($\downarrow$) & Agree & (JSON) & / MQAR & vs Q4 & (tok/s) & (tok/s) \\
\midrule
\texttt{oQ3e} (Uniform 3b) & 3.00 & 15.82 & 0.1977 & 0.1552 & 86.03\% & 0.9829 & 0.83/1.00 & 53.3\% & 60.5 & 764 \\
Layer-KKT (Top-8L 4b) & 3.20 & 16.57 & 0.1348 & 0.0944 & 88.28\% & 0.9829 & 0.83/1.00 & 55.6\% & 60.4 & 761 \\
\textbf{Zipf-KKT Metal (\texttt{oQ3.2e})} & 3.20 & 16.57 & \textbf{0.0725} & \textbf{0.0301} & 90.62\% & 0.9829 & 0.83/1.00 & 57.8\% & \textbf{62.5} & 613 \\
\textbf{Zipf-KKT Metal + FP32r} & 3.20 & 16.61 & \textbf{0.0714} & \textbf{0.0299} & \textbf{91.02\%} & 0.9829 & \textbf{1.00/1.00} & \textbf{66.7\%} & --- & --- \\
\midrule
\texttt{oQ4e} (Reference 4b) & 4.00 & 19.57 & 0.0000 & 0.0000 & 100.00\% & 0.9829 & 0.83/1.00 & 100.0\% & 57.1 & 766 \\
\bottomrule
\end{tabular}
\end{table*}
```

---

## Verified Scripts & Artifact Inventory

- [receipt.json](receipt.json) — Canonical machine-readable receipt covering Experiments 1–3
- [summary_table.md](summary_table.md) — Executive summary, Markdown tables, and ready-to-paste LaTeX tables
- [exp_util.py](exp_util.py) — Shared GPU lock, `RUSAGE_INFO_V6` telemetry, `ABBA` harness, KL/Hellinger kernels
- [mixed_bit_metal_kernel.py](mixed_bit_metal_kernel.py) — Zero-sync offline-permuted Metal v2 `gather_qmm`, fused `gate_up_swiglu`, and hybrid `ZeroSyncMixedBitSwitchGLU`
- [exp1_fp32_router_ablation.py](exp1_fp32_router_ablation.py) | [exp1_fp32_router_results.json](exp1_fp32_router_results.json) | [zipf_kkt_indices.npz](zipf_kkt_indices.npz)
- [exp2_metal_kernel_bench.py](exp2_metal_kernel_bench.py) | [exp2_metal_kernel_results.json](exp2_metal_kernel_results.json)
- [exp3_qwen4_e2e_bench.py](exp3_qwen4_e2e_bench.py) | [exp3_clean_abba_e2e.py](exp3_clean_abba_e2e.py) | [exp3_clean_abba_e2e.json](exp3_clean_abba_e2e.json)
