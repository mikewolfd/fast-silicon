# Reproducibility Artifact — Keys Aren't Spheres: Deflating Cones and RoPE Carriers into Exact 32-Byte 1-Bit KV Attention

This directory packages the verified CPU mathematical/simulation probes, Apple Silicon Metal micro-kernel prototypes, real-checkpoint `Qwen3.5-4B` / `Qwen4-35B-A3B` / `Meta-Llama-3.1-8B` evaluation scripts, cross-silicon (`Apple9` M4 Pro & `Apple10` Base M5) inline-fused RoPE carrier benchmarks, and raw JSON experimental receipts backing `../main.tex` (*Keys Aren't Spheres: Deflating Cones and RoPE Carriers into Exact 32-Byte 1-Bit KV Attention*).

All CPU-only verification scripts in `artifact/` resolve sibling modules and output files relative to this directory (`Path(__file__).resolve().parent`).

---

## 1. File Manifest

### A. Theory, 64K--128K Controlled Benchmarks, & Track 1 Metal Micro-Kernels (`artifact/`)

| File | Role | Execution Target |
| :--- | :--- | :--- |
| `sanity_probe.py` | Verifies Proposition 2.1 / Lemma A.1 GW trinary law & sandwich bounds against 20,000-trial MC, $\kappa \in [0, 10]$ anisotropy collapse sweep, and Theorem 2(d) random-geometry $k$-conjunction wall | CPU (`numpy`, `scipy`) |
| `symbolic_verify.py` | SymPy/NumPy verification of Theorems 1--2 identities, normalized $\mathbb{R}^4$ cyclic polytope margin vs.\ $409.6/(N-4)^4$, $10^{-16}$-stationary 2-bit Lloyd--Max constants, and 500,000-draw exact-Haar $\kappa_{\mathcal{Q}}(128)$ | CPU (`sympy`, `numpy`) |
| `benchmark_64k_128k.py` | Multi-seed (3 seeds) 64K--128K benchmark across Regimes I, II-A, II-B (unpinned & 16-token FP16 sink-pinned A/B), and Regime III (`LIMIT`) with literal `uint8`-packed XOR+popcount and causal prefill statistics | CPU (`numpy`) |
| `fable_adjudication_probe.py` | Per-query `II-B` 128K needle-drop anatomy (`70.34%` axis energy, `3.371x` ratio, Haar vs.\ FWHT `cut64` spikes) and literal 255-bit (`32.0 B/key`) Causal Rank-1 Cone Deflation across 5 128K regimes | CPU (`numpy`) |
| `fable_followup_verify.py` | Exact RNG-matched Regime III `LIMIT` ($k \in \{2,3,4,6,8,12,16,20,24\}$) verifying Theorem 3 analytical $\Sigma^{-1}$ cross-plane whitening (`UntiedWhiteQ4`: `100.0% / 99.8% / 79.3%` at `k=12/16/20`), 500,000-draw $\kappa_{\mathcal{Q}_{112}}(127)$ (`0.16909`, $V_0 = 0.001342$), and $q_0 = 0.95$ stress test | CPU (`numpy`) |
| `verify_generalizations.py` | Deterministic 6-suite verification of Theorem 4 (exact subspace-projected deflation variance `Defl240`/`Defl496`, sharp partial-RoPE trig-omission constants, stationary & assumption-free variance-envelope ratios, and `Gemma-4` `D=512` vs.\ `Llama-3.1` operating-point non-vacuity) and Theorem 5 (non-compounding error separation, exact softmax TV `tanh(omega_S/4)` witness, group-64 `FWHT-64` incoherence, and exact block-64 gate commutator Frobenius identity) | CPU (`numpy`) |
| `h1_fs4ihr_deflated.py` | Production MLX Metal kernels: **H1a** `KeySketchDeflated32B` ($D=128$, exact `32.0 B/key` `ulong4`) and **H1b** `Defl240-Q4-32B` / `Defl255-Q4-34B` ($D=256$ `Qwen4` QSA), with NumPy bit-exact parity, 64K quality uplift, and paired `ABBA` benchmarks | Apple Silicon GPU (`mlx`, `numpy`) |
| `common_utils.py` | Shared FP8 E4M3FN & UFP8 E4M4 encoders/LUTs (bit-exact in IEEE FP16), Metal constant LUT emitter, exact Mezzadri Haar & Householder helpers, OS `RUSAGE_INFO_V6` + MLX memory telemetry, and paired `ABBA` harness | Shared helper |
| `phase2_baselines.py` | Phase-2 baseline harness (`RB2-112` $D=128$, `gw_1bit_kv_attn` $D=256$ stage profiling exposing the `622.6 us` per-Q `argpartition` cliff, and M4 Pro rooflines) | Apple Silicon GPU (`mlx`, `numpy`) |
| `benchmark_results.json` | Raw multi-seed 64K--128K receipt (Tables 7 and 9) | Saved receipt |
| `fable_adjudication_results.json` | Raw `II-B` forensic anatomy and 5-regime 128K deflation receipt (Tables 7 and 8) | Saved receipt |
| `fable_followup_results.json` | Raw $\kappa_{\mathcal{Q}_{112}}(127)$, exact RNG-matched Regime III $\Sigma^{-1}$ whitening, and $q_0=0.95$ receipt (Tables 8 and 9) | Saved receipt |
| `h1a_d128.json`, `h1b_d256_quiet.json` | Raw Apple M4 Pro (`Apple9`) parity, 64K accuracy, and paired `ABBA` Metal receipts (Tables 10 and 11) | Saved receipts |
| `phase2_fs4ihr_d128.json`, `phase2_fs4ihr_d256.json`, `receipt.json` | Phase-2 baseline receipts and canonical Track 1 promotion ledger | Saved receipts |

### B. Real-Checkpoint `Qwen3.5-4B`, `Qwen4-35B-A3B`, & `Meta-Llama-3.1-8B` Evaluation + Inline-Fused Cross-Silicon Metal (`artifact/exp_real_kv/`)

| File | Role | Execution Target |
| :--- | :--- | :--- |
| `exp_real_kv/kv_codecs.py` | Exact 32--34 B/key key codecs (`Raw GW`, `Centered GW`, `Carrier+GW`, `RaBitQ248`, `RB2-112`, `Defl240-Q4`, `KeySketchDeflated32B`, and `Composed Carrier+Defl`) | Shared library (`numpy`, `mlx`) |
| `exp_real_kv/fused_carrier_metal.py` | Inline-fused RoPE carrier Metal kernels (`spectral_split` for $D=256$, `phasor_tile4` for $D=128$, explicit `positions[t]` support for rolling/prefix invariance, $\le 1.72\times 10^{-5}$ parity vs.\ FP64 trig) | Apple Silicon GPU (`mlx`) |
| `exp_real_kv/exp1_geometry.py` | Stage-0 real-key geometry extraction (`8K`/`16K`) and `16K` codec shootout for `Qwen3.5-4B` (`8L, D=256`) and `Qwen4-35B-A3B` (`10L, D=256` Main KV + `D=128` Lightning Indexer); also regenerates the omitted `zen_real_16k_*.npz` query/score caches | Apple Silicon GPU (`mlx`) |
| `exp_real_kv/exp1_llama31_8b.py` | Stage-0 real-key geometry (`32L`, `256` KV heads) and `16K` codec shootout for non-`QK-Norm` `Meta-Llama-3.1-8B-Instruct-4bit` (`D=128, D_rot=128`) | Apple Silicon GPU (`mlx`) |
| `exp_real_kv/exp2_live_e2e.py` | Initial single-turn dense-prefill + 3D-slice evaluation harness (archived negative control demonstrating GDN/local-window leakage and the `8.0x` MLX 3D-slicing buffer-copy cliff) | Apple Silicon GPU (`mlx`) |
| `exp_real_kv/exp2_live_leakfree.py` | Leak-free split-prefill RAG `NoLiMa`/`MQAR` evaluation (`zero_mid_control = 0.0%`) with native 4D zero-copy `HT`/`TH` Metal sparse-gather kernels and paired `ABBA` live decode `tok/s` timing (`Qwen3.5-4B` & `Qwen4-35B-A3B`) | Apple Silicon GPU (`mlx`) |
| `exp_real_kv/exp2_llama31_8b_leakfree.py` | Leak-free split-prefill `NoLiMa`/`MQAR` accuracy and live `16K` paired `ABBA` decode throughput for `Meta-Llama-3.1-8B-Instruct-4bit` | Apple Silicon GPU (`mlx`) |
| `exp_real_kv/exp2_qwen4_indexer_and_k1024.py` | Live `Qwen4-35B-A3B` `32 B/block` (`8x`) Lightning Indexer compression shootout + empirical `k=1024` Main-KV evaluation + inline-fused live `ABBA` decode | Apple Silicon GPU (`mlx`) |
| `exp_real_kv/exp3_scaling_and_invariance.py` | Dynamic-state invariance (`Exp 3A`: rolling ring eviction, prefix branching A/B, speculative rollback `K=5, a=2`), standalone `16K--128K` zero-OOM Metal `ABBA` scaling (`Exp 3B`), and `ZenMargin` wild-card (`Exp 3C`) | Apple Silicon GPU / CPU (`mlx`, `numpy`) |
| `exp_real_kv/exp3b_fused_carrier_scaling.py` | Inline-fused `spectral_split` & `phasor_tile4` parity, invariance, `16K--128K` paired `ABBA` Metal scaling, and live `Qwen3.5-4B` fused decode (`M4 Pro` / `Base M5`) | Apple Silicon GPU (`mlx`) |
| `exp_real_kv/run_m5_cross_silicon.py` | Cross-silicon runner orchestrating `16K--128K` zero-OOM `ABBA` scaling and live `Qwen3.5-4B` `8K/16K/32K` fused decode on `Apple10` Base M5 (`24 GiB` UMA) | Apple Silicon GPU (`mlx`) |
| `exp_real_kv/compile_deliverables.py` | Aggregates all `exp1`--`exp3` JSON files into `receipt.json` and `summary_tables.md` | CPU (`python3`) |
| `exp_real_kv/exp1_qwen35_4b.json`, `exp_real_kv/exp1_qwen4_35b.json`, `exp_real_kv/exp1_llama31_8b.json` | Raw Stage-0 real-key geometry and `16K` shootout receipts (Tables 2 and 3) | Saved receipts |
| `exp_real_kv/exp2_qwen35_4b.json` | Raw archived single-turn dense-prefill & 3D-slice negative-control receipt (`KILL` Trap 1 & Trap 2 evidence) | Saved receipt |
| `exp_real_kv/exp2_leakfree_qwen35_4b.json`, `exp_real_kv/exp2_leakfree_qwen4_35b.json`, `exp_real_kv/exp2_llama31_8b_leakfree.json`, `exp_real_kv/exp2_qwen4_indexer_and_k1024.json` | Raw leak-free split-prefill `NoLiMa`/`MQAR` accuracy, live `32 B/block` Indexer, empirical `k=1024`, and live `ABBA` decode `tok/s` receipts (Tables 4 and 5) | Saved receipts |
| `exp_real_kv/exp3a_invariance.json`, `exp_real_kv/exp3b_scaling_16k_128k.json`, `exp_real_kv/exp3b_fused_carrier_scaling.json`, `exp_real_kv/exp3b_m5_apple10_receipt.json`, `exp_real_kv/exp3c_zen_margin.json` | Raw dynamic-state invariance (`0.0` drift), cross-silicon `16K--128K` zero-OOM scaling (Table 6), and offline `ZenMargin` correlation receipts (Table 12) | Saved receipts |
| `exp_real_kv/fused_tile_topk_metal.py`, `exp_real_kv/exp4c_fused_tile_topk_bench.py`, `exp_real_kv/stage0_tile_topk_parity.json`, `exp_real_kv/exp4c_fused_tile_topk_m4.json`, `exp_real_kv/exp4c_fused_tile_topk_m5.json` | Argpartition-free `Hist11Exact` / `Hist11Direct` Metal kernels, Stage-0 clustered-needle audit, and M4 Pro + Base M5 `16K--128K` + live `32K` `Qwen3.5-4B` receipts (Tables 5 and 6) | Apple Silicon GPU (`mlx`) & receipts |
| `exp_real_kv/exp4a_query_weighted_e0.json` | Corollary 1.1 causal query-weighted optimal deflation axis $e_0^\star$ `8/8` real-stream shootout receipt (Table 3) | Saved receipt |
| `exp_real_kv/fused_indexer_metal.py`, `exp_real_kv/qsa_zero_copy_gather_metal.py`, `exp_real_kv/fused_indexer_metal_receipt.json`, `exp_real_kv/exp4b_stage0_probe_0401.json`, `exp_real_kv/exp4b_indexer_jensen_and_fs_yuek.json`, `exp_real_kv/exp4b_clean_abba_16k_32k.json` | Single-launch `32 B/block` QSA Indexer + register-only Jensen-debiased `ReLU` (including the 40-pair Stage-0 $\sigma$-calibration forensic probe) + 4D zero-copy block gather Metal kernels and live `16K--32K` `Qwen4-35B` receipts (Tables 4--6) | Apple Silicon GPU (`mlx`) & receipts |
| `exp_real_kv/fused_carrier_llama64_metal.py`, `exp_real_kv/exp4e_am7h_llama64_bench.py`, `exp_real_kv/exp4e_am7h_llama64_m5.json` | 64-pair full-RoPE `Llama-3.1` inline `spectral_split` Metal kernel and Base M5 `16K--128K` receipt (Table 6) | Apple Silicon GPU (`mlx`) & receipt |
| `exp_real_kv/exp4d_zenmargin_wildcard.py`, `exp_real_kv/exp4d_zenmargin_accuracy_wildcard.json`, `exp_real_kv/exp4f_vpack_cone_screen.py`, `exp_real_kv/exp4f_vpack_cone_screen.json` | Honest negative-boundary harnesses & receipts: live 32-case `Llama-3.1-8B` `ZenMargin` refutation and L2-normalized dense embedding cone screen (§6) | Apple Silicon GPU / CPU & receipts |
| `exp_real_kv/receipt.json`, `exp_real_kv/summary_tables.md` | Canonical aggregated real-checkpoint JSON receipt and human-readable Markdown summary | Saved receipts |

> **Omitted Large Binary Caches:** The two intermediate NumPy dumps `zen_real_16k_qwen35_4b.npz` (`45.8 MB`) and `zen_real_16k_qwen4_35b.npz` (`57.6 MB`) are omitted from `artifact/exp_real_kv/` to keep the verification package lightweight. Re-running `exp1_geometry.py` (with `--model qwen35_4b` and `--model qwen4_35b`) regenerates both `.npz` files directly from the checkpoints for `exp3_scaling_and_invariance.py --part zen_margin`.

---

## 2. Reproduction Commands

### A. CPU-Only Mathematical & 64K--128K Simulation Verification

```bash
cd artifact/
python3 sanity_probe.py
python3 symbolic_verify.py
python3 benchmark_64k_128k.py
python3 fable_adjudication_probe.py
python3 fable_followup_verify.py
python3 verify_generalizations.py
```

### B. Apple Silicon Metal Micro-Kernel & Real-Checkpoint Verification (Requires Apple Silicon GPU + MLX)

> **GPU Lock Note:** GPU scripts acquire an exclusive `fcntl.flock(LOCK_EX)` on `/tmp/m4_gpu_validation.lock` strictly around GPU execution windows. Set `FAST_SILICON_ROOT` if your checkout path differs from the default.

```bash
cd artifact/
python3 h1_fs4ihr_deflated.py --part h1a_d128 --out h1a_d128_repro.json
FAST_SILICON_ROOT=/path/to/fast-silicon python3 h1_fs4ihr_deflated.py --part h1b_d256 --out h1b_d256_repro.json

# Real-checkpoint experiments (requires local Qwen3.5-4B, Qwen4-35B-A3B, and Meta-Llama-3.1-8B-Instruct-4bit checkpoints)
cd exp_real_kv/
python3 exp1_geometry.py --model qwen35_4b --out exp1_qwen35_4b_repro.json
python3 exp1_geometry.py --model qwen4_35b --out exp1_qwen4_35b_repro.json
python3 exp1_llama31_8b.py --out exp1_llama31_8b_repro.json
python3 exp2_live_leakfree.py --model qwen35_4b --lengths 8192,16384,32768 --out exp2_leakfree_qwen35_4b_repro.json
python3 exp2_live_leakfree.py --model qwen4_35b --lengths 8192,16384 --out exp2_leakfree_qwen4_35b_repro.json
python3 exp2_llama31_8b_leakfree.py --out exp2_llama31_8b_leakfree_repro.json
python3 exp2_qwen4_indexer_and_k1024.py --out exp2_qwen4_indexer_and_k1024_repro.json
python3 exp3_scaling_and_invariance.py --part invariance --out exp3a_invariance_repro.json
python3 exp3_scaling_and_invariance.py --part scaling --out exp3b_scaling_16k_128k_repro.json
python3 exp3b_fused_carrier_scaling.py --out exp3b_fused_carrier_scaling_repro.json
python3 exp3_scaling_and_invariance.py --part zen_margin --out exp3c_zen_margin_repro.json
python3 exp4c_fused_tile_topk_bench.py --out exp4c_fused_tile_topk_repro.json
python3 fused_indexer_metal.py
python3 exp4e_am7h_llama64_bench.py --out exp4e_am7h_llama64_repro.json
python3 exp4d_zenmargin_wildcard.py --out exp4d_zenmargin_repro.json
python3 exp4f_vpack_cone_screen.py --out exp4f_vpack_cone_repro.json
```

### C. LaTeX Verification

From the parent directory (`03-keys-arent-spheres/`):

```bash
python3 lint_latex.py --require-merged
```
