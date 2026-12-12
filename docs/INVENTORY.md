# `Full Silicon` (`full-silicon`) Architecture, Kernel, Codec & Settings Inventory

Ground-truth, code-verified catalog of shipped architectural designs, custom Metal / NAX / C++17 SIMD / ANE kernels, quantization & cache codecs, CLI surfaces, environment variables, and hardware auto-triggers across all 11 packages in `Full Silicon` (`full-silicon`).

## Monorepo Package, CLI & Skill Index

| Package | Role | CLI Entrypoints (`pyproject.toml`) | Platform Scope |
| --- | --- | --- | --- |
| `packages/fast-shared` | Shared MLX/Metal 4/Core ML/ANE runtime, cross-platform C++17 SIMD retrieval/BM25/LoomKV/PLE/MESC/RHT-128 kernels, lattice/trellis/KV codecs, AGX spill guard, Parity Gate v2, unified multi-protocol servers (OpenAI, Responses, Anthropic, Batches, Ollama), ETL, eval, canonical repo skills | `full-silicon`, `full-silicon-serve`, `full-silicon-hw-check`, `full-silicon-bench`, `full-silicon-probe`, `full-silicon-audit` *(legacy aliases: `fast-silicon-*`)*, `fast-bench-check`, `fast-ir-guard`, `fast-hutchinson-kkt`, `fast-gpu-queue` *(plus repo scripts `scripts/spill_guard.py`, `scripts/bench_vpack_peers.py`, `scripts/benchmark_outcomes.py`)* | macOS Apple Silicon (CPU retrieval/eval/codecs also Linux `x86_64`/`ARM64`) |
| `packages/fast-worker` | Pure-stdlib multi-machine hardware-aware job queue, coordinator & fair-share scheduler | `fast-worker` | macOS Apple Silicon + Linux `x86_64`/`ARM64` (zero third-party deps) |
| `packages/fast-bge-small` | `BGE-small-en-v1.5` dense embedder (GPU + ANE + FP32 AMX CPU) | `bge-small` | macOS Apple Silicon + portable C++17 CPU |
| `packages/fast-embeddinggemma-2` | `EmbeddingGemma-2` multimodal/text embedder (GPU + ANE + opt-in CPU-SME) | `embeddinggemma-2` | macOS Apple Silicon + portable Q8_0 CPU |
| `packages/fast-pplx` | `pplx-embed-v2-context-0.6b` hybrid GDN+Attention contextual & visual embedder | `fast-pplx`, `pplx-embed` | macOS Apple Silicon |
| `packages/fast-decision-models` | `Laya-Typed-421M`, `Kev-0.8B`/`4B`, `GenRM`, `Skywork-Reward`, routers & cascades | `decision-models` | macOS Apple Silicon (routers/calibration pure CPU) |
| `packages/fast-ocr` | 3-tier native PDF / Apple Vision ANE / Qwen3.5 VLM (`OvisOCR3`/`OvisOCR2`) OCR | `fast-ocr` | macOS Apple Silicon |
| `packages/fast-gemma4` | Gemma-4 (`E2B`/`E4B`/`12B`/`26B-A4B`/`31B`) LLM/VLM/MoE + ANE prefix + LoRA | `gemma4` | macOS Apple Silicon |
| `packages/fast-qwen3` | Qwen3.5 & Qwen3.6 (`0.8B`..`35B-A3B`) hybrid GDN+Attention/MoE + multimodal + Suffix->MTP | `fast-qwen3` | macOS Apple Silicon |
| `packages/fast-qwen4` | Qwen4 (`35B-A3B` HyperConnections + QSA + PLE + GDN + MoE + MTP + Vision) | `fast-qwen4` | macOS Apple Silicon |
| `packages/fast-gpt-oss` | `openai/gpt-oss-20b` bare-metal Metal 4 / NAX `MXFP4` + Hydragen v2 + SWA-128 | `gpt-oss` | macOS Apple Silicon |

**Canonical In-Repo Agent Skills (`packages/fast-shared/skills/`, exposed via `.agents/skills/` and bundled in `.claude-plugin/plugin.json` & `.codex-plugin/plugin.json`):**
- `apple-silicon-ml-optimizer`: M4 (`Apple9`) & M5+ (`Apple10`/NAX) hardware rooflines, Metal 4 MPP, MLX/ANE/Core AI/CPU-SME optimization, OCR/VLM playbooks, `fast-worker` scheduling, `fast-spill-guard` shrink-only ratchets, and empirical `dead-ends-registry.md`.
- `frontier-ml-architect`: First-principles ML architecture analysis, sequence mixers, quantization geometry, RLVR/test-time scaling, and `assumption-inversions-and-dead-ends.md`.
- `frontier-math-prover`: Formal Lean 4 theorem proving, `sorry` completion, soundness/vacuity audits, computer-assisted zero-float certificates, and publication-grade manuscript workflows.

---

## 1. `packages/fast-shared`

### 1.1 Architectural Subsystems

| Subsystem | Module(s) | Shipped Design |
| --- | --- | --- |
| **Silicon Policy, Memory Governor & Worktree Paths** | `hw_check.py`, `runtime_lessons.py`, `roofline.py`, `agx_telemetry.py`, `bench.py`, `paths.py` | 6-chip M4 (`Apple9`) & M5 (`Apple10`/NAX) capability matrix (`SUPPORTED_APPLE_SILICON_PROFILES`), `DynamicSiliconPolicy` + `DynamicExecutionPlan`, `LiveMemoryGovernor` (Darwin Mach VM pressure & slot/cache shedding), `FourBucketMemoryProbe` + `AneDaemonMemoryProbe` (`RUSAGE_INFO_V6`), `DeviceMemoryGuard` (`0.98 * recommended`), zero-sudo `AgxTelemetryWindow` (`AGXAccelerator` + `libIOReport`), `gpu_dvfs_prewarm`, `interleaved_abba`, `optional_locked_swap_window`, `F_NOCACHE` file I/O helpers (`nocache_open`, `set_fd_nocache`), `pack_sequences_ffd`/`pack_encoder_batches`, and git-worktree-aware artifact resolution (`resolve_git_worktree_primary_root`, `artifact_completeness_score`, `resolve_home_dir`). |
| **Static IR, Dtype & AGX Register-Spill Guards** | `ir_dtype_guard.py`, `spill_guard.py`, `scripts/spill_guard.py`, `configs/metal_spill_baseline.json` | `fast-ir-guard` (`make guard`): AST & Core ML MIL Program linter (`check_mlx_source`, `check_coreml_mil_program`, `validate_export_quant_dtypes`) enforcing FP16/BF16 parity, loop-sync/DCE/gather_qmm sorting rules, and ANE MIL hygiene. **`fast-spill-guard`** (`make spill-guard`): pure-CPU `Metal.framework` (`MTLCreateSystemDefaultDevice` + `MTLComputePipelineState` + `MTLBinaryArchive`) AGX Mach-O Field-14 stack-spill + `const device` address-space auditor (zero GPU command buffers, zero GPU lock), AST module-coverage check (`discover_metal_kernel_modules`, `check_registry_coverage`), and strictly monotonic shrink-only ratchet baseline (`evaluate_ratchet`, `check_baseline_update_monotonicity`, `BaselineLoosenError`) locking both `apple9` (`274/290` `0 B` spill) and `apple10` (`284/302` `0 B` spill) budgets. |
| **Prefix Caching (L1 RAM + L2 Disk + RHT-128 StateTier)** | `prefix_tree.py`, `prefix_disk.py`, `_state_codec_neon.py` | Chained SHA-256 `256`-token `PrefixTree` holding KV chunks + hybrid GDN/conv state snapshots with LRU eviction, rolling-window hit-rate circuit breaker, and Anthropic `cache_control` (`5m`/`1h`) pinning budgets. L2 `PrefixDiskStore` (`PFXD0001` `.pfxd`/`.pfxs`) uses 16 KiB-aligned `os.pwritev`/`os.preadv` with `F_NOCACHE`, CRC32 verification, `LoomKV` BF16 compression, and opt-in resting GDN codecs (`statetier_vint8_v1` and calibration-free C++17 NEON `rht128_vint8_g32_fp16` via `RestingStatePacket` / `encode_resting_state`). |
| **Quantized, Deferred-Seal & Batched Sketched KV / QSA** | `kv_quant.py`, `_kv_decode_metal.py`, `kv_sketch.py`, `qsa_indexer_32b.py`, `topk_metal.py` | `QuantizedKVCache` (`O(1)` chunk-allocated `q8`/`q4_quarot` with `HadamardTransformBank` online FWHT-64, optional BF16 `Sink8+Hot32` window, UMA-gated BF16 deferred prefill staging via `should_defer_seal_bf16_kv` / `defer_seal_active` / single-pass `seal_deferred_prefill`, and FP32-score-budgeted `_sdpa_prefill_maybe_qtiled` for Apple9 `D >= 256`); zero-spill (`0 B`) `gqa_tile <= 4` Split-K Metal FlashDecoding; **`B >= 1` batched `SketchKVCache` (`Defl240` `32 B/key`) & `SketchKVCacheD512` (`Defl496-Q4-64B` zero-trig `D=512`)** with zero-copy shared-prefix attach/detach, split prefix + per-slot suffix calibration, batched `Hist11Exact`, inline 32-pair RoPE, and zero-spill threadgroup compaction; `QSAIndexer32BCache` (`8x` compressed `32 B/block` `rb2_112_32b` & `composed_jensen_32b`); and single-launch 1-TG bit-exact `Hist11Exact` Metal Top-K (`topk_metal.py`). |
| **Zero-VRAM LM Heads & Losses** | `cold_head.py`, `chunked_head.py`, `argmax.py` | `SafeTensorMMap` + `HeadRows` + `ColdLMHead` (zero wired RAM fallback rows via mmap/FP8 restore), `UmaCandidateHeadView` (`O(K <= 64)` zero-copy candidate scoring), single-pass `@mx.custom_function` `chunked_ce_loss` / `chunked_forward_kl_loss` / `chunked_dynamic_kl_loss` / `chunked_hutchinson_head_grad`, and 1-pass NaN-safe Metal argmax + online-softmax confidence stats (`gpu_argmax_conf`). |
| **Structured Grammar & Speculative Cascade** | `grammar.py`, `pld_drafter.py`, `suffix_drafter.py`, `mtp_breaker.py` | Pruned-vocab `llguidance` `GrammarHelper` with `WhitespaceGuard`, two-tier `CanonBPEGuard` (`~32 KiB` static bitmask + bounded left-ripple check), `ZeroCloneGaaDSpeculativeVerifier`, `SyncMatcher`, and token-loop detection (`compute_loop_breaker_penalties`, `detect_catastrophic_token_loop`, `is_repeat_loop_abort`). Cursor-tracked `PromptLookupDrafter`; zero-VRAM `<= 4 MiB` `SessionSuffixTree` (`DraftTree` + grammar pruner); hoisted `Suffix -> MTP` cascade primitives (`PendingMtpPair`, `LazyMtpCatchupTracker`, `CascadeRouterState`, `select_dinkelbach_draft_len`, `MOE_C_TGT`); and chip-aware `MtpCircuitBreaker`. |
| **Serving, Multimodal, Rolling SSE, Lifecycle, Multi-Protocol Gateway & ETL** | `server.py`, `rolling_server.py`, `anthropic_api.py`, `responses_api.py`, `batch_api.py`, `ollama_api.py`, `worker_bridge.py`, `gateway.py`, `idle_evict.py`, `pipeline_llm.py`, `parquet_pipeline.py`, `cli_common.py`, `gpu_queue.py`, `worker_hooks.py` | OpenAI `/v1/embeddings`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (`ResponseStore` + `previous_response_id` + typed SSE) + `UnifiedOpenAIServer` + `ChatMicroBatcher` with multimodal `image_url`/data-URL, `allowed_image_roots`, loopback-safe CORS/Origin enforcement, and `max_body_bytes` controls; full Anthropic `/v1/messages` & `/v1/messages/count_tokens` translator with canonical tool hashing & `cache_control` wait-saved telemetry; native **OpenAI `/v1/files` + `/v1/batches` & Anthropic `/v1/messages/batches`** backed by true `generate_batch`/hetero-embed hardware batching and optional `FastWorkerBatchExecutor` (`local`/`fast-worker`/`auto`); **Ollama REST API** (`/`, `/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, NDJSON streaming, `keep_alive`, `format` -> `llguidance`, `501` registry routes); **`full-silicon serve|models|ps|evict|install-service`** (`UnifiedModelGateway` zero-MLX parent daemon + `UmaBudgetCoordinator` LRU cross-model eviction + `FastWorkerQuiescenceGuard` strict-bench respawn block + macOS `launchd` plist generation); `ContinuousStreamingDispatcher` + `SaltAdmissionController` (HTTP `429` + `Retry-After` UMA gating) with slot backends for Gemma-4, Qwen3, Qwen4, GPT-OSS; `SubprocessIdleEngineManager` (killable subprocess group idle auto-eviction, multimodal IPC, & `/v1/lifecycle/evict`); streaming resumable Parquet/JSONL extraction (`extract_parquet`/`extract_jsonl` with `image_col` + deferred retries) and 10M-doc sharded Parquet/Lance embedding backfill (`CorpusBackfillConfig`). |
| **Retrieval, Hybrid Fusion, PoTAS, MESC & Peer Bench** | `retrieval_index.py`, `hybrid_retrieval.py`, `vpack_compressed.py`, `vpack_ivf.py`, `potas.py`, `mesc_pruner.py`, `refspec_bridge.py`, `embeddings.py`, `embedding_rank.py`, `scripts/bench_vpack_peers.py` | `CompactRetrievalIndex` (`INT8`, `MRL+INT8`, `Binary+INT8`, multi-vector `MaxSim`), CSR `BM25Index` (C++ sparse & Block-Max WAND), `HybridRetrievalPipeline` (`RRF` / `TMM+CC` fusion + contextual subchunk `MaxSim` + `LayaRerankFusion` / `GenRMRerankFusion`), opt-in **`PoTAS`** post-hoc tail alignment (`PoTASCalibrator`, `fit_potas_tail_calibration`, `potas_align_and_merge`, `potas_align_and_merge_multi`) for zero-reindex mixed-partition merging, opt-in exact zero-`sqrt` **`MESC`** spherical-cap MaxSim NEON pruner (`MescPrunerIndex`, `evaluate_mesc_gate`), `.vpack v3` mmap compressed containers (`VPackV3MmapHandle`) + sublinear CPU `IVFPQ4DIndex` / `IVFMaxSimIndex`, `MappedEmbedding` zero-copy lookup, `EmbeddingRankReport`/`SpectralRankReport`, and `scripts/bench_vpack_peers.py` (settings validator + head-to-head ABBA vs FAISS, USearch, turbovec, rabitqlib, sqlite-vec). |
| **Conformal Risk, Calibration, Parity Gate v2 & Training** | `croq.py`, `conformal_ltt.py`, `_selective_risk.py`, `extractconf.py`, `self_consistency.py`, `subspace_adapter.py`, `mixed_bit_calibrator.py`, `gptq_mlx_packer.py`, `decontaminate.py`, `reapo_harness.py`, `reapo_suites.py`, `outcome_eval/*` | `CROQ` (`ConformalGrammarRouter`, `OnlineConformalController` PID/DtACI/ACI, `BatchGroupConformalRouter` BatchGCP/BatchMVP); `Pareto-LTT-FST` & `Grid-Holm` cascade calibration (`calibrate_cascade_fwer`); `Split-CRC`/`SCRC-I-DKW`/`SCRC-PAC-RCPS`; `0 ms` CPU `ExtractConf`; progressive test-time `generate_self_consistent` (unbeatable majority, ESC, CITE e-values); `ProudAdapterRuntime` + `MolDisagreementClampedAdapter` (fused zero-materialization register-FP32 `apply_rms_normalize` + exact analytical VJP & fused BF16 `apply_residual_norm_clamp` + `OodEarlyAbortGuard`); `fast-hutchinson-kkt` mixed-bit & MoE Zipf-KKT allocator; sequential MixQuant/QEP GPTQ packer; 13-gram `DecontaminationIndex`; pure-CPU `ReAPOHarness`; zero-LLM-judge `outcome_eval` (6 categories + EOT Two-Gate + batch-invariance-aware **Parity Gate v2** `outcome_eval.parity_gate_v2`: G1 reuse exactness, G2 teacher-forced closeness/near-tie, G3 first-divergence top-k, per-client nonce canary). |
| **Shared Vision & ANE / Core AI Bridges** | `gemma4_vision.py`, `qwen35_vision.py`, `vision_preprocess.py`, `ane_ffn.py`, `coreai_pipeline.py`, `parallel_coreml.py` | `FastGemma4VisionModel` (SigLIP 2D-RoPE ViT + spatial pooler); `FastQwen35VisionModel` (dynamic-res 3D Conv3d->2D GEMM ViT + `2x2` merger + 3D interleaved M-RoPE); `AneFfn` Online-Hadamard W8A8 ANE/Metal `IOSurface` + `MTLSharedEvent` handoff (`native_ane/fast_ane_handoff.mm`, calibration cost model & breaker); Core AI (`.aimodel`) / Core ML (`.mlpackage`) `CoreAI-Opt` export pipeline; `spawn`-only `compile_buckets_parallel`. |

### 1.2 Custom Kernels by Accelerator

#### Metal (`mx.fast.metal_kernel` & Native Metal)

| Kernel / Builder Name | File | Scope (`Apple9` / `Apple10` NAX) | Function |
| --- | --- | --- | --- |
| `fast_shared_kv_flash_dec_d256_k{4,8}_v{4,8}_gt*_sq*_st*_bt*_sh*`, `fast_shared_kv_flash_dec_d128_2tok_*`, `fast_shared_kv_flash_dec_reduce_exp2_d*_sp*_lse*` | `_kv_decode_metal.py` | Apple9 & Apple10 | Zero-dequant, **zero-spill (`0 B` AGX Field-14)** `gqa_tile <= 4` Split-K GQA-sharing FlashDecoding (Phase-Reload / Transpose-Fold) directly on packed `q4`/`q8` KV caches with optional BF16 sink/hot windows. |
| `fast_shared_fwht64_simd_fwd`, `fast_shared_fwht64_simd_inv` | `kv_quant.py` | Apple9 & Apple10 | In-register SIMD-shuffle 64-point Walsh-Hadamard + Rademacher sign transform (`QuaRot`). |
| `fast_shared_splitk_reduce_d*_sp*`, `fast_shared_sparse_gather_4d_{th,ht}_d*_gqa*_sp*`, `fast_shared_sparse_gather_4d_ht_q{4,8}_*`, `fast_shared_sparse_gather_4d_th_qsa_blk_*`, `fast_shared_sparse_gather_4d_th_qsa_batched_b*`, `fast_shared_splitk_reduce_qsa_win_*`, `fast_shared_encode_keys_defl{128,240}[_batched]_*`, `fast_shared_q_prep_defl{128,240}[_batched]_*`, `fast_shared_defl{128,240}[_batched]_*_hist11_*`, `fast_shared_hist11_compact_split[_batched_*]`, `fast_shared_hist11_bnd_finalize`, `fast_shared_q_comp_defl128_llama64_prep_*`, `fast_shared_comp_defl128_llama64_*`, `fast_shared_encode_keys_defl496[_batched]_notrig_gpu`, `fast_shared_q_prep_defl496[_batched]_notrig_*`, `fast_shared_defl496_notrig[_batched]_hist11_*`, `fast_shared_sg4d[_batched]_{bf16,ht_q4,ht_q8,kvi8,vonly}_*` | `kv_sketch.py` | Apple9 & Apple10 | `B=1` & `B>1` batched `32 B/key` (`Defl240`, `Defl128`) and zero-trig `64 B/key` (`Defl496` `D=512`) KV sketch encoders, `Hist11Exact` shortlist scorers, **zero-spill** threadgroup compaction (`hist11_compact_split`, `hist11_bnd_finalize`), inline 32-pair RoPE query prep, and 4D zero-copy sparse/QSA FlashDecoding gather kernels (BF16, `q4`/`q8`, `kvi8`, `vonly`). |
| `fast_shared_hist11_fp16bin_topk_f32_1tg` | `topk_metal.py` | Apple9 & Apple10 | Single-launch 1-threadgroup (`256t`) bit-exact FP16-bin + FP32-key `Hist11Exact` Top-K selector (zero intermediate global buffers, zero host sync). |
| `fast_shared_idx1l_rb2_112[_batched]_*`, `fast_shared_idx1l_comp_*`, `fast_shared_encode_blocks_rb2_112[_batched]_gpu`, `fast_shared_encode_blocks_comp_defl128_*` | `qsa_indexer_32b.py` | Apple9 & Apple10 | Single-launch fused `32 B/block` (`8x`) QSA Lightning Indexer block encoders & scorers (`rb2_112_32b`, `composed_jensen_32b`). |
| `fast_shared_argmax_conf_stats_1pass`, `fast_shared_argmax_nan` | `argmax.py` | Apple9 & Apple10 | Single-pass NaN/Inf-safe argmax + online-softmax log-sum-exp / top-2 margin stats. |
| `fast_qwen3_gdn_decode_shared[_seg][_{fp32,bf16,i8b32,i8ef4}]`, `fast_qwen3_fused_conv_qknorm_gates`, `fast_gdn_replay_ssm_flush*`, `fast_gdn_chunk_wy_prep_c32`, `fast_gdn_chunk_wy_scan_c32_d*` | `gdn_kernels.py` | Apple9 & Apple10 | Threadgroup-staged GDN recurrence decode/prefill (`FP32`/`BF16`/`int8_blk32`/`int8_ef4`), fused Conv1d+SiLU+QKNorm+gates, ReplaySSM flush, and **zero-spill associative Chunkwise WY `C=32`** prefill with algebraic `seg_flags` (`-1000.0f` reset sentinel) & bitwise NaN decay propagation. |
| `fs_rms_normalize_fwd`, `fs_rms_normalize_bwd`, `fs_residual_norm_clamp_fwd`, `fs_residual_norm_clamp_bwd` | `subspace_adapter.py` | Apple9 & Apple10 | Zero-materialization register-FP32 `simd_sum` RMS-normalization + exact analytical VJP (`apply_rms_normalize`) and fused BF16 residual-norm clamp + VJP (`apply_residual_norm_clamp`). |
| `make_mpp_matmul_kernel`, `fs_fused_geglu_H*`, `fs_mpp_mm_bf16_*`, `fs_mpp_fused_geglu_bf16_*` | `metal_mpp.py`, `metal_mpp_bf16.py` | Metal 4 (`macOS >= 26.0` FP16 / `>= 26.1` BF16) | Metal 4 `MPP::matmul2d` FP16/BF16 GEMMs and fused GeGLU linear kernels. |
| `mpp_qx_i8_k64_*`, `mpp_w{4,8}a8_i5a_gemm_*`, `mpp_w{4,8}a8_gemm_*` | `metal_mpp_int8.py` | **Apple10+ NAX only** | `MPP::matmul2d` dynamic INT8-activation (`W4A8` default-eligible, `W8A8` opt-in) quantized prefill GEMMs (`group_size=64`). |
| `g4_multi_qmv_*`, `g4_multi_qmv356[_st]_*`, `g4_multi_gemv_*` | `exact_linear_kernels.py` | Apple9 & Apple10 | Exact per-row BF16 multi-row QMV/GEMV (`fast_stream`, `plain_stream`, `plain` — `72/72` variants `0 B` spill & `const_device`-clean on Apple9 & Apple10) for short speculative verify windows (`0` ULP drift vs `B=1`). |
| `fs_moe_qmv_u{3,4}_*`, `fs_moe_gu_{swiglu,geglu}_u{3,4}_*`, `fs_moe_qmv_mix_*`, `fs_moe_gu_{swiglu,geglu}_mix_*` | `moe_qmv_metal.py` | Apple9 & Apple10 | Zero-SRAM `VPT=16` shift-free `Q3_g64`/`Q4_g64` uniform & mixed-bit (`Q4|Q3`) MoE QMV + fused Gate/Up activation. |
| `moe_gate_logits_fp32` (`render_moe_gate_logits_fp32_source`) | `moe_router_metal.py` | Apple9 & Apple10 | Strictly `0.0` ULP batch-invariant FP32 MoE router gate projection. |
| `l5_rht{block}_*`, `l5_enc_*`, `l5_bsep_[lut_]*`, `l5_bsep_mt_[lut_]*`, `l5_nax_mpp_*`, `l5_*_nt_*`, `l5_*_mma_*`, `l5_grp_reg_*`, `l5_grp_lut_*` | `l5_metal.py` | Apple9 (`simdgroup` MMA) + **Apple10 NAX** (`l5_nax_mpp_*`, `l5_*_nt_*`) | `L_5` (BW32) GPU encoder, RHT-4096, zero-spill `B_sep` QMV/MT-LUT, `B=8` sparse-fix zero-spill `8.5 KiB` integer MT-LUT (`l5_grp_lut_*`) & scalar (`l5_grp_reg_*`) grouped MoE, and dense/grouped MMA/NAX prefill. |
| `l5_d8_enc_{3,4}bpw_*`, `l5_d8_{3,4}bpw_lut_qmv_kl2_rn1*`, `l5_d8_{3,4}bpw_mt_lut_bm*`, `l5_d8_{3,4}bpw_exact_f32_qmv`, `l5_d8_{3,4}bpw_hm_mma_bm*`, **`l5_d8_{3,4}bpw_naxtile_bm*_bn*_w*x*_sk*`** | `l5_d8.py` | Apple9 (`simdgroup` MMA) + **Apple10 NAX** (`l5_d8_*_naxtile_*`) | Half-Major v2 `L_5/d D_8^4` single-pass GPU `Q_D8` encoder, zero-spill `M=1` & `M=2..4` integer activation-LUT decode (`4.25 KiB` double-buffered), exact FP32 QMV, Apple9 `BK=32` MMA, and **zero-spill Apple10 Metal 4 `MPP::matmul2d` zero-`tg_x` `BK=64` `NAXTile` (`Ws[BNx72]`) prefill** (`2.37x–4.41x` vs Apple9 MMA across `BM in {16, 32, 64, 128}`). |
| `e8_fwht64_*`, `e8_quantize_3b_g64`, `e8_gather_qmm_b*`, `e8_gather_qmm_cl1152_*`, `e8_sorted_tiles_*`, `e8_nax_mpp_*`, `e8_naxtile_*`, `e8_grp_mma_*`, `e8_grp_reg_*`, `e8_fused_swiglu_fwht64_*` | `e8_lattice.py` | Apple9 (`simdgroup`) + **Apple10 NAX** (`e8_nax_mpp_*`, `e8_naxtile_*`) | Algebraic `E_8` lattice quantization, zero-spill decode QMV & CL1152 companding (`0 B` across `bf16`/`fp16`/`fp32`), fused SwiGLU+FWHT64, unified `RN=2` binary16 `half4` decode-once zero-spill sparse grouped MoE (`24/24` M4 Pro & `26/26` Base M5 `0 B` spill, `ConstDev: ok`), and grouped MMA/NAX prefill. |
| `e8_weighted_cvp_*`, `e8_2b_wc1_c_weighted_cvp_g64`, `l5_r4_weighted_cvp_*`, `l5_r*_wcvp_dg*` | `weighted_cvp.py` | Apple9 & Apple10 | Diagonal-`H_ii` weighted CVP GPU quantizers for `E_8` and `L_5` (dual-grid / subgain support; paired with vectorized L0-ordered CPU CVP). |
| `xort_g128_qmv_l{12,14,16}_*`, `xort_g128_dequant_l{12,14,16}_*`, `xort_viterbi_g128_l{12,14,16}` | `xor_trellis_metal.py` | Apple9 & Apple10 | Bit-sliced `2.250 bpw` XOR-Trellis (`xort_g128`) QMV decode, BF16 prefill dequant, and GPU Viterbi encoder (`L in {12, 14, 16}`). |
| `vpack_v3_l5_r4_*`, `vpack_v3_q_fwht_pack_*`, `vpack_v3_gw1b_{4bq,1bq}_*`, `vpack_v3_pq4d_c16_*`, `vpack_v3_e8_2b_*`, `vpack_l5_r4_f4_sk*`, `vpack_v3_fp16_{maxsim,dense}_rerank_*` | `vpack_compressed.py` | Apple9 & Apple10 | `.vpack v3` GPU compressed-domain encoders, dense & MaxSim scorers (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`), and FP16 rerankers. |
| `fs_probe_stream_read_u4`, `fs_probe_stream_copy_u4`, `fs_probe_mpp_64x64_*` | `roofline.py` | Apple9 & Apple10 (MPP on Metal 4) | Empirical DRAM bandwidth (with SLC rotation) and GEMM ceiling roofline probes. |

#### Cross-Platform C++17 SIMD & Native ANE

| Library / Header | File | Target ISAs / Accelerators | Function |
| --- | --- | --- | --- |
| `cpu_retrieval`, `cpu_bm25`, `cpu_loomkv`, `cpu_ple_fast` | `cpu_kernels.py` | `neon_i8mm`, `neon`, `avx512`, `avx512_vnni`, `avx512_bw`, `avx2_vnni`, `avx2`, `sse42`, `portable_cpp`, `numpy` (multi-ISA x86 dispatch via `X86_MULTI_ISA_TIERS`) | JIT-compiled C++17 dense/MaxSim retrieval (`INT8`, `Binary`, `GW1B` 1b/4b, `PQ4D_c16` FastScan, RHT), CSR BM25 + Block-Max WAND, `LoomKV` BF16 `EXP8`/`HIBYTE` lossless codec, and 4-way LRU PLE cache probe/insert + `Q4_g32 -> BF16` unpack. |
| `mesc_pruner` (`maxsim_cap_neon_v3.cpp` clean-room port) | `mesc_pruner.py` | ARM64 NEON + portable C++17 | Opt-in exact zero-`sqrt` MESC spherical-cap MaxSim pruner with per-doc INT8 centroids and fail-closed auto-gate. |
| `state_codec_neon` (`rht128_vint8_g32_fp16`) | `_state_codec_neon.py` | ARM64 NEON + portable C++17 + NumPy fallback | Calibration-free SplitMix64 `+/-1` Rademacher + 7-stage butterfly FWHT-128 + g32 INT8/FP16 resting GDN recurrent state codec. |
| `eg2_cpu_query` | `eg2_cpu_query.py` | Multi-ISA C++17 (`Q8_0` tiled + Accelerate AMX / NEON / AVX2 / AVX-512) | Standalone CPU query encoder for EmbeddingGemma-2 and L-layer asymmetric students. |
| `libfast_ane_handoff.dylib` | `native_ane/fast_ane_handoff.{h,mm}` | macOS private `_ANEClient` + `IOSurface` + `MTLSharedEvent` + Metal | Zero-copy Metal `rotate_pack -> ANE MIL segment(s) -> Metal join` W8A8 FFN handoff (`AneFfn`). |
| `fast_shared_apple.hpp`, `fast_shared_coreml.hpp` | `include/fast_shared_*.hpp` | Apple Accelerate (`vDSP`) + Core ML (`MLMultiArray`) | Shared native C++/ObjC++ headers for L2 normalization, `ComputeMode` resolution, and dense/strided 4D FP16 `MLMultiArray` copies. |

### 1.3 Codecs & Precision Formats

- **Retrieval `.vpack v3` (`vpack_compressed.py`, `vpack_ivf.py`)**: `gw1b_fwht` (1-bit FWHT + 1b/4b query planes), `pq4d_c16` (4D PQ 16-centroid FastScan + sublinear `IVFPQ4DIndex` / `IVFMaxSimIndex`), `e8_2b` (2-bit E8 lattice), `l5_r4` (4-bit `L_5` with companding `none` / `dg_55_75` / `dg_65_75`), plus optional `.fp16` mmap rerank sidecar; legacy `CompactRetrievalIndex` (`INT8`, `MRL+INT8`, `Binary+INT8`, `MaxSim`).
- **Weight Lattice / Trellis / Affine Codecs**:
  - `L_5` (`l5_lattice.py`, `l5_metal.py`, `l5_io.py`): Barnes-Wall `BW32` fused-g64 bit-planed (`l5_box_g64`, `box_bits in {3, 4, 5}`, optional subgain & dual-grid, transforms `fwht64` / `rht4096` / `none`, 5-stage bitwise ANF `deg >= 3` membership `is_in_l5_int`, vectorized L0-ordered weighted CPU CVP). `L5ExpertProjection` automatically downgrades `fwht128 -> fwht64` when paired with `l5_box_g64` MoE layers.
  - `L_5 / d D_8^4` (`l5_d8.py`): Half-Major v2 `l5_d8_g128_4bpw` (`4.0 bpw`, `64 B / 128w`) & `l5_d8_g128_3bpw` (`3.0 bpw`, `48 B / 128w`), group-128 Voronoi shaping mod `D_8^4`, single-pass Metal GPU `Q_D8` encoder (`quantize_l5_d8_g128_metal`), bit-parallel LUT decoder, and `K % 128 == 0` fallback (`resolve_l5_codec_for_k`).
  - `E_8` (`e8_lattice.py`): Conway-Sloane algebraic E8 (`bits=2,3`, `compand_mode in {"none", "wc1_c"}`, `CL1152` variant, transforms `fwht64` / `none`).
  - `XOR-Trellis` (`xor_trellis_metal.py`, `xort_io.py`): `xort_g128_v1`, exact `2.250 bpw` (`36 B / 128w` = `32 B` payload + `4 B` `[bnd:14 | f16_scale:16]`), trellis depths `L in {12, 14, 16}`, LUT modes `auto`/`dev_h2`/`tg_h2`.
  - **Affine GPTQ / Mixed-Bit (`gptq_mlx_packer.py`, `mixed_bit_calibrator.py`)**: MLX `uint32` packed `3/4/6/8`-bit `group_size=64` with FP16/BF16 scales, MixQuant/QEP sequential calibration, Hutchinson KKT (`target_bpw=3.25`), and MoE Zipf-KKT hot/cold allocation.
- **KV, GDN & Disk Cache Formats**:
  - KV: `bf16`, `q8` (`8-bit g64` affine), `q4_quarot` (`4-bit g64` + online FWHT-64 + optional BF16 `Sink8+Hot32` window + UMA-gated deferred BF16 prefill staging), `Defl240` (`32 B/key`, `B >= 1`), `Defl496-Q4-64B` (`64 B/key` `D=512`, `B >= 1`), `QSAIndexer32B` (`32 B/block`).
  - GDN Recurrent State (`gdn_kernels.py`, `prefix_tree.py`): `fp32`, `bf16`, `int8_blk32` (block-32 INT8), `int8_ef4` (block-32 INT8 + 4-bit error feedback; Layer-0 forced FP32 via `gdn_layer_state_mode`).
  - Disk & Resting Prefix Snapshots (`prefix_disk.py`, `_state_codec_neon.py`): `PFXD0001` `.pfxd`/`.pfxs` with `loomkv_exp8_v1` (lossless BF16 exponent-8 stream, slabs `>= 1 MiB`) and opt-in resting GDN codecs `statetier_vint8_v1` and `rht128_vint8_g32_fp16` (`snapshot_codec="auto"` resolves to `"none"`).

### 1.4 Public Settings, CLI, Env Vars & Hardware Auto-Triggers

- **Wired UMA Ceiling (`runtime_lessons.py`)**: Hard cap `<= 0.80` host RAM (`WIRED_MEMORY_CEILING_FRACTION=0.80`); `recommended_safe_wired_limit_bytes` sets `min(rec_max, 0.72 * host)` at `<= 24 GiB`, `min(rec_max, 0.75 * host)` at `>= 48 GiB`, linearly interpolated between `24` and `48 GiB` (`0.735` at `36 GiB`).
- **`PrefixTree` & Disk Store (`prefix_tree.py`, `prefix_disk.py`)**: RAM budget `128 MiB` (`<= 24 GiB`), `256 MiB` (`<= 36 GiB`), `512 MiB` (`>= 48 GiB`); disk defaults `2 GiB` budget, `min_disk_tokens=2048`, `admission_min_hits=2`, `io_chunk_bytes=8 MiB`, `bf16_codec="auto"` (`loomkv` for BF16 `>= 1 MiB`), `snapshot_codec="auto"` (`"none"` default; `"statetier_vint8"` and `"rht128_vint8_g32_fp16"` opt-in).
- **GDN State & Chunkwise WY (`gdn_kernels.py`)**: `resolve_gdn_state_mode("auto")` returns `int8_ef4` when Metal is active, `dk % 32 == 0`, and (`batch_size >= 8` OR (`host_gb <= 28.0` and `batch_size >= 4`)); otherwise `fp32`. `gdn_chunkwise_wy_should_auto` stays strictly **fail-closed (`False`)** on both `Apple9` and `Apple10` (after 117-config Base M5 sweep showed `0.56x–0.85x` vs `GdnDecodeShared`); explicit opt-in via `chunkwise_wy="on"` or `FAST_SILICON_GDN_CHUNKWISE_WY=1` (alias `FAST_SILICON_GDN_WY=1`). `ReplaySSM` caps window to `W=8` at `b_slots >= 16` (`W=16` below).
- **Deferred BF16 KV Seal (`kv_quant.py`)**: `should_defer_seal_bf16_kv` uses a zero-subprocess UMA headroom estimator (`2.5x` headroom gate); disable via `FAST_SILICON_DISABLE_KV_DEFER_SEAL=1`.
- **`Hist11Exact` Metal Top-K (`topk_metal.py`)**: `should_use_hist11_topk_metal` activates on batched prefill (`T >= 64, N >= 2048`) and large batched decode (`B >= 16, N >= 8192`), leaving `T=1, B=1` untouched.
- **Speculative / MTP & Dinkelbach Cascade (`runtime_lessons.py`, `mtp_breaker.py`, `suffix_drafter.py`)**: `profile="backfill"` disables MTP; `B=1` enables MTP (`draft_k=3` grammar, `4` free-text); `2 <= B <= 4` allows `draft_k=2` on `Apple9` only, disabled on `Apple10` NAX; `B >= 5` always off. `MtpCircuitBreaker` thresholds: Apple10 `1.75` (grammar) / `1.90`–`2.15` (free), Apple9 `1.55` (grammar) / `1.65`–`1.80` (free). `select_dinkelbach_draft_len` defaults to `MOE_C_TGT`, `max_w=3` (`MOE_SUFFIX_MAX_DRAFT_K`), `MOE_SUFFIX_MIN_MATCH_LEN=3`, `MOE_CPU_SUFFIX_COST=0.002`.
- **Lattice Dispatch (`l5_d8.py`, `l5_metal.py`, `e8_lattice.py`)**: `l5_d8_qmm` routes `M=1` to `l5_d8_*_lut_qmv`, `M=2..4` (BF16/FP16) to zero-spill `mt_lut`, and `M >= tiled_min_tokens` to Apple10 `NAXTile` (`backend="auto"` on Apple10 BF16/FP16; explicit `backend="nax"` fails closed on non-Apple10) or Apple9 `simdgroup` MMA. Sparse MoE grouped thresholds: `DEFAULT_L5_DIRECT_BYPASS_MAX_AVG=2.0` (`0.5` for LUT), `DEFAULT_L5_SIMDGROUP_MMA_MIN_AVG=5.0`; `DEFAULT_E8_DIRECT_BYPASS_MAX_AVG=2.0`, `DEFAULT_E8_SIMDGROUP_MMA_MIN_AVG=5.0`.
- **Apple10 NAX MPP INT8 (`metal_mpp_int8.py`)**: `W4A8` auto-enabled on `Apple10` for `affine g64`, `K,N >= 1536` (`% 64 == 0`), `K*N >= 8M`, `M >= 32` (`N >= 12288` or `N>=5120`/`K>=4096`), `M in [32,128]` or `>= 512` (`K >= 6144`), else `M >= 256`/`512`. `W8A8` strictly opt-in (`FAST_SILICON_MPP_W8A8=1` or `allow_w8a8=True`, `K*N >= 8M`, `M >= 32`).
- **MoE QMV Metal (`moe_qmv_metal.py`)**: `affine g64 BF16`, `bits in {3, 4, (4,3)}`, `K % 64 == 0`, `N % 32 == 0`, `m_tasks <= max_m`, `!exact` (disabled by `FAST_SILICON_DISABLE_MOE_QMV_METAL=1`).
- **Rolling SSE Concurrency (`rolling_server.py`)**: `256E` MoE default `2` (cap `4`) on `<= 24.5 GiB`, default `4` (cap `8`) on `48+ GiB`; Hybrid GDN/MoE default `4` (cap `4` on `24 GiB`, `8` on `48+ GiB`); Dense Gemma-4 default `8` (cap `8` on `24 GiB`, `16` on `48+ GiB`). `SaltAdmissionController` returns HTTP `429` + `Retry-After` on overload/low free UMA.
- **Guard & Eval CLIs**:
  - `scripts/spill_guard.py`: `--strict`, `--baseline`, `--update-baseline`, `--allow-loosen --loosen-reason`, `--packages`, `--modules`, `--jobs`, `--json-out`, `--skip-ast-check`, `-v`.
  - `scripts/benchmark_outcomes.py`: `run`, `compare`, `parity-gate-v2` (fail-closed exit `1` on G1/G2/G3/nonce failure; `DEFAULT_TAU_LOGIT=1.5`, `DEFAULT_TAU_MARGIN=0.75`).
  - `scripts/bench_vpack_peers.py`: `validate`, `prepare`, `run-vpack`, `run-peers`, `abba`, `report`, `setup-peer-venv`.
- **Key Env Vars**: `FAST_ARTIFACTS_ROOT`, `FAST_SILICON_CPU_BACKEND`, `FAST_SILICON_CPU_ONLY`, `FAST_SILICON_MULTI_ISA`, `FAST_SILICON_AVOID_SKYLAKE_AVX512`, `FAST_SILICON_DISABLE_NEON_INDEX`, `FAST_SILICON_CXX`, `FAST_SILICON_CACHE_DIR`, `FAST_SHARED_MESC_CACHE_DIR`, `FAST_SHARED_STATE_CODEC_CACHE_DIR`, `FAST_SILICON_DISABLE_KV_DECODE_METAL`, `FAST_SILICON_DISABLE_KV_DEFER_SEAL`, `FAST_SILICON_DISABLE_KV_DEQUANT_EVAL`, `FAST_SILICON_DISABLE_ZERO_COPY_GATHER`, `FAST_SILICON_DISABLE_MOE_QMV_METAL`, `FAST_SILICON_MOE_QMV_B1`, `FAST_SILICON_GDN_CHUNKWISE_WY`, `FAST_SILICON_GDN_WY`, `FAST_SILICON_MPP_W8A8`, `FAST_SILICON_ALLOW_QUANTIZED_ROUTER`, `FAST_SILICON_STRICT_ROUTER_DTYPE`, `FAST_SILICON_NO_HW_WARN`, `FAST_SILICON_GPU_LOCK_PATH`, `FAST_SILICON_GPU_LOCK_HELD`, `FAST_SILICON_GPU_LOCK_HELD_PATH`, `FAST_SILICON_OUTCOME_CACHE`, `FAST_SILICON_OUTCOME_LOCKFILE`, `FAST_SILICON_EXTERNAL_EVAL_JSONL`, `FAST_EMBED_EG2_AMX`, `FAST_SILICON_EG2_CPU_BACKEND`, `FAST_WORKER_DELEGATE`, `FAST_WORKER_DVFS_PREWARM`, `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`, `MLX_METAL_NO_NAX`, `MLX_ENABLE_TF32`, `USE_OS_COREAI`.

---

## 2. `packages/fast-worker`

### 2.1 Architecture

Pure-Python stdlib (zero MLX/NumPy/third-party deps, `< 10 ms` import) multi-machine coordinator + pull-based agent job queue (`packages/fast-worker/src/fast_worker/`):
- **Coordinator, WAL Store & Safe Reload (`coordinator.py`, `store.py`, `protocol.py`, `client.py`, `models.py`)**: HTTP/JSON `/v1/*` daemon (`127.0.0.1:7842` default; fail-closed bearer token auth required for non-loopback binds), SQLite WAL persistence for jobs/queues/nodes/owners/fencing leases/DAG dependencies, byte-offset streaming log hub (`50 MiB`/job, `1 GiB` total default, `14d` retention), background stale-node/lease reaper, and race-safe loopback auto-start on single-machine `run`/`submit` (`status` is strictly read-only). Stamps a startup `compute_code_fingerprint` across coordinator & agents, warns CLI callers when running against a stale daemon, and supports `fast-worker restart --when-idle` (exposing `pending_restart_when_idle`, `restart_remaining_timeout_sec`, `restart_waiting_job_ids`, `coordinator_draining_for_restart` in scheduler WHY, and a `Coordinator Notice` banner in `status --why`).
- **Scheduler, Fair-Share & Preemption (`scheduler.py`)**: `BoPFAgedSJFPolicy` combining Bounded-Priority-First (`bopf_max_jumps=4`), non-clamping hyperbolic Aged-SJF (`aging_half_life_sec=600.0`), **per-owner priority offset & weighted fair-share ranking** (`priority_offset=0`, `weight=1.0`) with **cooperative preemption** (`preempt`, `--preemptible`, `--preempt-margin`, `--requeue`), **PhaseGate/FusionML co-execution** (`coexec_cpu_during_gpu_decode=0`, `coexec_cpu_during_gpu_prefill=2`, `coexec_ane_light_during_gpu=1` for `<= 1.0 GiB`), dynamic `mem_heavy` concurrency honoring `queue.max_concurrent` (gated by UMA & CPU-core caps rather than a hardcoded single-slot block), and DRFH + thermal/CLTM coolness + Astraea weight-locality node placement with chip/gpu_family/NAX selectors, node-pin blocker hints, and live `tune --relax-require` / `--relax-node-pin`.
- **Active Burden, Row-61 Quiescence & Contention Guard (`telemetry.py`, `quiescence.py`, `eviction.py`)**: Zero-sudo `DarwinTelemetryProbe` (`ctypes` Mach VM, IOKit AGX with reset-on-read guard, IOReport CLTM, `NSProcessInfo` thermal) and Linux `/proc`+`/sys` `LinuxTelemetryProbe`; 6-state burden classifier (`idle`, `busy_managed`, `reserving_strict`, `contended_external`, `pressured`, `draining`) with `$HOME` cwd redaction; external contender scan excluding managed PGID trees (treating `MTLCompilerService` XPC during active GPU jobs and idle Electron/IDE/browser helpers under AGX-idle guard as advisory); `IdleEvictHttpHook` (`POST /v1/lifecycle/evict` until `UNLOADED`); strict `quiescing` phase & `last_probe` rejection telemetry; priority-guarded strict drain reservation; bounded degraded strict admission via `max_strict_wait_sec`; and **continuous mid-run contention sampling** that invalidates strict Row-61 receipts on interference with opt-in automatic retry (`--rerun-on-contention N`).
- **Process-Group Isolation, Placement & External Lock Tracking (`executor.py`, `placement.py`, `legacy_lock.py`)**: Killable child sessions (`start_new_session=True`, full descendant-tree `os.killpg` teardown before releasing locks), memory watchdog, structured `fast-worker.receipt.v1` JSON receipts; `DarwinTaskpolicyPlacement` (`taskpolicy` + `caffeinate`, live PGID demotion via `libproc.proc_listpgrppids` + `taskpolicy -b/-B -p`, dynamic `eff_cores > 0` gating so M5 Pro/Max fall back to `-c utility`) and `LinuxAffinityPlacement` (disjoint `CoreSetAllocator` + `sched_setaffinity`/`nice`/`ionice`); non-blocking `LegacyFlockGuard` + `LegacyQueueTicketBridge` interop with `/tmp/m4_gpu_validation.lock` / `/tmp/m5_gpu_validation.lock`, plus read-only **external GPU-lock holder tracking** (PID, age, owner, redacted cwd, `external_lock_warn_sec=1800.0`, `blocked_by_external_lock` banner, and `fast-worker nodes why <node_id>`).
- **Workspace & Artifact Sync (`sync.py`)**: `LocalCwdSyncer` (`sync_mode="none"`), bounded HTTP tar.gz `HttpBundleSyncer` (`sync_mode="bundle"`, `20 MiB` compressed / `200 MiB` uncompressed / `10,000` members, `DEFAULT_BUNDLE_EXCLUDES` including `artifacts/`, `.pytest_cache/`, `.mypy_cache/`, `.git/`, `.venv/`, weights/Parquet, workspace `.gitignore` + `!` negation support, `--bundle-exclude`/`--bundle-include` overrides, and top-3 offending dir/file oversize diagnostics on `BundleTooLargeError`), and out-of-band `RsyncArtifactSyncer` with SHA-256 verification.

### 2.2 Profiles & Default Lanes (`models.py`, `store.py`)

| Profile | Queue Lane | Lane `max_concurrent` | Workload Class | Quiesce | Core Tier | `cpu_cores` | `mem_gb` / `min_free_mem_gb` | Special Defaults |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bench` | `gpu` | `1` | `exclusive_bench` *(relaxes to `gpu_decode` if `--quiesce soft\|none`)* | `strict` *(overridable via `--quiesce soft\|none`)* | `perf` | `1` | `8.0` / `6.0` | `dvfs_prewarm_hint=True`; drains/SIGSTOPs `--pausable` CPU jobs, enforces `0` contenders & `AGX util < 5%`, `swap_delta <= 0`, evicts servers, invalidates receipt on mid-run contention |
| `express` | `gpu` | `1` | `gpu_decode` | `none` | `perf` | `1` | `4.0` / `2.0` | `est_sec=20.0`, `timeout_sec=60.0` |
| `gpu` | `gpu` | `1` | `gpu_decode` | `soft` | `perf` | `1` | `6.0` / `4.0` | `demotable=False`, `pausable=False` |
| `ane` | `ane` | `1` | `ane_light` | `none` | `auto` | `1` | `1.0` / `2.0` | Co-executable during GPU (`<= 1.0 GiB`) |
| `cpu` | `cpu` | `4` | `cpu_compute` | `none` | `auto` | `1` | `2.0` / `2.0` | `demotable=True` (`--pausable` opt-in for `SIGSTOP`/`SIGCONT` under `bench`) |
| `mem-heavy` | `mem` | `1` *(configurable via `queues set mem --max-concurrent N`)* | `mem_heavy` | `none` | `auto` | `2` | `6.0` / `2.0` | `min_free_swap_mb=2048.0`, UMA-budgeted zero GPU lock |

### 2.3 Safety Thresholds, Dynamic Knobs, CLI & Env Vars

- **Default `NodeConfig` / `BurdenThresholds`**: `max_uma_fraction=0.78`, `min_free_mem_gb=4.0`, `swap_delta_halt_mib=64.0`, `min_free_swap_mb=1024.0`, `thermal_backpressure_level="serious"`, `cltm_clamp_threshold=0.15`, `agx_external_util_threshold_pct=5.0`, `strict_max_swap_delta_mib=0.0`, `window_server_block_cpu_pct=80.0`, `browser_block_cpu_pct=15.0`, `ide_helper_block_cpu_pct=60.0`, `external_lock_warn_sec=1800.0`, `max_strict_wait_sec=None`, `default_rerun_on_contention=0`.
- **CLI Subcommands (`fast-worker`)**: `up`, `serve`, `agent`, `submit`, `run`, `wait`, `status` (`--why`), `watch`, `nodes {list,set,drain,why}`, `queues {list,set}`, `owners {list,set}`, `preempt`, `tune` (`--priority`, `--quiesce`, `--relax-require`, `--relax-node-pin`, `--max-strict-wait-sec`, `--clear-max-strict-wait-sec`, `--rerun-on-contention`, `--preemptible`, `--owner`), `pause`, `resume`, `drain`, `cancel`, `logs`, `receipt`, `gc`, `restart` (`--when-idle`), `install-service` (launchd/systemd unit generation). Per-job environment variables propagate to daemon workers via repeatable `-e`/`--env KEY=VALUE`.
- **Env Vars**: `FAST_WORKER_URL`, `FAST_WORKER_TOKEN_FILE`, `FAST_WORKER_TOKEN`, `FAST_WORKER_STATE_DIR`, `FAST_WORKER_BASE_REPO_DIR`, `FAST_WORKER_JOB_ID`, `FAST_WORKER_NODE_ID`, `FAST_WORKER_DVFS_PREWARM`, `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`, `XDG_STATE_HOME`, `XDG_CONFIG_HOME`; exports `FAST_SILICON_GPU_LOCK_HELD`, `FAST_SILICON_GPU_LOCK_HELD_PATH`, `M4_GPU_LOCK_HELD`, `TMPDIR=/private/tmp`, `NO_PROXY=127.0.0.1,localhost`, and thread caps (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, `TOKENIZERS_PARALLELISM`).

---

## 3. `packages/fast-bge-small`

### 3.1 Architectural Designs
- **3-Accelerator Heterogeneous Engine (`FastBgeSmall`)**: Combines packed-varlen MLX Metal GPU (`FastBgeSmallGPU`), 16-core Core ML ANE bucket runner (`libbge_ane_runner.dylib`) with plan inspection (`inspect_ane_plans(warn_on_cpu_fallback=True)`), and a zero-MLX thread-safe FP32 Apple Accelerate AMX / portable C++17 batched CPU encoder (`BgeCpuEncoder`, `libbge_cpu_query.dylib`) with `<= 128 MiB` leased workspaces, blocked AMX `cblas_sgemm` SDPA (`Br=64, Bc=128`), and GCD `dispatch_apply_f`.
- **Packed Varlen GPU + Multi-Bucket ANE Ring**: Packs variable-length sequences (`pack_sequences`, `max_tokens=8192`) without cross-sequence padding waste, paired with a final-layer CLS-only attention fast path (`bge_cls_attn_d32_f16`). ANE dispatches across 9 length buckets (`S in {24, 64, 128, 192, 256, 320, 384, 448, 512}`) or a single multifunction `W8A16` bundle (`bge_ane_w8a16.mlmodelc`).
- **Shared Parquet/Server/Retrieval Integration**: Backed by `fast_shared.parquet_pipeline`, `fast_shared.server`, `fast_shared.paths` (worktree-aware cache lookup), and `fast_shared.cli_common` (`index`/`search`).

### 3.2 Custom Kernels & Accelerators
- **Metal (`src/fast_bge_small/gpu.py`)**:
  - `bge_embed_packed_ln_f16`: Fused token+position+token-type embedding gather + LayerNorm for packed varlen batches.
  - `bge_fast_ln_384_f16`, `bge_final_ln_l2_f32`: Specialized 384-dim FP16 LayerNorm and fused final LayerNorm + FP32 L2 normalization.
  - `bge_mpp_bias`, `bge_mpp_bias_res`, and `bge_mpp_bias_gelu` fuse bias, residual addition, and GELU into Metal 4 matrix operations. The M4 Pro uses 64 output columns per tile. Other supported chips use 128, the width that reduced end-to-end time by 10.64% on the base M5. [BGE benchmarks](../packages/fast-bge-small/README.md)
  - `bge_varlen_fa32_d32_opt`: Packed variable-length FlashAttention (`d=32`) for Apple9/Apple10.
  - **`bge_varlen_fa32_mpp_32x64`**: **Apple10 (M5+ NAX)** Metal 4 `MPP::matmul2d` `32x64` (4 simdgroup) varlen FlashAttention (`should_use_fused_mpp` AND `apple10`).
  - `bge_cls_attn_d32_f16`: Last-layer CLS-token-only attention kernel.
- **Native ObjC++ / Core ML / CPU (`native/`)**: `bge_ane_runner.{h,mm}` (`libbge_ane_runner.dylib`, `bge_ane_init_tables_borrowed`, `bge_ane_inspect_plan`), `bge_cpu_query.{h,mm}` (`libbge_cpu_query.dylib`, FP32 AMX / portable C++17), `bge_ane_cli.mm`.

### 3.3 Codecs, Quantization & Cache Formats
- **GPU/CPU Weights**: `bge_small_f16.npz` (FP16 GPU weights), raw binary FP16 tables `bge_wt0_f16.bin` & `bge_pos_f16.bin` (borrowed zero-copy into native ANE runner).
- **ANE Core ML**: Multifunction `W8A16` (`bge_ane_w8a16.mlmodelc` / `bge_ane_multifunction.mlmodelc`) or 9 per-bucket FP16 `.mlmodelc` bundles (`B=8` for `S=256`, `B=1` for others).

### 3.4 Public Settings, CLI Flags, Env Vars & Auto-Triggers
- **Constructor (`FastBgeSmall`)**: `default_mode="hetero"` (`hetero`/`hetero2`/`gpu`/`ane`/`cpu`), `warmup=True`, `enable_ane=None`, `verify_ane_plan=True`, `mlx_cache_limit_mb=512`, `set_wired_limit=True`, `auto_prebuilt=True`, `local_files_only=False`.
- **Auto-Triggers**:
  - `should_use_fused_mpp`: Metal 4 AND `macOS >= 26.0` (linear MPP kernels on Apple9/Apple10; `bge_varlen_fa32_mpp_32x64` additionally gated on `apple10`).
  - Query routing: batches `< _BGE_QUERY_BATCH_MIN_SIZE` (`8`) use ANE/CPU single-query path when available (`ane_query_max_len=512`); batches `>= 8` route to batched GPU/hetero.
  - `mode="cpu"` skips all MLX/Metal imports cleanly.
- **CLI (`bge-small`)**: `setup-weights`, `embed`, `parquet`, `serve`, `index`, `search`, `verify`, `bench`.
- **Env Vars**: `FAST_BGE_SMALL_HOME`, `MLX_ENABLE_TF32`.

---

## 4. `packages/fast-embeddinggemma-2`

### 4.1 Architectural Designs
- **2-Way / Opt-In 3-Way Heterogeneous Engine (`FastEmbeddingGemma2`)**: Metal 4 MPP GPU (`FastEmbeddingGemma2GPU`) + 16-core Core ML ANE (`emb2_coreml_runner.mm`, 9 buckets `S=32..512` or multifunction `emb2_ane_w8.mlmodelc`) + opt-in 2-slot CPU-SME Core ML (`emb2_cpu_s{256,384,512}_mix_w8.mlmodelc`, capped at `MAX_CPU_SME_THREADS=2` for 2 physical SME2 units) + portable multi-ISA `Eg2CpuQueryEncoder` (`Q8_0`).
- **Worktree Cache Resolution & Silent ANE Fallback Guard**: Uses `fast_shared.paths` (`resolve_git_worktree_primary_root` + `artifact_completeness_score`) so git worktrees find complete ANE/weight caches; records `ane_fallback_reason`, runs `inspect_ane_plans(warn_on_cpu_fallback=True)`, and surfaces truthful `encode_mode="gpu_fallback_no_ane"` warnings/telemetry instead of silently degrading `hetero -> GPU`.
- **Cost-Aware Packing & Long-Sequence Chunking**: `fast_pack_cost_aware` (ANE ms-cost table) and `build_over_chunks` (`max_toks=4096`) for sequences up to `MAX_SEQ_LEN=2048` (`SWA=512` + global full attention).
- **Multimodal Image + Text Embedding**: `encode_images(...)` built on shared `FastGemma4VisionModel` (`DEFAULT_VISION_SOFT_TOKENS=140`).
- **Lossless Canonical Thin-QR 512D Subspace (`_qr_subspace.py`)**: `CanonicalQRSubspace` factors `W_proj = Q_512 @ R_512` (`diag(R_512) > 0`), projecting 768D -> lossless 512D (`emb2_q512_qr`) with exact inner-product equivalence (`1.5x` smaller index/bandwidth) alongside Matryoshka (`dimensions`).

### 4.2 Custom Kernels & Accelerators
- **Metal (`src/fast_embeddinggemma_2/gpu.py`)**:
  - `emb2_geglu64`, `emb2_pg64`, `emb2_geglu_tanh64`, `emb2_pg_tanh64`: Metal 4 MPP 64-row-aligned fused GeGLU & projection kernels.
  - `emb2_qknr_256_bhld`, `emb2_qknr_512_bhld`: Fused QK-RMSNorm + RoPE in `[B, H, L, D]` layout (`D=256` SWA & `D=512` global).
  - `emb2_fused_res_rms_512_f16`, `emb2_fused_res_add_512_f16`, `emb2_fused_res_rms_sc_512_f16`, `emb2_fused_res_add_sc_512_f16`: Fused post-norm + residual add + next pre-norm (with optional layer scalar).
- **Native ObjC++ / C++ NEON (`native/`)**:
  - `emb2_coreml_runner.{h,mm}`: Core ML ANE + `kMaxCpuSmeSlots=2` CPU-SME runner + `emb2_inspect_plan`.
  - `emb2_fast_io.{h,cpp}` + `emb2_neon_transpose.hpp`: NEON `8x8` FP16 transpose (`transpose_u16_8x8_store`), `dequant_row_512_neon` (`INT8 -> FP16` token gather), packed `[N, S, S]` SWA/full attention bias builder, and RoPE table gather (`emb2_prep_batch`).
  - `emb2_ane_cli.mm`: Standalone native benchmark/CLI binary.

### 4.3 Codecs, Quantization & Cache Formats
- **Clean-Page Mmap Token Table (`MmapTokenTable`)**: Read-only `int8 + fp16 scale` token table (`134.7 MB`, `0 B` dirty/wired RAM) dequantized on the fly via NEON.
- **Core ML ANE / CPU-SME**: Multifunction `W8` (`emb2_ane_w8.mlmodelc`) or 9 per-bucket `emb2_pk_s{32..512}_w8.mlmodelc`, plus `emb2_cpu_s{256,384,512}_mix_w8.mlmodelc` for SME2.
- **OpenInfinity / Student Models**: Supports `_OPENINFINITY_CAPS=(32, 48, 64, 128, 256, 512)` and `Q8_0` CPU query encoders.

### 4.4 Public Settings, CLI Flags, Env Vars & Auto-Triggers
- **Constructor (`FastEmbeddingGemma2`)**: `default_mode="hetero"`, `warmup=True`, `enable_ane=None`, `enable_cpu_sme=False` (opt-in), `dimensions=None`, `verify_ane_plan=True`, `mlx_cache_limit_mb=512`, `vector_space` (`full_768` / `emb2_q512_qr`).
- **Auto-Triggers**:
  - `should_use_fused_mpp`: Metal 4 AND `m_tot % 64 == 0` AND (`macOS >= 26.1` for BF16, `>= 26.0` for FP16).
  - `should_force_fused_sdpa`: Strictly `is_apple10` AND `macOS >= 26.2` AND `is_swa` AND `hd == 256` AND `seq_l >= 128` AND `FP16` (disabled on Apple9 and `D=512`).
  - `hetero3` CPU-SME firing gate: only engages when `enable_cpu_sme=True` AND (`docs >= HETERO3_CPU_MIN_DOCS` (`256`) or `toks >= HETERO3_CPU_MIN_TOKS` (`65536`)); CPU slice capped at `HETERO_CPU_MAX_SEC=0.75s`, `192` docs, `32768` tokens.
  - `probe_cpu_topology()`: dynamically detects `has_eff_cores` (`False` on M5 Pro/Max).
- **CLI (`embeddinggemma-2`)**: `setup-weights`, `embed`, `embed-images`, `parquet`, `serve`, `index`, `search`, `verify`, `check-rank`, `bench`.
- **Env Vars**: `FAST_EMBEDDINGGEMMA2_HOME`, `FAST_EMBEDDINGGEMMA2_OPENINFINITY_DIR`, `FAST_EMBEDDINGGEMMA2_VISION_DIR`, `VECLIB_MAXIMUM_THREADS`, `MLX_ENABLE_TF32`, `HF_HOME`, `HF_HUB_CACHE`.

---

## 5. `packages/fast-pplx`

### 5.1 Architectural Designs
- **Hybrid Qwen3.5 Contextual & Visual Embedder (`pplx-embed-v2-context-0.6b`)**: 12-layer hybrid (`3/4` GatedDeltaNet linear attention + `1/4` bidirectional gated GQA, `hidden=1024`, `intermediate=3584`, `head_dim=256`, `partial_rotary_factor=0.25`, `mrope_section=(11,11,10)`, up to `32,768` context) with zero `torch`/`transformers` runtime deps (`ContextualTokenizer`).
- **Chunkwise WY GDN & Zero-Leak Cross-Doc Isolation (`gpu.py`)**: Wires shared zero-spill Chunkwise WY GDN prefill (`fast_shared.gdn_kernels.gdn_chunkwise_wy_prefill`, `chunkwise_wy="auto"` fail-closed by default, opt-in via `"on"` / `FAST_SILICON_GDN_CHUNKWISE_WY=1`) with algebraic `seg_flags` reset (`seg == 2 -> g_eff = 0.0` hitting the `-1000.0f` reset sentinel), guaranteeing `0.0` cross-document leakage across varlen-packed padding boundaries.
- **Chip-Aware `hetero2` Work-Stealing (`FastPplx`)**: Runs Metal MLX GPU (`FastPplxGPU`) concurrently with 16-core ANE (`libpplx_coreml_runner.dylib`, `kMaxPipeDepth=8` zero-copy `PplxSlotBuffers` ring) using packed ANE buckets (`pack_ane_buckets`) and dynamic `resolve_hetero_schedule` / `resolve_hetero_initial_seed`.
- **Two-Knob Contextual Parquet & Visual Document Embedding**: `embed_contextual_parquet` (header-anchored `ContextualWindow` chunking + overlap deduplication) and `encode_images(...)` (Qwen3.5 ViT + 3D M-RoPE + `white_pad_to_grid_bucket` + `chunks=8` spatial span pooling).
- **Core AI (`.aimodel`) Export (`coreai_export.py`)**: Stage-wise CoreAI-Opt export preserving GDN layers and outlier channels in FP16 (`resolve_pplx_stage_excluded_modules`).

### 5.2 Custom Kernels & Accelerators
- **Metal (`src/fast_pplx/gpu.py`)**:
  - `pplx_gated_delta_step*`, `pplx_gated_delta_staged[_seg][_i8]`: Threadgroup-staged & segmented GDN recurrence kernels (FP32 and INT8 state modes; varlen document packing via `seg_flags`), plus shared `fast_gdn_chunk_wy_{prep,scan}_c32*` from `fast_shared.gdn_kernels`.
  - `pplx_gdn_state_quantize_i8`, `pplx_gdn_state_dequantize_i8`: Per-block INT8 GDN state compression.
  - `pplx_conv_silu_qknorm_tpar`: Time-parallel fused causal Conv1d + SiLU + QK-L2 normalization.
  - `pplx_rms_norm_f32`, `pplx_gated_rms_norm_f32`: FP32-accumulated RMSNorm & unshifted gated RMSNorm (prevents FP16 residual overflow).
  - `pplx_swiglu_split_x4`, `pplx_qkv_norm_rope_bhld_bcast`: Vectorized fused SwiGLU and fused `[Q,K]` norm+RoPE broadcast.
- **Native ObjC++ / C++ NEON (`native/`)**: `pplx_coreml_runner.{h,mm}` (8-deep async ring with dense 4D direct pointers), `pplx_fast_io.{h,cpp}` (NEON 8x8 FP16 transpose & FP16 RoPE table generator), `pplx_ane_cli.mm`.

### 5.3 Codecs, Quantization & Cache Formats
- **GPU Weights**: `FP16` (default) or `quantize_weights="w8"`, plus zero-copy mmap `embed_tokens.safetensors` (`use_mapped_embedding=True`).
- **GDN Recurrent State**: `fp32`, `bf16`/`fp16`, or `int8` (`state_dtype`).
- **ANE**: Multi-bucket Core ML `.mlmodelc` bundles + Core AI `.aimodel` export support.

### 5.4 Public Settings, CLI Flags, Env Vars & Auto-Triggers
- **Constructor (`FastPplx` / `FastPplxGPU`)**: `mode="auto"` (`auto`/`gpu`/`ane`/`hetero`/`hetero2`), `dtype="float16"`, `state_dtype=None`, `quantize_weights="none"` (`none`/`w8`), `use_mapped_embedding=True`, `cache_limit_mb=512`, `local_files_only=False`.
- **Auto-Triggers**:
  - `resolve_hetero_schedule` & `resolve_hetero_initial_seed`: On `Apple10` (M5 NAX), GPU steals earlier and larger chunks (`steal_num/den = 2/3`, `steal_cap = max(2*B, 16)`, `gpu_seed` up to `~60%` for `n <= 16`) while ANE pulls lighter bites (`4..8`); on `Apple9` (M4), balanced `1/2` steal ratio and `ane_take = max(8, 2*pipe_depth)`.
  - `PplxMLP`: Async-pipelined sequence chunking automatically engages above `2048` tokens.
  - `FAST_SILICON_PPLX_MPP`: Gates Metal 4 MPP linear path.
  - Chunkwise WY GDN stays fail-closed in `"auto"` mode unless opted in via `FAST_SILICON_GDN_CHUNKWISE_WY=1` (`FAST_SILICON_GDN_WY=1`).
- **CLI (`fast-pplx` / `pplx-embed`)**: `setup-weights`, `setup-ane`, `embed`, `embed-images`, `verify`, `bench`, `parquet`, `serve`, `index`, `search`, `export-coreai`.
- **Env Vars**: `FAST_PPLX_HOME`, `FAST_PPLX_STATE_DTYPE`, `FAST_PPLX_VARLEN_PACK` (`"1"`), `FAST_PPLX_GDN_TILE_ROWS`, `FAST_PPLX_DISABLE_MX_FAST_GDN` (`"0"`), `FAST_SILICON_PPLX_MPP`, `FAST_SILICON_GDN_CHUNKWISE_WY`, `FAST_SILICON_GDN_WY`, `MLX_GDN_PACKED` (`"1"`), `MLX_ENABLE_TF32`, `MLX_METAL_NO_NAX`.

---

## 6. `packages/fast-decision-models`

### 6.1 Architectural Designs
- **Typed-Question Decision Stack**:
  - **`Laya-Typed-421M` (`laya_ane.py`, `laya_hetero.py`)**: Pure-ANE `W8A16` 6-bucket multifunction (`s64..s512`) & zero-compile `NMTZ` (`L192..L640`) runner (`LayaAneBackend`), paired with native MLX `8-bit g64` `Packed-512` GPU runner (`LayaMlxGpuBackend`) and work-stealing GPU+ANE engine (`LayaHeteroEngine`).
  - **`Kev-0.8B` & `Kev-4B` (`kev_mlx.py`)**: Qwen3.5 + `PointerHead` typed-question scorers on MLX with `PrefixTree` caching (`compress_gdn_prefix_int8="auto"`), branched state fan-out, packed binary-tree GDN stepping, and opt-in Chunkwise WY GDN prefill (`gdn_chunkwise_wy="auto"`, `set_gdn_chunkwise_wy`) with algebraic `seg_flags` isolation.
  - **Generative Reward Model (`genrm.py`)**: `GenRMScorer` 1-pass prefill calibrated logprob verifier for binary faithfulness, swap-invariant pairwise judging (`score_pairwise_swap_invariant`), listwise `score_best_of_k` with pairwise tie refinement, `rerank_passages_choice` with calibrated `P(None)` No-Gold abstention, and opt-in **`audit_mode="rk3_deep_faithfulness"`** (stateless FlashSDPA RK3 ODE-damped mid-layer looping via `fast-qwen3` paired with refitted 2-parameter Platt recalibration `RAGTRUTH_GENRM_RK3_PLATT_A`/`B` and pinned fingerprint validation).
  - **Pointwise Reward Model (`reward_model.py`)**: `RewardModelScorer` (Skywork preference scoring with fitted lead band & confidence margin).
- **2-Tier / 3-Tier Confidence Cascade & FWER Calibration (`calibration.py`, `fast_shared.conformal_ltt`)**: `DecisionCascadeScorer` (`LayaHetero -> Kev-0.8B -> optional Kev-4B`) with pure-NumPy Platt scaling, 2-level multiclass temperature calibration, strict stage-3 abstention, peeking-free PAC `fit_conformal_margin`, and `Pareto-LTT-FST` cascade calibration (`calibrate_cascade_fwer`).
- **Zero-GPU Decision Primitives**:
  - `FewShotPrototypeRouter` (`fewshot_router.py`): 512D MRL INT8 prototype routing + Tier-0 OCR hygiene + FP64 OAS precision Mahalanobis OOS gate + CROQ union-schema selection.
  - `LabelRetrievalChoice` (`label_router.py`): Zero-shot large-taxonomy choice by label retrieval.
  - `constraints.py`: Deterministic CPU Precise-IF constraint extractor & verifier.
  - `review_queue.py`: Pure-CPU `ExtractConf` review triage (`ReviewQueueProfile`, `FieldConfidenceSignals`, `DateRoleAnalysis`) with PAC-calibrated safe-accept margin gating (`calibrate_review_conformal_margin` via peeking-free `fit_conformal_margin`) and printed-date role conflict diagnostics.
  - `packet_detector.py`: Zero-GPU multi-document PDF packet boundary detector.
  - `tail_triage.py`: Deterministic medoid non-chaining tail clustering with structural + body c-TF-IDF snippet pointers.

### 6.2 Custom Kernels & Accelerators
- **Metal (`src/fast_decision_models/kev_mlx.py`)**:
  - `kev_gated_delta_step_packed_btree`: Packed binary-tree branched GatedDeltaNet step kernel for multi-question shared-state fan-out (`Kev-0.8B`/`4B`), plus shared `fast_gdn_chunk_wy_{prep,scan}_c32*` from `fast_shared.gdn_kernels`.
- **Native ObjC++ / Core ML (`native/laya_ane_runner.{h,mm}`)**: `liblaya_ane_runner.dylib` supporting 6-bucket multifunction `[1, S, 1, 32]` `marker_map` W8A16 graphs, prebuilt `NMTZ` graphs, and runtime `.mlpackage -> .mlmodelc` compilation via `CoreML.framework` (zero `coremltools` needed).
- **Core AI Export (`coreai_export.py`)**: `.aimodel` / CoreAI-Opt builder for `Laya-Typed-421M`.

### 6.3 Codecs, Quantization & Cache Formats
- **`Laya-Typed-421M`**: Core ML ANE `W8A16` (`s64..s512` multifunction & legacy buckets) + FP16 embedding NPZ (`laya_typed_emb_f16.npz`); MLX GPU `8-bit g64`.
- **`Kev-0.8B`**: MLX `W8` (`8-bit g64`) or `BF16`.
- **`Kev-4B`**: Mixed-precision MLX (`4-bit g32` MLP/Attention + `8-bit g32` GDN).
- **`PrefixTree` Cache**: Shared `PrefixTree` with `compress_gdn_prefix_int8="auto"` (block-32 INT8 GDN state snapshots).

### 6.4 Public Settings, CLI Flags, Env Vars & Auto-Triggers
- **Key Constructors**:
  - `LayaHeteroEngine`: `mode="auto"`, `profile="backfill"`, `pipe_depth=4`, `gpu_batch_size=16`, `ane_batch_size=8`.
  - `KevMlxBackend`: `model_variant=None` (`0.8b`/`4b`), `quant_mode="auto"` (`auto`/`w8`/`w4`/`bf16`), `batch_docs=8`, `max_state=1024`, `max_branch=2048`, `prefix_cache_mb="auto"`, `compress_gdn_prefix_int8="auto"`, `gdn_chunkwise_wy="auto"`, `profile="auto"`.
  - `DecisionCascadeScorer`: `confidence_threshold=0.5`, `tertiary_threshold=0.5`, `kev_batch_docs=8`, `tertiary_batch_docs=4`.
  - `GenRMScorer`: `fp32_candidate_head=False`, `prefix_admission_min_hits=2`, `prefix_profile="auto"`, `audit_mode=None` (opt-in `"rk3_deep_faithfulness"`).
- **Auto-Triggers**:
  - `LayaHeteroEngine`: Single items `<= 256` tokens or pairs both `<= 192` tokens fast-path directly to ANE; larger batches run descending length-sorted work-stealing deque (GPU pulls from long head `<= gpu_batch_size`, ANE pulls from short tail `<= ane_batch_size`, yielding when tail `<= 192` and remaining `<= ane_batch_size`).
  - MLX arena auto-clear above `256 MiB` (`_LAYA_CLEAR_CACHE_THRESHOLD_BYTES`, `_KEV_CLEAR_CACHE_THRESHOLD_BYTES`).
- **CLI (`decision-models`)**: `setup-weights`, `score`, `verify`, `refit`, `bench`, `check-constraints`, `review-queue`, `route-fewshot`, `detect-packets`, `triage-tail`, `route-labels`.
- **Env Vars**: `FAST_DECISION_MODELS_HOME`, `FAST_DECISION_MODELS_ARTIFACTS_DIR`, `FAST_DECISION_MODELS_LAYA_DIR`, `FAST_DECISION_MODELS_KEV_DIR`, `FAST_DECISION_MODELS_KEV_4B_DIR`, `FAST_QWEN3_USE_GDN_METAL`, `FAST_SILICON_GDN_CHUNKWISE_WY`, `FAST_SILICON_GDN_WY`, `MLX_ENABLE_TF32`, `HF_HUB_OFFLINE`, `MACOSX_DEPLOYMENT_TARGET`.

---

## 7. `packages/fast-ocr`

### 7.1 Architectural Designs
- **3-Tier Hybrid OCR Router (`AutoOCRPipeline` / `FastOCR`)**:
  1. **Tier 0 — Native PDF Text Bypass & Safe Splice (`preprocess.py`, `region_router.py`)**: Extracts digital PDF text with garble/encoding hygiene (`HygieneResult`), optionally splicing only complex table/form crops (`analyze_digital_pdf_splice`, max 4 regions, `<= 58%` page area) to the VLM. Fail-closed `single_column_clean` & Vision region allowlists (`_ALLOWED_VISION_REGION_ROUTING_REASONS`) refuse safe splice on `formula_or_math`, `financial_table`, or dense vector-path pages (`path_count >= SINGLE_COLUMN_CLEAN_MAX_PATHS`, default `100`).
  2. **Tier 1 — 16-Core ANE Apple Vision (`AppleVisionOCR`)**: Zero-MLX `VNRecognizeTextRequest` (`level="accurate"`, optional multi-band slicing, `min_long_edge=960`) producing reading-order text, confidence stats, orientation inference, ink-crop box, and `PageAnalysis`.
  3. **Tier 2 — Qwen3.5 VLM (`FastOvisOCREngine`, lazy-loaded)**: Runs `OvisOCR3` (default) / `OvisOCR2` / `NuExtract3` on `fast-qwen3` + `FastQwen35VisionModel` with 3D M-RoPE, adaptive DPI/min-pixel upscaling (`trigger_line_height_px=18.0 -> target 24.0`), cursor-tracked `OCRPLDDrafter` (`vision+self` seeding from Apple Vision lines), bounded per-PDF `SessionSuffixTree` with ReCue reset guard (`cross_page_suffix=True`), zero-clone GaaD speculative grammar rollback (`ZeroCloneGaaDSpeculativeVerifier`, eliminating `LLMatcher.deep_copy()`), and optional sequential Tier-3 escalation to `Qwen4-35B-A3B` Vision (`escalate_qwen4=True`).
- **PAC Conformal Escalation, Conservation Guards & Post-OCR QA**:
  - **Split-CRC, PAC Selective Risk & 3D OCR Calibration (`conformal_escalation.py`, `ocr_cascade_calibration.py`)**: Distribution-free `Split-CRC` on `min_window_margin` (`window=8`), opt-in finite-sample `(1 - delta)`-PAC conditional selective risk (`pac_conditional_rcps` / `SCRC-PAC-RCPS` and `pac_conditional_dkw` / `SCRC-PAC-DKW`) with `min_n_required` feasibility guard and fail-closed non-finite margin escalation, plus 3D grid `(min_window_margin, D_clust, table_row_alignment_drift)`.
  - **Optical Nyquist & ANE OOD Guards (`conservation_guards.py`)**: Abstains from ANE bypass when `ane_low_conf_ratio > 0.25` (at `>= 8` lines, conf `< 0.90`) or `median_line_px_height < 9.0` (optical Nyquist floor), with contraction-aware math exemption.
  - **Deterministic Table QA & Numeric Recovery (`table_qa.py`, `numeric_recovery.py`, `markdown_struct.py`)**: HTML->GFM 2D-grid canonicalizer, opt-in JIT `llguidance` `DynamicTableRowGrammar` (locks column count `C` upon completing a GFM header row), row-alignment & accounting-subtotal verifier (`tolerance=0.02`), geometry-anchored truncated-amount recovery, and digit-stem missing-number zoom-crop recovery (`zoom_recover`).
  - **Packet Boundary Detection (`packet_boundaries.py`)**: Zero-MLX structural PDF packet splitter.

### 7.2 Custom Kernels & Accelerators
- **ANE**: macOS Vision framework (`VNRecognizeTextRequest`, Neural Engine accelerated, zero MLX).
- **Metal GPU**: Delegates transformer/GDN/KV/vision kernels to `fast-qwen3` + `fast_shared.qwen35_vision` + `fast_shared.gdn_kernels` + `fast_shared.argmax`, plus permuted leading-slice Latin `lm_head` routing (`script_head_routing=True`).

### 7.3 Codecs, Quantization & Cache Formats
- **`x4v` Mixed-Precision Staged Recipe (`convert_x4v.py`, promoted default)**: Interior MLPs (layers `1..N-2`) quantized `W4_g64`, tied `embed_tokens`/`lm_head` quantized `W6_g64`, plus a SHA-256-pinned `W4_g64` sidecar copy of leading Latin head rows (`script_head_lead`), while layers `0` & `N-1`, GDN/attention projections, and BF16 Vision Tower retain `8-bit`/`BF16`.
- **Fallback / Presets (`paths.py`)**: Staged `OvisOCR3` (`x4v` or `8-bit`), `OvisOCR2`, `v7final` GFM preset (with SHA-256 manifest verification), optional runtime `vit_quant_bits`, `kv_i8="auto"`, `gdn_state_mode="auto"`.

### 7.4 Public Settings, CLI Flags, Env Vars & Auto-Triggers
- **Constructor (`AutoOCRPipeline` / `FastOvisOCREngine`)**: `backend="auto"`, `output_format="markdown"`, `table_mode="gfm"` (`gfm`/`html`/`hybrid`), `strict_markdown_grammar=False`, `zoom_recover=False`, `crop_margins=True`, `auto_orient=True`, `adaptive_resolution=True`, `deskew="auto"`, `region_routing=False`, `speculative="auto"` (`auto`/`off`/`self`/`vision+self`), `draft_k=4`, `cross_page_suffix=True`, `max_tokens=8192`, `auto_loop_recover=True`, `strip_headers_footers=True`, `normalize_faded_scans=True`, `script_head_routing=True`, `kv_i8="auto"`, `gdn_state_mode="auto"`, `escalate_qwen4=False`, `target_unescalated_risk=None`, `conformal_calibration_path=None`, `conformal_guarantee`, `conformal_delta`, `conformal_grid_size`.
- **Auto-Triggers**:
  - `single_column_clean` safe-splice guard: refuses when `path_count >= 100` (`SINGLE_COLUMN_CLEAN_MAX_PATHS`) or when `formula_or_math` / `financial_table` / disallowed reasons appear.
  - Optical Nyquist / ANE OOD escalation: `ane_low_conf_ratio > 0.25` (with `>= 8` lines, `< 0.90` conf) or `median_line_px_height < 9.0`.
  - Confidence re-render / Qwen4 escalation defaults: `confidence_escalate_threshold=-0.15`, `min_window_margin=2.5`, `qwen4_low_conf_threshold=0.08`, `qwen4_mean_margin_threshold=7.0`, `min_vision_words=10`.
  - Adaptive resolution triggers when `median_line_height < 18.0 px` (upscales toward `24.0 px`).
- **CLI (`fast-ocr`)**: `run`, `bench`, `verify`, `parquet`, `convert-x4v`.
- **Env Vars**: `FAST_OCR_HOME`, `FAST_OCR_MODEL_DIR`, `FAST_OCR_OVIS3_MODEL_DIR`, `FAST_OCR_OVIS3_X4V_MODEL_DIR`, `FAST_OCR_GFM_MODEL_DIR`, `FAST_OCR_PREFER_GFM`, `FAST_QWEN3_GDN_STATE_MODE`.

---

## 8. `packages/fast-gemma4`

### 8.1 Architectural Designs
- **Multi-Scale Gemma-4 Family (`E2B`, `E4B`, `12B`, `26B-A4B` MoE, `31B`)**: Supports hybrid SWA (`window=512`, `D=256`) + global full attention (`D=512`, `k_eq_v` V-only `-50%` global KV RAM with `reconstruct_k_from_v_norm` `0.0`-ULP `prefill_prefix` alignment for `s0 > 0`), KV-shared upper layers (`num_kv_shared_layers`), Per-Layer Embeddings (`PLE`), `double_wide_mlp`, `Gemma4SwitchGLU` sparse MoE (uniform & mixed-bit `[0, n_hot) Q4_g64 | [n_hot, E) Q3_g64`), and full multimodal SigLIP ViT surfaces (`FastGemma4VisionModel`, `generate_multimodal_batch`, `kie.py` joint image+transcript KIE, plus end-to-end multimodal `FastGemma4Server`, `extract_jsonl`, `extract_parquet`, and CLI wiring).
- **Async Hybrid ANE Early14/Early23 Prefix Ring & Fused EarlyExit14 (`ane_pipeline.py`, `model.py`, `engine.py`)**: Background 16-core ANE producer (`AsyncHybridPrefillRing`, `AnePrefixWorker`) computes shared-prefix & suffix early layers in `S=256` chunks (`P_SWA=512`, `P_FULL=1920`), then scatters FP16 KV directly from unlocked Core ML `IOSurface` backings into MLX `KV_i8` slot buffers via a zero-copy 2-dispatch Metal bridge (`SlotCacheMetalBinding`). Single-pass fused `forward_early14_slot` accelerates EarlyExit14 prefill/fast-forward drains, paired with decoupled `B=1` wave GC and opt-in `B=1` slot KV buffer reuse (`_reuse_b1_slot_cache`, auto-cleared on rolling/multimodal entries).
- **Block-Isolated Multi-Question Prefill (`block_isolated.py`)**: Packs `[State | Q_1 | ... | Q_K]` into a single forward pass with custom per-token RoPE positions and BF16 `-inf` block-diagonal masks (strictly rejecting hybrid GDN models).
- **Speculative Cascade & Continuous Rolling (`speculative.py`, `mtp_drafter.py`, `per_doc_grammar.py`)**: Shared `CascadeRouterState` orchestrating `SessionSuffixTree` (`<= 4 MiB`) + `PromptLookup` + Causal Forced-Span Jump + opt-in neural `Gemma4MtpDrafter` (`gemma-4-*-assistant` with `LazyMtpCatchupTracker <= 64` tokens, gated to `B=1..4` via `MtpCircuitBreaker`), plus `PerDocGrammarHelper` (per-document narrow `llguidance` grammars inside one rolling batch, default Tier-A `CanonBPE` guard).
- **Training, Playbook Compiler, Quantizers & UMA-Guarded Packager (`lora_accel.py`, `playbook_compiler.py`, `gptq_calibrate.py`, `packager.py`)**: `CompiledOptimizerStep`, `SegmentedAttentionPlan`, `QuantizedMoELoRALinear`, `SharedSuffixBin` LoRA/QLoRA training; SWA-proof `PlaybookAdapterRuntimeGate` (KV-shared upper-layer nullspace-projected reversible 0-ULP LoRA overlays + `ProudAdapterRuntime`) reusing `fast_shared.topk_metal` `Hist11Exact` GPU top-k for teacher logit extraction; MixQuant/QEP sequential GPTQ calibrator; and zero-QAT multimodal stripper / tiered-PLE packager wrapped in `optional_locked_swap_window(lock_path, min_free_mem_gib=...)` with manifest `lock_telemetry`.

### 8.2 Custom Kernels & Accelerators
- **Metal (`src/fast_gemma4/kernels.py`, `block_isolated.py`)**:
  - `g4_fused_norm_add_norm_{D}_{sc,ns}`, `g4_fused_res_rms_norm_d{D}`, `g4_fused_ple_geglu_idx_d{ple_d}`: Fused RMSNorm/residual/PLE-GeGLU epilogues.
  - `g4_fused_qkv_packed_norm_rope_*`, `g4_fused_qkv_ragged_*`, `g4_fused_q_ragged_*`, `g4_fused_kv_only_ragged_*`, plus block-isolated variants `fg4_bi_pos_{qkv,q,kv_only}_*`: Fused QKV projections/norm/RoPE/KV-scatter for ragged & block-isolated batches.
  - `g4_gqa_prefix_*`, `g4_gqa_prefix_reduce_{vec4,bf16}_*`, `g4_gqa_prefix_slot_{i8,bf16}_*`, **`g4_keqv_v_only_v3c_*`** (`VarA_v3c_T8` single-buffer V-only global KV SDPA with online 25% RoPE, `-50%` global KV RAM): Shared-prefix & slot-indexed GQA attention.
  - `g4_quantize_kv_pair_i8_*`, `g4_dequant_kv_pair_i8_*`, `g4_gather_dequant_kv_pair_i8_*`, `g4_quantize_v_only_i8_*`, `g4_gather_dequant_v_only_i8_*`: Per-token INT8 KV pack/dequant/gather kernels.
  - `g4_fused_softcap_argmax[_telem]_s*_v*`: Fused `tanh(logits / 30.0) * 30.0` softcap + argmax (+ telemetry).
  - Uses `fast_shared` `metal_mpp_bf16`, `metal_mpp_int8` (`Apple10` W4A8/W8A8), `moe_qmv_metal` (`26B-A4B`), `l5_metal`, `l5_d8`, `xor_trellis_metal`, and `topk_metal` (`Hist11Exact`).
- **Native ObjC++ / Core ML + Metal Bridge (`native/`)**: `gemma4_ane_prefix.{h,mm}` (`libgemma4_ane_prefix.dylib`, `gemma4_px_inspect_plan`, zero-copy `IOSurface -> Metal` absmax INT8 KV scatter shaders), `gemma4_ane_cli.mm`.

### 8.3 Codecs, Quantization & Cache Formats
- **Checkpoint Formats**: Affine `Q3`/`Q4`/`Q6`/`Q8` (`g64`), mixed-bit `--allocation-json` / sequential MixQuant-QEP GPTQ, BF16 MLPs, `l5_dir` (`l5_box_g64`, `l5_d8_g128_4bpw`, `l5_d8_g128_3bpw`), `xort_dir` (`2.25 bpw` XOR-Trellis), `proud_basis` `.npz`, and `playbook_adapter`.
- **Tiered PLE (`PLE_TIER_PROFILES`)**: 35-layer E2B importance-ranked EarlyExit14-invariant GPU-resident PLE (`balanced`: Q6 head + Q4 mid + Q3 tail = `1,404 MiB`; `compact`: Q6 + Q4 + Q2 = `1,324 MiB`, `g64`, FP16 scales) or mmap `per_row_fp16` / asymmetric 3/4-bit PLE.
- **KV & Vocab**: `BF16` or per-token `KV_i8` (`kv_i8="auto"`), optional `SketchKVCache` (`kv_sketch_k`); full `262,144` vocab default or opt-in pruned `VocabRemapper` (`DEFAULT_KEPT_VOCAB_SIZE=150,786`, `allow_english_vocab_prune=True`).

### 8.4 Public Settings, CLI Flags, Env Vars & Auto-Triggers
- **Constructor (`FastGemma4Engine`)**: `default_mode="auto"`, `profile="auto"`, `ane_variant="fp16"`, `ane_ring_variant="auto"`, `lm_head_mode="q4"` (`q4`/`bf16_mpp`), `mlp_dtype="auto"`, `use_mpp=True`, `kv_i8="auto"`, `ple_mmap="auto"`, `vec4_reduce=True`, `mpp_m32_cutoff=96`, `use_fused_softcap_argmax=True`, `prefix_cache_mb="auto"`, `prefix_disk_budget_mb=2048`, `mtp_drafter="auto"`, `speculative_mode="auto"`, `canon_bpe_tier_a=True`, `l5_backend="auto"`.
- **Auto-Triggers**:
  - `mlp_dtype="auto"`: Keeps `QuantizedLinear` across `B=1..128` on Apple10 NAX and on `< 48 GiB` / `<= 4-bit` / `B < 64` on M4; lazy BF16 MPP promotion only on `>= 48 GiB` M4 at `B >= 64` with 8-bit/BF16 MLPs (`_mpp_prefill_min_m=2048`, `_lm_head_mpp_min_m=64`).
  - `can_use_ane_prefix`: `lcp <= ANE_P_FULL - 2*ANE_CHUNK_S` (`1408`) AND `max_suf_len - 1 >= 32`; tails `< ANE_RING_MIN_CHUNK_TOKENS` (`64`) spill to GPU.
  - `Apple10` SWA `D=256` `force_fused` SDPA auto-enabled via `detect_apple10_d256_force_fused()`; Apple10 MPP INT8 active when `use_mpp=True`.
  - `PLE_TIER_PROFILES` strictly gated to `num_layers == 35` & `first_kv_shared == 15`.
- **CLI (`gemma4`)**: `setup-weights`, `setup-ane`, `generate` (`--image`), `multi-question`, `extract` (`--image-key`), `parquet` (`--image-col`), `serve` (`--allow-local-image-files`, `--allowed-image-root`, `--max-body-bytes`), `verify`, `bench`, `pack-lattice` (`--l5-codec {l5_box_g64,l5_d8_g128_4bpw,l5_d8_g128_3bpw}`), `compile-playbook`.
- **Env Vars**: `FAST_GEMMA4_HOME`, `FAST_GEMMA4_PLE_TIER_PROFILE`, `FAST_GEMMA4_DISABLE_KEQV_V_ONLY`, `FAST_SILICON_MOE_QMV_B1`, `FAST_SILICON_DISABLE_MOE_QMV_METAL`, `FAST_SILICON_ALLOW_QUANTIZED_ROUTER`, `FAST_SILICON_STRICT_ROUTER_DTYPE`.

---

## 9. `packages/fast-qwen3`

### 9.1 Architectural Designs
- **Unified Hybrid Qwen3.5 & Qwen3.6 Engine (`FastQwen3Engine`, `FastQwen3Model`)**: Covers dense (`0.8B`, `2B`, `4B`, `9B`, `27B`) and sparse MoE (`35B-A3B` Qwen3.5/3.6) hybrids (`3/4` `GatedDeltaLayer` linear attention + `1/4` gated GQA `FullAttentionLayer` with `0.0`-ULP `[Q|Gate]` split, `SpecBucketedLinearGroup` per-layer projection fusion, and `SparseMoeBlock` with FP32 top-k softmax over unquantized router). Wires Chunkwise WY GDN prefill (`gdn_chunkwise_wy="auto"`, fail-closed default) + algebraic `seg_flags` reset (including guarded `L5` `__new__` loaders) and **`forward_hidden_stateless_rk3`** (`stateless_flash_sdpa=True`) for RK3 ODE-damped mid-layer looping (backing `GenRMScorer` audit mode).
- **Adaptive Long-Context Prefill & UMA-Gated BF16 `defer_seal_active` (`engine.py`)**: Decouples `B=1` `_prefill_tail_chunked` from 256-token `PrefixTree` chunk boundaries via `_resolve_prefill_chunk_size` (`1024` on Apple9/low-RAM/MoE/tight-UMA, `2048` on high-RAM dense Apple10; preserves 256-token chunks when writing prefix nodes), enables UMA-gated `QuantizedKVCache` BF16 deferred sealing (`defer_seal_active`, single-pass striped seal + lossless warm `Sink8+Hot32` rollback + clean abort discard), and runs Apple9 `D >= 256` FP32-score-budgeted causal Q-tiling.
- **`SessionSuffixTree -> Lazy-Catchup Neural MTP` Cascade (`mtp_drafter.py`, `engine.py`)**: Integrates hoisted `CascadeRouterState` + `Qwen3MtpCatchupController` + atomic **`_MatcherRoundTx`** (zero-clone rollback with automatic `deep_copy` promotion, fail-open non-poisoning transaction rollback preserving `WhitespaceGuard` state/history and zero-ref KV snapshots, `K=0` router rollback, quantized `copy_buffers` fail-closed guard, and dense `"session_suffix_linear_fallback"` backend). Also loads native `mtp.*` / `optiq/mtp.safetensors` with zero-GEMM GDN rollback, thinking budgets (`validate_thinking_budget`), and `_reasoning` schema injection.
- **Continuous Rolling Hybrid Batching & Multimodal (`rolling.py`, `multimodal_batch.py`, `multimodal_rolling.py`)**: `RollingHybridCache` (`RollingDeltaSlotCache` + `RollingKVCache`) with shared-prefix `HybridPrefixSnapshot`, `PrefixTree` RAM + `PrefixDiskStore` L2 (`prefix_disk_snapshot_stride=2`), batched `FastQwen35VisionModel` + 3D M-RoPE chunked prefill, compacting decode waves, and batched speculative PLD (`B=2..8`) + continuous rolling multimodal decode.
- **Zero-Spike Lattice & KKT Loaders (`_l5_loader.py`, `packager.py`)**: Direct shard-skipping `l5_dir` loader (`l5_box_g64` and `l5_d8_g128_{3,4}bpw`), `xort_dir` installer, `proud_basis` adapter, `PermutedTiedEmbedding` (leading-slice head routing), and `fast-hutchinson-kkt` mixed-bit RTN checkpoint packager (`pack-kkt`).

### 9.2 Custom Kernels & Accelerators
- **Metal (`src/fast_qwen3/rolling.py`)**:
  - `fast_qwen3_flash_decode_1pass`, `fast_qwen3_flash_decode_split_p1`, `fast_qwen3_flash_decode_split_p2`: Slot-indexed rolling FlashDecoding (single-pass and split-K two-pass).
- **Shared Metal / NAX Kernels (`_mpp_linear.py`, `kernels.py`)**:
  - Delegates GDN decode/prefill/Chunkwise WY/ReplaySSM to `fast_shared.gdn_kernels`, zero-spill quantized KV decode to `fast_shared._kv_decode_metal`, KV sketching to `fast_shared.kv_sketch`, `L_5` & `L_5/d D_8^4` to `fast_shared.l5_metal` / `fast_shared.l5_d8`, `XOR-Trellis` to `fast_shared.xor_trellis_metal`, and Apple10 NAX `W4A8`/`W8A8` prefill to `QwenMppPackState` (`fast_shared.mpp_linear`).

### 9.3 Codecs, Quantization & Cache Formats
- **Model Presets & Weights (`paths.py`)**: `0.8b`, `2b`, `4b` (`Qwen3.5-4B-OptiQ-4bit` default), `9b`/`9b-optiq`, `27b`, `35b-a3b` (`Qwen3.6-35B-A3B-4bit` / `Qwen3.5-35B-A3B-4bit`), `BF16` (`0.8b-bf16`, `4b-bf16`), mixed-bit `OptiQ`/`KKT` (`3/4`-bit `g64`), `l5_dir` (`l5_box_g64`, `l5_d8_g128_{3,4}bpw`), `xort_dir`, optional `ColdLMHead` and `QwenVocabRemapper` (untied `9B`/`35B-A3B`).
- **Caches**: `GrowingKVCache` (`bf16`, `q8`, `q4_quarot` with `defer_seal_active`, `SketchKVCache` when `kv_sketch_k` set & `len >= 16384`); GDN state (`fp32`, `bf16`, `int8_blk32`, `int8_ef4`); `HybridPrefixSnapshot` (block-32 INT8 GDN + BF16 conv + KV slices).

### 9.4 Public Settings, CLI Flags, Env Vars & Auto-Triggers
- **Constructor (`FastQwen3Engine`)**: `default_mode="auto"`, `default_enable_thinking=False`, `default_thinking_budget=0`, `prefix_cache_mb="auto"`, `prefix_disk_budget_mb=2048`, `prefix_disk_snapshot_stride=2`, `prefix_disk_snapshot_codec="auto"`, `suffix_cascade="auto"`, `session_drafter_max_bytes=4 MiB`, `max_drafter_sessions=8`, `kv_i8="auto"`, `kv_sketch_min_len=16384`, `kv_sketch_n_sinks=16`, `kv_sketch_n_local=128`, `mlx_cache_limit_mb=256`, `allow_oversubscribe=False`, `l5_backend="auto"`, `fp32_router=True`.
- **Auto-Triggers**:
  - **Adaptive Prefill Chunk & Defer-Seal (`engine.py`, `kv_quant.py`)**: `_resolve_prefill_chunk_size` selects `1024` (`Apple9` / low-RAM / MoE / tight-UMA) or `2048` (high-RAM dense `Apple10`), overridable via `FAST_SILICON_QWEN3_PREFILL_CHUNK`; BF16 KV defer-seal auto-gates on `should_defer_seal_bf16_kv` (`2.5x` UMA headroom), disabled by `FAST_SILICON_DISABLE_KV_DEFER_SEAL=1`.
  - **Apple10 NAX MPP (`_mpp_linear.py`)**: Auto-enabled for `W4A8` (`K,N >= 1536`, `K*N >= 8M`, `M >= 128`). `W8A8` opt-in (`FAST_SILICON_QWEN3_MPP_W8A8=1` or `FAST_SILICON_MPP_W8A8=1`): triggers at `M >= 64` for large (`K,N >= 1536`, `K*N >= 8M`) and `M >= 128` for medium (`min >= 1024`, `max >= 3584`, `K*N >= 3.6M`).
  - **GDN State & WY Mode**: Via `fast_shared.gdn_kernels.resolve_gdn_state_mode` (`int8_ef4` at `B >= 8`, or `B >= 4` on `<= 28 GiB`; `fp32` otherwise); `gdn_chunkwise_wy="auto"` stays fail-closed unless `FAST_SILICON_GDN_CHUNKWISE_WY=1`.
  - **Double-Quant Guard (`QwenDoubleQuantError`)**: Blocks destructive 2-pass `dequant -> merge LoRA -> 4-bit requant`.
- **CLI (`fast-qwen3`)**: `setup-weights`, `generate`, `extract`, `parquet`, `serve`, `bench`, `pack-lattice` (`--l5-codec {l5_box_g64,l5_d8_g128_4bpw,l5_d8_g128_3bpw}`), `pack-kkt`.
- **Env Vars**: `FAST_QWEN3_HOME`, `FAST_QWEN3_MODEL_DIR`, `FAST_QWEN3_USE_GDN_METAL`, `FAST_QWEN3_GDN_STATE_MODE`, `FAST_SILICON_QWEN3_MPP`, `FAST_SILICON_QWEN3_MPP_W8A8`, `FAST_SILICON_QWEN3_PREFILL_CHUNK`, `FAST_SILICON_MPP_W8A8`, `FAST_SILICON_DISABLE_KV_DEFER_SEAL`, `FAST_SILICON_GDN_CHUNKWISE_WY`, `FAST_SILICON_GDN_WY`.

---

## 10. `packages/fast-qwen4`

### 10.1 Architectural Designs
- **Qwen4 40-Layer Hybrid Architecture (`Qwen4LanguageModel`, `Qwen4-35B-A3B`)**: Combines 4-stream **HyperConnections** (`Qwen4GatedResidual`, `hc_count=4`, `hc_lowrank=256`), `3/4` **GatedDeltaNet** + `1/4` **Qwen Sparse Attention (`QSA`)** (`n_q=16`, `n_kv=2`, `head_dim=256`, 4-head `128D` pooled Lightning Indexer, `compress_ratio=4`, `block_topk=512`), **256-expert Sparse MoE** (`Qwen4SparseMoeBlock` + shared expert, BF16 routing by default and optional FP32 routing), and CPU-ahead **N-gram Per-Layer Embeddings (`PLE`)** (`NGramHasher` 3-gram x 8 heads, `dilated_depthwise_conv1d` `kernel=4, dilation=3`, `PrefillPLEPrefetcher` + 4-way set-associative `ZipfianPackedPLECache`).
- **24 GB Host Cold-Expert Offload & Opt-In `B=6` (`expert_offload.py`, `rolling.py`)**: Fixed-capacity `[S, ...]` unified-memory in-place full-LRU MoE slab (`ColdExpertLayerStore` + `ExpertOffloadPool`) backed by mmap safetensors so 256-expert MoE runs cleanly on `<= 24 GiB` hosts without swap cliffs; `_resolve_max_b_slots` allows opt-in `B=6` on `<= 36 GiB` (`24 GiB`) hosts when `resident_weight_gib <= 15.0` (`_COMPACT_24G_MAX_WEIGHT_GIB`, e.g. `oQ3.25e`/`oQ3e`).
- **`SessionSuffixTree -> Lazy-Catchup Neural MTP` Cascade + PLE Overlap (`mtp.py`, `engine.py`)**: Single-submission device-readable MTP speculative decoding at `B == 1` orchestrated via hoisted `CascadeRouterState`, `LazyMtpCatchupTracker`, `select_dinkelbach_draft_len` (`MOE_C_TGT`, `MOE_SUFFIX_MIN_MATCH_LEN=3`), `MtpCircuitBreaker`, and prompt n-gram fallback (`suffix_cascade="auto"`). `forward_verify_mtp` shares `ple_packed_caches` (`cpu_ple_fast`) and overlaps CPU-ahead PLE prefetch via `next_needs_ple`.
- **Continuous Rolling, Multi-Chunk Prefix, Opt-In RHT-128 Snapshots & Vision (`rolling.py`, `model.py`, `vision.py`, `server.py`, `packager.py`)**: `FastQwen4RollingEngine` with `B=1` seamless handoff (`continue_b1_state`), bounded 2-hit sighting LRU multi-chunk RAM `PrefixTree` reuse (`> 256` tokens), `PrefixDiskStore` L2 (`QSASnapshot`, `DeltaSlotSnapshot`, `PLESnapshot`), opt-in **RHT-128 resting GDN `PrefixTree` snapshots** (`RESTING_GDN_CODEC_RHT128 = "rht128_vint8_g32_fp16"`, `resolve_resting_gdn_codec`, two-phase atomic restore in `Qwen4Cache`), opt-in 27-layer Vision Tower + 3D M-RoPE (`escalate_flagged_ocr_pages` with mixed-capacity wave BF16-indexer gating and fail-closed unallocated 32B attach), `/health` indexer mode diagnostics (`resolved_indexer_mode_b1_{8k,16k,32k}`), and MLX-free-importable streaming offline `oQ3.25e` Zipf-KKT mixed-bit MoE packager (`pack-mixed`) guarded by `optional_locked_swap_window` + `verify_permutation_invariance`.

### 10.2 Custom Kernels & Accelerators
- **Metal (`src/fast_qwen4/`)**:
  - **Single-Token 4-Stream Epilogues (`_decode_kernels.py`, 18 kernels)**: `qwen4_b1_hc_norm`, `qwen4_b1_hc_write_norm[_t]`, `qwen4_b1_hc_down_inject`, `qwen4_b1_hc_up_mix`, `qwen4_b1_hc_read_t`, `qwen4_b1_gdn_rms_gate`, `qwen4_b1_moe_route[_fp32]`, `qwen4_b1_moe_write_norm[_fp32]`, `qwen4_b1_moe_write_norm_t[_fp32]`, `qwen4_b1_moe_write_only_t[_fp32]`, `qwen4_b1_qsa_prep`, `qwen4_b1_qsa_gate`, `qwen4_b1_qsa_build_mask`.
  - **Fused BF16 QSA Indexer (`_qsa_indexer_metal.py`)**: `fast_qwen4_qsa_indexer_score_bf16_mma`.
  - **Slot-Major QSA Prefill (`_qsa_prefill.py`)**: `qwen4_indexed_attention_prefill`, `qwen4_indexed_attention_prefill_q{4,8}_g64*`, `qwen4_indexed_prefill_splitk_reduce_d256`, `qwen4_indexed_prefill_gqa8_bf16_*`, `qwen4_indexed_prefill_gqa8_q{4,8}_g64_*`, `qwen4_indexed_prefill_gqa8_mma_b*` (zero-gather tiled MMA attention over slot-major BF16/quantized KV banks).
  - **LM Head (`_head.py`)**: `qwen4_bf16_output_tiles`, `qwen4_q6_g64_argmax_r*_d*` (fused tiled `Q6_g64` argmax without materializing full 248K logits).
  - **PLE & M-RoPE (`ple.py`, `qsa.py`)**: `qwen4_ple_depthwise`, `qwen4_mrope`.
  - **Shared Metal/NAX + C++17 SIMD**: Uses `fast_shared.qsa_indexer_32b` (`32 B/block`), `fast_shared.kv_sketch` (QSA batched zero-copy block gather), `fast_shared.topk_metal` (`Hist11Exact` Top-K), `fast_shared.moe_qmv_metal`, `fast_shared.e8_lattice`, `fast_shared.l5_metal`, `fast_shared.l5_d8`, `fast_shared.xor_trellis_metal`, `fast_shared.gdn_kernels`, `fast_shared._state_codec_neon` (`rht128_vint8_g32_fp16`), and `fast_shared.cpu_kernels` `ple_fast` (`ple_cache_probe_cpu`, `ple_cache_insert_cpu`, `ple_q4_g32_to_bf16_cpu`).

### 10.3 Codecs, Quantization & Cache Formats
- **Model Presets (`paths.py`)**: `oQ4e` (default: `Qwen4-35B-A3B-oQ4e-mtp`), `oQ3e`, `oQ6e`, `oQ8e`, offline Zipf-KKT `oQ3.25e` (`pack-mixed`), plus lattice/trellis overlays (`e8_dir`, `l5_dir` supporting `l5_box_g64` & `l5_d8_g128_{3,4}bpw`, `xort_dir`, `proud_basis`).
- **PLE Sidecar & Packed Cache (`ple.py`)**: Row-addressable `DiskBackedShardedEmbedding` (`Q4_g32` `80 B/row` packed 4-way LRU cache + optional consolidated PLE sidecar via `build_ple_sidecar`).
- **QSA KV, Indexer & Resting GDN**: `kv_mode in {"auto", "bf16", "q8", "q4_quarot"}` (with BF16 `n_sinks=8` + hot window), `indexer_mode in {"auto", "bf16", "rb2_112_32b", "composed_jensen_32b"}` (`8x` compressed `32 B/block`), opt-in resting GDN `PrefixTree` & disk snapshots (`rht128_vint8_g32_fp16` / `gdn_rht128`).
- **Untied Output Vocab Profiles (`vocab.py`)**: `full` (`248,077`), `latin_141k` (`140,586`), `ascii_128k` (`128,190`) with lossless `ColdLMHead` byte fallback.

### 10.4 Public Settings, CLI Flags, Env Vars & Auto-Triggers
- **Constructor (`FastQwen4Engine`)**: `prefill_chunk_size=512`, `gdn_state_mode="fp32"` (`FastQwen4RollingEngine` defaults to `"int8_ef4"`), `kv_mode="auto"`, `indexer_mode="auto"`, `indexer_jensen_beta=None`, `indexer_transient_bf16_prefill=True`, `load_mtp="auto"`, `load_vision=False`, `e8_backend="auto"`, `l5_backend="auto"`, `l5_fused_swiglu_min_rows=256`, `prefix_cache_mb="auto"`, `prefix_disk_budget_mb=2048`, `prefix_disk_snapshot_stride=2`, `prefix_disk_snapshot_codec="auto"`, `suffix_cascade="auto"`, `session_drafter_max_bytes=4 MiB`, `max_drafter_sessions=8`.
- **Auto-Triggers**:
  - `resolve_qsa_indexer_mode("auto")`: Promotes to `rb2_112_32b` (`indexer_transient_bf16_prefill=True`, `jensen_beta=0.0`, verified 32/32 exact score parity vs BF16 across 8K–16K) when `b_slots == 1` AND `capacity >= 8192` (`QSA_INDEXER_AUTO_MIN_CAPACITY`) AND `index_head_dim == 128`; keeps exact `bf16` below `8K` and for `b_slots >= 2`. Exposed on `/health` as `resolved_indexer_mode_b1_{8k,16k,32k}`.
  - `resolve_qsa_kv_mode("auto")`: Switches to `q4_quarot` when `capacity >= 16384` OR `(b_slots * capacity) >= 65536`; keeps `bf16` below.
  - **QSA BF16 Sparse MMA Cutoff (`qsa.py`, `_qsa_prefill.py`)**: Engages tiled `gqa8_mma` when `sub_b * t >= _GQA8_MMA_MIN_BT` (`16`) AND `sub_key_len >= _BF16_MMA_SPARSE_MIN_KEYS` (`3072`).
  - `_resolve_max_b_slots` (`rolling.py`): `8` on `>= 36 GiB`, opt-in `6` on `< 36 GiB` when `resident_weight_gib <= 15.0`, else `4`.
  - `resolve_cold_expert_offload_ratio("auto")`: Activates `0.20` (`DEFAULT_24GB_OFFLOAD_RATIO`, max `0.75`) on `host_ram_gib <= 24.5` (for `num_experts >= 16`); `0.0` above `24.5 GiB`.
  - `should_use_ple_mmap("auto")`: `True` when `profile == "interactive"` OR `host_ram_gib < 64`. `should_use_ple_nocache("auto")`: `True` on `<= 36.0 GiB` UMA. `recommended_ple_cache_bytes`: `64 MiB` (`<= 24 GiB`), `128 MiB` (`> 24 GiB`).
  - `recommended_mtp_draft_k`: Strictly `B == 1` (`0` for `B != 1`): `K=3` on `Apple10` NAX; `K=4` (prose) / `K=3` (grammar) on `Apple9`.
- **CLI (`fast-qwen4`)**: `generate`, `chat`, `extract-parquet`, `extract-jsonl`, `serve`, `bench`, `pack-mixed`, `pack-lattice` (`--l5-codec {l5_box_g64,l5_d8_g128_4bpw,l5_d8_g128_3bpw}`), `ocr`.
- **Env Vars**: `FAST_QWEN4_HOME`, `FAST_QWEN4_MODEL_DIR`, `FAST_QWEN4_PLE_PATH`, `FAST_SILICON_MOE_QMV_B1`, `FAST_SILICON_DISABLE_MOE_QMV_METAL`, `FAST_SILICON_ALLOW_QUANTIZED_ROUTER`, `FAST_SILICON_STRICT_ROUTER_DTYPE`.

---

## 11. `packages/fast-gpt-oss`

### 11.1 Architectural Designs
- **Bare-Metal `openai/gpt-oss-20b` Engine (`FastGptOssModel`, `FastGptOssEngine`)**: 24-layer MoE (`hidden=2880`, `intermediate=2880`, `n_q=64`, `n_kv=8`, `head_dim=64`, `32` local experts top-4, alternating `SWA-128` + full attention with learned attention sinks and YaRN RoPE `base=150000, factor=32, orig_ctx=4096`, clipped SwiGLU `limit=7.0, alpha=1.702`), with streamed per-shard safetensors loading (`mx.clear_cache()` per shard) and decoupled `B=1` wave GC (`mx.clear_cache()` separated from stop-the-world `gc.collect()`).
- **Hydragen v2 Shared-Prefix + SWA-128 Wave Execution**: Splits batches along longest common prefix (`split_lcp_ids`, `min_prefix_cache_tokens=8`), caches shared prefix KV in `PrefixTree` (+ optional `PrefixDiskStore` L2), computes shared-prefix attention via tiled MMA/NAX (`hydragen_p1_{mma,nax}`) fused with variable-length suffix attention (`hydragen_p2_varlen`), and manages `SWA-128` ring caches.
- **Harmony Protocol, Rolling SSE & Two-Pass Thinking (`tokenizer.py`, `grammar.py`, `server.py`)**: Rust `tokenizers` Harmony chat templating (`reasoning_effort` `low`/`medium`/`high`, `parse_harmony_output`) + spaced-JSON `llguidance` `GrammarHelper` with `WhitespaceGuard` + `ColdLMHead` (`use_cold_lm_head=True`) + rolling SSE backend with `--idle-unload-sec`.

### 11.2 Custom Kernels & Accelerators
- **Metal (`src/fast_gpt_oss/kernels.py`)**:
  - **Normalization & RoPE**: `rmsnorm_bf16_to_f16`, `rmsnorm_bf16_to_f16_f32`, `rmsnorm_bf16_to_bf16_f32`, `yarn_rope_split_b`.
  - **Hydragen v2 & SWA-128 Attention**: `hydragen_p1_mma` (`Apple9` / `Apple10`), **`hydragen_p1_nax`** (**Apple10+ NAX** tensor-op shared-prefix pass), `hydragen_p2_varlen`, `swa128_decode`, `swa128_prefill_mma`.
  - **Unified MXFP4 / Affine-Q4 MoE (Apple9 + Apple10 NAX)**: `moe_build_tiles` (`moe_hot_threshold=8`), `moe_batch_gu_unified` (fused gate+up + clipped SwiGLU), `moe_batch_dn_unified`, `moe_reduce4_resid_bf16` (4-expert weighted reduction + residual add); plus **Apple10+ NAX exact-`bfloat` zero-`tg_x` `BK=64` `NAXTile` MXFP4 MoE kernels** (`moe_build_nax_tiles`, `moe_gu_swiglu_nax_bm32_bn16`, `moe_dn_nax_bm32`, `moe_gu_swiglu_nax_bm64_bn32`, `moe_dn_nax_bm64`) paired with compiled `_nax_moe_combine_c`.

### 11.3 Codecs, Quantization & Cache Formats
- **Weights**: Native `MXFP4` (`E2M1` + `UE8M0` scales, `~11.3 GiB` total) and `Affine-Q4` checkpoints (`infer_affine_quant_spec`, `pack_gpt_oss_layer_tensors`).
- **Asymmetric Output Vocab Pruning (`O200kVocabRemapper`)**: Keeps full `201,088` input embeddings (`FULL_VOCAB_SIZE=201088`) while optionally pruning output `lm_head` to `DEFAULT_KEPT_VOCAB_SIZE=131,072` with `ColdLMHead` lossless fallback.
- **Prefix Caches**: `PrefixTree` RAM (`prefix_cache_mb="auto"`, `256`-token chunks) + optional `PrefixDiskStore` (`2048 MiB` default).

### 11.4 Public Settings, CLI Flags, Env Vars & Auto-Triggers
- **Constructor (`FastGptOssEngine` / `FastGptOssModel`)**: `vocab_out=None`, `default_reasoning_effort="low"`, `default_mode="auto"` (`auto`/`b1`/`batched`), `min_prefix_cache_tokens=8`, `prefix_cache_mb="auto"`, `prefix_disk_budget_mb=2048`, `max_grammar_cache_entries=64`, `use_cold_lm_head=True`, `compile_kernels=True`, `allow_quantized_router=True`.
- **Auto-Triggers**:
  - `recommended_max_wave_batch` (UMA wave clamping to avoid swapout over `~11.3 GiB` weights): `8` (`<= 18 GiB`), `16` (`<= 26 GiB`), `32` (`<= 36 GiB`), `64` (`> 36 GiB`); trailing `mx.clear_cache()` gated on `n_docs >= 8` and `> 256 MiB` Metal cache.
  - `select_gpt_oss_plan`: `mode="auto"` selects `b1` for `n_docs <= 1`, `batched` (clamped on `<= 26 GiB`) for `n_docs > 1`.
  - **Apple10 NAX Dispatch (`_detect_m5_nax_moe`)**: Automatically compiles & dispatches `hydragen_p1_nax` and `NAXTile` MXFP4 MoE kernels on `Apple10` (unless `MLX_METAL_NO_NAX=1`), gating MoE NAX at `n_tok >= MOE_NAX_MIN_TOKENS` (`24`, `BM=32`) and promoting to `BM=64` at `n_tok >= MOE_NAX_BM64_MIN_TOKENS` (`192`).
  - `moe_hot_threshold=8` in `KernelSpec` splits hot vs cold expert tiling inside `moe_build_tiles`.
- **CLI (`gpt-oss`)**: `setup-weights`, `generate`, `extract`, `parquet`, `serve` (`--idle-unload-sec`), `verify`, `bench`.
- **Env Vars**: `FAST_GPT_OSS_HOME`, `MLX_METAL_NO_NAX`, `FAST_SILICON_ALLOW_QUANTIZED_ROUTER`, `FAST_SILICON_STRICT_ROUTER_DTYPE`.

---

## Appendix: Consolidated Environment Variable Reference

| Category | Environment Variables |
| --- | --- |
| **Paths & Artifacts** | `FAST_ARTIFACTS_ROOT`, `FAST_BGE_SMALL_HOME`, `FAST_EMBEDDINGGEMMA2_HOME`, `FAST_EMBEDDINGGEMMA2_OPENINFINITY_DIR`, `FAST_EMBEDDINGGEMMA2_VISION_DIR`, `FAST_PPLX_HOME`, `FAST_DECISION_MODELS_HOME`, `FAST_DECISION_MODELS_ARTIFACTS_DIR`, `FAST_DECISION_MODELS_LAYA_DIR`, `FAST_DECISION_MODELS_KEV_DIR`, `FAST_DECISION_MODELS_KEV_4B_DIR`, `FAST_OCR_HOME`, `FAST_OCR_MODEL_DIR`, `FAST_OCR_OVIS3_MODEL_DIR`, `FAST_OCR_OVIS3_X4V_MODEL_DIR`, `FAST_OCR_GFM_MODEL_DIR`, `FAST_OCR_PREFER_GFM`, `FAST_GEMMA4_HOME`, `FAST_QWEN3_HOME`, `FAST_QWEN3_MODEL_DIR`, `FAST_QWEN4_HOME`, `FAST_QWEN4_MODEL_DIR`, `FAST_QWEN4_PLE_PATH`, `FAST_GPT_OSS_HOME`, `FAST_SILICON_CACHE_DIR`, `FAST_SHARED_MESC_CACHE_DIR`, `FAST_SHARED_STATE_CODEC_CACHE_DIR`, `FAST_SILICON_OUTCOME_CACHE`, `FAST_SILICON_OUTCOME_LOCKFILE`, `FAST_SILICON_EXTERNAL_EVAL_JSONL` |
| **Metal / NAX / Kernel Overrides** | `MLX_METAL_NO_NAX`, `MLX_ENABLE_TF32`, `USE_OS_COREAI`, `FAST_SILICON_MPP_W8A8`, `FAST_SILICON_QWEN3_MPP`, `FAST_SILICON_QWEN3_MPP_W8A8`, `FAST_SILICON_QWEN3_PREFILL_CHUNK`, `FAST_SILICON_PPLX_MPP`, `FAST_SILICON_MOE_QMV_B1`, `FAST_SILICON_DISABLE_MOE_QMV_METAL`, `FAST_SILICON_DISABLE_KV_DECODE_METAL`, `FAST_SILICON_DISABLE_KV_DEFER_SEAL`, `FAST_SILICON_DISABLE_KV_DEQUANT_EVAL`, `FAST_SILICON_DISABLE_ZERO_COPY_GATHER`, `FAST_SILICON_GDN_CHUNKWISE_WY`, `FAST_SILICON_GDN_WY`, `FAST_QWEN3_USE_GDN_METAL`, `FAST_QWEN3_GDN_STATE_MODE`, `FAST_PPLX_STATE_DTYPE`, `FAST_PPLX_VARLEN_PACK`, `FAST_PPLX_GDN_TILE_ROWS`, `FAST_PPLX_DISABLE_MX_FAST_GDN`, `MLX_GDN_PACKED`, `FAST_GEMMA4_DISABLE_KEQV_V_ONLY`, `FAST_GEMMA4_PLE_TIER_PROFILE`, `FAST_SILICON_ALLOW_QUANTIZED_ROUTER`, `FAST_SILICON_STRICT_ROUTER_DTYPE` |
| **CPU SIMD & Safety** | `FAST_SILICON_CPU_ONLY`, `FAST_SILICON_CPU_BACKEND`, `FAST_SILICON_MULTI_ISA`, `FAST_SILICON_AVOID_SKYLAKE_AVX512`, `FAST_SILICON_DISABLE_NEON_INDEX`, `FAST_SILICON_CXX`, `FAST_EMBED_EG2_AMX`, `FAST_SILICON_EG2_CPU_BACKEND`, `FAST_SILICON_NO_HW_WARN` |
| **Scheduler & Locking (`fast-worker`)** | `FAST_WORKER_URL`, `FAST_WORKER_TOKEN_FILE`, `FAST_WORKER_TOKEN`, `FAST_WORKER_STATE_DIR`, `FAST_WORKER_BASE_REPO_DIR`, `FAST_WORKER_DELEGATE`, `FAST_WORKER_DVFS_PREWARM`, `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`, `FAST_WORKER_JOB_ID`, `FAST_WORKER_NODE_ID`, `FAST_SILICON_GPU_LOCK_PATH`, `FAST_SILICON_GPU_LOCK_HELD`, `FAST_SILICON_GPU_LOCK_HELD_PATH`, `M4_GPU_LOCK_HELD` |
