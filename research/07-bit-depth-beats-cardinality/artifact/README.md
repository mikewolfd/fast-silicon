# Paper #7 Artifact Suite (`research/07-bit-depth-beats-cardinality/artifact/`)

Self-contained verification scripts, compiled C++ ARM64 NEON kernels, multi-model evaluation harnesses, and sanitized JSON receipts backing **Paper #7: *Bit-Depth Beats Cardinality: Spectral and Spherical Limits of Multi-Vector MaxSim Compression and Exact Pruning***.

All scripts read external embedding bundles strictly through CLI flags (`--e1-dir`, `--e2-dir`, `--embs-dir`, etc.) with zero hardcoded local paths or hostnames, and all paper figures (`../figures/generate_figures.py`) read exclusively from `artifact/receipts/*.json`.

---

## 1. Quick Verification (Zero External Data Needed)

Run these commands from `research/07-bit-depth-beats-cardinality/`:

```bash
# 1. Tier-1 Zero-Float Pure-Stdlib Proof Verifier (8/8 checks, AST-audited 0 floats, ~0.2 s)
python3 -S -B artifact/verify_stdlib.py

# 2. Tier-2 SymPy (20/20), 50-dps mpmath.iv (7,500 cells), 10^6-pair zero-sqrt audit,
#    & 555-cluster synthetic spherical-Gaussian radial/snapped-vertex parity (~14 s;
#    add --e2-dir <path> to also replay the 6-suite FISTA-1000 check)
python3 artifact/verify_all.py --no-write

# 3. Compiled C++ ARM64 NEON v3 + Probabilistic RaBitQ/SiftMax Unit & Edge-Case Tests
#    (compiles maxsim_cap_neon_v3.cpp with -O3 -std=c++17 -mcpu=native -Wall -Wextra)
python3 artifact/bench_neon_v3_abba.py --self-test-only

# 4. Regenerate all 4 vector Okabe-Ito PDF figures directly from artifact/receipts/*.json
python3 figures/generate_figures.py

# 5. Strict LaTeX, BibTeX (46/46 keys), and Repository Leak Linter
python3 lint_latex.py --strict main.tex references.bib
```

---

## 2. File Inventory

### Proof & Convergence Verifiers
- `verify_stdlib.py` — Pure Python stdlib verifier (`python3 -S -B`) that AST-audits itself for **zero float literals and zero `float()` calls**, certifying Fact 0 and Theorems 1–4, 6–11 in exact `fractions.Fraction` arithmetic (including exact rational $S^4$ and $S^1$ cross-polytope tightness witnesses for Theorem 4) plus 50-digit string-initialized `decimal.Decimal` ($\phi_{1\mathrm{b}} = 37.07143502^\circ$, $Q=4$ survival $1 - p^4$). Emits `receipts/verify_stdlib_receipt.json`.
- `verify_all.py` — Tier-2 verifier running 20 exact SymPy symbolic zero identities, 7,500 50-dps `mpmath.iv` interval dominance cells, 1,000,000-pair adversarial FP64 & FP32/FP16-chord audits (`0` false prunes), 555-cluster synthetic spherical-Gaussian ($d \in \{4, 16, 64, 256\}$) radial/snapped-vertex parity, and (when `--e2-dir` is provided) 1,000-iteration FISTA exact-convexity audits across all 6 sub-chunk suites. Emits `receipts/verify_all_receipt.json`.

### Multi-Encoder Extraction & Iso-Byte `.vpack v3` Evaluators
- `eval_vpack_vs_coresets.py` — Wave 1A evaluator benchmarking all four production `.vpack v3` codecs (`gw1b_1bQ`, `gw1b_4bQ`, `pq4d_c16`, `e8_2b`, `l5_r4` via `fast_shared.vpack_compressed.CompressedVPackIndex`) against `Mean`, spherical $k$-means++, Ward & Average hierarchical token pooling, `CH-FPS`, `D3`, `FacLoc-p2`, and multi-seed `MUVERA` (with `R@100`) across 8 Wave 1A suites. Emits `receipts/wave1a_vpack_vs_coresets.json`.
- `extract_colbert_m5.py` — Standalone PyTorch + Transformers extractor for `colbert-ir/colbertv2.0` (MIT, `BertModel` + 128D linear, masked 32-token queries) and `lightonai/GTE-ModernColBERT-v1` (Apache-2.0, `ModernBertModel` + 128D linear, unexpanded ragged queries) with MPS fp32-vs-fp16 parity gates and `NanoSciFact` sanity gating.
- `extract_nanobeir_mlx_m5.py` — MLX extractor for `FastPplx` (`pplx-embed-v2-context-0.6b`, $D=1024$) and `EmbeddingGemma-2` ($D=768$) across all 13 `NanoBEIR-en` tasks (`sub_chunk_chars=256`).
- `eval_wave2a_multimodel.py` — Wave 2A 58-cell multi-model iso-byte evaluator across all 4 encoders (`ColBERTv2`, `GTE-ModernColBERT-v1`, `EmbGemma-2`, `FastPplx`), incorporating zero-norm empty-document compaction for unit-sphere Sabin–Gray indexing, zero-extra-byte cone-normalized `MUVERA` (`l2doc` and `l2bucket`), `cone_stats`, and 10,000-resample pooled 649-query paired bootstraps. Emits `receipts/wave2a_multimodel_vpack_vs_coresets.json`.

### Compiled C++ ARM64 NEON `v3` & `RaBitQ`/`SiftMax` Benchmark Suite
- `maxsim_cap_neon_v3.cpp` — Production-hardened ARM64 NEON C++17 kernel library (dynamic `std::vector` workspaces, all 12 empty-document guards, `Q=0` and zero-norm query guards, fail-closed `e1v3_should_use_cap_pruning` auto-gate) exporting matched exact baselines (`e1v3_baseline_int8_doc_topk`, `e1v3_baseline_fp16_doc_topk`), exact zero-`sqrt` spherical-cap kernels, and a compiled 4-bit bitplane NEON popcount probabilistic `RaBitQ`/`SiftMax` pruner (`e1v3_rabitq_siftmax_doc_topk`) supporting both $n_q=1$ and ragged multi-token ColBERT queries.
- `bench_neon_v3_abba.py` — Fresh-process paired `A->B->B->A` harness (`3 × 4 = 12` subprocesses/cell, SHA-256 bit-identical top-10 checksum verification, per-arm swap telemetry, `t_sigma` sweep including deterministic `t_sigma = inf`). Emits `receipts/wave2a_neon_v3_and_siftmax_abba.json`.

### Archived Sanitized Receipts (`artifact/receipts/`)
1. `verify_stdlib_receipt.json` — Tier-1 zero-float proof certificate (`8/8` PASS, including exact rational $S^4$/$S^1$ cross-polytope tightness witnesses).
2. `verify_all_receipt.json` — Tier-2 SymPy, 50-dps interval, $10^6$-pair, 555-cluster synthetic radial/snapped-vertex parity, and FISTA-1000 certificate (`5/5` PASS).
3. `wave1a_vpack_vs_coresets.json` — Long-context sub-chunk 8-suite `.vpack v3` vs. coreset & `MUVERA` receipt (`260` phase-diagram points).
4. `wave2a_multimodel_vpack_vs_coresets.json` — 58-cell 4-encoder `NanoBEIR-13` + long-suite receipt.
5. `wave2a_neon_v3_and_siftmax_abba.json` — 58 unique ABBA pairs / 696-subprocess ARM64 NEON `v3` + `RaBitQ`/`SiftMax` receipt.
6. `jensen_bias_audit.json` — Multi-token `ColBERTv2` & `ModernColBERT` `NanoSciFact` RaBitQ 4-bit Jensen upward-bias diagnostic receipt.
7. `e1_stage0_corpora_summary.json` — Sanitized 11-regime exact-pruning summary, medoid & adaptive $K$-cap probe, Hausdorff $\sqrt{2}$ audit, direct Adam probe, and uniform bit-quantization summary.

---

## 3. Full Replay Commands (With Cached Embeddings & `.venv`)

```bash
# Sub-chunk production .vpack v3 vs. coresets (requires fast_shared + E1/E2 embedding bundles)
.venv/bin/python artifact/eval_vpack_vs_coresets.py \
  --e2-dir <path-to-e2-bundles> \
  --e1-dir <path-to-e1-bundles> \
  --out artifact/receipts/wave1a_vpack_vs_coresets.json

# Four-encoder x NanoBEIR-13 + LB-4K + 2WikiMQA evaluation
.venv/bin/python artifact/eval_wave2a_multimodel.py \
  --embs-dir <path-to-extracted-npz-dir> \
  --e1-dir <path-to-e1-bundles> \
  --e2-dir <path-to-e2-bundles>

# Compiled ARM64 NEON v3 exact-cap + RaBitQ/SiftMax fresh-process ABBA benchmark
.venv/bin/python artifact/bench_neon_v3_abba.py \
  --e1-dir <path-to-e1-bundles> \
  --embs-dir <path-to-extracted-npz-dir> \
  --out artifact/receipts/wave2a_neon_v3_and_siftmax_abba.json

# Multi-token Jensen upward-bias diagnostic receipt
.venv/bin/python artifact/bench_neon_v3_abba.py \
  --jensen-audit-only \
  --embs-dir <path-to-extracted-npz-dir> \
  --jensen-out artifact/receipts/jensen_bias_audit.json
```

---

## 4. Building the Manuscript (`main.pdf`)

From `research/07-bit-depth-beats-cardinality/`:

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
rm -f main.aux main.bbl main.blg main.log main.out
python3 lint_latex.py --strict main.tex references.bib
```
