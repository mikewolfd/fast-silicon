# Artifact & Reproduction Guide — Paper #8

Complete CPU, formal-math, GPU extraction, pre-registration, blind evaluation, figure generation, and manuscript-linting artifact for:

> **Sinks Vanish, Detectors Still Fail: Architectural Sink Dissociation, Pre-Registered Blind Falsification, and Zero-Cost Conformal Risk Control in Document OCR VLMs**

All paths below are relative to `research/08-gated-vlms-attention-hallucination/`. Every CLI invocation has been verified directly against each script's `argparse` interface.

---

## 1. Directory Inventory

| Path | Role | Runtime Dependencies |
| --- | --- | --- |
| `artifact/verify_stdlib.py` | Tier-1 zero-float AST-audited exact rational (`fractions.Fraction`) & 60-digit string-initialized `decimal.Decimal` verifier for Theorem 1, Theorem 2 Split-CRC, tightened `SCRC-I-DKW`, and exact Sun & Xu DeLong parity + `se==0` guard (supports `--check` / `--no-write` read-only audit) | Pure Python 3.12+ stdlib (`python3 -S -B`) |
| `artifact/verify_all.py` | Tier-2 NumPy Monte Carlo stress suite (`15,000` softmax TV trials + `2,000` gated output trials; supports `--check` / `--no-write` read-only audit) | Python 3.12+ + `numpy` |
| `artifact/test_wave2b_pipeline_cpu.py` | End-to-end & adversarial CPU test suite (`7/7` tests: manifest `doc_group_id` isolation, DeLong + `se==0` guard, P0-1 lossless tie test, P0-2 `2,000`-trial adversarial SCRC counterexamples at $n\in\{120, 500\}$, canonical error labels, sign-consistent BH-FDR, unconditional firewall, `33`-model `10,000`-resample speed check, committed `bundle_v2` `strict_hash=True` + tamper checks) | Python 3.12+ + `numpy`, `pyarrow` |
| `artifact/extract_vlm_attention.py` | Universal $O(1)$-memory streaming attention & confidence hook (`0` `p_vis_overflow`, bit-exact parity, Chuang et al. mean-normalized Lookback, Huang et al. off-diagonal row-renormalized OPERA, exclusive `fcntl.flock` GPU serialization with UMA/swap enforcement & sanitized hardware provenance) | Apple Silicon macOS + `mlx`, `mlx-vlm`, `pillow`, `pypdfium2`, `pyarrow`, `numpy` |
| `artifact/score_wave1b.py` | Decoupled CPU OCR scorer for Wave 1B Canary (`puredocbench_en`, `olmocr_bench`) | `fast_shared.outcome_eval` (CPU only) |
| `artifact/analyze_wave1b.py` | Wave 1B paired `clean -> real` Wilcoxon shifts, hard-60 discrimination, and Outcome A vs. Outcome B causal fork evaluator | Python 3.12+ + `numpy` (`scipy` optional) |
| `artifact/build_wave2b_manifest.py` | Immutable SHA-256-sealed Wave 2B manifest builder (`120 Fit / 120 Cal / 120 Blind` + `20 fit_clean / 40 blind_clean` + `30 cord_v2` = `450` images + `ctrl240` = `240` images; `<= 1` item per `doc_group_id`; `23` hard zero-overlap assertions) | Python 3.12+ + `pyarrow` |
| `artifact/score_wave2b.py` | Decoupled CPU scorer for all 5 Wave 2B suites (`puredocbench_en`, `olmocr_bench`, `omnidocbench_en`, `fintabnet_otsl` with `teds_s`, `cord_v2` with `score_md` + `score_struct` + `format`) emitting strictly separated per-split JSONLs | `fast_shared.outcome_eval` + `pyarrow` (CPU only) |
| `artifact/freeze_preregistration.py` | Zero-peeking pre-registration freezer: fits 10 L2-logistic models on `Fit` alongside 23 raw scalars (`33` frozen detectors), calibrates lossless float64 Split-CRC, `SCRC-I-DKW`, `SCRC-PAC-RCPS`, and `SCRC-PAC-DKW` thresholds strictly on `Cal` (`--use-ctrl240` for `U4`) | Python 3.12+ + `numpy` |
| `artifact/evaluate_wave2b_blind.py` | Single-shot blind evaluator supporting both single-model JSON and `paper08_wave2b_preregistration_bundle_v2` (`--model-key`) under `strict_hash=True`: Sun & Xu DeLong 95% CIs + `10,000`-resample stratified paired bootstrap, AUPRC, FPR@95%TPR, `esc@R80/R90`, tie-invariant AURC/AUARC, zero-shot CRC/SCRC evaluation, sign-consistent BH-FDR audit, paired `clean -> real` counterfactual (`score` raw + `canonical_score` valid-aware), 4-way taxonomy, `cord_v2` Simpson ablation | Python 3.12+ + `numpy` (`scipy` optional) |
| `artifact/run_wave2b_bundle.py` | Tracked deterministic 6-VLM bundle driver (`--freeze`, `--evaluate`, `--check`): read-only `--check` verifies Commit A `bundle_sha256` + all 6 inner `preregistration_sha256` + Commit B `summary_sha256` and replays both Fit+Cal freezing and single-shot Blind evaluation from the 6 `wave2b_pages_*.jsonl` files with `0` mismatches | Python 3.12+ + `numpy`, `scipy` |
| `artifact/receipts/wave2b_hardware_provenance.json` | Sanitized Apple M5 (`Apple10` / NAX, 24 GiB UMA) hardware/runtime provenance and per-model exclusive-lock telemetry (`swap_delta_mib <= 0`, `any_p_vis_overflow == false`) across all 6 Wave 2B runs | Archived JSON receipt |
| `figures/generate_figures.py` | 100% receipt-driven Okabe-Ito vector PDF figure generator (`fig1`–`fig4`) | Python 3.12+ + `numpy`, `matplotlib` |
| `lint_latex.py` | Unified LaTeX, BibTeX (`0` unused keys under `--strict`), repository leak hygiene, and strict JSON/JSONL receipt auditor (`allow_nan=False`, `p_vis_overflow==False`, `swap_delta_mib<=0`) | Pure Python 3.12+ stdlib |

---

## 2. Fast CPU-Only Verification (No GPU Required, ~2 Minutes)

Run all formal mathematical proofs, adversarial statistical tests, Wave 1B replay, and hygiene audits strictly on CPU:

```bash
# 1. Tier-1 zero-float exact rational & 60-digit Decimal math verification (read-only --check)
python3 -S -B artifact/verify_stdlib.py --check

# 2. Tier-2 NumPy Monte Carlo stress suite (15,000 TV + 2,000 gated output trials, read-only --check)
python3 artifact/verify_all.py --check

# 3. Full Wave 2B pipeline, bundle tamper & adversarial CPU self-test suite (7/7 tests)
python3 artifact/test_wave2b_pipeline_cpu.py

# 4. Read-only end-to-end replay of Commit A pre-registration + Commit B single-shot blind summary (0 mismatches)
python3 artifact/run_wave2b_bundle.py --check

# 5. Recompute Wave 1B 6-model Canary summary from archived per-page JSONLs
python3 artifact/analyze_wave1b.py \
  --receipts-dir artifact/receipts \
  --models U1_lightonocr2 U2_glm_ocr U4_qwen3_vl_4b U3_gemma4_e2b G1_ovisocr3_x4v G2_lightonocr3_4b \
  --out-json artifact/receipts/wave1b_canary_summary.json \
  --n-boot 2000

# 6. Unified BibTeX, leak-hygiene, and strict JSON/JSONL receipt audit
python3 lint_latex.py --bib-only
```

---

## 3. Reproducing Wave 1B & Wave 2B GPU Extraction + Decoupled Scoring

Set `$BENCH_ROOT` to your local outcome-benchmarks cache (default: `$HOME/.cache/fast-silicon/outcome-benchmarks`).

### 3.1 Build & Seal the Immutable Wave 2B Manifest

```bash
python3 artifact/build_wave2b_manifest.py \
  --bench-root "$BENCH_ROOT" \
  --o1-excluded-json <path/to/o1_excluded_ids.json> \
  --wave1b-manifest artifact/receipts/wave1b_panel_manifest.json \
  --out-json artifact/receipts/wave2b_panel_manifest.json
```

### 3.2 Run Serialized Apple Silicon GPU Attention Extraction

Run one model per exclusive lock acquisition (`--enforce-zero-swap` fails closed if host swap increases). Supported `--split` values include `wave1b0_smoke`, `wave1b_canary`, `wave2b_smoke5`, `wave2b_all` (`450` images), `wave2b_ctrl240` (`240` stratified images), and individual split keys (`fit`, `cal`, `blind`, `fit_clean`, `blind_clean`, `cord_v2`):

```bash
python3 artifact/extract_vlm_attention.py \
  --model-key G1_ovisocr3_x4v \
  --manifest artifact/receipts/wave2b_panel_manifest.json \
  --split wave2b_all \
  --bench-root "$BENCH_ROOT" \
  --out-jsonl <work_dir>/raw_G1_ovisocr3_x4v.jsonl \
  --out-meta <work_dir>/meta_G1_ovisocr3_x4v.json \
  --lock-path /tmp/m5_gpu_validation.lock \
  --min-free-mem-gib 8.0 \
  --max-tokens 2048 \
  --enforce-zero-swap
```

Pass `--parity-check` on smoke splits (`wave1b0_smoke`) to verify 100% bit-exact greedy token and logprob parity against unhooked generation.

### 3.3 Decoupled CPU Scoring

```bash
# Wave 1B (2 suites: puredocbench_en, olmocr_bench)
python3 artifact/score_wave1b.py \
  --manifest artifact/receipts/wave1b_panel_manifest.json \
  --split wave1b_canary \
  --bench-root "$BENCH_ROOT" \
  --in-dir <raw_dir> \
  --out-dir artifact/receipts \
  --models U1_lightonocr2 U2_glm_ocr U4_qwen3_vl_4b U3_gemma4_e2b G1_ovisocr3_x4v G2_lightonocr3_4b

# Wave 2B (all 5 suites, emitting strictly separated per-split JSONLs)
python3 artifact/score_wave2b.py \
  --manifest artifact/receipts/wave2b_panel_manifest.json \
  --bench-root "$BENCH_ROOT" \
  --in-jsonl <work_dir>/raw_G1_ovisocr3_x4v.jsonl \
  --out-jsonl <work_dir>/scored/wave2b_pages_G1_ovisocr3_x4v.jsonl \
  --out-split-dir <work_dir>/splits \
  --model-key G1_ovisocr3_x4v
```

---

## 4. Zero-Peeking Pre-Registration Freeze & Single-Shot Blind Evaluation

```bash
# Step 1: Freeze Fit weights & Cal CRC/SCRC thresholds (NEVER opens Blind JSONL)
python3 artifact/freeze_preregistration.py \
  --model-key G1_ovisocr3_x4v \
  --manifest artifact/receipts/wave2b_panel_manifest.json \
  --fit-jsonl <work_dir>/splits/wave2b_G1_ovisocr3_x4v_fit.jsonl \
  --cal-jsonl <work_dir>/splits/wave2b_G1_ovisocr3_x4v_cal.jsonl \
  --out-json artifact/receipts/pre_registration_G1_ovisocr3_x4v.json \
  --l2 2.0 \
  --dkw-delta 0.10

# Step 2: Single-shot Blind audit (verifies pre-registration & Blind ID SHA-256 digests)
# Supports both a single-model JSON and the 6-model bundle (`--model-key`) under strict_hash=True:
python3 artifact/evaluate_wave2b_blind.py \
  --preregistration artifact/receipts/wave2b_preregistration_frozen.json \
  --model-key G1_ovisocr3_x4v \
  --blind-jsonl <work_dir>/splits/wave2b_G1_ovisocr3_x4v_blind.jsonl \
  --blind-clean-jsonl <work_dir>/splits/wave2b_G1_ovisocr3_x4v_blind_clean.jsonl \
  --cord-v2-jsonl <work_dir>/splits/wave2b_G1_ovisocr3_x4v_cord_v2.jsonl \
  --fit-jsonl <work_dir>/splits/wave2b_G1_ovisocr3_x4v_fit.jsonl \
  --out-json artifact/receipts/blind_audit_G1_ovisocr3_x4v.json \
  --n-boot 10000 \
  --seed 20261209

# Or run the full 6-VLM bundle replay / read-only audit directly from archived wave2b_pages_*.jsonl:
python3 artifact/run_wave2b_bundle.py --check
```

> **Note on `score` vs. `canonical_score` in `paired_clean_to_real_counterfactual`:** The frozen Commit B receipt (`wave2b_blind_summary.json`) records the raw `primary_score` paired shift under key `score`, while `err_lt_85` uses canonical valid-aware scoring (`primary_score if valid else 0.0`). Both `evaluate_wave2b_blind.py` and `run_wave2b_bundle.py --check` also compute and report `canonical_score` alongside `score` while keeping the single-shot Commit B `wave2b_blind_summary.json` byte-immutable.

---

## 5. Figure Generation & Manuscript Verification

```bash
# Generate Fig 1 only (Wave 1B receipts)
python3 figures/generate_figures.py --wave1b-only

# Generate all 4 publication vector PDFs once Wave 2B blind audits are archived
python3 figures/generate_figures.py \
  --receipts-dir artifact/receipts \
  --out-dir figures

# Full strict LaTeX + BibTeX + leak + JSON receipt gate (post-manuscript)
python3 lint_latex.py --strict
```
