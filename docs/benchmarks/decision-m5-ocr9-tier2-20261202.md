# OCR-9: Gov-Doc, PureDocBench, and Visual KIE Benchmark Receipt (Apple M5)

Executed on Apple M5 (24 GB) via `scripts/bench_ocr9_tier2_m5.py` with `local_files_only=True` (zero Hugging Face downloads, zero thermal warnings).

## Executive Summary & Decisions

- **`--region-routing` Default Promotion Gate (Stage A): `KEEP_OPT_IN` (`promote_to_default = False`).**
  - Paired ABBA (`base -> region_routing -> region_routing -> base`, `rounds=1`, `OvisOCR3-8bit`, `97` pages) measured **`1.003x`** combined E2E speedup (`485.34s` vs `483.80s`, below the `>= 1.25x` gate) with **`+0.000 pp`** quality delta across all three required suites (`us_gov_ocr(31)`, `olmocr_bench(42)`, `omnidocbench_en(24)`).
  - Only `1/97` pages triggered ANE-prose + VLM-crop region routing (`ane_regions=1`, `native_splice=0`, `native_bypass=4`, `apple_vision_only=22`, `full_vlm=70`). Raster-only PDF breakdown confirmed the same (`1.003x` on `us_gov_ocr`, `1.014x` on `olmocr_bench`, `+0.000 pp`).
- **Gov-Doc & PureDocBench OCR (`OvisOCR3-8bit`, `FastOCR(backend="auto")`):**
  - `puredocbench_legal_gov:clean(72)`: **`0.8883`** overall (`84.7%` clean pass, `72/72` valid, `3` subtotals verified, `13` `table_qa` issues across `178` tables / `1,196` rows).
  - `doclaynet_gov(90)`: **`0.6480`** overall (`90/90` valid, `0` `table_qa` issues across `17` tables / `118` rows).
  - `us_gov_ocr(31)`: **`0.6441`** overall (`31/31` valid, `0` `table_qa` issues across `13` tables / `351` rows; judicial `0.9057`, executive `0.5294`, legislative `0.5187`).
- **Visual JSON KIE (`llguidance` + `field_boxes` + `logprob_confidence`, `bs=2`):**
  - `OvisOCR3-8bit` outperformed `Qwen3.5-9B-OptiQ-4bit` on `vrdu_ad_buy(100)` (`0.5982` vs `0.4491` Field F1, `0.87` vs `0.75` schema valid, **`6.6x` faster** at `362.1s` vs `2392.2s`, `3.99 GB` vs `12.71 GB` peak MLX RAM). `Qwen3.5-9B-OptiQ-4bit` was stopped early after `vrdu_ad_buy` and `vrdu_registration` (`0.0000` schema valid).
  - `field_boxes` ANE alignment achieved `97%-100%` page coverage across all completed KIE suites.
- **Validation Gate 2 (Zero-MLX Missing-ToUnicode Recovery):**
  - `AppleVisionOCR(output_format="text")` recovered all `4` garbled PDFs in mean **`0.387s`** (min `0.279s`, max `0.688s`; `4/4` within `<= 1.55s`), whereas `output_format="markdown"` misclassified non-table content into pipe tables on `1` page (`7` total tables detected).

## Offline Staging Status (`local_files_only=True`)

- `nuextract3`: `not_staged_locally`
- `qwen3.5-4b-optiq`: `text_only_no_vision_weights_on_disk` (`model.safetensors` has `0` vision keys on disk despite stale `index.json`)
- `extractbench`: `skipped_missing_pdfs (0/80)`

## Stage A: `--region-routing` Paired ABBA Gate (`OvisOCR3-8bit`, `rounds=1`)

| Suite | N | Base Wall | RR Wall | Speedup | Base Score | RR Score | Delta (pp) | Peak GB (Base / RR) | Routes (`ane_reg / nat_spl / nat_byp / vis / vlm`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `us_gov_ocr` | `31` | `121.86s` | `122.29s` | `0.996x` | `0.6441` | `0.6441` | `+0.000` | `2.35 / 2.35` | `0 / 0 / 2 / 13 / 16` |
| `olmocr_bench` | `42` | `227.97s` | `226.13s` | `1.008x` | `0.7247` | `0.7247` | `+0.000` | `2.38 / 2.38` | `1 / 0 / 2 / 4 / 35` |
| `omnidocbench_en` | `24` | `135.51s` | `135.37s` | `1.001x` | `0.7077` | `0.7077` | `+0.000` | `2.73 / 2.73` | `0 / 0 / 0 / 5 / 19` |
| **Combined** | **`97`** | **`485.34s`** | **`483.80s`** | **`1.003x`** | `--` | `--` | **`+0.000`** | `2.73 max` | `routed=1 (ane=1, splice=0)` |

### Stage A Raster-Only Breakdown (`ocr_images` on rendered PDFs)

| Suite | N | Base Wall | RR Wall | Speedup | Base Score | RR Score | Delta (pp) | ANE Regions Routed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `us_gov_ocr` | `31` | `132.44s` | `132.06s` | `1.003x` | `0.5973` | `0.5973` | `+0.000` | `0` |
| `olmocr_bench` | `42` | `149.66s` | `147.61s` | `1.014x` | `0.7128` | `0.7128` | `+0.000` | `1` |

## Stage B: Tier-2 Gov-Doc & PureDocBench OCR (`OvisOCR3-8bit`) + Gate 1 `table_qa`

| Suite | N | Wall | Peak MLX GB | Primary Score | Valid | Clean Pass | Tables / Rows | `table_qa` Issues (`head / miss / sub / horiz`) | Subtotals Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `us_gov_ocr` | `31` | `121.53s` | `2.330` | `0.6441` | `31/31` | `32.3%` | `13 / 351` | `0` (`0 / 0 / 0 / 0`) | `0` |
| `doclaynet_gov` | `90` | `183.78s` | `2.395` | `0.6480` | `90/90` | `28.9%` | `17 / 118` | `0` (`0 / 0 / 0 / 0`) | `0` |
| `puredocbench_legal_gov:clean` | `72` | `1706.79s` | `7.681` | `0.8883` | `72/72` | `84.7%` | `178 / 1196` | `13` (`0 / 5 / 8 / 0`) | `3` |

### Per-Source & Per-Category Error Breakdown (OCR Suites)

| Suite | Category / Source | N | Mean Score | Clean Pass | Error Tags |
| --- | --- | ---: | ---: | ---: | --- |
| `us_gov_ocr` | `executive:govinfo_budget` | `3` | `0.4696` | `0.0%` | `low_text_fidelity:3, missing_tounicode_garbled:3` |
| `us_gov_ocr` | `executive:govinfo_fr` | `4` | `0.5823` | `25.0%` | `clean_pass:1, low_text_fidelity:3` |
| `us_gov_ocr` | `executive:loc_btp` | `4` | `0.5213` | `0.0%` | `low_text_fidelity:4` |
| `us_gov_ocr` | `judicial:govinfo_uscourts` | `4` | `0.8403` | `75.0%` | `clean_pass:3, low_text_fidelity:1` |
| `us_gov_ocr` | `judicial:scotus_opinions` | `4` | `0.9711` | `100.0%` | `clean_pass:4` |
| `us_gov_ocr` | `legislative:govinfo_bills` | `4` | `0.2330` | `0.0%` | `low_text_fidelity:4` |
| `us_gov_ocr` | `legislative:govinfo_plaw` | `4` | `0.7402` | `25.0%` | `clean_pass:1, low_text_fidelity:3` |
| `us_gov_ocr` | `legislative:govinfo_uscode` | `4` | `0.5830` | `25.0%` | `clean_pass:1, low_text_fidelity:3` |
| `doclaynet_gov` | `government_tenders` | `22` | `0.7177` | `40.9%` | `clean_pass:9, low_text_fidelity:13` |
| `doclaynet_gov` | `laws_and_regulations` | `53` | `0.6412` | `22.6%` | `clean_pass:12, low_text_fidelity:41` |
| `doclaynet_gov` | `patents` | `15` | `0.5697` | `33.3%` | `clean_pass:5, low_text_fidelity:10` |
| `puredocbench_legal_gov:clean` | `01_gov_document` | `10` | `0.9245` | `100.0%` | `clean_pass:10` |
| `puredocbench_legal_gov:clean` | `02_court_document` | `6` | `0.8996` | `83.3%` | `clean_pass:5, low_text_fidelity:1` |
| `puredocbench_legal_gov:clean` | `03_notarial_document` | `16` | `0.9521` | `87.5%` | `clean_pass:14, subtotal_mismatch:2` |
| `puredocbench_legal_gov:clean` | `04_license_permit` | `7` | `0.7264` | `57.1%` | `clean_pass:4, low_text_fidelity:3` |
| `puredocbench_legal_gov:clean` | `05_legislation` | `17` | `0.8849` | `82.3%` | `clean_pass:14, low_text_fidelity:2, table_alignment_issue:1` |
| `puredocbench_legal_gov:clean` | `06_accident_report` | `16` | `0.8523` | `87.5%` | `clean_pass:14, low_text_fidelity:2` |

## Validation Gate 2: Zero-MLX `AppleVisionOCR(output_format="text")` Missing-ToUnicode Recovery

| Suite | Item ID | Source | Native Garbled | Ctrl Chars | `text` Wall | `markdown` Wall | `text` Sim | `markdown` Sim | MD Tables (False) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `us_gov_ocr` | `budget:BUDGET-2027-PER-4-9_p3` | `executive:govinfo_budget` | `0.3096` | `1995` | `0.688s` | `0.315s` | `0.0258` | `0.2058` | `1 (0)` |
| `us_gov_ocr` | `budget:BUDGET-2027-PER-4-6_p36` | `executive:govinfo_budget` | `0.2715` | `778` | `0.279s` | `0.284s` | `0.0395` | `0.1071` | `3 (0)` |
| `us_gov_ocr` | `budget:BUDGET-2027-PER-4-9_p1` | `executive:govinfo_budget` | `0.2951` | `1635` | `0.279s` | `0.290s` | `0.0207` | `0.0547` | `1 (0)` |
| `olmocr_bench` | `multi_column:multi_column/0b65b6a5c9e4533f7c7859dcbb1eede86907_page_4_pg1.pdf` | `multi_column` | `0.7402` | `3563` | `0.300s` | `0.305s` | `1.0000` | `1.0000` | `2 (2)` |

## Stage B: Visual JSON KIE (`llguidance` + `field_boxes` + `logprob_confidence`, `bs=2`)

| Model | Suite | Status | N | Wall | Peak MLX GB | Field F1 | ANLS | Valid JSON | Valid Schema | Field Boxes Cov | Error Tags |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ovisocr3-8bit` | `vrdu_ad_buy` | `ok` | `100` | `362.07s` | `3.986` | `0.5982` | `0.5998` | `1.0000` | `0.8700` | `0.99` | `clean_pass:29, kie_field_miss:71, repeat_loop:1` |
| `ovisocr3-8bit` | `vrdu_registration` | `ok` | `100` | `132.71s` | `2.415` | `0.1710` | `0.1708` | `1.0000` | `0.5100` | `0.99` | `kie_field_miss:100` |
| `ovisocr3-8bit` | `cord_v2` | `ok` | `100` | `142.00s` | `2.224` | `0.2400` | `0.2638` | `1.0000` | `1.0000` | `0.97` | `kie_field_miss:100` |
| `ovisocr3-8bit` | `extractbench` | `skipped_missing_pdfs` | `80` | `--` | `--` | `--` | `--` | `--` | `--` | `--` | `--` |
| `qwen3.5-9b-optiq` | `vrdu_ad_buy` | `ok` | `100` | `2392.18s` | `12.714` | `0.4491` | `0.4787` | `0.9900` | `0.7500` | `0.99` | `clean_pass:10, json_parse_fail:1, kie_field_miss:90, truncation_length:1` |
| `qwen3.5-9b-optiq` | `vrdu_registration` | `ok` | `100` | `705.32s` | `10.166` | `0.0000` | `0.0000` | `1.0000` | `0.0000` | `1.00` | `kie_field_miss:100` |

Note: `qwen3.5-9b-optiq` KIE was stopped early after `vrdu_ad_buy` (`6.6x` slower and `-14.9 pp` Field F1 vs `ovisocr3-8bit`) and `vrdu_registration` (`0.0000` schema valid), then Stage B resumed cleanly with `--kie-model none --resume` to finish `puredocbench_legal_gov:clean(72)`.

## Reproduction

```bash
# Offline dry-run audit (zero GPU/ANE, zero HF downloads)
PYTHONPATH="scripts:packages/fast-ocr/src:packages/fast-shared/src:packages/fast-qwen3/src" \
  .venv/bin/python scripts/bench_ocr9_tier2_m5.py --stage all --dry-run --kie-model qwen3.5-9b-optiq

# Stage A: paired ABBA --region-routing gate
PYTHONPATH="scripts:packages/fast-ocr/src:packages/fast-shared/src:packages/fast-qwen3/src" \
  .venv/bin/python scripts/bench_ocr9_tier2_m5.py --stage a --rounds 1 \
  --out artifacts/ocr9_stage_a_m5.json --md-out artifacts/ocr9_stage_a_m5.md

# Stage B: Tier-2 Gov-Doc, PureDocBench, and Visual KIE sweep (resumable)
PYTHONPATH="scripts:packages/fast-ocr/src:packages/fast-shared/src:packages/fast-qwen3/src" \
  .venv/bin/python scripts/bench_ocr9_tier2_m5.py --stage b --kie-model qwen3.5-9b-optiq --kie-batch-size 2 --resume \
  --out artifacts/ocr9_stage_b_m5.json --md-out artifacts/ocr9_stage_b_m5.md
```
