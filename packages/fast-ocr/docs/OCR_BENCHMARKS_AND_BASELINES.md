# OCR Benchmarks, Baselines & `fast-silicon` Integration

This document catalogs the 2025–2026 public OCR benchmark ecosystem across output formats (`Markdown`, `HTML`/`GFM` tables, `LaTeX` equations, `JSON` schema extraction, and raw/reading-order text), standard published baselines, exact scoring definitions, and the **Category 5 (`fast-ocr`)** integration in `configs/outcome_benchmarks.lock.json`, `fast_shared/outcome_eval/ocr.py`, and `scripts/benchmark_outcomes.py`.

---

## 1. Benchmark Landscape by Output Type

### 1A. Full-Page Document → Markdown (Layout, Reading Order, Tables, Formulas)

| Benchmark | HF Dataset Repo | Scale & Structure | License | Core Metrics | Best Role & Notes |
|---|---|---|---|---|---|
| **olmOCR-Bench** | `allenai/olmOCR-bench` | 1,403 single-page PDFs + 7,010 binary unit tests across 7 categories (`arxiv_math`, `table_tests`, `multi_column`, `headers_footers`, `old_scans`, `old_scans_math`, `long_tiny_text`). | `ODC-BY` | Pass/fail unit-test accuracy across `present`, `absent`, `order`, `table`, `math`, `baseline`. | Zero-ambiguity English PDF-to-Markdown test; immune to HTML-vs-GFM styling differences. |
| **FinTabNet-OTSL** | `docling-project/FinTabNet_OTSL` | ~112K financial SEC tables (`test` Parquet shards with PIL images, HTML tokens, OTSL, restored HTML, `rows`, `cols`). | `CDLA-Permissive-1.0` | **TEDS**, **TEDS-S**, **GriTS-Top**, **GriTS-Con**, **Numeric Cell F1**. | Top permissive standalone financial table benchmark (colspans, rowspans, blank cells, aligned currency columns). |
| **OmniDocBench** | `opendatalab/OmniDocBench` | 1,355–1,651 pages across 9 document domains (`OmniDocBench.json` + `images/`). | `Research-NonCommercial (code Apache-2.0)` | `(1 - Text_Edit) + Table_TEDS + Formula_CDM`, plus Reading Order Edit Distance. | Gold standard for full-page VLM comparison; English split (`755` pages) evaluates compact Latin-vocab OCR models. Explicitly labeled `Research-NonCommercial` in our lockfile; `upstage/dp-bench` (`MIT`) is the commercial-permissive layout alternative. |
| **DP-Bench** | `upstage/dp-bench` | ~200 PDF pages + `reference.json` layout elements. | `MIT` | **NID** (Normalized Indel Distance), **TEDS**, **TEDS-S**. | Clean MIT alternative for pipeline benchmarks (`Docling`, `Marker`, `Upstage DP`, `LlamaParse`). |
| **Real5-OmniDocBench** | `PaddlePaddle/Real5-OmniDocBench` | 6,775 pages (5 physical degradations: scan, warp, screen photo, lighting, skew). | Research / base OmniDocBench GT | OmniDocBench suite across distortion tracks. | Stress-tests skew, camera warp, and physical illumination robustness. |
| **PureDocBench** | `zhihengli-casia/puredocbench` | 1,475 × 3 tracks (*Clean*, *Digital Degraded*, *Real Degraded*), 10 domains. | Open / Research | Source-traceable multi-track average ($\text{Avg}_3$). | Un-saturated 2026 benchmark (`~75–80` SOTA). |

### 1B. Mathematical Formulas, Structured JSON KIE & General/Handwriting OCR

| Category | Benchmark | HF Dataset Repo | License | Core Metrics | Notes |
|---|---|---|---|---|---|
| **Formulas / LaTeX** | **UniMER-Test** | `wanderkid/UniMER_Dataset` | Open / Research | **CDM**, **ExpRate@CDM**, **BLEU**, **NED**. | 23,757 formulas (`SPE`, `CPE`, `SCE`, `HWE`). Pure-Python tier uses canonicalized LaTeX `1 - NED`; TeXLive-rendered CDM is heavy/optional. |
| **Structured JSON KIE** | **CORD-v2** | `naver-clova-ix/cord-v2` | `CC-BY-4.0` | **`grounded_field_f1`**, JSON Schema compliance, leaf **ANLS**. | 100 test receipts with nested `menu[]` line items, subtotals, and totals. |
| **Structured JSON KIE** | **ExtractBench** | `llamaindex/ExtractBench` | `Apache-2.0` | **`grounded_field_f1`**, JSON Schema compliance. | Already pinned in `outcome_benchmarks.lock.json` (real multi-domain PDFs + JSON Schemas). |
| **General / Multilingual** | **CC-OCR** | `wulipc/CC-OCR` | `MIT` | Track F1, NED, TEDS. | Covers Multi-Scene, Multilingual (32+ languages), Doc, Table, KIE. |
| **LMM OCR Reasoning** | **OCRBench / v2** | `echo840/OCRBench` · `lmms-lab/OCRBench-v2` | Research | Exact/substring (`OCRBench` / 1000) · Macro (`OCRBench-v2`). | Broad VLM OCR QA benchmark. |
| **Degraded Scans / HTR** | `olmOCR-bench` (`old_scans`), `IAM` | `allenai/olmOCR-bench` · `gagan3012/IAM` | `ODC-BY` / Academic | Pass rate (`old_scans`), **CER / WER** (`IAM`). | `old_scans` gives clean ODC-BY coverage of historical degraded prints. |

### 1C. Government, Regulatory & Legal Suites (`Cat 5 Gov-Doc`)

| Suite Key | Source / Repo | Branch & Content | License | Core Metrics | Notes & Ground-Truth Hygiene |
|---|---|---|---|---|---|
| **`doclaynet_gov`** | `docling-project/DocLayNet-v1.2` (`test-00003`, `test-00004`) | Legislative/Executive/Procurement (`laws_and_regulations`, `government_tenders`, `patents`), English/Latin-filtered. | `CDLA-Permissive-1.0` | `doclaynet_overall` (`1 - Text_NED`, reading-order concordance, header/footer leak rate). | Pinned in `outcome_benchmarks.lock.json` (`tier1: n=0`, `tier2: n=90`). Scores against PDF digital `pdf_cells` (no pseudo-OCR GT). |
| **`vrdu_ad_buy`** / **`vrdu_registration`** | `google-research-datasets/vrdu` (GitHub commit `04a4df7`) | Executive regulatory filings: 641 FCC political ad-buy PDFs (nested `line_items`) + 1,915 DOJ FARA registration PDFs. | `CC-BY-4.0` / U.S. Pub Domain | **`grounded_field_f1`** + leaf **ANLS** with VRDU `PriceMatch` / `DateMatch` normalization. | Pinned in `outcome_benchmarks.lock.json`. Evaluates human KIE annotations visible on the primary annotated page; ignores `dataset.jsonl.gz` Google Cloud OCR tokens. |
| **`puredocbench_legal_gov`** | `zhihengli-casia/puredocbench` (`03_legal_gov`) | Legal & government pages (`72` English / `151` total across *Clean*, *Digital*, *Real* tracks). | `CC-BY-4.0` (data) / `MIT` (code) | `puredocbench_overall` (`Text_NED`, `Table_TEDS`, `Formula_NormSim`, reading order). | GT tarball pinned (`tier1/2: n=0`); requires extracting `pdb_full.tar` locally (`--puredocbench-images-root`). |
| **`us_gov_ocr`** | GovInfo (`PLAW` USLM, `BILLS`, `USCODE`, `FR`, `BUDGET` `.xlsx`, `USCOURTS`), Federal Register API, `incrediblecrab/us-scotus-opinions`, LoC `btp-data` | All 3 U.S. branches: `PLAW`/`BILLS`/`USCODE` XML/HTML↔PDF, 3-column `FR` `<GPOTABLE>`, single-page OMB `BUDGET` `.xlsx`↔PDF tables, `USCOURTS` + byte-for-byte `supremecourt.gov` slip PDFs, and LoC `btp-data` archival scans. | **U.S. Public Domain / CC0** (`17 U.S.C. § 105`) | `us_gov_overall` (`OmniDocBench` suite + per-branch & per-source breakdowns). | Built via `stage-gov` (`--sources`, `--loc-btp-path`, `--no-loc-btp`); auto-selects `<GPOTABLE>` / single-page OMB `.xlsx` table pages, checks `xcheck_equal` + `image_pages==0` on SCOTUS PDFs, forces `--ocr-render-only`, and filters raster-only items on `public-pypdfium2`. |

**Excluded Pseudo-GT & Non-Benchmark Corpora (Never Score Clean VLMs Against These):**
- *Automated OCR outputs masquerading as GT:* Harvard CAP `case.law` `casebody`/ALTO (raw ABBYY FineReader OCR; only metadata was human-reviewed), Chronicling America bulk ALTO XML, `aurelio-ai/jfk-files` / `HistoryLab/foiarchive`, `GovInfo USREPORTS` (lacks paired XML and exhibits `frst`/hyphen PDF ligature drops), and VRDU's token-level `ocr` field (Google Cloud OCR).
- *Text-only / non-OCR-text / restricted datasets:* `pile-of-law/pile-of-law`, `common-pile/usgpo`, `free-law/Caselaw_Access_Project`, `mauricedalton/irs-990` (XML/Parquet without paired PDFs), `cernis-intelligence/cernis-legal-ocr` (model weights), `CommonForms` (AcroForm widget bboxes only), `UnbrokenCocoon/Hansard-OCR-Dataset` (synthetic renders), `FUNSD` (non-commercial), `Kleister` (no LICENSE file in repo root), `LeakageBench` (privacy DUA), and `DUDE`/`DocVQA`/`ViDoRe` (QA/retrieval only).
- *Upstream endpoints replaced via public-domain equivalents:* Direct `supremecourt.gov/xmls/current/` (HTML/JS challenge) and `uscode.house.gov/download/download.shtml` (`404`) are bypassed via `incrediblecrab/us-scotus-opinions` and `GovInfo USCODE` (`chap*.htm`↔`.pdf`), while un-paired `BUDGET-2026-BUD.zip` is replaced by `BUDGET-2027-PER` single-page PDF↔`.xlsx` table alignment (`mikewolfd/fast-silicon#1`).

---

## 2. Published Baselines Benchmarked in 2025–2026 Literature

- **Compact Specialized OCR VLMs (0.6B–4B):**
  - `OvisOCR3` (`0.85B`, `ATH-MaaS/OvisOCR3`, Apache-2.0): staged 8-bit MLX default VLM in `fast-ocr` (`$HOME/.cache/fast-silicon/ovisocr3_8bit`, SHA-256 verified via `scripts/setup_all.py --packages ocr --ocr-model ovisocr3`); outperforms `OvisOCR2` across all Base M5 paired ABBA and held-out suites (Section 6).
  - `OvisOCR2` (`0.85B`, `mlx-community/OvisOCR2-8bit`): `96.58` OmniDocBench v1.6, `75.06` PureDocBench $\text{Avg}_3$ (automatic fallback VLM when `OvisOCR3-8bit` is uncached; pinned via `--ocr-model ovisocr2`).
  - `PaddleOCR-VL-1.5 / 1.6` (`0.9B`): `94.50` (v1.5) / `96.34` (v1.6) OmniDocBench (`0.038` Text Edit, `91.67` TEDS, `96.89` CDM).
  - `GLM-OCR` (`0.9B–1.1B`): `94.62` (v1.5) / `95.22` (v1.6) OmniDocBench, `90.32` Real5-OmniDocBench.
  - `MinerU2.5 / MinerU2.5-Pro` (`1.2B`): `90.67`–`95.75` OmniDocBench, `75.2` olmOCR-Bench (`2.5.4`).
  - `DeepSeek-OCR / DeepSeek-OCR-2` (`3B` MoE): `91.10` OmniDocBench v1.5, `73.01` Real5-OmniDocBench, `75.7` olmOCR-Bench (`v1`).
  - `LightOnOCR-2-1B` (`1.0B`): `83.2 ± 0.9` olmOCR-Bench (RLVR leader at 1B scale).
  - `NuExtract3` (`4B` Qwen3.5): Apache-2.0 visual JSON KIE + Markdown (`fast-ocr` JSON preset).
- **Larger RLVR / Frontier VLMs & Pipelines:**
  - `olmOCR-2-7B` (`82.4` olmOCR-Bench), `Chandra-2` (`85.8–86.9` olmOCR-Bench), `Qwen2.5-VL-7B/72B` (`864/888` OCRBench), `Gemini Pro` (`~88–90+` OmniDocBench v1.5, `55.5` OCRBench v2 EN), `GPT-4o` (`736` OCRBench), `Docling` (`93.6–96.75%` PubTabNet TEDS), `Marker` (`76.1` olmOCR-Bench), `Apple Vision` (`VNRecognizeTextRequest` ANE), and stock `mlx_vlm`.

---

## 3. Metric Definitions in `fast_shared/outcome_eval/ocr.py`

All Category 5 metrics are implemented in pure Python + NumPy with zero `datasets`, `torch`, `scipy`, `rapidfuzz`, or TeX binaries:

- **Myers Bit-Parallel Levenshtein & Semi-Global Fuzzy Substring Matching:** Exact edit distance (`levenshtein_distance`, `normalized_edit_distance`) and semi-global matching (`fuzzy_find_substring`) with explicit empty-output guards and loop detection (`repeat_4gram_rate >= 0.15` fails validity).
- **Zhang–Shasha TEDS & TEDS-S (`compute_teds`, `compute_teds_structure`):** Evaluates both HTML `<table>` outputs and GFM pipe tables (canonicalized to HTML for apples-to-apples scoring) with `rowspan`/`colspan` grid expansion.
- **Factored 2D GriTS (`compute_grits`):** Computes `GriTS-Top` (2D topology) and `GriTS-Con` (normalized cell content F1).
- **Financial Numeric Cell F1 (`compute_numeric_cell_f1`):** Normalizes signed numbers, currency symbols, thousands separators, and accounting parentheses (`($1,250)` → `-1250`) to catch silent dropped rows/minus signs.
- **Page & KIE Evaluators:**
  - `evaluate_olmocr_bench`: `present`, `absent`, `order`, `table` (`up`/`down`/`left`/`right`/`top_heading`/`left_heading`), canonicalized LaTeX `math`, and `baseline`.
  - `evaluate_fintabnet_otsl`: `TEDS` primary score + `TEDS-S`, `GriTS-Top`, `GriTS-Con`, `Numeric Cell F1`.
  - `evaluate_omnidocbench`: `(1 - Text_NED)`, reading-order similarity, `Table_TEDS`, `Formula_NormSim`.
  - `evaluate_us_gov_ocr`: the `evaluate_omnidocbench` pillars, with text and tables scored as recall of the gold on sources whose gold is partial by construction (`US_GOV_PARTIAL_GOLD_SOURCES`; `per_source[...]["scoring"]` names the mode). See the `fs-d1u6` note in Section 6.
  - `evaluate_cord_v2`: `grounded_field_f1` (Hungarian array matching + JSON Schema validation) + recursive leaf `ANLS`.

---

## 4. `benchmark_outcomes.py` Workflows & Lockfile Integrity

All Category 5 datasets are pinned in `configs/outcome_benchmarks.lock.json` (`24` total datasets) with 40-char commit SHAs, file sizes, and SHA-256 checksums (plus optional keyless 3-branch Public-Domain `us_gov_ocr` staging):

```bash
# 1. Stage & SHA-256 verify core Tier-1 OCR datasets (~450 MB total, 0 GPU work)
.venv/bin/python scripts/benchmark_outcomes.py setup-data --tier tier1 --datasets olmocr_bench,fintabnet_otsl,omnidocbench_en,cord_v2

# 2. Stage Tier-1 VRDU (DOJ FARA + FCC Ad-Buy) & Tier-2 DocLayNet-Gov shards, plus paired 3-branch U.S. Gov PDFs
.venv/bin/python scripts/benchmark_outcomes.py setup-data --tier tier1 --datasets vrdu_ad_buy,vrdu_registration
.venv/bin/python scripts/benchmark_outcomes.py setup-data --tier tier2 --datasets doclaynet_gov
.venv/bin/python scripts/benchmark_outcomes.py stage-gov --branches legislative,executive,judicial --per-source 4
# Optional: restrict sources or override / skip LoC By the People archival scans
.venv/bin/python scripts/benchmark_outcomes.py stage-gov --branches executive --sources fr,budget --per-source 3 --no-loc-btp
.venv/bin/python scripts/benchmark_outcomes.py stage-gov --branches executive --per-source 3 --loc-btp-path /path/to/btp.parquet

# 3. Apples-to-apples visual OCR run (disables PDF text layer so native layers don't mask visual OCR)
.venv/bin/python scripts/benchmark_outcomes.py run --tier tier1 --smoke --local-files-only \
  --packages fast-ocr,public-apple-vision,public-pypdfium2 \
  --extra-args "--ocr-backend ovis --ocr-render-only" --json-out ocr_cat5_smoke.json

# 4. Run Gov-Doc visual OCR suites (`doclaynet_gov`, `us_gov_ocr`), KIE (`vrdu_*`), PureDocBench (`puredocbench_legal_gov`, `puredocbench_en`), or all available suites
# Note: `--ocr-suites all` safely skips un-staged optional suites (`doclaynet_gov` on tier1 unless cached, `us_gov_ocr` without manifest, `puredocbench_*` without local images).
.venv/bin/python scripts/benchmark_outcomes.py run --tier tier2 --smoke --local-files-only \
  --packages fast-ocr,public-pypdfium2 --extra-args "--ocr-backend ovis --ocr-render-only --ocr-suites gov"
.venv/bin/python scripts/benchmark_outcomes.py run --tier tier1 --smoke --local-files-only \
  --packages fast-ocr --extra-args "--ocr-model nuextract3 --ocr-suites vrdu_ad_buy,vrdu_registration"
.venv/bin/python scripts/benchmark_outcomes.py run --tier tier2 --smoke --local-files-only \
  --packages fast-ocr --extra-args "--ocr-backend ovis --ocr-render-only --ocr-suites puredocbench_legal_gov --puredocbench-track clean --puredocbench-images-root /path/to/pdb_images"
.venv/bin/python scripts/benchmark_outcomes.py run --tier tier2 --max-items 16 --local-files-only \
  --packages fast-ocr --extra-args "--ocr-backend ovis --ocr-suites puredocbench_en --puredocbench-track clean --ocr-batch-size 16"

# 5. Structured receipt JSON KIE with NuExtract3
.venv/bin/python scripts/benchmark_outcomes.py run --tier tier1 --packages fast-ocr \
  --extra-args "--ocr-model nuextract3 --ocr-suites cord_v2"
```

---

## 5. Cross-Silicon Verification Receipts (`Apple M4 Pro` & `Base M5`)

| Host | Suite / Package (`smoke n=2`, `--ocr-backend ovis --ocr-render-only`) | Valid | `S_obj,e2e` | `EOT` (u/s) | Wall (s) | 4-Bucket Mem (GB) | Key Sub-Metrics / Gate |
|---|---|---:|---:|---:|---:|---:|---|
| **M4 Pro** (`macOS 26.6`) | `fast-ocr` · `FinTabNet-OTSL(2)` | `2/2` | **`0.8687`** | `0.635` | `2.74` | `3.243` | `TEDS=0.8687`, `TEDS-S=0.9085`, `GriTS-Top=0.9435`, `NumF1=0.9299` · **`PASS`** |
| **M4 Pro** (`macOS 26.6`) | `fast-ocr` · `OmniDocBench-EN(2)` | `2/2` | **`0.9093`** | `0.126` | `14.49` | `7.269` | `overall=0.9281`, `text=0.9219`, `order=1.0`, `table=0.9726`, `formula=0.8898` · **`PASS`** |
| **M4 Pro** (`macOS 26.6`) | `public-apple-vision` · `FinTabNet-OTSL(2)` | `2/2` | `0.5161` | `3.830` | `0.27` | `1.452` | `TEDS=0.5161`, `NumF1=0.6788` · `PASS` |
| **M4 Pro** (`macOS 26.6`) | `public-apple-vision` · `OmniDocBench-EN(2)` | `2/2` | `0.2666` | `0.479` | `1.11` | `1.173` | `overall=0.3445`, `formula=0.0` · `PASS` |
| **Base M5** (`macOS 27.2.1`) | `fast-ocr` · `FinTabNet-OTSL(2)` | `2/2` | **`0.8687`** | `0.607` | `2.86` | `3.038` | `TEDS=0.8687`, `TEDS-S=0.9085`, `GriTS-Top=0.9435`, `NumF1=0.9299` · **`PASS`** |
| **Base M5** (`macOS 27.2.1`) | `fast-ocr` · `OmniDocBench-EN(2)` | `2/2` | **`0.9093`** | `0.113` | `16.04` | `6.312` | `overall=0.9281`, `text=0.9219`, `order=1.0`, `table=0.9726`, `formula=0.8898` · **`PASS`** |
| **Base M5** (`macOS 27.2.1`) | `public-apple-vision` · `FinTabNet-OTSL(2)` *(pre-upscale baseline)* | `0/2` | `0.0000` | `0.000` | `0.09` | `1.372` | Pre-fix tiny crop missed (`0/2`); fixed by `_prepare_vision_image` -> **`0.5914` (`25.16 pp/s`, `14.88` EOT)** |
| **Base M5** (`macOS 27.2.1`) | `public-apple-vision` · `OmniDocBench-EN(2)` | `2/2` | `0.3169` | `2.211` | `0.29` | `1.114` | `overall=0.4175`, `formula=0.0` · `PASS` |

Additional cross-silicon suite checks verified:
- **M4 Pro (`Mac16,8`):** `make sync-clean-check` (`0` drift), `make guard` (`Summary: 0 errors, 0 warnings`), `make leak-check` (clean), `make test-cpu` (**`577 passed`** across 4 runs: `488 passed, 3 skipped, 22 deselected`; `2 passed`; `22 passed, 47 deselected`; `65 passed, 2 skipped, 18 deselected`), `test_outcome_eval_cpu.py` (`29 passed in 1.56s`), `test_fast_pplx_vision_hw.py` (`1 passed in 0.74s`).
- **`v3.0` (`L-8` & Proxima Builds `6826e34`):** On M4 Pro, `B=1` zero-sync `vDSP` `logprob_confidence` (`"auto"`) hit **`0.9135`** AUROC (`FinTabNet-30`, `-2.002%` delta, `30/30` exact) and **`0.7792`** on the `olmOCR` calibration trio (`-3.652%` delta, `12/12` exact); repaired opt-in `region_routing=True` + `analyze_digital_pdf_splice` restored `olmOCR` `table_tests` (`0.8780`) and `us_gov_ocr` `table_teds` (`0.6054`), lifted `govinfo_uscourts` `+7.67 pp` to **`0.9707`** (`us_gov_overall 0.6008 -> 0.6065`), and ran mixed digital PDFs **`3.468×` faster (`2.7492s -> 0.7926s`)**; `FinTabNet-24` wave gating ran **`1.373×`** faster on Base M5 (`71.862s`, `0.7295` TEDS) with tiny-table `n=16` upscaling hitting **`0.8512`** (`M4 Pro`) / **`0.8421` TEDS** (`M5`). See [`docs/BENCHMARKS.md#14`](../../../docs/BENCHMARKS.md#14-v30-vision-prefetch-nax-meta-only-packing-multimodal-mtp-and-ocr-confidence-2026-11-23).
- **Gov-Doc CPU Harness & M5 Bulk Staging (`M4 Pro` + `Base M5`):** `test_outcome_eval_cpu.py` + `test_benchmark_suites_cpu.py` (`63 passed in 20.30s`), mirrored `fast-shared` `test_outcome_eval_cpu.py` (`33 passed in 0.93s`). On Base M5 (`423Gi` free remaining, 0 GPU work): staged Tier-1 VRDU + all 23 non-zero Tier-2 lockfile datasets (`doclaynet_gov` `90` pp, `vrdu_ad_buy`/`vrdu_registration` `100` each, `extractbench`, `fintabnet_otsl`, `omnidocbench_en`, `olmocr_bench`, `cord_v2`), extracted all `453` PureDocBench `03_legal_gov` images (`72/72` EN verified on `clean`/`digital`/`real`), and staged `us_gov_ocr` across all 8 sources (`31` verified items: `PLAW` 4, `BILLS` 4, `USCODE` 4, `FR` 4, `BUDGET` 3, `LoC btp-data` 4, `USCOURTS` 4, `SCOTUS` 4) with `public-pypdfium2` CPU baseline scoring `US-Gov-OCR(27)` (`govinfo_budget=0.0104`, `govinfo_bills=0.2073`, `govinfo_fr=0.5135`, `govinfo_uscode=0.5761`, `govinfo_plaw=0.6627`, `govinfo_uscourts=1.0`, `scotus_opinions=1.0`). M4 Pro / Base M5 GPU & ANE runs on the new Gov-Doc suites remain pending under active GPU validation locks (`mikewolfd/fast-silicon#1`).
- **Base M5 (`Mac17,2`):** `test_qwen35_vision_cpu.py + test_outcome_eval_cpu.py + test_fast_pplx_vision_cpu.py + test_fast_qwen3_cpu.py + test_fast_ocr_cpu.py` (`61 passed in 5.89s`), `test_fast_pplx_vision_hw.py` (`1 passed in 0.50s`).

---

## 6. OvisOCR3 vs OvisOCR2 (Base M5, 2026-11-27, paired ABBA, `max_tokens=8192` in both arms)

`ATH-MaaS/OvisOCR3` (Apache-2.0, same Qwen3.5-0.8B architecture, tokenizer, chat template and image preprocessing as OvisOCR2; no MTP head) was converted with the recipe that produced `mlx-community/OvisOCR2-8bit` (`mlx_vlm convert -q --q-bits 8 --q-group-size 64 --q-mode affine`, mlx-vlm 0.6.8; 9.389 bits/weight, 187 q8 LM tensors, 153 BF16 vision tensors; `fast-silicon-audit` output identical to OvisOCR2-8bit). Tier-1 suites through `scripts/benchmark_outcomes.py`, `backend=auto`, `table_mode=gfm`, one fresh worker per arm, A-B-B-A. Outputs were deterministic (repeat runs of each arm matched per item).

| Suite | OvisOCR2-8bit | OvisOCR3-8bit | Paired diff (95% CI) | pages/s B/A | MLX peak B/A |
|---|---:|---:|---:|---:|---:|
| `olmOCR-bench(42)` | 0.6402 (`41/42`) | **0.6661** (`42/42`) | +0.026 [+0.004, +0.048] | 1.040 | 1.020 |
| `FinTabNet-OTSL(30)` TEDS | 0.8781 | **0.8941** | +0.016 [-0.011, +0.043] | 1.012 | 1.006 |
| `OmniDocBench-EN(24)` | 0.7438 | 0.7460 | +0.002 [-0.008, +0.012] | 1.004 | 1.000 |
| `PureDocBench-EN` real (24, photographed) | 0.5928 (`18/24`) | **0.7039** (`22/24`) | +0.111 [+0.024, +0.198], sign `p = 0.013` | 1.325 (unpaired) | 1.000 |

Zero repeat loops in both arms on the three Category 5 suites; OvisOCR3 removes one cap-length runaway on `olmOCR` `long_tiny_text`. On the photographed `PureDocBench-EN` real track it fixes 4 of OvisOCR2's 6 cap-length loops; the remaining 2 are CJK pages under the 140K Latin-only head.

Two defaults changed on 2026-11-28 by owner decision. Both were measured on OvisOCR3, paired on the base M5, with gates written before the runs.

- **Full output head by default.** On 13 CJK pages (12 `PureDocBench-EN` real, 1 OmniDoc) the score rises `0.21 -> 0.70` (`13W/0L`, exact sign `p = 0.0002`), with every runaway fixed. Latin text is near-identical: byte-identical on FinTabNet `30/30` and `148/148`, OmniDoc `22/23` and olmOCR `38/42`, with each changed page within `+-0.004` (characters such as a superscript `⁷` or a Hebrew header that the subset cannot write). Wall is `1.045-1.096x` (OmniDoc `1.081x`, 95% CI `[1.071, 1.091]`) and the MLX peak is slightly lower (FinTabNet `1.97 -> 1.82 GB`). The same switch governs the OvisOCR2 fallback, which shows the same trade on the same pages: FinTabNet(30) `30/30` byte-identical at `1.075x` wall, MLX peak `1.97 -> 1.82 GB`; CJK `0.10 -> 0.55` (`11W/0L/2T`, sign `p = 0.001`); cap-length pages `4 -> 2`. The subset stays opt-in (`latin_only=True`, `--latin-only`) for known Latin-only corpora. A periodic full-head probe on the Latin head was rejected: it failed its Latin-identity and wall gates and missed a Chinese notice that the Latin head translates into English.
- **Pages with low Vision confidence but no tiny-font flag take the standard `3.15M` px cap**, whatever other flags they carry; tiny-font pages keep the `16.78M` escape. On the 76 escape pages above 3.15M px, with the full head, olmOCR gains `+2` tests net (one old scan loses 1 of 6) and no suite drops more than 0.01. `olmOCR(42)` runs `1.84x` faster and the capped pages' MLX peak drops `4.6 -> 2.4 GB`. The criterion "peak footprint lower" failed as written, because the worst-case page is unchanged; the owner accepted that. The rule also reaches pages outside the 76: in the confirming pass with the shipped defaults, two of the 13 CJK pages moved (`0.928 -> 0.927`, `0.965 -> 0.955`; CJK mean `0.6963 -> 0.6955`), and the owner kept it. `low_confidence_escape=True` (`--low-confidence-escape`) restores the old escape.

**Held-out check (OmniDocBench-EN tier 2 minus tier 1, 113 pages, one deterministic run per model, same harness):** overall `0.8191 -> 0.8232` (`+0.004`, `44W/31L/38T`, exact sign `p = 0.17`, 95% CI `[-0.018, +0.026]`): flat. Pages with tables (`n = 19`): `-0.019` composite / `-0.013` table TEDS, not significant and underpowered; pages with equations (`n = 36`): `+0.008` (`23W/11L`, sign `p = 0.058`). Cap-length runaways: OvisOCR2 `2`, OvisOCR3 `3`; one of OvisOCR3's is a new runaway on a mostly English page (`jiaocaineedrop_en_223`, 12 CJK characters in its ground truth: OvisOCR2 `0.873` in 586 tokens, OvisOCR3 runs to the 8,192 cap). The promotion gate item "adds no repeat loops" therefore **fails by one page on held-out data**; across every suite measured, cap-length pages total 9 for OvisOCR2 and 5 for OvisOCR3. A trace of that page shows the loop guard is not what misses: it fires on the first attempt (cropped, 123 tokens) and on the uncropped retry (711 tokens). The third attempt, the loop-breaker retry, decodes with no loop check, because `can_loop_recover` requires `_loop_retry_depth < 2` (`ovis_engine.py`). OvisOCR2 stops there after 586 tokens; OvisOCR3 cycles through the chart's axis labels until the 8,192-token cap. The last retry now keeps the check: a loop that persists for 2,048 tokens stops decoding and is trimmed (`metadata["loop_trim"]`). That page now scores `0.809` in 2,874 decoded tokens (14.8 s instead of 29.8 s). The held-out OmniDoc mean goes `0.8232 -> 0.8303` with no page lower, and the 107 pages that never reach the last retry are byte-identical. All 148 held-out FinTabNet tables are byte-identical. A page that reaches the cap without the loop check firing now gets one post-cap retry instead of two (`_MAX_POST_CAP_RETRIES = 1`; 2 restores the old behaviour). The post-cap rule retries when the tail 4-gram repeat rate is at least 0.35. Under the shipped defaults it fired on one page in every traced run: a dense Chicago Tribune page that is truncated, not looping. That page drops `187.8 -> 123.2 s` (`1.53x`, paired ABBA) with an unchanged score (0, cap-length in both arms). Every other page is byte-identical: held-out OmniDoc `112/112`, FinTabNet `148/148`, olmOCR `42/42`, CJK `13/13`, plus three slowly looping pages, which reach the cap through in-decode retries. No page in any run was rescued by a second post-cap retry.

**Held-out tables (FinTabNet-OTSL tier 2 minus tier 1, 148 tables, one deterministic run per model, same harness):** TEDS `0.8448 -> 0.8828` (`+0.038`, 95% CI `[+0.009, +0.067]`, `59W/44L/45T`, exact sign `p = 0.17`, permutation `p = 0.008`), numeric-cell F1 `0.877 -> 0.907`, valid `140 -> 145`. Most of the gain is five tables OvisOCR2 never emitted as a table; OvisOCR3 is never invalid where OvisOCR2 is valid, and on the 140 tables both emit it is `+0.008`. Zero loops in both; wall (`117.4` vs `119.0 s`) and MLX peak (`2.19 GB`) equal. This settles the table stratum that the 19 OmniDoc table pages could not.

The `PureDocBench-EN` speed ratio above is unpaired (one run per model, two hours apart). On `OmniDocBench-EN`, table TEDS (`0.767 -> 0.760`) and formula similarity (`0.625 -> 0.618`) dip slightly while text similarity rises (`0.737 -> 0.744`); none of these differences is significant at n=24.

**Formula scoring re-baseline (`fs-nuok`, 2026-12-04).** The `fs-lhbz` evaluator change split multi-row alignment environments on the prediction side only, so a page whose *gold* holds one fused `aligned` block under-scored a correct prediction. Gold rows now split symmetrically (`split_splittable_equation`). This moves scores only on pages whose gold has fused rows: 1 of 24 `OmniDocBench-EN` tier-1 pages (`putnam-archive_2002_Solutions` p.1) and 4 of 120 tier-2 pages (`PPT_StewartCalcET7e_03_02` p.7, Stein *Complex Analysis* p.205, `putnam-archive_2005` p.6, `putnam-archive_2010` p.5). Earlier formula and composite values in this document on sets containing those pages were measured under the asymmetric score and are not comparable with post-fix runs; the directional conclusions above (all within noise at their n) are unchanged, and the `OmniDocBench-EN(2)` smoke pages are unaffected, so `formula=0.8898` stands. Re-baselined on the current default (`ovis:ovisocr3_8bit`, cached deterministic 2026-12-04 tier-1 run, scored both ways on identical predictions): formula `0.8570 -> 0.8851`, overall `0.8247 -> 0.8341`; the only moved page is putnam-2002 (formula `0.624 -> 0.821`, composite `0.792 -> 0.891`).

**Scorer symmetry audit and `us_gov_ocr` gold-scope repair (`fs-d1u6`, 2026-12-04).** Four evaluator changes, each pinned by a regression test in `test_outcome_eval_cpu.py`:
1. `evaluate_us_gov_ocr` scores the born-digital sources whose gold is partial by construction (`govinfo_bills`, `govinfo_plaw`, `govinfo_uscode`, `govinfo_fr`, `govinfo_budget`) as recall of the gold within the prediction: each gold block is located anywhere in the prediction by semi-global edit distance, extra page text costs nothing, and empty, length-stopped or looping prose scores 0. `govinfo_uscourts`, `scotus_opinions` and `loc_btp` have full-page gold and keep symmetric scoring. Before, a perfect transcription of a bill scored about `0.2`, because the gold leaves out line numbers, stamps and headers.
2. Prediction tables leave the prose only when the gold scores tables, the rule display math already followed. Otherwise their cell text counts as prose. `evaluate_doclaynet_gov`, whose gold prose includes table text, always flattens them.
3. Reading order matches a block whose 48-character probe also occurs earlier in the gold to the same-numbered occurrence in the prediction. Before, byte-perfect transcriptions scored reading order below `1.0` on 20 of 94 cached OmniDoc-family pages (U.S. Code `0.53-0.69`).
4. GFM table cells decode entities and `<br>` the way HTML cells do, and an all-empty GFM header row reads as a headerless table. No cached prediction used either form.

Re-derived on identical cached predictions (the fs-dvfd 2026-12-04 current-engine set, scored with both scorers):
- `us_gov_ocr`, 30 of the 31 pages (`loc_btp:181386` has no cached prediction): `us_gov_overall` `0.5996 -> 0.7521` (item mean `0.6297 -> 0.8863`). Per-source item means: bills `0.241 -> 0.991`, plaw `0.814 -> 0.978`, uscode `0.585 -> 0.961`, fr `0.536 -> 0.838`, budget `0.470 -> 0.851`, `loc_btp` `0.488 -> 0.551`. The `loc_btp` change is one almanac page whose tables the gold holds as text (`0.134 -> 0.321`). `govinfo_uscourts` (`0.831`) and `scotus_opinions` (`0.998`) do not move.
- The `public-pypdfium2` text-layer baseline in Section 5 (`US-Gov-OCR(27)`; the old scorer reproduces `0.2979` exactly) becomes `0.4865`: bills `0.9980`, plaw `0.9563`, uscode `0.9527`, fr `0.8275`, budget `0.4728` (no tables, so `table_teds` stays `0.0`), uscourts and scotus `1.0`. On uscode and fr the remaining gap is gold the page does not show, such as blocks that run onto the next page.
- `OmniDocBench-EN` tier-1, on cached predictions that reproduce the `fs-nuok` re-baseline above exactly (overall `0.8341`, formula `0.8851`): overall `0.8341 -> 0.8339`, text `0.7539 -> 0.7532`. Only putnam-2002 moves (`0.891 -> 0.882`): it writes a matrix that the gold holds as an equation as a table, and that table now counts as prose. `PureDocBench-EN(39)` overall `0.8101 -> 0.8096`, from two pages whose tables hold seal and chart text the gold ignores.
- Probe-12 per-page scores move on two pages: `budget:BUDGET-2027-PER-4-6_p36` `0.5474 -> 0.7863` and `fr:2025-15438` `0.3195 -> 0.6270`. The `fs-yqqk` x4v reference macro goes `0.741374 -> 0.786912`. Comparisons against stored per-page scores must re-score both arms with one scorer.

**Hard-slice benchmark (`fs-dvfd`, 2026-12-04, owner-selected v2).** [configs/ocr_hard_slice_v2.json](../../../configs/ocr_hard_slice_v2.json) pins a 100-page gov/archival-weighted slice drawn from a 280-page error-mining pass over every cached EN set, scored with the `fs-d1u6` evaluator (`aff6fd7`). Strata are weighted by *engine-addressable* lost points (lost minus scorer-attributable), with gov strata upweighted; membership proved stable across the scorer repair (97/100 identical). Every `fs-tkab` LoRA training page is excluded by id and source page (content-hash cross-check passed); 9 pages sharing only a coarse source document with a training page are kept and flagged in the manifest. Baseline under the current default engine: mean `0.8071`, `19.29` lost points (`17.47` engine-addressable) — pillars: text `0.8146` (69 pages), table TEDS `0.8259` (48), formula `0.8274` (8), reading order `0.9796`, olmOCR tests `145`. Across the full 280 pages the engine's addressable losses rank: tables `8.1` > formulas `8.0` > handwritten archival scans `6.3` > multi-column `5.8` > legal photos `4.7`; `gov_digital` fell from first to ninth once its partial-gold artifacts were repaired. Future accuracy probes should gate on this slice rather than the tier-1 samples.

**Gold repairs (`fs-i3kw`, 2026-12-04).** Annotated text the scorer does not require (page headers, footers, page numbers, footnotes) now loads as `optional_blocks` (`omnidoc_layout_gold`, used by the fast-shared loaders and `benchmark_outcomes.py`), and the evaluator removes at most one transcription of each before scoring, so writing it or leaving it out scores the same; required text is never removed. Gold titles written `## Title` are stripped like predictions, display math no longer crosses a blank line, and a gold equation holding several `$$` displays counts as several equations. US Gov bills, public-law, US Code and Federal Register gold is now the page's contiguous run of the document, cut where the page ends, re-sliced from the cached raw files on every load (`reslice_gold=True`). A perfect transcription now scores >= 0.999 on 1,223 of 1,224 OmniDocBench-EN and PureDocBench pages, with or without its furniture (before: 33 pages below without furniture, 981 with); the exception is putnam-archive 2011 p.3 (`0.995`), whose gold keeps a `$$` display inside a text block. The page's own text layer now scores `1.000` on FR 2026-23679 (was `0.822`) and `0.989` on US Code title 43 ch. 3 (was `0.884`). A figure the gold leaves without text is still charged when transcribed (docstructbench ST-169 p.76, `0.324`): making it optional would let markup choice or hallucinations near figures go free — the engine-side fix is emitting the diagram as an image. Re-derived on cached predictions (111 pages move, 105 up / 6 down — the downs are furniture text that had been earning chance-alignment credit): OmniDocBench-EN tier-1 `0.8339 -> 0.8757` (text `0.7532 -> 0.8787`); PureDocBench-EN(39) `0.8096 -> 0.8219`; `us_gov_ocr(31)` item mean `0.8795 -> 0.8917` (fr `0.838 -> 0.889`, uscode `0.961 -> 0.999`); `public-pypdfium2` US-Gov-OCR(27) `0.4865 -> 0.4929`; hard slice v2 `0.8071 -> 0.8322` (lost `19.29 -> 16.78`; the config carries the new baseline); probe-12 x4v macro `0.7869 -> 0.8104`. FinTabNet and olmOCR are unchanged. Earlier OmniDocBench, PureDocBench and `us_gov_ocr` numbers cannot be compared with post-fix runs. Known leftover: `evaluate_doclaynet_gov` still charges furniture (no cached predictions to re-derive). The pdfium `\x02` hyphen markers originally listed here are fixed in the follow-up note below.

**Hybrid tables are the default (`fs-i1hm`, 2026-12-04).** `table_mode="hybrid"` (`DEFAULT_TABLE_MODE`): GFM everywhere, except tables with real colspan/rowspan stay HTML. Paired gfm-vs-hybrid on the base M5 (x4v default, 152 pages — the full hard slice plus 52 mined table pages — four deterministic passes, byte-identical replicates): table TEDS **`+3.11 pp`** (95% range `[+1.76, +4.89]`; 36 up, 2 down by at most `0.014`), text / reading-order / formula deltas exactly `0` on every page, no new loops or cap-length pages, wall `0.996x`, peak MLX within `0.06 GB`. Gates re-verified unchanged under the post-`fs-i3kw` scorer and gold. Hard slice v2 on the M5 under the current scorer: mean `0.8402 (gfm) -> 0.8510 (hybrid)`, table TEDS `0.7970 -> 0.8216` (the config's `baseline_hybrid_m5` carries these; its main baseline remains the mining-corpus derivation). The blocking repeat-detector false-hit was in the scorer, not the engine: `repeat_4gram_rate` on raw markdown counted HTML tag names as words, so 3 of 174 gold tables crossed the loop line only in their HTML form; validity sites now use `content_repeat_rate`, which flattens tables to cell text first (no cached GFM prediction's rate changes). `strict_markdown_grammar=True` keeps its GFM prompt under the new default. Note: the parquet pipeline's config hash includes `table_mode`, so existing default-config parquet runs will re-OCR completed shards once after upgrading.

**`doclaynet_gov` furniture made free; first post-repair baseline (`fs-i3kw` follow-up, 2026-12-04).** `evaluate_doclaynet_gov` now removes at most one transcription of each annotated header/footer region before its edit-distance pillar (`_drop_optional_text`, the same rule the OmniDoc loaders use), so transcribing or omitting page furniture scores the same; the `header_footer_leak_rate` diagnostic still measures the prediction before the removal. Perfect-transcription ceiling is `1.0` on all 90 tier-2 pages, with or without furniture. The suite had no cached predictions, so fresh ones were generated on the base M5 at this commit's engine (x4v default, hybrid tables, AV formula routing) under the harness regime (`benchmark_outcomes.py` defaults: `ocr_pdf(dpi=200, use_native_text=True)`; routes: 28 native-text bypass / 55 `ovis` / 7 `apple-vision`). Evaluator-only delta on identical predictions: overall `0.682924 -> 0.703304` (`+2.04`; text `+4.08 pp`; 44 pages up, 11 down by at most `0.016` — the chance-alignment-credit family); the leak diagnostic reads `0.5625`, so the engine writes furniture on over half the annotated pages and the old charge was routine. An image-path run of the same 90 pages measured the same effect (`0.676687 -> 0.696502`, `+1.98`). **New baseline (current default engine, harness regime, this scorer): `doclaynet_overall 0.7033`** (text `0.5955`, reading order `0.8111`). The earlier `0.6480` predates the x4v/hybrid engine and this scorer and is not comparable. Predictions and per-page scores are kept under the ticket receipts so future scorer work can re-derive without a GPU run.

**pdfium `\x02` hyphen markers rejoined (`fs-i3kw` follow-up, 2026-12-04).** `pypdfium2` marks a word it split at a line-end hyphen with `\x02`; the gov slicer already removed the marker when locating gold on a page, but the loaded gold text kept it, so a correct transcription of the rejoined word ("Immigrant" against gold "Immi`\x02`grant") was charged. Perfect-transcription ceilings were blind to this by construction — a gold-built prediction carries the same marker and self-cancels — which is why it survived the ceiling audit. Gold is now rejoined at extraction and when loading manifests staged before the fix (`_rejoin_pdfium_hyphens`). Scope measured on the loaded corpus: 12 markers on 3 of 31 `us_gov_ocr` pages (2 scotus, 1 uscourts). Re-scored on identical cached predictions: scotus 26a560 `0.9944 -> 0.9981` (M5 fresh run `0.9900 -> 0.9937`), scotus 25-95 `0.9977 -> 1.0000`, uscourts 517 unchanged; `us_gov_ocr(31)` item mean `0.8917 -> 0.8919`; hard slice v2 mean `0.832154 -> 0.832191` and `baseline_hybrid_m5` gfm/hybrid `+0.000037` (the config carries the refreshed values; all 4-significant-digit numbers in the notes above are unchanged).
- No FinTabNet or olmOCR score moved. `doclaynet_gov` had no cached predictions at the time, so its `0.6480` (`decision-m5-ocr9-tier2-20261202`) could not be re-derived; fresh predictions and a new baseline exist in the doclaynet furniture note below. Its pages can move where the prediction contains a table, or where a gold block's opening words also occur earlier in the gold, because reading order is half of its composite. Earlier `us_gov_ocr` numbers in this document, `docs/BENCHMARKS.md` and the decision records were measured with symmetric scoring and cannot be compared with post-fix runs.

### 6.1 Deterministic Local Staging, CLI Presets & Verification Workflow (`OCR-7`)

Because `ATH-MaaS/OvisOCR3` has no owner-published MLX Hub repository yet, `fast-ocr` keeps staging deterministic and local with zero unauthorized Hub uploads:

```bash
# Stage or SHA-256 verify local OvisOCR3-8bit ($HOME/.cache/fast-silicon/ovisocr3_8bit)
python scripts/setup_all.py --packages ocr --ocr-model ovisocr3

# Zero-MLX CLI verification of the active default, explicit OvisOCR3, and OvisOCR2 fallback
fast-ocr verify --json
fast-ocr verify --ocr-model ovisocr3 --json
fast-ocr verify --ocr-model ovisocr2 --json
```

- **Precedence (`fast_ocr.paths.resolve_paths` / `resolve_ocr_model_dir`):**
  1. Explicit `v7final` / `ovis-gfm` or `FAST_OCR_PREFER_GFM=1` on base presets -> staged `v7final` if present.
  2. Explicit `--ocr-model ovisocr3` (`ovis3`) -> `$FAST_OCR_OVIS3_MODEL_DIR` else `$HOME/.cache/fast-silicon/ovisocr3_8bit` (fails loudly if uncached).
  3. Default (`None` / `""` / `"ovis"`) -> staged `OvisOCR3-8bit` when present, cleanly falling back to `mlx-community/OvisOCR2-8bit` when uncached.
  4. Explicit `--ocr-model ovisocr2` (`ovis2`) -> always pins `mlx-community/OvisOCR2-8bit` even when `OvisOCR3-8bit` is staged.
- **Integrity (`sha256_manifest.json`):** `scripts/setup_all.py` converts a writable copy of `ATH-MaaS/OvisOCR3` (`8-bit affine, group_size=64`), atomically writes `sha256_manifest.json` covering `config.json`, `tokenizer.json`, `model.safetensors.index.json`, and `*.safetensors`, and verifies every digest. `fast-ocr verify --json` validates the manifest and tokenizer via pure-Rust `tokenizers` without importing MLX.
