# fast-ocr

Convert PDFs, scanned pages, and dense financial tables into clean Markdown and rectangular GFM tables locally on Apple Silicon. Routes work across three tiers without training: native PDF text bypass via `pypdfium2` (`139-220 pp/s`), isolated Apple Vision on the 16-core Neural Engine (`5-9.6 pp/s`), and lazy Qwen3.5 VLM escalation (`OvisOCR3-8bit` default when staged, automatic `OvisOCR2-8bit` fallback, or `NuExtract3`) backed by [`fast-qwen3`](../fast-qwen3/README.md).

Across a 96-page public benchmark suite (`olmOCR-bench`, `FinTabNet-OTSL`, `OmniDocBench-EN`), the `auto` router scores **0.616 on `olmOCR(42)` (`42/42`)**, **0.894 TEDS on `FinTabNet(30)` (`30/30`)**, and **0.657-0.687 on `OmniDocBench(24)`**, running **1.22-2.05x** faster than stock `mlx_vlm OvisOCR2-8bit` on full VLM pages and **3.47x** faster on mixed digital PDFs with region splicing. Zero telemetry, no account, and runs 100% offline.

## Example: Strict Markdown Table Locking

Raw multi-column table crops often drop alignment pipes or collapse adjacent cells into whitespace-separated runs under unconstrained OCR. Ink-tight cropping plus column-locked decoding emits clean rectangular GFM Markdown (illustrative example):

| Unconstrained OCR text (illustrative collapsed cells) | `fast-ocr --format markdown --strict-markdown-grammar` |
| --- | --- |
| `Segment 2024 2023`<br>`Cloud Revenue $1,420 $1,105`<br>`Operating Margin 28.4% 24.1%` | `\| Segment \| 2024 \| 2023 \|`<br>`\| --- \| ---: \| ---: \|`<br>`\| Cloud Revenue \| $1,420 \| $1,105 \|`<br>`\| Operating Margin \| 28.4% \| 24.1% \|` |

## Requirements

- Apple Silicon Mac (`M1-M5`), macOS 15+ recommended across the monorepo (Apple Vision and MLX support `macOS 14+`; verified on macOS 26.6 and 27.2.1), Python 3.12+, and `uv`. Non-macOS targets (Linux, Windows, Intel Macs) are unsupported because Apple Vision requires macOS frameworks.
- Clean digital PDFs and Apple Vision ANE OCR require zero Hugging Face weights. The default VLM is `OvisOCR3-8bit` when staged locally (`$FAST_OCR_OVIS3_MODEL_DIR` or `$HOME/.cache/fast-silicon/ovisocr3_8bit`, deterministically converted from `ATH-MaaS/OvisOCR3` with SHA-256 manifest verification via `python scripts/setup_all.py --packages ocr --ocr-model ovisocr3`; see `fast_ocr/paths.py`). When `OvisOCR3-8bit` is uncached, VLM escalation cleanly falls back to `mlx-community/OvisOCR2-8bit` (~2.6 GB) once when first used. `--ocr-model ovisocr3` requires the staged `OvisOCR3-8bit` build and `--ocr-model ovisocr2` explicitly pins `OvisOCR2-8bit`. On Base M5, `OvisOCR3-8bit` scored `0.6661` vs `0.6402` on `olmOCR(42)`, `0.8941` vs `0.8781` TEDS on `FinTabNet(30)`, `0.8828` vs `0.8448` TEDS on held-out `FinTabNet(148)`, `0.7460` vs `0.7438` on `OmniDocBench(24)`, and `0.7039` vs `0.5928` on `PureDocBench-EN` real (`24`) at equal speed and memory ([receipt](docs/OCR_BENCHMARKS_AND_BASELINES.md#6-ovisocr3-vs-ovisocr2-base-m5-2026-11-27-paired-abba-max_tokens8192-in-both-arms)).

## Quickstart

```bash
git clone https://github.com/mikewolfd/fast-silicon
cd fast-silicon
uv sync --python 3.13 --package fast-ocr --inexact
```

```python
from fast_ocr import FastOCR

with FastOCR(backend="auto") as ocr:
    page = ocr.ocr_image("table_scan.png")
    print(page.text)
    pages = ocr.ocr_pdf("packet.pdf", triage_dpi=100)
```

```bash
python scripts/setup_all.py --packages ocr --ocr-model ovisocr3
.venv/bin/fast-ocr verify --json
.venv/bin/fast-ocr run document.pdf --backend apple-vision --format markdown
.venv/bin/fast-ocr run table_scan.png --backend ovis --ocr-model ovisocr3 --format markdown --strict-markdown-grammar --zoom-recover
.venv/bin/fast-ocr run table_scan.png --backend ovis --ocr-model ovisocr2 --format markdown
.venv/bin/fast-ocr run mixed_page.png --backend auto --region-routing --format markdown
.venv/bin/fast-ocr run packet.pdf --backend auto --triage-dpi 100 --json --out out_dir/
.venv/bin/fast-ocr run hard_scan.pdf --backend auto --escalate-qwen4 --max-error-rate 0.10 --format markdown
.venv/bin/fast-ocr parquet inputs.parquet out_ocr/ --backend auto --shard-rows 64 --json
```

## Routing and key defaults

| Tier | Trigger | Behavior |
| --- | --- | --- |
| **Native PDF text** | Clean digital text pages (`0` control garble) | Extracts `pypdfium2` text directly without rasterizing (`139-220 pp/s`), stripping stamps while rasterizing vector-outlined pages. |
| **Apple Vision ANE** | Clean single-column scans / raster pages | Runs isolated macOS `VNRecognizeTextRequest` with multi-band dedup (`workers=4` reaches `9.61 pp/s` on resized table crops; `4.97-7.55 pp/s` full pages), 360-deg orientation, tiny-crop upscaling, and GFM synthesis. |
| **Qwen3.5 VLM (`Ovis`)** | Tables, ledgers, formulas, or low-conf pages | Escalates asynchronously behind ANE pre-analysis (`FastOvisOCREngine`) via continuous rolling `B=8` batched speculative PLD (`K=4`), falling back to static length waves for JSON schemas, sampling, or telemetry. |

- **Preprocessing & speculative decode:** Ink-tight cropping cuts ViT tokens `56-61%`; `compute_adaptive_max_pixels` caps standard pages at `3.15M` px (`1.873x` faster `olmOCR-bench(21)`, `-1.94 GB` peak RAM, preserving the `16.78M` escape for tiny-font scans; pages with low Vision confidence but no tiny-font flag take the `3.15M` cap: an owner decision of 2026-11-28, giving `1.84x` on `olmOCR(42)`, `+2` tests, `4.6 -> 2.4 GB` MLX peak on capped pages, and one old scan losing 1 of 6 tests; `low_confidence_escape=True` / `--low-confidence-escape` turns it off); `analyze_page_from_lines` excludes isolated court-caption/bullet delimiters (`+3.64 pp` on `us_gov_ocr` judicial); default Tier-2 `strip_running_headers_footers` + gated `normalize_faded_scan_image` lift Base M5 `olmOCR-bench(42)` from `0.6128` to `0.6402` (`headers_footers 4/12 -> 7/12`); raising the `benchmark_outcomes.py` `fast-ocr` `--ocr-max-tokens` default from `4096` to `8192` eliminates `OmniDocBench-EN(24)` truncations (`0.6910 -> 0.7437`, `24/24` valid, `1.147x` faster, `0` `table_tests` regressions); camera-gated `--deskew auto` boosts `CORD-v2` recall `+10.9 pp` at `1.64x` speed; the full multilingual output head is the default: an owner decision of 2026-11-28, measured on `OvisOCR3` (CJK pages `13W/0L`, `0.21 -> 0.70`; Latin pages near-identical text at `1.045-1.096x` wall and a slightly lower MLX peak) and confirmed on the `OvisOCR2` fallback (CJK `0.10 -> 0.55`, `11W/0L`; FinTabNet byte-identical at `1.075x`); the 140K Latin/math subset stays opt-in (`latin_only=True` / `--latin-only`) for known Latin-only corpora; zero-copy rolling `B=8` batched PLD (`K=4`) plus compact-table `B=16 AR` (`1.235x` on `FinTabNet-30`) and single-pass `gpu_argmax_conf` (`0.914` AUROC) speed VLM decoding without extra MLX RAM; and opt-in `v7final` (`--ocr-model v7final` / `FAST_OCR_GFM_MODEL_DIR`) lifts `OmniDocBench-EN(24)` to `0.7472` (`24/24` valid at `8192` tokens, `1.254x` faster) and `FinTabNet-OTSL(30)` `NumF1` to `0.8923` (`1.508x` faster) both measured against stock `OvisOCR2-8bit`, now the fallback behind `OvisOCR3`; the preset stays opt-in and does not change the default VLM.
- **Memory & opt-in flags:** `--kv-i8 auto` keeps BF16 until context exceeds `16K/32K` on M5 or `8K/16K` on M4; `--gdn-state-mode auto` switches GDN recurrent state to `int8_blk32` (`3.76x` smaller) on large batches; outlier `>=8K`-vis-tok pages isolate into `B=1` while standard pages sort `shortest_first` (`1.172x` on `OmniDocBench-EN(12)`); ANE pool workers auto-cap at `2` on `<= 28 GB` Macs (`4` on `>= 36 GB`); `--triage-dpi` defaults to `72` on `parquet`; `--region-routing` reaches `3.47x` on mixed digital PDFs; `--max-error-rate` (and `--conformal-calibration`) replaces heuristic escalation thresholds with exact finite-sample Split-CRC (`+B/(n+1)`) on zero-cost `LogprobConfidence.min_window_margin` (running 300-DPI PDF retry before optional `--escalate-qwen4` handoff); and `--drop-white-patches` stays off by default.

## Benchmark highlights

Measured on 48 GB M4 Pro (`macOS 26.6`) and 24 GB Base M5 (`macOS 27.2.1`) ([cross-silicon OCR tables](../../docs/BENCHMARKS.md#13-vision-ocr-category-5--apple10-nax-prefill-validation-2026-11-23), [full 96-page results](../../docs/BENCHMARKS.md#162-post-fix-fast-qwen3-fast-ocr-fast-embeddinggemma-2-vision--fast-pplx-results)):

| Suite / Workload | Engine | M4 Pro (48 GB) | Base M5 (24 GB) | Notes |
| --- | --- | ---: | ---: | --- |
| **`olmOCR-bench(42)` (`auto`, `OvisOCR3-8bit`)** | **`fast-ocr` (`auto`)** | - | **0.6661** (`42/42`, 0 loops) | `+2.59 pp` vs `OvisOCR2-8bit` (`0.6402`, `1.040x` pp/s, paired ABBA) |
| **`FinTabNet-OTSL(30)` (`auto`, `OvisOCR3-8bit`)** | **`fast-ocr` (`auto`)** | - | **0.8941** TEDS (`30/30`) | `+1.60 pp` vs `OvisOCR2-8bit` (`0.8781`); held-out `FinTabNet(148)` **0.8828** (`+3.80 pp`) |
| **`OmniDocBench-EN(24)` (`auto`, `OvisOCR3-8bit`)** | **`fast-ocr` (`auto`)** | - | **0.7460** (`24/24`, 0 loops) | Held-out `OmniDocBench(113)` **0.8303** after loop-trim; `PureDocBench-EN` real **0.7039** (`+11.11 pp`) |
| **`olmOCR-bench(42)` (`auto`, `OvisOCR2` fallback)** | `fast-ocr` (`auto`) | **0.6155** (`42/42`, 0 loops) | **0.6402** (`41/42`, 0 loops) | Automatic fallback when `OvisOCR3-8bit` is uncached (`--ocr-model ovisocr2`) |
| **`FinTabNet-OTSL(30)` (`auto`, `OvisOCR2` fallback)** | `fast-ocr` (`auto`) | **0.8935** TEDS (`30/30`, 1.02 score/s) | **0.8867** TEDS (`30/30`, 0.93 score/s) | `+5.6 pp` (M4P) / `+2.7 pp` (M5) over baseline |
| **`OmniDocBench-EN(24)` (`auto`, `OvisOCR2` fallback)** | `fast-ocr` (`auto`) | **0.6574** (`22/24`, 0 loops) | **0.6872** (`22/24`, 0 loops) | `+7.7 pp` (M4P) / `+10.5 pp` (M5) over baseline |
| **`olmOCR-bench(4)` (forced VLM)** | `fast-ocr` (`OvisOCR2-8bit`) | **0.8438** (`4/4`, 5.75 GB) | **0.8438** (`4/4`, 5.01 GB) | **1.44x** (M4P) / **2.05x** (M5) vs stock `mlx_vlm OvisOCR2` |
| **Mixed digital PDF splice** | `fast-ocr` (`--region-routing`) | **3.47x** (`2.75 s -> 0.79 s`) | Opt-in (`False` default) | Lifts `govinfo_uscourts` `+7.7 pp` to `0.9707` |
| **Parallel ANE (`n=16` crops)** | `AppleVisionOCR` (`workers=4`) | **9.61 pp/s** (`1.67 s`, 1.59x serial) | - | `FastOCR.ocr_images(..., batch_size=16)` runs `9.47 pp/s` |
| **`B=1` Logprob confidence** | `fast-ocr` (`gpu_argmax_conf`) | **0.9135** AUROC (`FinTabNet-30`) | `0` extra MLX RAM | On-GPU Metal SIMD top-1/top-2/logsumexp (`+6.5-12.8%` `B=1` decode) |
| **Rolling batched PLD (`B=16`)** | `fast-ocr` (`OvisOCR2-8bit`) | **1.49x** mixed / **1.27x** OmniDoc | **2.43-2.96 GB** | `Mixed(8+8)` **0.281** vs `0.189 pp/s`; `FinTabNet(30)` **-33.5%** RAM (`0.902` TEDS, `0` loops) |

*(On small 2-page forced-VLM checks against stock `mlx_vlm OvisOCR2-8bit`, `FinTabNet(2)` ran `1.22-1.72x` and `OmniDocBench(2)` ran `1.51-1.53x`, `2.44-2.74x` faster than `GLM-OCR`/`LightOnOCR-2`.)* [Architecture & OCR specs](docs/OCR_RESEARCH_AND_ARCHITECTURE.md)

### 6-Model VLM Comparison & Zero-Cost Hallucination Detection (Base M5, 2,490 Pages)

In our pre-registered blind study ([Paper #8](../../research/08-gated-vlms-attention-hallucination/main.pdf), [blind receipt](../../research/08-gated-vlms-attention-hallucination/artifact/receipts/wave2b_blind_summary.json)), all six open-weights VLMs were evaluated head-to-head on Base M5 (`24 GB`, `0` swap growth, `0` attention-overflow pages) across `2,490` document pages (`450`/model; `240` matched control for `Qwen3-VL-4B`) under identical greedy **raw `2,048`-token** extraction with per-layer attention hooks (no `fast-ocr` cropping, zoom-recovery, or `8,192`-token budget, so absolute OCR scores sit below the full production `fast-ocr` table above):

| Model | Blind Canonical Score (`N=120`) | Blind Raw Score | Error Rate (`<0.85`) | OmniDoc | FinTabNet | Zero-Cost `mwm` AUROC (ALL / `HC>2`) | Mean Speed (w/ Hooks) | Peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **`OvisOCR3-0.8B` (`G1`, gated, default VLM)** | **0.5704** | **0.6455** | **57.5%** | **0.856** | **0.758** | `0.780 / 0.708` | **9.83 s/pg** | **5.50 GB** |
| `LightOnOCR-2-1B` (`U1`, ungated) | 0.4609 | 0.5364 | 70.0% | 0.765 | 0.268 | `0.780 / 0.725` | 35.24 s/pg | 13.53 GB |
| `GLM-OCR-0.9B` (`U2`, ungated) | 0.4384 | 0.4672 | 69.2% | 0.742 | 0.108 | `0.705 / 0.660` | 19.02 s/pg | 6.36 GB |
| `Qwen3-VL-4B` (`U4`, ungated, `N=60` blind) | 0.4332 | 0.4897 | 70.0% | 0.745 | 0.282 | `0.848 / 0.794` | 43.43 s/pg | 7.45 GB |
| `Gemma-4-E2B` (`U3`, ungated) | 0.4332 | 0.4764 | 81.7% | 0.600 | 0.565 | `0.892 / 0.860` | 23.97 s/pg | 9.59 GB |
| `LightOnOCR-3-4B` (`G2`, gated) | 0.4308 | 0.5126 | 71.7% | 0.767 | 0.087 | `0.756 / 0.726` | 32.06 s/pg | 8.14 GB |

- **Why `fast-ocr` defaults to `OvisOCR3-0.8B` + zero-cost `min_window_margin` Split-CRC (`--max-error-rate`):** `OvisOCR3-0.8B` beat every rival—including `4B` specialists—by **`+11.0 pp` canonical** (`+10.9 pp` raw) while running **`2.0–4.4x` faster** at the lowest peak memory (`5.50 GB`). Across **0/6** models did any raw attention-based hallucination detector (`Lookback`, `OPERA`, `VAR`, `alpha_vis`) beat free `LogprobConfidence.min_window_margin` (`0.705–0.892` ALL), and `47/48` `mwm + attention` combinations added no significant lift, because `73.1%–88.6%` of confident errors stem from truncation/repetition, structural/format mismatches, and layout omissions rather than visual-ink misreads.

## Limitations, Prior Art & License

- **Limitations:** macOS only (`VNRecognizeTextRequest` is unavailable on Linux/Windows). M4 Pro hosts on macOS `< 27.2` run slower on Apple Vision tiny-crop ANE upscaling than macOS 27.2.1+. `latin_only=True` (`--latin-only`) prunes the output head to 140K Latin tokens for a `1.045-1.096x` speedup on known Latin-only corpora; it cannot write CJK, Cyrillic or other non-Latin text, so leave it off for mixed documents.
- **Prior art:** Combines Apple `Vision`, `pypdfium2`, `mlx_vlm`, `llguidance`, and `ATH-MaaS/OvisOCR3` (staged 8-bit default) / `mlx-community/OvisOCR2-8bit` / `NuExtract3` checkpoints. For fast 1-vector page retrieval without full OCR text generation, use [`fast-embeddinggemma-2`](../fast-embeddinggemma-2) or [`fast-pplx`](../fast-pplx).
- **License:** Package code is [MIT licensed](LICENSE); upstream VLM weights keep their original licenses (Qwen / AIDC / Numind).
