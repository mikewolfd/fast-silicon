# OCR-8: Confidence-Gated `zoom_recover="auto"` and `continue_on_truncation` ABBA (Apple M5)

`scripts/bench_ocr8_zoom_trunc_m5.py` ran a paired ABBA evaluation (`A1/B1/C1/C2/B2/A2`, `rounds=1`, `max_tokens=8192`, `collect_logprob_confidence="auto"`) of `FastOvisOCREngine.ocr_images` (`OvisOCR3-8bit`) across four suites (`343` pages x 6 runs = `2,058` pages) on Apple M5 (24 GB):

- `base`: `zoom_recover=False, continue_on_truncation=False` (current defaults)
- `zoom_auto`: `zoom_recover="auto", continue_on_truncation=False` (triggers zoom recovery only when `p05_logprob < -0.15`, `min_window_logprob < -0.20`, or `min_window_margin < 2.0`, routed through the `OCR-13` table-overlap append guard)
- `cont_trunc`: `zoom_recover=False, continue_on_truncation=True` (continues non-loop pages truncated at `max_tokens`)

## Decision: Keep Both Opt-In

Promotion rule: promote a flag to default only if paired Base M5 ABBA delivers `>= +0.5 pp` Numeric Cell F1 (`fintabnet_otsl`) or `olmOCR` overall macro gain with `0` regressions across `fintabnet_otsl`, `olmocr_bench`, and `omnidocbench_en` at `<= 3.0%` E2E wall overhead.

- **`zoom_recover="auto"`: KEEP OPT-IN (`promote_to_default = False`).**
  - Confidence gating fired on `32/343` pages (`9.3%`), keeping `311/343` confident pages at zero zoom overhead and zero peak MLX RAM change (`+0.0000..+0.0012 GB`).
  - On `fintabnet_otsl(150)`, the `OCR-13` append guard blocked all `9` triggered candidates (`0` appends, `+0.000 pp` Numeric Cell F1 and TEDS), preventing table corruption at `+13.78%` wall time.
  - On `olmocr_bench(42)`, `zoom_auto` lifted **`long_tiny_text` by `+3.896 pp`** (`0.792208 -> 0.831169`) and **`overall_no_hf` by `+0.649 pp`** (`0.749935 -> 0.756429`), confirming its value as an opt-in mode for tiny-print and degraded scans.
  - Across general suites, appended zoom snippets caused small regressions on `olmocr_bench` `overall_macro` (`-0.634 pp`), `us_gov_ocr` (`-0.393 pp`), and `omnidocbench_en` (`-0.159 pp`), while adding `+6.12%` to `+14.33%` E2E wall time (`> 3.0%` budget).
- **`continue_on_truncation`: KEEP OPT-IN (`promote_to_default = False`).**
  - Zero eligible non-loop truncations occurred across all `343` pages at `max_tokens=8192` (`cont_applied = 0` everywhere; the single `finish_length=1` page in `omnidocbench_en` was properly skipped by the anti-loop guard).
  - Exact `0.000 pp` metric delta on all four suites, `-0.14%..+0.45%` wall variance (`<= 3.0%`), and `+0.0000..+0.0012 GB` peak MLX RAM. Default remains `False`; callers with tighter `max_tokens` budgets or unusually dense pages can opt in.

## Paired ABBA Summary (Apple M5, `OvisOCR3-8bit`)

| Suite (`n`, `bs`) | Arm | Mean Wall (`run1 / run2`) | Wall Delta | Peak MLX RAM | Zoom (`trig/app`) | Cont (`app/len`) | Primary Score | Delta (pp) | Secondary Metrics |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `fintabnet_otsl` (`150`, `16`) | `base` | `137.42s` (`137.59 / 137.26`) | -- | `2.0411 GB` | `0 / 0` | `0 / 0` | `0.906647` | -- | `TEDS 0.8833`, `TEDS-S 0.9085`, `valid 1.0` |
| `fintabnet_otsl` (`150`, `16`) | `zoom_auto` | `156.36s` (`156.76 / 155.96`) | `+13.78%` | `2.0413 GB` | `9 / 0` | `0 / 0` | `0.906647` | `+0.000` | `TEDS 0.8833 (+0.000)`, all 9 blocked by guard |
| `fintabnet_otsl` (`150`, `16`) | `cont_trunc` | `137.23s` (`137.28 / 137.18`) | `-0.14%` | `2.0413 GB` | `0 / 0` | `0 / 0` | `0.906647` | `+0.000` | `TEDS 0.8833 (+0.000)`, `valid 1.0` |
| `us_gov_ocr` (`31`, `8`) | `base` | `137.73s` (`137.76 / 137.71`) | -- | `2.7932 GB` | `0 / 0` | `0 / 0` | `0.646535` | -- | `table 0.6956`, `text_ned 0.4025`, `valid 1.0` |
| `us_gov_ocr` (`31`, `8`) | `zoom_auto` | `157.48s` (`157.46 / 157.50`) | `+14.33%` | `2.7944 GB` | `3 / 1` | `0 / 0` | `0.642603` | `-0.393` | `table 0.6956 (+0.000)`, `text_ned 0.4104` |
| `us_gov_ocr` (`31`, `8`) | `cont_trunc` | `137.75s` (`137.74 / 137.76`) | `+0.01%` | `2.7944 GB` | `0 / 0` | `0 / 0` | `0.646535` | `+0.000` | `table 0.6956 (+0.000)`, `valid 1.0` |
| `olmocr_bench` (`42`, `8`) | `base` | `151.63s` (`151.78 / 151.48`) | -- | `2.6063 GB` | `0 / 0` | `0 / 0` | `0.761849` | -- | `no_hf 0.7499`, `long_tiny_text 0.7922`, `valid 1.0` |
| `olmocr_bench` (`42`, `8`) | `zoom_auto` | `164.69s` (`164.64 / 164.74`) | `+8.61%` | `2.6063 GB` | `9 / 5` | `0 / 0` | `0.755510` | `-0.634` | `no_hf 0.7564 (+0.649)`, `long_tiny_text 0.8312 (+3.896)` |
| `olmocr_bench` (`42`, `8`) | `cont_trunc` | `151.42s` (`151.37 / 151.47`) | `-0.14%` | `2.6063 GB` | `0 / 0` | `0 / 0` | `0.761849` | `+0.000` | `no_hf 0.7499 (+0.000)`, `valid 1.0` |
| `omnidocbench_en` (`120`, `8`) | `base` | `582.60s` (`581.25 / 583.96`) | -- | `5.0095 GB` | `0 / 0` | `0 / 1` | `0.815943` | -- | `table 0.8240`, `text_ned 0.1313`, `valid 1.0` |
| `omnidocbench_en` (`120`, `8`) | `zoom_auto` | `618.24s` (`617.88 / 618.61`) | `+6.12%` | `5.0095 GB` | `11 / 6` | `0 / 1` | `0.814351` | `-0.159` | `table 0.8240 (+0.000)`, `text_ned 0.1361` |
| `omnidocbench_en` (`120`, `8`) | `cont_trunc` | `585.24s` (`585.08 / 585.40`) | `+0.45%` | `5.0095 GB` | `0 / 0` | `0 / 1` | `0.815943` | `+0.000` | `table 0.8240 (+0.000)`, `valid 1.0` |

## Reproduction

```bash
PYTHONPATH="packages/fast-ocr/src:packages/fast-shared/src:packages/fast-qwen3/src" \
  .venv/bin/python scripts/bench_ocr8_zoom_trunc_m5.py \
  --suites fintabnet_otsl,us_gov_ocr,olmocr_bench,omnidocbench_en \
  --arms base,zoom_auto,cont_trunc \
  --rounds 1 \
  --out artifacts/ocr8_m5_abba.json
```
