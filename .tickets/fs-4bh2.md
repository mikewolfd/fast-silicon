---
id: fs-4bh2
status: closed
deps: []
links: [fs-kkvm]
created: 2026-12-11T20:54:52Z
type: task
priority: 2
tags: [fast-gpt-oss, fast-shared, moe, metal, xort]
---
# Reuse packed expert weights across GPT-OSS 20B decode requests on M5

Eight similar requests made 32 expert selections per layer but used only 4.29 distinct experts on average. Packed decode repeatedly unpacked the same weights. The M5 kernel now unpacks each selected weight block once for up to four requests. It preserves each request’s accumulation order and output position. The dispatch applies to uniform L12 XORT decode at batch sizes 2–8.

## M5 results

| Workload | Packed before | Packed after | Native reference |
| --- | ---: | ---: | ---: |
| Eight invoices, JSON decode | 1.604 s | 1.146 s | 1.141 s |
| Eight invoices, free-text decode | 2.996 s | 2.167 s | 2.004 s |
| Eight unrelated prompts, free-text decode | 3.755 s | 3.094 s | 3.765 s |
| Eight requests, fixed token history | 59.01 ms/step | 44.22 ms/step | 47.38 ms/step |
| Structured extraction and tool calling, end to end | 23.79 s | 20.22 s | 19.44 s |
| Instruction following, knowledge and math, end to end | 62.86 s | 58.33 s | 64.15 s |

The strict paired packed comparison passed with zero added swap. Structured-output and reasoning scores held at 0.9124 and 0.7778. All 34 individual scores and validity counts matched. The native suite reference came from a separate run. Two generation comparisons reproduced the invoice result, but background activity prevented timing certification. Treat the 5 ms difference from native as a tie.

Full-vocabulary logits matched bit-for-bit over 16 fixed decode steps at each batch size 1–8. Greedy generation matched the previous packed model. All four Metal variants compiled with zero register spill and all 51 focused regression tests passed.

[Full results and worker receipts](../scratch/a3_120b_gate1/m5_20b_decode_results.md). The strict outcome comparison is recorded in `job-3a21bae6a504`, generation and logit parity in `job-3f3b32bd7369`, the register audit in `job-2451ac34d545`, and regression tests in `job-b017f6521890`.

## Acceptance Criteria

Demonstrate faster batched packed decode on the M5, preserve packed logits, generated tokens and task scores, and verify zero register spill.
