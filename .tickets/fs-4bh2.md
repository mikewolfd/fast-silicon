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

## M4 Pro packed prefill

The M4 Pro kernel applies each dense expert weight to up to four prompt tokens while preserving the previous packed model’s accumulation order. On one 607-token prompt, dense expert multiplication fell from 2.220 s to 0.928 s. Unpacking took 0.595 s before and 0.548 s after.

| Time to first token | Previous packed | Optimized packed |
| --- | ---: | ---: |
| Paired control, same prompts, before/after/after/before | 3.120 s | 1.822 s |
| Median of 30 Pie-format requests, 607.6 input tokens on average | 3.052 s | 1.908 s |
| Median of 30 requests with exactly 512 input tokens | 2.612 s | 1.700 s |

The paired control saved 1.298 s per request, closing 53.7% of the gap to the earlier 0.700 s native measurement. The same-session native median was 0.908 s across six measured requests. Each arm used the same M4 Pro, greedy sampling, 256 output tokens, an empty prefix cache and disabled speculation. Background GPU activity required soft benchmark admission. The run measured 0 MiB of additional swap.

All 70 completions (60 timed and 10 warmups) matched their previous packed token hashes. All 17 complete first-token score vectors matched byte for byte, including window boundaries, math questions and extraction documents. All 34 individual outcome scores matched. Valid counts held at 16/18 for instruction following, knowledge and math and 16/16 for extraction and tool calling.

[Timings, output hashes and individual task scores](../docs/benchmarks/gpt_oss_20b_m4pro_exact_prefill.json). Worker benchmark and parity receipt `job-e9fe1c13b3eb`. The optimization applies to uniform L12 20B prefill on the M4 Pro.

The published implementation also passed a model-level check on the M4 Pro. A 607-token prompt dispatched the new kernel 104 times and reproduced all 200,019 output scores bit for bit with the optimization switched off and on. Both expert widths and the routing-window regression passed on this checkout (three tests). Worker receipt `job-7bd299ffe7cf`.
