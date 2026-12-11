# M5 packed GPT-OSS 20B decode

Eight parallel requests select four experts each. In the first decode step of eight similar prompts, those 32 selections reached only 4.29 distinct experts per layer on average in packed 20B and 4.04 in native. The packed matrix-vector kernel unpacked each expert’s weights separately for every selection. Native benefited much more from repeated selections. Across all 24 expert layers the original packed update took 43.86 ms against 19.11 ms native. Forcing 32 distinct experts changed those times to 46.82 ms and 82.35 ms, respectively. These are medians of seven warmed replays for each model.

The grouped kernel finds requests that chose the same expert and reuses the unpacked weights across up to four of them. Each request keeps its own activation, accumulator, rounding order and output position. The GPU computes the groups once per layer for both weight matrices. The model enables this only during Metal decode for the uniform L12 20B checkpoint at batch sizes two through eight.

The reported benchmarks used the development checkout with its existing fast prefill implementation. The publication branch backports the packed expert loader and grouped decode onto public main.

## Decode time

Mean seconds over two independent runs per model on a 24 GB M5. Native and packed may generate different tokens. Both packed arms produced identical tokens. The prefill code, weights, decoding settings and prompts were held fixed between the packed arms.

| Generation workload | Native | Packed before | Packed after |
| --- | ---: | ---: | ---: |
| Eight invoices, JSON | 1.141 | 1.604 | 1.146 |
| Eight invoices, free text | 2.004 | 2.996 | 2.167 |
| Eight unrelated prompts, free text | 3.765 | 3.755 | 3.094 |
| Four invoices, JSON | 0.808 | 0.979 | 0.829 |
| Three invoices, JSON | 0.769 | 0.833 | 0.774 |
| Two invoices, JSON | 0.746 | 0.692 | 0.664 |
| One invoice, JSON | 0.471 | 0.404 | 0.404 |

## Identical token histories

Each run also advanced 16 predetermined decoding steps using independent caches. The hash covered the complete vocabulary logits after prefill and after each step. All hashes matched between the packed versions at every tested batch size. This measures the time per step with the same inputs even when native would ordinarily choose a different next token.

| Batch size | Native ms/step | Packed before | Packed after |
| ---: | ---: | ---: | ---: |
| 1 | 23.39 | 20.83 | 20.53 |
| 2 | 26.88 | 25.29 | 23.36 |
| 3 | 30.18 | 30.65 | 27.94 |
| 4 | 33.44 | 36.09 | 29.93 |
| 5 | 37.46 | 41.56 | 33.70 |
| 6 | 40.85 | 47.05 | 36.95 |
| 7 | 44.14 | 52.79 | 40.91 |
| 8 | 47.38 | 59.01 | 44.22 |

## Task outcomes

The standard `medium-2m` suite compared packed before, after, after and before, with each model in its own process. Every individual item score and validity count matched between packed versions. The native timings below are from two runs on the same M5 that bracketed an earlier decode candidate.

| End-to-end suite | Native seconds | Packed before | Packed after |
| --- | ---: | ---: | ---: |
| Instruction following, knowledge and math (18 items) | 64.15 | 62.86 | 58.33 |
| Structured extraction and tool calling (16 items) | 19.44 | 23.79 | 20.22 |

Packed scored 0.7778 on the first suite and 0.9124 on the second. The two reasoning responses that previously reached the output limit still did so. Native scored 0.7222 and 0.8618 on this slice. These scores compare the tested prompts and generation budgets.

## Verification

The four-task, two-output-row prototype spilled 144 bytes to the GPU stack. The final kernel processes one weight row per eight lanes. Adjacent lane groups exchange the completed gate and up values for the fused activation. All four compiled variants passed with zero stack spill. The focused Metal and CPU regression suites passed all 51 tests.

| Evidence | Worker job |
| --- | --- |
| Original routing profile and forced distinct-expert comparison | `job-40cf5207130f` |
| Generation, per-step timings and complete-logit hashes | `job-3f3b32bd7369` |
| Final standard outcome suite | `job-3a21bae6a504` |
| Native outcome reference | `job-c4943e0333fd` |
| Final Metal register audit | `job-2451ac34d545` |
| Final regression tests | `job-b017f6521890` |

The standard packed outcome comparison passed the worker's strict timing checks with zero added swap. The two final generation comparisons (`job-b99b100aa9c9` and the repeat above) reproduced the eight-invoice timing and token parity with zero added swap. The worker detected background activity and withheld timing certification for both. Treat the small difference between native and optimized invoice decode as a tie. The native outcome reference also had background activity.

## Publication branch verification

On the public-main backport, 46 focused runtime and regression tests passed on the M5 (worker job `job-3d9f63a6c8d1`). A separate check loaded the full packed checkpoint in fresh processes with grouping disabled and enabled. Full-vocabulary logits after prefill and four fixed decode steps matched at batch sizes 1, 2, 4, 5 and 8. All eight greedy completions matched (`job-021945492cb0`).

## Applicability to other expert kernels

On the same M5, a synthetic layer with 128 experts, 2,880-wide inputs and intermediate activations, and uniform L12 XORT weights exercised expert IDs up to 127. Eight inputs made 32 expert selections. The test timed the gate, activation and down operations, with 12 timed samples per implementation for each routing pattern.

| Distinct experts among 32 selections | Existing kernel | Grouped kernel | Change in layer time |
| ---: | ---: | ---: | ---: |
| 4 | 1.99 ms | 1.12 ms | 44% less |
| 16 | 1.94 ms | 1.57 ms | 19% less |
| 32 | 2.15 ms | 2.25 ms | 4% more |

All three cases matched the existing kernel bit-for-bit. Worker job `job-d0d3636305e0` passed its strict timing check with zero added swap. This establishes kernel compatibility with a 128-expert layer. Full-model performance and accuracy for GPT-OSS 120B still require real checkpoint routing and generation tests. The runtime enables the change only for 20B.

The shared 3-bit and 4-bit expert kernels used by Qwen4-35B-A3B and Gemma-4 26B-A4B already group batches of up to four selections per expert and reuse that grouping across both weight matrices. Their decode dispatch and thresholds are in `packages/fast-shared/src/fast_shared/moe_qmv_metal.py`.
