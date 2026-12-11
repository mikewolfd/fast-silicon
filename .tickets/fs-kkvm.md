---
id: fs-kkvm
status: open
deps: []
links: [fs-4bh2]
created: 2026-12-11T20:54:52Z
type: task
priority: 2
tags: [fast-gpt-oss, fast-shared, moe, metal, xort]
---
# Validate grouped XORT decode on the full packed GPT-OSS 120B checkpoint

Follow up on fs-4bh2 using real routing decisions from the full 128-expert uniform L12 XORT checkpoint. The open question is whether enough concurrent requests select the same experts to repay grouping overhead.

On a synthetic 128-expert layer, 32 selections hitting 4 distinct experts reduced layer time from 1.99 to 1.12 ms. At 16 distinct experts it fell from 1.94 to 1.57 ms. At 32 distinct experts it rose from 2.15 to 2.25 ms. All outputs matched bit-for-bit (`job-d0d3636305e0`). The production dispatch currently selects 20B only.

[20B results and synthetic 128-expert evidence](../scratch/a3_120b_gate1/m5_20b_decode_results.md).

## Acceptance Criteria

- Compare the existing and grouped decode paths on the same full packed 120B checkpoint and a machine that fits it. Use isolated model processes, identical prefill and sampling, and strict paired worker benchmarks.
- Measure distinct expert selections per layer on similar and unrelated prompts across batch sizes 2–8. Include batch size 1 as a control. Record per-step latency on fixed histories, end-to-end time, peak memory and swap delta.
- Compare complete logits on fixed histories, greedy token IDs, and individual scores and validity counts on the standard outcome suite. Check the deployed kernel variants for zero register spill and the runs for zero added swap.
- Record worker receipts and identify which batch sizes or workloads benefit or regress. Recommend whether to enable the path for 120B based on those results.
