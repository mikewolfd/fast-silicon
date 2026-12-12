# Profiling ML workloads

Use this procedure for every ML idea, design review, optimization and validation. Start with a prediction for one request and for several batch sizes, including a batch above eight. End with separate decisions for each tested workload, batch size and memory budget. Identify predictions, measurements and unresolved questions explicitly.

## Define the comparison before running it

1. Freeze the task, ordered examples, source IDs, reference answers, checkpoint, tokenizer, generation limits, context lengths, offered load and warmup. Record chip, software versions, weight format, cache and state precision, backend, routing and fallback behavior. Changing any of these can change the result.
2. **Treat accuracy as a constraint.** Set a floor and tolerable loss for each capability against a named reference. Inspect individual failures, including shared errors, omissions and critical substitutions. Keep raw scores and judgments separate. A gain in one capability cannot offset a failure in another. Use small public sets for screening and adequately powered held-out cases for qualification.
3. Define acceptable service for the workload. Measure time to first token and tail latency for interactive use. Measure correct work per second for offline work. Include queueing, retries and incomplete requests. Keep raw token rates for diagnosis.
4. For the initial offline Qwen4 extraction and tool-use comparison, allow at most **one percentage point** of loss per capability, **zero critical substitutions** and, for memory savings, **10% lower correct work per second** against the matched baseline. Judge each case independently. Set limits for other tasks from their own requirements.

## Always cover single and batched execution

**B** is the number of examples processed together. For serving, distinguish batch width from queued demand, total examples and tokens per prompt.

- Analyze **B=1**, intermediate batches and **B>8** even before writing code. Start with **B=1, 2, 4, 8, 16** where supported. Add the production size, thresholds such as 6 or 9, and 32 or larger when relevant. For other ML workloads use the equivalent unit, such as pages, queries or training examples. Distinguish microbatch size from gradient accumulation.
- At B=1, inspect startup, prompt processing, serial decoding and per-request latency. At larger B, check aggregate throughput, per-request tail latency, memory per sequence, expert reuse, cache precision, padding and incomplete final batches. Compare shared and unrelated prompts when reuse matters. Hold case mix and demand constant for paired trials.
- Record requested, configured, admitted and observed active B, including changes as requests finish. Identify the actual kernel and precision per phase. A request for 16 that runs at four supplies evidence for four only. A padded width of 16 alone cannot prove 16 active requests.
- Validate each feasible regime. A narrow probe can reject an idea early. When a batch is unsafe, unsupported, unmeasured or stopped by a failed prerequisite, record the reason and the largest verified B. Never weaken a guard or project a result from B=1 or B=8 to B>8.

## Apply five memory buckets to each configuration

Use the largest observed whole-job peak in **bytes**, including loading, warmup, prompt processing, generation and release. Include weights, mapped memory, caches, recurrent state, temporary buffers and co-resident application data. Avoid double counting overlapping measurements. Separate estimates from observed peaks.

| Bucket in decimal GB | 80% budget in GB | 78% budget in GB |
|---:|---:|---:|
| 8 | 6.40 | 6.24 |
| 16 | 12.80 | 12.48 |
| 24 | 19.20 | 18.72 |
| 36 | 28.80 | 28.08 |
| 48 | 38.40 | 37.44 |

Compare integer bytes with `bucket_GB × 1,000,000,000 × percent // 100`. Use the chosen policy consistently, normally 80%. Apply tighter host, job, wired-memory and live headroom limits separately. Keep binary GiB distinct. A peak exactly at the cap fits. Record the smallest fit and every larger fitting bucket for the same configuration. A measurement can inform all five buckets on one host. Chip-specific throughput and changes in execution under pressure need separate evidence.

## Make two independent decisions

Run matched, repeated comparisons in alternating order. Check every repeat for correctness, peak, service and evidence integrity. Preserve failures. Missing measurements, unmatched cases, timeouts, paging or swap growth prevent qualification. Report uncertainty and retain ties when the difference is within measurement noise.

- **Speed** chooses the fastest qualified configuration within the memory cap. Use lower peak memory to break a demonstrated speed tie.
- **Memory** chooses the lowest measured peak among qualified configurations meeting the service floor. Use speed to break a demonstrated memory tie.

For each workload and batch, report capability scores and changes, critical cases, service metrics, peak bytes, fitting buckets and the two decisions with reasons. State when no candidate qualifies. Never pool across loads to hide a regression or change serving defaults on a screening result.
