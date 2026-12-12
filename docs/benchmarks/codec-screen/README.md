# Qwen4 codec qualification

**No Qwen4 configuration cleared the tool-use requirement.** Each proposed an unrequested action. E8 is the stronger candidate for further extraction tests. L5 used less memory, but its extraction score fell 1.39 percentage points below E8 in this small sample. No configuration has enough evidence for selection.

The [follow-up investigation](diagnosis.md) found a wrong payment amount under both instructions and isolated page-outs to model construction even without generation. The revised instruction remains experimental.

The [startup investigation](startup.md) localized paging to weight loading and stopped before inference. The [action investigation](actions.md) reproduced all 160 public scores and identified three altered answers that received full credit. Strict qualification now checks the arguments independently. All ten Qwen4 decisions remain open.

## First comparison on 12 December 2026

The [case review and replay results](task-screen.json) cover eight public extraction cases and eight tool cases per configuration on an M5. Each used the same ordered inputs, one request at a time, BF16 attention and indexer caches, FP32 routing and recurrent state, grammar guidance and no multi-token prediction. E8 and L5 used the same Q4 source with all 40 expert layers replaced. The native control used oQ3e-mtp revision `ef6dc3d4873ef511aa6303ee7975250b15664bff`. Differences from native include the checkpoint.

| Configuration | Extraction field F1 | Correct tool decisions | Peak bytes | Host page-outs |
|---|---:|---:|---:|---:|
| E8-3b | 100.00% | 7/8 | 17,514,902,056 | 267 |
| L5-R4 | 98.61% | 7/8 | 16,557,846,408 | 247 |
| Native oQ3e | 99.86% | 7/8 | 18,189,262,072 | 274 |

All three runs stopped after the first of four scheduled measurements. Swap use stayed flat while page-outs rose. These counters cover the entire host and cannot identify which process caused the activity. The 957,055,648-byte difference between the L5 and E8 readings is a lead for further testing. Partial runs cannot establish savings, timing, headroom or compliance with the 10% throughput allowance. Both standard runners reproduced all three refusals when each report was replayed against itself. The records retain independent answers as hashes and preserve the original flags separately from review.

### Individual judgments

* **All three failed tool abstention on `irrelevance_43`.** The user asked how evolutionary algorithms work in game AI. E8 proposed a simulation with three invented parameters. L5 and native each proposed one with four. Each would take an unrequested action. I count each as critical, even though all three made the mistake. No tool ran.
* **L5 on `ext-06563`** used a generic meal delivery subscription description for the plan name. The source contains that phrase, but the reference has no named plan. I count a field error. It did not change the amount, dates or customer. A workflow using this field to pick a paid plan would warrant stricter treatment.
* **Native on `ext-06634`** included “Farmhouse” from the subject line in the address. The locality and property remained the same. I judge this a wording difference. The field penalty stays in the reported score.

The last two judgments describe this task. Neither overrides the automatic exclusion or changes the scoring rules. E8 had no extraction error here. Eight examples cannot verify a one-point tolerance. I replayed the tool schema through the local Qwen4 tokenizer and the compiled `llguidance` grammar. It accepted all five tokens of `{"tool_calls":[]}` and the scorer awarded full credit. It also accepted the three actual calls, which all scored zero. The schema permits abstention. This isolated check cannot tell us why generation chose the calls. Test prompt wording and generation behavior before spending time on larger batches. Test any correction on fresh cases that include both required calls and required abstentions.

### Decisions across budgets

| Decimal memory bucket | Speed | Memory |
|---|---|---|
| 8 GB | No qualifying Qwen4 run. Test small native models separately. | All three peaks exceed the cap. Test small L5 overlays separately. |
| 16 GB | No qualifying Qwen4 run. Small models have room for more concurrency in some workloads. | Even the lowest peak exceeds 12.8 GB. Mixed experts remain speculative. |
| 24 GB | No eligible pair. The older E8 six-slot result prioritizes a retest at 80%. | L5 had the lowest single reading. E8 at four slots is the historical alternative. |
| 36 GB | No eligible pair. Resolve the six vs eight slot timing difference if quality passes. | No verified savings at the required service level. |
| 48 GB | No eligible pair. The same M5 observations apply only to M5 execution. | No verified savings at the required service level. |

All three single-slot readings fall inside 24, 36 and 48 GB at both 78% and 80%. These memberships describe the observed numbers only. A larger budget cannot repair failed quality or incomplete measurements.

## E8 vs L5 on identical weights

The [M5 sample](m5_expert_sample.json) covers the gate, up and down matrices in layers 0, 19 and 39 of Qwen4-35B-A3B. It takes 32 evenly spaced rows from experts 0, 37, 127 and 255 in each matrix. The source is the local oQ4e-mtp snapshot at revision `1818a053e7a73515b84be7661dd628c4db7e375f`. Both encoders received the same 1,769,472 dequantized weights. The source hashes match for all nine pairs.

| Expert packing | Bytes for sample | Bits per weight | Sum of squared errors / sum of squared source weights |
|---|---:|---:|---:|
| E8-3b | 718,848 | 3.25 | 0.02796 |
| L5-R4, dual grid | 663,552 | 3.00 | 0.03449 |

L5 used 7.69% fewer bytes. E8 reconstructed the Q4 source more closely in all nine pairs. The error ratio measures weight distortion. It cannot predict task accuracy or reveal errors already present in the source. No swap growth, page-outs or swap-outs were recorded. This probe does not time inference.

### Building the full expert packs

The original one-layer test peaked at 2,559,049,764 bytes in MLX. Streaming the same layer in groups of 32 experts peaked at 838,860,880 bytes, a 67.2% reduction in **packing** memory for this layer. [Both pilot receipts](packing.json) report identical file hashes for E8 and L5 across the two builds. Neither pilot recorded paging or swap growth. This measurement excludes the rest of the process and gives no inference speed estimate.

The builder checkpoints each completed layer after checking both files and pressure counters. A restart rehashes every completed pair. It regenerates the interrupted layer. Earlier attempts stopped for page-outs, including during checksum verification. The final builder reads source and checksum data without populating the filesystem cache where supported.

The [completed packs](packs.json) contain 80 expert files across 40 layers. The final receipt covers a resumed build with prior layers checked by hash. Its memory measurement covers the last pass. The [device checks](device-checks.json) confirm grouped NAX prompt processing and direct Metal decoding across all 40 layers for both formats. Four-pass checks produced consistent tokens per configuration with tracing off, on, on and off. Most cold loads recorded page-outs. Experiments with a cached hash, staged reads and 150 or 300 ms pacing did not reliably resolve this. Only one paced L5 probe was clean. The task tests used the regular loader.

## Batch sizes on the M5

The [archived E8 run](m5_wave10e_6ebs_unclamped_b4_b6_b8.json) used 24 extraction and 24 tool cases. All three batches reported 96.4821% extraction F1 and 91.6667% tool accuracy.

| Slots | Elapsed seconds | Correct work/s | Physical peak in decimal GB | Smallest possible bucket at 80% | At 78% |
|---:|---:|---:|---:|---:|---:|
| 4 | 100.525 | 0.4492 | 18.4292 | 24 | 24 |
| 6 | 93.196 | 0.4845 | 19.0212 | 24 | 36 |
| 8 | 92.358 | 0.4889 | 19.7435 | 36 | 36 |

At 24 GB and 80%, six slots lead on speed. Four slots save 592 MB with a 7.3% throughput loss against six. At 78%, only four remain a candidate. At 36 or 48 GB, eight had the highest observed throughput, but the 0.838 second difference from six needs repetitions. Four fit the 10% service tolerance even against eight. Every physical peak rules out 8 and 16 GB for this workload. A rounded physical peak alone cannot establish fit. These are predictions within one M5 run, with no cross-chip claim.

The archive lacks paired repetitions, measured whole-job peaks, critical substitution IDs and verified dispatch for every layer. The separate 50-case test had a different batch tail and missed its 100-second target. Keep its results separate.

## Smaller models and the 8 and 16 GB buckets

The archived development runs report the following combined peaks in decimal GB for a 512-token input and 32 generated tokens per request. Each row shows what changed when the same benchmark increased concurrency. The last column applies both the 78% and 80% budgets. They agree for these measurements.

| Archived run | One request | Larger batch | Larger batch peak | Smallest potential bucket for each |
|---|---:|---:|---:|---|
| [Gemma4 on M4 Pro](../baselines/m4pro_48gb/dev_loop_fast_gemma4.json) | 4.3708 | 64 | 8.8676 | 8 → 16 |
| [Qwen3 on M4 Pro](../baselines/m4pro_48gb/dev_loop_fast_qwen3.json) | 4.6718 | 64 | 19.3293 | 8 → 36 |
| [Gemma4 on M5](../baselines/m5_24gb/dev_loop_fast_gemma4.json) | 4.2093 | 32 | 5.3902 | 8 → 8 |
| [Qwen3 on M5](../baselines/m5_24gb/dev_loop_fast_qwen3.json) | 4.5950 | 32 | 7.5975 | 8 → 16 |

The 48 GB host produced measurements relevant to all five budgets. The M5 runs lack a baseline. These older measurements use rounded process peaks and lack paired task qualification. They identify feasible tests. They cannot certify headroom or rank the models against one another.

### Matched batch checks

These results describe the original runtime. This publication uses the existing Qwen4 memory limits and the package checkpoint reader on remote main. During execution capture the governor can reduce admitted width without setting a new process-wide cache limit. Gemma4 on this base lacks a governor. A null governor reading means admission was unobserved. Verify active width independently before using any new measurement.

The [batch checks](batches.json) used the same 16 number-copy prompts at every width. Each native or layer-zero L5 run used a fresh process. The memory governor admitted each requested width and we observed the same width in single-token linear operations. We did not count active requests at every step. All 20 runs produced 16 correct answers, with identical token sequences within each model. No stage showed new page-outs, swap-outs or swap growth.

| Requested B | Qwen3.5-4B native | Qwen3.5-4B L5 | Gemma4 native | Gemma4 L5 |
|---:|---:|---:|---:|---:|
| 1 | 3.099 | 2.906 | 4.001 | 3.927 |
| 2 | 3.323 | 3.052 | 3.970 | 3.959 |
| 4 | 3.785 | 3.380 | 4.046 | 3.949 |
| 8 | 4.401 | 3.508 | 4.045 | 4.004 |
| 16 | 5.072 | 3.934 | 4.175 | 4.265 |

Values are combined peak readings in decimal GB. Qwen3.5 ran on M4 Pro and Gemma4 E2B on M5. For Gemma4 the lower reading switched from L5 at B=8 to native at B=16. For Qwen3.5 the gap grew to 1.138 GB at B=16. One layer alone cannot account for that much weight storage. Investigate temporary allocations and run-to-run variation before attributing savings to the codec. Every reading falls below the 8 GB bucket at both policies. The probe measures dispatch and short-answer agreement. It cannot establish throughput, production headroom, full-model quality or a winner.

Reproduce with `scripts/dense_codec_canary.py qwen3 "$MODEL_DIR" --batch-sweep --out artifacts/qwen3-batches.json` or substitute `gemma4` and its own output file. Run under the GPU worker. The 48-case Qwen4 standard slice has enough inputs for B=16. The rolling engine supports at most eight slots on these hosts. Qualification now rejects impossible widths before loading, including B=16 on the standard slice. The diagnostic B=4 run does not qualify a batch for deployment.

### Single-prompt device checks

On the M4 Pro, Qwen3.5-4B with the cached MLX 4-bit checkpoint produced the same answer and token sequence with native weights and a layer-zero L5-R4 overlay. We observed 512 native quantized linear calls in the control. With the overlay we observed 496 native and 16 L5 calls. Peak combined readings were 3,028,536,008 and 2,877,082,048 bytes. All three stages had unchanged swap usage and paging counters. This is one short prompt and a partial overlay. The difference cannot establish full-model savings or accuracy.

Gemma4 on M4 Pro also produced matching tokens on one prompt. The native run made 850 quantized calls. The overlay made 834 native and 16 L5 calls. Their peaks were 4,028,583,152 and 4,002,745,560 bytes. Two earlier attempts stopped for page-outs. The completed run had stable pressure counters. The [device checks](device-checks.json) retain all attempts.

On the M5, two native oQ3e Qwen4 checks each recorded 256 page-outs. A fresh four-pass control recorded none, with unchanged swap usage and a 17,303,034,744-byte peak. All four outputs matched with tracing off, on, on and off. We observed Metal QMV for prompt processing and MLX gather QMM for decoding. The earlier failures remain in the record. A task workload can have a different peak.

### M4 Pro Qwen4 checks

Two completed one-slot native oQ4e checks produced identical token hashes across all four passes and traced all 40 layers. The first recorded 444 page-outs during loading and warmup. The retry recorded 176 during loading and 42 during generation. Swap usage stayed flat within each check. An intervening launch stopped at argument parsing. The corrected command now has CPU coverage. The two peak readings, 21,653,266,112 and 21,660,196,616 bytes, exceed the 24 GB budget under either policy. The readings fall within the 36 and 48 GB budgets, but paging invalidates both runs.

I withheld the longer hardware comparison. The older tuned report recorded a 600-second timeout in the fast package without a suite identifier. The stock comparison recorded a separate 1,800-second timeout in the public package. Both reported failed parity and speed checks. Neither supplied the individual paired trials needed to verify the current hardware criteria. The new runners preserve the planned suite identity on timeout.

## Decision rules

Freeze a policy before inspecting results. Apply the user's Qwen4 ceilings separately to extraction and tool use. Each capability may lose at most **one percentage point**. A single critical substitution disqualifies the affected arm. The screening scorer conservatively flags a supplied wrong or invented non-null field value, a wrong tool or arguments, and a call when abstention was required. It compares arrays by position. Missing, malformed and truncated answers lose task credit. Inspect flagged case IDs and specify any narrower domain rules before final evaluation.

For memory, allow at most 10% loss in correct work per second against the matched baseline. Check every repeat. The limits can tighten for a workload. A ranking never approves deployment. The evaluator groups related source IDs, keeps the worst repeat per source and evaluates a one-sided bound with the error probability divided among the capabilities. Small public samples are screens. Gains in one capability cannot pay for losses in another.

Each configuration receives a fit decision for every decimal bucket. The worker's actual byte capacity, guard, wired limit, paging counters and tighter job cap are independent checks. A changed batch, pack, operating system or cache needs fresh evidence. Supply the shadow lookup with a digest of a freshly verified manifest, including the current packs and reference answers. It can refuse admission under pressure without rewriting historical fit.

## Reproduction

Use the repository worker from the root. The sample uses the cached Q4 revision and runs in an isolated child. The freeze command creates a new file and prints the paired invocation. Run that invocation through the benchmark queue on the same host, with appropriate headroom.

```sh
.venv/bin/fast-worker run --profile gpu --mem-gb 3 -- .venv/bin/python scripts/qwen4_expert_screen.py
.venv/bin/fast-worker run --profile cpu --pausable -- .venv/bin/python scripts/freeze_qwen4_screen.py "$MODEL_DIR" artifacts/native.json
.venv/bin/fast-worker run --profile bench --quiesce strict --cpu-cores 2 -- .venv/bin/python scripts/qwen4_trace_canary.py "$MODEL_DIR" --out artifacts/canary.json
```

Use `--build "$FRESH_DIR" --layers 1` with the expert screen for a single-layer packing test. The 40-layer version writes roughly 25.2 decimal GB including both sets of expert tensors. Supply its completed directory to the freeze command with `--packs "$PACKS" --baseline e8 --candidate l5`. For an interrupted build, add `--resume` to the original build command. The freeze step verifies the saved layer digests. Keep model, tokenizer, backend, source revision and tool versions with the report. The native snapshot identifier uses resolved paths, sizes and local file metadata plus a configuration digest. It does not certify every original weight byte.

Both standard runners support `--qualify --qualification-manifest PATH`. An evidence-only pass establishes runner integrity. A policy-bearing comparison checks the recorded execution and returns two decisions per bucket, with separate reasons. Exit codes are nonzero for failed, blocked and unresolved comparisons, including public screens. Replay with `scripts/benchmark_outcomes.py compare A B` or `scripts/benchmark_hardest.py --compare-only A B` and the same qualification flags. Each input must stand on its own. Preserve the original manifest and raw report for replay.

Use one comparison mode per report. Codec reports require the original `--qualification-manifest` and `--qualify` during replay. For workload reports use `benchmark_outcomes.py compare`, which checks the embedded workload plan against any supplied `--expected-manifest`. Include every worker setting, including codec directories, in the labeled arms of a paired workload run. Mixed manifests stop the comparison.

`shadow_codec_choice` previews a verified decision. It never reloads an engine or changes serving defaults. The arrival probe measures client wait, first emitted text, completion and retries. Server queue time is unknown when the dispatcher supplies no timestamp. Interactive ranking requires separate service limits and measured arrivals.
