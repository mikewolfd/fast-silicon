# Why the Qwen4 screen stopped

**Keep both speed and memory decisions open across all five buckets.** Two independent problems remain. The native models can propose actions with incorrect arguments. Loading the model alone coincided with page-outs on both machines. The [ten diagnostic records](diagnosis.json) preserve observed batch widths, scores, output hashes and pressure changes. These checks were untimed. They authorize no deployment.

## Action selection and argument fidelity

In the [original comparison](README.md), each configuration got all seven required calls right and the sole abstention wrong. For that question the grammar allowed 369 continuations after the tool list key and colon, including both an empty list and a nonempty list. There was no forced continuation. The scorer accepted an empty list and rejected each proposed simulation. The mask permits both choices. The saved responses do not reveal the decoder's original logits.

I held the checkpoint, functions and grammar fixed within each run. I compared the original system instruction with one requiring a requested operation and supplied arguments. Each model saw the original question, a valid simulation request, a question containing all required numbers and an incomplete simulation request. The second screen used 22 public cases from the standard suite outside the initial slice. It reversed the instruction order. Each pair shared an engine. Neither set was blind or repeated. No tool ran.

| Native model and active batch | Original on four cases | Revised on four cases | Original on 22 other cases | Revised on 22 other cases |
|---|---:|---:|---:|---:|
| M4 Pro oQ4e B=1 | 2/4 | 4/4 | Untested | Untested |
| M4 Pro oQ4e B=4 | 1/4 | 4/4 | 15/22 | 16/22 |
| M5 oQ3e B=1 | 1/4 | 4/4 | 15/22 | 15/22 |

Requested, configured, admitted and active widths agreed. Every answer stopped normally. The original M4 Pro answer to the first question changed from correct at B=1 to incorrect at B=4. A single observation cannot isolate the cause. Checkpoint and host differ across machines. The prompt experiment did not retest E8 or L5.

**Retain the original instruction for comparisons.** Changing it helped on the narrow test. On M5 it improved abstentions from 2/5 to 3/5 while required calls fell from 13/17 to 12/17. On M4 Pro, abstentions stayed at 3/5 and required calls moved from 12/17 to 13/17. The gain came from a language argument.

### Review of individual errors

- **Critical amount substitution** on `live_multiple_631-160-11`. Both instructions on both hosts proposed 45 for a USD 45 payment request. The prompt explicitly specifies cents for this function, so the correct argument is 4500. A separate payment function uses dollars. Verify units against the selected function before any action. The format grammar alone cannot verify the requested value.
- **Missing scope** on `live_multiple_147-58-1`. The replies omitted the supplied network identifier. A matching time interval cannot establish the right sensor set.
- **Changed decisions** on M5. The revised instruction correctly declined a lawsuit search for traffic laws on `irrelevance_99`. It skipped the expected purchase on `live_multiple_415-141-4`. The question says both midnight and 23:00. Clarification could be appropriate for a real purchase. The benchmark expects 23:00.
- **Labels to review** on `irrelevance_121` and `irrelevance_182`. The available disease and player statistics lookups appear to match the questions. The dataset assigns both to the no-call split. Preserve these failures. Adjudicate independently before freezing a new evaluation.
- **Representation questions** on `parallel_multiple_69`, `multiple_33` and `multiple_149`. The depreciation argument says percentage while the reference uses a fraction. The integral expression and language code differ from the accepted strings. Confirm the receiving tool's syntax before changing any grading rule. All scores above retain the original references.

## Pressure during startup

Of 13 earlier instrumented M5 E8 and L5 starts, 12 recorded page-outs. All 2,098 appeared during construction. The earlier M4 Pro native checks recorded 581 of 662 during construction. The original task screens only have endpoint counters. The new probes separate idle, construction, synchronization, inference and close.

| Host and probe | MLX active after load, bytes | Combined peak, bytes | Page-outs at load | Additional page-outs |
|---|---:|---:|---:|---:|
| M4 Pro idle, 8 seconds | — | — | — | 0 |
| M4 Pro load | 21,014,692,480 | 21,659,688,568 | 117 | 0 |
| M4 Pro load with 50% offload | 11,955,208,832 | 14,036,913,512 | 8,296 | 0 |
| M4 Pro four cases B=1 | 21,014,692,480 | 22,390,857,696 | 392 | 329 |
| M4 Pro four cases B=4 | 21,014,692,480 | 23,188,119,688 | 259 | 257 |
| M4 Pro 22 cases B=4 | 21,014,692,480 | 23,868,596,312 | 91 | 350 |
| M5 idle, 8 seconds | — | — | — | 0 |
| M5 load | 16,680,262,272 | 17,213,856,416 | 107 | 0 |
| M5 four cases B=1 | 16,680,262,272 | 17,865,546,808 | 109 | 0 |
| M5 22 cases B=1 | 16,680,262,272 | 18,180,922,664 | 125 | 0 |

Swap usage and swap-out counters stayed flat across each run. Page-outs are host-wide. These samples locate the activity in time and cannot identify the process responsible. The offload probe used mapped weights across 40 layers and stopped before any expert calls. Its reduced active allocation left the pressure problem unresolved. Do not infer that offloading caused the increase or that 14.04 GB will serve requests.

At both 78% and 80%, the M5 task peaks fall within 24, 36 and 48 decimal GB budgets. The M4 Pro task peaks fall within 36 and 48 GB. None of those task readings fits 8 or 16 GB. Every loaded probe failed the pressure check. No measured speed or memory winner follows from these readings.

## What to test next

1. Isolate the load phase on a quiet host with synchronized process and system memory samples around checkpoint reads, weight materialization and mapping. Keep the same pressure rules. A clean load must also pass an inference check.
2. Separate action intent from exact argument validation. Include two functions with different units, incomplete requests, conflicting times and legitimate information lookups. Freeze case judgments before testing a new instruction. Recheck the native control and both overlays on identical inputs. Require zero critical substitutions.
3. Resume paired runs only after those checks pass. Keep each capability within one percentage point. For memory require at least 90% of baseline correct work per second. Evaluate B=1 and intermediate widths independently. Qwen4 currently caps the M5 at four slots, or six with compact resident weights, and the M4 Pro at eight. B>8 needs engine support. Earlier smaller-model B=16 results remain specific to those models.

## Reproduction

Use [the diagnostic script](../../../scripts/qwen4_diagnose.py) through the GPU worker with a local native checkpoint, scheduler headroom and a fresh private output path. The script writes raw generated text locally. Run one probe at a time and inspect pressure before proceeding.

```sh
.venv/bin/fast-worker run --profile gpu --mem-gb 24 --mem-limit-gb 32 --min-free-mem-gb 26 --require chip='M4 Pro' -- .venv/bin/python -B scripts/qwen4_diagnose.py "$MODEL_DIR" --probe idle --out artifacts/m4-idle.json
```

Use `--probe load` for construction alone, with optional `--offload 0.5`. Use `--probe intent --batch 1` or `--batch 4` for the controlled questions. Add `--fresh` for the disjoint public cases. The original prompt probes predate the rendered-token digest. Their hashes cover the instruction, prompts and schemas. Current qualification also matches token IDs, schema order, generation limit, temperature, thinking and whitespace settings. Older reports remain blocked on replay.
