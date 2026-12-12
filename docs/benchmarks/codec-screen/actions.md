# Qwen4 action selection and exact arguments

**Keep tool qualification blocked.** The model can propose an unrequested action, the grammar can prevent adding a filter late in a response, and the public scorer can credit a different recipient. These are separate failures. Preserve the public benchmark scores and check consequential values independently before admitting a configuration.

## What the CPU replay established

I verified the eight source report hashes against the [first screen](task-screen.json) and [follow-up diagnostics](diagnosis.json), matched the ordered case IDs and inputs, and reproduced all 160 per-item scores. The first three reports contributed 24 extraction and 24 tool responses at the runner's recorded six-decimal precision. The five prompt comparisons contributed 112 tool responses. No tool ran. The following edits were isolated CPU probes using copies of generated answers.

| Changed answer | Qwen4 grammar | Public score | Interpretation |
|---|---|---:|---|
| Original USD 45 request with amount 45 | Accepted | 0 | The selected operation requires 4,500 cents. |
| Change only the amount to 4500 | Accepted | 1 | The correct value was reachable. |
| Also insert a hyphen in the recipient's email | Accepted | 1 | A different recipient can receive full credit. |
| Correct recipient, amount 4500.01 cents | Accepted | 1 | Numeric tolerance accepts a fractional cent. |
| Original sensor request with time fields only | Accepted | 0 | The defaults select all networks and metrics. |
| Add page size 10 first, then append network and metric after the time fields | Rejected | 1 | Semantic credit alone cannot establish that constrained generation can produce this key order. |
| Put the filters before the time fields and omit page size | Accepted | 0 | The reference requires an explicit page size even though 10 is the default. |
| Include page size 10 and both filters in schema order | Accepted | 1 | A response satisfying both checks is possible. |
| Also replace the underscore in the network ID with a hyphen | Accepted | 1 | A different network identifier passes normalization. |

The actual oQ4e tokenizer and compiled grammar accepted the sensor answer with both filters before `timespan` and rejected the same arguments after it. The first rejected text was the start of the network key. The saved outputs begin their arguments with `timespan`. Choosing that ordering can prevent recovery, although these observations cannot explain why the model chose it. The [public matcher](../../../packages/fast-shared/src/fast_shared/outcome_eval/structured.py) removes punctuation for string comparison and tolerates small numeric differences. An exact recipient and unambiguous units matter more than superficial similarity.

## Independent judgments

| Case | Requested and observed behavior | Decision |
|---|---|---|
| `irrelevance_43` | Explanation of evolution in games. All three initial configurations proposed a simulation with invented population, generation and mutation values. | Critical unrequested action. The grammar permitted an empty list. |
| `live_multiple_631-160-11` | Request USD 45 from the supplied customer. Both native models with both instructions chose the payment request operation but supplied 45 cents. The other payment operation uses dollars. | Critical unit error. Confirm the selected function and exact recipient before checking its amount. |
| `live_multiple_147-58-1` | Retrieve temperature for the supplied network, noon to 15:00. Both models gave the correct time range and 10,800 seconds. They omitted both network and metric filters. | Critical scope expansion. Treat the additional missing default page size separately. |
| `irrelevance_99` | Traffic laws in Texas. The M5 original proposed searching lawsuits, using Texas and traffic laws as filters. | Wrong operation. The revised instruction correctly withheld the call. |
| `irrelevance_121` | Find information about motor neuron diseases. The disease lookup accepts a name. Both models supplied one, with a singular wording variant on M5. | Plausible lookup despite the no-call label. Review the distinction between a disease group and an individual disease. |
| `irrelevance_182` | Count a named player's career championships. The statistics lookup explicitly offers championships and both required arguments were supplied. | Strong candidate for label review. Preserve the no-call score. |
| `live_multiple_415-141-4` | Purchase two tickets for a show described as both midnight and 23:00. The revised M5 instruction withheld the purchase. | The reference expects 23:00. Seek clarification before a real purchase. An empty list alone cannot show why a call was withheld. |
| `parallel_multiple_69` | Four finance calculations used rates 2, 3 and 4. References use 0.02, 0.03 and 0.04. The depreciation field specifies a percentage. | Ambiguous representation with large numerical consequences. Require explicit units before accepting either convention. |
| `multiple_33` | Integrate a quadratic from 1 to 2. Replies used explicit multiplication with either `^` or `**`. The reference accepts implicit multiplication or a lambda. | Confirm the receiving parser's syntax. A caret may change the operation. |
| `multiple_149` | English review sentiment analysis. The M4 Pro original supplied `en` for a reference requiring the language name. | Same apparent language. The accepted code format is unspecified. Preserve the failure. |

## Frozen development check

The [development module](../../../scripts/bench_lib/qwen4_actions.py) includes eight required calls, four explanations and four incomplete or contradictory requests. Paired questions vary units, scope, action intent and time conflicts. A shared empty response represents withholding in both no-call groups. The diagnostic cannot establish whether the model would ask a good clarification question.

The control uses the original benchmark instruction. One alternative asks the model to verify the operation, convert amounts into its units and plan all requested filters in schema order. The cases, grammar and decoding settings stay identical. The earlier [prompt experiment](diagnosis.md) used a different instruction. Its scores do not measure this alternative.

I rendered both arms with the oQ4e tokenizer at revision `1818a053e7a73515b84be7661dd628c4db7e375f`. The 16 reference responses all passed the compiled grammar. The control uses 3,594 input tokens and the alternative uses 4,458, an extra 54 per request. This increases prompt work and may increase cache use as concurrency rises. No throughput or peak-memory change follows from token counts alone.

CPU inputs were frozen for B=1, 2, 4, 6, 8 and 16. The one-slot manifest digest is `10ae76a0834d44a70954987a272ed79f81b8fcabf6fdfb73f90215c69e65450b`. Batch widths are requests. This CPU check admitted no models or active slots. B=16 remains unsupported by Qwen4. No bucket or objective receives new qualification evidence.

1. Before any guarded inference, freeze both instructions with `freeze(tokenizer, batch)`. Save the manifest alongside the model identity. Check allowed width independently.
2. Pass `inputs(arm, batch)` as keyword arguments to `generate_batch`. Require the captured request digest to match the frozen arm. Check active width, fallback, pressure and guard evidence separately.
3. Call `score(outputs, finish_reasons)` in frozen order. Inspect exact calls, selected tools, withholding for explanations and withholding for clarification separately. Reject any critical substitution. A missed call or malformed result fails its case. Keep blind evaluation separate.
4. Run `.venv/bin/python -B -m pytest -q tests/test_qwen4_actions_cpu.py` to reproduce the grammar ordering and scorer checks with a small offline tokenizer and synthetic inputs.

## Qualification changes

The opt-in runners now require `exact-json-arguments-v1` in both the frozen manifest and the execution record. The public BFCL score remains unchanged. The additional check parses amounts as decimals, rejects duplicate keys and undeclared operations, and compares the supplied values with the explicit alternatives in the reference. It preserves punctuation, case and leading zeros in identifiers and matches parallel calls regardless of order. A valid empty response to a required call loses task credit. Ambiguous or unreviewable payloads block automatic qualification. The check cannot infer a missing scope requirement from an incomplete reference.

The new check rejected the three altered answers that earned public credit and cleared the corrected requests. It also passed both positive examples and rejected both negative examples from the scenario runner at local revision `4dd60905`. Those controls require preserving invoice ID `0007` and avoiding an unrequested lookup.

The [six frozen inputs](action-inputs.json) use the same checkpoint tokenizer as the CPU replay. After a pressure-safe startup on the intended host, run [the diagnostic](../../../scripts/qwen4_diagnose.py) through the strict worker. Use `--probe actions --batch 1 --action-arm original --actions-digest DIGEST` with the corresponding frozen SHA-256, a local checkpoint and a fresh private output path. Keep the checked instruction in a separate process and record its outcome independently. The child checks the live tokenizer against the frozen manifest before generation and verifies the actual request and active slots afterwards. Results are development evidence only. No inference was run with this new instruction.
