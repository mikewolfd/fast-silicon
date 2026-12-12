# Workload controls

`controls.json` contains constructed answers for the 15 workload scenarios. The paired results test whether each scorer accepts the intended answer and rejects a specific error. They do not qualify a model. Generated code remains `UNVERIFIED` without an isolated behavior runner. Tool calls are parsed as data.

## Freeze the comparison before dispatch

`manifest.json` illustrates a one-repeat comparison using two page IDs from [the pinned OCR slice](../../../configs/ocr_hard_slice_v2.json). Its `Test` chip belongs to the CPU fixture. For a real comparison, declare the actual chip, route, model, cases, option pair and schedule first. Each case has one baseline and one candidate per cycle and repeat. Record excluded routes separately in `ineligible` with reasons.

Pass the same `--expected-manifest FILE`, `--workload-scenario NAME`, `--workload-subtask NAME` and `--option-pair ID` to the standard `benchmark_outcomes.py run` command under the benchmark worker. The last three labels identify the trial. They do not select engine settings.

- For separate runs use `--arm baseline` or `--arm candidate` with `--json-out FILE`. Run `benchmark_outcomes.py compare BASE.json CAND.json --expected-manifest FILE` to check both saved reports.
- For a paired run supply `--abba-compare base:FLAGS cand:FLAGS`. Each four-leg cycle schedules baseline 1, candidate 1, candidate 2 and baseline 2. The default two rounds per arm make one cycle. The run reports the comparison and preserves the children.
- The worker supplies case IDs in `diagnostics.item_ids` or a single `case` field. Native workers default to interface `_worker` and the benchmark name as route. The model comes from the worker or its checkpoint, name, family, backend or package. For OCR, inspect `diagnostics.per_item_backend` for the route each page actually took.

A missing observation, duplicate, skip, wrong ID or failed child blocks scoring. Legacy reports can be checked for matching rows across arms. They cannot establish whether the same case was omitted from both arms without a previously frozen list.

Fixed templates, ledger joins and arithmetic also require their deterministic controls at qualification. The [baseline implementations](../../../scripts/bench_lib/workloads.py) use only the source inputs.
