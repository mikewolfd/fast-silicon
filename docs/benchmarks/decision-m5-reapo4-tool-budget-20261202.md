# REAPO-4: Forced Final Structured Tool-Call Ceiling Validation (Apple M5)

**Ticket:** `REAPO-4` (`fs-cl4o`, parent `fs-c9ru`)
**Date:** `2026-12-02`
**Verdict:** **KILL** (do not merge runtime guard or test/bench harness; archive reproducible receipt only)
**Hardware:** Apple M5 (24 GB, Apple10 NAX, `Mac17,2`, macOS `27.2.1`, Python `3.13.18`, MLX `0.32.5`)
**Model:** `mlx-community/Qwen3.5-4B-OptiQ-4bit` (`4b-optiq`, snapshot `4d4b423e71999777417dd587f429c9ad06e15dc0`, `local_files_only=True`, `enable_thinking=False`, `temperature=0.0`, `max_tokens=384`)
**Raw Receipt:** [reapo4-tool-budget-m5-20261202.json](reapo4-tool-budget-m5-20261202.json) (measured on prototype commit `d186030`)

## Pre-registered Gate

- **KEEP** only if Base M5 shows baseline non-termination rate `>= 1.0%`, completion or schema-validity gain `>= +2.0 pp`, and `0` regressions on already-terminating episodes.
- **KILL** if baseline non-termination rate is `< 1.0%`, completion/validity gain is `< +2.0 pp`, or any early-terminating episode regresses.

## Codebase Audit

1. **`bfcl_v3` is strictly single-turn (`1` step/item):** `load_bfcl_v3` (`packages/fast-shared/src/fast_shared/outcome_eval/hub_loader.py`) loads 5 single-turn AST/abstention splits (`simple`, `multiple`, `parallel_multiple`, `live_multiple`, `irrelevance`), and `scripts/benchmark_outcomes.py` executes one `generate_batch` call with `build_bfcl_response_schema`.
2. **No multi-step ReAct / tool-calling loop existed** in `packages/fast-qwen3`, `packages/fast-gemma4`, `packages/fast-decision-models`, or `packages/fast-shared/src/fast_shared/server.py`.

## Part 1: Single-Turn `bfcl_v3` Baseline Non-Termination Probe (`n=150`)

Measured with `batch_size=16`, `max_tokens=384`, `enable_thinking=False`, `temperature=0.0` across all 5 Tier-1 splits (`30/split = 150`):

| Mode | Wall (s) | Valid | Non-Termination | `finish_length` | Parse Fail | Repeat Loops | AST Acc | Abstention Acc | MLX Peak / Peak Foot (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llg_on` (`llguidance=True`) | 70.14 | 150/150 | **0.00%** (0) | 0 | 0 | 0 | 0.8400 | 0.8667 | 6.66 / 7.66 |
| `llg_off` (`llguidance=False`) | 75.48 | 149/150 | **0.67%** (1) | 0 | 1 | 0 | 0.8800 | 0.8667 | 6.66 / 7.69 |

- **Result:** Both constrained (`0.00%`) and unconstrained (`0.67%`) single-turn `bfcl_v3` fall below the `1.0%` non-termination threshold.

## Part 2: Multi-Step Structured Tool-Loop Paired ABBA (`liquidai_extraction`, `n=48`)

Paired `A B B A` (`A_off_1 -> B_on_1 -> B_on_2 -> A_off_2`, `batch_size=16`, `target_chunks=3`) comparing an opt-in `ForcedFinalToolGuard` (`force_final_tool_on_budget=False` vs `True`) over chunked `liquidai_extraction` documents (`list_chunks`, `read_chunk`, terminal `submit_extraction`):

### Part 2A: Tight-Budget Saturation Check (`max_steps=3`, `target_chunks=3`)

| Arm | `force_final` | Wall (s) | Terminated / Valid | Forced Recovered | Grounded Field F1 | Completion Toks | MLX Peak / Peak Foot (GB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_off_1` | False | 81.72 | 0/48 (0.0%) | 0 | 0.0000 | 2,064 | 6.62 / 7.69 |
| `B_on_1` | True | 98.49 | 48/48 (100.0%) | 48 | 0.7721 | 7,525 | 6.62 / 7.69 |
| `B_on_2` | True | 98.51 | 48/48 (100.0%) | 48 | 0.7721 | 7,525 | 6.62 / 7.69 |
| `A_off_2` | False | 81.31 | 0/48 (0.0%) | 0 | 0.0000 | 2,064 | 6.62 / 7.69 |

- **Diagnosis:** Because inspecting all 3 chunks plus submitting requires `>= 4` steps, `max_steps=3` saturated `48/48` baseline episodes (`early_terminating_count=0`), confounding natural non-termination with an undersized step budget.

### Part 2B: Unconfounded Multi-Step Validation (`max_steps=5`, `target_chunks=3`)

| Arm | `force_final` | Wall (s) | Terminated / Valid | Avg Steps | Forced Triggers | Grounded Field F1 | Completion Toks | MLX Peak / Peak Foot (GB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_off_1` | False | 194.40 | **48/48 (100.0%)** | 5.0 | 0 | 0.926809 | 9,913 | 6.62 / 7.22 |
| `B_on_1` | True | 195.58 | **48/48 (100.0%)** | 5.0 | 48 | 0.940301 | 9,886 | 6.62 / 7.27 |
| `B_on_2` | True | 192.45 | **48/48 (100.0%)** | 5.0 | 48 | 0.940301 | 9,886 | 6.62 / 7.31 |
| `A_off_2` | False | 189.45 | **48/48 (100.0%)** | 5.0 | 0 | 0.926809 | 9,913 | 6.62 / 7.31 |

- **Baseline non-termination rate:** **`0.00%` (`0/48`)** -- once given enough steps (`5`: `list_chunks` + 3 `read_chunk` + `submit_extraction`), `Qwen3.5-4B-OptiQ-4bit` terminates `48/48` cleanly without a forced-tool ceiling.
- **Completion / valid-schema gain:** **`+0.00 pp`** (`100.0% -> 100.0%`).
- **`grounded_field_f1` paired delta:** `+0.013492` (`+1.35 pp`, paired SE `0.005923`, 95% CI `[0.001883, 0.025101]`).
- **Determinism & footprint:** `0` repeat diffs across both `A` and `B` arms, `0` early-terminating regressions, `1.0109x` wall (`191.93s -> 194.01s`), identical `6.62 GB` MLX peak.

## Decision

- **KILL:** Both single-turn `bfcl_v3` (`0.00%` constrained / `0.67%` unconstrained) and unconfounded multi-step `liquidai_extraction` (`max_steps=5`, `0.00%` non-termination, `+0.00 pp` completion/validity gain) fail the pre-registered `>= 1.0%` non-termination and `>= +2.0 pp` completion/validity gates.
- Prototype files (`tool_budget.py`, `test_tool_budget_cpu.py`, `bench_reapo4_tool_budget_m5.py`) were dropped rather than carried as speculative code; revisit only if a future production multi-step local agent loop exhibits `>= 1.0%` real non-termination under a realistic step budget.
