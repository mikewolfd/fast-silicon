# REAPO-3 (`fs-uwxb`): Prompt Optimization Validation Receipt (Apple M4 Pro)

- **Decision:** **`KILL` (`0/4` suites promoted)**
- **Host & Model:** Apple M4 Pro (`48 GB`), `mlx-community/Qwen3.5-4B-OptiQ-4bit`, `local_files_only=True`, `batch_size=8`, `max_tokens=64` (routing suites)
- **Production Impact:** Existing baseline prompts (`RAGTRUTH_GENRM_SYSTEM`, `BEST_OF_K_GENRM_SYSTEM`, and baseline router prompts) remain unchanged. Retained the zero-MLX suite harness (`packages/fast-shared/src/fast_shared/reapo_suites.py`), accuracy-offset latency gate (`1.02x + 0.01x per +1.0 pp`, capped at `1.15x` in `configs/reapo/reapo3_decision_suites.json`), duplicate-ID disambiguation (`reward_bench_2`), exact AUROC helper, and interleaved confirmation runner (`scripts/bench_reapo_suites_m5.py`).

## 1. Pinned Dev / Test Split Manifest

| Suite | Tier | `dev` N | `dev_ids_sha256` | `test` N | `test_ids_sha256` |
| --- | --- | ---: | --- | ---: | --- |
| `ragtruth` | `tier1` | `299` | `01ffd18a7ae8695b468635a8c93ff2283b92d321b03e185280751fd54ae692e1` | `301` | `670dfd7c13964b2942c524dbe4f406943fc88aef1b4ba95837143bbfa467c0e5` |
| `reward_bench_2` | `tier1` | `125` | `0377983e4f02cb3b95c50c83c38bd24d9e3a830c0345d7757d64981d5514f21f` | `125` | `d06d2099a02f5f62bcb2726c1a318071aefa38bd3cd27004048251f272f1bf2f` |
| `banking77` | `tier2` | `462` | `f292f9e0c8d01f32e53b798efc8f2edd393e51ef2754d95ca58521f787de7384` | `538` | `3e3b9db683e931482a67d39e10810d96b9265b117609f06660cc10706456a0f6` |
| `clinc_oos` | `tier1` | `270` | `0ffd0bbb4bb82852c092eca5b28b0bf979d467d99bcb0c41ba19e092e7e91eaf` | `280` | `2a51ec9f6b5e2695dbd7b9be9d12b09e842b951d8c3c59a2f611b546f1e098b7` |

## 2. Dev Iteration Summary (`Nw=15` Trace Attribution, `seed=0`)

| Suite | `v0` Baseline | `v1` Dev Candidate | `v2` Dev Candidate | Dev Outcome |
| --- | --- | --- | --- | --- |
| `ragtruth` | `0.8127` (`AUROC 0.9151`, `ECE 0.1484`, `FA 22.39%`, `354.0s`) | `0.8261` (`+1.34 pp`, `AUROC 0.8854`, `ECE 0.0449`, `FA -66.7%`, `1.0576x`) | `0.7692` (`-4.35 pp`, `AUROC 0.8398`, `1.001x`) | Early `KILL` on `dev`: rewrites traded false alarms for misses and lowered AUROC below `v0`. |
| `reward_bench_2` | `0.6000` (`290.3s`) | `0.6000` (`+0.00 pp`, `1.0484x`) | `0.6320` (`+3.20 pp`, `0.9935x`, `288.4s`) | Selected `v2` for held-out `test`. |
| `banking77` | `0.6623` (`294.4s`) | `0.6905` (`+2.81 pp`, `0.9768x`, `287.6s`) | `0.5736` (`-8.87 pp`, `0.9674x`) | Selected `v1` for held-out `test`. |
| `clinc_oos` | `0.7370` (`in_scope 0.7955`, `oos_recall 0.48`, `oos_fp 3.64%`, `218.3s`) | `0.8000` (`+6.30 pp`, `oos_recall 0.88`, `oos_fp 10.91%`, `1.0285x`) | `0.7926` (`+5.56 pp`, `oos_recall 0.78`, `oos_fp 6.36%`, `in_scope 0.7955`, `0.9750x`) | Selected `v2` (faster, retained in-scope precision, lower OOS FP). |

## 3. Held-Out 3-Run Interleaved Paired Confirmation (`test` Split)

Evaluated with `runs=3` interleaved `(v0, v_cand)` / `(v_cand, v0)` / `(v0, v_cand)` passes (`seeds=[0, 1, 2]`), `2000` hierarchical bootstrap reps, and accuracy-offset latency gate (`1.02 + 0.01 * max(0, delta_pp)` capped at `1.15`, `min_delta_pp=1.5`, `min_false_alarm_reduction_pct=15.0`).

| Suite (Candidate) | `n_test` | `v0` Mean | `cand` Mean | Delta (`pp`) | 95% Hierarchical CI (`pp`) | Wall Mean (`v0 -> cand`) | Lat Ratio (`eff_max`) | Gate Decision & Reasons |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| `banking77` (`v1`) | `538` | `0.6859` | `0.6921` | `+0.62` | `[-2.54, +3.78]` | `354.18s -> 351.30s` | `0.9919x` (`1.0262x`) | **`KILL`** (`ci95_low_not_positive`, `effect_below_gate: 0.620 < 1.5`) |
| `clinc_oos` (`v2`) | `280` | `0.7607` | `0.7786` | `+1.79` | `[-2.86, +6.43]` | `233.15s -> 241.37s` | `1.0352x` (`1.0379x`) | **`KILL`** (`ci95_low_not_positive`; OOS false positives `0.87% -> 6.52%`) |
| `reward_bench_2` (`v2`) | `125` | `0.6480` | `0.5840` | `-6.40` | `[-13.60, +1.60]` | `321.50s -> 333.34s` | `1.0368x` (`1.0200x`) | **`KILL`** (`ci95_low_not_positive`, `effect_below_gate`, `latency_regression`) |
| `ragtruth` (`v0`) | `301` | -- | -- | -- | -- | -- | -- | **`KILL`** (early-stopped on `dev`; `v0` keeps best `0.9151` AUROC) |

Per-seed `test` deltas were deterministic (`clinc_oos`: `+1.7857 pp` on all 3 seeds; `reward_bench_2`: `-6.4000 pp` on all 3 seeds; `banking77`: `+0.7435 pp`, `+0.5576 pp`, `+0.5576 pp`).

## 4. Key Takeaways

1. **Existing prompts sit near the 1-pass `Qwen3.5-4B` ceiling:** Multi-round dev prompt refinement produced real dev bumps (`+2.81` to `+6.30 pp`), yet none held with a strictly positive 95% CI on unseen `test` splits (`0/4` promoted).
2. **Threshold calibration beats rubric rewriting on `RAGTruth`:** Baseline `RAGTRUTH_GENRM_SYSTEM` (`0.9151` dev AUROC) already has stronger ranking separation than either rewrite (`0.8854`, `0.8398`), so post-hoc threshold calibration via `GenRMScorer` profiles is strictly preferable.
3. **Strict dev/test isolation prevented dev overfitting:** On `reward_bench_2`, `+3.20 pp` on dev (`125` items) inverted to `-6.40 pp` on held-out test (`125` items). Larger accuracy improvements on verification and preference ranking require trained adapters/heads (see `fs-ojld`) rather than prompt tuning alone.

## 5. Exact Reproducer Commands

```bash
.venv/bin/python scripts/bench_reapo_suites_m5.py \
  --track reapo3 --mode stage-splits --out-dir artifacts/reapo3_m4

.venv/bin/python scripts/bench_reapo_suites_m5.py \
  --track reapo3 --mode eval-baseline --split dev --seed 0 \
  --batch-size 8 --max-tokens 64 --out-dir artifacts/reapo3_m4 --resume

.venv/bin/python scripts/bench_reapo_suites_m5.py \
  --track reapo3 --mode eval-candidate \
  --candidate-json artifacts/reapo3_m4/candidates_v1.json --tag v1 \
  --seed 0 --batch-size 8 --max-tokens 64 --out-dir artifacts/reapo3_m4 --resume

.venv/bin/python scripts/bench_reapo_suites_m5.py \
  --track reapo3 --mode eval-candidate \
  --candidate-json artifacts/reapo3_m4/candidates_v2.json --tag v2 \
  --seed 0 --batch-size 8 --max-tokens 64 --out-dir artifacts/reapo3_m4 --resume

.venv/bin/python scripts/bench_reapo_suites_m5.py \
  --track reapo3 --mode confirm-test \
  --suites clinc_oos reward_bench_2 banking77 \
  --candidate-json artifacts/reapo3_m4/candidates_best.json --tag best \
  --runs 3 --batch-size 8 --max-tokens 64 --out-dir artifacts/reapo3_m4 --resume
```
