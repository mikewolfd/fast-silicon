# Verify the decision scorers on the base M5

`decision-models verify --determinism` checks the groundedness profile. `--backend reward-model` checks the optional Skywork preference profile. The check scores fixed cases twice, grouped and then individually in a fixed shuffled order. Skywork also reverses the two candidates and restores their original identities. It hashes the score bytes in case order, compares against the shipped reference, and reports the observed setup, largest score change, and verdict changes. `--json` includes the per-item scores and token counts.

The inputs are 32 synthetic inventory cases. Sixteen exceed 512 judge tokens. Sixteen sit within about 0.125 log-odds of the original cut, inside the measured noise band. The items came from a 320-case synthetic pool under MLX 0.32.5. The selection used length and score distance from the frozen cut and finished before the alternative runs. Case-ID SHA-256 is `76e3148a5b963abd7d99897e2b6a7e7055f2b3a1ae65976d94a2f87e46e7ddfa`. The judge fixture digest is `5ded991dc4758eaeb986a108e4f4161ab4efee2ae7a17afa0eea318257a51f80`. The 64 Skywork scores have digest `27547b4409e487cf7bba939c730fdff4858c0cdb6218daf602c5761d86d05c61`.

A matching digest supplies direct score evidence. On another verified setup the check uses the stored noise band and compares numeric drift to the reference. It fails on changed score bits between grouped and singleton runs, an answered verdict change against the reference, or a score difference above twice the noise band. The verifier reports the digest separately and requires the same recorded runtime that ordinary scoring uses for verdicts. The sample covers a small set of related synthetic records. Under independent sampling it would miss a 1% flip rate about 72% of the time. The real benchmark pairs in B and C2 establish the measured error rates.

## How the runtime fields affect answers

| Recorded fields | When they refuse |
| --- | --- |
| Chip family and MLX version | Any chip family outside the profile or an MLX version it omits. The owner limited shipped profiles to base M5. |
| macOS build | The CLI requires a recorded verified build for verdicts or a readiness pass. Exact synthetic scores on an unlisted build still produce a matching digest in the report. The two shipped MLX settings were checked on build `26B131`. |
| Model identity, revision, backend and template digest | A mismatch changes the model or the question it sees. A profile remains specific to those inputs. |
| Actual batch size, cache precision, recurrent state precision, prefill mode and chunk size | An observed shape or arithmetic path outside the fitted setup refuses. This catches a memory-budget fallback during scoring even after an earlier verification. On the B probe 8/8 forced-budget cases refused. The 600-item normal replay in B had zero budget skips. |
| MLX TensorFloat-32 and Metal accelerator switches, and the Qwen GDN Metal override | A launch or recurrence switch mismatch refuses until verified. The B recheck saw the GDN override off for all 600 items and the CPU test checks that enabling it is detected. The runs do not estimate how often users change those switches. |
| Skywork inference and tokenizer library versions, float32 head, input cap | A version or arithmetic choice outside the measured Skywork setup refuses. The pinned optional dependency and tokenizer metadata identify the tested combination. |
| Unexpected runtime fields | The CLI reports the field names and requests a verified setup. An exact fixture digest remains available separately as arithmetic evidence. |

Source edits alone do not cause refusal. The verification captures score changes where the fixed fixtures exercise those edits. The project hardware test checks the stored digest on the pinned setup and the CPU suite checks the shipped schema, score bytes, and an executable refusal path.

## Score and refit

`decision-models score --profile PROFILE.json --type noul --state SOURCE --question QUERY --answer CLAIM` uses the fitted single-item groundedness path. `--answer` alone selects the shipped profile. An explicit GenRM call without a profile or answer field keeps the earlier probability interface and raw batch default of eight. The unqualified typed command retains the experimental Kev backend. Select `--backend laya-ane` for label choices and `--backend reward-model --type choice --criteria` with a JSON array of responses for preference.

`verify --determinism` on `reward-model` compares pairwise candidate lead differences (not constant score offsets) against `lead_noise_band`, while reporting `largest_raw_score_difference` separately. Note that all 32 shipped `JUDGE_SCORES` sit at `yes` (`16/32`) or `uncertain` (`16/32`) with `0` `no` verdicts (`verdict_coverage` flags this gap); running `scripts/probe_decision_redteam_m5.py capture-negative-cases` on Base M5 (`n=8`, 4 short `290-292`-token and 4 long `1,007-1,029`-token contradiction probes) produced `8/8` `"no"` verdicts on both MLX `0.32.5` and MLX `0.32.4` (scores `-6.24875` to `-7.24907`, cross-version max diff `0.312418`, `negative_digest` `4605fb96cb5cc0bcbd454407ef47d7c333b40d0ac9416c5b3e9b79361aab5576`, combined `JUDGE_SCORES` + negative digest `b2a0340338666f9c449491251211a1ca9a27619bf31ffd60d28e3d05bc94001a`). On a clean macOS or inference-library patch update that reproduces exact baseline fixture bits on the same chip family, `--write-profile PATH` writes a certified profile.

`decision-models refit --backend genrm|reward-model --fit-file FIT.jsonl --output PROFILE.json` fits in raw score units (`fit_score_threshold` in log-odds for GenRM), preserves the shipped cross-setup `noise_band` / `lead_noise_band` floor unless `--noise-band` is explicitly passed, supports both fixed-coverage margins and exact Clopper-Pearson binomial error bounds (`--target-error`, `--delta`), and repeats the 32-item synthetic check for the current setup. Existing output files are preserved. The reference check requires one consistent runtime setup across the fit and controls (allowing `< 128`-token GenRM fit rows to use `prefill_mode="default"` while rejecting `budget_fallback`).

Cross-chip model tiers were skipped by owner decision.

## M5 verification results

Each profile arm used 32 matched synthetic decisions. Zero answered changes in 32 gives a one-sided 95% upper bound of 8.94% under independent item sampling.

| Runtime arm | Exact grouped versus shuffled scores | Digest matches reference | Largest change from reference | Changed verdicts | CLI exit |
| --- | --- | --- | ---: | ---: | ---: |
| Judge, MLX 0.32.5 | Yes | Yes | 0 | 0/32 | 0 |
| Judge, MLX 0.32.4 with the shipped profile | Yes | No | 0.374971 log-odds | 0/32 | 0 |
| Skywork, MLX 0.32.5 | Yes | Yes | 0 | 0/32 | 0 |
| Skywork, MLX 0.32.4 | Yes | Yes | 0 | 0/32 | 0 |
| Judge, actual batch size 8 on MLX 0.32.5 | No | No | 0.374908 log-odds | 0/32 from scores alone, 32/32 refused for setup | 1 |
| Judge, actual MLX 0.32.4 with a profile listing only 0.32.5 | Yes | No | 0.374971 log-odds | 0/32 from scores alone, 32/32 refused for setup | 1 |

The 32/32 refusals in both negative checks have 95% Wilson interval [89.28%, 100.00%]. The judge answered 16/32 with each verified MLX version. Skywork answered 32/32 in each version. Coverage here describes the synthetic check cases. The trade-off for benchmark data is in the [groundedness receipt](decision-judge-b-20261130.md) and the [preference receipt](decision-reward-c2-20261130.md).

The standalone refit command saved a profile from 16 synthetic fit rows, after a distinct eight-row smoke. The fit answered 12/16 and those 12 agreed with the synthetic labels. The separate 32-item control digest reproduced the shipped judge digest. The project judge hardware test passed on MLX 0.32.5. Neither the refit nor the control check uses owner data.

The Laya Neural Engine check reproduced all three synthetic sample scores exactly, grouped versus singleton, after an eight-item smoke. Two earlier attempts spent 100.048 and 65.104 seconds in native placement inspection without reaching scoring. Stack samples isolated that call. The determinism flag now checks scores directly. Ordinary verify retains the placement inspection, which remains unverified in this run. The experimental Kev check passed on three samples after its eight-item smoke. Its largest absolute probability difference was 0.000834, below its existing 0.01 tolerance.

The exact M5 CPU comparison matched all 747 branch-point outcomes, including the four prior failures. Three new tests passed. The two initial CLI and digest tests failed on the branch point, the Laya regression failed on the earlier verifier, and a planted constant digest failed the independent CPU score-byte test. F used 639.583 seconds of M5 lock time, including the synthetic pool, reference captures, all smokes, and both placement timeouts. No weights or datasets were downloaded.

After the Red Team hardening pass, live Base-M5 `verify --determinism` on MLX `0.32.5` passed for both `--backend genrm` (`largest_score_difference=0.0`, `changed_verdicts=0`, digest `5ded991d...`) and `--backend reward-model` (with pinned Apache-2.0 Skywork staged cleanly and selective safetensors `score.weight` load: `score_bits_identical=true`, `largest_raw_score_difference=0.0`, digest `27547b44...`). On `scripts/probe_decision_redteam_m5.py genrm-fp32-head` (`n=32`, MLX `0.32.4` vs `0.32.5`), opt-in `fp32_candidate_head=True` (`project_candidate_logits_fp32`) broke the `0.125` LM-head staircase at `13.53s` vs `13.71s` (`4.1236 GB` peak) on MLX `0.32.5` and reduced cross-version worst-case diff from `0.374971` to `0.296699`, while mean cross-version shift stayed `0.113539` vs `0.113296`, confirming that the remaining ~`0.11` mean / `0.30` max drift between MLX `0.32.4` and `0.32.5` originates in upstream hidden-state computation rather than the LM head alone.
