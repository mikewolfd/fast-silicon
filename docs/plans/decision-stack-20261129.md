# Decision stack: plan for accuracy and determinism

2026-11-29 · base commit d425a64 · planning only.

## Status (2026-11-29)

**Paused by the owner before any of it was built.** Day 1 was approved and started, then stopped the same evening; the implementers were halted before any tracked file changed, so no code, test or doc from this plan is on `main`. Resume from section 4.

Owner decisions recorded so far (section 5 has the questions and the numbers behind each option):

| Question | Decision |
|---|---|
| Q2. How much "uncertain" | A confidence margin on top of the noise band: about 89-91% on answered items at 70-80% coverage for groundedness, about 93% at about 68% for preference |
| Q3. New model weights | Yes to the 1.7B reward model, only if the contamination checks in package C1 pass |
| Q4. Small scorers | Keep both, relabelled: Laya as label chooser and exactness reference; Kev experimental |
| Q5. MLX version | Record it per profile; no repo-wide pin |
| Q6. Judge on preference | Take the judge off preference once the reward model lands, so package B2 is cancelled. Ask again if the reward model fails C1 |
| Q8. In-domain data | The owner will supply all three tasks at the "good" size (500-600 rows each), kept outside the repo |
| Q9. M4 Pro model runs | Skipped: profiles ship verified on the base M5 only and answer "uncertain" on other chips. The both-chips CPU test rule for source changes still applies |
| Q1, Q7 | Not asked; the plan's recommended defaults stand until they are |

The working notes, per-item result files, run scripts and cross-chip runbook this plan cites (`dec-notes.txt`, `dec-owed.txt`, `out-m5/`, `m5-run-scripts/`, the lab's dev-split id file) are lab files kept outside the repo.


How to read the numbers: [M] measured today (on the base M5 unless stated; n = items) · [R] read in the record (repo docs, lab notes, model cards, papers, hub pages) · [E] estimate.

Names used: the "judge" is Qwen3.5-4B (4-bit) read once for a yes/no or A-to-D answer (`GenRMScorer`). "Laya" and "Kev" are the two small trained scorers. The "reward model" is Skywork-Reward-V2-Qwen3-1.7B. A "profile" is a small saved record of fitted settings for one model on one task.


## 1. Bottom line

1. When this is done the stack makes three decisions with a stated accuracy and a three-way answer. Grounded or not: right at least 86% of the time when it answers, answering about 9 items in 10 (today 81% [M n=600]; never reading the text scores 65%). Which answer is best: 80% overall and about 93% on the two-thirds it is sure of (today 70% [M n=1,102]; chance is 25%). Which label: 90% or better given about 10 examples per label (today 76% from label names alone [M n=550]).
2. "Verdicts do not flip" will mean two things. On a pinned setup the same item gets the bit-identical score whatever it is batched with. Across the setups we verify (batch sizes, MLX 0.32.4 and 0.32.5, both chips) a yes never becomes a no, because items near the line come back "uncertain". The cost is about 8 to 12% of groundedness items [M n=600] and about 3% of routing items [M n=550]; preference is still to be measured.
3. One new model is needed for the preference gain: a 3.5 GB Apache-licensed reward model [R]. Everything else uses what is installed.
4. Narrowed or parked: Laya and Kev come off groundedness and preference (385 and 387 right of 600, against 390 for never reading [M]). Laya keeps one job, choosing among the top 8 labels when there are no examples. The three-tier cascade is parked until it has a first tier with signal. The mixed Neural Engine + GPU mode becomes throughput-only. Judge reranking stays opt-in with no accuracy claim. README numbers without a receipt get corrected.


## 2. Target design: the public contract after the work

### 2.1 Who answers what

| Task | Who answers | Returns | Pinned in the profile |
|---|---|---|---|
| Is this answer grounded in this text? | The judge, one item per pass. Later (package E) a trained encoder answers first and the judge takes its uncertain items. | yes / no / uncertain, plus the score | One item per pass; recurrent state fp32; cache bf16; prompt template and the 8,000-character context cap; model revision; MLX version; chip family |
| Which of k answers is best? | The reward model, each candidate scored alone. If the weights are not approved: the judge with two-order averaging. | index of the best / uncertain, plus scores | One candidate per pass; fp32 output head; chat template; model revision; MLX and mlx-lm versions. Candidate order cannot matter because each is scored alone. Judge fallback: orders fixed at 0 and 2 |
| Which label does this text belong to? | With examples: nearest label prototype from the embedder. Without: the embedder shortlists 8 labels and Laya chooses. | label / out-of-scope / uncertain | Embedder backend, one text per pass; shortlist shown in label-index order; floor and band; Laya on the Neural Engine; digest of the label list and examples |
| Rank these passages | Retrieval order as today. Judge rerank stays opt-in. | ranked list, ties broken by candidate index | The embedder's profile. No accuracy promise beyond retrieval |

### 2.2 What a profile holds

A profile is the existing `CalibrationProfile` with optional extra fields, so old profiles still load:

- Threshold: where yes turns into no, or the floor below which a text is out-of-scope.
- Noise band: half the largest score difference seen for any item between verified setups, plus one score step (the judge's scores sit on a 0.125 grid [M]). Inside threshold plus or minus band the verdict is "uncertain".
- Optional confidence margin, for higher accuracy on answered items. This is the owner's dial (Q1, Q2) and is separate from the noise band.
- Fingerprint: model id and revision, backend, batch shape, state and cache precision, prefill mode, MLX version, chip family, template digest. It records what the engine actually resolved at run time, not what was requested, because an environment variable can change the state mode [M: code].
- Behaviour digest: a hash of the scores on 32 fixed synthetic items. Every setup change measured today moved every score (0 of 600 and 0 of 96 identical [M]); even batch 2 against batch 1 left only 55 of 96 identical [M]. So 32 identical scores is strong evidence that the arithmetic is unchanged.
- Verified-on list: the setups (MLX version, chip) the band was measured across.
- Fit record: dataset, split, n, digest of item ids, date, accuracy on answered, coverage, flips seen out of n.

At run time:

- Digest equal: the setup is arithmetically the fit setup. Answer (guarantee 1).
- Digest differs but the setup is on the verified-on list: answer, using the band (guarantee 2).
- Anything else: scores are still returned, every verdict is "uncertain" with the reason (for example "MLX 0.33.0 not verified"), and `decision-models verify --determinism` prints the refit command. A refit of the judge takes about 7 minutes on the M5 [E, from 1.65 items/s M]. Other behaviours are question Q7.

### 2.3 The two guarantees, and what is not promised

1. Pinned setup: the same item gets the bit-identical score in any run and in any batch company. True by construction (one item per pass) and checked by `verify`.
2. Verified setups: a yes never becomes a no, and a label never becomes another label. An item may move between an answer and "uncertain". This is stated as evidence: 0 flips in N paired items means a flip rate below 3/N at 95% confidence (N = 1,212 gives below 0.25%).

Not promised: bit-identical scores across chips, MLX versions or macOS builds; any determinism in the mixed Neural Engine + GPU mode; verdicts at batch sizes other than the profile's; that accuracy measured on public benchmarks carries over to other data (package H tests that).

### 2.4 Existing code each piece extends

| New behaviour | Existing function it extends |
|---|---|
| Threshold, band and fingerprint in a saved profile | `calibration.CalibrationProfile` (`to_dict`, `from_dict`), `fit_calibrated_profile` |
| Picking the threshold | `fit_oos_threshold`, `fit_oof_calibrated_scores`, `fast_shared.croq.split_conformal_quantile` |
| Three-way verdict | `CalibrationProfile.apply` and `predict_oos` gain a sibling `decide` |
| Judge call shape | `genrm.score_next_token_logprobs_mlx` (its `make_cache` call), `GenRMScorer(batch_size=...)`, `score_yes_no_logprob`, `score_ragtruth_faithfulness` |
| Preference with abstention | `GenRMScorer.score_best_of_k(abstain_margin_tau=...)` and `_compute_abstention` (same output shape for the reward model) |
| Fast tier first, judge on the uncertain band | `DecisionCascadeScorer.score_binary_cascade(uncertainty_margin)` |
| Routing floor with band, prototypes | `LabelRetrievalChoice`, `fit_min_similarity`, `CLINC150_RETRIEVE8_PROFILE`, `load_clinc_retrieval_router(profile_path=...)` |
| Determinism check | `cli._cmd_verify` |
| In-domain evaluation | `fast_shared.outcome_eval.decisions.evaluate_*` and the `hub_loader` loaders |


## 3. Work packages

### 3.0 Overview

| ID | What you get | Evidence today | Agent-hours / M5 GPU time / download | Owner question | Can run alongside |
|---|---|---|---|---|---|
| A | Profile and three-way verdict mechanism | Replay of saved outputs: band 0.26 gives 0 yes-to-no flips, 9.5% uncertain [M n=600] | 4 / none / none | Q1, Q2, Q7 | C1, D1, E1, G1 |
| B | Judge scores one item per pass with pinned state; fitted groundedness profile | 81.2% to 84.8% with a fitted threshold [M n=600, cross-fitted]; flips 1.33% to 0 by construction; 5% slower, 35% less memory [M] | 6 / 70 min / none | Q5 | C1, D1, E1, G1 (after A) |
| B2 | Two-order averaging as the judge's default on preference | 70.2% to 74.9% [M n=1,102], half the speed | 1 / none / none | Q6 | after B |
| C1 | Reward model: confirmation, contamination test, determinism | 80.1% against 70.2% [M n=1,102, p 2e-10] | 6 / 75 min / 0.23 GB | none | everything |
| C2 | Reward model in the package | 92.9% on the 68% it answers [M n=1,102] | 6 / 17 min / none (3.46 GB already on the M5) | Q3 | B, D2 (after A and C1) |
| D1 | Prototype routing on the official splits | 76.0% to 92.6% on CLINC [M n=550]; no gain on Banking77 [M n=1,540 x 3] | 4 / 5 min / under 1 MB | none | everything |
| D2 | Router: prototypes, pinned embedder, fixed shortlist order, three-way | Embedder-backend flips 2.7% to 1.1% with fixed order [M n=550] | 6 / 5 min / none | none | B, C2 (after A and D1) |
| E1 | Trained groundedness encoder, measured, with an out-of-domain check | Published F1 79.2 against the judge's 77.0 [R, M]; about 9 times faster as a first tier [E] | 6 / 15 min / 1.6 GB | none | everything |
| E2 | Encoder answers first, judge takes the uncertain band | None yet | 12 / 40 min / none | Q3 | after A, B, E1 |
| F | `verify --determinism`, CLI wiring, the cross-chip run | No judge check exists [M: code]; the M4 Pro has never been measured | 10 / 15 min plus M4 Pro runs / 4.0 GB on the M4 Pro | Q4, Q9 | after B; extended after C2, D2, E2 |
| G1 | README corrections and kill receipts | Six numbers with no receipt or a different meaning | 2 / none / none | none | everything |
| G2 | Narrowing: Laya, Kev, cascade, mixed mode | Laya 385 and Kev 387 of 600 against 390 [M] | 3 / 1 min / none | Q4 | everything |
| H | In-domain evaluation set | Only a 48-item pilot exists [R] | 6 plus owner time / minutes / none | Q8 | H1 any time |

Total: about 75 agent-hours plus about 16 of review, and 4 to 5 hours of M5 GPU time across the week [E].

### 3.1 Rules for every package

- One implementer and one blind reviewer. The reviewer gets the diff, the gate and the per-item outputs, not the implementer's conclusion.
- Own worktree and own named scratch folder with its own script prefix. Never the primary checkout. My scratch scripts (`dec-*.py`) are references to read, not tools to run.
- Checks go through the project runner: `make test-cpu`, `make test-hw`, `make guard`, `make leak-check LEAK_REV=<commit>`. Never a bare tool from PATH.
- Models run on the M5 only, holding `/tmp/m4_gpu_validation.lock` (export both `M4_GPU_LOCK_HELD=1` and `FAST_SILICON_GPU_LOCK_HELD=1` to children). One model job at a time, a fresh process per run, MLX memory and cache limits set before load, a watchdog on the job's own process group, an 8-item smoke run before each new shape, waits with a deadline on a PID.
- Every measurement is paired on the same items and saves per-item outputs (id, score, verdict, token length, resolved fingerprint, peak and end memory). Speed comparisons run in A-B-B-A order.
- Fit only on the named fit split. Freeze the rule and write it down with a digest of the fit ids before opening the test split, and open it once.
- The gates below are final. A neutral result (within 1 point, or 1.00 to 1.03 times) is a kill and goes into the dead-ends registry.
- Before any source change lands: CPU tests on both chips, pre-change commit against the change, same pass and fail set; `make guard` and `make leak-check` pass.
- Files with one owner at a time: `cli.py` (F only), `calibration.py` (A, then E2), `genrm.py` (B, then B2), `label_router.py` (D2), the READMEs and changelog (G1, then a closing docs pass), `Makefile` and the package `pyproject.toml` (one-line additions, landed in the order A, C2, E2). Each package writes its receipt as a new file under `docs/benchmarks/`.

### 3.2 Data splits, named exactly

| Split | Size | Role | State today |
|---|---|---|---|
| RAGTruth dev pool (lab file `s3/ragtruth_passage_devA_ids.json`) | 612 items, 102 passages, passage-disjoint from tier-1 [R] | FIT thresholds and bands for groundedness | Used for fitting by the lab; never a test |
| RAGTruth tier-1 (repo standard sample via `hub_loader.load_ragtruth`) | 600, of which 390 grounded | TEST | Seen many times; a regression test, not fresh |
| RAGTruth fresh remainder (test split minus tier-1 minus dev pool) | about 1,488 [E: 2,700 minus 600 minus 612; implementer verifies count and passage-disjointness from the dev pool] | CONFIRM, once | Never scored |
| RewardBench-2 tier-1 | 250 (50 per subset) | FIT margins for preference | Seen many times |
| RewardBench-2 lab dev | 400 | CONFIRM for the reward model | Never scored by the reward model; the judge's settings were fitted here, so the comparison leans toward the judge |
| RewardBench-2 lab unseen | 1,102 | TEST | Scored once today by the reward models |
| Arena human preference 140k (released 2025-08-01, CC-BY-4.0, 135,634 rows, 7 shards of about 230 MB) [R] | sample 1,000 decisive English single-turn pairs from one shard | CONFIRM on data published after the reward model | Not downloaded |
| CLINC150 "plus" official train / validation / test | 15,250 / 3,100 / 5,500 [R]; tier-1 550 is part of test | prototypes / FIT floor and band / TEST | Only test is cached; train and validation are under 1 MB |
| Banking77 official train / test | 10,003 / 3,080 [R] | prototypes from 80% of train, FIT on the other 20% / TEST | Only test is cached |
| HaluEval `qa_samples`, `summarization_samples` (Apache-2.0) | 10,000 each [R]; sample 300 each | Out-of-domain groundedness check | Not downloaded (29 MB) |

### 3.3 Package cards

**A. Profile and three-way verdict (the mechanism)**
- Goal: one place that turns a score into yes / no / uncertain from a saved profile, and refuses when the run-time setup is not one the profile was verified on.
- Files: `packages/fast-decision-models/src/fast_decision_models/calibration.py`, `_common.py` (run-time fingerprint helper), `tests/test_calibration_cascade_cpu.py`, `Makefile` (one line: that test file is not in the `test-cpu` list today, so its tests run only under `make test-hw` [M: code]).
- Reuses: everything in the first three rows of table 2.4, plus `fast_shared.hw_check` for the chip family. New code is three small functions: `decide` (yes/no), `decide_pick` (best-of-k and labels: top-1 minus top-2, plus the floor), `fit_noise_band`.
- Data: no model runs. Replays the per-item files saved today (judge on RAGTruth tier-1 600 at batch 8 and at batch 1; a 96-item subset under five setups and two MLX versions).
- Pass: (1) existing profile dicts load and save unchanged. (2) Replay reproduces today's numbers exactly: threshold 0 with band 0.26 gives 0 yes-to-no flips between batch 8 and batch 1, 21 answer-to-uncertain moves, 9.5% uncertain [M n=600]. (3) A profile verified on MLX 0.32.5 only, run under 0.32.4, returns all "uncertain" with the reason; once 0.32.4 is on its verified list, it answers.
- Kill: needs more than about 150 added lines in `calibration.py`, or breaks the one existing caller (`scripts/benchmark_outcomes.py` [M: code]). Stop and bring the design back.
- Deciding run: CPU replay, under a minute, no GPU. Both Macs: `make test-cpu` before and after.
- Effort: 4 agent-hours plus 1 of review. Unblocks B, C2, D2, E2, F.
- Record: the calibration helpers exist but only the benchmark script calls them [M: code]. The lab's judge evaluation went from 80.8% to 86% with out-of-fold Platt scaling, and accepted 62.8% of items at 92.0% precision with a conformal rule [R: judge-eval-w12-20261127.json, n=600]. Nothing in the record on three-way verdicts or noise bands [R: searched the benchmarks doc, changelog, dead-ends registry and lab notes].

**B. The judge's deterministic call shape, and the groundedness profile**
- Goal: the judge scores each item alone, with the recurrent state precision stated explicitly and the MLX version recorded; ship a fitted groundedness profile.
- Where the int8 switch lives: `packages/fast-qwen3/src/fast_qwen3/gdn_kernels.py`, function `resolve_gdn_state_mode`. In "auto" it stores the recurrent state as int8 when the batch is 8 or more, or 4 or more on a Mac with 28 GB or less. So batches of 4 to 7 behave differently on the 24 GB M5 and the 48 GB M4 Pro. The variable `FAST_QWEN3_GDN_STATE_MODE` also changes it. The judge reaches it from `genrm.py`, in `score_next_token_logprobs_mlx`, through `engine.model.make_cache(kv_step=..., kv_i8=..., batch_size=b)`, which passes no state mode [M: code]. A second chip-specific path: on the M5 only, prompts of 128 tokens or more use int8 activations during prefill (`fast_qwen3/_mpp_linear.py`, variable `FAST_SILICON_QWEN3_MPP`) [M: code].
- Change, in `genrm.py` only: default `batch_size` goes from 8 to 1 (a public default; the commit says why); the `make_cache` call passes `gdn_state_mode="fp32"`; the resolved state mode, cache precision and prefill mode are read back into the fingerprint; `score_yes_no_logprob` and `score_ragtruth_faithfulness` take an optional `profile=` and return verdicts through A. Nothing in fast-qwen3 changes, so its generation numbers stay valid. The profile follows the existing pattern: a dict constant in the module with an optional JSON override, as `CLINC150_RETRIEVE8_PROFILE` does.
- Files: `genrm.py`, `tests/test_genrm_scorer_cpu.py`, one receipt file.
- Data: FIT the threshold and band on the RAGTruth dev pool (612) scored under each verified setup. TEST once on tier-1 600. CONFIRM once on the fresh remainder (about 1,488).
- Pass, all of:
  1. Pinned setup, tier-1 600: 0 of 600 scores differ across two fresh processes, a shuffled order, and an item sent alone against the same item sent with others. (Today at batch 8: an identical call repeats exactly, 96 of 96, but batch 8 against batch 1 has 0 of 600 identical and 8 verdict flips [M].)
  2. MLX 0.32.4 against 0.32.5 at the pinned shape: 0 yes-to-no flips with the band applied on tier-1 600 and the fresh remainder (0 of about 2,088 puts the rate below 0.15%).
  3. Replaying batch 8 against batch 1 with the fitted band: 0 yes-to-no flips on tier-1 600 (today 0 with band 0.26, 8 without [M]).
  4. Accuracy on answered at least 86% with coverage at least 85% on tier-1; at least 83% with coverage at least 82% on the fresh remainder.
  5. Speed at least 0.90 times batch 8 in an A-B-B-A run on the 96-item subset; peak memory no higher. (Today 364.0 s against 346.5 s for 600 items, and 4.4 GB against 6.8 GB MLX peak [M].)
  6. Cross-chip minimum (M4 Pro against M5), 96 items at the pinned shape: report the largest score difference and the flips; 0 yes-to-no flips with the band. If the largest difference exceeds twice the band, refit with the M4 Pro included or make profiles chip-specific.
- Kill: accuracy on answered below 85%, or coverage below 80%, on tier-1. Then ship the fitted threshold only (84.8% at 100% [M n=600, cross-fitted]) and record that three-way does not pay on this task. If gate 1 fails, stop everything: there is a source of nondeterminism today's review did not find, and it needs a root cause first.
- Deciding run on the M5: the dev pool, tier-1 and the fresh remainder under both MLX versions (about 55 min), a second tier-1 process and a shuffled 96 (7 min), A-B-B-A timing (4 min). About 70 min under the lock [E, from 1.65 items/s M]; peak 4.4 GB MLX, 5.1 GB resident [M]. Both MLX environments already exist on the M5 mirror.
- M4 Pro: owed. The minimum is the 96-item run (1 to 2 min of scoring, about 5 GB). The judge weights are not on that Mac (a 236 KB stub [M]); they are 4.04 GB [R]. See Q9. The full run is the dev pool plus tier-1, about 13 min.
- Effort: 6 agent-hours plus 1.5 of review. Unblocks F, E2, B2.
- Record: the fast-qwen3 README documents the int8 state as a memory choice for text generation (output cosine 0.9998) [R]; nothing on record about judge scores or batch size [R]. Today [M n=600]: a cross-fitted threshold moves 81.2% to 84.8% (49 gained, 27 lost, p 0.015); band 0.26 removes all yes-to-no flips at 9.5% uncertain; at an in-sample threshold of -1.0 the same band leaves 7.8% uncertain and 88.1% on answered. Already killed today, do not retry: an fp32 output head (12 flips against 8, 79.7% against 81.2%, n=600); per-task thresholds (84.2% against 84.8%); the 9B judge (AUROC 0.866 against 0.884, 1.65 times slower, n=96); the unquantised 4B judge (0.892 against 0.884, n=96, no measurable gain).

**B2. Two-order averaging as the judge's default on preference** (only if the judge stays on preference; Q6)
- Change: the judge reads the candidates in two fixed orders and averages. Files: `genrm.py` and the flag default in `scripts/benchmark_outcomes.py` (`--genrm-rb2-orders` exists; its default is one order, "0", and "0,2" is opt-in [M: code]). After B, same file.
- Evidence: one order 70.2% (macro 61.0%), two orders 74.9% (macro 67.4%) [M, replay of lab outputs, n=1,102]; speed 1.065 to 0.534 decisions per second; with one order the answer changes with candidate order on 36.6% of items. The lab pre-registered this and it passed (+6.4 macro points, McNemar 104 against 53); the owner left it opt-in [R].
- Pass: replay reproduces those numbers; no GPU run. Effort: 1 hour.
- If C2 lands, the judge is only the fallback and this is the fallback's default.

**C1. Reward model: confirmation, contamination test, determinism** (measurement only, scratch)
- Goal: decide whether the reward model (Apache-2.0, 3.46 GB, not gated [R]) replaces the judge on preference.
- Files: scratch only. No package files. Parallel with everything.
- Steps:
  a. Parity: 32 decisions (128 candidates) through the reference implementation (transformers, CPU, fp32) against the MLX path. Neither transformers nor mlx-lm is in the project environment [M]; both go in a scratch environment for this, and only mlx-lm enters the package later, as an optional extra.
  b. Determinism, not measured today: tier-1 250 in two fresh processes, shuffled, and under MLX 0.32.4 against 0.32.5.
  c. Confirmation on data the reward model has not been scored on: RewardBench-2 lab dev 400.
  d. Data published after the model: the Arena 140k set went up on 2025-08-01; the model was uploaded on 2025-06-26 and RewardBench-2 on 2025-05-30 [R: hub dates]. One shard (about 230 MB); keep rows with `language` English, one turn, `is_code` false and `winner` equal to `model_a` or `model_b`; seeded sample of 1,000. The reward model picks the higher score, the judge the two-order average, the human vote is the label.
  e. Perturbed copy of the 1,102 unseen items: deterministic, logged rewrites of the prompt only that cannot change the right answer (whitespace and quote normalisation, a neutral one-sentence preamble). Score the reward model and the judge on original and perturbed. A model that memorised the benchmark loses more than a model that did not.
  f. Record what the paper says. Read today: training pairs sharing a 13-token run with benchmark prompts were removed, later extended to 5-to-13-token runs on full triples; that appendix does not name RewardBench-2; another section says RewardBench-2 "had not been released at the time" of an early analysis [R: arXiv 2507.01352 v3, section 4.3 and appendix D.1].
- Pass:
  a. Largest score difference 0.05 or less and 32 of 32 same pick.
  b. 250 of 250 scores identical run to run and shuffled; across MLX versions report the largest difference, and 0 changed picks once a margin band is applied.
  c. Beats the judge's two-order result on the same 400 items (paired, p below 0.05) and macro accuracy at least 68%. (The dev set is balanced across subsets, so expect about 72% [E, mean of today's five subset accuracies], not the 80% of the unseen mix.)
  d. At least the judge's accuracy minus 1 point, and at least 60% [E: human votes are noisy; chance is 50%].
  e. The reward model's drop under perturbation exceeds the judge's drop by 3 points or less.
- Kill: fails c, or fails d and e together. Then the benchmark advantage is not trustworthy: keep the judge with two-order averaging (74.9%) and skip C2. Failing only d means "benchmark-specific": keep it as an option, not the default.
- Deciding run on the M5: reward model 2.24 decisions per second, 4.0 GB MLX peak [M n=1,102]. Dev 400 about 3 min; unseen original and perturbed about 16 min; Arena pairs 5 to 10 min [E: longer texts]; judge on the perturbed set about 17 min and on the Arena pairs about 20 to 25 min [E]. About 75 min under the lock; peak 4.4 GB with the judge at batch 1.
- M4 Pro: nothing owed here (cross-chip for the reward model is in F).
- Effort: 6 agent-hours plus 1.5 of review. Unblocks C2.
- Record: nothing in the repo record on trained reward models [R]. Today [M, one candidate per pass, n=1,102]: 80.1% (macro 71.9%) against the judge's 70.2% with one order (203 against 94 discordant, p 2e-10) and 74.9% with two (165 against 107, p 0.0005). The 0.6B model reaches 71.3%, which is below the two-order judge (143 against 182, p 0.035). Weak subsets for the 1.7B: precise instruction-following 50% (n=30), maths 64% (n=53), factuality 69% (n=335). The published figures agree: 45.0, 72.7 and 65.8 [R: paper table 5].

**C2. Reward model in the package**
- Goal: `RewardModelScorer.score_best_of_k(items)` returning a pick or "uncertain" through a profile.
- Files: new `reward_model.py`, new `tests/test_reward_model_cpu.py`, package `pyproject.toml` (optional extra for `mlx-lm`), `Makefile` (one test line), one receipt file. It does not touch `cli.py` (F wires the CLI).
- Reuses: A; the output shape of `GenRMScorer.score_best_of_k` so callers can switch; mlx-lm's own Qwen3 model class (a maintained library; today's scratch run needed about 25 lines around it [M]); `hub_loader.download_pinned_file` for pinned weights.
- Data: FIT the margin on RewardBench-2 tier-1 250. TEST on the 1,102 unseen with the rule frozen.
- Pass: reproduces C1's scores exactly on tier-1 250; 80% plus or minus 1 point on the unseen 1,102 (80.1% today); at least 91% on at least 65% answered (92.9% on 68.0% today [M]); permuting the candidates changes 0 picks; peak 4.5 GB or less; at least 2.0 decisions per second.
- Kill: cannot be loaded through mlx-lm without more than about 100 lines of custom model code. Stop and bring options back.
- Deciding run: two passes over 1,102 (8 min each), 4.0 GB.
- M4 Pro: CPU tests before and after. Hardware minimum is 96 decisions (about 45 s) once the weights are there (3.46 GB, Q9); until then the profile is marked M5-verified only.
- Effort: 6 agent-hours plus 1.5 of review. After A, C1 and Q3. Parallel with B and D2.

**D1. Prototype routing on the official splits** (measurement only, scratch)
- Goal: confirm today's prototype gain with the official train split, and settle whether Laya adds anything on top.
- Method, as measured today: a label's prototype is the mean embedding of k example texts; a text goes to the nearest prototype; below a fitted floor it is out-of-scope.
- Data: CLINC150 "plus": prototypes from official train, floor and band FIT on official validation, TEST on the full test and on tier-1 550. Banking77: prototypes from 80% of train, FIT on the other 20%, TEST on the official test.
- Variants, fixed in advance: label names only; k = 5, 10, 20, all; the label name counted as one extra prototype (the wild card: today k=1 went from 74.4% to 83.5% and k=2 from 85.9% to 87.5% with it [M n=550]); prototypes shortlist 8 and Laya chooses, in label-index order.
- Pass: on the CLINC full test, k=10 reaches at least 90% overall and beats label-name routing by at least 10 points (paired, p below 0.01); out-of-scope false accepts 10% or less; three-way reaches 96% on answered at a coverage of at least 80%. On Banking77 the best prototype variant is no more than 1 point below label names, so the fit step can choose safely. Laya stays on the prototype path only if it adds at least 2 points (paired, p below 0.05).
- Kill: CLINC k=10 from official train below 88%. Then today's 92.6% depended on drawing examples from the test file; skip the prototype part of D2 and keep label names with three-way.
- Deciding run: embedding about 37,000 texts takes about 25 s on the M5 [E, from 5,500 in 3.4 s M]; Laya on 5,500 shortlists about 85 s [E, from 550 in 8.4 s M]; the rest is CPU. Peak under 3 GB [E].
- Effort: 4 agent-hours plus 1 of review. Unblocks D2. Parallel with everything.
- Record: nothing found on prototype or few-shot routing [R]. Today [M, three draws, n=550]: nearest label name 71.3%; k=5 90.9%; k=10 92.6% (range 92.0 to 93.1); k=20 93.2%; against the shipped route 103 gained and 12 lost; out-of-scope false accepts 9 of 100 against 20. Banking77 [M, 1,540 items x three draws]: label names 93.0 to 93.4%; k=10 92.0 to 92.3%; k=20 92.0 to 93.4%. The gate written in advance failed there. Literature: a fine-tuned RoBERTa reaches 89.1 on CLINC150 [R: abstract of arXiv 2608.20371; metric details not checked].

**D2. Router: prototypes, pinned embedder, fixed shortlist order, three-way**
- Files: `label_router.py`; the router tests inside `tests/test_decision_models_cpu.py` (only this package touches that file); one receipt file.
- Reuses: `LabelRetrievalChoice` (new optional `prototypes=`; `label_texts` stays the no-examples path), `fit_min_similarity` (returns floor and band), the profile dict and its JSON override, A.
- Changes for determinism: one text per embedder pass; the shortlist shown to Laya in label-index order instead of similarity order; the floor gets a band; the embedder backend goes into the fingerprint, so `fallback_to_gpu=True` quietly switching backend becomes a mismatch.
- Pass: reproduces D1. One text per call against one batch: 0 of 550 decisions differ (today 2 of 550 on the GPU embedder, 1 of 550 on the Neural Engine [M]). No-examples path with fixed order: within 1 point of 76.0% (75.6% in today's scratch test [M]) and three-way at least 89% on at least 68% answered (90.0% on 70.6% today, fitted on a lab dev set of 600 [M]). GPU against Neural Engine embedder flips are reported, not gated, because the profile names one backend (today 15 of 550, and 6 of 550 with fixed order [M]).
- Kill: fixed order plus one text per pass costs more than 2 points, or more than doubles routing latency. Then keep similarity order and rely on the backend pin.
- Deciding run: minutes on the M5; peak under 3 GB [E].
- M4 Pro: owed, no download needed (the embedder and Laya are cached there [M]). Minimum: tier-1 550 through the pinned path on both embedder backends, about 2 min, compared item by item with the M5 files.
- Effort: 6 agent-hours plus 1.5 of review. After A and D1.

**E1. Trained groundedness encoder: measure first** (scratch)
- Goal: decide whether a trained encoder is good enough to answer first. Candidate: LettuceDetect large, a ModernBERT-large token classifier trained on the RAGTruth train split, MIT licence, 1.59 GB, 4,096-token window [R].
- Runs with the reference implementation (transformers and torch on the M5's GPU; torch is already a project dependency, transformers goes in a scratch environment [M: code]). No port yet.
- Data: FIT threshold and band on the dev pool 612. TEST on tier-1 600. Out-of-domain: HaluEval question-answering and summarisation samples, 300 each, with the judge on the same 600 items for comparison.
- Pass, all of: (1) in domain, accuracy at the fitted threshold within 1 point of the judge's 84.8% and hallucination F1 at least 0.75 (published 0.792; judge 0.770 [M n=600]). (2) Replayed cascade (encoder answers outside its band, judge inside): accuracy on answered at least the judge's alone, with the judge called on 40% of items or fewer. (3) Out of domain: AUROC at least 0.80 and within 5 points of the judge's on the same items. (4) Identical scores on a repeat, 600 of 600.
- Kill: fails 1 or 2, no E2. Fails only 3: E2 ships behind a domain switch that is off by default.
- Deciding run: 600 items in an estimated 1 to 2 min (the repo's own ModernBERT-large GPU path did 600 RAGTruth items at 4,096 tokens in 40.7 s at 4.13 GB [R]); judge on the 600 out-of-domain items about 6 min. Peak 5 GB or less [E]. Downloads to the M5: 1.59 GB and 29 MB.
- Effort: 6 agent-hours plus 1 of review. Unblocks E2. Parallel with everything.
- Record: nothing on trained groundedness encoders [R]. Stretching Laya past 512 tokens was killed [R]. "Skip tiers without signal" was killed on its speed gate (1.09 times against a 1.25 bar) [R]. Laya on RAGTruth today: 385 of 600 against 390 for never reading, AUROC 0.680, 477 of 600 inputs cut at 512 tokens [M]. Published [R]: F1 79.2 (large) and 76.1 (base, 0.60 GB), against 63.4 for a GPT-4-turbo prompt and 83.9 for the best fine-tuned large model; 30 to 60 examples per second on a server GPU.

**E2. Encoder answers first, judge takes the uncertain band**
- Files: new `grounded_encoder.py` and its test; `calibration.py` (`DecisionCascadeScorer` accepts any scorer with a profile as its first tier and escalates on "uncertain"), after A; `pyproject.toml` and `Makefile` additions after C2.
- Reuses: `DecisionCascadeScorer.score_binary_cascade` (its margin becomes the profile's band). First a bounded test: load the checkpoint into the package's existing ModernBERT-large GPU path (`LayaMlxGpuBackend`) and compare 8 items with the reference (cosine at least 0.9998, same verdicts). If it does not map, keep the reference implementation behind an optional extra.
- Pass: reproduces E1; end to end at least 3 times the judge's 1.65 items per second [M] at equal or better accuracy on answered; 0 yes-to-no flips across the verified setups on the dev pool and tier-1; peak no more than the judge's plus 2 GB, or the two models load in turn.
- Kill: under 2 times the judge's speed at equal accuracy. A second model in memory is then not worth it; record the kill.
- Deciding run: about 40 min on the M5; up to 9 GB if both models are loaded [E].
- M4 Pro: CPU tests before and after; a 96-item run once the weights are there (1.59 GB).
- Effort: about 12 agent-hours plus 2 of review. After A, B and E1.

**F. Determinism check in `decision-models verify`, CLI wiring, and the cross-chip run**
- Files: `cli.py` (sole owner), `tests/test_decision_models_hw.py`, the 32 synthetic check items (synthetic only: the repo is public), one receipt file.
- Reuses: `_cmd_verify`, which today checks Kev at batch 1 against batched within 0.01 on sample items and Laya's compute plan, and has nothing for the judge [M: code]; the fingerprint helper from A.
- Adds: `verify --determinism [--backend ...] [--json]`. It prints the resolved fingerprint and which shipped profiles it matches; scores the 32 items twice (shuffled, and alone against batched) and requires identical scores; compares with the stored scores and reports the largest difference and any verdict changes; exits non-zero on a yes-to-no flip or a difference above twice the band. Half the items are longer than 512 tokens and half are built to sit near the decision line, because that is where today's flips were (7 of 8 on items over 512 tokens, all within 0.374 of the line [M]). Also: `score --profile`, the new backends, and the default backend if Q4 changes it (today `score` defaults to `kev-0.8b` [M: code]).
- What this check cannot see: 32 items miss a 1% flip rate two times in three. It is a smoke test for "has my setup drifted", not the evidence for the band. The evidence is the full paired runs in B, C and D.
- Cross-chip run (owed since the review; the runbook is `dec-owed.txt`):
  - Tier 0, no downloads: Laya on RAGTruth 600 and CLINC 550 on the Neural Engine and the GPU; routing 550 on both embedder backends; Kev on 1,150 items. About 5 min, under 4 GB [E]. Laya's Neural Engine build, the embedder and Kev's weights are cached on the M4 Pro [M].
  - Tier 1, needs the judge weights there (4.04 GB): the 96 items at the pinned shape under MLX 0.32.4 and 0.32.5, about 2 min each. Gate as B.6.
  - Tier 2, full: judge on the dev pool and tier-1 (about 13 min); reward model on 96 decisions (needs 3.46 GB).
  - Before any run on the M4 Pro: check memory and other heavy jobs as a separate step; at least 12 GB unused; MLX limit 8 GB for the judge at batch 1; one model at a time under the lock; at least 10 GiB free after downloads. Today that Mac has 12 GiB free and falling [M], so tiers 1 and 2 wait on Q9.
- Pass: the check passes on the M5 for every shipped profile; it fails, with a non-zero exit, when run on a deliberately wrong setup (batch 8, the other MLX version); tier 0 is run and recorded; tier 1 is run or deferred with a stated reason.
- Effort: 10 agent-hours plus 2 of review, plus 1 to 2 hours for the cross-chip runs. First cut after B (judge, Laya, Kev); extended after C2, D2, E2.
- Record: the two Macs run different MLX versions today (0.32.4 in the M4 Pro checkout, 0.32.5 on the M5) and the repo has no lock file [M]. Kev's prefix compression drifted by 0.004 to 0.010 and was switched off for the 0.8B model [R]. The judge's scores today were identical to a capture 44 commits earlier (250 of 250) [M], but nothing guards that.

**G1. Corrections (docs only, day 1)**
- Files: root `README.md`, `packages/fast-decision-models/README.md`, `CHANGELOG.md`, the optimizer skill text that quotes the same numbers, and the dead-ends registry (`packages/fast-shared/skills/apple-silicon-ml-optimizer/references/dead-ends-registry.md`).

| Where | It says | What the evidence says | Change to |
|---|---|---|---|
| Package README, line 87 | Judge gets 504 of 600 on RAGTruth | 487 today at batch 8; 485 and 487 in the record; 504 came from a probe run [M, R] | 487 of 600 (81.2%) at the raw cut; 84.8% with a fitted threshold |
| Package README, line 107 | Cascade is "2.65x faster than Kev-0.8B" | No receipt; only a changelog line in commit daba9cf [R] | Remove until measured |
| Same line | Cascade "0.6259 CLINC OOS F1" | 110 items, 91.8% passed to the second tier [R] | Say so, or remove |
| Same line | Cascade "0.0701 RAGTruth ECE" | Calibration improved while macro-F1 fell from 0.605 to 0.567 [R] | Say so, or remove |
| Package README and skill text | Judge scores 0.5640 on RewardBench-2 | 154 of 250 (61.6%) today, identical to the 11-28 capture [M] | 61.6% on tier-1; 70.2% on 1,102 unseen; 74.9% with two orders |
| Root README | Laya "4.37 ms/q, 228.6 q/s" | That is mixed-mode batch throughput; one short query on the Neural Engine takes 6.53 ms and a 512-token item about 42 ms [R] | Label it batch throughput; add single-query latency |
| Package README | No baseline row | Laya 385 and Kev 387 of 600 against 390 for never reading [M] | Add the never-reading row |

- Also add today's kills to the dead-ends registry so nobody retries them: fp32 output head; 9B judge; unquantised 4B judge; per-task thresholds; fixed shortlist order as an accuracy lever (75.6% against 76.0%: neutral); prototypes as a universal gain (Banking77).
- Pass: the implementer re-derives each number before editing; every changed number carries its n and a receipt path; `make guard` and `make leak-check` pass. Effort: 2 agent-hours plus half an hour of review. No GPU. A closing docs pass (about 2 hours) updates the READMEs once the code packages have receipts.

**G2. Narrowing** (after Q4)
- Laya comes off groundedness and preference in the docs, benchmark wiring and CLI help. It keeps: (1) choosing among the top 8 labels when there are no examples, where it adds 6.5 points over the nearest label name (79.6% against 73.1%, n=450, p 0.0009 [M]); (2) being the exactness reference: on the Neural Engine every score was bit-identical across runs, batch shapes and two days (1,550 of 1,550 [M]). Proposed use to test in H: short typed decisions from the owner's own workflow, where its card reports 0.766 overall and 0.857 on yes/no on its own test [R].
- Kev comes off groundedness and intent routing (387 of 600 against 390; it says "grounded" 97.2% of the time; AUROC 0.606 [M]; 360 of 550 intents against Laya's 418 [R: lab]). It keeps the one thing it is built for, many questions over one long shared document, where its prefix cache is 2.39 times faster warm [R]. Its accuracy there is unproven here: its own card reports 0.83 to 0.85 on trained task families and 0.59 to 0.65 held out [R]. H decides whether it is more than experimental. Kev-4B has never been measured for accuracy in this repo [R].
- Cascade: `DecisionCascadeScorer` stays in the code (E2 reuses it). The Laya to Kev to judge wiring in `scripts/benchmark_outcomes.py` is labelled experimental. Reason: its first tier has no signal on that task, and the default threshold passes on only 2.4% of items (13 of 550), with 5 items within 0.01 of it [R].
- Mixed Neural Engine + GPU mode (`LayaHeteroEngine`): documented as throughput-only. Which processor scores an item depends on thread timing; 35 of 1,550 scores changed between two runs (0 verdict flips of 1,250) and the two processors disagree on 5.2 to 7.3% of verdicts [M]. Verdicts require one pinned backend.
- Files: `scripts/benchmark_outcomes.py` (labels and the cascade's first-tier mode). No change to `laya_*.py` or `kev_mlx.py`.
- Pass: Laya's Neural Engine scores on the 1,550 items are bit-identical before and after; `make test-cpu` on both chips. Effort: 3 agent-hours plus 1 of review.

**H. In-domain evaluation set from the owner's own decisions**
- Why: everything above is public-benchmark evidence. The only in-domain evidence in the record is a 48-item review pilot (Laya 22, a word-frequency baseline 39, a general model 42, of 48) and a 12-item queue [R]. That is too small (plus or minus 14 points) and it went against the small scorer.
- What the owner supplies, for each task he actually wants decided. Form: JSONL, one decision per line, kept outside the repo, found through an environment variable. Each row says whether he decided it himself or it was inferred; only the first kind is scored.

| Task | Fields | Minimum: tells useful from not useful (plus or minus 7 points) | Good: ranks methods 4 points apart |
|---|---|---|---|
| Grounded? | id, source text, claim or answer, yes/no | 200 rows, at least 60 "no" | 600 rows, at least 150 "no" |
| Which is best? | id, prompt, 2 to 4 candidates, chosen index | 200 | 500 |
| Which label? | the label list with a one-line description each; id, text, label or "none" | 10 examples per label, plus 5 test rows per label and 100 "none" | 20 per label, plus 10 test per label and 200 "none" |

- H1 (3 hours, no owner data): loader and runner under `scripts/`, reusing the `outcome_eval/decisions.py` evaluators and the profile fit from A; half fit, half test, split by source document so no document is on both sides; a synthetic fixture for tests.
- H2: the owner supplies rows. H3 (3 hours): fit on the fit half, one test run per task, report against the Q1 bars and the never-reading baselines (majority label, shortest answer, nearest label name).
- Kill, per task: within 3 points of the never-reading baseline. That task is then listed as not supported.
- Deciding run: minutes of M5 time per 200 rows (judge 1.65 items per second, reward model 2.24 decisions per second [M]).
- Owner time: about 2 to 3 hours to label 200 rows if they are not already decided somewhere [E].

### 3.4 Not now

| Idea | Why not now |
|---|---|
| A trained reranker (for example Qwen3-Reranker-0.6B, Apache-2.0, 1.2 GB [R]) | The only reranking test has 175 queries, which is plus or minus 6 points. The judge's gain there is 1 to 2 points for 664 s per 1,572 candidates, and its gate value 0.04 equals the test set's own median margin, so it was fitted on the test [R]. Build a set of 500 or more queries first. |
| Reward model plus one judge pass | 82.5% against 80.1% (38 gained, 12 lost, p 0.0003 [M n=1,102, mix fitted on tier-1]) for about 3 times the time [E]. Revisit after C2 as "judge on the uncertain band only". |
| The 4B reward model (8.06 GB, Apache-2.0 [R]) | Published gains are mostly on factuality (+11.5) and focus (+8) [R]. 2.3 times the download, and it needs quantising to sit beside other models. Revisit if H shows factuality is the main use. |
| Bit-identical scores across chips | Turning off the M5-only prefill path costs 15% (66.9 s against 58.4 s, n=96 [M]) with no evidence it gives equality; with fp32 state and that path off, batch 8 and batch 1 still differ [M]. The band handles it. |
| Fine-tuning Laya or Kev, or training our own classifier | No in-domain data yet (H). |
| Merging the two prefix-tree copies | No accuracy or determinism gain. The package copy exists because a test requires it to import with the standard library alone (`test_prefix_tree_stdlib_only_import_cpu`), and importing the shared package pulls in heavy modules; the copies differ in about 149 lines [M: code]. Do it only if Kev stays and someone is already in that file; a drift test is the safer first step. |
| 9B judge, unquantised judge, fp32 output head, per-task thresholds, position prior | Killed by measurement today or in the lab [M, R]. |


## 4. Sequencing

First slice, day 1:
- A then B on groundedness. This proves the profile mechanism end to end on one task: fit on 612, test on 600, confirm on about 1,488 fresh items, two MLX versions, three-way verdicts with a fingerprint. Groundedness is the proof task because every number it needs is already measured and it needs no new weights.
- C1 alongside, in scratch. The reward model is the largest verified gain (+10 points); it gets its go or no-go the same day.
- G1 alongside (docs).
- A and B can start on the recommended answers to Q1, Q2, Q5 and Q7, because band width and mismatch behaviour are profile values, not code.
- M5 time on day 1: about 2.4 hours under the lock, one job at a time. The lock is shared with other sessions.

Day 2 to 3: C2 (if C1 passes and Q3 is yes), F first cut (judge, Laya, Kev), cross-chip tier 0.

Rest of the week: D1 then D2; E1 then E2; B2; G2; F extended to the new backends; cross-chip tiers 1 and 2 once Q9 is settled; closing docs pass.

Depends on the owner supplying data: H2 and H3, the final keep-or-experimental call on Laya and Kev, and the "useful" verdict per task on his own decisions.

Lanes:
- Package files: A, then B, C2 and D2 side by side (different files), then B2, E2, F.
- Scratch only, any time: C1, D1, E1, H1.
- Docs: G1 on day 1, G2 after Q4, closing pass last.


## 5. Owner decisions

Each question lists the recommendation first.

**Q1. What counts as "useful" for each task?** (gates A and B)
- Recommended: grounded, at least 86% right when it answers, answering at least 85% (today 81.2% answering everything; never reading scores 65%). Best answer, at least 78% overall and at least 90% when it answers at least 65% (today 70.2%; chance 25%). Label with examples, at least 90% (today 76.0% without examples). Label from names only, at least 89% when it answers at least 68%. Reranking, no bar (parked).
- Stricter: grounded 89 to 91% while answering 70 to 80% (measured 89.0% at 80% and 91.2% at 70% [M n=600]); best answer 92.9% while answering 68% [M n=1,102].
- No "uncertain" at all: grounded 84.8%, best answer 80.1%, labels 92.6% [M], and no protection against flips between setups.

**Q2. How much "uncertain" will you accept so that verdicts never flip?** (gates A and B)
- Recommended: the noise band only. About 8 to 12% of groundedness items (7.8 to 12.5% across the bands tried [M n=600]), about 3% of routing items (18 of 550 sit within 0.005 of the floor [M]); preference to be measured in C1.
- More: add a confidence margin on top. Groundedness 20 to 30% uncertain for 89 to 91%; preference 32% uncertain for 92.9% [M].
- None: everything answered. Measured flips without a band: 1.3% between batch sizes (8 of 600), 1 to 2% between MLX versions (1 or 2 of 96), 2.7% between embedder backends (15 of 550) [M].

**Q3. May new model weights be added?** (gates C2 and E2)
- Recommended: yes to the 1.7B reward model. 3.46 GB, Apache-2.0 [R]; 4.0 GB of memory; 2.24 decisions per second, twice the judge; 70.2% to 80.1% [M n=1,102]. It needs `mlx-lm` as an optional extra. Build cost about 12 agent-hours (C1 and C2).
- Smaller: the 0.6B reward model. 1.21 GB, Apache-2.0 [R]; 1.8 GB of memory; 6.27 decisions per second; 71.3% alone, which is below the two-order judge; 78.1% with one judge pass added [M n=1,102].
- None: the judge with two-order averaging. 74.9% at 0.53 decisions per second [M]. Candidate order still matters to the judge: with one order, 36.6% of answers change when the order changes [M]; how much two orders reduce that was not measured.
- Later, separately: the groundedness encoder (1.59 GB, MIT [R]), only after E1 has measured it.

**Q4. Do the small scorers stay in the package?** (gates G2 and F's default backend)
- Recommended: keep both, relabelled. Laya is the label chooser and the exactness reference. Kev is experimental until H. Neither is a default for groundedness or preference, and the CLI's default backend moves off `kev-0.8b`.
- Keep Laya, drop Kev: saves about 1.5 GB of weights and the package's largest source file (2,546 of 9,595 lines) [M]; loses a shared-prefix scorer nobody has measured on in-domain data.
- Leave as is: a new user lands by default on a scorer that reads 600 items and gets 387 right, against 390 for not reading [M].

**Q5. Does MLX get pinned?** (gates B)
- Recommended: record the MLX version in every profile and return "uncertain" on a version that has not been verified; leave the repo at `mlx>=0.32.4`. The two Macs differ today (0.32.4 and 0.32.5) and there is no lock file [M].
- Hard pin `mlx==0.32.5` for the whole repo: the strongest option, but every package moves together and each upgrade needs a refit before use.
- No pin: 1 to 2% of verdicts can change on an upgrade (judge 2 of 96 at batch 8 and 1 of 96 at batch 1; Kev 8 of 600 and 4 of 550 [M]).

**Q6. Does two-order averaging become the judge's default on preference?** (gates B2)
- Recommended: yes wherever the judge still answers preference. 70.2% to 74.9% (macro 61.0% to 67.4%) for half the speed [M n=1,102]. If Q3 is yes this is only the fallback path.
- Keep it opt-in, as it is now.
- Take the judge off preference entirely once the reward model lands.

**Q7. What should happen when the setup does not match the profile?** (gates A)
- Recommended: return "uncertain" with the reason and the one command that refits (about 7 minutes for the judge [E]).
- Answer anyway, tagged "unverified".
- Raise an error.

**Q8. Which decisions do you actually want this to make, and will you supply labelled examples?** (gates H)
- Recommended: one task first, the one used most, at the minimum size (200 rows).
- All three tasks at the "good" size (about 500 to 600 each).
- None: the README then says "validated on public benchmarks only".

**Q9. Disk on the M4 Pro for the cross-chip runs** (gates F tiers 1 and 2)
- Recommended: run tier 0 now (no downloads, about 5 minutes) and tier 1 after disk is freed. Tier 1 needs 4.04 GB; that Mac has 12 GiB free and falling [M].
- Download now: 7.5 GB for the judge and the reward model.
- Skip model runs on the M4 Pro: profiles ship as M5-verified and return "uncertain" on other chips.


## 6. Risks, and what would change the plan

- Contamination of the reward model. RewardBench-2 was public four weeks before the model upload, and the paper's overlap filter does not name it [R]. C1 tests this three ways. If it fails, preference falls back to the two-order judge (74.9%) and the rest of the plan is unchanged.
- Single-dataset results. Prototypes gained 16.5 points on CLINC and nothing on Banking77 [M]. So prototypes are never the default without the fit step showing a gain on the user's own validation rows. The same caution applies to the groundedness threshold: the two cross-fit folds chose -0.874 and -1.249 [M], so a threshold belongs to its data. E1's out-of-domain check and H cover this.
- The M4 Pro is unmeasured. Every cross-chip statement here is an estimate until F runs. The M5-only prefill path and the memory-dependent state rule mean scores will differ. If the difference exceeds twice the band, profiles become chip-specific, at the cost of one fit run per chip (about 7 minutes).
- The reward model's weak subsets: 50% on precise instruction-following (n=30) and 64% on maths (n=53) [M]. If the owner's main use is checking that an answer followed instructions, this model is not the tool. Inputs that are not chat-style prompt and response are outside what it was trained on [E].
- A consumer for "uncertain". Three-way only helps if the caller does something with "uncertain" (human review, a slower model, or skip). Nothing in the repo consumes a three-way verdict today: the benchmark script scores two-way, and the only band in use is the rerank fusion's fixed 0.30 to 0.70 band, which was never fitted [M: code]. If nothing will consume it, ship the pinned call shape and the fitted threshold only: 0 flips on a pinned setup, 1 to 2% across setups.
- The public repo's leak rule. Tracked files carry no home or lab paths, host names, session ids or other-project names; `make leak-check LEAK_REV=<commit>` and `make guard` run on every commit. Profiles and receipts carry dataset names and digests only. The in-domain rows never enter the repo.
- Both chips before landing. Every source change is tested on both chips against the pre-change commit. An M5-only comparison missed two M4 Pro regressions on 11-28 [R].
- Shared resources. The M5 lock is shared with other sessions; the plan needs 4 to 5 hours of it [E]. The M4 Pro's free disk fell from 15 to 12 GiB while this plan was being written [M].
- Engine drift. The judge depends on fast-qwen3; a change there can move its scores. F's check catches that once it is part of the hardware test run.
- New dependencies. `mlx-lm` (and transformers with torch for the encoder's reference path) add version drift; their versions go into the fingerprint.


## 7. Checks made for this plan today, and files

- No model was run and the M5 was not used for the plan. Checks were code reads, small local listings, and anonymous metadata lookups on the model hub (sizes, licences, dates, split sizes), plus one read of the reward model's paper.
- Not verified, and marked [E] above: the size of the RAGTruth fresh remainder; the encoder's speed on the M5; how many usable rows one Arena shard holds; whether the encoder's weights map onto the package's existing ModernBERT path; a second post-release preference set found by search (Personalized RewardBench, April 2026) has no dataset link I could confirm.
