# Direct R128 CPU search

**Keep the existing scoring pass.** Skipping it raised measured throughput by 8–15% on the original 100K index. Both Macs reproduced five searches that lost an exact neighbor and three that gained one across ten 100K indexes. The shortcut failed the zero-loss criterion for an opt-in top-ten mode.

## What changed

The experiment overrides the scanner only in the benchmark process. Stock PQ4D with grouped9 refinement keeps 176 integer candidates, rescores their compressed codes in FP32 and refines 128. The shortcut refines the first 128 integer candidates directly. Both use the same pack, query API and final scorer. No change to production, Metal, filters or defaults.

## Timing on 100,000 passages

The [M4 Pro](m4pro-paired.json) and [M5](m5-paired.json) ran four CPU threads with headroom on published revision `593cbd33`. MS MARCO Cohere embeddings have 1,024 dimensions. Unfiltered searches requested ten results with a floor of −1. Each arm recovered 9,981/10,000 exact neighbors with identical IDs and scores on 1,000 queries at both widths. These tests measure vector agreement, not human relevance.

| Mac | Queries per call | Stock → direct µs/query | Paired throughput | Call p99 µs, stock → direct | Standard harness |
|---|---:|---:|---:|---:|---:|
| M4 Pro | 1 | 287.6 → 251.3 | 1.148× | 372 → 327 | 1.163× |
| M4 Pro | 16 | 131.2 → 120.5 | 1.098× | 2,483 → 2,287 | 1.087× |
| M5 | 1 | 254.3 → 225.7 | 1.137× | 329 → 280 | 1.136× |
| M5 | 16 | 117.8 → 109.3 | 1.080× | 2,524 → 1,845 | 1.078× |

Each timed pass used the first 512 queries with the handle open. ABBA then BAAB twice produced eight pairs per cell. The table shows median costs and median paired ratios. Direct won 8/8 in every cell. Call percentiles cover 4,096 single calls or 256 batch calls per arm. The last column uses four additional paired ABBA repetitions from the vpack peer harness. All cells cleared 1.05×, seven wins and at most 5% p99 growth.

Separate worker jobs measured whole-process peak physical footprint including index construction. M4 Pro went from [796.75](m4pro-stock.json) to [786.63 MiB](m4pro-direct.json) and M5 from [779.48](m5-stock.json) to [779.64 MiB](m5-direct.json), within the 2% limit. All packs occupied 142,405,572 bytes. All jobs reported zero swap growth.

## Why the shortcut failed

- **Held-out similarity queries.** We used rows 400,000–499,999 of the million-passage fixture as the index and 700,000–700,999 as queries. A separate exhaustive FP64 cosine calculation supplied ground truth. On [M4 Pro](m4pro-replica.json) and [M5](m5-replica.json), stock recovered 9,990/10,000 neighbors and direct recovered 9,989. Both widths missed the same tenth result on query 154 (zero-based).
- **Replay.** Resource 88397 ranked 133rd in the integer scan. FP32 rescoring raised it to 126th and final refinement to tenth. Direct discarded it before refinement. With a diagnostic floor of 0.376 chosen after observing this miss, stock returned ten and direct nine. The default 0.55 hid the difference. The [M4 Pro](m4pro-trace.json) and [M5](m5-trace.json) traces also record 64 fixed-seed samples with identical lists (638/640 exact hits per arm), three invalid inputs yielding empty lists and 16 random negatives with no hits at 0.55.
- **Ordinary search queries.** We repeated the 1,000 development queries on ten independent 100K indexes, in batches of 16 with a final eight. This tests 10,000 query/index combinations, not a merged million-passage search. On [both](m4pro-slices.json) [Macs](m5-slices.json), 9,992 ordered lists matched. Exact scoring on the eight disagreements found five losses and three gains of one hit each. Applying 0.55 left no differences. These slices overlap previous checks and reuse the queries, so do not add the counts together.

## Reproduce

Use the cached `msmarco_cohere_v3_100k_dev1k_v1` and `vc72_msmarco_cohere_1m` fixtures under `$HOME/.cache/fast-silicon`. From the repository root, run [submit.sh](submit.sh) with the chip and one of `paired`, `stock`, `direct`, `replica`, `trace` or `slices`. Run each mode separately on each chip. Collect each completed job under a fresh label to preserve these results.

```sh
sh scratch/vpack_r128/submit.sh 'M4 Pro' paired
.venv/bin/python scratch/vpack_stable_topk/collect.py "$JOB_ID" ../vpack_r128/replay-m4pro-paired
```

The [probe](check.py) checks native dispatch and records ordered outputs as hashes, with full IDs and scores for the held-out disagreement. The trace asserts that stock recovers the exact tenth neighbor. A future optimization should retain this case and test on new data before integration.
