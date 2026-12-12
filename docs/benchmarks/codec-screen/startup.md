# Qwen4 startup investigation

**Keep Qwen4 inference paused on the tested configurations.** The first new M5 page-outs appeared while the loader was turning checkpoint tensors into resident weights. The tokenizer, mapped table setup and initial shard opening had already completed without page-outs. The [phase records](startup.json) include the two stopped loads, the bounded read and two controls. A failed load supplies a lower bound on resource use up to that point. It cannot establish a successful fit in any bucket.

## What happened on the M5

The probes used the same native oQ3e snapshot, isolated processes, a 24 GiB host, strict scheduling and no generation. The host reported 16 KiB pages. Every probe finished with unchanged swap usage and no new swap-outs.

| Probe | First failed boundary | Host page-outs | Interpretation |
|---|---|---:|---|
| Initial idle control | None | 0 | One scheduler sample reported unrelated CPU activity. Treat the control as noisy. |
| Native load | After layer 18 | 213 | About 9.28 GB of active MLX allocations. Stopped before the remaining layers. |
| Bounded positional reads | None | 0 | Requested 9 GiB without creating MLX weights. Process disk reads increased by only 406 MB. Most bytes were already cached. |
| Lazy readers with file caching disabled | After layer 17 | 4 | About 8.93 GB active. Three new shard descriptors accepted the setting. Stopped before completing the load. |
| Idle control with host monitor | None | 0 | All 48 wired-memory samples were available. Peak 2,029,420,544 bytes. No recorded contention. |

The first failing native interval ended with 21,458 free pages, about 335 MiB. The file-cache experiment reached 17,312 free pages, about 271 MiB. Both crossed the host's low-free-memory region while wired memory rose. The loading process recorded no additional disk writes between the initial and failed samples. The counters cover all processes and do not identify the owner of the pages written out.

**The cache change failed its acceptance test.** The second load began with fewer free pages and a warm cache. It read only 4,952,064 bytes from disk before stopping, compared with 9,280,495,616 in the first load. Different initial conditions and stop points prevent a causal comparison of 213 and 4. The read control does not rule out cold file I/O. Avoid inferring a particular layer defect, a speedup or a reduction in memory pressure from these counts.

The M4 Pro remained externally busy above the scheduler's quiet threshold. I cancelled the queued control before launch. Its earlier [load failures](diagnosis.md) stand. The two M5 loads had zero reported contended ticks and each correctly returned failure. Continuous parent sampling was added after the loads and verified on the last control only.

## Follow-up controls on 12 December 2026

**The M5 passed the idle checks. The model load remains blocked.** The [control results and receipt hashes](startup-control.json) cover the same oQ3e snapshot as the earlier failures. The first idle control had 7.51 GiB free. A separate cache sample recorded background indexing, so we checked both measurements together at `672686d1`.

| Integrated control | Observed |
|---|---:|
| Scheduler estimate at launch | 19.916 GiB available |
| Free pages immediately after sampling | 4.187 GiB |
| File-backed pages | 14.680 GiB |
| Checkpoint pages already resident in shards 3–5 | 8.945 GiB |
| Recorded process disk reads and writes during sampling | 0 bytes |
| Phase checks through close | 69 passed |
| Wired-memory samples | 51 available, 0 missing |
| Contended scheduler ticks | 0 of 6 |
| New page-outs, swap-outs and swap growth | 0 |

The scheduler includes memory that the operating system may reclaim. Free pages measure memory available without reclaiming anything. Both controls finished without loading weights. The historical native model used 15.535 GiB of active MLX allocations after loading. Even the packed expert codes alone require 11.25 GiB for 32,212,254,720 values at three bits each. Another identical load would require substantial reclamation.

Two earlier loads began with 15.55 and 16.33 GiB free and still recorded 109 and 125 page-outs. More free memory alone cannot establish safe startup. The host counters do not reveal which process wrote the pages. The M4 Pro remained externally busy. No new model load, inference or batch measurement took place.

## Independent work from recent sessions

| Source | Applied here | Limit |
|---|---|---|
| Host memory changes in `7cee940c` and scenario monitor in `4dd60905` | Reused the Mach wired-byte field and its test. The parent samples every 250 ms and preserves byte counts, failed samples and the 78% limit. The child checks phase counters and device headroom. | Sampled peaks can miss shorter spikes. Check cumulative page-outs and swap-outs separately. |
| Scenario controls at `4dd60905` | Verified the [exact-argument check](actions.md) against both call and no-call examples. | The integrated runner enforces separate workload and codec manifests. Each mode keeps its own case identifiers. |
| BF16 routing changes at `9db96ef5` and `0ecc3baa` | Checked the fast-path conditions. This screen explicitly used FP32 routing with prefix reuse disabled. | The BF16-only path cannot explain this batch discrepancy. The gateway's request count cannot establish active batch width. |
| Gateway reservation and restart work | Retain reservations through child exit in future serving tests. | Gemma restart evidence cannot clear a cold Qwen4 load. No changes were made to the shared daemon. |

## Measuring the cache at startup

Use `--sample-residency` on both the control and startup probes. The diagnostic checks each checkpoint shard in 64 MiB read-only windows with `mincore`. It records resident pages without reading tensor contents and checks pressure after each shard. A missing measurement, empty shard, changed snapshot or pressure failure stops the probe. The sample is optional and does not affect serving or timed benchmark paths.

Compare the free, speculative, wired and file-backed pages at the end of sampling, along with each shard’s resident page count and the checkpoint fingerprint. Resident checkpoint pages overlap file-backed memory. Adding them to free or reclaimable memory can double count the same pages. A passing control alone cannot establish safe loading.

## Next experiment

Use the [diagnostic](../../../scripts/qwen4_diagnose.py) through `fast-worker run --profile bench --quiesce strict` with the normal per-host memory limits and a fresh output path. Run `--probe control` before `--probe startup`. Use `--probe read` to isolate positional reads and `--nocache` only on a dedicated startup experiment. Record initial free, speculative and file-backed pages and actual disk reads. Compare matched cache conditions on an idle host with additional free space, without clearing other applications' caches. Hold checkpoint residency and initial headroom as close as possible across trials. One testable factor is whether the worker has just unpacked a source bundle or is running an identical pre-staged copy. Record hashes and process write counters to distinguish setup writes from loader writes. Stop on the first failure. Preserve the original checkpoint, device and scoring policy.

Startup occurs before any batch is admitted. The same failure blocks B=1, intermediate sizes and larger batches on that path. Only after a clean load through close should a separate one-slot generation check exercise the cache, recurrent state and exact tool decisions. Qwen4 still cannot admit B=16. Test that width on supported engines separately. The normal service requirements and both independent decisions in the [original screen](README.md) remain in force.
