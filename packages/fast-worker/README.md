# fast-worker

Zero-dependency, hardware-aware multi-machine job queue for [`Full Silicon`](https://github.com/mikewolfd/full-silicon). Manages separate GPU, CPU, and ANE queues across 1-to-N Apple Silicon (`M4` / `M5+`) and Linux (`x86_64` / `ARM64`) machines with active sub-2ms host burden & Row-61 quiescence monitoring, verified OS core-tier placement, dynamic per-job/queue/node knobs, bounded HTTP workspace bundle sync, and non-blocking compatibility with legacy `fcntl.flock` GPU lockfiles.

Runs 100% locally over loopback or LAN/Tailscale/SSH-tunnels using Python 3.12+ stdlib only (`sqlite3` WAL, `ThreadingHTTPServer`, `urllib.request`, `ctypes`, `fcntl`, `tarfile`)—zero external broker daemons, zero `mlx`, zero `numpy`, and `< 10 ms` bare import latency.

## Requirements

- **Supported:** Python 3.12+ on macOS Apple Silicon (`M1–M5+`, verified on 48 GB M4 Pro macOS 26.6 and 24 GB Base M5) and Linux (`x86_64` / `ARM64`, MLX-free).
- **Runtime dependencies:** None (pure Python stdlib).

## Quickstart

### Single-machine zero-config

On a single Mac or Linux host, `fast-worker run` and `fast-worker submit` automatically start a local loopback daemon (race-safe via `bootstrap.lock`, `0600` bearer token, SQLite WAL under `$XDG_STATE_HOME/fast-worker` or `$HOME/.local/state/fast-worker`):

```bash
# Install editable (works on both Apple Silicon macOS and MLX-free Linux)
pip install -e packages/fast-worker
# Or inside the full-silicon workspace:
uv sync --extra dev

# Strict Row-61 benchmark (drains/pauses CPU jobs, verifies 0 external contenders & AGX < 5%)
fast-worker run --profile bench --quiesce strict --est-sec 120 --label "medium-2m" -- make bench-medium-2m

# Standard GPU job (coexec_cpu_during_gpu_decode=0 by default; non-blocking legacy flock interop)
fast-worker run --profile gpu --est-sec 300 -- .venv/bin/python scripts/bench_suite.py

# Core- and UMA-budgeted CPU job (never waits on the GPU lock; auto-injects OMP/OPENBLAS/MKL thread caps)
fast-worker run --profile cpu --cpu-cores 2 --pausable -- .venv/bin/python -m pytest -q packages/fast-worker/tests

# Strictly read-only inspection (never auto-starts a daemon or writes files)
fast-worker status --why                # Shows ETAs, overruns, live last_log_line, & external flock PID/cmd
fast-worker nodes
fast-worker queues

# Multi-agent async workflows (idempotent submit, attach/wait, receipts, and state GC)
fast-worker submit --profile gpu --tag sweep-1 --dedupe-key m4-sweep-1 -- .venv/bin/python scripts/stage0_probe.py
fast-worker wait --tag sweep-1 --json   # Attach to queued/running jobs, return exit code + Row-61 receipts
fast-worker gc --older-than 7d          # Prune old terminal jobs, logs, and orphaned bundles

# Live knob tuning without restarting daemons
fast-worker tune <job_id> --priority -5 --est-sec 30
fast-worker queues set cpu --max-concurrent 4 --coexec-cpu-during-gpu-prefill 2
fast-worker nodes set <node_id> --drain --min-free-swap-mb 1024
```

### Multi-machine lab mode (M4 Pro + Base M5 + Linux)

Non-loopback binds are fail-closed and require a bearer token via `--token-file` or `FAST_WORKER_TOKEN` (CLI rejects `--token` on argv before `--` so `ps aux` never leaks secrets):

```bash
# Primary host: coordinator + embedded local worker agent
fast-worker up \
  --bind <lan-or-tailscale-ip>:7842 \
  --token-file "$HOME/.config/fast-worker/token" \
  --evict-server http://127.0.0.1:8080

# Remote worker (e.g., Base M5 or Linux x86_64): pull-only agent survives sleep & Wi-Fi changes
fast-worker agent \
  --coordinator http://<coord-ip>:7842 \
  --token-file "$HOME/.config/fast-worker/token" \
  --base-repo-dir "$HOME/Work/full-silicon" \
  --tag m5-base

# Submit to a specific remote hardware tier with preflight check, bundle sync (+ APFS CoW overlay & --include for scratch/), & artifacts
fast-worker run \
  --url http://<coord-ip>:7842 \
  --token-file "$HOME/.config/fast-worker/token" \
  --profile gpu --require has_nax=true --sync bundle --cow-overlay \
  --include scratch/my_probe \
  --preflight "test -f scratch/my_probe/run.py" \
  --artifact "out/*.json" --artifact-out ./remote_out \
  -- .venv/bin/python scratch/my_probe/run.py

# Generate OS service units (macOS launchd with ProcessType=Interactive, or rootless systemd --user)
fast-worker install-service --role agent --print --coordinator http://<coord-ip>:7842 --token-file "$HOME/.config/fast-worker/token"
```

> **macOS 15+ Local Network Privacy note:** User `LaunchAgents` running raw Python binaries can be blocked by macOS Local Network Privacy (`Errno 65: No route to host`) when targeting RFC1918/LAN `.local` coordinators. For unattended remote Macs, connect over **Tailscale** (recommended), install as a system `/Library/LaunchDaemons/` unit (`UserName` set to your user), or run `fast-worker agent` inside an attributed Terminal/`tmux` session.

## Profiles & Dynamic Knobs

All per-job, per-queue, and per-node knobs are persisted in SQLite WAL and adjustable at submit time or live at runtime:

| Profile | Queue | `workload_class` | `quiesce` | `core_tier` | `mem_gb` / `min_free_mem_gb` | Default Behavior |
| --- | --- | --- | --- | --- | --- | --- |
| **`bench`** | `gpu` | `gpu_decode` | `headroom` | `perf` | `8.0` / `6.0` | Reserves the GPU slot and checks measured idle CPU capacity against the requested cores and threads. Enables DVFS prewarm. |
| **`gpu`** | `gpu` | `gpu_decode` | `soft` | `perf` | `6.0` / `4.0` | Exclusive GPU slot + non-blocking legacy `flock`; blocks new CPU/mem-heavy admissions during `gpu_decode`/`gpu_train` (`coexec_cpu_during_gpu_decode=0`), allows bounded `demotable` CPU overlap during `gpu_prefill` (demoted PGID-wide via `taskpolicy -b/-B -p`). |
| **`express`** | `gpu` | `gpu_decode` | `none` | `perf` | `4.0` / `2.0` | Short GPU unit tests (`est_sec=20s`, hard `60s` wall timeout) that jump ahead via SJF without camping on the GPU. |
| **`cpu`** | `cpu` | `cpu_compute` | `none` | `auto` | `2.0` / `2.0` | Concurrent core- & UMA-budgeted pool (zero GPU lock); auto-injects `OMP`/`OPENBLAS`/`VECLIB`/`MKL`/`NUMEXPR_NUM_THREADS`; `demotable=True` by default, opt-in `--pausable`. |
| **`mem-heavy`** | `mem` | `mem_heavy` | `none` | `auto` | `6.0` / `2.0` | Memory-heavy CPU builds (e.g., Lean 4 / C++): `max_concurrent=1`, zero GPU lock, `min_free_swap_mb=2048`, blocked during GPU decode / strict bench. |
| **`ane`** | `ane` | `ane_light` | `none` | `auto` | `1.0` / `2.0` | Lightweight ANE jobs (`<= 1 GiB`) may co-run alongside non-bench GPU jobs while node UMA stays `<= 0.78 * host_mem_gb`. |

- **Scheduling (`BoPFAgedSJFPolicy`):** Non-clamping hyperbolic aging `max(1.0, est_sec) / (1 + waited / aging_half_life_sec)` prevents the FIFO collapse caused by `max(0, est - α·wait)`. Persisted per-job `jumps_suffered` (incremented strictly for same-queue, eligible waiters on the claiming node) guarantees anti-starvation promotion at `max_jumps` (default `4`) or `max_wait_sec`—including cross-priority promotion from `priority >= 1` into `0` while keeping urgent `priority < 0` able to preempt. Omitted `--est-sec` auto-calibrates from rolling median `(label, chip_family)` history in SQLite, and default wall-clock overrun caps (`max(3*est_sec, est_sec+600)`, opt-out via `--unbounded`) plus optional `--stall-timeout-sec` catch runaway or hung jobs early.
- **DAG chaining, preflight & retries:** Chain stages natively with `--depends-on <job_id>` and `--on-dep-fail cancel|run`, fail fast outside GPU/ANE locks via `--preflight "<cmd>"`, deduplicate retries with `--dedupe-key`, and auto-discover cached Hugging Face / local weights on boot for `--prefer has_weights=...`. Default `node_id` uses an opaque leak-safe chip slug (`m4pro-48g-<short-hash>`) unless `--node-id` is set explicitly. Leases use monotonic `fencing_token`s (`409 FencingAbortError` immediately kills stale woken process groups), and `retry_on_lease_loss` defaults to `False`.

For a four-thread benchmark, use `fast-worker run --profile bench --cpu-cores 4 -- COMMAND`. A background process using one core can coexist with the benchmark when four cores of capacity are available. For CPU-only work that can share the machine with other CPU jobs, use `--profile cpu --quiesce headroom --cpu-cores 4`. The worker accounts for outstanding claims and checks pressure and co-execution limits. See `status --why` for the reason a job is waiting.

To investigate an unusual result, repeat the benchmark with `--quiesce strict`. This reserves the node and checks for external contenders. Headroom runs record launch CPU utilization and are ineligible for a quiet-host Row-61 receipt.

## Active Burden Monitoring, Placement & Legacy Interop

- **Sub-2ms Zero-Sudo Telemetry (`fast_worker.telemetry`):**
  - **macOS:** `ctypes` `sysctlbyname("vm.swapusage")` (`~0.025 ms`), Mach `host_statistics64`, `libproc.proc_listpgrppids` & `proc_pid_rusage(RUSAGE_INFO_V4)`, `NSProcessInfo.thermalState`, IOKit `AGXAccelerator.PerformanceStatistics`, and driver-filtered `libIOReport` (`GPUPH`, `GPU_CLTM`, `GPU Energy`).
  - **Linux:** Pure `/proc/meminfo`, `/proc/stat`, `/proc/<pid>/status`, cgroup v2/v1 CPU quota detection, and optional `nvidia-smi`.
  - **6-state burden machine:** `idle`, `busy_managed`, `reserving_strict`, `contended_external`, `pressured` (soft backpressure blocks `priority >= 0`, CPU, and strict jobs while allowing explicit urgent `priority < 0` GPU/ANE overrides; critical VM/thermal pressure blocks all claims), and `draining`.
- **Verified OS Core-Tier Placement & Memory Watchdog (`placement.py`, `executor.py`):**
  - **macOS:** `core_tier=perf` (default QoS, omitting `-c`), `utility` (`taskpolicy -c utility`, avoiding `IOPOL_THROTTLE` disk stalls), `eff` (`taskpolicy -c background` strictly gated on `eff_cores > 0`; falls back cleanly to `-c utility` + `nice +10` on E-coreless M5 Pro/Max), `bg` (`taskpolicy -b`), live PGID-wide demotion/re-promotion (`taskpolicy -b/-B -p` across every PID from `proc_listpgrppids`), optional `caffeinate -i -w`, and a 2s PGID `phys_footprint` watchdog that catches grandchildren missed by `taskpolicy -m -P kill` (exiting `137` / `mem_limit_exceeded`).
  - **Linux:** Disjoint logical core slices via `CoreSetAllocator` + `os.sched_setaffinity`, `os.nice`, optional `ionice`, and optional `systemd-run --user --scope`.
  - **Clean teardown:** Every job runs in its own session (`start_new_session=True`), shuts down via `SIGCONT` + `SIGTERM` -> grace -> `SIGKILL` across the entire PGID (`os.killpg`) until fully reaped, and releases `LegacyFlockGuard` strictly *after* all grandchildren exit.
- **Legacy `fast-gpu-queue` compatibility:** `fast-worker` acquires `/tmp/m4_gpu_validation.lock` (or `/tmp/m5_gpu_validation.lock` on M5) via non-blocking `flock` (reporting external holder PID/command in `status --why` and releasing the lease cleanly without burning retries if an external script holds it) and exports `FAST_SILICON_GPU_LOCK_HELD_PATH`, `FAST_SILICON_GPU_LOCK_HELD=1`, `TMPDIR=/private/tmp`, `NO_PROXY=127.0.0.1,localhost`, `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`, and M4-scoped `M4_GPU_LOCK_HELD=1`. `fast-gpu-queue` CLI callers now delegate to `fast-worker` **by default** (`FAST_WORKER_DELEGATE=0` opts out, with automatic fail-soft fallback if `fast-worker` is unavailable).

## Extension Protocols & Tests

Five small `typing.Protocol` interfaces make `fast-worker` straightforward to extend without framework overhead: `CoordinatorClient` (`protocol.py`), `SchedulingPolicy` (`scheduler.py`), `TelemetryProbe` (`telemetry.py`), `PlacementBackend` (`placement.py`), `WorkspaceSyncer` (`sync.py`), and `ServerEvictionHook` (`eviction.py`).

```bash
# Run the full pure-stdlib CPU test suite (zero MLX required)
.venv/bin/pytest -v packages/fast-worker/tests
```

## License

Code is [MIT licensed](../../LICENSE).
