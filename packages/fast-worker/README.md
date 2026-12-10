# fast-worker

Zero-dependency, hardware-aware multi-machine job queue for [`fast-silicon`](https://github.com/mikewolfd/fast-silicon). Manages separate GPU, CPU, and ANE queues across 1-to-N Apple Silicon (`M4` / `M5+`) and Linux (`x86_64` / `ARM64`) machines with active sub-2ms host burden & Row-61 quiescence monitoring, verified OS core-tier placement, dynamic per-job/queue/node knobs, bounded HTTP workspace bundle sync, and non-blocking compatibility with legacy `fcntl.flock` GPU lockfiles.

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
# Or inside the fast-silicon workspace:
uv sync --extra dev

# Strict Row-61 benchmark (drains/pauses CPU jobs, verifies 0 external contenders & AGX < 5%)
fast-worker run --profile bench --est-sec 120 --label "medium-2m" -- make bench-medium-2m

# Standard GPU job (coexec_cpu_during_gpu_decode=0 by default; non-blocking legacy flock interop)
fast-worker run --profile gpu --est-sec 300 -- .venv/bin/python scripts/bench_suite.py

# Core- and UMA-budgeted CPU job (never waits on the GPU lock; auto-injects OMP/OPENBLAS/MKL thread caps)
fast-worker run --profile cpu --cpu-cores 2 --pausable -- .venv/bin/python -m pytest -q packages/fast-worker/tests

# Strictly read-only inspection (never auto-starts a daemon or writes files)
fast-worker status --why
fast-worker nodes
fast-worker queues

# Live knob tuning without restarting daemons
fast-worker tune <job_id> --priority -5 --est-sec 30
fast-worker queues set cpu --max-concurrent 4 --coexec-cpu-during-gpu-prefill 2
fast-worker nodes set <node_id> --drain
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
  --tag m5-base

# Submit to a specific remote hardware tier with bounded (<= 20 MiB) HTTP bundle sync & artifact return
fast-worker run \
  --url http://<coord-ip>:7842 \
  --token-file "$HOME/.config/fast-worker/token" \
  --profile gpu --require has_nax=true --sync bundle \
  --artifact "out/*.json" --artifact-out ./remote_out \
  -- .venv/bin/python scripts/stage0_probe.py

# Generate OS service units (macOS launchd with ProcessType=Interactive, or rootless systemd --user)
fast-worker install-service --role agent --print -- --coordinator http://<coord-ip>:7842 --token-file "$HOME/.config/fast-worker/token"
```

## Profiles & Dynamic Knobs

All per-job, per-queue, and per-node knobs are persisted in SQLite WAL and adjustable at submit time or live at runtime:

| Profile | Queue | `workload_class` | `quiesce` | `core_tier` | `mem_gb` / `min_free_mem_gb` | Default Behavior |
| --- | --- | --- | --- | --- | --- | --- |
| **`bench`** | `gpu` | `exclusive_bench` | `strict` | `perf` | `8.0` / `6.0` | Reserves node, pauses `pausable=True` CPU jobs (`SIGSTOP`), drains remaining CPU/GPU/ANE to `0`, evicts configured inference servers (`lifecycle.state == "UNLOADED"`), verifies Row-61 quiescence (`0` contenders, `AGX < 5%`, `swap_delta <= 0`), exports `FAST_WORKER_DVFS_PREWARM=1`. |
| **`gpu`** | `gpu` | `gpu_decode` | `soft` | `perf` | `6.0` / `4.0` | Exclusive GPU slot + non-blocking legacy `flock`; blocks new CPU admissions during `gpu_decode`/`gpu_train` (`coexec_cpu_during_gpu_decode=0`), allows bounded `demotable` CPU overlap during `gpu_prefill` (demoted PGID-wide via `taskpolicy -b/-B -p`). |
| **`cpu`** | `cpu` | `cpu_compute` | `none` | `auto` | `2.0` / `2.0` | Concurrent core- & UMA-budgeted pool (zero GPU lock); auto-injects `OMP`/`OPENBLAS`/`VECLIB`/`MKL`/`NUMEXPR_NUM_THREADS`; `demotable=True` by default, opt-in `--pausable`. |
| **`ane`** | `ane` | `ane_light` | `none` | `auto` | `1.0` / `2.0` | Lightweight ANE jobs (`<= 1 GiB`) may co-run alongside non-bench GPU jobs while node UMA stays `<= 0.78 * host_mem_gb`. |

- **Scheduling (`BoPFAgedSJFPolicy`):** Non-clamping hyperbolic aging `max(1.0, est_sec) / (1 + waited / aging_half_life_sec)` prevents the FIFO collapse caused by `max(0, est - α·wait)`. Persisted per-job `jumps_suffered` (incremented strictly for same-queue, eligible waiters on the claiming node) guarantees anti-starvation promotion at `max_jumps` (default `4`) or `max_wait_sec`. Across heterogeneous nodes, `DRFH` fractional headroom + coolness-first routing (`nominal` + `CLTM==0` beats clamped nodes) + soft `prefer` locality (`has_weights`, `tags`) pick the best node.
- **DAG chaining & retries:** Chain stages natively with `--depends-on <job_id>` and `--on-dep-fail cancel|run`; leases use monotonic `fencing_token`s (`409 FencingAbortError` immediately kills stale woken process groups), and `retry_on_lease_loss` defaults to `False` so side-effecting jobs never silently double-run.

## Active Burden Monitoring, Placement & Legacy Interop

- **Sub-2ms Zero-Sudo Telemetry (`fast_worker.telemetry`):**
  - **macOS:** `ctypes` `sysctlbyname("vm.swapusage")` (`~0.025 ms`), Mach `host_statistics64`, `libproc.proc_listpgrppids` & `proc_pid_rusage(RUSAGE_INFO_V4)`, `NSProcessInfo.thermalState`, IOKit `AGXAccelerator.PerformanceStatistics`, and driver-filtered `libIOReport` (`GPUPH`, `GPU_CLTM`, `GPU Energy`).
  - **Linux:** Pure `/proc/meminfo`, `/proc/stat`, `/proc/<pid>/status`, cgroup v2/v1 CPU quota detection, and optional `nvidia-smi`.
  - **6-state burden machine:** `idle`, `busy_managed`, `reserving_strict`, `contended_external`, `pressured` (soft backpressure blocks `priority >= 0`, CPU, and strict jobs while allowing explicit urgent `priority < 0` GPU/ANE overrides; critical VM/thermal pressure blocks all claims), and `draining`.
- **Verified OS Core-Tier Placement & Memory Watchdog (`placement.py`, `executor.py`):**
  - **macOS:** `core_tier=perf` (default QoS, omitting `-c`), `utility` (`taskpolicy -c utility`, avoiding `IOPOL_THROTTLE` disk stalls), `eff` (`taskpolicy -c background` strictly gated on `eff_cores > 0`; falls back cleanly to `-c utility` + `nice +10` on E-coreless M5 Pro/Max), `bg` (`taskpolicy -b`), live PGID-wide demotion/re-promotion (`taskpolicy -b/-B -p` across every PID from `proc_listpgrppids`), optional `caffeinate -i -w`, and a 2s PGID `phys_footprint` watchdog that catches grandchildren missed by `taskpolicy -m -P kill` (exiting `137` / `mem_limit_exceeded`).
  - **Linux:** Disjoint logical core slices via `CoreSetAllocator` + `os.sched_setaffinity`, `os.nice`, optional `ionice`, and optional `systemd-run --user --scope`.
  - **Clean teardown:** Every job runs in its own session (`start_new_session=True`), shuts down via `SIGCONT` + `SIGTERM` -> grace -> `SIGKILL` across the entire PGID (`os.killpg`) until fully reaped, and releases `LegacyFlockGuard` strictly *after* all grandchildren exit.
- **Legacy `fast-gpu-queue` compatibility:** `fast-worker` acquires `/tmp/m4_gpu_validation.lock` (or `/tmp/m5_gpu_validation.lock` on M5) via non-blocking `flock` (releasing the lease cleanly without burning retries if an external legacy script holds it) and exports `FAST_SILICON_GPU_LOCK_HELD_PATH`, `FAST_SILICON_GPU_LOCK_HELD=1`, and M4-scoped `M4_GPU_LOCK_HELD=1`. Existing `fast-gpu-queue` CLI callers can opt into `fast-worker` delegation with `FAST_WORKER_DELEGATE=1`.

## Extension Protocols & Tests

Five small `typing.Protocol` interfaces make `fast-worker` straightforward to extend without framework overhead: `CoordinatorClient` (`protocol.py`), `SchedulingPolicy` (`scheduler.py`), `TelemetryProbe` (`telemetry.py`), `PlacementBackend` (`placement.py`), `WorkspaceSyncer` (`sync.py`), and `ServerEvictionHook` (`eviction.py`).

```bash
# Run the full pure-stdlib CPU test suite (zero MLX required)
.venv/bin/pytest -v packages/fast-worker/tests
```

## License

Code is [MIT licensed](../../LICENSE).
