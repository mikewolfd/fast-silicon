# AGENTS.md — `Full Silicon` (`full-silicon`) Engineering & Agent Guide

Operating rules, verification targets, hardware scheduling workflow, and in-repo skills for AI coding agents and contributors working in `Full Silicon` (`full-silicon`).

## Workspace Layout

`Full Silicon` (`full-silicon`) is a `uv` Python 3.12+ monorepo (`packages/*`) for full-chip Apple Silicon (`M4` Apple9 & `M5+` Apple10/NAX) ML inference, training, OCR, retrieval, and hardware-aware job orchestration (full architecture, kernel, codec, setting, and env-var catalog in [`docs/INVENTORY.md`](docs/INVENTORY.md)):

| Package | Role | Platform Scope |
| --- | --- | --- |
| `packages/fast-shared` | Shared MLX/Metal 4/Core ML/ANE runtime, cross-platform C++17 SIMD retrieval (`cpu_kernels`), `hw_check`, `agx_telemetry`, `idle_evict`, `bench`, and repo skills | macOS Apple Silicon (CPU retrieval also Linux `x86_64`/`ARM64`) |
| `packages/fast-worker` | Pure-stdlib multi-machine hardware-aware job queue (separate GPU/CPU/ANE/mem queues, active burden & Row-61 quiescence, PGID `taskpolicy`/`sched_setaffinity`, dynamic knobs, bounded HTTP bundle sync, legacy `flock` bridge) | macOS Apple Silicon + Linux `x86_64`/`ARM64` (**zero MLX/numpy/third-party deps**) |
| `packages/fast-bge-small`, `fast-embeddinggemma-2`, `fast-pplx` | Dense & contextual embedding engines (GPU + 16-core ANE `hetero`/`hetero2`) | macOS Apple Silicon |
| `packages/fast-gemma4`, `fast-qwen3`, `fast-qwen4`, `fast-gpt-oss` | Batched LLM/VLM/MoE inference, grammar-constrained JSON, rolling decode, QLoRA/GRPO | macOS Apple Silicon |
| `packages/fast-decision-models`, `fast-ocr` | `GenRM`/Laya/Kev/Skywork decision stack & 3-tier PDF/Vision/VLM OCR | macOS Apple Silicon |

## Job Scheduling & Multi-Machine Execution (`fast-worker`)

Always schedule GPU, ANE, benchmark, and multi-core CPU jobs through **`fast-worker`** instead of raw `fcntl.flock`, ad-hoc shell CPU queues, or copy-pasted push-SSH/rsync scripts:

```bash
# Single-machine zero-config (auto-starts a local loopback daemon on first run/submit)
.venv/bin/fast-worker run --profile bench     --est-sec 120 --label "medium-2m" -- make bench-medium-2m
.venv/bin/fast-worker run --profile express   --label "stage0-probe" -- .venv/bin/python scripts/stage0_probe.py
.venv/bin/fast-worker run --profile gpu       --est-sec 300 -- .venv/bin/python scripts/bench_suite.py
.venv/bin/fast-worker run --profile cpu       --pausable --cpu-cores 2 -- .venv/bin/python -m pytest -q packages/fast-worker/tests
.venv/bin/fast-worker run --profile mem-heavy --label "lean-build" -- lake build
.venv/bin/fast-worker status --why           # Strictly read-only (never auto-starts a daemon)
.venv/bin/fast-worker tune <job_id> --priority -5

# Multi-machine lab mode (fail-closed bearer auth via --token-file; never pass --token on argv)
.venv/bin/fast-worker up --bind <lan-or-tailscale-ip>:7842 --token-file "$HOME/.config/fast-worker/token"
.venv/bin/fast-worker agent --coordinator http://<coord-ip>:7842 --token-file "$HOME/.config/fast-worker/token"
.venv/bin/fast-worker run --url http://<coord-ip>:7842 --token-file "$HOME/.config/fast-worker/token" \
  --require has_nax=true --sync bundle -- .venv/bin/python scripts/stage0_probe.py
```

Key scheduling rules:
- **Route every workload to the right lane (never dump CPU/RAM work into `gpu` or bypass `fast-worker`):**
  - `--profile cpu --pausable` (`cpu` lane, `max_concurrent=4`, zero GPU lock): untimed pure-CPU tests (`make test-cpu`), sweeps, and builds. Never submit pure-CPU work via `--profile gpu` or legacy `fast-gpu-queue`.
  - `--profile mem-heavy` (`mem` lane, `max_concurrent=1`, zero GPU lock): RAM-heavy pure-CPU work (Lean 4 / Mathlib proofs, large C++ builds, multi-GB offline ETL) so it stays UMA-budgeted and never runs unmanaged beside GPU jobs.
  - `--profile ane` (`ane` lane, `max_concurrent=1`): Core ML / 16-core ANE workloads.
  - `--profile express` (`gpu` lane, `20s` est / `60s` wall cap): fast Stage-0 GPU smoke probes and short hardware checks.
  - `--profile gpu` (`gpu` lane, `max_concurrent=1`): untimed GPU sweeps, training, and longer hardware test suites.
  - Use `--profile bench --cpu-cores N` for timed benchmarks. The worker checks that the requested CPU capacity is available. Use `--quiesce strict` to debug unexpected results on a quiet machine.
- **Environment propagation to daemon workers:** Jobs run inside the long-lived `fast-worker` daemon, so shell prefixes like `PYTHONPATH=... .venv/bin/fast-worker run -- ...` only affect the CLI client and do **not** propagate to child processes. Always forward per-job environment variables via repeatable `-e`/`--env KEY=VALUE` (e.g. `fast-worker run --profile express -e PYTHONPATH=packages/fast-shared/src -- ...`) or `/usr/bin/env KEY=VALUE` after `--`.
- **Node pinning vs chip/class selectors:** Reserve hard `--require node_id=...` pins for same-machine cross-run ABBA comparisons (or `--sync none` runs that rely on machine-local paths). For hardware-class reproducibility or multi-machine scheduling, prefer `--require chip='M4 Pro'`, `--require gpu_family=Apple9` (`Apple10` for M5), `--require has_nax=true`, or a soft `--prefer node_id=...` so idle sibling nodes can absorb work. If a queued job is stuck behind a hard pin, relax it live with `fast-worker tune <job_id> --relax-require node_id` (or `--relax-node-pin`).
- **Co-execution safety (`PhaseGate` / `FusionML`):** By default `coexec_cpu_during_gpu_decode = 0` because unthrottled CPU workers inflate Apple Silicon GPU decode p95 by `+60–61%`; `gpu_prefill` permits bounded `demotable` CPU overlap (demoted PGID-wide via `taskpolicy -b/-B -p` using `libproc.proc_listpgrppids`).
- **Legacy `flock` interop:** `fast-worker` holds non-blocking `fcntl.flock` on `/tmp/m4_gpu_validation.lock` (or `/tmp/m5_gpu_validation.lock` on M5) and exports `FAST_SILICON_GPU_LOCK_HELD_PATH`, `FAST_SILICON_GPU_LOCK_HELD=1`, `TMPDIR=/private/tmp`, `NO_PROXY=127.0.0.1,localhost`, `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`, and M4-scoped `M4_GPU_LOCK_HELD=1`, keeping unmigrated scripts mutually exclusive. `fast-gpu-queue` CLI callers now delegate to `fast-worker` by default (`FAST_WORKER_DELEGATE=0` opts out).
- **Dynamic runtime knobs:** Adjust live without restarting daemons via `fast-worker tune <job_id> ...`, `fast-worker queues set <name> ...`, and `fast-worker nodes set <node_id> ...` (e.g., `--drain`, `--max-uma-fraction`, `--cltm-clamp-threshold`, `--external-lock-warn-sec`). Inspect external GPU-lock holders on a blocked node with `fast-worker nodes why <node_id>` (never auto-kills external processes), and reload a daemon onto newly committed `fast-worker` code safely with `fast-worker restart --when-idle`.
- **Continuous `fast-worker` feedback & ticket hygiene:** Whenever you hit a `fast-worker` bug, false admission block, starvation/lock-handoff quirk, telemetry mismatch, sync snag, or multi-agent UX friction during live runs, do not silently work around it—first check existing open tickets (`tk ls --status=open -T fast-worker`), then either refine/enrich an existing ticket with concrete evidence (`tk add-note <id> "..."` with exact `status --why` reason, observed impact, and `file:line` seam) or file a tight new ticket (`tk create "[fast-worker] ..." --tags fast-worker,...`) with plain-language user impact and pure-CPU acceptance criteria. Keep tickets grounded in real operational pain rather than speculative scheduler features, and strip personal hostnames/paths from pasted snippets.

## Verification & Hygiene Gates

Run the relevant targets before merging or pushing (on macOS, pass `TMPDIR=/private/tmp` when path validators reject `/tmp` symlinks):

```bash
make test-cpu       # Pure-CPU suites across all packages (Group 6 runs fast-worker isolated, zero MLX)
make test-hw        # Full hardware suites (serialized via GPU lock)
make guard          # Static MLX/Core ML dtype & boolean-mask AST lints
make spill-guard    # Pure-CPU AGX Mach-O Field-14 stack-spill & const_device ratchet gate (zero GPU lock)
make leak-check     # Scans tracked files for private paths, tilde home shortcuts, or internal strings
make worker-status  # Strictly read-only fast-worker cluster/queue status
make sync-check     # Verifies sibling-mirrored packages stay clean
```

### Profiling and validation

Apply the [profiling guide](packages/fast-shared/skills/apple-silicon-ml-optimizer/references/profiling.md) to every ML proposal, review and validation.

- Always consider **B=1** and multiple batch sizes including **B>8**. B means examples processed together. Test 1, 2, 4, 8 and 16 plus relevant production sizes where safe. Report requested, admitted and observed active B. Explain any gaps or clamps.
- Gate on accuracy independently for each capability. Review critical errors case by case. Judge speed and memory separately for each workload and batch. Choose the fastest qualified option that fits, and the smallest qualified option meeting the throughput and latency requirements.
- Check the measured full-job peak against **8, 16, 24, 36 and 48 GB** decimal buckets under the chosen 78–80% policy. Reuse the measurement for every fitting bucket. Keep hardware support and live headroom separate. Withhold a winner when evidence is incomplete.

### Standard Benchmarks (Two-Tier Rule)

1. **Stage-0 / dev iteration (fast micro-probes):** Short targeted `pytest` or `scratch/` ABBA checks on `--profile express` (or `--profile cpu --pausable` for pure CPU) are encouraged for rapid go/no-go signal before taking longer queue slots.
2. **Promotion / merge / published numbers (standard harnesses required):** Before shipping an optimization, claiming a speedup, or reporting cross-machine figures, verify on the standard repo harness under `--profile bench` — never promote solely from an ad-hoc `scratch/` script:
   - **`scripts/benchmark_outcomes.py` (`run` / `compare`):** Primary Tier-1/Tier-2 promotion gate (objective task accuracy, Effective Outcome Throughput `EOT`, `ABBA` comparison, and `FourBucketMemoryProbe` memory ceilings).
   - **`scripts/benchmark_hardest.py` (`make bench-hardest`, `bench-text-2m`, `bench-medium-2m`, `bench-long-context`, `bench-ocr-hard`, `bench-gov-ocr`, `bench-qwen4-hard`):** End-to-end real-world workload and `--stock-mlx-baseline` / `--showcase` profiles.
   - **`scripts/benchmark_monorepo.py`** (or package-owned `scripts/bench_*.py` for scoped subsystems): Cross-package throughput, peak Metal memory, and `RUSAGE_INFO_V4` UMA footprint.

Hard repository invariants:
1. **Zero leaks in tracked files:** Never commit absolute macOS home paths, tilde home-directory shortcuts in docs/code/tests (use `$HOME/...` in docs and `Path.home()` in Python), private hostnames/IPs, or personal identifiers. Always verify with `make leak-check` (or `scripts/leak_check.py`).
2. **`fast-worker` stays pure Python stdlib:** Never add `mlx`, `numpy`, `fast_shared`, or third-party runtime imports to `packages/fast-worker/src/`. Keep bare `import fast_worker` `< 10 ms` and Linux x86_64 CI MLX-free.
3. **Apple Silicon UMA & subprocess isolation:** Never `fork()` after Metal/ObjC/Core ML init (`spawn` or `subprocess.Popen` only). Enforce `<= 78–80%` wired UMA budgets (`swap_delta_mib <= 0` for Row-61 receipts). Run heavy GPU jobs in killable child process groups (`start_new_session=True` + `os.killpg` teardown before releasing locks) so XNU reclaims `IOAccelerator` Metal heaps.
4. **Never assume every Mac has E-cores:** M5 Pro and M5 Max have `has_eff_cores = False` (`perflevel1 == 0`); gate E-core `taskpolicy -c background` dynamically on `eff_cores > 0`, falling back to `-c utility`.

## In-Repo Agent Skills

This repository ships three canonical skills under `packages/fast-shared/skills/` (exposed at workspace root via `.agents/skills/` and bundled by `packages/fast-shared/.claude-plugin/plugin.json` and `.codex-plugin/plugin.json`):

- **[`apple-silicon-ml-optimizer`](packages/fast-shared/skills/apple-silicon-ml-optimizer/SKILL.md):** Apple Silicon M4/M5 rooflines, Metal 4 MPP, MLX/ANE/Core AI/CPU-SME optimization, OCR/VLM playbooks, `fast-worker` scheduling, and the empirical `dead-ends-registry.md` (check before writing kernels or running sweeps).
- **[`frontier-ml-architect`](packages/fast-shared/skills/frontier-ml-architect/SKILL.md):** First-principles ML architecture analysis, sequence mixers, quantization geometry, RLVR/test-time scaling, and `assumption-inversions-and-dead-ends.md`.
- **[`frontier-math-prover`](packages/fast-shared/skills/frontier-math-prover/SKILL.md):** Formal Lean 4 proving, `sorry` completion, `scripts/audit_lean_proof.py` soundness/vacuity audits, computer-assisted zero-float certificates, and informal pessimistic verification loops.
