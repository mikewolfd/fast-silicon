# CLAUDE.md — `Full Silicon` (`full-silicon`)

See [`AGENTS.md`](AGENTS.md) for the complete workspace layout, `fast-worker` multi-machine scheduling guide, hardware invariants, and in-repo skills catalog.

## Quick Rules for Claude Code Sessions

1. **Route jobs to the right `fast-worker` lane:** Use `.venv/bin/fast-worker run --profile bench|gpu|express|cpu|mem-heavy|ane -- <cmd>` (and `.venv/bin/fast-worker status --why` for read-only inspection) rather than raw `flock`, unmanaged heavy shells, or ad-hoc push-SSH scripts. Put untimed pure-CPU work on `--profile cpu --pausable` and RAM-heavy CPU builds/Lean proofs on `--profile mem-heavy` (never in `--profile gpu` or legacy `fast-gpu-queue`), put fast Stage-0 GPU probes on `--profile express`, and put **all timed showcase/Row-61 benchmarks (including DRAM-bound CPU benchmarks)** on `--profile bench --cpu-cores N`, where N is the required CPU capacity. For a quiet-host Row-61 receipt, also pass `--quiesce strict`. Never pass bearer tokens on CLI argv—use `--token-file` or `FAST_WORKER_TOKEN`.
2. **Promote optimizations on standard benchmarks:** Use short Stage-0 / `scratch/` ABBA checks on `--profile express` (or `--profile cpu --pausable`) for fast iteration, but always validate promotion, merge, and cross-machine claims under `--profile bench` using `scripts/benchmark_outcomes.py`, `scripts/benchmark_hardest.py` (`make bench-*`), or `scripts/benchmark_monorepo.py` (never promote solely off an ad-hoc `scratch/` script).
3. **Capture `fast-worker` issues as tickets:** When you hit real `fast-worker` bugs, false admission blocks, lock-contention snags, telemetry quirks, or UX friction, check `tk ls --status=open -T fast-worker` and either refine an existing ticket with concrete evidence (`tk add-note <id> "..."`, `file:line` seam, leak-safe snippet) or open a focused new one (`tk create "[fast-worker] ..." --tags fast-worker,...`). Avoid speculative feature bloat.
4. **Use the repo-bundled skills:** Load the three canonical skills shipped in `packages/fast-shared/skills/` (also linked at `.agents/skills/` and bundled via `claude --plugin-dir ./packages/fast-shared`):
   - `apple-silicon-ml-optimizer` (check `references/dead-ends-registry.md` before tuning kernels, quantization, OCR, or scheduling)
   - `frontier-ml-architect` (check `references/assumption-inversions-and-dead-ends.md` for ML architecture & theory bets)
   - `frontier-math-prover` (Lean 4 proving, `scripts/audit_lean_proof.py`, and zero-float mathematical proofs)
5. **Keep `packages/fast-worker` pure Python stdlib:** Zero `mlx`, `numpy`, `fast_shared`, or third-party runtime imports so macOS and MLX-free Linux x86_64/ARM64 CI stay fast (`< 10 ms` bare import).
6. **Verify before committing/pushing:** Run `make test-cpu`, `make guard`, and `make leak-check` (never commit absolute user home paths, tilde home shortcuts, or private hostnames—use `$HOME/...` in docs and `Path.home()` in code).
7. **Respect active worktrees and hardware ceilings:** Keep wired UMA `<= 78–80%`, never `fork()` after Metal/Core ML init, never assume E-cores exist on M5 Pro/Max (`eff_cores == 0`), and isolate parallel changes in worktrees under `../.fs-wt/`.

For every ML design or validation, follow [profiling and validation](AGENTS.md#profiling-and-validation). Cover B=1, intermediate batches and B>8. Apply capability limits before comparing speed and memory independently across all five budgets.
