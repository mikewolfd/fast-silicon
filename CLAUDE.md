# CLAUDE.md — `fast-silicon`

See [`AGENTS.md`](AGENTS.md) for the complete workspace layout, `fast-worker` multi-machine scheduling guide, hardware invariants, and in-repo skills catalog.

## Quick Rules for Claude Code Sessions

1. **Schedule GPU/CPU/ANE jobs via `fast-worker`:** Use `.venv/bin/fast-worker run --profile bench|gpu|cpu|ane -- <cmd>` (and `.venv/bin/fast-worker status --why` for read-only inspection) rather than raw `flock`, hand-rolled bash CPU loops, or ad-hoc push-SSH remote scripts. Never pass bearer tokens on CLI argv—use `--token-file` or `FAST_WORKER_TOKEN`.
2. **Capture `fast-worker` issues as tickets:** When you hit real `fast-worker` bugs, false admission blocks, lock-contention snags, telemetry quirks, or UX friction, check `tk ls --status=open -T fast-worker` and either refine an existing ticket with concrete evidence (`tk add-note <id> "..."`, `file:line` seam, leak-safe snippet) or open a focused new one (`tk create "[fast-worker] ..." --tags fast-worker,...`). Avoid speculative feature bloat.
3. **Use the repo-bundled skills:** Load the three canonical skills shipped in `packages/fast-shared/skills/` (also linked at `.agents/skills/` and bundled via `claude --plugin-dir ./packages/fast-shared`):
   - `apple-silicon-ml-optimizer` (check `references/dead-ends-registry.md` before tuning kernels, quantization, OCR, or scheduling)
   - `frontier-ml-architect` (check `references/assumption-inversions-and-dead-ends.md` for ML architecture & theory bets)
   - `frontier-math-prover` (Lean 4 proving, `scripts/audit_lean_proof.py`, and zero-float mathematical proofs)
4. **Keep `packages/fast-worker` pure Python stdlib:** Zero `mlx`, `numpy`, `fast_shared`, or third-party runtime imports so macOS and MLX-free Linux x86_64/ARM64 CI stay fast (`< 10 ms` bare import).
5. **Verify before committing/pushing:** Run `make test-cpu`, `make guard`, and `make leak-check` (never commit absolute user home paths, tilde home shortcuts, or private hostnames—use `$HOME/...` in docs and `Path.home()` in code).
6. **Respect active worktrees and hardware ceilings:** Keep wired UMA `<= 78–80%`, never `fork()` after Metal/Core ML init, never assume E-cores exist on M5 Pro/Max (`eff_cores == 0`), and isolate parallel changes in worktrees under `../.fs-wt/`.
