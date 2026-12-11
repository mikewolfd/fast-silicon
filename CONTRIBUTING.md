# Contributing to `Full Silicon` (`full-silicon`)

## Development setup

```bash
git clone https://github.com/mikewolfd/full-silicon
cd full-silicon
uv sync --extra dev --extra extract --extra build
```

Preview required weights and Core ML bundles before downloading (~36-38 GB full across all 8 model packages, or ~25.6 GB with `--skip-test-extras`):

```bash
.venv/bin/python scripts/setup_all.py --dry-run
make setup SETUP_ARGS="--packages bge-small,pplx"
```

## Verification and test targets

Hardware suites touch the GPU and Apple Neural Engine and self-serialize on a host lockfile (`/tmp/m4_gpu_validation.lock`) so concurrent processes do not contend on accelerators.

For queued hardware jobs, use the Shortest-Job-First priority wrapper (`fast-gpu-queue` / `scripts/gpu_queue.py`) so quick 2-minute Stage-0 screens run ahead of multi-hour sweeps while remaining mutually exclusive with legacy `flock` jobs; keep pure-CPU tests (`make test-cpu`) off the GPU lock, and screen candidates with `make bench-medium-2m` before running full multi-hour suites:

```bash
.venv/bin/python scripts/gpu_queue.py run --est-sec 120 --label "medium-2m" -- make bench-medium-2m
.venv/bin/python scripts/gpu_queue.py status
```

For multi-job or multi-machine scheduling across GPU, CPU, and ANE workloads (with BoPF anti-starvation aging, Row-61 strict quiescence, PGID memory/signal teardown, and automatic legacy `flock` interop), use `fast-worker`:

```bash
# Single-machine zero-config (auto-starts a local loopback daemon on first run/submit)
fast-worker run --profile bench --cpu-cores 4 --est-sec 120 --label "medium-2m" -- make bench-medium-2m
fast-worker run --profile gpu   --est-sec 300 -- .venv/bin/python scripts/bench_suite.py
fast-worker run --profile cpu   --cpu-cores 2 -- .venv/bin/python -m pytest -q packages/fast-worker/tests
fast-worker status --why        # Strictly read-only (never auto-starts a daemon)
fast-worker tune <job_id> --priority -5

# Multi-machine lab mode (fail-closed bearer auth via --token-file; never pass secrets on argv)
fast-worker up --bind <lan-or-tailscale-ip>:7842 --token-file "$HOME/.config/fast-worker/token"
fast-worker agent --coordinator http://<coord-ip>:7842 --token-file "$HOME/.config/fast-worker/token"
fast-worker run --url http://<coord-ip>:7842 --token-file "$HOME/.config/fast-worker/token" --sync bundle -- <cmd>
```

The bench profile checks measured CPU headroom for the requested cores. Add `--quiesce strict` when collecting a quiet-host Row-61 receipt. The benchmark guide includes the W1 command and stock environment. [Benchmark guide](docs/BENCHMARKS.md#8-reproducible-cli-invocations)

`fast-gpu-queue` CLI callers delegate to `fast-worker` by default (`FAST_WORKER_DELEGATE=0` opts out to standalone `fast_shared.gpu_queue`, and falls back automatically if `fast-worker` is unavailable).

```bash
make test-cpu      # Fast CPU-only regression tests across all packages
make test-hw       # Full per-package test suites (GPU / ANE serialized)
make worker-status # Read-only fast-worker cluster & queue status
make guard         # Static dtype, boolean-mask, and Core ML placement lints
make native        # Rebuild native C++/Objective-C++ ANE & NEON libraries
```

## Monorepo layout and sibling synchronization

Six packages (`fast-shared`, `fast-bge-small`, `fast-embeddinggemma-2`, `fast-gpt-oss`, `fast-gemma4`, `fast-decision-models`) mirror standalone sibling checkouts when developed locally, while `fast-pplx`, `fast-qwen3`, `fast-qwen4`, `fast-ocr`, and `fast-worker` live only in this repository.

```bash
make sync             # Copy clean sources from sibling ../fast-* checkouts
make sync-check       # Verify monorepo copies match sibling checkouts
make sync-clean-check # Also require clean git working trees in siblings
make leak-check       # Scan tracked files for local paths or private strings
```

## Agent guides and skills

Repository guidance for automated coding agents lives in [`AGENTS.md`](AGENTS.md) and [`CLAUDE.md`](CLAUDE.md). Canonical skills (`apple-silicon-ml-optimizer`, `frontier-ml-architect`, and `frontier-math-prover`) live in [`packages/fast-shared/skills/`](packages/fast-shared/skills) and are exposed via relative symlinks in `.agents/skills/` as well as `claude --plugin-dir ./packages/fast-shared`. Keep skill edits inside `packages/fast-shared/skills/` rather than duplicating skill trees outside the repository.

## Benchmarks

For cross-silicon methodology, dataset definitions, and reproducible CLI invocations, see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#8-reproducible-cli-invocations). Hardware dispatch policies live in [runtime_lessons.py](packages/fast-shared/src/fast_shared/runtime_lessons.py).
