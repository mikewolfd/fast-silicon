#!/bin/sh
set -eu
.venv/bin/fast-worker submit --profile bench --cpu-cores 4 --cpu-threads 4 --quiesce headroom \
  --queue vc72-cpu --workload-class cpu_compute --require "chip=$1" \
  --mem-gb 4 --est-sec 40 --timeout-sec 300 --sync bundle --cwd "$PWD" \
  --token-file "$HOME/.local/state/fast-worker/token" --label "vpack-r128-$2" --artifact result.json \
  --bundle-include 'scripts/bench_lib/*.py' --bundle-include 'packages/fast-shared/src/fast_shared/**' \
  --bundle-include 'packages/fast-shared/pyproject.toml' --bundle-include 'scratch/vpack_r128/*.py' \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 -e VECLIB_MAXIMUM_THREADS=4 \
  -e FAST_SILICON_CPU_ONLY=1 -e PYTHONPATH=packages/fast-shared/src:. \
  -- .venv/bin/python scratch/vpack_r128/check.py "$2"
