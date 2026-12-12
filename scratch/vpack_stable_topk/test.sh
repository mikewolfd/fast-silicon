#!/bin/sh
set -eu
chip=$1
shift
.venv/bin/fast-worker submit --profile gpu --cpu-cores 4 --cpu-threads 4 --require "chip=$chip" --mem-gb 4 --est-sec 20 --timeout-sec 180 --sync bundle --cwd "$PWD" --token-file "$HOME/.local/state/fast-worker/token" --label vpack-stable-tests --bundle-include 'packages/fast-shared/src/fast_shared/**' --bundle-include 'packages/fast-shared/pyproject.toml' --bundle-include 'packages/fast-shared/tests/*.py' --bundle-include 'scratch/vpack_stable_topk/*.py' -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 -e VECLIB_MAXIMUM_THREADS=4 -e PYTHONPATH=packages/fast-shared/src:. -- .venv/bin/python -m pytest -q --tb=short "$@"
