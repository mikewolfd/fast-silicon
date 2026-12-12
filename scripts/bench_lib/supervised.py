"""Keep extra suites under the same process supervisor as outcome workers."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence

from fast_shared.bench import run_supervised_process


def run_extra_process(
    cmd: Sequence[str], *, cwd: str, env: Mapping[str, str],
    capture_output: bool, text: bool, timeout: float,
) -> subprocess.CompletedProcess[str]:
    if not capture_output or not text:
        raise ValueError("benchmark coordinators require captured text output")
    return run_supervised_process(cmd, cwd=cwd, env=env, timeout=timeout)
