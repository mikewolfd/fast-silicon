#!/usr/bin/env python3
"""Standalone entrypoint re-exporting `fast_shared.bench` and running `fast_shared.bench.main`."""

from __future__ import annotations

from pathlib import Path
import sys

try:
    from fast_shared.bench import (
        DEFAULT_ROOFLINE_BW_SANITY_MULTIPLIER,
        SUSPECT_DCE_OR_CACHE_HIT_CODE,
        check_roofline_bw_sanity,
        check_system_quiescence,
        check_tensor_dtypes,
        clear_mlx_arena,
        collect_env_telemetry,
        cos_sim,
        get_unified_memory_footprint,
        interleaved_abba,
        main,
        peak_footprint_gb,
        resolve_host_dram_roofline,
        wired_limit,
    )
except ImportError:
    _SRC = Path(__file__).resolve().parents[3] / "src"
    _src_str = str(_SRC)
    if (_SRC / "fast_shared" / "bench.py").is_file():
        if not sys.path or sys.path[0] != _src_str:
            sys.path.insert(0, _src_str)
        for _mod_name in list(sys.modules):
            if _mod_name == "fast_shared" or _mod_name.startswith("fast_shared."):
                sys.modules.pop(_mod_name, None)
    elif _src_str not in sys.path:
        sys.path.insert(0, _src_str)
    from fast_shared.bench import (
        DEFAULT_ROOFLINE_BW_SANITY_MULTIPLIER,
        SUSPECT_DCE_OR_CACHE_HIT_CODE,
        check_roofline_bw_sanity,
        check_system_quiescence,
        check_tensor_dtypes,
        clear_mlx_arena,
        collect_env_telemetry,
        cos_sim,
        get_unified_memory_footprint,
        interleaved_abba,
        main,
        peak_footprint_gb,
        resolve_host_dram_roofline,
        wired_limit,
    )

__all__ = [
    "DEFAULT_ROOFLINE_BW_SANITY_MULTIPLIER",
    "SUSPECT_DCE_OR_CACHE_HIT_CODE",
    "check_roofline_bw_sanity",
    "check_system_quiescence",
    "check_tensor_dtypes",
    "clear_mlx_arena",
    "collect_env_telemetry",
    "cos_sim",
    "get_unified_memory_footprint",
    "interleaved_abba",
    "main",
    "peak_footprint_gb",
    "resolve_host_dram_roofline",
    "wired_limit",
]

if __name__ == "__main__":
    main()
