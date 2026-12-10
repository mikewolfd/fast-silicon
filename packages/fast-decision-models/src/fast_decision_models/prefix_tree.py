"""Lazy PEP-562 compatibility re-export shim for `fast_shared.prefix_tree`.

Keeps bare `import fast_decision_models.prefix_tree` 100% stdlib-only under `-B -I -S`
without eagerly importing `fast_shared` / `numpy` / `mlx`, while resolving every runtime
attribute directly to the canonical `fast_shared.prefix_tree` symbol.
"""

from __future__ import annotations

from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fast_shared.prefix_tree import (
        DEFAULT_ADMISSION_MIN_HITS as DEFAULT_ADMISSION_MIN_HITS,
        DEFAULT_ADMISSION_WINDOW as DEFAULT_ADMISSION_WINDOW,
        DEFAULT_CHUNK_TOKENS as DEFAULT_CHUNK_TOKENS,
        DEFAULT_CIRCUIT_BREAKER_MIN_LOOKUPS as DEFAULT_CIRCUIT_BREAKER_MIN_LOOKUPS,
        DEFAULT_MIN_HIT_RATE as DEFAULT_MIN_HIT_RATE,
        DEFAULT_ROLLING_WINDOW as DEFAULT_ROLLING_WINDOW,
        ROOT_KEY as ROOT_KEY,
        PrefixMatch as PrefixMatch,
        PrefixTree as PrefixTree,
        chain_key as chain_key,
        dequantize_gdn_state_block32 as dequantize_gdn_state_block32,
        payload_nbytes as payload_nbytes,
        quantize_gdn_state_block32 as quantize_gdn_state_block32,
        recommended_prefix_budget_bytes as recommended_prefix_budget_bytes,
        snapshot_boundaries as snapshot_boundaries,
    )

__all__ = [
    "DEFAULT_ADMISSION_MIN_HITS",
    "DEFAULT_ADMISSION_WINDOW",
    "DEFAULT_CHUNK_TOKENS",
    "DEFAULT_CIRCUIT_BREAKER_MIN_LOOKUPS",
    "DEFAULT_MIN_HIT_RATE",
    "DEFAULT_ROLLING_WINDOW",
    "ROOT_KEY",
    "PrefixMatch",
    "PrefixTree",
    "chain_key",
    "dequantize_gdn_state_block32",
    "payload_nbytes",
    "quantize_gdn_state_block32",
    "recommended_prefix_budget_bytes",
    "snapshot_boundaries",
]


def _load_shared_prefix_tree() -> Any:
    cached = sys.modules.get("fast_shared.prefix_tree")
    if cached is not None:
        return cached
    try:
        return import_module("fast_shared.prefix_tree")
    except ModuleNotFoundError:
        parents = Path(__file__).resolve().parents
        if len(parents) > 3:
            candidate = parents[3] / "fast-shared" / "src" / "fast_shared" / "prefix_tree.py"
            if candidate.is_file():
                mod_name = "_fast_shared_prefix_tree_isolated"
                existing = sys.modules.get(mod_name)
                if existing is not None:
                    return existing
                spec = spec_from_file_location(mod_name, candidate)
                if spec is not None and spec.loader is not None:
                    mod = module_from_spec(spec)
                    sys.modules[mod_name] = mod
                    try:
                        spec.loader.exec_module(mod)
                    except BaseException:
                        sys.modules.pop(mod_name, None)
                        raise
                    return mod
        raise


def __getattr__(name: str) -> Any:
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = _load_shared_prefix_tree()
    if name in __all__ or name in getattr(mod, "__all__", ()):
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
