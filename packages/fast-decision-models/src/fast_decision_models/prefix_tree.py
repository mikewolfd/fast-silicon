"""Thin compatibility wrapper delegating to `fast_shared.prefix_tree` (including `rollback_keys`).

Keeps bare `import fast_decision_models.prefix_tree` 100% stdlib-only via PEP 562 lazy
resolution so isolated `-B -I -S` startup checks do not pull in `fast_shared` / `numpy` / `mlx`,
while every runtime `PrefixTree` instance inherits `fast_shared.prefix_tree.PrefixTree`
(including `rollback_keys` and `attach_snapshot(..., rollback_keys_on_fail=...)`).
"""

from __future__ import annotations

from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from fast_shared.prefix_tree import (
        PrefixMatch as PrefixMatch,
        PrefixTree as _SharedPrefixTreeBase,
        chain_key as chain_key,
        dequantize_gdn_state_block32 as dequantize_gdn_state_block32,
        payload_nbytes as payload_nbytes,
        quantize_gdn_state_block32 as quantize_gdn_state_block32,
        recommended_prefix_budget_bytes as recommended_prefix_budget_bytes,
        snapshot_boundaries as snapshot_boundaries,
    )

ROOT_KEY: str = "root"
DEFAULT_CHUNK_TOKENS: int = 256
DEFAULT_ROLLING_WINDOW: int = 32
DEFAULT_MIN_HIT_RATE: float = 0.15
DEFAULT_CIRCUIT_BREAKER_MIN_LOOKUPS: int = 16
DEFAULT_ADMISSION_MIN_HITS: int = 1
DEFAULT_ADMISSION_WINDOW: int = 4096

_DIRECT_SHARED_EXPORTS: frozenset[str] = frozenset(
    {
        "PrefixMatch",
        "chain_key",
        "dequantize_gdn_state_block32",
        "payload_nbytes",
        "quantize_gdn_state_block32",
        "recommended_prefix_budget_bytes",
        "snapshot_boundaries",
    }
)


def _load_shared_prefix_tree() -> Any:
    try:
        return import_module("fast_shared.prefix_tree")
    except ModuleNotFoundError:
        # Support isolated `-B -I -S` stdlib-only startup checks where only
        # `fast-decision-models/src` is on `sys.path` and `fast_shared/__init__.py`
        # (which eagerly imports numpy) is unavailable.
        candidate = Path(__file__).resolve().parents[3] / "fast-shared" / "src" / "fast_shared" / "prefix_tree.py"
        if candidate.is_file():
            mod_name = "_fast_shared_prefix_tree_isolated"
            existing = sys.modules.get(mod_name)
            if existing is not None:
                return existing
            spec = spec_from_file_location(mod_name, candidate)
            if spec is not None and spec.loader is not None:
                mod = module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                return mod
        raise


def _build_prefix_tree_class() -> type[Any]:
    shared_mod = _load_shared_prefix_tree()
    shared_cls = shared_mod.PrefixTree
    module_globals = globals()

    class PrefixTree(shared_cls):  # type: ignore[misc, valid-type]
        """Compatibility subclass of `fast_shared.prefix_tree.PrefixTree` with `rollback_keys`."""

        def __init__(
            self,
            *,
            chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
            byte_budget: int = 256 * (1 << 20),
            rolling_window: int = DEFAULT_ROLLING_WINDOW,
            min_hit_rate: float = DEFAULT_MIN_HIT_RATE,
            circuit_breaker_min_lookups: int = DEFAULT_CIRCUIT_BREAKER_MIN_LOOKUPS,
            admission_min_hits: int = DEFAULT_ADMISSION_MIN_HITS,
            admission_window: int = DEFAULT_ADMISSION_WINDOW,
        ) -> None:
            if int(admission_min_hits) < 1:
                raise ValueError(f"admission_min_hits must be >= 1, got {admission_min_hits}")
            if int(admission_window) < 1:
                raise ValueError(f"admission_window must be >= 1, got {admission_window}")
            super().__init__(
                chunk_tokens=chunk_tokens,
                byte_budget=byte_budget,
                rolling_window=rolling_window,
                min_hit_rate=min_hit_rate,
                circuit_breaker_min_lookups=circuit_breaker_min_lookups,
                admission_min_hits=admission_min_hits,
                admission_window=admission_window,
            )

        def admit_prefix(
            self,
            tokens: Sequence[int],
            *,
            profile: str = "auto",
            sightings: int = 1,
            admission_min_hits: int | None = None,
        ) -> bool:
            """Gate snapshot writes behind bounded sightings while keeping interactive bypass."""
            prof_norm = str(profile).strip().lower()
            if prof_norm in ("off", "never", "disabled", "none"):
                return False
            if self.byte_budget <= 0:
                return False
            if prof_norm == "interactive":
                return True
            if self.circuit_breaker_open:
                return False
            eff_min = self.admission_min_hits if admission_min_hits is None else max(1, int(admission_min_hits))
            if eff_min <= 1 or len(tokens) < self.chunk_tokens:
                return True
            return bool(
                super().admit_prefix(
                    tokens,
                    profile=profile,
                    sightings=sightings,
                    admission_min_hits=admission_min_hits,
                )
            )

        def insert(self, *args: Any, **kwargs: Any) -> str | None:
            local_ck = module_globals.get("chain_key")
            shared_ck = shared_mod.chain_key
            if local_ck is None or local_ck is shared_ck:
                return super().insert(*args, **kwargs)
            with self._lock:
                shared_mod.chain_key = local_ck
                try:
                    return super().insert(*args, **kwargs)
                finally:
                    shared_mod.chain_key = shared_ck

        def match(self, *args: Any, **kwargs: Any) -> Any:
            local_ck = module_globals.get("chain_key")
            shared_ck = shared_mod.chain_key
            if local_ck is None or local_ck is shared_ck:
                return super().match(*args, **kwargs)
            with self._lock:
                shared_mod.chain_key = local_ck
                try:
                    return super().match(*args, **kwargs)
                finally:
                    shared_mod.chain_key = shared_ck

    PrefixTree.__module__ = __name__
    return PrefixTree


def __getattr__(name: str) -> Any:
    if name == "PrefixTree":
        cls = _build_prefix_tree_class()
        globals()["PrefixTree"] = cls
        return cls
    if name in _DIRECT_SHARED_EXPORTS:
        val = getattr(_load_shared_prefix_tree(), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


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
    "payload_nbytes",
    "recommended_prefix_budget_bytes",
    "snapshot_boundaries",
]
