"""fast-bge-small: Apple Silicon & portable CPU BGE-small-en-v1.5 inference engine."""

from __future__ import annotations

from typing import Any

from .cpu_query import BgeCpuEncoder
from .engine import FastBgeSmall
from .paths import RepoPaths, resolve_home, resolve_paths
from .tokenizer import BGE_QUERY_PREFIX, FastBgeTokenizer

__all__ = [
    "BGE_QUERY_PREFIX",
    "BgeCpuEncoder",
    "FastBgeSmall",
    "FastBgeSmallGPU",
    "FastBgeTokenizer",
    "RepoPaths",
    "pack_sequences",
    "resolve_home",
    "resolve_paths",
]

__version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    if name in ("FastBgeSmallGPU", "pack_sequences"):
        from . import gpu as _gpu  # noqa: PLC0415

        return getattr(_gpu, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
