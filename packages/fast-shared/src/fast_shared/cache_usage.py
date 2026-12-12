"""Normalize per-request cache counts across engine items, stream frames and batch stats."""
from collections.abc import Mapping
from typing import Any

READ_FIELDS = ("cache_read_input_tokens", "cached_tokens", "prefix_reused_tokens", "reused_tokens")
WRITE_FIELDS = ("cache_creation_input_tokens", "prefix_written_tokens", "cache_creation_tokens")


def cache_count(source: Any, fields: tuple[str, ...] = READ_FIELDS) -> int | None:
    """Distinguish an explicit miss from a missing counter. Never read lifetime totals."""
    if source is None or isinstance(source, str):
        return None
    mapping = isinstance(source, Mapping)
    for name in fields:
        value = source.get(name) if mapping else getattr(source, name, None)
        if value is not None and not isinstance(value, bool):
            try:
                return max(0, int(value))
            except (TypeError, ValueError, OverflowError):
                continue
    return None


def client_stats(stats: Mapping[str, Any] | None, requests: int) -> dict[str, Any]:
    """Suppress batch-wide counts when splitting results across independent requests."""
    result = dict(stats or {})
    if requests > 1:
        for field in (*READ_FIELDS, *WRITE_FIELDS):
            result.pop(field, None)
    return result
