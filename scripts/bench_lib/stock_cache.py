"""Content-addressed stock MLX baseline cache (read-only committed baselines + read/write local cache)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMMITTED_BASELINES_REL = Path("docs") / "benchmarks" / "baselines"
DEFAULT_LOCAL_CACHE_REL = Path("artifacts") / "stock_cache"

CANONICAL_KEY_FIELDS: tuple[str, ...] = (
    "stock_pkg",
    "model_snapshot_sha",
    "manifest_sha",
    "lock_sha",
    "chip",
    "mem_gb",
    "macos_ver",
    "mlx_ver",
    "backend_pkg_ver",
    "omlx_patched",
    "length_sorted",
    "batch_size",
)


def _normalize_batch_size(batch_size: int | str | None) -> int | str | None:
    if batch_size is None:
        return None
    if isinstance(batch_size, bool):
        raise TypeError("batch_size must be an int, str, or None, not bool")
    if isinstance(batch_size, int):
        return int(batch_size)
    raw = str(batch_size).strip()
    if raw.isascii() and raw.isdigit():
        return int(raw)
    return raw


_UNSAFE_CACHE_KEY_TOKENS: tuple[str, ...] = ("/", "\\", "..", "*", "?", "[", "]")


def _validate_cache_key_str(raw: str, *, allow_empty: bool = False) -> str:
    key = str(raw).strip()
    if not key:
        if allow_empty:
            return ""
        raise ValueError("cache_key must be non-empty")
    for tok in _UNSAFE_CACHE_KEY_TOKENS:
        if tok in key:
            raise ValueError(f"Invalid cache_key {raw!r}: contains disallowed path/glob token {tok!r}")
    return key


def _slugify(raw: str) -> str:
    s = re.sub(r"[^a-z0-9._-]+", "-", str(raw).strip().lower()).strip("-")
    return s or "unknown"


def chip_slug(chip: str) -> str:
    """Normalize a chip identifier (e.g. ``'Apple M4 Pro'``) to a safe directory slug."""
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", str(chip).strip().lower())).strip("-") or "unknown"


@dataclass(frozen=True)
class StockCacheKey:
    """Full 12-field canonical identity for a stock MLX baseline run."""

    stock_pkg: str
    model_snapshot_sha: str
    manifest_sha: str
    lock_sha: str
    chip: str
    mem_gb: float | int
    macos_ver: str
    mlx_ver: str
    backend_pkg_ver: str
    omlx_patched: bool
    length_sorted: bool
    batch_size: int | str | None

    def canonical_dict(self) -> dict[str, Any]:
        mem_f = float(self.mem_gb)
        if not math.isfinite(mem_f) or mem_f < 0.0:
            raise ValueError(f"mem_gb must be finite and >= 0, got {self.mem_gb!r}")
        return {
            "stock_pkg": str(self.stock_pkg).strip(),
            "model_snapshot_sha": str(self.model_snapshot_sha).strip(),
            "manifest_sha": str(self.manifest_sha).strip(),
            "lock_sha": str(self.lock_sha).strip(),
            "chip": str(self.chip).strip(),
            "mem_gb": round(mem_f, 2),
            "macos_ver": str(self.macos_ver).strip(),
            "mlx_ver": str(self.mlx_ver).strip(),
            "backend_pkg_ver": str(self.backend_pkg_ver).strip(),
            "omlx_patched": bool(self.omlx_patched),
            "length_sorted": bool(self.length_sorted),
            "batch_size": _normalize_batch_size(self.batch_size),
        }

    def digest(self) -> str:
        raw = json.dumps(
            self.canonical_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def make_stock_cache_key(
    stock_pkg: str,
    model_snapshot_sha: str,
    manifest_sha: str,
    lock_sha: str,
    chip: str,
    mem_gb: float | int,
    macos_ver: str,
    mlx_ver: str,
    backend_pkg_ver: str,
    omlx_patched: bool,
    length_sorted: bool,
    batch_size: int | str | None,
) -> str:
    """Return the deterministic 64-char SHA-256 content-addressed cache key for the full 12-field tuple."""
    return StockCacheKey(
        stock_pkg=stock_pkg,
        model_snapshot_sha=model_snapshot_sha,
        manifest_sha=manifest_sha,
        lock_sha=lock_sha,
        chip=chip,
        mem_gb=mem_gb,
        macos_ver=macos_ver,
        mlx_ver=mlx_ver,
        backend_pkg_ver=backend_pkg_ver,
        omlx_patched=omlx_patched,
        length_sorted=length_sorted,
        batch_size=batch_size,
    ).digest()


def _resolve_root(repo_root: str | Path | None) -> Path:
    return Path(repo_root).expanduser().resolve() if repo_root is not None else _REPO_ROOT


def _cache_filename(key_hex: str, stock_pkg: str | None = None) -> str:
    if stock_pkg and str(stock_pkg).strip():
        return f"{_slugify(stock_pkg)}__{key_hex}.json"
    return f"{key_hex}.json"


def _read_matching_entry(path: Path, expected_key: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(doc, dict) or doc.get("cache_key") != expected_key:
        return None
    return doc


def _find_in_dir(search_dir: Path, key_hex: str, stock_pkg: str | None) -> tuple[dict[str, Any], Path] | None:
    if not search_dir.is_dir():
        return None
    candidates: list[Path] = []
    if stock_pkg:
        candidates.append(search_dir / _cache_filename(key_hex, stock_pkg))
    candidates.append(search_dir / f"{key_hex}.json")
    for cand in candidates:
        doc = _read_matching_entry(cand, key_hex)
        if doc is not None:
            return doc, cand
    for cand in sorted(search_dir.glob(f"*__{key_hex}.json")):
        doc = _read_matching_entry(cand, key_hex)
        if doc is not None:
            return doc, cand
    return None


def lookup_stock_baseline(
    cache_key: str | StockCacheKey,
    *,
    stock_pkg: str | None = None,
    chip: str | None = None,
    refresh: bool = False,
    repo_root: str | Path | None = None,
    local_cache_dir: str | Path | None = None,
    committed_baselines_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Look up a cached stock MLX baseline entry by exact content-addressed key.

    When ``refresh=True``, bypasses all caches and returns ``None``.
    Searches local read/write cache (``artifacts/stock_cache/``) first so freshly refreshed
    entries take precedence, then falls back to read-only committed baselines
    (``docs/benchmarks/baselines/<chip>/``).
    """
    if refresh:
        return None

    if isinstance(cache_key, StockCacheKey):
        key_hex = cache_key.digest()
        eff_pkg = stock_pkg or cache_key.stock_pkg
        eff_chip = chip or cache_key.chip
    else:
        key_hex = _validate_cache_key_str(cache_key, allow_empty=True)
        eff_pkg = stock_pkg
        eff_chip = chip
    if not key_hex:
        return None

    root = _resolve_root(repo_root)
    local_dir = (
        Path(local_cache_dir).expanduser().resolve()
        if local_cache_dir is not None
        else (root / DEFAULT_LOCAL_CACHE_REL)
    )
    hit = _find_in_dir(local_dir, key_hex, eff_pkg)
    if hit is not None:
        doc, path = hit
        return {**doc, "cache_source": "local_cache", "cache_path": str(path)}

    committed_base = (
        Path(committed_baselines_dir).expanduser().resolve()
        if committed_baselines_dir is not None
        else (root / DEFAULT_COMMITTED_BASELINES_REL)
    )
    if committed_base.is_dir():
        search_dirs: list[Path] = []
        if eff_chip:
            c_slug = chip_slug(eff_chip)
            search_dirs.append(committed_base / c_slug)
            if str(eff_chip).strip() != c_slug:
                search_dirs.append(committed_base / str(eff_chip).strip())
        search_dirs.append(committed_base)
        search_dirs.extend(sorted(p for p in committed_base.iterdir() if p.is_dir()))
        seen: set[Path] = set()
        for sdir in search_dirs:
            if sdir in seen:
                continue
            seen.add(sdir)
            hit = _find_in_dir(sdir, key_hex, eff_pkg)
            if hit is not None:
                doc, path = hit
                return {**doc, "cache_source": "committed_baseline", "cache_path": str(path)}
    return None


def store_stock_baseline(
    cache_key: str | StockCacheKey,
    payload: Any,
    *,
    stock_pkg: str | None = None,
    key_fields: Mapping[str, Any] | None = None,
    repo_root: str | Path | None = None,
    local_cache_dir: str | Path | None = None,
) -> Path:
    """Atomically persist a stock MLX baseline entry into the read/write local cache (``artifacts/stock_cache/``).

    Never writes into read-only committed baselines under ``docs/benchmarks/baselines/``.
    """
    if isinstance(cache_key, StockCacheKey):
        key_hex = cache_key.digest()
        eff_pkg = stock_pkg or cache_key.stock_pkg
        eff_fields = dict(key_fields) if key_fields is not None else cache_key.canonical_dict()
    else:
        key_hex = _validate_cache_key_str(cache_key, allow_empty=False)
        eff_fields = dict(key_fields) if key_fields is not None else None
        eff_pkg = stock_pkg or (str(eff_fields["stock_pkg"]) if eff_fields and "stock_pkg" in eff_fields else None)

    root = _resolve_root(repo_root)
    local_dir = (
        Path(local_cache_dir).expanduser().resolve()
        if local_cache_dir is not None
        else (root / DEFAULT_LOCAL_CACHE_REL)
    )
    local_dir.mkdir(parents=True, exist_ok=True)
    dest = local_dir / _cache_filename(key_hex, eff_pkg)

    envelope: dict[str, Any] = {
        "schema_version": 1,
        "cache_key": key_hex,
        "stock_pkg": eff_pkg,
        "stored_at_epoch": int(time.time()),
        "payload": payload,
    }
    if eff_fields is not None:
        envelope["key_fields"] = eff_fields

    serialized = json.dumps(envelope, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.tmp.", dir=str(local_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as fp:
            fp.write(serialized)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)
    return dest


__all__ = [
    "CANONICAL_KEY_FIELDS",
    "DEFAULT_COMMITTED_BASELINES_REL",
    "DEFAULT_LOCAL_CACHE_REL",
    "StockCacheKey",
    "chip_slug",
    "lookup_stock_baseline",
    "make_stock_cache_key",
    "store_stock_baseline",
]
