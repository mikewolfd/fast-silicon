"""Shared package-home, HF snapshot, Core ML, Core AI, and pplx-context-mlx path resolvers (zero MLX imports)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FAST_SHARED_SRC = _REPO_ROOT / "packages" / "fast-shared" / "src"
if _FAST_SHARED_SRC.is_dir() and str(_FAST_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_FAST_SHARED_SRC))

from fast_shared.bench import resolve_hf_snapshot, resolve_package_home

# Open Hugging Face Core ML repositories paired against `fast-silicon` packages.
COREML_REPO_IDS: dict[str, str] = {
    "coreml-bge-small": "sidekickd/bge-small-en-v1.5-coreml",
    "coreml-embeddinggemma-2-fp16": "FluidInference/embeddinggemma-2-coreml",
    "coreml-embeddinggemma-2-int8": "OpenInfinity/embeddinggemma-2-coreml-int8",
    "coreml-laya": "NMTZ/laya-typed-decisions-421m-coreml-ane",
    "coreml-kev-0.8b": "FluidInference/kev-0.8b-coreml",
}


def resolve_pplx_mlx_path(explicit: str | Path | None = None) -> Path | None:
    """Resolve local checkout of ``pplx-context-mlx`` when available."""
    raw = explicit or os.environ.get("PPLX_CONTEXT_MLX_PATH")
    candidates = (
        [Path(raw).expanduser()]
        if raw
        else [
            _REPO_ROOT.parent / "forks" / "pplx-context-mlx",
            Path.home() / "Work" / "forks" / "pplx-context-mlx",
        ]
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def resolve_coreai_python(explicit: str | Path | None = None) -> Path | None:
    """Resolve Python interpreter with Apple ``coreai.runtime`` when installed."""
    raw = explicit or os.environ.get("FAST_SILICON_COREAI_PYTHON")
    candidates = (
        [Path(raw).expanduser().absolute()]
        if raw
        else [
            Path.home() / "Work" / "coreai-bench" / "coreai-models" / ".venv" / "bin" / "python",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def resolve_coreai_bundle(subpath: str, explicit_root: str | Path | None = None) -> Path | None:
    """Resolve an exported Apple CoreAI ``.aimodel`` parent bundle directory if present."""
    raw = explicit_root or os.environ.get("FAST_SILICON_COREAI_EXPORTS")
    roots = [Path(raw).expanduser()] if raw else [Path.home() / "Work" / "coreai-bench" / "exports"]
    for root in roots:
        cand = root / subpath
        if cand.is_dir():
            return cand
    return None


def resolve_coreml_cache_dir(explicit_root: str | Path | None = None) -> Path:
    """Resolve persistent cache root for materialized / compiled Core ML ``.mlmodelc`` bundles."""
    raw = explicit_root or os.environ.get("FAST_SILICON_COREML_CACHE_DIR")
    return Path(raw).expanduser() if raw else (Path.home() / ".cache" / "fast-silicon" / "coreml_compiled")


def materialize_coreml_bundle(src_dir: Path, dst_dir: Path) -> Path:
    """Materialize a Core ML ``.mlpackage`` or ``.mlmodelc`` resolving HF cache symlinks via hardlinks."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for root, _, files in os.walk(src_dir):
        rel = Path(root).relative_to(src_dir)
        (dst_dir / rel).mkdir(parents=True, exist_ok=True)
        for fn in files:
            src = (Path(root) / fn).resolve()
            dst = dst_dir / rel / fn
            if dst.exists():
                continue
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
    return dst_dir


def resolve_coreml_compiled_model(
    repo_id: str,
    rel_model_path: str | Path,
    *,
    cache_root: str | Path | None = None,
) -> tuple[Path, float]:
    """Return ``(compiled_mlmodelc_path, compile_sec)`` with symlink-free ANE-safe caching."""
    snap = resolve_hf_snapshot(repo_id)
    if snap is None:
        raise FileNotFoundError(f"Missing cached HF snapshot for {repo_id}")
    rel_p = Path(rel_model_path)
    src_path = snap / rel_p
    if not src_path.exists():
        raise FileNotFoundError(f"Missing Core ML artifact {rel_p} inside {snap}")

    repo_slug = repo_id.replace("/", "--")
    rel_slug = rel_p.as_posix().replace("/", "__")
    for suffix in (".mlpackage", ".mlmodelc"):
        if rel_slug.endswith(suffix):
            rel_slug = rel_slug[: -len(suffix)]
    dst_parent = resolve_coreml_cache_dir(cache_root) / repo_slug / snap.name
    dst_mc = dst_parent / f"{rel_slug}.mlmodelc"
    if dst_mc.is_dir() and (dst_mc / "coremldata.bin").exists():
        return dst_mc, 0.0

    dst_parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if src_path.suffix not in (".mlmodelc", ".mlpackage"):
        raise ValueError(f"Expected .mlpackage or .mlmodelc, got {src_path}")

    compile_sec = 0.0
    with tempfile.TemporaryDirectory(dir=dst_parent, prefix=".prepare-") as temp:
        staged = Path(temp) / dst_mc.name
        if src_path.suffix == ".mlmodelc":
            materialize_coreml_bundle(src_path, staged)
        else:
            import coremltools as ct

            package = materialize_coreml_bundle(src_path, Path(temp) / src_path.name)
            ct.utils.compile_model(str(package), destination_path=str(staged))
            compile_sec = round(time.perf_counter() - t0, 4)
        if not (staged / "coremldata.bin").is_file():
            raise ValueError(f"Incomplete compiled Core ML bundle: {src_path}")
        try:
            staged.rename(dst_mc)
        except OSError:
            if not (dst_mc / "coremldata.bin").is_file():
                raise
    return dst_mc, compile_sec


__all__ = [
    "COREML_REPO_IDS",
    "materialize_coreml_bundle",
    "resolve_coreai_bundle",
    "resolve_coreai_python",
    "resolve_coreml_cache_dir",
    "resolve_coreml_compiled_model",
    "resolve_hf_snapshot",
    "resolve_package_home",
    "resolve_pplx_mlx_path",
]
