"""Zero-MLX OCR model path resolution: staged OvisOCR3 default, OvisOCR2 fallback, SHA-256 verification, and v7final GFM preset."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

DEFAULT_OVIS_REPO: str = "mlx-community/OvisOCR2-8bit"
DEFAULT_OVIS_GFM_REPO: str = "mikewolfd/OvisOCR2-8bit-gfm"

# OvisOCR3 (`ATH-MaaS/OvisOCR3`, Apache-2.0, same Qwen3.5-0.8B architecture, tokenizer, chat template and image
# preprocessing as OvisOCR2) has no vetted Hub MLX build. Stage it deterministically via:
#   python scripts/setup_all.py --packages ocr --ocr-model ovisocr3
# which converts a writable copy of the `ATH-MaaS/OvisOCR3` snapshot with the OvisOCR2-8bit recipe
# (8-bit affine, group 64, vision tower BF16) into `$HOME/.cache/fast-silicon/ovisocr3_8bit` and writes
# `sha256_manifest.json`. (Hub cache's read-only tokenizer.json makes direct conversion fail.)
# When staged it is the default model; when absent, resolution falls back to `DEFAULT_OVIS_REPO` (OvisOCR2-8bit).
OVIS3_SOURCE_REPO: str = "ATH-MaaS/OvisOCR3"
OVIS3_MODEL_DIR_ENV: str = "FAST_OCR_OVIS3_MODEL_DIR"
OVIS3_LOCAL_DIRNAME: str = "ovisocr3_8bit"
OVIS3_MANIFEST_FILENAME: str = "sha256_manifest.json"
OVIS3_CONVERSION_RECIPE: dict[str, Any] = {
    "source_repo": OVIS3_SOURCE_REPO,
    "q_bits": 8,
    "q_group_size": 64,
    "q_mode": "affine",
}

# x4v mixed-precision OvisOCR3 (fs-yqqk, promoted 2026-12-04): the 8-bit recipe with interior MLPs
# (layers 1..N-2) requantized W4-g64 and the tied embed/head W6-g64, both from the BF16 source, plus a
# sidecar W4-g64 copy of the leading Latin head-slice rows (`SCRIPT_HEAD_LEAD_FILENAME`) scored on routed
# steps with the engine's existing <4.0-margin / raw-byte fallback to the W6 full head. Measured on the
# base M5: 1.205x vs the 8-bit stock wall, output byte-identical to the all-W6-head arm on all 22 probe
# documents, FinTabNet and CJK unchanged, lower end-of-run memory. Stage via `python -m fast_ocr.convert_x4v`
# on a machine holding both the staged 8-bit dir and the BF16 source snapshot. When staged it is preferred
# over the 8-bit dir for the default and `ovisocr3` presets; GDN/attention projections stay 8-bit (a W6
# re-scope of those is gated behind its own probe).
OVIS3_X4V_MODEL_DIR_ENV: str = "FAST_OCR_OVIS3_X4V_MODEL_DIR"
OVIS3_X4V_LOCAL_DIRNAME: str = "ovisocr3_x4v"
SCRIPT_HEAD_LEAD_FILENAME: str = "script_head_lead_w4.safetensors"
OVIS3_X4V_CONVERSION_RECIPE: dict[str, Any] = {
    "source_repo": OVIS3_SOURCE_REPO,
    "base_recipe": dict(OVIS3_CONVERSION_RECIPE),
    "interior_mlp_bits": 4,
    "interior_mlp_layers": "1..num_hidden_layers-2",
    "tied_embed_head_bits": 6,
    "script_head_lead_bits": 4,
    "q_group_size": 64,
    "q_mode": "affine",
    "ticket": "fs-yqqk",
}

OCR_MODEL_PRESETS: dict[str, str] = {
    "ovis": DEFAULT_OVIS_REPO,
    "ovisocr2": DEFAULT_OVIS_REPO,
    "ovis2": DEFAULT_OVIS_REPO,
    "ovis-gfm": DEFAULT_OVIS_GFM_REPO,
    "ovisocr2-gfm": DEFAULT_OVIS_GFM_REPO,
    "v7final": DEFAULT_OVIS_GFM_REPO,
    "nuextract": "numind/NuExtract3-mlx-4bits",
    "nuextract3": "numind/NuExtract3-mlx-4bits",
}

OCR_PRESET_FALLBACKS: dict[str, tuple[str, ...]] = {
    "nuextract": ("mlx-community/NuExtract3-bf16",),
    "nuextract3": ("mlx-community/NuExtract3-bf16",),
}

_GFM_PRESETS: frozenset[str] = frozenset({"ovis-gfm", "ovisocr2-gfm", "v7final"})
OVIS3_PRESET_ALIASES: frozenset[str] = frozenset({"ovisocr3", "ovis3"})
_OVIS3_PRESETS: frozenset[str] = OVIS3_PRESET_ALIASES
# Presets that require the staged x4v mixed-precision conversion (no 8-bit fallback).
_OVIS3_X4V_PRESETS: frozenset[str] = frozenset({"ovisocr3-x4v", "ovis3-x4v", "x4v"})
# Presets that follow the default model: staged OvisOCR3, else OvisOCR2-8bit.
_DEFAULT_OVIS_PRESETS: frozenset[str] = frozenset({"", "ovis"})
_BASE_OVIS_PRESETS: frozenset[str] = frozenset({"", "ovis", "ovisocr2", "ovis2"})


def _hub_roots() -> tuple[Path, ...]:
    roots: list[Path] = []
    hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hub_cache:
        roots.append(Path(hub_cache).expanduser())
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        roots.append(Path(hf_home).expanduser() / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    deduped: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root not in seen:
            seen.add(root)
            deduped.append(root)
    return tuple(deduped)


def _is_complete_ocr_model_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "config.json").is_file()
        and (path / "tokenizer.json").is_file()
        and any(path.glob("*.safetensors"))
    )


def compute_file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream a file in chunks and return its lowercase SHA-256 hex digest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _core_model_manifest_files(model_dir: Path) -> list[str]:
    """Return sorted relative core model filenames to include in a SHA-256 manifest."""
    names: list[str] = []
    for fixed in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
        if (model_dir / fixed).is_file():
            names.append(fixed)
    for st in sorted(model_dir.glob("*.safetensors")):
        if st.is_file():
            names.append(st.name)
    return sorted(dict.fromkeys(names))


def write_model_sha256_manifest(
    model_dir: Path | str,
    *,
    source_repo: str = OVIS3_SOURCE_REPO,
    recipe: Mapping[str, Any] | None = None,
    manifest_name: str = OVIS3_MANIFEST_FILENAME,
) -> Path:
    """Compute SHA-256 checksums for core model files and atomically write `sha256_manifest.json`."""
    root = Path(model_dir).expanduser().resolve()
    if not _is_complete_ocr_model_dir(root):
        raise FileNotFoundError(f"Cannot write SHA-256 manifest for incomplete OCR model directory: {root}")
    rel_files = _core_model_manifest_files(root)
    files_map = {rel: compute_file_sha256(root / rel) for rel in rel_files}
    payload: dict[str, Any] = {
        "schema_version": 1,
        "source_repo": source_repo,
        "recipe": dict(recipe) if recipe is not None else dict(OVIS3_CONVERSION_RECIPE),
        "files": files_map,
    }
    manifest_path = root / manifest_name
    fd, tmp_name = tempfile.mkstemp(prefix=f".{manifest_name}.", suffix=".tmp", dir=str(root))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_path, manifest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return manifest_path


def verify_model_sha256_manifest(
    model_dir: Path | str,
    *,
    expected_hashes: Mapping[str, str] | None = None,
    require_manifest: bool = False,
    manifest_name: str = OVIS3_MANIFEST_FILENAME,
) -> dict[str, Any]:
    """Verify core model files against `expected_hashes` or `<model_dir>/sha256_manifest.json`."""
    root = Path(model_dir).expanduser().resolve()
    complete = _is_complete_ocr_model_dir(root)
    manifest_path = root / manifest_name
    manifest_present = manifest_path.is_file()

    expected_map: dict[str, str] = {}
    if expected_hashes is not None:
        expected_map = {str(k): str(v).strip().lower() for k, v in expected_hashes.items()}
    elif manifest_present:
        try:
            raw_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {
                "ok": False,
                "verified": False,
                "manifest_present": True,
                "checked_files": 0,
                "mismatches": [],
                "missing": [],
                "digests": {},
                "error": f"Failed to parse {manifest_name}: {exc}",
            }
        raw_files = raw_doc.get("files") if isinstance(raw_doc, Mapping) else None
        if not isinstance(raw_files, Mapping) or not raw_files:
            return {
                "ok": False,
                "verified": False,
                "manifest_present": True,
                "checked_files": 0,
                "mismatches": [],
                "missing": [],
                "digests": {},
                "error": f"Invalid or empty `files` mapping in {manifest_name}",
            }
        expected_map = {str(k): str(v).strip().lower() for k, v in raw_files.items()}
    else:
        if require_manifest:
            return {
                "ok": False,
                "verified": False,
                "manifest_present": False,
                "checked_files": 0,
                "mismatches": [],
                "missing": [manifest_name],
                "digests": {},
                "error": f"{manifest_name} not found in {root}",
            }
        return {
            "ok": complete,
            "verified": False,
            "manifest_present": False,
            "checked_files": 0,
            "mismatches": [],
            "missing": [] if complete else ["incomplete_model_dir"],
            "digests": {},
        }

    missing: list[str] = []
    mismatches: list[dict[str, str]] = []
    digests: dict[str, str] = {}
    for rel, exp in sorted(expected_map.items()):
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            mismatches.append({"file": rel, "expected": exp, "actual": "<invalid-path>"})
            continue
        target = (root / rel_path).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            mismatches.append({"file": rel, "expected": exp, "actual": "<outside-model-dir>"})
            continue
        if not target.is_file():
            missing.append(rel)
            continue
        actual = compute_file_sha256(target)
        digests[rel] = actual
        if actual != exp:
            mismatches.append({"file": rel, "expected": exp, "actual": actual})

    ok = complete and len(expected_map) > 0 and not missing and not mismatches
    return {
        "ok": ok,
        "verified": ok,
        "manifest_present": manifest_present,
        "checked_files": len(digests),
        "mismatches": mismatches,
        "missing": missing,
        "digests": digests,
    }


def _find_local_hf_snapshot(repo_id: str) -> Path | None:
    slug = "models--" + repo_id.replace("/", "--")
    for hub_root in _hub_roots():
        hub_snaps = hub_root / slug / "snapshots"
        if hub_snaps.is_dir():
            for snap in reversed(sorted(s for s in hub_snaps.iterdir() if s.is_dir())):
                if _is_complete_ocr_model_dir(snap):
                    return snap.resolve()
    return None


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _resolve_staged_dir(env_var: str, local_dirname: str, hub_repo: str | None = None) -> Path | None:
    """Return a locally staged checkpoint: `$env_var` (must be complete), else a Hub snapshot, else `$HOME/.cache/fast-silicon/<name>`."""
    env_dir = os.environ.get(env_var, "").strip()
    if env_dir:
        cand = Path(env_dir).expanduser()
        if _is_complete_ocr_model_dir(cand):
            return cand.resolve()
        raise FileNotFoundError(f"{env_var}={env_dir!r} does not point to a complete OCR model snapshot.")
    if hub_repo:
        local_snap = _find_local_hf_snapshot(hub_repo)
        if local_snap is not None:
            return local_snap
    cache_cand = Path.home() / ".cache" / "fast-silicon" / local_dirname
    if _is_complete_ocr_model_dir(cache_cand):
        return cache_cand.resolve()
    return None


def resolve_v7final_local_dir() -> Path | None:
    """Return a locally staged validated v7final merged 8-bit checkpoint if present on disk."""
    return _resolve_staged_dir("FAST_OCR_GFM_MODEL_DIR", "ovisocr2_merged_gfm_v7final_8bit", DEFAULT_OVIS_GFM_REPO)


def resolve_ovis3_local_dir(*, verify_sha256: bool = False, require_manifest: bool = False) -> Path | None:
    """Return the locally staged OvisOCR3 8-bit conversion (`$FAST_OCR_OVIS3_MODEL_DIR` or `$HOME/.cache/fast-silicon/ovisocr3_8bit`)."""
    cand = _resolve_staged_dir(OVIS3_MODEL_DIR_ENV, OVIS3_LOCAL_DIRNAME)
    if cand is not None and (verify_sha256 or require_manifest):
        chk = verify_model_sha256_manifest(cand, require_manifest=require_manifest)
        if not chk["ok"]:
            raise ValueError(
                f"OvisOCR3 SHA-256 verification failed at {cand}: "
                f"missing={chk['missing']}, mismatches={chk['mismatches']}, error={chk.get('error')}"
            )
    return cand


def resolve_ovis3_x4v_local_dir(*, verify_sha256: bool = False, require_manifest: bool = False) -> Path | None:
    """Return the staged x4v mixed-precision OvisOCR3 (`$FAST_OCR_OVIS3_X4V_MODEL_DIR` or `$HOME/.cache/fast-silicon/ovisocr3_x4v`)."""
    cand = _resolve_staged_dir(OVIS3_X4V_MODEL_DIR_ENV, OVIS3_X4V_LOCAL_DIRNAME)
    if cand is not None and not (cand / SCRIPT_HEAD_LEAD_FILENAME).is_file():
        raise FileNotFoundError(
            f"x4v model dir {cand} is missing {SCRIPT_HEAD_LEAD_FILENAME}; re-run `python -m fast_ocr.convert_x4v`."
        )
    if cand is not None and (verify_sha256 or require_manifest):
        chk = verify_model_sha256_manifest(cand, require_manifest=require_manifest)
        if not chk["ok"]:
            raise ValueError(
                f"OvisOCR3-x4v SHA-256 verification failed at {cand}: "
                f"missing={chk['missing']}, mismatches={chk['mismatches']}, error={chk.get('error')}"
            )
    return cand


def inspect_ocr_model_dir(
    model_dir: Path | str,
    *,
    requested: str | None = None,
    require_manifest: bool = False,
) -> dict[str, Any]:
    """Inspect a resolved OCR model directory without importing MLX."""
    root = Path(model_dir).expanduser().resolve()
    complete = _is_complete_ocr_model_dir(root)
    req_low = (requested or "").strip().lower()

    ovis3_dir: Path | None = None
    try:
        ovis3_dir = resolve_ovis3_local_dir()
    except FileNotFoundError:
        ovis3_dir = None
    v7_dir: Path | None = None
    try:
        v7_dir = resolve_v7final_local_dir()
    except FileNotFoundError:
        v7_dir = None
    x4v_dir: Path | None = None
    try:
        x4v_dir = resolve_ovis3_x4v_local_dir()
    except FileNotFoundError:
        x4v_dir = None

    if req_low in _OVIS3_X4V_PRESETS or (x4v_dir is not None and root == x4v_dir) or root.name == OVIS3_X4V_LOCAL_DIRNAME:
        resolved_preset = "ovisocr3-x4v"
    elif req_low in _OVIS3_PRESETS or (ovis3_dir is not None and root == ovis3_dir) or root.name == OVIS3_LOCAL_DIRNAME:
        resolved_preset = "ovisocr3-8bit"
    elif req_low in _GFM_PRESETS or (v7_dir is not None and root == v7_dir):
        resolved_preset = "v7final"
    elif req_low in {"ovisocr2", "ovis2"} or "ovisocr2" in str(root).lower():
        resolved_preset = "ovisocr2-8bit"
    elif req_low in {"nuextract", "nuextract3"} or "nuextract3" in str(root).lower():
        resolved_preset = "nuextract3"
    else:
        resolved_preset = "custom"

    model_type: str | None = None
    quantization: dict[str, Any] | None = None
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg, Mapping):
                mt = cfg.get("model_type")
                if isinstance(mt, str):
                    model_type = mt
                q_cfg = cfg.get("quantization") or cfg.get("quantization_config")
                if isinstance(q_cfg, Mapping):
                    quantization = {
                        k: q_cfg[k]
                        for k in ("bits", "group_size", "mode")
                        if k in q_cfg
                    }
        except Exception:
            pass

    sha = verify_model_sha256_manifest(root, require_manifest=require_manifest)
    return {
        "complete": complete,
        "resolved_preset": resolved_preset,
        "model_path": str(root),
        "model_type": model_type,
        "quantization": quantization,
        "sha256": sha,
    }


def resolve_ocr_model_dir(
    model_path_or_repo: str | Path | None = None,
    *,
    local_files_only: bool = True,
    prefer_gfm: bool | None = None,
    verify_sha256: bool = False,
) -> Path:
    """Resolve an OCR VLM snapshot path from local path, preset alias, staged OvisOCR3, or Hugging Face Hub cache."""
    raw = str(model_path_or_repo).strip() if model_path_or_repo is not None else os.environ.get("FAST_OCR_MODEL_DIR", "").strip()
    preset_key = raw.lower() if raw else ""

    want_gfm = (prefer_gfm if prefer_gfm is not None else _env_truthy("FAST_OCR_PREFER_GFM"))
    if preset_key in _GFM_PRESETS or (want_gfm and preset_key in _BASE_OVIS_PRESETS):
        gfm_dir = resolve_v7final_local_dir()
        if gfm_dir is not None:
            if verify_sha256:
                chk = verify_model_sha256_manifest(gfm_dir, require_manifest=False)
                if not chk["ok"]:
                    raise ValueError(f"OCR model SHA-256 verification failed at {gfm_dir}: {chk}")
            return gfm_dir

    if preset_key in _OVIS3_X4V_PRESETS:
        x4v_dir = resolve_ovis3_x4v_local_dir(verify_sha256=verify_sha256)
        if x4v_dir is None:
            raise FileNotFoundError(
                f"OvisOCR3-x4v is not staged: set {OVIS3_X4V_MODEL_DIR_ENV} or run `python -m fast_ocr.convert_x4v` "
                f"on a machine holding the staged 8-bit dir and the {OVIS3_SOURCE_REPO} BF16 snapshot."
            )
        return x4v_dir
    if preset_key in _OVIS3_PRESETS or preset_key in _DEFAULT_OVIS_PRESETS:
        # fs-yqqk promotion (2026-12-04): the staged x4v mixed-precision conversion outranks the uniform
        # 8-bit staging for the default and `ovisocr3` presets; `ovisocr3-8bit` is still reachable via
        # FAST_OCR_OVIS3_MODEL_DIR pointing at it with the x4v dir absent, or an explicit directory path.
        x4v_dir = resolve_ovis3_x4v_local_dir(verify_sha256=verify_sha256)
        if x4v_dir is not None:
            return x4v_dir
        ovis3_dir = resolve_ovis3_local_dir(verify_sha256=verify_sha256)
        if ovis3_dir is not None:
            return ovis3_dir
        if preset_key in _OVIS3_PRESETS:
            raise FileNotFoundError(
                f"OvisOCR3 is not staged: set {OVIS3_MODEL_DIR_ENV}, run "
                f"`python scripts/setup_all.py --packages ocr --ocr-model ovisocr3`, or convert {OVIS3_SOURCE_REPO} "
                f"into $HOME/.cache/fast-silicon/{OVIS3_LOCAL_DIRNAME} (see fast_ocr.paths)."
            )

    if raw:
        cand = Path(raw).expanduser()
        if cand.is_dir() and (cand / "config.json").is_file():
            resolved = cand.resolve()
            if verify_sha256:
                chk = verify_model_sha256_manifest(resolved, require_manifest=False)
                if not chk["ok"]:
                    raise ValueError(f"OCR model SHA-256 verification failed at {resolved}: {chk}")
            return resolved
        repo_id = OCR_MODEL_PRESETS.get(preset_key, raw)
    else:
        repo_id = DEFAULT_OVIS_REPO

    as_dir = Path(repo_id).expanduser()
    if as_dir.is_dir() and (as_dir / "config.json").is_file():
        resolved = as_dir.resolve()
        if verify_sha256:
            chk = verify_model_sha256_manifest(resolved, require_manifest=False)
            if not chk["ok"]:
                raise ValueError(f"OCR model SHA-256 verification failed at {resolved}: {chk}")
        return resolved

    local_snap = _find_local_hf_snapshot(repo_id)
    if local_snap is not None:
        if verify_sha256:
            chk = verify_model_sha256_manifest(local_snap, require_manifest=False)
            if not chk["ok"]:
                raise ValueError(f"OCR model SHA-256 verification failed at {local_snap}: {chk}")
        return local_snap

    for fb_repo in OCR_PRESET_FALLBACKS.get(preset_key, ()):
        fb_snap = _find_local_hf_snapshot(fb_repo)
        if fb_snap is not None:
            return fb_snap

    from huggingface_hub import snapshot_download

    downloaded = Path(
        snapshot_download(
            repo_id=repo_id,
            local_files_only=local_files_only,
            allow_patterns=["*.json", "*.jinja", "*.txt", "*.model", "*.safetensors"],
        )
    ).resolve()
    if not (downloaded / "config.json").is_file():
        raise FileNotFoundError(f"Incomplete OCR model snapshot for {repo_id!r} at {downloaded}")
    return downloaded


@dataclass(frozen=True)
class OCRPaths:
    """Resolved local cache paths and active default OCR VLM preset (zero-MLX)."""

    cache_root: Path
    ovis3_cache_dir: Path
    ovis3_staged_dir: Path | None
    v7final_staged_dir: Path | None
    active_default_preset: str
    default_fallback_repo: str = DEFAULT_OVIS_REPO
    ovis3_source_repo: str = OVIS3_SOURCE_REPO
    ovis3_x4v_staged_dir: Path | None = None

    def resolve_model_dir(
        self,
        model_path_or_repo: str | Path | None = None,
        *,
        local_files_only: bool = True,
        prefer_gfm: bool | None = None,
        verify_sha256: bool = False,
    ) -> Path:
        return resolve_ocr_model_dir(
            model_path_or_repo,
            local_files_only=local_files_only,
            prefer_gfm=prefer_gfm,
            verify_sha256=verify_sha256,
        )


def resolve_paths(*, prefer_gfm: bool | None = None) -> OCRPaths:
    """Inspect local OCR model staging paths and determine the active default preset."""
    cache_root = Path.home() / ".cache" / "fast-silicon"
    ovis3_cache_dir = cache_root / OVIS3_LOCAL_DIRNAME
    ovis3_staged = resolve_ovis3_local_dir()
    v7final_staged = resolve_v7final_local_dir()
    try:
        x4v_staged = resolve_ovis3_x4v_local_dir()
    except FileNotFoundError:
        x4v_staged = None
    want_gfm = prefer_gfm if prefer_gfm is not None else _env_truthy("FAST_OCR_PREFER_GFM")
    if want_gfm and v7final_staged is not None:
        active_default = "v7final"
    elif x4v_staged is not None:
        active_default = "ovisocr3-x4v"
    elif ovis3_staged is not None:
        active_default = "ovisocr3"
    else:
        active_default = "ovisocr2"
    return OCRPaths(
        cache_root=cache_root,
        ovis3_cache_dir=ovis3_cache_dir,
        ovis3_staged_dir=ovis3_staged,
        v7final_staged_dir=v7final_staged,
        active_default_preset=active_default,
        ovis3_x4v_staged_dir=x4v_staged,
    )
