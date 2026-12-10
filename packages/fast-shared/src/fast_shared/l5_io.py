"""Zero-Spike Safetensors Persistence, Manifest Discovery & Adapter Installers for L_5.

Standalone persistence module for bit-planed fused-g64 ``L_5`` weights (``R=3/4/5``,
``2.000/3.000/4.000 bpw``) designed with zero write-seam overlap against ``l5_metal.py``:

  1. Validated schema v1 manifest (`L5LayerManifest`, `discover_l5_layer_files`,
     `write_l5_manifest`) supporting ``kind in {"dense", "moe", "mixed"}``, strict
     path-traversal checks, and forward-compatible per-projection overrides
     (``projection_specs`` for heterogeneous ``box_bits`` / ``input_transform`` /
     ``rht_seed`` / ``rht_block_size`` / ``dual_grid`` across LDLQ32, dual-grid,
     and 3-tier pure-L5 ladders).
  2. Atomic layer-by-layer safetensors save helpers (`save_l5_layer_safetensors`,
     `extract_l5_linear_tensors`, `extract_l5_switch_glu_tensors`, `save_l5_model_dir`)
     that release temporary buffers and call ``mx.clear_cache()`` after every layer so
     peak unified memory stays flat.
  3. Zero-byte safetensors header discovery (`inspect_l5_safetensor_header_keys`,
     `discover_l5_layer_projections`) and direct zero-spike loaders (`load_l5_layer_tensors`,
     `load_l5_linear`, `load_l5_switch_glu_adapter`, `install_l5_adapters_from_dir`,
     `build_l5_bucketed_linear_group`).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import struct
from typing import Any
import uuid

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .gdn_kernels import permute_q_proj_rows_to_q_gate
from .kv_quant import (
    SpecBucketedLinearGroup,
    concat_compatible_linears,
    linear_quant_spec_key,
)
from .l5_d8 import (
    L5_BOX_CODEC_G64,
    L5_D8_CODECS,
    L5_D8_CODEC_3BPW,
    L5_D8_CODEC_4BPW,
    VALID_L5_CODECS,
    VALID_L5_D8_INPUT_TRANSFORMS,
    L5D8Linear,
    l5_d8_bpw_for_codec,
    resolve_l5_codec_for_k,
)
from .l5_lattice import (
    L5_DUAL_GRID_VALID_BOX_BITS,
    L5_VALID_BOX_BITS,
    _resolve_dual_grid,
    _validate_dual_grid,
)
from .l5_metal import (
    DEFAULT_L5_BOX_BITS,
    DEFAULT_L5_DENSE_TILED_MIN_TOKENS,
    DEFAULT_L5_FUSED_SWIGLU_MIN_ROWS,
    DEFAULT_L5_GROUPED_MIN_TOKENS,
    DEFAULT_L5_RHT_BLOCK_SIZE,
    DEFAULT_L5_RHT_SEED,
    VALID_L5_BACKENDS,
    VALID_L5_INPUT_TRANSFORMS,
    VALID_RHT_BLOCK_SIZES,
    FastL5SwitchGLUAdapter,
    L5ExpertProjection,
    L5Linear,
)

L5_MANIFEST_FILENAME: str = "l5_manifest.json"
L5_MANIFEST_FORMAT_VERSION: int = 1
L5_MANIFEST_FORMAT_VERSION_V2: int = 2
VALID_L5_MANIFEST_FORMAT_VERSIONS: tuple[int, ...] = (1, 2)
DEFAULT_L5_CODEC: str = L5_BOX_CODEC_G64
VALID_L5_MANIFEST_KINDS: tuple[str, ...] = ("dense", "moe", "mixed")

_L5_LINEAR_TYPES: tuple[type, ...] = (L5Linear, L5D8Linear)

_MANIFEST_KNOWN_KEYS: frozenset[str] = frozenset(
    {
        "format_version",
        "codec",
        "kind",
        "box_bits",
        "symmetric",
        "use_subgain",
        "input_transform",
        "rht_block_size",
        "rht_seed",
        "dual_grid",
        "layer_files",
        "projection_specs",
    }
)


# ---------------------------------------------------------------------------
# 1. Validation & Manifest Schema
# ---------------------------------------------------------------------------


def _validate_int_not_bool(val: Any, name: str, context: str = "") -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        suffix = f" in {context}" if context else ""
        raise ValueError(f"Expected integer for {name}{suffix}, got {val!r}")
    return int(val)


def _validate_l5_box_bits(val: Any, context: str = "") -> int:
    bits = _validate_int_not_bool(val, "box_bits", context)
    if bits not in L5_VALID_BOX_BITS:
        suffix = f" in {context}" if context else ""
        raise ValueError(
            f"Unsupported L5 box_bits={bits}{suffix}; expected one of {L5_VALID_BOX_BITS}"
        )
    return bits


def _validate_l5_codec(val: Any, context: str = "") -> str:
    if not isinstance(val, str) or val not in VALID_L5_CODECS:
        suffix = f" in {context}" if context else ""
        raise ValueError(
            f"Unsupported L5 codec={val!r}{suffix}; expected one of {VALID_L5_CODECS}"
        )
    return val


def _validate_l5_input_transform(
    val: Any, context: str = "", *, codec: str = DEFAULT_L5_CODEC
) -> str:
    allowed = VALID_L5_D8_INPUT_TRANSFORMS if codec in L5_D8_CODECS else VALID_L5_INPUT_TRANSFORMS
    if not isinstance(val, str) or val not in allowed:
        suffix = f" in {context}" if context else ""
        raise ValueError(
            f"Unsupported L5 input_transform={val!r}{suffix}; "
            f"expected one of {allowed}"
        )
    return val


def _validate_l5_rht_block_size(val: Any, context: str = "") -> int:
    bs = _validate_int_not_bool(val, "rht_block_size", context)
    if bs not in VALID_RHT_BLOCK_SIZES:
        suffix = f" in {context}" if context else ""
        raise ValueError(
            f"Unsupported L5 rht_block_size={bs}{suffix}; "
            f"expected one of {VALID_RHT_BLOCK_SIZES}"
        )
    return bs


def _validate_l5_kind(val: Any, context: str = "") -> str:
    if not isinstance(val, str) or val not in VALID_L5_MANIFEST_KINDS:
        suffix = f" in {context}" if context else ""
        raise ValueError(
            f"Unsupported L5 manifest kind={val!r}{suffix}; "
            f"expected one of {VALID_L5_MANIFEST_KINDS}"
        )
    return val


def _validate_l5_backend(backend: str) -> str:
    if not isinstance(backend, str) or backend not in VALID_L5_BACKENDS:
        raise ValueError(
            f"Unsupported L5 backend={backend!r}; expected one of {VALID_L5_BACKENDS}"
        )
    return backend


def _validate_l5_dual_grid(
    box_bits: int,
    dual_grid: Any,
    *,
    symmetric: bool = True,
    context: str = "",
) -> bool:
    if not isinstance(dual_grid, bool):
        suffix = f" in {context}" if context else ""
        raise ValueError(f"Expected boolean for dual_grid{suffix}, got {dual_grid!r}")
    try:
        return _validate_dual_grid(box_bits, dual_grid, symmetric=symmetric)
    except ValueError as exc:
        suffix = f" in {context}" if context else ""
        raise ValueError(f"{exc}{suffix}") from exc


def _resolve_l5_dual_grid(
    box_bits: int,
    dual_grid: Any,
    *,
    symmetric: bool = True,
    context: str = "",
) -> bool:
    if isinstance(dual_grid, str) and dual_grid == "auto":
        return _resolve_dual_grid(box_bits, "auto", symmetric=symmetric)
    return _validate_l5_dual_grid(box_bits, dual_grid, symmetric=symmetric, context=context)


def _validate_l5_rel_filename(rel: Any) -> str:
    if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel:
        raise ValueError(f"Invalid L5 layer safetensors filename: {rel!r}")
    rel_path = Path(rel)
    if (
        rel_path.is_absolute()
        or ".." in rel_path.parts
        or rel_path.suffix != ".safetensors"
        or rel_path.name in ("", ".safetensors")
    ):
        raise ValueError(f"Invalid L5 layer safetensors filename: {rel!r}")
    return rel


def _ensure_within_root(root: Path, rel: str) -> Path:
    validated = _validate_l5_rel_filename(rel)
    root_abs = os.path.abspath(str(root))
    target_abs = os.path.abspath(os.path.join(root_abs, validated))
    if os.path.commonpath([root_abs, target_abs]) != root_abs or target_abs == root_abs:
        raise ValueError(f"L5 safetensors path escapes manifest root: {rel!r}")
    return Path(target_abs)


def _normalize_l5_stem(key_prefix: str) -> str:
    s = str(key_prefix).strip()
    if s.startswith("model."):
        return s[len("model.") :]
    return s


def _validate_projection_spec_entry(
    stem: str,
    raw: Any,
    context: str = "",
    *,
    default_codec: str = DEFAULT_L5_CODEC,
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        suffix = f" in {context}" if context else ""
        raise ValueError(
            f"Invalid projection_specs[{stem!r}]{suffix}: expected JSON object"
        )
    entry: dict[str, Any] = dict(raw)
    ctx = f"projection_specs[{stem!r}]" + (f" ({context})" if context else "")
    if "codec" in entry:
        entry["codec"] = _validate_l5_codec(entry["codec"], ctx)
    eff_codec = str(entry.get("codec", default_codec))
    if "box_bits" in entry:
        entry["box_bits"] = _validate_l5_box_bits(entry["box_bits"], ctx)
    if "symmetric" in entry:
        if not isinstance(entry["symmetric"], bool):
            raise ValueError(f"Expected boolean for symmetric in {ctx}, got {entry['symmetric']!r}")
    if "use_subgain" in entry:
        if not isinstance(entry["use_subgain"], bool):
            raise ValueError(f"Expected boolean for use_subgain in {ctx}, got {entry['use_subgain']!r}")
    if "enable_coarse_bit" in entry:
        if not isinstance(entry["enable_coarse_bit"], bool):
            raise ValueError(
                f"Expected boolean for enable_coarse_bit in {ctx}, got {entry['enable_coarse_bit']!r}"
            )
    if "input_transform" in entry:
        entry["input_transform"] = _validate_l5_input_transform(
            entry["input_transform"], ctx, codec=eff_codec
        )
    if "rht_block_size" in entry:
        entry["rht_block_size"] = _validate_l5_rht_block_size(entry["rht_block_size"], ctx)
    if "rht_seed" in entry:
        entry["rht_seed"] = _validate_int_not_bool(entry["rht_seed"], "rht_seed", ctx)
    if "dual_grid" in entry:
        if not isinstance(entry["dual_grid"], bool):
            raise ValueError(f"Expected boolean for dual_grid in {ctx}, got {entry['dual_grid']!r}")
        if entry["dual_grid"]:
            if eff_codec in L5_D8_CODECS:
                raise ValueError(f"dual_grid=True is not supported for codec={eff_codec!r} in {ctx}")
            if "box_bits" in entry and entry["box_bits"] not in L5_DUAL_GRID_VALID_BOX_BITS:
                raise ValueError(
                    f"dual_grid=True requires box_bits in {L5_DUAL_GRID_VALID_BOX_BITS} in {ctx}, "
                    f"got box_bits={entry['box_bits']}"
                )
            if "symmetric" in entry and not entry["symmetric"]:
                raise ValueError(f"dual_grid=True requires symmetric=True in {ctx}")
    return entry


@dataclass(frozen=True)
class L5LayerManifest:
    """Validated metadata and per-layer safetensors map discovered in an ``l5_dir``."""

    root: Path
    format_version: int = L5_MANIFEST_FORMAT_VERSION
    kind: str = "dense"
    box_bits: int = DEFAULT_L5_BOX_BITS
    symmetric: bool = True
    use_subgain: bool = True
    input_transform: str = "fwht64"
    rht_block_size: int = DEFAULT_L5_RHT_BLOCK_SIZE
    rht_seed: int = DEFAULT_L5_RHT_SEED
    layer_files: dict[int, str] = field(default_factory=dict)
    projection_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    dual_grid: bool = False
    codec: str = DEFAULT_L5_CODEC
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def resolve_projection_spec(self, key_prefix: str) -> dict[str, Any]:
        """Merge manifest defaults with any per-projection override in ``projection_specs``."""
        norm = _normalize_l5_stem(key_prefix)
        spec: dict[str, Any] = {
            "codec": str(self.codec),
            "box_bits": int(self.box_bits),
            "symmetric": bool(self.symmetric),
            "use_subgain": bool(self.use_subgain),
            "input_transform": str(self.input_transform),
            "rht_block_size": int(self.rht_block_size),
            "rht_seed": int(self.rht_seed),
            "dual_grid": bool(self.dual_grid),
        }
        override = (
            self.projection_specs.get(norm)
            or self.projection_specs.get(key_prefix)
            or self.projection_specs.get(f"model.{norm}")
        )
        if override:
            spec.update(override)
        return spec


# ---------------------------------------------------------------------------
# 2. Zero-Byte Safetensors Header Inspection
# ---------------------------------------------------------------------------


def inspect_l5_safetensor_header_keys(path: str | Path) -> set[str]:
    """Read only the 8-byte + JSON safetensors header (``0`` tensor bytes read from disk)."""
    with open(path, "rb") as fp:
        raw_len = fp.read(8)
        if len(raw_len) != 8:
            return set()
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len <= 0 or hdr_len > (64 << 20):
            return set()
        hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
    if not isinstance(hdr, dict):
        return set()
    return {str(k) for k in hdr.keys() if k != "__metadata__"}


def discover_l5_layer_projections(
    manifest: L5LayerManifest,
) -> tuple[dict[int, set[str]], dict[int, set[str]]]:
    """Inspect layer safetensors headers (``0`` tensor bytes) to map ``layer_idx -> stems``.

    Returns ``(fused_stems_by_layer, bias_stems_by_layer)`` with canonical ``layers.{li}...``
    stems (leading ``"model."`` stripped).
    """
    fused_by_layer: dict[int, set[str]] = {}
    bias_by_layer: dict[int, set[str]] = {}
    for li, rel in manifest.layer_files.items():
        fp = _ensure_within_root(manifest.root, rel)
        hdr_keys = inspect_l5_safetensor_header_keys(fp)
        f_stems: set[str] = set()
        b_stems: set[str] = set()
        expected_pfx = f"layers.{li}."
        for raw_k in hdr_keys:
            nk = _normalize_l5_stem(raw_k)
            if not nk.startswith(expected_pfx):
                raise ValueError(
                    f"L5 layer {li} safetensors file {fp} contains mismatched key {raw_k!r}"
                )
            if nk.endswith(".fused"):
                f_stems.add(nk[: -len(".fused")])
            elif nk.endswith(".bias"):
                b_stems.add(nk[: -len(".bias")])
        if not f_stems:
            raise ValueError(f"L5 layer {li} safetensors file {fp} has no '*.fused' tensors")
        fused_by_layer[li] = f_stems
        bias_by_layer[li] = b_stems
    return fused_by_layer, bias_by_layer


# ---------------------------------------------------------------------------
# 3. Manifest Discovery & Atomic Save Helpers
# ---------------------------------------------------------------------------


def discover_l5_layer_files(
    l5_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
) -> L5LayerManifest:
    """Discover and validate ``l5_manifest.json`` and per-layer L5 safetensors files."""
    l5_root = Path(l5_dir).expanduser().resolve()
    manifest_p = l5_root / L5_MANIFEST_FILENAME
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing {L5_MANIFEST_FILENAME} in {l5_root}")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid {L5_MANIFEST_FILENAME} in {l5_root}: expected JSON object")

    fmt_ver = _validate_int_not_bool(
        manifest.get("format_version", L5_MANIFEST_FORMAT_VERSION),
        "format_version",
        str(manifest_p),
    )
    if fmt_ver not in VALID_L5_MANIFEST_FORMAT_VERSIONS:
        raise ValueError(
            f"Unsupported L5 manifest format_version={fmt_ver} in {manifest_p}; "
            f"expected one of {VALID_L5_MANIFEST_FORMAT_VERSIONS}"
        )

    if fmt_ver == L5_MANIFEST_FORMAT_VERSION:
        raw_codec = manifest.get("codec", DEFAULT_L5_CODEC)
        codec = _validate_l5_codec(raw_codec, str(manifest_p))
        if codec != DEFAULT_L5_CODEC:
            raise ValueError(
                f"L5 manifest format_version=1 in {manifest_p} only supports codec={DEFAULT_L5_CODEC!r}; "
                f"use format_version=2 for codec={codec!r}"
            )
    else:
        if "codec" not in manifest:
            raise ValueError(
                f"L5 manifest format_version=2 in {manifest_p} requires explicit 'codec' field "
                f"(one of {VALID_L5_CODECS})"
            )
        codec = _validate_l5_codec(manifest["codec"], str(manifest_p))

    kind = _validate_l5_kind(manifest.get("kind", "dense"), str(manifest_p))
    default_bb = (
        l5_d8_bpw_for_codec(codec) + 1 if codec in L5_D8_CODECS else DEFAULT_L5_BOX_BITS
    )
    box_bits = _validate_l5_box_bits(
        manifest.get("box_bits", default_bb), str(manifest_p)
    )
    raw_sym = manifest.get("symmetric", True)
    if not isinstance(raw_sym, bool):
        raise ValueError(f"Expected boolean for symmetric in {manifest_p}, got {raw_sym!r}")
    raw_subgain = manifest.get("use_subgain", True)
    if not isinstance(raw_subgain, bool):
        raise ValueError(
            f"Expected boolean for use_subgain in {manifest_p}, got {raw_subgain!r}"
        )
    input_transform = _validate_l5_input_transform(
        manifest.get("input_transform", "fwht64"), str(manifest_p), codec=codec
    )
    rht_block_size = _validate_l5_rht_block_size(
        manifest.get("rht_block_size", DEFAULT_L5_RHT_BLOCK_SIZE), str(manifest_p)
    )
    rht_seed = _validate_int_not_bool(
        manifest.get("rht_seed", DEFAULT_L5_RHT_SEED), "rht_seed", str(manifest_p)
    )
    raw_dg_in = manifest.get("dual_grid", False)
    if codec in L5_D8_CODECS:
        if not isinstance(raw_dg_in, bool):
            raise ValueError(f"Expected boolean for dual_grid in {manifest_p}, got {raw_dg_in!r}")
        if raw_dg_in:
            raise ValueError(f"dual_grid=True is not supported for codec={codec!r} in {manifest_p}")
        raw_dg = False
    else:
        raw_dg = _validate_l5_dual_grid(
            box_bits,
            raw_dg_in,
            symmetric=raw_sym,
            context=str(manifest_p),
        )

    raw_files = manifest.get("layer_files")
    if not isinstance(raw_files, dict) or not raw_files:
        raise ValueError(f"Missing or empty 'layer_files' map in {manifest_p}")

    parsed_files: dict[int, str] = {}
    for k, v in raw_files.items():
        try:
            li = int(k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid layer index {k!r} in {manifest_p}") from exc
        if li < 0:
            raise ValueError(f"Negative layer index {li} in {manifest_p}")
        rel = _validate_l5_rel_filename(v)
        _ensure_within_root(l5_root, rel)
        parsed_files[li] = rel

    if layers is not None:
        want = {int(i) for i in layers}
        parsed_files = {li: rel for li, rel in parsed_files.items() if li in want}

    for li, rel in sorted(parsed_files.items()):
        fp = _ensure_within_root(l5_root, rel)
        if not fp.is_file():
            raise FileNotFoundError(f"Missing L5 layer {li} safetensors file: {fp}")

    raw_proj_specs = manifest.get("projection_specs") or {}
    if not isinstance(raw_proj_specs, dict):
        raise ValueError(f"Invalid 'projection_specs' in {manifest_p}: expected JSON object")
    proj_specs: dict[str, dict[str, Any]] = {}
    for raw_stem, raw_entry in raw_proj_specs.items():
        norm_stem = _normalize_l5_stem(str(raw_stem))
        validated_entry = _validate_projection_spec_entry(
            norm_stem, raw_entry, str(manifest_p), default_codec=codec
        )
        eff_codec = str(validated_entry.get("codec", codec))
        if fmt_ver == L5_MANIFEST_FORMAT_VERSION and eff_codec != DEFAULT_L5_CODEC:
            raise ValueError(
                f"projection_specs[{norm_stem!r}] in {manifest_p} requires format_version=2 "
                f"for codec={eff_codec!r}"
            )
        eff_bits = int(validated_entry.get("box_bits", box_bits))
        eff_sym = bool(validated_entry.get("symmetric", raw_sym))
        eff_dg = validated_entry.get("dual_grid", False if eff_codec in L5_D8_CODECS else raw_dg)
        if eff_codec in L5_D8_CODECS:
            if eff_dg:
                raise ValueError(
                    f"dual_grid=True is not supported for codec={eff_codec!r} "
                    f"in projection_specs[{norm_stem!r}] ({manifest_p})"
                )
        else:
            _validate_l5_dual_grid(
                eff_bits,
                eff_dg,
                symmetric=eff_sym,
                context=f"projection_specs[{norm_stem!r}] ({manifest_p})",
            )
        proj_specs[norm_stem] = validated_entry

    extra_meta = {
        str(k): v for k, v in manifest.items() if str(k) not in _MANIFEST_KNOWN_KEYS
    }

    return L5LayerManifest(
        root=l5_root,
        format_version=fmt_ver,
        kind=kind,
        box_bits=box_bits,
        symmetric=raw_sym,
        use_subgain=raw_subgain,
        input_transform=input_transform,
        rht_block_size=rht_block_size,
        rht_seed=rht_seed,
        layer_files=dict(sorted(parsed_files.items())),
        projection_specs=proj_specs,
        dual_grid=raw_dg,
        codec=codec,
        extra_metadata=extra_meta,
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def save_l5_layer_safetensors(
    l5_dir: str | Path,
    layer_idx: int,
    tensors: Mapping[str, mx.array],
    *,
    filename: str | None = None,
    metadata: Mapping[str, str] | None = None,
) -> str:
    """Atomically write one layer's L5 tensors to ``l5_dir`` and return its relative filename."""
    li = _validate_int_not_bool(layer_idx, "layer_idx")
    if li < 0:
        raise ValueError(f"layer_idx must be >= 0, got {li}")
    if not tensors:
        raise ValueError(f"Refusing to save empty L5 tensor map for layer {li}")

    l5_root = Path(l5_dir).expanduser().resolve()
    l5_root.mkdir(parents=True, exist_ok=True)

    rel = f"l5_layer_{li:02d}.safetensors" if filename is None else _validate_l5_rel_filename(filename)
    dst = _ensure_within_root(l5_root, rel)
    dst.parent.mkdir(parents=True, exist_ok=True)

    clean: dict[str, mx.array] = {}
    expected_pfx = f"layers.{li}."
    has_fused = False
    for raw_k, arr in tensors.items():
        nk = _normalize_l5_stem(str(raw_k))
        if not nk.startswith(expected_pfx):
            raise ValueError(
                f"Tensor key {raw_k!r} does not belong to layer {li} (expected prefix {expected_pfx!r})"
            )
        if nk.endswith(".fused"):
            if arr.dtype != mx.uint32 or arr.ndim not in (2, 3):
                raise ValueError(
                    f"L5 fused tensor {nk!r} must be 2D/3D uint32, got shape={arr.shape}, dtype={arr.dtype}"
                )
            has_fused = True
        clean[nk] = arr
    if not has_fused:
        raise ValueError(f"Layer {li} tensor map must contain at least one '*.fused' tensor")

    mx.eval(*clean.values())  # guard: allow-eval

    tmp = dst.parent / f".{dst.stem}.{os.getpid()}.{uuid.uuid4().hex}.safetensors"
    try:
        save_meta = {str(k): str(v) for k, v in metadata.items()} if metadata else None
        if save_meta is not None:
            mx.save_safetensors(str(tmp), clean, metadata=save_meta)
        else:
            mx.save_safetensors(str(tmp), clean)
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return rel


def write_l5_manifest(
    l5_dir: str | Path,
    *,
    kind: str,
    layer_files: Mapping[int, str],
    box_bits: int = DEFAULT_L5_BOX_BITS,
    symmetric: bool = True,
    use_subgain: bool = True,
    input_transform: str = "fwht64",
    rht_block_size: int = DEFAULT_L5_RHT_BLOCK_SIZE,
    rht_seed: int = DEFAULT_L5_RHT_SEED,
    projection_specs: Mapping[str, Mapping[str, Any]] | None = None,
    dual_grid: bool = False,
    codec: str = DEFAULT_L5_CODEC,
    format_version: int | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Validate and atomically write ``l5_manifest.json`` into ``l5_dir``.

    Automatically bumps ``format_version`` to ``2`` (with fail-closed required ``codec``)
    whenever ``codec != "l5_box_g64"`` or any ``projection_specs`` entry specifies a non-default
    codec; stays ``format_version == 1`` for pure ``l5_box_g64`` manifests unless explicitly requested.
    """
    l5_root = Path(l5_dir).expanduser().resolve()
    l5_root.mkdir(parents=True, exist_ok=True)

    v_kind = _validate_l5_kind(kind)
    v_codec = _validate_l5_codec(codec, "write_l5_manifest")
    v_bits = _validate_l5_box_bits(box_bits)
    v_tf = _validate_l5_input_transform(input_transform, "write_l5_manifest", codec=v_codec)
    v_rbs = _validate_l5_rht_block_size(rht_block_size)
    v_seed = _validate_int_not_bool(rht_seed, "rht_seed")
    if not isinstance(symmetric, bool):
        raise ValueError(f"Expected boolean for symmetric, got {symmetric!r}")
    if not isinstance(use_subgain, bool):
        raise ValueError(f"Expected boolean for use_subgain, got {use_subgain!r}")
    if v_codec in L5_D8_CODECS:
        if not isinstance(dual_grid, bool):
            raise ValueError(f"Expected boolean for dual_grid, got {dual_grid!r}")
        if dual_grid:
            raise ValueError(f"dual_grid=True is not supported for codec={v_codec!r}")
        v_dg = False
    else:
        v_dg = _validate_l5_dual_grid(
            v_bits, dual_grid, symmetric=symmetric, context="write_l5_manifest"
        )
    if not layer_files:
        raise ValueError("layer_files must be non-empty")

    norm_files: dict[str, str] = {}
    for raw_li, raw_rel in sorted((int(k), v) for k, v in layer_files.items()):
        if raw_li < 0:
            raise ValueError(f"Negative layer index {raw_li}")
        rel = _validate_l5_rel_filename(raw_rel)
        _ensure_within_root(l5_root, rel)
        norm_files[str(raw_li)] = rel

    norm_proj_specs: dict[str, dict[str, Any]] = {}
    if projection_specs:
        for raw_stem, raw_entry in sorted(projection_specs.items()):
            stem = _normalize_l5_stem(str(raw_stem))
            validated_entry = _validate_projection_spec_entry(
                stem, raw_entry, default_codec=v_codec
            )
            eff_codec = str(validated_entry.get("codec", v_codec))
            eff_bits = int(validated_entry.get("box_bits", v_bits))
            eff_sym = bool(validated_entry.get("symmetric", symmetric))
            eff_dg = validated_entry.get("dual_grid", False if eff_codec in L5_D8_CODECS else v_dg)
            if eff_codec in L5_D8_CODECS:
                if eff_dg:
                    raise ValueError(
                        f"dual_grid=True is not supported for codec={eff_codec!r} "
                        f"in projection_specs[{stem!r}]"
                    )
            else:
                _validate_l5_dual_grid(
                    eff_bits,
                    eff_dg,
                    symmetric=eff_sym,
                    context=f"projection_specs[{stem!r}]",
                )
            norm_proj_specs[stem] = validated_entry

    uses_non_default_codec = v_codec != DEFAULT_L5_CODEC or any(
        str(entry.get("codec", v_codec)) != DEFAULT_L5_CODEC
        for entry in norm_proj_specs.values()
    )
    if format_version is None:
        eff_ver = (
            L5_MANIFEST_FORMAT_VERSION_V2
            if uses_non_default_codec
            else L5_MANIFEST_FORMAT_VERSION
        )
    else:
        eff_ver = _validate_int_not_bool(format_version, "format_version", "write_l5_manifest")
        if eff_ver not in VALID_L5_MANIFEST_FORMAT_VERSIONS:
            raise ValueError(
                f"Unsupported format_version={eff_ver}; expected one of {VALID_L5_MANIFEST_FORMAT_VERSIONS}"
            )
        if eff_ver == L5_MANIFEST_FORMAT_VERSION and uses_non_default_codec:
            raise ValueError(
                f"format_version=1 cannot represent non-default codec {v_codec!r}; use format_version=2"
            )

    payload: dict[str, Any] = {
        "format_version": eff_ver,
    }
    if eff_ver == L5_MANIFEST_FORMAT_VERSION_V2:
        payload["codec"] = v_codec
    payload.update(
        {
            "kind": v_kind,
            "box_bits": v_bits,
            "symmetric": symmetric,
            "use_subgain": use_subgain,
            "input_transform": v_tf,
            "rht_block_size": v_rbs,
            "rht_seed": v_seed,
            "dual_grid": v_dg,
            "layer_files": norm_files,
        }
    )
    if norm_proj_specs:
        payload["projection_specs"] = norm_proj_specs
    if extra_metadata:
        for k, v in extra_metadata.items():
            sk = str(k)
            if sk in _MANIFEST_KNOWN_KEYS:
                raise ValueError(f"extra_metadata cannot override reserved manifest key {sk!r}")
            payload[sk] = v

    manifest_p = l5_root / L5_MANIFEST_FILENAME
    _atomic_write_text(manifest_p, json.dumps(payload, indent=2, sort_keys=False) + "\n")
    return manifest_p


# ---------------------------------------------------------------------------
# 4. L5Linear Row-Permutation, Spec-Bucketing & Tensor Extraction Helpers
# ---------------------------------------------------------------------------


def interleave_l5_q_gate_to_q_proj(
    q_rows: mx.array,
    gate_rows: mx.array,
    num_q_heads: int,
    head_dim: int,
) -> mx.array:
    """Exact inverse of `permute_q_proj_rows_to_q_gate`: interleave ``(q, gate)`` rows back to ``q_proj``."""
    out_half = int(num_q_heads) * int(head_dim)
    if int(q_rows.shape[0]) != out_half or int(gate_rows.shape[0]) != out_half:
        raise ValueError(
            f"Expected q/gate leading dim {out_half}, got {q_rows.shape} and {gate_rows.shape}"
        )
    if q_rows.shape != gate_rows.shape:
        raise ValueError(f"Mismatched q/gate shapes: {q_rows.shape} vs {gate_rows.shape}")
    tail = q_rows.shape[1:]
    q_r = q_rows.reshape((int(num_q_heads), 1, int(head_dim), *tail))
    g_r = gate_rows.reshape((int(num_q_heads), 1, int(head_dim), *tail))
    return mx.contiguous(
        mx.concatenate([q_r, g_r], axis=1).reshape((2 * out_half, *tail))
    )


def split_l5_q_proj_to_q_gate(
    lin: L5Linear | L5D8Linear,
    num_q_heads: int,
    head_dim: int,
) -> tuple[L5Linear | L5D8Linear, L5Linear | L5D8Linear]:
    """Split an interleaved Qwen3.5 ``L5Linear``/``L5D8Linear`` ``q_proj`` into ``(q_only, gate_only)`` (``0.0 ULP``)."""
    out_half = int(num_q_heads) * int(head_dim)
    if int(lin.out_features) != 2 * out_half:
        raise ValueError(
            f"Expected q_proj out_features={2 * out_half}, got {lin.out_features}"
        )
    fq, fg = permute_q_proj_rows_to_q_gate(lin.fused, int(num_q_heads), int(head_dim))
    if lin.bias is not None:
        bq, bg = permute_q_proj_rows_to_q_gate(lin.bias, int(num_q_heads), int(head_dim))
    else:
        bq, bg = None, None
    if isinstance(lin, L5D8Linear):
        common_d8 = dict(
            bpw=lin.bpw,
            input_transform=lin.input_transform,
            enable_coarse_bit=lin.enable_coarse_bit,
            rht_sign_bits=lin.rht_sign_bits,
            rht_seed=lin.rht_seed,
            rht_block_size=lin.rht_block_size,
            backend=lin.backend,
            tiled_min_tokens=lin.tiled_min_tokens,
        )
        return L5D8Linear(fq, bias=bq, **common_d8), L5D8Linear(fg, bias=bg, **common_d8)
    common = dict(
        box_bits=lin.box_bits,
        symmetric=lin.symmetric,
        use_subgain=lin.use_subgain,
        dual_grid=lin.dual_grid,
        input_transform=lin.input_transform,
        rht_sign_bits=lin.rht_sign_bits,
        rht_seed=lin.rht_seed,
        rht_block_size=lin.rht_block_size,
        backend=lin.backend,
        tiled_min_tokens=lin.tiled_min_tokens,
    )
    return L5Linear(fq, bias=bq, **common), L5Linear(fg, bias=bg, **common)


def l5_linear_spec_key(lin: L5Linear | L5D8Linear) -> tuple[Any, ...]:
    """Return a hashable spec key identifying axis-0 fusion compatibility for ``L5Linear``/``L5D8Linear``.

    Always includes ``codec`` (``"l5_box_g64"`` vs ``"l5_d8_g128_4bpw"`` / ``"l5_d8_g128_3bpw"``)
    so shape-identical tensors from different wire codecs can never be horizontally fused.
    """
    codec = str(getattr(lin, "codec", DEFAULT_L5_CODEC))
    rht_tag: bytes | None = None
    if lin.input_transform == "rht4096" and lin.rht_sign_bits is not None:
        mx.eval(lin.rht_sign_bits)  # guard: allow-eval
        rht_tag = np.asarray(lin.rht_sign_bits, dtype=np.uint32).tobytes()
    if isinstance(lin, L5D8Linear):
        return (
            "l5",
            codec,
            int(lin.bpw),
            bool(lin.enable_coarse_bit),
            str(lin.input_transform),
            int(lin.rht_seed) if lin.input_transform == "rht4096" else 0,
            int(lin.rht_block_size) if lin.input_transform == "rht4096" else 0,
            rht_tag,
            str(lin.backend),
            int(lin.tiled_min_tokens),
            lin.bias is not None,
        )
    return (
        "l5",
        codec,
        int(lin.box_bits),
        bool(lin.symmetric),
        bool(lin.use_subgain),
        bool(lin.dual_grid),
        str(lin.input_transform),
        int(lin.rht_seed) if lin.input_transform == "rht4096" else 0,
        int(lin.rht_block_size) if lin.input_transform == "rht4096" else 0,
        rht_tag,
        str(lin.backend),
        int(lin.tiled_min_tokens),
        lin.bias is not None,
    )


def concat_compatible_l5_linears(
    mods: Sequence[L5Linear | L5D8Linear],
) -> L5Linear | L5D8Linear:
    """Horizontally concatenate axis-0 rows of compatible ``L5Linear`` or ``L5D8Linear`` modules (``0.0 ULP``)."""
    if not mods:
        raise ValueError("mods must be non-empty")
    if len(mods) == 1:
        return mods[0]
    first = mods[0]
    spec0 = l5_linear_spec_key(first)
    for m in mods[1:]:
        if l5_linear_spec_key(m) != spec0:
            raise ValueError("Cannot concatenate L5Linear modules with mismatched specs")
        if int(m.in_features) != int(first.in_features):
            raise ValueError(
                f"Cannot concatenate L5Linear modules with mismatched in_features: "
                f"{first.in_features} vs {m.in_features}"
            )
    fused_cat = mx.contiguous(mx.concatenate([m.fused for m in mods], axis=0))
    if first.bias is not None:
        bias_cat: mx.array | None = mx.contiguous(
            mx.concatenate([m.bias for m in mods if m.bias is not None], axis=0)
        )
        mx.eval(fused_cat, bias_cat)  # guard: allow-eval
    else:
        bias_cat = None
        mx.eval(fused_cat)  # guard: allow-eval
    if isinstance(first, L5D8Linear):
        return L5D8Linear(
            fused_cat,
            bias=bias_cat,
            bpw=first.bpw,
            input_transform=first.input_transform,
            enable_coarse_bit=first.enable_coarse_bit,
            rht_sign_bits=first.rht_sign_bits,
            rht_seed=first.rht_seed,
            rht_block_size=first.rht_block_size,
            backend=first.backend,
            tiled_min_tokens=first.tiled_min_tokens,
        )
    return L5Linear(
        fused_cat,
        bias=bias_cat,
        box_bits=first.box_bits,
        symmetric=first.symmetric,
        use_subgain=first.use_subgain,
        dual_grid=first.dual_grid,
        input_transform=first.input_transform,
        rht_sign_bits=first.rht_sign_bits,
        rht_seed=first.rht_seed,
        rht_block_size=first.rht_block_size,
        backend=first.backend,
        tiled_min_tokens=first.tiled_min_tokens,
    )


def _linear_out_features(mod: nn.Module) -> int:
    if isinstance(mod, _L5_LINEAR_TYPES):
        return int(mod.out_features)
    inner = getattr(mod, "linear", mod)
    if isinstance(inner, _L5_LINEAR_TYPES):
        return int(inner.out_features)
    return int(inner.weight.shape[0])


def build_l5_bucketed_linear_group(
    named_linears: Sequence[tuple[str, nn.Module]],
    *,
    enable_fusion: bool = True,
) -> SpecBucketedLinearGroup:
    """Build a `SpecBucketedLinearGroup` supporting ``L5Linear``, ``L5D8Linear``, ``Linear``, and ``QuantizedLinear``.

    Compatible ``L5Linear`` / ``L5D8Linear`` projections sharing an input ``x`` and codec are
    concatenated along axis 0 into a single kernel launch (0.0 ULP exact), while mismatched
    codecs, L5 tiers, or unquantized siblings remain in separate spec buckets automatically.
    """
    if not named_linears:
        raise ValueError("named_linears must be non-empty")
    if not enable_fusion:
        return SpecBucketedLinearGroup(named_linears, enable_fusion=False)

    grouped: OrderedDict[tuple[Any, ...], list[tuple[str, nn.Module]]] = OrderedDict()
    for nm, mod in named_linears:
        if isinstance(mod, _L5_LINEAR_TYPES):
            key: tuple[Any, ...] = l5_linear_spec_key(mod)
        else:
            key = ("std", linear_quant_spec_key(mod))
        grouped.setdefault(key, []).append((nm, mod))

    fused_buckets: list[nn.Module] = []
    bucket_meta: list[tuple[list[str], list[int]]] = []
    for key, entries in grouped.items():
        sub_names = [nm for nm, _ in entries]
        sub_mods = [m for _, m in entries]
        if key[0] == "l5":
            fused_mod: nn.Module = concat_compatible_l5_linears(
                sub_mods  # type: ignore[arg-type]
            )
        else:
            fused_mod = concat_compatible_linears(sub_mods)
        stops: list[int] = []
        acc = 0
        for m in sub_mods[:-1]:
            acc += _linear_out_features(m)
            stops.append(acc)
        fused_buckets.append(fused_mod)
        bucket_meta.append((sub_names, stops))

    grp = SpecBucketedLinearGroup(named_linears, enable_fusion=False)
    grp.buckets = fused_buckets
    grp._bucket_meta = bucket_meta
    return grp


def extract_l5_linear_tensors(
    mod: L5Linear | L5D8Linear,
    key_prefix: str,
    *,
    include_rht_sign_bits: bool = False,
) -> dict[str, mx.array]:
    """Extract canonical safetensors entries for one ``L5Linear`` or ``L5D8Linear``."""
    stem = _normalize_l5_stem(key_prefix)
    out: dict[str, mx.array] = {f"{stem}.fused": mod.fused}
    if mod.bias is not None:
        out[f"{stem}.bias"] = mod.bias
    if include_rht_sign_bits and mod.rht_sign_bits is not None:
        out[f"{stem}.rht_sign_bits"] = mod.rht_sign_bits
    return out


def extract_l5_switch_glu_tensors(
    adapter: FastL5SwitchGLUAdapter,
    layer_idx: int,
    *,
    include_rht_sign_bits: bool = False,
) -> dict[str, mx.array]:
    """Extract canonical safetensors entries for one ``FastL5SwitchGLUAdapter`` MoE layer."""
    li = _validate_int_not_bool(layer_idx, "layer_idx")
    pfx = f"layers.{li}.mlp.switch_mlp"
    out: dict[str, mx.array] = {
        f"{pfx}.gate_up_proj.fused": adapter.gate_up_proj.fused,
        f"{pfx}.down_proj.fused": adapter.down_proj.fused,
    }
    if include_rht_sign_bits:
        if adapter.gate_up_proj.rht_sign_bits is not None:
            out[f"{pfx}.gate_up_proj.rht_sign_bits"] = adapter.gate_up_proj.rht_sign_bits
        if adapter.down_proj.rht_sign_bits is not None:
            out[f"{pfx}.down_proj.rht_sign_bits"] = adapter.down_proj.rht_sign_bits
    return out


# ---------------------------------------------------------------------------
# 5. Zero-Spike Loaders (`load_l5_layer_tensors`, `load_l5_linear`, `load_l5_switch_glu_adapter`)
# ---------------------------------------------------------------------------


def load_l5_layer_tensors(
    l5_dir: str | Path,
    layer_idx: int,
    rel_file: str,
) -> dict[str, mx.array]:
    """Load and materialize all L5 tensors for one layer from ``l5_dir / rel_file``."""
    li = _validate_int_not_bool(layer_idx, "layer_idx")
    if li < 0:
        raise ValueError(f"layer_idx must be >= 0, got {li}")
    l5_root = Path(l5_dir).expanduser().resolve()
    fp = _ensure_within_root(l5_root, rel_file)
    if not fp.is_file():
        raise FileNotFoundError(f"Missing L5 layer {li} safetensors file: {fp}")

    raw = mx.load(str(fp))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Empty or invalid L5 safetensors file: {fp}")

    expected_pfx = f"layers.{li}."
    out: dict[str, mx.array] = {}
    has_fused = False
    for raw_k, arr in raw.items():
        nk = _normalize_l5_stem(str(raw_k))
        if not nk.startswith(expected_pfx):
            raise ValueError(
                f"L5 layer {li} safetensors file {fp} contains mismatched key {raw_k!r}"
            )
        if nk.endswith(".fused"):
            if arr.dtype != mx.uint32 or arr.ndim not in (2, 3):
                raise ValueError(
                    f"L5 fused tensor {nk!r} in {fp} must be 2D/3D uint32, "
                    f"got shape={arr.shape}, dtype={arr.dtype}"
                )
            has_fused = True
        out[nk] = arr
    if not has_fused:
        raise ValueError(f"L5 layer {li} safetensors file {fp} has no '*.fused' tensors")

    mx.eval(*out.values())  # guard: allow-eval
    del raw
    return out


def _resolve_effective_spec(
    key_prefix: str,
    *,
    manifest: L5LayerManifest | None,
    codec: str | None = None,
    box_bits: int | None,
    symmetric: bool | None,
    use_subgain: bool | None,
    dual_grid: bool | None = None,
    input_transform: str | None,
    rht_block_size: int | None,
    rht_seed: int | None,
) -> dict[str, Any]:
    if manifest is not None:
        spec = manifest.resolve_projection_spec(key_prefix)
    else:
        spec = {
            "codec": DEFAULT_L5_CODEC,
            "box_bits": DEFAULT_L5_BOX_BITS,
            "symmetric": True,
            "use_subgain": True,
            "input_transform": "fwht64",
            "rht_block_size": DEFAULT_L5_RHT_BLOCK_SIZE,
            "rht_seed": DEFAULT_L5_RHT_SEED,
            "dual_grid": False,
        }
    if codec is not None:
        spec["codec"] = _validate_l5_codec(codec, key_prefix)
    eff_codec = str(spec.get("codec", DEFAULT_L5_CODEC))
    spec["codec"] = eff_codec
    if box_bits is not None:
        spec["box_bits"] = _validate_l5_box_bits(box_bits, key_prefix)
    if symmetric is not None:
        spec["symmetric"] = bool(symmetric)
    if use_subgain is not None:
        spec["use_subgain"] = bool(use_subgain)
    if dual_grid is not None:
        if not isinstance(dual_grid, bool):
            raise ValueError(f"Expected boolean for dual_grid in {key_prefix}, got {dual_grid!r}")
        spec["dual_grid"] = dual_grid
    if input_transform is not None:
        spec["input_transform"] = _validate_l5_input_transform(
            input_transform, key_prefix, codec=eff_codec
        )
    if rht_block_size is not None:
        spec["rht_block_size"] = _validate_l5_rht_block_size(rht_block_size, key_prefix)
    if rht_seed is not None:
        spec["rht_seed"] = _validate_int_not_bool(rht_seed, "rht_seed", key_prefix)
    if eff_codec in L5_D8_CODECS:
        if spec.get("dual_grid", False):
            raise ValueError(f"dual_grid=True is not supported for codec={eff_codec!r} in {key_prefix}")
        spec["dual_grid"] = False
    else:
        spec["dual_grid"] = _validate_l5_dual_grid(
            int(spec["box_bits"]),
            spec.get("dual_grid", False),
            symmetric=bool(spec["symmetric"]),
            context=key_prefix,
        )
    return spec


def load_l5_linear(
    tensors: Mapping[str, mx.array],
    key_prefix: str,
    *,
    manifest: L5LayerManifest | None = None,
    codec: str | None = None,
    box_bits: int | None = None,
    symmetric: bool | None = None,
    use_subgain: bool | None = None,
    dual_grid: bool | None = None,
    input_transform: str | None = None,
    rht_block_size: int | None = None,
    rht_seed: int | None = None,
    backend: str = "auto",
    tiled_min_tokens: int = DEFAULT_L5_DENSE_TILED_MIN_TOKENS,
    fallback_bias: mx.array | None = None,
) -> L5Linear | L5D8Linear:
    """Construct an ``L5Linear`` or ``L5D8Linear`` from a loaded layer tensor dict and manifest metadata."""
    _validate_l5_backend(backend)
    stem = _normalize_l5_stem(key_prefix)
    fused_key = f"{stem}.fused"
    fused = tensors.get(fused_key)
    if fused is None:
        fused = tensors.get(f"model.{fused_key}")
    if fused is None:
        raise ValueError(f"Missing required L5 fused tensor {fused_key!r}")

    bias = tensors.get(f"{stem}.bias")
    if bias is None:
        bias = tensors.get(f"model.{stem}.bias")
    if bias is None:
        bias = fallback_bias

    rht_sb = tensors.get(f"{stem}.rht_sign_bits")
    if rht_sb is None:
        rht_sb = tensors.get(f"model.{stem}.rht_sign_bits")

    spec = _resolve_effective_spec(
        stem,
        manifest=manifest,
        codec=codec,
        box_bits=box_bits,
        symmetric=symmetric,
        use_subgain=use_subgain,
        dual_grid=dual_grid,
        input_transform=input_transform,
        rht_block_size=rht_block_size,
        rht_seed=rht_seed,
    )
    eff_codec = str(spec["codec"])
    if eff_codec in L5_D8_CODECS:
        return L5D8Linear(
            fused,
            bias=bias,
            bpw=l5_d8_bpw_for_codec(eff_codec),
            input_transform=str(spec["input_transform"]),
            enable_coarse_bit=bool(spec.get("enable_coarse_bit", True)),
            rht_sign_bits=rht_sb,
            rht_seed=int(spec["rht_seed"]),
            rht_block_size=int(spec["rht_block_size"]),
            backend=backend,
            tiled_min_tokens=int(tiled_min_tokens),
        )
    return L5Linear(
        fused,
        bias=bias,
        box_bits=int(spec["box_bits"]),
        symmetric=bool(spec["symmetric"]),
        use_subgain=bool(spec["use_subgain"]),
        dual_grid=bool(spec["dual_grid"]),
        input_transform=str(spec["input_transform"]),
        rht_sign_bits=rht_sb,
        rht_seed=int(spec["rht_seed"]),
        rht_block_size=int(spec["rht_block_size"]),
        backend=backend,
        tiled_min_tokens=int(tiled_min_tokens),
    )


def _slice_l5_linear_rows(
    lin: L5Linear | L5D8Linear, start: int, end: int
) -> L5Linear | L5D8Linear:
    """Slice contiguous output rows ``[start:end]`` of an ``L5Linear`` or ``L5D8Linear`` (``0.0 ULP`` exact)."""
    f_sl = mx.contiguous(lin.fused[start:end])
    b_sl = mx.contiguous(lin.bias[start:end]) if lin.bias is not None else None
    if isinstance(lin, L5D8Linear):
        return L5D8Linear(
            f_sl,
            bias=b_sl,
            bpw=lin.bpw,
            input_transform=lin.input_transform,
            enable_coarse_bit=lin.enable_coarse_bit,
            rht_sign_bits=lin.rht_sign_bits,
            rht_seed=lin.rht_seed,
            rht_block_size=lin.rht_block_size,
            backend=lin.backend,
            tiled_min_tokens=lin.tiled_min_tokens,
        )
    return L5Linear(
        f_sl,
        bias=b_sl,
        box_bits=lin.box_bits,
        symmetric=lin.symmetric,
        use_subgain=lin.use_subgain,
        dual_grid=lin.dual_grid,
        input_transform=lin.input_transform,
        rht_sign_bits=lin.rht_sign_bits,
        rht_seed=lin.rht_seed,
        rht_block_size=lin.rht_block_size,
        backend=lin.backend,
        tiled_min_tokens=lin.tiled_min_tokens,
    )


def _refresh_gemma4_dict_qkv_splits(
    layer: dict[str, Any],
    qkv_l5: L5Linear | L5D8Linear,
    *,
    old_q_split: Any = None,
    old_kv_only: Any = None,
) -> None:
    """Refresh or invalidate Gemma-4 dict-layer ``q_proj_split`` / ``kv_proj_only`` after replacing ``qkv_proj``."""
    has_q_split = "q_proj_split" in layer and layer["q_proj_split"] is not None
    has_kv_only = "kv_proj_only" in layer and layer["kv_proj_only"] is not None
    for stale_cache in ("_mpp_i8_qkv_proj", "_mpp_i8_q_proj_split", "_mpp_i8_kv_proj_only"):
        layer.pop(stale_cache, None)
    if not (has_q_split or has_kv_only):
        return

    q_dim: int | None = None
    if old_q_split is not None:
        q_dim = _linear_out_features(old_q_split)
    elif "n_q_heads" in layer and "head_dim" in layer:
        q_dim = int(layer["n_q_heads"]) * int(layer["head_dim"])
    elif old_kv_only is not None:
        q_dim = int(qkv_l5.out_features) - _linear_out_features(old_kv_only)

    if q_dim is not None and 0 < q_dim < int(qkv_l5.out_features):
        if has_q_split:
            layer["q_proj_split"] = _slice_l5_linear_rows(qkv_l5, 0, q_dim)
        if has_kv_only:
            layer["kv_proj_only"] = _slice_l5_linear_rows(qkv_l5, q_dim, int(qkv_l5.out_features))
    else:
        layer.pop("q_proj_split", None)
        layer.pop("kv_proj_only", None)


def _build_l5_switch_glu_from_tensors(
    tensors: Mapping[str, mx.array],
    layer_idx: int,
    *,
    manifest: L5LayerManifest | None = None,
    box_bits: int | None = None,
    symmetric: bool | None = None,
    use_subgain: bool | None = None,
    dual_grid: bool | None = None,
    input_transform: str | None = None,
    rht_block_size: int | None = None,
    rht_seed: int | None = None,
    grouped_min_tokens: int = DEFAULT_L5_GROUPED_MIN_TOKENS,
    fused_swiglu_min_rows: int = DEFAULT_L5_FUSED_SWIGLU_MIN_ROWS,
    backend: str = "auto",
    act: str = "swiglu",
) -> FastL5SwitchGLUAdapter:
    _validate_l5_backend(backend)
    li = _validate_int_not_bool(layer_idx, "layer_idx")
    pfx = f"layers.{li}.mlp.switch_mlp"
    gu_stem = f"{pfx}.gate_up_proj"
    dn_stem = f"{pfx}.down_proj"

    gu_fused = tensors.get(f"{gu_stem}.fused")
    dn_fused = tensors.get(f"{dn_stem}.fused")
    missing = [
        k
        for k, v in ((f"{gu_stem}.fused", gu_fused), (f"{dn_stem}.fused", dn_fused))
        if v is None
    ]
    if missing:
        raise ValueError(f"Missing L5 MoE tensors for layer {li}: {missing}")
    assert gu_fused is not None and dn_fused is not None

    gu_spec = _resolve_effective_spec(
        gu_stem,
        manifest=manifest,
        box_bits=box_bits,
        symmetric=symmetric,
        use_subgain=use_subgain,
        dual_grid=dual_grid,
        input_transform=input_transform,
        rht_block_size=rht_block_size,
        rht_seed=rht_seed,
    )
    dn_spec = _resolve_effective_spec(
        dn_stem,
        manifest=manifest,
        box_bits=box_bits,
        symmetric=symmetric,
        use_subgain=use_subgain,
        dual_grid=dual_grid,
        input_transform=input_transform,
        rht_block_size=rht_block_size,
        rht_seed=rht_seed,
    )

    gu_proj = L5ExpertProjection(
        gu_fused,
        box_bits=int(gu_spec["box_bits"]),
        symmetric=bool(gu_spec["symmetric"]),
        use_subgain=bool(gu_spec["use_subgain"]),
        dual_grid=bool(gu_spec["dual_grid"]),
        input_transform=str(gu_spec["input_transform"]),
        rht_sign_bits=tensors.get(f"{gu_stem}.rht_sign_bits"),
        rht_seed=int(gu_spec["rht_seed"]),
        rht_block_size=int(gu_spec["rht_block_size"]),
        backend=backend,
    )
    dn_proj = L5ExpertProjection(
        dn_fused,
        box_bits=int(dn_spec["box_bits"]),
        symmetric=bool(dn_spec["symmetric"]),
        use_subgain=bool(dn_spec["use_subgain"]),
        dual_grid=bool(dn_spec["dual_grid"]),
        input_transform=str(dn_spec["input_transform"]),
        rht_sign_bits=tensors.get(f"{dn_stem}.rht_sign_bits"),
        rht_seed=int(dn_spec["rht_seed"]),
        rht_block_size=int(dn_spec["rht_block_size"]),
        backend=backend,
    )
    return FastL5SwitchGLUAdapter(
        gu_proj,
        dn_proj,
        grouped_min_tokens=int(grouped_min_tokens),
        fused_swiglu_min_rows=int(fused_swiglu_min_rows),
        backend=backend,
        act=act,
    )


def load_l5_switch_glu_adapter(
    l5_dir: str | Path,
    layer_idx: int,
    rel_file: str,
    *,
    manifest: L5LayerManifest | None = None,
    box_bits: int | None = None,
    symmetric: bool | None = None,
    use_subgain: bool | None = None,
    dual_grid: bool | None = None,
    input_transform: str | None = None,
    rht_block_size: int | None = None,
    rht_seed: int | None = None,
    grouped_min_tokens: int = DEFAULT_L5_GROUPED_MIN_TOKENS,
    fused_swiglu_min_rows: int = DEFAULT_L5_FUSED_SWIGLU_MIN_ROWS,
    backend: str = "auto",
    act: str = "swiglu",
) -> FastL5SwitchGLUAdapter:
    """Load one MoE layer from ``l5_dir`` directly into a ``FastL5SwitchGLUAdapter``."""
    tensors = load_l5_layer_tensors(l5_dir, layer_idx, rel_file)
    try:
        return _build_l5_switch_glu_from_tensors(
            tensors,
            layer_idx,
            manifest=manifest,
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=dual_grid,
            input_transform=input_transform,
            rht_block_size=rht_block_size,
            rht_seed=rht_seed,
            grouped_min_tokens=grouped_min_tokens,
            fused_swiglu_min_rows=fused_swiglu_min_rows,
            backend=backend,
            act=act,
        )
    finally:
        del tensors


# ---------------------------------------------------------------------------
# 6. Model-Level Layer-by-Layer Save & In-Place Adapter Installer
# ---------------------------------------------------------------------------


def _unwrap_group(grp: Any) -> SpecBucketedLinearGroup:
    inner = getattr(grp, "group", grp)
    if not isinstance(inner, SpecBucketedLinearGroup):
        raise TypeError(f"Expected SpecBucketedLinearGroup, got {type(grp)}")
    return inner


def _unwrap_linear(mod: Any) -> nn.Module:
    if isinstance(mod, _L5_LINEAR_TYPES):
        return mod
    inner = getattr(mod, "linear", mod)
    return inner


def _extract_dense_weight_and_bias(mod: nn.Module) -> tuple[mx.array, mx.array | None]:
    m = _unwrap_linear(mod)
    scales = getattr(m, "scales", None)
    if scales is not None and hasattr(m, "weight"):
        spec = getattr(m, "spec", None)
        if isinstance(spec, Mapping) and "bits" in spec and "group_size" in spec:
            gs = int(spec["group_size"])
            bits = int(spec["bits"])
            mode = str(spec.get("mode", "affine"))
        else:
            gs = int(getattr(m, "group_size", 64))
            bits = int(getattr(m, "bits", 4))
            mode = str(getattr(m, "mode", "affine"))
        w = mx.dequantize(
            m.weight,
            scales,
            getattr(m, "biases", None),
            group_size=gs,
            bits=bits,
            mode=mode,
        )
    else:
        w = m.weight
    return w, getattr(m, "bias", None)


def _split_bucket_module(
    bucket_mod: nn.Module,
    sub_names: Sequence[str],
    stops: Sequence[int],
) -> dict[str, nn.Module]:
    """Split a fused bucket (`L5Linear`, `Linear`, or `QuantizedLinear`) into named submodules."""
    m = _unwrap_linear(bucket_mod)
    if not stops or len(sub_names) == 1:
        return {sub_names[0]: m}

    edges = [0, *(int(s) for s in stops), _linear_out_features(m)]
    out: dict[str, nn.Module] = {}
    if isinstance(m, L5D8Linear):
        common_d8 = dict(
            bpw=m.bpw,
            input_transform=m.input_transform,
            enable_coarse_bit=m.enable_coarse_bit,
            rht_sign_bits=m.rht_sign_bits,
            rht_seed=m.rht_seed,
            rht_block_size=m.rht_block_size,
            backend=m.backend,
            tiled_min_tokens=m.tiled_min_tokens,
        )
        for nm, s0, s1 in zip(sub_names, edges[:-1], edges[1:]):
            f_sl = mx.contiguous(m.fused[s0:s1])
            b_sl = mx.contiguous(m.bias[s0:s1]) if m.bias is not None else None
            out[nm] = L5D8Linear(f_sl, bias=b_sl, **common_d8)
        return out

    if isinstance(m, L5Linear):
        common = dict(
            box_bits=m.box_bits,
            symmetric=m.symmetric,
            use_subgain=m.use_subgain,
            dual_grid=m.dual_grid,
            input_transform=m.input_transform,
            rht_sign_bits=m.rht_sign_bits,
            rht_seed=m.rht_seed,
            rht_block_size=m.rht_block_size,
            backend=m.backend,
            tiled_min_tokens=m.tiled_min_tokens,
        )
        for nm, s0, s1 in zip(sub_names, edges[:-1], edges[1:]):
            f_sl = mx.contiguous(m.fused[s0:s1])
            b_sl = mx.contiguous(m.bias[s0:s1]) if m.bias is not None else None
            out[nm] = L5Linear(f_sl, bias=b_sl, **common)
        return out

    if isinstance(m, nn.QuantizedLinear):
        in_dims = (int(m.weight.shape[1]) * 32) // int(m.bits)
        has_qb = getattr(m, "biases", None) is not None
        has_lb = getattr(m, "bias", None) is not None
        for nm, s0, s1 in zip(sub_names, edges[:-1], edges[1:]):
            sub = nn.QuantizedLinear(
                in_dims, s1 - s0, bias=has_lb, group_size=int(m.group_size), bits=int(m.bits)
            )
            sub.weight = mx.contiguous(m.weight[s0:s1])
            sub.scales = mx.contiguous(m.scales[s0:s1])
            if has_qb:
                sub.biases = mx.contiguous(m.biases[s0:s1])
            if has_lb:
                sub.bias = mx.contiguous(m.bias[s0:s1])
            out[nm] = sub
        return out

    if isinstance(m, nn.Linear):
        in_dims = int(m.weight.shape[1])
        has_lb = getattr(m, "bias", None) is not None
        for nm, s0, s1 in zip(sub_names, edges[:-1], edges[1:]):
            sub_d = nn.Linear(in_dims, s1 - s0, bias=has_lb)
            sub_d.weight = mx.contiguous(m.weight[s0:s1])
            if has_lb:
                sub_d.bias = mx.contiguous(m.bias[s0:s1])
            out[nm] = sub_d
        return out

    raise TypeError(f"Unsupported bucket module type: {type(m)}")


def _unpack_group_to_named_modules(grp: Any) -> OrderedDict[str, nn.Module]:
    inner = _unwrap_group(grp)
    named: OrderedDict[str, nn.Module] = OrderedDict()
    for bucket_mod, (sub_names, stops) in zip(inner.buckets, inner._bucket_meta):
        parts = _split_bucket_module(bucket_mod, sub_names, stops)
        for nm in sub_names:
            named[nm] = parts[nm]
    ordered: OrderedDict[str, nn.Module] = OrderedDict()
    for nm in inner.names:
        ordered[nm] = named[nm]
    return ordered


def _module_spec_diff(
    mod: L5Linear | L5D8Linear | L5ExpertProjection,
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    mod_codec = str(getattr(mod, "codec", DEFAULT_L5_CODEC))
    def_codec = str(defaults.get("codec", DEFAULT_L5_CODEC))
    if mod_codec != def_codec:
        diff["codec"] = mod_codec
    if int(mod.box_bits) != int(defaults["box_bits"]):
        diff["box_bits"] = int(mod.box_bits)
    if bool(mod.symmetric) != bool(defaults["symmetric"]):
        diff["symmetric"] = bool(mod.symmetric)
    if bool(mod.use_subgain) != bool(defaults["use_subgain"]):
        diff["use_subgain"] = bool(mod.use_subgain)
    if bool(mod.dual_grid) != bool(defaults.get("dual_grid", False)):
        diff["dual_grid"] = bool(mod.dual_grid)
    if str(mod.input_transform) != str(defaults["input_transform"]):
        diff["input_transform"] = str(mod.input_transform)
    if mod.input_transform == "rht4096":
        if int(mod.rht_block_size) != int(defaults["rht_block_size"]):
            diff["rht_block_size"] = int(mod.rht_block_size)
        if int(mod.rht_seed) != int(defaults["rht_seed"]):
            diff["rht_seed"] = int(mod.rht_seed)
    return diff


def collect_h_diag_map(
    samples_by_stem: Mapping[str, Sequence[Any]],
    *,
    shared_prefix_tokens: int = 0,
) -> dict[str, np.ndarray]:
    """Accumulate diagonal input curvature ``H_ii = mean(x_i^2)`` per projection stem.

    Uses ``WeightedHDiagAccumulator`` (``O(K)`` RAM) and deduplicates shared prompt-prefix
    tokens (``shared_prefix_tokens``) on sequences after index 0 so long system prefixes do
    not overwhelm domain-specific tokens during calibration (``fs-qiq5``).
    """
    from .weighted_cvp import WeightedHDiagAccumulator

    pfx_skip = max(0, int(shared_prefix_tokens))
    out: dict[str, np.ndarray] = {}
    for raw_stem, batches in samples_by_stem.items():
        stem = _normalize_l5_stem(str(raw_stem))
        acc: WeightedHDiagAccumulator | None = None
        for seq_idx, arr in enumerate(batches):
            arr_np = np.asarray(arr, dtype=np.float32)
            if arr_np.ndim == 0 or arr_np.size == 0:
                continue
            if arr_np.ndim == 1:
                arr_2d = arr_np[None, :]
            else:
                arr_2d = arr_np.reshape(-1, arr_np.shape[-1])
            if seq_idx > 0 and pfx_skip > 0:
                if arr_2d.shape[0] <= pfx_skip:
                    continue
                arr_2d = arr_2d[pfx_skip:]
            if acc is None:
                acc = WeightedHDiagAccumulator(int(arr_2d.shape[-1]))
            acc.update(arr_2d)
        if acc is not None and acc.count > 0:
            out[stem] = acc.finalize()
    return out


def _lookup_h_diag(
    h_diag_map: Mapping[str, Any] | None,
    stem: str,
) -> Any | None:
    if not h_diag_map:
        return None
    if stem in h_diag_map:
        return h_diag_map[stem]
    m_stem = f"model.{stem}"
    if m_stem in h_diag_map:
        return h_diag_map[m_stem]
    norm = _normalize_l5_stem(stem)
    return h_diag_map.get(norm)


def _select_l5_linear_with_optional_h_diag(
    m: nn.Module,
    spec: Mapping[str, Any],
    *,
    encoder_mode: str,
    backend: str,
    alpha_grid: tuple[float, ...] | None,
    h_diag: Any | None = None,
    adaptive_fwht_gate: bool = False,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
) -> L5Linear | L5D8Linear:
    req_codec = str(spec.get("codec", DEFAULT_L5_CODEC))
    box_bits = int(spec["box_bits"])
    sym = bool(spec["symmetric"])
    subgain = bool(spec["use_subgain"])
    dg = bool(spec.get("dual_grid", False))
    in_tf = str(spec["input_transform"])

    if req_codec in L5_D8_CODECS:
        w_chk, _ = _extract_dense_weight_and_bias(m)
        k_dim = int(w_chk.shape[1])
        eff_codec, fb_bits = resolve_l5_codec_for_k(req_codec, k_dim)
        if eff_codec in L5_D8_CODECS:
            return L5D8Linear.from_linear(
                m,
                bpw=l5_d8_bpw_for_codec(eff_codec),
                input_transform=in_tf,
                encoder_mode=encoder_mode,
                enable_coarse_bit=bool(spec.get("enable_coarse_bit", True)),
                rht_seed=int(spec["rht_seed"]),
                rht_block_size=int(spec["rht_block_size"]),
                backend=backend,
            )
        # Non-128-divisible shape (e.g. Gemma-4 K=704 = 11x64): automatic fallback to l5_box_g64.
        box_bits = fb_bits
        if in_tf == "fwht128":
            in_tf = "fwht64"

    # Standalone L5Linear has no runtime input permutation; ESG_32 is only mathematically
    # valid via paired `apply_swiglu_esg_permutation` on `(gate, up, down)` BEFORE packing.
    # Forcing `use_esg=False` here prevents corrupting non-SwiGLU projections and guarantees
    # `adaptive_fwht_gate=True` never compares unpermuted `w_np` against permuted `deq_zero`.
    del use_esg
    if h_diag is not None and box_bits in (4, 5):
        if adaptive_fwht_gate:
            from .l5_lattice import dequantize_l5_fused_g64_np, fwht64_np
            from .weighted_cvp import select_fwht_vs_zero_fwht, weighted_h_error

            w_ref_mx, _ = _extract_dense_weight_and_bias(m)
            w_f32 = w_ref_mx.astype(mx.float32)  # guard: allow-fp32
            mx.eval(w_f32)  # guard: allow-eval
            w_np = np.asarray(w_f32, dtype=np.float32)

            cand_zero = L5Linear.from_linear(
                m,
                box_bits=box_bits,
                input_transform="none",
                encoder_mode=encoder_mode,
                use_subgain=subgain,
                symmetric=sym,
                dual_grid=dg,
                rht_seed=int(spec["rht_seed"]),
                rht_block_size=int(spec["rht_block_size"]),
                backend=backend,
                alpha_grid=alpha_grid,
                h_diag=h_diag,
                use_esg=False,
                damp_ratio=damp_ratio,
            )
            cand_fwht = L5Linear.from_linear(
                m,
                box_bits=box_bits,
                input_transform="fwht64",
                encoder_mode=encoder_mode,
                use_subgain=subgain,
                symmetric=sym,
                dual_grid=dg,
                rht_seed=int(spec["rht_seed"]),
                rht_block_size=int(spec["rht_block_size"]),
                backend=backend,
                alpha_grid=alpha_grid,
            )
            mx.eval(cand_zero.fused, cand_fwht.fused)  # guard: allow-eval
            deq_zero = dequantize_l5_fused_g64_np(
                np.asarray(cand_zero.fused), box_bits=box_bits, symmetric=sym, use_subgain=subgain, dual_grid=dg
            )
            deq_fwht = fwht64_np(
                dequantize_l5_fused_g64_np(
                    np.asarray(cand_fwht.fused), box_bits=box_bits, symmetric=sym, use_subgain=subgain, dual_grid=dg
                )
            )
            err_zero = weighted_h_error(w_np, deq_zero, h_diag)
            err_fwht = weighted_h_error(w_np, deq_fwht, h_diag)
            gate = select_fwht_vs_zero_fwht(err_zero, err_fwht)
            return cand_zero if gate.use_zero_fwht else cand_fwht
        if in_tf == "none":
            return L5Linear.from_linear(
                m,
                box_bits=box_bits,
                input_transform="none",
                encoder_mode=encoder_mode,
                use_subgain=subgain,
                symmetric=sym,
                dual_grid=dg,
                rht_seed=int(spec["rht_seed"]),
                rht_block_size=int(spec["rht_block_size"]),
                backend=backend,
                alpha_grid=alpha_grid,
                h_diag=h_diag,
                use_esg=False,
                damp_ratio=damp_ratio,
            )

    return L5Linear.from_linear(
        m,
        box_bits=box_bits,
        input_transform=in_tf,
        encoder_mode=encoder_mode,
        use_subgain=subgain,
        symmetric=sym,
        dual_grid=dg,
        rht_seed=int(spec["rht_seed"]),
        rht_block_size=int(spec["rht_block_size"]),
        backend=backend,
        alpha_grid=alpha_grid,
    )


def _quantize_or_reuse_l5_linear(
    mod: nn.Module,
    stem: str,
    *,
    defaults: Mapping[str, Any],
    proj_overrides: Mapping[str, Mapping[str, Any]],
    encoder_mode: str,
    backend: str,
    alpha_grid: tuple[float, ...] | None,
    h_diag_map: Mapping[str, Any] | None = None,
    adaptive_fwht_gate: bool = False,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
) -> tuple[L5Linear | L5D8Linear, dict[str, Any]]:
    m = _unwrap_linear(mod)
    if isinstance(m, _L5_LINEAR_TYPES):
        diff = _module_spec_diff(m, defaults)
        if stem in proj_overrides:
            merged = dict(proj_overrides[stem])
            merged.update(diff)
            diff = merged
        return m, diff

    spec = dict(defaults)
    override = proj_overrides.get(stem) or proj_overrides.get(f"model.{stem}")
    if override:
        spec.update(override)
    h_diag = _lookup_h_diag(h_diag_map, stem)
    l5_lin = _select_l5_linear_with_optional_h_diag(
        m,
        spec,
        encoder_mode=encoder_mode,
        backend=backend,
        alpha_grid=alpha_grid,
        h_diag=h_diag,
        adaptive_fwht_gate=adaptive_fwht_gate,
        use_esg=use_esg,
        damp_ratio=damp_ratio,
    )
    diff = _module_spec_diff(l5_lin, defaults)
    if override:
        for k, v in override.items():
            if k not in (
                "codec",
                "box_bits",
                "symmetric",
                "use_subgain",
                "dual_grid",
                "input_transform",
                "rht_block_size",
                "rht_seed",
            ):
                diff[k] = v
    return l5_lin, diff


def _quantize_or_reuse_l5_switch_glu(
    switch_glu: Any,
    layer_idx: int,
    *,
    defaults: Mapping[str, Any],
    proj_overrides: Mapping[str, Mapping[str, Any]],
    encoder_mode: str,
    backend: str,
    alpha_grid: tuple[float, ...] | None,
    grouped_min_tokens: int,
    fused_swiglu_min_rows: int,
    chunk_rows: int,
    h_diag_map: Mapping[str, Any] | None = None,
    adaptive_fwht_gate: bool = False,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
    act: str = "swiglu",
) -> tuple[FastL5SwitchGLUAdapter, dict[str, dict[str, Any]]]:
    pfx = f"layers.{layer_idx}.mlp.switch_mlp"
    gu_stem = f"{pfx}.gate_up_proj"
    dn_stem = f"{pfx}.down_proj"
    diffs: dict[str, dict[str, Any]] = {}

    if isinstance(switch_glu, FastL5SwitchGLUAdapter):
        gu_d = _module_spec_diff(switch_glu.gate_up_proj, defaults)
        dn_d = _module_spec_diff(switch_glu.down_proj, defaults)
        if gu_d:
            diffs[gu_stem] = gu_d
        if dn_d:
            diffs[dn_stem] = dn_d
        return switch_glu, diffs

    gu_spec = dict(defaults)
    dn_spec = dict(defaults)
    if gu_stem in proj_overrides:
        gu_spec.update(proj_overrides[gu_stem])
    if dn_stem in proj_overrides:
        dn_spec.update(proj_overrides[dn_stem])

    if hasattr(switch_glu, "gate_up_proj"):
        w_gu, _ = _extract_dense_weight_and_bias(switch_glu.gate_up_proj)
    elif hasattr(switch_glu, "gate_proj") and hasattr(switch_glu, "up_proj"):
        w_g, _ = _extract_dense_weight_and_bias(switch_glu.gate_proj)
        w_u, _ = _extract_dense_weight_and_bias(switch_glu.up_proj)
        w_gu = mx.concatenate([w_g, w_u], axis=1)
    else:
        raise ValueError(
            "Expected switch_mlp with either 'gate_up_proj' or ('gate_proj', 'up_proj')"
        )
    w_dn, _ = _extract_dense_weight_and_bias(switch_glu.down_proj)

    h_gu = _lookup_h_diag(h_diag_map, gu_stem)
    h_dn = _lookup_h_diag(h_diag_map, dn_stem)
    if use_esg and h_dn is not None:
        from .weighted_cvp import apply_swiglu_esg_permutation

        mid = int(w_gu.shape[1]) // 2
        w_g_p, w_u_p, w_dn_p, h_dn_p = apply_swiglu_esg_permutation(
            w_gu[:, :mid, :], w_gu[:, mid:, :], w_dn, h_dn, block_dim=32
        )
        w_gu = mx.concatenate([mx.array(w_g_p), mx.array(w_u_p)], axis=1)
        w_dn = mx.array(w_dn_p)
        h_dn = h_dn_p

    def _build_expert_proj(w_arr: mx.array, spec: Mapping[str, Any], h_vec: Any | None) -> L5ExpertProjection:
        bb = int(spec["box_bits"])
        sym = bool(spec["symmetric"])
        sg = bool(spec["use_subgain"])
        dg = bool(spec.get("dual_grid", False))
        itf = str(spec["input_transform"])
        # L5ExpertProjection uses l5_box_g64 (g64 groups); downgrade fwht128 -> fwht64 like dense fallback.
        if itf == "fwht128":
            itf = "fwht64"
        if h_vec is not None and bb in (4, 5):
            if adaptive_fwht_gate:
                from .l5_lattice import dequantize_l5_fused_g64_np, fwht64_np
                from .weighted_cvp import select_fwht_vs_zero_fwht, weighted_h_error

                w_f32 = w_arr.astype(mx.float32)  # guard: allow-fp32
                mx.eval(w_f32)  # guard: allow-eval
                w_np = np.asarray(w_f32, dtype=np.float32)
                p_zero = L5ExpertProjection.from_weight(
                    w_arr,
                    box_bits=bb,
                    input_transform="none",
                    encoder_mode=encoder_mode,
                    use_subgain=sg,
                    symmetric=sym,
                    dual_grid=dg,
                    rht_seed=int(spec["rht_seed"]),
                    rht_block_size=int(spec["rht_block_size"]),
                    backend=backend,
                    alpha_grid=alpha_grid,
                    chunk_rows=chunk_rows,
                    h_diag=h_vec,
                    use_esg=False,
                    damp_ratio=damp_ratio,
                )
                p_fwht = L5ExpertProjection.from_weight(
                    w_arr,
                    box_bits=bb,
                    input_transform="fwht64",
                    encoder_mode=encoder_mode,
                    use_subgain=sg,
                    symmetric=sym,
                    dual_grid=dg,
                    rht_seed=int(spec["rht_seed"]),
                    rht_block_size=int(spec["rht_block_size"]),
                    backend=backend,
                    alpha_grid=alpha_grid,
                    chunk_rows=chunk_rows,
                )
                mx.eval(p_zero.fused, p_fwht.fused)  # guard: allow-eval
                dz = dequantize_l5_fused_g64_np(
                    np.asarray(p_zero.fused), box_bits=bb, symmetric=sym, use_subgain=sg, dual_grid=dg
                )
                df = fwht64_np(
                    dequantize_l5_fused_g64_np(
                        np.asarray(p_fwht.fused), box_bits=bb, symmetric=sym, use_subgain=sg, dual_grid=dg
                    )
                )
                gate = select_fwht_vs_zero_fwht(
                    weighted_h_error(w_np, dz, h_vec), weighted_h_error(w_np, df, h_vec)
                )
                return p_zero if gate.use_zero_fwht else p_fwht
            if itf == "none":
                return L5ExpertProjection.from_weight(
                    w_arr,
                    box_bits=bb,
                    input_transform="none",
                    encoder_mode=encoder_mode,
                    use_subgain=sg,
                    symmetric=sym,
                    dual_grid=dg,
                    rht_seed=int(spec["rht_seed"]),
                    rht_block_size=int(spec["rht_block_size"]),
                    backend=backend,
                    alpha_grid=alpha_grid,
                    chunk_rows=chunk_rows,
                    h_diag=h_vec,
                    use_esg=False,
                    damp_ratio=damp_ratio,
                )
        return L5ExpertProjection.from_weight(
            w_arr,
            box_bits=bb,
            input_transform=itf,
            encoder_mode=encoder_mode,
            use_subgain=sg,
            symmetric=sym,
            dual_grid=dg,
            rht_seed=int(spec["rht_seed"]),
            rht_block_size=int(spec["rht_block_size"]),
            backend=backend,
            alpha_grid=alpha_grid,
            chunk_rows=chunk_rows,
        )

    gu_proj = _build_expert_proj(w_gu, gu_spec, h_gu)
    del w_gu
    dn_proj = _build_expert_proj(w_dn, dn_spec, h_dn)
    del w_dn

    adapter = FastL5SwitchGLUAdapter(
        gu_proj,
        dn_proj,
        grouped_min_tokens=int(grouped_min_tokens),
        fused_swiglu_min_rows=int(fused_swiglu_min_rows),
        backend=backend,
        act=act,
    )
    gu_d = _module_spec_diff(gu_proj, defaults)
    dn_d = _module_spec_diff(dn_proj, defaults)
    std_spec_keys = (
        "codec",
        "box_bits",
        "symmetric",
        "use_subgain",
        "dual_grid",
        "input_transform",
        "rht_block_size",
        "rht_seed",
    )
    if gu_stem in proj_overrides:
        for k, v in proj_overrides[gu_stem].items():
            if k not in std_spec_keys:
                gu_d[k] = v
    if dn_stem in proj_overrides:
        for k, v in proj_overrides[dn_stem].items():
            if k not in std_spec_keys:
                dn_d[k] = v
    if gu_d:
        diffs[gu_stem] = gu_d
    if dn_d:
        diffs[dn_stem] = dn_d
    return adapter, diffs


def save_l5_model_dir(
    model: Any,
    l5_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
    codec: str = DEFAULT_L5_CODEC,
    box_bits: int = DEFAULT_L5_BOX_BITS,
    encoder_mode: str = "fast",
    use_subgain: bool = True,
    symmetric: bool = True,
    input_transform: str = "fwht64",
    rht_seed: int = DEFAULT_L5_RHT_SEED,
    rht_block_size: int = DEFAULT_L5_RHT_BLOCK_SIZE,
    backend: str = "auto",
    alpha_grid: tuple[float, ...] | None = None,
    projection_specs: Mapping[str, Mapping[str, Any]] | None = None,
    include_shared_expert: bool = False,
    include_rht_sign_bits: bool = False,
    in_place: bool = False,
    grouped_min_tokens: int = DEFAULT_L5_GROUPED_MIN_TOKENS,
    fused_swiglu_min_rows: int = DEFAULT_L5_FUSED_SWIGLU_MIN_ROWS,
    chunk_rows: int = 8192,
    dual_grid: bool | str = "auto",
    enable_coarse_bit: bool = True,
    extra_metadata: Mapping[str, Any] | None = None,
    h_diag_map: Mapping[str, Any] | None = None,
    adaptive_fwht_gate: bool = False,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
) -> L5LayerManifest:
    """Quantize (or export existing L5 adapters) layer-by-layer to ``l5_dir`` with flat peak RAM.

    Supports:
      - ``FastQwen3Model`` dense decoder layers (``linear_attn``, ``self_attn``, ``SwiGLUMLP``),
        preserving canonical per-projection keys (re-interleaving ``q_proj`` rows cleanly).
      - ``Qwen4LanguageModel`` MoE layers (``mlp.switch_mlp`` -> ``FastL5SwitchGLUAdapter``).
      - Generic ``nn.Module`` dense decoder layers (``self_attn.{q,k,v,o}_proj``,
        ``mlp.{gate,up,down}_proj``).
      - Half-Major v2 ``codec="l5_d8_g128_4bpw"`` / ``"l5_d8_g128_3bpw"`` with automatic
        ``format_version=2`` manifest bump and automatic ``l5_box_g64`` fallback on shapes
        with ``K % 128 != 0`` (e.g., Gemma-4 ``K = 704``).

    When ``in_place=True``, each quantized layer immediately replaces its base weights on ``model``
    and calls ``mx.clear_cache()`` so memory decreases monotonically during conversion.
    """
    v_codec = _validate_l5_codec(codec, "save_l5_model_dir")
    eff_default_bits = (
        l5_d8_bpw_for_codec(v_codec) + 1
        if (v_codec in L5_D8_CODECS and box_bits == DEFAULT_L5_BOX_BITS)
        else box_bits
    )
    v_bits = _validate_l5_box_bits(eff_default_bits)
    v_tf = _validate_l5_input_transform(input_transform, "save_l5_model_dir", codec=v_codec)
    v_rbs = _validate_l5_rht_block_size(rht_block_size)
    v_seed = _validate_int_not_bool(rht_seed, "rht_seed")
    if not isinstance(symmetric, bool):
        raise ValueError(f"Expected boolean for symmetric, got {symmetric!r}")
    if not isinstance(use_subgain, bool):
        raise ValueError(f"Expected boolean for use_subgain, got {use_subgain!r}")
    is_auto_dg = isinstance(dual_grid, str) and dual_grid == "auto"
    if v_codec in L5_D8_CODECS:
        if not is_auto_dg and dual_grid:
            raise ValueError(f"dual_grid=True is not supported for codec={v_codec!r}")
        v_dg = False
    else:
        v_dg = _resolve_l5_dual_grid(
            v_bits, dual_grid, symmetric=symmetric, context="save_l5_model_dir"
        )
    _validate_l5_backend(backend)

    l5_root = Path(l5_dir).expanduser().resolve()
    l5_root.mkdir(parents=True, exist_ok=True)

    model_layers = getattr(model, "layers", None)
    if model_layers is None:
        inner_m = getattr(model, "model", None)
        model_layers = getattr(inner_m, "layers", None)
    if not isinstance(model_layers, Sequence) or not model_layers:
        raise ValueError("Model must expose a non-empty 'layers' sequence")

    num_layers = len(model_layers)
    target_layers = (
        list(range(num_layers))
        if layers is None
        else sorted({int(i) for i in layers})
    )
    for li in target_layers:
        if not (0 <= li < num_layers):
            raise ValueError(f"Layer index {li} out of range [0, {num_layers})")

    defaults: dict[str, Any] = {
        "codec": v_codec,
        "box_bits": v_bits,
        "symmetric": symmetric,
        "use_subgain": use_subgain,
        "dual_grid": v_dg,
        "enable_coarse_bit": bool(enable_coarse_bit),
        "input_transform": v_tf,
        "rht_block_size": v_rbs,
        "rht_seed": v_seed,
    }
    norm_overrides: dict[str, dict[str, Any]] = {}
    if projection_specs:
        for raw_stem, raw_entry in projection_specs.items():
            s = _normalize_l5_stem(str(raw_stem))
            validated_entry = _validate_projection_spec_entry(s, raw_entry, default_codec=v_codec)
            eff_codec = str(validated_entry.get("codec", v_codec))
            eff_bits = int(validated_entry.get("box_bits", v_bits))
            eff_sym = bool(validated_entry.get("symmetric", symmetric))
            if eff_codec in L5_D8_CODECS:
                if validated_entry.get("dual_grid", False):
                    raise ValueError(
                        f"dual_grid=True is not supported for codec={eff_codec!r} "
                        f"in projection_specs[{s!r}]"
                    )
            elif "dual_grid" in validated_entry:
                _validate_l5_dual_grid(
                    eff_bits,
                    validated_entry["dual_grid"],
                    symmetric=eff_sym,
                    context=f"projection_specs[{s!r}]",
                )
            elif is_auto_dg:
                eff_dg = _resolve_dual_grid(eff_bits, "auto", symmetric=eff_sym)
                if eff_dg != v_dg:
                    validated_entry["dual_grid"] = eff_dg
            else:
                _validate_l5_dual_grid(
                    eff_bits,
                    v_dg,
                    symmetric=eff_sym,
                    context=f"projection_specs[{s!r}]",
                )
            norm_overrides[s] = validated_entry

    layer_files: dict[int, str] = {}
    recorded_specs: dict[str, dict[str, Any]] = {}
    saw_dense = False
    saw_moe = False
    enable_fusion = bool(getattr(model, "enable_fusion", True))

    for li in target_layers:
        layer = model_layers[li]
        layer_tensors: dict[str, mx.array] = {}
        lpx = f"layers.{li}"
        wcvp_no_esg_kw = {
            "h_diag_map": h_diag_map,
            "adaptive_fwht_gate": adaptive_fwht_gate,
            "use_esg": False,
            "damp_ratio": damp_ratio,
        }
        wcvp_moe_kw = {
            "h_diag_map": h_diag_map,
            "adaptive_fwht_gate": adaptive_fwht_gate,
            "use_esg": use_esg,
            "damp_ratio": damp_ratio,
        }

        # 0. Dict-style decoder layers (`FastGemma4Model.layers[li]`, excluding `nn.Module` which subclasses `dict`)
        if isinstance(layer, dict) and not isinstance(layer, nn.Module):
            dict_esg_mods: dict[str, nn.Module] = {}
            dict_mlp_wcvp_kw = wcvp_no_esg_kw
            gu_dict_sub = layer.get("gate_up_proj")
            dn_dict_sub = layer.get("down_proj")
            dn_dict_stem = f"{lpx}.mlp.down_proj"
            h_dn_dict = _lookup_h_diag(h_diag_map, dn_dict_stem)
            if (
                use_esg
                and h_dn_dict is not None
                and gu_dict_sub is not None
                and dn_dict_sub is not None
                and isinstance(_unwrap_linear(gu_dict_sub), (nn.Linear, nn.QuantizedLinear))
                and isinstance(_unwrap_linear(dn_dict_sub), (nn.Linear, nn.QuantizedLinear))
            ):
                _wgu_d, _bgu_d = _extract_dense_weight_and_bias(_unwrap_linear(gu_dict_sub))
                _wdn_d, _bdn_d = _extract_dense_weight_and_bias(_unwrap_linear(dn_dict_sub))
                if int(_wgu_d.shape[0]) == 2 * int(_wdn_d.shape[1]) and int(_wdn_d.shape[1]) % 32 == 0:
                    from .weighted_cvp import apply_swiglu_esg_permutation

                    _mid_d = int(_wdn_d.shape[1])
                    _wg_dp, _wu_dp, _wd_dp, _hd_dp, _perm_d, _ = apply_swiglu_esg_permutation(
                        _wgu_d[:_mid_d], _wgu_d[_mid_d:], _wdn_d, h_dn_dict, block_dim=32, return_perm=True
                    )
                    _gu_p_mod = nn.Linear(
                        int(_wgu_d.shape[1]), int(_wgu_d.shape[0]), bias=_bgu_d is not None
                    )
                    _gu_p_mod.weight = mx.concatenate([mx.array(_wg_dp), mx.array(_wu_dp)], axis=0)
                    if _bgu_d is not None:
                        _pi_mx = mx.array(_perm_d.astype(np.int32))
                        _gu_p_mod.bias = mx.concatenate(
                            [mx.take(_bgu_d[:_mid_d], _pi_mx, axis=0), mx.take(_bgu_d[_mid_d:], _pi_mx, axis=0)],
                            axis=0,
                        )
                    _dn_p_mod = nn.Linear(
                        int(_wd_dp.shape[1]), int(_wd_dp.shape[0]), bias=_bdn_d is not None
                    )
                    _dn_p_mod.weight = mx.array(_wd_dp)
                    if _bdn_d is not None:
                        _dn_p_mod.bias = _bdn_d
                    dict_esg_mods["gate_up_proj"] = _gu_p_mod
                    dict_esg_mods["down_proj"] = _dn_p_mod
                    _esg_dict_h = dict(h_diag_map or {})
                    _esg_dict_h[dn_dict_stem] = _hd_dp
                    dict_mlp_wcvp_kw = {
                        "h_diag_map": _esg_dict_h,
                        "adaptive_fwht_gate": adaptive_fwht_gate,
                        "use_esg": False,
                        "damp_ratio": damp_ratio,
                    }

            dict_proj_map = (
                ("qkv_proj", f"{lpx}.self_attn.qkv_proj"),
                ("q_proj", f"{lpx}.self_attn.q_proj"),
                ("o_proj", f"{lpx}.self_attn.o_proj"),
                ("gate_up_proj", f"{lpx}.mlp.gate_up_proj"),
                ("down_proj", f"{lpx}.mlp.down_proj"),
            )
            for key_name, stem in dict_proj_map:
                sub = layer.get(key_name)
                if sub is not None and isinstance(_unwrap_linear(sub), (nn.Linear, nn.QuantizedLinear, *_L5_LINEAR_TYPES)):
                    src_mod = dict_esg_mods.get(key_name, sub)
                    eff_kw = dict_mlp_wcvp_kw if key_name in ("gate_up_proj", "down_proj") else wcvp_no_esg_kw
                    l5_m, diff = _quantize_or_reuse_l5_linear(
                        src_mod,
                        stem,
                        defaults=defaults,
                        proj_overrides=norm_overrides,
                        encoder_mode=encoder_mode,
                        backend=backend,
                        alpha_grid=alpha_grid,
                        **eff_kw,
                    )
                    layer_tensors.update(
                        extract_l5_linear_tensors(l5_m, stem, include_rht_sign_bits=include_rht_sign_bits)
                    )
                    if diff:
                        recorded_specs[stem] = diff
                    if in_place and isinstance(layer, dict) and sub is not l5_m:
                        old_q_split = layer.get("q_proj_split") if key_name == "qkv_proj" else None
                        old_kv_only = layer.get("kv_proj_only") if key_name == "qkv_proj" else None
                        layer[key_name] = l5_m
                        layer.pop(f"_mpp_i8_{key_name}", None)
                        if key_name == "qkv_proj":
                            _refresh_gemma4_dict_qkv_splits(
                                layer,
                                l5_m,
                                old_q_split=old_q_split,
                                old_kv_only=old_kv_only,
                            )
                        if key_name in ("gate_up_proj", "down_proj"):
                            for mk in ("w_gu", "w_g", "w_u", "w_dn"):
                                layer.pop(mk, None)
                    del l5_m
                    saw_dense = True
            moe_ex = layer.get("moe_experts")
            if moe_ex is not None and (
                isinstance(moe_ex, FastL5SwitchGLUAdapter)
                or (getattr(moe_ex, "gate_up_proj", None) is not None and getattr(moe_ex, "down_proj", None) is not None)
            ):
                adapter, moe_diffs = _quantize_or_reuse_l5_switch_glu(
                    moe_ex,
                    li,
                    defaults=defaults,
                    proj_overrides=norm_overrides,
                    encoder_mode=encoder_mode,
                    backend=backend,
                    alpha_grid=alpha_grid,
                    grouped_min_tokens=grouped_min_tokens,
                    fused_swiglu_min_rows=fused_swiglu_min_rows,
                    chunk_rows=chunk_rows,
                    act="geglu",
                    **wcvp_moe_kw,
                )
                layer_tensors.update(
                    extract_l5_switch_glu_tensors(adapter, li, include_rht_sign_bits=include_rht_sign_bits)
                )
                recorded_specs.update(moe_diffs)
                saw_moe = True
                if in_place and isinstance(layer, dict) and layer.get("moe_experts") is not adapter:
                    layer["moe_experts"] = adapter
                else:
                    del adapter
            if not layer_tensors:
                raise ValueError(f"No supported L5 projections found in dict layer {li}")
            rel_name = save_l5_layer_safetensors(l5_root, li, layer_tensors)
            layer_files[li] = rel_name
            del layer_tensors
            mx.clear_cache()
            continue

        # 1. MoE routed experts (`Qwen4LanguageModel` `_SwitchGLU` or `FastL5SwitchGLUAdapter`)
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "switch_mlp") and getattr(mlp, "switch_mlp") is not None:
            adapter, moe_diffs = _quantize_or_reuse_l5_switch_glu(
                mlp.switch_mlp,
                li,
                defaults=defaults,
                proj_overrides=norm_overrides,
                encoder_mode=encoder_mode,
                backend=backend,
                alpha_grid=alpha_grid,
                grouped_min_tokens=grouped_min_tokens,
                fused_swiglu_min_rows=fused_swiglu_min_rows,
                chunk_rows=chunk_rows,
                act="swiglu",
                **wcvp_moe_kw,
            )
            layer_tensors.update(
                extract_l5_switch_glu_tensors(
                    adapter, li, include_rht_sign_bits=include_rht_sign_bits
                )
            )
            recorded_specs.update(moe_diffs)
            saw_moe = True
            if in_place and mlp.switch_mlp is not adapter:
                old_sw = mlp.switch_mlp
                mlp.switch_mlp = adapter
                del old_sw
            else:
                del adapter

        # 2. FastQwen3 `GatedDeltaLayer` (`linear_attn`)
        lin_attn = getattr(layer, "linear_attn", None)
        if lin_attn is not None and hasattr(lin_attn, "in_group") and hasattr(lin_attn, "out_proj"):
            named_in = _unpack_group_to_named_modules(lin_attn.in_group)
            name_to_stem = {
                "qkv": f"{lpx}.linear_attn.in_proj_qkv",
                "z": f"{lpx}.linear_attn.in_proj_z",
                "b": f"{lpx}.linear_attn.in_proj_b",
                "a": f"{lpx}.linear_attn.in_proj_a",
            }
            new_in_pairs: list[tuple[str, nn.Module]] = []
            for nm, sub_m in named_in.items():
                stem = name_to_stem[nm]
                l5_m, diff = _quantize_or_reuse_l5_linear(
                    sub_m,
                    stem,
                    defaults=defaults,
                    proj_overrides=norm_overrides,
                    encoder_mode=encoder_mode,
                    backend=backend,
                    alpha_grid=alpha_grid,
                    **wcvp_no_esg_kw,
                )
                layer_tensors.update(
                    extract_l5_linear_tensors(
                        l5_m, stem, include_rht_sign_bits=include_rht_sign_bits
                    )
                )
                if diff:
                    recorded_specs[stem] = diff
                new_in_pairs.append((nm, l5_m))
            if in_place:
                old_grp = lin_attn.in_group
                lin_attn.in_group = build_l5_bucketed_linear_group(
                    new_in_pairs, enable_fusion=enable_fusion
                )
                del old_grp
            del new_in_pairs, named_in

            out_stem = f"{lpx}.linear_attn.out_proj"
            l5_out, out_diff = _quantize_or_reuse_l5_linear(
                lin_attn.out_proj,
                out_stem,
                defaults=defaults,
                proj_overrides=norm_overrides,
                encoder_mode=encoder_mode,
                backend=backend,
                alpha_grid=alpha_grid,
                **wcvp_no_esg_kw,
            )
            layer_tensors.update(
                extract_l5_linear_tensors(
                    l5_out, out_stem, include_rht_sign_bits=include_rht_sign_bits
                )
            )
            if out_diff:
                recorded_specs[out_stem] = out_diff
            if in_place and lin_attn.out_proj is not l5_out:
                old_o = lin_attn.out_proj
                lin_attn.out_proj = l5_out
                del old_o
            del l5_out
            saw_dense = True

        # 3. FastQwen3 `FullAttentionLayer` (`self_attn.qkvg_group` + `o_proj`) or generic `self_attn`
        self_attn = getattr(layer, "self_attn", None)
        if self_attn is not None and hasattr(self_attn, "qkvg_group") and hasattr(self_attn, "o_proj"):
            named_qkvg = _unpack_group_to_named_modules(self_attn.qkvg_group)
            num_qh = int(self_attn.num_q_heads)
            h_dim = int(self_attn.head_dim)

            q_stem = f"{lpx}.self_attn.q_proj"
            q_sub, g_sub = named_qkvg["q"], named_qkvg["gate"]
            if (
                not isinstance(_unwrap_linear(q_sub), _L5_LINEAR_TYPES)
                and not isinstance(_unwrap_linear(g_sub), _L5_LINEAR_TYPES)
                and _lookup_h_diag(h_diag_map, q_stem) is not None
            ):
                wq_d, bq_d = _extract_dense_weight_and_bias(q_sub)
                wg_d, bg_d = _extract_dense_weight_and_bias(g_sub)
                w_q_full = interleave_l5_q_gate_to_q_proj(wq_d, wg_d, num_qh, h_dim)
                has_qb = bq_d is not None and bg_d is not None
                q_full_mod = nn.Linear(int(w_q_full.shape[1]), int(w_q_full.shape[0]), bias=has_qb)
                q_full_mod.weight = w_q_full
                if has_qb:
                    q_full_mod.bias = interleave_l5_q_gate_to_q_proj(bq_d, bg_d, num_qh, h_dim)
                l5_q_full, q_diff = _quantize_or_reuse_l5_linear(
                    q_full_mod,
                    q_stem,
                    defaults=defaults,
                    proj_overrides=norm_overrides,
                    encoder_mode=encoder_mode,
                    backend=backend,
                    alpha_grid=alpha_grid,
                    **wcvp_no_esg_kw,
                )
                l5_q, l5_g = split_l5_q_proj_to_q_gate(l5_q_full, num_qh, h_dim)
                g_diff = q_diff
                del q_full_mod, l5_q_full
            else:
                l5_q, q_diff = _quantize_or_reuse_l5_linear(
                    q_sub,
                    q_stem,
                    defaults=defaults,
                    proj_overrides=norm_overrides,
                    encoder_mode=encoder_mode,
                    backend=backend,
                    alpha_grid=alpha_grid,
                    **wcvp_no_esg_kw,
                )
                l5_g, g_diff = _quantize_or_reuse_l5_linear(
                    g_sub,
                    q_stem,
                    defaults=defaults,
                    proj_overrides=norm_overrides,
                    encoder_mode=encoder_mode,
                    backend=backend,
                    alpha_grid=alpha_grid,
                    **wcvp_no_esg_kw,
                )
            if l5_linear_spec_key(l5_q) != l5_linear_spec_key(l5_g):
                raise ValueError(
                    f"Layer {li} self_attn q/gate specs diverged; cannot interleave into {q_stem}"
                )
            q_proj_fused = interleave_l5_q_gate_to_q_proj(
                l5_q.fused, l5_g.fused, num_qh, h_dim
            )
            layer_tensors[f"{q_stem}.fused"] = q_proj_fused
            if l5_q.bias is not None and l5_g.bias is not None:
                layer_tensors[f"{q_stem}.bias"] = interleave_l5_q_gate_to_q_proj(
                    l5_q.bias, l5_g.bias, num_qh, h_dim
                )
            if include_rht_sign_bits and l5_q.rht_sign_bits is not None:
                layer_tensors[f"{q_stem}.rht_sign_bits"] = l5_q.rht_sign_bits
            if q_diff or g_diff:
                recorded_specs[q_stem] = q_diff or g_diff

            k_stem = f"{lpx}.self_attn.k_proj"
            v_stem = f"{lpx}.self_attn.v_proj"
            l5_k, k_diff = _quantize_or_reuse_l5_linear(
                named_qkvg["k"],
                k_stem,
                defaults=defaults,
                proj_overrides=norm_overrides,
                encoder_mode=encoder_mode,
                backend=backend,
                alpha_grid=alpha_grid,
                **wcvp_no_esg_kw,
            )
            l5_v, v_diff = _quantize_or_reuse_l5_linear(
                named_qkvg["v"],
                v_stem,
                defaults=defaults,
                proj_overrides=norm_overrides,
                encoder_mode=encoder_mode,
                backend=backend,
                alpha_grid=alpha_grid,
                **wcvp_no_esg_kw,
            )
            layer_tensors.update(
                extract_l5_linear_tensors(l5_k, k_stem, include_rht_sign_bits=include_rht_sign_bits)
            )
            layer_tensors.update(
                extract_l5_linear_tensors(l5_v, v_stem, include_rht_sign_bits=include_rht_sign_bits)
            )
            if k_diff:
                recorded_specs[k_stem] = k_diff
            if v_diff:
                recorded_specs[v_stem] = v_diff

            if in_place:
                old_qgrp = self_attn.qkvg_group
                self_attn.qkvg_group = build_l5_bucketed_linear_group(
                    [("q", l5_q), ("k", l5_k), ("v", l5_v), ("gate", l5_g)],
                    enable_fusion=enable_fusion,
                )
                del old_qgrp
            del l5_q, l5_g, l5_k, l5_v, named_qkvg

            o_stem = f"{lpx}.self_attn.o_proj"
            l5_o, o_diff = _quantize_or_reuse_l5_linear(
                self_attn.o_proj,
                o_stem,
                defaults=defaults,
                proj_overrides=norm_overrides,
                encoder_mode=encoder_mode,
                backend=backend,
                alpha_grid=alpha_grid,
                **wcvp_no_esg_kw,
            )
            layer_tensors.update(
                extract_l5_linear_tensors(l5_o, o_stem, include_rht_sign_bits=include_rht_sign_bits)
            )
            if o_diff:
                recorded_specs[o_stem] = o_diff
            if in_place and self_attn.o_proj is not l5_o:
                old_op = self_attn.o_proj
                self_attn.o_proj = l5_o
                del old_op
            del l5_o
            saw_dense = True
        elif self_attn is not None and not hasattr(mlp, "switch_mlp"):
            for proj_attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                sub = getattr(self_attn, proj_attr, None)
                if isinstance(_unwrap_linear(sub), (nn.Linear, nn.QuantizedLinear, *_L5_LINEAR_TYPES)):
                    stem = f"{lpx}.self_attn.{proj_attr}"
                    l5_m, diff = _quantize_or_reuse_l5_linear(
                        sub,
                        stem,
                        defaults=defaults,
                        proj_overrides=norm_overrides,
                        encoder_mode=encoder_mode,
                        backend=backend,
                        alpha_grid=alpha_grid,
                        **wcvp_no_esg_kw,
                    )
                    layer_tensors.update(
                        extract_l5_linear_tensors(
                            l5_m, stem, include_rht_sign_bits=include_rht_sign_bits
                        )
                    )
                    if diff:
                        recorded_specs[stem] = diff
                    if in_place and sub is not l5_m:
                        setattr(self_attn, proj_attr, l5_m)
                    del l5_m
                    saw_dense = True

        # 4. Dense MLP (`SwiGLUMLP` with `gate_up` + `down_proj`, generic `gate/up/down_proj`, or optional `shared_expert`)
        dense_mlp_targets: list[tuple[Any, str]] = []
        if mlp is not None and not hasattr(mlp, "switch_mlp"):
            if hasattr(mlp, "gate_up") and hasattr(mlp, "down_proj"):
                dense_mlp_targets.append((mlp, f"{lpx}.mlp"))
            elif hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj"):
                dense_mlp_targets.append((mlp, f"{lpx}.mlp"))
        if include_shared_expert and mlp is not None and hasattr(mlp, "shared_expert"):
            sh = getattr(mlp, "shared_expert", None)
            if sh is not None and (hasattr(sh, "gate_up") or hasattr(sh, "gate_proj")):
                dense_mlp_targets.append((sh, f"{lpx}.mlp.shared_expert"))

        for mlp_mod, mpx in dense_mlp_targets:
            d_stem = f"{mpx}.down_proj"
            h_dn_dense = _lookup_h_diag(h_diag_map, d_stem)
            esg_eff_h_map = h_diag_map
            esg_g_mod: nn.Module | None = None
            esg_u_mod: nn.Module | None = None
            esg_d_mod: nn.Module | None = None
            if use_esg and h_dn_dense is not None:
                if hasattr(mlp_mod, "gate_up"):
                    _ngu = _unpack_group_to_named_modules(mlp_mod.gate_up)
                    _g_src, _u_src = _ngu["gate"], _ngu["up"]
                else:
                    _g_src, _u_src = mlp_mod.gate_proj, mlp_mod.up_proj
                if not any(
                    isinstance(_unwrap_linear(sub_x), _L5_LINEAR_TYPES)
                    for sub_x in (_g_src, _u_src, mlp_mod.down_proj)
                ):
                    from .weighted_cvp import apply_swiglu_esg_permutation

                    _wg, _bg = _extract_dense_weight_and_bias(_unwrap_linear(_g_src))
                    _wu, _bu = _extract_dense_weight_and_bias(_unwrap_linear(_u_src))
                    _wd, _bd = _extract_dense_weight_and_bias(_unwrap_linear(mlp_mod.down_proj))
                    _wg_p, _wu_p, _wd_p, _hd_p, _perm_m, _ = apply_swiglu_esg_permutation(
                        _wg, _wu, _wd, h_dn_dense, block_dim=32, return_perm=True
                    )
                    _pi_m = mx.array(_perm_m.astype(np.int32))
                    esg_g_mod = nn.Linear(int(_wg_p.shape[1]), int(_wg_p.shape[0]), bias=_bg is not None)
                    esg_g_mod.weight = mx.array(_wg_p)
                    if _bg is not None:
                        esg_g_mod.bias = mx.take(_bg, _pi_m, axis=0)
                    esg_u_mod = nn.Linear(int(_wu_p.shape[1]), int(_wu_p.shape[0]), bias=_bu is not None)
                    esg_u_mod.weight = mx.array(_wu_p)
                    if _bu is not None:
                        esg_u_mod.bias = mx.take(_bu, _pi_m, axis=0)
                    esg_d_mod = nn.Linear(int(_wd_p.shape[1]), int(_wd_p.shape[0]), bias=_bd is not None)
                    esg_d_mod.weight = mx.array(_wd_p)
                    if _bd is not None:
                        esg_d_mod.bias = _bd
                    esg_eff_h_map = dict(h_diag_map or {})
                    esg_eff_h_map[d_stem] = _hd_p

            mlp_wcvp_kw = {
                "h_diag_map": esg_eff_h_map,
                "adaptive_fwht_gate": adaptive_fwht_gate,
                "use_esg": False,
                "damp_ratio": damp_ratio,
            }
            if hasattr(mlp_mod, "gate_up"):
                named_gu = _unpack_group_to_named_modules(mlp_mod.gate_up)
                g_stem = f"{mpx}.gate_proj"
                u_stem = f"{mpx}.up_proj"
                l5_g, g_diff = _quantize_or_reuse_l5_linear(
                    esg_g_mod if esg_g_mod is not None else named_gu["gate"],
                    g_stem,
                    defaults=defaults,
                    proj_overrides=norm_overrides,
                    encoder_mode=encoder_mode,
                    backend=backend,
                    alpha_grid=alpha_grid,
                    **mlp_wcvp_kw,
                )
                l5_u, u_diff = _quantize_or_reuse_l5_linear(
                    esg_u_mod if esg_u_mod is not None else named_gu["up"],
                    u_stem,
                    defaults=defaults,
                    proj_overrides=norm_overrides,
                    encoder_mode=encoder_mode,
                    backend=backend,
                    alpha_grid=alpha_grid,
                    **mlp_wcvp_kw,
                )
                layer_tensors.update(
                    extract_l5_linear_tensors(l5_g, g_stem, include_rht_sign_bits=include_rht_sign_bits)
                )
                layer_tensors.update(
                    extract_l5_linear_tensors(l5_u, u_stem, include_rht_sign_bits=include_rht_sign_bits)
                )
                if g_diff:
                    recorded_specs[g_stem] = g_diff
                if u_diff:
                    recorded_specs[u_stem] = u_diff
                if in_place:
                    old_gu = mlp_mod.gate_up
                    mlp_mod.gate_up = build_l5_bucketed_linear_group(
                        [("gate", l5_g), ("up", l5_u)], enable_fusion=enable_fusion
                    )
                    del old_gu
                del l5_g, l5_u, named_gu
            else:
                for proj_attr in ("gate_proj", "up_proj"):
                    sub = (
                        esg_g_mod
                        if (proj_attr == "gate_proj" and esg_g_mod is not None)
                        else (
                            esg_u_mod
                            if (proj_attr == "up_proj" and esg_u_mod is not None)
                            else getattr(mlp_mod, proj_attr)
                        )
                    )
                    stem = f"{mpx}.{proj_attr}"
                    l5_m, diff = _quantize_or_reuse_l5_linear(
                        sub,
                        stem,
                        defaults=defaults,
                        proj_overrides=norm_overrides,
                        encoder_mode=encoder_mode,
                        backend=backend,
                        alpha_grid=alpha_grid,
                        **mlp_wcvp_kw,
                    )
                    layer_tensors.update(
                        extract_l5_linear_tensors(
                            l5_m, stem, include_rht_sign_bits=include_rht_sign_bits
                        )
                    )
                    if diff:
                        recorded_specs[stem] = diff
                    if in_place and getattr(mlp_mod, proj_attr) is not l5_m:
                        setattr(mlp_mod, proj_attr, l5_m)
                    del l5_m

            l5_d, d_diff = _quantize_or_reuse_l5_linear(
                esg_d_mod if esg_d_mod is not None else mlp_mod.down_proj,
                d_stem,
                defaults=defaults,
                proj_overrides=norm_overrides,
                encoder_mode=encoder_mode,
                backend=backend,
                alpha_grid=alpha_grid,
                **mlp_wcvp_kw,
            )
            layer_tensors.update(
                extract_l5_linear_tensors(l5_d, d_stem, include_rht_sign_bits=include_rht_sign_bits)
            )
            if d_diff:
                recorded_specs[d_stem] = d_diff
            if in_place and mlp_mod.down_proj is not l5_d:
                old_dn = mlp_mod.down_proj
                mlp_mod.down_proj = l5_d
                del old_dn
            del l5_d
            saw_dense = True

        if not layer_tensors:
            raise ValueError(f"No supported L5 projections found in model layer {li}")

        rel_name = save_l5_layer_safetensors(l5_root, li, layer_tensors)
        layer_files[li] = rel_name
        del layer_tensors
        mx.clear_cache()

    if saw_dense and saw_moe:
        kind = "mixed"
    elif saw_moe:
        kind = "moe"
    else:
        kind = "dense"

    write_l5_manifest(
        l5_root,
        kind=kind,
        layer_files=layer_files,
        box_bits=v_bits,
        symmetric=bool(symmetric),
        use_subgain=bool(use_subgain),
        input_transform=v_tf,
        rht_block_size=v_rbs,
        rht_seed=v_seed,
        projection_specs=recorded_specs or None,
        dual_grid=v_dg,
        codec=v_codec,
        extra_metadata=extra_metadata,
    )
    return discover_l5_layer_files(l5_root, layers=target_layers)


def _install_dense_layer_from_tensors(
    layer: Any,
    layer_idx: int,
    tensors: Mapping[str, mx.array],
    manifest: L5LayerManifest,
    *,
    backend: str,
    tiled_min_tokens: int,
    enable_fusion: bool,
) -> int:
    """Install loaded L5 dense projections onto one decoder layer; returns count installed."""
    lpx = f"layers.{layer_idx}"
    installed_count = 0

    def _has(stem: str) -> bool:
        return f"{stem}.fused" in tensors

    # 1. FastQwen3 `GatedDeltaLayer`
    lin_attn = getattr(layer, "linear_attn", None)
    if lin_attn is not None and hasattr(lin_attn, "in_group"):
        in_map = (
            ("qkv", f"{lpx}.linear_attn.in_proj_qkv"),
            ("z", f"{lpx}.linear_attn.in_proj_z"),
            ("b", f"{lpx}.linear_attn.in_proj_b"),
            ("a", f"{lpx}.linear_attn.in_proj_a"),
        )
        if any(_has(stem) for _, stem in in_map):
            existing = _unpack_group_to_named_modules(lin_attn.in_group)
            rebuilt: list[tuple[str, nn.Module]] = []
            for nm, stem in in_map:
                if _has(stem):
                    fb_bias = getattr(existing.get(nm), "bias", None)
                    rebuilt.append(
                        (
                            nm,
                            load_l5_linear(
                                tensors,
                                stem,
                                manifest=manifest,
                                backend=backend,
                                tiled_min_tokens=tiled_min_tokens,
                                fallback_bias=fb_bias,
                            ),
                        )
                    )
                    installed_count += 1
                else:
                    rebuilt.append((nm, existing[nm]))
            lin_attn.in_group = build_l5_bucketed_linear_group(
                rebuilt, enable_fusion=enable_fusion
            )
            del existing, rebuilt
        out_stem = f"{lpx}.linear_attn.out_proj"
        if _has(out_stem):
            fb_bias = getattr(_unwrap_linear(lin_attn.out_proj), "bias", None)
            lin_attn.out_proj = load_l5_linear(
                tensors,
                out_stem,
                manifest=manifest,
                backend=backend,
                tiled_min_tokens=tiled_min_tokens,
                fallback_bias=fb_bias,
            )
            installed_count += 1

    # 2. FastQwen3 `FullAttentionLayer` or generic `self_attn`
    self_attn = getattr(layer, "self_attn", None)
    if self_attn is not None and hasattr(self_attn, "qkvg_group"):
        q_stem = f"{lpx}.self_attn.q_proj"
        k_stem = f"{lpx}.self_attn.k_proj"
        v_stem = f"{lpx}.self_attn.v_proj"
        if _has(q_stem) or _has(k_stem) or _has(v_stem):
            existing = _unpack_group_to_named_modules(self_attn.qkvg_group)
            if _has(q_stem):
                fb_q = getattr(existing.get("q"), "bias", None)
                fb_g = getattr(existing.get("gate"), "bias", None)
                fb_qg = (
                    interleave_l5_q_gate_to_q_proj(
                        fb_q, fb_g, int(self_attn.num_q_heads), int(self_attn.head_dim)
                    )
                    if (fb_q is not None and fb_g is not None)
                    else None
                )
                l5_q_full = load_l5_linear(
                    tensors,
                    q_stem,
                    manifest=manifest,
                    backend=backend,
                    tiled_min_tokens=tiled_min_tokens,
                    fallback_bias=fb_qg,
                )
                l5_q, l5_g = split_l5_q_proj_to_q_gate(
                    l5_q_full, int(self_attn.num_q_heads), int(self_attn.head_dim)
                )
                del l5_q_full
                installed_count += 1
            else:
                l5_q, l5_g = existing["q"], existing["gate"]

            if _has(k_stem):
                l5_k: nn.Module = load_l5_linear(
                    tensors,
                    k_stem,
                    manifest=manifest,
                    backend=backend,
                    tiled_min_tokens=tiled_min_tokens,
                    fallback_bias=getattr(existing.get("k"), "bias", None),
                )
                installed_count += 1
            else:
                l5_k = existing["k"]

            if _has(v_stem):
                l5_v: nn.Module = load_l5_linear(
                    tensors,
                    v_stem,
                    manifest=manifest,
                    backend=backend,
                    tiled_min_tokens=tiled_min_tokens,
                    fallback_bias=getattr(existing.get("v"), "bias", None),
                )
                installed_count += 1
            else:
                l5_v = existing["v"]

            self_attn.qkvg_group = build_l5_bucketed_linear_group(
                [("q", l5_q), ("k", l5_k), ("v", l5_v), ("gate", l5_g)],
                enable_fusion=enable_fusion,
            )
            del existing
        o_stem = f"{lpx}.self_attn.o_proj"
        if _has(o_stem):
            fb_bias = getattr(_unwrap_linear(self_attn.o_proj), "bias", None)
            self_attn.o_proj = load_l5_linear(
                tensors,
                o_stem,
                manifest=manifest,
                backend=backend,
                tiled_min_tokens=tiled_min_tokens,
                fallback_bias=fb_bias,
            )
            installed_count += 1
    elif self_attn is not None:
        for proj_attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            stem = f"{lpx}.self_attn.{proj_attr}"
            if _has(stem) and hasattr(self_attn, proj_attr):
                fb_bias = getattr(_unwrap_linear(getattr(self_attn, proj_attr)), "bias", None)
                setattr(
                    self_attn,
                    proj_attr,
                    load_l5_linear(
                        tensors,
                        stem,
                        manifest=manifest,
                        backend=backend,
                        tiled_min_tokens=tiled_min_tokens,
                        fallback_bias=fb_bias,
                    ),
                )
                installed_count += 1

    # 3. Dense MLP (`SwiGLUMLP`, generic MLP, and optional `shared_expert`)
    mlp = getattr(layer, "mlp", None)
    mlp_targets: list[tuple[Any, str]] = []
    if mlp is not None:
        mlp_targets.append((mlp, f"{lpx}.mlp"))
        sh = getattr(mlp, "shared_expert", None)
        if sh is not None:
            mlp_targets.append((sh, f"{lpx}.mlp.shared_expert"))

    for mlp_mod, mpx in mlp_targets:
        if hasattr(mlp_mod, "gate_up"):
            g_stem = f"{mpx}.gate_proj"
            u_stem = f"{mpx}.up_proj"
            if _has(g_stem) or _has(u_stem):
                existing = _unpack_group_to_named_modules(mlp_mod.gate_up)
                l5_g_m: nn.Module = (
                    load_l5_linear(
                        tensors,
                        g_stem,
                        manifest=manifest,
                        backend=backend,
                        tiled_min_tokens=tiled_min_tokens,
                        fallback_bias=getattr(existing.get("gate"), "bias", None),
                    )
                    if _has(g_stem)
                    else existing["gate"]
                )
                if _has(g_stem):
                    installed_count += 1
                l5_u_m: nn.Module = (
                    load_l5_linear(
                        tensors,
                        u_stem,
                        manifest=manifest,
                        backend=backend,
                        tiled_min_tokens=tiled_min_tokens,
                        fallback_bias=getattr(existing.get("up"), "bias", None),
                    )
                    if _has(u_stem)
                    else existing["up"]
                )
                if _has(u_stem):
                    installed_count += 1
                mlp_mod.gate_up = build_l5_bucketed_linear_group(
                    [("gate", l5_g_m), ("up", l5_u_m)], enable_fusion=enable_fusion
                )
                del existing
        else:
            for proj_attr in ("gate_proj", "up_proj"):
                stem = f"{mpx}.{proj_attr}"
                if _has(stem) and hasattr(mlp_mod, proj_attr):
                    fb_bias = getattr(_unwrap_linear(getattr(mlp_mod, proj_attr)), "bias", None)
                    setattr(
                        mlp_mod,
                        proj_attr,
                        load_l5_linear(
                            tensors,
                            stem,
                            manifest=manifest,
                            backend=backend,
                            tiled_min_tokens=tiled_min_tokens,
                            fallback_bias=fb_bias,
                        ),
                    )
                    installed_count += 1

        d_stem = f"{mpx}.down_proj"
        if _has(d_stem) and hasattr(mlp_mod, "down_proj"):
            fb_bias = getattr(_unwrap_linear(mlp_mod.down_proj), "bias", None)
            mlp_mod.down_proj = load_l5_linear(
                tensors,
                d_stem,
                manifest=manifest,
                backend=backend,
                tiled_min_tokens=tiled_min_tokens,
                fallback_bias=fb_bias,
            )
            installed_count += 1

    return installed_count


def install_l5_adapters_from_dir(
    model: Any,
    l5_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
    backend: str = "auto",
    grouped_min_tokens: int = DEFAULT_L5_GROUPED_MIN_TOKENS,
    fused_swiglu_min_rows: int = DEFAULT_L5_FUSED_SWIGLU_MIN_ROWS,
    tiled_min_tokens: int = DEFAULT_L5_DENSE_TILED_MIN_TOKENS,
    enable_fusion: bool | None = None,
    release_old: bool = True,
) -> list[int]:
    """Install ``L5Linear`` / ``FastL5SwitchGLUAdapter`` layers from ``l5_dir`` onto a loaded model."""
    _validate_l5_backend(backend)
    manifest = discover_l5_layer_files(l5_dir, layers=layers)

    model_layers = getattr(model, "layers", None)
    if model_layers is None:
        inner_m = getattr(model, "model", None)
        model_layers = getattr(inner_m, "layers", None)
    if not isinstance(model_layers, Sequence) or not model_layers:
        raise ValueError("Model must expose a non-empty 'layers' sequence")

    num_layers = len(model_layers)
    bad_layers = [li for li in manifest.layer_files if not (0 <= li < num_layers)]
    if bad_layers:
        raise ValueError(
            f"L5 manifest contains layer indices out of range [0, {num_layers}): {bad_layers}"
        )

    eff_fusion = (
        bool(getattr(model, "enable_fusion", True))
        if enable_fusion is None
        else bool(enable_fusion)
    )
    installed: list[int] = []

    for li, rel_file in manifest.layer_files.items():
        tensors = load_l5_layer_tensors(manifest.root, li, rel_file)
        layer = model_layers[li]
        layer_installed = 0

        if isinstance(layer, dict) and not isinstance(layer, nn.Module):
            lpx = f"layers.{li}"
            dict_map = (
                ("qkv_proj", f"{lpx}.self_attn.qkv_proj"),
                ("q_proj", f"{lpx}.self_attn.q_proj"),
                ("o_proj", f"{lpx}.self_attn.o_proj"),
                ("gate_up_proj", f"{lpx}.mlp.gate_up_proj"),
                ("down_proj", f"{lpx}.mlp.down_proj"),
            )
            for key_name, stem in dict_map:
                if f"{stem}.fused" in tensors and layer.get(key_name) is not None:
                    old_q_split = layer.get("q_proj_split") if key_name == "qkv_proj" else None
                    old_kv_only = layer.get("kv_proj_only") if key_name == "qkv_proj" else None
                    fb_bias = getattr(_unwrap_linear(layer[key_name]), "bias", None)
                    l5_mod = load_l5_linear(
                        tensors,
                        stem,
                        manifest=manifest,
                        backend=backend,
                        tiled_min_tokens=tiled_min_tokens,
                        fallback_bias=fb_bias,
                    )
                    layer[key_name] = l5_mod
                    layer.pop(f"_mpp_i8_{key_name}", None)
                    if key_name == "qkv_proj":
                        _refresh_gemma4_dict_qkv_splits(
                            layer,
                            l5_mod,
                            old_q_split=old_q_split,
                            old_kv_only=old_kv_only,
                        )
                    if key_name in ("gate_up_proj", "down_proj"):
                        for mk in ("w_gu", "w_g", "w_u", "w_dn"):
                            layer.pop(mk, None)
                    layer_installed += 1
            gu_key = f"{lpx}.mlp.switch_mlp.gate_up_proj.fused"
            if gu_key in tensors and layer.get("moe_experts") is not None:
                layer["moe_experts"] = _build_l5_switch_glu_from_tensors(
                    tensors,
                    li,
                    manifest=manifest,
                    grouped_min_tokens=grouped_min_tokens,
                    fused_swiglu_min_rows=fused_swiglu_min_rows,
                    backend=backend,
                    act="geglu",
                )
                layer_installed += 1
            if layer_installed == 0:
                raise ValueError(
                    f"No matching target modules found on dict layer {li} for L5 tensors: "
                    f"{sorted(tensors)}"
                )
            installed.append(li)
            del tensors
            if release_old:
                mx.clear_cache()
            continue

        # MoE switch_mlp replacement (e.g. Qwen4)
        gu_key = f"layers.{li}.mlp.switch_mlp.gate_up_proj.fused"
        mlp = getattr(layer, "mlp", None)
        if gu_key in tensors and mlp is not None and hasattr(mlp, "switch_mlp"):
            adapter = _build_l5_switch_glu_from_tensors(
                tensors,
                li,
                manifest=manifest,
                grouped_min_tokens=grouped_min_tokens,
                fused_swiglu_min_rows=fused_swiglu_min_rows,
                backend=backend,
            )
            old_sw = mlp.switch_mlp
            mlp.switch_mlp = adapter
            layer_installed += 1
            if release_old:
                del old_sw

        # Dense projections (FastQwen3 or generic nn.Module decoder layers)
        layer_installed += _install_dense_layer_from_tensors(
            layer,
            li,
            tensors,
            manifest,
            backend=backend,
            tiled_min_tokens=tiled_min_tokens,
            enable_fusion=eff_fusion,
        )

        if layer_installed == 0:
            raise ValueError(
                f"No matching target modules found on layer {li} for L5 tensors: "
                f"{sorted(tensors)}"
            )
        installed.append(li)
        del tensors
        if release_old:
            mx.clear_cache()

    return installed


__all__ = [
    "DEFAULT_L5_CODEC",
    "L5LayerManifest",
    "L5_MANIFEST_FILENAME",
    "L5_MANIFEST_FORMAT_VERSION",
    "L5_MANIFEST_FORMAT_VERSION_V2",
    "VALID_L5_CODECS",
    "VALID_L5_MANIFEST_FORMAT_VERSIONS",
    "VALID_L5_MANIFEST_KINDS",
    "build_l5_bucketed_linear_group",
    "collect_h_diag_map",
    "concat_compatible_l5_linears",
    "discover_l5_layer_files",
    "discover_l5_layer_projections",
    "extract_l5_linear_tensors",
    "extract_l5_switch_glu_tensors",
    "inspect_l5_safetensor_header_keys",
    "install_l5_adapters_from_dir",
    "interleave_l5_q_gate_to_q_proj",
    "l5_linear_spec_key",
    "load_l5_layer_tensors",
    "load_l5_linear",
    "load_l5_switch_glu_adapter",
    "save_l5_layer_safetensors",
    "save_l5_model_dir",
    "split_l5_q_proj_to_q_gate",
    "write_l5_manifest",
]
