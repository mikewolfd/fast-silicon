"""Zero-Spike Safetensors Persistence, Manifest Discovery & Adapters for XOR-Trellis (`xort_g128`).

Production persistence and `nn.Module` inference adapters for `2.250 bpw` XOR-Trellis
weights (`fs-9srx` / `fast_shared.xor_trellis_metal`):

  1. `XortLinear` (`nn.Module`) — drop-in dense linear projection calling `qmm_xor_trellis`.
  2. `XortExpertProjection` & `FastXortSwitchGLUAdapter` (`nn.Module`) — drop-in MoE
     `_SwitchGLU` replacement calling `gather_qmm_xor_trellis` with the OOM-safe
     `e_dim == 1 or avg_tok_per_exp >= 8.0` prefill/QMV guard.
  3. Atomic layer-by-layer safetensors persistence (`XortLayerManifest`, `discover_xort_layer_files`,
     `save_xort_layer_safetensors`, `save_xort_model_dir`, `load_xort_layer_tensors`,
     `load_xort_linear`, `load_xort_switch_glu_adapter`, `install_xort_adapters_from_dir`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any
import uuid

import mlx.core as mx
import mlx.nn as nn

from .xor_trellis_metal import (
    DEFAULT_XORT_L,
    DEFAULT_XORT_PREFILL_DEQUANT_MIN_M,
    gather_qmm_xor_trellis,
    qmm_xor_trellis,
    quantize_xor_trellis_weights,
)

XORT_MANIFEST_FILENAME: str = "xort_manifest.json"
XORT_MANIFEST_FORMAT_VERSION: int = 1
VALID_XORT_MANIFEST_KINDS: tuple[str, ...] = ("dense", "moe", "mixed")


def _extract_weight_and_bias(mod: Any) -> tuple[mx.array, mx.array | None]:
    bias = getattr(mod, "bias", None)
    if hasattr(mod, "scales") and hasattr(mod, "weight"):
        w = mx.dequantize(
            mod.weight,
            mod.scales,
            getattr(mod, "biases", None),
            group_size=int(getattr(mod, "group_size", 64)),
            bits=int(getattr(mod, "bits", 4)),
            mode=str(getattr(mod, "mode", "affine")),
        )
        return w, bias
    if hasattr(mod, "weight"):
        return mod.weight, bias
    raise ValueError(f"Unsupported linear/projection module for XOR-Trellis packing: {type(mod)!r}")


def _validate_rel_filename(rel: Any) -> str:
    if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel:
        raise ValueError(f"Invalid XOR-Trellis safetensors filename: {rel!r}")
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or p.suffix != ".safetensors" or p.name in ("", ".safetensors"):
        raise ValueError(f"Invalid XOR-Trellis safetensors filename: {rel!r}")
    return rel


def _ensure_within_root(root: Path, rel: str) -> Path:
    validated = _validate_rel_filename(rel)
    root_abs = os.path.abspath(str(root))
    target_abs = os.path.abspath(os.path.join(root_abs, validated))
    if os.path.commonpath([root_abs, target_abs]) != root_abs or target_abs == root_abs:
        raise ValueError(f"XOR-Trellis safetensors path escapes manifest root: {rel!r}")
    return Path(target_abs)


class XortLinear(nn.Module):
    """Drop-in dense linear projection backed by ``2.250 bpw`` ``xort_g128`` weights."""

    def __init__(
        self,
        packed: mx.array,
        meta: mx.array,
        *,
        k_dim: int,
        L: int = DEFAULT_XORT_L,
        bias: mx.array | None = None,
        lut_mode: str = "auto",
        prefill_dequant_min_m: int = DEFAULT_XORT_PREFILL_DEQUANT_MIN_M,
    ) -> None:
        super().__init__()
        self.packed = packed
        self.meta = meta
        self.k_dim = int(k_dim)
        self.L = int(L)
        self.bias = bias
        self.lut_mode = str(lut_mode)
        self.prefill_dequant_min_m = int(prefill_dequant_min_m)

    @property
    def in_features(self) -> int:
        return self.k_dim

    @property
    def out_features(self) -> int:
        return int(self.packed.shape[-2])

    def __call__(self, x: mx.array) -> mx.array:
        y = qmm_xor_trellis(
            x,
            self.packed,
            self.meta,
            K=self.k_dim,
            L=self.L,
            lut_mode=self.lut_mode,
            prefill_dequant_min_m=self.prefill_dequant_min_m,
        )
        if self.bias is not None:
            y = y + self.bias.astype(y.dtype)
        return y

    @classmethod
    def from_linear(
        cls,
        linear: nn.Module,
        *,
        h_diag: Any | None = None,
        L: int = DEFAULT_XORT_L,
        n_alpha: int = 2,
        alpha_grid: tuple[float, ...] | None = None,
        lut_mode: str = "auto",
        prefill_dequant_min_m: int = DEFAULT_XORT_PREFILL_DEQUANT_MIN_M,
    ) -> XortLinear:
        w, bias = _extract_weight_and_bias(linear)
        k_dim = int(w.shape[-1])
        packed, meta = quantize_xor_trellis_weights(
            w, h_diag=h_diag, L=L, n_alpha=n_alpha, alpha_grid=alpha_grid, return_stats=False
        )
        p_mx = packed if isinstance(packed, mx.array) else mx.array(packed, dtype=mx.uint32)
        m_mx = meta if isinstance(meta, mx.array) else mx.array(meta, dtype=mx.uint32)
        return cls(
            p_mx,
            m_mx,
            k_dim=k_dim,
            L=L,
            bias=bias,
            lut_mode=lut_mode,
            prefill_dequant_min_m=prefill_dequant_min_m,
        )


class XortExpertProjection(nn.Module):
    """MoE 3D ``(E, N, K)`` expert projection backed by ``xort_g128`` weights."""

    def __init__(
        self,
        packed: mx.array,
        meta: mx.array,
        *,
        k_dim: int,
        L: int = DEFAULT_XORT_L,
        lut_mode: str = "auto",
        prefill_dequant_min_m: int = DEFAULT_XORT_PREFILL_DEQUANT_MIN_M,
    ) -> None:
        super().__init__()
        self.packed = packed
        self.meta = meta
        self.k_dim = int(k_dim)
        self.L = int(L)
        self.lut_mode = str(lut_mode)
        self.prefill_dequant_min_m = int(prefill_dequant_min_m)

    @property
    def num_experts(self) -> int:
        return int(self.packed.shape[0])

    @property
    def out_features(self) -> int:
        return int(self.packed.shape[1])

    def __call__(
        self,
        x: mx.array,
        rhs_indices: mx.array,
        *,
        lhs_indices: mx.array | None = None,
        sorted_indices: bool = False,
    ) -> mx.array:
        return gather_qmm_xor_trellis(
            x,
            self.packed,
            self.meta,
            rhs_indices,
            K=self.k_dim,
            L=self.L,
            lhs_indices=lhs_indices,
            sorted_indices=sorted_indices,
            lut_mode=self.lut_mode,
            prefill_dequant_min_m=self.prefill_dequant_min_m,
        )

    @classmethod
    def from_weight(
        cls,
        weight: mx.array,
        *,
        h_diag: Any | None = None,
        L: int = DEFAULT_XORT_L,
        n_alpha: int = 2,
        alpha_grid: tuple[float, ...] | None = None,
        lut_mode: str = "auto",
        prefill_dequant_min_m: int = DEFAULT_XORT_PREFILL_DEQUANT_MIN_M,
    ) -> XortExpertProjection:
        k_dim = int(weight.shape[-1])
        packed, meta = quantize_xor_trellis_weights(
            weight, h_diag=h_diag, L=L, n_alpha=n_alpha, alpha_grid=alpha_grid, return_stats=False
        )
        p_mx = packed if isinstance(packed, mx.array) else mx.array(packed, dtype=mx.uint32)
        m_mx = meta if isinstance(meta, mx.array) else mx.array(meta, dtype=mx.uint32)
        return cls(
            p_mx,
            m_mx,
            k_dim=k_dim,
            L=L,
            lut_mode=lut_mode,
            prefill_dequant_min_m=prefill_dequant_min_m,
        )


class FastXortSwitchGLUAdapter(nn.Module):
    """Drop-in ``_SwitchGLU`` replacement using ``XortExpertProjection`` (``fs-9srx``)."""

    def __init__(
        self,
        gate_up_proj: XortExpertProjection,
        down_proj: XortExpertProjection,
    ) -> None:
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj

    def __call__(self, x: mx.array, indices: mx.array, scores: mx.array | None = None) -> mx.array:
        orig_shape = x.shape[:-1]
        k_in = int(x.shape[-1])
        x_2d = x.reshape(-1, k_in)
        idx_2d = indices.reshape(-1, int(indices.shape[-1]))
        m_tokens, top_k = int(idx_2d.shape[0]), int(idx_2d.shape[1])

        lhs_flat = mx.repeat(mx.arange(m_tokens, dtype=mx.uint32), top_k)
        rhs_flat = idx_2d.reshape(-1).astype(mx.uint32)
        gu = self.gate_up_proj(x_2d, rhs_flat, lhs_indices=lhs_flat, sorted_indices=False)
        mid = int(gu.shape[-1]) // 2
        act = nn.silu(gu[:, :mid]) * gu[:, mid:]
        out_flat = self.down_proj(act, rhs_flat, lhs_indices=None, sorted_indices=False)
        out_3d = out_flat.reshape(m_tokens, top_k, -1)
        if scores is not None:
            sc_3d = scores.reshape(m_tokens, top_k, 1).astype(out_3d.dtype)
            out_2d = mx.sum(out_3d * sc_3d, axis=1)
        else:
            out_2d = out_3d
        if scores is not None:
            return out_2d.reshape(*orig_shape, int(out_2d.shape[-1]))
        return out_3d.reshape(*orig_shape, top_k, int(out_3d.shape[-1]))


@dataclass(frozen=True)
class XortLayerManifest:
    """Validated metadata and per-layer safetensors map discovered in an ``xort_dir``."""

    root: Path
    format_version: int = XORT_MANIFEST_FORMAT_VERSION
    kind: str = "dense"
    L: int = DEFAULT_XORT_L
    layer_files: dict[int, str] = field(default_factory=dict)
    k_dims: dict[str, int] = field(default_factory=dict)
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def discover_xort_layer_files(
    xort_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
) -> XortLayerManifest:
    """Discover and validate ``xort_manifest.json`` and per-layer safetensors files."""
    root = Path(xort_dir).expanduser().resolve()
    mp = root / XORT_MANIFEST_FILENAME
    if not mp.is_file():
        raise FileNotFoundError(f"Missing {XORT_MANIFEST_FILENAME} in {root}")
    raw = json.loads(mp.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid {XORT_MANIFEST_FILENAME} in {root}: expected JSON object")
    kind = str(raw.get("kind", "dense"))
    if kind not in VALID_XORT_MANIFEST_KINDS:
        raise ValueError(f"Unsupported xort manifest kind={kind!r}")
    depth = int(raw.get("L", DEFAULT_XORT_L))
    raw_files = raw.get("layer_files")
    if not isinstance(raw_files, dict) or not raw_files:
        raise ValueError(f"Missing or empty 'layer_files' map in {mp}")
    parsed_files: dict[int, str] = {}
    for k, v in raw_files.items():
        li = int(k)
        rel = _validate_rel_filename(str(v))
        fp = _ensure_within_root(root, rel)
        if not fp.is_file():
            raise FileNotFoundError(f"Missing XOR-Trellis layer {li} safetensors file: {fp}")
        parsed_files[li] = rel
    if layers is not None:
        want = {int(i) for i in layers}
        parsed_files = {li: rel for li, rel in parsed_files.items() if li in want}
    k_dims = {str(k): int(v) for k, v in (raw.get("k_dims") or {}).items()}
    return XortLayerManifest(
        root=root,
        format_version=int(raw.get("format_version", XORT_MANIFEST_FORMAT_VERSION)),
        kind=kind,
        L=depth,
        layer_files=dict(sorted(parsed_files.items())),
        k_dims=k_dims,
        extra_metadata=dict(raw.get("extra_metadata") or {}),
    )


def save_xort_layer_safetensors(
    xort_dir: str | Path,
    layer_idx: int,
    tensors: Mapping[str, mx.array],
    *,
    filename: str | None = None,
) -> str:
    root = Path(xort_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    rel = _validate_rel_filename(filename or f"layer_{int(layer_idx):02d}.safetensors")
    target = _ensure_within_root(root, rel)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp.safetensors")
    try:
        mx.save_safetensors(str(tmp), dict(tensors))
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return rel


def load_xort_layer_tensors(
    xort_dir: str | Path,
    layer_idx: int,
    rel_file: str,
) -> dict[str, mx.array]:
    del layer_idx
    fp = _ensure_within_root(Path(xort_dir).expanduser().resolve(), rel_file)
    loaded = mx.load(str(fp))
    out = dict(loaded)
    if out:
        mx.eval(*out.values())  # guard: allow-eval
    return out


def load_xort_linear(
    tensors: Mapping[str, mx.array],
    key_prefix: str,
    *,
    manifest: XortLayerManifest,
    lut_mode: str = "auto",
    fallback_bias: mx.array | None = None,
) -> XortLinear:
    p_key = f"{key_prefix}.packed"
    m_key = f"{key_prefix}.meta"
    if p_key not in tensors or m_key not in tensors:
        raise ValueError(f"Missing XOR-Trellis tensors for {key_prefix!r}")
    packed = tensors[p_key]
    meta = tensors[m_key]
    k_dim = manifest.k_dims.get(key_prefix, int(meta.shape[-1]) * 128)
    bias = tensors.get(f"{key_prefix}.bias", fallback_bias)
    return XortLinear(packed, meta, k_dim=k_dim, L=manifest.L, bias=bias, lut_mode=lut_mode)


def load_xort_switch_glu_adapter(
    xort_dir: str | Path,
    layer_idx: int,
    rel_file: str,
    *,
    manifest: XortLayerManifest,
    lut_mode: str = "auto",
) -> FastXortSwitchGLUAdapter:
    tensors = load_xort_layer_tensors(xort_dir, layer_idx, rel_file)
    pfx = f"layers.{int(layer_idx)}.mlp.switch_mlp"
    gu_stem = f"{pfx}.gate_up_proj"
    dn_stem = f"{pfx}.down_proj"
    gu_k = manifest.k_dims.get(gu_stem, int(tensors[f"{gu_stem}.meta"].shape[-1]) * 128)
    dn_k = manifest.k_dims.get(dn_stem, int(tensors[f"{dn_stem}.meta"].shape[-1]) * 128)
    gu = XortExpertProjection(
        tensors[f"{gu_stem}.packed"], tensors[f"{gu_stem}.meta"], k_dim=gu_k, L=manifest.L, lut_mode=lut_mode
    )
    dn = XortExpertProjection(
        tensors[f"{dn_stem}.packed"], tensors[f"{dn_stem}.meta"], k_dim=dn_k, L=manifest.L, lut_mode=lut_mode
    )
    return FastXortSwitchGLUAdapter(gu, dn)


def save_xort_model_dir(
    model: Any,
    xort_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
    L: int = DEFAULT_XORT_L,
    n_alpha: int = 2,
    alpha_grid: tuple[float, ...] | None = None,
    h_diag_map: Mapping[str, Any] | None = None,
    in_place: bool = False,
    extra_metadata: Mapping[str, Any] | None = None,
) -> XortLayerManifest:
    """Quantize dense and/or MoE decoder layers to ``xort_dir`` with flat peak RAM."""
    root = Path(xort_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    model_layers = getattr(model, "layers", None)
    if model_layers is None:
        model_layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(model_layers, Sequence) or not model_layers:
        raise ValueError("Model must expose a non-empty 'layers' sequence")

    num_layers = len(model_layers)
    target_layers = list(range(num_layers)) if layers is None else sorted({int(i) for i in layers})
    layer_files: dict[int, str] = {}
    k_dims: dict[str, int] = {}
    saw_dense = False
    saw_moe = False

    def _h_for(stem: str) -> Any | None:
        if not h_diag_map:
            return None
        return h_diag_map.get(stem) or h_diag_map.get(f"model.{stem}")

    for li in target_layers:
        layer = model_layers[li]
        lpx = f"layers.{li}"
        tensors: dict[str, mx.array] = {}

        if isinstance(layer, dict) and not isinstance(layer, nn.Module):
            for key_name, stem in (
                ("qkv_proj", f"{lpx}.self_attn.qkv_proj"),
                ("q_proj", f"{lpx}.self_attn.q_proj"),
                ("o_proj", f"{lpx}.self_attn.o_proj"),
                ("gate_up_proj", f"{lpx}.mlp.gate_up_proj"),
                ("down_proj", f"{lpx}.mlp.down_proj"),
            ):
                sub = layer.get(key_name)
                if sub is not None and isinstance(sub, (nn.Linear, nn.QuantizedLinear, XortLinear)):
                    xl = sub if isinstance(sub, XortLinear) else XortLinear.from_linear(
                        sub, h_diag=_h_for(stem), L=L, n_alpha=n_alpha, alpha_grid=alpha_grid
                    )
                    tensors[f"{stem}.packed"] = xl.packed
                    tensors[f"{stem}.meta"] = xl.meta
                    if xl.bias is not None:
                        tensors[f"{stem}.bias"] = xl.bias
                    k_dims[stem] = xl.k_dim
                    if in_place and isinstance(layer, dict):
                        layer[key_name] = xl
                    saw_dense = True
        else:
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and getattr(mlp, "switch_mlp", None) is not None:
                sw = mlp.switch_mlp
                gu_stem = f"{lpx}.mlp.switch_mlp.gate_up_proj"
                dn_stem = f"{lpx}.mlp.switch_mlp.down_proj"
                if isinstance(sw, FastXortSwitchGLUAdapter):
                    gu_ep, dn_ep = sw.gate_up_proj, sw.down_proj
                else:
                    if hasattr(sw, "gate_up_proj"):
                        w_gu, _ = _extract_weight_and_bias(sw.gate_up_proj)
                    else:
                        w_g, _ = _extract_weight_and_bias(sw.gate_proj)
                        w_u, _ = _extract_weight_and_bias(sw.up_proj)
                        w_gu = mx.concatenate([w_g, w_u], axis=1)
                    w_dn, _ = _extract_weight_and_bias(sw.down_proj)
                    gu_ep = XortExpertProjection.from_weight(
                        w_gu, h_diag=_h_for(gu_stem), L=L, n_alpha=n_alpha, alpha_grid=alpha_grid
                    )
                    dn_ep = XortExpertProjection.from_weight(
                        w_dn, h_diag=_h_for(dn_stem), L=L, n_alpha=n_alpha, alpha_grid=alpha_grid
                    )
                    del w_gu, w_dn
                tensors[f"{gu_stem}.packed"] = gu_ep.packed
                tensors[f"{gu_stem}.meta"] = gu_ep.meta
                tensors[f"{dn_stem}.packed"] = dn_ep.packed
                tensors[f"{dn_stem}.meta"] = dn_ep.meta
                k_dims[gu_stem] = gu_ep.k_dim
                k_dims[dn_stem] = dn_ep.k_dim
                if in_place:
                    mlp.switch_mlp = FastXortSwitchGLUAdapter(gu_ep, dn_ep)
                saw_moe = True

            self_attn = getattr(layer, "self_attn", None)
            if self_attn is not None:
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    sub = getattr(self_attn, attr, None)
                    if isinstance(sub, (nn.Linear, nn.QuantizedLinear, XortLinear)):
                        stem = f"{lpx}.self_attn.{attr}"
                        xl = sub if isinstance(sub, XortLinear) else XortLinear.from_linear(
                            sub, h_diag=_h_for(stem), L=L, n_alpha=n_alpha, alpha_grid=alpha_grid
                        )
                        tensors[f"{stem}.packed"] = xl.packed
                        tensors[f"{stem}.meta"] = xl.meta
                        if xl.bias is not None:
                            tensors[f"{stem}.bias"] = xl.bias
                        k_dims[stem] = xl.k_dim
                        if in_place:
                            setattr(self_attn, attr, xl)
                        saw_dense = True

            if mlp is not None and getattr(mlp, "switch_mlp", None) is None:
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    sub = getattr(mlp, attr, None)
                    if isinstance(sub, (nn.Linear, nn.QuantizedLinear, XortLinear)):
                        stem = f"{lpx}.mlp.{attr}"
                        xl = sub if isinstance(sub, XortLinear) else XortLinear.from_linear(
                            sub, h_diag=_h_for(stem), L=L, n_alpha=n_alpha, alpha_grid=alpha_grid
                        )
                        tensors[f"{stem}.packed"] = xl.packed
                        tensors[f"{stem}.meta"] = xl.meta
                        if xl.bias is not None:
                            tensors[f"{stem}.bias"] = xl.bias
                        k_dims[stem] = xl.k_dim
                        if in_place:
                            setattr(mlp, attr, xl)
                        saw_dense = True

        if not tensors:
            raise ValueError(f"No supported XOR-Trellis projections found in model layer {li}")
        layer_files[li] = save_xort_layer_safetensors(root, li, tensors)
        del tensors
        mx.clear_cache()

    kind = "mixed" if (saw_dense and saw_moe) else ("moe" if saw_moe else "dense")
    manifest_payload = {
        "format_version": XORT_MANIFEST_FORMAT_VERSION,
        "kind": kind,
        "L": int(L),
        "layer_files": {str(k): v for k, v in sorted(layer_files.items())},
        "k_dims": k_dims,
        "extra_metadata": dict(extra_metadata or {}),
    }
    (root / XORT_MANIFEST_FILENAME).write_text(
        json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
    )
    return discover_xort_layer_files(root, layers=target_layers)


def install_xort_adapters_from_dir(
    model: Any,
    xort_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
    lut_mode: str = "auto",
    release_old: bool = True,
) -> list[int]:
    """Install ``XortLinear`` / ``FastXortSwitchGLUAdapter`` layers from ``xort_dir`` onto a model."""
    manifest = discover_xort_layer_files(xort_dir, layers=layers)
    model_layers = getattr(model, "layers", None)
    if model_layers is None:
        model_layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(model_layers, Sequence) or not model_layers:
        raise ValueError("Model must expose a non-empty 'layers' sequence")

    installed: list[int] = []
    for li, rel_file in manifest.layer_files.items():
        tensors = load_xort_layer_tensors(manifest.root, li, rel_file)
        layer = model_layers[li]
        lpx = f"layers.{li}"
        count = 0

        if isinstance(layer, dict) and not isinstance(layer, nn.Module):
            for key_name, stem in (
                ("qkv_proj", f"{lpx}.self_attn.qkv_proj"),
                ("q_proj", f"{lpx}.self_attn.q_proj"),
                ("o_proj", f"{lpx}.self_attn.o_proj"),
                ("gate_up_proj", f"{lpx}.mlp.gate_up_proj"),
                ("down_proj", f"{lpx}.mlp.down_proj"),
            ):
                if f"{stem}.packed" in tensors and layer.get(key_name) is not None:
                    fb = getattr(layer[key_name], "bias", None)
                    layer[key_name] = load_xort_linear(
                        tensors, stem, manifest=manifest, lut_mode=lut_mode, fallback_bias=fb
                    )
                    if key_name in ("gate_up_proj", "down_proj"):
                        for mk in ("w_gu", "w_g", "w_u", "w_dn"):
                            layer.pop(mk, None)
                    count += 1
        else:
            mlp = getattr(layer, "mlp", None)
            gu_key = f"{lpx}.mlp.switch_mlp.gate_up_proj.packed"
            if gu_key in tensors and mlp is not None and hasattr(mlp, "switch_mlp"):
                gu_stem = f"{lpx}.mlp.switch_mlp.gate_up_proj"
                dn_stem = f"{lpx}.mlp.switch_mlp.down_proj"
                gu_k = manifest.k_dims.get(gu_stem, int(tensors[f"{gu_stem}.meta"].shape[-1]) * 128)
                dn_k = manifest.k_dims.get(dn_stem, int(tensors[f"{dn_stem}.meta"].shape[-1]) * 128)
                old_sw = mlp.switch_mlp
                mlp.switch_mlp = FastXortSwitchGLUAdapter(
                    XortExpertProjection(
                        tensors[f"{gu_stem}.packed"], tensors[f"{gu_stem}.meta"], k_dim=gu_k, L=manifest.L, lut_mode=lut_mode
                    ),
                    XortExpertProjection(
                        tensors[f"{dn_stem}.packed"], tensors[f"{dn_stem}.meta"], k_dim=dn_k, L=manifest.L, lut_mode=lut_mode
                    ),
                )
                if release_old:
                    del old_sw
                count += 1

            self_attn = getattr(layer, "self_attn", None)
            if self_attn is not None:
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    stem = f"{lpx}.self_attn.{attr}"
                    if f"{stem}.packed" in tensors and hasattr(self_attn, attr):
                        fb = getattr(getattr(self_attn, attr), "bias", None)
                        setattr(
                            self_attn,
                            attr,
                            load_xort_linear(tensors, stem, manifest=manifest, lut_mode=lut_mode, fallback_bias=fb),
                        )
                        count += 1

            if mlp is not None and getattr(mlp, "switch_mlp", None) is None:
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    stem = f"{lpx}.mlp.{attr}"
                    if f"{stem}.packed" in tensors and hasattr(mlp, attr):
                        fb = getattr(getattr(mlp, attr), "bias", None)
                        setattr(
                            mlp,
                            attr,
                            load_xort_linear(tensors, stem, manifest=manifest, lut_mode=lut_mode, fallback_bias=fb),
                        )
                        count += 1

        if count == 0:
            raise ValueError(f"No matching target modules found on layer {li} for XOR-Trellis tensors")
        installed.append(li)
        del tensors
        if release_old:
            mx.clear_cache()

    return installed


__all__ = [
    "FastXortSwitchGLUAdapter",
    "VALID_XORT_MANIFEST_KINDS",
    "XORT_MANIFEST_FILENAME",
    "XORT_MANIFEST_FORMAT_VERSION",
    "XortExpertProjection",
    "XortLayerManifest",
    "XortLinear",
    "discover_xort_layer_files",
    "install_xort_adapters_from_dir",
    "load_xort_layer_tensors",
    "load_xort_linear",
    "load_xort_switch_glu_adapter",
    "save_xort_layer_safetensors",
    "save_xort_model_dir",
]
