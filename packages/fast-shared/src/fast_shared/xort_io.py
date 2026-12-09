"""Zero-Spike Safetensors Persistence, Manifest Discovery & Adapters for XOR-Trellis (`xort_g128`).

Production persistence and `nn.Module` inference adapters for `2.250 bpw` XOR-Trellis
weights (`fs-9srx` / `fast_shared.xor_trellis_metal`):

  1. `XortLinear` (`nn.Module`) — drop-in dense linear projection calling `qmm_xor_trellis`,
     with `SpecBucketedLinearGroup` axis-0 fusion (`build_xort_bucketed_linear_group`) and
     Qwen3.5 `q_proj` `[Q|Gate]` split/interleave helpers.
  2. `XortExpertProjection` & `FastXortSwitchGLUAdapter` (`nn.Module`) — drop-in MoE
     `_SwitchGLU` / `Gemma4SwitchGLU` replacement calling `gather_qmm_xor_trellis` with the
     OOM-safe `e_dim == 1 or avg_tok_per_exp >= 8.0` prefill/QMV guard, `forward_sorted()`,
     `exact=`, `act='swiglu'|'geglu'`, and Gemma-4 `(h, top_k_idx, top_k_w, singleton=...)`.
  3. Atomic layer-by-layer safetensors persistence (`XortLayerManifest`, `discover_xort_layer_files`,
     `save_xort_layer_safetensors`, `save_xort_model_dir`, `load_xort_layer_tensors`,
     `load_xort_linear`, `load_xort_switch_glu_adapter`, `install_xort_adapters_from_dir`)
     supporting `FastQwen3Model`, `Qwen4LanguageModel`, `FastGemma4Model` dict layers, and
     generic `nn.Module` decoder layers.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any
import uuid

import mlx.core as mx
import mlx.nn as nn

from .gdn_kernels import permute_q_proj_rows_to_q_gate
from .kv_quant import (
    SpecBucketedLinearGroup,
    concat_compatible_linears,
    linear_quant_spec_key,
)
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


def _normalize_xort_glu_act(act: str) -> str:
    norm = str(act).strip().lower()
    if norm in ("swiglu", "silu"):
        return "swiglu"
    if norm in ("geglu", "gelu", "gelu_approx"):
        return "geglu"
    raise ValueError(
        f"Unsupported FastXortSwitchGLUAdapter act={act!r}; expected 'swiglu' or 'geglu'"
    )


def _lookup_xort_h_diag(h_diag_map: Mapping[str, Any] | None, stem: str) -> Any | None:
    if not h_diag_map:
        return None
    val = h_diag_map.get(stem)
    if val is not None:
        return val
    val = h_diag_map.get(f"model.{stem}")
    if val is not None:
        return val
    if stem.startswith("model."):
        val = h_diag_map.get(stem[len("model.") :])
        if val is not None:
            return val
    return None


def _unwrap_linear(mod: Any) -> nn.Module:
    if isinstance(mod, XortLinear):
        return mod
    return getattr(mod, "linear", mod)


def _extract_weight_and_bias(mod: Any) -> tuple[mx.array, mx.array | None]:
    m = _unwrap_linear(mod)
    bias = getattr(m, "bias", None)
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
        return w, bias
    if hasattr(m, "weight"):
        return m.weight, bias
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


def _xort_linear_out_features(mod: nn.Module) -> int:
    if isinstance(mod, XortLinear):
        return int(mod.out_features)
    inner = getattr(mod, "linear", mod)
    if isinstance(inner, XortLinear):
        return int(inner.out_features)
    return int(inner.weight.shape[0])


def _slice_xort_linear_rows(lin: XortLinear, start: int, end: int) -> XortLinear:
    """Slice contiguous output rows ``[start:end]`` of an ``XortLinear`` (``0.0 ULP`` exact)."""
    p_sl = mx.contiguous(lin.packed[start:end])
    m_sl = mx.contiguous(lin.meta[start:end])
    b_sl = mx.contiguous(lin.bias[start:end]) if lin.bias is not None else None
    return XortLinear(
        p_sl,
        m_sl,
        k_dim=lin.k_dim,
        L=lin.L,
        bias=b_sl,
        lut_mode=lin.lut_mode,
        prefill_dequant_min_m=lin.prefill_dequant_min_m,
    )


def _refresh_gemma4_dict_qkv_splits_xort(
    layer: dict[str, Any],
    qkv_xl: XortLinear,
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
        q_dim = _xort_linear_out_features(old_q_split)
    elif "n_q_heads" in layer and "head_dim" in layer:
        q_dim = int(layer["n_q_heads"]) * int(layer["head_dim"])
    elif old_kv_only is not None:
        q_dim = int(qkv_xl.out_features) - _xort_linear_out_features(old_kv_only)

    if q_dim is not None and 0 < q_dim < int(qkv_xl.out_features):
        if has_q_split:
            layer["q_proj_split"] = _slice_xort_linear_rows(qkv_xl, 0, q_dim)
        if has_kv_only:
            layer["kv_proj_only"] = _slice_xort_linear_rows(qkv_xl, q_dim, int(qkv_xl.out_features))
    else:
        layer.pop("q_proj_split", None)
        layer.pop("kv_proj_only", None)


def interleave_xort_q_gate_to_q_proj(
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
    return mx.contiguous(mx.concatenate([q_r, g_r], axis=1).reshape((2 * out_half, *tail)))


def split_xort_q_proj_to_q_gate(
    lin: XortLinear,
    num_q_heads: int,
    head_dim: int,
) -> tuple[XortLinear, XortLinear]:
    """Split an interleaved Qwen3.5 ``XortLinear`` ``q_proj`` into ``(q_only, gate_only)`` (``0.0 ULP``)."""
    out_half = int(num_q_heads) * int(head_dim)
    if int(lin.out_features) != 2 * out_half:
        raise ValueError(
            f"Expected q_proj out_features={2 * out_half}, got {lin.out_features}"
        )
    pq, pg = permute_q_proj_rows_to_q_gate(lin.packed, int(num_q_heads), int(head_dim))
    mq, mg = permute_q_proj_rows_to_q_gate(lin.meta, int(num_q_heads), int(head_dim))
    if lin.bias is not None:
        bq, bg = permute_q_proj_rows_to_q_gate(lin.bias, int(num_q_heads), int(head_dim))
    else:
        bq, bg = None, None
    common = dict(
        k_dim=lin.k_dim,
        L=lin.L,
        lut_mode=lin.lut_mode,
        prefill_dequant_min_m=lin.prefill_dequant_min_m,
    )
    return XortLinear(pq, mq, bias=bq, **common), XortLinear(pg, mg, bias=bg, **common)


def xort_linear_spec_key(lin: XortLinear) -> tuple[Any, ...]:
    """Return a hashable spec key identifying axis-0 fusion compatibility for ``XortLinear``."""
    return (
        "xort",
        int(lin.k_dim),
        int(lin.L),
        str(lin.lut_mode),
        int(lin.prefill_dequant_min_m),
        lin.bias is not None,
    )


def concat_compatible_xort_linears(mods: Sequence[XortLinear]) -> XortLinear:
    """Horizontally concatenate axis-0 rows of compatible ``XortLinear`` modules (``0.0 ULP``)."""
    if not mods:
        raise ValueError("mods must be non-empty")
    if len(mods) == 1:
        return mods[0]
    first = mods[0]
    spec0 = xort_linear_spec_key(first)
    for m in mods[1:]:
        if xort_linear_spec_key(m) != spec0:
            raise ValueError("Cannot concatenate XortLinear modules with mismatched specs")
        if int(m.in_features) != int(first.in_features):
            raise ValueError(
                f"Cannot concatenate XortLinear modules with mismatched in_features: "
                f"{first.in_features} vs {m.in_features}"
            )
    p_cat = mx.contiguous(mx.concatenate([m.packed for m in mods], axis=0))
    m_cat = mx.contiguous(mx.concatenate([m.meta for m in mods], axis=0))
    if first.bias is not None:
        b_cat: mx.array | None = mx.contiguous(
            mx.concatenate([m.bias for m in mods if m.bias is not None], axis=0)
        )
        mx.eval(p_cat, m_cat, b_cat)  # guard: allow-eval
    else:
        b_cat = None
        mx.eval(p_cat, m_cat)  # guard: allow-eval
    return XortLinear(
        p_cat,
        m_cat,
        k_dim=first.k_dim,
        L=first.L,
        bias=b_cat,
        lut_mode=first.lut_mode,
        prefill_dequant_min_m=first.prefill_dequant_min_m,
    )


def build_xort_bucketed_linear_group(
    named_linears: Sequence[tuple[str, nn.Module]],
    *,
    enable_fusion: bool = True,
) -> SpecBucketedLinearGroup:
    """Build a `SpecBucketedLinearGroup` supporting ``XortLinear``, ``Linear``, and ``QuantizedLinear``."""
    if not named_linears:
        raise ValueError("named_linears must be non-empty")
    if not enable_fusion:
        return SpecBucketedLinearGroup(named_linears, enable_fusion=False)

    grouped: OrderedDict[tuple[Any, ...], list[tuple[str, nn.Module]]] = OrderedDict()
    for nm, mod in named_linears:
        if isinstance(mod, XortLinear):
            key: tuple[Any, ...] = xort_linear_spec_key(mod)
        else:
            key = ("std", linear_quant_spec_key(mod))
        grouped.setdefault(key, []).append((nm, mod))

    fused_buckets: list[nn.Module] = []
    bucket_meta: list[tuple[list[str], list[int]]] = []
    for key, entries in grouped.items():
        sub_names = [nm for nm, _ in entries]
        sub_mods = [m for _, m in entries]
        if key[0] == "xort":
            fused_mod: nn.Module = concat_compatible_xort_linears(
                sub_mods  # type: ignore[arg-type]
            )
        else:
            fused_mod = concat_compatible_linears(sub_mods)
        stops: list[int] = []
        acc = 0
        for m in sub_mods[:-1]:
            acc += _xort_linear_out_features(m)
            stops.append(acc)
        fused_buckets.append(fused_mod)
        bucket_meta.append((sub_names, stops))

    grp = SpecBucketedLinearGroup(named_linears, enable_fusion=False)
    grp.buckets = fused_buckets
    grp._bucket_meta = bucket_meta
    return grp


def _unwrap_group(grp: Any) -> SpecBucketedLinearGroup:
    inner = getattr(grp, "group", grp)
    if not isinstance(inner, SpecBucketedLinearGroup):
        raise TypeError(f"Expected SpecBucketedLinearGroup, got {type(grp)}")
    return inner


def _split_bucket_module(
    bucket_mod: nn.Module,
    sub_names: Sequence[str],
    stops: Sequence[int],
) -> dict[str, nn.Module]:
    """Split a fused bucket (`XortLinear`, `Linear`, or `QuantizedLinear`) into named submodules."""
    m = _unwrap_linear(bucket_mod)
    if not stops or len(sub_names) == 1:
        return {sub_names[0]: m}

    edges = [0, *(int(s) for s in stops), _xort_linear_out_features(m)]
    out: dict[str, nn.Module] = {}
    if isinstance(m, XortLinear):
        for nm, s0, s1 in zip(sub_names, edges[:-1], edges[1:]):
            out[nm] = _slice_xort_linear_rows(m, s0, s1)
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
    """Drop-in ``_SwitchGLU`` / ``Gemma4SwitchGLU`` replacement using ``XortExpertProjection`` (``fs-9srx``)."""

    def __init__(
        self,
        gate_up_proj: XortExpertProjection,
        down_proj: XortExpertProjection,
        *,
        act: str = "swiglu",
    ) -> None:
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self._offload = None
        self.act = _normalize_xort_glu_act(act)

    def _apply_glu(self, gu: mx.array) -> mx.array:
        gate, up = mx.split(gu, 2, axis=-1)
        if self.act == "geglu":
            return (
                nn.gelu_approx(gate.astype(mx.float32)) * up.astype(mx.float32)  # guard: allow-fp32
            ).astype(gu.dtype)
        return (
            nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)  # guard: allow-fp32
        ).astype(gu.dtype)

    def forward_sorted(
        self, x: mx.array, experts: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Exact drop-in for ``_SwitchGLU.forward_sorted(x, experts)`` -> ``(down [M_tasks, 1, H], inv_order)``."""
        m_tasks = int(experts.size)
        if m_tasks == 0:
            return (
                mx.zeros((0, 1, self.down_proj.out_features), dtype=x.dtype),
                mx.zeros((0,), dtype=mx.uint32),
            )
        k_in = int(x.shape[-1])
        x_2d = x if x.ndim == 2 else x.reshape(-1, k_in)
        top_k = int(experts.shape[-1])
        flat_eids = experts.reshape(-1).astype(mx.uint32)
        order = mx.argsort(flat_eids)
        rhs = flat_eids[order].astype(mx.uint32)
        lhs = (order // top_k).astype(mx.uint32)
        gu = self.gate_up_proj(x_2d, rhs, lhs_indices=lhs, sorted_indices=True)
        act = self._apply_glu(gu)
        down_2d = self.down_proj(act, rhs, lhs_indices=None, sorted_indices=True)
        inv_order = mx.argsort(order).astype(mx.uint32)
        return down_2d[:, None, :], inv_order

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        scores: mx.array | None = None,
        *,
        exact: bool = False,
        singleton: bool = False,
    ) -> mx.array:
        """Drop-in for ``_SwitchGLU(x, experts, exact=...)`` and ``Gemma4SwitchGLU(h, idx, w, singleton=...)``."""
        if singleton and x.ndim == 3 and int(x.shape[1]) > 1:
            cols = [
                self(
                    x[:, t : t + 1],
                    indices[:, t : t + 1],
                    None if scores is None else scores[:, t : t + 1],
                    exact=True,
                    singleton=False,
                )
                for t in range(int(x.shape[1]))
            ]
            return mx.concatenate(cols, axis=1)

        if int(indices.size) == 0:
            y = mx.zeros((*indices.shape, self.down_proj.out_features), dtype=x.dtype)
        elif exact or singleton:
            k_in = int(x.shape[-1])
            x_2d = x if x.ndim == 2 else x.reshape(-1, k_in)
            top_k = int(indices.shape[-1])
            idx_2d = indices.reshape(-1, top_k)
            m_tokens = int(idx_2d.shape[0])
            lhs_flat = mx.repeat(mx.arange(m_tokens, dtype=mx.uint32), top_k)
            rhs_flat = idx_2d.reshape(-1).astype(mx.uint32)
            gu = self.gate_up_proj(x_2d, rhs_flat, lhs_indices=lhs_flat, sorted_indices=False)
            act = self._apply_glu(gu)
            out_flat = self.down_proj(act, rhs_flat, lhs_indices=None, sorted_indices=False)
            y = out_flat.reshape(*indices.shape, self.down_proj.out_features)
        else:
            down, inv_order = self.forward_sorted(x, indices)
            y = down[inv_order].reshape(*indices.shape, self.down_proj.out_features)

        if scores is not None:
            return (
                mx.expand_dims(scores.astype(mx.float32), -1) * y.astype(mx.float32)  # guard: allow-fp32
            ).sum(axis=-2).astype(y.dtype)
        return y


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


def _build_xort_switch_glu_from_tensors(
    tensors: Mapping[str, mx.array],
    layer_idx: int,
    *,
    manifest: XortLayerManifest,
    lut_mode: str = "auto",
    act: str = "swiglu",
) -> FastXortSwitchGLUAdapter:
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
    return FastXortSwitchGLUAdapter(gu, dn, act=act)


def load_xort_switch_glu_adapter(
    xort_dir: str | Path,
    layer_idx: int,
    rel_file: str,
    *,
    manifest: XortLayerManifest,
    lut_mode: str = "auto",
    act: str = "swiglu",
) -> FastXortSwitchGLUAdapter:
    tensors = load_xort_layer_tensors(xort_dir, layer_idx, rel_file)
    return _build_xort_switch_glu_from_tensors(
        tensors, layer_idx, manifest=manifest, lut_mode=lut_mode, act=act
    )


def _pack_xort_linear(
    mod: Any,
    stem: str,
    *,
    h_diag_map: Mapping[str, Any] | None,
    L: int,
    n_alpha: int,
    alpha_grid: tuple[float, ...] | None,
) -> XortLinear:
    inner = _unwrap_linear(mod)
    if isinstance(inner, XortLinear):
        return inner
    return XortLinear.from_linear(
        inner,
        h_diag=_lookup_xort_h_diag(h_diag_map, stem),
        L=L,
        n_alpha=n_alpha,
        alpha_grid=alpha_grid,
    )


def _store_xort_linear_tensors(
    tensors: dict[str, mx.array],
    k_dims: dict[str, int],
    stem: str,
    xl: XortLinear,
) -> None:
    tensors[f"{stem}.packed"] = xl.packed
    tensors[f"{stem}.meta"] = xl.meta
    if xl.bias is not None:
        tensors[f"{stem}.bias"] = xl.bias
    k_dims[stem] = xl.k_dim


def _pack_xort_switch_glu(
    sw: Any,
    layer_idx: int,
    *,
    h_diag_map: Mapping[str, Any] | None,
    L: int,
    n_alpha: int,
    alpha_grid: tuple[float, ...] | None,
    act: str,
) -> FastXortSwitchGLUAdapter:
    if isinstance(sw, FastXortSwitchGLUAdapter):
        return sw
    lpx = f"layers.{int(layer_idx)}"
    gu_stem = f"{lpx}.mlp.switch_mlp.gate_up_proj"
    dn_stem = f"{lpx}.mlp.switch_mlp.down_proj"
    if hasattr(sw, "gate_up_proj") and sw.gate_up_proj is not None:
        w_gu, _ = _extract_weight_and_bias(sw.gate_up_proj)
    elif hasattr(sw, "gate_proj") and hasattr(sw, "up_proj"):
        w_g, _ = _extract_weight_and_bias(sw.gate_proj)
        w_u, _ = _extract_weight_and_bias(sw.up_proj)
        w_gu = mx.concatenate([w_g, w_u], axis=1)
    else:
        raise ValueError(
            "Expected switch_mlp with either 'gate_up_proj' or ('gate_proj', 'up_proj')"
        )
    w_dn, _ = _extract_weight_and_bias(sw.down_proj)
    gu_ep = XortExpertProjection.from_weight(
        w_gu,
        h_diag=_lookup_xort_h_diag(h_diag_map, gu_stem),
        L=L,
        n_alpha=n_alpha,
        alpha_grid=alpha_grid,
    )
    dn_ep = XortExpertProjection.from_weight(
        w_dn,
        h_diag=_lookup_xort_h_diag(h_diag_map, dn_stem),
        L=L,
        n_alpha=n_alpha,
        alpha_grid=alpha_grid,
    )
    del w_gu, w_dn
    return FastXortSwitchGLUAdapter(gu_ep, dn_ep, act=act)


def save_xort_model_dir(
    model: Any,
    xort_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
    L: int = DEFAULT_XORT_L,
    n_alpha: int = 2,
    alpha_grid: tuple[float, ...] | None = None,
    h_diag_map: Mapping[str, Any] | None = None,
    include_shared_expert: bool = False,
    in_place: bool = False,
    extra_metadata: Mapping[str, Any] | None = None,
) -> XortLayerManifest:
    """Quantize dense and/or MoE decoder layers to ``xort_dir`` with flat peak RAM.

    Supports:
      - ``FastQwen3Model`` dense decoder layers (``linear_attn.in_group``/``out_proj``,
        ``self_attn.qkvg_group``/``o_proj``, ``SwiGLUMLP.gate_up``/``down_proj``),
        preserving canonical per-projection keys (re-interleaving ``q_proj`` rows cleanly).
      - ``Qwen4LanguageModel`` MoE layers (``mlp.switch_mlp`` -> ``FastXortSwitchGLUAdapter``).
      - ``FastGemma4Model`` dict layers (``qkv_proj``, ``q_proj``, ``o_proj``, ``gate_up_proj``,
        ``down_proj``, ``moe_experts``).
      - Generic ``nn.Module`` dense decoder layers (``self_attn.{q,k,v,o}_proj``,
        ``mlp.{gate,up,down}_proj``).
    """
    root = Path(xort_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    model_layers = getattr(model, "layers", None)
    if model_layers is None:
        model_layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(model_layers, Sequence) or not model_layers:
        raise ValueError("Model must expose a non-empty 'layers' sequence")

    num_layers = len(model_layers)
    target_layers = list(range(num_layers)) if layers is None else sorted({int(i) for i in layers})
    for li in target_layers:
        if not (0 <= li < num_layers):
            raise ValueError(f"Layer index {li} out of range [0, {num_layers})")

    layer_files: dict[int, str] = {}
    k_dims: dict[str, int] = {}
    saw_dense = False
    saw_moe = False
    enable_fusion = bool(getattr(model, "enable_fusion", True))

    for li in target_layers:
        layer = model_layers[li]
        lpx = f"layers.{li}"
        tensors: dict[str, mx.array] = {}

        # 0. Dict-style decoder layers (`FastGemma4Model.layers[li]`, excluding `nn.Module`)
        if isinstance(layer, dict) and not isinstance(layer, nn.Module):
            for key_name, stem in (
                ("qkv_proj", f"{lpx}.self_attn.qkv_proj"),
                ("q_proj", f"{lpx}.self_attn.q_proj"),
                ("o_proj", f"{lpx}.self_attn.o_proj"),
                ("gate_up_proj", f"{lpx}.mlp.gate_up_proj"),
                ("down_proj", f"{lpx}.mlp.down_proj"),
            ):
                sub = layer.get(key_name)
                if sub is not None and isinstance(
                    _unwrap_linear(sub), (nn.Linear, nn.QuantizedLinear, XortLinear)
                ):
                    xl = _pack_xort_linear(
                        sub,
                        stem,
                        h_diag_map=h_diag_map,
                        L=L,
                        n_alpha=n_alpha,
                        alpha_grid=alpha_grid,
                    )
                    _store_xort_linear_tensors(tensors, k_dims, stem, xl)
                    if in_place and sub is not xl:
                        old_q_split = layer.get("q_proj_split") if key_name == "qkv_proj" else None
                        old_kv_only = layer.get("kv_proj_only") if key_name == "qkv_proj" else None
                        layer[key_name] = xl
                        layer.pop(f"_mpp_i8_{key_name}", None)
                        if key_name == "qkv_proj":
                            _refresh_gemma4_dict_qkv_splits_xort(
                                layer,
                                xl,
                                old_q_split=old_q_split,
                                old_kv_only=old_kv_only,
                            )
                        if key_name in ("gate_up_proj", "down_proj"):
                            for mk in ("w_gu", "w_g", "w_u", "w_dn"):
                                layer.pop(mk, None)
                    saw_dense = True

            moe_ex = layer.get("moe_experts")
            if moe_ex is not None and (
                isinstance(moe_ex, FastXortSwitchGLUAdapter)
                or (
                    getattr(moe_ex, "gate_up_proj", None) is not None
                    and getattr(moe_ex, "down_proj", None) is not None
                )
            ):
                adapter = _pack_xort_switch_glu(
                    moe_ex,
                    li,
                    h_diag_map=h_diag_map,
                    L=L,
                    n_alpha=n_alpha,
                    alpha_grid=alpha_grid,
                    act="geglu",
                )
                gu_stem = f"{lpx}.mlp.switch_mlp.gate_up_proj"
                dn_stem = f"{lpx}.mlp.switch_mlp.down_proj"
                tensors[f"{gu_stem}.packed"] = adapter.gate_up_proj.packed
                tensors[f"{gu_stem}.meta"] = adapter.gate_up_proj.meta
                tensors[f"{dn_stem}.packed"] = adapter.down_proj.packed
                tensors[f"{dn_stem}.meta"] = adapter.down_proj.meta
                k_dims[gu_stem] = adapter.gate_up_proj.k_dim
                k_dims[dn_stem] = adapter.down_proj.k_dim
                if in_place and layer.get("moe_experts") is not adapter:
                    layer["moe_experts"] = adapter
                saw_moe = True
        else:
            # 1. MoE routed experts (`Qwen4LanguageModel` `_SwitchGLU` or `FastXortSwitchGLUAdapter`)
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and getattr(mlp, "switch_mlp", None) is not None:
                adapter = _pack_xort_switch_glu(
                    mlp.switch_mlp,
                    li,
                    h_diag_map=h_diag_map,
                    L=L,
                    n_alpha=n_alpha,
                    alpha_grid=alpha_grid,
                    act="swiglu",
                )
                gu_stem = f"{lpx}.mlp.switch_mlp.gate_up_proj"
                dn_stem = f"{lpx}.mlp.switch_mlp.down_proj"
                tensors[f"{gu_stem}.packed"] = adapter.gate_up_proj.packed
                tensors[f"{gu_stem}.meta"] = adapter.gate_up_proj.meta
                tensors[f"{dn_stem}.packed"] = adapter.down_proj.packed
                tensors[f"{dn_stem}.meta"] = adapter.down_proj.meta
                k_dims[gu_stem] = adapter.gate_up_proj.k_dim
                k_dims[dn_stem] = adapter.down_proj.k_dim
                if in_place and mlp.switch_mlp is not adapter:
                    old_sw = mlp.switch_mlp
                    mlp.switch_mlp = adapter
                    del old_sw
                saw_moe = True

            # 2. FastQwen3 `GatedDeltaLayer` (`linear_attn.in_group` + `out_proj`)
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
                    xl = _pack_xort_linear(
                        sub_m,
                        stem,
                        h_diag_map=h_diag_map,
                        L=L,
                        n_alpha=n_alpha,
                        alpha_grid=alpha_grid,
                    )
                    _store_xort_linear_tensors(tensors, k_dims, stem, xl)
                    new_in_pairs.append((nm, xl))
                if in_place:
                    old_grp = lin_attn.in_group
                    lin_attn.in_group = build_xort_bucketed_linear_group(
                        new_in_pairs, enable_fusion=enable_fusion
                    )
                    del old_grp
                del new_in_pairs, named_in

                out_stem = f"{lpx}.linear_attn.out_proj"
                xl_out = _pack_xort_linear(
                    lin_attn.out_proj,
                    out_stem,
                    h_diag_map=h_diag_map,
                    L=L,
                    n_alpha=n_alpha,
                    alpha_grid=alpha_grid,
                )
                _store_xort_linear_tensors(tensors, k_dims, out_stem, xl_out)
                if in_place and lin_attn.out_proj is not xl_out:
                    old_o = lin_attn.out_proj
                    lin_attn.out_proj = xl_out
                    del old_o
                del xl_out
                saw_dense = True

            # 3. FastQwen3 `FullAttentionLayer` (`self_attn.qkvg_group` + `o_proj`) or generic `self_attn`
            self_attn = getattr(layer, "self_attn", None)
            if self_attn is not None and hasattr(self_attn, "qkvg_group") and hasattr(self_attn, "o_proj"):
                named_qkvg = _unpack_group_to_named_modules(self_attn.qkvg_group)
                num_qh = int(self_attn.num_q_heads)
                h_dim = int(self_attn.head_dim)

                q_stem = f"{lpx}.self_attn.q_proj"
                xl_q = _pack_xort_linear(
                    named_qkvg["q"],
                    q_stem,
                    h_diag_map=h_diag_map,
                    L=L,
                    n_alpha=n_alpha,
                    alpha_grid=alpha_grid,
                )
                xl_g = _pack_xort_linear(
                    named_qkvg["gate"],
                    q_stem,
                    h_diag_map=h_diag_map,
                    L=L,
                    n_alpha=n_alpha,
                    alpha_grid=alpha_grid,
                )
                if xort_linear_spec_key(xl_q) != xort_linear_spec_key(xl_g):
                    raise ValueError(
                        f"Layer {li} self_attn q/gate specs diverged; cannot interleave into {q_stem}"
                    )
                tensors[f"{q_stem}.packed"] = interleave_xort_q_gate_to_q_proj(
                    xl_q.packed, xl_g.packed, num_qh, h_dim
                )
                tensors[f"{q_stem}.meta"] = interleave_xort_q_gate_to_q_proj(
                    xl_q.meta, xl_g.meta, num_qh, h_dim
                )
                if xl_q.bias is not None and xl_g.bias is not None:
                    tensors[f"{q_stem}.bias"] = interleave_xort_q_gate_to_q_proj(
                        xl_q.bias, xl_g.bias, num_qh, h_dim
                    )
                k_dims[q_stem] = xl_q.k_dim

                k_stem = f"{lpx}.self_attn.k_proj"
                v_stem = f"{lpx}.self_attn.v_proj"
                xl_k = _pack_xort_linear(
                    named_qkvg["k"],
                    k_stem,
                    h_diag_map=h_diag_map,
                    L=L,
                    n_alpha=n_alpha,
                    alpha_grid=alpha_grid,
                )
                xl_v = _pack_xort_linear(
                    named_qkvg["v"],
                    v_stem,
                    h_diag_map=h_diag_map,
                    L=L,
                    n_alpha=n_alpha,
                    alpha_grid=alpha_grid,
                )
                _store_xort_linear_tensors(tensors, k_dims, k_stem, xl_k)
                _store_xort_linear_tensors(tensors, k_dims, v_stem, xl_v)

                if in_place:
                    old_qgrp = self_attn.qkvg_group
                    self_attn.qkvg_group = build_xort_bucketed_linear_group(
                        [("q", xl_q), ("k", xl_k), ("v", xl_v), ("gate", xl_g)],
                        enable_fusion=enable_fusion,
                    )
                    del old_qgrp
                del xl_q, xl_g, xl_k, xl_v, named_qkvg

                o_stem = f"{lpx}.self_attn.o_proj"
                xl_o = _pack_xort_linear(
                    self_attn.o_proj,
                    o_stem,
                    h_diag_map=h_diag_map,
                    L=L,
                    n_alpha=n_alpha,
                    alpha_grid=alpha_grid,
                )
                _store_xort_linear_tensors(tensors, k_dims, o_stem, xl_o)
                if in_place and self_attn.o_proj is not xl_o:
                    old_op = self_attn.o_proj
                    self_attn.o_proj = xl_o
                    del old_op
                del xl_o
                saw_dense = True
            elif self_attn is not None:
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    sub = getattr(self_attn, attr, None)
                    if sub is not None and isinstance(
                        _unwrap_linear(sub), (nn.Linear, nn.QuantizedLinear, XortLinear)
                    ):
                        stem = f"{lpx}.self_attn.{attr}"
                        xl = _pack_xort_linear(
                            sub,
                            stem,
                            h_diag_map=h_diag_map,
                            L=L,
                            n_alpha=n_alpha,
                            alpha_grid=alpha_grid,
                        )
                        _store_xort_linear_tensors(tensors, k_dims, stem, xl)
                        if in_place and sub is not xl:
                            setattr(self_attn, attr, xl)
                        saw_dense = True

            # 4. Dense MLP (`SwiGLUMLP` with `gate_up` + `down_proj`, generic `gate/up/down_proj`, or `shared_expert`)
            dense_mlp_targets: list[tuple[Any, str]] = []
            if mlp is not None and getattr(mlp, "switch_mlp", None) is None:
                if hasattr(mlp, "gate_up") and hasattr(mlp, "down_proj"):
                    dense_mlp_targets.append((mlp, f"{lpx}.mlp"))
                elif hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj"):
                    dense_mlp_targets.append((mlp, f"{lpx}.mlp"))
            if include_shared_expert and mlp is not None and hasattr(mlp, "shared_expert"):
                sh = getattr(mlp, "shared_expert", None)
                if sh is not None and (hasattr(sh, "gate_up") or hasattr(sh, "gate_proj")):
                    dense_mlp_targets.append((sh, f"{lpx}.mlp.shared_expert"))

            for mlp_mod, mpx in dense_mlp_targets:
                if hasattr(mlp_mod, "gate_up"):
                    named_gu = _unpack_group_to_named_modules(mlp_mod.gate_up)
                    g_stem = f"{mpx}.gate_proj"
                    u_stem = f"{mpx}.up_proj"
                    xl_g = _pack_xort_linear(
                        named_gu["gate"],
                        g_stem,
                        h_diag_map=h_diag_map,
                        L=L,
                        n_alpha=n_alpha,
                        alpha_grid=alpha_grid,
                    )
                    xl_u = _pack_xort_linear(
                        named_gu["up"],
                        u_stem,
                        h_diag_map=h_diag_map,
                        L=L,
                        n_alpha=n_alpha,
                        alpha_grid=alpha_grid,
                    )
                    _store_xort_linear_tensors(tensors, k_dims, g_stem, xl_g)
                    _store_xort_linear_tensors(tensors, k_dims, u_stem, xl_u)
                    if in_place:
                        old_gu = mlp_mod.gate_up
                        mlp_mod.gate_up = build_xort_bucketed_linear_group(
                            [("gate", xl_g), ("up", xl_u)], enable_fusion=enable_fusion
                        )
                        del old_gu
                    del xl_g, xl_u, named_gu
                else:
                    for attr in ("gate_proj", "up_proj"):
                        sub = getattr(mlp_mod, attr, None)
                        if sub is not None and isinstance(
                            _unwrap_linear(sub), (nn.Linear, nn.QuantizedLinear, XortLinear)
                        ):
                            stem = f"{mpx}.{attr}"
                            xl = _pack_xort_linear(
                                sub,
                                stem,
                                h_diag_map=h_diag_map,
                                L=L,
                                n_alpha=n_alpha,
                                alpha_grid=alpha_grid,
                            )
                            _store_xort_linear_tensors(tensors, k_dims, stem, xl)
                            if in_place and sub is not xl:
                                setattr(mlp_mod, attr, xl)

                d_stem = f"{mpx}.down_proj"
                xl_d = _pack_xort_linear(
                    mlp_mod.down_proj,
                    d_stem,
                    h_diag_map=h_diag_map,
                    L=L,
                    n_alpha=n_alpha,
                    alpha_grid=alpha_grid,
                )
                _store_xort_linear_tensors(tensors, k_dims, d_stem, xl_d)
                if in_place and mlp_mod.down_proj is not xl_d:
                    old_dn = mlp_mod.down_proj
                    mlp_mod.down_proj = xl_d
                    del old_dn
                del xl_d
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


def _install_dense_xort_layer_from_tensors(
    layer: Any,
    layer_idx: int,
    tensors: Mapping[str, mx.array],
    manifest: XortLayerManifest,
    *,
    lut_mode: str,
    enable_fusion: bool,
) -> int:
    """Install loaded XOR-Trellis dense projections onto one decoder layer; returns count installed."""
    lpx = f"layers.{layer_idx}"
    installed_count = 0

    def _has(stem: str) -> bool:
        return f"{stem}.packed" in tensors and f"{stem}.meta" in tensors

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
                            load_xort_linear(
                                tensors,
                                stem,
                                manifest=manifest,
                                lut_mode=lut_mode,
                                fallback_bias=fb_bias,
                            ),
                        )
                    )
                    installed_count += 1
                else:
                    rebuilt.append((nm, existing[nm]))
            lin_attn.in_group = build_xort_bucketed_linear_group(
                rebuilt, enable_fusion=enable_fusion
            )
            del existing, rebuilt
        out_stem = f"{lpx}.linear_attn.out_proj"
        if _has(out_stem):
            fb_bias = getattr(_unwrap_linear(lin_attn.out_proj), "bias", None)
            lin_attn.out_proj = load_xort_linear(
                tensors,
                out_stem,
                manifest=manifest,
                lut_mode=lut_mode,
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
                    interleave_xort_q_gate_to_q_proj(
                        fb_q, fb_g, int(self_attn.num_q_heads), int(self_attn.head_dim)
                    )
                    if (fb_q is not None and fb_g is not None)
                    else None
                )
                xl_q_full = load_xort_linear(
                    tensors,
                    q_stem,
                    manifest=manifest,
                    lut_mode=lut_mode,
                    fallback_bias=fb_qg,
                )
                xl_q, xl_g = split_xort_q_proj_to_q_gate(
                    xl_q_full, int(self_attn.num_q_heads), int(self_attn.head_dim)
                )
                del xl_q_full
                installed_count += 1
            else:
                xl_q, xl_g = existing["q"], existing["gate"]

            if _has(k_stem):
                xl_k: nn.Module = load_xort_linear(
                    tensors,
                    k_stem,
                    manifest=manifest,
                    lut_mode=lut_mode,
                    fallback_bias=getattr(existing.get("k"), "bias", None),
                )
                installed_count += 1
            else:
                xl_k = existing["k"]

            if _has(v_stem):
                xl_v: nn.Module = load_xort_linear(
                    tensors,
                    v_stem,
                    manifest=manifest,
                    lut_mode=lut_mode,
                    fallback_bias=getattr(existing.get("v"), "bias", None),
                )
                installed_count += 1
            else:
                xl_v = existing["v"]

            self_attn.qkvg_group = build_xort_bucketed_linear_group(
                [("q", xl_q), ("k", xl_k), ("v", xl_v), ("gate", xl_g)],
                enable_fusion=enable_fusion,
            )
            del existing
        o_stem = f"{lpx}.self_attn.o_proj"
        if _has(o_stem):
            fb_bias = getattr(_unwrap_linear(self_attn.o_proj), "bias", None)
            self_attn.o_proj = load_xort_linear(
                tensors,
                o_stem,
                manifest=manifest,
                lut_mode=lut_mode,
                fallback_bias=fb_bias,
            )
            installed_count += 1
    elif self_attn is not None:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            stem = f"{lpx}.self_attn.{attr}"
            if _has(stem) and hasattr(self_attn, attr):
                fb = getattr(_unwrap_linear(getattr(self_attn, attr)), "bias", None)
                setattr(
                    self_attn,
                    attr,
                    load_xort_linear(
                        tensors, stem, manifest=manifest, lut_mode=lut_mode, fallback_bias=fb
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
                xl_g_m: nn.Module = (
                    load_xort_linear(
                        tensors,
                        g_stem,
                        manifest=manifest,
                        lut_mode=lut_mode,
                        fallback_bias=getattr(existing.get("gate"), "bias", None),
                    )
                    if _has(g_stem)
                    else existing["gate"]
                )
                if _has(g_stem):
                    installed_count += 1
                xl_u_m: nn.Module = (
                    load_xort_linear(
                        tensors,
                        u_stem,
                        manifest=manifest,
                        lut_mode=lut_mode,
                        fallback_bias=getattr(existing.get("up"), "bias", None),
                    )
                    if _has(u_stem)
                    else existing["up"]
                )
                if _has(u_stem):
                    installed_count += 1
                mlp_mod.gate_up = build_xort_bucketed_linear_group(
                    [("gate", xl_g_m), ("up", xl_u_m)], enable_fusion=enable_fusion
                )
                del existing
        else:
            for attr in ("gate_proj", "up_proj"):
                stem = f"{mpx}.{attr}"
                if _has(stem) and hasattr(mlp_mod, attr):
                    fb = getattr(_unwrap_linear(getattr(mlp_mod, attr)), "bias", None)
                    setattr(
                        mlp_mod,
                        attr,
                        load_xort_linear(
                            tensors, stem, manifest=manifest, lut_mode=lut_mode, fallback_bias=fb
                        ),
                    )
                    installed_count += 1

        d_stem = f"{mpx}.down_proj"
        if _has(d_stem) and hasattr(mlp_mod, "down_proj"):
            fb = getattr(_unwrap_linear(mlp_mod.down_proj), "bias", None)
            mlp_mod.down_proj = load_xort_linear(
                tensors, d_stem, manifest=manifest, lut_mode=lut_mode, fallback_bias=fb
            )
            installed_count += 1

    return installed_count


def install_xort_adapters_from_dir(
    model: Any,
    xort_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
    lut_mode: str = "auto",
    enable_fusion: bool | None = None,
    release_old: bool = True,
) -> list[int]:
    """Install ``XortLinear`` / ``FastXortSwitchGLUAdapter`` layers from ``xort_dir`` onto a model."""
    manifest = discover_xort_layer_files(xort_dir, layers=layers)
    model_layers = getattr(model, "layers", None)
    if model_layers is None:
        model_layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(model_layers, Sequence) or not model_layers:
        raise ValueError("Model must expose a non-empty 'layers' sequence")

    num_layers = len(model_layers)
    bad_layers = [li for li in manifest.layer_files if not (0 <= li < num_layers)]
    if bad_layers:
        raise ValueError(
            f"XOR-Trellis manifest contains layer indices out of range [0, {num_layers}): {bad_layers}"
        )

    eff_fusion = (
        bool(getattr(model, "enable_fusion", True))
        if enable_fusion is None
        else bool(enable_fusion)
    )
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
                    old_q_split = layer.get("q_proj_split") if key_name == "qkv_proj" else None
                    old_kv_only = layer.get("kv_proj_only") if key_name == "qkv_proj" else None
                    fb = getattr(_unwrap_linear(layer[key_name]), "bias", None)
                    xl_mod = load_xort_linear(
                        tensors, stem, manifest=manifest, lut_mode=lut_mode, fallback_bias=fb
                    )
                    layer[key_name] = xl_mod
                    layer.pop(f"_mpp_i8_{key_name}", None)
                    if key_name == "qkv_proj":
                        _refresh_gemma4_dict_qkv_splits_xort(
                            layer,
                            xl_mod,
                            old_q_split=old_q_split,
                            old_kv_only=old_kv_only,
                        )
                    if key_name in ("gate_up_proj", "down_proj"):
                        for mk in ("w_gu", "w_g", "w_u", "w_dn"):
                            layer.pop(mk, None)
                    count += 1

            gu_key = f"{lpx}.mlp.switch_mlp.gate_up_proj.packed"
            if gu_key in tensors and layer.get("moe_experts") is not None:
                old_sw = layer["moe_experts"]
                layer["moe_experts"] = _build_xort_switch_glu_from_tensors(
                    tensors, li, manifest=manifest, lut_mode=lut_mode, act="geglu"
                )
                if release_old:
                    del old_sw
                count += 1
        else:
            mlp = getattr(layer, "mlp", None)
            gu_key = f"{lpx}.mlp.switch_mlp.gate_up_proj.packed"
            if gu_key in tensors and mlp is not None and hasattr(mlp, "switch_mlp"):
                old_sw = mlp.switch_mlp
                mlp.switch_mlp = _build_xort_switch_glu_from_tensors(
                    tensors, li, manifest=manifest, lut_mode=lut_mode, act="swiglu"
                )
                if release_old:
                    del old_sw
                count += 1

            count += _install_dense_xort_layer_from_tensors(
                layer,
                li,
                tensors,
                manifest,
                lut_mode=lut_mode,
                enable_fusion=eff_fusion,
            )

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
    "build_xort_bucketed_linear_group",
    "concat_compatible_xort_linears",
    "discover_xort_layer_files",
    "install_xort_adapters_from_dir",
    "interleave_xort_q_gate_to_q_proj",
    "load_xort_layer_tensors",
    "load_xort_linear",
    "load_xort_switch_glu_adapter",
    "save_xort_layer_safetensors",
    "save_xort_model_dir",
    "split_xort_q_proj_to_q_gate",
    "xort_linear_spec_key",
]
