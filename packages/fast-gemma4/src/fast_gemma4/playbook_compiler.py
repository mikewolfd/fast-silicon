"""Scoped SWA-proof Playbook-to-Weights compiler & runtime gate for Gemma-4 (`fs-6d0m`).

Compiles long domain rubrics/playbooks (1.5K-4K tokens) that would otherwise be evicted
from Gemma-4's sliding-window attention layers (80% SWA `W=512/1024`, even under warm
`PrefixTree`) into a compact `r=16` nullspace-projected LoRA adapter restricted strictly
to KV-shared upper layers (`L15..34` on E2B, `L24..41` on E4B):

  - **Zero KV-storing layer mutation:** Layers `0..first_kv_shared-1` stay 100% frozen
    bit-identical, preserving all `PrefixTree` KV caches across adapter toggles.
  - **Per-module FP64/FP32 clean-anchor nullspace projection (`fs-c3tf`):** Every adapted
    module (`q_proj`, `o_proj`, `gate_up_proj`; zero unprojected `down_proj`) confines
    `lora_a` strictly to `P_perp = I - U_k U_k^T` (`leak <= 1e-6`), combined with
    symmetric `O(r^2)` norm clamping (`delta_rms <= 0.15 * base_rms`).
  - **Context Distillation (`arXiv:2602.16093`) + RoDeL (`arXiv:2611.37263`):** Distills
    in-context teacher top-K distributions into a 0-rubric-token student alongside
    balanced `50/50` clean-anchor KL self-distillation replay using
    `CompiledOptimizerStep(..., compiled=False)` (`lora_accel.py:170` guard).
  - **Hard Runtime Safety Gate (`PlaybookAdapterRuntimeGate`):** Hard-bypasses (`active=False`,
    `0.00 pp` perturbation) whenever `enable_thinking=True` or `playbook_id != loaded_playbook_id`,
    enforcing the long-CoT (`MMLU-60 think=512`) safety boundary verified in `receipt_fs_6d0m.json`.
  - **Batch Linear Merge/Unmerge:** Supports exact 0-ULP reversible in-place linear merging
    for `B=1..32` same-playbook non-thinking batches to eliminate unmerged LoRA decode overhead.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Iterator, Literal, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from fast_gemma4.lora_accel import CompiledOptimizerStep
from fast_gemma4.model import create_causal_mask
from fast_shared.subspace_adapter import (
    CleanAnchorCovarianceCollector,
    compute_nullspace_projector_fp64,
    project_lora_grad_nullspace_mx,
)
from fast_shared.topk_metal import (
    hist11_fp16bin_topk_f32_metal,
    should_use_hist11_topk_metal,
)

DEFAULT_KV_SHARED_TARGET_KEYS: tuple[str, ...] = ("q_proj", "o_proj", "gate_up_proj")


def _cpu_only_env() -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY")
    return bool(val and val.strip().lower() in ("1", "true", "yes", "on"))

__all__ = [
    "DEFAULT_KV_SHARED_TARGET_KEYS",
    "GateDecision",
    "NullspaceProjectorSpec",
    "PlaybookAdapterBundle",
    "PlaybookAdapterRuntimeGate",
    "PlaybookCompileConfig",
    "PlaybookCompileResult",
    "PlaybookLoRALinear",
    "clamp_lora_delta_rms",
    "compile_playbook_adapter",
    "compute_lora_delta_rms",
    "compute_module_nullspace_projector",
    "extract_teacher_topk_logits",
    "load_playbook_runtime_gate",
    "project_lora_a_nullspace",
    "resolve_kv_shared_layer_range",
    "verify_nullspace_leak",
]


# ---------------------------------------------------------------------------
# Configuration & Layer-Scope Enforcement
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaybookCompileConfig:
    """Configuration for scoped KV-shared nullspace-projected playbook compilation."""

    playbook_id: str = "default"
    rank: int = 16
    scale: float = 1.0
    dropout: float = 0.05
    layers_only_kv_shared: bool = True
    first_lora_layer: int | None = None
    target_keys: tuple[str, ...] = DEFAULT_KV_SHARED_TARGET_KEYS
    reject_unprojected_down_proj: bool = True
    nullspace_energy_thresh: float = 0.95
    nullspace_max_keep_frac: float = 0.85
    max_nullspace_leak: float = 1e-5
    max_delta_rms_ratio: float = 0.15
    replay_ratio: float = 0.50
    replay_loss_weight: float = 1.5
    fp64_nullspace_svd: bool = True
    lora_fp32: bool = True
    epochs: int = 2
    lr: float = 1.5e-4
    min_lr: float = 1.5e-5
    warmup_steps: int = 15
    weight_decay: float = 0.05
    max_grad_norm: float = 1.0
    grad_accum: int = 4
    top_k: int = 32
    chunk_size: int = 64
    use_grad_checkpoint: bool = True
    seed: int = 20261208

    def __post_init__(self) -> None:
        if not self.playbook_id or not str(self.playbook_id).strip():
            raise ValueError("playbook_id must be a non-empty string")
        if int(self.rank) <= 0:
            raise ValueError(f"rank must be > 0, got {self.rank}")
        if float(self.scale) <= 0.0:
            raise ValueError(f"scale must be > 0, got {self.scale}")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if not self.target_keys:
            raise ValueError("target_keys must be non-empty")
        if self.reject_unprojected_down_proj and "down_proj" in self.target_keys:
            raise ValueError(
                "down_proj is forbidden when reject_unprojected_down_proj=True "
                "(d_in=6144 exceeds safe FP64 nullspace eigendecomposition and causes OOD forgetting)"
            )
        if not (0.0 < float(self.nullspace_energy_thresh) < 1.0):
            raise ValueError(
                f"nullspace_energy_thresh must be in (0, 1), got {self.nullspace_energy_thresh}"
            )
        if not (0.0 < float(self.nullspace_max_keep_frac) < 1.0):
            raise ValueError(
                f"nullspace_max_keep_frac must be in (0, 1), got {self.nullspace_max_keep_frac}"
            )
        if float(self.max_delta_rms_ratio) <= 0.0:
            raise ValueError(f"max_delta_rms_ratio must be > 0, got {self.max_delta_rms_ratio}")
        if not (0.0 <= float(self.replay_ratio) < 1.0):
            raise ValueError(f"replay_ratio must be in [0, 1), got {self.replay_ratio}")
        if int(self.epochs) <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}")
        if int(self.grad_accum) <= 0:
            raise ValueError(f"grad_accum must be > 0, got {self.grad_accum}")


def resolve_kv_shared_layer_range(
    num_layers: int,
    num_kv_shared: int,
    *,
    first_lora_layer: int | None = None,
    layers_only_kv_shared: bool = True,
) -> tuple[int, ...]:
    """Return exact adapted layer indices, strictly excluding KV-storing layers by default.

    Examples:
      - Gemma-4-E2B (`num_layers=35, num_kv_shared=20`): returns `15..34` (excludes KV-storing `0..14`).
      - Gemma-4-E4B (`num_layers=42, num_kv_shared=18`): returns `24..41` (excludes KV-storing `0..23`).
    """
    n_tot = int(num_layers)
    n_sh = int(num_kv_shared)
    if n_tot <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")
    if n_sh < 0 or n_sh > n_tot:
        raise ValueError(f"num_kv_shared={num_kv_shared} out of bounds for num_layers={num_layers}")

    first_shared = n_tot - n_sh
    if layers_only_kv_shared:
        if n_sh == 0:
            raise ValueError(
                "layers_only_kv_shared=True requires num_kv_shared > 0 so KV-storing layers stay untouched"
            )
        start = first_shared if first_lora_layer is None else int(first_lora_layer)
        if start < first_shared:
            raise ValueError(
                f"first_lora_layer={start} enters KV-storing layers [0..{first_shared - 1}] "
                f"while layers_only_kv_shared=True (first KV-shared layer is {first_shared})"
            )
    else:
        start = first_shared if first_lora_layer is None else int(first_lora_layer)

    if start < 0 or start >= n_tot:
        raise ValueError(f"Resolved first_lora_layer={start} out of bounds for num_layers={n_tot}")
    return tuple(range(start, n_tot))


# ---------------------------------------------------------------------------
# Per-Module FP64 Nullspace Projection & O(r^2) Norm Clamping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NullspaceProjectorSpec:
    """Verified orthogonal clean-anchor nullspace projector `P_perp = I - U_k U_k^T`."""

    d_in: int
    raw_k_tau: int
    eff_k_tau: int
    null_dim: int
    eff_energy: float
    null_frac: float
    u_k: np.ndarray  # float32 [d_in, eff_k_tau]
    p_perp: np.ndarray  # float32 [d_in, d_in]
    idempotence_err: float
    orthogonality_err: float
    symmetry_err: float
    num_sequences: int
    num_tokens: int


def compute_module_nullspace_projector(
    clean_activations: Any = None,
    *,
    covariance: np.ndarray | None = None,
    energy_thresh: float = 0.95,
    max_keep_frac: float = 0.85,
    fp64_svd: bool = True,
    verify_tol: float = 1e-5,
    shared_prefix_tokens: int = 0,
) -> NullspaceProjectorSpec:
    """Compute per-module orthogonal nullspace projector `P_perp = I - U_k U_k^T` in FP64.

    Accepts either:
      - `clean_activations`: a `[T, d_in]` array, `[B, T, d_in]` array, or sequence of such arrays, OR
      - `covariance`: precomputed symmetric second-moment matrix `C_clean [d_in, d_in]`.
    Verifies symmetry, idempotence (`P_perp @ P_perp == P_perp`), and orthogonality (`P_perp @ U_k == 0`).
    """
    if not (0.0 < float(energy_thresh) < 1.0):
        raise ValueError(f"energy_thresh must be in (0, 1), got {energy_thresh}")
    if not (0.0 < float(max_keep_frac) < 1.0):
        raise ValueError(f"max_keep_frac must be in (0, 1), got {max_keep_frac}")

    if covariance is not None:
        c_clean = np.asarray(covariance, dtype=np.float64 if fp64_svd else np.float32)
        if c_clean.ndim != 2 or c_clean.shape[0] != c_clean.shape[1]:
            raise ValueError(f"covariance must be square 2D [d, d], got {c_clean.shape}")
        num_seq = 1
        num_tok = int(c_clean.shape[0])
    else:
        if clean_activations is None:
            raise ValueError("Provide either clean_activations or covariance")
        batches: list[np.ndarray] = []
        if isinstance(clean_activations, (list, tuple)):
            for arr in clean_activations:
                a_np = np.asarray(arr, dtype=np.float64)
                if a_np.size > 0:
                    batches.append(a_np)
        else:
            batches.append(np.asarray(clean_activations, dtype=np.float64))
        if not batches:
            raise ValueError("clean_activations is empty")
        d_in = int(batches[0].shape[-1])
        col = CleanAnchorCovarianceCollector(d_in)
        pfx_skip = max(0, int(shared_prefix_tokens))
        for arr in batches:
            col.update(arr, shared_prefix_tokens=pfx_skip)
        c_clean = col.finalize()
        num_seq = int(col.num_sequences)
        num_tok = int(col.num_tokens)

    c_work = np.asarray(c_clean, dtype=np.float64 if fp64_svd else np.float32)
    spec = compute_nullspace_projector_fp64(c_work, energy_threshold=float(energy_thresh))
    d = int(spec["d"])
    raw_k = int(spec["k_tau"])
    max_k = max(1, min(d - 1, int(math.floor(float(max_keep_frac) * d))))
    eff_k = min(raw_k, max_k)

    u64 = np.asarray(spec["evecs"][:, :eff_k], dtype=np.float64)
    p64 = np.eye(d, dtype=np.float64) - (u64 @ u64.T)
    p64 = 0.5 * (p64 + p64.T)
    total_e = max(float(spec["trace"]), 1e-30)
    eff_energy = float(np.sum(spec["evals"][:eff_k]) / total_e)

    # Verify exact mathematical projector invariants in FP64 before FP32 storage
    sym_err = float(np.max(np.abs(p64 - p64.T)))
    idem_err = float(np.max(np.abs((p64 @ p64) - p64)))
    orth_err = float(np.max(np.abs(p64 @ u64)))
    if max(sym_err, idem_err, orth_err) > float(verify_tol):
        raise ValueError(
            f"Nullspace projector verification failed: sym={sym_err:.3e}, "
            f"idem={idem_err:.3e}, orth={orth_err:.3e} > tol={verify_tol:.3e}"
        )

    null_dim = d - eff_k
    return NullspaceProjectorSpec(
        d_in=d,
        raw_k_tau=raw_k,
        eff_k_tau=eff_k,
        null_dim=null_dim,
        eff_energy=round(eff_energy, 6),
        null_frac=round(float(null_dim) / float(d), 6),
        u_k=u64.astype(np.float32),
        p_perp=p64.astype(np.float32),
        idempotence_err=idem_err,
        orthogonality_err=orth_err,
        symmetry_err=sym_err,
        num_sequences=num_seq,
        num_tokens=num_tok,
    )


def project_lora_a_nullspace(
    lora_a: Any,
    p_perp: Any,
    *,
    input_axis: Literal[0, 1] = 0,
) -> Any:
    """Project a LoRA `A` weight or gradient onto `P_perp` (`input_axis=0` for `[d_in, r]`, `1` for `[r, d_in]`)."""
    if isinstance(lora_a, mx.array):
        pp_mx = p_perp if isinstance(p_perp, mx.array) else mx.array(np.asarray(p_perp, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
        return project_lora_grad_nullspace_mx(lora_a, pp_mx, input_axis=input_axis)
    a64 = np.asarray(lora_a, dtype=np.float64)
    p64 = np.asarray(p_perp, dtype=np.float64)
    out = (p64 @ a64) if input_axis == 0 else (a64 @ p64)
    return out.astype(np.asarray(lora_a).dtype, copy=False)


def verify_nullspace_leak(
    lora_a: Any,
    u_k: np.ndarray,
    *,
    input_axis: Literal[0, 1] = 0,
) -> dict[str, float]:
    """Measure exact orthogonal leak `||U_k^T @ A||_F / ||A||_F` (axis=0) or `||A @ U_k||_F / ||A||_F` (axis=1)."""
    if isinstance(lora_a, mx.array):
        a64 = np.asarray(lora_a.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
    else:
        a64 = np.asarray(lora_a, dtype=np.float64)
    u64 = np.asarray(u_k, dtype=np.float64)
    proj = (u64.T @ a64) if input_axis == 0 else (a64 @ u64)
    a_frob = float(np.linalg.norm(a64))
    p_frob = float(np.linalg.norm(proj))
    return {
        "rel_frob_leak": p_frob / max(a_frob, 1e-12),
        "max_abs_dot": float(np.max(np.abs(proj))) if proj.size else 0.0,
    }


def compute_lora_delta_rms(lora_a: Any, lora_b: Any, *, scale: float = 1.0) -> float:
    """Exact RMS of `delta_W = scale * (lora_a @ lora_b)` (`[d_in, r] @ [r, d_out]`) via `O(r^2)` Gram trace."""
    if isinstance(lora_a, mx.array) and isinstance(lora_b, mx.array):
        a32 = lora_a.astype(mx.float32)  # guard: allow-fp32
        b32 = lora_b.astype(mx.float32)  # guard: allow-fp32
        in_d, out_d = int(a32.shape[0]), int(b32.shape[1])
        ata = a32.T @ a32
        bbt = b32 @ b32.T
        frob_sq = (float(scale) ** 2) * float(mx.sum(ata * bbt).item())
        return math.sqrt(max(0.0, frob_sq) / float(max(1, in_d * out_d)))

    a64 = np.asarray(lora_a, dtype=np.float64)
    b64 = np.asarray(lora_b, dtype=np.float64)
    in_d, out_d = int(a64.shape[0]), int(b64.shape[1])
    ata = a64.T @ a64
    bbt = b64 @ b64.T
    frob_sq = (float(scale) ** 2) * float(np.sum(ata * bbt))
    return math.sqrt(max(0.0, frob_sq) / float(max(1, in_d * out_d)))


def clamp_lora_delta_rms(
    lora_a: Any,
    lora_b: Any,
    *,
    base_rms: float,
    scale: float = 1.0,
    max_ratio: float = 0.15,
) -> tuple[Any, Any, float, bool]:
    """Symmetrically rescale `(lora_a, lora_b)` so `delta_rms <= max_ratio * base_rms`.

    Scalar rescaling preserves `P_perp @ lora_a == lora_a` identically (zero nullspace drift).
    """
    b_rms = max(float(base_rms), 1e-8)
    cap = float(max_ratio) * b_rms
    d_rms = compute_lora_delta_rms(lora_a, lora_b, scale=scale)
    if d_rms > cap and d_rms > 1e-12:
        factor = math.sqrt(cap / d_rms)
        if isinstance(lora_a, mx.array):
            fa = mx.array(factor, dtype=lora_a.dtype)
            fb = mx.array(factor, dtype=lora_b.dtype)
            return lora_a * fa, lora_b * fb, float(max_ratio), True
        return lora_a * factor, lora_b * factor, float(max_ratio), True
    return lora_a, lora_b, d_rms / b_rms, False


# ---------------------------------------------------------------------------
# Non-Destructive LoRA Overlay with Exact 0-ULP Reversible Batch Merge
# ---------------------------------------------------------------------------


def _infer_linear_dims(mod: nn.Module) -> tuple[int, int]:
    if isinstance(mod, nn.QuantizedLinear):
        out_d = int(mod.weight.shape[0])
        in_d = int(mod.scales.shape[-1]) * int(mod.group_size)
        return in_d, out_d
    if isinstance(mod, nn.Linear):
        out_d, in_d = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        return in_d, out_d
    raise TypeError(f"Unsupported base linear module type: {type(mod).__name__}")


def _dequantize_linear_weight_f32(mod: nn.Module) -> tuple[mx.array, mx.Dtype]:
    """Return `(weight_f32 [out_d, in_d], native_act_dtype)` for `nn.Linear` or `nn.QuantizedLinear`."""
    if isinstance(mod, nn.QuantizedLinear):
        w_f32 = mx.dequantize(
            mod.weight,
            mod.scales,
            mod.biases,
            group_size=mod.group_size,
            bits=mod.bits,
            mode=mod.mode,
        ).astype(mx.float32)  # guard: allow-fp32
        return w_f32, mod.scales.dtype
    if isinstance(mod, nn.Linear):
        return mod.weight.astype(mx.float32), mod.weight.dtype  # guard: allow-fp32
    raise TypeError(f"Unsupported base linear module type: {type(mod).__name__}")


def _compute_base_weight_rms(mod: nn.Module) -> float:
    w_f32, _ = _dequantize_linear_weight_f32(mod)
    rms = float(mx.sqrt(mx.mean(w_f32 * w_f32)).item())
    del w_f32
    return max(rms, 1e-8)


class PlaybookLoRALinear(nn.Module):
    """Non-destructive LoRA overlay with exact 0-ULP reversible linear batch merge.

    Stores the frozen base module outside MLX's trainable parameter tree (`_base_box`) so:
      - `trainable_parameters()` contains strictly `(lora_a, lora_b)`,
      - `enabled = False` restores exact 0-ULP frozen base outputs,
      - `build_merged_linear()` returns a standalone `nn.Linear` (`W_base + scale * (A @ B)^T`)
        for zero-overhead `B=1..32` batch execution without mutating the frozen base snapshot.
    """

    def __init__(
        self,
        base: nn.Module,
        *,
        rank: int = 16,
        scale: float = 1.0,
        dropout: float = 0.05,
        base_rms: float | None = None,
        lora_fp32: bool = True,
    ) -> None:
        super().__init__()
        in_d, out_d = _infer_linear_dims(base)
        self._base_box: list[nn.Module] = [base]
        self.in_dims = int(in_d)
        self.out_dims = int(out_d)
        self.rank = int(rank)
        self.scale = float(scale)
        self.dropout_p = float(dropout)
        self.base_rms = float(base_rms) if base_rms is not None else _compute_base_weight_rms(base)
        self.enabled: bool = True

        lora_dt = mx.float32 if lora_fp32 else mx.bfloat16  # guard: allow-fp32
        init_s = 1.0 / math.sqrt(float(self.in_dims))
        self.lora_a = mx.random.uniform(
            low=-init_s, high=init_s, shape=(self.in_dims, self.rank), dtype=lora_dt
        )
        self.lora_b = mx.zeros((self.rank, self.out_dims), dtype=lora_dt)

    @property
    def base(self) -> nn.Module:
        return self._base_box[0]

    def __call__(self, x: mx.array) -> mx.array:
        y = self._base_box[0](x)
        if not self.enabled:
            return y
        x_in = x
        if self.training and self.dropout_p > 0.0:
            keep = 1.0 - self.dropout_p
            mask = mx.random.bernoulli(p=keep, shape=x_in.shape)
            x_in = mx.where(mask, x_in * mx.array(1.0 / keep, dtype=x_in.dtype), mx.zeros_like(x_in))
        la_dt = self.lora_a.dtype
        x_lo = x_in if x_in.dtype == la_dt else x_in.astype(la_dt)
        z = (x_lo @ self.lora_a) @ self.lora_b
        delta = mx.array(self.scale, dtype=la_dt) * z
        if delta.dtype != y.dtype:
            delta = delta.astype(y.dtype)
        return y + delta

    def clamp_norm(self, max_ratio: float = 0.15) -> tuple[float, bool]:
        new_a, new_b, ratio, did_clamp = clamp_lora_delta_rms(
            self.lora_a, self.lora_b, base_rms=self.base_rms, scale=self.scale, max_ratio=max_ratio
        )
        if did_clamp:
            self.lora_a = new_a
            self.lora_b = new_b
        return ratio, did_clamp

    def build_merged_linear(self, *, weight_dtype: mx.Dtype | None = None) -> nn.Linear:
        """Build a standalone dense `nn.Linear` with `W_merged = W_base + scale * (A @ B)^T`."""
        w_base_f32, native_dt = _dequantize_linear_weight_f32(self._base_box[0])
        target_dt = native_dt if weight_dtype is None else weight_dtype
        a32 = self.lora_a.astype(mx.float32)  # guard: allow-fp32
        b32 = self.lora_b.astype(mx.float32)  # guard: allow-fp32
        dw_t = (a32 @ b32).T * mx.array(self.scale, dtype=mx.float32)  # guard: allow-fp32
        w_merged = (w_base_f32 + dw_t).astype(target_dt)
        base_bias = getattr(self._base_box[0], "bias", None)
        merged = nn.Linear(self.in_dims, self.out_dims, bias=base_bias is not None)
        merged.weight = w_merged
        if base_bias is not None:
            merged.bias = base_bias
        mx.eval(merged.weight)
        return merged


class _LayerOverlayGroup(nn.Module):
    """Per-layer `nn.Module` subtree holding one layer's `PlaybookLoRALinear` overlays."""

    def __init__(self, items: Mapping[str, PlaybookLoRALinear]) -> None:
        super().__init__()
        for k, v in items.items():
            setattr(self, k, v)


class PlaybookAdapterBundle(nn.Module):
    """Scoped KV-shared upper-layer LoRA container attached to a `FastGemma4Model`."""

    def __init__(
        self,
        model: Any,
        *,
        config: PlaybookCompileConfig | None = None,
    ) -> None:
        super().__init__()
        cfg = config if config is not None else PlaybookCompileConfig()
        mx.random.seed(int(cfg.seed))
        self.config = cfg
        self._model_box: list[Any] = [model]

        num_layers = int(getattr(model, "num_layers", len(model.layers)))
        first_kv_shared = int(getattr(model, "first_kv_shared", num_layers))
        num_kv_shared = max(0, num_layers - first_kv_shared)
        self.adapted_layers: tuple[int, ...] = resolve_kv_shared_layer_range(
            num_layers,
            num_kv_shared,
            first_lora_layer=cfg.first_lora_layer,
            layers_only_kv_shared=cfg.layers_only_kv_shared,
        )
        self.first_lora_layer: int = self.adapted_layers[0]
        self.layer_groups: dict[str, _LayerOverlayGroup] = {}
        self._flat_overlays: dict[str, PlaybookLoRALinear] = {}
        self._attached_slots: list[tuple[int, str, nn.Module]] = []

        for idx in self.adapted_layers:
            ld = model.layers[idx]
            if cfg.layers_only_kv_shared and not bool(ld.get("is_shared", idx >= first_kv_shared)):
                raise ValueError(
                    f"Layer {idx} is KV-storing (is_shared=False) but layers_only_kv_shared=True"
                )
            grp_map: dict[str, PlaybookLoRALinear] = {}
            for key in cfg.target_keys:
                base_mod = ld.get(key)
                if base_mod is None:
                    continue
                if isinstance(base_mod, PlaybookLoRALinear):
                    base_mod = base_mod.base
                ov = PlaybookLoRALinear(
                    base_mod,
                    rank=cfg.rank,
                    scale=cfg.scale,
                    dropout=cfg.dropout,
                    lora_fp32=cfg.lora_fp32,
                )
                ld[key] = ov
                self._attached_slots.append((idx, key, base_mod))
                grp_map[key] = ov
                self._flat_overlays[f"l{idx}_{key}"] = ov
            self.layer_groups[f"l{idx}"] = _LayerOverlayGroup(grp_map)

        if not self._flat_overlays:
            raise ValueError(
                f"Attached zero PlaybookLoRALinear overlays on layers {self.adapted_layers} "
                f"for target_keys={cfg.target_keys}"
            )
        mx.eval(self.trainable_parameters())

    @property
    def overlays(self) -> dict[str, PlaybookLoRALinear]:
        return self._flat_overlays

    @property
    def attached_slots(self) -> tuple[tuple[int, str, nn.Module], ...]:
        return tuple(self._attached_slots)

    def set_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        for ov in self._flat_overlays.values():
            ov.enabled = flag

    def detach_from_model(self) -> None:
        """Restore exact original frozen base modules on `model.layers` (0-ULP restoration)."""
        model = self._model_box[0]
        for idx, key, base_mod in self._attached_slots:
            model.layers[idx][key] = base_mod

    def reattach_overlays(self) -> None:
        """Re-install `PlaybookLoRALinear` overlays onto `model.layers`."""
        model = self._model_box[0]
        for idx, key, _ in self._attached_slots:
            model.layers[idx][key] = self._flat_overlays[f"l{idx}_{key}"]

    def count_trainable_params(self) -> int:
        return sum(int(arr.size) for _, arr in tree_flatten(self.trainable_parameters()))

    def clamp_all_norms(self, max_ratio: float | None = None) -> dict[str, Any]:
        cap = float(self.config.max_delta_rms_ratio if max_ratio is None else max_ratio)
        ratios: list[float] = []
        clamped = 0
        for ov in self._flat_overlays.values():
            r, did_c = ov.clamp_norm(max_ratio=cap)
            ratios.append(r)
            if did_c:
                clamped += 1
        mx.eval(self.trainable_parameters())
        return {
            "max_ratio_cap": cap,
            "n_modules": len(ratios),
            "n_clamped": clamped,
            "max_delta_over_base_rms": round(float(max(ratios)) if ratios else 0.0, 6),
            "median_delta_over_base_rms": round(float(np.median(ratios)) if ratios else 0.0, 6),
            "mean_delta_over_base_rms": round(float(np.mean(ratios)) if ratios else 0.0, 6),
        }

    def project_all_weights_nullspace(self, p_perp_map: Mapping[str, Any]) -> int:
        """Project every overlay's `lora_a` weight `[d_in, rank]` onto its per-module `P_perp`."""
        n_proj = 0
        for name, ov in self._flat_overlays.items():
            pp = p_perp_map.get(name)
            if pp is not None:
                ov.lora_a = project_lora_a_nullspace(ov.lora_a, pp, input_axis=0)
                n_proj += 1
        mx.eval(self.trainable_parameters())
        return n_proj

    def measure_all_nullspace_leaks(self, u_k_map: Mapping[str, np.ndarray]) -> dict[str, float]:
        leaks: list[float] = []
        max_dot = 0.0
        for name, u_k in u_k_map.items():
            ov = self._flat_overlays[name]
            stat = verify_nullspace_leak(ov.lora_a, u_k, input_axis=0)
            leaks.append(stat["rel_frob_leak"])
            max_dot = max(max_dot, stat["max_abs_dot"])
        return {
            "n_checked": len(leaks),
            "max_rel_frob_leak": round(float(max(leaks)) if leaks else 0.0, 8),
            "mean_rel_frob_leak": round(float(np.mean(leaks)) if leaks else 0.0, 8),
            "max_abs_u_dot_a": round(max_dot, 8),
        }

    def save_adapter(self, path: str | Path, *, metadata: Mapping[str, Any] | None = None) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        flat = dict(tree_flatten(self.trainable_parameters()))
        mx.save_safetensors(str(dest), flat)
        meta_payload: dict[str, Any] = {
            "schema": "fast-gemma4-playbook-adapter-v1",
            "playbook_id": self.config.playbook_id,
            "adapted_layers": list(self.adapted_layers),
            "target_keys": list(self.config.target_keys),
            "rank": int(self.config.rank),
            "scale": float(self.config.scale),
            "layers_only_kv_shared": bool(self.config.layers_only_kv_shared),
            "max_delta_rms_ratio": float(self.config.max_delta_rms_ratio),
            "nullspace_energy_thresh": float(self.config.nullspace_energy_thresh),
            "trainable_params": self.count_trainable_params(),
        }
        if metadata is not None:
            meta_payload["compile_metrics"] = dict(metadata)
        dest.with_suffix(".meta.json").write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
        return dest

    def load_adapter(self, path: str | Path) -> None:
        loaded = mx.load(str(path))
        self.load_weights(list(loaded.items()), strict=True)
        mx.eval(self.trainable_parameters())


# ---------------------------------------------------------------------------
# Runtime Activation / Thinking-Bypass Gate & Exact Reversible Batch Merge
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateDecision:
    """Explicit audit record for every `PlaybookAdapterRuntimeGate` routing decision."""

    active: bool
    merged: bool
    reason: str
    requested_playbook_id: str | None
    loaded_playbook_id: str
    enable_thinking: bool


class PlaybookAdapterRuntimeGate:
    """Hard runtime safety gate for scoped playbook adapters (`fs-6d0m`).

    Enforces two non-negotiable invariants proven in `receipt_fs_6d0m.json`:
      1. **Hard-bypass on `enable_thinking=True`:** Forces `active=False` (and unmerges
         any active batch weights back to exact 0-ULP frozen base weights) so long-CoT
         reasoning suffers `0.00 pp` drift.
      2. **Hard-bypass on off-playbook requests (`playbook_id != loaded_playbook_id` or `None`):**
         Guarantees `0.00 pp` OOD perturbation on general tasks.
      3. **Exact reversible batch linear merge (`merge_for_batch` / `unmerge_after_batch`):**
         Folds `scale * (lora_a @ lora_b)^T` directly into `model.layers[idx][key]` during
         `B=1..32` same-playbook `nothink` batches (0% LoRA decode matmul overhead) and restores
         the exact 0-ULP original modules/weights on unmerge without touching KV-storing layers
         `0..first_kv_shared-1`.
    """

    def __init__(
        self,
        model: Any,
        bundle: PlaybookAdapterBundle,
        *,
        loaded_playbook_id: str | None = None,
    ) -> None:
        self._model = model
        self._bundle = bundle
        self.loaded_playbook_id: str = (
            str(loaded_playbook_id) if loaded_playbook_id is not None else str(bundle.config.playbook_id)
        )
        self._is_merged: bool = False
        self._merged_slots: list[tuple[int, str]] = []
        # Default safe state: eval mode (no dropout) and disabled until explicitly activated
        self._bundle.eval()
        self._bundle.set_enabled(False)

    @property
    def bundle(self) -> PlaybookAdapterBundle:
        return self._bundle

    @property
    def is_merged(self) -> bool:
        return self._is_merged

    @property
    def is_active(self) -> bool:
        if self._is_merged:
            return True
        return any(ov.enabled for ov in self._bundle.overlays.values())

    def should_activate(
        self,
        *,
        playbook_id: str | None,
        enable_thinking: bool = False,
    ) -> tuple[bool, str]:
        if bool(enable_thinking):
            return False, "hard_bypass_enable_thinking"
        if playbook_id is None:
            return False, "hard_bypass_no_playbook_id"
        if str(playbook_id) != self.loaded_playbook_id:
            return False, "hard_bypass_playbook_mismatch"
        return True, "matched_playbook_nothink"

    def apply_request_gate(
        self,
        *,
        playbook_id: str | None,
        enable_thinking: bool = False,
    ) -> GateDecision:
        """Enforce hard bypass or activate overlay mode for a single request or batch."""
        allow, reason = self.should_activate(
            playbook_id=playbook_id, enable_thinking=enable_thinking
        )
        if not allow:
            if self._is_merged:
                self.unmerge_after_batch()
            self._bundle.set_enabled(False)
            return GateDecision(
                active=False,
                merged=False,
                reason=reason,
                requested_playbook_id=playbook_id,
                loaded_playbook_id=self.loaded_playbook_id,
                enable_thinking=bool(enable_thinking),
            )
        if not self._is_merged:
            self._bundle.eval()
            self._bundle.set_enabled(True)
        return GateDecision(
            active=True,
            merged=self._is_merged,
            reason=reason,
            requested_playbook_id=playbook_id,
            loaded_playbook_id=self.loaded_playbook_id,
            enable_thinking=False,
        )

    def merge_for_batch(
        self,
        *,
        playbook_id: str | None,
        enable_thinking: bool = False,
        weight_dtype: mx.Dtype | None = None,
    ) -> GateDecision:
        """Linearly merge adapter weights into `model.layers[L_shared]` for zero-overhead `B=1..32` batches.

        Hard-bypasses (never merges, guarantees base weights restored) if `enable_thinking=True`
        or `playbook_id != loaded_playbook_id`.
        """
        allow, reason = self.should_activate(
            playbook_id=playbook_id, enable_thinking=enable_thinking
        )
        if not allow:
            if self._is_merged:
                self.unmerge_after_batch()
            self._bundle.set_enabled(False)
            return GateDecision(
                active=False,
                merged=False,
                reason=reason,
                requested_playbook_id=playbook_id,
                loaded_playbook_id=self.loaded_playbook_id,
                enable_thinking=bool(enable_thinking),
            )

        if not self._is_merged:
            merged_slots: list[tuple[int, str]] = []
            for idx, key, _ in self._bundle.attached_slots:
                ov = self._bundle.overlays[f"l{idx}_{key}"]
                self._model.layers[idx][key] = ov.build_merged_linear(weight_dtype=weight_dtype)
                merged_slots.append((idx, key))
            self._merged_slots = merged_slots
            self._is_merged = True

        return GateDecision(
            active=True,
            merged=True,
            reason="merged_batch_nothink",
            requested_playbook_id=playbook_id,
            loaded_playbook_id=self.loaded_playbook_id,
            enable_thinking=False,
        )

    def unmerge_after_batch(self, *, leave_enabled: bool = False) -> None:
        """Restore exact 0-ULP unmerged overlay/base modules on `model.layers[L_shared]`."""
        if self._is_merged:
            self._bundle.reattach_overlays()
            self._merged_slots = []
            self._is_merged = False
        self._bundle.set_enabled(bool(leave_enabled))

    @contextmanager
    def scoped_request(
        self,
        *,
        playbook_id: str | None,
        enable_thinking: bool = False,
        merge_for_batch: bool = False,
        weight_dtype: mx.Dtype | None = None,
    ) -> Iterator[GateDecision]:
        """Context manager guaranteeing safe activation/bypass and 0-ULP cleanup on exit."""
        was_merged = self._is_merged
        was_enabled = any(ov.enabled for ov in self._bundle.overlays.values())
        try:
            if merge_for_batch:
                dec = self.merge_for_batch(
                    playbook_id=playbook_id,
                    enable_thinking=enable_thinking,
                    weight_dtype=weight_dtype,
                )
            else:
                dec = self.apply_request_gate(
                    playbook_id=playbook_id, enable_thinking=enable_thinking
                )
            yield dec
        finally:
            if self._is_merged and not was_merged:
                self.unmerge_after_batch(leave_enabled=was_enabled)
            elif not was_merged:
                self._bundle.set_enabled(was_enabled)


# ---------------------------------------------------------------------------
# Pure-MLX Differentiable Gemma-4 Forward, Teacher Top-K, & Context Distillation
# ---------------------------------------------------------------------------


def _apply_gemma4_rope_diff(x_bhld: mx.array, inv_freq: mx.array, offset: int = 0) -> mx.array:
    seq_len = int(x_bhld.shape[2])
    hd = int(x_bhld.shape[3]) // 2
    pos = (mx.arange(seq_len, dtype=mx.float32) + float(offset))[:, None]  # guard: allow-fp32
    angles = pos * inv_freq[None, :]
    cos_a = mx.cos(angles)[None, None, :, :]
    sin_a = mx.sin(angles)[None, None, :, :]
    x0 = x_bhld[..., :hd].astype(mx.float32)  # guard: allow-fp32
    x1 = x_bhld[..., hd:].astype(mx.float32)  # guard: allow-fp32
    y0 = (x0 * cos_a - x1 * sin_a).astype(x_bhld.dtype)
    y1 = (x1 * cos_a + x0 * sin_a).astype(x_bhld.dtype)
    return mx.concatenate([y0, y1], axis=-1)


def _forward_gemma4_layer_diff(
    model: Any,
    ld: Mapping[str, Any],
    h: mx.array,
    pli_layer: mx.array | None,
    shared_kv: tuple[mx.array, mx.array] | None,
    mask: Any,
) -> tuple[mx.array, tuple[mx.array, mx.array]]:
    bsz, seq_len, _ = h.shape
    head_dim = int(ld["head_dim"])
    n_q = int(ld.get("n_q_heads", model.n_q_heads))
    n_kv = int(ld.get("n_kv_heads", model.n_kv_heads))
    eps = float(model.eps)

    x_in = mx.fast.rms_norm(h, ld["w_in"], eps)
    if not ld["is_shared"]:
        qkv = ld["qkv_proj"](x_in)
        q_dim = n_q * head_dim
        kv_dim = n_kv * head_dim
        q_raw = qkv[..., :q_dim].reshape(bsz, seq_len, n_q, head_dim)
        k_raw = qkv[..., q_dim : q_dim + kv_dim].reshape(bsz, seq_len, n_kv, head_dim)
        v_raw = (
            k_raw
            if ld.get("k_eq_v", False)
            else qkv[..., q_dim + kv_dim : q_dim + 2 * kv_dim].reshape(bsz, seq_len, n_kv, head_dim)
        )
        q = _apply_gemma4_rope_diff(
            mx.fast.rms_norm(q_raw, ld["w_qn"], eps).transpose(0, 2, 1, 3), ld["inv_freq"], 0
        )
        k = _apply_gemma4_rope_diff(
            mx.fast.rms_norm(k_raw, ld["w_kn"], eps).transpose(0, 2, 1, 3), ld["inv_freq"], 0
        )
        v = mx.fast.rms_norm(v_raw, None, eps).transpose(0, 2, 1, 3)
        kv_pair = (k, v)
    else:
        assert shared_kv is not None
        q_raw = ld["q_proj"](x_in).reshape(bsz, seq_len, n_q, head_dim)
        q = _apply_gemma4_rope_diff(
            mx.fast.rms_norm(q_raw, ld["w_qn"], eps).transpose(0, 2, 1, 3), ld["inv_freq"], 0
        )
        k, v = shared_kv
        kv_pair = shared_kv

    att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)
    att = att.transpose(0, 2, 1, 3).reshape(bsz, seq_len, n_q * head_dim)
    attn_out = ld["o_proj"](att)
    h_mid = h + mx.fast.rms_norm(attn_out, ld["w_post_attn"], eps)

    mlp_in = mx.fast.rms_norm(h_mid, ld["w_pre_ff"], eps)
    gu = ld["gate_up_proj"](mlp_in)
    g, u = mx.split(gu, 2, axis=-1)
    mlp_act = (nn.gelu_approx(g.astype(mx.float32)) * u.astype(mx.float32)).astype(h.dtype)  # guard: allow-fp32
    ff_out = ld["down_proj"](mlp_act)
    h_ff = h_mid + mx.fast.rms_norm(ff_out, ld["w_post_ff"], eps)

    if pli_layer is not None and ld.get("ple_gate") is not None:
        pg = ld["ple_gate"](h_ff)
        ple_g = (nn.gelu_approx(pg.astype(mx.float32)) * pli_layer.astype(mx.float32)).astype(h.dtype)  # guard: allow-fp32
        h_out = h_ff + mx.fast.rms_norm(ld["ple_proj"](ple_g), ld["w_post_ple"], eps)
    else:
        h_out = h_ff

    sc = ld.get("layer_scalar")
    if sc is not None:
        h_out = h_out * sc
    return h_out, kv_pair


def _build_layer_masks(model: Any, seq_len: int) -> tuple[Any, Any]:
    full_mask: Any = "causal" if seq_len > 1 else None
    if seq_len <= 1:
        swa_mask: Any = None
    elif seq_len <= int(model.window_size):
        swa_mask = "causal"
    else:
        swa_mask = create_causal_mask(
            seq_len, offset=0, window_size=int(model.window_size), dtype=model.act_dtype
        )
    return full_mask, swa_mask


def _run_frozen_prefix(
    model: Any,
    input_ids: mx.array,
    stop_layer: int,
) -> tuple[mx.array, mx.array | None, list[tuple[mx.array, mx.array] | None], Any, Any]:
    seq_len = int(input_ids.shape[1])
    h, pli = model._compute_embed_and_pli(input_ids)
    full_mask, swa_mask = _build_layer_masks(model, seq_len)
    kv_cache: list[tuple[mx.array, mx.array] | None] = [None] * int(model.num_layers)
    for idx in range(int(stop_layer)):
        ld = model.layers[idx]
        prev_kv = kv_cache[ld["prev_kv"]] if ld["is_shared"] else None
        mask = full_mask if ld["is_full"] else swa_mask
        pli_i = pli[:, :, idx, :] if pli is not None else None
        h, kv_pair = _forward_gemma4_layer_diff(model, ld, h, pli_i, prev_kv, mask)
        kv_cache[idx] = kv_pair
    return h, pli, kv_cache, full_mask, swa_mask


def _lm_head_softcap_logits_f32(model: Any, h_ans_2d: mx.array) -> mx.array:
    lm = model.lm_head
    if isinstance(lm, (nn.QuantizedEmbedding, nn.Embedding)):
        raw = lm.as_linear(h_ans_2d)
    else:
        raw = lm(h_ans_2d)
    x = raw.astype(mx.float32)  # guard: allow-fp32
    cap = float(getattr(model, "softcap", 0.0) or 0.0)
    if cap > 0.0:
        x = mx.tanh(x / cap) * cap
    return x


def extract_teacher_topk_logits(
    model: Any,
    full_ids: Sequence[int],
    prompt_len: int,
    *,
    top_k: int = 32,
    temperature: float = 1.0,
    chunk_size: int = 64,
) -> dict[str, Any]:
    """Extract top-K teacher probability distributions over answer tokens from frozen Gemma-4."""
    ids_in = mx.array([list(full_ids[:-1])], dtype=mx.int32)
    ans_start = int(prompt_len) - 1
    y_true = [int(t) for t in full_ids[prompt_len:]]
    n_ans = len(y_true)
    if n_ans <= 0:
        raise ValueError(f"Empty answer span: prompt_len={prompt_len}, len={len(full_ids)}")

    h, _, _, _, _ = _run_frozen_prefix(model, ids_in, int(model.num_layers))
    h_ans = mx.fast.rms_norm(h[0, ans_start:, :], model.norm_w, float(model.eps))
    mx.eval(h_ans)

    topk_ids_chunks: list[np.ndarray] = []
    topk_probs_chunks: list[np.ndarray] = []
    gold_nll_sum = 0.0
    top1_hits = 0
    mass_sum = 0.0

    for c0 in range(0, n_ans, int(chunk_size)):
        c1 = min(n_ans, c0 + int(chunk_size))
        logits = _lm_head_softcap_logits_f32(model, h_ans[c0:c1])
        k_eff = min(int(top_k), int(logits.shape[-1]))
        if float(temperature) != 1.0:
            logits = logits * (1.0 / float(temperature))
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        n_rows_c = int(logits.shape[0])
        v_dim_c = int(logits.shape[-1])
        if (
            n_rows_c > 1
            and not _cpu_only_env()
            and should_use_hist11_topk_metal(n_rows_c, v_dim_c, k_eff)
        ):
            part_idx = hist11_fp16bin_topk_f32_metal(logits, k=k_eff)
        else:
            part_idx = mx.argpartition(logits, kth=-k_eff, axis=-1)[:, -k_eff:]
        part_vals = mx.take_along_axis(logits, part_idx, axis=-1)
        ord_k = mx.argsort(-part_vals, axis=-1)
        top_idx = mx.take_along_axis(part_idx, ord_k, axis=-1).astype(mx.int32)
        top_vals = mx.take_along_axis(part_vals, ord_k, axis=-1)
        raw_probs = mx.exp(top_vals - lse)
        mass_c = mx.sum(raw_probs, axis=-1)
        norm_probs = raw_probs / mx.maximum(mass_c[:, None], mx.array(1e-12, dtype=mx.float32))  # guard: allow-fp32

        y_arr = mx.array(y_true[c0:c1], dtype=mx.int32)
        y_logits = mx.take_along_axis(logits, y_arr[:, None], axis=-1)[:, 0]
        nll_c = mx.sum(lse[:, 0] - y_logits)
        hits_c = mx.sum((top_idx[:, 0] == y_arr).astype(mx.int32))
        mx.eval(top_idx, norm_probs, nll_c, hits_c, mass_c)  # guard: allow-eval (bound chunked 262K-vocab logit RAM)

        topk_ids_chunks.append(np.asarray(top_idx, dtype=np.int32))
        topk_probs_chunks.append(np.asarray(norm_probs, dtype=np.float32))
        gold_nll_sum += float(nll_c.item())
        top1_hits += int(hits_c.item())
        mass_sum += float(mx.sum(mass_c).item())

    return {
        "topk_ids": np.concatenate(topk_ids_chunks, axis=0),
        "topk_probs": np.concatenate(topk_probs_chunks, axis=0),
        "gold_nll": gold_nll_sum / float(n_ans),
        "top1_match_rate": top1_hits / float(n_ans),
        "mean_topk_mass": mass_sum / float(n_ans),
        "n_ans": n_ans,
    }


def _collect_per_module_projectors_from_model(
    model: Any,
    bundle: PlaybookAdapterBundle,
    clean_sequences: Sequence[Sequence[int]],
    *,
    config: PlaybookCompileConfig,
) -> tuple[dict[str, mx.array], dict[str, np.ndarray], dict[str, Any]]:
    was_enabled = {k: ov.enabled for k, ov in bundle.overlays.items()}
    bundle.set_enabled(False)

    collectors: dict[str, CleanAnchorCovarianceCollector] = {
        name: CleanAnchorCovarianceCollector(ov.in_dims) for name, ov in bundle.overlays.items()
    }
    first_l = int(bundle.first_lora_layer)
    eps = float(model.eps)

    # fs-xzgh: auto-detect shared leading prefix tokens across clean_sequences so repeated system
    # prompts in B=16..32 batches do not collapse CleanAnchorCovarianceCollector / PROUD subspace rank.
    valid_seqs = [list(seq[:-1]) for seq in clean_sequences if len(seq) >= 2]
    detected_pfx = 0
    if len(valid_seqs) >= 2:
        from fast_shared.mixed_bit_calibrator import detect_shared_prefix_len

        detected_pfx = int(detect_shared_prefix_len(valid_seqs))

    for seq in clean_sequences:
        if len(seq) < 2:
            continue
        inp = mx.array([list(seq[:-1])], dtype=mx.int32)
        h, pli, kv_cache, full_mask, swa_mask = _run_frozen_prefix(model, inp, first_l)
        seq_captures: list[tuple[str, mx.array]] = []
        for idx in range(first_l, int(model.num_layers)):
            ld = model.layers[idx]
            prev_kv = kv_cache[ld["prev_kv"]] if ld["is_shared"] else None
            mask = full_mask if ld["is_full"] else swa_mask
            pli_i = pli[:, :, idx, :] if pli is not None else None
            bsz, seq_len, _ = h.shape
            head_dim = int(ld["head_dim"])
            n_q = int(ld.get("n_q_heads", model.n_q_heads))
            n_kv = int(ld.get("n_kv_heads", model.n_kv_heads))

            x_in = mx.fast.rms_norm(h, ld["w_in"], eps)
            q_name = f"l{idx}_q_proj" if ld["is_shared"] else f"l{idx}_qkv_proj"
            if not ld["is_shared"]:
                qkv = ld["qkv_proj"](x_in)
                q_dim, kv_dim = n_q * head_dim, n_kv * head_dim
                q_raw = qkv[..., :q_dim].reshape(bsz, seq_len, n_q, head_dim)
                k_raw = qkv[..., q_dim : q_dim + kv_dim].reshape(bsz, seq_len, n_kv, head_dim)
                v_raw = (
                    k_raw
                    if ld.get("k_eq_v", False)
                    else qkv[..., q_dim + kv_dim : q_dim + 2 * kv_dim].reshape(bsz, seq_len, n_kv, head_dim)
                )
                q = _apply_gemma4_rope_diff(
                    mx.fast.rms_norm(q_raw, ld["w_qn"], eps).transpose(0, 2, 1, 3), ld["inv_freq"], 0
                )
                k = _apply_gemma4_rope_diff(
                    mx.fast.rms_norm(k_raw, ld["w_kn"], eps).transpose(0, 2, 1, 3), ld["inv_freq"], 0
                )
                v = mx.fast.rms_norm(v_raw, None, eps).transpose(0, 2, 1, 3)
                kv_pair = (k, v)
            else:
                assert prev_kv is not None
                q_raw = ld["q_proj"](x_in).reshape(bsz, seq_len, n_q, head_dim)
                q = _apply_gemma4_rope_diff(
                    mx.fast.rms_norm(q_raw, ld["w_qn"], eps).transpose(0, 2, 1, 3), ld["inv_freq"], 0
                )
                k, v = prev_kv
                kv_pair = prev_kv
            kv_cache[idx] = kv_pair

            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)
            att = att.transpose(0, 2, 1, 3).reshape(bsz, seq_len, n_q * head_dim)
            attn_out = ld["o_proj"](att)
            h_mid = h + mx.fast.rms_norm(attn_out, ld["w_post_attn"], eps)

            mlp_in = mx.fast.rms_norm(h_mid, ld["w_pre_ff"], eps)
            gu = ld["gate_up_proj"](mlp_in)
            g, u = mx.split(gu, 2, axis=-1)
            mlp_act = (nn.gelu_approx(g.astype(mx.float32)) * u.astype(mx.float32)).astype(h.dtype)  # guard: allow-fp32
            ff_out = ld["down_proj"](mlp_act)
            h_ff = h_mid + mx.fast.rms_norm(ff_out, ld["w_post_ff"], eps)
            if pli_i is not None and ld.get("ple_gate") is not None:
                pg = ld["ple_gate"](h_ff)
                ple_g = (nn.gelu_approx(pg.astype(mx.float32)) * pli_i.astype(mx.float32)).astype(h.dtype)  # guard: allow-fp32
                h = h_ff + mx.fast.rms_norm(ld["ple_proj"](ple_g), ld["w_post_ple"], eps)
            else:
                h = h_ff
            sc = ld.get("layer_scalar")
            if sc is not None:
                h = h * sc

            if q_name in collectors:
                seq_captures.append((q_name, x_in[0].astype(mx.float32)))  # guard: allow-fp32
            if f"l{idx}_o_proj" in collectors:
                seq_captures.append((f"l{idx}_o_proj", att[0].astype(mx.float32)))  # guard: allow-fp32
            if f"l{idx}_gate_up_proj" in collectors:
                seq_captures.append((f"l{idx}_gate_up_proj", mlp_in[0].astype(mx.float32)))  # guard: allow-fp32

        if seq_captures:
            mx.eval(*[arr for _, arr in seq_captures])  # guard: allow-eval (single per-sequence sync to CPU FP64)
            for cname, arr in seq_captures:
                collectors[cname].update(
                    np.asarray(arr, dtype=np.float64),
                    shared_prefix_tokens=detected_pfx,
                )

    p_perp_mx: dict[str, mx.array] = {}
    u_k_np: dict[str, np.ndarray] = {}
    null_fracs: list[float] = []
    eff_energies: list[float] = []
    max_idem_err = 0.0
    max_orth_err = 0.0

    for name, col in collectors.items():
        c_clean = col.finalize()
        spec = compute_module_nullspace_projector(
            covariance=c_clean,
            energy_thresh=config.nullspace_energy_thresh,
            max_keep_frac=config.nullspace_max_keep_frac,
            fp64_svd=config.fp64_nullspace_svd,
        )
        p_mx = mx.array(spec.p_perp, dtype=mx.float32)  # guard: allow-fp32
        p_perp_mx[name] = p_mx
        u_k_np[name] = spec.u_k

        ov = bundle.overlays[name]
        a_proj = project_lora_a_nullspace(ov.lora_a, p_mx, input_axis=0)
        var_boost = math.sqrt(float(spec.d_in) / float(max(1, spec.null_dim)))
        ov.lora_a = a_proj * mx.array(var_boost, dtype=a_proj.dtype)

        null_fracs.append(spec.null_frac)
        eff_energies.append(spec.eff_energy)
        max_idem_err = max(max_idem_err, spec.idempotence_err)
        max_orth_err = max(max_orth_err, spec.orthogonality_err)
        del c_clean

    mx.eval(bundle.trainable_parameters(), *p_perp_mx.values())
    for k, fl in was_enabled.items():
        bundle.overlays[k].enabled = fl

    summary = {
        "n_modules_projected": len(p_perp_mx),
        "mean_null_frac": round(float(np.mean(null_fracs)) if null_fracs else 0.0, 4),
        "min_null_frac": round(float(np.min(null_fracs)) if null_fracs else 0.0, 4),
        "mean_eff_energy": round(float(np.mean(eff_energies)) if eff_energies else 0.0, 5),
        "max_projector_idempotence_err": max_idem_err,
        "max_projector_orthogonality_err": max_orth_err,
        "deduplicated_shared_prefix_tokens": int(detected_pfx),
    }
    return p_perp_mx, u_k_np, summary


def _project_bundle_grads_nullspace(
    grads: Any, p_perp_mx: Mapping[str, mx.array]
) -> tuple[Any, int]:
    if not p_perp_mx or not isinstance(grads, dict) or "layer_groups" not in grads:
        return grads, 0
    out_grads = dict(grads)
    lg_out: dict[str, Any] = {}
    n_proj = 0
    for l_key, grp in grads["layer_groups"].items():
        if not isinstance(grp, dict):
            lg_out[l_key] = grp
            continue
        grp_out: dict[str, Any] = {}
        for m_key, m_val in grp.items():
            full_name = f"{l_key}_{m_key}"
            if isinstance(m_val, dict) and "lora_a" in m_val and full_name in p_perp_mx:
                m_new = dict(m_val)
                m_new["lora_a"] = project_lora_a_nullspace(
                    m_val["lora_a"], p_perp_mx[full_name], input_axis=0
                )
                grp_out[m_key] = m_new
                n_proj += 1
            else:
                grp_out[m_key] = m_val
        lg_out[l_key] = grp_out
    out_grads["layer_groups"] = lg_out
    return out_grads, n_proj


def _compute_distill_loss(
    bundle: PlaybookAdapterBundle,
    model: Any,
    h_prefix: mx.array,
    pli: mx.array | None,
    prefix_kvs: list[tuple[mx.array, mx.array] | None],
    full_mask: Any,
    swa_mask: Any,
    ans_start: int,
    targets: mx.array,
    teacher_topk_ids: mx.array | None,
    teacher_topk_probs: mx.array | None,
    *,
    token_kl_weights: mx.array | None = None,
    token_ce_weights: mx.array | None = None,
    use_ckpt: bool = True,
    chunk_size: int = 64,
) -> mx.array:
    kv_cache = list(prefix_kvs)
    h = h_prefix
    first_l = int(bundle.first_lora_layer)

    for idx in range(first_l, int(model.num_layers)):
        ld = model.layers[idx]
        prev_kv = kv_cache[ld["prev_kv"]] if ld["is_shared"] else None
        mask = full_mask if ld["is_full"] else swa_mask
        pli_i = pli[:, :, idx, :] if pli is not None else None
        if use_ckpt and f"l{idx}" in bundle.layer_groups:
            layer_mod = bundle.layer_groups[f"l{idx}"]
            if not ld["is_shared"]:
                def _run_own(
                    h_in: mx.array,
                    _ld: Any = ld,
                    _pli: mx.array | None = pli_i,
                    _m: Any = mask,
                ) -> tuple[mx.array, mx.array, mx.array]:
                    ho, (ko, vo) = _forward_gemma4_layer_diff(model, _ld, h_in, _pli, None, _m)
                    return ho, ko, vo

                h, ko, vo = nn.utils.checkpoint(layer_mod, _run_own)(h)
                kv_cache[idx] = (ko, vo)
            else:
                assert prev_kv is not None
                k_in, v_in = prev_kv

                def _run_shared(
                    h_in: mx.array,
                    k_sh: mx.array,
                    v_sh: mx.array,
                    _ld: Any = ld,
                    _pli: mx.array | None = pli_i,
                    _m: Any = mask,
                ) -> mx.array:
                    ho, _ = _forward_gemma4_layer_diff(model, _ld, h_in, _pli, (k_sh, v_sh), _m)
                    return ho

                h = nn.utils.checkpoint(layer_mod, _run_shared)(h, k_in, v_in)
                kv_cache[idx] = prev_kv
        else:
            h, kv_pair = _forward_gemma4_layer_diff(model, ld, h, pli_i, prev_kv, mask)
            kv_cache[idx] = kv_pair

    h_ans = mx.fast.rms_norm(h[0, int(ans_start) :, :], model.norm_w, float(model.eps))
    n_ans = int(h_ans.shape[0])
    if n_ans == 0:
        return mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32

    use_kl = teacher_topk_ids is not None and teacher_topk_probs is not None and token_kl_weights is not None
    use_ce = token_ce_weights is not None
    if not use_kl and not use_ce:
        return mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32

    from fast_shared.chunked_head import chunked_ce_loss, chunked_forward_kl_loss

    raw_cap = float(getattr(model, "softcap", 0.0) or 0.0)
    eff_cap = raw_cap if raw_cap > 0.0 else None
    inv_n = mx.array(1.0 / float(n_ans), dtype=mx.float32)  # guard: allow-fp32

    if use_kl and use_ce:
        assert teacher_topk_ids is not None and teacher_topk_probs is not None
        assert token_kl_weights is not None and token_ce_weights is not None
        w_kl = token_kl_weights.astype(mx.float32) * inv_n  # guard: allow-fp32
        w_ce = token_ce_weights.astype(mx.float32) * inv_n  # guard: allow-fp32
        ids_all = mx.concatenate([teacher_topk_ids.astype(mx.int32), targets[:, None].astype(mx.int32)], axis=-1)
        probs_all = mx.concatenate(
            [teacher_topk_probs.astype(mx.float32) * w_kl[:, None], w_ce[:, None]],  # guard: allow-fp32
            axis=-1,
        )
        return chunked_forward_kl_loss(
            model.lm_head,
            h_ans,
            topk_ids=ids_all,
            topk_probs=probs_all,
            softcap=eff_cap,
            reduction="sum",
            include_teacher_entropy=False,
            renormalize_topk=False,
            chunk_size=int(chunk_size),
        )

    if use_kl:
        assert teacher_topk_ids is not None and teacher_topk_probs is not None and token_kl_weights is not None
        return chunked_forward_kl_loss(
            model.lm_head,
            h_ans,
            topk_ids=teacher_topk_ids,
            topk_probs=teacher_topk_probs,
            softcap=eff_cap,
            token_weights=token_kl_weights.astype(mx.float32) * inv_n,  # guard: allow-fp32
            reduction="sum",
            include_teacher_entropy=False,
            renormalize_topk=False,
            chunk_size=int(chunk_size),
        )

    assert token_ce_weights is not None
    return chunked_ce_loss(
        model.lm_head,
        h_ans,
        targets,
        softcap=eff_cap,
        token_weights=token_ce_weights.astype(mx.float32) * inv_n,  # guard: allow-fp32
        reduction="sum",
        chunk_size=int(chunk_size),
    )


@dataclass
class PlaybookCompileResult:
    """Outputs and audit receipts from `compile_playbook_adapter(...)`."""

    bundle: PlaybookAdapterBundle
    gate: PlaybookAdapterRuntimeGate
    config: PlaybookCompileConfig
    metrics: dict[str, Any] = field(default_factory=dict)
    adapter_path: Path | None = None


def compile_playbook_adapter(
    model: Any,
    *,
    playbook_records: Sequence[Mapping[str, Any]],
    clean_replay_records: Sequence[Mapping[str, Any]],
    config: PlaybookCompileConfig | None = None,
    output_dir: str | Path | None = None,
    ood_guard: Any | None = None,
    ood_eval_fn: Callable[[int], float] | None = None,
) -> PlaybookCompileResult:
    """Compile a domain playbook into a scoped KV-shared nullspace-projected `r=16` adapter.

    Each entry in `playbook_records` must contain:
      - `"s_full"`: student token IDs `[prompt + answer]` (ZERO rubric tokens!)
      - `"s_plen"`: student prompt length
      - Optional `"topk_ids"` / `"topk_probs"` (or `"t_full"` + `"t_plen"` for automatic RoDeL
        in-context teacher top-K extraction); falls back cleanly to verified CE if omitted.

    Each entry in `clean_replay_records` must contain:
      - `"s_full"`: clean general-domain token IDs `[prompt + answer]`
      - `"s_plen"`: clean prompt length
      - Optional `"topk_ids"` / `"topk_probs"` (auto-extracted from frozen base model if omitted).
    """
    cfg = config if config is not None else PlaybookCompileConfig()
    if not playbook_records:
        raise ValueError("playbook_records must be non-empty")
    if not clean_replay_records:
        raise ValueError(
            "clean_replay_records must be non-empty (required for per-module P_perp calibration and KL replay)"
        )

    t0 = time.perf_counter()

    # 1. Prepare teacher top-K distributions on frozen base model before attaching LoRA
    prep_playbook: list[dict[str, Any]] = []
    for rec in playbook_records:
        s_full = [int(t) for t in rec["s_full"]]
        s_plen = int(rec["s_plen"])
        n_a = len(s_full) - s_plen
        if n_a <= 0:
            raise ValueError(f"Playbook record has empty answer span: len={len(s_full)}, s_plen={s_plen}")
        if "topk_ids" in rec and "topk_probs" in rec and rec["topk_ids"] is not None:
            topk_ids = np.asarray(rec["topk_ids"], dtype=np.int32)
            topk_probs = np.asarray(rec["topk_probs"], dtype=np.float32)
        elif "t_full" in rec and "t_plen" in rec:
            t_info = extract_teacher_topk_logits(
                model, rec["t_full"], int(rec["t_plen"]), top_k=cfg.top_k, chunk_size=cfg.chunk_size
            )
            topk_ids = t_info["topk_ids"]
            topk_probs = t_info["topk_probs"]
        else:
            topk_ids = None
            topk_probs = None

        if "tok_kl_w" in rec and "tok_ce_w" in rec:
            kl_w = np.asarray(rec["tok_kl_w"], dtype=np.float32)
            ce_w = np.asarray(rec["tok_ce_w"], dtype=np.float32)
        elif topk_ids is not None:
            y_gold = np.asarray(s_full[s_plen:], dtype=np.int32)
            agree = (topk_ids[:, 0] == y_gold).astype(np.float32)
            kl_w = np.where(agree > 0.5, 0.75, 0.20).astype(np.float32)
            ce_w = np.where(agree > 0.5, 0.25, 0.80).astype(np.float32)
        else:
            kl_w = None
            ce_w = np.ones((n_a,), dtype=np.float32)

        prep_playbook.append(
            {
                "s_full": s_full,
                "s_plen": s_plen,
                "topk_ids": topk_ids,
                "topk_probs": topk_probs,
                "tok_kl_w": kl_w,
                "tok_ce_w": ce_w,
                "is_replay": False,
            }
        )

    prep_clean: list[dict[str, Any]] = []
    for rec in clean_replay_records:
        s_full = [int(t) for t in rec["s_full"]]
        s_plen = int(rec["s_plen"])
        n_a = len(s_full) - s_plen
        if n_a <= 0:
            raise ValueError(f"Clean replay record has empty answer span: len={len(s_full)}, s_plen={s_plen}")
        if "topk_ids" in rec and "topk_probs" in rec and rec["topk_ids"] is not None:
            topk_ids = np.asarray(rec["topk_ids"], dtype=np.int32)
            topk_probs = np.asarray(rec["topk_probs"], dtype=np.float32)
        else:
            r_info = extract_teacher_topk_logits(
                model, s_full, s_plen, top_k=cfg.top_k, chunk_size=cfg.chunk_size
            )
            topk_ids = r_info["topk_ids"]
            topk_probs = r_info["topk_probs"]
        prep_clean.append(
            {
                "s_full": s_full,
                "s_plen": s_plen,
                "topk_ids": topk_ids,
                "topk_probs": topk_probs,
                "tok_kl_w": np.full((n_a,), float(cfg.replay_loss_weight), dtype=np.float32),
                "tok_ce_w": None,
                "is_replay": True,
            }
        )

    # 2. Attach scoped KV-shared PlaybookAdapterBundle & calibrate per-module FP64 P_perp
    bundle = PlaybookAdapterBundle(model, config=cfg)
    p_perp_mx, u_k_np, cal_summary = _collect_per_module_projectors_from_model(
        model, bundle, [r["s_full"] for r in prep_clean], config=cfg
    )
    leak_init = bundle.measure_all_nullspace_leaks(u_k_np)
    if leak_init["max_rel_frob_leak"] > cfg.max_nullspace_leak:
        raise RuntimeError(
            f"Initial nullspace leak {leak_init['max_rel_frob_leak']:.3e} exceeds limit {cfg.max_nullspace_leak:.3e}"
        )

    # 3. Balanced Context Distillation Training Loop with CompiledOptimizerStep(compiled=False)
    bundle.set_enabled(True)
    bundle.train()
    opt = optim.AdamW(learning_rate=float(cfg.lr), weight_decay=float(cfg.weight_decay))
    # Mandatory lora_accel.py:170 guard: compiled=False prevents cosine LR mutation stalls on MLX 0.32.x
    stepper = CompiledOptimizerStep(opt, bundle, max_grad_norm=float(cfg.max_grad_norm), compiled=False)

    n_replay_per_step = max(1, int(round(float(cfg.grad_accum) * float(cfg.replay_ratio)))) if cfg.replay_ratio > 0 else 0
    n_pb_per_step = max(1, int(cfg.grad_accum) - n_replay_per_step)
    steps_per_epoch = math.ceil(len(prep_playbook) / float(n_pb_per_step))
    total_steps = int(cfg.epochs) * steps_per_epoch

    def _get_lr(step_i: int) -> float:
        if step_i < int(cfg.warmup_steps):
            return float(cfg.lr) * float(step_i + 1) / float(max(1, cfg.warmup_steps))
        prog = float(step_i - int(cfg.warmup_steps)) / float(max(1, total_steps - int(cfg.warmup_steps)))
        return float(cfg.min_lr) + 0.5 * (float(cfg.lr) - float(cfg.min_lr)) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def _rec_loss(
        bd: PlaybookAdapterBundle,
        h_pre: mx.array,
        pli: mx.array | None,
        kvs: list[tuple[mx.array, mx.array] | None],
        fm: Any,
        sm: Any,
        ans_start: int,
        tgt: mx.array,
        t_ids: mx.array | None,
        t_probs: mx.array | None,
        kl_w: mx.array | None,
        ce_w: mx.array | None,
    ) -> mx.array:
        return _compute_distill_loss(
            bd,
            model,
            h_pre,
            pli,
            kvs,
            fm,
            sm,
            ans_start=ans_start,
            targets=tgt,
            teacher_topk_ids=t_ids,
            teacher_topk_probs=t_probs,
            token_kl_weights=kl_w,
            token_ce_weights=ce_w,
            use_ckpt=cfg.use_grad_checkpoint,
            chunk_size=cfg.chunk_size,
        )

    vg_fn = nn.value_and_grad(bundle, _rec_loss)
    rng = random.Random(int(cfg.seed))
    opt_step = 0
    pb_losses: list[float] = []
    rp_losses: list[float] = []
    last_clamp: dict[str, Any] = {}
    n_mods = len(bundle.overlays)

    for _ep in range(1, int(cfg.epochs) + 1):
        perm_pb = list(prep_playbook)
        rng.shuffle(perm_pb)
        perm_rp = list(prep_clean)
        rng.shuffle(perm_rp)
        rp_cur = 0

        for grp_i in range(0, len(perm_pb), n_pb_per_step):
            pb_chunk = perm_pb[grp_i : grp_i + n_pb_per_step]
            rp_chunk: list[dict[str, Any]] = []
            for _ in range(n_replay_per_step):
                rp_chunk.append(perm_rp[rp_cur % len(perm_rp)])
                rp_cur += 1
                if rp_cur % len(perm_rp) == 0:
                    rng.shuffle(perm_rp)
            step_batch = pb_chunk + rp_chunk

            acc_grads: Any = None
            for rec in step_batch:
                inp = mx.array([rec["s_full"][:-1]], dtype=mx.int32)
                tgt = mx.array(rec["s_full"][rec["s_plen"] :], dtype=mx.int32)
                t_ids = mx.array(rec["topk_ids"], dtype=mx.int32) if rec["topk_ids"] is not None else None
                t_probs = mx.array(rec["topk_probs"], dtype=mx.float32) if rec["topk_probs"] is not None else None  # guard: allow-fp32
                kl_w = mx.array(rec["tok_kl_w"], dtype=mx.float32) if rec["tok_kl_w"] is not None else None  # guard: allow-fp32
                ce_w = mx.array(rec["tok_ce_w"], dtype=mx.float32) if rec["tok_ce_w"] is not None else None  # guard: allow-fp32

                h_pre, pli, kvs, fm, sm = _run_frozen_prefix(model, inp, bundle.first_lora_layer)
                mx.eval(h_pre)
                lv, gv = vg_fn(
                    bundle, h_pre, pli, kvs, fm, sm, int(rec["s_plen"]) - 1, tgt, t_ids, t_probs, kl_w, ce_w
                )
                acc_grads = stepper.accumulate(acc_grads, gv)
                mx.eval(lv, acc_grads)
                l_val = float(lv.item())
                if rec["is_replay"]:
                    rp_losses.append(l_val / max(float(cfg.replay_loss_weight), 1e-8))
                else:
                    pb_losses.append(l_val)
                del h_pre, pli, kvs, fm, sm, gv, lv

            acc_grads, n_gp = _project_bundle_grads_nullspace(acc_grads, p_perp_mx)
            if opt_step == 0 and n_gp != n_mods:
                raise RuntimeError(f"Expected {n_mods} nullspace-projected grads, got {n_gp}")
            cur_lr = _get_lr(opt_step)
            gnorm = stepper.step(bundle, acc_grads, lr=cur_lr, accum_divisor=len(step_batch))
            mx.eval(bundle.trainable_parameters(), opt.state, gnorm)
            bundle.project_all_weights_nullspace(p_perp_mx)
            last_clamp = bundle.clamp_all_norms(max_ratio=cfg.max_delta_rms_ratio)
            opt_step += 1
            del acc_grads

            if ood_guard is not None:
                cur_anchor = rp_losses[-1] if rp_losses else None
                cur_ood = float(ood_eval_fn(opt_step)) if callable(ood_eval_fn) else None
                dec = ood_guard.check_step(opt_step, ood_score=cur_ood, anchor_loss=cur_anchor)
                if dec.should_abort:
                    ood_aborted_reason = dec.reason
                    break
        if locals().get("ood_aborted_reason") is not None:
            break

    bundle.eval()
    leak_final = bundle.measure_all_nullspace_leaks(u_k_np)
    if leak_final["max_rel_frob_leak"] > cfg.max_nullspace_leak:
        raise RuntimeError(
            f"Final nullspace leak {leak_final['max_rel_frob_leak']:.3e} exceeds limit {cfg.max_nullspace_leak:.3e}"
        )

    metrics: dict[str, Any] = {
        "playbook_id": cfg.playbook_id,
        "adapted_layers": list(bundle.adapted_layers),
        "kv_storing_layers_modified": 0 if cfg.layers_only_kv_shared else max(0, int(getattr(model, "first_kv_shared", 0)) - bundle.first_lora_layer),
        "n_modules": n_mods,
        "trainable_params": bundle.count_trainable_params(),
        "total_opt_steps": opt_step,
        "playbook_loss_first": round(pb_losses[0], 5) if pb_losses else 0.0,
        "playbook_loss_last": round(pb_losses[-1], 5) if pb_losses else 0.0,
        "replay_loss_mean": round(float(np.mean(rp_losses)), 5) if rp_losses else 0.0,
        "calibration": cal_summary,
        "nullspace_leak_init": leak_init,
        "nullspace_leak_final": leak_final,
        "final_norm_clamp": last_clamp,
        "ood_aborted": locals().get("ood_aborted_reason") is not None,
        "ood_abort_reason": locals().get("ood_aborted_reason"),
        "compile_wall_sec": round(time.perf_counter() - t0, 3),
    }

    adapter_path: Path | None = None
    if output_dir is not None:
        out_path = Path(output_dir) / f"playbook_{cfg.playbook_id}.safetensors"
        adapter_path = bundle.save_adapter(out_path, metadata=metrics)

    gate = PlaybookAdapterRuntimeGate(model, bundle, loaded_playbook_id=cfg.playbook_id)
    del p_perp_mx, u_k_np, opt, stepper
    gc.collect()
    return PlaybookCompileResult(
        bundle=bundle,
        gate=gate,
        config=cfg,
        metrics=metrics,
        adapter_path=adapter_path,
    )


def load_playbook_runtime_gate(
    model: Any,
    adapter_path: str | Path,
    *,
    playbook_id: str | None = None,
) -> PlaybookAdapterRuntimeGate:
    """Load a persisted `playbook_*.safetensors` + `.meta.json` into a safe `PlaybookAdapterRuntimeGate` (`fs-bdfx`)."""
    src = Path(adapter_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Playbook adapter file not found: {src}")
    meta_path = src.with_suffix(".meta.json")
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    eff_id = str(playbook_id or meta.get("playbook_id") or src.stem)
    cfg = PlaybookCompileConfig(
        playbook_id=eff_id,
        rank=int(meta.get("rank", 16)),
        scale=float(meta.get("scale", 1.0)),
        target_keys=tuple(meta.get("target_keys") or DEFAULT_KV_SHARED_TARGET_KEYS),
        layers_only_kv_shared=bool(meta.get("layers_only_kv_shared", True)),
        max_delta_rms_ratio=float(meta.get("max_delta_rms_ratio", 0.15)),
    )
    bundle = PlaybookAdapterBundle(model, config=cfg)
    bundle.load_adapter(src)
    return PlaybookAdapterRuntimeGate(model, bundle, loaded_playbook_id=eff_id)
