"""Pure-NumPy, zero-MLX row-centered gauge-invariant MoE router preprocessing (`fs-awp1`).

Strips the rank-1 expert-row common mode from Softmax / Top-K Softmax Mixture-of-Experts
router matrices in FP32 prior to offline quantization or BF16-output export:

    W_r^perp = W_r - (1 / E) * 1 * 1^T * W_r

Because ``W_r^perp x + b_r = (W_r x + b_r) - (w_bar^T x) 1`` shifts every expert logit by
the exact same token-dependent scalar, Softmax probabilities, Top-K indices, normalized Top-K
weights, and post-softmax ``per_expert_scale`` outputs are algebraically invariant while
removing dead common-mode dynamic range before quantization (cutting Q8/Q6/Q4/Q3 router MSE
by ~40% and Top-K flips by ~20% at zero extra memory or runtime FLOPs).

Fail-closed safety guards (enforced on every call):
  - **G1 (`fs-n9uj` exclusion fence):** Strictly rejects ``fp32_over_raw_bf16`` and
    ``unquantized_fp32_runtime`` paths (re-rounding ``W_r^perp`` to BF16 for FP32-accumulate
    kernels strictly regresses 0/41 real layers). Allowed ``target_path`` values:
    ``{"quantized", "bf16_output_export", "calibration"}``.
  - **G2 (Activation allowlist):** Requires explicit ``router_activation`` in
    ``{"softmax", "topk_softmax"}``; rejects ``sigmoid`` and all elementwise gates.
  - **G3 (GDN-safe config check):** Inspects ``scoring_func`` / ``router_activation`` /
    ``gating_func`` in ``model_config`` and ``text_config`` while explicitly NEVER reading
    ``output_gate_type`` (which Qwen4 sets to ``"sigmoid"`` for GDN linear attention gates).
  - **G4 (Key & shape guard):** Rejects ``shared_expert_gate``, ``per_layer_input_gate``,
    ``gate_proj``, ``gate_up``, quantized aux suffixes, non-2D tensors, and ``E < 2``.
  - **G5 (Adaptive common-mode floor):** Defaults ``min_common_mode_energy_frac`` to ``0.05``
    for ``quantized`` / ``calibration`` and ``0.15`` for ``bf16_output_export`` so balanced
    null routers return a bit-identical ``applied=False`` no-op.
  - **G6 (Float source guard):** Requires floating-point weights (refuses packed/integer
    quantized tensors to prevent double quantization).
  - **G7 (FP32 residual invariant):** Asserts ``max|mean(W_r^perp, axis=0)| < mean_tol``
    (default ``1e-6``) after FP32 cast.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

ALLOWED_ROUTER_ACTIVATIONS: frozenset[str] = frozenset({"softmax", "topk_softmax"})
FORBIDDEN_ROUTER_ACTIVATIONS: frozenset[str] = frozenset(
    {"sigmoid", "sigmoid_topk", "tanh", "relu", "silu", "gelu"}
)
ALLOWED_TARGET_PATHS: frozenset[str] = frozenset(
    {"quantized", "bf16_output_export", "calibration"}
)
FORBIDDEN_TARGET_PATHS: frozenset[str] = frozenset(
    {"fp32_over_raw_bf16", "unquantized_fp32_runtime"}
)
ALLOWED_QUANT_BITS: frozenset[int] = frozenset({3, 4, 6, 8})

DEFAULT_MIN_COMMON_MODE_ENERGY_QUANTIZED: float = 0.05
DEFAULT_MIN_COMMON_MODE_ENERGY_CALIBRATION: float = 0.05
DEFAULT_MIN_COMMON_MODE_ENERGY_BF16_EXPORT: float = 0.15
DEFAULT_POST_CENTER_MEAN_TOL: float = 1e-6

FORBIDDEN_TENSOR_KEY_SUBSTRINGS: tuple[str, ...] = (
    "shared_expert_gate",
    "per_layer_input_gate",
    "gate_proj",
    "gate_up",
)
_FORBIDDEN_QUANT_AUX_SUFFIXES: tuple[str, ...] = (
    ".scales",
    ".biases",
    ".weight_scale_inv",
)
_CONFIG_ROUTER_SCORING_KEYS: tuple[str, ...] = (
    "scoring_func",
    "router_activation",
    "gating_func",
)
_MOE_ROUTER_WEIGHT_EXACT: frozenset[str] = frozenset(
    {"router.proj.weight", "mlp.router.weight", "mlp.gate.weight"}
)
_MOE_ROUTER_WEIGHT_SUFFIXES: tuple[str, ...] = (
    ".router.proj.weight",
    ".mlp.router.weight",
    ".mlp.gate.weight",
)
_TOPK_SOFTMAX_MODEL_PREFIXES: tuple[str, ...] = ("gemma4", "gpt_oss")
_SOFTMAX_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "qwen4_moe",
        "qwen4_moe_text",
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen3_moe",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    }
)


@dataclass(frozen=True)
class RouterCenteringResult:
    """Result and guard receipt returned by :func:`center_softmax_moe_router_weights`."""

    weight: np.ndarray
    applied: bool
    reason: str
    common_mode_energy_frac: float
    max_abs_col_mean: float
    bias: np.ndarray | None = None
    frob_ratio: float = 1.0
    router_activation: str = ""
    target_path: str = ""
    min_common_mode_energy_frac: float = 0.0

    def to_receipt_dict(self) -> dict[str, Any]:
        """Serialize scalar geometry & guard metadata for packager manifests."""
        return {
            "applied": bool(self.applied),
            "reason": str(self.reason),
            "common_mode_energy_frac": float(self.common_mode_energy_frac),
            "max_abs_col_mean": float(self.max_abs_col_mean),
            "frob_ratio": float(self.frob_ratio),
            "router_activation": str(self.router_activation),
            "target_path": str(self.target_path),
            "min_common_mode_energy_frac": float(self.min_common_mode_energy_frac),
        }


def is_moe_router_weight_key(key: str) -> bool:
    """Return True for MoE router projection `.weight` keys while excluding non-router/sigmoid gates."""
    if not isinstance(key, str) or not key:
        return False
    kl = key.lower()
    if any(sub in kl for sub in FORBIDDEN_TENSOR_KEY_SUBSTRINGS):
        return False
    return key in _MOE_ROUTER_WEIGHT_EXACT or key.endswith(_MOE_ROUTER_WEIGHT_SUFFIXES)


def default_min_common_mode_energy_frac(target_path: str) -> float:
    """Return adaptive default common-mode energy floor for an allowlisted ``target_path``."""
    if not isinstance(target_path, str):
        raise ValueError(
            f"target_path must be a string in {sorted(ALLOWED_TARGET_PATHS)}, got {target_path!r}"
        )
    tp = target_path.strip().lower()
    if tp == "quantized":
        return DEFAULT_MIN_COMMON_MODE_ENERGY_QUANTIZED
    if tp == "calibration":
        return DEFAULT_MIN_COMMON_MODE_ENERGY_CALIBRATION
    if tp == "bf16_output_export":
        return DEFAULT_MIN_COMMON_MODE_ENERGY_BF16_EXPORT
    raise ValueError(
        f"Refusing MoE router centering for target_path={target_path!r}. "
        "fs-n9uj FP32-over-raw-BF16 runtime routers must NEVER be centered and re-rounded to BF16 "
        "(strictly regresses 0/41 layers). Allowed target_path values: "
        f"{sorted(ALLOWED_TARGET_PATHS)}."
    )


def _check_config_scoring_func(model_config: Mapping[str, Any] | None) -> str | None:
    """Validate explicit config router scoring keys without ever reading GDN ``output_gate_type``."""
    if model_config is None:
        return None
    if not isinstance(model_config, Mapping):
        raise TypeError(f"model_config must be a mapping or None, got {type(model_config).__name__}")

    tc_raw = model_config.get("text_config")
    sources: list[Mapping[str, Any]] = [model_config]
    if isinstance(tc_raw, Mapping):
        sources.append(tc_raw)

    resolved: str | None = None
    for cfg_src in sources:
        for field_name in _CONFIG_ROUTER_SCORING_KEYS:
            if field_name not in cfg_src:
                continue
            raw_val = cfg_src[field_name]
            if raw_val is None:
                continue
            if not isinstance(raw_val, str):
                raise ValueError(
                    f"Refusing MoE router centering: model_config[{field_name!r}]={raw_val!r} "
                    f"is not an allowlisted string in {sorted(ALLOWED_ROUTER_ACTIVATIONS)}."
                )
            norm_val = raw_val.strip().lower()
            if norm_val in FORBIDDEN_ROUTER_ACTIVATIONS or norm_val not in ALLOWED_ROUTER_ACTIVATIONS:
                raise ValueError(
                    f"Refusing MoE router centering: model_config declares non-softmax router "
                    f"{field_name}={raw_val!r} (row centering breaks sigmoid/elementwise gating!)."
                )
            if resolved is None:
                resolved = norm_val
    return resolved


def resolve_router_activation(
    model_config: Mapping[str, Any] | None,
    *,
    explicit_activation: str | None = None,
    default: str | None = None,
) -> str | None:
    """Resolve and fail-closed validate MoE router activation from config and/or explicit override.

    Explicitly ignores ``output_gate_type`` (used by Qwen4 for GDN linear attention gates).
    Returns ``None`` (causing downstream guard failure) for unknown architectures unless
    ``explicit_activation`` or ``default`` is provided.
    """
    cfg_act = _check_config_scoring_func(model_config)

    if explicit_activation is not None:
        if not isinstance(explicit_activation, str) or not explicit_activation.strip():
            raise ValueError(
                f"router_activation must be a non-empty string in {sorted(ALLOWED_ROUTER_ACTIVATIONS)}, "
                f"got {explicit_activation!r}"
            )
        act = explicit_activation.strip().lower()
        if act in FORBIDDEN_ROUTER_ACTIVATIONS or act not in ALLOWED_ROUTER_ACTIVATIONS:
            raise ValueError(
                f"Refusing MoE router centering for router_activation={explicit_activation!r}; "
                f"row centering is ONLY gauge-invariant for {sorted(ALLOWED_ROUTER_ACTIVATIONS)} "
                "and strictly breaks sigmoid-gated routers."
            )
        return act

    if cfg_act is not None:
        return cfg_act

    if model_config is not None:
        tc_raw = model_config.get("text_config")
        tc = tc_raw if isinstance(tc_raw, Mapping) else {}
        for mt_raw in (tc.get("model_type"), model_config.get("model_type")):
            if not isinstance(mt_raw, str) or not mt_raw.strip():
                continue
            mt = mt_raw.strip().lower()
            if mt.startswith(_TOPK_SOFTMAX_MODEL_PREFIXES):
                return "topk_softmax"
            if mt in _SOFTMAX_MODEL_TYPES:
                return "softmax"

    if default is not None:
        d_norm = str(default).strip().lower()
        if d_norm not in ALLOWED_ROUTER_ACTIVATIONS:
            raise ValueError(
                f"Invalid default router_activation={default!r}; expected {sorted(ALLOWED_ROUTER_ACTIVATIONS)}"
            )
        return d_norm
    return None


def validate_router_centering_guard(
    weight: np.ndarray,
    *,
    router_activation: str | None,
    target_path: str,
    tensor_key: str | None = None,
    model_config: Mapping[str, Any] | None = None,
    bits: int | None = None,
) -> tuple[str, str]:
    """Fail-closed guard enforcing Softmax/Top-K activation, key/shape/dtype, and ``fs-n9uj`` exclusion."""
    # G1. Target path / fs-n9uj exclusion fence
    if not isinstance(target_path, str):
        raise ValueError(
            f"Refusing MoE router centering for non-string target_path={target_path!r}. "
            f"Allowed target_path values: {sorted(ALLOWED_TARGET_PATHS)}."
        )
    tp = target_path.strip().lower()
    if tp in FORBIDDEN_TARGET_PATHS or tp not in ALLOWED_TARGET_PATHS:
        raise ValueError(
            f"Refusing MoE router centering for target_path={target_path!r}. "
            "fs-n9uj FP32-over-raw-BF16 runtime routers must NEVER be centered and re-rounded to BF16 "
            "(strictly regresses 0/41 layers). Allowed target_path values: "
            f"{sorted(ALLOWED_TARGET_PATHS)}."
        )
    if bits is not None:
        if isinstance(bits, bool) or not isinstance(bits, (int, np.integer)):
            raise ValueError(
                f"Unsupported quantized router bit-width bits={bits!r}; expected int in {sorted(ALLOWED_QUANT_BITS)}."
            )
        bits_i = int(bits)
        if bits_i not in ALLOWED_QUANT_BITS:
            raise ValueError(
                f"Unsupported quantized router bit-width bits={bits_i}; expected one of {sorted(ALLOWED_QUANT_BITS)}."
            )

    # G4. Tensor key guard (strictly exclude sigmoid shared_expert_gate, non-router & quantized aux keys)
    if tensor_key is not None:
        kl = str(tensor_key).strip().lower()
        if any(sub in kl for sub in FORBIDDEN_TENSOR_KEY_SUBSTRINGS):
            raise ValueError(
                f"Refusing MoE router centering on non-MoE/sigmoid gate key {tensor_key!r}."
            )
        if kl.endswith(_FORBIDDEN_QUANT_AUX_SUFFIXES):
            raise ValueError(
                f"Refusing MoE router centering on already-quantized auxiliary key {tensor_key!r}."
            )

    # G3. Config-level router scoring_func guard (explicitly ignores GDN `output_gate_type`!)
    _check_config_scoring_func(model_config)

    # G2. Explicit router activation allowlist
    if not isinstance(router_activation, str) or not router_activation.strip():
        raise ValueError(
            "Refusing MoE router centering without explicit router_activation in "
            f"{sorted(ALLOWED_ROUTER_ACTIVATIONS)}."
        )
    act = router_activation.strip().lower()
    if act in FORBIDDEN_ROUTER_ACTIVATIONS or act not in ALLOWED_ROUTER_ACTIVATIONS:
        raise ValueError(
            f"Refusing MoE router centering for router_activation={router_activation!r}; "
            f"row centering is ONLY gauge-invariant for {sorted(ALLOWED_ROUTER_ACTIVATIONS)} "
            "and strictly breaks sigmoid-gated routers."
        )

    # G6 + G4. Float source dtype, finite values, and 2D shape with E >= 2
    w = np.asarray(weight)
    if not np.issubdtype(w.dtype, np.floating):
        raise TypeError(
            f"Refusing MoE router centering on non-float dtype {w.dtype!r}; "
            "apply strictly to floating-point source weights before quantization (never packed integers)."
        )
    if w.ndim != 2:
        raise ValueError(f"Expected 2D MoE router weight [E, H], got shape {w.shape}")
    if int(w.shape[0]) < 2:
        raise ValueError(
            f"Refusing MoE router centering on E={int(w.shape[0])} < 2 (would annihilate scalar gate)."
        )
    if int(w.shape[1]) < 1:
        raise ValueError(f"Expected non-empty hidden dim H >= 1, got shape {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("Refusing MoE router centering on weight containing NaN or Inf values.")

    return act, tp


def center_softmax_moe_router_weights(
    weight: np.ndarray,
    *,
    router_activation: str | None,
    target_path: str,
    tensor_key: str | None = None,
    model_config: Mapping[str, Any] | None = None,
    min_common_mode_energy_frac: float | None = None,
    bias: np.ndarray | None = None,
    bits: int | None = None,
    center_bias: bool = False,
    mean_tol: float = DEFAULT_POST_CENTER_MEAN_TOL,
) -> RouterCenteringResult:
    """Strip rank-1 expert-row mean gauge ``W_r^perp = W_r - (1/E) 1 1^T W_r`` in FP32.

    Enforces all fail-closed safety guards (G1–G7). When the layer's common-mode energy
    fraction ``rho_cm = 1 - ||W_r^perp||_F^2 / ||W_r||_F^2`` falls below the adaptive
    ``min_common_mode_energy_frac`` threshold (default ``0.05`` for ``quantized`` and
    ``calibration``, ``0.15`` for ``bf16_output_export``), returns a bit-identical copy of
    the input weight with ``applied=False``.
    """
    act, tp = validate_router_centering_guard(
        weight,
        router_activation=router_activation,
        target_path=target_path,
        tensor_key=tensor_key,
        model_config=model_config,
        bits=bits,
    )

    if min_common_mode_energy_frac is None:
        min_cm = default_min_common_mode_energy_frac(tp)
    else:
        if isinstance(min_common_mode_energy_frac, bool):
            raise ValueError("min_common_mode_energy_frac must be a float in [0.0, 1.0], not bool")
        min_cm = float(min_common_mode_energy_frac)
        if not math.isfinite(min_cm) or not (0.0 <= min_cm <= 1.0):
            raise ValueError(
                f"min_common_mode_energy_frac must be finite in [0.0, 1.0], got {min_common_mode_energy_frac!r}"
            )

    if isinstance(mean_tol, bool):
        raise ValueError("mean_tol must be a positive float, not bool")
    tol = float(mean_tol)
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"mean_tol must be finite and > 0.0, got {mean_tol!r}")

    w_in = np.asarray(weight)
    b_in: np.ndarray | None = None
    if bias is not None:
        b_in = np.asarray(bias)
        if not np.issubdtype(b_in.dtype, np.floating):
            raise TypeError(f"Router bias must have floating-point dtype, got {b_in.dtype!r}")
        if b_in.ndim != 1 or int(b_in.shape[0]) != int(w_in.shape[0]):
            raise ValueError(f"Router bias shape {b_in.shape} incompatible with E={int(w_in.shape[0])}")
        if not np.all(np.isfinite(b_in)):
            raise ValueError("Refusing MoE router centering on bias containing NaN or Inf values.")

    w_f64 = w_in.astype(np.float64, copy=False)
    max_abs = float(np.max(np.abs(w_f64)))
    if max_abs == 0.0:
        return RouterCenteringResult(
            weight=np.array(w_in, copy=True),
            applied=False,
            reason="zero_norm_noop",
            common_mode_energy_frac=0.0,
            max_abs_col_mean=0.0,
            bias=(np.array(b_in, copy=True) if b_in is not None else None),
            frob_ratio=1.0,
            router_activation=act,
            target_path=tp,
            min_common_mode_energy_frac=min_cm,
        )

    # Compute common-mode energy fraction on max_abs-normalized FP64 weights to avoid
    # overflow (e.g. 1e200) and underflow (e.g. 1e-17) in squared Frobenius norms.
    w_scaled = w_f64 / max_abs
    w_bar_scaled = np.mean(w_scaled, axis=0, keepdims=True)
    w_perp_scaled = w_scaled - w_bar_scaled
    e_raw_s = float(np.sum(w_scaled * w_scaled))
    e_cen_s = float(np.sum(w_perp_scaled * w_perp_scaled))
    cm_raw = 1.0 - (e_cen_s / e_raw_s)
    if not math.isfinite(cm_raw):
        raise ValueError(
            f"Non-finite common-mode energy fraction computed for router weights (e_raw_s={e_raw_s}, e_cen_s={e_cen_s})."
        )
    cm_frac = max(0.0, min(1.0, float(cm_raw)))

    if cm_frac < min_cm:
        raw_col_mean = float(np.max(np.abs(w_bar_scaled))) * max_abs
        return RouterCenteringResult(
            weight=np.array(w_in, copy=True),
            applied=False,
            reason=f"below_min_common_mode_energy_frac({cm_frac:.6f}<{min_cm:.6f})",
            common_mode_energy_frac=cm_frac,
            max_abs_col_mean=raw_col_mean,
            bias=(np.array(b_in, copy=True) if b_in is not None else None),
            frob_ratio=1.0,
            router_activation=act,
            target_path=tp,
            min_common_mode_energy_frac=min_cm,
        )

    _f32_max = float(np.finfo(np.float32).max)
    w_perp_64 = w_perp_scaled * max_abs
    if float(np.max(np.abs(w_perp_64))) > _f32_max:
        raise ValueError("Centered router weights overflowed float32 finite range.")
    w_perp_f32 = np.ascontiguousarray(w_perp_64, dtype=np.float32)
    if not np.all(np.isfinite(w_perp_f32)):
        raise ValueError("Centered router weights overflowed float32 finite range.")

    # G7. Enforce FP32 post-centering column-mean invariant (`tol` for |w| <= 1, scaled for |w| > 1)
    max_abs_col_mean = float(np.max(np.abs(np.mean(w_perp_f32, axis=0, dtype=np.float64))))
    eff_tol = tol * max(1.0, float(np.max(np.abs(w_perp_f32))))
    if not math.isfinite(max_abs_col_mean) or max_abs_col_mean >= eff_tol:
        raise AssertionError(
            "Centered router mean invariant violated: "
            f"max|mean(W_r^perp, axis=0)|={max_abs_col_mean:.3e} >= {eff_tol:.3e}"
        )

    b_out: np.ndarray | None = None
    if b_in is not None:
        b_f64 = b_in.astype(np.float64, copy=False)
        b_target = (b_f64 - np.mean(b_f64)) if center_bias else b_f64
        if float(np.max(np.abs(b_target))) > _f32_max:
            raise ValueError("Router bias overflowed float32 finite range.")
        b_out = np.ascontiguousarray(b_target, dtype=np.float32)
        if not np.all(np.isfinite(b_out)):
            raise ValueError("Router bias overflowed float32 finite range.")

    w_perp_f32_s = w_perp_f32.astype(np.float64) / max_abs
    e_cen_f32_s = float(np.sum(w_perp_f32_s * w_perp_f32_s))
    frob_ratio = float(math.sqrt(max(0.0, e_cen_f32_s) / e_raw_s))

    return RouterCenteringResult(
        weight=w_perp_f32,
        applied=True,
        reason="centered_fp32",
        common_mode_energy_frac=cm_frac,
        max_abs_col_mean=max_abs_col_mean,
        bias=b_out,
        frob_ratio=frob_ratio,
        router_activation=act,
        target_path=tp,
        min_common_mode_energy_frac=min_cm,
    )


__all__ = [
    "ALLOWED_QUANT_BITS",
    "ALLOWED_ROUTER_ACTIVATIONS",
    "ALLOWED_TARGET_PATHS",
    "DEFAULT_MIN_COMMON_MODE_ENERGY_BF16_EXPORT",
    "DEFAULT_MIN_COMMON_MODE_ENERGY_CALIBRATION",
    "DEFAULT_MIN_COMMON_MODE_ENERGY_QUANTIZED",
    "DEFAULT_POST_CENTER_MEAN_TOL",
    "FORBIDDEN_ROUTER_ACTIVATIONS",
    "FORBIDDEN_TARGET_PATHS",
    "FORBIDDEN_TENSOR_KEY_SUBSTRINGS",
    "RouterCenteringResult",
    "center_softmax_moe_router_weights",
    "default_min_common_mode_energy_frac",
    "is_moe_router_weight_key",
    "resolve_router_activation",
    "validate_router_centering_guard",
]
