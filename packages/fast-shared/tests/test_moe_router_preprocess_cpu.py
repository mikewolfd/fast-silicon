"""Pure-CPU tests for S2 row-centered gauge-invariant MoE router preprocessing (`fs-awp1`)."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import fast_shared
from fast_shared.moe_router_preprocess import (
    ALLOWED_QUANT_BITS,
    ALLOWED_ROUTER_ACTIVATIONS,
    ALLOWED_TARGET_PATHS,
    DEFAULT_MIN_COMMON_MODE_ENERGY_BF16_EXPORT,
    DEFAULT_MIN_COMMON_MODE_ENERGY_CALIBRATION,
    DEFAULT_MIN_COMMON_MODE_ENERGY_QUANTIZED,
    RouterCenteringResult,
    center_softmax_moe_router_weights,
    default_min_common_mode_energy_frac,
    is_moe_router_weight_key,
    resolve_router_activation,
    validate_router_centering_guard,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[3]


def _f32_to_bf16_f32(x: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even FP32 -> BF16 -> FP32."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    u_r = (u + rounding) & np.uint32(0xFFFF0000)
    return u_r.view(np.float32)


def _quant_dequant_affine_g64(w_f32: np.ndarray, bits: int, group_size: int = 64) -> np.ndarray:
    """Exact MLX-style asymmetric affine per-group quantization (BF16 scales/biases)."""
    m, k = w_f32.shape
    assert k % group_size == 0
    g = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(m, k // group_size, group_size)
    w_min = g.min(axis=-1, keepdims=True)
    w_max = g.max(axis=-1, keepdims=True)
    qmax = float((1 << bits) - 1)
    bias_q = _f32_to_bf16_f32(w_min)
    span = np.maximum(w_max - bias_q, np.float32(0.0))
    raw_scale = np.where(span > 0.0, span / np.float32(qmax), np.float32(1.0)).astype(np.float32)
    scale_q = _f32_to_bf16_f32(raw_scale)
    scale_q = np.where(
        scale_q == 0.0,
        np.where(span <= 0.0, np.float32(1.0), np.float32(1.1754944e-38)),
        scale_q,
    )
    q = np.clip(np.rint((g - bias_q) / scale_q), 0.0, qmax)
    return (q * scale_q + bias_q).reshape(m, k).astype(np.float32)


def _softmax_fp64(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def _topk_indices_and_weights(
    logits: np.ndarray,
    *,
    top_k: int,
    activation: str,
    per_expert_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    z64 = logits.astype(np.float64)
    order = np.argsort(-z64, axis=-1, kind="mergesort")
    idx = order[:, :top_k]
    if activation == "softmax":
        probs = _softmax_fp64(z64)
        vals = np.take_along_axis(probs, idx, axis=-1)
        vals = vals / np.sum(vals, axis=-1, keepdims=True)
    elif activation == "topk_softmax":
        top_z = np.take_along_axis(z64, idx, axis=-1)
        vals = _softmax_fp64(top_z)
        if per_expert_scale is not None:
            vals = vals * np.asarray(per_expert_scale, dtype=np.float64)[idx]
    else:
        raise ValueError(activation)
    return idx, vals


def _make_cone_biased_router(
    n_experts: int,
    hidden_size: int,
    *,
    target_cm_frac: float = 0.50,
    seed: int = 2026,
) -> np.ndarray:
    """Build a synthetic router `[E, H]` with exact common-mode energy fraction `target_cm_frac`."""
    rng = np.random.default_rng(seed)
    diff = rng.normal(0.0, 0.05, size=(n_experts, hidden_size)).astype(np.float64)
    diff -= np.mean(diff, axis=0, keepdims=True)
    e_diff = float(np.sum(diff * diff))
    if target_cm_frac <= 0.0:
        return diff.astype(np.float32)
    cm_vec = rng.normal(0.0, 1.0, size=(1, hidden_size)).astype(np.float64)
    cm_mat = np.repeat(cm_vec, n_experts, axis=0)
    e_cm_needed = e_diff * (target_cm_frac / (1.0 - target_cm_frac))
    cm_mat *= np.sqrt(e_cm_needed / float(np.sum(cm_mat * cm_mat)))
    return (diff + cm_mat).astype(np.float32)


def _centered_logit_mse(z_ref: np.ndarray, z_test: np.ndarray) -> float:
    r = z_ref.astype(np.float64)
    t = z_test.astype(np.float64)
    r_c = r - np.mean(r, axis=-1, keepdims=True)
    t_c = t - np.mean(t, axis=-1, keepdims=True)
    return float(np.mean((t_c - r_c) ** 2))


def _topk_slot_flip_rate(z_ref: np.ndarray, z_test: np.ndarray, *, top_k: int) -> float:
    idx_ref = np.argsort(-z_ref.astype(np.float64), axis=-1, kind="mergesort")[:, :top_k]
    idx_test = np.argsort(-z_test.astype(np.float64), axis=-1, kind="mergesort")[:, :top_k]
    flips = 0
    for r_row, t_row in zip(idx_ref, idx_test):
        flips += top_k - len(set(r_row.tolist()).intersection(t_row.tolist()))
    return float(flips) / float(idx_ref.shape[0] * top_k)


# ---------------------------------------------------------------------------
# 1. Zero-MLX Import Isolation & Re-export Tests
# ---------------------------------------------------------------------------


def test_zero_mlx_bare_import_and_reexports_cpu() -> None:
    """`fast_shared.moe_router_preprocess`, `fast_shared`, and standalone `fast_gemma4/packager.py` import with zero MLX."""
    packager_path = WORKTREE_ROOT / "packages" / "fast-gemma4" / "src" / "fast_gemma4" / "packager.py"
    py_code = f"""
import importlib.util
import sys

class _BlockMlxFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mlx" or fullname.startswith("mlx."):
            raise ImportError(f"Blocked MLX import in zero-MLX test: {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockMlxFinder())

import numpy as np
import fast_shared.moe_router_preprocess as mrp
import fast_shared

spec = importlib.util.spec_from_file_location("g4_packager_isolated", {str(packager_path)!r})
assert spec is not None and spec.loader is not None
g4_pack = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = g4_pack
spec.loader.exec_module(g4_pack)

assert not any(k == "mlx" or k.startswith("mlx.") for k in sys.modules), "MLX leaked into sys.modules"
assert fast_shared.center_softmax_moe_router_weights is mrp.center_softmax_moe_router_weights
assert fast_shared.RouterCenteringResult is mrp.RouterCenteringResult
assert g4_pack.is_moe_router_key("language_model.model.layers.0.router.proj.weight")

rng = np.random.default_rng(7)
w = rng.normal(0.5, 0.05, size=(16, 64)).astype(np.float32)
res = mrp.center_softmax_moe_router_weights(
    w,
    router_activation="softmax",
    target_path="quantized",
    tensor_key="model.layers.0.mlp.gate.weight",
)
assert res.applied is True
assert res.max_abs_col_mean < 1e-6
assert not any(k == "mlx" or k.startswith("mlx.") for k in sys.modules)
print("ZERO_MLX_OK")
"""
    env = dict(os.environ)
    pp_parts = [
        str(WORKTREE_ROOT / "packages" / "fast-shared" / "src"),
        str(WORKTREE_ROOT / "packages" / "fast-gemma4" / "src"),
    ]
    if env.get("PYTHONPATH"):
        pp_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    proc = subprocess.run(
        [sys.executable, "-c", py_code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ZERO_MLX_OK" in proc.stdout

    # Verify mixed_bit_calibrator & top-level fast_shared re-exports share single source of truth
    import fast_shared.mixed_bit_calibrator as mbc

    assert mbc.center_softmax_moe_router_weights is center_softmax_moe_router_weights
    assert mbc.validate_router_centering_guard is validate_router_centering_guard
    assert mbc.RouterCenteringResult is RouterCenteringResult
    assert fast_shared.center_softmax_moe_router_weights is center_softmax_moe_router_weights


# ---------------------------------------------------------------------------
# 2. Exact FP64 Softmax & Top-K Gauge Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("activation", ["softmax", "topk_softmax"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_exact_fp64_softmax_and_topk_gauge_invariance_cpu(
    activation: str, with_bias: bool
) -> None:
    """Row-centering is algebraically invariant under Softmax and Top-K->Softmax (0 flips, <1e-12 prob diff)."""
    rng = np.random.default_rng(101 if activation == "softmax" else 202)
    w_raw = _make_cone_biased_router(128, 256, target_cm_frac=0.52, seed=17)
    bias = rng.normal(0.25, 0.08, size=(128,)).astype(np.float32) if with_bias else None
    per_expert_scale = (
        rng.uniform(0.5, 1.5, size=(128,)).astype(np.float64)
        if activation == "topk_softmax"
        else None
    )
    x = rng.normal(0.0, 1.0, size=(256, 256)).astype(np.float64)

    # Exact FP64 gauge check
    w64 = w_raw.astype(np.float64)
    w64_perp = w64 - np.mean(w64, axis=0, keepdims=True)
    b64 = bias.astype(np.float64) if bias is not None else 0.0
    z_raw = x @ w64.T + b64
    z_cen = x @ w64_perp.T + b64

    idx_raw, w_prob_raw = _topk_indices_and_weights(
        z_raw, top_k=8, activation=activation, per_expert_scale=per_expert_scale
    )
    idx_cen, w_prob_cen = _topk_indices_and_weights(
        z_cen, top_k=8, activation=activation, per_expert_scale=per_expert_scale
    )
    assert int(np.sum(idx_raw != idx_cen)) == 0
    assert float(np.max(np.abs(w_prob_raw - w_prob_cen))) < 1e-12

    if activation == "softmax":
        p_raw = _softmax_fp64(z_raw)
        p_cen = _softmax_fp64(z_cen)
        assert float(np.max(np.abs(p_raw - p_cen))) < 1e-12

    # Production FP32 API check
    res = center_softmax_moe_router_weights(
        w_raw,
        bias=bias,
        router_activation=activation,
        target_path="quantized",
        tensor_key="model.layers.0.mlp.gate.weight",
        bits=8,
    )
    assert isinstance(res, RouterCenteringResult)
    assert res.applied is True
    assert res.reason == "centered_fp32"
    assert res.weight.dtype == np.float32
    assert res.weight.shape == w_raw.shape
    assert res.max_abs_col_mean < 1e-6
    assert float(np.max(np.abs(np.mean(res.weight, axis=0, dtype=np.float64)))) < 1e-6
    assert 0.50 <= res.common_mode_energy_frac <= 0.54
    assert 0.65 <= res.frob_ratio <= 0.72
    if with_bias:
        assert res.bias is not None and np.allclose(res.bias, bias)
    else:
        assert res.bias is None

    # JSON-serializable scalar receipt
    receipt = res.to_receipt_dict()
    assert json.loads(json.dumps(receipt))["applied"] is True


# ---------------------------------------------------------------------------
# 3. Quantized Q8/Q6/Q4/Q3 MSE & Flip Reductions + BF16-Output Tie Reduction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [8, 6, 4, 3])
def test_quantized_router_q8_q6_q4_q3_mse_and_flip_reductions_cpu(bits: int) -> None:
    """Centering W_r^perp before Q8/Q6/Q4/Q3 affine g64 quantization slashes MSE >= 30% and flips >= 15%."""
    rng = np.random.default_rng(300 + bits)
    w_raw = _make_cone_biased_router(128, 512, target_cm_frac=0.50, seed=400 + bits)
    x = rng.normal(0.0, 1.0, size=(4096, 512)).astype(np.float32)

    res = center_softmax_moe_router_weights(
        w_raw,
        router_activation="softmax",
        target_path="quantized",
        tensor_key="model.layers.7.mlp.gate.weight",
        bits=bits,
    )
    assert res.applied is True
    assert res.max_abs_col_mean < 1e-6

    w_raw_q = _quant_dequant_affine_g64(w_raw, bits=bits, group_size=64)
    w_cen_q = _quant_dequant_affine_g64(res.weight, bits=bits, group_size=64)

    z_ref = x.astype(np.float64) @ w_raw.astype(np.float64).T
    z_raw_q = x.astype(np.float64) @ w_raw_q.astype(np.float64).T
    z_cen_q = x.astype(np.float64) @ w_cen_q.astype(np.float64).T

    mse_raw = _centered_logit_mse(z_ref, z_raw_q)
    mse_cen = _centered_logit_mse(z_ref, z_cen_q)
    mse_cut = 1.0 - (mse_cen / mse_raw)
    assert mse_cut >= 0.30, f"Q{bits}: expected MSE cut >= 30%, got {mse_cut * 100:.2f}%"

    flip_raw = _topk_slot_flip_rate(z_ref, z_raw_q, top_k=8)
    flip_cen = _topk_slot_flip_rate(z_ref, z_cen_q, top_k=8)
    flip_cut = 1.0 - (flip_cen / max(flip_raw, 1e-12))
    assert flip_cut >= 0.15, (
        f"Q{bits}: expected Top-8 flip cut >= 15%, got {flip_cut * 100:.2f}% "
        f"(raw={flip_raw:.4f}, cen={flip_cen:.4f})"
    )


def test_cone_aligned_bf16_output_tie_and_mse_reduction_cpu() -> None:
    """Under cone-aligned residuals, BF16-output centering cuts boundary ties >= 2x and MSE >= 80%."""
    rng = np.random.default_rng(515)
    w_raw = _make_cone_biased_router(128, 512, target_cm_frac=0.50, seed=516)
    w_bar = np.mean(w_raw.astype(np.float64), axis=0)
    u_bar = w_bar / np.linalg.norm(w_bar)

    # Construct cone-aligned activations with cos(x, w_bar) ~= 0.25
    x_iso = rng.normal(0.0, 1.0, size=(512, 512)).astype(np.float64)
    x_iso -= (x_iso @ u_bar)[:, None] * u_bar[None, :]
    x_iso /= np.linalg.norm(x_iso, axis=-1, keepdims=True)
    cos_t = 0.25
    x = (cos_t * u_bar[None, :] + np.sqrt(1.0 - cos_t * cos_t) * x_iso) * np.sqrt(512.0)

    res = center_softmax_moe_router_weights(
        w_raw,
        router_activation="softmax",
        target_path="bf16_output_export",
        tensor_key="model.layers.3.mlp.gate.weight",
    )
    assert res.applied is True
    assert res.min_common_mode_energy_frac == DEFAULT_MIN_COMMON_MODE_ENERGY_BF16_EXPORT

    w_raw_bf16 = _f32_to_bf16_f32(w_raw)
    w_cen_bf16 = _f32_to_bf16_f32(res.weight)

    z_ref = x @ w_raw_bf16.astype(np.float64).T
    z_raw_bf16_out = _f32_to_bf16_f32((x @ w_raw_bf16.astype(np.float64).T).astype(np.float32))
    z_cen_bf16_out = _f32_to_bf16_f32((x @ w_cen_bf16.astype(np.float64).T).astype(np.float32))

    # Boundary tie rate at k=8: kth and (k+1)th largest BF16 logits exactly tied
    s_raw = np.sort(z_raw_bf16_out, axis=-1)[:, ::-1]
    s_cen = np.sort(z_cen_bf16_out, axis=-1)[:, ::-1]
    tie_raw = float(np.mean(s_raw[:, 7] == s_raw[:, 8]))
    tie_cen = float(np.mean(s_cen[:, 7] == s_cen[:, 8]))
    assert tie_raw > 0.05
    assert tie_raw / max(tie_cen, 1e-6) >= 2.0, f"tie_raw={tie_raw:.4f}, tie_cen={tie_cen:.4f}"

    mse_raw = _centered_logit_mse(z_ref, z_raw_bf16_out)
    mse_cen = _centered_logit_mse(z_ref, z_cen_bf16_out)
    assert 1.0 - (mse_cen / mse_raw) >= 0.80


# ---------------------------------------------------------------------------
# 4. Negative Controls (1: fs-n9uj fence, 2: sigmoid/shared/E=1 & GDN safe, 3: balanced no-op)
# ---------------------------------------------------------------------------


def test_negative_control_1_fs_n9uj_exclusion_fence_cpu() -> None:
    """Strictly rejects fs-n9uj FP32-over-raw-BF16 and unknown target_path / invalid bits."""
    w = _make_cone_biased_router(16, 64, target_cm_frac=0.50, seed=11)
    assert ALLOWED_TARGET_PATHS == frozenset({"quantized", "bf16_output_export", "calibration"})
    assert ALLOWED_QUANT_BITS == frozenset({3, 4, 6, 8})
    assert ALLOWED_ROUTER_ACTIVATIONS == frozenset({"softmax", "topk_softmax"})

    for bad_tp in ("fp32_over_raw_bf16", "unquantized_fp32_runtime", "bf16", "", "raw", None, 42):
        with pytest.raises(ValueError, match="target_path"):
            center_softmax_moe_router_weights(
                w,
                router_activation="softmax",
                target_path=bad_tp,  # type: ignore[arg-type]
            )

    for bad_bits in (2, 5, 16, True, "4"):
        with pytest.raises(ValueError, match="bits"):
            center_softmax_moe_router_weights(
                w,
                router_activation="softmax",
                target_path="quantized",
                bits=bad_bits,  # type: ignore[arg-type]
            )

    # `calibration` is explicitly allowed with default 0.05 floor, accepts np.integer bits, rejects invalid bits
    cal_res = center_softmax_moe_router_weights(
        w,
        router_activation="softmax",
        target_path="calibration",
        tensor_key="model.layers.0.mlp.gate.weight",
        bits=np.int64(4),  # type: ignore[arg-type]
    )
    assert cal_res.applied is True
    assert cal_res.min_common_mode_energy_frac == DEFAULT_MIN_COMMON_MODE_ENERGY_CALIBRATION
    with pytest.raises(ValueError, match="bits"):
        center_softmax_moe_router_weights(
            w,
            router_activation="softmax",
            target_path="calibration",
            bits=2,
        )


def test_negative_control_2_sigmoid_shared_gate_e1_rejected_and_gdn_allowed_cpu() -> None:
    """Rejects sigmoid/shared_expert_gate/E=1/non-float while allowing Qwen4 GDN output_gate_type='sigmoid'."""
    w = _make_cone_biased_router(16, 64, target_cm_frac=0.50, seed=21)

    # Non-softmax router activations strictly rejected
    for bad_act in ("sigmoid", "sigmoid_topk", "tanh", "relu", "silu", "gelu", "", None, "linear"):
        with pytest.raises(ValueError, match="router_activation"):
            center_softmax_moe_router_weights(
                w,
                router_activation=bad_act,
                target_path="quantized",
            )

    # Config scoring_func / gating_func / router_activation sigmoid strictly rejected
    for bad_cfg in (
        {"scoring_func": "sigmoid"},
        {"text_config": {"scoring_func": "sigmoid"}},
        {"text_config": {"gating_func": "sigmoid"}},
        {"router_activation": "sigmoid_topk"},
        {"scoring_func": "softmax", "text_config": {"scoring_func": "sigmoid"}},
    ):
        with pytest.raises(ValueError, match="non-softmax router"):
            center_softmax_moe_router_weights(
                w,
                router_activation="softmax",
                target_path="quantized",
                model_config=bad_cfg,
            )

    # Forbidden tensor keys (shared_expert_gate, per_layer_input_gate, gate_proj, gate_up, quant aux)
    for bad_key in (
        "model.layers.0.mlp.shared_expert_gate.weight",
        "language_model.model.layers.0.per_layer_input_gate.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.gate_up_proj.weight",
        "model.layers.0.mlp.gate.scales",
        "model.layers.0.mlp.gate.biases",
        "model.layers.0.mlp.gate.weight_scale_inv",
    ):
        assert not is_moe_router_weight_key(bad_key)
        with pytest.raises(ValueError, match="Refusing MoE router centering"):
            center_softmax_moe_router_weights(
                w,
                router_activation="softmax",
                target_path="quantized",
                tensor_key=bad_key,
            )

    # Allowlisted router key classifier checks
    for good_key in (
        "model.layers.0.mlp.gate.weight",
        "mtp.layers.0.mlp.gate.weight",
        "language_model.model.layers.0.router.proj.weight",
        "model.layers.3.mlp.router.weight",
        "router.proj.weight",
    ):
        assert is_moe_router_weight_key(good_key)

    # E=1 scalar gate & non-2D shapes rejected
    with pytest.raises(ValueError, match="E=1 < 2"):
        center_softmax_moe_router_weights(
            np.ones((1, 64), dtype=np.float32),
            router_activation="softmax",
            target_path="quantized",
        )
    with pytest.raises(ValueError, match="Expected 2D"):
        center_softmax_moe_router_weights(
            np.ones((64,), dtype=np.float32),
            router_activation="softmax",
            target_path="quantized",
        )

    # Non-float packed/integer tensors rejected (G6)
    for bad_arr in (
        np.ones((16, 16), dtype=np.uint32),
        np.ones((16, 64), dtype=np.uint16),
        np.ones((16, 64), dtype=np.int8),
    ):
        with pytest.raises(TypeError, match="non-float dtype"):
            center_softmax_moe_router_weights(
                bad_arr,
                router_activation="softmax",
                target_path="quantized",
            )

    # Non-finite weight/bias rejected
    w_nan = w.copy()
    w_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        center_softmax_moe_router_weights(
            w_nan,
            router_activation="softmax",
            target_path="quantized",
        )

    # Qwen4 GDN `output_gate_type="sigmoid"` MUST NOT be mis-rejected!
    qwen4_cfg = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "output_gate_type": "sigmoid",
            "scoring_func": None,
            "num_experts": 256,
        },
    }
    assert resolve_router_activation(qwen4_cfg) == "softmax"
    assert resolve_router_activation({"model_type": "qwen4_moe"}) == "softmax"
    assert resolve_router_activation({"model_type": "qwen4_exp"}) == "softmax"
    ok_res = center_softmax_moe_router_weights(
        w,
        router_activation="softmax",
        target_path="quantized",
        tensor_key="model.layers.0.mlp.gate.weight",
        model_config=qwen4_cfg,
        bits=4,
    )
    assert ok_res.applied is True
    assert ok_res.max_abs_col_mean < 1e-6

    # Empirical sanity check: sigmoid gating is NOT shift-invariant
    rng = np.random.default_rng(22)
    x = rng.normal(0.0, 1.0, size=(64, 64)).astype(np.float64)
    z_raw = x @ w.astype(np.float64).T
    z_cen = x @ ok_res.weight.astype(np.float64).T
    sig_raw = 1.0 / (1.0 + np.exp(-z_raw))
    sig_cen = 1.0 / (1.0 + np.exp(-z_cen))
    assert float(np.max(np.abs(sig_raw - sig_cen))) > 0.1


def test_negative_control_3_balanced_router_bit_identical_noop_and_adaptive_floors_cpu() -> None:
    """Balanced routers below adaptive floor (0.05 quantized/cal, 0.15 bf16_export) return bit-identical no-op."""
    assert default_min_common_mode_energy_frac("quantized") == DEFAULT_MIN_COMMON_MODE_ENERGY_QUANTIZED
    assert default_min_common_mode_energy_frac("calibration") == DEFAULT_MIN_COMMON_MODE_ENERGY_CALIBRATION
    assert (
        default_min_common_mode_energy_frac("bf16_output_export")
        == DEFAULT_MIN_COMMON_MODE_ENERGY_BF16_EXPORT
    )

    # Balanced null control across FP16, FP32, FP64: bit-identical no-op!
    rng = np.random.default_rng(31)
    w_bal_f32 = _make_cone_biased_router(64, 128, target_cm_frac=0.0, seed=32)
    b_f32 = rng.normal(0.0, 0.1, size=(64,)).astype(np.float32)

    for dt in (np.float16, np.float32, np.float64):
        w_in = w_bal_f32.astype(dt)
        b_in = b_f32.astype(dt)
        for tp in ("quantized", "calibration", "bf16_output_export"):
            res = center_softmax_moe_router_weights(
                w_in,
                bias=b_in,
                router_activation="topk_softmax",
                target_path=tp,
            )
            assert res.applied is False
            assert res.frob_ratio == 1.0
            assert "below_min_common_mode_energy_frac" in res.reason
            assert res.weight.dtype == w_in.dtype
            assert np.array_equal(res.weight, w_in)
            assert res.weight.tobytes() == w_in.tobytes()
            assert res.weight is not w_in  # returns safe copy
            assert res.bias is not None
            assert res.bias.dtype == b_in.dtype
            assert res.bias.tobytes() == b_in.tobytes()

    # Adaptive floor separation: rho_cm = 0.10 applies on quantized (0.05) but no-ops on bf16_output_export (0.15)
    w_mid = _make_cone_biased_router(64, 128, target_cm_frac=0.10, seed=33)
    res_q = center_softmax_moe_router_weights(
        w_mid,
        router_activation="softmax",
        target_path="quantized",
    )
    res_bf16 = center_softmax_moe_router_weights(
        w_mid,
        router_activation="softmax",
        target_path="bf16_output_export",
    )
    assert res_q.applied is True
    assert res_bf16.applied is False
    assert np.array_equal(res_bf16.weight, w_mid)
    assert res_bf16.weight.tobytes() == w_mid.tobytes()

    # Zero-norm matrix cleanly no-ops
    w_zero = np.zeros((8, 64), dtype=np.float32)
    res_z = center_softmax_moe_router_weights(
        w_zero,
        router_activation="softmax",
        target_path="quantized",
        min_common_mode_energy_frac=0.0,
    )
    assert res_z.applied is False
    assert res_z.reason == "zero_norm_noop"
    assert np.array_equal(res_z.weight, w_zero)


def test_extreme_magnitude_scale_stability_and_fp32_range_guards_cpu() -> None:
    """Scale-invariant energy calculation prevents overflow/underflow/nan bypass and guards FP32 casts."""
    # 1. Balanced 1e200 float64 MUST cleanly no-op (zero overflow, no min(1.0, nan)==1.0 bypass)
    w_bal_huge = _make_cone_biased_router(16, 64, target_cm_frac=0.0, seed=91).astype(np.float64) * 1e200
    res_huge_bal = center_softmax_moe_router_weights(
        w_bal_huge,
        router_activation="softmax",
        target_path="quantized",
    )
    assert res_huge_bal.applied is False
    assert res_huge_bal.common_mode_energy_frac < 1e-6
    assert np.array_equal(res_huge_bal.weight, w_bal_huge)

    # 2. Biased 1e50 float64 exceeding FP32 max raises clean ValueError (not AssertionError)
    w_biased_huge = _make_cone_biased_router(16, 64, target_cm_frac=0.50, seed=92).astype(np.float64) * 1e50
    with pytest.raises(ValueError, match="overflowed float32"):
        center_softmax_moe_router_weights(
            w_biased_huge,
            router_activation="softmax",
            target_path="quantized",
        )

    # 3. Valid in-range large float32 (~1e2) centers cleanly under scaled G7 tolerance
    w_large_f32 = (_make_cone_biased_router(16, 128, target_cm_frac=0.50, seed=93) * np.float32(2000.0)).astype(
        np.float32
    )
    res_large = center_softmax_moe_router_weights(
        w_large_f32,
        router_activation="softmax",
        target_path="quantized",
    )
    assert res_large.applied is True
    assert np.all(np.isfinite(res_large.weight))

    # 4. Tiny non-zero 1e-17 float32 scales cleanly without false zero_norm_noop
    w_tiny_f32 = (_make_cone_biased_router(16, 64, target_cm_frac=0.50, seed=94) * np.float32(1e-17)).astype(
        np.float32
    )
    res_tiny = center_softmax_moe_router_weights(
        w_tiny_f32,
        router_activation="softmax",
        target_path="quantized",
    )
    assert res_tiny.applied is True
    assert 0.45 <= res_tiny.common_mode_energy_frac <= 0.55


# ---------------------------------------------------------------------------
# 5. Packager Hook Integration Tests (fast-gemma4 & fast-qwen4, pure CPU)
# ---------------------------------------------------------------------------


def test_fast_gemma4_packager_hooks_default_bf16_untouched_and_optin_quantized_centered_cpu(
    tmp_path: Path,
) -> None:
    """`fast_gemma4.packager` keeps default BF16 router bit-identical and centers opt-in quantized routers."""
    from fast_gemma4.packager import (
        array_to_raw_tensor,
        dequantize_affine_u32,
        pack_checkpoint_dir,
        pack_checkpoint_tensors,
        reload_and_dequantize_dir_cpu,
        write_safetensors_dir,
    )

    rng = np.random.default_rng(701)
    r_key = "language_model.model.layers.0.router.proj.weight"
    r_pref = "language_model.model.layers.0.router.proj"
    w_router_f32 = _make_cone_biased_router(64, 128, target_cm_frac=0.52, seed=702)
    r_raw_bf16 = array_to_raw_tensor(w_router_f32, "BF16")
    raw_tensors = {
        "language_model.model.embed_tokens.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.04, (32, 128)).astype(np.float32), "BF16"
        ),
        "language_model.lm_head.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.04, (32, 128)).astype(np.float32), "BF16"
        ),
        "language_model.model.layers.0.self_attn.q_proj.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.03, (128, 128)).astype(np.float32), "BF16"
        ),
        r_key: r_raw_bf16,
        "language_model.model.norm.weight": array_to_raw_tensor(
            np.ones((128,), dtype=np.float32), "BF16"
        ),
    }

    # (a) Default path: router stays BIT-IDENTICAL BF16 (fs-n9uj exclusion fence!)
    packed_def, rep_def = pack_checkpoint_tensors(
        raw_tensors,
        strip_multimodal=False,
        model_config={"model_type": "gemma4"},
    )
    assert packed_def[r_key].dtype == "BF16"
    assert f"{r_pref}.scales" not in packed_def
    assert np.array_equal(packed_def[r_key].array, r_raw_bf16.array)
    assert packed_def[r_key].to_bytes() == r_raw_bf16.to_bytes()
    assert rep_def.router_centering_receipts == {}

    # (b) Opt-in quantized router (`allow_unsafe_low_bit_sensitive=True`): centered vs uncentered
    packed_cen, rep_cen = pack_checkpoint_tensors(
        raw_tensors,
        strip_multimodal=False,
        group_size=64,
        module_bits_override={"layers.0.router.proj": 4},
        allow_unsafe_low_bit_sensitive=True,
        center_quantized_router=True,
        model_config={"model_type": "gemma4"},
    )
    packed_unc, rep_unc = pack_checkpoint_tensors(
        raw_tensors,
        strip_multimodal=False,
        group_size=64,
        module_bits_override={"layers.0.router.proj": 4},
        allow_unsafe_low_bit_sensitive=True,
        center_quantized_router=False,
        model_config={"model_type": "gemma4"},
    )
    assert packed_cen[r_key].dtype == "U32"
    assert rep_cen.router_centering_receipts[r_key]["applied"] is True
    assert rep_cen.router_centering_receipts[r_key]["max_abs_col_mean"] < 1e-6
    assert rep_unc.router_centering_receipts == {}

    w_deq_cen = dequantize_affine_u32(
        packed_cen[r_key], packed_cen[f"{r_pref}.scales"], packed_cen[f"{r_pref}.biases"], bits=4, group_size=64
    )
    w_deq_unc = dequantize_affine_u32(
        packed_unc[r_key], packed_unc[f"{r_pref}.scales"], packed_unc[f"{r_pref}.biases"], bits=4, group_size=64
    )
    x_eval = rng.normal(0.0, 1.0, size=(256, 128)).astype(np.float64)
    z_ref = x_eval @ r_raw_bf16.to_float32().astype(np.float64).T
    mse_cen = _centered_logit_mse(z_ref, x_eval @ w_deq_cen.astype(np.float64).T)
    mse_unc = _centered_logit_mse(z_ref, x_eval @ w_deq_unc.astype(np.float64).T)
    assert mse_cen < 0.70 * mse_unc, f"expected >=30% Q4 MSE cut, got cen={mse_cen:.3e}, unc={mse_unc:.3e}"

    # (b2) 6-bit override & qat_q4_0 branch also apply centering cleanly
    packed_q6, rep_q6 = pack_checkpoint_tensors(
        raw_tensors,
        strip_multimodal=False,
        group_size=64,
        module_bits_override={"layers.0.router.proj": 6},
        allow_unsafe_low_bit_sensitive=True,
        center_quantized_router=True,
        model_config={"model_type": "gemma4"},
    )
    assert packed_q6[r_key].dtype == "U32"
    assert rep_q6.module_quant_meta[r_pref] == {"group_size": 64, "bits": 6}
    assert rep_q6.router_centering_receipts[r_key]["applied"] is True

    packed_qat_cen, rep_qat_cen = pack_checkpoint_tensors(
        raw_tensors,
        strip_multimodal=False,
        quant_mode="qat_q4_0",
        allow_unsafe_low_bit_sensitive=True,
        center_quantized_router=True,
        model_config={"model_type": "gemma4"},
    )
    packed_qat_unc, _ = pack_checkpoint_tensors(
        raw_tensors,
        strip_multimodal=False,
        quant_mode="qat_q4_0",
        allow_unsafe_low_bit_sensitive=True,
        center_quantized_router=False,
        model_config={"model_type": "gemma4"},
    )
    assert rep_qat_cen.router_centering_receipts[r_key]["applied"] is True
    w_qat_cen = dequantize_affine_u32(
        packed_qat_cen[r_key], packed_qat_cen[f"{r_pref}.scales"], packed_qat_cen[f"{r_pref}.biases"], bits=4, group_size=32
    )
    w_qat_unc = dequantize_affine_u32(
        packed_qat_unc[r_key], packed_qat_unc[f"{r_pref}.scales"], packed_qat_unc[f"{r_pref}.biases"], bits=4, group_size=32
    )
    assert _centered_logit_mse(z_ref, x_eval @ w_qat_cen.astype(np.float64).T) < 0.75 * _centered_logit_mse(
        z_ref, x_eval @ w_qat_unc.astype(np.float64).T
    )

    # (c) End-to-end `pack_checkpoint_dir` provenance & default-BF16 vs opt-in-Q8 vs opt-in-BF16-export
    src_dir = tmp_path / "src_g4"
    src_dir.mkdir()
    write_safetensors_dir(src_dir, raw_tensors)
    (src_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")

    dst_def = tmp_path / "dst_g4_def"
    pack_checkpoint_dir(src_dir, dst_def, vocab_out=None)
    _, raw_def_disk, _ = reload_and_dequantize_dir_cpu(dst_def)
    assert raw_def_disk[r_key].dtype == "BF16"
    assert np.array_equal(raw_def_disk[r_key].array, r_raw_bf16.array)

    dst_q8 = tmp_path / "dst_g4_q8"
    rep_q8 = pack_checkpoint_dir(
        src_dir,
        dst_q8,
        vocab_out=None,
        allow_unsafe_low_bit_sensitive=True,
        center_quantized_router=True,
    )
    assert rep_q8.router_centering_receipts[r_key]["applied"] is True
    prov_q8 = json.loads((dst_q8 / "provenance.json").read_text(encoding="utf-8"))
    assert prov_q8["quantization_policy"]["router_centering_applied_count"] == 1

    dst_bf16_exp = tmp_path / "dst_g4_bf16_exp"
    rep_bf16_exp = pack_checkpoint_dir(
        src_dir,
        dst_bf16_exp,
        vocab_out=None,
        center_router_for_bf16_output=True,
    )
    assert rep_bf16_exp.router_centering_receipts[r_key]["applied"] is True
    deq_bf16_exp, raw_bf16_exp, _ = reload_and_dequantize_dir_cpu(dst_bf16_exp)
    assert raw_bf16_exp[r_key].dtype == "BF16"
    assert not np.array_equal(raw_bf16_exp[r_key].array, r_raw_bf16.array)
    assert float(np.max(np.abs(np.mean(deq_bf16_exp[r_key], axis=0)))) < 5e-3

    # (d) Fail-closed guards: mutual exclusion & sigmoid config rejection
    with pytest.raises(ValueError, match="cannot be combined"):
        pack_checkpoint_tensors(
            raw_tensors,
            strip_multimodal=False,
            allow_unsafe_low_bit_sensitive=True,
            center_router_for_bf16_output=True,
        )
    with pytest.raises(ValueError, match="non-softmax router"):
        pack_checkpoint_tensors(
            raw_tensors,
            strip_multimodal=False,
            allow_unsafe_low_bit_sensitive=True,
            center_quantized_router=True,
            model_config={"model_type": "deepseek_v3", "scoring_func": "sigmoid"},
        )


def test_fast_qwen4_packager_hooks_default_bf16_exact_and_optin_centered_cpu(
    tmp_path: Path,
) -> None:
    """`fast_qwen4.packager` keeps default BF16 bit-exact and applies S2 centering only on opt-in paths."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from fast_qwen4 import Qwen4Config, Qwen4LanguageModel
    from fast_qwen4.packager import pack_mixed_bit_checkpoint

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = Qwen4Config(
            hidden_size=256,
            vocab_size=128,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            hc_lowrank=64,
            ple_layer_ids=[],
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            indexer_head_dim=32,
            indexer_n_heads=2,
            indexer_budget=16,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            eos_token_id=0,
            bos_token_id=0,
            num_experts=16,
            num_experts_per_tok=4,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
        )
        rng = np.random.default_rng(801)
        model = Qwen4LanguageModel(cfg)
        model.apply(
            lambda w: mx.array(
                (rng.standard_normal(w.shape) * 0.03).astype(np.float32),
                dtype=mx.bfloat16,
            )
            if w.dtype in (mx.float32, mx.bfloat16, mx.float16)
            else w
        )
        mx.eval(model.parameters())
        tensors = dict(tree_flatten(model.parameters()))

        # Inject strong cone-biased routers (`cm_frac ~ 0.50`) + Q4 experts
        orig_routers_f32: dict[int, np.ndarray] = {}
        for li in range(cfg.num_hidden_layers):
            w_r = _make_cone_biased_router(16, 256, target_cm_frac=0.52, seed=810 + li)
            w_r_bf16 = mx.array(w_r, dtype=mx.bfloat16)
            mx.eval(w_r_bf16)  # fast-ir-guard: ignore[MLX_EVAL_IN_LAYER_LOOP]
            tensors[f"layers.{li}.mlp.gate.weight"] = w_r_bf16
            orig_routers_f32[li] = np.asarray(w_r_bf16.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32

            sw_pfx = f"layers.{li}.mlp.switch_mlp."
            for proj in ("gate_up_proj", "down_proj"):
                w_e = tensors.pop(sw_pfx + f"{proj}.weight")
                ew, es, eb = mx.quantize(w_e, group_size=64, bits=4, mode="affine")
                tensors[sw_pfx + f"{proj}.weight"] = ew
                tensors[sw_pfx + f"{proj}.scales"] = es
                tensors[sw_pfx + f"{proj}.biases"] = eb

        mx.eval(tensors)
        src_dir = tmp_path / "src_qwen4"
        src_dir.mkdir()
        cfg_dict = asdict(cfg)
        # Include Qwen4's real GDN `output_gate_type="sigmoid"` to verify zero false rejections!
        cfg_dict["output_gate_type"] = "sigmoid"
        cfg_dict["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
        (src_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
        mx.save_safetensors(str(src_dir / "model.safetensors"), tensors)

        perms = np.stack(
            [np.arange(15, -1, -1, dtype=np.int32), np.roll(np.arange(16, dtype=np.int32), 5)],
            axis=0,
        )
        n_hot = [8, 8]

        # (a) Default path: router is BIT-EXACT permuted BF16 (`fs-n9uj` exclusion fence!)
        out_def = tmp_path / "out_qwen4_default"
        rep_def = pack_mixed_bit_checkpoint(
            src_dir,
            out_def,
            n_hot_per_layer=n_hot,
            permutations=perms,
            device="cpu",
        )
        assert rep_def.all_routers_verified_exact is True
        assert rep_def.permutation_max_abs_diff == 0.0
        assert rep_def.router_centering_applied_layers == 0
        assert rep_def.quantize_router_bits is None
        loaded_def = mx.load(str(out_def / "model.safetensors"))
        for li in range(2):
            k_w = f"layers.{li}.mlp.gate.weight"
            assert loaded_def[k_w].dtype == mx.bfloat16
            assert f"layers.{li}.mlp.gate.scales" not in loaded_def
            expected_u16 = np.asarray(
                tensors[k_w][mx.array(perms[li], dtype=mx.int32)].view(mx.uint16)
            )
            got_u16 = np.asarray(loaded_def[k_w].view(mx.uint16))
            assert np.array_equal(got_u16, expected_u16)
        manifest_def = json.loads((out_def / "expert_permutation.json").read_text(encoding="utf-8"))
        assert "router_centering" not in manifest_def

        # (b) Guardrails: quantize_router_bits requires allow_quantized_router=True & excludes bf16 export
        with pytest.raises(ValueError, match="allow_quantized_router=True"):
            pack_mixed_bit_checkpoint(
                src_dir,
                tmp_path / "out_fail_no_allow",
                n_hot_per_layer=n_hot,
                permutations=perms,
                quantize_router_bits=4,
                device="cpu",
            )
        with pytest.raises(ValueError, match="mutually exclusive"):
            pack_mixed_bit_checkpoint(
                src_dir,
                tmp_path / "out_fail_both",
                n_hot_per_layer=n_hot,
                permutations=perms,
                allow_quantized_router=True,
                quantize_router_bits=4,
                center_router_for_bf16_output=True,
                device="cpu",
            )

        # (c) Opt-in quantized Q4 router: centered vs uncentered
        out_q4_cen = tmp_path / "out_qwen4_q4_cen"
        rep_q4_cen = pack_mixed_bit_checkpoint(
            src_dir,
            out_q4_cen,
            n_hot_per_layer=n_hot,
            permutations=perms,
            allow_quantized_router=True,
            quantize_router_bits=4,
            center_quantized_router=True,
            device="cpu",
        )
        out_q4_unc = tmp_path / "out_qwen4_q4_unc"
        rep_q4_unc = pack_mixed_bit_checkpoint(
            src_dir,
            out_q4_unc,
            n_hot_per_layer=n_hot,
            permutations=perms,
            allow_quantized_router=True,
            quantize_router_bits=4,
            center_quantized_router=False,
            device="cpu",
        )
        assert rep_q4_cen.all_routers_verified_exact is True
        assert rep_q4_cen.router_centering_applied_layers == 2
        assert rep_q4_cen.quantize_router_bits == 4
        assert rep_q4_unc.router_centering_applied_layers == 0

        man_q4 = json.loads((out_q4_cen / "expert_permutation.json").read_text(encoding="utf-8"))
        assert len(man_q4["router_centering"]) == 2
        assert all(rec["applied"] and rec["max_abs_col_mean"] < 1e-6 for rec in man_q4["router_centering"])

        cfg_q4 = json.loads((out_q4_cen / "config.json").read_text(encoding="utf-8"))
        assert cfg_q4["quantization"]["layers.0.mlp.gate"] == {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
        }

        loaded_q4_cen = mx.load(str(out_q4_cen / "model.safetensors"))
        loaded_q4_unc = mx.load(str(out_q4_unc / "model.safetensors"))
        x_eval = rng.normal(0.0, 1.0, size=(256, 256)).astype(np.float64)
        for li in range(2):
            p = f"layers.{li}.mlp.gate"
            w_deq_cen = np.asarray(
                mx.dequantize(
                    loaded_q4_cen[f"{p}.weight"],
                    loaded_q4_cen[f"{p}.scales"],
                    loaded_q4_cen[f"{p}.biases"],
                    group_size=64,
                    bits=4,
                    mode="affine",
                    dtype=mx.float32,  # guard: allow-fp32
                ),
                dtype=np.float64,
            )
            w_deq_unc = np.asarray(
                mx.dequantize(
                    loaded_q4_unc[f"{p}.weight"],
                    loaded_q4_unc[f"{p}.scales"],
                    loaded_q4_unc[f"{p}.biases"],
                    group_size=64,
                    bits=4,
                    mode="affine",
                    dtype=mx.float32,  # guard: allow-fp32
                ),
                dtype=np.float64,
            )
            z_ref = x_eval @ orig_routers_f32[li][perms[li]].astype(np.float64).T
            mse_cen = _centered_logit_mse(z_ref, x_eval @ w_deq_cen.T)
            mse_unc = _centered_logit_mse(z_ref, x_eval @ w_deq_unc.T)
            assert mse_cen < 0.75 * mse_unc, f"L{li}: expected >=25% Q4 MSE cut, got {mse_cen:.3e} vs {mse_unc:.3e}"

        # (d) Opt-in quantized Q8 router updates config.json override cleanly & reloads via load_qwen4_model
        out_q8 = tmp_path / "out_qwen4_q8_cen"
        rep_q8 = pack_mixed_bit_checkpoint(
            src_dir,
            out_q8,
            n_hot_per_layer=n_hot,
            permutations=perms,
            allow_quantized_router=True,
            quantize_router_bits=8,
            center_quantized_router=True,
            device="cpu",
        )
        assert rep_q8.router_centering_applied_layers == 2
        cfg_q8 = json.loads((out_q8 / "config.json").read_text(encoding="utf-8"))
        assert cfg_q8["quantization"]["layers.1.mlp.gate"]["bits"] == 8

        from fast_qwen4 import load_qwen4_model

        prev_allow_q = os.environ.get("FAST_SILICON_ALLOW_QUANTIZED_ROUTER")
        os.environ["FAST_SILICON_ALLOW_QUANTIZED_ROUTER"] = "1"
        try:
            reloaded_q8 = load_qwen4_model(out_q8, cold_head=False)
            try:
                assert reloaded_q8.layers[0].mlp.gate.bits == 8
                assert reloaded_q8.layers[1].mlp.gate.bits == 8
            finally:
                reloaded_q8.close()
        finally:
            if prev_allow_q is None:
                os.environ.pop("FAST_SILICON_ALLOW_QUANTIZED_ROUTER", None)
            else:
                os.environ["FAST_SILICON_ALLOW_QUANTIZED_ROUTER"] = prev_allow_q

        # (d2) Fail-fast guards leave zero orphaned temp shards (pre-quantized router & sigmoid config)
        out_fail_repack = tmp_path / "out_fail_double_quant"
        with pytest.raises(ValueError, match="no double quantization"):
            pack_mixed_bit_checkpoint(
                out_q8,
                out_fail_repack,
                n_hot_per_layer=n_hot,
                permutations=perms,
                allow_quantized_router=True,
                quantize_router_bits=4,
                device="cpu",
            )
        assert not out_fail_repack.exists()

        src_sigmoid = tmp_path / "src_qwen4_sigmoid"
        src_sigmoid.mkdir()
        cfg_sig = dict(cfg_dict)
        cfg_sig["scoring_func"] = "sigmoid"
        (src_sigmoid / "config.json").write_text(json.dumps(cfg_sig, indent=2) + "\n", encoding="utf-8")
        mx.save_safetensors(str(src_sigmoid / "model.safetensors"), tensors)
        out_fail_sig = tmp_path / "out_fail_sigmoid"
        with pytest.raises(ValueError, match="non-softmax router"):
            pack_mixed_bit_checkpoint(
                src_sigmoid,
                out_fail_sig,
                n_hot_per_layer=n_hot,
                permutations=perms,
                allow_quantized_router=True,
                quantize_router_bits=4,
                center_quantized_router=True,
                device="cpu",
            )
        assert not out_fail_sig.exists()

        # (e) Opt-in BF16-output export centers BF16 router cleanly
        out_bf16 = tmp_path / "out_qwen4_bf16_exp"
        rep_bf16 = pack_mixed_bit_checkpoint(
            src_dir,
            out_bf16,
            n_hot_per_layer=n_hot,
            permutations=perms,
            center_router_for_bf16_output=True,
            device="cpu",
        )
        assert rep_bf16.router_centering_applied_layers == 2
        assert rep_bf16.quantize_router_bits is None
        loaded_bf16 = mx.load(str(out_bf16 / "model.safetensors"))
        for li in range(2):
            k_w = f"layers.{li}.mlp.gate.weight"
            assert loaded_bf16[k_w].dtype == mx.bfloat16
            assert f"layers.{li}.mlp.gate.scales" not in loaded_bf16
            w_arr = np.asarray(loaded_bf16[k_w].astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
            assert float(np.max(np.abs(np.mean(w_arr, axis=0)))) < 5e-3
    finally:
        mx.set_default_device(prev_dev)
