"""Strictly CPU-only regression tests for `fast_shared.subspace_adapter` and `train_lora.py` (`fs-c3tf`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from fast_shared.subspace_adapter import (
    DEFAULT_NULLSPACE_ENERGY,
    DEFAULT_PROUD_GAMMA,
    DEFAULT_RESIDUAL_CLAMP_RATIO,
    TABLE_S24_MAX_ERR,
    VALID_ANTI_FORGETTING_MODES,
    CleanAnchorCovarianceCollector,
    compute_nullspace_projector_fp64,
    compute_proud_basis_fp64,
    evaluate_subspace_whitened_capture_fp64,
    project_lora_a_nullspace_np,
)


def _load_train_lora_module():
    script_path = Path(__file__).resolve().parents[3] / "packages" / "fast-gemma4" / "scripts" / "train_lora.py"
    spec = importlib.util.spec_from_file_location("_test_train_lora_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_zero_mlx_eager_import_subspace_adapter_and_train_lora() -> None:
    script_path = Path(__file__).resolve().parents[3] / "packages" / "fast-gemma4" / "scripts" / "train_lora.py"
    code = (
        "import importlib.util, sys, numpy as np; "
        "import fast_shared.subspace_adapter as sa; "
        "rng = np.random.default_rng(0); "
        "col = sa.CleanAnchorCovarianceCollector(16); "
        "col.update(rng.standard_normal((2, 5, 16))); "
        "c = col.finalize(); "
        "sa.compute_nullspace_projector_fp64(c); "
        "sa.compute_proud_basis_fp64(c, rng.standard_normal((16, 16)), rank=4); "
        f"spec = importlib.util.spec_from_file_location('tl', {str(script_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        "ap = mod.build_arg_parser(); "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Unexpected MLX eager import: {proc.stderr}"


def test_clean_anchor_covariance_collector_eq5_per_sequence_and_masks() -> None:
    rng = np.random.default_rng(42)
    d = 12
    col = CleanAnchorCovarianceCollector(d)
    x1 = rng.standard_normal((4, d))
    x2 = rng.standard_normal((10, d))
    col.update(x1)
    # Feed x2 inside a padded batch with a zero-valid-token sequence to test mask handling
    padded = np.zeros((2, 12, d), dtype=np.float64)
    padded[0, :10] = x2
    padded[1, :] = 999.0  # masked out completely
    mask = np.zeros((2, 12), dtype=np.bool_)
    mask[0, :10] = True
    col.update(padded, mask=mask)

    assert col.num_sequences == 2
    assert col.num_tokens == 14
    cov = col.finalize()
    expected = 0.5 * ((x1.T @ x1) / 4.0 + (x2.T @ x2) / 10.0)
    np.testing.assert_allclose(cov, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov, cov.T, atol=0.0)

    # NaN rejection and empty collector guard
    bad = np.zeros((2, d))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        col.update(bad)
    col.reset()
    with pytest.raises(RuntimeError, match="zero valid sequences"):
        col.finalize()


def test_nullspace_and_proud_fp64_table_s24_and_guardrails() -> None:
    assert VALID_ANTI_FORGETTING_MODES == frozenset({"none", "proud_clamped", "nullspace_lora", "mol_proud_clamped"})
    rng = np.random.default_rng(12345)
    d = 64
    u_true, _ = np.linalg.qr(rng.standard_normal((d, 12)))
    c_clean = (u_true * np.linspace(50.0, 2.0, 12)) @ u_true.T + 0.05 * np.eye(d)
    g_prev = rng.standard_normal((d, d))

    spec = compute_nullspace_projector_fp64(c_clean, energy_threshold=DEFAULT_NULLSPACE_ENERGY)
    assert spec["k_95"] <= 14
    p_perp = spec["P_perp"]
    assert float(np.max(np.abs(p_perp @ p_perp - p_perp))) < 1e-5
    assert float(np.max(np.abs(p_perp @ spec["U_k"]))) < 1e-5

    # Pure-NumPy LoRA A projection (both axis=1 [r, d_in] and axis=0 [d_in, r])
    a_r_d = rng.standard_normal((8, d)).astype(np.float32)
    a_proj_1 = project_lora_a_nullspace_np(a_r_d, p_perp, input_axis=1)
    assert float(np.max(np.abs(a_proj_1 @ spec["U_k"]))) < 1e-5
    a_proj_0 = project_lora_a_nullspace_np(a_r_d.T, p_perp, input_axis=0)
    assert float(np.max(np.abs(spec["U_k"].T @ a_proj_0))) < 1e-5

    # Exact PROUD Alg. 1 + Table S24 checks
    proud = compute_proud_basis_fp64(c_clean, g_prev, rank=16, gamma=DEFAULT_PROUD_GAMMA)
    assert proud["P"].shape == (d, 16) and proud["P"].dtype == np.float32
    assert proud["iso_max_err"] <= TABLE_S24_MAX_ERR
    assert proud["cost_rel_err"] <= TABLE_S24_MAX_ERR

    cap_proud = proud["whitened_capture"]
    cap_null = evaluate_subspace_whitened_capture_fp64(proud["K"], proud["L"], spec["evecs"][:, -16:])
    cap_rand = evaluate_subspace_whitened_capture_fp64(proud["K"], proud["L"], rng.standard_normal((d, 16)))
    assert cap_proud > cap_null and cap_proud > cap_rand

    # Guardrails: max_dim check, bad gamma, strict isometry limit
    with pytest.raises(ValueError, match="max_dim"):
        compute_proud_basis_fp64(c_clean, g_prev, rank=8, max_dim=32)
    res_override = compute_proud_basis_fp64(c_clean, g_prev, rank=8, max_dim=32, allow_large_dim=True)
    assert res_override["rank"] == 8
    with pytest.raises(ValueError, match="gamma"):
        compute_proud_basis_fp64(c_clean, g_prev, rank=8, gamma=0.0)
    with pytest.raises(ValueError, match="Table S24"):
        compute_proud_basis_fp64(c_clean, g_prev, rank=16, max_isometry_err=1e-12)


def test_mlx_adapters_clamp_nullspace_mol_and_gradients_cpu() -> None:
    import mlx.core as mx
    import mlx.nn as nn

    from fast_shared.subspace_adapter import (
        MolDisagreementClampedAdapter,
        NullspaceProjectedLoRAAdapter,
        StationaryProudClampedAdapter,
        project_lora_grad_nullspace_mx,
    )

    rng = np.random.default_rng(777)
    d = 48
    u_true, _ = np.linalg.qr(rng.standard_normal((d, 10)))
    c_clean = (u_true * np.linspace(40.0, 2.0, 10)) @ u_true.T + 0.05 * np.eye(d)
    g_prev = rng.standard_normal((d, d))
    spec = compute_nullspace_projector_fp64(c_clean, energy_threshold=0.95)
    proud = compute_proud_basis_fp64(c_clean, g_prev, rank=16, gamma=0.01)

    with mx.stream(mx.cpu):
        x_mx = mx.array(rng.standard_normal((2, 6, d)).astype(np.float32))
        yb_mx = mx.array(rng.standard_normal((2, 6, d)).astype(np.float32))

        # 1. StationaryProudClampedAdapter refuses unclamped unless forced
        with pytest.raises(ValueError, match="allow_unclamped=True"):
            StationaryProudClampedAdapter(proud["P"], d, norm_clamp_ratio=None)

        ad_proud = StationaryProudClampedAdapter(proud["P"], d, norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO)
        d0, _ = ad_proud(x_mx, yb_mx)
        mx.eval(d0)
        assert float(mx.max(mx.abs(d0)).item()) == 0.0
        assert list(ad_proud.trainable_parameters().keys()) == ["B"]

        # Blow up B by 50x -> hard clamp strictly bounds ||delta||_rms / ||y_base||_rms <= 0.15
        ad_proud.B = mx.array(rng.standard_normal((d, 16)).astype(np.float32) * 50.0)
        d_big, _ = ad_proud(x_mx, yb_mx)
        ratio = mx.sqrt(mx.mean(d_big * d_big, axis=-1)) / mx.sqrt(mx.mean(yb_mx * yb_mx, axis=-1) + 1e-6)
        mx.eval(ratio)
        assert float(mx.max(ratio).item()) <= 0.1501
        val_p, grads_p = nn.value_and_grad(
            ad_proud, lambda m: mx.mean(m(x_mx, yb_mx)[0] ** 2) + 0.005 * m.isometric_reg_sq()
        )(ad_proud)
        mx.eval(val_p, grads_p)
        assert bool(mx.all(mx.isfinite(grads_p["B"])).item())

        # 2. NullspaceProjectedLoRAAdapter: zero-init, orthogonality, grad/weight projection, exact linear merge
        ad_null = NullspaceProjectedLoRAAdapter(d, d, rank=8, scale=2.0, p_perp=spec["P_perp"], seed=11)
        dn0, _ = ad_null(x_mx, yb_mx)
        mx.eval(dn0)
        assert float(mx.max(mx.abs(dn0)).item()) == 0.0
        assert float(np.max(np.abs(np.asarray(ad_null.A) @ spec["U_k"]))) < 1e-5
        ad_null.B = mx.array(rng.standard_normal((d, 8)).astype(np.float32) * 0.2)
        d_null, _ = ad_null(x_mx, yb_mx)
        dw = ad_null.merged_delta_weight()
        d_merged = mx.matmul(x_mx, dw.T)
        mx.eval(d_null, d_merged)
        np.testing.assert_allclose(np.asarray(d_null), np.asarray(d_merged), rtol=1e-4, atol=1e-4)

        g_rand = mx.array(rng.standard_normal((8, d)).astype(np.float32))
        g_proj = ad_null.project_grad_A(g_rand)
        mx.eval(g_proj)
        assert float(np.max(np.abs(np.asarray(g_proj) @ spec["U_k"]))) < 1e-5

        # project_lora_grad_nullspace_mx with mlx_lm axis=0 [d_in, rank] in BF16 preserves dtype & orthogonality
        p_perp_mx = mx.array(spec["P_perp"], dtype=mx.float32)
        g_bf16 = mx.array(rng.standard_normal((d, 8)).astype(np.float32), dtype=mx.bfloat16)
        g_bf16_proj = project_lora_grad_nullspace_mx(g_bf16, p_perp_mx, input_axis=0)
        mx.eval(g_bf16_proj)
        assert g_bf16_proj.dtype == mx.bfloat16
        assert float(np.max(np.abs(spec["U_k"].T @ np.asarray(g_bf16_proj.astype(mx.float32))))) < 5e-2

        # 3. MolDisagreementClampedAdapter: zero-init, clamp, KL>=0, gamma in (0,1), all grads finite
        ad_mol = MolDisagreementClampedAdapter(proud["P"], d, num_groups=4, norm_clamp_ratio=0.15, seed=13)
        dm0, aux0 = ad_mol(x_mx, yb_mx)
        mx.eval(dm0, aux0["reserve_gamma"], aux0["kl_disagreement"])
        assert float(mx.max(mx.abs(dm0)).item()) == 0.0
        assert "_frozen_basis" not in ad_mol.trainable_parameters()
        assert float(mx.min(aux0["kl_disagreement"]).item()) >= -1e-6
        assert 0.0 < float(mx.min(aux0["reserve_gamma"]).item()) <= float(mx.max(aux0["reserve_gamma"]).item()) < 1.0

        ad_mol.B = mx.array(rng.standard_normal((d, 16)).astype(np.float32) * 50.0)
        dm_big, _ = ad_mol(x_mx, yb_mx)
        ratio_m = mx.sqrt(mx.mean(dm_big * dm_big, axis=-1)) / mx.sqrt(mx.mean(yb_mx * yb_mx, axis=-1) + 1e-6)
        mx.eval(ratio_m)
        assert float(mx.max(ratio_m).item()) <= 0.1501

        val_m, grads_m = nn.value_and_grad(
            ad_mol, lambda m: mx.mean((m(x_mx, yb_mx)[0] - 0.1 * yb_mx) ** 2) + 0.01 * m.isometric_reg_sq()
        )(ad_mol)
        mx.eval(val_m, grads_m)
        for name, g in grads_m.items():
            assert bool(mx.all(mx.isfinite(g)).item()), f"Non-finite gradient in MoL param {name}"


def test_train_lora_cli_anti_forgetting_config_and_nullspace_tree_projection(tmp_path: Path) -> None:
    import mlx.core as mx
    import mlx.nn as nn

    tl = _load_train_lora_module()
    ap = tl.build_arg_parser()
    base_cli = [
        "--pairs", str(tmp_path / "pairs.json"),
        "--adapter-dir", str(tmp_path / "adapters"),
        "--out-model-dir", str(tmp_path / "out"),
    ]

    # 1. Default mode is "none" (100% backwards-compatible)
    args_def = ap.parse_args(base_cli)
    cfg_def = tl.resolve_anti_forgetting_config(args_def)
    assert cfg_def == {"mode": "none", "enabled": False}

    # 2. Missing --clean-anchor-pairs rejected
    args_missing = ap.parse_args(base_cli + ["--anti-forgetting", "nullspace_lora"])
    with pytest.raises(ValueError, match="clean-anchor-pairs"):
        tl.resolve_anti_forgetting_config(args_missing)

    # 3. nullspace_lora is linearly mergeable (does not require --train-only)
    anchor_p = tmp_path / "clean.json"
    args_null = ap.parse_args(
        base_cli + ["--anti-forgetting", "nullspace_lora", "--clean-anchor-pairs", str(anchor_p)]
    )
    cfg_null = tl.resolve_anti_forgetting_config(args_null)
    assert cfg_null["enabled"] is True and cfg_null["linearly_mergeable"] is True

    # 4. proud_clamped & mol_proud_clamped reject static linear fusion (require --train-only)
    for clamped_mode in ("proud_clamped", "mol_proud_clamped"):
        args_bad = ap.parse_args(
            base_cli + ["--anti-forgetting", clamped_mode, "--clean-anchor-pairs", str(anchor_p)]
        )
        with pytest.raises(ValueError, match="--train-only"):
            tl.resolve_anti_forgetting_config(args_bad)
        args_ok = ap.parse_args(
            base_cli + ["--anti-forgetting", clamped_mode, "--clean-anchor-pairs", str(anchor_p), "--train-only"]
        )
        cfg_ok = tl.resolve_anti_forgetting_config(args_ok)
        assert cfg_ok["mode"] == clamped_mode and cfg_ok["linearly_mergeable"] is False

    # 5. Hyperparameter guards
    args_bad_e = ap.parse_args(
        base_cli + ["--anti-forgetting", "nullspace_lora", "--clean-anchor-pairs", str(anchor_p), "--nullspace-energy", "1.0"]
    )
    with pytest.raises(ValueError, match="nullspace-energy"):
        tl.resolve_anti_forgetting_config(args_bad_e)

    # 6. Nullspace grad & weight tree projection on synthetic mlx_lm-layout LoRA module (CPU stream)
    rng = np.random.default_rng(99)
    d = 24
    u_true, _ = np.linalg.qr(rng.standard_normal((d, 6)))
    c_clean = (u_true * np.linspace(30.0, 2.0, 6)) @ u_true.T + 0.05 * np.eye(d)
    spec = compute_nullspace_projector_fp64(c_clean, energy_threshold=0.95)

    class _FakeLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_a = mx.array(rng.standard_normal((d, 4)).astype(np.float32))
            self.lora_b = mx.zeros((4, d), dtype=mx.float32)

    class _FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = _FakeLoRA()

    with mx.stream(mx.cpu):
        fm = _FakeModel()
        p_map = {d: mx.array(spec["P_perp"], dtype=mx.float32)}
        n_proj = tl.project_lora_model_weights_nullspace(fm, p_map)
        assert n_proj == 1
        mx.eval(fm.proj.lora_a)
        assert float(np.max(np.abs(spec["U_k"].T @ np.asarray(fm.proj.lora_a)))) < 1e-5

        grads = {"proj": {"lora_a": mx.array(rng.standard_normal((d, 4)).astype(np.float32)), "lora_b": mx.ones((4, d))}}
        g_out = tl.project_lora_tree_grads_nullspace(grads, p_map)
        mx.eval(g_out["proj"]["lora_a"])
        assert float(np.max(np.abs(spec["U_k"].T @ np.asarray(g_out["proj"]["lora_a"])))) < 1e-5
