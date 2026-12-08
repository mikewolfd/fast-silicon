"""Pure-CPU FP64/NumPy tests for parameter-free PROUD OAS whitening regularization (`fs-ciex`)."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from fast_shared.subspace_adapter import (
    DEFAULT_PROUD_GAMMA,
    DEFAULT_RESIDUAL_CLAMP_RATIO,
    TABLE_S24_MAX_ERR,
    VALID_PROUD_SHRINKAGE_MODES,
    CleanAnchorCovarianceCollector,
    compute_oas_shrinkage_fp64,
    compute_proud_basis_fp64,
)


def test_zero_mlx_eager_import_proud_oas_cpu() -> None:
    code = (
        "import sys, numpy as np; "
        "import fast_shared.subspace_adapter as sa; "
        "rng = np.random.default_rng(7); "
        "col = sa.CleanAnchorCovarianceCollector(32); "
        "col.update(rng.standard_normal((8, 6, 32))); "
        "c_cent, mu = col.finalize_centered(); "
        "assert mu.shape == (32,); "
        "info = sa.compute_oas_shrinkage_fp64(c_cent, col.num_sequences); "
        "assert 0.0 < info['rho_oas'] <= 1.0; "
        "proud = sa.compute_proud_basis_fp64("
        "    c_cent, rng.standard_normal((32, 32)), rank=8, shrinkage_mode='oas', n_samples=col.num_sequences"
        "); "
        "assert proud['shrinkage_mode'] == 'oas'; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Unexpected MLX eager import or error: {proc.stderr}"


def test_collector_centered_and_oas_formula_invariants_cpu() -> None:
    rng = np.random.default_rng(42)
    d = 24
    col = CleanAnchorCovarianceCollector(d)
    shift = rng.standard_normal(d) * 3.0
    seqs = [rng.standard_normal((8, d)) + shift[None, :] for _ in range(10)]
    for s in seqs:
        col.update(s)

    c_raw = col.finalize()
    c_cent, mu = col.finalize_centered()
    assert mu.shape == (d,)
    # Exact algebraic decomposition: C_clean == C_centered + mu mu^T
    np.testing.assert_allclose(c_raw, c_cent + np.outer(mu, mu), rtol=1e-12, atol=1e-12)
    # Centering strips the giant rank-1 mean shift so effective rank rises cleanly
    info_raw = compute_oas_shrinkage_fp64(c_raw, col.num_sequences)
    info_cent = compute_oas_shrinkage_fp64(c_cent, col.num_sequences)
    assert info_cent["effective_rank"] > info_raw["effective_rank"] * 2.0

    # Isotropic null Sigma = I_512, n = 100 -> rho_oas >= 0.98
    x_iso = rng.standard_normal((100, 512))
    c_iso = (x_iso.T @ x_iso) / 100.0
    iso_info = compute_oas_shrinkage_fp64(c_iso, 100)
    assert iso_info["rho_oas"] >= 0.98

    # Exact scalar identity and zero matrix -> rho_oas == 1.0
    assert compute_oas_shrinkage_fp64(5.0 * np.eye(16), 20)["rho_oas"] == 1.0
    assert compute_oas_shrinkage_fp64(np.zeros((16, 16)), 20)["rho_oas"] == 1.0

    # Guardrails
    assert VALID_PROUD_SHRINKAGE_MODES == frozenset({"fixed", "oas"})
    with pytest.raises(ValueError, match="n_samples"):
        compute_oas_shrinkage_fp64(c_cent, 0)
    with pytest.raises(ValueError, match="n_samples"):
        compute_oas_shrinkage_fp64(c_cent, True)
    with pytest.raises(ValueError, match="finite"):
        bad = c_cent.copy()
        bad[0, 0] = np.nan
        compute_oas_shrinkage_fp64(bad, 10)


def test_proud_oas_cuts_whitening_blowup_and_preserves_table_s24_cpu() -> None:
    """PROUD OAS cuts ||L^{-T}||_2 >= 2x vs fixed gamma=0.01, conserves trace, and passes Table S24."""
    rng = np.random.default_rng(20261208)
    d = 256
    n_seq = 48
    # Realistic LLM calibration activation spectrum: power-law eigenvalues with small-sample rank deficiency (n < d)
    eig_sqrt = np.sqrt(np.concatenate([np.geomspace(25.0, 0.5, 24), np.full(d - 24, 0.05)]))
    x_clean = rng.standard_normal((n_seq, d)) * eig_sqrt[None, :]
    x_ood = rng.standard_normal((128, d)) * np.sqrt(0.5)  # OOD with energy in finite-sample nullspace
    c_clean = (x_clean.T @ x_clean) / float(n_seq)
    c_clean = 0.5 * (c_clean + c_clean.T)
    g_prev = rng.standard_normal((128, d))

    proud_fix = compute_proud_basis_fp64(
        c_clean, g_prev, rank=16, gamma=DEFAULT_PROUD_GAMMA, shrinkage_mode="fixed"
    )
    proud_oas = compute_proud_basis_fp64(
        c_clean, g_prev, rank=16, shrinkage_mode="oas", n_samples=n_seq
    )

    assert proud_fix["shrinkage_mode"] == "fixed" and proud_fix["oas_rho"] is None
    assert proud_oas["shrinkage_mode"] == "oas" and proud_oas["n_samples"] == n_seq
    assert proud_oas["oas_rho"] is not None and 0.0 < proud_oas["oas_rho"] <= 1.0

    # Exact trace conservation under OAS: tr(M_OAS) == tr(C_clean)
    np.testing.assert_allclose(float(np.trace(proud_oas["M"])), float(np.trace(c_clean)), rtol=1e-12, atol=1e-12)

    # Exact Table S24 isometry checks <= 5e-4
    assert proud_oas["iso_max_err"] <= TABLE_S24_MAX_ERR
    assert proud_oas["cost_rel_err"] <= TABLE_S24_MAX_ERR
    assert proud_oas["iso_max_err"] <= proud_fix["iso_max_err"] * 2.0 + 1e-7

    # Exact whitening spectral norm ||L^{-T}||_2 = 1 / sqrt(lambda_min(M)) cut >= 2x
    l_inv_fix = 1.0 / math.sqrt(float(np.linalg.eigvalsh(proud_fix["M"])[0]))
    l_inv_oas = 1.0 / math.sqrt(float(np.linalg.eigvalsh(proud_oas["M"])[0]))
    cut_ratio = l_inv_fix / l_inv_oas
    assert cut_ratio >= 2.0, f"Expected >= 2x cut in ||L^-T||_2, got {cut_ratio:.2f}x"

    # Cross-check against explicit matrix inverse spectral norm
    l_inv_oas_exact = float(np.linalg.norm(np.linalg.inv(proud_oas["L"].T), ord=2))
    np.testing.assert_allclose(l_inv_oas, l_inv_oas_exact, rtol=1e-10, atol=1e-10)

    # OOD latent projection blowup ||x_ood @ P||_rms drops cleanly by >= 2x
    z_ood_fix = float(np.sqrt(np.mean((x_ood @ proud_fix["P"].astype(np.float64)) ** 2)))
    z_ood_oas = float(np.sqrt(np.mean((x_ood @ proud_oas["P"].astype(np.float64)) ** 2)))
    assert z_ood_fix / max(z_ood_oas, 1e-12) >= 2.0

    # Validation guardrails for OAS mode
    with pytest.raises(ValueError, match="shrinkage_mode"):
        compute_proud_basis_fp64(c_clean, g_prev, rank=8, shrinkage_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_samples"):
        compute_proud_basis_fp64(c_clean, g_prev, rank=8, shrinkage_mode="oas")
    with pytest.raises(ValueError, match="min_oas_rho"):
        compute_proud_basis_fp64(c_clean, g_prev, rank=8, shrinkage_mode="oas", n_samples=n_seq, min_oas_rho=1.5)


def test_proud_oas_composes_with_mandatory_015_clamp_and_zero_ood_drift_cpu() -> None:
    """Verify PROUD OAS basis composes cleanly with 0.15x RMS clamp on MLX CPU stream (zero Metal GPU)."""
    import mlx.core as mx
    import mlx.nn as nn

    from fast_shared.subspace_adapter import (
        MolDisagreementClampedAdapter,
        StationaryProudClampedAdapter,
    )

    rng = np.random.default_rng(31415)
    d = 64
    n_seq = 24
    eig_sqrt = np.sqrt(np.concatenate([np.geomspace(20.0, 1.0, 10), np.full(d - 10, 0.05)]))
    x_clean = rng.standard_normal((n_seq, d)) * eig_sqrt[None, :]
    c_clean = (x_clean.T @ x_clean) / float(n_seq)
    g_prev = rng.standard_normal((d, d))

    proud_oas = compute_proud_basis_fp64(c_clean, g_prev, rank=16, shrinkage_mode="oas", n_samples=n_seq)

    with mx.stream(mx.cpu):
        # Strictly enforce mandatory clamp
        with pytest.raises(ValueError, match="allow_unclamped=True"):
            StationaryProudClampedAdapter(proud_oas["P"], d, norm_clamp_ratio=None)

        ad = StationaryProudClampedAdapter(proud_oas["P"], d, norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO)
        ad_mol = MolDisagreementClampedAdapter(
            proud_oas["P"], d, num_groups=4, norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO, seed=11
        )

        x_ood_np = rng.standard_normal((4, 8, d)).astype(np.float32)
        y_base_np = rng.standard_normal((4, 8, d)).astype(np.float32)
        x_ood = mx.array(x_ood_np)
        y_base = mx.array(y_base_np)

        # 1. Exact 0.00 pp OOD drift at initialization (B = 0)
        d_init, _ = ad(x_ood, y_base)
        dm_init, _ = ad_mol(x_ood, y_base)
        mx.eval(d_init, dm_init)
        assert float(mx.max(mx.abs(d_init)).item()) == 0.0
        assert float(mx.max(mx.abs(dm_init)).item()) == 0.0

        # 2. Hard 0.15x RMS clamp holds under 50x weight blowup + finite gradients
        ad.B = mx.array((rng.standard_normal((d, 16)) * 50.0).astype(np.float32))
        d_big, _ = ad(x_ood, y_base)
        ratio = mx.sqrt(mx.mean(d_big * d_big, axis=-1)) / mx.sqrt(mx.mean(y_base * y_base, axis=-1) + 1e-6)
        mx.eval(ratio)
        assert float(mx.max(ratio).item()) <= 0.1501

        val, grads = nn.value_and_grad(
            ad, lambda m: mx.mean(m(x_ood, y_base)[0] ** 2) + 0.005 * m.isometric_reg_sq()
        )(ad)
        mx.eval(val, grads)
        assert bool(mx.all(mx.isfinite(grads["B"])).item())

        ad_mol.B = mx.array((rng.standard_normal((d, 16)) * 50.0).astype(np.float32))
        dm_big, _ = ad_mol(x_ood, y_base)
        ratio_m = mx.sqrt(mx.mean(dm_big * dm_big, axis=-1)) / mx.sqrt(mx.mean(y_base * y_base, axis=-1) + 1e-6)
        mx.eval(ratio_m)
        assert float(mx.max(ratio_m).item()) <= 0.1501
