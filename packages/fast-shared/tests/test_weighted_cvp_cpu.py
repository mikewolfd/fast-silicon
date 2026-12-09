"""Unit tests for zero-MLX diagonal-H_ii weighted CVP & SAGE ESG_d (E8 + L5-R4)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from fast_shared.weighted_cvp import (
    DEFAULT_H_DIAG_DAMP_RATIO,
    DEFAULT_H_DIAG_EPS,
    DEFAULT_WEIGHTED_E8_ALPHA_GRID_2B,
    DEFAULT_WEIGHTED_E8_ALPHA_GRID_3B,
    DEFAULT_WEIGHTED_L5_ALPHA_GRID_R4,
    FwhtGateDecision,
    WeightedHDiagAccumulator,
    apply_swiglu_esg_permutation,
    compute_esg_permutation,
    nearest_d8_bounded_weighted,
    nearest_e8_bounded_weighted,
    normalize_h_diag_blocks,
    quantize_e8_weighted_cvp,
    quantize_l5_r4_weighted_cvp,
    select_fwht_vs_zero_fwht,
    validate_h_diag,
    weighted_group_scale,
    weighted_h_error,
)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# 1. Zero-MLX Eager Import Isolation (Including CPU E8 & L5-R4 Quantization!)
# ---------------------------------------------------------------------------


def test_weighted_cvp_zero_mlx_import_isolation() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "packages" / "fast-shared" / "src")
    code = (
        "import sys\n"
        "import numpy as np\n"
        "import fast_shared.weighted_cvp as wc\n"
        "assert 'mlx' not in sys.modules, f'mlx eagerly imported: {[k for k in sys.modules if \"mlx\" in k]}'\n"
        "assert 'mlx.core' not in sys.modules\n"
        "rng = np.random.default_rng(1)\n"
        "w = rng.standard_normal((2, 4, 64)).astype(np.float32) * 0.1\n"
        "h = np.exp(rng.standard_normal(64)).astype(np.float32)\n"
        "h_v = wc.validate_h_diag(h, 64)\n"
        "perm, inv = wc.compute_esg_permutation(h_v, 8)\n"
        "acc = wc.WeightedHDiagAccumulator(64)\n"
        "acc.update(np.ones((4, 64), dtype=np.float32))\n"
        "h_acc = acc.finalize()\n"
        "assert h_acc.shape == (64,) and h_acc.dtype == np.float32\n"
        "c2, s2 = wc.quantize_e8_weighted_cvp(w, h_v, bits=2, alpha_grid=(0.95,))\n"
        "assert c2.shape == (2, 4, 4) and s2.shape == (2, 4, 1)\n"
        "f_l5 = wc.quantize_l5_r4_weighted_cvp(w, h_v, alpha_grid=(3.5,))\n"
        "assert f_l5.shape == (2, 4, 6)\n"
        "assert 'mlx' not in sys.modules\n"
        "assert 'mlx.core' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


# ---------------------------------------------------------------------------
# 2. `validate_h_diag` & `normalize_h_diag_blocks`
# ---------------------------------------------------------------------------


def test_validate_h_diag_valid_floor_and_fail_closed() -> None:
    h_raw = np.array([0.0, 1e-20, 1.5, 42.25], dtype=np.float64)
    h_out = validate_h_diag(h_raw, 4)
    assert h_out.dtype == np.float32
    assert h_out.flags["C_CONTIGUOUS"]
    assert h_out.shape == (4,)
    assert float(h_out[0]) == pytest.approx(DEFAULT_H_DIAG_EPS)
    assert float(h_out[1]) == pytest.approx(DEFAULT_H_DIAG_EPS)
    assert float(h_out[2]) == pytest.approx(1.5)
    assert float(h_out[3]) == pytest.approx(42.25)

    h_zero = validate_h_diag(np.zeros((16,), dtype=np.float32), 16)
    assert h_zero.dtype == np.float32
    assert np.all(h_zero == np.float32(DEFAULT_H_DIAG_EPS))

    h_base = np.array([10.0, 0.0, 2.0, 4.0], dtype=np.float64)
    h_damped = validate_h_diag(h_base, 4, damp_ratio=DEFAULT_H_DIAG_DAMP_RATIO)
    expected = (h_base + DEFAULT_H_DIAG_DAMP_RATIO * float(np.mean(h_base))).astype(np.float32)
    assert np.allclose(h_damped, expected, rtol=1e-6, atol=1e-7)

    with pytest.raises(ValueError, match="positive integer"):
        validate_h_diag(np.ones((4,)), 0)
    with pytest.raises(ValueError, match="length K=8"):
        validate_h_diag(np.ones((4,)), 8)
    with pytest.raises(ValueError, match="1D h_diag"):
        validate_h_diag(np.ones((2, 4)), 4)
    with pytest.raises(ValueError, match="finite"):
        validate_h_diag(np.array([1.0, np.nan, 2.0, 3.0]), 4)
    with pytest.raises(ValueError, match="finite"):
        validate_h_diag(np.array([1.0, np.inf, 2.0, 3.0]), 4)
    with pytest.raises(ValueError, match="non-negative"):
        validate_h_diag(np.array([1.0, -1e-6, 2.0, 3.0]), 4)
    with pytest.raises(ValueError, match="overflows float32"):
        validate_h_diag(np.array([1e300, 1.0, 1.0, 1.0], dtype=np.float64), 4)
    with pytest.raises(ValueError, match="eps"):
        validate_h_diag(np.ones((4,)), 4, eps=0.0)
    with pytest.raises(ValueError, match="damp_ratio"):
        validate_h_diag(np.ones((4,)), 4, damp_ratio=-0.01)


def test_normalize_h_diag_blocks_e8_and_l5_invariants() -> None:
    rng = np.random.default_rng(20261208)
    h = np.exp(rng.standard_normal(256) * 2.5)
    for vec_dim in (8, 32):
        om_cvp, om_ev = normalize_h_diag_blocks(h, group_size=64, vec_dim=vec_dim)
        assert om_cvp.shape == (4, 64 // vec_dim, vec_dim)
        assert om_ev.shape == (4, 64 // vec_dim, vec_dim)
        assert np.allclose(np.mean(om_cvp, axis=-1), 1.0, atol=1e-12)
        assert np.allclose(np.mean(om_ev, axis=(1, 2)), 1.0, atol=1e-12)
        assert np.all(om_cvp > 0.0) and np.all(om_ev > 0.0)

    om_c0, om_e0 = normalize_h_diag_blocks(np.zeros(128, dtype=np.float32), group_size=64, vec_dim=8)
    assert np.allclose(om_c0, 1.0) and np.allclose(om_e0, 1.0)

    with pytest.raises(ValueError, match="divisible by group_size"):
        normalize_h_diag_blocks(np.ones(96), group_size=64, vec_dim=8)
    with pytest.raises(ValueError, match="positive multiple"):
        normalize_h_diag_blocks(np.ones(64), group_size=64, vec_dim=12)


# ---------------------------------------------------------------------------
# 3. SAGE `ESG_d` Permutation & SwiGLU Exact Functional Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_dim,block_dim", [(64, 8), (128, 8), (256, 32), (1024, 8), (1024, 32)])
def test_compute_esg_permutation_bijection_stratification_and_anisotropy(
    k_dim: int, block_dim: int
) -> None:
    rng = np.random.default_rng(1000 + k_dim + block_dim)
    h_diag = np.exp(rng.standard_normal(k_dim) * 1.8).astype(np.float32)

    perm, inv_perm = compute_esg_permutation(h_diag, block_dim)
    assert perm.dtype == np.int64 and inv_perm.dtype == np.int64
    assert perm.shape == (k_dim,) and inv_perm.shape == (k_dim,)
    assert np.array_equal(np.sort(perm), np.arange(k_dim, dtype=np.int64))
    assert np.array_equal(perm[inv_perm], np.arange(k_dim, dtype=np.int64))
    assert np.array_equal(inv_perm[perm], np.arange(k_dim, dtype=np.int64))

    h_perm = h_diag[perm].reshape(k_dim // block_dim, block_dim)
    assert np.all(h_perm[:, :-1] >= h_perm[:, 1:])

    def _gamma_d(h_vec: np.ndarray) -> float:
        blk = h_vec.astype(np.float64).reshape(-1, block_dim)
        arith = np.mean(blk, axis=-1)
        geom = np.exp(np.mean(np.log(np.maximum(blk, 1e-30)), axis=-1))
        return float(0.5 * np.mean(np.log2(arith / geom)))

    order_eg = np.argsort(-h_diag.astype(np.float64), kind="stable")
    assert _gamma_d(h_diag[perm]) > _gamma_d(h_diag[order_eg]) * 5.0

    with pytest.raises(ValueError, match="divisible by block_dim"):
        compute_esg_permutation(np.ones(70, dtype=np.float32), 8)
    with pytest.raises(ValueError, match="block_dim"):
        compute_esg_permutation(np.ones(64, dtype=np.float32), 0)


def test_apply_swiglu_esg_permutation_exact_invariance_2d_and_3d() -> None:
    rng = np.random.default_rng(20261209)
    h_dim, inter_dim = 64, 128
    x = rng.standard_normal((12, h_dim)).astype(np.float64)
    w_gate = rng.standard_normal((inter_dim, h_dim)).astype(np.float64) * 0.1
    w_up = rng.standard_normal((inter_dim, h_dim)).astype(np.float64) * 0.1
    w_down = rng.standard_normal((h_dim, inter_dim)).astype(np.float64) * 0.1
    h_down = np.exp(rng.standard_normal(inter_dim) * 1.5).astype(np.float32)

    y_ref = (_silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T

    for block_dim in (8, 32):
        wg_p, wu_p, wd_p, hd_p, perm, inv_perm = apply_swiglu_esg_permutation(
            w_gate, w_up, w_down, h_down, block_dim=block_dim, return_perm=True
        )
        assert np.array_equal(wg_p, w_gate[perm, :])
        assert np.array_equal(wu_p, w_up[perm, :])
        assert np.array_equal(wd_p, w_down[:, perm])
        assert np.array_equal(hd_p, validate_h_diag(h_down, inter_dim)[perm])
        assert np.array_equal(wg_p[inv_perm, :], w_gate)

        y_perm = (_silu(x @ wg_p.T) * (x @ wu_p.T)) @ wd_p.T
        assert float(np.max(np.abs(y_ref - y_perm))) < 1e-13

    wg4, wu4, wd4, hd4 = apply_swiglu_esg_permutation(w_gate, w_up, w_down, h_down, block_dim=8)
    assert wg4.shape == w_gate.shape and wu4.shape == w_up.shape
    assert wd4.shape == w_down.shape and hd4.shape == (inter_dim,)

    e_dim = 3
    wg3 = rng.standard_normal((e_dim, inter_dim, h_dim)).astype(np.float32) * 0.1
    wu3 = rng.standard_normal((e_dim, inter_dim, h_dim)).astype(np.float32) * 0.1
    wd3 = rng.standard_normal((e_dim, h_dim, inter_dim)).astype(np.float32) * 0.1
    wg3_p, wu3_p, wd3_p, _ = apply_swiglu_esg_permutation(wg3, wu3, wd3, h_down, block_dim=8)
    for e in range(e_dim):
        y3_ref = (_silu(x.astype(np.float32) @ wg3[e].T) * (x.astype(np.float32) @ wu3[e].T)) @ wd3[e].T
        y3_p = (_silu(x.astype(np.float32) @ wg3_p[e].T) * (x.astype(np.float32) @ wu3_p[e].T)) @ wd3_p[e].T
        assert float(np.max(np.abs(y3_ref - y3_p))) < 1e-5

    with pytest.raises(ValueError, match="must match"):
        apply_swiglu_esg_permutation(w_gate, w_up[:64], w_down, h_down)
    with pytest.raises(ValueError, match="Intermediate dim mismatch"):
        apply_swiglu_esg_permutation(w_gate, w_up, w_down[:, :64], h_down)


# ---------------------------------------------------------------------------
# 4. Closed-Form `weighted_group_scale`, `weighted_h_error` & `select_fwht_vs_zero_fwht`
# ---------------------------------------------------------------------------


def test_weighted_group_scale_exact_optimality_and_fallbacks() -> None:
    rng = np.random.default_rng(42)
    w = rng.standard_normal((16, 64))
    q = rng.standard_normal((16, 64))
    h = np.exp(rng.standard_normal((16, 64)) * 2.0)

    s_opt = weighted_group_scale(w, q, h)
    assert s_opt.shape == (16,) and s_opt.dtype == np.float64

    base_err = np.sum(h * (w - s_opt[:, None] * q) ** 2, axis=-1)
    for delta in (-1e-2, 1e-2, -1e-4, 1e-4):
        pert_err = np.sum(h * (w - (s_opt + delta)[:, None] * q) ** 2, axis=-1)
        assert np.all(pert_err >= base_err - 1e-12)

    s_1d = weighted_group_scale(w[0], q[0], h[0])
    assert isinstance(s_1d, float)
    assert float(s_1d) == pytest.approx(float(s_opt[0]), rel=1e-12)

    s_fb = weighted_group_scale(w[0], q[0], np.zeros(64))
    s_unw = float(np.sum(w[0] * q[0]) / np.sum(q[0] * q[0]))
    assert float(s_fb) == pytest.approx(s_unw, rel=1e-12)

    assert float(weighted_group_scale(w[0], np.zeros(64), h[0])) == 0.0

    s_f16 = weighted_group_scale(w[0] * 1e6, np.ones(64) * 1e-3, h[0], clamp_f16=True)
    assert isinstance(s_f16, np.float16) and math.isfinite(float(s_f16))


def test_select_fwht_vs_zero_fwht_and_weighted_h_error() -> None:
    d_win = select_fwht_vs_zero_fwht(0.75, 1.0)
    assert isinstance(d_win, FwhtGateDecision)
    assert d_win.use_zero_fwht is True and bool(d_win) is True
    assert d_win.input_transform == "none"
    assert d_win.err_ratio == pytest.approx(0.75)

    assert select_fwht_vs_zero_fwht(1.0, 1.0).use_zero_fwht is True
    assert select_fwht_vs_zero_fwht(1.05, 1.0).use_zero_fwht is False
    assert select_fwht_vs_zero_fwht(1.05, 1.0).input_transform == "fwht64"
    d_margin = select_fwht_vs_zero_fwht(1.05, 1.0, tie_margin=0.05)
    assert d_margin.use_zero_fwht is True and d_margin.to_dict()["input_transform"] == "none"
    assert select_fwht_vs_zero_fwht(0.0, 0.0).use_zero_fwht is True
    assert select_fwht_vs_zero_fwht(1e-6, 0.0).use_zero_fwht is False

    with pytest.raises(ValueError, match="h_err_zero_fwht"):
        select_fwht_vs_zero_fwht(-0.1, 1.0)
    with pytest.raises(ValueError, match="h_err_fwht"):
        select_fwht_vs_zero_fwht(1.0, float("nan"))
    with pytest.raises(ValueError, match="tie_margin"):
        select_fwht_vs_zero_fwht(1.0, 1.0, tie_margin=-0.01)

    w_ref = np.array([[1.0, 2.0, 3.0, 4.0]])
    w_hat = np.array([[1.5, 2.0, 1.0, 4.0]])
    h = np.array([10.0, 1.0, 0.5, 2.0], dtype=np.float32)
    assert weighted_h_error(w_ref, w_hat, h) == pytest.approx(10.0 * 0.25 + 0.5 * 4.0, rel=1e-6)


# ---------------------------------------------------------------------------
# 5. Exact Global Optimality of Weighted Bounded D8 & E8 CVP (Brute-Force Check)
# ---------------------------------------------------------------------------


def test_nearest_e8_bounded_weighted_matches_65536_brute_force_global_optimum() -> None:
    """Certify 0.0 gap vs exhaustive search over all 65,536 points of E8-2b codebook."""
    rng = np.random.default_rng(20261210)
    # Build all 32,768 even-parity u in {0,1,2,3}^8 across both cosets = 65,536 points
    grid = np.indices((4, 4, 4, 4, 4, 4, 4, 4), dtype=np.int32).reshape(8, -1).T
    u_even = grid[(np.sum(grid, axis=1) & 1) == 0]
    assert u_even.shape == (32768, 8)
    y_all = np.concatenate([u_even.astype(np.float64) - 1.75, u_even.astype(np.float64) - 1.25], axis=0)
    assert y_all.shape == (65536, 8)

    v = rng.standard_normal((16, 8)) * 1.4
    om = np.exp(rng.standard_normal((16, 8)) * 2.5)
    y_got, u_got, c_got = nearest_e8_bounded_weighted(v, bits=2, symmetric=True, weights=om)

    assert np.all((np.sum(u_got, axis=-1) & 1) == 0)
    for i in range(v.shape[0]):
        got_err = float(np.sum(om[i] * ((v[i] - y_got[i]) ** 2)))
        bf_errs = np.sum(om[i][None, :] * ((v[i][None, :] - y_all) ** 2), axis=1)
        bf_min = float(np.min(bf_errs))
        assert got_err <= bf_min + 1e-12, f"vec {i}: got={got_err}, bf={bf_min}"
        # Verify reconstruction identity y = u + shift + 0.5*coset
        expected_y = u_got[i].astype(np.float64) + (-1.75 + 0.5 * float(c_got[i]))
        assert np.allclose(y_got[i], expected_y, atol=1e-12)

    # Also verify nearest_d8_bounded_weighted for bits=3 bounds [0, 7]
    u_d8 = nearest_d8_bounded_weighted(v * 2.5 + 3.5, 0, 7, weights=om)
    assert np.all((u_d8 >= 0) & (u_d8 <= 7))
    assert np.all((np.sum(u_d8, axis=-1) & 1) == 0)


# ---------------------------------------------------------------------------
# 6. End-to-End E8-2b / E8-3b & L5-R4 Weighted CVP: Distortion Win & Unmodified Decode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [2, 3])
def test_quantize_e8_weighted_cvp_beats_unweighted_and_decodes_unmodified(bits: int) -> None:
    import mlx.core as mx
    from fast_shared.e8_lattice import (
        dequantize_e8_np,
        gather_qmm_e8,
        gather_qmm_e8_cl1152,
        pack_e8_2b_cl1152_mx,
        quantize_e8_block,
    )

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(300 + bits)
        e_dim, n_dim, k_dim = 2, 16, 128
        w = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.15).astype(np.float32)
        # Strong 1000x channel curvature anisotropy (simulating Qwen3.5 o_proj / out_proj)
        h_diag = np.exp(rng.standard_normal(k_dim) * 2.5).astype(np.float32)

        # 1. h_diag=None matches non-companded e8_lattice.quantize_e8_block bit-identically!
        c_none, s_none = quantize_e8_weighted_cvp(w, None, bits=bits, symmetric=True, use_gpu=False)
        c_ref, s_ref = quantize_e8_block(w, bits=bits, symmetric=True, compand_mode="none")
        mx.eval(c_ref, s_ref)  # guard: allow-eval
        assert np.array_equal(c_none, np.asarray(c_ref, dtype=np.uint32))
        assert np.array_equal(s_none.view(np.uint16), np.asarray(s_ref, dtype=np.float16).view(np.uint16))

        # 2. Weighted CVP cuts H-weighted error dramatically vs unweighted E8!
        c_w, s_w = quantize_e8_weighted_cvp(w, h_diag, bits=bits, symmetric=True, use_gpu=False)
        deq_unw = dequantize_e8_np(c_none, s_none, bits=bits, symmetric=True)
        deq_w = dequantize_e8_np(c_w, s_w, bits=bits, symmetric=True)
        err_unw = weighted_h_error(w, deq_unw, h_diag)
        err_w = weighted_h_error(w, deq_w, h_diag)
        assert err_w < err_unw * 0.55, f"bits={bits}: err_w={err_w} vs err_unw={err_unw}"

        # 3. Unmodified gather_qmm_e8 (& gather_qmm_e8_cl1152 for 2b) decodes bit-accurately!
        x_np = (rng.standard_normal((2, k_dim)) * 0.25).astype(np.float32)
        x_mx = mx.array(x_np, dtype=mx.float32)  # guard: allow-fp32
        rhs = mx.array([[0, 1], [1, 0]], dtype=mx.uint32)
        c_mx = mx.array(c_w, dtype=mx.uint32)
        s_mx = mx.array(s_w, dtype=mx.float16)
        y_got = gather_qmm_e8(x_mx, c_mx, s_mx, rhs, bits=bits, symmetric=True)
        mx.eval(y_got)  # guard: allow-eval

        y_ref = np.zeros((2, 2, n_dim), dtype=np.float32)
        for b in range(2):
            for t in range(2):
                e_id = int(rhs[b, t].item())
                y_ref[b, t] = x_np[b] @ deq_w[e_id].T
        rel_err = float(np.linalg.norm(np.asarray(y_got) - y_ref) / (np.linalg.norm(y_ref) + 1e-12))
        assert rel_err < 1e-5, f"bits={bits} gather_qmm_e8 rel_err={rel_err}"

        if bits == 2:
            cl_mx = pack_e8_2b_cl1152_mx(c_mx, s_mx)
            y_cl = gather_qmm_e8_cl1152(x_mx, cl_mx, rhs, n_dim=n_dim, symmetric=True)
            mx.eval(y_cl)  # guard: allow-eval
            rel_cl = float(np.linalg.norm(np.asarray(y_cl) - y_ref) / (np.linalg.norm(y_ref) + 1e-12))
            assert rel_cl < 1e-5, f"cl1152 rel_err={rel_cl}"

        # 4. ESG_8 opt-in matches explicit permutation identically
        perm, inv_perm = compute_esg_permutation(h_diag, 8)
        c_esg, s_esg = quantize_e8_weighted_cvp(
            w, h_diag, bits=bits, symmetric=True, use_esg=True, use_gpu=False
        )
        c_exp, s_exp = quantize_e8_weighted_cvp(
            w[:, :, perm], h_diag[perm], bits=bits, symmetric=True, use_esg=False, use_gpu=False
        )
        assert np.array_equal(c_esg, c_exp)
        assert np.array_equal(s_esg.view(np.uint16), s_exp.view(np.uint16))
        deq_esg_unperm = dequantize_e8_np(c_esg, s_esg, bits=bits, symmetric=True)[:, :, inv_perm]
        assert weighted_h_error(w, deq_esg_unperm, h_diag) < err_unw * 0.6

        # Fail-closed validation
        with pytest.raises(ValueError, match="use_esg=True requires h_diag"):
            quantize_e8_weighted_cvp(w, None, bits=bits, use_esg=True)
    finally:
        mx.set_default_device(prev_dev)


def test_quantize_l5_r4_weighted_cvp_beats_unweighted_and_decodes_unmodified() -> None:
    import mlx.core as mx
    from fast_shared.l5_lattice import (
        dequantize_l5_fused_g64_np,
        is_in_l5_int,
        unpack_l5_fused_g64,
    )
    from fast_shared.l5_metal import gather_qmm_l5

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(20261211)
        e_dim, n_dim, k_dim = 2, 8, 128
        w = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.15).astype(np.float32)
        h_diag = np.exp(rng.standard_normal(k_dim) * 2.5).astype(np.float32)

        fused_unw = quantize_l5_r4_weighted_cvp(
            w, None, symmetric=True, use_subgain=True, use_gpu=False
        )
        fused_w = quantize_l5_r4_weighted_cvp(
            w, h_diag, symmetric=True, use_subgain=True, use_gpu=False
        )
        assert fused_w.dtype == np.uint32
        assert fused_w.shape == (e_dim, n_dim, (k_dim // 64) * 6)

        # Verify every single 32D lattice point is a certified member of L_5 cap [0, 16)^32
        p_int, z_tilde, _h, _m, _a, _sc, _q = unpack_l5_fused_g64(fused_w, box_bits=4)
        assert np.all((p_int >= 0) & (p_int <= 15))
        assert np.all((z_tilde >= 0) & (z_tilde <= 3))
        assert bool(np.all(is_in_l5_int(p_int, k_level=5)))

        deq_unw = dequantize_l5_fused_g64_np(fused_unw, box_bits=4, symmetric=True, use_subgain=True)
        deq_w = dequantize_l5_fused_g64_np(fused_w, box_bits=4, symmetric=True, use_subgain=True)
        err_unw = weighted_h_error(w, deq_unw, h_diag)
        err_w = weighted_h_error(w, deq_w, h_diag)
        assert err_w < err_unw * 0.55, f"L5-R4 err_w={err_w} vs err_unw={err_unw}"

        # Unmodified gather_qmm_l5 decodes bit-accurately!
        x_np = (rng.standard_normal((2, k_dim)) * 0.25).astype(np.float32)
        x_mx = mx.array(x_np, dtype=mx.float32)  # guard: allow-fp32
        rhs = mx.array([[0, 1], [1, 0]], dtype=mx.uint32)
        y_got = gather_qmm_l5(
            x_mx,
            mx.array(fused_w, dtype=mx.uint32),
            rhs,
            box_bits=4,
            symmetric=True,
            use_subgain=True,
        )
        mx.eval(y_got)  # guard: allow-eval

        y_ref = np.zeros((2, 2, n_dim), dtype=np.float32)
        for b in range(2):
            for t in range(2):
                e_id = int(rhs[b, t].item())
                y_ref[b, t] = x_np[b] @ deq_w[e_id].T
        rel_err = float(np.linalg.norm(np.asarray(y_got) - y_ref) / (np.linalg.norm(y_ref) + 1e-12))
        assert rel_err < 1e-5, f"gather_qmm_l5 rel_err={rel_err}"

        # ESG_32 opt-in matches explicit permutation identically
        perm32, _ = compute_esg_permutation(h_diag, 32)
        fused_esg = quantize_l5_r4_weighted_cvp(
            w, h_diag, symmetric=True, use_subgain=True, use_esg=True, use_gpu=False
        )
        fused_exp = quantize_l5_r4_weighted_cvp(
            w[:, :, perm32], h_diag[perm32], symmetric=True, use_subgain=True, use_esg=False, use_gpu=False
        )
        assert np.array_equal(fused_esg, fused_exp)

        # Shared-scale (use_subgain=False) path also produces valid L_5 points
        fused_nosg = quantize_l5_r4_weighted_cvp(
            w[0], h_diag, symmetric=True, use_subgain=False, use_gpu=False
        )
        assert fused_nosg.shape == (n_dim, (k_dim // 64) * 6)
        p_nsg, _, _, _, _, _, q_nsg = unpack_l5_fused_g64(fused_nosg, box_bits=4)
        assert bool(np.all(is_in_l5_int(p_nsg, k_level=5)))
        assert np.all(q_nsg == 0)

        with pytest.raises(ValueError, match="use_esg=True requires h_diag"):
            quantize_l5_r4_weighted_cvp(w, None, use_esg=True)
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 7. Streaming `WeightedHDiagAccumulator` (NumPy + Lazy MLX)
# ---------------------------------------------------------------------------


def test_weighted_h_diag_accumulator_numpy_and_mlx_parity() -> None:
    rng = np.random.default_rng(777)
    k_dim = 64
    x_full = rng.standard_normal((13, 7, k_dim)).astype(np.float32) * np.linspace(
        0.5, 5.0, k_dim, dtype=np.float32
    )
    expected = np.mean(x_full.astype(np.float64) ** 2, axis=(0, 1)).astype(np.float32)

    acc = WeightedHDiagAccumulator(k_dim)
    with pytest.raises(ValueError, match="0 accumulated tokens"):
        acc.finalize()

    assert acc.update(x_full[:5]) == 5 * 7
    assert acc.update(x_full[5:10].reshape(-1, k_dim)) == 10 * 7
    assert acc.update(np.zeros((0, k_dim), dtype=np.float32)) == 10 * 7
    for tok in x_full[10:].reshape(-1, k_dim):
        acc.update(tok)
    assert acc.count == 13 * 7

    got = acc.finalize()
    assert got.dtype == np.float32 and got.flags["C_CONTIGUOUS"]
    assert np.allclose(got, expected, rtol=1e-5, atol=1e-6)

    acc.reset()
    assert acc.count == 0
    acc.update(np.zeros((4, k_dim), dtype=np.float32))
    assert np.all(acc.finalize() == np.float32(DEFAULT_H_DIAG_EPS))

    with pytest.raises(ValueError, match="last dim K=64"):
        acc.update(np.ones((2, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="Non-finite"):
        acc.update(np.array([[np.nan] + [0.0] * (k_dim - 1)], dtype=np.float32))

    import mlx.core as mx

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        acc_mx = WeightedHDiagAccumulator(k_dim)
        x_bf16 = mx.array(x_full, dtype=mx.bfloat16)
        mx.eval(x_bf16)  # guard: allow-eval
        acc_mx.update(x_bf16[:6])
        acc_mx.update(x_bf16[6:].reshape(-1, k_dim))
        got_mx = acc_mx.finalize()
        x_bf16_f32 = np.asarray(x_bf16.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
        exp_bf16 = np.mean(x_bf16_f32**2, axis=(0, 1)).astype(np.float32)
        assert got_mx.dtype == np.float32
        assert np.allclose(got_mx, exp_bf16, rtol=1e-4, atol=1e-5)

        wg_mx = mx.array(rng.standard_normal((k_dim, 32)).astype(np.float32), dtype=mx.bfloat16)
        wu_mx = mx.array(rng.standard_normal((k_dim, 32)).astype(np.float32), dtype=mx.bfloat16)
        wd_mx = mx.array(rng.standard_normal((32, k_dim)).astype(np.float32), dtype=mx.bfloat16)
        wg_p, wu_p, wd_p, hd_p = apply_swiglu_esg_permutation(wg_mx, wu_mx, wd_mx, got_mx, block_dim=8)
        mx.eval(wg_p, wu_p, wd_p)  # guard: allow-eval
        assert wg_p.dtype == mx.bfloat16 and wd_p.dtype == mx.bfloat16
        assert hd_p.dtype == np.float32 and hd_p.shape == (k_dim,)
    finally:
        mx.set_default_device(prev_dev)


def test_weighted_alpha_grid_constants_are_monotonic_and_positive() -> None:
    for grid in (
        DEFAULT_WEIGHTED_E8_ALPHA_GRID_2B,
        DEFAULT_WEIGHTED_E8_ALPHA_GRID_3B,
        DEFAULT_WEIGHTED_L5_ALPHA_GRID_R4,
    ):
        assert len(grid) == 12
        assert all(a > 0.0 for a in grid)
        assert list(grid) == sorted(grid)
