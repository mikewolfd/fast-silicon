"""Pure-CPU FP64/NumPy tests for `fast_shared.embedding_rank` (`fs-79mn` Part B)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from fast_shared.embedding_rank import (
    DEFAULT_MIN_COSINE_THRESHOLD,
    DEFAULT_MIN_EMBEDDING_RANK,
    EmbeddingDriftGateReport,
    EmbeddingRankReport,
    PairedCosineReport,
    SpectralRankReport,
    _average_ranks_f64,
    compute_embedding_rank,
    compute_paired_cosine_stats,
    compute_spectral_effective_rank,
    evaluate_embedding_drift,
    pearson_corr,
    spearman_rank_corr,
)
from fast_shared import vpack_compressed as vc


def _make_anisotropic_embeddings(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """Create a realistic anisotropic unit-norm embedding cloud (mean cone cosine ~0.65)."""
    common = rng.standard_normal((1, d))
    common /= np.linalg.norm(common)
    vecs = 0.80 * common + 0.60 * (rng.standard_normal((n, d)) / math.sqrt(float(d)))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs


def _make_mrl_frontloaded_embeddings(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """Create front-loaded MRL-like embeddings whose variance decays cleanly across dimensions."""
    # Strong signal in leading dimensions, gradually decaying tail so MRL truncation degrades smoothly.
    weights = np.geomspace(1.0, 0.08, d)
    vecs = rng.standard_normal((n, d)) * weights[None, :]
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs


def _to_bf16_f32(arr: np.ndarray) -> np.ndarray:
    """Round float32 values to IEEE-754 bfloat16 precision (round-to-nearest-even) and upcast to float32."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def test_zero_mlx_eager_import_embedding_rank_cpu() -> None:
    """Importing and running `fast_shared.embedding_rank` must never import MLX or SciPy."""
    code = (
        "import sys, numpy as np; "
        "import fast_shared.embedding_rank as er; "
        "rng = np.random.default_rng(7); "
        "x = rng.standard_normal((32, 64)).astype(np.float32); "
        "y = x + 0.02 * rng.standard_normal((32, 64)).astype(np.float32); "
        "r = er.compute_embedding_rank(x, y); "
        "assert r.embedding_rank > 0.95; "
        "sr = er.compute_spectral_effective_rank(x); "
        "assert sr.effective_rank > 10.0; "
        "g = er.evaluate_embedding_drift(x, y, max_spectral_rank_drop_pct=5.0); "
        "assert g.passed is True; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "assert 'scipy' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Unexpected eager import or error: {proc.stderr}"


def test_spearman_and_pearson_exact_tie_handling_cpu() -> None:
    """Verify exact tie-aware midranks, monotonicity, reversal, constant inputs, and NaN filtering."""
    # Exact tie midranks check
    x_ties = np.array([1.0, 2.0, 2.0, 2.0, 5.0])
    y_ties = np.array([10.0, 20.0, 20.0, 30.0, 40.0])
    np.testing.assert_allclose(_average_ranks_f64(x_ties), [1.0, 3.0, 3.0, 3.0, 5.0], atol=1e-15)
    np.testing.assert_allclose(_average_ranks_f64(y_ties), [1.0, 2.5, 2.5, 4.0, 5.0], atol=1e-15)

    # Exact closed-form Spearman on tied midranks: rx_c = [-2, 0, 0, 0, 2], ry_c = [-2, -0.5, -0.5, 1, 2]
    # dot = 4 + 4 = 8; ||rx_c|| = sqrt(8); ||ry_c|| = sqrt(4 + 0.25 + 0.25 + 1 + 4) = sqrt(9.5)
    expected_rho = 8.0 / math.sqrt(8.0 * 9.5)
    assert abs(spearman_rank_corr(x_ties, y_ties) - expected_rho) < 1e-12

    # Strictly monotone nonlinear transform -> Spearman == 1.0 while Pearson < 1.0
    xs = np.linspace(-2.0, 4.0, 50)
    ys = np.exp(xs)
    assert abs(spearman_rank_corr(xs, ys) - 1.0) < 1e-12
    assert pearson_corr(xs, ys) < 0.90

    # Reversed ordering -> Spearman == -1.0, linear negation -> Pearson == -1.0
    assert abs(spearman_rank_corr(xs, -xs) - (-1.0)) < 1e-12
    assert abs(pearson_corr(xs, -3.5 * xs + 2.0) - (-1.0)) < 1e-12

    # Multiple interleaved ties + all-tied constant -> NaN
    assert math.isnan(spearman_rank_corr([3.0, 3.0, 3.0, 3.0], [1.0, 2.0, 3.0, 4.0]))
    assert math.isnan(pearson_corr([3.0, 3.0, 3.0], [1.0, 2.0, 3.0]))
    assert math.isnan(spearman_rank_corr([1.0], [1.0]))
    assert math.isnan(spearman_rank_corr([], []))

    # Non-finite pair filtering in correlation primitives
    x_nf = np.array([1.0, np.nan, 2.0, 3.0, np.inf, 4.0])
    y_nf = np.array([10.0, 99.0, 20.0, 30.0, 50.0, 40.0])
    assert abs(spearman_rank_corr(x_nf, y_nf) - 1.0) < 1e-12
    assert abs(pearson_corr(x_nf, y_nf) - 1.0) < 1e-12

    with pytest.raises(ValueError, match="Mismatched lengths"):
        spearman_rank_corr([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="Mismatched lengths"):
        pearson_corr([1.0, 2.0], [1.0])


def test_embedding_rank_orthogonal_rotation_and_scaling_invariance_cpu() -> None:
    """`embedding_rank` is invariant to orthogonal rotations Q and positive global scaling."""
    rng = np.random.default_rng(20261207)
    n, d = 96, 256
    vecs = _make_anisotropic_embeddings(rng, n, d)
    vecs_copy = vecs.copy()

    # 1. Random orthogonal rotation Q in O(d): identical retrieval ranking, collapsed paired cosine!
    q_orth, _ = np.linalg.qr(rng.standard_normal((d, d)))
    vecs_rot = vecs @ q_orth

    er_rot = compute_embedding_rank(vecs, vecs_rot)
    pc_rot = compute_paired_cosine_stats(vecs, vecs_rot)
    assert isinstance(er_rot, EmbeddingRankReport)
    assert isinstance(pc_rot, PairedCosineReport)
    assert abs(er_rot.embedding_rank - 1.0) < 1e-12
    assert abs(er_rot.pairwise_pearson - 1.0) < 1e-12
    assert er_rot.pairwise_cos_mae < 1e-12
    assert er_rot.pairwise_cos_max_abs_diff < 1e-12
    assert er_rot.num_samples == n
    assert er_rot.num_pairs == n * (n - 1) // 2
    assert er_rot.ref_dim == d and er_rot.cand_dim == d
    assert er_rot.input_is_similarity is False
    assert pc_rot.defined is True
    assert pc_rot.min_cosine is not None and pc_rot.min_cosine < 0.25

    # Gate avoids false alarm when basis alignment is intentionally ignored; flags basis mismatch otherwise
    gate_geom = evaluate_embedding_drift(vecs, vecs_rot, require_cosine_when_same_dim=False)
    assert isinstance(gate_geom, EmbeddingDriftGateReport)
    assert gate_geom.passed is True
    assert gate_geom.reasons == ()
    assert abs(gate_geom.embedding_rank - 1.0) < 1e-12

    gate_strict = evaluate_embedding_drift(vecs, vecs_rot, require_cosine_when_same_dim=True)
    assert gate_strict.passed is False
    assert any("min_cosine" in reason for reason in gate_strict.reasons)
    assert not any("embedding_rank" in reason for reason in gate_strict.reasons)

    # 2. Positive global scaling (including extreme FP64 magnitudes) & per-row positive scaling
    for scale in (1e-30, 1e-4, 3.7, 1e4, 1e30):
        er_sc = compute_embedding_rank(vecs, vecs * scale)
        pc_sc = compute_paired_cosine_stats(vecs, vecs * scale)
        assert abs(er_sc.embedding_rank - 1.0) < 1e-12
        assert er_sc.pairwise_cos_mae < 1e-12
        assert pc_sc.min_cosine is not None and abs(pc_sc.min_cosine - 1.0) < 1e-12

    row_scales = rng.uniform(0.2, 15.0, size=(n, 1))
    er_rsc = compute_embedding_rank(vecs, vecs * row_scales)
    assert abs(er_rsc.embedding_rank - 1.0) < 1e-12

    # Caller input never mutated
    np.testing.assert_array_equal(vecs, vecs_copy)


def test_embedding_rank_cross_dim_mrl_and_cosine_none_cpu() -> None:
    """Cross-dim MRL truncation leaves `min_cosine=None` while `embedding_rank` tracks degradation."""
    rng = np.random.default_rng(20261208)
    n, d = 96, 768
    ref = _make_mrl_frontloaded_embeddings(rng, n, d)
    cand_512 = ref[:, :512]
    cand_256 = ref[:, :256]
    cand_64 = ref[:, :64]

    er_512 = compute_embedding_rank(ref, cand_512)
    er_256 = compute_embedding_rank(ref, cand_256)
    er_64 = compute_embedding_rank(ref, cand_64)
    assert er_512.ref_dim == 768 and er_512.cand_dim == 512
    assert er_64.ref_dim == 768 and er_64.cand_dim == 64
    assert er_512.embedding_rank > er_256.embedding_rank > er_64.embedding_rank
    assert er_512.embedding_rank > 0.99
    assert er_64.embedding_rank < 0.90

    # Paired cosine stats: undefined cross-dim by default, defined only when zero-pad explicitly requested
    pc_undef = compute_paired_cosine_stats(ref, cand_64, allow_zero_pad_for_mrl=False)
    assert pc_undef.defined is False
    assert pc_undef.min_cosine is None
    assert pc_undef.p05_cosine is None
    assert pc_undef.mean_cosine is None
    assert pc_undef.cosine_std is None
    assert pc_undef.zero_padded is False

    pc_zpad = compute_paired_cosine_stats(ref, cand_64, allow_zero_pad_for_mrl=True)
    assert pc_zpad.defined is True
    assert pc_zpad.zero_padded is True
    assert pc_zpad.min_cosine is not None and 0.0 < pc_zpad.min_cosine < 1.0

    # Gate cleanly handles cross-dim min_cosine=None: passes mild MRL, catches aggressive MRL
    gate_512 = evaluate_embedding_drift(ref, cand_512)
    assert gate_512.same_dim is False
    assert gate_512.min_cosine is None
    assert gate_512.mean_cosine is None
    assert gate_512.passed is True

    # Optional zero-pad MRL telemetry populates min_cosine without falsely failing same-dim cosine gate
    gate_512_zpad = evaluate_embedding_drift(
        ref,
        cand_512,
        min_cosine_threshold=0.99,
        allow_zero_pad_for_mrl=True,
    )
    assert gate_512_zpad.same_dim is False
    assert gate_512_zpad.min_cosine is not None and gate_512_zpad.min_cosine < 0.99
    assert gate_512_zpad.passed is True

    gate_64 = evaluate_embedding_drift(ref, cand_64)
    assert gate_64.same_dim is False
    assert gate_64.min_cosine is None
    assert gate_64.passed is False
    assert len(gate_64.reasons) == 1
    assert "embedding_rank" in gate_64.reasons[0]


def test_embedding_rank_vpack_v3_similarity_matrix_codec_cpu() -> None:
    """`input_is_similarity=True` scores real `.vpack v3` codecs (`l5_r4`, `e8_2b`, `gw1b_fwht`) on CPU."""
    rng = np.random.default_rng(1337)
    n, d = 64, 256
    probe = _make_anisotropic_embeddings(rng, n, d).astype(np.float32)
    ref_sim = probe.astype(np.float64) @ probe.astype(np.float64).T

    mu = np.mean(probe, axis=0, dtype=np.float32)
    r1, r2 = vc.make_fwht_signs(d, seed=2026)
    centered = (probe - mu[None, :]).astype(np.float32)
    rot = vc.fwht128x2(centered, r1, r2)
    sq = np.sum(centered * centered, axis=-1, dtype=np.float32)
    nrm = np.sqrt(sq).astype(np.float32)
    const = (np.float32(1.0) - np.float32(0.5) * sq).astype(np.float32)
    bits = vc.pack_sign_bits_u32(rot)

    s_gw1b = vc.gw1b_score_dense_cpu(bits, nrm, const, bits, nrm.astype(np.float16), d)
    e8_codes, e8_sb = vc.encode_e8_2b(rot, use_metal=False)
    s_e8 = vc.e8_2b_score_dense_cpu(rot, const, e8_codes, e8_sb)
    l5_codes, l5_sb = vc.encode_l5_r4(rot, use_metal=False)
    s_l5 = vc.l5_r4_score_dense_cpu(rot, const, l5_codes, l5_sb)

    er_gw1b = compute_embedding_rank(ref_sim, 0.5 * (s_gw1b + s_gw1b.T), input_is_similarity=True)
    er_e8 = compute_embedding_rank(ref_sim, 0.5 * (s_e8 + s_e8.T), input_is_similarity=True)
    er_l5 = compute_embedding_rank(ref_sim, 0.5 * (s_l5 + s_l5.T), input_is_similarity=True)

    assert er_l5.input_is_similarity is True
    assert er_l5.ref_dim is None and er_l5.cand_dim is None
    assert er_l5.num_samples == n and er_l5.num_pairs == n * (n - 1) // 2
    assert er_l5.embedding_rank > 0.99
    assert er_l5.embedding_rank > er_e8.embedding_rank > er_gw1b.embedding_rank

    # Gate on similarity matrices cleanly keeps min_cosine=None
    gate_l5 = evaluate_embedding_drift(ref_sim, 0.5 * (s_l5 + s_l5.T), input_is_similarity=True)
    assert gate_l5.passed is True
    assert gate_l5.same_dim is False
    assert gate_l5.min_cosine is None

    noisy_sim = ref_sim + rng.standard_normal(ref_sim.shape) * 0.25
    gate_noisy = evaluate_embedding_drift(ref_sim, 0.5 * (noisy_sim + noisy_sim.T), input_is_similarity=True)
    assert gate_noisy.passed is False
    assert any("embedding_rank" in r for r in gate_noisy.reasons)

    # Rectangular [Q, D] query-document similarity matrix support
    q_sim_ref = ref_sim[:12, 12:60]
    q_sim_l5 = s_l5[:12, 12:60]
    er_rect = compute_embedding_rank(q_sim_ref, q_sim_l5, input_is_similarity=True)
    assert er_rect.num_samples == 12
    assert er_rect.num_pairs == 12 * 48
    assert er_rect.embedding_rank > 0.98

    # Guardrail: spectral rank options rejected for similarity matrices
    with pytest.raises(ValueError, match="input_is_similarity"):
        evaluate_embedding_drift(ref_sim, s_l5, input_is_similarity=True, max_spectral_rank_drop_pct=5.0)
    with pytest.raises(ValueError, match="input_is_similarity"):
        evaluate_embedding_drift(ref_sim, s_l5, input_is_similarity=True, include_spectral_rank=True)


def test_embedding_rank_catches_cone_scramble_and_constant_collapse_cpu() -> None:
    """`embedding_rank` catches residual scrambling with high `min_cosine` and never passes on NaN collapse."""
    rng = np.random.default_rng(20261209)
    n, d = 96, 256
    common = rng.standard_normal((1, d))
    common /= np.linalg.norm(common)
    # Stronger anisotropy (mean cone cosine ~0.82) so scrambling residuals preserves high paired min_cosine >= 0.91
    vecs = 0.90 * common + 0.43 * (rng.standard_normal((n, d)) / math.sqrt(float(d)))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    proj_common = (vecs @ common.T) * common
    resid = vecs - proj_common
    noise = rng.standard_normal((n, d)) / math.sqrt(float(d))
    noise -= (noise @ common.T) * common
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    resid_norms = np.linalg.norm(resid, axis=1, keepdims=True)
    vecs_scram = proj_common + 0.65 * resid + 0.76 * resid_norms * noise
    vecs_scram /= np.linalg.norm(vecs_scram, axis=1, keepdims=True)

    gate = evaluate_embedding_drift(
        vecs,
        vecs_scram,
        min_embedding_rank=DEFAULT_MIN_EMBEDDING_RANK,
        min_cosine_threshold=DEFAULT_MIN_COSINE_THRESHOLD,
    )
    assert gate.min_cosine is not None and gate.min_cosine >= 0.90
    assert gate.embedding_rank < 0.85
    assert gate.passed is False
    assert any("embedding_rank" in r for r in gate.reasons)
    assert not any("min_cosine" in r for r in gate.reasons)

    # Constant point collapse -> NaN embedding_rank MUST fail the gate (never silently pass!)
    collapsed = np.repeat(common, n, axis=0)
    gate_collapsed = evaluate_embedding_drift(vecs, collapsed, min_cosine_threshold=None)
    assert math.isnan(gate_collapsed.embedding_rank)
    assert gate_collapsed.passed is False
    assert any("non-finite" in r for r in gate_collapsed.reasons)


def test_spectral_effective_rank_analytical_exactness_and_invariance_cpu() -> None:
    """Verify exact rank-1, uniform rank-k, orthogonal/scale invariance, N<D vs N>D SVD parity, and collapse gating."""
    rng = np.random.default_rng(42)

    # 1. Exact rank-1 collapse (scaled 1D line and constant identical rows)
    u = rng.standard_normal((1, 64))
    u /= np.linalg.norm(u)
    line_r1 = rng.standard_normal((40, 1)) @ u
    sr_line = compute_spectral_effective_rank(line_r1, center=True)
    assert isinstance(sr_line, SpectralRankReport)
    assert abs(sr_line.effective_rank - 1.0) < 1e-12
    assert abs(sr_line.spectral_entropy - 0.0) < 1e-12
    assert abs(sr_line.top1_variance_share - 1.0) < 1e-12

    const_r1 = np.repeat(u, 40, axis=0)
    for center_flag in (False, True):
        sr_const = compute_spectral_effective_rank(const_r1, center=center_flag)
        assert abs(sr_const.effective_rank - 1.0) < 1e-12
        assert abs(sr_const.spectral_entropy - 0.0) < 1e-12
        assert abs(sr_const.top1_variance_share - 1.0) < 1e-12

    # 2. Uniform orthogonal basis of rank k -> effective_rank == k.0 (< 1e-9 error)
    q_basis, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    for k in (1, 4, 16, 32):
        # Uncentered k orthonormal rows
        sr_unc = compute_spectral_effective_rank(q_basis[:k], center=False)
        assert abs(sr_unc.effective_rank - float(k)) < 1e-9
        assert abs(sr_unc.spectral_entropy - math.log(float(k))) < 1e-9
        assert abs(sr_unc.top1_variance_share - (1.0 / float(k))) < 1e-9
        assert abs(sr_unc.normalized_rank - 1.0) < 1e-9

        # Zero-mean symmetric orthogonal basis [+Q_k; -Q_k] -> exact k.0 under center=True
        sym_k = np.vstack([q_basis[:k], -q_basis[:k]])
        sr_cen = compute_spectral_effective_rank(sym_k, center=True)
        assert abs(sr_cen.effective_rank - float(k)) < 1e-9
        assert abs(sr_cen.spectral_entropy - math.log(float(k))) < 1e-9
        assert abs(sr_cen.top1_variance_share - (1.0 / float(k))) < 1e-9

    # Single-sample edge case & zero-row-padded unnormalized basis
    for center_flag in (False, True):
        sr_one = compute_spectral_effective_rank(u, center=center_flag)
        assert abs(sr_one.effective_rank - 1.0) < 1e-12
        assert abs(sr_one.normalized_rank - 1.0) < 1e-12
        assert abs(sr_one.top1_variance_share - 1.0) < 1e-12

    padded_4 = np.vstack([q_basis[:4], np.zeros((4, 64), dtype=np.float64)])
    sr_pad4 = compute_spectral_effective_rank(padded_4, center=False, l2_normalize=False)
    assert abs(sr_pad4.effective_rank - 4.0) < 1e-9

    # 3. Exact orthogonal rotation invariance & extreme positive global scaling invariance
    x_nd = rng.standard_normal((48, 128))
    q_rot, _ = np.linalg.qr(rng.standard_normal((128, 128)))
    sr_base = compute_spectral_effective_rank(x_nd, center=True)
    sr_rot = compute_spectral_effective_rank(x_nd @ q_rot, center=True)
    assert abs(sr_base.effective_rank - sr_rot.effective_rank) < 1e-9
    assert abs(sr_base.spectral_entropy - sr_rot.spectral_entropy) < 1e-9
    assert abs(sr_base.top1_variance_share - sr_rot.top1_variance_share) < 1e-9

    for scale in (1e-30, 1e-5, 0.37, 42.0, 1e30):
        sr_sc = compute_spectral_effective_rank(x_nd * scale, center=True)
        assert abs(sr_base.effective_rank - sr_sc.effective_rank) < 1e-9

    # 4. N < D and N > D exact parity against explicit full SVD
    for shape in ((48, 256), (256, 48), (64, 64)):
        mat = rng.standard_normal(shape)
        sr_gram = compute_spectral_effective_rank(mat, center=True)
        mat_c = mat - np.mean(mat, axis=0, keepdims=True)
        s_vals = np.linalg.svd(mat_c, compute_uv=False)
        lam = s_vals * s_vals
        p = lam / np.sum(lam)
        p = p[p > 1e-12]
        p /= np.sum(p)
        expected_erank = math.exp(float(-np.sum(p * np.log(p))))
        assert abs(sr_gram.effective_rank - expected_erank) < 1e-9
        assert sr_gram.num_samples == shape[0] and sr_gram.dim == shape[1]

    # 5. Combined drift gate with spectral collapse threshold catches low-rank PCA projection
    x_hi = rng.standard_normal((128, 128))
    x_hi /= np.linalg.norm(x_hi, axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(x_hi, full_matrices=False)
    proj_16 = vt[:16].T @ vt[:16]
    x_low = x_hi @ proj_16
    x_low /= np.linalg.norm(x_low, axis=1, keepdims=True)

    gate_collapse = evaluate_embedding_drift(
        x_hi,
        x_low,
        min_embedding_rank=None,
        min_cosine_threshold=None,
        max_spectral_rank_drop_pct=5.0,
    )
    assert gate_collapse.passed is False
    assert gate_collapse.ref_spectral_rank is not None
    assert gate_collapse.cand_spectral_rank is not None
    assert gate_collapse.spectral_rank_drop_pct is not None and gate_collapse.spectral_rank_drop_pct > 70.0
    assert any("spectral_rank_drop_pct" in r for r in gate_collapse.reasons)

    # Rotation preserves spectral effective rank (drop ~ 0.0%)
    gate_rot = evaluate_embedding_drift(
        x_hi,
        x_hi @ q_rot,
        require_cosine_when_same_dim=False,
        max_spectral_rank_drop_pct=1.0,
    )
    assert gate_rot.passed is True
    assert gate_rot.spectral_rank_drop_pct is not None and abs(gate_rot.spectral_rank_drop_pct) < 1e-7


def test_boundary_inputs_dtypes_guardrails_and_json_serialization_cpu() -> None:
    """Verify FP16/BF16/INT8 dtypes, NaN/Inf/zero-norm rejection, validation errors, and JSON dicts."""
    rng = np.random.default_rng(99)
    ref_f64 = _make_anisotropic_embeddings(rng, 48, 128)
    cand_f16 = ref_f64.astype(np.float16)
    cand_bf16 = _to_bf16_f32(ref_f64)
    cand_i8 = np.clip(np.rint(ref_f64 * 127.0), -127, 127).astype(np.int8)

    for cand_dt in (cand_f16, cand_bf16, cand_i8):
        er = compute_embedding_rank(ref_f64, cand_dt)
        sr = compute_spectral_effective_rank(cand_dt, l2_normalize=True)
        gate = evaluate_embedding_drift(ref_f64, cand_dt, include_spectral_rank=True)
        assert er.embedding_rank > 0.995
        assert sr.effective_rank > 10.0
        assert gate.passed is True
        # Ensure all report dataclasses serialize cleanly to JSON
        for rep in (er, sr, gate, compute_paired_cosine_stats(ref_f64, cand_dt)):
            encoded = json.dumps(rep.to_dict())
            assert isinstance(encoded, str) and len(encoded) > 10

    # NaN / Inf rejection across all entry points
    bad_nan = ref_f64.copy()
    bad_nan[3, 5] = np.nan
    bad_inf = ref_f64.copy()
    bad_inf[0, 0] = np.inf
    for bad in (bad_nan, bad_inf):
        with pytest.raises(ValueError, match="finite"):
            compute_embedding_rank(ref_f64, bad)
        with pytest.raises(ValueError, match="finite"):
            compute_paired_cosine_stats(ref_f64, bad)
        with pytest.raises(ValueError, match="finite"):
            compute_spectral_effective_rank(bad)
        with pytest.raises(ValueError, match="finite"):
            evaluate_embedding_drift(ref_f64, bad)

    # Zero-norm row & all-zero matrix rejection
    with_zero_row = ref_f64.copy()
    with_zero_row[7] = 0.0
    with pytest.raises(ValueError, match="zero-norm"):
        compute_embedding_rank(ref_f64, with_zero_row)
    with pytest.raises(ValueError, match="zero-norm"):
        compute_paired_cosine_stats(ref_f64, with_zero_row)
    with pytest.raises(ValueError, match="zero-norm"):
        compute_spectral_effective_rank(with_zero_row, l2_normalize=True)
    with pytest.raises(ValueError, match="zero norm"):
        compute_spectral_effective_rank(np.zeros((16, 32), dtype=np.float32), l2_normalize=False)

    # Shape, sample-count, dtype, and parameter validation guardrails
    with pytest.raises(ValueError, match="2D"):
        compute_embedding_rank(np.ones((10,)), np.ones((10,)))
    with pytest.raises(ValueError, match="at least 3"):
        compute_embedding_rank(ref_f64[:2], ref_f64[:2])
    with pytest.raises(ValueError, match="Sample count mismatch"):
        compute_embedding_rank(ref_f64[:10], ref_f64[:12])
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_embedding_rank(np.eye(8), np.eye(8)[:, :6], input_is_similarity=True)
    with pytest.raises(TypeError, match="real numeric"):
        compute_spectral_effective_rank(np.ones((8, 8), dtype=bool))
    with pytest.raises(ValueError, match="eps"):
        compute_spectral_effective_rank(ref_f64, eps=0.0)
    with pytest.raises(ValueError, match="min_embedding_rank"):
        evaluate_embedding_drift(ref_f64, ref_f64, min_embedding_rank=1.5)
    with pytest.raises(ValueError, match="max_spectral_rank_drop_pct"):
        evaluate_embedding_drift(ref_f64, ref_f64, max_spectral_rank_drop_pct=-1.0)


def test_cpu_latency_budget_cpu() -> None:
    """Verify fast pure-NumPy CPU latency (<5 ms on Apple Silicon; scaled headroom on shared CI/Linux)."""
    rng = np.random.default_rng(2026)

    # Apple Silicon Accelerate runs 256x1024 FP64 Gram + eigvalsh in ~1 ms, whereas
    # shared Linux x86_64 CI VMs (OpenBLAS) routinely measure 5.0-6.0 ms under host jitter.
    is_ci = bool(os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"))
    budget_scale = 4.0 if is_ci else (3.0 if sys.platform != "darwin" else 1.0)
    er_budget_ms = 5.0 * budget_scale
    sr256_budget_ms = 5.0 * budget_scale
    sr512_budget_ms = 25.0 * budget_scale

    # Standard Part B zero-label probe size (160 x 768)
    x_probe = rng.standard_normal((160, 768)).astype(np.float32)
    y_probe = x_probe + np.float32(0.03) * rng.standard_normal((160, 768)).astype(np.float32)
    compute_embedding_rank(x_probe, y_probe)  # warmup
    er_times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        rep = compute_embedding_rank(x_probe, y_probe)
        er_times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert rep.embedding_rank > 0.99
    assert float(np.median(er_times_ms)) < er_budget_ms, (
        f"embedding_rank 160x768 too slow (budget={er_budget_ms:.1f} ms): {er_times_ms}"
    )

    # Spectral effective rank on N=256, D=1024 and N=512, D=1024
    x_256 = rng.standard_normal((256, 1024)).astype(np.float32)
    compute_spectral_effective_rank(x_256)  # warmup
    sr256_times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        sr = compute_spectral_effective_rank(x_256)
        sr256_times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert sr.effective_rank > 100.0
    assert float(np.median(sr256_times_ms)) < sr256_budget_ms, (
        f"spectral_rank 256x1024 too slow (budget={sr256_budget_ms:.1f} ms): {sr256_times_ms}"
    )

    x_512 = rng.standard_normal((512, 1024)).astype(np.float32)
    compute_spectral_effective_rank(x_512)  # warmup
    sr512_times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        sr5 = compute_spectral_effective_rank(x_512)
        sr512_times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert sr5.effective_rank > 200.0
    assert float(np.median(sr512_times_ms)) < sr512_budget_ms, (
        f"spectral_rank 512x1024 too slow (budget={sr512_budget_ms:.1f} ms): {sr512_times_ms}"
    )
