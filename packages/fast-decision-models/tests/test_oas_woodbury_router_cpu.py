"""Pure-CPU FP64/NumPy unit & regression tests for parameter-free OAS + O(n^2 D) Woodbury routing (`fs-ciex`)."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from fast_decision_models.fewshot_router import (
    FewShotPrototypeRouter,
    OasPrecisionModel,
    compute_oas_shrinkage_from_traces,
    fit_oas_precision_fp64,
)


def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def _dense_oas_oracle(res: np.ndarray, dof: int) -> tuple[float, float, np.ndarray]:
    """Independent textbook dense FP64 Chen et al. (2010) Eq. (23) OAS + explicit inverse."""
    r64 = np.asarray(res, dtype=np.float64)
    d = int(r64.shape[1])
    nu = max(1, int(dof))
    s_mat = (r64.T @ r64) / float(nu)
    s_mat = 0.5 * (s_mat + s_mat.T)
    tr_s = float(np.trace(s_mat))
    tr_s2 = float(np.sum(s_mat * s_mat))
    mu = tr_s / float(d)
    p = float(d)
    denom_inner = tr_s2 - (tr_s * tr_s) / p
    if d <= 1 or tr_s <= 0.0 or denom_inner <= 1e-30 * max(tr_s2, 1.0):
        rho = 1.0
    else:
        num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
        den = (float(nu) + 1.0 - 2.0 / p) * denom_inner
        rho = float(min(1.0, max(0.0, num / den)))
    alpha = rho * mu
    sigma = (1.0 - rho) * s_mat + alpha * np.eye(d, dtype=np.float64)
    prec = np.linalg.inv(sigma)
    prec = 0.5 * (prec + prec.T)
    return rho, alpha, prec


def _auroc(scores: np.ndarray, y_true: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    sum_pos = float(np.sum(ranks[y == 1]))
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def test_zero_mlx_eager_import_fewshot_router_oas_cpu() -> None:
    code = (
        "import sys, numpy as np; "
        "from fast_decision_models.fewshot_router import FewShotPrototypeRouter, fit_oas_precision_fp64; "
        "rng = np.random.default_rng(0); "
        "x = rng.standard_normal((24, 32)).astype(np.float32); "
        "y = [f'c{i % 4}' for i in range(24)]; "
        "r = FewShotPrototypeRouter(mrl_dim=32, covariance_mode='oas_woodbury', enable_hygiene=False).fit(x, y); "
        "s = r.score_embeddings(x[:4]); "
        "assert s['mahalanobis_d2'].shape == (4, 4); "
        "m = fit_oas_precision_fp64(rng.standard_normal((10, 32)), 8); "
        "assert m.mode in ('oas_woodbury', 'isotropic'); "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Unexpected MLX eager import or error: {proc.stderr}"


@pytest.mark.parametrize(
    ("dim", "n_samples", "dof", "expected_auto_mode"),
    [
        (64, 24, 20, "oas_woodbury"),
        (128, 60, 50, "oas_woodbury"),
        (512, 150, 135, "oas_woodbury"),
        (64, 64, 56, "oas_dense"),
        (64, 160, 150, "oas_dense"),
        (128, 220, 200, "oas_dense"),
    ],
)
def test_oas_woodbury_exact_fp64_parity_across_n_lt_d_and_n_ge_d_cpu(
    dim: int,
    n_samples: int,
    dof: int,
    expected_auto_mode: str,
) -> None:
    """Exact FP64 parity <= 1e-12 vs dense (Sigma_OAS)^{-1} across both n < D and n >= D."""
    rng = np.random.default_rng(202600 + dim * 7 + n_samples)
    eig = np.exp(np.linspace(0.0, -5.0, dim))
    res = rng.standard_normal((n_samples, dim)) * np.sqrt(eig)[None, :]

    rho_oracle, alpha_oracle, prec_oracle = _dense_oas_oracle(res, dof)

    model_auto = fit_oas_precision_fp64(res, dof, force_mode="auto")
    model_wb = fit_oas_precision_fp64(res, dof, force_mode="woodbury")
    model_dn = fit_oas_precision_fp64(res, dof, force_mode="dense")

    assert isinstance(model_auto, OasPrecisionModel)
    assert model_auto.mode == expected_auto_mode
    assert abs(model_auto.rho - rho_oracle) <= 1e-14
    assert abs(model_wb.rho - rho_oracle) <= 1e-14
    assert abs(model_dn.rho - rho_oracle) <= 1e-14
    assert abs(model_wb.alpha - alpha_oracle) <= 1e-14

    # Precision matrix parity <= 1e-12 (both absolute & relative on unit-scale spectrum)
    prec_auto = model_auto.to_dense_precision()
    prec_wb = model_wb.to_dense_precision()
    prec_dn = model_dn.to_dense_precision()
    scale = max(1.0, float(np.max(np.abs(prec_oracle))))
    assert float(np.max(np.abs(prec_auto - prec_oracle))) / scale <= 1e-12
    assert float(np.max(np.abs(prec_wb - prec_oracle))) / scale <= 1e-12
    assert float(np.max(np.abs(prec_dn - prec_oracle))) / scale <= 1e-12
    assert float(np.max(np.abs(prec_wb - prec_oracle))) <= 1e-12

    # Precision-vector product and Mahalanobis squared distance parity <= 1e-12
    q_vecs = rng.standard_normal((16, dim))
    q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True)
    c_vecs = rng.standard_normal((8, dim))
    c_vecs /= np.linalg.norm(c_vecs, axis=1, keepdims=True)

    np.testing.assert_allclose(model_wb.apply(q_vecs), q_vecs @ prec_oracle, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model_wb.apply(q_vecs[0]), q_vecs[0] @ prec_oracle, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model_auto.apply(q_vecs), q_vecs @ prec_oracle, rtol=1e-12, atol=1e-12)

    diff = q_vecs[:, None, :] - c_vecs[None, :, :]
    d2_oracle = np.einsum("bki,ij,bkj->bk", diff, prec_oracle, diff)
    d2_auto = model_auto.mahalanobis_d2(q_vecs, c_vecs)
    d2_wb = model_wb.mahalanobis_d2(q_vecs, c_vecs)
    assert float(np.max(np.abs(d2_auto - d2_oracle))) <= 1e-12
    assert float(np.max(np.abs(d2_wb - d2_oracle))) <= 1e-12


def test_oas_isotropic_null_safety_and_stein_loss_cpu() -> None:
    """Isotropic null Sigma = I_512, n = 100 auto-shrinks to rho >= 0.98 with massive Stein-loss cut."""
    rng = np.random.default_rng(20261208)
    dim, n = 512, 100
    rhos = []
    stein_oas = []
    stein_fixed01 = []
    for _ in range(10):
        res = rng.standard_normal((n, dim))
        model = fit_oas_precision_fp64(res, n)
        rhos.append(model.rho)
        assert model.rho >= 0.98, f"Expected OAS rho >= 0.98 on isotropic null, got {model.rho:.6f}"
        # Stein loss L(Sigma_hat, I) = tr(Sigma_hat^{-1}) - logdet(Sigma_hat^{-1}) - D
        prec_oas = model.to_dense_precision()
        e_oas = np.linalg.eigvalsh(prec_oas)
        stein_oas.append(float(np.sum(e_oas - np.log(e_oas) - 1.0)))

        s_mat = (res.T @ res) / float(n)
        mu = float(np.trace(s_mat)) / float(dim)
        sig_01 = 0.9 * s_mat + 0.1 * mu * np.eye(dim)
        e_01 = 1.0 / np.linalg.eigvalsh(sig_01)
        stein_fixed01.append(float(np.sum(e_01 - np.log(e_01) - 1.0)))

    assert min(rhos) >= 0.98
    assert float(np.mean(stein_fixed01)) / max(float(np.mean(stein_oas)), 1e-12) > 100.0


def test_oas_woodbury_speed_and_ram_at_d1024_n150_cpu() -> None:
    """Verify >= 20x faster fit and ~6.5x precision RAM reduction at D=1024, n=150 (paired ABBA)."""
    rng = np.random.default_rng(77)
    dim, n, k = 1024, 150, 15
    eig = np.exp(np.linspace(0.0, -4.0, dim))
    res = rng.standard_normal((n, dim)) * np.sqrt(eig)[None, :]
    dof = n - k

    # Warmup
    wb_ref = fit_oas_precision_fp64(res, dof, force_mode="woodbury")
    dn_ref = fit_oas_precision_fp64(res, dof, force_mode="dense")
    assert wb_ref.mode == "oas_woodbury"
    assert dn_ref.mode == "oas_dense"
    scale = max(1.0, float(np.max(np.abs(dn_ref.to_dense_precision()))))
    assert float(np.max(np.abs(wb_ref.to_dense_precision() - dn_ref.to_dense_precision()))) / scale <= 1e-12

    # Paired ABBA timing
    t_dense_ms: list[float] = []
    t_wb_ms: list[float] = []
    for arm in ("A", "B", "B", "A"):
        if arm == "A":
            t0 = time.perf_counter()
            for _ in range(3):
                _ = fit_oas_precision_fp64(res, dof, force_mode="dense")
            t_dense_ms.append((time.perf_counter() - t0) * 1000.0 / 3.0)
        else:
            t0 = time.perf_counter()
            for _ in range(15):
                _ = fit_oas_precision_fp64(res, dof, force_mode="woodbury")
            t_wb_ms.append((time.perf_counter() - t0) * 1000.0 / 15.0)

    speedup = float(np.median(t_dense_ms)) / max(float(np.median(t_wb_ms)), 1e-9)
    assert speedup >= 20.0, (
        f"Expected >= 20x fit speedup at D=1024, n=150; got {speedup:.1f}x "
        f"(dense={np.median(t_dense_ms):.2f} ms vs woodbury={np.median(t_wb_ms):.3f} ms)"
    )

    # Router RAM cut check: FP32 Woodbury [150, 1024] vs dense FP32 [1024, 1024]
    dense_bytes = dim * dim * 4
    wb_bytes = wb_ref.precision_nbytes(np.float32)
    ram_ratio = float(dense_bytes) / float(wb_bytes)
    assert ram_ratio >= 6.0, f"Expected >= 6x RAM cut, got {ram_ratio:.2f}x"

    # End-to-end FewShotPrototypeRouter(mrl_dim=1024, covariance_mode='auto')
    sup_vecs = _unit_rows(res)
    sup_lbls = [f"cls_{i % k:02d}" for i in range(n)]
    router = FewShotPrototypeRouter(mrl_dim=dim, covariance_mode="auto", enable_hygiene=False).fit(sup_vecs, sup_lbls)
    assert router.resolved_cov_mode_ == "oas_woodbury"
    assert router.precision_matrix_ is None
    assert router.woodbury_factor_ is not None and router.woodbury_factor_.shape == (n, dim)
    assert float(dense_bytes) / float(max(1, router.precision_nbytes())) >= 6.0


def test_oas_edge_cases_and_auto_dense_fallback_cpu() -> None:
    """Verify degenerate residuals (zero, exact isotropic, rank-1, D=1), validation errors, and n >= D fallback."""
    # 1. Exact zero residuals (identical support copies per class)
    res_zero = np.zeros((10, 32), dtype=np.float64)
    m_zero = fit_oas_precision_fp64(res_zero, 8)
    assert m_zero.mode == "isotropic"
    assert m_zero.rho == 1.0
    assert np.allclose(m_zero.to_dense_precision(), np.eye(32))

    # 2. Exact isotropic covariance S = c * I_D
    d = 16
    res_eye = math.sqrt(3.0) * np.eye(d, dtype=np.float64)
    m_eye = fit_oas_precision_fp64(res_eye, d)
    assert m_eye.rho == 1.0
    assert np.allclose(m_eye.to_dense_precision(), (d / 3.0) * np.eye(d), rtol=1e-12, atol=1e-12)

    # 3. D = 1 and n = 0
    assert compute_oas_shrinkage_from_traces(2.0, 4.0, dim=1, dof=5) == 1.0
    m_d1 = fit_oas_precision_fp64(np.array([[1.0], [-1.0]]), 2)
    assert m_d1.rho == 1.0 and np.allclose(m_d1.to_dense_precision(), np.array([[1.0]]))
    m_empty = fit_oas_precision_fp64(np.empty((0, 8)), 1)
    assert m_empty.mode == "isotropic" and m_empty.rho == 1.0

    # 4. Input guards
    with pytest.raises(ValueError, match="covariance_mode"):
        FewShotPrototypeRouter(covariance_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="scoring_metric"):
        FewShotPrototypeRouter(scoring_metric="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NaN or Inf"):
        fit_oas_precision_fp64(np.array([[1.0, np.nan]]), 1)

    # 5. Router auto-fallback to oas_dense when n_res >= D
    rng = np.random.default_rng(99)
    dim = 32
    k_cls = 4
    centers = _unit_rows(rng.standard_normal((k_cls, dim)))
    vecs = np.concatenate([_unit_rows(centers[c][None, :] + 0.1 * rng.standard_normal((16, dim))) for c in range(k_cls)])
    lbls = [f"c_{c}" for c in range(k_cls) for _ in range(16)]
    r_dense = FewShotPrototypeRouter(mrl_dim=dim, covariance_mode="auto", enable_hygiene=False).fit(vecs, lbls)
    assert r_dense.resolved_cov_mode_ == "oas_dense"
    assert r_dense.precision_matrix_ is not None and r_dense.precision_matrix_.shape == (dim, dim)
    assert r_dense.woodbury_factor_ is None
    scored = r_dense.score_embeddings(centers)
    assert scored["top1_indices"].tolist() == list(range(k_cls))


def test_router_anisotropic_fewshot_and_isotropic_null_end_to_end_cpu() -> None:
    """End-to-end FewShotPrototypeRouter: huge lift on anisotropic n < 2D, 0 regression on isotropic null."""
    rng = np.random.default_rng(2026)
    dim, k_cls, k_shot = 512, 15, 10  # n_res = 150 < 512 < 2*512=1024

    # Anisotropic task: 24 high-variance shared nuisance directions + 40 low-variance discriminative directions
    q_orth, _ = np.linalg.qr(rng.standard_normal((dim, 64)))
    nuis = q_orth[:, :24]
    sig = q_orth[:, 24:64]

    sup_l, sup_y, qry_l, qry_y = [], [], [], []
    for c in range(k_cls):
        mu = sig @ rng.standard_normal(40)
        mu /= np.linalg.norm(mu)
        pts = mu[None, :] + 0.55 * (rng.standard_normal((k_shot + 30, 24)) @ nuis.T) + 0.08 * rng.standard_normal((k_shot + 30, dim))
        pts_u = _unit_rows(pts)
        sup_l.append(pts_u[:k_shot])
        sup_y.extend([f"cls_{c:02d}"] * k_shot)
        qry_l.append(pts_u[k_shot:])
        qry_y.extend([f"cls_{c:02d}"] * 30)

    x_sup = np.concatenate(sup_l, axis=0)
    x_qry = np.concatenate(qry_l, axis=0)
    x_ood = _unit_rows(0.55 * (rng.standard_normal((200, 24)) @ nuis.T) + 0.28 * rng.standard_normal((200, dim)))

    # Legacy auto fallback behavior when n < 2D was covariance_mode="diag" + cosine scoring
    r_diag = FewShotPrototypeRouter(mrl_dim=dim, covariance_mode="diag", enable_hygiene=False).fit(x_sup, sup_y)
    r_auto = FewShotPrototypeRouter(mrl_dim=dim, covariance_mode="auto", enable_hygiene=False).fit(x_sup, sup_y)
    r_cos_oas = FewShotPrototypeRouter(
        mrl_dim=dim, covariance_mode="oas_woodbury", scoring_metric="cosine", enable_hygiene=False
    ).fit(x_sup, sup_y)

    assert r_diag.resolved_cov_mode_ == "diag"
    assert r_auto.resolved_cov_mode_ == "oas_woodbury"
    assert r_auto.resolved_scoring_metric_ == "mahalanobis"
    assert r_cos_oas.resolved_scoring_metric_ == "cosine"

    s_diag_q = r_diag.score_embeddings(x_qry)
    s_auto_q = r_auto.score_embeddings(x_qry)
    s_cos_oas_q = r_cos_oas.score_embeddings(x_qry)

    top1_diag = float(np.mean([r_diag.labels_[i] == g for i, g in zip(s_diag_q["top1_indices"], qry_y)])) * 100.0
    top1_auto = float(np.mean([r_auto.labels_[i] == g for i, g in zip(s_auto_q["top1_indices"], qry_y)])) * 100.0
    top1_cos_oas = float(np.mean([r_cos_oas.labels_[i] == g for i, g in zip(s_cos_oas_q["top1_indices"], qry_y)])) * 100.0

    # scoring_metric="cosine" keeps cosine predictions intact
    assert abs(top1_cos_oas - top1_diag) < 1e-6
    # Default auto (OAS-Woodbury) delivers massive Top-1 lift on anisotropic few-shot!
    assert top1_auto >= top1_diag + 15.0, f"Expected >= +15 pp lift, got {top1_diag:.2f}% -> {top1_auto:.2f}%"

    # OOD AUROC via Mahalanobis distance
    x_eval = np.concatenate([x_qry, x_ood], axis=0)
    y_ood = np.concatenate([np.zeros(len(x_qry), dtype=np.int64), np.ones(len(x_ood), dtype=np.int64)])
    auc_diag = _auroc(r_diag.score_embeddings(x_eval)["mahalanobis_dist"], y_ood) * 100.0
    auc_auto = _auroc(r_auto.score_embeddings(x_eval)["mahalanobis_dist"], y_ood) * 100.0
    assert auc_auto > auc_diag

    # Candidate subsetting, duplicate rejection, and CROQ routing work cleanly under oas_woodbury
    decs_full = r_auto.predict_croq(x_qry[:10])
    assert len(decs_full) == 10
    sub_cands = [r_auto.labels_[0], r_auto.labels_[1], r_auto.labels_[2]]
    s_sub = r_auto.score_embeddings(x_qry[:5], candidate_labels=sub_cands)
    assert s_sub["mahalanobis_d2"].shape == (5, 3)
    dup_decs = r_auto.predict_croq(x_qry[:2], candidate_labels=[r_auto.labels_[0], r_auto.labels_[0], r_auto.labels_[1]])
    assert all(d.mode == "oos_review" and d.oos_reason == "duplicate_top_candidate" for d in dup_decs)

    # Isotropic null case: 0 regression vs diag/cosine
    iso_sup_l, iso_sup_y, iso_qry_l, iso_qry_y = [], [], [], []
    for c in range(k_cls):
        mu = rng.standard_normal(dim)
        mu /= np.linalg.norm(mu)
        pts = _unit_rows(mu[None, :] + 0.14 * rng.standard_normal((k_shot + 20, dim)))
        iso_sup_l.append(pts[:k_shot])
        iso_sup_y.extend([f"iso_{c:02d}"] * k_shot)
        iso_qry_l.append(pts[k_shot:])
        iso_qry_y.extend([f"iso_{c:02d}"] * 20)
    x_iso_s = np.concatenate(iso_sup_l, axis=0)
    x_iso_q = np.concatenate(iso_qry_l, axis=0)
    r_iso_diag = FewShotPrototypeRouter(mrl_dim=dim, covariance_mode="diag", enable_hygiene=False).fit(x_iso_s, iso_sup_y)
    r_iso_auto = FewShotPrototypeRouter(mrl_dim=dim, covariance_mode="auto", enable_hygiene=False).fit(x_iso_s, iso_sup_y)
    assert r_iso_auto.oas_rho_ is not None and r_iso_auto.oas_rho_ >= 0.90
    t1_iso_diag = float(np.mean([r_iso_diag.labels_[i] == g for i, g in zip(r_iso_diag.score_embeddings(x_iso_q)["top1_indices"], iso_qry_y)])) * 100.0
    t1_iso_auto = float(np.mean([r_iso_auto.labels_[i] == g for i, g in zip(r_iso_auto.score_embeddings(x_iso_q)["top1_indices"], iso_qry_y)])) * 100.0
    assert t1_iso_auto >= t1_iso_diag - 0.5
