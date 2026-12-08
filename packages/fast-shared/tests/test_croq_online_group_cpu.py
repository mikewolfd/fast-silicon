"""Pure-CPU unit & regression tests for Online Conformal PID/DtACI, FS-CRC, BatchGCP/MVP, and FewShotPrototypeRouter."""

from __future__ import annotations

import ast
import copy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pytest

import fast_shared.croq as croq_mod
from fast_shared.croq import (
    BatchGroupConformalRouter,
    ConformalGrammarRouter,
    GroupBasisBuilder,
    OnlineConformalConfig,
    OnlineConformalController,
    OnlineStepReceipt,
    _FastWeightedScoreWindow,
    compute_nonconformity_scores,
    compute_smooth_score_matrix,
    raw_lac_to_smooth_q,
    smooth_lac_to_raw_q,
    solve_pinball_regression_mm,
    split_conformal_quantile,
    weighted_crc_quantile,
)
import fast_decision_models.fewshot_router as fsr_mod
from fast_decision_models.fewshot_router import (
    FewShotPrototypeRouter,
    route_with_croq,
)


def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# 1. Zero `scipy` Import Check (AST + sys.modules)
# ---------------------------------------------------------------------------


def test_zero_scipy_imports_ast_and_runtime_cpu() -> None:
    """Verify both `croq.py` and `fewshot_router.py` have zero `scipy` imports statically and at runtime."""
    for mod in (croq_mod, fsr_mod):
        src_path = Path(mod.__file__)  # type: ignore[arg-type]
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        offenders: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "scipy" or alias.name.startswith("scipy."):
                        offenders.append(f"{src_path.name}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if base == "scipy" or base.startswith("scipy."):
                    offenders.append(f"{src_path.name}:{node.lineno}:from {base}")
        assert offenders == [], f"Unexpected scipy imports: {offenders}"

    # Exercise all new solvers and verify `scipy` is still absent from sys.modules.
    rng = np.random.default_rng(7)
    phi = np.column_stack([np.ones(40), (rng.random(40) > 0.5).astype(np.float64)])
    scores = rng.uniform(0.0, 2.0, size=40)
    theta = solve_pinball_regression_mm(phi, scores, 0.90)
    assert theta.shape == (2,) and np.all(np.isfinite(theta))

    ctrl = OnlineConformalController(OnlineConformalConfig(alpha=0.10, mode="conformal_pid")).fit_initial(scores)
    ctrl.update(0.5)
    assert not any(m == "scipy" or m.startswith("scipy.") for m in sys.modules)


# ---------------------------------------------------------------------------
# 2. Exact Static ConformalGrammarRouter schema_version=1 & q_hat_override
# ---------------------------------------------------------------------------


def test_static_croq_schema_v1_backward_compat_and_q_override_cpu(tmp_path: Path) -> None:
    """Verify legacy `schema_version=1` JSON round-trip and additive `q_hat_override` hook."""
    legacy_payload = {
        "schema_version": 1,
        "labels": ["alpha", "beta", "gamma", "delta", "epsilon"],
        "field_name": "record_kind",
        "alpha": 0.05,
        "score_mode": "lac",
        "max_lock_k": 3,
        "k_reg": 4,
        "lam": 0.05,
        "allow_empty": True,
        "q_hat": 0.65,
        "n_cal": 120,
        "cal_summary": {"n": 120, "empirical_coverage": 0.958333},
    }
    legacy_json = json.dumps(legacy_payload, indent=2, sort_keys=True)
    router = ConformalGrammarRouter.from_json(legacy_json)

    dumped = router.to_dict()
    assert dumped == legacy_payload
    assert dumped["schema_version"] == 1
    assert set(dumped.keys()) == set(legacy_payload.keys())

    save_path = tmp_path / "legacy_v1.json"
    router.save_json(save_path)
    reloaded = ConformalGrammarRouter.load_json(save_path)
    assert reloaded.to_dict() == legacy_payload

    probs = [0.55, 0.30, 0.10, 0.03, 0.02]
    # Default q_hat_override=None is bit-identical to legacy no-arg call.
    assert router.predict_allowed_set(probs) == router.predict_allowed_set(probs, q_hat_override=None)
    assert router.route_one(probs) == router.route_one(probs, q_hat_override=None)

    # Tight override narrows to singleton; wide override expands to compact_set / open without mutating router.q_hat.
    dec_tight = router.route_one(probs, q_hat_override=0.50)  # p >= 0.50 -> only alpha
    assert dec_tight.allowed_set == ("alpha",)
    assert dec_tight.lock_type == "singleton"
    assert dec_tight.q_hat == pytest.approx(0.50)

    dec_pair = router.route_one(probs, q_hat_override=0.75)  # p >= 0.25 -> alpha, beta
    assert dec_pair.allowed_set == ("alpha", "beta")
    assert dec_pair.lock_type == "compact_set"
    assert dec_pair.lock_spec == "alpha|beta"
    assert dec_pair.q_hat == pytest.approx(0.75)

    dec_inf = router.route_one(probs, q_hat_override=float("inf"))
    assert dec_inf.set_size == 5 and dec_inf.lock_type == "open"

    dec_ninf = router.route_one(probs, q_hat_override=float("-inf"))
    assert dec_ninf.set_size == 0 and dec_ninf.lock_type == "open"

    assert router.q_hat == pytest.approx(0.65)

    batch_decs = router.route_batch([probs, probs], q_hat_overrides=[0.50, 0.75])
    assert batch_decs == [dec_tight, dec_pair]
    assert router.predict_allowed_sets([probs, probs], q_hat_overrides=[0.50, 0.75]) == [
        ["alpha"],
        ["alpha", "beta"],
    ]

    with pytest.raises(ValueError, match="q_hat_override"):
        router.route_one(probs, q_hat_override=float("nan"))
    with pytest.raises(ValueError, match="q_hat_overrides length"):
        router.route_batch([probs], q_hat_overrides=[0.5, 0.6])


# ---------------------------------------------------------------------------
# 3. Finite-Sample +B/(sum w_i + 1) CRC Boundary & Fast/Dense Exact Parity
# ---------------------------------------------------------------------------


def test_weighted_crc_finite_sample_boundary_and_fast_dense_parity_cpu() -> None:
    """Verify mandatory `+B/(sum w_i + 1)` CRC boundary and exact O(alpha*W) vs dense parity."""
    # Uniform weights match split_conformal_quantile across exact boundary ranks.
    for alpha in (0.05, 0.10):
        for n in (5, 9, 10, 19, 20, 39, 80):
            s = np.linspace(0.05, 0.95, n)
            w = np.ones(n, dtype=np.float64)
            q_split = split_conformal_quantile(s, alpha=alpha)
            q_wcrc = weighted_crc_quantile(s, w, alpha=alpha, bound=1.0)
            if math.isinf(q_split):
                assert math.isinf(q_wcrc) and q_wcrc > 0.0
            else:
                assert q_wcrc == pytest.approx(q_split, abs=1e-12)

    # Explicit finite-sample boundary: B / (sum w_i + 1) > alpha MUST yield +inf.
    # With rho=0.80, effective weight sum W <= 1 / (1 - 0.80) = 5.0 -> 1/(5+1) = 0.167 > alpha=0.05.
    ctrl_small_w = OnlineConformalController(
        OnlineConformalConfig(alpha=0.05, mode="weighted_crc", rho=0.80, loss_bound_b=1.0, window_size=64)
    ).fit_initial(np.linspace(0.0, 1.0, 50))
    assert math.isinf(ctrl_small_w.predict_threshold()) and ctrl_small_w.predict_threshold() > 0.0

    # Larger loss bound B=2.0 doubles the required weight mass (n=25, alpha=0.05 -> 2/26 > 0.05 -> +inf;
    # n=40, alpha=0.05 -> 2/41 = 0.0488 <= 0.05 -> finite).
    s25 = np.linspace(0.1, 0.9, 25)
    assert math.isinf(weighted_crc_quantile(s25, np.ones(25), alpha=0.05, bound=2.0))
    s40 = np.linspace(0.1, 0.9, 40)
    assert weighted_crc_quantile(s40, np.ones(40), alpha=0.05, bound=2.0) == pytest.approx(0.9)

    # Exact parity between _FastWeightedScoreWindow (recency + renormalization) and dense weighted_crc_quantile.
    rng = np.random.default_rng(20261207)
    for rho, win_sz, n_steps in ((0.96, 40, 80), (0.50, 20, 420)):
        cal = np.round(rng.uniform(0.0, 1.0, size=60), 2)
        win = _FastWeightedScoreWindow(rho=rho, window_size=win_sz, use_recency=True)
        win.init_from_cal(cal)
        w_cal_base = min(float(cal.size), 1.0 / (1.0 - rho)) / float(cal.size)
        on_list: list[float] = []
        for step in range(1, n_steps + 1):
            s_new = float(np.round(rng.uniform(0.0, 1.0), 2))
            win.push(s_new)
            on_list.append(s_new)
            if len(on_list) > win_sz:
                on_list.pop(0)
            if step in (1, 15, 45, 80, 350, 420) or step <= 25:
                w_cal = np.full(cal.size, w_cal_base * (rho ** step), dtype=np.float64)
                w_on = rho ** np.arange(len(on_list) - 1, -1, -1, dtype=np.float64)
                if float(w_cal.sum()) < 1e-4 and len(on_list) >= 16:
                    sc_ref, w_ref = np.array(on_list, dtype=np.float64), w_on
                else:
                    sc_ref = np.concatenate([cal, np.array(on_list, dtype=np.float64)])
                    w_ref = np.concatenate([w_cal, w_on])
                for a in (0.05, 0.10, 0.25):
                    qf = win.quantile(a, bound=1.0)
                    qd = weighted_crc_quantile(sc_ref, w_ref, a, bound=1.0)
                    if math.isinf(qf) or math.isinf(qd):
                        assert math.isinf(qf) and math.isinf(qd) and (qf > 0) == (qd > 0)
                    else:
                        assert qf == pytest.approx(qd, abs=1e-11)


# ---------------------------------------------------------------------------
# 4. OnlineConformalController Shift Tracking, Latency & Serialization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.05, 0.10])
@pytest.mark.parametrize("shift_kind", ["abrupt", "gradual", "cyclic"])
def test_online_conformal_shift_tracking_and_latency_cpu(alpha: float, shift_kind: str) -> None:
    """Verify Conformal PID & DtACI hold shifted coverage within `[1-alpha-0.02, 1-alpha+0.02]` at `<0.2 ms/item`."""
    rng = np.random.default_rng(101 + int(round(alpha * 100)))
    cal_scores = rng.beta(1.2, 8.0, size=300)  # Clean low-nonconformity calibration regime

    n_stream = 800
    easy_s = rng.beta(1.2, 8.0, size=n_stream)
    hard_s = np.clip(rng.beta(2.2, 3.0, size=n_stream) * 1.4 + 0.15, 0.0, 3.0)
    if shift_kind == "abrupt":
        stream = np.concatenate([easy_s[:150], hard_s[150:]])
    elif shift_kind == "gradual":
        ramp = np.linspace(0.0, 1.0, n_stream)
        stream = (1.0 - ramp) * easy_s + ramp * hard_s
    else:
        stream = np.empty(n_stream, dtype=np.float64)
        blk = 100
        for start in range(0, n_stream, blk):
            use_hard = ((start // blk) % 2) == 1
            src = hard_s if use_hard else easy_s
            stream[start : start + blk] = src[start : start + blk]

    # Static split-conformal baseline suffers severe under-coverage under shift.
    q_static = split_conformal_quantile(cal_scores, alpha=alpha)
    static_cov = float(np.mean(stream <= q_static + 1e-12))
    assert static_cov < (1.0 - alpha) - 0.15

    target = 1.0 - alpha
    for mode in ("conformal_pid", "dtaci", "vanilla_aci"):
        cfg = OnlineConformalConfig(alpha=alpha, mode=mode)  # type: ignore[arg-type]
        ctrl = OnlineConformalController(cfg).fit_initial(cal_scores)
        covered = 0
        t0 = time.process_time()
        for s_t in stream.tolist():
            q_t = ctrl.predict_threshold()
            if s_t <= q_t + 1e-12:
                covered += 1
            ctrl.update(s_t)
        cpu_ms_per_item = (time.process_time() - t0) * 1000.0 / float(n_stream)
        cov = covered / float(n_stream)
        assert abs(cov - target) <= 0.02, (
            f"mode={mode} alpha={alpha} shift={shift_kind}: cov={cov:.4f} outside [{target - 0.02:.4f}, {target + 0.02:.4f}]"
        )
        assert cpu_ms_per_item < 0.2, f"mode={mode} too slow: {cpu_ms_per_item:.4f} ms/item"


def test_online_conformal_serialization_receipt_and_cold_start_cpu() -> None:
    """Verify JSON round-trip mid-stream, receipt semantics, reset(), update_batch(), and cold-start."""
    rng = np.random.default_rng(42)
    cal = rng.uniform(0.0, 1.0, size=120)
    stream = rng.uniform(0.2, 1.5, size=80)

    for mode in ("conformal_pid", "dtaci", "vanilla_aci"):
        ctrl = OnlineConformalController(OnlineConformalConfig(alpha=0.10, mode=mode)).fit_initial(cal)  # type: ignore[arg-type]
        for s in stream[:40].tolist():
            rec = ctrl.update_with_receipt(s)
            assert isinstance(rec, OnlineStepReceipt)
        assert ctrl.step == 40

        restored = OnlineConformalController.from_dict(json.loads(json.dumps(ctrl.to_dict())))
        assert restored.to_dict()["controller_schema_version"] == 1
        assert restored.predict_threshold() == pytest.approx(ctrl.predict_threshold(), abs=1e-12)
        for s in stream[40:].tolist():
            q1 = ctrl.update(s)
            q2 = restored.update(s)
            assert q1 == pytest.approx(q2, abs=1e-12)

    # Cold-start without fit_initial + explicit loss + update_batch + reset:
    # With < B/alpha - 1 observations, mandatory finite-sample CRC guard returns +inf;
    # once enough i.i.d. observations accumulate, threshold becomes finite.
    cold = OnlineConformalController(OnlineConformalConfig(alpha=0.10, mode="conformal_pid"), init_q_hat=0.5)
    assert cold.predict_threshold() == pytest.approx(0.5)
    cold.update(0.2, loss=0.0)
    assert cold.step == 1
    assert math.isinf(cold.predict_threshold()) and cold.predict_threshold() > 0.0
    cold.update_batch(rng.uniform(0.0, 0.8, size=60))
    assert cold.step == 61 and math.isfinite(cold.predict_threshold())
    cold.reset(init_q_hat=0.7)
    assert cold.step == 0 and cold.predict_threshold() == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# 5. BatchGroupConformalRouter (BatchGCP & BatchMVP) + High-K LAC Stability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("score_mode", ["lac", "aps_det"])
def test_batch_group_conformal_worst_group_reduction_cpu(score_mode: str) -> None:
    """Verify BatchGCP and two-sided BatchMVP cut worst-group violation on heterogeneous subgroups."""
    rng = np.random.default_rng(202604)
    labels = [f"cls_{i}" for i in range(12)]
    n_cls = len(labels)
    alpha = 0.10

    def _make_split(n_per_group: int) -> tuple[np.ndarray, list[str], list[str]]:
        probs_all: list[np.ndarray] = []
        y_all: list[str] = []
        g_all: list[str] = []
        # 3 clean/easy groups + 1 harder miscalibrated group so pooled static CROQ severely under-covers `hard_tail`
        group_specs = [
            ("easy_a", 4.6, 0.9, n_per_group),
            ("easy_b", 4.2, 0.9, n_per_group),
            ("medium", 2.8, 1.0, n_per_group),
            ("hard_tail", 1.1, 1.1, n_per_group),
        ]
        for gname, signal, noise_sd, count in group_specs:
            y_idx = rng.integers(0, n_cls, size=count)
            logits = rng.normal(0.0, noise_sd, size=(count, n_cls))
            logits[np.arange(count), y_idx] += signal
            probs_all.append(_softmax(logits))
            y_all.extend(labels[int(yi)] for yi in y_idx)
            g_all.extend([gname] * count)
        return np.concatenate(probs_all, axis=0), y_all, g_all

    cal_probs, cal_y, cal_groups = _make_split(180)
    test_probs, test_y, test_groups = _make_split(200)

    static_router = ConformalGrammarRouter(
        labels, alpha=alpha, score_mode=score_mode, max_lock_k=4  # type: ignore[arg-type]
    ).fit(cal_probs, cal_y)
    static_decs = static_router.route_batch(test_probs)
    target = 1.0 - alpha

    def _worst_group_viol(decs) -> float:
        viols = []
        for gname in ("easy_a", "easy_b", "medium", "hard_tail"):
            idxs = [i for i, g in enumerate(test_groups) if g == gname]
            cov = sum(1 for i in idxs if test_y[i] in decs[i].allowed_set) / float(len(idxs))
            viols.append(max(0.0, target - cov))
        return max(viols)

    static_wgv = _worst_group_viol(static_decs)
    assert static_wgv >= 0.08, f"Expected static CROQ to exhibit >= 8pp worst-group violation, got {static_wgv:.4f}"

    for mode in ("batch_gcp", "batch_mvp"):
        grp_router = BatchGroupConformalRouter(
            static_router,
            mode=mode,  # type: ignore[arg-type]
            min_group_size=10,
            l2_reg=0.05,
        ).fit_groups(cal_probs, cal_y, cal_groups)

        ev = grp_router.evaluate_groups(test_probs, test_y, test_groups)
        assert ev["n"] == len(test_y)
        assert ev["empirical_coverage"] >= target - 0.025
        assert ev["worst_group_violation"] <= static_wgv * 0.50, (
            f"score_mode={score_mode} mode={mode}: wgv={ev['worst_group_violation']:.4f} vs static={static_wgv:.4f}"
        )

        # Serialization round-trip preserves identical thresholds and routing decisions.
        reloaded = BatchGroupConformalRouter.from_dict(json.loads(json.dumps(grp_router.to_dict())))
        assert reloaded.route_batch(test_probs[:24], groups=test_groups[:24]) == grp_router.route_batch(
            test_probs[:24], groups=test_groups[:24]
        )


def test_high_k_lac_smooth_log_space_avoids_q1_cliff_cpu() -> None:
    """Verify `K=100` `lac` operates in monotone `-log(clip(p_y, 1e-6, 1.0))` space without hitting the `q >= 1` cliff."""
    rng = np.random.default_rng(777)
    n_cls = 100
    labels = [f"intent_{i:03d}" for i in range(n_cls)]

    # Build K=100 probabilities with distinct top-5 candidates and 95 tiny tail probabilities (~1e-4).
    def _make_high_k(n: int, signal: float) -> tuple[np.ndarray, np.ndarray]:
        y_idx = rng.integers(0, n_cls, size=n)
        logits = np.full((n, n_cls), -6.5, dtype=np.float64)
        for i in range(n):
            yi = int(y_idx[i])
            rivals = (yi + np.arange(1, 5)) % n_cls
            logits[i, yi] = signal + float(rng.normal(0.0, 0.7))
            logits[i, rivals] = 1.6 + rng.normal(0.0, 0.5, size=4)
        return _softmax(logits), y_idx

    cal_p_easy, cal_y_easy = _make_high_k(200, signal=4.5)
    cal_p_hard, cal_y_hard = _make_high_k(200, signal=1.8)
    cal_p = np.concatenate([cal_p_easy, cal_p_hard], axis=0)
    cal_y = np.concatenate([cal_y_easy, cal_y_hard], axis=0)
    cal_g = ["easy"] * 200 + ["hard"] * 200

    # 1. Static pooled parity between raw `lac` (1 - p) and smooth `-log(clip(p, 1e-6, 1.0))`.
    raw_smat = compute_nonconformity_scores(cal_p, score_mode="lac")
    smooth_smat = compute_smooth_score_matrix(cal_p, score_mode="lac")
    q_raw = split_conformal_quantile(raw_smat[np.arange(cal_y.size), cal_y], alpha=0.05)
    q_smooth = split_conformal_quantile(smooth_smat[np.arange(cal_y.size), cal_y], alpha=0.05)
    assert np.array_equal(raw_smat <= q_raw + 1e-12, smooth_smat <= q_smooth + 1e-12)
    assert smooth_lac_to_raw_q(raw_lac_to_smooth_q(0.97)) == pytest.approx(0.97, abs=1e-12)
    assert smooth_lac_to_raw_q(-0.1) == float("-inf")
    assert math.isinf(smooth_lac_to_raw_q(-math.log(1e-6))) and smooth_lac_to_raw_q(-math.log(1e-6)) > 0.0

    # 2. Group + online additive shift on K=100 hard items stays strictly below q=1.0 cliff (compact sets, NOT 100!).
    base = ConformalGrammarRouter(labels, alpha=0.05, score_mode="lac", max_lock_k=4).fit(cal_p, cal_y.tolist())
    grp = BatchGroupConformalRouter(
        base,
        mode="batch_gcp",
        online_config=OnlineConformalConfig(alpha=0.05, mode="conformal_pid"),
        min_group_size=10,
    ).fit_groups(cal_p, cal_y.tolist(), cal_g)

    test_p_hard, _ = _make_high_k(60, signal=1.8)
    decs = grp.route_batch(test_p_hard, groups=["hard"] * 60)
    mean_sz = float(np.mean([d.set_size for d in decs]))
    max_sz = max(d.set_size for d in decs)
    # In smooth -log(p) space, top ~5 plausible classes are included while the 95 ~1e-4 tail classes stay excluded.
    assert mean_sz < 10.0 and max_sz < 20, f"High-K LAC hit q>=1 cliff! mean_sz={mean_sz:.2f}, max_sz={max_sz}"
    assert all(d.q_hat < 1.0 for d in decs)

    # Also test GroupBasisBuilder standalone with probability metadata
    meta = {
        "top1_prob": np.max(cal_p, axis=1),
        "margin": np.sort(cal_p, axis=1)[:, -1] - np.sort(cal_p, axis=1)[:, -2],
        "norm_entropy": -np.sum(cal_p * np.log(np.clip(cal_p, 1e-12, 1.0)), axis=1) / math.log(n_cls),
    }
    basis = GroupBasisBuilder(min_group_frac=0.04, min_group_size=10).fit(meta)
    phi = basis.transform(meta)
    assert phi.shape[0] == cal_p.shape[0] and phi.shape[1] >= 2
    assert np.all(phi[:, 0] == 1.0)


# ---------------------------------------------------------------------------
# 6. End-to-End FewShotPrototypeRouter Opt-In Online + Group Conformal Round-Trip
# ---------------------------------------------------------------------------


def test_fewshot_router_opt_in_online_and_group_conformal_roundtrip_cpu() -> None:
    """Verify default FewShotPrototypeRouter is unchanged and opt-in online+group round-trip tracks shifts."""
    rng = np.random.default_rng(202612)
    n_classes = 8
    dim = 64
    cats = [f"cat_{i}" for i in range(n_classes)]
    centers = _unit_rows(rng.normal(size=(n_classes, dim)).astype(np.float32))

    def _sample(n_per_cls: int, noise_scale: float) -> tuple[np.ndarray, list[str]]:
        vecs, lbls = [], []
        for ci, cat in enumerate(cats):
            v = centers[ci][None, :] + rng.normal(scale=noise_scale, size=(n_per_cls, dim)).astype(np.float32)
            vecs.append(_unit_rows(v))
            lbls.extend([cat] * n_per_cls)
        return np.concatenate(vecs, axis=0), lbls

    X_sup, y_sup = _sample(16, noise_scale=0.08)

    # Mixed-group dev split: 2 clean groups + 1 noisier group + OOS rows
    X_dev_clean, y_dev_clean = _sample(15, noise_scale=0.08)
    X_dev_noisy, y_dev_noisy = _sample(15, noise_scale=0.22)
    X_dev_oos = _unit_rows(rng.normal(size=(24, dim)).astype(np.float32))
    X_dev = np.concatenate([X_dev_clean, X_dev_noisy, X_dev_oos], axis=0)
    y_dev = y_dev_clean + y_dev_noisy + ["oos"] * 24
    g_dev = ["clean"] * len(y_dev_clean) + ["noisy"] * len(y_dev_noisy) + ["oos_grp"] * 24

    base_schema = {
        "type": "object",
        "properties": {"category": {"type": "string", "enum": cats}},
        "required": ["category"],
    }

    # 1. Default router (opt-in disabled) stays 100% legacy.
    r_default = FewShotPrototypeRouter(
        mrl_dim=64, use_int8=True, covariance_mode="diag", croq_alpha=0.10, enable_hygiene=False
    ).fit(X_sup, y_sup)
    r_default.calibrate(X_dev, y_dev)
    assert r_default.group_croq_router_ is None
    assert r_default.online_controller_ is None
    with pytest.raises(RuntimeError, match="Online conformal control is not enabled"):
        r_default.observe_feedback(X_dev[:2], y_dev[:2])

    # Confirm route_with_croq without q_hat_overrides stays identical.
    scored_sample = r_default.score_embeddings(X_dev[:4])
    assert r_default.croq_router_ is not None
    assert route_with_croq(scored_sample["probs"], r_default.croq_router_) == route_with_croq(
        scored_sample["probs"], r_default.croq_router_, q_hat_overrides=None
    )

    # 2. Opt-in BatchGCP + Conformal PID round-trip: calibrate(dev_groups) -> predict_croq(groups) -> observe_feedback
    online_cfg = OnlineConformalConfig(alpha=0.10, mode="conformal_pid", rho=0.98)
    r_online_grp = FewShotPrototypeRouter(
        mrl_dim=64,
        use_int8=True,
        covariance_mode="diag",
        croq_alpha=0.10,
        croq_score_mode="lac",
        oos_policy="in_scope_quantile",
        in_scope_oos_quantile=0.01,
        enable_hygiene=True,
        min_alpha_chars=12,
        online_conformal=online_cfg,
        group_conformal_mode="batch_gcp",
        min_group_cal_size=10,
    ).fit(X_sup, y_sup)
    r_online_grp.calibrate(X_dev, y_dev, dev_groups=g_dev)

    assert r_online_grp.group_croq_router_ is not None
    assert r_online_grp.online_controller_ is not None
    assert set(r_online_grp.group_croq_router_.group_names_) == {"clean", "noisy"}

    # Stream under severe distribution shift (heavier noise than dev): causal predict -> feedback tracks coverage!
    X_shift, y_shift = _sample(35, noise_scale=0.30)  # 280 shifted items
    perm = rng.permutation(len(y_shift))
    X_shift = X_shift[perm]
    y_shift = [y_shift[int(i)] for i in perm]
    g_shift = ["noisy"] * len(y_shift)

    # Static default router coverage collapses on heavily shifted noise
    static_decs = r_default.predict_croq(X_shift)
    static_set_cov = sum(1 for d, y in zip(static_decs, y_shift) if y in d.conformal_set) / float(len(y_shift))

    online_covered = 0
    for i in range(len(y_shift)):
        dec = r_online_grp.predict_croq(
            X_shift[i : i + 1], base_schema=base_schema, groups=[g_shift[i]]
        )[0]
        if y_shift[i] in dec.conformal_set:
            online_covered += 1
        fb = r_online_grp.observe_feedback(X_shift[i : i + 1], [y_shift[i]], groups=[g_shift[i]])
        assert fb["n_updated"] == 1
        assert fb["step"] == i + 1

    online_cov = online_covered / float(len(y_shift))
    assert static_set_cov < 0.85, f"Expected static shifted set coverage < 0.85, got {static_set_cov:.4f}"
    assert abs(online_cov - 0.90) <= 0.025, f"Expected online+group shifted coverage near 0.90, got {online_cov:.4f}"

    # 3. Hygiene & OOS filtering inside observe_feedback (must skip unusable_ocr & oos without error)
    step_before = r_online_grp.online_controller_.step
    fb_mix = r_online_grp.observe_feedback(
        np.concatenate([X_shift[:3]], axis=0),
        true_labels=[y_shift[0], "oos", y_shift[2]],
        texts=[
            "Valid detailed customer inquiry text for feedback.",
            "Another valid text that is out of scope.",
            "bad",  # fails min_alpha_chars=12 -> unusable_ocr
        ],
        groups=["noisy", "noisy", "noisy"],
    )
    assert fb_mix["n_total"] == 3
    assert fb_mix["n_updated"] == 1
    assert fb_mix["n_skipped_oos"] == 1
    assert fb_mix["n_skipped_hygiene"] == 1
    assert fb_mix["step"] == step_before + 1

    # Unknown non-OOS label raises KeyError cleanly
    with pytest.raises(KeyError, match="Unknown feedback label"):
        r_online_grp.observe_feedback(X_shift[:1], ["nonexistent_category"])

    # 4. Opt-in BatchMVP WITHOUT dev_groups (uses automatic probability-uncertainty groups) + online-only DtACI
    r_mvp_auto = FewShotPrototypeRouter(
        mrl_dim=64,
        use_int8=True,
        covariance_mode="diag",
        croq_alpha=0.10,
        enable_hygiene=False,
        group_conformal_mode="batch_mvp",
        min_group_cal_size=10,
    ).fit(X_sup, y_sup, dev_embeddings=X_dev, dev_labels=y_dev)
    assert r_mvp_auto.group_croq_router_ is not None
    assert r_mvp_auto.group_croq_router_.prob_basis_ is not None
    mvp_decs = r_mvp_auto.predict_croq(X_shift[:16], base_schema=base_schema)
    assert len(mvp_decs) == 16

    r_dtaci_only = FewShotPrototypeRouter(
        mrl_dim=64,
        use_int8=True,
        covariance_mode="diag",
        croq_alpha=0.10,
        enable_hygiene=False,
        online_conformal=OnlineConformalConfig(alpha=0.10, mode="dtaci"),
        group_conformal_mode="none",
    ).fit(X_sup, y_sup, dev_embeddings=X_dev, dev_labels=y_dev)
    assert r_dtaci_only.group_croq_router_ is None
    assert r_dtaci_only.online_controller_ is not None
    dtaci_decs = r_dtaci_only.predict_croq(X_shift[:8])
    assert len(dtaci_decs) == 8
    fb_dtaci = r_dtaci_only.observe_feedback(X_shift[:8], y_shift[:8])
    assert fb_dtaci["n_updated"] == 8 and fb_dtaci["step"] == 8


# ---------------------------------------------------------------------------
# 7. P0/P1/P2 Regression Coverage: Minority Hard Subgroups, raps_det, & Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("p_hard", [0.05, 0.10])
def test_minority_hard_subgroup_coverage_and_mvp_patching_cpu(p_hard: float) -> None:
    """Verify P0-1 fix: minority 5% and 10% hard subgroups reach target `1 - alpha` and MVP patches fire."""
    rng = np.random.default_rng(202607 + int(round(p_hard * 100)))
    n_cls = 10
    labels = [f"cls_{i}" for i in range(n_cls)]
    alpha = 0.05
    target = 1.0 - alpha

    def _gen(n_easy: int, n_hard: int) -> tuple[np.ndarray, list[str], list[str]]:
        ye = rng.integers(0, n_cls, size=n_easy)
        le = rng.normal(0.0, 0.8, size=(n_easy, n_cls))
        le[np.arange(n_easy), ye] += 4.5
        yh = rng.integers(0, n_cls, size=n_hard)
        lh = rng.normal(0.0, 1.0, size=(n_hard, n_cls))
        lh[np.arange(n_hard), yh] += 0.8
        probs = np.concatenate([_softmax(le), _softmax(lh)], axis=0)
        y = [labels[int(i)] for i in ye] + [labels[int(i)] for i in yh]
        g = ["easy"] * n_easy + ["hard"] * n_hard
        return probs, y, g

    n_cal = 2000
    n_hard_cal = int(round(n_cal * p_hard))
    cal_p, cal_y, cal_g = _gen(n_cal - n_hard_cal, n_hard_cal)
    ev_p, ev_y, ev_g = _gen(1000, 400)

    static_r = ConformalGrammarRouter(labels, alpha=alpha, score_mode="lac", max_lock_k=4).fit(cal_p, cal_y)
    static_decs = static_r.route_batch(ev_p)
    hard_idxs = [i for i, g in enumerate(ev_g) if g == "hard"]
    static_hard_cov = sum(1 for i in hard_idxs if ev_y[i] in static_decs[i].allowed_set) / float(len(hard_idxs))
    assert static_hard_cov < 0.70, f"Expected static pooled CROQ to under-cover minority hard group, got {static_hard_cov:.3f}"

    # Both default batch_gcp and batch_mvp hit target 1 - alpha on the minority hard subgroup
    # (in-sample exact ~0.95 and held-out within finite-sample tolerance of the subgroup oracle).
    cal_smat = compute_smooth_score_matrix(cal_p, score_mode="lac")
    y_cal_idx = np.array([static_r._label_to_idx[y] for y in cal_y], dtype=np.int64)
    cal_true_s = cal_smat[np.arange(len(cal_y)), y_cal_idx]
    h_cal_mask = np.array([g == "hard" for g in cal_g])

    for mode in ("batch_gcp", "batch_mvp"):
        r = BatchGroupConformalRouter(static_r, mode=mode, min_group_size=10).fit_groups(cal_p, cal_y, cal_g)  # type: ignore[arg-type]
        q_hard_cal = r.effective_q_hat("hard", space="smooth")
        cal_hard_cov = float(np.mean(cal_true_s[h_cal_mask] <= q_hard_cal + 1e-12))
        assert cal_hard_cov >= target - 0.01, f"p_hard={p_hard} mode={mode}: cal_hard_cov={cal_hard_cov:.4f}"

        ev = r.evaluate_groups(ev_p, ev_y, ev_g)
        hard_cov = ev["per_group"]["hard"]["coverage"]
        easy_cov = ev["per_group"]["easy"]["coverage"]
        assert hard_cov >= target - 0.04, f"p_hard={p_hard} mode={mode}: hard_cov={hard_cov:.4f} < {target - 0.04:.4f}"
        assert easy_cov >= target - 0.025, f"p_hard={p_hard} mode={mode}: easy_cov={easy_cov:.4f} < {target - 0.025:.4f}"

    # Under explicit stronger L2 shrinkage, BatchMVP MUST actively emit mvp_patches_ (not drop them at s_hi)
    # and lift minority hard subgroup coverage dramatically above regularized BatchGCP.
    r_gcp_reg = BatchGroupConformalRouter(
        static_r, mode="batch_gcp", min_group_size=10, l2_reg=0.07
    ).fit_groups(cal_p, cal_y, cal_g)
    r_mvp_reg = BatchGroupConformalRouter(
        static_r, mode="batch_mvp", min_group_size=10, l2_reg=0.07
    ).fit_groups(cal_p, cal_y, cal_g)
    assert len(r_mvp_reg.mvp_patches_) >= 1, "Expected BatchMVP to apply subgroup patches instead of clipping at s_hi"
    cov_gcp_reg = r_gcp_reg.evaluate_groups(ev_p, ev_y, ev_g)["per_group"]["hard"]["coverage"]
    cov_mvp_reg = r_mvp_reg.evaluate_groups(ev_p, ev_y, ev_g)["per_group"]["hard"]["coverage"]
    assert cov_mvp_reg > cov_gcp_reg + 0.15
    assert cov_mvp_reg >= 0.85


def test_raps_det_end_to_end_online_group_and_fewshot_cpu() -> None:
    """Verify `raps_det` mode end-to-end across BatchGCP, BatchMVP, OnlineConformalController, and FewShotPrototypeRouter."""
    rng = np.random.default_rng(909)
    n_cls = 10
    dim = 48
    cats = [f"raps_{i}" for i in range(n_cls)]
    centers = _unit_rows(rng.normal(size=(n_cls, dim)).astype(np.float32))

    def _sample(n_per_cls: int, noise: float) -> tuple[np.ndarray, list[str]]:
        vs, ls = [], []
        for ci, c in enumerate(cats):
            vs.append(_unit_rows(centers[ci][None, :] + rng.normal(scale=noise, size=(n_per_cls, dim)).astype(np.float32)))
            ls.extend([c] * n_per_cls)
        return np.concatenate(vs, axis=0), ls

    X_sup, y_sup = _sample(12, 0.08)
    X_dev_a, y_dev_a = _sample(12, 0.08)
    X_dev_b, y_dev_b = _sample(12, 0.24)
    X_dev = np.concatenate([X_dev_a, X_dev_b], axis=0)
    y_dev = y_dev_a + y_dev_b
    g_dev = ["clean"] * len(y_dev_a) + ["hard"] * len(y_dev_b)

    X_test, y_test = _sample(8, 0.22)
    g_test = ["hard"] * len(y_test)

    for gmode in ("batch_gcp", "batch_mvp"):
        fsr = FewShotPrototypeRouter(
            mrl_dim=dim,
            use_int8=True,
            covariance_mode="diag",
            croq_alpha=0.10,
            croq_score_mode="raps_det",
            k_reg=3,
            lam=0.05,
            enable_hygiene=False,
            online_conformal=OnlineConformalConfig(alpha=0.10, mode="conformal_pid"),
            group_conformal_mode=gmode,  # type: ignore[arg-type]
            min_group_cal_size=10,
        ).fit(X_sup, y_sup, dev_embeddings=X_dev, dev_labels=y_dev, dev_groups=g_dev)

        assert fsr.croq_router_ is not None and fsr.croq_router_.score_mode == "raps_det"
        assert fsr.group_croq_router_ is not None and fsr.group_croq_router_.score_mode == "raps_det"
        decs = fsr.predict_croq(X_test, groups=g_test)
        assert len(decs) == len(y_test)
        assert all(math.isfinite(d.q_hat) or math.isinf(d.q_hat) for d in decs if d.q_hat is not None)
        fb = fsr.observe_feedback(X_test[:10], y_test[:10], groups=g_test[:10])
        assert fb["n_updated"] == 10 and fb["step"] == 10


def test_p1_p2_edge_cases_atomicity_validation_and_multi_tag_groups_cpu() -> None:
    """Regression tests for P1-1..P1-5 and P2 polish items."""
    rng = np.random.default_rng(31415)
    n_cls = 6
    dim = 32
    cats = [f"lbl_{i}" for i in range(n_cls)]
    centers = _unit_rows(rng.normal(size=(n_cls, dim)).astype(np.float32))

    def _sample(n_per_cls: int, noise: float) -> tuple[np.ndarray, list[str]]:
        vs, ls = [], []
        for ci, c in enumerate(cats):
            vs.append(_unit_rows(centers[ci][None, :] + rng.normal(scale=noise, size=(n_per_cls, dim)).astype(np.float32)))
            ls.extend([c] * n_per_cls)
        return np.concatenate(vs, axis=0), ls

    X_sup, y_sup = _sample(10, 0.08)
    X_dev, y_dev = _sample(15, 0.14)
    g_dev = ["grp_a" if i % 2 == 0 else "grp_b" for i in range(len(y_dev))]

    # [P1-5] Mismatched alpha in constructor raises ValueError in both BatchGroupConformalRouter and FewShotPrototypeRouter.
    base_croq = ConformalGrammarRouter(cats, alpha=0.05, score_mode="lac", q_hat=0.5)
    with pytest.raises(ValueError, match="online_config.alpha"):
        BatchGroupConformalRouter(base_croq, online_config=OnlineConformalConfig(alpha=0.10))
    with pytest.raises(ValueError, match="online_conformal.alpha"):
        FewShotPrototypeRouter(croq_alpha=0.05, online_conformal=OnlineConformalConfig(alpha=0.10))

    # [P1-5] calibrate(..., croq_alpha=...) cleanly aligns online_controller_ & group_croq_router_ alpha.
    fsr = FewShotPrototypeRouter(
        mrl_dim=dim,
        use_int8=True,
        covariance_mode="diag",
        croq_alpha=0.05,
        croq_score_mode="lac",
        enable_hygiene=False,
        online_conformal=OnlineConformalConfig(alpha=0.05, mode="conformal_pid"),
        group_conformal_mode="batch_gcp",
        min_group_cal_size=10,
    ).fit(X_sup, y_sup)
    fsr.calibrate(X_dev, y_dev, dev_groups=g_dev, croq_alpha=0.12)
    assert fsr.croq_router_ is not None and fsr.croq_router_.alpha == pytest.approx(0.12)
    assert fsr.group_croq_router_ is not None and fsr.group_croq_router_.alpha == pytest.approx(0.12)
    assert fsr.online_controller_ is not None and fsr.online_controller_.config.alpha == pytest.approx(0.12)

    # [P1-1] Empty observe_feedback under group_conformal_mode != "none" returns effective_q_hat(space="raw")!
    expected_q = fsr.group_croq_router_.effective_q_hat(space="raw")
    fb_empty_txt = fsr.observe_feedback(texts=[], true_labels=[])
    fb_empty_emb = fsr.observe_feedback(np.empty((0, dim), dtype=np.float32), [])
    assert fb_empty_txt["q_hat"] == pytest.approx(expected_q, abs=1e-12)
    assert fb_empty_emb["q_hat"] == pytest.approx(expected_q, abs=1e-12)
    assert fb_empty_txt["n_updated"] == 0 and fb_empty_emb["n_updated"] == 0

    # [P1-3] Atomicity on unknown feedback label: batch [valid, unknown] leaves online state completely unchanged!
    step_pre = fsr.online_controller_.step
    q_pre = fsr.online_controller_.predict_threshold()
    alpha_pre = fsr.online_controller_.alpha_eff
    with pytest.raises(KeyError, match="Unknown feedback label"):
        fsr.observe_feedback(X_dev[:2], [y_dev[0], "bogus_label"], groups=["grp_a", "grp_b"])
    assert fsr.online_controller_.step == step_pre
    assert fsr.online_controller_.predict_threshold() == pytest.approx(q_pre, abs=1e-12)
    assert fsr.online_controller_.alpha_eff == pytest.approx(alpha_pre, abs=1e-12)

    # [P1-4] Passing single str or bytes as batch groups raises TypeError everywhere.
    for bad_grp in ("grp_a", b"grp_a"):
        with pytest.raises(TypeError, match="dev_groups"):
            fsr.calibrate(X_dev[:5], y_dev[:5], dev_groups=bad_grp)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="groups"):
            fsr.predict_croq(X_dev[:5], groups=bad_grp)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="groups"):
            fsr.observe_feedback(X_dev[:5], y_dev[:5], groups=bad_grp)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="cal_groups"):
            BatchGroupConformalRouter(base_croq).fit_groups(np.full((5, n_cls), 1.0 / n_cls), [0] * 5, bad_grp)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="groups"):
            fsr.group_croq_router_.route_batch(np.full((5, n_cls), 1.0 / n_cls), groups=bad_grp)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="groups"):
            fsr.group_croq_router_.evaluate_groups(np.full((5, n_cls), 1.0 / n_cls), [0] * 5, bad_grp)  # type: ignore[arg-type]

    # [P1-2] conformal_pid with k_i == 0.0 never saturates to +-inf even after 100 consecutive misses.
    cal_s = np.linspace(0.05, 0.95, 100)
    ctrl_ki0 = OnlineConformalController(
        OnlineConformalConfig(alpha=0.10, mode="conformal_pid", k_i=0.0, k_d=0.0, rho=0.99)
    ).fit_initial(cal_s)
    for _ in range(100):
        ctrl_ki0.update(10.0)  # consecutive misses push err_sum / h_t >> 0.99
    assert ctrl_ki0.alpha_eff == pytest.approx(0.10, abs=1e-12)
    assert math.isfinite(ctrl_ki0.predict_threshold())

    # [P2] Unseen test-time groups fall back cleanly to intercept; overlapping multi-tag groups work end-to-end.
    unseen_decs = fsr.predict_croq(X_dev[:4], groups=["never_seen_group"] * 4)
    assert len(unseen_decs) == 4
    expected_intercept_q = fsr.group_croq_router_.effective_q_hat(group_id=None, space="raw")
    assert all(d.q_hat == pytest.approx(expected_intercept_q, abs=1e-12) for d in unseen_decs)

    multi_tags = [
        ("domain_a", "long") if i % 3 == 0 else (("domain_b", "short") if i % 3 == 1 else ("domain_a", "short"))
        for i in range(len(y_dev))
    ]
    fsr_multi = FewShotPrototypeRouter(
        mrl_dim=dim, use_int8=True, covariance_mode="diag", croq_alpha=0.10,
        enable_hygiene=False, group_conformal_mode="batch_mvp", min_group_cal_size=10,
    ).fit(X_sup, y_sup, dev_embeddings=X_dev, dev_labels=y_dev, dev_groups=multi_tags)
    assert fsr_multi.group_croq_router_ is not None
    assert {"domain_a", "domain_b", "long", "short"} <= set(fsr_multi.group_croq_router_.group_names_)
    multi_decs = fsr_multi.predict_croq(X_dev[:6], groups=multi_tags[:6])
    assert len(multi_decs) == 6

    # [P2] evaluate_groups([], [], []) matches ConformalGrammarRouter.evaluate([], []) keys cleanly.
    empty_ev = fsr.group_croq_router_.evaluate_groups([], [], [])
    assert empty_ev["n"] == 0
    assert empty_ev["singleton_rate"] == 0.0 and empty_ev["compact_rate"] == 0.0 and empty_ev["open_fallback_rate"] == 0.0
    assert empty_ev["worst_group_violation"] == 0.0 and empty_ev["per_group"] == {}

    # [P2] route_with_croq mixed [float, None] overrides apply override selectively without mutating base router.
    probs_pair = np.array(
        [[0.55, 0.30, 0.05, 0.04, 0.03, 0.03], [0.55, 0.30, 0.05, 0.04, 0.03, 0.03]],
        dtype=np.float64,
    )
    mixed_decs = route_with_croq(probs_pair, base_croq, q_hat_overrides=[0.75, None])
    assert mixed_decs[0].set_size == 2 and mixed_decs[0].q_hat == pytest.approx(0.75)
    assert mixed_decs[1].set_size == 1 and mixed_decs[1].q_hat == pytest.approx(0.50)

    # [P2] window_size < 16 cal-drop, ultra-small alpha < 0.005, and hyperparameter validation.
    win_small = _FastWeightedScoreWindow(rho=0.5, window_size=8, use_recency=True)
    win_small.init_from_cal(np.linspace(0.0, 1.0, 20))
    for _ in range(30):
        win_small.push(0.5)
    assert win_small._cal_active is False

    logits_big = rng.normal(0.0, 1.0, size=(500, n_cls))
    y_big = rng.integers(0, n_cls, size=500)
    logits_big[np.arange(500), y_big] += 3.5
    p_big = _softmax(logits_big)
    r_tiny_alpha = BatchGroupConformalRouter(cats, alpha=0.002, score_mode="lac", mode="batch_mvp").fit_groups(
        p_big, y_big.tolist(), ["g0" if i < 250 else "g1" for i in range(500)]
    )
    assert r_tiny_alpha.theta_ is not None and np.all(np.isfinite(r_tiny_alpha.theta_))

    with pytest.raises(ValueError, match="l2_reg"):
        BatchGroupConformalRouter(base_croq, l2_reg=-0.1)
    with pytest.raises(ValueError, match="mvp_step_damp"):
        BatchGroupConformalRouter(base_croq, mvp_step_damp=0.0)
    with pytest.raises(ValueError, match="mvp_max_rounds"):
        BatchGroupConformalRouter(base_croq, mvp_max_rounds=-1)
    with pytest.raises(ValueError, match="mvp_n_bins"):
        BatchGroupConformalRouter(base_croq, mvp_n_bins=-2)
    with pytest.raises(ValueError, match="mvp_tol"):
        BatchGroupConformalRouter(base_croq, mvp_tol=-0.01)
    with pytest.raises(ValueError, match="l2_reg"):
        solve_pinball_regression_mm(np.ones((5, 1)), np.ones(5), 0.9, l2_reg=-1.0)


def test_fast_shared_top_level_croq_export_parity_cpu() -> None:
    """Every public croq symbol is re-exported cleanly at top-level fast_shared without scipy/MLX."""
    import fast_shared
    import fast_shared.croq as croq_mod

    missing = set(croq_mod.__all__) - set(fast_shared.__all__)
    assert not missing, f"croq symbols missing from fast_shared.__all__: {sorted(missing)}"
    for name in croq_mod.__all__:
        assert getattr(fast_shared, name) is getattr(croq_mod, name)


# ---------------------------------------------------------------------------
# 8. fs-1tuc: Simultaneous Batch B=16..32 Pre-Batch q_0 & pid_t0 >= max(40, 2*B)
# ---------------------------------------------------------------------------


def test_online_conformal_simultaneous_batch_pre_batch_q0_and_pid_t0_guard_cpu() -> None:
    """Verify simultaneous `observe_feedback(B)` scores all B items vs pre-batch `q_0` and enforces `pid_t0 >= max(40, 2*B)`."""
    rng = np.random.default_rng(20261208)
    cal = rng.beta(1.2, 8.0, size=200)

    # 1. Pre-batch q_0 invariant + pid_t0 >= max(40, 2*B) guard (even if config t0 < 40)
    for b_sz in (16, 24, 32):
        cfg = OnlineConformalConfig(alpha=0.05, mode="conformal_pid", t0=10.0)
        ctrl = OnlineConformalController(cfg).fit_initial(cal)
        q0 = ctrl.predict_threshold()
        # Construct shifted burst where EVERY item strictly exceeds pre-batch q0.
        burst = [q0 + 0.25 + 0.01 * i for i in range(b_sz)]
        receipts = ctrl.update_batch_with_receipts(burst)

        assert len(receipts) == b_sz
        assert all(r.q_t == pytest.approx(q0, abs=1e-12) for r in receipts)
        assert all(r.err_t == 1.0 for r in receipts), "Batch items 1..B-1 must be scored against pre-batch q_0"
        assert ctrl.step == b_sz
        assert ctrl.pid_t0 >= max(40.0, 2.0 * float(b_sz))
        assert ctrl.pid_t0 == pytest.approx(float(max(40, 2 * b_sz)))

        # Serialization preserves max_batch_size / pid_t0 guard.
        restored = OnlineConformalController.from_dict(json.loads(json.dumps(ctrl.to_dict())))
        assert restored.pid_t0 == pytest.approx(ctrl.pid_t0)
        assert restored.predict_threshold() == pytest.approx(ctrl.predict_threshold(), abs=1e-12)

    # 2. Permutation invariance within a simultaneous batch (B=16 and B=32) across all 4 modes
    for mode in ("conformal_pid", "dtaci", "vanilla_aci", "weighted_crc"):
        batch_vals = rng.uniform(0.05, 1.5, size=24).tolist()
        perm = rng.permutation(24)
        shuffled_vals = [batch_vals[int(i)] for i in perm]
        c_a = OnlineConformalController(OnlineConformalConfig(alpha=0.10, mode=mode)).fit_initial(cal)  # type: ignore[arg-type]
        c_b = OnlineConformalController(OnlineConformalConfig(alpha=0.10, mode=mode)).fit_initial(cal)  # type: ignore[arg-type]
        qa = c_a.observe_feedback(batch_vals)
        qb = c_b.observe_feedback(shuffled_vals)
        assert qa == pytest.approx(qb, abs=1e-12)
        assert c_a.alpha_eff == pytest.approx(c_b.alpha_eff, abs=1e-12)

    # 3. Scalar observe_feedback parity with update() and atomic error validation (zero state mutation)
    c_sc = OnlineConformalController(OnlineConformalConfig(alpha=0.10, mode="conformal_pid")).fit_initial(cal)
    c_up = OnlineConformalController(OnlineConformalConfig(alpha=0.10, mode="conformal_pid")).fit_initial(cal)
    assert c_sc.observe_feedback(0.42) == pytest.approx(c_up.update(0.42), abs=1e-12)
    step_before = c_sc.step
    q_before = c_sc.predict_threshold()
    with pytest.raises(ValueError, match="finite"):
        c_sc.observe_feedback([0.1, 0.2, float("nan"), 0.3])
    assert c_sc.step == step_before
    assert c_sc.predict_threshold() == pytest.approx(q_before, abs=1e-12)


@pytest.mark.parametrize("batch_size", [16, 32])
@pytest.mark.parametrize("alpha", [0.05, 0.10])
@pytest.mark.parametrize("shift_kind", ["abrupt", "gradual", "cyclic"])
def test_online_conformal_batched_b16_b32_shift_coverage_cpu(
    batch_size: int, alpha: float, shift_kind: str
) -> None:
    """Verify B=16..32 simultaneous-batch shift coverage across Conformal PID, DtACI, and Vanilla ACI."""
    rng = np.random.default_rng(101 + int(round(alpha * 100)))
    cal_scores = rng.beta(1.2, 8.0, size=300)
    n_stream = 800
    easy_s = rng.beta(1.2, 8.0, size=n_stream)
    hard_s = np.clip(rng.beta(2.2, 3.0, size=n_stream) * 1.4 + 0.15, 0.0, 3.0)
    if shift_kind == "abrupt":
        stream = np.concatenate([easy_s[:150], hard_s[150:]])
    elif shift_kind == "gradual":
        ramp = np.linspace(0.0, 1.0, n_stream)
        stream = (1.0 - ramp) * easy_s + ramp * hard_s
    else:
        stream = np.empty(n_stream, dtype=np.float64)
        blk = 100
        for start in range(0, n_stream, blk):
            src = hard_s if ((start // blk) % 2) == 1 else easy_s
            stream[start : start + blk] = src[start : start + blk]

    target = 1.0 - alpha
    for mode in ("conformal_pid", "dtaci", "vanilla_aci"):
        ctrl = OnlineConformalController(OnlineConformalConfig(alpha=alpha, mode=mode)).fit_initial(cal_scores)  # type: ignore[arg-type]
        covered = 0
        for start in range(0, n_stream, batch_size):
            batch = stream[start : start + batch_size].tolist()
            q0 = ctrl.predict_threshold()
            covered += sum(1 for s in batch if s <= q0 + 1e-12)
            ctrl.observe_feedback(batch)
        cov = covered / float(n_stream)
        assert abs(cov - target) <= 0.025, (
            f"mode={mode} B={batch_size} alpha={alpha} shift={shift_kind}: "
            f"cov={cov:.4f} outside [{target - 0.025:.4f}, {target + 0.025:.4f}]"
        )
        if mode == "conformal_pid":
            assert ctrl.pid_t0 >= max(40.0, 2.0 * float(batch_size))


@pytest.mark.parametrize("batch_size", [16, 32])
def test_fewshot_router_batched_b16_b32_observe_feedback_shift_coverage_cpu(batch_size: int) -> None:
    """Verify end-to-end FewShotPrototypeRouter B=16..32 simultaneous predict_croq -> observe_feedback under shift."""
    rng = np.random.default_rng(202612 + batch_size)
    n_classes = 8
    dim = 64
    cats = [f"cat_{i}" for i in range(n_classes)]
    centers = _unit_rows(rng.normal(size=(n_classes, dim)).astype(np.float32))

    def _sample(n_per_cls: int, noise_scale: float) -> tuple[np.ndarray, list[str]]:
        vecs, lbls = [], []
        for ci, cat in enumerate(cats):
            v = centers[ci][None, :] + rng.normal(scale=noise_scale, size=(n_per_cls, dim)).astype(np.float32)
            vecs.append(_unit_rows(v))
            lbls.extend([cat] * n_per_cls)
        return np.concatenate(vecs, axis=0), lbls

    X_sup, y_sup = _sample(16, noise_scale=0.08)
    X_dev_a, y_dev_a = _sample(15, noise_scale=0.08)
    X_dev_b, y_dev_b = _sample(15, noise_scale=0.20)
    X_dev = np.concatenate([X_dev_a, X_dev_b], axis=0)
    y_dev = y_dev_a + y_dev_b
    g_dev = ["clean"] * len(y_dev_a) + ["noisy"] * len(y_dev_b)

    r_online_grp = FewShotPrototypeRouter(
        mrl_dim=dim,
        use_int8=True,
        covariance_mode="diag",
        croq_alpha=0.10,
        croq_score_mode="lac",
        enable_hygiene=False,
        online_conformal=OnlineConformalConfig(alpha=0.10, mode="conformal_pid", rho=0.98),
        group_conformal_mode="batch_gcp",
        min_group_cal_size=10,
    ).fit(X_sup, y_sup)
    r_online_grp.calibrate(X_dev, y_dev, dev_groups=g_dev)

    X_shift, y_shift = _sample(64, noise_scale=0.30)  # 512 shifted items
    perm = rng.permutation(len(y_shift))
    X_shift = X_shift[perm]
    y_shift = [y_shift[int(i)] for i in perm]
    g_shift = ["noisy"] * len(y_shift)

    covered = 0
    for start in range(0, len(y_shift), batch_size):
        xb = X_shift[start : start + batch_size]
        yb = y_shift[start : start + batch_size]
        gb = g_shift[start : start + batch_size]
        decs = r_online_grp.predict_croq(xb, groups=gb)
        covered += sum(1 for d, y in zip(decs, yb, strict=True) if y in d.conformal_set)
        fb = r_online_grp.observe_feedback(xb, yb, groups=gb)
        assert fb["n_updated"] == len(yb)

    cov = covered / float(len(y_shift))
    assert r_online_grp.online_controller_ is not None
    assert r_online_grp.online_controller_.pid_t0 >= max(40.0, 2.0 * float(batch_size))
    assert abs(cov - 0.90) <= 0.03, f"B={batch_size} FewShot batched shifted coverage={cov:.4f} far from 0.90"



