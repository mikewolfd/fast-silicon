"""Pure-CPU unit tests for two-level soft-label temperature calibration (fs-mh9c Part A)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fast_decision_models._common import softmax_vec
from fast_decision_models.calibration import (
    CalibrationProfile,
    apply_multiclass_temperature,
    apply_two_level_temperature,
    fit_calibrated_profile,
    fit_multiclass_temperature,
    fit_soft_multiclass_temperature,
    fit_two_level_temperature,
)
from fast_decision_models.kev_mlx import (
    KEV_SPECIAL_TOKENS,
    Kev08bMlxBackend,
    _normalize_type_temperatures,
    encode_kev_questions,
    resolve_kev_special_ids,
)


def _softmax_rows(logits: np.ndarray, t: float) -> np.ndarray:
    sc = logits / float(t)
    sc = sc - np.max(sc, axis=1, keepdims=True)
    ex = np.exp(sc)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _top1_ece_15(probs_rows: list[np.ndarray], gold_indices: list[int], n_bins: int = 15) -> float:
    confs = np.asarray([float(np.max(p)) for p in probs_rows], dtype=np.float64)
    hits = np.asarray(
        [1.0 if int(np.argmax(p)) == int(g) else 0.0 for p, g in zip(probs_rows, gold_indices, strict=True)],
        dtype=np.float64,
    )
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(confs)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (confs >= lo) & (confs <= hi) if b == n_bins - 1 else (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (float(cnt) / float(n)) * abs(float(np.mean(hits[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def test_fit_soft_multiclass_temperature_matches_hard_and_recovers_soft_teacher() -> None:
    rng = np.random.default_rng(42)
    n, k = 300, 5
    logits = rng.standard_normal((n, k)) * 2.5
    true_t = 2.75
    soft_probs = _softmax_rows(logits, true_t)
    hard_y = np.asarray([int(rng.choice(k, p=soft_probs[i])) for i in range(n)], dtype=np.int64)

    # 1) Parity with fit_multiclass_temperature on one-hot labels (< 1e-4 diff)
    t_hard_ref = fit_multiclass_temperature(logits, hard_y, from_probs=False, t_min=0.25, t_max=20.0)
    t_soft_1d = fit_soft_multiclass_temperature(logits, hard_y, from_probs=False, t_min=0.25, t_max=20.0)
    one_hot = np.eye(k, dtype=np.float64)[hard_y]
    t_soft_oh = fit_soft_multiclass_temperature(logits, one_hot, from_probs=False, t_min=0.25, t_max=20.0)
    assert abs(t_soft_1d - t_hard_ref) < 1e-4
    assert abs(t_soft_oh - t_hard_ref) < 1e-4

    # Parity under from_probs=True
    raw_probs = _softmax_rows(logits, 1.0)
    t_hard_p = fit_multiclass_temperature(raw_probs, hard_y, from_probs=True, t_min=0.25, t_max=20.0)
    t_soft_p = fit_soft_multiclass_temperature(raw_probs, hard_y, from_probs=True, t_min=0.25, t_max=20.0)
    assert abs(t_soft_p - t_hard_p) < 1e-4

    # 2) Exact recovery on synthetic soft teacher distribution P* = softmax(z / true_t)
    t_rec = fit_soft_multiclass_temperature(logits, soft_probs, from_probs=False, t_min=0.05, t_max=20.0)
    assert abs(t_rec - true_t) < 1e-3

    # 3) Blended soft + hard interpolates cleanly between pure hard and pure soft
    t_blend0 = fit_soft_multiclass_temperature(
        logits, soft_probs, hard_labels=hard_y, soft_weight=0.0, from_probs=False, t_min=0.25, t_max=20.0
    )
    t_blend1 = fit_soft_multiclass_temperature(
        logits, soft_probs, hard_labels=hard_y, soft_weight=1.0, from_probs=False, t_min=0.25, t_max=20.0
    )
    t_blend5 = fit_soft_multiclass_temperature(
        logits, soft_probs, hard_labels=hard_y, soft_weight=0.5, from_probs=False, t_min=0.25, t_max=20.0
    )
    assert abs(t_blend0 - t_soft_oh) < 1e-6
    assert abs(t_blend1 - t_rec) < 1e-6
    assert min(t_blend0, t_blend1) - 1e-4 <= t_blend5 <= max(t_blend0, t_blend1) + 1e-4

    # 4) Validation errors on malformed inputs
    with pytest.raises(ValueError, match="soft_weight"):
        fit_soft_multiclass_temperature(logits, soft_probs, soft_weight=1.5, from_probs=False)
    with pytest.raises(ValueError, match="NaN or Inf"):
        bad = logits.copy()
        bad[0, 0] = float("nan")
        fit_soft_multiclass_temperature(bad, soft_probs, from_probs=False)
    with pytest.raises(ValueError, match="out of bounds"):
        fit_soft_multiclass_temperature(logits, np.full(n, k, dtype=np.int64), from_probs=False)


def test_fit_two_level_temperature_cross_type_ece_and_zero_rank_flips() -> None:
    """Verify two-level calibration resolves opposite-direction miscalibration across noul/choice/score."""
    rng = np.random.default_rng(123)
    # Ragged variable-K cross-type dataset with opposite miscalibration directions:
    # - choice (K=6): under-confident (true T = 0.65)
    # - noul   (K=2): over-confident (true T = 3.20)
    # - score  (K=4): severely over-confident (true T = 6.00)
    specs = [("noul", 2, 3.20, 400), ("choice", 6, 0.65, 400), ("score", 4, 6.00, 400)]

    logits_all: list[np.ndarray] = []
    soft_all: list[np.ndarray] = []
    hard_all: list[int] = []
    qtypes_all: list[str] = []

    for qtype, k, true_t, count in specs:
        z_mat = rng.standard_normal((count, k)) * 2.2
        p_true = _softmax_rows(z_mat, true_t)
        for i in range(count):
            logits_all.append(z_mat[i])
            soft_all.append(p_true[i])
            hard_all.append(int(rng.choice(k, p=p_true[i])))
            qtypes_all.append(qtype)

    # Split 50/50 train/val per type cleanly
    tr_idx = [i for i in range(len(logits_all)) if i % 2 == 0]
    va_idx = [i for i in range(len(logits_all)) if i % 2 == 1]

    tr_z = [logits_all[i] for i in tr_idx]
    tr_soft = [soft_all[i] for i in tr_idx]
    tr_qt = [qtypes_all[i] for i in tr_idx]
    va_z = [logits_all[i] for i in va_idx]
    va_hard = [hard_all[i] for i in va_idx]
    va_qt = [qtypes_all[i] for i in va_idx]

    # 1-scalar baseline on train -> apply on val
    t_1scalar = fit_soft_multiclass_temperature(tr_z, tr_soft, from_probs=False, t_min=0.05, t_max=20.0)
    val_1scalar = [apply_multiclass_temperature(z, t_1scalar, from_probs=False) for z in va_z]

    # Two-level Eq. 7 on train -> apply on val
    t_head, t_mults, t_eff = fit_two_level_temperature(
        tr_z,
        tr_soft,
        tr_qt,
        from_probs=False,
        t_head_bounds=(0.05, 20.0),
        t_type_bounds=(0.5, 5.0),
        min_type_samples=10,
    )
    assert 0.05 <= t_head <= 20.0
    assert set(t_mults.keys()) == {"noul", "choice", "score"}
    for tau, mult in t_mults.items():
        assert 0.5 <= mult <= 5.0
        assert math.isclose(t_eff[tau], t_head * mult, rel_tol=1e-12, abs_tol=1e-12)
    # Check exact recovery of per-type scales
    assert abs(t_eff["noul"] - 3.20) < 0.05
    assert abs(t_eff["score"] - 6.00) < 0.10
    assert t_eff["choice"] < t_head < t_eff["noul"] < t_eff["score"]

    val_2level = apply_two_level_temperature(va_z, va_qt, t_head, t_mults, from_probs=False)
    assert isinstance(val_2level, list)
    assert len(val_2level) == len(va_z)

    # Exact 0 top-1 argmax rank flips across every validation row
    flips = sum(
        1 for z, p in zip(va_z, val_2level, strict=True) if int(np.argmax(z)) != int(np.argmax(p))
    )
    assert flips == 0

    # Macro cross-type ECE cut > 50% vs 1-scalar baseline
    ece_1s_by_type = []
    ece_2l_by_type = []
    for tau in ("noul", "choice", "score"):
        idxs = [i for i, qt in enumerate(va_qt) if qt == tau]
        ece_1s_by_type.append(_top1_ece_15([val_1scalar[i] for i in idxs], [va_hard[i] for i in idxs]))
        ece_2l_by_type.append(_top1_ece_15([val_2level[i] for i in idxs], [va_hard[i] for i in idxs]))
    macro_ece_1s = float(np.mean(ece_1s_by_type))
    macro_ece_2l = float(np.mean(ece_2l_by_type))
    assert macro_ece_2l < 0.5 * macro_ece_1s

    # Bounds enforcement + min_type_samples fallback to 1.0
    tiny_z = [np.array([10.0, 0.0]), np.array([10.0, 0.0]), np.array([0.0, 10.0])]
    tiny_y = [np.array([0.5, 0.5]), np.array([0.5, 0.5]), np.array([0.5, 0.5])]
    th_c, tm_c, te_c = fit_two_level_temperature(
        tiny_z,
        tiny_y,
        ["rare", "rare", "rare"],
        from_probs=False,
        t_head_bounds=(0.05, 20.0),
        t_type_bounds=(0.5, 5.0),
        min_type_samples=10,
    )
    assert math.isclose(th_c, 20.0, rel_tol=1e-4)
    assert tm_c["rare"] == 1.0
    assert math.isclose(te_c["rare"], th_c, rel_tol=1e-12)

    # Single-row str qtype & unknown qtype fallback to t_head
    p_single = apply_two_level_temperature(va_z[0], "unseen_type", t_head, t_mults, from_probs=False)
    p_ref = apply_multiclass_temperature(va_z[0], t_head, from_probs=False)
    assert np.allclose(p_single, p_ref, atol=1e-12)


def test_calibration_profile_type_temperatures_roundtrip_and_legacy_compat() -> None:
    # 1) Legacy profile with type_temperatures=None omits key and behaves identically
    legacy = CalibrationProfile(model_id="kev-0.8b", task_key="clinc", method="temperature", temperature=2.35)
    legacy_d = legacy.to_dict()
    assert "type_temperatures" not in legacy_d
    legacy_rt = CalibrationProfile.from_dict(legacy_d)
    assert legacy_rt == legacy
    assert legacy_rt.type_temperatures is None
    assert legacy_rt.resolve_type_temperature("noul") == 2.35
    assert legacy_rt.resolve_type_temperature(None) == 2.35

    # 2) Profile with type_temperatures round-trips cleanly and resolves per-type
    t_map = {"noul": 5.33, "choice": 2.56, "score": 5.14}
    prof = CalibrationProfile(
        model_id="kev-0.8b",
        task_key="multi_type",
        method="temperature",
        temperature=3.21,
        type_temperatures=t_map,
    )
    d = prof.to_dict()
    assert d["type_temperatures"] == t_map
    rt = CalibrationProfile.from_dict(d)
    assert rt.type_temperatures == t_map
    assert rt.resolve_type_temperature("noul") == pytest.approx(5.33)
    assert rt.resolve_type_temperature("choice") == pytest.approx(2.56)
    assert rt.resolve_type_temperature("score") == pytest.approx(5.14)
    assert rt.resolve_type_temperature("unknown") == pytest.approx(3.21)
    assert rt.resolve_type_temperature(None) == pytest.approx(3.21)

    z = np.array([3.0, 1.0, -0.5], dtype=np.float64)
    assert np.allclose(
        rt.apply(z, from_probs=False, qtype="choice"),
        apply_multiclass_temperature(z, 2.56, from_probs=False),
    )
    assert np.allclose(
        rt.apply(z, from_probs=False),
        apply_multiclass_temperature(z, 3.21, from_probs=False),
    )

    # 3) Validation guards reject invalid type temperatures
    with pytest.raises(ValueError, match="type temperature"):
        CalibrationProfile(
            model_id="kev-0.8b",
            task_key="bad",
            method="temperature",
            temperature=2.0,
            type_temperatures={"noul": -1.0},
        )
    with pytest.raises(ValueError, match="mapping for type_temperatures"):
        CalibrationProfile.from_dict(
            {"model_id": "kev", "task_key": "t", "method": "temperature", "type_temperatures": [1.0, 2.0]}
        )


def test_kev_backend_per_type_temperature_parity_and_zero_rank_flips_cpu() -> None:
    """Verify KevMlxBackend applies per-branch type temperatures cleanly with 0 rank flips and exact legacy parity."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    # 1) encode_kev_questions tags each row with its question type
    vocab = {"<unk>": 0, "state": 1, "check": 2, "no:": 3, "yes:": 4, "a": 5, "b": 6, "low": 7, "high": 8}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(list(KEV_SPECIAL_TOKENS))
    sp_ids = resolve_kev_special_ids(tok)

    qs = [
        {"type": "noul", "instructions": "check", "criteria": {"false": "a", "true": "b"}},
        {"type": "choice", "instructions": "check", "criteria": ["a", "b"]},
        {"type": "score", "instructions": "check", "criteria": ["low", "high"]},
    ]
    _, rows = encode_kev_questions(tok, "state", qs, special_ids=sp_ids)
    assert [r["type"] for r in rows] == ["noul", "choice", "score"]

    # 2) _normalize_type_temperatures validation
    assert _normalize_type_temperatures(None) is None
    assert _normalize_type_temperatures({}) is None
    assert _normalize_type_temperatures({"noul": 5.33, "choice": 2.56}) == {"noul": 5.33, "choice": 2.56}
    with pytest.raises(ValueError, match="positive finite"):
        _normalize_type_temperatures({"noul": 0.0})

    # 3) CPU stub Kev08bMlxBackend verifying both type_temperatures=None (legacy) and populated map
    rng = np.random.default_rng(7)
    d_in, d_head = 8, 4
    q_w = rng.standard_normal((d_head, d_in)).astype(np.float32)
    q_b = rng.standard_normal((d_head,)).astype(np.float32)
    k_w = rng.standard_normal((d_head, d_in)).astype(np.float32)
    k_b = rng.standard_normal((d_head,)).astype(np.float32)
    h_np = rng.standard_normal((3, 5, d_in)).astype(np.float32)

    class _FakeArray:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def astype(self, _dt: Any) -> np.ndarray:
            return self._arr.astype(np.float32)

    class _FakeMx:
        float32 = np.float32

        @staticmethod
        def eval(*_args: Any) -> None:
            return None

    def _make_stub(type_temps: dict[str, float] | None) -> Kev08bMlxBackend:
        stub = Kev08bMlxBackend.__new__(Kev08bMlxBackend)
        stub._mx = _FakeMx
        stub._np = np
        stub.native_temperature = 2.3511
        stub.type_temperatures = type_temps
        stub.q_w = q_w
        stub.q_b = q_b
        stub.k_w = k_w
        stub.k_b = k_b
        stub.q_w_mx = None  # exercise CPU fallback path cleanly without GPU
        stub.ptr_scale = 1.0 / math.sqrt(float(d_head))
        return stub

    stub_legacy = _make_stub(None)
    t_map = {"noul": 5.33, "choice": 2.06, "score": 11.83}
    stub_typed = _make_stub(t_map)

    decide_idxs = [4, 4, 4]
    opts_list = [[1, 2], [0, 1, 2, 3], [0, 2, 3]]
    b_types = ["noul", "choice", "score"]

    # Legacy parity: type_temperatures=None produces byte-identical output with or without branch_types
    res_legacy_plain = stub_legacy._score_pointer_fp32(_FakeArray(h_np), decide_idxs, opts_list)
    res_legacy_typed_arg = stub_legacy._score_pointer_fp32(
        _FakeArray(h_np), decide_idxs, opts_list, branch_types=b_types
    )
    assert res_legacy_plain == res_legacy_typed_arg

    # Typed temperatures applied accurately per branch with exact 0 top-1 rank flips
    res_typed = stub_typed._score_pointer_fp32(
        _FakeArray(h_np), decide_idxs, opts_list, branch_types=b_types
    )
    for (p_leg, z_leg), (p_typ, z_typ), bt in zip(res_legacy_plain, res_typed, b_types, strict=True):
        assert z_leg == z_typ  # raw logits untouched
        assert np.allclose(p_typ, softmax_vec(z_typ, t_map[bt]), atol=1e-12)
        assert int(np.argmax(p_typ)) == int(np.argmax(z_typ))  # 0 rank flips
        assert int(np.argmax(p_typ)) == int(np.argmax(p_leg))

    # Explicit per-call temperature override takes precedence over type_temperatures
    res_override = stub_typed._score_pointer_fp32(
        _FakeArray(h_np), decide_idxs, opts_list, temperature=1.25, branch_types=b_types
    )
    for p_ov, z_ov in res_override:
        assert np.allclose(p_ov, softmax_vec(z_ov, 1.25), atol=1e-12)

    # Unknown branch type falls back cleanly to native_temperature
    assert stub_typed.resolve_branch_temperature("custom_unknown") == pytest.approx(2.3511)
    assert stub_typed.resolve_branch_temperature(None) == pytest.approx(2.3511)


def test_fit_calibrated_profile_two_level_wiring_and_legacy_compat() -> None:
    """Verify fit_calibrated_profile populates CalibrationProfile.type_temperatures while preserving legacy callers."""
    rng = np.random.default_rng(2026)

    # 1. Legacy rectangular hard-label call stays identical (type_temperatures=None)
    z_rect = rng.standard_normal((120, 4)) * 2.0
    p_rect = _softmax_rows(z_rect, 1.0)
    y_rect = np.asarray([int(rng.choice(4, p=_softmax_rows(z_rect[i : i + 1], 2.4)[0])) for i in range(120)])
    prof_legacy = fit_calibrated_profile(
        "kev-0.8b",
        "legacy_task",
        method="temperature",
        values=p_rect,
        labels=y_rect,
        from_probs=True,
    )
    assert prof_legacy.type_temperatures is None
    assert math.isclose(
        prof_legacy.temperature,
        fit_multiclass_temperature(p_rect, y_rect, from_probs=True),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    # 2. Two-level ragged logit_vectors + soft_targets + hard_labels + qtypes populates type_temperatures
    specs = [("noul", 2, 3.4, 80), ("choice", 5, 0.70, 80), ("score", 4, 5.5, 80)]
    logits_all: list[np.ndarray] = []
    soft_all: list[np.ndarray] = []
    hard_all: list[int] = []
    qtypes_all: list[str] = []
    for qt, k, true_t, cnt in specs:
        zm = rng.standard_normal((cnt, k)) * 2.1
        ps = _softmax_rows(zm, true_t)
        for i in range(cnt):
            logits_all.append(zm[i])
            soft_all.append(ps[i])
            hard_all.append(int(rng.choice(k, p=ps[i])))
            qtypes_all.append(qt)

    prof_2l = fit_calibrated_profile(
        "kev-0.8b",
        "multi_type",
        method="temperature",
        logit_vectors=logits_all,
        soft_targets=soft_all,
        hard_labels=hard_all,
        qtypes=qtypes_all,
        soft_weight=0.5,
    )
    t_head_ref, _t_mults_ref, t_eff_ref = fit_two_level_temperature(
        logits_all,
        soft_all,
        qtypes_all,
        from_probs=False,
        hard_labels=hard_all,
        soft_weight=0.5,
    )
    assert math.isclose(prof_2l.temperature, t_head_ref, rel_tol=1e-12, abs_tol=1e-12)
    assert prof_2l.type_temperatures is not None
    assert set(prof_2l.type_temperatures.keys()) == {"noul", "choice", "score"}
    for qt, val in t_eff_ref.items():
        assert math.isclose(prof_2l.type_temperatures[qt], val, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(prof_2l.resolve_type_temperature(qt), val, rel_tol=1e-12, abs_tol=1e-12)
    assert prof_2l.type_temperatures["choice"] < prof_2l.temperature < prof_2l.type_temperatures["noul"]

    # Pure soft targets (no hard_labels) recover exact true temperatures
    prof_soft = fit_calibrated_profile(
        "kev-0.8b",
        "multi_type_soft",
        method="temperature",
        logit_vectors=logits_all,
        soft_targets=soft_all,
        qtypes=qtypes_all,
        soft_weight=1.0,
    )
    assert prof_soft.type_temperatures is not None
    assert abs(prof_soft.type_temperatures["noul"] - 3.4) < 0.05
    assert abs(prof_soft.type_temperatures["score"] - 5.5) < 0.15

    # Validation: passing both values and logit_vectors, or qtypes with platt, raises ValueError
    with pytest.raises(ValueError, match="not both"):
        fit_calibrated_profile(
            "kev", "t", method="temperature", values=p_rect, logit_vectors=z_rect, labels=y_rect
        )
    with pytest.raises(ValueError, match="method='temperature'"):
        fit_calibrated_profile(
            "kev", "t", method="platt", values=np.array([0.2, 0.8]), labels=np.array([0, 1]), qtypes=["noul", "noul"]
        )


def test_cli_refit_backend_kev_roundtrip_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `decision-models refit --backend kev` fits two-level CalibrationProfile JSON end-to-end on CPU."""
    from fast_decision_models import cli as dm_cli

    rng = np.random.default_rng(77)
    specs = [("noul", 2, 3.1, 40), ("choice", 5, 0.75, 40), ("score", 4, 5.2, 40)]
    fit_path = tmp_path / "kev_cal.jsonl"
    out_path = tmp_path / "kev_profile.json"

    lines: list[str] = []
    for qt, k, true_t, cnt in specs:
        zm = rng.standard_normal((cnt, k)) * 2.2
        ps = _softmax_rows(zm, true_t)
        for i in range(cnt):
            rec: dict[str, Any] = {
                "qtype": qt,
                # Mix `logits` and `scores` keys to verify both are accepted
                ("logits" if i % 2 == 0 else "scores"): [round(float(v), 6) for v in zm[i]],
                "soft_target": [round(float(v), 6) for v in ps[i]],
                "label": int(np.argmax(ps[i])),
            }
            lines.append(json.dumps(rec))
    fit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rc = dm_cli.main(
        [
            "refit",
            "--backend",
            "kev",
            "--fit-file",
            str(fit_path),
            "--output",
            str(out_path),
            "--model-id",
            "kev-0.8b",
            "--task-key",
            "typed_eval",
            "--soft-weight",
            "1.0",
            "--min-type-samples",
            "10",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Saved kev two-level temperature profile" in stdout
    assert out_path.is_file()

    loaded = CalibrationProfile.from_dict(json.loads(out_path.read_text(encoding="utf-8")))
    assert loaded.model_id == "kev-0.8b"
    assert loaded.task_key == "typed_eval"
    assert loaded.method == "temperature"
    assert loaded.type_temperatures is not None
    assert set(loaded.type_temperatures.keys()) == {"noul", "choice", "score"}
    assert abs(loaded.type_temperatures["noul"] - 3.1) < 0.08
    assert abs(loaded.type_temperatures["score"] - 5.2) < 0.15
    assert loaded.type_temperatures["choice"] < loaded.temperature < loaded.type_temperatures["noul"]
    assert loaded.fit_record is not None
    assert loaded.fit_record["n"] == 120
    assert loaded.fit_record["qtype_counts"] == {"choice": 40, "noul": 40, "score": 40}

    # Applying loaded profile per-qtype preserves top-1 argmax (0 rank flips)
    probe_z = np.array([2.4, 0.7, -0.3, -1.2], dtype=np.float64)
    p_score = loaded.apply(probe_z, from_probs=False, qtype="score")
    assert int(np.argmax(p_score)) == int(np.argmax(probe_z))
    assert np.allclose(
        p_score,
        apply_multiclass_temperature(probe_z, loaded.type_temperatures["score"], from_probs=False),
    )

    # Hard-label-only JSONL rows also work cleanly
    hard_fit = tmp_path / "kev_hard.jsonl"
    hard_out = tmp_path / "kev_hard_profile.json"
    hard_lines = []
    for qt, k, true_t, cnt in [("noul", 2, 2.5, 25), ("choice", 3, 1.1, 25)]:
        zm = rng.standard_normal((cnt, k)) * 1.8
        ps = _softmax_rows(zm, true_t)
        for i in range(cnt):
            hard_lines.append(
                json.dumps(
                    {
                        "qtype": qt,
                        "logits": [round(float(v), 6) for v in zm[i]],
                        "label": int(rng.choice(k, p=ps[i])),
                    }
                )
            )
    hard_fit.write_text("\n".join(hard_lines) + "\n", encoding="utf-8")
    assert dm_cli.main(["refit", "--backend", "kev", "--fit-file", str(hard_fit), "--output", str(hard_out)]) == 0
    hard_prof = CalibrationProfile.from_dict(json.loads(hard_out.read_text(encoding="utf-8")))
    assert hard_prof.type_temperatures is not None
    assert set(hard_prof.type_temperatures.keys()) == {"noul", "choice"}

    # Refusing to overwrite existing output file exits cleanly with code 2
    with pytest.raises(SystemExit) as dup:
        dm_cli.main(["refit", "--backend", "kev", "--fit-file", str(hard_fit), "--output", str(hard_out)])
    assert dup.value.code == 2


def test_fit_calibrated_profile_and_refit_kev_edge_cases_cpu(tmp_path: Path) -> None:
    """Cover ragged oos_labels error, --from-probs/probs, mixed logits+probs rejection, mixed targets, null fallbacks, and bad rows."""
    from fast_decision_models import cli as dm_cli

    rng = np.random.default_rng(314)

    # 1. Ragged variable-K inputs with oos_labels + oos_index MUST raise explicit ValueError (both two-level and scalar)
    ragged_z = [np.array([2.0, -1.0]), np.array([1.0, 0.5, -0.5])]
    ragged_y = [0, 1]
    ragged_qt = ["noul", "choice"]
    with pytest.raises(ValueError, match="uniform class width K"):
        fit_calibrated_profile(
            "kev",
            "t",
            method="temperature",
            logit_vectors=ragged_z,
            hard_labels=ragged_y,
            qtypes=ragged_qt,
            oos_labels=[0, 1],
            oos_index=1,
        )
    with pytest.raises(ValueError, match="uniform class width K"):
        fit_calibrated_profile(
            "kev",
            "t",
            method="temperature",
            logit_vectors=ragged_z,
            hard_labels=ragged_y,
            oos_labels=[0, 1],
            oos_index=1,
        )

    # 2. `--from-probs` with `scores` AND `"probs"` key, plus `"qtype": null` + `"type"` and `"label": null` + `"gold_idx"` fallbacks
    #    AND mixed soft-only / hard-only / blended rows in one JSONL!
    probs_fit = tmp_path / "kev_probs_mixed.jsonl"
    probs_out = tmp_path / "kev_probs_profile.json"
    rows_p: list[str] = []
    for qt, k, true_t, cnt in [("noul", 2, 2.8, 18), ("choice", 4, 0.85, 18)]:
        zm = rng.standard_normal((cnt, k)) * 2.0
        raw_p = _softmax_rows(zm, 1.0)
        soft_p = _softmax_rows(zm, true_t)
        for i in range(cnt):
            rec: dict[str, Any] = {}
            if i % 3 == 0:
                rec["qtype"] = None
                rec["type"] = qt
                rec["probs"] = [round(float(v), 6) for v in raw_p[i]]
                rec["soft_target"] = [round(float(v), 6) for v in soft_p[i]]  # soft-only row
            elif i % 3 == 1:
                rec["qtype"] = qt
                rec["scores"] = [round(float(v), 6) for v in raw_p[i]]
                rec["label"] = None
                rec["gold_idx"] = int(rng.choice(k, p=soft_p[i]))  # hard-only via gold_idx fallback
            else:
                rec["qtype"] = qt
                rec["scores"] = [round(float(v), 6) for v in raw_p[i]]
                rec["soft_target"] = [round(float(v), 6) for v in soft_p[i]]
                rec["label"] = int(rng.choice(k, p=soft_p[i]))  # blended row
            rows_p.append(json.dumps(rec))
    probs_fit.write_text("\n".join(rows_p) + "\n", encoding="utf-8")

    rc = dm_cli.main(
        [
            "refit",
            "--backend",
            "kev",
            "--from-probs",
            "--fit-file",
            str(probs_fit),
            "--output",
            str(probs_out),
            "--min-type-samples",
            "10",
        ]
    )
    assert rc == 0
    prof_p = CalibrationProfile.from_dict(json.loads(probs_out.read_text(encoding="utf-8")))
    assert prof_p.type_temperatures is not None
    assert set(prof_p.type_temperatures.keys()) == {"noul", "choice"}
    assert prof_p.type_temperatures["choice"] < prof_p.type_temperatures["noul"]

    # 3. Mixed logits + probs across rows MUST be rejected cleanly (exit code 2)
    mixed_lp = tmp_path / "kev_mixed_lp.jsonl"
    mixed_lp.write_text(
        "\n".join(
            [
                json.dumps({"qtype": "noul", "logits": [2.0, -1.0], "label": 0}),
                json.dumps({"qtype": "noul", "probs": [0.8, 0.2], "label": 0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as mix_err:
        dm_cli.main(["refit", "--backend", "kev", "--fit-file", str(mixed_lp), "--output", str(tmp_path / "m.json")])
    assert mix_err.value.code == 2

    # 4. Invalid rows rejected cleanly (exit code 2): missing qtype, bool label, out-of-bounds label, missing target, 1-element scores
    bad_payloads = [
        {"qtype": None, "logits": [1.0, 2.0], "label": 1},
        {"qtype": "noul", "logits": [1.0, 2.0], "label": True},
        {"qtype": "noul", "logits": [1.0, 2.0], "label": 2},
        {"qtype": "noul", "logits": [1.0, 2.0]},
        {"qtype": "noul", "logits": [1.0], "label": 0},
        {"qtype": "noul", "logits": [1.0, 2.0], "soft_target": [0.5, 0.3, 0.2]},
    ]
    for idx, bad_row in enumerate(bad_payloads):
        bad_f = tmp_path / f"bad_{idx}.jsonl"
        bad_f.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
        with pytest.raises(SystemExit) as exc_info:
            dm_cli.main(
                ["refit", "--backend", "kev", "--fit-file", str(bad_f), "--output", str(tmp_path / f"bad_out_{idx}.json")]
            )
        assert exc_info.value.code == 2
