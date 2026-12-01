"""Pure-CPU unit tests for `fast_decision_models.fewshot_router`."""

from __future__ import annotations

import copy
import time

import numpy as np
import pytest

from fast_decision_models.fewshot_router import (
    FewShotPrototypeRouter,
    HygieneResult,
    RoutingDecision,
    check_text_hygiene,
    route_with_croq,
)
from fast_decision_models.label_router import fit_min_similarity
from fast_shared.croq import ConformalGrammarRouter


def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def test_tier0_hygiene_prefilter_catches_ocr_bugs_and_protects_embedder_cpu() -> None:
    # 1. Empty / None / tiny stubs
    for bad in (None, "", "   \n\t  ", "See attached.", "N/A 123"):
        res = check_text_hygiene(bad)
        assert isinstance(res, HygieneResult)
        assert not res.is_usable
        assert res.status == "unusable_ocr"

    # Short utterance mode (min_alpha_chars=1) accepts valid short queries while still rejecting blanks.
    assert check_text_hygiene("yes", min_alpha_chars=1).is_usable
    assert check_text_hygiene("what is my account balance", min_alpha_chars=1).is_usable
    assert not check_text_hygiene("   ", min_alpha_chars=1).is_usable

    # 2. Replacement character spikes
    repl_doc = "Quarterly financial summary " + ("\ufffd" * 8) + " end of section text here."
    res_repl = check_text_hygiene(repl_doc)
    assert res_repl.status == "unusable_ocr"
    assert "replacement_char_spike" in res_repl.reasons

    # Single stray replacement char in a long clean document stays usable.
    long_clean = ("Prepared written statement covering infrastructure investment and safety standards. " * 10) + "\ufffd"
    assert check_text_hygiene(long_clean).is_usable

    # 3. Control / non-printable / Private-Use Area font corruption
    ctrl_doc = "Valid title header " + ("\x00\x02\x07\ue001\ue002" * 4) + " trailing prose."
    res_ctrl = check_text_hygiene(ctrl_doc)
    assert res_ctrl.status == "unusable_ocr"
    assert "control_or_nonprintable" in res_ctrl.reasons

    # 4. Mojibake UTF-8-as-Latin1 spikes
    moj_doc = "Ã©Ã¨Ã Ã¢â‚¬â€œÃ±Ã¼ " * 4 + "damaged encoding header sample text."
    res_moj = check_text_hygiene(moj_doc)
    assert res_moj.status == "unusable_ocr"
    assert "mojibake_spike" in res_moj.reasons

    # Valid accented UTF-8 characters should remain usable.
    accented = "Written testimony by Dr. José García regarding regional water infrastructure and resilience."
    assert check_text_hygiene(accented).is_usable

    # 5. Extreme punctuation / symbol soup vs structured roll-call form lines
    soup_doc = "Header words here: " + ("!@#$%^&*+=~|/<>?" * 12) + " end."
    res_soup = check_text_hygiene(soup_doc)
    assert res_soup.status == "unusable_ocr"
    assert "excessive_punctuation" in res_soup.reasons

    form_doc = "ROLL CALL VOTE SHEET\nBoard Meeting Summary\nDate: March 10, 2024\nYEAS" + ("_" * 400) + "\nNAYS" + ("-" * 400)
    assert check_text_hygiene(form_doc).is_usable

    # 6. Garbled vertical single-character OCR
    garbled = "H\np a\na\nD a\nP\ny a d\nD a\nP\ncy\nd\nA\na\nD a\nD\nu\na\nDD\na\nc\nx\nc\nPa\n" * 3
    res_garb = check_text_hygiene(garbled)
    assert res_garb.status == "unusable_ocr"
    assert "garbled_ocr" in res_garb.reasons

    # 7. End-to-end pre-embedding enforcement: encode_fn is NEVER called on unusable_ocr inputs!
    encoded_calls: list[list[str]] = []

    def fake_encode(texts):
        encoded_calls.append(list(texts))
        out = []
        for t in texts:
            if "alpha" in t.lower():
                out.append([1.0, 0.0, 0.0, 0.0] * 16)
            else:
                out.append([0.0, 1.0, 0.0, 0.0] * 16)
        return np.asarray(out, dtype=np.float32)

    sup_texts = [
        "Alpha document describing clean domain policy and detailed technical findings.",
        "Alpha technical specification report with full regulatory citations and metrics.",
        "Beta document analyzing budget projections and operational cost structures.",
        "Beta quarterly financial breakdown covering expenditures and staffing totals.",
        "\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd broken parser stub alpha",
    ]
    sup_labels = ["alpha", "alpha", "beta", "beta", "alpha"]
    router = FewShotPrototypeRouter(mrl_dim=64, encode_fn=fake_encode, min_alpha_chars=24)
    router.fit(support_labels=sup_labels, support_texts=sup_texts)
    assert len(encoded_calls) == 1
    assert len(encoded_calls[0]) == 4
    assert router.fit_stats_["n_support_hygiene_dropped"] == 1

    encoded_calls.clear()
    query_texts = [
        "Alpha summary covering technical compliance and structured policy review.",
        "",
        garbled,
        "Beta financial audit report summarizing quarterly operating outlays.",
    ]
    decs = router.predict_croq(texts=query_texts)
    assert len(decs) == 4
    assert len(encoded_calls) == 1
    assert len(encoded_calls[0]) == 2  # Only the 2 usable texts were embedded!
    assert decs[0].status == "ok" and decs[0].top1_label == "alpha"
    assert decs[1].status == "unusable_ocr" and decs[1].mode == "oos_review" and decs[1].predicted_label is None
    assert decs[2].status == "unusable_ocr" and decs[2].mode == "oos_review" and decs[2].predicted_label is None
    assert decs[3].status == "ok" and decs[3].top1_label == "beta"


def test_512d_mrl_int8_quantization_fidelity_and_latency_cpu() -> None:
    rng = np.random.default_rng(17)
    n_classes = 150
    raw_dim = 768
    k_shot = 10

    centers = _unit_rows(rng.normal(size=(n_classes, raw_dim)).astype(np.float32))
    sup_vecs = []
    sup_lbls = []
    for c in range(n_classes):
        noise = rng.normal(scale=0.06, size=(k_shot, raw_dim)).astype(np.float32)
        sup_vecs.append(_unit_rows(centers[c][None, :] + noise))
        sup_lbls.extend([f"intent_{c:03d}"] * k_shot)
    X_sup = np.concatenate(sup_vecs, axis=0)

    r_int8 = FewShotPrototypeRouter(mrl_dim=512, use_int8=True, covariance_mode="diag").fit(X_sup, sup_lbls)
    r_f32 = FewShotPrototypeRouter(mrl_dim=512, use_int8=False, covariance_mode="diag").fit(X_sup, sup_lbls)

    assert r_int8.dim_ == 512
    assert r_int8.raw_dim_ == 768
    assert r_int8.centroids_i8_ is not None and r_int8.centroids_i8_.dtype == np.int8
    assert r_int8.centroids_i8_.shape == (n_classes, 512)
    assert r_int8.centroid_scales_f16_ is not None and r_int8.centroid_scales_f16_.dtype == np.float16

    fid = r_int8.quantization_fidelity()
    assert fid["min_cosine"] > 0.999
    assert fid["mean_cosine"] > 0.9995

    q_vecs = _unit_rows(centers[:20] + rng.normal(scale=0.08, size=(20, raw_dim)).astype(np.float32))
    #Repeat to 1000 queries to measure vectorized scoring speed.
    q_1000 = np.tile(q_vecs, (50, 1))
    s_i8 = r_int8.score_embeddings(q_vecs)["cos_sims"]
    s_f32 = r_f32.score_embeddings(q_vecs)["cos_sims"]
    assert float(np.max(np.abs(s_i8 - s_f32))) < 0.005

    t0 = time.perf_counter()
    _ = r_int8.score_embeddings(q_1000)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_doc = elapsed_ms / 1000.0
    assert ms_per_doc < 0.5, f"Expected < 0.5 ms/doc CPU overhead, got {ms_per_doc:.4f} ms/doc"


@pytest.mark.parametrize("score_mode", ["lac", "aps_det"])
def test_croq_union_schema_modes_and_enum_locking_cpu(score_mode: str) -> None:
    labels = [f"cat_{i}" for i in range(6)]
    base_schema = {
        "type": "object",
        "properties": {
            "category": {"type": "string", "enum": list(labels)},
            "notes": {"type": "string"},
        },
        "required": ["category", "notes"],
    }
    schema_snapshot = copy.deepcopy(base_schema)

    # Calibrate CROQ with realistic top-1/top-2 uncertainty so q_hat sits in the union band:
    # - For lac (alpha=0.15, n=12 -> max=0.74): p >= 0.26 enters C(x).
    # - For aps_det (max cprev=0.68): cumulative mass <= 0.68 enters C(x).
    cal_probs = np.array(
        [
            [0.92, 0.03, 0.02, 0.01, 0.01, 0.01],
            [0.02, 0.90, 0.03, 0.02, 0.02, 0.01],
            [0.01, 0.02, 0.88, 0.04, 0.03, 0.02],
            [0.02, 0.02, 0.02, 0.86, 0.04, 0.04],
            [0.02, 0.02, 0.02, 0.04, 0.85, 0.05],
            [0.02, 0.02, 0.02, 0.02, 0.07, 0.85],
            [0.72, 0.20, 0.03, 0.02, 0.02, 0.01],
            [0.03, 0.68, 0.22, 0.03, 0.02, 0.02],
            [0.02, 0.02, 0.65, 0.24, 0.04, 0.03],
            [0.02, 0.02, 0.02, 0.64, 0.25, 0.05],
            [0.52, 0.38, 0.04, 0.02, 0.02, 0.02],
            [0.36, 0.32, 0.26, 0.02, 0.02, 0.02],
        ],
        dtype=np.float64,
    )
    cal_y = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 1, 2]

    croq = ConformalGrammarRouter(
        labels,
        field_name="category",
        alpha=0.15,
        score_mode=score_mode,  # type: ignore[arg-type]
        max_lock_k=4,
        allow_empty=True,
    ).fit(cal_probs, cal_y)

    # Test cases covering singleton, union (2..4), wide (>4) / empty (lac), and OOS gate.
    test_probs = np.array(
        [
            [0.95, 0.01, 0.01, 0.01, 0.01, 0.01],  # |C|=1 -> locked_singleton
            [0.44, 0.42, 0.10, 0.02, 0.01, 0.01],  # |C|=2 -> union_schema
            [0.17, 0.17, 0.17, 0.17, 0.16, 0.16],  # flat 6-way -> |C|=0 (lac) or |C|=5 (aps_det) -> oos_review
            [0.93, 0.02, 0.02, 0.01, 0.01, 0.01],  # sharp probs, but explicit OOS gate=True -> oos_review
        ],
        dtype=np.float64,
    )
    decs = route_with_croq(
        test_probs,
        croq,
        is_oos=[False, False, False, True],
        base_schema=base_schema,
        field_name="category",
        max_union_k=4,
        oos_label="oos",
    )

    assert len(decs) == 4
    assert base_schema == schema_snapshot  # Must never mutate input schema.

    # 1. Singleton lock
    assert decs[0].mode == "locked_singleton"
    assert decs[0].set_size == 1
    assert decs[0].predicted_label == "cat_0"
    assert decs[0].locked_schema is not None
    assert decs[0].locked_schema["properties"]["category"]["enum"] == ["cat_0"]

    # 2. Union schema (2..4)
    assert decs[1].mode == "union_schema"
    assert 2 <= decs[1].set_size <= 4
    assert set(decs[1].conformal_set) >= {"cat_0", "cat_1"}
    assert decs[1].locked_schema is not None
    assert decs[1].locked_schema["properties"]["category"]["enum"] == sorted(decs[1].conformal_set)

    # 3. Empty (lac) or too wide (aps_det) -> oos_review
    assert decs[2].mode == "oos_review"
    assert decs[2].status == "oos"
    assert decs[2].predicted_label == "oos"
    assert decs[2].locked_schema is None
    if score_mode == "lac":
        assert decs[2].set_size == 0
        assert decs[2].oos_reason == "empty_conformal_set"
    else:
        assert decs[2].set_size > 4
        assert decs[2].oos_reason == "conformal_set_too_wide"

    # 4. OOS gate overrides even a sharp top-1 softmax probability
    assert decs[3].mode == "oos_review"
    assert decs[3].status == "oos"
    assert decs[3].predicted_label == "oos"
    assert decs[3].locked_schema is None
    assert decs[3].oos_reason == "oos_gate"

    # Also test explicit |C| > 4 under LAC by using a wider calibrated q_hat.
    if score_mode == "lac":
        wide_croq = ConformalGrammarRouter(
            labels,
            field_name="category",
            alpha=0.10,
            score_mode="lac",
            max_lock_k=4,
            q_hat=0.86,  # includes any class with p >= 0.14
        )
        wide_dec = route_with_croq([0.22, 0.20, 0.20, 0.19, 0.18, 0.01], wide_croq, base_schema=base_schema)[0]
        assert wide_dec.set_size == 5
        assert wide_dec.mode == "oos_review"
        assert wide_dec.oos_reason == "conformal_set_too_wide"
        assert wide_dec.locked_schema is None


def test_shifted_oos_multisignal_beats_single_cosine_floor_cpu() -> None:
    """Verify multi-signal OOS (cosine + margin + energy + Mahalanobis) beats single cosine floor under OOS shift."""
    rng = np.random.default_rng(202612)
    n_classes = 8
    dim = 64

    # In-scope prototypes sit in dims 0..15 with tight off-manifold variance in dims 16..63.
    proto_raw = np.zeros((n_classes, dim), dtype=np.float32)
    for c in range(n_classes):
        proto_raw[c, 2 * c] = 1.0
        proto_raw[c, 2 * c + 1] = 0.25
    protos = _unit_rows(proto_raw)

    def sample_in_scope(n_per_cls: int):
        vecs, lbls = [], []
        for c in range(n_classes):
            # Broad in-manifold spread (lower cosine tail ~0.70-0.80) with tight off-manifold variance.
            in_sub = rng.normal(scale=0.19, size=(n_per_cls, 16)).astype(np.float32)
            off_sub = rng.normal(scale=0.015, size=(n_per_cls, dim - 16)).astype(np.float32)
            noise = np.concatenate([in_sub, off_sub], axis=1)
            vecs.append(_unit_rows(protos[c][None, :] + noise))
            lbls.extend([f"cls_{c}"] * n_per_cls)
        return np.concatenate(vecs, axis=0), lbls

    def sample_hard_oos(n_oos: int):
        # High-cosine OOS overlapping the in-scope cosine distribution (~0.74-0.84):
        # (a) ambiguous midpoint queries between 2 classes plus minor off-manifold energy (low margin)
        # (b) off-manifold queries with strong alignment to 1 prototype + off-manifold spike (high Mahal)
        vecs = []
        for i in range(n_oos):
            if i % 2 == 0:
                a, b = rng.choice(n_classes, size=2, replace=False)
                v = 0.70 * protos[a] + 0.68 * protos[b]
                v[:16] += rng.normal(scale=0.04, size=16).astype(np.float32)
                v[16:] += rng.normal(scale=0.03, size=dim - 16).astype(np.float32)
            else:
                a = int(rng.integers(0, n_classes))
                off_dir = np.zeros(dim, dtype=np.float32)
                off_dir[16 + (i % (dim - 16))] = 0.55
                v = 0.83 * protos[a] + off_dir
                v[16:] += rng.normal(scale=0.02, size=dim - 16).astype(np.float32)
            vecs.append(v)
        return _unit_rows(np.stack(vecs, axis=0)), ["oos"] * n_oos

    X_sup, y_sup = sample_in_scope(30)

    # Shifted dev split: only ~3.0% OOS (10 OOS vs 320 in-scope), like CLINC validation!
    X_dev_in, y_dev_in = sample_in_scope(40)
    X_dev_oos, y_dev_oos = sample_hard_oos(10)
    X_dev = np.concatenate([X_dev_in, X_dev_oos], axis=0)
    y_dev = y_dev_in + y_dev_oos

    # Shifted test split: ~20% OOS (100 OOS vs 400 in-scope), 6.6x OOS prevalence shift!
    X_test_in, y_test_in = sample_in_scope(50)
    X_test_oos, y_test_oos = sample_hard_oos(100)
    X_test = np.concatenate([X_test_in, X_test_oos], axis=0)
    y_test = y_test_in + y_test_oos

    # Baseline: single cosine floor fitted via accuracy optimization on shifted dev (like D1).
    router_base = FewShotPrototypeRouter(
        mrl_dim=64, use_int8=True, covariance_mode="none", enable_hygiene=False
    ).fit(X_sup, y_sup)
    dev_cos = router_base.score_embeddings(X_dev)["cos_sims"]
    dev_max = dev_cos.max(axis=1)
    dev_raw = [router_base.labels_[int(j)] for j in dev_cos.argmax(axis=1)]
    single_floor, _ = fit_min_similarity(dev_max, dev_raw, y_dev, none_label="oos")

    test_cos = router_base.score_embeddings(X_test)["cos_sims"]
    base_pred = [
        "oos" if float(test_cos[i].max()) < single_floor else router_base.labels_[int(test_cos[i].argmax())]
        for i in range(len(y_test))
    ]
    base_far = sum(1 for p, g in zip(base_pred, y_test) if g == "oos" and p != "oos") / 100.0
    base_e2e = sum(1 for p, g in zip(base_pred, y_test) if p == g) / len(y_test)

    # MS-2 Router: 512d/MRL INT8 + full Mahalanobis + margin + energy + target_far OOS gate + CROQ.
    router = FewShotPrototypeRouter(
        mrl_dim=64,
        use_int8=True,
        covariance_mode="full",
        cov_shrinkage=0.10,
        croq_alpha=0.05,
        croq_score_mode="lac",
        max_union_k=4,
        oos_policy="target_far",
        target_oos_far=0.05,
        max_inscope_false_reject=0.12,
        enable_hygiene=False,
    ).fit(X_sup, y_sup, dev_embeddings=X_dev, dev_labels=y_dev)

    decs = router.predict_croq(X_test)
    ms2_far = sum(1 for d, g in zip(decs, y_test) if g == "oos" and d.mode != "oos_review") / 100.0
    ms2_e2e = sum(1 for d, g in zip(decs, y_test) if d.predicted_label == g) / len(y_test)
    covered = [(d, g) for d, g in zip(decs, y_test) if d.mode in ("locked_singleton", "union_schema")]
    covered_set_acc = sum(1 for d, g in covered if g in d.conformal_set) / max(1, len(covered))
    covered_top1_acc = sum(1 for d, g in covered if d.predicted_label == g) / max(1, len(covered))

    assert router.resolved_cov_mode_ == "full"
    assert base_far > 0.20, f"Expected synthetic baseline to suffer high shifted-OOS FAR, got {base_far:.3f}"
    assert ms2_far <= 0.10, f"Expected MS-2 OOS FAR <= 10%, got {ms2_far:.3f}"
    assert ms2_far < base_far - 0.15
    assert covered_set_acc >= 0.90
    assert covered_top1_acc >= 0.90
    assert ms2_e2e > base_e2e


def test_missing_and_duplicate_option_grant_controls_cpu() -> None:
    """Verify missing-option and duplicate-option controls route safely to oos_review without hallucinating."""
    rng = np.random.default_rng(77)
    dim = 64
    grant_cats = ["Agriculture", "Arts", "Education", "Energy", "Health", "Housing"]
    centers = _unit_rows(rng.normal(size=(len(grant_cats), dim)).astype(np.float32))

    sup_vecs, sup_lbls = [], []
    dev_vecs, dev_lbls = [], []
    for ci, cat in enumerate(grant_cats):
        sup_vecs.append(_unit_rows(centers[ci][None, :] + rng.normal(scale=0.05, size=(12, dim)).astype(np.float32)))
        sup_lbls.extend([cat] * 12)
        dev_vecs.append(_unit_rows(centers[ci][None, :] + rng.normal(scale=0.06, size=(10, dim)).astype(np.float32)))
        dev_lbls.extend([cat] * 10)
    # Include known-outside grant notices in dev as 'none' (OOS).
    outside_centers = _unit_rows(rng.normal(size=(4, dim)).astype(np.float32))
    for oc in outside_centers:
        dev_vecs.append(_unit_rows(oc[None, :] + rng.normal(scale=0.06, size=(5, dim)).astype(np.float32)))
        dev_lbls.extend(["none"] * 5)

    router = FewShotPrototypeRouter(
        mrl_dim=64,
        use_int8=True,
        covariance_mode="diag",
        oos_label="none",
        oos_policy="target_far",
        target_oos_far=0.05,
        enable_hygiene=False,
        field_name="funding_category",
    ).fit(
        np.concatenate(sup_vecs, axis=0),
        sup_lbls,
        dev_embeddings=np.concatenate(dev_vecs, axis=0),
        dev_labels=dev_lbls,
    )

    energy_queries = _unit_rows(
        centers[grant_cats.index("Energy")][None, :] + rng.normal(scale=0.05, size=(8, dim)).astype(np.float32)
    )
    base_schema = {
        "type": "object",
        "properties": {"funding_category": {"type": "string", "enum": grant_cats}},
        "required": ["funding_category"],
    }

    # Control 0: Normal full candidate list accepts Energy cleanly.
    normal_decs = router.predict_croq(energy_queries, base_schema=base_schema)
    assert all(d.status == "ok" and d.predicted_label == "Energy" for d in normal_decs)

    # Control 1: remove_reference -> Energy omitted from candidate_labels! Must NEVER hallucinate wrong label.
    reduced_cands = [c for c in grant_cats if c != "Energy"]
    missing_decs = router.predict_croq(energy_queries, base_schema=base_schema, candidate_labels=reduced_cands)
    assert all(d.mode == "oos_review" and d.predicted_label == "none" and d.locked_schema is None for d in missing_decs)

    # Control 2: duplicate_top_of_answered -> top candidate duplicated in candidate_labels -> must abstain to oos_review.
    dup_cands = ["Energy", "Energy", "Health", "Arts"]
    dup_decs = router.predict_croq(energy_queries, base_schema=base_schema, candidate_labels=dup_cands)
    assert all(
        d.mode == "oos_review"
        and d.status == "oos"
        and d.oos_reason == "duplicate_top_candidate"
        and d.locked_schema is None
        for d in dup_decs
    )

    # Control 3: Router trained without Energy (open-world missing category) routes Energy queries to oos_review.
    keep_mask = [i for i, l in enumerate(sup_lbls) if l != "Energy"]
    dev_keep = [i for i, l in enumerate(dev_lbls) if l != "Energy"]
    # Also include held-out Energy examples as OOS in dev or test pure open-world rejection:
    router_no_energy = FewShotPrototypeRouter(
        mrl_dim=64,
        use_int8=True,
        covariance_mode="diag",
        oos_label="none",
        oos_policy="target_far",
        target_oos_far=0.05,
        enable_hygiene=False,
    ).fit(
        np.concatenate(sup_vecs, axis=0)[keep_mask],
        [sup_lbls[i] for i in keep_mask],
        dev_embeddings=np.concatenate(dev_vecs, axis=0)[dev_keep],
        dev_labels=[dev_lbls[i] for i in dev_keep],
    )
    open_decs = router_no_energy.predict_croq(energy_queries)
    assert all(d.mode == "oos_review" and d.predicted_label == "none" for d in open_decs)


def test_predict_croq_1d_512d_empty_and_zero_oos_calibration_cpu() -> None:
    """Verify 1D 512d cached vectors, empty inputs, label-name blending, and no-OOS dev calibration."""
    rng = np.random.default_rng(314)
    cats = ["cat_a", "cat_b", "cat_c", "cat_d", "cat_e"]
    raw_dim = 768
    centers = _unit_rows(rng.normal(size=(len(cats), raw_dim)).astype(np.float32))

    sup_vecs = []
    sup_lbls = []
    dev_vecs = []
    dev_lbls = []
    for ci, cat in enumerate(cats):
        sup_vecs.append(_unit_rows(centers[ci][None, :] + rng.normal(scale=0.07, size=(8, raw_dim)).astype(np.float32)))
        sup_lbls.extend([cat] * 8)
        # Include sharp and boundary in-scope dev examples (zero OOS in dev -> in_scope_quantile fallback).
        dev_vecs.append(_unit_rows(centers[ci][None, :] + rng.normal(scale=0.07, size=(8, raw_dim)).astype(np.float32)))
        dev_lbls.extend([cat] * 8)
        nxt = (ci + 1) % len(cats)
        blend = _unit_rows(0.54 * centers[ci][None, :] + 0.46 * centers[nxt][None, :] + rng.normal(scale=0.02, size=(2, raw_dim)).astype(np.float32))
        dev_vecs.append(blend)
        dev_lbls.extend([cat, cats[nxt]])

    name_embs = {cat: centers[ci] for ci, cat in enumerate(cats)}
    router = FewShotPrototypeRouter(
        mrl_dim=512,
        use_int8=True,
        covariance_mode="diag",
        croq_alpha=0.08,
        croq_score_mode="lac",
        max_union_k=4,
        oos_policy="youden",
        min_alpha_chars=16,
    ).fit(
        np.concatenate(sup_vecs, axis=0),
        sup_lbls,
        label_name_embeddings=name_embs,
        label_name_weight=1.0,
        dev_embeddings=np.concatenate(dev_vecs, axis=0),
        dev_labels=dev_lbls,
    )

    assert router.predict_croq(np.empty((0, 512), dtype=np.float32)) == []
    assert router.predict_croq(texts=[]) == []

    # 1D 512d cached vector when router was trained on 768d (truncated to 512d).
    vec_1d_512 = _unit_rows(centers[0:1, :512])[0]
    dec_1d = router.predict_croq(vec_1d_512)
    assert len(dec_1d) == 1
    assert dec_1d[0].status == "ok" and dec_1d[0].top1_label == "cat_a"

    # Mixed batch with sharp, 2-way boundary, and unusable OCR text.
    base_schema = {
        "type": "object",
        "properties": {"category": {"type": "string", "enum": cats}},
        "required": ["category"],
    }
    q_sharp = centers[1:2, :512]
    q_pair = _unit_rows(0.51 * centers[2:3, :512] + 0.49 * centers[3:4, :512])
    q_stub = np.zeros((1, 512), dtype=np.float32)
    q_batch = np.concatenate([q_sharp, q_pair, q_stub], axis=0)
    q_texts = [
        "Detailed valid query clearly belonging to category B with enough words.",
        "Ambiguous document straddling category C and category D subject matter.",
        "too short",
    ]
    decs = router.predict_croq(q_batch, texts=q_texts, base_schema=base_schema)
    assert len(decs) == 3
    assert decs[0].mode == "locked_singleton" and decs[0].predicted_label == "cat_b"
    assert decs[0].locked_schema is not None and decs[0].locked_schema["properties"]["category"]["enum"] == ["cat_b"]
    assert decs[1].mode in ("union_schema", "oos_review")
    if decs[1].mode == "union_schema":
        assert 2 <= decs[1].set_size <= 4
        assert decs[1].locked_schema is not None
        assert decs[1].locked_schema["properties"]["category"]["enum"] == sorted(decs[1].conformal_set)
    assert decs[2].status == "unusable_ocr" and decs[2].mode == "oos_review" and decs[2].predicted_label is None
    assert isinstance(decs[0].to_dict(), dict)

