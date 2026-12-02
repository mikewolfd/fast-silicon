"""Pure-CPU unit tests for `fast_decision_models.review_queue` (`ExtractConf` + inline logprobs)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest

from fast_decision_models.calibration import fit_conformal_margin
from fast_decision_models.review_queue import (
    DEFAULT_REVIEW_QUEUE_PROFILE,
    REVIEW_QUEUE_FEATURE_NAMES,
    DateRoleAnalysis,
    FieldConfidenceSignals,
    ReviewQueueBatchSummary,
    ReviewQueueDecision,
    ReviewQueueProfile,
    align_token_logprobs_to_fields,
    analyze_date_role_conflict,
    calibrate_review_conformal_margin,
    extract_printed_dates,
    fit_review_queue_profile,
    locate_json_field_value_spans,
    score_review_candidate,
    triage_review_queue,
)

_GENERIC_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "extraction_status": {"type": "string", "enum": ["usable", "blank_or_stub", "unreadable"]},
        "category_label": {"type": ["string", "null"], "enum": ["alpha_notice", "beta_memo", "gamma_report", None]},
        "is_multi_item": {"type": "boolean"},
        "document_date": {"type": ["string", "null"]},
        "entity_list": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": [
        "extraction_status",
        "category_label",
        "is_multi_item",
        "document_date",
        "entity_list",
        "summary",
    ],
}

_CLEAN_SOURCE_TEXT: str = (
    "OPERATIONS BULLETIN\n"
    "Date Issued: July 16, 2024\n"
    "Subject: Quarterly Calibration Schedule for Facility Wing B\n"
    "This bulletin summarizes scheduled inspection checkpoints, telemetry verification logs, "
    "sensor maintenance windows, and facility audit checklists prepared for the third-quarter "
    "operations review cycle across all regional monitoring stations."
)


def _pkg_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _shared_src() -> Path:
    return Path(__file__).resolve().parents[2] / "fast-shared" / "src"


def test_review_queue_zero_gpu_imports_and_lazy_exports_cpu() -> None:
    """Importing `fast_decision_models.review_queue` and lazy exports loads zero GPU/MLX modules."""
    dm_src = _pkg_root() / "src"
    sh_src = _shared_src()
    exported = [
        "DEFAULT_REVIEW_QUEUE_PROFILE",
        "REVIEW_QUEUE_FEATURE_NAMES",
        "DateRoleAnalysis",
        "FieldConfidenceSignals",
        "ReviewQueueBatchSummary",
        "ReviewQueueDecision",
        "ReviewQueueProfile",
        "align_token_logprobs_to_fields",
        "analyze_date_role_conflict",
        "calibrate_review_conformal_margin",
        "extract_printed_dates",
        "fit_review_queue_profile",
        "locate_json_field_value_spans",
        "score_review_candidate",
        "triage_review_queue",
    ]
    code = "\n".join(
        [
            "import sys",
            f"sys.path.insert(0, {str(dm_src)!r})",
            f"sys.path.insert(0, {str(sh_src)!r})",
            "import fast_decision_models as fdm",
            f"syms = {exported!r}",
            "for s in syms:",
            "    assert s in fdm.__all__, f'missing from __all__: {s}'",
            "    assert getattr(fdm, s) is not None, f'lazy export None: {s}'",
            "banned = {'mlx', 'torch', 'coremltools', 'huggingface_hub', 'transformers'}",
            "leaked = sorted(banned.intersection(sys.modules))",
            "assert not leaked, f'Unexpected heavy imports: {leaked}'",
            "print('OK')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


def test_field_logprob_span_alignment_ranking_and_absent_graceful_degradation_cpu() -> None:
    """Inline per-field logprobs/margins rank uncertain extractions higher; absent logprobs degrade cleanly."""
    sample_obj = {
        "extraction_status": "usable",
        "category_label": "alpha_notice",
        "is_multi_item": False,
        "document_date": "2024-07-16",
        "entity_list": ["Wing B"],
        "summary": "Quarterly facility inspection bulletin.",
    }
    raw_text = json.dumps(sample_obj)
    spans = locate_json_field_value_spans(raw_text)
    assert raw_text[spans["extraction_status"][0] : spans["extraction_status"][1]] == "usable"
    assert raw_text[spans["category_label"][0] : spans["category_label"][1]] == "alpha_notice"
    assert raw_text[spans["is_multi_item"][0] : spans["is_multi_item"][1]] == "false"
    assert raw_text[spans["document_date"][0] : spans["document_date"][1]] == "2024-07-16"

    # Synthetic 1-char token offsets for deterministic per-field slicing.
    n = len(raw_text)
    offsets = [(i, i + 1) for i in range(n)]
    confident_lps = [-0.02] * n
    confident_t2m = [6.5] * n
    confident_cm = [6.5] * n
    confident_ent = [0.05] * n

    uncertain_lps = list(confident_lps)
    uncertain_t2m = list(confident_t2m)
    uncertain_cm = list(confident_cm)
    uncertain_ent = list(confident_ent)
    ds, de = spans["document_date"]
    for i in range(ds, de):
        uncertain_lps[i] = -2.4
        uncertain_t2m[i] = 0.15
        uncertain_cm[i] = -0.35
        uncertain_ent[i] = 2.1

    aligned = align_token_logprobs_to_fields(
        raw_text,
        offsets,
        uncertain_lps,
        uncertain_t2m,
        uncertain_cm,
        uncertain_ent,
        tracked_fields=DEFAULT_REVIEW_QUEUE_PROFILE.tracked_fields,
    )
    assert aligned["fields"]["extraction_status"].mean_logprob == pytest.approx(-0.02)
    assert aligned["fields"]["document_date"].mean_logprob == pytest.approx(-2.4)
    assert aligned["fields"]["document_date"].min_top2_margin == pytest.approx(0.15)
    assert aligned["telemetry"]["min_top2_margin"] == pytest.approx(0.15)

    dec_conf = score_review_candidate(
        "rec-confident",
        parsed=sample_obj,
        response_text=raw_text,
        source_text=_CLEAN_SOURCE_TEXT,
        json_schema=_GENERIC_SCHEMA,
        prompt_tokens=160,
        completion_tokens=48,
        token_offsets=offsets,
        token_logprobs=confident_lps,
        token_top2_margins=confident_t2m,
        token_chosen_margins=confident_cm,
        token_entropies=confident_ent,
    )
    dec_uncert = score_review_candidate(
        "rec-uncertain",
        parsed=sample_obj,
        response_text=raw_text,
        source_text=_CLEAN_SOURCE_TEXT,
        json_schema=_GENERIC_SCHEMA,
        prompt_tokens=160,
        completion_tokens=48,
        token_offsets=offsets,
        token_logprobs=uncertain_lps,
        token_top2_margins=uncertain_t2m,
        token_chosen_margins=uncertain_cm,
        token_entropies=uncertain_ent,
    )
    assert dec_conf.has_inline_logprobs is True
    assert dec_uncert.has_inline_logprobs is True
    assert dec_uncert.worst_field == "document_date"
    assert "low_field_confidence" in dec_uncert.reasons
    assert dec_uncert.priority_score > dec_conf.priority_score + 0.25

    # Graceful degradation when inline logits/logprobs are absent.
    dec_no_lp = score_review_candidate(
        "rec-no-logprobs",
        parsed=sample_obj,
        response_text=raw_text,
        source_text=_CLEAN_SOURCE_TEXT,
        json_schema=_GENERIC_SCHEMA,
        prompt_tokens=160,
        completion_tokens=48,
    )
    assert dec_no_lp.has_inline_logprobs is False
    assert 0.0 <= dec_no_lp.risk_probability < 0.25
    assert dec_no_lp.floor_risk == 0.0
    assert dec_uncert.priority_score > dec_no_lp.priority_score


def test_competing_dates_role_rules_and_set_disagreement_conflicts_cpu() -> None:
    """Verify printed-date role conflicts (including collapsed/damaged headers) and router set disagreement."""
    base_memo = (
        "MEMORANDUM\n"
        "TO:\nFROM:\nDATE:\n"
        "Operations Team\nEngineering Lead\nThursday, July 16, 2024\n"
        "Event scheduled for July 23, 2024 in Building 4.\n"
        + ("Routine operations checklist details for quarterly audit readiness. " * 6)
    )
    swapped = (
        base_memo.replace("July 16", "TEMP_DATE")
        .replace("July 23", "July 16")
        .replace("TEMP_DATE", "July 23")
    )
    en_dash = chr(8211)
    em_dash = chr(8212)

    cases = [
        ("collapsed_header_issued_vs_event", base_memo, "2024-07-23", "supported", "2024-07-16", True, True, False),
        ("collapsed_header_correct_issued", base_memo, "2024-07-16", "supported", "2024-07-16", True, False, False),
        ("swapped_roles", swapped, "2024-07-16", "supported", "2024-07-23", True, True, False),
        (
            "conflicting_issue_dates",
            f"Issued{em_dash} July 23, 2024\n" + base_memo,
            "2024-07-23",
            "ambiguous",
            None,
            True,
            False,
            True,
        ),
        (
            "damaged_dateline",
            f"NOTICE\nDate{en_dash} Ju?y ??, 2024\nReview Date: July 23, 2024",
            "2024-07-23",
            "ambiguous",
            None,
            False,
            False,
            True,
        ),
        (
            "only_event_date_known",
            "NOTICE\nInspection Date: July 23, 2024\nSession starts at 10:00.",
            "2024-07-23",
            "insufficient",
            None,
            False,
            False,
            False,
        ),
        (
            "month_precision_dateline",
            "Filed summary\nDated: July 2024\nReview Date: July 23, 2024",
            "2024-07-23",
            "supported",
            "2024-07",
            False,
            True,
            False,
        ),
        (
            "year_precision_dateline",
            "Annual summary\nIssued: 2024\nReview Date: July 23, 2024",
            "2024-07-23",
            "supported",
            "2024",
            False,
            True,
            False,
        ),
        (
            "no_dates_in_window",
            "The appendix appears on a separate page outside this excerpt.",
            "2024-07-23",
            "insufficient",
            None,
            False,
            False,
            False,
        ),
    ]
    for _name, text, pred_dt, exp_verdict, exp_sup, exp_comp, exp_mismatch, exp_ambig in cases:
        analysis = analyze_date_role_conflict(text, pred_dt)
        assert isinstance(analysis, DateRoleAnalysis)
        assert analysis.role_verdict == exp_verdict
        assert analysis.supported_date == exp_sup
        assert analysis.competing_dates_populated is exp_comp
        assert analysis.date_role_mismatch is exp_mismatch
        assert analysis.date_role_ambiguous is exp_ambig

    # Invalid calendar dates must be ignored.
    sample_dates = "Bad dates: 2024-02-30 and 13/40/2024; valid: 07/16/24"
    extracted = extract_printed_dates(sample_dates)
    assert len(extracted) == 1
    assert extracted[0][:2] == ("2024-07-16", "07/16/24")
    assert sample_dates[extracted[0][2] : extracted[0][3]] == "07/16/24"

    # Score comparison: date_role_mismatch gets floor boost + reason.
    clean_parsed = {
        "extraction_status": "usable",
        "category_label": "beta_memo",
        "is_multi_item": False,
        "document_date": "2024-07-16",
        "entity_list": ["Operations Team"],
        "summary": "Facility memorandum.",
    }
    wrong_date_parsed = dict(clean_parsed, document_date="2024-07-23")
    dec_ok = score_review_candidate(
        "rec-date-ok",
        parsed=clean_parsed,
        source_text=base_memo,
        json_schema=_GENERIC_SCHEMA,
        allowed_label_set=("beta_memo",),
        router_top1_label="beta_memo",
        router_top1_prob=0.94,
        router_pred_prob=0.94,
    )
    dec_mismatch = score_review_candidate(
        "rec-date-mismatch",
        parsed=wrong_date_parsed,
        source_text=base_memo,
        json_schema=_GENERIC_SCHEMA,
        allowed_label_set=("beta_memo",),
        router_top1_label="beta_memo",
        router_top1_prob=0.94,
        router_pred_prob=0.94,
    )
    assert dec_mismatch.floor_risk >= DEFAULT_REVIEW_QUEUE_PROFILE.floor_date_role_mismatch
    assert "date_role_mismatch" in dec_mismatch.reasons
    assert "competing_dates" in dec_mismatch.reasons
    assert dec_mismatch.priority_score > dec_ok.priority_score + 3.0

    # Set-disagreement / router exclusion + auxiliary conflict raise risk monotonically.
    dec_set_conflict = score_review_candidate(
        "rec-set-conflict",
        parsed=clean_parsed,
        source_text=base_memo,
        json_schema=_GENERIC_SCHEMA,
        allowed_label_set=("alpha_notice", "gamma_report"),
        router_top1_label="alpha_notice",
        router_top1_prob=0.82,
        router_pred_prob=0.05,
        auxiliary_conflict_score=0.85,
    )
    assert "router_set_excluded" in dec_set_conflict.reasons
    assert "auxiliary_conflict" in dec_set_conflict.reasons
    assert dec_set_conflict.risk_probability > dec_ok.risk_probability + 0.30


def test_unusable_ocr_and_hard_trigger_tiers_cpu() -> None:
    """Detect non-usable status, short usable OCR stubs, low alpha ratio, and hard triggers."""
    clean_parsed = {
        "extraction_status": "usable",
        "category_label": "alpha_notice",
        "is_multi_item": False,
        "document_date": "2024-07-16",
        "entity_list": ["Unit 1"],
        "summary": "Clean record.",
    }
    dec_clean = score_review_candidate(
        "rec-clean",
        parsed=clean_parsed,
        source_text=_CLEAN_SOURCE_TEXT,
        json_schema=_GENERIC_SCHEMA,
    )

    # Short usable OCR stub (< 250 chars) and low alpha ratio (< 0.45).
    dec_stub = score_review_candidate(
        "rec-short-stub",
        parsed=clean_parsed,
        source_text="### 001 / 994 -- [scan blank] 404 --- 000 ###",
        json_schema=_GENERIC_SCHEMA,
    )
    assert "short_usable_stub" in dec_stub.reasons
    assert "low_alpha_ratio" in dec_stub.reasons
    assert dec_stub.floor_risk >= DEFAULT_REVIEW_QUEUE_PROFILE.floor_short_usable_stub
    assert dec_stub.priority_score > dec_clean.priority_score + 2.5

    # Non-usable status predicted.
    dec_non_usable = score_review_candidate(
        "rec-non-usable",
        parsed=dict(clean_parsed, extraction_status="unreadable", category_label=None),
        source_text=_CLEAN_SOURCE_TEXT,
        json_schema=_GENERIC_SCHEMA,
    )
    assert "non_usable_predicted" in dec_non_usable.reasons
    assert dec_non_usable.floor_risk >= DEFAULT_REVIEW_QUEUE_PROFILE.floor_non_usable

    # Multi-item bundle predicted.
    dec_multi = score_review_candidate(
        "rec-multi-item",
        parsed=dict(clean_parsed, is_multi_item=True),
        source_text=_CLEAN_SOURCE_TEXT,
        json_schema=_GENERIC_SCHEMA,
    )
    assert "multi_item_predicted" in dec_multi.reasons
    assert dec_multi.floor_risk >= DEFAULT_REVIEW_QUEUE_PROFILE.floor_multi_item

    # Hard triggers: ungrounded fields, truncation, invalid schema.
    dec_ungr = score_review_candidate(
        "rec-ungrounded",
        parsed=clean_parsed,
        source_text=_CLEAN_SOURCE_TEXT,
        json_schema=_GENERIC_SCHEMA,
        ungrounded_fields=("document_date", "entity_list"),
    )
    assert dec_ungr.hard_trigger is True
    assert dec_ungr.floor_risk == pytest.approx(5.5)

    dec_trunc = score_review_candidate(
        "rec-truncated",
        parsed=None,
        response_text='{"extraction_status": "usab',
        source_text=_CLEAN_SOURCE_TEXT,
        json_schema=_GENERIC_SCHEMA,
        valid_json=False,
        valid_schema=False,
        finish_reason="length",
    )
    assert dec_trunc.hard_trigger is True
    assert dec_trunc.floor_risk == pytest.approx(DEFAULT_REVIEW_QUEUE_PROFILE.floor_invalid_schema)
    assert (
        dec_trunc.floor_risk
        > dec_ungr.floor_risk
        > dec_multi.floor_risk
        > dec_non_usable.floor_risk
        > dec_stub.floor_risk
        > dec_clean.floor_risk
    )
    assert dec_trunc.priority_score > dec_ungr.priority_score > dec_multi.priority_score
    assert dec_non_usable.priority_score > dec_clean.priority_score + 3.0
    assert dec_stub.priority_score > dec_clean.priority_score + 3.0


def test_conformal_margin_parity_exact_boundary_and_unachieved_fallback_cpu() -> None:
    """Verify exact parity with `fit_conformal_margin`, strict `>` cutoff, and `achieved=False` safety."""
    rng = np.random.default_rng(7301)
    distances = [float(x) for x in rng.uniform(0.05, 0.99, size=180)]
    correct = [bool(d > 0.42 or rng.random() > 0.75) for d in distances]

    m_rq, meta_rq = calibrate_review_conformal_margin(distances, correct, target_error=0.10, delta=0.05)
    m_cal, meta_cal = fit_conformal_margin(distances, correct, target_error=0.10, delta=0.05)
    assert m_rq == m_cal
    assert meta_rq == meta_cal
    assert meta_rq["achieved"] is True
    assert meta_rq["error_ucb"] <= 0.10

    # Strict `>` boundary test around `noise_band + conformal_margin`.
    noise_band = 0.02
    margin = 0.78
    cutoff = noise_band + margin
    prof_achieved = ReviewQueueProfile(
        conformal_margin=margin,
        conformal_achieved=True,
        conformal_noise_band=noise_band,
    )
    d_at_cutoff = ReviewQueueDecision(
        record_id="at-cutoff",
        priority_score=0.2,
        risk_probability=0.2,
        floor_risk=0.0,
        normalized_risk=1.0 - cutoff,
        conformal_distance=cutoff,
        escalate=False,
        hard_trigger=False,
        conformal_safe_accept=False,
        has_inline_logprobs=True,
        extractconf_risk=0.1,
        completion_tokens=40,
        reasons=(),
        structural_flags=(),
        worst_field=None,
        overall_signals=FieldConfidenceSignals(field_name="overall", n_tokens=10),
        field_signals=(),
    )
    d_above_cutoff = ReviewQueueDecision(
        record_id="above-cutoff",
        priority_score=0.19,
        risk_probability=0.19,
        floor_risk=0.0,
        normalized_risk=1.0 - math.nextafter(cutoff, math.inf),
        conformal_distance=math.nextafter(cutoff, math.inf),
        escalate=False,
        hard_trigger=False,
        conformal_safe_accept=False,
        has_inline_logprobs=True,
        extractconf_risk=0.1,
        completion_tokens=40,
        reasons=(),
        structural_flags=(),
        worst_field=None,
        overall_signals=FieldConfidenceSignals(field_name="overall", n_tokens=10),
        field_signals=(),
    )
    summary_achieved = triage_review_queue(
        [d_at_cutoff, d_above_cutoff],
        profile=prof_achieved,
        use_conformal_margin=True,
    )
    by_id = {d.record_id: d for d in summary_achieved.decisions}
    assert by_id["at-cutoff"].conformal_safe_accept is False
    assert by_id["at-cutoff"].escalate is True
    assert by_id["above-cutoff"].conformal_safe_accept is True
    assert by_id["above-cutoff"].escalate is False

    # Critical guardrail: `achieved=False` MUST NEVER silently safe-accept candidates!
    prof_unachieved = ReviewQueueProfile(
        conformal_margin=0.0,
        conformal_achieved=False,
        conformal_noise_band=0.0,
    )
    summary_unachieved = triage_review_queue(
        [d_at_cutoff, d_above_cutoff],
        profile=prof_unachieved,
        use_conformal_margin=True,
    )
    assert summary_unachieved.conformal_safe_accept_count == 0
    assert summary_unachieved.reviewed_count == 2
    assert summary_unachieved.accepted_count == 0


def test_fit_review_queue_profile_calibration_and_json_roundtrip_cpu() -> None:
    """Supervised L2 logistic + conformal profile fits cleanly, serializes to JSON, and separates errors."""
    rng = np.random.default_rng(42)
    candidates: list[dict[str, object]] = []
    has_error: list[bool] = []
    for i in range(160):
        err = bool(rng.random() < 0.20)
        has_error.append(err)
        if err:
            lp = float(rng.uniform(-2.6, -0.9))
            margin = float(rng.uniform(0.05, 0.7))
            ent = float(rng.uniform(1.2, 2.8))
            allowed = ("beta_memo",)
            p_pred = 0.08
            aux_c = 0.75
        else:
            lp = float(rng.uniform(-0.08, -0.005))
            margin = float(rng.uniform(4.5, 9.0))
            ent = float(rng.uniform(0.01, 0.12))
            allowed = ("alpha_notice",)
            p_pred = 0.94
            aux_c = 0.02
        candidates.append(
            {
                "record_id": f"cal-{i:04d}",
                "parsed": {
                    "extraction_status": "usable",
                    "category_label": "alpha_notice",
                    "is_multi_item": False,
                    "document_date": "2024-07-16",
                    "entity_list": ["Unit 7"],
                    "summary": "Inspection summary.",
                },
                "source_text": _CLEAN_SOURCE_TEXT,
                "prompt_tokens": 180,
                "completion_tokens": 42,
                "overall_signals": {
                    "n_tokens": 42,
                    "mean_logprob": lp,
                    "min_logprob": lp * 1.4,
                    "mean_top2_margin": margin,
                    "min_top2_margin": margin * 0.6,
                    "mean_entropy": ent,
                    "max_entropy": ent * 1.3,
                    "p05_logprob": lp * 1.2,
                    "low_conf_frac": 0.45 if err else 0.0,
                },
                "field_signals": {
                    "category_label": {
                        "n_tokens": 4,
                        "mean_logprob": lp,
                        "min_logprob": lp * 1.3,
                        "mean_top2_margin": margin,
                        "min_top2_margin": margin * 0.5,
                        "mean_entropy": ent,
                        "max_entropy": ent * 1.2,
                    }
                },
                "allowed_label_set": allowed,
                "router_top1_label": allowed[0],
                "router_top1_prob": 0.94,
                "router_pred_prob": p_pred,
                "auxiliary_conflict_score": aux_c,
            }
        )

    fitted = fit_review_queue_profile(
        candidates,
        has_error,
        json_schema=_GENERIC_SCHEMA,
        l2_reg=4.0,
        target_error=0.10,
        delta=0.05,
    )
    assert fitted.is_calibrated is True
    assert fitted.conformal_achieved is True
    assert fitted.conformal_margin is not None
    assert len(fitted.feature_weights or ()) == len(REVIEW_QUEUE_FEATURE_NAMES)

    reloaded = ReviewQueueProfile.from_json(fitted.to_json())
    assert reloaded.to_dict() == fitted.to_dict()

    # Check conformal safe-accept catches errors while accepting clean records.
    batch_res = triage_review_queue(
        candidates,
        profile=reloaded,
        json_schema=_GENERIC_SCHEMA,
        use_conformal_margin=True,
    )
    assert isinstance(batch_res, ReviewQueueBatchSummary)
    assert batch_res.conformal_safe_accept_count > 80
    err_by_id = {str(c["record_id"]): e for c, e in zip(candidates, has_error, strict=True)}
    accepted_errs = sum(1 for rid in batch_res.accepted_ids if err_by_id[rid])
    assert accepted_errs / max(1, batch_res.accepted_count) <= 0.10


def test_deterministic_batch_tie_breaking_and_cpu_latency_cpu() -> None:
    """Batch ranking is permutation-invariant, breaks exact ties cleanly, and runs < 1 ms/doc on CPU."""
    # Exact tie test: identical priority_score & normalized_risk -> break by -completion_tokens, then record_id.
    base_item = {
        "parsed": {
            "extraction_status": "usable",
            "category_label": "alpha_notice",
            "is_multi_item": False,
            "document_date": "2024-07-16",
            "entity_list": ["Wing B"],
            "summary": "Facility inspection summary.",
        },
        "source_text": _CLEAN_SOURCE_TEXT,
        "prompt_tokens": 150,
    }
    tied_items = [
        dict(base_item, record_id="rec-b", completion_tokens=50),
        dict(base_item, record_id="rec-a", completion_tokens=50),
        dict(base_item, record_id="rec-c", completion_tokens=80),
        dict(base_item, record_id="rec-d", completion_tokens=30),
    ]
    baseline = triage_review_queue(tied_items, json_schema=_GENERIC_SCHEMA, review_budget_count=2)
    assert [d.record_id for d in baseline.decisions] == ["rec-c", "rec-a", "rec-b", "rec-d"]
    assert baseline.escalated_ids == ("rec-c", "rec-a")
    assert baseline.accepted_ids == ("rec-b", "rec-d")

    rng = random.Random(123)
    for _ in range(8):
        shuffled = list(tied_items)
        rng.shuffle(shuffled)
        rep = triage_review_queue(shuffled, json_schema=_GENERIC_SCHEMA, review_budget_count=2)
        assert rep.escalated_ids == baseline.escalated_ids
        assert [d.record_id for d in rep.decisions] == [d.record_id for d in baseline.decisions]

    # Duplicate record_id rejected.
    with pytest.raises(ValueError, match="Duplicate record_id"):
        triage_review_queue([tied_items[0], tied_items[0]], json_schema=_GENERIC_SCHEMA)

    # Speed benchmark: 250 records must average strictly < 1.0 ms/record on pure CPU.
    perf_items = [
        {
            "record_id": f"perf-{i:04d}",
            "parsed": {
                "extraction_status": "usable" if i % 15 != 0 else "unreadable",
                "category_label": "alpha_notice" if i % 2 == 0 else "beta_memo",
                "is_multi_item": (i % 20 == 0),
                "document_date": "2024-07-16" if i % 7 != 0 else "2024-07-23",
                "entity_list": ["Wing B"],
                "summary": "Operations review summary.",
            },
            "source_text": _CLEAN_SOURCE_TEXT,
            "prompt_tokens": 200,
            "completion_tokens": 64 + (i % 40),
            "overall_signals": {
                "n_tokens": 64,
                "mean_logprob": -0.05 - 0.01 * (i % 10),
                "min_logprob": -0.4,
                "mean_top2_margin": 5.0 - 0.2 * (i % 10),
                "min_top2_margin": 2.0 - 0.1 * (i % 10),
                "mean_entropy": 0.1 + 0.05 * (i % 5),
                "max_entropy": 0.8,
                "p05_logprob": -0.3,
                "low_conf_frac": 0.05,
            },
            "allowed_label_set": ("alpha_notice",),
            "router_top1_label": "alpha_notice",
            "router_top1_prob": 0.88,
            "router_pred_prob": 0.88 if i % 2 == 0 else 0.12,
        }
        for i in range(250)
    ]
    perf_summary = triage_review_queue(
        perf_items,
        json_schema=json.dumps(_GENERIC_SCHEMA),
        review_budget_rate=0.10,
    )
    assert perf_summary.total_records == 250
    assert perf_summary.reviewed_count == 25
    assert perf_summary.ms_per_record < 1.0, f"Too slow: {perf_summary.ms_per_record:.4f} ms/record"
