"""Pure-CPU tests for Step 4 wiring (`fs-i2l5`):
- constraints.py wired into RewardModelScorer.score_best_of_k & GenRMScorer.score_best_of_k
- CLI subcommands for check-constraints, review-queue, route-fewshot, detect-packets, triage-tail, route-labels
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fast_decision_models.calibration import (
    CalibrationProfile,
    DecisionCascadeScorer,
    apply_multiclass_temperature,
)
from fast_decision_models.cli import build_parser, main
from fast_decision_models.genrm import GenRMPairwiseResult, GenRMScorer
from fast_decision_models.reward_model import RewardModelScorer


def test_constraints_wired_into_reward_model_and_genrm_scorers() -> None:
    """Verify deterministic constraint checking promotes the constraint-passing candidate in both scorers."""
    prompt = "Write a response that contains the exact keyword 'VERIFIED_TOKEN' and has at least 5 words."
    cand_bad = "Short wrong reply."
    cand_good = "This complete response includes VERIFIED_TOKEN clearly."

    # 1. RewardModelScorer.score_best_of_k (fake pointwise scorer prefers cand_bad by raw score!)
    rm = RewardModelScorer.__new__(RewardModelScorer)
    rm.reuse_prompt_cache = False
    rm._owns_hw = False
    rm._fingerprint = {}
    rm.profile = RewardModelScorer().profile
    rm._score_one = lambda _p, c: (2.0, 5) if c == cand_bad else (1.0, 7)  # type: ignore[assignment]

    res_checked = rm.score_best_of_k([(prompt, [cand_bad, cand_good])], verify_constraints=True)
    assert res_checked[0].best_idx == 1

    res_raw = rm.score_best_of_k([(prompt, [cand_bad, cand_good])], verify_constraints=False)
    assert res_raw[0].best_idx == 0

    # 2. GenRMScorer.score_best_of_k (fake choice scorer prefers cand_bad by raw prob!)
    gm = GenRMScorer.__new__(GenRMScorer)
    gm.score_choice_logprob = lambda prompts, labels, **_kw: [[0.8, 0.2] for _ in prompts]  # type: ignore[method-assign]
    g_checked = gm.score_best_of_k([(prompt, [cand_bad, cand_good])], verify_constraints=True)
    assert g_checked[0].best_idx == 1

    g_raw = gm.score_best_of_k([(prompt, [cand_bad, cand_good])], verify_constraints=False)
    assert g_raw[0].best_idx == 0


def test_decision_models_cli_subcommands_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Exercise all 6 newly wired CLI subcommands on real synthetic inputs (0 GPU)."""
    # 1. check-constraints
    rc = main([
        "check-constraints",
        "--prompt", "Include the word 'ALPHA' in your reply.",
        "--candidate", "Nothing matching here.",
        "--candidate", "Here is ALPHA right on target.",
        "--scores", "0.9,0.5",
    ])
    assert rc == 0
    cc_out = json.loads(capsys.readouterr().out)
    assert cc_out["constraints_detected"] >= 1
    assert cc_out["best_idx"] == 1

    # 2. detect-packets
    pkt_in = tmp_path / "pages.json"
    pkt_in.write_text(
        json.dumps([
            "INVOICE #1001\nPage 1 of 2\nAcme Corp billing summary.",
            "INVOICE #1001\nPage 2 of 2\nTotal due: $500.00.",
            "PURCHASE ORDER #99\nPage 1 of 1\nNew document header.",
        ]),
        encoding="utf-8",
    )
    assert main(["detect-packets", "--input", str(pkt_in)]) == 0
    pkt_out = json.loads(capsys.readouterr().out)
    assert "is_packet" in pkt_out and isinstance(pkt_out["candidates"], list)

    # 3. triage-tail
    tail_in = tmp_path / "tail.json"
    tail_in.write_text(
        json.dumps([
            {"id": "t1", "text": "municipal zoning permit variance section 42 application"},
            {"id": "t2", "text": "municipal zoning permit variance section 42 approval"},
            {"id": "t3", "text": "maritime cargo shipping manifest container weight bill"},
        ]),
        encoding="utf-8",
    )
    assert main(["triage-tail", "--input", str(tail_in)]) == 0
    tail_out = json.loads(capsys.readouterr().out)
    assert tail_out["total_items"] == 3 and tail_out["num_clusters"] >= 1

    # 4. review-queue
    rq_in = tmp_path / "rq.json"
    rq_in.write_text(
        json.dumps([
            {"record_id": "r1", "parsed": {"total": "100"}, "valid_json": True, "valid_schema": True},
            {"record_id": "r2", "parsed": {"total": "???"}, "valid_json": True, "valid_schema": False},
        ]),
        encoding="utf-8",
    )
    assert main(["review-queue", "--input", str(rq_in)]) == 0
    rq_out = json.loads(capsys.readouterr().out)
    assert rq_out["summary"]["total"] == 2
    assert any(d["record_id"] == "r2" and d["escalate"] for d in rq_out["decisions"])

    # 5. route-fewshot (end-to-end prototype routing + CROQ conformal sets)
    tr_in = tmp_path / "train.json"
    tr_in.write_text(
        json.dumps([
            {"label": "billing", "vector": [1.0, 0.0, 0.0, 0.0]},
            {"label": "billing", "vector": [0.98, 0.05, 0.0, 0.0]},
            {"label": "shipping", "vector": [0.0, 1.0, 0.0, 0.0]},
            {"label": "shipping", "vector": [0.05, 0.98, 0.0, 0.0]},
            {"label": "legal", "vector": [0.0, 0.0, 1.0, 0.0]},
            {"label": "legal", "vector": [0.0, 0.05, 0.98, 0.0]},
        ]),
        encoding="utf-8",
    )
    q_in = tmp_path / "queries.json"
    q_in.write_text(
        json.dumps([
            {"vector": [0.99, 0.02, 0.0, 0.0]},
            {"vector": [0.0, 0.99, 0.02, 0.0]},
        ]),
        encoding="utf-8",
    )
    assert main(["route-fewshot", "--train-file", str(tr_in), "--query-file", str(q_in)]) == 0
    fs_out = json.loads(capsys.readouterr().out)
    assert len(fs_out) == 2
    assert fs_out[0]["top1_label"] == "billing"
    assert fs_out[1]["top1_label"] == "shipping"

    # 6. route-labels (end-to-end zero-shot taxonomy retrieval via hash embedder)
    lbl_in = tmp_path / "labels.json"
    lbl_in.write_text(
        json.dumps([
            {"label": "invoice_payment", "description": "billing invoice amount due payment"},
            {"label": "shipping_manifest", "description": "cargo maritime container freight bill"},
            {"label": "zoning_permit", "description": "municipal zoning variance permit application"},
        ]),
        encoding="utf-8",
    )
    assert main([
        "route-labels",
        "--labels", str(lbl_in),
        "--query", "billing invoice payment amount due",
        "--top-k", "2",
        "--embedder", "hash",
    ]) == 0
    lr_out = json.loads(capsys.readouterr().out)
    assert len(lr_out) == 2
    assert lr_out[0]["label"] == "invoice_payment"

    # Parser defaults check
    p = build_parser()
    assert p.parse_args(["route-fewshot", "--train-file", "tr.json", "--query-file", "q.json"]).alpha == 0.10
    assert p.parse_args(["route-labels", "--labels", "l.json", "--query", "hello", "--top-k", "3"]).embedder == "eg2"


def test_route_fewshot_is_oos_status_and_dev_file_calibration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify route-fewshot sets is_oos=False for status='ok', is_oos=True for status='oos', and supports --dev-file."""
    tr_in = tmp_path / "train.json"
    tr_in.write_text(
        json.dumps([
            {"label": "billing", "vector": [1.0, 0.0, 0.0, 0.0]},
            {"label": "billing", "vector": [0.99, 0.05, 0.0, 0.0]},
            {"label": "shipping", "vector": [0.0, 1.0, 0.0, 0.0]},
            {"label": "shipping", "vector": [0.05, 0.99, 0.0, 0.0]},
            {"label": "legal", "vector": [0.0, 0.0, 1.0, 0.0]},
            {"label": "legal", "vector": [0.0, 0.05, 0.99, 0.0]},
        ]),
        encoding="utf-8",
    )
    dev_in = tmp_path / "dev.json"
    dev_in.write_text(
        json.dumps([
            {"label": "billing", "vector": [0.98, 0.04, 0.0, 0.0]},
            {"label": "billing", "vector": [0.97, 0.02, 0.03, 0.0]},
            {"label": "shipping", "vector": [0.02, 0.98, 0.0, 0.0]},
            {"label": "shipping", "vector": [0.0, 0.97, 0.04, 0.0]},
            {"label": "legal", "vector": [0.0, 0.02, 0.98, 0.0]},
            {"label": "legal", "vector": [0.03, 0.0, 0.97, 0.0]},
            {"label": "oos", "vector": [0.0, 0.0, 0.0, 1.0]},
            {"label": "oos", "vector": [0.02, -0.02, 0.0, 0.99]},
        ]),
        encoding="utf-8",
    )
    q_in = tmp_path / "queries.json"
    q_in.write_text(
        json.dumps([
            {"vector": [0.99, 0.02, 0.0, 0.0]},   # clear in-scope billing -> status='ok', is_oos=False
            {"vector": [0.0, 0.0, 0.0, 1.0]},     # orthogonal OOS -> status='oos', is_oos=True
        ]),
        encoding="utf-8",
    )

    assert main([
        "route-fewshot",
        "--train-file", str(tr_in),
        "--dev-file", str(dev_in),
        "--query-file", str(q_in),
    ]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 2
    assert out[0]["status"] == "ok"
    assert out[0]["is_oos"] is False
    assert out[0]["top1_label"] == "billing"
    assert out[1]["status"] == "oos"
    assert out[1]["is_oos"] is True


def test_genrm_best_of_k_filters_constraints_before_pairwise_tiebreak() -> None:
    """Verify GenRMScorer.score_best_of_k runs constraint filtering BEFORE top-2 & GPU pairwise swap."""
    prompt = "Write a response containing the exact keyword 'VERIFIED_TOKEN' and at least 5 words."
    cand_bad = "Short bad reply."
    cand_good_a = "This first complete reply contains VERIFIED_TOKEN properly."
    cand_good_b = "This second complete reply contains VERIFIED_TOKEN clearly."

    # Case 1: 3 candidates, disqualified #0 has highest raw prob (0.60), passing #1 & #2 are close (0.21 vs 0.19).
    # Pairwise tiebreak must ONLY compare passing candidates (#1 vs #2) — 0 calls involving disqualified #0!
    pw_calls: list[list[tuple[str, str, str]]] = []

    gm = GenRMScorer.__new__(GenRMScorer)
    gm.score_choice_logprob = lambda prompts, labels, **_kw: [[0.60, 0.21, 0.19] for _ in prompts]  # type: ignore[method-assign]

    def _fake_pairwise(pairs, **_kw):
        pw_calls.append(list(pairs))
        return [
            GenRMPairwiseResult(
                p_a=0.30,
                p_b=0.70,
                p_fwd_a=0.30,
                p_rev_a=0.30,
                order_disagreement=0.0,
            )
            for _ in pairs
        ]

    gm.score_pairwise_swap_invariant = _fake_pairwise  # type: ignore[method-assign]

    res_two_pass = gm.score_best_of_k(
        [(prompt, [cand_bad, cand_good_a, cand_good_b])],
        pairwise_margin_tau=0.25,
        verify_constraints=True,
    )
    assert len(pw_calls) == 1 and len(pw_calls[0]) == 1
    sent_p, sent_a, sent_b = pw_calls[0][0]
    assert sent_p == prompt
    assert cand_bad not in (sent_a, sent_b)
    assert {sent_a, sent_b} == {cand_good_a, cand_good_b}
    assert res_two_pass[0].best_idx == 2
    assert res_two_pass[0].probs[0] == 0.0
    assert res_two_pass[0].pairwise_refined is True

    # Case 2: Exactly 1 candidate passes constraints — skip pairwise completely even when raw margin is tiny,
    # and set decision_margin == 1.0!
    pw_calls.clear()
    gm_one = GenRMScorer.__new__(GenRMScorer)
    gm_one.score_choice_logprob = lambda prompts, labels, **_kw: [[0.51, 0.49] for _ in prompts]  # type: ignore[method-assign]
    gm_one.score_pairwise_swap_invariant = _fake_pairwise  # type: ignore[method-assign]

    res_one_pass = gm_one.score_best_of_k(
        [(prompt, [cand_bad, cand_good_a])],
        pairwise_margin_tau=0.95,
        verify_constraints=True,
    )
    assert pw_calls == []
    assert res_one_pass[0].best_idx == 1
    assert res_one_pass[0].pairwise_refined is False
    assert res_one_pass[0].decision_margin == 1.0
    assert res_one_pass[0].probs == (0.0, 1.0)


def test_decision_cascade_honors_qtype_type_temperatures_and_double_scale_guard() -> None:
    """Verify DecisionCascadeScorer forwards qtype to profile.apply, calibrates optional Stage-2, and guards double-scaling."""
    raw_p = [0.85, 0.10, 0.05]
    raw_s2 = [0.80, 0.15, 0.05]

    class _Prim:
        def encode_item(self, st, qdef, on_truncate="ignore"):
            return (st, qdef)

        def score_choice_batch(self, encs):
            return [raw_p if qdef["id"] == "s1" else raw_s2 for _st, qdef in encs]

    class _KevNoNativeTemps:
        def score_multi_states(self, pairs, batch_docs=8):
            return [[(raw_p if qdefs[0]["id"] == "s1" else raw_s2, [0.0, 0.0, 0.0])] for _st, qdefs in pairs]

    class _KevWithNativeTemps:
        type_temperatures = {"choice": 2.5, "score": 4.0}

        def score_multi_states(self, pairs, batch_docs=8):
            return [[(raw_p if qdefs[0]["id"] == "s1" else raw_s2, [0.0, 0.0, 0.0])] for _st, qdefs in pairs]

    # Profile has base temperature=1.0, but type_temperatures["choice"] = 3.0 & ["score"] = 5.0!
    prof_typed = CalibrationProfile(
        model_id="test",
        task_key="typed",
        method="temperature",
        temperature=1.0,
        type_temperatures={"choice": 3.0, "score": 5.0},
    )
    s1_qdef = {"id": "s1", "type": "choice", "options": ["alpha", "beta", "out_of_scope"]}
    s2_qdefs = {"alpha": {"id": "s2_alpha", "type": "score", "options": ["i0", "i1", "i2"]}}

    # 1. Primary honors qtype="choice" (T=3.0) for Stage-1 and qtype="score" (T=5.0) for Stage-2 when calibrate_stage2=True
    c_prim = DecisionCascadeScorer(
        _Prim(),
        multiclass_profile=prof_typed,
        confidence_threshold=0.0,
    )
    r_prim = c_prim.score_multiclass_cascade(["x"], s1_qdef, stage2_qdefs=s2_qdefs, calibrate_stage2=True)
    expected_s1 = apply_multiclass_temperature(raw_p, 3.0, from_probs=True)
    expected_s2 = apply_multiclass_temperature(raw_s2, 5.0, from_probs=True)
    np.testing.assert_allclose(r_prim["stage1_probs_calibrated"][0], expected_s1, atol=1e-9)
    assert r_prim["stage2_preds"][0] is not None
    np.testing.assert_allclose(r_prim["stage2_preds"][0][1], expected_s2, atol=1e-9)

    # 2. Escalation without native type_temperatures honors prof_typed(qtype="choice") -> T=3.0
    c_esc = DecisionCascadeScorer(
        _Prim(),
        escalation=_KevNoNativeTemps(),
        multiclass_profile=prof_typed,
        escalation_multiclass_profile=prof_typed,
        confidence_threshold=0.99,  # force escalation
    )
    r_esc = c_esc.score_multiclass_cascade(["x"], s1_qdef, stage2_qdefs=s2_qdefs, calibrate_stage2=True)
    assert r_esc["escalated_indices"] == [0]
    np.testing.assert_allclose(r_esc["stage1_probs_calibrated"][0], expected_s1, atol=1e-9)
    np.testing.assert_allclose(r_esc["stage2_preds"][0][1], expected_s2, atol=1e-9)

    # 3. Escalation WITH backend.type_temperatures already applied triggers double-scaling guard (no re-scaling!)
    c_guard = DecisionCascadeScorer(
        _Prim(),
        escalation=_KevWithNativeTemps(),
        multiclass_profile=prof_typed,
        escalation_multiclass_profile=prof_typed,
        confidence_threshold=0.99,  # force escalation
    )
    r_guard = c_guard.score_multiclass_cascade(["x"], s1_qdef, stage2_qdefs=s2_qdefs, calibrate_stage2=True)
    assert r_guard["escalated_indices"] == [0]
    np.testing.assert_allclose(r_guard["stage1_probs_calibrated"][0], raw_p, atol=1e-9)
    np.testing.assert_allclose(r_guard["stage2_preds"][0][1], raw_s2, atol=1e-9)


def test_reward_model_constraints_preserve_raw_scores_and_calibrated_margins() -> None:
    """Verify RewardModelScorer never emits |decision_margin| > 1e3 or -1e6 polluted scores when verify_constraints=True."""
    prompt = "Write a response that contains the exact keyword 'VERIFIED_TOKEN' and has at least 5 words."
    cand_bad = "Short wrong reply."
    cand_good_1 = "This first complete response includes VERIFIED_TOKEN clearly."
    cand_good_2 = "This second complete response includes VERIFIED_TOKEN properly."

    base_prof = RewardModelScorer().profile
    rm = RewardModelScorer.__new__(RewardModelScorer)
    rm.reuse_prompt_cache = False
    rm._owns_hw = False
    rm._fingerprint = dict(base_prof.fingerprint or {})
    rm.profile = replace(base_prof, behaviour_digest=None)

    # Case 1: Only 1 passing candidate despite failing candidate having higher raw score
    score_map_1 = {cand_bad: 8.0, cand_good_1: 1.5}
    rm._score_one = lambda _p, c: (score_map_1[c], len(c))  # type: ignore[assignment]
    r1 = rm.score_best_of_k([(prompt, [cand_bad, cand_good_1])], verify_constraints=True)[0]
    assert r1.best_idx == 1
    assert r1.scores == (8.0, 1.5)
    assert abs(r1.decision_margin) <= 1e3
    assert r1.probs == (0.0, 1.0)
    assert r1.verdict == 1 and r1.abstain is False

    # Case 2: 2 passing candidates within calibrated confidence_margin (~1.72) alongside high-scoring failing candidate:
    # must preserve truthful small margin (0.05) and abstain via calibrated confidence_margin!
    score_map_2 = {cand_bad: 9.0, cand_good_1: 1.05, cand_good_2: 1.00}
    rm._score_one = lambda _p, c: (score_map_2[c], len(c))  # type: ignore[assignment]
    r2 = rm.score_best_of_k([(prompt, [cand_bad, cand_good_1, cand_good_2])], verify_constraints=True)[0]
    assert r2.best_idx == 1
    assert r2.scores == (9.0, 1.05, 1.00)
    assert r2.decision_margin == pytest.approx(0.05, abs=1e-9)
    assert abs(r2.decision_margin) <= 1e3
    assert r2.probs[0] == 0.0
    assert r2.abstain is True and r2.abstain_reason == "confidence_margin"

    # Case 3: 2 passing candidates with wide calibrated lead (5.0 vs 1.0 -> margin=4.0 > 1.72) -> confident pick of idx 1!
    score_map_3 = {cand_bad: 9.0, cand_good_1: 5.0, cand_good_2: 1.0}
    rm._score_one = lambda _p, c: (score_map_3[c], len(c))  # type: ignore[assignment]
    r3 = rm.score_best_of_k([(prompt, [cand_bad, cand_good_1, cand_good_2])], verify_constraints=True)[0]
    assert r3.best_idx == 1
    assert r3.verdict == 1
    assert r3.abstain is False
    assert r3.decision_margin == pytest.approx(4.0, abs=1e-9)
    assert abs(r3.decision_margin) <= 1e3
