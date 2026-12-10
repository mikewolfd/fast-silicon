"""Pure-CPU tests for fs-e6tn Part B1: header-deduped zero-truncation Choice prompts & calibrated P(None)."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pytest

import fast_decision_models
from fast_decision_models.genrm import (
    DEFAULT_RERANK_CHOICE_MAX_CAND_CHARS,
    GenRMChoiceRerankResult,
    GenRMNoGoldAbstention,
    GenRMScorer,
    _format_rerank_candidate_text,
    _normalize_choice_probs,
    compute_choice_none_abstention,
    format_rerank_choice_prompt,
    truncate_balanced,
)
from fast_shared.hybrid_retrieval import GenRMRerankFusion


def _extract_option_block(prompt: str, label: str) -> str:
    start_tag = f"[Option {label}]\n"
    end_tag = f"\n[/Option {label}]"
    assert start_tag in prompt and end_tag in prompt
    return prompt.split(start_tag, 1)[1].split(end_tag, 1)[0]


def _make_legalbench_chunk(
    *,
    doc_name: str,
    header_body: str,
    chunk_idx: int,
    passage_len: int = 1200,
    gold_clause: str | None = None,
    prev_len: int = 220,
    next_len: int = 220,
) -> dict[str, Any]:
    """Build a realistic LegalBench-shaped chunk mapping (1200-char passage + long header + prev/next)."""
    header = f"{doc_name} — {header_body}"
    prefix = f"Section {chunk_idx}.1 covenant text "
    filler_unit = f"clause_{chunk_idx}_terms_and_conditions "
    if gold_clause is not None:
        # Place the gold clause squarely in the middle [48%..55%] where old max_cand_chars=800 erased it!
        half = max(0, (passage_len - len(gold_clause)) // 2)
        left = (prefix + filler_unit * 40)[:half]
        right = (filler_unit * 40)[: max(0, passage_len - len(left) - len(gold_clause))]
        passage = (left + gold_clause + right)[:passage_len]
    else:
        passage = (prefix + filler_unit * 60)[:passage_len]
    prev_text = (f"PREV_{chunk_idx} " + "preceding contract wording " * 15)[:prev_len] if prev_len > 0 else ""
    next_text = (f"NEXT_{chunk_idx} " + "following contract wording " * 15)[:next_len] if next_len > 0 else ""
    return {
        "id": f"{doc_name}#{chunk_idx}",
        "doc_id": doc_name,
        "label": doc_name,
        "header": header,
        "prev_text": prev_text,
        "text": passage,
        "next_text": next_text,
    }


def test_legalbench_shared_doc_header_dedup_zero_truncation_and_char_reduction() -> None:
    """LegalBench top-8 from 2 docs: 100% passage survival, 1x shared header emit, prompt char reduction."""
    assert DEFAULT_RERANK_CHOICE_MAX_CAND_CHARS == 1200
    assert fast_decision_models.DEFAULT_RERANK_CHOICE_MAX_CAND_CHARS is DEFAULT_RERANK_CHOICE_MAX_CAND_CHARS
    assert fast_decision_models.GenRMNoGoldAbstention is GenRMNoGoldAbstention
    assert fast_decision_models.compute_choice_none_abstention is compute_choice_none_abstention

    doc_a = "contractnli/SupplementOne-NDA.txt"
    doc_b = "contractnli/Mutual_Services_NDA_v2.txt"
    hdr_a = (
        "NON-DISCLOSURE AGREEMENT entered into by SupplementOne Holdings and Recipient "
        "governing Confidential Information, permitted evaluation purpose, and return obligations "
        + "_" * 120
    )
    hdr_b = (
        "MUTUAL NON-DISCLOSURE AGREEMENT between Northwind Labs LLC and Counterparty "
        "covering proprietary technical specifications, trade secrets, and survival terms "
        + "_" * 120
    )
    gold_clause = "GOLD_MID_CLAUSE: Recipient shall restrict use solely to evaluating the Transaction."

    cands = [
        _make_legalbench_chunk(doc_name=doc_a, header_body=hdr_a, chunk_idx=i, passage_len=1200)
        for i in range(5)
    ] + [
        _make_legalbench_chunk(doc_name=doc_b, header_body=hdr_b, chunk_idx=i, passage_len=1150)
        for i in range(3)
    ]
    cands[3] = _make_legalbench_chunk(
        doc_name=doc_a,
        header_body=hdr_a,
        chunk_idx=3,
        passage_len=1200,
        gold_clause=gold_clause,
    )

    query = "Does SupplementOne's NDA restrict the use of Confidential Information to evaluating the Transaction?"
    prompt_dedup = format_rerank_choice_prompt(query, cands, include_none=True)
    prompt_nodedup = format_rerank_choice_prompt(query, cands, include_none=True, dedup_headers=False)

    # 1. Shared [Document Headers] emitted cleanly ONCE per unique shared doc before options.
    assert "[Document Headers]\n" in prompt_dedup
    assert "\n[/Document Headers]" in prompt_dedup
    assert prompt_dedup.index("[User Query]") < prompt_dedup.index("[Document Headers]") < prompt_dedup.index("[Option A]")
    hdr_block = prompt_dedup.split("[Document Headers]\n", 1)[1].split("\n[/Document Headers]", 1)[0]
    assert hdr_block.count("[D1]") == 1
    assert hdr_block.count("[D2]") == 1
    assert "[D3]" not in hdr_block
    # Header text emitted exactly ONCE in the entire prompt (not repeated 5x / 3x!).
    assert prompt_dedup.count("NON-DISCLOSURE AGREEMENT entered into by SupplementOne Holdings") == 1
    assert prompt_dedup.count("MUTUAL NON-DISCLOSURE AGREEMENT between Northwind Labs LLC") == 1
    # No redundant doc_name: doc_name prefix when header already starts with doc_name.
    assert f"{doc_a}: {doc_a}" not in hdr_block
    assert f"{doc_b}: {doc_b}" not in hdr_block

    # 2. Every single 1150-1200 char passage survives 100% intact (0 middle truncation!).
    assert "[...truncated...]" not in prompt_dedup
    for i, c in enumerate(cands):
        lbl = chr(ord("A") + i)
        block = _extract_option_block(prompt_dedup, lbl)
        assert c["text"] in block, f"Option {lbl} lost passage chars"
        assert "Header:" not in block
        expected_doc_tag = "Document Ref: [D1]" if i < 5 else "Document Ref: [D2]"
        assert block.startswith(expected_doc_tag + "\n")
    assert gold_clause in _extract_option_block(prompt_dedup, "D")

    # 3. Redundant prev/next shed on full 1200-char chunks so passage is never cannibalized.
    for lbl in ("A", "B", "C", "D", "E"):
        block = _extract_option_block(prompt_dedup, lbl)
        assert "Before:" not in block
        assert "After:" not in block

    # 4. Prompt char reduction vs un-deduped Choice AND vs K=8 Pointwise!
    pw = GenRMRerankFusion(genrm_mode="pointwise", max_rerank=8, prior_weight=0.0)
    pw_total_chars = sum(len(pw.format_candidate_prompt(query, c)) for c in cands)
    assert len(prompt_dedup) < len(prompt_nodedup) - 1000
    assert len(prompt_dedup) < pw_total_chars * 0.70

    # 5. Uppercase A..H + I for None preserved (Dead End #47 / fs-eh4q invariant).
    assert "[Option I]\nNone of the candidates adequately answers the query.\n[/Option I]" in prompt_dedup
    assert "(A, B, C, D, E, F, G, H, or I for None)" in prompt_dedup


def test_graceful_fallback_distinct_docs_no_headers_and_mixed_shared_singleton() -> None:
    """Graceful inline fallback for 8 distinct docs, headerless docs, mixed shared+singleton, and label preservation."""
    query = "Find governing law and arbitration venue."

    # Case A: 8 completely distinct docs with 8 distinct headers -> NO [Document Headers] wrapper, 100% passage survival.
    distinct_cands = [
        _make_legalbench_chunk(
            doc_name=f"contract_{i}.txt",
            header_body=f"UNIQUE AGREEMENT TITLE NUMBER {i} FOR ENTITY {i}",
            chunk_idx=i,
            passage_len=1100,
        )
        for i in range(8)
    ]
    p_distinct = format_rerank_choice_prompt(query, distinct_cands)
    assert "[Document Headers]" not in p_distinct
    assert "[...truncated...]" not in p_distinct
    for i, c in enumerate(distinct_cands):
        blk = _extract_option_block(p_distinct, chr(ord("A") + i))
        assert f"Document: contract_{i}.txt" in blk
        assert f"Header: contract_{i}.txt — UNIQUE AGREEMENT TITLE NUMBER {i}" in blk
        assert c["text"] in blk

    # Case B: Headerless candidates (NanoSciFact / NanoHotpotQA style) -> NO [Document Headers], full <=1200 survival.
    headerless = [
        {"label": f"Paper {i}", "text": (f"Abstract {i}: " + "clinical trial outcome data " * 40)[:1050]}
        for i in range(6)
    ]
    p_nohdr = format_rerank_choice_prompt(query, headerless)
    assert "[Document Headers]" not in p_nohdr
    assert "[...truncated...]" not in p_nohdr
    for i, c in enumerate(headerless):
        blk = _extract_option_block(p_nohdr, chr(ord("A") + i))
        assert f"Document: Paper {i}" in blk
        assert c["text"] in blk

    # Case C: Mixed 3 shared from Doc A + 1 singleton from Doc B -> D1 hoisted, Doc B stays inline.
    mixed = [
        _make_legalbench_chunk(doc_name="docA.txt", header_body="SHARED ALPHA HEADER", chunk_idx=0, passage_len=950),
        _make_legalbench_chunk(doc_name="docA.txt", header_body="SHARED ALPHA HEADER", chunk_idx=1, passage_len=950),
        _make_legalbench_chunk(doc_name="docA.txt", header_body="SHARED ALPHA HEADER", chunk_idx=2, passage_len=950),
        _make_legalbench_chunk(doc_name="docB.txt", header_body="SINGLETON BETA HEADER", chunk_idx=0, passage_len=950),
    ]
    p_mixed = format_rerank_choice_prompt(query, mixed)
    assert "[Document Headers]" in p_mixed
    hdr_blk = p_mixed.split("[Document Headers]\n", 1)[1].split("\n[/Document Headers]", 1)[0]
    assert "[D1]" in hdr_blk and "[D2]" not in hdr_blk
    assert _extract_option_block(p_mixed, "A").startswith("Document Ref: [D1]\n")
    assert _extract_option_block(p_mixed, "D").startswith("Document: docB.txt\nHeader: docB.txt — SINGLETON BETA HEADER\n")

    # Case D: Shared header across DIFFERENT labels preserves both distinct labels while deduping header once.
    diff_lbl_same_hdr = [
        {"label": "Exhibit A", "header": "MASTER SUPPLY AGREEMENT BOILERPLATE HEADER", "text": "Clause alpha text."},
        {"label": "Exhibit B", "header": "MASTER SUPPLY AGREEMENT BOILERPLATE HEADER", "text": "Clause beta text."},
    ]
    p_diff_lbl = format_rerank_choice_prompt(query, diff_lbl_same_hdr)
    assert p_diff_lbl.count("MASTER SUPPLY AGREEMENT BOILERPLATE HEADER") == 1
    assert "Document: Exhibit A (Header Ref: [D1])" in _extract_option_block(p_diff_lbl, "A")
    assert "Document: Exhibit B (Header Ref: [D1])" in _extract_option_block(p_diff_lbl, "B")

    # Case E: Same label with DIFFERENT section headers must NOT falsely collapse headers.
    same_lbl_diff_hdr = [
        {"label": "Lease 1", "header": "SECTION 1: RENT", "text": "Monthly rent is $5,000."},
        {"label": "Lease 1", "header": "SECTION 9: TERMINATION", "text": "Either party may terminate in 30 days."},
    ]
    p_diff_hdr = format_rerank_choice_prompt(query, same_lbl_diff_hdr)
    assert "[Document Headers]" not in p_diff_hdr
    assert "Header: SECTION 1: RENT" in _extract_option_block(p_diff_hdr, "A")
    assert "Header: SECTION 9: TERMINATION" in _extract_option_block(p_diff_hdr, "B")


def test_prev_next_shedding_strictly_before_passage_truncation_and_budget_overrides() -> None:
    """prev/next are shed strictly before passage truncation; explicit small max_cand_chars & passage_budget work."""
    # 1. Short passage (100 chars): plenty of slack -> Before & After preserved intact.
    short_c = _make_legalbench_chunk(
        doc_name="doc.txt", header_body="HDR", chunk_idx=0, passage_len=100, prev_len=80, next_len=80
    )
    fmt_short = _format_rerank_candidate_text(short_c, max_cand_chars=1200)
    assert short_c["text"] in fmt_short
    assert "Before: " in fmt_short and "After: " in fmt_short
    assert "[...truncated...]" not in fmt_short

    # 2. Medium passage (900 chars) with shared doc id: 100% passage survival + neighbors trimmed to remaining slack.
    mid_c = _make_legalbench_chunk(
        doc_name="doc.txt", header_body="HDR", chunk_idx=1, passage_len=900, prev_len=220, next_len=220
    )
    fmt_mid = _format_rerank_candidate_text(mid_c, max_cand_chars=1200, shared_doc_id="D1", shared_doc_has_label=True)
    assert mid_c["text"] in fmt_mid
    assert "[...truncated...]" not in fmt_mid
    assert "Before: " in fmt_mid and "After: " in fmt_mid
    assert len(fmt_mid) <= 1200

    # 3. Tight passage (1180 chars): slack < min useful stub -> neighbors cleanly dropped, zero stub noise, zero truncation.
    tight_c = _make_legalbench_chunk(
        doc_name="doc.txt", header_body="HDR", chunk_idx=2, passage_len=1180, prev_len=220, next_len=220
    )
    fmt_tight = _format_rerank_candidate_text(tight_c, max_cand_chars=1200, shared_doc_id="D1", shared_doc_has_label=True)
    assert tight_c["text"] in fmt_tight
    assert "[...truncated...]" not in fmt_tight
    assert "Before:" not in fmt_tight and "After:" not in fmt_tight

    # 4. Long passage (1500 chars) at max_cand_chars=1200: neighbors shed FIRST, passage gets full 1200 chars!
    long_c = _make_legalbench_chunk(
        doc_name="doc.txt", header_body="HDR", chunk_idx=3, passage_len=1500, prev_len=220, next_len=220
    )
    fmt_long = _format_rerank_candidate_text(long_c, max_cand_chars=1200, shared_doc_id="D1", shared_doc_has_label=True)
    assert "Before:" not in fmt_long and "After:" not in fmt_long
    assert "[...truncated...]" in fmt_long
    passage_lines = fmt_long.split("\n", 1)[1]
    assert passage_lines == truncate_balanced(long_c["text"], 1200)  # Full 1200-char budget preserved!

    # 5. Explicit small max_cand_chars=300 override still honored safely (sheds neighbors, caps passage to 300).
    c_pair = [
        _make_legalbench_chunk(doc_name="doc.txt", header_body="SHARED LONG HEADER " * 15, chunk_idx=0, passage_len=1000),
        _make_legalbench_chunk(doc_name="doc.txt", header_body="SHARED LONG HEADER " * 15, chunk_idx=1, passage_len=1000),
    ]
    p_small = format_rerank_choice_prompt("query", c_pair, max_cand_chars=300)
    blk_a = _extract_option_block(p_small, "A")
    assert "Before:" not in blk_a and "After:" not in blk_a
    assert "[...truncated...]" in blk_a
    # Block is "Document: D1\n" + 300-char truncated passage.
    body_a = blk_a.split("\n", 1)[1]
    assert body_a == truncate_balanced(c_pair[0]["text"], 300)

    # 6. Explicit passage_budget=1600 overrides default max_cand_chars=1200 so 1500-char passage survives 100%!
    p_1600 = format_rerank_choice_prompt("query", [long_c, short_c], max_cand_chars=1200, passage_budget=1600)
    blk_long = _extract_option_block(p_1600, "A")
    assert long_c["text"] in blk_long
    assert "[...truncated...]" not in blk_long

    # 7. max_cand_chars=0 (unlimited) keeps passage & neighbors untouched while still deduping shared headers.
    p_unlim = format_rerank_choice_prompt("query", c_pair, max_cand_chars=0)
    assert "[Document Headers]" in p_unlim
    assert "[...truncated...]" not in p_unlim
    assert "Before: " in _extract_option_block(p_unlim, "A")
    assert "After: " in _extract_option_block(p_unlim, "A")

    # 8. Invalid non-int / bool / negative / zero-passage budget values raise ValueError everywhere.
    for bad_cand in (-1, -100, True):
        with pytest.raises(ValueError, match="max_cand_chars"):
            format_rerank_choice_prompt("q", ["a", "b"], max_cand_chars=bad_cand)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_cand_chars"):
            _format_rerank_candidate_text("a", max_cand_chars=bad_cand)  # type: ignore[arg-type]
    for bad_q in (-1, -50, False):
        with pytest.raises(ValueError, match="max_query_chars"):
            format_rerank_choice_prompt("q", ["a", "b"], max_query_chars=bad_q)  # type: ignore[arg-type]
    for bad_pb in (0, -10, True):
        with pytest.raises(ValueError, match="passage_budget"):
            format_rerank_choice_prompt("q", ["a", "b"], passage_budget=bad_pb)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="passage_budget"):
            _format_rerank_candidate_text("a", max_cand_chars=1200, passage_budget=bad_pb)  # type: ignore[arg-type]
    scorer_val = GenRMScorer(logit_scorer=lambda *_a: [[0.5, 0.5]])
    with pytest.raises(ValueError, match="max_cand_chars"):
        scorer_val.rerank_passages_choice([], [], max_cand_chars=-5)
    with pytest.raises(ValueError, match="max_query_chars"):
        scorer_val.rerank_passages_choice([], [], max_query_chars=-5)
    with pytest.raises(ValueError, match="passage_budget"):
        scorer_val.rerank_passages_choice([], [], passage_budget=0)

    # 9. Plain string & mixed string/mapping candidates respect passage_budget and dedup mapping headers cleanly.
    long_str = "S" * 1400
    p_str = format_rerank_choice_prompt("q", [long_str, "short str"], max_cand_chars=500)
    assert "[Document Headers]" not in p_str
    assert _extract_option_block(p_str, "A") == truncate_balanced(long_str, 500)
    assert _extract_option_block(p_str, "B") == "short str"

    p_mixed_str = format_rerank_choice_prompt(
        "q",
        [
            "Plain string candidate",
            {"label": "DocX", "header": "SHARED MIXED HEADER", "text": "Chunk one."},
            {"label": "DocX", "header": "SHARED MIXED HEADER", "text": "Chunk two."},
        ],
    )
    assert "[Document Headers]" in p_mixed_str
    assert _extract_option_block(p_mixed_str, "A") == "Plain string candidate"
    assert _extract_option_block(p_mixed_str, "B") == "Document Ref: [D1]\nChunk one."
    assert _extract_option_block(p_mixed_str, "C") == "Document Ref: [D1]\nChunk two."


def test_uppercase_labels_rubric_prefix_order_and_pointwise_default_preserved() -> None:
    """Preserve uppercase A..H + None labels, prompt-first rubric prefix ordering, and pointwise default."""
    rubric = "Select the clause with explicit liability cap figures."
    cands = [
        _make_legalbench_chunk(doc_name="msa.txt", header_body="MASTER SERVICES AGREEMENT", chunk_idx=i, passage_len=400)
        for i in range(8)
    ]
    for k in range(2, 9):
        sub = cands[:k]
        p_none = format_rerank_choice_prompt("What is the liability cap?", sub, include_none=True, rubric=rubric)
        p_only = format_rerank_choice_prompt("What is the liability cap?", sub, include_none=False, rubric=rubric)

        assert p_none.startswith("[Reranking Rubric]\n")
        assert (
            p_none.index("[Reranking Rubric]")
            < p_none.index("[User Query]")
            < p_none.index("[Document Headers]")
            < p_none.index("[Option A]")
        )
        none_lbl = chr(ord("A") + k)
        assert none_lbl.isupper() and "C" <= none_lbl <= "I"
        assert f"[Option {none_lbl}]" in p_none
        assert f"or {none_lbl} for None)" in p_none
        assert f"[Option {none_lbl}]" not in p_only

    # Pointwise routing stays default until GPU verification passes fs-e6tn LegalBench Hit@1 gate.
    assert GenRMRerankFusion().genrm_mode == "pointwise"


def test_compute_choice_none_abstention_probs_logits_extreme_values_and_calibration() -> None:
    """Verify calibrated 1-pass P(None) helper across probabilities, raw logits, extreme floats, temp & Platt."""
    # 1. Exact probability mode (identity calibration).
    res_p = compute_choice_none_abstention([0.10, 0.30, 0.60], none_index=-1, abstain_none_tau=0.60)
    assert isinstance(res_p, GenRMNoGoldAbstention)
    assert res_p.none_prob == pytest.approx(0.60, abs=1e-12)
    assert res_p.none_vs_top1_prob == pytest.approx(0.60 / (0.60 + 0.30), abs=1e-12)
    assert res_p.none_log_odds == pytest.approx(math.log(0.60 / 0.40), abs=1e-12)
    assert res_p.top1_vs_none_margin == pytest.approx(-0.30, abs=1e-12)
    assert res_p.abstain is True
    assert res_p.abstain_reason == "high_none_prob"

    # Below threshold does not abstain.
    res_below = compute_choice_none_abstention([0.10, 0.30, 0.60], none_index=-1, abstain_none_tau=0.6001)
    assert res_below.abstain is False
    assert res_below.abstain_reason is None

    # 2. raw_logits=True treats values inside [0, 1] as logits (not probabilities!).
    res_l = compute_choice_none_abstention([0.2, 0.3, 0.5], none_index=-1, raw_logits=True)
    exp_vals = np.exp(np.array([0.2, 0.3, 0.5]))
    exp_probs = exp_vals / np.sum(exp_vals)
    assert res_l.none_prob == pytest.approx(float(exp_probs[2]), abs=1e-12)
    assert res_l.none_prob != pytest.approx(0.5, abs=1e-3)

    # 3. Extreme logits, +/-inf, NaN, and all-zero inputs are NaN-free and warning-free!
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ext_hi = compute_choice_none_abstention([1000.0, 999.0, 1005.0], raw_logits=True)
        ext_lo = compute_choice_none_abstention([-10000.0, -10001.0, -9995.0], raw_logits=True)
        ext_huge = compute_choice_none_abstention([1e308, -1e308, 0.0], raw_logits=True)
        ext_huge_t = compute_choice_none_abstention([1e308, -1e308, 0.0], raw_logits=True, temperature=0.1)
        ext_pos_inf = compute_choice_none_abstention([1.0, 2.0, float("inf")], raw_logits=True)
        ext_neg_inf = compute_choice_none_abstention([float("-inf"), float("-inf"), float("-inf")], raw_logits=True)
        ext_all_nan = compute_choice_none_abstention([float("nan"), float("nan"), float("nan")], raw_logits=True)
        ext_part_nan = compute_choice_none_abstention([1.0, float("nan"), 3.0], raw_logits=True)
        ext_zeros = compute_choice_none_abstention([0.0, 0.0, 0.0], raw_logits=False, temperature=2.0)

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == []
    assert ext_hi.none_prob == pytest.approx(ext_lo.none_prob, abs=1e-12)
    assert ext_hi.none_prob > 0.99
    assert ext_huge.none_prob == pytest.approx(0.0, abs=1e-12)
    assert ext_huge_t.none_prob == pytest.approx(0.0, abs=1e-12)
    assert ext_pos_inf.none_prob == pytest.approx(1.0, abs=1e-12)
    assert ext_neg_inf.none_prob == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert ext_all_nan.none_prob == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert ext_part_nan.none_prob == pytest.approx(1.0 / (1.0 + math.exp(-2.0)), abs=1e-12)
    assert ext_zeros.none_prob == pytest.approx(1.0 / 3.0, abs=1e-12)
    for item in (ext_hi, ext_lo, ext_huge, ext_huge_t, ext_pos_inf, ext_neg_inf, ext_all_nan, ext_part_nan, ext_zeros):
        assert math.isfinite(item.none_prob) and 0.0 <= item.none_prob <= 1.0
        assert math.isfinite(item.none_vs_top1_prob) and 0.0 <= item.none_vs_top1_prob <= 1.0
        assert math.isfinite(item.none_log_odds)
        assert math.isfinite(item.top1_vs_none_margin)

    # 4. Temperature scaling on probabilities preserves exact 0.0 entries and scales sharpness monotonically.
    t_sharp = compute_choice_none_abstention([0.0, 0.4, 0.6], temperature=0.5)
    t_flat = compute_choice_none_abstention([0.0, 0.4, 0.6], temperature=2.0)
    assert t_sharp.none_prob == pytest.approx(0.36 / (0.16 + 0.36), abs=1e-12)
    assert t_flat.none_prob == pytest.approx(math.sqrt(0.6) / (math.sqrt(0.4) + math.sqrt(0.6)), abs=1e-12)
    assert t_sharp.none_prob > 0.60 > t_flat.none_prob

    # 5. Platt log-odds calibration shifts decision cleanly.
    raw_lo = math.log(0.40 / 0.60)
    cal = compute_choice_none_abstention(
        [0.35, 0.25, 0.40], platt_a=1.5, platt_b=1.0, abstain_none_tau=0.55
    )
    expected_lo = 1.5 * raw_lo + 1.0
    expected_p = 1.0 / (1.0 + math.exp(-expected_lo))
    assert cal.none_log_odds == pytest.approx(expected_lo, abs=1e-12)
    assert cal.none_prob == pytest.approx(expected_p, abs=1e-12)
    assert cal.abstain is (expected_p >= 0.55)


def test_compute_choice_none_abstention_two_order_symmetry_and_fail_closed_validation() -> None:
    """Verify exact two-order symmetry (even under shifted logits & non-last none_index) and fail-closed guards."""
    # 1. Exact symmetry under (fwd, rev) <-> (rev, fwd) with different additive logit offsets!
    fwd_logits = [2.2, 0.4, -0.8, 1.3]  # candidates A, B, C + None at index -1
    rev_logits = [-100.5, -99.8, -97.6, -98.7]  # candidates C, B, A + None at index -1 (shifted by -100!)
    a1 = compute_choice_none_abstention(
        fwd_logits,
        reverse_choice_values=rev_logits,
        raw_logits=True,
        temperature=1.25,
        platt_a=0.9,
        platt_b=0.15,
        abstain_none_tau=0.30,
    )
    a2 = compute_choice_none_abstention(
        rev_logits,
        reverse_choice_values=fwd_logits,
        raw_logits=True,
        temperature=1.25,
        platt_a=0.9,
        platt_b=0.15,
        abstain_none_tau=0.30,
    )
    assert a1 == a2

    # 2. Non-last none_index=0 symmetry works identically.
    fwd_idx0 = [1.3, 2.2, 0.4, -0.8]
    rev_idx0 = [-98.7, -100.5, -99.8, -97.6]
    b1 = compute_choice_none_abstention(
        fwd_idx0, reverse_choice_values=rev_idx0, none_index=0, raw_logits=True, temperature=1.25, platt_a=0.9, platt_b=0.15, abstain_none_tau=0.30
    )
    assert b1 == a1

    # 3. Fail-closed on missing null anchor & invalid arguments.
    with pytest.raises(ValueError, match="none_index cannot be None"):
        compute_choice_none_abstention([0.7, 0.3], none_index=None)
    with pytest.raises(ValueError, match="no null-anchor option"):
        compute_choice_none_abstention(
            GenRMChoiceRerankResult(scores=[0.6, 0.4], ranked_indices=[0, 1], none_prob=None)
        )
    with pytest.raises(ValueError, match="out of bounds"):
        compute_choice_none_abstention([0.2, 0.3, 0.5], none_index=3)
    with pytest.raises(ValueError, match="none_index must be -1"):
        compute_choice_none_abstention(
            GenRMChoiceRerankResult(scores=[0.6, 0.2], ranked_indices=[0, 1], none_prob=0.2),
            none_index=0,
        )
    with pytest.raises(ValueError, match="raw_logits=True"):
        compute_choice_none_abstention(
            GenRMChoiceRerankResult(scores=[0.6, 0.2], ranked_indices=[0, 1], none_prob=0.2),
            raw_logits=True,
        )
    with pytest.raises(ValueError, match="shape"):
        compute_choice_none_abstention([0.2, 0.3, 0.5], reverse_choice_values=[0.5, 0.5])
    with pytest.raises(ValueError, match=">= 2"):
        compute_choice_none_abstention([1.0])
    for bad_tau in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="abstain_none_tau"):
            compute_choice_none_abstention([0.4, 0.6], abstain_none_tau=bad_tau)  # type: ignore[arg-type]
    for bad_t in (0.0, -1.0, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="temperature"):
            compute_choice_none_abstention([0.4, 0.6], temperature=bad_t)  # type: ignore[arg-type]


def test_rerank_passages_choice_calibrated_abstain_two_order_and_edge_cases() -> None:
    """End-to-end CPU check of rerank_passages_choice with abstain_none_tau, two_order, k=0/1, duplicates, unicode."""
    captured_prompts: list[str] = []

    def _mock_scorer(prompts, _sys, _suf, option_variants):
        captured_prompts.extend(prompts)
        n_opts = len(option_variants)
        # Return deterministic probability rows:
        # Query 0 (k=2, two_order): fwd none=0.70, rev none=0.50 -> avg none=0.60 (abstains at tau=0.55)
        # Query 1 (k=2, two_order): fwd none=0.10, rev none=0.20 -> avg none=0.15 (answers at tau=0.55)
        assert n_opts == 3
        assert len(prompts) == 4
        return [
            [0.20, 0.10, 0.70],
            [0.25, 0.25, 0.50],
            [0.75, 0.15, 0.10],
            [0.10, 0.70, 0.20],
        ]

    scorer = GenRMScorer(logit_scorer=_mock_scorer)

    # Mix k=0, k=1, k=2 (duplicate identical passages + unicode/whitespace headers + missing metadata).
    dup_passage = "Exact duplicated indemnification clause wording for testing."
    queries = ["q_empty", "q_solo", "q_nogold", "q_gold"]
    cand_lists = [
        [],
        [{"text": "Solo passage"}],
        [
            {"label": "Café — NDA", "header": "  Agreement\n\tTitle — Café  ", "text": dup_passage},
            {"label": "Café — NDA", "header": "Agreement Title — Café", "text": dup_passage},
        ],
        [
            {"definition": "Primary definition only", "header": "   \t\n  ", "prev_text": None, "next_text": None},
            {},  # Missing all metadata keys!
        ],
    ]

    res = scorer.rerank_passages_choice(
        queries,
        cand_lists,
        include_none=True,
        two_order=True,
        abstain_none_tau=0.55,
        none_platt_a=1.0,
        none_platt_b=0.0,
    )
    assert len(res) == 4

    # k=0: always abstains when abstain_none_tau is active!
    assert res[0].scores == []
    assert res[0].none_prob == 1.0
    assert res[0].calibrated_none_prob == 1.0
    assert res[0].abstain is True
    assert res[0].abstain_reason == "high_none_prob"

    # Even with extreme negative Platt bias, k=0 (no candidates) still abstains!
    res_empty_extreme = scorer.rerank_passages_choice(
        ["q_empty"], [[]], include_none=True, abstain_none_tau=0.50, none_platt_b=-100.0
    )[0]
    assert res_empty_extreme.abstain is True
    assert res_empty_extreme.calibrated_none_prob == 1.0

    # k=1: none_prob=0.0 -> does not abstain at tau=0.55.
    assert res[1].scores == [1.0]
    assert res[1].none_prob == 0.0
    assert res[1].calibrated_none_prob == 0.0
    assert res[1].abstain is False
    assert res[1].abstain_reason is None

    # k=2 Query 2 (No-Gold): avg none_prob = 0.60 >= 0.55 -> abstains!
    assert res[2].none_prob == pytest.approx(0.60, abs=1e-12)
    assert res[2].calibrated_none_prob == pytest.approx(0.60, abs=1e-12)
    assert sum(res[2].scores) + float(res[2].none_prob) == pytest.approx(1.0, abs=1e-12)
    assert res[2].abstain is True
    assert res[2].abstain_reason == "high_none_prob"
    assert res[2].none_log_odds == pytest.approx(math.log(0.60 / 0.40), abs=1e-12)

    # k=2 Query 3 (Gold): avg none_prob = 0.15 < 0.55 -> answers!
    assert res[3].none_prob == pytest.approx(0.15, abs=1e-12)
    assert res[3].calibrated_none_prob == pytest.approx(0.15, abs=1e-12)
    assert sum(res[3].scores) + float(res[3].none_prob) == pytest.approx(1.0, abs=1e-12)
    assert res[3].abstain is False
    assert res[3].abstain_reason is None
    assert res[3].fwd_rev_top1_agree is True

    # Verify unicode/whitespace-variant header deduped cleanly on Query 2, and missing metadata handled on Query 3!
    p_q2_fwd = captured_prompts[0]
    assert "[Document Headers]\n[D1] Café — NDA: Agreement Title — Café\n[/Document Headers]" in p_q2_fwd
    assert _extract_option_block(p_q2_fwd, "A") == f"Document Ref: [D1]\n{dup_passage}"
    assert _extract_option_block(p_q2_fwd, "B") == f"Document Ref: [D1]\n{dup_passage}"
    p_q3_fwd = captured_prompts[2]
    assert "[Document Headers]" not in p_q3_fwd
    assert _extract_option_block(p_q3_fwd, "A") == "Primary definition only"
    assert _extract_option_block(p_q3_fwd, "B") == "(empty candidate)"

    # Round-trip GenRMChoiceRerankResult through compute_choice_none_abstention helper.
    rt = compute_choice_none_abstention(res[2], abstain_none_tau=0.55)
    assert rt.none_prob == pytest.approx(0.60, abs=1e-12)
    assert rt.abstain is True
    rt_empty = compute_choice_none_abstention(res[0], abstain_none_tau=0.55)
    assert rt_empty.none_prob == pytest.approx(1.0, abs=1e-12)
    assert rt_empty.abstain is True

    # Platt calibration on rerank_passages_choice preserves raw simplex sum(scores) + none_prob == 1.0!
    res_cal = scorer.rerank_passages_choice(
        ["q_nogold", "q_gold"],
        cand_lists[2:],
        include_none=True,
        two_order=True,
        abstain_none_tau=0.50,
        none_platt_a=1.0,
        none_platt_b=2.0,  # Pushes q_gold logit(0.15) = -1.7346 -> +0.2654 -> sigmoid ~0.566 >= 0.50!
    )
    assert sum(res_cal[1].scores) + float(res_cal[1].none_prob) == pytest.approx(1.0, abs=1e-12)
    assert res_cal[1].none_prob == pytest.approx(0.15, abs=1e-12)
    assert float(res_cal[1].calibrated_none_prob) > 0.55
    assert res_cal[1].abstain is True

    # Fail-closed validation: abstain_none_tau with include_none=False raises ValueError even on empty batch.
    with pytest.raises(ValueError, match="include_none=True"):
        scorer.rerank_passages_choice([], [], include_none=False, abstain_none_tau=0.5)
    with pytest.raises(ValueError, match="abstain_none_tau"):
        scorer.rerank_passages_choice([], [], include_none=True, abstain_none_tau=1.5)


def test_header_prefix_of_passage_and_whitespace_only_headers() -> None:
    """Headers already matching the passage prefix are not duplicated inline; whitespace-only headers are ignored."""
    shared_hdr = "SECTION 4: CONFIDENTIALITY OBLIGATIONS OF RECIPIENT"
    # Only 2 chunks and chunk 0's passage already starts with header -> only 1 chunk needs Header -> stays inline!
    cands_two = [
        {"label": "NDA.txt", "header": shared_hdr, "text": f"{shared_hdr}. Recipient agrees to maintain secrecy."},
        {"label": "NDA.txt", "header": shared_hdr, "text": "Exceptions include publicly available materials."},
    ]
    p_two = format_rerank_choice_prompt("Confidentiality exceptions?", cands_two)
    assert "[Document Headers]" not in p_two
    assert "Header:" not in _extract_option_block(p_two, "A")
    assert f"Header: {shared_hdr}" in _extract_option_block(p_two, "B")

    # 3 chunks where 2 need the header -> hoisted once to [Document Headers], all 3 link cleanly to Document Ref: [D1]!
    cands_three = cands_two + [
        {"label": "NDA.txt", "header": shared_hdr, "text": "Survival period is five years after termination."}
    ]
    p_three = format_rerank_choice_prompt("Confidentiality survival?", cands_three)
    assert "[Document Headers]" in p_three
    assert f"[D1] NDA.txt: {shared_hdr}" in p_three
    for lbl in ("A", "B", "C"):
        blk = _extract_option_block(p_three, lbl)
        assert blk.startswith("Document Ref: [D1]\n")
        assert "Header:" not in blk

    # Long header (>220 chars) differing only in extra whitespace/newlines still deduplicates cleanly!
    long_base = "AGREEMENT HEADER " + "clause " * 40
    long_ws_variant = "AGREEMENT   HEADER\n\t" + "clause   " * 40
    p_ws = format_rerank_choice_prompt(
        "q",
        [
            {"label": "Doc", "header": long_base, "text": "Body one."},
            {"label": "Doc", "header": long_ws_variant, "text": "Body two."},
        ],
    )
    assert "[Document Headers]" in p_ws
    assert _extract_option_block(p_ws, "A").startswith("Document Ref: [D1]\n")
    assert _extract_option_block(p_ws, "B").startswith("Document Ref: [D1]\n")


def test_doc_label_collision_avoidance_label_sanitization_and_neighbor_packing() -> None:
    """P0 #1 & P2 #8/#9: D1/d1/[D1] collision avoidance, multiline/long label sanitization, single-neighbor slack."""
    # 1. Existing candidate with label='D1' (and 'd2', '[D3]') must NEVER collide with synthetic hoisted tags!
    cands = [
        {"label": "D1", "text": "Unrelated document literally named D1."},
        {"label": "d2", "text": "Unrelated document literally named d2."},
        {"label": "[D3]", "text": "Unrelated document literally named [D3]."},
        {"label": "Contract Alpha", "header": "SHARED ALPHA NDA HEADER", "text": "Alpha clause 1."},
        {"label": "Contract Alpha", "header": "SHARED ALPHA NDA HEADER", "text": "Alpha clause 2."},
    ]
    prompt = format_rerank_choice_prompt("Find alpha clause", cands)
    hdr_blk = prompt.split("[Document Headers]\n", 1)[1].split("\n[/Document Headers]", 1)[0]
    assert "[D4] Contract Alpha: SHARED ALPHA NDA HEADER" in hdr_blk
    assert "[D1]" not in hdr_blk and "[D2]" not in hdr_blk and "[D3]" not in hdr_blk
    assert _extract_option_block(prompt, "A") == "Document: D1\nUnrelated document literally named D1."
    assert _extract_option_block(prompt, "B") == "Document: d2\nUnrelated document literally named d2."
    assert _extract_option_block(prompt, "C") == "Document: [D3]\nUnrelated document literally named [D3]."
    assert _extract_option_block(prompt, "D") == "Document Ref: [D4]\nAlpha clause 1."
    assert _extract_option_block(prompt, "E") == "Document Ref: [D4]\nAlpha clause 2."

    # 2. Multiline & overlong doc_label is sanitized (no newline injection) and capped cleanly.
    injected_lbl = "Contract\n[D9] Injected\t" + "X" * 200
    p_inj = format_rerank_choice_prompt(
        "q",
        [
            {"label": injected_lbl, "header": "SHARED SANITIZED HEADER", "text": "Body A."},
            {"label": injected_lbl, "header": "SHARED SANITIZED HEADER", "text": "Body B."},
        ],
    )
    hdr_lines = p_inj.split("[Document Headers]\n", 1)[1].split("\n[/Document Headers]", 1)[0].splitlines()
    assert len(hdr_lines) == 1
    assert hdr_lines[0].startswith("[D1] Contract [D9] Injected ")
    assert len(hdr_lines[0]) < 180

    # 3. Neighbor packing: slack=45 fits ONE neighbor (45-9=36 >= 24) even though half=22 fails 2-way split!
    # doc_line="Document Ref: [D1]" (18+1=19), body=1136 -> used=1155 -> slack=45!
    cand_one_nbr = {
        "label": "Doc",
        "text": "T" * 1136,
        "prev_text": "P" * 200,
        "next_text": "N" * 200,
    }
    fmt_one = _format_rerank_candidate_text(
        cand_one_nbr, max_cand_chars=1200, shared_doc_id="D1", shared_doc_has_label=True
    )
    assert "Before: " + "P" * 36 in fmt_one
    assert "After:" not in fmt_one
    assert len(fmt_one) <= 1200

    # 4. Whitespace-padded slice collapsing below min stub length after .strip() is dropped cleanly (gives slack to next!).
    cand_ws_prev = {
        "label": "Doc",
        "text": "T" * 1136,
        "prev_text": "P" * 150 + " " * 33 + "stub",  # last 36 chars = " " * 32 + "stub" -> .strip() len=4 < 24!
        "next_text": "N" * 200,
    }
    fmt_ws_prev = _format_rerank_candidate_text(
        cand_ws_prev, max_cand_chars=1200, shared_doc_id="D1", shared_doc_has_label=True
    )
    assert "Before:" not in fmt_ws_prev
    assert "After: " + "N" * 37 in fmt_ws_prev
    assert len(fmt_ws_prev) <= 1200


def test_ieee754_drift_joint_two_order_mode_non_vacuous_reversal_and_calibration_edge_cases() -> None:
    """P0 #2, P1 #4, P1 #7, P2 #8: IEEE drift, joint log/prob mode, non-vacuous reversal, k=0 parity, single-order & temp."""
    # 1. Non-vacuous two-order reversal check (pure Slot-A position bias):
    # fwd=[0.7, 0.1, 0.1, 0.1] and rev=[0.7, 0.1, 0.1, 0.1] (same raw vector!).
    # Un-reversed rev candidates are [0.1, 0.1, 0.7] -> avg=[0.4, 0.1, 0.4], p_top1=0.4, none=0.1!
    # Without reversed(...), p_top1 would falsely be 0.7 and margin +0.6!
    pos_bias = compute_choice_none_abstention(
        [0.7, 0.1, 0.1, 0.1], reverse_choice_values=[0.7, 0.1, 0.1, 0.1], none_index=-1
    )
    assert pos_bias.none_prob == pytest.approx(0.1, abs=1e-12)
    assert pos_bias.top1_vs_none_margin == pytest.approx(0.3, abs=1e-12)
    assert pos_bias.none_vs_top1_prob == pytest.approx(0.1 / 0.5, abs=1e-12)

    # 2. IEEE-754 boundary drift stays in probability space (NEVER triggers softmax!).
    assert _normalize_choice_probs([1.0 + 2e-16, 0.0, 0.0], 3) == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)
    assert _normalize_choice_probs([-1e-16, 0.2, 0.8], 3) == pytest.approx([0.0, 0.2, 0.8], abs=1e-12)
    drift_hi = compute_choice_none_abstention([1.0 + 2e-16, 0.0, 0.0], temperature=1.0)
    drift_hi_t = compute_choice_none_abstention([1.0 + 2e-16, 0.0, 0.0], temperature=2.0)
    drift_lo = compute_choice_none_abstention([-1e-16, 0.2, 0.8], temperature=1.0)
    drift_lo_t = compute_choice_none_abstention([-1e-16, 0.2, 0.8], temperature=2.0)
    assert drift_hi.none_prob == pytest.approx(0.0, abs=1e-12)
    assert drift_hi_t.none_prob == pytest.approx(0.0, abs=1e-12)
    assert drift_lo.none_prob == pytest.approx(0.8, abs=1e-12)
    assert drift_lo_t.none_prob == pytest.approx(math.sqrt(0.8) / (math.sqrt(0.2) + math.sqrt(0.8)), abs=1e-12)

    # Strict probability mode on GenRMChoiceRerankResult: tolerates tiny drift, rejects real out-of-range values!
    res_drift = GenRMChoiceRerankResult(scores=[1.0 + 2e-16, -1e-16], ranked_indices=[0, 1], none_prob=0.0)
    assert compute_choice_none_abstention(res_drift).none_prob == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match=r"scores\[0\]"):
        compute_choice_none_abstention(
            GenRMChoiceRerankResult(scores=[2.5, 0.1], ranked_indices=[0, 1], none_prob=0.2)
        )
    with pytest.raises(ValueError, match="none_prob"):
        compute_choice_none_abstention(
            GenRMChoiceRerankResult(scores=[0.4, 0.4], ranked_indices=[0, 1], none_prob=-0.2)
        )
    with pytest.raises(ValueError, match="reverse_choice_values"):
        compute_choice_none_abstention(res_drift, reverse_choice_values=[0.5, 0.5, 0.0])

    # 3. Joint two-order is_log_space resolution: fwd in [0,1] + rev with >1.0 must BOTH use softmax!
    fwd_in_unit = [0.2, 0.3, 0.5]
    rev_outside = [1.5, 0.2, 0.1]
    joint_auto = compute_choice_none_abstention(fwd_in_unit, reverse_choice_values=rev_outside)
    joint_explicit = compute_choice_none_abstention(
        fwd_in_unit, reverse_choice_values=rev_outside, raw_logits=True
    )
    joint_swapped = compute_choice_none_abstention(rev_outside, reverse_choice_values=fwd_in_unit)
    assert joint_auto == joint_explicit
    assert joint_auto == joint_swapped

    # 4. k == 0 Platt round-trip parity between rerank_passages_choice and compute_choice_none_abstention!
    scorer_1ord = GenRMScorer(logit_scorer=lambda prompts, *_a: [[0.10, 0.30, 0.60] for _ in prompts])
    r_empty = scorer_1ord.rerank_passages_choice(
        ["q_empty"], [[]], include_none=True, abstain_none_tau=0.50, none_platt_b=-100.0
    )[0]
    rt_empty = compute_choice_none_abstention(r_empty, abstain_none_tau=0.50, platt_b=-100.0)
    assert rt_empty.none_prob == r_empty.calibrated_none_prob == 1.0
    assert rt_empty.abstain is r_empty.abstain is True
    assert rt_empty.abstain_reason == r_empty.abstain_reason == "high_none_prob"
    assert rt_empty.none_log_odds == pytest.approx(float(r_empty.none_log_odds), abs=1e-12)

    # 5. Single-order (two_order=False) rerank_passages_choice with abstain_none_tau AND none_temperature != 1.0!
    r_single_flat = scorer_1ord.rerank_passages_choice(
        ["q1"],
        [["cand_a", "cand_b"]],
        include_none=True,
        two_order=False,
        abstain_none_tau=0.55,
        none_temperature=2.0,
    )[0]
    expected_t2 = compute_choice_none_abstention([0.10, 0.30, 0.60], temperature=2.0, abstain_none_tau=0.55)
    assert r_single_flat.fwd_rev_top1_agree is None
    assert r_single_flat.none_prob == pytest.approx(0.60, abs=1e-12)  # raw simplex preserved!
    assert sum(r_single_flat.scores) + float(r_single_flat.none_prob) == pytest.approx(1.0, abs=1e-12)
    assert r_single_flat.calibrated_none_prob == pytest.approx(expected_t2.none_prob, abs=1e-12)
    assert float(r_single_flat.calibrated_none_prob) < 0.55
    assert r_single_flat.abstain is False
    assert r_single_flat.abstain_reason is None

    r_single_sharp = scorer_1ord.rerank_passages_choice(
        ["q1"],
        [["cand_a", "cand_b"]],
        include_none=True,
        two_order=False,
        abstain_none_tau=0.55,
        none_temperature=0.5,
    )[0]
    assert float(r_single_sharp.calibrated_none_prob) > 0.70
    assert r_single_sharp.abstain is True
    assert r_single_sharp.abstain_reason == "high_none_prob"

    # 6. Extreme finite Platt params keep none_log_odds finite and warning-free.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ext_platt_1 = compute_choice_none_abstention([0.1, 0.1, 0.8], platt_a=1e308, platt_b=0.0)
        ext_platt_2 = compute_choice_none_abstention([0.1, 0.1, 0.8], platt_a=1e308, platt_b=-1e308)
        ext_platt_3 = compute_choice_none_abstention([0.1, 0.8, 0.1], platt_a=1e308, platt_b=0.0)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    for item in (ext_platt_1, ext_platt_2, ext_platt_3):
        assert math.isfinite(item.none_log_odds)
        assert math.isfinite(item.none_prob) and 0.0 <= item.none_prob <= 1.0
    assert ext_platt_1.none_prob == pytest.approx(1.0, abs=1e-12)
    assert ext_platt_3.none_prob == pytest.approx(0.0, abs=1e-12)
