"""Pure-CPU unit and regression tests for 1-pass listwise GenRM choice reranking (fs-eh4q)."""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_decision_models
from fast_decision_models import (
    GenRMChoiceRerankResult,
    GenRMScorer,
    RERANK_CHOICE_GENRM_SYSTEM,
    format_rerank_choice_prompt,
)
from fast_decision_models.genrm import _rerank_choice_labels
from fast_shared.hybrid_retrieval import (
    BM25Index,
    DEFAULT_GENRM_CHOICE_RERANK_SYSTEM,
    DEFAULT_GENRM_RERANK_SYSTEM,
    GenRMRerankFusion,
    HybridRetrievalPipeline,
)
from fast_shared.retrieval_index import CompactRetrievalIndex


def _make_choice_fake_engine(*, exact_int8_gdn: bool = False, seed: int = 101) -> Any:
    """Build a deterministic CPU-only FakeHybridCausalModel engine supporting A..I option tokens."""
    from test_genrm_prefix_tree_cpu import _make_fake_engine

    eng = _make_fake_engine(kv_i8="q4_quarot", exact_int8_gdn=exact_int8_gdn, seed=seed)
    # Register deterministic single-token IDs for uppercase A..I (+ leading space variants).
    for idx in range(9):
        lbl = chr(ord("A") + idx)
        eng.tokenizer._fixed[lbl] = [30 + 2 * idx]
        eng.tokenizer._fixed[f" {lbl}"] = [31 + 2 * idx]
    return eng


def test_exports_and_uppercase_label_formatting_prompt_first_prefix() -> None:
    assert fast_decision_models.GenRMChoiceRerankResult is GenRMChoiceRerankResult
    assert fast_decision_models.RERANK_CHOICE_GENRM_SYSTEM is RERANK_CHOICE_GENRM_SYSTEM
    assert fast_decision_models.format_rerank_choice_prompt is format_rerank_choice_prompt

    for k in (2, 4, 8):
        cand_labels, none_lbl = _rerank_choice_labels(k, include_none=True)
        assert cand_labels == tuple(chr(ord("A") + i) for i in range(k))
        assert none_lbl == chr(ord("A") + k)
        assert all(len(ch) == 1 and "A" <= ch <= "I" and ch.isupper() for ch in (*cand_labels, none_lbl))

        cand_only, none_off = _rerank_choice_labels(k, include_none=False)
        assert cand_only == cand_labels
        assert none_off is None

    # Prompt-first layout places shared rubric strictly BEFORE varying query and candidates,
    # while preserving headers and neighbor context on mapping candidates (Dead-End #17).
    rubric = "Prioritize direct numerical table evidence and exact legal clause citations."
    cands = [
        {
            "label": "Contract Alpha",
            "header": "SECTION 9: TERMINATION FOR CONVENIENCE",
            "prev_text": "Preceding renewal paragraph.",
            "text": "Either party may terminate upon 30 days prior written notice.",
            "next_text": "Surviving confidentiality obligations follow.",
        },
        "Plain OCR page with revenue table: FY2025 total = $42.7M.",
    ]
    p_with_none = format_rerank_choice_prompt(
        "What is the termination notice period?",
        cands,
        include_none=True,
        rubric=rubric,
    )
    assert p_with_none.startswith("[Reranking Rubric]\n")
    idx_rubric = p_with_none.index(rubric)
    idx_query = p_with_none.index("[User Query]")
    idx_opt_a = p_with_none.index("[Option A]")
    idx_opt_b = p_with_none.index("[Option B]")
    idx_opt_c = p_with_none.index("[Option C]")
    assert idx_rubric < idx_query < idx_opt_a < idx_opt_b < idx_opt_c
    assert "Document: Contract Alpha" in p_with_none
    assert "Header: SECTION 9: TERMINATION FOR CONVENIENCE" in p_with_none
    assert "Before: Preceding renewal paragraph." in p_with_none
    assert "After: Surviving confidentiality obligations follow." in p_with_none
    assert "None of the candidates adequately answers the query." in p_with_none
    assert "(A, B, or C for None)" in p_with_none

    p_no_none = format_rerank_choice_prompt(
        "What is the termination notice period?",
        cands,
        include_none=False,
        rubric=rubric,
    )
    assert "[Option C]" not in p_no_none
    assert "None of the candidates" not in p_no_none
    assert "(A or B)" in p_no_none

    # Bounds enforcement for format_rerank_choice_prompt (strictly 2..8 candidates).
    for bad_k in (0, 1, 9):
        with pytest.raises(ValueError, match=r"\[2, 8\]"):
            format_rerank_choice_prompt("q", [f"c{i}" for i in range(bad_k)])
    with pytest.raises(ValueError, match="not str/bytes"):
        format_rerank_choice_prompt("q", "not_a_list")  # type: ignore[arg-type]


def test_two_order_reverse_remapping_averaging_and_top1_agree() -> None:
    calls: list[tuple[list[str], str | None, str, list[list[str]]]] = []

    def _mock_logit_scorer(prompts, system_prompt, verdict_suffix, option_variants):
        calls.append((list(prompts), system_prompt, verdict_suffix, [list(v) for v in option_variants]))
        # 2 queries * 2 orders = 4 prompts, K=4 + None (5 options: A, B, C, D, E).
        assert len(prompts) == 4
        return [
            # Query 0 fwd [c0, c1, c2, c3]: top1 is idx 2 (Option C = 0.60), none=0.10
            [0.10, 0.15, 0.60, 0.05, 0.10],
            # Query 0 rev [c3, c2, c1, c0]: orig c2 is at Option B (pos 1) -> 0.50; orig c0 at D (pos 3) -> 0.06; none=0.20
            [0.14, 0.50, 0.10, 0.06, 0.20],
            # Query 1 fwd [c0, c1, c2, c3]: top1 is idx 0 (Option A = 0.55), idx 3 = 0.25, none=0.05
            [0.55, 0.10, 0.05, 0.25, 0.05],
            # Query 1 rev [c3, c2, c1, c0]: position bias picks Option A (which is orig c3 = 0.65!), orig c0 at D = 0.15, none=0.10
            [0.65, 0.05, 0.05, 0.15, 0.10],
        ]

    scorer = GenRMScorer(logit_scorer=_mock_logit_scorer)
    queries = ["Query zero", "Query one"]
    cands = [
        ["q0_c0", "q0_c1", "q0_c2", "q0_c3"],
        ["q1_c0", "q1_c1", "q1_c2", "q1_c3"],
    ]
    res = scorer.rerank_passages_choice(queries, cands, include_none=True, two_order=True)

    # Single combined batched call with 2 * N prompts and strictly uppercase A..E labels.
    assert len(calls) == 1
    sent_prompts, sent_sys, sent_suffix, sent_vars = calls[0]
    assert sent_sys == RERANK_CHOICE_GENRM_SYSTEM
    assert sent_suffix == "Answer:"
    assert sent_vars == [[" A", "A"], [" B", "B"], [" C", "C"], [" D", "D"], [" E", "E"]]

    # Verify reversed prompt actually flipped candidate ordering.
    assert "[Option A]\nq0_c0\n[/Option A]" in sent_prompts[0]
    assert "[Option D]\nq0_c3\n[/Option D]" in sent_prompts[0]
    assert "[Option A]\nq0_c3\n[/Option A]" in sent_prompts[1]
    assert "[Option D]\nq0_c0\n[/Option D]" in sent_prompts[1]

    assert len(res) == 2

    # Query 0:
    # fwd = [0.10, 0.15, 0.60, 0.05], rev_unflipped = [0.06, 0.10, 0.50, 0.14]
    # avg = [0.08, 0.125, 0.55, 0.095], none = 0.15; sum = 1.0; both orders agree on idx 2!
    r0 = res[0]
    assert isinstance(r0, GenRMChoiceRerankResult)
    assert np.allclose(r0.scores, [0.08, 0.125, 0.55, 0.095], atol=1e-12)
    assert r0.none_prob == pytest.approx(0.15, abs=1e-12)
    assert sum(r0.scores) + float(r0.none_prob) == pytest.approx(1.0, abs=1e-12)
    assert r0.ranked_indices == [2, 1, 3, 0]
    assert r0.fwd_rev_top1_agree is True

    # Query 1:
    # fwd = [0.55, 0.10, 0.05, 0.25] (top1=0), rev_unflipped = [0.15, 0.05, 0.05, 0.65] (top1=3)
    # avg = [0.35, 0.075, 0.05, 0.45], none = 0.075; fwd/rev disagree -> False; avg top1 = idx 3!
    r1 = res[1]
    assert np.allclose(r1.scores, [0.35, 0.075, 0.05, 0.45], atol=1e-12)
    assert r1.none_prob == pytest.approx(0.075, abs=1e-12)
    assert sum(r1.scores) + float(r1.none_prob) == pytest.approx(1.0, abs=1e-12)
    assert r1.ranked_indices == [3, 0, 1, 2]
    assert r1.fwd_rev_top1_agree is False


def test_variable_k_include_none_toggle_and_edge_inputs() -> None:
    seen_option_counts: list[int] = []

    def _mock_var_k(prompts, _sys, _suf, option_variants):
        n_opts = len(option_variants)
        seen_option_counts.append(n_opts)
        # Return raw logits (negative & >1) to test log-space normalization too.
        rows = []
        for idx, _p in enumerate(prompts):
            logits = [-2.0] * n_opts
            logits[min(idx % (n_opts - 1 if n_opts > 2 else n_opts), n_opts - 1)] = 3.0
            rows.append(logits)
        return rows

    scorer = GenRMScorer(logit_scorer=_mock_var_k, logit_scorer_returns_logits=True)

    # Empty batch returns empty list without calling scorer.
    assert scorer.rerank_passages_choice([], []) == []
    assert seen_option_counts == []

    # Mixed K in {0, 1, 2, 4, 8} with include_none=True -> groups K=2 (3 opts), K=4 (5 opts), K=8 (9 opts).
    queries = ["q_empty", "q_one", "q_two", "q_four", "q_eight", "q_two_b"]
    cand_lists = [
        [],
        ["solo"],
        ["a0", "a1"],
        ["b0", "b1", "b2", "b3"],
        [f"c{i}" for i in range(8)],
        ["d0", "d1"],
    ]
    res_with_none = scorer.rerank_passages_choice(queries, cand_lists, include_none=True, two_order=False)
    assert len(res_with_none) == 6
    assert seen_option_counts == [3, 5, 9]

    assert res_with_none[0].scores == []
    assert res_with_none[0].ranked_indices == []
    assert res_with_none[0].none_prob == 1.0
    assert res_with_none[0].fwd_rev_top1_agree is None

    assert res_with_none[1].scores == [1.0]
    assert res_with_none[1].ranked_indices == [0]
    assert res_with_none[1].none_prob == 0.0

    for idx, expected_k in ((2, 2), (3, 4), (4, 8), (5, 2)):
        r = res_with_none[idx]
        assert len(r.scores) == expected_k
        assert len(r.ranked_indices) == expected_k
        assert set(r.ranked_indices) == set(range(expected_k))
        assert r.none_prob is not None
        assert sum(r.scores) + r.none_prob == pytest.approx(1.0, abs=1e-9)
        assert r.fwd_rev_top1_agree is None

    # Repeat with include_none=False -> option counts drop by 1 ({2, 4, 8}), none_prob is None.
    seen_option_counts.clear()
    res_no_none = scorer.rerank_passages_choice(queries, cand_lists, include_none=False, two_order=False)
    assert seen_option_counts == [2, 4, 8]
    for idx, expected_k in ((0, 0), (1, 1), (2, 2), (3, 4), (4, 8), (5, 2)):
        r = res_no_none[idx]
        assert len(r.scores) == expected_k
        assert r.none_prob is None
        if expected_k > 0:
            assert sum(r.scores) == pytest.approx(1.0, abs=1e-9)

    # Validation errors.
    with pytest.raises(ValueError, match="queries length"):
        scorer.rerank_passages_choice(["q0"], [["a", "b"], ["c", "d"]])
    with pytest.raises(ValueError, match="at most 8"):
        scorer.rerank_passages_choice(["q0"], [[f"c{i}" for i in range(9)]])
    with pytest.raises(ValueError, match="sequence of candidates"):
        scorer.rerank_passages_choice(["q0"], ["bare_string"])  # type: ignore[list-item]
    for bad_bs in (0, -2, True):
        with pytest.raises(ValueError, match="batch_size"):
            scorer.rerank_passages_choice(["q0"], [["a", "b"]], batch_size=bad_bs)  # type: ignore[arg-type]


@pytest.mark.parametrize("batch_size", [16, 32])
def test_choice_rerank_b_gt_8_ragged_and_chunked_parity_vs_b1_cpu(batch_size: int) -> None:
    """Verify B=16 and B=32 ragged + >512-token chunked choice reranking matches B=1 exactly."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        n_queries = batch_size + 3  # full B wave + ragged tail wave of 3
        queries = [f"Find revenue clause for deal {i}" for i in range(n_queries)]
        cand_lists = [
            [
                " ".join(
                    f"doc{i}_c{c}_w{w}"
                    for w in range(10 + ((i + c) % 6) * 8 + (120 if (i == 2 and c == 0) else 0))
                )
                for c in range(4)
            ]
            for i in range(n_queries)
        ]

        eng_b1 = _make_choice_fake_engine(exact_int8_gdn=False, seed=314)
        with GenRMScorer(engine=eng_b1, batch_size=1, fp32_candidate_head=True) as s_b1:
            ref_1ord = s_b1.rerank_passages_choice(queries, cand_lists, include_none=True, two_order=False)
            ref_2ord = s_b1.rerank_passages_choice(queries[:4], cand_lists[:4], include_none=True, two_order=True)

        eng_b = _make_choice_fake_engine(exact_int8_gdn=False, seed=314)
        with GenRMScorer(engine=eng_b, batch_size=batch_size, fp32_candidate_head=True) as s_b:
            got_1ord = s_b.rerank_passages_choice(queries, cand_lists, include_none=True, two_order=False)
            wave_sizes_1ord = [c["batch_size"] for c in eng_b.model.make_cache_calls]
            assert wave_sizes_1ord == [batch_size, 3]

            eng_b.model.make_cache_calls.clear()
            got_2ord = s_b.rerank_passages_choice(
                queries[:4], cand_lists[:4], include_none=True, two_order=True, batch_size=batch_size
            )
            # 4 queries * 2 orders = 8 prompts dispatched in ONE single wave!
            assert [c["batch_size"] for c in eng_b.model.make_cache_calls] == [8]

        for r_ref, r_got in zip(ref_1ord, got_1ord, strict=True):
            assert np.allclose(r_got.scores, r_ref.scores, atol=1e-6)
            assert r_got.none_prob == pytest.approx(r_ref.none_prob, abs=1e-6)
            assert r_got.ranked_indices == r_ref.ranked_indices

        for r_ref, r_got in zip(ref_2ord, got_2ord, strict=True):
            assert np.allclose(r_got.scores, r_ref.scores, atol=1e-6)
            assert r_got.none_prob == pytest.approx(r_ref.none_prob, abs=1e-6)
            assert r_got.ranked_indices == r_ref.ranked_indices
            assert r_got.fwd_rev_top1_agree == r_ref.fwd_rev_top1_agree
    finally:
        mx.set_default_device(prev_dev)


def test_prompt_first_rubric_prefix_tree_reuse_across_b16_queries_cpu() -> None:
    """Prompt-first rubric layout achieves real PrefixTree reuse across B=16 queries with 0.0 score diff."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # Shared rubric spanning >2 PrefixTree chunks (chunk_tokens=64 -> >128 tokens shared prefix).
        shared_rubric = " ".join(f"rubric_rule_{w}" for w in range(145))
        n_queries = 16
        queries = [f"Unique question {qi} about obligation {qi}" for qi in range(n_queries)]
        cand_lists = [
            [f"cand_{qi}_{ci} " + " ".join(f"tok{qi}_{ci}_{w}" for w in range(12)) for ci in range(4)]
            for qi in range(n_queries)
        ]

        eng_ref = _make_choice_fake_engine(exact_int8_gdn=True, seed=77)
        with GenRMScorer(engine=eng_ref, batch_size=1) as s_ref:
            ref = s_ref.rerank_passages_choice(queries, cand_lists, include_none=True, rubric=shared_rubric)

        eng_pt = _make_choice_fake_engine(exact_int8_gdn=True, seed=77)
        with GenRMScorer(
            engine=eng_pt,
            batch_size=16,
            prefix_cache_mb=32,
            prefix_chunk_tokens=64,
            prefix_admission_min_hits=2,
        ) as s_pt:
            tree = s_pt.prefix_tree
            assert tree is not None
            got = s_pt.rerank_passages_choice(queries, cand_lists, include_none=True, rubric=shared_rubric)
            # Query 0 cold, Query 1 admits (>=2 sightings), Queries 2..15 hit (>= 14 hits & >= 14*128 reused tokens)!
            assert tree.hits >= 14
            assert tree.reused_tokens >= 14 * 128
            assert tree.bytes_held > 0

        for r_ref, r_got in zip(ref, got, strict=True):
            assert max(abs(a - b) for a, b in zip(r_ref.scores, r_got.scores, strict=True)) == 0.0
            assert abs(float(r_ref.none_prob) - float(r_got.none_prob)) == 0.0
            assert r_ref.ranked_indices == r_got.ranked_indices
    finally:
        mx.set_default_device(prev_dev)


def test_hybrid_retrieval_opt_in_genrm_choice_mode_and_b16_batching() -> None:
    choice_batch_sizes: list[int] = []
    seen_choice_prompts: list[str] = []
    seen_choice_sys: list[str | None] = []
    seen_choice_suffix: list[str] = []

    def _mock_choice_logit(prompts, system_prompt, verdict_suffix, option_variants):
        choice_batch_sizes.append(len(prompts))
        seen_choice_prompts.extend(prompts)
        seen_choice_sys.append(system_prompt)
        seen_choice_suffix.append(verdict_suffix)
        n_opts = len(option_variants)
        out = []
        for p in prompts:
            probs = [0.02] * n_opts
            # Identify whichever option block holds TARGET_GOLD_MARKER.
            winner = n_opts - 1  # default None if no gold present
            for opt_i in range(n_opts - 1):
                lbl = chr(ord("A") + opt_i)
                tag = f"[Option {lbl}]\n"
                end_tag = f"\n[/Option {lbl}]"
                if tag in p and end_tag in p:
                    seg = p.split(tag, 1)[1].split(end_tag, 1)[0]
                    if "TARGET_GOLD_MARKER" in seg:
                        winner = opt_i
                        break
            probs[winner] = 0.85
            if winner != n_opts - 1:
                probs[n_opts - 1] = 0.05
            out.append(probs)
        return out

    # 1. GenRMRerankFusion defaults stay 100% pointwise backward-compatible.
    default_fusion = GenRMRerankFusion()
    assert default_fusion.genrm_mode == "pointwise"
    assert default_fusion.system_prompt == DEFAULT_GENRM_RERANK_SYSTEM
    assert default_fusion.verdict_suffix == "Relevant (Yes or No):"

    # 2. Opt-in genrm_mode="choice" defaults, header/neighbor preservation, and >8 candidate cap.
    choice_fusion = GenRMRerankFusion(
        scorer=GenRMScorer(logit_scorer=_mock_choice_logit, batch_size=16),
        genrm_mode="choice",
        include_none=True,
        two_order=True,
        batch_size=16,
        max_rerank=12,  # >8 must cap cleanly to 8 in 1-pass choice, keeping tail 8..10 below head!
        prior_weight=0.0,
    )
    assert choice_fusion.system_prompt == DEFAULT_GENRM_CHOICE_RERANK_SYSTEM
    assert choice_fusion.verdict_suffix == "Answer:"

    cands = [
        {
            "id": f"doc_{i}",
            "doc_idx": i,
            "label": f"Lease {i}",
            "header": f"HEADER_LEASE_{i}",
            "prev_text": f"Prev context {i}",
            "text": ("TARGET_GOLD_MARKER exact clause" if i == 5 else f"Boilerplate text {i}"),
            "next_text": f"Next context {i}",
        }
        for i in range(11)
    ]
    ranked_single = choice_fusion.rerank(query="Find gold clause", candidates=cands, limit=11)
    assert ranked_single[0]["id"] == "doc_5"
    assert ranked_single[0]["genrmNoneProb"] is not None
    assert ranked_single[0]["genrmFwdRevAgree"] is True
    # Only top-8 scored; tail indices 8, 9, 10 preserved untouched at end.
    assert [c["id"] for c in ranked_single[8:]] == ["doc_8", "doc_9", "doc_10"]
    assert all("genrmScore" not in c for c in ranked_single[8:])
    assert "Header: HEADER_LEASE_5" in seen_choice_prompts[0]
    assert "Before: Prev context 5" in seen_choice_prompts[0]
    assert "After: Next context 5" in seen_choice_prompts[0]
    assert choice_batch_sizes == [2]  # 1 query * two_order=True -> 2 prompts in 1 call

    # 3. HybridRetrievalPipeline with genrm_mode="choice" batches all 16 queries into ONE call!
    choice_batch_sizes.clear()
    n_docs = 12
    dim = 16
    rng = np.random.default_rng(2026)
    doc_vecs = rng.normal(size=(n_docs, dim)).astype(np.float32)
    doc_vecs /= np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    doc_texts = [
        ("TARGET_GOLD_MARKER special clause about indemnification cap" if i == 4 else f"Standard clause {i}")
        for i in range(n_docs)
    ]
    doc_headers = [f"CONTRACT_HDR_{i}" for i in range(n_docs)]
    dense_idx = CompactRetrievalIndex(doc_vecs, mode="fp32", use_neon=False)
    bm25_idx = BM25Index(doc_texts)

    # Pass raw GenRMScorer directly with genrm_mode="choice" -> auto-wrapped into GenRMRerankFusion!
    raw_scorer = GenRMScorer(logit_scorer=_mock_choice_logit, batch_size=16)
    pipe = HybridRetrievalPipeline(
        dense_index=dense_idx,
        bm25_index=bm25_idx,
        doc_texts=doc_texts,
        doc_ids=[f"d{i}" for i in range(n_docs)],
        doc_headers=doc_headers,
        reranker=raw_scorer,
        rerank_top_k=10,  # >8 tests unscored tail stays strictly below scored top-8
        rerank_prior_weight=0.0,
        genrm_mode="choice",
        genrm_include_none=True,
        genrm_two_order=False,
        genrm_batch_size=16,
    )
    assert isinstance(pipe._reranker, GenRMRerankFusion)
    assert pipe._reranker.genrm_mode == "choice"

    q_texts = [f"indemnification cap query {qi}" for qi in range(16)]
    q_vecs = np.tile(doc_vecs[4:5], (16, 1))
    detailed = pipe.search_detailed(q_texts, query_vecs=q_vecs, k=10, mode="hybrid_rerank")
    assert len(detailed) == 16
    # All 16 queries sent in ONE single batched choice call (not 16 separate B=1 calls)!
    assert choice_batch_sizes == [16]
    for q_hits in detailed:
        assert q_hits[0].doc_idx == 4
        assert q_hits[0].laya_score is not None
        assert q_hits[0].rerank_decision == "high_confidence"
        # Verify monotonic non-increasing scores and unscored tail stays below scored head!
        scs = [h.score for h in q_hits]
        assert all(scs[j] >= scs[j + 1] - 1e-9 for j in range(len(scs) - 1))

    # Also verify dense_rerank mode batches all 16 queries in ONE call!
    choice_batch_sizes.clear()
    d_idx, _d_sc = pipe.search(q_texts, query_vecs=q_vecs, k=8, mode="dense_rerank")
    assert choice_batch_sizes == [16]
    assert d_idx.shape == (16, 8)
    assert np.all(d_idx[:, 0] == 4)

    # Validation guard on bad genrm_mode.
    with pytest.raises(ValueError, match="genrm_mode"):
        GenRMRerankFusion(genrm_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="genrm_mode"):
        HybridRetrievalPipeline(
            dense_index=dense_idx,
            bm25_index=bm25_idx,
            doc_texts=doc_texts,
            genrm_mode="invalid",  # type: ignore[arg-type]
        )


def test_genrm_rerank_fusion_e6tn_dict_forwarding_zero_truncation_abstention_and_legacy_fallback() -> None:
    """Verify GenRMRerankFusion routes modern choice scorers through fs-e6tn Part B1 without 800-char bypass."""
    from types import SimpleNamespace

    from fast_decision_models.genrm import DEFAULT_RERANK_CHOICE_MAX_CAND_CHARS

    # 1. Modern scorer declaring dedup_headers receives raw normalized dicts (NO 800-char pre-truncation)
    #    and forwards dedup_headers, max_cand_chars, passage_budget, and abstain_none_tau cleanly.
    recorded_modern: list[dict[str, Any]] = []

    class _ModernChoiceScorer:
        def rerank_passages_choice(
            self,
            queries: Any,
            candidate_lists: Any,
            *,
            include_none: bool = True,
            two_order: bool = False,
            batch_size: int | None = None,
            max_cand_chars: int = DEFAULT_RERANK_CHOICE_MAX_CAND_CHARS,
            passage_budget: int | None = None,
            dedup_headers: bool = True,
            abstain_none_tau: float | None = None,
            system_prompt: str = "",
            verdict_suffix: str = "Answer:",
            rubric: str | None = None,
        ) -> list[GenRMChoiceRerankResult]:
            recorded_modern.append(
                {
                    "queries": list(queries),
                    "candidate_lists": [list(cl) for cl in candidate_lists],
                    "include_none": include_none,
                    "two_order": two_order,
                    "batch_size": batch_size,
                    "max_cand_chars": max_cand_chars,
                    "passage_budget": passage_budget,
                    "dedup_headers": dedup_headers,
                    "abstain_none_tau": abstain_none_tau,
                    "system_prompt": system_prompt,
                    "verdict_suffix": verdict_suffix,
                    "rubric": rubric,
                }
            )
            return [
                GenRMChoiceRerankResult(
                    scores=[0.10, 0.20],
                    ranked_indices=[1, 0],
                    none_prob=0.70,
                    fwd_rev_top1_agree=True if two_order else None,
                    abstain=True,
                    abstain_reason="high_none_prob",
                    calibrated_none_prob=0.72,
                    none_log_odds=math.log(0.72 / 0.28),
                )
            ]

    long_mid_marker = "MID_CLAUSE_E6TN_SURVIVES_INTACT"
    left_pad = "x" * ((1150 - len(long_mid_marker)) // 2)
    right_pad = "x" * (1150 - len(left_pad) - len(long_mid_marker))
    long_passage_a = left_pad + long_mid_marker + right_pad
    long_passage_b = ("clause_b_body " * 90)[:1150]
    assert len(long_passage_a) == 1150 and len(long_passage_b) == 1150

    modern_fusion = GenRMRerankFusion(
        scorer=_ModernChoiceScorer(),
        genrm_mode="choice",
        choice_dedup_headers=True,
        choice_passage_budget=1400,
        abstain_none_tau=0.55,
        prior_weight=0.0,
    )
    raw_cands = [
        {
            "id": "nda#0",
            "doc_id": "nda.txt",
            "label": "SupplementOne NDA",
            "doc_header": "SHARED NDA HEADER FOR SUPPLEMENTONE HOLDINGS",
            "prev_text": "Prev A context",
            "definition": long_passage_a,
            "next_text": "Next A context",
        },
        {
            "id": "nda#1",
            "doc_id": "nda.txt",
            "label": "SupplementOne NDA",
            "header": "SHARED NDA HEADER FOR SUPPLEMENTONE HOLDINGS",
            "prev_text": "Prev B context",
            "text": long_passage_b,
            "next_text": "Next B context",
        },
    ]
    ranked_modern = modern_fusion.rerank(query="Unanswerable query", candidates=raw_cands, limit=2)
    assert len(recorded_modern) == 1
    call = recorded_modern[0]
    assert call["dedup_headers"] is True
    assert call["max_cand_chars"] == DEFAULT_RERANK_CHOICE_MAX_CAND_CHARS == 1200
    assert call["passage_budget"] == 1400
    assert call["abstain_none_tau"] == pytest.approx(0.55)
    sent_cands = call["candidate_lists"][0]
    assert all(isinstance(c, dict) for c in sent_cands)
    assert sent_cands[0]["text"] == long_passage_a
    assert len(sent_cands[0]["text"]) == 1150
    assert "[...truncated...]" not in sent_cands[0]["text"]
    assert sent_cands[0]["header"] == "SHARED NDA HEADER FOR SUPPLEMENTONE HOLDINGS"
    assert sent_cands[1]["text"] == long_passage_b

    # Abstention metadata preserved on both returned cards and last_choice_telemetry without breaking shape!
    assert [c["id"] for c in ranked_modern] == ["nda#1", "nda#0"]
    for card in ranked_modern:
        assert card["genrmAbstain"] is True
        assert card["genrmAbstainReason"] == "high_none_prob"
        assert card["genrmCalibratedNoneProb"] == pytest.approx(0.72, abs=1e-12)
        assert card["genrmNoneLogOdds"] == pytest.approx(math.log(0.72 / 0.28), abs=1e-12)
        assert card["rerankDecision"] == "abstain"
    assert len(modern_fusion.last_choice_telemetry) == 1
    telem = modern_fusion.last_choice_telemetry[0]
    assert telem["abstain"] is True
    assert telem["abstain_reason"] == "high_none_prob"
    assert telem["calibrated_none_prob"] == pytest.approx(0.72, abs=1e-12)
    assert telem["used_dict_candidates"] is True

    # 2. End-to-end through real GenRMScorer.rerank_passages_choice -> format_rerank_choice_prompt:
    #    1150-char passages with shared header are NOT truncated at 800 chars, header is hoisted ONCE,
    #    and abstain_none_tau triggers cleanly on No-Gold while answering cleanly on Gold!
    captured_prompts: list[str] = []

    def _real_choice_logit(prompts, _sys, _suf, option_variants):
        captured_prompts.extend(prompts)
        n_opts = len(option_variants)
        out = []
        for p in prompts:
            if "UNANSWERABLE_Q" in p:
                out.append([0.12, 0.13, 0.75] if n_opts == 3 else [0.10] * (n_opts - 1) + [0.70])
            else:
                # Winner depends on finding the mid-passage marker that 800-char truncation used to destroy!
                probs = [0.05] * n_opts
                for opt_i in range(n_opts - 1):
                    lbl = chr(ord("A") + opt_i)
                    blk = p.split(f"[Option {lbl}]\n", 1)[1].split(f"\n[/Option {lbl}]", 1)[0]
                    if long_mid_marker in blk:
                        probs[opt_i] = 0.85
                probs[n_opts - 1] = 0.08
                out.append(probs)
        return out

    real_scorer = GenRMScorer(logit_scorer=_real_choice_logit, batch_size=8)
    e2e_fusion = GenRMRerankFusion(
        scorer=real_scorer,
        genrm_mode="choice",
        include_none=True,
        choice_dedup_headers=True,
        abstain_none_tau=0.55,
        prior_weight=0.0,
    )
    e2e_out = e2e_fusion.rerank_batch(
        queries=["Does the NDA contain the target mid clause?", "UNANSWERABLE_Q about unrelated topic"],
        candidate_lists=[raw_cands, raw_cands],
        limit=2,
    )
    assert len(captured_prompts) == 2
    for prompt_txt in captured_prompts:
        assert "[Document Headers]\n" in prompt_txt
        assert prompt_txt.count("SHARED NDA HEADER FOR SUPPLEMENTONE HOLDINGS") == 1
        assert "[...truncated...]" not in prompt_txt
        assert long_passage_a in prompt_txt
        assert long_mid_marker in prompt_txt
        assert long_passage_b in prompt_txt

    # Query 0 (Gold): answered, gold mid-clause chunk promoted to #0, abstain=False
    assert e2e_out[0][0]["id"] == "nda#0"
    assert e2e_out[0][0]["genrmAbstain"] is False
    assert e2e_out[0][0]["genrmAbstainReason"] is None
    assert e2e_out[0][0]["genrmCalibratedNoneProb"] == pytest.approx(0.08 / (0.85 + 0.05 + 0.08), abs=1e-9)
    assert e2e_out[0][0]["rerankDecision"] == "high_confidence"

    # Query 1 (No-Gold): calibrated P(None)=0.75 >= 0.55 -> abstain=True!
    assert e2e_out[1][0]["genrmAbstain"] is True
    assert e2e_out[1][0]["genrmAbstainReason"] == "high_none_prob"
    assert e2e_out[1][0]["genrmCalibratedNoneProb"] == pytest.approx(0.75, abs=1e-9)
    assert e2e_out[1][0]["rerankDecision"] == "abstain"
    assert e2e_fusion.last_choice_telemetry[0]["abstain"] is False
    assert e2e_fusion.last_choice_telemetry[1]["abstain"] is True
    assert e2e_fusion.last_choice_telemetry[1]["abstain_reason"] == "high_none_prob"

    # Also prove HybridRetrievalPipeline(..., reranker=GenRMScorer(...), genrm_mode="choice") inherits fs-e6tn!
    captured_prompts.clear()
    vecs = np.array([[1.0, 0.0, 0.0, 0.0], [0.98, 0.2, 0.0, 0.0]], dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    pipe_e6tn = HybridRetrievalPipeline(
        dense_index=CompactRetrievalIndex(vecs, mode="fp32", use_neon=False),
        bm25_index=BM25Index([long_passage_b, long_passage_a]),
        doc_texts=[long_passage_b, long_passage_a],
        doc_ids=["nda#1", "nda#0"],
        doc_titles=["SupplementOne NDA", "SupplementOne NDA"],
        doc_headers=[
            "SHARED NDA HEADER FOR SUPPLEMENTONE HOLDINGS",
            "SHARED NDA HEADER FOR SUPPLEMENTONE HOLDINGS",
        ],
        reranker=GenRMScorer(logit_scorer=_real_choice_logit),
        rerank_top_k=2,
        rerank_prior_weight=0.0,
        genrm_mode="choice",
    )
    hits_e6tn = pipe_e6tn.search_detailed("Find mid clause", vecs[0], k=2, mode="hybrid_rerank")
    assert hits_e6tn[0].doc_id == "nda#0"
    assert len(captured_prompts) == 1
    assert "[Document Headers]\n" in captured_prompts[0]
    assert captured_prompts[0].count("SHARED NDA HEADER FOR SUPPLEMENTONE HOLDINGS") == 1
    assert "[...truncated...]" not in captured_prompts[0]
    assert long_mid_marker in captured_prompts[0]

    # 3. Legacy mock scorers without `dedup_headers` (both explicit legacy signature and **kwargs catch-all)
    #    continue receiving formatted string blocks + max_cand_chars=0 cleanly!
    legacy_calls: list[dict[str, Any]] = []

    class _LegacyExactMockScorer:
        def rerank_passages_choice(
            self,
            queries: Any,
            candidate_lists: Any,
            *,
            include_none: bool = True,
            two_order: bool = False,
            batch_size: int | None = None,
            max_cand_chars: int = 800,
            system_prompt: str = "",
            verdict_suffix: str = "Answer:",
            rubric: str | None = None,
        ) -> list[Any]:
            legacy_calls.append(
                {
                    "candidate_lists": [list(cl) for cl in candidate_lists],
                    "max_cand_chars": max_cand_chars,
                    "include_none": include_none,
                    "two_order": two_order,
                    "batch_size": batch_size,
                    "system_prompt": system_prompt,
                    "verdict_suffix": verdict_suffix,
                    "rubric": rubric,
                }
            )
            return [SimpleNamespace(scores=[0.15, 0.75], none_prob=0.10, fwd_rev_top1_agree=None)]

    class _LegacyKwargsMockScorer:
        def rerank_passages_choice(self, queries: Any, candidate_lists: Any, **kwargs: Any) -> list[Any]:
            legacy_calls.append(
                {
                    "candidate_lists": [list(cl) for cl in candidate_lists],
                    "kwargs": dict(kwargs),
                }
            )
            return [SimpleNamespace(scores=[0.15, 0.75], none_prob=0.10, fwd_rev_top1_agree=None)]

    for legacy_scorer in (_LegacyExactMockScorer(), _LegacyKwargsMockScorer()):
        legacy_calls.clear()
        leg_fusion = GenRMRerankFusion(
            scorer=legacy_scorer,
            genrm_mode="choice",
            prior_weight=0.0,
        )
        leg_out = leg_fusion.rerank(query="legacy query", candidates=raw_cands, limit=2)
        assert [c["id"] for c in leg_out] == ["nda#1", "nda#0"]
        assert len(legacy_calls) == 1
        sent_legacy = legacy_calls[0]["candidate_lists"][0]
        assert all(isinstance(block, str) for block in sent_legacy)
        assert "max_cand_chars" in legacy_calls[0] or legacy_calls[0]["kwargs"]["max_cand_chars"] == 0
        if "kwargs" in legacy_calls[0]:
            assert "dedup_headers" not in legacy_calls[0]["kwargs"]
        else:
            assert legacy_calls[0]["max_cand_chars"] == 0
        assert leg_fusion.last_choice_telemetry[0]["used_dict_candidates"] is False

    # 4. Validation guards & alias compatibility on new GenRMRerankFusion choice fields.
    alias_f = GenRMRerankFusion(genrm_mode="choice", max_choice_cand_chars=1500)
    assert alias_f.choice_max_cand_chars == 1500 and alias_f.max_choice_cand_chars == 1500
    alias_same = GenRMRerankFusion(genrm_mode="choice", max_choice_cand_chars=1500, choice_max_cand_chars=1500)
    assert alias_same.choice_max_cand_chars == 1500
    with pytest.raises(ValueError, match="Conflicting"):
        GenRMRerankFusion(genrm_mode="choice", max_choice_cand_chars=900, choice_max_cand_chars=1200)
    for bad_pb in (0, -10, True):
        with pytest.raises(ValueError, match="choice_passage_budget"):
            GenRMRerankFusion(genrm_mode="choice", choice_passage_budget=bad_pb)  # type: ignore[arg-type]
    for bad_tau in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="abstain_none_tau"):
            GenRMRerankFusion(genrm_mode="choice", abstain_none_tau=bad_tau)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="include_none=True"):
        GenRMRerankFusion(genrm_mode="choice", include_none=False, abstain_none_tau=0.5)


def test_genrm_choice_gc_weakref_callable_variants_fail_closed_abstention_metadata_and_property() -> None:
    """Cover Audit-4 review fixes: zero bound-method LRU pinning, callable shapes, fail-closed abstention,
    metadata preservation, search_detailed abstention, and max_choice_cand_chars property sync."""
    import functools
    import gc
    from types import SimpleNamespace
    import weakref

    # 1. Bound-method GC check: rerank_batch must NOT pin scorer in any global lru_cache!
    class _DisposableChoiceScorer:
        def rerank_passages_choice(
            self,
            queries: Any,
            candidate_lists: Any,
            *,
            dedup_headers: bool = True,
            max_cand_chars: int = 1200,
            **kwargs: Any,
        ) -> list[GenRMChoiceRerankResult]:
            _ = (queries, candidate_lists, dedup_headers, max_cand_chars, kwargs)
            return [
                GenRMChoiceRerankResult(
                    scores=[0.80, 0.15],
                    ranked_indices=[0, 1],
                    none_prob=0.05,
                    calibrated_none_prob=0.05,
                )
            ]

    disp_scorer = _DisposableChoiceScorer()
    ref_scorer = weakref.ref(disp_scorer)
    disp_fusion = GenRMRerankFusion(scorer=disp_scorer, genrm_mode="choice", prior_weight=0.0)
    pair_cands = [
        {"id": "d0", "label": "Doc", "text": "Clause alpha"},
        {"id": "d1", "label": "Doc", "text": "Clause beta"},
    ]
    _ = disp_fusion.rerank(query="q", candidates=pair_cands, limit=2)
    del disp_fusion
    del disp_scorer
    gc.collect()
    assert ref_scorer() is None, "GenRMRerankFusion.rerank_batch leaked a strong reference to scorer!"

    # 2. functools.partial, callable object, and positional-only dedup_headers inspection!
    partial_calls: list[dict[str, Any]] = []

    def _base_choice_fn(
        queries: Any,
        candidate_lists: Any,
        *,
        dedup_headers: bool = True,
        max_cand_chars: int = 1200,
        fixed_tag: str = "default",
        **kwargs: Any,
    ) -> list[GenRMChoiceRerankResult]:
        partial_calls.append(
            {
                "cands": [list(cl) for cl in candidate_lists],
                "dedup_headers": dedup_headers,
                "max_cand_chars": max_cand_chars,
                "fixed_tag": fixed_tag,
                "kwargs": dict(kwargs),
            }
        )
        return [GenRMChoiceRerankResult(scores=[0.20, 0.70], ranked_indices=[1, 0], none_prob=0.10)]

    partial_scorer = SimpleNamespace(
        rerank_passages_choice=functools.partial(_base_choice_fn, fixed_tag="bound_tag")
    )
    partial_fusion = GenRMRerankFusion(
        scorer=partial_scorer,
        genrm_mode="choice",
        max_choice_cand_chars=800,
        choice_dedup_headers=False,
        prior_weight=0.0,
    )
    _ = partial_fusion.rerank(query="q", candidates=pair_cands, limit=2)
    assert len(partial_calls) == 1
    assert partial_calls[0]["fixed_tag"] == "bound_tag"
    assert partial_calls[0]["dedup_headers"] is False
    assert partial_calls[0]["max_cand_chars"] == 800
    assert all(isinstance(c, dict) for c in partial_calls[0]["cands"][0])

    # Explicit max_choice_cand_chars=0 forwarded as 0 (unlimited) + property setter sync!
    partial_calls.clear()
    partial_fusion.max_choice_cand_chars = 0
    assert partial_fusion.choice_max_cand_chars == 0
    assert partial_fusion.max_choice_cand_chars == 0
    _ = partial_fusion.rerank(query="q", candidates=pair_cands, limit=2)
    assert partial_calls[0]["max_cand_chars"] == 0
    partial_fusion.choice_max_cand_chars = 950
    assert partial_fusion.max_choice_cand_chars == 950
    with pytest.raises(ValueError, match="max_choice_cand_chars"):
        partial_fusion.max_choice_cand_chars = -1
    with pytest.raises(ValueError, match="max_choice_cand_chars"):
        partial_fusion.max_choice_cand_chars = True  # type: ignore[assignment]

    # Callable object as rerank_passages_choice
    obj_calls: list[dict[str, Any]] = []

    class _CallableChoiceObj:
        def __call__(
            self,
            queries: Any,
            candidate_lists: Any,
            *,
            dedup_headers: bool = True,
            max_cand_chars: int = 1200,
        ) -> list[GenRMChoiceRerankResult]:
            obj_calls.append(
                {
                    "cands": [list(cl) for cl in candidate_lists],
                    "dedup_headers": dedup_headers,
                    "max_cand_chars": max_cand_chars,
                }
            )
            return [GenRMChoiceRerankResult(scores=[0.10, 0.20], ranked_indices=[1, 0], none_prob=0.70)]

    callable_obj_scorer = SimpleNamespace(rerank_passages_choice=_CallableChoiceObj())
    # Note: _CallableChoiceObj omits abstain_none_tau -> must STILL fail-closed locally!
    callable_obj_fusion = GenRMRerankFusion(
        scorer=callable_obj_scorer,
        genrm_mode="choice",
        abstain_none_tau=0.55,
        prior_weight=0.0,
    )
    out_obj = callable_obj_fusion.rerank(query="q", candidates=pair_cands, limit=2)
    assert len(obj_calls) == 1
    assert all(isinstance(c, dict) for c in obj_calls[0]["cands"][0])
    assert out_obj[0]["genrmAbstain"] is True
    assert out_obj[0]["genrmAbstainReason"] == "high_none_prob"
    assert out_obj[0]["genrmCalibratedNoneProb"] == pytest.approx(0.70)
    assert out_obj[0]["rerankDecision"] == "abstain"
    assert callable_obj_fusion.last_choice_telemetry[0]["abstain"] is True

    # Positional-only `dedup_headers` MUST NOT be treated as keyword-bindable -> falls back to legacy str blocks!
    posonly_calls: list[list[Any]] = []

    class _PosOnlyDedupScorer:
        def rerank_passages_choice(
            self,
            queries: Any,
            candidate_lists: Any,
            dedup_headers: bool = True,
            /,
        ) -> list[Any]:
            _ = (queries, dedup_headers)
            posonly_calls.append(list(candidate_lists[0]))
            return [SimpleNamespace(scores=[0.10, 0.15], none_prob=0.75, fwd_rev_top1_agree=None)]

    posonly_fusion = GenRMRerankFusion(
        scorer=_PosOnlyDedupScorer(),
        genrm_mode="choice",
        abstain_none_tau=0.60,
        prior_weight=0.0,
    )
    out_posonly = posonly_fusion.rerank(query="q", candidates=pair_cands, limit=2)
    assert len(posonly_calls) == 1
    assert all(isinstance(b, str) for b in posonly_calls[0])
    assert posonly_fusion.last_choice_telemetry[0]["used_dict_candidates"] is False
    # Fail-closed local abstention on legacy/positional-only scorer returning none_prob without abstain!
    assert out_posonly[0]["genrmAbstain"] is True
    assert out_posonly[0]["genrmAbstainReason"] == "high_none_prob"
    assert out_posonly[0]["genrmCalibratedNoneProb"] == pytest.approx(0.75)
    assert out_posonly[0]["rerankDecision"] == "abstain"
    assert posonly_fusion.last_choice_telemetry[0]["abstain"] is True

    # 3. Singleton (len == 1) diverted to pointwise score_yes_no_logprob honors abstain_none_tau & telemetry!
    def _singleton_logit(prompts, _sys, _suf, _vars):
        return [[0.20, 0.80] if "UNANSWERABLE" in p else [0.90, 0.10] for p in prompts]

    singleton_fusion = GenRMRerankFusion(
        scorer=GenRMScorer(logit_scorer=_singleton_logit),
        genrm_mode="choice",
        abstain_none_tau=0.55,
        prior_weight=0.0,
    )
    s_out = singleton_fusion.rerank_batch(
        queries=["UNANSWERABLE solo", "Answerable solo"],
        candidate_lists=[pair_cands[:1], pair_cands[:1]],
        limit=1,
    )
    # Query 0: prob=0.20 -> none_prob=0.80 >= 0.55 -> abstain!
    assert s_out[0][0]["genrmAbstain"] is True
    assert s_out[0][0]["genrmAbstainReason"] == "high_none_prob"
    assert s_out[0][0]["genrmCalibratedNoneProb"] == pytest.approx(0.80)
    assert s_out[0][0]["rerankDecision"] == "abstain"
    assert singleton_fusion.last_choice_telemetry[0]["abstain"] is True
    assert singleton_fusion.last_choice_telemetry[0]["calibrated_none_prob"] == pytest.approx(0.80)
    # Query 1: prob=0.90 -> none_prob=0.10 < 0.55 -> high_confidence!
    assert s_out[1][0]["genrmAbstain"] is False
    assert s_out[1][0]["genrmAbstainReason"] is None
    assert s_out[1][0]["genrmCalibratedNoneProb"] == pytest.approx(0.10)
    assert s_out[1][0]["rerankDecision"] == "high_confidence"
    assert singleton_fusion.last_choice_telemetry[1]["abstain"] is False

    # 4. Metadata preservation (non-mutating), whitespace-only definition non-shadowing,
    #    doc_header fallback in format_candidate_prompt & format_choice_candidate, and choice_passage_budget!
    orig_card = {
        "id": "statute#1",
        "label": "Title 42",
        "doc_header": "CHAPTER 21 CIVIL RIGHTS",
        "definition": "   \t\n  ",
        "text": "A" * 1150,
        "citation": "42 U.S.C. 1983",
        "section": "1983",
        "title": "Civil action for deprivation of rights",
    }
    orig_snapshot = dict(orig_card)
    norm = GenRMRerankFusion._normalize_choice_candidate(orig_card)
    assert orig_card == orig_snapshot  # caller dict not mutated
    assert norm["citation"] == "42 U.S.C. 1983"
    assert norm["section"] == "1983"
    assert norm["title"] == "Civil action for deprivation of rights"
    assert norm["header"] == "CHAPTER 21 CIVIL RIGHTS"
    assert norm["text"] == "A" * 1150
    assert "definition" not in norm

    pw_prompt = GenRMRerankFusion(genrm_mode="pointwise").format_candidate_prompt("q", orig_card)
    assert "Document Header Anchor:\nCHAPTER 21 CIVIL RIGHTS" in pw_prompt
    assert "A" * 1150 in pw_prompt

    legacy_budget_fusion = GenRMRerankFusion(genrm_mode="choice", choice_passage_budget=1300)
    legacy_block = legacy_budget_fusion.format_choice_candidate(orig_card)
    assert "Header: CHAPTER 21 CIVIL RIGHTS" in legacy_block
    assert "[...truncated...]" not in legacy_block
    assert "A" * 1150 in legacy_block

    # 5. HybridRetrievalPipeline.search_detailed() end-to-end abstention propagation
    #    (both attach_confidence=True and attach_confidence=False)!
    def _pipe_abst_logit(prompts, _sys, _suf, option_variants):
        _ = option_variants
        return [
            [0.10, 0.12, 0.78] if "NO_GOLD_QUERY" in p else [0.10, 0.82, 0.08]
            for p in prompts
        ]

    vecs = np.array([[1.0, 0.0, 0.0, 0.0], [0.95, 0.3122499, 0.0, 0.0]], dtype=np.float32)
    docs = ["Boilerplate introductory recital.", "Target indemnification liability clause."]
    for attach_conf in (True, False):
        rr_abst = GenRMRerankFusion(
            scorer=GenRMScorer(logit_scorer=_pipe_abst_logit),
            genrm_mode="choice",
            abstain_none_tau=0.55,
            attach_confidence=attach_conf,
            prior_weight=0.0,
        )
        pipe_abst = HybridRetrievalPipeline(
            dense_index=CompactRetrievalIndex(vecs, mode="fp32", use_neon=False),
            bm25_index=BM25Index(docs),
            doc_texts=docs,
            doc_ids=["doc0", "doc1"],
            reranker=rr_abst,
            rerank_top_k=2,
            rerank_prior_weight=0.0,
        )
        hits_batch = pipe_abst.search_detailed(
            ["NO_GOLD_QUERY unrelated topic", "indemnification liability clause"],
            query_vecs=np.vstack([vecs[0], vecs[0]]),
            k=2,
            mode="hybrid_rerank",
        )
        assert hits_batch[0][0].rerank_decision == "abstain"
        if attach_conf:
            assert hits_batch[1][0].rerank_decision == "high_confidence"
        else:
            assert hits_batch[1][0].rerank_decision is None
        # Direct rerank cards still attach genrmAbstain* even when attach_confidence=False!
        direct_cards = rr_abst.rerank(
            query="NO_GOLD_QUERY direct", candidates=pair_cands, limit=2
        )
        assert direct_cards[0]["genrmAbstain"] is True
        assert direct_cards[0]["genrmAbstainReason"] == "high_none_prob"
        assert direct_cards[0]["genrmCalibratedNoneProb"] == pytest.approx(0.78)
        assert direct_cards[0]["rerankDecision"] == "abstain"
