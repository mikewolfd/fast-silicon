"""CPU unit tests for non-chaining leader-medoid tail triage and c-TF-IDF explanation."""

from __future__ import annotations

import math
import random

import pytest

from fast_decision_models.tail_triage import (
    ClusterKeyword,
    SnippetPointer,
    TailClusterGroup,
    TailClusterItem,
    TailClusterSummary,
    TailTriageReport,
    cluster_tail_items,
    explain_tail_clusters,
    item_content_sha256,
    triage_tail_items,
)


def _lookup_field_text(item: TailClusterItem, field_name: str) -> str:
    if field_name == "body_text":
        return item.body_text
    if field_name == "structural_text":
        return item.structural_text
    if field_name == "section":
        return item.section
    if field_name == "source":
        return item.source
    if field_name.startswith("headers[") and field_name.endswith("]"):
        idx = int(field_name[len("headers[") : -1])
        return item.headers[idx]
    raise AssertionError(f"Unexpected field_name {field_name!r}")


def test_reordering_input_items_produces_bit_identical_report_digest() -> None:
    items = [
        TailClusterItem(
            item_id="doc-001",
            source="portal_alpha",
            section="billing_ledger",
            headers=("INVOICE AUDIT LEDGER", "Account Summary"),
            structural_text="Invoice Number: INV-104\nBalance Due: $420.00\nBilling Cycle: Monthly",
            body_text="Monthly cloud storage invoice audit summary for enterprise ledger settlement.",
        ),
        TailClusterItem(
            item_id="doc-002",
            source="portal_alpha",
            section="billing_ledger",
            headers=("INVOICE AUDIT LEDGER", "Account Summary"),
            structural_text="Invoice Number: INV-209\nBalance Due: $910.00\nBilling Cycle: Monthly",
            body_text="Monthly cloud compute invoice audit summary for enterprise ledger settlement.",
        ),
        TailClusterItem(
            item_id="doc-003",
            source="portal_beta",
            section="warranty_claim",
            headers=("HARDWARE RMA REQUEST", "Return Merchandise"),
            structural_text="Serial Number: SN-882\nDefect Code: THERMAL_SHUTDOWN\nWarranty Status: Active",
            body_text="Customer reported thermal shutdown during load testing and requested warranty replacement.",
        ),
        TailClusterItem(
            item_id="doc-004",
            source="portal_beta",
            section="warranty_claim",
            headers=("HARDWARE RMA REQUEST", "Return Merchandise"),
            structural_text="Serial Number: SN-904\nDefect Code: THERMAL_SHUTDOWN\nWarranty Status: Active",
            body_text="Hardware replacement claim under active warranty due to repeated thermal shutdown.",
        ),
        TailClusterItem(
            item_id="doc-005",
            body_text="Copyright notice: all rights reserved under open documentation license terms.",
        ),
    ]

    baseline = triage_tail_items(items, similarity_threshold=0.35)
    assert baseline.total_items == 5
    assert baseline.cluster_count >= 2
    assert len(baseline.report_digest) == 64

    # Reversed, rotated, and random shuffles must match bit-for-bit.
    reversed_rep = triage_tail_items(list(reversed(items)), similarity_threshold=0.35)
    assert reversed_rep.report_digest == baseline.report_digest
    assert reversed_rep.to_dict() == baseline.to_dict()

    rng = random.Random(42)
    for _ in range(10):
        shuffled = list(items)
        rng.shuffle(shuffled)
        rep = triage_tail_items(shuffled, similarity_threshold=0.35)
        assert rep.report_digest == baseline.report_digest
        assert rep.clusters == baseline.clusters
        assert rep.item_to_cluster == baseline.item_to_cluster


def test_chain_trap_never_merges_c_into_a_cluster_via_b() -> None:
    # Exact pairwise similarities requested:
    # sim(A, B) = 0.85 >= 0.80
    # sim(B, C) = 0.85 >= 0.80
    # sim(A, C) = 0.40 < 0.80 -> MUST NOT chain A -> B -> C!
    item_a = TailClusterItem(item_id="item-a", body_text="alpha token baseline")
    item_b = TailClusterItem(item_id="item-b", body_text="bridge token overlap")
    item_c = TailClusterItem(item_id="item-c", body_text="gamma token distinct")

    sim_table = {
        ("item-a", "item-b"): 0.85,
        ("item-b", "item-a"): 0.85,
        ("item-b", "item-c"): 0.85,
        ("item-c", "item-b"): 0.85,
        ("item-a", "item-c"): 0.40,
        ("item-c", "item-a"): 0.40,
    }

    def sim_fn(x: TailClusterItem, y: TailClusterItem) -> float:
        if x.item_id == y.item_id:
            return 1.0
        return sim_table[(x.item_id, y.item_id)]

    for ordered in ([item_a, item_b, item_c], [item_c, item_b, item_a], [item_b, item_c, item_a]):
        groups = cluster_tail_items(ordered, similarity_threshold=0.80, similarity_fn=sim_fn)
        assert len(groups) == 2
        members_by_medoid = {g.medoid_item_id: set(g.item_ids) for g in groups}
        assert members_by_medoid == {
            "item-a": {"item-a", "item-b"},
            "item-c": {"item-c"},
        }

        report = explain_tail_clusters(groups, similarity_threshold=0.80)
        assert report.item_to_cluster["item-a"] == report.item_to_cluster["item-b"]
        assert report.item_to_cluster["item-c"] != report.item_to_cluster["item-a"]


def test_chain_trap_embedding_cosine_preserves_fixed_medoid_without_centroid_drift() -> None:
    # Construct unit 2D vectors at angles 0, theta, 2*theta with cos(theta)=0.85:
    # cos(A, B) = 0.85 >= 0.80, cos(B, C) = 0.85 >= 0.80, cos(A, C) = 2*(0.85^2)-1 = 0.445 < 0.80.
    # Centroid drift would move A's centroid toward B (where cos(mean(A,B), C) ~ 0.67, or with threshold 0.65 chains!),
    # while fixed medoid compares C strictly against A (0.445 < 0.80) and refuses to merge.
    theta = math.acos(0.85)
    vec_a = (1.0, 0.0)
    vec_b = (math.cos(theta), math.sin(theta))
    vec_c = (math.cos(2.0 * theta), math.sin(2.0 * theta))

    items = [
        TailClusterItem(item_id="a", embedding=vec_a, body_text="cluster alpha"),
        TailClusterItem(item_id="b", embedding=vec_b, body_text="cluster bridge"),
        TailClusterItem(item_id="c", embedding=vec_c, body_text="cluster tail"),
    ]
    groups = cluster_tail_items(items, similarity_threshold=0.80)
    assert len(groups) == 2
    assert {g.medoid_item_id: g.item_ids for g in groups} == {
        "a": ("a", "b"),
        "c": ("c",),
    }


def test_highest_medoid_similarity_and_deterministic_tie_breaking() -> None:
    # Medoids m1 and m2 sit below threshold from each other; query q matches both,
    # selecting whichever has strictly higher medoid similarity, and tie-breaking by medoid ID on equality.
    m1 = TailClusterItem(item_id="m1", body_text="medoid one")
    m2 = TailClusterItem(item_id="m2", body_text="medoid two")
    q_prefer_m2 = TailClusterItem(item_id="q1", body_text="query prefers m2")
    q_tie = TailClusterItem(item_id="q2", body_text="query ties m1 and m2")

    scores = {
        ("m1", "m2"): 0.10,
        ("q1", "m1"): 0.82,
        ("q1", "m2"): 0.93,
        ("q2", "m1"): 0.88,
        ("q2", "m2"): 0.88,
    }

    def sim_fn(x: TailClusterItem, y: TailClusterItem) -> float:
        if x.item_id == y.item_id:
            return 1.0
        return scores.get((x.item_id, y.item_id), scores.get((y.item_id, x.item_id), 0.0))

    groups = cluster_tail_items([q_tie, m2, q_prefer_m2, m1], similarity_threshold=0.80, similarity_fn=sim_fn)
    by_medoid = {g.medoid_item_id: set(g.item_ids) for g in groups}
    assert by_medoid == {
        "m1": {"m1", "q2"},
        "m2": {"m2", "q1"},
    }


def test_source_linked_structural_and_body_ctfidf_with_verbatim_snippets() -> None:
    items = [
        # Cluster 1: Billing ledger forms with rich structural cues and shared boilerplate body
        TailClusterItem(
            item_id="bill-1",
            source="erp_gateway",
            section="ledger_reconciliation",
            headers=("QUARTERLY INVOICE LEDGER", "Account Payable"),
            structural_text="Ledger Code: LED-401 | Remittance Schedule",
            body_text="Standard processing notice for archival records and verification workflow.",
        ),
        TailClusterItem(
            item_id="bill-2",
            source="erp_gateway",
            section="ledger_reconciliation",
            headers=("QUARTERLY INVOICE LEDGER", "Account Payable"),
            structural_text="Ledger Code: LED-402 | Remittance Schedule",
            body_text="Standard processing notice for archival records and verification workflow.",
        ),
        # Cluster 2: Unheaded copyright/legal notices (empty structural fields; pure body distinguishing terms)
        TailClusterItem(
            item_id="legal-1",
            body_text="Proprietary copyright disclaimer: unauthorized redistribution or republication is strictly prohibited.",
        ),
        TailClusterItem(
            item_id="legal-2",
            body_text="Proprietary copyright disclaimer: unauthorized redistribution or republication violates license terms.",
        ),
        # Cluster 3: Gateway 403 refusal pages
        TailClusterItem(
            item_id="waf-1",
            source="edge_proxy",
            section="http_refusal",
            headers=("HTTP 403 FORBIDDEN", "Access Denied"),
            structural_text="Edge Status: HTTP 403 Challenge",
            body_text="Automated request blocked by perimeter firewall rate limiter.",
        ),
        TailClusterItem(
            item_id="waf-2",
            source="edge_proxy",
            section="http_refusal",
            headers=("HTTP 403 FORBIDDEN", "Access Denied"),
            structural_text="Edge Status: HTTP 403 Challenge",
            body_text="Automated request blocked by perimeter firewall rate limiter.",
        ),
    ]

    # Cluster explicitly by group or via triage_tail_items
    groups = [
        [items[0], items[1]],
        [items[2], items[3]],
        [items[4], items[5]],
    ]
    report = explain_tail_clusters(groups, top_k=5)
    assert report.total_items == 6
    assert report.cluster_count == 3

    item_by_id = {it.item_id: it for it in items}
    summary_by_member = {cid_key: s for s in report.clusters for cid_key in s.item_ids}

    bill_sum = summary_by_member["bill-1"]
    legal_sum = summary_by_member["legal-1"]
    waf_sum = summary_by_member["waf-1"]

    bill_struct_terms = {kw.term for kw in bill_sum.structural_keywords}
    assert {"invoice", "ledger", "remittance"} & bill_struct_terms

    # Legal notices lack structural text -> structural_keywords stays empty while body_keywords captures copyright terms.
    assert legal_sum.structural_keywords == ()
    legal_body_terms = {kw.term for kw in legal_sum.body_keywords}
    assert {"copyright", "redistribution", "republication"} & legal_body_terms

    waf_struct_terms = {kw.term for kw in waf_sum.structural_keywords}
    waf_body_terms = {kw.term for kw in waf_sum.body_keywords}
    assert {"403", "forbidden", "http_refusal"} & waf_struct_terms
    assert {"firewall", "perimeter", "limiter"} & waf_body_terms

    # Verify every keyword's provenance IDs and exact verbatim SnippetPointers.
    for summary in report.clusters:
        member_set = set(summary.item_ids)
        for kw in summary.structural_keywords + summary.body_keywords:
            assert isinstance(kw, ClusterKeyword)
            assert kw.item_ids
            assert set(kw.item_ids).issubset(member_set)
            assert kw.snippets
            for ptr in kw.snippets:
                assert isinstance(ptr, SnippetPointer)
                assert ptr.item_id in kw.item_ids
                src_text = _lookup_field_text(item_by_id[ptr.item_id], ptr.field)
                assert src_text[ptr.start : ptr.end] == ptr.snippet
                assert kw.term in ptr.snippet.lower()

        for ex_ptr in summary.exemplar_snippets:
            assert ex_ptr.item_id in member_set
            src_text = _lookup_field_text(item_by_id[ex_ptr.item_id], ex_ptr.field)
            assert src_text[ex_ptr.start : ex_ptr.end] == ex_ptr.snippet


def test_review_only_and_auto_promote_false_guards_enforced() -> None:
    items = [
        TailClusterItem(item_id="a1", structural_text="Header Alpha", body_text="alpha record"),
        TailClusterItem(item_id="a2", structural_text="Header Alpha", body_text="alpha record"),
    ]
    report = triage_tail_items(items, similarity_threshold=0.50)

    assert isinstance(report, TailTriageReport)
    assert report.auto_promote is False
    assert report.review_only is True
    assert len(report.clusters) == 1
    assert isinstance(report.clusters[0], TailClusterSummary)
    assert report.clusters[0].auto_promote is False
    assert report.clusters[0].review_only is True

    serialized = report.to_dict()
    assert serialized["auto_promote"] is False
    assert serialized["review_only"] is True
    assert serialized["clusters"][0]["auto_promote"] is False
    assert serialized["clusters"][0]["review_only"] is True

    # Attempting to bypass governance flags must fail fast with ValueError.
    with pytest.raises(ValueError, match="auto_promote"):
        TailClusterSummary(
            cluster_id="c0",
            medoid_item_id="a1",
            medoid_sha256=item_content_sha256(items[0]),
            item_ids=("a1",),
            item_count=1,
            structural_keywords=(),
            body_keywords=(),
            exemplar_snippets=(),
            auto_promote=True,
        )
    with pytest.raises(ValueError, match="review_only"):
        TailClusterSummary(
            cluster_id="c0",
            medoid_item_id="a1",
            medoid_sha256=item_content_sha256(items[0]),
            item_ids=("a1",),
            item_count=1,
            structural_keywords=(),
            body_keywords=(),
            exemplar_snippets=(),
            review_only=False,
        )
    with pytest.raises(ValueError, match="auto_promote"):
        TailTriageReport(
            total_items=0,
            cluster_count=0,
            similarity_threshold=0.8,
            clusters=(),
            auto_promote=True,
        )
    with pytest.raises(ValueError, match="review_only"):
        TailTriageReport(
            total_items=0,
            cluster_count=0,
            similarity_threshold=0.8,
            clusters=(),
            review_only=False,
        )


def test_empty_and_validation_edge_cases() -> None:
    empty = triage_tail_items([])
    assert empty.total_items == 0
    assert empty.cluster_count == 0
    assert empty.clusters == ()
    assert empty.auto_promote is False
    assert empty.review_only is True
    assert len(empty.report_digest) == 64

    assert cluster_tail_items([]) == ()

    with pytest.raises(ValueError, match="item_id"):
        TailClusterItem(item_id="  ")
    with pytest.raises(ValueError, match="non-finite"):
        TailClusterItem(item_id="bad", embedding=(1.0, float("nan")))
    with pytest.raises(ValueError, match="similarity_threshold"):
        cluster_tail_items([], similarity_threshold=0.0)
    with pytest.raises(ValueError, match="similarity_threshold"):
        cluster_tail_items([], similarity_threshold=1.2)
    with pytest.raises(ValueError, match="mix"):
        cluster_tail_items(
            [
                TailClusterItem(item_id="a", embedding=(1.0, 0.0)),
                TailClusterItem(item_id="b", body_text="no vec"),
            ]
        )
    with pytest.raises(ValueError, match="dimension mismatch"):
        cluster_tail_items(
            [
                TailClusterItem(item_id="a", embedding=(1.0, 0.0)),
                TailClusterItem(item_id="b", embedding=(1.0, 0.0, 0.0)),
            ]
        )
