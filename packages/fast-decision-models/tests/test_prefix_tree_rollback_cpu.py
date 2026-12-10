"""Pure-CPU regression tests for `fs-yme4`: PrefixTree.rollback_keys delegation & zero-orphan invariant."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import pytest

from fast_decision_models import GenRMScorer
from fast_decision_models.genrm import score_next_token_logprobs_mlx
from fast_decision_models.prefix_tree import (
    PrefixMatch as DecisionPrefixMatch,
    PrefixTree as DecisionPrefixTree,
    chain_key as decision_chain_key,
    payload_nbytes as decision_payload_nbytes,
    recommended_prefix_budget_bytes as decision_recommended_budget,
    snapshot_boundaries as decision_snapshot_boundaries,
)
from fast_shared.prefix_tree import (
    PrefixMatch as SharedPrefixMatch,
    PrefixTree as SharedPrefixTree,
    chain_key as shared_chain_key,
    payload_nbytes as shared_payload_nbytes,
    recommended_prefix_budget_bytes as shared_recommended_budget,
    snapshot_boundaries as shared_snapshot_boundaries,
)

from test_genrm_prefix_tree_cpu import _make_fake_engine


@pytest.fixture(autouse=True)
def _force_mlx_cpu() -> Any:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev_dev)


def _assert_tree_invariants(tree: DecisionPrefixTree) -> None:
    """Assert exact byte accounting, parent-child refcounts, and zero snapshot-less orphan nodes."""
    with tree._lock:
        actual_bytes = sum(node.total_bytes for node in tree._nodes.values())
        assert tree._bytes_held == actual_bytes
        assert 0 <= tree._bytes_held <= tree.byte_budget

        expected_children: dict[str, int] = {k: 0 for k in tree._nodes}
        for key, node in tree._nodes.items():
            assert node.snapshot is not None, f"Orphan snapshot-less node leaked in PrefixTree: {key}"
            if node.parent is not None:
                assert node.parent in tree._nodes, f"Stranded node {key} missing parent {node.parent}"
                expected_children[node.parent] += 1
        for key, cnt in expected_children.items():
            assert tree._nodes[key].children == cnt, (
                f"Refcount drift on {key}: stored={tree._nodes[key].children} expected={cnt}"
            )
    assert tree.node_count == tree.snapshot_count


def test_decision_prefix_tree_delegates_to_fast_shared_cpu() -> None:
    """`fast_decision_models.prefix_tree` re-exports canonical `fast_shared.prefix_tree` symbols directly."""
    import fast_decision_models

    assert DecisionPrefixTree is SharedPrefixTree
    assert fast_decision_models.PrefixTree is SharedPrefixTree
    assert fast_decision_models.PrefixMatch is SharedPrefixMatch
    assert fast_decision_models.recommended_prefix_budget_bytes is shared_recommended_budget
    assert DecisionPrefixMatch is SharedPrefixMatch
    assert decision_chain_key is shared_chain_key
    assert decision_payload_nbytes is shared_payload_nbytes
    assert decision_recommended_budget is shared_recommended_budget
    assert decision_snapshot_boundaries is shared_snapshot_boundaries

    tree = DecisionPrefixTree(chunk_tokens=4, byte_budget=512)
    assert isinstance(tree, SharedPrefixTree)
    assert callable(getattr(tree, "rollback_keys", None))

    k0 = tree.insert(parent=None, tokens=[1, 2, 3, 4], depth=1, chunk=b"a" * 200)
    k1 = tree.insert(parent=k0, tokens=[5, 6, 7, 8], depth=2, chunk=b"b" * 200)
    assert k0 is not None and k1 is not None
    assert tree.bytes_held == 400 and tree.node_count == 2

    # Oversized snapshot fails attach_snapshot and rolls back both keys cleanly.
    ok = tree.attach_snapshot(k1, b"s" * 200, keeping_chain_to=k1, rollback_keys_on_fail=[k0, k1])
    assert ok is False
    assert tree.node_count == 0
    assert tree.snapshot_count == 0
    assert tree.bytes_held == 0


def test_genrm_attach_snapshot_budget_failure_rolls_back_zero_orphans_cpu() -> None:
    """When KV chunk fits but GDN snapshot exceeds `byte_budget`, `GenRMScorer` rolls back leaving 0 orphans."""
    eng = _make_fake_engine(exact_int8_gdn=False)
    cands = [[10, 11], [20, 21]]
    seq = [101 + (i % 80) for i in range(64 * 3 + 12)]

    # Measure exact per-chunk KV bytes and GDN snapshot bytes using a generous probe tree.
    probe_tree = DecisionPrefixTree(chunk_tokens=64, byte_budget=16 << 20, admission_min_hits=1)
    ref_probs = score_next_token_logprobs_mlx(
        eng, [seq], cands, prefix_tree=probe_tree, compress_gdn_prefix_int8=False
    )
    assert probe_tree.node_count == 3 and probe_tree.snapshot_count == 3
    with probe_tree._lock:
        sample_node = next(iter(probe_tree._nodes.values()))
        kv_bytes = int(sample_node.chunk_bytes)
        snap_bytes = int(sample_node.snapshot_bytes)
    assert kv_bytes > 0 and snap_bytes > 0

    # Case 1: Budget fits KV chunk (kv_bytes) but NOT KV + snapshot (kv_bytes + snap_bytes).
    # Without rollback_keys this leaked 1 orphan snapshot-less node per prompt!
    tight_budget = kv_bytes + (snap_bytes // 2)
    tree_tight = DecisionPrefixTree(chunk_tokens=64, byte_budget=tight_budget, admission_min_hits=1)
    got_tight = score_next_token_logprobs_mlx(
        eng, [seq], cands, prefix_tree=tree_tight, compress_gdn_prefix_int8=False
    )
    assert max(abs(a - b) for a, b in zip(ref_probs[0], got_tight[0], strict=True)) == 0.0
    assert tree_tight.node_count == 0
    assert tree_tight.snapshot_count == 0
    assert tree_tight.bytes_held == 0
    _assert_tree_invariants(tree_tight)

    # Case 2: Budget fits exactly 1 full chunk+snapshot + 2nd chunk KV only (fails 2nd snapshot).
    # Chunk 0 must survive intact with its snapshot; chunk 1 must roll back with 0 orphans.
    one_plus_kv_budget = (kv_bytes + snap_bytes) + kv_bytes + (snap_bytes // 2)
    tree_partial = DecisionPrefixTree(chunk_tokens=64, byte_budget=one_plus_kv_budget, admission_min_hits=1)
    got_partial = score_next_token_logprobs_mlx(
        eng, [seq], cands, prefix_tree=tree_partial, compress_gdn_prefix_int8=False
    )
    assert max(abs(a - b) for a, b in zip(ref_probs[0], got_partial[0], strict=True)) == 0.0
    assert tree_partial.node_count == 1
    assert tree_partial.snapshot_count == 1
    assert tree_partial.bytes_held == kv_bytes + snap_bytes
    _assert_tree_invariants(tree_partial)


@pytest.mark.parametrize("batch_size", [16, 32])
def test_genrm_repeated_b16_b32_rollbacks_and_evictions_zero_orphans_cpu(batch_size: int) -> None:
    """Repeated B=16/32 scoring under tight budget with rollbacks + evictions leaks 0 orphan nodes."""
    eng_probe = _make_fake_engine(exact_int8_gdn=True)
    probe_tree = DecisionPrefixTree(chunk_tokens=64, byte_budget=16 << 20, admission_min_hits=1)
    base_item = {
        "context": " ".join(f"tok_{k}" for k in range(210)),
        "query": "Check claim.",
        "response": "Claim 0 holds.",
    }
    with GenRMScorer(engine=eng_probe, prefix_tree=probe_tree) as probe_scorer:
        _ = probe_scorer.score_ragtruth_faithfulness([base_item])
    with probe_tree._lock:
        node_sample = next(iter(probe_tree._nodes.values()))
        kv_b = int(node_sample.chunk_bytes)
        snap_b = int(node_sample.snapshot_bytes)
    full_node_b = kv_b + snap_b

    # Budget fits 2 full nodes + half a snapshot, guaranteeing repeated mid-chain attach_snapshot
    # failures AND LRU leaf evictions across distinct + shared passages at B=16 and B=32.
    tight_budget = 2 * full_node_b + kv_b + (snap_b // 2)

    items = [
        {
            "context": " ".join(f"doc{i % 6}_w{k}" for k in range(210)),
            "query": f"Audit item {i}",
            "response": f"Claim {i} details " + " ".join(f"x{i}_{j}" for j in range(5)),
        }
        for i in range(batch_size)
    ]

    eng_ref = _make_fake_engine(exact_int8_gdn=True)
    with GenRMScorer(engine=eng_ref, batch_size=1) as ref_scorer:
        ref_scores = ref_scorer.score_ragtruth_faithfulness(items)

    eng_test = _make_fake_engine(exact_int8_gdn=True)
    tight_tree = DecisionPrefixTree(chunk_tokens=64, byte_budget=tight_budget, admission_min_hits=1)
    with GenRMScorer(
        engine=eng_test,
        batch_size=batch_size,
        prefix_tree=tight_tree,
        prefix_profile="interactive",
    ) as scorer:
        for _round in range(2):
            got_scores = scorer.score_ragtruth_faithfulness(items)
            assert max(abs(a - b) for a, b in zip(ref_scores, got_scores, strict=True)) == 0.0
            _assert_tree_invariants(tight_tree)
            assert tight_tree.bytes_held <= tight_budget
            assert tight_tree.node_count == tight_tree.snapshot_count
        assert tight_tree.evicted_nodes > 0
