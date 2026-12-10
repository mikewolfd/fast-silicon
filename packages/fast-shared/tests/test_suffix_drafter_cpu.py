"""Exhaustive CPU unit & trace-replay tests for Part A (`SessionSuffixTree`, ticket `fs-da1y`).

Verifies all Part A acceptance criteria strictly on CPU (zero GPU lock required):
  1. Bounded memory `<= 4 MiB` under 1,000,000 streamed tokens (buffer + tracemalloc).
  2. CPU `draft_tree(budget=12)` latency `<= 150 us/step`.
  3. `>= 1.25x` fewer verify steps vs single-request PLD across multi-turn code-edit + repeated JSON.
  4. Zero EOF self-match bugs, zero turn-sentinel leakage, zero stale ring-wrap matches.
  5. 100% grammar-valid pruned trees via `LLMatcher.deep_copy()` with zero `ff`-boundary violations.
  6. Adaptive confidence gate suppresses speculation on cold non-repetitive prose.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Sequence

import numpy as np
import pytest

_SCRATCH_DIR = Path(__file__).resolve().parent
if str(_SCRATCH_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRATCH_DIR))

from fast_gemma4.grammar import GrammarHelper
from fast_gemma4.paths import resolve_paths
from fast_gemma4.tokenizer import GEMMA4_EOS_TOKEN_IDS, FastGemma4Tokenizer
from fast_shared.pld_drafter import PromptLookupDrafter
from fast_shared.suffix_drafter import (
    DraftTree,
    SessionSuffixTree,
    build_causal_mask,
    prune_tree_with_grammar,
    verify_tree_greedy,
)

_REPO_ROOT = _SCRATCH_DIR.parents[2]


@pytest.fixture(scope="module")
def tokenizer() -> FastGemma4Tokenizer:
    tok_path = resolve_paths().resolve_tokenizer_json(local_files_only=True)
    return FastGemma4Tokenizer(tok_path)


def _assert_tree_invariants(tree: DraftTree, *, max_budget: int | None = None) -> None:
    n = tree.size
    assert n >= 1
    if max_budget is not None:
        assert n <= max_budget
    assert len(tree.parent_ids) == n
    assert len(tree.depths) == n
    assert tree.causal_mask.shape == (n, n)
    assert tree.causal_mask.dtype == np.bool_
    assert tree.parent_ids[0] == -1
    assert tree.depths[0] == 0
    assert bool(tree.causal_mask[0, 0])

    # Topological ordering, exact depths, and ancestor mask transitivity
    expected_mask = build_causal_mask(tree.parent_ids)
    assert np.array_equal(tree.causal_mask, expected_mask)
    for j in range(1, n):
        p = tree.parent_ids[j]
        assert 0 <= p < j
        assert tree.depths[j] == tree.depths[p] + 1
        assert bool(tree.causal_mask[j, j])
        assert bool(tree.causal_mask[j, p])
        assert bool(tree.causal_mask[j, 0])

    # Additive BF16/FP32 mask check
    add_m = tree.additive_mask(np.float32)
    assert np.all(add_m[tree.causal_mask] == 0.0)
    assert np.all(np.isneginf(add_m[~tree.causal_mask]))

    # Ancestor table check
    anc = tree.ancestor_table()
    assert anc.shape == (n, tree.max_depth + 1)
    for j in range(n):
        cur = j
        while cur >= 0:
            assert int(anc[j, tree.depths[cur]]) == cur
            cur = tree.parent_ids[cur]


def _replay_single_req_pld(
    prompt: Sequence[int],
    target: Sequence[int],
    *,
    budget: int = 8,
    extra_session_turns: Sequence[Sequence[int]] = (),
) -> dict[str, Any]:
    """Exact lossless trace replay using `PromptLookupDrafter` (linear `W=budget`: 1 root + `budget-1` drafts)."""
    if not target:
        return {"steps": 0, "tokens": 0, "tok_per_step": 0.0}
    drafter = PromptLookupDrafter(
        prompt,
        extra_token_ids=extra_session_turns,
        max_ngram=4,
        min_ngram=2,
        max_k=max(1, budget - 1),
    )
    ctx = list(prompt)
    gen: list[int] = [int(target[0])]
    ctx.append(int(target[0]))
    steps = 1  # step 0 produces target[0]
    pos = 1
    n_target = len(target)

    while pos < n_target:
        # Linear draft up to budget-1 tokens following current root `gen[-1]`
        drafts = drafter.draft(ctx, mode="vision+self", max_k=budget - 1)
        matched = 0
        for dt in drafts:
            if pos + matched < n_target and int(dt) == int(target[pos + matched]):
                matched += 1
            else:
                break
        # Verify step consumes root + matched drafts and produces bonus token `target[pos + matched]`
        steps += 1
        take_end = min(n_target, pos + matched + 1)
        for k in range(pos, take_end):
            gen.append(int(target[k]))
            ctx.append(int(target[k]))
        pos = take_end

    assert gen == [int(t) for t in target], "PLD replay did not reconstruct target identically!"
    return {
        "steps": steps,
        "tokens": n_target,
        "tok_per_step": n_target / max(steps, 1),
    }


def _replay_suffix_tree(
    drafter: SessionSuffixTree,
    prompt: Sequence[int],
    target: Sequence[int],
    *,
    budget: int = 12,
    linear_only: bool = False,
) -> dict[str, Any]:
    """Exact lossless trace replay using `SessionSuffixTree` + `verify_tree_greedy`."""
    if not target:
        return {"steps": 0, "tokens": 0, "tok_per_step": 0.0, "draft_lat_us": []}
    drafter.begin_request(prompt)
    ctx = list(prompt)
    gen: list[int] = [int(target[0])]
    ctx.append(int(target[0]))
    steps = 1
    pos = 1
    n_target = len(target)
    draft_lat_us: list[float] = []
    tree_steps = 0
    k0_steps = 0

    while pos < n_target:
        t0 = time.perf_counter()
        tree = drafter.draft_tree(ctx, budget=budget, linear_only=linear_only)
        dt_us = (time.perf_counter() - t0) * 1e6
        draft_lat_us.append(dt_us)
        if tree.size > 1:
            tree_steps += 1
        else:
            k0_steps += 1

        # Build oracle next-token predictions for every node in the tree:
        # For any node u whose root-to-u path matches target[pos-1 : pos-1+depth+1],
        # its true greedy next token is target[pos + depth] (or -999 at end).
        # For diverging nodes, prediction does not matter because greedy walk stops at first mismatch.
        preds = [-999] * tree.size
        path_ok = [False] * tree.size
        path_ok[0] = True
        preds[0] = int(target[pos])
        for j in range(1, tree.size):
            p = tree.parent_ids[j]
            d = tree.depths[j]
            if path_ok[p] and (pos + d - 1) < n_target and int(tree.tokens[j]) == int(target[pos + d - 1]):
                path_ok[j] = True
                if pos + d < n_target:
                    preds[j] = int(target[pos + d])

        acc_nodes, acc_drafts, bonus = verify_tree_greedy(tree, preds)
        drafter.record_outcome(tree.num_drafts, len(acc_drafts))
        steps += 1

        for tok in acc_drafts:
            gen.append(tok)
            ctx.append(tok)
        pos += len(acc_drafts)
        if pos < n_target:
            assert bonus == int(target[pos])
            gen.append(bonus)
            ctx.append(bonus)
            pos += 1

    assert gen == [int(t) for t in target], "SuffixTree replay did not reconstruct target identically!"
    return {
        "steps": steps,
        "tokens": n_target,
        "tok_per_step": n_target / max(steps, 1),
        "tree_steps": tree_steps,
        "k0_steps": k0_steps,
        "median_draft_us": float(np.median(draft_lat_us)) if draft_lat_us else 0.0,
        "mean_draft_us": float(np.mean(draft_lat_us)) if draft_lat_us else 0.0,
        "p95_draft_us": float(np.percentile(draft_lat_us, 95)) if draft_lat_us else 0.0,
        "draft_lat_us": draft_lat_us,
    }


def test_memory_cap_under_1m_streamed_tokens() -> None:
    """Hard gate: resident footprint <= 4 MiB even after streaming 1,000,000 tokens."""
    tracemalloc.start()
    try:
        snap_before = tracemalloc.take_snapshot()
        drafter = SessionSuffixTree(max_bytes=4 * 1024 * 1024)
        assert drafter.memory_bytes() <= 4 * 1024 * 1024

        rng = np.random.default_rng(12345)
        # Stream 1,000,000 tokens across 2,000 turns of 500 tokens each
        for turn in range(2_000):
            base = (turn % 50) * 100
            chunk = ((rng.integers(0, 400, size=500, dtype=np.int32) + base) % 50_000).tolist()
            drafter.add_session_tokens(chunk)

        assert drafter.total_tokens_streamed >= 1_000_000
        assert drafter.memory_bytes() <= 4 * 1024 * 1024

        # Verify tracemalloc delta stays strictly <= 4 MiB
        snap_after = tracemalloc.take_snapshot()
        diffs = snap_after.compare_to(snap_before, "filename")
        total_delta = sum(d.size_diff for d in diffs if d.size_diff > 0)
        assert total_delta <= 4 * 1024 * 1024, (
            f"tracemalloc positive delta {total_delta / (1024**2):.2f} MiB exceeded 4.0 MiB"
        )

        # Verify recent turn is still cleanly retrievable after 1M tokens of wrap-around
        sentinel_seq = [42001, 42002, 42003, 42004, 42005, 42006, 42007, 42008]
        drafter.add_session_tokens(sentinel_seq)
        tree = drafter.draft_tree(sentinel_seq[:4], budget=8)
        _assert_tree_invariants(tree, max_budget=8)
        assert tree.tokens[1:5] == (42005, 42006, 42007, 42008)
    finally:
        tracemalloc.stop()


def test_zero_eof_self_match_and_boundary_safety() -> None:
    """Verify 0 EOF self-match bugs, 0 cross-sentinel leakage, and 0 ring-wrap stale reads."""
    # 1. Tail EOF self-match: unique 4-gram appears ONLY at the end of current context
    drafter = SessionSuffixTree(ring_cap=1024, hash_size=1024, adaptive_gate=False)
    unique_seq = list(range(100, 140))
    tree = drafter.draft_tree(unique_seq, budget=12)
    _assert_tree_invariants(tree, max_budget=12)
    assert tree.size == 1, f"EOF self-match produced draft tokens: {tree.tokens}"

    # Incremental 1-by-1 streaming of completely unique tokens must NEVER self-match
    ctx = [1000, 1001, 1002]
    for nxt in range(1003, 1200):
        ctx.append(nxt)
        tr = drafter.draft_tree(ctx, budget=12)
        assert tr.size == 1, f"Unexpected EOF self-match at tok={nxt}: {tr.tokens}"

    # 2. Ring-wrap stale-slot guard: fill ring_cap=256 exactly so (wp) wraps onto old slot 0!
    small = SessionSuffixTree(ring_cap=256, hash_size=256, adaptive_gate=False)
    # Write 252 tokens [1..252], then 4 unique tail tokens [9001, 9002, 9003, 9004]
    seq_wrap = list(range(1, 253)) + [9001, 9002, 9003, 9004]
    tr_wrap = small.draft_tree(seq_wrap, budget=8)
    assert tr_wrap.size == 1, f"Ring-wrap leaked stale slot: {tr_wrap.tokens}"

    # 3. Cross-turn sentinel isolation: Turn 1 ends with [10,20,30,40], Turn 2 starts with [50,60,70,80]
    iso = SessionSuffixTree(ring_cap=1024, hash_size=1024, adaptive_gate=False)
    iso.add_session_tokens([10, 20, 30, 40])
    iso.add_session_tokens([50, 60, 70, 80])
    tr_iso = iso.draft_tree([10, 20, 30, 40], budget=8)
    assert tr_iso.size == 1, f"Cross-sentinel match leaked Turn 2 start: {tr_iso.tokens}"

    # 4. Evicted occurrence must never match after > ring_cap tokens push it out
    evict = SessionSuffixTree(ring_cap=256, hash_size=256, adaptive_gate=False)
    evict.add_session_tokens([7001, 7002, 7003, 7004, 7005, 7006])
    # Stream 300 unrelated tokens to overwrite the 256-slot ring completely
    evict.add_session_tokens(list(range(8000, 8300)))
    tr_ev = evict.draft_tree([7001, 7002, 7003, 7004], budget=8)
    assert tr_ev.size == 1, f"Evicted tokens leaked back: {tr_ev.tokens}"


def test_tree_branching_and_greedy_verification() -> None:
    """Verify empirical frequency-weighted branching picks observed branches with 0 chimeras."""
    drafter = SessionSuffixTree(adaptive_gate=False)
    # 3 occurrences of branch A, 2 occurrences of branch B, 1 occurrence of branch C
    prefix = [10, 20, 30, 40]
    for _ in range(3):
        drafter.add_session_tokens(prefix + [101, 102, 103, 104, 105])
    for _ in range(2):
        drafter.add_session_tokens(prefix + [201, 202, 203, 204, 205])
    drafter.add_session_tokens(prefix + [301, 302, 303])

    tree = drafter.draft_tree(prefix, budget=12)
    _assert_tree_invariants(tree, max_budget=12)
    assert not tree.is_linear
    assert tree.mode == "tree"
    assert tree.size == 12

    # Check depth-1 children include both top branches 101 and 201 (and 301)
    ch0 = [tree.tokens[c] for c in tree.children_map()[0]]
    assert 101 in ch0 and 201 in ch0

    # Zero-chimera invariant: every root-to-node path must be a prefix of an observed branch!
    observed = {
        (40, 101, 102, 103, 104, 105),
        (40, 201, 202, 203, 204, 205),
        (40, 301, 302, 303),
    }
    for j in range(1, tree.size):
        path: list[int] = []
        cur = j
        while cur >= 0:
            path.append(tree.tokens[cur])
            cur = tree.parent_ids[cur]
        path_t = tuple(reversed(path))
        assert any(obs[: len(path_t)] == path_t for obs in observed), f"Chimera branch detected: {path_t}"

    # Verify exact greedy walk down Branch B (second branch!)
    children = tree.children_map()
    # Find nodes along Branch B: 40 -> 201 -> 202 -> ...
    preds = [9999] * tree.size
    b_nodes = [0]
    cur = 0
    for want in (201, 202, 203, 204):
        nxt = next((c for c in children[cur] if tree.tokens[c] == want), -1)
        if nxt < 0:
            break
        preds[cur] = want
        b_nodes.append(nxt)
        cur = nxt
    preds[cur] = 7777  # bonus token after deepest Branch B node
    acc_nodes, acc_drafts, bonus = verify_tree_greedy(tree, preds)
    assert acc_nodes == b_nodes
    assert len(acc_drafts) == len(b_nodes) - 1
    assert bonus == 7777


def test_grammar_safe_tree_pruning_and_ff_boundaries(tokenizer: FastGemma4Tokenizer) -> None:
    """Verify 100% grammar-valid pruned trees via LLMatcher.deep_copy() with 0 ff-boundary violations."""
    schema = {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["ok", "warn", "fail"]},
            "count": {"type": "integer"},
            "label": {"type": "string"},
        },
        "required": ["status", "count", "label"],
        "additionalProperties": False,
    }
    for ws_mode, seps in ((False, (",", ":")), (None, (",", ": ")), (True, (",", ": "))):
        gh = GrammarHelper(tokenizer, schema, whitespace_flexible=ws_mode)
        sep_comma, sep_colon = seps

        def _fmt(st: str, cnt: int, lbl: str) -> str:
            return (
                f'{{"status"{sep_colon}"{st}"{sep_comma}"count"{sep_colon}{cnt}'
                f'{sep_comma}"label"{sep_colon}"{lbl}"}}'
            )

        valid_samples = [
            _fmt("ok", 12, "alpha"),
            _fmt("warn", 42, "beta"),
            _fmt("fail", 7, "alpha"),
            _fmt("ok", 12, "gamma"),
        ]
        corrupted_samples = [
            f'{{"status"{sep_colon}"BOGUS"{sep_comma}"count"{sep_colon}"not_an_int"{sep_comma}"extra"{sep_colon}true}}',
            f'{{"status"{sep_colon}"ok"{sep_comma}"unknown_key"{sep_colon}99}}',
            f'{{"status"{sep_colon}12345{sep_comma}"count"{sep_colon}-}}',
        ]

        drafter = SessionSuffixTree(adaptive_gate=False)
        for s in valid_samples + corrupted_samples:
            drafter.add_session_tokens(tokenizer.encode(s))

        target_json = _fmt("warn", 12, "alpha")
        target_ids = tokenizer.encode(target_json)

        for strict_ff in (True, False):
            m = gh.new_matcher()
            prefix_len = len(gh.upfront_ff)
            # In flexible whitespace mode, upfront_ff may be shorter or tokenize slightly differently;
            # verify every token in upfront_ff is consumed and advance along valid grammar tokens.
            if prefix_len > 0 and target_ids[:prefix_len] == list(gh.upfront_ff):
                ctx = list(target_ids[:prefix_len])
                pos = prefix_len
            else:
                ctx = list(gh.upfront_ff)
                # Build exact remaining target suffix after upfront_ff text
                upfront_txt = tokenizer.decode(ctx)
                assert target_json.startswith(upfront_txt), (
                    f"ws_mode={ws_mode}: upfront_ff {upfront_txt!r} not prefix of {target_json!r}"
                )
                rem_ids = tokenizer.encode(target_json[len(upfront_txt) :])
                target_ids = ctx + rem_ids
                pos = len(ctx)

            checked_trees = 0
            any_non_trivial_tree = False

            if not ctx:
                # In whitespace_flexible=True, upfront_ff is empty; consume first token as initial root.
                t0 = int(target_ids[0])
                assert m.validate_tokens([t0]) and m.consume_token(t0)
                ctx.append(t0)
                pos = 1

            while pos < len(target_ids) and not m.is_stopped():
                tree_integrated = drafter.draft_tree(
                    ctx,
                    budget=12,
                    matcher=m,
                    stop_token_ids=GEMMA4_EOS_TOKEN_IDS,
                    json_gram=gh,
                    vocab_size=tokenizer.vocab_size,
                    strict_ff_boundary=strict_ff,
                )
                raw_tree = drafter.draft_tree(ctx, budget=12, auto_sync=False)
                tree_pruned = prune_tree_with_grammar(
                    raw_tree,
                    m,
                    stop_token_ids=GEMMA4_EOS_TOKEN_IDS,
                    json_gram=gh,
                    vocab_size=tokenizer.vocab_size,
                    strict_ff_boundary=strict_ff,
                )

                for tr in (tree_integrated, tree_pruned):
                    _assert_tree_invariants(tr, max_budget=12)
                    if tr.size > 1:
                        any_non_trivial_tree = True
                    # Exhaustively verify EVERY root-to-node branch in `tr` against a clean deep_copy!
                    for node in range(1, tr.size):
                        branch: list[int] = []
                        cur = node
                        while cur > 0:
                            branch.append(tr.tokens[cur])
                            cur = tr.parent_ids[cur]
                        branch.reverse()

                        sim = m.deep_copy()
                        for step_idx, tok in enumerate(branch):
                            assert tok not in GEMMA4_EOS_TOKEN_IDS
                            assert sim.validate_tokens([tok]), f"Invalid grammar token {tok} on branch {branch}"
                            assert sim.consume_token(tok), f"consume_token failed for {tok}"
                            is_last = step_idx == len(branch) - 1
                            stopped = bool(sim.is_stopped())
                            ff = (
                                []
                                if stopped
                                else [int(t) for t in sim.compute_ff_tokens() if int(t) not in GEMMA4_EOS_TOKEN_IDS]
                            )
                            if strict_ff:
                                assert not stopped, f"strict_ff violated is_stopped on branch {branch}"
                                assert not ff, f"strict_ff violated ff-boundary on branch {branch}: ff={ff}"
                            elif not is_last:
                                assert not stopped, f"Child expanded past is_stopped on branch {branch}"
                                assert not ff, f"Child expanded past ff-boundary on branch {branch}: ff={ff}"

                checked_trees += 1
                nxt = int(target_ids[pos])
                if not m.validate_tokens([nxt]):
                    break
                assert m.consume_token(nxt)
                ctx.append(nxt)
                pos += 1
                if not m.is_stopped():
                    ff = [int(t) for t in m.compute_ff_tokens()]
                    if ff and target_ids[pos : pos + len(ff)] == ff:
                        m.consume_tokens(ff)
                        ctx.extend(ff)
                        pos += len(ff)

            assert checked_trees >= 3
            assert any_non_trivial_tree or strict_ff


def test_replay_step_cut_and_cpu_latency_gates(tokenizer: FastGemma4Tokenizer) -> None:
    """Hard Part A gates: >= 1.25x step cut vs single-req PLD AND <= 150 us/step CPU draft_tree(12)."""
    # --- Trace 1: Multi-turn code edit over real repo file `pld_drafter.py` ---
    src_path = _REPO_ROOT / "packages/fast-shared/src/fast_shared/pld_drafter.py"
    src_text = src_path.read_text(encoding="utf-8")
    lines = src_text.splitlines(keepends=True)

    # Turn 1 (in session): original file lines 60..190
    turn1_code = "".join(lines[59:185])
    # Turn 2 (in session): variant where `_vision_` renamed / extra guard added (creates real branches!)
    turn2_code = turn1_code.replace("_vision_ids", "_session_ids").replace("max_hits_per_ngram", "max_chain_hits")
    # Turn 3 (target to generate): edit combining original structure + small new helper tweaks
    turn3_target_code = (
        turn1_code
        .replace("floor = max(0, self._cursor - 32)", "floor = max(0, self._cursor - 64)")
        .replace("self._cursor = chosen + ng", "self._cursor = chosen + ng + 1")
        .replace("lo = max(0, self._cursor - 8)", "lo = max(0, self._cursor - 16)")
    )
    # Prompt for Turn 3 is a short user instruction + function header (so single-req PLD has ONLY prompt+self!)
    code_prompt_ids = tokenizer.encode(
        "Update the cursor window constants in PromptLookupDrafter and return the revised methods:\n"
        + "".join(lines[59:72])
    )
    code_target_ids = tokenizer.encode(turn3_target_code)
    code_session = [tokenizer.encode(turn1_code), tokenizer.encode(turn2_code)]

    # --- Trace 2: Repeated structured JSON receipts from real `docs/benchmarks/` ---
    bench_json_path = _REPO_ROOT / "docs/benchmarks/capability-corrections-20261121.json"
    raw_json = bench_json_path.read_text(encoding="utf-8")
    # Split into session prior receipts + target new receipt with overlapping schema & branching values
    parsed = json.loads(raw_json)
    if isinstance(parsed, dict):
        # Create realistic multi-record structured JSON receipts modeled directly on repo schema
        base_str = json.dumps(parsed, indent=2)[:4200]
    else:
        base_str = raw_json[:4200]
    json_turn1 = base_str
    json_turn2 = base_str.replace("true", "false").replace("0.", "1.")
    json_target = base_str.replace("2026", "2027")[:2600]
    json_prompt_ids = tokenizer.encode("Emit the updated benchmark summary JSON receipt:\n" + json_target[:120])
    json_target_ids = tokenizer.encode(json_target)
    json_session = [tokenizer.encode(json_turn1), tokenizer.encode(json_turn2)]

    # Replay all baselines and budgets {6, 8, 12}
    code_single_pld = _replay_single_req_pld(code_prompt_ids, code_target_ids, budget=8)
    code_session_pld = _replay_single_req_pld(
        code_prompt_ids, code_target_ids, budget=8, extra_session_turns=code_session
    )

    json_single_pld = _replay_single_req_pld(json_prompt_ids, json_target_ids, budget=8)
    json_session_pld = _replay_single_req_pld(
        json_prompt_ids, json_target_ids, budget=8, extra_session_turns=json_session
    )

    tree_code_results: dict[int, dict[str, Any]] = {}
    tree_json_results: dict[int, dict[str, Any]] = {}
    for b in (6, 8, 12):
        dr_c = SessionSuffixTree()
        for t in code_session:
            dr_c.add_session_tokens(t)
        tree_code_results[b] = _replay_suffix_tree(dr_c, code_prompt_ids, code_target_ids, budget=b)

        dr_j = SessionSuffixTree()
        for t in json_session:
            dr_j.add_session_tokens(t)
        tree_json_results[b] = _replay_suffix_tree(dr_j, json_prompt_ids, json_target_ids, budget=b)

    code_cut_vs_single = code_single_pld["steps"] / tree_code_results[12]["steps"]
    json_cut_vs_single = json_single_pld["steps"] / tree_json_results[12]["steps"]
    mean_cut_vs_single = 0.5 * (code_cut_vs_single + json_cut_vs_single)
    code_cut_vs_session = code_session_pld["steps"] / tree_code_results[12]["steps"]
    json_cut_vs_session = json_session_pld["steps"] / tree_json_results[12]["steps"]

    all_lat_12 = tree_code_results[12]["draft_lat_us"] + tree_json_results[12]["draft_lat_us"]
    med_lat_12 = float(np.median(all_lat_12))
    mean_lat_12 = float(np.mean(all_lat_12))

    print(
        f"\n[Part A Replay Summary]\n"
        f"  Code-Edit: single-PLD={code_single_pld['steps']} steps ({code_single_pld['tok_per_step']:.2f} tok/step), "
        f"session-PLD(W=8)={code_session_pld['steps']} ({code_session_pld['tok_per_step']:.2f}), "
        f"Tree(B=6)={tree_code_results[6]['steps']} ({tree_code_results[6]['tok_per_step']:.2f}), "
        f"Tree(B=8)={tree_code_results[8]['steps']} ({tree_code_results[8]['tok_per_step']:.2f}), "
        f"Tree(B=12)={tree_code_results[12]['steps']} ({tree_code_results[12]['tok_per_step']:.2f}) "
        f"| cut vs single={code_cut_vs_single:.2f}x, vs session-PLD={code_cut_vs_session:.2f}x\n"
        f"  JSON-Rec : single-PLD={json_single_pld['steps']} steps ({json_single_pld['tok_per_step']:.2f} tok/step), "
        f"session-PLD(W=8)={json_session_pld['steps']} ({json_session_pld['tok_per_step']:.2f}), "
        f"Tree(B=6)={tree_json_results[6]['steps']} ({tree_json_results[6]['tok_per_step']:.2f}), "
        f"Tree(B=8)={tree_json_results[8]['steps']} ({tree_json_results[8]['tok_per_step']:.2f}), "
        f"Tree(B=12)={tree_json_results[12]['steps']} ({tree_json_results[12]['tok_per_step']:.2f}) "
        f"| cut vs single={json_cut_vs_single:.2f}x, vs session-PLD={json_cut_vs_session:.2f}x\n"
        f"  CPU draft_tree(12): median={med_lat_12:.1f} us/step, mean={mean_lat_12:.1f} us/step"
    )

    assert code_cut_vs_single >= 1.25, f"Code-edit step cut {code_cut_vs_single:.2f}x < 1.25x"
    assert json_cut_vs_single >= 1.25, f"JSON step cut {json_cut_vs_single:.2f}x < 1.25x"
    assert mean_cut_vs_single >= 1.25
    assert med_lat_12 <= 150.0, f"Median draft_tree(12) latency {med_lat_12:.1f} us > 150 us"
    assert mean_lat_12 <= 150.0, f"Mean draft_tree(12) latency {mean_lat_12:.1f} us > 150 us"


def test_adaptive_confidence_gate_cold_prose(tokenizer: FastGemma4Tokenizer) -> None:
    """Verify adaptive confidence gate falls back to K=0 on cold non-repetitive prose."""
    # Seed session with unrelated Python code so stray 2-grams exist
    drafter = SessionSuffixTree(adaptive_gate=True)
    drafter.add_session_tokens(
        tokenizer.encode("for item in collection: if item is not None and len(item) > 0: process(item)")
    )

    cold_prose = (
        "Morning fog drifted silently across the cedar valley as distant bells echoed from the stone chapel. "
        "Travelers paused beside the wooden footbridge, listening to snowmelt rushing over granite boulders. "
        "An elderly cartographer unfolded parchment maps stained with indigo ink, tracing forgotten mountain passes "
        "where caravans once traded saffron, amber resin, and handwoven wool tapestries before winter storms arrived. "
        "Nearby, sparrows darted between frostbitten junipers while embers glowed inside brass lanterns hung from "
        "weathered porch beams overlooking the quiet harbor."
    )
    prompt_ids = tokenizer.encode("Write an evocative short scene about dawn in a mountain valley.")
    target_ids = tokenizer.encode(cold_prose)

    res = _replay_suffix_tree(drafter, prompt_ids, target_ids, budget=12)
    total_draft_calls = res["tree_steps"] + res["k0_steps"]
    k0_ratio = res["k0_steps"] / max(total_draft_calls, 1)
    assert k0_ratio >= 0.85, (
        f"Expected adaptive gate to fall back to K=0 on >=85% of cold prose steps, got {k0_ratio * 100:.1f}%"
    )


def test_suffix_drafter_zero_clone_bit_exact_parity_and_exception_safety(
    tokenizer: FastGemma4Tokenizer,
) -> None:
    """Verify zero-clone `rollback` paths in `suffix_drafter.py` match legacy `deep_copy` bit-for-bit with 0 clones."""
    from fast_shared.grammar import (
        GrammarHelper,
        rollback_matcher_exact,
        supports_zero_clone_rollback,
    )

    class _ZeroCloneSpyMatcher:
        """Wraps a real rollback-capable matcher, asserting zero `deep_copy()` calls."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.deep_copy_calls = 0
            self.rollback_calls = 0

        def validate_tokens(self, tokens: Sequence[int]) -> Any:
            return self._inner.validate_tokens(tokens)

        def try_consume_tokens(self, tokens: Sequence[int]) -> int:
            return int(self._inner.try_consume_tokens(tokens))

        def consume_token(self, tok_id: int) -> bool:
            return bool(self._inner.consume_token(tok_id))

        def consume_tokens(self, tokens: Sequence[int]) -> bool:
            return bool(self._inner.consume_tokens(tokens))

        def rollback(self, count: int) -> Any:
            self.rollback_calls += 1
            return self._inner.rollback(count)

        def compute_ff_tokens(self) -> list[int]:
            return [int(t) for t in self._inner.compute_ff_tokens()]

        def is_stopped(self) -> bool:
            return bool(self._inner.is_stopped())

        def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
            self._inner.unsafe_compute_mask_ptr(ptr, nbytes)

        def deep_copy(self) -> Any:
            self.deep_copy_calls += 1
            return _ZeroCloneSpyMatcher(self._inner.deep_copy())

    class _LegacyCloneOnlyMatcher:
        """Exposes ONLY `deep_copy` (no `try_consume_tokens`/`rollback`) to exercise the legacy reference path."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.deep_copy_calls = 0

        def validate_tokens(self, tokens: Sequence[int]) -> Any:
            return self._inner.validate_tokens(tokens)

        def consume_token(self, tok_id: int) -> bool:
            return bool(self._inner.consume_token(tok_id))

        def compute_ff_tokens(self) -> list[int]:
            return [int(t) for t in self._inner.compute_ff_tokens()]

        def is_stopped(self) -> bool:
            return bool(self._inner.is_stopped())

        def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
            self._inner.unsafe_compute_mask_ptr(ptr, nbytes)

        def deep_copy(self) -> Any:
            self.deep_copy_calls += 1
            return _LegacyCloneOnlyMatcher(self._inner.deep_copy())

    def _snapshot_mask(matcher: Any, vocab_size: int) -> np.ndarray:
        words = (int(vocab_size) + 31) // 32
        buf = np.zeros(words, dtype=np.uint32)
        matcher.unsafe_compute_mask_ptr(int(buf.ctypes.data), int(buf.nbytes))
        return buf

    schema = {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["approved", "rejected", "pending"]},
            "code": {"type": "integer"},
            "note": {"type": "string"},
        },
        "required": ["status", "code", "note"],
        "additionalProperties": False,
    }
    gh = GrammarHelper(tokenizer, schema, whitespace_flexible=True)
    vocab_n = int(tokenizer.vocab_size)
    stop_ids = frozenset({int(tokenizer.eos_token_id)})

    # Build a session with rich overlapping + invalid + tied-weight branches.
    sample_valid_1 = '{"status": "approved", "code": 42, "note": "fast_ok"}'
    sample_valid_2 = '{"status": "rejected", "code": 99, "note": "retry_now"}'
    sample_valid_3 = '{"status": "pending", "code": 7, "note": "wait"}'
    sample_invalid = '{"status": "INVALID_ENUM", "code": "BAD_STR", "note": 123}'

    for sample_text in (sample_valid_1, sample_valid_2):
        target_ids = tokenizer.encode(sample_text)
        for linear_only in (True, False):
            for strict_ff in (False, True):
                drafter_zc = SessionSuffixTree(adaptive_gate=False)
                drafter_ref = SessionSuffixTree(adaptive_gate=False)
                for s in (sample_invalid, sample_valid_1, sample_valid_2, sample_valid_3):
                    s_ids = tokenizer.encode(s)
                    drafter_zc.add_session_tokens(s_ids)
                    drafter_ref.add_session_tokens(s_ids)

                m_zc = _ZeroCloneSpyMatcher(gh.new_matcher())
                m_ref = _LegacyCloneOnlyMatcher(gh.new_matcher())
                assert supports_zero_clone_rollback(m_zc, 16) is True
                assert supports_zero_clone_rollback(m_ref, 1) is False

                ctx: list[int] = []
                pos = 0
                non_trivial = 0
                while pos < len(target_ids) and not m_zc.is_stopped():
                    if ctx:
                        mask_before = _snapshot_mask(m_zc, vocab_n)
                        ff_before = m_zc.compute_ff_tokens()
                        stopped_before = m_zc.is_stopped()

                        t_zc = drafter_zc.draft_tree(
                            ctx,
                            budget=12,
                            matcher=m_zc,
                            stop_token_ids=stop_ids,
                            json_gram=gh,
                            vocab_size=vocab_n,
                            strict_ff_boundary=strict_ff,
                            linear_only=linear_only,
                        )
                        t_ref = drafter_ref.draft_tree(
                            ctx,
                            budget=12,
                            matcher=m_ref,
                            stop_token_ids=stop_ids,
                            json_gram=gh,
                            vocab_size=vocab_n,
                            strict_ff_boundary=strict_ff,
                            linear_only=linear_only,
                        )
                        assert t_zc.tokens == t_ref.tokens
                        assert t_zc.parent_ids == t_ref.parent_ids
                        assert t_zc.depths == t_ref.depths
                        assert np.array_equal(t_zc.causal_mask, t_ref.causal_mask)
                        assert t_zc.mode == t_ref.mode
                        assert t_zc.is_linear == t_ref.is_linear
                        assert m_zc.deep_copy_calls == 0
                        assert np.array_equal(_snapshot_mask(m_zc, vocab_n), mask_before)
                        assert m_zc.compute_ff_tokens() == ff_before
                        assert m_zc.is_stopped() == stopped_before

                        # Also compare standalone `prune_tree_with_grammar` on an unconstrained multi-branch tree!
                        raw_tree = drafter_zc.draft_tree(
                            ctx,
                            budget=12,
                            matcher=None,
                            stop_token_ids=stop_ids,
                            vocab_size=vocab_n,
                            linear_only=linear_only,
                        )
                        if raw_tree.size > 1:
                            p_zc = prune_tree_with_grammar(
                                raw_tree,
                                m_zc,
                                stop_ids,
                                json_gram=gh,
                                vocab_size=vocab_n,
                                strict_ff_boundary=strict_ff,
                            )
                            p_ref = prune_tree_with_grammar(
                                raw_tree,
                                m_ref,
                                stop_ids,
                                json_gram=gh,
                                vocab_size=vocab_n,
                                strict_ff_boundary=strict_ff,
                            )
                            assert p_zc.tokens == p_ref.tokens
                            assert p_zc.parent_ids == p_ref.parent_ids
                            assert p_zc.depths == p_ref.depths
                            assert np.array_equal(p_zc.causal_mask, p_ref.causal_mask)
                            assert m_zc.deep_copy_calls == 0
                            assert np.array_equal(_snapshot_mask(m_zc, vocab_n), mask_before)
                            if p_zc.size > 1:
                                non_trivial += 1

                    nxt = int(target_ids[pos])
                    assert m_zc.consume_token(nxt)
                    assert m_ref.consume_token(nxt)
                    ctx.append(nxt)
                    pos += 1
                    if not m_zc.is_stopped():
                        ff = [int(t) for t in m_zc.compute_ff_tokens()]
                        if ff and target_ids[pos : pos + len(ff)] == ff:
                            m_zc.consume_tokens(ff)
                            for ft in ff:
                                m_ref.consume_token(ft)
                            ctx.extend(ff)
                            pos += len(ff)

                assert m_zc.deep_copy_calls == 0
                assert m_zc.rollback_calls > 0
                assert m_ref.deep_copy_calls > 0
                assert non_trivial >= 1

    # Exception safety: advance into free string `"note": "` (zero FF tokens) so `has_any_allowed`
    # fires at depth 1 and raises mid-DFS at depth 2 -> `finally` must roll back exact `consumed_depth`!
    m_exc = _ZeroCloneSpyMatcher(gh.new_matcher())
    prefix_ids = tokenizer.encode('{"status": "approved", "code": 42, "note": "')
    assert m_exc.consume_tokens(prefix_ids)
    mask_exc_before = _snapshot_mask(m_exc, vocab_n)
    cont_ids = tokenizer.encode("alpha_beta_gamma")
    assert len(cont_ids) >= 4
    sample_tree = DraftTree(
        tokens=tuple([prefix_ids[-1]] + list(cont_ids[:3])),
        parent_ids=(-1, 0, 1, 2),
        depths=(0, 1, 2, 3),
        causal_mask=build_causal_mask((-1, 0, 1, 2)),
        confidence=1.0,
        match_len=1,
        hit_count=1,
        is_linear=True,
        mode="linear",
    )

    class _ExplodingGram:
        def __init__(self) -> None:
            self.calls = 0

        def has_any_allowed(self, _m: Any) -> bool:
            self.calls += 1
            if self.calls >= 3:
                raise ValueError("injected mid-traversal failure")
            return True

    with pytest.raises(ValueError, match="injected mid-traversal failure"):
        prune_tree_with_grammar(
            sample_tree,
            m_exc,
            stop_ids,
            json_gram=_ExplodingGram(),
            vocab_size=vocab_n,
        )
    assert m_exc.deep_copy_calls == 0
    assert m_exc.rollback_calls >= 1
    assert np.array_equal(_snapshot_mask(m_exc, vocab_n), mask_exc_before)

    # Fail-closed `rollback_matcher_exact` when a matcher explicitly returns False.
    class _FailingRollbackMatcher:
        def rollback(self, _n: int) -> bool:
            return False

    with pytest.raises(RuntimeError, match="returned False"):
        rollback_matcher_exact(_FailingRollbackMatcher(), 2)


def test_zero_clone_wrappers_rollback_propagation_cap_overflow_and_oov_safety(
    tokenizer: FastGemma4Tokenizer,
) -> None:
    """Cover P1/P2 blind-review invariants: wrapper rollback propagation, recursive capability checks,
    rollback-cap overflow without `deep_copy`, OOV guard with `vocab_size=None`, `draft_tree` exception
    rollback, and unpruned-vocab bitmask skip."""
    from fast_gemma4.per_doc_grammar import SyncMatcher as Gemma4SyncMatcher
    from fast_shared.grammar import (
        CanonBPEGuard,
        CanonBPEGuardedMatcher,
        CanonBPEStaticGuard,
        GrammarHelper,
        SyncMatcher as SharedSyncMatcher,
        WhitespaceGuard,
        WhitespaceGuardedMatcher,
        get_canon_bpe_profile,
        get_whitespace_profile,
        rollback_matcher_exact,
        supports_deep_copy,
        supports_zero_clone_rollback,
    )

    schema = {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["approved", "rejected"]},
            "note": {"type": "string"},
        },
        "required": ["status", "note"],
        "additionalProperties": False,
    }
    gh = GrammarHelper(tokenizer, schema, whitespace_flexible=True)
    vocab_n = int(tokenizer.vocab_size)
    stop_ids = frozenset({int(tokenizer.eos_token_id)})
    ws_prof = get_whitespace_profile(gh.ltok)
    canon_prof = get_canon_bpe_profile(gh.ltok, include_other_valid=False)

    # 1. Recursive capability detection (`supports_zero_clone_rollback` & `supports_deep_copy`) across wrappers.
    class _CloneOnlyInner:
        def deep_copy(self) -> Any:
            return _CloneOnlyInner()

        def validate_tokens(self, _t: Sequence[int]) -> bool:
            return True

        def consume_token(self, _t: int) -> bool:
            return True

        def compute_ff_tokens(self) -> list[int]:
            return []

        def is_stopped(self) -> bool:
            return False

    class _RollbackOnlyInner:
        def __init__(self, inner: Any) -> None:
            self._base = inner
            self.rollback_calls = 0

        def try_consume_tokens(self, tokens: Sequence[int]) -> int:
            return int(self._base.try_consume_tokens(tokens))

        def consume_token(self, tok_id: int) -> bool:
            return bool(self._base.consume_token(tok_id))

        def consume_tokens(self, tokens: Sequence[int]) -> bool:
            return bool(self._base.consume_tokens(tokens))

        def validate_tokens(self, tokens: Sequence[int]) -> Any:
            return self._base.validate_tokens(tokens)

        def rollback(self, count: int) -> Any:
            self.rollback_calls += 1
            return self._base.rollback(count)

        def compute_ff_tokens(self) -> list[int]:
            return [int(t) for t in self._base.compute_ff_tokens()]

        def is_stopped(self) -> bool:
            return bool(self._base.is_stopped())

        def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
            self._base.unsafe_compute_mask_ptr(ptr, nbytes)

    wrapped_clone_only = WhitespaceGuardedMatcher(_CloneOnlyInner(), WhitespaceGuard(limit=8, profile=ws_prof))
    assert supports_zero_clone_rollback(wrapped_clone_only, 1) is False
    assert supports_deep_copy(wrapped_clone_only) is True

    wrapped_rb_only = WhitespaceGuardedMatcher(
        _RollbackOnlyInner(gh.new_matcher()), WhitespaceGuard(limit=8, profile=ws_prof)
    )
    assert supports_zero_clone_rollback(wrapped_rb_only, 4) is True
    assert supports_deep_copy(wrapped_rb_only) is False

    # 2. Wrapper `rollback()` propagation: inner `False` returns `False` and leaves `_guard` uncorrupted.
    class _FailingInner:
        def try_consume_tokens(self, _t: Sequence[int]) -> int:
            return 1

        def consume_token(self, _t: int) -> bool:
            return True

        def rollback(self, _n: int) -> bool:
            return False

    space_tok = tokenizer.encode(" ")[0]
    ws_guard = WhitespaceGuard(limit=8, profile=ws_prof)
    ws_m = WhitespaceGuardedMatcher(_FailingInner(), ws_guard)
    assert ws_m.consume_token(space_tok) is True
    run_before = ws_guard.run
    assert run_before > 0
    assert ws_m.rollback(1) is False
    assert ws_guard.run == run_before  # guard untouched when inner rollback failed!
    with pytest.raises(RuntimeError, match="returned False"):
        rollback_matcher_exact(ws_m, 1)

    cb_guard = CanonBPEGuard(canon_prof, max_window_tokens=4)
    cb_m = CanonBPEGuardedMatcher(_FailingInner(), cb_guard, enforce_dynamic=False)
    assert cb_m.consume_token(space_tok) is True
    hist_before = len(cb_guard._tokens)
    assert hist_before == 1
    assert cb_m.rollback(1) is False
    assert len(cb_guard._tokens) == hist_before
    with pytest.raises(RuntimeError, match="returned False"):
        rollback_matcher_exact(cb_m, 1)

    for sync_cls in (SharedSyncMatcher, Gemma4SyncMatcher):
        sm = sync_cls(_FailingInner(), _FailingInner())
        assert sm.consume_token(space_tok) is True
        assert sm.rollback(1) is False
        with pytest.raises(RuntimeError, match="returned False"):
            rollback_matcher_exact(sm, 1)

    # 3. Wrapped production matchers (`WhitespaceGuardedMatcher`, `CanonBPEGuardedMatcher`, `SyncMatcher`)
    #    work cleanly through `draft_tree` (linear + tree) and `prune_tree_with_grammar` with 0 `deep_copy`
    #    and 0 `unsafe_compute_mask_ptr` calls on unpruned vocab!
    class _MaskAndCopySpy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.deep_copy_calls = 0
            self.mask_ptr_calls = 0

        def validate_tokens(self, tokens: Sequence[int]) -> Any:
            return self._inner.validate_tokens(tokens)

        def try_consume_tokens(self, tokens: Sequence[int]) -> int:
            return int(self._inner.try_consume_tokens(tokens))

        def consume_token(self, tok_id: int) -> bool:
            return bool(self._inner.consume_token(tok_id))

        def consume_tokens(self, tokens: Sequence[int]) -> bool:
            return bool(self._inner.consume_tokens(tokens))

        def rollback(self, count: int) -> Any:
            return self._inner.rollback(count)

        def compute_ff_tokens(self) -> list[int]:
            return [int(t) for t in self._inner.compute_ff_tokens()]

        def is_stopped(self) -> bool:
            return bool(self._inner.is_stopped())

        def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
            self.mask_ptr_calls += 1
            self._inner.unsafe_compute_mask_ptr(ptr, nbytes)

        def deep_copy(self) -> Any:
            self.deep_copy_calls += 1
            return _MaskAndCopySpy(self._inner.deep_copy())

    ctx = tokenizer.encode('{"status": "approved", "note": "')
    drafter = SessionSuffixTree(adaptive_gate=False)
    for txt in (
        '{"status": "approved", "note": "alpha_one_two_three"}',
        '{"status": "approved", "note": "beta_four_five_six"}',
        '{"status": "approved", "note": "gamma_seven_eight"}',
        '{"status": "approved", "note": "delta_nine_ten"}',
    ):
        drafter.add_session_tokens(tokenizer.encode(txt))

    for wrapper_kind in ("ws", "canon_static", "sync"):
        base_spy = _MaskAndCopySpy(gh.new_matcher())
        if wrapper_kind == "ws":
            wm: Any = WhitespaceGuardedMatcher(base_spy, WhitespaceGuard(limit=16, profile=ws_prof))
        elif wrapper_kind == "canon_static":
            wm = CanonBPEGuardedMatcher(base_spy, CanonBPEStaticGuard(canon_prof, eos_token_id=tokenizer.eos_token_id))
        else:
            wm = SharedSyncMatcher(base_spy, gh.new_matcher())
        assert wm.consume_tokens(ctx)
        t_lin = drafter.draft_tree(ctx, budget=10, matcher=wm, stop_token_ids=stop_ids, json_gram=gh, linear_only=True)
        t_tr = drafter.draft_tree(ctx, budget=10, matcher=wm, stop_token_ids=stop_ids, json_gram=gh, linear_only=False)
        raw_t = drafter.draft_tree(ctx, budget=10, matcher=None, stop_token_ids=stop_ids, linear_only=False)
        p_tr = prune_tree_with_grammar(raw_t, wm, stop_ids, json_gram=gh)
        assert t_lin.size > 1 and t_tr.size > 1 and p_tr.size > 1
        assert base_spy.deep_copy_calls == 0
        # Unpruned vocab skips full 262K bitmask scans!
        assert base_spy.mask_ptr_calls == 0

    # Pruned `new_to_old` MUST still invoke `unsafe_compute_mask_ptr`!
    pruned_n2o = np.asarray(sorted(set(tokenizer.encode('{"status": "approved", "note": "alpha_one"}'))), dtype=np.int32)
    gh_pruned = GrammarHelper(tokenizer, schema, whitespace_flexible=True, new_to_old=pruned_n2o)
    pruned_spy = _MaskAndCopySpy(gh_pruned.new_matcher())
    assert pruned_spy.consume_tokens(ctx)
    _ = drafter.draft_tree(
        ctx, budget=8, matcher=pruned_spy, stop_token_ids=stop_ids, json_gram=gh_pruned, new_to_old=pruned_n2o
    )
    assert pruned_spy.deep_copy_calls == 0
    assert pruned_spy.mask_ptr_calls >= 1

    # 4. Rollback-cap overflow WITHOUT `deep_copy`: wide tree keeps > rb_cap+1 nodes (depth <= rb_cap),
    #    and `prune_tree_with_grammar` clamps depth cleanly without AttributeError!
    class _TightCapGuard:
        _HISTORY_LIMIT = 3
        _buf_limit = 3
        max_window_tokens = 0

    class _TightCapRollbackOnlyMatcher(_RollbackOnlyInner):
        def __init__(self, inner: Any) -> None:
            super().__init__(inner)
            self._guard = _TightCapGuard()

    m_tight = _TightCapRollbackOnlyMatcher(gh.new_matcher())
    assert m_tight.consume_tokens(ctx)
    assert supports_deep_copy(m_tight) is False
    assert supports_zero_clone_rollback(m_tight, 11) is False
    assert supports_zero_clone_rollback(m_tight, 3) is True

    wide_tree = drafter.draft_tree(
        ctx, budget=12, matcher=m_tight, stop_token_ids=stop_ids, json_gram=gh, linear_only=False
    )
    assert wide_tree.max_depth <= 3
    assert wide_tree.size > 4  # wide multi-branch tree is NOT shrunk to rb_cap + 1!

    deep_raw = drafter.draft_tree(ctx, budget=12, matcher=None, stop_token_ids=stop_ids, linear_only=True)
    assert deep_raw.max_depth > 3
    pruned_tight = prune_tree_with_grammar(deep_raw, m_tight, stop_ids, json_gram=gh)
    assert pruned_tight.max_depth <= 3
    assert pruned_tight.size >= 2

    # 5. OOV guard when `vocab_size=None` with `json_gram`: OOV token must NOT poison live LLMatcher!
    m_oov = gh.new_matcher()
    assert m_oov.consume_tokens(ctx)
    oov_id = vocab_n + 99
    valid_next = tokenizer.encode("alpha")[0]
    oov_tree = DraftTree(
        tokens=(ctx[-1], oov_id, valid_next),
        parent_ids=(-1, 0, 0),
        depths=(0, 1, 1),
        causal_mask=build_causal_mask((-1, 0, 0)),
        confidence=1.0,
        match_len=1,
        hit_count=1,
        is_linear=False,
        mode="tree",
    )
    p_oov = prune_tree_with_grammar(oov_tree, m_oov, stop_ids, json_gram=gh, vocab_size=None)
    assert oov_id not in p_oov.tokens
    assert valid_next in p_oov.tokens
    assert m_oov.is_stopped() is False
    assert int(m_oov.try_consume_tokens([valid_next])) == 1
    rollback_matcher_exact(m_oov, 1)

    # 6. Exception rollback inside `SessionSuffixTree.draft_tree` (both linear and best-first).
    for lin_flag in (True, False):
        m_ex = _MaskAndCopySpy(gh.new_matcher())
        assert m_ex.consume_tokens(ctx)
        words = (vocab_n + 31) // 32
        buf_b = np.zeros(words, dtype=np.uint32)
        m_ex.unsafe_compute_mask_ptr(int(buf_b.ctypes.data), int(buf_b.nbytes))

        class _BombGram:
            def __init__(self) -> None:
                self.n = 0

            def has_any_allowed(self, _m: Any) -> bool:
                self.n += 1
                if self.n >= 3:
                    raise ValueError("draft_tree boom")
                return True

        with pytest.raises(ValueError, match="draft_tree boom"):
            drafter.draft_tree(
                ctx,
                budget=10,
                matcher=m_ex,
                stop_token_ids=stop_ids,
                json_gram=_BombGram(),
                vocab_size=vocab_n,
                linear_only=lin_flag,
            )
        buf_a = np.zeros(words, dtype=np.uint32)
        m_ex.unsafe_compute_mask_ptr(int(buf_a.ctypes.data), int(buf_a.nbytes))
        assert np.array_equal(buf_a, buf_b)
        assert m_ex.deep_copy_calls == 0
