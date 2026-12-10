"""CPU unit tests for `PrefixTree` SALT-bounded `cache_control` breakpoint pinning (`fs-swhw` Part B).

Verifies:
- SALT hard cap `max_pinned_ratio <= 0.50` (arXiv:2612.11196v1)
- Plain LRU eviction preserved with zero fancy LFU/ARC drift (arXiv:2609.28870v3)
- Pinned breakpoints survive heavy unpinned LRU pressure without exceeding RAM cap
- Plain-LRU pin demotion when combined pins exceed `pin_byte_budget`
- `attach_snapshot` strict pin-budget guard
- Deterministic TTL expiration (`5m` / `1h`)
- Coordination with `fs-maqx` `PrefixDiskStore.pin_session(...)`
- Fail-closed invalid `cache_control` parsing
- Multi-threaded concurrent safety
"""

from __future__ import annotations

import concurrent.futures
from pathlib import Path
import random
import threading
from typing import Any

import numpy as np
import pytest

from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import (
    CACHE_CONTROL_TTL_SECONDS,
    DEFAULT_MAX_PINNED_RATIO,
    HARD_MAX_PINNED_RATIO,
    CacheControlDirective,
    PinOutcome,
    PrefixTree,
    parse_cache_control,
    validate_max_pinned_ratio,
)


def test_validate_max_pinned_ratio_and_parse_cache_control_fail_closed() -> None:
    assert DEFAULT_MAX_PINNED_RATIO == 0.50
    assert HARD_MAX_PINNED_RATIO == 0.50
    assert CACHE_CONTROL_TTL_SECONDS == {"5m": 300.0, "1h": 3600.0}

    assert validate_max_pinned_ratio(0.0) == 0.0
    assert validate_max_pinned_ratio(0.25) == 0.25
    assert validate_max_pinned_ratio(0.50) == 0.50
    for bad_ratio in (-0.01, 0.51, 0.75, 1.0, float("nan"), float("inf"), float("-inf"), True, False, "0.5"):
        with pytest.raises(ValueError):
            validate_max_pinned_ratio(bad_ratio)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            PrefixTree(chunk_tokens=4, byte_budget=1000, max_pinned_ratio=bad_ratio)  # type: ignore[arg-type]

    assert parse_cache_control(None) is None
    d5 = parse_cache_control({"type": "ephemeral"})
    assert d5 == CacheControlDirective(type="ephemeral", ttl="5m", ttl_seconds=300.0)
    d5_explicit = parse_cache_control({"type": "ephemeral", "ttl": "5m"})
    assert d5_explicit == d5
    d5_none_ttl = parse_cache_control({"type": "ephemeral", "ttl": None})
    assert d5_none_ttl == d5
    d1h = parse_cache_control({"type": "ephemeral", "ttl": "1h"})
    assert d1h == CacheControlDirective(type="ephemeral", ttl="1h", ttl_seconds=3600.0)

    for bad_cc in (
        {},
        {"type": "persistent"},
        {"type": "EPHEMERAL"},
        {"type": None},
        {"type": "ephemeral", "ttl": "10m"},
        {"type": "ephemeral", "ttl": 300},
        {"type": "ephemeral", "extra": True},
        "ephemeral",
        123,
        [],
    ):
        with pytest.raises(ValueError):
            parse_cache_control(bad_cc)

    pt = PrefixTree(chunk_tokens=4, byte_budget=1000)
    k = pt.insert(parent=None, tokens=[1, 2, 3, 4], depth=1, chunk=b"a" * 100)
    assert k is not None
    with pytest.raises(ValueError):
        pt.pin_key(k, cache_control={"type": "persistent"})
    with pytest.raises(ValueError):
        pt.pin_tokens([1, 2, 3, 4], cache_control={"type": "ephemeral", "ttl": "99h"})
    with pytest.raises(ValueError):
        pt.pin_key(k, ttl_seconds=0.0)
    with pytest.raises(ValueError):
        pt.pin_key(k, ttl_seconds=float("nan"))


def test_pinned_prefix_survives_heavy_lru_eviction_and_unpinned_child_evicts() -> None:
    tree = PrefixTree(chunk_tokens=4, byte_budget=1000, max_pinned_ratio=0.50)

    # Insert & pin a 2-chunk prefix (2 * 100 + 50 snapshot = 250 bytes <= 500-byte pin cap)
    sys_toks = [1, 2, 3, 4, 5, 6, 7, 8]
    k1 = tree.insert(parent=None, tokens=sys_toks[:4], depth=1, chunk=b"a" * 100)
    k2 = tree.insert(parent=k1, tokens=sys_toks[4:8], depth=2, chunk=b"b" * 100)
    assert k1 is not None and k2 is not None
    assert tree.attach_snapshot(k2, b"s" * 50) is True

    out = tree.pin_tokens(sys_toks, breakpoint_tokens=8, cache_control={"type": "ephemeral"})
    assert isinstance(out, PinOutcome)
    assert out.admitted is True
    assert out.key == k2
    assert out.pinned_bytes_held == 250
    assert out.pin_byte_budget == 500

    # Add an unpinned child beneath the pinned k2
    k3 = tree.insert(parent=k2, tokens=[9, 10, 11, 12], depth=3, chunk=b"c" * 100)
    assert k3 is not None

    # Flood with 30 distinct unpinned 2-chunk sessions (7500 bytes >> 1000-byte RAM budget)
    for i in range(1, 31):
        base = 1000 * i
        uk1 = tree.insert(parent=None, tokens=[base, base + 1, base + 2, base + 3], depth=1, chunk=b"x" * 100)
        assert uk1 is not None
        uk2 = tree.insert(parent=uk1, tokens=[base + 4, base + 5, base + 6, base + 7], depth=2, chunk=b"y" * 100)
        assert uk2 is not None
        tree.attach_snapshot(uk2, b"z" * 50)
        assert tree.bytes_held <= tree.byte_budget
        assert tree.pinned_bytes_held <= tree.pin_byte_budget

    # Pinned k1->k2 survives intact, while unpinned child k3 was evicted by plain LRU
    m = tree.match(sys_toks + [9, 10, 11, 12], needs_snapshot=True)
    assert m.reused_tokens == 8
    assert m.snapshot == b"s" * 50
    assert tree.evicted_nodes > 20
    st = tree.stats()
    assert st["pinned_keys_count"] == 1
    assert st["pinned_nodes_count"] == 2
    assert st["pinned_bytes_held"] == 250
    assert st["pin_byte_budget"] == 500
    assert st["max_pinned_ratio"] == 0.50


def test_salt_pin_cap_lru_demotion_shared_ancestor_snapshot_guard_and_ttl() -> None:
    now_box = [1000.0]
    tree = PrefixTree(
        chunk_tokens=4,
        byte_budget=1000,
        max_pinned_ratio=0.50,
        now_fn=lambda: now_box[0],
    )
    assert tree.pin_byte_budget == 500

    # 1. Single chain > 50% cap (600 bytes) rejected fail-closed
    big_k = tree.insert(parent=None, tokens=[90, 91, 92, 93], depth=1, chunk=b"B" * 600)
    assert big_k is not None
    big_res = tree.pin_key(big_k, cache_control={"type": "ephemeral"})
    assert big_res.admitted is False
    assert big_res.reason == "exceeds_pin_byte_budget"
    assert tree.pinned_bytes_held == 0
    assert tree.pin_stats()["pin_rejections"] == 1
    tree.clear()

    # 2. Missing key & sub-chunk token sequence rejected cleanly
    assert tree.pin_key("does-not-exist").reason == "missing_key"
    assert tree.pin_tokens([1, 2]).reason == "below_chunk_tokens"
    assert tree.pin_tokens([1, 2, 3, 4]).reason == "prefix_not_cached"

    # 3. 3 sessions x 200 bytes -> 3rd pin demotes oldest LRU pin so pinned_bytes <= 500
    k_a = tree.insert(parent=None, tokens=[1, 1, 1, 1], depth=1, chunk=b"A" * 200)
    k_b = tree.insert(parent=None, tokens=[2, 2, 2, 2], depth=1, chunk=b"B" * 200)
    k_c = tree.insert(parent=None, tokens=[3, 3, 3, 3], depth=1, chunk=b"C" * 200)
    assert k_a and k_b and k_c

    assert tree.pin_key(k_a, cache_control={"type": "ephemeral", "ttl": "5m"}).admitted is True
    assert tree.pin_key(k_b, cache_control={"type": "ephemeral", "ttl": "5m"}).admitted is True
    assert tree.pinned_bytes_held == 400

    # Refresh pin in place (zero extra bytes, reason == "refreshed")
    ref_a = tree.pin_key(k_a, cache_control={"type": "ephemeral", "ttl": "1h"})
    assert ref_a.admitted is True and ref_a.reason == "refreshed"

    # Touch k_a so k_b is oldest LRU pin -> pinning k_c demotes k_b (NOT k_a!)
    m_a = tree.match([1, 1, 1, 1], needs_snapshot=False)
    tree.record(m_a, restored=True)
    res_c = tree.pin_key(k_c, cache_control={"type": "ephemeral", "ttl": "5m"})
    assert res_c.admitted is True
    assert res_c.demoted_keys == (k_b,)
    assert set(tree.pinned_keys) == {k_a, k_c}
    assert tree.pinned_bytes_held == 400 <= tree.pin_byte_budget
    # Demoted k_b still remains resident in RAM until RAM pressure evicts it
    assert tree.match([2, 2, 2, 2], needs_snapshot=False).reused_tokens == 4

    # 4. Shared ancestor exact RAM accounting (no double counting)
    k_a_c1 = tree.insert(parent=k_a, tokens=[10, 11, 12, 13], depth=2, chunk=b"1" * 50)
    k_a_c2 = tree.insert(parent=k_a, tokens=[20, 21, 22, 23], depth=2, chunk=b"2" * 50)
    assert k_a_c1 and k_a_c2
    assert tree.unpin_key(k_c) is True
    assert tree.unpin_key(k_c) is False
    assert tree.unpin_key(k_a) is True
    assert tree.pin_key(k_a_c1, cache_control={"type": "ephemeral", "ttl": "5m"}).admitted is True
    assert tree.pin_key(k_a_c2, cache_control={"type": "ephemeral", "ttl": "1h"}).admitted is True
    # Shared k_a (200) + c1 (50) + c2 (50) = 300 bytes
    assert tree.pinned_bytes_held == 300

    # 5. attach_snapshot that would exceed pin_byte_budget (300 + 250 = 550 > 500) demotes pins cleanly
    assert tree.attach_snapshot(k_a_c2, b"S" * 250) is True
    assert tree.pinned_bytes_held <= tree.pin_byte_budget
    assert tree.bytes_held <= tree.byte_budget

    # 6. TTL expiration: advance 301s (> 5m, < 1h) -> 5m pin expires, 1h pin survives; then advance +3400s -> all expire
    tree.clear()
    ke1 = tree.insert(parent=None, tokens=[40, 41, 42, 43], depth=1, chunk=b"e" * 100)
    ke2 = tree.insert(parent=None, tokens=[50, 51, 52, 53], depth=1, chunk=b"f" * 100)
    assert ke1 and ke2
    assert tree.pin_key(ke1, cache_control={"type": "ephemeral", "ttl": "5m"}).admitted is True
    assert tree.pin_key(ke2, cache_control={"type": "ephemeral", "ttl": "1h"}).admitted is True
    now_box[0] += 301.0
    assert tree.pinned_keys == (ke2,)
    assert tree.pinned_bytes_held == 100
    assert tree.pin_stats()["pin_expirations"] == 1
    now_box[0] += 3400.0
    assert tree.pinned_keys == ()
    assert tree.pinned_bytes_held == 0
    assert tree.pin_stats()["pin_expirations"] == 2


def test_plain_lru_zero_drift_when_unpinned_and_max_ratio_zero() -> None:
    """With zero pins (or `max_pinned_ratio=0.0`), PrefixTree follows exact plain LRU (arXiv:2609.28870v3)."""
    t_default = PrefixTree(chunk_tokens=4, byte_budget=500, max_pinned_ratio=0.50)
    t_zero = PrefixTree(chunk_tokens=4, byte_budget=500, max_pinned_ratio=0.0)

    rng = random.Random(42)
    for _ in range(50):
        sid = rng.randint(0, 9)
        toks = [sid * 10 + j for j in range(4)]
        m1 = t_default.match(toks, needs_snapshot=False)
        m2 = t_zero.match(toks, needs_snapshot=False)
        assert m1.reused_tokens == m2.reused_tokens
        t_default.record(m1, restored=not m1.is_empty)
        t_zero.record(m2, restored=not m2.is_empty)
        if m1.is_empty:
            k1 = t_default.insert(parent=None, tokens=toks, depth=1, chunk=b"x" * 100)
            k2 = t_zero.insert(parent=None, tokens=toks, depth=1, chunk=b"x" * 100)
            assert k1 == k2

    assert t_default.hits == t_zero.hits
    assert t_default.misses == t_zero.misses
    assert t_default.evicted_nodes == t_zero.evicted_nodes
    assert t_default.bytes_held == t_zero.bytes_held
    # With max_pinned_ratio=0.0, pinning is cleanly rejected fail-closed
    any_key = next(iter(t_zero._nodes))
    assert t_zero.pin_key(any_key).admitted is False


def test_disk_store_pin_session_sync_with_real_prefix_disk_store(tmp_path: Path) -> None:
    """Verify `PrefixTree.pin_key` / `unpin_key` / TTL expiry / `clear()` coordinate with real `PrefixDiskStore`."""
    now_box = [500.0]
    ds = PrefixDiskStore(
        tmp_path / "disk_cache",
        disk_byte_budget=64 * 1024 * 1024,
        min_disk_tokens=1024,
        admission_min_hits=2,  # Turn-1 write requires `pin_session=True`!
    )
    pt = PrefixTree(
        chunk_tokens=256,
        byte_budget=16384,
        max_pinned_ratio=0.50,
        disk_store=ds,
        now_fn=lambda: now_box[0],
    )
    arr = np.arange(16, dtype=np.float32)  # 64 bytes/chunk
    snap = np.ones((8,), dtype=np.float32)  # 32 bytes/snapshot
    parent: str | None = None
    keys: list[str] = []
    for d in range(1, 5):  # 4 chunks * 256 = 1024 tokens >= min_disk_tokens
        toks = list(range((d - 1) * 256, d * 256))
        k = pt.insert(parent=parent, tokens=toks, depth=d, chunk=arr)
        assert k is not None
        keys.append(k)
        parent = k
    k1, k4 = keys[0], keys[-1]
    assert pt.attach_snapshot(k4, snap) is True

    # Pinning k4 marks its first_chunk_key (k1) pinned on PrefixDiskStore -> flush_to_disk writes on turn 1!
    res = pt.pin_key(k4, cache_control={"type": "ephemeral", "ttl": "5m"})
    assert res.admitted is True
    assert k1 in ds._pinned_sessions
    assert pt.flush_to_disk() == 1
    assert ds.contains(k4)

    # Two pinned nodes sharing k1: unpinning one keeps k1 pinned on disk until both unpin
    k5 = pt.insert(parent=k4, tokens=list(range(1024, 1280)), depth=5, chunk=arr)
    assert k5 is not None
    assert pt.pin_key(k5, cache_control={"type": "ephemeral", "ttl": "5m"}).admitted is True
    assert pt.unpin_key(k4) is True
    assert k1 in ds._pinned_sessions
    assert pt.unpin_key(k5) is True
    assert k1 not in ds._pinned_sessions

    # Expiry also unpins on disk_store
    assert pt.pin_key(k4, cache_control={"type": "ephemeral", "ttl": "5m"}).admitted is True
    assert k1 in ds._pinned_sessions
    now_box[0] += 301.0
    assert pt.pinned_keys == ()
    assert k1 not in ds._pinned_sessions

    # clear() unpins active entries on disk_store
    assert pt.pin_key(k4, cache_control={"type": "ephemeral", "ttl": "1h"}).admitted is True
    assert k1 in ds._pinned_sessions
    pt.clear()
    assert k1 not in ds._pinned_sessions
    assert pt.pinned_bytes_held == 0


def test_prefix_tree_pinning_thread_safety_stress() -> None:
    """Concurrent multi-threaded insert/match/pin/unpin/attach_snapshot must never violate RAM or pin caps."""
    tree = PrefixTree(chunk_tokens=4, byte_budget=1600, max_pinned_ratio=0.50)
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def _worker(tid: int) -> None:
        rng = random.Random(1000 + tid)
        try:
            barrier.wait(timeout=5.0)
            for step in range(80):
                base = rng.randint(0, 15) * 10
                toks = [base, base + 1, base + 2, base + 3]
                m = tree.match(toks, needs_snapshot=False)
                tree.record(m, restored=not m.is_empty)
                k = tree.insert(parent=None, tokens=toks, depth=1, chunk=b"w" * 100)
                if k is not None:
                    op = step % 4
                    if op == 0:
                        tree.pin_key(k, cache_control={"type": "ephemeral"})
                    elif op == 1:
                        tree.attach_snapshot(k, b"s" * 50)
                    elif op == 2:
                        tree.pin_tokens(toks, cache_control={"type": "ephemeral", "ttl": "1h"})
                    else:
                        tree.unpin_key(k)
                st = tree.stats()
                assert int(st["bytes_held"]) <= tree.byte_budget
                assert int(st["pinned_bytes_held"]) <= tree.pin_byte_budget
        except BaseException as exc:
            errors.append(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_worker, i) for i in range(8)]
        for f in futs:
            f.result()

    assert not errors, f"Thread-safety errors: {errors!r}"
    assert tree.bytes_held <= tree.byte_budget
    assert tree.pinned_bytes_held <= tree.pin_byte_budget


# ---------------------------------------------------------------------------
# fs-tzm2 Part A2: Session-Scoped Rolling-Pin Supersession
# ---------------------------------------------------------------------------


def _synth_chunk(seed_id: int, chunk_idx: int, ct: int = 128) -> list[int]:
    base = seed_id * 1_000_000 + chunk_idx * 1000
    return [base + i for i in range(ct)]


def _populate_chunks(
    pt: PrefixTree,
    token_ids: list[int],
    *,
    chunk_bytes: int,
    session_id: str | None = None,
) -> list[str]:
    ct = pt.chunk_tokens
    n_chunks = len(token_ids) // ct
    parent: str | None = None
    keys: list[str] = []
    for c in range(n_chunks):
        seg = token_ids[c * ct : (c + 1) * ct]
        k = pt.insert(
            parent=parent,
            tokens=seg,
            depth=c + 1,
            chunk=bytes(chunk_bytes),
            byte_size=chunk_bytes,
            session_id=session_id,
        )
        if k is None:
            break
        keys.append(k)
        parent = k
    return keys


def test_session_rolling_pin_supersession_two_agent_branch_thrash_probe3_scenario_1b() -> None:
    """Replicate Probe 3 Scenario 1B: 2 concurrent agents + mid-chat branch edits under 50% SALT cap.

    Stock unscoped pinning leaves Agent A's stale branches pinned, triggering 8 pin demotions
    and dropping Agent B RAM hits to 66.7% (8/12). Session-scoped rolling-pin supersession cuts
    pin demotions 8 -> 0 and restores 100.0% (12/12) Agent B RAM hits while staying <= 50% SALT cap.
    """
    ct = 128
    chunk_bytes = 4096

    def _run_sim(*, use_session_scope: bool) -> dict[str, Any]:
        pt = PrefixTree(
            chunk_tokens=ct,
            byte_budget=32 * chunk_bytes,
            admission_min_hits=1,
            max_pinned_ratio=0.50,
        )
        sys_a = [t for c in range(4) for t in _synth_chunk(10, c, ct)]
        prefix_b = [t for c in range(6) for t in _synth_chunk(20, c, ct)]

        _populate_chunks(pt, prefix_b, chunk_bytes=chunk_bytes, session_id="sess_B")
        pt.pin_tokens(
            prefix_b,
            breakpoint_tokens=len(prefix_b),
            cache_control={"type": "ephemeral"},
            session_id=("sess_B" if use_session_scope else None),
        )

        b_hits = 0
        b_total = 0
        a_hits = 0
        a_total = 0
        branch_id = 30
        distractor_id = 500
        a_cur = list(sys_a) + [t for c in range(4) for t in _synth_chunk(branch_id, c, ct)]

        for turn in range(1, 13):
            if turn in (3, 6, 9, 12):
                branch_id += 1
                a_cur = list(sys_a) + [t for c in range(4) for t in _synth_chunk(branch_id, c, ct)]
            else:
                m_a = pt.match(a_cur, limit=(len(a_cur) // ct) * ct, needs_snapshot=False)
                a_total += 1
                if len(m_a.keys) == len(a_cur) // ct:
                    a_hits += 1

            _populate_chunks(pt, a_cur, chunk_bytes=chunk_bytes, session_id="sess_A")
            pt.pin_tokens(
                a_cur,
                breakpoint_tokens=len(a_cur),
                cache_control={"type": "ephemeral"},
                session_id=("sess_A" if use_session_scope else None),
            )
            assert pt.pinned_bytes_held <= pt.pin_byte_budget
            assert pt.bytes_held <= pt.byte_budget

            for _ in range(3):
                distractor_id += 1
                d_toks = [t for c in range(6) for t in _synth_chunk(distractor_id, c, ct)]
                _populate_chunks(pt, d_toks, chunk_bytes=chunk_bytes)

            m_b = pt.match(prefix_b, limit=(len(prefix_b) // ct) * ct, needs_snapshot=False)
            b_total += 1
            if len(m_b.keys) == len(prefix_b) // ct:
                b_hits += 1
            else:
                _populate_chunks(pt, prefix_b, chunk_bytes=chunk_bytes, session_id="sess_B")
                pt.pin_tokens(
                    prefix_b,
                    breakpoint_tokens=len(prefix_b),
                    cache_control={"type": "ephemeral"},
                    session_id=("sess_B" if use_session_scope else None),
                )

        st = pt.stats()
        return {
            "b_hits": b_hits,
            "b_total": b_total,
            "a_hits": a_hits,
            "a_total": a_total,
            "pin_demotions": int(st["pin_demotions"]),
            "pin_supersessions": int(st["pin_supersessions"]),
            "pinned_keys_count": int(st["pinned_keys_count"]),
            "pinned_bytes_held": int(st["pinned_bytes_held"]),
            "pin_byte_budget": int(st["pin_byte_budget"]),
        }

    baseline = _run_sim(use_session_scope=False)
    scoped = _run_sim(use_session_scope=True)

    # Confirm baseline reproduces Probe 3 thrash bug
    assert baseline["pin_demotions"] == 8
    assert baseline["b_hits"] == 8 and baseline["b_total"] == 12

    # Confirm session-scoped supersession eliminates all demotions & restores 100% RAM hits
    assert scoped["pin_demotions"] == 0
    assert scoped["b_hits"] == 12 and scoped["b_total"] == 12
    # Turn 1 is cold for Agent A; all 7 subsequent non-branch turns hit 100% in RAM
    assert scoped["a_hits"] == 7 and scoped["a_total"] == 8
    assert scoped["pin_supersessions"] == 4
    assert scoped["pinned_keys_count"] == 2
    assert scoped["pinned_bytes_held"] == 14 * chunk_bytes <= scoped["pin_byte_budget"]


def test_session_rolling_pin_preserves_shared_multi_session_system_ancestors_and_ttl(tmp_path: Path) -> None:
    """Shared multi-session system pins and anonymous pins must NEVER be prematurely unpinned."""
    now_box = [1000.0]
    ds = PrefixDiskStore(
        tmp_path / "shared_sys_disk",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    pt = PrefixTree(
        chunk_tokens=4,
        byte_budget=2000,
        max_pinned_ratio=0.50,
        disk_store=ds,
        now_fn=lambda: now_box[0],
    )
    sys_toks = [1, 2, 3, 4]
    a_br1 = [10, 11, 12, 13]
    a_br2 = [20, 21, 22, 23]

    k_sys = pt.insert(parent=None, tokens=sys_toks, depth=1, chunk=b"S" * 200)
    k_a1 = pt.insert(parent=k_sys, tokens=a_br1, depth=2, chunk=b"1" * 200)
    k_a2 = pt.insert(parent=k_sys, tokens=a_br2, depth=2, chunk=b"2" * 200)
    assert k_sys and k_a1 and k_a2

    # 1. Both Session A (1h) and Session B (5m) pin the SAME shared system key k_sys
    assert pt.pin_key(k_sys, cache_control={"type": "ephemeral", "ttl": "1h"}, session_id="sess_A", pin_slot="sys").admitted
    assert pt.pin_key(k_sys, cache_control={"type": "ephemeral", "ttl": "5m"}, session_id="sess_B", pin_slot="sys").admitted
    assert k_sys in pt.pinned_keys
    assert k_sys in ds._pinned_sessions

    # Session B's 5m pin must NOT shorten Session A's 1h TTL!
    now_box[0] += 301.0
    assert k_sys in pt.pinned_keys

    # 2. Even if Session A moves its SAME pin_slot="sys" away from k_sys to k_a1,
    #    k_sys MUST stay pinned because Session B still holds it!
    assert pt.pin_key(k_a1, cache_control={"type": "ephemeral", "ttl": "5m"}, session_id="sess_A", pin_slot="sys").admitted
    assert k_sys in pt.pinned_keys
    assert k_a1 in pt.pinned_keys
    assert k_sys in ds._pinned_sessions

    # 3. Now Session A moves its pin_slot="sys" from exclusive k_a1 to k_a2:
    #    k_a1 IS superseded, k_sys stays pinned, and shared first_chunk_key stays pinned on disk (zero churn)!
    assert pt.pin_key(k_a2, cache_control={"type": "ephemeral", "ttl": "5m"}, session_id="sess_A", pin_slot="sys").admitted
    assert k_a1 not in pt.pinned_keys
    assert k_a2 in pt.pinned_keys
    assert k_sys in pt.pinned_keys
    assert k_sys in ds._pinned_sessions

    # 4. Session-scoped unpin_key detaches ONLY the named session without harming other owners
    assert pt.unpin_key(k_sys, session_id="sess_A", pin_slot="sys") is False  # A already moved off k_sys
    assert k_sys in pt.pinned_keys
    # Anonymous pin ALSO pins k_sys -> detaching sess_B still preserves k_sys!
    assert pt.pin_key(k_sys, cache_control={"type": "ephemeral", "ttl": "1h"}).admitted
    assert pt.unpin_key(k_sys, session_id="sess_B", pin_slot="sys") is True
    assert k_sys in pt.pinned_keys

    # 5. Oversized new pin (> 50% SALT budget) is rejected fail-closed WITHOUT dropping prior session pin!
    k_huge = pt.insert(parent=None, tokens=[90, 91, 92, 93], depth=1, chunk=b"H" * 1200)
    assert k_huge is not None
    out_huge = pt.pin_key(k_huge, cache_control={"type": "ephemeral"}, session_id="sess_A", pin_slot="sys")
    assert out_huge.admitted is False
    assert out_huge.reason == "exceeds_pin_byte_budget"
    assert k_a2 in pt.pinned_keys  # Prior active pin preserved!
    assert pt.pinned_bytes_held <= pt.pin_byte_budget

