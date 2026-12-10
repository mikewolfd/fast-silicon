"""Pure-CPU verification suite for `fs-28m1` (`fast-gemma4` `B == 1` `SessionSuffixTree` linear wiring).

Exercises the real promoted symbols in `fast_gemma4.speculative` and `fast_gemma4.engine` strictly on CPU:
  1. Strict `B == 1` dense-only dispatch guard (`should_use_session_suffix_b1`).
  2. Safe SWA ring capacity (`compute_safe_spec_swa_ring_cap` -> 1024 for Gemma-4) + step-time SWA clamp.
  3. Exact linear verification (`L_q <= 8` single-pass QMV cap) + partial rejection rewind + `init_am=None` parity.
  4. Multi-turn session corpus reuse (`<= 4 MiB` cap) + turn-end tail sealing.
  5. Real `llguidance` `GrammarHelper` + `compute_ff_tokens()` + leaf-`ff` KV reuse + `keep_from_col` FF jump.
  6. Cold non-repetitive prose adaptive `K=0` fallback directly to native `forward_decode_step_slot`.
  7. `repeat_4gram_breaker` parity vs pure `L_q=1` oracle.
  8. `FastGemma4Engine` lazy 0-byte-at-boot session LRU registry + ephemeral tenant isolation + `close()` cleanup.
  9. End-to-end `FastGemma4Engine.generate` / `generate_batch` dispatch matrix (`B==1`, `B>1`, MoE, temp>0, ANE, `speculative=False`).
"""

from __future__ import annotations

import collections
import hashlib
import threading
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np
import pytest

import fast_gemma4.engine as g4_engine_mod
from fast_gemma4.engine import FastGemma4Engine, should_use_session_suffix_b1
from fast_gemma4.grammar import GrammarHelper
from fast_gemma4.paths import resolve_paths
from fast_gemma4.speculative import (
    _REPEAT_4GRAM_MIN_HITS,
    _apply_repeat_penalties_row,
    _pick_valid_token_safe,
    _repeated_4gram_penalties,
    compute_safe_spec_swa_ring_cap,
    run_decode_session_suffix_b1,
)
from fast_gemma4.tokenizer import GEMMA4_EOS_TOKEN_IDS, FastGemma4Tokenizer
from fast_shared.suffix_drafter import SessionSuffixTree


# ---------------------------------------------------------------------------
# Pure L_q=1 Oracle & Faithful CPU Mock Model
# ---------------------------------------------------------------------------


def run_decode_vanilla_l1_oracle(
    model: Any,
    stop_token_ids: frozenset[int],
    grammar: Any | None,
    init_x: mx.array,
    init_am: mx.array,
    init_off: mx.array,
    cache: dict[str, Any],
    *,
    max_tokens: int = 512,
    repeat_4gram_breaker: bool = False,
) -> list[int]:
    """Pure `L_q=1` greedy reference oracle using ONLY `forward_decode_step_slot`."""
    new_to_old = model.new_to_old
    old_to_new = getattr(model, "old_to_new", None)
    matcher = grammar.new_matcher() if grammar is not None else None
    gen_toks: list[int] = []
    queue: collections.deque[int] = collections.deque()
    done = False
    off_cur = init_off
    slot_idx = mx.array([0], dtype=mx.int32)

    mx.eval(init_am)

    def _row_lg(x_row_1d: mx.array) -> np.ndarray:
        lg_1 = model._apply_lm_head(x_row_1d.reshape(1, 1, -1), apply_softcap=True)
        lg_f32 = lg_1.reshape(-1).astype(mx.float32)  # guard: allow-fp32 (oracle fallback D2H)
        mx.eval(lg_f32)
        return np.asarray(lg_f32, dtype=np.float32)

    def _sample(x_row_1d: mx.array, am_j: int) -> None:
        nonlocal done
        cand = int(new_to_old[am_j])
        pen = (
            _repeated_4gram_penalties(gen_toks, min_prior_hits=_REPEAT_4GRAM_MIN_HITS, stop_token_ids=stop_token_ids)
            if (repeat_4gram_breaker and cand not in stop_token_ids)
            else {}
        )
        if grammar is None:
            if pen and cand in pen:
                row_lg = _row_lg(x_row_1d)
                _, pen_am_j = _apply_repeat_penalties_row(row_lg, pen, old_to_new)
                cand = int(new_to_old[pen_am_j])
            if cand in stop_token_ids:
                done = True
                queue.clear()
                return
            gen_toks.append(cand)
            if len(gen_toks) >= max_tokens:
                done = True
                queue.clear()
                return
            queue.append(cand)
            return

        assert matcher is not None
        if (not (pen and cand in pen)) and matcher.validate_tokens([cand]):
            pred = cand
        else:
            row_lg = _row_lg(x_row_1d)
            eff_am_j = am_j
            if pen:
                row_lg, eff_am_j = _apply_repeat_penalties_row(row_lg, pen, old_to_new)
            pred, _ = _pick_valid_token_safe(grammar, model, matcher, row_lg, eff_am_j, x_row_mx=x_row_1d)
            pred = int(pred)
        matcher.consume_token(pred)
        gen_toks.append(pred)
        if matcher.is_stopped() and matcher.is_accepting():
            done = True
            queue.clear()
            return
        queue.append(pred)
        ff = matcher.compute_ff_tokens()
        if ff:
            matcher.consume_tokens(ff)
            gen_toks.extend(ff)
            if (matcher.is_stopped() and matcher.is_accepting()) or len(gen_toks) >= max_tokens:
                done = True
                queue.clear()
                return
            queue.extend(ff)
        if len(gen_toks) >= max_tokens:
            done = True
            queue.clear()

    _sample(init_x[0, 0], int(init_am[0].item()))

    while not done and queue:
        tok = queue.popleft()
        x_s, am_s = model.forward_decode_step_slot(
            mx.array([[tok]], dtype=mx.int32),
            cache,
            off_cur,
            slot_idx,
            n_keep=1,
            return_logits=False,
        )
        off_cur = off_cur + 1
        if not queue:
            mx.eval(am_s)  # guard: allow-eval (CPU mock L_q=1 oracle argmax D2H)
            _sample(x_s[0, 0], int(am_s[0].item()))

    return gen_toks


class MockSlotGemma4Model:
    """CPU mock of `FastGemma4Model` verifying SWA ring integrity + exact KV rewind at every step."""

    def __init__(
        self,
        vocab_size: int,
        predict_fn: Callable[[list[int], bool], tuple[int, dict[int, float] | None]],
        *,
        window_size: int = 16,
        enable_moe: bool = False,
        hidden_dim: int = 8,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.new_to_old = np.arange(self.vocab_size, dtype=np.int32)
        self.old_to_new = np.arange(self.vocab_size, dtype=np.int32)
        self.window_size = int(window_size)
        self.enable_moe = bool(enable_moe)
        self.kv_i8 = False
        self.hidden_dim = int(hidden_dim)
        self._predict_fn = predict_fn
        self._row_logits_table: dict[int, dict[int, float]] = {}
        self._next_row_tag = 1
        self.l1_calls = 0
        self.mtp_verify_calls = 0
        self.keep_from_col_calls = 0
        self.swa_corruption_events = 0
        self.slot_cache_swa_caps: list[int] = []

    def prefill_prefix(self, sys_ids: Sequence[int]) -> dict[str, Any]:
        return {"l_sys": len(sys_ids), "sys_toks": [int(t) for t in sys_ids]}

    def make_slot_cache(
        self,
        prefix_kv: dict[str, Any],
        batch_size: int = 1,
        doc_cap_full: int = 512,
        swa_ring_cap: int = 32,
        kv_i8: bool = False,
        drain_slack: int = 16,
        kv_sketch_k: int | None = None,
        kv_sketch_min_seq_len: int | None = None,
    ) -> dict[str, Any]:
        _ = kv_sketch_k, kv_sketch_min_seq_len
        if swa_ring_cap < self.window_size or (swa_ring_cap & (swa_ring_cap - 1)) != 0:
            raise ValueError(f"swa_ring_cap={swa_ring_cap} must be power of 2 >= {self.window_size}")
        self.slot_cache_swa_caps.append(int(swa_ring_cap))
        return {
            "batch_size": batch_size,
            "l_sys": int(prefix_kv["l_sys"]),
            "sys_toks": list(prefix_kv.get("sys_toks", [])),
            "swa_cap": int(swa_ring_cap),
            "full_cap": int(doc_cap_full + drain_slack),
            "drain_slack": int(drain_slack),
            "kv_i8": bool(kv_i8),
            "swa_ring": [None] * int(swa_ring_cap),
            "full_kv": [None] * int(doc_cap_full + drain_slack),
            "layers": [{"cap": int(swa_ring_cap), "ring": True}, {"cap": int(doc_cap_full + drain_slack), "ring": False}],
        }

    def make_batch_cache(
        self,
        prefix_kv: dict[str, Any],
        batch_size: int = 1,
        doc_cap_full: int = 512,
        swa_ring_cap: int = 512,
    ) -> dict[str, Any]:
        return {
            "batch_size": batch_size,
            "l_sys": int(prefix_kv["l_sys"]),
            "swa_ring_cap": int(swa_ring_cap),
            "doc_cap_full": int(doc_cap_full),
        }

    def prefill_suffix_batch(
        self,
        suf_ids_list: Sequence[Sequence[int]],
        cache: dict[str, Any],
        *,
        group_size: int = 8,
        apply_softcap: bool = True,
    ) -> tuple[mx.array, mx.array]:
        _ = group_size, apply_softcap
        bsz = len(suf_ids_list)
        l_sys = int(cache["l_sys"])
        lg0 = mx.zeros((bsz, 1, self.vocab_size), dtype=mx.bfloat16)
        ob0 = mx.array([l_sys + len(s) for s in suf_ids_list], dtype=mx.int32)
        return lg0, ob0

    def _scatter_token(self, cache: dict[str, Any], logical_pos: int, tok_id: int) -> None:
        l_sys = cache["l_sys"]
        priv = logical_pos - l_sys
        if priv < 0:
            return
        cache["full_kv"][priv] = (logical_pos, int(tok_id))
        cache["swa_ring"][priv & (cache["swa_cap"] - 1)] = (logical_pos, int(tok_id))

    def _check_swa_and_reconstruct_prefix(self, cache: dict[str, Any], q_pos: int) -> list[int]:
        """Verify EVERY position in SWA window `[max(0, q_pos - win + 1), q_pos]` is intact in `swa_ring`."""
        l_sys = cache["l_sys"]
        win = self.window_size
        swa_cap = cache["swa_cap"]
        t_lo = max(0, q_pos - win + 1)
        for pos in range(max(l_sys, t_lo), q_pos + 1):
            priv = pos - l_sys
            entry = cache["swa_ring"][priv & (swa_cap - 1)]
            full_entry = cache["full_kv"][priv]
            if entry is None or full_entry is None or entry[0] != pos or entry != full_entry:
                self.swa_corruption_events += 1
                raise AssertionError(
                    f"SWA ring corruption at q_pos={q_pos}, needed pos={pos}: "
                    f"swa_ring[{priv & (swa_cap - 1)}]={entry} vs full_kv[{priv}]={full_entry} "
                    f"(swa_cap={swa_cap}, window_size={win})"
                )
        prefix = list(cache["sys_toks"])
        for pos in range(l_sys, q_pos + 1):
            fe = cache["full_kv"][pos - l_sys]
            assert fe is not None and fe[0] == pos
            prefix.append(fe[1])
        return prefix

    def _encode_hidden_for_step(self, prefix: list[int], *, is_committed_col: bool = True) -> tuple[mx.array, int]:
        top_tok, sparse_scores = self._predict_fn(prefix, is_committed_col)
        tag = self._next_row_tag
        self._next_row_tag += 1
        scores = dict(sparse_scores) if sparse_scores is not None else {int(top_tok): 10.0}
        self._row_logits_table[tag] = scores
        h_np = np.zeros((self.hidden_dim,), dtype=np.float32)
        h_np[0] = float(tag)
        return mx.array(h_np, dtype=mx.bfloat16), int(top_tok)

    def _apply_lm_head(self, x_in: mx.array, apply_softcap: bool = True) -> mx.array:
        _ = apply_softcap
        mx.eval(x_in)
        tag = int(round(float(x_in[0, 0, 0].item())))
        scores = self._row_logits_table[tag]
        lg = np.full((1, 1, self.vocab_size), -20.0, dtype=np.float32)
        for tid, val in scores.items():
            if 0 <= int(tid) < self.vocab_size:
                lg[0, 0, int(tid)] = float(val)
        return mx.array(lg, dtype=mx.bfloat16)

    def prefill_slots_lazy_lg(
        self,
        suf_ids_list: Sequence[Sequence[int]],
        slot_indices: Sequence[int],
        cache: dict[str, Any],
        *,
        group_size: int = 8,
        return_logits: bool = False,
    ) -> tuple[mx.array, mx.array, list[int]]:
        _ = slot_indices, group_size
        suf = [int(t) for t in suf_ids_list[0]]
        l_sys = cache["l_sys"]
        for idx, tok in enumerate(suf):
            self._scatter_token(cache, l_sys + idx, tok)
        last_pos = l_sys + len(suf) - 1
        prefix = self._check_swa_and_reconstruct_prefix(cache, last_pos)
        h_row, top_tok = self._encode_hidden_for_step(prefix)
        x_out = h_row.reshape(1, 1, self.hidden_dim)
        cache["_last_x_in"] = x_out
        if return_logits:
            return self._apply_lm_head(x_out, apply_softcap=True), mx.array([top_tok], dtype=mx.int32), [l_sys + len(suf)]
        return x_out, mx.array([top_tok], dtype=mx.int32), [l_sys + len(suf)]

    def forward_decode_step_slot(
        self,
        toks: mx.array,
        cache: dict[str, Any],
        off_b: mx.array,
        slot_idx: mx.array,
        *,
        n_keep: int = 1,
        return_logits: bool = False,
    ) -> tuple[mx.array, mx.array]:
        _ = slot_idx, n_keep, return_logits
        self.l1_calls += 1
        mx.eval(toks, off_b)
        tok = int(toks[0, 0].item())
        pos = int(off_b[0].item())
        self._scatter_token(cache, pos, tok)
        prefix = self._check_swa_and_reconstruct_prefix(cache, pos)
        h_row, top_tok = self._encode_hidden_for_step(prefix)
        return h_row.reshape(1, 1, self.hidden_dim), mx.array([top_tok], dtype=mx.int32)

    def forward_verify_mtp_slot(
        self,
        toks: mx.array,
        cache: dict[str, Any],
        off_b: mx.array,
        slot_idx: mx.array | None = None,
        *,
        return_logits: bool = False,
        keep_from_col: int = 0,
    ) -> tuple[mx.array, mx.array]:
        _ = slot_idx, return_logits
        self.mtp_verify_calls += 1
        if keep_from_col > 0:
            self.keep_from_col_calls += 1
        mx.eval(toks, off_b)
        seq = [int(v) for v in toks[0].tolist()]
        base_off = int(off_b[0].item())
        # Step 1: Scatter ALL L_q tokens BEFORE attention (exact production `forward_verify_mtp_slot` behavior).
        for j, tok in enumerate(seq):
            self._scatter_token(cache, base_off + j, tok)
        # Step 2: Check SWA integrity & compute causal predictions for `[keep_from_col .. L_q - 1]`.
        h_rows: list[mx.array] = []
        am_vals: list[int] = []
        for j in range(int(keep_from_col), len(seq)):
            prefix = self._check_swa_and_reconstruct_prefix(cache, base_off + j)
            h_r, top_t = self._encode_hidden_for_step(prefix, is_committed_col=(j == 0 or int(keep_from_col) > 0))
            h_rows.append(h_r)
            am_vals.append(top_t)
        x_out = mx.stack(h_rows, axis=0)[None]
        am_out = mx.array([am_vals], dtype=mx.int32)
        return x_out, am_out


def _sha256_tokens(toks: Sequence[int]) -> str:
    return hashlib.sha256(np.asarray(list(toks), dtype=np.int32).tobytes()).hexdigest()


def _make_sequence_predictor(
    prompt: Sequence[int],
    target: Sequence[int],
    *,
    eos_id: int = 1,
    inject_invalid_at: dict[int, tuple[int, int]] | None = None,
) -> Callable[[list[int], bool], tuple[int, dict[int, float] | None]]:
    """Context-sensitive oracle: enforces exact prefix on committed columns; returns poison on diverged drafts."""
    p_list = [int(t) for t in prompt]
    t_list = [int(t) for t in target]
    inv_map = inject_invalid_at or {}

    def _predict(prefix: list[int], is_committed_col: bool = True) -> tuple[int, dict[int, float] | None]:
        assert prefix[: len(p_list)] == p_list, "Prompt prefix corrupted!"
        step = len(prefix) - len(p_list)
        if prefix[len(p_list) :] != t_list[:step]:
            if is_committed_col:
                raise AssertionError(
                    f"Committed KV rewind/history mismatch at step={step}: "
                    f"got {prefix[len(p_list):]} vs expected {t_list[:step]}"
                )
            return 0, {0: 10.0}
        if step >= len(t_list):
            return eos_id, {eos_id: 10.0}
        gold = t_list[step]
        if step in inv_map:
            bad_tok, fallback_tok = inv_map[step]
            return bad_tok, {bad_tok: 12.0, fallback_tok: 9.0}
        return gold, {gold: 10.0}

    return _predict


@pytest.fixture(scope="module")
def tokenizer() -> FastGemma4Tokenizer:
    tok_path = resolve_paths().resolve_tokenizer_json(local_files_only=True)
    return FastGemma4Tokenizer(tok_path)


# ---------------------------------------------------------------------------
# 1. Dispatch Guards
# ---------------------------------------------------------------------------


def test_dispatch_guards_b1_dense_only() -> None:
    """Strictly gate promoted `SessionSuffixTree` linear verify to `B == 1` dense Gemma-4 models."""
    dense_mock = MockSlotGemma4Model(128, lambda _p, _c=True: (1, None), enable_moe=False)
    moe_mock = MockSlotGemma4Model(128, lambda _p, _c=True: (1, None), enable_moe=True)

    assert should_use_session_suffix_b1(
        dense_mock, batch_w=1, use_ane=False, temperature=0.0, speculative=None, mtp_drafter_active=False
    )
    assert should_use_session_suffix_b1(
        dense_mock, batch_w=1, use_ane=False, temperature=0.0, speculative=True, mtp_drafter_active=False
    )

    for bw in (0, 2, 4, 8, 64):
        assert not should_use_session_suffix_b1(
            dense_mock, batch_w=bw, use_ane=False, temperature=0.0, speculative=None, mtp_drafter_active=False
        )
    assert not should_use_session_suffix_b1(
        moe_mock, batch_w=1, use_ane=False, temperature=0.0, speculative=True, mtp_drafter_active=False
    )
    assert not should_use_session_suffix_b1(
        dense_mock, batch_w=1, use_ane=False, temperature=0.2, speculative=True, mtp_drafter_active=False
    )
    assert not should_use_session_suffix_b1(
        dense_mock, batch_w=1, use_ane=True, temperature=0.0, speculative=True, mtp_drafter_active=False
    )
    assert not should_use_session_suffix_b1(
        dense_mock, batch_w=1, use_ane=False, temperature=0.0, speculative=False, mtp_drafter_active=False
    )
    assert not should_use_session_suffix_b1(
        dense_mock, batch_w=1, use_ane=False, temperature=0.0, speculative=True, mtp_drafter_active=True
    )

    class _NoSlotModel:
        enable_moe = False

    assert not should_use_session_suffix_b1(
        _NoSlotModel(), batch_w=1, use_ane=False, temperature=0.0, speculative=True, mtp_drafter_active=False
    )


# ---------------------------------------------------------------------------
# 2. Safe SWA Ring Cap & Wrap Safety Clamp
# ---------------------------------------------------------------------------


def test_safe_swa_ring_cap_formula_and_wrap_invariant() -> None:
    """Verify `compute_safe_spec_swa_ring_cap` & runtime wrap clamp prevent SWA clobbering across ring wraps."""
    assert compute_safe_spec_swa_ring_cap(512, max_draft_k=7) == 1024
    assert compute_safe_spec_swa_ring_cap(512, max_draft_k=8) == 1024
    assert compute_safe_spec_swa_ring_cap(16, max_draft_k=7) == 32

    win = 16
    prompt = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    session_turn = [10, 11, 12, 13, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41] * 3
    target = (
        [30, 31, 32, 90, 34, 35, 36, 91, 38, 39, 40, 92]
        + [10, 11, 12, 13, 30, 31, 32, 93, 34, 35, 36, 94]
        + [38, 39, 40, 41, 10, 11, 12, 13, 30, 31, 32, 33, 34, 35, 36, 37]
    )

    # 1. Unclamped `swa_ring_cap == window_size` (16) corrupts live SWA slots on wrap.
    pred_fn = _make_sequence_predictor(prompt, target)
    m_bad = MockSlotGemma4Model(128, pred_fn, window_size=win)
    c_bad = m_bad.make_slot_cache(m_bad.prefill_prefix([]), swa_ring_cap=16, doc_cap_full=128)
    _, _, offs_bad = m_bad.prefill_slots_lazy_lg([prompt], [0], c_bad)
    with pytest.raises(AssertionError, match="SWA ring corruption"):
        m_bad.forward_verify_mtp_slot(
            mx.array([[30, 31, 32, 33, 34, 35]], dtype=mx.int32),
            c_bad,
            mx.array(offs_bad, dtype=mx.int32),
            mx.array([0], dtype=mx.int32),
        )

    # 2. Pure L_q=1 reference oracle on safe swa_ring_cap=32.
    m_ref = MockSlotGemma4Model(128, pred_fn, window_size=win)
    c_ref = m_ref.make_slot_cache(m_ref.prefill_prefix([]), swa_ring_cap=32, doc_cap_full=128)
    x0_r, am0_r, off_r = m_ref.prefill_slots_lazy_lg([prompt], [0], c_ref)
    ref_toks = run_decode_vanilla_l1_oracle(
        m_ref, frozenset({1}), None, x0_r, am0_r, mx.array(off_r, dtype=mx.int32), c_ref, max_tokens=len(target)
    )
    assert ref_toks == target

    # 3. Safe `swa_ring_cap=compute_safe_spec_swa_ring_cap(16, 7)==32`: full W=8 runs across wraps with 0 clobbers!
    safe_cap = compute_safe_spec_swa_ring_cap(win, max_draft_k=7)
    m_safe = MockSlotGemma4Model(128, pred_fn, window_size=win)
    c_safe = m_safe.make_slot_cache(m_safe.prefill_prefix([]), swa_ring_cap=safe_cap, doc_cap_full=128)
    x0_s, am0_s, off_s = m_safe.prefill_slots_lazy_lg([prompt], [0], c_safe)
    dr = SessionSuffixTree(adaptive_gate=False)
    dr.add_session_tokens(session_turn)
    res_safe = run_decode_session_suffix_b1(
        m_safe,  # type: ignore[arg-type]
        frozenset({1}),
        None,
        x0_s,
        mx.array(off_s, dtype=mx.int32),
        c_safe,
        prompt,
        init_am=am0_s,
        max_tokens=len(target),
        max_verify_tokens=8,
        drafter=dr,
        preserve_session=True,
        repeat_4gram_breaker=False,
    )
    assert m_safe.swa_corruption_events == 0
    assert res_safe["spec_verify_calls"] >= 3
    assert res_safe["total_draft_accepted"] >= 15
    assert _sha256_tokens(res_safe["gen_toks"][0]) == _sha256_tokens(ref_toks)

    # 4. External caller passing minimal `swa_ring_cap == 16`: step-time clamp drops safely at wrap, 0 clobbers!
    m_clamp = MockSlotGemma4Model(128, pred_fn, window_size=win)
    c_clamp = m_clamp.make_slot_cache(m_clamp.prefill_prefix([]), swa_ring_cap=16, doc_cap_full=128)
    x0_c, am0_c, off_c = m_clamp.prefill_slots_lazy_lg([prompt], [0], c_clamp)
    dr2 = SessionSuffixTree(adaptive_gate=False)
    dr2.add_session_tokens(session_turn)
    res_clamp = run_decode_session_suffix_b1(
        m_clamp,  # type: ignore[arg-type]
        frozenset({1}),
        None,
        x0_c,
        mx.array(off_c, dtype=mx.int32),
        c_clamp,
        prompt,
        init_am=am0_c,
        max_tokens=len(target),
        max_verify_tokens=8,
        drafter=dr2,
        preserve_session=True,
        repeat_4gram_breaker=False,
    )
    assert m_clamp.swa_corruption_events == 0
    assert _sha256_tokens(res_clamp["gen_toks"][0]) == _sha256_tokens(ref_toks)


# ---------------------------------------------------------------------------
# 3. Linear Verify Rewind, L_q <= 8 Ceiling, & `init_am=None` Entry Path
# ---------------------------------------------------------------------------


def test_linear_verify_partial_rejection_rewind_and_lq8_cap() -> None:
    """Verify exact KV rewind on 0/1/3/7 draft acceptances, strict `L_q <= 8` cap, and `init_am=None` parity."""
    prompt = [5, 6, 7, 8]
    prior = [5, 6, 7, 8, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
    target = [20, 99, 5, 6, 7, 8, 20, 21, 98, 5, 6, 7, 8, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]

    pred_fn = _make_sequence_predictor(prompt, target)
    m = MockSlotGemma4Model(128, pred_fn, window_size=32)
    c = m.make_slot_cache(m.prefill_prefix([]), swa_ring_cap=64, doc_cap_full=128)
    x0, am0, off0 = m.prefill_slots_lazy_lg([prompt], [0], c)
    dr = SessionSuffixTree(adaptive_gate=False)
    dr.add_session_tokens(prior)

    # Deliberately pass max_verify_tokens=12 -> must clamp strictly to L_q <= 8!
    res = run_decode_session_suffix_b1(
        m,  # type: ignore[arg-type]
        frozenset({1}),
        None,
        x0,
        mx.array(off0, dtype=mx.int32),
        c,
        prompt,
        init_am=am0,
        max_tokens=len(target),
        max_verify_tokens=12,
        drafter=dr,
        preserve_session=True,
        repeat_4gram_breaker=False,
    )
    assert res["gen_toks"][0] == target
    assert res["max_lq_observed"] <= 8
    assert res["total_draft_accepted"] >= 10
    assert res["verify_steps"] < len(target)
    assert res["speculative_backend"] == "session_suffix_linear"

    # Also verify `init_am=None` (logits `[1, 1, V]` entry path) matches bit-exactly!
    m2 = MockSlotGemma4Model(128, pred_fn, window_size=32)
    c2 = m2.make_slot_cache(m2.prefill_prefix([]), swa_ring_cap=64, doc_cap_full=128)
    lg0, _, off2 = m2.prefill_slots_lazy_lg([prompt], [0], c2, return_logits=True)
    dr2 = SessionSuffixTree(adaptive_gate=False)
    dr2.add_session_tokens(prior)
    res2 = run_decode_session_suffix_b1(
        m2,  # type: ignore[arg-type]
        frozenset({1}),
        None,
        lg0,
        mx.array(off2, dtype=mx.int32),
        c2,
        prompt,
        init_am=None,
        max_tokens=len(target),
        max_verify_tokens=8,
        drafter=dr2,
        preserve_session=True,
        repeat_4gram_breaker=False,
    )
    assert res2["gen_toks"][0] == target


# ---------------------------------------------------------------------------
# 4. Multi-Turn Session Reuse & Tail Sealing
# ---------------------------------------------------------------------------


def test_multiturn_session_reuse_and_tail_sealing(tokenizer: FastGemma4Tokenizer) -> None:
    """Turn 1 output (incl. final tail) is sealed into session ring and cuts Turn 2 verify steps >= 2.0x."""
    turn1_prompt = tokenizer.encode("Write function merge_ids:")
    turn1_target = tokenizer.encode(
        "def merge_ids(left: list[int], right: list[int], limit: int = 128) -> list[int]:\n"
        "    out: list[int] = []\n"
        "    for item in left:\n"
        "        if len(out) < limit:\n"
        "            out.append(item)\n"
        "    for item in right:\n"
        "        if len(out) < limit:\n"
        "            out.append(item)\n"
        "    return out\n"
    )
    turn2_prompt = tokenizer.encode("Update merge_ids default limit to 256:")
    turn2_target = tokenizer.encode(
        "def merge_ids(left: list[int], right: list[int], limit: int = 256) -> list[int]:\n"
        "    out: list[int] = []\n"
        "    for item in left:\n"
        "        if len(out) < limit:\n"
        "            out.append(item)\n"
        "    for item in right:\n"
        "        if len(out) < limit:\n"
        "            out.append(item)\n"
        "    return out\n"
    )

    session_dr = SessionSuffixTree(max_bytes=4 * 1024 * 1024, adaptive_gate=True)
    assert session_dr.memory_bytes() <= 4 * 1024 * 1024

    m1 = MockSlotGemma4Model(tokenizer.vocab_size, _make_sequence_predictor(turn1_prompt, turn1_target), window_size=512)
    c1 = m1.make_slot_cache(m1.prefill_prefix([]), swa_ring_cap=1024, doc_cap_full=512)
    x1, a1, o1 = m1.prefill_slots_lazy_lg([turn1_prompt], [0], c1)
    r1 = run_decode_session_suffix_b1(
        m1,  # type: ignore[arg-type]
        GEMMA4_EOS_TOKEN_IDS,
        None,
        x1,
        mx.array(o1, dtype=mx.int32),
        c1,
        turn1_prompt,
        init_am=a1,
        max_tokens=len(turn1_target),
        drafter=session_dr,
        preserve_session=True,
        repeat_4gram_breaker=False,
    )
    assert r1["gen_toks"][0] == turn1_target

    m2_sess = MockSlotGemma4Model(tokenizer.vocab_size, _make_sequence_predictor(turn2_prompt, turn2_target), window_size=512)
    c2_sess = m2_sess.make_slot_cache(m2_sess.prefill_prefix([]), swa_ring_cap=1024, doc_cap_full=512)
    x2, a2, o2 = m2_sess.prefill_slots_lazy_lg([turn2_prompt], [0], c2_sess)
    r2_sess = run_decode_session_suffix_b1(
        m2_sess,  # type: ignore[arg-type]
        GEMMA4_EOS_TOKEN_IDS,
        None,
        x2,
        mx.array(o2, dtype=mx.int32),
        c2_sess,
        turn2_prompt,
        init_am=a2,
        max_tokens=len(turn2_target),
        drafter=session_dr,
        preserve_session=True,
        repeat_4gram_breaker=False,
    )

    m2_cold = MockSlotGemma4Model(tokenizer.vocab_size, _make_sequence_predictor(turn2_prompt, turn2_target), window_size=512)
    c2_cold = m2_cold.make_slot_cache(m2_cold.prefill_prefix([]), swa_ring_cap=1024, doc_cap_full=512)
    x2c, a2c, o2c = m2_cold.prefill_slots_lazy_lg([turn2_prompt], [0], c2_cold)
    r2_cold = run_decode_session_suffix_b1(
        m2_cold,  # type: ignore[arg-type]
        GEMMA4_EOS_TOKEN_IDS,
        None,
        x2c,
        mx.array(o2c, dtype=mx.int32),
        c2_cold,
        turn2_prompt,
        init_am=a2c,
        max_tokens=len(turn2_target),
        drafter=None,
        preserve_session=False,
        repeat_4gram_breaker=False,
    )

    assert _sha256_tokens(r2_sess["gen_toks"][0]) == _sha256_tokens(turn2_target)
    assert _sha256_tokens(r2_cold["gen_toks"][0]) == _sha256_tokens(turn2_target)
    step_cut = r2_cold["verify_steps"] / max(r2_sess["verify_steps"], 1)
    assert step_cut >= 2.0, f"Expected >=2.0x cross-turn step cut, got {step_cut:.2f}x"
    assert r2_sess["suffix_memory_bytes"] <= 4 * 1024 * 1024


# ---------------------------------------------------------------------------
# 5. Real `llguidance` Grammar, `compute_ff_tokens()`, Leaf Reuse, `keep_from_col`
# ---------------------------------------------------------------------------


def test_grammar_ff_boundary_leaf_reuse_and_keep_from_col(tokenizer: FastGemma4Tokenizer) -> None:
    """Verify 100% SHA-256 parity with real `llguidance` `GrammarHelper`, `ff` spans, & lazy mask fallback."""
    schema = {
        "type": "object",
        "properties": {
            "service": {"type": "string"},
            "status": {"type": "string", "enum": ["healthy", "degraded", "down"]},
            "latency_ms": {"type": "integer"},
            "region": {"type": "string"},
        },
        "required": ["service", "status", "latency_ms", "region"],
        "additionalProperties": False,
    }
    prompt_base = tokenizer.encode("Extract service incident JSON:")

    for ws_flex, seps in ((False, (",", ":")), (True, (",", ": "))):
        gh = GrammarHelper(tokenizer, schema, whitespace_flexible=ws_flex)
        sep_c, sep_k = seps
        hist_1 = f'{{"service"{sep_k}"billing-worker"{sep_c}"status"{sep_k}"degraded"{sep_c}"latency_ms"{sep_k}245{sep_c}"region"{sep_k}"us-west-2"}}'
        hist_2 = f'{{"service"{sep_k}"auth-gateway"{sep_c}"status"{sep_k}"healthy"{sep_c}"latency_ms"{sep_k}14{sep_c}"region"{sep_k}"us-east-1"}}'
        target_str = f'{{"service"{sep_k}"billing-worker"{sep_c}"status"{sep_k}"degraded"{sep_c}"latency_ms"{sep_k}14{sep_c}"region"{sep_k}"us-west-2"}}'

        upfront = list(gh.upfront_ff)
        upfront_txt = tokenizer.decode(upfront) if upfront else ""
        assert target_str.startswith(upfront_txt)
        rem_target = list(tokenizer.encode(target_str[len(upfront_txt) :]))
        prefill_ids = list(prompt_base) + upfront

        m_probe = gh.new_matcher()
        inject_map: dict[int, tuple[int, int]] = {}
        bad_candidate = int(tokenizer.encode("@@@")[0])
        pos_p = 0
        while pos_p < len(rem_target) and not m_probe.is_stopped():
            tok_p = int(rem_target[pos_p])
            if not inject_map and not m_probe.validate_tokens([bad_candidate]):
                inject_map[pos_p] = (bad_candidate, tok_p)
            assert m_probe.validate_tokens([tok_p]) and m_probe.consume_token(tok_p)
            pos_p += 1
            if not m_probe.is_stopped():
                ff_p = [int(t) for t in m_probe.compute_ff_tokens()]
                if ff_p and rem_target[pos_p : pos_p + len(ff_p)] == ff_p:
                    m_probe.consume_tokens(ff_p)
                    pos_p += len(ff_p)

        pred_fn = _make_sequence_predictor(prefill_ids, rem_target, inject_invalid_at=inject_map)

        m_ref = MockSlotGemma4Model(tokenizer.vocab_size, pred_fn, window_size=512)
        c_ref = m_ref.make_slot_cache(m_ref.prefill_prefix([]), swa_ring_cap=1024, doc_cap_full=256, kv_i8=True)
        x_r, a_r, o_r = m_ref.prefill_slots_lazy_lg([prefill_ids], [0], c_ref)
        ref_gen = run_decode_vanilla_l1_oracle(
            m_ref, GEMMA4_EOS_TOKEN_IDS, gh, x_r, a_r, mx.array(o_r, dtype=mx.int32), c_ref, max_tokens=128
        )
        assert gh.validate_token_sequence(upfront + ref_gen)

        dr = SessionSuffixTree(adaptive_gate=False)
        dr.add_session_tokens(tokenizer.encode(hist_1))
        dr.add_session_tokens(tokenizer.encode(hist_2))
        m_spec = MockSlotGemma4Model(tokenizer.vocab_size, pred_fn, window_size=512)
        c_spec = m_spec.make_slot_cache(m_spec.prefill_prefix([]), swa_ring_cap=1024, doc_cap_full=256, kv_i8=True)
        x_s, a_s, o_s = m_spec.prefill_slots_lazy_lg([prefill_ids], [0], c_spec)
        res_spec = run_decode_session_suffix_b1(
            m_spec,  # type: ignore[arg-type]
            GEMMA4_EOS_TOKEN_IDS,
            gh,
            x_s,
            mx.array(o_s, dtype=mx.int32),
            c_spec,
            prefill_ids,
            init_am=a_s,
            max_tokens=128,
            max_verify_tokens=8,
            drafter=dr,
            preserve_session=True,
            enable_ff_jump=True,
            repeat_4gram_breaker=False,
        )

        spec_gen = res_spec["gen_toks"][0]
        assert _sha256_tokens(upfront + spec_gen) == _sha256_tokens(upfront + ref_gen)
        assert gh.validate_token_sequence(upfront + spec_gen)
        assert res_spec["valid_schemas"] == [True]
        assert res_spec["mask_fallbacks"] >= 1
        assert res_spec["total_draft_accepted"] >= 4
        if not ws_flex:
            assert res_spec["ff_tokens"] > 0
            assert m_spec.keep_from_col_calls >= 1


# ---------------------------------------------------------------------------
# 6. Cold Prose Adaptive K=0 Fallback
# ---------------------------------------------------------------------------


def test_cold_prose_adaptive_k0_fallback(tokenizer: FastGemma4Tokenizer) -> None:
    """Cold non-repetitive prose falls back cleanly to native `forward_decode_step_slot` (`K=0`)."""
    prompt = tokenizer.encode("Write an evocative short paragraph about an autumn harbor at dawn:")
    prose = tokenizer.encode(
        "Salt mist curled around weathered cedar pilings while distant foghorns answered across the pewter bay. "
        "Fishermen coiled hemp ropes beside rusted winches, watching silver gulls wheel over tidepools filled with "
        "translucent kelp, crushed shells, and cold rainwater from midnight squalls."
    )
    distractor = tokenizer.encode(
        "def process_items(records): return [r for r in records if r is not None and len(r) > 0]"
    )

    dr = SessionSuffixTree(adaptive_gate=True)
    dr.add_session_tokens(distractor)
    pred_fn = _make_sequence_predictor(prompt, prose)
    m = MockSlotGemma4Model(tokenizer.vocab_size, pred_fn, window_size=512)
    c = m.make_slot_cache(m.prefill_prefix([]), swa_ring_cap=1024, doc_cap_full=256)
    x0, a0, o0 = m.prefill_slots_lazy_lg([prompt], [0], c)
    res = run_decode_session_suffix_b1(
        m,  # type: ignore[arg-type]
        GEMMA4_EOS_TOKEN_IDS,
        None,
        x0,
        mx.array(o0, dtype=mx.int32),
        c,
        prompt,
        init_am=a0,
        max_tokens=len(prose),
        max_verify_tokens=8,
        drafter=dr,
        preserve_session=True,
        repeat_4gram_breaker=False,
    )
    assert _sha256_tokens(res["gen_toks"][0]) == _sha256_tokens(prose)
    total_dec_steps = res["k0_steps"] + res["spec_verify_calls"]
    k0_rate = res["k0_steps"] / max(total_dec_steps, 1)
    assert k0_rate >= 0.85, f"Expected >=85% native K=0 fallback on cold prose, got {k0_rate * 100:.1f}%"
    assert m.l1_calls == res["k0_steps"]


# ---------------------------------------------------------------------------
# 7. `repeat_4gram_breaker` Parity vs Pure L_q=1 Oracle
# ---------------------------------------------------------------------------


def test_repeat_4gram_breaker_parity_cpu() -> None:
    """Verify `run_decode_session_suffix_b1(..., repeat_4gram_breaker=True)` matches `L_q=1` oracle bit-exactly."""
    prompt = [10, 11, 12, 13]
    # Repeating 4-gram [20, 21, 22, 23] with second-best escape token 77 (2.0 below 10.0 < 8.0 penalty -> triggers!)
    loop = [20, 21, 22, 23]
    escape_tok = 77
    eos_tok = 1

    def _loop_predict(prefix: list[int], is_committed_col: bool = True) -> tuple[int, dict[int, float] | None]:
        _ = is_committed_col
        gen = prefix[len(prompt) :]
        if escape_tok in gen:
            idx_e = gen.index(escape_tok)
            tail = [80, 81, 82, eos_tok]
            rem = len(gen) - idx_e - 1
            tok = tail[rem] if rem < len(tail) else eos_tok
            return tok, {tok: 10.0}
        nxt = loop[len(gen) % len(loop)]
        return nxt, {nxt: 10.0, escape_tok: 8.5}

    # Oracle with repeat_4gram_breaker=True
    m_ref = MockSlotGemma4Model(128, _loop_predict, window_size=64)
    c_ref = m_ref.make_slot_cache(m_ref.prefill_prefix([]), swa_ring_cap=128, doc_cap_full=128)
    x_r, a_r, o_r = m_ref.prefill_slots_lazy_lg([prompt], [0], c_ref)
    ref_toks = run_decode_vanilla_l1_oracle(
        m_ref,
        frozenset({eos_tok}),
        None,
        x_r,
        a_r,
        mx.array(o_r, dtype=mx.int32),
        c_ref,
        max_tokens=48,
        repeat_4gram_breaker=True,
    )
    assert escape_tok in ref_toks and ref_toks[-3:] == [80, 81, 82]

    # Speculative `run_decode_session_suffix_b1` with session containing the loop -> must break at the EXACT same token!
    dr = SessionSuffixTree(adaptive_gate=False)
    dr.add_session_tokens(prompt + loop * 6)
    m_spec = MockSlotGemma4Model(128, _loop_predict, window_size=64)
    c_spec = m_spec.make_slot_cache(m_spec.prefill_prefix([]), swa_ring_cap=128, doc_cap_full=128)
    x_s, a_s, o_s = m_spec.prefill_slots_lazy_lg([prompt], [0], c_spec)
    res_spec = run_decode_session_suffix_b1(
        m_spec,  # type: ignore[arg-type]
        frozenset({eos_tok}),
        None,
        x_s,
        mx.array(o_s, dtype=mx.int32),
        c_spec,
        prompt,
        init_am=a_s,
        max_tokens=48,
        max_verify_tokens=8,
        drafter=dr,
        preserve_session=True,
        repeat_4gram_breaker=True,
    )
    assert res_spec["spec_verify_calls"] >= 1
    assert _sha256_tokens(res_spec["gen_toks"][0]) == _sha256_tokens(ref_toks)


# ---------------------------------------------------------------------------
# 8. Engine Session LRU Registry, Tenant Isolation & `close()` Cleanup
# ---------------------------------------------------------------------------


def test_engine_session_registry_lru_ephemeral_isolation_and_close() -> None:
    """Verify 0-byte lazy init, LRU eviction, <=4 MiB cap, tenant isolation, and `close()` cleanup on real Engine."""
    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    eng._session_drafter_max_bytes = 4 * 1024 * 1024
    eng._max_drafter_sessions = 2
    eng._session_drafters = collections.OrderedDict()
    eng._ephemeral_suffix_drafter = None
    assert len(eng._session_drafters) == 0

    s_a, keep_a = eng._resolve_session_suffix_drafter(session_id="sess-a")
    s_b, keep_b = eng._resolve_session_suffix_drafter(session_id="sess-b")
    assert keep_a is True and keep_b is True
    assert s_a is not s_b
    assert s_a.memory_bytes() <= 4 * 1024 * 1024
    assert s_b.memory_bytes() <= 4 * 1024 * 1024

    # Touch sess-a so sess-b becomes LRU; adding sess-c must evict sess-b!
    assert eng._resolve_session_suffix_drafter(session_id="sess-a")[0] is s_a
    s_c, _ = eng._resolve_session_suffix_drafter(session_id="sess-c")
    assert len(eng._session_drafters) == 2
    assert eng._resolve_session_suffix_drafter(session_id="sess-a")[0] is s_a
    assert eng._resolve_session_suffix_drafter(session_id="sess-c")[0] is s_c
    assert eng._resolve_session_suffix_drafter(session_id="sess-b")[0] is not s_b

    # Ephemeral default path reuses buffer cleanly with reset_session() -> zero cross-tenant leakage!
    ep1, keep1 = eng._resolve_session_suffix_drafter()
    ep2, keep2 = eng._resolve_session_suffix_drafter()
    assert keep1 is False and keep2 is False and ep1 is ep2

    secret_seq = [101, 102, 103, 104, 105, 106, 107, 108]
    ep1.add_session_tokens(secret_seq)
    prompt_b = [101, 102, 103, 104]
    target_b = [201, 202, 203, 204]
    m_b = MockSlotGemma4Model(512, _make_sequence_predictor(prompt_b, target_b), window_size=32)
    c_b = m_b.make_slot_cache(m_b.prefill_prefix([]), swa_ring_cap=64, doc_cap_full=64)
    xb, ab, ob = m_b.prefill_slots_lazy_lg([prompt_b], [0], c_b)
    res_b = run_decode_session_suffix_b1(
        m_b,  # type: ignore[arg-type]
        frozenset({1}),
        None,
        xb,
        mx.array(ob, dtype=mx.int32),
        c_b,
        prompt_b,
        init_am=ab,
        max_tokens=len(target_b),
        drafter=ep2,
        preserve_session=False,
        repeat_4gram_breaker=False,
    )
    assert res_b["gen_toks"][0] == target_b
    assert res_b["spec_verify_calls"] == 0, "Ephemeral drafter leaked prior tenant tokens!"

    # Clear single session, then verify `close()` releases remaining sessions and ephemeral drafter.
    assert eng.clear_session_drafters("sess-c") == 1
    assert eng.clear_session_drafters("nonexistent") == 0
    eng.close()
    assert len(eng._session_drafters) == 0
    assert eng._ephemeral_suffix_drafter is None


# ---------------------------------------------------------------------------
# 9. End-to-End `FastGemma4Engine.generate` / `generate_batch` Dispatch Matrix
# ---------------------------------------------------------------------------


def test_engine_generate_batch_end_to_end_dispatch_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `FastGemma4Engine.generate` / `generate_batch` routes `B==1` dense to `session_suffix_linear`
    and cleanly bypasses it for `B > 1`, `enable_moe=True`, `temperature > 0`, `speculative=False`, and `use_ane=True`.
    """
    turn1_prompt = [2, 10, 11, 12, 13]
    turn1_target = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45]
    turn2_prompt = [2, 10, 11, 12, 14]
    turn2_target = [30, 31, 32, 33, 34, 35, 36, 37, 99, 39, 40, 41, 42, 43, 44, 45]

    class _StubTok:
        bos_token_id = 2
        stop_token_ids = frozenset({1})

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return " ".join(str(int(t)) for t in ids)

    prompt_map = {
        "turn1": (turn1_prompt, turn1_target),
        "turn2": (turn2_prompt, turn2_target),
    }

    pl_calls: list[int] = []
    roll_calls: list[int] = []
    ane_calls: list[int] = []

    def _fake_pl(_model: Any, _stop: Any, _g: Any, _lg: Any, _ob: Any, _c: Any, _wp: Any, B: int, **_kw: Any) -> dict[str, Any]:
        pl_calls.append(int(B))
        return {
            "decode_sec": 0.001,
            "gen_toks": [[50, 51] for _ in range(B)],
            "tot_out_tok": 2 * B,
            "ff_tokens": 0,
            "used_speculative": True,
        }

    def _fake_roll(_model: Any, _stop: Any, _g: Any, _pkv: Any, sufs: Any, **_kw: Any) -> dict[str, Any]:
        n = len(sufs)
        roll_calls.append(n)
        return {
            "prefill_sec": 0.001,
            "decode_sec": 0.001,
            "gen_toks": [[60, 61] for _ in range(n)],
            "valid_schemas": [True for _ in range(n)],
            "tot_out_tok": 2 * n,
            "llm_steps": 1,
            "ff_early14_steps": 0,
            "ff_tokens": 0,
            "mask_fallbacks": 0,
            "used_speculative": False,
        }

    def _fake_ane_ingest(_model: Any, _cache: Any, sufs_w: Any, _ane_cur: Any, _lcp: int):
        ane_calls.append(len(sufs_w))
        return mx.zeros((len(sufs_w), 1, 128), dtype=mx.bfloat16), mx.array([5] * len(sufs_w), dtype=mx.int32), 0.0, 0.0, 0.0

    monkeypatch.setattr(g4_engine_mod, "run_decode_prompt_lookup", _fake_pl)
    monkeypatch.setattr(g4_engine_mod, "run_decode_rolling", _fake_roll)
    monkeypatch.setattr(g4_engine_mod, "ingest_ane_finish_tail_and_last", _fake_ane_ingest)

    def _make_engine(*, enable_moe: bool = False, ane_available: bool = False, active_key: str = "turn1") -> tuple[FastGemma4Engine, MockSlotGemma4Model]:
        p_ids, t_ids = prompt_map[active_key]
        pred_fn = _make_sequence_predictor(p_ids, t_ids)
        model = MockSlotGemma4Model(128, pred_fn, window_size=512, enable_moe=enable_moe)
        e = FastGemma4Engine.__new__(FastGemma4Engine)
        e.model = model  # type: ignore[assignment]
        e.tokenizer = _StubTok()  # type: ignore[assignment]
        e.default_mode = "gpu"
        e.profile = "auto"
        e.ane_available = bool(ane_available)
        e.default_max_b_slots = 16
        e._gpu_lock = threading.Lock()
        e.mtp_drafter = None
        e._mtp_drafter_auto = False
        e._mtp_drafter_auto_attempted = True
        e._kv_i8_requested = False
        e._session_drafter_max_bytes = 4 * 1024 * 1024
        e._max_drafter_sessions = 4
        e._session_drafters = collections.OrderedDict()
        e._ephemeral_suffix_drafter = None
        e._host_hw = {"supports_apple10": False}
        e._host_ram_gib = 48.0
        e.silicon_policy = None
        e.encode_prompts = lambda ps, **_kw: [list(prompt_map.get(str(p), (turn1_prompt, turn1_target))[0]) for p in ps]  # type: ignore[method-assign]
        e._resolve_prefix_kv = lambda sys_ids, **_kw: {"l_sys": len(sys_ids), "sys_toks": list(sys_ids)}  # type: ignore[method-assign]
        e._maybe_get_ane_ring = lambda *_a, **_kw: None  # type: ignore[method-assign]
        e._engine_apple10_nax = lambda: False  # type: ignore[method-assign]
        e._maybe_ensure_mtp_drafter = lambda **_kw: None  # type: ignore[method-assign]
        e._has_mtp_drafter_candidate = lambda: False  # type: ignore[method-assign]
        e._effective_ane_ring_variant = lambda: "fp16"  # type: ignore[method-assign]

        class _FakeAneWorker:
            def run_wave_cpu_ane(self, sufs: Any) -> dict[str, Any]:
                return {"sufs": sufs}

        e._get_ane_worker = lambda *_a, **_kw: _FakeAneWorker()  # type: ignore[method-assign]
        return e, model

    # 1. B==1 dense multi-turn `session_id` -> routes to `session_suffix_linear` with `swa_ring_cap == 1024`!
    eng, m_dense = _make_engine(active_key="turn1")
    res_t1 = eng.generate_batch(["turn1"], max_tokens=len(turn1_target), temperature=0.0, session_id="dev-session")
    assert res_t1.stats["speculative"] is True
    assert res_t1.stats["speculative_backend"] == "session_suffix_linear"
    assert res_t1.stats["rolling"] is False
    assert res_t1.stats["suffix_memory_bytes"] <= 4 * 1024 * 1024
    assert m_dense.slot_cache_swa_caps == [1024]
    assert res_t1.items[0].token_ids == turn1_target
    assert "dev-session" in eng._session_drafters

    # Turn 2 on same `session_id` via `generate()` wrapper -> reuses session drafter & verifies speculative drafts!
    m_dense._predict_fn = _make_sequence_predictor(turn2_prompt, turn2_target)
    item_t2 = eng.generate("turn2", max_tokens=len(turn2_target), temperature=0.0, session_id="dev-session")
    assert item_t2.token_ids == turn2_target
    assert m_dense.mtp_verify_calls >= 1, "Turn 2 should have executed speculative verify against Turn 1 session ring"
    assert m_dense.slot_cache_swa_caps == [1024, 1024]

    # 2. B==2 -> bypasses `session_suffix_linear`, hits `run_decode_prompt_lookup`!
    res_b2 = eng.generate_batch(["turn1", "turn2"], max_tokens=8, temperature=0.0, session_id="dev-session")
    assert res_b2.stats.get("speculative_backend") != "session_suffix_linear"
    assert pl_calls == [2]

    # 3. B==8 -> bypasses `session_suffix_linear`, hits `run_decode_rolling`!
    res_b8 = eng.generate_batch(["turn1"] * 8, max_tokens=8, temperature=0.0)
    assert res_b8.stats["rolling"] is True
    assert res_b8.stats.get("speculative_backend") != "session_suffix_linear"
    assert roll_calls == [8]

    # 4. B==1 with temperature > 0 -> bypasses `session_suffix_linear`, hits `run_decode_rolling`!
    res_temp = eng.generate_batch(["turn1"], max_tokens=8, temperature=0.7, session_id="dev-session")
    assert res_temp.stats["rolling"] is True
    assert res_temp.stats.get("speculative_backend") != "session_suffix_linear"
    assert roll_calls == [8, 1]

    # 5. B==1 with speculative=False -> bypasses `session_suffix_linear`, hits `run_decode_rolling`!
    res_nospec = eng.generate_batch(["turn1"], max_tokens=8, temperature=0.0, speculative=False)
    assert res_nospec.stats["rolling"] is True
    assert res_nospec.stats.get("speculative_backend") != "session_suffix_linear"
    assert roll_calls == [8, 1, 1]

    # 6. B==1 MoE (`enable_moe=True`) -> strictly excluded from `session_suffix_linear`!
    eng_moe, m_moe = _make_engine(enable_moe=True, active_key="turn1")
    res_moe = eng_moe.generate_batch(["turn1"], max_tokens=8, temperature=0.0, session_id="moe-sess")
    assert res_moe.stats.get("speculative_backend") != "session_suffix_linear"
    assert m_moe.slot_cache_swa_caps == []
    assert pl_calls == [2, 1]

    # 7. B==1 `use_ane=True` (mode="hetero" with ANE available) -> strictly excluded from `session_suffix_linear`!
    eng_ane, m_ane = _make_engine(ane_available=True, active_key="turn1")
    monkeypatch.setattr(g4_engine_mod, "can_use_ane_prefix", lambda _lcp, _suf: True)
    res_ane = eng_ane.generate_batch(["turn1"], max_tokens=8, temperature=0.0, mode="hetero", speculative=True)
    assert res_ane.stats.get("speculative_backend") != "session_suffix_linear"
    assert m_ane.slot_cache_swa_caps == []
    assert ane_calls == [1]
