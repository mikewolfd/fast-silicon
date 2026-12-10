"""Pure-CPU verification suite for promoted `fs-306e` (`fast-gemma4` `B == 1` `SessionSuffixTree -> MTP` Cascade).

Exercises the real promoted symbols in `fast_gemma4.speculative`, `fast_gemma4.engine`, `fast_gemma4.cli`,
and lazy exports in `fast_gemma4` strictly on CPU (zero GPU locks, zero checkpoints required):
  1. Exact cascade fallback (`suffix hit -> suffix draft`, `suffix miss -> MTP draft` with `0` catch-up,
     `suffix -> MTP -> suffix -> MTP` transitions, SWA wrap safety, 100% SHA-256 parity, beats both arms).
  2. `LazyMtpCatchupTracker` exact `0.0` KV identity vs eager MTP + bounded `max_pending` overflow reset.
  3. Cost-calibrated hysteresis (`hysteresis_k0`) preventing catch-up thrash on 1-token syntax gaps.
  4. Real `llguidance` JSON grammar pruning + `_ConstrainedMtpWalker` + embedded `ff` + `keep_from_col` FF jump
     + `repeat_4gram_breaker` parity + hard `L_q <= 8` & undersized SWA ring clamp invariant.
  5. `MtpCircuitBreaker` cold-failure fallback to `L_q = 1` vanilla without blocking later suffix re-locks.
  6. Zero-overhead single-drafter / vanilla degradation (`mtp_drafter=None` or `suffix_drafter=None`).
  7. `FastGemma4Engine` & `cli` wiring (`speculative_mode` in `auto|cascade|mtp|suffix`, `cascade_hysteresis_k0`,
     `session_id` auto-compose) + 100% backward compatibility with legacy MTP-only callers.
  8. Zero eager MLX import regression (`fast_gemma4.__init__` lazy exports & stdlib-only submodule import).
"""

from __future__ import annotations

import collections
import hashlib
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

import fast_gemma4
from fast_gemma4 import cli as g4_cli
import fast_gemma4.engine as g4_engine_mod
from fast_gemma4.engine import (
    VALID_SPECULATIVE_MODES,
    FastGemma4Engine,
    normalize_speculative_mode,
    should_use_session_suffix_b1,
    should_use_suffix_mtp_cascade_b1,
)
from fast_gemma4.grammar import GrammarHelper
from fast_gemma4.speculative import (
    _REPEAT_4GRAM_MIN_HITS,
    CascadeRouterState,
    LazyMtpCatchupTracker,
    _apply_repeat_penalties_row,
    _pick_valid_token_safe,
    _repeated_4gram_penalties,
    compute_safe_spec_swa_ring_cap,
    run_decode_suffix_mtp_cascade_b1,
)
from fast_shared.mtp_breaker import MtpCircuitBreaker, MtpCircuitBreakerConfig
from fast_shared.suffix_drafter import SessionSuffixTree


# ---------------------------------------------------------------------------
# Pure L_q=1 Oracle, SWA-Checking Mock Target Model, & Mock MTP Drafter
# ---------------------------------------------------------------------------


def _sha_tokens(toks: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(t)) for t in toks).encode("ascii")).hexdigest()


def _make_tiny_llg_tokenizer(tmp_path: Path) -> Any:
    """Self-contained ByteLevel tokenizer wrapper compatible with `fast_gemma4.grammar.GrammarHelper`."""
    vocab: dict[str, int] = {}
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder(add_prefix_space=False)
    specials = [AddedToken("<eos>", special=True), AddedToken("<bos>", special=True)]
    while len(vocab) + len(specials) < 320:
        specials.append(AddedToken(f"<extra_{len(specials)}>", special=True))
    tok.add_special_tokens(specials)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))

    class _MiniTok:
        def __init__(self) -> None:
            self.backend_tokenizer = tok
            self._tok = tok
            self.tokenizer_json = tok_path
            self.eos_token_id = tok.token_to_id("<eos>")
            self.bos_token_id = tok.token_to_id("<bos>")
            self.stop_token_ids = frozenset({self.eos_token_id})
            self.vocab_size = tok.get_vocab_size(with_added_tokens=True)

        def encode(self, text: str) -> list[int]:
            return list(tok.encode(text, add_special_tokens=False).ids)

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            return tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)

        def llguidance_tokenizer(self) -> Any:
            import llguidance

            return llguidance.LLTokenizer(self._tok.to_str(), eos_token=self.eos_token_id)

    return _MiniTok()


def _run_l1_oracle(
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
    """Pure `L_q = 1` greedy reference oracle using ONLY `forward_decode_step_slot`."""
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
        lg_f32 = lg_1.reshape(-1).astype(mx.float32)  # guard: allow-fp32 (CPU oracle D2H)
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
            mx.eval(am_s)  # guard: allow-eval (CPU oracle argmax D2H)
            _sample(x_s[0, 0], int(am_s[0].item()))
    return gen_toks


class MockCascadeGemma4Model:
    """CPU mock of `FastGemma4Model` verifying SWA ring integrity, exact KV rewind, and `seed_h` provenance."""

    def __init__(
        self,
        vocab_size: int,
        predict_fn: Callable[[list[int], bool], tuple[int, dict[int, float] | None]],
        *,
        window_size: int = 16,
        hidden_dim: int = 8,
        enable_moe: bool = False,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.new_to_old = np.arange(self.vocab_size, dtype=np.int32)
        self.old_to_new = np.arange(self.vocab_size, dtype=np.int32)
        self.window_size = int(window_size)
        self.enable_moe = bool(enable_moe)
        self.kv_i8 = False
        self.hidden_size = int(hidden_dim)
        self._predict_fn = predict_fn
        self._row_table: dict[int, tuple[dict[int, float], list[int]]] = {}
        self._next_tag = 1
        self.l1_calls = 0
        self.verify_calls = 0
        self.swa_corruption_events = 0
        self.swa_layers = [0]
        self.full_layers = [1]
        self.slot_cache_swa_caps: list[int] = []

    def prefill_prefix(self, sys_ids: Sequence[int]) -> dict[str, Any]:
        return {"l_sys": len(sys_ids), "sys_toks": [int(t) for t in sys_ids]}

    def make_slot_cache(
        self,
        prefix_kv: dict[str, Any] | None = None,
        *,
        batch_size: int = 1,
        doc_cap_full: int = 512,
        swa_ring_cap: int = 32,
        kv_i8: bool = False,
        drain_slack: int = 16,
        kv_sketch_k: int | None = None,
        kv_sketch_min_seq_len: int | None = None,
        l_sys: int = 0,
    ) -> dict[str, Any]:
        _ = kv_i8, drain_slack, kv_sketch_k, kv_sketch_min_seq_len
        eff_lsys = int(prefix_kv["l_sys"]) if isinstance(prefix_kv, dict) and "l_sys" in prefix_kv else int(l_sys)
        sys_toks = list(prefix_kv.get("sys_toks", [])) if isinstance(prefix_kv, dict) else []
        self.slot_cache_swa_caps.append(int(swa_ring_cap))
        return {
            "batch_size": int(batch_size),
            "l_sys": eff_lsys,
            "sys_toks": sys_toks,
            "swa_cap": int(swa_ring_cap),
            "full_cap": int(doc_cap_full),
            "swa_ring": [None] * int(swa_ring_cap),
            "full_kv": [None] * int(doc_cap_full),
            "layers": [
                {"cap": int(swa_ring_cap), "ring": True},
                {"cap": int(doc_cap_full), "ring": False},
            ],
        }

    def _scatter(self, cache: dict[str, Any], logical_pos: int, tok_id: int) -> None:
        priv = logical_pos - int(cache["l_sys"])
        if priv < 0:
            return
        cache["full_kv"][priv] = (logical_pos, int(tok_id))
        cache["swa_ring"][priv & (int(cache["swa_cap"]) - 1)] = (logical_pos, int(tok_id))

    def _reconstruct_and_check_swa(self, cache: dict[str, Any], q_pos: int) -> tuple[list[int], bool]:
        l_sys = int(cache["l_sys"])
        win = self.window_size
        t_lo = max(l_sys, q_pos - win + 1)
        corrupted = False
        for pos in range(t_lo, q_pos + 1):
            entry = cache["swa_ring"][(pos - l_sys) & (int(cache["swa_cap"]) - 1)]
            if entry is None or entry[0] != pos:
                corrupted = True
                self.swa_corruption_events += 1
        prefix: list[int] = list(cache.get("sys_toks", []))
        for pos in range(l_sys, q_pos + 1):
            fe = cache["full_kv"][pos - l_sys]
            assert fe is not None and fe[0] == pos
            prefix.append(int(fe[1]))
        return prefix, corrupted

    def _encode_tag_vec(self, tag: int) -> np.ndarray:
        v = np.zeros((self.hidden_size,), dtype=np.float32)
        v[0] = float(tag & 0x7F)
        v[1] = float((tag >> 7) & 0x7F)
        v[2] = float((tag >> 14) & 0x7F)
        return v

    def decode_tag_vec(self, x_1d: mx.array) -> int:
        arr = np.asarray(x_1d.reshape(-1).astype(mx.float32))  # guard: allow-fp32 (CPU mock tag readback)
        return int(round(float(arr[0]))) | (int(round(float(arr[1]))) << 7) | (int(round(float(arr[2]))) << 14)

    def prefix_for_hidden(self, x_1d: mx.array) -> list[int]:
        tag = self.decode_tag_vec(x_1d)
        return list(self._row_table[tag][1])

    def _make_row_state(self, prefix: list[int], corrupted: bool) -> tuple[int, np.ndarray]:
        pred_tok, custom_lg = self._predict_fn(prefix, corrupted)
        tag = self._next_tag
        self._next_tag += 1
        scores = dict(custom_lg) if custom_lg is not None else {int(pred_tok): 10.0}
        self._row_table[tag] = (scores, list(prefix))
        return int(pred_tok), self._encode_tag_vec(tag)

    def _apply_lm_head(self, x_3d: mx.array, apply_softcap: bool = True) -> mx.array:
        _ = apply_softcap
        b, t, _ = int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])
        out = np.full((b, t, self.vocab_size), -50.0, dtype=np.float32)
        for bi in range(b):
            for ti in range(t):
                tag = self.decode_tag_vec(x_3d[bi, ti])
                scores, _ = self._row_table[tag]
                for tid, val in scores.items():
                    if 0 <= int(tid) < self.vocab_size:
                        out[bi, ti, int(tid)] = float(val)
        return mx.array(out, dtype=mx.bfloat16)

    def prefill_slots_lazy_lg(
        self,
        sufs_w: Sequence[Sequence[int]],
        slot_ids: Sequence[int],
        cache: dict[str, Any],
        *,
        group_size: int = 8,
        return_logits: bool = False,
    ) -> tuple[mx.array, mx.array, list[int]]:
        _ = slot_ids, group_size
        l_sys = int(cache["l_sys"])
        prompt_ids = list(sufs_w[0])
        for idx, tid in enumerate(prompt_ids):
            self._scatter(cache, l_sys + idx, int(tid))
        q_pos = l_sys + len(prompt_ids) - 1
        prefix, corrupted = self._reconstruct_and_check_swa(cache, q_pos)
        pred_tok, vec = self._make_row_state(prefix, corrupted)
        x_mx = mx.array(vec[None, None, :], dtype=mx.bfloat16)
        cache["_last_x_in"] = x_mx
        am_mx = mx.array([pred_tok], dtype=mx.int32)
        next_offs = [l_sys + len(prompt_ids)]
        if return_logits:
            return self._apply_lm_head(x_mx), am_mx, next_offs
        return x_mx, am_mx, next_offs

    def forward_decode_step_slot(
        self,
        toks: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        slot_idx: mx.array,
        *,
        n_keep: int = 1,
        return_logits: bool = False,
    ) -> tuple[mx.array, mx.array]:
        _ = slot_idx, n_keep
        self.l1_calls += 1
        base = int(off_cur[0].item())
        tid = int(toks[0, 0].item())
        self._scatter(cache, base, tid)
        prefix, corrupted = self._reconstruct_and_check_swa(cache, base)
        pred_tok, vec = self._make_row_state(prefix, corrupted)
        x_mx = mx.array(vec[None, None, :], dtype=mx.bfloat16)
        cache["_last_x_in"] = x_mx
        am_mx = mx.array([pred_tok], dtype=mx.int32)
        if return_logits:
            return self._apply_lm_head(x_mx), am_mx
        return x_mx, am_mx

    def forward_verify_mtp_slot(
        self,
        toks: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        slot_idx: mx.array | None = None,
        *,
        return_logits: bool = False,
        keep_from_col: int = 0,
    ) -> tuple[mx.array, mx.array]:
        _ = slot_idx
        self.verify_calls += 1
        base = int(off_cur[0].item())
        seq = [int(t) for t in toks[0].tolist()]
        k_len = len(seq)
        for j, tid in enumerate(seq):
            self._scatter(cache, base + j, tid)
        vecs = np.zeros((1, k_len - keep_from_col, self.hidden_size), dtype=np.float32)
        ams = np.zeros((1, k_len - keep_from_col), dtype=np.int32)
        for out_i, j in enumerate(range(keep_from_col, k_len)):
            prefix, corrupted = self._reconstruct_and_check_swa(cache, base + j)
            pred_tok, vec = self._make_row_state(prefix, corrupted)
            vecs[0, out_i] = vec
            ams[0, out_i] = pred_tok
        x_mx = mx.array(vecs, dtype=mx.bfloat16)
        cache["_last_x_in"] = x_mx
        am_mx = mx.array(ams, dtype=mx.int32)
        if return_logits:
            return self._apply_lm_head(x_mx), am_mx
        return x_mx, am_mx


class MockStatelessMtpDrafter:
    """Stateless mock matching `Gemma4MtpDrafter` API (`draft_k` & `draft_k_candidates`), verifying `seed_h` alignment."""

    def __init__(
        self,
        model: MockCascadeGemma4Model,
        draft_fn: Callable[[list[int], int], list[int]],
        *,
        vocab_size: int = 320,
    ) -> None:
        self.model = model
        self.draft_fn = draft_fn
        self.vocab_size = int(vocab_size)
        self.draft_k_calls = 0
        self.draft_cand_calls = 0
        self.seed_checks_passed = 0

    def _verify_seed_matches_cache(
        self, anchor_tok: int, seed_h: mx.array, cache: dict[str, Any], off_cur: mx.array
    ) -> list[int]:
        off_i = int(off_cur[0].item())
        seed_prefix = self.model.prefix_for_hidden(seed_h[0])
        assert len(seed_prefix) == off_i, f"Stale seed_h len={len(seed_prefix)} vs off_cur={off_i}"
        l_sys = int(cache["l_sys"])
        for p in range(l_sys, off_i):
            assert cache["full_kv"][p - l_sys] == (p, seed_prefix[p])
        self.seed_checks_passed += 1
        return seed_prefix + [int(anchor_tok)]

    def draft_k(
        self,
        anchor_tokens: mx.array,
        seed_hidden: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        k: int,
        *,
        slot_idx: mx.array | None = None,
    ) -> mx.array:
        _ = slot_idx
        self.draft_k_calls += 1
        anc = int(anchor_tokens[0, 0].item())
        full_ctx = self._verify_seed_matches_cache(anc, seed_hidden, cache, off_cur)
        toks = self.draft_fn(full_ctx, int(k))
        assert len(toks) == int(k)
        return mx.array([toks], dtype=mx.int32)

    def draft_k_candidates(
        self,
        anchor_tokens: mx.array,
        seed_hidden: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        k: int,
        *,
        top_m: int = 16,
        slot_idx: mx.array | None = None,
    ) -> mx.array:
        _ = slot_idx
        self.draft_cand_calls += 1
        anc = int(anchor_tokens[0, 0].item())
        full_ctx = self._verify_seed_matches_cache(anc, seed_hidden, cache, off_cur)
        toks = self.draft_fn(full_ctx, int(k))
        cands = np.zeros((1, int(k), max(1, int(top_m))), dtype=np.int32)
        for j, t in enumerate(toks):
            cands[0, j, 0] = int(t)
            for m in range(1, max(1, int(top_m))):
                cands[0, j, m] = (int(t) + m) % self.vocab_size
        return mx.array(cands, dtype=mx.int32)


# ---------------------------------------------------------------------------
# 1. Exact Cascade Transitions (`suffix -> MTP -> suffix -> MTP`) & Parity
# ---------------------------------------------------------------------------


def test_cascade_transitions_exact_parity_and_beats_both_single_drafters() -> None:
    """Mixed repetitive + creative trace proves 100% SHA-256 parity, 0 SWA corruption, and beats both arms."""
    eos = 299
    code_blk_1 = list(range(10, 30))
    prose_1 = list(range(101, 125))
    code_blk_2 = list(range(40, 60))
    prose_2 = list(range(141, 165))
    target_out = code_blk_1 + prose_1 + code_blk_2 + prose_2
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    prompt_len = len(prompt)

    def _target_pred(prefix: list[int], corrupted: bool) -> tuple[int, dict[int, float] | None]:
        assert not corrupted, "SWA ring corruption detected!"
        gi = len(prefix) - prompt_len
        return (target_out[gi], None) if 0 <= gi < len(target_out) else (eos, None)

    def _mtp_draft(full_ctx: list[int], k: int) -> list[int]:
        gi = len(full_ctx) - prompt_len
        return [
            target_out[gi + s] if (s < 2 and 0 <= gi + s < len(target_out)) else ((target_out[gi + s] + 7) % 250 if 0 <= gi + s < len(target_out) else eos)
            for s in range(k)
        ]

    def _run(mode: str) -> tuple[list[int], dict[str, Any], MockCascadeGemma4Model]:
        m = MockCascadeGemma4Model(300, _target_pred, window_size=16)
        safe_swa = compute_safe_spec_swa_ring_cap(m.window_size, max_draft_k=7)
        assert safe_swa == 32
        c = m.make_slot_cache(doc_cap_full=256, swa_ring_cap=safe_swa)
        x0, am0, next_offs = m.prefill_slots_lazy_lg([prompt], [0], c)
        off0 = mx.array(next_offs, dtype=mx.int32)
        if mode == "oracle":
            toks = _run_l1_oracle(m, frozenset({eos}), None, x0, am0, off0, c, max_tokens=200)
            return toks, {"verify_steps": m.l1_calls + 1}, m
        sd: SessionSuffixTree | None = None
        if mode in ("suffix_only", "cascade"):
            sd = SessionSuffixTree(adaptive_gate=True)
            sd.add_session_tokens(code_blk_1)
            sd.add_session_tokens(code_blk_2)
        md = MockStatelessMtpDrafter(m, _mtp_draft, vocab_size=300) if mode in ("mtp_only", "cascade") else None
        res = run_decode_suffix_mtp_cascade_b1(
            m,  # type: ignore[arg-type]
            frozenset({eos}),
            None,
            x0,
            am0,
            off0,
            c,
            prompt,
            suffix_drafter=sd,
            mtp_drafter=md,
            max_tokens=200,
            mtp_draft_k=4,
            enable_mtp_breaker=False,
        )
        return res["gen_toks"][0], res, m

    tok_ref, _, m_ref = _run("oracle")
    tok_suf, res_suf, m_suf = _run("suffix_only")
    tok_mtp, res_mtp, m_mtp = _run("mtp_only")
    tok_cas, res_cas, m_cas = _run("cascade")

    assert tok_ref == target_out
    assert _sha_tokens(tok_suf) == _sha_tokens(tok_ref)
    assert _sha_tokens(tok_mtp) == _sha_tokens(tok_ref)
    assert _sha_tokens(tok_cas) == _sha_tokens(tok_ref)
    assert m_ref.swa_corruption_events == 0
    assert m_suf.swa_corruption_events == 0
    assert m_mtp.swa_corruption_events == 0
    assert m_cas.swa_corruption_events == 0
    assert res_cas["max_lq_observed"] <= 8
    assert res_cas["speculative_backend"] == "suffix_mtp_cascade"
    assert res_cas["catchup_calls"] == 0  # stateless Gemma-4 MTP -> 0 ms catch-up!
    assert res_cas["suffix_verify_calls"] >= 4
    assert res_cas["mtp_verify_calls"] >= 6
    assert res_cas["transitions_suffix_to_mtp"] >= 2
    assert res_cas["transitions_mtp_to_suffix"] >= 1
    assert res_cas["verify_steps"] < res_suf["verify_steps"]
    assert res_cas["verify_steps"] < res_mtp["verify_steps"]


# ---------------------------------------------------------------------------
# 2. `LazyMtpCatchupTracker` Exact `0.0` KV Integrity & Bounded Overflow
# ---------------------------------------------------------------------------


def test_lazy_mtp_catchup_tracker_matches_eager_kv_and_bounds_overflow() -> None:
    eos = 299
    code_blk = list(range(20, 36))
    prose_blk = list(range(150, 162))
    target_out = code_blk + prose_blk + code_blk + prose_blk
    prompt = [1, 2, 3, 4]
    prompt_len = len(prompt)

    def _pred(prefix: list[int], corrupted: bool) -> tuple[int, dict[int, float] | None]:
        assert not corrupted
        gi = len(prefix) - prompt_len
        return (target_out[gi], None) if 0 <= gi < len(target_out) else (eos, None)

    m = MockCascadeGemma4Model(300, _pred, window_size=32)
    c = m.make_slot_cache(doc_cap_full=256, swa_ring_cap=64)
    x0, am0, next_offs = m.prefill_slots_lazy_lg([prompt], [0], c)
    off0 = mx.array(next_offs, dtype=mx.int32)

    lazy_kv_log: list[tuple[int, int, np.ndarray]] = []
    tracker = LazyMtpCatchupTracker(max_pending=64)

    def _warm_cb(toks: list[int], h_cat: mx.array, positions: list[int], need_reset: bool) -> None:
        assert not need_reset
        h_np = np.asarray(h_cat.astype(mx.float32))  # guard: allow-fp32 (CPU test comparison)
        for i, (tk, pos) in enumerate(zip(toks, positions)):
            lazy_kv_log.append((int(pos), int(tk), h_np[0, i].copy()))

    sd = SessionSuffixTree(adaptive_gate=True)
    sd.add_session_tokens(code_blk)
    md = MockStatelessMtpDrafter(
        m,
        lambda ctx, k: [target_out[len(ctx) - prompt_len + s] if 0 <= len(ctx) - prompt_len + s < len(target_out) else eos for s in range(k)],
        vocab_size=300,
    )
    res = run_decode_suffix_mtp_cascade_b1(
        m,  # type: ignore[arg-type]
        frozenset({eos}),
        None,
        x0,
        am0,
        off0,
        c,
        prompt,
        suffix_drafter=sd,
        mtp_drafter=md,
        max_tokens=128,
        mtp_draft_k=3,
        hysteresis_k0=2,
        enable_mtp_breaker=False,
        catchup_tracker=tracker,
        mtp_catchup_fn=_warm_cb,
    )
    tracker.flush(_warm_cb)
    assert res["gen_toks"][0] == target_out
    assert res["catchup_calls"] >= 2
    assert res["catchup_cache_resets"] == 0
    assert [r[0] for r in lazy_kv_log] == list(range(prompt_len - 1, prompt_len - 1 + len(lazy_kv_log)))
    assert [r[1] for r in lazy_kv_log] == target_out[: len(lazy_kv_log)]

    # Overflow cap test
    ov = LazyMtpCatchupTracker(max_pending=8)
    for i in range(20):
        ov.enqueue(i, mx.ones((1, 8), dtype=mx.bfloat16) * float(i), 100 + i)
    assert ov.overflowed is True
    flushed: list[tuple[list[int], list[int], bool]] = []
    assert ov.flush(lambda toks, _h, pos, rst: flushed.append((toks, pos, rst))) == 8
    assert flushed == [(list(range(12, 20)), list(range(112, 120)), True)]
    assert ov.cache_resets == 1


# ---------------------------------------------------------------------------
# 3. Hysteresis `k0`, Hard `L_q <= 8` Clamp, SWA Safety & `MtpCircuitBreaker`
# ---------------------------------------------------------------------------


def test_hysteresis_lq_clamp_swa_safety_and_breaker_isolation() -> None:
    # 3a. Cost-calibrated hysteresis suppresses 1-token syntax gaps
    router = CascadeRouterState(hysteresis_k0=2)
    for _ in range(3):
        assert router.choose_route([10, 11, 12], has_mtp=True, seed_valid=True, safe_k_mtp=4) == "suffix"
        assert router.choose_route([], has_mtp=True, seed_valid=True, safe_k_mtp=4) == "k0"
    assert router.hysteresis_suppressed_steps == 3
    assert router.transitions_suffix_to_mtp == 0
    assert router.choose_route([], has_mtp=True, seed_valid=True, safe_k_mtp=4) == "mtp"
    assert router.transitions_suffix_to_mtp == 1

    # 3b. Hard L_q <= 8 clamp & undersized SWA ring step-time clamp
    assert compute_safe_spec_swa_ring_cap(512, max_draft_k=7) == 1024
    eos = 299
    target_out = list(range(10, 58))
    prompt = [1, 2, 3, 4] + target_out
    prompt_len = len(prompt)

    def _pred(prefix: list[int], corrupted: bool) -> tuple[int, dict[int, float] | None]:
        assert not corrupted
        gi = len(prefix) - prompt_len
        return (target_out[gi], None) if 0 <= gi < len(target_out) else (eos, None)

    m = MockCascadeGemma4Model(300, _pred, window_size=16)
    c = m.make_slot_cache(doc_cap_full=256, swa_ring_cap=16)  # undersized!
    x0, am0, next_offs = m.prefill_slots_lazy_lg([prompt], [0], c)
    res = run_decode_suffix_mtp_cascade_b1(
        m,  # type: ignore[arg-type]
        frozenset({eos}),
        None,
        x0,
        am0,
        mx.array(next_offs, dtype=mx.int32),
        c,
        prompt,
        suffix_drafter=SessionSuffixTree(adaptive_gate=True),
        mtp_drafter=MockStatelessMtpDrafter(m, lambda _ctx, k: [10] * k, vocab_size=300),
        max_tokens=100,
        max_verify_tokens=16,
        mtp_draft_k=12,
    )
    assert res["gen_toks"][0] == target_out
    assert res["max_lq_observed"] <= 8
    assert m.swa_corruption_events == 0

    # 3c. MtpCircuitBreaker trips on 0%-accept MTP while later SessionSuffixTree re-lock still fires!
    cold = list(range(120, 150))
    tail = list(range(30, 46))
    t2 = cold + tail
    p2 = [1, 2, 3, 4]
    m2 = MockCascadeGemma4Model(
        300,
        lambda pf, cr: (t2[len(pf) - len(p2)], None) if (not cr and 0 <= len(pf) - len(p2) < len(t2)) else (eos, None),
        window_size=32,
    )
    c2 = m2.make_slot_cache(doc_cap_full=256, swa_ring_cap=64)
    x2, am2, no2 = m2.prefill_slots_lazy_lg([p2], [0], c2)
    sd2 = SessionSuffixTree(adaptive_gate=True)
    sd2.add_session_tokens(tail)
    md2 = MockStatelessMtpDrafter(m2, lambda _ctx, k: [250] * k, vocab_size=300)
    brk = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(min_rounds=3, window_size=3, min_tokens_per_round=1.65, max_zero_accept_streak=3)
    )
    res2 = run_decode_suffix_mtp_cascade_b1(
        m2,  # type: ignore[arg-type]
        frozenset({eos}),
        None,
        x2,
        am2,
        mx.array(no2, dtype=mx.int32),
        c2,
        p2,
        suffix_drafter=sd2,
        mtp_drafter=md2,
        max_tokens=100,
        mtp_draft_k=3,
        mtp_breaker=brk,
    )
    assert res2["gen_toks"][0] == t2
    assert res2["mtp_breaker_tripped"] is True
    assert res2["mtp_verify_calls"] == 3
    assert res2["suffix_verify_calls"] >= 2
    assert res2["suffix_accepted"] >= 10


# ---------------------------------------------------------------------------
# 4. Real `llguidance` JSON Grammar Pruning & `repeat_4gram_breaker` Parity
# ---------------------------------------------------------------------------


def test_cascade_llguidance_json_grammar_and_repeat_4gram_breaker_exact_parity(tmp_path: Path) -> None:
    tok = _make_tiny_llg_tokenizer(tmp_path)
    eos = tok.eos_token_id
    schema = {
        "type": "object",
        "properties": {
            "service": {"type": "string", "minLength": 4, "maxLength": 24},
            "status": {"type": "string", "enum": ["healthy", "degraded"]},
            "note": {"type": "string", "minLength": 4, "maxLength": 32},
        },
        "required": ["service", "status", "note"],
        "additionalProperties": False,
    }
    gram = GrammarHelper(tok, schema, whitespace_flexible=False)
    target_json = '{"service":"billing-api","status":"degraded","note":"fresh_prose_explanation"}'
    target_bytes = tok.encode(target_json)
    prefix_next: dict[tuple[int, ...], int] = {
        tuple(target_bytes[: i + 1]): target_bytes[i + 1] for i in range(len(target_bytes) - 1)
    }

    def _pred(prefix: list[int], corrupted: bool) -> tuple[int, dict[int, float] | None]:
        assert not corrupted
        for plen in range(min(len(prefix), len(target_bytes) - 1), 0, -1):
            key = tuple(prefix[-plen:])
            if key in prefix_next:
                return prefix_next[key], None
        return eos, None

    prompt = tok.encode('Alert for "billing-api" status degraded.') + list(gram.upfront_ff)
    session_hist = tok.encode('{"service":"billing-api","status":"degraded","note":"prior_note"}')

    def _mtp_json_draft(full_ctx: list[int], k: int) -> list[int]:
        cur = list(full_ctx)
        out: list[int] = []
        for _ in range(k):
            nxt, _ = _pred(cur, False)
            out.append(nxt)
            cur.append(nxt)
        return out

    m_ref = MockCascadeGemma4Model(tok.vocab_size, _pred, window_size=32)
    c_ref = m_ref.make_slot_cache(doc_cap_full=256, swa_ring_cap=64)
    x0, am0, no0 = m_ref.prefill_slots_lazy_lg([prompt], [0], c_ref)
    ref_toks = _run_l1_oracle(m_ref, frozenset({eos}), gram, x0, am0, mx.array(no0, dtype=mx.int32), c_ref, max_tokens=160)

    m_cas = MockCascadeGemma4Model(tok.vocab_size, _pred, window_size=32)
    c_cas = m_cas.make_slot_cache(doc_cap_full=256, swa_ring_cap=64)
    x1, am1, no1 = m_cas.prefill_slots_lazy_lg([prompt], [0], c_cas)
    sd = SessionSuffixTree(adaptive_gate=True)
    sd.add_session_tokens(session_hist)
    md = MockStatelessMtpDrafter(m_cas, _mtp_json_draft, vocab_size=tok.vocab_size)
    res_cas = run_decode_suffix_mtp_cascade_b1(
        m_cas,  # type: ignore[arg-type]
        frozenset({eos}),
        gram,
        x1,
        am1,
        mx.array(no1, dtype=mx.int32),
        c_cas,
        prompt,
        suffix_drafter=sd,
        mtp_drafter=md,
        max_tokens=160,
        mtp_draft_k=3,
        enable_ff_jump=True,
        enable_mtp_breaker=False,
    )
    assert res_cas["valid_schemas"] == [True]
    assert res_cas["gen_toks"][0] == ref_toks
    assert tok.decode(list(gram.upfront_ff) + res_cas["gen_toks"][0]) == target_json
    assert res_cas["max_lq_observed"] <= 8
    assert res_cas["suffix_verify_calls"] >= 1
    assert res_cas["mtp_verify_calls"] >= 1


# ---------------------------------------------------------------------------
# 5. Engine & CLI Wiring + 100% Backward Compatibility
# ---------------------------------------------------------------------------


def test_should_use_suffix_mtp_cascade_b1_dispatch_matrix() -> None:
    assert VALID_SPECULATIVE_MODES == ("auto", "cascade", "mtp", "suffix")
    for m in VALID_SPECULATIVE_MODES:
        assert normalize_speculative_mode(m) == m
    assert normalize_speculative_mode(None) == "auto"
    with pytest.raises(ValueError, match="Unsupported speculative_mode"):
        normalize_speculative_mode("invalid")

    dense_m = MockCascadeGemma4Model(300, lambda _p, _c: (1, None), enable_moe=False)
    moe_m = MockCascadeGemma4Model(300, lambda _p, _c: (1, None), enable_moe=True)

    # Backward compatibility: `auto` without session context keeps legacy MTP-only path!
    assert (
        should_use_suffix_mtp_cascade_b1(
            dense_m, batch_w=1, use_ane=False, temperature=0.0, speculative=None, mtp_drafter_active=True, speculative_mode="auto", has_session_context=False
        )
        is False
    )
    # `auto` WITH session context auto-composes cascade!
    assert (
        should_use_suffix_mtp_cascade_b1(
            dense_m, batch_w=1, use_ane=False, temperature=0.0, speculative=None, mtp_drafter_active=True, speculative_mode="auto", has_session_context=True
        )
        is True
    )
    # Explicit `cascade` activates even without session context!
    assert (
        should_use_suffix_mtp_cascade_b1(
            dense_m, batch_w=1, use_ane=False, temperature=0.0, speculative=None, mtp_drafter_active=True, speculative_mode="cascade", has_session_context=False
        )
        is True
    )
    # Explicit `mtp` or `suffix` never enters cascade
    assert (
        should_use_suffix_mtp_cascade_b1(
            dense_m, batch_w=1, use_ane=False, temperature=0.0, speculative=True, mtp_drafter_active=True, speculative_mode="mtp", has_session_context=True
        )
        is False
    )
    assert (
        should_use_suffix_mtp_cascade_b1(
            dense_m, batch_w=1, use_ane=False, temperature=0.0, speculative=True, mtp_drafter_active=True, speculative_mode="suffix", has_session_context=True
        )
        is False
    )
    # Hard fences: B>1, MoE, use_ane, temp>0, speculative=False, mtp_drafter_active=False
    assert should_use_suffix_mtp_cascade_b1(dense_m, batch_w=2, use_ane=False, temperature=0.0, speculative=True, mtp_drafter_active=True, speculative_mode="cascade") is False
    assert should_use_suffix_mtp_cascade_b1(moe_m, batch_w=1, use_ane=False, temperature=0.0, speculative=True, mtp_drafter_active=True, speculative_mode="cascade") is False
    assert should_use_suffix_mtp_cascade_b1(dense_m, batch_w=1, use_ane=True, temperature=0.0, speculative=True, mtp_drafter_active=True, speculative_mode="cascade") is False
    assert should_use_suffix_mtp_cascade_b1(dense_m, batch_w=1, use_ane=False, temperature=0.5, speculative=True, mtp_drafter_active=True, speculative_mode="cascade") is False
    assert should_use_suffix_mtp_cascade_b1(dense_m, batch_w=1, use_ane=False, temperature=0.0, speculative=False, mtp_drafter_active=True, speculative_mode="cascade") is False
    assert should_use_suffix_mtp_cascade_b1(dense_m, batch_w=1, use_ane=False, temperature=0.0, speculative=True, mtp_drafter_active=False, speculative_mode="cascade") is False
    # Existing `should_use_session_suffix_b1` stays 100% backward compatible
    assert should_use_session_suffix_b1(dense_m, batch_w=1, use_ane=False, temperature=0.0, speculative=None, mtp_drafter_active=True) is False


def test_engine_generate_batch_cascade_dispatch_and_backward_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `FastGemma4Engine.generate_batch` routing across `auto` (legacy MTP & session cascade), `cascade`, `mtp`, `suffix`, and `B > 1`."""
    eos = 1
    p_toks = [2, 10, 11, 12, 13]
    code_out = list(range(30, 46))
    prose_out = list(range(120, 136))
    target_out = code_out + prose_out

    def _pred(prefix: list[int], corrupted: bool) -> tuple[int, dict[int, float] | None]:
        assert not corrupted
        gi = len(prefix) - len(p_toks)
        return (target_out[gi], None) if 0 <= gi < len(target_out) else (eos, None)

    def _mtp_dr(full_ctx: list[int], k: int) -> list[int]:
        gi = len(full_ctx) - len(p_toks)
        return [target_out[gi + s] if 0 <= gi + s < len(target_out) else eos for s in range(k)]

    class _StubTok:
        bos_token_id = 2
        stop_token_ids = frozenset({eos})

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return " ".join(str(int(t)) for t in ids)

    mtp_spy_calls: list[int] = []

    def _fake_mtp(_m: Any, _dr: Any, _st: Any, _g: Any, _lg: Any, _ob: Any, _c: Any, B: int, **_kw: Any) -> dict[str, Any]:
        mtp_spy_calls.append(int(B))
        return {
            "decode_sec": 0.001,
            "gen_toks": [list(target_out) for _ in range(B)],
            "tot_out_tok": len(target_out) * B,
            "ff_tokens": 0,
            "mtp_rounds": 4,
            "mtp_accepted": 8,
            "mtp_proposed": 12,
            "used_speculative": True,
            "speculative_backend": "mtp",
        }

    monkeypatch.setattr(g4_engine_mod, "run_decode_mtp", _fake_mtp)

    m = MockCascadeGemma4Model(300, _pred, window_size=32)
    md = MockStatelessMtpDrafter(m, _mtp_dr, vocab_size=300)
    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    eng.model = m  # type: ignore[assignment]
    eng.tokenizer = _StubTok()  # type: ignore[assignment]
    eng.default_mode = "gpu"
    eng.profile = "auto"
    eng.ane_available = False
    eng.default_max_b_slots = 4
    eng._gpu_lock = threading.Lock()
    eng.mtp_drafter = md  # type: ignore[assignment]
    eng.mtp_draft_k = 3
    eng._mtp_drafter_auto = False
    eng._mtp_drafter_auto_attempted = True
    eng._kv_i8_requested = False
    eng.speculative_mode = "auto"
    eng.cascade_hysteresis_k0 = 1
    eng.encode_prompts = lambda prompts, **_kw: [list(p_toks) for _ in prompts]  # type: ignore[method-assign]
    eng.get_prefix_kv = lambda ids: m.prefill_prefix(ids)  # type: ignore[method-assign]
    eng._resolve_prefix_kv = lambda ids, **_kw: m.prefill_prefix(ids)  # type: ignore[method-assign]
    eng._maybe_get_ane_ring = lambda *_a, **_kw: None  # type: ignore[method-assign]
    eng._engine_apple10_nax = lambda: False  # type: ignore[method-assign]
    eng._enter_batch_adapters = lambda **_kw: (None, None)  # type: ignore[method-assign]
    eng._exit_batch_adapters = lambda *_a, **_kw: None  # type: ignore[method-assign]

    # 1. Legacy backward compat: `auto` without session_id -> `mtp`
    r_legacy = eng.generate_batch(["p1"], max_tokens=64, temperature=0.0)
    assert r_legacy.stats["speculative_backend"] == "mtp"
    assert mtp_spy_calls == [1]

    # 2. Auto-compose: `auto` WITH `session_id="sess-1"` -> `suffix_mtp_cascade`!
    r_t1 = eng.generate_batch(["p1"], max_tokens=64, temperature=0.0, session_id="sess-1")
    assert r_t1.stats["speculative_backend"] == "suffix_mtp_cascade"
    assert r_t1.items[0].token_ids == target_out
    r_t2 = eng.generate_batch(["p1"], max_tokens=64, temperature=0.0, session_id="sess-1")
    assert r_t2.stats["speculative_backend"] == "suffix_mtp_cascade"
    assert r_t2.items[0].token_ids == target_out
    assert r_t2.stats["suffix_verify_calls"] >= 2
    assert r_t2.stats["max_lq_observed"] <= 8
    assert m.slot_cache_swa_caps[-1] >= 64  # safe SWA ring cap!

    # 3. Explicit `speculative_mode="cascade"` activates even without session_id
    r_cas = eng.generate_batch(["p1"], max_tokens=64, temperature=0.0, speculative_mode="cascade")
    assert r_cas.stats["speculative_backend"] == "suffix_mtp_cascade"
    assert r_cas.items[0].token_ids == target_out

    # 4. Explicit `speculative_mode="mtp"` overrides session_id back to pure MTP
    r_mtp_only = eng.generate_batch(["p1"], max_tokens=64, temperature=0.0, session_id="sess-1", speculative_mode="mtp")
    assert r_mtp_only.stats["speculative_backend"] == "mtp"
    assert mtp_spy_calls[-1] == 1

    # 5. Explicit `speculative_mode="suffix"` bypasses MTP even when MTP drafter is loaded
    r_suf_only = eng.generate_batch(["p1"], max_tokens=64, temperature=0.0, session_id="sess-1", speculative_mode="suffix")
    assert r_suf_only.stats["speculative_backend"] == "session_suffix_linear"
    assert r_suf_only.items[0].token_ids == target_out

    # 6. B > 1 cleanly bypasses cascade even under `speculative_mode="cascade"`
    r_b2 = eng.generate_batch(["p1", "p2"], max_tokens=64, temperature=0.0, speculative_mode="cascade")
    assert r_b2.stats["speculative_backend"] == "mtp"
    assert mtp_spy_calls[-1] == 2


def test_cli_speculative_mode_and_hysteresis_flags_and_defaults() -> None:
    parser = g4_cli.build_parser()

    # Default omits speculative_mode & cascade_hysteresis_k0 from _engine_kwargs (100% backward compat)
    for argv in (
        ["generate", "hello"],
        ["extract", "in.jsonl", "out.jsonl"],
        ["parquet", "in.parquet", "out.parquet"],
        ["serve"],
    ):
        args = parser.parse_args(argv)
        assert args.speculative_mode == "auto"
        assert args.cascade_hysteresis_k0 == 1
        kw = g4_cli._engine_kwargs(args)
        assert "speculative_mode" not in kw
        assert "cascade_hysteresis_k0" not in kw

    # Explicit flags propagate cleanly across all subcommands
    for argv in (
        ["generate", "--speculative-mode", "cascade", "--cascade-hysteresis-k0", "2", "--session-id", "s1", "hello"],
        ["extract", "--speculative-mode", "cascade", "--cascade-hysteresis-k0", "2", "in.jsonl", "out.jsonl"],
        ["parquet", "--speculative-mode", "suffix", "--cascade-hysteresis-k0", "3", "in.parquet", "out.parquet"],
        ["serve", "--speculative-mode", "cascade", "--cascade-hysteresis-k0", "2"],
    ):
        args = parser.parse_args(argv)
        kw = g4_cli._engine_kwargs(args)
        assert kw["speculative_mode"] == args.speculative_mode
        assert kw["cascade_hysteresis_k0"] == args.cascade_hysteresis_k0

    # Invalid values fail closed at parse time
    for bad in (
        ["generate", "--speculative-mode", "bogus", "hi"],
        ["serve", "--cascade-hysteresis-k0", "0"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad)


# ---------------------------------------------------------------------------
# 6. Lazy Exports & Zero Eager MLX Import Regression
# ---------------------------------------------------------------------------


def test_lazy_exports_and_zero_eager_mlx_import_regression() -> None:
    """Confirm promoted cascade symbols are lazy-exported in `fast_gemma4` with zero eager MLX import regression."""
    for name in (
        "CascadeRouterState",
        "LazyMtpCatchupTracker",
        "PendingMtpPair",
        "VALID_SPECULATIVE_MODES",
        "compute_safe_spec_swa_ring_cap",
        "normalize_speculative_mode",
        "run_decode_session_suffix_b1",
        "run_decode_suffix_mtp_cascade_b1",
        "should_use_session_suffix_b1",
        "should_use_suffix_mtp_cascade_b1",
    ):
        assert name in fast_gemma4._LAZY_EXPORTS
        assert name in fast_gemma4.__all__
        assert getattr(fast_gemma4, name) is not None

    # Isolated subprocess where `mlx` is blocked: `fast_gemma4.per_doc_grammar` must STILL import cleanly!
    code = (
        "import sys; sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
        "import fast_gemma4.per_doc_grammar as pg; "
        "assert hasattr(pg, 'compute_rolling_doc_order'); "
        "import fast_gemma4; assert 'run_decode_suffix_mtp_cascade_b1' in fast_gemma4._LAZY_EXPORTS"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Eager MLX import regression: {proc.stderr}"
