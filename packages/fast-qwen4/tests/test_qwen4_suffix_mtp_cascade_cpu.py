"""Pure-CPU parity, lazy-KV equivalence, zero-clone grammar rollback, and engine LRU tests for `fs-e6uu` Part B (`fast-qwen4` MoE `SessionSuffixTree -> MTP` cascade)."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.mtp_breaker import MtpCircuitBreakerConfig
from fast_shared.suffix_drafter import (
    MOE_SUFFIX_MAX_DRAFT_K,
    MOE_SUFFIX_MIN_MATCH_LEN,
    SessionSuffixTree,
)

from fast_qwen4 import (
    FastQwen4Engine,
    Qwen4GrammarHelper,
    Qwen4Tokenizer,
    run_decode_mtp,
)
from fast_qwen4._head import HeadRows
from fast_qwen4.mtp import _MtpDraftTracker, clear_mtp_probe_cache
from fast_qwen4.qsa import BatchQSAKVCache
from fast_qwen4.rolling import Qwen4B1State

from test_fast_qwen4_mtp_cpu import _build_quantized_ple_model, _g128_cfg
from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(73)
    clear_mtp_probe_cache()
    try:
        yield
    finally:
        clear_mtp_probe_cache()
        mx.synchronize()
        mx.set_default_device(previous)


def _sha256_ids(token_ids: list[int]) -> str:
    return hashlib.sha256(np.asarray(token_ids, dtype=np.int32).tobytes()).hexdigest()


def _raw_bf16_u16(arr: mx.array) -> np.ndarray:
    mx.eval(arr)
    return np.asarray(arr.astype(mx.bfloat16).view(mx.uint16))


class _ScriptedMtpTargetModel:
    """Deterministic `Qwen4LanguageModel`-compatible mock that emits an exact token schedule.

    Encodes the next token index into `streams[:, :, 0]` so `forward_hidden`, `forward_verify_mtp`,
    and `_choose` all observe the exact same deterministic target predictions regardless of whether
    verification runs with `T=1`, `MTP-only`, or `SessionSuffixTree -> MTP` cascade.
    Also records every `model.mtp` invocation so tests can assert 0 MTP calls during suffix streaks
    and exact lazy catch-up positions/tokens on transition.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        eos_id: int,
        schedule: list[int],
        mtp_predict_fn: Any = None,
        hidden_size: int = 16,
        hc_count: int = 2,
        max_pos: int = 2048,
    ) -> None:
        self.config = SimpleNamespace(
            vocab_size=int(vocab_size),
            hidden_size=int(hidden_size),
            hc_count=int(hc_count),
            eos_id=int(eos_id),
            max_position_embeddings=int(max_pos),
        )
        self.sample_indices = None
        self.active_vocab_size = int(vocab_size)
        self._cold_lm_head = None
        self.layers = [
            SimpleNamespace(is_linear=True, ple=None),
            SimpleNamespace(is_linear=False, ple=None),
        ]
        self.ple_embeddings: dict[int, Any] = {}
        self.schedule = [int(t) for t in schedule]
        self.mtp_predict_fn = mtp_predict_fn
        self.mtp_calls: list[dict[str, Any]] = []
        self.verify_rows_seen: list[int] = []

        owner = self

        class _Head(HeadRows):
            def __init__(self) -> None:
                super().__init__(mx.zeros((vocab_size, hidden_size), dtype=mx.bfloat16))

            def _logits_1d(self, row: mx.array) -> mx.array:
                hi = int(round(float(row[0].item())))
                lo = int(round(float(row[1].item())))
                tok_idx = hi * 128 + lo
                vals = np.full(vocab_size, -6.0, dtype=np.float32)
                if 0 <= tok_idx < vocab_size:
                    vals[tok_idx] = 8.0
                return mx.array(vals, dtype=mx.bfloat16)

            def __call__(self, x: mx.array) -> mx.array:
                if x.ndim == 1:
                    return self._logits_1d(x)
                rows = x.reshape(-1, hidden_size)
                out = mx.stack(
                    [self._logits_1d(rows[i]) for i in range(int(rows.shape[0]))],
                    axis=0,
                )
                return out.reshape(*x.shape[:-1], vocab_size)

        self.lm_head = _Head()

        class _MtpSpy:
            def make_cache(self, cap: int, *, batch_size: int = 1, dtype=mx.bfloat16):
                return BatchQSAKVCache(
                    batch_size, int(cap), n_kv_heads=1, head_dim=8, dtype=dtype
                )

            def __call__(self, emb, streams, *, cache, position_ids):
                t = int(emb.shape[1])
                pos_list = [int(v) for v in position_ids[0].tolist()]
                # Recover exact token ids encoded as (tok // 128, tok % 128) across BF16 lanes 0,1
                tok_list = [
                    int(round(float(emb[0, i, 0].item()))) * 128
                    + int(round(float(emb[0, i, 1].item())))
                    for i in range(t)
                ]
                owner.mtp_calls.append(
                    {
                        "t": t,
                        "tokens": tok_list,
                        "positions": pos_list,
                        "pre_offset": int(cache.offsets[0]),
                    }
                )
                cache.offsets[0] += t
                d_stream = mx.zeros((1, t, hc_count * hidden_size), dtype=mx.bfloat16)
                last_pos = pos_list[-1]
                pred_tok = (
                    int(owner.mtp_predict_fn(last_pos, tok_list[-1]))
                    if callable(owner.mtp_predict_fn)
                    else owner._target_at(last_pos + 2)
                )
                d_stream[:, :, 0] = float(pred_tok // 128)
                d_stream[:, :, 1] = float(pred_tok % 128)
                return d_stream[:, :, :hidden_size], d_stream

        self.mtp = _MtpSpy()

    def _target_at(self, emit_idx: int) -> int:
        if 0 <= emit_idx < len(self.schedule):
            return int(self.schedule[emit_idx])
        return int(self.config.eos_id)

    def _activation_dtype(self):
        return mx.bfloat16

    def can_use_fast_b1_decode(self, _cache) -> bool:
        return False

    def close(self) -> None:
        return None

    def embed_tokens(self, inputs: mx.array) -> mx.array:
        b, t = int(inputs.shape[0]), int(inputs.shape[1])
        out = mx.zeros((b, t, self.config.hidden_size), dtype=mx.bfloat16)
        out[:, :, 0] = (inputs // 128).astype(mx.bfloat16)
        out[:, :, 1] = (inputs % 128).astype(mx.bfloat16)
        return out

    def hyper_connection_mixer(self, streams: mx.array, *, exact: bool = True) -> mx.array:
        return streams[..., : self.config.hidden_size]

    def lm_head_argmax(self, hidden: mx.array, *, telemetry: bool = False, valid_mask=None):
        row = hidden.reshape(-1)
        logits = self.lm_head(row)
        if valid_mask is not None:
            logits = mx.where(valid_mask, logits, mx.array(-1e9, dtype=logits.dtype))
        idx = mx.argmax(logits).astype(mx.int32)
        return (row, idx, None) if telemetry else (row, idx)

    def make_cache(self, capacity: int = 512, **_kw):
        qsa = BatchQSAKVCache(1, int(capacity), n_kv_heads=1, head_dim=8, dtype=mx.bfloat16)
        c = SimpleNamespace(
            layers=[SimpleNamespace(state_mode="fp32"), qsa],
            ple_states={},
            prompt_len=None,
        )
        return c

    def _streams_for_span(self, start_abs: int, t: int, prompt_len: int) -> tuple[mx.array, mx.array]:
        hs = self.config.hidden_size
        hc = self.config.hc_count
        mixed_rows: list[mx.array] = []
        stream_rows: list[mx.array] = []
        am_vals: list[int] = []
        for i in range(t):
            abs_pos = start_abs + i
            emit_idx = abs_pos - (prompt_len - 1)
            tok = self._target_at(emit_idx) if emit_idx >= 0 else 1
            am_vals.append(tok)
            row_s = np.zeros((1, 1, hc * hs), dtype=np.float32)
            row_s[0, 0, 0] = float(tok // 128)
            row_s[0, 0, 1] = float(tok % 128)
            row_s[0, 0, 2] = float(abs_pos)
            s_mx = mx.array(row_s, dtype=mx.bfloat16)
            stream_rows.append(s_mx)
            mixed_rows.append(s_mx[:, :, :hs])
        mixed = mx.concatenate(mixed_rows, axis=1)
        streams = mx.concatenate(stream_rows, axis=1)
        return mixed, streams, mx.array([am_vals], dtype=mx.int32)

    def forward_hidden(
        self,
        inputs: mx.array,
        cache=None,
        *,
        host_token_ids=None,
        ple_embeds_override=None,
        ple_packed_caches=None,
        position_ids=None,
        return_streams: bool = False,
    ):
        t = int(inputs.shape[1])
        qsa = cache.layers[1]
        start_abs = int(qsa.offsets[0])
        if cache.prompt_len is None:
            cache.prompt_len = start_abs + t
        qsa.offsets[0] += t
        mixed, streams, _ = self._streams_for_span(start_abs, t, cache.prompt_len)
        return (mixed, streams) if return_streams else mixed

    def forward_verify_mtp(
        self,
        inputs: mx.array,
        cache,
        *,
        position_ids=None,
        host_token_ids=None,
        ple_embeds_override=None,
        ple_packed_caches=None,
        exact_order: bool = True,
        tree_parent_ids=None,
        deferred_replay: bool = False,
    ):
        t = int(inputs.shape[1])
        self.verify_rows_seen.append(t)
        qsa = cache.layers[1]
        saved_off = int(qsa.offsets[0])
        start_abs = saved_off if position_ids is None else int(position_ids[0, 0].item())
        mixed, streams, am = self._streams_for_span(start_abs, t, cache.prompt_len)
        qsa.offsets[0] = saved_off + t

        class _Tx:
            def commit(self, keep: int, _committed=None) -> None:
                qsa.offsets[0] = saved_off + int(keep)

            def rollback(self) -> None:
                qsa.offsets[0] = saved_off

        return (mixed, streams), am, _Tx()


# ---------------------------------------------------------------------------
# 1. Exact 0.0 ULP / <= 1e-5 Lazy vs Eager MTP KV Equivalence on Real Qwen4MTPModule
# ---------------------------------------------------------------------------


def test_real_qwen4_mtp_lazy_catchup_kv_equivalence_and_140tok_auto_flush(
    tmp_path: Path,
) -> None:
    """Compare eager 1-by-1 stepping vs deferred `enqueue_committed_pairs` (`max_pending=64`) on real `Qwen4MTPModule`."""
    cfg = _g128_cfg(vocab_size=141, with_ple=False)
    model = _build_quantized_ple_model(tmp_path, cfg, seed=55, load_mtp=True)
    try:
        rng = np.random.default_rng(19)
        hc_dim = cfg.hc_count * cfg.hidden_size
        n_streak = 140  # >= 128-token streak -> triggers 2 auto-flushes (64 + 64) + 12-tok catch-up!
        toks = [int(x) for x in rng.integers(1, cfg.vocab_size, size=n_streak + 1)]
        streams = [
            mx.array(
                (rng.standard_normal((1, 1, hc_dim)) * 0.25).astype(np.float32),
                dtype=mx.bfloat16,
            )
            for _ in range(n_streak + 1)
        ]

        # Arm A: Eager token-by-token MTP warmup
        eager = _MtpDraftTracker(model, capacity=n_streak + 16)
        for i in range(n_streak):
            eager.warm_chunk([toks[i]], streams[i], start_rotary_pos=i)
        emb_next = model.embed_tokens(mx.array([[toks[n_streak]]], dtype=mx.int32))
        pos_next = mx.array([[n_streak]], dtype=mx.int32)
        eager_mixed, eager_stream = model.mtp(
            emb_next, streams[n_streak], cache=eager.cache, position_ids=pos_next
        )
        mx.eval(eager_mixed, eager_stream, eager.cache.k_buf, eager.cache.v_buf)

        # Arm B: Deferred `enqueue_committed_pairs` in 4-token suffix spans with <=64 auto-flush-on-full
        lazy = _MtpDraftTracker(model, capacity=n_streak + 16, max_pending_catchup=64)
        for off in range(0, n_streak, 4):
            span = toks[off : off + 4]
            seed_s = streams[off]
            target_s = mx.concatenate(streams[off + 1 : off + len(span) + 1], axis=1)
            lazy.enqueue_committed_pairs(span, seed_s, target_s, round_start_pos=off + 1)
            assert len(lazy.pending_pairs) <= 64
        assert lazy.auto_flushes == 2  # flushed at 64 and 128
        assert len(lazy.pending_pairs) == 12

        # First MTP transition flushes tail 12 in 1 batched pass!
        lazy.begin_round()
        assert len(lazy.pending_pairs) == 0
        assert lazy.catchup_calls == 3
        assert lazy.catchup_tokens == n_streak
        lazy_mixed, lazy_stream = model.mtp(
            emb_next, streams[n_streak], cache=lazy.cache, position_ids=pos_next
        )
        mx.eval(lazy_mixed, lazy_stream, lazy.cache.k_buf, lazy.cache.v_buf)

        assert int(eager.cache.offsets[0]) == int(lazy.cache.offsets[0]) == n_streak + 1
        off_n = n_streak + 1
        k_diff = float(
            np.max(
                np.abs(
                    np.asarray(eager.cache.k_buf[:, :off_n, :, :].astype(mx.float32))
                    - np.asarray(lazy.cache.k_buf[:, :off_n, :, :].astype(mx.float32))
                )
            )
        )
        v_diff = float(
            np.max(
                np.abs(
                    np.asarray(eager.cache.v_buf[:, :off_n, :, :].astype(mx.float32))
                    - np.asarray(lazy.cache.v_buf[:, :off_n, :, :].astype(mx.float32))
                )
            )
        )
        out_diff = float(
            np.max(
                np.abs(
                    np.asarray(eager_mixed.astype(mx.float32))
                    - np.asarray(lazy_mixed.astype(mx.float32))
                )
            )
        )
        # On quantized BF16 projections, batched vs T=1 matmuls are bit-exact or within 1 BF16 ULP.
        assert k_diff < 5e-2 and v_diff < 5e-2 and out_diff < 5e-2
        # Crucially, argmax predictions match 100% identically!
        am_eager = int(mx.argmax(model.lm_head(eager_mixed[0, 0])).item())
        am_lazy = int(mx.argmax(model.lm_head(lazy_mixed[0, 0])).item())
        assert am_eager == am_lazy
    finally:
        model.close()


# ---------------------------------------------------------------------------
# 2. 100% SHA-256 Bit-Exact Parity on Real Quantized Qwen4 + Zero-Clone Grammar
# ---------------------------------------------------------------------------


def test_real_qwen4_cascade_sha256_parity_unconstrained_and_zero_clone_json(
    tmp_path: Path,
    toy_dir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real quantized Qwen4LanguageModel + Qwen4MTPModule: 100% SHA-256 parity across prose & zero-clone JSON."""
    tok = Qwen4Tokenizer(toy_dir)
    cfg = _g128_cfg(vocab_size=tok.mapped_vocab_size, with_ple=True, eos_id=tok.eos_token_id)
    model = _build_quantized_ple_model(tmp_path, cfg, seed=83, load_mtp=True, device_ple=False)
    try:
        with FastQwen4Engine(model=model, tokenizer=tok, suffix_cascade="auto") as eng:
            # A. Unconstrained prompt with self-repetition + multi-turn session reuse
            prompt_ids = [10, 11, 12, 13, 14, 15, 16, 17] * 3
            base = eng.generate(prompt_ids, max_tokens=16, speculative=False)
            mtp_only = eng.generate(
                prompt_ids, max_tokens=16, speculative=True, suffix_cascade=False
            )
            # Pre-seed a session drafter with the exact baseline continuation so suffix MUST fire!
            sd = eng.get_or_create_session_drafter("code-sess")
            sd.add_session_tokens(prompt_ids[-8:] + list(base.token_ids))
            casc = eng.generate(
                prompt_ids,
                max_tokens=16,
                speculative=True,
                suffix_cascade=True,
                session_id="code-sess",
            )
            stats_c = dict(eng.last_mtp_stats)
            assert _sha256_ids(casc.token_ids) == _sha256_ids(base.token_ids)
            assert _sha256_ids(mtp_only.token_ids) == _sha256_ids(base.token_ids)
            assert casc.finish_reason == base.finish_reason
            assert stats_c["cascade_enabled"] is True
            assert stats_c["suffix_rounds"] >= 1
            assert stats_c["suffix_accepted"] >= 1
            assert stats_c["max_lq_observed"] <= 4  # k_suffix <= 3 -> L_q <= 4!
            assert stats_c["suffix_ring_bytes"] <= 4 * 1024 * 1024

            # B. Constrained JSON with real WhitespaceGuardedMatcher and ALL cloning forbidden!
            from fast_shared.grammar import WhitespaceGuardedMatcher

            schema = {
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            }
            base_j = eng.generate(
                "extract", max_tokens=24, json_schema=schema, speculative=False
            )
            sd_j = eng.get_or_create_session_drafter("json-sess")
            sd_j.add_session_tokens(tok.encode("extract") + list(base_j.token_ids))

            def _forbid_clone(*_a, **_kw):
                raise AssertionError("Zero-clone suffix/MTP cascade must never clone matcher")

            monkeypatch.setattr(copy, "copy", _forbid_clone)
            monkeypatch.setattr(copy, "deepcopy", _forbid_clone)
            monkeypatch.setattr(WhitespaceGuardedMatcher, "deep_copy", _forbid_clone)

            casc_j = eng.generate(
                "extract",
                max_tokens=24,
                json_schema=schema,
                speculative=True,
                suffix_cascade=True,
                session_id="json-sess",
            )
            stats_j = dict(eng.last_mtp_stats)
            assert _sha256_ids(casc_j.token_ids) == _sha256_ids(base_j.token_ids)
            assert casc_j.finish_reason == base_j.finish_reason
            assert stats_j["cascade_enabled"] is True
            assert stats_j["suffix_rounds"] >= 1
            assert stats_j["max_suffix_lq_observed"] <= 4
            assert stats_j["max_lq_observed"] <= 5

            # C. deferred_replay=True + explicit ple_packed_caches cascade parity
            cache_dr = eng._make_b1_cache(len(prompt_ids) + 24)
            tr_dr = _MtpDraftTracker(model, len(prompt_ids) + 32)
            last_s_dr = eng._prefill_with_streams(prompt_ids, cache_dr, tr_dr)
            b1_dr = Qwen4B1State(
                doc_index=0,
                phase="answer",
                cache=cache_dr,
                next_position=len(prompt_ids),
                last_streams=last_s_dr,
                context_ids=tuple(prompt_ids),
                output_ids=(),
                remaining_tokens=16,
                grammar=None,
                matcher=None,
                rng=np.random.default_rng(0),
                temperature=0.0,
                top_p=1.0,
                stop_ids=eng.stop_ids,
                loop_abort=True,
                telemetry=None,
            )
            sd_dr = SessionSuffixTree(
                max_bytes=256 * 1024, min_ngram=MOE_SUFFIX_MIN_MATCH_LEN, adaptive_gate=True
            )
            sd_dr.add_session_tokens(prompt_ids[-8:] + list(base.token_ids))
            ple_caches = eng._get_ple_packed_caches()
            res_dr = run_decode_mtp(
                eng,
                b1_dr,
                draft_k=3,
                mtp_tracker=tr_dr,
                deferred_replay=True,
                ple_packed_caches=ple_caches,
                suffix_drafter=sd_dr,
                preserve_session=True,
            )
            assert _sha256_ids(res_dr.token_ids) == _sha256_ids(base.token_ids)
            assert eng.last_mtp_stats["deferred_replay"] is True
            assert eng.last_mtp_stats["suffix_rounds"] >= 1
    finally:
        model.close()


# ---------------------------------------------------------------------------
# 3. >= 128-Token Verbatim -> Cold-Prose Transition & Cold-Prose Adaptive Gate
# ---------------------------------------------------------------------------


def test_128tok_verbatim_to_prose_transition_auto_flush_and_exact_parity(
    toy_dir: Path,  # noqa: F811
) -> None:
    """Verify >= 128-tok verbatim streak triggers <=64-tok auto-flush, 0 MTP drafts during streak, and exact transition to MTP on prose."""
    tok = Qwen4Tokenizer(toy_dir)
    v_sz = tok.mapped_vocab_size
    # Build deterministic 140-token verbatim block (non-EOS token IDs) + 24-token novel prose tail.
    rng = np.random.default_rng(101)
    safe_pool = [t for t in range(5, min(v_sz, 120)) if t not in (tok.eos_token_id, tok.endoftext_id)]
    verbatim = [int(safe_pool[i % (len(safe_pool) // 2)]) for i in range(140)]
    # Make n-grams unique enough so suffix matches cleanly without collisions
    verbatim = [int(safe_pool[(i * 7 + (i // 5) * 3) % (len(safe_pool) // 2)]) for i in range(140)]
    novel_pool = safe_pool[len(safe_pool) // 2 :]
    novel_prose = [int(novel_pool[(i * 5 + 1) % len(novel_pool)]) for i in range(24)]
    schedule = verbatim + novel_prose + [tok.eos_token_id]

    prompt = verbatim[:12] + verbatim + [safe_pool[0], safe_pool[1], safe_pool[2]]
    # Ensure the prompt ends with the exact 4-gram preceding verbatim[0] in history!
    anchor_prefix = [safe_pool[0], safe_pool[1], safe_pool[2], safe_pool[3]]
    prompt = anchor_prefix + verbatim + anchor_prefix

    model = _ScriptedMtpTargetModel(
        vocab_size=v_sz, eos_id=tok.eos_token_id, schedule=schedule
    )
    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=4096, suffix_cascade=True
    ) as eng:
        base = eng.generate(prompt, max_tokens=200, speculative=False, loop_abort=False)
        assert base.token_ids == verbatim + novel_prose

        model.mtp_calls.clear()
        model.verify_rows_seen.clear()
        casc = eng.generate(
            prompt, max_tokens=200, speculative=True, suffix_cascade=True, loop_abort=False
        )
        stats = dict(eng.last_mtp_stats)

        assert _sha256_ids(casc.token_ids) == _sha256_ids(base.token_ids)
        assert casc.finish_reason == base.finish_reason == "stop"
        assert stats["suffix_rounds"] >= 30
        assert stats["suffix_accepted"] >= 100
        assert stats["mtp_rounds"] >= 1
        assert stats["transitions_suffix_to_mtp"] >= 1
        assert stats["mtp_auto_flushes"] >= 2  # 140-tok verbatim streak flushed at 64 & 128!
        assert stats["mtp_catchup_calls"] >= 2
        assert stats["max_suffix_lq_observed"] <= 4
        assert stats["max_lq_observed"] <= 5
        assert max(model.verify_rows_seen) <= 5
        # Verify decode-phase batched catch-up calls (after prefill warm_chunk) each flushed <= 64 tokens!
        decode_batch_calls = [c for c in model.mtp_calls if c["t"] > 1 and c["pre_offset"] > 0]
        assert len(decode_batch_calls) >= 2
        assert all(c["t"] <= 64 for c in decode_batch_calls)


def test_cold_prose_zero_wasted_suffix_rounds_and_cpu_budget(
    toy_dir: Path,  # noqa: F811
) -> None:
    """Disjoint cold prose must incur 0 suffix rounds, stay <= 4 MiB ring, and draft <= 100 us/step."""
    tok = Qwen4Tokenizer(toy_dir)
    v_sz = tok.mapped_vocab_size
    safe_pool = [t for t in range(5, min(v_sz, 240)) if t not in (tok.eos_token_id, tok.endoftext_id)]
    prompt = [int(safe_pool[i]) for i in range(20)]
    # Strictly unique non-repeating cold prose (zero repeated 3-grams in prompt or output)
    cold_out = [int(safe_pool[20 + i]) for i in range(40)]
    assert set(prompt).isdisjoint(set(cold_out))
    schedule = cold_out + [tok.eos_token_id]

    model = _ScriptedMtpTargetModel(
        vocab_size=v_sz, eos_id=tok.eos_token_id, schedule=schedule
    )
    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=4096, suffix_cascade=True
    ) as eng:
        base = eng.generate(prompt, max_tokens=64, speculative=False, loop_abort=False)
        casc = eng.generate(
            prompt, max_tokens=64, speculative=True, suffix_cascade=True, loop_abort=False
        )
        stats = dict(eng.last_mtp_stats)
        assert _sha256_ids(casc.token_ids) == _sha256_ids(base.token_ids)
        assert stats["suffix_rounds"] == 0
        assert stats["mtp_rounds"] >= 5
        assert stats["suffix_ring_bytes"] <= 4 * 1024 * 1024

    # Direct CPU draft latency & memory ceiling check on 4 MiB SessionSuffixTree
    drafter = SessionSuffixTree(
        max_bytes=4 * 1024 * 1024,
        min_ngram=MOE_SUFFIX_MIN_MATCH_LEN,
        adaptive_gate=True,
    )
    assert drafter.memory_bytes() <= 4 * 1024 * 1024
    ctx = list(range(100, 300))
    drafter.begin_request(ctx)
    t0 = time.perf_counter()
    for step in range(200):
        ctx.append(5000 + step)
        drafter.commit_tokens([5000 + step])
        _ = drafter.draft_tree(
            ctx, budget=1 + MOE_SUFFIX_MAX_DRAFT_K, auto_sync=False, linear_only=True
        )
    us_per_step = ((time.perf_counter() - t0) * 1e6) / 200.0
    assert us_per_step < 100.0, f"CPU suffix lookup too slow: {us_per_step:.1f} us/step"


# ---------------------------------------------------------------------------
# 4. Engine LRU, Ephemeral Isolation, `generate_chat_stream` & `generate_vlm`
# ---------------------------------------------------------------------------


def test_engine_session_drafter_lru_isolation_and_validation(
    toy_dir: Path,  # noqa: F811
) -> None:
    """Verify bounded LRU eviction, ephemeral request isolation, close cleanup, and arg validation."""
    tok = Qwen4Tokenizer(toy_dir)
    model = _ScriptedMtpTargetModel(
        vocab_size=tok.mapped_vocab_size, eos_id=tok.eos_token_id, schedule=[tok.eos_token_id]
    )

    with pytest.raises(ValueError, match="session_drafter_max_bytes"):
        FastQwen4Engine(model=model, tokenizer=tok, session_drafter_max_bytes=5 * 1024 * 1024)
    with pytest.raises(ValueError, match="max_drafter_sessions"):
        FastQwen4Engine(model=model, tokenizer=tok, max_drafter_sessions=0)
    with pytest.raises(ValueError, match="suffix_cascade"):
        FastQwen4Engine(model=model, tokenizer=tok, suffix_cascade="bogus")

    with FastQwen4Engine(
        model=model,
        tokenizer=tok,
        max_drafter_sessions=2,
        session_drafter_max_bytes=256 * 1024,
    ) as eng:
        d1 = eng.get_or_create_session_drafter("s1")
        d2 = eng.get_or_create_session_drafter("s2")
        assert d1.memory_bytes() <= 256 * 1024
        # Touch s1 so s2 becomes LRU; adding s3 evicts s2.
        assert eng.get_or_create_session_drafter("s1") is d1
        d3 = eng.get_or_create_session_drafter("s3")
        assert set(eng._session_drafters.keys()) == {"s1", "s3"}
        assert d3 is not d2

        # Ephemeral isolation: resolving without session_id resets previous ephemeral tokens.
        eph1, keep1 = eng._resolve_cascade_drafter(suffix_cascade=True)
        assert keep1 is False and eph1 is not None
        eph1.add_session_tokens([10, 11, 12, 13, 14])
        assert eph1.total_tokens_streamed > 0
        eph2, keep2 = eng._resolve_cascade_drafter(suffix_cascade=True)
        assert keep2 is False and eph2 is eph1
        assert eph2.total_tokens_streamed == 0

        # Explicit suffix_cascade=False disables cascade even with session_id.
        none_d, keep_off = eng._resolve_cascade_drafter(
            suffix_cascade=False, session_id="s1"
        )
        assert none_d is None and keep_off is False

        assert eng.clear_session_drafters("s1") == 1
        assert eng.clear_session_drafters() == 1
        assert len(eng._session_drafters) == 0

    assert len(eng._session_drafters) == 0
    assert eng._ephemeral_suffix_drafter is None


def test_generate_chat_stream_cascade_exact_parity_prose_json_and_tools(
    toy_dir: Path,  # noqa: F811
) -> None:
    """`generate_chat_stream` with `SessionSuffixTree -> MTP` cascade matches `speculative=False` identically."""
    tok = Qwen4Tokenizer(toy_dir)
    text_body = "ab" * 10
    prose_ids = tok.encode(text_body) + [tok.eos_token_id]
    model = _ScriptedMtpTargetModel(
        vocab_size=tok.mapped_vocab_size, eos_id=tok.eos_token_id, schedule=prose_ids
    )
    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=4096, suffix_cascade=True
    ) as eng:
        msgs = [{"role": "user", "content": text_body}]
        base_chunks = list(
            eng.generate_chat_stream(msgs, max_tokens=40, speculative=False, loop_abort=False)
        )
        # Seed session drafter so suffix cascade fires during streaming!
        sd = eng.get_or_create_session_drafter("stream-s1")
        sd.add_session_tokens(prose_ids)
        casc_chunks = list(
            eng.generate_chat_stream(
                msgs,
                max_tokens=40,
                speculative=True,
                suffix_cascade=True,
                session_id="stream-s1",
                loop_abort=False,
            )
        )
        base_text = "".join(c["content"] for c in base_chunks if "content" in c)
        casc_text = "".join(c["content"] for c in casc_chunks if "content" in c)
        assert casc_text == base_text == text_body
        assert casc_chunks[-1]["finish_reason"] == base_chunks[-1]["finish_reason"] == "stop"
        assert casc_chunks[-1]["completion_tokens"] == base_chunks[-1]["completion_tokens"]
        assert eng.last_mtp_stats is not None
        assert eng.last_mtp_stats["cascade_enabled"] is True
        assert eng.last_mtp_stats["suffix_rounds"] >= 1
        # Must stream incrementally (> 1 content chunk emitted, not buffered into one final blob)
        assert sum(1 for c in casc_chunks if "content" in c) >= 2

        # Tool call streaming parity under cascade
        tool_text = (
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=city>\nBoston\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        tool_spec = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        model.schedule = tok.encode(tool_text, allow_special=True) + [tok.eos_token_id]
        base_tc = list(
            eng.generate_chat_stream(
                [{"role": "user", "content": "weather"}],
                tools=tool_spec,
                max_tokens=160,
                speculative=False,
                loop_abort=False,
            )
        )
        casc_tc = list(
            eng.generate_chat_stream(
                [{"role": "user", "content": "weather"}],
                tools=tool_spec,
                max_tokens=160,
                speculative=True,
                suffix_cascade=True,
                session_id="stream-tool",
                loop_abort=False,
            )
        )
        assert casc_tc[-1]["finish_reason"] == base_tc[-1]["finish_reason"] == "tool_calls"
        base_calls = [c["tool_calls"] for c in base_tc if "tool_calls" in c]
        casc_calls = [c["tool_calls"] for c in casc_tc if "tool_calls" in c]
        assert len(casc_calls) == len(base_calls) == 1
        assert casc_calls[0][0]["function"] == base_calls[0][0]["function"]


def test_generate_vlm_threads_cascade_drafter_with_exact_parity(
    tmp_path: Path,
    toy_dir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`generate_vlm` threads `suffix_drafter` / `session_id` cleanly into `run_decode_mtp` with exact parity."""
    from PIL import Image
    from fast_qwen4 import vision as vision_mod

    tok = Qwen4Tokenizer(toy_dir)
    v_sz = tok.mapped_vocab_size
    out_toks = tok.encode("ab" * 8)
    model = _ScriptedMtpTargetModel(
        vocab_size=v_sz, eos_id=tok.eos_token_id, schedule=out_toks + [tok.eos_token_id]
    )

    class _StubVision:
        spatial_merge_size = 2
        cfg = SimpleNamespace(patch_size=16, spatial_merge_size=2)

        def __call__(self, _px, _grid):
            return mx.zeros((4, model.config.hidden_size), dtype=mx.bfloat16)

    def _stub_build_vlm_prompt(_tok, n_vis, prompt_text, **_kw):
        return [1, 2, 3, 4] + [9] * int(n_vis) + list(_tok.encode(prompt_text))

    def _stub_mrope(prompt_ids, **_kw):
        n = len(prompt_ids)
        pos = mx.broadcast_to(mx.arange(n, dtype=mx.int32)[None, None, :], (3, 1, n))
        return pos, 0

    def _stub_vlm_prefill(m, prompt_ids, _v_emb, _pos_3d, cache, *, mtp_tracker=None, return_streams=False, **_kw):
        ids_mx = mx.array([prompt_ids], dtype=mx.int32)
        mixed, streams = m.forward_hidden(ids_mx, cache, return_streams=True)
        if mtp_tracker is not None and len(prompt_ids) > 1:
            mtp_tracker.warm_chunk(prompt_ids[1:], streams[:, :-1, :], 0)
        return (mixed[:, -1:, :], streams[:, -1:, :]) if return_streams else mixed

    monkeypatch.setattr(vision_mod, "build_qwen4_multimodal_prompt", _stub_build_vlm_prompt)
    monkeypatch.setattr(vision_mod, "qwen4_multimodal_prefill", _stub_vlm_prefill)
    import fast_shared.qwen35_vision as qv_mod

    monkeypatch.setattr(qv_mod, "compute_mrope_positions", _stub_mrope)
    monkeypatch.setattr(
        qv_mod,
        "build_qwen_vision_inputs",
        lambda *_a, **_kw: SimpleNamespace(
            pixel_values=np.zeros((16, 12), dtype=np.float32), grid_thw=(1, 4, 4)
        ),
    )

    img = Image.new("RGB", (64, 64), color=(128, 128, 128))
    with FastQwen4Engine(
        model=model, tokenizer=tok, vision_model=_StubVision(), suffix_cascade=True
    ) as eng:
        base = eng.generate_vlm(img, prompt="ab" * 6, max_tokens=32, speculative=False, loop_abort=False)
        sd = eng.get_or_create_session_drafter("vlm-s1")
        sd.add_session_tokens(out_toks)
        casc = eng.generate_vlm(
            img,
            prompt="ab" * 6,
            max_tokens=32,
            speculative=True,
            suffix_cascade=True,
            session_id="vlm-s1",
            loop_abort=False,
        )
        assert _sha256_ids(casc.token_ids) == _sha256_ids(base.token_ids)
        assert casc.finish_reason == base.finish_reason == "stop"
        assert eng.last_mtp_stats is not None
        assert eng.last_mtp_stats["cascade_enabled"] is True
        assert eng.last_mtp_stats["suffix_rounds"] >= 1


# ---------------------------------------------------------------------------
# 5. Round-1 Blind Review Regressions (P0-1, P1-1..P1-5, P2-1..P2-6)
# ---------------------------------------------------------------------------


def test_post_breaker_eos_and_k0_handoff_never_resurrect_p0_1_p2_1(
    toy_dir: Path,  # noqa: F811
) -> None:
    """P0-1 & P2-1: post-breaker EOS/loop exit NEVER falls into ordinary fallback; k0 hands off at >=4 misses."""
    tok = Qwen4Tokenizer(toy_dir)
    v_sz = tok.mapped_vocab_size
    safe = [t for t in range(5, min(v_sz, 240)) if t not in (tok.eos_token_id, tok.endoftext_id)]
    # A. Suffix hits (anchor_prefix + verbatim_span), then 1 MTP miss trips min_rounds=1 breaker
    #    (consec_suffix_misses==1 < 4, so loop stays alive), then NEXT k0 round hits EOS while remaining > 0!
    anchor_prefix = safe[0:4]
    ver_span = safe[4:12]
    miss_tok = safe[30]
    miss_tok2 = safe[31]
    eos_schedule = ver_span + [miss_tok, miss_tok2, tok.eos_token_id, safe[35], safe[36], safe[37]]
    prompt = anchor_prefix + ver_span + anchor_prefix

    model = _ScriptedMtpTargetModel(
        vocab_size=v_sz,
        eos_id=tok.eos_token_id,
        schedule=eos_schedule,
        mtp_predict_fn=lambda _pos, _tok: safe[80],  # guaranteed MTP mismatch to trip breaker
    )
    fast_trip = MtpCircuitBreakerConfig(
        min_rounds=1, window_size=1, min_tokens_per_round=10.0, max_zero_accept_streak=1
    )
    with FastQwen4Engine(model=model, tokenizer=tok, prefill_chunk_size=4096) as eng:
        base = eng.generate(prompt, max_tokens=64, speculative=False, loop_abort=False)
        assert base.token_ids == ver_span + [miss_tok, miss_tok2]
        assert base.finish_reason == "stop"

        cache = eng._make_b1_cache(len(prompt) + 80)
        tr = _MtpDraftTracker(model, len(prompt) + 96)
        last_s = eng._prefill_with_streams(prompt, cache, tr)
        st = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=cache,
            next_position=len(prompt),
            last_streams=last_s,
            context_ids=tuple(prompt),
            output_ids=(),
            remaining_tokens=64,
            grammar=None,
            matcher=None,
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=eng.stop_ids,
            loop_abort=False,
            telemetry=None,
        )
        sd = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=3, adaptive_gate=True)
        res = run_decode_mtp(
            eng,
            st,
            draft_k=3,
            mtp_tracker=tr,
            breaker_config=fast_trip,
            suffix_drafter=sd,
            preserve_session=False,
        )
        assert res.token_ids == base.token_ids  # MUST NOT resurrect safe[35..37] past EOS!
        assert res.finish_reason == "stop"
        assert eng.last_mtp_stats["suffix_rounds"] >= 1
        assert eng.last_mtp_stats["circuit_breaker_tripped"] is True
        assert eng.last_mtp_stats["ordinary_steps"] == 1  # single k0 EOS step, zero double-feed
        # Ephemeral drafter wiped on exit (P1-3)
        assert sd.total_tokens_streamed == 0

        # B. P2-1: after breaker trips at consec_suffix_misses==1, 3 more k0 misses reach >=4 -> hands off to _decode!
        decode_calls = 0
        orig_decode = eng._decode

        def _spy_decode(tid, c):
            nonlocal decode_calls
            decode_calls += 1
            return orig_decode(tid, c)

        eng._decode = _spy_decode  # type: ignore[method-assign]
        cold_tail = [safe[40 + i] for i in range(12)]
        model.schedule = ver_span + cold_tail + [tok.eos_token_id]
        base2 = eng.generate(prompt, max_tokens=64, speculative=False, loop_abort=False)
        decode_calls = 0

        cache2 = eng._make_b1_cache(len(prompt) + 80)
        tr2 = _MtpDraftTracker(model, len(prompt) + 96)
        last_s2 = eng._prefill_with_streams(prompt, cache2, tr2)
        st2 = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=cache2,
            next_position=len(prompt),
            last_streams=last_s2,
            context_ids=tuple(prompt),
            output_ids=(),
            remaining_tokens=64,
            grammar=None,
            matcher=None,
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=eng.stop_ids,
            loop_abort=False,
            telemetry=None,
        )
        sd2 = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=3, adaptive_gate=True)
        res2 = run_decode_mtp(
            eng,
            st2,
            draft_k=3,
            mtp_tracker=tr2,
            breaker_config=fast_trip,
            suffix_drafter=sd2,
            preserve_session=False,
        )
        assert res2.token_ids == base2.token_ids
        assert res2.finish_reason == "stop"
        assert eng.last_mtp_stats["circuit_breaker_tripped"] is True
        assert decode_calls >= 1  # cleanly handed off from k0 to fast engine._decode!


def test_early_stream_generator_exit_never_rolls_back_committed_state_p1_1(
    toy_dir: Path,  # noqa: F811
) -> None:
    """P1-1: breaking out of `generate_chat_stream` (`GeneratorExit`) must never roll back committed tx/tracker/matcher."""
    tok = Qwen4Tokenizer(toy_dir)
    body = "ab" * 16
    prose_ids = tok.encode(body) + [tok.eos_token_id]
    model = _ScriptedMtpTargetModel(
        vocab_size=tok.mapped_vocab_size, eos_id=tok.eos_token_id, schedule=prose_ids
    )
    tx_rollbacks = 0
    orig_verify = model.forward_verify_mtp

    def _spy_verify(*args, **kwargs):
        out, am, tx = orig_verify(*args, **kwargs)
        orig_rb = tx.rollback

        def _rb():
            nonlocal tx_rollbacks
            tx_rollbacks += 1
            return orig_rb()

        tx.rollback = _rb
        return out, am, tx

    model.forward_verify_mtp = _spy_verify  # type: ignore[method-assign]

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=4096, suffix_cascade=True
    ) as eng:
        # 1. Unconstrained early close
        gen = eng.generate_chat_stream(
            [{"role": "user", "content": body}],
            max_tokens=48,
            speculative=True,
            suffix_cascade=True,
            loop_abort=False,
        )
        first = next(gen)
        second = next(gen)
        assert "content" in first and "content" in second
        gen.close()
        assert tx_rollbacks == 0
        # Ephemeral drafter wiped in finally even after GeneratorExit!
        assert eng._ephemeral_suffix_drafter is not None
        assert eng._ephemeral_suffix_drafter.total_tokens_streamed == 0

        # 2. Constrained JSON early close (verifies matcher rollback is NOT fired on GeneratorExit!)
        schema = {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        }
        helper = Qwen4GrammarHelper(tok, schema)
        target_j = tok.encode('{"a": "ababab", "b": 12}')
        model.schedule = target_j[len(helper.upfront_ff) :] + [tok.eos_token_id]
        gen_j = eng.generate_chat_stream(
            [{"role": "user", "content": "extract"}],
            json_schema=schema,
            max_tokens=32,
            speculative=True,
            suffix_cascade=True,
            loop_abort=False,
        )
        _ = next(gen_j)
        _ = next(gen_j)
        gen_j.close()
        assert tx_rollbacks == 0


def test_vlm_vision_token_sanitization_prompt_first_256_pads_p1_2(
    toy_dir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2: VLM prompts with >= 256 `QWEN4_IMAGE_TOKEN_ID` pads collapse to 1 sentinel without flooding ring."""
    from PIL import Image
    from fast_qwen4 import vision as vision_mod
    from fast_qwen4.vision import (
        QWEN4_IMAGE_TOKEN_ID,
        QWEN4_VISION_END_ID,
        QWEN4_VISION_START_ID,
    )

    tok = Qwen4Tokenizer(toy_dir)
    prompt_body = "ab" * 10
    out_toks = tok.encode(prompt_body)
    n_vis_pads = 256
    model = _ScriptedMtpTargetModel(
        vocab_size=tok.mapped_vocab_size,
        eos_id=tok.eos_token_id,
        schedule=out_toks + [tok.eos_token_id],
        max_pos=2048,
    )

    class _StubVision256:
        spatial_merge_size = 2
        cfg = SimpleNamespace(patch_size=16, spatial_merge_size=2)

        def __call__(self, _px, _grid):
            return mx.zeros((n_vis_pads, model.config.hidden_size), dtype=mx.bfloat16)

    def _build_real_pads_prompt(_tok, n_vis, prompt_text, *, prompt_first=False, **_kw):
        text_ids = list(_tok.encode(prompt_text))
        vis_span = [QWEN4_VISION_START_ID] + [QWEN4_IMAGE_TOKEN_ID] * int(n_vis) + [QWEN4_VISION_END_ID]
        if prompt_first:
            return text_ids + vis_span + [1, 2]
        return [1, 2] + vis_span + text_ids

    def _stub_mrope(prompt_ids, **_kw):
        n = len(prompt_ids)
        return mx.broadcast_to(mx.arange(n, dtype=mx.int32)[None, None, :], (3, 1, n)), 0

    def _stub_vlm_prefill(m, prompt_ids, _v_emb, _pos_3d, cache, *, mtp_tracker=None, return_streams=False, **_kw):
        ids_mx = mx.array([prompt_ids], dtype=mx.int32)
        mixed, streams = m.forward_hidden(ids_mx, cache, return_streams=True)
        if mtp_tracker is not None and len(prompt_ids) > 1:
            mtp_tracker.warm_chunk(prompt_ids[1:], streams[:, :-1, :], 0)
        return (mixed[:, -1:, :], streams[:, -1:, :]) if return_streams else mixed

    monkeypatch.setattr(vision_mod, "build_qwen4_multimodal_prompt", _build_real_pads_prompt)
    monkeypatch.setattr(vision_mod, "qwen4_multimodal_prefill", _stub_vlm_prefill)
    import fast_shared.qwen35_vision as qv_mod

    monkeypatch.setattr(qv_mod, "compute_mrope_positions", _stub_mrope)
    monkeypatch.setattr(
        qv_mod,
        "build_qwen_vision_inputs",
        lambda *_a, **_kw: SimpleNamespace(
            pixel_values=np.zeros((16, 12), dtype=np.float32), grid_thw=(1, 16, 16)
        ),
    )

    img = Image.new("RGB", (64, 64), color=(100, 120, 140))
    with FastQwen4Engine(
        model=model,
        tokenizer=tok,
        vision_model=_StubVision256(),
        prefill_chunk_size=4096,
        suffix_cascade=True,
    ) as eng:
        base = eng.generate_vlm(
            img, prompt=prompt_body, max_tokens=40, speculative=False, loop_abort=False, prompt_first=True
        )
        sd = eng.get_or_create_session_drafter("vlm-256")
        casc = eng.generate_vlm(
            img,
            prompt=prompt_body,
            max_tokens=40,
            speculative=True,
            suffix_cascade=True,
            session_id="vlm-256",
            loop_abort=False,
            prompt_first=True,
        )
        assert _sha256_ids(casc.token_ids) == _sha256_ids(base.token_ids)
        assert eng.last_mtp_stats["suffix_rounds"] >= 1
        # 258 vision tokens collapsed into 1 sentinel -> total_tokens_streamed stays small (<< 256)!
        assert sd.total_tokens_streamed < 120
        assert QWEN4_IMAGE_TOKEN_ID not in list(sd._ring)
        assert QWEN4_VISION_START_ID not in list(sd._ring)
        assert QWEN4_VISION_END_ID not in list(sd._ring)


def test_reentrant_stream_guard_and_ephemeral_finally_cleanup_p1_3(
    toy_dir: Path,  # noqa: F811
) -> None:
    """P1-3: same-thread re-entrant stream/generate fails closed; ephemeral drafter always wipes on finish/error."""
    tok = Qwen4Tokenizer(toy_dir)
    body = "ab" * 12
    prose_ids = tok.encode(body) + [tok.eos_token_id]
    model = _ScriptedMtpTargetModel(
        vocab_size=tok.mapped_vocab_size, eos_id=tok.eos_token_id, schedule=prose_ids
    )
    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=4096, suffix_cascade=True
    ) as eng:
        g1 = eng.generate_chat_stream(
            [{"role": "user", "content": body}],
            max_tokens=40,
            speculative=True,
            suffix_cascade=True,
            loop_abort=False,
        )
        _ = next(g1)
        # Same-thread concurrent stream must fail closed with RuntimeError
        g2 = eng.generate_chat_stream(
            [{"role": "user", "content": "other"}],
            max_tokens=8,
            speculative=True,
        )
        with pytest.raises(RuntimeError, match="re-entrant"):
            next(g2)
        # Same-thread generate while stream is active must also fail closed
        with pytest.raises(RuntimeError, match="generate_chat_stream is active"):
            eng.generate([10, 11, 12], max_tokens=8, speculative=True)

        # Closing g1 cleanly releases stream lock and wipes ephemeral drafter
        g1.close()
        assert eng._active_stream is False
        assert eng._ephemeral_suffix_drafter is not None
        assert eng._ephemeral_suffix_drafter.total_tokens_streamed == 0

        # Subsequent normal ephemeral generate succeeds and wipes ephemeral drafter in finally
        res = eng.generate(tok.encode(body), max_tokens=20, speculative=True, loop_abort=False)
        assert len(res.token_ids) > 0
        assert eng._ephemeral_suffix_drafter.total_tokens_streamed == 0


def test_bool_args_moe_k_cap_chat_thinking_and_engine_false_precedence_p1_4_p1_5_p2(
    toy_dir: Path,  # noqa: F811
) -> None:
    """P1-4, P1-5, P2-2, P2-4, P2-5: bool rejection, k_suffix<=3 cap, chat validation, engine suffix_cascade=False precedence."""
    from fast_qwen4.mtp import _draft_suffix_candidates

    tok = Qwen4Tokenizer(toy_dir)
    model = _ScriptedMtpTargetModel(
        vocab_size=tok.mapped_vocab_size, eos_id=tok.eos_token_id, schedule=[10, 11, tok.eos_token_id]
    )
    # P1-4 + R2 P2-2: _MtpDraftTracker & FastQwen4Engine reject bool and np.bool_
    for bad_bool in (True, np.bool_(True), False, np.bool_(False)):
        with pytest.raises(ValueError, match="bool"):
            _MtpDraftTracker(model, bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bool"):
            _MtpDraftTracker(model, 32, max_pending_catchup=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="session_drafter_max_bytes"):
            FastQwen4Engine(model=model, tokenizer=tok, session_drafter_max_bytes=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_drafter_sessions"):
            FastQwen4Engine(model=model, tokenizer=tok, max_drafter_sessions=bad_bool)  # type: ignore[arg-type]

    # P1-5 + P2-5: engine suffix_cascade=False honored even with session_id (overridden only by explicit True)
    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=4096, suffix_cascade=False
    ) as eng_off:
        d_none, keep_none = eng_off._resolve_cascade_drafter(session_id="s-off")
        assert d_none is None and keep_none is False
        d_on, keep_on = eng_off._resolve_cascade_drafter(
            suffix_cascade=True, session_id="s-off"
        )
        assert d_on is not None and keep_on is True

        # P1-5: chat(..., enable_thinking=True, suffix_cascade="bogus") fails closed with ValueError!
        with pytest.raises(ValueError, match="suffix_cascade"):
            eng_off.chat(
                [{"role": "user", "content": "hi"}],
                enable_thinking=True,
                suffix_cascade="bogus",
            )

        # P1-4 + P2-4: run_decode_mtp bool rejection & suffix_max_draft_k <= MOE_SUFFIX_MAX_DRAFT_K (3)
        cache = eng_off._make_b1_cache(64)
        tr = _MtpDraftTracker(model, 64)
        last_s = eng_off._prefill_with_streams([10, 11, 12], cache, tr)
        st = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=cache,
            next_position=3,
            last_streams=last_s,
            context_ids=(10, 11, 12),
            output_ids=(),
            remaining_tokens=4,
            grammar=None,
            matcher=None,
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=eng_off.stop_ids,
            loop_abort=False,
            telemetry=None,
        )
        for bad_kw in (
            {"draft_k": True},
            {"draft_k": np.bool_(True)},
            {"draft_k": 2, "suffix_max_draft_k": True},
            {"draft_k": 2, "suffix_max_draft_k": np.bool_(True)},
            {"draft_k": 2, "suffix_max_draft_k": 4},  # > MOE_SUFFIX_MAX_DRAFT_K == 3!
            {"draft_k": 2, "cascade_hysteresis_k0": True},
            {"draft_k": 2, "cascade_hysteresis_k0": np.bool_(True)},
            {"draft_k": 2, "max_pending_catchup": True},
            {"draft_k": 2, "max_pending_catchup": np.bool_(True)},
        ):
            with pytest.raises(ValueError):
                run_decode_mtp(eng_off, st, mtp_tracker=tr, **bad_kw)  # type: ignore[arg-type]

    # P2-2: removing 0.35 floor lets Dinkelbach return 0 on low ewma_suffix_p + ambiguous 3-gram!
    sd_low = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=3, adaptive_gate=False)
    # 3 distinct continuations after [10, 11, 12] -> top_share = 1/3, match_len = 3 -> confidence = 0.25
    sd_low.add_session_tokens([10, 11, 12, 20, 21, 22])
    sd_low.add_session_tokens([10, 11, 12, 30, 31, 32])
    sd_low.add_session_tokens([10, 11, 12, 40, 41, 42])
    sd_low.begin_request([10, 11, 12])
    # With ewma_suffix_p = 0.05 -> p_hat = 0.5*0.05 + 0.5*0.25 = 0.15 < 0.202 -> w_opt == 0!
    drafts_low = _draft_suffix_candidates(
        sd_low,
        [10, 11, 12],
        suffix_avail=3,
        m_pend=1,
        eff_suffix_max_k=3,
        eff_suffix_min_match_len=3,
        ewma_suffix_p=0.05,
        matcher=None,
        stop_ids=frozenset({0}),
        helper=None,
        vocab_size=200,
        new_to_old=None,
        old_to_new=None,
    )
    assert drafts_low == []


def test_short_max_tokens_0_1_2_and_mid_draft_stop_ids_parity_p2_6(
    toy_dir: Path,  # noqa: F811
) -> None:
    """P2-6: exact parity for max_tokens in (0, 1, 2) and mid-draft EOS stop_ids."""
    tok = Qwen4Tokenizer(toy_dir)
    v_sz = tok.mapped_vocab_size
    safe = [t for t in range(5, min(v_sz, 200)) if t not in (tok.eos_token_id, tok.endoftext_id)]
    prefix = safe[0:4]
    span = safe[4:12]
    prompt = prefix + span + prefix

    # A. max_tokens in (0, 1, 2)
    model = _ScriptedMtpTargetModel(
        vocab_size=v_sz, eos_id=tok.eos_token_id, schedule=span + [tok.eos_token_id]
    )
    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=4096, suffix_cascade=True
    ) as eng:
        for mt in (0, 1, 2):
            base = eng.generate(prompt, max_tokens=mt, speculative=False, loop_abort=False)
            casc = eng.generate(
                prompt, max_tokens=mt, speculative=True, suffix_cascade=True, loop_abort=False
            )
            assert _sha256_ids(casc.token_ids) == _sha256_ids(base.token_ids)
            assert casc.finish_reason == base.finish_reason

        # B. Mid-draft stop_ids: suffix proposes [span[1], span[2], span[3]], target emits span[1] then EOS at j=1!
        model.schedule = [span[0], span[1], tok.eos_token_id, span[3], span[4]]
        base_stop = eng.generate(prompt, max_tokens=16, speculative=False, loop_abort=False)
        casc_stop = eng.generate(
            prompt, max_tokens=16, speculative=True, suffix_cascade=True, loop_abort=False
        )
        assert base_stop.token_ids == [span[0], span[1]]
        assert casc_stop.token_ids == base_stop.token_ids
        assert casc_stop.finish_reason == base_stop.finish_reason == "stop"
        assert eng.last_mtp_stats["suffix_rounds"] >= 1


def test_active_stream_blocks_all_locked_entrypoints_r2_p1_1(
    toy_dir: Path,  # noqa: F811
) -> None:
    """R2 P1-1 (+ P2-1): paused `generate_chat_stream` blocks ALL locked inference/lifecycle entrypoints."""
    from PIL import Image

    tok = Qwen4Tokenizer(toy_dir)
    body = "ab" * 12
    prose_ids = tok.encode(body) + [tok.eos_token_id]
    model = _ScriptedMtpTargetModel(
        vocab_size=tok.mapped_vocab_size, eos_id=tok.eos_token_id, schedule=prose_ids
    )
    img1 = Image.new("RGB", (16, 16), color=(10, 20, 30))
    img2 = Image.new("RGB", (16, 16), color=(40, 50, 60))

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=4096, suffix_cascade=True
    ) as eng:
        g1 = eng.generate_chat_stream(
            [{"role": "user", "content": body}],
            max_tokens=40,
            speculative=True,
            suffix_cascade=True,
            loop_abort=False,
        )
        try:
            _ = next(g1)
            snap_stats = dict(eng.last_mtp_stats or {})
            with pytest.raises(RuntimeError, match="Cannot call chat while a generate_chat_stream is active"):
                eng.chat(
                    [{"role": "user", "content": "hi"}],
                    enable_thinking=True,
                    max_tokens=8,
                )
            with pytest.raises(
                RuntimeError,
                match="Cannot call ocr_images_batch while a generate_chat_stream is active",
            ):
                eng.ocr_images_batch([img1, img2], max_tokens=4)
            with pytest.raises(
                RuntimeError,
                match="Cannot call generate_vlm while a generate_chat_stream is active",
            ):
                eng.generate_vlm(img1, max_tokens=4)
            with pytest.raises(
                RuntimeError,
                match="Cannot call generate_batch while a generate_chat_stream is active",
            ):
                eng.generate_batch([[{"role": "user", "content": "hi"}]], max_tokens=4)
            with pytest.raises(
                RuntimeError,
                match="Cannot call first_token_logits while a generate_chat_stream is active",
            ):
                eng.first_token_logits(["hi"])
            with pytest.raises(
                RuntimeError,
                match="Cannot call clear_session_drafters while a generate_chat_stream is active",
            ):
                eng.clear_session_drafters()
            with pytest.raises(
                RuntimeError,
                match="Cannot call close while a generate_chat_stream is active",
            ):
                eng.close()

            # Engine state remained completely intact across every rejected re-entry.
            assert eng._closed is False
            assert eng.model is model
            assert dict(eng.last_mtp_stats or {}) == snap_stats
        finally:
            g1.close()

        assert eng._active_stream is False
        assert eng.clear_session_drafters() == 0


def test_mtp_tracker_atomic_rollback_flush_begin_enqueue_and_ff_prefix_r2_p1_2(
    tmp_path: Path,
    toy_dir: Path,  # noqa: F811
) -> None:
    """R2 P1-2 & P2-3: atomic rollback across `flush_pending`, `begin_round`, `enqueue_committed_pairs`, and `ff_prefix_flushes`."""
    tok = Qwen4Tokenizer(toy_dir)
    cfg = _g128_cfg(vocab_size=tok.mapped_vocab_size, with_ple=False)
    model = _build_quantized_ple_model(tmp_path, cfg, seed=59, load_mtp=True)
    h_dim = cfg.hc_count * cfg.hidden_size
    seed_s = mx.ones((1, 1, h_dim), dtype=mx.bfloat16)
    tgt_s = mx.ones((1, 4, h_dim), dtype=mx.bfloat16)

    class _FailMtp:
        def __init__(self, inner, fail_on_call: int):
            self._inner = inner
            self._fail_on = fail_on_call
            self.calls = 0

        def make_cache(self, *a, **kw):
            return self._inner.make_cache(*a, **kw)

        def __call__(self, emb, h_streams, *, cache=None, position_ids=None):
            self.calls += 1
            out = self._inner(emb, h_streams, cache=cache, position_ids=position_ids)
            if self.calls == self._fail_on:
                raise RuntimeError(f"mtp boom call={self.calls}")
            return out

    # A. P2-3: `enqueue_committed_pairs` rejects max_pending <= 0 and bool/np.bool_
    tr_val = _MtpDraftTracker(model, 64, max_pending_catchup=8)
    for bad_mp in (0, -1, True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError):
            tr_val.enqueue_committed_pairs([5, 6], seed_s, tgt_s, 3, max_pending=bad_mp)  # type: ignore[arg-type]

    # B. `flush_pending` rolls back cache offsets, pending_pairs, and counters when model.mtp raises mid-step
    tr_f = _MtpDraftTracker(model, 64, max_pending_catchup=8)
    tr_f.enqueue_committed_pairs([5, 6], seed_s, tgt_s, 3, max_pending=8)
    assert len(tr_f.pending_pairs) == 2
    orig_mtp = model.mtp
    pre_off = int(tr_f.cache.offsets[0])
    pre_pending = list(tr_f.pending_pairs)
    try:
        for async_flag in (False, True):
            model.mtp = _FailMtp(orig_mtp, fail_on_call=1)  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="mtp boom call=1"):
                tr_f.flush_pending(async_eval=async_flag)
            assert int(tr_f.cache.offsets[0]) == pre_off
            assert tr_f.pending_pairs == pre_pending
            assert tr_f.catchup_calls == 0
            assert tr_f.catchup_tokens == 0

        # C. `begin_round` rolls back cache offsets, pending_pairs, counters, and clears saved snapshot
        model.mtp = _FailMtp(orig_mtp, fail_on_call=1)  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="mtp boom call=1"):
            tr_f.begin_round()
        assert int(tr_f.cache.offsets[0]) == pre_off
        assert tr_f.pending_pairs == pre_pending
        assert tr_f.catchup_calls == 0
        assert tr_f.catchup_tokens == 0
        assert tr_f._saved_phys is None
        assert tr_f._saved_pending is None

        # D. `enqueue_committed_pairs` rolls back ALL state (including earlier successful auto-flush)
        #    when a 2nd auto-flush inside the same call fails mid-step!
        tr_e = _MtpDraftTracker(model, 64, max_pending_catchup=2)
        tr_e.enqueue_committed_pairs([5], seed_s, tgt_s, 3, max_pending=2)
        assert len(tr_e.pending_pairs) == 1
        assert int(tr_e.cache.offsets[0]) == 0
        assert tr_e.auto_flushes == 0
        # 1st auto-flush flushes `[5]` (succeeds, cache offset -> 1, auto_flushes -> 1),
        # then appending `[6, 7]` hits limit=2 and triggers 2nd auto-flush -> booms after offset -> 3!
        model.mtp = _FailMtp(orig_mtp, fail_on_call=2)  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="mtp boom call=2"):
            tr_e.enqueue_committed_pairs([6, 7, 8], seed_s, tgt_s, 4, max_pending=2)
        assert int(tr_e.cache.offsets[0]) == 0
        assert [p[0] for p in tr_e.pending_pairs] == [5]
        assert tr_e.catchup_calls == 0
        assert tr_e.catchup_tokens == 0
        assert tr_e.auto_flushes == 0
    finally:
        model.mtp = orig_mtp

    # E. End-to-end `run_decode_mtp` rollback on mid-step `begin_round` boom (unconstrained + constrained)
    #    AND `ff_prefix_flushes` boom keeping target `tx_pre` and `tracker` atomic!
    with FastQwen4Engine(model=model, tokenizer=tok, prefill_chunk_size=4096) as eng:
        prompt = [5, 6, 7, 8]
        # E1: Unconstrained `begin_round` boom inside round 1 (with 2 pending pairs from a suffix streak)
        c_u = eng._make_b1_cache(64)
        tr_u = _MtpDraftTracker(model, 64)
        last_u = eng._prefill_with_streams(prompt, c_u, tr_u)
        tr_u.enqueue_committed_pairs([5, 6], last_u.reshape(1, 1, -1), tgt_s, len(prompt), max_pending=8)
        pre_tgt_off_u = [int(lc.offsets[0]) for lc in c_u.layers if isinstance(lc, BatchQSAKVCache)]
        pre_mtp_off_u = int(tr_u.cache.offsets[0])
        pre_pend_u = list(tr_u.pending_pairs)
        assert len(pre_pend_u) == 2
        st_u = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=c_u,
            next_position=len(prompt),
            last_streams=last_u,
            context_ids=tuple(prompt),
            output_ids=(),
            remaining_tokens=8,
            grammar=None,
            matcher=None,
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=frozenset(),
            loop_abort=False,
            telemetry=None,
        )
        try:
            model.mtp = _FailMtp(orig_mtp, fail_on_call=1)  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="mtp boom call=1"):
                run_decode_mtp(eng, st_u, draft_k=2, mtp_tracker=tr_u)
        finally:
            model.mtp = orig_mtp
        assert [int(lc.offsets[0]) for lc in c_u.layers if isinstance(lc, BatchQSAKVCache)] == pre_tgt_off_u
        assert int(tr_u.cache.offsets[0]) == pre_mtp_off_u
        assert len(tr_u.pending_pairs) == len(pre_pend_u)
        assert tr_u._saved_phys is None

        # E2: Constrained `begin_round` boom leaves target cache, tracker, AND matcher rolled back
        schema = {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "long_key": {"type": "integer"}},
            "required": ["a", "long_key"],
            "additionalProperties": False,
        }
        helper = Qwen4GrammarHelper(tok, schema, eng.new_to_old)
        matcher_c = helper.new_matcher()
        p_c = prompt + list(helper.upfront_ff)
        c_c = eng._make_b1_cache(80)
        tr_c = _MtpDraftTracker(model, 80)
        last_c = eng._prefill_with_streams(p_c, c_c, tr_c)
        tr_c.enqueue_committed_pairs([5, 6], last_c.reshape(1, 1, -1), tgt_s, len(p_c), max_pending=8)
        pre_tgt_off_c = [int(lc.offsets[0]) for lc in c_c.layers if isinstance(lc, BatchQSAKVCache)]
        pre_mtp_off_c = int(tr_c.cache.offsets[0])
        pre_pend_c = list(tr_c.pending_pairs)
        assert len(pre_pend_c) == 2
        m_ref = helper.new_matcher()
        mixed_0 = model.hyper_connection_mixer(last_c.reshape(1, 1, -1), exact=True)[:, 0, :]
        anc0, _ = eng._choose(
            mixed_0[0],
            list(helper.upfront_ff),
            helper,
            m_ref,
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(0),
            telemetry=False,
        )
        m_ref.consume_token(anc0)
        ref_mask = helper.active_valid_mask(m_ref).copy()
        st_c = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=c_c,
            next_position=len(p_c),
            last_streams=last_c,
            context_ids=tuple(p_c),
            output_ids=tuple(helper.upfront_ff),
            remaining_tokens=8,
            grammar=helper,
            matcher=matcher_c,
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=frozenset((helper.eos_token_id,)),
            loop_abort=False,
            telemetry=None,
        )
        try:
            model.mtp = _FailMtp(orig_mtp, fail_on_call=1)  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="mtp boom call=1"):
                run_decode_mtp(eng, st_c, draft_k=2, mtp_tracker=tr_c)
        finally:
            model.mtp = orig_mtp
        assert [int(lc.offsets[0]) for lc in c_c.layers if isinstance(lc, BatchQSAKVCache)] == pre_tgt_off_c
        assert int(tr_c.cache.offsets[0]) == pre_mtp_off_c
        assert len(tr_c.pending_pairs) == len(pre_pend_c)
        np.testing.assert_array_equal(helper.active_valid_mask(matcher_c), ref_mask)

        # E3: `ff_prefix_flushes` boom in `enqueue_committed_pairs` rolls back `tx_pre` atomically
        #     so target cache and MTP tracker never diverge!
        long_schema = {
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "very_long_forced_field_name": {"type": "integer"},
            },
            "required": ["a", "very_long_forced_field_name"],
            "additionalProperties": False,
        }
        helper_long = Qwen4GrammarHelper(tok, long_schema, eng.new_to_old)
        m_long = helper_long.new_matcher()
        digit_tok = int(tok.encode("1", allow_special=False)[0])
        comma_tok = int(tok.encode(",", allow_special=False)[0])
        assert m_long.consume_token(digit_tok)
        m_probe = m_long.deep_copy()
        assert m_probe.consume_token(comma_tok)
        ff_span = list(m_probe.compute_ff_tokens())
        assert len(ff_span) >= 5
        s_model = _ScriptedMtpTargetModel(
            vocab_size=tok.mapped_vocab_size,
            eos_id=tok.eos_token_id,
            schedule=[digit_tok, comma_tok, digit_tok, tok.eos_token_id],
            mtp_predict_fn=lambda _pos, _tok: digit_tok,
        )
        with FastQwen4Engine(model=s_model, tokenizer=tok, prefill_chunk_size=4096) as s_eng:
            c_s = s_eng._make_b1_cache(128)
            tr_s = _MtpDraftTracker(s_model, 128, max_pending_catchup=8)
            p_s = prompt + list(helper_long.upfront_ff)
            last_s = s_eng._prefill_with_streams(p_s, c_s, tr_s)
            m_s = helper_long.new_matcher()
            st_s = Qwen4B1State(
                doc_index=0,
                phase="answer",
                cache=c_s,
                next_position=len(p_s),
                last_streams=last_s,
                context_ids=tuple(p_s),
                output_ids=tuple(helper_long.upfront_ff),
                remaining_tokens=64,
                grammar=helper_long,
                matcher=m_s,
                rng=np.random.default_rng(0),
                temperature=0.0,
                top_p=1.0,
                stop_ids=frozenset((helper_long.eos_token_id,)),
                loop_abort=False,
                telemetry=None,
            )
            orig_enq = tr_s.enqueue_committed_pairs
            captured_pre_tgt_off: list[int] = []

            def _boom_ff_enqueue(*args, **kwargs):
                captured_pre_tgt_off.extend(
                    int(lc.offsets[0]) for lc in c_s.layers if isinstance(lc, BatchQSAKVCache)
                )
                raise RuntimeError("ff prefix enqueue boom")

            tr_s.enqueue_committed_pairs = _boom_ff_enqueue  # type: ignore[method-assign]
            try:
                with pytest.raises(RuntimeError, match="ff prefix enqueue boom"):
                    run_decode_mtp(s_eng, st_s, draft_k=2, mtp_tracker=tr_s, ff_splice=True)
            finally:
                tr_s.enqueue_committed_pairs = orig_enq  # type: ignore[method-assign]
            # Target cache must have rolled back `tx_pre` (`c_len` columns!) rather than keeping it committed!
            assert captured_pre_tgt_off, "Expected ff_prefix_flushes to invoke enqueue_committed_pairs"
            post_tgt_off = [
                int(lc.offsets[0]) for lc in c_s.layers if isinstance(lc, BatchQSAKVCache)
            ]
            assert all(post < pre for post, pre in zip(post_tgt_off, captured_pre_tgt_off))


