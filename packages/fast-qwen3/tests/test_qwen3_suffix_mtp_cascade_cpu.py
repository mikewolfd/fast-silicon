"""Pure-CPU verification suite for `fs-e6uu` Part A (`fast-qwen3` Suffix -> Lazy-Catchup Neural MTP Cascade).

Verifies all correctness, parity, memory, rollback, VLM sanitization, and UX invariants strictly on `mx.cpu`:
  1. 0.0 ULP lazy vs eager MTP KV & hidden state equivalence across `>= 128`-token (`140`-tok) verbatim ->
     cold-prose transition (`max_pending=64` auto-flush, `cache_resets == 0`, batched catch-up).
  2. Real dense hybrid (GDN + FullAttention, BF16 & 4-bit) `FastQwen3Model` + `Qwen3MtpDrafter` 100% SHA-256
     bit-exact parity across unconstrained and zero-clone `llguidance` JSON (`deep_copy_calls == 0`), plus
     zero regressions when `suffix_cascade=False` or MTP is absent.
  3. 140-token verbatim streak -> cold-prose transition (`0` MTP forward calls during suffix hits, automatic
     64-tok flushes, single tail catch-up pass on first `K=0` miss, `<= 4 MiB` suffix ring).
  4. Dense `k_suffix <= 7` (`W=8`) vs MoE (`num_experts > 1`) Dinkelbach `k_suffix <= 3` (`L_q <= 4`) cap
     using `MOE_C_TGT`, plus `min_match_len >= 3` guard so weak 1-2 tok matches never steal from native MTP.
  5. `exact_gdn_order=True` (`exact_order=True`) on BOTH `K=0` (hysteresis / post-breaker) and `K>0` verify steps.
  6. Full atomic rollback on `BaseException` across `verify_draft_sequence_b1`, `Qwen3MtpCatchupController`
     (`enqueue_pairs`, `begin_round`), grammar matcher, target KV/GDN cache, and `_iter_decode_single`.
  7. Early `GeneratorExit` on `generate_stream` (`yield` outside per-round `try ... except BaseException`)
     never rolls back committed state, plus `_active_stream` re-entrancy guards and ephemeral reset in `finally`.
  8. Explicit `breaker_handoff` guard so EOS / `stop_ids` / `loop` / `invalid_logits` never resurrect tokens
     after termination, plus `max_tokens in (0, 1, 2)` and mid-draft `stop_ids` parity.
  9. VLM vision/pad token sanitization into `-1` sentinels (no vision drafting, no ring flooding, no cross-span
     bridging across redacted spans).
 10. Thread-safe bounded session LRU cache, `suffix_cascade=False` engine precedence, and fail-closed rejection
     of `bool` / `np.bool_` and invalid cascade modes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import threading
import types
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

import fast_qwen3.engine as q3_engine_mod
from fast_qwen3 import (
    DeltaSlotCache,
    FastQwen3Engine,
    FastQwen3Model,
    FastQwen3Tokenizer,
    GrowingKVCache,
    Qwen3Config,
    Qwen3MtpDrafter,
    verify_draft_sequence_b1,
)
from fast_qwen3.engine import _MatcherRoundTx, filter_drafts_with_grammar, should_use_session_suffix_b1_qwen
from fast_qwen3.mtp_drafter import (
    DENSE_SUFFIX_MAX_DRAFT_K,
    QWEN3_VISION_TOKEN_IDS,
    Qwen3MtpCatchupController,
    _preserve_whitespace_guard,
    _restore_kv_cache,
    _snapshot_kv_cache,
    _snapshot_target_cache,
    draft_suffix_candidates_qwen3,
    resolve_qwen3_vision_excluded_ids,
    sanitize_suffix_tokens,
)
from fast_shared.gdn_kernels import ReplaySsmRingBuffer
from fast_shared.grammar import (
    GrammarHelper,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    get_whitespace_profile,
)
from fast_shared.mtp_breaker import MtpCircuitBreaker, MtpCircuitBreakerConfig
from fast_shared.suffix_drafter import MOE_SUFFIX_MAX_DRAFT_K, SessionSuffixTree


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Self-Contained CPU Tokenizer & Synthetic Model Builders
# ---------------------------------------------------------------------------


def _sha256_ids(ids: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(t)) for t in ids).encode("ascii")).hexdigest()


def _make_byte_tokenizer(tmp_path: Path, *, include_vision_specials: bool = False) -> FastQwen3Tokenizer:
    vocab: dict[str, int] = {}
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)

    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder(add_prefix_space=False)
    specials = [
        AddedToken("<|endoftext|>", special=True),
        AddedToken("<|im_start|>", special=True),
        AddedToken("<|im_end|>", special=True),
        AddedToken("<think>", special=True),
        AddedToken("</think>", special=True),
    ]
    if include_vision_specials:
        specials.extend(
            [
                AddedToken("<|vision_start|>", special=True),
                AddedToken("<|vision_end|>", special=True),
                AddedToken("<|vision_pad|>", special=True),
                AddedToken("<|image_pad|>", special=True),
                AddedToken("<|video_pad|>", special=True),
            ]
        )
    while len(vocab) + len(specials) < 320:
        specials.append(AddedToken(f"<|extra_{len(specials)}|>", special=True))
    tok.add_special_tokens(specials)

    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    return FastQwen3Tokenizer(tok_path, full_vocab_size=tok.get_vocab_size(with_added_tokens=True))


def _make_hybrid_cfg(
    *,
    vocab_size: int = 320,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    head_dim: int = 64,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    tie: bool = True,
    is_moe: bool = False,
) -> Qwen3Config:
    return Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        tie_word_embeddings=tie,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        layer_types=["linear_attention", "full_attention"],
        num_experts=4 if is_moe else 0,
        num_experts_per_tok=2 if is_moe else 0,
        moe_intermediate_size=128 if is_moe else 0,
        shared_expert_intermediate_size=128 if is_moe else 0,
    )


def _make_synthetic_weights(cfg: Qwen3Config, *, seed: int = 37, include_mtp: bool = True) -> dict[str, mx.array]:
    mx.random.seed(seed)
    h = cfg.hidden_size
    v = cfg.vocab_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim

    def r_w(out_d: int, in_d: int) -> mx.array:
        return (mx.random.normal((out_d, in_d)) * 0.04).astype(mx.bfloat16)

    def r_n(dim: int) -> mx.array:
        return (mx.ones((dim,), dtype=mx.float32) + mx.random.normal((dim,)) * 0.02).astype(mx.bfloat16)  # guard: allow-fp32

    w: dict[str, mx.array] = {
        "model.embed_tokens.weight": r_w(v, h),
        "model.norm.weight": r_n(h),
    }
    if not cfg.tie_word_embeddings:
        w["lm_head.weight"] = r_w(v, h)

    for i in range(cfg.num_hidden_layers):
        px = f"model.layers.{i}"
        w[f"{px}.input_layernorm.weight"] = r_n(h)
        w[f"{px}.post_attention_layernorm.weight"] = r_n(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{px}.linear_attn"
            w[f"{gpx}.in_proj_qkv.weight"] = r_w(conv_dim, h)
            w[f"{gpx}.in_proj_z.weight"] = r_w(v_dim, h)
            w[f"{gpx}.in_proj_b.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.in_proj_a.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.out_proj.weight"] = r_w(h, v_dim)
            w[f"{gpx}.conv1d.weight"] = (mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05).astype(
                mx.bfloat16
            )
            w[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            w[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            w[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            w[f"{apx}.q_proj.weight"] = r_w(2 * q_dim, h)
            w[f"{apx}.k_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.v_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.o_proj.weight"] = r_w(h, q_dim)
            w[f"{apx}.q_norm.weight"] = r_n(cfg.head_dim)
            w[f"{apx}.k_norm.weight"] = r_n(cfg.head_dim)

        if cfg.is_moe:
            mpx = f"{px}.mlp"
            ne = cfg.num_experts
            mi = cfg.moe_intermediate_size
            si = cfg.shared_expert_intermediate_size
            w[f"{mpx}.gate.weight"] = r_w(ne, h)
            w[f"{mpx}.shared_expert_gate.weight"] = r_w(1, h)
            w[f"{mpx}.shared_expert.gate_proj.weight"] = r_w(si, h)
            w[f"{mpx}.shared_expert.up_proj.weight"] = r_w(si, h)
            w[f"{mpx}.shared_expert.down_proj.weight"] = r_w(h, si)
            w[f"{mpx}.experts.gate_up_proj"] = (mx.random.normal((ne, 2 * mi, h)) * 0.03).astype(mx.bfloat16)
            w[f"{mpx}.experts.down_proj"] = (mx.random.normal((ne, h, mi)) * 0.03).astype(mx.bfloat16)
        else:
            mpx = f"{px}.mlp"
            w[f"{mpx}.gate_proj.weight"] = r_w(inter, h)
            w[f"{mpx}.up_proj.weight"] = r_w(inter, h)
            w[f"{mpx}.down_proj.weight"] = r_w(h, inter)

    if include_mtp:
        w["mtp.pre_fc_norm_embedding.weight"] = r_n(h)
        w["mtp.pre_fc_norm_hidden.weight"] = r_n(h)
        w["mtp.fc.weight"] = r_w(h, 2 * h)
        w["mtp.norm.weight"] = r_n(h)
        w["mtp.layers.0.input_layernorm.weight"] = r_n(h)
        w["mtp.layers.0.post_attention_layernorm.weight"] = r_n(h)
        w["mtp.layers.0.self_attn.q_proj.weight"] = r_w(2 * q_dim, h)
        w["mtp.layers.0.self_attn.k_proj.weight"] = r_w(kv_dim, h)
        w["mtp.layers.0.self_attn.v_proj.weight"] = r_w(kv_dim, h)
        w["mtp.layers.0.self_attn.o_proj.weight"] = r_w(h, q_dim)
        w["mtp.layers.0.self_attn.q_norm.weight"] = r_n(cfg.head_dim)
        w["mtp.layers.0.self_attn.k_norm.weight"] = r_n(cfg.head_dim)
        if cfg.is_moe:
            ne = cfg.num_experts
            mi = cfg.moe_intermediate_size
            si = cfg.shared_expert_intermediate_size
            w["mtp.layers.0.mlp.gate.weight"] = r_w(ne, h)
            w["mtp.layers.0.mlp.shared_expert_gate.weight"] = r_w(1, h)
            w["mtp.layers.0.mlp.shared_expert.gate_proj.weight"] = r_w(si, h)
            w["mtp.layers.0.mlp.shared_expert.up_proj.weight"] = r_w(si, h)
            w["mtp.layers.0.mlp.shared_expert.down_proj.weight"] = r_w(h, si)
            w["mtp.layers.0.mlp.experts.gate_up_proj"] = (mx.random.normal((ne, 2 * mi, h)) * 0.03).astype(mx.bfloat16)
            w["mtp.layers.0.mlp.experts.down_proj"] = (mx.random.normal((ne, h, mi)) * 0.03).astype(mx.bfloat16)
        else:
            w["mtp.layers.0.mlp.gate_proj.weight"] = r_w(inter, h)
            w["mtp.layers.0.mlp.up_proj.weight"] = r_w(inter, h)
            w["mtp.layers.0.mlp.down_proj.weight"] = r_w(h, inter)

    return w


class _ScriptedCascadeTargetModel:
    """Deterministic scripted `FastQwen3Model` with schedule-driven greedy tokens and exact offset rollback."""

    def __init__(
        self,
        vocab_size: int,
        eos_id: int,
        schedule: Sequence[int],
        *,
        hidden_size: int = 4096,
        is_moe: bool = False,
        num_experts: int = 0,
        invalid_at_gen_idx: int | None = None,
    ) -> None:
        self.cfg = types.SimpleNamespace(
            vocab_size=int(vocab_size),
            head_dim=64,
            hidden_size=int(hidden_size),
            is_moe=bool(is_moe),
            num_experts=int(num_experts if num_experts else (8 if is_moe else 0)),
            linear_conv_kernel_dim=4,
            num_hidden_layers=1,
            layer_types=["full_attention"],
        )
        self.model_dir = None
        self.vocab_remap = None
        self.vocab_n = int(vocab_size)
        self.has_full_vocab_fallback = False
        self.eos_id = int(eos_id)
        self.schedule: list[int] = [int(t) for t in schedule]
        self.invalid_at_gen_idx: int | None = invalid_at_gen_idx
        self.prefix_len: int | None = None
        self.forward_calls: int = 0
        self.decode_seq_lens: list[int] = []
        self.seen_exact_orders: list[tuple[int, bool | None]] = []

    def make_cache(self, *, kv_step: int = 256, kv_i8: bool | str = False, batch_size: int = 1, **_kw: Any) -> list[Any]:
        cache = GrowingKVCache(step=kv_step, kv_i8=kv_i8)
        cache._mock_history = [[] for _ in range(int(batch_size))]  # type: ignore[attr-defined]
        return [cache]

    def forward_hidden(
        self,
        input_ids: mx.array | None = None,
        cache: list[Any] | None = None,
        *,
        inputs_embeds: mx.array | None = None,
        exact_order: bool | None = None,
        **_kw: Any,
    ) -> mx.array:
        assert cache is not None
        self.forward_calls += 1
        c0 = cache[0]
        prev_off = int(c0.offset)
        if inputs_embeds is not None:
            b, s = int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1])
            ids_np = np.zeros((b, s), dtype=np.int32)
        else:
            assert input_ids is not None
            b, s = int(input_ids.shape[0]), int(input_ids.shape[1])
            ids_np = np.asarray(input_ids, dtype=np.int32)
        if prev_off == 0:
            self.prefix_len = s
        else:
            self.decode_seq_lens.append(s)
            self.seen_exact_orders.append((s, exact_order))
        k_dummy = mx.zeros((b, 1, s, 64), dtype=mx.bfloat16)
        v_dummy = mx.zeros((b, 1, s, 64), dtype=mx.bfloat16)
        c0.update_and_fetch(k_dummy, v_dummy)

        hist_rows: list[list[int]] = getattr(c0, "_mock_history", [[] for _ in range(b)])
        h_arr = np.zeros((b, s, 16), dtype=np.float32)
        pref_len = int(self.prefix_len or 0)
        for r in range(b):
            hist = hist_rows[r][:prev_off]
            for pos in range(s):
                hist.append(int(ids_np[r, pos]))
                gen_idx = len(hist) - pref_len
                if self.invalid_at_gen_idx is not None and gen_idx == self.invalid_at_gen_idx:
                    h_arr[r, pos, 2] = 1.0  # trigger NaN logits
                    nxt = 0
                elif 0 <= gen_idx < len(self.schedule):
                    nxt = self.schedule[gen_idx]
                else:
                    nxt = self.eos_id
                h_arr[r, pos, 0] = float(nxt & 0x7F)
                h_arr[r, pos, 1] = float((nxt >> 7) & 0x7F)
            hist_rows[r] = hist
        c0._mock_history = hist_rows  # type: ignore[attr-defined]
        return mx.array(h_arr, dtype=mx.bfloat16)

    def project_logits(self, h: mx.array, full_vocab: bool = False) -> mx.array:
        _ = full_vocab
        b, s, _ = int(h.shape[0]), int(h.shape[1]), int(h.shape[2])
        out = np.full((b, s, self.vocab_n), -20.0, dtype=np.float32)
        h_np = np.asarray(h.astype(mx.float32))  # guard: allow-fp32
        for r in range(b):
            for pos in range(s):
                if float(h_np[r, pos, 2]) > 0.5:
                    out[r, pos, :] = np.nan
                    continue
                lo = int(round(float(h_np[r, pos, 0])))
                hi = int(round(float(h_np[r, pos, 1])))
                nxt = (hi << 7) | lo
                if 0 <= nxt < self.vocab_n:
                    out[r, pos, nxt] = 15.0
        return mx.array(out, dtype=mx.float32)


class _ScriptedMtpDrafter:
    """Scripted stateful MTP drafter tracking KV offset alignment and batched catch-up calls."""

    def __init__(
        self,
        predict_fn: Callable[[int, int], int],
        *,
        breaker_cfg: MtpCircuitBreakerConfig | None = None,
    ) -> None:
        self._predict_fn = predict_fn
        self._breaker_cfg = breaker_cfg
        self.forward_calls: int = 0
        self.forward_seq_lens: list[int] = []
        self.seen_offsets: list[tuple[int, int]] = []

    def make_cache(self, *, kv_step: int = 256) -> GrowingKVCache:
        return GrowingKVCache(step=kv_step)

    def make_circuit_breaker(self, **_kw: Any) -> MtpCircuitBreaker | None:
        if self._breaker_cfg is None:
            return None
        return MtpCircuitBreaker(self._breaker_cfg)

    def forward_hidden(
        self,
        next_token_ids: mx.array,
        prev_hidden: mx.array,
        target_model: Any,
        cache: GrowingKVCache | None = None,
        *,
        rope_offset_delta: int = 0,
        exact_verify: bool = False,
    ) -> mx.array:
        _ = prev_hidden, target_model, rope_offset_delta, exact_verify
        b, s = int(next_token_ids.shape[0]), int(next_token_ids.shape[1])
        self.forward_calls += 1
        self.forward_seq_lens.append(s)
        start = int(cache.offset) if cache is not None else 0
        self.seen_offsets.append((start, s))
        if cache is not None:
            k_dummy = mx.zeros((b, 1, s, 64), dtype=mx.bfloat16)
            v_dummy = mx.zeros((b, 1, s, 64), dtype=mx.bfloat16)
            cache.update_and_fetch(k_dummy, v_dummy)
        ids_np = np.asarray(next_token_ids, dtype=np.int32)
        h_arr = np.zeros((b, s, 16), dtype=np.float32)
        for j in range(s):
            nxt = int(self._predict_fn(start + j, int(ids_np[0, j])))
            h_arr[0, j, 0] = float(nxt & 0x7F)
            h_arr[0, j, 1] = float((nxt >> 7) & 0x7F)
        return mx.array(h_arr, dtype=mx.bfloat16)


class _SpyZeroCloneMatcher:
    """Wraps a real `llguidance` matcher and tracks `deep_copy`, `rollback`, and consume calls."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.deep_copy_calls = 0
        self.rollback_calls = 0
        self.try_consume_calls = 0
        self.consume_calls = 0

    @property
    def whitespace_guard(self) -> Any:
        return getattr(self._inner, "whitespace_guard", None)

    def validate_tokens(self, tokens: list[int]) -> Any:
        return self._inner.validate_tokens(tokens)

    def try_consume_tokens(self, tokens: list[int]) -> int:
        self.try_consume_calls += 1
        return int(self._inner.try_consume_tokens(tokens))

    def consume_token(self, tok_id: int) -> bool:
        self.consume_calls += 1
        return bool(self._inner.consume_token(tok_id))

    def consume_tokens(self, tokens: list[int]) -> bool:
        self.consume_calls += 1
        return bool(self._inner.consume_tokens(tokens))

    def rollback(self, count: int) -> Any:
        self.rollback_calls += 1
        return self._inner.rollback(count)

    def compute_ff_tokens(self) -> list[int]:
        return [int(t) for t in self._inner.compute_ff_tokens()]

    def is_stopped(self) -> bool:
        return bool(self._inner.is_stopped())

    def is_accepting(self) -> bool:
        return bool(self._inner.is_accepting())

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self._inner.unsafe_compute_mask_ptr(ptr, nbytes)

    def deep_copy(self) -> Any:
        self.deep_copy_calls += 1
        return _SpyZeroCloneMatcher(self._inner.deep_copy())


class _DeepCopyOnlyMatcher:
    """Minimal matcher implementing ONLY `deep_copy` (no `rollback` / `try_consume_tokens`)."""

    def __init__(self, consumed: list[int] | None = None, ff_after: list[int] | None = None) -> None:
        self.consumed: list[int] = list(consumed or [])
        self._ff_after: list[int] = list(ff_after or [])

    def consume_token(self, tok_id: int) -> bool:
        self.consumed.append(int(tok_id))
        return True

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        self.consumed.extend(int(t) for t in tokens)
        return True

    def compute_ff_tokens(self) -> list[int]:
        return list(self._ff_after)

    def is_stopped(self) -> bool:
        return False

    def is_accepting(self) -> bool:
        return False

    def deep_copy(self) -> _DeepCopyOnlyMatcher:
        return _DeepCopyOnlyMatcher(self.consumed, self._ff_after)


class _CappedZeroCloneMatcher:
    """Zero-clone matcher with a tight rollback cap (tests `_MatcherRoundTx` cap-exceeded deep_copy promotion)."""

    def __init__(self, cap: int = 2, consumed: list[int] | None = None) -> None:
        self._cap = int(cap)
        self.consumed: list[int] = list(consumed or [])
        self.deep_copy_calls = 0
        self.rollback_calls = 0
        self.whitespace_guard = types.SimpleNamespace(
            in_string=False,
            escaped=False,
            run=0,
            _history=[(False, False, 0)],
            _HISTORY_LIMIT=self._cap,
        )

    def rollback_capacity(self) -> int:
        return self._cap

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        self.consume_tokens(tokens)
        return len(tokens)

    def consume_token(self, tok_id: int) -> bool:
        self.consumed.append(int(tok_id))
        self.whitespace_guard.run += 1
        self.whitespace_guard._history.append((False, False, self.whitespace_guard.run))
        return True

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        for t in tokens:
            self.consume_token(int(t))
        return True

    def rollback(self, count: int) -> bool:
        if count > self._cap:
            raise RuntimeError(f"rollback count {count} exceeds cap {self._cap}")
        self.rollback_calls += 1
        del self.consumed[-count:]
        return True

    def is_stopped(self) -> bool:
        return False

    def is_accepting(self) -> bool:
        return False

    def deep_copy(self) -> _CappedZeroCloneMatcher:
        self.deep_copy_calls += 1
        clone = _CappedZeroCloneMatcher(self._cap, self.consumed)
        clone.whitespace_guard.in_string = self.whitespace_guard.in_string
        clone.whitespace_guard.escaped = self.whitespace_guard.escaped
        clone.whitespace_guard.run = self.whitespace_guard.run
        clone.whitespace_guard._history = list(self.whitespace_guard._history)
        return clone


# ---------------------------------------------------------------------------
# 1. 0.0 ULP Lazy vs Eager MTP KV & Hidden Equivalence Across 140-Tok Streak
# ---------------------------------------------------------------------------


def test_real_qwen3_mtp_lazy_catchup_0ulp_and_140tok_auto_flush() -> None:
    """Compare eager 1-by-1 MTP vs deferred `Qwen3MtpCatchupController(max_pending=64)` on real `Qwen3MtpDrafter`."""
    cfg = _make_hybrid_cfg(vocab_size=128, hidden_size=128, intermediate_size=256, head_dim=64, tie=True)
    w = _make_synthetic_weights(cfg, seed=55, include_mtp=True)
    model = FastQwen3Model(cfg, w)
    drafter = Qwen3MtpDrafter(cfg, w, norm_add_one=False)

    rng = np.random.default_rng(19)
    n_streak = 140  # >= 128-tok verbatim streak -> 2 auto-flushes (64 + 64) + 12-tok tail flush!
    toks = [int(x) for x in rng.integers(1, cfg.vocab_size, size=n_streak + 1)]
    hiddens = [
        mx.array((rng.standard_normal((1, 1, cfg.hidden_size)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        for _ in range(n_streak + 1)
    ]

    # Reference Arm: Eager 1-by-1 MTP stepping
    c_eager = drafter.make_cache(kv_step=256)
    for i in range(n_streak):
        _ = drafter.forward_hidden(mx.array([[toks[i]]], dtype=mx.int32), hiddens[i], model, c_eager)
    out_eager = drafter.forward_hidden(
        mx.array([[toks[n_streak]]], dtype=mx.int32), hiddens[n_streak], model, c_eager
    )
    mx.eval(out_eager, c_eager.keys, c_eager.values)

    # Arm A: Exact 0.0 ULP lazy catch-up (`exact_verify=True`, `max_pending=64`)
    c_exact = drafter.make_cache(kv_step=256)
    ctrl_exact = Qwen3MtpCatchupController(drafter, model, c_exact, max_pending=64, exact_verify=True)
    for off in range(0, n_streak, 4):
        span_t = toks[off : off + 4]
        span_h = hiddens[off : off + len(span_t)]
        ctrl_exact.enqueue_pairs(span_t, span_h, start_pos=off)
        assert ctrl_exact.pending_count <= 64
        assert ctrl_exact.cache_resets == 0
    assert ctrl_exact.auto_flushes == 2  # flushed cleanly at 64 and 128
    assert ctrl_exact.pending_count == 12

    base_off = ctrl_exact.begin_round()
    assert base_off == n_streak
    assert ctrl_exact.pending_count == 0
    assert ctrl_exact.catchup_calls == 3  # 64 + 64 + 12
    assert ctrl_exact.catchup_tokens == n_streak
    assert ctrl_exact.cache_resets == 0

    out_exact = drafter.forward_hidden(
        mx.array([[toks[n_streak]]], dtype=mx.int32), hiddens[n_streak], model, c_exact
    )
    mx.eval(out_exact, c_exact.keys, c_exact.values)

    off_n = n_streak + 1
    assert c_eager.offset == c_exact.offset == off_n
    k_diff_0 = float(
        mx.max(mx.abs(c_eager.keys[:, :, :off_n, :].astype(mx.float32) - c_exact.keys[:, :, :off_n, :].astype(mx.float32))).item()  # guard: allow-fp32
    )
    v_diff_0 = float(
        mx.max(mx.abs(c_eager.values[:, :, :off_n, :].astype(mx.float32) - c_exact.values[:, :, :off_n, :].astype(mx.float32))).item()  # guard: allow-fp32
    )
    h_diff_0 = float(
        mx.max(mx.abs(out_eager.astype(mx.float32) - out_exact.astype(mx.float32))).item()  # guard: allow-fp32
    )
    assert k_diff_0 == 0.0 and v_diff_0 == 0.0 and h_diff_0 == 0.0

    # Arm B: Fast single-pass batched 64-tok catch-up (`exact_verify=False`, default GPU path)
    c_fast = drafter.make_cache(kv_step=256)
    ctrl_fast = Qwen3MtpCatchupController(drafter, model, c_fast, max_pending=64, exact_verify=False)
    for off in range(0, n_streak, 4):
        span_t = toks[off : off + 4]
        span_h = hiddens[off : off + len(span_t)]
        ctrl_fast.enqueue_pairs(span_t, span_h, start_pos=off)
    assert ctrl_fast.auto_flushes == 2 and ctrl_fast.pending_count == 12
    assert ctrl_fast.begin_round() == n_streak
    assert ctrl_fast.catchup_calls == 3 and ctrl_fast.catchup_tokens == n_streak and ctrl_fast.cache_resets == 0
    out_fast = drafter.forward_hidden(
        mx.array([[toks[n_streak]]], dtype=mx.int32), hiddens[n_streak], model, c_fast
    )
    mx.eval(out_fast, c_fast.keys, c_fast.values)
    k_diff_f = float(
        mx.max(mx.abs(c_eager.keys[:, :, :off_n, :].astype(mx.float32) - c_fast.keys[:, :, :off_n, :].astype(mx.float32))).item()  # guard: allow-fp32
    )
    v_diff_f = float(
        mx.max(mx.abs(c_eager.values[:, :, :off_n, :].astype(mx.float32) - c_fast.values[:, :, :off_n, :].astype(mx.float32))).item()  # guard: allow-fp32
    )
    h_diff_f = float(
        mx.max(mx.abs(out_eager.astype(mx.float32) - out_fast.astype(mx.float32))).item()  # guard: allow-fp32
    )
    assert k_diff_f < 5e-2 and v_diff_f < 5e-2 and h_diff_f < 5e-2
    am_eager = int(mx.argmax(model.project_logits(out_eager)[0, 0]).item())
    am_fast = int(mx.argmax(model.project_logits(out_fast)[0, 0]).item())
    assert am_eager == am_fast


# ---------------------------------------------------------------------------
# 2. Real Hybrid Dense Qwen3 Cascade: 0.0 ULP Parity & Zero-Clone Grammar
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quant_bits", [None, 4])
def test_real_qwen3_dense_cascade_0ulp_parity_and_zero_clone_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    quant_bits: int | None,
) -> None:
    """Real hybrid GDN+Attention `FastQwen3Model` + `Qwen3MtpDrafter`: 100% SHA-256 parity & 0 deep_copy."""
    tok = _make_byte_tokenizer(tmp_path)
    cfg = _make_hybrid_cfg(vocab_size=tok.vocab_size, hidden_size=128, intermediate_size=256, head_dim=64, tie=True)
    w = _make_synthetic_weights(cfg, seed=83 + (quant_bits or 0), include_mtp=True)
    model = FastQwen3Model(cfg, w, quantize_bf16_bits=quant_bits)
    drafter = Qwen3MtpDrafter(cfg, w, norm_add_one=False)

    with FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=drafter, warmup=False, prefix_cache_mb=0) as eng:
        prompt = "def sync_cache(x):\n    return x\n" * 3
        base = eng.generate_batch([prompt], max_tokens=20, temperature=0.0, speculative=False)
        base_ids = base.items[0].token_ids

        # MTP-only (`suffix_cascade=False`): zero suffix rounds, zero regressions
        mtp_only = eng.generate_batch(
            [prompt], max_tokens=20, temperature=0.0, speculative=True, suffix_cascade=False
        )
        assert _sha256_ids(mtp_only.items[0].token_ids) == _sha256_ids(base_ids)
        assert mtp_only.stats["speculative_backend"] == "mtp"
        assert mtp_only.stats["cascade_enabled"] is False
        assert mtp_only.stats["suffix_rounds"] == 0
        assert mtp_only.stats["mtp_rounds"] >= 1

        # Pre-seed session drafter with Turn-1 exact output so BOTH suffix hits and MTP transitions execute!
        sd = eng.get_or_create_session_drafter("dense-sess")
        enc_prompt = tok.encode_chat(prompt, enable_thinking=False)
        sd.add_session_tokens(enc_prompt[-8:] + list(base_ids[:10]))

        casc = eng.generate_batch(
            [prompt],
            max_tokens=20,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            session_id="dense-sess",
        )
        assert _sha256_ids(casc.items[0].token_ids) == _sha256_ids(base_ids)
        assert casc.stats["speculative_backend"] == "suffix_mtp_cascade"
        assert casc.stats["cascade_enabled"] is True
        assert casc.stats["suffix_rounds"] >= 1
        assert casc.stats["mtp_rounds"] >= 1
        assert casc.stats["transitions_suffix_to_mtp"] >= 1
        assert casc.stats["mtp_catchup_calls"] >= 1
        assert casc.stats["max_suffix_lq_observed"] <= 1 + DENSE_SUFFIX_MAX_DRAFT_K
        assert casc.stats["suffix_memory_bytes"] <= 4 * 1024 * 1024

        # Zero-clone constrained JSON grammar parity
        schema = {
            "type": "object",
            "properties": {
                "tag": {"type": "string", "minLength": 2, "maxLength": 12},
                "code": {"type": "integer", "enum": [200, 503]},
            },
            "required": ["tag", "code"],
            "additionalProperties": False,
        }
        j_off = eng.generate_batch(
            ["Extract JSON for tag and code."],
            json_schema=schema,
            whitespace_flexible=False,
            max_tokens=48,
            temperature=0.0,
            speculative=False,
        )
        assert j_off.items[0].valid_schema is True

        spies: list[_SpyZeroCloneMatcher] = []
        orig_new_matcher = GrammarHelper.new_matcher

        def _spy_nm(self_gh: GrammarHelper) -> _SpyZeroCloneMatcher:
            m = _SpyZeroCloneMatcher(orig_new_matcher(self_gh))
            spies.append(m)
            return m

        monkeypatch.setattr(GrammarHelper, "new_matcher", _spy_nm)
        j_sd = eng.get_or_create_session_drafter("json-casc")
        j_enc = tok.encode_chat("Extract JSON for tag and code.", enable_thinking=False)
        j_sd.add_session_tokens(j_enc[-6:] + list(j_off.items[0].token_ids))

        j_casc = eng.generate_batch(
            ["Extract JSON for tag and code."],
            json_schema=schema,
            whitespace_flexible=False,
            max_tokens=48,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            session_id="json-casc",
        )
        assert j_casc.items[0].valid_schema is True
        assert _sha256_ids(j_casc.items[0].token_ids) == _sha256_ids(j_off.items[0].token_ids)
        assert j_casc.items[0].parsed == j_off.items[0].parsed
        assert len(spies) >= 1
        assert sum(s.deep_copy_calls for s in spies) == 0
        assert sum(s.rollback_calls for s in spies) >= 1


# ---------------------------------------------------------------------------
# 3. 140-Tok Verbatim Streak -> Cold Prose Transition & Zero Wasted MTP Calls
# ---------------------------------------------------------------------------


def test_140tok_verbatim_to_cold_prose_transition_auto_flush_and_exact_parity(tmp_path: Path) -> None:
    """140-tok verbatim streak hits `max_pending=64` auto-flush x2 with 0 MTP drafts, then cleanly catches up on cold prose."""
    tok = _make_byte_tokenizer(tmp_path)
    # Build 140-tok verbatim code block + 24-tok unique cold prose tail
    verbatim_text = (
        "def merge_sorted_stream(left_buf, right_buf):\n"
        "    merged_out = []\n"
        "    idx_l, idx_r = 0, 0\n"
        "    while idx_l < len(left_buf):\n"
        "        merged_out.append(left_buf[idx_l])\n"
        "        idx_l += 1\n"
        "    return merged_out\n"
    )
    ver_ids = list(tok.encode(verbatim_text, add_special_tokens=False))
    assert len(ver_ids) >= 140
    ver_ids = ver_ids[:140]
    cold_ids = [t for t in range(180, 204)]  # unseen byte tokens outside verbatim_text
    full_schedule = ver_ids + cold_ids + [tok.eos_token_id]

    target = _ScriptedCascadeTargetModel(tok.vocab_size, tok.eos_token_id, full_schedule, hidden_size=4096)

    # MTP drafter predicts next cold token accurately when called!
    cold_next = {cold_ids[i]: cold_ids[i + 1] for i in range(len(cold_ids) - 1)}
    mtp_stub = _ScriptedMtpDrafter(lambda _pos, tid: cold_next.get(tid, cold_ids[0]))

    prompt = f"Rewrite verbatim then summarize:\n{verbatim_text}"
    with FastQwen3Engine(model=target, tokenizer=tok, mtp_drafter=mtp_stub, warmup=False, prefix_cache_mb=0) as eng:
        base = eng.generate_batch([prompt], max_tokens=200, temperature=0.0, speculative=False)
        assert base.items[0].token_ids == ver_ids + cold_ids

        # Pre-seed session drafter with prompt tail + verbatim anchor so step 0 enters suffix streak immediately
        sd = eng.get_or_create_session_drafter("ver-140")
        enc_p = tok.encode_chat(prompt, enable_thinking=False)
        sd.add_session_tokens(enc_p[-8:] + ver_ids)

        target.forward_calls = 0
        mtp_stub.forward_calls = 0
        mtp_stub.forward_seq_lens.clear()
        casc = eng.generate_batch(
            [prompt],
            max_tokens=200,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            session_id="ver-140",
            max_pending_catchup=64,
        )
        assert _sha256_ids(casc.items[0].token_ids) == _sha256_ids(base.items[0].token_ids)
        st = casc.stats
        assert st["speculative_backend"] == "suffix_mtp_cascade"
        assert st["suffix_rounds"] >= 15
        assert st["suffix_accepted"] >= 110
        assert st["mtp_rounds"] >= 1
        assert st["transitions_suffix_to_mtp"] >= 1
        assert st["mtp_auto_flushes"] >= 2  # 140-tok streak crosses 64 and 128!
        assert st["mtp_catchup_calls"] >= 3
        assert st["mtp_cache_resets"] == 0
        assert st["max_suffix_lq_observed"] <= 1 + DENSE_SUFFIX_MAX_DRAFT_K
        assert st["suffix_memory_bytes"] <= 4 * 1024 * 1024
        # Batched catch-up chunks must appear in MTP forward_seq_lens (<= 64, strictly > 1)
        batched_lens = [s for s in mtp_stub.forward_seq_lens if s > 1]
        assert any(s == 64 for s in batched_lens), f"Expected 64-tok auto-flush chunk in {mtp_stub.forward_seq_lens}"
        assert all(s <= 128 for s in mtp_stub.forward_seq_lens)


# ---------------------------------------------------------------------------
# 4. MoE Dinkelbach k<=3 (L_q<=4) Cap & Weak 1-2 Tok Match Isolation
# ---------------------------------------------------------------------------


def test_moe_dinkelbach_k_le_3_cap_and_weak_2gram_isolation(tmp_path: Path) -> None:
    """MoE+MTP caps suffix drafts at k<=3 (L_q<=4) via Dinkelbach `MOE_C_TGT`; weak 2-grams never steal from MTP."""
    tok = _make_byte_tokenizer(tmp_path)

    # A. Direct `should_use_session_suffix_b1_qwen` dispatch check: MoE standalone False, MoE+MTP cascade True
    moe_ns = types.SimpleNamespace(cfg=types.SimpleNamespace(is_moe=True, num_experts=128, hidden_size=2048))
    assert should_use_session_suffix_b1_qwen(moe_ns, batch_size=1, temperature=0.0, speculative=True) is False
    assert (
        should_use_session_suffix_b1_qwen(
            moe_ns, batch_size=1, temperature=0.0, speculative=True, has_native_mtp=True, allow_cascade=False
        )
        is False
    )
    assert (
        should_use_session_suffix_b1_qwen(
            moe_ns, batch_size=1, temperature=0.0, speculative=True, has_native_mtp=True, allow_cascade=True
        )
        is True
    )

    # B. End-to-end MoE + MTP cascade verifies `max_suffix_lq_observed <= 4` (k_suffix <= 3)
    ver_text = "alpha_beta_gamma_delta_epsilon_zeta_eta_theta_iota_kappa"
    ver_ids = list(tok.encode(ver_text, add_special_tokens=False))
    moe_target = _ScriptedCascadeTargetModel(
        tok.vocab_size, tok.eos_token_id, ver_ids + [tok.eos_token_id], hidden_size=2048, is_moe=True, num_experts=128
    )
    mtp_stub = _ScriptedMtpDrafter(lambda _pos, tid: tid)

    with FastQwen3Engine(model=moe_target, tokenizer=tok, mtp_drafter=mtp_stub, warmup=False, prefix_cache_mb=0) as eng:
        base = eng.generate_batch([ver_text], max_tokens=64, temperature=0.0, speculative=False)
        sd = eng.get_or_create_session_drafter("moe-sess")
        enc_p = tok.encode_chat(ver_text, enable_thinking=False)
        sd.add_session_tokens(enc_p[-8:] + ver_ids)

        casc = eng.generate_batch(
            [ver_text],
            max_tokens=64,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            session_id="moe-sess",
        )
        assert _sha256_ids(casc.items[0].token_ids) == _sha256_ids(base.items[0].token_ids)
        assert casc.stats["speculative_backend"] == "suffix_mtp_cascade"
        assert casc.stats["suffix_rounds"] >= 1
        assert casc.stats["max_suffix_lq_observed"] <= 1 + MOE_SUFFIX_MAX_DRAFT_K  # <= 4!

        # Low-confidence ambiguous 3-gram on MoE fails Dinkelbach -> returns [] (yields to MTP)
        sd_low = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=2, adaptive_gate=False)
        sd_low.add_session_tokens([10, 11, 12, 20, 21, 22])
        sd_low.add_session_tokens([10, 11, 12, 30, 31, 32])
        sd_low.add_session_tokens([10, 11, 12, 40, 41, 42])
        sd_low.begin_request([10, 11, 12])
        assert (
            draft_suffix_candidates_qwen3(
                sd_low,
                [10, 11, 12],
                cap_k=3,
                is_moe=True,
                min_match_len=3,
                max_draft_k=3,
                ewma_suffix_p=0.05,
                vocab_size=200,
            )
            == []
        )

    # C. Weak 2-gram match (`match_len == 2`) NEVER steals from active native MTP (`min_match_len >= 3`)
    #    AND skips unnecessary 2-gram grammar probing when `min_match_len >= 3`!
    sd_2g = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=2, adaptive_gate=False)
    sd_2g.add_session_tokens([88, 40, 41, 42, 43, 44, 45])
    sd_2g.begin_request([99, 40, 41])
    schema_2g = {
        "type": "object",
        "properties": {"k": {"type": "string"}},
        "required": ["k"],
        "additionalProperties": False,
    }
    gh_2g = GrammarHelper(tok, schema_2g, new_to_old=np.arange(tok.vocab_size, dtype=np.int32), whitespace_flexible=False)
    spy_2g = _SpyZeroCloneMatcher(gh_2g.new_matcher())
    drafts_2g = draft_suffix_candidates_qwen3(
        sd_2g,
        [99, 40, 41],
        cap_k=4,
        is_moe=False,
        min_match_len=3,
        max_draft_k=7,
        matcher=spy_2g,
        gram=gh_2g,
        vocab_size=tok.vocab_size,
        new_to_old=np.arange(tok.vocab_size, dtype=np.int32),
    )
    assert drafts_2g == []
    assert sd_2g.min_ngram == 2  # Restored cleanly!
    assert spy_2g.try_consume_calls == 0 and spy_2g.consume_calls == 0 and spy_2g.deep_copy_calls == 0

    # End-to-end strictly 2-gram-only schedule (no 3-gram match forms): `suffix_rounds` MUST stay 0!
    sched_weak = [99, 40, 41, 77, 78, 79, tok.eos_token_id]
    dense_target = _ScriptedCascadeTargetModel(tok.vocab_size, tok.eos_token_id, sched_weak, hidden_size=4096)
    mtp_weak = _ScriptedMtpDrafter(lambda _pos, _tid: 40)
    with FastQwen3Engine(model=dense_target, tokenizer=tok, mtp_drafter=mtp_weak, warmup=False, prefix_cache_mb=0) as eng_w:
        sd_w = eng_w.get_or_create_session_drafter("weak-2g")
        sd_w.add_session_tokens([88, 40, 41, 42, 43, 44, 45])  # differs at -3 (88 vs 99) -> max_match_len == 2!
        res_w = eng_w.generate_batch(
            ["unique prompt xyz"],
            max_tokens=16,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            session_id="weak-2g",
        )
        assert res_w.items[0].token_ids == sched_weak[:-1]
        assert res_w.stats["suffix_rounds"] == 0
        assert res_w.stats["mtp_rounds"] >= 1


# ---------------------------------------------------------------------------
# 5. `exact_gdn_order=True` on BOTH `K=0` and `K>0` Steps (`fs-28m1`)
# ---------------------------------------------------------------------------


def test_exact_gdn_order_true_on_both_k0_and_k_gt_0_in_cascade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm dense cascade passes `exact_order=True` on BOTH `K=0` (hysteresis & post-breaker) and `K>0` steps."""
    tok = _make_byte_tokenizer(tmp_path)
    cfg = _make_hybrid_cfg(vocab_size=tok.vocab_size, hidden_size=128, intermediate_size=256, head_dim=64, tie=True)
    w = _make_synthetic_weights(cfg, seed=61, include_mtp=True)
    model = FastQwen3Model(cfg, w)
    drafter = Qwen3MtpDrafter(cfg, w, norm_add_one=False)

    seen_calls: list[tuple[int, bool | None]] = []
    orig_fh = model.forward_hidden

    def _spy_fh(tokens: mx.array, cache: Any, *args: Any, **kwargs: Any) -> mx.array:
        s = int(tokens.shape[1])
        # Ignore initial prefill (cache[0].conv_state is None before prefill)
        if cache and getattr(cache[0], "conv_state", None) is not None:
            seen_calls.append((s, kwargs.get("exact_order", None)))
        return orig_fh(tokens, cache, *args, **kwargs)

    monkeypatch.setattr(model, "forward_hidden", _spy_fh)

    with FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=drafter, warmup=False, prefix_cache_mb=0) as eng:
        # 1. speculative=False keeps exact_order=None on T=1 decode
        base = eng.generate_batch(["cold prompt abcdefg"], max_tokens=10, temperature=0.0, speculative=False)
        t1_off = [eo for s, eo in seen_calls if s == 1]
        assert t1_off and all(v is None for v in t1_off)

        # 2. Cascade with `cascade_hysteresis_k0=2` forces BOTH K=0 (T=1) and K>0 (T>1) steps!
        seen_calls.clear()
        casc = eng.generate_batch(
            ["cold prompt abcdefg"],
            max_tokens=10,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            cascade_hysteresis_k0=2,
        )
        assert _sha256_ids(casc.items[0].token_ids) == _sha256_ids(base.items[0].token_ids)
        t1_on = [eo for s, eo in seen_calls if s == 1]
        tgt1_on = [eo for s, eo in seen_calls if s > 1]
        assert t1_on and all(v is True for v in t1_on), f"Expected exact_order=True on all K=0 steps, got {t1_on}"
        assert tgt1_on and all(v is True for v in tgt1_on), f"Expected exact_order=True on all K>0 steps, got {tgt1_on}"

        # 3. `breaker_handoff=True` (dense no-suffix + fast-tripping breaker) MUST preserve `exact_order=True` on tail!
        orig_cb = drafter.make_circuit_breaker
        real_should = q3_engine_mod.should_use_speculative_qwen
        monkeypatch.setattr(
            q3_engine_mod,
            "should_use_speculative_qwen",
            lambda b, temp, **kw: real_should(b, temp, **{**kw, "hidden_size": 4096}),
        )
        monkeypatch.setattr(
            drafter,
            "make_circuit_breaker",
            lambda **_kw: MtpCircuitBreaker(
                MtpCircuitBreakerConfig(min_rounds=1, window_size=1, min_tokens_per_round=10.0, max_zero_accept_streak=1)
            ),
        )
        try:
            seen_calls.clear()
            bh_res = eng.generate_batch(
                ["cold prompt abcdefg"],
                max_tokens=10,
                temperature=0.0,
                speculative=None,
                suffix_cascade=False,
            )
            assert _sha256_ids(bh_res.items[0].token_ids) == _sha256_ids(base.items[0].token_ids)
            assert bh_res.stats["circuit_breaker_tripped"] is True
            assert bh_res.stats["breaker_handoff"] is True
            assert bh_res.stats["speculative_backend"] == "mtp"
            bh_t1 = [eo for s, eo in seen_calls if s == 1]
            assert len(bh_t1) >= 3 and all(v is True for v in bh_t1), (
                f"Expected exact_order=True on all breaker_handoff tail steps, got {bh_t1}"
            )
        finally:
            monkeypatch.setattr(drafter, "make_circuit_breaker", orig_cb)


# ---------------------------------------------------------------------------
# 6. Full Atomic Rollback on `BaseException` (Cache, GDN, MTP, Tracker, Matcher)
# ---------------------------------------------------------------------------


def test_atomic_rollback_on_mid_step_base_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-step `BaseException` atomically restores target KV+GDN cache, MTP cache, catch-up tracker, and matcher."""
    tok = _make_byte_tokenizer(tmp_path)
    cfg = _make_hybrid_cfg(vocab_size=tok.vocab_size, hidden_size=128, intermediate_size=256, head_dim=64, tie=True)
    w = _make_synthetic_weights(cfg, seed=77, include_mtp=True)
    model = FastQwen3Model(cfg, w)
    drafter = Qwen3MtpDrafter(cfg, w, norm_add_one=False)

    # A. `verify_draft_sequence_b1` mid-step failure inside `pick_token_gpu_fn` restores GrowingKVCache,
    #    DeltaSlotCache, AND populated `ReplaySsmRingBuffer`!
    cache = model.make_cache(kv_step=64)
    _ = model.forward_hidden(mx.array([[5, 11, 17, 23]], dtype=mx.int32), cache)
    mx.eval(*[a for c in cache if isinstance(c, DeltaSlotCache) for a in c.eval_arrays()])
    # Populate ReplaySsmRingBuffer on GDN layer 0 to verify ring-buffer snapshot/restore atomicity
    ring = ReplaySsmRingBuffer(window_size=16)
    k_ring = mx.ones((1, 2, cfg.linear_num_key_heads, cfg.linear_key_head_dim), dtype=mx.bfloat16)
    vt_ring = mx.ones((1, 2, cfg.linear_num_value_heads, cfg.linear_value_head_dim), dtype=mx.bfloat16) * 2.0
    lg_ring = mx.zeros((1, 2, cfg.linear_num_value_heads), dtype=mx.float32)  # guard: allow-fp32
    ring.append(k_ring, vt_ring, log_g=lg_ring)
    cache[0]._replay_ring = ring
    pre_ring_len = int(ring._length)
    pre_ring_chunks = len(ring._k_chunks)
    pre_ring_appended = int(ring.total_appended_tokens)
    pre_kv_off = cache[1].offset
    pre_conv = np.asarray(cache[0].conv_state.astype(mx.float32)).copy()  # guard: allow-fp32
    pre_rec_base = np.asarray(cache[0]._raw_rec_base().astype(mx.float32)).copy()  # guard: allow-fp32

    def _boom_pick(step_i: int, top1: int, _st: Any, _lazy: Any) -> int:
        if step_i == 1:
            # Mutate replay ring before raising to confirm `_restore_target_cache` restores it!
            ring.append(k_ring, vt_ring, log_g=lg_ring)
            raise RuntimeError("injected verify failure")
        return 12  # matches draft[0] so step_i=1 is reached

    with pytest.raises(RuntimeError, match="injected verify failure"):
        verify_draft_sequence_b1(
            model,
            cache,
            9,
            [12, 13, 14],
            pick_token_gpu_fn=_boom_pick,
            stop_token_ids=frozenset(),
            exact_verify=True,
        )
    assert cache[1].offset == pre_kv_off
    assert cache[0].record_verify_trace is False
    assert np.array_equal(np.asarray(cache[0].conv_state.astype(mx.float32)), pre_conv)  # guard: allow-fp32
    assert np.array_equal(np.asarray(cache[0]._raw_rec_base().astype(mx.float32)), pre_rec_base)  # guard: allow-fp32
    assert int(ring._length) == pre_ring_len
    assert len(ring._k_chunks) == pre_ring_chunks
    assert int(ring.total_appended_tokens) == pre_ring_appended
    cache[0]._replay_ring = None

    # B. `Qwen3MtpCatchupController` atomic rollback on auto-flush, begin_round,
    #    `_warm_batch(..., need_reset=True)` failure AFTER KV overwrite, AND `commit_after_mtp_verify`!
    mtp_c = drafter.make_cache(kv_step=64)
    rng_kv = np.random.default_rng(123)
    h8 = mx.array((rng_kv.standard_normal((1, 8, cfg.hidden_size)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    _ = drafter.forward_hidden(mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32), h8, model, mtp_c)
    mx.eval(mtp_c.keys, mtp_c.values)
    assert mtp_c.offset == 8
    pre_k8 = np.asarray(mtp_c.keys[:, :, :8, :].astype(mx.float32)).copy()  # guard: allow-fp32
    pre_v8 = np.asarray(mtp_c.values[:, :, :8, :].astype(mx.float32)).copy()  # guard: allow-fp32

    h1 = mx.zeros((1, 1, cfg.hidden_size), dtype=mx.bfloat16)
    fail_mode: dict[str, str | None] = {"mode": None}
    orig_mtp_fh = drafter.forward_hidden

    def _flaky_mtp_fh(*a: Any, **kw: Any) -> mx.array:
        if fail_mode["mode"] == "before":
            raise RuntimeError("mtp flush boom")
        out = orig_mtp_fh(*a, **kw)
        if fail_mode["mode"] == "after_overwrite":
            mx.eval(out, mtp_c.keys, mtp_c.values)
            raise RuntimeError("boom after need_reset overwrite")
        return out

    monkeypatch.setattr(drafter, "forward_hidden", _flaky_mtp_fh)
    ctrl = Qwen3MtpCatchupController(drafter, model, mtp_c, max_pending=4)

    # P1-2: `_warm_batch(..., need_reset=True)` fails AFTER overwriting slots 0..3 (`offset=4 < 8`)!
    # Must NOT raise ValueError from forward `rewind_to(8)`, and MUST restore exact K/V slots 0..7!
    fail_mode["mode"] = "after_overwrite"
    h4_new = mx.array((rng_kv.standard_normal((1, 4, cfg.hidden_size)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    with pytest.raises(RuntimeError, match="boom after need_reset overwrite"):
        ctrl._warm_batch([50, 51, 52, 53], h4_new, [0, 1, 2, 3], True, async_eval=False)
    assert mtp_c.offset == 8
    assert np.array_equal(np.asarray(mtp_c.keys[:, :, :8, :].astype(mx.float32)), pre_k8)  # guard: allow-fp32
    assert np.array_equal(np.asarray(mtp_c.values[:, :, :8, :].astype(mx.float32)), pre_v8)  # guard: allow-fp32

    # Auto-flush fails when adding 3 more pairs (2 + 3 > 4) -> rolls back to exact pre-call state!
    fail_mode["mode"] = None
    ctrl.enqueue_pairs([10, 11], [h1, h1], start_pos=8)
    assert ctrl.pending_count == 2 and mtp_c.offset == 8

    fail_mode["mode"] = "before"
    with pytest.raises(RuntimeError, match="mtp flush boom"):
        ctrl.enqueue_pairs([12, 13, 14], [h1, h1, h1], start_pos=10)
    assert mtp_c.offset == 8
    assert ctrl.pending_count == 2
    assert [p.token_id for p in ctrl.tracker.pending_pairs] == [10, 11]
    assert ctrl.auto_flushes == 0 and ctrl.catchup_calls == 0

    # `begin_round()` fails on flush -> rolls back to exact pre-round state!
    with pytest.raises(RuntimeError, match="mtp flush boom"):
        ctrl.begin_round()
    assert mtp_c.offset == 8
    assert ctrl.pending_count == 2
    assert ctrl.catchup_calls == 0

    # Restore MTP forward -> `begin_round()` succeeds and manual `rollback()` restores round start!
    fail_mode["mode"] = None
    base_off = ctrl.begin_round()
    assert base_off == 10 and ctrl.pending_count == 0 and ctrl.catchup_calls == 1
    _ = drafter.forward_hidden(mx.array([[20, 21]], dtype=mx.int32), mx.zeros((1, 2, cfg.hidden_size), dtype=mx.bfloat16), model, mtp_c)
    assert mtp_c.offset == 12
    ctrl.rollback()
    assert mtp_c.offset == 8
    assert ctrl.pending_count == 2
    assert [p.token_id for p in ctrl.tracker.pending_pairs] == [10, 11]
    assert ctrl.catchup_calls == 0 and ctrl.catchup_tokens == 0
    assert np.array_equal(np.asarray(mtp_c.keys[:, :, :8, :].astype(mx.float32)), pre_k8)  # guard: allow-fp32

    # P1-3: `commit_after_mtp_verify` is self-atomic when `enqueue_pairs` raises!
    base_off2 = ctrl.begin_round()
    assert base_off2 == 10 and ctrl.pending_count == 0 and ctrl.catchup_calls == 1
    _ = drafter.forward_hidden(mx.array([[20, 21, 22]], dtype=mx.int32), mx.zeros((1, 3, cfg.hidden_size), dtype=mx.bfloat16), model, mtp_c)
    assert mtp_c.offset == 13
    orig_enq_ctrl = ctrl.enqueue_pairs

    def _boom_enq_ctrl(*a: Any, **kw: Any) -> int:
        raise RuntimeError("commit_after_mtp_verify boom")

    monkeypatch.setattr(ctrl, "enqueue_pairs", _boom_enq_ctrl)
    with pytest.raises(RuntimeError, match="commit_after_mtp_verify boom"):
        ctrl.commit_after_mtp_verify(base_off2, [20, 21], [h1, h1], start_pos=11, stopped=False)
    monkeypatch.setattr(ctrl, "enqueue_pairs", orig_enq_ctrl)
    assert mtp_c.offset == 8
    assert ctrl.pending_count == 2
    assert [p.token_id for p in ctrl.tracker.pending_pairs] == [10, 11]
    assert ctrl.catchup_calls == 0 and ctrl.catchup_tokens == 0
    assert np.array_equal(np.asarray(mtp_c.keys[:, :, :8, :].astype(mx.float32)), pre_k8)  # guard: allow-fp32

    # P1-3: `_MatcherRoundTx` handles `deep_copy`-only AND rollback-cap-exceeded FF spans without mutating live matcher!
    dc_matcher = _DeepCopyOnlyMatcher(consumed=[1, 2])
    tx_dc = _MatcherRoundTx(dc_matcher)
    tx_dc.consume_token(3)
    tx_dc.consume_tokens([4, 5])
    assert dc_matcher.consumed == [1, 2]  # Live matcher NEVER mutated inside tx!
    tx_dc.rollback()
    assert dc_matcher.consumed == [1, 2]

    cap_matcher = _CappedZeroCloneMatcher(cap=2, consumed=[1])
    tx_cap = _MatcherRoundTx(cap_matcher)
    tx_cap.consume_token(2)  # Within cap -> zero-clone
    assert cap_matcher.deep_copy_calls == 0 and cap_matcher.consumed == [1, 2]
    tx_cap.consume_tokens([3, 4, 5])  # Exceeds cap=2 -> rolls back live & promotes to deep_copy!
    assert cap_matcher.deep_copy_calls == 1
    assert cap_matcher.consumed == [1]  # Live matcher already rolled back cleanly!
    assert cap_matcher.whitespace_guard.run == 0
    assert cap_matcher.whitespace_guard._history == [(False, False, 0)]
    tx_cap.rollback()
    assert cap_matcher.consumed == [1]

    # P2-2: `draft_suffix_candidates_qwen3` NEVER masks a `draft_tree` exception with WhitespaceGuard drift error!
    sd_exc = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=2, adaptive_gate=False)
    sd_exc.add_session_tokens([10, 11, 12, 13, 14])
    sd_exc.begin_request([10, 11, 12])
    exc_matcher = _CappedZeroCloneMatcher(cap=4)

    def _boom_draft_tree(*a: Any, **kw: Any) -> Any:
        exc_matcher.whitespace_guard.in_string = True
        exc_matcher.whitespace_guard.run = 99
        exc_matcher.whitespace_guard._history.append((True, False, 99))
        raise ValueError("original draft_tree failure")

    monkeypatch.setattr(sd_exc, "draft_tree", _boom_draft_tree)
    with pytest.raises(ValueError, match="original draft_tree failure"):
        draft_suffix_candidates_qwen3(
            sd_exc,
            [10, 11, 12],
            cap_k=3,
            is_moe=False,
            min_match_len=2,
            max_draft_k=7,
            matcher=exc_matcher,
            vocab_size=tok.vocab_size,
        )
    assert exc_matcher.whitespace_guard.in_string is False
    assert exc_matcher.whitespace_guard.run == 0
    assert exc_matcher.whitespace_guard._history == [(False, False, 0)]

    # C. End-to-end `_iter_decode_single` mid-round failure rolls back ephemeral drafter cleanly
    with FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=drafter, warmup=False, prefix_cache_mb=0) as eng:
        orig_ver = q3_engine_mod.verify_draft_sequence_b1

        def _boom_ver(*a: Any, **kw: Any) -> Any:
            raise RuntimeError("mid-round verify error")

        monkeypatch.setattr(q3_engine_mod, "verify_draft_sequence_b1", _boom_ver)
        try:
            with pytest.raises(RuntimeError, match="mid-round verify error"):
                eng.generate("test rollback", max_tokens=12, temperature=0.0, speculative=True, suffix_cascade=True)
            assert eng._ephemeral_suffix_drafter is not None
            assert eng._ephemeral_suffix_drafter.total_tokens_streamed == 0
        finally:
            monkeypatch.setattr(q3_engine_mod, "verify_draft_sequence_b1", orig_ver)

        # D. Post-verify `enqueue_pairs` failure rolls back BOTH `matcher` (state + zero-clone) AND target cache offset!
        schema = {
            "type": "object",
            "properties": {"k": {"type": "string", "minLength": 2, "maxLength": 12}},
            "required": ["k"],
            "additionalProperties": False,
        }
        spies_rb: list[_SpyZeroCloneMatcher] = []
        orig_nm = GrammarHelper.new_matcher

        def _spy_nm_rb(self_gh: GrammarHelper) -> _SpyZeroCloneMatcher:
            m = _SpyZeroCloneMatcher(orig_nm(self_gh))
            spies_rb.append(m)
            return m

        monkeypatch.setattr(GrammarHelper, "new_matcher", _spy_nm_rb)
        j_ref = eng.generate(
            "emit key", json_schema=schema, whitespace_flexible=False, max_tokens=24, temperature=0.0, speculative=False
        )
        sd_rb = eng.get_or_create_session_drafter("post-verify-rb")
        enc_j = tok.encode_chat("emit key", enable_thinking=False)
        sd_rb.add_session_tokens(enc_j[-6:] + list(j_ref.token_ids))
        spies_rb.clear()

        captured_caches: list[Any] = []
        orig_make_cache = model.make_cache

        def _spy_mc(*a: Any, **kw: Any) -> Any:
            c = orig_make_cache(*a, **kw)
            captured_caches.append(c)
            return c

        monkeypatch.setattr(model, "make_cache", _spy_mc)
        pre_fail_kv_off: dict[str, int] = {}
        orig_snap_tc = q3_engine_mod._snapshot_target_cache

        def _spy_snap_tc(c: Any) -> Any:
            snap = orig_snap_tc(c)
            for entry in c:
                if isinstance(entry, GrowingKVCache):
                    pre_fail_kv_off["off"] = int(entry.offset)
            return snap

        monkeypatch.setattr(q3_engine_mod, "_snapshot_target_cache", _spy_snap_tc)
        orig_enq_cls = Qwen3MtpCatchupController.enqueue_pairs

        def _boom_enqueue(self_c: Any, *a: Any, **kw: Any) -> int:
            raise RuntimeError("post-verify catchup boom")

        monkeypatch.setattr(Qwen3MtpCatchupController, "enqueue_pairs", _boom_enqueue)
        try:
            with pytest.raises(RuntimeError, match="post-verify catchup boom"):
                eng.generate(
                    "emit key",
                    json_schema=schema,
                    whitespace_flexible=False,
                    max_tokens=24,
                    temperature=0.0,
                    speculative=True,
                    suffix_cascade=True,
                    session_id="post-verify-rb",
                )
        finally:
            monkeypatch.setattr(Qwen3MtpCatchupController, "enqueue_pairs", orig_enq_cls)
            monkeypatch.setattr(model, "make_cache", orig_make_cache)
            monkeypatch.setattr(q3_engine_mod, "_snapshot_target_cache", orig_snap_tc)

        assert len(spies_rb) == 1
        assert spies_rb[0].deep_copy_calls == 0
        assert spies_rb[0].rollback_calls >= 1
        assert spies_rb[0].is_stopped() is False
        # Verify target KV cache offset was restored to exact pre-round offset!
        assert captured_caches
        kv_after = [int(e.offset) for e in captured_caches[-1] if isinstance(e, GrowingKVCache)]
        assert kv_after and kv_after[-1] == pre_fail_kv_off["off"]
        # Verify matcher still accepts the exact next token expected at the start of the rolled-back round!
        ref_gh = eng._get_grammar_helper(schema, False)
        if len(j_ref.token_ids) > len(ref_gh.upfront_ff) + 1:
            next_tok_after_step0 = int(j_ref.token_ids[len(ref_gh.upfront_ff) + 1])
            assert bool(spies_rb[0].validate_tokens([next_tok_after_step0])) is True


# ---------------------------------------------------------------------------
# 7. Early `GeneratorExit` on Streaming & `_active_stream` Re-Entrancy Guards
# ---------------------------------------------------------------------------


def test_early_stream_generator_exit_never_rolls_back_and_reentrancy_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`yield` outside per-round `try ... except BaseException` ensures `GeneratorExit` never rolls back committed state."""
    tok = _make_byte_tokenizer(tmp_path)
    body = "ab" * 20
    body_ids = list(tok.encode(body, add_special_tokens=False))
    target = _ScriptedCascadeTargetModel(tok.vocab_size, tok.eos_token_id, body_ids + [tok.eos_token_id], hidden_size=4096)
    mtp_stub = _ScriptedMtpDrafter(lambda _pos, tid: body_ids[0])

    restore_calls = 0
    orig_restore = q3_engine_mod._restore_target_cache

    def _spy_restore(*a: Any, **kw: Any) -> Any:
        nonlocal restore_calls
        restore_calls += 1
        return orig_restore(*a, **kw)

    monkeypatch.setattr(q3_engine_mod, "_restore_target_cache", _spy_restore)

    with FastQwen3Engine(model=target, tokenizer=tok, mtp_drafter=mtp_stub, warmup=False, prefix_cache_mb=0) as eng:
        # 1. Unconstrained streaming early close (`GeneratorExit`)
        gen = eng.generate_stream(body, max_tokens=40, temperature=0.0, speculative=True, suffix_cascade=True)
        c0_toks, c0_item = next(gen)
        c1_toks, c1_item = next(gen)
        assert c0_toks and c0_item is None
        assert c1_toks and c1_item is None
        assert eng._active_stream is True

        # Active stream MUST fail closed on same-thread re-entrant entrypoints WITHOUT mutating `_grammar_cache`!
        gram_cache_len_before = len(eng._grammar_cache)
        reentrant_schema = {
            "type": "object",
            "properties": {"reentrant_only_key": {"type": "integer"}},
            "required": ["reentrant_only_key"],
            "additionalProperties": False,
        }
        g2 = eng.generate_stream("other", json_schema=reentrant_schema, max_tokens=4, speculative=True)
        with pytest.raises(RuntimeError, match="re-entrant"):
            next(g2)
        with pytest.raises(RuntimeError, match="generate_stream is active"):
            eng.generate("other", json_schema=reentrant_schema, max_tokens=4, speculative=True)
        with pytest.raises(RuntimeError, match="generate_stream is active"):
            eng.generate_batch(["other"], json_schema=reentrant_schema, max_tokens=4, speculative=True)
        with pytest.raises(RuntimeError, match="generate_stream is active"):
            eng.generate_batch([], max_tokens=4)
        with pytest.raises(RuntimeError, match="generate_stream is active"):
            eng.get_grammar(reentrant_schema)
        with pytest.raises(RuntimeError, match="generate_stream is active"):
            eng.get_or_create_session_drafter("reentrant-sid")
        with pytest.raises(RuntimeError, match="generate_stream is active"):
            eng.clear_session_drafters()
        with pytest.raises(RuntimeError, match="generate_stream is active"):
            eng.first_token_logits([])
        with pytest.raises(RuntimeError, match="generate_stream is active"):
            eng.first_token_logits(["other"])
        with pytest.raises(RuntimeError, match="generate_stream is active"):
            eng.close()
        assert len(eng._grammar_cache) == gram_cache_len_before

        gen.close()
        assert eng._active_stream is False
        assert restore_calls == 0  # GeneratorExit NEVER rolled back committed state!
        assert eng._ephemeral_suffix_drafter is not None
        assert eng._ephemeral_suffix_drafter.total_tokens_streamed == 0  # wiped cleanly in finally

        # 2. Persistent session_id early close retains committed prefix without rollback
        gen_s = eng.generate_stream(
            body, max_tokens=40, temperature=0.0, speculative=True, suffix_cascade=True, session_id="stream-keep"
        )
        _ = next(gen_s)
        _ = next(gen_s)
        gen_s.close()
        assert restore_calls == 0
        assert eng._active_stream is False
        assert eng.get_or_create_session_drafter("stream-keep").total_tokens_streamed > 0

        # 3. Constrained JSON streaming early close -> zero rollback on GeneratorExit
        schema = {
            "type": "object",
            "properties": {"a": {"type": "string", "minLength": 4, "maxLength": 12}, "b": {"type": "integer", "enum": [1, 2]}},
            "required": ["a", "b"],
            "additionalProperties": False,
        }
        target_j = list(tok.encode('{"a":"ababab","b":2}', add_special_tokens=False))
        gh = eng._get_grammar_helper(schema, False)
        target.schedule = target_j[len(gh.upfront_ff) :] + [tok.eos_token_id]
        gen_j = eng.generate_stream(
            "emit json",
            json_schema=schema,
            whitespace_flexible=False,
            max_tokens=32,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
        )
        _ = next(gen_j)
        _ = next(gen_j)
        gen_j.close()
        assert restore_calls == 0
        assert eng._active_stream is False


# ---------------------------------------------------------------------------
# 8. `breaker_handoff` Guard: EOS / Stop / Loop / Invalid Logits Never Resurrect
# ---------------------------------------------------------------------------


def test_breaker_handoff_eos_invalid_logits_loop_and_short_max_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Post-breaker EOS / invalid_logits / loop exit NEVER resurrect tokens; cold tail hands off cleanly."""
    tok = _make_byte_tokenizer(tmp_path)
    safe = [t for t in range(40, 120) if t not in tok.stop_token_ids]
    anchor_prefix = safe[0:4]
    ver_span = safe[4:12]
    miss1, miss2 = safe[30], safe[31]

    # A. Suffix hits (`ver_span`), then 1 MTP miss trips breaker (`consec_suffix_misses==1 < 4` so stays in loop),
    #    then NEXT k0 step hits EOS while max_tokens still has plenty of room -> MUST NOT resurrect safe[35..37]!
    eos_schedule = ver_span + [miss1, miss2, tok.eos_token_id, safe[35], safe[36], safe[37]]
    fast_trip = MtpCircuitBreakerConfig(
        min_rounds=1, window_size=1, min_tokens_per_round=10.0, max_zero_accept_streak=1
    )
    target = _ScriptedCascadeTargetModel(tok.vocab_size, tok.eos_token_id, eos_schedule, hidden_size=4096)
    mtp_bad = _ScriptedMtpDrafter(lambda _pos, _tid: safe[70], breaker_cfg=fast_trip)
    prompt_str = tok.decode(anchor_prefix + ver_span + anchor_prefix, skip_special_tokens=False)

    with FastQwen3Engine(model=target, tokenizer=tok, mtp_drafter=mtp_bad, warmup=False, prefix_cache_mb=0) as eng:
        base = eng.generate_batch([prompt_str], max_tokens=64, temperature=0.0, speculative=False)
        assert base.items[0].token_ids == ver_span + [miss1, miss2]
        assert base.items[0].finish_reason == "stop"

        sd = eng.get_or_create_session_drafter("eos-guard")
        enc_p = tok.encode_chat(prompt_str, enable_thinking=False)
        sd.add_session_tokens(enc_p[-6:] + ver_span)

        # Auto mode (`speculative=None`) enables MtpCircuitBreaker!
        res = eng.generate_batch(
            [prompt_str],
            max_tokens=64,
            temperature=0.0,
            speculative=None,
            suffix_cascade=True,
            session_id="eos-guard",
        )
        assert res.items[0].token_ids == base.items[0].token_ids
        assert res.items[0].finish_reason == "stop"
        assert res.stats["suffix_rounds"] >= 1
        assert res.stats["circuit_breaker_tripped"] is True
        assert res.stats["breaker_handoff"] is False  # EOS terminated cleanly without entering breaker_handoff!

        # B. `invalid_logits` (NaN -> -1) right after breaker trip MUST NOT resurrect tokens!
        target_nan = _ScriptedCascadeTargetModel(
            tok.vocab_size,
            tok.eos_token_id,
            ver_span + [miss1, miss2, safe[35], safe[36]],
            hidden_size=4096,
            invalid_at_gen_idx=len(ver_span) + 2,
        )
        with FastQwen3Engine(model=target_nan, tokenizer=tok, mtp_drafter=mtp_bad, warmup=False, prefix_cache_mb=0) as eng_nan:
            sd_n = eng_nan.get_or_create_session_drafter("nan-guard")
            sd_n.add_session_tokens(enc_p[-6:] + ver_span)
            res_nan = eng_nan.generate_batch(
                [prompt_str], max_tokens=64, temperature=0.0, speculative=None, suffix_cascade=True, session_id="nan-guard"
            )
            assert res_nan.items[0].token_ids == ver_span + [miss1, miss2]
            assert res_nan.stats["breaker_handoff"] is False

        # C1. Dense cold-intro breaker trip (`suffix_verify_calls == 0` at trip) followed by verbatim body:
        #     `SessionSuffixTree` MUST stay active (dropping `min_match_len` to 2), NOT abandon via `breaker_handoff`!
        cold_intro = [safe[40 + i] for i in range(6)]
        verbatim_body = safe[4:16]
        target.schedule = cold_intro + verbatim_body + [tok.eos_token_id]
        base_ci = eng.generate_batch([prompt_str], max_tokens=64, temperature=0.0, speculative=False)
        sd_ci = eng.get_or_create_session_drafter("cold-intro-body")
        # Seed ONLY the verbatim body (NOT cold_intro) so suffix_verify_calls == 0 when MTP trips on cold_intro!
        sd_ci.add_session_tokens([cold_intro[-2], cold_intro[-1]] + verbatim_body)
        res_ci = eng.generate_batch(
            [prompt_str],
            max_tokens=64,
            temperature=0.0,
            speculative=None,
            suffix_cascade=True,
            session_id="cold-intro-body",
        )
        assert res_ci.items[0].token_ids == base_ci.items[0].token_ids
        assert res_ci.stats["circuit_breaker_tripped"] is True
        assert res_ci.stats["breaker_handoff"] is False
        assert res_ci.stats["speculative_backend"] == "session_suffix_linear_fallback"
        assert res_ci.stats["suffix_rounds"] >= 1
        assert res_ci.stats["suffix_accepted"] >= 4

        # C2. Dense without suffix (`suffix_cascade=False`) -> clean `breaker_handoff=True`, backend stays `"mtp"`!
        cold_tail = [safe[40 + i] for i in range(14)]
        target.schedule = ver_span + cold_tail + [tok.eos_token_id]
        base2 = eng.generate_batch([prompt_str], max_tokens=64, temperature=0.0, speculative=False)
        res2 = eng.generate_batch(
            [prompt_str],
            max_tokens=64,
            temperature=0.0,
            speculative=None,
            suffix_cascade=False,
        )
        assert res2.items[0].token_ids == base2.items[0].token_ids
        assert res2.stats["circuit_breaker_tripped"] is True
        assert res2.stats["breaker_handoff"] is True
        assert res2.stats["speculative_backend"] == "mtp"

        # C3. MoE post-breaker guard (`is_moe=True`): even after `suffix_verify_calls >= 1`, once MTP trips,
        #     standalone `SessionSuffixTree` MUST disable (`use_spec=False`, `breaker_handoff=True`) and NEVER
        #     report `"session_suffix_linear_fallback"` or run post-breaker suffix drafts on MoE!
        moe_sched = ver_span + [miss1, miss2] + ver_span + [tok.eos_token_id]
        moe_t = _ScriptedCascadeTargetModel(
            tok.vocab_size, tok.eos_token_id, moe_sched, hidden_size=4096, is_moe=True, num_experts=128
        )
        orig_should_spec = q3_engine_mod.should_use_speculative_qwen
        monkeypatch.setattr(
            q3_engine_mod,
            "should_use_speculative_qwen",
            lambda b, temp, **kw: orig_should_spec(b, temp, **{**kw, "is_moe": False}),
        )
        try:
            with FastQwen3Engine(model=moe_t, tokenizer=tok, mtp_drafter=mtp_bad, warmup=False, prefix_cache_mb=0) as eng_moe_cb:
                base_moe = eng_moe_cb.generate_batch([prompt_str], max_tokens=64, temperature=0.0, speculative=False)
                sd_m = eng_moe_cb.get_or_create_session_drafter("moe-cb")
                sd_m.add_session_tokens(enc_p[-6:] + ver_span)
                sd_m.add_session_tokens([miss1, miss2] + ver_span)
                res_moe = eng_moe_cb.generate_batch(
                    [prompt_str],
                    max_tokens=64,
                    temperature=0.0,
                    speculative=None,
                    suffix_cascade=True,
                    session_id="moe-cb",
                )
                assert res_moe.items[0].token_ids == base_moe.items[0].token_ids
                assert res_moe.stats["suffix_rounds"] >= 1  # Hit before MTP tripped
                assert res_moe.stats["circuit_breaker_tripped"] is True
                assert res_moe.stats["breaker_handoff"] is True
                assert res_moe.stats["speculative_backend"] == "suffix_mtp_cascade"  # Never linear fallback on MoE!
                # Suffix rounds occurred ONLY on first ver_span (before MTP tripped), never on second ver_span!
                assert res_moe.stats["suffix_accepted"] <= len(ver_span)
        finally:
            monkeypatch.setattr(q3_engine_mod, "should_use_speculative_qwen", orig_should_spec)

        # D. Short `max_tokens in (0, 1, 2)` and mid-draft EOS parity
        target.schedule = ver_span + [tok.eos_token_id]
        for mt in (0, 1, 2):
            r_off = eng.generate_batch([prompt_str], max_tokens=mt, temperature=0.0, speculative=False)
            r_on = eng.generate_batch([prompt_str], max_tokens=mt, temperature=0.0, speculative=True, suffix_cascade=True)
            assert r_on.items[0].token_ids == r_off.items[0].token_ids
            assert r_on.items[0].finish_reason == r_off.items[0].finish_reason

        # E. Catastrophic token loop termination (period <= 8, real loop firing at 32 < 96!)
        #    MUST match `speculative=False` token-for-token even across multi-token suffix/MTP rounds!
        loop_unit = [safe[60], safe[61]]  # period=2 <= 8 -> fires detect_catastrophic_token_loop at len=32!
        loop_sched = loop_unit * 30 + [tok.eos_token_id]
        target_loop = _ScriptedCascadeTargetModel(tok.vocab_size, tok.eos_token_id, loop_sched, hidden_size=4096)
        mtp_loop = _ScriptedMtpDrafter(
            lambda _pos, tid: loop_unit[1] if tid == loop_unit[0] else loop_unit[0],
            breaker_cfg=fast_trip,
        )
        with FastQwen3Engine(model=target_loop, tokenizer=tok, mtp_drafter=mtp_loop, warmup=False, prefix_cache_mb=0) as eng_l:
            base_l = eng_l.generate_batch(["start"], max_tokens=96, temperature=0.0, speculative=False)
            assert len(base_l.items[0].token_ids) == 32
            assert base_l.items[0].finish_reason == "length"

            # E1. Active suffix+MTP cascade firing multi-token drafts right across the 32-token loop boundary!
            sd_l = eng_l.get_or_create_session_drafter("loop-parity")
            sd_l.add_session_tokens(loop_unit * 20)
            casc_l = eng_l.generate_batch(
                ["start"], max_tokens=96, temperature=0.0, speculative=True, suffix_cascade=True, session_id="loop-parity"
            )
            assert casc_l.items[0].token_ids == base_l.items[0].token_ids
            assert len(casc_l.items[0].token_ids) == 32
            assert casc_l.items[0].finish_reason == "length"
            assert casc_l.stats["suffix_rounds"] >= 1

            # E2. Post-breaker auto mode with bad MTP drafter also stops at exact token 32 (never resurrects)!
            eng_l.mtp_drafter = mtp_bad
            auto_l = eng_l.generate_batch(["start"], max_tokens=96, temperature=0.0, speculative=None, suffix_cascade=True)
            assert auto_l.items[0].token_ids == base_l.items[0].token_ids
            assert len(auto_l.items[0].token_ids) == 32
            assert auto_l.items[0].finish_reason == "length"


# ---------------------------------------------------------------------------
# 9. VLM Vision/Pad Token Sanitization (No Vision Drafting or Cross-Span Bridging)
# ---------------------------------------------------------------------------


def test_vlm_vision_token_sanitization_no_drafting_or_bridging(tmp_path: Path) -> None:
    """256+ vision pad tokens collapse to 1 `-1` sentinel; never indexed, drafted, or bridged across spans."""
    tok = _make_byte_tokenizer(tmp_path, include_vision_specials=True)
    bt = tok.backend_tokenizer
    vis_start = int(bt.token_to_id("<|vision_start|>"))
    vis_end = int(bt.token_to_id("<|vision_end|>"))
    img_pad = int(bt.token_to_id("<|image_pad|>"))

    excluded = resolve_qwen3_vision_excluded_ids(tok)
    assert QWEN3_VISION_TOKEN_IDS.issubset(excluded)
    assert {vis_start, vis_end, img_pad}.issubset(excluded)

    # A. Direct sanitization & no cross-span bridging test
    raw_prompt = [10, 11, 12, vis_start] + [img_pad] * 256 + [vis_end, 20, 21, 22]
    san = sanitize_suffix_tokens(raw_prompt, excluded)
    assert san == [10, 11, 12, -1, 20, 21, 22]

    sd = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=2, adaptive_gate=False)
    sd.begin_request(san)
    assert sd.total_tokens_streamed < 32  # 258 vision tokens collapsed into 1 sentinel!
    ring_vals = set(sd._ring)
    assert img_pad not in ring_vals and vis_start not in ring_vals and vis_end not in ring_vals
    # Query ending at [10, 11, 12] MUST NOT bridge across `-1` to draft 20!
    drafted = draft_suffix_candidates_qwen3(
        sd,
        [10, 11, 12],
        cap_k=4,
        is_moe=False,
        min_match_len=2,
        max_draft_k=7,
        stop_ids=excluded,
        vocab_size=tok.vocab_size,
    )
    assert drafted == []

    # B. End-to-end multimodal `_decode_single(..., inputs_embeds=...)` with 256 `<|image_pad|>` tokens
    body_text = "invoice_total=4200 " * 3
    body_ids = list(tok.encode(body_text, add_special_tokens=False))
    mm_prompt_ids = [10, 11, vis_start] + [img_pad] * 256 + [vis_end] + body_ids
    mm_embeds = mx.zeros((1, len(mm_prompt_ids), 16), dtype=mx.bfloat16)

    target = _ScriptedCascadeTargetModel(tok.vocab_size, tok.eos_token_id, body_ids + [tok.eos_token_id], hidden_size=4096)
    mtp_stub = _ScriptedMtpDrafter(lambda _pos, tid: body_ids[0])
    with FastQwen3Engine(model=target, tokenizer=tok, mtp_drafter=mtp_stub, warmup=False, prefix_cache_mb=0) as eng:
        base = eng._decode_single(
            mm_prompt_ids,
            prefix_snap=None,
            suffix_ids=[],
            gram=None,
            schema_obj=None,
            max_tokens=64,
            temperature=0.0,
            thinking_budget=0,
            speculative=False,
            collect_telemetry=False,
            inputs_embeds=mm_embeds,
        )
        sd_vlm = eng.get_or_create_session_drafter("vlm-256")
        stats_box: dict[str, Any] = {}
        casc = eng._decode_single(
            mm_prompt_ids,
            prefix_snap=None,
            suffix_ids=[],
            gram=None,
            schema_obj=None,
            max_tokens=64,
            temperature=0.0,
            thinking_budget=0,
            speculative=True,
            collect_telemetry=False,
            inputs_embeds=mm_embeds,
            session_id="vlm-256",
            suffix_cascade=True,
            spec_stats=stats_box,
        )
        assert _sha256_ids(casc.token_ids) == _sha256_ids(base.token_ids)
        assert stats_box["suffix_rounds"] >= 1
        assert sd_vlm.total_tokens_streamed < 160  # 258 vision tokens collapsed to 1 sentinel!
        assert img_pad not in set(sd_vlm._ring)
        assert vis_start not in set(sd_vlm._ring)
        assert vis_end not in set(sd_vlm._ring)


# ---------------------------------------------------------------------------
# 10. Thread-Safe Session LRU, Engine Precedence & Fail-Closed Validation
# ---------------------------------------------------------------------------


def test_session_lru_thread_safety_precedence_and_bool_rejection(tmp_path: Path) -> None:
    """Thread-safe bounded LRU, engine `suffix_cascade=False` precedence, and bool/`np.bool_` rejection."""
    tok = _make_byte_tokenizer(tmp_path)
    target = _ScriptedCascadeTargetModel(tok.vocab_size, tok.eos_token_id, [10, 11, tok.eos_token_id], hidden_size=4096)
    mtp_stub = _ScriptedMtpDrafter(lambda _pos, _tid: 10)

    # A. Reject bool / np.bool_ / out-of-range / invalid strings on FastQwen3Engine.__init__
    for bad_bool in (True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError, match="session_drafter_max_bytes"):
            FastQwen3Engine(model=target, tokenizer=tok, warmup=False, prefix_cache_mb=0, session_drafter_max_bytes=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_drafter_sessions"):
            FastQwen3Engine(model=target, tokenizer=tok, warmup=False, prefix_cache_mb=0, max_drafter_sessions=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bool"):
            Qwen3MtpCatchupController(mtp_stub, target, mtp_stub.make_cache(), max_pending=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bool"):
            Qwen3MtpCatchupController(mtp_stub, target, mtp_stub.make_cache(), rope_offset_delta=bad_bool)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="suffix_cascade"):
        FastQwen3Engine(model=target, tokenizer=tok, warmup=False, prefix_cache_mb=0, suffix_cascade="bogus")
    with pytest.raises(ValueError, match="suffix_cascade"):
        FastQwen3Engine(model=target, tokenizer=tok, warmup=False, prefix_cache_mb=0, suffix_cascade=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="session_drafter_max_bytes"):
        FastQwen3Engine(model=target, tokenizer=tok, warmup=False, prefix_cache_mb=0, session_drafter_max_bytes=5 * 1024 * 1024)

    # B. Engine `suffix_cascade=False` precedence over `session_id` (only explicit True overrides)
    with FastQwen3Engine(
        model=target,
        tokenizer=tok,
        mtp_drafter=mtp_stub,
        warmup=False,
        prefix_cache_mb=0,
        suffix_cascade=False,
        max_drafter_sessions=3,
        session_drafter_max_bytes=256 * 1024,
    ) as eng_off:
        d_none, keep_none = eng_off._resolve_cascade_drafter(session_id="s-off")
        assert d_none is None and keep_none is False
        d_on, keep_on = eng_off._resolve_cascade_drafter(suffix_cascade=True, session_id="s-off")
        assert d_on is not None and keep_on is True

        # Fail-closed validation on empty prompts, thinking mode, bool kwargs, and out-of-range caps
        with pytest.raises(ValueError, match="suffix_cascade"):
            eng_off.generate_batch([], suffix_cascade="invalid")
        with pytest.raises(ValueError, match="suffix_cascade"):
            eng_off.generate("hi", enable_thinking=True, suffix_cascade="invalid")
        with pytest.raises(ValueError, match="suffix_cascade"):
            next(eng_off.generate_stream("hi", suffix_cascade="invalid"))

        for bad_kw in (
            {"max_tokens": True},
            {"max_tokens": np.bool_(True)},
            {"suffix_max_draft_k": True},
            {"suffix_max_draft_k": np.bool_(True)},
            {"suffix_max_draft_k": DENSE_SUFFIX_MAX_DRAFT_K + 1},
            {"suffix_min_match_len": True},
            {"suffix_min_match_len": np.bool_(True)},
            {"suffix_min_match_len": 1},
            {"cascade_hysteresis_k0": True},
            {"cascade_hysteresis_k0": np.bool_(True)},
            {"cascade_hysteresis_k0": 0},
            {"max_pending_catchup": True},
            {"max_pending_catchup": np.bool_(True)},
            {"max_pending_catchup": 0},
        ):
            with pytest.raises(ValueError):
                eng_off.generate("hi", speculative=True, suffix_cascade=True, **bad_kw)  # type: ignore[arg-type]

        # MoE rejects suffix_max_draft_k=4 (> MOE_SUFFIX_MAX_DRAFT_K == 3)
        moe_t = _ScriptedCascadeTargetModel(tok.vocab_size, tok.eos_token_id, [10, tok.eos_token_id], is_moe=True, num_experts=16)
        with FastQwen3Engine(model=moe_t, tokenizer=tok, mtp_drafter=mtp_stub, warmup=False, prefix_cache_mb=0) as eng_moe:
            with pytest.raises(ValueError, match="suffix_max_draft_k"):
                eng_moe.generate("hi", speculative=True, suffix_cascade=True, suffix_max_draft_k=4)

        # C. Multi-threaded bounded session LRU stress test (zero races, strict <= max_drafter_sessions cap)
        errors: list[BaseException] = []

        def _worker(tid_idx: int) -> None:
            try:
                for step in range(40):
                    sid = f"t{(tid_idx + step) % 6}"
                    sd_i = eng_off.get_or_create_session_drafter(sid)
                    assert sd_i.memory_bytes() <= 256 * 1024
                    if step % 15 == 0:
                        eng_off.clear_session_drafters(sid)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        assert len(eng_off._session_drafters) <= 3


# ---------------------------------------------------------------------------
# 11. P2-3 Polish: Early `upfront_ff` Clears `last_spec_stats` & Exact Prompt-Tail Seed
# ---------------------------------------------------------------------------


def test_upfront_ff_early_return_clears_last_spec_stats_and_exact_prompt_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Early `upfront_ff` return resets `last_spec_stats=None`; `mtp_exact_catchup=True` seeds with `exact_verify=True`."""
    tok = _make_byte_tokenizer(tmp_path)
    cfg = _make_hybrid_cfg(vocab_size=tok.vocab_size, hidden_size=128, intermediate_size=256, head_dim=64, tie=True)
    w = _make_synthetic_weights(cfg, seed=107, include_mtp=True)
    model = FastQwen3Model(cfg, w)
    drafter = Qwen3MtpDrafter(cfg, w, norm_add_one=False)

    seed_exact_flags: list[tuple[int, bool]] = []
    orig_mtp_fh = drafter.forward_hidden

    def _spy_mtp_fh(next_ids: mx.array, *a: Any, **kw: Any) -> mx.array:
        seed_exact_flags.append((int(next_ids.shape[1]), bool(kw.get("exact_verify", False))))
        return orig_mtp_fh(next_ids, *a, **kw)

    monkeypatch.setattr(drafter, "forward_hidden", _spy_mtp_fh)

    with FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=drafter, warmup=False, prefix_cache_mb=0) as eng:
        # 1. `mtp_exact_catchup=True` forwards `exact_verify=True` to the initial multi-token prompt-tail MTP seed!
        _ = eng.generate(
            "seed prompt tokens here",
            max_tokens=6,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            mtp_exact_catchup=True,
        )
        assert eng.last_spec_stats is not None
        prompt_seed_calls = [ev for s, ev in seed_exact_flags if s > 1]
        assert prompt_seed_calls and prompt_seed_calls[0] is True

        # 2. Early `upfront_ff` return (`len(folded_ff) >= max_tokens`) MUST clear stale `last_spec_stats`!
        schema = {
            "type": "object",
            "properties": {"fixed_prefix_key": {"type": "string"}},
            "required": ["fixed_prefix_key"],
            "additionalProperties": False,
        }
        r_early = eng.generate(
            "emit json",
            json_schema=schema,
            whitespace_flexible=False,
            max_tokens=1,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
        )
        assert len(r_early.token_ids) == 1
        assert eng.last_spec_stats is None


# ---------------------------------------------------------------------------
# 12. Round-2 Hardening: Zero-Ref Donation, Guard History, Matcher Fail-Closed,
#     Grammar Cache Concurrency, No Phantom Transitions, & Padded lm_head
# ---------------------------------------------------------------------------


def _contains_mx_array(obj: Any) -> bool:
    if isinstance(obj, mx.array):
        return True
    if isinstance(obj, (tuple, list)):
        return any(_contains_mx_array(x) for x in obj)
    return False


def test_p0_kv_snapshot_zero_array_refs_and_quantized_forward_restore_fails_closed() -> None:
    """P0-1 + P2-1: default KV snapshot holds ZERO `mx.array` refs (preserves MLX donation); qcache forward restore fails."""
    cfg = _make_hybrid_cfg(vocab_size=128, hidden_size=128, intermediate_size=256, head_dim=64, tie=True)
    w = _make_synthetic_weights(cfg, seed=131, include_mtp=True)
    model = FastQwen3Model(cfg, w)
    drafter = Qwen3MtpDrafter(cfg, w, norm_add_one=False)

    cache = model.make_cache(kv_step=64)
    _ = model.forward_hidden(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache)
    kv = cache[1]
    assert isinstance(kv, GrowingKVCache) and kv.keys is not None and kv.values is not None
    mx.eval(kv.keys, kv.values)

    # 1. Default `_snapshot_kv_cache(..., copy_buffers=False)` & `_snapshot_target_cache` hold ZERO `mx.array` refs!
    rc_k_before = sys.getrefcount(kv.keys)
    rc_v_before = sys.getrefcount(kv.values)
    kv_snap = _snapshot_kv_cache(kv)
    tgt_snap = _snapshot_target_cache(cache)
    rc_k_after = sys.getrefcount(kv.keys)
    rc_v_after = sys.getrefcount(kv.values)
    assert kv_snap[0] == "growing_off"
    assert not _contains_mx_array(kv_snap)
    kv_entries = [st for kind, st in tgt_snap if kind == "kv"]
    assert kv_entries and all(not _contains_mx_array(st) for st in kv_entries)
    assert rc_k_after == rc_k_before
    assert rc_v_after == rc_v_before

    # 2. `Qwen3MtpCatchupController.snapshot()` holds ZERO `mx.array` refs when `overflowed=False` (normal append-only)
    mtp_c = drafter.make_cache(kv_step=64)
    _ = drafter.forward_hidden(
        mx.array([[1, 2]], dtype=mx.int32),
        mx.zeros((1, 2, cfg.hidden_size), dtype=mx.bfloat16),
        model,
        mtp_c,
    )
    mx.eval(mtp_c.keys, mtp_c.values)
    ctrl = Qwen3MtpCatchupController(drafter, model, mtp_c, max_pending=8)
    rc_mk_before = sys.getrefcount(mtp_c.keys)
    s_norm = ctrl.snapshot()
    rc_mk_after = sys.getrefcount(mtp_c.keys)
    assert s_norm[0][0] == "growing_off"
    assert not _contains_mx_array(s_norm[0])
    assert rc_mk_after == rc_mk_before

    # 3. Destructive `overflowed=True` / `copy_buffers=True` captures independent COW buffer views!
    ctrl.tracker.overflowed = True
    s_ovf = ctrl.snapshot()
    assert s_ovf[0][0] == "growing_buf"
    assert _contains_mx_array(s_ovf[0])

    # 4. P2-1: quantized `GrowingKVCache` rejects `copy_buffers=True` when non-empty AND forward restore fails closed!
    q_kv = GrowingKVCache(step=64, kv_i8="q8")
    q_k = mx.zeros((1, 2, 4, 64), dtype=mx.bfloat16)
    q_v = mx.zeros((1, 2, 4, 64), dtype=mx.bfloat16)
    _ = q_kv.update_and_fetch(q_k, q_v)
    assert q_kv.offset == 4
    with pytest.raises(RuntimeError, match="copy_buffers=True snapshot is unsupported"):
        _snapshot_kv_cache(q_kv, copy_buffers=True)
    q_off_snap = _snapshot_kv_cache(q_kv, copy_buffers=False)
    q_kv.rewind_to(1)
    assert q_kv.offset == 1
    with pytest.raises(RuntimeError, match="quantized GrowingKVCache forward"):
        _restore_kv_cache(q_kv, ("growing_buf", 4, 4, None, None, None, None, None, None))
    with pytest.raises(RuntimeError, match="offset-only GrowingKVCache snapshot forward"):
        _restore_kv_cache(q_kv, q_off_snap)


def test_p1_2_whitespace_guard_history_preserved_across_260_mtp_filter_probes(tmp_path: Path) -> None:
    """P1-2: `_preserve_whitespace_guard` preserves full 256-entry `_history` across 270 non-empty MTP filter probes."""
    tok = _make_byte_tokenizer(tmp_path)
    schema = {
        "type": "object",
        "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 400}},
        "required": ["text"],
        "additionalProperties": False,
    }
    gh = GrammarHelper(
        tok,
        schema,
        new_to_old=np.arange(tok.vocab_size, dtype=np.int32),
        whitespace_flexible=True,
    )
    ws_prof = get_whitespace_profile(gh.ltok)

    # `GrammarHelper.new_matcher()` ALREADY consumes `gh.upfront_ff`; advance into string with >= 260 valid tokens!
    full_prefix_ids = list(tok.encode('{"text":"' + ("a" * 260), add_special_tokens=False))
    upfront = list(gh.upfront_ff)
    assert full_prefix_ids[: len(upfront)] == upfront
    rem_prefix = full_prefix_ids[len(upfront) :]
    assert len(rem_prefix) >= 260

    guard = WhitespaceGuard(limit=16, profile=ws_prof)
    matcher = WhitespaceGuardedMatcher(gh.new_matcher(), guard)
    assert matcher.consume_tokens(rem_prefix) is True
    assert matcher.is_stopped() is False
    assert len(guard._history) == WhitespaceGuard._HISTORY_LIMIT == 256
    pre_hist = list(guard._history)
    pre_live = (guard.in_string, guard.escaped, guard.run)

    # 1. Protected: 270 probes return non-empty drafts AND preserve exact 256-entry `_history` + live state!
    probe_ids = list(tok.encode("bbbb", add_special_tokens=False))
    for _ in range(270):
        with _preserve_whitespace_guard(matcher):
            filtered = filter_drafts_with_grammar(
                probe_ids,
                matcher,
                tok.stop_token_ids,
                json_gram=gh,
                vocab_size=tok.vocab_size,
                new_to_old=np.arange(tok.vocab_size, dtype=np.int32),
            )
        assert len(filtered) >= 1
    assert matcher.is_stopped() is False
    assert len(guard._history) == 256
    assert list(guard._history) == pre_hist
    assert (guard.in_string, guard.escaped, guard.run) == pre_live

    # 2. Negative control: WITHOUT `_preserve_whitespace_guard`, `filter_drafts_with_grammar` erodes `_history < 256`!
    guard_u = WhitespaceGuard(limit=16, profile=ws_prof)
    matcher_u = WhitespaceGuardedMatcher(gh.new_matcher(), guard_u)
    assert matcher_u.consume_tokens(rem_prefix) is True
    assert matcher_u.is_stopped() is False
    assert len(guard_u._history) == 256
    filtered_u = filter_drafts_with_grammar(
        probe_ids,
        matcher_u,
        tok.stop_token_ids,
        json_gram=gh,
        vocab_size=tok.vocab_size,
        new_to_old=np.arange(tok.vocab_size, dtype=np.int32),
    )
    assert len(filtered_u) >= 1
    assert len(guard_u._history) < 256


def test_p1_1_matcher_round_tx_attack_b2_forced_ff_and_non_poisoning_reject(tmp_path: Path) -> None:
    """P1-1: `_MatcherRoundTx` commits guard-blocked forced FF (Attack B2) without poisoning `LLMatcher` on invalid tokens."""
    import llguidance

    tok = _make_byte_tokenizer(tmp_path)
    gh = GrammarHelper(
        tok,
        {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
        new_to_old=np.arange(tok.vocab_size, dtype=np.int32),
        whitespace_flexible=True,
    )
    ws_prof = get_whitespace_profile(gh.ltok)
    # Attack B2 grammar: forces 3 literal leading spaces ("   ") exceeding `WhitespaceGuard(limit=2)` before `"ok"`!
    lark_ws3 = llguidance.grammar_from("lark", 'start: "   " "ok"')

    # A. Attack B2 forced whitespace FF (`"   "`) > `limit=2`: `try_consume_tokens` blocks it,
    #    but `_MatcherRoundTx` verifies base `LLMatcher` accepts it and commits cleanly!
    guard_b2 = WhitespaceGuard(limit=2, profile=ws_prof)
    m_b2 = WhitespaceGuardedMatcher(llguidance.LLMatcher(gh.ltok, lark_ws3), guard_b2)
    ff_ws3 = list(m_b2.compute_ff_tokens())
    ws3_ids = list(tok.encode("   ", add_special_tokens=False))
    assert ff_ws3[: len(ws3_ids)] == ws3_ids
    # Confirm raw `try_consume_tokens` actually blocks the 3rd space under `limit=2`!
    n_raw = int(m_b2.try_consume_tokens(ws3_ids))
    assert n_raw < len(ws3_ids)
    if n_raw > 0:
        assert m_b2.rollback(n_raw) is not False

    tx_b2 = _MatcherRoundTx(m_b2)
    tx_b2.consume_tokens(ws3_ids)
    assert m_b2.is_stopped() is False
    ok_ids = list(tok.encode("ok", add_special_tokens=False))
    assert bool(m_b2.validate_tokens(ok_ids)) is True
    # Rollback cleanly restores pre-round state (past `"   "` undone!)
    tx_b2.rollback()
    assert m_b2.is_stopped() is False
    assert guard_b2.run == 0
    assert list(m_b2.compute_ff_tokens())[: len(ws3_ids)] == ws3_ids

    # Re-commit cleanly for positive commit verification
    tx_b2_commit = _MatcherRoundTx(m_b2)
    tx_b2_commit.consume_tokens(ff_ws3)
    committed_m = tx_b2_commit.commit()
    assert committed_m is m_b2
    assert committed_m.is_accepting() is True

    # B. Genuine inner-grammar rejection (`"z"`): raises RuntimeError, leaves `LLMatcher` UNPOISONED,
    #    and `rollback()` restores prior committed valid token cleanly!
    guard_rej = WhitespaceGuard(limit=2, profile=ws_prof)
    m_rej = WhitespaceGuardedMatcher(llguidance.LLMatcher(gh.ltok, lark_ws3), guard_rej)
    bad_z = int(tok.encode("z", add_special_tokens=False)[0])
    tx_rej = _MatcherRoundTx(m_rej)
    tx_rej.consume_token(ws3_ids[0])  # Valid 1st space
    with pytest.raises(RuntimeError, match="failed to consume token"):
        tx_rej.consume_token(bad_z)  # Genuine inner-grammar rejection!
    assert m_rej.is_stopped() is False  # `LLMatcher` NOT poisoned!
    tx_rej.rollback()
    assert m_rej.is_stopped() is False
    assert guard_rej.run == 0
    assert list(m_rej.compute_ff_tokens())[: len(ws3_ids)] == ws3_ids


def test_p1_3_matcher_round_tx_reject_and_cap_overrun_fail_closed() -> None:
    """P1-3: `_MatcherRoundTx` fails closed on False/partial consume and cap overrun without deep_copy."""

    class _PartialZcMatcher:
        def __init__(self, *, cap: int = 4, reject_tok: int = 99) -> None:
            self.consumed: list[int] = [10]
            self._reject = reject_tok
            self.whitespace_guard = types.SimpleNamespace(
                in_string=False,
                escaped=False,
                run=0,
                _history=[(False, False, 0)],
                _HISTORY_LIMIT=cap,
            )

        def try_consume_tokens(self, tokens: Sequence[int]) -> int:
            n = 0
            for t in tokens:
                if int(t) == self._reject:
                    break
                self.consumed.append(int(t))
                self.whitespace_guard.run += 1
                self.whitespace_guard._history.append((False, False, self.whitespace_guard.run))
                n += 1
            return n

        def rollback(self, count: int) -> bool:
            del self.consumed[-count:]
            self.whitespace_guard.run -= count
            return True

    # 1. Partial `try_consume_tokens` rejection -> raises RuntimeError AND rollback unwinds EXACT consumed count!
    pm = _PartialZcMatcher(cap=8, reject_tok=99)
    tx = _MatcherRoundTx(pm)
    tx.consume_token(20)
    assert pm.consumed == [10, 20]
    with pytest.raises(RuntimeError, match="consumed 1/3"):
        tx.consume_tokens([21, 99, 22])  # Consumes 21 (1/3), rejects 99!
    assert pm.consumed == [10, 20, 21]
    tx.rollback()
    assert pm.consumed == [10]  # Prior committed token [10] preserved; both 20 and 21 unwound!
    assert pm.whitespace_guard.run == 0
    assert pm.whitespace_guard._history == [(False, False, 0)]

    # 2. Cap overrun WITHOUT `deep_copy` fails closed instead of mutating past rollback capacity!
    pm_cap = _PartialZcMatcher(cap=2, reject_tok=-1)
    tx_cap = _MatcherRoundTx(pm_cap)
    tx_cap.consume_token(20)
    with pytest.raises(RuntimeError, match="rollback capacity exceeded"):
        tx_cap.consume_tokens([21, 22])  # 1 + 2 = 3 > cap=2, and no deep_copy!
    tx_cap.rollback()
    assert pm_cap.consumed == [10]
    assert pm_cap.whitespace_guard.run == 0

    # 3. `deep_copy`-only matcher returning `False` from `consume_token`/`consume_tokens` fails closed!
    class _RejectingDeepCopyMatcher(_DeepCopyOnlyMatcher):
        def consume_token(self, tok_id: int) -> bool:
            return False if int(tok_id) == 77 else super().consume_token(tok_id)

        def consume_tokens(self, tokens: Sequence[int]) -> bool:
            return False if 77 in tokens else super().consume_tokens(tokens)

        def deep_copy(self) -> _RejectingDeepCopyMatcher:
            return _RejectingDeepCopyMatcher(self.consumed, self._ff_after)

    rm = _RejectingDeepCopyMatcher(consumed=[5])
    tx_rm = _MatcherRoundTx(rm)
    with pytest.raises(RuntimeError, match="failed to consume token 77"):
        tx_rm.consume_token(77)
    with pytest.raises(RuntimeError, match="failed to consume token span"):
        tx_rm.consume_tokens([6, 77])
    assert rm.consumed == [5]


def test_p1_4_and_p2_2_p2_3_grammar_cache_concurrency_no_phantom_transitions_and_padded_lm_head(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-4 concurrent grammar_cache + shed, P2-2 zero phantom transitions on empty MTP fallthrough, P2-3 padded lm_head."""
    tok = _make_byte_tokenizer(tmp_path)
    safe = [t for t in range(40, 120) if t not in tok.stop_token_ids]

    # A. P1-4: Concurrent `get_grammar` + `_on_memory_shed` stress test -> zero OrderedDict race errors!
    target = _ScriptedCascadeTargetModel(tok.vocab_size, tok.eos_token_id, [safe[0], tok.eos_token_id], hidden_size=4096)
    with FastQwen3Engine(model=target, tokenizer=tok, mtp_drafter=None, warmup=False, prefix_cache_mb=0) as eng:
        errs: list[BaseException] = []

        def _g_worker(idx: int) -> None:
            try:
                for step in range(25):
                    sch = {
                        "type": "object",
                        "properties": {f"k_{(idx + step) % 6}": {"type": "integer"}},
                        "required": [f"k_{(idx + step) % 6}"],
                        "additionalProperties": False,
                    }
                    gh = eng.get_grammar(sch, whitespace_flexible=False)
                    assert gh is not None
                    if step % 7 == 0:
                        eng._on_memory_shed()
            except BaseException as exc:
                errs.append(exc)

        threads = [threading.Thread(target=_g_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errs == []

    # B. P2-2: No phantom `transitions_suffix_to_mtp` when MTP drafting falls through to `K=0` (`drafts == []`)!
    ver_span = safe[4:12]
    sched_ft = ver_span + [safe[40], safe[41], tok.eos_token_id]
    target_ft = _ScriptedCascadeTargetModel(tok.vocab_size, tok.eos_token_id, sched_ft, hidden_size=4096)

    class _NanMtpDrafter(_ScriptedMtpDrafter):
        def forward_hidden(self, next_token_ids: mx.array, prev_hidden: mx.array, target_model: Any, cache: Any, **kw: Any) -> mx.array:
            _ = super().forward_hidden(next_token_ids, prev_hidden, target_model, cache, **kw)
            # Channel 2 > 0.5 signals `_ScriptedCascadeTargetModel.project_logits` to emit NaN logits -> `drafts == []`!
            h_nan = np.zeros((int(next_token_ids.shape[0]), int(next_token_ids.shape[1]), 16), dtype=np.float32)
            h_nan[:, :, 2] = 1.0
            return mx.array(h_nan, dtype=mx.bfloat16)

    nan_mtp = _NanMtpDrafter(lambda _pos, _tid: safe[0])
    with FastQwen3Engine(model=target_ft, tokenizer=tok, mtp_drafter=nan_mtp, warmup=False, prefix_cache_mb=0) as eng_ft:
        sd_ft = eng_ft.get_or_create_session_drafter("ft-no-phantom")
        prompt_ft = tok.decode(safe[0:4] + ver_span, skip_special_tokens=False)
        enc_ft = tok.encode_chat(prompt_ft, enable_thinking=False)
        sd_ft.add_session_tokens(enc_ft[-6:] + ver_span)
        res_ft = eng_ft.generate_batch(
            [prompt_ft], max_tokens=24, temperature=0.0, speculative=True, suffix_cascade=True, session_id="ft-no-phantom"
        )
        assert res_ft.items[0].token_ids == sched_ft[:-1]
        assert res_ft.stats["suffix_rounds"] >= 1
        assert res_ft.stats["mtp_rounds"] == 0
        assert res_ft.stats["transitions_suffix_to_mtp"] == 0  # Zero phantom transitions!

    # C. P2-3: Padded `lm_head` (vocab + 16 columns with argmax in padded tail) never raises IndexError or drafts OOV!
    #    Test BOTH `not pen_near` (GPU fast path) AND `pen_near` (CPU loop-breaker path)!
    padded_sched = [safe[10], safe[11]] * 6 + [tok.eos_token_id]
    padded_target = _ScriptedCascadeTargetModel(tok.vocab_size, tok.eos_token_id, padded_sched, hidden_size=4096)
    orig_proj = padded_target.project_logits

    def _padded_project_logits(hidden: mx.array, **kw: Any) -> mx.array:
        base_l = orig_proj(hidden, **kw)
        # Append 16 padded columns with huge logit (+100.0) in column `vocab_n + 5`!
        pad_cols = mx.full((int(base_l.shape[0]), int(base_l.shape[1]), 16), -50.0, dtype=base_l.dtype)
        pad_cols[:, :, 5] = 100.0
        return mx.concatenate([base_l, pad_cols], axis=-1)

    monkeypatch.setattr(padded_target, "project_logits", _padded_project_logits)
    mtp_pad = _ScriptedMtpDrafter(lambda _pos, tid: safe[11] if tid == safe[10] else safe[10])
    with FastQwen3Engine(model=padded_target, tokenizer=tok, mtp_drafter=mtp_pad, warmup=False, prefix_cache_mb=0) as eng_pad:
        res_pad = eng_pad.generate_batch(
            ["padded lm_head test"],
            max_tokens=20,
            temperature=0.0,
            speculative=True,
            suffix_cascade=False,
        )
        assert res_pad.items[0].token_ids == padded_sched[:-1]
        assert all(0 <= t < tok.vocab_size for t in res_pad.items[0].token_ids)
        assert res_pad.stats["mtp_rounds"] >= 1

    # D. P2-2: Failed `K=0` step rolls back `router.k0_steps` / `extra_k0_steps` so `last_spec_stats` never counts it!
    k0_fail_target = _ScriptedCascadeTargetModel(tok.vocab_size, tok.eos_token_id, [safe[1], safe[2], safe[3], tok.eos_token_id], hidden_size=4096)
    orig_k0_fh = k0_fail_target.forward_hidden
    call_n = {"n": 0}

    def _boom_on_first_k0(tokens: mx.array, cache: Any, **kw: Any) -> mx.array:
        call_n["n"] += 1
        if call_n["n"] >= 2:  # Call 1 is prefill; call 2 is the hysteresis K=0 decode step!
            raise RuntimeError("injected k0 failure")
        return orig_k0_fh(tokens, cache, **kw)

    monkeypatch.setattr(k0_fail_target, "forward_hidden", _boom_on_first_k0)
    with FastQwen3Engine(model=k0_fail_target, tokenizer=tok, mtp_drafter=mtp_pad, warmup=False, prefix_cache_mb=0) as eng_k0f:
        with pytest.raises(RuntimeError, match="injected k0 failure"):
            eng_k0f.generate(
                "cold k0 fail prompt",
                max_tokens=10,
                temperature=0.0,
                speculative=True,
                suffix_cascade=True,
                cascade_hysteresis_k0=2,
            )
        assert eng_k0f.last_spec_stats is not None
        assert eng_k0f.last_spec_stats["k0_steps"] == 0
        assert eng_k0f.last_spec_stats["hysteresis_suppressed_steps"] == 0
