"""Pure-CPU unit tests for GenRMScorer PrefixTree caching and INT8 block-32 GDN snapshots."""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_decision_models import GenRMScorer
from fast_decision_models.calibration import CalibrationProfile
from fast_decision_models.genrm import score_next_token_logprobs_mlx
from fast_decision_models.prefix_tree import PrefixTree as DecisionPrefixTree
from fast_qwen3.model import DeltaSlotCache, GrowingKVCache
from fast_shared import hw_check
from fast_shared.kv_quant import get_hadamard_bank
from fast_shared.prefix_tree import PrefixTree as SharedPrefixTree


@pytest.fixture(autouse=True)
def _force_mlx_cpu() -> Any:
    """Keep all MLX operations strictly on CPU for Phase-1 zero-GPU verification."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev_dev)


class _DeterministicTokenTokenizer:
    """Tokenizer producing deterministic multi-chunk prompt IDs keyed by passage/claim content."""

    def __init__(self, *, vocab_size: int = 256) -> None:
        self.eos_token_id = 0
        self.vocab_size = vocab_size
        self._fixed: dict[str, list[int]] = {
            "Yes": [10],
            " Yes": [11],
            "yes": [12],
            " yes": [13],
            "No": [20],
            " No": [21],
            "no": [22],
            " no": [23],
            "A": [30],
            " A": [31],
            "B": [40],
            " B": [41],
            "Faithful (Yes or No):": [90, 91],
            "Answer:": [92],
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if text in self._fixed:
            return list(self._fixed[text])
        toks: list[int] = []
        for word in str(text).split():
            if word.isdigit():
                toks.append(100 + (int(word) % 120))
            else:
                acc = sum((idx + 1) * ord(ch) for idx, ch in enumerate(word))
                toks.append(100 + (acc % 120))
        return toks

    def encode_chat(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        enable_thinking: bool = False,
    ) -> list[int]:
        _ = enable_thinking
        sys_ids = self.encode(system_prompt) if system_prompt else []
        return [1] + sys_ids + [2] + self.encode(prompt) + [3]


class _FakeHybridCausalModel:
    """Fake Qwen3.5 hybrid model using real DeltaSlotCache, GrowingKVCache, and RoPE on CPU."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        hidden_size: int = 64,
        head_dim: int = 64,
        num_q_heads: int = 2,
        num_kv_heads: int = 1,
        gdn_v_heads: int = 2,
        gdn_dv: int = 4,
        gdn_dk: int = 32,
        conv_k: int = 4,
        exact_int8_gdn: bool = False,
        seed: int = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.gdn_v_heads = gdn_v_heads
        self.gdn_dv = gdn_dv
        self.gdn_dk = gdn_dk
        self.conv_k = conv_k
        self.conv_dim = gdn_dk
        self.exact_int8_gdn = exact_int8_gdn
        self.vocab_remap = None
        self.has_full_vocab_fallback = False

        rng = np.random.default_rng(seed)
        emb = rng.normal(0.0, 0.25, size=(vocab_size, hidden_size)).astype(np.float32)
        self.embed = mx.array(emb, dtype=mx.bfloat16)
        self.conv_w = mx.array(
            rng.normal(0.0, 0.15, size=(conv_k, hidden_size)).astype(np.float32),
            dtype=mx.bfloat16,
        )
        self.wq = mx.array(rng.normal(0.0, 0.2, size=(hidden_size, num_q_heads * head_dim)).astype(np.float32), dtype=mx.bfloat16)
        self.wk = mx.array(rng.normal(0.0, 0.2, size=(hidden_size, num_kv_heads * head_dim)).astype(np.float32), dtype=mx.bfloat16)
        self.wv = mx.array(rng.normal(0.0, 0.2, size=(hidden_size, num_kv_heads * head_dim)).astype(np.float32), dtype=mx.bfloat16)
        self.wo = mx.array(rng.normal(0.0, 0.2, size=(num_q_heads * head_dim, hidden_size)).astype(np.float32), dtype=mx.bfloat16)
        self.lm_w = mx.array(rng.normal(0.0, 0.4, size=(vocab_size, hidden_size)).astype(np.float32), dtype=mx.float32)
        self.rope = nn.RoPE(head_dim // 2, traditional=False, base=10000.0)
        mx.eval(self.embed, self.conv_w, self.wq, self.wk, self.wv, self.wo, self.lm_w)

        self.forward_calls = 0
        self.forwarded_tokens = 0
        self.make_cache_calls: list[dict[str, Any]] = []
        self._mpp_stats = {"enabled": True, "w4_calls": 0, "w8_calls": 0, "budget_skips": 0}

    def mpp_linear_stats(self) -> dict[str, Any]:
        return dict(self._mpp_stats)

    def make_cache(
        self,
        *,
        kv_step: int = 256,
        kv_i8: bool | str = False,
        gdn_state_mode: str | None = "fp32",
        batch_size: int = 1,
    ) -> list[DeltaSlotCache | GrowingKVCache]:
        self.make_cache_calls.append(
            {
                "kv_step": kv_step,
                "kv_i8": kv_i8,
                "gdn_state_mode": gdn_state_mode,
                "batch_size": batch_size,
            }
        )
        mode = gdn_state_mode or "fp32"
        return [
            DeltaSlotCache(state_mode=mode),
            GrowingKVCache(step=kv_step, kv_i8=kv_i8),
        ]

    def _run_gdn_layer(self, h: mx.array, gdn_cache: DeltaSlotCache) -> mx.array:
        b_sz, s_len, _ = h.shape
        x_conv = h[:, :, : self.conv_dim]
        if gdn_cache.conv_state is None:
            conv_in = mx.pad(x_conv, [(0, 0), (self.conv_k - 1, 0), (0, 0)])
        else:
            conv_in = mx.concatenate([gdn_cache.conv_state, x_conv], axis=1)
        gdn_cache.conv_state = mx.contiguous(conv_in[:, -(self.conv_k - 1) :, :])

        # Causal depthwise mix over the conv window.
        conv_acc = mx.zeros((b_sz, s_len, self.conv_dim), dtype=mx.float32)
        for tap in range(self.conv_k):
            sl = conv_in[:, tap : tap + s_len, :].astype(mx.float32)
            conv_acc = conv_acc + sl * self.conv_w[tap : tap + 1, : self.conv_dim].astype(mx.float32)

        prev_rec = gdn_cache.rec_state
        if prev_rec is None:
            cur = mx.zeros((b_sz, self.gdn_v_heads, self.gdn_dv, self.gdn_dk), dtype=mx.float32)
            if self.exact_int8_gdn:
                sentinel = np.zeros((b_sz, self.gdn_v_heads, self.gdn_dv, self.gdn_dk), dtype=np.float32)
                sentinel[:, :, :, 0] = 127.0
                cur = mx.array(sentinel, dtype=mx.float32)
        else:
            cur = prev_rec.astype(mx.float32)

        conv_np = np.asarray(conv_acc)
        cur_np = np.asarray(cur).copy()
        outs = np.zeros((b_sz, s_len, self.hidden_size), dtype=np.float32)

        for t in range(s_len):
            tok_vec = conv_np[:, t, :]
            if self.exact_int8_gdn:
                # Integer state in [-127, 127] with index-0 sentinel 127.0 stays exact under block-32 INT8.
                step_delta = np.where(tok_vec > 0.0, 1.0, -1.0).astype(np.float32)
                for h_i in range(self.gdn_v_heads):
                    for v_i in range(self.gdn_dv):
                        row_update = np.roll(step_delta, shift=h_i + v_i, axis=-1)
                        row_update[:, 0] = 0.0
                        cur_np[:, h_i, v_i, 1:] = np.clip(
                            cur_np[:, h_i, v_i, 1:] + row_update[:, 1:], -120.0, 120.0
                        )
                readout = np.mean(cur_np, axis=(1, 2))
            else:
                decay = 0.92
                for h_i in range(self.gdn_v_heads):
                    for v_i in range(self.gdn_dv):
                        drive = np.roll(tok_vec, shift=h_i + 2 * v_i, axis=-1) * 0.25
                        cur_np[:, h_i, v_i, :] = decay * cur_np[:, h_i, v_i, :] + drive
                readout = np.mean(cur_np, axis=(1, 2))
            outs[:, t, : self.gdn_dk] = readout * 0.05

        gdn_cache.rec_state = mx.array(cur_np, dtype=mx.float32)
        return h + mx.array(outs, dtype=h.dtype)

    def _run_attn_layer(
        self,
        h: mx.array,
        kv_cache: GrowingKVCache,
        *,
        attn_mask: str | mx.array = "causal",
        valid_lengths: mx.array | None = None,
    ) -> mx.array:
        b_sz, s_len, _ = h.shape
        q = mx.matmul(h, self.wq).reshape(b_sz, s_len, self.num_q_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = mx.matmul(h, self.wk).reshape(b_sz, s_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = mx.matmul(h, self.wv).reshape(b_sz, s_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        qk = mx.concatenate([q, k], axis=1)
        qk = self.rope(qk, offset=kv_cache.offset)
        if kv_cache.use_quarot:
            bank = get_hadamard_bank(self.head_dim, use_metal=False)
            qkv = bank.transform(mx.concatenate([qk, v], axis=1), inverse=False)
            q, k, v = mx.split(qkv, [self.num_q_heads, self.num_q_heads + self.num_kv_heads], axis=1)
        else:
            q, k = mx.split(qk, [self.num_q_heads], axis=1)

        attn_out = kv_cache.attend(
            q, k, v, scale=self.head_dim**-0.5, mask=attn_mask, valid_lengths=valid_lengths
        )
        if kv_cache.use_quarot:
            attn_out = get_hadamard_bank(self.head_dim, use_metal=False).transform(attn_out, inverse=True)

        flat = attn_out.transpose(0, 2, 1, 3).reshape(b_sz, s_len, self.num_q_heads * self.head_dim)
        return h + mx.matmul(flat, self.wo)

    def forward_hidden(
        self,
        input_ids: mx.array,
        cache: list[DeltaSlotCache | GrowingKVCache] | None = None,
        *,
        valid_token_scale: mx.array | None = None,
        valid_lengths: mx.array | None = None,
        attn_mask: str | mx.array = "causal",
        rope_trig: Any = None,
        rope_offset_delta: int = 0,
    ) -> mx.array:
        _ = valid_token_scale, rope_trig, rope_offset_delta
        assert cache is not None
        self.forward_calls += 1
        self.forwarded_tokens += int(input_ids.shape[1])
        if int(input_ids.shape[1]) >= 8:
            self._mpp_stats["w4_calls"] += 1

        h = mx.take(self.embed, input_ids, axis=0)
        gdn_cache, kv_cache = cache[0], cache[1]
        assert isinstance(gdn_cache, DeltaSlotCache)
        assert isinstance(kv_cache, GrowingKVCache)
        h = self._run_gdn_layer(h, gdn_cache)
        h = self._run_attn_layer(h, kv_cache, attn_mask=attn_mask, valid_lengths=valid_lengths)
        return h

    def project_logits(self, cur_h: mx.array, *, full_vocab: bool = False) -> mx.array:
        _ = full_vocab
        return mx.matmul(cur_h.astype(mx.float32), self.lm_w.T)

    def project_candidate_logits_fp32(
        self,
        cur_h: mx.array,
        cand_ids: mx.array,
        *,
        full_vocab: bool = False,
    ) -> mx.array:
        _ = full_vocab
        w_sub = mx.take(self.lm_w, cand_ids.astype(mx.int32), axis=0)
        return mx.matmul(cur_h.astype(mx.float32), w_sub.T)


def _make_fake_engine(
    *,
    kv_i8: bool | str = False,
    exact_int8_gdn: bool = False,
    seed: int = 42,
) -> Any:
    tok = _DeterministicTokenTokenizer()
    model = _FakeHybridCausalModel(exact_int8_gdn=exact_int8_gdn, seed=seed)
    return SimpleNamespace(
        _lock=threading.Lock(),
        tokenizer=tok,
        model=model,
        _resolve_kv_i8=lambda _b_sz, _max_len: kv_i8,
    )


def _make_shared_claims(n_claims: int = 6, *, n_passage_words: int = 210) -> list[dict[str, str]]:
    passage = " ".join(f"clause{idx}" for idx in range(n_passage_words))
    return [
        {
            "context": passage,
            "query": "Audit claim.",
            "response": f"claim_{i} " + " ".join(f"detail{i}_{j}" for j in range(4 + i)),
        }
        for i in range(n_claims)
    ]


@pytest.mark.parametrize("compress_gdn_prefix_int8", [False, True])
def test_prefix_tree_exact_zero_diff_vs_uncached_b1_cpu(compress_gdn_prefix_int8: bool) -> None:
    """Shared-passage multi-claim scoring matches uncached B=1 with 0.0 exact score diff."""
    claims = _make_shared_claims(6, n_passage_words=210)

    uncached_eng = _make_fake_engine(exact_int8_gdn=True)
    with GenRMScorer(engine=uncached_eng, batch_size=1) as uncached_scorer:
        assert uncached_scorer.prefix_tree is None
        ref_scores = uncached_scorer.score_ragtruth_faithfulness(claims)

    cached_eng = _make_fake_engine(exact_int8_gdn=True)
    with GenRMScorer(
        engine=cached_eng,
        batch_size=8,
        prefix_cache_mb=32,
        prefix_chunk_tokens=64,
        prefix_admission_min_hits=2,
        compress_gdn_prefix_int8=compress_gdn_prefix_int8,
    ) as cached_scorer:
        tree = cached_scorer.prefix_tree
        assert tree is not None
        got_scores = cached_scorer.score_ragtruth_faithfulness(claims)
        assert tree.hits == 4
        assert tree.reused_tokens >= 4 * 192
        assert tree.bytes_held > 0
        assert all(call["batch_size"] == 1 for call in cached_eng.model.make_cache_calls)

    max_diff = max(abs(a - b) for a, b in zip(ref_scores, got_scores, strict=True))
    assert max_diff == 0.0


def test_prefix_tree_cold_1hit_burst_allocates_zero_bytes_cpu() -> None:
    """32 distinct cold docs hold 0 B in PrefixTree and keep circuit breaker closed."""
    eng = _make_fake_engine(exact_int8_gdn=False)
    uncached_eng = _make_fake_engine(exact_int8_gdn=False)
    cold_docs = [
        {
            "context": " ".join(f"unique_{doc_i}_{w}" for w in range(540)),
            "query": f"query_{doc_i}",
            "response": f"resp_{doc_i}",
        }
        for doc_i in range(32)
    ]

    with GenRMScorer(engine=uncached_eng, batch_size=1) as uncached:
        ref = uncached.score_ragtruth_faithfulness(cold_docs)

    with GenRMScorer(
        engine=eng,
        prefix_cache_mb="auto",
    ) as scorer:
        tree = scorer.prefix_tree
        assert tree is not None
        assert scorer.prefix_chunk_tokens == 512
        assert scorer.prefix_admission_min_hits == 2
        assert scorer.compress_gdn_prefix_int8 is False
        got = scorer.score_ragtruth_faithfulness(cold_docs)
        assert tree.bytes_held == 0
        assert tree.node_count == 0
        assert tree.snapshot_count == 0
        assert tree.hits == 0
        assert tree.circuit_breaker_open is False

    assert max(abs(a - b) for a, b in zip(ref, got, strict=True)) == 0.0


def test_prefix_tree_2hit_admission_and_chunk_skip_cpu() -> None:
    """Admission gate skips cold #1, admits & caches on #2, and skips cached chunks on #3..#6."""
    eng = _make_fake_engine(exact_int8_gdn=False)
    claims = _make_shared_claims(6, n_passage_words=210)
    tok = eng.tokenizer
    prompt0 = f"[Reference Context]\n{claims[0]['context']}"
    full_len_0 = len(tok.encode_chat(prompt0)) + 2  # sanity check length scale
    assert full_len_0 > 192

    with GenRMScorer(
        engine=eng,
        prefix_cache_mb=16,
        prefix_chunk_tokens=64,
        prefix_admission_min_hits=2,
        compress_gdn_prefix_int8=True,
    ) as scorer:
        tree = scorer.prefix_tree
        assert tree is not None

        # Hit #1: cold sighting -> 0 B stored, full prompt forwarded.
        s0 = scorer.score_ragtruth_faithfulness([claims[0]])
        assert tree.node_count == 0
        assert tree.bytes_held == 0
        toks_0 = eng.model.forwarded_tokens
        assert toks_0 > 192

        # Hit #2: 2nd sighting -> admitted, caches 3 chunks (192 tokens), cold-write executes full prompt.
        eng.model.forwarded_tokens = 0
        s1 = scorer.score_ragtruth_faithfulness([claims[1]])
        assert tree.node_count >= 3
        assert tree.snapshot_count >= 3
        assert tree.bytes_held > 0
        assert tree.hits == 0
        toks_1 = eng.model.forwarded_tokens
        assert toks_1 > 192
        cached_prefix_toks = tree.node_count * tree.chunk_tokens

        # Hits #3..#6: restore cached chunks and skip them during forward_hidden!
        warm_scores: list[float] = []
        for idx in range(2, 6):
            eng.model.forwarded_tokens = 0
            before_reused = tree.reused_tokens
            score_i = scorer.score_ragtruth_faithfulness([claims[idx]])
            warm_scores.extend(score_i)
            reused_delta = tree.reused_tokens - before_reused
            assert reused_delta == cached_prefix_toks
            assert eng.model.forwarded_tokens < 100  # suffix only, skipped >= 192 prefix tokens
        assert tree.hits == 4

        # Re-scoring claim #1 (cold write) warm must match write pass 0.0 bit-for-bit even with INT8 GDN!
        eng.model.forwarded_tokens = 0
        s1_warm = scorer.score_ragtruth_faithfulness([claims[1]])
        assert eng.model.forwarded_tokens < 100
        assert abs(s1[0] - s1_warm[0]) == 0.0
        assert len(s0) == 1 and len(warm_scores) == 4


def test_prefix_tree_int8_gdn_compression_ratio_and_boundary_suffix_cpu() -> None:
    """Verify INT8 block-32 GDN snapshot savings, trailing-token guard, and KV/GDN mode variants."""
    claims = _make_shared_claims(3, n_passage_words=210)
    bytes_by_mode: dict[bool, int] = {}
    for comp in (False, True):
        eng = _make_fake_engine(exact_int8_gdn=False)
        with GenRMScorer(
            engine=eng,
            prefix_cache_mb=16,
            prefix_chunk_tokens=64,
            prefix_admission_min_hits=1,
            compress_gdn_prefix_int8=comp,
        ) as scorer:
            assert scorer.prefix_tree is not None
            cold = scorer.score_ragtruth_faithfulness([claims[0]])
            warm = scorer.score_ragtruth_faithfulness([claims[0]])
            assert abs(cold[0] - warm[0]) == 0.0
            bytes_by_mode[comp] = scorer.prefix_tree.bytes_held
    assert bytes_by_mode[True] < bytes_by_mode[False]

    # Exact chunk-boundary and short-sequence edge cases on score_next_token_logprobs_mlx.
    for kv_mode in (False, "q8", "q4_quarot"):
        eng = _make_fake_engine(kv_i8=kv_mode, exact_int8_gdn=False)
        tree = DecisionPrefixTree(chunk_tokens=64, byte_budget=8 << 20, admission_min_hits=1)
        exact_64 = [101 + (i % 90) for i in range(64)]
        exact_65 = exact_64 + [150]
        exact_128 = exact_64 + [102 + (i % 90) for i in range(64)]
        over_512 = exact_128 + [103 + (i % 90) for i in range(420)]
        cands = [[10, 11], [20, 21]]

        # 64 tokens (< chunk+1) leaves 0 nodes; 65 caches 1 chunk and leaves 1 suffix token;
        # 128 caches 1 chunk (leaving 64 suffix tokens, never 0); >512 chunks cleanly.
        r_short = score_next_token_logprobs_mlx(
            eng, [exact_64], cands, prefix_tree=tree, compress_gdn_prefix_int8=True
        )
        assert tree.node_count == 0 and len(r_short) == 1

        r_65_cold = score_next_token_logprobs_mlx(
            eng, [exact_65], cands, prefix_tree=tree, compress_gdn_prefix_int8=True
        )
        assert tree.node_count == 1
        r_65_warm = score_next_token_logprobs_mlx(
            eng, [exact_65], cands, prefix_tree=tree, compress_gdn_prefix_int8=True
        )
        assert max(abs(a - b) for a, b in zip(r_65_cold[0], r_65_warm[0], strict=True)) == 0.0

        r_128_cold = score_next_token_logprobs_mlx(
            eng, [exact_128], cands, prefix_tree=tree, compress_gdn_prefix_int8=True
        )
        r_128_warm = score_next_token_logprobs_mlx(
            eng, [exact_128], cands, prefix_tree=tree, compress_gdn_prefix_int8=True
        )
        assert max(abs(a - b) for a, b in zip(r_128_cold[0], r_128_warm[0], strict=True)) == 0.0

        r_long_cold = score_next_token_logprobs_mlx(
            eng, [over_512], cands, prefix_tree=tree, compress_gdn_prefix_int8=True
        )
        r_long_warm = score_next_token_logprobs_mlx(
            eng, [over_512], cands, prefix_tree=tree, compress_gdn_prefix_int8=True
        )
        assert max(abs(a - b) for a, b in zip(r_long_cold[0], r_long_warm[0], strict=True)) == 0.0


def test_prefix_tree_shared_tree_lifecycle_profiles_and_decisions_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fast_shared PrefixTree interop, rollback, profiles, close ownership, and fitted observations."""
    monkeypatch.setattr(
        hw_check,
        "probe_host_hardware",
        lambda: {
            "chip_family": "M5",
            "mlx_version": "0.32.5",
            "macos_build": "26B131",
            "mlx_enable_tf32": True,
            "mlx_metal_no_nax": False,
        },
    )
    claims = _make_shared_claims(3, n_passage_words=210)

    # 1. External fast_shared.prefix_tree.PrefixTree is not cleared on close(); owned tree IS cleared.
    ext_tree = SharedPrefixTree(chunk_tokens=64, byte_budget=8 << 20, admission_min_hits=1)
    eng = _make_fake_engine(exact_int8_gdn=True)
    with GenRMScorer(engine=eng, prefix_tree=ext_tree, fp32_candidate_head=True) as ext_scorer:
        _ = ext_scorer.score_ragtruth_faithfulness([claims[0]])
        _ = ext_scorer.score_ragtruth_faithfulness([claims[1]])
        assert ext_tree.hits == 1
        held_before_close = ext_tree.bytes_held
        assert held_before_close > 0
    assert ext_tree.bytes_held == held_before_close

    with GenRMScorer(engine=eng, prefix_cache_mb=8, prefix_chunk_tokens=64, prefix_profile="interactive") as own_scorer:
        assert own_scorer.prefix_tree is not None
        _ = own_scorer.score_ragtruth_faithfulness([claims[0]])
        assert own_scorer.prefix_tree.bytes_held > 0
    assert own_scorer.prefix_tree.bytes_held == 0

    # 2. prefix_profile="off" writes 0 B even with admission_min_hits=1.
    eng_off = _make_fake_engine()
    with GenRMScorer(
        engine=eng_off,
        prefix_cache_mb=8,
        prefix_chunk_tokens=64,
        prefix_admission_min_hits=1,
        prefix_profile="off",
    ) as off_scorer:
        assert off_scorer.prefix_tree is not None
        _ = off_scorer.score_ragtruth_faithfulness(claims)
        assert off_scorer.prefix_tree.bytes_held == 0
        assert off_scorer.prefix_tree.node_count == 0

    # 3. Fitted decision path preserves B=1 observations & matches uncached decisions.
    prof = CalibrationProfile("toy", "ragtruth", "platt", threshold=0.0)
    eng_dec = _make_fake_engine(exact_int8_gdn=True)
    eng_dec.model_dir = None
    with (
        GenRMScorer(engine=_make_fake_engine(exact_int8_gdn=True)) as ref_dec,
        GenRMScorer(
            engine=eng_dec,
            prefix_cache_mb=8,
            prefix_chunk_tokens=64,
            prefix_admission_min_hits=1,
        ) as pt_dec,
    ):
        r_ref = ref_dec.decide_ragtruth_faithfulness(claims, profile=prof)
        r_pt = pt_dec.decide_ragtruth_faithfulness(claims, profile=prof)
        assert [round(r.score, 12) for r in r_ref] == [round(r.score, 12) for r in r_pt]
        assert [r.token_count for r in r_ref] == [r.token_count for r in r_pt]

    # 4. Constructor parameter validation & disabled prefix_cache_mb=0.
    with GenRMScorer(engine=eng, prefix_cache_mb=0) as zero_scorer:
        assert zero_scorer.prefix_tree is None
    for bad_mb in (-1, True, "invalid"):
        with pytest.raises(ValueError, match="prefix_cache_mb"):
            GenRMScorer(engine=eng, prefix_cache_mb=bad_mb)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prefix_chunk_tokens"):
        GenRMScorer(engine=eng, prefix_cache_mb=8, prefix_chunk_tokens=0)
    with pytest.raises(ValueError, match="prefix_admission_min_hits"):
        GenRMScorer(engine=eng, prefix_cache_mb=8, prefix_admission_min_hits=0)


def test_prefix_tree_budget_cap_branching_and_gdn_modes_cpu() -> None:
    """Verify tight byte_budget fallback, branched prefix reuse, and bf16/int8_blk32 GDN modes."""
    eng = _make_fake_engine(exact_int8_gdn=False)
    cands = [[10, 11], [20, 21]]
    shared_root = [101 + (i % 80) for i in range(64)]
    branch_a = shared_root + [110 + (i % 70) for i in range(80)]
    branch_b = shared_root + [130 + (i % 70) for i in range(80)]

    # 1. Tight byte_budget that cannot hold even 1 snapshot falls back gracefully without failing scores.
    tiny_tree = SharedPrefixTree(chunk_tokens=64, byte_budget=1024, admission_min_hits=1)
    ref_a = score_next_token_logprobs_mlx(eng, [branch_a], cands, batch_size=1)
    got_tiny = score_next_token_logprobs_mlx(
        eng, [branch_a], cands, prefix_tree=tiny_tree, compress_gdn_prefix_int8=True
    )
    assert tiny_tree.bytes_held <= tiny_tree.byte_budget
    assert max(abs(a - b) for a, b in zip(ref_a[0], got_tiny[0], strict=True)) == 0.0

    # 2. Branching tree reuses shared root across distinct branch suffixes across GDN state modes.
    for gdn_mode in ("fp32", "bf16", "int8_blk32"):
        br_tree = DecisionPrefixTree(chunk_tokens=64, byte_budget=8 << 20, admission_min_hits=1)
        out_a_cold = score_next_token_logprobs_mlx(
            eng,
            [branch_a],
            cands,
            gdn_state_mode=gdn_mode,
            prefix_tree=br_tree,
            compress_gdn_prefix_int8=True,
        )
        out_b_warm = score_next_token_logprobs_mlx(
            eng,
            [branch_b],
            cands,
            gdn_state_mode=gdn_mode,
            prefix_tree=br_tree,
            compress_gdn_prefix_int8=True,
        )
        assert br_tree.hits == 1 and br_tree.reused_tokens == 64
        out_a_warm = score_next_token_logprobs_mlx(
            eng,
            [branch_a],
            cands,
            gdn_state_mode=gdn_mode,
            prefix_tree=br_tree,
            compress_gdn_prefix_int8=True,
        )
        out_b_warm2 = score_next_token_logprobs_mlx(
            eng,
            [branch_b],
            cands,
            gdn_state_mode=gdn_mode,
            prefix_tree=br_tree,
            compress_gdn_prefix_int8=True,
        )
        assert max(abs(a - b) for a, b in zip(out_a_cold[0], out_a_warm[0], strict=True)) == 0.0
        assert max(abs(a - b) for a, b in zip(out_b_warm[0], out_b_warm2[0], strict=True)) == 0.0

