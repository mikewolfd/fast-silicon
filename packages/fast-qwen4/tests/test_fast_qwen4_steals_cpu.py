"""CPU & tiny-Metal unit tests for fs-1jeh (QSA force_fused guard), fs-0a03 (MTP breaker), and fs-di5e (exact verify)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_qwen4 import (
    FastQwen4Engine,
    MtpCircuitBreakerConfig,
    Qwen4Config,
    Qwen4LanguageModel,
    Qwen4Tokenizer,
    recommended_mtp_breaker_config,
)
from fast_qwen4._head import HeadRows
from fast_qwen4.mtp import (
    _MtpCircuitBreaker,
    clear_mtp_probe_cache,
)
from fast_qwen4.qsa import Qwen4SparseAttention
from fast_shared.exact_linear_kernels import multi_row_qmv_exact_bf16


def _raw_u16(arr: mx.array) -> bytes:
    mx.eval(arr)  # guard: allow-eval
    return np.asarray(arr.view(mx.uint16)).tobytes()


def _apple9_hw() -> dict:
    return {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Apple M4 Pro",
        "gpu_family": "Apple9",
        "mlx_architecture": "applegpu_g16s",
        "supports_apple10_nax": False,
    }


def _apple10_hw() -> dict:
    return {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Apple M5",
        "gpu_family": "Apple10",
        "mlx_architecture": "applegpu_g17g",
        "supports_apple10_nax": True,
    }


def _unknown_hw() -> dict:
    return {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Apple M3",
        "gpu_family": "Apple8",
        "mlx_architecture": "applegpu_g15",
        "supports_apple10_nax": False,
    }


def _make_toy_tokenizer_dir(tmp_path: Path) -> Path:
    """Create a minimal Qwen4 tiktoken tokenizer directory covering all bytes & specials."""
    from fast_qwen4.tokenizer import PAT_STR

    d = tmp_path / "toy_tok"
    d.mkdir(exist_ok=True)
    pieces = [bytes([b]) for b in range(256)] + [
        b"  ",
        b"    ",
        b'{"',
        b'":',
        b'","',
        b'"}',
        b"status",
        b"name",
        b"value",
    ]
    specials = (
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<tool_call>",
        "</tool_call>",
        "<think>",
        "</think>",
    )
    (d / "tiktoken.model").write_bytes(
        b"".join(
            base64.b64encode(piece) + f" {i}\n".encode()
            for i, piece in enumerate(pieces)
        )
    )
    (d / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "pretokenize_regex": PAT_STR,
                "added_tokens_decoder": {
                    str(i): {"content": token, "special": True}
                    for i, token in enumerate(specials, len(pieces))
                },
            }
        ),
        encoding="utf-8",
    )
    return d


class _ScriptedHead(HeadRows):
    """Deterministic scripted target/drafter head for MTP circuit-breaker unit tests."""

    def __init__(self, vocab_size: int, hidden_size: int, target_fn, draft_fn) -> None:
        super().__init__(mx.zeros((vocab_size, hidden_size), dtype=mx.bfloat16))
        self._target_fn = target_fn
        self._draft_fn = draft_fn

    def _row_logits(self, row: mx.array) -> mx.array:
        arr = np.asarray(row.astype(mx.float32))  # guard: allow-fp32
        tag = int(round(float(arr[0])))
        step = int(round(float(arr[1])))
        tok = int(round(float(arr[2])))
        fn = self._draft_fn if tag == 2 else self._target_fn
        return mx.array(fn(step, tok), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        if x.ndim == 1:
            return self._row_logits(x)
        flat = x.reshape(-1, x.shape[-1])
        rows = [self._row_logits(flat[i]) for i in range(int(flat.shape[0]))]
        return mx.stack(rows, axis=0).reshape(*x.shape[:-1], self.size)


class _ScriptedMtpDrafter(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.config = cfg

    def make_cache(self, capacity, batch_size=1, dtype=mx.bfloat16):
        from fast_qwen4.model import _qsa_cache

        return _qsa_cache(self.config, batch_size, capacity, dtype)

    def __call__(self, token_embed, hidden_4stream, cache=None, *, position_ids=None):
        h_dim = self.config.hidden_size
        hc_count = self.config.hc_count
        b, t = int(token_embed.shape[0]), int(token_embed.shape[1])
        if cache is not None:
            cache.offsets[0] += t
        step_val = (
            int(position_ids[0, -1].item()) + 1
            if position_ids is not None
            else (int(cache.offsets[0]) if cache is not None else t)
        )
        base = np.zeros((h_dim,), dtype=np.float32)
        base[0] = 2.0
        base[1] = float(step_val + 1)
        base[2] = 0.0
        mixed = mx.broadcast_to(
            mx.array(base, dtype=mx.bfloat16).reshape(1, 1, h_dim), (b, t, h_dim)
        )
        streams = mx.tile(mixed, (1, 1, hc_count))
        return mixed, streams


class _ScriptedModel(Qwen4LanguageModel):
    """Minimal scripted Qwen4LanguageModel tracking verify vs ordinary decode calls."""

    def __init__(self, cfg: Qwen4Config, *, target_fn, draft_fn) -> None:
        super().__init__(cfg, load_mtp=False)
        self.active_vocab_size = cfg.vocab_size
        self.lm_head = _ScriptedHead(cfg.vocab_size, cfg.hidden_size, target_fn, draft_fn)
        self.mtp = _ScriptedMtpDrafter(cfg)  # type: ignore[assignment]
        self._seq_history: dict[int, list[int]] = {}
        self.verify_calls: list[int] = []
        self.ordinary_forward_calls: int = 0

        h_dim = cfg.hidden_size
        self.hyper_connection_mixer = (  # type: ignore[assignment]
            lambda streams, *, exact=False: streams[..., :h_dim]
        )

    def make_cache(self, *args, **kwargs):
        cache = super().make_cache(*args, **kwargs)
        self._seq_history[id(cache)] = []
        return cache

    def _step_streams(self, step_idx: int, prev_tok: int) -> mx.array:
        vec = np.zeros((self.config.hidden_size,), dtype=np.float32)
        vec[0] = 1.0
        vec[1] = float(step_idx)
        vec[2] = float(prev_tok)
        one = mx.array(vec, dtype=mx.bfloat16).reshape(1, 1, -1)
        return mx.tile(one, (1, 1, self.config.hc_count))

    def forward_hidden(
        self,
        inputs,
        cache=None,
        *,
        host_token_ids=None,
        ple_embeds_override=None,
        position_ids=None,
        return_streams=False,
    ):
        from fast_qwen4.qsa import BatchQSAKVCache

        b, t = int(inputs.shape[0]), int(inputs.shape[1])
        assert b == 1
        if t == 1:
            self.ordinary_forward_calls += 1
        toks_host = (
            np.asarray(host_token_ids, dtype=np.int32)
            if host_token_ids is not None
            else np.asarray(inputs, dtype=np.int32)
        )
        hist = self._seq_history.setdefault(id(cache), [])
        vecs = []
        for j in range(t):
            tok = int(toks_host[0, j])
            hist.append(tok)
            vecs.append(self._step_streams(len(hist), tok)[0, 0])
        if cache is not None:
            for lc in cache.layers:
                if isinstance(lc, BatchQSAKVCache):
                    lc.offsets[0] += t
        streams = mx.stack(vecs, axis=0)[None, :, :]
        mixed = streams[..., : self.config.hidden_size]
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
        deferred_replay: bool = False,
    ):
        from fast_qwen4._head import lm_head_argmax_rows
        from fast_qwen4.qsa import BatchQSAKVCache

        b, t = int(inputs.shape[0]), int(inputs.shape[1])
        assert b == 1 and 1 <= t <= 5
        self.verify_calls.append(t)
        hist = self._seq_history.setdefault(id(cache), [])
        saved_hist = list(hist)
        qsa_saved = {
            i: (lc, int(lc.offsets[0]))
            for i, lc in enumerate(cache.layers)
            if isinstance(lc, BatchQSAKVCache)
        }
        toks = [int(v) for v in inputs[0].tolist()]
        vecs = []
        for tok in toks:
            hist.append(tok)
            vecs.append(self._step_streams(len(hist), tok)[0, 0])
        for lc, _ in qsa_saved.values():
            lc.offsets[0] += t
        streams = mx.stack(vecs, axis=0)[None, :, :]
        mixed = streams[..., : self.config.hidden_size]
        am_mx = lm_head_argmax_rows(mixed, self.lm_head)

        class _Tx:
            def __init__(self, owner) -> None:
                self._owner = owner
                self._rolled = False

            def commit(self, keep_count: int, committed_token_ids=None) -> None:
                c = int(keep_count)
                self._owner._seq_history[id(cache)] = saved_hist + toks[:c]
                for lc, off in qsa_saved.values():
                    lc.offsets[0] = off + c

            def rollback(self) -> None:
                if self._rolled:
                    return
                self._owner._seq_history[id(cache)] = list(saved_hist)
                for lc, off in qsa_saved.values():
                    lc.offsets[0] = off
                self._rolled = True

        return (mixed, streams), am_mx, _Tx(self)


def _tiny_cfg(vocab_size: int, eos_id: int) -> Qwen4Config:
    return Qwen4Config(
        hidden_size=16,
        vocab_size=vocab_size,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hc_lowrank=16,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        indexer_head_dim=8,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        eos_token_id=eos_id,
        bos_token_id=eos_id,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
    )


def _onehot(idx: int, vocab: int, val: float = 8.0) -> np.ndarray:
    arr = np.full((vocab,), -4.0, dtype=np.float32)
    arr[idx] = val
    return arr


# ---------------------------------------------------------------------------
# 1. fs-1jeh: Apple10 QSA force_fused SDPA guard (q_len * gqa <= 32)
# ---------------------------------------------------------------------------


def test_fs_1jeh_qsa_force_fused_guard_by_qlen_times_gqa(monkeypatch) -> None:
    """force_fused=True fires ONLY when q_len * gqa <= 32 on GPU; > 32 omits force_fused."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        attn = Qwen4SparseAttention(
            hidden_size=64,
            n_heads=16,
            n_kv_heads=2,
            head_dim=16,
            index_heads=2,
            index_head_dim=8,
            compress_ratio=4,
            block_topk=4,
        )
        attn._force_fused = True

        calls: list[tuple[int, int, bool]] = []
        real_sdpa = mx.fast.scaled_dot_product_attention

        def _spy_sdpa(q, k, v, *, scale, mask=None, **kwargs):
            q_len = int(q.shape[2])
            gqa = int(q.shape[1]) // int(k.shape[1])
            has_ff = bool(kwargs.get("force_fused", False))
            if has_ff and q_len * gqa > 32:
                raise ValueError(
                    f"vector attention kernel requires the query length times the GQA factor "
                    f"to be at most 32; got query length {q_len} and GQA factor {gqa}"
                )
            calls.append((q_len, gqa, has_ff))
            # Execute on CPU via standard MLX SDPA without force_fused so numerical output is real.
            return real_sdpa(q, k, v, scale=scale, mask=mask)

        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", _spy_sdpa)
        monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)

        mx.random.seed(11)
        for q_len, expect_ff in ((1, True), (4, True), (5, False), (8, False), (16, False)):
            q = mx.random.normal((1, 16, q_len, 16), dtype=mx.bfloat16)
            k = mx.random.normal((1, 2, 20, 16), dtype=mx.bfloat16)
            v = mx.random.normal((1, 2, 20, 16), dtype=mx.bfloat16)
            out = attn._sdpa(q, k, v, None)
            ref = real_sdpa(q, k, v, scale=attn.scale, mask=None)
            assert _raw_u16(out) == _raw_u16(ref)
            assert calls[-1] == (q_len, 8, expect_ff)

        # Verify boundary with GQA factor 4: 8*4 == 32 (True), 9*4 == 36 (False).
        for q_len, expect_ff in ((8, True), (9, False)):
            q = mx.random.normal((1, 16, q_len, 16), dtype=mx.bfloat16)
            k = mx.random.normal((1, 4, 20, 16), dtype=mx.bfloat16)
            v = mx.random.normal((1, 4, 20, 16), dtype=mx.bfloat16)
            _ = attn._sdpa(q, k, v, None)
            assert calls[-1] == (q_len, 4, expect_ff)

        # _force_fused=False never passes force_fused even at q_len=1.
        attn._force_fused = False
        q1 = mx.random.normal((1, 16, 1, 16), dtype=mx.bfloat16)
        k1 = mx.random.normal((1, 2, 20, 16), dtype=mx.bfloat16)
        v1 = mx.random.normal((1, 2, 20, 16), dtype=mx.bfloat16)
        _ = attn._sdpa(q1, k1, v1, None)
        assert calls[-1] == (1, 8, False)

        # CPU device never passes force_fused even when _force_fused=True.
        attn._force_fused = True
        monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
        _ = attn._sdpa(q1, k1, v1, None)
        assert calls[-1] == (1, 8, False)
    finally:
        mx.set_default_device(prev_dev)


def test_fs_1jeh_qsa_end_to_end_forward_parity_for_qlen_1_4_5_8_16(monkeypatch) -> None:
    """Full Qwen4SparseAttention forward passes q_len=1,4,5,8,16 cleanly with 0.0 ULP parity."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(23)
        attn = Qwen4SparseAttention(
            hidden_size=64,
            n_heads=16,
            n_kv_heads=2,
            head_dim=16,
            index_heads=2,
            index_head_dim=8,
            compress_ratio=4,
            block_topk=8,
        )
        real_sdpa = mx.fast.scaled_dot_product_attention
        seen: list[tuple[int, int, bool]] = []

        def _guarded_sdpa(q, k, v, *, scale, mask=None, **kwargs):
            q_len = int(q.shape[2])
            gqa = int(q.shape[1]) // int(k.shape[1])
            has_ff = bool(kwargs.get("force_fused", False))
            if has_ff and q_len * gqa > 32:
                raise ValueError(
                    f"vector attention kernel requires q_len * gqa <= 32; got {q_len} * {gqa}"
                )
            seen.append((q_len, gqa, has_ff))
            return real_sdpa(q, k, v, scale=scale, mask=mask)

        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", _guarded_sdpa)
        monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)

        for q_len, expect_ff in ((1, True), (4, True), (5, False), (8, False), (16, False)):
            x = mx.random.normal((1, q_len, 64), dtype=mx.bfloat16)
            attn._force_fused = False
            ref = attn(x)
            seen.clear()
            attn._force_fused = True
            got = attn(x)
            assert _raw_u16(got) == _raw_u16(ref)
            assert seen == [(q_len, 8, expect_ff)]
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 2. fs-0a03: Adaptive acceptance-rate circuit breaker for B=1 MTP auto mode
# ---------------------------------------------------------------------------


def test_fs_0a03_breaker_config_and_state_machine() -> None:
    """Chip-aware thresholds and deterministic breaker transitions behave cleanly."""
    a10_staged = recommended_mtp_breaker_config(
        has_grammar=False, single_submission=False, hw=_apple10_hw()
    )
    a10_single = recommended_mtp_breaker_config(
        has_grammar=False, single_submission=True, hw=_apple10_hw()
    )
    a10_json = recommended_mtp_breaker_config(
        has_grammar=True, single_submission=False, hw=_apple10_hw()
    )
    a9_staged = recommended_mtp_breaker_config(
        has_grammar=False, single_submission=False, hw=_apple9_hw()
    )
    a9_json = recommended_mtp_breaker_config(
        has_grammar=True, single_submission=False, hw=_apple9_hw()
    )

    assert a10_staged.min_rounds >= 4
    assert a10_staged.min_tokens_per_round > a10_single.min_tokens_per_round >= 1.9
    assert a10_staged.min_tokens_per_round > a9_staged.min_tokens_per_round
    assert a10_json.min_rounds >= 6
    assert a10_json.min_tokens_per_round < a10_staged.min_tokens_per_round
    assert a9_json.min_tokens_per_round < a9_staged.min_tokens_per_round

    # Invalid configs fail fast.
    with pytest.raises(ValueError):
        MtpCircuitBreakerConfig(min_rounds=0)
    with pytest.raises(ValueError):
        MtpCircuitBreakerConfig(min_tokens_per_round=0.5)

    # Low-accept prose (avg 1.95 tok/round on Apple10 two_sync_staged): trips after warmup.
    br_prose = _MtpCircuitBreaker(a10_staged)
    # 3 rounds below warmup never trip.
    for acc in (1, 1, 0):
        assert br_prose.observe(3, acc) is False
    # Round 4: [2, 2, 1, 2] -> trailing 1.75 < 2.15 -> trips!
    assert br_prose.observe(3, 1) is True
    assert br_prose.tripped is True
    assert br_prose.trip_round == 4
    assert br_prose.trip_reason == "below_breakeven"

    # High-accept constrained JSON with occasional 0-accept value round never trips.
    br_json = _MtpCircuitBreaker(a10_json)
    for acc in (3, 3, 0, 3, 2, 3, 0, 3, 3, 2):
        assert br_json.observe(3, acc) is False
    assert br_json.tripped is False

    # High-accept start followed by sustained 0-accept streak trips on zero_accept_streak.
    br_shift = _MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=4, window_size=12, min_tokens_per_round=1.5, max_zero_accept_streak=4
        )
    )
    for _ in range(6):
        assert br_shift.observe(3, 3) is False
    assert br_shift.observe(3, 0) is False
    assert br_shift.observe(3, 0) is False
    assert br_shift.observe(3, 0) is False
    assert br_shift.observe(3, 0) is True
    assert br_shift.trip_reason == "zero_accept_streak"


def test_fs_0a03_speculative_true_vs_auto_and_constrained_json(tmp_path, monkeypatch) -> None:
    """Verify: (a) speculative=True never trips, (b) auto trips on low accept with 100% parity, (c) auto stays ON for JSON."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        import fast_qwen4.mtp as mtp_mod

        tok_dir = _make_toy_tokenizer_dir(tmp_path)
        tok = Qwen4Tokenizer(tok_dir)
        vocab = tok.mapped_vocab_size
        cfg = _tiny_cfg(vocab, tok.eos_token_id)

        monkeypatch.setattr(mtp_mod, "probe_host_hardware", _apple10_hw)
        clear_mtp_probe_cache()

        # --- (a) & (b): Low-acceptance unconstrained prose (0% and ~32% accept) ---
        prompt = [5, 6, 7]
        target_seq = [10 + (i % 25) for i in range(40)]

        for label, draft_fn_builder in (
            (
                "zero_accept",
                lambda seq: (lambda step, _tok: _onehot((seq[(step - len(prompt)) % len(seq)] + 3) % 40, vocab)),
            ),
            (
                "prose_32pct_accept",
                # Accept 1 of every 3 steps (matches Base M5 rung1_prose 32% accept -> ~1.95 tok/round)
                lambda seq: (
                    lambda step, _tok: _onehot(
                        seq[(step - len(prompt)) % len(seq)]
                        if ((step - len(prompt)) % 3 == 0)
                        else (seq[(step - len(prompt)) % len(seq)] + 5) % 40,
                        vocab,
                    )
                ),
            ),
        ):
            def _t_fn(step, _tok, seq=target_seq):
                idx = (step - len(prompt)) % len(seq)
                return _onehot(seq[idx], vocab)

            d_fn = draft_fn_builder(target_seq)

            model = _ScriptedModel(cfg, target_fn=_t_fn, draft_fn=d_fn)
            eng = FastQwen4Engine(model=model, tokenizer=tok, load_mtp="auto")

            # Baseline B=1 (speculative=False)
            res_off = eng.generate(prompt, max_tokens=22, speculative=False, loop_abort=False)
            assert eng.last_mtp_stats is None

            # (a) Explicit speculative=True NEVER trips circuit breaker!
            model.verify_calls.clear()
            model.ordinary_forward_calls = 0
            res_on = eng.generate(prompt, max_tokens=22, speculative=True, loop_abort=False)
            stats_on = dict(eng.last_mtp_stats)
            assert res_on.token_ids == res_off.token_ids, f"{label}: speculative=True parity mismatch"
            assert res_on.text == res_off.text
            assert res_on.finish_reason == res_off.finish_reason
            assert stats_on["circuit_breaker_enabled"] is False
            assert stats_on["circuit_breaker_tripped"] is False
            assert stats_on["rounds"] >= 8
            assert model.ordinary_forward_calls == 0

            # (b) speculative="auto" AND speculative=None trip breaker & switch cleanly to ordinary B=1!
            for auto_arg in ("auto", None):
                model.verify_calls.clear()
                model.ordinary_forward_calls = 0
                res_auto = eng.generate(
                    prompt, max_tokens=22, speculative=auto_arg, loop_abort=False
                )
                stats_auto = dict(eng.last_mtp_stats)
                assert res_auto.token_ids == res_off.token_ids, (
                    f"{label} ({auto_arg!r}): auto breaker parity mismatch"
                )
                assert res_auto.text == res_off.text
                assert res_auto.finish_reason == res_off.finish_reason
                assert stats_auto["circuit_breaker_enabled"] is True
                assert stats_auto["circuit_breaker_tripped"] is True
                assert stats_auto["circuit_breaker_trip_round"] is not None
                assert stats_auto["circuit_breaker_trip_round"] >= 4
                assert stats_auto["rounds"] == stats_auto["circuit_breaker_trip_round"]
                assert len(model.verify_calls) == stats_auto["rounds"]
                assert stats_auto["ordinary_steps"] > 0
                assert model.ordinary_forward_calls == stats_auto["ordinary_steps"]

            # Invalid speculative string raises ValueError
            with pytest.raises(ValueError, match="speculative"):
                eng.generate(prompt, max_tokens=8, speculative="invalid_mode")

        # --- (c): High-acceptance constrained JSON stays active (never trips breaker!) ---
        schema = {
            "type": "object",
            "properties": {
                "status": {"type": "string"},
                "name": {"type": "string"},
                "value": {"type": "string"},
            },
            "required": ["status", "name", "value"],
            "additionalProperties": False,
        }
        json_text = '{"status":"ok","name":"alpha_beta_gamma","value":"delta_epsilon_zeta"}'
        json_ids = list(tok.encode(json_text)) + [tok.eos_token_id]
        assert len(json_ids) >= 35

        def _json_target(step, _tok):
            rel = step - len(prompt)
            tid = json_ids[rel] if 0 <= rel < len(json_ids) else tok.eos_token_id
            return _onehot(tid, vocab)

        # High-acceptance drafter (~90% exact match with target JSON tokens)
        def _json_draft(step, _tok):
            rel = step - len(prompt)
            if 0 <= rel < len(json_ids):
                tid = json_ids[rel] if (rel % 10 != 7) else (json_ids[rel] + 1) % (vocab - 2)
            else:
                tid = tok.eos_token_id
            return _onehot(tid, vocab)

        model_j = _ScriptedModel(cfg, target_fn=_json_target, draft_fn=_json_draft)
        eng_j = FastQwen4Engine(model=model_j, tokenizer=tok, load_mtp="auto")

        res_j_off = eng_j.generate(
            prompt, max_tokens=80, json_schema=schema, speculative=False
        )
        assert res_j_off.valid_schema is True
        assert res_j_off.finish_reason == "stop"

        res_j_auto = eng_j.generate(
            prompt, max_tokens=80, json_schema=schema, speculative="auto"
        )
        stats_j = dict(eng_j.last_mtp_stats)
        assert res_j_auto.token_ids == res_j_off.token_ids
        assert res_j_auto.text == res_j_off.text
        assert res_j_auto.finish_reason == res_j_off.finish_reason
        assert res_j_auto.valid_schema is True
        assert stats_j["mode"] == "constrained_walker"
        assert stats_j["circuit_breaker_enabled"] is True
        assert stats_j["circuit_breaker_tripped"] is False
        assert stats_j["rounds"] >= 6
        assert stats_j["ordinary_steps"] == 0

        # --- (d): Post-trip stop-token termination parity ---
        stop_seq = [10, 11, 12, 13, 14, 15, 16, 17, tok.eos_token_id]

        def _stop_t(step, _tok):
            rel = step - len(prompt)
            tid = stop_seq[rel] if 0 <= rel < len(stop_seq) else tok.eos_token_id
            return _onehot(tid, vocab)

        def _stop_d(step, _tok):
            return _onehot(25, vocab)  # always wrong -> trips on round 4, hits EOS in ordinary B=1!

        model_s = _ScriptedModel(cfg, target_fn=_stop_t, draft_fn=_stop_d)
        eng_s = FastQwen4Engine(model=model_s, tokenizer=tok, load_mtp="auto")
        r_s_off = eng_s.generate(prompt, max_tokens=20, speculative=False)
        r_s_auto = eng_s.generate(prompt, max_tokens=20, speculative="auto")
        assert r_s_auto.token_ids == r_s_off.token_ids
        assert r_s_auto.finish_reason == r_s_off.finish_reason == "stop"
        assert eng_s.last_mtp_stats["circuit_breaker_tripped"] is True
        assert eng_s.last_mtp_stats["ordinary_steps"] >= 3
    finally:
        clear_mtp_probe_cache()
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 3. fs-di5e: 0.0 ULP exact multi-row QMV (3/5/6-bit) & fused exact verify
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [3, 5, 6])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_fs_di5e_multi_row_qmv_356_bit_exact(bits: int, group_size: int) -> None:
    """multi_row_qmv_exact_bf16 matches single-row mx.quantized_matmul at 0.0 ULP for 3/5/6-bit."""
    mx.random.seed(100 + bits * 10 + group_size)
    # Cover vpt=16 fast (in_d=512, out_d>=8), vpt=8 plain (in_d=256 and out_d<8), and odd out_d.
    for in_d, out_d in ((256, 64), (512, 1), (512, 4), (512, 260)):
        w_f = mx.random.normal((out_d, in_d), dtype=mx.bfloat16) * 0.1
        w, s, b = mx.quantize(w_f, group_size=group_size, bits=bits, mode="affine")
        for n_rows in (2, 3, 4, 5):
            x = mx.random.normal((1, n_rows, in_d), dtype=mx.bfloat16)
            got = multi_row_qmv_exact_bf16(
                x, w, s, b, group_size=group_size, bits=bits
            )
            assert got is not None
            ref = mx.concatenate(
                [
                    mx.quantized_matmul(
                        x[:, j : j + 1, :],
                        w,
                        s,
                        b,
                        transpose=True,
                        group_size=group_size,
                        bits=bits,
                    )
                    for j in range(n_rows)
                ],
                axis=1,
            )
            assert _raw_u16(got) == _raw_u16(ref), (
                f"0.0 ULP mismatch bits={bits} gs={group_size} {in_d}->{out_d} R={n_rows}"
            )


def _quantize_lin(mod: nn.Linear, bits: int, gs: int = 64) -> nn.QuantizedLinear:
    w_f = mx.random.normal(mod.weight.shape, dtype=mx.bfloat16) * 0.05
    w, s, b = mx.quantize(w_f, group_size=gs, bits=bits, mode="affine")
    out_d, in_d = mod.weight.shape
    ql = nn.QuantizedLinear(in_d, out_d, bias=False, group_size=gs, bits=bits, mode="affine")
    ql.weight, ql.scales, ql.biases = w, s, b
    return ql


def _quantize_exp(proj, bits: int = 3, gs: int = 64) -> None:
    w_f = mx.random.normal(proj.weight.shape, dtype=mx.bfloat16) * 0.05
    w, s, b = mx.quantize(w_f, group_size=gs, bits=bits, mode="affine")
    proj.weight, proj.scales, proj.biases = w, s, b
    proj.spec = {"group_size": gs, "bits": bits, "mode": "affine"}


@pytest.mark.parametrize("fp32_router", [False, True])
def test_fs_di5e_verify_fused_and_single_scan_gdn_bit_exact(fp32_router: bool) -> None:
    """Real-dim (H=2048) mixed 3/5/6/8-bit oQ3e-like verify_fused + 1-scan GDN is 0.0 ULP exact."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("Metal GPU required for fused BF16 verify_fused kernels")

    mx.random.seed(2026 + int(fp32_router))
    cfg = Qwen4Config(
        hidden_size=2048,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        hc_count=4,
        hc_lowrank=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=16,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        ple_layer_ids=[],
        vocab_size=256,
        indexer_budget=16,
        indexer_compress_ratio=4,
    )
    model = Qwen4LanguageModel(cfg, load_mtp=False, fp32_router=fp32_router)
    model.embed_tokens.weight = mx.random.normal((256, 2048), dtype=mx.bfloat16) * 0.05
    for layer in model.layers:
        for hc_attr, b_dn, b_inj, b_up in (
            ("attn_hyper_connection", 5, 6, 5),
            ("mlp_hyper_connection", 6, 6, 6),
        ):
            hc = getattr(layer, hc_attr)
            hc.input_mix_weight_down = _quantize_lin(hc.input_mix_weight_down, b_dn, 64)
            hc.block_inject_weight = _quantize_lin(hc.block_inject_weight, b_inj, 64)
            hc.input_mix_weight_up = _quantize_lin(hc.input_mix_weight_up, b_up, 64)
            hc.hc_norm.weight = mx.random.normal((8192,), dtype=mx.float32) * 0.05  # guard: allow-fp32
        if layer.is_linear:
            la = layer.linear_attn
            la.in_proj_qkv = _quantize_lin(la.in_proj_qkv, 5, 64)
            la.in_proj_z = _quantize_lin(la.in_proj_z, 8, 64)
            la.in_proj_b = _quantize_lin(la.in_proj_b, 8, 64)
            la.in_proj_a = _quantize_lin(la.in_proj_a, 8, 64)
            la.out_proj = _quantize_lin(la.out_proj, 8, 64)
            la.conv1d.weight = mx.random.normal(la.conv1d.weight.shape, dtype=mx.bfloat16) * 0.1
            la.A_log = mx.random.normal(la.A_log.shape, dtype=mx.float32) * 0.1  # guard: allow-fp32
            la.dt_bias = mx.random.normal(la.dt_bias.shape, dtype=mx.float32) * 0.1  # guard: allow-fp32
        else:
            sa = layer.self_attn
            sa.q_proj = _quantize_lin(sa.q_proj, 5, 64)
            sa.k_proj = _quantize_lin(sa.k_proj, 5, 64)
            sa.v_proj = _quantize_lin(sa.v_proj, 5, 64)
            sa.indexer.index_qk_proj = _quantize_lin(sa.indexer.index_qk_proj, 6, 64)
            sa.o_proj = _quantize_lin(sa.o_proj, 6, 64)
        mlp = layer.mlp
        mlp.gate.weight = mx.random.normal(mlp.gate.weight.shape, dtype=mx.bfloat16) * 0.05
        _quantize_exp(mlp.switch_mlp.gate_up_proj, 3, 64)
        _quantize_exp(mlp.switch_mlp.down_proj, 3, 64)
        mlp.shared_expert.gate_proj = _quantize_lin(mlp.shared_expert.gate_proj, 8, 128)
        mlp.shared_expert.up_proj = _quantize_lin(mlp.shared_expert.up_proj, 8, 128)
        mlp.shared_expert.down_proj = _quantize_lin(mlp.shared_expert.down_proj, 8, 128)
        mlp.shared_expert_gate = _quantize_lin(mlp.shared_expert_gate, 8, 64)

    model.hyper_connection_mixer.input_mix_weight_down = _quantize_lin(
        model.hyper_connection_mixer.input_mix_weight_down, 5, 64
    )
    model.hyper_connection_mixer.input_mix_weight_up = _quantize_lin(
        model.hyper_connection_mixer.input_mix_weight_up, 5, 64
    )
    model.hyper_connection_mixer.hc_norm.weight = (
        mx.random.normal((8192,), dtype=mx.float32) * 0.05  # guard: allow-fp32
    )
    w_h = mx.random.normal((256, 2048), dtype=mx.bfloat16) * 0.05
    wh, sh, bh = mx.quantize(w_h, group_size=64, bits=6, mode="affine")
    model.lm_head = HeadRows(wh, sh, bh, spec={"group_size": 64, "bits": 6, "mode": "affine"})
    model.pack(release_sources=True)
    mx.eval(model.parameters())  # guard: allow-eval

    prefix = [3, 14, 15, 9, 26, 53, 5, 89, 79, 32, 38, 46, 26, 43]
    cand_all = [11, 22, 33, 44, 55]

    for r_len in (1, 4, 5):
        cand = cand_all[:r_len]
        for keep_c in (0, 1, min(2, r_len), r_len):
            c_seq = model.make_cache(32, gdn_state_mode="fp32", kv_mode="bf16")
            c_ver = model.make_cache(32, gdn_state_mode="fp32", kv_mode="bf16")
            for pos, tid in enumerate(prefix):
                t_mx = mx.array([[tid]], dtype=mx.int32)
                p_mx = mx.array([[pos]], dtype=mx.int32)
                model.forward_hidden(t_mx, c_seq, position_ids=p_mx)
                model.forward_hidden(t_mx, c_ver, position_ids=p_mx)

            seq_m, seq_s, seq_am = [], [], []
            saved_conv = c_seq.layers[0].conv_state
            saved_rec = c_seq.layers[0].rec_state
            for j, tid in enumerate(cand):
                t_mx = mx.array([[tid]], dtype=mx.int32)
                p_mx = mx.array([[len(prefix) + j]], dtype=mx.int32)
                mj, sj = model.forward_hidden(
                    t_mx, c_seq, position_ids=p_mx, return_streams=True
                )
                _, amj = model.lm_head_argmax(mj[0, 0])
                seq_m.append(mj)
                seq_s.append(sj)
                seq_am.append(int(amj.item()))
                if j + 1 == keep_c:
                    saved_conv = c_seq.layers[0].conv_state
                    saved_rec = c_seq.layers[0].rec_state
            oracle_m = mx.concatenate(seq_m, axis=1)
            oracle_s = mx.concatenate(seq_s, axis=1)

            v_mx = mx.array([cand], dtype=mx.int32)
            v_pos = mx.arange(len(prefix), len(prefix) + r_len, dtype=mx.int32)[None, :]
            (vm, vs), am_mx, tx = model.forward_verify_mtp(
                v_mx, c_ver, position_ids=v_pos
            )
            tx.commit(keep_c, cand[:keep_c])

            assert _raw_u16(vm) == _raw_u16(oracle_m)
            assert _raw_u16(vs) == _raw_u16(oracle_s)
            assert [int(v) for v in am_mx[0].tolist()] == seq_am
            assert c_ver.layers[1].offsets[0] == len(prefix) + keep_c
            assert _raw_u16(c_ver.layers[0].conv_state) == _raw_u16(saved_conv)
            mx.eval(c_ver.layers[0].rec_state, saved_rec)  # guard: allow-eval
            assert np.array_equal(
                np.asarray(c_ver.layers[0].rec_state), np.asarray(saved_rec)
            )
