"""Pure-CPU spy, overlap, cache-lifecycle, and 0.0-ULP parity tests for fs-nsdh (9a90086 PLE cache + overlap in MTP)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.mtp_breaker import MtpCircuitBreakerConfig
from fast_qwen4 import (
    DeltaSlotCache,
    FastQwen4Engine,
    Qwen4Config,
    Qwen4LanguageModel,
    run_decode_mtp,
)
from fast_qwen4 import mtp as mtp_mod
from fast_qwen4 import ple as ple_mod
from fast_qwen4._head import HeadRows, lm_head_argmax_rows
from fast_qwen4.mtp import _MtpDraftTracker, clear_mtp_probe_cache
from fast_qwen4.ple import DiskBackedShardedEmbedding, NGramHasher, ZipfianPackedPLECache
from fast_qwen4.qsa import BatchQSAKVCache
from fast_qwen4.rolling import Qwen4B1State


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(37)
    clear_mtp_probe_cache()
    try:
        yield
    finally:
        clear_mtp_probe_cache()
        mx.synchronize()
        mx.set_default_device(previous)


def _small_ple_cfg(
    *,
    vocab_size: int = 64,
    hidden_size: int = 64,
    ple_embed_dim: int = 64,
    heads_per_ngram: int = 1,
    ngram_vocab_size_base: int = 31,
    vocab_divisor: int = 16,
    eos_id: int = 0,
    num_layers: int = 2,
    ple_layer_ids: list[int] | None = None,
) -> Qwen4Config:
    return Qwen4Config(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        num_hidden_layers=num_layers,
        layer_types=["linear_attention", "full_attention"][:num_layers],
        hc_count=2,
        hc_lowrank=32,
        ple_layer_ids=[2] if ple_layer_ids is None else ple_layer_ids,
        ple_embed_dim=ple_embed_dim,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=vocab_divisor,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=32,
        indexer_n_heads=2,
        indexer_budget=2,
        indexer_compress_ratio=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        eos_token_id=eos_id,
        bos_token_id=eos_id,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )


def _make_q4_ple_table(
    tmp_path: Path,
    cfg: Qwen4Config,
    *,
    subdir: str = "ple_q4",
    seed: int = 101,
    weight_scale: float | None = None,
    use_mmap: bool = True,
) -> DiskBackedShardedEmbedding:
    mx.random.seed(seed)
    out_dir = tmp_path / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    hasher = NGramHasher(
        vocab_size=cfg.vocab_size,
        ngram_size=cfg.ngram_size,
        heads_per_ngram=cfg.heads_per_ngram,
        vocab_size_base=cfg.ngram_vocab_size_base,
        ple_layer_index=0,
        eos_token_id=cfg.eos_id,
        vocab_divisor=cfg.make_ngram_vocab_size_divisible_by,
    )
    row_width = cfg.ple_embed_dim // hasher.ngram_heads
    assert row_width >= 32 and row_width % 32 == 0
    w = mx.random.normal((hasher.row_count, row_width)).astype(mx.bfloat16) * 0.25
    wq, sc, bi = mx.quantize(w, group_size=32, bits=4)
    tensors: dict[str, mx.array] = {
        "layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": wq,
        "layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales": sc,
        "layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases": bi,
    }
    if weight_scale is not None:
        tensors["layers.1.ple.ple_embedding.ngram_embedding.weight_scale"] = mx.array(
            [weight_scale], dtype=mx.bfloat16
        )
    mx.save_safetensors(str(out_dir / "part-0.safetensors"), tensors)
    return DiskBackedShardedEmbedding(
        out_dir,
        hasher=hasher,
        use_mmap=use_mmap,
        row_width=row_width,
        workers=2,
    )


def _raw_bf16_u16(arr: mx.array) -> np.ndarray:
    mx.eval(arr)
    return np.asarray(arr.astype(mx.bfloat16).view(mx.uint16))


class _FakeMatcher:
    """Deterministic grammar matcher supporting configurable forced-token runs."""

    def __init__(
        self,
        *,
        ff_schedule: dict[int, list[int]] | None = None,
        valid_tokens: set[int] | None = None,
        stop_after: int = 100,
    ) -> None:
        self.ff_schedule = dict(ff_schedule or {})
        self.valid_tokens = valid_tokens
        self.stop_after = int(stop_after)
        self.consumed: list[int] = []

    def is_stopped(self) -> bool:
        return len(self.consumed) >= self.stop_after

    def is_accepting(self) -> bool:
        return self.is_stopped()

    def validate_tokens(self, tokens: list[int]) -> bool:
        if self.valid_tokens is None:
            return all(t >= 0 for t in tokens)
        return all(t in self.valid_tokens for t in tokens)

    def consume_token(self, tok: int) -> bool:
        if not self.validate_tokens([tok]):
            return False
        self.consumed.append(int(tok))
        return True

    def try_consume_tokens(self, tokens: list[int]) -> int:
        n = 0
        for tok in tokens:
            if not self.consume_token(int(tok)):
                break
            n += 1
        return n

    def rollback(self, count: int) -> None:
        if count > 0:
            del self.consumed[-count:]

    def compute_ff_tokens(self) -> list[int]:
        return list(self.ff_schedule.get(len(self.consumed), []))


class _SpyMtpModel:
    """Minimal deterministic model spying on every `forward_verify_mtp` and `forward_hidden` call."""

    def __init__(
        self,
        *,
        vocab_size: int = 32,
        hidden_size: int = 16,
        hc_count: int = 2,
        device_ple: bool = False,
        draft_tok: int = 7,
        target_tok: int = 9,
    ) -> None:
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            hc_count=hc_count,
            eos_id=0,
        )
        self.sample_indices = None
        self.active_vocab_size = vocab_size
        self._cold_lm_head = None
        self.layers = [
            SimpleNamespace(is_linear=True, ple=None),
            SimpleNamespace(is_linear=False, ple=object()),
        ]
        self.ple_embeddings = {
            1: SimpleNamespace(is_device_readable=bool(device_ple))
        }
        self._draft_tok = int(draft_tok)
        self._target_tok = int(target_tok)
        self.verify_calls: list[dict[str, Any]] = []
        self.forward_hidden_calls: list[dict[str, Any]] = []

        # HeadRows returning deterministic logits peaked on draft_tok (tag==2) or target_tok (tag==1).
        owner = self

        class _Head(HeadRows):
            def __init__(self) -> None:
                super().__init__(mx.zeros((vocab_size, hidden_size), dtype=mx.bfloat16))

            def _logits_1d(self, row: mx.array) -> mx.array:
                tag = int(round(float(row[0].item())))
                winner = owner._draft_tok if tag == 2 else owner._target_tok
                vals = np.full(vocab_size, -4.0, dtype=np.float32)
                vals[winner] = 8.0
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

        class _StubMtp:
            def make_cache(self, cap: int, *, batch_size: int = 1, dtype=mx.bfloat16):
                return BatchQSAKVCache(
                    batch_size,
                    int(cap),
                    n_kv_heads=1,
                    head_dim=8,
                    dtype=dtype,
                )

            def __call__(self, emb, streams, *, cache, position_ids):
                t = int(emb.shape[1])
                cache.offsets[0] += t
                d_stream = mx.zeros((1, t, hc_count * hidden_size), dtype=mx.bfloat16)
                d_stream[:, :, 0] = 2.0
                return d_stream[:, :, :hidden_size], d_stream

        self.mtp = _StubMtp()

    def _activation_dtype(self):
        return mx.bfloat16

    def embed_tokens(self, inputs: mx.array) -> mx.array:
        b, t = int(inputs.shape[0]), int(inputs.shape[1])
        return mx.zeros((b, t, self.config.hidden_size), dtype=mx.bfloat16)

    def hyper_connection_mixer(self, streams: mx.array, *, exact: bool = True) -> mx.array:
        return streams[..., : self.config.hidden_size]

    def lm_head_argmax(self, hidden: mx.array, *, telemetry: bool = False, valid_mask=None):
        row = hidden.reshape(-1)
        logits = self.lm_head(row)
        idx = mx.argmax(logits).astype(mx.int32)
        return (row, idx, None) if telemetry else (row, idx)

    def make_cache(self, capacity: int = 64):
        return SimpleNamespace(
            layers=[
                SimpleNamespace(state_mode="fp32"),
                BatchQSAKVCache(1, capacity, n_kv_heads=1, head_dim=8, dtype=mx.bfloat16),
            ],
            ple_states={},
        )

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
        frame = inspect.currentframe()
        caller_line = frame.f_back.f_lineno if frame and frame.f_back else -1
        self.forward_hidden_calls.append(
            {
                "line": caller_line,
                "ple_packed_caches": ple_packed_caches,
                "host_token_ids": host_token_ids,
                "position_ids": position_ids,
                "t": int(inputs.shape[1]),
            }
        )
        t = int(inputs.shape[1])
        if cache is not None:
            for lc in cache.layers:
                if isinstance(lc, BatchQSAKVCache):
                    lc.offsets[0] += t
        streams = mx.zeros(
            (1, t, self.config.hc_count * self.config.hidden_size), dtype=mx.bfloat16
        )
        streams[:, :, 0] = 1.0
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
        tree_parent_ids=None,
        deferred_replay: bool = False,
    ):
        frame = inspect.currentframe()
        caller_line = frame.f_back.f_lineno if frame and frame.f_back else -1
        self.verify_calls.append(
            {
                "line": caller_line,
                "ple_packed_caches": ple_packed_caches,
                "host_token_ids": host_token_ids,
                "t": int(inputs.shape[1]),
            }
        )
        t = int(inputs.shape[1])
        qsa_saved = [
            (lc, int(lc.offsets[0]))
            for lc in cache.layers
            if isinstance(lc, BatchQSAKVCache)
        ]
        for lc, _ in qsa_saved:
            lc.offsets[0] += t
        streams = mx.zeros(
            (1, t, self.config.hc_count * self.config.hidden_size), dtype=mx.bfloat16
        )
        streams[:, :, 0] = 1.0
        mixed = streams[..., : self.config.hidden_size]
        am_mx = lm_head_argmax_rows(mixed, self.lm_head)

        class _Tx:
            def commit(self, keep_count: int, committed_token_ids=None) -> None:
                for lc, off in qsa_saved:
                    lc.offsets[0] = off + int(keep_count)

            def rollback(self) -> None:
                for lc, off in qsa_saved:
                    lc.offsets[0] = off

        return (mixed, streams), am_mx, _Tx()

    def close(self) -> None:
        pass


class _StubTokenizer:
    eos_token_id = 0
    endoftext_id = 0
    vocab_size = 32

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids)


def _make_spy_engine(model: _SpyMtpModel, sentinel_caches: dict[int, Any]) -> FastQwen4Engine:
    eng = FastQwen4Engine(model=model, tokenizer=_StubTokenizer(), prefix_cache_mb=0)
    eng._ple_packed_caches = sentinel_caches
    return eng


def _make_b1_state(
    model: _SpyMtpModel,
    *,
    remaining_tokens: int,
    next_position: int = 3,
    cache_offset: int = 3,
    helper: Any = None,
    matcher: Any = None,
) -> Qwen4B1State:
    cache = model.make_cache(64)
    for lc in cache.layers:
        if isinstance(lc, BatchQSAKVCache):
            lc.offsets[0] = cache_offset
    seed = mx.zeros((1, 1, model.config.hc_count * model.config.hidden_size), dtype=mx.bfloat16)
    seed[:, :, 0] = 1.0
    return Qwen4B1State(
        doc_index=0,
        phase="answer",
        cache=cache,
        next_position=next_position,
        last_streams=seed,
        context_ids=(1, 2, 3),
        output_ids=(),
        remaining_tokens=remaining_tokens,
        grammar=helper,
        matcher=matcher,
        rng=np.random.default_rng(0),
        temperature=0.0,
        top_p=1.0,
        stop_ids=frozenset({0}),
        loop_abort=False,
        telemetry=None,
    )


def _mtp_call_site_lines() -> tuple[set[int], set[int]]:
    """Return AST line numbers of all `forward_verify_mtp` and `forward_hidden` calls in `mtp.py`."""
    src = Path(mtp_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    verify_lines: set[int] = set()
    hidden_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "forward_verify_mtp":
                verify_lines.add(node.lineno)
                has_ple_kw = any(
                    (kw.arg == "ple_packed_caches")
                    or (
                        kw.arg is None
                        and isinstance(kw.value, ast.Name)
                        and kw.value.id == "ple_cache_kw"
                    )
                    for kw in node.keywords
                )
                assert has_ple_kw, f"forward_verify_mtp at mtp.py:{node.lineno} missing ple_packed_caches"
            elif node.func.attr == "forward_hidden":
                hidden_lines.add(node.lineno)
                has_ple_kw = any(
                    (kw.arg == "ple_packed_caches")
                    or (
                        kw.arg is None
                        and isinstance(kw.value, ast.Name)
                        and kw.value.id in ("ple_cache_kw", "ple_hidden_kw")
                    )
                    for kw in node.keywords
                )
                assert has_ple_kw, f"forward_hidden at mtp.py:{node.lineno} missing ple_packed_caches"
    return verify_lines, hidden_lines


def test_all_six_forward_verify_mtp_sites_and_cb_forward_hidden_pass_ple_packed_caches() -> None:
    """Dynamically hit ALL 6 `forward_verify_mtp` sites + CB `forward_hidden` and assert non-None `ple_packed_caches`."""
    expected_verify_lines, expected_hidden_lines = _mtp_call_site_lines()
    assert len(expected_verify_lines) == 6
    assert len(expected_hidden_lines) == 1

    sentinel = {1: object()}
    observed_verify_lines: set[int] = set()
    observed_hidden_lines: set[int] = set()

    # 1) Unconstrained two_sync_staged branch + ordinary `k_eff < 1` tail step:
    m_staged = _SpyMtpModel(device_ple=False, draft_tok=7, target_tok=9)
    with _make_spy_engine(m_staged, sentinel) as eng:
        st = _make_b1_state(m_staged, remaining_tokens=3)
        run_decode_mtp(eng, st, draft_k=2)
    assert len(m_staged.verify_calls) >= 2
    for call in m_staged.verify_calls:
        assert call["ple_packed_caches"] is sentinel
        observed_verify_lines.add(call["line"])

    # 2) Unconstrained single_submission branch:
    m_single = _SpyMtpModel(device_ple=True, draft_tok=7, target_tok=9)
    with _make_spy_engine(m_single, sentinel) as eng:
        st = _make_b1_state(m_single, remaining_tokens=4)
        run_decode_mtp(eng, st, draft_k=2, require_single_submission=True)
    assert m_single.verify_calls
    for call in m_single.verify_calls:
        assert call["ple_packed_caches"] is sentinel
        observed_verify_lines.add(call["line"])

    # 3) Constrained walker branch + long-FF prefix flush branch:
    #    Step 0 consumes token 9 (len(consumed)==1). Round 1 picks 9 at mismatch (len==2),
    #    then splices 5 forced tokens [11, 12, 13, 14, 15] -> next_pending has 6 tokens
    #    (>= MAX_MTP_VERIFY_ROWS==5) so round 2 triggers the FF prefix flush!
    m_ff = _SpyMtpModel(device_ple=False, draft_tok=7, target_tok=9)
    matcher_ff = _FakeMatcher(ff_schedule={2: [11, 12, 13, 14, 15]})
    helper_stub = SimpleNamespace(
        upfront_ff=(),
        pick_valid_token=lambda _m, _adj, argmax, **_kw: (int(argmax), False),
    )
    with _make_spy_engine(m_ff, sentinel) as eng:
        st = _make_b1_state(m_ff, remaining_tokens=10, helper=helper_stub, matcher=matcher_ff)
        run_decode_mtp(eng, st, draft_k=2, ff_splice=True)
    assert len(m_ff.verify_calls) >= 2
    for call in m_ff.verify_calls:
        assert call["ple_packed_caches"] is sentinel
        observed_verify_lines.add(call["line"])

    # 4) Post-circuit-breaker multi-token pending FF tail branch:
    #    Round 1 mismatches (0 accepted drafts -> trips min_rounds=1 breaker) AND splices
    #    2 forced tokens [12, 13] -> pending_tokens has length 3 (> 1), hitting the multi-token CB branch.
    m_cb_multi = _SpyMtpModel(device_ple=False, draft_tok=7, target_tok=9)
    matcher_cb = _FakeMatcher(ff_schedule={2: [12, 13]})
    fast_trip = MtpCircuitBreakerConfig(
        min_rounds=1, window_size=1, min_tokens_per_round=10.0, max_zero_accept_streak=1
    )
    with _make_spy_engine(m_cb_multi, sentinel) as eng:
        st = _make_b1_state(
            m_cb_multi, remaining_tokens=8, helper=helper_stub, matcher=matcher_cb
        )
        run_decode_mtp(
            eng,
            st,
            draft_k=2,
            breaker_config=fast_trip,
            ff_splice=True,
        )
        assert eng.last_mtp_stats["circuit_breaker_tripped"] is True
    for call in m_cb_multi.verify_calls:
        assert call["ple_packed_caches"] is sentinel
        observed_verify_lines.add(call["line"])

    # 5) Post-circuit-breaker single-token pending branch (`not pos_matches_cache`):
    m_cb_single = _SpyMtpModel(device_ple=False, draft_tok=7, target_tok=9)
    with _make_spy_engine(m_cb_single, sentinel) as eng:
        st = _make_b1_state(
            m_cb_single,
            remaining_tokens=6,
            next_position=10,
            cache_offset=3,  # forces pos_matches_cache == False
        )
        run_decode_mtp(eng, st, draft_k=2, breaker_config=fast_trip)
        assert eng.last_mtp_stats["circuit_breaker_tripped"] is True
    assert m_cb_single.forward_hidden_calls
    for call in m_cb_single.forward_hidden_calls:
        assert call["ple_packed_caches"] is sentinel
        assert call["position_ids"] is not None
        observed_hidden_lines.add(call["line"])
    for call in m_cb_single.verify_calls:
        assert call["ple_packed_caches"] is sentinel
        observed_verify_lines.add(call["line"])

    assert observed_verify_lines == expected_verify_lines, (
        f"Missing forward_verify_mtp sites: {expected_verify_lines - observed_verify_lines}"
    )
    assert observed_hidden_lines == expected_hidden_lines, (
        f"Missing forward_hidden sites: {expected_hidden_lines - observed_hidden_lines}"
    )


def test_forward_verify_mtp_next_needs_ple_async_eval_overlap_fused_and_unfused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `next_needs_ple` fires `mx.async_eval` before Layer-1 CPU PLE lookup in unfused, fused, and L=0/1 verify."""
    # --- A. Unfused verify path (`use_fused_verify=False`) ---
    cfg = _small_ple_cfg(vocab_size=64, hidden_size=32, ple_embed_dim=32, num_layers=2)
    model = Qwen4LanguageModel(cfg)
    events: list[str] = []
    sentinel_cache = object()

    def _record_async(log: list[str]):
        def _spy(*args: Any) -> None:
            assert args and all(isinstance(x, mx.array) for x in args), (
                f"Expected non-empty mx.array args to mx.async_eval, got {args!r}"
            )
            log.append(f"async_eval:{len(args)}")

        return _spy

    class _StubTable:
        is_device_readable = True

        def lookup_cpu(self, token_ids, prev_tokens=None, *, packed_cache=None):
            events.append(f"ple_lookup_cpu:cache={packed_cache is sentinel_cache}")
            return mx.zeros((*token_ids.shape, cfg.ple_embed_dim), dtype=mx.float32), None

        def lookup_device(self, token_ids, prev_tokens=None):
            events.append("ple_lookup_device")
            return mx.zeros((*token_ids.shape, cfg.ple_embed_dim), dtype=mx.float32)

    model.ple_embeddings[1] = _StubTable()

    class _StubLayer:
        def __init__(self, idx: int, *, is_linear: bool, ple: Any):
            self.idx = idx
            self.is_linear = is_linear
            self.ple = ple
            if is_linear:
                self.linear_attn = SimpleNamespace(state_mode=lambda m: m)

        def __call__(self, hidden, *_a, **_kw):
            events.append(f"layer_{self.idx}")
            return hidden

    model.layers[0] = _StubLayer(0, is_linear=True, ple=None)
    model.layers[1] = _StubLayer(1, is_linear=False, ple=SimpleNamespace(short_conv_state_len=9))
    cache = model.make_cache(16)
    toks_np = np.array([[1, 2, 3]], dtype=np.int32)
    toks_mx = mx.array(toks_np, dtype=mx.int32)

    with monkeypatch.context() as mp:
        mp.setattr(mx, "default_device", lambda: mx.Device(mx.gpu))
        mp.setattr(mx, "async_eval", _record_async(events))

        # Host-backed lookup -> async_eval fires after layer 0 BEFORE layer 1 lookup_cpu!
        events.clear()
        model.forward_verify_mtp(
            toks_mx,
            cache,
            host_token_ids=toks_np,
            ple_packed_caches={1: sentinel_cache},
        )
        assert events == ["layer_0", "async_eval:1", "ple_lookup_cpu:cache=True", "layer_1"]

        # Precomputed override -> no CPU lookup, no async_eval flush!
        events.clear()
        model.forward_verify_mtp(
            toks_mx,
            cache,
            host_token_ids=toks_np,
            ple_embeds_override={1: mx.zeros((1, 3, cfg.ple_embed_dim), dtype=mx.float32)},
        )
        assert events == ["layer_0", "layer_1"]

        # Single-submission device lookup (`host_token_ids=None`) -> no CPU lookup, no async_eval flush!
        events.clear()
        model.forward_verify_mtp(toks_mx, cache, host_token_ids=None)
        assert events == ["layer_0", "ple_lookup_device", "layer_1"]

    # On CPU device -> no async_eval flush!
    with monkeypatch.context() as mp:
        mp.setattr(mx, "async_eval", _record_async(events))
        events.clear()
        model.forward_verify_mtp(
            toks_mx,
            cache,
            host_token_ids=toks_np,
            ple_packed_caches={1: sentinel_cache},
        )
        assert events == ["layer_0", "ple_lookup_cpu:cache=True", "layer_1"]

    # --- B. Fused verify path (`use_fused_verify=True`: hidden=2048, hc=4, top_k=8, bf16, GPU+Metal) ---
    # Construct lightweight proxies invoking the real `Qwen4LanguageModel.forward_verify_mtp` method
    # without allocating 2048-dim weights, ensuring `use_fused_verify == True` is genuinely entered.
    fused_events: list[str] = []

    class _FusedStubLayer:
        def __init__(self, idx: int, *, is_linear: bool, ple: Any):
            self.idx = idx
            self.is_linear = is_linear
            self.ple = ple
            self.attn_hyper_connection = SimpleNamespace(
                hc_norm=mx.ones((2048,), dtype=mx.bfloat16)
            )
            if is_linear:
                self.linear_attn = SimpleNamespace(state_mode=lambda m: m)

        def verify_fused(self, hidden, normed, *_a, next_norm=None, **_kw):
            fused_events.append(f"verify_fused_{self.idx}")
            next_normed = (
                mx.zeros_like(hidden) if next_norm is not None else None
            )
            return hidden, next_normed

        def __call__(self, *_a, **_kw):
            raise AssertionError("Expected use_fused_verify=True path, not fallback layer.__call__")

    class _FusedTable:
        is_device_readable = True

        def lookup_cpu(self, token_ids, prev_tokens=None, *, packed_cache=None):
            fused_events.append(f"ple_lookup_cpu:cache={packed_cache is sentinel_cache}")
            return mx.zeros((*token_ids.shape, 32), dtype=mx.bfloat16), None

        def lookup_device(self, token_ids, prev_tokens=None):
            fused_events.append("ple_lookup_device")
            return mx.zeros((*token_ids.shape, 32), dtype=mx.bfloat16)

    class _FusedHead(HeadRows):
        def __init__(self) -> None:
            super().__init__(mx.zeros((16, 2048), dtype=mx.bfloat16))

        def __call__(self, x: mx.array) -> mx.array:
            return mx.zeros((*x.shape[:-1], 16), dtype=mx.bfloat16)

    def _make_fused_proxy(num_layers: int, ple_indices: set[int]) -> tuple[SimpleNamespace, SimpleNamespace]:
        layers = [
            _FusedStubLayer(
                idx,
                is_linear=(idx % 2 == 0),
                ple=object() if idx in ple_indices else None,
            )
            for idx in range(num_layers)
        ]
        cache_layers = [
            DeltaSlotCache("fp32")
            if layer.is_linear
            else BatchQSAKVCache(1, 16, n_kv_heads=1, head_dim=8, dtype=mx.bfloat16)
            for layer in layers
        ]
        proxy = SimpleNamespace(
            config=SimpleNamespace(hidden_size=2048, hc_count=4, num_experts_per_tok=8),
            layers=layers,
            ple_embeddings={idx: _FusedTable() for idx in ple_indices},
            embed_tokens=lambda inp: mx.zeros(
                (int(inp.shape[0]), int(inp.shape[1]), 2048), dtype=mx.bfloat16
            ),
            hyper_connection_mixer=SimpleNamespace(
                hc_norm=mx.ones((2048,), dtype=mx.bfloat16),
                mix_from_normed=lambda normed, exact=True: mx.zeros(
                    (int(normed.shape[0]), int(normed.shape[1]), 2048), dtype=mx.bfloat16
                ),
            ),
            lm_head=_FusedHead(),
        )
        proxy_cache = SimpleNamespace(layers=cache_layers, ple_states={})
        return proxy, proxy_cache

    from fast_qwen4 import model as model_mod

    fused_proxy, fused_cache = _make_fused_proxy(2, {1})
    with monkeypatch.context() as mp:
        mp.setattr(mx, "default_device", lambda: mx.Device(mx.gpu))
        mp.setattr(mx.metal, "is_available", lambda: True)
        mp.setattr(mx, "async_eval", _record_async(fused_events))
        mp.setattr(model_mod.b1, "hc_norm", lambda h, _w: h)

        # B1: Host-backed PLE lookup -> async_eval(hidden) [1 array since next_hc is None] before Layer 1 lookup_cpu.
        fused_events.clear()
        Qwen4LanguageModel.forward_verify_mtp(
            fused_proxy,
            toks_mx,
            fused_cache,
            host_token_ids=toks_np,
            ple_packed_caches={1: sentinel_cache},
        )
        assert fused_events == [
            "verify_fused_0",
            "async_eval:1",
            "ple_lookup_cpu:cache=True",
            "verify_fused_1",
        ]

        # B2: Precomputed ple_embeds_override -> no CPU lookup, no async_eval flush.
        fused_events.clear()
        Qwen4LanguageModel.forward_verify_mtp(
            fused_proxy,
            toks_mx,
            fused_cache,
            host_token_ids=toks_np,
            ple_embeds_override={1: mx.zeros((1, 3, 32), dtype=mx.bfloat16)},
        )
        assert fused_events == ["verify_fused_0", "verify_fused_1"]

        # B3: Single-submission device lookup (`host_token_ids=None`) -> no CPU lookup, no async_eval flush.
        fused_events.clear()
        Qwen4LanguageModel.forward_verify_mtp(
            fused_proxy,
            toks_mx,
            fused_cache,
            host_token_ids=None,
        )
        assert fused_events == ["verify_fused_0", "ple_lookup_device", "verify_fused_1"]

        # B4: 8-layer fused verify hits BOTH Layer-0 `next_needs_ple` (1 array) AND `(i + 1) % 8 == 0` with non-None `normed` (2 arrays).
        fused_proxy_8, fused_cache_8 = _make_fused_proxy(8, {1})
        fused_events.clear()
        Qwen4LanguageModel.forward_verify_mtp(
            fused_proxy_8,
            toks_mx,
            fused_cache_8,
            host_token_ids=toks_np,
            ple_packed_caches={1: sentinel_cache},
        )
        assert fused_events == [
            "verify_fused_0",
            "async_eval:1",
            "ple_lookup_cpu:cache=True",
            "verify_fused_1",
            "verify_fused_2",
            "verify_fused_3",
            "verify_fused_4",
            "verify_fused_5",
            "verify_fused_6",
            "verify_fused_7",
            "async_eval:2",
        ]

        # B5: Boundary layer counts L=0 and L=1 (both with and without PLE on layer 0) have no next layer -> zero async_eval.
        for num_layers, ple_set, expected in (
            (0, set(), []),
            (1, set(), ["verify_fused_0"]),
            (1, {0}, ["ple_lookup_cpu:cache=True", "verify_fused_0"]),
        ):
            proxy_edge, cache_edge = _make_fused_proxy(num_layers, ple_set)
            fused_events.clear()
            Qwen4LanguageModel.forward_verify_mtp(
                proxy_edge,
                toks_mx,
                cache_edge,
                host_token_ids=toks_np,
                ple_packed_caches={0: sentinel_cache},
            )
            assert fused_events == expected


def test_forward_verify_mtp_multitoken_batch_indexing_eviction_and_ple_fast_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify R=1..5 multi-token batch indexing, cache hit/miss/eviction, rollback, and `ple_fast` absent fallback at 0.0 ULP."""
    cfg = _small_ple_cfg(
        vocab_size=64,
        hidden_size=64,
        ple_embed_dim=64,
        heads_per_ngram=1,
        ngram_vocab_size_base=31,
        vocab_divisor=16,
        eos_id=0,
    )
    model = Qwen4LanguageModel(cfg, load_mtp=False)
    model.apply(lambda w: w.astype(mx.bfloat16))
    tbl = _make_q4_ple_table(tmp_path, cfg, subdir="ple_batch_parity", weight_scale=0.625)
    model.ple_embeddings[1] = tbl
    try:
        # Tiny 4-set (16-slot) cache forces collisions, hits, misses, and LRU evictions across R=1..5!
        tiny_budget = 4096 + 4 * 4 * (tbl.row_stride + 5)
        cache_cpp = ZipfianPackedPLECache.for_table(tbl, budget_bytes=tiny_budget)
        cache_py = ZipfianPackedPLECache.for_table(tbl, budget_bytes=tiny_budget)
        assert cache_cpp is not None and cache_py is not None
        assert cache_cpp.sets == 4 and cache_py.sets == 4

        kv_ref = model.make_cache(64)
        kv_cpp = model.make_cache(64)
        kv_py = model.make_cache(64)

        # Sequences span R=1..5 with duplicates, repeated tokens, and embedded EOS resets.
        batches = [
            [5],
            [5, 5],
            [7, 8, 7],
            [9, 0, 9, 10],
            [11, 12, 11, 12, 13],
            [14, 15, 16, 17, 18],
            [5, 7, 8, 7, 9],  # revisits earlier tokens after evictions
            [19, 20, 21, 22, 23],
            [11, 12, 11, 12, 13],
        ]
        pos = 0
        for step_idx, toks in enumerate(batches):
            r = len(toks)
            tok_np = np.asarray([toks], dtype=np.int32)
            tok_mx = mx.array(tok_np, dtype=mx.int32)
            pos_mx = mx.arange(pos, pos + r, dtype=mx.int32)[None, :]

            (m_ref, h_ref), am_ref, tx_ref = model.forward_verify_mtp(
                tok_mx, kv_ref, position_ids=pos_mx, host_token_ids=tok_np, ple_packed_caches=None
            )
            (m_cpp, h_cpp), am_cpp, tx_cpp = model.forward_verify_mtp(
                tok_mx,
                kv_cpp,
                position_ids=pos_mx,
                host_token_ids=tok_np,
                ple_packed_caches={1: cache_cpp},
            )
            with monkeypatch.context() as mp:
                mp.setattr(ple_mod, "ple_cache_probe_cpu", lambda *a, **kw: None)
                mp.setattr(ple_mod, "ple_cache_insert_cpu", lambda *a, **kw: None)
                mp.setattr(ple_mod, "ple_q4_g32_to_bf16_cpu", lambda *a, **kw: None)
                (m_py, h_py), am_py, tx_py = model.forward_verify_mtp(
                    tok_mx,
                    kv_py,
                    position_ids=pos_mx,
                    host_token_ids=tok_np,
                    ple_packed_caches={1: cache_py},
                )

            np.testing.assert_array_equal(_raw_bf16_u16(m_cpp), _raw_bf16_u16(m_ref))
            np.testing.assert_array_equal(_raw_bf16_u16(h_cpp), _raw_bf16_u16(h_ref))
            np.testing.assert_array_equal(_raw_bf16_u16(m_py), _raw_bf16_u16(m_ref))
            np.testing.assert_array_equal(_raw_bf16_u16(h_py), _raw_bf16_u16(h_ref))
            mx.eval(am_ref, am_cpp, am_py)
            np.testing.assert_array_equal(np.asarray(am_cpp), np.asarray(am_ref))
            np.testing.assert_array_equal(np.asarray(am_py), np.asarray(am_ref))

            # Alternate partial commits and full rollbacks to prove transactional parity.
            if step_idx % 3 == 2:
                tx_ref.rollback()
                tx_cpp.rollback()
                tx_py.rollback()
            else:
                keep_c = max(1, r - 1) if r > 1 else 1
                tx_ref.commit(keep_c, toks[:keep_c])
                tx_cpp.commit(keep_c, toks[:keep_c])
                tx_py.commit(keep_c, toks[:keep_c])
                pos += keep_c

        assert cache_cpp.hits > 0
        assert cache_cpp.misses > 0
        assert cache_cpp.evictions > 0
        assert cache_cpp.stats() == cache_py.stats()
        np.testing.assert_array_equal(cache_cpp.tags, cache_py.tags)
        np.testing.assert_array_equal(cache_cpp.age, cache_py.age)
        occupied = cache_cpp.tags != np.uint32(0xFFFFFFFF)
        np.testing.assert_array_equal(cache_cpp.payload[occupied], cache_py.payload[occupied])
    finally:
        model.close()


def test_mtp_generate_reuses_shared_ple_packed_cache_without_legacy_row_cache_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end `FastQwen4Engine.generate(speculative=True)` reuses `engine._ple_packed_caches` with 0.0 ULP parity."""
    cfg = _small_ple_cfg(
        vocab_size=64,
        hidden_size=64,
        ple_embed_dim=64,
        heads_per_ngram=1,
        ngram_vocab_size_base=31,
        vocab_divisor=16,
        eos_id=63,
    )
    model = Qwen4LanguageModel(cfg, load_mtp=True)
    model.apply(lambda w: w.astype(mx.bfloat16))
    # Give lm_head distinct random rows (and suppress EOS row 63) so MTP runs multiple full rounds.
    head_w = mx.random.normal((cfg.vocab_size, cfg.hidden_size), dtype=mx.bfloat16) * 0.5
    head_w[63] = mx.zeros((cfg.hidden_size,), dtype=mx.bfloat16)
    model.lm_head = HeadRows(head_w)
    tbl = _make_q4_ple_table(tmp_path, cfg, subdir="ple_e2e_mtp", seed=77)
    model.ple_embeddings[1] = tbl

    # Force Apple9 hardware probe so speculative=True selects K=4 on CPU test hosts.
    monkeypatch.setattr(
        mtp_mod,
        "probe_host_hardware",
        lambda: {
            "system": "Darwin",
            "machine": "arm64",
            "brand": "Apple M4 Pro",
            "gpu_family": "Apple9",
            "mlx_architecture": "applegpu_g16s",
            "metal_version": "Metal 4",
        },
    )
    clear_mtp_probe_cache()

    class _Tok:
        eos_token_id = 63
        endoftext_id = 63
        vocab_size = 64

        def decode(self, ids, skip_special_tokens=True):
            return ",".join(str(i) for i in ids)

    try:
        with FastQwen4Engine(model=model, tokenizer=_Tok(), prefix_cache_mb=0) as eng:
            # Prime shared cache and verify identity across prefill + MTP verify.
            shared = eng._get_ple_packed_caches()
            assert 1 in shared
            cache_obj = shared[1]

            # Record lookups during speculative decode specifically.
            out_mtp = eng.generate([3, 4, 5, 6], max_tokens=8, speculative=True, loop_abort=False)
            stats_after_mtp = cache_obj.stats()
            assert eng.last_mtp_stats is not None
            assert eng.last_mtp_stats["rounds"] >= 1
            assert stats_after_mtp["hits"] + stats_after_mtp["misses"] > 0
            # Legacy 65K Python OrderedDict `_row_cache` was NEVER touched because all calls used `ple_packed_caches`!
            assert len(tbl._row_cache) == 0
            # Same shared cache instance (zero duplicate RAM).
            assert eng._get_ple_packed_caches()[1] is cache_obj

            out_seq = eng.generate([3, 4, 5, 6], max_tokens=8, speculative=False, loop_abort=False)
            assert out_mtp.token_ids == out_seq.token_ids
            assert out_mtp.finish_reason == out_seq.finish_reason
    finally:
        model.close()


def test_run_decode_mtp_graceful_without_getter_and_explicit_empty_opt_out() -> None:
    """`run_decode_mtp` handles stub engines lacking `_get_ple_packed_caches` and explicit `ple_packed_caches={}`."""
    m = _SpyMtpModel(device_ple=False, draft_tok=7, target_tok=9)
    with _make_spy_engine(m, {1: object()}) as eng:
        # Explicit `{}` opts out without calling `_get_ple_packed_caches`.
        getter_called = False

        def _boom():
            nonlocal getter_called
            getter_called = True
            return {1: object()}

        eng._get_ple_packed_caches = _boom  # type: ignore[method-assign]
        st = _make_b1_state(m, remaining_tokens=3)
        run_decode_mtp(eng, st, draft_k=2, ple_packed_caches={})
        assert getter_called is False
        assert m.verify_calls
        assert all(c["ple_packed_caches"] is None for c in m.verify_calls)

    # Stub engine with no `_get_ple_packed_caches` attribute at all.
    m2 = _SpyMtpModel(device_ple=False, draft_tok=7, target_tok=9)
    with _make_spy_engine(m2, {}) as real_eng:
        class _MinimalEngine:
            def __init__(self, inner: FastQwen4Engine) -> None:
                self._lock = inner._lock
                self._closed = inner._closed
                self.model = inner.model
                self.tokenizer = inner.tokenizer
                self.new_to_old = inner.new_to_old
                self.old_to_new = inner.old_to_new
                self.last_mtp_stats = None
                self._choose = inner._choose
                self._decode = inner._decode

        stub_eng = _MinimalEngine(real_eng)
        st2 = _make_b1_state(m2, remaining_tokens=3)
        res = run_decode_mtp(stub_eng, st2, draft_k=2)  # type: ignore[arg-type]
        assert len(res.token_ids) == 3
        assert m2.verify_calls
        assert all(c["ple_packed_caches"] is None for c in m2.verify_calls)


def test_post_cb_pos_matches_cache_honors_explicit_ple_packed_caches() -> None:
    """Post-CB single-token `pos_matches_cache=True` honors explicit `{}` and custom `{1: custom}` without invoking `engine._decode`."""
    fast_trip = MtpCircuitBreakerConfig(
        min_rounds=1, window_size=1, min_tokens_per_round=10.0, max_zero_accept_streak=1
    )

    # A. Explicit `{}` opt-out: must NOT call `_get_ple_packed_caches()` or `_decode()`,
    #    and must call `model.forward_hidden` with `position_ids=None` (preserving fast B=1 path) and `ple_packed_caches=None`.
    m_empty = _SpyMtpModel(device_ple=False, draft_tok=7, target_tok=9)
    with _make_spy_engine(m_empty, {1: object()}) as eng:
        getter_calls = 0
        decode_calls = 0

        def _forbid_getter():
            nonlocal getter_calls
            getter_calls += 1
            raise AssertionError("_get_ple_packed_caches must not be called when ple_packed_caches={} is explicit")

        def _forbid_decode(*_a, **_kw):
            nonlocal decode_calls
            decode_calls += 1
            raise AssertionError("engine._decode must not be called when ple_packed_caches={} is explicit")

        eng._get_ple_packed_caches = _forbid_getter  # type: ignore[method-assign]
        eng._decode = _forbid_decode  # type: ignore[method-assign]
        st = _make_b1_state(m_empty, remaining_tokens=6, next_position=3, cache_offset=3)
        res = run_decode_mtp(
            eng, st, draft_k=2, breaker_config=fast_trip, ple_packed_caches={}
        )
        assert len(res.token_ids) == 6
        assert eng.last_mtp_stats["circuit_breaker_tripped"] is True
        assert getter_calls == 0
        assert decode_calls == 0
        assert m_empty.verify_calls
        assert all(c["ple_packed_caches"] is None for c in m_empty.verify_calls)
        assert m_empty.forward_hidden_calls
        assert all(c["ple_packed_caches"] is None for c in m_empty.forward_hidden_calls)
        assert all(c["position_ids"] is None for c in m_empty.forward_hidden_calls)

    # B. Explicit custom `{1: custom}` dict: passes `{1: custom}` to BOTH verify and post-CB `forward_hidden`
    #    with `position_ids=None`, never calling `_get_ple_packed_caches()` or `engine._decode()`.
    custom_caches = {1: object()}
    engine_caches = {1: object()}
    m_custom = _SpyMtpModel(device_ple=False, draft_tok=7, target_tok=9)
    with _make_spy_engine(m_custom, engine_caches) as eng:
        eng._get_ple_packed_caches = lambda: (_ for _ in ()).throw(  # type: ignore[method-assign]
            AssertionError("_get_ple_packed_caches must not be called when ple_packed_caches is explicit")
        )
        eng._decode = lambda *_a, **_kw: (_ for _ in ()).throw(  # type: ignore[method-assign]
            AssertionError("engine._decode must not be called when ple_packed_caches is explicit")
        )
        st = _make_b1_state(m_custom, remaining_tokens=6, next_position=3, cache_offset=3)
        res = run_decode_mtp(
            eng,
            st,
            draft_k=2,
            breaker_config=fast_trip,
            ple_packed_caches=custom_caches,
        )
        assert len(res.token_ids) == 6
        assert eng.last_mtp_stats["circuit_breaker_tripped"] is True
        assert m_custom.verify_calls
        assert all(c["ple_packed_caches"] is custom_caches for c in m_custom.verify_calls)
        assert m_custom.forward_hidden_calls
        assert all(c["ple_packed_caches"] is custom_caches for c in m_custom.forward_hidden_calls)
        assert all(c["position_ids"] is None for c in m_custom.forward_hidden_calls)


def test_ple_packed_caches_type_validation_magicmock_and_legacy_stub_signatures() -> None:
    """Validate non-dict TypeError, MagicMock engine filtering, and legacy stub signature compatibility."""
    fast_trip = MtpCircuitBreakerConfig(
        min_rounds=1, window_size=1, min_tokens_per_round=10.0, max_zero_accept_streak=1
    )

    # 1. Explicit non-dict `ple_packed_caches` fails fast with TypeError (even when remaining_tokens == 0).
    m = _SpyMtpModel(device_ple=False, draft_tok=7, target_tok=9)
    with _make_spy_engine(m, {1: object()}) as eng:
        for bad_val in (object(), [object()], "invalid", 42):
            st = _make_b1_state(m, remaining_tokens=0)
            with pytest.raises(TypeError, match="ple_packed_caches must be a dict or None"):
                run_decode_mtp(eng, st, draft_k=2, ple_packed_caches=bad_val)  # type: ignore[arg-type]

    # 2. MagicMock engine whose `_get_ple_packed_caches()` returns a non-dict `MagicMock` is ignored safely.
    m_mm = _SpyMtpModel(device_ple=False, draft_tok=7, target_tok=9)
    with _make_spy_engine(m_mm, {}) as real_eng:
        mm_eng = MagicMock()
        mm_eng._lock = real_eng._lock
        mm_eng._closed = False
        mm_eng.model = m_mm
        mm_eng.tokenizer = real_eng.tokenizer
        mm_eng.new_to_old = real_eng.new_to_old
        mm_eng.old_to_new = real_eng.old_to_new
        mm_eng._choose = real_eng._choose
        mm_eng._decode = real_eng._decode
        # `_get_ple_packed_caches()` returns a MagicMock instance (not a dict).
        assert not isinstance(mm_eng._get_ple_packed_caches(), dict)
        st = _make_b1_state(
            m_mm, remaining_tokens=6, next_position=10, cache_offset=3
        )
        res = run_decode_mtp(mm_eng, st, draft_k=2, breaker_config=fast_trip)
        assert len(res.token_ids) == 6
        assert m_mm.verify_calls
        assert all(c["ple_packed_caches"] is None for c in m_mm.verify_calls)
        assert m_mm.forward_hidden_calls
        assert all(c["ple_packed_caches"] is None for c in m_mm.forward_hidden_calls)

    # 3. Legacy stub model whose `forward_verify_mtp` and `forward_hidden` omit `ple_packed_caches`:
    #    - Auto-resolved caches degrade gracefully (omit kwarg rather than raising TypeError).
    #    - Explicit non-empty `ple_packed_caches={1: obj}` still fails loudly with TypeError.
    class _LegacyStubModel(_SpyMtpModel):
        def forward_hidden(
            self,
            inputs: mx.array,
            cache=None,
            *,
            host_token_ids=None,
            ple_embeds_override=None,
            position_ids=None,
            return_streams: bool = False,
        ):
            return super().forward_hidden(
                inputs,
                cache,
                host_token_ids=host_token_ids,
                ple_embeds_override=ple_embeds_override,
                position_ids=position_ids,
                return_streams=return_streams,
            )

        def forward_verify_mtp(
            self,
            inputs: mx.array,
            cache,
            *,
            position_ids=None,
            host_token_ids=None,
            ple_embeds_override=None,
            exact_order: bool = True,
            tree_parent_ids=None,
            deferred_replay: bool = False,
        ):
            return super().forward_verify_mtp(
                inputs,
                cache,
                position_ids=position_ids,
                host_token_ids=host_token_ids,
                ple_embeds_override=ple_embeds_override,
                exact_order=exact_order,
                tree_parent_ids=tree_parent_ids,
                deferred_replay=deferred_replay,
            )

    m_leg = _LegacyStubModel(device_ple=False, draft_tok=7, target_tok=9)
    with _make_spy_engine(m_leg, {1: object()}) as eng:
        # Auto-resolved dict on both pos_matches_cache=False and pos_matches_cache=True succeeds cleanly.
        for next_pos in (10, 3):
            st = _make_b1_state(
                m_leg, remaining_tokens=6, next_position=next_pos, cache_offset=3
            )
            res = run_decode_mtp(eng, st, draft_k=2, breaker_config=fast_trip)
            assert len(res.token_ids) == 6
        assert m_leg.verify_calls and m_leg.forward_hidden_calls

        # Explicit non-empty dict fails loudly on incompatible stub.
        st_explicit = _make_b1_state(m_leg, remaining_tokens=4)
        with pytest.raises(TypeError, match="ple_packed_caches"):
            run_decode_mtp(eng, st_explicit, draft_k=2, ple_packed_caches={1: object()})
