"""Pure-CPU tests for `fs-3u0l` adaptive 1024/2048 prefill chunking, defer-seal, and PrefixTree boundaries."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen3.engine import (
    FastQwen3Engine,
    _DEFAULT_PREFILL_CHUNK_HIGH_RAM,
    _DEFAULT_PREFILL_CHUNK_LOW_RAM,
)
from fast_qwen3.model import FastQwen3Model, GrowingKVCache
from fast_shared.prefix_tree import PrefixTree

from test_fast_qwen3_cpu import (
    _make_synthetic_qwen3_weights,
    _make_tiny_byte_tokenizer,
    _small_dense_cfg,
    _stub_healthy_host_memory,
)


def _build_tiny_engine(
    tmp_path: Path,
    *,
    prefix_cache_mb: int | str | None = "auto",
    kv_i8: bool | str = "q4_quarot",
) -> FastQwen3Engine:
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size)
    w = _make_synthetic_qwen3_weights(cfg)
    model = FastQwen3Model(cfg, w)
    return FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=prefix_cache_mb,
        kv_i8=kv_i8,
    )


def test_adaptive_prefill_chunk_size_policy_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_resolve_prefill_chunk_size` selects 2048 on high-RAM Apple10 dense and 1024 on Apple9 / low-RAM / MoE / tight UMA."""
    monkeypatch.delenv("FAST_SILICON_QWEN3_PREFILL_CHUNK", raising=False)

    eng = object.__new__(FastQwen3Engine)
    eng._is_low_ram = False
    eng._is_apple10 = False
    eng.model = SimpleNamespace(cfg=SimpleNamespace(is_moe=False, hidden_size=2560))

    assert _DEFAULT_PREFILL_CHUNK_HIGH_RAM == 2048
    assert _DEFAULT_PREFILL_CHUNK_LOW_RAM == 1024

    # Apple9 48 GB dense -> 1024 (avoids unfused D=256 score-matrix blowup & SLC spill)
    assert eng._resolve_prefill_chunk_size(32768, uma_headroom_bytes=20 << 30) == 1024
    # High-RAM Apple10 dense + healthy UMA -> 2048
    eng._is_apple10 = True
    assert eng._resolve_prefill_chunk_size(32768, uma_headroom_bytes=20 << 30) == 2048
    # Tight UMA (< 4 GiB) on high-RAM Apple10 -> drops to 1024
    assert eng._resolve_prefill_chunk_size(32768, uma_headroom_bytes=3 << 30) == 1024
    # Low-RAM 24 GB Apple10 host -> 1024
    eng._is_low_ram = True
    assert eng._resolve_prefill_chunk_size(32768, uma_headroom_bytes=10 << 30) == 1024
    # High-RAM Apple10 MoE -> 1024
    eng._is_low_ram = False
    eng.model = SimpleNamespace(cfg=SimpleNamespace(is_moe=True, hidden_size=2048))
    assert eng._resolve_prefill_chunk_size(32768, uma_headroom_bytes=20 << 30) == 1024
    # High-RAM Apple10 wide hidden (>= 4096) -> 1024
    eng.model = SimpleNamespace(cfg=SimpleNamespace(is_moe=False, hidden_size=4096))
    assert eng._resolve_prefill_chunk_size(32768, uma_headroom_bytes=20 << 30) == 1024
    # Env override honored, invalid values fall back cleanly
    monkeypatch.setenv("FAST_SILICON_QWEN3_PREFILL_CHUNK", "512")
    assert eng._resolve_prefill_chunk_size(32768, uma_headroom_bytes=20 << 30) == 512
    eng.model = SimpleNamespace(cfg=SimpleNamespace(is_moe=False, hidden_size=2560))
    for bad_env in ("abc", "0", "-1", "-128"):
        monkeypatch.setenv("FAST_SILICON_QWEN3_PREFILL_CHUNK", bad_env)
        assert eng._resolve_prefill_chunk_size(32768, uma_headroom_bytes=20 << 30) == 2048


def test_cold_prefill_uses_adaptive_chunk_and_defer_seal_with_uma_fallback_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cold B=1 q4_quarot prefill avoids 256-tok chunks + dequant churn, and falls back when UMA is tight."""
    _stub_healthy_host_memory(monkeypatch)
    monkeypatch.delenv("FAST_SILICON_DISABLE_KV_DEFER_SEAL", raising=False)
    monkeypatch.delenv("FAST_SILICON_QWEN3_PREFILL_CHUNK", raising=False)

    with mx.stream(mx.cpu):
        eng = _build_tiny_engine(tmp_path, prefix_cache_mb="auto", kv_i8="q4_quarot")
        eng._is_low_ram = False
        prompt_ids = [10 + (i % 60) for i in range(420)]

        # 1. Cold 1st sighting (`admission_min_hits=2` -> `should_write=False`):
        #    Must NOT chunk into 256-tok PrefixTree passes; runs in 1 adaptive chunk (`<= 2048`) with defer-seal!
        seen_chunk_lens: list[int] = []
        orig_fwd = eng.model.forward_hidden

        def _spy_fwd(tokens, cache, *args, **kwargs):  # type: ignore[no-untyped-def]
            if tokens is not None:
                seen_chunk_lens.append(int(tokens.shape[1]))
            return orig_fwd(tokens, cache, *args, **kwargs)

        eng.model.forward_hidden = _spy_fwd  # type: ignore[method-assign]
        cache1, h1, run1 = eng._prefill_single_with_caches(
            prompt_ids,
            prefix_snap=None,
            suffix_ids=prompt_ids,
            max_tokens=16,
        )
        assert seen_chunk_lens == [420]
        assert len(run1) == 420
        assert int(h1.shape[1]) == 129
        for entry in cache1:
            if isinstance(entry, GrowingKVCache) and entry._qcache is not None:
                assert entry._qcache.defer_seal_active is False
                assert entry._qcache._defer_k is None
                assert entry._qcache.offset == 420
                assert entry._qcache.sink_len == 8
                assert entry._qcache.n_sealed > 0

        # 2. Multi-chunk cold prefill (`chunk_size=128`, `len=300`, final remainder 44 tokens) with ample UMA headroom:
        #    Must execute 0 `fetch_dequantized()` calls during prefill, seal once at end, and match BF16 hidden tail!
        cache_def = eng.model.make_cache(kv_step=384, kv_i8="q4_quarot")
        deq_hits = [0]
        for entry in cache_def:
            if isinstance(entry, GrowingKVCache) and entry._qcache is not None:
                orig_fd = entry._qcache.fetch_dequantized

                def _spy_fd(*a, _orig=orig_fd, **kw):  # type: ignore[no-untyped-def]
                    deq_hits[0] += 1
                    return _orig(*a, **kw)

                entry._qcache.fetch_dequantized = _spy_fd  # type: ignore[method-assign]

        ids_300 = prompt_ids[:300]
        seen_chunk_lens.clear()
        h_def = eng._prefill_tail_chunked(
            cache_def,
            ids_300,
            chunk_size=128,
            keep_tail_hidden=129,
            uma_headroom_bytes=16 << 30,
        )
        assert seen_chunk_lens == [128, 128, 44]
        assert deq_hits[0] == 0
        assert int(h_def.shape[1]) == 129
        for entry in cache_def:
            if isinstance(entry, GrowingKVCache) and entry._qcache is not None:
                assert entry._qcache.defer_seal_active is False
                assert entry._qcache._defer_k is None
                assert entry._qcache.offset == 300

        # 3. Tight UMA headroom fallback (`uma_headroom_bytes=1024`, simulating 24 GB Base M5 >=64K):
        #    Must NOT enable defer-seal (0 `_defer_k` allocated), falls back to chunked quantized prefill cleanly!
        cache_tight = eng.model.make_cache(kv_step=384, kv_i8="q4_quarot")
        tight_deq_hits = [0]
        for entry in cache_tight:
            if isinstance(entry, GrowingKVCache) and entry._qcache is not None:
                orig_fd = entry._qcache.fetch_dequantized

                def _spy_fd_tight(*a, _orig=orig_fd, **kw):  # type: ignore[no-untyped-def]
                    tight_deq_hits[0] += 1
                    return _orig(*a, **kw)

                entry._qcache.fetch_dequantized = _spy_fd_tight  # type: ignore[method-assign]

        h_tight = eng._prefill_tail_chunked(
            cache_tight,
            ids_300,
            chunk_size=128,
            keep_tail_hidden=129,
            uma_headroom_bytes=1024,
        )
        assert tight_deq_hits[0] > 0
        assert int(h_tight.shape[1]) == 129
        for entry in cache_tight:
            if isinstance(entry, GrowingKVCache) and entry._qcache is not None:
                assert entry._qcache.defer_seal_active is False
                assert entry._qcache._defer_k is None
                assert entry._qcache.offset == 300

        # 4. Numerical parity: compare defer-seal vs BF16 reference hidden states AND subsequent decode step
        cache_bf16 = eng.model.make_cache(kv_step=384, kv_i8="bf16")
        h_bf16 = eng._prefill_tail_chunked(cache_bf16, ids_300, chunk_size=128, keep_tail_hidden=129)
        mx.eval(h_def, h_bf16, h_tight)
        # Defer-seal prefill runs exact BF16 attention during prefill -> matches BF16 reference closely!
        max_h_diff = float(mx.max(mx.abs(h_def.astype(mx.float32) - h_bf16.astype(mx.float32))).item())
        assert max_h_diff < 5e-2

        # Next decode token logits match across defer-seal and tight quantized caches
        next_tok = mx.array([[42]], dtype=mx.int32)
        hd_def = eng.model.forward_hidden(next_tok, cache_def)
        hd_bf = eng.model.forward_hidden(next_tok, cache_bf16)
        lg_def = eng.model.project_logits(hd_def)
        lg_bf = eng.model.project_logits(hd_bf)
        mx.eval(lg_def, lg_bf)
        assert int(mx.argmax(lg_def[0, 0]).item()) == int(mx.argmax(lg_bf[0, 0]).item())


def test_prefix_tree_should_write_preserves_256_boundaries_and_warm_tail_decouples_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PrefixTree `should_write=True` preserves exact 256-tok chunks while warm-tail `should_write=False` decouples."""
    _stub_healthy_host_memory(monkeypatch)
    monkeypatch.delenv("FAST_SILICON_DISABLE_KV_DEFER_SEAL", raising=False)

    with mx.stream(mx.cpu):
        # Explicit prefix_cache_mb=32 sets `admission_min_hits=1` -> `should_write=True` on 1st call!
        eng = _build_tiny_engine(tmp_path, prefix_cache_mb=32, kv_i8="q4_quarot")
        assert eng.prefix_tree is not None and eng.prefix_tree.chunk_tokens == 256

        seen_lens: list[int] = []
        orig_fwd = eng.model.forward_hidden

        def _spy_fwd(tokens, cache, *args, **kwargs):  # type: ignore[no-untyped-def]
            if tokens is not None:
                seen_lens.append(int(tokens.shape[1]))
            return orig_fwd(tokens, cache, *args, **kwargs)

        eng.model.forward_hidden = _spy_fwd  # type: ignore[method-assign]

        # 600-tok prompt = 2 full 256-tok PrefixTree chunks + 88-tok tail
        p1 = [15 + (i % 50) for i in range(600)]
        c1, h1, _ = eng._prefill_single_with_caches(p1, prefix_snap=None, suffix_ids=p1, max_tokens=16)
        mx.eval(h1)
        assert seen_lens == [256, 256, 88]
        assert eng.prefix_tree.node_count == 2
        assert eng.prefix_tree.snapshot_count >= 2
        assert all(
            (not e._qcache.defer_seal_active and e._qcache.offset == 600)
            for e in c1
            if isinstance(e, GrowingKVCache) and e._qcache is not None
        )

        # Now freeze PrefixTree writes (`should_write=False`) and send warm 512-tok prefix + 400-tok unique tail:
        # Must restore 512 tokens from PrefixTree and prefill the 400-tok tail in 1 decoupled pass (NOT 256+144)!
        monkeypatch.setattr(eng.prefix_tree, "should_write_snapshots", lambda: False)
        seen_lens.clear()
        p2 = p1[:512] + [70 + (i % 40) for i in range(400)]
        c2, h2, run2 = eng._prefill_single_with_caches(p2, prefix_snap=None, suffix_ids=p2, max_tokens=16)
        mx.eval(h2)
        assert eng.prefix_tree.hits >= 1
        assert len(run2) == 400
        assert seen_lens == [400]
        assert all(
            (not e._qcache.defer_seal_active and e._qcache.offset == 912)
            for e in c2
            if isinstance(e, GrowingKVCache) and e._qcache is not None
        )


def test_prefill_tail_chunked_exception_discards_deferred_and_first_token_logits_skips_seal_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify abort cleans up deferred BF16 buffers and `first_token_logits` discards without sealing."""
    _stub_healthy_host_memory(monkeypatch)
    monkeypatch.delenv("FAST_SILICON_DISABLE_KV_DEFER_SEAL", raising=False)

    with mx.stream(mx.cpu):
        eng = _build_tiny_engine(tmp_path, prefix_cache_mb=0, kv_i8="q4_quarot")

        # 1. Mid-prefill exception must discard deferred staging on every quantized KV layer
        cache_err = eng.model.make_cache(kv_step=256, kv_i8="q4_quarot")
        calls = [0]
        orig_fwd = eng.model.forward_hidden

        def _boom_on_second(tokens, cache, *args, **kwargs):  # type: ignore[no-untyped-def]
            calls[0] += 1
            if calls[0] == 2:
                raise RuntimeError("simulated mid-prefill abort")
            return orig_fwd(tokens, cache, *args, **kwargs)

        monkeypatch.setattr(eng.model, "forward_hidden", _boom_on_second)
        with pytest.raises(RuntimeError, match="simulated mid-prefill abort"):
            eng._prefill_tail_chunked(
                cache_err,
                [12 + (i % 40) for i in range(180)],
                chunk_size=64,
                uma_headroom_bytes=16 << 30,
            )
        for entry in cache_err:
            if isinstance(entry, GrowingKVCache) and entry._qcache is not None:
                assert entry._qcache.defer_seal_active is False
                assert entry._qcache._defer_k is None
                assert entry._qcache._defer_v is None
                assert entry._qcache.offset == 0

        # 2. `first_token_logits` passes `seal_after=False`, discards deferred buffers without sealing, and matches BF16
        monkeypatch.setattr(eng.model, "forward_hidden", orig_fwd)
        seal_calls = [0]
        discard_calls = [0]
        from fast_shared.kv_quant import QuantizedKVCache

        orig_seal = QuantizedKVCache.seal_deferred_prefill
        orig_discard = QuantizedKVCache.discard_deferred_prefill

        def _spy_seal(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            seal_calls[0] += 1
            return orig_seal(self, *args, **kwargs)

        def _spy_discard(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            discard_calls[0] += 1
            return orig_discard(self, *args, **kwargs)

        monkeypatch.setattr(QuantizedKVCache, "seal_deferred_prefill", _spy_seal)
        monkeypatch.setattr(QuantizedKVCache, "discard_deferred_prefill", _spy_discard)
        monkeypatch.setattr(eng, "_resolve_kv_i8", lambda _b, _c: "q4_quarot")
        lg_q4 = eng.first_token_logits(["Long context verification prompt " * 12])
        assert seal_calls[0] == 0
        assert discard_calls[0] >= 1

        monkeypatch.setattr(eng, "_resolve_kv_i8", lambda _b, _c: "bf16")
        lg_bf = eng.first_token_logits(["Long context verification prompt " * 12])
        assert lg_q4.shape == lg_bf.shape
        assert int(np.argmax(lg_q4[0])) == int(np.argmax(lg_bf[0]))


def test_prefill_tail_chunked_skips_defer_seal_for_kv_sketch_and_survives_rem1_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify caches with `kv_sketch_k` or active `_sketch` skip defer-seal and survive `len % chunk == 1` (`P0-1`)."""
    _stub_healthy_host_memory(monkeypatch)
    monkeypatch.delenv("FAST_SILICON_DISABLE_KV_DEFER_SEAL", raising=False)

    with mx.stream(mx.cpu):
        eng = _build_tiny_engine(tmp_path, prefix_cache_mb=0, kv_i8="q4_quarot")
        cache = eng.model.make_cache(kv_step=256, kv_i8="q4_quarot", kv_sketch_k=160)
        q_entries = [e for e in cache if isinstance(e, GrowingKVCache) and e._qcache is not None]
        assert q_entries

        begin_calls = [0]
        from fast_shared.kv_quant import QuantizedKVCache

        orig_begin = QuantizedKVCache.begin_deferred_prefill

        def _spy_begin(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            begin_calls[0] += 1
            return orig_begin(self, *args, **kwargs)

        monkeypatch.setattr(QuantizedKVCache, "begin_deferred_prefill", _spy_begin)

        # 129 tokens with chunk_size=64 -> chunks [64, 64, 1] (`len % chunk == 1`)
        ids_rem1 = [10 + (i % 50) for i in range(129)]
        out_h = eng._prefill_tail_chunked(
            cache,
            ids_rem1,
            chunk_size=64,
            keep_tail_hidden=1,
            defer_seal=True,
            uma_headroom_bytes=16 << 30,
        )
        mx.eval(out_h)
        assert begin_calls[0] == 0
        for e in q_entries:
            assert e._qcache is not None
            assert e._qcache.defer_seal_active is False
            assert e._qcache._defer_k is None
            assert e._qcache.offset == 129


def test_prefill_tail_chunked_mid_seal_exception_discards_remaining_and_clears_cache_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mid-seal exception discards all remaining deferred layers and clears MLX cache when large (`P1-3`)."""
    _stub_healthy_host_memory(monkeypatch)
    monkeypatch.delenv("FAST_SILICON_DISABLE_KV_DEFER_SEAL", raising=False)

    with mx.stream(mx.cpu):
        eng = _build_tiny_engine(tmp_path, prefix_cache_mb=0, kv_i8="q4_quarot")
        # Force clear_cache threshold to trigger on our tiny synthetic cache
        monkeypatch.setattr(eng, "_estimate_deferred_kv_bytes", lambda *_a, **_kw: 512 << 20)
        clear_calls = [0]
        orig_clear = getattr(mx, "clear_cache", None)

        def _spy_clear() -> None:
            clear_calls[0] += 1
            if callable(orig_clear):
                orig_clear()

        monkeypatch.setattr(mx, "clear_cache", _spy_clear)

        # Build a cache with 2 quantized KV layers so layer 0 failing still has layer 1 pending
        cache = eng.model.make_cache(kv_step=256, kv_i8="q4_quarot")
        extra_layer = GrowingKVCache(step=256, kv_i8="q4_quarot")
        q_entries = [e for e in cache if isinstance(e, GrowingKVCache) and e._qcache is not None]
        assert q_entries
        assert extra_layer._qcache is not None
        # Also test multi-layer discard by attaching extra_layer to cache list after model layers
        # (forward_hidden zips self.model.layers with cache, so extra_layer stays deferred with 0 writes
        #  until discarded in the except block!)
        cache_with_extra = list(cache) + [extra_layer]

        orig_seal = q_entries[0]._qcache.seal_deferred_prefill  # type: ignore[union-attr]

        def _boom_seal(*args: Any, **kwargs: Any) -> int:
            _ = (args, kwargs, orig_seal)
            raise RuntimeError("simulated OOM during seal")

        monkeypatch.setattr(q_entries[0]._qcache, "seal_deferred_prefill", _boom_seal)  # type: ignore[arg-type]

        with pytest.raises(RuntimeError, match="simulated OOM during seal"):
            eng._prefill_tail_chunked(
                cache_with_extra,
                [14 + (i % 45) for i in range(140)],
                chunk_size=64,
                defer_seal=True,
                uma_headroom_bytes=16 << 30,
            )

        assert clear_calls[0] >= 1
        assert q_entries[0]._qcache.defer_seal_active is False  # type: ignore[union-attr]
        assert q_entries[0]._qcache._defer_k is None  # type: ignore[union-attr]
        assert extra_layer._qcache.defer_seal_active is False
        assert extra_layer._qcache._defer_k is None
        assert extra_layer._qcache.offset == 0

        # Also verify mid-prefill abort triggers clear_cache when bf16_kv_bytes >= threshold
        clear_calls[0] = 0
        cache_abort = eng.model.make_cache(kv_step=256, kv_i8="q4_quarot")
        orig_fwd = eng.model.forward_hidden
        monkeypatch.setattr(
            eng.model,
            "forward_hidden",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("simulated mid-prefill boom")),
        )
        with pytest.raises(RuntimeError, match="simulated mid-prefill boom"):
            eng._prefill_tail_chunked(
                cache_abort,
                [14 + (i % 45) for i in range(140)],
                chunk_size=64,
                defer_seal=True,
                uma_headroom_bytes=16 << 30,
            )
        monkeypatch.setattr(eng.model, "forward_hidden", orig_fwd)
        assert clear_calls[0] >= 1

        # Verify `_prefill_tail_chunked` does NOT claim/seal an outer caller's pre-existing deferred session (`P2-3`)
        cache_outer = eng.model.make_cache(kv_step=256, kv_i8="q4_quarot")
        outer_q = [e._qcache for e in cache_outer if isinstance(e, GrowingKVCache) and e._qcache is not None]
        assert outer_q
        for qc in outer_q:
            assert qc.begin_deferred_prefill(expected_total_tokens=200) is True
        h_outer = eng._prefill_tail_chunked(
            cache_outer,
            [11 + (i % 40) for i in range(140)],
            chunk_size=64,
            defer_seal=True,
            uma_headroom_bytes=16 << 30,
        )
        mx.eval(h_outer)
        for qc in outer_q:
            assert qc.defer_seal_active is True
            assert qc.offset == 140
            qc.seal_deferred_prefill(eval_on_seal=True)
            assert qc.defer_seal_active is False and qc.offset == 140


