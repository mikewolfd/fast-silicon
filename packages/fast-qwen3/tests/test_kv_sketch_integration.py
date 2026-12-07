"""Integration tests for opt-in `Defl240-Q4-32B` + `Hist11Exact` + 4D zero-copy gather in `GrowingKVCache` (`fs-ka8h`, `fs-4ihr`)."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen3.model import GrowingKVCache
from fast_shared.kv_sketch import ROPE_QWEN35_D256


def _has_metal() -> bool:
    return bool(mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu)


def _apply_partial_rope_np(x_htd: np.ndarray, pos: np.ndarray) -> np.ndarray:
    inv = ROPE_QWEN35_D256.inv_freq_f64()
    ang = pos.astype(np.float64)[:, None] * inv[None, :]
    c = np.cos(ang).astype(np.float32)[None, :, :]
    s = np.sin(ang).astype(np.float32)[None, :, :]
    out = x_htd.astype(np.float32, copy=True)
    out[:, :, :32] = x_htd[:, :, :32] * c - x_htd[:, :, 32:64] * s
    out[:, :, 32:64] = x_htd[:, :, 32:64] * c + x_htd[:, :, :32] * s
    return out


def test_growing_kv_cache_sketch_validation_and_default_unchanged_cpu() -> None:
    """Verify opt-in validation and that default `kv_sketch_k=None` creates zero sketch state."""
    c_default = GrowingKVCache(step=256)
    assert c_default.kv_sketch_k is None
    assert c_default._sketch is None
    assert c_default.sketch_nbytes() == 0

    with pytest.raises(ValueError, match="kv_sketch_k must exceed"):
        GrowingKVCache(kv_sketch_k=64, kv_sketch_n_sinks=16, kv_sketch_n_local=128)

    # `fs-i7h3`: `GrowingKVCache` supports `kv_sketch_k` across `bf16`, `q8`, and `q4_quarot`
    for mode in ("q8", "q4_quarot"):
        c_q = GrowingKVCache(kv_i8=mode, kv_sketch_k=512)
        assert c_q.kv_mode == mode
        assert c_q.kv_sketch_k == 512
        assert c_q._qcache is not None


@pytest.mark.skipif(not _has_metal(), reason="Requires Apple Silicon Metal GPU")
def test_growing_kv_cache_hist11_sparse_needle_and_rewind_metal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify live `GrowingKVCache(kv_sketch_k=512)` recovers clustered needle via `Hist11Exact` + 4D gather and rewinds cleanly."""
    rng = np.random.default_rng(404)
    h_q, h_kv, d = 16, 4, 256
    pre_len = 2048
    scale = 1.0 / math.sqrt(d)

    c_true = rng.standard_normal((h_kv, d)).astype(np.float32) * 1.5
    e_true = rng.standard_normal((h_kv, d)).astype(np.float32)
    e_true /= np.linalg.norm(e_true, axis=1, keepdims=True)
    k_pre = (
        c_true[:, None, :]
        + rng.standard_normal((h_kv, pre_len, 1)).astype(np.float32) * 0.9 * e_true[:, None, :]
        + rng.standard_normal((h_kv, pre_len, d)).astype(np.float32) * 0.2
    )
    k_post = _apply_partial_rope_np(k_pre, np.arange(pre_len, dtype=np.int32))
    v_np = (rng.standard_normal((h_kv, pre_len, d)) * 0.25).astype(np.float32)

    # Plant strong needle at token 1011 with distinctive value vector
    q_dec_np = (rng.standard_normal((h_q, d)) * 0.5).astype(np.float32)
    needle_v = (rng.standard_normal((h_kv, d)) * 3.0).astype(np.float32)
    for kv_h in range(h_kv):
        q_mean = q_dec_np[kv_h * 4 : (kv_h + 1) * 4].mean(axis=0)
        k_post[kv_h, 1011] = q_mean * 6.0
        v_np[kv_h, 1011] = needle_v[kv_h]

    cache_sk = GrowingKVCache(
        step=256,
        kv_sketch_k=512,
        kv_sketch_min_len=2048,
        kv_sketch_n_sinks=16,
        kv_sketch_n_local=128,
    )
    cache_bf = GrowingKVCache(step=256)

    q_pre = mx.array(rng.standard_normal((1, h_q, pre_len, d)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
    k_pre_mx = mx.array(k_post[None, :, :, :], dtype=mx.bfloat16)
    v_pre_mx = mx.array(v_np[None, :, :, :], dtype=mx.bfloat16)

    # Prefill writes both caches
    out_pre_sk = cache_sk.attend(q_pre, k_pre_mx, v_pre_mx, scale=scale, mask="causal")
    out_pre_bf = cache_bf.attend(q_pre, k_pre_mx, v_pre_mx, scale=scale, mask="causal")
    mx.eval(out_pre_sk, out_pre_bf)
    assert cache_sk._sketch is not None and cache_sk._sketch.calibrated
    assert cache_sk.sketch_nbytes() == h_kv * pre_len * 32  # exact 32 B/key (16x smaller than BF16 keys)

    # Decode step triggers Hist11Exact + 4D zero-copy gather
    q_dec = mx.array(q_dec_np[None, :, None, :], dtype=mx.bfloat16)
    k_dec = mx.array(rng.standard_normal((1, h_kv, 1, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_dec = mx.array(rng.standard_normal((1, h_kv, 1, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

    monkeypatch.delenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", raising=False)
    out_sk = cache_sk.attend(q_dec, k_dec, v_dec, scale=scale, mask="causal")
    out_bf = cache_bf.attend(q_dec, k_dec, v_dec, scale=scale, mask="causal")
    mx.eval(out_sk, out_bf)

    # 1. Verify Hist11Exact explicitly shortlisted the planted needle at token 1011 across every KV head
    surv = cache_sk._sketch.shortlist(mx.contiguous(q_dec[0, :, 0, :]), k_total=512)
    mx.eval(surv)
    surv_np = np.array(surv)
    assert surv_np.shape == (h_kv, 512)
    for kv_h in range(h_kv):
        assert 1011 in surv_np[kv_h], f"Needle 1011 missing from KV head {kv_h} shortlist"

    # 2. Verify 4D zero-copy sparse gather matches exact BF16 SDPA on the exact shortlisted keys
    k_all_np = np.array(cache_sk.keys[0, :, : cache_sk.offset, :].astype(mx.float32))  # type: ignore[index]
    v_all_np = np.array(cache_sk.values[0, :, : cache_sk.offset, :].astype(mx.float32))  # type: ignore[index]
    q_bf_np = np.array(q_dec[0, :, 0, :].astype(mx.float32))
    ref_sparse = np.empty((h_q, d), dtype=np.float32)
    for qh in range(h_q):
        idx_h = surv_np[qh // 4]
        logits = (k_all_np[qh // 4, idx_h] @ q_bf_np[qh]) * scale
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)
        ref_sparse[qh] = w @ v_all_np[qh // 4, idx_h]
    ref_sparse_bf16 = np.array(mx.array(ref_sparse, dtype=mx.bfloat16).astype(mx.float32))
    sk_2d = np.array(out_sk[0, :, 0, :].astype(mx.float32))
    sparse_diff = float(np.max(np.abs(sk_2d - ref_sparse_bf16)))
    sparse_rel = sparse_diff / max(float(np.max(np.abs(ref_sparse_bf16))), 1.0)
    assert sparse_rel < 5e-3, f"4D zero-copy sparse gather vs exact BF16 sparse SDPA rel_diff {sparse_rel:.4e} (abs {sparse_diff:.4e})"

    # 3. Needle dominates softmax mass -> sparse Hist11Exact output matches dense BF16 SDPA closely!
    sk_np = sk_2d.reshape(-1)
    bf_np = np.array(out_bf.astype(mx.float32)).reshape(-1)
    cos = float(np.dot(sk_np, bf_np) / (np.linalg.norm(sk_np) * np.linalg.norm(bf_np) + 1e-12))
    assert cos > 0.98, f"GrowingKVCache Hist11Exact sparse decode cosine {cos:.5f} < 0.98"

    # Kill switch falls back cleanly to exact BF16 SDPA
    monkeypatch.setenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", "1")
    k_dec2 = mx.array(rng.standard_normal((1, h_kv, 1, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_dec2 = mx.array(rng.standard_normal((1, h_kv, 1, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    out_fb = cache_sk.attend(q_dec, k_dec2, v_dec2, scale=scale, mask="causal")
    out_bf2 = cache_bf.attend(q_dec, k_dec2, v_dec2, scale=scale, mask="causal")
    mx.eval(out_fb, out_bf2)
    diff_fb = float(np.max(np.abs(np.array(out_fb.astype(mx.float32)) - np.array(out_bf2.astype(mx.float32)))))
    assert diff_fb < 1e-4

    # Rewind keeps sketch offset + packed words 100% synced
    assert cache_sk.offset == pre_len + 2 and cache_sk._sketch.offset == pre_len + 2
    cache_sk.rewind_to(pre_len)
    assert cache_sk.offset == pre_len and cache_sk._sketch.offset == pre_len
    assert cache_sk.sketch_nbytes() == h_kv * pre_len * 32


@pytest.mark.skipif(not _has_metal(), reason="Requires Apple Silicon Metal GPU")
@pytest.mark.parametrize("kv_mode", ["q8", "q4_quarot"])
def test_growing_kv_cache_quantized_sketch_needle_rewind_and_restore_metal(
    kv_mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `fs-i7h3`: `GrowingKVCache(kv_i8=q8|q4_quarot, kv_sketch_k=512)` recovers needles, rewinds, and restores."""
    from fast_qwen3.model import restore_hybrid_cache, snapshot_hybrid_cache  # noqa: PLC0415
    from fast_shared.kv_quant import get_hadamard_bank  # noqa: PLC0415

    rng = np.random.default_rng(505 if kv_mode == "q8" else 606)
    h_q, h_kv, d, pre_len = 16, 4, 256, 2048
    scale = 1.0 / math.sqrt(d)
    use_quarot = kv_mode == "q4_quarot"
    bank = get_hadamard_bank(d)

    c_true = rng.standard_normal((h_kv, d)).astype(np.float32) * 1.2
    k_pre = c_true[:, None, :] + rng.standard_normal((h_kv, pre_len, d)).astype(np.float32) * 0.25
    k_post = _apply_partial_rope_np(k_pre, np.arange(pre_len, dtype=np.int32))
    v_np = (rng.standard_normal((h_kv, pre_len, d)) * 0.25).astype(np.float32)
    q_dec_np = (rng.standard_normal((h_q, d)) * 0.5).astype(np.float32)
    for kv_h in range(h_kv):
        k_post[kv_h, 1011] = q_dec_np[kv_h * 4 : (kv_h + 1) * 4].mean(axis=0) * 8.0
        v_np[kv_h, 1011] = rng.standard_normal((d,)).astype(np.float32) * 3.0

    cache_sk = GrowingKVCache(
        step=256, kv_i8=kv_mode, kv_sketch_k=512, kv_sketch_min_len=2048, kv_sketch_n_sinks=16, kv_sketch_n_local=128
    )
    cache_dense = GrowingKVCache(step=256, kv_i8=kv_mode)

    q_pre_raw = mx.array(rng.standard_normal((1, h_q, pre_len, d)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
    k_pre_raw = mx.array(k_post[None, :, :, :], dtype=mx.bfloat16)
    v_pre_raw = mx.array(v_np[None, :, :, :], dtype=mx.bfloat16)
    q_pre_in = bank.transform(q_pre_raw, inverse=False) if use_quarot else q_pre_raw
    k_pre_in = bank.transform(k_pre_raw, inverse=False) if use_quarot else k_pre_raw
    v_pre_in = bank.transform(v_pre_raw, inverse=False) if use_quarot else v_pre_raw

    out_p1 = cache_sk.attend(
        q_pre_in, k_pre_in, v_pre_in, scale=scale, mask="causal", q_sketch=q_pre_raw, k_sketch=k_pre_raw
    )
    out_p2 = cache_dense.attend(q_pre_in, k_pre_in, v_pre_in, scale=scale, mask="causal")
    mx.eval(out_p1, out_p2)  # guard: allow-eval
    assert cache_sk._sketch is not None and cache_sk._sketch.calibrated
    assert cache_sk.sketch_nbytes() == h_kv * pre_len * 32

    q_dec_raw = mx.array(q_dec_np[None, :, None, :], dtype=mx.bfloat16)
    k_dec_raw = mx.array(rng.standard_normal((1, h_kv, 1, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_dec_raw = mx.array(rng.standard_normal((1, h_kv, 1, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    q_dec_in = bank.transform(q_dec_raw, inverse=False) if use_quarot else q_dec_raw
    k_dec_in = bank.transform(k_dec_raw, inverse=False) if use_quarot else k_dec_raw
    v_dec_in = bank.transform(v_dec_raw, inverse=False) if use_quarot else v_dec_raw

    monkeypatch.delenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", raising=False)
    out_sk = cache_sk.attend(
        q_dec_in, k_dec_in, v_dec_in, scale=scale, mask="causal", q_sketch=q_dec_raw, k_sketch=k_dec_raw
    )
    out_dn = cache_dense.attend(q_dec_in, k_dec_in, v_dec_in, scale=scale, mask="causal")
    if use_quarot:
        out_sk = bank.transform(out_sk, inverse=True)
        out_dn = bank.transform(out_dn, inverse=True)
    mx.eval(out_sk, out_dn)  # guard: allow-eval

    # 1. Verify Hist11Exact explicitly shortlisted the planted needle at token 1011 on every KV head
    surv = cache_sk._sketch.shortlist(mx.contiguous(q_dec_raw[0, :, 0, :]), k_total=512)
    mx.eval(surv)  # guard: allow-eval
    surv_np = np.array(surv)
    assert surv_np.shape == (h_kv, 512)
    for kv_h in range(h_kv):
        assert 1011 in surv_np[kv_h], f"{kv_mode}: needle 1011 missing from KV head {kv_h} shortlist"

    # 2. Verify needle-dominated sparse output matches dense quantized SDPA closely
    sk_flat = np.array(out_sk.astype(mx.float32)).reshape(-1)  # guard: allow-fp32
    dn_flat = np.array(out_dn.astype(mx.float32)).reshape(-1)  # guard: allow-fp32
    cos = float(np.dot(sk_flat, dn_flat) / (np.linalg.norm(sk_flat) * np.linalg.norm(dn_flat) + 1e-12))
    assert cos > 0.98, f"{kv_mode}+sketch decode cosine {cos:.5f} < 0.98"

    # Rewind keeps both _qcache and _sketch in sync
    cache_sk.rewind_to(pre_len)
    assert cache_sk.offset == pre_len and cache_sk._sketch.offset == pre_len

    # Prefix snapshot & restore preserves quantized KV + calibrated SketchKVCache
    snap = snapshot_hybrid_cache([1, 2, 3], [cache_sk])
    restored = restore_hybrid_cache(snap, batch_size=1, kv_step=256, kv_i8=kv_mode, kv_sketch_k=512, kv_sketch_min_len=2048)
    assert isinstance(restored[0], GrowingKVCache)
    assert restored[0].offset == pre_len
    assert restored[0]._sketch is not None and restored[0]._sketch.offset == pre_len


def test_fast_qwen3_model_engine_kv_sketch_plumbing_cpu(tmp_path) -> None:
    """Verify `fs-ts6e`: `FastQwen3Model.make_cache`, `restore_hybrid_cache`, and `FastQwen3Engine` plumb `kv_sketch_k`."""
    from fast_qwen3.engine import FastQwen3Engine
    from fast_qwen3.model import (
        DeltaSlotCache,
        FastQwen3Model,
        Qwen3Config,
        restore_hybrid_cache,
        snapshot_hybrid_cache,
    )
    from test_fast_qwen3_cpu import _make_synthetic_qwen3_weights, _make_tiny_byte_tokenizer

    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = Qwen3Config(
        num_hidden_layers=2,
        hidden_size=128,
        intermediate_size=128,
        vocab_size=tok.vocab_size,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        layer_types=("linear_attention", "full_attention"),
        rope_theta=10_000_000.0,
        partial_rotary_factor=0.25,
    )
    model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, include_mtp=False))

    # Default make_cache keeps kv_sketch_k=None
    c_def = model.make_cache(kv_step=256)
    assert isinstance(c_def[0], DeltaSlotCache)
    assert isinstance(c_def[1], GrowingKVCache)
    assert c_def[1].kv_sketch_k is None

    # Opt-in make_cache forwards kv_sketch_k on B=1 and derives RoPEProfile from cfg
    c_sk = model.make_cache(kv_step=256, kv_i8="bf16", kv_sketch_k=512, kv_sketch_min_len=2048)
    assert isinstance(c_sk[1], GrowingKVCache)
    assert c_sk[1].kv_sketch_k == 512
    assert c_sk[1].kv_sketch_min_len == 2048
    assert c_sk[1].kv_sketch_profile == ROPE_QWEN35_D256

    # B>1 degrades cleanly to kv_sketch_k=None
    c_b2 = model.make_cache(kv_step=256, kv_i8="bf16", batch_size=2, kv_sketch_k=512)
    assert isinstance(c_b2[1], GrowingKVCache)
    assert c_b2[1].kv_sketch_k is None

    # restore_hybrid_cache rebuilds SketchKVCache from BF16 snapshot on B=1
    rng = np.random.default_rng(77)
    k_bf = mx.array(rng.standard_normal((1, 1, 256, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_bf = mx.array(rng.standard_normal((1, 1, 256, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    c_sk[1].update_and_fetch(k_bf, v_bf)
    snap = snapshot_hybrid_cache([1, 2, 3], c_sk)
    restored = restore_hybrid_cache(snap, batch_size=1, kv_step=256, kv_i8="bf16", kv_sketch_k=512, kv_sketch_min_len=2048)
    assert isinstance(restored[1], GrowingKVCache)
    assert restored[1].kv_sketch_k == 512
    assert restored[1].offset == 256
    assert restored[1]._sketch is not None and restored[1]._sketch.offset == 256

    # FastQwen3Engine validation & fs-i7h3 quantized+sketch acceptance
    eng_q8 = FastQwen3Engine(model=model, tokenizer=tok, kv_i8="q8", kv_sketch_k=512, warmup=False, prefix_cache_mb=0)
    try:
        assert eng_q8._resolve_kv_i8(1, 32768) == "q8"
    finally:
        eng_q8.close()
    eng_q4 = FastQwen3Engine(
        model=model, tokenizer=tok, kv_i8="q4_quarot", kv_sketch_k=512, warmup=False, prefix_cache_mb=0
    )
    try:
        assert eng_q4._resolve_kv_i8(1, 32768) == "q4_quarot"
    finally:
        eng_q4.close()
    with pytest.raises(ValueError):
        FastQwen3Engine(model=model, tokenizer=tok, kv_i8="bogus_mode", kv_sketch_k=512, warmup=False, prefix_cache_mb=0)
    with pytest.raises(ValueError, match="kv_sketch_k must exceed"):
        FastQwen3Engine(model=model, tokenizer=tok, kv_i8="bf16", kv_sketch_k=100, warmup=False, prefix_cache_mb=0)

    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        kv_i8="auto",
        kv_sketch_k=512,
        kv_sketch_min_len=2048,
        warmup=False,
        prefix_cache_mb=0,
    )
    try:
        # fs-cn38: kv_i8="auto" + kv_sketch_k keeps short prompts/batches on BF16 (row 117)
        # while unlocking Q4-QuaRot + SketchKVCache (3.3x KV RAM cut) at long contexts (>= 32K).
        assert eng._resolve_kv_i8(1, 512) == "bf16"
        assert eng._resolve_kv_i8(32, 512) == "bf16"
        assert eng._resolve_kv_i8(1, 32768) == "q4_quarot"
        cache_e, start_pos = eng._restore_from_tree_and_advance_chunks([1, 2, 3], kv_alloc=256, use_kvi8="bf16", limit=2)
        assert start_pos == 0
        assert isinstance(cache_e[1], GrowingKVCache)
        assert cache_e[1].kv_sketch_k == 512
        assert cache_e[1].kv_sketch_min_len == 2048
    finally:
        eng.close()

    # Explicit kv_i8="bf16" override remains respected even at 32K
    eng_bf = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        kv_i8="bf16",
        kv_sketch_k=512,
        kv_sketch_min_len=2048,
        warmup=False,
        prefix_cache_mb=0,
    )
    try:
        assert eng_bf._resolve_kv_i8(1, 32768) == "bf16"
    finally:
        eng_bf.close()


def test_fast_qwen3_mrope_guard_and_cli_kv_sketch_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `allow_kv_sketch=False` M-RoPE guard and CLI `--kv-sketch-k` plumbing."""
    from types import SimpleNamespace

    from fast_qwen3 import cli as q3_cli

    # CLI plumbing: omitted keeps default (not forwarded); >0 forwards kv_sketch_k & min_len
    seen_kwargs: list[dict] = []
    monkeypatch.setattr(q3_cli, "FastQwen3Engine", lambda **kw: seen_kwargs.append(kw) or SimpleNamespace())
    parser = q3_cli.build_parser()
    args_def = parser.parse_args(["generate", "hi"])
    q3_cli._make_engine(args_def)
    assert "kv_sketch_k" not in seen_kwargs[-1]

    args_sk = parser.parse_args(["generate", "--kv-sketch-k", "512", "--kv-sketch-min-len", "8192", "hi"])
    q3_cli._make_engine(args_sk)
    assert seen_kwargs[-1]["kv_sketch_k"] == 512
    assert seen_kwargs[-1]["kv_sketch_min_len"] == 8192

    # allow_kv_sketch=False bypasses shortlist even when offset >= kv_sketch_min_len
    rng = np.random.default_rng(505)
    c_sk = GrowingKVCache(step=256, kv_sketch_k=512, kv_sketch_min_len=512)
    c_bf = GrowingKVCache(step=256)
    q_pre = mx.array(rng.standard_normal((1, 4, 600, 256)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
    k_pre = mx.array(rng.standard_normal((1, 2, 600, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_pre = mx.array(rng.standard_normal((1, 2, 600, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    c_sk.attend(q_pre, k_pre, v_pre, scale=1.0 / math.sqrt(256), mask="causal")
    c_bf.attend(q_pre, k_pre, v_pre, scale=1.0 / math.sqrt(256), mask="causal")

    q_dec = mx.array(rng.standard_normal((1, 4, 1, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    k_dec = mx.array(rng.standard_normal((1, 2, 1, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_dec = mx.array(rng.standard_normal((1, 2, 1, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    out_mrope = c_sk.attend(q_dec, k_dec, v_dec, scale=1.0 / math.sqrt(256), mask="causal", allow_kv_sketch=False)
    out_bf = c_bf.attend(q_dec, k_dec, v_dec, scale=1.0 / math.sqrt(256), mask="causal")
    mx.eval(out_mrope, out_bf)
    assert float(np.max(np.abs(np.array(out_mrope.astype(mx.float32)) - np.array(out_bf.astype(mx.float32))))) < 1e-4
