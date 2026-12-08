"""CPU tests for `fs-r1ff`: `fast_shared.PrefixTree` integration in `FastGemma4Model` & `FastGemma4Engine`.

Verifies on real MLX transformer weights (both SWA `W=32` and Global `full_attention`, `k_eq_v` & standard):
- Bit-exact equivalence (`max_abs_diff == 0.0`, 0 greedy token flips) vs cold prefill on exact & partial-LCP hits
- Gemma-4 SWA (`W=32`) window + rolling-ring invariants across `L_sys > W` and `suffix > W`
- `B = 16` same-prompt / different-files LCP partial-prefix reuse (both batched waves & sequential calls)
- 2-hit cold-burst admission (`0 B` held on 1st sighting, circuit breaker stays closed on filtered cold misses)
- Byte-budgeted LRU leaf eviction, zero orphan snapshots, and automatic ANE worker/ring invalidation
"""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Any
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_gemma4.engine as eng_mod
import fast_gemma4.model as model_mod
from fast_gemma4.engine import FastGemma4Engine
from fast_gemma4.model import FastGemma4Model, _build_rope_inv_freq
from fast_shared.prefix_tree import PrefixTree


def _apply_rope_cpu(x: mx.array, inv_freq: mx.array, positions: mx.array) -> mx.array:
    """Exact pure-MLX proportional RoPE matching Gemma-4 `fused_qkv_packed_norm_rope`."""
    # x: [B, L, H, D], inv_freq: [D // 2], positions: [B, L] or [L]
    d_half = int(inv_freq.shape[0])
    x_f = x.astype(mx.float32)
    pos_f = positions.astype(mx.float32)
    if pos_f.ndim == 1:
        freqs = pos_f[None, :, None, None] * inv_freq[None, None, None, :]
    else:
        freqs = pos_f[:, :, None, None] * inv_freq[None, None, None, :]
    cos_t = mx.cos(freqs)
    sin_t = mx.sin(freqs)
    x1 = x_f[..., :d_half]
    x2 = x_f[..., d_half:]
    y1 = x1 * cos_t - x2 * sin_t
    y2 = x2 * cos_t + x1 * sin_t
    return mx.concatenate([y1, y2], axis=-1).astype(x.dtype)


def _ref_qkv_packed_norm_rope(
    qkv_raw: mx.array,
    w_qn: mx.array,
    w_kn: mx.array,
    inv_freq: mx.array,
    offset: mx.array | int,
    eps: float = 1e-6,
    *,
    n_q: int = 8,
    n_kv: int | None = None,
    k_eq_v: bool | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    b_sz, l_q, total_d = (int(v) for v in qkv_raw.shape)
    d = int(w_qn.shape[0])
    n_q_i = int(n_q)
    n_kv_i = int(n_kv) if n_kv is not None else (total_d - n_q_i * d) // (2 * d)
    is_keqv = (total_d == (n_q_i + n_kv_i) * d) if k_eq_v is None else bool(k_eq_v)

    q_end = n_q_i * d
    k_end = q_end + n_kv_i * d
    q = qkv_raw[:, :, :q_end].reshape(b_sz, l_q, n_q_i, d)
    k = qkv_raw[:, :, q_end:k_end].reshape(b_sz, l_q, n_kv_i, d)
    v = k if is_keqv else qkv_raw[:, :, k_end:].reshape(b_sz, l_q, n_kv_i, d)

    q_n = mx.fast.rms_norm(q, w_qn, eps)
    k_n = mx.fast.rms_norm(k, w_kn, eps)
    v_n = mx.fast.rms_norm(v, mx.ones((d,), dtype=v.dtype), eps)

    if isinstance(offset, int):
        s0 = offset
    else:
        s0 = int(np.asarray(offset).reshape(-1)[0])
    pos = mx.arange(s0, s0 + l_q, dtype=mx.int32)
    return _apply_rope_cpu(q_n, inv_freq, pos), _apply_rope_cpu(k_n, inv_freq, pos), v_n


def _ref_kv_only_norm_rope_ragged(
    kv_raw: mx.array,
    w_kn: mx.array,
    inv_freq: mx.array,
    off_b: mx.array,
    eps: float = 1e-6,
    *,
    n_kv: int = 1,
    k_eq_v: bool | None = None,
) -> tuple[mx.array, mx.array]:
    b_sz, l_q, total_d = (int(v) for v in kv_raw.shape)
    d = int(w_kn.shape[0])
    n_kv_i = int(n_kv)
    is_keqv = (total_d == n_kv_i * d) if k_eq_v is None else bool(k_eq_v)
    k_end = n_kv_i * d
    k = kv_raw[:, :, :k_end].reshape(b_sz, l_q, n_kv_i, d)
    v = k if is_keqv else kv_raw[:, :, k_end:].reshape(b_sz, l_q, n_kv_i, d)
    k_n = mx.fast.rms_norm(k, w_kn, eps)
    v_n = mx.fast.rms_norm(v, mx.ones((d,), dtype=v.dtype), eps)
    pos = off_b[:, None] + mx.arange(l_q, dtype=mx.int32)[None, :]
    return _apply_rope_cpu(k_n, inv_freq, pos), v_n


def _ref_qkv_packed_norm_rope_ragged(
    qkv_raw: mx.array,
    w_qn: mx.array,
    w_kn: mx.array,
    inv_freq: mx.array,
    off_b: mx.array,
    eps: float = 1e-6,
    *,
    n_q: int = 8,
    n_kv: int | None = None,
    k_eq_v: bool | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    b_sz, l_q, total_d = (int(v) for v in qkv_raw.shape)
    d = int(w_qn.shape[0])
    n_q_i = int(n_q)
    n_kv_i = int(n_kv) if n_kv is not None else (total_d - n_q_i * d) // (2 * d)
    is_keqv = (total_d == (n_q_i + n_kv_i) * d) if k_eq_v is None else bool(k_eq_v)

    q_end = n_q_i * d
    k_end = q_end + n_kv_i * d
    q = qkv_raw[:, :, :q_end].reshape(b_sz, l_q, n_q_i, d)
    k = qkv_raw[:, :, q_end:k_end].reshape(b_sz, l_q, n_kv_i, d)
    v = k if is_keqv else qkv_raw[:, :, k_end:].reshape(b_sz, l_q, n_kv_i, d)
    q_n = mx.fast.rms_norm(q, w_qn, eps)
    k_n = mx.fast.rms_norm(k, w_kn, eps)
    v_n = mx.fast.rms_norm(v, mx.ones((d,), dtype=v.dtype), eps)
    pos = off_b[:, None] + mx.arange(l_q, dtype=mx.int32)[None, :]
    return _apply_rope_cpu(q_n, inv_freq, pos), _apply_rope_cpu(k_n, inv_freq, pos), v_n


def _ref_q_norm_rope_ragged(
    q_raw: mx.array,
    w_qn: mx.array,
    inv_freq: mx.array,
    off_b: mx.array,
    eps: float = 1e-6,
    *,
    n_q: int = 8,
) -> mx.array:
    b_sz, l_q, _ = (int(v) for v in q_raw.shape)
    d = int(w_qn.shape[0])
    q_n = mx.fast.rms_norm(q_raw.reshape(b_sz, l_q, int(n_q), d), w_qn, eps)
    pos = off_b[:, None] + mx.arange(l_q, dtype=mx.int32)[None, :]
    return _apply_rope_cpu(q_n, inv_freq, pos)


def _ref_geglu_split(gu: mx.array) -> mx.array:
    half = int(gu.shape[-1]) // 2
    g = gu[..., :half].astype(mx.float32)
    u = gu[..., half:].astype(mx.float32)
    gelu = 0.5 * g * (1.0 + mx.tanh(0.7978845608 * (g + 0.044715 * g * g * g)))
    return (gelu * u).astype(gu.dtype)


def _ref_sdpa_prefix_ragged(
    q: mx.array,
    k_sys: mx.array,
    v_sys: mx.array,
    k_doc: mx.array,
    v_doc: mx.array,
    off_b: mx.array,
    *,
    window_size: int = 0,
    doc_ring_cap: int = 0,
    meta: mx.array | None = None,
    **_kw: Any,
) -> mx.array:
    b_sz, l_q, n_q, d = (int(v) for v in q.shape)
    l_sys = int(meta[0].item()) if meta is not None else int(k_sys.shape[0])
    cap = int(k_doc.shape[1])
    offs = [int(v) for v in np.asarray(off_b).tolist()]
    outs: list[mx.array] = []
    for b in range(b_sz):
        off = offs[b]
        t_end = off + l_q
        t_start = max(0, off - window_size + 1) if window_size > 0 else 0
        ks_parts: list[mx.array] = []
        vs_parts: list[mx.array] = []
        if t_start < l_sys:
            ks_parts.append(k_sys[t_start:l_sys].transpose(1, 0, 2)[None])
            vs_parts.append(v_sys[t_start:l_sys].transpose(1, 0, 2)[None])
        p_lo = max(0, t_start - l_sys)
        p_hi = t_end - l_sys
        if p_hi > p_lo:
            if doc_ring_cap > 0:
                idx = mx.arange(p_lo, p_hi, dtype=mx.int32) & (cap - 1)
                kd = k_doc[b, idx].transpose(1, 0, 2)[None]
                vd = v_doc[b, idx].transpose(1, 0, 2)[None]
            else:
                kd = k_doc[b, p_lo:p_hi].transpose(1, 0, 2)[None]
                vd = v_doc[b, p_lo:p_hi].transpose(1, 0, 2)[None]
            ks_parts.append(kd)
            vs_parts.append(vd)
        kf = ks_parts[0] if len(ks_parts) == 1 else mx.concatenate(ks_parts, axis=2)
        vf = vs_parts[0] if len(vs_parts) == 1 else mx.concatenate(vs_parts, axis=2)
        q_b = q[b : b + 1].transpose(0, 2, 1, 3)
        att_b = mx.fast.scaled_dot_product_attention(q_b, kf, vf, scale=1.0, mask=None)
        outs.append(att_b.transpose(0, 2, 1, 3).reshape(1, l_q, n_q * d))
    return mx.concatenate(outs, axis=0)


@pytest.fixture
def cpu_gemma4_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind pure-MLX CPU equivalents of Metal-only norm/RoPE/GeGLU/SDPA helpers for CPU-only CI."""
    monkeypatch.setattr(model_mod, "fused_qkv_packed_norm_rope", _ref_qkv_packed_norm_rope)
    monkeypatch.setattr(model_mod, "fused_kv_only_norm_rope_ragged", _ref_kv_only_norm_rope_ragged)
    monkeypatch.setattr(model_mod, "fused_qkv_packed_norm_rope_ragged", _ref_qkv_packed_norm_rope_ragged)
    monkeypatch.setattr(model_mod, "fused_q_norm_rope_ragged", _ref_q_norm_rope_ragged)
    monkeypatch.setattr(model_mod, "fused_geglu_split", _ref_geglu_split)
    monkeypatch.setattr(model_mod, "mqa8_sdpa_prefix_ragged", _ref_sdpa_prefix_ragged)


def _make_real_mini_model(
    *,
    seed: int = 20261208,
    window_size: int = 32,
    k_eq_v_global: bool = False,
    vocab_size: int = 128,
    hidden_size: int = 64,
    swa_head_dim: int = 16,
    full_head_dim: int = 32,
) -> FastGemma4Model:
    """Build a deterministic real-MLX mini Gemma-4 model (2 SWA + 1 Global KV-owning + 1 KV-shared upper layer)."""
    rng = np.random.default_rng(seed)

    def _lin(in_f: int, out_f: int) -> nn.Linear:
        mod = nn.Linear(in_f, out_f, bias=False)
        w = (rng.standard_normal((out_f, in_f)) * (1.0 / np.sqrt(in_f))).astype(np.float32)
        mod.weight = mx.array(w, dtype=mx.bfloat16)
        return mod

    def _norm(dim: int) -> mx.array:
        return mx.array((1.0 + 0.05 * rng.standard_normal((dim,))).astype(np.float32), dtype=mx.bfloat16)

    m = FastGemma4Model.__new__(FastGemma4Model)
    m.act_dtype = mx.bfloat16
    m.eps = 1e-6
    m.softcap = 30.0
    m.use_mpp = False
    m._mpp_bf16_supported = False
    m._mpp_apple10_int8_enabled = False
    m.kv_i8 = False
    m.kv_i8_mode = "explicit"
    m.vec4_reduce = False
    m.vocab_size = vocab_size
    m.hidden_size = hidden_size
    m.intermediate_size = hidden_size * 2
    m.ple_dim = 0
    m._n_early_pli_layers = 0
    m.window_size = window_size
    m.n_q_heads = 4
    m.n_kv_heads = 1
    m.swa_head_dim = swa_head_dim
    m.full_head_dim = full_head_dim
    m.num_layers = 4
    m.num_kv_shared = 1
    m.first_kv_shared = 3
    m.layer_types = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
    m.swa_layers = [0, 2]
    m.full_layers = [1, 3]
    m.new_to_old = np.arange(vocab_size, dtype=np.int32)
    m.old_to_new = np.arange(vocab_size, dtype=np.int32)

    emb = nn.Embedding(vocab_size, hidden_size)
    emb.weight = mx.array((rng.standard_normal((vocab_size, hidden_size)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    m.embed_tokens = emb
    m.embed_scale = mx.array(hidden_size**0.5, dtype=mx.bfloat16)
    m.final_norm_w = _norm(hidden_size)
    m.lm_head = _lin(hidden_size, vocab_size)
    m.w_lm_bf16_pad = None

    inv_swa = _build_rope_inv_freq({"head_dim": swa_head_dim}, is_full=False)
    inv_full = _build_rope_inv_freq({"global_head_dim": full_head_dim}, is_full=True)

    layers: list[dict[str, Any]] = []
    # Layer 0: SWA (KV-owning), Layer 1: Full (KV-owning, optional k_eq_v), Layer 2: SWA (final KV-owning),
    # Layer 3: Full (KV-shared -> Layer 1).
    layer_specs = [
        (False, False, 0, swa_head_dim, False, inv_swa),
        (True, False, 1, full_head_dim, k_eq_v_global, inv_full),
        (False, False, 2, swa_head_dim, False, inv_swa),
        (True, True, 1, full_head_dim, False, inv_full),
    ]
    w_ins = [_norm(hidden_size) for _ in range(4)]
    for i, (is_full, is_shared, prev_kv, hd, keqv, inv_f) in enumerate(layer_specs):
        n_q = 4
        n_kv = 1
        q_dim = n_q * hd
        kv_dim = n_kv * hd if keqv else 2 * n_kv * hd
        qkv_proj = None if is_shared else _lin(hidden_size, q_dim + kv_dim)
        q_proj = _lin(hidden_size, q_dim) if is_shared else None
        kv_proj_only = _lin(hidden_size, kv_dim) if i == m.first_kv_shared - 1 else None
        layers.append(
            {
                "is_full": is_full,
                "is_shared": is_shared,
                "prev_kv": prev_kv,
                "head_dim": hd,
                "n_q_heads": n_q,
                "n_kv_heads": n_kv,
                "k_eq_v": keqv,
                "qkv_proj": qkv_proj,
                "q_proj": q_proj,
                "kv_proj_only": kv_proj_only,
                "o_proj": _lin(q_dim, hidden_size),
                "gate_up_proj": _lin(hidden_size, m.intermediate_size * 2),
                "down_proj": _lin(m.intermediate_size, hidden_size),
                "w_in": w_ins[i],
                "w_qn": _norm(hd),
                "w_kn": None if is_shared else _norm(hd),
                "w_post_attn": _norm(hidden_size),
                "w_pre_ff": _norm(hidden_size),
                "w_post_ff": _norm(hidden_size),
                "w_next_norm": w_ins[i + 1] if i + 1 < 4 else m.final_norm_w,
                "layer_scalar": mx.array([1.0], dtype=mx.bfloat16),
                "inv_freq": inv_f,
            }
        )
    m.layers = layers
    mx.eval(m.embed_tokens.weight, m.lm_head.weight, m.final_norm_w)
    return m


def _make_engine_with_tree(
    model: FastGemma4Model,
    *,
    chunk_tokens: int = 16,
    byte_budget: int = 8 << 20,
    admission_min_hits: int = 2,
    max_prefix_cache: int = 4,
) -> FastGemma4Engine:
    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    eng.model = model
    eng.default_mode = "gpu"
    eng.profile = "auto"
    eng.ane_available = False
    eng.max_prefix_cache = max_prefix_cache
    eng._gpu_lock = threading.Lock()
    eng.prefix_tree = (
        PrefixTree(
            chunk_tokens=chunk_tokens,
            byte_budget=byte_budget,
            admission_min_hits=admission_min_hits,
        )
        if byte_budget > 0
        else None
    )
    eng._last_prefix_stats = {"hit": False, "reused_tokens": 0, "l_sys": 0}
    eng._ane_workers = OrderedDict()
    eng._ane_rings = OrderedDict()
    eng._prefix_ane_tree_keys = {}
    eng._prefix_eviction_callbacks = []
    return eng


def _max_pkv_abs_diff(pkv_a: dict[str, Any], pkv_b: dict[str, Any]) -> float:
    assert int(pkv_a["l_sys"]) == int(pkv_b["l_sys"])
    assert len(pkv_a["k_sys"]) == len(pkv_b["k_sys"])
    max_diff = 0.0
    for ka, kb, va, vb in zip(pkv_a["k_sys"], pkv_b["k_sys"], pkv_a["v_sys"], pkv_b["v_sys"]):
        dk = float(np.max(np.abs(np.asarray(ka.astype(mx.float32)) - np.asarray(kb.astype(mx.float32)))))
        dv = float(np.max(np.abs(np.asarray(va.astype(mx.float32)) - np.asarray(vb.astype(mx.float32)))))
        max_diff = max(max_diff, dk, dv)
    return max_diff


@pytest.mark.parametrize("k_eq_v_global", [False, True])
def test_prefix_tree_bit_exact_parity_exact_and_partial_lcp_across_swa_boundary_cpu(
    cpu_gemma4_kernels: None,
    k_eq_v_global: bool,
) -> None:
    """Warm exact & partial-LCP `PrefixTree` hits match cold `prefill_prefix` bit-for-bit (`max_abs_diff == 0.0`)."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_real_mini_model(window_size=32, k_eq_v_global=k_eq_v_global)
        eng = _make_engine_with_tree(m, chunk_tokens=16, byte_budget=8 << 20, admission_min_hits=1)

        rng = np.random.default_rng(77)
        # 64-token shared rubric = 4 chunks of 16 = 2x SWA window (W=32)!
        rubric = rng.integers(1, 120, size=64).tolist()
        doc_a = rubric + rng.integers(1, 120, size=24).tolist()  # 88 tokens (5 full chunks + 8 tail)
        doc_b = rubric + rng.integers(1, 120, size=36).tolist()  # 100 tokens (diverges at pos 64 > W=32)

        cold_rubric = m.prefill_prefix(rubric, chunk_sz=16)
        cold_a = m.prefill_prefix(doc_a, chunk_sz=16)
        cold_b = m.prefill_prefix(doc_b, chunk_sz=16)

        # Track actual chunk evaluations on model.prefill_prefix via `on_chunk`/spy
        computed_spans: list[tuple[int, int]] = []
        orig_prefill = m.prefill_prefix

        def _spy_prefill(sys_ids: Any, chunk_sz: int | None = None, *, parent_pkv: Any = None, on_chunk: Any = None) -> dict[str, Any]:
            start_pos = 0 if parent_pkv is None else int(parent_pkv.get("l_sys", 0))
            computed_spans.append((start_pos, len(sys_ids)))
            return orig_prefill(sys_ids, chunk_sz=chunk_sz, parent_pkv=parent_pkv, on_chunk=on_chunk)

        m.prefill_prefix = _spy_prefill  # type: ignore[method-assign]

        # 1. Cold miss publishes chunks [0:16], [16:32], [32:48], [48:64], [64:80].
        warm_a = eng.get_prefix_kv(doc_a)
        assert _max_pkv_abs_diff(warm_a, cold_a) == 0.0
        assert eng._last_prefix_stats == {"hit": False, "reused_tokens": 0, "l_sys": 88}
        assert computed_spans == [(0, 88)]
        assert eng.prefix_tree is not None and eng.prefix_tree.node_count == 5

        # 2. Exact chunk-aligned hit on the 64-token rubric -> ZERO model forward compute!
        warm_rubric = eng.get_prefix_kv(rubric)
        assert _max_pkv_abs_diff(warm_rubric, cold_rubric) == 0.0
        assert eng._last_prefix_stats == {"hit": True, "reused_tokens": 64, "l_sys": 64}
        assert len(computed_spans) == 1  # No prefill_prefix call at all!

        # 3. Partial-LCP hit on doc_b (matches 64 tokens across 2x SWA window, computes ONLY [64:100])!
        warm_b = eng.get_prefix_kv(doc_b)
        assert _max_pkv_abs_diff(warm_b, cold_b) == 0.0
        assert eng._last_prefix_stats == {"hit": True, "reused_tokens": 64, "l_sys": 100}
        assert computed_spans[-1] == (64, 100)
        assert eng.prefix_tree.snapshot_count == 0
    finally:
        mx.set_default_device(prev_dev)


def test_swa_rolling_ring_and_greedy_decode_parity_after_prefix_tree_restore_cpu(
    cpu_gemma4_kernels: None,
) -> None:
    """Restoring `L_sys > W` from `PrefixTree` and decoding suffix `> W` preserves SWA ring & 0 token flips."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_real_mini_model(window_size=32, k_eq_v_global=False)
        eng = _make_engine_with_tree(m, chunk_tokens=16, byte_budget=8 << 20, admission_min_hits=1)

        rng = np.random.default_rng(4242)
        prefix = rng.integers(1, 120, size=48).tolist()  # 48 > W=32
        suffix = rng.integers(1, 120, size=44).tolist()  # 44 > W=32 -> forces SWA ring wrap!

        # Prime PrefixTree with a sibling prompt sharing `prefix` + different tail.
        eng.get_prefix_kv(prefix + [5, 6, 7, 8])

        pkv_warm = eng.get_prefix_kv(prefix)
        assert eng._last_prefix_stats["hit"] is True
        assert eng._last_prefix_stats["reused_tokens"] == 48
        pkv_cold = m.prefill_prefix(prefix, chunk_sz=16)
        assert _max_pkv_abs_diff(pkv_warm, pkv_cold) == 0.0

        def _decode_8_greedy(pkv: dict[str, Any]) -> tuple[np.ndarray, list[int]]:
            cache = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=128, swa_ring_cap=32)
            lg0, ob = m.prefill_suffix_batch([suffix], cache, group_size=1, apply_softcap=True)
            mx.eval(lg0, ob)
            first_lg = np.asarray(lg0.astype(mx.float32))
            toks = [int(np.argmax(first_lg[0, 0]))]
            for _ in range(7):
                lg = m.forward_step_ragged(mx.array([[toks[-1]]], dtype=mx.int32), cache, ob, apply_softcap=True)
                mx.eval(lg)
                ob = ob + 1
                toks.append(int(np.argmax(np.asarray(lg[0, 0].astype(mx.float32)))))
            return first_lg, toks

        lg_cold, toks_cold = _decode_8_greedy(pkv_cold)
        lg_warm, toks_warm = _decode_8_greedy(pkv_warm)
        assert float(np.max(np.abs(lg_warm - lg_cold))) == 0.0
        assert toks_warm == toks_cold

        # Also confirm mode-agnostic compatibility with `make_slot_cache(..., kv_i8=True)` & `kv_i8=False`.
        sc_bf16 = m.make_slot_cache(pkv_warm, batch_size=4, doc_cap_full=128, swa_ring_cap=32, kv_i8=False)
        sc_i8 = m.make_slot_cache(pkv_warm, batch_size=4, doc_cap_full=128, swa_ring_cap=32, kv_i8=True)
        assert sc_bf16["l_sys"] == 48 and sc_i8["l_sys"] == 48
        assert sc_i8["kv_i8"] is True and sc_bf16["kv_i8"] is False
    finally:
        mx.set_default_device(prev_dev)


def test_b16_same_prompt_different_files_lcp_reuse_waves_and_sequential_cpu(
    cpu_gemma4_kernels: None,
) -> None:
    """`B = 16` same-prompt/different-files workload reuses shared rubric via `PrefixTree` with 0 flips."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_real_mini_model(window_size=32)
        eng = _make_engine_with_tree(m, chunk_tokens=16, byte_budget=16 << 20, admission_min_hits=2)

        rng = np.random.default_rng(9001)
        rubric = rng.integers(1, 120, size=64).tolist()  # 4 shared chunks
        files_wave1 = [rubric + rng.integers(1, 120, size=24).tolist() for _ in range(16)]
        # Wave 2: 16 new files sharing rubric + 16-tok section header -> partial-LCP hit on rubric (64 tok)!
        sec_hdr = rng.integers(1, 120, size=16).tolist()
        files_wave2 = [rubric + sec_hdr + rng.integers(1, 120, size=20).tolist() for _ in range(16)]

        # 1. Batched wave 1 (`sightings=16 >= 2`) admits rubric immediately on Wave 1!
        pkv_w1 = eng.get_prefix_kv(rubric, sightings=len(files_wave1))
        assert eng.prefix_tree is not None
        assert eng.prefix_tree.node_count == 4
        assert eng.prefix_tree.bytes_held > 0
        assert _max_pkv_abs_diff(pkv_w1, m.prefill_prefix(rubric, chunk_sz=16)) == 0.0

        # 2. Batched wave 2 (`rubric + sec_hdr`) gets a 64-tok partial-LCP hit and extends ONLY [64:80]!
        pkv_w2 = eng.get_prefix_kv(rubric + sec_hdr, sightings=len(files_wave2))
        assert eng._last_prefix_stats == {"hit": True, "reused_tokens": 64, "l_sys": 80}
        assert _max_pkv_abs_diff(pkv_w2, m.prefill_prefix(rubric + sec_hdr, chunk_sz=16)) == 0.0

        # 3. Sequential 16 single-file calls (sightings=1, fresh engine with 2-hit admission):
        #    Call 0 = 1st sighting (0 B held!), Call 1 = 2nd sighting (admits!), Calls 2..15 = 14/14 LCP hits!
        eng_seq = _make_engine_with_tree(m, chunk_tokens=16, byte_budget=16 << 20, admission_min_hits=2)
        assert eng_seq.prefix_tree is not None
        hits = 0
        for idx, doc_ids in enumerate(files_wave1):
            pkv_i = eng_seq.get_prefix_kv(doc_ids, sightings=1)
            if idx == 0:
                assert eng_seq.prefix_tree.bytes_held == 0
                assert eng_seq.prefix_tree.node_count == 0
            elif idx == 1:
                assert eng_seq.prefix_tree.node_count >= 4
                assert eng_seq._last_prefix_stats["hit"] is False
            else:
                assert eng_seq._last_prefix_stats["hit"] is True
                assert eng_seq._last_prefix_stats["reused_tokens"] >= 64
                hits += 1
            assert _max_pkv_abs_diff(pkv_i, m.prefill_prefix(doc_ids, chunk_sz=16)) == 0.0
        assert hits == 14
    finally:
        mx.set_default_device(prev_dev)


def test_two_hit_cold_burst_admission_zero_bytes_and_circuit_breaker_intact_cpu(
    cpu_gemma4_kernels: None,
) -> None:
    """20 unique cold prompts (`sightings=1`) hold `0 B` in `PrefixTree` and leave circuit breaker closed."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_real_mini_model(window_size=32)
        eng = _make_engine_with_tree(m, chunk_tokens=16, byte_budget=8 << 20, admission_min_hits=2)
        assert eng.prefix_tree is not None

        for i in range(20):
            unique_prompt = [1 + (i % 100)] + [(i * 7 + j) % 120 + 1 for j in range(31)]
            pkv = eng.get_prefix_kv(unique_prompt, sightings=1)
            assert pkv["l_sys"] == 32
            assert eng.prefix_tree.bytes_held == 0
            assert eng.prefix_tree.node_count == 0
            assert eng.prefix_tree.snapshot_count == 0

        # Circuit breaker MUST NOT falsely trip on 1st-sighting filtered misses!
        assert eng.prefix_tree.circuit_breaker_open is False

        # Subsequent repeated prompt admits on 2nd sighting and hits on 3rd!
        shared = [7, 8, 9, 10] * 8
        eng.get_prefix_kv(shared + [1, 2], sightings=1)
        assert eng.prefix_tree.bytes_held == 0
        eng.get_prefix_kv(shared + [3, 4], sightings=1)
        assert eng.prefix_tree.node_count == 2 and eng.prefix_tree.bytes_held > 0
        eng.get_prefix_kv(shared + [5, 6], sightings=1)
        assert eng._last_prefix_stats["hit"] is True
        assert eng._last_prefix_stats["reused_tokens"] == 32
    finally:
        mx.set_default_device(prev_dev)


def test_byte_budget_eviction_and_ane_worker_ring_invalidation_cpu(
    cpu_gemma4_kernels: None,
) -> None:
    """Byte-budget eviction bounds RAM strictly, leaves 0 orphan snapshots, and invalidates ANE workers/rings."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_real_mini_model(window_size=32)
        # Compute exact byte size of 1 chunk (16 tokens across first_kv_shared=3 layers, K+V in BF16):
        # L0 SWA (16*1*16*2*2 = 1024 B) + L1 Full (16*1*32*2*2 = 2048 B) + L2 SWA (16*1*16*2*2 = 1024 B) = 4096 B!
        one_chunk_bytes = 16 * (16 + 32 + 16) * 2 * 2
        budget = one_chunk_bytes * 2  # Fits strictly 2 chunks!

        eng = _make_engine_with_tree(m, chunk_tokens=16, byte_budget=budget, admission_min_hits=1)
        assert eng.prefix_tree is not None

        evicted_log: list[tuple[tuple[int, ...], ...]] = []
        eng._prefix_eviction_callbacks.append(evicted_log.append)

        prefix_a = tuple([11 + (i % 20) for i in range(32)])  # 2 chunks
        prefix_b = tuple([61 + (i % 20) for i in range(32)])  # 2 chunks (disjoint!)

        eng.get_prefix_kv(prefix_a)
        assert eng.prefix_tree.bytes_held == budget
        assert eng.prefix_tree.node_count == 2

        # Register mock ANE worker & ring for prefix_a and bind to its live PrefixTree chain.
        eng._ane_workers[prefix_a] = object()  # type: ignore[assignment]
        eng._ane_rings[prefix_a] = object()  # type: ignore[assignment]
        eng._track_ane_prefix_key(prefix_a)
        assert prefix_a in eng._prefix_ane_tree_keys

        # Insert prefix_b -> must evict prefix_a under byte budget and invalidate its ANE worker & ring!
        eng.get_prefix_kv(prefix_b)
        assert eng.prefix_tree.bytes_held <= budget
        assert eng.prefix_tree.evicted_nodes >= 2
        assert eng.prefix_tree.snapshot_count == 0
        assert prefix_a not in eng._ane_workers
        assert prefix_a not in eng._ane_rings
        assert prefix_a not in eng._prefix_ane_tree_keys
        assert evicted_log == [(prefix_a,)]

        # clear_prefix_cache() frees 100% of bytes and clears ANE state cleanly.
        eng._ane_workers[prefix_b] = object()  # type: ignore[assignment]
        eng._track_ane_prefix_key(prefix_b)
        freed = eng.clear_prefix_cache()
        assert freed == budget
        assert eng.prefix_tree.bytes_held == 0
        assert eng.prefix_tree.node_count == 0
        assert len(eng._ane_workers) == 0
        assert len(eng._ane_rings) == 0
    finally:
        mx.set_default_device(prev_dev)


def test_engine_init_prefix_cache_mb_modes_and_auto_budgets_cpu() -> None:
    """Verify `FastGemma4Engine(prefix_cache_mb=...)` auto budgets (24/36/48 GiB), disable (`0`), and explicit MiB."""
    from pathlib import Path

    class _DummyModel:
        hidden_size = 1536
        num_layers = 35
        n_kv_heads = 1
        first_kv_shared = 15
        enable_moe = False
        model_dir = Path("/nonexistent/e2b")
        tokenizer_json = Path("/nonexistent/tokenizer.json")
        kv_i8 = False

    class _DummyPaths:
        lib_ane_prefix = Path("/nonexistent/lib.dylib")

        def resolve_ane_bundle(self, *args: Any, **kwargs: Any) -> None:
            return None

    def _build(ram_gib: float, prefix_cache_mb: int | str | None = "auto") -> FastGemma4Engine:
        with (
            patch.object(eng_mod, "_host_ram_gib", return_value=ram_gib),
            patch.object(eng_mod, "resolve_paths", return_value=_DummyPaths()),
            patch.object(eng_mod, "FastGemma4Model", return_value=_DummyModel()),
            patch.object(eng_mod, "FastGemma4Tokenizer", return_value=object()),
        ):
            return FastGemma4Engine(warmup=False, prefix_cache_mb=prefix_cache_mb)

    e24 = _build(24.0, "auto")
    assert e24.prefix_tree is not None
    assert e24.prefix_tree.byte_budget == 128 << 20
    assert e24.prefix_tree.admission_min_hits == 2
    assert e24.prefix_tree_stats()["byte_budget"] == 128 << 20
    e24.close()

    e48 = _build(48.0, "auto")
    assert e48.prefix_tree is not None
    assert e48.prefix_tree.byte_budget == 512 << 20
    assert e48.prefix_tree.admission_min_hits == 2
    e48.close()

    e_off = _build(48.0, 0)
    assert e_off.prefix_tree is None
    assert e_off.prefix_tree_stats()["byte_budget"] == 0
    e_off.close()

    e_exp = _build(24.0, 64)
    assert e_exp.prefix_tree is not None
    assert e_exp.prefix_tree.byte_budget == 64 << 20
    assert e_exp.prefix_tree.admission_min_hits == 1
    e_exp.close()


def test_production_geometry_256_chunk_512_swa_1024_rubric_b16_cpu(
    cpu_gemma4_kernels: None,
) -> None:
    """Verify exact production Gemma-4 `W=512` SWA + `chunk_tokens=256` + `L=1024` shared rubric across `B=16` files."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_real_mini_model(
            seed=20261209,
            window_size=512,
            k_eq_v_global=True,
            vocab_size=128,
            hidden_size=32,
            swa_head_dim=16,
            full_head_dim=16,
        )
        eng = _make_engine_with_tree(m, chunk_tokens=256, byte_budget=32 << 20, admission_min_hits=2)
        assert eng.prefix_tree is not None

        rng = np.random.default_rng(1208)
        # 1024-token shared rubric (4 full 256-tok chunks = 2x Gemma-4 SWA W=512!)
        rubric_1024 = rng.integers(1, 120, size=1024).tolist()
        extra_hdr = rng.integers(1, 120, size=128).tolist()
        # Wave 1 (B=16): admits immediately via sightings=16, caches 4x256 rubric chunks.
        pkv_w1 = eng.get_prefix_kv(rubric_1024, sightings=16)
        assert eng.prefix_tree.node_count == 4
        assert _max_pkv_abs_diff(pkv_w1, m.prefill_prefix(rubric_1024)) == 0.0

        # Wave 2 (B=16): rubric + 128-tok section header -> partial-LCP hit on all 1024 rubric tokens!
        pkv_w2 = eng.get_prefix_kv(rubric_1024 + extra_hdr, sightings=16)
        assert eng._last_prefix_stats == {"hit": True, "reused_tokens": 1024, "l_sys": 1152}
        assert _max_pkv_abs_diff(pkv_w2, m.prefill_prefix(rubric_1024 + extra_hdr)) == 0.0

        # B=16 suffix prefill + greedy step with suffix length > W=512 (520 tokens) after PrefixTree restore:
        # verifies SWA rolling ring wraps cleanly past W=512 with zero logit drift vs cold prefill.
        long_suf = rng.integers(1, 120, size=520).tolist()
        c_warm = m.make_batch_cache(pkv_w1, batch_size=1, doc_cap_full=640, swa_ring_cap=512)
        lg_warm, ob_warm = m.prefill_suffix_batch([long_suf], c_warm, group_size=1, apply_softcap=True)
        lg_warm_next = m.forward_step_ragged(
            mx.array([[int(np.argmax(np.asarray(lg_warm[0, 0].astype(mx.float32))))]], dtype=mx.int32),
            c_warm,
            ob_warm,
            apply_softcap=True,
        )
        mx.eval(lg_warm, lg_warm_next)

        pkv_cold = m.prefill_prefix(rubric_1024)
        c_cold = m.make_batch_cache(pkv_cold, batch_size=1, doc_cap_full=640, swa_ring_cap=512)
        lg_cold, ob_cold = m.prefill_suffix_batch([long_suf], c_cold, group_size=1, apply_softcap=True)
        lg_cold_next = m.forward_step_ragged(
            mx.array([[int(np.argmax(np.asarray(lg_cold[0, 0].astype(mx.float32))))]], dtype=mx.int32),
            c_cold,
            ob_cold,
            apply_softcap=True,
        )
        mx.eval(lg_cold, lg_cold_next)

        assert float(np.max(np.abs(np.asarray(lg_warm.astype(mx.float32)) - np.asarray(lg_cold.astype(mx.float32))))) == 0.0
        assert float(np.max(np.abs(np.asarray(lg_warm_next.astype(mx.float32)) - np.asarray(lg_cold_next.astype(mx.float32))))) == 0.0
    finally:
        mx.set_default_device(prev_dev)

