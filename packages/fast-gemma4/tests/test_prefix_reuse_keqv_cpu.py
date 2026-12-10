"""Pure-CPU regression tests for `fs-ef3o`: aligned `k_eq_v` V-only K reconstruction in `prefill_prefix` / `extend_prefix_kv`.

Verifies on `mx.cpu` (zero GPU lock, zero downloads, `< 1 s`):
- On `k_eq_v=True` V-only-eligible global layers (`D=512`, `8:1` GQA, `rotary_dims=128`), `prefill_prefix` and
  incremental `extend_prefix_kv` invoke `reconstruct_k_from_v_norm` for `s0 > 0` chunks (skipping `s0 == 0`)
  and match `_prefill_early14_slot_group` at 0.0 ULP across all SWA + global V-only KV layers.
- Negative control: bypassing aligned K reconstruction inside `prefill_prefix` breaks exactness at `s0 >= chunk_sz`.
- Zero-overhead guard: `reconstruct_k_from_v_norm` is never invoked on `k_eq_v=False` checkpoints (E2B/E4B)
  or when `FAST_GEMMA4_DISABLE_KEQV_V_ONLY=1`.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_gemma4.model as model_mod
from fast_gemma4.model import FastGemma4Model, _build_rope_inv_freq


def _apply_rope_cpu(x: mx.array, inv_freq: mx.array, positions: mx.array) -> mx.array:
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
    s0 = offset if isinstance(offset, int) else int(np.asarray(offset).reshape(-1)[0])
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


def _ref_geglu_split(gu: mx.array) -> mx.array:
    half = int(gu.shape[-1]) // 2
    g = gu[..., :half].astype(mx.float32)
    u = gu[..., half:].astype(mx.float32)
    gelu = 0.5 * g * (1.0 + mx.tanh(0.7978845608 * (g + 0.044715 * g * g * g)))
    return (gelu * u).astype(gu.dtype)


@pytest.fixture
def cpu_keqv_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_mod, "fused_qkv_packed_norm_rope", _ref_qkv_packed_norm_rope)
    monkeypatch.setattr(model_mod, "fused_kv_only_norm_rope_ragged", _ref_kv_only_norm_rope_ragged)
    monkeypatch.setattr(model_mod, "fused_geglu_split", _ref_geglu_split)


def _make_mini_keqv_model(*, k_eq_v: bool, seed: int = 20261210) -> FastGemma4Model:
    rng = np.random.default_rng(seed)

    def _lin(in_f: int, out_f: int) -> nn.Linear:
        mod = nn.Linear(in_f, out_f, bias=False)
        mod.weight = mx.array((rng.standard_normal((out_f, in_f)) * 0.12).astype(np.float32), dtype=mx.bfloat16)
        return mod

    def _norm(dim: int, *, spread: float = 0.15) -> mx.array:
        return mx.array((1.0 + spread * rng.standard_normal((dim,))).astype(np.float32), dtype=mx.bfloat16)

    hidden_size = 32
    intermediate_size = 64
    swa_hd = 16
    full_hd = 512
    n_q = 8
    n_kv = 1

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
    m.vocab_size = 128
    m.hidden_size = hidden_size
    m.intermediate_size = intermediate_size
    m.ple_dim = 0
    m._n_early_pli_layers = 0
    m.window_size = 32
    m.n_q_heads = n_q
    m.n_kv_heads = n_kv
    m.swa_head_dim = swa_hd
    m.full_head_dim = full_hd
    m.num_layers = 5
    m.num_kv_shared = 1
    m.first_kv_shared = 4
    m.layer_types = [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
        "full_attention",
    ]
    m.swa_layers = [0, 2]
    m.full_layers = [1, 3, 4]

    emb = nn.Embedding(128, hidden_size)
    emb.weight = mx.array((rng.standard_normal((128, hidden_size)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    m.embed_tokens = emb
    m.embed_scale = mx.array(hidden_size**0.5, dtype=mx.bfloat16)
    m.final_norm_w = _norm(hidden_size)
    m.lm_head = _lin(hidden_size, 128)
    m.w_lm_bf16_pad = None

    inv_swa = _build_rope_inv_freq({"head_dim": swa_hd}, is_full=False)
    inv_full = _build_rope_inv_freq(
        {
            "global_head_dim": full_hd,
            "rope_parameters": {"full_attention": {"rope_theta": 1_000_000.0, "partial_rotary_factor": 0.25}},
        },
        is_full=True,
    )

    w_ins = [_norm(hidden_size) for _ in range(5)]
    specs = [
        (False, False, 0, swa_hd, False, inv_swa),
        (True, False, 1, full_hd, k_eq_v, inv_full),
        (False, False, 2, swa_hd, False, inv_swa),
        (True, False, 3, full_hd, k_eq_v, inv_full),
        (True, True, 3, full_hd, False, inv_full),
    ]
    layers: list[dict[str, Any]] = []
    for i, (is_full, is_shared, prev_kv, hd, eff_keqv, inv_f) in enumerate(specs):
        q_dim = n_q * hd
        kv_dim = n_kv * hd if eff_keqv else 2 * n_kv * hd
        w_kn = (
            None
            if is_shared
            else mx.array((0.4 + rng.uniform(0.0, 3.0, size=(hd,))).astype(np.float32), dtype=mx.bfloat16)
        )
        layers.append(
            {
                "is_full": is_full,
                "is_shared": is_shared,
                "prev_kv": prev_kv,
                "head_dim": hd,
                "n_q_heads": n_q,
                "n_kv_heads": n_kv,
                "k_eq_v": eff_keqv,
                "qkv_proj": None if is_shared else _lin(hidden_size, q_dim + kv_dim),
                "q_proj": _lin(hidden_size, q_dim) if is_shared else None,
                "kv_proj_only": _lin(hidden_size, kv_dim) if i == m.first_kv_shared - 1 else None,
                "o_proj": _lin(q_dim, hidden_size),
                "gate_up_proj": _lin(hidden_size, intermediate_size * 2),
                "down_proj": _lin(intermediate_size, hidden_size),
                "w_in": w_ins[i],
                "w_qn": mx.array((0.5 + rng.uniform(0.0, 2.0, size=(hd,))).astype(np.float32), dtype=mx.bfloat16),
                "w_kn": w_kn,
                "w_post_attn": _norm(hidden_size),
                "w_pre_ff": _norm(hidden_size),
                "w_post_ff": _norm(hidden_size),
                "w_next_norm": w_ins[i + 1] if i + 1 < 5 else m.final_norm_w,
                "layer_scalar": mx.array([0.95], dtype=mx.bfloat16),
                "inv_freq": inv_f,
            }
        )
    m.layers = layers
    mx.eval(m.embed_tokens.weight, m.lm_head.weight, m.final_norm_w)
    return m


def _max_pkv_vs_slot_diff(pkv: dict[str, Any], cache: dict[str, Any], n_pos: int) -> dict[int, float]:
    layer_diffs: list[mx.array] = []
    for li, c in enumerate(cache["layers"]):
        if c["ring"]:
            cap = int(c["cap"])
            lo = max(0, n_pos - cap)
            ring_pos = mx.arange(lo, n_pos, dtype=mx.int32) & (cap - 1)
            dk = mx.max(mx.abs(pkv["k_sys"][li][lo:n_pos].astype(mx.float32) - c["k"][0, ring_pos].astype(mx.float32)))
            dv = mx.max(mx.abs(pkv["v_sys"][li][lo:n_pos].astype(mx.float32) - c["v"][0, ring_pos].astype(mx.float32)))
            layer_diffs.append(mx.maximum(dk, dv))
        elif c.get("v_only", False):
            dv = mx.max(mx.abs(pkv["v_sys"][li][:n_pos].astype(mx.float32) - c["v"][0, :n_pos].astype(mx.float32)))
            layer_diffs.append(dv)
        else:
            dk = mx.max(mx.abs(pkv["k_sys"][li][:n_pos].astype(mx.float32) - c["k"][0, :n_pos].astype(mx.float32)))
            dv = mx.max(mx.abs(pkv["v_sys"][li][:n_pos].astype(mx.float32) - c["v"][0, :n_pos].astype(mx.float32)))
            layer_diffs.append(mx.maximum(dk, dv))
    stacked = mx.stack(layer_diffs)
    mx.eval(stacked)
    return {li: float(v) for li, v in enumerate(np.asarray(stacked, dtype=np.float32).tolist())}


def test_prefill_prefix_and_extend_align_keqv_v_only_with_slot_path_cpu(
    cpu_keqv_kernels: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-ef3o`: `prefill_prefix` and `extend_prefix_kv` reconstruct K from stored V for `s0 > 0` on V-only layers."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_mini_keqv_model(k_eq_v=True)
        # Preserve all geometry guards while allowing CPU execution in pure-CPU CI.
        monkeypatch.setattr(
            m,
            "_can_use_keqv_v_only_layer",
            lambda l, *, use_kv_i8: bool(
                l.get("k_eq_v", False) and l.get("is_full", False) and int(l.get("head_dim", 0)) == 512
            ),
        )

        rec_calls: list[tuple[int, int, int]] = []
        orig_rec = model_mod.reconstruct_k_from_v_norm

        def _spy_rec(v_bhtd: mx.array, w_kn: mx.array, inv_freq: mx.array, pos_start: int = 0, *, rotary_dims: int = 128) -> mx.array:
            rec_calls.append((int(v_bhtd.shape[-2]), int(pos_start), int(rotary_dims)))
            return orig_rec(v_bhtd, w_kn, inv_freq, pos_start=pos_start, rotary_dims=rotary_dims)

        monkeypatch.setattr(model_mod, "reconstruct_k_from_v_norm", _spy_rec)

        rng = np.random.default_rng(1234)
        ids_48 = rng.integers(3, 120, size=48).tolist()  # 3 chunks of 16, exceeds W=32

        # 1. Cold `prefill_prefix`: skips s0=0, calls reconstruct_k_from_v_norm for s0=16 (L=32) and s0=32 (L=48).
        rec_calls.clear()
        pkv_cold = m.prefill_prefix(ids_48, chunk_sz=16)
        assert rec_calls == [(32, 0, 128), (48, 0, 128)]

        # 2. Incremental `extend_prefix_kv` (32 -> 48): matches cold `prefill_prefix` bit-for-bit.
        pkv_32 = m.prefill_prefix(ids_48[:32], chunk_sz=16)
        rec_calls.clear()
        pkv_ext = m.extend_prefix_kv(ids_48, parent_pkv=pkv_32, chunk_sz=16)
        assert rec_calls == [(48, 0, 128)]
        for li in range(m.first_kv_shared):
            assert np.array_equal(
                np.asarray(pkv_cold["k_sys"][li].astype(mx.float32)),
                np.asarray(pkv_ext["k_sys"][li].astype(mx.float32)),
            )
            assert np.array_equal(
                np.asarray(pkv_cold["v_sys"][li].astype(mx.float32)),
                np.asarray(pkv_ext["v_sys"][li].astype(mx.float32)),
            )

        # 3. Compare against `_prefill_early14_slot_group` on a `v_only=True` slot cache -> 0.0 ULP everywhere.
        empty_pkv = m.prefill_prefix([])
        cache = m.make_slot_cache(empty_pkv, batch_size=1, doc_cap_full=64, swa_ring_cap=32, kv_i8=False, keqv_v_only=True)
        assert [bool(c.get("v_only", False)) for c in cache["layers"]] == [False, True, False, True]
        assert cache["layers"][1]["k"] is None and cache["layers"][3]["k"] is None

        m._prefill_early14_slot_group([ids_48 + [7]], [0], cache, chunk_sz=16, start_s0=0)
        diffs_aligned = _max_pkv_vs_slot_diff(pkv_cold, cache, 48)
        assert diffs_aligned == {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}, f"Aligned diff non-zero: {diffs_aligned}"

        # 4. Negative control: disabling aligned K reconstruction ONLY in `prefill_prefix` reproduces drift on L2/L3.
        monkeypatch.setattr(m, "_can_use_keqv_v_only_layer", lambda *_a, **_kw: False)
        pkv_unaligned = m.prefill_prefix(ids_48, chunk_sz=16)
        diffs_unaligned = _max_pkv_vs_slot_diff(pkv_unaligned, cache, 48)
        assert diffs_unaligned[0] == 0.0
        assert diffs_unaligned[1] == 0.0
        assert max(diffs_unaligned[2], diffs_unaligned[3]) > 1e-3, (
            f"Negative control expected downstream L2/L3 drift, got {diffs_unaligned}"
        )
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("mode", ["non_keqv", "env_disabled"])
def test_prefill_prefix_keqv_alignment_zero_overhead_when_inactive_cpu(
    cpu_keqv_kernels: None,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """`reconstruct_k_from_v_norm` is never called on `k_eq_v=False` checkpoints or when `FAST_GEMMA4_DISABLE_KEQV_V_ONLY=1`."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        is_keqv = mode == "env_disabled"
        m = _make_mini_keqv_model(k_eq_v=is_keqv)
        if mode == "env_disabled":
            monkeypatch.setenv("FAST_GEMMA4_DISABLE_KEQV_V_ONLY", "1")
        else:
            monkeypatch.delenv("FAST_GEMMA4_DISABLE_KEQV_V_ONLY", raising=False)

        called = 0
        orig_rec = model_mod.reconstruct_k_from_v_norm

        def _spy_rec(*args: Any, **kwargs: Any) -> mx.array:
            nonlocal called
            called += 1
            return orig_rec(*args, **kwargs)

        monkeypatch.setattr(model_mod, "reconstruct_k_from_v_norm", _spy_rec)

        rng = np.random.default_rng(5678)
        ids_48 = rng.integers(3, 120, size=48).tolist()
        pkv = m.prefill_prefix(ids_48, chunk_sz=16)
        assert called == 0

        empty_pkv = m.prefill_prefix([])
        cache = m.make_slot_cache(empty_pkv, batch_size=1, doc_cap_full=64, swa_ring_cap=32, kv_i8=False)
        assert not any(c.get("v_only", False) for c in cache["layers"])
        m._prefill_early14_slot_group([ids_48 + [7]], [0], cache, chunk_sz=16, start_s0=0)
        assert _max_pkv_vs_slot_diff(pkv, cache, 48) == {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    finally:
        mx.set_default_device(prev_dev)
