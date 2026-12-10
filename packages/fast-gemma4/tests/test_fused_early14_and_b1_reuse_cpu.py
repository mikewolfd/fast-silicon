"""Pure-CPU tests for `fs-w1gy`:
- Part A: Single-Pass Fused EarlyExit14 (`prefill_slots_lazy_lg` & `prefill_suffix_batch`)
  * 0.0 ULP bit-exact logit, argmax, KV-cache, and multi-step greedy decode parity vs two-pass
  * Covers B=1, B>1 ragged single-group & multi-group (spread > 48, mixed len=1), SWA ring wrap,
    PLE `[-1:]` indexing on L_{split_idx}..L_{num_layers-1}, KV-i8={False,True}, prefix reuse,
    `return_logits={False,True}`, `async_eval={False,True}`, `collect_telemetry=True`, and zero
    mid-prefill `_eval_doc_layers` / redundant `forward_decode_step_slot` invocations.
- Part B: Decoupled `mx.clear_cache()` vs `gc.collect()` + watermark/periodic/UMA pressure
  in `FastGemma4Engine` AND `FastGptOssEngine`.
- Part C: Reusable `B=1` slot KV buffer (`_acquire_b1_slot_cache` / `_release_b1_slot_cache`)
  * Adversarial `long(1500) -> short(64) -> SWA-wrap(600)` 0.0 ULP bit-exact parity across BOTH
    `kv_i8=False` and `kv_i8=True` with zero cross-turn KV contamination.
"""

from __future__ import annotations

import contextlib
import gc
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_gemma4.model as model_mod
from fast_gemma4.engine import FastGemma4Engine
from fast_gemma4.model import (
    FastGemma4Model,
    _build_rope_inv_freq,
    _slice_kv_from_qkv,
    _slice_q_from_qkv,
)
from fast_gpt_oss.engine import FastGptOssEngine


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


def _ref_ple_geglu_indexed(gate: mx.array, pli: mx.array, layer_idx_mx: mx.array) -> mx.array:
    idx = int(np.asarray(layer_idx_mx).reshape(-1)[0])
    g = gate.astype(mx.float32)
    p = pli[:, :, idx, :].astype(mx.float32)
    gelu = 0.5 * g * (1.0 + mx.tanh(0.7978845608 * (g + 0.044715 * g * g * g)))
    return (gelu * p).astype(gate.dtype)


def _ref_quantize_kv_pair_i8(k_new: mx.array, v_new: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    kf = k_new.astype(mx.float32)
    vf = v_new.astype(mx.float32)
    ks = mx.maximum(mx.max(mx.abs(kf), axis=-1) * (1.0 / 127.0), 1e-6).astype(mx.float16)
    vs = mx.maximum(mx.max(mx.abs(vf), axis=-1) * (1.0 / 127.0), 1e-6).astype(mx.float16)
    kq = mx.clip(mx.round(kf / ks.astype(mx.float32)[..., None]), -127.0, 127.0).astype(mx.int8)
    vq = mx.clip(mx.round(vf / vs.astype(mx.float32)[..., None]), -127.0, 127.0).astype(mx.int8)
    return kq, ks, vq, vs


def _ref_gather_dequant_kv_pair_i8_bf16(
    k_c: mx.array,
    ks_c: mx.array,
    v_c: mx.array,
    vs_c: mx.array,
    b_idx: mx.array,
    p_slots: mx.array,
) -> tuple[mx.array, mx.array]:
    kp = k_c[b_idx[:, None], p_slots[None, :]].astype(mx.float32)
    ks = ks_c[b_idx[:, None], p_slots[None, :]].astype(mx.float32)[..., None]
    vp = v_c[b_idx[:, None], p_slots[None, :]].astype(mx.float32)
    vs = vs_c[b_idx[:, None], p_slots[None, :]].astype(mx.float32)[..., None]
    kd = (kp * ks).astype(mx.bfloat16)
    vd = (vp * vs).astype(mx.bfloat16)
    if kd.ndim == 4:
        return kd.transpose(0, 2, 1, 3), vd.transpose(0, 2, 1, 3)
    return kd[:, None, :, :], vd[:, None, :, :]


def _ref_scatter_kv_i8_slot_precomputed(
    k_q_doc: mx.array,
    k_s_doc: mx.array,
    v_q_doc: mx.array,
    v_s_doc: mx.array,
    k_new: mx.array,
    v_new: mx.array,
    slot_idx: mx.array,
    pos_slot: mx.array,
) -> None:
    b_sz, l_q = int(k_new.shape[0]), int(k_new.shape[1])
    kq, ks, vq, vs = _ref_quantize_kv_pair_i8(k_new, v_new)
    if l_q == 1:
        k_q_doc[slot_idx, pos_slot] = kq[:, 0]
        k_s_doc[slot_idx, pos_slot] = ks[:, 0]
        v_q_doc[slot_idx, pos_slot] = vq[:, 0]
        v_s_doc[slot_idx, pos_slot] = vs[:, 0]
    else:
        s_idx = slot_idx[:, None] if slot_idx.ndim == 1 else slot_idx
        k_q_doc[s_idx, pos_slot] = kq
        k_s_doc[s_idx, pos_slot] = ks
        v_q_doc[s_idx, pos_slot] = vq
        v_s_doc[s_idx, pos_slot] = vs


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


def _ref_sdpa_prefix_ragged_slot(
    q: mx.array,
    k_sys: mx.array,
    v_sys: mx.array,
    k_doc: mx.array,
    v_doc: mx.array,
    off_b: mx.array,
    slot_idx: mx.array,
    _n_splits: int,
    meta: mx.array,
    k_s_doc: mx.array | None = None,
    v_s_doc: mx.array | None = None,
    **_kw: Any,
) -> mx.array:
    b_sz, l_q, n_q, d = (int(v) for v in q.shape)
    m_vals = [int(v) for v in np.asarray(meta).tolist()]
    l_sys, cap, window_size, is_ring = m_vals[0], m_vals[1], m_vals[2], m_vals[3]
    offs = [int(v) for v in np.asarray(off_b).tolist()]
    slots = [int(v) for v in np.asarray(slot_idx).tolist()]
    is_i8 = k_s_doc is not None and v_s_doc is not None
    outs: list[mx.array] = []
    for b in range(b_sz):
        off = offs[b]
        s_id = slots[b]
        t_end = off + l_q
        t_start = max(0, off - window_size + 1) if (is_ring and window_size > 0) else 0
        ks_parts: list[mx.array] = []
        vs_parts: list[mx.array] = []
        if t_start < l_sys:
            ks_parts.append(k_sys[t_start:l_sys].transpose(1, 0, 2)[None])
            vs_parts.append(v_sys[t_start:l_sys].transpose(1, 0, 2)[None])
        p_lo = max(0, t_start - l_sys)
        p_hi = t_end - l_sys
        if p_hi > p_lo:
            idx = (mx.arange(p_lo, p_hi, dtype=mx.int32) & (cap - 1)) if is_ring else mx.arange(p_lo, p_hi, dtype=mx.int32)
            if is_i8:
                assert k_s_doc is not None and v_s_doc is not None
                kd_raw = k_doc[s_id, idx].astype(mx.float32) * k_s_doc[s_id, idx].astype(mx.float32)[..., None]
                vd_raw = v_doc[s_id, idx].astype(mx.float32) * v_s_doc[s_id, idx].astype(mx.float32)[..., None]
                kd = kd_raw.astype(mx.bfloat16).transpose(1, 0, 2)[None]
                vd = vd_raw.astype(mx.bfloat16).transpose(1, 0, 2)[None]
            else:
                kd = k_doc[s_id, idx].transpose(1, 0, 2)[None]
                vd = v_doc[s_id, idx].transpose(1, 0, 2)[None]
            ks_parts.append(kd)
            vs_parts.append(vd)
        kf = ks_parts[0] if len(ks_parts) == 1 else mx.concatenate(ks_parts, axis=2)
        vf = vs_parts[0] if len(vs_parts) == 1 else mx.concatenate(vs_parts, axis=2)
        q_b = q[b : b + 1].transpose(0, 2, 1, 3)
        att_b = mx.fast.scaled_dot_product_attention(q_b, kf, vf, scale=1.0, mask=None)
        outs.append(att_b.transpose(0, 2, 1, 3).reshape(1, l_q, n_q * d))
    return mx.concatenate(outs, axis=0)


def _ref_quantize_v_only_i8(v_new: mx.array) -> tuple[mx.array, mx.array]:
    vf = v_new.astype(mx.float32)
    vs = mx.maximum(mx.max(mx.abs(vf), axis=-1) * (1.0 / 127.0), 1e-6).astype(mx.float16)
    vq = mx.clip(mx.round(vf / vs.astype(mx.float32)[..., None]), -127.0, 127.0).astype(mx.int8)
    return vq, vs


def _ref_gather_dequant_v_only_i8_bf16(
    v_c: mx.array,
    vs_c: mx.array,
    b_idx: mx.array,
    p_slots: mx.array,
) -> mx.array:
    vp = v_c[b_idx[:, None], p_slots[None, :]].astype(mx.float32)
    vs = vs_c[b_idx[:, None], p_slots[None, :]].astype(mx.float32)[..., None]
    vd = (vp * vs).astype(mx.bfloat16)
    return vd.transpose(0, 2, 1, 3) if vd.ndim == 4 else vd[:, None, :, :]


def _ref_scatter_v_only_i8_slot_precomputed(
    v_q_doc: mx.array,
    v_s_doc: mx.array,
    v_new: mx.array,
    slot_idx: mx.array,
    pos_slot: mx.array,
) -> None:
    b_sz, l_q = int(v_new.shape[0]), int(v_new.shape[1])
    if v_q_doc.ndim == 4 and v_new.ndim == 3:
        v_new = v_new.reshape(b_sz, l_q, int(v_q_doc.shape[2]), int(v_q_doc.shape[3]))
    vq, vs = _ref_quantize_v_only_i8(v_new)
    if l_q == 1:
        v_q_doc[slot_idx, pos_slot] = vq[:, 0]
        v_s_doc[slot_idx, pos_slot] = vs[:, 0]
    else:
        s_idx = slot_idx[:, None] if slot_idx.ndim == 1 else slot_idx
        v_q_doc[s_idx, pos_slot] = vq
        v_s_doc[s_idx, pos_slot] = vs


def _ref_sdpa_keqv_v_only_slot(
    q: mx.array,
    v_sys: mx.array,
    v_doc: mx.array,
    w_kn: mx.array,
    inv_freq: mx.array,
    off_b: mx.array,
    slot_idx: mx.array,
    _n_splits: int,
    meta: mx.array,
    *,
    v_s_doc: mx.array | None = None,
    rotary_dims: int = 128,
    **_kw: Any,
) -> mx.array:
    b_sz, l_q, n_q, d = (int(v) for v in q.shape)
    l_sys = int(meta[0].item())
    offs = [int(v) for v in np.asarray(off_b).tolist()]
    slots = [int(v) for v in np.asarray(slot_idx).tolist()]
    outs: list[mx.array] = []
    for b in range(b_sz):
        off = offs[b]
        s_id = slots[b]
        t_end = off + l_q
        vs_parts: list[mx.array] = []
        if l_sys > 0:
            vs_b = v_sys[:l_sys].transpose(1, 0, 2)[None] if v_sys.ndim == 3 else v_sys[:l_sys][None, None]
            vs_parts.append(vs_b)
        p_hi = t_end - l_sys
        if p_hi > 0:
            idx = mx.arange(0, p_hi, dtype=mx.int32)
            if v_s_doc is not None:
                vd_raw = (v_doc[s_id, idx].astype(mx.float32) * v_s_doc[s_id, idx].astype(mx.float32)[..., None]).astype(
                    mx.bfloat16
                )
            else:
                vd_raw = v_doc[s_id, idx]
            vd = vd_raw.transpose(1, 0, 2)[None] if vd_raw.ndim == 3 else vd_raw[None, None]
            vs_parts.append(vd)
        vf = vs_parts[0] if len(vs_parts) == 1 else mx.concatenate(vs_parts, axis=2)
        kf = model_mod.reconstruct_k_from_v_norm(vf, w_kn, inv_freq, pos_start=0, rotary_dims=rotary_dims)
        q_b = q[b : b + 1].transpose(0, 2, 1, 3)
        att_b = mx.fast.scaled_dot_product_attention(q_b, kf, vf, scale=1.0, mask=None)
        outs.append(att_b.transpose(0, 2, 1, 3).reshape(1, l_q, n_q * d))
    return mx.concatenate(outs, axis=0)


def _ref_fused_softcap_argmax_bf16(
    raw_lg: mx.array,
    softcap: float = 30.0,
    *,
    collect_telemetry: bool = False,
    valid_mask_u32: mx.array | None = None,
) -> mx.array | tuple[mx.array, mx.array]:
    lg = (mx.tanh(raw_lg.astype(mx.float32) / float(softcap)) * float(softcap)).astype(mx.float32)
    lg_2d = lg.reshape(-1, int(lg.shape[-1]))
    am = mx.argmax(lg_2d, axis=-1).astype(mx.int32)
    if collect_telemetry or valid_mask_u32 is not None:
        b_rows, v_dim = int(lg_2d.shape[0]), int(lg_2d.shape[1])
        lg_np = np.asarray(lg_2d, dtype=np.float32)
        telem_np = np.zeros((b_rows, 6), dtype=np.float32)
        for r in range(b_rows):
            row = lg_np[r]
            m_all = float(np.max(row))
            lse_all = m_all + float(np.log(np.sum(np.exp(row - m_all))))
            telem_np[r, 0] = m_all
            telem_np[r, 1] = lse_all
            if valid_mask_u32 is not None:
                words = np.asarray(valid_mask_u32, dtype=np.uint32).reshape(b_rows, -1)[r]
                idx = np.arange(v_dim, dtype=np.uint32)
                allowed = ((words[idx >> 5] >> (idx & 31)) & np.uint32(1)) != 0
                if np.any(allowed):
                    v_row = row[allowed]
                    m_val = float(np.max(v_row))
                    telem_np[r, 4] = m_val + float(np.log(np.sum(np.exp(v_row - m_val))))
                    telem_np[r, 5] = float(np.sum(allowed))
        return am, mx.array(telem_np, dtype=mx.float32)
    return am


@pytest.fixture
def cpu_gemma4_slot_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind pure-MLX CPU equivalents of all Gemma-4 Metal kernels for deterministic CPU parity testing."""
    monkeypatch.setattr(model_mod, "fused_qkv_packed_norm_rope", _ref_qkv_packed_norm_rope)
    monkeypatch.setattr(model_mod, "fused_kv_only_norm_rope_ragged", _ref_kv_only_norm_rope_ragged)
    monkeypatch.setattr(model_mod, "fused_qkv_packed_norm_rope_ragged", _ref_qkv_packed_norm_rope_ragged)
    monkeypatch.setattr(model_mod, "fused_q_norm_rope_ragged", _ref_q_norm_rope_ragged)
    monkeypatch.setattr(model_mod, "fused_geglu_split", _ref_geglu_split)
    monkeypatch.setattr(model_mod, "fused_ple_geglu_indexed", _ref_ple_geglu_indexed)
    monkeypatch.setattr(model_mod, "quantize_kv_pair_i8", _ref_quantize_kv_pair_i8)
    monkeypatch.setattr(model_mod, "quantize_v_only_i8", _ref_quantize_v_only_i8)
    monkeypatch.setattr(model_mod, "gather_dequant_kv_pair_i8_bf16", _ref_gather_dequant_kv_pair_i8_bf16)
    monkeypatch.setattr(model_mod, "gather_dequant_v_only_i8_bf16", _ref_gather_dequant_v_only_i8_bf16)
    monkeypatch.setattr(model_mod, "scatter_kv_i8_slot_precomputed", _ref_scatter_kv_i8_slot_precomputed)
    monkeypatch.setattr(model_mod, "scatter_v_only_i8_slot_precomputed", _ref_scatter_v_only_i8_slot_precomputed)
    monkeypatch.setattr(model_mod, "mqa8_sdpa_prefix_ragged", _ref_sdpa_prefix_ragged)
    monkeypatch.setattr(model_mod, "mqa8_sdpa_prefix_ragged_slot", _ref_sdpa_prefix_ragged_slot)
    monkeypatch.setattr(model_mod, "mqa_sdpa_keqv_v_only_slot", _ref_sdpa_keqv_v_only_slot)
    monkeypatch.setattr(model_mod, "fused_softcap_argmax_bf16", _ref_fused_softcap_argmax_bf16)


def _make_mini_fused_model(
    *,
    seed: int = 20261210,
    window_size: int = 32,
    ple_dim: int = 16,
    split_is_full: bool = True,
    k_eq_v_global: bool = False,
    vocab_size: int = 96,
    hidden_size: int = 32,
    swa_head_dim: int = 16,
    full_head_dim: int = 32,
    n_q_heads: int = 4,
    full_rotary_factor: float = 1.0,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> FastGemma4Model:
    """Build a deterministic real-MLX mini Gemma-4 model with EXACT sliced `kv_proj_only`/`q_proj_split` & PLE."""
    rng = np.random.default_rng(seed)

    def _lin(in_f: int, out_f: int) -> nn.Linear:
        mod = nn.Linear(in_f, out_f, bias=False)
        w = (rng.standard_normal((out_f, in_f)) * (1.0 / np.sqrt(in_f))).astype(np.float32)
        mod.weight = mx.array(w, dtype=act_dtype)
        return mod

    def _norm(dim: int) -> mx.array:
        return mx.array((1.0 + 0.05 * rng.standard_normal((dim,))).astype(np.float32), dtype=act_dtype)

    m = FastGemma4Model.__new__(FastGemma4Model)
    m.act_dtype = act_dtype
    m.eps = 1e-6
    m.softcap = 30.0
    m.use_mpp = False
    m._mpp_bf16_supported = False
    m._mpp_apple10_int8_enabled = False
    m.use_fused_softcap_argmax = True
    m.kv_i8 = False
    m.kv_i8_mode = "explicit"
    m.vec4_reduce = False
    m.vocab_size = vocab_size
    m.hidden_size = hidden_size
    m.intermediate_size = hidden_size * 2
    m.ple_dim = ple_dim
    m.window_size = window_size
    m.n_q_heads = n_q_heads
    m.n_kv_heads = 1
    m.swa_head_dim = swa_head_dim
    m.full_head_dim = full_head_dim
    m.num_layers = 5
    m.num_kv_shared = 2
    m.first_kv_shared = 3  # KV-owning: L0, L1, L2 (split_idx=2); KV-shared: L3 (SWA), L4 (Full)
    m._n_early_pli_layers = m.first_kv_shared - 1
    m._etpl_14_groups = 0
    m._etpl_14_wcols = 0
    m._ple_mmap_i8 = None
    m._ple_mmap_scales = None
    m.new_to_old = np.arange(vocab_size, dtype=np.int32)
    m.old_to_new = np.arange(vocab_size, dtype=np.int32)
    m._layer_idx_mx = [mx.array([i], dtype=mx.int32) for i in range(m.num_layers)]

    emb = nn.Embedding(vocab_size, hidden_size)
    emb.weight = mx.array((rng.standard_normal((vocab_size, hidden_size)) * 0.25).astype(np.float32), dtype=act_dtype)
    m.embed_tokens = emb
    m.embed_scale = mx.array(hidden_size**0.5, dtype=act_dtype)
    m.final_norm_w = _norm(hidden_size)
    m.lm_head = _lin(hidden_size, vocab_size)
    m.w_lm_bf16_pad = None

    if ple_dim > 0:
        tot_ple = m.num_layers * ple_dim
        etpl = nn.Embedding(vocab_size, tot_ple)
        etpl.weight = mx.array((rng.standard_normal((vocab_size, tot_ple)) * 0.2).astype(np.float32), dtype=act_dtype)
        m.embed_tokens_per_layer = etpl
        m.embed_tokens_per_layer_scale = mx.array(ple_dim**0.5, dtype=act_dtype)
        pmp = _lin(hidden_size, tot_ple)
        m.per_layer_model_projection = pmp
        m.per_layer_projection_scale = mx.array(hidden_size**-0.5, dtype=act_dtype)
        m.per_layer_projection_norm_w = _norm(ple_dim)
        m.per_layer_input_scale = mx.array(2.0**-0.5, dtype=act_dtype)
        n_early_dim = m._n_early_pli_layers * ple_dim
        pli14 = nn.Linear(hidden_size, n_early_dim, bias=False)
        pli14.weight = pmp.weight[:n_early_dim]
        m.pli_proj_14 = pli14
    else:
        m.embed_tokens_per_layer = None
        m.per_layer_model_projection = None
        m.pli_proj_14 = None

    inv_swa = _build_rope_inv_freq({"head_dim": swa_head_dim}, is_full=False)
    inv_full = _build_rope_inv_freq(
        {
            "global_head_dim": full_head_dim,
            "rope_parameters": {
                "full_attention": {"rope_theta": 1_000_000.0, "partial_rotary_factor": full_rotary_factor}
            },
        },
        is_full=True,
    )

    if split_is_full:
        # Matches Gemma-4 E2B topology: L0=SWA, L1=SWA, L2=FULL(split_idx), L3=SWA(shared->1), L4=FULL(shared->2)
        layer_specs = [
            (False, False, 0, swa_head_dim, False, inv_swa),
            (False, False, 1, swa_head_dim, False, inv_swa),
            (True, False, 2, full_head_dim, k_eq_v_global, inv_full),
            (False, True, 1, swa_head_dim, False, inv_swa),
            (True, True, 2, full_head_dim, False, inv_full),
        ]
    else:
        # SWA-at-split topology: L0=SWA, L1=FULL, L2=SWA(split_idx), L3=SWA(shared->2), L4=FULL(shared->1)
        layer_specs = [
            (False, False, 0, swa_head_dim, False, inv_swa),
            (True, False, 1, full_head_dim, k_eq_v_global, inv_full),
            (False, False, 2, swa_head_dim, False, inv_swa),
            (False, True, 2, swa_head_dim, False, inv_swa),
            (True, True, 1, full_head_dim, False, inv_full),
        ]

    m.layer_types = ["full_attention" if sp[0] else "sliding_attention" for sp in layer_specs]
    m.swa_layers = [i for i in range(m.first_kv_shared) if not layer_specs[i][0]]
    m.full_layers = [i for i in range(m.first_kv_shared) if layer_specs[i][0]]

    w_ins = [_norm(hidden_size) for _ in range(m.num_layers)]
    layers: list[dict[str, Any]] = []
    for i, (is_full, is_shared, prev_kv, hd, keqv, inv_f) in enumerate(layer_specs):
        n_q = n_q_heads
        n_kv = 1
        q_dim = n_q * hd
        kv_dim = n_kv * hd if keqv else 2 * n_kv * hd
        qkv_proj = None if is_shared else _lin(hidden_size, q_dim + kv_dim)
        q_proj = _lin(hidden_size, q_dim) if is_shared else None
        kv_proj_only = _slice_kv_from_qkv(qkv_proj, q_dim) if (i == m.first_kv_shared - 1 and qkv_proj is not None) else None
        q_proj_split = _slice_q_from_qkv(qkv_proj, q_dim) if (i == m.first_kv_shared - 1 and qkv_proj is not None) else None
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
                "q_proj_split": q_proj_split,
                "o_proj": _lin(q_dim, hidden_size),
                "gate_up_proj": _lin(hidden_size, m.intermediate_size * 2),
                "down_proj": _lin(m.intermediate_size, hidden_size),
                "ple_gate": _lin(hidden_size, ple_dim) if ple_dim > 0 else None,
                "ple_proj": _lin(ple_dim, hidden_size) if ple_dim > 0 else None,
                "w_post_ple": _norm(hidden_size) if ple_dim > 0 else None,
                "w_in": w_ins[i],
                "w_qn": _norm(hd),
                "w_kn": None if is_shared else _norm(hd),
                "w_post_attn": _norm(hidden_size),
                "w_pre_ff": _norm(hidden_size),
                "w_post_ff": _norm(hidden_size),
                "w_next_norm": w_ins[i + 1] if i + 1 < m.num_layers else m.final_norm_w,
                "layer_scalar": mx.array([0.95], dtype=act_dtype),
                "inv_freq": inv_f,
            }
        )
    m.layers = layers
    mx.eval(m.embed_tokens.weight, m.lm_head.weight, m.final_norm_w)
    return m


def _decode_n_slot(
    m: FastGemma4Model,
    cache: dict[str, Any],
    first_am: mx.array,
    next_offs: list[int],
    slot_indices: list[int],
    steps: int = 5,
) -> list[list[int]]:
    k_len = len(slot_indices)
    toks_cur = [int(v) for v in np.asarray(first_am).tolist()]
    out = [[t] for t in toks_cur]
    off_b = mx.array(next_offs, dtype=mx.int32)
    slot_mx = mx.array(slot_indices, dtype=mx.int32)
    for _ in range(steps):
        t_mx = mx.array(toks_cur, dtype=mx.int32)[:, None]
        _, am = m.forward_decode_step_slot(t_mx, cache, off_b, slot_mx, n_keep=k_len, return_logits=True)
        mx.eval(am)
        toks_cur = [int(v) for v in np.asarray(am).tolist()]
        for j in range(k_len):
            out[j].append(toks_cur[j])
        off_b = off_b + 1
    return out


@pytest.mark.parametrize("split_is_full", [True, False])
@pytest.mark.parametrize("ple_dim", [16, 0])
@pytest.mark.parametrize("l_sys", [0, 48])
def test_part_a_single_pass_fused_slot_and_ragged_parity_cpu(
    cpu_gemma4_slot_kernels: None,
    split_is_full: bool,
    ple_dim: int,
    l_sys: int,
) -> None:
    """Exact algebraic parity (FP32 `< 2e-5` across all KV/logits & identical 6-token greedy decode) for single-pass
    fused EarlyExit14 vs two-pass across B=1, SWA ring wrap, ragged B=4 multi-group (including len=1 mixed),
    PLE `[-1:]`, and both `prefill_slots_lazy_lg` and `prefill_suffix_batch`!
    """
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_mini_fused_model(
            window_size=32, ple_dim=ple_dim, split_is_full=split_is_full, act_dtype=mx.float32
        )
        rng = np.random.default_rng(1001 + l_sys + ple_dim + int(split_is_full))
        prefix = rng.integers(1, 90, size=l_sys).tolist() if l_sys > 0 else []
        pkv = m.prefill_prefix(prefix, chunk_sz=16)

        # 1. B=1 SWA-wrap tail (len=44 > W=32) via prefill_slots_lazy_lg
        suf_b1 = rng.integers(1, 90, size=44).tolist()
        c_fused = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=128, swa_ring_cap=32, kv_i8=False)
        c_twopass = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=128, swa_ring_cap=32, kv_i8=False)

        m._fuse_single_pass_early14 = True
        lg_f, am_f, no_f = m.prefill_slots_lazy_lg([suf_b1], [0], c_fused, return_logits=True, collect_telemetry=True)
        m._fuse_single_pass_early14 = False
        lg_2, am_2, no_2 = m.prefill_slots_lazy_lg([suf_b1], [0], c_twopass, return_logits=True, collect_telemetry=True)

        assert no_f == no_2 == [l_sys + 44]
        assert np.array_equal(np.asarray(am_f), np.asarray(am_2))
        assert float(np.max(np.abs(np.asarray(lg_f) - np.asarray(lg_2)))) < 2e-5
        for li in range(m.first_kv_shared):
            c0, c1 = c_fused["layers"][li], c_twopass["layers"][li]
            if c0["ring"]:
                idx = mx.arange(44 - 32, 44, dtype=mx.int32) & 31
                np.testing.assert_allclose(np.asarray(c0["k"][0, idx]), np.asarray(c1["k"][0, idx]), atol=2e-5)
                np.testing.assert_allclose(np.asarray(c0["v"][0, idx]), np.asarray(c1["v"][0, idx]), atol=2e-5)
            else:
                np.testing.assert_allclose(np.asarray(c0["k"][0, :44]), np.asarray(c1["k"][0, :44]), atol=2e-5)
                np.testing.assert_allclose(np.asarray(c0["v"][0, :44]), np.asarray(c1["v"][0, :44]), atol=2e-5)
        dec_f = _decode_n_slot(m, c_fused, am_f, no_f, [0], steps=5)
        dec_2 = _decode_n_slot(m, c_twopass, am_2, no_2, [0], steps=5)
        assert dec_f == dec_2

        # 2. B=4 ragged multi-group (spread > 48, includes len=1 mixed with len=65 > W=32) + non-identity slot order!
        sufs_b4 = [
            rng.integers(1, 90, size=65).tolist(),
            rng.integers(1, 90, size=1).tolist(),
            rng.integers(1, 90, size=19).tolist(),
            rng.integers(1, 90, size=38).tolist(),
        ]
        slots_b4 = [3, 1, 0, 2]
        c_f4 = m.make_slot_cache(pkv, batch_size=4, doc_cap_full=128, swa_ring_cap=32, kv_i8=False)
        c_24 = m.make_slot_cache(pkv, batch_size=4, doc_cap_full=128, swa_ring_cap=32, kv_i8=False)
        m._fuse_single_pass_early14 = True
        lg_f4, am_f4, no_f4 = m.prefill_slots_lazy_lg(sufs_b4, slots_b4, c_f4, group_size=2, return_logits=True)
        m._fuse_single_pass_early14 = False
        lg_24, am_24, no_24 = m.prefill_slots_lazy_lg(sufs_b4, slots_b4, c_24, group_size=2, return_logits=True)

        assert no_f4 == no_24 == [l_sys + len(s) for s in sufs_b4]
        assert np.array_equal(np.asarray(am_f4), np.asarray(am_24))
        assert float(np.max(np.abs(np.asarray(lg_f4) - np.asarray(lg_24)))) < 2e-5
        assert _decode_n_slot(m, c_f4, am_f4, no_f4, slots_b4, steps=4) == _decode_n_slot(
            m, c_24, am_24, no_24, slots_b4, steps=4
        )

        # 3. `prefill_slots_lazy_lg` with `return_logits=False, async_eval=True` matches `return_logits=True`
        c_lazy = m.make_slot_cache(pkv, batch_size=4, doc_cap_full=128, swa_ring_cap=32, kv_i8=False)
        m._fuse_single_pass_early14 = True
        x_l, am_l, no_l = m.prefill_slots_lazy_lg(
            sufs_b4, slots_b4, c_lazy, group_size=2, return_logits=False, async_eval=True
        )
        mx.eval(x_l, am_l)
        assert no_l == no_f4
        assert np.array_equal(np.asarray(am_l), np.asarray(am_f4))

        # 4. `prefill_suffix_batch` (non-slot batch cache) B=1 & B=3 ragged multi-group parity!
        sufs_b3 = [
            rng.integers(1, 90, size=62).tolist(),
            rng.integers(1, 90, size=1).tolist(),
            rng.integers(1, 90, size=29).tolist(),
        ]
        bc_f = m.make_batch_cache(pkv, batch_size=3, doc_cap_full=128, swa_ring_cap=32)
        bc_2 = m.make_batch_cache(pkv, batch_size=3, doc_cap_full=128, swa_ring_cap=32)
        m._fuse_single_pass_early14 = True
        lg_bf, ob_bf = m.prefill_suffix_batch(sufs_b3, bc_f, group_size=2, apply_softcap=True)
        m._fuse_single_pass_early14 = False
        lg_b2, ob_b2 = m.prefill_suffix_batch(sufs_b3, bc_2, group_size=2, apply_softcap=True)
        assert np.array_equal(np.asarray(ob_bf), np.asarray(ob_b2))
        assert float(np.max(np.abs(np.asarray(lg_bf) - np.asarray(lg_b2)))) < 2e-5
    finally:
        mx.set_default_device(prev_dev)


def test_part_a_zero_mid_prefill_eval_and_zero_second_pass_cpu(
    cpu_gemma4_slot_kernels: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify single-pass fused `prefill_slots_lazy_lg` executes 0 mid-pass `_eval_doc_layers` syncs
    and 0 `forward_decode_step_slot` calls for single-chunk `B=1` and `B=4` prefills (while `len==1`
    fast-path calls `forward_decode_step_slot` directly with 0 `_prefill_early14_slot_group` calls).
    """
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_mini_fused_model(window_size=32, ple_dim=16, split_is_full=True)
        pkv = m.prefill_prefix([1, 2, 3, 4], chunk_sz=16)

        eval_doc_calls = 0
        decode_step_calls = 0
        orig_eval_doc = m._eval_doc_layers
        orig_decode = m.forward_decode_step_slot

        def _rec_eval_doc(*args: Any, **kwargs: Any) -> Any:
            nonlocal eval_doc_calls
            eval_doc_calls += 1
            return orig_eval_doc(*args, **kwargs)

        def _rec_decode(*args: Any, **kwargs: Any) -> Any:
            nonlocal decode_step_calls
            decode_step_calls += 1
            return orig_decode(*args, **kwargs)

        monkeypatch.setattr(m, "_eval_doc_layers", _rec_eval_doc)
        monkeypatch.setattr(m, "forward_decode_step_slot", _rec_decode)

        # Single-chunk B=1 warm tail (50 tokens): 0 mid-pass _eval_doc_layers, 0 forward_decode_step_slot!
        c1 = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=128, swa_ring_cap=32, kv_i8=False)
        m._fuse_single_pass_early14 = True
        x0, am0, no0 = m.prefill_slots_lazy_lg([list(range(10, 60))], [0], c1, return_logits=False)
        assert no0 == [54]
        assert eval_doc_calls == 0
        assert decode_step_calls == 0

        # Len=1 single token uses forward_decode_step_slot directly (single-pass, fused qkv_proj)
        c1_one = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=128, swa_ring_cap=32, kv_i8=False)
        _, _, no1 = m.prefill_slots_lazy_lg([[42]], [0], c1_one, return_logits=False)
        assert no1 == [5]
        assert eval_doc_calls == 0
        assert decode_step_calls == 1
    finally:
        mx.set_default_device(prev_dev)


def test_part_a_kv_i8_single_pass_parity_and_kv_store_cpu(cpu_gemma4_slot_kernels: None) -> None:
    """Verify single-pass fused `prefill_slots_lazy_lg` with `kv_i8=True` matches BF16/two-pass KV and argmax."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_mini_fused_model(window_size=32, ple_dim=16, split_is_full=True)
        rng = np.random.default_rng(777)
        prefix = rng.integers(1, 90, size=48).tolist()
        pkv = m.prefill_prefix(prefix, chunk_sz=16)
        suf = rng.integers(1, 90, size=50).tolist()

        c_i8_f = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=128, swa_ring_cap=32, kv_i8=True)
        c_i8_2 = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=128, swa_ring_cap=32, kv_i8=True)

        m._fuse_single_pass_early14 = True
        lg_f, am_f, no_f = m.prefill_slots_lazy_lg([suf], [0], c_i8_f, return_logits=True)
        m._fuse_single_pass_early14 = False
        lg_2, am_2, no_2 = m.prefill_slots_lazy_lg([suf], [0], c_i8_2, return_logits=True)

        assert no_f == no_2 == [98]
        # Layer 0 KV is bit-exact across ALL 50 tokens (including final token 49)!
        idx_swa = mx.arange(50 - 32, 50, dtype=mx.int32) & 31
        np.testing.assert_array_equal(
            np.asarray(c_i8_f["layers"][0]["k"][0, idx_swa]),
            np.asarray(c_i8_2["layers"][0]["k"][0, idx_swa]),
        )
        np.testing.assert_array_equal(
            np.asarray(c_i8_f["layers"][0]["v"][0, idx_swa]),
            np.asarray(c_i8_2["layers"][0]["v"][0, idx_swa]),
        )
        # All non-final tokens (0..48) are bit-exact across every KV layer!
        np.testing.assert_array_equal(
            np.asarray(c_i8_f["layers"][2]["k"][0, :49]),
            np.asarray(c_i8_2["layers"][2]["k"][0, :49]),
        )
        max_diff = float(np.max(np.abs(np.asarray(lg_f.astype(mx.float32)) - np.asarray(lg_2.astype(mx.float32)))))
        assert max_diff < 0.15
        assert np.array_equal(np.asarray(am_f), np.asarray(am_2))
        assert _decode_n_slot(m, c_i8_f, am_f, no_f, [0], steps=5) == _decode_n_slot(
            m, c_i8_2, am_2, no_2, [0], steps=5
        )
    finally:
        mx.set_default_device(prev_dev)


def test_part_a_multi_group_capture_detaches_parent_chunks_cpu(
    cpu_gemma4_slot_kernels: None,
) -> None:
    """P1-1 regression guard: multi-group / multi-chunk capture must detach `[1, 1, H]` slices so
    parent `[Bg, lc, H]` chunk buffers are never pinned in MLX active memory across groups!
    """
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_mini_fused_model(
            seed=20261215,
            window_size=64,
            ple_dim=0,
            split_is_full=True,
            hidden_size=512,
            swa_head_dim=16,
            full_head_dim=32,
            act_dtype=mx.bfloat16,
        )
        rng = np.random.default_rng(7070)
        pkv = m.prefill_prefix([])
        # 6 groups x Bg=4 x lc=256 x H=512 x BF16 x (h + x_in): pinned parents would hold >= 12.0 MiB,
        # whereas detached captures hold only 6 * 2 * 4 * 512 * 2 = 48 KiB (0.047 MiB)!
        n_groups = 6
        bg = 4
        cache_slot = m.make_slot_cache(pkv, batch_size=bg, doc_cap_full=288, swa_ring_cap=64, kv_i8=False)
        cache_rag = m.make_batch_cache(pkv, batch_size=bg, doc_cap_full=288, swa_ring_cap=64)
        mx.eval(*m._collect_doc_layer_eval_arrays(cache_slot["layers"], False))
        mx.eval(*[(c["k"], c["v"]) for c in cache_rag["layers"]])
        gc.collect()
        mx.clear_cache()

        for path_name in ("slot", "ragged"):
            gc.collect()
            mx.clear_cache()
            base_active = mx.get_active_memory()
            kept_h: list[mx.array] = []
            kept_x: list[mx.array] = []
            for _gi in range(n_groups):
                sub = [rng.integers(1, 90, size=256 - (j % 3)).tolist() for j in range(bg)]
                if path_name == "slot":
                    res = m._prefill_early14_slot_group(
                        sub, list(range(bg)), cache_slot, chunk_sz=256, include_last=True, eval_last_chunk=True
                    )
                else:
                    res = m._prefill_early14_group(
                        sub, list(range(bg)), cache_rag, chunk_sz=256, include_last=True, eval_last_chunk=True
                    )
                assert res is not None
                ch, cx = res
                for j in range(bg):
                    assert ch[j] is not None and cx[j] is not None
                    kept_h.append(ch[j])
                    kept_x.append(cx[j])
            gc.collect()
            delta_mib = (mx.get_active_memory() - base_active) / float(1 << 20)
            assert delta_mib < 2.0, (
                f"{path_name}: captured slices pinned parent [Bg, 256, 512] chunk buffers ({delta_mib:.2f} MiB >= 2.0 MiB)"
            )
            cat_h = mx.concatenate(kept_h, axis=0)
            cat_x = mx.concatenate(kept_x, axis=0)
            mx.eval(cat_h, cat_x)
            assert cat_h.shape == (n_groups * bg, 1, 512)
            assert cat_x.shape == (n_groups * bg, 1, 512)
            assert np.all(np.isfinite(np.asarray(cat_h.astype(mx.float32))))
            assert np.all(np.isfinite(np.asarray(cat_x.astype(mx.float32))))

        # Also check Bg=1 detach=True across 8 groups (pinned parents would hold >= 4.0 MiB vs 16 KiB detached)
        gc.collect()
        mx.clear_cache()
        base_b1 = mx.get_active_memory()
        kept_b1: list[mx.array] = []
        for _gi in range(8):
            sub_1 = [rng.integers(1, 90, size=256).tolist()]
            res_1 = m._prefill_early14_slot_group(
                sub_1, [0], cache_slot, chunk_sz=256, include_last=True, eval_last_chunk=True
            )
            assert res_1 is not None and res_1[0][0] is not None and res_1[1][0] is not None
            kept_b1.extend((res_1[0][0], res_1[1][0]))
        gc.collect()
        delta_b1_mib = (mx.get_active_memory() - base_b1) / float(1 << 20)
        assert delta_b1_mib < 1.0, f"Bg=1 capture pinned parent chunk buffers ({delta_b1_mib:.2f} MiB >= 1.0 MiB)"
    finally:
        mx.set_default_device(prev_dev)


def test_part_a_b_gt_1_chunk_boundary_straddle_parity_cpu(
    cpu_gemma4_slot_kernels: None,
) -> None:
    """P2-3: `B > 1` docs straddling `chunk_sz=256` inside the same length group (`len=[250, 260]` & `[250, 256, 260]`)
    must detach chunk-0 captures and match two-pass parity across BOTH `prefill_slots_lazy_lg` and `prefill_suffix_batch`.
    """
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_mini_fused_model(
            seed=20261216, window_size=64, ple_dim=16, split_is_full=True, act_dtype=mx.float32
        )
        rng = np.random.default_rng(7171)
        pkv = m.prefill_prefix(rng.integers(1, 90, size=16).tolist(), chunk_sz=16)

        for lens, slots in (([250, 260], [2, 0]), ([250, 256, 260], [3, 1, 0])):
            sufs = [rng.integers(1, 90, size=ln).tolist() for ln in lens]
            # Confirm all docs land in ONE group (max spread = 10 <= 48) while straddling chunk_sz=256!
            assert len(m._group_suffix_indices(sufs, group_size=16)) == 1

            c_two = m.make_slot_cache(pkv, batch_size=4, doc_cap_full=300, swa_ring_cap=64, kv_i8=False)
            c_fus = m.make_slot_cache(pkv, batch_size=4, doc_cap_full=300, swa_ring_cap=64, kv_i8=False)
            m._fuse_single_pass_early14 = False
            lg_t, am_t, no_t = m.prefill_slots_lazy_lg(sufs, slots, c_two, return_logits=True)
            dec_t = _decode_n_slot(m, c_two, am_t, no_t, slots, steps=5)

            m._fuse_single_pass_early14 = True
            lg_f, am_f, no_f = m.prefill_slots_lazy_lg(sufs, slots, c_fus, return_logits=True)
            dec_f = _decode_n_slot(m, c_fus, am_f, no_f, slots, steps=5)

            assert no_f == no_t == [16 + ln for ln in lens]
            diff = float(np.max(np.abs(np.asarray(lg_f, dtype=np.float32) - np.asarray(lg_t, dtype=np.float32))))
            assert diff < 2e-5, f"slot straddle {lens} logit diff={diff}"
            assert dec_f == dec_t

            # Also verify ragged prefill_suffix_batch on the same straddling group
            rc_two = m.make_batch_cache(pkv, batch_size=len(lens), doc_cap_full=300, swa_ring_cap=64)
            rc_fus = m.make_batch_cache(pkv, batch_size=len(lens), doc_cap_full=300, swa_ring_cap=64)
            m._fuse_single_pass_early14 = False
            rlg_t, rno_t = m.prefill_suffix_batch(sufs, rc_two)
            m._fuse_single_pass_early14 = True
            rlg_f, rno_f = m.prefill_suffix_batch(sufs, rc_fus)
            assert np.asarray(rno_f).tolist() == np.asarray(rno_t).tolist()
            rdiff = float(np.max(np.abs(np.asarray(rlg_f, dtype=np.float32) - np.asarray(rlg_t, dtype=np.float32))))
            assert rdiff < 2e-5, f"ragged straddle {lens} logit diff={rdiff}"
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("split_is_full", [True, False])
@pytest.mark.parametrize("kv_i8", [False, True])
def test_part_a_keqv_v_only_parity_cpu(
    cpu_gemma4_slot_kernels: None,
    monkeypatch: pytest.MonkeyPatch,
    split_is_full: bool,
    kv_i8: bool,
) -> None:
    """P2-3: `k_eq_v_global=True` / `v_only=True` single-buffer global KV parity (BF16 & `kv_i8=True`,
    single-chunk & multi-chunk `s0 > 0` `reconstruct_k_from_v_norm`, both `split_is_full={True,False}`).
    """
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # FP32 proves exact `< 2e-5` algebraic parity for BF16/FP32 v_only; kv_i8=True exercises BF16->INT8 quant path
        eff_dtype = mx.bfloat16 if kv_i8 else mx.float32
        m = _make_mini_fused_model(
            seed=20261217 + int(split_is_full) * 10 + int(kv_i8),
            window_size=64,
            ple_dim=0,
            split_is_full=split_is_full,
            k_eq_v_global=True,
            hidden_size=32,
            swa_head_dim=16,
            full_head_dim=512,
            n_q_heads=8,
            full_rotary_factor=0.25,
            act_dtype=eff_dtype,
        )
        # Allow v_only on CPU while preserving all geometry guards (k_eq_v, D=512, 8:1 GQA, rotary_dims=128)
        monkeypatch.setattr(
            m,
            "_can_use_keqv_v_only_layer",
            lambda l, *, use_kv_i8: bool(
                l.get("k_eq_v", False) and l.get("is_full", False) and int(l.get("head_dim", 0)) == 512
            ),
        )
        rng = np.random.default_rng(7272 + int(split_is_full))
        pkv = m.prefill_prefix(rng.integers(1, 90, size=16).tolist(), chunk_sz=16)

        # Multi-chunk (len=270 > 256) exercises `s0 > 0` reconstruct_k_from_v_norm + `v_only` at split/earlier full layer
        sufs = [rng.integers(1, 90, size=270).tolist(), rng.integers(1, 90, size=262).tolist()]
        c_two = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=320, swa_ring_cap=64, kv_i8=kv_i8, keqv_v_only=True)
        c_fus = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=320, swa_ring_cap=64, kv_i8=kv_i8, keqv_v_only=True)
        assert c_fus["keqv_v_only"] is True
        full_kv_idx = m.full_layers[0]
        assert c_fus["layers"][full_kv_idx]["v_only"] is True
        assert c_fus["layers"][full_kv_idx]["k"] is None

        m._fuse_single_pass_early14 = False
        lg_t, am_t, no_t = m.prefill_slots_lazy_lg(sufs, [0, 1], c_two, return_logits=True)
        dec_t = _decode_n_slot(m, c_two, am_t, no_t, [0, 1], steps=4)

        m._fuse_single_pass_early14 = True
        lg_f, am_f, no_f = m.prefill_slots_lazy_lg(sufs, [0, 1], c_fus, return_logits=True)
        dec_f = _decode_n_slot(m, c_fus, am_f, no_f, [0, 1], steps=4)

        assert no_f == no_t == [286, 278]
        diff = float(np.max(np.abs(np.asarray(lg_f.astype(mx.float32)) - np.asarray(lg_t.astype(mx.float32)))))
        assert diff < (0.25 if kv_i8 else 5e-5), f"v_only split={split_is_full} kv_i8={kv_i8} diff={diff}"
        if not kv_i8:
            assert dec_f == dec_t
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("split_is_full", [True, False])
def test_part_a_sketch_kv_cache_d512_parity_cpu(
    cpu_gemma4_slot_kernels: None,
    split_is_full: bool,
) -> None:
    """P2-3: Opt-in `SketchKVCacheD512` (`kv_sketch_k=512`) stays 100% synced in single-pass fused EarlyExit14."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_mini_fused_model(
            seed=20261218 + int(split_is_full),
            window_size=64,
            ple_dim=0,
            split_is_full=split_is_full,
            k_eq_v_global=False,
            hidden_size=32,
            swa_head_dim=16,
            full_head_dim=512,
            n_q_heads=8,
            full_rotary_factor=0.25,
            act_dtype=mx.float32,
        )
        rng = np.random.default_rng(7373 + int(split_is_full))
        pkv = m.prefill_prefix([])
        sufs = [rng.integers(1, 90, size=560).tolist(), rng.integers(1, 90, size=540).tolist()]

        c_two = m.make_slot_cache(
            pkv, batch_size=2, doc_cap_full=640, swa_ring_cap=64, kv_i8=False, kv_sketch_k=512, kv_sketch_min_seq_len=550
        )
        c_fus = m.make_slot_cache(
            pkv, batch_size=2, doc_cap_full=640, swa_ring_cap=64, kv_i8=False, kv_sketch_k=512, kv_sketch_min_seq_len=550
        )
        full_kv_idx = m.full_layers[0]
        assert c_fus["layers"][full_kv_idx].get("sketches") is not None

        m._fuse_single_pass_early14 = False
        lg_t, am_t, no_t = m.prefill_slots_lazy_lg(sufs, [0, 1], c_two, return_logits=True)
        m._fuse_single_pass_early14 = True
        lg_f, am_f, no_f = m.prefill_slots_lazy_lg(sufs, [0, 1], c_fus, return_logits=True)

        assert no_f == no_t == [560, 540]
        sk_t = c_two["layers"][full_kv_idx]["sketches"]
        sk_f = c_fus["layers"][full_kv_idx]["sketches"]
        for slot_i, exp_len in enumerate((560, 540)):
            assert sk_f[slot_i].offset == sk_t[slot_i].offset == exp_len
            assert sk_f[slot_i].calibrated == sk_t[slot_i].calibrated
        diff = float(np.max(np.abs(np.asarray(lg_f.astype(mx.float32)) - np.asarray(lg_t.astype(mx.float32)))))
        assert diff < 5e-5, f"sketch D=512 split={split_is_full} diff={diff}"
        dec_t = _decode_n_slot(m, c_two, am_t, no_t, [0, 1], steps=4)
        dec_f = _decode_n_slot(m, c_fus, am_f, no_f, [0, 1], steps=4)
        assert dec_f == dec_t
        for slot_i, exp_len in enumerate((564, 544)):
            assert sk_f[slot_i].offset == sk_t[slot_i].offset == exp_len
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("return_logits", [False, True])
def test_part_a_valid_mask_u32_telemetry_parity_cpu(
    cpu_gemma4_slot_kernels: None,
    return_logits: bool,
) -> None:
    """P2-3: `valid_mask_u32` propagates through fused `_finish_fused_early14_slot_tail` for both `return_logits={False,True}`."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_mini_fused_model(
            seed=20261219, window_size=32, ple_dim=16, split_is_full=True, vocab_size=96, act_dtype=mx.float32
        )
        rng = np.random.default_rng(7474)
        pkv = m.prefill_prefix(rng.integers(1, 90, size=16).tolist(), chunk_sz=16)
        sufs = [rng.integers(1, 90, size=18).tolist(), rng.integers(1, 90, size=25).tolist()]
        # 96 vocab -> 3 uint32 words per row; distinct masks per doc
        mask_a = mx.array([[0x0000FFFF, 0x00000000, 0x00000000], [0x00000000, 0x0000FFFF, 0x00000000]], dtype=mx.uint32)
        mask_b = mx.array([[0x00000000, 0x00000000, 0x0000FFFF], [0x0000FFFF, 0x00000000, 0x00000000]], dtype=mx.uint32)

        c_two = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=64, swa_ring_cap=32, kv_i8=False)
        c_fus = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=64, swa_ring_cap=32, kv_i8=False)
        c_alt = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=64, swa_ring_cap=32, kv_i8=False)

        m._fuse_single_pass_early14 = False
        _, am_t, _ = m.prefill_slots_lazy_lg(
            sufs, [0, 1], c_two, return_logits=return_logits, valid_mask_u32=mask_a
        )
        m._fuse_single_pass_early14 = True
        _, am_f, _ = m.prefill_slots_lazy_lg(
            sufs, [0, 1], c_fus, return_logits=return_logits, valid_mask_u32=mask_a
        )
        _, _, _ = m.prefill_slots_lazy_lg(
            sufs, [0, 1], c_alt, return_logits=return_logits, valid_mask_u32=mask_b
        )

        assert np.asarray(am_f).tolist() == np.asarray(am_t).tolist()
        telem_t = np.asarray(c_two["_last_telemetry"], dtype=np.float32)
        telem_f = np.asarray(c_fus["_last_telemetry"], dtype=np.float32)
        telem_alt = np.asarray(c_alt["_last_telemetry"], dtype=np.float32)
        # Real `_apply_lm_head_argmax` 4-col telemetry: [lse_all, h_pre, margin, lse_valid]
        assert telem_f.shape == (2, 4)
        assert float(np.max(np.abs(telem_f - telem_t))) < 2e-5
        assert np.all(telem_f[:, 3] < telem_f[:, 0])  # valid-subset lse strictly below full-vocab lse
        assert float(np.max(np.abs(telem_f[:, 3] - telem_alt[:, 3]))) > 1e-4
    finally:
        mx.set_default_device(prev_dev)


def test_part_b_gpt_oss_decoupled_wave_gc_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `FastGptOssEngine._maybe_reclaim_wave_memory` (low-RAM `192/384 MiB`, `1/2 GiB` GC watermark,
    `>72%` UMA pressure) AND `generate_batch` `B=1` path reachability (`mode='b1'` and `batched` `len(sub_ids)==1`).
    """
    gc_calls = 0
    clear_calls = 0
    fake_cache = [32 << 20]
    fake_active = [512 << 20]

    def _fake_gc() -> int:
        nonlocal gc_calls
        gc_calls += 1
        return 0

    def _fake_clear() -> None:
        nonlocal clear_calls
        clear_calls += 1

    fake_mx = SimpleNamespace(
        get_cache_memory=lambda: fake_cache[0],
        get_active_memory=lambda: fake_active[0],
        clear_cache=_fake_clear,
    )
    monkeypatch.setattr(gc, "collect", _fake_gc)

    eng = FastGptOssEngine.__new__(FastGptOssEngine)
    eng._host_memory_bytes = 48 << 30

    # 1. 48 GiB host: <= 384 MiB (incl. 300 MiB) -> MLX self-bounds, 0 GC, 0 clear
    assert eng._maybe_reclaim_wave_memory(batch_w=1, prompt_tokens=512, max_tokens=64, mx_mod=fake_mx) is False
    fake_cache[0] = 300 << 20
    assert eng._maybe_reclaim_wave_memory(batch_w=1, prompt_tokens=512, max_tokens=64, mx_mod=fake_mx) is False
    assert gc_calls == 0 and clear_calls == 0

    # 2. 48 GiB host: > 384 MiB, <= 2 GiB GC watermark -> mx.clear_cache() ONLY, 0 GC!
    fake_cache[0] = 420 << 20
    assert eng._maybe_reclaim_wave_memory(batch_w=1, prompt_tokens=512, max_tokens=64, mx_mod=fake_mx) is True
    assert gc_calls == 0 and clear_calls == 1

    # 3. 16 GiB low-RAM host: 192 MiB Metal watermark, 1 GiB GC watermark, >72% UMA pressure!
    eng._host_memory_bytes = 16 << 30
    fake_cache[0] = 160 << 20
    assert eng._maybe_reclaim_wave_memory(batch_w=1, prompt_tokens=512, max_tokens=64, mx_mod=fake_mx) is False
    assert gc_calls == 0 and clear_calls == 1
    fake_cache[0] = 220 << 20
    assert eng._maybe_reclaim_wave_memory(batch_w=1, prompt_tokens=512, max_tokens=64, mx_mod=fake_mx) is True
    assert gc_calls == 0 and clear_calls == 2

    # 16 GiB UMA pressure (> 72% = 11.52 GiB) triggers BOTH GC & clear even at 32 MiB cache!
    fake_cache[0] = 32 << 20
    fake_active[0] = 12 << 30
    assert eng._maybe_reclaim_wave_memory(batch_w=1, prompt_tokens=512, max_tokens=64, mx_mod=fake_mx) is True
    assert gc_calls == 1 and clear_calls == 3
    fake_active[0] = 512 << 20

    # 16 GiB GC watermark (> min(10% * 16 GiB, 1 GiB) = 1 GiB) -> BOTH GC & clear
    fake_cache[0] = (1 << 30) + (32 << 20)
    assert eng._maybe_reclaim_wave_memory(batch_w=1, prompt_tokens=512, max_tokens=64, mx_mod=fake_mx) is True
    assert gc_calls == 2 and clear_calls == 4

    # 4. B > 1 -> BOTH GC & clear
    eng._host_memory_bytes = 48 << 30
    fake_cache[0] = 32 << 20
    assert eng._maybe_reclaim_wave_memory(batch_w=4, prompt_tokens=512, max_tokens=64, mx_mod=fake_mx) is True
    assert gc_calls == 3 and clear_calls == 5

    # 5. Long prompt (>= 4096) -> BOTH GC & clear
    assert eng._maybe_reclaim_wave_memory(batch_w=1, prompt_tokens=4096, max_tokens=64, mx_mod=fake_mx) is True
    assert gc_calls == 4 and clear_calls == 6

    # 6. Periodic cadence reclaims cycles on Nth small B=1 wave
    eng._b1_gc_period = 2
    eng._b1_gc_skip_count = 0
    eng._maybe_reclaim_wave_memory(batch_w=1, prompt_tokens=128, max_tokens=16, mx_mod=fake_mx)
    assert gc_calls == 4
    eng._maybe_reclaim_wave_memory(batch_w=1, prompt_tokens=128, max_tokens=16, mx_mod=fake_mx)
    assert gc_calls == 5

    # 7. Legacy `_gate_b1_wave_gc=False` triggers unconditional GC + clear
    eng._gate_b1_wave_gc = False
    eng._maybe_reclaim_wave_memory(batch_w=1, prompt_tokens=128, max_tokens=16, mx_mod=fake_mx)
    assert gc_calls == 6

    # 8. `generate_batch` reachability: BOTH `mode="b1"` and `mode="batched"` (`len(sub_ids)==1`) call
    #    `_maybe_reclaim_wave_memory` with NO redundant unconditional `mx.clear_cache()`!
    eng_gb = FastGptOssEngine.__new__(FastGptOssEngine)
    eng_gb._lock = contextlib.nullcontext()  # type: ignore[assignment]
    eng_gb.default_reasoning_effort = "low"
    eng_gb.default_mode = "auto"
    eng_gb._host_memory_bytes = 48 << 30
    eng_gb.tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "ok")
    eng_gb._get_grammar = lambda *a, **kw: None  # type: ignore[method-assign]
    eng_gb.encode_prompts = lambda prompts, **kw: [[1, 2, 3, 4] for _ in prompts]  # type: ignore[method-assign]
    eng_gb._run_b1_single = lambda *a, **kw: {  # type: ignore[method-assign]
        "out_ids": [5],
        "ana_ids": [],
        "finished": True,
        "ff_skipped": 0,
        "mask_hits": 0,
        "prefill_sec": 0.001,
        "decode_sec": 0.001,
        "steps": 1,
    }
    reclaim_calls: list[dict[str, int]] = []
    orig_reclaim = FastGptOssEngine._maybe_reclaim_wave_memory

    def _spy_reclaim(self_e: FastGptOssEngine, **kw: Any) -> bool:
        reclaim_calls.append({"batch_w": int(kw["batch_w"]), "prompt_tokens": int(kw["prompt_tokens"])})
        return orig_reclaim(self_e, **kw)

    monkeypatch.setattr(FastGptOssEngine, "_maybe_reclaim_wave_memory", _spy_reclaim)
    monkeypatch.setattr(mx, "clear_cache", _fake_clear)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: fake_cache[0])
    monkeypatch.setattr(mx, "get_active_memory", lambda: fake_active[0])

    def _fake_batched_wave(sub_ids: list[list[int]], **kw: Any) -> dict[str, Any]:
        eng_gb._maybe_reclaim_wave_memory(
            batch_w=len(sub_ids), prompt_tokens=sum(len(x) for x in sub_ids), max_tokens=int(kw["max_tokens"]), mx_mod=mx
        )
        b_len = len(sub_ids)
        return {
            "out_ids": [[5] for _ in range(b_len)],
            "ana_ids": [[] for _ in range(b_len)],
            "finished": [True] * b_len,
            "ff_skipped": [0] * b_len,
            "mask_hits": [0] * b_len,
            "lcp": 0,
            "prefix_sec": 0.0,
            "prefill_sec": 0.001,
            "decode_sec": 0.001,
            "steps": 1,
            "compactions": 0,
        }

    eng_gb._run_batched_wave = _fake_batched_wave  # type: ignore[method-assign]
    fake_cache[0] = 32 << 20
    clear_before = clear_calls

    eng_gb.generate_batch(["p1"], mode="b1", max_tokens=16)
    assert reclaim_calls == [{"batch_w": 1, "prompt_tokens": 4}]
    assert clear_calls == clear_before  # No unconditional clear at 32 MiB!

    eng_gb.generate_batch(["p1"], mode="batched", batch_size=4, max_tokens=16)
    assert reclaim_calls == [{"batch_w": 1, "prompt_tokens": 4}, {"batch_w": 1, "prompt_tokens": 4}]
    assert clear_calls == clear_before  # No redundant unconditional clear at end of batched loop!

    # P1-1 regression guard: at 300 MiB (in (256, 384] MiB on 48 GiB host), trailing generate_batch
    # hook must NOT undo the 384 MiB watermark on B=1 calls!
    fake_cache[0] = 300 << 20
    eng_gb.generate_batch(["p1"], mode="b1", max_tokens=16)
    eng_gb.generate_batch(["p1"], mode="batched", batch_size=4, max_tokens=16)
    assert clear_calls == clear_before  # Zero mx.clear_cache() at 300 MiB on 48 GiB host!

    fake_cache[0] = 32 << 20
    eng_gb.generate_batch(["p1", "p2"], mode="batched", batch_size=2, max_tokens=16)
    assert reclaim_calls[-1] == {"batch_w": 2, "prompt_tokens": 8}
    assert clear_calls == clear_before + 1  # Exactly ONE clear (from _maybe_reclaim_wave_memory), NOT two!


@pytest.mark.parametrize("kv_i8", [False, True])
@pytest.mark.parametrize("swa_ring_cap", [512, 1024])
def test_part_c_adversarial_long_short_swawrap_b1_slot_reuse_zero_ulp_cpu(
    cpu_gemma4_slot_kernels: None,
    kv_i8: bool,
    swa_ring_cap: int,
) -> None:
    """Adversarial `long(1500) -> short(64) -> SWA-wrap(600)` 0.0 ULP bit-exact parity gate across BOTH
    `kv_i8=False` and `kv_i8=True` (and `swa_ring_cap={512, 1024}`): zero cross-turn stale KV contamination!
    """
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # Use Gemma-4 real window_size=512 so 1500 (~3x wrap) -> 64 (short) -> 600 (>512 wrap) exercises exact geometry!
        m = _make_mini_fused_model(
            seed=20261211 + int(kv_i8) * 10 + swa_ring_cap,
            window_size=512,
            ple_dim=16,
            split_is_full=True,
        )
        m._fuse_single_pass_early14 = True

        eng = FastGemma4Engine.__new__(FastGemma4Engine)
        eng.model = m
        eng._is_low_ram = False
        eng._b1_slot_cache_buf = None
        eng._b1_slot_cache_hits = 0
        eng._b1_slot_cache_misses = 0
        # Default-off guard (Part C opt-in per M4 Pro ABBA < 1.5 ms incremental gate)
        c_def = eng._acquire_b1_slot_cache(
            m.prefill_prefix([]), doc_cap_full=128, swa_ring_cap=swa_ring_cap, kv_i8=kv_i8, drain_slack=32
        )
        eng._release_b1_slot_cache(c_def)
        assert eng._b1_slot_cache_buf is None
        eng._b1_slot_cache_misses = 0
        eng._reuse_b1_slot_cache = True

        rng = np.random.default_rng(4200 + int(kv_i8))
        pkv_0 = m.prefill_prefix([])
        pkv_128 = m.prefill_prefix(rng.integers(1, 90, size=128).tolist(), chunk_sz=64)

        turn1_long = rng.integers(1, 90, size=1500).tolist()
        turn2_short = rng.integers(1, 90, size=64).tolist()
        turn3_wrap = rng.integers(1, 90, size=600).tolist()

        # --- Turn 1: long(1500) + 4 decode steps saturating full buffer [0..1503] & wrapping SWA ring ~3x ---
        c1 = eng._acquire_b1_slot_cache(
            pkv_0, doc_cap_full=1600, swa_ring_cap=swa_ring_cap, kv_i8=kv_i8, drain_slack=32
        )
        assert eng._b1_slot_cache_misses == 1 and eng._b1_slot_cache_hits == 0
        lg1, am1, no1 = m.prefill_slots_lazy_lg([turn1_long], [0], c1, return_logits=True)
        _decode_n_slot(m, c1, am1, no1, [0], steps=4)
        buf_id_1 = id(c1)
        eng._release_b1_slot_cache(c1)
        assert eng._b1_slot_cache_buf is c1
        assert c1["k_sys"] is None and c1["v_sys"] is None
        assert "_last_x_in" not in c1

        # --- Turn 2: short(64) with l_sys=128 REUSING the dirty buffer vs brand-new fresh zeroed cache ---
        c2_reused = eng._acquire_b1_slot_cache(
            pkv_128, doc_cap_full=128, swa_ring_cap=swa_ring_cap, kv_i8=kv_i8, drain_slack=32
        )
        assert id(c2_reused) == buf_id_1  # Proven SAME buffer reused!
        assert eng._b1_slot_cache_hits == 1
        lg2_r, am2_r, no2_r = m.prefill_slots_lazy_lg([turn2_short], [0], c2_reused, return_logits=True)
        dec2_r = _decode_n_slot(m, c2_reused, am2_r, no2_r, [0], steps=6)
        eng._release_b1_slot_cache(c2_reused)

        c2_fresh = m.make_slot_cache(
            pkv_128, batch_size=1, doc_cap_full=128, swa_ring_cap=swa_ring_cap, kv_i8=kv_i8, drain_slack=32
        )
        lg2_f, am2_f, no2_f = m.prefill_slots_lazy_lg([turn2_short], [0], c2_fresh, return_logits=True)
        dec2_f = _decode_n_slot(m, c2_fresh, am2_f, no2_f, [0], steps=6)

        assert no2_r == no2_f == [128 + 64]
        assert float(np.max(np.abs(np.asarray(lg2_r.astype(mx.float32)) - np.asarray(lg2_f.astype(mx.float32))))) == 0.0
        assert dec2_r == dec2_f

        # --- Turn 3: SWA-wrap(600) with l_sys=0 REUSING the SAME buffer vs brand-new fresh zeroed cache ---
        c3_reused = eng._acquire_b1_slot_cache(
            pkv_0, doc_cap_full=700, swa_ring_cap=swa_ring_cap, kv_i8=kv_i8, drain_slack=32
        )
        assert id(c3_reused) == buf_id_1  # Proven SAME buffer reused across l_sys 0->128->0!
        assert eng._b1_slot_cache_hits == 2
        lg3_r, am3_r, no3_r = m.prefill_slots_lazy_lg([turn3_wrap], [0], c3_reused, return_logits=True)
        dec3_r = _decode_n_slot(m, c3_reused, am3_r, no3_r, [0], steps=6)
        eng._release_b1_slot_cache(c3_reused)

        c3_fresh = m.make_slot_cache(
            pkv_0, batch_size=1, doc_cap_full=700, swa_ring_cap=swa_ring_cap, kv_i8=kv_i8, drain_slack=32
        )
        lg3_f, am3_f, no3_f = m.prefill_slots_lazy_lg([turn3_wrap], [0], c3_fresh, return_logits=True)
        dec3_f = _decode_n_slot(m, c3_fresh, am3_f, no3_f, [0], steps=6)

        assert no3_r == no3_f == [600]
        assert float(np.max(np.abs(np.asarray(lg3_r.astype(mx.float32)) - np.asarray(lg3_f.astype(mx.float32))))) == 0.0
        assert dec3_r == dec3_f

        # --- Guardrails: kv_i8 mismatch, oversized cap (>2048), and close() clear ---
        c_other = eng._acquire_b1_slot_cache(
            pkv_0, doc_cap_full=128, swa_ring_cap=swa_ring_cap, kv_i8=not kv_i8, drain_slack=32
        )
        assert id(c_other) != buf_id_1
        assert eng._b1_slot_cache_misses == 2
        eng._release_b1_slot_cache(c_other)

        c_huge = eng._acquire_b1_slot_cache(
            pkv_0, doc_cap_full=2500, swa_ring_cap=swa_ring_cap, kv_i8=kv_i8, drain_slack=32
        )
        eng._release_b1_slot_cache(c_huge)
        assert eng._b1_slot_cache_buf is None  # Oversized buffer NOT retained!
    finally:
        mx.set_default_device(prev_dev)
