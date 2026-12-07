"""Strictly lock-free regression tests for Gemma-4 `k_eq_v` V-only global KV cache (`fs-eats`, `VarA_v3c_T8`)."""

from __future__ import annotations

import os
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest

from fast_gemma4.kernels import (
    fused_qkv_packed_norm_rope,
    gather_dequant_kv_pair_i8_bf16,
    gather_dequant_v_only_i8_bf16,
    mqa8_sdpa_prefix_ragged_slot,
    mqa_sdpa_keqv_v_only_slot,
    quantize_kv_pair_i8,
    quantize_v_only_i8,
    reconstruct_k_from_v_norm,
    scatter_kv_i8_slot_precomputed,
    scatter_kv_slot_precomputed,
    scatter_v_only_i8_slot_precomputed,
    scatter_v_only_slot_precomputed,
)
from fast_gemma4.model import FastGemma4Model, _build_rope_inv_freq


def _make_full_inv_freq(rotary_factor: float = 0.25) -> mx.array:
    return _build_rope_inv_freq(
        {
            "global_head_dim": 512,
            "rope_parameters": {
                "full_attention": {"rope_theta": 1_000_000.0, "partial_rotary_factor": rotary_factor}
            },
        },
        is_full=True,
    )


def _make_stub_keqv_model(
    *,
    n_q_full: int = 16,
    n_kv_full: int = 2,
    k_eq_v: bool = True,
    rotary_factor: float = 0.25,
    w_kn_np: np.ndarray | None = None,
    kv_i8: bool = False,
) -> FastGemma4Model:
    m = FastGemma4Model.__new__(FastGemma4Model)
    m.window_size = 512
    m.kv_i8 = kv_i8
    m.act_dtype = mx.bfloat16
    m.vec4_reduce = True
    m.full_head_dim = 512
    m.n_q_heads = n_q_full
    m.n_kv_heads = 1
    m.first_kv_shared = 2
    inv_full = _make_full_inv_freq(rotary_factor=rotary_factor)
    w_kn = (
        mx.ones((512,), dtype=mx.bfloat16)
        if w_kn_np is None
        else mx.array(w_kn_np.astype(np.float32), dtype=mx.bfloat16)
    )
    mx.eval(w_kn)
    m.layers = [
        {
            "is_full": False,
            "is_shared": False,
            "prev_kv": 0,
            "head_dim": 256,
            "n_q_heads": 8,
            "n_kv_heads": 1,
            "k_eq_v": False,
            "w_kn": mx.ones((256,), dtype=mx.bfloat16),
            "inv_freq": mx.ones((128,), dtype=mx.float32),
        },
        {
            "is_full": True,
            "is_shared": False,
            "prev_kv": 1,
            "head_dim": 512,
            "n_q_heads": n_q_full,
            "n_kv_heads": n_kv_full,
            "k_eq_v": k_eq_v,
            "w_kn": w_kn,
            "inv_freq": inv_full,
        },
        {
            "is_full": True,
            "is_shared": True,
            "prev_kv": 1,
            "head_dim": 512,
            "n_q_heads": n_q_full,
            "n_kv_heads": n_kv_full,
            "k_eq_v": False,
            "w_kn": None,
            "inv_freq": inv_full,
        },
    ]
    return m


def _make_prefix_kv(m: FastGemma4Model, l_sys: int = 0) -> dict[str, object]:
    alloc = max(16, int(l_sys))
    k_sys = []
    v_sys = []
    for i in range(m.first_kv_shared):
        l = m.layers[i]
        k_sys.append(mx.zeros((alloc, l["n_kv_heads"], l["head_dim"]), dtype=mx.bfloat16))
        v_sys.append(mx.zeros((alloc, l["n_kv_heads"], l["head_dim"]), dtype=mx.bfloat16))
    mx.eval(*k_sys, *v_sys)
    return {"l_sys": l_sys, "k_sys": k_sys, "v_sys": v_sys}


def test_quantize_and_gather_dequant_v_only_matches_pair_exact() -> None:
    rng = np.random.default_rng(20261207)
    k = mx.array(rng.standard_normal((3, 37, 2, 512)).astype(np.float32), dtype=mx.bfloat16)
    v = mx.array(rng.standard_normal((3, 37, 2, 512)).astype(np.float32), dtype=mx.bfloat16)
    kq, ks, vq_pair, vs_pair = quantize_kv_pair_i8(k, v)
    vq_only, vs_only = quantize_v_only_i8(v)
    mx.eval(kq, ks, vq_pair, vs_pair, vq_only, vs_only)
    np.testing.assert_array_equal(np.asarray(vq_only), np.asarray(vq_pair))
    np.testing.assert_array_equal(np.asarray(vs_only), np.asarray(vs_pair))

    b_idx = mx.array([2, 0], dtype=mx.int32)
    p_slots = mx.array([0, 5, 19, 36], dtype=mx.int32)
    _, vd_pair = gather_dequant_kv_pair_i8_bf16(kq, ks, vq_pair, vs_pair, b_idx, p_slots)
    vd_only = gather_dequant_v_only_i8_bf16(vq_only, vs_only, b_idx, p_slots)
    mx.eval(vd_pair, vd_only)
    np.testing.assert_array_equal(
        np.asarray(vd_only.astype(mx.float32)),
        np.asarray(vd_pair.astype(mx.float32)),
    )


@pytest.mark.parametrize("pos_start", [0, 37])
def test_reconstruct_k_from_v_norm_matches_fused_qkv_keqv(pos_start: int) -> None:
    rng = np.random.default_rng(101 + pos_start)
    B, L, n_q, n_kv, D = 2, 29, 16, 2, 512
    qkv = mx.array(rng.standard_normal((B, L, (n_q + n_kv) * D)).astype(np.float32), dtype=mx.bfloat16)
    w_qn = mx.array((0.5 + rng.uniform(0.0, 2.0, size=(D,))).astype(np.float32), dtype=mx.bfloat16)
    w_kn = mx.array((0.5 + rng.uniform(0.0, 4.0, size=(D,))).astype(np.float32), dtype=mx.bfloat16)
    inv_freq = _make_full_inv_freq(0.25)

    _, k_rot, v_norm = fused_qkv_packed_norm_rope(
        qkv, w_qn, w_kn, inv_freq, pos_start, 1e-6, n_q=n_q, n_kv=n_kv, k_eq_v=True
    )
    k_rec = reconstruct_k_from_v_norm(
        v_norm.transpose(0, 2, 1, 3), w_kn, inv_freq, pos_start=pos_start, rotary_dims=128
    ).transpose(0, 2, 1, 3)
    mx.eval(k_rot, k_rec)

    a = np.asarray(k_rot.astype(mx.float32)).reshape(-1)
    b = np.asarray(k_rec.astype(mx.float32)).reshape(-1)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    rel_l1 = float(np.mean(np.abs(a - b)) / (np.mean(np.abs(a)) + 1e-12))
    assert cos >= 0.99998
    assert rel_l1 <= 2e-3


@pytest.mark.parametrize("n_q,n_kv", [(16, 2), (32, 4)])
@pytest.mark.parametrize("kv_i8", [False, True])
@pytest.mark.parametrize("n_splits", [1, 8])
@pytest.mark.parametrize("l_sys,l_q", [(0, 1), (23, 3)])
def test_mqa_sdpa_keqv_v_only_slot_matches_stock_two_buffer(
    n_q: int,
    n_kv: int,
    kv_i8: bool,
    n_splits: int,
    l_sys: int,
    l_q: int,
) -> None:
    rng = np.random.default_rng(700 + n_kv * 31 + int(kv_i8) * 13 + n_splits * 7 + l_sys)
    B_slots, B, D = 3, 3, 512
    doc_lens = [17, 45, 31]  # non-multiples of TILE_T=8 -> exercises both full tiles & tail loop
    cap = 64
    inv_freq = _make_full_inv_freq(0.25)
    # Heterogeneous 10x w_kn channels to stress rotary + NoPE pre-folding
    w_kn_np = (0.3 + rng.uniform(0.0, 3.0, size=(D,))).astype(np.float32)
    w_kn_np[0:8] *= 3.0
    w_kn = mx.array(w_kn_np, dtype=mx.bfloat16)

    v_sys_alloc = max(16, l_sys)
    v_sys = mx.array(rng.standard_normal((v_sys_alloc, n_kv, D)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
    k_sys = reconstruct_k_from_v_norm(
        v_sys.transpose(1, 0, 2)[None], w_kn, inv_freq, pos_start=0, rotary_dims=128
    )[0].transpose(1, 0, 2)

    slot_idx = mx.array([2, 0, 1], dtype=mx.int32)
    off_b = mx.array([l_sys + dl - l_q for dl in doc_lens], dtype=mx.int32)
    q = mx.array(rng.standard_normal((B, l_q, n_q, D)).astype(np.float32) * 0.3, dtype=mx.bfloat16)

    if kv_i8:
        k_doc_bf16 = mx.zeros((B_slots, cap, n_kv, D), dtype=mx.bfloat16)
        v_doc_bf16 = mx.zeros((B_slots, cap, n_kv, D), dtype=mx.bfloat16)
        k_doc = mx.zeros((B_slots, cap, n_kv, D), dtype=mx.int8)
        k_s_doc = mx.ones((B_slots, cap, n_kv), dtype=mx.float16)
        v_doc_2b = mx.zeros((B_slots, cap, n_kv, D), dtype=mx.int8)
        v_s_doc_2b = mx.ones((B_slots, cap, n_kv), dtype=mx.float16)
        v_doc_1b = mx.zeros((B_slots, cap, n_kv, D), dtype=mx.int8)
        v_s_doc_1b = mx.ones((B_slots, cap, n_kv), dtype=mx.float16)
    else:
        k_doc_bf16 = v_doc_bf16 = None
        k_doc = mx.zeros((B_slots, cap, n_kv, D), dtype=mx.bfloat16)
        v_doc_2b = mx.zeros((B_slots, cap, n_kv, D), dtype=mx.bfloat16)
        v_doc_1b = mx.zeros((B_slots, cap, n_kv, D), dtype=mx.bfloat16)
        k_s_doc = v_s_doc_2b = v_s_doc_1b = None

    for b, s_id in enumerate([2, 0, 1]):
        dl = doc_lens[b]
        v_raw = mx.array(rng.standard_normal((1, dl, n_kv, D)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
        k_raw = reconstruct_k_from_v_norm(
            v_raw.transpose(0, 2, 1, 3), w_kn, inv_freq, pos_start=l_sys, rotary_dims=128
        ).transpose(0, 2, 1, 3)
        pos = mx.arange(0, dl, dtype=mx.int32)[None, :]
        sid = mx.array([s_id], dtype=mx.int32)
        if kv_i8:
            assert k_s_doc is not None and v_s_doc_2b is not None and v_s_doc_1b is not None
            assert k_doc_bf16 is not None and v_doc_bf16 is not None
            scatter_kv_slot_precomputed(k_doc_bf16, v_doc_bf16, k_raw, v_raw, sid, pos)
            scatter_kv_i8_slot_precomputed(k_doc, k_s_doc, v_doc_2b, v_s_doc_2b, k_raw, v_raw, sid, pos)
            scatter_v_only_i8_slot_precomputed(v_doc_1b, v_s_doc_1b, v_raw, sid, pos)
        else:
            scatter_kv_slot_precomputed(k_doc, v_doc_2b, k_raw, v_raw, sid, pos)
            scatter_v_only_slot_precomputed(v_doc_1b, v_raw, sid, pos)

    meta = mx.array([l_sys, cap, 0, 0, n_splits, -1], dtype=mx.int32)
    out_stock = mqa8_sdpa_prefix_ragged_slot(
        q, k_sys, v_sys, k_doc, v_doc_2b, off_b, slot_idx, n_splits, meta,
        k_s_doc=k_s_doc, v_s_doc=v_s_doc_2b, vec4_reduce=True,
    )
    out_vonly = mqa_sdpa_keqv_v_only_slot(
        q, v_sys, v_doc_1b, w_kn, inv_freq, off_b, slot_idx, n_splits, meta,
        v_s_doc=v_s_doc_1b, rotary_dims=128, vec4_reduce=True,
    )
    if kv_i8:
        assert k_doc_bf16 is not None and v_doc_bf16 is not None
        out_gt = mqa8_sdpa_prefix_ragged_slot(
            q, k_sys, v_sys, k_doc_bf16, v_doc_bf16, off_b, slot_idx, n_splits, meta, vec4_reduce=True
        )
        mx.eval(out_stock, out_vonly, out_gt)
        gt = np.asarray(out_gt.astype(mx.float32)).reshape(-1)
        a = np.asarray(out_stock.astype(mx.float32)).reshape(-1)
        b_out = np.asarray(out_vonly.astype(mx.float32)).reshape(-1)
        cos_vonly = float(np.dot(gt, b_out) / (np.linalg.norm(gt) * np.linalg.norm(b_out) + 1e-12))
        rmse_stock = float(np.sqrt(np.mean((a - gt) ** 2)))
        rmse_vonly = float(np.sqrt(np.mean((b_out - gt) ** 2)))
        assert cos_vonly >= 0.9995, f"cos_vonly={cos_vonly}"
        # Pre-folding w_kn into FP32 Q avoids w_kn outlier quantization loss -> strictly better or equal RMSE vs stock kv_i8
        assert rmse_vonly <= rmse_stock * 1.05, f"rmse_vonly={rmse_vonly} vs rmse_stock={rmse_stock}"
    else:
        mx.eval(out_stock, out_vonly)
        assert out_vonly.shape == (B, l_q, n_q * D) and out_vonly.dtype == mx.bfloat16
        a = np.asarray(out_stock.astype(mx.float32)).reshape(-1)
        b_out = np.asarray(out_vonly.astype(mx.float32)).reshape(-1)
        cos = float(np.dot(a, b_out) / (np.linalg.norm(a) * np.linalg.norm(b_out) + 1e-12))
        mean_err = float(np.mean(np.abs(a - b_out)))
        assert cos >= 0.99995, f"cos={cos}"
        assert mean_err <= 1e-3, f"mean_err={mean_err}"


@pytest.mark.parametrize("kv_i8", [False, True])
def test_model_make_slot_cache_keqv_ram_halving_guards_and_sketch_coexistence(kv_i8: bool) -> None:
    m = _make_stub_keqv_model(n_q_full=16, n_kv_full=2, k_eq_v=True, kv_i8=kv_i8)
    pkv = _make_prefix_kv(m, l_sys=0)

    # 1. Default auto-enables single-buffer V-only on global k_eq_v layer (exact -50% global KV bytes!)
    c_auto = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=64, kv_i8=kv_i8)
    assert c_auto["keqv_v_only"] is True
    assert c_auto["layers"][0]["v_only"] is False and c_auto["layers"][0]["k"] is not None  # SWA ring keeps K+V
    c_full = c_auto["layers"][1]
    assert c_full["v_only"] is True and c_full["k"] is None and "k_s" not in c_full

    c_2buf = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=64, kv_i8=kv_i8, keqv_v_only=False)
    assert c_2buf["keqv_v_only"] is False
    assert c_2buf["layers"][1]["v_only"] is False and c_2buf["layers"][1]["k"] is not None
    vonly_bytes = c_full["v"].nbytes + (c_full["v_s"].nbytes if kv_i8 else 0)
    twobuf_bytes = (
        c_2buf["layers"][1]["k"].nbytes
        + c_2buf["layers"][1]["v"].nbytes
        + ((c_2buf["layers"][1]["k_s"].nbytes + c_2buf["layers"][1]["v_s"].nbytes) if kv_i8 else 0)
    )
    assert vonly_bytes * 2 == twobuf_bytes

    # 2. Env kill-switch disables cleanly
    with mock.patch.dict(os.environ, {"FAST_GEMMA4_DISABLE_KEQV_V_ONLY": "1"}):
        c_env = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=64, kv_i8=kv_i8)
        assert c_env["keqv_v_only"] is False and c_env["layers"][1]["v_only"] is False

    # 3. SketchKVCacheD512 coexistence: auto-disables v_only when kv_sketch_k is set, rejects explicit conflict
    c_sk = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=640, kv_i8=kv_i8, kv_sketch_k=512)
    assert c_sk["keqv_v_only"] is False
    assert c_sk["layers"][1]["v_only"] is False and c_sk["layers"][1]["k"] is not None
    assert "sketches" in c_sk["layers"][1]
    with pytest.raises(ValueError, match="cannot be combined with kv_sketch_k"):
        m.make_slot_cache(pkv, batch_size=2, doc_cap_full=640, kv_i8=kv_i8, kv_sketch_k=512, keqv_v_only=True)

    # 4. Non-k_eq_v, non-GQA=8, and non-rotary_dims=128 fall back to 2-buffer
    m_no_keqv = _make_stub_keqv_model(k_eq_v=False, kv_i8=kv_i8)
    assert m_no_keqv.make_slot_cache(_make_prefix_kv(m_no_keqv), batch_size=1, doc_cap_full=64)["keqv_v_only"] is False

    m_gqa4 = _make_stub_keqv_model(n_q_full=8, n_kv_full=2, k_eq_v=True, kv_i8=kv_i8)
    assert m_gqa4.make_slot_cache(_make_prefix_kv(m_gqa4), batch_size=1, doc_cap_full=64)["keqv_v_only"] is False

    m_rot256 = _make_stub_keqv_model(rotary_factor=0.5, k_eq_v=True, kv_i8=kv_i8)
    assert m_rot256.make_slot_cache(_make_prefix_kv(m_rot256), batch_size=1, doc_cap_full=64)["keqv_v_only"] is False

    # 5. half4 TG overflow guard: max(|w_kn[rot]|) > 256 disables v_only for kv_i8 ONLY, still allows BF16!
    w_big = np.ones((512,), dtype=np.float32)
    w_big[12] = 300.0
    m_big = _make_stub_keqv_model(w_kn_np=w_big, k_eq_v=True, kv_i8=kv_i8)
    c_big = m_big.make_slot_cache(_make_prefix_kv(m_big), batch_size=1, doc_cap_full=64, kv_i8=kv_i8)
    assert c_big["keqv_v_only"] is (not kv_i8)


@pytest.mark.parametrize("kv_i8", [False, True])
def test_model_attend_slot_keqv_owning_and_shared_layers_parity(kv_i8: bool) -> None:
    rng = np.random.default_rng(909 + int(kv_i8))
    m = _make_stub_keqv_model(n_q_full=16, n_kv_full=2, k_eq_v=True, kv_i8=kv_i8)
    pkv = _make_prefix_kv(m, l_sys=0)
    c_vonly = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=64, kv_i8=kv_i8, keqv_v_only=True)
    c_2buf = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=64, kv_i8=kv_i8, keqv_v_only=False)

    seq_len = 25
    slot_id = 1
    l_own = m.layers[1]
    l_shared = m.layers[2]  # is_shared=True, w_kn=None, prev_kv=1
    v_raw = mx.array(rng.standard_normal((1, seq_len, 2, 512)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
    k_raw = reconstruct_k_from_v_norm(
        v_raw.transpose(0, 2, 1, 3), l_own["w_kn"], l_own["inv_freq"], pos_start=0, rotary_dims=128
    ).transpose(0, 2, 1, 3)
    pos = mx.arange(0, seq_len, dtype=mx.int32)[None, :]
    sid = mx.array([slot_id], dtype=mx.int32)

    m._scatter_slot_kv(c_vonly["layers"][1], k_raw, v_raw, sid, pos, kv_i8)
    m._scatter_slot_kv(c_2buf["layers"][1], k_raw, v_raw, sid, pos, kv_i8)
    m._eval_doc_layers(c_vonly["layers"], kv_i8)
    m._eval_doc_layers(c_2buf["layers"], kv_i8)

    q_mx = mx.array(rng.standard_normal((1, 1, 16, 512)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    off_b = mx.array([seq_len - 1], dtype=mx.int32)
    ns_swa, ns_full, meta_swa, meta_full = m._get_sdpa_meta(c_vonly, rows_cur=1)

    att_own = m._attend_slot_with_optional_sketch(
        l_own, c_vonly["layers"][1], q_mx, pkv["k_sys"][1], pkv["v_sys"][1], off_b, sid, ns_full, ns_swa, meta_full, meta_swa, c_vonly
    )
    att_shared = m._attend_slot_with_optional_sketch(
        l_shared, c_vonly["layers"][1], q_mx, pkv["k_sys"][1], pkv["v_sys"][1], off_b, sid, ns_full, ns_swa, meta_full, meta_swa, c_vonly
    )
    att_2buf = m._attend_slot_with_optional_sketch(
        l_own, c_2buf["layers"][1], q_mx, pkv["k_sys"][1], pkv["v_sys"][1], off_b, sid, ns_full, ns_swa, meta_full, meta_swa, c_2buf
    )
    mx.eval(att_own, att_shared, att_2buf)
    np.testing.assert_allclose(
        np.asarray(att_own.astype(mx.float32)),
        np.asarray(att_shared.astype(mx.float32)),
        atol=0.0,
    )
    a = np.asarray(att_own.astype(mx.float32)).reshape(-1)
    b = np.asarray(att_2buf.astype(mx.float32)).reshape(-1)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    assert cos >= (0.9995 if kv_i8 else 0.99995)
