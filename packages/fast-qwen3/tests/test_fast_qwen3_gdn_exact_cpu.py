"""Unit and Metal parity tests for opt-in bit-exact multi-token GDN recurrence & rollback (`fast-qwen3`)."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_qwen3.model as q3_model
from fast_qwen3.gdn_kernels import gated_delta_update_fallback
from fast_qwen3.model import (
    DeltaSlotCache,
    FastQwen3Model,
    Qwen3Config,
    _run_gdn_recurrence,
    exact_gdn_order,
)


def _u16_diff_count(a: mx.array, b: mx.array) -> int:
    return int(np.sum(np.asarray(a.view(mx.uint16)) != np.asarray(b.view(mx.uint16))))


def _u32_diff_count(a: mx.array, b: mx.array) -> int:
    return int(np.sum(np.asarray(a.view(mx.uint32)) != np.asarray(b.view(mx.uint32))))


def _make_qwen35_gdn_inputs(
    *,
    b_sz: int = 1,
    t_len: int = 8,
    hk: int = 16,
    hv: int = 32,
    dk: int = 128,
    dv: int = 128,
    seed: int = 42,
    with_prev: bool = True,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array | None]:
    mx.random.seed(seed)
    q = mx.random.normal((b_sz, t_len, hk, dk)).astype(mx.bfloat16) * mx.array(dk**-0.5, dtype=mx.bfloat16)
    k = mx.random.normal((b_sz, t_len, hk, dk)).astype(mx.bfloat16) * mx.array(0.1, dtype=mx.bfloat16)
    v = mx.random.normal((b_sz, t_len, hv, dv)).astype(mx.bfloat16)
    g = mx.exp(-mx.abs(mx.random.normal((b_sz, t_len, hv)).astype(mx.float32)) * 0.2).astype(mx.float32)
    beta = mx.sigmoid(mx.random.normal((b_sz, t_len, hv)).astype(mx.bfloat16)).astype(mx.bfloat16)
    prev = (
        mx.random.normal((b_sz, hv, dv, dk)).astype(mx.float32) * 0.15
        if with_prev
        else None
    )
    mx.eval(q, k, v, g, beta)
    if prev is not None:
        mx.eval(prev)
    return q, k, v, g, beta, prev


def _seq_exact_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    prev: mx.array | None,
) -> tuple[mx.array, mx.array]:
    t_len = int(q.shape[1])
    rec: mx.array | tuple[mx.array, ...] | None = prev
    ys: list[mx.array] = []
    for j in range(t_len):
        yj, rec = _run_gdn_recurrence(
            q[:, j : j + 1],
            k[:, j : j + 1],
            v[:, j : j + 1],
            g[:, j : j + 1],
            beta[:, j : j + 1],
            rec,
            state_mode="fp32",
            exact_order=True,
        )
        ys.append(yj)
    assert isinstance(rec, mx.array)
    return mx.concatenate(ys, axis=1), rec


def _seq_mlx_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    prev: mx.array | None,
) -> tuple[mx.array, mx.array]:
    t_len = int(q.shape[1])
    rec = prev
    ys: list[mx.array] = []
    for j in range(t_len):
        yj, rec = mx.fast.gated_delta_update(
            q[:, j : j + 1],
            k[:, j : j + 1],
            v[:, j : j + 1],
            g[:, j : j + 1],
            beta[:, j : j + 1],
            rec,
        )
        ys.append(yj)
    assert rec is not None
    return mx.concatenate(ys, axis=1), rec


def test_run_gdn_recurrence_exact_order_t1_to_t16_bit_exact_and_fp32_g_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact-order `_run_gdn_recurrence` preserves FP32 `g` and is `0.0 ULP` invariant across `T=1..16`."""
    monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
    is_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu

    calls: list[tuple[int, bool, mx.Dtype]] = []
    seen_g: list[mx.array] = []
    orig_gdn_delta = q3_model.gdn_delta_update

    def _spy_gdn_delta(*args: Any, **kwargs: Any) -> Any:
        q_arg = args[0]
        g_arg = args[3]
        calls.append((int(q_arg.shape[1]), bool(kwargs.get("exact_order", False)), g_arg.dtype))
        seen_g.append(g_arg)
        return orig_gdn_delta(*args, **kwargs)

    monkeypatch.setattr(q3_model, "gdn_delta_update", _spy_gdn_delta)

    for with_prev in (False, True):
        for t_len in (1, 2, 3, 4, 5, 6, 7, 8, 9, 16):
            q, k, v, g, beta, prev = _make_qwen35_gdn_inputs(
                t_len=t_len,
                hk=16,
                hv=32,
                dk=128,
                dv=128,
                seed=100 + t_len + (50 if with_prev else 0),
                with_prev=with_prev,
            )
            y_ref, rec_ref = _seq_exact_ref(q, k, v, g, beta, prev)

            calls.clear()
            seen_g.clear()
            y_ex, rec_ex = _run_gdn_recurrence(
                q, k, v, g, beta, prev, state_mode="fp32", exact_order=True
            )
            assert isinstance(rec_ex, mx.array)
            mx.eval(y_ref, rec_ref, y_ex, rec_ex)

            assert _u16_diff_count(y_ex, y_ref) == 0, f"y mismatch at T={t_len}, with_prev={with_prev}"
            assert _u32_diff_count(rec_ex, rec_ref) == 0, f"rec mismatch at T={t_len}, with_prev={with_prev}"
            assert _u16_diff_count(rec_ex, rec_ref) == 0

            if is_gpu:
                assert calls == [(t_len, True, mx.float32)], (
                    f"Expected single FP32-g exact_order launch at T={t_len}, got {calls}"
                )
                assert _u32_diff_count(seen_g[0], g) == 0, "g must not be truncated to BF16"
            else:
                assert calls == []

    # Explicitly verify FP32 gate preservation (no destructive BF16 truncation on near-1.0 decays).
    if is_gpu:
        q4, k4, v4, _, beta4, prev4 = _make_qwen35_gdn_inputs(t_len=4, seed=404, with_prev=True)
        mx.random.seed(405)
        g_near1 = mx.clip(
            mx.array(0.996, dtype=mx.float32) + mx.random.normal((1, 4, 32)).astype(mx.float32) * 0.0015,
            0.90,
            0.9999,
        )
        g_bf16_rt = g_near1.astype(mx.bfloat16).astype(mx.float32)
        mx.eval(g_near1, g_bf16_rt)
        assert _u32_diff_count(g_near1, g_bf16_rt) > 0

        y_fp32, rec_fp32 = _run_gdn_recurrence(
            q4, k4, v4, g_near1, beta4, prev4, state_mode="fp32", exact_order=True
        )
        y_trunc, rec_trunc = _run_gdn_recurrence(
            q4, k4, v4, g_bf16_rt, beta4, prev4, state_mode="fp32", exact_order=True
        )
        _, rec_fb = gated_delta_update_fallback(
            q4, k4, v4, g_near1, beta4, prev4, state_mode="fp32"
        )
        assert isinstance(rec_fp32, mx.array) and isinstance(rec_trunc, mx.array) and isinstance(rec_fb, mx.array)
        mx.eval(y_fp32, rec_fp32, y_trunc, rec_trunc, rec_fb)
        err_fp32 = float(np.max(np.abs(np.asarray(rec_fp32) - np.asarray(rec_fb))))
        err_trunc = float(np.max(np.abs(np.asarray(rec_trunc) - np.asarray(rec_fb))))
        assert err_fp32 < 1e-6, f"FP32-g exact kernel drifted from FP32 fallback: {err_fp32}"
        assert err_trunc > 1e-4, f"Expected BF16-truncated g to diverge noticeably, got {err_trunc}"
        assert _u32_diff_count(rec_fp32, rec_trunc) > 0

    # Verify context manager routes both T=1 and T=4 through exact_order and explicit False overrides it.
    q4, k4, v4, g4, beta4, prev4 = _make_qwen35_gdn_inputs(t_len=4, seed=777, with_prev=True)
    y_ref4, rec_ref4 = _seq_exact_ref(q4, k4, v4, g4, beta4, prev4)
    calls.clear()
    with exact_gdn_order(True):
        y_ctx1, rec_ctx1 = _run_gdn_recurrence(
            q4[:, :1], k4[:, :1], v4[:, :1], g4[:, :1], beta4[:, :1], prev4, state_mode="fp32"
        )
        y_ctx4, rec_ctx4 = _run_gdn_recurrence(q4, k4, v4, g4, beta4, prev4, state_mode="fp32")
        assert isinstance(rec_ctx1, mx.array) and isinstance(rec_ctx4, mx.array)
        mx.eval(y_ref4, rec_ref4, y_ctx1, rec_ctx1, y_ctx4, rec_ctx4)
        assert _u16_diff_count(y_ctx1, y_ref4[:, :1]) == 0
        assert _u16_diff_count(y_ctx4, y_ref4) == 0
        assert _u32_diff_count(rec_ctx4, rec_ref4) == 0
        if is_gpu:
            assert calls == [(1, True, mx.float32), (4, True, mx.float32)]

        calls.clear()
        _, _ = _run_gdn_recurrence(
            q4, k4, v4, g4, beta4, prev4, state_mode="fp32", exact_order=False
        )
        assert calls == []

    # After context exits (fs-viwu), default auto-routes T<=16 FP32 dk==128 on Metal GPU to exact_order=True
    # (T>=1 on Apple10/MLX>=0.32.5; T>=2 on earlier Apple9/MLX<0.32.5 to keep 1.00x T=1 native decode),
    # while explicit exact_gdn_order(False) and T>16 prefill fall back to native mx.fast.gated_delta_update.
    calls.clear()
    y_def4, rec_def4 = _run_gdn_recurrence(q4, k4, v4, g4, beta4, prev4, state_mode="fp32")
    assert isinstance(rec_def4, mx.array)
    mx.eval(y_def4, rec_def4)
    if is_gpu:
        assert calls == [(4, True, mx.float32)]
        assert _u16_diff_count(y_def4, y_ref4) == 0
        assert _u32_diff_count(rec_def4, rec_ref4) == 0
    else:
        assert calls == []

    # Verify both Silicon/MLX policy gates explicitly (min_t=1 for M5/MLX>=0.32.5, min_t=2 for Apple9/MLX<0.32.5).
    monkeypatch.setattr(q3_model, "_auto_exact_gdn_min_t", lambda: 1)
    calls.clear()
    y_m5_t1, _ = _run_gdn_recurrence(
        q4[:, :1], k4[:, :1], v4[:, :1], g4[:, :1], beta4[:, :1], prev4, state_mode="fp32"
    )
    mx.eval(y_m5_t1)
    if is_gpu:
        assert calls == [(1, True, mx.float32)]
        assert _u16_diff_count(y_m5_t1, y_ref4[:, :1]) == 0
    else:
        assert calls == []

    monkeypatch.setattr(q3_model, "_auto_exact_gdn_min_t", lambda: 2)
    calls.clear()
    _, _ = _run_gdn_recurrence(
        q4[:, :1], k4[:, :1], v4[:, :1], g4[:, :1], beta4[:, :1], prev4, state_mode="fp32"
    )
    assert calls == []
    _, _ = _run_gdn_recurrence(q4, k4, v4, g4, beta4, prev4, state_mode="fp32")
    if is_gpu:
        assert calls == [(4, True, mx.float32)]
    else:
        assert calls == []

    # Explicit exact_gdn_order(False) opts out of auto exact_order=True.
    calls.clear()
    with exact_gdn_order(False):
        _, _ = _run_gdn_recurrence(q4, k4, v4, g4, beta4, prev4, state_mode="fp32")
    assert calls == []

    # Prefill (s_len > 16) falls back to native mx.fast.gated_delta_update under default auto mode.
    q17, k17, v17, g17, beta17, prev17 = _make_qwen35_gdn_inputs(t_len=17, seed=888, with_prev=True)
    calls.clear()
    _, _ = _run_gdn_recurrence(q17, k17, v17, g17, beta17, prev17, state_mode="fp32")
    assert calls == []


def test_delta_slot_cache_rollback_to_accepted_exact_order_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`DeltaSlotCache.rollback_to_accepted` matches fresh `T=1` exact replay (`0` diffs) for `keep_c=0..7`."""
    monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
    is_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu

    calls: list[tuple[int, bool, mx.Dtype]] = []
    orig_gdn_delta = q3_model.gdn_delta_update

    def _spy_gdn_delta(*args: Any, **kwargs: Any) -> Any:
        calls.append((int(args[0].shape[1]), bool(kwargs.get("exact_order", False)), args[3].dtype))
        return orig_gdn_delta(*args, **kwargs)

    monkeypatch.setattr(q3_model, "gdn_delta_update", _spy_gdn_delta)

    b_sz, t_total, hk, hv, dk, dv, conv_k = 1, 8, 16, 32, 128, 128, 4
    conv_dim = 2 * hk * dk + hv * dv
    q, k, v, g, beta, prev_rec = _make_qwen35_gdn_inputs(
        b_sz=b_sz, t_len=t_total, hk=hk, hv=hv, dk=dk, dv=dv, seed=314, with_prev=True
    )
    assert prev_rec is not None
    mx.random.seed(315)
    init_conv = mx.random.normal((b_sz, conv_k - 1, conv_dim)).astype(mx.bfloat16)
    qkv_steps = mx.random.normal((b_sz, t_total, conv_dim)).astype(mx.bfloat16)
    conv_in = mx.concatenate([init_conv, qkv_steps], axis=1)
    mx.eval(init_conv, qkv_steps, conv_in)

    # Precompute fresh T=1 sequential exact reference states for every prefix length keep_c in 0..7.
    ref_states: dict[int, tuple[mx.array, mx.array]] = {0: (init_conv, prev_rec)}
    cur_conv = init_conv
    cur_rec: mx.array | tuple[mx.array, ...] | None = prev_rec
    for step_idx in range(t_total):
        step_conv_in = mx.concatenate([cur_conv, qkv_steps[:, step_idx : step_idx + 1, :]], axis=1)
        cur_conv = mx.contiguous(step_conv_in[:, -(conv_k - 1) :, :])
        _, cur_rec = _run_gdn_recurrence(
            q[:, step_idx : step_idx + 1],
            k[:, step_idx : step_idx + 1],
            v[:, step_idx : step_idx + 1],
            g[:, step_idx : step_idx + 1],
            beta[:, step_idx : step_idx + 1],
            cur_rec,
            state_mode="fp32",
            exact_order=True,
        )
        assert isinstance(cur_rec, mx.array)
        mx.eval(cur_conv, cur_rec)
        ref_states[step_idx + 1] = (cur_conv, cur_rec)

    for keep_c in (0, 1, 2, 3, 5, 7):
        cache = DeltaSlotCache(conv_state=init_conv, rec_state=prev_rec, state_mode="fp32")
        cache.record_verify_trace = True
        cache._verify_trace = (conv_in, q, k, v, g, beta, prev_rec)
        cache._verify_trace_exact_order = True
        # Simulate full T=8 verify having advanced cache before rollback
        _, full_rec = _run_gdn_recurrence(
            q, k, v, g, beta, prev_rec, state_mode="fp32", exact_order=True
        )
        cache.conv_state = mx.contiguous(conv_in[:, -(conv_k - 1) :, :])
        cache._store_rec_output(full_rec)

        calls.clear()
        # Roll back OUTSIDE any context manager: cache must honor recorded `_verify_trace_exact_order`.
        cache.rollback_to_accepted(keep_c, conv_k)
        assert cache._verify_trace is None
        assert cache.record_verify_trace is False
        assert cache._verify_trace_exact_order is False
        assert cache.conv_state is not None
        assert cache._rec_state is not None

        exp_conv, exp_rec = ref_states[keep_c]
        mx.eval(cache.conv_state, cache._rec_state, exp_conv, exp_rec)
        assert _u16_diff_count(cache.conv_state, exp_conv) == 0, f"conv_state mismatch for keep_c={keep_c}"
        assert _u32_diff_count(cache._rec_state, exp_rec) == 0, f"_rec_state u32 mismatch for keep_c={keep_c}"
        assert _u16_diff_count(cache._rec_state, exp_rec) == 0, f"_rec_state u16 mismatch for keep_c={keep_c}"

        if is_gpu and keep_c >= 1:
            assert calls == [(keep_c, True, mx.float32)], (
                f"Expected single FP32-g exact_order rollback launch at keep_c={keep_c}, got {calls}"
            )
        else:
            assert calls == []


def test_run_gdn_recurrence_exact_order_fallback_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-`dk=128`, non-`fp32` states, and CPU fall back cleanly to bit-exact `T=1` replay without crash."""
    monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)

    # 1. Non-128 dk (dk=64) falls back cleanly and matches sequential T=1 to 0.0 ULP.
    q64, k64, v64, g64, b64, prev64 = _make_qwen35_gdn_inputs(
        t_len=4, hk=4, hv=8, dk=64, dv=64, seed=55, with_prev=True
    )
    y_ref64, rec_ref64 = _seq_mlx_ref(q64, k64, v64, g64, b64, prev64)
    y_ex64, rec_ex64 = _run_gdn_recurrence(
        q64, k64, v64, g64, b64, prev64, state_mode="fp32", exact_order=True
    )
    assert isinstance(rec_ex64, mx.array)
    mx.eval(y_ref64, rec_ref64, y_ex64, rec_ex64)
    assert _u16_diff_count(y_ex64, y_ref64) == 0
    assert _u32_diff_count(rec_ex64, rec_ref64) == 0

    # 2. BF16 and INT8 block-32 state modes fall back to per-step T=1 replay (0 diffs vs T=1 x T).
    q128, k128, v128, g128, b128, prev128 = _make_qwen35_gdn_inputs(
        t_len=4, hk=4, hv=8, dk=128, dv=128, seed=66, with_prev=True
    )
    assert prev128 is not None
    for mode in ("bf16", "int8_blk32"):
        c_init = DeltaSlotCache(rec_state=prev128, state_mode=mode)
        init_raw = c_init._raw_rec_snapshot()

        rec_seq = init_raw
        ys_seq: list[mx.array] = []
        for j in range(4):
            yj, rec_seq = _run_gdn_recurrence(
                q128[:, j : j + 1],
                k128[:, j : j + 1],
                v128[:, j : j + 1],
                g128[:, j : j + 1],
                b128[:, j : j + 1],
                rec_seq,
                state_mode=mode,
                exact_order=False,
            )
            ys_seq.append(yj)
        y_seq = mx.concatenate(ys_seq, axis=1)

        y_ex, rec_ex = _run_gdn_recurrence(
            q128, k128, v128, g128, b128, init_raw, state_mode=mode, exact_order=True
        )
        mx.eval(y_seq, y_ex)
        assert _u16_diff_count(y_ex, y_seq) == 0, f"y mismatch for state_mode={mode}"
        if isinstance(rec_ex, tuple):
            assert isinstance(rec_seq, tuple) and len(rec_ex) == len(rec_seq)
            for a_i, b_i in zip(rec_ex, rec_seq):
                mx.eval(a_i, b_i)
                if a_i.dtype == mx.bfloat16:
                    assert _u16_diff_count(a_i, b_i) == 0
                else:
                    assert np.array_equal(np.asarray(a_i), np.asarray(b_i))
        else:
            assert isinstance(rec_seq, mx.array)
            mx.eval(rec_ex, rec_seq)
            assert _u16_diff_count(rec_ex, rec_seq) == 0

    # 3. CPU device fallback executes cleanly without crash and matches T=1 CPU replay.
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        qc, kc, vc, gc_arr, bc, prevc = _make_qwen35_gdn_inputs(
            t_len=4, hk=2, hv=4, dk=128, dv=128, seed=77, with_prev=True
        )
        y_ref_c, rec_ref_c = _seq_mlx_ref(qc, kc, vc, gc_arr, bc, prevc)
        y_ex_c, rec_ex_c = _run_gdn_recurrence(
            qc, kc, vc, gc_arr, bc, prevc, state_mode="fp32", exact_order=True
        )
        assert isinstance(rec_ex_c, mx.array)
        mx.eval(y_ref_c, rec_ref_c, y_ex_c, rec_ex_c)
        assert _u16_diff_count(y_ex_c, y_ref_c) == 0
        assert _u32_diff_count(rec_ex_c, rec_ref_c) == 0
    finally:
        mx.set_default_device(prev_dev)


def test_fast_qwen3_model_forward_hidden_exact_order_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`FastQwen3Model.forward_hidden(..., exact_order=True)` routes both `T=1` & `T>1` + rollback cleanly."""
    monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
    is_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu

    cfg = Qwen3Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=256,
        tie_word_embeddings=True,
        full_attention_interval=2,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    mx.random.seed(909)
    h, v_sz, inter = cfg.hidden_size, cfg.vocab_size, cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim

    def rw(o: int, i: int) -> mx.array:
        return (mx.random.normal((o, i)) * 0.03).astype(mx.bfloat16)

    def rn(d: int) -> mx.array:
        return (mx.ones((d,), dtype=mx.float32) + mx.random.normal((d,)) * 0.01).astype(mx.bfloat16)

    weights: dict[str, mx.array] = {
        "model.embed_tokens.weight": rw(v_sz, h),
        "model.norm.weight": rn(h),
    }
    for idx in range(cfg.num_hidden_layers):
        px = f"model.layers.{idx}"
        weights[f"{px}.input_layernorm.weight"] = rn(h)
        weights[f"{px}.post_attention_layernorm.weight"] = rn(h)
        if cfg.layer_types[idx] == "linear_attention":
            gpx = f"{px}.linear_attn"
            weights[f"{gpx}.in_proj_qkv.weight"] = rw(conv_dim, h)
            weights[f"{gpx}.in_proj_z.weight"] = rw(v_dim, h)
            weights[f"{gpx}.in_proj_b.weight"] = rw(cfg.linear_num_value_heads, h)
            weights[f"{gpx}.in_proj_a.weight"] = rw(cfg.linear_num_value_heads, h)
            weights[f"{gpx}.out_proj.weight"] = rw(h, v_dim)
            weights[f"{gpx}.conv1d.weight"] = (
                mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05
            ).astype(mx.bfloat16)
            weights[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            weights[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            weights[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            weights[f"{apx}.q_proj.weight"] = rw(2 * q_dim, h)
            weights[f"{apx}.k_proj.weight"] = rw(kv_dim, h)
            weights[f"{apx}.v_proj.weight"] = rw(kv_dim, h)
            weights[f"{apx}.o_proj.weight"] = rw(h, q_dim)
            weights[f"{apx}.q_norm.weight"] = rn(cfg.head_dim)
            weights[f"{apx}.k_norm.weight"] = rn(cfg.head_dim)
        mpx = f"{px}.mlp"
        weights[f"{mpx}.gate_proj.weight"] = rw(inter, h)
        weights[f"{mpx}.up_proj.weight"] = rw(inter, h)
        weights[f"{mpx}.down_proj.weight"] = rw(h, inter)
    mx.eval(*weights.values())

    model = FastQwen3Model(cfg, weights, norm_add_one=False, enable_fusion=True)
    cache = model.make_cache(gdn_state_mode="fp32")
    prefill = mx.array([[1, 5, 9, 13]], dtype=mx.int32)
    _ = model.forward_hidden(prefill, cache)
    mx.eval(*(c._rec_state for c in cache if isinstance(c, DeltaSlotCache) and c._rec_state is not None))

    calls: list[tuple[int, bool, mx.Dtype]] = []
    orig_gdn_delta = q3_model.gdn_delta_update

    def _spy_gdn_delta(*args: Any, **kwargs: Any) -> Any:
        calls.append((int(args[0].shape[1]), bool(kwargs.get("exact_order", False)), args[3].dtype))
        return orig_gdn_delta(*args, **kwargs)

    monkeypatch.setattr(q3_model, "gdn_delta_update", _spy_gdn_delta)

    # T=1 exact_order also routes through FP32-g exact_order kernel on Metal GPU.
    h_t1 = model.forward_hidden(mx.array([[17]], dtype=mx.int32), cache, exact_order=True)
    mx.eval(h_t1)
    if is_gpu:
        assert calls == [(1, True, mx.float32)]

    calls.clear()
    gdn_cache = cache[0]
    assert isinstance(gdn_cache, DeltaSlotCache)
    gdn_cache.record_verify_trace = True
    verify_ids = mx.array([[21, 22, 23, 24]], dtype=mx.int32)
    h_ver = model.forward_hidden(verify_ids, cache, exact_order=True)
    mx.eval(h_ver)
    assert gdn_cache._verify_trace_exact_order is True
    if is_gpu:
        assert calls == [(4, True, mx.float32)]

    calls.clear()
    gdn_cache.rollback_to_accepted(3, cfg.linear_conv_kernel_dim)
    assert gdn_cache._rec_state is not None
    mx.eval(gdn_cache._rec_state)
    assert gdn_cache._verify_trace is None
    assert gdn_cache._verify_trace_exact_order is False
    if is_gpu:
        assert calls == [(3, True, mx.float32)]
