"""Pure-CPU parity, algebraic seg_flags/mask reset, and dispatch tests for fast-pplx Chunkwise WY GDN."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import fast_pplx.gpu as pplx_gpu
import fast_shared.gdn_kernels as gk
from fast_pplx.config import PplxConfig
from fast_pplx.gpu import (
    PplxModel,
    _apply_wy_algebraic_flags,
    compute_g,
    dequantize_gdn_state_i8,
    gated_delta_ops,
    gated_delta_update,
    normalize_qk,
    quantize_gdn_state_i8,
)
from fast_shared.gdn_kernels import gdn_chunkwise_wy_prefill


def _make_pplx_inputs(
    b_sz: int,
    t_len: int,
    *,
    hk: int = 2,
    hv: int = 4,
    dk: int = 32,
    dv: int = 32,
    dtype: mx.Dtype = mx.float32,
    seed: int = 17,
    s0_scale: float = 0.2,
):
    rng = np.random.default_rng(seed)
    q = mx.array(rng.standard_normal((b_sz, t_len, hk, dk)).astype(np.float32)).astype(dtype)
    k = mx.array(rng.standard_normal((b_sz, t_len, hk, dk)).astype(np.float32)).astype(dtype)
    v = mx.array((rng.standard_normal((b_sz, t_len, hv, dv)) * 0.4).astype(np.float32)).astype(dtype)
    a = mx.array((rng.standard_normal((b_sz, t_len, hv)) * 0.2).astype(np.float32)).astype(dtype)
    b = mx.array((rng.standard_normal((b_sz, t_len, hv)) * 0.2).astype(np.float32)).astype(dtype)
    A_log = mx.full((hv,), -2.0, dtype=mx.float32)  # guard: allow-fp32
    dt_bias = mx.full((hv,), -1.0, dtype=mx.float32)  # guard: allow-fp32
    q, k = normalize_qk(q, k, inv_scale=dk**-0.5, eps=1e-6)
    s0 = (
        mx.array((rng.standard_normal((b_sz, hv, dv, dk)) * s0_scale).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        if s0_scale > 0.0
        else None
    )
    return q, k, v, a, b, A_log, dt_bias, s0


def _run_algebraic_wy_cpu(q, k, v, a, b, A_log, dt_bias, state, *, mask=None, seg_flags=None, state_dtype="float32"):
    beta = mx.sigmoid(b.astype(mx.float32)) if b.dtype == mx.float16 else mx.sigmoid(b)  # guard: allow-fp32
    g = compute_g(A_log, a, dt_bias)
    eff_flags = (
        seg_flags.astype(mx.uint8)
        if seg_flags is not None
        else ((mask != 0).astype(mx.uint8) if mask is not None else None)
    )
    if eff_flags is not None:
        k_wy, v_wy, g_wy, beta_wy, active_4d = _apply_wy_algebraic_flags(k, v, g, beta, eff_flags)
    else:
        k_wy, v_wy, g_wy, beta_wy, active_4d = k, v, g, beta, None
    wy_mode = "int8_blk32" if state_dtype == "int8" else ("bf16" if state_dtype == "bfloat16" else "fp32")
    out_y, out_st = gdn_chunkwise_wy_prefill(
        q, k_wy, v_wy, g_wy, beta_wy, state, state_mode=wy_mode, use_kernel=False
    )
    if active_4d is not None:
        out_y = mx.where(active_4d, out_y, mx.array(0.0, dtype=out_y.dtype))
    return out_y, out_st


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("t_len", [17, 35, 96])
def test_pplx_algebraic_seg_flags_zero_leak_and_pad_zero_cpu(dtype: mx.Dtype, t_len: int) -> None:
    """Algebraic seg_flags (0=pad, 1=valid, 2=reset) matches gated_delta_ops with exact 0.0 cross-doc leak."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        b_sz, hk, hv, dk, dv = 2, 2, 4, 32, 32
        q, k, v, a, b, A_log, dt_bias, s0 = _make_pplx_inputs(
            b_sz, t_len, hk=hk, hv=hv, dk=dk, dv=dv, dtype=dtype, seed=t_len * 13, s0_scale=50.0
        )
        seg_np = np.ones((b_sz, t_len), dtype=np.uint8)
        # Row 0: token-0 reset, mid-chunk reset, chunk-boundary resets, mid/trailing pads
        seg_np[0, 0] = 2
        for pos in (7, 31, 32, 63, 64):
            if pos < t_len:
                seg_np[0, pos] = 2
        for pad in (3, 15, 16, 48, t_len - 2, t_len - 1):
            if 0 <= pad < t_len and seg_np[0, pad] != 2:
                seg_np[0, pad] = 0
        # Row 1: leading pads, reset after pad, plus check all-pad row in separate test
        seg_np[1, :4] = 0
        if t_len > 4:
            seg_np[1, 4] = 2
        if t_len > 33:
            seg_np[1, 32] = 0
            seg_np[1, 33] = 2
        seg_mx = mx.array(seg_np, dtype=mx.uint8)

        beta = mx.sigmoid(b.astype(mx.float32)) if b.dtype == mx.float16 else mx.sigmoid(b)  # guard: allow-fp32
        g = compute_g(A_log, a, dt_bias)
        y_ref, s_ref = gated_delta_ops(q, k, v, g, beta, s0, seg_flags=seg_mx)
        y_wy, s_wy = _run_algebraic_wy_cpu(q, k, v, a, b, A_log, dt_bias, s0, seg_flags=seg_mx)
        mx.eval(y_ref, s_ref, y_wy, s_wy)

        y_wy_np = np.asarray(y_wy.astype(mx.float32))  # guard: allow-fp32
        y_ref_np = np.asarray(y_ref.astype(mx.float32))  # guard: allow-fp32
        s_wy_np = np.asarray(s_wy)
        s_ref_np = np.asarray(s_ref)

        assert np.isfinite(y_wy_np).all() and np.isfinite(s_wy_np).all()
        # Pad outputs must be exact 0.0 even though q[pad] is non-zero
        pad_mask = seg_np == 0
        if np.any(pad_mask):
            assert float(np.max(np.abs(y_wy_np[pad_mask]))) == 0.0

        tol_y = 2e-5 if dtype == mx.float32 else 5e-4
        tol_s = 2e-5 if dtype == mx.float32 else 2e-4
        assert float(np.max(np.abs(y_wy_np - y_ref_np))) <= tol_y
        assert float(np.max(np.abs(s_wy_np - s_ref_np))) <= tol_s

        # Perturb doc 0 (t < 7) by +100.0 -> exact 0.0 leakage into t >= 7 on row 0
        if t_len > 7:
            v_np = np.asarray(v.astype(mx.float32)).copy()  # guard: allow-fp32
            v_np[0, :7] += 100.0
            v_pert = mx.array(v_np, dtype=mx.float32).astype(dtype)  # guard: allow-fp32
            y_pert, s_pert = _run_algebraic_wy_cpu(q, k, v_pert, a, b, A_log, dt_bias, s0, seg_flags=seg_mx)
            mx.eval(y_pert, s_pert)
            y_p_np = np.asarray(y_pert.astype(mx.float32))  # guard: allow-fp32
            assert float(np.max(np.abs(y_p_np[0, 7:] - y_wy_np[0, 7:]))) == 0.0
            assert float(np.max(np.abs(np.asarray(s_pert)[0] - s_wy_np[0]))) == 0.0
    finally:
        mx.set_default_device(prev)


def test_pplx_algebraic_all_pad_nan_pad_and_int_mask_cpu() -> None:
    """Verify all-pad row keeps carried state, NaN/Inf in q/k/v/a/b on pads never leaks, and int/float masks act as 0/1."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        q, k, v, a, b, A_log, dt_bias, s0 = _make_pplx_inputs(
            2, 40, hk=2, hv=4, dk=32, dv=32, dtype=mx.float32, seed=404, s0_scale=5.0
        )
        # 1. All-pad row 1 + simultaneous NaN/Inf payload injected into q, k, v, a, b on pad positions
        seg_np = np.ones((2, 40), dtype=np.uint8)
        seg_np[0, 5] = 0
        seg_np[0, 32] = 0
        seg_np[1, :] = 0
        seg_mx = mx.array(seg_np, dtype=mx.uint8)

        q_np = np.asarray(q).copy()
        k_np = np.asarray(k).copy()
        v_np = np.asarray(v).copy()
        a_np = np.asarray(a).copy()
        b_np = np.asarray(b).copy()
        for bi, ti in ((0, 5), (0, 32), (1, 10), (1, 20)):
            q_np[bi, ti] = np.nan if ti % 2 else np.inf
            k_np[bi, ti] = np.nan if ti % 2 else -np.inf
            v_np[bi, ti] = np.inf if ti % 2 else np.nan
            a_np[bi, ti] = np.nan
            b_np[bi, ti] = -np.inf
        q_bad = mx.array(q_np, dtype=mx.float32)  # guard: allow-fp32
        k_bad = mx.array(k_np, dtype=mx.float32)  # guard: allow-fp32
        v_bad = mx.array(v_np, dtype=mx.float32)  # guard: allow-fp32
        a_bad = mx.array(a_np, dtype=mx.float32)  # guard: allow-fp32
        b_bad = mx.array(b_np, dtype=mx.float32)  # guard: allow-fp32

        y_wy, s_wy = _run_algebraic_wy_cpu(q_bad, k_bad, v_bad, a_bad, b_bad, A_log, dt_bias, s0, seg_flags=seg_mx)
        y_clean, s_clean = _run_algebraic_wy_cpu(q, k, v, a, b, A_log, dt_bias, s0, seg_flags=seg_mx)
        mx.eval(y_wy, s_wy, y_clean, s_clean)

        assert np.isfinite(np.asarray(y_wy)).all() and np.isfinite(np.asarray(s_wy)).all()
        assert float(np.max(np.abs(np.asarray(y_wy) - np.asarray(y_clean)))) == 0.0
        assert float(np.max(np.abs(np.asarray(s_wy) - np.asarray(s_clean)))) == 0.0
        # All-pad row 1 leaves carried s0 untouched and outputs exact 0.0
        assert float(np.max(np.abs(np.asarray(y_wy)[1]))) == 0.0
        assert float(np.max(np.abs(np.asarray(s_wy)[1] - np.asarray(s0)[1]))) == 0.0

        # 2. Integer mask containing truthy value 2 must NOT act as doc reset (seg == 2)
        mask_int = np.ones((2, 40), dtype=np.int32)
        mask_int[0, 12] = 2
        mask_int[0, 30:] = 0
        mask_bool = mask_int != 0
        beta = mx.sigmoid(b)
        g = compute_g(A_log, a, dt_bias)
        y_ref, s_ref = gated_delta_ops(q, k, v, g, beta, s0, mask=mx.array(mask_bool))
        y_m, s_m = _run_algebraic_wy_cpu(q, k, v, a, b, A_log, dt_bias, s0, mask=mx.array(mask_int))
        mx.eval(y_ref, s_ref, y_m, s_m)
        assert float(np.max(np.abs(np.asarray(y_m) - np.asarray(y_ref)))) < 2e-5
        assert float(np.max(np.abs(np.asarray(s_m) - np.asarray(s_ref)))) < 2e-5

        # 3. Float mask containing truthy 0.5 and falsy 0.0 maps cleanly to 1/0 (never truncated to 0)
        mask_flt = np.where(mask_bool, 0.5, 0.0).astype(np.float32)
        y_mf, s_mf = _run_algebraic_wy_cpu(q, k, v, a, b, A_log, dt_bias, s0, mask=mx.array(mask_flt))
        mx.eval(y_mf, s_mf)
        assert float(np.max(np.abs(np.asarray(y_mf) - np.asarray(y_ref)))) < 2e-5
        assert float(np.max(np.abs(np.asarray(s_mf) - np.asarray(s_ref)))) < 2e-5
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16", "int8"])
@pytest.mark.parametrize("with_state", [False, True])
def test_pplx_algebraic_wy_state_dtypes_parity_cpu(state_dtype: str, with_state: bool) -> None:
    """Verify numerical parity vs gated_delta_ops for float32, bfloat16, int8 states and state=None."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        q, k, v, a, b, A_log, dt_bias, s0 = _make_pplx_inputs(
            1, 64, hk=2, hv=4, dk=32, dv=32, dtype=mx.float16, seed=77 + int(with_state)
        )
        assert s0 is not None
        seg_np = np.ones((1, 64), dtype=np.uint8)
        seg_np[0, 32] = 2
        seg_np[0, 60:] = 0
        seg_mx = mx.array(seg_np, dtype=mx.uint8)

        if not with_state:
            st_in: mx.array | tuple[mx.array, mx.array] | None = None
            st_ref_in: mx.array | None = None
        elif state_dtype == "int8":
            st_in = quantize_gdn_state_i8(s0)
            st_ref_in = dequantize_gdn_state_i8(st_in[0], st_in[1], out_dtype=mx.float32)  # guard: allow-fp32
        elif state_dtype == "bfloat16":
            st_in = s0.astype(mx.bfloat16)
            st_ref_in = st_in.astype(mx.float32)  # guard: allow-fp32
        else:
            st_in = s0
            st_ref_in = s0

        beta = mx.sigmoid(b.astype(mx.float32))  # guard: allow-fp32
        g = compute_g(A_log, a, dt_bias)
        y_ref, s_ref_f32 = gated_delta_ops(q, k, v, g, beta, st_ref_in, seg_flags=seg_mx)
        y_wy, s_wy = _run_algebraic_wy_cpu(
            q, k, v, a, b, A_log, dt_bias, st_in, seg_flags=seg_mx, state_dtype=state_dtype
        )
        mx.eval(y_wy, y_ref, s_ref_f32)
        if state_dtype == "int8":
            assert isinstance(s_wy, tuple) and len(s_wy) == 2
            s_f32 = dequantize_gdn_state_i8(s_wy[0], s_wy[1], out_dtype=mx.float32)  # guard: allow-fp32
            ref_codes, ref_scales = quantize_gdn_state_i8(s_ref_f32)
            s_ref_cmp = dequantize_gdn_state_i8(ref_codes, ref_scales, out_dtype=mx.float32)  # guard: allow-fp32
        else:
            assert isinstance(s_wy, mx.array)
            assert s_wy.dtype == (mx.bfloat16 if state_dtype == "bfloat16" else mx.float32)
            s_f32 = s_wy.astype(mx.float32)  # guard: allow-fp32
            s_ref_cmp = (
                s_ref_f32.astype(mx.bfloat16).astype(mx.float32)  # guard: allow-fp32
                if state_dtype == "bfloat16"
                else s_ref_f32
            )
        mx.eval(s_f32, s_ref_cmp)
        y_wy_np = np.asarray(y_wy.astype(mx.float32))  # guard: allow-fp32
        y_ref_np = np.asarray(y_ref.astype(mx.float32))  # guard: allow-fp32
        s_wy_np = np.asarray(s_f32)
        s_ref_np = np.asarray(s_ref_cmp)
        assert np.isfinite(y_wy_np).all() and np.isfinite(s_wy_np).all()
        assert float(np.max(np.abs(y_wy_np[seg_np == 0]))) == 0.0
        assert float(np.max(np.abs(y_wy_np - y_ref_np))) <= 5e-4
        if state_dtype == "float32":
            assert float(np.max(np.abs(s_wy_np - s_ref_np))) <= 1e-4
        else:
            cos = float(
                np.dot(s_wy_np.ravel(), s_ref_np.ravel())
                / (np.linalg.norm(s_wy_np) * np.linalg.norm(s_ref_np) + 1e-12)
            )
            assert cos >= 0.9999
    finally:
        mx.set_default_device(prev)


def test_pplx_gated_delta_update_fail_fast_invalid_chunkwise_wy_cpu() -> None:
    """Invalid chunkwise_wy fails fast even on CPU, T==0, or use_kernel=False."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        q = mx.zeros((1, 8, 2, 32), dtype=mx.float32)  # guard: allow-fp32
        k = mx.zeros((1, 8, 2, 32), dtype=mx.float32)  # guard: allow-fp32
        v = mx.zeros((1, 8, 4, 32), dtype=mx.float32)  # guard: allow-fp32
        a = mx.zeros((1, 8, 4), dtype=mx.float32)  # guard: allow-fp32
        b = mx.zeros((1, 8, 4), dtype=mx.float32)  # guard: allow-fp32
        A_log = mx.zeros((4,), dtype=mx.float32)  # guard: allow-fp32
        dt_bias = mx.zeros((4,), dtype=mx.float32)  # guard: allow-fp32
        with pytest.raises(ValueError, match="chunkwise_wy"):
            gated_delta_update(q, k, v, a, b, A_log, dt_bias, use_kernel=False, chunkwise_wy="bogus")
        with pytest.raises(ValueError, match="chunkwise_wy"):
            gated_delta_update(q[:, :0], k[:, :0], v[:, :0], a[:, :0], b[:, :0], A_log, dt_bias, chunkwise_wy="bogus")
    finally:
        mx.set_default_device(prev)


def test_pplx_gated_delta_update_wy_dispatch_and_model_setter_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fast-pplx gated_delta_update WY auto/env/kwarg routing and PplxModel.set_gdn_chunkwise_wy."""
    monkeypatch.delenv("FAST_SILICON_GDN_CHUNKWISE_WY", raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_WY", raising=False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(pplx_gpu, "_GATED_DELTA_KERNEL", object())
    monkeypatch.setattr(pplx_gpu, "_is_apple10_gdn_host", lambda: False)

    wy_calls: list[tuple[int, int, str, bool]] = []
    wy_captured_gb: list[tuple[np.ndarray, np.ndarray]] = []
    staged_calls: list[int] = []

    def _spy_wy(q, k, v, g, beta, state=None, *, state_mode="fp32", use_kernel=True):
        wy_calls.append((int(q.shape[0]), int(q.shape[1]), str(state_mode), state is not None))
        mx.eval(g, beta)
        wy_captured_gb.append((np.asarray(g.astype(mx.float32)), np.asarray(beta.astype(mx.float32))))  # guard: allow-fp32
        b_s, t_l = int(q.shape[0]), int(q.shape[1])
        hv, dv, dk = int(v.shape[2]), int(v.shape[3]), int(q.shape[3])
        # Return non-zero ones so post-zeroing of pad positions in gated_delta_update is verified directly!
        y = mx.ones((b_s, t_l, hv, dv), dtype=q.dtype)
        if state_mode == "int8_blk32":
            return y, (mx.zeros((b_s, hv, dv, dk), dtype=mx.int8), mx.zeros((b_s, hv, dv, dk // 32), dtype=mx.bfloat16))
        st_dt = mx.bfloat16 if state_mode == "bf16" else mx.float32
        return y, mx.zeros((b_s, hv, dv, dk), dtype=st_dt)

    def _spy_staged(**kwargs):
        staged_calls.append(len(kwargs["inputs"]))
        return [mx.zeros(sh, dtype=dt) for sh, dt in zip(kwargs["output_shapes"], kwargs["output_dtypes"])]

    monkeypatch.setattr(pplx_gpu, "gdn_chunkwise_wy_prefill", _spy_wy)
    monkeypatch.setattr(pplx_gpu, "_GATED_DELTA_KERNEL_STAGED", _spy_staged)
    monkeypatch.setattr(pplx_gpu, "_GATED_DELTA_KERNEL_STAGED_SEG", _spy_staged)
    monkeypatch.setattr(pplx_gpu, "_GATED_DELTA_KERNEL_STAGED_I8", _spy_staged)
    monkeypatch.setattr(pplx_gpu, "_GATED_DELTA_KERNEL_STAGED_SEG_I8", _spy_staged)

    q = mx.zeros((1, 128, 2, 128), dtype=mx.float16)
    k = mx.zeros((1, 128, 2, 128), dtype=mx.float16)
    v = mx.zeros((1, 128, 4, 128), dtype=mx.float16)
    a = mx.zeros((1, 128, 4), dtype=mx.float16)
    b = mx.zeros((1, 128, 4), dtype=mx.float16)
    A_log = mx.zeros((4,), dtype=mx.float32)  # guard: allow-fp32
    dt_bias = mx.zeros((4,), dtype=mx.float32)  # guard: allow-fp32
    seg_np = np.ones((1, 128), dtype=np.uint8)
    seg_np[0, 0] = 2
    seg_np[0, 40] = 2
    seg_np[0, 10:15] = 0
    seg_np[0, 120:] = 0
    seg = mx.array(seg_np, dtype=mx.uint8)

    # 1. Default auto stays fail-closed on Apple9 -> routes to GdnDecodeShared
    gated_delta_update(q, k, v, a, b, A_log, dt_bias, seg_flags=seg)
    assert len(wy_calls) == 0 and len(staged_calls) == 1

    # 2. Explicit chunkwise_wy="on" engages WY (with seg_flags containing {0, 1, 2}, state=None -> has_state=False)
    #    and directly verifies algebraic g/beta mapping + post-zeroing of pad outputs.
    y_on, s_on = gated_delta_update(q, k, v, a, b, A_log, dt_bias, seg_flags=seg, chunkwise_wy="on")
    mx.eval(y_on, s_on)
    assert y_on.dtype == mx.float16 and isinstance(s_on, mx.array) and s_on.dtype == mx.float32
    assert wy_calls == [(1, 128, "fp32", False)]
    y_on_np = np.asarray(y_on.astype(mx.float32))  # guard: allow-fp32
    g_seen, beta_seen = wy_captured_gb[-1]
    assert float(np.max(np.abs(y_on_np[seg_np == 0]))) == 0.0
    assert float(np.min(y_on_np[seg_np != 0])) == 1.0
    assert float(np.max(np.abs(g_seen[seg_np == 2]))) == 0.0
    assert float(np.max(np.abs(g_seen[seg_np == 0] - 1.0))) == 0.0
    assert float(np.max(np.abs(beta_seen[seg_np == 0]))) == 0.0
    assert float(np.min(beta_seen[seg_np != 0])) > 0.4

    # 3. Legacy non-fp32 state (state_fp32=False) casts state_out cleanly to input dtype (FP16)
    _, s_fp16 = gated_delta_update(q, k, v, a, b, A_log, dt_bias, state_fp32=False, chunkwise_wy="on")
    assert isinstance(s_fp16, mx.array) and s_fp16.dtype == mx.float16

    # 4. INT8 state_dtype returns 2-tuple (codes, scales)
    _, s_i8 = gated_delta_update(q, k, v, a, b, A_log, dt_bias, state_dtype="int8", chunkwise_wy="on")
    assert isinstance(s_i8, tuple) and len(s_i8) == 2
    assert wy_calls[-1] == (1, 128, "int8_blk32", False)

    # 5. FAST_SILICON_GDN_WY alias activates auto, and FAST_SILICON_GDN_CHUNKWISE_WY=0 overrides alias
    wy_calls.clear()
    monkeypatch.setenv("FAST_SILICON_GDN_WY", "1")
    gated_delta_update(q, k, v, a, b, A_log, dt_bias, seg_flags=seg)
    assert len(wy_calls) == 1
    monkeypatch.setenv("FAST_SILICON_GDN_CHUNKWISE_WY", "0")
    gated_delta_update(q, k, v, a, b, A_log, dt_bias, seg_flags=seg)
    assert len(wy_calls) == 1
    monkeypatch.delenv("FAST_SILICON_GDN_CHUNKWISE_WY", raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_WY", raising=False)

    # 6. Future Apple10 calibration in gdn_chunkwise_wy_should_auto unlocks auto automatically,
    #    receiving centralized apple10_nax=None (so _host_is_apple10_nax() honors MLX_METAL_NO_NAX / macOS >= 26.2).
    seen_apple10_arg: list[object] = []

    def _fake_should_auto(**kw: object) -> bool:
        seen_apple10_arg.append(kw.get("apple10_nax"))
        return True

    monkeypatch.setattr(gk, "gdn_chunkwise_wy_should_auto", _fake_should_auto)
    wy_calls.clear()
    gated_delta_update(q, k, v, a, b, A_log, dt_bias, seg_flags=seg)
    assert len(wy_calls) == 1 and seen_apple10_arg == [None]

    # 7. Explicit tile_rows or short T < 128 bypasses WY
    gated_delta_update(q, k, v, a, b, A_log, dt_bias, tile_rows=16, chunkwise_wy="on")
    gated_delta_update(q[:, :64], k[:, :64], v[:, :64], a[:, :64], b[:, :64], A_log, dt_bias, chunkwise_wy="on")
    assert len(wy_calls) == 1

    # 8. PplxModel.set_gdn_chunkwise_wy normalizes strings, propagates to all linear layers, and validates eagerly
    cfg = PplxConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rope_dim=8,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        embedding_dim=64,
        vocab_size=32,
    )
    model = PplxModel(cfg, has_embed_module=False)
    model.set_gdn_chunkwise_wy(" ON ")
    assert model.layers[0].linear_attn.gdn_chunkwise_wy == "on"
    model.set_gdn_chunkwise_wy(" AUTO ")
    assert model.layers[0].linear_attn.gdn_chunkwise_wy == "auto"
    with pytest.raises(ValueError, match="chunkwise_wy"):
        model.set_gdn_chunkwise_wy("invalid_mode")
