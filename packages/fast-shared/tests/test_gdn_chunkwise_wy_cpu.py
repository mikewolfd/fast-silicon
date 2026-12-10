"""Pure-CPU parity, edge-case, and dispatch-guard tests for Chunkwise WY GDN prefill."""
from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.gdn_kernels as gk
from fast_shared import (
    GDN_CHUNKWISE_WY_MIN_T,
    gdn_chunkwise_wy_prefill,
    resolve_gdn_chunkwise_wy,
)
from fast_shared.gdn_kernels import (
    dequantize_gdn_state,
    gated_delta_update_fallback,
    gdn_delta_update,
    gdn_delta_update_slot_indexed,
    quantize_gdn_state_blk32,
    quantize_gdn_state_ef4,
)


def _make_inputs(
    b_sz: int,
    t_len: int,
    *,
    hk: int = 2,
    hv: int = 4,
    dk: int = 32,
    dv: int = 32,
    seed: int = 11,
    include_zero_reset: bool = True,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((b_sz, t_len, hk, dk), dtype=np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-6
    q *= dk**-0.5
    k = rng.standard_normal((b_sz, t_len, hk, dk), dtype=np.float32)
    k /= np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6
    v = rng.standard_normal((b_sz, t_len, hv, dv), dtype=np.float32) * 0.5
    g = np.exp(-np.exp(rng.uniform(-4.0, -0.5, size=(b_sz, t_len, hv)))).astype(np.float32)
    if include_zero_reset and t_len >= 20:
        g[:, 17, 0] = 0.0
    beta = (1.0 / (1.0 + np.exp(-rng.standard_normal((b_sz, t_len, hv))))).astype(np.float32)
    s0 = rng.standard_normal((b_sz, hv, dv, dk), dtype=np.float32) * 0.1
    return (
        mx.array(q).astype(mx.bfloat16),
        mx.array(k).astype(mx.bfloat16),
        mx.array(v).astype(mx.bfloat16),
        mx.array(g, dtype=mx.float32),
        mx.array(beta).astype(mx.bfloat16),
        mx.array(s0, dtype=mx.float32),
    )


@pytest.mark.parametrize("t_len", [1, 32, 67, 128])
@pytest.mark.parametrize("with_state", [False, True])
def test_gdn_chunkwise_wy_parity_cpu(t_len: int, with_state: bool) -> None:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        q, k, v, g, beta, s0 = _make_inputs(2, t_len, seed=t_len * 7 + int(with_state))
        st_in = s0 if with_state else None
        y_ref, s_ref = gated_delta_update_fallback(q, k, v, g, beta, st_in, state_mode="fp32")
        y_wy, s_wy = gdn_chunkwise_wy_prefill(q, k, v, g, beta, st_in, state_mode="fp32", use_kernel=False)
        mx.eval(y_ref, s_ref, y_wy, s_wy)

        assert y_wy.shape == y_ref.shape and y_wy.dtype == q.dtype
        assert s_wy.shape == s_ref.shape and s_wy.dtype == mx.float32
        y_diff = float(np.max(np.abs(np.asarray(y_wy.astype(mx.float32)) - np.asarray(y_ref.astype(mx.float32)))))
        s_diff = float(np.max(np.abs(np.asarray(s_wy) - np.asarray(s_ref))))
        assert np.isfinite(np.asarray(y_wy.astype(mx.float32))).all()
        assert np.isfinite(np.asarray(s_wy)).all()
        assert y_diff < 5e-4, f"y_diff={y_diff}"
        assert s_diff < 1e-4, f"s_diff={s_diff}"
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize("state_mode", ["fp32", "bf16", "int8_blk32", "int8_ef4"])
def test_gdn_chunkwise_wy_state_modes_and_slices_cpu(state_mode: str) -> None:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        q, k, v, g, beta, s0 = _make_inputs(1, 70, hk=2, hv=4, dk=32, dv=40, seed=99)
        if state_mode == "int8_blk32":
            st_in = quantize_gdn_state_blk32(s0)
            st_ref_in = dequantize_gdn_state(st_in, dtype=mx.float32)
        elif state_mode == "int8_ef4":
            st_in = quantize_gdn_state_ef4(s0)
            st_ref_in = dequantize_gdn_state(st_in, dtype=mx.float32)
        elif state_mode == "bf16":
            st_in = s0.astype(mx.bfloat16)
            st_ref_in = st_in.astype(mx.float32)
        else:
            st_in = s0
            st_ref_in = s0

        # Non-contiguous sliced inputs (step 2 -> length 35, non-multiple of 32).
        y_wy, s_wy = gdn_chunkwise_wy_prefill(
            q[:, ::2],
            k[:, ::2],
            v[:, ::2],
            g[:, ::2],
            beta[:, ::2],
            st_in,
            state_mode=state_mode,
            use_kernel=False,
        )
        y_ref, s_ref_f32 = gated_delta_update_fallback(
            q[:, ::2],
            k[:, ::2],
            v[:, ::2],
            g[:, ::2],
            beta[:, ::2],
            st_ref_in,
            state_mode="fp32",
        )
        mx.eval(y_wy, y_ref, s_ref_f32)
        if isinstance(s_wy, tuple):
            s_wy_f32 = dequantize_gdn_state(s_wy, dtype=mx.float32)
            mx.eval(s_wy_f32)
            assert len(s_wy) == (3 if state_mode == "int8_ef4" else 2)
        else:
            s_wy_f32 = s_wy.astype(mx.float32)
            mx.eval(s_wy_f32)

        y_diff = float(np.max(np.abs(np.asarray(y_wy.astype(mx.float32)) - np.asarray(y_ref.astype(mx.float32)))))
        assert y_diff < 5e-4
        # Compare cosine of final state (tolerates single terminal quantization for int8/bf16 modes).
        a = np.asarray(s_wy_f32).reshape(-1)
        b = np.asarray(s_ref_f32).reshape(-1)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        assert cos >= 0.999
    finally:
        mx.set_default_device(prev)


def test_resolve_gdn_chunkwise_wy_policy_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAST_SILICON_GDN_CHUNKWISE_WY", raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_WY", raising=False)
    # Default "auto" stays fail-closed on both Apple9 (M4 Pro: 0.400x-0.713x across 37 shapes) and
    # Apple10 (Base M5, macOS 27.2.1, MLX 0.32.5, fs-3b5m Part B: 0 B spill across 14/14 kernels,
    # 0/117 configs >= 1.15x, 0.16x-0.90x vs GdnDecodeShared, 0.46x-0.69x vs mx.fast.gated_delta_update).
    assert resolve_gdn_chunkwise_wy("auto", t_len=512, exact_order=False, has_mask=False, dk=128, dv=128) is False
    for b_sz in (1, 4, 8, 16):
        for t_len in (128, 256, 512, 1024, 2048, 4096):
            for st_mode in ("fp32", "bf16", "int8_blk32", "int8_ef4"):
                for nax in (False, True, None):
                    for seg_flags in (False, True):
                        assert (
                            resolve_gdn_chunkwise_wy(
                                "auto",
                                t_len=t_len,
                                exact_order=False,
                                has_mask=False,
                                dk=128,
                                dv=128,
                                batch_size=b_sz,
                                state_mode=st_mode,
                                apple10_nax=nax,
                                has_seg_flags=seg_flags,
                            )
                            is False
                        )
    assert resolve_gdn_chunkwise_wy("on", t_len=GDN_CHUNKWISE_WY_MIN_T, exact_order=False, has_mask=False, dk=128, dv=128) is True
    assert resolve_gdn_chunkwise_wy(True, t_len=256, exact_order=False, has_mask=False, dk=128, dv=128) is True
    assert resolve_gdn_chunkwise_wy("off", t_len=512, exact_order=False, has_mask=False, dk=128, dv=128) is False

    # Env override activates "auto"
    monkeypatch.setenv("FAST_SILICON_GDN_CHUNKWISE_WY", "1")
    assert resolve_gdn_chunkwise_wy("auto", t_len=256, exact_order=False, has_mask=False, dk=128, dv=128) is True
    # Explicit "off" overrides env
    assert resolve_gdn_chunkwise_wy("off", t_len=256, exact_order=False, has_mask=False, dk=128, dv=128) is False

    # Hard safety guards: never engage for exact_order, masked, short T, or unsupported Dk
    assert resolve_gdn_chunkwise_wy("on", t_len=512, exact_order=True, has_mask=False, dk=128, dv=128) is False
    assert resolve_gdn_chunkwise_wy("on", t_len=512, exact_order=False, has_mask=True, dk=128, dv=128) is False
    assert resolve_gdn_chunkwise_wy("on", t_len=GDN_CHUNKWISE_WY_MIN_T - 1, exact_order=False, has_mask=False, dk=128, dv=128) is False
    assert resolve_gdn_chunkwise_wy("on", t_len=512, exact_order=False, has_mask=False, dk=256, dv=128) is False
    assert resolve_gdn_chunkwise_wy("on", t_len=512, exact_order=False, has_mask=False, dk=48, dv=128) is False

    with pytest.raises(ValueError, match="chunkwise_wy"):
        resolve_gdn_chunkwise_wy("bogus", t_len=512, exact_order=False, has_mask=False, dk=128, dv=128)


def test_resolve_gdn_chunkwise_wy_env_fail_closed_and_normalize_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unrecognized/typo env values fail closed even when gdn_chunkwise_wy_should_auto returns True."""
    monkeypatch.delenv("FAST_SILICON_GDN_CHUNKWISE_WY", raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_WY", raising=False)

    assert gk.normalize_gdn_chunkwise_wy_mode(" AUTO ") == "auto"
    assert gk.normalize_gdn_chunkwise_wy_mode("ON") == "on"
    assert gk.normalize_gdn_chunkwise_wy_mode("1") == "on"
    assert gk.normalize_gdn_chunkwise_wy_mode("OFF") == "off"
    assert gk.normalize_gdn_chunkwise_wy_mode("0") == "off"
    assert gk.normalize_gdn_chunkwise_wy_mode(True) is True
    assert gk.normalize_gdn_chunkwise_wy_mode(False) is False
    for bad in ("bogus", "of", "flase", "", "   ", 0, 1, 123, None):
        with pytest.raises(ValueError, match="chunkwise_wy"):
            gk.normalize_gdn_chunkwise_wy_mode(bad)  # type: ignore[arg-type]

    monkeypatch.setattr(gk, "gdn_chunkwise_wy_should_auto", lambda **_kw: True)
    # Unset or explicit "auto" defers to gdn_chunkwise_wy_should_auto -> True
    assert resolve_gdn_chunkwise_wy(" AUTO ", t_len=256, exact_order=False, has_mask=False, dk=128, dv=128) is True
    monkeypatch.setenv("FAST_SILICON_GDN_CHUNKWISE_WY", "auto")
    assert resolve_gdn_chunkwise_wy("auto", t_len=256, exact_order=False, has_mask=False, dk=128, dv=128) is True

    # Typos / invalid env values on canonical env fail closed (and never fall through to alias)
    monkeypatch.setenv("FAST_SILICON_GDN_WY", "1")
    for typo in ("of", "flase", "bogus", "yes1"):
        monkeypatch.setenv("FAST_SILICON_GDN_CHUNKWISE_WY", typo)
        assert resolve_gdn_chunkwise_wy("auto", t_len=256, exact_order=False, has_mask=False, dk=128, dv=128) is False

    # Typos / invalid env values on FAST_SILICON_GDN_WY alias also fail closed
    monkeypatch.delenv("FAST_SILICON_GDN_CHUNKWISE_WY", raising=False)
    for typo in ("of", "flase", "bogus"):
        monkeypatch.setenv("FAST_SILICON_GDN_WY", typo)
        assert resolve_gdn_chunkwise_wy("auto", t_len=256, exact_order=False, has_mask=False, dk=128, dv=128) is False

    # Explicit "auto" on alias defers cleanly to gdn_chunkwise_wy_should_auto
    monkeypatch.setenv("FAST_SILICON_GDN_WY", "AUTO")
    assert resolve_gdn_chunkwise_wy("auto", t_len=256, exact_order=False, has_mask=False, dk=128, dv=128) is True


def test_gdn_chunkwise_wy_zero_spill_codegen_invariants_cpu() -> None:
    """Verify Metal source eliminates all three Apple9 register-spill / scalar-decay codegen defects."""
    assert "#include <metal_simdgroup>" in gk._GDN_CHUNK_WY_HEADER
    prep_src = gk._GDN_CHUNK_WY_PREP_SOURCE
    # Defect 1: zero thread-private a_row[32] stack spill & zero 1-SG idle bottleneck.
    assert "a_row[" not in prep_src
    assert "if (sg == 0)" not in prep_src
    assert "simd_broadcast(" in prep_src
    assert "simd_shuffle_down(" in prep_src
    # Bitwise NaN propagation + wide -1000.0f zero-decay reset guard (never swallows NaN via fmaxnm).
    assert "(as_type<uint>(gv) & 0x7fffffffu) > 0x7f800000u" in prep_src
    assert "(gv <= 0.0f) ? -1000.0f" in prep_src
    assert "metal::max(gv," not in prep_src
    # Associative zero-W/U prep: never allocates sh_c/sh_d or materializes W/U.
    assert "out_W" not in prep_src and "out_U" not in prep_src and "out_Ab" in prep_src

    for dk in (32, 64, 96, 128):
        n_tiles = dk // 8
        for has_state in (False, True):
            scan_src = gk._build_gdn_chunk_wy_scan_source(has_state=has_state, dk=dk)
            # Defect 2: zero C-array S_reg[] indexing across kb loops.
            assert "S_reg[" not in scan_src
            assert f"simdgroup_matrix<float, 8, 8> S_reg_{n_tiles - 1};" in scan_src
            assert f"S_reg_{n_tiles}" not in scan_src
            # Defect 3: zero sh_diag / diag_m / 16x simdgroup_multiply scalar decay.
            assert "sh_diag" not in scan_src
            assert "diag_m" not in scan_src
            assert "simdgroup_multiply(" not in scan_src
            assert f"S_reg_{n_tiles - 1}.thread_elements()[0] *= cdec;" in scan_src
            assert f"S_reg_{n_tiles - 1}.thread_elements()[1] *= cdec;" in scan_src
            # Associative zero-W/U scan inputs.
            assert "in_Ab" in scan_src and "in_W" not in scan_src and "in_U" not in scan_src

    for bad_dk in (16, 48, 256):
        with pytest.raises(ValueError, match="Unsupported Chunkwise WY Dk"):
            gk._build_gdn_chunk_wy_scan_source(has_state=True, dk=bad_dk)


def test_gdn_chunkwise_wy_scan_kernel_cache_keyed_by_dk_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify scan kernel cache distinguishes (has_state, dk) across all valid Dk."""
    created: list[str] = []

    def _fake_metal_kernel(**kwargs):
        created.append(str(kwargs["name"]))
        return kwargs["name"]

    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx.fast, "metal_kernel", _fake_metal_kernel)
    monkeypatch.setattr(gk, "_GDN_CHUNK_WY_SCAN_KERNELS", {})

    for dk in (32, 64, 96, 128):
        k_s = gk._get_gdn_chunk_wy_scan_kernel(has_state=True, dk=dk)
        k_z = gk._get_gdn_chunk_wy_scan_kernel(has_state=False, dk=dk)
        assert k_s == f"fast_gdn_chunk_wy_scan_c32_d{dk}_s"
        assert k_z == f"fast_gdn_chunk_wy_scan_c32_d{dk}_z"
        # Second lookup hits cache without re-creating.
        assert gk._get_gdn_chunk_wy_scan_kernel(has_state=True, dk=dk) == k_s
    assert len(created) == 8


@pytest.mark.parametrize(
    "dk,dv,t_len,dtype",
    [
        (32, 37, 35, mx.float32),
        (32, 40, 35, mx.float32),
        (64, 1, 33, mx.bfloat16),
        (64, 64, 67, mx.float16),
        (96, 96, 95, mx.bfloat16),
        (128, 128, 65, mx.float32),
    ],
)
def test_gdn_chunkwise_wy_dtypes_dims_and_decay_edges_cpu(
    dk: int, dv: int, t_len: int, dtype: mx.Dtype
) -> None:
    """Verify fallback parity across Dk/Dv/non-multiple T, BF16/FP16/FP32, and extreme decay edges."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        q, k, v, g, beta, s0 = _make_inputs(1, t_len, hk=2, hv=4, dk=dk, dv=dv, seed=dk + t_len)
        g_np = np.asarray(g).copy()
        g_np[:, 0, 0] = 0.0  # chunk-start reset
        if t_len > 31:
            g_np[:, 31, 0] = 0.0  # chunk-end reset
        if t_len > 32:
            g_np[:, 32, 0] = 0.0  # next chunk-start consecutive reset
        if t_len > 10:
            g_np[:, 5, :] = 1e-10
            g_np[:, 6, :] = 1e-35
            g_np[:, 7, :] = 1.0
        q_t = q.astype(dtype)
        k_t = k.astype(dtype)
        v_t = v.astype(dtype)
        g_t = mx.array(g_np, dtype=mx.float32)  # guard: allow-fp32
        b_t = beta.astype(dtype)
        s0_big = s0 * 100.0

        y_ref, s_ref = gated_delta_update_fallback(q_t, k_t, v_t, g_t, b_t, s0_big, state_mode="fp32")
        y_wy, s_wy = gdn_chunkwise_wy_prefill(q_t, k_t, v_t, g_t, b_t, s0_big, state_mode="fp32", use_kernel=False)
        mx.eval(y_ref, s_ref, y_wy, s_wy)

        y_wy_f32 = np.asarray(y_wy.astype(mx.float32))  # guard: allow-fp32
        y_ref_f32 = np.asarray(y_ref.astype(mx.float32))  # guard: allow-fp32
        s_wy_f32 = np.asarray(s_wy)
        s_ref_f32 = np.asarray(s_ref)
        assert np.isfinite(y_wy_f32).all() and np.isfinite(s_wy_f32).all()
        tol_y = 1e-5 if dtype == mx.float32 else 5e-4
        assert float(np.max(np.abs(y_wy_f32 - y_ref_f32))) <= tol_y
        assert float(np.max(np.abs(s_wy_f32 - s_ref_f32))) <= 1e-4
    finally:
        mx.set_default_device(prev)


def test_gdn_chunkwise_wy_algebraic_seg_flags_zero_leak_cpu() -> None:
    """Verify packed multi-doc seg_flags (reset=2, pad=0) maps algebraically with 0.0 cross-doc leak."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        t_len, hk, hv, dk, dv = 96, 2, 4, 64, 64
        q, k, v, g, beta, s0 = _make_inputs(1, t_len, hk=hk, hv=hv, dk=dk, dv=dv, seed=2026, include_zero_reset=False)
        q_f = q.astype(mx.float32)  # guard: allow-fp32
        k_f = k.astype(mx.float32)  # guard: allow-fp32
        v_f = v.astype(mx.float32)  # guard: allow-fp32
        b_f = beta.astype(mx.float32)  # guard: allow-fp32
        s0_big = s0 * 1000.0

        seg_flags = np.ones((1, t_len), dtype=np.uint8)
        for pos in (0, 19, 32, 47, 63, 64):
            seg_flags[0, pos] = 2
        for pad in (15, 16, 31, 62, 93, 94, 95):
            seg_flags[0, pad] = 0

        # Exact sequential seg_flags reference
        q_np, k_np, v_np = np.asarray(q_f), np.asarray(k_f), np.asarray(v_f)
        g_np, b_np = np.asarray(g), np.asarray(b_f)
        st = np.asarray(s0_big).copy()
        y_ref = np.zeros_like(v_np)
        for ti in range(t_len):
            fl = int(seg_flags[0, ti])
            if fl == 2:
                st[0].fill(0.0)
            if fl == 0:
                continue
            for hi in range(hv):
                hki = hi // (hv // hk)
                cur = st[0, hi] * float(g_np[0, ti, hi])
                dlt = (v_np[0, ti, hi] - cur @ k_np[0, ti, hki]) * float(b_np[0, ti, hi])
                cur = cur + np.outer(dlt, k_np[0, ti, hki])
                st[0, hi] = cur
                y_ref[0, ti, hi] = cur @ q_np[0, ti, hki]

        f3 = seg_flags[:, :, None]
        g_eff = mx.array(np.where(f3 == 2, 0.0, np.where(f3 == 0, 1.0, g_np)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        b_eff = mx.array(np.where(f3 == 0, 0.0, b_np).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32

        y_wy, s_wy = gdn_chunkwise_wy_prefill(q_f, k_f, v_f, g_eff, b_eff, s0_big, state_mode="fp32", use_kernel=False)
        v_pert = v_np.copy()
        v_pert[0, :19] += 100.0
        y_pert, _ = gdn_chunkwise_wy_prefill(
            q_f, k_f, mx.array(v_pert, dtype=mx.float32), g_eff, b_eff, s0_big, state_mode="fp32", use_kernel=False  # guard: allow-fp32
        )
        mx.eval(y_wy, s_wy, y_pert)

        active = (seg_flags != 0)[:, :, None, None]
        y_wy_np, s_wy_np, y_p_np = np.asarray(y_wy), np.asarray(s_wy), np.asarray(y_pert)
        assert float(np.max(np.abs(np.where(active, y_wy_np - y_ref, 0.0)))) < 1e-5
        assert float(np.max(np.abs(s_wy_np - st))) < 1e-5
        # Exact 0.0 cross-document leakage after doc-0 +100.0 perturbation!
        assert float(np.max(np.abs(np.where(active[:, 19:], y_p_np[:, 19:] - y_wy_np[:, 19:], 0.0)))) == 0.0
    finally:
        mx.set_default_device(prev)


def test_gdn_chunkwise_wy_nan_decay_propagation_cpu() -> None:
    """Verify g=NaN propagates cleanly without swallowing into 1e-30 while prior chunks & sibling heads stay finite."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        q, k, v, g, beta, s0 = _make_inputs(1, 64, hk=2, hv=4, dk=64, dv=37, seed=404, include_zero_reset=False)
        g_np = np.asarray(g).copy()
        g_np[0, 42, 0] = np.float32(float("nan"))  # Chunk 1 (t=42): Chunk 0 (t<32) stays finite; t>=42 & state -> NaN
        q_f = q.astype(mx.float32)  # guard: allow-fp32
        k_f = k.astype(mx.float32)  # guard: allow-fp32
        v_f = v.astype(mx.float32)  # guard: allow-fp32
        b_f = beta.astype(mx.float32)  # guard: allow-fp32
        g_nan = mx.array(g_np, dtype=mx.float32)  # guard: allow-fp32

        y_ref, s_ref = gated_delta_update_fallback(q_f, k_f, v_f, g_nan, b_f, s0, state_mode="fp32")
        y_wy, s_wy = gdn_chunkwise_wy_prefill(q_f, k_f, v_f, g_nan, b_f, s0, state_mode="fp32", use_kernel=False)
        mx.eval(y_ref, s_ref, y_wy, s_wy)

        y_wy_np, y_ref_np = np.asarray(y_wy), np.asarray(y_ref)
        s_wy_np, s_ref_np = np.asarray(s_wy), np.asarray(s_ref)
        # Head 0 prior chunk (t < 32) is finite and exact; at/after NaN (t >= 42) and final state are all NaN.
        assert np.isfinite(y_wy_np[0, :32, 0]).all()
        assert float(np.max(np.abs(y_wy_np[0, :32, 0] - y_ref_np[0, :32, 0]))) <= 1e-5
        assert np.isnan(y_wy_np[0, 42:, 0]).all()
        assert np.isnan(s_wy_np[0, 0]).all()
        # Unaffected sibling heads remain finite and exact.
        assert np.isfinite(y_wy_np[0, :, 1:]).all() and np.isfinite(s_wy_np[0, 1:]).all()
        assert float(np.max(np.abs(y_wy_np[0, :, 1:] - y_ref_np[0, :, 1:]))) <= 1e-5
        assert float(np.max(np.abs(s_wy_np[0, 1:] - s_ref_np[0, 1:]))) <= 1e-5
    finally:
        mx.set_default_device(prev)


def test_gdn_chunkwise_wy_unsupported_dk_falls_back_on_mocked_gpu_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify gdn_chunkwise_wy_prefill(..., dk=48, use_kernel=True) falls back cleanly on mocked GPU."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        q, k, v, g, beta, s0 = _make_inputs(1, 40, hk=2, hv=4, dk=48, dv=37, seed=505)
        y_ref, s_ref = gated_delta_update_fallback(q, k, v, g, beta, s0, state_mode="fp32")
        mx.eval(y_ref, s_ref)

        def _forbid_kernel(*_args, **_kwargs):
            raise AssertionError("Metal WY kernel must not be invoked for unsupported dk=48")

        monkeypatch.setattr(mx.metal, "is_available", lambda: True)
        monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))
        monkeypatch.setattr(gk, "_get_gdn_chunk_wy_prep_kernel", _forbid_kernel)
        monkeypatch.setattr(gk, "_get_gdn_chunk_wy_scan_kernel", _forbid_kernel)

        y_wy, s_wy = gdn_chunkwise_wy_prefill(q, k, v, g, beta, s0, state_mode="fp32", use_kernel=True)
        mx.eval(y_wy, s_wy)
        assert float(np.max(np.abs(np.asarray(y_wy.astype(mx.float32)) - np.asarray(y_ref.astype(mx.float32))))) < 5e-4  # guard: allow-fp32
        assert float(np.max(np.abs(np.asarray(s_wy) - np.asarray(s_ref)))) < 1e-4
    finally:
        mx.set_default_device(prev)


def test_gdn_delta_update_chunkwise_wy_dispatch_mocked_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify gdn_delta_update & slot_indexed route to chunkwise WY only when safe."""
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))

    wy_calls: list[tuple[int, int, str]] = []

    def _spy_wy(q, k, v, g, beta, state=None, *, state_mode="fp32", use_kernel=True):
        wy_calls.append((int(q.shape[0]), int(q.shape[1]), str(state_mode)))
        return mx.zeros_like(v), mx.zeros((int(q.shape[0]), int(v.shape[2]), int(v.shape[3]), int(q.shape[3])), dtype=mx.float32)

    def _fake_decode_kern(**kwargs):
        return [mx.zeros(sh, dtype=dt) for sh, dt in zip(kwargs["output_shapes"], kwargs["output_dtypes"])]

    monkeypatch.setattr(gk, "gdn_chunkwise_wy_prefill", _spy_wy)
    monkeypatch.setitem(gk._GDN_DECODE_SHARED, (False, "dense"), _fake_decode_kern)
    monkeypatch.setattr(gk, "_gdn_exact_decode_kernel", lambda _seg: _fake_decode_kern)
    monkeypatch.setattr(gk, "_get_gdn_slot_kernel", lambda **_kw: _fake_decode_kern)

    q = mx.zeros((1, 128, 2, 128), dtype=mx.bfloat16)
    k = mx.zeros((1, 128, 2, 128), dtype=mx.bfloat16)
    v = mx.zeros((1, 128, 4, 128), dtype=mx.bfloat16)
    g = mx.ones((1, 128, 4), dtype=mx.float32)
    beta = mx.zeros((1, 128, 4), dtype=mx.bfloat16)

    # 1. Eligible unmasked T=128 with chunkwise_wy="on" routes to WY
    gdn_delta_update(q, k, v, g, beta, None, state_mode="fp32", exact_order=False, chunkwise_wy="on")
    assert wy_calls == [(1, 128, "fp32")]

    # 2. exact_order=True MUST NOT route to WY
    gdn_delta_update(q, k, v, g, beta, None, state_mode="fp32", exact_order=True, chunkwise_wy="on")
    assert len(wy_calls) == 1

    # 3. Slot-indexed eligible unmasked T=128 with chunkwise_wy="on" routes to WY
    pool = mx.zeros((2, 4, 128, 128), dtype=mx.float32)
    gdn_delta_update_slot_indexed(
        q,
        k,
        v,
        g,
        beta,
        mx.array([0], dtype=mx.int32),
        state_pool=pool,
        state_mode="fp32",
        exact_order=False,
        chunkwise_wy="on",
    )
    assert wy_calls == [(1, 128, "fp32"), (1, 128, "fp32")]

    # 4. Slot-indexed with valid_lengths (masked) MUST NOT route to WY
    gdn_delta_update_slot_indexed(
        q,
        k,
        v,
        g,
        beta,
        mx.array([0], dtype=mx.int32),
        state_pool=pool,
        state_mode="fp32",
        valid_lengths=[100],
        exact_order=False,
        chunkwise_wy="on",
    )
    assert len(wy_calls) == 2
