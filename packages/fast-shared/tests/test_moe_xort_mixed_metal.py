"""CPU + Apple Silicon Metal tests for `fast_shared.moe_xort_mixed_metal` (`oMX-XORT` MoE)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fast_shared import moe_xort_mixed_metal as omx
from fast_shared.xor_trellis_metal import (
    XORT_G128_PACKED_WORDS,
    XORT_GROUP_SIZE,
    dequantize_xor_trellis_np,
    pack_xort_g128_np,
)


def _gpu_available() -> bool:
    if os.environ.get("FAST_SILICON_CPU_ONLY", "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)
    except Exception:
        return False


def _make_random_xort_tensors(
    rng: np.random.Generator,
    e_cold: int,
    n_dim: int,
    k_dim: int,
    *,
    L: int = 12,
    scale_std: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    n_g128 = (k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    codes = rng.integers(0, 4, size=(e_cold, n_dim, n_g128, XORT_GROUP_SIZE), dtype=np.uint8)
    bnd = rng.integers(0, 1 << (L - 2), size=(e_cold, n_dim, n_g128), dtype=np.uint32)
    scales = (rng.uniform(0.5, 1.5, size=(e_cold, n_dim, n_g128)) * scale_std).astype(np.float16)
    return pack_xort_g128_np(codes, bnd, scales, L=L)


def _make_random_hot_mxfp4(
    rng: np.random.Generator,
    n_hot: int,
    n_dim: int,
    k_dim: int,
    *,
    scale_std: float = 0.03,
) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    import mlx.core as mx

    w_f32 = (rng.standard_normal((n_hot, n_dim, k_dim)) * scale_std).astype(np.float32)
    wq, sq = mx.quantize(mx.array(w_f32, dtype=mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
    mx.eval(wq, sq)  # guard: allow-eval
    return wq, sq, np.asarray(wq, dtype=np.uint32), np.asarray(sq, dtype=np.uint8)


def _make_random_hot_affine_q4(
    rng: np.random.Generator,
    n_hot: int,
    n_dim: int,
    k_dim: int,
    *,
    scale_std: float = 0.03,
    scale_dtype: Any | None = None,
) -> tuple[Any, Any, Any, np.ndarray, np.ndarray, np.ndarray]:
    import mlx.core as mx

    dt = mx.bfloat16 if scale_dtype is None else scale_dtype
    w_f32 = (rng.standard_normal((n_hot, n_dim, k_dim)) * scale_std).astype(np.float32)
    wq, sq, bq = mx.quantize(mx.array(w_f32, dtype=dt), group_size=64, bits=4, mode="affine")
    mx.eval(wq, sq, bq)  # guard: allow-eval
    return (
        wq,
        sq,
        bq,
        np.asarray(wq, dtype=np.uint32),
        np.asarray(sq.astype(mx.float32), dtype=np.float32),  # guard: allow-fp32
        np.asarray(bq.astype(mx.float32), dtype=np.float32),  # guard: allow-fp32
    )


# ---------------------------------------------------------------------------
# Pure-CPU Validation, Reference Oracle & CPU Fallback Tests
# ---------------------------------------------------------------------------


def test_omx_xort_validation_and_normalization_cpu() -> None:
    assert omx.normalize_hot_format(None) == "none"
    assert omx.normalize_hot_format("uniform-xort".replace("-", "_")) == "none"
    assert omx.normalize_hot_format("mxfp4") == "mxfp4"
    assert omx.normalize_hot_format("affine_q4_g64") == "affine_q4_g64"
    with pytest.raises(ValueError, match="Unsupported hot_format"):
        omx.normalize_hot_format("fp8")

    assert omx.normalize_moe_act("clamped_swiglu") == "clamped_swiglu"
    assert omx.normalize_moe_act("silu") == "swiglu"
    assert omx.normalize_moe_act("gelu_approx") == "geglu"
    with pytest.raises(ValueError, match="Unsupported act"):
        omx.normalize_moe_act("relu2")

    assert omx.normalize_gu_layout("split") == "split"
    assert omx.normalize_gu_layout("interleaved") == "interleaved"
    with pytest.raises(ValueError, match="Unsupported gu_layout"):
        omx.normalize_gu_layout("chunked")

    with pytest.raises(ValueError, match="exceeds hard ceiling"):
        omx._validate_max_dequant_bytes(omx.HARD_MAX_PREFILL_DEQUANT_BYTES + 1)

    with pytest.raises(ValueError, match="requires n_hot == 0"):
        omx.moe_xort_mixed_switch_glu(
            np.zeros((1, 128), dtype=np.float32),
            np.zeros((1, 2), dtype=np.int32),
            k_dim=128,
            interm_dim=64,
            n_hot=2,
            hot_format="none",
        )


def test_omx_xort_numpy_dequant_and_act_reference_cpu() -> None:
    import mlx.core as mx

    rng = np.random.default_rng(101)
    wq_mx, sq_mx, wq_np, sq_np = _make_random_hot_mxfp4(rng, 2, 16, 128)
    ref_mx = mx.dequantize(wq_mx, sq_mx, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)  # guard: allow-fp32
    mx.eval(ref_mx)  # guard: allow-eval
    got_np = omx.dequantize_mxfp4_np(wq_np, sq_np)
    assert float(np.max(np.abs(got_np - np.asarray(ref_mx)))) == 0.0

    wa_mx, sa_mx, ba_mx, wa_np, sa_np, ba_np = _make_random_hot_affine_q4(
        rng, 2, 16, 128, scale_dtype=mx.float32  # guard: allow-fp32
    )
    ref_a = mx.dequantize(wa_mx, sa_mx, ba_mx, group_size=64, bits=4, mode="affine", dtype=mx.float32)  # guard: allow-fp32
    mx.eval(ref_a)  # guard: allow-eval
    got_a = omx.dequantize_affine_q4_g64_np(wa_np, sa_np, ba_np)
    assert float(np.max(np.abs(got_a - np.asarray(ref_a)))) < 1e-6

    # Also verify BF16-scale affine_q4_g64 matches MLX dequantize within 1 BF16 ULP
    wa_b, sa_b, ba_b, wa_bnp, sa_bnp, ba_bnp = _make_random_hot_affine_q4(
        rng, 2, 16, 128, scale_dtype=mx.bfloat16
    )
    ref_ab = mx.dequantize(wa_b, sa_b, ba_b, group_size=64, bits=4, mode="affine", dtype=mx.bfloat16)
    mx.eval(ref_ab)  # guard: allow-eval
    got_ab = omx.dequantize_affine_q4_g64_np(wa_bnp, sa_bnp, ba_bnp)
    assert float(np.max(np.abs(got_ab - np.asarray(ref_ab.astype(mx.float32))))) <= 5e-4  # guard: allow-fp32

    # Verify split vs interleaved equivalence
    g = rng.standard_normal((4, 16)).astype(np.float32) * 3.0
    u = rng.standard_normal((4, 16)).astype(np.float32) * 3.0
    gu_split = np.concatenate([g, u], axis=-1)
    gu_inter = np.stack([g, u], axis=-1).reshape(4, 32)
    for act in ("clamped_swiglu", "swiglu", "geglu"):
        y_s = omx.apply_moe_act_np(gu_split, act=act, gu_layout="split")
        y_i = omx.apply_moe_act_np(gu_inter, act=act, gu_layout="interleaved")
        assert float(np.max(np.abs(y_s - y_i))) == 0.0


def test_omx_xort_cpu_fallback_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    rng = np.random.default_rng(202)
    e_total, n_hot, k_dim, i_dim = 8, 2, 128, 64
    e_cold = e_total - n_hot
    gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_hot_mxfp4(rng, n_hot, 2 * i_dim, k_dim)
    dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_hot_mxfp4(rng, n_hot, k_dim, i_dim)
    gu_xp, gu_xm = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=12)
    dn_xp, dn_xm = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=12)
    gu_b = (rng.standard_normal((e_total, 2 * i_dim)) * 0.01).astype(np.float16)
    dn_b = (rng.standard_normal((e_total, k_dim)) * 0.01).astype(np.float16)

    x_np = (rng.standard_normal((3, k_dim)) * 0.2).astype(np.float32)
    x_bf = mx.array(x_np, dtype=mx.bfloat16)
    mx.eval(x_bf)  # guard: allow-eval
    x_ref_np = np.asarray(x_bf.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    eids = np.array([[0, 3], [1, 5], [2, 7]], dtype=np.int32)
    scores = np.array([[0.6, 0.4], [0.7, 0.3], [0.55, 0.45]], dtype=np.float32)
    resid = mx.array((rng.standard_normal((3, k_dim)) * 0.04).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(resid)  # guard: allow-eval
    resid_ref = np.asarray(resid.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32

    out = omx.moe_xort_mixed_switch_glu(
        x_bf,
        mx.array(eids, dtype=mx.uint32),
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="mxfp4",
        L=12,
        act="clamped_swiglu",
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_xort_packed=mx.array(gu_xp, dtype=mx.uint32),
        gu_xort_meta=mx.array(gu_xm, dtype=mx.uint32),
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_xort_packed=mx.array(dn_xp, dtype=mx.uint32),
        dn_xort_meta=mx.array(dn_xm, dtype=mx.uint32),
        gu_bias=mx.array(gu_b, dtype=mx.float16),
        dn_bias=mx.array(dn_b, dtype=mx.float16),
        scores=mx.array(scores, dtype=mx.float32),  # guard: allow-fp32
        residual=resid,
    )
    mx.eval(out)  # guard: allow-eval
    assert out.dtype == mx.bfloat16

    ref = omx.reference_omx_xort_moe_np(
        x_ref_np,
        eids,
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="mxfp4",
        L=12,
        act="clamped_swiglu",
        gu_w_hot=gu_wh_np,
        gu_s_hot=gu_sh_np,
        gu_xort_packed=gu_xp,
        gu_xort_meta=gu_xm,
        dn_w_hot=dn_wh_np,
        dn_s_hot=dn_sh_np,
        dn_xort_packed=dn_xp,
        dn_xort_meta=dn_xm,
        gu_bias=gu_b,
        dn_bias=dn_b,
        scores=scores,
        residual=resid_ref,
    )
    got = np.asarray(out.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    assert float(np.max(np.abs(got - ref))) <= 1e-3

    # Also verify m_tasks == 0 cleanly wraps a NumPy residual array
    zero_x = np.zeros((0, k_dim), dtype=np.float32)
    zero_e = np.zeros((0, 2), dtype=np.uint32)
    zero_s = np.zeros((0, 2), dtype=np.float32)
    zero_r = np.zeros((0, k_dim), dtype=np.float32)
    out_zero = omx.moe_xort_mixed_switch_glu(
        zero_x, zero_e, k_dim=k_dim, interm_dim=i_dim, scores=zero_s, residual=zero_r
    )
    assert tuple(out_zero.shape) == (0, k_dim) and out_zero.dtype == mx.bfloat16


def test_omx_xort_spill_guard_zero_spill_and_const_device_cpu() -> None:
    """Pure-CPU Mach-O Field-14 stack-spill (0 B) and const_device audit on host Metal compiler."""
    from fast_shared.spill_guard import (
        _CollectorCtx,
        audit_kernel_specs,
        detect_host_metal_info,
        is_metal_compiler_available,
    )

    if not is_metal_compiler_available():
        pytest.skip("Metal.framework CPU compiler unavailable on this host")

    import mlx.core as mx

    info = detect_host_metal_info()
    ctx = _CollectorCtx(Path.cwd(), "fast-shared", "fast_shared.moe_xort_mixed_metal")
    base_ov = {
        "packed": "const device uint*",
        "meta": "const device uint*",
        "pal_dev": "const device half*",
        "w_hot": "const device uint*",
        "lhs_indices": "const device uint*",
        "rhs_indices": "const device uint*",
        "params": "const device uint*",
    }
    for L in (12, 14):
        for hot_fmt in ("none", "mxfp4", "affine_q4_g64"):
            ov = dict(base_ov)
            tdefs = {"T": "bfloat16_t", "ScalarT": "half"}
            if hot_fmt == "mxfp4":
                ov["s_hot"] = "const device uchar*"
            elif hot_fmt == "affine_q4_g64":
                ov["s_hot"] = "const device bfloat16_t*"
                ov["b_hot"] = "const device bfloat16_t*"
                tdefs["ScaleT"] = "bfloat16_t"
            ov["bias"] = "const device half*"
            ctx.capture_one(
                f"qmv_l{L}_{hot_fmt}_b1",
                omx,
                lambda depth=L, hf=hot_fmt: omx._get_omx_xort_qmv_kernel(
                    mx, L=depth, hot_format=hf, k_lanes=8, rn=2, tg_simds=2, k_mod64=True, has_bias=True, dtype_tag="bf16_f16"
                ),
                hot_path="oMX-XORT MoE QMV",
                t_metal="bfloat16_t",
                template_defs=tdefs,
                buf_overrides=ov,
            )
            for act in ("clamped_swiglu", "swiglu", "geglu"):
                ctx.capture_one(
                    f"fused_gu_l{L}_{hot_fmt}_{act}",
                    omx,
                    lambda depth=L, hf=hot_fmt, a=act: omx._get_omx_xort_fused_gu_act_kernel(
                        mx, L=depth, hot_format=hf, act=a, gu_layout="split", k_lanes=8, tg_simds=2, k_mod64=True, has_bias=True, dtype_tag="bf16_f16"
                    ),
                    hot_path="oMX-XORT Fused Gate-Up-Act",
                    t_metal="bfloat16_t",
                    template_defs=tdefs,
                    buf_overrides=ov,
                )

    results = audit_kernel_specs(ctx.specs, max_workers=4, host_info=info)
    assert len(results) == 24
    for r in results:
        assert r.compile_ok and r.status == "ok", f"{r.label}: {r.compile_error}"
        assert r.spill_bytes == 0, f"{r.label} spilled {r.spill_bytes} B on {info.gpu_generation}"
        assert r.tg_sram_bytes == 0, f"{r.label} used {r.tg_sram_bytes} B TG SRAM"
        assert not r.const_device_violation, f"{r.label}: {r.const_device_error}"


# ---------------------------------------------------------------------------
# GPU Parity, Small-Buffer Constant-Promotion & E=128 Chunked Prefill Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
@pytest.mark.parametrize("batch_size", [1, 4, 16])
@pytest.mark.parametrize(
    ("num_experts", "n_hot", "hot_format"),
    [
        (32, 0, "none"),
        (32, 8, "mxfp4"),
        (32, 8, "affine_q4_g64"),
        (128, 0, "none"),
        (128, 8, "mxfp4"),
        (128, 8, "affine_q4_g64"),
    ],
)
def test_omx_xort_gpu_parity_matrix(
    batch_size: int,
    num_experts: int,
    n_hot: int,
    hot_format: str,
) -> None:
    """Verify <= 1e-3 BF16 max abs parity vs exact FP32 reference across B=1,4,16, E=32,128, hot formats."""
    import mlx.core as mx

    rng = np.random.default_rng(1000 + batch_size * 17 + num_experts + n_hot)
    # Use K=320 (K % 128 == 64, K % 64 == 0, exact structural match to gpt-oss K=2880!) and I=128
    k_dim, i_dim, top_k = 320, 128, 4
    e_cold = num_experts - n_hot

    gu_wh = gu_sh = gu_bh = dn_wh = dn_sh = dn_bh = None
    gu_wh_np = gu_sh_np = gu_bh_np = dn_wh_np = dn_sh_np = dn_bh_np = None
    if hot_format == "mxfp4":
        gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_hot_mxfp4(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.02)
        dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_hot_mxfp4(rng, n_hot, k_dim, i_dim, scale_std=0.02)
    elif hot_format == "affine_q4_g64":
        gu_wh, gu_sh, gu_bh, gu_wh_np, gu_sh_np, gu_bh_np = _make_random_hot_affine_q4(
            rng, n_hot, 2 * i_dim, k_dim, scale_std=0.02
        )
        dn_wh, dn_sh, dn_bh, dn_wh_np, dn_sh_np, dn_bh_np = _make_random_hot_affine_q4(
            rng, n_hot, k_dim, i_dim, scale_std=0.02
        )

    gu_xp_np, gu_xm_np = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=12, scale_std=0.008)
    dn_xp_np, dn_xm_np = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=12, scale_std=0.008)
    gu_b_np = (rng.standard_normal((num_experts, 2 * i_dim)) * 0.01).astype(np.float16)
    dn_b_np = (rng.standard_normal((num_experts, k_dim)) * 0.01).astype(np.float16)

    x_bf = mx.array((rng.standard_normal((batch_size, k_dim)) * 0.15).astype(np.float32), dtype=mx.bfloat16)
    resid_bf = mx.array((rng.standard_normal((batch_size, k_dim)) * 0.03).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x_bf, resid_bf)  # guard: allow-eval
    x_ref = np.asarray(x_bf.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    resid_ref = np.asarray(resid_bf.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32

    # Ensure every batch row hits BOTH hot (when n_hot > 0) and cold experts
    eids_np = np.empty((batch_size, top_k), dtype=np.int32)
    for b in range(batch_size):
        if n_hot > 0:
            hot_picks = rng.choice(n_hot, size=2, replace=False)
            cold_picks = rng.choice(np.arange(n_hot, num_experts), size=2, replace=False)
            eids_np[b] = np.concatenate([hot_picks, cold_picks])
        else:
            eids_np[b] = rng.choice(num_experts, size=top_k, replace=False)
    scores_np = rng.dirichlet(np.ones(top_k), size=batch_size).astype(np.float32)

    out_mx = omx.moe_xort_mixed_switch_glu(
        x_bf,
        mx.array(eids_np, dtype=mx.uint32),
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format=hot_format,
        L=12,
        act="clamped_swiglu",
        gu_layout="split",
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_b_hot=gu_bh,
        gu_xort_packed=mx.array(gu_xp_np, dtype=mx.uint32),
        gu_xort_meta=mx.array(gu_xm_np, dtype=mx.uint32),
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_b_hot=dn_bh,
        dn_xort_packed=mx.array(dn_xp_np, dtype=mx.uint32),
        dn_xort_meta=mx.array(dn_xm_np, dtype=mx.uint32),
        gu_bias=mx.array(gu_b_np, dtype=mx.float16),
        dn_bias=mx.array(dn_b_np, dtype=mx.float16),
        scores=mx.array(scores_np, dtype=mx.float32),  # guard: allow-fp32
        residual=resid_bf,
        prefill_dequant_min_m=16,
        prefill_min_toks_per_expert=2,
    )
    mx.eval(out_mx)  # guard: allow-eval
    assert out_mx.dtype == mx.bfloat16
    assert tuple(out_mx.shape) == (batch_size, k_dim)

    ref_np = omx.reference_omx_xort_moe_np(
        x_ref,
        eids_np,
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format=hot_format,
        L=12,
        act="clamped_swiglu",
        gu_layout="split",
        gu_w_hot=gu_wh_np,
        gu_s_hot=gu_sh_np,
        gu_b_hot=gu_bh_np,
        gu_xort_packed=gu_xp_np,
        gu_xort_meta=gu_xm_np,
        dn_w_hot=dn_wh_np,
        dn_s_hot=dn_sh_np,
        dn_b_hot=dn_bh_np,
        dn_xort_packed=dn_xp_np,
        dn_xort_meta=dn_xm_np,
        gu_bias=gu_b_np,
        dn_bias=dn_b_np,
        scores=scores_np,
        residual=resid_ref,
    )
    got_np = np.asarray(out_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    max_abs = float(np.max(np.abs(got_np - ref_np)))
    assert max_abs <= 1e-3, (
        f"Parity failed for B={batch_size}, E={num_experts}, n_hot={n_hot}, fmt={hot_format}: max_abs={max_abs:.6f}"
    )


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
@pytest.mark.parametrize("act", ["clamped_swiglu", "swiglu", "geglu"])
@pytest.mark.parametrize("gu_layout", ["split", "interleaved"])
@pytest.mark.parametrize("in_dtype_name", ["bfloat16", "float16"])
def test_omx_xort_gpu_acts_layouts_dtypes_and_small_buffers(
    act: str,
    gu_layout: str,
    in_dtype_name: str,
) -> None:
    """Verify all activations, split/interleaved layouts, FP16/BF16 inputs, and <= 4 KiB small buffers."""
    import mlx.core as mx

    in_dt = mx.bfloat16 if in_dtype_name == "bfloat16" else mx.float16
    rng = np.random.default_rng(707 + len(act) + len(gu_layout))
    # Tiny <= 4 KiB buffers: K=128, I=32, E=4, B=1 -> x=256B, bias=512B, packed=2048B (< 4 KiB!)
    e_total, n_hot, k_dim, i_dim = 4, 2, 128, 32
    e_cold = e_total - n_hot
    gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_hot_mxfp4(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.025)
    dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_hot_mxfp4(rng, n_hot, k_dim, i_dim, scale_std=0.025)
    gu_xp_np, gu_xm_np = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=14, scale_std=0.01)
    dn_xp_np, dn_xm_np = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=14, scale_std=0.01)
    gb_np = (rng.standard_normal((e_total, i_dim)) * 0.01).astype(np.float16)
    ub_np = (rng.standard_normal((e_total, i_dim)) * 0.01).astype(np.float16)
    gu_b_ref = (
        np.concatenate([gb_np, ub_np], axis=-1)
        if gu_layout == "split"
        else np.stack([gb_np, ub_np], axis=-1).reshape(e_total, 2 * i_dim)
    )

    x_mx = mx.array((rng.standard_normal((1, k_dim)) * 0.2).astype(np.float32), dtype=in_dt)
    mx.eval(x_mx)  # guard: allow-eval
    assert x_mx.nbytes <= 4096
    x_ref = np.asarray(x_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    eids_np = np.array([[0, 2]], dtype=np.int32)

    out_mx = omx.moe_xort_mixed_switch_glu(
        x_mx,
        mx.array(eids_np, dtype=mx.uint32),
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="mxfp4",
        L=14,
        act=act,
        gu_layout=gu_layout,
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_xort_packed=mx.array(gu_xp_np, dtype=mx.uint32),
        gu_xort_meta=mx.array(gu_xm_np, dtype=mx.uint32),
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_xort_packed=mx.array(dn_xp_np, dtype=mx.uint32),
        dn_xort_meta=mx.array(dn_xm_np, dtype=mx.uint32),
        gate_bias=mx.array(gb_np, dtype=mx.float16),
        up_bias=mx.array(ub_np, dtype=mx.float16),
        dn_bias=None,
    )
    mx.eval(out_mx)  # guard: allow-eval
    assert out_mx.dtype == in_dt

    ref_np = omx.reference_omx_xort_moe_np(
        x_ref,
        eids_np,
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="mxfp4",
        L=14,
        act=act,
        gu_layout=gu_layout,
        gu_w_hot=gu_wh_np,
        gu_s_hot=gu_sh_np,
        gu_xort_packed=gu_xp_np,
        gu_xort_meta=gu_xm_np,
        dn_w_hot=dn_wh_np,
        dn_s_hot=dn_sh_np,
        dn_xort_packed=dn_xp_np,
        dn_xort_meta=dn_xm_np,
        gu_bias=gu_b_ref,
        dn_bias=None,
    )
    got_np = np.asarray(out_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    max_abs = float(np.max(np.abs(got_np - ref_np)))
    assert max_abs <= 1e-3, f"act={act}, layout={gu_layout}, dt={in_dtype_name}: max_abs={max_abs:.6f}"


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
def test_omx_xort_prefill_e128_m256_bounded_chunk_dequant_never_full_e(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify E=128, M=256 prefill strictly bounds per-chunk dequant bytes and NEVER dequantizes all E."""
    import mlx.core as mx

    rng = np.random.default_rng(909)
    num_experts, n_hot, k_dim, i_dim, batch_m, top_k = 128, 8, 256, 128, 256, 4
    e_cold = num_experts - n_hot

    gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_hot_mxfp4(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.02)
    dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_hot_mxfp4(rng, n_hot, k_dim, i_dim, scale_std=0.02)
    gu_xp_np, gu_xm_np = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=12, scale_std=0.008)
    dn_xp_np, dn_xm_np = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=12, scale_std=0.008)

    # Set a tight chunk budget (512 KiB) so E=120 cold experts MUST split across many small chunks!
    # 1 gate_up expert = 256 * 256 * 2 B = 128 KiB -> max 4 experts per chunk (vs 120 full-E = 15 MiB!)
    tight_budget = 512 * 1024
    observed_deq_bytes: list[int] = []
    observed_e_chunks: list[int] = []
    orig_deq = omx.dequantize_xor_trellis_metal

    def _spy_deq(packed: Any, meta: Any, *, K: int, L: int = 14, dtype: Any | None = None) -> Any:
        e_sub = int(packed.shape[0])
        n_sub = int(packed.shape[1])
        eb = 4 if dtype == mx.float32 else 2
        observed_e_chunks.append(e_sub)
        observed_deq_bytes.append(e_sub * n_sub * int(K) * eb)
        return orig_deq(packed, meta, K=K, L=L, dtype=dtype)

    monkeypatch.setattr(omx, "dequantize_xor_trellis_metal", _spy_deq)

    x_bf = mx.array((rng.standard_normal((batch_m, k_dim)) * 0.12).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x_bf)  # guard: allow-eval
    x_ref = np.asarray(x_bf.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    eids_np = np.array([rng.choice(num_experts, size=top_k, replace=False) for _ in range(batch_m)], dtype=np.int32)
    scores_np = rng.dirichlet(np.ones(top_k), size=batch_m).astype(np.float32)

    out_mx = omx.moe_xort_mixed_switch_glu(
        x_bf,
        mx.array(eids_np, dtype=mx.uint32),
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="mxfp4",
        L=12,
        act="clamped_swiglu",
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_xort_packed=mx.array(gu_xp_np, dtype=mx.uint32),
        gu_xort_meta=mx.array(gu_xm_np, dtype=mx.uint32),
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_xort_packed=mx.array(dn_xp_np, dtype=mx.uint32),
        dn_xort_meta=mx.array(dn_xm_np, dtype=mx.uint32),
        scores=mx.array(scores_np, dtype=mx.float32),  # guard: allow-fp32
        prefill_dequant_min_m=16,
        prefill_min_toks_per_expert=4,
        prefill_dequant_max_bytes=tight_budget,
    )
    mx.eval(out_mx)  # guard: allow-eval

    assert len(observed_deq_bytes) >= 2, "Expected multi-chunk active-expert dequantization"
    assert max(observed_e_chunks) < e_cold, f"Must NEVER dequantize all {e_cold} cold experts at once"
    assert max(observed_deq_bytes) <= tight_budget, (
        f"Chunk dequant {max(observed_deq_bytes)} B exceeded budget {tight_budget} B"
    )

    ref_np = omx.reference_omx_xort_moe_np(
        x_ref,
        eids_np,
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="mxfp4",
        L=12,
        act="clamped_swiglu",
        gu_w_hot=gu_wh_np,
        gu_s_hot=gu_sh_np,
        gu_xort_packed=gu_xp_np,
        gu_xort_meta=gu_xm_np,
        dn_w_hot=dn_wh_np,
        dn_s_hot=dn_sh_np,
        dn_xort_packed=dn_xp_np,
        dn_xort_meta=dn_xm_np,
        scores=scores_np,
    )
    got_np = np.asarray(out_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    max_abs = float(np.max(np.abs(got_np - ref_np)))
    assert max_abs <= 1e-3, f"E=128 M=256 chunked prefill parity max_abs={max_abs:.6f}"


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
@pytest.mark.parametrize("batch", range(2, 9))
def test_grouped_decode_preserves_each_routed_row(batch: int) -> None:
    import mlx.core as mx

    rng = np.random.default_rng(92)
    tasks, width, rows = 4 * batch, 2880, 16
    packed, meta = _make_random_xort_tensors(rng, 32, rows, width)
    common = dict(n_dim=rows, k_dim=width, n_hot=0, hot_format="none", L=12,
                  w_hot=None, s_hot=None, b_hot=None, xort_packed=mx.array(packed),
                  xort_meta=mx.array(meta))
    x = mx.array(rng.normal(size=(tasks, width)).astype(np.float16))
    bias = mx.array(rng.normal(size=(32, rows)).astype(np.float16))
    ids = np.arange(tasks, dtype=np.uint32)
    # At B=8 these expert runs (before shuffling) have sizes 1 through 7, then 4.
    uneven = np.repeat(np.arange(8), [1, 2, 3, 4, 5, 6, 7, 4])[:tasks]
    for assignment in (ids, rng.permutation(uneven)):
        experts = mx.array(assignment, dtype=mx.uint32)
        routes = omx._get_decode_routes_kernel(mx)(
            inputs=[experts, omx._get_u32_params(mx, tasks)],
            grid=(tasks, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(tasks,)], output_dtypes=[mx.uint32],
        )[0]
        for lhs, inline_bias in ((ids // 4, bias), (ids, None)):
            args = (mx, x, mx.array(lhs), experts)
            reference = omx._launch_omx_qmv_metal(*args, **common, bias=inline_bias)
            grouped = omx._launch_omx_qmv_metal(*args, **common, bias=inline_bias, decode_routes=routes)
            np.testing.assert_array_equal(np.asarray(grouped.view(mx.uint16)), np.asarray(reference.view(mx.uint16)))
        if batch <= 4:
            gu_args = (mx, x, mx.array(ids // 4), experts)
            gu_kwargs = {k: v for k, v in common.items() if k != "n_dim"}
            reference = omx._launch_omx_fused_gu_act_metal(
                *gu_args, **gu_kwargs, interm_dim=rows // 2, act="clamped_swiglu",
                gu_layout="split", swiglu_limit=7.0, swiglu_alpha=1.702, bias=bias,
            )
            grouped = omx._launch_grouped_decode(
                *gu_args, routes, common["xort_packed"], common["xort_meta"],
                bias, rows, width, (7.0, 1.702),
            )
            np.testing.assert_array_equal(np.asarray(grouped.view(mx.uint16)), np.asarray(reference.view(mx.uint16)))


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
def test_windowed_prefill_keeps_sparse_routes_and_reuses_dense_weights(monkeypatch):
    import mlx.core as mx

    rng = np.random.default_rng(907)
    width = 128
    up, up_meta = _make_random_xort_tensors(rng, 4, 2 * width, width)
    down, down_meta = _make_random_xort_tensors(rng, 4, width, width)
    weights = {
        "k_dim": width, "interm_dim": width, "L": 12,
        "gu_xort_packed": mx.array(up), "gu_xort_meta": mx.array(up_meta),
        "dn_xort_packed": mx.array(down), "dn_xort_meta": mx.array(down_meta),
    }
    # Expert 2 gets six assignments in the first window and twenty in the second.
    experts = mx.array([[0, 1]] * 26 + [[0, 2]] * 6 + [[0, 2]] * 20 + [[1, 3]] * 12)
    x = mx.array(rng.standard_normal((64, width)), dtype=mx.float16)
    decoded_experts = []
    sparse_assignments = []
    original_unpack = omx.dequantize_xor_trellis_metal
    original_qmv = omx._launch_omx_qmv_metal

    def unpack(packed, meta, **kwargs):
        active = kwargs.get("active_experts")
        decoded_experts.append(packed.shape[0] if active is None else active.size)
        return original_unpack(packed, meta, **kwargs)

    def qmv(mx, x, lhs, rhs, **kwargs):
        sparse_assignments.append(np.asarray(rhs).tolist())
        return original_qmv(mx, x, lhs, rhs, **kwargs)

    monkeypatch.setattr(omx, "dequantize_xor_trellis_metal", unpack)
    monkeypatch.setattr(omx, "_launch_omx_qmv_metal", qmv)
    reference = mx.concatenate([
        omx.moe_xort_mixed_switch_glu(x[start:start+32], experts[start:start+32], **weights)
        for start in (0, 32)
    ])
    mx.eval(reference)
    original_decoded = sum(decoded_experts)
    assert sparse_assignments == [[2] * 6] * 2
    decoded_experts.clear()
    sparse_assignments.clear()
    result = omx.moe_xort_mixed_switch_glu(x, experts, prefill_routing_window=32, **weights)
    mx.eval(result)
    assert sparse_assignments == [[2] * 6] * 2
    assert sum(decoded_experts) < original_decoded
    np.testing.assert_array_equal(np.asarray(result), np.asarray(reference))


@pytest.mark.skipif(not _gpu_available(), reason="requires Metal")
@pytest.mark.parametrize("width", [2880, 5760])
def test_four_token_prefill_matches_indexed_gemv_with_partial_groups(width):
    import mlx.core as mx

    if not omx.supports_windowed_xort_prefill(mx):
        pytest.skip("M4 Pro prefill dispatch")
    rng = np.random.default_rng(42)
    counts = np.array([8, 9, 10, 11])
    x = mx.array(rng.standard_normal((17, 2880), dtype=np.float32), dtype=mx.float16)
    w = mx.random.normal((counts.size, width, 2880), dtype=mx.float16)
    lhs = mx.array(rng.integers(0, len(x), size=int(counts.sum())), dtype=mx.uint32)
    rhs = mx.array(np.repeat(np.arange(counts.size), counts), dtype=mx.uint32)
    reference = mx.gather_mm(x[:, None, :], w.swapaxes(-1, -2), lhs_indices=lhs,
                             rhs_indices=rhs, sorted_indices=True).squeeze(1)
    actual = omx._four_token_prefill(mx, x, w, lhs, counts)
    np.testing.assert_array_equal(np.asarray(actual).view(np.uint16),
                                  np.asarray(reference).view(np.uint16))
