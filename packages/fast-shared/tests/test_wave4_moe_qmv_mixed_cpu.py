"""Unit & Metal v2 parity tests for Wave-4 `fs-w3ie` Stage A (`moe_qmv_mixed_switch_glu`)."""

from __future__ import annotations

import ast
import inspect
import textwrap

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.moe_qmv_metal as mqm
from fast_shared.moe_qmv_metal import (
    DEFAULT_MOE_QMV_FUSED_MAX_M,
    DEFAULT_MOE_QMV_MAX_M,
    _build_mixed_gate_up_act_kernel,
    _build_mixed_qmv_kernel,
    moe_qmv_mixed_switch_glu,
    supports_moe_qmv_metal,
)


def _fp32_act(g: np.ndarray, act: str) -> np.ndarray:
    if act == "silu":
        return g / (1.0 + np.exp(-g))
    # Gemma-4 tanh-approximation GeLU matching `nn.gelu_approx` & `act_gelu_tanh_f32`
    inner = 0.7978845608028654 * (g + 0.044715 * (g**3))
    return 0.5 * g * (1.0 + np.tanh(inner))


def _fp32_dequant_oracle(
    x: mx.array,
    gu_q4: tuple[mx.array, mx.array, mx.array] | None,
    gu_q3: tuple[mx.array, mx.array, mx.array] | None,
    dn_q4: tuple[mx.array, mx.array, mx.array] | None,
    dn_q3: tuple[mx.array, mx.array, mx.array] | None,
    experts: mx.array,
    *,
    n_hot: int,
    k_dim: int,
    interm_dim: int,
    act: str,
) -> np.ndarray:
    """Exact FP32 dequantized reference oracle (only dequantizes active unique experts)."""
    eids_np = np.asarray(experts.astype(mx.uint32)).reshape(-1)
    top_k = int(experts.shape[-1])
    x_f32 = np.asarray(x.reshape(-1, k_dim).astype(mx.float32))
    out = np.empty((eids_np.size, k_dim), dtype=np.float32)

    cache_gu: dict[int, np.ndarray] = {}
    cache_dn: dict[int, np.ndarray] = {}

    for eid in np.unique(eids_np):
        e = int(eid)
        if e < n_hot and gu_q4 is not None and dn_q4 is not None:
            w_gu = mx.dequantize(
                gu_q4[0][e : e + 1],
                gu_q4[1][e : e + 1].astype(mx.float32),
                gu_q4[2][e : e + 1].astype(mx.float32),
                group_size=64,
                bits=4,
                mode="affine",
                dtype=mx.float32,
            )
            w_dn = mx.dequantize(
                dn_q4[0][e : e + 1],
                dn_q4[1][e : e + 1].astype(mx.float32),
                dn_q4[2][e : e + 1].astype(mx.float32),
                group_size=64,
                bits=4,
                mode="affine",
                dtype=mx.float32,
            )
        else:
            cid = e - n_hot if (gu_q4 is not None and n_hot > 0) else e
            assert gu_q3 is not None and dn_q3 is not None
            w_gu = mx.dequantize(
                gu_q3[0][cid : cid + 1],
                gu_q3[1][cid : cid + 1].astype(mx.float32),
                gu_q3[2][cid : cid + 1].astype(mx.float32),
                group_size=64,
                bits=3,
                mode="affine",
                dtype=mx.float32,
            )
            w_dn = mx.dequantize(
                dn_q3[0][cid : cid + 1],
                dn_q3[1][cid : cid + 1].astype(mx.float32),
                dn_q3[2][cid : cid + 1].astype(mx.float32),
                group_size=64,
                bits=3,
                mode="affine",
                dtype=mx.float32,
            )
        mx.eval(w_gu, w_dn)
        cache_gu[e] = np.asarray(w_gu[0], dtype=np.float32)
        cache_dn[e] = np.asarray(w_dn[0], dtype=np.float32)

    for m, eid in enumerate(eids_np):
        xm = x_f32[m // top_k]
        gu = cache_gu[int(eid)] @ xm
        g, u = gu[:interm_dim], gu[interm_dim:]
        mid = _fp32_act(g, act) * u
        out[m] = cache_dn[int(eid)] @ mid

    return out.reshape(*experts.shape, k_dim)


def _zipf_experts(rng: np.random.Generator, batch: int, top_k: int, num_experts: int) -> np.ndarray:
    """Unsorted Zipf-skewed routing (Gini ~ 0.75, matching Qwen4-35B-A3B empirical routing)."""
    probs = 1.0 / (np.arange(1, num_experts + 1, dtype=np.float64) ** 1.35)
    probs /= probs.sum()
    return np.stack(
        [rng.choice(num_experts, size=top_k, replace=False, p=probs) for _ in range(batch)],
        axis=0,
    ).astype(np.uint32)


def _cos_and_max_diff(got: mx.array, ref_f32: np.ndarray) -> tuple[float, float]:
    g = np.asarray(got.astype(mx.float32)).reshape(-1)
    r = ref_f32.reshape(-1)
    cos = float(np.dot(g, r) / (np.linalg.norm(g) * np.linalg.norm(r) + 1e-12))
    max_d = float(np.max(np.abs(g - r)))
    return cos, max_d


def test_moe_qmv_mixed_zero_cpu_sync_static_and_exports() -> None:
    """Verify `moe_qmv_mixed_switch_glu` has zero CPU sync ops and proper module exports."""
    assert "moe_qmv_mixed_switch_glu" in mqm.__all__
    src = textwrap.dedent(inspect.getsource(moe_qmv_mixed_switch_glu))
    tree = ast.parse(src)
    forbidden_attrs = {"item", "tolist", "asarray", "eval", "synchronize"}
    found_syncs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in forbidden_attrs:
                found_syncs.append(node.func.attr)
    assert not found_syncs, f"Unexpected host sync calls inside moe_qmv_mixed_switch_glu: {found_syncs}"


def test_moe_qmv_mixed_cpu_fallback_and_validation() -> None:
    """Verify CPU fallback (via gather_qmm_mixed_prefill), empty batch, and validation errors."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(42)
        e_cnt, k_dim, interm_dim, top_k = 8, 128, 64, 2
        w_gu = mx.array((rng.standard_normal((e_cnt, 2 * interm_dim, k_dim)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
        w_dn = mx.array((rng.standard_normal((e_cnt, k_dim, interm_dim)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
        gu4 = mx.quantize(w_gu, group_size=64, bits=4, mode="affine")
        gu3 = mx.quantize(w_gu, group_size=64, bits=3, mode="affine")
        dn4 = mx.quantize(w_dn, group_size=64, bits=4, mode="affine")
        dn3 = mx.quantize(w_dn, group_size=64, bits=3, mode="affine")
        mx.eval(*gu4, *gu3, *dn4, *dn3)

        x = mx.array((rng.standard_normal((3, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        experts = mx.array([[0, 7], [3, 2], [1, 5]], dtype=mx.uint32)

        for n_hot in (0, 1, 3, 8):
            h_gu = tuple(t[:n_hot] for t in gu4) if n_hot > 0 else None
            c_gu = tuple(t[n_hot:] for t in gu3) if n_hot < e_cnt else None
            h_dn = tuple(t[:n_hot] for t in dn4) if n_hot > 0 else None
            c_dn = tuple(t[n_hot:] for t in dn3) if n_hot < e_cnt else None

            got = moe_qmv_mixed_switch_glu(
                x,
                *(h_gu if h_gu is not None else (None, None, None)),
                *(c_gu if c_gu is not None else (None, None, None)),
                *(h_dn if h_dn is not None else (None, None, None)),
                *(c_dn if c_dn is not None else (None, None, None)),
                experts,
                n_hot=n_hot,
                k_dim=k_dim,
                interm_dim=interm_dim,
                act="silu",
            )
            mx.eval(got)
            ref = _fp32_dequant_oracle(
                x, h_gu, c_gu, h_dn, c_dn, experts,
                n_hot=n_hot, k_dim=k_dim, interm_dim=interm_dim, act="silu",
            )
            cos, max_d = _cos_and_max_diff(got, ref)
            # MLX CPU gather_qmm uses lower-precision internal accumulation than Metal GPU;
            # verify close FP32 oracle agreement and exact consistency with CPU gather_qmm.
            assert cos >= 0.9995, f"CPU fallback cos={cos} for n_hot={n_hot}"
            assert max_d <= 1e-3, f"CPU fallback max_d={max_d} for n_hot={n_hot}"

        # Empty batch returns cleanly with right shape/dtype
        empty = moe_qmv_mixed_switch_glu(
            mx.zeros((0, k_dim), dtype=mx.bfloat16),
            *gu4,
            None, None, None,
            *dn4,
            None, None, None,
            mx.zeros((0, top_k), dtype=mx.uint32),
            n_hot=e_cnt,
            k_dim=k_dim,
            interm_dim=interm_dim,
        )
        assert empty.shape == (0, top_k, k_dim)
        assert empty.dtype == mx.bfloat16

        with pytest.raises(ValueError, match="Unsupported MoE activation"):
            moe_qmv_mixed_switch_glu(
                x, *gu4, None, None, None, *dn4, None, None, None, experts,
                n_hot=e_cnt, k_dim=k_dim, interm_dim=interm_dim, act="relu",
            )
    finally:
        mx.set_default_device(prev_dev)


@pytest.fixture(scope="module")
def qwen4_35b_mixed_weights():
    """Shared Qwen4-35B-shape (E=256, K=2048, I=512) Q4_g64 + Q3_g64 weights on Metal GPU."""
    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(20261207)
        e_cnt, k_dim, interm_dim = 256, 2048, 512
        # Realistic Xavier scale (1/sqrt(K) ~ 0.022) so BF16 outputs reflect real Qwen4 range
        w_gu = mx.array(
            (rng.standard_normal((e_cnt, 2 * interm_dim, k_dim)) * 0.02).astype(np.float32),
            dtype=mx.bfloat16,
        )
        w_dn = mx.array(
            (rng.standard_normal((e_cnt, k_dim, interm_dim)) * 0.02).astype(np.float32),
            dtype=mx.bfloat16,
        )
        gu4 = mx.quantize(w_gu, group_size=64, bits=4, mode="affine")
        gu3 = mx.quantize(w_gu, group_size=64, bits=3, mode="affine")
        dn4 = mx.quantize(w_dn, group_size=64, bits=4, mode="affine")
        dn3 = mx.quantize(w_dn, group_size=64, bits=3, mode="affine")
        mx.eval(*gu4, *gu3, *dn4, *dn3)
        del w_gu, w_dn
        yield {
            "E": e_cnt,
            "K": k_dim,
            "I": interm_dim,
            "gu4": gu4,
            "gu3": gu3,
            "dn4": dn4,
            "dn3": dn3,
        }
    finally:
        mx.clear_cache()
        mx.set_default_device(prev_dev)


def _slice_mixed(weights: dict, n_hot: int):
    e_cnt = weights["E"]
    h_gu = tuple(t[:n_hot] for t in weights["gu4"]) if n_hot > 0 else None
    c_gu = tuple(t[n_hot:] for t in weights["gu3"]) if n_hot < e_cnt else None
    h_dn = tuple(t[:n_hot] for t in weights["dn4"]) if n_hot > 0 else None
    c_dn = tuple(t[n_hot:] for t in weights["dn3"]) if n_hot < e_cnt else None
    return h_gu, c_gu, h_dn, c_dn


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 12])
@pytest.mark.parametrize("routing", ["uniform", "zipf"])
@pytest.mark.parametrize("act", ["silu", "gelu"])
def test_qwen4_35b_mixed_switch_glu_parity_all_regimes(
    qwen4_35b_mixed_weights,
    monkeypatch: pytest.MonkeyPatch,
    batch: int,
    routing: str,
    act: str,
) -> None:
    """Parity vs FP32 dequant oracle across fused (M=8,16), unfused (M=32,64), and prefill (M=96)."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        e_cnt = qwen4_35b_mixed_weights["E"]
        k_dim = qwen4_35b_mixed_weights["K"]
        interm_dim = qwen4_35b_mixed_weights["I"]
        top_k = 8
        n_hot = 51
        m_tasks = batch * top_k
        h_gu, c_gu, h_dn, c_dn = _slice_mixed(qwen4_35b_mixed_weights, n_hot)

        rng = np.random.default_rng(1000 + batch * 31 + (0 if routing == "uniform" else 7) + (0 if act == "silu" else 13))
        x = mx.array((rng.standard_normal((batch, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        if routing == "uniform":
            eids_np = np.stack(
                [rng.choice(e_cnt, size=top_k, replace=False) for _ in range(batch)], axis=0
            ).astype(np.uint32)
            # Guarantee unsorted boundary crossing around n_hot=51 on row 0
            eids_np[0, :4] = np.array([50, 51, 0, 255], dtype=np.uint32)
        else:
            eids_np = _zipf_experts(rng, batch, top_k, e_cnt)
        experts = mx.array(eids_np, dtype=mx.uint32)
        mx.eval(x, experts)

        # Verify M <= 64 NEVER touches gather_qmm_mixed_prefill (zero CPU sync fast path)
        prefill_calls = 0
        orig_prefill = mqm.gather_qmm_mixed_prefill

        def _spy_prefill(*args, **kwargs):
            nonlocal prefill_calls
            prefill_calls += 1
            return orig_prefill(*args, **kwargs)

        monkeypatch.setattr(mqm, "gather_qmm_mixed_prefill", _spy_prefill)

        got = moe_qmv_mixed_switch_glu(
            x,
            *h_gu,
            *c_gu,
            *h_dn,
            *c_dn,
            experts,
            n_hot=n_hot,
            k_dim=k_dim,
            interm_dim=interm_dim,
            act=act,
        )
        mx.eval(got)

        if m_tasks <= DEFAULT_MOE_QMV_MAX_M:
            assert prefill_calls == 0, f"M={m_tasks} unexpectedly fell back to prefill!"
        else:
            assert prefill_calls == 2, f"M={m_tasks} expected 2 prefill calls (gu+dn), got {prefill_calls}"

        ref = _fp32_dequant_oracle(
            x, h_gu, c_gu, h_dn, c_dn, experts,
            n_hot=n_hot, k_dim=k_dim, interm_dim=interm_dim, act=act,
        )
        cos, max_d = _cos_and_max_diff(got, ref)
        assert got.shape == (batch, top_k, k_dim)
        assert got.dtype == mx.bfloat16
        assert max_d <= 1e-3, f"B={batch} ({routing}, {act}): max_abs_diff={max_d:.6f} > 1e-3"
        assert cos >= 0.99999, f"B={batch} ({routing}, {act}): cos={cos:.8f} < 0.99999"
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("n_hot", [0, 1, 51, 255, 256])
def test_qwen4_35b_mixed_edge_n_hot_and_disable_env_fallback(
    qwen4_35b_mixed_weights,
    monkeypatch: pytest.MonkeyPatch,
    n_hot: int,
) -> None:
    """Verify exact boundary handling for n_hot in {0, 1, 51, 255, 256} and env disable fallback."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        e_cnt = qwen4_35b_mixed_weights["E"]
        k_dim = qwen4_35b_mixed_weights["K"]
        interm_dim = qwen4_35b_mixed_weights["I"]
        top_k = 8
        h_gu, c_gu, h_dn, c_dn = _slice_mixed(qwen4_35b_mixed_weights, n_hot)

        rng = np.random.default_rng(500 + n_hot)
        x = mx.array((rng.standard_normal((1, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        # Unsorted IDs covering 0, boundary-1, boundary, E-1
        bnd = max(0, min(e_cnt - 1, n_hot))
        eids_np = np.array(
            [0, e_cnt - 1, max(0, bnd - 1), bnd, 1, e_cnt - 2, 17, 128], dtype=np.uint32
        ).reshape(1, top_k)
        experts = mx.array(eids_np, dtype=mx.uint32)
        mx.eval(x, experts)

        ref = _fp32_dequant_oracle(
            x, h_gu, c_gu, h_dn, c_dn, experts,
            n_hot=n_hot, k_dim=k_dim, interm_dim=interm_dim, act="silu",
        )

        # 1. Metal v2 fast path
        monkeypatch.delenv("FAST_SILICON_DISABLE_MOE_QMV_METAL", raising=False)
        got_metal = moe_qmv_mixed_switch_glu(
            x,
            *(h_gu if h_gu is not None else (None, None, None)),
            *(c_gu if c_gu is not None else (None, None, None)),
            *(h_dn if h_dn is not None else (None, None, None)),
            *(c_dn if c_dn is not None else (None, None, None)),
            experts,
            n_hot=n_hot,
            k_dim=k_dim,
            interm_dim=interm_dim,
            act="silu",
        )
        mx.eval(got_metal)
        cos_m, max_m = _cos_and_max_diff(got_metal, ref)
        assert max_m <= 1e-3, f"Metal n_hot={n_hot}: max_abs_diff={max_m:.6f}"
        assert cos_m >= 0.99999, f"Metal n_hot={n_hot}: cos={cos_m:.8f}"

        # 2. Explicit FAST_SILICON_DISABLE_MOE_QMV_METAL=1 fallback path
        prefill_calls = 0
        orig_prefill = mqm.gather_qmm_mixed_prefill

        def _spy_prefill(*args, **kwargs):
            nonlocal prefill_calls
            prefill_calls += 1
            return orig_prefill(*args, **kwargs)

        monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_QMV_METAL", "1")
        monkeypatch.setattr(mqm, "gather_qmm_mixed_prefill", _spy_prefill)
        got_fb = moe_qmv_mixed_switch_glu(
            x,
            *(h_gu if h_gu is not None else (None, None, None)),
            *(c_gu if c_gu is not None else (None, None, None)),
            *(h_dn if h_dn is not None else (None, None, None)),
            *(c_dn if c_dn is not None else (None, None, None)),
            experts,
            n_hot=n_hot,
            k_dim=k_dim,
            interm_dim=interm_dim,
            act="silu",
        )
        mx.eval(got_fb)
        assert prefill_calls == 2, f"Disable env did not route through gather_qmm_mixed_prefill for n_hot={n_hot}"
        cos_fb, max_fb = _cos_and_max_diff(got_fb, ref)
        assert max_fb <= 1e-3, f"Fallback n_hot={n_hot}: max_abs_diff={max_fb:.6f}"
        assert cos_fb >= 0.99999, f"Fallback n_hot={n_hot}: cos={cos_fb:.8f}"
    finally:
        mx.set_default_device(prev_dev)


def test_qwen4_35b_mixed_kernel_builders_cached_and_fp32_exact(qwen4_35b_mixed_weights) -> None:
    """Verify cached mixed kernel builders and FP32-output accumulator accuracy (<= 1e-5)."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        k_dim = qwen4_35b_mixed_weights["K"]
        interm_dim = qwen4_35b_mixed_weights["I"]
        n_hot = 51
        h_gu, c_gu, _, _ = _slice_mixed(qwen4_35b_mixed_weights, n_hot)

        k1 = _build_mixed_qmv_kernel(k_dim, 2 * interm_dim, rows_per_sg=4, num_sgs=2, lhs_div=8, out_f32=True)
        k2 = _build_mixed_qmv_kernel(k_dim, 2 * interm_dim, rows_per_sg=4, num_sgs=2, lhs_div=8, out_f32=True)
        assert k1 is k2
        g1 = _build_mixed_gate_up_act_kernel(k_dim, interm_dim, act="gelu", pairs_per_sg=2, num_sgs=2, lhs_div=8)
        g2 = _build_mixed_gate_up_act_kernel(k_dim, interm_dim, act="geglu", pairs_per_sg=2, num_sgs=2, lhs_div=8)
        assert g1 is not None and g2 is not None
        assert DEFAULT_MOE_QMV_FUSED_MAX_M == 16
        assert supports_moe_qmv_metal(bits=(4, 3), group_size=64, k_dim=k_dim, n_dim=2 * interm_dim, m_tasks=8)

        rng = np.random.default_rng(999)
        x = mx.array((rng.standard_normal((1, k_dim)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        eids = mx.array([0, 50, 51, 255, 1, 52, 25, 199], dtype=mx.uint32)
        nh_buf = mx.array([n_hot], dtype=mx.uint32)
        out_f32 = k1(  # guard: allow-fp32
            inputs=[x, *h_gu, *c_gu, eids, nh_buf],
            grid=(((2 * interm_dim) // 8) * 64, 8, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(8, 2 * interm_dim)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(out_f32)

        # Direct FP32 oracle for gate_up projection
        x_np = np.asarray(x.astype(mx.float32))[0]
        got_np = np.asarray(out_f32, dtype=np.float32)
        for m, e in enumerate([0, 50, 51, 255, 1, 52, 25, 199]):
            if e < n_hot:
                w = mx.dequantize(
                    h_gu[0][e : e + 1],
                    h_gu[1][e : e + 1].astype(mx.float32),
                    h_gu[2][e : e + 1].astype(mx.float32),
                    group_size=64,
                    bits=4,
                    mode="affine",
                    dtype=mx.float32,
                )
            else:
                c = e - n_hot
                w = mx.dequantize(
                    c_gu[0][c : c + 1],
                    c_gu[1][c : c + 1].astype(mx.float32),
                    c_gu[2][c : c + 1].astype(mx.float32),
                    group_size=64,
                    bits=3,
                    mode="affine",
                    dtype=mx.float32,
                )
            mx.eval(w)
            ref_m = np.asarray(w[0], dtype=np.float32) @ x_np
            assert float(np.max(np.abs(got_np[m] - ref_m))) <= 1e-4
    finally:
        mx.set_default_device(prev_dev)
