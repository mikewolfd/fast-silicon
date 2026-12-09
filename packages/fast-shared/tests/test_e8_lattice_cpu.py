"""Unit tests for Conway-Sloane algebraic E8 lattice quantization, Metal/NAX MoE kernels & adapters."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.e8_lattice as e8_lattice_mod
from fast_shared.e8_lattice import (
    DEFAULT_E8_CL1152_MIN_K,
    DEFAULT_E8_FUSED_SWIGLU_MIN_ROWS,
    E8_CL1152_WORDS_PER_TILE,
    E8_DIM,
    E8_GROUP_SIZE,
    E8ExpertProjection,
    FastE8SwitchGLUAdapter,
    _select_k_lanes,
    dequantize_e8_2b_cl1152_np,
    dequantize_e8_np,
    discover_e8_layer_files,
    e8_build_sorted_tiles,
    e8_roots_240,
    fused_swiglu_fwht64,
    fwht64_metal,
    gather_qmm_e8,
    gather_qmm_e8_cl1152,
    gather_qmm_e8_cl1152_grouped,
    gather_qmm_e8_grouped,
    load_e8_layer_tensors,
    load_e8_switch_glu_adapter,
    nearest_e8,
    nearest_e8_bounded,
    pack_e8_2b_cl1152,
    pack_e8_2b_cl1152_mx,
    pack_e8_codes,
    quantize_e8_block,
    quantize_e8_layer_weights,
    resolve_e8_grouped_backend,
    unpack_e8_2b_cl1152,
    unpack_e8_2b_cl1152_mx,
    unpack_e8_codes,
)
from fast_shared.gdn_kernels import fused_swiglu
from fast_shared.hw_check import supports_apple10_nax, supports_metal4_bf16


def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    sig = float(np.mean(ref.astype(np.float64) ** 2))
    err = float(np.mean((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    return 10.0 * math.log10(sig / max(err, 1e-30))


def _min_row_cos(a: np.ndarray, b: np.ndarray) -> float:
    a2 = a.reshape(-1, a.shape[-1]).astype(np.float64)
    b2 = b.reshape(-1, b.shape[-1]).astype(np.float64)
    num = np.sum(a2 * b2, axis=-1)
    den = np.linalg.norm(a2, axis=-1) * np.linalg.norm(b2, axis=-1) + 1e-12
    return float(np.min(num / den))


def _bf16_u16(arr: mx.array) -> np.ndarray:
    arr_bf = arr.astype(mx.bfloat16)
    mx.eval(arr_bf)
    return np.asarray(arr_bf.view(mx.uint16))


def _cpu_only_requested() -> bool:
    return (
        os.environ.get("FAST_SILICON_CPU_ONLY") == "1"
        or os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu"
    )


def _has_metal() -> bool:
    if _cpu_only_requested():
        return False
    return mx.metal.is_available()


@pytest.fixture(autouse=True)
def _honor_cpu_only_env():
    """Force mx.cpu for every test when FAST_SILICON_CPU_ONLY=1 or MLX_DEFAULT_DEVICE=cpu."""
    if _cpu_only_requested():
        prev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            yield
        finally:
            mx.set_default_device(prev)
    else:
        yield


# ---------------------------------------------------------------------------
# 1. Lazy Zero-MLX Import Isolation
# ---------------------------------------------------------------------------


def test_fast_shared_lazy_e8_export_does_not_import_mlx() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "packages" / "fast-shared" / "src")
    code = (
        "import sys, fast_shared\n"
        "assert 'mlx' not in sys.modules, f'unexpected mlx: {list(sys.modules)}'\n"
        "assert 'mlx.core' not in sys.modules\n"
        "assert 'gather_qmm_e8_grouped' in fast_shared.__all__\n"
        "assert 'FastE8SwitchGLUAdapter' in fast_shared.__all__\n"
        "fn = fast_shared.gather_qmm_e8_grouped\n"
        "from fast_shared.e8_lattice import gather_qmm_e8_grouped\n"
        "assert fn is gather_qmm_e8_grouped\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


# ---------------------------------------------------------------------------
# 2. Conway-Sloane E8 Exactness, Packing Bijection & Gaussian SQNR
# ---------------------------------------------------------------------------


def test_conway_sloane_nearest_e8_240_roots_and_pack_bijection() -> None:
    rng = np.random.default_rng(20261206)
    roots = e8_roots_240()
    assert roots.shape == (240, E8_DIM)
    assert np.allclose(np.sum(roots * roots, axis=-1), 2.0, atol=1e-12)

    vecs = rng.standard_normal((2048, E8_DIM)) * 2.5
    y_e8, coset = nearest_e8(vecs)
    z_int = y_e8 - 0.5 * coset[:, None]
    assert float(np.max(np.abs(z_int - np.rint(z_int)))) < 1e-12
    assert int(np.sum((np.sum(np.rint(z_int).astype(np.int64), axis=-1) & 1) != 0)) == 0
    residuals = vecs - y_e8
    assert float(np.max(residuals @ roots.T)) <= 1.0 + 1e-9
    assert float(np.max(np.linalg.norm(residuals, axis=-1))) <= 1.0 + 1e-9

    x_dot = rng.standard_normal((512, E8_DIM))
    for bits in (2, 3):
        for symmetric in (False, True):
            y_b, u_b, c_b = nearest_e8_bounded(vecs[:512], bits=bits, symmetric=symmetric)
            packed = pack_e8_codes(
                u_b.reshape(1, 1, 512, E8_DIM), c_b.reshape(1, 1, 512), bits=bits
            )
            u_rt, c_rt = unpack_e8_codes(packed, bits=bits)
            assert np.array_equal(u_rt.reshape(512, E8_DIM), u_b)
            assert np.array_equal(c_rt.reshape(512), c_b)

            half_m = float(1 << (bits - 1))
            center = 0.25 if symmetric else 0.0
            dot_direct = np.sum(y_b * x_dot, axis=-1)
            dot_decomp = np.sum((u_b - half_m) * x_dot, axis=-1) + (
                center + 0.5 * c_b
            ) * np.sum(x_dot, axis=-1)
            assert float(np.max(np.abs(dot_direct - dot_decomp))) < 1e-12


def test_e8_gaussian_sqnr_and_gpu_quantizer_parity() -> None:
    rng = np.random.default_rng(101)
    w_gauss = rng.standard_normal((4, 32, 256)).astype(np.float32)

    codes_2b, scales_2b = quantize_e8_block(w_gauss, bits=2, symmetric=True)
    mx.eval(codes_2b, scales_2b)
    deq_2b = dequantize_e8_np(np.asarray(codes_2b), np.asarray(scales_2b), bits=2, symmetric=True)
    assert _sqnr_db(w_gauss, deq_2b) >= 10.0

    codes_3b, scales_3b = quantize_e8_block(w_gauss, bits=3, symmetric=True)
    mx.eval(codes_3b, scales_3b)
    deq_3b = dequantize_e8_np(np.asarray(codes_3b), np.asarray(scales_3b), bits=3, symmetric=True)
    sqnr_3b = _sqnr_db(w_gauss, deq_3b)
    assert sqnr_3b >= 15.0

    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.gpu if _has_metal() else mx.cpu)
        codes_gpu, scales_gpu, stats = quantize_e8_layer_weights(
            mx.array(w_gauss, dtype=mx.float32),
            bits=3,
            apply_fwht=False,
            symmetric=True,
            chunk_experts=2,
            return_stats=True,
        )
        mx.eval(codes_gpu, scales_gpu)
        assert stats.sqnr_db >= 15.0
        assert abs(stats.sqnr_db - sqnr_3b) < 0.05
        deq_gpu = dequantize_e8_np(
            np.asarray(codes_gpu), np.asarray(scales_gpu), bits=3, symmetric=True
        )
        assert _min_row_cos(deq_3b, deq_gpu) >= 0.9999
        assert _min_row_cos(w_gauss, deq_gpu) >= 0.97

        codes_rot, scales_rot, rot_stats = quantize_e8_layer_weights(
            mx.array(w_gauss, dtype=mx.bfloat16),
            bits=3,
            apply_fwht=True,
            symmetric=True,
            chunk_experts=2,
            return_stats=True,
        )
        mx.eval(codes_rot, scales_rot)
        assert codes_rot.shape == (4, 32, (256 * 3) // 32)
        assert scales_rot.shape == (4, 32, 256 // E8_GROUP_SIZE)
        assert rot_stats.sqnr_db >= 15.0
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 3. FWHT64 & `gather_qmm_e8` Decode Kernel Parity (GPU + CPU fallback)
# ---------------------------------------------------------------------------


def test_fwht64_involution_gpu_and_cpu() -> None:
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((5, 256)).astype(np.float32)

    prev_dev = mx.default_device()
    try:
        for dev in ([mx.cpu, mx.gpu] if _has_metal() else [mx.cpu]):
            mx.set_default_device(dev)
            x_f32 = mx.array(x_np, dtype=mx.float32)
            y = fwht64_metal(x_f32)
            rt = fwht64_metal(y)
            mx.eval(y, rt)
            assert float(np.max(np.abs(np.asarray(rt) - x_np))) < 1e-5
            assert float(np.max(np.abs(np.sum(np.asarray(y) ** 2, axis=-1) - np.sum(x_np ** 2, axis=-1)))) < 1e-3

            x_bf = mx.array(x_np, dtype=mx.bfloat16)
            y_bf = fwht64_metal(x_bf)
            mx.eval(y_bf)
            assert y_bf.dtype == mx.bfloat16
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("symmetric", [True, False])
def test_gather_qmm_e8_vs_fp32_reference(bits: int, symmetric: bool) -> None:
    rng = np.random.default_rng(100 + bits * 10 + int(symmetric))
    cases = [
        (8, 64, 512, 1, 4, mx.bfloat16),
        (8, 40, 128, 2, 4, mx.float16),
        (8, 64, 64, 1, 4, mx.float32),
    ]
    prev_dev = mx.default_device()
    try:
        devices = [mx.gpu, mx.cpu] if _has_metal() else [mx.cpu]
        for dev in devices:
            mx.set_default_device(dev)
            sub_cases = cases if dev == mx.gpu else cases[:1]
            for e_dim, n_dim, k_dim, b_dim, top_k, dtype in sub_cases:
                w_np = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.1).astype(np.float32)
                x_np = (rng.standard_normal((b_dim, k_dim)) * 0.25).astype(np.float32)
                x_mx = mx.array(x_np, dtype=dtype)
                x_ref = np.asarray(x_mx.astype(mx.float32))

                fast_grid = (1.0,) if bits == 2 else (1.75,)
                codes_mx, scales_mx = quantize_e8_block(
                    w_np, bits=bits, symmetric=symmetric, alpha_grid=fast_grid
                )
                rhs_np = np.stack(
                    [rng.choice(e_dim, size=top_k, replace=False) for _ in range(b_dim)], axis=0
                ).astype(np.uint32)
                rhs_mx = mx.array(rhs_np)
                mx.eval(codes_mx, scales_mx, x_mx, rhs_mx)

                y_mx = gather_qmm_e8(
                    x_mx, codes_mx, scales_mx, rhs_mx, bits=bits, symmetric=symmetric
                )
                mx.eval(y_mx)
                assert y_mx.dtype == dtype
                assert y_mx.shape == (b_dim, top_k, n_dim)

                w_deq = dequantize_e8_np(
                    np.asarray(codes_mx), np.asarray(scales_mx), bits=bits, symmetric=symmetric
                )
                y_exp = np.zeros((b_dim, top_k, n_dim), dtype=np.float32)
                for b in range(b_dim):
                    for t in range(top_k):
                        y_exp[b, t] = x_ref[b] @ w_deq[int(rhs_np[b, t])].T

                y_exp_cast = np.asarray(mx.array(y_exp, dtype=dtype).astype(mx.float32))
                y_got = np.asarray(y_mx.astype(mx.float32))
                max_abs = float(np.max(np.abs(y_got - y_exp_cast)))
                tol = 1e-2 if dtype == mx.bfloat16 else 2e-3
                assert max_abs <= tol, f"dev={dev} bits={bits} sym={symmetric} dtype={dtype} max_abs={max_abs}"
                assert _min_row_cos(y_got, y_exp) >= 0.9999
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 4. Grouped Kernel (`nax`, `simdgroup`, `sparse`) & All Edge Tile Sizes
# ---------------------------------------------------------------------------


def test_gather_qmm_e8_grouped_backends_and_edge_tile_sizes() -> None:
    if not _has_metal():
        pytest.skip("Metal GPU required for NAX / simdgroup / sparse grouped kernels")

    rng = np.random.default_rng(2026)
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        backends = ["simdgroup"]
        if supports_apple10_nax() and supports_metal4_bf16():
            backends.append("nax")

        # Test all required edge tile sizes (1, 7, 16, 17, 32, 33, 64) in one single
        # multi-expert batch so every partial & boundary tile path is exercised!
        edge_counts = (1, 7, 16, 17, 32, 33, 64)
        e_dim = len(edge_counts)
        m_tasks = sum(edge_counts)
        rhs_list: list[int] = []
        for e_id, cnt in enumerate(edge_counts):
            rhs_list.extend([e_id] * cnt)
        rhs_sorted = mx.array(rhs_list, dtype=mx.uint32)

        # Verify tile builder covers every task cleanly without overlap or drop.
        for bt in (4, 16, 32, 64):
            meta, tcnt, max_t = e8_build_sorted_tiles(rhs_sorted, num_experts=e_dim, b_tile=bt)
            mx.eval(meta, tcnt)
            n_t = int(tcnt.item())
            assert n_t <= max_t
            rows = np.asarray(meta[:n_t])
            assert int(np.sum(rows[:, 2])) == m_tasks

        shapes = [
            ("gate_up_bf16", 128, 256, mx.bfloat16, 3, True),
            ("down_bf16", 256, 128, mx.bfloat16, 3, False),
            ("tail_n_fp16", 40, 128, mx.float16, 3, True),
            ("bits2_bf16", 128, 128, mx.bfloat16, 2, True),
        ]

        for label, n_dim, k_dim, dtype, bits, use_lhs in shapes:
            w_np = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.1).astype(np.float32)
            codes, scales = quantize_e8_block(
                w_np, bits=bits, symmetric=True, alpha_grid=(1.0 if bits == 2 else 1.75,)
            )
            m_x = 48 if use_lhs else m_tasks
            x_mx = mx.array((rng.standard_normal((m_x, k_dim)) * 0.25).astype(np.float32), dtype=dtype)
            lhs_mx = (
                mx.array(rng.integers(0, m_x, size=m_tasks, dtype=np.uint32))
                if use_lhs
                else None
            )
            mx.eval(codes, scales, x_mx)

            y_ref_mx = gather_qmm_e8(
                x_mx, codes, scales, rhs_sorted, bits=bits, symmetric=True, lhs_indices=lhs_mx
            )
            mx.eval(y_ref_mx)
            y_ref = np.asarray(y_ref_mx.astype(mx.float32))

            # Sparse B_tile=4 path
            y_sp = gather_qmm_e8_grouped(
                x_mx, codes, scales, lhs_mx, rhs_sorted, bits=bits, symmetric=True, b_tile=4
            )
            mx.eval(y_sp)
            assert _min_row_cos(np.asarray(y_sp.astype(mx.float32)), y_ref) >= 0.9999
            # Verify t_len == 1 singleton expert (expert 0, row 0) is 0.0 ULP identical!
            if dtype == mx.bfloat16:
                assert np.array_equal(_bf16_u16(y_sp[:1]), _bf16_u16(y_ref_mx[:1]))

            # MMA backends (`simdgroup` and `nax`) across BM=16 and BM=32 (and BM=64 for NAX)
            for backend in backends:
                tile_list = (16, 32, 64) if backend == "nax" else (16, 32)
                for bt in tile_list:
                    y_grp = gather_qmm_e8_grouped(
                        x_mx,
                        codes,
                        scales,
                        lhs_mx,
                        rhs_sorted,
                        bits=bits,
                        symmetric=True,
                        b_tile=bt,
                        backend=backend,
                    )
                    mx.eval(y_grp)
                    assert y_grp.dtype == dtype
                    assert y_grp.shape == (m_tasks, n_dim)
                    cos = _min_row_cos(np.asarray(y_grp.astype(mx.float32)), y_ref)
                    assert cos >= 0.9999, f"{label} backend={backend} bt={bt} min_cos={cos}"

        # Unsorted 2D rhs_indices (`sorted_indices=False`) + `lhs_indices=None`
        b_uns = 6
        top_k = 4
        rhs_uns = mx.array(
            np.stack([rng.choice(e_dim, size=top_k, replace=False) for _ in range(b_uns)], axis=0),
            dtype=mx.uint32,
        )
        x_uns = mx.array((rng.standard_normal((b_uns, 128)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        w_uns = (rng.standard_normal((e_dim, 64, 128)) * 0.1).astype(np.float32)
        c_uns, s_uns = quantize_e8_block(w_uns, bits=3, symmetric=True, alpha_grid=(1.75,))
        y_u_ref = gather_qmm_e8(x_uns, c_uns, s_uns, rhs_uns, bits=3, symmetric=True)
        y_u_grp = gather_qmm_e8_grouped(
            x_uns, c_uns, s_uns, None, rhs_uns, bits=3, symmetric=True, sorted_indices=False
        )
        mx.eval(y_u_ref, y_u_grp)
        assert y_u_grp.shape == (b_uns, top_k, 64)
        assert _min_row_cos(
            np.asarray(y_u_grp.astype(mx.float32)), np.asarray(y_u_ref.astype(mx.float32))
        ) >= 0.9999

        assert resolve_e8_grouped_backend("simdgroup", mx.bfloat16) == "simdgroup"
        with pytest.raises(ValueError, match="Unsupported backend"):
            resolve_e8_grouped_backend("invalid", mx.bfloat16)
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 5. `fused_swiglu_fwht64` Parity & `FastE8SwitchGLUAdapter` M < 256 Gating
# ---------------------------------------------------------------------------


def test_fused_swiglu_fwht64_and_adapter_256_row_gating() -> None:
    rng = np.random.default_rng(77)
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu if _has_metal() else mx.cpu)
    try:
        # 1-arg and 2-arg parity vs FP32 reference across BF16/FP16/FP32
        for dtype in (mx.bfloat16, mx.float16, mx.float32):
            gu_np = (rng.standard_normal((24, 256)) * 0.5).astype(np.float32)
            gu_mx = mx.array(gu_np, dtype=dtype)
            g_mx, u_mx = mx.split(gu_mx, 2, axis=-1)

            y_1arg = fused_swiglu_fwht64(gu_mx)
            y_2arg = fused_swiglu_fwht64(g_mx, u_mx)
            mx.eval(y_1arg, y_2arg)
            assert y_1arg.shape == (24, 128)
            assert y_2arg.shape == (24, 128)
            assert np.array_equal(
                np.asarray(y_1arg.astype(mx.float32)), np.asarray(y_2arg.astype(mx.float32))
            )

            g32 = np.asarray(g_mx.astype(mx.float32))
            u32 = np.asarray(u_mx.astype(mx.float32))
            silu_u = (g32 / (1.0 + np.exp(-g32))) * u32
            ref_mx = fwht64_metal(mx.array(silu_u, dtype=mx.float32), out_dtype=dtype)
            mx.eval(ref_mx)
            tol = 1e-2 if dtype == mx.bfloat16 else 1e-3
            assert float(
                np.max(np.abs(np.asarray(y_1arg.astype(mx.float32)) - np.asarray(ref_mx.astype(mx.float32))))
            ) <= tol

        # Verify FastE8SwitchGLUAdapter default threshold == 256 and exact fallback below 256!
        e_dim, h_dim, i_dim, top_k = 8, 64, 64, 4
        w_gu = (rng.standard_normal((e_dim, 2 * i_dim, h_dim)) * 0.1).astype(np.float32)
        w_dn = (rng.standard_normal((e_dim, h_dim, i_dim)) * 0.1).astype(np.float32)
        gu_c, gu_s = quantize_e8_block(w_gu, bits=3, symmetric=True, alpha_grid=(1.75,))
        dn_c, dn_s = quantize_e8_block(w_dn, bits=3, symmetric=True, alpha_grid=(1.75,))
        mx.eval(gu_c, gu_s, dn_c, dn_s)

        fwht_calls = 0

        def counting_fwht(t: mx.array) -> mx.array:
            nonlocal fwht_calls
            fwht_calls += 1
            return fwht64_metal(t)

        adapter = FastE8SwitchGLUAdapter(
            E8ExpertProjection(gu_c, gu_s, bits=3, symmetric=True, backend="simdgroup"),
            E8ExpertProjection(dn_c, dn_s, bits=3, symmetric=True, backend="simdgroup"),
            fwht_fn=counting_fwht,
        )
        assert adapter.fused_swiglu_min_rows == DEFAULT_E8_FUSED_SWIGLU_MIN_ROWS == 256

        # Case A: M_rows = 4 * 4 = 16 (< 256): MUST match separate fused_swiglu + fwht64_metal with 0 uint16 diffs!
        x_dec = mx.array((rng.standard_normal((4, h_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        exp_dec = mx.array(
            np.stack([rng.choice(e_dim, size=top_k, replace=False) for _ in range(4)], axis=0),
            dtype=mx.uint32,
        )
        fwht_calls = 0
        y_dec = adapter(x_dec, exp_dec)
        mx.eval(y_dec)
        assert fwht_calls == 2, f"Expected 2 fwht calls when M_rows < 256, got {fwht_calls}"

        # Explicit separate reference matching Wave 7B decode path
        x_rot_ref = fwht64_metal(x_dec)
        gu_ref = gather_qmm_e8(x_rot_ref, gu_c, gu_s, exp_dec, bits=3, symmetric=True)
        g_r, u_r = mx.split(gu_ref, 2, axis=-1)
        h_rot_ref = fwht64_metal(fused_swiglu(g_r, u_r)).reshape(-1, i_dim)
        y_dec_ref = gather_qmm_e8(
            h_rot_ref, dn_c, dn_s, exp_dec.reshape(-1), bits=3, symmetric=True
        ).reshape(4, top_k, h_dim)
        mx.eval(y_dec_ref)
        assert np.array_equal(_bf16_u16(y_dec), _bf16_u16(y_dec_ref))

        # Case B: M_rows = 64 * 4 = 256 (>= 256): MUST fuse SwiGLU+FWHT64 (only 1 fwht64 call!)
        x_pre = mx.array((rng.standard_normal((64, h_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        exp_pre = mx.array(
            np.stack([rng.choice(e_dim, size=top_k, replace=False) for _ in range(64)], axis=0),
            dtype=mx.uint32,
        )
        fwht_calls = 0
        y_pre = adapter(x_pre, exp_pre)
        mx.eval(y_pre)
        assert fwht_calls == 1, f"Expected 1 fwht call when M_rows >= 256 (fused), got {fwht_calls}"

        # Compare against exact decode reference
        y_pre_exact = adapter(x_pre, exp_pre, exact=True)
        mx.eval(y_pre_exact)
        assert _min_row_cos(
            np.asarray(y_pre.astype(mx.float32)), np.asarray(y_pre_exact.astype(mx.float32))
        ) >= 0.9999
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 6. E8 Manifest Discovery & Tensor Loading Validation
# ---------------------------------------------------------------------------


def test_discover_and_load_e8_layer_helpers(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="e8_manifest.json"):
        discover_e8_layer_files(tmp_path)

    # Path traversal must be rejected
    (tmp_path / "e8_manifest.json").write_text(
        '{"bits": 3, "symmetric": true, "layer_files": {"0": "../escape.safetensors"}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid E8 layer safetensors filename"):
        discover_e8_layer_files(tmp_path)

    # Valid round-trip
    mx.save_safetensors(
        str(tmp_path / "e8_layer_00.safetensors"),
        {
            "layers.0.mlp.switch_mlp.gate_up_proj.codes": mx.zeros((4, 128, 6), dtype=mx.uint32),
            "layers.0.mlp.switch_mlp.gate_up_proj.scales": mx.ones((4, 128, 1), dtype=mx.float16),
            "layers.0.mlp.switch_mlp.down_proj.codes": mx.zeros((4, 64, 6), dtype=mx.uint32),
            "layers.0.mlp.switch_mlp.down_proj.scales": mx.ones((4, 64, 1), dtype=mx.float16),
        },
    )
    (tmp_path / "e8_manifest.json").write_text(
        '{"bits": 3, "symmetric": true, "layer_files": {"0": "e8_layer_00.safetensors"}}',
        encoding="utf-8",
    )
    manifest = discover_e8_layer_files(tmp_path)
    assert manifest.bits == 3
    assert manifest.symmetric is True
    assert manifest.layer_files == {0: "e8_layer_00.safetensors"}
    gu_c, gu_s, dn_c, dn_s = load_e8_layer_tensors(manifest.root, 0, manifest.layer_files[0])
    assert gu_c.shape == (4, 128, 6) and gu_s.shape == (4, 128, 1)
    assert dn_c.shape == (4, 64, 6) and dn_s.shape == (4, 64, 1)


# ---------------------------------------------------------------------------
# 7. E8-2b Inline-Scale `cl_r4k1024` (1152 B = 9x128 B) Codec, CPU Fallback & Gating
# ---------------------------------------------------------------------------


def test_e8_2b_cl1152_pack_unpack_bijection_and_mx_parity() -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(20261207)
        for e_dim, n_dim, k_dim in ((2, 7, 64), (3, 133, 192), (2, 16, 1024), (2, 8, 2048)):
            w_np = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.2).astype(np.float32)
            for sym in (True, False):
                c_mx, s_mx = quantize_e8_block(w_np, bits=2, symmetric=sym, alpha_grid=(1.0,))
                mx.eval(c_mx, s_mx)  # guard: allow-eval
                c_np = np.asarray(c_mx, dtype=np.uint32)
                s_np = np.asarray(s_mx, dtype=np.float16)

                cl_np = pack_e8_2b_cl1152(c_np, s_np)
                cl_mx = pack_e8_2b_cl1152_mx(c_mx, s_mx)
                mx.eval(cl_mx)  # guard: allow-eval

                assert cl_mx.dtype == mx.uint32
                assert np.array_equal(np.asarray(cl_mx, dtype=np.uint32), cl_np)

                if n_dim % 4 == 0 and k_dim % 1024 == 0:
                    actual_bpw = (cl_np.nbytes * 8.0) / float(e_dim * n_dim * k_dim)
                    assert actual_bpw == 2.25
                    assert cl_np.shape == (e_dim, n_dim // 4, (k_dim // 1024) * E8_CL1152_WORDS_PER_TILE)

                c_rt, s_rt = unpack_e8_2b_cl1152(cl_np, n_dim=n_dim, k_dim=k_dim)
                assert np.array_equal(c_rt, c_np)
                assert np.array_equal(s_rt.view(np.uint16), s_np.view(np.uint16))

                c_rt_mx, s_rt_mx = unpack_e8_2b_cl1152_mx(cl_mx, n_dim=n_dim, k_dim=k_dim)
                mx.eval(c_rt_mx, s_rt_mx)  # guard: allow-eval
                assert c_rt_mx.dtype == mx.uint32 and s_rt_mx.dtype == mx.float16
                assert np.array_equal(np.asarray(c_rt_mx, dtype=np.uint32), c_np)
                assert np.array_equal(np.asarray(s_rt_mx.view(mx.uint16)), s_np.view(np.uint16))

                ref_deq = dequantize_e8_np(c_np, s_np, bits=2, symmetric=sym)
                got_deq = dequantize_e8_2b_cl1152_np(cl_np, n_dim=n_dim, k_dim=k_dim, symmetric=sym)
                assert float(np.max(np.abs(ref_deq - got_deq))) == 0.0

        with pytest.raises(ValueError, match="Expected 3D"):
            pack_e8_2b_cl1152(np.zeros((4, 4), dtype=np.uint32), np.zeros((4, 1), dtype=np.float16))
        with pytest.raises(ValueError, match="Shape mismatch"):
            pack_e8_2b_cl1152_mx(mx.zeros((2, 4, 8), dtype=mx.uint32), mx.zeros((2, 4, 1), dtype=mx.float16))
        with pytest.raises(ValueError, match="multiple of 64"):
            unpack_e8_2b_cl1152(np.zeros((1, 1, 288), dtype=np.uint32), n_dim=4, k_dim=100)
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("symmetric", [True, False])
def test_gather_qmm_e8_cl1152_cpu_fallback_and_non_aligned(symmetric: bool) -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(700 + int(symmetric))
        for e_dim, n_dim, k_dim, b_dim, top_k in ((3, 133, 192, 2, 2), (4, 16, 1024, 1, 3)):
            w_np = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.15).astype(np.float32)
            c_mx, s_mx = quantize_e8_block(w_np, bits=2, symmetric=symmetric, alpha_grid=(1.0,))
            cl_mx = pack_e8_2b_cl1152_mx(c_mx, s_mx)
            rhs_2d = mx.array(
                np.stack([rng.choice(e_dim, size=top_k, replace=False) for _ in range(b_dim)], axis=0),
                dtype=mx.uint32,
            )
            mx.eval(c_mx, s_mx, cl_mx, rhs_2d)  # guard: allow-eval

            for dtype in (mx.float32, mx.float16, mx.bfloat16):
                x_np = (rng.standard_normal((b_dim, k_dim)) * 0.25).astype(np.float32)
                x_mx = mx.array(x_np, dtype=dtype)
                mx.eval(x_mx)  # guard: allow-eval

                y_ref = gather_qmm_e8(x_mx, c_mx, s_mx, rhs_2d, bits=2, symmetric=symmetric)
                y_cl = gather_qmm_e8_cl1152(
                    x_mx, cl_mx, rhs_2d, n_dim=n_dim, symmetric=symmetric
                )
                mx.eval(y_ref, y_cl)  # guard: allow-eval
                assert y_cl.shape == (b_dim, top_k, n_dim) and y_cl.dtype == dtype
                assert np.array_equal(
                    np.asarray(y_cl.astype(mx.float32)),  # guard: allow-fp32
                    np.asarray(y_ref.astype(mx.float32)),  # guard: allow-fp32
                )

            # Empty rhs_indices returns zero tensor with right shape and dtype
            y_empty = gather_qmm_e8_cl1152(
                mx.zeros((1, k_dim), dtype=mx.float16),
                cl_mx,
                mx.zeros((0,), dtype=mx.uint32),
                n_dim=n_dim,
                symmetric=symmetric,
            )
            mx.eval(y_empty)  # guard: allow-eval
            assert y_empty.shape == (0, n_dim) and y_empty.dtype == mx.float16
    finally:
        mx.set_default_device(prev_dev)


def test_e8_expert_projection_and_switch_glu_cl1152_gating_cpu(tmp_path: Path) -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(20261209)

        # 1. Gating checks: bits=3 and bits=2 with K < 1024 must NOT pack inline!
        c3 = mx.zeros((2, 8, (1024 * 3) // 32), dtype=mx.uint32)
        s3 = mx.ones((2, 8, 1024 // E8_GROUP_SIZE), dtype=mx.float16)
        p3 = E8ExpertProjection(c3, s3, bits=3, inline_decode=True, release_separate=True)
        assert p3.cl1152_weights is None and p3.codes is not None and p3.scales is not None
        assert p3.pack_inline_cl1152(release_separate=True) is False

        c2_small = mx.zeros((2, 13, 192 // 16), dtype=mx.uint32)
        s2_small = mx.ones((2, 13, 192 // E8_GROUP_SIZE), dtype=mx.float16)
        p2_small = E8ExpertProjection(
            c2_small, s2_small, bits=2, inline_decode=True, release_separate=True
        )
        assert p2_small.in_dim < DEFAULT_E8_CL1152_MIN_K
        assert p2_small.cl1152_weights is None and p2_small.codes is not None

        # 2. Eligible bits=2, K=1024 projection packs inline, releases separate weights, and matches baseline!
        e_dim, h_dim, i_dim, top_k = 4, 1024, 1024, 2
        gu_c = mx.array(rng.integers(0, 1 << 30, size=(e_dim, 2 * i_dim, h_dim // 16), dtype=np.uint32))
        gu_s = mx.array(rng.uniform(0.002, 0.01, size=(e_dim, 2 * i_dim, h_dim // 64)).astype(np.float16))
        dn_c = mx.array(rng.integers(0, 1 << 30, size=(e_dim, h_dim, i_dim // 16), dtype=np.uint32))
        dn_s = mx.array(rng.uniform(0.002, 0.01, size=(e_dim, h_dim, i_dim // 64)).astype(np.float16))
        mx.eval(gu_c, gu_s, dn_c, dn_s)  # guard: allow-eval

        proj_base = E8ExpertProjection(gu_c, gu_s, bits=2, symmetric=True)
        proj_inline = E8ExpertProjection(
            gu_c, gu_s, bits=2, symmetric=True, inline_decode=True, release_separate=True
        )
        assert proj_inline.cl1152_weights is not None
        assert proj_inline.codes is None and proj_inline.scales is None
        assert proj_inline.spec["inline_cl1152"] is True

        proj_from = E8ExpertProjection.from_cl1152(
            proj_inline.cl1152_weights, out_dim=2 * i_dim, in_dim=h_dim, symmetric=True
        )
        x_rot = mx.array((rng.standard_normal((2, h_dim)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
        rhs = mx.array([[0, 2], [1, 3]], dtype=mx.uint32)
        mx.eval(x_rot, rhs)  # guard: allow-eval

        y_base = proj_base.forward_rotated(x_rot, None, rhs)
        y_inl = proj_inline.forward_rotated(x_rot, None, rhs)
        y_from = proj_from.forward_rotated(x_rot, None, rhs)
        y_grp_base = proj_base.forward_rotated_grouped(x_rot, None, rhs, sorted_indices=False)
        y_grp_inl = proj_inline.forward_rotated_grouped(x_rot, None, rhs, sorted_indices=False)
        mx.eval(y_base, y_inl, y_from, y_grp_base, y_grp_inl)  # guard: allow-eval

        for got in (y_inl, y_from, y_grp_inl):
            assert np.array_equal(
                np.asarray(got.astype(mx.float32)),  # guard: allow-fp32
                np.asarray(y_base.astype(mx.float32)),  # guard: allow-fp32
            )

        # 3. FastE8SwitchGLUAdapter.pack_inline_cl1152 + load_e8_switch_glu_adapter(bits=2)
        ad_base = FastE8SwitchGLUAdapter(
            E8ExpertProjection(gu_c, gu_s, bits=2, symmetric=True),
            E8ExpertProjection(dn_c, dn_s, bits=2, symmetric=True),
        )
        ad_inl = FastE8SwitchGLUAdapter(
            E8ExpertProjection(gu_c, gu_s, bits=2, symmetric=True),
            E8ExpertProjection(dn_c, dn_s, bits=2, symmetric=True),
        )
        assert ad_inl.pack_inline_cl1152(release_separate=True) == (True, True)
        assert ad_inl.gate_up_proj.codes is None and ad_inl.down_proj.codes is None
        out_base = ad_base(x_rot, rhs)
        out_inl = ad_inl(x_rot, rhs)
        mx.eval(out_base, out_inl)  # guard: allow-eval
        assert np.array_equal(
            np.asarray(out_inl.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(out_base.astype(mx.float32)),  # guard: allow-fp32
        )

        # Verify load_e8_switch_glu_adapter keeps CPU loading clean (no Metal active)
        sf_path = tmp_path / "e8_2b_layer_00.safetensors"
        mx.save_safetensors(
            str(sf_path),
            {
                "layers.0.mlp.switch_mlp.gate_up_proj.codes": gu_c,
                "layers.0.mlp.switch_mlp.gate_up_proj.scales": gu_s,
                "layers.0.mlp.switch_mlp.down_proj.codes": dn_c,
                "layers.0.mlp.switch_mlp.down_proj.scales": dn_s,
            },
        )
        ad_loaded = load_e8_switch_glu_adapter(
            tmp_path, 0, "e8_2b_layer_00.safetensors", bits=2, symmetric=True, inline_2b=True
        )
        # On CPU, _metal_active() is False so inline_2b does not eagerly repack
        assert ad_loaded.gate_up_proj.codes is not None
        assert ad_loaded.gate_up_proj.cl1152_weights is None
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 8. Optimal Non-Pow2 `_select_k_lanes`, `avg<1.0` Bypass & Zero-Unpack `cl1152` Grouped
# ---------------------------------------------------------------------------


def test_select_k_lanes_non_pow2_and_cap() -> None:
    expected = {
        64: 1,
        128: 2,
        192: 1,
        256: 4,
        320: 2,
        512: 8,
        1024: 16,
        1280: 8,
        1536: 8,
        2048: 32,
        2560: 16,
        2816: 16,
        3072: 16,
        3584: 32,
        4096: 32,
        4608: 16,
        9216: 32,
        11008: 32,
    }
    for k_dim, want in expected.items():
        assert _select_k_lanes(k_dim) == want, (
            f"k_dim={k_dim}: got {_select_k_lanes(k_dim)}, want {want}"
        )
    assert _select_k_lanes(4096, max_k_lanes=16) == 16
    assert _select_k_lanes(2560, max_k_lanes=8) == 8


@pytest.mark.parametrize("symmetric", [True, False])
def test_gather_qmm_e8_cl1152_grouped_and_sparse_bypass_parity(symmetric: bool) -> None:
    rng = np.random.default_rng(20261220 + int(symmetric))
    prev_dev = mx.default_device()
    devices = [mx.cpu, mx.gpu] if _has_metal() else [mx.cpu]
    try:
        for dev in devices:
            mx.set_default_device(dev)
            # Boundary (E=3, N=133, K=192) exercises k_lanes=1, non-aligned N & K, and tail masking
            e_dim, n_dim, k_dim = 3, 133, 192
            w_np = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.15).astype(np.float32)
            c2, s2 = quantize_e8_block(w_np, bits=2, symmetric=symmetric, alpha_grid=(1.0,))
            cl2 = pack_e8_2b_cl1152_mx(c2, s2)
            c3, s3 = quantize_e8_block(w_np, bits=3, symmetric=symmetric, alpha_grid=(1.75,))
            rhs_sorted = mx.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2], dtype=mx.uint32)
            lhs_exp = mx.array(np.arange(12, dtype=np.uint32), dtype=mx.uint32)
            rhs_lt1 = mx.array([0, 2], dtype=mx.uint32)  # avg_per_exp = 2/3 < 1.0 bypass!
            rhs_uns = mx.array([[0, 2], [2, 1]], dtype=mx.uint32)
            mx.eval(c2, s2, cl2, c3, s3, rhs_sorted, lhs_exp, rhs_lt1, rhs_uns)  # guard: allow-eval

            dts = (mx.float32, mx.float16, mx.bfloat16) if dev == mx.gpu else (mx.float32, mx.bfloat16)
            for dt in dts:
                x_mx = mx.array(
                    (rng.standard_normal((12, k_dim)) * 0.25).astype(np.float32), dtype=dt
                )
                mx.eval(x_mx)  # guard: allow-eval
                tol = 1e-5 if dt == mx.float32 else (5e-3 if dt == mx.float16 else 2e-2)

                # Direct avg_per_exp < 1.0 bypass parity for both E8-3b and E8-2b cl1152
                y3_ref = gather_qmm_e8(x_mx[:2], c3, s3, rhs_lt1, bits=3, symmetric=symmetric)
                y3_lt1 = gather_qmm_e8_grouped(
                    x_mx[:2], c3, s3, None, rhs_lt1, bits=3, symmetric=symmetric, sorted_indices=True
                )
                y2_ref = gather_qmm_e8(x_mx[:2], c2, s2, rhs_lt1, bits=2, symmetric=symmetric)
                y2_lt1 = gather_qmm_e8_cl1152_grouped(
                    x_mx[:2], cl2, None, rhs_lt1, n_dim=n_dim, symmetric=symmetric, sorted_indices=True
                )
                mx.eval(y3_ref, y3_lt1, y2_ref, y2_lt1)  # guard: allow-eval
                assert _min_row_cos(
                    np.asarray(y3_lt1.astype(mx.float32)),  # guard: allow-fp32
                    np.asarray(y3_ref.astype(mx.float32)),  # guard: allow-fp32
                ) >= 0.9999
                assert _min_row_cos(
                    np.asarray(y2_lt1.astype(mx.float32)),  # guard: allow-fp32
                    np.asarray(y2_ref.astype(mx.float32)),  # guard: allow-fp32
                ) >= 0.9999

                # Grouped cl1152 across sparse, simdgroup, nax, and unsorted 2D rhs
                y_sep_ref = gather_qmm_e8_grouped(
                    x_mx, c2, s2, lhs_exp, rhs_sorted, bits=2, symmetric=symmetric, sorted_indices=True
                )
                mx.eval(y_sep_ref)  # guard: allow-eval
                ref_f32 = np.asarray(y_sep_ref.astype(mx.float32))  # guard: allow-fp32

                cfgs: list[tuple[str, int | None, mx.array | None]] = [
                    ("auto", None, lhs_exp),
                    ("auto", None, None),
                    ("auto", 4, lhs_exp),
                    ("simdgroup", 16, lhs_exp),
                    ("simdgroup", 32, None),
                ]
                if dev == mx.gpu and supports_apple10_nax() and supports_metal4_bf16() and dt in (mx.float16, mx.bfloat16):
                    cfgs.extend([("nax", 16, lhs_exp), ("nax", 32, None), ("nax", 64, lhs_exp)])

                for be, bt, l_in in cfgs:
                    y_cl = gather_qmm_e8_cl1152_grouped(
                        x_mx,
                        cl2,
                        l_in,
                        rhs_sorted,
                        n_dim=n_dim,
                        symmetric=symmetric,
                        sorted_indices=True,
                        b_tile=bt,
                        backend=be,
                    )
                    mx.eval(y_cl)  # guard: allow-eval
                    assert y_cl.shape == (12, n_dim) and y_cl.dtype == dt
                    got_f32 = np.asarray(y_cl.astype(mx.float32))  # guard: allow-fp32
                    assert float(np.max(np.abs(got_f32 - ref_f32))) <= tol
                    assert _min_row_cos(got_f32, ref_f32) >= 0.9999

                # Unsorted 2D rhs_indices
                y_u_sep = gather_qmm_e8_grouped(
                    x_mx[:2], c2, s2, None, rhs_uns, bits=2, symmetric=symmetric, sorted_indices=False
                )
                y_u_cl = gather_qmm_e8_cl1152_grouped(
                    x_mx[:2], cl2, None, rhs_uns, n_dim=n_dim, symmetric=symmetric, sorted_indices=False
                )
                mx.eval(y_u_sep, y_u_cl)  # guard: allow-eval
                assert y_u_cl.shape == (2, 2, n_dim) and y_u_cl.dtype == dt
                assert _min_row_cos(
                    np.asarray(y_u_cl.astype(mx.float32)),  # guard: allow-fp32
                    np.asarray(y_u_sep.astype(mx.float32)),  # guard: allow-fp32
                ) >= 0.9999

            # Empty rhs & invalid arguments
            y_empty = gather_qmm_e8_cl1152_grouped(
                mx.zeros((1, k_dim), dtype=mx.float16),
                cl2,
                None,
                mx.zeros((0,), dtype=mx.uint32),
                n_dim=n_dim,
                symmetric=symmetric,
            )
            mx.eval(y_empty)  # guard: allow-eval
            assert y_empty.shape == (0, n_dim) and y_empty.dtype == mx.float16

            with pytest.raises(ValueError, match="Expected 3D cl1152"):
                gather_qmm_e8_cl1152_grouped(
                    mx.zeros((1, k_dim), dtype=mx.float16),
                    mx.zeros((4, E8_CL1152_WORDS_PER_TILE), dtype=mx.uint32),
                    None,
                    mx.zeros((1,), dtype=mx.uint32),
                    n_dim=n_dim,
                )
            with pytest.raises(ValueError, match="Unsupported backend"):
                gather_qmm_e8_cl1152_grouped(
                    mx.zeros((1, k_dim), dtype=mx.float16),
                    cl2,
                    None,
                    mx.zeros((0,), dtype=mx.uint32),
                    n_dim=n_dim,
                    backend="invalid",
                )
    finally:
        mx.set_default_device(prev_dev)


def test_e8_cl1152_grouped_never_calls_unpack_mx(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guardrail: grouped prefill on cl1152 projections must NEVER allocate unpacked (codes, scales)."""

    def _forbid_unpack(*_args, **_kwargs):
        raise AssertionError("unpack_e8_2b_cl1152_mx must not be called during grouped prefill!")

    monkeypatch.setattr(e8_lattice_mod, "unpack_e8_2b_cl1152_mx", _forbid_unpack)

    rng = np.random.default_rng(20261221)
    prev_dev = mx.default_device()
    devices = [mx.cpu, mx.gpu] if _has_metal() else [mx.cpu]
    try:
        for dev in devices:
            mx.set_default_device(dev)
            e_dim, h_dim, i_dim, top_k = 8, 1024, 1024, 2
            gu_c = mx.array(
                rng.integers(0, 1 << 30, size=(e_dim, 2 * i_dim, h_dim // 16), dtype=np.uint32)
            )
            gu_s = mx.array(
                rng.uniform(0.002, 0.01, size=(e_dim, 2 * i_dim, h_dim // 64)).astype(np.float16)
            )
            dn_c = mx.array(
                rng.integers(0, 1 << 30, size=(e_dim, h_dim, i_dim // 16), dtype=np.uint32)
            )
            dn_s = mx.array(
                rng.uniform(0.002, 0.01, size=(e_dim, h_dim, i_dim // 64)).astype(np.float16)
            )
            mx.eval(gu_c, gu_s, dn_c, dn_s)  # guard: allow-eval

            ad_sep = FastE8SwitchGLUAdapter(
                E8ExpertProjection(gu_c, gu_s, bits=2, symmetric=True),
                E8ExpertProjection(dn_c, dn_s, bits=2, symmetric=True),
            )
            ad_cl = FastE8SwitchGLUAdapter(
                E8ExpertProjection(
                    gu_c, gu_s, bits=2, symmetric=True, inline_decode=True, release_separate=True
                ),
                E8ExpertProjection(
                    dn_c, dn_s, bits=2, symmetric=True, inline_decode=True, release_separate=True
                ),
            )
            assert ad_cl.gate_up_proj.codes is None and ad_cl.gate_up_proj.cl1152_weights is not None
            assert ad_cl.down_proj.codes is None and ad_cl.down_proj.cl1152_weights is not None

            # M=8 triggers grouped prefill (avg=16/8=2.0 -> NAX/simdgroup); M=2 triggers decode
            for m_tok in (2, 8):
                x = mx.array(
                    (rng.standard_normal((m_tok, h_dim)) * 0.2).astype(np.float32),
                    dtype=mx.bfloat16,
                )
                rhs = mx.array(
                    np.stack(
                        [rng.choice(e_dim, size=top_k, replace=False) for _ in range(m_tok)],
                        axis=0,
                    ),
                    dtype=mx.uint32,
                )
                mx.eval(x, rhs)  # guard: allow-eval
                y_sep = ad_sep(x, rhs)
                y_cl = ad_cl(x, rhs)
                mx.eval(y_sep, y_cl)  # guard: allow-eval
                assert _min_row_cos(
                    np.asarray(y_cl.astype(mx.float32)),  # guard: allow-fp32
                    np.asarray(y_sep.astype(mx.float32)),  # guard: allow-fp32
                ) >= 0.9999
    finally:
        mx.set_default_device(prev_dev)


def test_gather_qmm_e8_non_pow2_k_parity() -> None:
    """Verify exact decode parity on non-power-of-2 K shapes (K=192, 1280, 1536, 2560, 2816)."""
    rng = np.random.default_rng(20261222)
    prev_dev = mx.default_device()
    devices = [mx.cpu, mx.gpu] if _has_metal() else [mx.cpu]
    try:
        for dev in devices:
            mx.set_default_device(dev)
            k_list = (192, 1280, 1536, 2560, 2816) if dev == mx.gpu else (192, 2560, 2816)
            for k_dim in k_list:
                n_dim = 16
                w_np = (rng.standard_normal((2, n_dim, k_dim)) * 0.1).astype(np.float32)
                x_np = (rng.standard_normal((1, k_dim)) * 0.25).astype(np.float32)
                rhs = mx.array([[0, 1]], dtype=mx.uint32)
                x_mx = mx.array(x_np, dtype=mx.float32)

                for bits in (2, 3):
                    c, s = quantize_e8_block(
                        w_np, bits=bits, symmetric=True, alpha_grid=(1.0 if bits == 2 else 1.75,)
                    )
                    mx.eval(c, s, x_mx, rhs)  # guard: allow-eval
                    y_got = gather_qmm_e8(x_mx, c, s, rhs, bits=bits, symmetric=True)
                    mx.eval(y_got)  # guard: allow-eval
                    w_deq = dequantize_e8_np(
                        np.asarray(c), np.asarray(s), bits=bits, symmetric=True
                    )
                    y_ref = np.stack(
                        [x_np[0] @ w_deq[0].T, x_np[0] @ w_deq[1].T], axis=0
                    )[None, :, :]
                    got_np = np.asarray(y_got, dtype=np.float32)
                    rel = float(
                        np.linalg.norm(got_np - y_ref) / (float(np.linalg.norm(y_ref)) + 1e-12)
                    )
                    assert rel < 1e-5, f"dev={dev} bits={bits} K={k_dim}: rel={rel}"
                    if bits == 2:
                        cl = pack_e8_2b_cl1152_mx(c, s)
                        y_cl = gather_qmm_e8_cl1152(x_mx, cl, rhs, n_dim=n_dim, symmetric=True)
                        mx.eval(y_cl)  # guard: allow-eval
                        rel_cl = float(
                            np.linalg.norm(np.asarray(y_cl, dtype=np.float32) - y_ref)
                            / (float(np.linalg.norm(y_ref)) + 1e-12)
                        )
                        assert rel_cl < 1e-5, f"dev={dev} cl1152 K={k_dim}: rel={rel_cl}"
    finally:
        mx.set_default_device(prev_dev)
