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

from fast_shared.e8_lattice import (
    DEFAULT_E8_FUSED_SWIGLU_MIN_ROWS,
    E8_DIM,
    E8_GROUP_SIZE,
    E8ExpertProjection,
    FastE8SwitchGLUAdapter,
    dequantize_e8_np,
    discover_e8_layer_files,
    e8_build_sorted_tiles,
    e8_roots_240,
    fused_swiglu_fwht64,
    fwht64_metal,
    gather_qmm_e8,
    gather_qmm_e8_grouped,
    load_e8_layer_tensors,
    nearest_e8,
    nearest_e8_bounded,
    pack_e8_codes,
    quantize_e8_block,
    quantize_e8_layer_weights,
    resolve_e8_grouped_backend,
    unpack_e8_codes,
)
from fast_shared.gdn_kernels import fused_swiglu
from fast_shared.hw_check import supports_metal4_bf16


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


def _has_metal() -> bool:
    return mx.metal.is_available()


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
        if supports_metal4_bf16():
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
