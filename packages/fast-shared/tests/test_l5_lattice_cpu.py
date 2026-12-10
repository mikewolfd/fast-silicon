"""CPU unit tests for the 32D Zador-breaking non-unimodular lattice quantizer L_5 = L_0 + sum_{j=0}^{4} Z*(2*u_j)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from fast_shared.l5_lattice import (
    DEFAULT_L5_ALPHA_GRID_R5,
    DEFAULT_L5_GAUGE_MULTS_R5,
    L5_DIM,
    L5_FUSED_BPW,
    L5_FUSED_WORDS_PER_G64,
    L5_GROUP_SIZE,
    L5_MAX_LEVEL,
    L5_SUBGAIN_LUT,
    _rm25_codebooks,
    dequantize_l5_fused_g64_np,
    dequantize_l5_np,
    ebch_coset_generators,
    fwht32_np,
    fwht64_np,
    is_in_l5_int,
    l5_bits_per_vector,
    l5_coset_table,
    l5_effective_bpw,
    l5_fused_constant_tables,
    l5_quant_stats,
    l5_unit_covolume_scale,
    nearest_bw32,
    nearest_l5,
    nearest_l5_bounded,
    pack_l5_codes,
    pack_l5_fused_g64,
    quantize_l5_block,
    quantize_l5_fused_g64_np,
    rm25_generator_matrix,
    unpack_l5_codes,
    unpack_l5_fused_g64,
)


def _bruteforce_lk_d2(y_vec: np.ndarray, *, k_level: int, z_max: int | None) -> float:
    """Exhaustive ground-truth CVP over all 2^k * 2 * 65,536 coset-codeword combinations."""
    cw_bin, _, cw_masks = _rm25_codebooks()
    u_bin, u_masks, _, p_bits = l5_coset_table(k_level)
    best = float("inf")
    for h in (0, 1):
        yh = y_vec - float(h)
        u0 = 0.25 * yh
        u1 = u0 - 0.5
        if z_max is None:
            z0 = np.rint(u0)
            z1 = np.rint(u1)
            r0 = u0 - z0
            r1 = u1 - z1
            e0 = 16.0 * r0 * r0
            e1 = 16.0 * r1 * r1
            d0 = 16.0 * (1.0 - 2.0 * np.abs(r0))
            d1 = 16.0 * (1.0 - 2.0 * np.abs(r1))
        else:
            z_hi = float(z_max)
            z0 = np.clip(np.rint(u0), 0.0, z_hi)
            z1 = np.clip(np.rint(u1), 0.0, z_hi)
            res0 = 4.0 * z0 - yh
            res1 = 2.0 + 4.0 * z1 - yh
            e0 = res0 * res0
            e1 = res1 * res1
            d0 = np.minimum(
                np.where(z0 + 1.0 <= z_hi, 16.0 + 8.0 * res0, np.inf),
                np.where(z0 - 1.0 >= 0.0, 16.0 - 8.0 * res0, np.inf),
            )
            d1 = np.minimum(
                np.where(z1 + 1.0 <= z_hi, 16.0 + 8.0 * res1, np.inf),
                np.where(z1 - 1.0 >= 0.0, 16.0 - 8.0 * res1, np.inf),
            )
        p0 = z0.astype(np.int64) & 1
        p1 = z1.astype(np.int64) & 1
        for m in range(1 << k_level):
            b = cw_bin ^ u_bin[m][None, :]
            err = np.where(b == 1, e1, e0).sum(axis=1)
            cpar = np.where(b == 1, p1, p0).sum(axis=1) & 1
            and_m = cw_masks & u_masks[m]
            tpar = int(p_bits[m]) ^ (np.bitwise_count(and_m) & 1).astype(np.int64)
            nf = cpar ^ tpar
            dlt = np.where(b == 1, d1, d0).min(axis=1)
            mv = float((err + np.where(nf == 1, dlt, 0.0)).min())
            if mv < best:
                best = mv
    return best


def _nearest_e8_bounded_cpu_ref(v: np.ndarray, *, bits: int) -> np.ndarray:
    """Pure-NumPy Conway-Sloane E8 bounded quantizer (no MLX import / zero GPU)."""
    hi = (1 << bits) - 1
    shift_base = -float(1 << (bits - 1)) + 0.25
    v2 = v.reshape(-1, 8).astype(np.float64)

    def _d8_bnd(x: np.ndarray) -> np.ndarray:
        f = np.clip(np.rint(x), 0.0, float(hi))
        odd = (np.sum(f.astype(np.int64), axis=-1) & 1) != 0
        if np.any(odd):
            xp = x[odd]
            fp = f[odd].copy()
            cp = np.where(fp + 1.0 <= hi, 1.0 + 2.0 * (fp - xp), np.inf)
            cm = np.where(fp - 1.0 >= 0.0, 1.0 - 2.0 * (fp - xp), np.inf)
            up = cp <= cm
            j = np.argmin(np.minimum(cp, cm), axis=-1)
            rows = np.arange(xp.shape[0])
            fp[rows, j] += np.where(up[rows, j], 1.0, -1.0)
            f[odd] = fp
        return f

    y0 = _d8_bnd(v2 - shift_base) + shift_base
    y1 = _d8_bnd(v2 - (shift_base + 0.5)) + (shift_base + 0.5)
    d0 = np.sum((v2 - y0) ** 2, axis=-1)
    d1 = np.sum((v2 - y1) ** 2, axis=-1)
    return np.where((d1 < d0)[:, None], y1, y0).reshape(v.shape)


# ---------------------------------------------------------------------------
# 1. Lazy Zero-MLX Import Isolation
# ---------------------------------------------------------------------------


def test_fast_shared_lazy_l5_export_does_not_import_mlx() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "packages" / "fast-shared" / "src")
    code = (
        "import sys, fast_shared\n"
        "assert 'mlx' not in sys.modules\n"
        "assert 'nearest_l5' in fast_shared.__all__\n"
        "assert 'quantize_l5_block' in fast_shared.__all__\n"
        "fn = fast_shared.nearest_l5\n"
        "from fast_shared.l5_lattice import nearest_l5\n"
        "assert fn is nearest_l5\n"
        "assert 'mlx' not in sys.modules, 'l5_lattice must stay pure-NumPy without importing mlx'\n"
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
# 2. Algebraic Invariants: RM(2,5), eBCH[32,21,6] d_H=6, Subgroup Closure
# ---------------------------------------------------------------------------


def test_l5_algebraic_invariants_and_membership() -> None:
    g25 = rm25_generator_matrix()
    assert g25.shape == (16, L5_DIM)
    assert np.all(((g25.astype(np.int64) @ g25.astype(np.int64).T) & 1) == 0)
    assert np.all((np.sum(g25, axis=1) % 4) == 0)

    u_gens = ebch_coset_generators()
    assert u_gens.shape == (5, L5_DIM)
    assert np.all(np.sum(u_gens, axis=1) == 16)

    _, cw_pm, _ = _rm25_codebooks()
    u_bin, _, shifts, _ = l5_coset_table(L5_MAX_LEVEL)
    assert shifts.shape == (32, L5_DIM)

    # All 31 nonzero cosets have exact d_H = 6, A_6 = 32, and unit-covolume d^2(s_m, BW_32) = 3.0!
    for m in range(1, 32):
        upm = (2.0 * u_bin[m].astype(np.float32) - 1.0)
        dots = cw_pm @ upm
        max_dot = float(dots.max())
        assert abs(max_dot - 20.0) < 1e-4  # d_H = 16 - 0.5*20 = 6
        assert int(np.sum(dots >= 19.9)) == 32  # A_6 = 32

    # Subgroup closure & membership checks:
    assert bool(np.all(is_in_l5_int(shifts, k_level=5)))
    assert bool(is_in_l5_int(shifts[0], k_level=0))
    assert not bool(np.any(is_in_l5_int(shifts[1:], k_level=0)))

    # Pairwise subtraction closure of all 32 cosets in L_5:
    diffs = shifts[:, None, :] - shifts[None, :, :]
    assert bool(np.all(is_in_l5_int(diffs, k_level=5)))

    # Single-coordinate corruption by +-1 or +-4 breaks membership:
    bad_lsb = shifts[:8].copy()
    bad_lsb[:, 0] += 1
    assert not bool(np.any(is_in_l5_int(bad_lsb, k_level=5)))
    bad_par = shifts[:8].copy()
    bad_par[:, 0] += 4
    assert not bool(np.any(is_in_l5_int(bad_par, k_level=5)))

    # Deep-hole distance of shift s_1 to BW_32 is exactly 24 (3.0 in det=1 units):
    y_bw, _, _ = nearest_bw32(shifts[1].astype(np.float64))
    assert abs(float(np.sum((shifts[1] - y_bw) ** 2)) - 24.0) < 1e-11


# ---------------------------------------------------------------------------
# 3. Exact Unbounded & Box-Bounded CVP vs Exhaustive Brute Force
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_level", [0, 2, 5])
def test_nearest_l5_unbounded_exact_vs_bruteforce(k_level: int) -> None:
    rng = np.random.default_rng(202600 + k_level)
    x = rng.uniform(-10.0, 18.0, size=(6, L5_DIM))
    # Include a large-magnitude outlier vector to exercise dynamic float32 cushion!
    x[-1] = rng.normal(0.0, 500.0, size=(L5_DIM,))

    y, h_bit, m_idx, a_msg = nearest_l5(x, k_level=k_level, unit_covolume=False)
    assert y.shape == x.shape
    assert bool(np.all(is_in_l5_int(y, k_level=k_level)))
    assert bool(np.all((h_bit == 0) | (h_bit == 1)))
    assert bool(np.all(m_idx < (1 << k_level)))
    assert bool(np.all(a_msg < 65536))

    for i in range(x.shape[0]):
        d2_got = float(np.sum((x[i] - y[i]) ** 2))
        d2_bf = _bruteforce_lk_d2(x[i], k_level=k_level, z_max=None)
        assert abs(d2_got - d2_bf) < 1e-9, f"row {i}: got {d2_got} vs bf {d2_bf}"

    # Verify unit_covolume scaling consistency:
    scale = l5_unit_covolume_scale(k_level)
    y_u, _, _, _ = nearest_l5(x[:3] * scale, k_level=k_level, unit_covolume=True)
    assert float(np.max(np.abs(y_u - y[:3] * scale))) < 1e-11


@pytest.mark.parametrize("box_bits", [3, 4, 5])
@pytest.mark.parametrize("k_level", [0, 5])
def test_nearest_l5_bounded_exact_vs_bruteforce(box_bits: int, k_level: int) -> None:
    rng = np.random.default_rng(202700 + box_bits * 10 + k_level)
    hi_coord = float((1 << box_bits) - 1)
    # Include both interior points and clipped exterior outliers!
    x = rng.uniform(-0.75 * hi_coord, 0.75 * hi_coord, size=(4, L5_DIM))
    x[-1] *= 2.5

    y, z_tilde, h_bit, m_idx, a_msg = nearest_l5_bounded(
        x, box_bits=box_bits, k_level=k_level, symmetric=True
    )
    shift_base = -0.5 * hi_coord
    p_int = np.rint(y - shift_base).astype(np.int64)
    assert float(np.max(np.abs((y - shift_base) - p_int))) < 1e-12
    assert int(p_int.min()) >= 0 and int(p_int.max()) <= int(hi_coord)
    assert bool(np.all(is_in_l5_int(p_int, k_level=k_level)))
    assert int(z_tilde.max()) < (1 << (box_bits - 2))

    z_max = (1 << (box_bits - 2)) - 1
    for i in range(x.shape[0]):
        d2_got = float(np.sum((x[i] - y[i]) ** 2))
        d2_bf = _bruteforce_lk_d2(x[i] - shift_base, k_level=k_level, z_max=z_max)
        assert abs(d2_got - d2_bf) < 1e-9, f"R={box_bits} k={k_level} row {i}: {d2_got} vs {d2_bf}"


# ---------------------------------------------------------------------------
# 4. Zero-SRAM Bit-Packing Bijection & Exact Bitrates Across All (R, k)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("box_bits", [3, 4, 5])
@pytest.mark.parametrize("k_level", [0, 1, 2, 3, 4, 5])
def test_pack_unpack_l5_codes_bijection_and_exact_bitrates(box_bits: int, k_level: int) -> None:
    exp_bits = 32 * box_bits - 48 + k_level
    assert l5_bits_per_vector(box_bits=box_bits, k_level=k_level) == exp_bits

    rng = np.random.default_rng(3000 + box_bits * 100 + k_level)
    # Test non-aligned (num_vecs=3) and exact zero-padding (num_vecs=32, K=1024)!
    for num_vecs in (1, 3, 32):
        # Generate random valid bounded points via nearest_l5_bounded (2 rows x num_vecs):
        x = rng.normal(0.0, float(1 << (box_bits - 2)), size=(2, num_vecs, L5_DIM))
        y, z, h, m, a = nearest_l5_bounded(x, box_bits=box_bits, k_level=k_level, symmetric=True)
        packed = pack_l5_codes(z, h, m, a, box_bits=box_bits, k_level=k_level)

        exp_words = (num_vecs * exp_bits + 31) // 32
        assert packed.dtype == np.uint32
        assert packed.shape == (2, exp_words)
        if num_vecs == 32:
            # Zero padding bits when K = 1024 (32 vectors):
            assert packed.shape[-1] == exp_bits

        p_rec, z_rec, h_rec, m_rec, a_rec = unpack_l5_codes(
            packed, num_vecs=num_vecs, box_bits=box_bits, k_level=k_level
        )
        assert np.array_equal(z_rec, z)
        assert np.array_equal(h_rec, h)
        assert np.array_equal(m_rec, m)
        assert np.array_equal(a_rec, a)
        shift_base = -0.5 * float((1 << box_bits) - 1)
        assert float(np.max(np.abs((p_rec.astype(np.float64) + shift_base) - y))) < 1e-12
        assert bool(np.all(is_in_l5_int(p_rec, k_level=k_level)))

    # Corrupted parity must be rejected by pack_l5_codes:
    z_bad = z.copy()
    z_bad[0, 0, 0] ^= 1
    with pytest.raises(ValueError, match="parity mismatch"):
        pack_l5_codes(z_bad, h, m, a, box_bits=box_bits, k_level=k_level)


# ---------------------------------------------------------------------------
# 5. FWHT Orthogonality, Block Quantizer Roundtrip & Gaussian SQNR vs BW32/E8
# ---------------------------------------------------------------------------


def test_fwht_orthogonality_and_block_codec_roundtrip() -> None:
    rng = np.random.default_rng(4242)
    x = rng.standard_normal((4, 128))
    assert float(np.max(np.abs(fwht32_np(fwht32_np(x)) - x))) < 1e-12
    assert float(np.max(np.abs(fwht64_np(fwht64_np(x)) - x))) < 1e-12
    assert abs(float(np.sum(fwht32_np(x) ** 2) - np.sum(x ** 2))) < 1e-10
    assert abs(float(np.sum(fwht64_np(x) ** 2) - np.sum(x ** 2))) < 1e-10

    # Test 2D and 3D weight tensors + zero rows + FWHT modes:
    w3 = rng.standard_normal((2, 4, 64))
    w3[0, 0, :] = 0.0
    for fwht_blk in (0, 32, 64):
        qt = quantize_l5_block(w3, box_bits=4, k_level=5, group_size=L5_GROUP_SIZE, fwht_block=fwht_blk)
        w_hat = dequantize_l5_np(qt)
        assert w_hat.shape == w3.shape
        assert w_hat.dtype == np.float32
        assert float(np.max(np.abs(w_hat[0, 0]))) == 0.0
        st = l5_quant_stats(w3, qt)
        assert abs(st.payload_bpw - 85.0 / 32.0) < 1e-12
        assert abs(st.effective_bpw - l5_effective_bpw(box_bits=4, k_level=5, group_size=64)) < 1e-12
        assert st.sqnr_db > 13.5


def test_l5_gaussian_sqnr_beats_bw32_and_beats_e8_rate_distortion_efficiency() -> None:
    """Measure paired Gaussian SQNR: L_5 > BW_32 at every R and strictly better RD efficiency than E_8."""
    rng = np.random.default_rng(202632)
    w = rng.standard_normal((32, 128))  # 4,096 iid Gaussian weights (64 g64 groups)

    # 1. Compare L_5 (k=5) vs BW_32 (k=0) at R=3 and R=4:
    qt_bw_r3 = quantize_l5_block(w, box_bits=3, k_level=0, group_size=64)
    qt_l5_r3 = quantize_l5_block(w, box_bits=3, k_level=5, group_size=64)
    st_bw_r3 = l5_quant_stats(w, qt_bw_r3)
    st_l5_r3 = l5_quant_stats(w, qt_l5_r3)

    qt_bw_r4 = quantize_l5_block(w, box_bits=4, k_level=0, group_size=64)
    qt_l5_r4 = quantize_l5_block(w, box_bits=4, k_level=5, group_size=64)
    st_bw_r4 = l5_quant_stats(w, qt_bw_r4)
    st_l5_r4 = l5_quant_stats(w, qt_l5_r4)

    # Pure-CPU E8-2b and E8-3b Sabin-Gray g64 baseline on the exact same weights:
    def _e8_sqnr_g64(bits: int, alphas: tuple[float, ...]) -> float:
        wg = w.reshape(-1, 8, 8)
        g_rms = np.sqrt(np.mean(wg * wg, axis=(1, 2), keepdims=True)) + 1e-12
        wn = wg / g_rms
        best_err = np.full((wg.shape[0],), np.inf)
        for alpha in alphas:
            yg = _nearest_e8_bounded_cpu_ref(wn * alpha, bits=bits)
            den = np.sum(yg * yg, axis=(1, 2))
            s = np.where(den > 1e-12, np.sum(wg * yg, axis=(1, 2)) / np.maximum(den, 1e-12), 0.0).astype(np.float16)
            err = np.sum((wg - yg * s.astype(np.float64)[:, None, None]) ** 2, axis=(1, 2))
            best_err = np.minimum(best_err, err)
        mse = float(np.mean(best_err) / 64.0)
        return 10.0 * math.log10(float(np.mean(w * w)) / mse)

    e8_2b_sqnr = _e8_sqnr_g64(2, (0.75, 0.85, 0.95, 1.05, 1.15, 1.25))
    e8_3b_sqnr = _e8_sqnr_g64(3, (1.45, 1.60, 1.75, 1.90, 2.05, 2.20))

    # L_5 strictly beats BW_32 in raw SQNR at both R=3 and R=4:
    assert st_l5_r3.sqnr_db > st_bw_r3.sqnr_db + 0.6
    assert st_l5_r4.sqnr_db > st_bw_r4.sqnr_db + 0.6

    # Rate-distortion efficiency SQNR - 6.0206 * payload_bpw (higher is better!):
    rd_e8_2b = e8_2b_sqnr - 6.0205999 * 2.0
    rd_e8_3b = e8_3b_sqnr - 6.0205999 * 3.0
    rd_l5_r3 = st_l5_r3.sqnr_db - 6.0205999 * st_l5_r3.payload_bpw
    rd_l5_r4 = st_l5_r4.sqnr_db - 6.0205999 * st_l5_r4.payload_bpw
    assert rd_l5_r3 > rd_e8_2b + 0.3, f"L5-R3 RD {rd_l5_r3:.3f} vs E8-2b RD {rd_e8_2b:.3f}"
    assert rd_l5_r4 > rd_e8_3b + 0.3, f"L5-R4 RD {rd_l5_r4:.3f} vs E8-3b RD {rd_e8_3b:.3f}"


# ---------------------------------------------------------------------------
# 6. Decoupled 8x8 Quarter-FHT (exact) & Plotkin-Dumer B2_4x2 (fast) CPU Suite
# ---------------------------------------------------------------------------


def test_hot_paths_do_not_allocate_65k_table_or_import_mlx() -> None:
    """Neither exact nor fast CVP hot paths should allocate the 10 MB 65,536-row RM(2,5) LUT or import mlx."""
    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "packages" / "fast-shared" / "src")
    code = (
        "import sys, numpy as np\n"
        "import fast_shared.l5_lattice as l5\n"
        "rng = np.random.default_rng(7)\n"
        "x = rng.standard_normal((16, 32)) * 3.5\n"
        "w = rng.standard_normal((2, 128))\n"
        "for mode in ('exact', 'fast'):\n"
        "    l5.nearest_l5(x, k_level=5, mode=mode)\n"
        "    l5.nearest_bw32(x, mode=mode)\n"
        "    y, z, h, m, a = l5.nearest_l5_bounded(x, box_bits=4, k_level=5, mode=mode)\n"
        "    p_int = np.rint(y + 7.5).astype(np.int64)\n"
        "    assert bool(np.all(l5.is_in_l5_int(p_int, k_level=5)))\n"
        "    pk = l5.pack_l5_codes(z, h, m, a, box_bits=4, k_level=5)\n"
        "    l5.unpack_l5_codes(pk, num_vecs=len(x), box_bits=4, k_level=5)\n"
        "    qt = l5.quantize_l5_block(w, box_bits=4, k_level=5, fwht_block=64, mode=mode)\n"
        "    l5.dequantize_l5_np(qt)\n"
        "assert 'mlx' not in sys.modules, 'l5_lattice must not import mlx'\n"
        "assert l5._RM25_CW_BIN_CACHE is None, '65k CW_bin cache allocated on hot path'\n"
        "assert l5._RM25_CW_PM_F32_CACHE is None, '65k CW_pm cache allocated on hot path'\n"
        "assert l5._RM25_CW_MASKS_CACHE is None, '65k CW_masks cache allocated on hot path'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_c_mask_to_rm_msg_exhaustive_bijection() -> None:
    """5-stage bitwise Mobius ANF transform must invert all 65,536 RM(2,5) codewords exactly."""
    from fast_shared.l5_lattice import _c_mask_to_rm_msg, _rm25_encode_masks_zero_sram

    _, _, cw_masks = _rm25_codebooks()
    msgs = _c_mask_to_rm_msg(cw_masks)
    assert msgs.dtype == np.uint16
    assert np.array_equal(msgs, np.arange(65536, dtype=np.uint16))
    assert np.array_equal(_rm25_encode_masks_zero_sram(msgs), cw_masks)


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_l5_edge_shapes_special_inputs_and_invalid_mode(mode: str) -> None:
    """Verify empty, 1D, 3D, all-zero, all-ones, ties, asymmetric, and huge outliers."""
    # Empty inputs
    empty2 = np.zeros((0, L5_DIM), dtype=np.float64)
    y0, z0, h0, m0, a0 = nearest_l5_bounded(empty2, box_bits=4, k_level=5, mode=mode)
    assert y0.shape == (0, L5_DIM) and z0.shape == (0, L5_DIM)
    assert h0.shape == (0,) and m0.shape == (0,) and a0.shape == (0,)

    empty3 = np.zeros((2, 0, L5_DIM), dtype=np.float64)
    yu0, hu0, mu0, au0 = nearest_l5(empty3, k_level=5, mode=mode)
    assert yu0.shape == (2, 0, L5_DIM) and hu0.shape == (2, 0) and mu0.shape == (2, 0) and au0.shape == (2, 0)

    # 1D input (single vector)
    v1 = np.zeros((L5_DIM,), dtype=np.float64)
    y1, z1, h1, m1, a1 = nearest_l5_bounded(v1, box_bits=4, k_level=5, symmetric=False, mode=mode)
    assert y1.shape == (L5_DIM,) and z1.shape == (L5_DIM,)
    assert h1.shape == () and m1.shape == () and a1.shape == ()
    assert float(np.max(np.abs(y1))) == 0.0
    assert bool(is_in_l5_int(y1, k_level=5))

    # Special inputs: all-zeros, all-ones (diff==0 on h=0), ties, extreme bounded & unbounded outliers
    rng = np.random.default_rng(9001)
    special = np.vstack(
        [
            np.zeros((1, L5_DIM)),
            np.ones((1, L5_DIM)),
            np.full((1, L5_DIM), 0.5),
            np.full((1, L5_DIM), -7.5),
            rng.normal(0.0, 500.0, size=(2, L5_DIM)),
            rng.normal(0.0, 1e6, size=(2, L5_DIM)),
        ]
    )
    for sym in (True, False):
        yb, zb, hb, mb, ab = nearest_l5_bounded(special, box_bits=4, k_level=5, symmetric=sym, mode=mode)
        shift = -7.5 if sym else 0.0
        p_int = np.rint(yb - shift).astype(np.int64)
        assert bool(np.all(is_in_l5_int(p_int, k_level=5)))
        assert int(p_int.min()) >= 0 and int(p_int.max()) <= 15
        packed = pack_l5_codes(zb, hb, mb, ab, box_bits=4, k_level=5)
        p_rec, z_rec, h_rec, m_rec, a_rec = unpack_l5_codes(packed, num_vecs=len(special), box_bits=4, k_level=5)
        assert np.array_equal(p_rec, p_int) and np.array_equal(z_rec, zb) and np.array_equal(a_rec, ab)

    yu, hu, mu, au = nearest_l5(special, k_level=5, mode=mode)
    assert bool(np.all(is_in_l5_int(yu, k_level=5)))
    # All-zeros and all-ones are exact L_5 lattice points (distance 0)
    assert float(np.sum((special[0] - yu[0]) ** 2)) == 0.0
    assert float(np.sum((special[1] - yu[1]) ** 2)) == 0.0

    # Invalid mode raises ValueError
    with pytest.raises(ValueError, match="Expected mode"):
        nearest_l5(v1, mode="invalid")
    with pytest.raises(ValueError, match="Expected mode"):
        nearest_bw32(v1, mode="invalid")
    with pytest.raises(ValueError, match="Expected mode"):
        nearest_l5_bounded(v1, mode="invalid")
    with pytest.raises(ValueError, match="Expected mode"):
        quantize_l5_block(np.zeros((2, 64)), mode="invalid")


@pytest.mark.parametrize("k_level", [0, 1, 2, 3, 4, 5])
def test_exact_qfht_matches_bruteforce_all_k_levels_and_asymmetric(k_level: int) -> None:
    """Verify 8x8 quarter-FHT exact mode matches exhaustive brute force across all k=0..5 and asymmetric boxes."""
    rng = np.random.default_rng(4040 + k_level)
    x_asym = rng.uniform(-1.0, 17.0, size=(3, L5_DIM))
    x_asym[-1] = rng.normal(0.0, 250.0, size=(L5_DIM,))
    y, z, h, m, a = nearest_l5_bounded(x_asym, box_bits=4, k_level=k_level, symmetric=False, mode="exact")
    p_int = np.rint(y).astype(np.int64)
    assert bool(np.all(is_in_l5_int(p_int, k_level=k_level)))
    assert int(p_int.min()) >= 0 and int(p_int.max()) <= 15
    for i in range(len(x_asym)):
        d2_got = float(np.sum((x_asym[i] - y[i]) ** 2))
        d2_bf = _bruteforce_lk_d2(x_asym[i], k_level=k_level, z_max=3)
        assert abs(d2_got - d2_bf) < 1e-9, f"k={k_level} row {i}: {d2_got} vs {d2_bf}"


@pytest.mark.parametrize("box_bits,alpha", [(3, 2.10), (4, 3.50), (5, 6.00)])
def test_fast_mode_plotkin_b2_4x2_validity_packing_and_sqnr(box_bits: int, alpha: float) -> None:
    """Verify mode='fast' (B2_4x2, L=8) satisfies 100% membership, lossless packing, and <= 0.001 dB SQNR loss."""
    rng = np.random.default_rng(7000 + box_bits)
    x = rng.standard_normal((256, L5_DIM))
    x = (x / (np.sqrt(np.mean(x * x, axis=1, keepdims=True)) + 1e-12)) * alpha

    ye, _, _, _, _ = nearest_l5_bounded(x, box_bits=box_bits, k_level=5, symmetric=True, mode="exact")
    yf, zf, hf, mf, af = nearest_l5_bounded(x, box_bits=box_bits, k_level=5, symmetric=True, mode="fast")

    shift_base = -0.5 * float((1 << box_bits) - 1)
    pf = np.rint(yf - shift_base).astype(np.int64)
    assert bool(np.all(is_in_l5_int(pf, k_level=5)))
    assert int(pf.min()) >= 0 and int(pf.max()) < (1 << box_bits)
    assert int(zf.max()) < (1 << (box_bits - 2))

    # Bit-packing lossless roundtrip on fast-mode output
    packed = pack_l5_codes(zf, hf, mf, af, box_bits=box_bits, k_level=5)
    p_rec, z_rec, h_rec, m_rec, a_rec = unpack_l5_codes(packed, num_vecs=len(x), box_bits=box_bits, k_level=5)
    assert np.array_equal(p_rec, pf)
    assert np.array_equal(z_rec, zf)
    assert np.array_equal(h_rec, hf)
    assert np.array_equal(m_rec, mf)
    assert np.array_equal(a_rec, af)

    sig = float(np.mean(x * x))
    mse_e = float(np.mean((x - ye) ** 2))
    mse_f = float(np.mean((x - yf) ** 2))
    sqnr_e = 10.0 * math.log10(sig / mse_e)
    sqnr_f = 10.0 * math.log10(sig / mse_f)
    assert sqnr_f >= sqnr_e - 0.001, f"R={box_bits}: fast SQNR {sqnr_f:.5f} dB vs exact {sqnr_e:.5f} dB"


def test_quantize_l5_block_fast_mode_matches_exact_sqnr() -> None:
    """End-to-end 6-alpha Sabin-Gray + FWHT-64 block quantization in fast mode matches exact within 0.001 dB."""
    rng = np.random.default_rng(8080)
    w = rng.standard_normal((16, 256))
    qt_ex = quantize_l5_block(w, box_bits=4, k_level=5, group_size=64, fwht_block=64, mode="exact")
    qt_fa = quantize_l5_block(w, box_bits=4, k_level=5, group_size=64, fwht_block=64, mode="fast")
    st_ex = l5_quant_stats(w, qt_ex)
    st_fa = l5_quant_stats(w, qt_fa)
    assert st_fa.sqnr_db >= st_ex.sqnr_db - 0.001, f"fast {st_fa.sqnr_db:.5f} vs exact {st_ex.sqnr_db:.5f}"
    assert np.all(np.isfinite(dequantize_l5_np(qt_fa)))


def test_cpu_exact_and_fast_throughput_smoke() -> None:
    """Guard against accidental regression back to the slow 65k-row dense GEMM (~360 vecs/s)."""
    import time

    rng = np.random.default_rng(9090)
    x = rng.standard_normal((256, L5_DIM))
    x = (x / (np.sqrt(np.mean(x * x, axis=1, keepdims=True)) + 1e-12)) * 3.50

    # Warmup
    nearest_l5_bounded(x[:32], box_bits=4, k_level=5, mode="exact")
    nearest_l5_bounded(x[:32], box_bits=4, k_level=5, mode="fast")

    for mode in ("exact", "fast"):
        t0 = time.perf_counter()
        nearest_l5_bounded(x, box_bits=4, k_level=5, mode=mode)
        dt = time.perf_counter() - t0
        vps = len(x) / max(dt, 1e-9)
        assert vps >= 2000.0, f"mode={mode} regressed to {vps:.1f} vecs/s (expected >= 2,000 vecs/s)"


# ---------------------------------------------------------------------------
# 7. Bit-Planed Fused-g64 Codec, 6-Bit Sub-Gain & Extended R=5 Alpha Grid
# ---------------------------------------------------------------------------


def test_r5_alpha_grid_extended_and_subgain_lut_invariants() -> None:
    """Verify extended R=5 alpha grid reaches 8.80 and 6-bit signed SUBGAIN_LUT invariants."""
    assert DEFAULT_L5_ALPHA_GRID_R5[-1] >= 8.80
    assert len(DEFAULT_L5_ALPHA_GRID_R5) == 6
    assert list(DEFAULT_L5_ALPHA_GRID_R5) == sorted(DEFAULT_L5_ALPHA_GRID_R5)

    assert L5_SUBGAIN_LUT.shape == (64,)
    assert L5_SUBGAIN_LUT.dtype == np.float32
    assert L5_SUBGAIN_LUT[0] == np.float32(1.0)
    # q = -32 (index 32) -> 2^{-2} = 0.25 exact; q = +16 (index 16) -> 2.0 exact
    assert L5_SUBGAIN_LUT[32] == np.float32(0.25)
    assert L5_SUBGAIN_LUT[16] == np.float32(2.0)
    assert abs(float(L5_SUBGAIN_LUT[31]) - 2.0 ** (31.0 / 16.0)) < 1e-6


def test_fused_g64_constant_tables_exhaustive_rm25_and_zero_65k_hot_path() -> None:
    """Exhaustively check RM_LO^RM_HI & RM5 tables across all 65,536 codewords + zero-65k isolation."""
    tables = l5_fused_constant_tables()
    _, _, cw_masks = _rm25_codebooks()
    all_a = np.arange(65536, dtype=np.uint32)
    rec_8 = tables["rm_lo"][all_a & np.uint32(0xFF)] ^ tables["rm_hi"][(all_a >> np.uint32(8)) & np.uint32(0xFF)]
    assert np.array_equal(rec_8, cw_masks)
    rec_5 = (
        tables["rm5_0"][all_a & np.uint32(31)]
        ^ tables["rm5_1"][(all_a >> np.uint32(5)) & np.uint32(31)]
        ^ tables["rm5_2"][(all_a >> np.uint32(10)) & np.uint32(31)]
        ^ np.where((all_a & np.uint32(0x8000)) != 0, np.uint32(tables["rm_g15"]), np.uint32(0))
    )
    assert np.array_equal(rec_5, cw_masks)

    # Subprocess check: fused-g64 quantize/pack/unpack/dequantize never loads mlx or 65k LUT!
    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "packages" / "fast-shared" / "src")
    code = (
        "import sys, numpy as np\n"
        "import fast_shared.l5_lattice as l5\n"
        "rng = np.random.default_rng(19)\n"
        "w = rng.standard_normal((4, 128))\n"
        "f = l5.quantize_l5_fused_g64_np(w, box_bits=4, fwht_block=64, use_subgain=True, mode='fast')\n"
        "l5.unpack_l5_fused_g64(f, box_bits=4)\n"
        "l5.dequantize_l5_fused_g64_np(f, box_bits=4, use_subgain=True, fwht_block=64)\n"
        "assert 'mlx' not in sys.modules\n"
        "assert l5._RM25_CW_BIN_CACHE is None\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


@pytest.mark.parametrize("box_bits", [3, 4, 5])
def test_fused_g64_pack_unpack_roundtrip_parity_and_exact_bpw(box_bits: int) -> None:
    """Bit-exact lossless roundtrip vs quantize_l5_block/dequantize_l5_np + exact 2/3/4 bpw."""
    rng = np.random.default_rng(20261207 + box_bits)
    w_src = (rng.standard_normal((8, 256)) * 0.15).astype(np.float32)

    qt = quantize_l5_block(w_src, box_bits=box_bits, k_level=5, group_size=64, symmetric=True, fwht_block=0, mode="fast")
    p_ref, z_ref, h_ref, m_ref, a_ref = unpack_l5_codes(
        qt.codes, num_vecs=qt.num_vecs_per_row, box_bits=box_bits, k_level=5
    )

    fused = pack_l5_fused_g64(z_ref, h_ref, m_ref, a_ref, qt.scales, box_bits=box_bits, subgain_q=None)
    assert fused.dtype == np.uint32
    assert fused.shape == (8, (256 // 64) * L5_FUSED_WORDS_PER_G64[box_bits])
    assert (fused.nbytes * 8.0) / float(w_src.size) == L5_FUSED_BPW[box_bits]

    p_got, z_got, h_got, m_got, a_got, sc_got, q_got = unpack_l5_fused_g64(fused, box_bits=box_bits)
    assert np.array_equal(p_got, p_ref)
    assert np.array_equal(z_got, z_ref)
    assert np.array_equal(h_got, h_ref)
    assert np.array_equal(m_got, m_ref)
    assert np.array_equal(a_got, a_ref)
    assert np.array_equal(sc_got.view(np.uint16), qt.scales.view(np.uint16))
    assert np.all(q_got == 0)

    w_ref = dequantize_l5_np(qt)
    w_got_plain = dequantize_l5_fused_g64_np(fused, box_bits=box_bits, symmetric=True, use_subgain=False)
    w_got_sg = dequantize_l5_fused_g64_np(fused, box_bits=box_bits, symmetric=True, use_subgain=True)
    assert float(np.max(np.abs(w_ref - w_got_plain))) == 0.0
    assert float(np.max(np.abs(w_ref - w_got_sg))) == 0.0  # q=0 -> LUT[0]=1.0f exact

    # Sub-gain signed [-32, 31] roundtrip
    q_rand = rng.integers(-32, 32, size=qt.scales.shape, dtype=np.int8)
    fused_sg = pack_l5_fused_g64(z_ref, h_ref, m_ref, a_ref, qt.scales, box_bits=box_bits, subgain_q=q_rand)
    p_sg, _, _, _, _, sc_sg, q_sg = unpack_l5_fused_g64(fused_sg, box_bits=box_bits)
    assert np.array_equal(p_sg, p_ref)
    assert np.array_equal(sc_sg.view(np.uint16), qt.scales.view(np.uint16))
    assert np.array_equal(q_sg, q_rand)

    # Corrupted parity must raise ValueError
    z_bad = z_ref.copy()
    z_bad[0, 0, 0] ^= 1
    with pytest.raises(ValueError, match="Parity mismatch"):
        pack_l5_fused_g64(z_bad, h_ref, m_ref, a_ref, qt.scales, box_bits=box_bits)

    # Out-of-range subgain_q must raise ValueError
    q_oob = np.full(qt.scales.shape, 32, dtype=np.int32)
    with pytest.raises(ValueError, match="subgain_q out of range"):
        pack_l5_fused_g64(z_ref, h_ref, m_ref, a_ref, qt.scales, box_bits=box_bits, subgain_q=q_oob)


@pytest.mark.parametrize("box_bits,min_sqnr", [(4, 14.0), (5, 19.8)])
def test_quantize_l5_fused_g64_subgain_beats_plain_and_handles_edges(box_bits: int, min_sqnr: float) -> None:
    """Mandatory 6-bit sub-gain improves SQNR on anisotropic halves and handles zero/3D tensors."""
    rng = np.random.default_rng(7700 + box_bits)
    # Construct weights with modest half-to-half scale variation (as in real post-FWHT LLM rows)
    w = rng.standard_normal((2, 16, 128)).astype(np.float64)
    w[:, :, 32:64] *= 2.0
    w[:, :, 96:128] *= 0.5

    f_plain = quantize_l5_fused_g64_np(w, box_bits=box_bits, use_subgain=False, mode="fast")
    f_sg = quantize_l5_fused_g64_np(w, box_bits=box_bits, use_subgain=True, mode="fast")
    w_plain = dequantize_l5_fused_g64_np(f_plain, box_bits=box_bits, use_subgain=False)
    w_sg = dequantize_l5_fused_g64_np(f_sg, box_bits=box_bits, use_subgain=True)

    sig = float(np.mean(w * w))
    sqnr_plain = 10.0 * math.log10(sig / max(float(np.mean((w - w_plain) ** 2)), 1e-30))
    sqnr_sg = 10.0 * math.log10(sig / max(float(np.mean((w - w_sg) ** 2)), 1e-30))
    assert sqnr_sg >= min_sqnr
    assert sqnr_sg > sqnr_plain + 1.0, f"R={box_bits}: sub-gain {sqnr_sg:.2f} dB should beat plain {sqnr_plain:.2f} dB"

    # All-zero row + half-zero group + empty tensor
    w_edge = np.zeros((3, 64), dtype=np.float32)
    w_edge[1, 32:] = rng.standard_normal(32).astype(np.float32)
    w_edge[2, :32] = rng.standard_normal(32).astype(np.float32)
    f_edge = quantize_l5_fused_g64_np(w_edge, box_bits=box_bits, use_subgain=True, mode="fast")
    p_edge, _, _, _, _, _, _ = unpack_l5_fused_g64(f_edge, box_bits=box_bits)
    assert bool(np.all(is_in_l5_int(p_edge, k_level=5)))
    w_edge_hat = dequantize_l5_fused_g64_np(f_edge, box_bits=box_bits, use_subgain=True)
    assert float(np.max(np.abs(w_edge_hat[0]))) == 0.0
    assert np.all(np.isfinite(w_edge_hat))

    f_empty = quantize_l5_fused_g64_np(np.zeros((0, 64)), box_bits=box_bits)
    assert f_empty.shape == (0, L5_FUSED_WORDS_PER_G64[box_bits])


def test_r5_box_gauge_adaptive_alpha_improves_heavy_tails_and_preserves_r4() -> None:
    """Symmetric L5-R5 defaults to per-block L_inf box-gauge alpha while L5-R4 stays static RMS."""
    assert len(DEFAULT_L5_GAUGE_MULTS_R5) == 6
    assert list(DEFAULT_L5_GAUGE_MULTS_R5) == sorted(DEFAULT_L5_GAUGE_MULTS_R5)

    rng = np.random.default_rng(20261207)
    # Heavy-tailed Student-t(3) weights where fixed min_alpha=5.0 clips peaks > 3.1 sigma
    w_ht = (rng.standard_t(df=3.0, size=(16, 128)) * 0.1).astype(np.float64)

    f_r5_default = quantize_l5_fused_g64_np(w_ht, box_bits=5, use_subgain=True, mode="fast")
    f_r5_static = quantize_l5_fused_g64_np(
        w_ht, box_bits=5, alpha_grid=DEFAULT_L5_ALPHA_GRID_R5, use_subgain=True, mode="fast"
    )
    w_def = dequantize_l5_fused_g64_np(f_r5_default, box_bits=5, use_subgain=True)
    w_stat = dequantize_l5_fused_g64_np(f_r5_static, box_bits=5, use_subgain=True)
    sig = float(np.sum(w_ht * w_ht))
    sqnr_def = 10.0 * math.log10(sig / max(float(np.sum((w_ht - w_def) ** 2)), 1e-30))
    sqnr_stat = 10.0 * math.log10(sig / max(float(np.sum((w_ht - w_stat) ** 2)), 1e-30))
    assert sqnr_def > sqnr_stat + 0.25, f"R5 gauge-adaptive {sqnr_def:.3f} dB should beat static {sqnr_stat:.3f} dB"

    # L5-R4 (box_bits=4) must remain 100% bit-exact with explicit static DEFAULT_L5_ALPHA_GRID_R4
    from fast_shared.l5_lattice import DEFAULT_L5_ALPHA_GRID_R4

    f_r4_default = quantize_l5_fused_g64_np(w_ht, box_bits=4, use_subgain=True, mode="fast")
    f_r4_static = quantize_l5_fused_g64_np(
        w_ht, box_bits=4, alpha_grid=DEFAULT_L5_ALPHA_GRID_R4, use_subgain=True, mode="fast"
    )
    assert np.array_equal(f_r4_default, f_r4_static)


# ---------------------------------------------------------------------------
# 8. ANF Membership, Vectorized Pack/Unpack Edges & All-k Fast-Mode Guard
# ---------------------------------------------------------------------------


def test_is_in_l5_int_anf_syndrome_adversarial_dtypes_and_edges() -> None:
    """Verify ANF degree>=3 syndrome membership across all k=0..5, dtypes, and adversarial corruptions."""
    rng = np.random.default_rng(20261210)
    x = rng.standard_normal((64, L5_DIM)) * 6.0
    g25 = rm25_generator_matrix().astype(np.int64)

    def _ref_membership(pts: np.ndarray, k_level: int) -> np.ndarray:
        p2 = np.rint(pts).astype(np.int64).reshape(-1, L5_DIM)
        h = p2[:, 0:1] & 1
        same = np.all((p2 & 1) == h, axis=-1)
        w = p2 - h
        b = ((w >> 1) & 1).astype(np.uint8)
        z_par = (np.sum((w - 2 * b.astype(np.int64)) >> 2, axis=-1) & 1).astype(np.uint8)
        u_bin, u_masks, _, p_bits = l5_coset_table(k_level)
        shifts = np.arange(L5_DIM, dtype=np.uint32)
        b_masks = np.sum(b.astype(np.uint32) << shifts, axis=-1, dtype=np.uint32)
        ok = np.zeros((p2.shape[0],), dtype=bool)
        for m in range(1 << k_level):
            c_cand = b ^ u_bin[m][None, :]
            in_rm = np.all(((c_cand.astype(np.int64) @ g25.T) & 1) == 0, axis=-1)
            if np.any(in_rm):
                cm = b_masks[in_rm] ^ u_masks[m]
                t_par = p_bits[m] ^ (np.bitwise_count(cm & u_masks[m]) & 1).astype(np.uint8)
                idx = np.nonzero(in_rm)[0]
                ok[idx[z_par[in_rm] == t_par]] = True
        return (same & ok).reshape(pts.shape[:-1])

    y5, *_ = nearest_l5(x[:32], k_level=5, mode="exact")
    p5 = np.rint(y5).astype(np.int64)
    for k in range(L5_MAX_LEVEL + 1):
        yk, *_ = nearest_l5(x, k_level=k, mode="exact")
        pk = np.rint(yk).astype(np.int64)
        chunks = [pk, pk - 16, pk + 64, p5]
        for delta in (1, -1, 2, -2, 4, -4):
            bad = pk.copy()
            bad[np.arange(len(bad)), rng.integers(0, L5_DIM, size=len(bad))] += delta
            chunks.append(bad)
        chunks.append(rng.integers(-40, 40, size=(64, L5_DIM), dtype=np.int64))
        pts = np.concatenate(chunks, axis=0)
        expected = _ref_membership(pts, k)
        for dt in (np.int16, np.int32, np.int64, np.float16, np.float32, np.float64):
            got = is_in_l5_int(pts.astype(dt), k_level=k)
            assert np.array_equal(got, expected), f"Mismatch at k={k}, dtype={dt}"

    # Non-integer floats, NaN, +/-inf, empty prefixes, and Fortran-ordered (W.T) arrays must work cleanly
    f_edge = np.vstack(
        [
            p5[:2].astype(np.float64),
            p5[:2].astype(np.float64) + 1e-4,
            np.full((1, L5_DIM), np.nan),
            np.full((1, L5_DIM), np.inf),
            np.full((1, L5_DIM), -np.inf),
        ]
    )
    res_edge = is_in_l5_int(f_edge, k_level=5)
    assert np.array_equal(res_edge, np.array([True, True, False, False, False, False, False]))
    assert is_in_l5_int(np.zeros((2, 0, L5_DIM), dtype=np.int64), k_level=5).shape == (2, 0)
    assert bool(np.all(is_in_l5_int(np.asfortranarray(p5[:8]), k_level=5)))
    assert bool(np.all(is_in_l5_int(np.zeros((L5_DIM, 8), dtype=np.float16).T, k_level=5)))


@pytest.mark.parametrize("box_bits", [3, 4, 5])
def test_pack_unpack_l5_codes_vectorized_edges_and_multiprefix(box_bits: int) -> None:
    """Verify vectorized pack/unpack across empty, non-aligned, multi-dim prefixes, and error guards."""
    rng = np.random.default_rng(5100 + box_bits)
    for k in (0, 1, 5):
        for nv in (0, 1, 7, 31, 32, 33):
            if nv == 0:
                z = np.zeros((2, 0, L5_DIM), dtype=np.uint8)
                h = np.zeros((2, 0), dtype=np.uint8)
                m = np.zeros((2, 0), dtype=np.uint8)
                a = np.zeros((2, 0), dtype=np.uint16)
                pk = pack_l5_codes(z, h, m, a, box_bits=box_bits, k_level=k)
                assert pk.shape == (2, 0) and pk.dtype == np.uint32
                p_r, z_r, h_r, m_r, a_r = unpack_l5_codes(pk, num_vecs=0, box_bits=box_bits, k_level=k)
                assert p_r.shape == (2, 0, L5_DIM) and p_r.dtype == np.int16
                assert z_r.shape == (2, 0, L5_DIM) and z_r.dtype == np.uint8
                assert h_r.shape == (2, 0) and m_r.shape == (2, 0) and a_r.shape == (2, 0)
            else:
                x = rng.normal(0.0, float(1 << (box_bits - 2)), size=(3, 2, nv, L5_DIM))
                y, z, h, m, a = nearest_l5_bounded(x, box_bits=box_bits, k_level=k, mode="fast")
                pk = pack_l5_codes(z, h, m, a, box_bits=box_bits, k_level=k)
                exp_w = (nv * l5_bits_per_vector(box_bits=box_bits, k_level=k) + 31) // 32
                assert pk.shape == (3, 2, exp_w) and pk.dtype == np.uint32
                p_r, z_r, h_r, m_r, a_r = unpack_l5_codes(pk, num_vecs=nv, box_bits=box_bits, k_level=k)
                assert np.array_equal(z_r, z) and np.array_equal(h_r, h)
                assert np.array_equal(m_r, m) and np.array_equal(a_r, a)
                shift_base = -0.5 * float((1 << box_bits) - 1)
                assert float(np.max(np.abs((p_r.astype(np.float64) + shift_base) - y))) < 1e-12

    # Empty row prefix (0, 5, 32)
    z0 = np.zeros((0, 5, L5_DIM), dtype=np.uint8)
    pk0 = pack_l5_codes(
        z0,
        np.zeros((0, 5), dtype=np.uint8),
        np.zeros((0, 5), dtype=np.uint8),
        np.zeros((0, 5), dtype=np.uint16),
        box_bits=box_bits,
        k_level=5,
    )
    assert pk0.shape == (0, (5 * l5_bits_per_vector(box_bits=box_bits, k_level=5) + 31) // 32)
    p0, *_ = unpack_l5_codes(pk0, num_vecs=5, box_bits=box_bits, k_level=5)
    assert p0.shape == (0, 5, L5_DIM)

    # Negative z_tilde and negative num_vecs must raise ValueError
    with pytest.raises(ValueError, match="out of range"):
        pack_l5_codes(
            np.full((1, L5_DIM), -1, dtype=np.int32),
            np.zeros((1,), dtype=np.uint8),
            np.zeros((1,), dtype=np.uint8),
            np.zeros((1,), dtype=np.uint16),
            box_bits=box_bits,
            k_level=5,
        )
    with pytest.raises(ValueError, match="non-negative"):
        unpack_l5_codes(np.zeros((1, 0), dtype=np.uint32), num_vecs=-1, box_bits=box_bits, k_level=5)


@pytest.mark.parametrize("k_level", [0, 1, 2, 3, 4, 5])
def test_fast_mode_all_k_levels_sqnr_and_low_k_exact_guard(k_level: int) -> None:
    """mode='fast' must achieve <= 0.001 dB SQNR loss across ALL k=0..5 (0.0 dB exact for k<=3 incl. BW_32)."""
    rng = np.random.default_rng(6200 + k_level)
    x = rng.standard_normal((256, L5_DIM))
    x = (x / (np.sqrt(np.mean(x * x, axis=1, keepdims=True)) + 1e-12)) * 3.50
    sig = float(np.mean(x * x))

    ye, *_ = nearest_l5_bounded(x, box_bits=4, k_level=k_level, mode="exact")
    yf, *_ = nearest_l5_bounded(x, box_bits=4, k_level=k_level, mode="fast")
    d2_e = np.sum((x - ye) ** 2, axis=1)
    d2_f = np.sum((x - yf) ** 2, axis=1)
    if k_level <= 3:
        assert float(np.max(np.abs(d2_e - d2_f))) < 1e-11
    se = 10.0 * math.log10(sig / float(np.mean(d2_e) / L5_DIM))
    sf = 10.0 * math.log10(sig / float(np.mean(d2_f) / L5_DIM))
    assert sf >= se - 0.001, f"k={k_level}: fast SQNR {sf:.5f} dB vs exact {se:.5f} dB"

    if k_level == 0:
        yb_e, _, _ = nearest_bw32(x, mode="exact")
        yb_f, _, _ = nearest_bw32(x, mode="fast")
        assert float(np.max(np.abs(np.sum((x - yb_e) ** 2, axis=1) - np.sum((x - yb_f) ** 2, axis=1)))) < 1e-11


def test_fortran_order_transposed_and_scalar_mask_regressions() -> None:
    """Verify Fortran-ordered / transposed W.T arrays and 0-D scalar bitmasks never fail."""
    from fast_shared.l5_lattice import _u32_masks_to_bits_u8

    # 0-D scalar bitmask preserves () -> (32,)
    b0 = _u32_masks_to_bits_u8(np.uint32(0b10101))
    assert b0.shape == (L5_DIM,) and int(b0[0]) == 1 and int(b0[1]) == 0 and int(b0[2]) == 1 and int(b0[4]) == 1

    rng = np.random.default_rng(7171)
    x_f = np.asfortranarray((rng.standard_normal((L5_DIM, 16)) * 3.5).T)
    assert not x_f.flags["C_CONTIGUOUS"]
    y_u, *_ = nearest_l5(x_f, k_level=5, mode="exact")
    assert bool(np.all(is_in_l5_int(np.asfortranarray(y_u), k_level=5)))

    y_b, z_b, h_b, m_b, a_b = nearest_l5_bounded(x_f, box_bits=4, k_level=5, mode="fast")
    z_f = np.asfortranarray(z_b)
    pk_c = pack_l5_codes(z_b, h_b, m_b, a_b, box_bits=4, k_level=5)
    pk_f = pack_l5_codes(z_f, h_b, m_b, a_b, box_bits=4, k_level=5)
    assert np.array_equal(pk_c, pk_f)

    sc = np.ones((8,), dtype=np.float16)
    f_c = pack_l5_fused_g64(z_b, h_b, m_b, a_b, sc, box_bits=4)
    f_f = pack_l5_fused_g64(z_f, h_b, m_b, a_b, sc, box_bits=4)
    assert np.array_equal(f_c, f_f)
    for r in (3, 5):
        _, zr, hr, mr, ar = nearest_l5_bounded(x_f, box_bits=r, k_level=5, mode="fast")
        assert np.array_equal(
            pack_l5_fused_g64(zr, hr, mr, ar, sc, box_bits=r),
            pack_l5_fused_g64(np.asfortranarray(zr), hr, mr, ar, sc, box_bits=r),
        )
