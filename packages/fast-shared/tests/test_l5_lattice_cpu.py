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
    L5_DIM,
    L5_GROUP_SIZE,
    L5_MAX_LEVEL,
    _rm25_codebooks,
    dequantize_l5_np,
    ebch_coset_generators,
    fwht32_np,
    fwht64_np,
    is_in_l5_int,
    l5_bits_per_vector,
    l5_coset_table,
    l5_effective_bpw,
    l5_quant_stats,
    l5_unit_covolume_scale,
    nearest_bw32,
    nearest_l5,
    nearest_l5_bounded,
    pack_l5_codes,
    quantize_l5_block,
    rm25_generator_matrix,
    unpack_l5_codes,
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
            tpar = int(p_bits[m]) ^ (
                np.array([bin(int(v)).count("1") & 1 for v in and_m], dtype=np.int64)
            )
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
