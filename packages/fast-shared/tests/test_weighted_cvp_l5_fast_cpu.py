"""Pure-CPU parity, edge-case, and fail-closed tests for vectorized weighted L5 CVP (fs-rxl0 Part A)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import fast_shared.weighted_cvp as wc
from fast_shared.l5_lattice import (
    _rm25_encode_masks_zero_sram,
    _warped_z_coords_f64,
    dequantize_l5_fused_g64_np,
    is_in_l5_int,
    l5_dual_grid_plane_params,
    unpack_l5_fused_g64,
)
from fast_shared.weighted_cvp import (
    _c_mask_to_rm_msg_u16,
    _eval_weighted_b2_4x2_half,
    _get_anf_msg_luts,
    _get_l5_plotkin_tables,
    _nearest_l5_r4_bounded_weighted_cpu,
    _nearest_l5_warped_weighted_cpu,
    _prep_l5_half_weighted_warped,
    _scatter_best_weighted,
    _u32_masks_to_bits_u8,
    quantize_l5_r4_weighted_cvp,
    quantize_l5_weighted_cvp_stacked,
    weighted_h_error,
)


# ---------------------------------------------------------------------------
# Unvectorized Pre-fs-rxl0 Reference Oracle (Exact Two-Half argpartition Loop)
# ---------------------------------------------------------------------------


def _ref_c_mask_to_rm_msg_u16(c_mask: np.ndarray) -> np.ndarray:
    anf = np.asarray(c_mask, dtype=np.uint32).copy()
    anf ^= (anf & np.uint32(0x55555555)) << np.uint32(1)
    anf ^= (anf & np.uint32(0x33333333)) << np.uint32(2)
    anf ^= (anf & np.uint32(0x0F0F0F0F)) << np.uint32(4)
    anf ^= (anf & np.uint32(0x00FF00FF)) << np.uint32(8)
    anf ^= (anf & np.uint32(0x0000FFFF)) << np.uint32(16)
    msg = np.zeros_like(anf, dtype=np.uint32)
    for out_bit, anf_bit in enumerate(wc._ANF_BIT_POS):
        msg |= ((anf >> np.uint32(anf_bit)) & np.uint32(1)) << np.uint32(out_bit)
    return msg.astype(np.uint16)


def _ref_eval_b2_4x2_half(
    prep: tuple[np.ndarray, ...],
    *,
    half_val: int,
    cur_best_d2: np.ndarray,
    cur_best_z: np.ndarray,
    cur_best_h: np.ndarray,
    cur_best_m: np.ndarray,
    cur_best_cmask: np.ndarray,
    z_coords: np.ndarray | None = None,
) -> None:
    """Exact pre-fs-rxl0 unvectorized two-half reference with argpartition + 4-iter loop + Python scatter."""
    (
        y_half,
        om_c,
        z0_i,
        z1_i,
        d0,
        d1,
        step0,
        step1,
        dp_mask,
        p0_par,
        base_f64,
        diff_f64,
        d_lo,
        sum_abs_diff,
    ) = prep

    tab = _get_l5_plotkin_tables()
    u_masks = tab["u_masks"]
    p_bits = tab["p_bits"]
    rm14_mask = tab["rm14_mask_inter"]
    rm13_mask = tab["rm13_mask"]

    b_dim = y_half.shape[0]
    m_cnt = 32
    bm_cnt = b_dim * m_cnt

    def _p_half(b_bits: np.ndarray, z_sel: np.ndarray) -> np.ndarray:
        if z_coords is None:
            return (2 * b_bits + 4 * z_sel).astype(np.float64)
        return 2.0 * b_bits.astype(np.float64) + z_coords[z_sel]

    row_max = np.max(np.abs(diff_f64), axis=1)
    if float(np.max(row_max)) > 1e15:
        scale_1d: np.ndarray | None = np.maximum(row_max, 1e-30)
        diff_t = np.ascontiguousarray((diff_f64 / scale_1d[:, None]).T, dtype=np.float32)
    else:
        scale_1d = None
        diff_t = np.ascontiguousarray(diff_f64.T, dtype=np.float32)

    m_base = np.sum(np.maximum(np.abs(diff_t[:16]), np.abs(diff_t[16:])), axis=0)
    xd = (diff_t[:, :, None] * tab["u_sgn_t_f32"][:, None, :]).reshape(32, bm_cnt)
    d_l = xd[:16]
    d_r = xd[16:]
    dv = wc._minsum_f32(d_l, d_r)
    fv = tab["h16_f32"] @ dv
    abs_fv = np.abs(fv)

    top4_k = np.argpartition(-abs_fv, 3, axis=0)[:4]
    ar_bm = np.arange(bm_cnt)[None, :]
    top4_fv = fv[top4_k, ar_bm]
    top4_af = abs_fv[top4_k, ar_bm]
    order4 = np.argsort(-top4_af, axis=0)
    k1_mat = np.take_along_axis(top4_k, order4, axis=0).astype(np.uint8)
    fv1_mat = np.take_along_axis(top4_fv, order4, axis=0)
    af1_mat = np.take_along_axis(top4_af, order4, axis=0)

    cush = np.maximum(1e-4, 2e-5 * sum_abs_diff + 1e-11 * np.abs(base_f64))
    vi_all = np.repeat(np.arange(b_dim, dtype=np.intp), m_cnt)
    vm_all = np.tile(np.arange(m_cnt, dtype=np.intp), b_dim)

    for l1_idx in range(4):
        thresh_f64 = base_f64 - cur_best_d2 - cush
        with np.errstate(over="ignore"):
            thresh_bm = (
                (thresh_f64[vi_all] / scale_1d[vi_all]).astype(np.float32)
                if scale_1d is not None
                else thresh_f64[vi_all].astype(np.float32)
            )
        surv_l1 = np.nonzero((m_base[vi_all] + af1_mat[l1_idx]) > thresh_bm)[0]
        if len(surv_l1) == 0:
            continue

        vi = vi_all[surv_l1]
        vm = vm_all[surv_l1]
        vid1 = (k1_mat[l1_idx, surv_l1] << np.uint8(1)) | (fv1_mat[l1_idx, surv_l1] < 0.0).astype(np.uint8)
        du = wc._fold_l1_xor(d_l[:, surv_l1], d_r[:, surv_l1], vid1)
        du_l = du[:8]
        du_r = du[8:]

        m2 = np.sum(np.maximum(np.abs(du_l), np.abs(du_r)), axis=0)
        dv2 = wc._minsum_f32(du_l, du_r)
        fv2 = tab["h8_f32"] @ dv2
        abs_fv2 = np.abs(fv2)

        k2_0, k2_1 = wc._top2_8_u8(abs_fv2)
        k2 = np.stack((k2_0, k2_1), axis=0)
        ar_s = np.arange(len(surv_l1))
        fv2_sel = fv2[k2, ar_s[None, :]]
        af2_sel = abs_fv2[k2, ar_s[None, :]]

        with np.errstate(over="ignore"):
            thresh_s = (
                (thresh_f64[vi] / scale_1d[vi]).astype(np.float32)
                if scale_1d is not None
                else thresh_f64[vi].astype(np.float32)
            )
        keep_l2, keep_s = np.nonzero((m2[None, :] + af2_sel) > thresh_s[None, :])
        if len(keep_s) == 0:
            continue

        vi_f = vi[keep_s]
        vm_f = vm[keep_s]
        vid1_f = vid1[keep_s]
        vid2_f = (k2[keep_l2, keep_s] << np.uint8(1)) | (fv2_sel[keep_l2, keep_s] < 0.0).astype(np.uint8)
        du2 = wc._fold_l2_xor(du_l[:, keep_s], du_r[:, keep_s], vid2_f)

        a0, a1, a2, a3, a4, a5, a6, a7 = np.abs(du2)
        corr = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7
        b0, b1, b2, b3, b4, b5, b6, b7 = du2 < 0.0
        odd = b0 ^ b1 ^ b2 ^ b3 ^ b4 ^ b5 ^ b6 ^ b7
        u8 = (
            b0.astype(np.uint8)
            | (b1.astype(np.uint8) << np.uint8(1))
            | (b2.astype(np.uint8) << np.uint8(2))
            | (b3.astype(np.uint8) << np.uint8(3))
            | (b4.astype(np.uint8) << np.uint8(4))
            | (b5.astype(np.uint8) << np.uint8(5))
            | (b6.astype(np.uint8) << np.uint8(6))
            | (b7.astype(np.uint8) << np.uint8(7))
        )
        c01 = a1 < a0
        m01, i01 = np.where(c01, a1, a0), np.where(c01, np.uint8(2), np.uint8(1))
        c23 = a3 < a2
        m23, i23 = np.where(c23, a3, a2), np.where(c23, np.uint8(8), np.uint8(4))
        c45 = a5 < a4
        m45, i45 = np.where(c45, a5, a4), np.where(c45, np.uint8(32), np.uint8(16))
        c67 = a7 < a6
        m67, i67 = np.where(c67, a7, a6), np.where(c67, np.uint8(128), np.uint8(64))
        c03 = m23 < m01
        m03, i03 = np.where(c03, m23, m01), np.where(c03, i23, i01)
        c47 = m67 < m45
        m47, i47 = np.where(c47, m67, m45), np.where(c47, i67, i45)
        c07 = m47 < m03
        min_a, min_bit = np.where(c07, m47, m03), np.where(c07, i47, i03)

        corr = np.where(odd, corr - 2.0 * min_a, corr)
        u8 = np.where(odd, u8 ^ min_bit, u8)

        with np.errstate(over="ignore"):
            thresh_f = (
                (thresh_f64[vi_f] / scale_1d[vi_f]).astype(np.float32)
                if scale_1d is not None
                else thresh_f64[vi_f].astype(np.float32)
            )
        surv = np.nonzero(corr > thresh_f)[0]
        if len(surv) == 0:
            continue

        vi_w = vi_f[surv]
        vm_w = vm_f[surv].astype(np.uint8)
        u8_w = u8[surv].astype(np.uint32)
        vm8_w = rm13_mask[vid2_f[surv]].astype(np.uint32)
        vm16_w = rm14_mask[vid1_f[surv]]
        c_l_w = u8_w | ((u8_w ^ vm8_w) << np.uint32(8))
        cm_w = c_l_w | ((c_l_w ^ vm16_w) << np.uint32(16))

        um_w = u_masks[vm_w]
        dp_w = dp_mask[vi_w]
        mu_w = dp_w ^ um_w
        pi_m_w = (p0_par[vi_w] ^ p_bits[vm_w] ^ wc._bitmask_parity_u32(um_w & dp_w)).astype(np.uint8)
        nf_w = pi_m_w ^ wc._bitmask_parity_u32(cm_w & mu_w)

        zf_pos = np.nonzero(nf_w == 0)[0]
        if len(zf_pos) > 0:
            vi_z = vi_w[zf_pos]
            vm_z = vm_w[zf_pos]
            cm_z = cm_w[zf_pos]
            bm_z = cm_z ^ um_w[zf_pos]
            b_bits = ((bm_z[:, None] >> wc._IDX32_U32[None, :]) & np.uint32(1)).astype(np.int64)
            z_sel = np.where(b_bits == 1, z1_i[vi_z], z0_i[vi_z])
            diff_ex = y_half[vi_z] - _p_half(b_bits, z_sel)
            d2_ex = np.sum(om_c[vi_z] * (diff_ex * diff_ex), axis=1)
            imp = d2_ex < cur_best_d2[vi_z]
            if bool(np.any(imp)):
                for pos in np.nonzero(imp)[0]:
                    v_i = int(vi_z[pos])
                    d2_v = float(d2_ex[pos])
                    if d2_v < float(cur_best_d2[v_i]):
                        cur_best_d2[v_i] = d2_v
                        cur_best_z[v_i] = z_sel[pos]
                        cur_best_h[v_i] = half_val
                        cur_best_m[v_i] = vm_z[pos]
                        cur_best_cmask[v_i] = cm_z[pos]

        of_cand = np.nonzero(nf_w == 1)[0]
        if len(of_cand) == 0:
            continue

        vi_o = vi_w[of_cand]
        corr_o = corr[surv[of_cand]].astype(np.float64)
        if scale_1d is not None:
            corr_o = corr_o * scale_1d[vi_o]
        keep_o = np.nonzero((base_f64[vi_o] - corr_o + d_lo[vi_o]) < (cur_best_d2[vi_o] + cush[vi_o]))[0]
        if len(keep_o) > 0:
            oc = of_cand[keep_o]
            vi_k = vi_w[oc]
            vm_k = vm_w[oc]
            cm_k = cm_w[oc]
            bm_k = cm_k ^ um_w[oc]
            b_bits = ((bm_k[:, None] >> wc._IDX32_U32[None, :]) & np.uint32(1)).astype(np.int64)
            d_sel = np.where(b_bits == 1, d1[vi_k], d0[vi_k])
            s_sel = np.where(b_bits == 1, step1[vi_k], step0[vi_k])
            fidx = np.argmin(d_sel, axis=1)
            z_sel = np.where(b_bits == 1, z1_i[vi_k], z0_i[vi_k]).copy()
            ar_k = np.arange(len(oc))
            z_sel[ar_k, fidx] += s_sel[ar_k, fidx]
            diff_ex = y_half[vi_k] - _p_half(b_bits, z_sel)
            d2_ex = np.sum(om_c[vi_k] * (diff_ex * diff_ex), axis=1)
            imp = d2_ex < cur_best_d2[vi_k]
            if bool(np.any(imp)):
                for pos in np.nonzero(imp)[0]:
                    v_i = int(vi_k[pos])
                    d2_v = float(d2_ex[pos])
                    if d2_v < float(cur_best_d2[v_i]):
                        cur_best_d2[v_i] = d2_v
                        cur_best_z[v_i] = z_sel[pos]
                        cur_best_h[v_i] = half_val
                        cur_best_m[v_i] = vm_k[pos]
                        cur_best_cmask[v_i] = cm_k[pos]

        mu_o = mu_w[of_cand]
        par_tog = (
            (mu_o ^ (mu_o >> np.uint32(8)) ^ (mu_o >> np.uint32(16)) ^ (mu_o >> np.uint32(24)))
            & np.uint32(0xFF)
        ).astype(np.uint8)
        ok_alt = np.nonzero((par_tog != 0) & (par_tog != 255))[0]
        if len(ok_alt) > 0:
            oa = of_cand[ok_alt]
            du2_a = du2[:, surv[oa]]
            u8_a = u8[surv[oa]]
            pt_a = par_tog[ok_alt]
            shifts8 = np.arange(8, dtype=np.uint8)[:, None]
            bit_is_1 = ((u8_a[None, :] >> shifts8) & np.uint8(1)) == 1
            cost = np.where(bit_is_1, -2.0 * du2_a, 2.0 * du2_a)
            tog_1 = ((pt_a[None, :] >> shifts8) & np.uint8(1)) == 1
            c1 = np.where(tog_1, cost, np.inf)
            c0 = np.where(~tog_1, cost, np.inf)
            i1 = np.argmin(c1, axis=0)
            i0 = np.argmin(c0, axis=0)
            ar_a = np.arange(len(oa))
            new_corr = corr[surv[oa]] - (c1[i1, ar_a] + c0[i0, ar_a])
            vi_a = vi_w[oa]
            new_corr_f64 = new_corr.astype(np.float64) * (scale_1d[vi_a] if scale_1d is not None else 1.0)
            keep_a = np.nonzero((base_f64[vi_a] - new_corr_f64) < (cur_best_d2[vi_a] + cush[vi_a]))[0]
            if len(keep_a) > 0:
                oa2 = oa[keep_a]
                vi_k = vi_w[oa2]
                vm_k = vm_w[oa2]
                u8_new = (
                    u8_a[keep_a].astype(np.uint32)
                    ^ (np.uint32(1) << i1[keep_a].astype(np.uint32))
                    ^ (np.uint32(1) << i0[keep_a].astype(np.uint32))
                )
                vm8_k = rm13_mask[vid2_f[surv[oa2]]].astype(np.uint32)
                vm16_k = rm14_mask[vid1_f[surv[oa2]]]
                c_l_k = u8_new | ((u8_new ^ vm8_k) << np.uint32(8))
                cm_k = c_l_k | ((c_l_k ^ vm16_k) << np.uint32(16))
                bm_k = cm_k ^ u_masks[vm_k]
                b_bits = ((bm_k[:, None] >> wc._IDX32_U32[None, :]) & np.uint32(1)).astype(np.int64)
                z_sel = np.where(b_bits == 1, z1_i[vi_k], z0_i[vi_k])
                diff_ex = y_half[vi_k] - _p_half(b_bits, z_sel)
                d2_ex = np.sum(om_c[vi_k] * (diff_ex * diff_ex), axis=1)
                imp = d2_ex < cur_best_d2[vi_k]
                if bool(np.any(imp)):
                    for pos in np.nonzero(imp)[0]:
                        v_i = int(vi_k[pos])
                        d2_v = float(d2_ex[pos])
                        if d2_v < float(cur_best_d2[v_i]):
                            cur_best_d2[v_i] = d2_v
                            cur_best_z[v_i] = z_sel[pos]
                            cur_best_h[v_i] = half_val
                            cur_best_m[v_i] = vm_k[pos]
                            cur_best_cmask[v_i] = cm_k[pos]


def _ref_nearest_l5_weighted_cpu(
    v: np.ndarray,
    om_c: np.ndarray,
    *,
    box_bits: int,
    c_z1: float,
    c_z2: float,
    sh0: float,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tab = _get_l5_plotkin_tables()
    u_masks = tab["u_masks"]
    z_max = (1 << (box_bits - 2)) - 1
    z_coords = _warped_z_coords_f64(z_max, c_z1, c_z2)

    v2 = np.asarray(v, dtype=np.float64).reshape(-1, 32) - float(sh0)
    om2 = np.broadcast_to(np.asarray(om_c, dtype=np.float64), np.asarray(v).shape).reshape(-1, 32)
    n_vecs = v2.shape[0]
    best_d2 = np.full((n_vecs,), np.inf, dtype=np.float64)
    best_z = np.zeros((n_vecs, 32), dtype=np.int64)
    best_h = np.zeros((n_vecs,), dtype=np.uint8)
    best_m = np.zeros((n_vecs,), dtype=np.uint8)
    best_cmask = np.zeros((n_vecs,), dtype=np.uint32)

    for start in range(0, n_vecs, batch_size):
        end = min(start + batch_size, n_vecs)
        yb = v2[start:end]
        omb = om2[start:end]
        prep0 = _prep_l5_half_weighted_warped(yb, omb, z_max=z_max, z_coords=z_coords)
        prep1 = _prep_l5_half_weighted_warped(yb - 1.0, omb, z_max=z_max, z_coords=z_coords)
        _ref_eval_b2_4x2_half(
            prep0,
            half_val=0,
            cur_best_d2=best_d2[start:end],
            cur_best_z=best_z[start:end],
            cur_best_h=best_h[start:end],
            cur_best_m=best_m[start:end],
            cur_best_cmask=best_cmask[start:end],
            z_coords=z_coords,
        )
        _ref_eval_b2_4x2_half(
            prep1,
            half_val=1,
            cur_best_d2=best_d2[start:end],
            cur_best_z=best_z[start:end],
            cur_best_h=best_h[start:end],
            cur_best_m=best_m[start:end],
            cur_best_cmask=best_cmask[start:end],
            z_coords=z_coords,
        )

    best_a = _ref_c_mask_to_rm_msg_u16(best_cmask)
    b_masks = best_cmask ^ u_masks[best_m.astype(np.int64)]
    b_bits = ((b_masks[:, None] >> wc._IDX32_U32[None, :]) & np.uint32(1)).astype(np.int64)
    if z_coords is None:
        p_val = best_h.astype(np.float64)[:, None] + 2.0 * b_bits.astype(np.float64) + 4.0 * best_z.astype(np.float64)
    else:
        p_val = best_h.astype(np.float64)[:, None] + 2.0 * b_bits.astype(np.float64) + z_coords[best_z]
    return p_val + float(sh0), best_z.astype(np.uint8), best_h, best_m, best_a


def _make_aniso_om(rng: np.random.Generator, n: int, kappa: float) -> np.ndarray:
    if kappa <= 1.0:
        return np.ones((n, 32), dtype=np.float64)
    exps = np.linspace(0.0, np.log(kappa), 32)
    om = np.empty((n, 32), dtype=np.float64)
    for i in range(n):
        row = np.exp(exps[rng.permutation(32)])
        om[i] = row / np.mean(row)
    return om


def _assert_valid_l5_output(
    y_out: np.ndarray,
    z_out: np.ndarray,
    h_out: np.ndarray,
    m_out: np.ndarray,
    a_out: np.ndarray,
    *,
    z_max: int,
    z_coords: np.ndarray | None,
    sh0: float,
) -> None:
    n = y_out.shape[0]
    assert y_out.shape == (n, 32) and y_out.dtype == np.float64
    assert z_out.shape == (n, 32) and z_out.dtype == np.uint8
    assert h_out.shape == (n,) and h_out.dtype == np.uint8
    assert m_out.shape == (n,) and m_out.dtype == np.uint8
    assert a_out.shape == (n,) and a_out.dtype == np.uint16
    if n == 0:
        return
    assert np.all((z_out >= 0) & (z_out <= z_max))
    assert np.all(h_out <= 1)
    assert np.all(m_out < 32)
    tab = _get_l5_plotkin_tables()
    c_masks = _rm25_encode_masks_zero_sram(a_out)
    b_masks = c_masks ^ tab["u_masks"][m_out.astype(np.int64)]
    b_bits = _u32_masks_to_bits_u8(b_masks).astype(np.int64)
    p_int = h_out.astype(np.int64)[:, None] + 2 * b_bits + 4 * z_out.astype(np.int64)
    assert bool(np.all(is_in_l5_int(p_int, k_level=5)))
    if z_coords is None:
        y_exp = p_int.astype(np.float64) + float(sh0)
    else:
        y_exp = h_out.astype(np.float64)[:, None] + 2.0 * b_bits.astype(np.float64) + z_coords[z_out] + float(sh0)
    assert np.allclose(y_out, y_exp, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 1. Zero-MLX Import Isolation & Zero-65k-LUT Invariants
# ---------------------------------------------------------------------------


def test_l5_fast_zero_mlx_import_and_zero_65k_lut() -> None:
    # Module constant immutability
    assert wc._SHIFTS8_U8.flags.writeable is False

    # Check LUT memory footprint is tiny (< 16 KB, zero 65536-entry LUTs)
    tab = _get_l5_plotkin_tables()
    anf_luts = _get_anf_msg_luts()
    total_bytes = sum(arr.nbytes for arr in tab.values()) + sum(arr.nbytes for arr in anf_luts)
    assert total_bytes < 16384, f"Expected tiny tables (<16KB), got {total_bytes} bytes"
    for name, arr in tab.items():
        assert arr.size < 4096, f"Unexpectedly large table {name}: size={arr.size}"
    for arr in anf_luts:
        assert arr.shape == (256,) and arr.dtype == np.uint16

    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "packages" / "fast-shared" / "src")
    code = (
        "import sys\n"
        "import numpy as np\n"
        "import fast_shared.weighted_cvp as wc\n"
        "rng = np.random.default_rng(2026)\n"
        "w = rng.standard_normal((4, 128)).astype(np.float32) * 0.15\n"
        "h = np.exp(rng.standard_normal(128) * 2.0).astype(np.float32)\n"
        "f_r4 = wc.quantize_l5_r4_weighted_cvp(w, h, alpha_grid=(3.15, 3.85), use_gpu=False)\n"
        "f_dg4 = wc.quantize_l5_weighted_cvp_stacked(w, h, box_bits=4, dual_grid=True, alpha_grid=(3.15,), use_gpu=False)\n"
        "f_dg5 = wc.quantize_l5_weighted_cvp_stacked(w, h, box_bits=5, dual_grid=True, alpha_grid=(6.2,), use_gpu=False)\n"
        "assert f_r4.shape == (4, 12) and f_dg4.shape == (4, 12) and f_dg5.shape == (4, 16)\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


# ---------------------------------------------------------------------------
# 2. Byte-LUT ANF Extraction & Zero-Loop Scatter Exact Tie-Breaking
# ---------------------------------------------------------------------------


def test_c_mask_to_rm_msg_u16_bit_exact() -> None:
    rng = np.random.default_rng(999)
    masks = np.concatenate(
        [
            np.array([0, 0xFFFFFFFF, 0x55555555, 0xAAAAAAAA, 0x00FF00FF, 0xFF00FF00], dtype=np.uint32),
            np.uint32(1) << np.arange(32, dtype=np.uint32),
            rng.integers(0, 1 << 32, size=20000, dtype=np.uint32),
        ]
    )
    got = _c_mask_to_rm_msg_u16(masks)
    ref = _ref_c_mask_to_rm_msg_u16(masks)
    assert got.dtype == np.uint16
    assert np.array_equal(got, ref)

    # Empty & 2D shapes
    empty = _c_mask_to_rm_msg_u16(np.zeros((0,), dtype=np.uint32))
    assert empty.shape == (0,) and empty.dtype == np.uint16
    mat = masks[:64].reshape(4, 16)
    assert np.array_equal(_c_mask_to_rm_msg_u16(mat), _ref_c_mask_to_rm_msg_u16(mat))


def test_scatter_best_weighted_exact_first_tie_semantics() -> None:
    rng = np.random.default_rng(7777)

    def _run_case(vi: np.ndarray, d2: np.ndarray, init_d2: np.ndarray) -> None:
        b = len(init_d2)
        n = len(vi)
        z_cand = rng.integers(0, 4, size=(n, 32), dtype=np.int64)
        vm_cand = rng.integers(0, 32, size=(n,), dtype=np.uint8)
        cm_cand = rng.integers(0, 1 << 32, size=(n,), dtype=np.uint32)

        # Reference sequential loop
        r_d2 = init_d2.copy()
        r_z = np.zeros((b, 32), dtype=np.int64)
        r_h = np.zeros((b,), dtype=np.uint8)
        r_m = np.zeros((b,), dtype=np.uint8)
        r_cm = np.zeros((b,), dtype=np.uint32)
        for pos in range(n):
            v_i = int(vi[pos])
            if float(d2[pos]) < float(r_d2[v_i]):
                r_d2[v_i] = d2[pos]
                r_z[v_i] = z_cand[pos]
                r_h[v_i] = 1
                r_m[v_i] = vm_cand[pos]
                r_cm[v_i] = cm_cand[pos]

        # Vectorized zero-loop scatter
        g_d2 = init_d2.copy()
        g_z = np.zeros((b, 32), dtype=np.int64)
        g_h = np.zeros((b,), dtype=np.uint8)
        g_m = np.zeros((b,), dtype=np.uint8)
        g_cm = np.zeros((b,), dtype=np.uint32)
        _scatter_best_weighted(
            vi, d2, z_cand, vm_cand, cm_cand,
            half_val=1, cur_best_d2=g_d2, cur_best_z=g_z,
            cur_best_h=g_h, cur_best_m=g_m, cur_best_cmask=g_cm,
        )
        assert np.array_equal(g_d2, r_d2)
        assert np.array_equal(g_z, r_z)
        assert np.array_equal(g_h, r_h)
        assert np.array_equal(g_m, r_m)
        assert np.array_equal(g_cm, r_cm)

    # Empty, single, strictly increasing unique, unsorted unique, duplicate ties, NaN candidates
    _run_case(np.array([], dtype=np.intp), np.array([], dtype=np.float64), np.full(8, 5.0))
    _run_case(np.array([3], dtype=np.intp), np.array([1.0]), np.full(8, 5.0))
    _run_case(np.array([1, 3, 6], dtype=np.intp), np.array([2.0, 1.0, 3.0]), np.full(8, 5.0))
    _run_case(np.array([6, 1, 3], dtype=np.intp), np.array([2.0, 1.0, 3.0]), np.full(8, 5.0))
    # Exact tie on duplicate vi=2: earliest (pos=0) MUST win!
    _run_case(
        np.array([2, 2, 2, 5, 5, 2, 0], dtype=np.intp),
        np.array([1.5, 1.5, 2.0, np.nan, 4.0, 1.5, 5.0]),
        np.full(8, 5.0),
    )
    # Random stress with many collisions & ties
    vi_r = rng.integers(0, 16, size=200, dtype=np.intp)
    d2_r = rng.choice([0.5, 1.0, 1.5, 2.0, 5.0, 10.0], size=200)
    _run_case(vi_r, d2_r, np.full(16, 4.0))


# ---------------------------------------------------------------------------
# 3. Exact Parity Against Unvectorized Reference (Standard, Warped, R4, R5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kappa", [1.0, 100.0, 1000.0])
@pytest.mark.parametrize("symmetric", [True, False])
def test_nearest_l5_r4_weighted_exact_parity(kappa: float, symmetric: bool) -> None:
    rng = np.random.default_rng(int(10000 + kappa * 7 + int(symmetric)))
    n = 256
    v = rng.standard_normal((n, 32)) * 3.5 + (0.0 if symmetric else 7.5)
    om = _make_aniso_om(rng, n, kappa)
    sh0 = -7.5 if symmetric else 0.0

    y_got, z_got, h_got, m_got, a_got = _nearest_l5_r4_bounded_weighted_cpu(v, om, symmetric=symmetric)
    y_ref, z_ref, h_ref, m_ref, a_ref = _ref_nearest_l5_weighted_cpu(
        v, om, box_bits=4, c_z1=8.0, c_z2=0.0, sh0=sh0
    )
    _assert_valid_l5_output(y_got, z_got, h_got, m_got, a_got, z_max=3, z_coords=None, sh0=sh0)

    d2_got = np.sum(om * ((v - y_got) ** 2), axis=1)
    d2_ref = np.sum(om * ((v - y_ref) ** 2), axis=1)
    assert float(np.max(d2_got - d2_ref)) <= 0.0
    assert float(np.max(np.abs(d2_got - d2_ref))) == 0.0
    assert np.array_equal(z_got, z_ref)
    assert np.array_equal(h_got, h_ref)
    assert np.array_equal(m_got, m_ref)
    assert np.array_equal(a_got, a_ref)


@pytest.mark.parametrize("box_bits", [4, 5])
@pytest.mark.parametrize("mode_idx", [0, 1, -1])  # 0/1 = dual_grid warped, -1 = standard
@pytest.mark.parametrize("kappa", [1.0, 100.0])
def test_nearest_l5_warped_weighted_exact_parity(box_bits: int, mode_idx: int, kappa: float) -> None:
    rng = np.random.default_rng(int(20000 + box_bits * 100 + (mode_idx + 2) * 10 + kappa))
    n = 192
    scale = 3.5 if box_bits == 4 else 6.2
    v = rng.standard_normal((n, 32)) * scale
    om = _make_aniso_om(rng, n, kappa)
    z_max = (1 << (box_bits - 2)) - 1
    if mode_idx < 0:
        cz1, cz2, sh0 = 8.0, (16.0 if box_bits == 5 else 0.0), -0.5 * float((1 << box_bits) - 1)
    else:
        cz1, cz2, sh0 = l5_dual_grid_plane_params(box_bits)[mode_idx]
    z_coords = _warped_z_coords_f64(z_max, cz1, cz2)

    y_got, z_got, h_got, m_got, a_got = _nearest_l5_warped_weighted_cpu(
        v, om, box_bits=box_bits, c_z1=cz1, c_z2=cz2, sh0=sh0
    )
    y_ref, z_ref, h_ref, m_ref, a_ref = _ref_nearest_l5_weighted_cpu(
        v, om, box_bits=box_bits, c_z1=cz1, c_z2=cz2, sh0=sh0
    )
    _assert_valid_l5_output(y_got, z_got, h_got, m_got, a_got, z_max=z_max, z_coords=z_coords, sh0=sh0)

    d2_got = np.sum(om * ((v - y_got) ** 2), axis=1)
    d2_ref = np.sum(om * ((v - y_ref) ** 2), axis=1)
    assert float(np.max(d2_got - d2_ref)) <= 0.0
    assert float(np.max(np.abs(d2_got - d2_ref))) == 0.0
    assert np.array_equal(z_got, z_ref)
    assert np.array_equal(h_got, h_ref)
    assert np.array_equal(m_got, m_ref)
    assert np.array_equal(a_got, a_ref)


def test_weighted_l5_edge_cases_ties_degenerate_extreme_and_non_multiple_batches() -> None:
    rng = np.random.default_rng(314159)
    modes_r4 = l5_dual_grid_plane_params(4)
    modes_r5 = l5_dual_grid_plane_params(5)

    # 1. Exact ties & degenerate Hessians (0.0 weighted-MSE parity guaranteed)
    tie_cases: list[tuple[str, np.ndarray, np.ndarray, int, float, float, float]] = [
        ("zeros_sym", np.zeros((32, 32)), np.ones((32, 32)), 4, 8.0, 0.0, -7.5),
        ("zeros_asym", np.zeros((32, 32)), np.ones((32, 32)), 4, 8.0, 0.0, 0.0),
        ("midpoints_0.5_asym", np.full((32, 32), 0.5), np.ones((32, 32)), 4, 8.0, 0.0, 0.0),
        ("int_ties", rng.integers(-8, 9, size=(64, 32)).astype(np.float64), np.ones((64, 32)), 4, 8.0, 0.0, -7.5),
        ("half_int_ties", rng.integers(-16, 17, size=(64, 32)).astype(np.float64) * 0.5, np.ones((64, 32)), 4, 8.0, 0.0, -7.5),
        ("all_zero_om", rng.standard_normal((32, 32)) * 3.0, np.zeros((32, 32)), 4, 8.0, 0.0, -7.5),
        ("half_zero_om", rng.standard_normal((64, 32)) * 3.0, np.concatenate([np.zeros((64, 16)), np.ones((64, 16))], axis=1), 4, 8.0, 0.0, -7.5),
        ("warped_r4_zero_om", rng.standard_normal((32, 32)) * 3.5, np.zeros((32, 32)), 4, *modes_r4[1]),
        ("warped_r5_zero_om", rng.standard_normal((32, 32)) * 6.0, np.zeros((32, 32)), 5, *modes_r5[1]),
    ]
    for name, v, om, r, cz1, cz2, sh0 in tie_cases:
        z_max = (1 << (r - 2)) - 1
        zc = _warped_z_coords_f64(z_max, cz1, cz2)
        y_got, z_got, h_got, m_got, a_got = _nearest_l5_warped_weighted_cpu(
            v, om, box_bits=r, c_z1=cz1, c_z2=cz2, sh0=sh0
        )
        y_ref, _, _, _, _ = _ref_nearest_l5_weighted_cpu(v, om, box_bits=r, c_z1=cz1, c_z2=cz2, sh0=sh0)
        _assert_valid_l5_output(y_got, z_got, h_got, m_got, a_got, z_max=z_max, z_coords=zc, sh0=sh0)
        d2_got = np.sum(om * ((v - y_got) ** 2), axis=1)
        d2_ref = np.sum(om * ((v - y_ref) ** 2), axis=1)
        assert float(np.max(np.abs(d2_got - d2_ref))) == 0.0, f"{name} mismatch"

    # 2. Extreme row_max > 1e15 (standard R4, warped R4, warped R5, mixed 1e17 + 0.0 + 1e-10 batch)
    om_mix = _make_aniso_om(rng, 64, 1e6)
    om_mix[:16] *= 1e17
    om_mix[16:32] = 0.0
    om_mix[32:48] *= 1e-10
    v_mix = rng.standard_normal((64, 32)) * 3.5
    for r, (cz1, cz2, sh0) in ((4, (8.0, 0.0, -7.5)), (4, modes_r4[1]), (5, modes_r5[1])):
        z_max = (1 << (r - 2)) - 1
        zc = _warped_z_coords_f64(z_max, cz1, cz2)
        y_got, z_got, h_got, m_got, a_got = _nearest_l5_warped_weighted_cpu(
            v_mix, om_mix, box_bits=r, c_z1=cz1, c_z2=cz2, sh0=sh0
        )
        y_ref, _, _, _, _ = _ref_nearest_l5_weighted_cpu(v_mix, om_mix, box_bits=r, c_z1=cz1, c_z2=cz2, sh0=sh0)
        _assert_valid_l5_output(y_got, z_got, h_got, m_got, a_got, z_max=z_max, z_coords=zc, sh0=sh0)
        d2_got = np.sum(om_mix * ((v_mix - y_got) ** 2), axis=1)
        d2_ref = np.sum(om_mix * ((v_mix - y_ref) ** 2), axis=1)
        assert float(np.max(d2_got - d2_ref)) <= 1e-12
        assert float(np.max(np.abs(d2_got - d2_ref))) <= 1e-12

    # 3. Non-multiple batch counts, custom batch_size, 1D broadcast om_c, and 3D input shape
    for n in (0, 1, 2, 7, 31, 33, 511, 513):
        v_n = rng.standard_normal((n, 32)) * 3.5
        om_n = _make_aniso_om(rng, n, 100.0) if n > 0 else np.ones((0, 32))
        y_got, z_got, h_got, m_got, a_got = _nearest_l5_r4_bounded_weighted_cpu(
            v_n, om_n, symmetric=True, batch_size=13
        )
        _assert_valid_l5_output(y_got, z_got, h_got, m_got, a_got, z_max=3, z_coords=None, sh0=-7.5)
        if n > 0:
            y_ref, z_ref, h_ref, m_ref, a_ref = _ref_nearest_l5_weighted_cpu(
                v_n, om_n, box_bits=4, c_z1=8.0, c_z2=0.0, sh0=-7.5
            )
            assert np.array_equal(z_got, z_ref) and np.array_equal(h_got, h_ref)
            assert np.array_equal(m_got, m_ref) and np.array_equal(a_got, a_ref)

    # 1D broadcast om_c + 3D v
    v_3d = rng.standard_normal((2, 5, 32)) * 3.5
    om_1d = _make_aniso_om(rng, 1, 100.0)[0]
    y_3d, z_3d, h_3d, m_3d, a_3d = _nearest_l5_r4_bounded_weighted_cpu(v_3d, om_1d, symmetric=True)
    y_2d, z_2d, h_2d, m_2d, a_2d = _nearest_l5_r4_bounded_weighted_cpu(
        v_3d.reshape(-1, 32), np.broadcast_to(om_1d, (10, 32)), symmetric=True
    )
    assert np.array_equal(y_3d, y_2d) and np.array_equal(z_3d, z_2d)
    assert np.array_equal(h_3d, h_2d) and np.array_equal(m_3d, m_2d) and np.array_equal(a_3d, a_2d)

    # Direct _eval_weighted_b2_4x2_half call (including 0-row no-op)
    yb = rng.standard_normal((16, 32)) * 3.5 + 7.5
    omb = _make_aniso_om(rng, 16, 100.0)
    prep = _prep_l5_half_weighted_warped(yb, omb, z_max=3, z_coords=None)
    d2_g, z_g = np.full(16, np.inf), np.zeros((16, 32), dtype=np.int64)
    h_g, m_g, cm_g = np.zeros(16, dtype=np.uint8), np.zeros(16, dtype=np.uint8), np.zeros(16, dtype=np.uint32)
    _eval_weighted_b2_4x2_half(prep, half_val=0, cur_best_d2=d2_g, cur_best_z=z_g, cur_best_h=h_g, cur_best_m=m_g, cur_best_cmask=cm_g)
    d2_r, z_r = np.full(16, np.inf), np.zeros((16, 32), dtype=np.int64)
    h_r, m_r, cm_r = np.zeros(16, dtype=np.uint8), np.zeros(16, dtype=np.uint8), np.zeros(16, dtype=np.uint32)
    _ref_eval_b2_4x2_half(prep, half_val=0, cur_best_d2=d2_r, cur_best_z=z_r, cur_best_h=h_r, cur_best_m=m_r, cur_best_cmask=cm_r)
    assert float(np.max(np.abs(d2_g - d2_r))) == 0.0
    assert np.array_equal(z_g, z_r) and np.array_equal(m_g, m_r) and np.array_equal(cm_g, cm_r)

    prep_empty = _prep_l5_half_weighted_warped(np.zeros((0, 32)), np.ones((0, 32)), z_max=3, z_coords=None)
    _eval_weighted_b2_4x2_half(
        prep_empty, half_val=0, cur_best_d2=np.zeros((0,)), cur_best_z=np.zeros((0, 32), dtype=np.int64),
        cur_best_h=np.zeros((0,), dtype=np.uint8), cur_best_m=np.zeros((0,), dtype=np.uint8),
        cur_best_cmask=np.zeros((0,), dtype=np.uint32),
    )


# ---------------------------------------------------------------------------
# 4. End-to-End Quantize API Parity & Non-Multiple Shapes
# ---------------------------------------------------------------------------


def test_end_to_end_l5_weighted_quantizers_valid_and_anisotropic_gain() -> None:
    rng = np.random.default_rng(20261210)
    # Non-power-of-two 3D MoE shape: E=3, N=7, K=192 (3 groups of 64)
    w = (rng.standard_normal((3, 7, 192)) * 0.12).astype(np.float32)
    h_diag = np.exp(rng.standard_normal(192) * 2.2).astype(np.float32)

    fused_r4 = quantize_l5_r4_weighted_cvp(w, h_diag, symmetric=True, use_subgain=True, use_gpu=False)
    fused_r4_unw = quantize_l5_r4_weighted_cvp(w, None, symmetric=True, use_subgain=True, use_gpu=False)
    fused_r4_stk = quantize_l5_weighted_cvp_stacked(
        w, h_diag, box_bits=4, dual_grid=False, symmetric=True, use_subgain=True, use_gpu=False
    )
    assert np.array_equal(fused_r4, fused_r4_stk)
    assert fused_r4.shape == (3, 7, 18)

    p_r4, z_r4, _, _, _, _, _ = unpack_l5_fused_g64(fused_r4, box_bits=4)
    assert bool(np.all(is_in_l5_int(p_r4, k_level=5)))
    assert np.all((z_r4 >= 0) & (z_r4 <= 3))

    deq_w = dequantize_l5_fused_g64_np(fused_r4, box_bits=4, symmetric=True, use_subgain=True)
    deq_u = dequantize_l5_fused_g64_np(fused_r4_unw, box_bits=4, symmetric=True, use_subgain=True)
    assert weighted_h_error(w, deq_w, h_diag) < weighted_h_error(w, deq_u, h_diag) * 0.65

    for box_bits in (4, 5):
        fused_dg = quantize_l5_weighted_cvp_stacked(
            w, h_diag, box_bits=box_bits, dual_grid=True, symmetric=True, use_subgain=True, use_gpu=False
        )
        p_dg, z_dg, _, _, _, sc_dg, _ = unpack_l5_fused_g64(fused_dg, box_bits=box_bits, dual_grid=True)
        assert bool(np.all(is_in_l5_int(p_dg, k_level=5)))
        assert np.all((z_dg >= 0) & (z_dg <= (1 << (box_bits - 2)) - 1))
        assert np.all(sc_dg.astype(np.float64) >= 0.0)

    # use_subgain=False coverage across R4 (quantize_l5_r4_weighted_cvp) and R4/R5 stacked (std & dual_grid)
    fused_r4_nosg = quantize_l5_r4_weighted_cvp(w[0], h_diag, symmetric=True, use_subgain=False, use_gpu=False)
    p_nsg, z_nsg, _, _, _, _, q_nsg = unpack_l5_fused_g64(fused_r4_nosg, box_bits=4)
    assert bool(np.all(is_in_l5_int(p_nsg, k_level=5)))
    assert np.all((z_nsg >= 0) & (z_nsg <= 3))
    assert np.all(q_nsg == 0)

    for box_bits in (4, 5):
        for dual_grid in (False, True):
            fused_nosg = quantize_l5_weighted_cvp_stacked(
                w[0], h_diag, box_bits=box_bits, dual_grid=dual_grid, symmetric=True, use_subgain=False, use_gpu=False
            )
            p_s, z_s, _, _, _, sc_s, q_s = unpack_l5_fused_g64(fused_nosg, box_bits=box_bits, dual_grid=dual_grid)
            assert bool(np.all(is_in_l5_int(p_s, k_level=5)))
            assert np.all((z_s >= 0) & (z_s <= (1 << (box_bits - 2)) - 1))
            assert np.all(q_s == 0)
            if dual_grid:
                assert np.all(sc_s.astype(np.float64) >= 0.0)


@pytest.mark.parametrize("kappa", [1.0, 100.0])
@pytest.mark.parametrize("sh0", [-3.5, 0.0])
def test_nearest_l5_warped_weighted_box_bits_3_exact_parity(kappa: float, sh0: float) -> None:
    rng = np.random.default_rng(int(40000 + kappa * 13 + (1 if sh0 == 0.0 else 0)))
    n = 128
    v = rng.standard_normal((n, 32)) * 2.0 + (0.0 if sh0 != 0.0 else 3.5)
    om = _make_aniso_om(rng, n, kappa)

    y_got, z_got, h_got, m_got, a_got = _nearest_l5_warped_weighted_cpu(
        v, om, box_bits=3, c_z1=8.0, c_z2=0.0, sh0=sh0
    )
    y_ref, z_ref, h_ref, m_ref, a_ref = _ref_nearest_l5_weighted_cpu(
        v, om, box_bits=3, c_z1=8.0, c_z2=0.0, sh0=sh0
    )
    _assert_valid_l5_output(y_got, z_got, h_got, m_got, a_got, z_max=1, z_coords=None, sh0=sh0)

    d2_got = np.sum(om * ((v - y_got) ** 2), axis=1)
    d2_ref = np.sum(om * ((v - y_ref) ** 2), axis=1)
    assert float(np.max(d2_got - d2_ref)) <= 0.0
    assert float(np.max(np.abs(d2_got - d2_ref))) == 0.0
    assert np.array_equal(z_got, z_ref) and np.array_equal(h_got, h_ref)
    assert np.array_equal(m_got, m_ref) and np.array_equal(a_got, a_ref)


# ---------------------------------------------------------------------------
# 5. Fail-Closed NaN / Inf / Negative / Bool / Complex / Overflow / Shape Rejection
# ---------------------------------------------------------------------------


def test_weighted_l5_fail_closed_input_rejection() -> None:
    v_ok = np.zeros((4, 32), dtype=np.float64)
    om_ok = np.ones((4, 32), dtype=np.float64)

    for bad_val in (np.nan, np.inf, -np.inf):
        v_bad = v_ok.copy()
        v_bad[1, 7] = bad_val
        with pytest.raises(ValueError, match="finite"):
            _nearest_l5_r4_bounded_weighted_cpu(v_bad, om_ok)
        with pytest.raises(ValueError, match="finite"):
            _nearest_l5_warped_weighted_cpu(v_bad, om_ok, box_bits=4, c_z1=7.0, c_z2=0.0, sh0=-7.0)

        om_bad = om_ok.copy()
        om_bad[2, 3] = bad_val
        with pytest.raises(ValueError, match="finite non-negative"):
            _nearest_l5_r4_bounded_weighted_cpu(v_ok, om_bad)

    om_neg = om_ok.copy()
    om_neg[0, 0] = -1e-6
    with pytest.raises(ValueError, match="finite non-negative"):
        _nearest_l5_r4_bounded_weighted_cpu(v_ok, om_neg)

    # Empty-batch (0, 32) MUST STILL validate unbroadcast om_c (P1-1)
    v_empty = np.zeros((0, 32), dtype=np.float64)
    for bad_om in (
        np.full((32,), np.nan),
        np.full((32,), np.inf),
        np.full((32,), -1.0),
        np.full((1, 32), -0.5),
        np.ones((32,), dtype=bool),
        np.ones((32,), dtype=np.complex128),
        np.ones((3, 32), dtype=np.float64),
    ):
        with pytest.raises(ValueError):
            _nearest_l5_r4_bounded_weighted_cpu(v_empty, bad_om)

    # Warning-free overflow rejection (both direct L0 overflow and near-FLT64_MAX prep overflow)
    for v_ov in (np.full((2, 32), 1e200, dtype=np.float64), np.full((2, 32), 2.0e153, dtype=np.float64)):
        with pytest.raises(ValueError, match="overflows float64"):
            _nearest_l5_r4_bounded_weighted_cpu(v_ov, np.ones((2, 32)))
        with pytest.raises(ValueError, match="overflows float64"):
            _nearest_l5_warped_weighted_cpu(v_ov, np.ones((2, 32)), box_bits=4, c_z1=7.0, c_z2=0.0, sh0=-7.0)
        with pytest.raises(ValueError, match="overflows float64"):
            _nearest_l5_warped_weighted_cpu(v_ov, np.ones((2, 32)), box_bits=5, c_z1=7.0, c_z2=14.0, sh0=-14.0)
    with pytest.raises(ValueError, match="overflows float64"):
        _nearest_l5_r4_bounded_weighted_cpu(np.full((2, 32), 1e200, dtype=np.float64), np.zeros((2, 32)))

    # Warped z_coords overflow rejection on BOTH non-empty and empty batches (warning-free under -W error)
    for v_in, om_in in ((v_ok, om_ok), (v_empty, np.ones((32,), dtype=np.float64))):
        with pytest.raises(ValueError, match="Warped z-coordinates overflow float64"):
            _nearest_l5_warped_weighted_cpu(
                v_in, om_in, box_bits=5, c_z1=0.9e308, c_z2=0.9e308, sh0=-15.5
            )
        with pytest.raises(ValueError, match="Warped z-coordinates overflow float64"):
            _nearest_l5_warped_weighted_cpu(
                v_in, om_in, box_bits=5, c_z1=-0.9e308, c_z2=-0.9e308, sh0=-15.5
            )

    # Scalar & type fail-closed checks: batch_size, box_bits, c_z1, c_z2, sh0 (allowlist)
    for bad_bs in (0, -4, True, False, np.bool_(True), 16.0, 1.5, "16", None, np.array(16)):
        with pytest.raises(ValueError, match="batch_size"):
            _nearest_l5_r4_bounded_weighted_cpu(v_ok, om_ok, batch_size=bad_bs)  # type: ignore[arg-type]

    for bad_bits in (2, 6, True, False, np.bool_(True), 4.0, 4.5, "4", None, np.array(4)):
        with pytest.raises(ValueError, match="box_bits"):
            _nearest_l5_warped_weighted_cpu(
                v_ok, om_ok, box_bits=bad_bits, c_z1=8.0, c_z2=0.0, sh0=-7.5  # type: ignore[arg-type]
            )

    bad_scalars = (
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        np.bool_(True),
        1.0 + 2.0j,
        np.array(True),
        np.array(1.0),
        "1.0",
        None,
    )
    for bad_cz in bad_scalars:
        with pytest.raises(ValueError, match="c_z1"):
            _nearest_l5_warped_weighted_cpu(
                v_ok, om_ok, box_bits=4, c_z1=bad_cz, c_z2=0.0, sh0=-7.5  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="c_z2"):
            _nearest_l5_warped_weighted_cpu(
                v_ok, om_ok, box_bits=4, c_z1=8.0, c_z2=bad_cz, sh0=-7.5  # type: ignore[arg-type]
            )

    for bad_sh0 in bad_scalars:
        with pytest.raises(ValueError, match="sh0"):
            _nearest_l5_warped_weighted_cpu(
                v_ok, om_ok, box_bits=4, c_z1=8.0, c_z2=0.0, sh0=bad_sh0  # type: ignore[arg-type]
            )

    # Strict numeric array allowlist rejection: bool, complex, string, object-bool, object-float
    for bad_arr in (
        np.ones((4, 32), dtype=bool),
        np.ones((4, 32), dtype=np.complex128),
        np.full((4, 32), "1.0"),
        np.full((4, 32), True, dtype=object),
        np.full((4, 32), 1.0, dtype=object),
    ):
        with pytest.raises(ValueError, match="real numeric"):
            _nearest_l5_r4_bounded_weighted_cpu(bad_arr, om_ok)
        with pytest.raises(ValueError, match="real numeric"):
            _nearest_l5_r4_bounded_weighted_cpu(v_ok, bad_arr)
        with pytest.raises(ValueError, match="real numeric"):
            wc._to_numpy_f64(bad_arr)

    with pytest.raises(ValueError, match="last dim 32"):
        _nearest_l5_r4_bounded_weighted_cpu(np.zeros((4, 16)), np.ones((4, 16)))
    with pytest.raises(ValueError, match="not broadcastable"):
        _nearest_l5_r4_bounded_weighted_cpu(v_ok, np.ones((3, 32)))

    # End-to-end quantize functions fail closed on NaN/Inf/bool/complex/string/object weights, box_bits, alpha_grid
    w_ok = np.zeros((2, 64), dtype=np.float32)
    w_empty = np.zeros((0, 64), dtype=np.float32)
    h_ok = np.ones((64,), dtype=np.float32)
    for bad_val in (np.nan, np.inf, -np.inf):
        w_bad = w_ok.copy()
        w_bad[0, 12] = bad_val
        with pytest.raises(ValueError, match="finite"):
            quantize_l5_r4_weighted_cvp(w_bad, h_ok, use_gpu=False)
        with pytest.raises(ValueError, match="finite"):
            quantize_l5_weighted_cvp_stacked(w_bad, h_ok, box_bits=4, dual_grid=True, use_gpu=False)

    for bad_w in (
        np.ones((2, 64), dtype=bool),
        np.zeros((0, 64), dtype=bool),
        np.ones((2, 64), dtype=np.complex64),
        np.zeros((0, 64), dtype=np.complex128),
        np.full((2, 64), "0.5"),
        np.full((2, 64), True, dtype=object),
    ):
        with pytest.raises(ValueError, match="real numeric"):
            quantize_l5_r4_weighted_cvp(bad_w, h_ok, use_gpu=False)
        with pytest.raises(ValueError, match="real numeric"):
            quantize_l5_weighted_cvp_stacked(bad_w, h_ok, box_bits=4, dual_grid=True, use_gpu=False)

    for bad_bits in (3, 6, True, False, np.bool_(True), 4.0, 4.5, "4", None):
        with pytest.raises(ValueError, match="box_bits"):
            quantize_l5_weighted_cvp_stacked(
                w_ok, h_ok, box_bits=bad_bits, dual_grid=False, use_gpu=False  # type: ignore[arg-type]
            )

    for w_in in (w_ok, w_empty):
        for bad_grid in (
            (),
            (True,),
            (np.bool_(False),),
            (float("nan"),),
            (float("inf"),),
            (float("-inf"),),
            ("3.5",),
            (None,),
            (np.array(3.5),),
            (1.0 + 0.0j,),
        ):
            with pytest.raises(ValueError, match="alpha_grid"):
                quantize_l5_r4_weighted_cvp(w_in, h_ok, alpha_grid=bad_grid, use_gpu=False)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="alpha_grid"):
                quantize_l5_weighted_cvp_stacked(
                    w_in, h_ok, box_bits=4, dual_grid=True, alpha_grid=bad_grid, use_gpu=False  # type: ignore[arg-type]
                )


def test_weighted_l5_non_contiguous_strided_fortran_transposed_and_readonly_layouts() -> None:
    """Verify bit-exact parity across F-order, transposed, strided, negative-stride, and read-only arrays."""
    rng = np.random.default_rng(20261211)
    modes_r4 = l5_dual_grid_plane_params(4)
    modes_r5 = l5_dual_grid_plane_params(5)

    # Direct _pack_lsb_u32 layout stress
    z_c = rng.integers(0, 8, size=(17, 32), dtype=np.int64)
    ref_pack = wc._pack_lsb_u32(z_c)
    z_f = np.asfortranarray(z_c)
    z_t = np.ascontiguousarray(z_c.T).T
    z_strided = np.repeat(np.repeat(z_c, 2, axis=0), 2, axis=1)[::2, ::2]
    z_neg = z_c[::-1, ::-1].copy()[::-1, ::-1]
    z_ro = z_c.copy()
    z_ro.setflags(write=False)
    for variant in (z_f, z_t, z_strided, z_neg, z_ro):
        got_pack = wc._pack_lsb_u32(variant)
        assert got_pack.dtype == np.uint32
        assert np.array_equal(got_pack, ref_pack)

    # End-to-end solver parity across box_bits in {3, 4, 5}, standard & warped, all 5 memory layouts
    configs = [
        (3, 8.0, 0.0, -3.5, 2.0),
        (4, 8.0, 0.0, -7.5, 3.5),
        (4, *modes_r4[1], 3.5),
        (5, 8.0, 16.0, -15.5, 6.2),
        (5, *modes_r5[1], 6.2),
    ]
    for box_bits, cz1, cz2, sh0, scale in configs:
        v_c = np.ascontiguousarray(rng.standard_normal((24, 32)) * scale, dtype=np.float64)
        om_c = np.ascontiguousarray(_make_aniso_om(rng, 24, 100.0), dtype=np.float64)
        z_max = (1 << (box_bits - 2)) - 1
        zc = _warped_z_coords_f64(z_max, cz1, cz2)
        y_ref, z_ref, h_ref, m_ref, a_ref = _nearest_l5_warped_weighted_cpu(
            v_c, om_c, box_bits=box_bits, c_z1=cz1, c_z2=cz2, sh0=sh0
        )

        def _make_variants(arr: np.ndarray) -> list[tuple[str, np.ndarray]]:
            a_f = np.asfortranarray(arr)
            a_t = np.ascontiguousarray(arr.T).T
            a_s = np.repeat(np.repeat(arr, 2, axis=0), 2, axis=1)[::2, ::2]
            a_n = arr[::-1, ::-1].copy()[::-1, ::-1]
            a_ro = arr.copy()
            a_ro.setflags(write=False)
            return [("F", a_f), ("T", a_t), ("strided", a_s), ("neg_stride", a_n), ("readonly", a_ro)]

        for (lname, v_var), (_, om_var) in zip(_make_variants(v_c), _make_variants(om_c), strict=True):
            y_g, z_g, h_g, m_g, a_g = _nearest_l5_warped_weighted_cpu(
                v_var, om_var, box_bits=box_bits, c_z1=cz1, c_z2=cz2, sh0=sh0
            )
            _assert_valid_l5_output(y_g, z_g, h_g, m_g, a_g, z_max=z_max, z_coords=zc, sh0=sh0)
            assert np.array_equal(y_g, y_ref), f"box_bits={box_bits} layout={lname} y mismatch"
            assert np.array_equal(z_g, z_ref), f"box_bits={box_bits} layout={lname} z mismatch"
            assert np.array_equal(h_g, h_ref), f"box_bits={box_bits} layout={lname} h mismatch"
            assert np.array_equal(m_g, m_ref), f"box_bits={box_bits} layout={lname} m mismatch"
            assert np.array_equal(a_g, a_ref), f"box_bits={box_bits} layout={lname} a mismatch"

        if box_bits == 4 and zc is None:
            for lname, v_var in _make_variants(v_c):
                y_r4, z_r4, h_r4, m_r4, a_r4 = _nearest_l5_r4_bounded_weighted_cpu(v_var, np.asfortranarray(om_c))
                assert np.array_equal(y_r4, y_ref) and np.array_equal(z_r4, z_ref)
                assert np.array_equal(h_r4, h_ref) and np.array_equal(m_r4, m_ref) and np.array_equal(a_r4, a_ref)
