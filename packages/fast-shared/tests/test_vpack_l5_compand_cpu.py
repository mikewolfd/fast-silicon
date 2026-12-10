"""100% CPU-only unit tests for `.vpack v3` `l5_r4` Zero-Byte Dual-Grid Companding (`fs-mlla`).

Covers:
  1. Companding spec & LUT invariants (`none`, `dg_55_75`, `dg_65_75`; `1a` / `4a`; rejected killed 0-bit modes).
  2. Bit-exact `pack_l5_r4_codes_np` / `unpack_l5_r4_codes_np` round-trip at `11 u32 / 128D` (+0 B overhead).
  3. Exact CPU encoder -> dequantizer -> `l5_r4_score_dense_cpu` identity (`<= 1e-5`), adversarial `N=0/1/133`
     and zero-vector safety, and verified VecSQNR gain over legacy uniform `c_z1=8.0`.
  4. `.vpack v3` backward compatibility (legacy omitted `"l5CompandMode"` defaults to `"none"`), dual-grid
     header persistence, zero-copy `mmap` auto-dispatch across Dense, MaxSim, `reconstruct_vector`,
     inline & sidecar FP16 rerank, `vector_space`, and `fallback_to_e8=True` degradation.
  5. Fail-closed validation & zero FD/mmap leak on corrupted `"l5CompandMode"` headers.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any, Callable

import numpy as np
import pytest

from fast_shared.vpack_compressed import (
    CompressedVPackIndex,
    EMB2_Q512_QR_VECTOR_SPACE,
    L5_DIM,
    L5_R4_DEFAULT_ALPHA_MODE,
    L5_R4_DEFAULT_COMPAND_MODE,
    L5_R4_WORDS_PER_128D,
    VALID_L5_R4_ALPHA_MODES,
    VALID_L5_R4_COMPAND_MODES,
    VPACK_MAGIC,
    dequantize_l5_r4,
    encode_l5_r4,
    fwht128x2,
    l2_normalize_f32,
    l5_r4_compand_spec,
    l5_r4_score_dense_cpu,
    l5_r4_shift_base,
    l5_r4_subgain_lut,
    l5_r4_words_per_vec,
    open_vpack_v3,
    pack_l5_r4_codes_np,
    prepare_queries_cpu,
    unpack_l5_r4_codes_np,
    validate_l5_r4_alpha_mode,
    validate_l5_r4_compand_mode,
    write_vpack_v3,
)


def _rewrite_v3_header(src_bytes: bytes, mutator: Callable[[dict[str, Any]], None]) -> bytes:
    """Mutate a `.vpack v3` JSON header and shift section offsets to preserve 64-byte alignment."""
    orig_hlen = struct.unpack("<Q", src_bytes[8:16])[0]
    hdr = json.loads(src_bytes[16 : 16 + orig_hlen].decode("utf-8"))
    orig_body = (len(VPACK_MAGIC) + 8 + orig_hlen + 63) & ~63
    mutator(hdr)
    for _ in range(8):
        h_bytes = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
        new_body = (len(VPACK_MAGIC) + 8 + len(h_bytes) + 63) & ~63
        delta = new_body - orig_body
        if delta == 0:
            break
        for meta in hdr.get("sections", {}).values():
            if isinstance(meta, dict) and isinstance(meta.get("offset"), int):
                meta["offset"] += delta
        orig_body = new_body
    h_bytes = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    final_body = (len(VPACK_MAGIC) + 8 + len(h_bytes) + 63) & ~63
    pad = final_body - (len(VPACK_MAGIC) + 8 + len(h_bytes))
    orig_hlen_raw = struct.unpack("<Q", src_bytes[8:16])[0]
    orig_body_raw = (len(VPACK_MAGIC) + 8 + orig_hlen_raw + 63) & ~63
    return VPACK_MAGIC + struct.pack("<Q", len(h_bytes)) + h_bytes + (b"\x00" * pad) + src_bytes[orig_body_raw:]


def _make_embeddings(n: int, dim: int, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eig = np.arange(1, dim + 1, dtype=np.float32) ** np.float32(-0.45)
    dc = rng.standard_normal(dim).astype(np.float32)
    dc /= np.linalg.norm(dc)
    raw = rng.standard_normal((n, dim)).astype(np.float32) * eig[None, :]
    return l2_normalize_f32(np.float32(0.45) * dc[None, :] + raw)


def _vec_sqnr_db(x: np.ndarray, x_hat: np.ndarray) -> float:
    sig = float(np.sum(x.astype(np.float64) ** 2))
    err = float(np.sum((x.astype(np.float64) - x_hat.astype(np.float64)) ** 2))
    return float(10.0 * np.log10(max(sig, 1e-30) / max(err, 1e-30)))


def test_l5_r4_compand_spec_and_lut_invariants() -> None:
    """Verify promoted dual-grid profiles, LUT centering, and strict rejection of killed 0-bit modes."""
    assert L5_R4_DEFAULT_COMPAND_MODE == "dg_55_75"
    assert L5_R4_DEFAULT_ALPHA_MODE == "1a"
    assert VALID_L5_R4_COMPAND_MODES == frozenset({"none", "dg_55_75", "dg_65_75"})
    assert VALID_L5_R4_ALPHA_MODES == frozenset({"1a", "4a"})

    s_none = l5_r4_compand_spec("none")
    assert not s_none.dual_grid
    assert s_none.c_z1_mode0 == 8.0 and s_none.c_z1_mode1 == 8.0
    assert s_none.scale_mode0 == 1.0 and s_none.scale_mode1 == 1.0

    s_55 = l5_r4_compand_spec("dg_55_75")
    assert s_55.dual_grid
    assert s_55.c_z1_mode0 == 5.5 and s_55.c_z1_mode1 == 7.5
    assert s_55.alpha_mode0_1a == pytest.approx(2.92)
    assert s_55.alpha_mode1_1a == pytest.approx(3.53)
    assert s_55.scale_mode0 == pytest.approx(3.53 / 2.92)
    assert s_55.scale_mode1 == pytest.approx(1.0)
    assert len(s_55.alphas_mode0_4a) == 4 and len(s_55.alphas_mode1_4a) == 4

    s_65 = l5_r4_compand_spec("dg_65_75")
    assert s_65.dual_grid
    assert s_65.c_z1_mode0 == 6.5 and s_65.c_z1_mode1 == 7.5
    assert s_65.alpha_mode0_1a == pytest.approx(3.29)
    assert s_65.alpha_mode1_1a == pytest.approx(3.53)
    assert s_65.scale_mode0 == pytest.approx(3.53 / 3.29)
    assert s_65.scale_mode1 == pytest.approx(1.0)

    # Shift base exact formula: -(7 + c_z1) / 2 for symmetric=True, 0.0 for symmetric=False
    assert l5_r4_shift_base(True, c_z1=8.0) == pytest.approx(-7.5)
    assert l5_r4_shift_base(True, c_z1=7.5) == pytest.approx(-7.25)
    assert l5_r4_shift_base(True, c_z1=6.5) == pytest.approx(-6.75)
    assert l5_r4_shift_base(True, c_z1=5.5) == pytest.approx(-6.25)
    assert l5_r4_shift_base(False, c_z1=8.0) == 0.0

    # LUT shape, dtype, immutability, exact midpoints, and monotonicity per half
    lut_none = l5_r4_subgain_lut("none")
    assert lut_none.shape == (64,) and lut_none.dtype == np.float32 and not lut_none.flags.writeable
    assert float(lut_none[32]) == pytest.approx(1.0, abs=1e-7)
    assert bool(np.all(np.diff(lut_none) > 0.0))

    for cm, spec in (("dg_55_75", s_55), ("dg_65_75", s_65)):
        lut = l5_r4_subgain_lut(cm)
        assert lut.shape == (64,) and lut.dtype == np.float32 and not lut.flags.writeable
        assert float(lut[16]) == pytest.approx(spec.scale_mode0, rel=1e-6)
        assert float(lut[48]) == pytest.approx(spec.scale_mode1, rel=1e-6)
        assert bool(np.all(np.diff(lut[:32]) > 0.0))
        assert bool(np.all(np.diff(lut[32:]) > 0.0))

    # Strict rejection of invalid & permanently killed 0-bit modes
    for bad_cm in ("c70", "c75", "cz1_70", "fixed_70", "", " dg_55_75 ", None, True, 55):
        with pytest.raises(ValueError, match="compand_mode"):
            validate_l5_r4_compand_mode(bad_cm)  # type: ignore[arg-type]

    for bad_am in ("2a", "8a", "", " 1a ", None, 1, 4):
        with pytest.raises(ValueError, match="alpha_mode"):
            validate_l5_r4_alpha_mode(bad_am)  # type: ignore[arg-type]


@pytest.mark.parametrize("dim", [128, 384, 512, 768, 1024])
@pytest.mark.parametrize("n_vecs", [0, 1, 7, 133])
def test_l5_r4_dual_grid_pack_unpack_bit_exact_zero_extra_bytes(dim: int, n_vecs: int) -> None:
    """Verify `m4w` bit layout (`20..24` q5 + `25` mode, `26..30` q5 + `31` mode) round-trips bit-identically."""
    rng = np.random.default_rng(10_000 + dim * 17 + n_vecs)
    b = dim // L5_DIM
    g = b // 2

    z = rng.integers(0, 4, size=(n_vecs, b, L5_DIM), dtype=np.uint32)
    h = rng.integers(0, 2, size=(n_vecs, b), dtype=np.uint32)
    m = rng.integers(0, 32, size=(n_vecs, b), dtype=np.uint32)
    a = rng.integers(0, 65536, size=(n_vecs, b), dtype=np.uint32)
    q5 = rng.integers(0, 32, size=(n_vecs, g), dtype=np.uint32)
    mode_bits = rng.integers(0, 2, size=(n_vecs, g), dtype=np.uint32)

    packed = pack_l5_r4_codes_np(z, h, m, a, subgain_q6=q5, compand_mode_bits=mode_bits)
    assert packed.dtype == np.uint32
    assert packed.shape == (n_vecs, (dim // 128) * L5_R4_WORDS_PER_128D)
    assert packed.shape[1] == l5_r4_words_per_vec(dim)

    p_int, z_tilde, h_out, m_out, a_out, sg6_out = unpack_l5_r4_codes_np(packed)
    assert p_int.shape == (n_vecs, b, L5_DIM)
    np.testing.assert_array_equal(h_out, h)
    np.testing.assert_array_equal(m_out, m)
    np.testing.assert_array_equal(a_out, a)
    expected_sg6 = (mode_bits << np.uint32(5)) | q5
    np.testing.assert_array_equal(sg6_out, expected_sg6)
    np.testing.assert_array_equal((sg6_out >> np.uint32(5)) & np.uint32(1), mode_bits)
    np.testing.assert_array_equal(sg6_out & np.uint32(0x1F), q5)
    # Check z_msb (bit 1 of z) is preserved bit-for-bit across all 32 lanes
    np.testing.assert_array_equal((z_tilde >> np.uint32(1)) & np.uint32(1), (z >> np.uint32(1)) & np.uint32(1))
    # Check z_lsb on lanes 0..30 (lane 31 is parity-reconstructed)
    np.testing.assert_array_equal(z_tilde[..., :31] & np.uint32(1), z[..., :31] & np.uint32(1))

    if n_vecs > 0:
        # Verify explicit bit placement in raw `m4w` words
        m4w = packed[:, 2 * b + b // 2 :]
        np.testing.assert_array_equal((m4w >> np.uint32(20)) & np.uint32(0x1F), q5[:, 0::2])
        np.testing.assert_array_equal((m4w >> np.uint32(25)) & np.uint32(1), mode_bits[:, 0::2])
        np.testing.assert_array_equal((m4w >> np.uint32(26)) & np.uint32(0x1F), q5[:, 1::2])
        np.testing.assert_array_equal((m4w >> np.uint32(31)) & np.uint32(1), mode_bits[:, 1::2])


def test_pack_l5_r4_dual_grid_rejects_bad_ranges() -> None:
    z = np.zeros((2, 4, L5_DIM), dtype=np.uint32)
    h = np.zeros((2, 4), dtype=np.uint32)
    m = np.zeros((2, 4), dtype=np.uint32)
    a = np.zeros((2, 4), dtype=np.uint32)
    q5_bad = np.full((2, 2), 32, dtype=np.uint32)
    mb_ok = np.zeros((2, 2), dtype=np.uint32)
    with pytest.raises(ValueError, match="\\[0, 31\\]"):
        pack_l5_r4_codes_np(z, h, m, a, subgain_q6=q5_bad, compand_mode_bits=mb_ok)

    q5_ok = np.zeros((2, 2), dtype=np.uint32)
    mb_bad = np.full((2, 2), 2, dtype=np.uint32)
    with pytest.raises(ValueError, match="\\{0, 1\\}"):
        pack_l5_r4_codes_np(z, h, m, a, subgain_q6=q5_ok, compand_mode_bits=mb_bad)

    with pytest.raises(ValueError, match="compand_mode_bits shape"):
        pack_l5_r4_codes_np(z, h, m, a, subgain_q6=q5_ok, compand_mode_bits=np.zeros((2, 4), dtype=np.uint32))


@pytest.mark.parametrize("compand_mode", ["none", "dg_55_75", "dg_65_75"])
@pytest.mark.parametrize("alpha_mode", ["1a", "4a"])
@pytest.mark.parametrize("dim", [128, 384, 512, 768, 1024])
def test_l5_r4_compand_cpu_encode_dequant_score_exact_identity(
    compand_mode: str,
    alpha_mode: str,
    dim: int,
) -> None:
    """Verify exact mathematical parity (`<= 1e-5`) between `l5_r4_score_dense_cpu` and `dequantize_l5_r4`."""
    n_docs = 17
    n_q = 4
    docs = _make_embeddings(n_docs, dim, seed=2026 + dim)
    queries = _make_embeddings(n_q, dim, seed=4096 + dim)
    mu = np.mean(docs, axis=0, dtype=np.float64).astype(np.float32)
    r1 = np.ones(dim, dtype=np.float32)
    r2 = np.ones(dim, dtype=np.float32)
    d_c_rot = fwht128x2(docs - mu[None, :], r1, r2)
    d_c_rot[0] = 0.0  # adversarial zero-vector row

    q_rot, _, _, q_const = prepare_queries_cpu(queries, mu, r1, r2)

    codes, sb = encode_l5_r4(
        d_c_rot,
        encoder="B2_1x1",
        compand_mode=compand_mode,  # type: ignore[arg-type]
        alpha_mode=alpha_mode,  # type: ignore[arg-type]
        use_metal=False,
    )
    assert codes.shape == (n_docs, l5_r4_words_per_vec(dim))
    assert sb.shape == (n_docs, 2) and sb.dtype == np.float16
    assert bool(np.all(np.isfinite(sb)))
    assert float(sb[0, 0]) == 0.0 and float(sb[0, 1]) == 0.0

    d_hat, bias = dequantize_l5_r4(codes, sb, compand_mode=compand_mode)  # type: ignore[arg-type]
    assert d_hat.shape == (n_docs, dim) and d_hat.dtype == np.float32
    assert bias.shape == (n_docs,) and bias.dtype == np.float32
    np.testing.assert_allclose(d_hat[0], 0.0, atol=0.0)

    # Exact FP16 bias identity: bias == float16(-0.5 * ||d_hat||^2)
    expected_bias = (-0.5 * np.sum(d_hat.astype(np.float64) ** 2, axis=-1)).astype(np.float16).astype(np.float32)
    assert float(np.max(np.abs(bias - expected_bias))) <= 1e-4

    # Exact scorer identity vs FP32 matmul
    sc_cpu = l5_r4_score_dense_cpu(q_rot, q_const, codes, sb, compand_mode=compand_mode)  # type: ignore[arg-type]
    sc_ref = (q_const[:, None] + bias[None, :] + (q_rot @ d_hat.T)).astype(np.float32)
    assert sc_cpu.shape == (n_q, n_docs) and bool(np.all(np.isfinite(sc_cpu)))
    assert float(np.max(np.abs(sc_cpu - sc_ref))) <= 1e-5


def test_l5_r4_compand_cpu_sqnr_gain_mode_utilization_and_boundaries() -> None:
    """Verify dual-grid beats legacy `none` in VecSQNR, uses both modes, and handles `N=0/1/133` & `D=2048`."""
    dim = 384
    docs = _make_embeddings(96, dim, seed=20261208)
    mu = np.mean(docs, axis=0, dtype=np.float64).astype(np.float32)
    r1 = np.where((np.arange(dim) % 2) == 0, 1.0, -1.0).astype(np.float32)
    r2 = np.where(((np.arange(dim) // 3) % 2) == 0, 1.0, -1.0).astype(np.float32)
    d_rot = fwht128x2(docs - mu[None, :], r1, r2)

    c_base, sb_base = encode_l5_r4(d_rot, encoder="B2_4x2", compand_mode="none", alpha_mode="1a", use_metal=False)
    dh_base, _ = dequantize_l5_r4(c_base, sb_base, compand_mode="none")
    sqnr_base = _vec_sqnr_db(d_rot, dh_base)

    c_55_1a, sb_55_1a = encode_l5_r4(
        d_rot, encoder="B2_4x2", compand_mode="dg_55_75", alpha_mode="1a", use_metal=False
    )
    dh_55_1a, _ = dequantize_l5_r4(c_55_1a, sb_55_1a, compand_mode="dg_55_75")
    sqnr_55_1a = _vec_sqnr_db(d_rot, dh_55_1a)

    c_55_4a, sb_55_4a = encode_l5_r4(
        d_rot, encoder="B2_4x2", compand_mode="dg_55_75", alpha_mode="4a", use_metal=False
    )
    dh_55_4a, _ = dequantize_l5_r4(c_55_4a, sb_55_4a, compand_mode="dg_55_75")
    sqnr_55_4a = _vec_sqnr_db(d_rot, dh_55_4a)

    c_65_1a, sb_65_1a = encode_l5_r4(
        d_rot, encoder="B2_4x2", compand_mode="dg_65_75", alpha_mode="1a", use_metal=False
    )
    dh_65_1a, _ = dequantize_l5_r4(c_65_1a, sb_65_1a, compand_mode="dg_65_75")
    sqnr_65_1a = _vec_sqnr_db(d_rot, dh_65_1a)

    assert sqnr_55_1a - sqnr_base >= 0.12, f"Expected >=+0.12 dB gain for dg_55_75 1a: {sqnr_base:.3f} -> {sqnr_55_1a:.3f}"
    assert sqnr_55_4a - sqnr_base >= 0.28, f"Expected >=+0.28 dB gain for dg_55_75 4a: {sqnr_base:.3f} -> {sqnr_55_4a:.3f}"
    assert sqnr_65_1a > sqnr_base, f"Expected positive gain for dg_65_75 1a: {sqnr_base:.3f} -> {sqnr_65_1a:.3f}"

    # Verify both mode-0 and mode-1 bits are meaningfully utilized in dual-grid encodings
    for codes in (c_55_1a, c_55_4a, c_65_1a):
        _, _, _, _, _, sg6 = unpack_l5_r4_codes_np(codes)
        m_frac = float(np.mean((sg6 >> np.uint32(5)) & np.uint32(1)))
        assert 0.05 < m_frac < 0.95, f"Expected balanced mode utilization, got mean mode1={m_frac:.3f}"

    # Verify `dg_65_75` preserves high `z_msb` vs `sign(x_rot)` progressive 1-bit screening agreement
    # and stays markedly closer to baseline than full-scan `dg_55_75`
    _, zt_55, _, _, _, _ = unpack_l5_r4_codes_np(c_55_1a)
    _, zt_65, _, _, _, _ = unpack_l5_r4_codes_np(c_65_1a)
    z_msb_55 = ((zt_55 >> np.uint32(1)) & np.uint32(1)).reshape(d_rot.shape)
    z_msb_65 = ((zt_65 >> np.uint32(1)) & np.uint32(1)).reshape(d_rot.shape)
    sign_agree_55 = float(np.mean(z_msb_55 == (d_rot >= 0.0)))
    sign_agree_65 = float(np.mean(z_msb_65 == (d_rot >= 0.0)))
    assert sign_agree_65 >= 0.91, f"Expected dg_65_75 z_msb sign agreement >= 0.91, got {sign_agree_65:.4f}"
    assert sign_agree_65 > sign_agree_55 + 0.03, (
        f"Expected dg_65_75 ({sign_agree_65:.4f}) to preserve z_msb better than dg_55_75 ({sign_agree_55:.4f})"
    )

    # Adversarial boundaries: N=0, N=1, N=133, and high-dim D=2048 (`bsep_tg` dim)
    for n_adv, d_adv in ((0, 384), (1, 512), (133, 128), (3, 2048)):
        x_adv = _make_embeddings(n_adv, d_adv, seed=777 + n_adv + d_adv) if n_adv > 0 else np.empty((0, d_adv), dtype=np.float32)
        if n_adv > 0:
            x_adv[0] = 0.0
        c_adv, sb_adv = encode_l5_r4(
            x_adv, encoder="B2_1x1", compand_mode="dg_55_75", alpha_mode="1a", use_metal=False
        )
        assert c_adv.shape == (n_adv, l5_r4_words_per_vec(d_adv))
        assert sb_adv.shape == (n_adv, 2) and bool(np.all(np.isfinite(sb_adv)))
        q_adv = np.ones((2, d_adv), dtype=np.float32) * np.float32(0.05)
        qc_adv = np.zeros((2,), dtype=np.float32)
        sc_adv = l5_r4_score_dense_cpu(q_adv, qc_adv, c_adv, sb_adv, compand_mode="dg_55_75")
        assert sc_adv.shape == (2, n_adv) and bool(np.all(np.isfinite(sc_adv)))


@pytest.mark.parametrize("compand_mode", ["none", "dg_55_75", "dg_65_75"])
@pytest.mark.parametrize("rerank_sidecar", [False, True])
def test_vpack_v3_l5_compand_write_open_dense_maxsim_and_compat(
    tmp_path: Path,
    compand_mode: str,
    rerank_sidecar: bool,
) -> None:
    """Verify `.vpack v3` round-trip persistence, zero-byte overhead, Dense/MaxSim auto-dispatch, & legacy compat."""
    dim = 512
    n_docs = 24
    docs = _make_embeddings(n_docs, dim, seed=9001)
    queries = _make_embeddings(4, dim, seed=9002)
    rids = [[200 + i] for i in range(n_docs)]

    cidx_base = CompressedVPackIndex.build(
        docs,
        codec="l5_r4",
        include_rerank_fp16=False,
        l5_encoder="B2_1x1",
        l5_compand_mode="none",
        use_metal=False,
    )
    cidx = CompressedVPackIndex.build(
        docs,
        codec="l5_r4",
        include_rerank_fp16=True,
        l5_encoder="B2_1x1",
        l5_compand_mode=compand_mode,  # type: ignore[arg-type]
        l5_alpha_mode="1a",
        use_metal=False,
        vector_space=EMB2_Q512_QR_VECTOR_SPACE,
    )
    assert cidx.l5_compand_mode == compand_mode
    # Stage-1 compressed hot bytes MUST be 100% identical (+0 B!)
    assert cidx.nbytes == cidx_base.nbytes

    sc_mem = cidx.score_dense(queries, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
    ti_mem, ts_mem = cidx.search_dense(
        queries, k=5, rerank_top_r=12, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE
    )
    # Also test Stage-1-only compressed reconstruction (dequantize_l5_r4 with compand_mode)
    cidx_s1 = CompressedVPackIndex(
        codec=cidx.codec,
        dim=cidx.dim,
        fwht_seed=cidx.fwht_seed,
        mu_f32=cidx.mu_f32,
        codes_u32=cidx.codes_u32,
        scale_bias_f16=cidx.scale_bias_f16,
        rerank_fp16=None,
        vector_space=cidx.vector_space,
        l5_compand_mode=cidx.l5_compand_mode,
    )
    rec_mem = cidx_s1.reconstruct_vector(3)
    assert float(np.dot(rec_mem, docs[3])) > 0.92

    out_vp = tmp_path / f"l5_{compand_mode}_sc{int(rerank_sidecar)}.vpack"
    digest = write_vpack_v3(
        out_vp,
        cidx,
        rids,
        include_rerank_fp16=True,
        rerank_sidecar=rerank_sidecar,
    )
    raw = out_vp.read_bytes()
    hdr = json.loads(raw[16 : 16 + struct.unpack("<Q", raw[8:16])[0]].decode("utf-8"))
    if compand_mode == "none":
        # Legacy compatibility: omit `l5CompandMode` completely when `"none"`
        assert "l5CompandMode" not in hdr
    else:
        assert hdr["l5CompandMode"] == compand_mode

    with open_vpack_v3(out_vp, trusted_sidecar_digest=digest) as h:
        assert h.l5_compand_mode == compand_mode
        assert h.index.l5_compand_mode == compand_mode
        assert h.vector_space == EMB2_Q512_QR_VECTOR_SPACE
        sc_disk = h.index.score_dense(queries, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
        ti_disk, ts_disk = h.index.search_dense(
            queries, k=5, rerank_top_r=12, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE
        )
        np.testing.assert_array_equal(sc_disk, sc_mem)
        np.testing.assert_array_equal(ti_disk, ti_mem)
        np.testing.assert_array_equal(ts_disk, ts_mem)
        assert float(np.dot(h.index.reconstruct_vector(3), docs[3])) > 0.999

    # Stage-1-only round-trip confirms compressed `reconstruct_vector` uses persisted `l5CompandMode`
    s1_vp = tmp_path / f"l5_s1_{compand_mode}_sc{int(rerank_sidecar)}.vpack"
    write_vpack_v3(s1_vp, cidx_s1, rids, include_rerank_fp16=False)
    with open_vpack_v3(s1_vp) as h_s1:
        assert h_s1.l5_compand_mode == compand_mode
        np.testing.assert_array_equal(h_s1.index.reconstruct_vector(3), rec_mem)

    # Also test direct array->write_vpack_v3 MaxSim round-trip (including an empty doc!)
    offs = np.array([0, 0, 6, 12, 18, 24], dtype=np.int32)
    ms_vp = tmp_path / f"l5_ms_{compand_mode}_sc{int(rerank_sidecar)}.vpack"
    ms_digest = write_vpack_v3(
        ms_vp,
        docs,
        [[i] for i in range(5)],
        codec="l5_r4",
        doc_offsets=offs,
        include_rerank_fp16=True,
        rerank_sidecar=rerank_sidecar,
        l5_encoder="B2_1x1",
        l5_compand_mode=compand_mode,  # type: ignore[arg-type]
        l5_alpha_mode="4a",
        use_metal=False,
    )
    with open_vpack_v3(ms_vp, trusted_sidecar_digest=ms_digest) as h_ms:
        assert h_ms.l5_compand_mode == compand_mode
        assert h_ms.index.l5_compand_mode == compand_mode
        q_toks = docs[12:18]
        ms_scores = h_ms.index.score_maxsim(q_toks, use_metal=False)
        assert ms_scores.shape == (5,)
        assert ms_scores[0] <= -1e29  # empty doc 0
        assert int(np.argmax(ms_scores)) == 3  # doc 3 owns tokens [12:18]
        ms_ids, ms_top = h_ms.index.search_maxsim(q_toks, k=2, rerank_top_r=4, use_metal=False)
        assert int(ms_ids[0]) == 3 and float(ms_top[0]) > 5.9

    # Legacy `.vpack v3` with explicit `l5CompandMode="none"` omitted opens bit-identically
    if compand_mode == "none" and not rerank_sidecar:
        legacy_vp = tmp_path / "legacy_explicit_strip.vpack"
        legacy_vp.write_bytes(_rewrite_v3_header(raw, lambda d: d.pop("l5CompandMode", None)))
        with open_vpack_v3(legacy_vp) as h_leg:
            assert h_leg.l5_compand_mode == "none"
            sc_leg = h_leg.index.score_dense(queries, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
            np.testing.assert_array_equal(sc_leg, sc_mem)


def test_vpack_v3_l5_compand_fallback_to_e8_and_validation_zero_fd_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fallback_to_e8=True` degrades cleanly and invalid/mismatched headers fail closed with zero leak."""
    import fast_shared.vpack_compressed as vpack_mod  # noqa: PLC0415

    dim = 384
    docs = _make_embeddings(12, dim, seed=5555)

    # 1. `fallback_to_e8=True` with `use_metal=False` degrades `l5_r4` + `dg_55_75` -> `e8_2b` + `none`
    fb_idx = CompressedVPackIndex.build(
        docs,
        codec="l5_r4",
        l5_compand_mode="dg_55_75",
        fallback_to_e8=True,
        use_metal=False,
    )
    assert fb_idx.codec == "e8_2b"
    assert fb_idx.l5_compand_mode == "none"

    fb_vp = tmp_path / "fallback_e8.vpack"
    write_vpack_v3(
        fb_vp,
        docs,
        codec="l5_r4",
        l5_compand_mode="dg_55_75",
        fallback_to_e8=True,
        use_metal=False,
    )
    with open_vpack_v3(fb_vp) as h_fb:
        assert h_fb.index.codec == "e8_2b"
        assert h_fb.l5_compand_mode == "none"
        assert "l5CompandMode" not in h_fb.header

    # 2. Reject `symmetric=False` with dual-grid
    with pytest.raises(ValueError, match="symmetric=True"):
        encode_l5_r4(docs, symmetric=False, compand_mode="dg_55_75", use_metal=False)
    c_tmp, sb_tmp = encode_l5_r4(docs[:2], encoder="B2_1x1", compand_mode="dg_55_75", use_metal=False)
    with pytest.raises(ValueError, match="symmetric=True"):
        dequantize_l5_r4(c_tmp, sb_tmp, symmetric=False, compand_mode="dg_55_75")
    with pytest.raises(ValueError, match="symmetric=True"):
        l5_r4_score_dense_cpu(docs[:1], np.zeros((1,), dtype=np.float32), c_tmp, sb_tmp, symmetric=False, compand_mode="dg_55_75")

    # 3. Reject non-`l5_r4` codec paired with `l5_compand_mode != "none"`
    for other_codec in ("gw1b_fwht", "pq4d_c16", "e8_2b"):
        with pytest.raises(ValueError, match="only valid for codec='l5_r4'"):
            CompressedVPackIndex.build(
                docs, codec=other_codec, l5_compand_mode="dg_55_75", use_metal=False  # type: ignore[arg-type]
            )
        bad_out = tmp_path / f"bad_{other_codec}.vpack"
        with pytest.raises(ValueError, match="only valid for codec='l5_r4'"):
            write_vpack_v3(
                bad_out, docs, codec=other_codec, l5_compand_mode="dg_65_75", use_metal=False  # type: ignore[arg-type]
            )
        assert not bad_out.exists()

    # 4. Reject disagreeing `write_vpack_v3(cidx, l5_compand_mode=...)`
    cidx_55 = CompressedVPackIndex.build(
        docs, codec="l5_r4", l5_encoder="B2_1x1", l5_compand_mode="dg_55_75", use_metal=False
    )
    with pytest.raises(ValueError, match="disagrees"):
        write_vpack_v3(tmp_path / "disagree.vpack", cidx_55, l5_compand_mode="dg_65_75")

    # 5. Tampered `.vpack v3` headers rejected with ZERO leaked mmap/FD handles
    base_l5 = tmp_path / "base_l5.vpack"
    write_vpack_v3(base_l5, cidx_55, include_rerank_fp16=False)
    base_l5_bytes = base_l5.read_bytes()

    base_e8 = tmp_path / "base_e8.vpack"
    write_vpack_v3(base_e8, docs, codec="e8_2b", include_rerank_fp16=False, use_metal=False)
    base_e8_bytes = base_e8.read_bytes()

    opened_mmaps: list[Any] = []
    orig_mmap = vpack_mod.mmap.mmap

    def _tracked_mmap(*args: Any, **kwargs: Any) -> Any:
        mm_obj = orig_mmap(*args, **kwargs)
        opened_mmaps.append(mm_obj)
        return mm_obj

    monkeypatch.setattr(vpack_mod.mmap, "mmap", _tracked_mmap)
    fd_dir = Path("/dev/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None

    for tag, bad_val in (
        ("none_val", None),
        ("bool_true", True),
        ("int", 55),
        ("empty", ""),
        ("killed_c70", "c70"),
        ("killed_cz1_70", "cz1_70"),
        ("future_mode", "dg_50_80"),
        ("padded", " dg_55_75 "),
    ):
        corrupt = tmp_path / f"corrupt_cm_{tag}.vpack"
        corrupt.write_bytes(_rewrite_v3_header(base_l5_bytes, lambda h, v=bad_val: h.__setitem__("l5CompandMode", v)))
        with pytest.raises(ValueError, match="l5CompandMode"):
            open_vpack_v3(corrupt)

    # Non-l5_r4 file tampered with valid dual-grid mode MUST fail closed
    tampered_e8 = tmp_path / "corrupt_e8_cm.vpack"
    tampered_e8.write_bytes(_rewrite_v3_header(base_e8_bytes, lambda h: h.__setitem__("l5CompandMode", "dg_55_75")))
    with pytest.raises(ValueError, match="non-l5_r4"):
        open_vpack_v3(tampered_e8)

    assert len(opened_mmaps) > 0
    assert all(m.closed for m in opened_mmaps), "Leaked unclosed mmap handle after l5CompandMode validation failure"
    if fds_before is not None:
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after <= fds_before


def test_vpack_v3_l5_r4_default_dg_55_75_and_legacy_none_compat_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `dg_55_75` is default across `vpack_compressed`, CLI, and all 3 embedding engines, with legacy `none` & CPU-only compat."""
    import argparse
    import inspect

    from fast_bge_small.engine import FastBgeSmall
    from fast_embeddinggemma_2.engine import FastEmbeddingGemma2
    from fast_pplx.engine import FastPplx
    from fast_shared.cli_common import add_index_arguments, run_index_command
    from fast_shared.retrieval_index import build_compressed_index
    from fast_shared.vpack_compressed import _resolve_use_metal, metal_available

    assert L5_R4_DEFAULT_COMPAND_MODE == "dg_55_75"
    assert type(L5_R4_DEFAULT_COMPAND_MODE) is str

    # High-level builder signatures default `l5_compand_mode=None` (resolving to `dg_55_75` for l5_r4, `none` otherwise)
    for fn in (
        CompressedVPackIndex.build,
        CompressedVPackIndex.from_vectors,
        write_vpack_v3,
        build_compressed_index,
        FastBgeSmall.build_compressed_index,
        FastEmbeddingGemma2.build_compressed_index,
        FastPplx.build_compressed_index,
    ):
        assert inspect.signature(fn).parameters["l5_compand_mode"].default is None

    docs_384 = _make_embeddings(16, 384, seed=4401)
    queries_384 = _make_embeddings(4, 384, seed=4402)

    # 1. Default build & write_vpack_v3 use dg_55_75 for l5_r4 and persist l5CompandMode in header
    cidx_def = CompressedVPackIndex.build(docs_384, codec="l5_r4", l5_encoder="B2_1x1", use_metal=False)
    assert cidx_def.l5_compand_mode == "dg_55_75"
    assert type(cidx_def.l5_compand_mode) is str
    vp_def = tmp_path / "default_l5.vpack"
    write_vpack_v3(vp_def, docs_384, codec="l5_r4", l5_encoder="B2_1x1", use_metal=False)
    with open_vpack_v3(vp_def) as h_def:
        assert h_def.l5_compand_mode == "dg_55_75"
        assert h_def.index.l5_compand_mode == "dg_55_75"
        assert h_def.header.get("l5CompandMode") == "dg_55_75"
        np.testing.assert_array_equal(
            h_def.index.score_dense(queries_384, use_metal=False),
            cidx_def.score_dense(queries_384, use_metal=False),
        )

    # 1b. Raw dataclass constructor keeps l5_compand_mode="none" default matching low-level encode_l5_r4()
    mu_raw = docs_384.mean(axis=0).astype(np.float32)
    r1_raw, r2_raw = cidx_def._r1_f32, cidx_def._r2_f32
    d_rot_raw = fwht128x2(docs_384 - mu_raw[None, :], r1_raw, r2_raw)
    raw_codes, raw_sb = encode_l5_r4(d_rot_raw, encoder="B2_1x1", use_metal=False)
    raw_cidx = CompressedVPackIndex(
        codec="l5_r4",
        dim=384,
        fwht_seed=cidx_def.fwht_seed,
        mu_f32=mu_raw,
        codes_u32=raw_codes,
        scale_bias_f16=raw_sb,
    )
    assert raw_cidx.l5_compand_mode == "none"
    q_rot_raw, _, _, q_const_raw = prepare_queries_cpu(queries_384, mu_raw, r1_raw, r2_raw)
    ref_raw_sc = l5_r4_score_dense_cpu(q_rot_raw, q_const_raw, raw_codes, raw_sb, compand_mode="none")
    np.testing.assert_allclose(raw_cidx.score_dense(queries_384, use_metal=False), ref_raw_sc, atol=1e-5)

    # 2. Non-l5_r4 codecs cleanly default to "none" when l5_compand_mode is omitted, but reject explicit non-"none"
    for other_codec in ("gw1b_fwht", "pq4d_c16", "e8_2b"):
        other_idx = CompressedVPackIndex.build(docs_384, codec=other_codec, use_metal=False)  # type: ignore[arg-type]
        assert other_idx.l5_compand_mode == "none"
        other_vp = tmp_path / f"default_{other_codec}.vpack"
        write_vpack_v3(other_vp, docs_384, codec=other_codec, use_metal=False)  # type: ignore[arg-type]
        with open_vpack_v3(other_vp) as h_other:
            assert h_other.l5_compand_mode == "none"
            assert "l5CompandMode" not in h_other.header
        with pytest.raises(ValueError, match="only valid for codec='l5_r4'"):
            CompressedVPackIndex.build(
                docs_384, codec=other_codec, l5_compand_mode=L5_R4_DEFAULT_COMPAND_MODE, use_metal=False  # type: ignore[arg-type]
            )

    # 3. Explicit legacy l5_compand_mode="none" builds & persists without l5CompandMode header, opens bit-identically
    cidx_none = CompressedVPackIndex.build(
        docs_384, codec="l5_r4", l5_encoder="B2_1x1", l5_compand_mode="none", use_metal=False
    )
    assert cidx_none.l5_compand_mode == "none"
    sc_none = cidx_none.score_dense(queries_384, use_metal=False)
    vp_none = tmp_path / "legacy_none.vpack"
    write_vpack_v3(vp_none, cidx_none)
    with open_vpack_v3(vp_none) as h_none:
        assert h_none.l5_compand_mode == "none"
        assert "l5CompandMode" not in h_none.header
        np.testing.assert_array_equal(h_none.index.score_dense(queries_384, use_metal=False), sc_none)
    with pytest.raises(ValueError, match="disagrees"):
        write_vpack_v3(tmp_path / "disagree_none.vpack", cidx_none, l5_compand_mode="dg_55_75")

    # 4. All 3 embedding engines default l5_r4 -> dg_55_75, honor explicit "none", and allow non-l5_r4 omission
    bge = FastBgeSmall.__new__(FastBgeSmall)
    bge.is_mrl_trained = False
    bge.dim = 384
    bge_def = bge.build_compressed_index(docs_384, l5_encoder="B2_1x1", use_metal=False)
    assert bge_def.codec == "l5_r4" and bge_def.l5_compand_mode == "dg_55_75"
    bge_none = bge.build_compressed_index(docs_384, l5_encoder="B2_1x1", l5_compand_mode="none", use_metal=False)
    assert bge_none.codec == "l5_r4" and bge_none.l5_compand_mode == "none"
    bge_e8 = bge.build_compressed_index(docs_384, codec="e8_2b", use_metal=False)
    assert bge_e8.codec == "e8_2b" and bge_e8.l5_compand_mode == "none"
    with pytest.raises(ValueError, match="only valid for codec='l5_r4'"):
        bge.build_compressed_index(docs_384, codec="e8_2b", l5_compand_mode="dg_55_75", use_metal=False)

    docs_512 = _make_embeddings(16, 512, seed=4403)
    emb2 = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    emb2.is_mrl_trained = True
    emb2.max_dim = 768
    emb2_def = emb2.build_compressed_index(docs_512, vector_space="mrl", l5_encoder="B2_1x1", use_metal=False)
    assert emb2_def.codec == "l5_r4" and emb2_def.l5_compand_mode == "dg_55_75"
    emb2_none = emb2.build_compressed_index(
        docs_512, vector_space="mrl", l5_encoder="B2_1x1", l5_compand_mode="none", use_metal=False
    )
    assert emb2_none.codec == "l5_r4" and emb2_none.l5_compand_mode == "none"
    emb2_e8 = emb2.build_compressed_index(docs_512, codec="e8_2b", vector_space="mrl", use_metal=False)
    assert emb2_e8.codec == "e8_2b" and emb2_e8.l5_compand_mode == "none"
    with pytest.raises(ValueError, match="only valid for codec='l5_r4'"):
        emb2.build_compressed_index(
            docs_512, codec="e8_2b", vector_space="mrl", l5_compand_mode="dg_55_75", use_metal=False
        )

    docs_1024 = _make_embeddings(16, 1024, seed=4404)
    pplx = FastPplx.__new__(FastPplx)
    pplx.is_mrl_trained = False
    pplx.max_dim = 1024
    pplx_def = pplx.build_compressed_index(docs_1024, l5_encoder="B2_1x1", use_metal=False)
    assert pplx_def.codec == "l5_r4" and pplx_def.l5_compand_mode == "dg_55_75"
    pplx_none = pplx.build_compressed_index(docs_1024, l5_encoder="B2_1x1", l5_compand_mode="none", use_metal=False)
    assert pplx_none.codec == "l5_r4" and pplx_none.l5_compand_mode == "none"
    pplx_e8 = pplx.build_compressed_index(docs_1024, codec="e8_2b", use_metal=False)
    assert pplx_e8.codec == "e8_2b" and pplx_e8.l5_compand_mode == "none"
    with pytest.raises(ValueError, match="only valid for codec='l5_r4'"):
        pplx.build_compressed_index(docs_1024, codec="e8_2b", l5_compand_mode="dg_55_75", use_metal=False)

    # 5. CLI cli_common default resolution & explicit --l5-compand-mode none --no-metal NEVER downgrades to e8_2b
    bge.encode_documents = lambda texts, *, mode=None: docs_384[: len(texts)]  # type: ignore[method-assign]
    corpus_jsonl = tmp_path / "cli_corpus.jsonl"
    corpus_jsonl.write_text(
        "\n".join(json.dumps({"id": f"d-{i}", "text": f"doc {i}"}) for i in range(8)) + "\n",
        encoding="utf-8",
    )
    parser = argparse.ArgumentParser()
    add_index_arguments(parser, mode_choices=("cpu",), default_mode="cpu")

    # (a) Default --codec l5_r4 --no-metal -> l5_r4 + dg_55_75
    out_cli_def = tmp_path / "cli_l5_def.vpack"
    args_def = parser.parse_args(
        ["--input", str(corpus_jsonl), "--output", str(out_cli_def), "--codec", "l5_r4", "--no-metal", "--json"]
    )
    assert args_def.l5_compand_mode is None
    assert run_index_command(args_def, lambda _a: bge) == 0
    with open_vpack_v3(out_cli_def) as h_cli_def:
        assert h_cli_def.index.codec == "l5_r4"
        assert h_cli_def.l5_compand_mode == "dg_55_75"

    # (b) Explicit --codec l5_r4 --l5-compand-mode none --no-metal -> l5_r4 + none (NO silent downgrade to e8_2b!)
    out_cli_none = tmp_path / "cli_l5_none.vpack"
    args_none = parser.parse_args(
        [
            "--input",
            str(corpus_jsonl),
            "--output",
            str(out_cli_none),
            "--codec",
            "l5_r4",
            "--l5-compand-mode",
            "none",
            "--no-metal",
            "--json",
        ]
    )
    assert run_index_command(args_none, lambda _a: bge) == 0
    with open_vpack_v3(out_cli_none) as h_cli_none:
        assert h_cli_none.index.codec == "l5_r4"
        assert h_cli_none.l5_compand_mode == "none"
        assert "l5CompandMode" not in h_cli_none.header

    # (c) Omitted --l5-compand-mode with --codec e8_2b -> e8_2b + none; explicit dg_55_75 with e8_2b -> ValueError
    out_cli_e8 = tmp_path / "cli_e8.vpack"
    args_e8 = parser.parse_args(
        ["--input", str(corpus_jsonl), "--output", str(out_cli_e8), "--codec", "e8_2b", "--no-metal", "--json"]
    )
    assert run_index_command(args_e8, lambda _a: bge) == 0
    with open_vpack_v3(out_cli_e8) as h_cli_e8:
        assert h_cli_e8.index.codec == "e8_2b"
        assert h_cli_e8.l5_compand_mode == "none"

    args_bad_e8 = parser.parse_args(
        [
            "--input",
            str(corpus_jsonl),
            "--output",
            str(tmp_path / "cli_bad_e8.vpack"),
            "--codec",
            "e8_2b",
            "--l5-compand-mode",
            "dg_55_75",
            "--no-metal",
        ]
    )
    with pytest.raises(ValueError, match="only valid with --codec l5_r4"):
        run_index_command(args_bad_e8, lambda _a: bge)

    # 6. FAST_SILICON_CPU_ONLY=1 disables Metal cleanly and rejects explicit use_metal=True
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    assert metal_available() is False
    assert _resolve_use_metal("auto") is None
    assert _resolve_use_metal(None) is None
    with pytest.raises(RuntimeError, match="FAST_SILICON_CPU_ONLY"):
        _resolve_use_metal(True)
