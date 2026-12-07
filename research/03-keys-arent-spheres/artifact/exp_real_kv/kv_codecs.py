#!/usr/bin/env python3
"""Shared KV-Sketch Codecs, RoPE Carrier Helpers, and Memory/Swap Telemetry for Paper #3.

Imports promoted Track 1 Metal kernels (`h1_fs4ihr_deflated.py`, `common_utils.py`,
`phase2_baselines.py`) and existing `gw_1bit_kv_attn.py` strictly read-only.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import mlx.core as mx
import numpy as np

TRACK1_DIR = Path(__file__).resolve().parent.parent
GW_DIR = Path(__file__).resolve().parents[4] / "scratch" / "moonshot_prep"

for _p in (str(TRACK1_DIR), str(GW_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common_utils as cu  # noqa: E402
import gw_1bit_kv_attn as gw  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402
import phase2_baselines as p2  # noqa: E402

OUT_ROOT = Path(__file__).resolve().parent
NOLIMA_CACHE_DIR = Path("/Users/mikewolfd/.cache/fast-silicon/outcome-benchmarks")
QWEN35_4B_DIR = Path(
    "/Users/mikewolfd/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit"
    "/snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3"
)
QWEN4_35B_DIR = Path(
    "/Users/mikewolfd/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp"
    "/snapshots/1818a053e7a73515b84be7661dd628c4db7e375f"
)

ROPE_THETA = 10_000_000.0
ROPE_DIMS = 64


# ---------------------------------------------------------------------------
# OS Swap & Memory Telemetry
# ---------------------------------------------------------------------------

def get_swap_used_mib() -> float:
    """Read macOS vm.swapusage used MiB via sysctl."""
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
        m = re.search(r"used\s*=\s*([0-9.]+)([MGT])", out)
        if not m:
            return -1.0
        val = float(m.group(1))
        unit = m.group(2)
        if unit == "G":
            return val * 1024.0
        if unit == "T":
            return val * 1024.0 * 1024.0
        return val
    except Exception:
        return -1.0


def memory_report(swap_start_mib: float | None = None) -> dict[str, Any]:
    snap = cu.get_memory_snapshot()
    swap_now = get_swap_used_mib()
    snap["swap_used_mib"] = round(swap_now, 2)
    if swap_start_mib is not None and swap_start_mib >= 0.0 and swap_now >= 0.0:
        snap["swap_delta_mib"] = round(max(0.0, swap_now - swap_start_mib), 2)
        snap["swap_signed_delta_mib"] = round(swap_now - swap_start_mib, 2)
    snap["peak_phys_footprint_gib"] = round(snap["peak_phys_footprint_gb"] * 1e9 / (1024.0 ** 3), 4)
    return snap


# ---------------------------------------------------------------------------
# Exact Partial-RoPE Math (rot_dims=64, theta=10_000_000, non-traditional split)
# ---------------------------------------------------------------------------

def rope_inv_freq_np(rot_dims: int = ROPE_DIMS, theta: float = ROPE_THETA) -> np.ndarray:
    return (1.0 / (theta ** (np.arange(0, rot_dims, 2, dtype=np.float64) / float(rot_dims)))).astype(np.float32)


def apply_partial_rope_np(
    x: np.ndarray,
    positions: np.ndarray,
    *,
    rot_dims: int = ROPE_DIMS,
    theta: float = ROPE_THETA,
) -> np.ndarray:
    """Apply exact Qwen3.5/Qwen4 partial RoPE to x of shape (..., L, D) with positions (L,)."""
    x32 = np.asarray(x, dtype=np.float32)
    pos = np.asarray(positions, dtype=np.float32)
    half = rot_dims // 2
    inv_f = rope_inv_freq_np(rot_dims, theta)
    ang = pos[:, None] * inv_f[None, :]  # (L, half)
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    while c.ndim < x32.ndim:
        c = c[None, ...]
        s = s[None, ...]
    a = x32[..., :half]
    b = x32[..., half : 2 * half]
    out = x32.copy()
    out[..., :half] = a * c - b * s
    out[..., half : 2 * half] = b * c + a * s
    return out


def precompute_rope_cs_np(
    positions: np.ndarray,
    *,
    rot_dims: int = ROPE_DIMS,
    theta: float = ROPE_THETA,
) -> np.ndarray:
    """Precompute [L, rot_dims] = concat([cos(pos*w), sin(pos*w)]) once for exact carrier scores."""
    pos = np.asarray(positions, dtype=np.float32)
    inv_f = rope_inv_freq_np(rot_dims, theta)
    ang = pos[:, None] * inv_f[None, :]  # (L, rot_dims//2)
    return np.concatenate([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)


def carrier_rope_scores_np(
    q: np.ndarray,
    c_pre: np.ndarray,
    rope_cs: np.ndarray,
    *,
    rot_dims: int = ROPE_DIMS,
) -> np.ndarray:
    """Exact 0-byte-per-key carrier score <q_i, R_{pos_j} c_pre> for q[N_q, D], c_pre[D], rope_cs[L, rot_dims]."""
    half = rot_dims // 2
    q32 = np.asarray(q, dtype=np.float32)
    c32 = np.asarray(c_pre, dtype=np.float32)
    qa, qb = q32[:, :half], q32[:, half : 2 * half]
    ca, cb = c32[:half], c32[half : 2 * half]
    # <q_rot, R_j c_rot> = (qa*ca + qb*cb) cos + (qb*ca - qa*cb) sin
    coeff_c = qa * ca[None, :] + qb * cb[None, :]
    coeff_s = qb * ca[None, :] - qa * cb[None, :]
    ab = np.concatenate([coeff_c, coeff_s], axis=-1)  # (N_q, rot_dims)
    nope_const = q32[:, rot_dims:] @ c32[rot_dims:]   # (N_q,)
    return (ab @ rope_cs.T) + nope_const[:, None]


def carrier_rope_scores_mlx(
    q_2d: mx.array,
    c_pre_kv: mx.array,
    rope_cs_mx: mx.array,
    gqa_ratio: int,
    *,
    rot_dims: int = ROPE_DIMS,
) -> mx.array:
    """Fast GPU 0-byte-per-key carrier scores [H_q, L] for Q[H_q, D], c_pre[H_kv, D], rope_cs[L, rot_dims]."""
    half = rot_dims // 2
    q32 = q_2d.astype(mx.float32)
    c32 = mx.repeat(c_pre_kv.astype(mx.float32), gqa_ratio, axis=0)  # (H_q, D)
    qa, qb = q32[:, :half], q32[:, half : 2 * half]
    ca, cb = c32[:, :half], c32[:, half : 2 * half]
    coeff_c = qa * ca + qb * cb
    coeff_s = qb * ca - qa * cb
    ab = mx.concatenate([coeff_c, coeff_s], axis=-1)  # (H_q, rot_dims)
    nope_const = mx.sum(q32[:, rot_dims:] * c32[:, rot_dims:], axis=-1, keepdims=True)  # (H_q, 1)
    return mx.matmul(ab, rope_cs_mx.T) + nope_const


# ---------------------------------------------------------------------------
# Causal Axis Extraction (Mean Axis vs Top-1 Prefill PC)
# ---------------------------------------------------------------------------

def causal_top1_pc_np(x_prefill: np.ndarray, n_iter: int = 12) -> np.ndarray:
    """Causal top-1 right singular vector of centered x_prefill[L_pre, D] via power iteration."""
    d = x_prefill.shape[1]
    x = np.asarray(x_prefill, dtype=np.float32)
    # Use deterministic seed vector from max-norm row or sum of squares
    col_e = np.sum(x * x, axis=0)
    if float(np.sum(col_e)) < 1e-12:
        v = np.zeros(d, dtype=np.float32)
        v[0] = 1.0
        return v
    # Exact small DxD Gram matrix (D <= 256 -> 256x256 eigh takes < 0.2 ms!)
    gram = (x.T @ x).astype(np.float64)
    vals, vecs = np.linalg.eigh(gram)
    v = vecs[:, -1].astype(np.float32)
    # Deterministic sign convention
    idx_max = int(np.argmax(np.abs(v)))
    if v[idx_max] < 0:
        v = -v
    v = v.astype(np.float16).astype(np.float32)
    nrm = float(np.linalg.norm(v))
    if nrm < 1e-8:
        v = np.zeros(d, dtype=np.float32)
        v[0] = 1.0
        return v
    return v / nrm


def causal_mean_axis_np(mu: np.ndarray) -> np.ndarray:
    d = mu.shape[0]
    mu_n = float(np.linalg.norm(mu))
    if mu_n > 1e-6:
        e0 = (mu / mu_n).astype(np.float16).astype(np.float32)
    else:
        e0 = np.zeros(d, dtype=np.float32)
        e0[0] = 1.0
    return e0 / max(float(np.linalg.norm(e0)), 1e-8)


# ---------------------------------------------------------------------------
# D=256 Codecs (Exact NumPy Reference + Metal-Compatible Layouts)
# ---------------------------------------------------------------------------

def _popcount_u32_hamming(q_bits: np.ndarray, k_bits: np.ndarray) -> np.ndarray:
    """Compute exact Hamming distance [N_q, L] between q_bits[N_q, W] and k_bits[L, W] (uint32)."""
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
    nq, w = q_bits.shape
    seq_len = k_bits.shape[0]
    out = np.empty((nq, seq_len), dtype=np.int32)
    for i in range(nq):
        xor_w = k_bits ^ q_bits[i][None, :]
        xor_b = xor_w.view(np.uint8).reshape(seq_len, w * 4)
        out[i] = np.sum(pop_lut[xor_b], axis=-1, dtype=np.int32)
    return out


def _pack_bits_u32(x: np.ndarray) -> np.ndarray:
    d = x.shape[-1]
    assert d % 32 == 0
    bits = (x >= 0.0).astype(np.uint32).reshape(*x.shape[:-1], d // 32, 32)
    shifts = np.arange(32, dtype=np.uint32)
    return np.sum(bits << shifts, axis=-1, dtype=np.uint32)


def score_gw_head_np(
    q: np.ndarray,
    k: np.ndarray,
    *,
    mode: str,
    prefill_len: int,
    seed: int = 42,
    k_pre: np.ndarray | None = None,
    rope_cs: np.ndarray | None = None,
    rot_dims: int = ROPE_DIMS,
    n_hyperplanes: int | None = None,
) -> np.ndarray:
    """Score a single KV head q[N_q, D] against k[L, D] under GW variants.

    Modes:
      - 'raw_unweighted': 1-bit Sign(Hk), unweighted cos(pi*H/M) (exact 32B for D=256 or M=256)
      - 'raw_norm':       1-bit Sign(Hk) + FP16 ||k|| (34B)
      - 'centered':       Causal post-RoPE mean-centered GW + FP16 ||k - mu|| + <q, mu> (34B)
      - 'carrier':        Causal pre-RoPE CarrierKV + GW + FP16 ||k_res|| + <q, R_j c_pre> (34B)
    """
    seq_len, d = k.shape
    plen = min(prefill_len, seq_len)
    rng = np.random.default_rng(seed)
    q32 = np.asarray(q, dtype=np.float32)
    k32 = np.asarray(k, dtype=np.float32)
    q_norms = np.linalg.norm(q32, axis=1, keepdims=True).astype(np.float32)

    m_bits = n_hyperplanes if n_hyperplanes is not None else d
    use_fwht = (m_bits == d) and ((d & (d - 1)) == 0)
    if use_fwht:
        rad = rng.choice([-1.0, 1.0], size=(d,)).astype(np.float32)
        proj = lambda arr: cu.fwht_last(arr * rad[None, :])
    else:
        gmat = rng.standard_normal((m_bits, d)).astype(np.float32)
        proj = lambda arr: arr @ gmat.T

    if mode == "raw_unweighted":
        q_bits = _pack_bits_u32(proj(q32))
        k_bits = _pack_bits_u32(proj(k32))
        ham = _popcount_u32_hamming(q_bits, k_bits)
        # Scale by median key norm * ||q|| for MSE reporting (strictly monotone per query -> preserves rank!)
        med_kn = float(np.median(np.linalg.norm(k32[:plen], axis=1)))
        return q_norms * med_kn * np.cos(ham.astype(np.float32) * (math.pi / float(m_bits)))

    if mode == "raw_norm":
        q_bits = _pack_bits_u32(proj(q32))
        k_bits = _pack_bits_u32(proj(k32))
        kn = np.linalg.norm(k32, axis=1).astype(np.float16).astype(np.float32)
        ham = _popcount_u32_hamming(q_bits, k_bits)
        return q_norms * kn[None, :] * np.cos(ham.astype(np.float32) * (math.pi / float(m_bits)))

    if mode == "centered":
        mu = k32[:plen].mean(axis=0).astype(np.float16).astype(np.float32)
        kc = k32 - mu[None, :]
        q_bits = _pack_bits_u32(proj(q32))
        k_bits = _pack_bits_u32(proj(kc))
        kn = np.linalg.norm(kc, axis=1).astype(np.float16).astype(np.float32)
        ham = _popcount_u32_hamming(q_bits, k_bits)
        q_mu = (q32 @ mu)[:, None]
        return q_mu + q_norms * kn[None, :] * np.cos(ham.astype(np.float32) * (math.pi / float(m_bits)))

    if mode == "carrier":
        assert k_pre is not None and rope_cs is not None
        kp32 = np.asarray(k_pre, dtype=np.float32)
        c_pre = kp32[:plen].mean(axis=0).astype(np.float16).astype(np.float32)
        positions = np.arange(seq_len, dtype=np.float32)
        # Apply RoPE to (k_pre - c_pre)
        half = rot_dims // 2
        c_cos = rope_cs[:, :half]
        c_sin = rope_cs[:, half : 2 * half]
        kp_c = kp32 - c_pre[None, :]
        k_res = kp_c.copy()
        a, b = kp_c[:, :half], kp_c[:, half : 2 * half]
        k_res[:, :half] = a * c_cos - b * c_sin
        k_res[:, half : 2 * half] = b * c_cos + a * c_sin

        q_bits = _pack_bits_u32(proj(q32))
        k_bits = _pack_bits_u32(proj(k_res))
        kn = np.linalg.norm(k_res, axis=1).astype(np.float16).astype(np.float32)
        ham = _popcount_u32_hamming(q_bits, k_bits)
        c_scores = carrier_rope_scores_np(q32, c_pre, rope_cs, rot_dims=rot_dims)
        return c_scores + q_norms * kn[None, :] * np.cos(ham.astype(np.float32) * (math.pi / float(m_bits)))

    raise ValueError(f"Unknown GW mode {mode!r}")


def encode_defl256_head_np(
    k_2d: np.ndarray,
    rng: np.random.Generator,
    *,
    n_sign_bits: int = 240,
    prefill_len: int = 2048,
    axis_mode: str = "mean",
    custom_e0: np.ndarray | None = None,
    subtract_mean: bool = True,
) -> dict[str, Any]:
    """Causally encode single-head K[L, 256] -> Defl240-Q4-32B (32B/key) or Defl255-Q4-34B (34B/key).

    Supports:
      - axis_mode='mean':  e0 = mu / ||mu|| (Proposition 9.1 zero-cost cone axis)
      - axis_mode='pc1':   e0 = causal top-1 PC of (k[:plen] - mu)
      - axis_mode='none':  non-deflated RaBitQ Q4 ablation (248 sign bits + UFP8 w = 32B/key!)
      - axis_mode='custom': caller-provided causal unit vector e0
    """
    seq_len, d = k_2d.shape
    assert d == 256
    plen = min(prefill_len, seq_len)
    k32 = np.asarray(k_2d, dtype=np.float32)

    if subtract_mean:
        mu = k32[:plen].mean(axis=0).astype(np.float16).astype(np.float32)
    else:
        mu = np.zeros(d, dtype=np.float32)
    kc = k32 - mu[None, :]
    kc_pre = kc[:plen]

    rms_pre = float(np.sqrt(np.mean(np.sum(kc_pre ** 2, axis=1))))
    s_head = float(np.float16(max(rms_pre, 1e-3)))

    if axis_mode == "none":
        # Non-deflated centered Haar-RaBitQ Q4 in exact 32B/key (248 sign bits + UFP8 w in bits 56..63)
        m_bits = 248
        proj_unbias = 256.0 / float(m_bits)
        e0 = np.zeros(d, dtype=np.float32)
        r256 = cu.sample_haar_orthogonal(256, rng)
        r_eff = r256[:m_bits].astype(np.float32)  # (248, 256)
        a_u8 = np.zeros(seq_len, dtype=np.uint8)
    else:
        assert n_sign_bits in (240, 255)
        m_bits = n_sign_bits
        proj_unbias = 255.0 / float(m_bits)
        if axis_mode == "mean":
            e0 = causal_mean_axis_np(mu)
        elif axis_mode == "pc1":
            e0 = causal_top1_pc_np(kc_pre)
        elif axis_mode == "custom":
            assert custom_e0 is not None
            e0 = causal_mean_axis_np(custom_e0)
        else:
            raise ValueError(f"Unknown axis_mode {axis_mode!r}")
        p_orth = cu.make_householder_basis(e0)      # (255, 256)
        r255 = cu.sample_haar_orthogonal(255, rng)  # (255, 255)
        r_eff = (r255[:m_bits] @ p_orth).astype(np.float32)
        a_exact = kc @ e0
        a_u8 = cu.encode_fp8_e4m3_u8(a_exact / s_head)

    y = kc @ r_eff.T  # (L, m_bits)
    y_norm = np.linalg.norm(y, axis=1).astype(np.float32)
    s0_b = y >= 0.0
    denom = np.sum(np.abs(y), axis=1) / math.sqrt(float(m_bits))
    w_exact = np.where((y_norm > 1e-6) & (denom > 1e-6), proj_unbias * (y_norm ** 2) / np.maximum(denom, 1e-8), 0.0)
    w_u8 = cu.encode_ufp8_e4m4_u8(w_exact / s_head)
    valid = y_norm > 1e-6
    s0_b = np.where(valid[:, None], s0_b, False)

    keys_u64 = np.zeros((seq_len, 4), dtype=np.uint64)
    keys_aw = None
    keys_u64[:, 0] = h1.pack_bits_u64_lsb(s0_b[:, 0:64])
    keys_u64[:, 1] = h1.pack_bits_u64_lsb(s0_b[:, 64:128])
    keys_u64[:, 2] = h1.pack_bits_u64_lsb(s0_b[:, 128:192])
    if m_bits == 255:
        s_last = np.zeros((seq_len, 64), dtype=bool)
        s_last[:, :63] = s0_b[:, 192:255]
        keys_u64[:, 3] = h1.pack_bits_u64_lsb(s_last)
        keys_aw = a_u8.astype(np.uint16) | (w_u8.astype(np.uint16) << np.uint16(8))
    elif m_bits == 240:
        keys_u64[:, 3] = (
            h1.pack_bits_u64_lsb(s0_b[:, 192:240])
            | (a_u8.astype(np.uint64) << np.uint64(48))
            | (w_u8.astype(np.uint64) << np.uint64(56))
        )
    else:
        # m_bits == 248: low 56 bits = dims 192..247, bits 56..63 = UFP8 w
        keys_u64[:, 3] = h1.pack_bits_u64_lsb(s0_b[:, 192:248]) | (w_u8.astype(np.uint64) << np.uint64(56))

    return {
        "n_sign_bits": m_bits,
        "axis_mode": axis_mode,
        "keys_u64": keys_u64,
        "keys_aw": keys_aw,
        "mu": mu,
        "e0": e0,
        "s_head": s_head,
        "r_eff": r_eff,
    }


def score_defl256_head_np(q_2d: np.ndarray, pack: dict[str, Any]) -> np.ndarray:
    """Exact bit-packed NumPy scorer for Defl240-32B / Defl255-34B / RaBitQ248-32B on q[N_q, 256]."""
    m_bits = int(pack["n_sign_bits"])
    nq = q_2d.shape[0]
    seq_len = pack["keys_u64"].shape[0]
    mu = pack["mu"]
    e0 = pack["e0"]
    s_head = float(pack["s_head"])
    r_eff = pack["r_eff"]

    q_planes = np.zeros((nq, 16), dtype=np.uint64)
    q_meta = np.zeros((nq, 3), dtype=np.float32)
    for i in range(nq):
        q = q_2d[i].astype(np.float32)
        q_mu = float(np.dot(q, mu))
        q0 = float(np.dot(q, e0)) * s_head
        rq = r_eff @ q
        qmax = float(np.max(np.abs(rq)))
        if qmax < 1e-8:
            q_meta[i] = [q_mu, q0, 0.0]
            continue
        delta = qmax / 15.0
        k_idx = np.clip(np.floor((rq / delta + 15.0) * 0.5 + 0.5), 0, 15).astype(np.uint8)
        for b in range(4):
            bit_b = ((k_idx >> b) & 1).astype(bool)
            q_planes[i, b * 4 + 0] = h1.pack_bits_u64_lsb(bit_b[0:64])
            q_planes[i, b * 4 + 1] = h1.pack_bits_u64_lsb(bit_b[64:128])
            q_planes[i, b * 4 + 2] = h1.pack_bits_u64_lsb(bit_b[128:192])
            tail = np.zeros(64, dtype=bool)
            tail[: (m_bits - 192)] = bit_b[192:m_bits]
            q_planes[i, b * 4 + 3] = h1.pack_bits_u64_lsb(tail)
        q_meta[i] = [q_mu, q0, (delta / math.sqrt(float(m_bits))) * s_head]

    if m_bits in (240, 255):
        k_aw = pack["keys_aw"][None, :] if m_bits == 255 else None
        return h1.score_defl256_numpy_ref(q_planes, q_meta, pack["keys_u64"][None, :, :], k_aw, m_bits)

    # m_bits == 248 (non-deflated RaBitQ Q4 32B)
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    mask56 = np.uint64(0x00FFFFFFFFFFFFFF)

    def _pop64(arr_u64: np.ndarray) -> np.ndarray:
        b = arr_u64.view(np.uint8).reshape(*arr_u64.shape, 8)
        return np.sum(pop_lut[b], axis=-1, dtype=np.int32)

    k0, k1, k2, k3_raw = (pack["keys_u64"][:, j] for j in range(4))
    k3 = k3_raw & mask56
    w = cu.UFP8_E4M4_LUT[(k3_raw >> np.uint64(56)).astype(np.int32)]
    scores = np.empty((nq, seq_len), dtype=np.float32)
    for i in range(nq):
        acc = np.zeros(seq_len, dtype=np.int32)
        for b in range(4):
            p = (
                _pop64(k0 ^ q_planes[i, b * 4 + 0])
                + _pop64(k1 ^ q_planes[i, b * 4 + 1])
                + _pop64(k2 ^ q_planes[i, b * 4 + 2])
                + _pop64(k3 ^ q_planes[i, b * 4 + 3])
            )
            acc += (1 << b) * (m_bits - 2 * p)
        q_mu, _, q_scale = q_meta[i]
        scores[i] = q_mu + q_scale * w * acc.astype(np.float32)
    return scores


# ---------------------------------------------------------------------------
# D=128 Codecs (KeySketchDeflated32B + RB2-112 + Composed Carrier)
# ---------------------------------------------------------------------------

def encode_defl128_head_np(
    k_2d: np.ndarray,
    rng: np.random.Generator,
    *,
    prefill_len: int = 2048,
    axis_mode: str = "mean",
    custom_e0: np.ndarray | None = None,
    subtract_mean: bool = True,
) -> dict[str, Any]:
    """Causally encode single-head K[L, 128] -> KeySketchDeflated32B (exact 32B/key ulong4)."""
    seq_len, d = k_2d.shape
    assert d == 128
    plen = min(prefill_len, seq_len)
    k32 = np.asarray(k_2d, dtype=np.float32)

    mu = k32[:plen].mean(axis=0).astype(np.float16).astype(np.float32) if subtract_mean else np.zeros(d, dtype=np.float32)
    kc = k32 - mu[None, :]
    kc_pre = kc[:plen]

    if axis_mode == "mean":
        e0 = causal_mean_axis_np(mu)
    elif axis_mode == "pc1":
        e0 = causal_top1_pc_np(kc_pre)
    elif axis_mode == "custom":
        assert custom_e0 is not None
        e0 = causal_mean_axis_np(custom_e0)
    else:
        raise ValueError(f"Unknown axis_mode {axis_mode!r}")

    rms_pre = float(np.sqrt(np.mean(np.sum(kc_pre ** 2, axis=1))))
    s_head = float(np.float16(max(rms_pre, 1e-3)))

    p_orth = cu.make_householder_basis(e0)      # (127, 128)
    r127 = cu.sample_haar_orthogonal(127, rng)  # (127, 127)
    r_eff = (r127 @ p_orth).astype(np.float32)

    a_exact = kc @ e0
    a_u8 = cu.encode_fp8_e4m3_u8(a_exact / s_head).astype(np.uint64)

    y = kc @ r_eff.T
    y_norm = np.linalg.norm(y, axis=1).astype(np.float32)
    y_safe = np.maximum(y_norm, 1e-8)
    y_u = y / y_safe[:, None]

    s0_b = y >= 0.0
    s0 = np.where(s0_b, 1.0, -1.0).astype(np.float32)
    mag_b = (np.abs(y_u) * math.sqrt(127.0)) >= cu.T_LM
    s1_b = s0_b ^ (~mag_b)
    s1 = np.where(s1_b, 1.0, -1.0).astype(np.float32)

    cm = np.empty_like(y_u)
    cm[:, :112] = (cu.LAM0 * s0[:, :112] + cu.LAM1 * s1[:, :112]) / math.sqrt(127.0)
    cm[:, 112:] = (cu.MU1 * s0[:, 112:]) / math.sqrt(127.0)
    denom = np.sum(cm * y, axis=1)
    w_exact = np.where((y_norm > 1e-6) & (denom > 1e-6), (y_norm ** 2) / np.maximum(denom, 1e-8), 0.0)
    w_u8 = cu.encode_ufp8_e4m4_u8(w_exact / s_head).astype(np.uint64)

    valid = y_norm > 1e-6
    s0_b = np.where(valid[:, None], s0_b, False)
    s1_b = np.where(valid[:, None], s1_b, False)

    s0_hi_64 = np.zeros((seq_len, 64), dtype=bool)
    s0_hi_64[:, :63] = s0_b[:, 64:127]

    keys_u64 = np.zeros((seq_len, 4), dtype=np.uint64)
    keys_u64[:, 0] = h1.pack_bits_u64_lsb(s0_b[:, :64])
    keys_u64[:, 1] = h1.pack_bits_u64_lsb(s0_hi_64)
    keys_u64[:, 2] = h1.pack_bits_u64_lsb(s1_b[:, :64])
    keys_u64[:, 3] = (
        h1.pack_bits_u64_lsb(s1_b[:, 64:112])
        | (a_u8 << np.uint64(48))
        | (w_u8 << np.uint64(56))
    )
    return {
        "keys_u64": keys_u64,
        "mu": mu,
        "e0": e0,
        "s_head": s_head,
        "r_eff": r_eff,
    }


def score_defl128_head_np(q_2d: np.ndarray, pack: dict[str, Any]) -> np.ndarray:
    nq = q_2d.shape[0]
    qp, qm = h1.encode_defl128_queries_np(
        q_2d,
        pack["mu"][None, :],
        pack["e0"][None, :],
        np.array([pack["s_head"]], dtype=np.float32),
        pack["r_eff"][None, :, :],
        gqa_ratio=nq,
    )
    return h1.score_defl128_numpy_ref(qp, qm, pack["keys_u64"][None, :, :])


def score_rb2_112_head_np(
    q_2d: np.ndarray,
    k_2d: np.ndarray,
    rng: np.random.Generator,
    *,
    prefill_len: int = 2048,
) -> np.ndarray:
    """Bit-exact NumPy scorer for non-deflated RB2-112-FP16-Q4 (exact 32B/key ulong4)."""
    nq = q_2d.shape[0]
    seq_len = k_2d.shape[0]
    r_haar = cu.sample_haar_orthogonal(128, rng)
    keys_u64, mus = p2.encode_rb2_112_fp16_keys_np(k_2d[None, :, :], r_haar, prefill_len=prefill_len)
    qp, qm = p2.encode_rb2_112_queries_np(q_2d, r_haar, mus, gqa_ratio=nq)

    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    mask48 = np.uint64(0x0000FFFFFFFFFFFF)

    def _pop64(arr_u64: np.ndarray) -> np.ndarray:
        b = arr_u64.view(np.uint8).reshape(*arr_u64.shape, 8)
        return np.sum(pop_lut[b], axis=-1, dtype=np.int32)

    k0, k1, k2, k3 = (keys_u64[0, :, j] for j in range(4))
    s1_hi = k3 & mask48
    w = (k3 >> np.uint64(48)).astype(np.uint16).view(np.float16).astype(np.float32)

    scores = np.empty((nq, seq_len), dtype=np.float32)
    for i in range(nq):
        acc0 = np.zeros(seq_len, dtype=np.int32)
        acc1 = np.zeros(seq_len, dtype=np.int32)
        for b in range(4):
            p0 = _pop64(k0 ^ qp[i, b]) + _pop64(k1 ^ qp[i, 4 + b])
            p1 = _pop64(k2 ^ qp[i, b]) + _pop64(s1_hi ^ qp[i, 8 + b])
            wt = 1 << b
            acc0 += wt * (128 - 2 * p0)
            acc1 += wt * (112 - 2 * p1)
        q_mu, q_scale = qm[i]
        scores[i] = q_mu + q_scale * w * (acc0.astype(np.float32) + np.float32(cu.LAM_RATIO) * acc1.astype(np.float32))
    return scores


def compose_carrier_residual_np(
    k_pre: np.ndarray,
    rope_cs: np.ndarray,
    prefill_len: int,
    *,
    rot_dims: int = ROPE_DIMS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal pre-RoPE carrier c_pre and rotated residual k_res = R_j(k_pre - c_pre)."""
    seq_len = k_pre.shape[0]
    plen = min(prefill_len, seq_len)
    kp32 = np.asarray(k_pre, dtype=np.float32)
    c_pre = kp32[:plen].mean(axis=0).astype(np.float16).astype(np.float32)
    half = rot_dims // 2
    c_cos = rope_cs[:, :half]
    c_sin = rope_cs[:, half : 2 * half]
    kp_c = kp32 - c_pre[None, :]
    k_res = kp_c.copy()
    a, b = kp_c[:, :half], kp_c[:, half : 2 * half]
    k_res[:, :half] = a * c_cos - b * c_sin
    k_res[:, half : 2 * half] = b * c_cos + a * c_sin
    return c_pre, k_res


# ---------------------------------------------------------------------------
# Retrieval / Attention Mass Metrics (Raw AND Sink+Window Guarded!)
# ---------------------------------------------------------------------------

def eval_real_attention_metrics(
    exact_logits: np.ndarray,
    approx_logits: np.ndarray,
    *,
    scale: float,
    ks: tuple[int, ...] = (64, 128, 256, 512),
    n_sinks: int = 16,
    n_local: int = 128,
) -> dict[str, float]:
    """Evaluate exact vs approx dot-product scores (raw logits before 1/sqrt(D)) over (N_q, L).

    Reports:
      - score_mse (raw dot product MSE)
      - scaled_logit_mse ((dot * scale) MSE)
      - score_cos (mean cosine similarity between exact and approx score vectors)
      - unguarded Rec@64, Mass@64, Mass@256, Mass@512
      - sink+window guarded (16 sinks + 128 local + top-(k - 144) middle) Mass@k for k in {256, 512},
        plus middle-only Rec@64 (recall of top-64 NON-sink/NON-local keys!).
    """
    nq, seq_len = exact_logits.shape
    ex_scaled = exact_logits * scale
    ap_scaled = approx_logits * scale

    mse_raw = float(np.mean((approx_logits - exact_logits) ** 2))
    mse_scaled = float(np.mean((ap_scaled - ex_scaled) ** 2))

    # Exact softmax probabilities
    ex_shift = ex_scaled - np.max(ex_scaled, axis=-1, keepdims=True)
    w_ex = np.exp(np.clip(ex_shift, -60.0, 0.0))
    p_ex = w_ex / np.maximum(np.sum(w_ex, axis=-1, keepdims=True), 1e-12)

    # Mean cosine of centered score vectors (shift-invariant ranking quality)
    ex_c = exact_logits - np.mean(exact_logits, axis=-1, keepdims=True)
    ap_c = approx_logits - np.mean(approx_logits, axis=-1, keepdims=True)
    cos_list = np.sum(ex_c * ap_c, axis=-1) / (
        np.linalg.norm(ex_c, axis=-1) * np.linalg.norm(ap_c, axis=-1) + 1e-12
    )

    out: dict[str, float] = {
        "score_mse": round(mse_raw, 6),
        "scaled_logit_mse": round(mse_scaled, 6),
        "centered_score_corr": round(float(np.mean(cos_list)), 6),
    }

    # Unguarded Rec@k and Mass@k (fraction of total softmax mass captured!)
    for k in ks:
        kk = min(k, seq_len)
        t_top = np.argpartition(-exact_logits, kk - 1, axis=-1)[:, :kk]
        p_top = np.argpartition(-approx_logits, kk - 1, axis=-1)[:, :kk]
        recs = []
        masses = []
        masses_rel = []
        for i in range(nq):
            recs.append(len(set(t_top[i].tolist()) & set(p_top[i].tolist())) / float(kk))
            m_p = float(np.sum(p_ex[i, p_top[i]]))
            m_t = float(np.sum(p_ex[i, t_top[i]]))
            masses.append(m_p)
            masses_rel.append(m_p / max(m_t, 1e-12))
        out[f"rec_at_{k}_pct"] = round(float(np.mean(recs)) * 100.0, 2)
        out[f"mass_at_{k}_pct"] = round(float(np.mean(masses)) * 100.0, 2)
        out[f"rel_mass_at_{k}_pct"] = round(float(np.mean(masses_rel)) * 100.0, 2)

    # Sink + local window guarded metrics (sinks 0..n_sinks-1, local seq_len-n_local..seq_len-1)
    mid_lo = min(n_sinks, seq_len)
    mid_hi = max(mid_lo, seq_len - n_local)
    n_guard = mid_lo + (seq_len - mid_hi)
    mid_len = mid_hi - mid_lo

    if mid_len > 64:
        ex_mid = exact_logits[:, mid_lo:mid_hi]
        ap_mid = approx_logits[:, mid_lo:mid_hi]
        p_mid = p_ex[:, mid_lo:mid_hi]
        guard_mass = np.sum(p_ex[:, :mid_lo], axis=-1) + np.sum(p_ex[:, mid_hi:], axis=-1)

        # Middle-only Rec@64 (long-range non-sink retrieval!)
        t_m64 = np.argpartition(-ex_mid, 63, axis=-1)[:, :64]
        p_m64 = np.argpartition(-ap_mid, 63, axis=-1)[:, :64]
        mid_rec64 = [len(set(t_m64[i].tolist()) & set(p_m64[i].tolist())) / 64.0 for i in range(nq)]
        out["mid_rec_at_64_pct"] = round(float(np.mean(mid_rec64)) * 100.0, 2)

        for k in ks:
            k_mid = max(1, min(mid_len, k - n_guard))
            if k <= n_guard:
                # If k <= 144, evaluate middle top-k + guard separately (k_mid = min(k, mid_len))
                k_mid = min(k, mid_len)
                p_mk = np.argpartition(-ap_mid, k_mid - 1, axis=-1)[:, :k_mid]
                t_mk = np.argpartition(-ex_mid, k_mid - 1, axis=-1)[:, :k_mid]
                m_g = [float(guard_mass[i] + np.sum(p_mid[i, p_mk[i]])) for i in range(nq)]
                m_o = [float(guard_mass[i] + np.sum(p_mid[i, t_mk[i]])) for i in range(nq)]
                out[f"guarded_plus_{k}_mass_pct"] = round(float(np.mean(m_g)) * 100.0, 2)
                out[f"guarded_plus_{k}_oracle_mass_pct"] = round(float(np.mean(m_o)) * 100.0, 2)
            else:
                p_mk = np.argpartition(-ap_mid, k_mid - 1, axis=-1)[:, :k_mid]
                t_mk = np.argpartition(-ex_mid, k_mid - 1, axis=-1)[:, :k_mid]
                m_g = [float(guard_mass[i] + np.sum(p_mid[i, p_mk[i]])) for i in range(nq)]
                m_o = [float(guard_mass[i] + np.sum(p_mid[i, t_mk[i]])) for i in range(nq)]
                out[f"guarded_total_{k}_mass_pct"] = round(float(np.mean(m_g)) * 100.0, 2)
                out[f"guarded_total_{k}_oracle_mass_pct"] = round(float(np.mean(m_o)) * 100.0, 2)

    return out


# ---------------------------------------------------------------------------
# Fast Live Decode KeySketch Wrapper (GPU-backed for Exp 2!)
# ---------------------------------------------------------------------------

def append_single_key_defl256_np(
    k_vec: np.ndarray,
    mu: np.ndarray,
    e0: np.ndarray,
    s_head: float,
    r_eff: np.ndarray,
    n_sign_bits: int,
) -> tuple[np.ndarray, int]:
    """Encode 1 new decode key k_vec[256] causally using frozen prefill (mu, e0, s_head, r_eff)."""
    kc = k_vec.astype(np.float32) - mu
    proj_unbias = 255.0 / float(n_sign_bits)
    a_val = float(np.dot(kc, e0))
    a_u8 = int(cu.encode_fp8_e4m3_u8(np.array([a_val / s_head], dtype=np.float32))[0])
    y = r_eff @ kc
    y_norm = float(np.linalg.norm(y))
    denom = float(np.sum(np.abs(y))) / math.sqrt(float(n_sign_bits))
    w_exact = (proj_unbias * (y_norm ** 2) / max(denom, 1e-8)) if (y_norm > 1e-6 and denom > 1e-6) else 0.0
    w_u8 = int(cu.encode_ufp8_e4m4_u8(np.array([w_exact / s_head], dtype=np.float32))[0])
    s0_b = (y >= 0.0) if y_norm > 1e-6 else np.zeros(n_sign_bits, dtype=bool)

    u64 = np.zeros(4, dtype=np.uint64)
    u64[0] = h1.pack_bits_u64_lsb(s0_b[0:64])
    u64[1] = h1.pack_bits_u64_lsb(s0_b[64:128])
    u64[2] = h1.pack_bits_u64_lsb(s0_b[128:192])
    if n_sign_bits == 240:
        u64[3] = (
            h1.pack_bits_u64_lsb(s0_b[192:240])
            | (np.uint64(a_u8) << np.uint64(48))
            | (np.uint64(w_u8) << np.uint64(56))
        )
        return u64, 0
    s_last = np.zeros(64, dtype=bool)
    s_last[:63] = s0_b[192:255]
    u64[3] = h1.pack_bits_u64_lsb(s_last)
    aw = a_u8 | (w_u8 << 8)
    return u64, aw


def build_single_head_geometry_stats(
    k_pre: np.ndarray,
    k_post: np.ndarray,
    *,
    prefill_len: int,
    rot_dims: int = ROPE_DIMS,
) -> dict[str, float]:
    """Compute exact real-LLM geometric invariants for a single KV head [L, D]."""
    seq_len, d = k_post.shape
    plen = min(prefill_len, seq_len)
    kp = np.asarray(k_pre, dtype=np.float64)
    k = np.asarray(k_post, dtype=np.float64)

    # 1. Pre-RoPE additive carrier fraction (overall, RoPE slice, NoPE slice)
    c_pre = kp[:plen].mean(axis=0)
    e_kp = float(np.mean(np.sum(kp ** 2, axis=1)))
    carrier_frac_all = float(np.sum(c_pre ** 2)) / max(e_kp, 1e-12)

    e_kp_rot = float(np.mean(np.sum(kp[:, :rot_dims] ** 2, axis=1)))
    carrier_frac_rot = float(np.sum(c_pre[:rot_dims] ** 2)) / max(e_kp_rot, 1e-12)

    e_kp_nope = float(np.mean(np.sum(kp[:, rot_dims:] ** 2, axis=1)))
    carrier_frac_nope = float(np.sum(c_pre[rot_dims:] ** 2)) / max(e_kp_nope, 1e-12)
    rope_energy_share = e_kp_rot / max(e_kp, 1e-12)

    # 2. Post-RoPE additive centroid fraction (overall, RoPE slice, NoPE slice)
    mu = k[:plen].mean(axis=0)
    e_k = float(np.mean(np.sum(k ** 2, axis=1)))
    centroid_frac_all = float(np.sum(mu ** 2)) / max(e_k, 1e-12)

    e_k_rot = float(np.mean(np.sum(k[:, :rot_dims] ** 2, axis=1)))
    centroid_frac_rot = float(np.sum(mu[:rot_dims] ** 2)) / max(e_k_rot, 1e-12)

    e_k_nope = float(np.mean(np.sum(k[:, rot_dims:] ** 2, axis=1)))
    centroid_frac_nope = float(np.sum(mu[rot_dims:] ** 2)) / max(e_k_nope, 1e-12)

    # 3. Post-RoPE residual cone-axis fraction along e0 = mu / ||mu|| AND top-1 PC1
    kc = k - mu[None, :]
    e_kc = float(np.mean(np.sum(kc ** 2, axis=1)))
    mu_norm = float(np.linalg.norm(mu))
    e0 = mu / mu_norm if mu_norm > 1e-9 else np.eye(1, d)[0]
    proj_e0 = kc @ e0
    cone_axis_e0_frac = float(np.mean(proj_e0 ** 2)) / max(e_kc, 1e-12)

    # Also compute top-1 eigenvalue fraction of residual covariance (and its alignment with e0)
    cov_kc = (kc.T @ kc) / float(seq_len)
    evals, evecs = np.linalg.eigh(cov_kc)
    pc1 = evecs[:, -1]
    pc1_frac = float(evals[-1]) / max(float(np.sum(evals)), 1e-12)
    pc1_e0_abs_cos = float(abs(np.dot(pc1, e0)))
    # Top-4 eigenvalue energy fraction
    top4_frac = float(np.sum(evals[-4:])) / max(float(np.sum(evals)), 1e-12)

    # Also compute residual PC1 fraction AFTER pre-RoPE carrier subtraction!
    # Apply RoPE to (k_pre - c_pre)
    pos = np.arange(seq_len, dtype=np.float32)
    rcs = precompute_rope_cs_np(pos, rot_dims=rot_dims)
    _, k_car_res = compose_carrier_residual_np(kp.astype(np.float32), rcs, plen, rot_dims=rot_dims)
    kcr64 = k_car_res.astype(np.float64)
    kcr_mu = kcr64[:plen].mean(axis=0)
    kcr_c = kcr64 - kcr_mu[None, :]
    cov_kcr = (kcr_c.T @ kcr_c) / float(seq_len)
    ev_kcr, _ = np.linalg.eigh(cov_kcr)
    post_carrier_pc1_frac = float(ev_kcr[-1]) / max(float(np.sum(ev_kcr)), 1e-12)
    post_carrier_energy_ratio = float(np.mean(np.sum(kcr64 ** 2, axis=1))) / max(e_kc, 1e-12)

    # 4. Radial CV & Sink-to-Median Radius Ratio
    norms = np.linalg.norm(k, axis=1)
    norms_nosink = norms[16:] if seq_len > 32 else norms
    radial_cv_all = float(np.std(norms) / max(float(np.mean(norms)), 1e-12))
    radial_cv_nosink = float(np.std(norms_nosink) / max(float(np.mean(norms_nosink)), 1e-12))
    med_nosink = float(np.median(norms_nosink))
    sink_max_ratio = float(np.max(norms[:16])) / max(med_nosink, 1e-12) if seq_len > 16 else 1.0
    sink_mean_ratio = float(np.mean(norms[:16])) / max(med_nosink, 1e-12) if seq_len > 16 else 1.0
    # Centered residual radial CV (what RaBitQ/Defl actually sees!)
    c_norms = np.linalg.norm(kc, axis=1)
    c_norms_ns = c_norms[16:] if seq_len > 32 else c_norms
    centered_radial_cv = float(np.std(c_norms) / max(float(np.mean(c_norms)), 1e-12))
    centered_sink_max_ratio = float(np.max(c_norms[:16])) / max(float(np.median(c_norms_ns)), 1e-12) if seq_len > 16 else 1.0

    # Also measure effective cone kappa = ||mu|| / sqrt(E[||k - mu||^2])
    kappa_eff = mu_norm / max(math.sqrt(max(e_kc, 1e-12)), 1e-12)

    return {
        "pre_rope_carrier_frac": round(carrier_frac_all, 6),
        "pre_rope_carrier_frac_rot": round(carrier_frac_rot, 6),
        "pre_rope_carrier_frac_nope": round(carrier_frac_nope, 6),
        "rope_energy_share": round(rope_energy_share, 6),
        "post_rope_centroid_frac": round(centroid_frac_all, 6),
        "post_rope_centroid_frac_rot": round(centroid_frac_rot, 6),
        "post_rope_centroid_frac_nope": round(centroid_frac_nope, 6),
        "post_rope_cone_e0_frac": round(cone_axis_e0_frac, 6),
        "post_rope_cone_e0_vs_iso_x": round(cone_axis_e0_frac * float(d), 3),
        "post_rope_pc1_frac": round(pc1_frac, 6),
        "post_rope_pc1_vs_iso_x": round(pc1_frac * float(d), 3),
        "post_rope_pc1_e0_abs_cos": round(pc1_e0_abs_cos, 6),
        "post_rope_top4_frac": round(top4_frac, 6),
        "post_carrier_pc1_frac": round(post_carrier_pc1_frac, 6),
        "post_carrier_energy_vs_centered": round(post_carrier_energy_ratio, 6),
        "kappa_eff": round(kappa_eff, 4),
        "radial_cv_all": round(radial_cv_all, 6),
        "radial_cv_nosink": round(radial_cv_nosink, 6),
        "sink_max_to_median_ratio": round(sink_max_ratio, 4),
        "sink_mean_to_median_ratio": round(sink_mean_ratio, 4),
        "centered_radial_cv": round(centered_radial_cv, 6),
        "centered_sink_max_ratio": round(centered_sink_max_ratio, 4),
    }
