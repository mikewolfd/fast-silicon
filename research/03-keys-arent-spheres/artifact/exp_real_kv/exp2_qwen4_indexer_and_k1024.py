#!/usr/bin/env python3
"""Experiment 2 Extension: Live Qwen4-35B D=128 Lightning Indexer Compression + k=1024 Guardrail + 16K Fused ABBA.

Runs in a fresh subprocess under `/tmp/m4_gpu_validation.lock` (`peak_phys < 36 GiB`, `+0.0 MiB` swap)
on the EXACT same 32 leak-free split-prefill NoLiMa + MQAR cases (8K & 16K: 10 NoLiMa + 6 MQAR per length)
from `exp2_live_leakfree.py`.

Arm Group 1 — Live D=128 Lightning Indexer Compression inside Qwen4 Native QSA (k=2048 = 512 blocks, BF16 main KV):
  - `oracle_bf16`                       : Full dense BF16 SDPA over all L tokens (retention oracle)
  - `native_qsa_bf16_indexer`           : Native Qwen4 QSA with BF16 pooled index_keys (256 B/block)
  - `indexer_raw_gw_32b`                : 32 B/block (8x compressed) Raw GW 256b unweighted
  - `indexer_rb2_112_32b`               : 32 B/block (8x compressed) non-deflated RB2-112-FP16-Q4
  - `indexer_keysketch_defl128_32b`     : 32 B/block (8x compressed) standalone KeySketchDeflated32B (e0=mu)
  - `indexer_composed_carrier_defl128_32b`: 32 B/block (8x compressed) Composed Carrier + KeySketchDeflated32B
                                            (inline-fused D=128 RoPE carrier Metal kernel, pos_stride=4!)

Arm Group 2 — k=1024 Main-KV Guardrail Verification (k_mid=880, 16 sinks + 880 mid + 128 local = 1024, 2x tighter than QSA):
  - `raw_gw_32b_k1024`                  : 32 B/key Raw GW main-KV shortlister at k=1024 (per-Q)
  - `composed_carrier_defl240_32b_k1024`: 32 B/key Composed Carrier + Defl240-Q4-32B inline-fused at k=1024 (per-Q)

Plus Paired ABBA Qwen4-35B 16K Decode `tok/s` Check:
  - Oracle BF16, Native QSA (2048), Composed Unfused (k=512), Composed Inline-Fused (k=512 & k=1024, perKV & perQ),
    and Native QSA with Inline-Fused 32 B/block Compressed D=128 Indexer!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mlx.core as mx
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import kv_codecs as kvc  # noqa: E402
import common_utils as cu  # noqa: E402
import exp2_live_e2e as e2_old  # noqa: E402
import exp2_live_leakfree as e2_lf  # noqa: E402
import exp3_scaling_and_invariance as e3  # noqa: E402
import fused_carrier_metal as fcm  # noqa: E402
import gw_1bit_kv_attn as gw  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402
import phase2_baselines as p2  # noqa: E402

from fast_qwen4.rung2_eval import (  # noqa: E402
    evaluate_gdn_retention,
    score_qwen4_gdn_suite,
)

N_SINKS = e2_lf.N_SINKS  # 16
N_LOCAL = e2_lf.N_LOCAL  # 128
_U32_SHIFTS_MX: mx.array | None = None


def _pack_sign_bits_u32_gpu(x_256: mx.array) -> mx.array:
    """Pack x >= 0 of shape (N, 256) into (N, 8) uint32 on GPU (matches gw.pack_sign_bits_u32)."""
    global _U32_SHIFTS_MX
    if _U32_SHIFTS_MX is None:
        _U32_SHIFTS_MX = mx.arange(32, dtype=mx.uint32)
        mx.eval(_U32_SHIFTS_MX)
    bits = (x_256 >= 0.0).astype(mx.uint32).reshape(*x_256.shape[:-1], 8, 32)
    return mx.sum(bits << _U32_SHIFTS_MX, axis=-1)


def _encode_rb2_112_with_frozen_params(
    k_2d: np.ndarray,
    r_haar: np.ndarray,
    mu: np.ndarray,
) -> np.ndarray:
    """Stateless RB2-112-FP16-Q4 block encoder using frozen causal prefill (r_haar, mu) -> (1, n, 4) u64."""
    kc = np.asarray(k_2d, dtype=np.float32) - mu[None, :]
    norms = np.linalg.norm(kc, axis=1).astype(np.float32)
    norms_safe = np.maximum(norms, 1e-8)
    rk = kc @ r_haar.T
    rk_u = rk / norms_safe[:, None]
    s0_b = rk >= 0.0
    s0 = np.where(s0_b, 1.0, -1.0).astype(np.float32)
    mag_b = (np.abs(rk_u) * math.sqrt(128.0)) >= cu.T_LM
    s1_b = s0_b ^ (~mag_b)
    s1 = np.where(s1_b, 1.0, -1.0).astype(np.float32)

    cm = np.empty_like(rk_u)
    cm[:, :112] = (cu.LAM0 * s0[:, :112] + cu.LAM1 * s1[:, :112]) / math.sqrt(128.0)
    cm[:, 112:] = (cu.MU1 * s0[:, 112:]) / math.sqrt(128.0)
    denom = np.sum(cm * rk, axis=1)
    w_ex = np.where((norms > 1e-6) & (denom > 1e-6), (norms ** 2) / np.maximum(denom, 1e-8), 0.0)
    w_f16 = np.clip(w_ex, 0.0, 65504.0).astype(np.float16)
    w_u16 = w_f16.view(np.uint16).astype(np.uint64)

    out = np.empty((1, kc.shape[0], 4), dtype=np.uint64)
    out[0, :, 0] = p2.pack_bits_u64_lsb(s0_b[:, :64])
    out[0, :, 1] = p2.pack_bits_u64_lsb(s0_b[:, 64:128])
    out[0, :, 2] = p2.pack_bits_u64_lsb(s1_b[:, :64])
    out[0, :, 3] = p2.pack_bits_u64_lsb(s1_b[:, 64:112]) | (w_u16 << np.uint64(48))
    return out


# ---------------------------------------------------------------------------
# Per-Layer D=128 Qwen4 Lightning Indexer 32 B/block GPU Sketch Bundle
# ---------------------------------------------------------------------------

class IndexerSketchBundle:
    """Holds causal 32 B/block (8x compressed) GPU sketches for one Qwen4 QSA Lightning Indexer layer.

    All codec parameters (gmat/med_kn, r_haar/mu, c_pre, e0/s_head/r_eff) are strictly causal
    and frozen on the first `prefill_blocks` (= 512 blocks = 2048 haystack tokens) BEFORE
    the question arrives. Any new blocks completed during question prefill or decode are
    causally encoded on-the-fly with the frozen parameters (ZERO BF16 pooled_keys reads!).
    """

    def __init__(
        self,
        pooled_pre_np: np.ndarray,   # (N_hay_blk, 128) float32
        pooled_post_np: np.ndarray,  # (N_hay_blk, 128) float32
        *,
        prefill_blocks: int = 512,
        compress_ratio: int = 4,
        seed: int = 7000,
    ) -> None:
        n_blk, d = pooled_post_np.shape
        assert d == 128
        self.n_hay_blk = n_blk
        self.ratio = compress_ratio
        plen = min(prefill_blocks, n_blk)

        # 1. Raw GW 256b unweighted (exact 32 B/block = 8 uint32, matching Exp 1 raw_gw_256b_unweighted_32b)
        rng_gw = np.random.default_rng(seed + 1)
        self.gmat_np = rng_gw.standard_normal((256, 128)).astype(np.float32)
        self.gmat_mx = mx.array(self.gmat_np, dtype=mx.float32)
        self.med_kn = float(np.median(np.linalg.norm(pooled_post_np[:plen], axis=1)))
        k_gw_bits = gw.pack_sign_bits_u32(pooled_post_np @ self.gmat_np.T)[None, :, :]  # (1, N_blk, 8)
        self.gw_bits_base_mx = mx.array(k_gw_bits, dtype=mx.uint32)

        # 2. Non-deflated RB2-112-FP16-Q4 (exact 32 B/block ulong4)
        rng_rb = np.random.default_rng(seed + 4)
        self.rb_haar_np = cu.sample_haar_orthogonal(128, rng_rb)
        self.rb_mu_np = pooled_post_np[:plen].mean(axis=0).astype(np.float16).astype(np.float32)
        rb_u64 = _encode_rb2_112_with_frozen_params(pooled_post_np, self.rb_haar_np, self.rb_mu_np)
        self.rb_u64_base_mx = mx.array(rb_u64, dtype=mx.uint64)

        # 3. Standalone KeySketchDeflated32B (exact 32 B/block ulong4, causal e0 = mu/||mu||)
        pk_dm = kvc.encode_defl128_head_np(
            pooled_post_np, np.random.default_rng(seed + 5), prefill_len=plen, axis_mode="mean"
        )
        self.defl_pk = pk_dm
        self.defl_u64_base_mx = mx.array(pk_dm["keys_u64"][None, :, :], dtype=mx.uint64)
        self.defl_mus_mx = mx.array(pk_dm["mu"][None, :], dtype=mx.float32)
        self.defl_e0s_mx = mx.array(pk_dm["e0"][None, :], dtype=mx.float32)
        self.defl_sh_mx = mx.array([pk_dm["s_head"]], dtype=mx.float32)
        self.defl_reff_mx = mx.array(pk_dm["r_eff"][None, :, :], dtype=mx.float16)

        # 4. Composed Carrier + KeySketchDeflated32B (exact 32 B/block ulong4, causal c_pre + e0 = pc1)
        blk_pos = np.arange(0, n_blk * compress_ratio, compress_ratio, dtype=np.float32)
        blk_rcs = kvc.precompute_rope_cs_np(blk_pos, rot_dims=kvc.ROPE_DIMS)
        c_pre, k_res = kvc.compose_carrier_residual_np(pooled_pre_np, blk_rcs, prefill_len=plen, rot_dims=kvc.ROPE_DIMS)
        self.c_pre_np = c_pre
        self.c_pre_mx = mx.array(c_pre[None, :], dtype=mx.float32)
        pk_cp = kvc.encode_defl128_head_np(
            k_res, np.random.default_rng(seed + 7), prefill_len=plen, axis_mode="pc1"
        )
        self.comp_pk = pk_cp
        self.comp_u64_base_mx = mx.array(pk_cp["keys_u64"][None, :, :], dtype=mx.uint64)
        self.comp_mus_mx = mx.array(pk_cp["mu"][None, :], dtype=mx.float32)
        self.comp_e0s_mx = mx.array(pk_cp["e0"][None, :], dtype=mx.float32)
        self.comp_sh_mx = mx.array([pk_cp["s_head"]], dtype=mx.float32)
        self.comp_reff_mx = mx.array(pk_cp["r_eff"][None, :, :], dtype=mx.float16)

        mx.eval(
            self.gmat_mx, self.gw_bits_base_mx, self.rb_u64_base_mx,
            self.defl_u64_base_mx, self.defl_mus_mx, self.defl_e0s_mx, self.defl_sh_mx, self.defl_reff_mx,
            self.c_pre_mx, self.comp_u64_base_mx, self.comp_mus_mx, self.comp_e0s_mx, self.comp_sh_mx, self.comp_reff_mx,
        )

        # Per-arm dynamic tail cache (reset between arms so base haystack sketch is untouched!)
        self._dyn_codec: str = ""
        self._dyn_n_blk: int = n_blk
        self._dyn_buf_mx: mx.array | None = None
        self._dyn_unit_norms_mx: mx.array | None = None

    def reset_dynamic(self) -> None:
        self._dyn_codec = ""
        self._dyn_n_blk = self.n_hay_blk
        self._dyn_buf_mx = None
        self._dyn_unit_norms_mx = None

    def _get_live_sketch_buf(self, codec: str, pooled_post_mx: mx.array) -> mx.array:
        """Return contiguous compressed sketch covering [0..N_comp), causally encoding new tail blocks."""
        n_comp = int(pooled_post_mx.shape[1])
        if self._dyn_codec == codec and self._dyn_n_blk == n_comp and self._dyn_buf_mx is not None:
            return self._dyn_buf_mx

        if n_comp <= self.n_hay_blk:
            if codec == "indexer_raw_gw_32b":
                buf = self.gw_bits_base_mx[:, :n_comp, :]
            elif codec == "indexer_rb2_112_32b":
                buf = self.rb_u64_base_mx[:, :n_comp, :]
            elif codec == "indexer_keysketch_defl128_32b":
                buf = self.defl_u64_base_mx[:, :n_comp, :]
            elif codec == "indexer_composed_carrier_defl128_32b":
                buf = self.comp_u64_base_mx[:, :n_comp, :]
            else:
                raise ValueError(f"Unknown indexer codec {codec!r}")
        else:
            # Causally encode newly completed blocks [n_hay_blk .. n_comp) using FROZEN prefill params!
            tail_mx = pooled_post_mx[0, self.n_hay_blk : n_comp].astype(mx.float32)
            mx.eval(tail_mx)
            tail_np = np.array(tail_mx, copy=False)  # (n_new, 128)
            if codec == "indexer_raw_gw_32b":
                t_bits = mx.array(gw.pack_sign_bits_u32(tail_np @ self.gmat_np.T)[None, :, :], dtype=mx.uint32)
                buf = mx.concatenate([self.gw_bits_base_mx, t_bits], axis=1)
            elif codec == "indexer_rb2_112_32b":
                t_u64 = mx.array(_encode_rb2_112_with_frozen_params(tail_np, self.rb_haar_np, self.rb_mu_np), dtype=mx.uint64)
                buf = mx.concatenate([self.rb_u64_base_mx, t_u64], axis=1)
            elif codec == "indexer_keysketch_defl128_32b":
                pk = self.defl_pk
                t_u64 = mx.array(
                    e3._encode_defl128_with_frozen_params(
                        tail_np[None, :, :], pk["mu"][None, :], pk["e0"][None, :],
                        np.array([pk["s_head"]], dtype=np.float32), pk["r_eff"][None, :, :],
                    ),
                    dtype=mx.uint64,
                )
                buf = mx.concatenate([self.defl_u64_base_mx, t_u64], axis=1)
            elif codec == "indexer_composed_carrier_defl128_32b":
                # Exact linearity identity: R(pos)(k_pre - c_pre) = k_post - R(pos) c_pre!
                pos_tail = np.arange(self.n_hay_blk, n_comp, dtype=np.float32) * float(self.ratio)
                c_rot = kvc.apply_partial_rope_np(
                    np.broadcast_to(self.c_pre_np[None, :], (len(pos_tail), 128)), pos_tail
                )
                k_res_tail = tail_np - c_rot
                pk = self.comp_pk
                t_u64 = mx.array(
                    e3._encode_defl128_with_frozen_params(
                        k_res_tail[None, :, :], pk["mu"][None, :], pk["e0"][None, :],
                        np.array([pk["s_head"]], dtype=np.float32), pk["r_eff"][None, :, :],
                    ),
                    dtype=mx.uint64,
                )
                buf = mx.concatenate([self.comp_u64_base_mx, t_u64], axis=1)
            else:
                raise ValueError(f"Unknown indexer codec {codec!r}")

        self._dyn_codec = codec
        self._dyn_n_blk = n_comp
        self._dyn_buf_mx = buf
        if codec == "indexer_raw_gw_32b":
            self._dyn_unit_norms_mx = mx.ones((1, n_comp), dtype=mx.float16)
        return buf

    def score_query_chunk_gpu(self, codec: str, query_1_4_t_128: mx.array, pooled_post_mx: mx.array) -> mx.array:
        """Score QSA indexer queries [1, 4, T, 128] against all N_comp blocks -> [1, T, N_comp] ReLU block scores."""
        t_len = int(query_1_4_t_128.shape[2])
        buf = self._get_live_sketch_buf(codec, pooled_post_mx)
        scale = 1.0 / math.sqrt(128.0)

        if codec == "indexer_raw_gw_32b":
            assert self._dyn_unit_norms_mx is not None
            # Vectorize query projection across all T tokens at once!
            q_all = query_1_4_t_128[0].transpose(1, 0, 2).reshape(t_len * 4, 128).astype(mx.float32)
            q_norms = mx.sqrt(mx.sum(q_all * q_all, axis=-1, keepdims=True)) * self.med_kn
            q_bits_all = _pack_sign_bits_u32_gpu(q_all @ self.gmat_mx.T)
            outs = []
            for j in range(t_len):
                qb_j = q_bits_all[j * 4 : (j + 1) * 4]
                qn_j = q_norms[j * 4 : (j + 1) * 4]
                raw = gw.gw_1bit_score_metal(qb_j, buf, self._dyn_unit_norms_mx) * qn_j
                outs.append(mx.sum(mx.maximum(raw, 0.0), axis=0) * scale)
            return mx.stack(outs, axis=0)[None, :, :]

        if codec == "indexer_rb2_112_32b":
            q_all_mx = query_1_4_t_128[0].transpose(1, 0, 2).reshape(t_len * 4, 128).astype(mx.float32)
            mx.eval(q_all_mx)
            q_all_np = np.array(q_all_mx, copy=False)
            qp_np, qm_np = p2.encode_rb2_112_queries_np(
                q_all_np, self.rb_haar_np, self.rb_mu_np[None, :], gqa_ratio=t_len * 4
            )
            qp_all = mx.array(qp_np, dtype=mx.uint64)
            qm_all = mx.array(qm_np, dtype=mx.float32)
            outs = []
            for j in range(t_len):
                raw = p2.rb2_112_score_metal(qp_all[j * 4 : (j + 1) * 4], qm_all[j * 4 : (j + 1) * 4], buf)
                outs.append(mx.sum(mx.maximum(raw, 0.0), axis=0) * scale)
            return mx.stack(outs, axis=0)[None, :, :]

        if codec == "indexer_keysketch_defl128_32b":
            outs = []
            for j in range(t_len):
                q_2d = query_1_4_t_128[0, :, j, :].astype(mx.bfloat16)
                qp, qm = h1.q_defl128_prep_metal(
                    q_2d, self.defl_mus_mx, self.defl_e0s_mx, self.defl_sh_mx, self.defl_reff_mx
                )
                raw = h1.score_defl128_metal(qp, qm, buf)
                outs.append(mx.sum(mx.maximum(raw, 0.0), axis=0) * scale)
            return mx.stack(outs, axis=0)[None, :, :]

        if codec == "indexer_composed_carrier_defl128_32b":
            outs = []
            for j in range(t_len):
                q_2d = query_1_4_t_128[0, :, j, :].astype(mx.bfloat16)
                qp, qm, qab = fcm.q_composed_defl128_prep_metal(
                    q_2d, self.comp_mus_mx, self.comp_e0s_mx, self.comp_sh_mx, self.comp_reff_mx, self.c_pre_mx
                )
                raw = fcm.score_composed_defl128_metal(
                    qp, qm, qab, buf, variant="phasor_tile4", pos_stride=self.ratio
                )
                outs.append(mx.sum(mx.maximum(raw, 0.0), axis=0) * scale)
            return mx.stack(outs, axis=0)[None, :, :]

        raise ValueError(f"Unknown indexer codec {codec!r}")


# ---------------------------------------------------------------------------
# Lightweight Main-KV Bundle for Arm Group 2 (only Raw GW & Composed Fused!)
# ---------------------------------------------------------------------------

class MainKVK1024Bundle:
    """Memory-lean per-layer D=256 bundle holding ONLY Raw GW (32B) and Composed Defl240 (32B)."""

    def __init__(
        self,
        k_pre_np: np.ndarray,   # (2, L, 256)
        k_post_np: np.ndarray,  # (2, L, 256)
        rope_cs_np: np.ndarray, # (L, 64)
        *,
        prefill_len: int = 2048,
        seed: int = 42,
    ) -> None:
        h_kv, seq_len, d = k_post_np.shape
        assert d == 256
        self.h_kv = h_kv
        self.seq_len = seq_len
        plen = min(prefill_len, seq_len)

        rng = np.random.default_rng(seed)
        rad = rng.choice([-1.0, 1.0], size=(256,)).astype(np.float32)
        self.rad_mx = mx.array(rad, dtype=mx.float32)

        # 1. Raw GW 32B
        k_raw_fwht = cu.fwht_last(k_post_np * rad[None, None, :])
        self.raw_gw_bits_mx = mx.array(gw.pack_sign_bits_u32(k_raw_fwht), dtype=mx.uint32)
        self.unit_norms_mx = mx.ones((h_kv, seq_len), dtype=mx.float16)

        # 2. Composed Pre-RoPE Carrier + Defl240-Q4-32B (exact 32B/key, causal e0 = pc1)
        c_pre_list, k_car_list = [], []
        for h in range(h_kv):
            cp, kr = kvc.compose_carrier_residual_np(k_pre_np[h], rope_cs_np, prefill_len=plen)
            c_pre_list.append(cp)
            k_car_list.append(kr)
        self.c_pre_mx = mx.array(np.stack(c_pre_list, axis=0), dtype=mx.float32)
        k_car_arr = np.stack(k_car_list, axis=0)
        (
            self.comp_u64_mx,
            self.comp_mus_mx,
            self.comp_e0s_mx,
            self.comp_sh_mx,
            self.comp_reff_mx,
        ) = e2_old.LayerSketchBundle._pack_defl(k_car_arr, axis_mode="pc1", prefill_len=plen, seed=seed + 200)

        mx.eval(
            self.rad_mx, self.raw_gw_bits_mx, self.unit_norms_mx, self.c_pre_mx,
            self.comp_u64_mx, self.comp_mus_mx, self.comp_e0s_mx, self.comp_sh_mx, self.comp_reff_mx,
        )

    def score_middle_gpu(self, codec: str, q_bf16: mx.array, mid_lo: int, mid_hi: int, rope_cs_mid: mx.array | None = None) -> mx.array:
        if codec == "raw_gw_32b":
            _, q_bits = gw.q_fwht_and_pack_metal(q_bf16, self.rad_mx)
            return gw.gw_1bit_score_metal(q_bits, self.raw_gw_bits_mx, self.unit_norms_mx)[:, mid_lo:mid_hi]
        if codec == "composed_fused":
            qp, qm, qab = fcm.q_composed_defl256_prep_metal(
                q_bf16, self.comp_mus_mx, self.comp_e0s_mx, self.comp_sh_mx, self.comp_reff_mx, self.c_pre_mx, 240
            )
            return fcm.score_composed_defl256_metal(
                qp, qm, qab, self.comp_u64_mx,
                variant="spectral_split", start_idx=mid_lo, out_len=mid_hi - mid_lo, pos_offset=mid_lo, pos_stride=1,
            )
        if codec == "composed_unfused":
            assert rope_cs_mid is not None
            gqa = int(q_bf16.shape[0]) // self.h_kv
            qp, qm = h1.q_defl256_prep_metal(q_bf16, self.comp_mus_mx, self.comp_e0s_mx, self.comp_sh_mx, self.comp_reff_mx, 240)
            sc = h1.score_defl256_metal(qp, qm, self.comp_u64_mx, None, 240)[:, mid_lo:mid_hi]
            return sc + kvc.carrier_rope_scores_mlx(q_bf16, self.c_pre_mx, rope_cs_mid, gqa_ratio=gqa)
        raise ValueError(f"Unknown main codec {codec!r}")


# ---------------------------------------------------------------------------
# Parity Verification of IndexerSketchBundle vs Exact Exp 1 NumPy Reference
# ---------------------------------------------------------------------------

def verify_indexer_bundle_parity() -> dict[str, float]:
    rng = np.random.default_rng(12842)
    n_blk = 600
    ppre = cu.make_kv_regime_iib_cone(n_blk, 128, 4, seed=911)[0]
    pos = np.arange(0, n_blk * 4, 4, dtype=np.float32)
    ppost = kvc.apply_partial_rope_np(ppre, pos)
    # Build bundle on first 560 blocks, then dynamically append 40 blocks!
    bundle = IndexerSketchBundle(ppre[:560], ppost[:560], prefill_blocks=512, compress_ratio=4, seed=7000)
    q_np = rng.standard_normal((1, 4, 3, 128)).astype(np.float32)
    q_mx = mx.array(q_np, dtype=mx.bfloat16)
    q_bf_np = np.array(q_mx.astype(mx.float32))
    q_flat = q_bf_np[0].transpose(1, 0, 2).reshape(12, 128)
    pooled_full_mx = mx.array(ppost[None, :, :], dtype=mx.bfloat16)

    scale = 1.0 / math.sqrt(128.0)
    diffs: dict[str, float] = {}

    # Check composed_carrier_defl128_32b (including 40 dynamically appended blocks!)
    rcs_full = kvc.precompute_rope_cs_np(pos, rot_dims=kvc.ROPE_DIMS)
    c_pre_ref, k_res_ref = kvc.compose_carrier_residual_np(ppre, rcs_full, prefill_len=512, rot_dims=kvc.ROPE_DIMS)
    pk_ref = kvc.encode_defl128_head_np(k_res_ref, np.random.default_rng(7007), prefill_len=512, axis_mode="pc1")
    pk_ref_f16 = dict(pk_ref, r_eff=pk_ref["r_eff"].astype(np.float16).astype(np.float32))
    sc_defl_ref = kvc.score_defl128_head_np(q_flat, pk_ref_f16)
    sc_car_ref = kvc.carrier_rope_scores_np(q_flat, c_pre_ref, fcm._exact_rope_cs_f64(pos))
    ref_comp_blk = np.sum(np.maximum((sc_defl_ref + sc_car_ref).reshape(3, 4, n_blk), 0.0), axis=1) * scale

    got_comp = bundle.score_query_chunk_gpu("indexer_composed_carrier_defl128_32b", q_mx, pooled_full_mx)
    mx.eval(got_comp)
    # Compare on base [0..560) (exact) and dynamic tail [560..600) (BF16 pooled_post quantization!)
    d_base = float(np.max(np.abs(ref_comp_blk[:, :560] - np.array(got_comp[0])[:, :560])))
    d_tail = float(np.max(np.abs(ref_comp_blk[:, 560:] - np.array(got_comp[0])[:, 560:])))
    diffs["composed_base_max_abs_diff"] = d_base
    diffs["composed_dyn_tail_max_abs_diff"] = d_tail
    assert d_base <= 5e-4, f"Indexer composed base parity failed: {d_base}"

    # Check raw_gw_32b on base [0..560)
    ref_gw = kvc.score_gw_head_np(q_flat, ppost[:560], mode="raw_unweighted", prefill_len=512, seed=7001, n_hyperplanes=256)
    ref_gw_blk = np.sum(np.maximum(ref_gw.reshape(3, 4, 560), 0.0), axis=1) * scale
    got_gw = bundle.score_query_chunk_gpu("indexer_raw_gw_32b", q_mx, pooled_full_mx[:, :560, :])
    mx.eval(got_gw)
    d_gw = float(np.max(np.abs(ref_gw_blk - np.array(got_gw[0]))))
    diffs["raw_gw_base_max_abs_diff"] = d_gw
    assert d_gw <= 1e-2, f"Indexer raw_gw parity failed: {d_gw}"

    # Check rb2_112 on base [0..560)
    ref_rb = kvc.score_rb2_112_head_np(q_flat, ppost[:560], np.random.default_rng(7004), prefill_len=512)
    ref_rb_blk = np.sum(np.maximum(ref_rb.reshape(3, 4, 560), 0.0), axis=1) * scale
    got_rb = bundle.score_query_chunk_gpu("indexer_rb2_112_32b", q_mx, pooled_full_mx[:, :560, :])
    mx.eval(got_rb)
    d_rb = float(np.max(np.abs(ref_rb_blk - np.array(got_rb[0]))))
    diffs["rb2_112_base_max_abs_diff"] = d_rb
    assert d_rb <= 5e-4, f"Indexer rb2_112 parity failed: {d_rb}"

    print(f"[Parity] IndexerSketchBundle PASS: {diffs}")
    return diffs


# ---------------------------------------------------------------------------
# Main Runner: Qwen4-35B Live D=128 Indexer Compression + k=1024 + 16K ABBA
# ---------------------------------------------------------------------------

def run_qwen4_indexer_and_k1024(lengths: list[int], n_nolima: int = 10, n_mqar: int = 6, prefill_len: int = 2048) -> dict[str, Any]:
    from fast_qwen4 import _decode_kernels as b1
    from fast_qwen4.engine import FastQwen4Engine
    from fast_qwen4.hc import _project
    from fast_qwen4.model import DeltaSlotCache
    from fast_qwen4.qsa import BatchQSAKVCache, QSASelection, Qwen4QSAIndexer, Qwen4SparseAttention

    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    # Exact 8 arms covering Arm Group 1 (D=128 Indexer) + Arm Group 2 (k=1024 Main KV)
    # Tuple: (arm_name, mode, codec, k_mid, shared_kv)
    arms = [
        ("oracle_bf16", "oracle_bf16", "oracle_bf16", 0, False),
        ("native_qsa_bf16_indexer", "native_qsa", "native_qsa", 2048, True),
        ("indexer_raw_gw_32b", "compressed_indexer", "indexer_raw_gw_32b", 2048, True),
        ("indexer_rb2_112_32b", "compressed_indexer", "indexer_rb2_112_32b", 2048, True),
        ("indexer_keysketch_defl128_32b", "compressed_indexer", "indexer_keysketch_defl128_32b", 2048, True),
        ("indexer_composed_carrier_defl128_32b", "compressed_indexer", "indexer_composed_carrier_defl128_32b", 2048, True),
        ("raw_gw_32b_k1024", "main_kv_sketch", "raw_gw_32b", 1024 - N_SINKS - N_LOCAL, False),
        ("composed_carrier_defl240_32b_k1024", "main_kv_sketch", "composed_fused", 1024 - N_SINKS - N_LOCAL, False),
    ]
    arm_names = [a[0] for a in arms]

    t0_all = time.perf_counter()
    with cu.gpu_lock("exp2_qwen4_indexer_and_k1024") as lk:
        swap_start = kvc.get_swap_used_mib()
        e2_lf.verify_4d_kernels()
        idx_parity = verify_indexer_bundle_parity()

        eng = FastQwen4Engine(
            model_dir=kvc.QWEN4_35B_DIR,
            local_files_only=True,
            profile="interactive",
            ple_mmap=True,
            load_mtp=False,
            gdn_state_mode="fp32",
            kv_mode="bf16",
        )
        try:
            full_layers = [i for i, ly in enumerate(eng.model.layers) if not ly.is_linear]
            attn_map = {id(eng.model.layers[i].self_attn): i for i in full_layers}
            indexer_map = {id(eng.model.layers[i].self_attn.indexer): i for i in full_layers}
            cases = e2_old.build_eval_cases(eng.tokenizer, lengths, n_nolima=n_nolima, n_mqar=n_mqar)
            print(f"[Qwen4-35B Indexer+k1024] Materialized {len(cases)} cases across {lengths}")

            sinks_arr = mx.arange(N_SINKS, dtype=mx.int32)
            mx.eval(sinks_arr)

            orig_attn_call = Qwen4SparseAttention.__call__
            orig_idx_select = Qwen4QSAIndexer.select

            ctrl: dict[str, Any] = {
                "mode": "native_qsa",
                "codec": "native_qsa",
                "k_mid": 880,
                "shared_kv": False,
                "k_pre_chunks": {},
                "main_sketches": {},
                "idx_sketches": {},
                "rope_cs_mx": None,
                "hay_mid_end": 0,
            }

            def hooked_idx_select(self_idx, queries, pooled, position_ids, ends, padding, key_len):
                lid = indexer_map.get(id(self_idx))
                if lid is None or ctrl["mode"] != "compressed_indexer":
                    return orig_idx_select(self_idx, queries, pooled, position_ids, ends, padding, key_len)

                object.__setattr__(self_idx, "sparse_select_calls", int(self_idx.sparse_select_calls) + 1)
                query = self_idx.rotary_emb(
                    self_idx.q_layernorm(queries).transpose(0, 2, 1, 3), position_ids
                )  # (1, 4, T, 128)
                bundle: IndexerSketchBundle = ctrl["idx_sketches"][lid]
                scores = bundle.score_query_chunk_gpu(ctrl["codec"], query, pooled)  # (1, T, N_comp)
                n_comp = int(pooled.shape[1])
                complete = mx.maximum(ends - padding[:, None], 0) // self_idx.compress_ratio
                scores = mx.where(mx.arange(n_comp, dtype=mx.int32) < complete[..., None], scores, -mx.inf)
                if n_comp < self_idx.block_topk:
                    scores = mx.pad(
                        scores,
                        [(0, 0), (0, 0), (0, self_idx.block_topk - n_comp)],
                        constant_values=-mx.inf,
                    )
                blocks = mx.argpartition(scores, kth=-self_idx.block_topk, axis=-1)[..., -self_idx.block_topk :]
                blocks = mx.where(blocks < complete[..., None], blocks.astype(mx.int32), -1)
                return QSASelection(blocks, complete, ends, padding, self_idx.compress_ratio, key_len)

            def _build_main_survivors(bundle: MainKVK1024Bundle, codec: str, q_2d: mx.array, rcs_mid, hay_mid_end: int, cur_end: int, k_mid: int, h_kv: int, shared_kv: bool) -> mx.array:
                h_q = int(q_2d.shape[0])
                local_1d = mx.arange(hay_mid_end, cur_end, dtype=mx.int32)
                n_rows = h_kv if shared_kv else h_q
                sinks_2d = mx.broadcast_to(sinks_arr[None, :], (n_rows, N_SINKS))
                local_2d = mx.broadcast_to(local_1d[None, :], (n_rows, int(local_1d.shape[0])))
                mid_sc = bundle.score_middle_gpu(codec, q_2d, N_SINKS, hay_mid_end, rcs_mid)
                if shared_kv:
                    gqa = h_q // h_kv
                    sc_g = mid_sc.reshape(h_kv, gqa, -1)
                    kv_sc = mx.max(sc_g - mx.max(sc_g, axis=-1, keepdims=True), axis=1)
                    top_m = mx.argpartition(-kv_sc, kth=k_mid - 1, axis=-1)[:, :k_mid].astype(mx.int32) + N_SINKS
                else:
                    top_m = mx.argpartition(-mid_sc, kth=k_mid - 1, axis=-1)[:, :k_mid].astype(mx.int32) + N_SINKS
                return mx.concatenate([sinks_2d, top_m, local_2d], axis=-1)

            def hooked_attn_call(self_attn, x, mask=None, cache=None, position_ids=None, **kwargs):
                lid = attn_map.get(id(self_attn))
                mode = ctrl["mode"]
                if lid is None or cache is None or mode in ("native_qsa", "compressed_indexer"):
                    return orig_attn_call(self_attn, x, mask=mask, cache=cache, position_ids=position_ids, **kwargs)

                b, t, _ = x.shape
                if mode == "capture_prefill":
                    projected = _project(x, self_attn._projections(), self_attn._packed)
                    k_pre = self_attn.k_norm(projected["k"].reshape(b, t, self_attn.n_kv_heads, self_attn.head_dim))
                    mx.eval(k_pre)
                    ctrl["k_pre_chunks"][lid].append(
                        np.array(k_pre[0].transpose(1, 0, 2).astype(mx.float16), copy=True)
                    )
                    return orig_attn_call(self_attn, x, mask=mask, cache=cache, position_ids=position_ids, **kwargs)

                if mode in ("oracle_bf16", "main_kv_sketch"):
                    start_pos = cache.offsets[0]
                    end_pos = start_pos + t
                    projected = _project(x, self_attn._projections(), self_attn._packed)
                    positions = mx.arange(start_pos, end_pos, dtype=mx.int32)[None, :]
                    if (
                        b == 1
                        and "q" in projected
                        and projected["q"].dtype == mx.bfloat16
                        and projected["k"].dtype == mx.bfloat16
                    ):
                        q, gate, k = b1.qsa_prep_b1(
                            projected["q"],
                            projected["k"],
                            self_attn.q_norm.scale,
                            self_attn.k_norm.scale,
                            self_attn.rotary_emb.inv_freq,
                            positions[0],
                            self_attn.q_norm.eps,
                        )
                    else:
                        if "query" in projected:
                            q_r = projected["query"].reshape(1, t, 16, 256)
                            gate = projected["gate"]
                        else:
                            q_r, gate = mx.split(projected["q"].reshape(1, t, 16, 512), 2, axis=-1)
                            gate = gate.reshape(1, t, 4096)
                        q = self_attn.rotary_emb(self_attn.q_norm(q_r).transpose(0, 2, 1, 3), positions)
                        k = self_attn.k_norm(projected["k"].reshape(1, t, 2, 256))
                        k = self_attn.rotary_emb(k.transpose(0, 2, 1, 3), positions).transpose(0, 2, 1, 3)
                    v = projected["v"].reshape(1, t, 2, 256)
                    cache.k_buf[0, start_pos:end_pos] = k[0]
                    cache.v_buf[0, start_pos:end_pos] = v[0]
                    cache.offsets[0] = end_pos

                    if mode == "oracle_bf16":
                        k_all = cache.k_buf[:, :end_pos].transpose(0, 2, 1, 3)
                        v_all = cache.v_buf[:, :end_pos].transpose(0, 2, 1, 3)
                        m_eff = "causal" if t > 1 else None
                        out_sdpa = self_attn._sdpa(q, k_all, v_all, m_eff, cache)
                        output = out_sdpa.transpose(0, 2, 1, 3).reshape(1, t, 4096)
                    else:
                        hay_mid_end = int(ctrl["hay_mid_end"])
                        k_mid = int(ctrl["k_mid"])
                        bundle: MainKVK1024Bundle = ctrl["main_sketches"][lid]
                        rcs_mid = ctrl["rope_cs_mx"][N_SINKS:hay_mid_end] if ctrl["rope_cs_mx"] is not None else None
                        if t == 1:
                            q_2d = q[0, :, 0, :].astype(mx.bfloat16)
                            surv = _build_main_survivors(
                                bundle, ctrl["codec"], q_2d, rcs_mid,
                                hay_mid_end, end_pos, k_mid, self_attn.n_kv_heads, bool(ctrl["shared_kv"]),
                            )
                            o_2d = e2_lf.sparse_gather_sdpa_4d_th_metal(q_2d, cache.k_buf, cache.v_buf, surv, num_splits=4)
                            output = o_2d.reshape(1, 1, 4096)
                        else:
                            step_outs = []
                            for j in range(t):
                                q_2d = q[0, :, j, :].astype(mx.bfloat16)
                                surv = _build_main_survivors(
                                    bundle, ctrl["codec"], q_2d, rcs_mid,
                                    hay_mid_end, start_pos + j + 1, k_mid, self_attn.n_kv_heads, bool(ctrl["shared_kv"]),
                                )
                                o_j = e2_lf.sparse_gather_sdpa_4d_th_metal(q_2d, cache.k_buf, cache.v_buf, surv, num_splits=4)
                                step_outs.append(o_j.reshape(1, 1, 4096))
                            output = mx.concatenate(step_outs, axis=1)

                    if output.dtype == mx.bfloat16 and gate.dtype == mx.bfloat16 and output.size % 4 == 0:
                        return self_attn.o_proj(b1.qsa_gate_b1(output, gate))
                    return self_attn.o_proj(output.astype(gate.dtype) * mx.sigmoid(gate))

                return orig_attn_call(self_attn, x, mask=mask, cache=cache, position_ids=position_ids, **kwargs)

            Qwen4SparseAttention.__call__ = hooked_attn_call
            Qwen4QSAIndexer.select = hooked_idx_select

            def _snap_q4(cache):
                gdn_s, ple_s, arrs = {}, {}, []
                for idx, e in enumerate(cache.layers):
                    if isinstance(e, DeltaSlotCache):
                        cs = mx.contiguous(e.conv_state) if e.conv_state is not None else None
                        rs = e.rec_state
                        rs_c = tuple(mx.contiguous(a) if a is not None else None for a in rs) if isinstance(rs, tuple) else (mx.contiguous(rs) if rs is not None else None)
                        if cs is not None: arrs.append(cs)
                        if isinstance(rs_c, tuple): arrs.extend(a for a in rs_c if a is not None)
                        elif rs_c is not None: arrs.append(rs_c)
                        gdn_s[idx] = (cs, rs_c)
                for pid, pst in cache.ple_states.items():
                    cv = mx.contiguous(pst.conv); arrs.append(cv)
                    ple_s[pid] = (cv, pst.prev_tokens.copy())
                if arrs: mx.eval(*arrs)
                return gdn_s, ple_s

            def _rest_q4(cache, gdn_s, ple_s, hay_len: int):
                for idx, e in enumerate(cache.layers):
                    if isinstance(e, DeltaSlotCache):
                        e.conv_state, e.rec_state = gdn_s[idx]
                    elif isinstance(e, BatchQSAKVCache):
                        e.offsets[0] = hay_len
                for pid, pst in cache.ple_states.items():
                    cv, pt = ple_s[pid]
                    pst.conv = mx.contiguous(cv)
                    pst.prev_tokens = pt.copy()
                for b_idx in ctrl["idx_sketches"].values():
                    b_idx.reset_dynamic()

            def _run_arm_q4(cache, q_suffix: list[int], max_tokens: int) -> tuple[str, list[int]]:
                hidden = eng._prefill(q_suffix, cache)
                mx.eval(hidden)
                _, tok0 = eng.model.lm_head_argmax(hidden)
                mx.eval(tok0)
                idx0 = int(tok0.item())
                cur = int(eng.new_to_old[idx0]) if idx0 >= 0 else -1
                out_ids = []
                for _ in range(max_tokens):
                    if cur < 0 or cur in eng.stop_ids:
                        break
                    out_ids.append(cur)
                    if len(out_ids) >= max_tokens:
                        break
                    h_s = eng._decode(cur, cache)
                    _, ts = eng.model.lm_head_argmax(h_s)
                    mx.eval(ts)
                    idxs = int(ts.item())
                    cur = int(eng.new_to_old[idxs]) if idxs >= 0 else -1
                return eng.tokenizer.decode(out_ids, skip_special_tokens=True), out_ids

            arm_outputs: dict[str, list[str]] = {a: [] for a in arm_names}
            try:
                # 1. Leak-Free 32-Case E2E Evaluation (Arm Group 1 + Arm Group 2)
                for ci, case in enumerate(cases):
                    hay_ids, q_suffix = e2_lf.make_split_token_ids(eng.tokenizer, case["prompt"], case["task"], is_qwen4=True)
                    hay_len = len(hay_ids)
                    max_toks = int(case.get("max_tokens", 32))

                    # Stage 1: Prefill HAYSTACK ONLY (100% blind to question!)
                    ctrl["k_pre_chunks"] = {i: [] for i in full_layers}
                    ctrl["mode"] = "capture_prefill"
                    cap = hay_len + len(q_suffix) + max_toks + 32
                    cache = eng.model.make_cache(cap, gdn_state_mode="fp32", kv_mode="bf16")
                    h_hay = eng._prefill(hay_ids, cache)
                    mx.eval(h_hay)
                    gdn_snap, ple_snap = _snap_q4(cache)

                    # Compress BOTH D=128 Lightning Indexer pooled blocks AND D=256 main KV BEFORE question arrives!
                    rope_cs_np = kvc.precompute_rope_cs_np(np.arange(hay_len, dtype=np.float32))
                    ctrl["hay_mid_end"] = max(N_SINKS + 1, hay_len - N_LOCAL)
                    main_sketches = {}
                    idx_sketches = {}
                    for lid in full_layers:
                        c_entry = cache.layers[lid]
                        ratio = c_entry.compress_ratio
                        n_hay_blk = hay_len // ratio
                        raw_ik_mx = c_entry.index_keys[0, : n_hay_blk * ratio]
                        pooled_post_mx = c_entry.pooled_keys[0, :n_hay_blk].astype(mx.float32)
                        indexer = eng.model.layers[lid].self_attn.indexer
                        mean4 = mx.mean(
                            raw_ik_mx.astype(mx.float32).reshape(n_hay_blk, ratio, -1), axis=1
                        ).astype(raw_ik_mx.dtype)
                        pooled_pre_mx = indexer.k_layernorm(mean4).astype(mx.float32)

                        ko_mx = c_entry.k_buf[0, :hay_len].transpose(1, 0, 2).astype(mx.float32)
                        mx.eval(pooled_pre_mx, pooled_post_mx, ko_mx)

                        idx_sketches[lid] = IndexerSketchBundle(
                            np.array(pooled_pre_mx, copy=True),
                            np.array(pooled_post_mx, copy=True),
                            prefill_blocks=prefill_len // ratio,
                            compress_ratio=ratio,
                            seed=7000 + 101 * lid + ci,
                        )
                        kp_np = np.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(np.float32)
                        main_sketches[lid] = MainKVK1024Bundle(
                            kp_np, np.array(ko_mx, copy=True), rope_cs_np, prefill_len=prefill_len, seed=2000 * lid + ci
                        )

                    ctrl["idx_sketches"] = idx_sketches
                    ctrl["main_sketches"] = main_sketches
                    ctrl["k_pre_chunks"] = {}
                    ctrl["rope_cs_mx"] = None

                    for arm_name, mode_a, codec_a, k_mid_a, sh_kv_a in arms:
                        _rest_q4(cache, gdn_snap, ple_snap, hay_len)
                        ctrl["mode"] = mode_a
                        ctrl["codec"] = codec_a
                        ctrl["k_mid"] = k_mid_a
                        ctrl["shared_kv"] = sh_kv_a
                        txt, _ = _run_arm_q4(cache, q_suffix, max_toks)
                        arm_outputs[arm_name].append(txt)

                    if (ci + 1) % 4 == 0 or (ci + 1) == len(cases):
                        print(
                            f"[Qwen4-35B] {ci+1:2d}/{len(cases)} ({case['id']}, hay={hay_len}) | "
                            f"ora={arm_outputs['oracle_bf16'][-1][:18]!r} | "
                            f"idx_gw={arm_outputs['indexer_raw_gw_32b'][-1][:18]!r} | "
                            f"idx_comp={arm_outputs['indexer_composed_carrier_defl128_32b'][-1][:18]!r} | "
                            f"k1024_comp={arm_outputs['composed_carrier_defl240_32b_k1024'][-1][:18]!r}",
                            flush=True,
                        )

                    del cache, gdn_snap, ple_snap, main_sketches, idx_sketches, h_hay
                    ctrl["main_sketches"] = {}
                    ctrl["idx_sketches"] = {}
                    mx.clear_cache()

                # 2. Paired ABBA Qwen4-35B 16K Decode tok/s Check (Composed Inline-Fused k=512 & k=1024 + Indexer!)
                c16 = next(c for c in cases if c["target_context_tokens"] == 16384)
                hay_ids, q_suffix = e2_lf.make_split_token_ids(eng.tokenizer, c16["prompt"], c16["task"], is_qwen4=True)
                full_ids = hay_ids + q_suffix
                n_prompt = len(full_ids)
                n_steps = 48

                ctrl["k_pre_chunks"] = {i: [] for i in full_layers}
                ctrl["mode"] = "capture_prefill"
                cache = eng.model.make_cache(n_prompt + n_steps + 32, gdn_state_mode="fp32", kv_mode="bf16")
                h16 = eng._prefill(full_ids, cache)
                mx.eval(h16)
                gdn_snap, ple_snap = _snap_q4(cache)

                rope_cs_np = kvc.precompute_rope_cs_np(np.arange(n_prompt, dtype=np.float32))
                ctrl["rope_cs_mx"] = mx.array(rope_cs_np, dtype=mx.float32)
                ctrl["hay_mid_end"] = n_prompt - N_LOCAL
                main_sketches, idx_sketches = {}, {}
                for lid in full_layers:
                    c_entry = cache.layers[lid]
                    ratio = c_entry.compress_ratio
                    n_blk = n_prompt // ratio
                    raw_ik_mx = c_entry.index_keys[0, : n_blk * ratio]
                    pooled_post_mx = c_entry.pooled_keys[0, :n_blk].astype(mx.float32)
                    indexer = eng.model.layers[lid].self_attn.indexer
                    mean4 = mx.mean(raw_ik_mx.astype(mx.float32).reshape(n_blk, ratio, -1), axis=1).astype(raw_ik_mx.dtype)
                    pooled_pre_mx = indexer.k_layernorm(mean4).astype(mx.float32)
                    ko_mx = c_entry.k_buf[0, :n_prompt].transpose(1, 0, 2).astype(mx.float32)
                    mx.eval(pooled_pre_mx, pooled_post_mx, ko_mx)
                    idx_sketches[lid] = IndexerSketchBundle(
                        np.array(pooled_pre_mx, copy=True), np.array(pooled_post_mx, copy=True),
                        prefill_blocks=prefill_len // ratio, compress_ratio=ratio, seed=8888 + lid,
                    )
                    kp_np = np.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(np.float32)
                    main_sketches[lid] = MainKVK1024Bundle(
                        kp_np, np.array(ko_mx, copy=True), rope_cs_np, prefill_len=prefill_len, seed=99 + lid,
                    )
                ctrl["main_sketches"] = main_sketches
                ctrl["idx_sketches"] = idx_sketches
                ctrl["k_pre_chunks"] = {}

                def _fixed_q4(mode_s: str, codec_s: str, k_mid_s: int, sh_kv: bool) -> float:
                    _rest_q4(cache, gdn_snap, ple_snap, n_prompt)
                    ctrl["mode"] = mode_s; ctrl["codec"] = codec_s; ctrl["k_mid"] = k_mid_s; ctrl["shared_kv"] = sh_kv
                    tok = 100
                    for _ in range(4):
                        hw = eng._decode(tok, cache); _, tw = eng.model.lm_head_argmax(hw); mx.eval(tw)
                        tok = int(eng.new_to_old[max(0, int(tw.item()))])
                    cu.mx_sync()
                    t0 = time.perf_counter()
                    for _ in range(n_steps):
                        hs = eng._decode(tok, cache); _, ts = eng.model.lm_head_argmax(hs); mx.eval(ts)
                        tok = int(eng.new_to_old[max(0, int(ts.item()))])
                    cu.mx_sync()
                    return n_steps / (time.perf_counter() - t0)

                def _abba_q4(cfg_a, cfg_b):
                    ta, tb = [], []
                    for _ in range(2):
                        for arm in ("A", "B", "B", "A"):
                            if arm == "A": ta.append(_fixed_q4(*cfg_a))
                            else: tb.append(_fixed_q4(*cfg_b))
                    ma, mb = float(np.median(ta)), float(np.median(tb))
                    return round(ma, 2), round(mb, 2), round(mb / max(ma, 1e-6), 4)

                cfg_ora = ("oracle_bf16", "oracle_bf16", 0, False)
                cfg_qsa = ("native_qsa", "native_qsa", 0, True)
                cfg_unf512_kv = ("main_kv_sketch", "composed_unfused", 368, True)
                cfg_fus512_kv = ("main_kv_sketch", "composed_fused", 368, True)
                cfg_fus512_q = ("main_kv_sketch", "composed_fused", 368, False)
                cfg_fus1024_kv = ("main_kv_sketch", "composed_fused", 880, True)
                cfg_fus1024_q = ("main_kv_sketch", "composed_fused", 880, False)
                cfg_idx_comp = ("compressed_indexer", "indexer_composed_carrier_defl128_32b", 2048, True)

                o1, qsa_tps, r_qsa = _abba_q4(cfg_ora, cfg_qsa)
                o2, unf512_kv, r_unf512_kv = _abba_q4(cfg_ora, cfg_unf512_kv)
                o3, fus512_kv, r_fus512_kv = _abba_q4(cfg_ora, cfg_fus512_kv)
                o4, fus512_q, r_fus512_q = _abba_q4(cfg_ora, cfg_fus512_q)
                o5, fus1024_kv, r_fus1024_kv = _abba_q4(cfg_ora, cfg_fus1024_kv)
                o6, fus1024_q, r_fus1024_q = _abba_q4(cfg_ora, cfg_fus1024_q)
                o7, idx_comp_tps, r_idx_comp = _abba_q4(cfg_qsa, cfg_idx_comp)

                abba_16k = {
                    "seq_len": 16384,
                    "actual_prompt_tokens": n_prompt,
                    "n_steps": n_steps,
                    "oracle_bf16_tps": round(float(np.median([o1, o2, o3, o4, o5, o6])), 2),
                    "native_qsa_2048_tps": qsa_tps,
                    "native_qsa_vs_bf16": r_qsa,
                    "composed_unfused_k512_perKV_tps": unf512_kv,
                    "composed_unfused_k512_perKV_vs_bf16": r_unf512_kv,
                    "composed_fused_k512_perKV_tps": fus512_kv,
                    "composed_fused_k512_perKV_vs_bf16": r_fus512_kv,
                    "composed_fused_k512_perQ_tps": fus512_q,
                    "composed_fused_k512_perQ_vs_bf16": r_fus512_q,
                    "composed_fused_k1024_perKV_tps": fus1024_kv,
                    "composed_fused_k1024_perKV_vs_bf16": r_fus1024_kv,
                    "composed_fused_k1024_perQ_tps": fus1024_q,
                    "composed_fused_k1024_perQ_vs_bf16": r_fus1024_q,
                    "qsa_bf16_indexer_h2h_tps": o7,
                    "qsa_composed_fused_32b_indexer_tps": idx_comp_tps,
                    "qsa_composed_fused_32b_indexer_vs_native_qsa": r_idx_comp,
                }
                print(f"[Qwen4-35B 16K ABBA Decode] {abba_16k}")

                del cache, gdn_snap, ple_snap, main_sketches, idx_sketches, h16
                ctrl["main_sketches"] = {}
                ctrl["idx_sketches"] = {}
                ctrl["rope_cs_mx"] = None
                mx.clear_cache()

            finally:
                Qwen4SparseAttention.__call__ = orig_attn_call
                Qwen4QSAIndexer.select = orig_idx_select
        finally:
            eng.close()
            del eng
            gc.collect()
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    # Finalize metrics against BOTH oracle_bf16 AND native_qsa_bf16_indexer!
    oracle_scored = score_qwen4_gdn_suite(cases, arm_outputs["oracle_bf16"])
    qsa_scored = score_qwen4_gdn_suite(cases, arm_outputs["native_qsa_bf16_indexer"])
    arms_summary: dict[str, Any] = {}
    for arm_name, mode_a, codec_a, k_mid_a, sh_kv_a in arms:
        sc = score_qwen4_gdn_suite(cases, arm_outputs[arm_name])
        ret_vs_bf16 = evaluate_gdn_retention(
            oracle_scored["breakdown_by_suite_length"],
            sc["breakdown_by_suite_length"],
            min_retention=0.98,
        )
        ret_vs_qsa = evaluate_gdn_retention(
            qsa_scored["breakdown_by_suite_length"],
            sc["breakdown_by_suite_length"],
            min_retention=0.98,
        )
        nl_s = [s for c, s in zip(cases, sc["per_item_scores"]) if c["task"] == "nolima"]
        mq_s = [s for c, s in zip(cases, sc["per_item_scores"]) if c["task"] == "mqar"]
        o_nl = [s for c, s in zip(cases, oracle_scored["per_item_scores"]) if c["task"] == "nolima"]
        o_mq = [s for c, s in zip(cases, oracle_scored["per_item_scores"]) if c["task"] == "mqar"]
        q_nl = [s for c, s in zip(cases, qsa_scored["per_item_scores"]) if c["task"] == "nolima"]
        q_mq = [s for c, s in zip(cases, qsa_scored["per_item_scores"]) if c["task"] == "mqar"]

        arms_summary[arm_name] = {
            "mode": mode_a,
            "codec": codec_a,
            "k_mid": k_mid_a,
            "shared_kv": sh_kv_a,
            "nolima_mean": round(float(np.mean(nl_s)) * 100.0, 2),
            "nolima_retention_vs_bf16_pct": round((float(np.mean(nl_s)) / max(float(np.mean(o_nl)), 1e-9)) * 100.0, 2),
            "nolima_retention_vs_qsa_pct": round((float(np.mean(nl_s)) / max(float(np.mean(q_nl)), 1e-9)) * 100.0, 2),
            "mqar_mean": round(float(np.mean(mq_s)) * 100.0, 2),
            "mqar_retention_vs_bf16_pct": round((float(np.mean(mq_s)) / max(float(np.mean(o_mq)), 1e-9)) * 100.0, 2),
            "mqar_retention_vs_qsa_pct": round((float(np.mean(mq_s)) / max(float(np.mean(q_mq)), 1e-9)) * 100.0, 2),
            "overall_mean": round(float(np.mean(sc["per_item_scores"])) * 100.0, 2),
            "overall_retention_vs_bf16_pct": round((float(np.mean(sc["per_item_scores"])) / max(float(np.mean(oracle_scored["per_item_scores"])), 1e-9)) * 100.0, 2),
            "overall_retention_vs_qsa_pct": round((float(np.mean(sc["per_item_scores"])) / max(float(np.mean(qsa_scored["per_item_scores"])), 1e-9)) * 100.0, 2),
            "breakdown_by_suite_length": sc["breakdown_by_suite_length"],
            "retention_gate_98pct_vs_bf16": ret_vs_bf16,
            "retention_gate_98pct_vs_qsa": ret_vs_qsa,
            "per_item_scores": [round(float(x), 4) for x in sc["per_item_scores"]],
        }

    return {
        "model_id": "Qwen4-35B-A3B-oQ4e-mtp",
        "protocol": "leak_free_split_prefill_rag",
        "lengths": lengths,
        "n_cases": len(cases),
        "case_ids": [c["id"] for c in cases],
        "indexer_bundle_parity": idx_parity,
        "arms": arms_summary,
        "abba_decode_16k_tps": abba_16k,
        "wall_s": round(time.perf_counter() - t0_all, 2),
        "lock": lk,
        "memory": mem,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", default="8192,16384")
    p.add_argument("--n-nolima", type=int, default=10)
    p.add_argument("--n-mqar", type=int, default=6)
    p.add_argument("--prefill-len", type=int, default=2048)
    p.add_argument(
        "--out",
        default=str(kvc.OUT_ROOT / "exp2_qwen4_indexer_and_k1024.json"),
    )
    args = p.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    res = run_qwen4_indexer_and_k1024(
        lengths, n_nolima=args.n_nolima, n_mqar=args.n_mqar, prefill_len=args.prefill_len
    )
    cu.save_json(Path(args.out), res)

    print(f"\n=== EXP 2 QWEN4 D=128 INDEXER + K=1024 SUMMARY ({res['n_cases']} cases, wall={res['wall_s']}s) ===")
    print(f"Memory: peak_phys={res['memory']['peak_phys_footprint_gib']} GiB, swap_delta={res['memory'].get('swap_delta_mib')} MiB")
    for name, st in res["arms"].items():
        bd = st["breakdown_by_suite_length"]
        nl8 = round(bd["nolima_8192"]["mean_score"] * 100.0, 1)
        nl16 = round(bd["nolima_16384"]["mean_score"] * 100.0, 1)
        mq8 = round(bd["mqar_8192"]["mean_score"] * 100.0, 1)
        mq16 = round(bd["mqar_16384"]["mean_score"] * 100.0, 1)
        print(
            f"  {name:38s} | NL8={nl8:5.1f}% NL16={nl16:5.1f}% (NL={st['nolima_mean']:5.1f}%) "
            f"| MQ8={mq8:5.1f}% MQ16={mq16:5.1f}% (MQ={st['mqar_mean']:5.1f}%) "
            f"| All={st['overall_mean']:5.1f}% (vsBF16={st['overall_retention_vs_bf16_pct']}%, vsQSA={st['overall_retention_vs_qsa_pct']}%)"
        )
    print("\n16K Paired ABBA Decode tok/s:")
    print(" ", res["abba_decode_16k_tps"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
