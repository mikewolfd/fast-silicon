#!/usr/bin/env python3
"""Experiment 3: Dynamic-State Invariance Parity, 16K-128K Metal ABBA Scaling & ZenMargin Wild-Card.

Parts:
  --part invariance : Exact dynamic-state parity (max_abs_diff == 0.0) under:
                      (a) rolling ring eviction / non-contiguous slots,
                      (b) prefix-cache snapshot & divergent branch reuse,
                      (c) speculative multi-token K=5 append + a=2 rollback.
                      Tested for Defl240-Q4-32B (D=256), Composed Carrier+Defl240-32B,
                      and KeySketchDeflated32B (D=128) on Metal GPU!
  --part scaling    : 16K / 32K / 64K / 128K paired ABBA Metal scaling table for:
                      - D=256 GQA 8:1 (H_q=16, H_kv=2, Qwen4 QSA)
                      - D=128 GQA 4:1 (H_q=32, H_kv=8, standard LLM & H_q=4, H_kv=1, Qwen4 Indexer)
                      with OS peak_phys_footprint + swap delta (+0.0 MiB) + zero OOM at 128K.
  --part zen_margin : Bounded Wild-Card (<= 20%): ZenMargin adaptive top-k shortlist
                      on real extracted 16K NoLiMa decode queries from Qwen3.5-4B & Qwen4-35B.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
from typing import Any

import mlx.core as mx
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import kv_codecs as kvc  # noqa: E402
import common_utils as cu  # noqa: E402
import gw_1bit_kv_attn as gw  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402
import phase2_baselines as p2  # noqa: E402


# ---------------------------------------------------------------------------
# Part 3A: Dynamic-State Invariance Parity (Ring Eviction, Prefix Cache, Rollback)
# ---------------------------------------------------------------------------

def _encode_defl256_with_frozen_params(
    k_3d: np.ndarray,
    mus: np.ndarray,
    e0s: np.ndarray,
    s_heads: np.ndarray,
    r_effs: np.ndarray,
    n_sign_bits: int = 240,
) -> np.ndarray:
    """Stateless per-key encoding given frozen causal prefill params -> keys_u64 [H_kv, L, 4]."""
    h_kv, seq_len, d = k_3d.shape
    assert d == 256 and n_sign_bits == 240
    proj_unbias = 255.0 / 240.0
    out = np.zeros((h_kv, seq_len, 4), dtype=np.uint64)
    for h in range(h_kv):
        kc = k_3d[h].astype(np.float32) - mus[h][None, :]
        a_u8 = cu.encode_fp8_e4m3_u8((kc @ e0s[h]) / float(s_heads[h]))
        y = kc @ r_effs[h].T
        y_norm = np.linalg.norm(y, axis=1).astype(np.float32)
        s0_b = y >= 0.0
        denom = np.sum(np.abs(y), axis=1) / math.sqrt(240.0)
        w_ex = np.where((y_norm > 1e-6) & (denom > 1e-6), proj_unbias * (y_norm ** 2) / np.maximum(denom, 1e-8), 0.0)
        w_u8 = cu.encode_ufp8_e4m4_u8(w_ex / float(s_heads[h]))
        valid = y_norm > 1e-6
        s0_b = np.where(valid[:, None], s0_b, False)
        out[h, :, 0] = h1.pack_bits_u64_lsb(s0_b[:, 0:64])
        out[h, :, 1] = h1.pack_bits_u64_lsb(s0_b[:, 64:128])
        out[h, :, 2] = h1.pack_bits_u64_lsb(s0_b[:, 128:192])
        out[h, :, 3] = (
            h1.pack_bits_u64_lsb(s0_b[:, 192:240])
            | (a_u8.astype(np.uint64) << np.uint64(48))
            | (w_u8.astype(np.uint64) << np.uint64(56))
        )
    return out


def _encode_defl128_with_frozen_params(
    k_3d: np.ndarray,
    mus: np.ndarray,
    e0s: np.ndarray,
    s_heads: np.ndarray,
    r_effs: np.ndarray,
) -> np.ndarray:
    """Stateless per-key encoding given frozen causal prefill params -> keys_u64 [H_kv, L, 4]."""
    h_kv, seq_len, d = k_3d.shape
    assert d == 128
    out = np.zeros((h_kv, seq_len, 4), dtype=np.uint64)
    for h in range(h_kv):
        kc = k_3d[h].astype(np.float32) - mus[h][None, :]
        a_u8 = cu.encode_fp8_e4m3_u8((kc @ e0s[h]) / float(s_heads[h])).astype(np.uint64)
        y = kc @ r_effs[h].T
        y_norm = np.linalg.norm(y, axis=1).astype(np.float32)
        y_u = y / np.maximum(y_norm, 1e-8)[:, None]
        s0_b = y >= 0.0
        s0 = np.where(s0_b, 1.0, -1.0).astype(np.float32)
        mag_b = (np.abs(y_u) * math.sqrt(127.0)) >= cu.T_LM
        s1_b = s0_b ^ (~mag_b)
        s1 = np.where(s1_b, 1.0, -1.0).astype(np.float32)
        cm = np.empty_like(y_u)
        cm[:, :112] = (cu.LAM0 * s0[:, :112] + cu.LAM1 * s1[:, :112]) / math.sqrt(127.0)
        cm[:, 112:] = (cu.MU1 * s0[:, 112:]) / math.sqrt(127.0)
        denom = np.sum(cm * y, axis=1)
        w_ex = np.where((y_norm > 1e-6) & (denom > 1e-6), (y_norm ** 2) / np.maximum(denom, 1e-8), 0.0)
        w_u8 = cu.encode_ufp8_e4m4_u8(w_ex / float(s_heads[h])).astype(np.uint64)
        valid = y_norm > 1e-6
        s0_b = np.where(valid[:, None], s0_b, False)
        s1_b = np.where(valid[:, None], s1_b, False)
        s0_hi = np.zeros((seq_len, 64), dtype=bool)
        s0_hi[:, :63] = s0_b[:, 64:127]
        out[h, :, 0] = h1.pack_bits_u64_lsb(s0_b[:, :64])
        out[h, :, 1] = h1.pack_bits_u64_lsb(s0_hi)
        out[h, :, 2] = h1.pack_bits_u64_lsb(s1_b[:, :64])
        out[h, :, 3] = (
            h1.pack_bits_u64_lsb(s1_b[:, 64:112])
            | (a_u8 << np.uint64(48))
            | (w_u8 << np.uint64(56))
        )
    return out


def run_invariance_tests() -> dict[str, Any]:
    swap_start = kvc.get_swap_used_mib()
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    # Build deterministic pre-RoPE & post-RoPE synthetic cone streams (CPU)
    rng = np.random.default_rng(202612)
    h_kv_256, h_q_256 = 2, 16
    l_pre = 2048
    l_tot = 4096
    pos_all = np.arange(l_tot, dtype=np.float32)
    k_pre_256 = np.stack([
        cu.make_kv_regime_iib_cone(l_tot, 256, 4, seed=900 + h)[0] for h in range(h_kv_256)
    ], axis=0)
    k_post_256 = kvc.apply_partial_rope_np(k_pre_256, pos_all)
    q_256 = rng.standard_normal((h_q_256, 256)).astype(np.float32)

    # Freeze causal prefill params on [0..l_pre-1]
    pk_pre_256 = h1.encode_defl256_keys_np(k_post_256[:, :l_pre, :], np.random.default_rng(55), n_sign_bits=240, prefill_len=l_pre)
    # Also test composed causal pre-RoPE carrier + Defl240
    c_pre_256 = np.stack([k_pre_256[h, :l_pre].mean(axis=0).astype(np.float16).astype(np.float32) for h in range(h_kv_256)], axis=0)
    k_car_all = kvc.apply_partial_rope_np(k_pre_256 - c_pre_256[:, None, :], pos_all)
    pk_car_pre = h1.encode_defl256_keys_np(k_car_all[:, :l_pre, :], np.random.default_rng(56), n_sign_bits=240, prefill_len=l_pre)

    # D=128 stream
    h_kv_128, h_q_128 = 4, 16
    k_post_128 = np.stack([
        cu.make_kv_regime_iib_cone(l_tot, 128, 4, seed=950 + h)[0] for h in range(h_kv_128)
    ], axis=0)
    q_128 = rng.standard_normal((h_q_128, 128)).astype(np.float32)
    pk_pre_128 = h1.encode_defl128_keys_np(k_post_128[:, :l_pre, :], np.random.default_rng(57), prefill_len=l_pre)

    results: dict[str, Any] = {}

    with cu.gpu_lock("exp3_invariance") as lk:
        # Helper to score on Metal GPU
        def _gpu_score_256(q_arr: np.ndarray, keys_u64: np.ndarray, pk: dict[str, np.ndarray]) -> np.ndarray:
            qp, qm = h1.q_defl256_prep_metal(
                mx.array(q_arr, dtype=mx.bfloat16),
                mx.array(pk["mus"], dtype=mx.float32),
                mx.array(pk["e0s"], dtype=mx.float32),
                mx.array(pk["s_heads"], dtype=mx.float32),
                mx.array(pk["r_effs"], dtype=mx.float16),
                240,
            )
            sc = h1.score_defl256_metal(qp, qm, mx.array(keys_u64, dtype=mx.uint64), None, 240)
            mx.eval(sc)
            return np.array(sc)

        def _gpu_score_128(q_arr: np.ndarray, keys_u64: np.ndarray, pk: dict[str, np.ndarray]) -> np.ndarray:
            qp, qm = h1.q_defl128_prep_metal(
                mx.array(q_arr, dtype=mx.bfloat16),
                mx.array(pk["mus"], dtype=mx.float32),
                mx.array(pk["e0s"], dtype=mx.float32),
                mx.array(pk["s_heads"], dtype=mx.float32),
                mx.array(pk["r_effs"], dtype=mx.float16),
            )
            sc = h1.score_defl128_metal(qp, qm, mx.array(keys_u64, dtype=mx.uint64))
            mx.eval(sc)
            return np.array(sc)

        # (a) Rolling Eviction / Non-Contiguous Ring Buffer (capacity 2048, 16 pinned sinks, wrap to 3500 tokens!)
        cap = 2048
        n_sinks = 16
        ring_len = cap - n_sinks  # 2032 rolling slots
        ring_256 = pk_pre_256["keys_u64"].copy()
        ring_car = pk_car_pre["keys_u64"].copy()
        ring_128 = pk_pre_128["keys_u64"].copy()
        ring_pos = np.arange(cap, dtype=np.int32)

        n_stream = 3500
        # Stream tokens 2048..3499 into circular ring slots [16..2047]
        write_ptr = 0
        for t in range(l_pre, n_stream):
            slot = n_sinks + (write_ptr % ring_len)
            ring_256[:, slot : slot + 1, :] = _encode_defl256_with_frozen_params(
                k_post_256[:, t : t + 1, :], pk_pre_256["mus"], pk_pre_256["e0s"], pk_pre_256["s_heads"], pk_pre_256["r_effs"]
            )
            ring_car[:, slot : slot + 1, :] = _encode_defl256_with_frozen_params(
                k_car_all[:, t : t + 1, :], pk_car_pre["mus"], pk_car_pre["e0s"], pk_car_pre["s_heads"], pk_car_pre["r_effs"]
            )
            ring_128[:, slot : slot + 1, :] = _encode_defl128_with_frozen_params(
                k_post_128[:, t : t + 1, :], pk_pre_128["mus"], pk_pre_128["e0s"], pk_pre_128["s_heads"], pk_pre_128["r_effs"]
            )
            ring_pos[slot] = t
            write_ptr += 1

        # Clean dense recompute of the exact surviving logical positions in ring_pos order AND sorted order!
        order = np.argsort(ring_pos)
        active_pos = ring_pos[order]
        clean_256 = _encode_defl256_with_frozen_params(
            k_post_256[:, active_pos, :], pk_pre_256["mus"], pk_pre_256["e0s"], pk_pre_256["s_heads"], pk_pre_256["r_effs"]
        )
        clean_car = _encode_defl256_with_frozen_params(
            k_car_all[:, active_pos, :], pk_car_pre["mus"], pk_car_pre["e0s"], pk_car_pre["s_heads"], pk_car_pre["r_effs"]
        )
        clean_128 = _encode_defl128_with_frozen_params(
            k_post_128[:, active_pos, :], pk_pre_128["mus"], pk_pre_128["e0s"], pk_pre_128["s_heads"], pk_pre_128["r_effs"]
        )

        # Score ring buffer DIRECTLY in non-contiguous ring order on GPU, then reorder scores by `order`
        sc_ring_256 = _gpu_score_256(q_256, ring_256, pk_pre_256)[:, order]
        sc_clean_256 = _gpu_score_256(q_256, clean_256, pk_pre_256)

        # Composed carrier + Defl240 in ring order (using ring_pos for exact RoPE carrier correction!)
        rcs_ring = mx.array(kvc.precompute_rope_cs_np(ring_pos.astype(np.float32)))
        rcs_clean = mx.array(kvc.precompute_rope_cs_np(active_pos.astype(np.float32)))
        c_ring_mx = kvc.carrier_rope_scores_mlx(mx.array(q_256, dtype=mx.bfloat16), mx.array(c_pre_256), rcs_ring, gqa_ratio=8)
        c_clean_mx = kvc.carrier_rope_scores_mlx(mx.array(q_256, dtype=mx.bfloat16), mx.array(c_pre_256), rcs_clean, gqa_ratio=8)
        mx.eval(c_ring_mx, c_clean_mx)
        sc_ring_car = (_gpu_score_256(q_256, ring_car, pk_car_pre) + np.array(c_ring_mx))[:, order]
        sc_clean_car = _gpu_score_256(q_256, clean_car, pk_car_pre) + np.array(c_clean_mx)

        sc_ring_128 = _gpu_score_128(q_128, ring_128, pk_pre_128)[:, order]
        sc_clean_128 = _gpu_score_128(q_128, clean_128, pk_pre_128)

        results["rolling_eviction_ring_slots"] = {
            "defl240_d256_bit_mismatches": int(np.sum(ring_256[:, order, :] != clean_256)),
            "defl240_d256_gpu_max_abs_diff": float(np.max(np.abs(sc_ring_256 - sc_clean_256))),
            "composed_carrier_defl240_bit_mismatches": int(np.sum(ring_car[:, order, :] != clean_car)),
            "composed_carrier_defl240_gpu_max_abs_diff": float(np.max(np.abs(sc_ring_car - sc_clean_car))),
            "keysketch_defl128_bit_mismatches": int(np.sum(ring_128[:, order, :] != clean_128)),
            "keysketch_defl128_gpu_max_abs_diff": float(np.max(np.abs(sc_ring_128 - sc_clean_128))),
            "passed": bool(
                np.sum(ring_256[:, order, :] != clean_256) == 0
                and np.max(np.abs(sc_ring_256 - sc_clean_256)) == 0.0
                and np.max(np.abs(sc_ring_car - sc_clean_car)) == 0.0
                and np.max(np.abs(sc_ring_128 - sc_clean_128)) == 0.0
            ),
        }

        # (b) Prefix-Cache Reuse: snapshot prefix [0..2047], branch into two divergent suffixes A and B (+1024 each)
        k_suf_a_256 = k_post_256[:, l_pre : l_pre + 1024, :]
        k_suf_b_256 = kvc.apply_partial_rope_np(
            np.stack([cu.make_kv_regime_iib_cone(1024, 256, 4, seed=1200 + h)[0] for h in range(h_kv_256)], axis=0),
            np.arange(l_pre, l_pre + 1024, dtype=np.float32),
        )
        snap_256 = pk_pre_256["keys_u64"].copy()
        branch_a_256 = np.concatenate([
            snap_256,
            _encode_defl256_with_frozen_params(k_suf_a_256, pk_pre_256["mus"], pk_pre_256["e0s"], pk_pre_256["s_heads"], pk_pre_256["r_effs"]),
        ], axis=1)
        branch_b_256 = np.concatenate([
            snap_256,
            _encode_defl256_with_frozen_params(k_suf_b_256, pk_pre_256["mus"], pk_pre_256["e0s"], pk_pre_256["s_heads"], pk_pre_256["r_effs"]),
        ], axis=1)
        # Clean full encode from scratch (using causal prefill_len=l_pre and same rng seed 55!)
        full_a_pk = h1.encode_defl256_keys_np(
            np.concatenate([k_post_256[:, :l_pre, :], k_suf_a_256], axis=1), np.random.default_rng(55), n_sign_bits=240, prefill_len=l_pre
        )
        full_b_pk = h1.encode_defl256_keys_np(
            np.concatenate([k_post_256[:, :l_pre, :], k_suf_b_256], axis=1), np.random.default_rng(55), n_sign_bits=240, prefill_len=l_pre
        )
        diff_pa = float(np.max(np.abs(_gpu_score_256(q_256, branch_a_256, pk_pre_256) - _gpu_score_256(q_256, full_a_pk["keys_u64"], full_a_pk))))
        diff_pb = float(np.max(np.abs(_gpu_score_256(q_256, branch_b_256, pk_pre_256) - _gpu_score_256(q_256, full_b_pk["keys_u64"], full_b_pk))))

        # Same for D=128
        k_suf_a_128 = k_post_128[:, l_pre : l_pre + 1024, :]
        branch_a_128 = np.concatenate([
            pk_pre_128["keys_u64"].copy(),
            _encode_defl128_with_frozen_params(k_suf_a_128, pk_pre_128["mus"], pk_pre_128["e0s"], pk_pre_128["s_heads"], pk_pre_128["r_effs"]),
        ], axis=1)
        full_a_128 = h1.encode_defl128_keys_np(
            np.concatenate([k_post_128[:, :l_pre, :], k_suf_a_128], axis=1), np.random.default_rng(57), prefill_len=l_pre
        )
        diff_pa_128 = float(np.max(np.abs(_gpu_score_128(q_128, branch_a_128, pk_pre_128) - _gpu_score_128(q_128, full_a_128["keys_u64"], full_a_128))))

        results["prefix_cache_reuse"] = {
            "defl240_branch_a_bit_mismatches": int(np.sum(branch_a_256 != full_a_pk["keys_u64"])),
            "defl240_branch_b_bit_mismatches": int(np.sum(branch_b_256 != full_b_pk["keys_u64"])),
            "defl240_branch_a_gpu_max_abs_diff": diff_pa,
            "defl240_branch_b_gpu_max_abs_diff": diff_pb,
            "keysketch_defl128_branch_a_bit_mismatches": int(np.sum(branch_a_128 != full_a_128["keys_u64"])),
            "keysketch_defl128_branch_a_gpu_max_abs_diff": diff_pa_128,
            "passed": bool(diff_pa == 0.0 and diff_pb == 0.0 and diff_pa_128 == 0.0),
        }

        # (c) Speculative Multi-Token Rollback (append K=5 draft tokens, accept a=2, rewind & overwrite 5 real tokens)
        buf_256 = np.zeros((h_kv_256, l_pre + 16, 4), dtype=np.uint64)
        buf_256[:, :l_pre, :] = pk_pre_256["keys_u64"]
        # Append K=5 draft tokens (2048..2052): first 2 match real, last 3 are rejected garbage!
        k_draft = k_post_256[:, l_pre : l_pre + 5, :].copy()
        k_draft[:, 2:, :] = rng.standard_normal((h_kv_256, 3, 256)).astype(np.float32) * 5.0
        buf_256[:, l_pre : l_pre + 5, :] = _encode_defl256_with_frozen_params(
            k_draft, pk_pre_256["mus"], pk_pre_256["e0s"], pk_pre_256["s_heads"], pk_pre_256["r_effs"]
        )
        # Rewind to l_pre + 2, then append 5 real tokens (l_pre+2 .. l_pre+6)
        buf_256[:, l_pre + 2 : l_pre + 7, :] = _encode_defl256_with_frozen_params(
            k_post_256[:, l_pre + 2 : l_pre + 7, :], pk_pre_256["mus"], pk_pre_256["e0s"], pk_pre_256["s_heads"], pk_pre_256["r_effs"]
        )
        spec_view = buf_256[:, : l_pre + 7, :]
        clean_seq = h1.encode_defl256_keys_np(
            k_post_256[:, : l_pre + 7, :], np.random.default_rng(55), n_sign_bits=240, prefill_len=l_pre
        )["keys_u64"]
        diff_rb_256 = float(np.max(np.abs(_gpu_score_256(q_256, spec_view, pk_pre_256) - _gpu_score_256(q_256, clean_seq, pk_pre_256))))

        # Same for D=128
        buf_128 = np.zeros((h_kv_128, l_pre + 16, 4), dtype=np.uint64)
        buf_128[:, :l_pre, :] = pk_pre_128["keys_u64"]
        k_draft_128 = k_post_128[:, l_pre : l_pre + 5, :].copy()
        k_draft_128[:, 2:, :] = rng.standard_normal((h_kv_128, 3, 128)).astype(np.float32) * 5.0
        buf_128[:, l_pre : l_pre + 5, :] = _encode_defl128_with_frozen_params(
            k_draft_128, pk_pre_128["mus"], pk_pre_128["e0s"], pk_pre_128["s_heads"], pk_pre_128["r_effs"]
        )
        buf_128[:, l_pre + 2 : l_pre + 7, :] = _encode_defl128_with_frozen_params(
            k_post_128[:, l_pre + 2 : l_pre + 7, :], pk_pre_128["mus"], pk_pre_128["e0s"], pk_pre_128["s_heads"], pk_pre_128["r_effs"]
        )
        spec_view_128 = buf_128[:, : l_pre + 7, :]
        clean_seq_128 = h1.encode_defl128_keys_np(
            k_post_128[:, : l_pre + 7, :], np.random.default_rng(57), prefill_len=l_pre
        )["keys_u64"]
        diff_rb_128 = float(np.max(np.abs(_gpu_score_128(q_128, spec_view_128, pk_pre_128) - _gpu_score_128(q_128, clean_seq_128, pk_pre_128))))

        results["speculative_rollback_k5_a2"] = {
            "defl240_d256_bit_mismatches": int(np.sum(spec_view != clean_seq)),
            "defl240_d256_gpu_max_abs_diff": diff_rb_256,
            "keysketch_defl128_bit_mismatches": int(np.sum(spec_view_128 != clean_seq_128)),
            "keysketch_defl128_gpu_max_abs_diff": diff_rb_128,
            "passed": bool(diff_rb_256 == 0.0 and diff_rb_128 == 0.0 and np.sum(spec_view != clean_seq) == 0),
        }

        mem = kvc.memory_report(swap_start)

    all_passed = all(v["passed"] for v in results.values())
    assert all_passed, f"Dynamic-state invariance test failed: {results}"
    return {
        "part": "exp3a_dynamic_state_invariance",
        "all_passed": all_passed,
        "tests": results,
        "lock": lk,
        "memory": mem,
    }


# ---------------------------------------------------------------------------
# Part 3B: 16K / 32K / 64K / 128K Metal ABBA Scaling Table (D=256 & D=128)
# ---------------------------------------------------------------------------

def run_scaling_16k_to_128k() -> dict[str, Any]:
    swap_start = kvc.get_swap_used_mib()
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    lengths = [16384, 32768, 65536, 131072]
    top_k = 512
    d256_rows: list[dict[str, Any]] = []
    d128_rows: list[dict[str, Any]] = []

    with cu.gpu_lock("exp3_metal_abba_16k_128k") as lk:
        # 1. D=256, H_q=16, H_kv=2 (GQA 8:1, Qwen4 QSA geometry)
        scale256 = 1.0 / math.sqrt(256.0)
        rad256 = mx.where(mx.random.uniform(shape=(256,)) > 0.5, mx.array(1.0), mx.array(-1.0)).astype(mx.float32)

        for seq_len in lengths:
            q_bf16 = mx.random.normal((16, 256)).astype(mx.bfloat16)
            q_sdpa = q_bf16.reshape(1, 16, 1, 256)
            k_bf16 = mx.random.normal((2, seq_len, 256)).astype(mx.bfloat16)
            v_bf16 = mx.random.normal((2, seq_len, 256)).astype(mx.bfloat16)
            k_sdpa = k_bf16[None]
            v_sdpa = v_bf16[None]

            _, q_bits_gw = gw.q_fwht_and_pack_metal(q_bf16, rad256)
            k_bits_gw = mx.random.randint(0, 1 << 30, shape=(2, seq_len, 8), dtype=mx.int32).astype(mx.uint32)
            k_norms_gw = mx.abs(mx.random.normal((2, seq_len))).astype(mx.float16)

            keys_u64 = mx.random.randint(0, 1 << 30, shape=(2, seq_len, 4), dtype=mx.int32).astype(mx.uint64)
            mus_mx = mx.random.normal((2, 256)).astype(mx.float32)
            e0s_mx = mx.random.normal((2, 256)).astype(mx.float32)
            c_pre_mx = mx.random.normal((2, 256)).astype(mx.float32)
            sh_mx = mx.ones((2,), dtype=mx.float32)
            reff240 = mx.random.normal((2, 240, 256)).astype(mx.float16)
            qp240, qm240 = h1.q_defl256_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, 240)
            rcs_mx = mx.array(kvc.precompute_rope_cs_np(np.arange(seq_len, dtype=np.float32)), dtype=mx.float32)
            mx.eval(q_bf16, q_sdpa, k_bf16, v_bf16, q_bits_gw, k_bits_gw, k_norms_gw,
                    keys_u64, mus_mx, e0s_mx, c_pre_mx, sh_mx, reff240, qp240, qm240, rcs_mx)

            fn_sdpa = lambda _: mx.fast.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, scale=scale256)
            fn_gw_score = lambda _: gw.gw_1bit_score_metal(q_bits_gw, k_bits_gw, k_norms_gw)
            fn_d240_score = lambda _: h1.score_defl256_metal(qp240, qm240, keys_u64, None, 240)

            def fn_gw_e2e(_):
                return gw.run_arm_a_end_to_end(q_bf16, rad256, k_bf16, v_bf16, k_bits_gw, k_norms_gw, top_k=top_k, shared_kv=True)

            def fn_d240_e2e(_):
                qp, qm = h1.q_defl256_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, 240)
                sc = h1.score_defl256_metal(qp, qm, keys_u64, None, 240)
                surv = gw._shortlist_indices(sc, top_k=top_k, shared_kv=True)
                return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

            def fn_comp_e2e(_):
                qp, qm = h1.q_defl256_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, 240)
                sc = h1.score_defl256_metal(qp, qm, keys_u64, None, 240)
                sc = sc + kvc.carrier_rope_scores_mlx(q_bf16, c_pre_mx, rcs_mx, gqa_ratio=8)
                surv = gw._shortlist_indices(sc, top_k=top_k, shared_kv=True)
                return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

            abba_sc = cu.abba_bench(fn_gw_score, fn_d240_score, chain_ops=4, warmup=3, iters=12, pairs=3)
            abba_d240_sdpa = cu.abba_bench(fn_sdpa, fn_d240_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)
            abba_gw_sdpa = cu.abba_bench(fn_sdpa, fn_gw_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)
            abba_comp_sdpa = cu.abba_bench(fn_sdpa, fn_comp_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)

            bf16_k_mb = round((2 * seq_len * 256 * 2) / 1e6, 3)
            bf16_kv_mb = round(bf16_k_mb * 2.0, 3)
            sketch_k_mb = round((2 * seq_len * 32) / 1e6, 3)
            gw_k_mb = round((2 * seq_len * 34) / 1e6, 3)

            d256_rows.append({
                "head_dim": 256,
                "H_q": 16,
                "H_kv": 2,
                "GQA": 8,
                "seq_len": seq_len,
                "bf16_k_mb_per_layer": bf16_k_mb,
                "bf16_kv_mb_per_layer": bf16_kv_mb,
                "defl240_k_sketch_mb_per_layer": sketch_k_mb,
                "gw34b_k_sketch_mb_per_layer": gw_k_mb,
                "k_compression_ratio": round(bf16_k_mb / sketch_k_mb, 2),
                "score_pipe4_gw34b_us": abba_sc["a_med_us"],
                "score_pipe4_defl240_32b_us": abba_sc["b_med_us"],
                "e2e_bf16_sdpa_us": abba_d240_sdpa["a_med_us"],
                "e2e_gw34b_us": abba_gw_sdpa["b_med_us"],
                "e2e_defl240_32b_us": abba_d240_sdpa["b_med_us"],
                "e2e_composed_carrier_defl240_us": abba_comp_sdpa["b_med_us"],
                "e2e_defl240_vs_bf16_speedup": abba_d240_sdpa["speedup"],
                "e2e_defl240_vs_bf16_pairs": abba_d240_sdpa["pair_speedups"],
                "e2e_gw34b_vs_bf16_speedup": abba_gw_sdpa["speedup"],
                "e2e_composed_vs_bf16_speedup": abba_comp_sdpa["speedup"],
                "os_peak_phys_gib": round(abba_comp_sdpa["os_peak_phys_gb"] * 1e9 / (1024.0 ** 3), 4),
                "mlx_peak_gb": round(max(abba_d240_sdpa["a_mlx_peak_gb"], abba_comp_sdpa["b_mlx_peak_gb"]), 4),
                "swap_delta_mib": round(max(0.0, kvc.get_swap_used_mib() - swap_start), 2),
            })
            del q_bf16, q_sdpa, k_bf16, v_bf16, k_sdpa, v_sdpa, q_bits_gw, k_bits_gw, k_norms_gw
            del keys_u64, mus_mx, e0s_mx, c_pre_mx, sh_mx, reff240, qp240, qm240, rcs_mx
            mx.clear_cache()

        # 2. D=128 GQA 4:1: both (H_q=32, H_kv=8) standard LLM AND (H_q=4, H_kv=1) Qwen4 Lightning Indexer
        scale128 = 1.0 / math.sqrt(128.0)
        for h_q, h_kv, geom_tag in [(32, 8, "llama_d128_gqa4"), (4, 1, "qwen4_indexer_d128_gqa4")]:
            for seq_len in lengths:
                q_bf16 = mx.random.normal((h_q, 128)).astype(mx.bfloat16)
                q_sdpa = q_bf16.reshape(1, h_q, 1, 128)
                k_bf16 = mx.random.normal((1, h_kv, seq_len, 128)).astype(mx.bfloat16)
                v_bf16 = mx.random.normal((1, h_kv, seq_len, 128)).astype(mx.bfloat16)
                keys_u64 = mx.random.randint(0, 1 << 30, shape=(h_kv, seq_len, 4), dtype=mx.int32).astype(mx.uint64)
                mus_mx = mx.random.normal((h_kv, 128)).astype(mx.float32)
                e0s_mx = mx.random.normal((h_kv, 128)).astype(mx.float32)
                sh_mx = mx.ones((h_kv,), dtype=mx.float32)
                reff_mx = mx.random.normal((h_kv, 127, 128)).astype(mx.float16)
                qp_d, qm_d = h1.q_defl128_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff_mx)
                qm_rb2 = qm_d[:, :2]
                mx.eval(q_bf16, q_sdpa, k_bf16, v_bf16, keys_u64, mus_mx, e0s_mx, sh_mx, reff_mx, qp_d, qm_d, qm_rb2)

                fn_sdpa = lambda _: mx.fast.scaled_dot_product_attention(q_sdpa, k_bf16, v_bf16, scale=scale128)
                fn_rb2 = lambda _: p2.rb2_112_score_metal(qp_d, qm_rb2, keys_u64)
                fn_defl_score = lambda _: h1.score_defl128_metal(qp_d, qm_d, keys_u64)

                def fn_defl_full(_):
                    qp, qm = h1.q_defl128_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff_mx)
                    return h1.score_defl128_metal(qp, qm, keys_u64)

                abba_rb2 = cu.abba_bench(fn_rb2, fn_defl_score, chain_ops=4, warmup=3, iters=12, pairs=3)
                abba_sdpa = cu.abba_bench(fn_sdpa, fn_defl_full, chain_ops=4, warmup=3, iters=12, pairs=3)

                bf16_k_mb = round((h_kv * seq_len * 128 * 2) / 1e6, 3)
                sketch_k_mb = round((h_kv * seq_len * 32) / 1e6, 3)

                d128_rows.append({
                    "geometry": geom_tag,
                    "head_dim": 128,
                    "H_q": h_q,
                    "H_kv": h_kv,
                    "GQA": h_q // h_kv,
                    "seq_len": seq_len,
                    "bf16_k_mb_per_layer": bf16_k_mb,
                    "defl128_k_sketch_mb_per_layer": sketch_k_mb,
                    "k_compression_ratio": round(bf16_k_mb / sketch_k_mb, 2),
                    "score_pipe4_rb2_us": abba_rb2["a_med_us"],
                    "score_pipe4_defl128_us": abba_rb2["b_med_us"],
                    "defl_vs_rb2_speedup": abba_rb2["speedup"],
                    "pipe4_bf16_sdpa_us": abba_sdpa["a_med_us"],
                    "pipe4_defl128_qprep_score_us": abba_sdpa["b_med_us"],
                    "pipe4_defl128_vs_bf16_speedup": abba_sdpa["speedup"],
                    "pipe4_defl128_vs_bf16_pairs": abba_sdpa["pair_speedups"],
                    "os_peak_phys_gib": round(abba_sdpa["os_peak_phys_gb"] * 1e9 / (1024.0 ** 3), 4),
                    "mlx_peak_gb": round(max(abba_sdpa["a_mlx_peak_gb"], abba_sdpa["b_mlx_peak_gb"]), 4),
                    "swap_delta_mib": round(max(0.0, kvc.get_swap_used_mib() - swap_start), 2),
                })
                del q_bf16, q_sdpa, k_bf16, v_bf16, keys_u64, mus_mx, e0s_mx, sh_mx, reff_mx, qp_d, qm_d, qm_rb2
                mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    return {
        "part": "exp3b_metal_abba_16k_128k",
        "d256_qwen4_gqa8": d256_rows,
        "d128_gqa4": d128_rows,
        "lock": lk,
        "memory": mem,
    }


# ---------------------------------------------------------------------------
# Part 3C: Bounded Wild-Card — ZenMargin Adaptive Top-k Shortlist
# ---------------------------------------------------------------------------

def run_zen_margin_wildcard() -> dict[str, Any]:
    """Evaluate 0-extra-DRAM-read ZenMargin adaptive k (k_small=192/256 vs k_large=512)
    on real 16K NoLiMa decode queries extracted in Exp 1.
    """
    out: dict[str, Any] = {"part": "exp3c_zen_margin_wildcard", "models": {}}

    for model_tag in ("qwen35_4b", "qwen4_35b"):
        npz_path = kvc.OUT_ROOT / f"zen_real_16k_{model_tag}.npz"
        if not npz_path.is_file():
            out["models"][model_tag] = {"status": "missing_npz", "path": str(npz_path)}
            continue
        data = np.load(npz_path)
        ex_sc = data["exact_scaled"].astype(np.float32)    # (N_q, L)
        ap_defl = data["defl_scaled"].astype(np.float32)   # (N_q, L)
        ap_comp = data["comp_scaled"].astype(np.float32)   # (N_q, L)
        nq, seq_len = ex_sc.shape

        # Compute exact softmax probs
        ex_s = ex_sc - np.max(ex_sc, axis=-1, keepdims=True)
        w = np.exp(np.clip(ex_s, -60.0, 0.0))
        probs = w / np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-12)

        # Guarded regime: 16 sinks + 128 local window = 144 guarded tokens
        mid_lo, mid_hi = 16, seq_len - 128
        g_mass = np.sum(probs[:, :mid_lo], axis=-1) + np.sum(probs[:, mid_hi:], axis=-1)
        p_mid = probs[:, mid_lo:mid_hi]

        model_res: dict[str, Any] = {"n_queries": int(nq), "seq_len": int(seq_len), "scorers": {}}
        for sc_name, ap in [("defl240_mean", ap_defl), ("composed_carrier_defl240", ap_comp)]:
            ap_mid = ap[:, mid_lo:mid_hi]
            # Static baselines: k_tot = 128 (guarded+128? or k_mid=128 -> total 272), let's test BOTH:
            # Protocol A (Unguarded exact top-k): k_small=128 vs k_large=512
            # Protocol B (Guarded 16+128 + middle): k_small_total=208 (64 mid) / 256 (112 mid) vs k_large_total=512 (368 mid)
            # Compute margin from the approx scorer itself (0 extra reads):
            # m_ung = top1 - top129 (overall), m_mid = top1_mid - top65_mid (middle)
            part_all = np.partition(ap, -129, axis=-1)
            top1_all = np.max(ap, axis=-1)
            top129_all = part_all[:, -129]
            margin_all = top1_all - top129_all

            # Precompute unguarded Mass@128 and Mass@512 per query
            idx128 = np.argpartition(-ap, 127, axis=-1)[:, :128]
            idx512 = np.argpartition(-ap, 511, axis=-1)[:, :512]
            m128_u = np.array([float(np.sum(probs[i, idx128[i]])) for i in range(nq)])
            m512_u = np.array([float(np.sum(probs[i, idx512[i]])) for i in range(nq)])

            # Precompute guarded total-208 (144 guard + 64 mid), total-256 (144+112), total-512 (144+368)
            idx_m64 = np.argpartition(-ap_mid, 63, axis=-1)[:, :64]
            idx_m112 = np.argpartition(-ap_mid, 111, axis=-1)[:, :112]
            idx_m368 = np.argpartition(-ap_mid, 367, axis=-1)[:, :368]
            mg208 = np.array([float(g_mass[i] + np.sum(p_mid[i, idx_m64[i]])) for i in range(nq)])
            mg256 = np.array([float(g_mass[i] + np.sum(p_mid[i, idx_m112[i]])) for i in range(nq)])
            mg512 = np.array([float(g_mass[i] + np.sum(p_mid[i, idx_m368[i]])) for i in range(nq)])

            # Margin over middle keys: top1_mid - top65_mid AND guard_vs_mid margin: top1_all - top65_mid
            part_mid = np.partition(ap_mid, -65, axis=-1)
            margin_guard_vs_mid65 = top1_all - part_mid[:, -65]

            sweeps_ung = []
            for pct in (0, 20, 40, 50, 60, 70, 80, 90, 100):
                tau = float(np.percentile(margin_all, 100 - pct)) if 0 < pct < 100 else (1e9 if pct == 0 else -1e9)
                use_small = margin_all >= tau
                eff_k = np.where(use_small, 128, 512)
                eff_m = np.where(use_small, m128_u, m512_u)
                sweeps_ung.append({
                    "target_small_pct": pct,
                    "tau": round(tau, 4),
                    "actual_small_pct": round(float(np.mean(use_small)) * 100.0, 1),
                    "mean_k": round(float(np.mean(eff_k)), 1),
                    "k_reduction_pct": round((1.0 - float(np.mean(eff_k)) / 512.0) * 100.0, 1),
                    "mean_mass_pct": round(float(np.mean(eff_m)) * 100.0, 2),
                    "mass_retention_vs_512_pct": round((float(np.mean(eff_m)) / max(float(np.mean(m512_u)), 1e-12)) * 100.0, 2),
                    "p10_mass_pct": round(float(np.percentile(eff_m, 10)) * 100.0, 2),
                })

            sweeps_guarded = []
            for pct in (0, 20, 40, 50, 60, 70, 80, 90, 100):
                tau = float(np.percentile(margin_guard_vs_mid65, 100 - pct)) if 0 < pct < 100 else (1e9 if pct == 0 else -1e9)
                use_small = margin_guard_vs_mid65 >= tau
                eff_k = np.where(use_small, 208, 512)
                eff_m = np.where(use_small, mg208, mg512)
                sweeps_guarded.append({
                    "target_small_pct": pct,
                    "tau": round(tau, 4),
                    "actual_small_pct": round(float(np.mean(use_small)) * 100.0, 1),
                    "mean_k": round(float(np.mean(eff_k)), 1),
                    "k_reduction_pct": round((1.0 - float(np.mean(eff_k)) / 512.0) * 100.0, 1),
                    "mean_guarded_mass_pct": round(float(np.mean(eff_m)) * 100.0, 2),
                    "mass_retention_vs_512_pct": round((float(np.mean(eff_m)) / max(float(np.mean(mg512)), 1e-12)) * 100.0, 2),
                    "p10_guarded_mass_pct": round(float(np.percentile(eff_m, 10)) * 100.0, 2),
                })

            # Correlation between margin and mass_loss = m512 - m128
            loss_u = m512_u - m128_u
            corr_u = float(np.corrcoef(margin_all, loss_u)[0, 1]) if np.std(margin_all) > 1e-9 and np.std(loss_u) > 1e-9 else 0.0
            loss_g = mg512 - mg208
            corr_g = float(np.corrcoef(margin_guard_vs_mid65, loss_g)[0, 1]) if np.std(margin_guard_vs_mid65) > 1e-9 and np.std(loss_g) > 1e-9 else 0.0

            model_res["scorers"][sc_name] = {
                "static_unguarded_128_mass_pct": round(float(np.mean(m128_u)) * 100.0, 2),
                "static_unguarded_512_mass_pct": round(float(np.mean(m512_u)) * 100.0, 2),
                "static_guarded_208_mass_pct": round(float(np.mean(mg208)) * 100.0, 2),
                "static_guarded_256_mass_pct": round(float(np.mean(mg256)) * 100.0, 2),
                "static_guarded_512_mass_pct": round(float(np.mean(mg512)) * 100.0, 2),
                "corr_margin_vs_loss_unguarded": round(corr_u, 4),
                "corr_margin_vs_loss_guarded": round(corr_g, 4),
                "unguarded_128_vs_512_sweep": sweeps_ung,
                "guarded_208_vs_512_sweep": sweeps_guarded,
            }
        out["models"][model_tag] = model_res
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", required=True, choices=["invariance", "scaling", "zen_margin"])
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if args.part == "invariance":
        res = run_invariance_tests()
    elif args.part == "scaling":
        res = run_scaling_16k_to_128k()
    else:
        res = run_zen_margin_wildcard()

    cu.save_json(Path(args.out), res)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
