#!/usr/bin/env python3
"""Experiment 4C (`fs-ka8h`): Epilogue-Fused GQA + Top-k Selection Cross-Silicon Benchmark.

Runs identically on Apple M4 Pro (`Apple9`, 48 GiB) and Apple Base M5 (`Apple10`, 24 GiB):
  1. Strict Parity Oracle (GQA=8 & GQA=4, L=16384/16387/32768/65536/131072, zero-query
     all-ties guard, rolling ring `positions[t]` invariance, prefix reuse invariance).
  2. Paired ABBA 16K / 32K / 64K / 128K D=256 Qwen4 GQA 8:1 full E2E (k=512, shared_kv=True):
       - BF16 SDPA
       - Defl240-32B (global argpartition)
       - Composed Fused (prior `spectral_split` + global argpartition)
       - Composed Fused + Epilogue Tile256 Top-8 (`tile256_top8`)
       - Composed Fused + Epilogue Hist11 Exact (`hist11_exact` — PROMOTED!)
       - Composed Fused + Epilogue Hist11 Direct (`hist11_direct`, 2-launch)
  3. Live Qwen3.5-4B (8K / 16K / 32K) paired ABBA decode tok/s + real-activation Layer-3
     guarded attention mass & top-k parity verification!

Releases `/tmp/m4_gpu_validation.lock` cleanly between phases.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import platform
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
import fused_carrier_metal as fcm  # noqa: E402
import fused_tile_topk_metal as ftt  # noqa: E402
import gw_1bit_kv_attn as gw  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402


# ---------------------------------------------------------------------------
# Phase 1: Parity Oracle (GQA=8 & GQA=4) + 16K..128K Paired ABBA Scaling
# ---------------------------------------------------------------------------

def run_parity_and_scaling_16k_128k() -> dict[str, Any]:
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    # 1. Run full GQA=8 parity oracle (plus GQA=4 Qwen3.5 check!)
    oracle_res = ftt.run_parity_oracle_and_stage_breakdown()

    # Extra GQA=4 (H_q=16, H_kv=4) parity check for Qwen3.5-4B
    rng = np.random.default_rng(20261208)
    gqa4_parity: dict[str, Any] = {}
    with cu.gpu_lock("exp4c_gqa4_parity_and_16k_128k_scaling") as lk:
        swap_start = kvc.get_swap_used_mib()
        for seq_len, start_i, top_k in [(16387, 16, 368), (32768, 16, 368)]:
            h_q, h_kv, gqa = 16, 4, 4
            out_len = seq_len - start_i - 128
            ku_mx = mx.array(rng.integers(0, 1 << 30, size=(h_kv, seq_len, 4), dtype=np.int32).astype(np.uint64))
            q_bf = mx.array(rng.standard_normal((h_q, 256)), dtype=mx.bfloat16)
            mus_mx = mx.array(rng.standard_normal((h_kv, 256)), dtype=mx.float32)
            e0s_mx = mx.array(rng.standard_normal((h_kv, 256)), dtype=mx.float32)
            sh_mx = mx.ones((h_kv,), dtype=mx.float32)
            reff_mx = mx.array(rng.standard_normal((h_kv, 240, 256)), dtype=mx.float16)
            c_mx = mx.array(rng.standard_normal((h_kv, 256)), dtype=mx.float32)

            qp_o, qm_o, qab_o = fcm.q_composed_defl256_prep_metal(q_bf, mus_mx, e0s_mx, sh_mx, reff_mx, c_mx, 240)
            qp, qm, qab = ftt.q_composed_defl256_prep_shift_metal(q_bf, mus_mx, e0s_mx, sh_mx, reff_mx, c_mx, 240, 2048)
            sc_ref = fcm.score_composed_defl256_metal(
                qp_o, qm_o, qab_o, ku_mx, variant="spectral_split",
                start_idx=start_i, out_len=out_len, pos_offset=start_i,
            )
            surv_ex = ftt.shortlist_composed_defl256_hist11_metal(
                qp, qm, qab, ku_mx, top_k=top_k, mean_sub=True, exact_tiebreak=True,
                start_idx=start_i, out_len=out_len, pos_offset=start_i, idx_offset=start_i,
                n_sinks=16, local_start=start_i + out_len, n_local=128,
            )
            mx.eval(qm, sc_ref, surv_ex)
            qm_np = np.array(qm)
            kv_ref = (np.array(sc_ref) - (qm_np[:, 0:1] - qm_np[:, 3:4])).reshape(h_kv, gqa, out_len).max(axis=1)
            ord16_ref = ftt._fp16_ord16_np(kv_ref)
            surv_np = np.array(surv_ex)
            ovs = []
            exact_ok = True
            for kvh in range(h_kv):
                assert np.array_equal(surv_np[kvh, :16], np.arange(16))
                assert np.array_equal(surv_np[kvh, 16 + top_k :], np.arange(start_i + out_len, start_i + out_len + 128))
                mid = surv_np[kvh, 16 : 16 + top_k] - start_i
                assert len(np.unique(mid)) == top_k
                kth = int(np.partition(ord16_ref[kvh], out_len - top_k)[out_len - top_k])
                if int(ord16_ref[kvh, mid].min()) < kth:
                    exact_ok = False
                fp32_top = set(np.argpartition(-kv_ref[kvh], top_k - 1)[:top_k].tolist())
                ovs.append(len(fp32_top.intersection(mid.tolist())) / top_k * 100.0)
            assert exact_ok, f"GQA=4 hist11_exact parity failed at L={seq_len}"
            gqa4_parity[f"gqa4_L{seq_len}"] = {
                "ord16_bit_exact": exact_ok,
                "fp32_overlap_pct": round(float(np.mean(ovs)), 3),
            }
            del ku_mx, q_bf, mus_mx, e0s_mx, sh_mx, reff_mx, c_mx, qp_o, qm_o, qab_o, qp, qm, qab, sc_ref, surv_ex
            mx.clear_cache()

        # 2. 16K / 32K / 64K / 128K D=256 Qwen4 GQA 8:1 full E2E paired ABBA scaling!
        lengths = [16384, 32768, 65536, 131072]
        top_k = 512
        scale256 = 1.0 / math.sqrt(256.0)
        d256_rows: list[dict[str, Any]] = []

        for seq_len in lengths:
            q_bf16 = mx.random.normal((16, 256)).astype(mx.bfloat16)
            q_sdpa = q_bf16.reshape(1, 16, 1, 256)
            k_bf16 = mx.random.normal((2, seq_len, 256)).astype(mx.bfloat16)
            v_bf16 = mx.random.normal((2, seq_len, 256)).astype(mx.bfloat16)
            k_sdpa, v_sdpa = k_bf16[None], v_bf16[None]

            keys_u64 = mx.random.randint(0, 1 << 30, shape=(2, seq_len, 4), dtype=mx.int32).astype(mx.uint64)
            mus_mx = mx.random.normal((2, 256)).astype(mx.float32)
            e0s_mx = mx.random.normal((2, 256)).astype(mx.float32)
            c_pre_mx = mx.random.normal((2, 256)).astype(mx.float32)
            sh_mx = mx.ones((2,), dtype=mx.float32)
            reff240 = mx.random.normal((2, 240, 256)).astype(mx.float16)
            mx.eval(q_bf16, q_sdpa, k_bf16, v_bf16, keys_u64, mus_mx, e0s_mx, c_pre_mx, sh_mx, reff240)

            fn_bf16 = lambda _: mx.fast.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, scale=scale256)

            def fn_defl240_e2e(_):
                qp, qm = h1.q_defl256_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, 240)
                sc = h1.score_defl256_metal(qp, qm, keys_u64, None, 240)
                surv = gw._shortlist_indices(sc, top_k=top_k, shared_kv=True)
                return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

            def fn_prior_fused_e2e(_):
                qp, qm, qab = fcm.q_composed_defl256_prep_metal(
                    q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240
                )
                sc = fcm.score_composed_defl256_metal(qp, qm, qab, keys_u64, variant="spectral_split")
                surv = gw._shortlist_indices(sc, top_k=top_k, shared_kv=True)
                return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

            def fn_tile8_e2e(_):
                qp, qm, qab = ftt.q_composed_defl256_prep_shift_metal(
                    q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240
                )
                surv, _, _ = ftt.shortlist_composed_defl256_tile_topm_metal(
                    qp, qm, qab, keys_u64, top_k=top_k, m_per_tile=8, mean_sub=True
                )
                return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

            def fn_hist11_exact_e2e(_):
                qp, qm, qab = ftt.q_composed_defl256_prep_shift_metal(
                    q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240
                )
                surv = ftt.shortlist_composed_defl256_hist11_metal(
                    qp, qm, qab, keys_u64, top_k=top_k, mean_sub=True, exact_tiebreak=True
                )
                return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

            def fn_hist11_direct_e2e(_):
                qp, qm, qab = ftt.q_composed_defl256_prep_shift_metal(
                    q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240
                )
                surv = ftt.shortlist_composed_defl256_hist11_metal(
                    qp, qm, qab, keys_u64, top_k=top_k, mean_sub=True, exact_tiebreak=False
                )
                return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

            # Warm GPU clock before paired ABBA
            for _ in range(6):
                mx.eval(
                    fn_bf16(0), fn_defl240_e2e(0), fn_prior_fused_e2e(0),
                    fn_tile8_e2e(0), fn_hist11_exact_e2e(0), fn_hist11_direct_e2e(0),
                )
            cu.mx_sync()

            ab_d240_bf16 = cu.abba_bench(fn_bf16, fn_defl240_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)
            ab_prior_bf16 = cu.abba_bench(fn_bf16, fn_prior_fused_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)
            ab_tile8_bf16 = cu.abba_bench(fn_bf16, fn_tile8_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)
            ab_hex_bf16 = cu.abba_bench(fn_bf16, fn_hist11_exact_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)
            ab_hdir_bf16 = cu.abba_bench(fn_bf16, fn_hist11_direct_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)

            ab_tile8_vs_prior = cu.abba_bench(fn_prior_fused_e2e, fn_tile8_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)
            ab_hex_vs_prior = cu.abba_bench(fn_prior_fused_e2e, fn_hist11_exact_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)
            ab_hdir_vs_prior = cu.abba_bench(fn_prior_fused_e2e, fn_hist11_direct_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)

            row = {
                "head_dim": 256,
                "H_q": 16,
                "H_kv": 2,
                "GQA": 8,
                "seq_len": seq_len,
                "e2e_bf16_sdpa_us": ab_hex_bf16["a_med_us"],
                "e2e_defl240_global_us": ab_d240_bf16["b_med_us"],
                "e2e_prior_spectral_split_global_us": ab_prior_bf16["b_med_us"],
                "e2e_tile256_top8_us": ab_tile8_bf16["b_med_us"],
                "e2e_hist11_exact_us": ab_hex_bf16["b_med_us"],
                "e2e_hist11_direct_us": ab_hdir_bf16["b_med_us"],
                "vs_bf16_defl240_x": ab_d240_bf16["speedup"],
                "vs_bf16_prior_spectral_split_x": ab_prior_bf16["speedup"],
                "vs_bf16_tile256_top8_x": ab_tile8_bf16["speedup"],
                "vs_bf16_hist11_exact_x": ab_hex_bf16["speedup"],
                "vs_bf16_hist11_exact_pairs": ab_hex_bf16["pair_speedups"],
                "vs_bf16_hist11_direct_x": ab_hdir_bf16["speedup"],
                "vs_bf16_hist11_direct_pairs": ab_hdir_bf16["pair_speedups"],
                "vs_prior_tile256_top8_x": ab_tile8_vs_prior["speedup"],
                "vs_prior_hist11_exact_x": ab_hex_vs_prior["speedup"],
                "vs_prior_hist11_exact_pairs": ab_hex_vs_prior["pair_speedups"],
                "vs_prior_hist11_direct_x": ab_hdir_vs_prior["speedup"],
                "vs_prior_hist11_direct_pairs": ab_hdir_vs_prior["pair_speedups"],
                "os_peak_phys_gib": round(ab_hex_bf16["os_peak_phys_gb"] * 1e9 / (1024.0 ** 3), 4),
                "mlx_peak_gb": round(max(ab_hex_bf16["a_mlx_peak_gb"], ab_hex_bf16["b_mlx_peak_gb"]), 4),
                "swap_delta_mib": round(max(0.0, kvc.get_swap_used_mib() - swap_start), 2),
            }
            d256_rows.append(row)
            print(
                f"[D=256 L={seq_len:6d}] BF16={row['e2e_bf16_sdpa_us']:7.1f}us | "
                f"Prior={row['e2e_prior_spectral_split_global_us']:6.1f}us ({row['vs_bf16_prior_spectral_split_x']:.2f}x) | "
                f"Tile8={row['e2e_tile256_top8_us']:6.1f}us ({row['vs_prior_tile256_top8_x']:.2f}x vs prior) | "
                f"Hist11Exact={row['e2e_hist11_exact_us']:6.1f}us ({row['vs_bf16_hist11_exact_x']:.2f}x BF16, {row['vs_prior_hist11_exact_x']:.2f}x vs prior) | "
                f"Hist11Dir={row['e2e_hist11_direct_us']:6.1f}us ({row['vs_bf16_hist11_direct_x']:.2f}x BF16, {row['vs_prior_hist11_direct_x']:.2f}x vs prior)"
            )
            del q_bf16, q_sdpa, k_bf16, v_bf16, k_sdpa, v_sdpa, keys_u64, mus_mx, e0s_mx, c_pre_mx, sh_mx, reff240
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    return {
        "parity_oracle": oracle_res["parity"],
        "gqa4_parity": gqa4_parity,
        "stage_shootout_128k": oracle_res["shootout_128k"],
        "d256_qwen4_gqa8_scaling": d256_rows,
        "lock": lk,
        "memory": mem,
    }


# ---------------------------------------------------------------------------
# Phase 2: Live Qwen3.5-4B Full-Model Paired ABBA Decode (8K / 16K / 32K)
# ---------------------------------------------------------------------------

def run_qwen35_4b_live_abba(lengths: list[int] | None = None, prefill_len: int = 2048) -> dict[str, Any]:
    from fast_qwen3.engine import FastQwen3Engine
    from fast_qwen3.kernels import fused_sigmoid_attn_gate
    from fast_qwen3.model import DeltaSlotCache, FullAttentionLayer, GrowingKVCache

    if lengths is None:
        lengths = [8192, 16384, 32768]

    # Point Qwen3.5-4B to M5's cached OptiQ-4bit snapshot if MLX-4bit is absent
    optiq_snap = Path(
        "/Users/mikewolfd/.cache/huggingface/hub/"
        "models--mlx-community--Qwen3.5-4B-OptiQ-4bit/"
        "snapshots/4d4b423e71999777417dd587f429c9ad06e15dc0"
    )
    if not kvc.QWEN35_4B_DIR.exists() and optiq_snap.exists():
        kvc.QWEN35_4B_DIR = optiq_snap

    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    rows: list[dict[str, Any]] = []
    real_activation_parity: list[dict[str, Any]] = []

    with cu.gpu_lock("exp4c_qwen35_4b_live_abba") as lk:
        swap_start = kvc.get_swap_used_mib()
        e2_lf.verify_4d_kernels()
        eng = FastQwen3Engine(
            model_dir=kvc.QWEN35_4B_DIR,
            kv_i8=False,
            mtp_drafter=False,
            prefix_cache_mb=0,
            max_prefix_cache_entries=0,
            local_files_only=True,
            warmup=True,
        )
        try:
            full_layers = [i for i, ly in enumerate(eng.model.layers) if not ly.is_linear]
            layer_map = {id(eng.model.layers[i].self_attn): i for i in full_layers}
            try:
                cases = e2_old.build_eval_cases(eng.tokenizer, lengths, n_nolima=1, n_mqar=0)
            except Exception as exc:
                print(f"[Qwen3.5-4B] NoLiMa cache unavailable ({exc}); falling back to MQAR prompt for ABBA speed timing")
                cases = e2_old.build_eval_cases(eng.tokenizer, lengths, n_nolima=0, n_mqar=1)
            sinks_arr = mx.arange(e2_lf.N_SINKS, dtype=mx.int32)
            mx.eval(sinks_arr)

            orig_call = FullAttentionLayer.__call__
            ctrl: dict[str, Any] = {
                "mode": "oracle",
                "codec": "oracle_bf16",
                "k_mid": 368,
                "k_pre_chunks": {},
                "sketches": {},
                "hay_mid_end": 0,
                "real_q_cap": {},
            }

            def _score_and_select(bundle, codec: str, q_2d: mx.array, hay_mid_end: int, cur_end: int, k_mid: int, h_kv: int):
                h_q = int(q_2d.shape[0])
                mid_len = hay_mid_end - e2_lf.N_SINKS
                n_local = cur_end - hay_mid_end

                if codec == "hist11_exact":
                    qp, qm, qab = ftt.q_composed_defl256_prep_shift_metal(
                        q_2d, bundle.comp_mus_mx, bundle.comp_e0s_mx, bundle.comp_sh_mx,
                        bundle.comp_reff_mx, bundle.c_pre_mx, 240, prefill_len,
                    )
                    return ftt.shortlist_composed_defl256_hist11_metal(
                        qp, qm, qab, bundle.comp_u64_mx,
                        top_k=k_mid, mean_sub=True, exact_tiebreak=True,
                        start_idx=e2_lf.N_SINKS, out_len=mid_len,
                        pos_offset=e2_lf.N_SINKS, idx_offset=e2_lf.N_SINKS,
                        n_sinks=e2_lf.N_SINKS, local_start=hay_mid_end, n_local=n_local,
                    )

                if codec == "hist11_direct":
                    qp, qm, qab = ftt.q_composed_defl256_prep_shift_metal(
                        q_2d, bundle.comp_mus_mx, bundle.comp_e0s_mx, bundle.comp_sh_mx,
                        bundle.comp_reff_mx, bundle.c_pre_mx, 240, prefill_len,
                    )
                    return ftt.shortlist_composed_defl256_hist11_metal(
                        qp, qm, qab, bundle.comp_u64_mx,
                        top_k=k_mid, mean_sub=True, exact_tiebreak=False,
                        start_idx=e2_lf.N_SINKS, out_len=mid_len,
                        pos_offset=e2_lf.N_SINKS, idx_offset=e2_lf.N_SINKS,
                        n_sinks=e2_lf.N_SINKS, local_start=hay_mid_end, n_local=n_local,
                    )

                # Prior `spectral_split` + global 2-pass `max_g(s - max_t s)` + `mx.argpartition`
                local_1d = mx.arange(hay_mid_end, cur_end, dtype=mx.int32)
                sinks_2d = mx.broadcast_to(sinks_arr[None, :], (h_kv, e2_lf.N_SINKS))
                local_2d = mx.broadcast_to(local_1d[None, :], (h_kv, int(local_1d.shape[0])))

                qp, qm, qab = fcm.q_composed_defl256_prep_metal(
                    q_2d, bundle.comp_mus_mx, bundle.comp_e0s_mx, bundle.comp_sh_mx,
                    bundle.comp_reff_mx, bundle.c_pre_mx, 240,
                )
                mid_sc = fcm.score_composed_defl256_metal(
                    qp, qm, qab, bundle.comp_u64_mx,
                    variant="spectral_split",
                    start_idx=e2_lf.N_SINKS, out_len=mid_len,
                    pos_offset=e2_lf.N_SINKS, pos_stride=1,
                )
                gqa = h_q // h_kv
                sc_g = mid_sc.reshape(h_kv, gqa, -1)
                kv_sc = mx.max(sc_g - mx.max(sc_g, axis=-1, keepdims=True), axis=1)
                top_m = mx.argpartition(-kv_sc, kth=k_mid - 1, axis=-1)[:, :k_mid].astype(mx.int32) + e2_lf.N_SINKS
                return mx.concatenate([sinks_2d, top_m, local_2d], axis=-1)

            def hooked_call(self_attn, x, cache=None, *, attn_mask="causal", rope_trig=None, rope_offset_delta=0):
                lid = layer_map.get(id(self_attn))
                mode = ctrl["mode"]
                if lid is None or cache is None or mode == "oracle":
                    return orig_call(
                        self_attn, x, cache,
                        attn_mask=attn_mask, rope_trig=rope_trig, rope_offset_delta=rope_offset_delta,
                    )
                b_sz, s_len, _ = x.shape
                parts = self_attn.qkvg_group(x)
                q_pre = self_attn.q_norm(parts["q"].reshape(b_sz, s_len, self_attn.num_q_heads, self_attn.head_dim)).transpose(0, 2, 1, 3)
                k_pre = self_attn.k_norm(parts["k"].reshape(b_sz, s_len, self_attn.num_kv_heads, self_attn.head_dim)).transpose(0, 2, 1, 3)
                v = parts["v"].reshape(b_sz, s_len, self_attn.num_kv_heads, self_attn.head_dim).transpose(0, 2, 1, 3)
                gate = parts["gate"]

                start_off = cache.offset + int(rope_offset_delta)
                q = self_attn.rope(q_pre, offset=start_off)
                k = self_attn.rope(k_pre, offset=start_off)

                if mode == "capture_prefill":
                    mx.eval(k_pre)
                    ctrl["k_pre_chunks"][lid].append(np.array(k_pre[0].astype(mx.float16), copy=True))
                    attn_out = cache.attend(q, k, v, scale=self_attn.scale, mask=attn_mask)
                elif mode == "capture_q":
                    if lid == full_layers[0] and s_len == 1:
                        q_cap = q[0, :, 0, :].astype(mx.bfloat16)
                        mx.eval(q_cap)
                        ctrl["real_q_cap"][lid] = q_cap
                    attn_out = cache.attend(q, k, v, scale=self_attn.scale, mask=attn_mask)
                else:
                    end_pos = cache._write_bf16(k, v)
                    hay_mid_end = int(ctrl["hay_mid_end"])
                    k_mid = int(ctrl["k_mid"])
                    bundle = ctrl["sketches"][lid]
                    q_2d = q[0, :, 0, :].astype(mx.bfloat16)
                    surv = _score_and_select(
                        bundle, ctrl["codec"], q_2d, hay_mid_end, end_pos, k_mid, self_attn.num_kv_heads,
                    )
                    o_2d = e2_lf.sparse_gather_sdpa_4d_ht_metal(q_2d, cache.keys, cache.values, surv, num_splits=4)
                    attn_out = o_2d.reshape(1, self_attn.num_q_heads, 1, self_attn.head_dim)

                attn_flat = attn_out.transpose(0, 2, 1, 3).reshape(b_sz, s_len, self_attn.q_dim)
                gated = fused_sigmoid_attn_gate(attn_flat, gate)
                return self_attn.o_proj(gated)

            FullAttentionLayer.__call__ = hooked_call

            def _snap_gdn(cache_list):
                snap, arrs = {}, []
                for idx, e in enumerate(cache_list):
                    if isinstance(e, DeltaSlotCache):
                        cs = mx.contiguous(e.conv_state) if e.conv_state is not None else None
                        rs = e._raw_rec_snapshot()
                        rs_c = tuple(mx.contiguous(a) if a is not None else None for a in rs) if isinstance(rs, tuple) else (mx.contiguous(rs) if rs is not None else None)
                        if cs is not None: arrs.append(cs)
                        if isinstance(rs_c, tuple): arrs.extend(a for a in rs_c if a is not None)
                        elif rs_c is not None: arrs.append(rs_c)
                        snap[idx] = (cs, rs_c)
                if arrs: mx.eval(*arrs)
                return snap

            def _rest_gdn(cache_list, snap, n_prompt: int):
                for idx, e in enumerate(cache_list):
                    if isinstance(e, DeltaSlotCache):
                        e.conv_state, r = snap[idx]; e._store_rec_output(r)
                    elif isinstance(e, GrowingKVCache):
                        e.rewind_to(n_prompt)

            try:
                for tlen in lengths:
                    c_rep = next(c for c in cases if c["target_context_tokens"] == tlen)
                    hay_ids, q_suffix = e2_lf.make_split_token_ids(eng.tokenizer, c_rep["prompt"], c_rep["task"], is_qwen4=False)
                    full_ids = hay_ids + q_suffix
                    n_prompt = len(full_ids)
                    n_steps = 48

                    ctrl["k_pre_chunks"] = {i: [] for i in full_layers}
                    ctrl["mode"] = "capture_prefill"
                    cache = eng.model.make_cache(kv_step=n_prompt + n_steps + 32, kv_i8=False)
                    for c0 in range(0, n_prompt, 512):
                        mx.eval(eng.model.forward_hidden(mx.array([full_ids[c0 : min(n_prompt, c0 + 512)]], dtype=mx.int32), cache))
                    gdn_snap = _snap_gdn(cache)
                    rope_cs_np = kvc.precompute_rope_cs_np(np.arange(n_prompt, dtype=np.float32))
                    ctrl["hay_mid_end"] = n_prompt - e2_lf.N_LOCAL
                    sketches = {}
                    for lid in full_layers:
                        kp_np = np.concatenate(ctrl["k_pre_chunks"][lid], axis=1).astype(np.float32)
                        ko_mx = cache[lid].keys[0, :, :n_prompt, :].astype(mx.float32)
                        mx.eval(ko_mx)
                        sketches[lid] = e2_old.LayerSketchBundle(
                            kp_np, np.array(ko_mx, copy=True), rope_cs_np, prefill_len=prefill_len, seed=77 + lid
                        )
                    ctrl["sketches"] = sketches
                    ctrl["k_pre_chunks"] = {}

                    # Real-activation Layer-3 guarded attention mass check!
                    _rest_gdn(cache, gdn_snap, n_prompt)
                    ctrl["mode"] = "capture_q"
                    ctrl["real_q_cap"] = {}
                    mx.eval(eng.model.forward_hidden(mx.array([[100]], dtype=mx.int32), cache))
                    lid0 = full_layers[0]
                    q_real = ctrl["real_q_cap"][lid0]
                    b0 = sketches[lid0]
                    hay_mid_end = int(ctrl["hay_mid_end"])
                    surv_prior = _score_and_select(b0, "prior_fused", q_real, hay_mid_end, n_prompt, 368, 4)
                    surv_hex = _score_and_select(b0, "hist11_exact", q_real, hay_mid_end, n_prompt, 368, 4)
                    surv_hdir = _score_and_select(b0, "hist11_direct", q_real, hay_mid_end, n_prompt, 368, 4)
                    k_real = cache[lid0].keys[0, :, :n_prompt, :].astype(mx.float32)
                    mx.eval(surv_prior, surv_hex, surv_hdir, k_real)
                    q_np = np.array(q_real.astype(mx.float32))
                    k_np = np.array(k_real)
                    scale = 1.0 / math.sqrt(256.0)
                    m_prior, m_hex, m_hdir = [], [], []
                    for kvh in range(4):
                        ex = (q_np[kvh * 4 : (kvh + 1) * 4] @ k_np[kvh].T) * scale
                        ex -= ex.max(axis=-1, keepdims=True)
                        p = np.exp(np.clip(ex, -60.0, 0.0))
                        p /= np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
                        m_prior.append(float(np.mean(np.sum(p[:, np.array(surv_prior)[kvh]], axis=-1))) * 100.0)
                        m_hex.append(float(np.mean(np.sum(p[:, np.array(surv_hex)[kvh]], axis=-1))) * 100.0)
                        m_hdir.append(float(np.mean(np.sum(p[:, np.array(surv_hdir)[kvh]], axis=-1))) * 100.0)
                    real_activation_parity.append({
                        "seq_len": tlen,
                        "layer": lid0,
                        "prior_2pass_guarded_mass_pct": round(float(np.mean(m_prior)), 3),
                        "hist11_exact_guarded_mass_pct": round(float(np.mean(m_hex)), 3),
                        "hist11_direct_guarded_mass_pct": round(float(np.mean(m_hdir)), 3),
                        "delta_hist11_exact_vs_prior_pp": round(float(np.mean(m_hex) - np.mean(m_prior)), 3),
                    })
                    print(f"[Real-KV Layer {lid0} L={tlen}] {real_activation_parity[-1]}")

                    def _fixed_q3(mode_s: str, codec_s: str) -> float:
                        _rest_gdn(cache, gdn_snap, n_prompt)
                        ctrl["mode"] = mode_s
                        ctrl["codec"] = codec_s
                        ctrl["k_mid"] = 368
                        tok = 100
                        for _ in range(4):
                            hw = eng.model.forward_hidden(mx.array([[tok]], dtype=mx.int32), cache)
                            lgw = eng.model.project_logits(hw)
                            mx.eval(lgw)
                            tok = int(mx.argmax(lgw[0, 0]).item())
                        cu.mx_sync()
                        t0 = time.perf_counter()
                        for _ in range(n_steps):
                            hs = eng.model.forward_hidden(mx.array([[tok]], dtype=mx.int32), cache)
                            lgs = eng.model.project_logits(hs)
                            mx.eval(lgs)
                            tok = int(mx.argmax(lgs[0, 0]).item())
                        cu.mx_sync()
                        return n_steps / (time.perf_counter() - t0)

                    def _abba_pair(cfg_a, cfg_b):
                        ta, tb = [], []
                        for _ in range(2):
                            for arm in ("A", "B", "B", "A"):
                                if arm == "A": ta.append(_fixed_q3(*cfg_a))
                                else: tb.append(_fixed_q3(*cfg_b))
                        ma, mb = float(np.median(ta)), float(np.median(tb))
                        return round(ma, 2), round(mb, 2), round(mb / max(ma, 1e-6), 4)

                    cfg_ora = ("oracle", "oracle_bf16")
                    cfg_pri = ("sketch", "prior_fused")
                    cfg_hex = ("sketch", "hist11_exact")
                    cfg_hdr = ("sketch", "hist11_direct")

                    o1, p_tps, r_p = _abba_pair(cfg_ora, cfg_pri)
                    o2, hx_tps, r_hx = _abba_pair(cfg_ora, cfg_hex)
                    o3, hd_tps, r_hd = _abba_pair(cfg_ora, cfg_hdr)
                    p_h2h, hx_h2h, r_hx_vs_p = _abba_pair(cfg_pri, cfg_hex)
                    p_h2h2, hd_h2h, r_hd_vs_p = _abba_pair(cfg_pri, cfg_hdr)

                    row = {
                        "seq_len": tlen,
                        "actual_prompt_tokens": n_prompt,
                        "oracle_bf16_tps": round(float(np.median([o1, o2, o3])), 2),
                        "prior_fused_global_tps": p_tps,
                        "prior_fused_vs_bf16": r_p,
                        "hist11_exact_tps": hx_tps,
                        "hist11_exact_vs_bf16": r_hx,
                        "hist11_direct_tps": hd_tps,
                        "hist11_direct_vs_bf16": r_hd,
                        "h2h_prior_tps": p_h2h,
                        "h2h_hist11_exact_tps": hx_h2h,
                        "h2h_hist11_exact_vs_prior": r_hx_vs_p,
                        "h2h_hist11_direct_tps": hd_h2h,
                        "h2h_hist11_direct_vs_prior": r_hd_vs_p,
                    }
                    rows.append(row)
                    print(f"[Qwen3.5-4B Live L={tlen:5d}] {row}")

                    del cache, gdn_snap, sketches
                    ctrl["sketches"] = {}
                    mx.clear_cache()

            finally:
                FullAttentionLayer.__call__ = orig_call
        finally:
            eng.close()
            del eng
            gc.collect()
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    model_label = kvc.QWEN35_4B_DIR.parent.parent.name.replace("models--mlx-community--", "")
    return {
        "model_id": model_label,
        "real_activation_parity": real_activation_parity,
        "abba_decode_tps": rows,
        "lock": lk,
        "memory": mem,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--skip-live", action="store_true")
    args = p.parse_args()

    dev = mx.device_info()
    hw = {
        "device_name": dev.get("device_name"),
        "architecture": dev.get("architecture"),
        "memory_bytes": dev.get("memory_size"),
        "macos_version": platform.mac_ver()[0],
        "mlx_version": mx.__version__,
    }
    print(f"=== Exp 4C (`fs-ka8h`) on {hw['device_name']} ({hw['architecture']}, MLX {hw['mlx_version']}) ===")

    t0 = time.perf_counter()
    scale_res = run_parity_and_scaling_16k_128k()
    live_res = None if args.skip_live else run_qwen35_4b_live_abba([8192, 16384, 32768])

    out = {
        "experiment": "exp4c_fused_tile_topk_fs_ka8h",
        "hardware": hw,
        "promoted_algorithm": "epilogue_gqa_meansub_hist11_exact (11-bit FP16-ordered histogram + 32-bin SIMD exact ord16 tiebreak)",
        "wall_s": round(time.perf_counter() - t0, 2),
        "parity_and_scaling_16k_128k": scale_res,
        "live_qwen35_4b_abba_decode": live_res,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE -> {out_path} (wall={out['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
