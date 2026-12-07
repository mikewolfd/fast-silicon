#!/usr/bin/env python3
"""Experiment 3B (Upgrade): Inline-Fused 32-Pair RoPE Carrier Scaling (16K-128K) & Live Qwen3.5-4B ABBA.

Produces `exp3b_fused_carrier_scaling.json` containing:
  1. Exhaustive Metal-vs-NumPy parity & 0.0 dynamic-state invariance + 4-way variant shootout
     (`spectral_split` vs `simd_broadcast` vs `phasor_tile4` vs `direct_sfu`) at 128K.
  2. Paired ABBA 16K / 32K / 64K / 128K Metal scaling on D=256 Qwen4 GQA 8:1 (H_q=16, H_kv=2,
     full E2E k=512, shared_kv=True):
       - BF16 SDPA
       - Defl240-Q4-32B (post-RoPE)
       - Composed Unfused (baseline `carrier_rope_scores_mlx`, ~1.47x @ 128K)
       - Composed Inline-Fused (`spectral_split`, ZERO `rope_cs` DRAM reads!)
  3. Paired ABBA 16K / 32K / 64K / 128K Metal scaling on D=128 GQA 4:1:
       - Llama D=128 GQA 4:1 (H_q=32, H_kv=8, pos_stride=1)
       - Qwen4 Lightning Indexer D=128 GQA 4:1 (H_q=4, H_kv=1, pos_stride=4)
     comparing BF16 SDPA / BF16 Indexer, KeySketchDeflated32B, Composed Unfused, and
     Composed Inline-Fused!
  4. Live Qwen3.5-4B full-model paired ABBA decode `tok/s` (8K / 16K / 32K) comparing
     Oracle BF16, Defl240-32B, Composed Unfused, and Composed Inline-Fused (with native 4D
     zero-copy `sparse_gather_sdpa_4d_ht_metal` + zero-copy middle-slice inline carrier!).

Releases `/tmp/m4_gpu_validation.lock` cleanly between phases so sibling jobs never starve.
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
import fused_carrier_metal as fcm  # noqa: E402
import gw_1bit_kv_attn as gw  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402


# ---------------------------------------------------------------------------
# Phase 1: 16K / 32K / 64K / 128K Paired ABBA Metal Scaling (D=256 & D=128)
# ---------------------------------------------------------------------------

def run_scaling_16k_to_128k_fused() -> dict[str, Any]:
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    lengths = [16384, 32768, 65536, 131072]
    top_k = 512
    d256_rows: list[dict[str, Any]] = []
    d128_rows: list[dict[str, Any]] = []

    with cu.gpu_lock("exp3b_fused_carrier_scaling_16k_128k") as lk:
        swap_start = kvc.get_swap_used_mib()
        # 1. D=256, H_q=16, H_kv=2 (GQA 8:1, Qwen4 QSA geometry)
        scale256 = 1.0 / math.sqrt(256.0)
        for seq_len in lengths:
            q_bf16 = mx.random.normal((16, 256)).astype(mx.bfloat16)
            q_sdpa = q_bf16.reshape(1, 16, 1, 256)
            k_bf16 = mx.random.normal((2, seq_len, 256)).astype(mx.bfloat16)
            v_bf16 = mx.random.normal((2, seq_len, 256)).astype(mx.bfloat16)
            k_sdpa = k_bf16[None]
            v_sdpa = v_bf16[None]

            keys_u64 = mx.random.randint(0, 1 << 30, shape=(2, seq_len, 4), dtype=mx.int32).astype(mx.uint64)
            mus_mx = mx.random.normal((2, 256)).astype(mx.float32)
            e0s_mx = mx.random.normal((2, 256)).astype(mx.float32)
            c_pre_mx = mx.random.normal((2, 256)).astype(mx.float32)
            sh_mx = mx.ones((2,), dtype=mx.float32)
            reff240 = mx.random.normal((2, 240, 256)).astype(mx.float16)
            qp240, qm240, qab240 = fcm.q_composed_defl256_prep_metal(
                q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240
            )
            rcs_mx = mx.array(kvc.precompute_rope_cs_np(np.arange(seq_len, dtype=np.float32)), dtype=mx.float32)
            mx.eval(
                q_bf16, q_sdpa, k_bf16, v_bf16, keys_u64, mus_mx, e0s_mx,
                c_pre_mx, sh_mx, reff240, qp240, qm240, qab240, rcs_mx,
            )

            fn_sdpa = lambda _: mx.fast.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, scale=scale256)
            fn_d240_sc = lambda _: h1.score_defl256_metal(qp240, qm240, keys_u64, None, 240)
            fn_unfused_sc = lambda _: (
                h1.score_defl256_metal(qp240, qm240, keys_u64, None, 240)
                + kvc.carrier_rope_scores_mlx(q_bf16, c_pre_mx, rcs_mx, gqa_ratio=8)
            )
            fn_fused_sc = lambda _: fcm.score_composed_defl256_metal(
                qp240, qm240, qab240, keys_u64, variant="spectral_split"
            )

            def fn_d240_e2e(_):
                qp, qm = h1.q_defl256_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, 240)
                sc = h1.score_defl256_metal(qp, qm, keys_u64, None, 240)
                surv = gw._shortlist_indices(sc, top_k=top_k, shared_kv=True)
                return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

            def fn_comp_unfused_e2e(_):
                qp, qm = h1.q_defl256_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff240, 240)
                sc = h1.score_defl256_metal(qp, qm, keys_u64, None, 240)
                sc = sc + kvc.carrier_rope_scores_mlx(q_bf16, c_pre_mx, rcs_mx, gqa_ratio=8)
                surv = gw._shortlist_indices(sc, top_k=top_k, shared_kv=True)
                return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

            def fn_comp_fused_e2e(_):
                qp, qm, qab = fcm.q_composed_defl256_prep_metal(
                    q_bf16, mus_mx, e0s_mx, sh_mx, reff240, c_pre_mx, 240
                )
                sc = fcm.score_composed_defl256_metal(qp, qm, qab, keys_u64, variant="spectral_split")
                surv = gw._shortlist_indices(sc, top_k=top_k, shared_kv=True)
                return gw.sparse_gather_sdpa_metal(q_bf16, k_bf16, v_bf16, surv, num_splits=4)

            # Warm GPU clock before paired sampling
            for _ in range(6):
                mx.eval(fn_sdpa(0), fn_comp_fused_e2e(0))
            cu.mx_sync()

            abba_sc_d240_vs_fused = cu.abba_bench(fn_d240_sc, fn_fused_sc, chain_ops=4, warmup=3, iters=12, pairs=3)
            abba_sc_unf_vs_fused = cu.abba_bench(fn_unfused_sc, fn_fused_sc, chain_ops=4, warmup=3, iters=12, pairs=3)
            abba_d240_sdpa = cu.abba_bench(fn_sdpa, fn_d240_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)
            abba_unf_sdpa = cu.abba_bench(fn_sdpa, fn_comp_unfused_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)
            abba_fus_sdpa = cu.abba_bench(fn_sdpa, fn_comp_fused_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)
            abba_fus_vs_unf = cu.abba_bench(fn_comp_unfused_e2e, fn_comp_fused_e2e, chain_ops=2, warmup=3, iters=12, pairs=3)

            bf16_k_mb = round((2 * seq_len * 256 * 2) / 1e6, 3)
            sketch_k_mb = round((2 * seq_len * 32) / 1e6, 3)
            rope_cs_mb = round((seq_len * 64 * 4) / 1e6, 3)

            d256_rows.append({
                "head_dim": 256,
                "H_q": 16,
                "H_kv": 2,
                "GQA": 8,
                "seq_len": seq_len,
                "bf16_k_mb_per_layer": bf16_k_mb,
                "sketch_k_mb_per_layer": sketch_k_mb,
                "eliminated_rope_cs_read_mb": rope_cs_mb,
                "k_compression_ratio": round(bf16_k_mb / sketch_k_mb, 2),
                "score_pipe4_defl240_us": abba_sc_d240_vs_fused["a_med_us"],
                "score_pipe4_composed_unfused_us": abba_sc_unf_vs_fused["a_med_us"],
                "score_pipe4_composed_fused_us": abba_sc_d240_vs_fused["b_med_us"],
                "score_fused_vs_unfused_speedup": abba_sc_unf_vs_fused["speedup"],
                "score_carrier_inline_delta_us": round(abba_sc_d240_vs_fused["b_med_us"] - abba_sc_d240_vs_fused["a_med_us"], 3),
                "e2e_bf16_sdpa_us": abba_fus_sdpa["a_med_us"],
                "e2e_defl240_32b_us": abba_d240_sdpa["b_med_us"],
                "e2e_composed_unfused_us": abba_unf_sdpa["b_med_us"],
                "e2e_composed_fused_us": abba_fus_sdpa["b_med_us"],
                "e2e_defl240_vs_bf16_speedup": abba_d240_sdpa["speedup"],
                "e2e_composed_unfused_vs_bf16_speedup": abba_unf_sdpa["speedup"],
                "e2e_composed_fused_vs_bf16_speedup": abba_fus_sdpa["speedup"],
                "e2e_composed_fused_vs_bf16_pairs": abba_fus_sdpa["pair_speedups"],
                "e2e_composed_fused_vs_unfused_speedup": abba_fus_vs_unf["speedup"],
                "e2e_composed_fused_vs_unfused_pairs": abba_fus_vs_unf["pair_speedups"],
                "os_peak_phys_gib": round(abba_fus_sdpa["os_peak_phys_gb"] * 1e9 / (1024.0 ** 3), 4),
                "mlx_peak_gb": round(max(abba_fus_sdpa["a_mlx_peak_gb"], abba_fus_sdpa["b_mlx_peak_gb"]), 4),
                "swap_delta_mib": round(max(0.0, kvc.get_swap_used_mib() - swap_start), 2),
            })
            print(
                f"[D=256 L={seq_len:6d}] BF16={abba_fus_sdpa['a_med_us']:7.1f}us | "
                f"Defl240={abba_d240_sdpa['b_med_us']:6.1f}us ({abba_d240_sdpa['speedup']:.2f}x) | "
                f"Unfused={abba_unf_sdpa['b_med_us']:6.1f}us ({abba_unf_sdpa['speedup']:.2f}x) | "
                f"Fused={abba_fus_sdpa['b_med_us']:6.1f}us ({abba_fus_sdpa['speedup']:.2f}x, {abba_fus_vs_unf['speedup']:.2f}x vs unfused)"
            )
            del q_bf16, q_sdpa, k_bf16, v_bf16, k_sdpa, v_sdpa
            del keys_u64, mus_mx, e0s_mx, c_pre_mx, sh_mx, reff240, qp240, qm240, qab240, rcs_mx
            mx.clear_cache()

        # 2. D=128 GQA 4:1: Llama (H_q=32, H_kv=8, stride=1) AND Qwen4 Lightning Indexer (H_q=4, H_kv=1, stride=4)
        scale128 = 1.0 / math.sqrt(128.0)
        for h_q, h_kv, p_stride, geom_tag in [
            (32, 8, 1, "llama_d128_gqa4"),
            (4, 1, 4, "qwen4_indexer_d128_gqa4"),
        ]:
            gqa = h_q // h_kv
            for seq_len in lengths:
                q_bf16 = mx.random.normal((h_q, 128)).astype(mx.bfloat16)
                q_sdpa = q_bf16.reshape(1, h_q, 1, 128)
                k_bf16 = mx.random.normal((1, h_kv, seq_len, 128)).astype(mx.bfloat16)
                v_bf16 = mx.random.normal((1, h_kv, seq_len, 128)).astype(mx.bfloat16)
                keys_u64 = mx.random.randint(0, 1 << 30, shape=(h_kv, seq_len, 4), dtype=mx.int32).astype(mx.uint64)
                mus_mx = mx.random.normal((h_kv, 128)).astype(mx.float32)
                e0s_mx = mx.random.normal((h_kv, 128)).astype(mx.float32)
                c_pre_mx = mx.random.normal((h_kv, 128)).astype(mx.float32)
                sh_mx = mx.ones((h_kv,), dtype=mx.float32)
                reff_mx = mx.random.normal((h_kv, 127, 128)).astype(mx.float16)
                qp_d, qm_d, qab_d = fcm.q_composed_defl128_prep_metal(
                    q_bf16, mus_mx, e0s_mx, sh_mx, reff_mx, c_pre_mx
                )
                rcs_mx = mx.array(
                    kvc.precompute_rope_cs_np(np.arange(seq_len, dtype=np.float32) * float(p_stride)),
                    dtype=mx.float32,
                )
                mx.eval(
                    q_bf16, q_sdpa, k_bf16, v_bf16, keys_u64, mus_mx, e0s_mx,
                    c_pre_mx, sh_mx, reff_mx, qp_d, qm_d, qab_d, rcs_mx,
                )

                fn_sdpa = lambda _: mx.fast.scaled_dot_product_attention(q_sdpa, k_bf16, v_bf16, scale=scale128)

                def fn_defl_full(_):
                    qp, qm = h1.q_defl128_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff_mx)
                    return h1.score_defl128_metal(qp, qm, keys_u64)

                def fn_comp_unf_full(_):
                    qp, qm = h1.q_defl128_prep_metal(q_bf16, mus_mx, e0s_mx, sh_mx, reff_mx)
                    sc = h1.score_defl128_metal(qp, qm, keys_u64)
                    return sc + kvc.carrier_rope_scores_mlx(q_bf16, c_pre_mx, rcs_mx, gqa_ratio=gqa)

                def fn_comp_fus_full(_):
                    qp, qm, qab = fcm.q_composed_defl128_prep_metal(
                        q_bf16, mus_mx, e0s_mx, sh_mx, reff_mx, c_pre_mx
                    )
                    return fcm.score_composed_defl128_metal(
                        qp, qm, qab, keys_u64, variant="phasor_tile4", pos_stride=p_stride
                    )

                ab_defl = cu.abba_bench(fn_sdpa, fn_defl_full, chain_ops=4, warmup=3, iters=12, pairs=3)
                ab_unf = cu.abba_bench(fn_sdpa, fn_comp_unf_full, chain_ops=4, warmup=3, iters=12, pairs=3)
                ab_fus = cu.abba_bench(fn_sdpa, fn_comp_fus_full, chain_ops=4, warmup=3, iters=12, pairs=3)
                ab_fus_vs_unf = cu.abba_bench(fn_comp_unf_full, fn_comp_fus_full, chain_ops=4, warmup=3, iters=12, pairs=3)

                bf16_k_mb = round((h_kv * seq_len * 128 * 2) / 1e6, 3)
                sketch_k_mb = round((h_kv * seq_len * 32) / 1e6, 3)

                row128: dict[str, Any] = {
                    "geometry": geom_tag,
                    "head_dim": 128,
                    "H_q": h_q,
                    "H_kv": h_kv,
                    "GQA": gqa,
                    "pos_stride": p_stride,
                    "seq_len": seq_len,
                    "bf16_k_mb_per_layer": bf16_k_mb,
                    "sketch_k_mb_per_layer": sketch_k_mb,
                    "k_compression_ratio": round(bf16_k_mb / sketch_k_mb, 2),
                    "pipe4_bf16_sdpa_us": ab_fus["a_med_us"],
                    "pipe4_defl128_qprep_score_us": ab_defl["b_med_us"],
                    "pipe4_composed_unfused_us": ab_unf["b_med_us"],
                    "pipe4_composed_fused_us": ab_fus["b_med_us"],
                    "pipe4_defl128_vs_bf16_speedup": ab_defl["speedup"],
                    "pipe4_composed_unfused_vs_bf16_speedup": ab_unf["speedup"],
                    "pipe4_composed_fused_vs_bf16_speedup": ab_fus["speedup"],
                    "pipe4_composed_fused_vs_bf16_pairs": ab_fus["pair_speedups"],
                    "pipe4_composed_fused_vs_unfused_speedup": ab_fus_vs_unf["speedup"],
                    "os_peak_phys_gib": round(ab_fus["os_peak_phys_gb"] * 1e9 / (1024.0 ** 3), 4),
                    "mlx_peak_gb": round(max(ab_fus["a_mlx_peak_gb"], ab_fus["b_mlx_peak_gb"]), 4),
                    "swap_delta_mib": round(max(0.0, kvc.get_swap_used_mib() - swap_start), 2),
                }

                # For Qwen4 Indexer, also compare directly against native BF16 Indexer GEMV + ReLU sum!
                if geom_tag == "qwen4_indexer_d128_gqa4":
                    k_pool_t = k_bf16[0, 0].T  # (128, seq_len)
                    mx.eval(k_pool_t)
                    fn_bf16_idx = lambda _: mx.sum(mx.maximum((q_bf16.astype(mx.float32) @ k_pool_t.astype(mx.float32)), 0.0), axis=0) * scale128
                    fn_fus_idx = lambda _: mx.sum(mx.maximum(fn_comp_fus_full(0), 0.0), axis=0) * scale128
                    ab_idx = cu.abba_bench(fn_bf16_idx, fn_fus_idx, chain_ops=4, warmup=3, iters=12, pairs=3)
                    row128["pipe4_native_bf16_indexer_relu_us"] = ab_idx["a_med_us"]
                    row128["pipe4_composed_fused_indexer_relu_us"] = ab_idx["b_med_us"]
                    row128["pipe4_fused_vs_native_bf16_indexer_speedup"] = ab_idx["speedup"]
                    del k_pool_t

                d128_rows.append(row128)
                print(
                    f"[{geom_tag:23s} L={seq_len:6d}] BF16_SDPA={ab_fus['a_med_us']:7.1f}us | "
                    f"Defl128={ab_defl['b_med_us']:6.1f}us ({ab_defl['speedup']:.2f}x) | "
                    f"Unfused={ab_unf['b_med_us']:6.1f}us ({ab_unf['speedup']:.2f}x) | "
                    f"Fused={ab_fus['b_med_us']:6.1f}us ({ab_fus['speedup']:.2f}x, {ab_fus_vs_unf['speedup']:.2f}x vs unfused)"
                )
                del q_bf16, q_sdpa, k_bf16, v_bf16, keys_u64, mus_mx, e0s_mx, c_pre_mx, sh_mx, reff_mx
                del qp_d, qm_d, qab_d, rcs_mx
                mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    return {
        "d256_qwen4_gqa8": d256_rows,
        "d128_gqa4": d128_rows,
        "lock": lk,
        "memory": mem,
    }


# ---------------------------------------------------------------------------
# Phase 2: Live Qwen3.5-4B Full-Model Paired ABBA Decode tok/s (8K / 16K / 32K)
# ---------------------------------------------------------------------------

def run_qwen35_4b_live_fused_abba(lengths: list[int] | None = None, prefill_len: int = 2048) -> dict[str, Any]:
    from fast_qwen3.engine import FastQwen3Engine
    from fast_qwen3.kernels import fused_sigmoid_attn_gate
    from fast_qwen3.model import DeltaSlotCache, FullAttentionLayer, GrowingKVCache

    if lengths is None:
        lengths = [8192, 16384, 32768]

    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    rows: list[dict[str, Any]] = []
    real_layer_parity: list[dict[str, Any]] = []

    with cu.gpu_lock("exp3b_qwen35_4b_live_fused_abba") as lk:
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
            cases = e2_old.build_eval_cases(eng.tokenizer, lengths, n_nolima=1, n_mqar=0)
            sinks_arr = mx.arange(e2_lf.N_SINKS, dtype=mx.int32)
            mx.eval(sinks_arr)

            orig_call = FullAttentionLayer.__call__
            ctrl: dict[str, Any] = {
                "mode": "oracle",
                "codec": "oracle_bf16",
                "k_mid": 368,
                "shared_kv": True,
                "k_pre_chunks": {},
                "sketches": {},
                "rope_cs_mx": None,
                "hay_mid_end": 0,
            }

            def _score_and_select(bundle, codec: str, q_2d: mx.array, rcs_mid, hay_mid_end: int, cur_end: int, k_mid: int, h_kv: int, shared_kv: bool):
                h_q = int(q_2d.shape[0])
                local_1d = mx.arange(hay_mid_end, cur_end, dtype=mx.int32)
                n_rows = h_kv if shared_kv else h_q
                sinks_2d = mx.broadcast_to(sinks_arr[None, :], (n_rows, e2_lf.N_SINKS))
                local_2d = mx.broadcast_to(local_1d[None, :], (n_rows, int(local_1d.shape[0])))

                if codec == "composed_fused":
                    qp, qm, qab = fcm.q_composed_defl256_prep_metal(
                        q_2d, bundle.comp_mus_mx, bundle.comp_e0s_mx, bundle.comp_sh_mx,
                        bundle.comp_reff_mx, bundle.c_pre_mx, 240,
                    )
                    mid_sc = fcm.score_composed_defl256_metal(
                        qp, qm, qab, bundle.comp_u64_mx,
                        variant="spectral_split",
                        start_idx=e2_lf.N_SINKS,
                        out_len=hay_mid_end - e2_lf.N_SINKS,
                        pos_offset=e2_lf.N_SINKS,
                        pos_stride=1,
                    )
                else:
                    mid_sc = bundle.score_middle_gpu(codec, q_2d, rcs_mid, e2_lf.N_SINKS, hay_mid_end)

                if shared_kv:
                    gqa = h_q // h_kv
                    sc_g = mid_sc.reshape(h_kv, gqa, -1)
                    kv_sc = mx.max(sc_g - mx.max(sc_g, axis=-1, keepdims=True), axis=1)
                    top_m = mx.argpartition(-kv_sc, kth=k_mid - 1, axis=-1)[:, :k_mid].astype(mx.int32) + e2_lf.N_SINKS
                else:
                    top_m = mx.argpartition(-mid_sc, kth=k_mid - 1, axis=-1)[:, :k_mid].astype(mx.int32) + e2_lf.N_SINKS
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
                else:
                    end_pos = cache._write_bf16(k, v)
                    hay_mid_end = int(ctrl["hay_mid_end"])
                    k_mid = int(ctrl["k_mid"])
                    bundle = ctrl["sketches"][lid]
                    rcs_mid = ctrl["rope_cs_mx"][e2_lf.N_SINKS:hay_mid_end] if ctrl["rope_cs_mx"] is not None else None
                    q_2d = q[0, :, 0, :].astype(mx.bfloat16)
                    surv = _score_and_select(
                        bundle, ctrl["codec"], q_2d, rcs_mid,
                        hay_mid_end, end_pos, k_mid, self_attn.num_kv_heads, bool(ctrl["shared_kv"]),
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
                    ctrl["rope_cs_mx"] = mx.array(rope_cs_np, dtype=mx.float32)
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

                    # Real-KV parity verification on layer 3 (unfused vs inline-fused!)
                    b0 = sketches[full_layers[0]]
                    q_test = mx.random.normal((16, 256)).astype(mx.bfloat16)
                    rcs_mid = ctrl["rope_cs_mx"][e2_lf.N_SINKS:ctrl["hay_mid_end"]]
                    sc_unf = b0.score_middle_gpu("composed_carrier_defl240_32b", q_test, rcs_mid, e2_lf.N_SINKS, ctrl["hay_mid_end"])
                    qp_t, qm_t, qab_t = fcm.q_composed_defl256_prep_metal(
                        q_test, b0.comp_mus_mx, b0.comp_e0s_mx, b0.comp_sh_mx, b0.comp_reff_mx, b0.c_pre_mx, 240
                    )
                    sc_fus = fcm.score_composed_defl256_metal(
                        qp_t, qm_t, qab_t, b0.comp_u64_mx,
                        variant="spectral_split", start_idx=e2_lf.N_SINKS,
                        out_len=ctrl["hay_mid_end"] - e2_lf.N_SINKS, pos_offset=e2_lf.N_SINKS,
                    )
                    mx.eval(sc_unf, sc_fus)
                    mad_real = float(np.max(np.abs(np.array(sc_unf) - np.array(sc_fus))))
                    real_layer_parity.append({"seq_len": tlen, "layer": full_layers[0], "unfused_vs_fused_max_abs_diff": mad_real})

                    def _fixed_q3(mode_s: str, codec_s: str, k_mid_s: int, sh_kv: bool) -> float:
                        _rest_gdn(cache, gdn_snap, n_prompt)
                        ctrl["mode"] = mode_s; ctrl["codec"] = codec_s; ctrl["k_mid"] = k_mid_s; ctrl["shared_kv"] = sh_kv
                        tok = 100
                        for _ in range(4):
                            hw = eng.model.forward_hidden(mx.array([[tok]], dtype=mx.int32), cache)
                            lgw = eng.model.project_logits(hw); mx.eval(lgw)
                            tok = int(mx.argmax(lgw[0, 0]).item())
                        cu.mx_sync()
                        t0 = time.perf_counter()
                        for _ in range(n_steps):
                            hs = eng.model.forward_hidden(mx.array([[tok]], dtype=mx.int32), cache)
                            lgs = eng.model.project_logits(hs); mx.eval(lgs)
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

                    cfg_ora = ("oracle", "oracle_bf16", 0, False)
                    cfg_d240_kv = ("sketch", "defl240_q4_32b", 368, True)
                    cfg_unf_kv = ("sketch", "composed_carrier_defl240_32b", 368, True)
                    cfg_fus_kv = ("sketch", "composed_fused", 368, True)
                    cfg_fus_q = ("sketch", "composed_fused", 368, False)

                    o1, d_kv, r_d_kv = _abba_pair(cfg_ora, cfg_d240_kv)
                    o2, u_kv, r_u_kv = _abba_pair(cfg_ora, cfg_unf_kv)
                    o3, f_kv, r_f_kv = _abba_pair(cfg_ora, cfg_fus_kv)
                    o4, f_q, r_f_q = _abba_pair(cfg_ora, cfg_fus_q)
                    u_h2h, f_h2h, r_f_vs_u = _abba_pair(cfg_unf_kv, cfg_fus_kv)

                    row = {
                        "seq_len": tlen,
                        "actual_prompt_tokens": n_prompt,
                        "oracle_bf16_tps": round(float(np.median([o1, o2, o3, o4])), 2),
                        "defl240_32b_k512_perKV_tps": d_kv,
                        "defl240_32b_k512_perKV_vs_bf16": r_d_kv,
                        "composed_unfused_k512_perKV_tps": u_kv,
                        "composed_unfused_k512_perKV_vs_bf16": r_u_kv,
                        "composed_fused_k512_perKV_tps": f_kv,
                        "composed_fused_k512_perKV_vs_bf16": r_f_kv,
                        "composed_fused_k512_perQ_tps": f_q,
                        "composed_fused_k512_perQ_vs_bf16": r_f_q,
                        "h2h_unfused_tps": u_h2h,
                        "h2h_fused_tps": f_h2h,
                        "h2h_fused_vs_unfused_speedup": r_f_vs_u,
                    }
                    rows.append(row)
                    print(f"[Qwen3.5-4B Live L={tlen:5d}] {row}")

                    del cache, gdn_snap, sketches
                    ctrl["sketches"] = {}
                    ctrl["rope_cs_mx"] = None
                    mx.clear_cache()

            finally:
                FullAttentionLayer.__call__ = orig_call
        finally:
            eng.close()
            del eng
            gc.collect()
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    return {
        "model_id": "Qwen3.5-4B-MLX-4bit",
        "real_layer_parity": real_layer_parity,
        "abba_decode_tps": rows,
        "lock": lk,
        "memory": mem,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        default=str(kvc.OUT_ROOT / "exp3b_fused_carrier_scaling.json"),
    )
    args = p.parse_args()

    t0 = time.perf_counter()
    print("=== [1/3] Unit Parity, Dynamic-State Invariance & 4-Way Variant Shootout ===")
    unit_res = fcm.run_unit_parity_and_variant_shootout()

    print("\n=== [2/3] 16K-128K Paired ABBA Metal Scaling (D=256 & D=128) ===")
    scale_res = run_scaling_16k_to_128k_fused()

    print("\n=== [3/3] Live Qwen3.5-4B Full-Model Paired ABBA Decode tok/s (8K / 16K / 32K) ===")
    live_res = run_qwen35_4b_live_fused_abba([8192, 16384, 32768])

    out = {
        "experiment": "exp3b_fused_carrier_scaling",
        "promoted_kernel": {"d256_gqa8": "spectral_split", "d128_gqa4": "phasor_tile4"},
        "wall_s": round(time.perf_counter() - t0, 2),
        "unit_parity_and_variants": unit_res,
        "metal_abba_scaling_16k_128k": scale_res,
        "live_qwen35_4b_abba_decode": live_res,
    }
    cu.save_json(Path(args.out), out)
    print(f"\nSaved {args.out} (total wall={out['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
