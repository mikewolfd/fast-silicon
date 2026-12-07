#!/usr/bin/env python3
"""`fs-am7h` Benchmark: 64-Pair Full-RoPE Inline-Fused Carrier Metal Kernel (Llama-3.1-8B D=128).

Verifies:
  1. Exact parity (<= 2e-5 vs FP64 reference trig) across odd L=16,387, 65,536, and 131,072
     for BOTH `spectral_split` (64-pair midpoint cubic) and `phasor_tile4` (64-pair tiled recurrence),
     plus zero-query edge = 0.0 and exact 0.0 rolling-ring `positions[t]` / prefix-reuse drift.
  2. Paired ABBA scaling across L in {16K, 32K, 64K, 128K} (Llama-3.1-8B D=128, H_q=32, H_kv=8, GQA 4:1)
     comparing BF16 SDPA, standalone KeySketchDeflated32B, Unfused Composed (512 B/tok FP32 rope_cs!),
     Inline-Fused `phasor_tile4` (64-pair), and Inline-Fused `spectral_split` (64-pair).
  3. Optional `--live-llama` flag (for M4 Pro where `hf_scratch_cache/llama31_8b_4bit` is cached)
     running live full-model Llama-3.1-8B 8K/16K/32K paired ABBA decode tok/s vs FP16 & unfused!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

import mlx.core as mx
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

TRACK1_DIR = Path(__file__).resolve().parent.parent
if TRACK1_DIR.exists() and str(TRACK1_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK1_DIR))

import common_utils as cu  # noqa: E402
import h1_fs4ihr_deflated as h1  # noqa: E402
import kv_codecs as kvc  # noqa: E402
import fused_carrier_llama64_metal as f64  # noqa: E402


def _make_d128_bundle(h_q: int, h_kv: int, seq_len: int, seed: int = 2026) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    keys_u64 = rng.integers(0, (1 << 64) - 1, size=(h_kv, seq_len, 4), dtype=np.uint64)
    # Keep k.y bit 63 = 0 matching KeySketchDeflated32B layout
    keys_u64[:, :, 1] &= np.uint64((1 << 63) - 1)
    mus = rng.standard_normal((h_kv, 128)).astype(np.float32) * 0.2
    e0s = rng.standard_normal((h_kv, 128)).astype(np.float32)
    e0s /= np.linalg.norm(e0s, axis=-1, keepdims=True)
    s_heads = np.full((h_kv,), 0.25, dtype=np.float32)
    r_eff = np.stack([cu.sample_haar_orthogonal(128, rng)[:127] for _ in range(h_kv)], axis=0).astype(np.float16)
    c_pre = rng.standard_normal((h_kv, 128)).astype(np.float32) * 0.4
    q_f32 = rng.standard_normal((h_q, 128)).astype(np.float32) * 0.5
    q_f32[-1] = 0.0  # explicit zero-query edge guard!
    return {
        "keys_u64_mx": mx.array(keys_u64, dtype=mx.uint64),
        "mus_mx": mx.array(mus, dtype=mx.float32),
        "e0s_mx": mx.array(e0s, dtype=mx.float32),
        "s_heads_mx": mx.array(s_heads, dtype=mx.float32),
        "r_eff_mx": mx.array(r_eff, dtype=mx.float16),
        "c_pre_mx": mx.array(c_pre, dtype=mx.float32),
        "q_f16_mx": mx.array(q_f32, dtype=mx.float16),
        "c_pre_np": c_pre,
    }


def _unfused_carrier_scores_llama64_mlx(
    q_2d: mx.array,
    c_pre_f32: mx.array,
    rope_cs_128: mx.array,
    gqa: int,
) -> mx.array:
    q32 = q_2d.astype(mx.float32)
    c_rep = mx.repeat(c_pre_f32, gqa, axis=0)
    qa, qb = q32[:, :64], q32[:, 64:128]
    ca, cb = c_rep[:, :64], c_rep[:, 64:128]
    ab = mx.concatenate([qa * ca + qb * cb, qb * ca - qa * cb], axis=-1)
    return mx.matmul(ab, rope_cs_128.T)


def run_parity_and_invariance() -> dict[str, Any]:
    results: dict[str, Any] = {}
    for label, l_len, start_idx, out_len, pos_offset in [
        ("L16387_odd_full", 16387, 0, 16387, 0),
        ("L16387_odd_midslice", 16387, 16, 16243, 16),
        ("L65536", 65536, 0, 65536, 0),
        ("L131072", 131072, 0, 131072, 0),
    ]:
        b = _make_d128_bundle(h_q=32, h_kv=8, seq_len=l_len, seed=77 + l_len)
        mx.eval(
            b["keys_u64_mx"], b["mus_mx"], b["e0s_mx"], b["s_heads_mx"],
            b["r_eff_mx"], b["c_pre_mx"], b["q_f16_mx"],
        )
        # Reference: standalone Defl128 Metal + FP64-trig carrier reference!
        qp_base, qm_base = h1.q_defl128_prep_metal(
            b["q_f16_mx"], b["mus_mx"], b["e0s_mx"], b["s_heads_mx"], b["r_eff_mx"]
        )
        sc_base = h1.score_defl128_metal(qp_base, qm_base, b["keys_u64_mx"])[:, start_idx : start_idx + out_len]
        mx.eval(sc_base)
        q_np = np.array(b["q_f16_mx"].astype(mx.float32))
        pos_np = np.arange(pos_offset, pos_offset + out_len, dtype=np.float64)
        rcs_f64 = f64.llama31_exact_rope_cs_f64(pos_np)
        car_ref = np.zeros((32, out_len), dtype=np.float32)
        for kv_h in range(8):
            car_ref[kv_h * 4 : (kv_h + 1) * 4] = f64.llama31_carrier_scores_np(
                q_np[kv_h * 4 : (kv_h + 1) * 4], b["c_pre_np"][kv_h], rcs_f64
            )
        ref = np.array(sc_base) + car_ref

        qp, qm, qab = f64.q_composed_defl128_llama64_prep_metal(
            b["q_f16_mx"], b["mus_mx"], b["e0s_mx"], b["s_heads_mx"], b["r_eff_mx"], b["c_pre_mx"]
        )
        entry = {}
        for var in ("spectral_split", "phasor_tile4", "direct_sfu"):
            got = f64.score_composed_defl128_llama64_metal(
                qp, qm, qab, b["keys_u64_mx"],
                variant=var, start_idx=start_idx, out_len=out_len, pos_offset=pos_offset,
            )
            mx.eval(got)
            got_np = np.array(got)
            diff = float(np.max(np.abs(got_np - ref)))
            z_diff = float(np.max(np.abs(got_np[-1])))
            entry[var] = {
                "max_abs_diff_vs_f64_trig": diff,
                "zero_query_max_abs": z_diff,
                "passed": (diff <= 2e-5 and z_diff == 0.0),
            }
        results[label] = entry
        del b
        gc.collect()
        mx.clear_cache()

    # Dynamic-state invariance: rolling ring eviction (positions[t]) & prefix-cache reuse
    b = _make_d128_bundle(h_q=32, h_kv=8, seq_len=8192, seed=999)
    qp, qm, qab = f64.q_composed_defl128_llama64_prep_metal(
        b["q_f16_mx"], b["mus_mx"], b["e0s_mx"], b["s_heads_mx"], b["r_eff_mx"], b["c_pre_mx"]
    )
    # Non-contiguous surviving positions after evicting middle [1000..3000) and appending [8192..9192)
    surv_pos = np.concatenate([np.arange(0, 1000), np.arange(3000, 8192)]).astype(np.int32)
    keys_ring = b["keys_u64_mx"][:, mx.array(surv_pos, dtype=mx.int32), :]
    sc_ring = f64.score_composed_defl128_llama64_metal(
        qp, qm, qab, keys_ring, positions=mx.array(surv_pos, dtype=mx.uint32)
    )
    sc_clean_direct = f64.score_composed_defl128_llama64_metal(
        qp, qm, qab, b["keys_u64_mx"], variant="direct_sfu"
    )[:, mx.array(surv_pos, dtype=mx.int32)]
    # Prefix reuse: Branch A (len=4096) vs Branch B (len=8192 sharing [0..4096))
    sc_pref_a = f64.score_composed_defl128_llama64_metal(
        qp, qm, qab, b["keys_u64_mx"][:, :4096, :], variant="spectral_split"
    )
    sc_pref_b = f64.score_composed_defl128_llama64_metal(
        qp, qm, qab, b["keys_u64_mx"], variant="spectral_split"
    )[:, :4096]
    mx.eval(sc_ring, sc_clean_direct, sc_pref_a, sc_pref_b)
    ring_diff = float(mx.max(mx.abs(sc_ring - sc_clean_direct)).item())
    pref_diff = float(mx.max(mx.abs(sc_pref_a - sc_pref_b)).item())
    results["dynamic_state_invariance"] = {
        "rolling_ring_gpu_max_abs_diff": ring_diff,
        "prefix_cache_spectral_split_max_abs_diff": pref_diff,
        "passed": (ring_diff == 0.0 and pref_diff == 0.0),
    }
    return results


def _time_pipe4(fn, warmup: int = 4, iters: int = 12) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        outs = [fn() for _ in range(4)]
        mx.eval(*outs)
        mx.synchronize()
        times.append((time.perf_counter() - t0) * 1e6 / 4.0)
    return float(statistics.median(times))


def _abba_pipe4(fn_a, fn_b, pairs: int = 3) -> tuple[float, float, float, list[float]]:
    a_meds, b_meds, ratios = [], [], []
    for _ in range(pairs):
        ta1 = _time_pipe4(fn_a)
        tb1 = _time_pipe4(fn_b)
        tb2 = _time_pipe4(fn_b)
        ta2 = _time_pipe4(fn_a)
        ma = 0.5 * (ta1 + ta2)
        mb = 0.5 * (tb1 + tb2)
        a_meds.append(ma)
        b_meds.append(mb)
        ratios.append(ma / mb)
    return (
        float(statistics.median(a_meds)),
        float(statistics.median(b_meds)),
        float(statistics.median(ratios)),
        [round(r, 4) for r in ratios],
    )


def run_scaling_16k_128k() -> list[dict[str, Any]]:
    rows = []
    scale = 1.0 / math.sqrt(128.0)
    for seq_len in (16384, 32768, 65536, 131072):
        mx.reset_peak_memory()
        swap0 = kvc.get_swap_used_mib()
        b = _make_d128_bundle(h_q=32, h_kv=8, seq_len=seq_len, seed=500 + seq_len)
        k_bf16 = mx.random.normal((1, 8, seq_len, 128)).astype(mx.bfloat16)
        v_bf16 = mx.random.normal((1, 8, seq_len, 128)).astype(mx.bfloat16)
        q_bf16_4d = b["q_f16_mx"].astype(mx.bfloat16).reshape(1, 32, 1, 128)
        rope_cs_mx = mx.array(
            f64.llama31_exact_rope_cs_f64(np.arange(seq_len, dtype=np.float64)), dtype=mx.float32
        )
        mx.eval(
            b["keys_u64_mx"], b["mus_mx"], b["e0s_mx"], b["s_heads_mx"],
            b["r_eff_mx"], b["c_pre_mx"], b["q_f16_mx"], k_bf16, v_bf16, q_bf16_4d, rope_cs_mx,
        )

        def fn_bf16():
            return mx.fast.scaled_dot_product_attention(q_bf16_4d, k_bf16, v_bf16, scale=scale)

        def fn_defl():
            qp, qm = h1.q_defl128_prep_metal(
                b["q_f16_mx"], b["mus_mx"], b["e0s_mx"], b["s_heads_mx"], b["r_eff_mx"]
            )
            return h1.score_defl128_metal(qp, qm, b["keys_u64_mx"])

        def fn_unf():
            qp, qm = h1.q_defl128_prep_metal(
                b["q_f16_mx"], b["mus_mx"], b["e0s_mx"], b["s_heads_mx"], b["r_eff_mx"]
            )
            sc = h1.score_defl128_metal(qp, qm, b["keys_u64_mx"])
            return sc + _unfused_carrier_scores_llama64_mlx(b["q_f16_mx"], b["c_pre_mx"], rope_cs_mx, gqa=4)

        def fn_spec():
            qp, qm, qab = f64.q_composed_defl128_llama64_prep_metal(
                b["q_f16_mx"], b["mus_mx"], b["e0s_mx"], b["s_heads_mx"], b["r_eff_mx"], b["c_pre_mx"]
            )
            return f64.score_composed_defl128_llama64_metal(qp, qm, qab, b["keys_u64_mx"], variant="spectral_split")

        def fn_phasor():
            qp, qm, qab = f64.q_composed_defl128_llama64_prep_metal(
                b["q_f16_mx"], b["mus_mx"], b["e0s_mx"], b["s_heads_mx"], b["r_eff_mx"], b["c_pre_mx"]
            )
            return f64.score_composed_defl128_llama64_metal(qp, qm, qab, b["keys_u64_mx"], variant="phasor_tile4")

        t_bf16, t_spec, sp_spec_bf16, p_spec = _abba_pipe4(fn_bf16, fn_spec)
        _, t_phasor, sp_ph_bf16, p_ph = _abba_pipe4(fn_bf16, fn_phasor)
        t_unf, t_spec2, sp_spec_unf, _ = _abba_pipe4(fn_unf, fn_spec)
        _, t_ph2, sp_ph_unf, _ = _abba_pipe4(fn_unf, fn_phasor)
        t_defl, t_spec3, sp_spec_defl, _ = _abba_pipe4(fn_defl, fn_spec)
        t_spec_h2h, t_ph_h2h, sp_spec_vs_ph, _ = _abba_pipe4(fn_phasor, fn_spec)

        mem = kvc.memory_report(swap_start_mib=swap0)
        row = {
            "seq_len": seq_len,
            "eliminated_rope_cs_read_mb": round(seq_len * 512 / 1e6, 3),
            "bf16_sdpa_us": round(t_bf16, 2),
            "defl128_us": round(t_defl, 2),
            "unfused_64p_us": round(t_unf, 2),
            "spectral_split_64p_us": round(t_spec, 2),
            "phasor_tile4_64p_us": round(t_phasor, 2),
            "spectral_split_vs_bf16_x": round(sp_spec_bf16, 3),
            "spectral_split_vs_bf16_pairs": p_spec,
            "phasor_tile4_vs_bf16_x": round(sp_ph_bf16, 3),
            "phasor_tile4_vs_bf16_pairs": p_ph,
            "spectral_split_vs_unfused_x": round(sp_spec_unf, 3),
            "phasor_tile4_vs_unfused_x": round(sp_ph_unf, 3),
            "spectral_split_vs_phasor_h2h_x": round(sp_spec_vs_ph, 3),
            "spectral_split_carrier_delta_us": round(t_spec3 - t_defl, 2),
            "os_peak_phys_gib": mem["peak_phys_footprint_gib"],
            "swap_delta_mib": mem["swap_delta_mib"],
        }
        print(
            f"[fs-am7h L={seq_len:6d}] BF16={t_bf16:6.1f} | Defl={t_defl:5.1f} | Unf={t_unf:6.1f} | "
            f"Spec64={t_spec:5.1f} ({sp_spec_bf16:.2f}x BF16, {sp_spec_unf:.2f}x unf) | "
            f"Phasor64={t_phasor:5.1f} ({sp_ph_bf16:.2f}x BF16, {sp_ph_unf:.2f}x unf) | "
            f"peak={mem['peak_phys_footprint_gib']:.2f} GiB swap=+{mem['swap_delta_mib']:.1f}",
            flush=True,
        )
        rows.append(row)
        del b, k_bf16, v_bf16, q_bf16_4d, rope_cs_mx
        gc.collect()
        mx.clear_cache()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dev = mx.device_info()
    t0 = time.perf_counter()
    with cu.gpu_lock("exp4e_am7h_llama64") as lk:
        swap0 = kvc.get_swap_used_mib()
        parity = run_parity_and_invariance()
        scaling = run_scaling_16k_128k()
        mem = kvc.memory_report(swap_start_mib=swap0)

    # Pick winner at 128K
    r128 = scaling[-1]
    winner = "spectral_split" if r128["spectral_split_64p_us"] < r128["phasor_tile4_64p_us"] else "phasor_tile4"
    out = {
        "ticket": "fs-am7h",
        "hardware": {
            "device_name": dev.get("device_name"),
            "architecture": dev.get("architecture"),
            "memory_bytes": dev.get("memory_size"),
            "macos_version": platform.mac_ver()[0],
            "mlx_version": mx.__version__,
        },
        "promoted_64pair_variant": winner,
        "parity": parity,
        "scaling_16k_128k": scaling,
        "lock": lk,
        "memory": mem,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {args.out} (winner={winner}, wall={out['wall_s']}s, peak={mem['peak_phys_footprint_gib']} GiB, swap=+{mem['swap_delta_mib']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
