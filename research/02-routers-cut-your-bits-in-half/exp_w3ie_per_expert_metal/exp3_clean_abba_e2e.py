#!/usr/bin/env python3
"""Zero-Swap Isolated-Subprocess Paired Mirror (A-B-C-D-D-C-B-A) E2E Speed Benchmark.

Why fresh subprocesses per trial?
  Holding two 35B models simultaneously in one process (~34.6 GiB) triggered host swap
  thrashing (1.8 tok/s outliers) on 48 GiB UMA when switching arms. Running each arm in
  a fresh isolated subprocess strictly caps OS peak RAM at <= 21.6 GiB with +0.0 MiB swap
  while maintaining strict mirror-order interleaving (oq3e, zipf_kkt_metal, layer_kkt, oq4e,
  oq4e, layer_kkt, zipf_kkt_metal, oq3e) to cancel thermal drift.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))
import exp_util as eu


def run_single_trial(arm: str, metal_cfg_path: str) -> dict[str, Any]:
    import mlx.core as mx
    import numpy as np
    from fast_qwen4.model import load_qwen4_model
    from fast_qwen4.tokenizer import Qwen4Tokenizer
    import exp3_qwen4_e2e_bench as e3

    swap_start = eu.read_swap_mib()
    tok = Qwen4Tokenizer(eu.QWEN4_DIR)
    prompt_str = (
        "<|im_start|>user\n"
        "Explain step by step how B-trees, LSM-trees, and hash indexes differ in write amplification, "
        "read amplification, range scan latency, and compaction overhead on modern NVMe SSDs.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    prompt_ids = tok.encode(prompt_str)
    while len(prompt_ids) < 256:
        prompt_ids = prompt_ids + tok.encode(" Include concrete engineering trade-offs and cache effects.")
    prompt_ids = prompt_ids[:256]
    prompt_np = np.asarray([prompt_ids], dtype=np.int32)
    prompt_mx = mx.array(prompt_np, dtype=mx.int32)

    d = json.loads(Path(metal_cfg_path).read_text())
    at = d.get("autotune", {})
    metal_cfg = {
        "gu_bf16_xsh": True,
        "gu_num_sgs": at.get("best_gu_b1", {}).get("num_sgs", 2),
        "gu_pairs_per_sg": at.get("best_gu_b1", {}).get("pairs_per_sg", 2),
        "dn_bf16_xsh": True,
        "dn_num_sgs": at.get("best_dn_b1", {}).get("num_sgs", 4),
        "dn_rows_per_sg": at.get("best_dn_b1", {}).get("rows_per_sg", 8),
        "b8_use_sort": at.get("b8_use_sort", False),
        "b8_m_on_x": at.get("b8_m_on_x", False),
        "fused_swiglu_kernel": True,
    }

    with eu.gpu_lock(f"clean_abba_{arm}") as lock_info:
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(256 << 20)
        mx.reset_peak_memory()

        model = load_qwen4_model(
            eu.QWEN4_DIR,
            load_mtp=False,
            ple_mmap="on",
            profile="interactive",
            cold_head=False,
            fp32_router=False,
            cold_expert_offload_ratio=0.0,
        )
        mx.synchronize()
        e3.apply_arm_in_place(model, arm, metal_cfg=metal_cfg, fp32_router=False)
        mx.synchronize()

        try:
            def _run_once(dec_steps: int) -> tuple[float, float]:
                cache = model.make_cache(len(prompt_ids) + dec_steps + 16, batch_size=1)
                mx.synchronize()
                t0 = time.perf_counter()
                h = model.forward_hidden(prompt_mx, cache, host_token_ids=prompt_np)
                _, tok_idx = model.lm_head_argmax(h[:, -1:, :])
                mx.eval(tok_idx)
                mx.synchronize()
                pre_tps = len(prompt_ids) / max(time.perf_counter() - t0, 1e-9)

                cur_id = int(tok_idx.item())
                for _ in range(2):
                    nxt_np = np.array([[cur_id]], dtype=np.int32)
                    hd = model.forward_hidden(mx.array(nxt_np, dtype=mx.int32), cache, host_token_ids=nxt_np)
                    _, tok_idx = model.lm_head_argmax(hd)
                    mx.eval(tok_idx)
                    cur_id = int(tok_idx.item())
                mx.synchronize()

                t1 = time.perf_counter()
                for _ in range(dec_steps):
                    nxt_np = np.array([[cur_id]], dtype=np.int32)
                    hd = model.forward_hidden(mx.array(nxt_np, dtype=mx.int32), cache, host_token_ids=nxt_np)
                    _, tok_idx = model.lm_head_argmax(hd)
                    mx.eval(tok_idx)
                    cur_id = int(tok_idx.item())
                mx.synchronize()
                dec_tps = dec_steps / max(time.perf_counter() - t1, 1e-9)
                del cache
                return pre_tps, dec_tps

            # 1 warmup + 3 measured repetitions inside this clean resident process
            _run_once(16)
            pre_list, dec_list = [], []
            for _ in range(3):
                pt, dt = _run_once(96)
                pre_list.append(round(pt, 2))
                dec_list.append(round(dt, 2))
            mem = eu.mem_snapshot(swap_start)
        finally:
            model.close()
            del model
            gc.collect()
            mx.clear_cache()

    return {
        "arm": arm,
        "decode_med_tok_s": round(float(np.median(dec_list)), 2),
        "prefill_med_tok_s": round(float(np.median(pre_list)), 2),
        "decode_samples": dec_list,
        "prefill_samples": pre_list,
        "mem": mem,
        "lock_info": lock_info,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-arm", type=str, default=None)
    ap.add_argument("--metal-cfg", type=str, default=str(DIR / "exp2_metal_kernel_results.json"))
    args = ap.parse_args()

    if args.worker_arm:
        r = run_single_trial(args.worker_arm, args.metal_cfg)
        print("__TRIAL_JSON__=" + json.dumps(r), flush=True)
        return

    import numpy as np

    order = ["oq3e", "zipf_kkt_metal", "layer_kkt", "oq4e", "oq4e", "layer_kkt", "zipf_kkt_metal", "oq3e"]
    trials: list[dict[str, Any]] = []
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ("oq3e", "zipf_kkt_metal", "layer_kkt", "oq4e")}

    for idx, arm in enumerate(order):
        print(f"[CleanABBA {idx+1}/{len(order)}] Running fresh subprocess for {arm}...", flush=True)
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker-arm", arm, "--metal-cfg", args.metal_cfg]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        parsed = None
        for line in proc.stdout.splitlines():
            if line.startswith("__TRIAL_JSON__="):
                parsed = json.loads(line[len("__TRIAL_JSON__="):])
        assert parsed is not None, f"Missing JSON output for {arm}:\n{proc.stdout}\n{proc.stderr}"
        trials.append(parsed)
        by_arm[arm].append(parsed)
        print(
            f"  -> {arm:16s} | decode={parsed['decode_med_tok_s']:6.2f} tok/s ({parsed['decode_samples']}) | "
            f"prefill={parsed['prefill_med_tok_s']:6.2f} tok/s | "
            f"active={parsed['mem']['mlx_active_gib']:.2f} GiB | OS_peak={parsed['mem']['peak_phys_footprint_gib']:.2f} GiB | "
            f"swap_d={parsed['mem']['swap_delta_mib']} MiB",
            flush=True,
        )

    summary = {}
    for arm in ("oq3e", "layer_kkt", "zipf_kkt_metal", "oq4e"):
        d_all = [x for t in by_arm[arm] for x in t["decode_samples"]]
        p_all = [x for t in by_arm[arm] for x in t["prefill_samples"]]
        summary[arm] = {
            "decode_med_tok_s": round(float(np.median(d_all)), 2),
            "decode_mean_tok_s": round(float(np.mean(d_all)), 2),
            "prefill_med_tok_s": round(float(np.median(p_all)), 2),
            "decode_samples": d_all,
            "prefill_samples": p_all,
            "mlx_active_gib": round(float(np.max([t["mem"]["mlx_active_gib"] for t in by_arm[arm]])), 4),
            "os_peak_gib": round(float(np.max([t["mem"]["peak_phys_footprint_gib"] for t in by_arm[arm]])), 4),
            "os_peak_gb": round(float(np.max([t["mem"]["peak_phys_footprint_gb"] for t in by_arm[arm]])), 4),
            "max_swap_delta_mib": round(float(np.max([t["mem"]["swap_delta_mib"] for t in by_arm[arm]])), 3),
        }

    q3_dec = summary["oq3e"]["decode_med_tok_s"]
    q4_dec = summary["oq4e"]["decode_med_tok_s"]
    q3_pre = summary["oq3e"]["prefill_med_tok_s"]
    q4_pre = summary["oq4e"]["prefill_med_tok_s"]
    for arm, row in summary.items():
        row["decode_lat_ratio_vs_oq3e"] = round(q3_dec / max(row["decode_med_tok_s"], 1e-9), 4)
        row["decode_lat_ratio_vs_oq4e"] = round(q4_dec / max(row["decode_med_tok_s"], 1e-9), 4)
        row["prefill_lat_ratio_vs_oq3e"] = round(q3_pre / max(row["prefill_med_tok_s"], 1e-9), 4)
        row["prefill_lat_ratio_vs_oq4e"] = round(q4_pre / max(row["prefill_med_tok_s"], 1e-9), 4)

    out = {"schedule": order, "summary": summary, "trials": trials}
    out_path = DIR / "exp3_clean_abba_e2e.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("\n=== CLEAN ZERO-SWAP PAIRED E2E SUMMARY ===", flush=True)
    for arm in ("oq3e", "layer_kkt", "zipf_kkt_metal", "oq4e"):
        r = summary[arm]
        print(
            f"  {arm:16s} | Decode={r['decode_med_tok_s']:6.2f} tok/s ({r['decode_lat_ratio_vs_oq3e']:.4f}x Q3, {r['decode_lat_ratio_vs_oq4e']:.4f}x Q4) | "
            f"Prefill={r['prefill_med_tok_s']:6.2f} tok/s ({r['prefill_lat_ratio_vs_oq3e']:.4f}x Q3) | "
            f"OS_peak={r['os_peak_gib']:.2f} GiB | swap_d={r['max_swap_delta_mib']:.1f} MiB",
            flush=True,
        )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
