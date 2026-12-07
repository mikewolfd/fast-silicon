#!/usr/bin/env python3
"""Cross-silicon Base M5 (Apple10, 24 GB UMA) runner for Paper #3 Exp 3B Fused Carrier + Qwen3.5-4B ABBA.

Runs strictly inside `/tmp/p3_m5_cross_silicon` on Apple Base M5 (`apple-m5-base`) under `/tmp/m4_gpu_validation.lock`,
enforcing `< 19.2 GiB` OS peak physical footprint and `+0.0 MiB` swap growth.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import sys
import time

STAGE_DIR = Path(__file__).resolve().parent
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

import mlx.core as mx  # noqa: E402
import common_utils as cu  # noqa: E402
import kv_codecs as kvc  # noqa: E402
import fused_carrier_metal as fcm  # noqa: E402
import exp3b_fused_carrier_scaling as e3b  # noqa: E402


def main() -> int:
    # Point Qwen3.5-4B to M5's cached OptiQ-4bit snapshot if MLX-4bit is absent
    optiq_snap = (
        Path.home()
        / ".cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-OptiQ-4bit"
        / "snapshots/4d4b423e71999777417dd587f429c9ad06e15dc0"
    )
    if not kvc.QWEN35_4B_DIR.exists() and optiq_snap.exists():
        kvc.QWEN35_4B_DIR = optiq_snap

    # Also check if NoLiMa cache exists under outcome-benchmarks or HF hub; fallback gracefully to MQAR if absent
    dev = mx.device_info()
    print(f"[Base M5] Device={dev.get('device_name')} arch={dev.get('architecture')} MLX={mx.__version__} macOS={platform.mac_ver()[0]}")
    print(f"[Base M5] Qwen3.5-4B path={kvc.QWEN35_4B_DIR} exists={kvc.QWEN35_4B_DIR.exists()}")

    t0 = time.perf_counter()
    print("=== [M5 1/3] Unit Parity, Dynamic-State Invariance & 4-Way Variant Shootout ===")
    unit_res = fcm.run_unit_parity_and_variant_shootout()

    print("\n=== [M5 2/3] 16K-128K Paired ABBA Metal Scaling (D=256 & D=128) ===")
    scale_res = e3b.run_scaling_16k_to_128k_fused()

    print("\n=== [M5 3/3] Live Qwen3.5-4B Full-Model Paired ABBA Decode tok/s (8K / 16K / 32K) ===")
    # Use MQAR if NoLiMa dataset file isn't cached on M5, else NoLiMa identically
    orig_build = e3b.e2_old.build_eval_cases

    def _safe_build(tok, lengths, n_nolima=1, n_mqar=0):
        try:
            return orig_build(tok, lengths, n_nolima=n_nolima, n_mqar=n_mqar)
        except Exception as exc:
            print(f"[Base M5] NoLiMa cache unavailable ({exc}); falling back to MQAR prompt for ABBA speed timing")
            return orig_build(tok, lengths, n_nolima=0, n_mqar=1)

    e3b.e2_old.build_eval_cases = _safe_build
    live_res = e3b.run_qwen35_4b_live_fused_abba([8192, 16384, 32768])
    live_res["model_id"] = kvc.QWEN35_4B_DIR.parent.parent.name.replace("models--mlx-community--", "")

    out = {
        "experiment": "exp3b_fused_carrier_scaling_base_m5_apple10",
        "hardware": {
            "device_name": dev.get("device_name"),
            "architecture": dev.get("architecture"),
            "memory_bytes": dev.get("memory_size"),
            "max_recommended_working_set_bytes": dev.get("max_recommended_working_set_size"),
            "macos_version": platform.mac_ver()[0],
            "mlx_version": mx.__version__,
        },
        "promoted_kernel": {"d256_gqa8": "spectral_split", "d128_gqa4": "phasor_tile4"},
        "wall_s": round(time.perf_counter() - t0, 2),
        "unit_parity_and_variants": unit_res,
        "metal_abba_scaling_16k_128k": scale_res,
        "live_qwen35_4b_abba_decode": live_res,
    }
    out_path = STAGE_DIR / "exp3b_m5_apple10_receipt.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[Base M5] DONE -> {out_path} (wall={out['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
