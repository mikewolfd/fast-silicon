"""Untimed dispatch probe for a native checkpoint and a single L5 layer."""

from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from bench_lib import pressure, strict
from fast_shared.bench import (
    DeviceMemoryGuard, FourBucketMemoryProbe, locked_swap_window, run_isolated_json_worker, write_worker_json,
)


def observe_governor(engine, admission):
    """Record real admission calls when the engine exposes a governor."""
    governor = getattr(engine, "_memory_governor", None)
    adapt = getattr(governor, "adapt", None)
    if not callable(adapt):
        return nullcontext()

    def observe(slots, *args, **kwargs):
        result = adapt(slots, *args, **kwargs)
        admission.append([int(slots), int(result.b_slots)])
        return result

    return patch.object(governor, "adapt", observe)


def generate(args):
    from fast_shared.l5_io import save_l5_model_dir
    from fast_shared.l5_metal import L5Linear
    import mlx.core as mx
    import mlx.nn as nn

    if args.family == "gemma4":
        from fast_gemma4.engine import FastGemma4Engine as Engine
    else:
        from fast_qwen3.engine import FastQwen3Engine as Engine

    model = args.model.resolve()
    overlay = args.stage == "l5"
    probe = FourBucketMemoryProbe(model_directories=[
        model, *(p.resolve() for p in model.glob("*.safetensors")), args.pack,
    ])
    guard = DeviceMemoryGuard()
    with closing(Engine(model_dir=model, l5_dir=args.pack if overlay else None, local_files_only=True,
                        default_mode="gpu", warmup=False, prefix_cache_mb=0, mtp_drafter=False)) as engine:
        guard.arm()
        if not guard.armed or guard.check()[1]:
            raise RuntimeError("device memory guard unavailable or tripped")
        if args.stage == "pack":
            manifest = save_l5_model_dir(engine.model, args.pack, layers=[0], box_bits=4, dual_grid=True)
            if set(manifest.layer_files) != {0} or guard.check()[1]:
                raise RuntimeError("layer export or memory check failed")
            return {"layer": 0, "peak_mlx_bytes": mx.get_peak_memory()}

        # Intercept the real projection calls in this isolated child only.
        calls = {"l5": 0, "quantized_linear": 0}
        widths = set()
        admission = []
        rotated, quantized = L5Linear.forward_rotated, nn.QuantizedLinear.__call__

        def l5_call(layer, x):
            calls["l5"] += 1
            return rotated(layer, x)

        def native_call(layer, x):
            if x.ndim == 3 and x.shape[1] == 1:
                widths.add(int(x.shape[0]))
            calls["quantized_linear"] += 1
            return quantized(layer, x)

        targets = [str(391 + i) for i in range(16 if args.batch_sweep else 1)]
        prompts = [f"Return only the number {n}." for n in targets]
        with (
            patch.object(L5Linear, "forward_rotated", l5_call),
            patch.object(nn.QuantizedLinear, "__call__", native_call),
            observe_governor(engine, admission),
        ):
            result = engine.generate_batch(prompts, batch_size=args.width, max_tokens=12,
                                           enable_thinking=False, temperature=0, speculative=False)
            mx.synchronize()
        tokens = [list(item.token_ids) for item in result.items]
        correct = [item.text.strip() == n for item, n in zip(result.items, targets, strict=True)]
        snap = probe.snapshot(evict_mapped=False)
        if (not snap["mapped_files"]["available"] or not all(tokens) or guard.check()[1]
                or bool(calls["l5"]) != overlay or not (calls["l5"] or calls["quantized_linear"])):
            raise RuntimeError(f"unverified generation or dispatch {calls}")
        return dict(calls=calls, peak_bytes=snap["peak_combined_with_model_mapped_bytes"],
                    requested=args.width, governor=admission or None, single_token_widths=sorted(widths),
                    rolling_slots=result.stats.get("rolling_b_slots"), waves=result.stats.get("waves"),
                    items=len(tokens), matches=sum(correct), correct=all(correct),
                    token_hash=strict.fingerprint(tokens if args.batch_sweep else tokens[0]),
                    **strict.model_identity(model))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("qwen3", "gemma4"))
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker-out-file", type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--stage", choices=("native", "pack", "l5"))
    parser.add_argument("--batch-sweep", action="store_true", help="run the same 16 prompts at B=1,2,4,8,16")
    parser.add_argument("--width", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_out_file:
        write_worker_json(generate(args), worker_out_file=args.worker_out_file)
        return 0
    if args.out.exists() or args.stage or args.pack:
        parser.error("specify a fresh --out path and no internal stage options")
    report = dict(family=args.family, diagnostic_only=True, host=strict.host_metadata(), stages={})
    with tempfile.TemporaryDirectory() as pack, locked_swap_window(label="dense-canary", min_free_mem_gib=9) as lock:
        stages = [("native", 1), ("pack", 1), ("l5", 1)]
        if args.batch_sweep:
            stages.extend((stage, width) for width in (2, 4, 8, 16) for stage in ("native", "l5"))
        for stage, width in stages:
            label = f"{stage}-b{width}" if args.batch_sweep and stage != "pack" else stage
            with pressure.window(True) as counters:
                worker = run_isolated_json_worker(
                    [sys.executable, *sys.argv, "--pack", pack, "--stage", stage, "--width", str(width)],
                    timeout_sec=110,
                )
            _, reason = pressure.assess(counters)
            data = worker.get("payload") or {}
            report["stages"][label] = dict(worker=worker, pressure=counters, reason=reason)
            args.out.write_text(json.dumps(report, indent=2))
            if (reason or worker.get("returncode") != 0 or not data
                    or data.get("peak_bytes", 0) > report["host"]["capacity_bytes"] * 78 // 100):
                print(label, reason, worker.get("stderr_tail"))
                break
            if stage != "pack" and not data.get("correct"):
                print(label, "incorrect output")
                break
        else:
            report["complete"] = True
    report["lock"] = dict(lock)
    args.out.write_text(json.dumps(report, indent=2))
    return int(not report.get("complete") or not lock.get("finalized") or lock.get("swap_delta_mib", 1) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
