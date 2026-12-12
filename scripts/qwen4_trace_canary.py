"""Diagnostic only. Compare identical Qwen4 generations with and without dispatch tracing."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from time import perf_counter

from bench_lib import pressure, strict
from fast_shared.bench import (
    DeviceMemoryGuard, FourBucketMemoryProbe, locked_swap_window, run_isolated_json_worker,
    write_worker_json,
)
from fast_shared.bench import resolve_default_gpu_lock_path


def sample(model, codec, packs):
    from fast_qwen4.engine import FastQwen4Engine
    import mlx.core as mx

    phases = {"before_verify": pressure.sample()}
    directories = [model, *(p.resolve() for p in model.glob("*.safetensors"))]
    overlay = {}
    pack_hash = None
    if packs:
        directory = packs.resolve() / codec
        receipt = json.loads((directory.parent / "receipt.json").read_text())
        if receipt["revision"] != model.name or receipt["layers"] != 40:
            raise ValueError("unexpected source revision or layer count")
        pack_hash = strict.pack_identity(codec, directory, verify=True)
        directories.append(directory)
        overlay[codec + "_dir"] = directory
    probe = FourBucketMemoryProbe(model_directories=directories)
    guard = DeviceMemoryGuard()
    repetitions = []
    reasons = []
    phases["before_load"] = pressure.sample()
    with FastQwen4Engine(
        model, local_files_only=True, load_mtp=False, cold_expert_offload_ratio=0.0,
        kv_mode="bf16", indexer_mode="bf16", gdn_state_mode="fp32", fp32_router=True,
        ple_mmap="on", prefix_cache_mb=0, suffix_cascade=False, **overlay,
    ) as engine:
        phases["after_load"] = pressure.sample()
        guard.arm()
        if not guard.armed:
            raise RuntimeError("device guard unavailable")

        # This isolated canary needs exactly 12 tokens for parity.
        engine.stop_ids = frozenset()

        def generate():
            result = engine.generate_batch(
                ["Return just the integer 23 multiplied by 17."], batch_size=1, max_tokens=12,
                enable_thinking=False, temperature=0, speculative=False,
            )
            mx.synchronize()
            return list(result.items[0].token_ids)

        expected = generate()
        phases["after_warmup"] = pressure.sample()
        for traced in (False, True, True, False):
            start = perf_counter()
            with engine.capture_execution() if traced else nullcontext() as trace:
                tokens = generate()
            duration = perf_counter() - start
            memory = probe.snapshot(evict_mapped=False)
            if not memory["mapped_files"]["available"]:
                reasons.append("missing mapped memory")
            if len(tokens) != 12 or tokens != expected:
                reasons.append("token mismatch")
            if guard.check()[1]:
                reasons.append("device guard")
            if traced:
                reasons.extend(trace["errors"] + trace["fallbacks"])
                if {d["phase"] for d in trace["dispatch"]} != {"prefill", "decode"}:
                    reasons.append("missing phase")
                if any(d["codec"] != codec for d in trace["dispatch"]):
                    reasons.append("unexpected codec")
                for phase in ("prefill", "decode"):
                    if {d["layer"] for d in trace["dispatch"] if d["phase"] == phase} != set(range(40)):
                        reasons.append(f"incomplete {phase} layer coverage")
            repetitions.append(dict(traced=traced, wall_sec=duration, trace=trace, token_hash=strict.fingerprint(tokens),
                                    peak_bytes=memory["peak_combined_with_model_mapped_bytes"]))
            if reasons:
                break
        phases["after_generation"] = pressure.sample()
    phases["after_close"] = pressure.sample()
    if not reasons:
        times = [r["wall_sec"] for r in repetitions]
        if times[1] + times[2] > 1.05 * (times[0] + times[3]):
            reasons.append("tracing exceeded diagnostic 5% slowdown limit")
    return {"reasons": reasons, "runs": repetitions, "phases": phases, "codec": codec, "pack_hash": pack_hash,
            **strict.model_identity(model)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--worker-out-file", type=Path)
    cli.add_argument("--codec", choices=("native", "e8", "l5"), default="native")
    cli.add_argument("--packs", type=Path)
    args = cli.parse_args()
    if (args.codec == "native") != (args.packs is None):
        cli.error("--packs is required exactly for l5 and e8")
    if args.worker_out_file:
        write_worker_json(sample(args.model, args.codec, args.packs),
                          worker_out_file=args.worker_out_file, marker="CANARY:")
        return 0
    if not args.out or args.out.exists():
        cli.error("pass a fresh --out path")
    host = strict.host_metadata()
    compact = args.packs or "oQ3e" in str(args.model)
    with locked_swap_window(resolve_default_gpu_lock_path(), label="qwen4-trace",
                            min_free_mem_gib=18 if compact else 24) as lock:
        with pressure.window(True) as counters:
            if counters["start"] is None:
                raise RuntimeError("missing pressure telemetry")
            result = run_isolated_json_worker(
                [sys.executable, *sys.argv], timeout_sec=150, marker="CANARY:",
            )
    _, reason = pressure.assess(counters)
    data = result.get("payload") or {}
    reasons = list(data.get("reasons", []))
    if reason:
        reasons.append(reason)
    points = [counters["start"], *data.get("phases", {}).values(), counters["end"]]
    for start, end in zip(points, points[1:]):
        _, issue = pressure.assess({"start": start, "end": end})
        if issue and issue not in reasons:
            reasons.append(issue)
    if not lock.get("finalized") or lock.get("swap_delta_mib", 1) > 0:
        reasons.append("invalid lock swap")
    if result.get("returncode") != 0 or len(data.get("runs", [])) != 4:
        reasons.append("incomplete canary")
    if any(r["peak_bytes"] > host["capacity_bytes"] * 78 // 100 for r in data.get("runs", [])):
        reasons.append("over host budget")
    report = dict(host=host, pressure=counters, lock=dict(lock), worker=result, reasons=reasons,
                  diagnostic_only=True, max_tracing_slowdown=0.05)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"reasons": reasons, "runs": len(data.get("runs", [])),
                      "stderr": result.get("stderr_tail", [])[-5:]}))
    return int(bool(reasons))


if __name__ == "__main__":
    raise SystemExit(main())
