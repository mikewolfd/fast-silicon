"""Matched expert weight screen against a cached affine Q4 source. No task-quality claims."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sys

from bench_lib import pressure
from fast_shared.bench import locked_swap_window, run_isolated_json_worker, write_worker_json

REVISION = "1818a053e7a73515b84be7661dd628c4db7e375f"
LAYERS = (0, 19, 39)
EXPERTS = (0, 37, 127, 255)


def source_dir():
    return Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp/snapshots" / REVISION


def projection(locations, layer, name, *, sampled, offset=0, count=256):
    import mlx.core as mx
    from fast_qwen4.packager import _read_tensor_mx as read_tensor_mx

    prefix = f"language_model.model.layers.{layer}.mlp.switch_mlp.{name}_proj."
    from fast_shared.runtime_lessons import nocache_open

    def read(key):
        loc = locations[prefix + key]
        if loc.shape[0] != 256 or loc.nbytes % 256 or offset + count > 256:
            raise ValueError("unexpected expert layout")
        stride = loc.nbytes // 256
        chunk = replace(loc, data_start=loc.data_start + stride * offset,
                        data_end=loc.data_start + stride * (offset + count), shape=(count, *loc.shape[1:]))
        with nocache_open(loc.shard) as fp:
            return read_tensor_mx(chunk, {loc.shard: fp})

    weight, scales, biases = (read(k) for k in ("weight", "scales", "biases"))
    n, width = (2048, 512) if name == "down" else (512, 2048)
    if (weight.shape != (count, n, width // 8) or scales.shape != (count, n, width // 64)
            or biases.shape != scales.shape):
        raise ValueError("source projection is not stacked group-64 affine Q4")
    if sampled:
        ids = mx.array(EXPERTS)
        weight, scales, biases = (a[ids, ::n // 32, :] for a in (weight, scales, biases))
    return mx.dequantize(weight, scales, biases, group_size=64, bits=4)


def screen():
    import mlx.core as mx
    import numpy as np
    from fast_shared.e8_lattice import dequantize_e8_np, quantize_e8_layer_weights
    from fast_shared.l5_lattice import dequantize_l5_fused_g64_np, fwht64_np
    from fast_shared.l5_metal import quantize_l5_layer_weights
    from fast_qwen4.packager import _scan_checkpoint_tensors as scan_checkpoint_tensors

    mx.set_cache_limit(128 * 2**20)
    locations, _ = scan_checkpoint_tensors(source_dir())
    results = []
    for layer in LAYERS:
        for name in ("gate", "up", "down"):
            w = projection(locations, layer, name, sampled=True)
            target = np.array(w.astype(mx.float32))  # guard: allow-fp32
            reference = fwht64_np(target)
            codes, scales = quantize_e8_layer_weights(w, bits=3, apply_fwht=True)
            fused = quantize_l5_layer_weights(w, box_bits=4, dual_grid=True, input_transform="fwht64")
            for codec, restored, size in (
                ("e8", dequantize_e8_np(np.array(codes), np.array(scales)), codes.nbytes + scales.nbytes),
                ("l5", dequantize_l5_fused_g64_np(np.array(fused), dual_grid=True), fused.nbytes),
            ):
                if restored.shape != reference.shape or not np.isfinite(restored).all():
                    raise ValueError("invalid reconstructed expert weights")
                results.append(dict(layer=layer, projection=name, codec=codec, elements=target.size,
                                    source_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
                                    packed_bytes=size, source_energy=float(np.sum(reference**2)),
                                    error_energy=float(np.sum((reference-restored)**2))))
    return dict(revision=REVISION, source="oQ4e-mtp", experts=EXPERTS, rows=32, results=results,
                peak_mlx_bytes=mx.get_peak_memory())


def pack_layer(locations, layer, output):
    """Convert from the same source projection for both encoders, bounding live weights."""
    import mlx.core as mx
    from fast_shared.e8_lattice import quantize_e8_layer_weights
    from fast_shared.l5_io import save_l5_layer_safetensors
    from fast_shared.l5_metal import quantize_l5_layer_weights

    e8, l5 = {}, {}
    for name in ("gate_up", "down"):
        key = f"layers.{layer}.mlp.switch_mlp.{name}_proj"
        chunks = []
        for offset in range(0, 256, 32):
            parts = [projection(locations, layer, part, sampled=False, offset=offset, count=32)
                     for part in name.split("_")]
            source = mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
            codes, scales = quantize_e8_layer_weights(source, bits=3, apply_fwht=True, chunk_experts=8)
            fused = quantize_l5_layer_weights(source, box_bits=4, dual_grid=True, input_transform="fwht64")
            mx.eval(codes, scales, fused)  # guard: allow-eval
            if (codes.nbytes + scales.nbytes) * 32 != source.size * 13 or fused.nbytes * 8 != source.size * 3:
                raise ValueError("expert packing size mismatch")
            chunks.append((codes, scales, fused))
            del parts, source
        e8[key + ".codes"], e8[key + ".scales"], l5[key + ".fused"] = (
            mx.concatenate(list(group), axis=0) for group in zip(*chunks, strict=True)
        )
        mx.eval(e8, l5)  # guard: allow-eval
        del chunks
        mx.clear_cache()
    rel = f"e8_layer_{layer:02d}.safetensors"
    mx.save_safetensors(str(output / "e8" / rel), e8)
    return rel, save_l5_layer_safetensors(output / "l5", layer, l5)


def build(output, layers, resume):
    import mlx.core as mx
    from fast_shared.bench import DeviceMemoryGuard
    from fast_shared.runtime_lessons import nocache_open
    from fast_shared.e8_lattice import discover_e8_layer_files
    from fast_shared.l5_io import discover_l5_layer_files, write_l5_manifest
    from fast_qwen4.packager import _scan_checkpoint_tensors as scan_checkpoint_tensors

    header = dict(revision=REVISION, layers=layers, builder=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    progress = output / "progress.json"
    if resume:
        state = json.loads(progress.read_text())
        if state["header"] != header or (output / "receipt.json").exists():
            raise ValueError("cannot resume completed or incompatible build")
    else:
        output.mkdir(parents=True, exist_ok=False)
        for name in ("e8", "l5"):
            (output / name).mkdir()
        state = dict(header=header, completed=[])
        progress.write_text(json.dumps(state))
    if shutil.disk_usage(output).free < (layers - len(state["completed"])) * 650_000_000 + 10 * 2**30:
        raise RuntimeError("insufficient free disk for both expert packs")
    mx.set_cache_limit(64 * 2**20)
    guard = DeviceMemoryGuard()
    guard.arm()
    if not guard.armed:
        raise RuntimeError("device guard unavailable")
    locations, _ = scan_checkpoint_tensors(source_dir())
    e8, l5, digests = {}, {}, {}
    for layer in range(layers):
        previous = layer < len(state["completed"])
        with pressure.window(True) as counters:
            if previous:
                e8[layer], l5[layer] = (f"{name}_layer_{layer:02d}.safetensors" for name in ("e8", "l5"))
            else:
                e8[layer], l5[layer] = pack_layer(locations, layer, output)
            for name, path in (("e8", e8[layer]), ("l5", l5[layer])):
                with nocache_open(output / name / path) as stream:
                    digests[path] = hashlib.file_digest(stream, "sha256").hexdigest()
        pair = {path: digests[path] for path in (e8[layer], l5[layer])}
        if previous and pair != state["completed"][layer]:
            raise ValueError("changed files in partial build")
        reason = guard.check()[1] or pressure.assess(counters)[1]
        if reason:
            raise RuntimeError(f"layer {layer}: {reason}, {counters}")
        if not previous:
            state["completed"].append(pair)
            tmp = progress.with_suffix(".tmp")
            tmp.write_text(json.dumps(state))
            tmp.replace(progress)
        print("packed layer", layer, flush=True)
    (output / "e8/e8_manifest.json").write_text(json.dumps(
        dict(bits=3, symmetric=True, input_transform="fwht64", layer_files=e8)))
    write_l5_manifest(output / "l5", kind="moe", layer_files=l5, box_bits=4,
                      symmetric=True, use_subgain=True, input_transform="fwht64", dual_grid=True)
    if (discover_e8_layer_files(output / "e8").layer_files != e8
            or discover_l5_layer_files(output / "l5").layer_files != l5):
        raise ValueError("saved coverage mismatch")
    receipt = dict(revision=REVISION, layers=layers, sha256=digests, peak_mlx_bytes=mx.get_peak_memory())
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-out-file", type=Path)
    parser.add_argument("--build", type=Path, help="Fresh local destination for the two diagnostic packs")
    parser.add_argument("--resume", action="store_true", help="Verify and reuse completed layers of an interrupted build")
    parser.add_argument("--layers", type=int, choices=(1, 40), default=1)
    args = parser.parse_args()
    if args.worker_out_file:
        data = build(args.build, args.layers, args.resume) if args.build else screen()
        write_worker_json(data, worker_out_file=args.worker_out_file)
        return 0
    with locked_swap_window(label="expert-screen", min_free_mem_gib=4) as lock:
        with pressure.window(True) as counters:
            result = run_isolated_json_worker([sys.executable, *sys.argv], timeout_sec=1600 if args.build else 130)
    _, reason = pressure.assess(counters)
    data = result.get("payload")
    if not data:
        print(result.get("stderr_tail"), counters, file=sys.stderr)
        return 1
    print(json.dumps(dict(data, swap=lock.get("swap_delta_mib"), pressure=counters, invalid=reason)))
    return int(bool(reason or not lock.get("finalized") or lock.get("swap_delta_mib", 1) > 0 or result["returncode"]))


if __name__ == "__main__":
    raise SystemExit(main())
