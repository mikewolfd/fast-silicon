#!/usr/bin/env python3
"""Cross-platform CPU benchmark for multi-ISA Q8_0 tiled EmbeddingGemma-2 & L-layer students.

Zero MLX dependency: runs cleanly on bare Linux x86_64 (with only numpy + g++/clang++)
and macOS ARM64. Supports both `--synthetic-benchmark` (no model download required)
and `--weights-npz` (real EmbeddingGemma-2 weights + exact FP32 cosine parity receipt).

Example usage:
  python3 scripts/bench_eg2_cpu_query.py --synthetic-benchmark --json-out /tmp/eg2_bench.json
  python3 scripts/bench_eg2_cpu_query.py --weights-npz ~/.cache/fast-embeddinggemma-2/artifacts/weights/embeddinggemma_2_f16.npz
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time
from typing import Any

# Allow direct invocation from repo root even without editable pip install
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SHARED_SRC = _REPO_ROOT / "packages" / "fast-shared" / "src"
if _SHARED_SRC.is_dir() and str(_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_SRC))

import numpy as np

from fast_shared.cpu_kernels import detect_cpu_isa
from fast_shared import eg2_cpu_query as eq


def _peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    if platform.system() == "Darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _active_linear_params(cfg: eq.Eg2ModelConfig) -> int:
    H, I, n_q, L = cfg.hidden_size, cfg.intermediate_size, cfg.num_q_heads, cfg.num_layers
    total = (L * H) * H  # ple_proj
    for lc in cfg.layers:
        qkv_n = (n_q + 2 * lc.n_kv_heads) * lc.head_dim
        o_k = n_q * lc.head_dim
        total += qkv_n * H + H * o_k + (2 * I) * H + H * I + H * H + H * H
    return total


def _default_host_backends(isa: dict[str, Any], include_numpy: bool) -> list[str]:
    mach = str(isa.get("machine", "")).lower()
    out: list[str] = ["unblocked_q8"]
    if mach in ("arm64", "aarch64"):
        if isa.get("arm_dotprod"):
            out.append("neon")
        else:
            out.append("portable_cpp")
    elif mach in ("x86_64", "amd64"):
        has_avx2 = bool(isa.get("x86_avx2") and isa.get("x86_fma") and isa.get("x86_xcr0_avx"))
        has_avx512 = bool(isa.get("x86_avx512_vnni") and isa.get("x86_fma") and isa.get("x86_xcr0_avx512"))
        if has_avx2:
            out.append("avx2")
        if has_avx512:
            out.append("avx512_vnni")
        if not has_avx2 and not has_avx512:
            out.append("portable_cpp")
    else:
        out.append("portable_cpp")
    if include_numpy:
        out.append("numpy_fp32")
    return out


def _time_encoder(fn: Any, *, warmup: int, iters: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    samples_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "min_ms": float(np.min(arr)),
        "p50_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark multi-ISA Q8_0 tiled EmbeddingGemma-2 CPU query encoder.")
    parser.add_argument(
        "--synthetic-benchmark",
        action="store_true",
        help="Run with deterministic synthetic weights (zero downloaded weights required).",
    )
    parser.add_argument(
        "--weights-npz",
        type=Path,
        default=None,
        help="Path to real embeddinggemma_2_f16.npz for real-weight timing and exact FP32 cosine parity.",
    )
    parser.add_argument("--layers", type=str, default="24,6,4,2", help="Comma-separated layer counts (default: 24,6,4,2).")
    parser.add_argument("--seq-lens", type=str, default="16,24,32,48,64", help="Comma-separated query lengths S.")
    parser.add_argument("--threads", type=str, default="3,4", help="Comma-separated thread counts.")
    parser.add_argument(
        "--backends",
        type=str,
        default="",
        help="Optional comma-separated backends (default: host auto set of unblocked_q8 + SIMD tiled + numpy_fp32).",
    )
    parser.add_argument("--skip-numpy", action="store_true", help="Skip numpy_fp32 BLAS reference.")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations per config.")
    parser.add_argument("--iters", type=int, default=7, help="Measured iterations per config.")
    parser.add_argument("--dimensions", type=int, default=768, help="Output embedding dimension (e.g. 512 or 768).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path for benchmark receipts.")
    args = parser.parse_args()

    if not args.synthetic_benchmark and args.weights_npz is None:
        args.synthetic_benchmark = True

    isa = detect_cpu_isa()
    layer_list = _parse_int_list(args.layers)
    seq_lens = _parse_int_list(args.seq_lens)
    thread_list = _parse_int_list(args.threads)
    if args.backends.strip():
        backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    else:
        backends = _default_host_backends(isa, include_numpy=not args.skip_numpy)

    print(
        f"Host: {isa['system']} {isa['machine']} | eff_cpus={isa['effective_cpu_count']} "
        f"(cgroup={isa['cgroup_cpu_limit']}) | cxx={isa['cxx_compiler']}"
    )
    print(f"Backends: {backends} | Layers: {layer_list} | S: {seq_lens} | Threads: {thread_list}")

    rng = np.random.default_rng(2026)
    h_by_s = {s: np.ascontiguousarray(rng.standard_normal((s, eq.EG2_HIDDEN_SIZE), dtype=np.float32)) for s in seq_lens}

    results: list[dict[str, Any]] = []
    parity_receipt: dict[str, Any] | None = None

    # Optional real-weight parity receipt on short queries when --weights-npz is provided
    if args.weights_npz is not None:
        npz_path = args.weights_npz.expanduser()
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing weights npz: {npz_path}")
        ref_fix = _REPO_ROOT / "packages" / "fast-embeddinggemma-2" / "tests" / "fixtures" / "ref_vecs_64.npz"
        if ref_fix.is_file():
            rz = np.load(ref_fix)
            ids_all, lens_all = rz["ids"], rz["lens"]
            short_idx = np.where(lens_all <= 128)[0][:11]
            seqs = [ids_all[int(i), : int(lens_all[int(i)])].tolist() for i in short_idx]
            v_ref = eq.reference_forward_npz_fp32(npz_path, seqs, dimensions=args.dimensions)
            best_b = eq.resolve_eg2_backend("auto")
            with eq.Eg2CpuQueryEncoder.from_npz(npz_path, backend=best_b, n_threads=max(thread_list)) as enc:
                v_q8 = enc.encode_token_ids(seqs, dimensions=args.dimensions, n_threads=max(thread_list))
                cos = np.sum(v_q8 * v_ref, axis=1)
                parity_receipt = {
                    "backend": enc.backend,
                    "n_seqs": len(seqs),
                    "min_cos": float(cos.min()),
                    "mean_cos": float(cos.mean()),
                    "weight_bytes": enc.weight_bytes,
                }
                print(
                    f"Real-weight 24L parity ({enc.backend}, {len(seqs)} seqs): "
                    f"min_cos={cos.min():.6f}, mean_cos={cos.mean():.6f}, "
                    f"Q8_0={enc.weight_bytes / 1e6:.2f} MB"
                )
            gc.collect()

    for L in layer_list:
        cfg = eq.make_eg2_config(L)
        active_params = _active_linear_params(cfg)
        print(f"\n=== L={L:2d} ({active_params / 1e6:.2f}M active linear params) ===")
        header = f"{'backend':14s} {'nt':>2s} {'w_MB':>7s} | " + " | ".join(f"S={s:>2d} (ms)" for s in seq_lens)
        print(header)
        print("-" * len(header))

        # Collect per-(backend, nt, S) p50_ms to print speedups cleanly
        p50_map: dict[tuple[str, int, int], float] = {}

        for b in backends:
            if b == "numpy_fp32":
                # Keep RAM low: instantiate one L at a time, immediately collect after timing
                if args.weights_npz is not None and L == eq.EG2_NUM_LAYERS:
                    with np.load(args.weights_npz.expanduser()) as z:
                        w_dict = {k: z[k] for k in z.files if k != "embed_tokens"}
                    np_enc = eq.Eg2NumpyFP32Encoder(w_dict, cfg)
                    del w_dict
                else:
                    np_enc = eq.Eg2NumpyFP32Encoder.from_synthetic(L, seed=2026 + L)
                w_mb = (active_params * 4.0) / 1e6
                row_vals = []
                for s in seq_lens:
                    iters_eff = max(2, args.iters // 2) if L == 24 else args.iters
                    stats = _time_encoder(
                        lambda s=s: np_enc.encode_hidden(h_by_s[s], dimensions=args.dimensions),
                        warmup=min(1, args.warmup),
                        iters=iters_eff,
                    )
                    row_vals.append(f"{stats['p50_ms']:9.2f}")
                    for nt in thread_list:
                        p50_map[(b, nt, s)] = stats["p50_ms"]
                    results.append(
                        {
                            "num_layers": L,
                            "active_linear_params": active_params,
                            "backend": b,
                            "n_threads": 0,
                            "seq_len": s,
                            "weight_bytes": int(active_params * 4),
                            **stats,
                        }
                    )
                print(f"{b:14s} {'BL':>2s} {w_mb:7.1f} | " + " | ".join(row_vals))
                del np_enc
                gc.collect()
                continue

            if args.weights_npz is not None and L <= eq.EG2_NUM_LAYERS:
                enc = eq.Eg2CpuQueryEncoder.from_npz(
                    args.weights_npz.expanduser(),
                    backend=b,  # type: ignore[arg-type]
                    num_layers=L,
                    load_embed_tokens=False,
                    n_threads=max(thread_list),
                )
            else:
                enc = eq.Eg2CpuQueryEncoder.from_synthetic(
                    L,
                    backend=b,  # type: ignore[arg-type]
                    n_threads=max(thread_list),
                    seed=2026 + L,
                )
            try:
                w_mb = enc.weight_bytes / 1e6
                for nt in thread_list:
                    row_vals = []
                    for s in seq_lens:
                        iters_eff = max(3, args.iters // 2) if (b == "unblocked_q8" and L == 24 and s >= 48) else args.iters
                        stats = _time_encoder(
                            lambda s=s, nt=nt: enc.encode_hidden(h_by_s[s], dimensions=args.dimensions, n_threads=nt),
                            warmup=args.warmup,
                            iters=iters_eff,
                        )
                        p50_map[(b, nt, s)] = stats["p50_ms"]
                        row_vals.append(f"{stats['p50_ms']:9.2f}")
                        results.append(
                            {
                                "num_layers": L,
                                "active_linear_params": active_params,
                                "backend": enc.backend,
                                "n_threads": nt,
                                "seq_len": s,
                                "weight_bytes": enc.weight_bytes,
                                **stats,
                            }
                        )
                    print(f"{enc.backend:14s} {nt:2d} {w_mb:7.1f} | " + " | ".join(row_vals))
            finally:
                enc.close()
                del enc
                gc.collect()

        # Print speedup summary vs unblocked_q8 for tiled backends
        for b in backends:
            if b in ("unblocked_q8", "numpy_fp32"):
                continue
            for nt in thread_list:
                ratios = []
                for s in seq_lens:
                    u = p50_map.get(("unblocked_q8", nt, s))
                    t = p50_map.get((b, nt, s))
                    if u and t and t > 0:
                        ratios.append(f"S={s}:{u / t:.2f}x")
                if ratios:
                    print(f"  speedup {b} vs unblocked_q8 (nt={nt}): " + ", ".join(ratios))

    peak_mb = _peak_rss_mb()
    print(f"\nPeak RSS: {peak_mb:.1f} MB | mlx_imported={'mlx' in sys.modules}")
    assert "mlx" not in sys.modules, "mlx must never be imported!"

    payload = {
        "host": {
            "system": isa["system"],
            "machine": isa["machine"],
            "effective_cpu_count": isa["effective_cpu_count"],
            "cgroup_cpu_limit": isa["cgroup_cpu_limit"],
            "cxx_compiler": isa["cxx_compiler"],
            "arm_dotprod": isa.get("arm_dotprod", False),
            "x86_avx2": isa.get("x86_avx2", False),
            "x86_fma": isa.get("x86_fma", False),
            "x86_avx512_vnni": isa.get("x86_avx512_vnni", False),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
        "mode": "real_weights" if args.weights_npz is not None else "synthetic",
        "dimensions": args.dimensions,
        "peak_rss_mb": peak_mb,
        "parity_receipt": parity_receipt,
        "results": results,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote JSON receipt: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
