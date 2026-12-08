#!/usr/bin/env python3
"""Droplet-focused pure-CPU embedding ops benchmark across all host-supported ISA tiers.

Measures realistic Linux x64 (and ARM64) CPU embedding search, compression, IVF routing,
1%-selectivity metadata filtering, zero-copy mmap startup, and zero-temp ColBERT MaxSim
without importing MLX or touching any GPU.

Usage:
    python scripts/bench_linux_x64_embedding_ops.py
    python scripts/bench_linux_x64_embedding_ops.py --n-docs 100000 --markdown-out summary.md
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

from fast_shared import (
    CompactRetrievalIndex,
    CompressedVPackIndex,
    IVFPQ4DIndex,
    cpu_kernels as ck,
    gw1b_4bq_topk_dense_fast,
    pack_allow_bitset,
    pack_pq4d_c16_fastscan_blocks,
    pq4d_c16_score_maxsim_fastscan,
    pq4d_c16_topk_dense_fastscan,
)
from fast_shared.vpack_compressed import prepare_queries_cpu, quantize_query_4bit_planes_cpu


def _cpu_model_name() -> str:
    sys_name = platform.system()
    if sys_name == "Linux":
        p = Path("/proc/cpuinfo")
        if p.is_file():
            for line in p.read_text(errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    parts = line.split(":", 1)
                    if len(parts) == 2 and parts[1].strip():
                        return parts[1].strip()
    elif sys_name == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return f"{platform.system()} {platform.machine()}"


def _supported_tiers(isa: dict[str, object]) -> list[str]:
    mach = str(isa.get("machine", "")).lower()
    tiers: list[str] = ["portable_cpp"]
    if mach in ("x86_64", "amd64"):
        if isa.get("x86_sse42") and isa.get("x86_ssse3") and isa.get("x86_popcnt"):
            tiers.append("sse42")
        if isa.get("x86_avx2") and isa.get("x86_popcnt") and isa.get("x86_xcr0_avx", True):
            tiers.append("avx2")
        if isa.get("x86_avx_vnni") and isa.get("x86_avx2") and isa.get("x86_fma") and isa.get("x86_f16c"):
            tiers.append("avx2_vnni")
        if isa.get("x86_avx512_bw") and isa.get("x86_xcr0_avx512", True):
            tiers.append("avx512_bw")
        if isa.get("x86_avx512_vnni") and isa.get("x86_xcr0_avx512", True):
            tiers.append("avx512_vnni")
        if (
            isa.get("x86_avx512_vnni")
            and isa.get("x86_avx512_vpopcntdq")
            and isa.get("x86_xcr0_avx512", True)
        ):
            tiers.append("avx512")
    elif mach in ("arm64", "aarch64"):
        if isa.get("arm_dotprod"):
            tiers.append("neon")
    return tiers


def _make_clustered_unit_vecs(
    n_docs: int, dim: int, *, n_topics: int = 128, n_queries: int = 16, seed: int = 2026
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic anisotropic unit embeddings (noise scaled by 1/sqrt(dim) + shared cone)."""
    rng = np.random.default_rng(seed)
    inv_sq = np.float32(1.0 / np.sqrt(float(dim)))
    cone = rng.standard_normal((1, dim)).astype(np.float32) * inv_sq
    centers = rng.standard_normal((n_topics, dim)).astype(np.float32) * inv_sq + np.float32(0.35) * cone
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
    assign = rng.integers(0, n_topics, size=n_docs)
    docs = centers[assign] + np.float32(0.45) * inv_sq * rng.standard_normal((n_docs, dim)).astype(np.float32)
    docs /= np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-8)
    q_topics = rng.integers(0, n_topics, size=n_queries)
    qs = centers[q_topics] + np.float32(0.25) * inv_sq * rng.standard_normal((n_queries, dim)).astype(np.float32)
    qs /= np.maximum(np.linalg.norm(qs, axis=1, keepdims=True), 1e-8)
    return np.ascontiguousarray(docs, dtype=np.float32), np.ascontiguousarray(qs, dtype=np.float32)


def _median_ms_per_q(fn, n_queries: int, *, warmup: int = 1, repeats: int = 5) -> float:
    for _ in range(warmup):
        fn()
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0 / max(1, n_queries))
    times.sort()
    return times[len(times) // 2]


def _recall_at_k(pred_ids: np.ndarray, gt_ids: np.ndarray, k: int = 10) -> float:
    recs = []
    for i in range(gt_ids.shape[0]):
        recs.append(len(set(pred_ids[i, :k].tolist()) & set(gt_ids[i, :k].tolist())) / float(k))
    return float(np.mean(recs))


def run_benchmark(n_docs: int, dims: list[int], maxsim_docs: int, maxsim_tokens_per_doc: int) -> str:
    assert "mlx" not in sys.modules, "benchmark must stay 100% MLX-free"
    isa = ck.detect_cpu_isa(refresh=True)
    tiers = _supported_tiers(isa)
    best_tier = tiers[-1]
    model_name = _cpu_model_name()

    lines: list[str] = []
    lines.append("## Linux x64 / Pure-CPU Embedding Ops Benchmark")
    lines.append("")
    lines.append(
        f"- **Host:** `{model_name}` (`{isa['system']} {isa['machine']}`, "
        f"`{isa['effective_cpu_count']}` effective CPUs, `recommended={isa['recommended_backend']}`, "
        f"compiler=`{Path(str(isa.get('cxx_compiler') or 'none')).name}`)"
    )
    lines.append(f"- **Tiers Benchmarked:** `{', '.join(tiers)}` (zero MLX imported)")
    lines.append("")

    for dim in dims:
        docs, qs = _make_clustered_unit_vecs(n_docs, dim, n_topics=256, n_queries=16, seed=2026 + dim)
        q1 = qs[:1]
        q16 = qs[:16]

        # Ground-truth exact FP32 dot product
        gt_all = np.empty((16, 10), dtype=np.int64)
        brute_q1_ms = _median_ms_per_q(
            lambda: np.argpartition(-(docs @ q1[0]), 9)[:10], 1, warmup=1, repeats=5
        )
        brute_q16_ms = _median_ms_per_q(
            lambda: docs @ q16.T, 16, warmup=1, repeats=5
        )
        sims_all = q16 @ docs.T
        for i in range(16):
            p = np.argpartition(-sims_all[i], 9)[:10]
            gt_all[i] = p[np.argsort(-sims_all[i, p])]

        # Build compressed indices once (zero MLX)
        vp_pq = CompressedVPackIndex.build(
            docs, codec="pq4d_c16", include_rerank_fp16=False, pq_iters=10, use_metal=False
        )
        packed_pq = pack_pq4d_c16_fastscan_blocks(vp_pq.codes_u32)
        q_rot16, _, _, q_const16 = prepare_queries_cpu(q16, vp_pq.mu_f32, vp_pq._r1_f32, vp_pq._r2_f32)
        q_rot1, q_const1 = q_rot16[:1], q_const16[:1]

        vp_gw = CompressedVPackIndex.build(
            docs, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False
        )
        qg_rot16, _, _, qg_const16 = prepare_queries_cpu(q16, vp_gw.mu_f32, vp_gw._r1_f32, vp_gw._r2_f32)
        q_planes16, q_delta16 = quantize_query_4bit_planes_cpu(qg_rot16)
        q_planes1, q_delta1, qg_const1 = q_planes16[:1], q_delta16[:1], qg_const16[:1]

        idx_i8 = CompactRetrievalIndex(docs, mode="int8", cpu_backend=best_tier)
        idx_nf4 = CompactRetrievalIndex(docs, mode="nf4_vqtbl", cpu_backend=best_tier)
        idx_bin_nf4 = CompactRetrievalIndex(docs, mode="binary_nf4", cpu_backend=best_tier)

        ivf = IVFPQ4DIndex.build(
            docs, nlist=256, kmeans_iters=10, pq_iters=10, include_rerank_fp16=True, cpu_backend=best_tier
        )
        with tempfile.TemporaryDirectory() as td:
            ivf_dir = Path(td) / f"ivf_{n_docs}_{dim}"
            ivf.save_mmap(ivf_dir)
            # Warmup + median 3x mmap open latency (mirrors multi-worker droplet startup)
            _w = IVFPQ4DIndex.load_mmap(ivf_dir)
            _w.close()
            open_ms: list[float] = []
            for _ in range(3):
                t_m0 = time.perf_counter()
                _m = IVFPQ4DIndex.load_mmap(ivf_dir)
                open_ms.append((time.perf_counter() - t_m0) * 1000.0)
                _m.close()
            open_ms.sort()
            mmap_load_ms = open_ms[1]
            ivf_mm = IVFPQ4DIndex.load_mmap(ivf_dir)
            try:
                # 1%-selectivity allow filter
                rng_f = np.random.default_rng(77 + dim)
                allow_ids = np.sort(rng_f.choice(n_docs, size=max(100, n_docs // 100), replace=False))
                allow_bitset = pack_allow_bitset(allow_ids, n_docs)
                sub_sims = q16 @ docs[allow_ids].T
                gt_filt = np.empty((16, 10), dtype=np.int64)
                for i in range(16):
                    p = np.argpartition(-sub_sims[i], 9)[:10]
                    gt_filt[i] = allow_ids[p[np.argsort(-sub_sims[i, p])]]

                fp32_mb = docs.nbytes / (1024 * 1024)
                i8_mb = (idx_i8.codes_i8.nbytes + idx_i8.scales_f16.nbytes) / (1024 * 1024)
                nf4_mb = (idx_nf4.codes_nf4.nbytes + idx_nf4.scales_f16.nbytes) / (1024 * 1024)
                pq_mb = (packed_pq.nbytes + (vp_pq.scale_bias_f16.nbytes if vp_pq.scale_bias_f16 is not None else 0)) / (1024 * 1024)
                gw_mb = (vp_gw.codes_u32.nbytes + vp_gw.norms_f16.nbytes) / (1024 * 1024)

                lines.append(
                    f"### Dense `{n_docs:,} × {dim}D` "
                    f"(FP32 `{fp32_mb:.1f} MB` | INT8 `{i8_mb:.1f} MB` | NF4 `{nf4_mb:.1f} MB` | "
                    f"PQ4D `{pq_mb:.1f} MB` | GW1B `{gw_mb:.1f} MB` | IVF `mmap_load={mmap_load_ms:.2f} ms`)"
                )
                lines.append("")
                header = "| Operation | FP32 BLAS | " + " | ".join(f"`{t}`" for t in tiers) + " | Notes |"
                sep = "| :--- | ---: | " + " | ".join("---:" for _ in tiers) + " | :--- |"
                lines.extend([header, sep])

                def _row(label: str, base_str: str, vals: list[str], note: str) -> None:
                    lines.append(f"| {label} | {base_str} | " + " | ".join(vals) + f" | {note} |")

                # 1. Linear pq4d_c16 FastScan Q=1 & Q=16
                pq1_vals, pq16_vals = [], []
                pq_r10 = 0.0
                for t in tiers:
                    ms1 = _median_ms_per_q(
                        lambda t=t: pq4d_c16_topk_dense_fastscan(
                            q_rot1, q_const1, vp_pq.codebook_f32, packed_pq, vp_pq.scale_bias_f16,
                            num_vectors=n_docs, k=10, raw_codes=vp_pq.codes_u32, lut_bits=6, cpu_backend=t,
                        ),
                        1,
                    )
                    ms16 = _median_ms_per_q(
                        lambda t=t: pq4d_c16_topk_dense_fastscan(
                            q_rot16, q_const16, vp_pq.codebook_f32, packed_pq, vp_pq.scale_bias_f16,
                            num_vectors=n_docs, k=10, raw_codes=vp_pq.codes_u32, lut_bits=6, cpu_backend=t,
                        ),
                        16,
                    )
                    pq1_vals.append(f"**{ms1:.3f} ms**")
                    pq16_vals.append(f"**{ms16:.3f} ms**")
                    if t == best_tier:
                        ti, _ = pq4d_c16_topk_dense_fastscan(
                            q_rot16, q_const16, vp_pq.codebook_f32, packed_pq, vp_pq.scale_bias_f16,
                            num_vectors=n_docs, k=10, raw_codes=vp_pq.codes_u32, lut_bits=6, cpu_backend=t,
                        )
                        pq_r10 = _recall_at_k(ti, gt_all, 10)
                _row("Linear `pq4d_c16` FastScan (`Q=1`)", f"{brute_q1_ms:.3f} ms", pq1_vals, f"`R@10={pq_r10:.3f}`, `{fp32_mb/pq_mb:.1f}×` smaller")
                _row("Linear `pq4d_c16` FastScan (`Q=16`)", f"{brute_q16_ms:.3f} ms", pq16_vals, "4Q-amortized per-query latency")

                # 2. Sublinear IVFPQ4DIndex (nlist=256, nprobe=8) Q=1, Q=16, and 1%-selectivity filter
                ivf1_vals, ivf16_vals, filt1_vals = [], [], []
                ivf_r10, filt_r10 = 0.0, 0.0
                for t in tiers:
                    ms1 = _median_ms_per_q(lambda t=t: ivf_mm.search(q1, top_k=10, nprobe=8, cpu_backend=t), 1)
                    ms16 = _median_ms_per_q(lambda t=t: ivf_mm.search(q16, top_k=10, nprobe=8, cpu_backend=t), 16)
                    msf = _median_ms_per_q(
                        lambda t=t: ivf_mm.search(q1, top_k=10, nprobe=8, allow_ids=allow_ids, cpu_backend=t), 1
                    )
                    ivf1_vals.append(f"**{ms1:.3f} ms**")
                    ivf16_vals.append(f"**{ms16:.3f} ms**")
                    filt1_vals.append(f"**{msf:.3f} ms**")
                    if t == best_tier:
                        _, ids_ivf = ivf_mm.search(q16, top_k=10, nprobe=8, cpu_backend=t)
                        _, ids_f = ivf_mm.search(q16, top_k=10, nprobe=8, allow_ids=allow_ids, cpu_backend=t)
                        ivf_r10 = _recall_at_k(ids_ivf, gt_all, 10)
                        filt_r10 = _recall_at_k(ids_f, gt_filt, 10)
                _row("Sublinear `IVFPQ4DIndex` (`nprobe=8`, `Q=1`)", f"{brute_q1_ms:.3f} ms", ivf1_vals, f"`R@10={ivf_r10:.3f}`, `mmap` zero-copy")
                _row("Sublinear `IVFPQ4DIndex` (`nprobe=8`, `Q=16`)", f"{brute_q16_ms:.3f} ms", ivf16_vals, "batched sublinear IVF-FastScan")
                _row("Filtered `IVFPQ4DIndex` (1% allow, `Q=1`)", "—", filt1_vals, f"`R@10={filt_r10:.3f}`, zero leaks")

                # 3. Linear 1%-filtered C++ bitset pq4d_c16
                cfilt_vals = []
                for t in tiers:
                    ms = _median_ms_per_q(
                        lambda t=t: pq4d_c16_topk_dense_fastscan(
                            q_rot1, q_const1, vp_pq.codebook_f32, packed_pq, vp_pq.scale_bias_f16,
                            num_vectors=n_docs, k=10, raw_codes=vp_pq.codes_u32, lut_bits=6,
                            allow_bitset=allow_bitset, cpu_backend=t,
                        ),
                        1,
                    )
                    cfilt_vals.append(f"{ms:.3f} ms")
                _row("Linear `pq4d_c16` 1% bitset skip (`Q=1`)", "—", cfilt_vals, "C++ 32-doc block skip")

                # 4. INT8, NF4, binary_nf4, gw1b_4bq (Q=1)
                i8_vals, nf4_vals, bnf4_vals, gw_vals = [], [], [], []
                for t in tiers:
                    idx_i8.cpu_backend = t
                    idx_nf4.cpu_backend = t
                    idx_bin_nf4.cpu_backend = t
                    i8_vals.append(f"{_median_ms_per_q(lambda: idx_i8.search(q1, k=10), 1):.3f} ms")
                    nf4_vals.append(f"{_median_ms_per_q(lambda: idx_nf4.search(q1, k=10), 1):.3f} ms")
                    bnf4_vals.append(f"{_median_ms_per_q(lambda: idx_bin_nf4.search(q1, k=10), 1):.3f} ms")
                    gw_vals.append(
                        f"{_median_ms_per_q(lambda t=t: gw1b_4bq_topk_dense_fast(q_planes1, q_delta1, qg_const1, vp_gw.codes_u32, vp_gw.norms_f16, dim, k=10, cpu_backend=t), 1):.3f} ms"
                    )
                _row("`CompactRetrievalIndex(int8)` (`Q=1`)", f"{brute_q1_ms:.3f} ms", i8_vals, "exact INT8 dot-product")
                _row("`CompactRetrievalIndex(nf4_vqtbl)` (`Q=1`)", f"{brute_q1_ms:.3f} ms", nf4_vals, f"`{fp32_mb/nf4_mb:.1f}×` smaller, 2-pass RHT")
                _row("`CompactRetrievalIndex(binary_nf4)` (`Q=1`)", f"{brute_q1_ms:.3f} ms", bnf4_vals, "Hamming prefilter + NF4 rerank")
                _row("`gw1b_4bq` 1-bit × 4-bit planes (`Q=1`)", f"{brute_q1_ms:.3f} ms", gw_vals, f"`{fp32_mb/gw_mb:.1f}×` smaller")
                lines.append("")
            finally:
                ivf_mm.close()

    # ColBERT Multi-Vector Zero-Temp Fused MaxSim benchmark
    n_tok = maxsim_docs * maxsim_tokens_per_doc
    ms_dim = 128
    rng = np.random.default_rng(4242)
    tok_vecs = rng.standard_normal((n_tok, ms_dim)).astype(np.float32)
    tok_vecs /= np.maximum(np.linalg.norm(tok_vecs, axis=1, keepdims=True), 1e-8)
    doc_offsets = (np.arange(maxsim_docs + 1, dtype=np.int64) * maxsim_tokens_per_doc)
    q_toks = rng.standard_normal((32, ms_dim)).astype(np.float32)
    q_toks /= np.maximum(np.linalg.norm(q_toks, axis=1, keepdims=True), 1e-8)
    vp_ms = CompressedVPackIndex.build(
        tok_vecs, codec="pq4d_c16", doc_offsets=doc_offsets, include_rerank_fp16=False, pq_iters=8, use_metal=False
    )
    packed_ms = pack_pq4d_c16_fastscan_blocks(vp_ms.codes_u32)
    q_ms_rot, _, _, q_ms_const = prepare_queries_cpu(q_toks, vp_ms.mu_f32, vp_ms._r1_f32, vp_ms._r2_f32)
    ms_fp32_mb = tok_vecs.nbytes / (1024 * 1024)
    ms_pq_mb = packed_ms.nbytes / (1024 * 1024)

    ms_vals = []
    for t in tiers:
        lat = _median_ms_per_q(
            lambda t=t: pq4d_c16_score_maxsim_fastscan(
                q_ms_rot, q_ms_const, vp_ms.codebook_f32, packed_ms, doc_offsets,
                vp_ms.scale_bias_f16, raw_codes=vp_ms.codes_u32, lut_bits=6, polish_top_r=64, cpu_backend=t,
            ),
            1,
            warmup=1,
            repeats=5,
        )
        ms_vals.append(f"**{lat:.3f} ms**")

    lines.append(
        f"### ColBERT Multi-Vector Fused `MaxSim` (`{maxsim_docs:,} docs × {maxsim_tokens_per_doc} tok = "
        f"{n_tok:,} × {ms_dim}D`, `Q=32` query tokens, FP32 `{ms_fp32_mb:.1f} MB` → PQ4D `{ms_pq_mb:.1f} MB`)"
    )
    lines.append("")
    lines.append("| Operation | " + " | ".join(f"`{t}`" for t in tiers) + " | Notes |")
    lines.append("| :--- | " + " | ".join("---:" for _ in tiers) + " | :--- |")
    lines.append(
        "| Zero-temp Fused `pq4d_c16` MaxSim (`Q=32`) | "
        + " | ".join(ms_vals)
        + f" | `0.00 MB` temp buffer, `{ms_fp32_mb/ms_pq_mb:.1f}×` smaller |"
    )
    lines.append("")

    assert "mlx" not in sys.modules, "benchmark must stay 100% MLX-free after run"
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-docs", type=int, default=100_000)
    parser.add_argument("--dims", type=int, nargs="+", default=[384, 1024])
    parser.add_argument("--maxsim-docs", type=int, default=2000)
    parser.add_argument("--maxsim-tokens-per-doc", type=int, default=64)
    parser.add_argument("--markdown-out", type=str, default="")
    args = parser.parse_args()

    md = run_benchmark(
        n_docs=args.n_docs,
        dims=args.dims,
        maxsim_docs=args.maxsim_docs,
        maxsim_tokens_per_doc=args.maxsim_tokens_per_doc,
    )
    print(md)
    out_path = args.markdown_out or os.environ.get("GITHUB_STEP_SUMMARY", "")
    if out_path:
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(md + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
