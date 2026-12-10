#!/usr/bin/env python3
"""Extract remaining 12 NanoBEIR-en multi-vector sub-chunk embeddings on Base M5 (FastPplx & FastEmbeddingGemma2).

Matches E1 NanoSciFact sub-chunking (`sub_chunk_chars=256`, `context_tokens=2048`, `repeat_header_tokens=0`
for FastPplx; `split_subchunk_spans(..., sub_chunk_chars=256)` for FastEmbeddingGemma2).
Strictly offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`, `auto_prebuilt=False`),
one encoder/split per fresh subprocess inside `locked_swap_window("/tmp/m5_gpu_validation.lock")`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TMPDIR", "/private/tmp")

import mlx.core as mx
import numpy as np

from fast_shared.bench import get_unified_memory_footprint, locked_swap_window
from fast_shared.hybrid_retrieval import encode_contextual_subchunks, split_subchunk_spans
from fast_shared.outcome_eval import load_nanobeir_subset

SPLITS: dict[str, tuple[str, ...]] = {
    "part1": (
        "NanoTouche2020",
        "NanoArguAna",
        "NanoFiQA2018",
        "NanoDBPedia",
        "NanoMSMARCO",
        "NanoQuoraRetrieval",
    ),
    "part2": (
        "NanoFEVER",
        "NanoClimateFEVER",
        "NanoNFCorpus",
        "NanoNQ",
        "NanoSCIDOCS",
        "NanoHotpotQA",
    ),
    "all12": (
        "NanoArguAna",
        "NanoClimateFEVER",
        "NanoDBPedia",
        "NanoFEVER",
        "NanoFiQA2018",
        "NanoHotpotQA",
        "NanoMSMARCO",
        "NanoNFCorpus",
        "NanoNQ",
        "NanoQuoraRetrieval",
        "NanoSCIDOCS",
        "NanoTouche2020",
    ),
}


def _load_subsets(names: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sname in names:
        nb = load_nanobeir_subset(sname, local_files_only=True)
        qids = sorted(q for q, rels in nb["qrels"].items() if any(float(v) > 0 for v in rels.values()))
        dids = sorted(nb["corpus"].keys())
        out[sname] = {
            "qids": qids,
            "q_texts": [nb["queries"][q] for q in qids],
            "dids": dids,
            "d_texts": [nb["corpus"][d] for d in dids],
        }
    return out


def _check_finite_norms(arr: np.ndarray) -> tuple[float, float]:
    f32 = np.asarray(arr, dtype=np.float32)
    assert bool(np.all(np.isfinite(f32))), f"Non-finite values in shape {f32.shape}"
    norms = np.linalg.norm(f32, axis=-1)
    return round(float(np.min(norms)), 5), round(float(np.max(norms)), 5)


def run_extract(args: argparse.Namespace) -> dict[str, Any]:
    names = SPLITS[args.split]
    datasets = _load_subsets(names)
    arrays: dict[str, np.ndarray] = {}
    suite_stats: dict[str, Any] = {}
    cache_root = Path.home() / ".cache"

    with locked_swap_window(
        args.lock_path,
        label=f"p7_w2a_{args.encoder}_{args.split}",
        min_free_mem_gib=args.min_free_mem_gib,
    ) as sw:
        t0 = time.perf_counter()
        if args.encoder == "pplx":
            from fast_pplx.engine import FastPplx

            eng = FastPplx(
                home=(cache_root / "fast-pplx").resolve(),
                mode="gpu",
                enable_ane=False,
                local_files_only=True,
                auto_prebuilt=False,
                deterministic=True,
                cache_limit_mb=512,
            )
            dim = 1024
        else:
            from fast_embeddinggemma_2.engine import FastEmbeddingGemma2

            eng = FastEmbeddingGemma2(
                home=(cache_root / "fast-embeddinggemma-2").resolve(),
                default_mode="gpu",
                warmup=False,
                enable_ane=False,
                local_files_only=True,
                auto_prebuilt=False,
                mlx_cache_limit_mb=512,
            )
            dim = 768

        for sname in names:
            ds = datasets[sname]
            ts = time.perf_counter()
            if args.encoder == "pplx":
                sub_vecs, offs = encode_contextual_subchunks(
                    eng,
                    ds["d_texts"],
                    sub_chunk_chars=256,
                    context_tokens=2048,
                    repeat_header_tokens=0,
                    encode_mode="gpu",
                    batch_size=8,
                )
                q_vecs = eng.encode_queries(
                    ds["q_texts"], mode="gpu", output_dtype="float32", normalize=True, batch_size=32
                )
            else:
                sub_texts, offs = split_subchunk_spans(ds["d_texts"], sub_chunk_chars=256)
                sub_vecs = eng.encode_texts(sub_texts, is_query=False, add_document_prefix=True, mode="gpu")
                q_vecs = eng.encode_texts(ds["q_texts"], is_query=True, add_query_prefix=True, mode="gpu")

            mx.synchronize()
            mx.clear_cache()

            q_min, q_max = _check_finite_norms(q_vecs)
            d_min, d_max = _check_finite_norms(sub_vecs)
            arrays[f"{sname}__q_vecs"] = np.ascontiguousarray(q_vecs, dtype=np.float16)
            arrays[f"{sname}__d_vecs"] = np.ascontiguousarray(sub_vecs, dtype=np.float16)
            arrays[f"{sname}__d_offsets"] = np.ascontiguousarray(offs, dtype=np.int32)
            dt_s = round(time.perf_counter() - ts, 2)
            suite_stats[sname] = {
                "n_queries": len(ds["qids"]),
                "n_docs": len(ds["dids"]),
                "n_subvecs": int(sub_vecs.shape[0]),
                "mean_subvecs_per_doc": round(float(sub_vecs.shape[0]) / max(1, len(ds["dids"])), 3),
                "q_norm_range": [q_min, q_max],
                "d_norm_range": [d_min, d_max],
                "encode_s": dt_s,
            }
            print(
                f"[{args.encoder}/{args.split}] {sname:20s} | docs={len(ds['dids']):5d} sub={sub_vecs.shape[0]:6d} "
                f"(mean={sub_vecs.shape[0]/len(ds['dids']):5.2f}) | {dt_s:5.1f}s",
                flush=True,
            )

        mem = get_unified_memory_footprint()
        del eng
        gc.collect()
        mx.clear_cache()
        total_gpu_s = round(time.perf_counter() - t0, 2)

    sw_rec = sw.finalize()
    assert float(sw_rec["swap_delta_mib"]) <= 0.0, f"Swap grew during {args.encoder}/{args.split}: {sw_rec}"

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_npz, **arrays)
    sha = hashlib.sha256(args.out_npz.read_bytes()).hexdigest()
    return {
        "encoder": "fast-pplx" if args.encoder == "pplx" else "fast-embeddinggemma-2",
        "split": args.split,
        "dim": dim,
        "sub_chunk_chars": 256,
        "npz_filename": args.out_npz.name,
        "npz_size_mb": round(args.out_npz.stat().st_size / (1024 * 1024), 2),
        "npz_sha256": f"sha256:{sha}",
        "total_gpu_s": total_gpu_s,
        "peak_footprint_gb": round(float(mem["peak_footprint_gb"]), 4),
        "swap_window": {
            "label": sw_rec.get("label"),
            "wait_s": sw_rec.get("wait_s"),
            "hold_s": sw_rec.get("hold_s"),
            "swap_delta_mib": sw_rec.get("swap_delta_mib"),
            "free_mem_gib_start": sw_rec.get("free_mem_gib_start"),
            "finalized": sw_rec.get("finalized"),
        },
        "suites": suite_stats,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract NanoBEIR-en sub-chunk embeddings on Base M5.")
    ap.add_argument("--encoder", choices=("pplx", "emb2"), required=True)
    ap.add_argument("--split", choices=("part1", "part2", "all12"), required=True)
    ap.add_argument("--out-npz", type=Path, required=True)
    ap.add_argument("--receipt-json", type=Path, required=True)
    ap.add_argument("--lock-path", type=str, default="/tmp/m5_gpu_validation.lock")
    ap.add_argument("--min-free-mem-gib", type=float, default=8.0)
    args = ap.parse_args()

    rec = run_extract(args)
    args.receipt_json.parent.mkdir(parents=True, exist_ok=True)
    args.receipt_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
