#!/usr/bin/env python3
"""Build CoreML FP16 Neural Engine (.mlmodelc) sequence buckets from artifacts/weights/bge_small_f16.npz.

Requires Python 3.12 + coremltools>=8.0 (only needed if regenerating .mlmodelc bundles).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np

try:
    from fast_shared.parallel_coreml import (
        atomic_publish_dir,
        compile_buckets_parallel,
        default_compile_jobs,
    )
except ModuleNotFoundError:  # pragma: no cover - standalone invocation without editable install
    _shared_src = Path(__file__).resolve().parents[2] / "fast-shared" / "src"
    if _shared_src.is_dir() and str(_shared_src) not in sys.path:
        sys.path.insert(0, str(_shared_src))
    from fast_shared.parallel_coreml import (
        atomic_publish_dir,
        compile_buckets_parallel,
        default_compile_jobs,
    )

# Smallest positive normal IEEE-754 binary16 value: 2^-14 ~= 6.103515625e-5.
# Clamping LayerNorm epsilon to >= MIN_FP16_LAYERNORM_EPS prevents np.float16(1e-12)
# from underflowing to exact 0.0 in FP16 CoreML/ANE graphs (rsqrt(var + 0.0) -> Inf/NaN).
MIN_FP16_LAYERNORM_EPS: float = float(np.finfo(np.float16).tiny)

# Production zero-GPU-contention bucket suite matching Native/Python engine routing.
PRODUCTION_BUCKETS = [
    (1, 24),
    (1, 64),
    (1, 128),
    (1, 192),
    (1, 256),
    (8, 256),
    (1, 320),
    (1, 384),
    (1, 448),
    (1, 512),
]

# Retained for backward compatibility with external scripts/tests; (1, 256) is now included by default.
OPTIONAL_QUERY_BUCKETS = [
    (1, 256),
]

MULTIFUNCTION_BUNDLE_NAME = "bge_ane_w8a16.mlmodelc"


def bge_function_name(batch_size: int, seq_len: int) -> str:
    """Canonical multifunction entry name for a `(B, S)` BGE-small ANE bucket."""
    return f"bge_b{int(batch_size)}_s{int(seq_len)}"


def safe_fp16_layernorm_epsilon(eps: float = 1e-12) -> np.float16:
    """Return an FP16-representable positive normal LayerNorm epsilon (>= 2^-14)."""
    clamped = max(float(eps), MIN_FP16_LAYERNORM_EPS)
    val = np.float16(clamped)
    if not np.isfinite(val) or float(val) < MIN_FP16_LAYERNORM_EPS:
        val = np.float16(MIN_FP16_LAYERNORM_EPS)
    return val


def repo_root() -> Path:
    return Path(os.environ.get("FAST_BGE_SMALL_HOME") or Path(__file__).resolve().parent.parent)


def build_bert_ane_mil(
    weights: dict[str, np.ndarray],
    batch_size: int,
    seq_len: int,
    *,
    layer_norm_eps: float = 1e-12,
):
    """Build channel-first [B, 384, 1, S] BGE-small body with split-head einsum attention and Layer-11 [CLS] slice."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    attn_scale = 1.0 / np.sqrt(32.0)
    n_heads = 12
    ln_eps = safe_fp16_layernorm_epsilon(layer_norm_eps)

    def _split_head_einsum_attn(qt, kt, vt, ext_mask_k, prefix: str):
        q_heads = mb.split(x=qt, num_splits=n_heads, axis=1, name=f"{prefix}_spq")
        k_heads = mb.split(x=kt, num_splits=n_heads, axis=1, name=f"{prefix}_spk")
        v_heads = mb.split(x=vt, num_splits=n_heads, axis=1, name=f"{prefix}_spv")
        att_heads = []
        for hi in range(n_heads):
            kt_i = mb.transpose(x=k_heads[hi], perm=[0, 3, 2, 1], name=f"{prefix}_kt{hi}")
            qk_i = mb.einsum(
                values=[kt_i, q_heads[hi]],
                equation="bkhd,bdhq->bkhq",
                name=f"{prefix}_qk{hi}",
            )
            probs_i = mb.softmax(
                x=mb.add(x=qk_i, y=ext_mask_k, name=f"{prefix}_qkb{hi}"),
                axis=1,
                name=f"{prefix}_sm{hi}",
            )
            att_i = mb.einsum(
                values=[v_heads[hi], probs_i],
                equation="bdhk,bkhq->bdhq",
                name=f"{prefix}_av{hi}",
            )
            att_heads.append(att_i)
        return mb.concat(values=att_heads, axis=1, name=f"{prefix}_acat")

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(batch_size, 384, 1, seq_len), dtype=types.fp16),
            mb.TensorSpec(shape=(batch_size, 1, 1, seq_len), dtype=types.fp16),
        ],
        opset_version=ct.target.macOS15,
    )
    def bge_body(emb_sum, ext_mask):
        ext_mask_k = mb.transpose(x=ext_mask, perm=[0, 3, 2, 1], name="ext_mask_k")
        emb_ln_w = mb.const(val=weights["embeddings.LayerNorm.weight"].astype(np.float16), name="emb_ln_w")
        emb_ln_b = mb.const(val=weights["embeddings.LayerNorm.bias"].astype(np.float16), name="emb_ln_b")
        h = mb.layer_norm(x=emb_sum, axes=[1], gamma=emb_ln_w, beta=emb_ln_b, epsilon=ln_eps)

        for l in range(11):
            p = f"encoder.layer.{l}."
            wq = weights[p + "attention.self.query.weight"].astype(np.float32) * attn_scale
            wk = weights[p + "attention.self.key.weight"].astype(np.float32)
            wv = weights[p + "attention.self.value.weight"].astype(np.float32)
            bq = weights[p + "attention.self.query.bias"].astype(np.float32) * attn_scale
            bk = weights[p + "attention.self.key.bias"].astype(np.float32)
            bv = weights[p + "attention.self.value.bias"].astype(np.float32)

            w_qkv = np.concatenate([wq, wk, wv], axis=0)[:, :, None, None].astype(np.float16)
            b_qkv = np.concatenate([bq, bk, bv], axis=0).astype(np.float16)
            qkv = mb.conv(x=h, weight=mb.const(val=w_qkv, name=f"l{l}_wqkv"), bias=mb.const(val=b_qkv, name=f"l{l}_bqkv"))
            q, k, v = mb.split(x=qkv, num_splits=3, axis=1)
            ctx = _split_head_einsum_attn(q, k, v, ext_mask_k, f"l{l}_att")

            wo = weights[p + "attention.output.dense.weight"][:, :, None, None].astype(np.float16)
            bo = weights[p + "attention.output.dense.bias"].astype(np.float16)
            ao = mb.conv(x=ctx, weight=mb.const(val=wo, name=f"l{l}_wo"), bias=mb.const(val=bo, name=f"l{l}_bo"))
            h = mb.add(x=ao, y=h)
            ln1w = mb.const(val=weights[p + "attention.output.LayerNorm.weight"].astype(np.float16), name=f"l{l}_ln1w")
            ln1b = mb.const(val=weights[p + "attention.output.LayerNorm.bias"].astype(np.float16), name=f"l{l}_ln1b")
            h = mb.layer_norm(x=h, axes=[1], gamma=ln1w, beta=ln1b, epsilon=ln_eps)

            wup = weights[p + "intermediate.dense.weight"][:, :, None, None].astype(np.float16)
            bup = weights[p + "intermediate.dense.bias"].astype(np.float16)
            up = mb.conv(x=h, weight=mb.const(val=wup, name=f"l{l}_wup"), bias=mb.const(val=bup, name=f"l{l}_bup"))
            act = mb.gelu(x=up, mode="EXACT")
            wdn = weights[p + "output.dense.weight"][:, :, None, None].astype(np.float16)
            bdn = weights[p + "output.dense.bias"].astype(np.float16)
            dn = mb.conv(x=act, weight=mb.const(val=wdn, name=f"l{l}_wdn"), bias=mb.const(val=bdn, name=f"l{l}_bdn"))
            h = mb.add(x=dn, y=h)
            ln2w = mb.const(val=weights[p + "output.LayerNorm.weight"].astype(np.float16), name=f"l{l}_ln2w")
            ln2b = mb.const(val=weights[p + "output.LayerNorm.bias"].astype(np.float16), name=f"l{l}_ln2b")
            h = mb.layer_norm(x=h, axes=[1], gamma=ln2w, beta=ln2b, epsilon=ln_eps)

        p = "encoder.layer.11."
        h_cls = mb.slice_by_index(x=h, begin=[0, 0, 0, 0], end=[batch_size, 384, 1, 1])
        wq = (weights[p + "attention.self.query.weight"].astype(np.float32) * attn_scale)[:, :, None, None].astype(np.float16)
        bq = (weights[p + "attention.self.query.bias"].astype(np.float32) * attn_scale).astype(np.float16)
        q11 = mb.conv(x=h_cls, weight=mb.const(val=wq, name="l11_wq"), bias=mb.const(val=bq, name="l11_bq"))

        wk = weights[p + "attention.self.key.weight"]
        wv = weights[p + "attention.self.value.weight"]
        bk = weights[p + "attention.self.key.bias"]
        bv = weights[p + "attention.self.value.bias"]
        w_kv = np.concatenate([wk, wv], axis=0)[:, :, None, None].astype(np.float16)
        b_kv = np.concatenate([bk, bv], axis=0).astype(np.float16)
        kv11 = mb.conv(x=h, weight=mb.const(val=w_kv, name="l11_wkv"), bias=mb.const(val=b_kv, name="l11_bkv"))
        k11, v11 = mb.split(x=kv11, num_splits=2, axis=1)

        ctx11 = _split_head_einsum_attn(q11, k11, v11, ext_mask_k, "l11_att")

        wo11 = weights[p + "attention.output.dense.weight"][:, :, None, None].astype(np.float16)
        bo11 = weights[p + "attention.output.dense.bias"].astype(np.float16)
        ao11 = mb.conv(x=ctx11, weight=mb.const(val=wo11, name="l11_wo"), bias=mb.const(val=bo11, name="l11_bo"))
        hc = mb.add(x=ao11, y=h_cls)
        hc = mb.layer_norm(
            x=hc,
            axes=[1],
            gamma=mb.const(val=weights[p + "attention.output.LayerNorm.weight"].astype(np.float16), name="l11_ln1w"),
            beta=mb.const(val=weights[p + "attention.output.LayerNorm.bias"].astype(np.float16), name="l11_ln1b"),
            epsilon=ln_eps,
        )
        wup11 = weights[p + "intermediate.dense.weight"][:, :, None, None].astype(np.float16)
        bup11 = weights[p + "intermediate.dense.bias"].astype(np.float16)
        up11 = mb.conv(x=hc, weight=mb.const(val=wup11, name="l11_wup"), bias=mb.const(val=bup11, name="l11_bup"))
        act11 = mb.gelu(x=up11, mode="EXACT")
        wdn11 = weights[p + "output.dense.weight"][:, :, None, None].astype(np.float16)
        bdn11 = weights[p + "output.dense.bias"].astype(np.float16)
        dn11 = mb.conv(x=act11, weight=mb.const(val=wdn11, name="l11_wdn"), bias=mb.const(val=bdn11, name="l11_bdn"))
        hc = mb.add(x=dn11, y=hc)
        hc = mb.layer_norm(
            x=hc,
            axes=[1],
            gamma=mb.const(val=weights[p + "output.LayerNorm.weight"].astype(np.float16), name="l11_ln2w"),
            beta=mb.const(val=weights[p + "output.LayerNorm.bias"].astype(np.float16), name="l11_ln2b"),
            epsilon=ln_eps,
        )
        return mb.squeeze(x=hc, axes=[2, 3], name="cls_emb")

    return bge_body


_WORKER_NPZ_CACHE: dict[tuple[str, int], dict[str, np.ndarray]] = {}


def _convert_bge_mlmodel(
    weights: dict[str, np.ndarray],
    batch_size: int,
    seq_len: int,
    *,
    layer_norm_eps: float = 1e-12,
    quantize_w8a16: bool = True,
):
    import coremltools as ct
    import coremltools.optimize.coreml as cto

    prog = build_bert_ane_mil(weights, batch_size, seq_len, layer_norm_eps=layer_norm_eps)
    mlmodel = ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        skip_model_load=True,
    )
    if quantize_w8a16:
        qcfg = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(
                mode="linear_symmetric",
                dtype="int8",
                granularity="per_channel",
            )
        )
        mlmodel = cto.linear_quantize_weights(mlmodel, config=qcfg)
    return mlmodel


def compile_bucket(
    weights: dict[str, np.ndarray],
    ane_dir: Path,
    batch_size: int,
    seq_len: int,
    *,
    layer_norm_eps: float = 1e-12,
    quantize_w8a16: bool = True,
) -> Path:
    import coremltools as ct
    import shutil
    import tempfile

    suffix = "w8a16" if quantize_w8a16 else "fp16"
    tag = f"bge_b{batch_size}_s{seq_len}_{suffix}"
    out_mlmodelc = ane_dir / f"{tag}.mlmodelc"

    t0 = time.perf_counter()
    mlmodel = _convert_bge_mlmodel(
        weights,
        batch_size,
        seq_len,
        layer_norm_eps=layer_norm_eps,
        quantize_w8a16=quantize_w8a16,
    )
    with tempfile.TemporaryDirectory(prefix=f"{tag}_") as tmp_dir:
        pkg_path = Path(tmp_dir) / f"{tag}.mlpackage"
        mlmodel.save(str(pkg_path))
        compiled_tmp = Path(ct.utils.compile_model(str(pkg_path)))
        try:
            atomic_publish_dir(compiled_tmp, out_mlmodelc, move=True)
        except Exception:
            shutil.rmtree(compiled_tmp, ignore_errors=True)
            raise
    print(f"Built {tag}.mlmodelc in {time.perf_counter() - t0:.2f}s -> {out_mlmodelc}", flush=True)
    return out_mlmodelc


def _save_bge_mlpackage_task(task: tuple[str, str, int, int, float, bool]) -> tuple[str, str]:
    """Top-level `spawn`-safe worker saving one `(B, S)` `.mlpackage` for multifunction merging."""
    npz_path_str, pkg_dir_str, batch_size, seq_len, layer_norm_eps, quantize_w8a16 = task
    npz_p = Path(npz_path_str)
    cache_key = (str(npz_p), npz_p.stat().st_mtime_ns)
    weights = _WORKER_NPZ_CACHE.get(cache_key)
    if weights is None:
        with np.load(npz_p) as npz_obj:
            weights = {k: npz_obj[k] for k in npz_obj.files}
        _WORKER_NPZ_CACHE.clear()
        _WORKER_NPZ_CACHE[cache_key] = weights
    fn_name = bge_function_name(batch_size, seq_len)
    mlmodel = _convert_bge_mlmodel(
        weights,
        int(batch_size),
        int(seq_len),
        layer_norm_eps=float(layer_norm_eps),
        quantize_w8a16=bool(quantize_w8a16),
    )
    pkg_path = Path(pkg_dir_str) / f"{fn_name}.mlpackage"
    mlmodel.save(str(pkg_path))
    return fn_name, str(pkg_path)


def _compile_bge_bucket_task(task: tuple[str, str, int, int, float, bool]) -> str:
    """Top-level `spawn`-safe worker task compiling one `(B, S)` BGE-small `.mlmodelc` bucket."""
    npz_path_str, ane_dir_str, batch_size, seq_len, layer_norm_eps, quantize_w8a16 = task
    npz_p = Path(npz_path_str)
    cache_key = (str(npz_p), npz_p.stat().st_mtime_ns)
    weights = _WORKER_NPZ_CACHE.get(cache_key)
    if weights is None:
        with np.load(npz_p) as npz_obj:
            weights = {k: npz_obj[k] for k in npz_obj.files}
        _WORKER_NPZ_CACHE.clear()
        _WORKER_NPZ_CACHE[cache_key] = weights
    out_path = compile_bucket(
        weights,
        Path(ane_dir_str),
        int(batch_size),
        int(seq_len),
        layer_norm_eps=float(layer_norm_eps),
        quantize_w8a16=bool(quantize_w8a16),
    )
    return str(out_path)


def _parse_bucket_specs(spec: str) -> list[tuple[int, int]]:
    buckets: list[tuple[int, int]] = []
    for raw in spec.split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if "x" not in tok:
            raise ValueError(f"Invalid bucket spec {raw!r}; expected '<B>x<S>' (e.g. '1x64,8x256').")
        b_str, s_str = tok.split("x", 1)
        b_val, s_val = int(b_str), int(s_str)
        if b_val < 1 or s_val < 1:
            raise ValueError(f"Bucket dimensions must be >= 1, got {raw!r}")
        buckets.append((b_val, s_val))
    if not buckets:
        raise ValueError("At least one bucket specification is required.")
    return buckets


def build_multifunction_bundle(
    npz_path: Path,
    ane_dir: Path,
    buckets: Sequence[tuple[int, int]],
    *,
    jobs: int | None = None,
    layer_norm_eps: float = 1e-12,
    quantize_w8a16: bool = True,
    bundle_name: str = MULTIFUNCTION_BUNDLE_NAME,
) -> Path:
    """Export all `(B, S)` buckets in parallel, deduplicate shared W8A16 weights via `save_multifunction`, and compile."""
    import coremltools as ct
    import shutil
    import tempfile

    if not buckets:
        raise ValueError("At least one (B, S) bucket is required for multifunction compilation.")
    ane_dir.mkdir(parents=True, exist_ok=True)
    eff_jobs = default_compile_jobs(jobs)
    out_mlmodelc = ane_dir / bundle_name

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="bge_mf_stage_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        tasks = [
            (
                str(npz_path.resolve()),
                str(tmp_root),
                int(b),
                int(s),
                float(layer_norm_eps),
                bool(quantize_w8a16),
            )
            for b, s in buckets
        ]
        results = compile_buckets_parallel(
            tasks,
            _save_bge_mlpackage_task,
            max_workers=eff_jobs,
            label_fn=lambda t: bge_function_name(t[2], t[3]),
            extra_sys_paths=(Path(__file__).resolve().parent,),
        )

        desc = ct.utils.MultiFunctionDescriptor()
        default_fn: str | None = None
        for res in results:
            fn_name, pkg_path_str = res.value
            desc.add_function(pkg_path_str, "main", fn_name)
            if default_fn is None:
                default_fn = fn_name
        assert default_fn is not None
        desc.default_function_name = default_fn

        merged_pkg = tmp_root / "bge_merged.mlpackage"
        ct.utils.save_multifunction(desc, str(merged_pkg))
        compiled_tmp = Path(ct.utils.compile_model(str(merged_pkg)))
        try:
            atomic_publish_dir(compiled_tmp, out_mlmodelc, move=True)
        except Exception:
            shutil.rmtree(compiled_tmp, ignore_errors=True)
            raise

    for b, s in buckets:
        for sym_suffix in ("fp16", "w8a16"):
            link_p = ane_dir / f"bge_b{int(b)}_s{int(s)}_{sym_suffix}.mlmodelc"
            if link_p == out_mlmodelc:
                continue
            if link_p.exists() or link_p.is_symlink():
                if link_p.is_symlink() or link_p.is_file():
                    link_p.unlink()
                else:
                    shutil.rmtree(link_p)
            os.symlink(out_mlmodelc.name, link_p)

    print(
        f"Built multifunction {bundle_name} ({len(buckets)} functions) in {time.perf_counter() - t0:.2f}s -> {out_mlmodelc}",
        flush=True,
    )
    return out_mlmodelc


def build_buckets(
    npz_path: Path,
    ane_dir: Path,
    buckets: Sequence[tuple[int, int]],
    *,
    jobs: int | None = None,
    layer_norm_eps: float = 1e-12,
    quantize_w8a16: bool = True,
) -> list[Path]:
    """Compile separate BGE-small CoreML buckets across `spawn` workers in deterministic order."""
    ane_dir.mkdir(parents=True, exist_ok=True)
    eff_jobs = default_compile_jobs(jobs)
    suffix = "w8a16" if quantize_w8a16 else "fp16"
    tasks = [
        (
            str(npz_path.resolve()),
            str(ane_dir.resolve()),
            int(b),
            int(s),
            float(layer_norm_eps),
            bool(quantize_w8a16),
        )
        for b, s in buckets
    ]
    results = compile_buckets_parallel(
        tasks,
        _compile_bge_bucket_task,
        max_workers=eff_jobs,
        label_fn=lambda t: f"bge_b{t[2]}_s{t[3]}_{suffix}",
        extra_sys_paths=(Path(__file__).resolve().parent,),
    )
    return [Path(res.value) for res in results]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile CoreML W8A16 multifunction ANE bundle (or separate buckets).")
    parser.add_argument("--home", type=Path, default=repo_root())
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override output directory for compiled .mlmodelc bundles (default: <home>/artifacts/ane_models).",
    )
    parser.add_argument(
        "--include-s256-query",
        action="store_true",
        help="Compatibility flag (bge_b1_s256 is now included in default buckets).",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Disable symmetric W8A16 weight quantization and keep FP16 weights.",
    )
    parser.add_argument(
        "--separate-buckets",
        action="store_true",
        help="Emit individual per-bucket .mlmodelc directories instead of a unified multifunction bundle.",
    )
    parser.add_argument(
        "--buckets",
        default=None,
        help="Optional comma-separated BxS subset, e.g. '1x24,1x64,1x128,1x192'.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help=f"Parallel CoreML worker processes (default: min(4, cpu_count)={default_compile_jobs()}).",
    )
    args = parser.parse_args()

    home = args.home.resolve()
    npz_path = home / "artifacts" / "weights" / "bge_small_f16.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Run scripts/export_weights.py first to create {npz_path}")

    ane_dir = args.out_dir.resolve() if args.out_dir is not None else (home / "artifacts" / "ane_models")
    if args.buckets:
        buckets = _parse_bucket_specs(args.buckets)
    else:
        buckets = list(PRODUCTION_BUCKETS)
        if args.include_s256_query:
            for item in OPTIONAL_QUERY_BUCKETS:
                if item not in buckets:
                    buckets.append(item)

    eff_jobs = default_compile_jobs(args.jobs)
    quantize_w8a16 = not args.fp16
    t0 = time.perf_counter()
    if args.separate_buckets:
        built = build_buckets(npz_path, ane_dir, buckets, jobs=eff_jobs, quantize_w8a16=quantize_w8a16)
        print(
            f"Compiled {len(built)} BGE-small ANE bucket(s) with jobs={min(eff_jobs, len(built))} "
            f"in {time.perf_counter() - t0:.2f}s -> {ane_dir}",
            flush=True,
        )
    else:
        bundle_name = MULTIFUNCTION_BUNDLE_NAME if quantize_w8a16 else "bge_ane_fp16.mlmodelc"
        build_multifunction_bundle(
            npz_path,
            ane_dir,
            buckets,
            jobs=eff_jobs,
            quantize_w8a16=quantize_w8a16,
            bundle_name=bundle_name,
        )


if __name__ == "__main__":
    main()
