#!/usr/bin/env python3
"""Train a Gemma-4 E2B LoRA on ready-made token sequences, fuse it, 8-bit pack it, and compile its ANE bundle.

  1. BF16 LoRA SFT (rank 24, layers 12..34) on the `(token ids, prompt length)` pairs in `--pairs`. The loss
     covers the tokens after the prompt only. `B=1` with gradient accumulation is faster per example than `B=2`
     on a 48 GB M4 Pro (about 440 tok/s). On the first task this trained (3,077 documents, 3.8 h per epoch) one
     epoch was the measured optimum: a second pass raised held-out loss and lowered end-to-end scores.
  2. Exact `float32 -> BF16` LoRA merge, then `pack_checkpoint.py` (8-bit g64 non-MLP, BF16 MLP, 162,304-token
     Latin-Extended `lm_head` remap). Each `--checkpoint-config` file is copied into the checkpoint.
  3. Checkpoint-scoped Early14 Linear-W8 + AWQ-MSE CoreML prefill bundle via `build_ane_models.py`.

The caller owns the task: what the prompts say, what the answers are, which examples are held out. `--pairs` is a
JSON file `{"train": [[ids, prompt_len], ...], "valid": [[ids, prompt_len], ...], "stats": {...}}`, tokenized
with the base snapshot's tokenizer and chat template by your downstream task pipeline.

Run with a Python environment that has `mlx_lm` with Gemma-4 support installed.
"""

from __future__ import annotations

import argparse
import contextlib
from contextlib import contextmanager
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
_SHARED_SRC_DIR = REPO_ROOT.parent / "fast-shared" / "src"
if _SHARED_SRC_DIR.is_dir() and str(_SHARED_SRC_DIR) not in sys.path:
    sys.path.append(str(_SHARED_SRC_DIR))

def _resolve_hf_bf16_base_dir() -> Path:
    hub_snaps = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--mlx-community--gemma-4-e2b-it-bf16"
        / "snapshots"
    )
    if hub_snaps.is_dir():
        snaps = sorted(p for p in hub_snaps.iterdir() if p.is_dir() and any(p.glob("*.safetensors")))
        if snaps:
            return snaps[-1]
    return hub_snaps / "latest"


DEFAULT_BF16_BASE_DIR = _resolve_hf_bf16_base_dir()
_VENV_PY = REPO_ROOT / ".venv/bin/python"
DEFAULT_FG4_PYTHON = _VENV_PY if _VENV_PY.exists() else Path(shutil.which("python3") or "python3")
HW_LOCK_PATH = Path("/tmp/m4_gpu_validation.lock")

@contextmanager
def acquire_hw_lock(label: str) -> Iterator[None]:
    HW_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(HW_LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()} {label} {time.time():.3f}\n".encode("utf-8"))
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def build_length_bucketed_batches(
    items: list[tuple[list[int], int]],
    *,
    batch_size: int = 4,
    max_batch_tokens: int = 7600,
    pool_factor: int = 24,
    seed: int = 20261117,
) -> list[list[tuple[list[int], int]]]:
    """Group sequences of similar length into causal right-padded mini-batches (`B<=batch_size`, `B*L<=max_batch_tokens`)."""
    rng = random.Random(seed)
    perm = list(items)
    rng.shuffle(perm)
    pool_sz = max(batch_size * pool_factor, batch_size)
    batches: list[list[tuple[list[int], int]]] = []

    for p0 in range(0, len(perm), pool_sz):
        pool = sorted(perm[p0 : p0 + pool_sz], key=lambda x: len(x[0]))
        cur: list[tuple[list[int], int]] = []
        cur_max_l = 0
        for it in pool:
            l_in = len(it[0]) - 1
            next_max = max(cur_max_l, l_in)
            if cur and (len(cur) >= batch_size or (len(cur) + 1) * next_max > max_batch_tokens):
                batches.append(cur)
                cur = [it]
                cur_max_l = l_in
            else:
                cur.append(it)
                cur_max_l = next_max
        if cur:
            batches.append(cur)

    rng.shuffle(batches)
    return batches


def compute_safe_memory_limit_gb(
    requested_gb: float | None,
    host_ram_gib: float,
    max_rec_ws_bytes: int | None = None,
    *,
    force: bool = False,
) -> float:
    """Compute a safe MLX memory limit in GiB so <=24 GiB hosts (Base M5) never wedge macOS wired memory."""
    if max_rec_ws_bytes is not None and int(max_rec_ws_bytes) > 0:
        rec_gb = (int(max_rec_ws_bytes) / float(1024**3)) * 0.92
    elif host_ram_gib > 0.0:
        rec_gb = host_ram_gib * 0.75
    else:
        rec_gb = 18.0
    if host_ram_gib > 0.0:
        rec_gb = min(rec_gb, max(4.0, host_ram_gib - 4.0))
    safe_cap = round(max(4.0, rec_gb), 2)
    if requested_gb is None:
        return round(min(38.0, safe_cap), 2)
    if force:
        return float(requested_gb)
    return round(min(float(requested_gb), safe_cap), 2)


def _resolve_default_base_snap(*, qlora_8bit: bool, host_ram_gib: float) -> Path:
    """Prefer a local pre-stripped / pre-quantized text-only checkpoint on <36 GiB hosts so 10.24 GB multimodal BF16 is never loaded."""
    if qlora_8bit or (0.0 < host_ram_gib < 36.0):
        try:
            from fast_gemma4.paths import resolve_paths

            p_fused = resolve_paths().fused_model_dir
            if p_fused.is_dir() and any(p_fused.glob("*.safetensors")):
                return p_fused
        except Exception:
            pass
        hub_root = Path.home() / ".cache" / "huggingface" / "hub"
        for repo_dir_name in (
            "models--mlx-community--gemma-4-e2b-it-8bit",
            "models--mlx-community--gemma-4-E2B-it-8bit",
            "models--mlx-community--gemma-4-e2b-it-4bit",
            "models--mlx-community--gemma-4-E2B-it-MLX-4bit",
        ):
            snaps_dir = hub_root / repo_dir_name / "snapshots"
            if snaps_dir.is_dir():
                snaps = sorted(p for p in snaps_dir.iterdir() if p.is_dir() and any(p.glob("*.safetensors")))
                if snaps:
                    return snaps[-1]
    return DEFAULT_BF16_BASE_DIR


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for `train_lora.py` (pure Python, zero MLX import)."""
    ap = argparse.ArgumentParser(description="Train a Gemma-4 E2B/E4B LoRA on token pairs, then fuse and pack BF16->8bit")
    ap.add_argument("--base-snap", type=Path, default=None, help="Base checkpoint directory (defaults to text-only pre-quantized on <36 GiB / --qlora-8bit, else BF16)")
    ap.add_argument("--pairs", type=Path, default=None, help="JSON of tokenized train/valid pairs; required unless --fuse-only")
    ap.add_argument("--checkpoint-config", type=Path, action="append", default=[],
                    help="a JSON file to copy into the fused checkpoint under its own name (repeatable)")
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--out-model-dir", type=Path, required=True)
    ap.add_argument("--num-layers", type=int, default=23)
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=2, help="batches per optimizer step")
    ap.add_argument("--max-batch-tokens", type=int, default=3800)
    ap.add_argument(
        "--ckpt-tokens",
        type=int,
        default=None,
        help="activation-checkpoint batches above this size (default: 2200 for BF16, 512 on <=24 GB / 1280 on >=36 GB for --qlora-8bit)",
    )
    ap.add_argument(
        "--pack-tokens",
        type=int,
        default=0,
        help="fixed-bin varlen sequence packing capacity (e.g. 2048 or 4096); 0 disables packing",
    )
    ap.add_argument(
        "--loss-norm",
        choices=("token", "example"),
        default="token",
        help="answer loss weighting in packed bins (token-mean or example-mean)",
    )
    ap.add_argument(
        "--no-fixed-pad",
        action="store_true",
        help="disable trailing bin padding to --pack-tokens (allows variable bin shapes)",
    )
    ap.add_argument(
        "--qlora-8bit",
        action="store_true",
        help="quantize frozen trunk (including embed_tokens & PLE) to 8-bit g64 with BF16 LoRA adapters",
    )
    emb_q_grp = ap.add_mutually_exclusive_group()
    emb_q_grp.add_argument(
        "--qlora-quantize-lm-head",
        dest="qlora_quantize_lm_head",
        action="store_true",
        help="quantize tied embed_tokens/lm_head to 8-bit g64 under --qlora-8bit (enabled by default)",
    )
    emb_q_grp.add_argument(
        "--no-qlora-quantize-lm-head",
        dest="qlora_quantize_lm_head",
        action="store_false",
        help="keep tied embed_tokens/lm_head in BF16 under --qlora-8bit",
    )
    ap.set_defaults(qlora_quantize_lm_head=True)
    ap.add_argument(
        "--bf16-lora",
        action="store_true",
        help="cast LoRA (A, B) adapter weights to BF16 (automatically enabled under --qlora-8bit)",
    )
    ap.add_argument(
        "--shared-sys-kv",
        action="store_true",
        help="reuse differentiable system-prefix KV across grad_accum micro-batches",
    )
    ap.add_argument(
        "--min-shared-prefix",
        type=int,
        default=32,
        help="minimum common prefix tokens required to activate --shared-sys-kv",
    )
    ap.add_argument(
        "--no-compile",
        action="store_true",
        help="disable @mx.compile on chunked softcap+CE and AdamW updates (for A/B baselines)",
    )
    ap.add_argument(
        "--anti-forgetting",
        choices=("none", "proud_clamped", "nullspace_lora", "mol_proud_clamped"),
        default="none",
        help="opt-in anti-forgetting subspace adapter mode from fs-c3tf (default: none = standard LoRA)",
    )
    ap.add_argument(
        "--clean-anchor-pairs",
        type=Path,
        default=None,
        help="JSON of tokenized clean-anchor pairs for C_clean covariance calibration when --anti-forgetting != none",
    )
    ap.add_argument(
        "--clean-anchor-max-docs",
        type=int,
        default=64,
        help="maximum clean-anchor documents used for FP64 C_clean calibration",
    )
    ap.add_argument(
        "--nullspace-energy",
        type=float,
        default=0.95,
        help="clean-anchor spectrum energy fraction suppressed by nullspace_lora P_perp",
    )
    ap.add_argument(
        "--proud-gamma",
        type=float,
        default=None,
        help="Optional fixed PROUD second-moment damping factor gamma; omit to use parameter-free OAS shrinkage (fs-ciex)",
    )
    ap.add_argument(
        "--proud-shrinkage",
        choices=("auto", "oas", "fixed"),
        default="auto",
        help="PROUD whitening shrinkage mode ('auto' defaults to 'oas' unless --proud-gamma is set)",
    )
    ap.add_argument(
        "--proud-lambda",
        type=float,
        default=0.01,
        help="PROUD isometric Frobenius regularization weight lambda",
    )
    ap.add_argument(
        "--residual-clamp-ratio",
        type=float,
        default=0.15,
        help="hard per-token residual norm clamp max_ratio for proud_clamped / mol_proud_clamped",
    )
    ap.add_argument(
        "--ood-eval-pairs",
        type=Path,
        default=None,
        help="Optional JSON of held-out OOD/anchor pairs scored at eval checkpoints by OodEarlyAbortGuard",
    )
    ap.add_argument(
        "--ood-early-abort",
        action="store_true",
        help="Enable OodEarlyAbortGuard early abort on anchor/OOD loss spikes during eval checkpoints",
    )
    ap.add_argument(
        "--ood-max-anchor-loss-ratio",
        type=float,
        default=1.35,
        help="Max anchor/OOD eval loss ratio vs baseline before OodEarlyAbortGuard aborts (default: 1.35)",
    )
    ap.add_argument(
        "--ood-max-drop",
        type=float,
        default=0.02,
        help="Max held-out OOD score drop vs baseline before OodEarlyAbortGuard aborts (default: 0.02)",
    )
    ap.add_argument(
        "--ood-patience",
        type=int,
        default=1,
        help="Consecutive failing eval checkpoints before OodEarlyAbortGuard aborts (default: 1)",
    )
    ap.add_argument("--val-loss-docs", type=int, default=96, help="held-out docs scored at each eval")
    ap.add_argument("--resume", action="store_true", help="continue from adapters_last + train_state.json")
    ap.add_argument("--init-adapter", type=Path, default=None, help="warm-start weights for a fresh schedule")
    ap.add_argument("--data-seed", type=int, default=20261117, help="batch-order seed; change it for a warm restart")
    ap.add_argument("--seed", type=int, default=20261117, help="LoRA init and dropout seed")
    ap.add_argument("--train-only", action="store_true", help="stop after training; skip fuse, pack and ANE")
    ap.add_argument(
        "--memory-limit-gb",
        type=float,
        default=None,
        help="hard MLX memory limit in GiB (auto-clamped to host RAM / recommended working set unless --force-memory-limit)",
    )
    ap.add_argument("--force-memory-limit", action="store_true", help="Bypass host RAM safety clamp on --memory-limit-gb")
    ap.add_argument("--vocab-out", type=int, default=162304)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--min-lr", type=float, default=1.8e-5)
    ap.add_argument("--warmup-steps", type=int, default=30, help="optimizer steps")
    ap.add_argument("--eval-every", type=int, default=400, help="batches")
    ap.add_argument("--smoke-steps", type=int, default=0, help="Run N steps only to measure step timing")
    ap.add_argument("--fuse-only", action="store_true", help="Skip training and fuse+pack existing adapters_best")
    ap.add_argument("--skip-ane", action="store_true", help="Skip Step 3 CoreML ANE compilation")
    ap.add_argument("--ane-variant", choices=("fp16", "w8", "both"), default="fp16", help="ANE bundle variant for Step 3")
    ap.add_argument("--calib-file", type=Path, default=None, help="Optional domain corpus for AWQ-MSE W8 calibration")
    decontam_grp = ap.add_mutually_exclusive_group()
    decontam_grp.add_argument(
        "--decontaminate-benchmarks",
        dest="decontaminate_benchmarks",
        action="store_true",
        help="filter tokenized train pairs against local cached outcome benchmarks (default: enabled when cache exists)",
    )
    decontam_grp.add_argument(
        "--no-decontaminate-benchmarks",
        dest="decontaminate_benchmarks",
        action="store_false",
        help="disable pre-training outcome-benchmark decontamination guard",
    )
    ap.set_defaults(decontaminate_benchmarks=True)
    ap.add_argument(
        "--strict-decontaminate",
        action="store_true",
        help="fail fast if any outcome-benchmark leak is detected in --pairs",
    )
    ap.add_argument(
        "--benchmark-cache-dir",
        type=Path,
        default=None,
        help="override local outcome-benchmarks cache directory for decontamination",
    )
    ap.add_argument("--no-hw-lock", action="store_true", help="do not wait on the shared GPU lock (fuse/pack beside a paused run)")
    return ap


def resolve_anti_forgetting_config(args: argparse.Namespace) -> dict[str, Any]:
    """Validate opt-in `--anti-forgetting` CLI options (`fs-c3tf` + `fs-ciex` OAS; zero MLX import)."""
    mode = str(getattr(args, "anti_forgetting", "none"))
    if mode not in ("none", "proud_clamped", "nullspace_lora", "mol_proud_clamped"):
        raise ValueError(f"Unsupported --anti-forgetting mode: {mode!r}")
    if mode == "none":
        return {"mode": "none", "enabled": False}

    nullspace_energy = float(args.nullspace_energy)
    raw_gamma = getattr(args, "proud_gamma", None)
    raw_shrinkage = str(getattr(args, "proud_shrinkage", "auto"))
    if raw_shrinkage not in ("auto", "oas", "fixed"):
        raise ValueError(f"Unsupported --proud-shrinkage mode: {raw_shrinkage!r}")
    shrinkage_mode = ("oas" if raw_gamma is None else "fixed") if raw_shrinkage == "auto" else raw_shrinkage
    if raw_gamma is not None:
        proud_gamma: float | None = float(raw_gamma)
        if proud_gamma <= 0.0:
            raise ValueError(f"--proud-gamma must be > 0, got {proud_gamma}")
    else:
        proud_gamma = 0.01 if shrinkage_mode == "fixed" else None
    proud_lambda = float(args.proud_lambda)
    clamp_ratio = float(args.residual_clamp_ratio)
    max_docs = int(args.clean_anchor_max_docs)

    if not (0.0 < nullspace_energy < 1.0):
        raise ValueError(f"--nullspace-energy must be in (0, 1), got {nullspace_energy}")
    if proud_lambda < 0.0:
        raise ValueError(f"--proud-lambda must be >= 0, got {proud_lambda}")
    if clamp_ratio <= 0.0:
        raise ValueError(f"--residual-clamp-ratio must be > 0, got {clamp_ratio}")
    if max_docs <= 0:
        raise ValueError(f"--clean-anchor-max-docs must be > 0, got {max_docs}")
    if not getattr(args, "fuse_only", False) and getattr(args, "clean_anchor_pairs", None) is None:
        raise ValueError(f"--clean-anchor-pairs is required when --anti-forgetting={mode}")
    if mode in ("proud_clamped", "mol_proud_clamped") and not getattr(args, "train_only", False):
        raise ValueError(
            f"--anti-forgetting={mode} uses nonlinear per-token residual norm clamping and cannot be "
            "statically folded into linear weights; pass --train-only (or use --anti-forgetting=nullspace_lora "
            "for zero-overhead linear weight fusion)."
        )

    return {
        "mode": mode,
        "enabled": True,
        "clean_anchor_pairs": str(args.clean_anchor_pairs) if args.clean_anchor_pairs is not None else None,
        "clean_anchor_max_docs": max_docs,
        "nullspace_energy": nullspace_energy,
        "proud_shrinkage_mode": shrinkage_mode,
        "proud_gamma": proud_gamma,
        "proud_lambda": proud_lambda,
        "residual_clamp_ratio": clamp_ratio,
        "linearly_mergeable": mode == "nullspace_lora",
    }


def build_ood_early_abort_guard(args: argparse.Namespace) -> tuple[Any | None, Path | None]:
    """Build optional `OodEarlyAbortGuard` + anchor/OOD pairs path from CLI args (zero MLX import)."""
    enabled = bool(getattr(args, "ood_early_abort", False)) or getattr(args, "ood_eval_pairs", None) is not None
    if not enabled:
        return None, None
    ood_pairs = getattr(args, "ood_eval_pairs", None) or getattr(args, "clean_anchor_pairs", None)
    if ood_pairs is None and not getattr(args, "fuse_only", False):
        raise ValueError("--ood-early-abort requires --ood-eval-pairs or --clean-anchor-pairs")
    from fast_shared.subspace_adapter import OodEarlyAbortGuard  # noqa: PLC0415

    guard = OodEarlyAbortGuard(
        max_ood_drop=float(getattr(args, "ood_max_drop", 0.02)),
        max_anchor_loss_ratio=float(getattr(args, "ood_max_anchor_loss_ratio", 1.35)),
        patience=int(getattr(args, "ood_patience", 1)),
        raise_on_abort=False,
    )
    return guard, (Path(ood_pairs) if ood_pairs is not None else None)


def export_proud_adapter_npz(
    dest_path: str | Path,
    adapter: Any,
    *,
    target_key: str,
    adapter_id: str = "proud_v1",
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Export trained PROUD `(P_fixed, B, norm_clamp_ratio)` into a loadable `proud_basis.npz`."""
    import numpy as np  # noqa: PLC0415
    from fast_shared.subspace_adapter import save_proud_adapter_npz  # noqa: PLC0415

    p_np = np.ascontiguousarray(np.asarray(adapter.P_fixed, dtype=np.float32))
    b_np = np.ascontiguousarray(np.asarray(adapter.B, dtype=np.float32))
    meta_out = dict(metadata) if metadata is not None else {}
    meta_out.setdefault("target_module_key", str(target_key))
    return save_proud_adapter_npz(
        dest_path,
        p_fixed={str(target_key): p_np},
        b_weights={str(target_key): b_np},
        adapter_id=str(adapter_id),
        norm_clamp_ratio=getattr(adapter, "norm_clamp_ratio", None),
        metadata=meta_out,
    )


def project_lora_tree_grads_nullspace(grads: Any, p_perp_by_dim: dict[int, Any]) -> Any:
    """Recursively project `lora_a` `[d_in, rank]` gradients onto matching `P_perp` (`fs-c3tf`)."""
    if not p_perp_by_dim:
        return grads
    from fast_shared.subspace_adapter import project_lora_grad_nullspace_mx  # noqa: PLC0415

    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            out: dict[Any, Any] = {}
            for k, v in node.items():
                if k == "lora_a" and hasattr(v, "ndim") and int(v.ndim) == 2:
                    pp = p_perp_by_dim.get(int(v.shape[0]))
                    out[k] = project_lora_grad_nullspace_mx(v, pp, input_axis=0) if pp is not None else v
                else:
                    out[k] = _walk(v)
            return out
        if isinstance(node, list):
            return [_walk(x) for x in node]
        if isinstance(node, tuple):
            return tuple(_walk(x) for x in node)
        return node

    return _walk(grads)


def project_lora_model_weights_nullspace(model: Any, p_perp_by_dim: dict[int, Any]) -> int:
    """Re-project all `LoRALinear.lora_a` `[d_in, rank]` weights onto `P_perp` to suppress momentum drift."""
    if not p_perp_by_dim:
        return 0
    from fast_shared.subspace_adapter import project_lora_grad_nullspace_mx  # noqa: PLC0415

    projected = 0
    for _, mod in model.named_modules():
        la = getattr(mod, "lora_a", None)
        if la is not None and hasattr(la, "ndim") and int(la.ndim) == 2:
            pp = p_perp_by_dim.get(int(la.shape[0]))
            if pp is not None:
                mod.lora_a = project_lora_grad_nullspace_mx(la, pp, input_axis=0)
                projected += 1
    return projected


def run_decontamination_guard(
    train_data: list[tuple[list[int], int]],
    *,
    enabled: bool = True,
    strict: bool = False,
    base_snap: Path | None = None,
    benchmark_cache_dir: Path | None = None,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
) -> tuple[list[tuple[list[int], int]], dict[str, Any]]:
    """Filter tokenized SFT training pairs against cached local outcome benchmarks (`fs-8n7v`)."""
    if not enabled:
        return train_data, {
            "enabled": False,
            "skipped_reason": "disabled",
            "total_records": len(train_data),
            "clean_records": len(train_data),
            "dropped_records": 0,
        }

    from fast_shared.decontaminate import (  # noqa: PLC0415
        DEFAULT_BENCHMARK_ROOT,
        DecontaminationIndex,
        decontaminate_tokenized_pairs,
    )

    root = Path(benchmark_cache_dir) if benchmark_cache_dir is not None else DEFAULT_BENCHMARK_ROOT
    index = DecontaminationIndex.from_cached_benchmarks(root, strict_missing=False)
    if not index.loaded_benchmarks:
        if strict:
            raise FileNotFoundError(
                f"--strict-decontaminate requires cached outcome benchmarks under {root} "
                f"(none found; missing: {index.missing_benchmarks})"
            )
        print(
            f"[decontaminate] No cached outcome benchmarks found under {root}; skipping guard.",
            flush=True,
        )
        return train_data, {
            "enabled": True,
            "skipped_reason": "no_cached_benchmarks",
            "benchmark_root": str(root),
            "loaded_benchmarks": [],
            "missing_benchmarks": list(index.missing_benchmarks),
            "total_records": len(train_data),
            "clean_records": len(train_data),
            "dropped_records": 0,
        }

    eff_decode = decode_fn
    if eff_decode is None:
        tok_json = (Path(base_snap) / "tokenizer.json") if base_snap is not None else None
        if tok_json is None or not tok_json.is_file():
            if strict:
                raise FileNotFoundError(
                    f"--strict-decontaminate requires tokenizer.json under --base-snap={base_snap}"
                )
            print(
                f"[decontaminate] tokenizer.json not found under {base_snap}; skipping token decode guard.",
                flush=True,
            )
            return train_data, {
                "enabled": True,
                "skipped_reason": "missing_tokenizer_json",
                "benchmark_root": str(root),
                "loaded_benchmarks": list(index.loaded_benchmarks),
                "missing_benchmarks": list(index.missing_benchmarks),
                "total_records": len(train_data),
                "clean_records": len(train_data),
                "dropped_records": 0,
            }
        from tokenizers import Tokenizer  # noqa: PLC0415

        tok = Tokenizer.from_file(str(tok_json))
        eff_decode = lambda ids: tok.decode(list(ids), skip_special_tokens=False)

    clean_pairs, _flagged, summary = decontaminate_tokenized_pairs(train_data, index, eff_decode)
    summary["enabled"] = True
    summary["strict"] = bool(strict)
    summary["benchmark_root"] = str(root)
    print(
        f"[decontaminate] Checked {summary['total_records']} train pairs against "
        f"{len(index.loaded_benchmarks)} benchmarks ({index.total_items} items): "
        f"dropped={summary['dropped_records']}, kept={summary['clean_records']}, "
        f"by_benchmark={json.dumps(summary['flagged_by_benchmark'], sort_keys=True)}",
        flush=True,
    )
    if strict and summary["dropped_records"] > 0:
        raise ValueError(
            f"Benchmark contamination detected in --pairs ({summary['dropped_records']}/{summary['total_records']} "
            f"flagged: {summary['flagged_by_benchmark']}); clean the dataset or omit --strict-decontaminate."
        )
    if train_data and not clean_pairs:
        raise ValueError(
            "All training pairs were dropped by benchmark decontamination; refusing to train on an empty dataset."
        )
    return clean_pairs, summary


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.pairs is None and not args.fuse_only:
        ap.error("--pairs is required unless --fuse-only is given")
    try:
        anti_cfg = resolve_anti_forgetting_config(args)
        ood_guard, ood_pairs_path = build_ood_early_abort_guard(args)
    except ValueError as exc:
        ap.error(str(exc))

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters
    from mlx_lm.utils import load_model
    from fast_shared.hw_check import host_phys_memory_gib
    from fast_gemma4.lora_accel import (
        CompiledOptimizerStep,
        build_packed_groups,
        build_shared_prefix_packed_groups,
        cast_lora_adapters_dtype,
        chunked_softcap_ce_loss,
        compute_effective_ckpt_tokens,
        compute_packed_tail_ce_loss,
        dequantize_prequantized_shard_tensors,
        find_shared_prefix_len,
        load_text_only_lora_base_model,
        pack_examples_to_bin,
        pack_suffixes_for_shared_prefix,
        quantize_frozen_trunk_8bit,
        run_frozen_prefix_packed,
        run_shared_prefix_grad_accum_step,
        strip_quantization_from_config_dict,
        unwrap_kv_shared_lora_modules,
    )

    # GPU memory is wired and cannot be paged out, so clamp cleanly to host RAM & Metal recommended working set.
    host_ram = host_phys_memory_gib(default=0.0)
    if args.base_snap is None:
        args.base_snap = _resolve_default_base_snap(qlora_8bit=args.qlora_8bit, host_ram_gib=host_ram)

    use_compile = not args.no_compile
    eff_ckpt_tokens = compute_effective_ckpt_tokens(
        args.ckpt_tokens, qlora_8bit=args.qlora_8bit, host_ram_gib=host_ram
    )

    dev_info_fn = getattr(mx, "device_info", None)
    max_rec_ws = int(dev_info_fn().get("max_recommended_working_set_size", 0)) if callable(dev_info_fn) else 0
    eff_mem_limit_gb = compute_safe_memory_limit_gb(
        args.memory_limit_gb, host_ram, max_rec_ws or None, force=args.force_memory_limit
    )
    if args.memory_limit_gb is not None and eff_mem_limit_gb < float(args.memory_limit_gb):
        print(
            f"[memory-clamp] Clamped --memory-limit-gb from {args.memory_limit_gb:.2f} GiB -> "
            f"{eff_mem_limit_gb:.2f} GiB for {host_ram:.1f} GiB host.",
            flush=True,
        )
    mx.set_memory_limit(int(eff_mem_limit_gb * 1024**3))
    mx.set_cache_limit(256 * 1024 * 1024)
    prev_wired_limit: int | None = None
    set_wl = getattr(mx, "set_wired_limit", None)
    if callable(set_wl) and max_rec_ws > 0:
        try:
            prev_wired_limit = int(set_wl(max_rec_ws))
        except Exception:
            prev_wired_limit = None
    mx.random.seed(args.seed)
    random.seed(args.seed)

    def unwrap_kv_shared_lora(model: Any) -> int:
        return unwrap_kv_shared_lora_modules(model)

    def run_frozen_prefix(model: Any, inputs: Any, first_lora_layer: int) -> tuple[Any, list[Any], list[Any], list[Any]]:
        tm = model.language_model.model
        input_embeddings = tm.embed_tokens(inputs)
        h = input_embeddings * tm.embed_scale
        if tm.hidden_size_per_layer_input:
            pli = tm._get_per_layer_inputs(inputs, input_embeddings)
            pli = tm._project_per_layer_inputs(h, pli)
            pli_list = [pli[:, :, i, :] for i in range(len(tm.layers))]
        else:
            pli_list = [None] * len(tm.layers)
        caches = [None] * len(tm.layers)
        masks = tm._make_masks(h, caches)
        intermediates: list[Any] = [(None, None)] * len(tm.layers)
        for idx in range(first_lora_layer):
            kvs, offset = intermediates[tm.previous_kvs[idx]]
            h, kvs, offset = tm.layers[idx](
                h, masks[idx], None, per_layer_input=pli_list[idx], shared_kv=kvs, offset=offset
            )
            intermediates[idx] = (kvs, offset)
        return h, masks, intermediates, pli_list

    def make_padded_batch(batch: list[tuple[list[int], int]]) -> tuple[Any, list[tuple[int, int]], Any]:
        """Right-pad causal sequences (`cos=1.0` exact on valid prefix!) and pack flat answer targets."""
        max_in = max(len(f_ids) - 1 for f_ids, _ in batch)
        in_rows: list[list[int]] = []
        spans: list[tuple[int, int]] = []
        y_flat: list[int] = []
        for f_ids, p_len in batch:
            inp = f_ids[:-1]
            pad_n = max_in - len(inp)
            in_rows.append(inp + [0] * pad_n)
            spans.append((p_len - 1, len(f_ids) - 1))
            y_flat.extend(f_ids[p_len:])
        return mx.array(in_rows, dtype=mx.int32), spans, mx.array(y_flat, dtype=mx.int32)

    def compute_batched_tail_ce_loss(
        model: Any,
        h: Any,
        masks: list[Any],
        prefix_intermediates: list[Any],
        pli_list: list[Any],
        spans: list[tuple[int, int]],
        y_flat: Any,
        first_lora_layer: int,
        use_ckpt: bool = False,
    ) -> Any:
        lm = model.language_model
        tm = lm.model
        intermediates = list(prefix_intermediates)
        for idx in range(first_lora_layer, len(tm.layers)):
            kvs, offset = intermediates[tm.previous_kvs[idx]]
            layer = tm.layers[idx]
            if use_ckpt:

                def _ckpt_fn(h_in: Any, m_in: Any, pli_in: Any, kvs_in: Any, off_in: Any, _l: Any = layer) -> Any:
                    return _l(h_in, m_in, None, per_layer_input=pli_in, shared_kv=kvs_in, offset=off_in)

                h, kvs, offset = nn.utils.checkpoint(layer, _ckpt_fn)(
                    h, masks[idx], pli_list[idx], kvs, offset
                )
            else:
                h, kvs, offset = layer(
                    h, masks[idx], None, per_layer_input=pli_list[idx], shared_kv=kvs, offset=offset
                )
            intermediates[idx] = (kvs, offset)

        h_norm = tm.norm(h)
        # Gather ONLY true answer positions across the batch -> zero 262K lm_head FLOPs on prompt or pad tokens!
        h_slices = [h_norm[b_i, s0:s1, :] for b_i, (s0, s1) in enumerate(spans)]
        h_ans_2d = mx.concatenate(h_slices, axis=0)
        lm_head_fn = tm.embed_tokens.as_linear if lm.tie_word_embeddings else lm.lm_head
        return chunked_softcap_ce_loss(
            lm_head_fn,
            h_ans_2d,
            y_flat,
            softcap=lm.final_logit_softcapping,
            chunk_size=256,
            compiled=use_compile,
        )

    def eval_dataset_loss(model: Any, dataset: list[tuple[list[int], int]], first_lora_layer: int) -> float:
        model.eval()
        tot_loss = 0.0
        tot_toks = 0
        if args.pack_tokens > 0:
            eval_bins = build_packed_groups(dataset, pack_tokens=args.pack_tokens, seed=1)
            for grp in eval_bins:
                pbin = pack_examples_to_bin(
                    grp,
                    pack_tokens=args.pack_tokens,
                    pad_to_fixed=not args.no_fixed_pad,
                    loss_norm="token",
                )
                n_ans = int(pbin.y_flat.shape[0])
                h, masks, inter, pli_list, rope_tables = run_frozen_prefix_packed(model, pbin, first_lora_layer)
                loss = compute_packed_tail_ce_loss(
                    model,
                    h,
                    masks,
                    inter,
                    pli_list,
                    rope_tables,
                    pbin.ans_indices,
                    pbin.y_flat,
                    None,
                    first_lora_layer,
                    use_ckpt=False,
                    compiled_ce=use_compile,
                )
                mx.eval(loss)
                tot_loss += float(loss.item()) * n_ans
                tot_toks += n_ans
            return tot_loss / max(tot_toks, 1)

        eval_batches = build_length_bucketed_batches(
            dataset, batch_size=args.batch_size, max_batch_tokens=args.max_batch_tokens, pool_factor=64, seed=1
        )
        for batch in eval_batches:
            inputs, spans, y_flat = make_padded_batch(batch)
            n_ans = int(y_flat.shape[0])
            h, masks, inter, pli_list = run_frozen_prefix(model, inputs, first_lora_layer)
            loss = compute_batched_tail_ce_loss(
                model, h, masks, inter, pli_list, spans, y_flat, first_lora_layer, use_ckpt=False
            )
            mx.eval(loss)
            tot_loss += float(loss.item()) * n_ans
            tot_toks += n_ans
        return tot_loss / max(tot_toks, 1)

    @contextlib.contextmanager
    def _restore_wired_limit() -> Iterator[None]:
        try:
            yield
        finally:
            if prev_wired_limit is not None and callable(set_wl):
                try:
                    set_wl(prev_wired_limit)
                except Exception:
                    pass

    with _restore_wired_limit(), (contextlib.nullcontext() if args.no_hw_lock else acquire_hw_lock("train_lora")):
        t_start = time.perf_counter()
        print(f"1. Loading text-only Gemma-4 base from {args.base_snap}...", flush=True)
        model, base_info = load_text_only_lora_base_model(
            args.base_snap, strict=False, load_model_fn=load_model
        )
        gc.collect()
        mx.clear_cache()

        q_stats: dict[str, int] | None = None
        if args.qlora_8bit and not args.fuse_only:
            q_stats = quantize_frozen_trunk_8bit(
                model,
                group_size=64,
                bits=8,
                quantize_ple_embedding=True,
                quantize_embed_tokens=args.qlora_quantize_lm_head,
            )
            mx.eval(model.parameters())
            gc.collect()
            mx.clear_cache()

        model.freeze()
        lora_cfg = {"rank": args.rank, "scale": args.scale, "dropout": args.dropout}
        anti_mode = anti_cfg["mode"]
        nullspace_p_perp_by_dim: dict[int, Any] = {}
        terminal_subspace_adapter: Any = None
        proud_target_key: str | None = None
        proud_export_meta: dict[str, Any] = {}
        proud_best_exported = False
        if anti_mode in ("proud_clamped", "mol_proud_clamped"):
            first_lora_layer = len(model.layers) - 1
            expected_lora_modules = 0
            n_bf16_cast = 0
            n_unwrapped = 0
        else:
            linear_to_lora_layers(model, num_layers=args.num_layers, config=lora_cfg)
            n_bf16_cast = 0
            if args.qlora_8bit or args.bf16_lora or base_info["is_prequantized"]:
                n_bf16_cast = cast_lora_adapters_dtype(model, mx.bfloat16)
            n_unwrapped = unwrap_kv_shared_lora(model)
            expected_lora_modules = sum(1 for _, m in model.named_modules() if isinstance(m, LoRALinear))
            first_lora_layer = len(model.layers) - args.num_layers
        mode_tag = (
            "PreQuant+QLoRA"
            if (base_info["is_prequantized"] and args.qlora_8bit)
            else ("PreQuant" if base_info["is_prequantized"] else ("QLoRA-8bit-g64" if args.qlora_8bit else "BF16"))
        )
        q_desc = (
            f" | q8_linears={q_stats['linear_quantized']} q8_embs={q_stats['embedding_quantized']}"
            f" skipped_preq={q_stats.get('skipped_quantized', 0)}"
            if q_stats is not None
            else ""
        )
        print(
            f"   Loaded {mode_tag} base in {time.perf_counter() - t_start:.2f}s | "
            f"active LoRA modules={expected_lora_modules} (unwrapped={n_unwrapped}, bf16_lora={n_bf16_cast}) | "
            f"layers=[{first_lora_layer}..{len(model.layers) - 1}] | ckpt_tokens={eff_ckpt_tokens} "
            f"pack_tokens={args.pack_tokens} shared_sys_kv={args.shared_sys_kv} compiled={use_compile}{q_desc}",
            flush=True,
        )
        print_trainable_parameters(model)

        adapter_dir = args.adapter_dir
        adapter_dir.mkdir(parents=True, exist_ok=True)
        best_adapter_path = adapter_dir / "adapters_best.safetensors"

        if not args.fuse_only:
            pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
            train_data = [(list(ids), int(p_len)) for ids, p_len in pairs["train"]]
            val_data = [(list(ids), int(p_len)) for ids, p_len in pairs["valid"]]
            d_stats = dict(pairs.get("stats", {}))
            del pairs
            train_data, decontam_stats = run_decontamination_guard(
                train_data,
                enabled=bool(args.decontaminate_benchmarks),
                strict=bool(args.strict_decontaminate),
                base_snap=args.base_snap,
                benchmark_cache_dir=args.benchmark_cache_dir,
            )
            d_stats["decontamination"] = decontam_stats
            if decontam_stats.get("enabled") and not decontam_stats.get("skipped_reason"):
                (adapter_dir / "decontam_report.json").write_text(
                    json.dumps(decontam_stats, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            accum = max(1, args.grad_accum)
            if args.shared_sys_kv:
                epoch_batches = [
                    build_shared_prefix_packed_groups(
                        train_data,
                        pack_tokens=args.pack_tokens,
                        min_shared_prefix=args.min_shared_prefix,
                        grad_accum=accum,
                        seed=args.data_seed + ep,
                    )
                    for ep in range(1, args.epochs + 1)
                ]
            elif args.pack_tokens > 0:
                epoch_batches = [
                    build_packed_groups(
                        train_data,
                        pack_tokens=args.pack_tokens,
                        seed=args.data_seed + ep,
                    )
                    for ep in range(1, args.epochs + 1)
                ]
            else:
                epoch_batches = [
                    build_length_bucketed_batches(
                        train_data,
                        batch_size=args.batch_size,
                        max_batch_tokens=args.max_batch_tokens,
                        seed=args.data_seed + ep,
                    )
                    for ep in range(1, args.epochs + 1)
                ]
            total_steps = sum(len(b) for b in epoch_batches)
            total_opt_steps = math.ceil(total_steps / accum)
            print(f"2. Dataset prepared: {json.dumps(d_stats)} | total_batches={total_steps}", flush=True)

            last_adapter_path = adapter_dir / "adapters_last.safetensors"
            state_path = adapter_dir / "train_state.json"
            val_loss_set = val_data[:: max(1, math.ceil(len(val_data) / max(1, args.val_loss_docs)))]
            if args.smoke_steps > 0:
                val_loss_set = val_loss_set[:16]

            def save_adapter(path: Path) -> None:
                mx.save_safetensors(str(path), dict(tree_flatten(model.trainable_parameters())))

            def _export_proud_npz() -> None:
                if terminal_subspace_adapter is None or proud_target_key is None:
                    return
                mx.eval(terminal_subspace_adapter.B)
                export_proud_adapter_npz(
                    adapter_dir / "proud_basis.npz",
                    terminal_subspace_adapter,
                    target_key=proud_target_key,
                    adapter_id=str(adapter_dir.name or "proud_v1"),
                    metadata=proud_export_meta,
                )

            ood_eval_docs: list[tuple[list[int], int]] = []
            ood_aborted_reason: str | None = None
            if ood_guard is not None and ood_pairs_path is not None:
                ood_raw = json.loads(ood_pairs_path.read_text(encoding="utf-8"))
                if isinstance(ood_raw, dict):
                    ood_seq = ood_raw.get("valid") or ood_raw.get("train") or []
                else:
                    ood_seq = ood_raw
                ood_eval_docs = [(list(ids), int(p_len)) for ids, p_len in ood_seq[: max(1, int(args.clean_anchor_max_docs))]]
                if not ood_eval_docs:
                    raise ValueError(f"OOD eval pairs file contained zero sequences: {ood_pairs_path}")

            state: dict[str, Any] = {"batches_done": 0, "best_val": None, "best_step": 0, "val_history": []}
            if args.resume and state_path.is_file() and last_adapter_path.is_file():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                model.load_weights(list(mx.load(str(last_adapter_path)).items()), strict=False)
                print(f"   Resumed at batch {state['batches_done']}/{total_steps}", flush=True)
            elif args.init_adapter is not None:
                model.load_weights(list(mx.load(str(args.init_adapter)).items()), strict=False)
                print(f"   Warm-started from {args.init_adapter}", flush=True)

            if state["best_val"] is None:
                t_ev0 = time.perf_counter()
                v0 = eval_dataset_loss(model, val_loss_set, first_lora_layer)
                print(
                    f"   [Start] valid ({len(val_loss_set)} docs) loss = {v0:.4f} "
                    f"(ppl = {math.exp(v0):.3f}, {time.perf_counter() - t_ev0:.1f}s)",
                    flush=True,
                )
                state["best_val"] = v0
                state["val_history"].append({"step": 0, "val_loss": round(v0, 5)})
            if ood_guard is not None and ood_eval_docs and ood_guard.baseline_anchor_loss is None:
                ood_loss_0 = eval_dataset_loss(model, ood_eval_docs, first_lora_layer)
                ood_guard.check_step(0, anchor_loss=ood_loss_0)
                print(
                    f"   [Start] OOD/anchor baseline ({len(ood_eval_docs)} docs) loss = {ood_loss_0:.4f} "
                    f"(max_ratio={ood_guard.max_anchor_loss_ratio:.2f}, patience={ood_guard.patience})",
                    flush=True,
                )
            v0 = float(state["val_history"][0]["val_loss"])
            best_val = float(state["best_val"])
            best_step = int(state["best_step"])
            val_history: list[dict[str, Any]] = list(state["val_history"])

            def get_lr(opt_i: int) -> float:
                if opt_i < args.warmup_steps:
                    return args.lr * (opt_i + 1) / max(1, args.warmup_steps)
                prog = (opt_i - args.warmup_steps) / max(1, total_opt_steps - args.warmup_steps)
                return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

            if anti_mode != "none":
                import numpy as np  # noqa: PLC0415
                from fast_shared.subspace_adapter import (  # noqa: PLC0415
                    CleanAnchorCovarianceCollector,
                    MolDisagreementClampedAdapter,
                    StationaryProudClampedAdapter,
                    compute_nullspace_projector_fp64,
                    compute_proud_basis_fp64,
                )

                anchor_raw = json.loads(args.clean_anchor_pairs.read_text(encoding="utf-8"))
                anchor_list = anchor_raw["train"] if isinstance(anchor_raw, dict) and "train" in anchor_raw else anchor_raw
                anchor_docs = [(list(ids), int(p_len)) for ids, p_len in anchor_list[: anti_cfg["clean_anchor_max_docs"]]]
                if not anchor_docs:
                    raise ValueError(f"--clean-anchor-pairs contained zero sequences: {args.clean_anchor_pairs}")
                tm_ref = model.language_model.model
                d_hidden = int(tm_ref.embed_tokens.weight.shape[-1])
                cov_col = CleanAnchorCovarianceCollector(d_hidden)
                model.eval()
                for a_ids, _ in anchor_docs:
                    inp_a = mx.array([a_ids[:-1]], dtype=mx.int32)
                    h_a, _, _, _ = run_frozen_prefix(model, inp_a, len(tm_ref.layers) - 1)
                    mx.eval(h_a)
                    cov_col.update(np.asarray(h_a.astype(mx.float32), dtype=np.float64))
                c_clean = cov_col.finalize()

                if anti_mode == "nullspace_lora":
                    spec = compute_nullspace_projector_fp64(c_clean, energy_threshold=anti_cfg["nullspace_energy"])
                    nullspace_p_perp_by_dim[d_hidden] = mx.array(spec["P_perp"], dtype=mx.float32)  # guard: allow-fp32
                    n_proj = project_lora_model_weights_nullspace(model, nullspace_p_perp_by_dim)
                    mx.eval(model.parameters())
                    anti_cfg["nullspace_k_tau"] = int(spec["k_tau"])
                    anti_cfg["nullspace_projected_modules"] = int(n_proj)
                    print(
                        f"   [anti-forgetting=nullspace_lora] Calibrated C_clean on {cov_col.num_sequences} anchors "
                        f"(k_tau={spec['k_tau']}/{d_hidden}, projected={n_proj} LoRA modules).",
                        flush=True,
                    )
                else:
                    # Terminal-layer stationary PROUD + mandatory hard residual norm clamp
                    term_layer = tm_ref.layers[-1]
                    orig_mlp = term_layer.mlp

                    class _TerminalAdaptedMLP(nn.Module):
                        def __init__(self, base_mlp: Any, adapter: Any | None = None) -> None:
                            super().__init__()
                            self.base_mlp = base_mlp
                            self.adapter = adapter
                            self.preview_dw: Any = None

                        def __call__(self, x: Any) -> Any:
                            y_base = self.base_mlp(x)
                            if self.preview_dw is not None:
                                return y_base + mx.matmul(x.astype(mx.float32), self.preview_dw.T).astype(y_base.dtype)  # guard: allow-fp32
                            if self.adapter is None:
                                return y_base
                            delta_f32, _ = self.adapter(x, y_base)
                            return y_base + delta_f32.astype(y_base.dtype)

                    wrapper = _TerminalAdaptedMLP(orig_mlp)
                    wrapper.base_mlp.freeze()
                    term_layer.mlp = wrapper
                    preview_dw = mx.zeros((d_hidden, d_hidden), dtype=mx.float32)  # guard: allow-fp32
                    preview_batches = build_length_bucketed_batches(
                        train_data[: min(64, len(train_data))],
                        batch_size=args.batch_size,
                        max_batch_tokens=args.max_batch_tokens,
                        seed=args.seed,
                    )[:8]
                    g_acc = np.zeros((d_hidden, d_hidden), dtype=np.float64)
                    n_prev = 0

                    def _prev_loss(dw: Any, h_p: Any, masks_p: Any, inter_p: Any, pli_p: Any, spans_p: Any, y_p: Any) -> Any:
                        wrapper.preview_dw = dw
                        try:
                            return compute_batched_tail_ce_loss(
                                model, h_p, masks_p, inter_p, pli_p, spans_p, y_p, first_lora_layer, use_ckpt=False
                            )
                        finally:
                            wrapper.preview_dw = None

                    prev_grad_fn = mx.grad(_prev_loss)
                    for pb in preview_batches:
                        inp_p, spans_p, y_p = make_padded_batch(pb)
                        h_p, masks_p, inter_p, pli_p = run_frozen_prefix(model, inp_p, first_lora_layer)
                        g_dw = prev_grad_fn(preview_dw, h_p, masks_p, inter_p, pli_p, spans_p, y_p)
                        mx.eval(g_dw)
                        g_acc += np.asarray(g_dw.astype(mx.float32), dtype=np.float64)
                        n_prev += 1
                    g_preview = g_acc / float(max(1, n_prev))
                    proud_kw: dict[str, Any] = {
                        "rank": args.rank,
                        "shrinkage_mode": anti_cfg["proud_shrinkage_mode"],
                    }
                    if anti_cfg["proud_shrinkage_mode"] == "oas":
                        proud_kw["n_samples"] = cov_col.num_sequences
                    else:
                        proud_kw["gamma"] = float(
                            anti_cfg["proud_gamma"] if anti_cfg["proud_gamma"] is not None else 0.01
                        )
                    proud = compute_proud_basis_fp64(c_clean, g_preview, **proud_kw)
                    if anti_mode == "proud_clamped":
                        terminal_subspace_adapter = StationaryProudClampedAdapter(
                            proud["P"],
                            d_hidden,
                            norm_clamp_ratio=anti_cfg["residual_clamp_ratio"],
                        )
                    else:
                        terminal_subspace_adapter = MolDisagreementClampedAdapter(
                            proud["P"],
                            d_hidden,
                            norm_clamp_ratio=anti_cfg["residual_clamp_ratio"],
                            seed=args.seed,
                        )
                    wrapper.adapter = terminal_subspace_adapter
                    proud_target_key = f"layers.{len(tm_ref.layers) - 1}.mlp"
                    proud_export_meta = {
                        "anti_forgetting_mode": anti_mode,
                        "target_module_key": proud_target_key,
                        "shrinkage_mode": str(proud["shrinkage_mode"]),
                        "oas_rho": proud.get("oas_rho"),
                        "n_samples": proud.get("n_samples"),
                        "iso_max_err": float(proud["iso_max_err"]),
                        "cost_rel_err": float(proud["cost_rel_err"]),
                        "whitened_capture": float(proud["whitened_capture"]),
                    }
                    _export_proud_npz()
                    anti_cfg["proud_target_key"] = proud_target_key
                    anti_cfg["proud_oas_rho"] = proud.get("oas_rho")
                    anti_cfg["proud_n_samples"] = proud.get("n_samples")
                    anti_cfg["proud_iso_max_err"] = float(proud["iso_max_err"])
                    anti_cfg["proud_cost_rel_err"] = float(proud["cost_rel_err"])
                    anti_cfg["proud_whitened_capture"] = float(proud["whitened_capture"])
                    print(
                        f"   [anti-forgetting={anti_mode}] Calibrated PROUD basis r={proud['rank']} "
                        f"shrinkage={proud['shrinkage_mode']} oas_rho={proud.get('oas_rho')} "
                        f"(iso_err={proud['iso_max_err']:.2e}, whitened_capture={proud['whitened_capture']:.3f}, "
                        f"clamp={anti_cfg['residual_clamp_ratio']}).",
                        flush=True,
                    )

            optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)
            opt_stepper = CompiledOptimizerStep(
                optimizer, model, max_grad_norm=1.0, compiled=use_compile
            )

            def _batched_loss_with_reg(*l_args: Any, **l_kwargs: Any) -> Any:
                ce = compute_batched_tail_ce_loss(*l_args, **l_kwargs)
                if terminal_subspace_adapter is not None and anti_cfg["proud_lambda"] > 0.0:
                    ce = ce + (0.5 * float(anti_cfg["proud_lambda"])) * terminal_subspace_adapter.isometric_reg_sq()
                return ce

            def _packed_loss_with_reg(*l_args: Any, **l_kwargs: Any) -> Any:
                ce = compute_packed_tail_ce_loss(*l_args, **l_kwargs)
                if terminal_subspace_adapter is not None and anti_cfg["proud_lambda"] > 0.0:
                    ce = ce + (0.5 * float(anti_cfg["proud_lambda"])) * terminal_subspace_adapter.isometric_reg_sq()
                return ce

            loss_and_grad_fn = nn.value_and_grad(model, _batched_loss_with_reg)
            packed_loss_and_grad_fn = nn.value_and_grad(model, _packed_loss_with_reg)

            step = 0
            skip_batches = int(state["batches_done"])
            t_train0 = time.perf_counter()
            running_loss = 0.0
            running_cnt = 0
            toks_done = 0
            acc_grads: Any = None
            acc_n = 0
            cur_lr = get_lr(skip_batches // accum)

            def _maybe_log_eval_or_stop(
                ep_idx_: int,
                prev_step_: int,
                cur_step_: int,
                shape_desc_: str,
            ) -> str | None:
                nonlocal running_loss, running_cnt, best_val, best_step, proud_best_exported, ood_aborted_reason
                should_log = (
                    (prev_step_ // 50) < (cur_step_ // 50)
                    or prev_step_ == skip_batches
                    or (args.smoke_steps > 0 and cur_step_ >= args.smoke_steps)
                )
                if should_log:
                    elapsed = time.perf_counter() - t_train0
                    tok_s = toks_done / max(elapsed, 1e-6)
                    s_per_step = elapsed / max(1, cur_step_ - skip_batches)
                    eta_m = s_per_step * max(0, total_steps - cur_step_) / 60.0
                    peak_gb = mx.get_peak_memory() / (1024**3)
                    avg_l = running_loss / max(running_cnt, 1)
                    running_loss = 0.0
                    running_cnt = 0
                    print(
                        f"   [Ep {ep_idx_}/{args.epochs} | Batch {cur_step_}/{total_steps}] "
                        f"train_loss={avg_l:.4f} lr={cur_lr:.2e} {shape_desc_} "
                        f"({s_per_step:.2f}s/batch, {tok_s:.0f} tok/s, ETA={eta_m:.1f}m, peak_mem={peak_gb:.2f}GB)",
                        flush=True,
                    )

                if args.smoke_steps and cur_step_ >= args.smoke_steps:
                    v_smoke = eval_dataset_loss(model, val_loss_set, first_lora_layer)
                    _export_proud_npz()
                    print(
                        f"   [Smoke] post-{cur_step_}-batches val_loss ({len(val_loss_set)} docs) = {v_smoke:.4f}",
                        flush=True,
                    )
                    return "smoke"

                if (prev_step_ // args.eval_every) < (cur_step_ // args.eval_every) or cur_step_ == total_steps:
                    t_ev = time.perf_counter()
                    v_cur = eval_dataset_loss(model, val_loss_set, first_lora_layer)
                    val_rec: dict[str, Any] = {"step": cur_step_, "epoch": ep_idx_, "val_loss": round(v_cur, 5)}
                    val_history.append(val_rec)
                    marker = ""
                    if v_cur < best_val:
                        best_val = v_cur
                        best_step = cur_step_
                        save_adapter(best_adapter_path)
                        _export_proud_npz()
                        proud_best_exported = True
                        marker = " *BEST*"
                    # Only a batch count on an optimizer-step boundary is resumable without dropping gradients.
                    if acc_n == 0:
                        save_adapter(last_adapter_path)
                        state_path.write_text(
                            json.dumps(
                                {
                                    "batches_done": cur_step_,
                                    "best_val": best_val,
                                    "best_step": best_step,
                                    "val_history": val_history,
                                },
                                indent=1,
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                    print(
                        f"   >>> [Eval @ batch {cur_step_}] val_loss={v_cur:.4f} (ppl={math.exp(v_cur):.3f}, {time.perf_counter()-t_ev:.1f}s){marker}",
                        flush=True,
                    )
                    if ood_guard is not None and ood_eval_docs:
                        cur_anchor_loss = eval_dataset_loss(model, ood_eval_docs, first_lora_layer)
                        ood_dec = ood_guard.check_step(cur_step_, anchor_loss=cur_anchor_loss)
                        val_rec["ood_anchor_loss"] = round(cur_anchor_loss, 5)
                        if ood_dec.anchor_loss_ratio is not None:
                            val_rec["ood_anchor_loss_ratio"] = round(ood_dec.anchor_loss_ratio, 4)
                        if ood_dec.should_abort:
                            ood_aborted_reason = ood_dec.reason
                            print(
                                f"   >>> [OOD-ABORT @ batch {cur_step_}] {ood_dec.reason} "
                                f"(anchor_loss={cur_anchor_loss:.4f}); aborting training early.",
                                flush=True,
                            )
                            return "ood_abort"
                    gc.collect()
                    mx.clear_cache()
                    model.train()
                return None

            def _run_single_batch(batch: list[tuple[list[int], int]]) -> tuple[float, int, str]:
                nonlocal acc_grads, acc_n, cur_lr
                if args.pack_tokens > 0:
                    pbin = pack_examples_to_bin(
                        batch,
                        pack_tokens=args.pack_tokens,
                        pad_to_fixed=not args.no_fixed_pad,
                        pad_multiple=64 if args.no_fixed_pad else 1,
                        loss_norm=args.loss_norm,
                    )
                    use_ckpt = pbin.bin_tokens > eff_ckpt_tokens
                    h, masks, inter, pli_list, rope_tables = run_frozen_prefix_packed(
                        model, pbin, first_lora_layer
                    )
                    loss, grads = packed_loss_and_grad_fn(
                        model,
                        h,
                        masks,
                        inter,
                        pli_list,
                        rope_tables,
                        pbin.ans_indices,
                        pbin.y_flat,
                        pbin.token_weights,
                        first_lora_layer,
                        use_ckpt=use_ckpt,
                        compiled_ce=use_compile,
                    )
                    b_toks = pbin.real_tokens
                    shape_desc = f"P={pbin.num_examples}docs/{pbin.real_tokens}->{pbin.bin_tokens}"
                else:
                    inputs, spans, y_flat = make_padded_batch(batch)
                    b_toks = int(inputs.shape[0] * inputs.shape[1])
                    use_ckpt = b_toks > eff_ckpt_tokens
                    h, masks, inter, pli_list = run_frozen_prefix(model, inputs, first_lora_layer)
                    loss, grads = loss_and_grad_fn(
                        model, h, masks, inter, pli_list, spans, y_flat, first_lora_layer, use_ckpt
                    )
                    shape_desc = f"B={inputs.shape[0]}x{inputs.shape[1]}"

                acc_grads = opt_stepper.accumulate(acc_grads, grads)
                acc_n += 1
                mx.eval(loss, acc_grads)
                if acc_n >= accum or step == total_steps:
                    cur_lr = get_lr((step - 1) // accum)
                    step_grads = (
                        project_lora_tree_grads_nullspace(acc_grads, nullspace_p_perp_by_dim)
                        if nullspace_p_perp_by_dim
                        else acc_grads
                    )
                    opt_stepper.step(model, step_grads, lr=cur_lr, accum_divisor=acc_n)
                    if nullspace_p_perp_by_dim:
                        project_lora_model_weights_nullspace(model, nullspace_p_perp_by_dim)
                    mx.eval(model.parameters(), optimizer.state)
                    acc_grads = None
                    acc_n = 0
                return float(loss.item()), b_toks, shape_desc

            for ep_idx, batches in enumerate(epoch_batches, start=1):
                model.train()
                b_cursor = 0
                while b_cursor < len(batches):
                    if args.shared_sys_kv and acc_n == 0 and step >= skip_batches:
                        win_len = min(accum, len(batches) - b_cursor)
                        if args.smoke_steps > 0:
                            win_len = min(win_len, max(1, args.smoke_steps - step))
                        window = batches[b_cursor : b_cursor + win_len]
                        all_ex = [ex for b in window for ex in b]
                        sys_len = find_shared_prefix_len(all_ex, min_len=args.min_shared_prefix)
                        if sys_len >= args.min_shared_prefix:
                            prev_step = step
                            step += win_len
                            b_cursor += win_len
                            suf_cap = args.pack_tokens if args.pack_tokens > 0 else 0
                            suffix_bins = [
                                pack_suffixes_for_shared_prefix(
                                    b,
                                    sys_len=sys_len,
                                    pack_tokens=suf_cap,
                                    pad_to_fixed=(args.pack_tokens > 0 and not args.no_fixed_pad),
                                    pad_multiple=64 if (args.pack_tokens > 0 and args.no_fixed_pad) else 1,
                                    loss_norm=args.loss_norm,
                                )
                                for b in window
                            ]
                            avg_l, total_grads, per_bin_losses = run_shared_prefix_grad_accum_step(
                                model,
                                all_ex[0][0][:sys_len],
                                suffix_bins,
                                first_lora_layer,
                                ckpt_tokens=eff_ckpt_tokens,
                                compiled_ce=use_compile,
                                sys_dropout_seed=(args.seed + step) if args.dropout > 0.0 else None,
                            )
                            cur_lr = get_lr((step - 1) // accum)
                            step_grads = (
                                project_lora_tree_grads_nullspace(total_grads, nullspace_p_perp_by_dim)
                                if nullspace_p_perp_by_dim
                                else total_grads
                            )
                            opt_stepper.step(model, step_grads, lr=cur_lr, accum_divisor=1)
                            if nullspace_p_perp_by_dim:
                                project_lora_model_weights_nullspace(model, nullspace_p_perp_by_dim)
                            mx.eval(model.parameters(), optimizer.state)
                            running_loss += sum(per_bin_losses)
                            running_cnt += len(per_bin_losses)
                            toks_done += sum(sb.logical_total_tokens for sb in suffix_bins)
                            shape_desc = (
                                f"SYS={sys_len}+K={win_len}x"
                                f"{sum(sb.real_suffix_tokens for sb in suffix_bins) // max(1, win_len)}"
                            )
                            stop_signal = _maybe_log_eval_or_stop(ep_idx, prev_step, step, shape_desc)
                            if stop_signal == "smoke":
                                return 0
                            if stop_signal == "ood_abort":
                                break
                            continue

                    batch = batches[b_cursor]
                    b_cursor += 1
                    prev_step = step
                    step += 1
                    if step <= skip_batches:
                        continue
                    l_val, b_toks, shape_desc = _run_single_batch(batch)
                    running_loss += l_val
                    running_cnt += 1
                    toks_done += b_toks
                    stop_signal = _maybe_log_eval_or_stop(ep_idx, prev_step, step, shape_desc)
                    if stop_signal == "smoke":
                        return 0
                    if stop_signal == "ood_abort":
                        break
                if ood_aborted_reason is not None:
                    break

            if terminal_subspace_adapter is not None and not proud_best_exported:
                _export_proud_npz()

            adapter_meta = {
                "fine_tune_type": "qlora_8bit" if args.qlora_8bit else "lora",
                "version": "v6_4_c2_c4_bf16",
                "base_snap": str(args.base_snap),
                "num_layers": args.num_layers,
                "expected_lora_modules": expected_lora_modules,
                "lora_parameters": lora_cfg,
                "seed": args.seed,
                "train_minutes": round((time.perf_counter() - t_train0) / 60.0, 1),
                "peak_mem_gb": round(mx.get_peak_memory() / (1024**3), 2),
                "dataset_stats": d_stats,
                "pre_lora_val_loss": v0,
                "best_val_loss": best_val,
                "best_step": best_step,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "grad_accum": accum,
                "lr": args.lr,
                "qlora_8bit": bool(args.qlora_8bit),
                "pack_tokens": int(args.pack_tokens),
                "loss_norm": str(args.loss_norm),
                "shared_sys_kv": bool(args.shared_sys_kv),
                "compiled_ce_adamw": bool(use_compile),
                "effective_ckpt_tokens": int(eff_ckpt_tokens),
                "anti_forgetting": anti_cfg,
                "ood_aborted": ood_aborted_reason is not None,
                "ood_abort_reason": ood_aborted_reason,
                "val_history": val_history,
            }
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps(adapter_meta, indent=2) + "\n", encoding="utf-8"
            )
            if args.train_only:
                print(f"TRAIN ONLY COMPLETE: best_val={best_val:.4f} @ batch {best_step}", flush=True)
                return 0

        # ---------------------------------------------------------------------
        # Step 2: Exact float32 -> BF16 LoRA Fuse + Zero-QAT 8-Bit Packager
        # ---------------------------------------------------------------------
        print(f"3. Reloading best adapter {best_adapter_path} and merging in float32 -> BF16...", flush=True)
        best_weights = dict(mx.load(str(best_adapter_path)))
        model.load_weights(list(best_weights.items()), strict=False)
        mx.eval(model.parameters())

        lora_by_key: dict[str, Any] = {}
        quant_mod_by_key: dict[str, Any] = {}
        for mod_path, mod in model.named_modules():
            if isinstance(mod, LoRALinear):
                lora_by_key[f"{mod_path}.weight"] = mod
                lora_by_key[f"language_model.{mod_path}.weight"] = mod
            elif isinstance(mod, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
                quant_mod_by_key[f"{mod_path}.weight"] = mod
                quant_mod_by_key[f"language_model.{mod_path}.weight"] = mod

        tmp_bf16_dir = args.out_model_dir.parent / f".tmp_fused_bf16_{os.getpid()}"
        if tmp_bf16_dir.exists():
            shutil.rmtree(tmp_bf16_dir)
        tmp_bf16_dir.mkdir(parents=True, exist_ok=True)

        try:
            fused_count = 0
            base_cfg_p = args.base_snap / "config.json"
            base_cfg: dict[str, Any] = (
                json.loads(base_cfg_p.read_text(encoding="utf-8")) if base_cfg_p.is_file() else {}
            )
            idx_json_p = args.base_snap / "model.safetensors.index.json"
            shard_files = sorted(args.base_snap.glob("model*.safetensors"))
            new_weight_map: dict[str, str] = {}

            for sf in shard_files:
                shard_tensors = dict(mx.load(str(sf)))
                out_shard, shard_fused = dequantize_prequantized_shard_tensors(
                    shard_tensors,
                    base_cfg,
                    lora_by_key=lora_by_key,
                    quant_mod_by_key=quant_mod_by_key,
                )
                fused_count += shard_fused
                for k in out_shard:
                    new_weight_map[k] = sf.name
                if out_shard:
                    mx.save_safetensors(str(tmp_bf16_dir / sf.name), out_shard)
                del shard_tensors, out_shard
                gc.collect()
                mx.clear_cache()

            if fused_count != expected_lora_modules:
                raise RuntimeError(f"Expected {expected_lora_modules} fused modules, got {fused_count}")

            if idx_json_p.is_file():
                orig_idx = json.loads(idx_json_p.read_text(encoding="utf-8"))
                orig_idx["weight_map"] = new_weight_map
                (tmp_bf16_dir / "model.safetensors.index.json").write_text(
                    json.dumps(orig_idx, indent=2) + "\n", encoding="utf-8"
                )

            if base_cfg_p.is_file():
                clean_cfg = strip_quantization_from_config_dict(base_cfg)
                (tmp_bf16_dir / "config.json").write_text(
                    json.dumps(clean_cfg, indent=2) + "\n", encoding="utf-8"
                )

            for extra_name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
                src_p = args.base_snap / extra_name
                if src_p.is_file():
                    shutil.copy2(src_p, tmp_bf16_dir / extra_name)

            for cfg_p in args.checkpoint_config:
                shutil.copy2(cfg_p, tmp_bf16_dir / cfg_p.name)
            print(f"   Merged {fused_count}/{expected_lora_modules} modules into BF16 staging dir.", flush=True)

            del model, best_weights, lora_by_key
            gc.collect()
            mx.clear_cache()

            print(f"4. Running Zero-QAT 8-bit non-MLP + BF16 MLP packager -> {args.out_model_dir}...", flush=True)
            env_sub = dict(os.environ)
            env_sub["PYTHONPATH"] = str(REPO_ROOT / "src")
            pack_cmd = [
                str(DEFAULT_FG4_PYTHON),
                str(REPO_ROOT / "scripts" / "pack_checkpoint.py"),
                str(tmp_bf16_dir),
                str(args.out_model_dir),
                "--vocab-out",
                str(args.vocab_out),
            ]
            for cfg_p in args.checkpoint_config:
                pack_cmd.extend(["--extra-file", cfg_p.name])
            subprocess.check_call(pack_cmd, env=env_sub)
        finally:
            if tmp_bf16_dir.exists():
                shutil.rmtree(tmp_bf16_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # Step 3: Compile Checkpoint-Scoped Early14/Early23 ANE Bundle
    # -------------------------------------------------------------------------
    if args.skip_ane:
        stale_local_ane = args.out_model_dir / "ane_models"
        if stale_local_ane.exists():
            shutil.rmtree(stale_local_ane, ignore_errors=True)
            print(f"5. Removed stale local ANE directory {stale_local_ane} (--skip-ane).", flush=True)
    else:
        print(f"5. Compiling checkpoint-scoped {args.ane_variant} EarlyExit ANE prefill bundle...", flush=True)
        env_ane = dict(os.environ)
        env_ane["PYTHONPATH"] = str(REPO_ROOT / "src")
        ane_cmd = [
            str(DEFAULT_FG4_PYTHON),
            str(REPO_ROOT / "scripts" / "build_ane_models.py"),
            "--home",
            str(REPO_ROOT),
            "--model-dir",
            str(args.out_model_dir),
            "--variant",
            args.ane_variant,
            "--reexport",
        ]
        if args.ane_variant in ("w8", "both"):
            ane_cmd.append("--awq-mse")
            if args.calib_file is not None:
                ane_cmd.extend(["--calib-file", str(args.calib_file)])
        subprocess.check_call(ane_cmd, env=env_ane)

    print(f"ALL 3 STEPS COMPLETE in {(time.perf_counter() - t_start) / 60.0:.2f} min -> {args.out_model_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
