"""CLI entrypoints for fast-qwen4 (`generate|chat|extract-parquet|extract-jsonl|serve|bench|pack-mixed`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from .chat import Qwen4ChatEncoder, resolve_thinking_controls
from .paths import resolve_paths

_VALID_ROLES = frozenset((*Qwen4ChatEncoder.SUPPORTED_ROLES, "developer"))


def _min_int(low: int):
    def _parse(raw: str) -> int:
        val = int(raw)
        if val < low:
            raise argparse.ArgumentTypeError(f"must be >= {low}, got {val}")
        return val

    return _parse


def _parse_nonneg_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise argparse.ArgumentTypeError(f"must be finite and >= 0, got {raw!r}")
    return val


def _add_prefix_disk_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--prefix-disk-dir",
        default=None,
        help="Opt-in F_NOCACHE L2 SSD directory for persistent PrefixTree QSA+GDN+PLE cache (default: off)",
    )
    parser.add_argument(
        "--prefix-disk-budget-mb",
        type=_min_int(0),
        default=2048,
        help="Maximum L2 SSD prefix cache budget in MiB (default: 2048)",
    )
    parser.add_argument(
        "--prefix-disk-min-tokens",
        type=_min_int(1024),
        default=2048,
        help="Minimum prefix tokens required before L2 SSD spill (>=1024, default: 2048)",
    )
    parser.add_argument(
        "--prefix-disk-admission-min-hits",
        type=_min_int(2),
        default=2,
        help="Minimum sightings before unpinned L2 SSD write-wear admission (>=2, default: 2)",
    )
    parser.add_argument(
        "--prefix-disk-pin-sessions",
        action="store_true",
        help="Pin session prefixes for 1st-turn L2 SSD persistence",
    )
    parser.add_argument(
        "--prefix-disk-snapshot-codec",
        default="auto",
        choices=("auto", "statetier_vint8", "none"),
        help="Resting .pfxs GDN snapshot compression codec (auto->none lossless, opt-in statetier_vint8, none)",
    )


def _format_prefix_disk_status(args: argparse.Namespace) -> str:
    if not getattr(args, "prefix_disk_dir", None):
        return "off"
    snap_codec = str(getattr(args, "prefix_disk_snapshot_codec", "auto"))
    codec_part = "" if snap_codec == "auto" else f",snapshot_codec={snap_codec}"
    return (
        f"on(budget_mb={int(getattr(args, 'prefix_disk_budget_mb', 2048))},"
        f"min_tokens={int(getattr(args, 'prefix_disk_min_tokens', 2048))},"
        f"admission_min_hits={int(getattr(args, 'prefix_disk_admission_min_hits', 2))},"
        f"pin_sessions={bool(getattr(args, 'prefix_disk_pin_sessions', False))}"
        f"{codec_part})"
    )


def _add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=None,
        help="Local checkpoint directory, preset (oQ4e, oQ3e, oQ6e, oQ8e), or Hugging Face repo",
    )
    parser.add_argument(
        "--ple-path",
        default=None,
        help="Optional row-packed PLE file, upstream shard, or shard directory",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow downloading a missing checkpoint snapshot from Hugging Face",
    )
    parser.add_argument(
        "--ple-mmap",
        choices=("auto", "on", "off"),
        default="auto",
        help="Memory-map policy for PLE tables (default: auto)",
    )
    parser.add_argument(
        "--ple-nocache",
        choices=("auto", "on", "off"),
        default="auto",
        help="Darwin F_NOCACHE policy for PLE reads: auto (on <=36GB UMA, off >=48GB), on, or off",
    )
    parser.add_argument(
        "--vocab-profile",
        choices=("full", "ascii_128k", "latin_141k"),
        default="full",
        help="Output vocabulary profile (default: full)",
    )
    parser.add_argument(
        "--mtp",
        choices=("auto", "on", "off"),
        default="auto",
        help="Lightning MTP policy at B=1 (default: auto; never engages at B>=2)",
    )
    parser.add_argument(
        "--gdn-state-mode",
        choices=("auto", "fp32", "int8_blk32", "int8_ef4"),
        default="auto",
        help="Live GDN recurrent state precision (default: auto -> fp32)",
    )
    parser.add_argument(
        "--gdn-chunkwise-wy",
        choices=("auto", "on", "off"),
        default="auto",
        help="Chunkwise WY Metal matrix-engine GDN prefill (default: auto; 'on' enables T>=128 unmasked prefill)",
    )
    parser.add_argument(
        "--cold-expert-offload",
        default="auto",
        help="Unified-memory LRU MoE offload ratio: auto (0.0 >=36GB, 0.20 <=24GB), off, or float in [0.0, 0.75]",
    )
    parser.add_argument(
        "--kv-mode",
        choices=("auto", "bf16", "q8", "q4_quarot"),
        default="auto",
        help="QSA KV cache precision: auto (default: bf16 <=8K, q4_quarot on long-context/heavy-batch), bf16, q8 (2x smaller), or q4_quarot (4x smaller)",
    )
    parser.add_argument(
        "--indexer-mode",
        choices=("auto", "bf16", "rb2_112_32b", "composed_jensen_32b"),
        default="auto",
        help="QSA Lightning Indexer cache mode: auto (default: rb2_112_32b at B=1 L>=32768, bf16 <=16K/B>=2), bf16, rb2_112_32b, or composed_jensen_32b",
    )
    parser.add_argument(
        "--fp32-router",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use exact FP32 MoE router logits, softmax, top-k, and combine across all B>=1 to eliminate BF16 tie flips (default: enabled; pass --no-fp32-router to opt out)",
    )
    parser.add_argument(
        "--l5-dir",
        default=None,
        help="Optional L5 fused-g64 quantized MoE/dense directory for zero-spike direct loading (fs-4egx)",
    )
    parser.add_argument(
        "--l5-backend",
        choices=("auto", "nax", "simdgroup"),
        default="auto",
        help="L5 Metal kernel backend (default: auto)",
    )
    parser.add_argument(
        "--e8-dir",
        default=None,
        help="Optional E8-2b/3b quantized MoE directory for zero-spike direct loading (fs-4egx)",
    )
    parser.add_argument(
        "--e8-backend",
        choices=("auto", "nax", "simdgroup"),
        default="auto",
        help="E8 Metal kernel backend (default: auto)",
    )
    parser.add_argument(
        "--xort-dir",
        default=None,
        help="Optional 2.25 bpw XOR-Trellis quantized directory (fs-9srx)",
    )
    parser.add_argument(
        "--proud-basis",
        default=None,
        help="Optional proud_basis.npz anti-forgetting subspace adapter with reversible batch merge (fs-bdfx)",
    )
    _add_prefix_disk_args(parser)


def _add_generation_args(
    parser: argparse.ArgumentParser,
    *,
    default_answer_tokens: int,
) -> None:
    parser.add_argument(
        "--json-schema",
        default=None,
        help="Path to a UTF-8 JSON Schema file for constrained JSON generation",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("off", "low", "high", "xhigh"),
        default=None,
        help="Qwen4 reasoning effort (omitted -> no-think unless --thinking-budget-tokens > 0)",
    )
    parser.add_argument(
        "--thinking-budget-tokens",
        type=int,
        default=None,
        help="Maximum Pass-1 thinking tokens before forcing </think>",
    )
    parser.add_argument(
        "--answer-max-tokens",
        type=int,
        default=None,
        help=f"Maximum answer tokens (default: {default_answer_tokens})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 greedy)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Nucleus sampling probability mass (default: 1.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for stochastic sampling",
    )
    parser.add_argument(
        "--self-consistency-samples",
        type=int,
        default=1,
        help="Test-time self-consistency majority-vote sample count (>1 enables voting, fs-3mre)",
    )
    parser.add_argument(
        "--self-consistency-adaptive",
        action="store_true",
        help="Enable adaptive 2->k escalation in self-consistency voting",
    )


def _validate_common_args(args: argparse.Namespace) -> None:
    eff_ple = (
        args.ple_path
        if args.ple_path is not None
        else os.environ.get("FAST_QWEN4_PLE_PATH")
    )
    if eff_ple == "":
        eff_ple = None
    if args.ple_mmap == "off" and eff_ple is not None:
        raise ValueError(
            "--ple-mmap off cannot be combined with an effective PLE override "
            "(--ple-path or FAST_QWEN4_PLE_PATH)"
        )
    offload = str(getattr(args, "cold_expert_offload", "auto")).strip().lower()
    if offload not in ("auto", "off", "none", "false"):
        try:
            ratio = float(offload)
        except ValueError as exc:
            raise ValueError(
                f"--cold-expert-offload must be auto, off, or a float in [0.0, 0.75], got {args.cold_expert_offload!r}"
            ) from exc
        if not math.isfinite(ratio) or ratio < 0.0 or ratio > 0.75:
            raise ValueError(
                f"--cold-expert-offload must be in [0.0, 0.75], got {args.cold_expert_offload!r}"
            )
    if hasattr(args, "batch_size") and args.batch_size < 1:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")
    if hasattr(args, "shard_rows") and args.shard_rows < 1:
        raise ValueError(f"--shard-rows must be positive, got {args.shard_rows}")
    if hasattr(args, "coalesce_ms"):
        if not math.isfinite(args.coalesce_ms) or args.coalesce_ms < 0.0:
            raise ValueError(
                f"--coalesce-ms must be finite and non-negative, got {args.coalesce_ms}"
            )
    if hasattr(args, "port") and not (0 <= args.port <= 65535):
        raise ValueError(f"--port must be in 0..65535, got {args.port}")
    if getattr(args, "prefix_disk_dir", None):
        budget_mb = int(getattr(args, "prefix_disk_budget_mb", 2048))
        min_tok = int(getattr(args, "prefix_disk_min_tokens", 2048))
        min_hits = int(getattr(args, "prefix_disk_admission_min_hits", 2))
        if budget_mb < 0:
            raise ValueError(f"--prefix-disk-budget-mb must be >= 0, got {budget_mb}")
        if min_tok < 1024:
            raise ValueError(f"--prefix-disk-min-tokens must be >= 1024, got {min_tok}")
        if min_hits < 2:
            raise ValueError(f"--prefix-disk-admission-min-hits must be >= 2, got {min_hits}")
        snap_codec = str(getattr(args, "prefix_disk_snapshot_codec", "auto")).strip().lower()
        if snap_codec not in ("auto", "statetier_vint8", "none"):
            raise ValueError(
                f"--prefix-disk-snapshot-codec must be 'auto', 'statetier_vint8', or 'none', got {snap_codec!r}"
            )


def _load_schema_file(path_str: str | None) -> dict[str, Any] | None:
    if path_str is None:
        return None
    path = Path(path_str)
    if not path.is_file():
        raise ValueError(f"JSON schema file not found: {path}")
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to read JSON schema file {path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"JSON schema file {path} must contain a JSON object")
    return loaded


def _load_messages_file(path_str: str) -> list[dict[str, Any]]:
    path = Path(path_str)
    if not path.is_file():
        raise ValueError(f"Messages file not found: {path}")
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to read messages file {path}: {exc}") from exc
    if not isinstance(loaded, list) or not loaded:
        raise ValueError(f"Messages file {path} must contain a non-empty JSON array")
    messages: list[dict[str, Any]] = []
    for idx, msg in enumerate(loaded):
        if not isinstance(msg, dict):
            raise ValueError(f"Message at index {idx} must be a JSON object")
        role = msg.get("role")
        if not isinstance(role, str) or role not in _VALID_ROLES:
            raise ValueError(f"Unsupported role at message index {idx}: {role!r}")
        messages.append(msg)
    return messages


def _validate_generation_args(
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, bool, str, int | None, int]:
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        raise ValueError(f"--temperature must be finite and >= 0, got {args.temperature}")
    if not math.isfinite(args.top_p) or not (0.0 < args.top_p <= 1.0):
        raise ValueError(f"--top-p must be in (0, 1], got {args.top_p}")
    eff_enable, eff_effort, eff_think_budget, eff_answer_max = resolve_thinking_controls(
        enable_thinking=None,
        reasoning_effort=args.reasoning_effort,
        thinking_budget_tokens=args.thinking_budget_tokens,
        answer_max_tokens=args.answer_max_tokens,
        max_tokens=args.default_answer_tokens,
        require_positive_answer=True,
    )
    schema = _load_schema_file(args.json_schema)
    return schema, eff_enable, eff_effort, eff_think_budget, eff_answer_max


def _speculative_flag(mtp: str) -> bool | None:
    if mtp == "auto":
        return None
    return mtp == "on"


def _effective_gdn_mode(mode: str) -> str:
    return "fp32" if mode == "auto" else mode


def _engine_kwargs(
    args: argparse.Namespace, *, profile: str, load_vision: bool = False
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model_dir": str(args.model) if args.model is not None else None,
        "local_files_only": not bool(args.download),
        "vocab_out": args.vocab_profile,
        "ple_path": str(args.ple_path) if args.ple_path is not None else None,
        "ple_mmap": args.ple_mmap,
        "profile": profile,
        "load_mtp": "auto" if args.mtp == "auto" else (args.mtp == "on"),
        "gdn_state_mode": _effective_gdn_mode(args.gdn_state_mode),
    }
    if load_vision:
        kwargs["load_vision"] = True
    ple_nocache = getattr(args, "ple_nocache", "auto")
    if ple_nocache != "auto":
        kwargs["ple_nocache"] = ple_nocache
    gdn_chunkwise_wy = getattr(args, "gdn_chunkwise_wy", "auto")
    if gdn_chunkwise_wy != "auto":
        kwargs["gdn_chunkwise_wy"] = gdn_chunkwise_wy
    offload = getattr(args, "cold_expert_offload", "auto")
    if offload != "auto":
        kwargs["cold_expert_offload_ratio"] = offload
    kv_mode = getattr(args, "kv_mode", "auto")
    if kv_mode != "auto":
        kwargs["kv_mode"] = kv_mode
    indexer_mode = getattr(args, "indexer_mode", "auto")
    if indexer_mode != "auto":
        kwargs["indexer_mode"] = indexer_mode
    if not bool(getattr(args, "fp32_router", True)):
        kwargs["fp32_router"] = False
    if getattr(args, "proud_basis", None):
        kwargs["proud_basis"] = str(args.proud_basis)
    if getattr(args, "l5_dir", None):
        kwargs["l5_dir"] = str(args.l5_dir)
        kwargs["l5_backend"] = str(getattr(args, "l5_backend", "auto"))
    if getattr(args, "e8_dir", None):
        kwargs["e8_dir"] = str(args.e8_dir)
        kwargs["e8_backend"] = str(getattr(args, "e8_backend", "auto"))
    if getattr(args, "xort_dir", None):
        kwargs["xort_dir"] = str(args.xort_dir)
    if getattr(args, "prefix_disk_dir", None):
        kwargs["prefix_disk_dir"] = str(args.prefix_disk_dir)
        kwargs["prefix_disk_budget_mb"] = int(getattr(args, "prefix_disk_budget_mb", 2048))
        kwargs["prefix_disk_min_tokens"] = int(getattr(args, "prefix_disk_min_tokens", 2048))
        kwargs["prefix_disk_admission_min_hits"] = int(
            getattr(args, "prefix_disk_admission_min_hits", 2)
        )
        kwargs["prefix_disk_pin_sessions"] = bool(
            getattr(args, "prefix_disk_pin_sessions", False)
        )
        kwargs["prefix_disk_snapshot_codec"] = str(
            getattr(args, "prefix_disk_snapshot_codec", "auto")
        )
    return kwargs


def _make_engine(args: argparse.Namespace, *, profile: str, load_vision: bool = False):
    from .engine import FastQwen4Engine

    return FastQwen4Engine(
        **_engine_kwargs(args, profile=profile, load_vision=load_vision)
    )


def _thinking_extra_kwargs(
    args: argparse.Namespace,
    *,
    eff_enable: bool,
    eff_effort: str,
    eff_think_budget: int | None,
    eff_answer_max: int,
) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if eff_enable:
        extra["enable_thinking"] = True
        extra["reasoning_effort"] = eff_effort
        extra["thinking_budget_tokens"] = eff_think_budget
        extra["answer_max_tokens"] = eff_answer_max
    else:
        if args.reasoning_effort is not None:
            extra["reasoning_effort"] = eff_effort
        if args.thinking_budget_tokens is not None:
            extra["thinking_budget_tokens"] = args.thinking_budget_tokens
        if args.answer_max_tokens is not None:
            extra["answer_max_tokens"] = eff_answer_max
    if args.top_p != 1.0:
        extra["top_p"] = args.top_p
    if args.seed is not None:
        extra["seed"] = args.seed
    return extra


def _emit_item(item: Any, *, as_json: bool) -> None:
    if as_json:
        payload: dict[str, Any] = {
            "text": item.text,
            "reasoning": getattr(item, "reasoning", None),
            "parsed": getattr(item, "parsed", None),
            "prompt_tokens": int(getattr(item, "prompt_tokens", 0)),
            "completion_tokens": int(getattr(item, "completion_tokens", 0)),
            "thinking_tokens": int(getattr(item, "thinking_tokens", 0)),
            "answer_tokens": int(getattr(item, "answer_tokens", 0)),
            "protocol_tokens": int(getattr(item, "protocol_tokens", 0)),
            "valid_json": bool(getattr(item, "valid_json", False)),
            "valid_schema": bool(getattr(item, "valid_schema", False)),
            "finish_reason": item.finish_reason,
        }
        tool_calls = getattr(item, "tool_calls", None)
        if tool_calls:
            payload["tool_calls"] = tool_calls
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(item.text)


def _cmd_resolve_paths(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    paths = resolve_paths()
    try:
        ple = paths.resolve_ple_path(args.ple_path)
        model = paths.resolve_model_dir(args.model, local_files_only=not args.download)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {"model_dir": str(model), "ple_path": str(ple) if ple is not None else None}
        )
    )
    return 0


def _cmd_generate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        _validate_common_args(args)
        schema, eff_enable, eff_effort, eff_think_budget, eff_answer_max = (
            _validate_generation_args(args)
        )
    except ValueError as exc:
        parser.error(str(exc))

    eng = _make_engine(args, profile="interactive")
    try:
        spec = _speculative_flag(args.mtp)
        sc_k = int(getattr(args, "self_consistency_samples", 1) or 1)
        if sc_k > 1:
            from fast_shared.self_consistency import generate_self_consistent

            extra = _thinking_extra_kwargs(
                args,
                eff_enable=eff_enable,
                eff_effort=eff_effort,
                eff_think_budget=eff_think_budget,
                eff_answer_max=eff_answer_max,
            )
            sc_res = generate_self_consistent(
                eng,
                [args.prompt],
                k=sc_k,
                adaptive=bool(getattr(args, "self_consistency_adaptive", False)),
                temperature=float(args.temperature) if float(args.temperature) > 0.0 else 0.6,
                max_tokens=eff_answer_max,
                json_schema=schema,
                **extra,
            )
            item = sc_res.items[0]
        elif eff_enable:
            item = eng.chat(
                [{"role": "user", "content": args.prompt}],
                json_schema=schema,
                max_tokens=eff_answer_max,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                speculative=spec,
                enable_thinking=True,
                reasoning_effort=eff_effort,
                thinking_budget_tokens=eff_think_budget,
                answer_max_tokens=eff_answer_max,
            )
        else:
            item = eng.generate(
                args.prompt,
                json_schema=schema,
                max_tokens=eff_answer_max,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                speculative=spec,
            )
        _emit_item(item, as_json=bool(args.json))
    finally:
        eng.close()
    return 0


def _cmd_chat(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        _validate_common_args(args)
        if (args.prompt is None) == (args.messages is None):
            raise ValueError("Provide exactly one of PROMPT or --messages FILE")
        if args.messages is not None:
            messages = _load_messages_file(args.messages)
        else:
            messages = [{"role": "user", "content": args.prompt}]
        if args.system is not None:
            if not messages or messages[0].get("role") not in ("system", "developer"):
                messages = [{"role": "system", "content": args.system}, *messages]
        schema, eff_enable, eff_effort, eff_think_budget, eff_answer_max = (
            _validate_generation_args(args)
        )
    except ValueError as exc:
        parser.error(str(exc))

    eng = _make_engine(args, profile="interactive")
    try:
        item = eng.chat(
            messages,
            json_schema=schema,
            max_tokens=eff_answer_max,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            speculative=_speculative_flag(args.mtp),
            enable_thinking=eff_enable,
            reasoning_effort=eff_effort,
            thinking_budget_tokens=eff_think_budget,
            answer_max_tokens=eff_answer_max,
        )
        _emit_item(item, as_json=bool(args.json))
    finally:
        eng.close()
    return 0


def _cmd_extract_parquet(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    try:
        _validate_common_args(args)
        schema, eff_enable, eff_effort, eff_think_budget, eff_answer_max = (
            _validate_generation_args(args)
        )
        keep_cols = (
            [c.strip() for c in args.keep_cols.split(",") if c.strip()]
            if args.keep_cols
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))

    from .pipeline import extract_parquet

    eng = _make_engine(args, profile="batch")
    try:
        extra = _thinking_extra_kwargs(
            args,
            eff_enable=eff_enable,
            eff_effort=eff_effort,
            eff_think_budget=eff_think_budget,
            eff_answer_max=eff_answer_max,
        )
        summary = extract_parquet(
            eng,
            args.input,
            args.output,
            system_prompt=args.system,
            json_schema=schema,
            text_col=args.text_col,
            keep_cols=keep_cols,
            drop_text_col=bool(args.drop_text_col),
            gpu_batch_size=args.batch_size,
            shard_rows=args.shard_rows,
            max_tokens=eff_answer_max,
            temperature=args.temperature,
            speculative=_speculative_flag(args.mtp),
            resume=bool(args.resume),
            **extra,
        )
        print(
            json.dumps(
                {
                    "docs_processed": summary.docs_processed,
                    "valid_json": summary.valid_json,
                    "valid_schema": summary.valid_schema,
                    "prompt_tokens": summary.prompt_tokens,
                    "completion_tokens": summary.completion_tokens,
                    "elapsed_sec": round(summary.elapsed_sec, 3),
                    "docs_per_sec": round(summary.docs_per_sec, 2),
                    "decode_tok_s": round(summary.decode_tok_s, 1),
                    "output_path": str(summary.output_path),
                },
                indent=2,
            )
        )
    finally:
        eng.close()
    return 0


def _cmd_extract_jsonl(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    try:
        _validate_common_args(args)
        schema, eff_enable, eff_effort, eff_think_budget, eff_answer_max = (
            _validate_generation_args(args)
        )
    except ValueError as exc:
        parser.error(str(exc))

    from .pipeline import extract_jsonl

    eng = _make_engine(args, profile="batch")
    try:
        extra = _thinking_extra_kwargs(
            args,
            eff_enable=eff_enable,
            eff_effort=eff_effort,
            eff_think_budget=eff_think_budget,
            eff_answer_max=eff_answer_max,
        )
        stats = extract_jsonl(
            eng,
            args.input,
            args.output,
            system_prompt=args.system,
            json_schema=schema,
            text_key=args.text_key,
            batch_size=args.batch_size,
            max_tokens=eff_answer_max,
            temperature=args.temperature,
            speculative=_speculative_flag(args.mtp),
            **extra,
        )
        print(json.dumps(stats, indent=2))
    finally:
        eng.close()
    return 0


def _build_serve_server(
    args: argparse.Namespace,
    eng: Any,
    *,
    is_subprocess_idle: bool = False,
) -> Any:
    if getattr(args, "rolling_sse", False):
        from fast_shared.rolling_server import RollingChatHTTPServer, RollingOpenAIChatAdapter

        adapter = RollingOpenAIChatAdapter(
            eng,
            model_name=args.model_name or getattr(eng, "model_name", "fast-qwen4"),
            owned_by="qwen",
            extra_key="fast_qwen4",
            coalesce_ms=args.coalesce_ms,
            max_batch_size=args.batch_size,
            max_concurrent_streams=getattr(args, "max_concurrent_streams", None),
            default_whitespace_flexible=None,
        )
        server_kw: dict[str, Any] = {}
        if is_subprocess_idle:
            server_kw["mlx_cache_limit_mb"] = None
            server_kw["use_wired_limit"] = False
        return RollingChatHTTPServer(
            adapter,
            host=args.host,
            port=args.port,
            **server_kw,
        )
    from .server import FastQwen4Server

    return FastQwen4Server(
        eng,
        host=args.host,
        port=args.port,
        model_name=args.model_name,
        max_batch_size=args.batch_size,
        coalesce_ms=args.coalesce_ms,
    )


def _cmd_serve(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        _validate_common_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    idle_sec = getattr(args, "idle_unload_sec", None)
    use_subproc_idle = idle_sec is not None and float(idle_sec) > 0.0
    if use_subproc_idle:
        from fast_shared.idle_evict import SubprocessIdleEngineManager

        idle_kw: dict[str, Any] = {
            "factory_kwargs": _engine_kwargs(args, profile="interactive"),
            "idle_unload_sec": float(idle_sec),
            "model_name": args.model_name or "fast-qwen4",
        }
        if getattr(args, "max_concurrent_streams", None) is not None:
            idle_kw["max_concurrent_streams"] = int(args.max_concurrent_streams)
        if getattr(args, "prefix_disk_dir", None):
            idle_kw["prefix_disk_dir"] = str(args.prefix_disk_dir)
            idle_kw["prefix_disk_budget_mb"] = int(getattr(args, "prefix_disk_budget_mb", 2048))
        eng: Any = SubprocessIdleEngineManager(
            "fast_qwen4.engine:FastQwen4Engine",
            **idle_kw,
        )
    else:
        eng = _make_engine(args, profile="interactive")
    srv: Any | None = None
    try:
        srv = _build_serve_server(args, eng, is_subprocess_idle=use_subproc_idle)
        try:
            print(
                f"Serving fast-qwen4 ({srv.adapter.model_name}) on http://{srv.host}:{srv.port} "
                f"(idle_unload_sec={idle_sec}, rolling_sse={bool(getattr(args, 'rolling_sse', False))}, "
                f"prefix_disk={_format_prefix_disk_status(args)})",
                flush=True,
            )
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if hasattr(srv, "stop"):
                srv.stop()
            else:
                srv.close()
    finally:
        eng.close()
    return 0


def _cmd_bench(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        _validate_common_args(args)
        schema, eff_enable, eff_effort, eff_think_budget, eff_answer_max = (
            _validate_generation_args(args)
        )
    except ValueError as exc:
        parser.error(str(exc))

    profile = "batch" if args.batch_size > 1 else "interactive"
    eng = _make_engine(args, profile=profile)
    try:
        prompts = [
            f"Summarize key entities and dates in passage #{i}: Alpha Corp filed notice on 2026-03-14."
            for i in range(args.batch_size)
        ]
        extra = _thinking_extra_kwargs(
            args,
            eff_enable=eff_enable,
            eff_effort=eff_effort,
            eff_think_budget=eff_think_budget,
            eff_answer_max=eff_answer_max,
        )
        t0 = time.perf_counter()
        res = eng.generate_batch(
            prompts,
            system_prompt="Extract structured fields as JSON." if schema is not None else None,
            json_schema=schema,
            max_tokens=eff_answer_max,
            temperature=args.temperature,
            batch_size=args.batch_size,
            speculative=_speculative_flag(args.mtp),
            **extra,
        )
        dt = time.perf_counter() - t0
        print(
            json.dumps(
                {
                    "model": getattr(eng, "model_name", "fast-qwen4"),
                    "batch_size": args.batch_size,
                    "elapsed_sec": round(dt, 4),
                    "effective_settings": {
                        "profile": profile,
                        "vocab_profile": args.vocab_profile,
                        "ple_mmap": args.ple_mmap,
                        "requested_mtp": args.mtp,
                        "effective_mtp_loaded": getattr(
                            getattr(eng, "model", None), "mtp", None
                        )
                        is not None,
                        "requested_gdn_state_mode": args.gdn_state_mode,
                        "effective_gdn_state_mode": _effective_gdn_mode(
                            args.gdn_state_mode
                        ),
                        "reasoning_effort": eff_effort,
                        "thinking_budget_tokens": eff_think_budget,
                        "answer_max_tokens": eff_answer_max,
                        "structured": schema is not None,
                    },
                    "valid_json": sum(1 for x in res.items if getattr(x, "valid_json", False)),
                    "valid_schema": sum(1 for x in res.items if getattr(x, "valid_schema", False)),
                    "stats": res.stats,
                },
                indent=2,
            )
        )
    finally:
        eng.close()
    return 0


def _parse_force_full_layers(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if cleaned in ("", "none", "off"):
        return []
    out: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(
                f"--force-full-layers must be comma-separated layer ints or 'none', got {raw!r}"
            ) from exc
        if val < 0:
            raise ValueError(f"--force-full-layers contains negative index {val}")
        out.append(val)
    return out


def _cmd_pack_mixed(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    try:
        if not math.isfinite(args.target_bits) or not (3.0 <= args.target_bits <= 4.0):
            raise ValueError(
                f"--target-bits must be in [3.0, 4.0], got {args.target_bits}"
            )
        if not math.isfinite(args.pi_gamma) or args.pi_gamma < 0.0:
            raise ValueError(
                f"--pi-gamma must be finite and >= 0, got {args.pi_gamma}"
            )
        if not math.isfinite(args.rtaq_reserve_frac) or not (
            0.0 <= args.rtaq_reserve_frac <= 1.0
        ):
            raise ValueError(
                f"--rtaq-reserve-frac must be in [0.0, 1.0], got {args.rtaq_reserve_frac}"
            )
        if not math.isfinite(args.max_shard_gb) or args.max_shard_gb <= 0.0:
            raise ValueError(
                f"--max-shard-gb must be finite and > 0, got {args.max_shard_gb}"
            )
        if args.calibration is not None and args.calibrate:
            raise ValueError("Pass either --calibration FILE or --calibrate, not both")
        if args.calibrate and args.no_calibrate:
            raise ValueError("Pass either --calibrate or --no-calibrate, not both")
        if args.calibration is not None and args.no_calibrate:
            raise ValueError("Cannot combine --calibration FILE with --no-calibrate")
        force_full = _parse_force_full_layers(args.force_full_layers)
        if args.model is not None and (Path(args.model).expanduser() / "config.json").is_file():
            source_dir = Path(args.model).expanduser().resolve()
        else:
            paths = resolve_paths()
            source_dir = paths.resolve_model_dir(
                args.model, local_files_only=not bool(args.download)
            )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    from fast_shared.bench import InsufficientUmaHeadroomError
    from .packager import pack_mixed_bit_checkpoint

    eff_run_cal = (
        False
        if (args.calibration is not None or args.no_calibrate)
        else True
    )
    try:
        report = pack_mixed_bit_checkpoint(
            source_dir,
            args.output,
            target_avg_bits=float(args.target_bits),
            calibration_path=args.calibration,
            run_calibration=eff_run_cal,
            budget_regime=args.budget_regime,
            pi_gamma=float(args.pi_gamma),
            impute_unvisited=args.impute_unvisited,
            force_full_layers=force_full,
            rtaq_reserve_frac=float(args.rtaq_reserve_frac),
            allow_quantized_router=bool(args.allow_quantized_router),
            strip_vision=bool(args.strip_vision),
            max_shard_bytes=max(1, int(round(float(args.max_shard_gb) * (1024**3)))),
            verify_routing=not bool(args.no_verify_routing),
            device=args.device,
            lock_path=args.lock_path,
            min_free_mem_gib=args.min_free_mem_gib,
        )
    except InsufficientUmaHeadroomError as exc:
        print(f"UMA HEADROOM GUARD FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _cmd_pack_lattice(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    import numpy as np
    from fast_shared.bench import (
        InsufficientUmaHeadroomError,
        optional_locked_swap_window,
    )

    try:
        _validate_common_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        with optional_locked_swap_window(
            args.lock_path,
            label="fast_qwen4_pack_lattice",
            min_free_mem_gib=args.min_free_mem_gib,
        ) as lock_info:
            eng = _make_engine(args, profile="interactive")
            try:
                h_diag_map = None
                if getattr(args, "h_diag_npz", None):
                    z = np.load(str(args.h_diag_npz), allow_pickle=False)
                    h_diag_map = {str(k): np.asarray(z[k], dtype=np.float32) for k in z.files}
                out_dir = Path(args.output).expanduser().resolve()
                if args.format == "e8":
                    from fast_shared.e8_lattice import save_e8_model_dir

                    man = save_e8_model_dir(
                        eng.model,
                        out_dir,
                        bits=int(args.e8_bits),
                        compand_mode=str(args.compand_mode),
                        h_diag_map=h_diag_map,
                        use_esg=bool(args.use_esg),
                    )
                    payload: dict[str, Any] = {
                        "format": "e8",
                        "root": str(man.root),
                        "bits": man.bits,
                        "compand_mode": man.compand_mode,
                        "layers": len(man.layer_files),
                    }
                elif args.format == "xort":
                    from fast_shared.xort_io import save_xort_model_dir

                    man = save_xort_model_dir(eng.model, out_dir, h_diag_map=h_diag_map)
                    payload = {"format": "xort", "root": str(man.root), "layers": len(man.layer_files)}
                else:
                    from fast_shared.l5_io import save_l5_model_dir

                    man = save_l5_model_dir(
                        eng.model,
                        out_dir,
                        codec=str(args.l5_codec),
                        box_bits=int(args.box_bits),
                        input_transform=str(args.input_transform),
                        dual_grid="auto" if args.dual_grid is None else bool(args.dual_grid),
                        h_diag_map=h_diag_map,
                        adaptive_fwht_gate=bool(args.adaptive_fwht_gate),
                        use_esg=bool(args.use_esg),
                    )
                    payload = {
                        "format": "l5",
                        "codec": getattr(man, "codec", str(args.l5_codec)),
                        "root": str(man.root),
                        "box_bits": man.box_bits,
                        "dual_grid": man.dual_grid,
                        "input_transform": man.input_transform,
                        "layers": len(man.layer_files),
                    }
                if lock_info is not None:
                    payload["lock_telemetry"] = lock_info.finalize()
                print(json.dumps(payload, indent=2))
            finally:
                eng.close()
    except InsufficientUmaHeadroomError as exc:
        print(f"UMA HEADROOM GUARD FAILED: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_ocr(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from PIL import Image
    from .vision import QWEN4_OCR_PROMPT

    try:
        _validate_common_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    prompt = args.prompt or QWEN4_OCR_PROMPT
    results_out: list[dict[str, Any]] = []
    with _make_engine(args, profile="interactive", load_vision=True) as eng:
        for img_path in args.images:
            pil_img = Image.open(img_path).convert("RGB")
            gen = eng.ocr_image(
                pil_img,
                prompt=prompt,
                max_tokens=int(args.max_tokens),
                max_pixels=int(args.max_pixels),
                speculative=_speculative_flag(args.mtp),
            )
            results_out.append(
                {
                    "image": str(img_path),
                    "text": gen.text,
                    "prompt_tokens": int(getattr(gen, "prompt_tokens", 0)),
                    "completion_tokens": int(getattr(gen, "completion_tokens", 0)),
                    "finish_reason": getattr(gen, "finish_reason", "stop"),
                }
            )
    if args.output:
        Path(args.output).write_text(
            json.dumps(results_out, indent=2, ensure_ascii=False)
            if args.json
            else "\n\n---\n\n".join(r["text"] for r in results_out),
            encoding="utf-8",
        )
    if args.json:
        print(json.dumps(results_out, indent=2, ensure_ascii=False))
    else:
        print("\n\n---\n\n".join(r["text"] for r in results_out))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fast-qwen4",
        description="Apple Silicon native Qwen4-Exp inference CLI (or bare path resolver when called without a subcommand).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Local checkpoint directory, preset, or Hugging Face repo (bare path inspection)",
    )
    parser.add_argument(
        "--ple-path",
        default=None,
        help="Optional row-packed PLE file, shard, or shard directory (bare path inspection)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow a Hugging Face download (bare path inspection)",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    p_gen = sub.add_parser("generate", help="Generate from a single prompt")
    _add_common_model_args(p_gen)
    p_gen.add_argument("prompt")
    _add_generation_args(p_gen, default_answer_tokens=512)
    p_gen.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p_gen.set_defaults(func=_cmd_generate, default_answer_tokens=512)

    p_chat = sub.add_parser("chat", help="Run chat generation from PROMPT or --messages FILE")
    _add_common_model_args(p_chat)
    p_chat.add_argument("prompt", nargs="?", default=None)
    p_chat.add_argument(
        "--messages",
        default=None,
        help="Path to a UTF-8 JSON file containing a message array",
    )
    p_chat.add_argument("--system", default=None, help="Optional system prompt")
    _add_generation_args(p_chat, default_answer_tokens=512)
    p_chat.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p_chat.set_defaults(func=_cmd_chat, default_answer_tokens=512)

    p_pq = sub.add_parser(
        "extract-parquet",
        help="Stream-extract structured JSON from Parquet input(s)",
    )
    _add_common_model_args(p_pq)
    p_pq.add_argument("--input", required=True)
    p_pq.add_argument("--output", required=True)
    p_pq.add_argument("--system", default="Extract structured JSON.")
    p_pq.add_argument("--text-col", default=None)
    p_pq.add_argument("--keep-cols", default=None)
    p_pq.add_argument("--drop-text-col", action="store_true")
    p_pq.add_argument("--resume", action="store_true")
    p_pq.add_argument("--shard-rows", type=int, default=4096)
    p_pq.add_argument("--batch-size", type=int, default=8)
    _add_generation_args(p_pq, default_answer_tokens=512)
    p_pq.set_defaults(func=_cmd_extract_parquet, default_answer_tokens=512)

    p_jl = sub.add_parser(
        "extract-jsonl",
        help="Batch-extract structured JSON from JSON/JSONL into JSONL",
    )
    _add_common_model_args(p_jl)
    p_jl.add_argument("--input", required=True)
    p_jl.add_argument("--output", required=True)
    p_jl.add_argument("--system", default="Extract structured JSON.")
    p_jl.add_argument("--text-key", default="text")
    p_jl.add_argument("--batch-size", type=int, default=8)
    _add_generation_args(p_jl, default_answer_tokens=512)
    p_jl.set_defaults(func=_cmd_extract_jsonl, default_answer_tokens=512)

    p_srv = sub.add_parser("serve", help="Run the OpenAI-compatible HTTP server")
    _add_common_model_args(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--model-name", default=None)
    p_srv.add_argument("--batch-size", type=int, default=8)
    p_srv.add_argument("--coalesce-ms", type=float, default=0.0)
    p_srv.add_argument(
        "--idle-unload-sec",
        type=float,
        default=None,
        help="Run engine in an isolated worker subprocess and auto-unload after N idle seconds (reclaims ~98.8%% UMA RAM)",
    )
    p_srv.add_argument(
        "--rolling-sse",
        action="store_true",
        help="Enable continuous-batching rolling SSE dispatcher with SALT 2-4 stream MoE/GDN admission control (HTTP 429 Retry-After) & RadixFlow state-ready traversal",
    )
    p_srv.add_argument(
        "--max-concurrent-streams",
        type=_min_int(1),
        default=None,
        help="Optional max concurrent rolling SSE streams (clamped safely by SALT 256E MoE/GDN UMA ceilings)",
    )
    p_srv.set_defaults(func=_cmd_serve)

    p_bn = sub.add_parser(
        "bench",
        help="Run a synthetic smoke batch benchmark through generate_batch",
    )
    _add_common_model_args(p_bn)
    p_bn.add_argument("--batch-size", type=int, default=1)
    _add_generation_args(p_bn, default_answer_tokens=64)
    p_bn.set_defaults(func=_cmd_bench, default_answer_tokens=64)

    p_pm = sub.add_parser(
        "pack-mixed",
        help="Stream-pack an offline-permuted [hot Q4_g64 | cold Q3_g64] oQ3.25e checkpoint",
    )
    p_pm.add_argument(
        "--model",
        default=None,
        help="Source checkpoint directory, preset (e.g. oQ4e), or Hugging Face repo",
    )
    p_pm.add_argument(
        "--download",
        action="store_true",
        help="Allow downloading a missing source checkpoint snapshot from Hugging Face",
    )
    p_pm.add_argument(
        "--output",
        required=True,
        help="Output directory for the packed mixed-bit checkpoint",
    )
    p_pm.add_argument(
        "--target-bits",
        type=float,
        default=3.25,
        help="Target average MoE expert bit-width in [3.0, 4.0] (default: 3.25)",
    )
    p_pm.add_argument(
        "--calibration",
        default=None,
        help="Optional calibration JSON containing traffic_counts, expert_distortion, and optional rtaq_mask",
    )
    p_pm.add_argument(
        "--calibrate",
        action="store_true",
        help="Explicitly run built-in 5-domain Zipf traffic + </think> RTAQ + shard distortion calibration (default when --calibration is omitted)",
    )
    p_pm.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Skip default 5-domain calibration and use shard-distortion-only decode_read allocation",
    )
    p_pm.add_argument(
        "--budget-regime",
        choices=("storage", "decode_read"),
        default="storage",
        help="DuoRate allocation regime: storage (pi-weighted, default) or decode_read (uniform pi)",
    )
    p_pm.add_argument(
        "--pi-gamma",
        type=float,
        default=0.5,
        help="Zipf routing frequency exponent (default: 0.5 dampened ProQuant/NatScale; 1.0=pure Zipf KKT)",
    )
    p_pm.add_argument(
        "--impute-unvisited",
        choices=("median", "zero"),
        default="median",
        help="Unvisited expert traffic imputation (default: median per DuoRate p.156)",
    )
    p_pm.add_argument(
        "--force-full-layers",
        default=None,
        help="Comma-separated layer indices locked to 100%% Q4 (default: 24,25 when L>=26; pass 'none' to disable)",
    )
    p_pm.add_argument(
        "--rtaq-reserve-frac",
        type=float,
        default=0.02,
        help="Fraction of expert slots reserved for </think>-termination experts when RTAQ scores exist (default: 0.02)",
    )
    p_pm.add_argument(
        "--max-shard-gb",
        type=float,
        default=4.0,
        help="Maximum output safetensors shard size in GiB (default: 4.0)",
    )
    p_pm.add_argument(
        "--strip-vision",
        action="store_true",
        help="Drop visual/vision_tower tensors to emit a smaller text-only checkpoint",
    )
    p_pm.add_argument(
        "--allow-quantized-router",
        action="store_true",
        help="Explicitly override the mlp.gate >= BF16 router precision guard",
    )
    p_pm.add_argument(
        "--no-verify-routing",
        action="store_true",
        help="Skip per-layer router permutation bit-invariance verification",
    )
    p_pm.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Device for offline distortion/quantization math (default: cpu)",
    )
    p_pm.add_argument(
        "--lock-path",
        default=None,
        help="Optional exclusive flock path wrapped with post-lock swap telemetry (fs-7c1l)",
    )
    p_pm.add_argument(
        "--min-free-mem-gib",
        type=_parse_nonneg_float,
        default=None,
        help="Optional pre-load minimum available host UMA memory in GiB required before loading weights (0 disables)",
    )
    p_pm.set_defaults(func=_cmd_pack_mixed)

    p_pl = sub.add_parser(
        "pack-lattice",
        help="Pack Qwen4 MoE/dense layers into L5-R4/R5, E8-2b (wc1_c default)/3b, or XOR-Trellis safetensors",
    )
    _add_common_model_args(p_pl)
    p_pl.add_argument("--format", choices=("l5", "e8", "xort"), default="l5")
    p_pl.add_argument(
        "--l5-codec",
        choices=("l5_box_g64", "l5_d8_g128_4bpw", "l5_d8_g128_3bpw"),
        default="l5_box_g64",
        help="L5 lattice codec (l5_box_g64 default, l5_d8_g128_4bpw 4.0bpw D_8, l5_d8_g128_3bpw 3.0bpw D_8)",
    )
    p_pl.add_argument("--output", required=True, help="Output directory for packed weights + manifest")
    p_pl.add_argument("--box-bits", type=int, choices=(3, 4, 5), default=4, help="L5 box bits (4=R4 3.0bpw, 5=R5 4.0bpw)")
    p_pl.add_argument("--e8-bits", type=int, choices=(2, 3), default=2, help="E8 bit-width (2=wc1_c default, 3=E8-3b)")
    p_pl.add_argument("--compand-mode", choices=("auto", "wc1_c", "none"), default="auto", help="E8 companding mode (auto -> wc1_c for symmetric E8-2b)")
    p_pl.add_argument("--input-transform", choices=("fwht64", "fwht128", "rht4096", "none"), default="fwht64")
    p_pl.add_argument(
        "--dual-grid",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable L5 dual-grid companding (default: enabled for R4/R5, disabled for R3; pass --no-dual-grid to disable)",
    )
    p_pl.add_argument("--h-diag-npz", default=None, help="Optional .npz mapping projection stems to diagonal H_ii curvature")
    p_pl.add_argument("--adaptive-fwht-gate", action="store_true", help="Auto-select zero-FWHT weighted CVP vs FWHT64 per projection")
    p_pl.add_argument("--use-esg", action="store_true", help="Apply SwiGLU ESG_d channel permutation when down_proj H_ii is given")
    p_pl.add_argument(
        "--lock-path",
        default=None,
        help="Optional exclusive flock path wrapped with post-lock swap telemetry (fs-7c1l)",
    )
    p_pl.add_argument(
        "--min-free-mem-gib",
        type=_parse_nonneg_float,
        default=None,
        help="Optional pre-load minimum available host UMA memory in GiB required before loading weights (0 disables)",
    )
    p_pl.set_defaults(func=_cmd_pack_lattice)

    p_ocr = sub.add_parser("ocr", help="Run Qwen4-35B-A3B 27L VLM OCR on one or more document images (fs-xtav)")
    _add_common_model_args(p_ocr)
    p_ocr.add_argument("images", nargs="+", help="Input image path(s)")
    p_ocr.add_argument("--prompt", default=None, help="Optional custom VLM OCR instruction prompt")
    p_ocr.add_argument("--max-tokens", type=int, default=2048)
    p_ocr.add_argument("--max-pixels", type=int, default=2_097_152)
    p_ocr.add_argument("--output", default=None, help="Optional output file path")
    p_ocr.add_argument("--json", action="store_true", help="Emit JSON output")
    p_ocr.set_defaults(func=_cmd_ocr)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        return _cmd_resolve_paths(args, parser)
    return int(args.func(args, parser))


if __name__ == "__main__":
    raise SystemExit(main())
