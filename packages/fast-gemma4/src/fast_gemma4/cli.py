"""CLI entrypoints (`gemma4 setup-weights|setup-ane|generate|extract|parquet|serve|verify|bench|compile-playbook`)."""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from typing import Any

import numpy as np

from fast_shared.hf import copy_tokenizer_files, resolve_hf_model_dir

from .engine import FastGemma4Engine
from .paths import DEFAULT_HF_REPO, ensure_prebuilt_early14_artifacts, resolve_paths
from .pipeline import extract_jsonl, extract_parquet
from .server import FastGemma4Server


class _ExplicitSetAction(argparse.Action):
    """Record when an optional flag was explicitly supplied on the command line."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


def _resolve_cli_kv_i8(args: argparse.Namespace) -> bool | str:
    if getattr(args, "no_kv_i8", False):
        return False
    val = getattr(args, "kv_i8", "auto")
    return val if isinstance(val, bool) else str(val)


def _resolve_cli_ane_ring_variant(args: argparse.Namespace) -> str:
    ring_var = getattr(args, "ane_ring_variant", None)
    if ring_var:
        return str(ring_var)
    if getattr(args, "_ane_variant_explicit", False):
        return str(getattr(args, "ane_variant", "auto"))
    return "auto"


def _apply_prefix_disk_kwargs(args: argparse.Namespace, kw: dict[str, Any]) -> None:
    pdir = getattr(args, "prefix_disk_dir", None)
    if pdir:
        kw["prefix_disk_dir"] = str(pdir)
        kw["prefix_disk_budget_mb"] = int(getattr(args, "prefix_disk_budget_mb", 2048))
        kw["prefix_disk_min_tokens"] = int(getattr(args, "prefix_disk_min_tokens", 2048))
        kw["prefix_disk_admission_min_hits"] = int(getattr(args, "prefix_disk_admission_min_hits", 2))
        kw["prefix_disk_pin_sessions"] = bool(getattr(args, "prefix_disk_pin_sessions", False))


def _format_prefix_disk_status(args: argparse.Namespace) -> str:
    if not getattr(args, "prefix_disk_dir", None):
        return "off"
    return (
        f"on(budget_mb={int(getattr(args, 'prefix_disk_budget_mb', 2048))},"
        f"min_tokens={int(getattr(args, 'prefix_disk_min_tokens', 2048))},"
        f"admission_min_hits={int(getattr(args, 'prefix_disk_admission_min_hits', 2))},"
        f"pin_sessions={bool(getattr(args, 'prefix_disk_pin_sessions', False))})"
    )


def _engine_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    ane_var = getattr(args, "ane_variant", "fp16")
    ane_ring_var = _resolve_cli_ane_ring_variant(args)
    mtp_ref = getattr(args, "mtp_drafter_path", None) or (True if getattr(args, "mtp_drafter", False) else None)
    kw: dict[str, Any] = {
        "home": str(args.home) if args.home is not None else None,
        "model_dir": str(args.model_dir) if getattr(args, "model_dir", None) is not None else None,
        "default_mode": getattr(args, "mode", "auto"),
        "vocab_out": getattr(args, "vocab_out", None),
        "ane_variant": ane_var,
        "ane_ring_variant": ane_ring_var,
        "lm_head_mode": getattr(args, "lm_head_mode", "q4"),
        "mlp_dtype": getattr(args, "mlp_dtype", "auto"),
        "kv_i8": _resolve_cli_kv_i8(args),
        "kv_sketch_k": (int(args.kv_sketch_k) if getattr(args, "kv_sketch_k", 0) else None),
        "kv_sketch_min_seq_len": getattr(args, "kv_sketch_min_len", None),
        "playbook_adapter": getattr(args, "playbook_adapter", None),
        "playbook_id": getattr(args, "playbook_id", None),
        "proud_basis": getattr(args, "proud_basis", None),
        "l5_dir": getattr(args, "l5_dir", None),
        "l5_backend": str(getattr(args, "l5_backend", "auto")),
        "xort_dir": getattr(args, "xort_dir", None),
        "mtp_drafter": mtp_ref,
        "warmup": not getattr(args, "no_warmup", False),
        "warmup_ane": bool(getattr(args, "mode", "auto") == "hetero"),
    }
    if getattr(args, "allow_english_vocab_prune", False):
        kw["allow_english_vocab_prune"] = True
    spec_mode = getattr(args, "speculative_mode", None)
    if spec_mode and str(spec_mode).strip().lower() != "auto":
        kw["speculative_mode"] = str(spec_mode).strip().lower()
    hyst_k0 = getattr(args, "cascade_hysteresis_k0", None)
    if hyst_k0 is not None and int(hyst_k0) != 1:
        kw["cascade_hysteresis_k0"] = int(hyst_k0)
    _apply_prefix_disk_kwargs(args, kw)
    return kw


def _make_engine(args: argparse.Namespace) -> FastGemma4Engine:
    return FastGemma4Engine(**_engine_kwargs(args))


def _resolve_script(paths: Any, name: str) -> Path:
    script = paths.home / "scripts" / name
    if script.exists():
        return script
    return Path(__file__).resolve().parents[2] / "scripts" / name


def _cmd_setup_weights(args: argparse.Namespace) -> int:
    paths = resolve_paths(args.home)
    model_dir = resolve_hf_model_dir(args.model_dir, DEFAULT_HF_REPO, local_files_only=args.local_files_only)
    copy_tokenizer_files(model_dir, paths.tokenizer_dir)

    from_source = bool(getattr(args, "from_source", False))
    if not from_source and not args.model_dir:
        ensure_prebuilt_early14_artifacts(
            args.home,
            local_files_only=args.local_files_only,
            include_ane=not args.skip_early14,
        )
        return 0

    script_vocab = _resolve_script(paths, "build_vocab_remap.py")
    if script_vocab.exists():
        rc = subprocess.call([sys.executable, str(script_vocab), "--home", str(paths.home)])
        if rc != 0:
            return rc

    if not args.skip_early14:
        script_exp = _resolve_script(paths, "export_early14_f16.py")
        if script_exp.exists():
            cmd = [sys.executable, str(script_exp), "--home", str(paths.home), "--model-dir", str(model_dir)]
            return subprocess.call(cmd)
    return 0


def _cmd_setup_ane(args: argparse.Namespace) -> int:
    paths = resolve_paths(args.home)
    from_source = bool(getattr(args, "from_source", False))
    if not from_source and not getattr(args, "model_dir", None):
        ensure_prebuilt_early14_artifacts(
            args.home,
            local_files_only=bool(getattr(args, "local_files_only", False)),
            include_ane=True,
        )
        return 0

    script = _resolve_script(paths, "build_ane_models.py")
    if not script.exists():
        raise FileNotFoundError(f"Missing {script}")
    cmd = [sys.executable, str(script), "--home", str(paths.home), "--variant", args.variant]
    if getattr(args, "model_dir", None):
        cmd.extend(["--model-dir", str(args.model_dir)])
    return subprocess.call(cmd)


def _cmd_generate(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    try:
        sys_txt = Path(args.system_file).read_text(encoding="utf-8") if getattr(args, "system_file", None) else args.system
        schema_str = Path(args.schema).read_text(encoding="utf-8") if args.schema else None
        prompt: object = json.loads(Path(args.messages_json).read_text(encoding="utf-8")) if args.messages_json else args.prompt
        transcript_val = getattr(args, "transcript", None)
        if transcript_val and isinstance(prompt, str):
            from .kie import build_joint_kie_prompt

            tr_text = Path(transcript_val).read_text(encoding="utf-8") if Path(transcript_val).is_file() else str(transcript_val)
            prompt = build_joint_kie_prompt(prompt, tr_text)
        spec = True if args.speculative else (False if args.no_speculative else None)
        sc_k = int(getattr(args, "self_consistency_samples", 1) or 1)
        if sc_k > 1 and not getattr(args, "image", None):
            from fast_shared.self_consistency import generate_self_consistent

            sc_res = generate_self_consistent(
                eng,
                [prompt],
                k=sc_k,
                adaptive=bool(getattr(args, "self_consistency_adaptive", False)),
                temperature=float(args.temperature) if float(args.temperature) > 0.0 else 0.6,
                max_tokens=args.max_tokens,
                system_prompt=sys_txt,
                json_schema=schema_str,
                enable_thinking=bool(getattr(args, "enable_thinking", False)),
            )
            item = sc_res.items[0]
        else:
            req_images = getattr(args, "image", None)
            item = eng.generate(
                prompt,  # type: ignore[arg-type]
                images=req_images,
                max_soft_tokens=(getattr(args, "max_soft_tokens", 280) if req_images else None),
                system_prompt=sys_txt,
                json_schema=schema_str,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                mode=args.mode,
                speculative=spec,
                enable_thinking=bool(getattr(args, "enable_thinking", False)),
                thinking_budget_tokens=getattr(args, "thinking_budget_tokens", None),
                answer_max_tokens=getattr(args, "answer_max_tokens", None),
                whitespace_flexible=args.whitespace_flexible,
                max_whitespace_run=getattr(args, "json_max_whitespace", None),
                playbook_id=getattr(args, "playbook_id", None),
                session_id=getattr(args, "session_id", None),
                speculative_mode=getattr(args, "speculative_mode", None),
                cascade_hysteresis_k0=getattr(args, "cascade_hysteresis_k0", None),
            )
        if args.json:
            payload: dict[str, object] = {
                "text": item.text,
                "parsed": item.parsed,
                "prompt_tokens": item.prompt_tokens,
                "completion_tokens": item.completion_tokens,
                "valid_json": item.valid_json,
                "valid_schema": item.valid_schema,
                "finish_reason": item.finish_reason,
            }
            if getattr(item, "reasoning", None) is not None:
                payload["reasoning"] = item.reasoning
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(item.text)
    finally:
        eng.close()
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    try:
        sys_txt = Path(args.system_file).read_text(encoding="utf-8") if args.system_file else args.system
        schema_str = Path(args.schema).read_text(encoding="utf-8") if args.schema else None
        spec = True if args.speculative else (False if args.no_speculative else None)
        stats = extract_jsonl(
            eng,
            args.input,
            args.output,
            system_prompt=sys_txt,
            json_schema=schema_str,
            text_key=args.text_key,
            image_key=getattr(args, "image_key", None),
            max_soft_tokens=getattr(args, "max_soft_tokens", 280),
            mode=args.mode,
            speculative=spec,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            whitespace_flexible=args.whitespace_flexible,
        )
        print(json.dumps(stats, indent=2))
    finally:
        eng.close()
    return 0


def _cmd_parquet(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    try:
        sys_txt = Path(args.system_file).read_text(encoding="utf-8") if args.system_file else args.system
        schema_str = Path(args.schema).read_text(encoding="utf-8") if args.schema else None
        spec = True if args.speculative else (False if args.no_speculative else None)
        summary = extract_parquet(
            eng,
            args.input,
            args.output,
            system_prompt=sys_txt,
            json_schema=schema_str,
            text_col=args.text_col,
            image_col=getattr(args, "image_col", None),
            max_soft_tokens=getattr(args, "max_soft_tokens", 280),
            keep_cols=[c.strip() for c in args.keep_cols.split(",")] if args.keep_cols else None,
            drop_text_col=args.drop_text_col,
            mode=args.mode,
            speculative=spec,
            batch_rows=args.batch_rows,
            shard_rows=args.shard_rows,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            whitespace_flexible=args.whitespace_flexible,
            max_chars=args.max_chars,
            max_pages=args.max_pages,
            filter_ocr=args.filter_ocr,
            ocr_pages_only=args.ocr_pages_only,
            resume=args.resume,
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


def _build_serve_server(
    args: argparse.Namespace,
    eng: Any,
    *,
    is_subprocess_idle: bool = False,
) -> Any:
    eff_max_soft_tokens = getattr(args, "max_soft_tokens", 280)
    allow_local_imgs = bool(getattr(args, "allow_local_image_files", False))
    allowed_roots = getattr(args, "allowed_image_root", None)
    raw_max_body = getattr(args, "max_body_bytes", None)
    if getattr(args, "rolling_sse", False):
        from fast_shared.rolling_server import RollingChatHTTPServer, RollingOpenAIChatAdapter
        from fast_shared.server import _normalize_allowed_image_roots

        adapter = RollingOpenAIChatAdapter(
            eng,
            model_name=args.model_name or getattr(eng, "model_name", "google/gemma-4-E2B-it"),
            owned_by="google",
            extra_key="fast_gemma4",
            coalesce_ms=args.coalesce_ms,
            max_batch_size=args.max_batch,
            default_whitespace_flexible=None,
        )
        adapter.default_max_soft_tokens = int(eff_max_soft_tokens) if eff_max_soft_tokens is not None else 280
        adapter.allow_local_image_files = allow_local_imgs
        adapter.allowed_image_roots = _normalize_allowed_image_roots(allowed_roots)
        server_kw: dict[str, Any] = {}
        if raw_max_body is not None:
            server_kw["max_body_bytes"] = int(raw_max_body)
        if is_subprocess_idle:
            server_kw["mlx_cache_limit_mb"] = None
            server_kw["use_wired_limit"] = False
        return RollingChatHTTPServer(
            adapter,
            host=args.host,
            port=args.port,
            **server_kw,
        )
    srv_kw: dict[str, Any] = {
        "default_max_soft_tokens": int(eff_max_soft_tokens) if eff_max_soft_tokens is not None else 280,
        "allow_local_image_files": allow_local_imgs,
        "allowed_image_roots": allowed_roots,
    }
    if raw_max_body is not None:
        srv_kw["max_body_bytes"] = int(raw_max_body)
    return FastGemma4Server(
        eng,
        host=args.host,
        port=args.port,
        model_name=args.model_name,
        coalesce_ms=args.coalesce_ms,
        max_batch_size=args.max_batch,
        **srv_kw,
    )


def _cmd_serve(args: argparse.Namespace) -> int:
    idle_sec = getattr(args, "idle_unload_sec", None)
    use_subproc_idle = idle_sec is not None and float(idle_sec) > 0.0
    if use_subproc_idle:
        from fast_shared.idle_evict import SubprocessIdleEngineManager

        idle_kw: dict[str, Any] = {
            "factory_kwargs": _engine_kwargs(args),
            "idle_unload_sec": float(idle_sec),
            "model_name": args.model_name,
        }
        if getattr(args, "prefix_disk_dir", None):
            idle_kw["prefix_disk_dir"] = str(args.prefix_disk_dir)
            idle_kw["prefix_disk_budget_mb"] = int(getattr(args, "prefix_disk_budget_mb", 2048))
        eng: Any = SubprocessIdleEngineManager(
            "fast_gemma4.engine:FastGemma4Engine",
            **idle_kw,
        )
    else:
        eng = _make_engine(args)

    srv: Any | None = None
    try:
        srv = _build_serve_server(args, eng, is_subprocess_idle=use_subproc_idle)
        print(
            f"fast-gemma4 listening on http://{srv.host}:{srv.port} "
            f"(model={srv.adapter.model_name}, ane={getattr(eng, 'ane_available', 'lazy')}, "
            f"mode={getattr(eng, 'default_mode', getattr(args, 'mode', 'auto'))}, "
            f"coalesce_ms={args.coalesce_ms}, idle_unload_sec={idle_sec}, "
            f"rolling_sse={bool(getattr(args, 'rolling_sse', False))}, "
            f"prefix_disk={_format_prefix_disk_status(args)})"
        )
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if srv is not None:
            if hasattr(srv, "stop"):
                srv.stop()
            else:
                srv.close()
        eng.close()
    return 0


def _load_fixture_dataset(paths) -> tuple[str, str, list[str]]:
    fix_dir = paths.home / "tests" / "fixtures"
    schema_p = fix_dir / "extract_v1.schema.json"
    docs_p = fix_dir / "sample_docs_8.json"
    if schema_p.exists() and docs_p.exists():
        schema_str = schema_p.read_text(encoding="utf-8")
        docs = json.loads(docs_p.read_text(encoding="utf-8"))
        sys_p = fix_dir / "sys_extract_v1.txt"
        if sys_p.exists():
            sys_prompt = sys_p.read_text(encoding="utf-8").strip()
        else:
            sys_prompt = (
                "Extract structured document metadata as strict JSON matching the schema. "
                "Use exact substrings for entity names when possible."
            )
        prompts = [f"Known metadata: {known}\nFilename: {fn}\nText:\n{txt}" for _, fn, known, txt in docs]
        return sys_prompt, schema_str, prompts

    schema_str = json.dumps(
        {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "domain": {"type": "string", "enum": ["energy", "finance", "transportation", "other"]},
                "entities": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["title", "domain", "entities"],
            "additionalProperties": False,
        }
    )
    sys_prompt = "Extract document metadata as one JSON object matching the schema. Output raw JSON only."
    prompts = [
        f"Filename: report_{i:02d}.txt\nText:\nPacific Transmission Consortium technical report PTR-2025-{i:02d} on regional substation inverter stability and grid protection upgrades."
        for i in range(8)
    ]
    return sys_prompt, schema_str, prompts


def _cmd_verify(args: argparse.Namespace) -> int:
    paths = resolve_paths(args.home)
    kw: dict[str, Any] = {
        "home": args.home,
        "model_dir": getattr(args, "model_dir", None),
        "default_mode": "gpu",
        "vocab_out": args.vocab_out,
        "lm_head_mode": getattr(args, "lm_head_mode", "q4"),
        "mlp_dtype": getattr(args, "mlp_dtype", "auto"),
        "kv_i8": _resolve_cli_kv_i8(args),
        "kv_sketch_k": (int(args.kv_sketch_k) if getattr(args, "kv_sketch_k", 0) else None),
        "kv_sketch_min_seq_len": getattr(args, "kv_sketch_min_len", None),
        "playbook_adapter": getattr(args, "playbook_adapter", None),
        "playbook_id": getattr(args, "playbook_id", None),
        "proud_basis": getattr(args, "proud_basis", None),
        "allow_english_vocab_prune": bool(getattr(args, "allow_english_vocab_prune", False)),
        "warmup": True,
        "warmup_ane": False,
    }
    _apply_prefix_disk_kwargs(args, kw)
    eng = FastGemma4Engine(**kw)
    try:
        print(
            f"home={paths.home} vocab_out={eng.model.vocab_size} param_gb={eng.model.param_gb:.2f}GB "
            f"mpp={eng.model.use_mpp} ane_available={eng.ane_available} bundle={eng._ane_bundle}"
        )
        if paths.lib_ane_prefix.exists() and eng._ane_bundle is not None and paths.ane_cli.exists():
            out = subprocess.check_output(
                [str(paths.ane_cli), "--model", str(eng._ane_bundle), "--batch", "4", "--iters", "1", "--inspect", "--json"],
                text=True,
            ).strip()
            print(f"native_ane_inspect={out.splitlines()[-1]}")

        sys_prompt, schema_str, base_prompts = _load_fixture_dataset(paths)
        r_gpu = eng.generate_batch(
            base_prompts,
            system_prompt=sys_prompt,
            json_schema=schema_str,
            max_tokens=512,
            mode="gpu",
            speculative=False,
        )
        r_spec = eng.generate_batch(
            base_prompts,
            system_prompt=sys_prompt,
            json_schema=schema_str,
            max_tokens=512,
            mode="gpu",
            speculative=True,
        )
        spec_exact = sum(1 for a, b in zip(r_gpu.items, r_spec.items) if a.parsed and b.parsed and a.parsed.get("status") == b.parsed.get("status") and a.parsed.get("primary_kind") == b.parsed.get("primary_kind"))
        print(
            f"GPU 8-doc: valid_json={r_gpu.stats['valid_json_count']}/8 valid_schema={r_gpu.stats['valid_schema_count']}/8 | "
            f"PromptLookup semantic_match={spec_exact}/8 (spec_valid={r_spec.stats['valid_schema_count']}/8) | "
            f"decode_gpu={r_gpu.stats['decode_tok_s']:.0f} tok/s vs spec={r_spec.stats['decode_tok_s']:.0f} tok/s"
        )
        if eng.ane_available:
            # Pad to >=64 docs (min wave size) and check hetero ANE+GPU exact schema compliance
            pad_prompts = [base_prompts[i % len(base_prompts)] for i in range(64)]
            r_het = eng.generate_batch(
                pad_prompts,
                system_prompt=sys_prompt,
                json_schema=schema_str,
                max_tokens=512,
                mode="hetero",
                batch_size=64,
            )
            print(
                f"Hetero 64-doc (1 wave ANE+GPU): valid_json={r_het.stats['valid_json_count']}/64 "
                f"valid_schema={r_het.stats['valid_schema_count']}/64 | total={r_het.stats['docs_per_sec']:.2f} docs/s "
                f"decode={r_het.stats['decode_tok_s']:.0f} tok/s"
            )
    finally:
        eng.close()
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    paths = resolve_paths(args.home)
    kw: dict[str, Any] = {
        "home": args.home,
        "model_dir": getattr(args, "model_dir", None),
        "default_mode": "auto",
        "vocab_out": args.vocab_out,
        "ane_variant": args.ane_variant,
        "ane_ring_variant": _resolve_cli_ane_ring_variant(args),
        "lm_head_mode": getattr(args, "lm_head_mode", "q4"),
        "mlp_dtype": getattr(args, "mlp_dtype", "auto"),
        "kv_i8": _resolve_cli_kv_i8(args),
        "kv_sketch_k": (int(args.kv_sketch_k) if getattr(args, "kv_sketch_k", 0) else None),
        "kv_sketch_min_seq_len": getattr(args, "kv_sketch_min_len", None),
        "playbook_adapter": getattr(args, "playbook_adapter", None),
        "playbook_id": getattr(args, "playbook_id", None),
        "proud_basis": getattr(args, "proud_basis", None),
        "allow_english_vocab_prune": bool(getattr(args, "allow_english_vocab_prune", False)),
        "warmup": True,
        "warmup_ane": (not args.skip_ane),
    }
    _apply_prefix_disk_kwargs(args, kw)
    eng = FastGemma4Engine(**kw)
    try:
        sys_prompt, schema_str, base_prompts = _load_fixture_dataset(paths)
        print(
            f"home={paths.home} vocab={eng.model.vocab_size} param_gb={eng.model.param_gb:.2f}GB "
            f"ane_available={eng.ane_available} ane_variant={args.ane_variant}"
        )

        # Warmup compile shapes
        eng.generate_batch(
            base_prompts[:2],
            system_prompt=sys_prompt,
            json_schema=schema_str,
            max_tokens=args.max_tokens,
            mode="gpu",
            speculative=True,
        )

        # Track A: GPU-only Batched (B_gpu)
        b_gpu = args.batch_gpu
        p_gpu = [base_prompts[i % len(base_prompts)] for i in range(b_gpu)]
        res_gpu = eng.generate_batch(
            p_gpu,
            system_prompt=sys_prompt,
            json_schema=schema_str,
            max_tokens=args.max_tokens,
            mode="gpu",
            speculative=False,
            batch_size=b_gpu,
        )
        print(
            f"[GPUOnly B={b_gpu}] JSON={res_gpu.stats['valid_json_count']}/{b_gpu} "
            f"Strict={res_gpu.stats['valid_schema_count']}/{b_gpu} | "
            f"pre={res_gpu.stats['prefill_sec']:.2f}s | dec={res_gpu.stats['decode_sec']:.2f}s "
            f"({res_gpu.stats['decode_tok_s']:.0f} tok/s) | TOTAL={res_gpu.stats['elapsed_sec']:.2f}s -> "
            f"{res_gpu.stats['docs_per_sec']:.2f} docs/s | peak={res_gpu.stats['peak_gb']:.2f}GB"
        )

        # Track B: PromptLookup L_q=4 (B_spec)
        b_spec = args.batch_spec
        p_spec = [base_prompts[i % len(base_prompts)] for i in range(b_spec)]
        res_spec = eng.generate_batch(
            p_spec,
            system_prompt=sys_prompt,
            json_schema=schema_str,
            max_tokens=args.max_tokens,
            mode="gpu",
            speculative=True,
            batch_size=b_spec,
        )
        print(
            f"[PromptLookup B={b_spec}] JSON={res_spec.stats['valid_json_count']}/{b_spec} "
            f"Strict={res_spec.stats['valid_schema_count']}/{b_spec} | "
            f"pre={res_spec.stats['prefill_sec']:.2f}s | dec={res_spec.stats['decode_sec']:.2f}s "
            f"({res_spec.stats['decode_tok_s']:.0f} eff tok/s) | TOTAL={res_spec.stats['elapsed_sec']:.2f}s -> "
            f"{res_spec.stats['docs_per_sec']:.2f} docs/s | peak={res_spec.stats['peak_gb']:.2f}GB"
        )

        # Track C: Concurrent ANE+GPU Pipelined Waves (waves x B_wave)
        if not args.skip_ane and eng.ane_available:
            b_wave = args.batch_gpu
            n_tot = args.waves * b_wave
            p_het = [base_prompts[i % len(base_prompts)] for i in range(n_tot)]
            res_het = eng.generate_batch(
                p_het,
                system_prompt=sys_prompt,
                json_schema=schema_str,
                max_tokens=args.max_tokens,
                mode="hetero",
                speculative=False,
                batch_size=b_wave,
                use_ane_ring="auto",
            )
            print(
                f"[Concurrent ANE+GPU {args.waves}xB={b_wave}] JSON={res_het.stats['valid_json_count']}/{n_tot} "
                f"Strict={res_het.stats['valid_schema_count']}/{n_tot} | "
                f"pre+wait={res_het.stats['prefill_sec']:.2f}s | dec={res_het.stats['decode_sec']:.2f}s "
                f"({res_het.stats['decode_tok_s']:.0f} tok/s) | TOTAL={res_het.stats['elapsed_sec']:.2f}s -> "
                f"{res_het.stats['docs_per_sec']:.2f} docs/s | peak={res_het.stats['peak_gb']:.2f}GB"
            )
    finally:
        eng.close()
    return 0


def _add_json_layout_args(subparser: argparse.ArgumentParser) -> None:
    group = subparser.add_mutually_exclusive_group()
    group.add_argument("--compact-json", dest="whitespace_flexible", action="store_false", help="Generate minified JSON with no separator spaces")
    group.add_argument("--whitespace-flexible", dest="whitespace_flexible", action="store_true", help="Allow JSON whitespace between tokens")
    subparser.set_defaults(whitespace_flexible=None)


def _positive_int(raw: str) -> int:
    val = int(raw)
    if val <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {val}")
    return val


def _min_int(low: int):
    def _parse(raw: str) -> int:
        val = int(raw)
        if val < low:
            raise argparse.ArgumentTypeError(f"must be >= {low}, got {val}")
        return val

    return _parse


def _add_prefix_disk_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--prefix-disk-dir",
        default=None,
        help="Opt-in F_NOCACHE L2 SSD directory for persistent PrefixTree KV cache (default: off)",
    )
    subparser.add_argument(
        "--prefix-disk-budget-mb",
        type=_min_int(0),
        default=2048,
        help="Maximum L2 SSD prefix cache budget in MiB (default: 2048)",
    )
    subparser.add_argument(
        "--prefix-disk-min-tokens",
        type=_min_int(1024),
        default=2048,
        help="Minimum prefix tokens required before L2 SSD spill (>=1024, default: 2048)",
    )
    subparser.add_argument(
        "--prefix-disk-admission-min-hits",
        type=_min_int(2),
        default=2,
        help="Minimum sightings before unpinned L2 SSD write-wear admission (>=2, default: 2)",
    )
    subparser.add_argument(
        "--prefix-disk-pin-sessions",
        action="store_true",
        help="Pin session prefixes for 1st-turn L2 SSD persistence",
    )


def _add_model_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--vocab-out", type=_positive_int, help="Limit allowed output tokens, e.g. 150786 for the English-oriented profile (default: full 262,144 checkpoint vocabulary)")
    subparser.add_argument(
        "--allow-english-vocab-prune",
        action="store_true",
        help="Opt in to loading global vocab_remap_150786.npz when --vocab-out is omitted",
    )
    subparser.add_argument("--model-dir", default=None, help="Override local HuggingFace/fused checkpoint directory")
    kv_grp = subparser.add_mutually_exclusive_group()
    kv_grp.add_argument("--kv-i8", dest="kv_i8", action="store_true", help="Force INT8 rolling KV cache compression")
    kv_grp.add_argument("--no-kv-i8", dest="no_kv_i8", action="store_true", help="Disable INT8 rolling KV cache compression")
    subparser.set_defaults(kv_i8="auto")
    subparser.add_argument(
        "--kv-sketch-k",
        type=int,
        default=0,
        help="Opt-in Gemma-4 D=512 SketchKVCacheD512 global-layer shortlist budget (>=512; 0=off)",
    )
    subparser.add_argument(
        "--kv-sketch-min-len",
        type=int,
        default=None,
        help="Optional minimum sequence length before SketchKVCacheD512 shortlisting activates",
    )
    subparser.add_argument("--lm-head-mode", choices=("q4", "bf16_mpp"), default="q4")
    subparser.add_argument("--mlp-dtype", choices=("auto", "bfloat16", "quantized"), default="auto")
    subparser.add_argument(
        "--mtp-drafter",
        action="store_true",
        help="Opt-in Gemma-4 E2B MTP speculative drafter (google/gemma-4-E2B-it-assistant; strictly gated to B=1..4, T=0)",
    )
    subparser.add_argument(
        "--mtp-drafter-path",
        default=None,
        help="Opt-in local path or HF repo for the Gemma-4 E2B MTP drafter (strictly gated to B=1..4, T=0)",
    )
    subparser.add_argument(
        "--speculative-mode",
        choices=("auto", "cascade", "mtp", "suffix"),
        default="auto",
        help="B=1 dense speculative strategy: auto (composes SessionSuffixTree->MTP cascade on sessions), cascade, mtp, or suffix (fs-306e)",
    )
    subparser.add_argument(
        "--cascade-hysteresis-k0",
        type=_min_int(1),
        default=1,
        help="Consecutive suffix K==0 misses before routing to MTP in cascade mode (>=1, default: 1 for stateless Gemma-4 MTP)",
    )
    subparser.add_argument(
        "--playbook-adapter",
        default=None,
        help="Opt-in compiled scoped playbook adapter (.safetensors) with reversible batch merge (fs-6d0m, fs-bdfx)",
    )
    subparser.add_argument(
        "--playbook-id",
        default=None,
        help="Playbook ID for PlaybookAdapterRuntimeGate activation (hard-bypassed on mismatch or enable_thinking)",
    )
    subparser.add_argument(
        "--proud-basis",
        default=None,
        help="Opt-in proud_basis.npz anti-forgetting subspace adapter with reversible batch merge (fs-c3tf, fs-bdfx)",
    )
    subparser.add_argument(
        "--l5-dir",
        default=None,
        help="Opt-in L5 fused-g64 quantized weights directory (fs-4egx)",
    )
    subparser.add_argument(
        "--l5-backend",
        choices=("auto", "nax", "simdgroup"),
        default="auto",
        help="L5 Metal kernel backend (default: auto)",
    )
    subparser.add_argument(
        "--xort-dir",
        default=None,
        help="Opt-in 2.25 bpw XOR-Trellis quantized weights directory (fs-9srx)",
    )
    _add_prefix_disk_args(subparser)


def _cmd_multi_question(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    try:
        doc_txt = Path(args.document_file).read_text(encoding="utf-8") if args.document_file else args.document
        sys_txt = Path(args.system_file).read_text(encoding="utf-8") if getattr(args, "system_file", None) else args.system
        res = eng.score_multi_question(
            doc_txt,
            list(args.questions),
            system_prompt=sys_txt,
            return_logits=True,
        )
        logits = res["logits"]
        top_ids = []
        if logits is not None:
            import numpy as np

            top_ids = [int(x) for x in np.argmax(np.asarray(logits), axis=-1).tolist()]
        print(
            json.dumps(
                {
                    "num_questions": res["num_questions"],
                    "state_len": res["state_len"],
                    "total_len": res["total_len"],
                    "top_token_ids": top_ids,
                },
                indent=2,
            )
        )
    finally:
        eng.close()
    return 0


def _cmd_pack_lattice(args: argparse.Namespace) -> int:
    import numpy as np

    eng = _make_engine(args)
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
            print(json.dumps({"format": "e8", "root": str(man.root), "bits": man.bits, "compand_mode": man.compand_mode, "layers": len(man.layer_files)}, indent=2))
        elif args.format == "xort":
            from fast_shared.xort_io import save_xort_model_dir

            man = save_xort_model_dir(eng.model, out_dir, h_diag_map=h_diag_map)
            print(json.dumps({"format": "xort", "root": str(man.root), "layers": len(man.layer_files)}, indent=2))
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
            print(
                json.dumps(
                    {
                        "format": "l5",
                        "codec": getattr(man, "codec", str(args.l5_codec)),
                        "root": str(man.root),
                        "box_bits": man.box_bits,
                        "dual_grid": man.dual_grid,
                        "layers": len(man.layer_files),
                    },
                    indent=2,
                )
            )
    finally:
        eng.close()
    return 0


_DEFAULT_CLEAN_REPLAY_ANCHORS: tuple[dict[str, str], ...] = (
    {"prompt": "What is the capital of France?", "answer": "The capital of France is Paris."},
    {
        "prompt": "Summarize photosynthesis in one sentence.",
        "answer": "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen in plants.",
    },
    {"prompt": "What is 17 multiplied by 6?", "answer": "17 multiplied by 6 is 102."},
    {"prompt": "Name the largest planet in the solar system.", "answer": "Jupiter is the largest planet in the solar system."},
    {"prompt": "What chemical element has the symbol O?", "answer": "Oxygen has the chemical symbol O."},
    {"prompt": "Who wrote Romeo and Juliet?", "answer": "William Shakespeare wrote Romeo and Juliet."},
    {"prompt": "In what year did the Apollo 11 Moon landing occur?", "answer": "The Apollo 11 Moon landing occurred in 1969."},
    {"prompt": "What does HTTP stand for in web networking?", "answer": "HTTP stands for Hypertext Transfer Protocol."},
)


_DEFAULT_M4_GPU_LOCK_PATH = "/tmp/m4_gpu_validation.lock"
_DEFAULT_M5_GPU_LOCK_PATH = "/tmp/m5_gpu_validation.lock"


def _resolve_default_gpu_lock_path() -> str:
    held_path = os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH", "").strip()
    if held_path:
        return held_path
    try:
        from fast_shared.hw_check import probe_host_hardware

        hw = probe_host_hardware()
        if isinstance(hw, Mapping):
            chip = str(hw.get("chip_family") or hw.get("chip") or "").strip()
            brand = str(hw.get("brand") or "").strip()
            if chip.upper().startswith("M5") or "APPLE M5" in brand.upper():
                return _DEFAULT_M5_GPU_LOCK_PATH
    except Exception:
        pass
    return _DEFAULT_M4_GPU_LOCK_PATH


@contextmanager
def acquire_hw_lock(label: str) -> Iterator[None]:
    """Serialize Apple Silicon GPU/ANE work via `locked_swap_window` (chip-aware & re-entrancy safe)."""
    if (
        os.environ.get("FAST_SILICON_CPU_ONLY") == "1"
        or os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
    ):
        yield
        return

    from fast_shared.bench import is_gpu_lock_inherited, locked_swap_window

    lock_path = _resolve_default_gpu_lock_path()
    if is_gpu_lock_inherited(lock_path):
        yield
        return

    is_m4_lock = os.path.realpath(lock_path) == os.path.realpath(_DEFAULT_M4_GPU_LOCK_PATH)
    with locked_swap_window(lock_path, label=label):
        prev_held = os.environ.get("FAST_SILICON_GPU_LOCK_HELD")
        prev_path = os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH")
        prev_m4 = os.environ.get("M4_GPU_LOCK_HELD")
        os.environ["FAST_SILICON_GPU_LOCK_HELD"] = "1"
        os.environ["FAST_SILICON_GPU_LOCK_HELD_PATH"] = lock_path
        if is_m4_lock:
            os.environ["M4_GPU_LOCK_HELD"] = "1"
        try:
            yield
        finally:
            if prev_held is None:
                os.environ.pop("FAST_SILICON_GPU_LOCK_HELD", None)
            else:
                os.environ["FAST_SILICON_GPU_LOCK_HELD"] = prev_held
            if prev_path is None:
                os.environ.pop("FAST_SILICON_GPU_LOCK_HELD_PATH", None)
            else:
                os.environ["FAST_SILICON_GPU_LOCK_HELD_PATH"] = prev_path
            if is_m4_lock:
                if prev_m4 is None:
                    os.environ.pop("M4_GPU_LOCK_HELD", None)
                else:
                    os.environ["M4_GPU_LOCK_HELD"] = prev_m4


def _load_jsonl_rows(path: str | Path, *, label: str) -> list[dict[str, Any]]:
    src = Path(path).expanduser()
    raw_lines = src.read_text(encoding="utf-8").splitlines()
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(raw_lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if not isinstance(parsed, Mapping):
            raise ValueError(f"{label} line {line_no} must be a JSON object")
        rows.append(dict(parsed))
    if not rows:
        raise ValueError(f"{label} is empty: {src}")
    return rows


def _parse_token_id_list(val: Any, *, field_name: str, ctx: str) -> list[int]:
    if not isinstance(val, list) or not val:
        raise ValueError(f"{ctx} {field_name} must be a non-empty list of integer token IDs")
    out: list[int] = []
    for tok in val:
        if isinstance(tok, bool) or not isinstance(tok, int):
            raise ValueError(f"{ctx} {field_name} must contain integer token IDs (got {type(tok).__name__})")
        out.append(tok)
    return out


def _parse_int_len(val: Any, *, field_name: str, ctx: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{ctx} {field_name} must be an integer (got {type(val).__name__})")
    return val


def _encode_playbook_prompt(
    tokenizer: Any,
    prompt_val: Any,
    system_val: Any = None,
    *,
    field_name: str = "prompt",
    ctx: str = "",
) -> list[int]:
    prefix = f"{ctx} " if ctx else ""
    if isinstance(prompt_val, list):
        if not prompt_val or not all(isinstance(m, Mapping) for m in prompt_val):
            raise ValueError(f"{prefix}{field_name} list must be non-empty chat message objects")
        messages = [dict(m) for m in prompt_val]
    elif isinstance(prompt_val, str):
        messages = []
        if system_val is not None:
            if not isinstance(system_val, str):
                raise ValueError(f"{prefix}system must be a string (got {type(system_val).__name__})")
            if system_val:
                messages.append({"role": "system", "content": system_val})
        messages.append({"role": "user", "content": prompt_val})
    else:
        raise ValueError(
            f"{prefix}{field_name} must be a string or list of chat message objects (got {type(prompt_val).__name__})"
        )
    return [int(t) for t in tokenizer.encode_chat(messages, add_generation_prompt=True, enable_thinking=False)]


def _prepare_playbook_records(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any | None,
    *,
    label: str,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for idx, rec in enumerate(rows):
        ctx = f"{label}[{idx}]"
        s_full_raw = rec.get("s_full")
        s_plen_raw = rec.get("s_plen")
        if s_full_raw is not None or s_plen_raw is not None:
            if s_full_raw is None or s_plen_raw is None:
                raise ValueError(f"{ctx} must provide both s_full and s_plen together")
            s_full = _parse_token_id_list(s_full_raw, field_name="s_full", ctx=ctx)
            s_plen = _parse_int_len(s_plen_raw, field_name="s_plen", ctx=ctx)
            if s_plen <= 0 or len(s_full) <= s_plen:
                raise ValueError(
                    f"{ctx} invalid pre-tokenized span: len(s_full)={len(s_full)}, s_plen={s_plen}"
                )
            item: dict[str, Any] = {"s_full": s_full, "s_plen": s_plen}
            t_full_raw = rec.get("t_full")
            t_plen_raw = rec.get("t_plen")
            if t_full_raw is not None or t_plen_raw is not None:
                if t_full_raw is None or t_plen_raw is None:
                    raise ValueError(f"{ctx} must provide both t_full and t_plen together")
                t_full = _parse_token_id_list(t_full_raw, field_name="t_full", ctx=ctx)
                t_plen = _parse_int_len(t_plen_raw, field_name="t_plen", ctx=ctx)
                if t_plen <= 0 or len(t_full) <= t_plen:
                    raise ValueError(
                        f"{ctx} invalid teacher pre-tokenized span: len(t_full)={len(t_full)}, t_plen={t_plen}"
                    )
                if t_full[t_plen:] != s_full[s_plen:]:
                    raise ValueError(
                        f"{ctx} teacher answer tokens (len={len(t_full) - t_plen}) must match "
                        f"student answer tokens (len={len(s_full) - s_plen}) exactly"
                    )
                item["t_full"] = t_full
                item["t_plen"] = t_plen
            for opt_key in ("topk_ids", "topk_probs", "tok_kl_w", "tok_ce_w"):
                if rec.get(opt_key) is not None:
                    item[opt_key] = rec[opt_key]
            prepared.append(item)
            continue

        prompt_raw = rec.get("prompt")
        answer_raw = rec.get("answer")
        if prompt_raw is not None or answer_raw is not None:
            if prompt_raw is None or answer_raw is None:
                raise ValueError(f"{ctx} must provide both prompt and answer together")
            if not isinstance(answer_raw, str):
                raise ValueError(f"{ctx} answer must be a string (got {type(answer_raw).__name__})")
            if tokenizer is None:
                raise ValueError(f"{ctx} requires a tokenizer to encode {{prompt, answer}} records")
            s_prompt_ids = _encode_playbook_prompt(
                tokenizer, prompt_raw, rec.get("system"), field_name="prompt", ctx=ctx
            )
            ans_ids = [int(t) for t in tokenizer.encode(answer_raw, add_special_tokens=False)]
            if not s_prompt_ids or not ans_ids:
                raise ValueError(
                    f"{ctx} tokenized to empty prompt ({len(s_prompt_ids)}) or answer ({len(ans_ids)})"
                )
            item = {"s_full": s_prompt_ids + ans_ids, "s_plen": len(s_prompt_ids)}
            teacher_prompt_raw = rec.get("teacher_prompt")
            if teacher_prompt_raw is not None:
                t_sys = rec.get("teacher_system")
                if t_sys is None:
                    t_sys = rec.get("system")
                t_prompt_ids = _encode_playbook_prompt(
                    tokenizer,
                    teacher_prompt_raw,
                    t_sys,
                    field_name="teacher_prompt",
                    ctx=ctx,
                )
                if not t_prompt_ids:
                    raise ValueError(f"{ctx} tokenized to empty teacher_prompt")
                item["t_full"] = t_prompt_ids + ans_ids
                item["t_plen"] = len(t_prompt_ids)
            prepared.append(item)
            continue

        raise ValueError(
            f"{ctx} must contain either {{s_full, s_plen}} or {{prompt, answer}}"
        )
    return prepared


def _cmd_compile_playbook(args: argparse.Namespace) -> int:
    lr = float(args.lr)
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"--lr must be positive and finite, got {args.lr}")

    raw_playbook = _load_jsonl_rows(args.playbook_file, label="playbook-file")
    raw_clean = (
        _load_jsonl_rows(args.clean_replay_file, label="clean-replay-file")
        if getattr(args, "clean_replay_file", None)
        else None
    )

    lock_ctx = nullcontext() if getattr(args, "no_gpu_lock", False) else acquire_hw_lock("gemma4_compile_playbook")
    with lock_ctx:
        from .model import FastGemma4Model
        from .playbook_compiler import PlaybookCompileConfig, compile_playbook_adapter
        from .tokenizer import FastGemma4Tokenizer

        paths = resolve_paths(args.home)
        model = FastGemma4Model(paths=paths, model_dir=args.model_dir)

        needs_tok = any(
            r.get("s_full") is None or r.get("s_plen") is None for r in raw_playbook
        ) or (
            raw_clean is not None
            and any(r.get("s_full") is None or r.get("s_plen") is None for r in raw_clean)
        )
        tok_path = getattr(model, "tokenizer_json", None) or None
        if tok_path is None and args.model_dir:
            cand = Path(args.model_dir).expanduser() / "tokenizer.json"
            if cand.is_file():
                tok_path = cand
        if tok_path is None:
            cand = paths.tokenizer_dir / "tokenizer.json"
            if cand.is_file():
                tok_path = cand

        tokenizer: Any | None = None
        if needs_tok or raw_clean is None:
            if tok_path is None:
                if raw_clean is None:
                    raise FileNotFoundError(
                        "Cannot compile playbook without --clean-replay-file when tokenizer.json is "
                        "unavailable to tokenize default clean replay anchors; pass --clean-replay-file "
                        "or provide a model checkpoint with tokenizer.json."
                    )
                raise FileNotFoundError("Could not locate tokenizer.json required to tokenize playbook records")
            tokenizer = FastGemma4Tokenizer(tok_path)

        pb_records = _prepare_playbook_records(raw_playbook, tokenizer, label="playbook-file")
        if raw_clean is not None:
            clean_records = _prepare_playbook_records(raw_clean, tokenizer, label="clean-replay-file")
        else:
            assert tokenizer is not None
            clean_records = _prepare_playbook_records(
                _DEFAULT_CLEAN_REPLAY_ANCHORS, tokenizer, label="default-clean-replay"
            )

        out_dir = Path(args.output_dir).expanduser().resolve()
        cfg = PlaybookCompileConfig(
            playbook_id=str(args.playbook_id),
            rank=int(args.rank),
            epochs=int(args.epochs),
            lr=lr,
            min_lr=min(1.5e-5, lr),
        )
        res = compile_playbook_adapter(
            model,
            playbook_records=pb_records,
            clean_replay_records=clean_records,
            config=cfg,
            output_dir=out_dir,
        )
        summary = {
            "playbook_id": res.config.playbook_id,
            "adapter_path": str(res.adapter_path) if res.adapter_path is not None else None,
            "meta_path": str(res.adapter_path.with_suffix(".meta.json")) if res.adapter_path is not None else None,
            "n_playbook_records": len(pb_records),
            "n_clean_replay_records": len(clean_records),
            "rank": int(res.config.rank),
            "epochs": int(res.config.epochs),
            "lr": float(res.config.lr),
            "metrics": res.metrics,
        }
        print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gemma4", description="Apple Silicon (M4 / M5+) fast-gemma4 CLI (E2B / E4B)")
    p.add_argument("--home", default=None, help="Override FAST_GEMMA4_HOME directory")
    sub = p.add_subparsers(dest="cmd", required=True)

    sw = sub.add_parser("setup-weights", help="Stage tokenizer + prebuilt vocab remap/Early14 ANE (or build from source with --from-source)")
    sw.add_argument("--model-dir", default=None)
    sw.add_argument("--local-files-only", action="store_true")
    sw.add_argument("--skip-early14", action="store_true")
    sw.add_argument("--from-source", action="store_true", help="Build vocab remap + export Early14 weights locally instead of pulling prebuilt HF artifacts")
    sw.set_defaults(func=_cmd_setup_weights)

    sa = sub.add_parser("setup-ane", help="Download prebuilt CoreML ANE Early14 prefix bundles (or compile with --from-source)")
    sa.add_argument("--model-dir", default=None)
    sa.add_argument("--variant", choices=("both", "fp16", "w8"), default="both")
    sa.add_argument("--local-files-only", action="store_true")
    sa.add_argument("--from-source", action="store_true", help="Compile Core ML ANE bundles locally via build_ane_models.py")
    sa.set_defaults(func=_cmd_setup_ane)

    gn = sub.add_parser("generate", help="Generate structured JSON or text from a single prompt")
    _add_model_args(gn)
    gn.add_argument("prompt", nargs="?", default="Summarize this item as JSON.")
    gn.add_argument("--system", default=None)
    gn.add_argument("--system-file", default=None)
    gn.add_argument("--messages-json", default=None)
    gn.add_argument("--image", action="append", default=None, help="Attach image file path (repeatable)")
    gn.add_argument("--transcript", default=None, help="Optional OCR transcript text or file path for joint image+transcript KIE (fs-nglf)")
    gn.add_argument("--max-soft-tokens", type=_positive_int, default=280, help="Soft vision token budget per image (default: 280 per Row 125/129)")
    gn.add_argument("--schema", default=None, help="Path to JSON Schema file")
    gn.add_argument("--max-tokens", type=int, default=512)
    gn.add_argument("--temperature", type=float, default=0.0)
    gn.add_argument("--mode", choices=("auto", "gpu", "hetero"), default="auto")
    gn.add_argument("--ane-variant", choices=("auto", "fp16", "w8"), default="fp16", action=_ExplicitSetAction)
    gn.add_argument("--speculative", action="store_true")
    gn.add_argument("--no-speculative", action="store_true")
    gn.add_argument(
        "--session-id",
        default=None,
        help="Optional session ID for bounded-LRU SessionSuffixTree reuse & auto Suffix->MTP cascade",
    )
    gn.add_argument("--enable-thinking", action="store_true", help="Enable Gemma-4 <|channel>thought reasoning output")
    gn.add_argument("--thinking-budget-tokens", type=int, default=None, help="Two-pass Pass-1 thinking token budget")
    gn.add_argument("--answer-max-tokens", type=int, default=None, help="Pass-2 post-channel answer token cap")
    _add_json_layout_args(gn)
    gn.add_argument(
        "--json-max-whitespace",
        type=int,
        default=32,
        help="Max consecutive whitespace chars between JSON tokens when flexible JSON is active (default: 32; 0 disables)",
    )
    gn.add_argument("--no-warmup", action="store_true")
    gn.add_argument("--json", action="store_true")
    gn.add_argument("--self-consistency-samples", type=int, default=1, help="Test-time self-consistency majority-vote sample count (>1 enables voting, fs-3mre)")
    gn.add_argument("--self-consistency-adaptive", action="store_true", help="Enable adaptive 2->k escalation in self-consistency voting")
    gn.set_defaults(func=_cmd_generate)

    mq = sub.add_parser("multi-question", help="Single-pass block-isolated multi-question scoring over one shared document (fs-lscu)")
    _add_model_args(mq)
    mq.add_argument("--document", default="", help="Document text to score questions against")
    mq.add_argument("--document-file", default=None, help="Path to document text file")
    mq.add_argument("--system", default=None)
    mq.add_argument("--system-file", default=None)
    mq.add_argument("--question", dest="questions", action="append", required=True, help="Question branch to score (repeatable)")
    mq.add_argument("--mode", choices=("auto", "gpu", "hetero"), default="gpu")
    mq.add_argument("--no-warmup", action="store_true")
    mq.set_defaults(func=_cmd_multi_question)

    ex = sub.add_parser("extract", help="Batch-extract structured JSON from JSON/JSONL file into JSONL")
    _add_model_args(ex)
    ex.add_argument("input")
    ex.add_argument("output")
    ex.add_argument(
        "--system",
        default="Extract structured metadata as one JSON object matching the schema. Output raw JSON only.",
    )
    ex.add_argument("--system-file", default=None)
    ex.add_argument("--schema", default=None)
    ex.add_argument("--text-key", default="text")
    ex.add_argument(
        "--image-key",
        default=None,
        help="Optional JSON/JSONL key containing image path(s), list of paths, or data:image/...;base64,... URI(s)",
    )
    ex.add_argument(
        "--max-soft-tokens",
        type=_positive_int,
        default=280,
        help="Soft vision token budget per image when --image-key is used (default: 280 per Row 125/129)",
    )
    ex.add_argument("--batch-size", type=int, default=128)
    ex.add_argument("--max-tokens", type=int, default=512)
    ex.add_argument("--temperature", type=float, default=0.0)
    ex.add_argument("--mode", choices=("auto", "gpu", "hetero"), default="auto")
    ex.add_argument("--ane-variant", choices=("auto", "fp16", "w8"), default="fp16", action=_ExplicitSetAction)
    ex.add_argument("--speculative", action="store_true")
    ex.add_argument("--no-speculative", action="store_true")
    _add_json_layout_args(ex)
    ex.add_argument("--no-warmup", action="store_true")
    ex.set_defaults(func=_cmd_extract)

    pq_p = sub.add_parser("parquet", help="Stream-extract structured JSON from Parquet file, directory, or glob")
    _add_model_args(pq_p)
    pq_p.add_argument("input")
    pq_p.add_argument("output")
    pq_p.add_argument(
        "--system",
        default="Extract structured metadata as one JSON object matching the schema. Output raw JSON only.",
    )
    pq_p.add_argument("--system-file", default=None)
    pq_p.add_argument("--schema", default=None)
    pq_p.add_argument("--text-col", default=None)
    pq_p.add_argument(
        "--image-col",
        default=None,
        help="Optional Parquet column containing image path strings, PNG/JPEG bytes, or HF image structs",
    )
    pq_p.add_argument(
        "--max-soft-tokens",
        type=_positive_int,
        default=280,
        help="Soft vision token budget per image when --image-col is used (default: 280 per Row 125/129)",
    )
    pq_p.add_argument("--keep-cols", default=None)
    pq_p.add_argument("--drop-text-col", action="store_true")
    pq_p.add_argument("--batch-rows", type=int, default=128)
    pq_p.add_argument("--shard-rows", type=int, default=4096)
    pq_p.add_argument("--max-tokens", type=int, default=512)
    pq_p.add_argument("--max-chars", type=int, default=8000)
    pq_p.add_argument("--max-pages", type=int, default=0, help="If >0, slice each doc to its first N pages via page_offsets")
    pq_p.add_argument("--temperature", type=float, default=0.0)
    pq_p.add_argument("--mode", choices=("auto", "gpu", "hetero"), default="auto")
    pq_p.add_argument("--ane-variant", choices=("auto", "fp16", "w8"), default="fp16", action=_ExplicitSetAction)
    pq_p.add_argument("--speculative", action="store_true")
    pq_p.add_argument("--no-speculative", action="store_true")
    _add_json_layout_args(pq_p)
    pq_p.add_argument("--filter-ocr", action="store_true")
    pq_p.add_argument("--ocr-pages-only", action="store_true")
    pq_p.add_argument("--resume", action="store_true")
    pq_p.add_argument("--no-warmup", action="store_true")
    pq_p.set_defaults(func=_cmd_parquet)

    sv = sub.add_parser("serve", help="Run OpenAI-compatible HTTP server (/v1/chat/completions, /v1/completions)")
    _add_model_args(sv)
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8080)
    sv.add_argument("--model-name", default=None)
    sv.add_argument("--coalesce-ms", type=float, default=0.0, help="Concurrent chat batch coalesce wait in ms (default: 0)")
    sv.add_argument("--max-batch", type=int, default=128, help="Max coalesced concurrent chat batch size (default: 128)")
    sv.add_argument(
        "--max-soft-tokens",
        type=_positive_int,
        default=280,
        help="Default soft vision token budget per image for multimodal /v1/chat/completions (default: 280 per Row 125/129)",
    )
    sv.add_argument(
        "--allow-local-image-files",
        action="store_true",
        help="Opt in to loading local image paths in OpenAI image_url (disabled by default; combine with --allowed-image-root)",
    )
    sv.add_argument(
        "--allowed-image-root",
        action="append",
        default=None,
        help="Allowed root directory confining local image_url paths when local files are enabled (repeatable)",
    )
    sv.add_argument(
        "--max-body-bytes",
        type=_positive_int,
        default=None,
        help="Override max HTTP JSON request body size in bytes (default: 16 MiB)",
    )
    sv.add_argument("--mode", choices=("auto", "gpu", "hetero"), default="auto")
    sv.add_argument("--ane-variant", choices=("auto", "fp16", "w8"), default="fp16", action=_ExplicitSetAction)
    sv.add_argument("--no-warmup", action="store_true")
    sv.add_argument(
        "--idle-unload-sec",
        type=float,
        default=None,
        help="Run engine in an isolated worker subprocess and auto-unload after N idle seconds (reclaims ~98.8%% UMA RAM; multimodal /v1/chat/completions requires a resident engine and fails closed with HTTP 400)",
    )
    sv.add_argument(
        "--rolling-sse",
        action="store_true",
        help="Enable continuous-batching rolling SSE dispatcher with SALT admission control (HTTP 429 Retry-After)",
    )
    sv.set_defaults(func=_cmd_serve)

    vf = sub.add_parser("verify", help="Verify native ANE, JSON schema, PromptLookup exactness, and Hetero parity")
    _add_model_args(vf)
    vf.set_defaults(func=_cmd_verify)

    bn = sub.add_parser("bench", help="Benchmark GPUOnly vs PromptLookup vs Concurrent ANE+GPU end-to-end")
    _add_model_args(bn)
    bn.add_argument("--batch-gpu", type=int, default=128)
    bn.add_argument("--batch-spec", type=int, default=32)
    bn.add_argument("--waves", type=int, default=2)
    bn.add_argument("--max-tokens", type=int, default=512)
    bn.add_argument("--ane-variant", choices=("auto", "fp16", "w8"), default="fp16", action=_ExplicitSetAction)
    bn.add_argument("--skip-ane", action="store_true")
    bn.set_defaults(func=_cmd_bench)

    pl = sub.add_parser("pack-lattice", help="Pack Gemma-4 layers into L5-R4/R5, E8-2b/3b, or XOR-Trellis safetensors")
    _add_model_args(pl)
    pl.add_argument("--format", choices=("l5", "e8", "xort"), default="l5")
    pl.add_argument(
        "--l5-codec",
        choices=("l5_box_g64", "l5_d8_g128_4bpw", "l5_d8_g128_3bpw"),
        default="l5_box_g64",
        help="L5 lattice codec (l5_box_g64 default, l5_d8_g128_4bpw 4.0bpw D_8, l5_d8_g128_3bpw 3.0bpw D_8)",
    )
    pl.add_argument("--output", required=True, help="Output directory for packed weights + manifest")
    pl.add_argument("--box-bits", type=int, choices=(3, 4, 5), default=4)
    pl.add_argument("--e8-bits", type=int, choices=(2, 3), default=2)
    pl.add_argument("--compand-mode", choices=("auto", "wc1_c", "none"), default="auto")
    pl.add_argument("--input-transform", choices=("fwht64", "fwht128", "rht4096", "none"), default="fwht64")
    pl.add_argument(
        "--dual-grid",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable L5 dual-grid companding (default: enabled for R4/R5, disabled for R3; pass --no-dual-grid to disable)",
    )
    pl.add_argument("--h-diag-npz", default=None)
    pl.add_argument("--adaptive-fwht-gate", action="store_true")
    pl.add_argument("--use-esg", action="store_true")
    pl.set_defaults(func=_cmd_pack_lattice)

    cp = sub.add_parser(
        "compile-playbook",
        help="Compile a domain playbook JSONL into a scoped KV-shared nullspace-projected LoRA adapter (fs-6d0m)",
    )
    cp.add_argument(
        "--playbook-file",
        required=True,
        help="JSONL of {s_full, s_plen, t_full?, t_plen?} or {prompt, answer, teacher_prompt?} records",
    )
    cp.add_argument(
        "--clean-replay-file",
        default=None,
        help="Optional JSONL of clean general-domain replay records for P_perp nullspace & KL replay",
    )
    cp.add_argument("--output-dir", required=True, help="Output directory for playbook_<id>.safetensors + .meta.json")
    cp.add_argument("--playbook-id", default="default", help="Playbook identifier for runtime gate routing (default: default)")
    cp.add_argument("--model-dir", default=None, help="Override local HuggingFace/fused checkpoint directory")
    cp.add_argument("--rank", type=_positive_int, default=16, help="LoRA rank (default: 16)")
    cp.add_argument("--epochs", type=_positive_int, default=2, help="Distillation epochs (default: 2)")
    cp.add_argument("--lr", type=float, default=1.5e-4, help="Peak AdamW learning rate (default: 1.5e-4)")
    cp.add_argument("--no-gpu-lock", action="store_true", help="Skip acquiring the exclusive GPU hardware lock")
    cp.set_defaults(func=_cmd_compile_playbook)

    return p


def main(argv: list[str] | None = None) -> int:
    from fast_shared.hw_check import warn_if_untested_hardware

    parser = build_parser()
    args = parser.parse_args(argv)
    warn_if_untested_hardware()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
