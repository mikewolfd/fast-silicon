"""Hardware-limit Apple Silicon Gemma-4 E2B inference engine."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ALLOWED_2D_MASK_LAYER_TYPES": (".block_isolated", "ALLOWED_2D_MASK_LAYER_TYPES"),
    "AnePrefixRunner": (".ane_pipeline", "AnePrefixRunner"),
    "AnePrefixWorker": (".ane_pipeline", "AnePrefixWorker"),
    "BLOCK_ISOLATED_MASK_NEG_VAL": (".block_isolated", "BLOCK_ISOLATED_MASK_NEG_VAL"),
    "BlockIsolatedLayout": (".block_isolated", "BlockIsolatedLayout"),
    "DEFAULT_BLOCK_ISOLATED_BRANCH_ALIGN": (".block_isolated", "DEFAULT_BLOCK_ISOLATED_BRANCH_ALIGN"),
    "DEFAULT_HF_REPO": (".paths", "DEFAULT_HF_REPO"),
    "DEFAULT_KV_SHARED_TARGET_KEYS": (".playbook_compiler", "DEFAULT_KV_SHARED_TARGET_KEYS"),
    "DEFAULT_MAX_WHITESPACE_RUN": (".grammar", "DEFAULT_MAX_WHITESPACE_RUN"),
    "DEFAULT_MTP_DRAFTER_REPO": (".mtp_drafter", "DEFAULT_MTP_DRAFTER_REPO"),
    "DEFAULT_MTP_TOP_K": (".mtp_drafter", "DEFAULT_MTP_TOP_K"),
    "DEFAULT_QAT_MTP_DRAFTER_REPO": (".mtp_drafter", "DEFAULT_QAT_MTP_DRAFTER_REPO"),
    "FastGemma4Engine": (".engine", "FastGemma4Engine"),
    "FastGemma4Model": (".model", "FastGemma4Model"),
    "FastGemma4OpenAIAdapter": (".server", "FastGemma4OpenAIAdapter"),
    "FastGemma4Server": (".server", "FastGemma4Server"),
    "FastGemma4Tokenizer": (".tokenizer", "FastGemma4Tokenizer"),
    "GEMMA4_EOS_TOKEN_IDS": (".tokenizer", "GEMMA4_EOS_TOKEN_IDS"),
    "GateDecision": (".playbook_compiler", "GateDecision"),
    "Gemma4MtpDrafter": (".mtp_drafter", "Gemma4MtpDrafter"),
    "Gemma4Paths": (".paths", "Gemma4Paths"),
    "Gemma4RopeTable": (".block_isolated", "Gemma4RopeTable"),
    "GenerationBatchResult": (".engine", "GenerationBatchResult"),
    "GenerationItem": (".engine", "GenerationItem"),
    "GrammarHelper": (".grammar", "GrammarHelper"),
    "HYBRID_RECURRENT_LAYER_TYPES": (".block_isolated", "HYBRID_RECURRENT_LAYER_TYPES"),
    "JOINT_KIE_PREFIX": (".kie", "JOINT_KIE_PREFIX"),
    "MAX_BLOCK_ISOLATED_TOTAL_TOKENS": (".block_isolated", "MAX_BLOCK_ISOLATED_TOTAL_TOKENS"),
    "MAX_MTP_BATCH_SIZE": (".mtp_drafter", "MAX_MTP_BATCH_SIZE"),
    "NullspaceProjectorSpec": (".playbook_compiler", "NullspaceProjectorSpec"),
    "PackReport": (".packager", "PackReport"),
    "ParquetExtractSummary": (".pipeline", "ParquetExtractSummary"),
    "PlaybookAdapterBundle": (".playbook_compiler", "PlaybookAdapterBundle"),
    "PlaybookAdapterRuntimeGate": (".playbook_compiler", "PlaybookAdapterRuntimeGate"),
    "PlaybookCompileConfig": (".playbook_compiler", "PlaybookCompileConfig"),
    "PlaybookCompileResult": (".playbook_compiler", "PlaybookCompileResult"),
    "PlaybookLoRALinear": (".playbook_compiler", "PlaybookLoRALinear"),
    "StripReport": (".packager", "StripReport"),
    "UnsupportedHybridArchitectureError": (".block_isolated", "UnsupportedHybridArchitectureError"),
    "VocabRemapper": (".tokenizer", "VocabRemapper"),
    "WhitespaceGuard": (".grammar", "WhitespaceGuard"),
    "WhitespaceGuardedMatcher": (".grammar", "WhitespaceGuardedMatcher"),
    "WhitespaceProfile": (".grammar", "WhitespaceProfile"),
    "assert_supports_block_isolated_2d_mask": (".block_isolated", "assert_supports_block_isolated_2d_mask"),
    "build_block_isolated_layout": (".block_isolated", "build_block_isolated_layout"),
    "build_gemma4_rope_tables": (".block_isolated", "build_gemma4_rope_tables"),
    "build_joint_kie_prompt": (".kie", "build_joint_kie_prompt"),
    "clamp_lora_delta_rms": (".playbook_compiler", "clamp_lora_delta_rms"),
    "compile_playbook_adapter": (".playbook_compiler", "compile_playbook_adapter"),
    "compute_lora_delta_rms": (".playbook_compiler", "compute_lora_delta_rms"),
    "compute_module_nullspace_projector": (".playbook_compiler", "compute_module_nullspace_projector"),
    "extract_jsonl": (".pipeline", "extract_jsonl"),
    "extract_layer_types_from_config": (".block_isolated", "extract_layer_types_from_config"),
    "extract_parquet": (".pipeline", "extract_parquet"),
    "extract_teacher_topk_logits": (".playbook_compiler", "extract_teacher_topk_logits"),
    "format_gemma4_chat": (".tokenizer", "format_gemma4_chat"),
    "fused_kv_only_norm_rope_pos_ids": (".block_isolated", "fused_kv_only_norm_rope_pos_ids"),
    "fused_q_norm_rope_pos_ids": (".block_isolated", "fused_q_norm_rope_pos_ids"),
    "fused_qkv_norm_rope_pos_ids": (".block_isolated", "fused_qkv_norm_rope_pos_ids"),
    "inspect_safetensors_headers": (".packager", "inspect_safetensors_headers"),
    "load_playbook_runtime_gate": (".playbook_compiler", "load_playbook_runtime_gate"),
    "make_gemma4_handler": (".server", "make_gemma4_handler"),
    "pack_checkpoint_dir": (".packager", "pack_checkpoint_dir"),
    "prefill_block_isolated_gemma4": (".block_isolated", "prefill_block_isolated_gemma4"),
    "project_lora_a_nullspace": (".playbook_compiler", "project_lora_a_nullspace"),
    "recommended_mtp_draft_k": (".mtp_drafter", "recommended_mtp_draft_k"),
    "resolve_kv_shared_layer_range": (".playbook_compiler", "resolve_kv_shared_layer_range"),
    "resolve_paths": (".paths", "resolve_paths"),
    "select_mtp_drafter_repo": (".mtp_drafter", "select_mtp_drafter_repo"),
    "should_use_bf16_mpp_for_mlp": (".model", "should_use_bf16_mpp_for_mlp"),
    "should_use_mtp_drafter": (".mtp_drafter", "should_use_mtp_drafter"),
    "should_use_ple_mmap": (".model", "should_use_ple_mmap"),
    "singleton_quantized_linear": (".model", "singleton_quantized_linear"),
    "validate_model_or_config_for_2d_block_mask": (".block_isolated", "validate_model_or_config_for_2d_block_mask"),
    "verify_nullspace_leak": (".playbook_compiler", "verify_nullspace_leak"),
}

try:
    from .ane_pipeline import AnePrefixRunner, AnePrefixWorker
    from .engine import FastGemma4Engine, GenerationBatchResult, GenerationItem
    from .grammar import GrammarHelper
    from .model import (
        FastGemma4Model,
        should_use_bf16_mpp_for_mlp,
        should_use_ple_mmap,
        singleton_quantized_linear,
    )
    from .paths import DEFAULT_HF_REPO, Gemma4Paths, resolve_paths
    from .pipeline import ParquetExtractSummary, extract_jsonl, extract_parquet
    from .server import FastGemma4OpenAIAdapter, FastGemma4Server, make_gemma4_handler
    from .tokenizer import FastGemma4Tokenizer, GEMMA4_EOS_TOKEN_IDS, VocabRemapper, format_gemma4_chat
except ModuleNotFoundError:
    # Allow the stdlib-only module (`fast_gemma4.per_doc_grammar`) to import
    # where mlx is not installed (`/usr/bin/python3 -B -I -S`).
    pass


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALLOWED_2D_MASK_LAYER_TYPES",
    "AnePrefixRunner",
    "AnePrefixWorker",
    "BLOCK_ISOLATED_MASK_NEG_VAL",
    "BlockIsolatedLayout",
    "DEFAULT_BLOCK_ISOLATED_BRANCH_ALIGN",
    "DEFAULT_HF_REPO",
    "DEFAULT_KV_SHARED_TARGET_KEYS",
    "DEFAULT_MAX_WHITESPACE_RUN",
    "DEFAULT_MTP_DRAFTER_REPO",
    "DEFAULT_MTP_TOP_K",
    "DEFAULT_QAT_MTP_DRAFTER_REPO",
    "FastGemma4Engine",
    "FastGemma4Model",
    "FastGemma4OpenAIAdapter",
    "FastGemma4Server",
    "FastGemma4Tokenizer",
    "GEMMA4_EOS_TOKEN_IDS",
    "GateDecision",
    "Gemma4MtpDrafter",
    "Gemma4Paths",
    "Gemma4RopeTable",
    "GenerationBatchResult",
    "GenerationItem",
    "GrammarHelper",
    "HYBRID_RECURRENT_LAYER_TYPES",
    "JOINT_KIE_PREFIX",
    "MAX_BLOCK_ISOLATED_TOTAL_TOKENS",
    "MAX_MTP_BATCH_SIZE",
    "NullspaceProjectorSpec",
    "PackReport",
    "ParquetExtractSummary",
    "PlaybookAdapterBundle",
    "PlaybookAdapterRuntimeGate",
    "PlaybookCompileConfig",
    "PlaybookCompileResult",
    "PlaybookLoRALinear",
    "StripReport",
    "UnsupportedHybridArchitectureError",
    "VocabRemapper",
    "WhitespaceGuard",
    "WhitespaceGuardedMatcher",
    "WhitespaceProfile",
    "assert_supports_block_isolated_2d_mask",
    "build_block_isolated_layout",
    "build_gemma4_rope_tables",
    "build_joint_kie_prompt",
    "clamp_lora_delta_rms",
    "compile_playbook_adapter",
    "compute_lora_delta_rms",
    "compute_module_nullspace_projector",
    "extract_jsonl",
    "extract_layer_types_from_config",
    "extract_parquet",
    "extract_teacher_topk_logits",
    "format_gemma4_chat",
    "fused_kv_only_norm_rope_pos_ids",
    "fused_q_norm_rope_pos_ids",
    "fused_qkv_norm_rope_pos_ids",
    "inspect_safetensors_headers",
    "load_playbook_runtime_gate",
    "make_gemma4_handler",
    "pack_checkpoint_dir",
    "prefill_block_isolated_gemma4",
    "project_lora_a_nullspace",
    "recommended_mtp_draft_k",
    "resolve_kv_shared_layer_range",
    "resolve_paths",
    "select_mtp_drafter_repo",
    "should_use_bf16_mpp_for_mlp",
    "should_use_mtp_drafter",
    "should_use_ple_mmap",
    "singleton_quantized_linear",
    "validate_model_or_config_for_2d_block_mask",
    "verify_nullspace_leak",
]
