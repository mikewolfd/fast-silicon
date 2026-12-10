"""Native Qwen4 text inference. Tokenizer-only imports do not initialize MLX."""

from importlib import import_module

_EXPORTS = {
    "FastQwen4Engine": "engine",
    "GenerationItem": "engine",
    "Qwen4MemoryLimits": "engine",
    "ColdLMHead": "model",
    "DeltaSlotCache": "model",
    "DeltaSlotSnapshot": "model",
    "Qwen4Cache": "model",
    "Qwen4Config": "model",
    "Qwen4DecoderLayer": "model",
    "Qwen4GatedDeltaNet": "model",
    "Qwen4LanguageModel": "model",
    "Qwen4MTPModule": "model",
    "Qwen4SparseMoeBlock": "model",
    "RollingDeltaSlotCache": "model",
    "load_qwen4_model": "model",
    "Qwen4Tokenizer": "tokenizer",
    "PerDocGrammarHelper": "grammar",
    "Qwen4GrammarHelper": "grammar",
    "Qwen4VocabRemapper": "vocab",
    "ZipfianPackedPLECache": "ple",
    "should_use_ple_nocache": "ple",
    "QSASnapshot": "qsa",
    "FastQwen4RollingEngine": "rolling",
    "GenerationBatchResult": "rolling",
    "Qwen4B1State": "rolling",
    "continue_b1_state": "rolling",
    "MTPWeightsMissingError": "_checkpoint",
    "load_qwen4_mtp": "_checkpoint",
    "lm_head_argmax_rows": "_head",
    "MtpCircuitBreakerConfig": "mtp",
    "recommended_mtp_breaker_config": "mtp",
    "recommended_mtp_draft_k": "mtp",
    "can_use_single_submission_mtp": "mtp",
    "run_decode_mtp": "mtp",
    "ParquetExtractSummary": "pipeline",
    "extract_parquet": "pipeline",
    "extract_jsonl": "pipeline",
    "FastQwen4OpenAIAdapter": "server",
    "FastQwen4Server": "server",
    "make_qwen4_handler": "server",
    "ColdExpertLayerStore": "expert_offload",
    "ExpertOffloadPool": "expert_offload",
    "resolve_cold_expert_offload_ratio": "expert_offload",
    "QWEN4_OCR_PROMPT": "vision",
    "VisionWeightsMissingError": "vision",
    "load_qwen4_vision_tower": "vision",
    "qwen4_multimodal_prefill": "vision",
    "should_escalate_ocr_result": "vision",
    "escalate_flagged_ocr_pages": "vision",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value
