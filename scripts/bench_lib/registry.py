"""Canonical package and baseline registry for ``fast-silicon`` benchmark scripts (zero MLX imports)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PackageSpec:
    """Metadata for a native ``fast-*`` package or paired baseline target."""

    name: str
    category: int
    home_env_var: str
    description: str
    kind: str = "fast"


PACKAGE_SPECS: tuple[PackageSpec, ...] = (
    PackageSpec("fast-bge-small", 1, "FAST_BGE_SMALL_HOME", "33M BERT bi-encoder (Cat 1)", "fast"),
    PackageSpec("fast-embeddinggemma-2", 1, "FAST_EMBEDDINGGEMMA2_HOME", "308M MRL encoder <=2K (Cat 1)", "fast"),
    PackageSpec("fast-pplx", 1, "FAST_PPLX_HOME", "0.6B 32K contextual encoder (Cat 1)", "fast"),
    PackageSpec("fast-decision-models", 2, "FAST_DECISION_MODELS_HOME", "Laya-ANE & Kev-0.8B decisions (Cat 2)", "fast"),
    PackageSpec("fast-gemma4", 4, "FAST_GEMMA4_HOME", "Gemma-4 chat/IF/reasoning & structured JSON (Cat 3+4)", "fast"),
    PackageSpec("fast-qwen3", 4, "FAST_QWEN3_HOME", "Qwen3.5/3.6 hybrid GDN+GQA chat & structured JSON (Cat 3+4)", "fast"),
    PackageSpec(
        "fast-qwen4",
        4,
        "FAST_QWEN4_HOME",
        "Qwen4-35B-A3B hybrid GDN/QSA+MoE+PLE structured JSON, MTP & long-context (Cat 4)",
        "fast",
    ),
    PackageSpec("fast-gpt-oss", 4, "FAST_GPT_OSS_HOME", "GPT-OSS-20B chat/reasoning & structured JSON (Cat 3+4)", "fast"),
    PackageSpec("fast-ocr", 5, "FAST_OCR_HOME", "Apple Vision ANE + FastOvisOCREngine / NuExtract3 OCR (Cat 5)", "fast"),
)

PUBLIC_BASELINE_SPECS: tuple[PackageSpec, ...] = (
    PackageSpec("public-bge-small", 1, "FAST_BGE_SMALL_HOME", "Stock mlx-embeddings BGE-small 8-bit (Cat 1)", "public"),
    PackageSpec("public-embeddinggemma-2", 1, "FAST_EMBEDDINGGEMMA2_HOME", "Stock mlx-vlm EmbeddingGemma-2 8-bit (Cat 1)", "public"),
    PackageSpec("coreai-embeddinggemma-2", 1, "FAST_EMBEDDINGGEMMA2_HOME", "Apple CoreAI EmbeddingGemma-2 BF16 (Cat 1)", "coreai"),
    PackageSpec("public-pplx", 1, "FAST_PPLX_HOME", "Stock pplx-context-mlx zainmerchan FP16 (Cat 1)", "public"),
    PackageSpec("public-laya", 2, "FAST_DECISION_MODELS_HOME", "Stock mlx-embeddings Laya ModernBERT 8-bit (Cat 2)", "public"),
    PackageSpec("coreai-laya", 2, "FAST_DECISION_MODELS_HOME", "Apple CoreAI Laya Typed Decisions (Cat 2)", "coreai"),
    PackageSpec("public-kev-0.8b", 2, "FAST_DECISION_MODELS_HOME", "Stock mlx-lm Kev-0.8B 8-bit (Cat 2)", "public"),
    PackageSpec("public-gemma4", 4, "FAST_GEMMA4_HOME", "Stock mlx-vlm Gemma-4 E2B 4-bit (Cat 3+4)", "public"),
    PackageSpec("public-qwen3.5", 4, "FAST_QWEN3_HOME", "Stock mlx-lm Qwen3.5-4B OptiQ 4-bit (Cat 3+4)", "public"),
    PackageSpec("public-qwen4", 4, "FAST_QWEN4_HOME", "Stock mlx-vlm Qwen4-35B-A3B oQ4e-mtp (Cat 3+4)", "public"),
    PackageSpec("public-gpt-oss", 4, "FAST_GPT_OSS_HOME", "Stock mlx-lm GPT-OSS-20B MXFP4 (Cat 3+4)", "public"),
    PackageSpec("coreai-qwen3.5-4b", 4, "FAST_QWEN3_HOME", "Apple CoreAI Qwen3.5-4B 4bit/fp4_fp8 (Cat 3+4)", "coreai"),
    PackageSpec("coreai-gemma4", 4, "FAST_GEMMA4_HOME", "Apple CoreAI Gemma-4 E2B QAT (Cat 3+4)", "coreai"),
    PackageSpec("public-ovis-mlx-vlm", 5, "FAST_OCR_HOME", "Stock mlx-vlm OvisOCR2-8bit full-canvas AR (Cat 5)", "public"),
    PackageSpec("public-apple-vision", 5, "FAST_OCR_HOME", "Standalone Apple Vision ANE OCR (Cat 5)", "public"),
    PackageSpec("public-pypdfium2", 5, "FAST_OCR_HOME", "Native pypdfium2 PDF text extraction (Cat 5)", "public"),
    PackageSpec("public-glm-ocr-mlx-vlm", 5, "FAST_OCR_HOME", "Stock mlx-vlm GLM-OCR BF16 (Cat 5)", "public"),
    PackageSpec("public-lightonocr2-mlx-vlm", 5, "FAST_OCR_HOME", "Stock mlx-vlm LightOnOCR-2-1B BF16 (Cat 5)", "public"),
    PackageSpec("public-nuextract3-mlx-vlm", 5, "FAST_OCR_HOME", "Stock mlx-vlm NuExtract3 visual JSON KIE (Cat 5)", "public"),
    PackageSpec("public-deepseek-ocr2-mlx-vlm", 5, "FAST_OCR_HOME", "Stock mlx-vlm DeepSeek-OCR-2 4-bit (Cat 5)", "public"),
    PackageSpec("public-paddleocr-vl-mlx-vlm", 5, "FAST_OCR_HOME", "Stock mlx-vlm PaddleOCR-VL 8-bit (Cat 5)", "public"),
    PackageSpec("public-nemotron-parse-mlx-vlm", 5, "FAST_OCR_HOME", "Stock mlx-vlm NVIDIA Nemotron-Parse 8-bit (Cat 5)", "public"),
    PackageSpec("public-rapidocr", 5, "FAST_OCR_HOME", "RapidOCR PP-OCRv4/v5 ONNX CPU pipeline (Cat 5)", "public"),
    PackageSpec("public-tesseract", 5, "FAST_OCR_HOME", "Tesseract CLI CPU OCR baseline (Cat 5)", "public"),
    PackageSpec("public-docling", 5, "FAST_OCR_HOME", "IBM Docling DocumentConverter pipeline (Cat 5)", "public"),
    PackageSpec("public-marker", 5, "FAST_OCR_HOME", "Marker + Surya PDF/image Markdown pipeline (Cat 5)", "public"),
)

COREML_BASELINE_SPECS: tuple[PackageSpec, ...] = (
    PackageSpec("coreml-bge-small", 1, "FAST_BGE_SMALL_HOME", "Open HF CoreML FP16 BGE-small ANE (sidekickd, Cat 1)", "coreml"),
    PackageSpec(
        "coreml-embeddinggemma-2-fp16",
        1,
        "FAST_EMBEDDINGGEMMA2_HOME",
        "Open HF CoreML FP16 EmbeddingGemma-2 ANE + pack_256 (FluidInference, Cat 1)",
        "coreml",
    ),
    PackageSpec(
        "coreml-embeddinggemma-2-int8",
        1,
        "FAST_EMBEDDINGGEMMA2_HOME",
        "Open HF CoreML INT8 EmbeddingGemma-2 ANE + pack_256 (OpenInfinity, Cat 1)",
        "coreml",
    ),
    PackageSpec(
        "coreml-laya",
        2,
        "FAST_DECISION_MODELS_HOME",
        "Open HF CoreML ANE Laya-Typed-421M L192/L384/L512 (NMTZ, Cat 2)",
        "coreml",
    ),
    PackageSpec(
        "coreml-kev-0.8b",
        2,
        "FAST_DECISION_MODELS_HOME",
        "Open HF CoreML FP16 Kev-0.8B Fused+Row GPU (FluidInference, Cat 2)",
        "coreml",
    ),
)

VISION_BENCHMARK_SPECS: tuple[PackageSpec, ...] = (
    PackageSpec(
        "fast-gemma4-vision",
        5,
        "FAST_GEMMA4_HOME",
        "Gemma-4 lazy multimodal VLM OCR & visual JSON KIE (Cat 5)",
        "vision",
    ),
    PackageSpec(
        "fast-embeddinggemma-2-vision",
        5,
        "FAST_EMBEDDINGGEMMA2_HOME",
        "EmbeddingGemma-2 lazy cross-modal page-image retrieval (Cat 5)",
        "vision",
    ),
    PackageSpec(
        "fast-pplx-vision",
        5,
        "FAST_PPLX_HOME",
        "PPLX Qwen3.5-ViT multi-band MaxSim page-image retrieval (Cat 5)",
        "vision",
    ),
)

ALL_PACKAGE_SPECS: tuple[PackageSpec, ...] = (
    *PACKAGE_SPECS,
    *PUBLIC_BASELINE_SPECS,
    *COREML_BASELINE_SPECS,
    *VISION_BENCHMARK_SPECS,
)

SPEC_BY_NAME: dict[str, PackageSpec] = {spec.name: spec for spec in ALL_PACKAGE_SPECS}

OCR_FAMILY_PACKAGES: tuple[str, ...] = (
    "fast-ocr",
    "public-ovis-mlx-vlm",
    "public-glm-ocr-mlx-vlm",
    "public-lightonocr2-mlx-vlm",
    "public-deepseek-ocr2-mlx-vlm",
    "public-paddleocr-vl-mlx-vlm",
    "public-nemotron-parse-mlx-vlm",
    "public-nuextract3-mlx-vlm",
    "public-apple-vision",
    "public-rapidocr",
    "public-tesseract",
    "public-docling",
    "public-marker",
    "public-pypdfium2",
)

VISION_BENCHMARK_PACKAGES: tuple[str, ...] = tuple(spec.name for spec in VISION_BENCHMARK_SPECS)

# Canonical 1-to-1 mapping from each `fast-*` package to its fastest commonly available
# stock MLX-optimized non-harness HuggingFace baseline (excluding CoreAI/CoreML/CPU tools).
STOCK_MLX_FOR_FAST_PACKAGE: dict[str, tuple[str, ...]] = {
    "fast-bge-small": ("public-bge-small",),
    "fast-embeddinggemma-2": ("public-embeddinggemma-2",),
    "fast-pplx": ("public-pplx",),
    "fast-decision-models": ("public-laya", "public-kev-0.8b"),
    "fast-gemma4": ("public-gemma4",),
    "fast-qwen3": ("public-qwen3.5",),
    "fast-gpt-oss": ("public-gpt-oss",),
    "fast-qwen4": ("public-qwen4",),
    "fast-ocr": ("public-ovis-mlx-vlm",),
    "fast-gemma4-vision": ("public-ovis-mlx-vlm",),
}

# Tuple of (fast_pkg, optional_backend_filter, stock_mlx_pkg) for paired head-to-head comparisons.
STOCK_MLX_PAIR_FILTERS: tuple[tuple[str, str | None, str], ...] = (
    ("fast-bge-small", None, "public-bge-small"),
    ("fast-embeddinggemma-2", None, "public-embeddinggemma-2"),
    ("fast-pplx", None, "public-pplx"),
    ("fast-decision-models", "laya-ane", "public-laya"),
    ("fast-decision-models", "kev-0.8b", "public-kev-0.8b"),
    ("fast-gemma4", None, "public-gemma4"),
    ("fast-qwen3", None, "public-qwen3.5"),
    ("fast-gpt-oss", None, "public-gpt-oss"),
    ("fast-qwen4", None, "public-qwen4"),
    ("fast-ocr", None, "public-ovis-mlx-vlm"),
    ("fast-gemma4-vision", None, "public-ovis-mlx-vlm"),
)

# Full public + CoreAI + CoreML baseline expansion per `fast-*` package.
PUBLIC_FOR_FAST_PACKAGE: dict[str, tuple[str, ...]] = {
    "fast-bge-small": ("public-bge-small", "coreml-bge-small"),
    "fast-embeddinggemma-2": (
        "public-embeddinggemma-2",
        "coreai-embeddinggemma-2",
        "coreml-embeddinggemma-2-fp16",
        "coreml-embeddinggemma-2-int8",
    ),
    "fast-pplx": ("public-pplx",),
    "fast-decision-models": (
        "public-laya",
        "coreai-laya",
        "public-kev-0.8b",
        "coreml-laya",
        "coreml-kev-0.8b",
    ),
    "fast-gemma4": ("public-gemma4", "coreai-gemma4"),
    "fast-qwen3": ("public-qwen3.5", "coreai-qwen3.5-4b"),
    "fast-qwen4": ("public-qwen4",),
    "fast-gpt-oss": ("public-gpt-oss",),
    "fast-ocr": ("public-ovis-mlx-vlm", "public-apple-vision", "public-pypdfium2"),
    "fast-gemma4-vision": ("public-ovis-mlx-vlm", "public-apple-vision"),
}

LLM_PACKAGES: frozenset[str] = frozenset(
    {
        "fast-gemma4",
        "fast-qwen3",
        "fast-gpt-oss",
        "fast-qwen4",
        "public-gemma4",
        "public-qwen3.5",
        "public-gpt-oss",
        "public-qwen4",
    }
)

HEAVY_PACKAGES: frozenset[str] = frozenset(
    {
        "fast-gpt-oss",
        "fast-qwen4",
        "public-gpt-oss",
        "public-qwen4",
    }
)

CANONICAL_HOME_PKG: dict[str, str] = {
    "public-bge-small": "fast-bge-small",
    "coreml-bge-small": "fast-bge-small",
    "public-embeddinggemma-2": "fast-embeddinggemma-2",
    "coreai-embeddinggemma-2": "fast-embeddinggemma-2",
    "coreml-embeddinggemma-2-fp16": "fast-embeddinggemma-2",
    "coreml-embeddinggemma-2-int8": "fast-embeddinggemma-2",
    "public-pplx": "fast-pplx",
    "public-laya": "fast-decision-models",
    "coreai-laya": "fast-decision-models",
    "coreml-laya": "fast-decision-models",
    "public-kev-0.8b": "fast-decision-models",
    "coreml-kev-0.8b": "fast-decision-models",
    "public-gemma4": "fast-gemma4",
    "public-qwen3.5": "fast-qwen3",
    "public-qwen4": "fast-qwen4",
    "public-gpt-oss": "fast-gpt-oss",
    "coreai-qwen3.5-4b": "fast-qwen3",
    "coreai-gemma4": "fast-gemma4",
    "fast-gemma4-vision": "fast-gemma4",
    "fast-embeddinggemma-2-vision": "fast-embeddinggemma-2",
    "fast-pplx-vision": "fast-pplx",
    "public-ovis-mlx-vlm": "fast-ocr",
    "public-apple-vision": "fast-ocr",
    "public-pypdfium2": "fast-ocr",
    "public-glm-ocr-mlx-vlm": "fast-ocr",
    "public-lightonocr2-mlx-vlm": "fast-ocr",
    "public-nuextract3-mlx-vlm": "fast-ocr",
    "public-deepseek-ocr2-mlx-vlm": "fast-ocr",
    "public-paddleocr-vl-mlx-vlm": "fast-ocr",
    "public-nemotron-parse-mlx-vlm": "fast-ocr",
    "public-rapidocr": "fast-ocr",
    "public-tesseract": "fast-ocr",
    "public-docling": "fast-ocr",
    "public-marker": "fast-ocr",
}


__all__ = [
    "ALL_PACKAGE_SPECS",
    "CANONICAL_HOME_PKG",
    "COREML_BASELINE_SPECS",
    "HEAVY_PACKAGES",
    "LLM_PACKAGES",
    "OCR_FAMILY_PACKAGES",
    "PACKAGE_SPECS",
    "PUBLIC_BASELINE_SPECS",
    "PUBLIC_FOR_FAST_PACKAGE",
    "PackageSpec",
    "SPEC_BY_NAME",
    "STOCK_MLX_FOR_FAST_PACKAGE",
    "STOCK_MLX_PAIR_FILTERS",
    "VISION_BENCHMARK_PACKAGES",
    "VISION_BENCHMARK_SPECS",
]
