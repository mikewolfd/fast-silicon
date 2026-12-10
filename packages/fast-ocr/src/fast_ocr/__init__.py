"""Fast zero-training Apple Silicon OCR (`AppleVisionOCR` + `FastOvisOCREngine` + `AutoOCRPipeline`)."""

from __future__ import annotations

from typing import Any

from .apple_vision import (
    AppleVisionOCR,
    deskew_document_image,
    detect_document_quad,
    is_likely_camera_photo,
    normalize_deskew_mode,
    perspective_deskew_image,
)
from .markdown_struct import (
    DynamicTableRowGrammar,
    canonicalize_markdown,
    extract_and_strip_bbox_img_tags,
    synthesize_markdown_from_lines,
    validate_markdown,
)
from .numeric_recovery import (
    align_json_values_to_lines,
    check_zoom_append_guard,
    compute_missing_numeric_crop_box_px,
    compute_missing_numeric_crop_boxes_px,
    extract_normalized_numbers,
    find_filtered_missing_numbers,
)
from .packet_boundaries import (
    PacketBoundaryCandidate,
    PacketBoundaryDecision,
    detect_pdf_packet_boundaries,
)
from .paths import (
    DEFAULT_OVIS_GFM_REPO,
    DEFAULT_OVIS_REPO,
    OCR_MODEL_PRESETS,
    OCR_PRESET_FALLBACKS,
    OCRPaths,
    OVIS3_CONVERSION_RECIPE,
    OVIS3_LOCAL_DIRNAME,
    OVIS3_MANIFEST_FILENAME,
    OVIS3_MODEL_DIR_ENV,
    OVIS3_PRESET_ALIASES,
    OVIS3_SOURCE_REPO,
    OVIS3_X4V_CONVERSION_RECIPE,
    OVIS3_X4V_LOCAL_DIRNAME,
    OVIS3_X4V_MODEL_DIR_ENV,
    SCRIPT_HEAD_LEAD_FILENAME,
    compute_file_sha256,
    inspect_ocr_model_dir,
    resolve_ocr_model_dir,
    resolve_ovis3_local_dir,
    resolve_ovis3_x4v_local_dir,
    resolve_paths,
    resolve_v7final_local_dir,
    verify_model_sha256_manifest,
    write_model_sha256_manifest,
)
from .pipeline import AutoOCRPipeline, FastOCR, ocr_parquet
from .preprocess import (
    HygieneResult,
    check_text_hygiene,
    clip_box,
    deskew_archival_scan_image,
    estimate_scan_skew_angle,
    extract_pdf_horizontal_dividers,
    normalize_faded_scan_image,
    strip_invisible,
    strip_multipage_headers_footers,
    strip_running_headers_footers,
)
from .table_qa import (
    ParsedTable,
    TableAlignmentIssue,
    TableAlignmentReport,
    audit_table_alignment,
    detect_row_alignment_drift,
    detect_vertical_split_tables,
    parse_cell_money_values,
    parse_money_value,
    parse_tables_from_text,
    recover_truncated_table_amounts,
)
from .region_router import (
    REGION_CROP_MIN_PIXELS,
    REGION_FORMULA_PROMPT,
    REGION_TABLE_PROMPT,
    PageSegment,
    build_ordered_pld_corpus,
    compute_adaptive_max_pixels,
    estimate_visual_tokens,
    extract_escalation_regions,
    merge_region_markdown,
)
from .types import (
    DEFAULT_TABLE_MODE,
    MarkdownTableMode,
    MarkdownValidation,
    OCRBackend,
    OCRBox,
    OCRLine,
    OCRResult,
    OCRTimings,
    OutputFormat,
    PageAnalysis,
    SpeculativeMode,
    ZoomRecoverMode,
    normalize_zoom_recover_mode,
)

__version__ = "0.1.0"

__all__ = [
    "AppleVisionOCR",
    "AutoOCRPipeline",
    "DEFAULT_OCR_D_CLUST_GRID",
    "DEFAULT_OCR_MARGIN_GRID",
    "DEFAULT_OCR_TABLE_DRIFT_GRID",
    "DEFAULT_OVIS_GFM_REPO",
    "DEFAULT_OVIS_REPO",
    "DEFAULT_TABLE_MODE",
    "DynamicTableRowGrammar",
    "FastOCR",
    "FastOvisOCREngine",
    "FastQwen35VisionModel",
    "HygieneResult",
    "MarkdownTableMode",
    "MarkdownValidation",
    "OCRBackend",
    "OCRBox",
    "OCRLine",
    "OCR_3D_CALIBRATION_SCHEMA_VERSION",
    "OCR_MODEL_PRESETS",
    "OCR_PRESET_FALLBACKS",
    "OCRPaths",
    "Ocr3DCalibrationResult",
    "Ocr3DGridSpec",
    "Ocr3DRouteDecision",
    "Ocr3DThresholds",
    "OcrRouteMethod",
    "OVIS3_CONVERSION_RECIPE",
    "OVIS3_LOCAL_DIRNAME",
    "OVIS3_MANIFEST_FILENAME",
    "OVIS3_MODEL_DIR_ENV",
    "OVIS3_PRESET_ALIASES",
    "OVIS3_SOURCE_REPO",
    "OVIS3_X4V_CONVERSION_RECIPE",
    "OVIS3_X4V_LOCAL_DIRNAME",
    "OVIS3_X4V_MODEL_DIR_ENV",
    "SCRIPT_HEAD_LEAD_FILENAME",
    "OCRResult",
    "OCRTimings",
    "OutputFormat",
    "PacketBoundaryCandidate",
    "PacketBoundaryDecision",
    "PageAnalysis",
    "PageSegment",
    "ParsedTable",
    "Qwen35VisionConfig",
    "REGION_CROP_MIN_PIXELS",
    "REGION_FORMULA_PROMPT",
    "REGION_TABLE_PROMPT",
    "SpeculativeMode",
    "TableAlignmentIssue",
    "TableAlignmentReport",
    "ZoomRecoverMode",
    "align_json_values_to_lines",
    "audit_table_alignment",
    "build_ordered_pld_corpus",
    "calibrate_ocr_3d_split_crc",
    "canonicalize_markdown",
    "check_text_hygiene",
    "check_zoom_append_guard",
    "clip_box",
    "compute_adaptive_max_pixels",
    "compute_file_sha256",
    "compute_missing_numeric_crop_box_px",
    "compute_missing_numeric_crop_boxes_px",
    "deskew_archival_scan_image",
    "deskew_document_image",
    "detect_document_quad",
    "detect_pdf_packet_boundaries",
    "detect_row_alignment_drift",
    "detect_vertical_split_tables",
    "estimate_scan_skew_angle",
    "estimate_visual_tokens",
    "evaluate_ocr_3d_grid",
    "extract_and_strip_bbox_img_tags",
    "extract_escalation_regions",
    "extract_normalized_numbers",
    "extract_pdf_horizontal_dividers",
    "find_filtered_missing_numbers",
    "inspect_ocr_model_dir",
    "is_likely_camera_photo",
    "merge_region_markdown",
    "normalize_deskew_mode",
    "normalize_faded_scan_image",
    "normalize_zoom_recover_mode",
    "ocr_parquet",
    "parse_cell_money_values",
    "parse_money_value",
    "parse_tables_from_text",
    "perspective_deskew_image",
    "recover_truncated_table_amounts",
    "resolve_ocr_mlx_limits",
    "resolve_ocr_model_dir",
    "resolve_ovis3_local_dir",
    "resolve_ovis3_x4v_local_dir",
    "resolve_paths",
    "resolve_v7final_local_dir",
    "select_ocr_3d_calibration_route",
    "should_auto_accept_ocr_page",
    "should_escalate_ocr_page",
    "strip_invisible",
    "strip_multipage_headers_footers",
    "strip_running_headers_footers",
    "synthesize_markdown_from_lines",
    "validate_markdown",
    "verify_model_sha256_manifest",
    "write_model_sha256_manifest",
]


_LAZY_OCR_CALIBRATION_EXPORTS = frozenset(
    {
        "DEFAULT_OCR_D_CLUST_GRID",
        "DEFAULT_OCR_MARGIN_GRID",
        "DEFAULT_OCR_TABLE_DRIFT_GRID",
        "OCR_3D_CALIBRATION_SCHEMA_VERSION",
        "Ocr3DCalibrationResult",
        "Ocr3DGridSpec",
        "Ocr3DRouteDecision",
        "Ocr3DThresholds",
        "OcrRouteMethod",
        "calibrate_ocr_3d_split_crc",
        "evaluate_ocr_3d_grid",
        "select_ocr_3d_calibration_route",
        "should_auto_accept_ocr_page",
        "should_escalate_ocr_page",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily import MLX/VLM and calibration classes so standalone `AppleVisionOCR` stays lightweight and MLX-free."""
    if name in _LAZY_OCR_CALIBRATION_EXPORTS:
        from . import ocr_cascade_calibration

        val = getattr(ocr_cascade_calibration, name)
        globals()[name] = val
        return val
    if name in ("FastOvisOCREngine", "resolve_ocr_mlx_limits"):
        from . import ovis_engine

        return getattr(ovis_engine, name)
    if name in ("FastQwen35VisionModel", "Qwen35VisionConfig"):
        from . import vision

        return getattr(vision, name)
    raise AttributeError(f"module 'fast_ocr' has no attribute {name!r}")
