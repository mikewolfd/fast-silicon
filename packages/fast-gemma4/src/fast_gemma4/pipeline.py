"""Streaming and resumable Parquet + JSONL structured extraction pipeline for `fast-gemma4`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fast_shared.pipeline_llm import (
    DEFAULT_TEXT_COLUMNS,
    ParquetExtractSummary,
    extract_jsonl as _shared_extract_jsonl,
    extract_parquet as _shared_extract_parquet,
    resolve_input_files,
    resolve_llm_text_column as _resolve_gemma4_text_column,
    resolve_text_column,
    slice_first_pages_utf8,
    slice_ocr_pages_utf8,
)


def extract_parquet(
    engine: Any,
    input_path: str | Path,
    output_path: str | Path,
    *,
    system_prompt: str,
    json_schema: str | dict[str, Any] | None = None,
    text_col: str | None = None,
    image_col: str | None = None,
    max_soft_tokens: int | None = None,
    keep_cols: list[str] | None = None,
    drop_text_col: bool = False,
    mode: str | None = None,
    speculative: bool | None = None,
    batch_rows: int | None = None,
    gpu_batch_size: int | None = None,
    shard_rows: int = 4096,
    max_tokens: int = 512,
    temperature: float = 0.0,
    whitespace_flexible: bool | None = None,
    max_chars: int = 8000,
    max_pages: int = 0,
    filter_ocr: bool = False,
    ocr_pages_only: bool = False,
    skip_empty: bool = True,
    resume: bool = False,
    mlx_cache_limit_mb: int | None = 512,
    use_wired_limit: bool = False,
    **extra_gen_kwargs: Any,
) -> ParquetExtractSummary:
    """Stream-extract structured JSON from Parquet input(s) with overlapped reader/GPU/writer threads."""
    return _shared_extract_parquet(
        engine,
        input_path,
        output_path,
        system_prompt=system_prompt,
        json_schema=json_schema,
        text_col=text_col,
        image_col=image_col,
        max_soft_tokens=max_soft_tokens,
        keep_cols=keep_cols,
        drop_text_col=drop_text_col,
        mode=mode,
        speculative=speculative,
        batch_rows=batch_rows,
        gpu_batch_size=gpu_batch_size,
        shard_rows=shard_rows,
        max_tokens=max_tokens,
        temperature=temperature,
        whitespace_flexible=whitespace_flexible,
        max_chars=max_chars,
        max_pages=max_pages,
        filter_ocr=filter_ocr,
        ocr_pages_only=ocr_pages_only,
        skip_empty=skip_empty,
        resume=resume,
        mlx_cache_limit_mb=mlx_cache_limit_mb,
        use_wired_limit=use_wired_limit,
        **extra_gen_kwargs,
    )


def extract_jsonl(
    engine: Any,
    input_path: str | Path,
    output_path: str | Path,
    *,
    system_prompt: str,
    json_schema: str | dict[str, Any] | None = None,
    text_key: str = "text",
    image_key: str | None = None,
    max_soft_tokens: int | None = None,
    mode: str | None = None,
    speculative: bool | None = None,
    batch_size: int = 128,
    max_tokens: int = 512,
    temperature: float = 0.0,
    whitespace_flexible: bool | None = None,
    **extra_gen_kwargs: Any,
) -> dict[str, Any]:
    """Batch-extract structured JSON from a JSON or JSONL file into JSONL."""
    return _shared_extract_jsonl(
        engine,
        input_path,
        output_path,
        system_prompt=system_prompt,
        json_schema=json_schema,
        text_key=text_key,
        image_key=image_key,
        max_soft_tokens=max_soft_tokens,
        mode=mode,
        speculative=speculative,
        batch_size=batch_size,
        max_tokens=max_tokens,
        temperature=temperature,
        whitespace_flexible=whitespace_flexible,
        response_text_key="response_text",
        response_json_key="response_json",
        **extra_gen_kwargs,
    )


__all__ = [
    "DEFAULT_TEXT_COLUMNS",
    "ParquetExtractSummary",
    "_resolve_gemma4_text_column",
    "extract_jsonl",
    "extract_parquet",
    "resolve_input_files",
    "resolve_text_column",
    "slice_first_pages_utf8",
    "slice_ocr_pages_utf8",
]
