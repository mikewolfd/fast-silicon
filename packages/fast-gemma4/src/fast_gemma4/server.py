"""OpenAI-compatible HTTP inference server built DRY on `fast_shared.server`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fast_shared.server import (
    DEFAULT_MAX_BODY_BYTES,
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_IMAGE_PIXELS,
    DEFAULT_MAX_IMAGES_PER_REQUEST,
    DEFAULT_MAX_SOFT_TOKENS,
    DEFAULT_MAX_TOTAL_IMAGE_BYTES,
    ChatMicroBatcher as _ChatMicroBatcher,
    ManagedHTTPServer,
    OpenAIChatAdapter,
    make_chat_handler,
)

from .engine import FastGemma4Engine


class FastGemma4OpenAIAdapter(OpenAIChatAdapter):
    """Reusable OpenAI chat/completion request handler pluggable into `FastGemma4Server` or `UnifiedOpenAIServer`."""

    def __init__(
        self,
        engine: FastGemma4Engine | Any,
        *,
        model_name: str | None = None,
        coalesce_ms: float = 0.0,
        max_batch_size: int = 128,
        default_max_soft_tokens: int | None = DEFAULT_MAX_SOFT_TOKENS,
        allow_local_image_files: bool = False,
        allowed_image_roots: Sequence[str | Path] | str | Path | None = None,
        max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
        max_total_image_bytes: int = DEFAULT_MAX_TOTAL_IMAGE_BYTES,
        max_images_per_request: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
        max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    ) -> None:
        super().__init__(
            engine,
            model_name=model_name or getattr(engine, "model_name", "google/gemma-4-E2B-it"),
            owned_by="google",
            extra_key="fast_gemma4",
            coalesce_ms=coalesce_ms,
            max_batch_size=max_batch_size,
            default_whitespace_flexible=None,
            default_max_soft_tokens=default_max_soft_tokens,
            allow_local_image_files=allow_local_image_files,
            allowed_image_roots=allowed_image_roots,
            max_image_bytes=max_image_bytes,
            max_total_image_bytes=max_total_image_bytes,
            max_images_per_request=max_images_per_request,
            max_image_pixels=max_image_pixels,
        )


def make_gemma4_handler(
    engine: FastGemma4Engine | Any,
    *,
    model_name: str | None = None,
    coalesce_ms: float = 0.0,
    max_batch_size: int = 128,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    default_max_soft_tokens: int | None = DEFAULT_MAX_SOFT_TOKENS,
    allow_local_image_files: bool = False,
    allowed_image_roots: Sequence[str | Path] | str | Path | None = None,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_total_image_bytes: int = DEFAULT_MAX_TOTAL_IMAGE_BYTES,
    max_images_per_request: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    adapter: FastGemma4OpenAIAdapter | None = None,
):
    eff_adapter = adapter or FastGemma4OpenAIAdapter(
        engine,
        model_name=model_name,
        coalesce_ms=coalesce_ms,
        max_batch_size=max_batch_size,
        default_max_soft_tokens=default_max_soft_tokens,
        allow_local_image_files=allow_local_image_files,
        allowed_image_roots=allowed_image_roots,
        max_image_bytes=max_image_bytes,
        max_total_image_bytes=max_total_image_bytes,
        max_images_per_request=max_images_per_request,
        max_image_pixels=max_image_pixels,
    )
    return make_chat_handler(eff_adapter, max_body_bytes=max_body_bytes)


class FastGemma4Server(ManagedHTTPServer):
    """Context-managed OpenAI-compatible HTTP inference server for Gemma-4 E2B."""

    def __init__(
        self,
        engine: FastGemma4Engine | Any,
        host: str = "127.0.0.1",
        port: int = 8080,
        model_name: str | None = None,
        *,
        coalesce_ms: float = 0.0,
        max_batch_size: int = 128,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        default_max_soft_tokens: int | None = DEFAULT_MAX_SOFT_TOKENS,
        allow_local_image_files: bool = False,
        allowed_image_roots: Sequence[str | Path] | str | Path | None = None,
        max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
        max_total_image_bytes: int = DEFAULT_MAX_TOTAL_IMAGE_BYTES,
        max_images_per_request: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
        max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    ) -> None:
        self.engine = engine
        self.adapter = FastGemma4OpenAIAdapter(
            engine,
            model_name=model_name,
            coalesce_ms=coalesce_ms,
            max_batch_size=max_batch_size,
            default_max_soft_tokens=default_max_soft_tokens,
            allow_local_image_files=allow_local_image_files,
            allowed_image_roots=allowed_image_roots,
            max_image_bytes=max_image_bytes,
            max_total_image_bytes=max_total_image_bytes,
            max_images_per_request=max_images_per_request,
            max_image_pixels=max_image_pixels,
        )
        super().__init__(make_chat_handler(self.adapter, max_body_bytes=max_body_bytes), host=host, port=port)


__all__ = [
    "FastGemma4OpenAIAdapter",
    "FastGemma4Server",
    "_ChatMicroBatcher",
    "make_gemma4_handler",
]
