"""Clean-room Ollama REST API compatibility adapter (`/api/tags`, `/api/ps`, `/api/show`,
`/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/version`, `GET /`).

Designed as a zero-dependency drop-in overlay for `fast_shared.server` handlers
(`make_chat_handler`, `make_rolling_chat_handler`, `make_embedding_handler`, and
`make_unified_handler`), mirroring `fast_shared.anthropic_api.attach_anthropic_routes`.

Key mappings onto Full Silicon primitives:
- `GET /api/ps` & `keep_alive` -> `SubprocessIdleEngineManager` lifecycle & idle-UMA eviction
- `POST /api/embed` (array inputs) -> ANE+GPU `hetero` batch embedding engines
- `format: "json" | <json_schema>` -> `response_format` (`llguidance` grammar enforcement)
- `images: [<base64>, ...]` -> validated multimodal `image_url` data URIs (SSRF & bomb guards)
- `POST /api/pull|create|push|copy`, `DELETE /api/delete` -> explicit `501 Not Implemented`
"""

from __future__ import annotations

import base64
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
import re
import threading
import time
from typing import Any, Callable, Literal

from fast_shared.server import (
    JsonHTTPHandler,
    _PayloadTooLargeError,
    _has_lifecycle_api,
    _pop_openai_response_headers,
    _set_openai_response_headers,
    dispatch_chat_completion,
    dispatch_completion,
    get_engine_lock,
    run_embedding_request,
)

OLLAMA_COMPAT_VERSION = "0.12.0"
FULL_SILICON_SERVER_VERSION = "0.1.0"
_OLLAMA_DURATION_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)(ns|us|µs|μs|ms|s|m|h)", flags=re.IGNORECASE)
_OLLAMA_UNIT_TO_SEC: dict[str, float] = {
    "ns": 1e-9,
    "us": 1e-6,
    "µs": 1e-6,
    "μs": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
}
_UNSUPPORTED_MUTATION_POST_PATHS: frozenset[str] = frozenset(
    {"/api/pull", "/api/push", "/api/create", "/api/copy"}
)
_DISALLOWED_IMAGE_PREFIXES: tuple[str, ...] = (
    "http://",
    "https://",
    "file://",
    "ftp://",
    "ws://",
    "wss://",
)

KeepAliveAction = Literal["unchanged", "unload", "forever", "ttl"]


class OllamaAPIError(ValueError):
    """Structured error carrying HTTP status code and optional Retry-After."""

    def __init__(
        self,
        status: int,
        message: str,
        *,
        retry_after_sec: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)
        self.retry_after_sec = int(retry_after_sec) if retry_after_sec is not None else None

    def to_payload(self) -> dict[str, Any]:
        return {"error": self.message}


def _iso_utc_now(epoch: float | None = None) -> str:
    ts = time.time() if epoch is None else float(epoch)
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _model_digest(model_id: str) -> str:
    return hashlib.sha256(f"full-silicon:{model_id}".encode("utf-8")).hexdigest()


def parse_ollama_keep_alive(raw: Any) -> tuple[KeepAliveAction, float | None]:
    """Parse Ollama's ``keep_alive`` field into ``(action, seconds)``.

    Accepted forms:
      - ``None`` -> ``("unchanged", None)``
      - ``0`` / ``"0"`` / ``"0s"`` -> ``("unload", 0.0)``
      - negative number or negative duration (e.g. ``-1``, ``"-1m"``) -> ``("forever", None)``
      - positive int/float seconds -> ``("ttl", float(val))``
      - Go-style duration string (e.g. ``"5m"``, ``"1h30m"``, ``"30s"``) -> ``("ttl", seconds)``
    """
    if raw is None:
        return "unchanged", None
    if isinstance(raw, bool):
        raise OllamaAPIError(400, "`keep_alive` must be a duration string or number, not boolean")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            raise OllamaAPIError(400, f"`keep_alive` must be finite, got {raw!r}")
        if val < 0.0:
            return "forever", None
        if val == 0.0:
            return "unload", 0.0
        return "ttl", val
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return "unchanged", None
        # Pure numeric string (seconds)
        try:
            num = float(s)
        except ValueError:
            num = math.nan
        if not math.isnan(num):
            if not math.isfinite(num):
                raise OllamaAPIError(400, f"`keep_alive` must be finite, got {raw!r}")
            if num < 0.0:
                return "forever", None
            if num == 0.0:
                return "unload", 0.0
            return "ttl", num

        neg = s.startswith("-")
        body = s[1:] if neg else s
        if body.startswith("+"):
            if neg:
                raise OllamaAPIError(400, f"Invalid `keep_alive` duration: {raw!r}")
            body = body[1:]
        pos = 0
        total_sec = 0.0
        matched = False
        for m in _OLLAMA_DURATION_TOKEN_RE.finditer(body):
            if m.start() != pos:
                raise OllamaAPIError(400, f"Invalid `keep_alive` duration: {raw!r}")
            pos = m.end()
            matched = True
            amt = float(m.group(1))
            unit = m.group(2).lower()
            total_sec += amt * _OLLAMA_UNIT_TO_SEC[unit]
        if not matched or pos != len(body) or not math.isfinite(total_sec):
            raise OllamaAPIError(400, f"Invalid `keep_alive` duration: {raw!r}")
        if total_sec == 0.0:
            return "unload", 0.0
        if neg:
            return "forever", None
        return "ttl", total_sec
    raise OllamaAPIError(400, f"Unsupported `keep_alive` value: {raw!r}")


def _unwrap_lifecycle(obj: Any) -> Any | None:
    """Return the lifecycle-managed engine (e.g. SubprocessIdleEngineManager) behind an adapter or engine."""
    lc = _has_lifecycle_api(obj)
    if lc is not None:
        return lc
    inner = getattr(obj, "engine", None)
    if inner is not None and inner is not obj:
        return _has_lifecycle_api(inner)
    return None


def _apply_keep_alive_pre(obj: Any, action: KeepAliveAction, sec: float | None) -> None:
    lc = _unwrap_lifecycle(obj)
    if lc is None:
        return
    setter = getattr(lc, "set_idle_unload_sec", None)
    if not callable(setter):
        return
    if action == "forever":
        setter(None)
    elif action == "ttl" and sec is not None:
        setter(float(sec))


def _apply_keep_alive_post(obj: Any, action: KeepAliveAction) -> None:
    if action != "unload":
        return
    lc = _unwrap_lifecycle(obj)
    if lc is not None:
        try:
            lc.evict_now()
        except Exception:
            pass


def _sniff_image_mime(raw_b64: str) -> str:
    """Detect image MIME type from base64 prefix without decoding the full payload."""
    cleaned = "".join(raw_b64.strip().split())
    if not cleaned:
        raise OllamaAPIError(400, "Ollama `images` entry must be a non-empty base64 string")
    low = cleaned.lower()
    if low.startswith("data:"):
        return cleaned
    for bad in _DISALLOWED_IMAGE_PREFIXES:
        if low.startswith(bad):
            raise OllamaAPIError(400, "Ollama `images` entries must be base64 data, not remote or file URLs")
    prefix_b64 = cleaned[:32]
    pad = (-len(prefix_b64)) % 4
    try:
        head = base64.b64decode(prefix_b64 + ("=" * pad), validate=False)
    except Exception as exc:
        raise OllamaAPIError(400, f"Invalid base64 image in Ollama `images`: {exc}") from exc
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif head.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif head.startswith(b"RIFF") and len(head) >= 12 and head[8:12] == b"WEBP":
        mime = "image/webp"
    elif head.startswith((b"GIF87a", b"GIF89a")):
        mime = "image/gif"
    elif head.startswith(b"BM"):
        mime = "image/bmp"
    elif head.startswith((b"II*\x00", b"MM\x00*")):
        mime = "image/tiff"
    else:
        mime = "image/png"
    return f"data:{mime};base64,{cleaned}"


def _convert_ollama_messages_to_openai(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """Translate Ollama `messages` (with optional `images`, `tool_calls`, `tool_name`) into OpenAI format."""
    out: list[dict[str, Any]] = []
    for idx, raw_msg in enumerate(messages):
        if not isinstance(raw_msg, Mapping):
            raise OllamaAPIError(400, f"`messages[{idx}]` must be an object")
        role = str(raw_msg.get("role") or "").strip().lower()
        if role not in ("system", "user", "assistant", "tool"):
            raise OllamaAPIError(400, f"`messages[{idx}].role` must be system|user|assistant|tool, got {role!r}")

        content = raw_msg.get("content", "")
        if content is None:
            content = ""
        elif not isinstance(content, (str, list)):
            content = str(content)

        images = raw_msg.get("images")
        msg_out: dict[str, Any] = {"role": role}
        if images is not None:
            if not isinstance(images, list):
                raise OllamaAPIError(400, f"`messages[{idx}].images` must be a list of base64 strings")
            if images:
                parts: list[dict[str, Any]] = []
                if isinstance(content, str):
                    if content:
                        parts.append({"type": "text", "text": content})
                elif isinstance(content, list):
                    for p in content:
                        if isinstance(p, Mapping):
                            parts.append(dict(p))
                for j, raw_img in enumerate(images):
                    if not isinstance(raw_img, str):
                        raise OllamaAPIError(400, f"`messages[{idx}].images[{j}]` must be a base64 string")
                    data_uri = _sniff_image_mime(raw_img)
                    parts.append({"type": "image_url", "image_url": {"url": data_uri}})
                msg_out["content"] = parts
            else:
                msg_out["content"] = content
        else:
            msg_out["content"] = content

        raw_tcs = raw_msg.get("tool_calls")
        if isinstance(raw_tcs, list) and raw_tcs:
            oai_tcs: list[dict[str, Any]] = []
            for tc_idx, tc in enumerate(raw_tcs):
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, Mapping):
                    continue
                fn_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    args_str = raw_args
                else:
                    args_str = json.dumps(raw_args, ensure_ascii=False)
                oai_tcs.append(
                    {
                        "id": str(tc.get("id") or f"call_{idx}_{tc_idx}"),
                        "type": "function",
                        "function": {"name": fn_name, "arguments": args_str},
                    }
                )
            if oai_tcs:
                msg_out["tool_calls"] = oai_tcs

        if role == "tool":
            tc_id = raw_msg.get("tool_call_id") or raw_msg.get("id")
            if tc_id:
                msg_out["tool_call_id"] = str(tc_id)
            t_name = raw_msg.get("tool_name") or raw_msg.get("name")
            if t_name:
                msg_out["name"] = str(t_name)

        out.append(msg_out)
    return out


def _translate_ollama_options_and_format(
    req: Mapping[str, Any],
    openai_req: dict[str, Any],
) -> None:
    """Translate Ollama `options`, `format`, `think`, and `tools` into OpenAI request fields."""
    opts = req.get("options")
    if opts is not None:
        if not isinstance(opts, Mapping):
            raise OllamaAPIError(400, "`options` must be an object")
        if opts.get("temperature") is not None:
            openai_req["temperature"] = float(opts["temperature"])
        if opts.get("top_p") is not None:
            openai_req["top_p"] = float(opts["top_p"])
        if opts.get("top_k") is not None:
            openai_req["top_k"] = int(opts["top_k"])
        if opts.get("num_predict") is not None:
            np_val = int(opts["num_predict"])
            if np_val > 0:
                openai_req["max_tokens"] = np_val
        if opts.get("stop") is not None:
            openai_req["stop"] = opts["stop"]
        if opts.get("seed") is not None:
            openai_req["seed"] = int(opts["seed"])
        if opts.get("repeat_penalty") is not None:
            openai_req["repetition_penalty"] = float(opts["repeat_penalty"])

    fmt = req.get("format")
    if fmt is not None and fmt != "":
        if fmt == "json":
            openai_req["response_format"] = {"type": "json_object"}
        elif isinstance(fmt, Mapping):
            openai_req["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "ollama_format",
                    "schema": dict(fmt),
                    "strict": True,
                },
            }
        else:
            raise OllamaAPIError(400, "`format` must be 'json' or a JSON Schema object")

    think = req.get("think")
    if think is not None:
        if isinstance(think, bool):
            openai_req["enable_thinking"] = think
        elif isinstance(think, str):
            low = think.strip().lower()
            if low in ("low", "medium", "high"):
                openai_req["enable_thinking"] = True
                openai_req["reasoning_effort"] = low
            elif low in ("none", "off", "false"):
                openai_req["enable_thinking"] = False
            elif low in ("on", "true"):
                openai_req["enable_thinking"] = True
            else:
                raise OllamaAPIError(400, f"Unsupported `think` value: {think!r}")
        else:
            raise OllamaAPIError(400, "`think` must be a boolean or 'low'|'medium'|'high'")

    tools = req.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            raise OllamaAPIError(400, "`tools` must be a list")
        openai_req["tools"] = tools


def _openai_tool_calls_to_ollama(tool_calls: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI `tool_calls` (JSON string args) into Ollama format (dict args)."""
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function")
        if not isinstance(fn, Mapping):
            continue
        raw_args = fn.get("arguments", {})
        parsed_args: Any
        if isinstance(raw_args, Mapping):
            parsed_args = dict(raw_args)
        elif isinstance(raw_args, str):
            s = raw_args.strip()
            if not s:
                parsed_args = {}
            else:
                try:
                    loaded = json.loads(s)
                    parsed_args = loaded if isinstance(loaded, dict) else {"raw": loaded}
                except Exception:
                    parsed_args = {"raw": s}
        else:
            parsed_args = {}
        entry: dict[str, Any] = {
            "function": {
                "index": int(tc.get("index", idx)),
                "name": str(fn.get("name") or ""),
                "arguments": parsed_args,
            }
        }
        if tc.get("id"):
            entry["id"] = str(tc["id"])
        out.append(entry)
    return out


def _map_ollama_done_reason(finish_reason: str | None) -> str:
    fr = (finish_reason or "stop").strip().lower()
    if fr in ("length", "max_tokens"):
        return "length"
    if fr in ("tool_calls", "tool_use"):
        return "stop"
    return "stop"


def _resolve_ollama_model_key(
    registry: Mapping[str, Any],
    requested: str | None,
    *,
    default_id: str | None = None,
    aliases: Mapping[str, str] | None = None,
) -> tuple[str | None, Any | None]:
    """Resolve an Ollama model identifier (handling `:latest` suffixes and alias tables)."""
    if not registry:
        return None, None
    if not requested:
        chosen = default_id if (default_id and default_id in registry) else next(iter(registry))
        return chosen, registry[chosen]

    req = str(requested).strip()
    candidates: list[str] = [req]
    if req.endswith(":latest"):
        candidates.append(req[: -len(":latest")])
    elif ":" not in req:
        candidates.append(f"{req}:latest")

    if aliases:
        low_aliases = {k.lower(): v for k, v in aliases.items()}
        for cand in list(candidates):
            mapped = aliases.get(cand) or low_aliases.get(cand.lower())
            if mapped and mapped not in candidates:
                candidates.append(mapped)

    for cand in candidates:
        if cand in registry:
            return cand, registry[cand]

    # Case-insensitive fallback
    low_reg = {k.lower(): k for k in registry}
    for cand in candidates:
        matched = low_reg.get(cand.lower())
        if matched is not None:
            return matched, registry[matched]
    return None, None


def _default_model_metadata(
    model_id: str,
    obj: Any,
    *,
    kind: Literal["chat", "embedding"],
    override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ov = dict(override or {})
    inner = getattr(obj, "engine", obj)
    lc = _unwrap_lifecycle(obj)
    lc_status = lc.status() if lc is not None else None
    worker_mem = lc_status.get("worker_mem") if isinstance(lc_status, Mapping) else None

    family = str(ov.get("family") or _infer_family(model_id))
    families = list(ov.get("families") or [family])
    param_size = str(ov.get("parameter_size") or _infer_param_size(model_id))
    quant_level = str(ov.get("quantization_level") or _infer_quant_level(model_id))
    context_length = int(
        ov.get("context_length")
        or getattr(inner, "max_seq_len", None)
        or (512 if kind == "embedding" else 32768)
    )
    emb_dim = int(ov.get("embedding_length") or getattr(inner, "dim", 0) or 0)
    approx_bytes = int(ov.get("size_bytes") or 0)
    if approx_bytes <= 0 and isinstance(ov.get("approx_ram_gb"), (int, float)):
        approx_bytes = int(float(ov["approx_ram_gb"]) * (1024**3))
    if approx_bytes <= 0:
        approx_bytes = 512 * 1024 * 1024 if kind == "embedding" else 4 * (1024**3)

    live_vram_bytes = approx_bytes
    if isinstance(worker_mem, Mapping):
        pf_mb = worker_mem.get("phys_footprint_mb") or worker_mem.get("rss_mb")
        if isinstance(pf_mb, (int, float)) and pf_mb > 0:
            live_vram_bytes = int(float(pf_mb) * 1024 * 1024)

    caps = list(ov.get("capabilities") or [])
    if not caps:
        if kind == "embedding":
            caps = ["embedding"]
        else:
            caps = ["completion", "tools"]
            if callable(getattr(inner, "generate_multimodal_batch", None)):
                caps.append("vision")

    modified_at = str(ov.get("modified_at") or _iso_utc_now())
    display_name = str(ov.get("ollama_name") or (model_id if ":" in model_id else f"{model_id}:latest"))

    return {
        "id": model_id,
        "name": display_name,
        "model": display_name,
        "kind": kind,
        "modified_at": modified_at,
        "size": approx_bytes,
        "size_vram": live_vram_bytes,
        "digest": _model_digest(model_id),
        "context_length": context_length,
        "embedding_length": emb_dim,
        "capabilities": caps,
        "details": {
            "parent_model": "",
            "format": "full-silicon-mlx",
            "family": family,
            "families": families,
            "parameter_size": param_size,
            "quantization_level": quant_level,
        },
    }


def _infer_family(model_id: str) -> str:
    low = model_id.lower()
    if "gemma" in low:
        return "gemma4" if "gemma4" in low or "gemma-4" in low else "gemma"
    if "qwen4" in low or "qwen-4" in low:
        return "qwen4"
    if "qwen3" in low or "qwen-3" in low:
        return "qwen3"
    if "gpt-oss" in low or "gpt_oss" in low:
        return "gpt-oss"
    if "bge" in low:
        return "bert"
    if "pplx" in low:
        return "pplx"
    return "full-silicon"


def _infer_param_size(model_id: str) -> str:
    low = model_id.lower()
    for pat, label in (
        ("120b", "120B"),
        ("35b", "35B"),
        ("31b", "31B"),
        ("26b", "26B"),
        ("20b", "20B"),
        ("12b", "12B"),
        ("9b", "9B"),
        ("4b", "4B"),
        ("e4b", "4B"),
        ("e2b", "2B"),
        ("0.8b", "0.8B"),
        ("0.6b", "0.6B"),
        ("bge-small", "33M"),
    ):
        if pat in low:
            return label
    return "unknown"


def _infer_quant_level(model_id: str) -> str:
    low = model_id.lower()
    if "mxfp4" in low:
        return "MXFP4"
    if "oq4" in low or "4bit" in low or "q4" in low:
        return "Q4_0"
    if "8bit" in low or "q8" in low or "w8" in low:
        return "Q8_0"
    if "bf16" in low:
        return "BF16"
    if "fp16" in low or "f16" in low:
        return "F16"
    return "MLX"


def build_ollama_tags_payload(
    *,
    chat_engines: Mapping[str, Any],
    embedding_engines: Mapping[str, Any],
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build Ollama `GET /api/tags` response listing all registered models."""
    meta_map = model_metadata or {}
    models: list[dict[str, Any]] = []
    seen: set[str] = set()
    for mid, obj in chat_engines.items():
        if mid in seen:
            continue
        seen.add(mid)
        info = _default_model_metadata(mid, obj, kind="chat", override=meta_map.get(mid))
        models.append(
            {
                "name": info["name"],
                "model": info["model"],
                "modified_at": info["modified_at"],
                "size": info["size"],
                "digest": info["digest"],
                "details": info["details"],
            }
        )
    for mid, obj in embedding_engines.items():
        if mid in seen:
            continue
        seen.add(mid)
        info = _default_model_metadata(mid, obj, kind="embedding", override=meta_map.get(mid))
        models.append(
            {
                "name": info["name"],
                "model": info["model"],
                "modified_at": info["modified_at"],
                "size": info["size"],
                "digest": info["digest"],
                "details": info["details"],
            }
        )
    return {"models": models}


def build_ollama_ps_payload(
    *,
    chat_engines: Mapping[str, Any],
    embedding_engines: Mapping[str, Any],
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build Ollama `GET /api/ps` response listing currently loaded models in UMA."""
    meta_map = model_metadata or {}
    running: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _maybe_append(mid: str, obj: Any, kind: Literal["chat", "embedding"]) -> None:
        if mid in seen:
            return
        seen.add(mid)
        lc = _unwrap_lifecycle(obj)
        expires_at: str
        if lc is not None:
            st = lc.status()
            if not bool(st.get("loaded", False)):
                return
            exp_epoch = st.get("expires_at_epoch")
            if isinstance(exp_epoch, (int, float)):
                expires_at = _iso_utc_now(float(exp_epoch))
            else:
                expires_at = "0001-01-01T00:00:00Z"
        else:
            # In-process non-evicting engine is always resident.
            expires_at = "0001-01-01T00:00:00Z"

        info = _default_model_metadata(mid, obj, kind=kind, override=meta_map.get(mid))
        running.append(
            {
                "name": info["name"],
                "model": info["model"],
                "size": info["size"],
                "digest": info["digest"],
                "details": info["details"],
                "expires_at": expires_at,
                "size_vram": info["size_vram"],
                "context_length": info["context_length"],
            }
        )

    for mid, obj in chat_engines.items():
        _maybe_append(mid, obj, "chat")
    for mid, obj in embedding_engines.items():
        _maybe_append(mid, obj, "embedding")
    return {"models": running}


def build_ollama_show_payload(
    model_id: str,
    obj: Any,
    *,
    kind: Literal["chat", "embedding"],
    override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build Ollama `POST /api/show` payload with capabilities and `model_info`."""
    info = _default_model_metadata(model_id, obj, kind=kind, override=override)
    arch = info["details"]["family"]
    model_info: dict[str, Any] = {
        "general.architecture": arch,
        f"{arch}.context_length": info["context_length"],
    }
    if info["embedding_length"] > 0:
        model_info[f"{arch}.embedding_length"] = info["embedding_length"]
    return {
        "modelfile": f"# Full Silicon native model\nFROM {info['id']}\n",
        "parameters": "",
        "template": "",
        "details": info["details"],
        "model_info": model_info,
        "capabilities": info["capabilities"],
        "modified_at": info["modified_at"],
    }


def _send_ollama_json(
    handler: JsonHTTPHandler,
    status: int,
    payload: dict[str, Any],
    *,
    extra_headers: Mapping[str, str] | None = None,
) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(int(status))
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    if extra_headers:
        for hk, hv in extra_headers.items():
            handler.send_header(str(hk), str(hv))
    handler.end_headers()
    handler.wfile.write(raw)


def _send_ollama_ndjson(
    handler: JsonHTTPHandler,
    chunks: Iterable[dict[str, Any]],
    *,
    extra_headers: Mapping[str, str] | None = None,
) -> None:
    """Stream Ollama NDJSON (`application/x-ndjson`), peeking the first frame before HTTP 200."""
    it = iter(chunks)
    headers_sent = False
    try:
        try:
            first = next(it)
        except StopIteration:
            first = None

        first_bytes = (json.dumps(first, ensure_ascii=False) + "\n").encode("utf-8") if first is not None else None
        handler.send_response(200)
        handler.send_header("Content-Type", "application/x-ndjson")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        if extra_headers:
            for hk, hv in extra_headers.items():
                handler.send_header(str(hk), str(hv))
        handler.end_headers()
        handler.close_connection = True
        headers_sent = True

        if first_bytes is not None:
            handler.wfile.write(first_bytes)
            handler.wfile.flush()
        for item in it:
            line = (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
            handler.wfile.write(line)
            handler.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        if not headers_sent:
            raise
    finally:
        close_fn = getattr(it, "close", None)
        if callable(close_fn):
            close_fn()


def _iter_ollama_chat_ndjson(
    req_model: str,
    sse_events: Iterable[dict[str, Any]],
    *,
    t0_ns: int,
    on_complete: Callable[[], None] | None = None,
) -> Iterator[dict[str, Any]]:
    """Translate OpenAI chat SSE chunk dicts into Ollama `/api/chat` NDJSON frames."""
    prompt_tokens = 0
    cached_tokens = 0
    eval_tokens = 0
    finish_reason: str | None = None
    t_first_ns: int | None = None
    accum_tool_calls: dict[int, dict[str, Any]] = {}
    it = iter(sse_events)
    try:
        for ev in it:
            if not isinstance(ev, Mapping):
                continue
            usage = ev.get("usage")
            if isinstance(usage, Mapping):
                cached_tokens = int(usage.get("prompt_tokens_details", {}).get("cached_tokens", 0))
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    eval_tokens = int(usage["completion_tokens"])
            choices = ev.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            c0 = choices[0]
            if not isinstance(c0, Mapping):
                continue
            if c0.get("finish_reason") is not None:
                finish_reason = str(c0["finish_reason"])
            delta = c0.get("delta")
            if not isinstance(delta, Mapping):
                continue

            content = delta.get("content")
            thinking = delta.get("reasoning") or delta.get("reasoning_content")
            raw_tcs = delta.get("tool_calls")

            if raw_tcs and isinstance(raw_tcs, list):
                for tc in raw_tcs:
                    if not isinstance(tc, Mapping):
                        continue
                    idx = int(tc.get("index", len(accum_tool_calls)))
                    slot = accum_tool_calls.setdefault(
                        idx,
                        {
                            "id": str(tc.get("id") or f"call_{idx}"),
                            "index": idx,
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function")
                    if isinstance(fn, Mapping):
                        if fn.get("name"):
                            slot["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += str(fn["arguments"])

            if content or thinking:
                if t_first_ns is None:
                    t_first_ns = time.perf_counter_ns()
                msg_chunk: dict[str, Any] = {
                    "role": "assistant",
                    "content": str(content) if content else "",
                }
                if thinking:
                    msg_chunk["thinking"] = str(thinking)
                yield {
                    "model": req_model,
                    "created_at": _iso_utc_now(),
                    "message": msg_chunk,
                    "done": False,
                }

        if accum_tool_calls:
            ordered = [accum_tool_calls[k] for k in sorted(accum_tool_calls)]
            if t_first_ns is None:
                t_first_ns = time.perf_counter_ns()
            yield {
                "model": req_model,
                "created_at": _iso_utc_now(),
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": _openai_tool_calls_to_ollama(ordered),
                },
                "done": False,
            }

        t_end_ns = time.perf_counter_ns()
        total_ns = max(0, t_end_ns - t0_ns)
        prompt_ns = max(0, (t_first_ns - t0_ns) if t_first_ns is not None else total_ns)
        eval_ns = max(0, total_ns - prompt_ns)
        yield {
            "model": req_model,
            "created_at": _iso_utc_now(),
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": _map_ollama_done_reason(finish_reason),
            "total_duration": total_ns,
            "load_duration": 0,
            "prompt_eval_count": prompt_tokens,
            "prompt_eval_cached_count": cached_tokens,
            "prompt_eval_duration": prompt_ns,
            "eval_count": eval_tokens,
            "eval_duration": eval_ns,
        }
    finally:
        close_fn = getattr(it, "close", None)
        if callable(close_fn):
            close_fn()
        if on_complete is not None:
            on_complete()


def _iter_ollama_generate_ndjson(
    req_model: str,
    sse_events: Iterable[dict[str, Any]],
    *,
    is_text_completion: bool,
    t0_ns: int,
    on_complete: Callable[[], None] | None = None,
) -> Iterator[dict[str, Any]]:
    """Translate OpenAI chat or text-completion SSE events into Ollama `/api/generate` NDJSON frames."""
    prompt_tokens = 0
    cached_tokens = 0
    eval_tokens = 0
    finish_reason: str | None = None
    t_first_ns: int | None = None
    it = iter(sse_events)
    try:
        for ev in it:
            if not isinstance(ev, Mapping):
                continue
            usage = ev.get("usage")
            if isinstance(usage, Mapping):
                cached_tokens = int(usage.get("prompt_tokens_details", {}).get("cached_tokens", 0))
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    eval_tokens = int(usage["completion_tokens"])
            choices = ev.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            c0 = choices[0]
            if not isinstance(c0, Mapping):
                continue
            if c0.get("finish_reason") is not None:
                finish_reason = str(c0["finish_reason"])
            if is_text_completion:
                text_part = c0.get("text")
                thinking_part = None
            else:
                delta = c0.get("delta")
                if not isinstance(delta, Mapping):
                    continue
                text_part = delta.get("content")
                thinking_part = delta.get("reasoning") or delta.get("reasoning_content")
            if text_part or thinking_part:
                if t_first_ns is None:
                    t_first_ns = time.perf_counter_ns()
                frame: dict[str, Any] = {
                    "model": req_model,
                    "created_at": _iso_utc_now(),
                    "response": str(text_part) if text_part else "",
                    "done": False,
                }
                if thinking_part:
                    frame["thinking"] = str(thinking_part)
                yield frame

        t_end_ns = time.perf_counter_ns()
        total_ns = max(0, t_end_ns - t0_ns)
        prompt_ns = max(0, (t_first_ns - t0_ns) if t_first_ns is not None else total_ns)
        eval_ns = max(0, total_ns - prompt_ns)
        yield {
            "model": req_model,
            "created_at": _iso_utc_now(),
            "response": "",
            "done": True,
            "done_reason": _map_ollama_done_reason(finish_reason),
            "total_duration": total_ns,
            "load_duration": 0,
            "prompt_eval_count": prompt_tokens,
            "prompt_eval_cached_count": cached_tokens,
            "prompt_eval_duration": prompt_ns,
            "eval_count": eval_tokens,
            "eval_duration": eval_ns,
        }
    finally:
        close_fn = getattr(it, "close", None)
        if callable(close_fn):
            close_fn()
        if on_complete is not None:
            on_complete()


def _format_ollama_chat_nonstream(
    req_model: str,
    oai_payload: Mapping[str, Any],
    *,
    t0_ns: int,
) -> dict[str, Any]:
    choices = oai_payload.get("choices") or []
    c0 = choices[0] if choices and isinstance(choices[0], Mapping) else {}
    oai_msg = c0.get("message") if isinstance(c0.get("message"), Mapping) else {}
    usage = oai_payload.get("usage") if isinstance(oai_payload.get("usage"), Mapping) else {}

    msg_out: dict[str, Any] = {
        "role": "assistant",
        "content": str(oai_msg.get("content") or ""),
    }
    reasoning = oai_msg.get("reasoning") or oai_msg.get("reasoning_content")
    if reasoning:
        msg_out["thinking"] = str(reasoning)
    raw_tcs = oai_msg.get("tool_calls")
    if isinstance(raw_tcs, list) and raw_tcs:
        msg_out["tool_calls"] = _openai_tool_calls_to_ollama(raw_tcs)

    total_ns = max(0, time.perf_counter_ns() - t0_ns)
    return {
        "model": req_model,
        "created_at": _iso_utc_now(),
        "message": msg_out,
        "done": True,
        "done_reason": _map_ollama_done_reason(c0.get("finish_reason")),
        "total_duration": total_ns,
        "load_duration": 0,
        "prompt_eval_count": int(usage.get("prompt_tokens", 0) or 0),
        "prompt_eval_cached_count": int(usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)),
        "prompt_eval_duration": 0,
        "eval_count": int(usage.get("completion_tokens", 0) or 0),
        "eval_duration": total_ns,
    }


def _format_ollama_generate_nonstream(
    req_model: str,
    oai_payload: Mapping[str, Any],
    *,
    is_text_completion: bool,
    t0_ns: int,
) -> dict[str, Any]:
    choices = oai_payload.get("choices") or []
    c0 = choices[0] if choices and isinstance(choices[0], Mapping) else {}
    usage = oai_payload.get("usage") if isinstance(oai_payload.get("usage"), Mapping) else {}
    if is_text_completion:
        text_val = str(c0.get("text") or "")
        reasoning = None
    else:
        oai_msg = c0.get("message") if isinstance(c0.get("message"), Mapping) else {}
        text_val = str(oai_msg.get("content") or "")
        reasoning = oai_msg.get("reasoning") or oai_msg.get("reasoning_content")

    total_ns = max(0, time.perf_counter_ns() - t0_ns)
    out: dict[str, Any] = {
        "model": req_model,
        "created_at": _iso_utc_now(),
        "response": text_val,
        "done": True,
        "done_reason": _map_ollama_done_reason(c0.get("finish_reason")),
        "total_duration": total_ns,
        "load_duration": 0,
        "prompt_eval_count": int(usage.get("prompt_tokens", 0) or 0),
        "prompt_eval_cached_count": int(usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)),
        "prompt_eval_duration": 0,
        "eval_count": int(usage.get("completion_tokens", 0) or 0),
        "eval_duration": total_ns,
    }
    if reasoning:
        out["thinking"] = str(reasoning)
    return out


def _read_ollama_json_body(handler: JsonHTTPHandler) -> dict[str, Any] | None:
    try:
        te = str(handler.headers.get("Transfer-Encoding", "")).lower()
        if "chunked" in te:
            raw_bytes = handler._read_chunked_body()
            if not raw_bytes:
                raise ValueError("Missing request body")
        else:
            raw_len = handler.headers.get("Content-Length")
            if raw_len is None:
                raise ValueError("Missing Content-Length header")
            length = int(raw_len)
            if length <= 0:
                raise ValueError("Missing request body")
            if length > int(handler.max_body_bytes):
                handler.close_connection = True
                raise _PayloadTooLargeError(
                    f"Request body ({length} bytes) exceeds limit ({handler.max_body_bytes} bytes)"
                )
            raw_bytes = handler._read_exact(length)
        req = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(req, dict):
            raise ValueError("JSON body must be an object")
        return req
    except _PayloadTooLargeError as exc:
        handler.close_connection = True
        _send_ollama_json(handler, 413, {"error": str(exc)})
        return None
    except Exception as exc:
        _send_ollama_json(handler, 400, {"error": f"Invalid JSON request: {exc}"})
        return None


def _handle_empty_lifecycle_probe(
    req_model: str,
    target_obj: Any,
    *,
    action: KeepAliveAction,
    keep_alive_sec: float | None,
    is_chat: bool,
) -> dict[str, Any]:
    """Handle Ollama's empty-messages / empty-prompt preload or immediate-unload probe."""
    t0_ns = time.perf_counter_ns()
    lc = _unwrap_lifecycle(target_obj)
    if action == "unload":
        if lc is not None:
            lc.evict_now()
        done_reason = "unload"
    else:
        _apply_keep_alive_pre(target_obj, action, keep_alive_sec)
        if lc is not None and callable(getattr(lc, "ensure_loaded", None)):
            lc.ensure_loaded()
        done_reason = "load"
    elapsed_ns = max(0, time.perf_counter_ns() - t0_ns)
    if is_chat:
        return {
            "model": req_model,
            "created_at": _iso_utc_now(),
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": done_reason,
            "total_duration": elapsed_ns,
            "load_duration": elapsed_ns if done_reason == "load" else 0,
        }
    return {
        "model": req_model,
        "created_at": _iso_utc_now(),
        "response": "",
        "done": True,
        "done_reason": done_reason,
        "total_duration": elapsed_ns,
        "load_duration": elapsed_ns if done_reason == "load" else 0,
    }


def attach_ollama_routes(
    handler_cls: type[JsonHTTPHandler],
    *,
    chat_adapter: Any | None = None,
    embedding_engine: Any | None = None,
    embedding_model_name: str | None = None,
    embedding_default_mode: str | None = None,
    chat_engines: Mapping[str, Any] | None = None,
    embedding_engines: Mapping[str, Any] | None = None,
    default_chat_model: str | None = None,
    default_embedding_model: str | None = None,
    model_aliases: Mapping[str, str] | None = None,
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> type[JsonHTTPHandler]:
    """Attach Ollama-compatible REST routes onto any `fast_shared.server` handler class."""
    chat_map: dict[str, Any] = dict(chat_engines or {})
    if chat_adapter is not None:
        cid = str(getattr(chat_adapter, "model_name", "fast-chat"))
        chat_map.setdefault(cid, chat_adapter)
        if default_chat_model is None:
            default_chat_model = cid

    emb_map: dict[str, Any] = dict(embedding_engines or {})
    if embedding_engine is not None:
        eid = str(embedding_model_name or getattr(embedding_engine, "model_name", "fast-embedding"))
        emb_map.setdefault(eid, embedding_engine)
        if default_embedding_model is None:
            default_embedding_model = eid

    chat_locks: dict[str, threading.Lock] = {
        mid: get_engine_lock(getattr(obj, "engine", obj))
        for mid, obj in chat_map.items()
    }
    emb_locks: dict[str, threading.Lock] = {
        mid: get_engine_lock(eng)
        for mid, eng in emb_map.items()
    }
    aliases = dict(model_aliases or {})
    meta_map = dict(model_metadata or {})

    class OllamaAugmentedHandler(handler_cls):  # type: ignore[valid-type, misc]
        def _send_ollama_root(self, *, head_only: bool = False) -> None:
            body = b"Ollama is running"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head_only:
                self.wfile.write(body)

        def do_HEAD(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            if clean_path == "/":
                self._send_ollama_root(head_only=True)
                return
            if clean_path.startswith("/api/blobs/"):
                self.send_response(501)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            parent_head = getattr(super(), "do_HEAD", None)
            if callable(parent_head):
                parent_head()
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            if clean_path == "/":
                self._send_ollama_root(head_only=False)
                return
            if clean_path == "/api/version":
                _send_ollama_json(
                    self,
                    200,
                    {
                        "version": OLLAMA_COMPAT_VERSION,
                        "full_silicon_version": FULL_SILICON_SERVER_VERSION,
                    },
                )
                return
            if clean_path == "/api/tags":
                _send_ollama_json(
                    self,
                    200,
                    build_ollama_tags_payload(
                        chat_engines=chat_map,
                        embedding_engines=emb_map,
                        model_metadata=meta_map,
                    ),
                )
                return
            if clean_path == "/api/ps":
                _send_ollama_json(
                    self,
                    200,
                    build_ollama_ps_payload(
                        chat_engines=chat_map,
                        embedding_engines=emb_map,
                        model_metadata=meta_map,
                    ),
                )
                return
            super().do_GET()

        def do_DELETE(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            if clean_path == "/api/delete":
                self.close_connection = True
                _send_ollama_json(
                    self,
                    501,
                    {
                        "error": (
                            "Model deletion (`/api/delete`) is not supported by Full Silicon; "
                            "manage local model artifacts via package directories."
                        )
                    },
                    extra_headers={"Connection": "close"},
                )
                return
            parent_del = getattr(super(), "do_DELETE", None)
            if callable(parent_del):
                parent_del()
                return
            self._send_error(404, f"Not found: {self.path}")

        def do_POST(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            if clean_path in _UNSUPPORTED_MUTATION_POST_PATHS or clean_path.startswith("/api/blobs/"):
                self.close_connection = True
                _send_ollama_json(
                    self,
                    501,
                    {
                        "error": (
                            f"Model registry mutation ({clean_path}) is not supported by Full Silicon; "
                            "install models via `<pkg> setup-weights` or `scripts/setup_all.py`."
                        )
                    },
                    extra_headers={"Connection": "close"},
                )
                return

            if clean_path not in ("/api/show", "/api/chat", "/api/generate", "/api/embed", "/api/embeddings"):
                super().do_POST()
                return

            req = _read_ollama_json_body(self)
            if req is None:
                return

            try:
                if clean_path == "/api/show":
                    raw_name = req.get("model") or req.get("name")
                    if not isinstance(raw_name, str) or not raw_name.strip():
                        raise OllamaAPIError(400, "`model` (or `name`) is required for /api/show")
                    mid, obj = _resolve_ollama_model_key(chat_map, raw_name, aliases=aliases)
                    kind: Literal["chat", "embedding"] = "chat"
                    if mid is None:
                        mid, obj = _resolve_ollama_model_key(emb_map, raw_name, aliases=aliases)
                        kind = "embedding"
                    if mid is None or obj is None:
                        raise OllamaAPIError(404, f"model '{raw_name}' not found")
                    _send_ollama_json(
                        self,
                        200,
                        build_ollama_show_payload(mid, obj, kind=kind, override=meta_map.get(mid)),
                    )
                    return

                if clean_path in ("/api/embed", "/api/embeddings"):
                    self._handle_ollama_embed(req, legacy=(clean_path == "/api/embeddings"))
                    return

                if clean_path == "/api/chat":
                    self._handle_ollama_chat(req)
                    return

                if clean_path == "/api/generate":
                    self._handle_ollama_generate(req)
                    return
            except OllamaAPIError as exc:
                hdrs = {"Retry-After": str(exc.retry_after_sec)} if exc.retry_after_sec is not None else None
                _send_ollama_json(self, exc.status, exc.to_payload(), extra_headers=hdrs)
            except _PayloadTooLargeError as exc:
                self.close_connection = True
                _send_ollama_json(self, 413, {"error": str(exc)})
            except ValueError as exc:
                _send_ollama_json(self, 400, {"error": str(exc)})
            except Exception as exc:
                if getattr(exc, "status_code", None) == 429:
                    retry_after = max(1, int(math.ceil(float(getattr(exc, "retry_after_sec", 2.0)))))
                    _send_ollama_json(
                        self,
                        429,
                        {"error": str(exc)},
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return
                _send_ollama_json(self, 500, {"error": str(exc)})

        def _handle_ollama_embed(self, req: dict[str, Any], *, legacy: bool) -> None:
            raw_model = req.get("model")
            if raw_model is not None and not isinstance(raw_model, str):
                raise OllamaAPIError(400, "`model` must be a string")
            mid, eng = _resolve_ollama_model_key(
                emb_map,
                raw_model,
                default_id=default_embedding_model,
                aliases=aliases,
            )
            if mid is None or eng is None:
                label = raw_model or "<default>"
                raise OllamaAPIError(404, f"embedding model '{label}' not found")

            action, ka_sec = parse_ollama_keep_alive(req.get("keep_alive"))
            req_model_label = str(raw_model or mid)

            if legacy:
                raw_inp = req.get("prompt")
                if raw_inp is None:
                    raise OllamaAPIError(400, "`prompt` is required for /api/embeddings")
                if not isinstance(raw_inp, str):
                    raise OllamaAPIError(400, "`prompt` must be a string")
                if raw_inp == "" and "keep_alive" in req:
                    if action == "unload":
                        _apply_keep_alive_post(eng, action)
                    else:
                        _apply_keep_alive_pre(eng, action, ka_sec)
                        lc = _unwrap_lifecycle(eng)
                        if lc is not None and callable(getattr(lc, "ensure_loaded", None)):
                            lc.ensure_loaded()
                    _send_ollama_json(self, 200, {"embedding": []})
                    return
                oai_input: str | list[str] = raw_inp
            else:
                raw_inp = req.get("input")
                if raw_inp is None:
                    if "keep_alive" in req:
                        if action == "unload":
                            _apply_keep_alive_post(eng, action)
                        else:
                            _apply_keep_alive_pre(eng, action, ka_sec)
                            lc = _unwrap_lifecycle(eng)
                            if lc is not None and callable(getattr(lc, "ensure_loaded", None)):
                                lc.ensure_loaded()
                        _send_ollama_json(
                            self,
                            200,
                            {
                                "model": req_model_label,
                                "embeddings": [],
                                "total_duration": 0,
                                "load_duration": 0,
                                "prompt_eval_count": 0,
                            },
                        )
                        return
                    raise OllamaAPIError(400, "`input` is required for /api/embed")
                if isinstance(raw_inp, str):
                    oai_input = [raw_inp]
                elif isinstance(raw_inp, list) and all(isinstance(x, str) for x in raw_inp):
                    oai_input = list(raw_inp)
                else:
                    raise OllamaAPIError(400, "`input` must be a string or list of strings")

            _apply_keep_alive_pre(eng, action, ka_sec)
            oai_req: dict[str, Any] = {"model": mid, "input": oai_input, "encoding_format": "float"}
            if req.get("dimensions") is not None:
                oai_req["dimensions"] = req["dimensions"]

            t0_ns = time.perf_counter_ns()
            try:
                status, payload = run_embedding_request(
                    eng,
                    oai_req,
                    model_name=mid,
                    default_mode=embedding_default_mode,
                    lock=emb_locks[mid],
                )
            finally:
                _apply_keep_alive_post(eng, action)

            if status != 200:
                err_msg = (
                    payload.get("error", {}).get("message", "Embedding error")
                    if isinstance(payload, Mapping)
                    else "Embedding error"
                )
                raise OllamaAPIError(status, str(err_msg))

            data_rows = payload.get("data") or []
            vecs = [row.get("embedding", []) for row in data_rows if isinstance(row, Mapping)]
            if legacy:
                _send_ollama_json(self, 200, {"embedding": vecs[0] if vecs else []})
                return
            total_ns = max(0, time.perf_counter_ns() - t0_ns)
            usage = payload.get("usage") if isinstance(payload.get("usage"), Mapping) else {}
            _send_ollama_json(
                self,
                200,
                {
                    "model": req_model_label,
                    "embeddings": vecs,
                    "total_duration": total_ns,
                    "load_duration": 0,
                    "prompt_eval_count": int(usage.get("prompt_tokens", 0) or 0),
                },
            )

        def _handle_ollama_chat(self, req: dict[str, Any]) -> None:
            raw_model = req.get("model")
            if raw_model is not None and not isinstance(raw_model, str):
                raise OllamaAPIError(400, "`model` must be a string")
            mid, obj = _resolve_ollama_model_key(
                chat_map,
                raw_model,
                default_id=default_chat_model,
                aliases=aliases,
            )
            if mid is None or obj is None:
                label = raw_model or "<default>"
                raise OllamaAPIError(404, f"model '{label}' not found")

            req_model_label = str(raw_model or mid)
            action, ka_sec = parse_ollama_keep_alive(req.get("keep_alive"))
            stream = bool(req.get("stream", True))

            raw_msgs = req.get("messages")
            if raw_msgs is None or (isinstance(raw_msgs, list) and len(raw_msgs) == 0):
                probe = _handle_empty_lifecycle_probe(
                    req_model_label,
                    obj,
                    action=action,
                    keep_alive_sec=ka_sec,
                    is_chat=True,
                )
                if stream:
                    _send_ollama_ndjson(self, [probe])
                else:
                    _send_ollama_json(self, 200, probe)
                return

            if not isinstance(raw_msgs, list):
                raise OllamaAPIError(400, "`messages` must be a list")

            oai_msgs = _convert_ollama_messages_to_openai(raw_msgs)
            oai_req: dict[str, Any] = {
                "model": mid,
                "messages": oai_msgs,
                "stream": stream,
            }
            if stream:
                oai_req["stream_options"] = {"include_usage": True}
            _translate_ollama_options_and_format(req, oai_req)

            _apply_keep_alive_pre(obj, action, ka_sec)
            t0_ns = time.perf_counter_ns()
            _set_openai_response_headers(None)
            dispatched_stream = False
            try:
                status, payload, is_sse = dispatch_chat_completion(
                    obj,
                    oai_req,
                    model_name=mid,
                    lock=chat_locks[mid],
                )
                resp_headers = _pop_openai_response_headers()
                if status != 200:
                    err_msg = (
                        payload.get("error", {}).get("message", "Chat completion error")
                        if isinstance(payload, Mapping)
                        else "Chat completion error"
                    )
                    retry_after = (
                        payload.get("error", {}).get("retry_after_sec")
                        if isinstance(payload, Mapping)
                        else None
                    )
                    raise OllamaAPIError(
                        status,
                        str(err_msg),
                        retry_after_sec=(int(retry_after) if retry_after is not None else None),
                    )
                if is_sse:
                    dispatched_stream = True
                    ndjson_iter = _iter_ollama_chat_ndjson(
                        req_model_label,
                        payload,  # type: ignore[arg-type]
                        t0_ns=t0_ns,
                        on_complete=(lambda: _apply_keep_alive_post(obj, action)),
                    )
                    _send_ollama_ndjson(self, ndjson_iter, extra_headers=resp_headers)
                else:
                    out = _format_ollama_chat_nonstream(req_model_label, payload, t0_ns=t0_ns)  # type: ignore[arg-type]
                    _send_ollama_json(self, 200, out, extra_headers=resp_headers)
            finally:
                _pop_openai_response_headers()
                if not dispatched_stream:
                    _apply_keep_alive_post(obj, action)

        def _handle_ollama_generate(self, req: dict[str, Any]) -> None:
            raw_model = req.get("model")
            if raw_model is not None and not isinstance(raw_model, str):
                raise OllamaAPIError(400, "`model` must be a string")
            mid, obj = _resolve_ollama_model_key(
                chat_map,
                raw_model,
                default_id=default_chat_model,
                aliases=aliases,
            )
            if mid is None or obj is None:
                label = raw_model or "<default>"
                raise OllamaAPIError(404, f"model '{label}' not found")

            req_model_label = str(raw_model or mid)
            action, ka_sec = parse_ollama_keep_alive(req.get("keep_alive"))
            stream = bool(req.get("stream", True))
            prompt = req.get("prompt")
            images = req.get("images")

            suffix = req.get("suffix")
            if suffix is not None and (images or req.get("system")):
                raise OllamaAPIError(400, "suffix requires a plain text prompt")
            if (prompt is None or prompt == "") and not images and suffix is None:
                probe = _handle_empty_lifecycle_probe(
                    req_model_label,
                    obj,
                    action=action,
                    keep_alive_sec=ka_sec,
                    is_chat=False,
                )
                if stream:
                    _send_ollama_ndjson(self, [probe])
                else:
                    _send_ollama_json(self, 200, probe)
                return

            if prompt is None:
                prompt = ""
            if not isinstance(prompt, str):
                raise OllamaAPIError(400, "`prompt` must be a string")

            is_raw = bool(req.get("raw", False))
            has_images = isinstance(images, list) and len(images) > 0
            if images is not None and not isinstance(images, list):
                raise OllamaAPIError(400, "`images` must be a list of base64 strings")

            _apply_keep_alive_pre(obj, action, ka_sec)
            t0_ns = time.perf_counter_ns()
            _set_openai_response_headers(None)
            dispatched_stream = False
            try:
                if (is_raw or suffix is not None) and not has_images:
                    oai_req: dict[str, Any] = {
                        "model": mid,
                        "prompt": prompt,
                        "stream": stream,
                        "use_chat_template": False,
                        "suffix": suffix,
                    }
                    if stream:
                        oai_req["stream_options"] = {"include_usage": True}
                    _translate_ollama_options_and_format(req, oai_req)
                    status, payload, is_sse = dispatch_completion(
                        obj,
                        oai_req,
                        model_name=mid,
                        lock=chat_locks[mid],
                    )
                    is_text_completion = True
                else:
                    msgs: list[dict[str, Any]] = []
                    sys_text = req.get("system")
                    if isinstance(sys_text, str) and sys_text:
                        msgs.append({"role": "system", "content": sys_text})
                    user_msg: dict[str, Any] = {"role": "user", "content": prompt}
                    if has_images:
                        user_msg["images"] = images
                    msgs.append(user_msg)
                    oai_msgs = _convert_ollama_messages_to_openai(msgs)
                    oai_req = {
                        "model": mid,
                        "messages": oai_msgs,
                        "stream": stream,
                    }
                    if stream:
                        oai_req["stream_options"] = {"include_usage": True}
                    _translate_ollama_options_and_format(req, oai_req)
                    status, payload, is_sse = dispatch_chat_completion(
                        obj,
                        oai_req,
                        model_name=mid,
                        lock=chat_locks[mid],
                    )
                    is_text_completion = False

                resp_headers = _pop_openai_response_headers()
                if status != 200:
                    err_msg = (
                        payload.get("error", {}).get("message", "Generation error")
                        if isinstance(payload, Mapping)
                        else "Generation error"
                    )
                    retry_after = (
                        payload.get("error", {}).get("retry_after_sec")
                        if isinstance(payload, Mapping)
                        else None
                    )
                    raise OllamaAPIError(
                        status,
                        str(err_msg),
                        retry_after_sec=(int(retry_after) if retry_after is not None else None),
                    )
                if is_sse:
                    dispatched_stream = True
                    ndjson_iter = _iter_ollama_generate_ndjson(
                        req_model_label,
                        payload,  # type: ignore[arg-type]
                        is_text_completion=is_text_completion,
                        t0_ns=t0_ns,
                        on_complete=(lambda: _apply_keep_alive_post(obj, action)),
                    )
                    _send_ollama_ndjson(self, ndjson_iter, extra_headers=resp_headers)
                else:
                    out = _format_ollama_generate_nonstream(
                        req_model_label,
                        payload,  # type: ignore[arg-type]
                        is_text_completion=is_text_completion,
                        t0_ns=t0_ns,
                    )
                    _send_ollama_json(self, 200, out, extra_headers=resp_headers)
            finally:
                _pop_openai_response_headers()
                if not dispatched_stream:
                    _apply_keep_alive_post(obj, action)

    OllamaAugmentedHandler.__name__ = f"Ollama{handler_cls.__name__}"
    return OllamaAugmentedHandler


__all__ = [
    "FULL_SILICON_SERVER_VERSION",
    "OLLAMA_COMPAT_VERSION",
    "OllamaAPIError",
    "attach_ollama_routes",
    "build_ollama_ps_payload",
    "build_ollama_show_payload",
    "build_ollama_tags_payload",
    "parse_ollama_keep_alive",
]
