#!/usr/bin/env python3
"""Two-stage Base M5 benchmark harness for OCR-9 (Gov-Doc, PureDocBench, VRDU/CORD/ExtractBench KIE).

Stage A (shortest-first gate, ~8-10 min):
  Paired ABBA (`off -> on -> on -> off`) comparing `FastOCR(backend="auto", region_routing=False|True)`
  on `us_gov_ocr(31)`, `olmocr_bench(42)`, and `omnidocbench_en(24)` plus an explicit raster-only
  `ocr_images` breakdown on PDF suites so native-PDF bypass speedups are never conflated with
  ANE-prose + VLM-crop region routing speedups. Promotes `region_routing=True` to default ONLY when
  combined E2E speedup >= 1.25x AND quality delta >= 0.0 across all three required suites.

Stage B (Tier-2 sweep, ~35-50 min):
  - Gov/Legal OCR via `OvisOCR3-8bit` (`FastOCR(backend="auto")`): `us_gov_ocr(31)`, `doclaynet_gov(90)`,
    `puredocbench_legal_gov(72, clean)` (plus optional `real` track).
  - Visual JSON KIE (`llguidance` + `field_boxes` + `logprob_confidence="auto"` + W4A8 MPP on 4-bit):
    `vrdu_ad_buy(100)`, `vrdu_registration(100)`, `cord_v2(100)`, and `extractbench` (cleanly skipped
    as `skipped_missing_pdfs` when PDFs are not staged locally, and run seamlessly if staged).
  - Validation Gate 1: `fast_ocr.table_qa.audit_table_alignment` row-to-cell alignment and printed
    subtotal / horizontal balance verification on every predicted OCR page.
  - Validation Gate 2: zero-MLX `AppleVisionOCR(output_format="text")` vs `output_format="markdown"`
    missing-ToUnicode PDF recovery tracking (latency, text recovery, and false pipe-table detections).
  - Deterministic per-category / per-source error taxonomy across all suites.

Top-level imports are strictly zero-MLX so `--dry-run` and pure-CPU unit tests run without Metal.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import gc
import io
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import time
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from fast_ocr.paths import inspect_ocr_model_dir, resolve_ocr_model_dir
from fast_ocr.table_qa import audit_table_alignment, parse_tables_from_text
from fast_shared.outcome_eval import (
    evaluate_cord_v2,
    evaluate_doclaynet_gov,
    evaluate_olmocr_bench,
    evaluate_omnidocbench,
    evaluate_puredocbench,
    evaluate_structured_extraction,
    evaluate_us_gov_ocr,
    evaluate_vrdu,
    load_cord_v2,
    load_doclaynet_gov,
    load_extractbench,
    load_lockfile,
    load_olmocr_bench,
    load_omnidocbench_en,
    load_puredocbench_legal_gov,
    load_us_gov_ocr,
    load_vrdu,
    resolve_cache_dir,
)
from fast_shared.outcome_eval.ocr import content_repeat_rate as repeat_4gram_rate
from fast_shared.outcome_eval.ocr import (
    _strip_tables_and_images_for_prose,
    normalize_ocr_text,
    normalized_edit_distance,
)
from fast_shared.outcome_eval.structured import validate_against_jsonschema

_LOCK_PATH = "/tmp/m4_gpu_validation.lock"

STAGE_A_DEFAULT_SUITES: tuple[str, ...] = ("us_gov_ocr", "olmocr_bench", "omnidocbench_en")
STAGE_B_DEFAULT_OCR_SUITES: tuple[str, ...] = ("us_gov_ocr", "doclaynet_gov", "puredocbench_legal_gov")
STAGE_B_DEFAULT_KIE_SUITES: tuple[str, ...] = ("vrdu_ad_buy", "vrdu_registration", "cord_v2", "extractbench")

KIE_MODEL_ALIASES: dict[str, tuple[str, ...]] = {
    "qwen3.5-4b-optiq": ("mlx-community/Qwen3.5-4B-OptiQ-4bit",),
    "qwen3.5-4b-bf16": ("Qwen/Qwen3.5-4B",),
    "qwen3.5-4b": ("mlx-community/Qwen3.5-4B-OptiQ-4bit", "Qwen/Qwen3.5-4B"),
    "qwen3.5-9b-optiq": ("mlx-community/Qwen3.5-9B-OptiQ-4bit",),
    "qwen3.5-9b": ("mlx-community/Qwen3.5-9B-OptiQ-4bit",),
    "nuextract3": ("numind/NuExtract3-mlx-4bits", "mlx-community/NuExtract3-bf16"),
    "nuextract": ("numind/NuExtract3-mlx-4bits", "mlx-community/NuExtract3-bf16"),
    "ovisocr3": ("ovisocr3",),
    "ovis3": ("ovisocr3",),
}

_VISION_KEY_PREFIXES: tuple[str, ...] = (
    "visual.",
    "model.visual.",
    "vision_tower.",
    "model.vision_tower.",
    "vision_model.",
    "model.vision_model.",
)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _sanitize_path_for_receipt(path_or_str: str | Path | None) -> str | None:
    """Replace user home directory prefix with `$HOME` so committed receipts pass leak-check."""
    if path_or_str is None:
        return None
    raw = str(path_or_str)
    home_str = str(Path.home())
    if home_str and home_str in raw:
        raw = raw.replace(home_str, "$HOME")
    return raw


def _sanitize_receipt_obj(obj: Any) -> Any:
    """Recursively scrub local user home directory prefixes from receipt dicts/lists/strings."""
    if isinstance(obj, str):
        return _sanitize_path_for_receipt(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_receipt_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_receipt_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_receipt_obj(v) for v in obj]
    return obj


def _strip_json_fences(raw: str) -> str:
    s = (raw or "").strip()
    m = _JSON_FENCE_RE.match(s)
    return m.group(1).strip() if m else s


def _bytes_to_pil(raw: bytes) -> Any:
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def _mx_sync() -> None:
    try:
        import mlx.core as mx

        if hasattr(mx, "synchronize"):
            mx.synchronize()
    except Exception:
        pass


def _mx_reset_peak() -> None:
    try:
        import mlx.core as mx

        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    except Exception:
        pass


def _mx_peak_gb() -> float:
    try:
        import mlx.core as mx

        if hasattr(mx, "get_peak_memory"):
            return round(float(mx.get_peak_memory()) / 1e9, 4)
    except Exception:
        pass
    return 0.0


@contextmanager
def _gpu_validation_lock() -> Iterator[None]:
    """Serialize heavy GPU/ANE workloads via flock, honoring both M4 and fast-silicon lock env flags."""
    if os.environ.get("M4_GPU_LOCK_HELD") == "1" or os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1":
        yield
        return
    import fcntl

    fd = os.open(_LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        prev_m4 = os.environ.get("M4_GPU_LOCK_HELD")
        prev_fs = os.environ.get("FAST_SILICON_GPU_LOCK_HELD")
        os.environ["M4_GPU_LOCK_HELD"] = "1"
        os.environ["FAST_SILICON_GPU_LOCK_HELD"] = "1"
        try:
            yield
        finally:
            if prev_m4 is None:
                os.environ.pop("M4_GPU_LOCK_HELD", None)
            else:
                os.environ["M4_GPU_LOCK_HELD"] = prev_m4
            if prev_fs is None:
                os.environ.pop("FAST_SILICON_GPU_LOCK_HELD", None)
            else:
                os.environ["FAST_SILICON_GPU_LOCK_HELD"] = prev_fs
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def inspect_safetensors_vision_keys(model_dir: Path | str) -> dict[str, Any]:
    """Read binary `.safetensors` headers (stdlib only, zero MLX) to verify real vision weights on disk."""
    root = Path(model_dir).expanduser().resolve()
    shards = sorted(p for p in root.glob("*.safetensors") if p.is_file())
    total_keys = 0
    vision_keys = 0
    parse_errors: list[str] = []

    for sp in shards:
        try:
            with sp.open("rb") as fh:
                hdr_len_bytes = fh.read(8)
                if len(hdr_len_bytes) < 8:
                    parse_errors.append(f"{sp.name}: truncated header length")
                    continue
                (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
                if hdr_len <= 0 or hdr_len > 128 * 1024 * 1024:
                    parse_errors.append(f"{sp.name}: invalid header length {hdr_len}")
                    continue
                hdr_raw = fh.read(hdr_len)
                if len(hdr_raw) < hdr_len:
                    parse_errors.append(f"{sp.name}: truncated header body")
                    continue
                hdr = json.loads(hdr_raw.decode("utf-8"))
                if not isinstance(hdr, Mapping):
                    parse_errors.append(f"{sp.name}: header is not a JSON object")
                    continue
                for key in hdr.keys():
                    if key == "__metadata__":
                        continue
                    total_keys += 1
                    if any(str(key).startswith(pfx) for pfx in _VISION_KEY_PREFIXES):
                        vision_keys += 1
        except Exception as exc:
            parse_errors.append(f"{sp.name}: {type(exc).__name__}: {exc}")

    return {
        "shard_count": len(shards),
        "total_tensor_keys": total_keys,
        "vision_tensor_keys": vision_keys,
        "has_vision_weights": vision_keys > 0,
        "parse_errors": parse_errors,
    }


def resolve_kie_model_spec(
    spec: str | None,
    *,
    local_files_only: bool = True,
    require_vision_weights: bool = True,
) -> dict[str, Any]:
    """Resolve a CLI `--kie-model` spec to a local snapshot without unapproved downloads.

    When `require_vision_weights=True`, inspects actual `.safetensors` headers on disk so
    text-only snapshots with stale `index.json` vision references fail cleanly at preflight.
    """
    raw = (spec or "").strip()
    low = raw.lower()
    if not raw or low in ("none", "off", "skip"):
        return {
            "requested": raw or "none",
            "available": False,
            "status": "disabled",
            "local_path": None,
            "receipt_path": None,
            "resolved_repo": None,
            "reason": "Disabled by caller",
        }

    candidates = KIE_MODEL_ALIASES.get(low, (raw,))
    errors: list[str] = []
    missing_vision_only = False
    last_vis_info: dict[str, Any] | None = None
    for cand in candidates:
        try:
            resolved = resolve_ocr_model_dir(cand, local_files_only=local_files_only)
            info = inspect_ocr_model_dir(resolved, requested=cand)
            if not info.get("complete"):
                errors.append(f"{cand}: incomplete snapshot")
                continue
            vis_info = inspect_safetensors_vision_keys(resolved)
            last_vis_info = vis_info
            if require_vision_weights and not vis_info["has_vision_weights"]:
                missing_vision_only = True
                errors.append(
                    f"{cand}: text-only .safetensors on disk "
                    f"(0 vision keys out of {vis_info['total_tensor_keys']} tensor keys across {vis_info['shard_count']} shard(s))"
                )
                continue
            return {
                "requested": raw,
                "available": True,
                "status": "ready",
                "local_path": str(resolved),
                "receipt_path": _sanitize_path_for_receipt(resolved),
                "resolved_repo": cand,
                "model_type": info.get("model_type"),
                "quantization": info.get("quantization"),
                "resolved_preset": info.get("resolved_preset"),
                "safetensors_vision_check": vis_info,
                "reason": None,
            }
        except Exception as exc:
            errors.append(f"{cand}: {type(exc).__name__}: {exc}")

    return {
        "requested": raw,
        "available": False,
        "status": "missing_vision_weights" if missing_vision_only else "missing_local_model",
        "local_path": None,
        "receipt_path": None,
        "resolved_repo": candidates[0] if candidates else raw,
        "safetensors_vision_check": last_vis_info,
        "reason": "; ".join(errors) if errors else "Not found in local cache",
    }


def _atomic_write_receipt(
    report: Mapping[str, Any],
    out_path: Path | None,
    md_out_path: Path | None = None,
) -> None:
    """Atomically flush sanitized JSON (and optional Markdown) checkpoint receipts to disk."""
    if out_path is None and md_out_path is None:
        return
    clean_report = _sanitize_receipt_obj(report)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
        tmp_p = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(clean_report, indent=2, ensure_ascii=True) + "\n")
            os.replace(tmp_p, out_path)
        except Exception:
            tmp_p.unlink(missing_ok=True)
            raise
    if md_out_path is not None:
        md_out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{md_out_path.name}.", suffix=".tmp", dir=str(md_out_path.parent))
        tmp_p = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(render_markdown_receipt(clean_report))
            os.replace(tmp_p, md_out_path)
        except Exception:
            tmp_p.unlink(missing_ok=True)
            raise


def build_staging_status(
    *,
    cache_dir: Path,
    lock: Mapping[str, Any],
    max_items: int | None = None,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Build explicit offline staging status for `nuextract3`, `qwen3.5-4b-optiq`, and `extractbench` receipts."""
    nu_spec = resolve_kie_model_spec("nuextract3", local_files_only=local_files_only, require_vision_weights=True)
    nu_status = "staged_locally" if nu_spec.get("available") else "not_staged_locally"

    q4_spec = resolve_kie_model_spec("qwen3.5-4b-optiq", local_files_only=local_files_only, require_vision_weights=True)
    if q4_spec.get("available"):
        q4_status = "staged_locally"
    elif q4_spec.get("status") == "missing_vision_weights":
        q4_status = "text_only_no_vision_weights_on_disk"
    else:
        q4_status = "not_staged_locally"

    eb_status = "skipped_missing_pdfs (0/0)"
    try:
        eb_items = _load_suite_items(
            "extractbench",
            cache_dir=cache_dir,
            lock=lock,
            max_items=max_items,
            local_files_only=local_files_only,
        )
        eb_ready = inspect_extractbench_readiness(eb_items, cache_dir)
        if eb_ready["status"] == "ready":
            eb_status = f"ready ({eb_ready['staged_pdfs']}/{eb_ready['total_items']})"
        else:
            eb_status = f"{eb_ready['status']} ({eb_ready['staged_pdfs']}/{eb_ready['total_items']})"
    except Exception:
        eb_status = "skipped_missing_metadata (0/0)"

    return {
        "local_files_only": bool(local_files_only),
        "nuextract3": nu_status,
        "qwen3.5-4b-optiq": q4_status,
        "extractbench": eb_status,
    }


def inspect_extractbench_readiness(
    items: Sequence[Mapping[str, Any]],
    cache_dir: Path,
) -> dict[str, Any]:
    """Check whether ExtractBench PDF files referenced by `items` are staged locally."""
    eb_root = Path(cache_dir) / "extractbench"
    ready_items: list[dict[str, Any]] = []
    missing_ids: list[str] = []
    for it in items:
        pdf_rel = str(it.get("pdf") or "").strip()
        pdf_p = (eb_root / pdf_rel) if pdf_rel else None
        if pdf_p is not None and pdf_p.is_file():
            ready_items.append({**dict(it), "pdf_path": str(pdf_p)})
        else:
            missing_ids.append(str(it.get("id") or pdf_rel or "unknown"))

    n_total = len(items)
    n_ready = len(ready_items)
    if n_total == 0:
        status = "empty"
    elif n_ready == 0:
        status = "skipped_missing_pdfs"
    elif n_ready < n_total:
        status = "partial_pdfs"
    else:
        status = "ready"
    return {
        "status": status,
        "total_items": n_total,
        "staged_pdfs": n_ready,
        "missing_pdfs": len(missing_ids),
        "sample_missing_ids": missing_ids[:10],
        "ready_items": ready_items,
    }


def build_cord_v2_prompt(schema: Mapping[str, Any]) -> str:
    compact = json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
    return (
        "Extract the receipt fields from this image as a single valid JSON object conforming strictly to "
        f"the following JSON Schema. Omit or set null for fields not visible on the receipt. Output ONLY JSON.\n"
        f"Schema: {compact}"
    )


def build_vrdu_prompt(schema: Mapping[str, Any], corpus_label: str) -> str:
    compact = json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
    return (
        f"Extract the {corpus_label} fields visible on this document page as a single valid JSON object "
        f"conforming strictly to the following JSON Schema. Omit or set null for fields not visible on this page. "
        f"Output ONLY JSON.\nSchema: {compact}"
    )


def build_extractbench_prompt(schema: Mapping[str, Any]) -> str:
    compact = json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
    return (
        "Extract all structured fields visible on this document page as a single valid JSON object "
        f"conforming strictly to the following JSON Schema. Use null or omit absent fields. Output ONLY JSON.\n"
        f"Schema: {compact}"
    )


def summarize_table_qa(
    predictions: Sequence[str],
    *,
    item_ids: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    tolerance: float = 0.02,
    sample_limit: int = 12,
) -> dict[str, Any]:
    """Run deterministic `table_qa.audit_table_alignment` across all predictions and aggregate findings."""
    n = len(predictions)
    ids = list(item_ids) if item_ids is not None else [f"item_{i}" for i in range(n)]
    cats = list(categories) if categories is not None else ["all"] * n

    issue_counts: Counter[str] = Counter()
    by_cat: dict[str, dict[str, int]] = {}
    sample_issues: list[dict[str, Any]] = []
    per_item_issues: list[list[str]] = []

    pages_with_tables = 0
    pages_clean = 0
    pages_with_issues = 0
    tables_checked = 0
    rows_checked = 0
    subtotals_verified = 0
    horizontal_rows_verified = 0

    for pred, iid, cat in zip(predictions, ids, cats):
        rep = audit_table_alignment(pred or "", tolerance=tolerance)
        tables_checked += int(rep.tables_checked)
        rows_checked += int(rep.rows_checked)
        subtotals_verified += int(rep.subtotals_verified)
        horizontal_rows_verified += int(rep.horizontal_rows_verified)
        if rep.tables_checked > 0:
            pages_with_tables += 1

        kinds_i = [iss.kind for iss in rep.issues]
        per_item_issues.append(kinds_i)
        cat_rec = by_cat.setdefault(
            str(cat),
            {
                "pages_audited": 0,
                "pages_with_tables": 0,
                "tables_checked": 0,
                "rows_checked": 0,
                "pages_with_issues": 0,
                "issue_count": 0,
                "subtotals_verified": 0,
                "horizontal_rows_verified": 0,
            },
        )
        cat_rec["pages_audited"] += 1
        if rep.tables_checked > 0:
            cat_rec["pages_with_tables"] += 1
        cat_rec["tables_checked"] += int(rep.tables_checked)
        cat_rec["rows_checked"] += int(rep.rows_checked)
        cat_rec["subtotals_verified"] += int(rep.subtotals_verified)
        cat_rec["horizontal_rows_verified"] += int(rep.horizontal_rows_verified)

        if rep.ok:
            pages_clean += 1
        else:
            pages_with_issues += 1
            cat_rec["pages_with_issues"] += 1
            cat_rec["issue_count"] += len(rep.issues)
            for iss in rep.issues:
                issue_counts[iss.kind] += 1
                if len(sample_issues) < sample_limit:
                    sample_issues.append({"item_id": str(iid), "category": str(cat), **iss.to_dict()})

    return {
        "pages_audited": n,
        "pages_with_tables": pages_with_tables,
        "pages_clean": pages_clean,
        "pages_with_issues": pages_with_issues,
        "tables_checked": tables_checked,
        "rows_checked": rows_checked,
        "subtotals_verified": subtotals_verified,
        "horizontal_rows_verified": horizontal_rows_verified,
        "total_issues": int(sum(issue_counts.values())),
        "issue_counts_by_kind": {
            "heading_with_amount": int(issue_counts.get("heading_with_amount", 0)),
            "detail_missing_amount": int(issue_counts.get("detail_missing_amount", 0)),
            "subtotal_mismatch": int(issue_counts.get("subtotal_mismatch", 0)),
            "horizontal_balance_mismatch": int(issue_counts.get("horizontal_balance_mismatch", 0)),
        },
        "by_category": by_cat,
        "sample_issues": sample_issues,
        "_per_item_issue_kinds": per_item_issues,
    }


def classify_ocr_item_errors(
    pred: str,
    *,
    score: float,
    valid: bool,
    finish_reason: str,
    table_qa_issue_kinds: Sequence[str] = (),
    repeat_rate: float | None = None,
    header_footer_leaked: bool = False,
    reading_order_sim: float | None = None,
    native_garbled_ratio: float = 0.0,
    native_control_chars: int = 0,
    fidelity_threshold: float = 0.75,
) -> list[str]:
    """Assign deterministic, mutually inspectable error taxonomy tags to one OCR prediction."""
    tags: list[str] = []
    txt = pred or ""
    rep = repeat_4gram_rate(txt) if repeat_rate is None else float(repeat_rate)

    if not txt.strip():
        tags.append("empty_output")
    if str(finish_reason) == "length":
        tags.append("truncation_length")
    if rep >= 0.15:
        tags.append("repeat_loop")

    qa_set = set(table_qa_issue_kinds)
    if "subtotal_mismatch" in qa_set or "horizontal_balance_mismatch" in qa_set:
        tags.append("subtotal_mismatch")
    if "heading_with_amount" in qa_set or "detail_missing_amount" in qa_set:
        tags.append("table_alignment_issue")

    if (float(native_garbled_ratio) >= 0.02 or int(native_control_chars) >= 50) and float(score) < fidelity_threshold:
        tags.append("missing_tounicode_garbled")
    if header_footer_leaked:
        tags.append("header_footer_leak")
    if reading_order_sim is not None and float(reading_order_sim) < 0.75:
        tags.append("reading_order_error")

    if float(score) < fidelity_threshold and (not tags or float(score) < 0.60):
        tags.append("low_text_fidelity")

    if not tags and bool(valid) and float(score) >= fidelity_threshold:
        return ["clean_pass"]
    return tags or ["low_text_fidelity"]


def classify_kie_item_errors(
    raw_output: str,
    *,
    valid: bool,
    score: float,
    finish_reason: str,
    is_json: bool,
    is_schema: bool,
    repeat_rate: float | None = None,
    fidelity_threshold: float = 0.80,
) -> list[str]:
    """Assign deterministic error taxonomy tags to one visual JSON KIE prediction."""
    tags: list[str] = []
    txt = raw_output or ""
    rep = repeat_4gram_rate(txt) if repeat_rate is None else float(repeat_rate)

    if str(finish_reason) == "length":
        tags.append("truncation_length")
    if rep >= 0.15:
        tags.append("repeat_loop")
    if not is_json:
        tags.append("json_parse_fail")
    elif not is_schema:
        tags.append("schema_validation_fail")
    else:
        try:
            parsed = json.loads(_strip_json_fences(txt))
            if isinstance(parsed, Mapping) and all(v is None or v == "" or v == [] for v in parsed.values()):
                tags.append("kie_empty_extraction")
        except Exception:
            pass

    if float(score) < fidelity_threshold:
        tags.append("kie_field_miss")

    if not tags and bool(valid) and float(score) >= fidelity_threshold:
        return ["clean_pass"]
    return tags or ["kie_field_miss"]


def aggregate_error_taxonomy(item_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate item-level taxonomy tags globally and grouped by category/source."""
    n_total = len(item_records)
    global_counts: Counter[str] = Counter()
    by_category: dict[str, dict[str, Any]] = {}

    for rec in item_records:
        cat = str(rec.get("category") or "unknown")
        tags = list(rec.get("error_tags") or [])
        score = float(rec.get("score", 0.0))
        valid = bool(rec.get("valid", False))

        entry = by_category.setdefault(
            cat,
            {
                "n_items": 0,
                "n_valid": 0,
                "_scores": [],
                "tag_counts": Counter(),
            },
        )
        entry["n_items"] += 1
        entry["n_valid"] += int(valid)
        entry["_scores"].append(score)
        for t in tags:
            global_counts[str(t)] += 1
            entry["tag_counts"][str(t)] += 1

    cat_summary: dict[str, Any] = {}
    for cat, entry in sorted(by_category.items()):
        scores = entry["_scores"]
        n_c = max(1, int(entry["n_items"]))
        t_counts = dict(sorted(entry["tag_counts"].items()))
        cat_summary[cat] = {
            "n_items": int(entry["n_items"]),
            "n_valid": int(entry["n_valid"]),
            "mean_score": round(float(np.mean(scores)) if scores else 0.0, 6),
            "clean_pass_rate": round(float(entry["tag_counts"].get("clean_pass", 0)) / float(n_c), 4),
            "tag_counts": t_counts,
        }

    return {
        "n_items": n_total,
        "clean_pass_rate": round(float(global_counts.get("clean_pass", 0)) / float(max(1, n_total)), 4),
        "tag_counts": dict(sorted(global_counts.items())),
        "by_category": cat_summary,
    }


def evaluate_region_routing_promotion(
    stage_a_suites: Mapping[str, Any],
    *,
    required_suites: Sequence[str] = STAGE_A_DEFAULT_SUITES,
    min_speedup: float = 1.25,
    min_quality_delta: float = 0.0,
) -> dict[str, Any]:
    """Evaluate OCR-9 Stage A promotion gate for `--region-routing`.

    Promotes `region_routing=True` to default ONLY when:
      1. All `required_suites` are evaluated for both `base` and `region_routing` arms.
      2. Combined E2E speedup (`sum(base_wall) / sum(rr_wall)`) >= `min_speedup` (`1.25x`).
      3. Quality delta (`rr_primary - base_primary`) >= `min_quality_delta` (`0.0`) on every required suite.
      4. At least 1 page actually routed through region routing (`+ane-regions` or `+native-splice`).
    """
    reasons: list[str] = []
    missing_suites: list[str] = []
    per_suite: dict[str, Any] = {}

    total_base_wall = 0.0
    total_rr_wall = 0.0
    total_routed_pages = 0
    total_ane_region_pages = 0
    total_native_splice_pages = 0
    total_native_bypass_pages = 0
    quality_regressions: list[str] = []

    for suite in required_suites:
        rec = stage_a_suites.get(suite)
        arms = rec.get("arms") if isinstance(rec, Mapping) else None
        if not isinstance(arms, Mapping) or "base" not in arms or "region_routing" not in arms:
            missing_suites.append(str(suite))
            continue
        base_arm = arms["base"]
        rr_arm = arms["region_routing"]
        b_wall = max(1e-6, float(base_arm.get("mean_wall_s", 0.0)))
        r_wall = max(1e-6, float(rr_arm.get("mean_wall_s", 0.0)))
        b_score = float((base_arm.get("metrics") or {}).get("primary", 0.0))
        r_score = float((rr_arm.get("metrics") or {}).get("primary", 0.0))

        speedup = b_wall / r_wall
        q_delta = r_score - b_score
        if q_delta < float(min_quality_delta):
            quality_regressions.append(f"{suite} ({q_delta * 100.0:+.3f} pp)")

        routing_counts = dict(rr_arm.get("routing_counts") or {})
        ane_reg = int(routing_counts.get("ane_regions", 0))
        nat_spl = int(routing_counts.get("native_splice", 0))
        nat_byp = int(routing_counts.get("native_bypass", 0))
        total_ane_region_pages += ane_reg
        total_native_splice_pages += nat_spl
        total_native_bypass_pages += nat_byp
        total_routed_pages += ane_reg + nat_spl

        total_base_wall += b_wall
        total_rr_wall += r_wall
        per_suite[str(suite)] = {
            "base_wall_s": round(b_wall, 3),
            "region_routing_wall_s": round(r_wall, 3),
            "e2e_speedup_x": round(speedup, 4),
            "base_primary": round(b_score, 6),
            "region_routing_primary": round(r_score, 6),
            "quality_delta": round(q_delta, 6),
            "quality_delta_pp": round(q_delta * 100.0, 3),
            "ane_regions_pages": ane_reg,
            "native_splice_pages": nat_spl,
            "native_bypass_pages": nat_byp,
        }

    combined_speedup = (total_base_wall / total_rr_wall) if total_rr_wall > 0.0 else 0.0
    if missing_suites:
        reasons.append(f"missing_required_suites={missing_suites}")
    if combined_speedup < float(min_speedup):
        reasons.append(f"combined_e2e_speedup={combined_speedup:.3f}x < {min_speedup:.2f}x")
    if quality_regressions:
        reasons.append(f"quality_regressions={quality_regressions}")
    if total_routed_pages <= 0:
        reasons.append("routed_pages == 0 (region routing did not trigger)")

    promote = len(reasons) == 0
    return {
        "decision": "PROMOTE_DEFAULT" if promote else "KEEP_OPT_IN",
        "promote_to_default": promote,
        "required_suites": list(required_suites),
        "min_speedup_x": float(min_speedup),
        "min_quality_delta": float(min_quality_delta),
        "combined_base_wall_s": round(total_base_wall, 3),
        "combined_region_routing_wall_s": round(total_rr_wall, 3),
        "combined_e2e_speedup_x": round(combined_speedup, 4),
        "quality_regressions": quality_regressions,
        "routed_page_summary": {
            "total_region_routed": total_routed_pages,
            "ane_regions": total_ane_region_pages,
            "native_splice": total_native_splice_pages,
            "native_bypass": total_native_bypass_pages,
        },
        "per_suite": per_suite,
        "reasons": reasons,
    }


def summarize_missing_tounicode_recovery(
    records: Sequence[Mapping[str, Any]],
    *,
    target_min_sec: float = 0.33,
    target_max_sec: float = 1.55,
) -> dict[str, Any]:
    """Summarize zero-MLX `AppleVisionOCR(output_format='text')` vs `'markdown'` recovery on garbled PDFs."""
    n = len(records)
    if n == 0:
        return {
            "n_pages": 0,
            "target_latency_envelope_s": [target_min_sec, target_max_sec],
            "text_mode": {"mean_wall_s": 0.0, "min_wall_s": 0.0, "max_wall_s": 0.0, "within_155s_cap": 0, "mean_text_sim": 0.0},
            "markdown_mode": {"mean_wall_s": 0.0, "mean_text_sim": 0.0, "false_pipe_table_pages": 0, "total_pipe_tables": 0},
            "pages": [],
        }

    text_walls = [float(r["text_wall_s"]) for r in records]
    md_walls = [float(r["markdown_wall_s"]) for r in records]
    text_sims = [float(r["text_sim"]) for r in records]
    md_sims = [float(r["markdown_sim"]) for r in records]
    within_cap = sum(1 for w in text_walls if w <= float(target_max_sec))
    within_band = sum(1 for w in text_walls if float(target_min_sec) <= w <= float(target_max_sec))
    false_tbl_pages = sum(1 for r in records if int(r.get("markdown_false_tables", 0)) > 0)
    total_md_tables = sum(int(r.get("markdown_tables_detected", 0)) for r in records)

    return {
        "n_pages": n,
        "target_latency_envelope_s": [target_min_sec, target_max_sec],
        "text_mode": {
            "mean_wall_s": round(float(np.mean(text_walls)), 4),
            "min_wall_s": round(min(text_walls), 4),
            "max_wall_s": round(max(text_walls), 4),
            "within_envelope_count": within_band,
            "within_155s_cap": within_cap,
            "mean_text_sim": round(float(np.mean(text_sims)), 6),
        },
        "markdown_mode": {
            "mean_wall_s": round(float(np.mean(md_walls)), 4),
            "mean_text_sim": round(float(np.mean(md_sims)), 6),
            "false_pipe_table_pages": false_tbl_pages,
            "total_pipe_tables": total_md_tables,
        },
        "pages": [dict(r) for r in records],
    }


def summarize_kie_metadata(
    results: Sequence[Any],
    *,
    mpp_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize `field_boxes`, `logprob_confidence`, and W4A8 MPP telemetry from KIE `OCRResult`s."""
    n = len(results)
    pages_with_boxes = 0
    total_field_boxes = 0
    pages_with_conf = 0
    mean_lps: list[float] = []
    p05_lps: list[float] = []
    min_win_lps: list[float] = []

    for res in results:
        meta = getattr(res, "metadata", None) or {}
        fboxes = meta.get("field_boxes")
        if isinstance(fboxes, Mapping) and len(fboxes) > 0:
            pages_with_boxes += 1
            total_field_boxes += len(fboxes)
        elif isinstance(fboxes, Sequence) and not isinstance(fboxes, (str, bytes)) and len(fboxes) > 0:
            pages_with_boxes += 1
            total_field_boxes += len(fboxes)

        conf = meta.get("logprob_confidence")
        if isinstance(conf, Mapping):
            pages_with_conf += 1
            if conf.get("mean_logprob") is not None:
                mean_lps.append(float(conf["mean_logprob"]))
            if conf.get("p05_logprob") is not None:
                p05_lps.append(float(conf["p05_logprob"]))
            if conf.get("min_window_logprob") is not None:
                min_win_lps.append(float(conf["min_window_logprob"]))

    out: dict[str, Any] = {
        "n_items": n,
        "field_boxes_page_coverage": round(float(pages_with_boxes) / float(max(1, n)), 4),
        "pages_with_field_boxes": pages_with_boxes,
        "total_aligned_field_boxes": total_field_boxes,
        "logprob_confidence_page_coverage": round(float(pages_with_conf) / float(max(1, n)), 4),
        "pages_with_logprob_confidence": pages_with_conf,
        "mean_logprob": round(float(np.mean(mean_lps)), 5) if mean_lps else None,
        "mean_p05_logprob": round(float(np.mean(p05_lps)), 5) if p05_lps else None,
        "mean_min_window_logprob": round(float(np.mean(min_win_lps)), 5) if min_win_lps else None,
    }
    if mpp_stats:
        out["mpp_linear_stats"] = dict(mpp_stats)
    return out


def _count_routing_backends(results: Sequence[Any]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for res in results:
        b = str(getattr(res, "backend_used", "") or "")
        meta = getattr(res, "metadata", None) or {}
        rr = meta.get("region_routing")
        if "+ane-regions" in b or (isinstance(rr, Mapping) and rr.get("enabled") and rr.get("mode") != "digital_pdf_splice"):
            counts["ane_regions"] += 1
        elif "+native-splice" in b or (isinstance(rr, Mapping) and rr.get("mode") == "digital_pdf_splice"):
            counts["native_splice"] += 1
        elif b == "native":
            counts["native_bypass"] += 1
        elif b.startswith("apple-vision"):
            counts["apple_vision_only"] += 1
        else:
            counts["full_vlm"] += 1
    return {
        "ane_regions": int(counts.get("ane_regions", 0)),
        "native_splice": int(counts.get("native_splice", 0)),
        "native_bypass": int(counts.get("native_bypass", 0)),
        "apple_vision_only": int(counts.get("apple_vision_only", 0)),
        "full_vlm": int(counts.get("full_vlm", 0)),
    }


def _load_suite_items(
    suite: str,
    *,
    cache_dir: Path,
    lock: Mapping[str, Any],
    max_items: int | None = None,
    local_files_only: bool = True,
    puredoc_track: str = "clean",
) -> list[dict[str, Any]]:
    if suite == "olmocr_bench":
        return load_olmocr_bench(
            tier="tier1",
            max_pages=max_items,
            download_pdfs=True,
            lock=lock,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    if suite == "omnidocbench_en":
        return load_omnidocbench_en(
            tier="tier1",
            max_items=max_items,
            download_images=True,
            lock=lock,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    if suite == "us_gov_ocr":
        return load_us_gov_ocr(max_items=max_items, cache_dir=cache_dir)
    if suite == "doclaynet_gov":
        return load_doclaynet_gov(
            tier="tier2",
            max_items=max_items,
            lock=lock,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    if suite == "puredocbench_legal_gov":
        items = load_puredocbench_legal_gov(
            track=puredoc_track,
            max_items=max_items,
            lock=lock,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        return [it for it in items if it.get("image_path") and Path(str(it["image_path"])).is_file()]
    if suite in ("vrdu_ad_buy", "vrdu_registration"):
        return load_vrdu(
            suite,
            tier="tier2",
            max_items=max_items,
            download_pdfs=True,
            lock=lock,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    if suite == "cord_v2":
        return load_cord_v2(
            tier="tier2",
            max_items=max_items,
            lock=lock,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    if suite == "extractbench":
        return load_extractbench(
            tier="tier2",
            max_items=max_items,
            extract_pdf_text=False,
            lock=lock,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    raise ValueError(f"Unsupported OCR-9 suite: {suite!r}")


def _item_category_label(suite: str, item: Mapping[str, Any]) -> str:
    if suite == "us_gov_ocr":
        return f"{item.get('branch', 'unknown')}:{item.get('source', 'unknown')}"
    if suite == "doclaynet_gov":
        return str(item.get("doc_category") or item.get("collection") or "doclaynet_gov")
    if suite == "puredocbench_legal_gov":
        return str(item.get("subcategory") or item.get("domain") or "legal_gov")
    if suite == "olmocr_bench":
        return str(item.get("category") or "olmocr")
    if suite == "omnidocbench_en":
        return str(item.get("data_source") or item.get("layout_type") or "omnidoc")
    if suite in ("vrdu_ad_buy", "vrdu_registration"):
        return str(item.get("bucket") or suite)
    if suite == "extractbench":
        return str(item.get("domain_tag") or "extractbench")
    return suite


def _evaluate_ocr_suite_with_taxonomy(
    suite: str,
    items: Sequence[Mapping[str, Any]],
    preds: Sequence[str],
    reasons: Sequence[str],
    *,
    native_stats: Sequence[Mapping[str, Any]] | None = None,
    allow_html_tables: bool = False,
) -> dict[str, Any]:
    if suite == "us_gov_ocr":
        ev = evaluate_us_gov_ocr(items, preds, finish_reasons=reasons, allow_html_tables=allow_html_tables)
        primary = float(ev["us_gov_overall"])
        summary_metrics = {
            "primary": round(primary, 6),
            "us_gov_overall": round(primary, 6),
            "text_edit_distance": float(ev["text_edit_distance"]),
            "reading_order_sim": float(ev["reading_order_sim"]),
            "table_teds": float(ev["table_teds"]) if ev.get("table_teds") is not None else None,
            "valid_markdown_rate": float(ev["valid_markdown_rate"]),
            "repeat_loop_count": int(ev["repeat_loop_count"]),
        }
        extra_breakdowns = {"by_branch": ev["per_branch"], "by_source": ev["per_source"]}
    elif suite == "olmocr_bench":
        ev = evaluate_olmocr_bench(items, preds, finish_reasons=reasons, allow_html_tables=allow_html_tables)
        primary = float(ev["overall_macro"])
        summary_metrics = {
            "primary": round(primary, 6),
            "overall_macro": round(primary, 6),
            "overall_no_hf": float(ev["overall_no_hf"]),
            "valid_markdown_rate": float(ev["valid_markdown_rate"]),
            "repeat_loop_count": int(ev["repeat_loop_count"]),
        }
        extra_breakdowns = {"per_category": ev["per_category"]}
    elif suite == "omnidocbench_en":
        ev = evaluate_omnidocbench(items, preds, finish_reasons=reasons, allow_html_tables=allow_html_tables)
        primary = float(ev["omnidoc_overall"])
        summary_metrics = {
            "primary": round(primary, 6),
            "omnidoc_overall": round(primary, 6),
            "text_edit_distance": float(ev["text_edit_distance"]),
            "reading_order_sim": float(ev["reading_order_sim"]),
            "table_teds": float(ev["table_teds"]) if ev.get("table_teds") is not None else None,
            "formula_norm_sim": float(ev["formula_norm_sim"]) if ev.get("formula_norm_sim") is not None else None,
            "valid_markdown_rate": float(ev["valid_markdown_rate"]),
            "repeat_loop_count": int(ev["repeat_loop_count"]),
        }
        extra_breakdowns = {}
    elif suite == "doclaynet_gov":
        ev = evaluate_doclaynet_gov(items, preds, finish_reasons=reasons, allow_html_tables=allow_html_tables)
        primary = float(ev["doclaynet_overall"])
        summary_metrics = {
            "primary": round(primary, 6),
            "doclaynet_overall": round(primary, 6),
            "text_edit_distance": float(ev["text_edit_distance"]),
            "reading_order_sim": float(ev["reading_order_sim"]),
            "header_footer_leak_rate": float(ev["header_footer_leak_rate"]),
            "valid_markdown_rate": float(ev["valid_markdown_rate"]),
            "repeat_loop_count": int(ev["repeat_loop_count"]),
        }
        extra_breakdowns = {}
    elif suite == "puredocbench_legal_gov":
        ev = evaluate_puredocbench(items, preds, finish_reasons=reasons, allow_html_tables=allow_html_tables)
        primary = float(ev["puredocbench_overall"])
        summary_metrics = {
            "primary": round(primary, 6),
            "puredocbench_overall": round(primary, 6),
            "text_edit_distance": float(ev["text_edit_distance"]),
            "reading_order_sim": float(ev["reading_order_sim"]),
            "table_teds": float(ev["table_teds"]) if ev.get("table_teds") is not None else None,
            "formula_norm_sim": float(ev["formula_norm_sim"]) if ev.get("formula_norm_sim") is not None else None,
            "valid_markdown_rate": float(ev["valid_markdown_rate"]),
            "repeat_loop_count": int(ev["repeat_loop_count"]),
        }
        extra_breakdowns = {"tracks": ev["tracks"], "domains": ev["domains"]}
    else:
        raise ValueError(f"Unsupported OCR suite: {suite!r}")

    item_ids = [str(it.get("id") or f"{suite}_{i}") for i, it in enumerate(items)]
    categories = [_item_category_label(suite, it) for it in items]
    qa_full = summarize_table_qa(preds, item_ids=item_ids, categories=categories)
    per_item_qa_kinds = qa_full.pop("_per_item_issue_kinds")

    tax_records: list[dict[str, Any]] = []
    for idx, (it, pred, fr, sc, ok, qa_kinds) in enumerate(
        zip(items, preds, reasons, ev["per_item_scores"], ev["per_item_valid"], per_item_qa_kinds)
    ):
        nat = native_stats[idx] if (native_stats is not None and idx < len(native_stats)) else {}
        tags = classify_ocr_item_errors(
            pred,
            score=float(sc),
            valid=bool(ok),
            finish_reason=str(fr),
            table_qa_issue_kinds=qa_kinds,
            native_garbled_ratio=float(nat.get("native_garbled_ratio", 0.0) or 0.0),
            native_control_chars=int(nat.get("native_control_char_count", 0) or 0),
        )
        tax_records.append(
            {
                "item_id": item_ids[idx],
                "category": categories[idx],
                "score": float(sc),
                "valid": bool(ok),
                "error_tags": tags,
            }
        )

    return {
        "n_items": len(items),
        "n_valid": int(ev["n_valid"]),
        "metrics": summary_metrics,
        "breakdowns": extra_breakdowns,
        "table_qa": qa_full,
        "error_taxonomy": aggregate_error_taxonomy(tax_records),
    }


def _evaluate_kie_suite_with_taxonomy(
    suite: str,
    items: Sequence[Mapping[str, Any]],
    preds: Sequence[str],
    reasons: Sequence[str],
) -> dict[str, Any]:
    if suite == "cord_v2":
        ev = evaluate_cord_v2(items, preds, finish_reasons=reasons)
        schema_key = "schema"
    elif suite in ("vrdu_ad_buy", "vrdu_registration"):
        ev = evaluate_vrdu(items, preds, finish_reasons=reasons)
        schema_key = "schema"
    elif suite == "extractbench":
        ev = evaluate_structured_extraction(
            items,
            preds,
            finish_reasons=reasons,
            schema_key="data_schema",
            gold_key="expected_output",
        )
        schema_key = "data_schema"
    else:
        raise ValueError(f"Unsupported KIE suite: {suite!r}")

    tax_records: list[dict[str, Any]] = []
    for idx, (it, raw, fr, sc, ok) in enumerate(
        zip(items, preds, reasons, ev["per_item_scores"], ev["per_item_valid"])
    ):
        sch = it.get(schema_key)
        if isinstance(sch, str):
            sch = json.loads(sch)
        is_json = False
        parsed = None
        try:
            parsed = json.loads(_strip_json_fences(raw or ""))
            is_json = True
        except Exception:
            pass
        is_schema = bool(is_json and isinstance(sch, Mapping) and validate_against_jsonschema(parsed, sch))
        tags = classify_kie_item_errors(
            raw,
            valid=bool(ok),
            score=float(sc),
            finish_reason=str(fr),
            is_json=is_json,
            is_schema=is_schema,
        )
        tax_records.append(
            {
                "item_id": str(it.get("id") or f"{suite}_{idx}"),
                "category": _item_category_label(suite, it),
                "score": float(sc),
                "valid": bool(ok),
                "error_tags": tags,
            }
        )

    metrics: dict[str, Any] = {
        "primary": float(ev["grounded_field_f1"]),
        "grounded_field_f1": float(ev["grounded_field_f1"]),
        "valid_json_rate": float(ev["valid_json_rate"]),
        "valid_schema_rate": float(ev["valid_schema_rate"]),
        "repeat_loop_count": int(ev["repeat_loop_count"]),
    }
    if "anls" in ev:
        metrics["anls"] = float(ev["anls"])

    return {
        "n_items": len(items),
        "n_valid": int(ev["n_valid"]),
        "metrics": metrics,
        "error_taxonomy": aggregate_error_taxonomy(tax_records),
    }


def _render_pdf_page_pil(pdf_source: str | Path | bytes, *, dpi: int, page_index: int = 0) -> Any:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_source if isinstance(pdf_source, (bytes, bytearray)) else str(pdf_source))
    try:
        idx = max(0, min(int(page_index), len(doc) - 1))
        page = doc[idx]
        bitmap = page.render(scale=float(dpi) / 72.0)
        pil = bitmap.to_pil().convert("RGB")
        page.close()
        return pil
    finally:
        doc.close()


def _inspect_native_pdf_stats(suite: str, items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    from fast_ocr.preprocess import extract_native_pdf_text

    out: list[dict[str, Any]] = []
    for it in items:
        pdf_path = it.get("pdf_path")
        if pdf_path and Path(str(pdf_path)).is_file():
            try:
                pidx = int(it.get("page_index", 0))
                pg = extract_native_pdf_text(str(pdf_path), page_indices=[pidx])[0]
                out.append(
                    {
                        "native_char_count": int(pg.native_char_count),
                        "native_control_char_count": int(pg.native_control_char_count),
                        "native_garbled_ratio": float(pg.native_garbled_ratio),
                    }
                )
                continue
            except Exception:
                pass
        out.append({"native_char_count": 0, "native_control_char_count": 0, "native_garbled_ratio": 0.0})
    return out


def _run_fast_ocr_suite(
    eng: Any,
    suite: str,
    items: Sequence[Mapping[str, Any]],
    *,
    dpi: int,
    batch_size: int,
    raster_only: bool = False,
) -> tuple[list[Any], float, float]:
    """Run `FastOCR` over one OCR suite with chunked memory-bounded image loading."""
    from PIL import Image

    _mx_reset_peak()
    chunk_sz = max(1, int(batch_size))
    results: list[Any] = []
    max_peak_gb = 0.0
    t0 = time.perf_counter()

    if suite in ("omnidocbench_en", "puredocbench_legal_gov"):
        # Pass path strings in bounded chunks so giant multi-page PNGs (e.g. 31-MP stitched PureDocBench
        # scans) are never decoded into RAM all 72 at once.
        for start in range(0, len(items), chunk_sz):
            chunk_paths = [str(it["image_path"]) for it in items[start : start + chunk_sz]]
            results.extend(eng.ocr_images(chunk_paths, batch_size=batch_size))
            _mx_sync()
            max_peak_gb = max(max_peak_gb, _mx_peak_gb())
            gc.collect()
    elif raster_only:
        for start in range(0, len(items), chunk_sz):
            chunk_items = items[start : start + chunk_sz]
            chunk_imgs: list[Any] = []
            try:
                for it in chunk_items:
                    if it.get("pdf_path"):
                        chunk_imgs.append(
                            _render_pdf_page_pil(it["pdf_path"], dpi=dpi, page_index=int(it.get("page_index", 0)))
                        )
                    elif it.get("pdf_bytes"):
                        chunk_imgs.append(_render_pdf_page_pil(it["pdf_bytes"], dpi=dpi, page_index=0))
                    elif it.get("image_bytes"):
                        chunk_imgs.append(_bytes_to_pil(it["image_bytes"]))
                    else:
                        with Image.open(it["image_path"]) as im:
                            chunk_imgs.append(im.convert("RGB"))
                results.extend(eng.ocr_images(chunk_imgs, batch_size=batch_size))
                _mx_sync()
                max_peak_gb = max(max_peak_gb, _mx_peak_gb())
            finally:
                for im in chunk_imgs:
                    im.close()
                del chunk_imgs
                gc.collect()
    elif suite == "doclaynet_gov":
        with tempfile.TemporaryDirectory(prefix="ocr9_doclaynet_") as tmp_dir:
            for idx_p, it in enumerate(items):
                if it.get("pdf_bytes"):
                    tmp_pdf = Path(tmp_dir) / f"p_{idx_p}.pdf"
                    tmp_pdf.write_bytes(it["pdf_bytes"])
                    outs = eng.ocr_pdf(tmp_pdf, dpi=dpi, page_indices=[0], use_native_text=True)
                    results.append(outs[0])
                else:
                    im = _bytes_to_pil(it["image_bytes"])
                    try:
                        results.append(eng.ocr_image(im))
                    finally:
                        im.close()
        _mx_sync()
        max_peak_gb = max(max_peak_gb, _mx_peak_gb())
    else:
        for it in items:
            if it.get("pdf_path"):
                outs = eng.ocr_pdf(
                    it["pdf_path"],
                    dpi=dpi,
                    page_indices=[int(it.get("page_index", 0))],
                    use_native_text=True,
                )
                results.append(outs[0])
            else:
                with Image.open(it["image_path"]) as im:
                    results.append(eng.ocr_image(im.convert("RGB")))
        _mx_sync()
        max_peak_gb = max(max_peak_gb, _mx_peak_gb())

    wall_s = time.perf_counter() - t0
    return results, wall_s, max_peak_gb


def _run_missing_tounicode_vision_audit(
    suites_and_items: Sequence[tuple[str, Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]],
    *,
    dpi: int,
) -> dict[str, Any]:
    """Benchmark zero-MLX `AppleVisionOCR(output_format='text')` vs `'markdown'` on garbled PDFs."""
    from fast_ocr.apple_vision import AppleVisionOCR

    vision = AppleVisionOCR(level="accurate", bands=3, language_correction=True, auto_orient=True)
    records: list[dict[str, Any]] = []

    for suite, items, nat_stats in suites_and_items:
        for it, nat in zip(items, nat_stats):
            garb = float(nat.get("native_garbled_ratio", 0.0) or 0.0)
            ctrl = int(nat.get("native_control_char_count", 0) or 0)
            if garb < 0.02 and ctrl < 50:
                continue
            if not it.get("pdf_path"):
                continue

            pidx = int(it.get("page_index", 0))
            pil = _render_pdf_page_pil(it["pdf_path"], dpi=dpi, page_index=pidx)
            try:
                t0 = time.perf_counter()
                res_txt = vision.recognize_image(pil, page_index=pidx, output_format="text")
                txt_wall = time.perf_counter() - t0

                t1 = time.perf_counter()
                res_md = vision.recognize_image(pil, page_index=pidx, output_format="markdown")
                md_wall = time.perf_counter() - t1
            finally:
                pil.close()

            gold_parts = [str(b.get("text") or "") for b in (it.get("text_blocks") or [])]
            gold_norm = normalize_ocr_text(" ".join(gold_parts), case_sensitive=False, strip_markdown=True)
            txt_norm = normalize_ocr_text(res_txt.text or "", case_sensitive=False, strip_markdown=True)
            md_norm = normalize_ocr_text(
                _strip_tables_and_images_for_prose(res_md.text or "", strip_display_math=False),
                case_sensitive=False,
                strip_markdown=True,
            )
            txt_sim = (1.0 - normalized_edit_distance(txt_norm, gold_norm)) if gold_norm else 1.0
            md_sim = (1.0 - normalized_edit_distance(md_norm, gold_norm)) if gold_norm else 1.0

            md_tables = parse_tables_from_text(res_md.text or "")
            gold_has_tables = bool(it.get("tables"))
            false_tables = len(md_tables) if (not gold_has_tables and len(md_tables) > 0) else 0

            records.append(
                {
                    "suite": suite,
                    "item_id": str(it.get("id") or "unknown"),
                    "source": _item_category_label(suite, it),
                    "native_garbled_ratio": round(garb, 4),
                    "native_control_chars": ctrl,
                    "gold_has_tables": gold_has_tables,
                    "text_wall_s": round(txt_wall, 4),
                    "markdown_wall_s": round(md_wall, 4),
                    "text_sim": round(txt_sim, 6),
                    "markdown_sim": round(md_sim, 6),
                    "text_chars": len((res_txt.text or "").strip()),
                    "markdown_tables_detected": len(md_tables),
                    "markdown_false_tables": false_tables,
                }
            )

    return summarize_missing_tounicode_recovery(records)


def run_stage_a(
    *,
    suites: Sequence[str],
    ocr_model: str,
    cache_dir: Path,
    lock: Mapping[str, Any],
    dpi: int,
    batch_size: int,
    max_tokens: int,
    rounds: int,
    max_items: int | None,
    local_files_only: bool,
    include_raster_breakdown: bool,
) -> dict[str, Any]:
    """Run Stage A paired ABBA (`region_routing` off vs on) across required suites."""
    from fast_ocr import FastOCR
    from PIL import Image

    resolved_model = resolve_ocr_model_dir(ocr_model, local_files_only=local_files_only)
    eng = FastOCR(
        backend="auto",
        model_path=str(resolved_model),
        table_mode="gfm",
        output_format="markdown",
        max_tokens=max_tokens,
        region_routing=False,
    )

    stage_a: dict[str, Any] = {
        "model_path": _sanitize_path_for_receipt(resolved_model),
        "rounds": max(1, int(rounds)),
        "dpi": int(dpi),
        "batch_size": int(batch_size),
        "suites": {},
        "raster_breakdown": {},
    }

    try:
        # Untimed tiny warmup on the single engine so model load + Metal compilation stay outside ABBA timing
        # and peak memory never reflects two simultaneously resident VLM copies.
        tiny = Image.new("RGB", (64, 64), (255, 255, 255))
        _ = eng._get_vision_ocr().recognize_image(tiny, output_format="raw")
        _ = eng._get_ovis_engine().ocr_image(
            tiny, output_format="raw", crop_margins=False, auto_orient=False, speculative="off", max_tokens=2
        )
        _mx_sync()

        order: list[str] = []
        for _ in range(max(1, int(rounds))):
            order.extend(["base", "region_routing", "region_routing", "base"])

        for suite in suites:
            items = _load_suite_items(
                suite,
                cache_dir=cache_dir,
                lock=lock,
                max_items=max_items,
                local_files_only=local_files_only,
            )
            if not items:
                continue
            nat_stats = _inspect_native_pdf_stats(suite, items)
            runs_by_arm: dict[str, list[dict[str, Any]]] = {"base": [], "region_routing": []}
            print(f"[ocr9][stage-a] {suite} (n={len(items)}) ABBA order={order}", flush=True)

            for arm in order:
                eng.region_routing = arm == "region_routing"
                outs, wall_s, peak_gb = _run_fast_ocr_suite(
                    eng,
                    suite,
                    items,
                    dpi=dpi,
                    batch_size=batch_size,
                    raster_only=False,
                )
                preds = [r.text for r in outs]
                reasons = [r.finish_reason for r in outs]
                ev_rec = _evaluate_ocr_suite_with_taxonomy(
                    suite, items, preds, reasons, native_stats=nat_stats, allow_html_tables=False
                )
                rcounts = _count_routing_backends(outs)
                runs_by_arm[arm].append(
                    {
                        "wall_s": round(wall_s, 3),
                        "peak_gb": peak_gb,
                        "routing_counts": rcounts,
                        "metrics": ev_rec["metrics"],
                        "table_qa": ev_rec["table_qa"],
                    }
                )
                print(
                    f"  [{suite}][{arm}] wall={wall_s:.2f}s peak={peak_gb:.3f}GB "
                    f"primary={ev_rec['metrics']['primary']:.4f} routes={rcounts}",
                    flush=True,
                )

            agg_arms: dict[str, Any] = {}
            for arm, recs in runs_by_arm.items():
                agg_arms[arm] = {
                    "n_runs": len(recs),
                    "mean_wall_s": round(float(np.mean([r["wall_s"] for r in recs])), 3),
                    "peak_gb": round(max(float(r["peak_gb"]) for r in recs), 4),
                    "routing_counts": recs[0]["routing_counts"],
                    "metrics": recs[0]["metrics"],
                    "table_qa": recs[0]["table_qa"],
                    "runs": recs,
                }
            stage_a["suites"][suite] = {"n_items": len(items), "arms": agg_arms}

            # Explicit raster-only breakdown for PDF suites so native-PDF bypass speedups are separated
            # from raster ANE-prose + VLM-crop region routing speedups.
            if include_raster_breakdown and suite in ("us_gov_ocr", "olmocr_bench"):
                print(f"[ocr9][stage-a][raster] {suite} (n={len(items)})", flush=True)
                raster_arms: dict[str, Any] = {}
                for arm in ("base", "region_routing"):
                    eng.region_routing = arm == "region_routing"
                    outs, wall_s, peak_gb = _run_fast_ocr_suite(
                        eng,
                        suite,
                        items,
                        dpi=dpi,
                        batch_size=batch_size,
                        raster_only=True,
                    )
                    preds = [r.text for r in outs]
                    reasons = [r.finish_reason for r in outs]
                    ev_rec = _evaluate_ocr_suite_with_taxonomy(
                        suite, items, preds, reasons, native_stats=nat_stats, allow_html_tables=False
                    )
                    rcounts = _count_routing_backends(outs)
                    raster_arms[arm] = {
                        "wall_s": round(wall_s, 3),
                        "peak_gb": peak_gb,
                        "routing_counts": rcounts,
                        "metrics": ev_rec["metrics"],
                        "table_qa": ev_rec["table_qa"],
                    }
                    print(
                        f"  [{suite}][raster:{arm}] wall={wall_s:.2f}s peak={peak_gb:.3f}GB "
                        f"primary={ev_rec['metrics']['primary']:.4f} routes={rcounts}",
                        flush=True,
                    )
                b_w = max(1e-6, float(raster_arms["base"]["wall_s"]))
                r_w = max(1e-6, float(raster_arms["region_routing"]["wall_s"]))
                q_d = float(raster_arms["region_routing"]["metrics"]["primary"]) - float(
                    raster_arms["base"]["metrics"]["primary"]
                )
                stage_a["raster_breakdown"][suite] = {
                    "n_items": len(items),
                    "arms": raster_arms,
                    "e2e_speedup_x": round(b_w / r_w, 4),
                    "quality_delta_pp": round(q_d * 100.0, 3),
                }
    finally:
        eng.close()
        gc.collect()
        _mx_reset_peak()

    stage_a["promotion"] = evaluate_region_routing_promotion(stage_a["suites"])
    return stage_a


def _run_kie_model_sweep(
    model_label: str,
    model_path: str,
    suites: Sequence[str],
    *,
    cache_dir: Path,
    lock: Mapping[str, Any],
    dpi: int,
    batch_size: int,
    max_tokens: int,
    max_items: int | None,
    local_files_only: bool,
    existing_report: dict[str, Any] | None = None,
    checkpoint_fn: Any | None = None,
) -> dict[str, Any]:
    """Run visual JSON KIE suites with `llguidance`, `field_boxes`, chunked loading, and per-suite checkpoints."""
    from fast_ocr.ovis_engine import FastOvisOCREngine
    from PIL import Image

    report: dict[str, Any] = (
        dict(existing_report)
        if isinstance(existing_report, Mapping)
        else {
            "model_label": model_label,
            "model_path": _sanitize_path_for_receipt(model_path),
            "mpp_linear_stats": None,
            "suites": {},
        }
    )
    report.setdefault("suites", {})

    pending_suites = [
        s for s in suites if not (isinstance(report["suites"].get(s), Mapping) and report["suites"][s].get("status") == "ok")
    ]
    if not pending_suites:
        print(f"[ocr9][stage-b][kie:{model_label}] all suites already completed (resume skip)", flush=True)
        return report

    eng = FastOvisOCREngine(
        model_path=model_path,
        output_format="raw",
        max_tokens=max_tokens,
        collect_logprob_confidence="auto",
    )
    mpp_stats = eng.lm.mpp_linear_stats() if hasattr(eng.lm, "mpp_linear_stats") else None
    report["model_label"] = model_label
    report["model_path"] = _sanitize_path_for_receipt(model_path)
    report["mpp_linear_stats"] = dict(mpp_stats) if isinstance(mpp_stats, Mapping) else None

    try:
        tiny = Image.new("RGB", (64, 64), (255, 255, 255))
        _ = eng.ocr_image(
            tiny, output_format="raw", crop_margins=False, auto_orient=False, speculative="off", max_tokens=2
        )
        _mx_sync()

        chunk_sz = max(1, int(batch_size))
        for suite in pending_suites:
            items = _load_suite_items(
                suite,
                cache_dir=cache_dir,
                lock=lock,
                max_items=max_items,
                local_files_only=local_files_only,
            )
            if suite == "extractbench":
                eb_ready = inspect_extractbench_readiness(items, cache_dir)
                if eb_ready["status"] != "ready":
                    report["suites"][suite] = {
                        "status": eb_ready["status"],
                        "n_items": eb_ready["total_items"],
                        "staged_pdfs": eb_ready["staged_pdfs"],
                        "missing_pdfs": eb_ready["missing_pdfs"],
                        "sample_missing_ids": eb_ready["sample_missing_ids"],
                    }
                    print(
                        f"[ocr9][stage-b][kie:{model_label}] {suite}: {eb_ready['status']} "
                        f"({eb_ready['staged_pdfs']}/{eb_ready['total_items']} PDFs)",
                        flush=True,
                    )
                    if callable(checkpoint_fn):
                        checkpoint_fn()
                    continue
                items = eb_ready["ready_items"]

            if not items:
                continue

            print(f"[ocr9][stage-b][kie:{model_label}] {suite} (n={len(items)}, bs={batch_size})", flush=True)
            _mx_reset_peak()
            outs: list[Any] = []
            max_peak_gb = 0.0
            t0 = time.perf_counter()

            for start in range(0, len(items), chunk_sz):
                chunk_items = items[start : start + chunk_sz]
                pils: list[Any] = []
                prompts: list[str] = []
                schemas: list[Mapping[str, Any]] = []
                try:
                    for it in chunk_items:
                        if suite == "cord_v2":
                            pils.append(_bytes_to_pil(it["image_bytes"]))
                            prompts.append(build_cord_v2_prompt(it["schema"]))
                            schemas.append(it["schema"])
                        elif suite in ("vrdu_ad_buy", "vrdu_registration"):
                            corpus_label = (
                                "FCC political ad-buy invoice"
                                if suite == "vrdu_ad_buy"
                                else "DOJ FARA registration form"
                            )
                            pils.append(
                                _render_pdf_page_pil(it["pdf_path"], dpi=dpi, page_index=int(it.get("page_index", 0)))
                            )
                            prompts.append(build_vrdu_prompt(it["schema"], corpus_label))
                            schemas.append(it["schema"])
                        elif suite == "extractbench":
                            pils.append(_render_pdf_page_pil(it["pdf_path"], dpi=dpi, page_index=0))
                            prompts.append(build_extractbench_prompt(it["data_schema"]))
                            schemas.append(it["data_schema"])

                    outs.extend(
                        eng.ocr_images(
                            pils,
                            prompts=prompts,
                            schemas=schemas,
                            output_format="raw",
                            max_tokens=max_tokens,
                            batch_size=batch_size,
                            collect_logprob_confidence="auto",
                        )
                    )
                    _mx_sync()
                    max_peak_gb = max(max_peak_gb, _mx_peak_gb())
                finally:
                    for im in pils:
                        im.close()
                    del pils
                    gc.collect()

            wall_s = time.perf_counter() - t0
            _mx_reset_peak()

            preds = [r.text for r in outs]
            reasons = [r.finish_reason for r in outs]
            ev_rec = _evaluate_kie_suite_with_taxonomy(suite, items, preds, reasons)
            kie_meta = summarize_kie_metadata(outs, mpp_stats=mpp_stats)
            report["suites"][suite] = {
                "status": "ok",
                "wall_s": round(wall_s, 3),
                "pages_per_sec": round(float(len(items)) / max(wall_s, 1e-6), 4),
                "peak_gb": max_peak_gb,
                "llguidance": True,
                "kie_metadata": kie_meta,
                **ev_rec,
            }
            print(
                f"  [{suite}][{model_label}] wall={wall_s:.2f}s peak={max_peak_gb:.3f}GB "
                f"f1={ev_rec['metrics']['grounded_field_f1']:.4f} "
                f"schema={ev_rec['metrics']['valid_schema_rate']:.4f} "
                f"fboxes={kie_meta['field_boxes_page_coverage']:.2f}",
                flush=True,
            )
            if callable(checkpoint_fn):
                checkpoint_fn()
    finally:
        eng.close()
        gc.collect()
        _mx_reset_peak()

    return report


def run_stage_b(
    *,
    ocr_suites: Sequence[str],
    kie_suites: Sequence[str],
    ocr_model: str,
    kie_model: str | None,
    include_puredoc_real: bool,
    cache_dir: Path,
    lock: Mapping[str, Any],
    dpi: int,
    batch_size: int,
    kie_batch_size: int,
    max_tokens: int,
    kie_max_tokens: int,
    max_items: int | None,
    local_files_only: bool,
    existing_stage_b: dict[str, Any] | None = None,
    checkpoint_fn: Any | None = None,
) -> dict[str, Any]:
    """Run Stage B shortest-first with atomic per-suite checkpoints and `--resume` support.

    Order:
      1. Gate 2 missing-ToUnicode recovery (`AppleVisionOCR(output_format="text")` vs `"markdown"`).
      2. Fast Gov OCR suites (`us_gov_ocr`, `doclaynet_gov`) via `OvisOCR3-8bit`.
      3. Visual JSON KIE (`OvisOCR3-8bit`, then cached `--kie-model`).
      4. Heavy stitched-PNG OCR (`puredocbench_legal_gov:clean`, chunked loading).
    """
    from fast_ocr import FastOCR
    from PIL import Image

    resolved_ocr = resolve_ocr_model_dir(ocr_model, local_files_only=local_files_only)
    kie_spec = resolve_kie_model_spec(kie_model, local_files_only=local_files_only, require_vision_weights=True)

    kie_spec_receipt = {k: v for k, v in kie_spec.items() if k != "local_path"}
    stage_b: dict[str, Any] = existing_stage_b if isinstance(existing_stage_b, dict) else {}
    stage_b["ocr_model_path"] = _sanitize_path_for_receipt(resolved_ocr)
    stage_b["kie_model_spec"] = kie_spec_receipt
    stage_b.setdefault("ocr_suites", {})
    stage_b.setdefault("missing_tounicode_recovery", {})
    stage_b.setdefault("kie_models", {})

    def _flush() -> None:
        if callable(checkpoint_fn):
            checkpoint_fn()

    # Step 1 (shortest, ~5s): Validation Gate 2 zero-MLX AppleVisionOCR(output_format="text") missing-ToUnicode audit.
    if not (
        isinstance(stage_b.get("missing_tounicode_recovery"), Mapping)
        and int(stage_b["missing_tounicode_recovery"].get("n_pages", 0) or 0) > 0
    ):
        tounicode_inputs: list[tuple[str, Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]] = []
        for s_name in ("us_gov_ocr", "olmocr_bench"):
            try:
                s_items = _load_suite_items(
                    s_name,
                    cache_dir=cache_dir,
                    lock=lock,
                    max_items=max_items,
                    local_files_only=local_files_only,
                )
                if s_items:
                    tounicode_inputs.append((s_name, s_items, _inspect_native_pdf_stats(s_name, s_items)))
            except FileNotFoundError:
                pass
        print("[ocr9][stage-b][gate2] running zero-MLX missing-ToUnicode recovery audit", flush=True)
        stage_b["missing_tounicode_recovery"] = _run_missing_tounicode_vision_audit(tounicode_inputs, dpi=dpi)
        _flush()
    else:
        print("[ocr9][stage-b][gate2] skipping completed missing-ToUnicode audit (resume)", flush=True)

    def _run_ocr_subset(plan: Sequence[tuple[str, str]]) -> None:
        pending = [
            (suite, track)
            for suite, track in plan
            if not (
                isinstance(
                    stage_b["ocr_suites"].get(f"{suite}:{track}" if suite == "puredocbench_legal_gov" else suite),
                    Mapping,
                )
                and stage_b["ocr_suites"][f"{suite}:{track}" if suite == "puredocbench_legal_gov" else suite].get(
                    "status"
                )
                == "ok"
            )
        ]
        if not pending:
            return

        eng = FastOCR(
            backend="auto",
            model_path=str(resolved_ocr),
            table_mode="gfm",
            output_format="markdown",
            max_tokens=max_tokens,
            region_routing=False,
        )
        try:
            tiny = Image.new("RGB", (64, 64), (255, 255, 255))
            _ = eng._get_vision_ocr().recognize_image(tiny, output_format="raw")
            _ = eng._get_ovis_engine().ocr_image(
                tiny, output_format="raw", crop_margins=False, auto_orient=False, speculative="off", max_tokens=2
            )
            _mx_sync()

            for suite, track in pending:
                key = f"{suite}:{track}" if suite == "puredocbench_legal_gov" else suite
                items = _load_suite_items(
                    suite,
                    cache_dir=cache_dir,
                    lock=lock,
                    max_items=max_items,
                    local_files_only=local_files_only,
                    puredoc_track=track if suite == "puredocbench_legal_gov" else "clean",
                )
                if not items:
                    continue
                nat_stats = _inspect_native_pdf_stats(suite, items)
                print(f"[ocr9][stage-b][ocr] {key} (n={len(items)})", flush=True)
                outs, wall_s, peak_gb = _run_fast_ocr_suite(
                    eng,
                    suite,
                    items,
                    dpi=dpi,
                    batch_size=batch_size,
                    raster_only=False,
                )
                preds = [r.text for r in outs]
                reasons = [r.finish_reason for r in outs]
                ev_rec = _evaluate_ocr_suite_with_taxonomy(
                    suite, items, preds, reasons, native_stats=nat_stats, allow_html_tables=False
                )
                rcounts = _count_routing_backends(outs)
                stage_b["ocr_suites"][key] = {
                    "status": "ok",
                    "wall_s": round(wall_s, 3),
                    "pages_per_sec": round(float(len(items)) / max(wall_s, 1e-6), 4),
                    "peak_gb": peak_gb,
                    "routing_counts": rcounts,
                    **ev_rec,
                }
                print(
                    f"  [{key}] wall={wall_s:.2f}s peak={peak_gb:.3f}GB "
                    f"primary={ev_rec['metrics']['primary']:.4f} "
                    f"table_qa_issues={ev_rec['table_qa']['total_issues']} "
                    f"subtotals_ok={ev_rec['table_qa']['subtotals_verified']}",
                    flush=True,
                )
                _mx_reset_peak()
                gc.collect()
                _flush()
        finally:
            eng.close()
            gc.collect()
            _mx_reset_peak()

    fast_ocr_plan: list[tuple[str, str]] = []
    heavy_ocr_plan: list[tuple[str, str]] = []
    for s in ocr_suites:
        if s == "puredocbench_legal_gov":
            heavy_ocr_plan.append((s, "clean"))
            if include_puredoc_real:
                heavy_ocr_plan.append((s, "real"))
        else:
            fast_ocr_plan.append((s, "default"))

    # Step 2 (fast Gov OCR, ~5 min): us_gov_ocr(31) -> doclaynet_gov(90).
    _run_ocr_subset(fast_ocr_plan)

    # Step 3 (KIE sweep): OvisOCR3-8bit -> cached --kie-model (e.g. qwen3.5-9b-optiq).
    if kie_suites:
        ovis_existing = stage_b["kie_models"].setdefault(
            "ovisocr3-8bit",
            {"model_label": "ovisocr3-8bit", "model_path": _sanitize_path_for_receipt(resolved_ocr), "suites": {}},
        )
        stage_b["kie_models"]["ovisocr3-8bit"] = _run_kie_model_sweep(
            "ovisocr3-8bit",
            str(resolved_ocr),
            kie_suites,
            cache_dir=cache_dir,
            lock=lock,
            dpi=dpi,
            batch_size=kie_batch_size,
            max_tokens=kie_max_tokens,
            max_items=max_items,
            local_files_only=local_files_only,
            existing_report=ovis_existing if isinstance(ovis_existing, dict) else None,
            checkpoint_fn=_flush,
        )
        _flush()

        if kie_spec.get("available") and kie_spec.get("local_path") and str(kie_spec["local_path"]) != str(resolved_ocr):
            k_label = str(kie_spec.get("requested") or "kie_local")
            k_existing = stage_b["kie_models"].setdefault(
                k_label,
                {"model_label": k_label, "model_path": kie_spec.get("receipt_path"), "suites": {}},
            )
            stage_b["kie_models"][k_label] = _run_kie_model_sweep(
                k_label,
                str(kie_spec["local_path"]),
                kie_suites,
                cache_dir=cache_dir,
                lock=lock,
                dpi=dpi,
                batch_size=kie_batch_size,
                max_tokens=kie_max_tokens,
                max_items=max_items,
                local_files_only=local_files_only,
                existing_report=k_existing if isinstance(k_existing, dict) else None,
                checkpoint_fn=_flush,
            )
            _flush()
        elif kie_spec.get("status") in ("missing_local_model", "missing_vision_weights"):
            stage_b["kie_models"][str(kie_spec.get("requested") or "kie_model")] = {
                "status": f"skipped_{kie_spec['status']}",
                "reason": kie_spec.get("reason"),
            }
            _flush()

    # Step 4 (heavy stitched-PNG OCR, chunked loading): puredocbench_legal_gov:clean(72).
    _run_ocr_subset(heavy_ocr_plan)

    return stage_b


def run_dry_run(
    *,
    stage: str,
    stage_a_suites: Sequence[str],
    stage_b_ocr_suites: Sequence[str],
    stage_b_kie_suites: Sequence[str],
    ocr_model: str,
    kie_model: str | None,
    cache_dir: Path,
    lock: Mapping[str, Any],
    max_items: int | None,
    local_files_only: bool,
) -> dict[str, Any]:
    """Pure-CPU zero-MLX dry-run auditing staged suites, ExtractBench PDFs, and cached model availability."""
    ocr_spec = resolve_kie_model_spec(ocr_model, local_files_only=local_files_only)
    kie_spec = resolve_kie_model_spec(kie_model, local_files_only=local_files_only)

    all_suites = list(dict.fromkeys([*stage_a_suites, *stage_b_ocr_suites, *stage_b_kie_suites]))
    suite_audit: dict[str, Any] = {}
    for s in all_suites:
        try:
            items = _load_suite_items(
                s,
                cache_dir=cache_dir,
                lock=lock,
                max_items=max_items,
                local_files_only=local_files_only,
            )
            if s == "extractbench":
                eb = inspect_extractbench_readiness(items, cache_dir)
                suite_audit[s] = {
                    "status": eb["status"],
                    "n_items": eb["total_items"],
                    "staged_pdfs": eb["staged_pdfs"],
                    "missing_pdfs": eb["missing_pdfs"],
                }
            else:
                suite_audit[s] = {"status": "ready", "n_items": len(items)}
        except Exception as exc:
            suite_audit[s] = {"status": "missing", "error": f"{type(exc).__name__}: {exc}"}

    return {
        "mode": "dry_run",
        "stage": stage,
        "local_files_only": bool(local_files_only),
        "ocr_model": {k: v for k, v in ocr_spec.items() if k != "local_path"},
        "kie_model": {k: v for k, v in kie_spec.items() if k != "local_path"},
        "suites": suite_audit,
    }


def render_markdown_receipt(report: Mapping[str, Any]) -> str:
    """Render a leak-free, pure-ASCII Markdown benchmark receipt from a JSON report."""
    lines: list[str] = [
        "# OCR-9: Gov-Doc, PureDocBench, and Visual KIE Evaluation (Apple M5)",
        "",
    ]

    staging = report.get("staging_status")
    if isinstance(staging, Mapping):
        lines.extend(
            [
                "## Offline Staging Status (`local_files_only=True`)",
                "",
                f"- `nuextract3`: `{staging.get('nuextract3', 'not_staged_locally')}`",
                f"- `qwen3.5-4b-optiq`: `{staging.get('qwen3.5-4b-optiq', 'not_staged_locally')}`",
                f"- `extractbench`: `{staging.get('extractbench', 'skipped_missing_pdfs (0/80)')}`",
                "",
            ]
        )

    stage_a = report.get("stage_a")
    if isinstance(stage_a, Mapping):
        promo = stage_a.get("promotion") or {}
        lines.extend(
            [
                "## Stage A: `--region-routing` Paired ABBA Gate",
                "",
                f"- Decision: **{promo.get('decision', 'UNKNOWN')}** (`promote_to_default = {promo.get('promote_to_default')}`)",
                f"- Combined E2E speedup: `{promo.get('combined_e2e_speedup_x', 0.0):.3f}x` (threshold `>= 1.25x`)",
                f"- Quality regressions: `{promo.get('quality_regressions') or []}`",
                f"- Routed page summary: `{promo.get('routed_page_summary') or {}}`",
                "",
                "| Suite | Base Wall | RR Wall | Speedup | Base Score | RR Score | Delta (pp) | ANE Regions | Native Splice | Native Bypass |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s_name, rec in (promo.get("per_suite") or {}).items():
            lines.append(
                f"| `{s_name}` | `{rec['base_wall_s']:.2f}s` | `{rec['region_routing_wall_s']:.2f}s` | "
                f"`{rec['e2e_speedup_x']:.3f}x` | `{rec['base_primary']:.4f}` | `{rec['region_routing_primary']:.4f}` | "
                f"`{rec['quality_delta_pp']:+.3f}` | `{rec['ane_regions_pages']}` | `{rec['native_splice_pages']}` | "
                f"`{rec['native_bypass_pages']}` |"
            )
        lines.append("")

        raster = stage_a.get("raster_breakdown") or {}
        if raster:
            lines.extend(
                [
                    "### Stage A Raster-Only Breakdown (`ocr_images` on rendered PDFs)",
                    "",
                    "| Suite | Base Wall | RR Wall | Speedup | Delta (pp) | ANE Regions Routed |",
                    "| --- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for s_name, rec in raster.items():
                b_arm = rec["arms"]["base"]
                r_arm = rec["arms"]["region_routing"]
                lines.append(
                    f"| `{s_name}` | `{b_arm['wall_s']:.2f}s` | `{r_arm['wall_s']:.2f}s` | "
                    f"`{rec['e2e_speedup_x']:.3f}x` | `{rec['quality_delta_pp']:+.3f}` | "
                    f"`{r_arm['routing_counts'].get('ane_regions', 0)}` |"
                )
            lines.append("")

    stage_b = report.get("stage_b")
    if isinstance(stage_b, Mapping):
        ocr_suites = stage_b.get("ocr_suites") or {}
        if ocr_suites:
            lines.extend(
                [
                    "## Stage B: Tier-2 Gov-Doc & PureDocBench OCR (`OvisOCR3-8bit`)",
                    "",
                    "| Suite | N | Wall | Peak MLX RAM | Primary Score | Valid | Table QA Issues | Subtotals Verified | Clean Pass Rate |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for key, rec in ocr_suites.items():
                qa = rec.get("table_qa") or {}
                tax = rec.get("error_taxonomy") or {}
                lines.append(
                    f"| `{key}` | `{rec['n_items']}` | `{rec['wall_s']:.2f}s` | `{rec['peak_gb']:.3f} GB` | "
                    f"`{rec['metrics']['primary']:.4f}` | `{rec['n_valid']}/{rec['n_items']}` | "
                    f"`{qa.get('total_issues', 0)}` | `{qa.get('subtotals_verified', 0)}` | "
                    f"`{tax.get('clean_pass_rate', 0.0):.3f}` |"
                )
            lines.append("")

        tu = stage_b.get("missing_tounicode_recovery") or {}
        if tu.get("n_pages", 0) > 0:
            tm = tu["text_mode"]
            mm = tu["markdown_mode"]
            lines.extend(
                [
                    "## Validation Gate 2: Zero-MLX `AppleVisionOCR(output_format='text')` Missing-ToUnicode Recovery",
                    "",
                    f"- Garbled PDFs audited: `{tu['n_pages']}`",
                    f"- `output_format='text'` wall latency: mean `{tm['mean_wall_s']:.3f}s` (min `{tm['min_wall_s']:.3f}s`, max `{tm['max_wall_s']:.3f}s`; within `<=1.55s`: `{tm['within_155s_cap']}/{tu['n_pages']}`)",
                    f"- Text similarity: `text={tm['mean_text_sim']:.4f}` vs `markdown={mm['mean_text_sim']:.4f}`",
                    f"- `output_format='markdown'` false pipe-table detections: `{mm['false_pipe_table_pages']}` pages (`{mm['total_pipe_tables']}` total tables)",
                    "",
                ]
            )

        kie_models = stage_b.get("kie_models") or {}
        if kie_models:
            lines.extend(
                [
                    "## Stage B: Visual JSON KIE (`llguidance` + `field_boxes` + `logprob_confidence`)",
                    "",
                    "| Model | Suite | Status | N | Wall | Peak MLX RAM | Field F1 | ANLS | Valid Schema | Field Boxes Cov |",
                    "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for m_label, m_rec in kie_models.items():
                if not isinstance(m_rec, Mapping) or "suites" not in m_rec:
                    lines.append(
                        f"| `{m_label}` | `--` | `{m_rec.get('status', 'skipped')}` | `0` | `--` | `--` | `--` | `--` | `--` | `--` |"
                    )
                    continue
                for s_name, s_rec in (m_rec.get("suites") or {}).items():
                    if s_rec.get("status") != "ok":
                        lines.append(
                            f"| `{m_label}` | `{s_name}` | `{s_rec.get('status')}` | `{s_rec.get('n_items', 0)}` | `--` | `--` | `--` | `--` | `--` | `--` |"
                        )
                        continue
                    m = s_rec.get("metrics") or {}
                    km = s_rec.get("kie_metadata") or {}
                    anls_s = f"{m['anls']:.4f}" if "anls" in m else "--"
                    lines.append(
                        f"| `{m_label}` | `{s_name}` | `ok` | `{s_rec['n_items']}` | `{s_rec['wall_s']:.2f}s` | "
                        f"`{s_rec['peak_gb']:.3f} GB` | `{m['grounded_field_f1']:.4f}` | `{anls_s}` | "
                        f"`{m['valid_schema_rate']:.4f}` | `{km.get('field_boxes_page_coverage', 0.0):.2f}` |"
                    )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _parse_csv(raw: str) -> list[str]:
    return [tok.strip() for tok in str(raw or "").split(",") if tok.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OCR-9 Two-Stage Base M5 Gov-Doc, PureDocBench, and Visual KIE Benchmark")
    p.add_argument("--stage", choices=("a", "b", "all"), default="a", help="Stage A gate, Stage B Tier-2 sweep, or both.")
    p.add_argument("--dry-run", action="store_true", default=False, help="Pure-CPU staged-suite & cached-model audit.")
    p.add_argument("--ocr-model", default="ovisocr3", help="OCR model preset or local path (default: ovisocr3).")
    p.add_argument(
        "--kie-model",
        default="qwen3.5-9b-optiq",
        help="Local KIE VLM alias or snapshot path (qwen3.5-9b-optiq, qwen3.5-4b-bf16, qwen3.5-4b-optiq, nuextract3, ovisocr3, none).",
    )
    p.add_argument("--stage-a-suites", default=",".join(STAGE_A_DEFAULT_SUITES))
    p.add_argument("--no-raster-breakdown", action="store_true", default=False)
    p.add_argument("--stage-b-ocr-suites", default=",".join(STAGE_B_DEFAULT_OCR_SUITES))
    p.add_argument("--stage-b-kie-suites", default=",".join(STAGE_B_DEFAULT_KIE_SUITES))
    p.add_argument("--include-puredoc-real", action="store_true", default=False)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--kie-batch-size", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--kie-max-tokens", type=int, default=1536)
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--allow-download", action="store_true", default=False, help="Allow HF Hub downloads (off by default).")
    p.add_argument("--resume", action="store_true", default=False, help="Resume from existing --out checkpoint JSON.")
    p.add_argument("--out", default="artifacts/ocr9_tier2_m5.json")
    p.add_argument("--md-out", default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    local_files_only = not bool(args.allow_download)
    cache_dir = resolve_cache_dir(args.cache_dir)
    lock, lock_sha = load_lockfile()

    stage_a_suites = _parse_csv(args.stage_a_suites)
    stage_b_ocr_suites = _parse_csv(args.stage_b_ocr_suites)
    stage_b_kie_suites = _parse_csv(args.stage_b_kie_suites)

    out_path = Path(args.out)
    md_path = Path(args.md_out) if args.md_out else None

    report: dict[str, Any] = {}
    if args.resume and out_path.is_file():
        try:
            loaded_prev = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(loaded_prev, dict):
                report = loaded_prev
                print(f"[ocr9] loaded checkpoint for --resume from {out_path}", flush=True)
        except Exception as exc:
            print(f"[ocr9] ignoring unreadable resume file {out_path}: {exc}", flush=True)

    report.update(
        {
            "schema_version": 1,
            "ticket": "OCR-9",
            "stage": args.stage,
            "lockfile_sha256": lock_sha,
            "local_files_only": local_files_only,
            "staging_status": build_staging_status(
                cache_dir=cache_dir,
                lock=lock,
                max_items=args.max_items,
                local_files_only=local_files_only,
            ),
        }
    )

    def _checkpoint() -> None:
        _atomic_write_receipt(report, out_path, md_path)

    if args.dry_run:
        report["dry_run"] = run_dry_run(
            stage=args.stage,
            stage_a_suites=stage_a_suites,
            stage_b_ocr_suites=stage_b_ocr_suites,
            stage_b_kie_suites=stage_b_kie_suites,
            ocr_model=args.ocr_model,
            kie_model=args.kie_model,
            cache_dir=cache_dir,
            lock=lock,
            max_items=args.max_items,
            local_files_only=local_files_only,
        )
    else:
        with _gpu_validation_lock():
            if args.stage in ("a", "all"):
                report["stage_a"] = run_stage_a(
                    suites=stage_a_suites,
                    ocr_model=args.ocr_model,
                    cache_dir=cache_dir,
                    lock=lock,
                    dpi=int(args.dpi),
                    batch_size=int(args.batch_size),
                    max_tokens=int(args.max_tokens),
                    rounds=int(args.rounds),
                    max_items=args.max_items,
                    local_files_only=local_files_only,
                    include_raster_breakdown=not bool(args.no_raster_breakdown),
                )
                _checkpoint()
            if args.stage in ("b", "all"):
                existing_sb = report.setdefault("stage_b", {})
                report["stage_b"] = run_stage_b(
                    ocr_suites=stage_b_ocr_suites,
                    kie_suites=stage_b_kie_suites,
                    ocr_model=args.ocr_model,
                    kie_model=args.kie_model,
                    include_puredoc_real=bool(args.include_puredoc_real),
                    cache_dir=cache_dir,
                    lock=lock,
                    dpi=int(args.dpi),
                    batch_size=int(args.batch_size),
                    kie_batch_size=int(args.kie_batch_size),
                    max_tokens=int(args.max_tokens),
                    kie_max_tokens=int(args.kie_max_tokens),
                    max_items=args.max_items,
                    local_files_only=local_files_only,
                    existing_stage_b=existing_sb if isinstance(existing_sb, dict) else None,
                    checkpoint_fn=_checkpoint,
                )

    _checkpoint()
    print(f"[ocr9] wrote {out_path}")
    if md_path is not None:
        print(f"[ocr9] wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
