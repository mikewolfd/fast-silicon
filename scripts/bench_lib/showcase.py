#!/usr/bin/env python3
"""Honest 5-Workload Showcase Suite for ``fast-silicon`` (zero top-level MLX imports).

Workloads:
  1. ``bulk_indexing``     — 1K–2K real ``nanobeir_en``/``legalbench_rag`` passages
                             (``fast-bge-small``, ``fast-embeddinggemma-2``) + real
                             ``longembed/2wikimqa`` & per-context-length (``4K/8K/16K/32K``)
                             ``passkey`` (``fast-pplx``) comparing ``fast-*`` vs vanilla stock MLX
                             vs length-sorted stock MLX.
  2. ``shared_prefix_etl`` — Public 128-doc heterogeneous corpus
                             (``configs/showcase_128_public_etl.json``) + shared system prompt +
                             15-field grounded JSON schema (``B=32..128``), attribution ladder
                             (``stock_vanilla`` -> ``stock_length_sorted`` -> ``fast``), matched-length
                             controlled decode arm (``ignore_eos`` / fixed budget) + E2E
                             ``Valid & Accurate Docs/min``, repeat-loop count,
                             ``output_token_inflation_ratio``, and content-addressed stock caching.
  3. ``mixed_pdf_ocr``     — Pinned real PDF manifest (``configs/showcase_mixed_pdf.json``:
                             42 ``olmocr_bench`` PDFs [31 native + 11 scanned] + 21 leak-clean
                             ``us_gov_ocr`` items), comparing ``FastOCR(backend="auto")`` vs forced
                             raster VLM (``native_text_bypass=False``) vs ``public-ovis-mlx-vlm``
                             & ``public-pypdfium2`` (TEDS / NED / olmOCR score + ``pp/s``).
  4. ``capacity_cliff``    — Isolated-worker batch (``B=1..128``) & context (``S=2K..32K``) ladder
                             across ``fast-*`` vs stock MLX via ``run_isolated_json_worker`` under
                             ``gpu_validation_lock``, emitting strict status enum
                             (``OK`` / ``SWAP_CLIFF`` / ``GUARD_TRIP`` / ``METAL_OOM`` /
                             ``SIGKILL_OOM``), 4-bucket peak GB, and exact max-clean batch/context.
  5. ``cpu_hybrid_100k``   — Invokes ``scripts/bench_cpu_hybrid_100k.py`` (0.0 GB GPU RAM, zero MLX)
                             and folds its receipt into the unified Showcase scorecard & Pareto SVG.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import nullcontext
import hashlib
from html import escape as _xml_escape
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence
import warnings

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_FAST_SHARED_SRC = _REPO_ROOT / "packages" / "fast-shared" / "src"
for _p in (_FAST_SHARED_SRC, _SCRIPTS_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bench_lib.stock_cache import (  # noqa: E402
    StockCacheKey,
    lookup_stock_baseline,
    store_stock_baseline,
)
from fast_shared.bench import (  # noqa: E402
    gpu_validation_lock,
    read_host_swap_used_mib,
    resolve_hf_snapshot,
    resolve_package_home,
    run_isolated_json_worker,
    write_worker_json,
)
from fast_shared.outcome_eval import (  # noqa: E402
    chunk_document_char_spans,
    evaluate_olmocr_bench,
    evaluate_retrieval_rankings,
    evaluate_us_gov_ocr,
    load_legalbench_rag,
    load_liquidai_extraction,
    load_lockfile,
    load_longembed_subset,
    load_nanobeir_subset,
    load_olmocr_bench,
    load_us_gov_ocr,
    repeat_4gram_rate,
    resolve_cache_dir,
    validate_against_jsonschema,
)

SCHEMA_VERSION = 1

WORKLOAD_NAMES: tuple[str, ...] = (
    "bulk_indexing",
    "shared_prefix_etl",
    "mixed_pdf_ocr",
    "capacity_cliff",
    "cpu_hybrid_100k",
    "interactive_multiturn",
)

INTERACTIVE_MULTITURN_PACKAGES: tuple[str, ...] = (
    "fast-gemma4",
    "fast-qwen3",
)

CAPACITY_CLIFF_STATUSES: tuple[str, ...] = (
    "OK",
    "SWAP_CLIFF",
    "GUARD_TRIP",
    "METAL_OOM",
    "SIGKILL_OOM",
    "TIMEOUT",
)

DEFAULT_ETL_CONFIG_PATH: Path = _REPO_ROOT / "configs" / "showcase_128_public_etl.json"
DEFAULT_MIXED_PDF_CONFIG_PATH: Path = _REPO_ROOT / "configs" / "showcase_mixed_pdf.json"
DEFAULT_LONGEMBED_CONTEXT_LENGTHS: tuple[int, ...] = (4096, 8192, 16384, 32768)
DEFAULT_LONGEMBED_CORPUS_CAP: int = 50
SMOKE_LONGEMBED_CORPUS_CAP: int = 12
DEFAULT_LONGEMBED_DOC_POOLING: str = "w512_ov64_maxsim"
DEFAULT_LONGEMBED_WINDOW_TOKENS: int = 512
DEFAULT_LONGEMBED_WINDOW_OVERLAP: int = 64
DEFAULT_EMB2_MAX_LENGTH: int = 2048
DEFAULT_BGE_MAX_LENGTH: int = 512
DEFAULT_OCR_RENDER_DPI: int = 300
DEFAULT_ETL_BATCH_SIZES: tuple[int, ...] = (32, 64, 128)
DEFAULT_CLIFF_BATCH_LADDER: tuple[int, ...] = (1, 4, 8, 16, 32, 64, 128)
DEFAULT_CLIFF_CONTEXT_LADDER: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768)

BULK_INDEXING_PAIRS: tuple[tuple[str, str], ...] = (
    ("fast-bge-small", "public-bge-small"),
    ("fast-embeddinggemma-2", "public-embeddinggemma-2"),
    ("fast-pplx", "public-pplx"),
)

ETL_LLM_PAIRS: tuple[tuple[str, str], ...] = (
    ("fast-gemma4", "public-gemma4"),
    ("fast-qwen3", "public-qwen3.5"),
    ("fast-gpt-oss", "public-gpt-oss"),
    ("fast-qwen4", "public-qwen4"),
)

CAPACITY_CLIFF_PAIRS: tuple[tuple[str, str], ...] = (
    ("fast-gemma4", "public-gemma4"),
    ("fast-qwen3", "public-qwen3.5"),
    ("fast-gpt-oss", "public-gpt-oss"),
    ("fast-qwen4", "public-qwen4"),
    ("fast-pplx", "public-pplx"),
)

_PUBLIC_PY_TELEM_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def _safe_dist_version(dist_name: str) -> str:
    try:
        return str(importlib.metadata.version(dist_name))
    except Exception:
        return "unknown"


def _same_python_exe(candidate: str | Path | None) -> bool:
    if not candidate:
        return True
    # Compare logical (abspath) paths rather than symlink-resolved paths so two
    # virtual environments sharing the same underlying Python binary on macOS
    # are NOT treated as the same venv during telemetry probing.
    cand_norm = os.path.abspath(os.path.expanduser(str(candidate).strip()))
    cur_norm = os.path.abspath(sys.executable)
    return cand_norm == cur_norm


def probe_public_python_telemetry(
    public_python: str | Path | None,
    stock_pkg: str | None = None,
) -> dict[str, Any]:
    """Probe ``mlx_ver``, ``backend_pkg_ver``, and ``omlx_patched`` inside ``public_python`` without importing MLX."""
    from _outcome_public_backends import _BACKEND_PKG_FOR_STOCK, detect_omlx_patched

    pkg_key = str(stock_pkg or "").strip()
    if _same_python_exe(public_python):
        cache_k = (str(Path(sys.executable).resolve()), pkg_key)
        hit = _PUBLIC_PY_TELEM_CACHE.get(cache_k)
        if hit is not None:
            return dict(hit)
        res = detect_omlx_patched(pkg_key or None)
        _PUBLIC_PY_TELEM_CACHE[cache_k] = dict(res)
        return res

    py_str = str(Path(str(public_python)).expanduser())
    cache_k = (py_str, pkg_key)
    hit = _PUBLIC_PY_TELEM_CACHE.get(cache_k)
    if hit is not None:
        return dict(hit)

    probe_code = (
        "import importlib.metadata as im, importlib.util as iu, json, sys\n"
        "from pathlib import Path\n"
        f"pkg_map = {dict(_BACKEND_PKG_FOR_STOCK)!r}\n"
        f"pkg_name = {pkg_key!r}\n"
        "def ver(d):\n"
        "    try: return str(im.version(d))\n"
        "    except Exception: return None\n"
        "omlx_patched, omlx_reason = False, None\n"
        "try: omlx_spec = iu.find_spec('omlx')\n"
        "except Exception: omlx_spec = None\n"
        "if omlx_spec is not None:\n"
        "    omlx_patched, omlx_reason = True, 'omlx_pkg_installed'\n"
        "vlm_origin = None\n"
        "try: vlm_spec = iu.find_spec('mlx_vlm')\n"
        "except Exception: vlm_spec = None\n"
        "if vlm_spec is not None and vlm_spec.origin:\n"
        "    vlm_origin = str(vlm_spec.origin)\n"
        "    parts = {p.lower() for p in Path(vlm_origin).parts}\n"
        "    if (not omlx_patched) and ('omlx' in parts or '/omlx/' in vlm_origin.lower()):\n"
        "        omlx_patched, omlx_reason = True, 'mlx_vlm_omlx_origin'\n"
        "mlx_v = ver('mlx') or 'unknown'\n"
        "pref = pkg_map.get(pkg_name)\n"
        "if pref:\n"
        "    bv = ver(pref)\n"
        "    bpv = f'{pref}=={bv}' if bv else f'{pref}==unknown'\n"
        "else:\n"
        "    bpv = 'unknown'\n"
        "    for c in ('mlx-vlm', 'mlx-lm', 'mlx-embeddings'):\n"
        "        bv = ver(c)\n"
        "        if bv:\n"
        "            bpv = f'{c}=={bv}'\n"
        "            break\n"
        "print(json.dumps({'omlx_patched': omlx_patched, 'omlx_reason': omlx_reason, "
        "'omlx_version': ver('omlx'), 'mlx_ver': mlx_v, 'backend_pkg': pref, "
        "'backend_pkg_ver': bpv, 'mlx_vlm_origin': vlm_origin}))\n"
    )
    try:
        proc = subprocess.run(
            [py_str, "-c", probe_code],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            if isinstance(parsed, dict):
                _PUBLIC_PY_TELEM_CACHE[cache_k] = dict(parsed)
                return parsed
    except Exception:
        pass
    fallback = detect_omlx_patched(pkg_key or None)
    _PUBLIC_PY_TELEM_CACHE[cache_k] = dict(fallback)
    return fallback


def probe_host_metadata_no_mlx(public_python: str | Path | None = None) -> dict[str, Any]:
    """Read chip, memory, OS, and installed MLX package versions without importing ``mlx``."""
    sys_name = platform.system()
    chip = f"{sys_name} {platform.machine()}"
    mem_gb = 0.0
    macos_ver = platform.mac_ver()[0] if sys_name == "Darwin" else platform.release()
    if sys_name == "Darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if brand:
                chip = brand
        except Exception:
            pass
        try:
            raw_mem = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            mem_gb = round(int(raw_mem) / float(1024**3), 2)
        except Exception:
            pass
    elif sys_name == "Linux":
        p_mem = Path("/proc/meminfo")
        if p_mem.is_file():
            for line in p_mem.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        mem_gb = round(int(parts[1]) / float(1024**2), 2)
                    break

    stock_meta = probe_public_python_telemetry(public_python)
    return {
        "chip": chip,
        "mem_gb": mem_gb,
        "system": sys_name,
        "machine": platform.machine(),
        "macos_ver": str(macos_ver or "unknown"),
        "python_ver": platform.python_version(),
        "mlx_ver": stock_meta["mlx_ver"],
        "omlx_patched": bool(stock_meta["omlx_patched"]),
        "omlx_reason": stock_meta["omlx_reason"],
        "backend_pkg_ver": stock_meta["backend_pkg_ver"],
    }


def _resolve_stock_snapshot_sha(stock_pkg: str) -> str:
    from _outcome_public_backends import (
        _STOCK_HF_REPOS,
        _has_complete_safetensors_snapshot,
        resolve_public_cat5_vlm_snapshot,
    )

    if stock_pkg == "public-ovis-mlx-vlm":
        snap, model_id = resolve_public_cat5_vlm_snapshot(stock_pkg)
        if snap is None:
            return "unpinned"
        if snap.parent.name == "snapshots":
            return f"{model_id}:{snap.name}"
        h = hashlib.sha256()
        for rel_name in ("sha256_manifest.json", "config.json", "model.safetensors.index.json"):
            fp = snap / rel_name
            if fp.is_file():
                h.update(rel_name.encode("utf-8"))
                h.update(fp.read_bytes())
        return f"{model_id}:{h.hexdigest()[:12]}"

    if stock_pkg == "public-gpt-oss":
        for repo in _STOCK_HF_REPOS.get(stock_pkg, ()):
            snap = resolve_hf_snapshot(repo)
            if _has_complete_safetensors_snapshot(snap):
                assert snap is not None
                return str(snap.name)
        return "unpinned"

    for repo in _STOCK_HF_REPOS.get(stock_pkg, ()):
        snap = resolve_hf_snapshot(repo)
        if snap is not None:
            return str(snap.name)
    return "unpinned"


def _canonical_model_id_from_dir(raw_path: str | Path) -> str:
    """Decode HF cache snapshot dirs ``.../models--<org>--<repo>/snapshots/<sha>`` into ``<org>/<repo>``."""
    p = Path(str(raw_path)).expanduser()
    if p.parent.name == "snapshots" and p.parent.parent.name.startswith("models--"):
        parts = p.parent.parent.name[len("models--") :].split("--", 1)
        if len(parts) == 2 and parts[0] and parts[1]:
            return f"{parts[0]}/{parts[1]}"
    return p.name


def _resolve_fast_ocr_model_id(ocr: Any | None = None) -> str:
    """Resolve a canonical, leak-free ``model_id`` for ``fast-ocr`` without eagerly importing MLX."""
    from _outcome_public_backends import _has_complete_safetensors_snapshot

    if ocr is not None:
        ovis_eng = getattr(ocr, "_ovis", None)
        mdir = getattr(ovis_eng, "model_dir", None)
        if mdir:
            return _canonical_model_id_from_dir(mdir)
        mpath = getattr(ocr, "model_path", None)
        if mpath:
            return _canonical_model_id_from_dir(mpath)

    env_model = os.environ.get("FAST_OCR_MODEL_DIR", "").strip()
    if env_model:
        return _canonical_model_id_from_dir(env_model)

    x4v_env = os.environ.get("FAST_OCR_OVIS3_X4V_MODEL_DIR", "").strip()
    x4v_cands = [Path(x4v_env).expanduser()] if x4v_env else []
    x4v_cands.append(Path.home() / ".cache" / "fast-silicon" / "ovisocr3_x4v")
    for cand in x4v_cands:
        if _has_complete_safetensors_snapshot(cand) and (cand / "script_head_lead_w4.safetensors").is_file():
            return "ovisocr3_x4v"

    o3_env = os.environ.get("FAST_OCR_OVIS3_MODEL_DIR", "").strip()
    o3_cands = [Path(o3_env).expanduser()] if o3_env else []
    o3_cands.append(Path.home() / ".cache" / "fast-silicon" / "ovisocr3_8bit")
    for cand in o3_cands:
        if _has_complete_safetensors_snapshot(cand):
            return "ovisocr3_8bit"

    if _has_complete_safetensors_snapshot(resolve_hf_snapshot("mlx-community/OvisOCR2-8bit")):
        return "mlx-community/OvisOCR2-8bit"
    return "ovisocr2"


def fold_showcase_manifest_sha(
    base_manifest_sha: str,
    *,
    workload: str,
    decode_mode: str = "default",
    max_tokens: int | None = None,
    extra_tag: str | None = None,
) -> str:
    """Fold ``decode_mode``, ``max_tokens``, and ``extra_tag`` cleanly into ``manifest_sha`` to prevent stock-cache collisions."""
    payload: dict[str, Any] = {
        "base_manifest_sha": str(base_manifest_sha).strip(),
        "workload": str(workload).strip(),
        "decode_mode": str(decode_mode).strip(),
        "max_tokens": None if max_tokens is None else int(max_tokens),
    }
    if extra_tag:
        payload["extra_tag"] = str(extra_tag).strip()
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_showcase_stock_cache_key(
    *,
    stock_pkg: str,
    base_manifest_sha: str,
    lock_sha: str,
    workload: str,
    length_sorted: bool,
    batch_size: int | str | None,
    decode_mode: str = "default",
    max_tokens: int | None = None,
    extra_tag: str | None = None,
    host_meta: Mapping[str, Any] | None = None,
    public_python: str | Path | None = None,
    model_snapshot_sha: str | None = None,
    omlx_patched: bool | None = None,
    backend_pkg_ver: str | None = None,
    mlx_ver: str | None = None,
) -> StockCacheKey:
    """Build a canonical 12-field ``StockCacheKey`` with folded ``decode_mode`` / ``max_tokens`` and target venv telemetry."""
    meta = dict(host_meta) if host_meta is not None else probe_host_metadata_no_mlx(public_python=public_python)
    pkg_telem = probe_public_python_telemetry(public_python, stock_pkg)
    folded_manifest_sha = fold_showcase_manifest_sha(
        base_manifest_sha,
        workload=workload,
        decode_mode=decode_mode,
        max_tokens=max_tokens,
        extra_tag=extra_tag,
    )
    eff_mlx_ver = str(
        mlx_ver
        or (pkg_telem["mlx_ver"] if pkg_telem.get("mlx_ver") not in (None, "", "unknown") else meta.get("mlx_ver") or "unknown")
    )
    return StockCacheKey(
        stock_pkg=stock_pkg,
        model_snapshot_sha=model_snapshot_sha or _resolve_stock_snapshot_sha(stock_pkg),
        manifest_sha=folded_manifest_sha,
        lock_sha=lock_sha,
        chip=str(meta.get("chip") or "unknown"),
        mem_gb=float(meta.get("mem_gb") or 0.0),
        macos_ver=str(meta.get("macos_ver") or "unknown"),
        mlx_ver=eff_mlx_ver,
        backend_pkg_ver=str(backend_pkg_ver or pkg_telem["backend_pkg_ver"]),
        omlx_patched=bool(pkg_telem["omlx_patched"] if omlx_patched is None else omlx_patched),
        length_sorted=bool(length_sorted),
        batch_size=batch_size,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pinned Manifest Loaders & Item Resolvers
# ---------------------------------------------------------------------------


def load_showcase_etl_manifest(path: str | Path | None = None) -> tuple[dict[str, Any], str]:
    """Load and validate ``configs/showcase_128_public_etl.json`` and return ``(doc, sha256)``."""
    cfg_path = Path(path).expanduser().resolve() if path is not None else DEFAULT_ETL_CONFIG_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing Showcase ETL manifest: {cfg_path}")
    doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    items = doc.get("items")
    if not isinstance(items, list) or len(items) != 128:
        raise ValueError(f"Expected 128 items in {cfg_path}, got {len(items) if isinstance(items, list) else type(items)}")
    ids = [str(it.get("id") or "") for it in items]
    if len(set(ids)) != 128 or any(not x for x in ids):
        raise ValueError(f"Showcase ETL manifest {cfg_path} must contain 128 unique non-empty IDs")
    schema = doc.get("shared_json_schema")
    if not isinstance(schema, dict) or len(schema.get("properties") or {}) != 15:
        raise ValueError(f"Showcase ETL manifest {cfg_path} must define a 15-field shared_json_schema")
    fmt = doc.get("json_formatting") or {}
    if fmt.get("compact_separators_forbidden") is not True:
        raise ValueError("Showcase ETL manifest must enforce tokenizer-friendly JSON formatting")
    return doc, _sha256_file(cfg_path)


def load_showcase_mixed_pdf_manifest(path: str | Path | None = None) -> tuple[dict[str, Any], str]:
    """Load and validate ``configs/showcase_mixed_pdf.json`` and return ``(doc, sha256)``."""
    cfg_path = Path(path).expanduser().resolve() if path is not None else DEFAULT_MIXED_PDF_CONFIG_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing Showcase Mixed-PDF manifest: {cfg_path}")
    doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    olm_items = doc.get("olmocr_bench_items")
    gov_items = doc.get("us_gov_ocr_items")
    if not isinstance(olm_items, list) or len(olm_items) != 42:
        raise ValueError(f"Expected 42 olmocr_bench PDFs in {cfg_path}")
    n_native = sum(1 for x in olm_items if x.get("expected_route") == "native_text")
    n_scanned = sum(1 for x in olm_items if x.get("expected_route") == "ocr")
    if n_native != 31 or n_scanned != 11:
        raise ValueError(f"Expected 31 native + 11 scanned olmocr_bench PDFs, got {n_native}+{n_scanned}")
    if not isinstance(gov_items, list) or not gov_items:
        raise ValueError(f"Expected non-empty us_gov_ocr_items in {cfg_path}")
    return doc, _sha256_file(cfg_path)


def _extract_pdf_text_pypdfium2(pdf_path: Path, *, page_index: int = 0, max_chars: int = 8000) -> str:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        if len(doc) == 0:
            return ""
        pidx = max(0, min(int(page_index), len(doc) - 1))
        page = doc[pidx]
        tp = page.get_textpage()
        txt = tp.get_text_bounded() or ""
        tp.close()
        page.close()
        return txt.strip()[:max_chars]
    finally:
        doc.close()


def resolve_showcase_etl_items(
    manifest: Mapping[str, Any],
    *,
    cache_dir: str | Path | None = None,
    max_items: int | None = None,
    max_doc_chars: int = 6000,
    local_files_only: bool = True,
) -> list[dict[str, Any]]:
    """Resolve ID-referenced items from ``showcase_128_public_etl.json`` against local cache."""
    cdir = resolve_cache_dir(cache_dir)
    raw_items = list(manifest.get("items") or ())
    if max_items is not None:
        raw_items = raw_items[: int(max_items)]

    # Pre-index liquidai_extraction and us_gov_ocr manifests lazily only when needed.
    liq_by_id: dict[str, dict[str, Any]] = {}
    if any(it.get("dataset") == "liquidai_extraction" for it in raw_items):
        for row in load_liquidai_extraction(max_items=150, cache_dir=cdir, local_files_only=local_files_only):
            liq_by_id[str(row["id"])] = row

    gov_gold_by_id: dict[str, dict[str, Any]] = {}
    gov_manifest_path = cdir / "us_gov_ocr" / "manifest.json"
    if any(it.get("dataset") == "us_gov_ocr" for it in raw_items) and gov_manifest_path.is_file():
        gm = json.loads(gov_manifest_path.read_text(encoding="utf-8"))
        for row in gm.get("items", gm) if isinstance(gm, dict) else gm:
            gov_gold_by_id[str(row["id"])] = row

    resolved: list[dict[str, Any]] = []
    for it in raw_items:
        ds = str(it.get("dataset") or "")
        sid = str(it.get("source_id") or "")
        rel = str(it.get("cache_rel_path") or "")
        fp = cdir / rel
        text = ""
        if ds == "legalbench_rag":
            if fp.is_file():
                text = fp.read_text(encoding="utf-8", errors="replace").strip()[:max_doc_chars]
        elif ds == "liquidai_extraction":
            row = liq_by_id.get(sid)
            if row is not None:
                text = str(row.get("document") or "").strip()[:max_doc_chars]
        elif ds == "olmocr_bench":
            if fp.is_file() and fp.suffix.lower() == ".pdf":
                text = _extract_pdf_text_pypdfium2(fp, page_index=int(it.get("page_index") or 0), max_chars=max_doc_chars)
            if not text:
                text = (
                    f"[Scanned PDF Page] id={it['id']} category={it.get('category', 'unknown')} "
                    f"file={Path(rel).name}"
                )
        elif ds == "us_gov_ocr":
            if fp.is_file() and fp.suffix.lower() == ".pdf":
                text = _extract_pdf_text_pypdfium2(fp, page_index=int(it.get("page_index") or 0), max_chars=max_doc_chars)
            if not text:
                grow = gov_gold_by_id.get(sid) or {}
                blocks = grow.get("text_blocks") or []
                if blocks:
                    block_txts = [
                        str(b.get("text", "") if isinstance(b, Mapping) else b).strip()
                        for b in blocks
                    ]
                    text = "\n".join(t for t in block_txts if t)[:max_doc_chars]
                if not text:
                    text = f"[Archival Scan] id={it['id']} category={it.get('category', 'us_gov_ocr')}"
        resolved.append({**dict(it), "resolved_path": str(fp), "text": text})
    return resolved


# ---------------------------------------------------------------------------
# Workload 1 Helpers: Per-Context-Length LongEmbed Enforcement
# ---------------------------------------------------------------------------


def build_longembed_per_length_specs(
    context_lengths: Sequence[int] = DEFAULT_LONGEMBED_CONTEXT_LENGTHS,
) -> list[dict[str, Any]]:
    """Build strictly isolated per-context-length specs (never pooling multiple lengths)."""
    specs: list[dict[str, Any]] = []
    for raw_len in context_lengths:
        length = int(raw_len)
        if length <= 0:
            raise ValueError(f"context length must be positive, got {raw_len!r}")
        specs.append(
            {
                "subset": "passkey",
                "context_lengths": [length],
                "label": f"passkey_{length}",
                "pooled": False,
            }
        )
    return specs


def load_longembed_per_length(
    subset: str = "passkey",
    *,
    context_lengths: Sequence[int] = DEFAULT_LONGEMBED_CONTEXT_LENGTHS,
    max_queries_per_length: int | None = None,
    lock: Mapping[str, Any] | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = True,
    loader_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[int, dict[str, Any]]:
    """Load LongEmbed strictly one context length at a time (forbidding cross-length pooling)."""
    eff_loader = load_longembed_subset if loader_fn is None else loader_fn
    out: dict[int, dict[str, Any]] = {}
    for spec in build_longembed_per_length_specs(context_lengths):
        ctx_list = list(spec["context_lengths"])
        assert len(ctx_list) == 1, "LongEmbed passkey MUST be evaluated per single context length"
        ctx_len = int(ctx_list[0])
        pack = eff_loader(
            subset,
            context_lengths=[ctx_len],
            max_queries=max_queries_per_length,
            lock=lock,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        q_lens = set((pack.get("query_context_lengths") or {}).values())
        if len(q_lens) > 1:
            raise ValueError(
                f"Cross-length pooling violation in LongEmbed {subset} for length {ctx_len}: observed {sorted(q_lens)}"
            )
        out[ctx_len] = pack
    return out


def select_capped_longembed_corpus(
    pack: Mapping[str, Any],
    *,
    corpus_cap: int | None = DEFAULT_LONGEMBED_CORPUS_CAP,
) -> tuple[list[str], int]:
    """Select 100% of gold relevant doc IDs for ``pack['queries']`` plus sorted distractors up to ``corpus_cap``."""
    corpus = pack.get("corpus") or {}
    queries = pack.get("queries") or {}
    qrels = pack.get("qrels") or {}
    q_ids = sorted(queries.keys())
    gold_dids = sorted(
        {
            did
            for qid in q_ids
            for did, rel in (qrels.get(qid) or {}).items()
            if float(rel) > 0.0 and did in corpus
        }
    )
    if corpus_cap is None:
        return sorted(corpus.keys()), len(gold_dids)
    gold_set = set(gold_dids)
    target = max(len(gold_dids), max(1, int(corpus_cap)))
    distractors = [did for did in sorted(corpus.keys()) if did not in gold_set][: max(0, target - len(gold_dids))]
    return sorted(gold_dids + distractors), len(gold_dids)


def _encode_multivector_via_ctx(
    doc_ids: Sequence[str],
    doc_texts: Sequence[str],
    enc_ctx: Callable[[list[list[str]]], list[Any]],
    *,
    window_tokens: int = DEFAULT_LONGEMBED_WINDOW_TOKENS,
    overlap: int = DEFAULT_LONGEMBED_WINDOW_OVERLAP,
    embed_dim: int = 1024,
) -> tuple[Any, Any]:
    """Encode long documents into ``(flat_window_vecs, doc_offsets)`` via a contextual chunk adapter."""
    import numpy as np

    chunk_chars = max(256, int(window_tokens) * 4)
    overlap_chars = max(0, min(chunk_chars // 2, int(overlap) * 4))
    doc_groups: list[list[str]] = []
    for did, text in zip(doc_ids, doc_texts):
        if text and text.strip():
            spans = chunk_document_char_spans(did, text, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
            doc_groups.append([ch.text for ch in spans] if spans else [text])
        else:
            doc_groups.append([""])
    ctx_mats = enc_ctx(doc_groups)
    offsets = [0]
    mats_out: list[np.ndarray] = []
    for mat in ctx_mats:
        arr = np.asarray(mat, dtype=np.float32)
        if arr.size == 0:
            offsets.append(offsets[-1])
            continue
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        mats_out.append(arr)
        offsets.append(offsets[-1] + int(arr.shape[0]))
    flat_wins = np.vstack(mats_out) if mats_out else np.zeros((0, embed_dim), dtype=np.float32)
    return flat_wins, np.asarray(offsets, dtype=np.int32)


def evaluate_windowed_maxsim_rankings(
    q_ids: Sequence[str],
    q_vecs: Any,
    d_ids: Sequence[str],
    flat_wins: Any,
    doc_offsets: Any,
    qrels: Mapping[str, Mapping[str, float]],
    *,
    agg: str = "maxsim",
    k: int = 10,
) -> dict[str, Any]:
    """Score multi-window document embeddings via ``score_document_windows`` (mirroring ``benchmark_outcomes.py``)."""
    import numpy as np
    from fast_shared.outcome_eval.retrieval import check_embedding_validity, dcg_at_k
    from fast_shared.retrieval_index import score_document_windows

    k_int = int(k)
    q_arr = np.asarray(q_vecs, dtype=np.float64)
    w_arr = np.asarray(flat_wins, dtype=np.float64)
    if q_arr.size == 0 or w_arr.size == 0 or not d_ids:
        return {"n_docs": len(d_ids), f"ndcg@{k_int}": 0.0, f"mrr@{k_int}": 0.0, f"recall@{k_int}": 0.0}
    win_sims = q_arr @ w_arr.T
    doc_sims = score_document_windows(win_sims, doc_offsets, agg=agg)  # type: ignore[arg-type]
    q_ok = check_embedding_validity(q_vecs, expect_unit_norm=True)
    d_ok = bool(np.all(check_embedding_validity(flat_wins, expect_unit_norm=True)))
    avail_dids = set(d_ids)
    eff_k = min(k_int, len(d_ids))
    per_ndcg: list[float] = []
    per_mrr: list[float] = []
    per_rec: list[float] = []
    for qi, qid in enumerate(q_ids):
        pos = {did: float(sc) for did, sc in (qrels.get(qid) or {}).items() if float(sc) > 0.0}
        if not pos:
            continue
        row_sim = doc_sims[qi]
        if not (bool(q_ok[qi]) and d_ok and pos.keys() <= avail_dids and bool(np.all(np.isfinite(row_sim)))):
            per_ndcg.append(0.0)
            per_mrr.append(0.0)
            per_rec.append(0.0)
            continue
        order = np.argsort(-row_sim, kind="mergesort")[:eff_k]
        rels = [pos.get(d_ids[int(di)], 0.0) for di in order]
        idcg = dcg_at_k(sorted(pos.values(), reverse=True), k_int)
        per_ndcg.append((dcg_at_k(rels, k_int) / idcg) if idcg > 0.0 else 0.0)
        per_mrr.append(next((1.0 / float(ri + 1) for ri, rv in enumerate(rels) if rv > 0.0), 0.0))
        per_rec.append(float(sum(1 for rv in rels if rv > 0.0)) / float(len(pos)))
    return {
        "n_docs": len(d_ids),
        f"ndcg@{k_int}": float(np.mean(per_ndcg)) if per_ndcg else 0.0,
        f"mrr@{k_int}": float(np.mean(per_mrr)) if per_mrr else 0.0,
        f"recall@{k_int}": float(np.mean(per_rec)) if per_rec else 0.0,
    }


# ---------------------------------------------------------------------------
# Workload 2 Helpers: ETL Scoring, Attribution Ladder & Diagnostics
# ---------------------------------------------------------------------------


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    s = str(raw_text or "").strip()
    if not s:
        return None
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    first = s.find("{")
    last = s.rfind("}")
    if first >= 0 and last > first:
        try:
            parsed = json.loads(s[first : last + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _norm_grounding_str(val: str) -> str:
    return re.sub(r"\s+", " ", str(val or "").strip().lower())


def score_etl_outputs(
    outputs: Sequence[str],
    source_texts: Sequence[str],
    schema: Mapping[str, Any],
    *,
    wall_sec: float,
    token_counts: Sequence[int] | None = None,
    reference_token_counts: Sequence[int] | None = None,
    finish_reasons: Sequence[str] | None = None,
    max_tokens: int = 512,
    repeat_loop_threshold: float = 0.25,
    accurate_threshold: float = 0.5,
) -> dict[str, Any]:
    """Score 15-field grounded JSON ETL outputs for schema validity, grounding, repeat loops & E2E Docs/min."""
    n = len(outputs)
    if len(source_texts) != n:
        raise ValueError(f"outputs ({n}) and source_texts ({len(source_texts)}) length mismatch")

    per_item_valid: list[bool] = []
    per_item_grounding: list[float] = []
    per_item_effective: list[float] = []
    repeat_rates: list[float] = []
    repeat_loop_count = 0

    for idx, (raw_out, src_txt) in enumerate(zip(outputs, source_texts)):
        fr = finish_reasons[idx] if (finish_reasons is not None and idx < len(finish_reasons)) else None
        parsed = _extract_json_object(raw_out)
        is_valid = bool(parsed is not None and validate_against_jsonschema(parsed, dict(schema)))
        r4 = float(repeat_4gram_rate(raw_out, finish_reason=fr, valid_schema=is_valid))
        repeat_rates.append(r4)
        is_loop = r4 >= float(repeat_loop_threshold)
        if is_loop:
            repeat_loop_count += 1

        grounding = 0.0
        if is_valid and parsed is not None:
            norm_src = _norm_grounding_str(src_txt)
            checks_hit = 0
            checks_tot = 0

            # Check grounded verbatim strings across key text/array fields.
            for field in ("document_title", "primary_entity", "effective_or_issue_date", "jurisdiction_or_venue"):
                val = parsed.get(field)
                if isinstance(val, str) and val.strip():
                    checks_tot += 1
                    if _norm_grounding_str(val) in norm_src:
                        checks_hit += 1
            for list_field in ("secondary_entities", "document_identifiers", "evidence_quotes"):
                vals = parsed.get(list_field)
                if isinstance(vals, list):
                    for entry in vals:
                        if isinstance(entry, str) and entry.strip():
                            checks_tot += 1
                            if _norm_grounding_str(entry) in norm_src:
                                checks_hit += 1
            if checks_tot > 0:
                grounding = checks_hit / float(checks_tot)
            else:
                # Valid schema with null/empty optional string fields still gets partial credit when
                # source text is empty/scanned, or 0.5 baseline when schema-conformant without claims.
                grounding = 0.5 if not norm_src else 0.25

        eff = grounding if (is_valid and not is_loop) else 0.0
        per_item_valid.append(is_valid)
        per_item_grounding.append(round(grounding, 4))
        per_item_effective.append(round(eff, 4))

    counts = (
        [int(c) for c in token_counts]
        if token_counts is not None
        else [max(1, len(re.findall(r"\S+", str(tx)))) for tx in outputs]
    )
    tot_tokens = int(sum(counts))
    if reference_token_counts is not None and sum(int(c) for c in reference_token_counts) > 0:
        inflation_ratio = tot_tokens / float(sum(int(c) for c in reference_token_counts))
    elif max_tokens > 0 and n > 0:
        inflation_ratio = (tot_tokens / float(n)) / float(max_tokens)
    else:
        inflation_ratio = 1.0

    valid_and_accurate = sum(
        1 for v, eff in zip(per_item_valid, per_item_effective) if v and eff >= float(accurate_threshold)
    )
    eff_wall = max(float(wall_sec), 1e-6)
    valid_acc_docs_per_min = (valid_and_accurate / eff_wall) * 60.0
    raw_docs_per_min = (n / eff_wall) * 60.0

    return {
        "n_docs": n,
        "wall_sec": round(float(wall_sec), 4),
        "valid_schema_rate": round(sum(1 for v in per_item_valid if v) / float(max(1, n)), 4),
        "grounded_accuracy": round(sum(per_item_effective) / float(max(1, n)), 4),
        "valid_and_accurate_docs": int(valid_and_accurate),
        "valid_and_accurate_docs_per_min": round(valid_acc_docs_per_min, 2),
        "raw_docs_per_min": round(raw_docs_per_min, 2),
        "completion_tokens": tot_tokens,
        "tok_per_sec": round(tot_tokens / eff_wall, 2),
        "repeat_loop_count": int(repeat_loop_count),
        "mean_repeat_4gram_rate": round(sum(repeat_rates) / float(max(1, n)), 4),
        "output_token_inflation_ratio": round(float(inflation_ratio), 4),
        "per_item_effective_scores": per_item_effective,
    }


def compute_attribution_ladder(
    stock_vanilla: Mapping[str, Any],
    stock_length_sorted: Mapping[str, Any],
    fast_arm: Mapping[str, Any],
) -> dict[str, Any]:
    """Decompose Showcase speedup cleanly across vanilla stock -> length-sorted stock -> fast-*."""
    v_wall = float(stock_vanilla.get("wall_sec") or 0.0)
    s_wall = float(stock_length_sorted.get("wall_sec") or 0.0)
    f_wall = float(fast_arm.get("wall_sec") or 0.0)

    is_matched_len = (
        str(fast_arm.get("decode_mode") or "") == "matched_length"
        or str(stock_length_sorted.get("decode_mode") or "") == "matched_length"
    )
    f_ieos = fast_arm.get("ignore_eos_applied")
    s_ieos = stock_length_sorted.get("ignore_eos_applied")
    matched_comparable = not (is_matched_len and (f_ieos is not None or s_ieos is not None) and bool(f_ieos) != bool(s_ieos))

    sort_speedup = round(v_wall / s_wall, 3) if (v_wall > 0.0 and s_wall > 0.0) else None
    fast_over_sorted = round(s_wall / f_wall, 3) if (matched_comparable and s_wall > 0.0 and f_wall > 0.0) else None
    total_speedup = round(v_wall / f_wall, 3) if (matched_comparable and v_wall > 0.0 and f_wall > 0.0) else None

    v_dpm = float(stock_vanilla.get("valid_and_accurate_docs_per_min") or stock_vanilla.get("docs_per_sec") or 0.0)
    s_dpm = float(stock_length_sorted.get("valid_and_accurate_docs_per_min") or stock_length_sorted.get("docs_per_sec") or 0.0)
    f_dpm = float(fast_arm.get("valid_and_accurate_docs_per_min") or fast_arm.get("docs_per_sec") or 0.0)

    out: dict[str, Any] = {
        "ladder_order": ["stock_vanilla", "stock_length_sorted", "fast"],
        "stock_vanilla_wall_sec": round(v_wall, 4),
        "stock_length_sorted_wall_sec": round(s_wall, 4),
        "fast_wall_sec": round(f_wall, 4),
        "length_sort_speedup_x": sort_speedup,
        "fast_over_sorted_speedup_x": fast_over_sorted,
        "total_speedup_x": total_speedup,
        "matched_length_comparable": bool(matched_comparable),
        "valid_accurate_docs_per_min": {
            "stock_vanilla": round(v_dpm, 2),
            "stock_length_sorted": round(s_dpm, 2),
            "fast": round(f_dpm, 2),
            "fast_vs_sorted_x": round(f_dpm / s_dpm, 3) if (matched_comparable and s_dpm > 0.0) else None,
            "fast_vs_vanilla_x": round(f_dpm / v_dpm, 3) if (matched_comparable and v_dpm > 0.0) else None,
        },
        "quality_delta_fast_vs_sorted": round(
            float(fast_arm.get("grounded_accuracy", fast_arm.get("ndcg_at_10", 0.0)) or 0.0)
            - float(stock_length_sorted.get("grounded_accuracy", stock_length_sorted.get("ndcg_at_10", 0.0)) or 0.0),
            4,
        ),
    }
    if not matched_comparable:
        out["matched_length_status"] = "unsupported_native_ignore_eos"
    return out


# ---------------------------------------------------------------------------
# Workload 4 Helper: Strict Capacity-Cliff Status Classifier
# ---------------------------------------------------------------------------

_METAL_OOM_PATTERNS: tuple[str, ...] = (
    "kiogpucommandbuffercallbackerroroutofmemory",
    "metal out of memory",
    "out of memory",
    "mtlbuffer",
    "insufficient memory",
    "metalerror",
    "command buffer execution failed",
    "mlx::core::metal",
)

_GUARD_TRIP_PATTERNS: tuple[str, ...] = (
    "insufficientumaheadroomerror",
    "devicememoryguard",
    "guard_trip",
    "memory guard tripped",
    "uma headroom",
)

_SIGKILL_PATTERNS: tuple[str, ...] = (
    "sigkill",
    "jetsam",
    "killed: 9",
)


def classify_capacity_cliff_status(
    *,
    returncode: int = 0,
    payload: Mapping[str, Any] | None = None,
    stderr: str = "",
    swap_delta_mib: float | None = None,
    guard_tripped: bool | None = None,
    timed_out: bool = False,
) -> str:
    """Classify an isolated capacity-cliff probe into the strict status enum.

    Enum values: ``OK``, ``SWAP_CLIFF``, ``GUARD_TRIP``, ``METAL_OOM``, ``SIGKILL_OOM``, ``TIMEOUT``.
    """
    if timed_out:
        return "TIMEOUT"

    rc = int(returncode)
    err_low = str(stderr or "").lower()
    if payload is not None:
        if payload.get("error"):
            err_low = f"{err_low}\n{str(payload.get('error')).lower()}"
        if payload.get("reason"):
            err_low = f"{err_low}\n{str(payload.get('reason')).lower()}"

    # 1. OS / Jetsam SIGKILL OOM
    if rc in (-9, 137) or any(tok in err_low for tok in _SIGKILL_PATTERNS):
        return "SIGKILL_OOM"

    # 2. Metal GPU OOM
    if any(tok in err_low for tok in _METAL_OOM_PATTERNS):
        return "METAL_OOM"

    # 3. Proactive UMA / DeviceMemoryGuard trip
    eff_guard = bool(guard_tripped) if guard_tripped is not None else bool((payload or {}).get("guard_tripped", False))
    if eff_guard or any(tok in err_low for tok in _GUARD_TRIP_PATTERNS):
        return "GUARD_TRIP"

    # 4. macOS unified-memory swap cliff (strictly swap_delta_mib > 0)
    eff_swap = (
        float(swap_delta_mib)
        if swap_delta_mib is not None
        else float((payload or {}).get("swap_delta_mib") or 0.0)
    )
    if eff_swap > 0.0:
        return "SWAP_CLIFF"

    # 5. Clean OK only on returncode == 0 and payload status ok (when payload provided)
    if rc == 0 and (payload is None or str(payload.get("status", "ok")).lower() == "ok"):
        return "OK"

    # Non-zero unexplained termination defaults defensively to METAL_OOM if GPU worker aborted (SIGABRT/SIGBUS)
    if rc in (-6, 134, -10, 138, -11, 139):
        return "METAL_OOM"
    return "GUARD_TRIP"


def summarize_capacity_ladder(points: Sequence[Mapping[str, Any]], *, axis_key: str) -> dict[str, Any]:
    """Extract exact ``max_clean`` axis value (highest achieving ``OK``) and first cliff status."""
    clean_vals = [int(p[axis_key]) for p in points if p.get("status") == "OK" and axis_key in p]
    cliffs = [p for p in points if p.get("status") != "OK"]
    return {
        f"max_clean_{axis_key}": max(clean_vals) if clean_vals else 0,
        "first_cliff_at": int(cliffs[0][axis_key]) if cliffs and axis_key in cliffs[0] else None,
        "first_cliff_status": str(cliffs[0]["status"]) if cliffs else None,
        "n_points": len(points),
    }


# ---------------------------------------------------------------------------
# Subprocess Isolation Helper (Coordinator Remains 100% MLX-Free)
# ---------------------------------------------------------------------------


def _build_worker_env(pkg_name: str) -> dict[str, str]:
    env = dict(os.environ)
    src_dirs = [
        str(_FAST_SHARED_SRC),
        str(_SCRIPTS_DIR),
    ]
    for pkg_dir in sorted((_REPO_ROOT / "packages").glob("*/src")):
        if pkg_dir.is_dir():
            src_dirs.append(str(pkg_dir))
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(src_dirs + ([prev_pp] if prev_pp else []))
    home = resolve_package_home(pkg_name)
    if home is not None:
        from bench_lib.registry import SPEC_BY_NAME

        spec = SPEC_BY_NAME.get(pkg_name)
        if spec is not None and spec.home_env_var not in env:
            env[spec.home_env_var] = str(home)
    return env


def _python_for_package(pkg_name: str, *, fast_python: str, public_python: str | None) -> str:
    if pkg_name.startswith(("public-", "coreai-")) and pkg_name not in ("public-apple-vision", "public-pypdfium2", "public-tesseract"):
        return str(public_python or os.environ.get("FAST_SILICON_PUBLIC_PYTHON") or fast_python)
    return str(fast_python)


def _run_showcase_worker(
    task: Mapping[str, Any],
    *,
    pkg_name: str,
    fast_python: str,
    public_python: str | None,
    timeout_sec: float = 600.0,
) -> dict[str, Any]:
    py_exe = _python_for_package(pkg_name, fast_python=fast_python, public_python=public_python)
    cmd = [
        py_exe,
        str(Path(__file__).resolve()),
        "--_worker-task",
        json.dumps(dict(task), separators=(",", ":"), ensure_ascii=True),
    ]
    return run_isolated_json_worker(
        cmd,
        worker_out_arg="--worker-out-file",
        timeout_sec=float(timeout_sec),
        cwd=str(_REPO_ROOT),
        env=_build_worker_env(pkg_name),
    )


_CPU_AMX_INIT_PARAMS: frozenset[str] = frozenset({"cpu_query_backend", "cpu_encoder", "cpu_threads"})


def _package_supports_cpu_amx_no_mlx(pkg_name: str) -> bool:
    """Detect whether an encoder package exposes `mode='cpu'` AMX support without importing MLX."""
    engine_rel = {
        "fast-embeddinggemma-2": _REPO_ROOT / "packages" / "fast-embeddinggemma-2" / "src" / "fast_embeddinggemma_2" / "engine.py",
        "fast-bge-small": _REPO_ROOT / "packages" / "fast-bge-small" / "src" / "fast_bge_small" / "engine.py",
    }.get(pkg_name)
    if engine_rel is None or not engine_rel.is_file():
        return False
    try:
        tree = ast.parse(engine_rel.read_text(encoding="utf-8"))
    except Exception:
        return False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ("FastEmbeddingGemma2", "FastBgeSmall"):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    arg_names = {a.arg for a in (*item.args.args, *item.args.kwonlyargs)}
                    if arg_names & _CPU_AMX_INIT_PARAMS:
                        return True
                elif isinstance(item, ast.Assign):
                    for tgt in item.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == "supports_cpu_amx":
                            if isinstance(item.value, ast.Constant) and item.value.value is True:
                                return True
    return False


def _encoder_cls_supports_cpu_amx(eng_cls: Any) -> bool:
    """Runtime capability check for encoder `mode='cpu'` AMX support via `inspect.signature`."""
    if bool(getattr(eng_cls, "supports_cpu_amx", False)):
        return True
    try:
        params = inspect.signature(eng_cls.__init__).parameters
    except (TypeError, ValueError):
        return False
    return bool(set(params) & _CPU_AMX_INIT_PARAMS)


def _filter_supported_kwargs(fn: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Pass only keyword arguments accepted by `fn` (unless `fn` accepts `**kwargs`)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    return {
        k: v
        for k, v in kwargs.items()
        if k in sig.parameters and sig.parameters[k].kind != inspect.Parameter.POSITIONAL_ONLY
    }


def _maybe_dvfs_prewarm_worker() -> dict[str, Any]:
    """Lazily invoke `fast_shared.worker_hooks.maybe_dvfs_prewarm_from_env()` inside GPU workers."""
    try:
        from fast_shared.worker_hooks import maybe_dvfs_prewarm_from_env

        return dict(maybe_dvfs_prewarm_from_env())
    except Exception as exc:
        return {"ran": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Workload 1: Bulk Corpus Indexing
# ---------------------------------------------------------------------------


def run_bulk_indexing_workload(
    *,
    packages: Sequence[str] | None = None,
    dry_run: bool = False,
    smoke: bool = False,
    stock_mlx_only: bool = False,
    refresh_stock_baseline: bool = False,
    stock_cache_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    fast_python: str = sys.executable,
    public_python: str | None = None,
    pplx_mlx_path: str | Path | None = None,
    host_meta: Mapping[str, Any] | None = None,
    lock_sha: str = "unpinned",
    timeout_sec: float = 600.0,
    longembed_corpus_cap: int | None = None,
    emb2_max_length: int = DEFAULT_EMB2_MAX_LENGTH,
    include_cpu_amx: bool | str = "auto",
) -> dict[str, Any]:
    """Workload 1: Bulk real corpus indexing (``nanobeir_en``/``legalbench_rag`` + per-length ``LongEmbed``)."""
    pkg_filter = set(packages) if packages else None
    pairs = [
        (fp, sp)
        for fp, sp in BULK_INDEXING_PAIRS
        if pkg_filter is None or fp in pkg_filter or sp in pkg_filter
    ]
    passage_cap = 120 if smoke else 1500
    eff_longembed_cap = (
        max(1, int(longembed_corpus_cap))
        if longembed_corpus_cap is not None
        else (SMOKE_LONGEMBED_CORPUS_CAP if smoke else DEFAULT_LONGEMBED_CORPUS_CAP)
    )
    eff_emb2_max_len = max(1, min(2048, int(emb2_max_length)))
    ctx_lengths: tuple[int, ...] = (4096, 8192) if smoke else DEFAULT_LONGEMBED_CONTEXT_LENGTHS
    longembed_specs = build_longembed_per_length_specs(ctx_lengths)
    base_sha = hashlib.sha256(
        json.dumps(
            {"workload": "bulk_indexing", "passage_cap": passage_cap, "ctx_lengths": list(ctx_lengths)},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    smoke_tag = f"smoke_cap{passage_cap}" if smoke else None

    planned_arms: list[dict[str, Any]] = []
    for fast_pkg, stock_pkg in pairs:
        is_long = fast_pkg == "fast-pplx"
        is_emb2 = fast_pkg == "fast-embeddinggemma-2"
        datasets = ["longembed:2wikimqa"] + [s["label"] for s in longembed_specs] if is_long else ["nanobeir_en", "legalbench_rag"]
        arm_max_len = eff_emb2_max_len if is_emb2 else (DEFAULT_BGE_MAX_LENGTH if not is_long else None)
        tag_parts: list[str] = []
        if is_long:
            tag_parts.append(f"lecap{eff_longembed_cap}_{DEFAULT_LONGEMBED_DOC_POOLING}")
        elif is_emb2:
            tag_parts.append(f"maxlen{eff_emb2_max_len}")
        if smoke_tag:
            tag_parts.append(smoke_tag)
        pair_extra_tag = "_".join(tag_parts) if tag_parts else None

        arm_tuples: list[tuple[str, str, bool, str | None]] = [
            ("stock_vanilla", stock_pkg, False, None),
            ("stock_length_sorted", stock_pkg, True, None),
        ]
        if not stock_mlx_only:
            arm_tuples.append(("fast", fast_pkg, True, None))
            want_cpu_amx = (
                fast_pkg in ("fast-embeddinggemma-2", "fast-bge-small")
                and (
                    include_cpu_amx is True
                    or (
                        isinstance(include_cpu_amx, str)
                        and include_cpu_amx.strip().lower() == "auto"
                        and _package_supports_cpu_amx_no_mlx(fast_pkg)
                    )
                )
            )
            if want_cpu_amx:
                arm_tuples.append(("fast_cpu_amx", fast_pkg, True, "cpu"))
        for arm_name, target_pkg, length_sorted, encode_mode in arm_tuples:
            cache_key = (
                build_showcase_stock_cache_key(
                    stock_pkg=target_pkg,
                    base_manifest_sha=base_sha,
                    lock_sha=lock_sha,
                    workload="bulk_indexing",
                    length_sorted=length_sorted,
                    batch_size=64 if not is_long else 8,
                    extra_tag=pair_extra_tag,
                    host_meta=host_meta,
                    public_python=public_python,
                )
                if target_pkg.startswith("public-")
                else None
            )
            planned_arm: dict[str, Any] = {
                "pair": f"{fast_pkg}_vs_{stock_pkg}",
                "arm": arm_name,
                "package": target_pkg,
                "length_sorted": length_sorted,
                "datasets": datasets,
                "per_length_longembed": is_long,
                "stock_cache_key": cache_key.digest() if cache_key is not None else None,
                "stock_cache_manifest_sha": cache_key.manifest_sha if cache_key is not None else None,
                "stock_cache_key_obj": cache_key,
            }
            if encode_mode is not None:
                planned_arm["encode_mode"] = encode_mode
                if encode_mode == "cpu":
                    planned_arm["cpu_amx"] = True
                    planned_arm["gpu_ram_gb"] = 0.0
            if is_long:
                planned_arm["longembed_corpus_cap"] = eff_longembed_cap
                planned_arm["doc_pooling"] = DEFAULT_LONGEMBED_DOC_POOLING
            elif arm_max_len is not None:
                planned_arm["max_length"] = arm_max_len
            planned_arms.append(planned_arm)

    if dry_run:
        return {
            "workload": "bulk_indexing",
            "status": "dry_run",
            "stock_mlx_only": bool(stock_mlx_only),
            "passage_cap": passage_cap,
            "longembed_corpus_cap": eff_longembed_cap,
            "longembed_doc_pooling": DEFAULT_LONGEMBED_DOC_POOLING,
            "emb2_max_length": eff_emb2_max_len,
            "longembed_per_length_specs": longembed_specs,
            "arms": [{k: v for k, v in a.items() if k != "stock_cache_key_obj"} for a in planned_arms],
        }

    arms_out: list[dict[str, Any]] = []
    for arm in planned_arms:
        key_obj: StockCacheKey | None = arm["stock_cache_key_obj"]
        if key_obj is not None:
            cached = lookup_stock_baseline(
                key_obj,
                refresh=refresh_stock_baseline,
                local_cache_dir=stock_cache_dir,
            )
            if cached is not None:
                arms_out.append(
                    {
                        **{k: v for k, v in arm.items() if k != "stock_cache_key_obj"},
                        **(cached.get("payload") or {}),
                        "cache_hit": True,
                        "cache_source": cached.get("cache_source"),
                    }
                )
                continue

        worker_task: dict[str, Any] = {
            "kind": "bulk_indexing",
            "package": arm["package"],
            "length_sorted": arm["length_sorted"],
            "passage_cap": passage_cap,
            "context_lengths": list(ctx_lengths),
            "longembed_corpus_cap": eff_longembed_cap,
            "doc_pooling": DEFAULT_LONGEMBED_DOC_POOLING,
            "cache_dir": str(resolve_cache_dir(cache_dir)),
            "smoke": bool(smoke),
        }
        if arm.get("max_length") is not None:
            worker_task["max_length"] = int(arm["max_length"])
        if arm.get("encode_mode") is not None:
            worker_task["encode_mode"] = str(arm["encode_mode"])
        if pplx_mlx_path is not None:
            worker_task["pplx_mlx_path"] = str(pplx_mlx_path)
        res = _run_showcase_worker(
            worker_task,
            pkg_name=arm["package"],
            fast_python=fast_python,
            public_python=public_python,
            timeout_sec=timeout_sec,
        )
        payload = res.get("payload") if isinstance(res.get("payload"), dict) else {"status": res.get("status"), "stderr_tail": res.get("stderr_tail")}
        if key_obj is not None and res.get("status") == "ok" and payload.get("status") == "ok":
            store_stock_baseline(key_obj, payload, local_cache_dir=stock_cache_dir)
        print(
            f"[showcase] bulk_indexing {arm['package']} ({arm['arm']}) "
            f"status={payload.get('status', res.get('status'))} wall={payload.get('wall_sec', '-')}s "
            f"ndcg10={payload.get('ndcg_at_10', '-')} cache_hit=False",
            file=sys.stderr,
            flush=True,
        )
        arms_out.append(
            {
                **{k: v for k, v in arm.items() if k != "stock_cache_key_obj"},
                **payload,
                "cache_hit": False,
            }
        )

    ladders: dict[str, Any] = {}
    for fast_pkg, stock_pkg in pairs:
        pair_key = f"{fast_pkg}_vs_{stock_pkg}"
        by_arm = {a["arm"]: a for a in arms_out if a.get("pair") == pair_key}
        if {"stock_vanilla", "stock_length_sorted", "fast"} <= set(by_arm):
            ladders[pair_key] = compute_attribution_ladder(
                by_arm["stock_vanilla"], by_arm["stock_length_sorted"], by_arm["fast"]
            )

    return {
        "workload": "bulk_indexing",
        "status": "ok",
        "passage_cap": passage_cap,
        "longembed_corpus_cap": eff_longembed_cap,
        "longembed_doc_pooling": DEFAULT_LONGEMBED_DOC_POOLING,
        "emb2_max_length": eff_emb2_max_len,
        "longembed_per_length_specs": longembed_specs,
        "arms": arms_out,
        "attribution_ladders": ladders,
    }


# ---------------------------------------------------------------------------
# Workload 2: 128-Doc Shared-Prefix Complex JSON ETL
# ---------------------------------------------------------------------------


def run_shared_prefix_etl_workload(
    *,
    etl_manifest_path: str | Path | None = None,
    packages: Sequence[str] | None = None,
    batch_sizes: Sequence[int] | None = None,
    dry_run: bool = False,
    smoke: bool = False,
    stock_mlx_only: bool = False,
    refresh_stock_baseline: bool = False,
    stock_cache_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    fast_python: str = sys.executable,
    public_python: str | None = None,
    host_meta: Mapping[str, Any] | None = None,
    lock_sha: str = "unpinned",
    timeout_sec: float = 600.0,
) -> dict[str, Any]:
    """Workload 2: Public 128-doc shared-prefix 15-field JSON ETL with attribution ladder & matched-length decode."""
    manifest, manifest_sha = load_showcase_etl_manifest(etl_manifest_path)
    pkg_filter = set(packages) if packages else None
    pairs = [
        (fp, sp)
        for fp, sp in ETL_LLM_PAIRS
        if pkg_filter is None or fp in pkg_filter or sp in pkg_filter
    ]
    eff_batches = (
        tuple(int(b) for b in batch_sizes)
        if batch_sizes is not None
        else ((32,) if smoke else tuple(int(b) for b in manifest.get("default_batch_sizes", DEFAULT_ETL_BATCH_SIZES)))
    )
    free_max_tokens = int(manifest.get("default_max_tokens", 768))
    ctrl_max_tokens = int(manifest.get("controlled_decode_max_tokens", 256))
    eff_max_items = 16 if smoke else 128
    smoke_tag = f"smoke_{eff_max_items}" if smoke else None
    decode_modes: tuple[tuple[str, bool, int], ...] = (
        ("free_decode", False, free_max_tokens),
        ("matched_length", True, ctrl_max_tokens),
    )

    planned_runs: list[dict[str, Any]] = []
    for fast_pkg, stock_pkg in pairs:
        for bsz in eff_batches:
            for decode_mode, ignore_eos, max_tok in decode_modes:
                arm_tuples: list[tuple[str, str, bool]] = [
                    ("stock_vanilla", stock_pkg, False),
                    ("stock_length_sorted", stock_pkg, True),
                ]
                if not stock_mlx_only:
                    arm_tuples.append(("fast", fast_pkg, True))
                for arm_name, target_pkg, length_sorted in arm_tuples:
                    key_obj = (
                        build_showcase_stock_cache_key(
                            stock_pkg=target_pkg,
                            base_manifest_sha=manifest_sha,
                            lock_sha=lock_sha,
                            workload="shared_prefix_etl",
                            length_sorted=length_sorted,
                            batch_size=bsz,
                            decode_mode=decode_mode,
                            max_tokens=max_tok,
                            extra_tag=smoke_tag,
                            host_meta=host_meta,
                            public_python=public_python,
                        )
                        if target_pkg.startswith("public-")
                        else None
                    )
                    planned_runs.append(
                        {
                            "pair": f"{fast_pkg}_vs_{stock_pkg}",
                            "arm": arm_name,
                            "package": target_pkg,
                            "batch_size": bsz,
                            "decode_mode": decode_mode,
                            "ignore_eos": ignore_eos,
                            "max_tokens": max_tok,
                            "length_sorted": length_sorted,
                            "stock_cache_key": key_obj.digest() if key_obj is not None else None,
                            "stock_cache_manifest_sha": key_obj.manifest_sha if key_obj is not None else None,
                            "stock_cache_key_obj": key_obj,
                        }
                    )

    if dry_run:
        return {
            "workload": "shared_prefix_etl",
            "status": "dry_run",
            "stock_mlx_only": bool(stock_mlx_only),
            "manifest_id": manifest["manifest_id"],
            "manifest_sha256": manifest_sha,
            "n_items": len(manifest["items"]),
            "eff_max_items": eff_max_items,
            "schema_field_count": len(manifest["shared_json_schema"]["properties"]),
            "json_formatting": manifest.get("json_formatting"),
            "batch_sizes": list(eff_batches),
            "decode_modes": [m[0] for m in decode_modes],
            "runs": [{k: v for k, v in r.items() if k != "stock_cache_key_obj"} for r in planned_runs],
        }

    runs_out: list[dict[str, Any]] = []
    for run in planned_runs:
        key_obj = run["stock_cache_key_obj"]
        if key_obj is not None:
            cached = lookup_stock_baseline(
                key_obj,
                refresh=refresh_stock_baseline,
                local_cache_dir=stock_cache_dir,
            )
            if cached is not None:
                runs_out.append(
                    {
                        **{k: v for k, v in run.items() if k != "stock_cache_key_obj"},
                        **(cached.get("payload") or {}),
                        "cache_hit": True,
                        "cache_source": cached.get("cache_source"),
                    }
                )
                continue

        res = _run_showcase_worker(
            {
                "kind": "shared_prefix_etl",
                "package": run["package"],
                "etl_manifest_path": str(etl_manifest_path or DEFAULT_ETL_CONFIG_PATH),
                "batch_size": run["batch_size"],
                "decode_mode": run["decode_mode"],
                "ignore_eos": run["ignore_eos"],
                "max_tokens": run["max_tokens"],
                "length_sorted": run["length_sorted"],
                "cache_dir": str(resolve_cache_dir(cache_dir)),
                "max_items": eff_max_items,
            },
            pkg_name=run["package"],
            fast_python=fast_python,
            public_python=public_python,
            timeout_sec=timeout_sec,
        )
        payload = res.get("payload") if isinstance(res.get("payload"), dict) else {"status": res.get("status"), "stderr_tail": res.get("stderr_tail")}
        if key_obj is not None and res.get("status") == "ok" and payload.get("status") == "ok":
            store_stock_baseline(key_obj, payload, local_cache_dir=stock_cache_dir)
        print(
            f"[showcase] shared_prefix_etl {run['package']} ({run['arm']} B={run['batch_size']} {run['decode_mode']}) "
            f"status={payload.get('status', res.get('status'))} wall={payload.get('wall_sec', '-')}s "
            f"val_dpm={payload.get('valid_and_accurate_docs_per_min', '-')} peak_gb={payload.get('peak_gb', '-')} cache_hit=False",
            file=sys.stderr,
            flush=True,
        )
        runs_out.append(
            {
                **{k: v for k, v in run.items() if k != "stock_cache_key_obj"},
                **payload,
                "cache_hit": False,
            }
        )

    ladders: dict[str, Any] = {}
    for fast_pkg, stock_pkg in pairs:
        for bsz in eff_batches:
            for decode_mode, _, _ in decode_modes:
                grp = [
                    r
                    for r in runs_out
                    if r.get("pair") == f"{fast_pkg}_vs_{stock_pkg}"
                    and r.get("batch_size") == bsz
                    and r.get("decode_mode") == decode_mode
                ]
                by_arm = {r["arm"]: r for r in grp}
                if {"stock_vanilla", "stock_length_sorted", "fast"} <= set(by_arm):
                    ladders[f"{fast_pkg}_vs_{stock_pkg}__B{bsz}__{decode_mode}"] = compute_attribution_ladder(
                        by_arm["stock_vanilla"], by_arm["stock_length_sorted"], by_arm["fast"]
                    )

    return {
        "workload": "shared_prefix_etl",
        "status": "ok",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": manifest_sha,
        "n_items": len(manifest["items"]),
        "schema_field_count": len(manifest["shared_json_schema"]["properties"]),
        "batch_sizes": list(eff_batches),
        "runs": runs_out,
        "attribution_ladders": ladders,
    }


# ---------------------------------------------------------------------------
# Workload 3: Real Mixed-PDF OCR Pipeline
# ---------------------------------------------------------------------------


def run_mixed_pdf_ocr_workload(
    *,
    mixed_pdf_manifest_path: str | Path | None = None,
    dry_run: bool = False,
    smoke: bool = False,
    stock_mlx_only: bool = False,
    refresh_stock_baseline: bool = False,
    stock_cache_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    fast_python: str = sys.executable,
    public_python: str | None = None,
    host_meta: Mapping[str, Any] | None = None,
    lock_sha: str = "unpinned",
    timeout_sec: float = 600.0,
    render_dpi: int = DEFAULT_OCR_RENDER_DPI,
) -> dict[str, Any]:
    """Workload 3: Real Mixed-PDF OCR comparing FastOCR(auto) vs forced raster VLM vs stock Ovis & pypdfium2."""
    from _outcome_public_backends import resolve_public_cat5_vlm_snapshot

    manifest, manifest_sha = load_showcase_mixed_pdf_manifest(mixed_pdf_manifest_path)
    eff_dpi = max(72, int(render_dpi))
    fast_ocr_model_id = _resolve_fast_ocr_model_id(None)
    _, public_ovis_model_id = resolve_public_cat5_vlm_snapshot("public-ovis-mlx-vlm")
    all_arms_spec: tuple[dict[str, Any], ...] = (
        {
            "arm": "fast_ocr_auto",
            "package": "fast-ocr",
            "ocr_backend": "auto",
            "native_text_bypass": True,
            "model_id": fast_ocr_model_id,
            "render_dpi": eff_dpi,
        },
        {
            "arm": "fast_ocr_raster",
            "package": "fast-ocr",
            "ocr_backend": "ovis",
            "native_text_bypass": False,
            "model_id": fast_ocr_model_id,
            "render_dpi": eff_dpi,
        },
        {
            "arm": "public_ovis_mlx_vlm",
            "package": "public-ovis-mlx-vlm",
            "ocr_backend": "ovis",
            "native_text_bypass": False,
            "model_id": public_ovis_model_id,
            "render_dpi": eff_dpi,
        },
        {
            "arm": "public_pypdfium2",
            "package": "public-pypdfium2",
            "ocr_backend": "pypdfium2",
            "native_text_bypass": True,
            "model_id": "pypdfium2",
            "render_dpi": None,
        },
    )
    arms_spec = tuple(sp for sp in all_arms_spec if (not stock_mlx_only) or sp["package"].startswith("public-"))
    planned: list[dict[str, Any]] = []
    for sp in arms_spec:
        tag_parts = [str(sp["arm"]), f"model={sp['model_id']}"]
        if sp["render_dpi"] is not None:
            tag_parts.append(f"dpi={int(sp['render_dpi'])}")
        if smoke:
            tag_parts.append("smoke")
        extra_tag = "|".join(tag_parts)
        key_obj = (
            build_showcase_stock_cache_key(
                stock_pkg=sp["package"],
                base_manifest_sha=manifest_sha,
                lock_sha=lock_sha,
                workload="mixed_pdf_ocr",
                length_sorted=False,
                batch_size=1,
                extra_tag=extra_tag,
                host_meta=host_meta,
                public_python=public_python,
            )
            if sp["package"].startswith("public-")
            else None
        )
        planned.append(
            {
                **sp,
                "stock_cache_key": key_obj.digest() if key_obj is not None else None,
                "stock_cache_manifest_sha": key_obj.manifest_sha if key_obj is not None else None,
                "stock_cache_key_obj": key_obj,
            }
        )

    if dry_run:
        return {
            "workload": "mixed_pdf_ocr",
            "status": "dry_run",
            "stock_mlx_only": bool(stock_mlx_only),
            "manifest_id": manifest["manifest_id"],
            "manifest_sha256": manifest_sha,
            "render_dpi": eff_dpi,
            "fast_model_id": fast_ocr_model_id,
            "stock_model_id": public_ovis_model_id,
            "matched_weights": bool(
                fast_ocr_model_id and public_ovis_model_id and fast_ocr_model_id == public_ovis_model_id
            ),
            "corpus_counts": manifest["corpus_counts"],
            "arms": [{k: v for k, v in a.items() if k != "stock_cache_key_obj"} for a in planned],
        }

    arms_out: list[dict[str, Any]] = []
    for arm in planned:
        key_obj = arm["stock_cache_key_obj"]
        if key_obj is not None:
            cached = lookup_stock_baseline(
                key_obj,
                refresh=refresh_stock_baseline,
                local_cache_dir=stock_cache_dir,
            )
            if cached is not None:
                arms_out.append(
                    {
                        **{k: v for k, v in arm.items() if k != "stock_cache_key_obj"},
                        **(cached.get("payload") or {}),
                        "cache_hit": True,
                        "cache_source": cached.get("cache_source"),
                    }
                )
                continue

        res = _run_showcase_worker(
            {
                "kind": "mixed_pdf_ocr",
                "arm": arm["arm"],
                "package": arm["package"],
                "ocr_backend": arm["ocr_backend"],
                "native_text_bypass": arm["native_text_bypass"],
                "render_dpi": arm["render_dpi"],
                "mixed_pdf_manifest_path": str(mixed_pdf_manifest_path or DEFAULT_MIXED_PDF_CONFIG_PATH),
                "cache_dir": str(resolve_cache_dir(cache_dir)),
                "smoke": bool(smoke),
            },
            pkg_name=arm["package"],
            fast_python=fast_python,
            public_python=public_python,
            timeout_sec=timeout_sec,
        )
        payload = res.get("payload") if isinstance(res.get("payload"), dict) else {"status": res.get("status"), "stderr_tail": res.get("stderr_tail")}
        if key_obj is not None and res.get("status") == "ok" and payload.get("status") == "ok":
            store_stock_baseline(key_obj, payload, local_cache_dir=stock_cache_dir)
        print(
            f"[showcase] mixed_pdf_ocr {arm['package']} ({arm['arm']}) "
            f"status={payload.get('status', res.get('status'))} wall={payload.get('wall_sec', '-')}s "
            f"pps={payload.get('pages_per_sec', '-')} q={payload.get('combined_quality', '-')} cache_hit=False",
            file=sys.stderr,
            flush=True,
        )
        arms_out.append(
            {
                **{k: v for k, v in arm.items() if k != "stock_cache_key_obj"},
                **payload,
                "cache_hit": False,
            }
        )

    by_arm_w3 = {str(a.get("arm")): a for a in arms_out}
    eff_fast_model_id = str(
        (by_arm_w3.get("fast_ocr_raster") or {}).get("model_id")
        or (by_arm_w3.get("fast_ocr_auto") or {}).get("model_id")
        or fast_ocr_model_id
    )
    eff_stock_model_id = str(
        (by_arm_w3.get("public_ovis_mlx_vlm") or {}).get("model_id")
        or public_ovis_model_id
    )
    return {
        "workload": "mixed_pdf_ocr",
        "status": "ok",
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": manifest_sha,
        "render_dpi": eff_dpi,
        "fast_model_id": eff_fast_model_id,
        "stock_model_id": eff_stock_model_id,
        "matched_weights": bool(
            eff_fast_model_id and eff_stock_model_id and eff_fast_model_id == eff_stock_model_id
        ),
        "corpus_counts": manifest["corpus_counts"],
        "arms": arms_out,
    }


# ---------------------------------------------------------------------------
# Workload 4: 24 GB Capacity Cliff Sweep (Isolated Worker Ladder)
# ---------------------------------------------------------------------------


def run_capacity_cliff_workload(
    *,
    packages: Sequence[str] | None = None,
    batch_ladder: Sequence[int] | None = None,
    context_ladder: Sequence[int] | None = None,
    dry_run: bool = False,
    smoke: bool = False,
    stock_mlx_only: bool = False,
    fast_python: str = sys.executable,
    public_python: str | None = None,
    pplx_mlx_path: str | Path | None = None,
    timeout_sec: float = 300.0,
) -> dict[str, Any]:
    """Workload 4: Isolated-worker batch (B=1..128) & context (S=2K..32K) capacity cliff sweep."""
    pkg_filter = set(packages) if packages else None
    pairs = [
        (fp, sp)
        for fp, sp in CAPACITY_CLIFF_PAIRS
        if pkg_filter is None or fp in pkg_filter or sp in pkg_filter
    ]
    eff_batches = (
        tuple(int(b) for b in batch_ladder)
        if batch_ladder is not None
        else ((1, 4, 8) if smoke else DEFAULT_CLIFF_BATCH_LADDER)
    )
    eff_contexts = (
        tuple(int(s) for s in context_ladder)
        if context_ladder is not None
        else ((2048, 4096) if smoke else DEFAULT_CLIFF_CONTEXT_LADDER)
    )

    if dry_run:
        return {
            "workload": "capacity_cliff",
            "status": "dry_run",
            "stock_mlx_only": bool(stock_mlx_only),
            "status_enum": list(CAPACITY_CLIFF_STATUSES),
            "batch_ladder": list(eff_batches),
            "context_ladder": list(eff_contexts),
            "pairs": [
                {"fast_package": None if stock_mlx_only else fp, "stock_package": sp}
                for fp, sp in pairs
            ],
        }

    sweeps: list[dict[str, Any]] = []
    terminal_statuses = {"METAL_OOM", "SIGKILL_OOM", "GUARD_TRIP", "TIMEOUT"}

    for fast_pkg, stock_pkg in pairs:
        target_pkgs = (stock_pkg,) if stock_mlx_only else (fast_pkg, stock_pkg)
        for target_pkg in target_pkgs:
            batch_points: list[dict[str, Any]] = []
            for bsz in eff_batches:
                swap_before = read_host_swap_used_mib()
                b_task: dict[str, Any] = {
                    "kind": "capacity_cliff_point",
                    "package": target_pkg,
                    "axis": "batch",
                    "batch_size": bsz,
                    "context_len": 512,
                    "max_tokens": 32,
                }
                if pplx_mlx_path is not None:
                    b_task["pplx_mlx_path"] = str(pplx_mlx_path)
                res = _run_showcase_worker(
                    b_task,
                    pkg_name=target_pkg,
                    fast_python=fast_python,
                    public_python=public_python,
                    timeout_sec=timeout_sec,
                )
                swap_after = read_host_swap_used_mib()
                swap_delta = round(max(0.0, swap_after - swap_before), 2)
                payload = res.get("payload") if isinstance(res.get("payload"), dict) else None
                eff_swap = max(swap_delta, float((payload or {}).get("swap_delta_mib") or 0.0))
                status = classify_capacity_cliff_status(
                    returncode=int(res.get("returncode") or 0),
                    payload=payload,
                    stderr=str(res.get("stderr") or ""),
                    swap_delta_mib=eff_swap,
                    timed_out=bool(res.get("timed_out", False)),
                )
                batch_points.append(
                    {
                        "batch": bsz,
                        "status": status,
                        "swap_delta_mib": round(eff_swap, 2),
                        "peak_gb": (payload or {}).get("peak_gb"),
                        "memory_4bucket_gb": (payload or {}).get("memory_4bucket_gb"),
                        "tok_per_sec": (payload or {}).get("tok_per_sec"),
                    }
                )
                if status in terminal_statuses:
                    break

            ctx_points: list[dict[str, Any]] = []
            for seq_len in eff_contexts:
                swap_before = read_host_swap_used_mib()
                c_task: dict[str, Any] = {
                    "kind": "capacity_cliff_point",
                    "package": target_pkg,
                    "axis": "context",
                    "batch_size": 1,
                    "context_len": seq_len,
                    "max_tokens": 32,
                }
                if pplx_mlx_path is not None:
                    c_task["pplx_mlx_path"] = str(pplx_mlx_path)
                res = _run_showcase_worker(
                    c_task,
                    pkg_name=target_pkg,
                    fast_python=fast_python,
                    public_python=public_python,
                    timeout_sec=timeout_sec,
                )
                swap_after = read_host_swap_used_mib()
                swap_delta = round(max(0.0, swap_after - swap_before), 2)
                payload = res.get("payload") if isinstance(res.get("payload"), dict) else None
                eff_swap = max(swap_delta, float((payload or {}).get("swap_delta_mib") or 0.0))
                status = classify_capacity_cliff_status(
                    returncode=int(res.get("returncode") or 0),
                    payload=payload,
                    stderr=str(res.get("stderr") or ""),
                    swap_delta_mib=eff_swap,
                    timed_out=bool(res.get("timed_out", False)),
                )
                ctx_points.append(
                    {
                        "context": seq_len,
                        "status": status,
                        "swap_delta_mib": round(eff_swap, 2),
                        "peak_gb": (payload or {}).get("peak_gb"),
                        "memory_4bucket_gb": (payload or {}).get("memory_4bucket_gb"),
                        "tok_per_sec": (payload or {}).get("tok_per_sec"),
                    }
                )
                if status in terminal_statuses:
                    break

            sweeps.append(
                {
                    "package": target_pkg,
                    "pair": f"{fast_pkg}_vs_{stock_pkg}",
                    "batch_points": batch_points,
                    "context_points": ctx_points,
                    "batch_summary": summarize_capacity_ladder(batch_points, axis_key="batch"),
                    "context_summary": summarize_capacity_ladder(ctx_points, axis_key="context"),
                }
            )

    return {
        "workload": "capacity_cliff",
        "status": "ok",
        "stock_mlx_only": bool(stock_mlx_only),
        "status_enum": list(CAPACITY_CLIFF_STATUSES),
        "batch_ladder": list(eff_batches),
        "context_ladder": list(eff_contexts),
        "sweeps": sweeps,
    }


# ---------------------------------------------------------------------------
# Workload 5: 100K CPU Hybrid Search (Pure CPU, Zero MLX)
# ---------------------------------------------------------------------------


def run_cpu_hybrid_100k_workload(
    *,
    dry_run: bool = False,
    smoke: bool = False,
    cpu_backend: str = "auto",
    n_docs: int = 100_000,
    dim: int = 1024,
) -> dict[str, Any]:
    """Workload 5: Invoke ``scripts/bench_cpu_hybrid_100k.py`` and fold its receipt into Showcase."""
    import bench_cpu_hybrid_100k as cpu_bench  # zero MLX import

    if dry_run:
        return {
            "workload": "cpu_hybrid_100k",
            "status": "dry_run",
            "gpu_ram_gb": 0.0,
            "config": {
                "n_docs": 2000 if (smoke and n_docs == 100_000) else int(n_docs),
                "dim": 256 if (smoke and dim == 1024) else int(dim),
                "cpu_backend": cpu_backend,
                "smoke": bool(smoke),
            },
        }
    return cpu_bench.run_cpu_hybrid_benchmark(
        n_docs=int(n_docs),
        dim=int(dim),
        cpu_backend=str(cpu_backend),
        smoke=bool(smoke),
    )


# ---------------------------------------------------------------------------
# Workload 6: Interactive Multi-Turn Resume & B=1 Speculative Decode
# ---------------------------------------------------------------------------


def _build_interactive_multiturn_prompts(*, smoke: bool = False) -> dict[str, Any]:
    """Build deterministic multi-turn shared-context (~4K tok full / ~2K tok smoke) & grounded code-edit prompts."""
    n_sections = 28 if smoke else 56
    spec_sections: list[str] = [
        "# Fast-Silicon Production Deployment & Runtime Specification (Rev 2026.12)",
        "This reference specification defines mandatory runtime invariants for local inference nodes.",
    ]
    for i in range(n_sections):
        spec_sections.append(
            f"## Section {i + 1:02d}: Subsystem module_{i:02d} (quota_mb={128 + i * 16}, retry_ms={50 + i * 5})\n"
            f"- Handler function: `dispatch_subsystem_{i:02d}(request_id: str, max_slots: int = {4 + (i % 8)}, "
            f"strict_parity: bool = True) -> SubsystemReceipt`\n"
            f"- Policy rule R-{i + 1:03d}: Reject payloads exceeding `max_wire_bytes={65536 + i * 1024}` with status "
            f"`ERR_WIRE_LIMIT_{i:02d}` and emit checksum field `receipt_sha256` before releasing lock `node_lane_{i % 4}`.\n"
            f"- Telemetry tags: `latency_p50_ms`, `swap_delta_mib`, `prefix_disk_hits`, `suffix_accept_rate`.\n"
        )
    shared_context = "\n".join(spec_sections)
    shader_warmup_prompt = (
        "Summarize Section 01 (`module_00`) handler signature and `ERR_WIRE_LIMIT_00` in one concise sentence."
    )
    turn_seed_prompt = (
        "Using the specification above, quote the exact handler function signature and `quota_mb` value for "
        "Section 02 (`module_01`) in two concise bullet points."
    )
    turn_resume_prompt = (
        "Using the specification above, quote the exact handler function signature and error status code for "
        "Section 07 (`module_06`) in two concise bullet points."
    )
    parity_prompt = (
        "List the exact policy rule ID, `max_wire_bytes` value, and telemetry tags defined for Section 03 (`module_02`)."
    )
    code_edit_turns = [
        (
            "Return the exact Python function signature for `dispatch_subsystem_04` from Section 05 and "
            "a minimal wrapper `safe_dispatch_04` that validates `max_slots >= 1` and forwards all arguments verbatim."
        ),
        (
            "Now update `safe_dispatch_04` to also enforce Policy rule R-005 (`ERR_WIRE_LIMIT_04`, `max_wire_bytes`) "
            "and return a dict containing keys `receipt_sha256`, `latency_p50_ms`, `swap_delta_mib`, and `prefix_disk_hits`."
        ),
    ]
    if not smoke:
        code_edit_turns.append(
            "Finally, add a second wrapper `safe_dispatch_12` mirroring `safe_dispatch_04` for Section 13 (`module_12`, "
            "Policy rule R-013, `ERR_WIRE_LIMIT_12`) while preserving all four telemetry keys verbatim."
        )
    return {
        "shared_context": shared_context,
        "approx_shared_tokens": max(1, len(shared_context) // 4),
        "shader_warmup_prompt": shader_warmup_prompt,
        "turn_seed_prompt": turn_seed_prompt,
        "turn_resume_prompt": turn_resume_prompt,
        "parity_prompt": parity_prompt,
        "code_edit_turns": code_edit_turns,
        "parity_max_tokens": 12 if smoke else 24,
        "suffix_turn_max_tokens": 32 if smoke else 96,
    }


def run_interactive_multiturn_workload(
    *,
    packages: Sequence[str] | None = None,
    dry_run: bool = False,
    smoke: bool = False,
    stock_mlx_only: bool = False,
    fast_python: str = sys.executable,
    public_python: str | None = None,
    timeout_sec: float = 600.0,
) -> dict[str, Any]:
    """Workload 6: Multi-turn `PrefixDiskStore`+`LoomKV` TTFT resume (Arm 6A) & `SessionSuffixTree` B=1 decode (Arm 6B)."""
    pkg_filter = set(packages) if packages else None
    target_pkgs = [
        p for p in INTERACTIVE_MULTITURN_PACKAGES if pkg_filter is None or p in pkg_filter
    ]
    prompt_pack = _build_interactive_multiturn_prompts(smoke=bool(smoke))
    planned_arms: list[dict[str, Any]] = []
    if not stock_mlx_only:
        for pkg in target_pkgs:
            planned_arms.append(
                {
                    "arm": "arm_6a_prefix_disk_resume",
                    "package": pkg,
                    "feature": "prefix_disk_loomkv_resume",
                    "approx_shared_tokens": prompt_pack["approx_shared_tokens"],
                    "parity_max_tokens": prompt_pack["parity_max_tokens"],
                }
            )
            planned_arms.append(
                {
                    "arm": "arm_6b_session_suffix_b1",
                    "package": pkg,
                    "feature": "session_suffix_tree_b1",
                    "n_turns": len(prompt_pack["code_edit_turns"]),
                    "max_tokens_per_turn": prompt_pack["suffix_turn_max_tokens"],
                }
            )

    if dry_run:
        return {
            "workload": "interactive_multiturn",
            "status": "dry_run",
            "stock_mlx_only": bool(stock_mlx_only),
            "approx_shared_tokens": prompt_pack["approx_shared_tokens"],
            "arms": planned_arms,
        }

    arms_out: list[dict[str, Any]] = []
    for arm in planned_arms:
        res = _run_showcase_worker(
            {
                "kind": "interactive_multiturn",
                "arm": arm["arm"],
                "package": arm["package"],
                "smoke": bool(smoke),
            },
            pkg_name=arm["package"],
            fast_python=fast_python,
            public_python=public_python,
            timeout_sec=timeout_sec,
        )
        payload = (
            res.get("payload")
            if isinstance(res.get("payload"), dict)
            else {"status": res.get("status"), "stderr_tail": res.get("stderr_tail")}
        )
        print(
            f"[showcase] interactive_multiturn {arm['package']} ({arm['arm']}) "
            f"status={payload.get('status', res.get('status'))} "
            f"speedup={payload.get('ttft_speedup_x', payload.get('speedup_x', '-'))}x "
            f"parity={payload.get('parity_pass', '-')}",
            file=sys.stderr,
            flush=True,
        )
        arms_out.append({**arm, **payload})

    return {
        "workload": "interactive_multiturn",
        "status": "ok",
        "stock_mlx_only": bool(stock_mlx_only),
        "approx_shared_tokens": prompt_pack["approx_shared_tokens"],
        "arms": arms_out,
    }


# ---------------------------------------------------------------------------
# Unified Showcase Orchestrator & Pareto SVG Renderer
# ---------------------------------------------------------------------------


def parse_workloads_arg(raw: str | Sequence[str]) -> list[str]:
    if isinstance(raw, str):
        toks = [x.strip().lower() for x in raw.split(",") if x.strip()]
    else:
        toks = [str(x).strip().lower() for x in raw if str(x).strip()]
    if not toks or "all" in toks:
        return list(WORKLOAD_NAMES)
    unknown = [t for t in toks if t not in WORKLOAD_NAMES]
    if unknown:
        raise ValueError(f"Unknown showcase workload(s) {unknown}; expected subset of {WORKLOAD_NAMES} or 'all'")
    out: list[str] = []
    for t in toks:
        if t not in out:
            out.append(t)
    return out


def compare_showcase_reports(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Compare two saved Showcase JSON reports across matching workloads, packages, and arms."""
    rows: list[dict[str, Any]] = []
    b_wl = baseline.get("workloads") or {}
    c_wl = candidate.get("workloads") or {}

    # 1. bulk_indexing
    b_w1 = {
        (str(a.get("package")), str(a.get("arm"))): a
        for a in ((b_wl.get("bulk_indexing") or {}).get("arms") or ())
        if isinstance(a, Mapping)
    }
    for a in (c_wl.get("bulk_indexing") or {}).get("arms") or ():
        if not isinstance(a, Mapping):
            continue
        k = (str(a.get("package")), str(a.get("arm")))
        ba = b_w1.get(k)
        if ba is None:
            continue
        b_q = float(ba.get("ndcg_at_10") or 0.0)
        c_q = float(a.get("ndcg_at_10") or 0.0)
        b_t = float(ba.get("docs_per_sec") or 0.0)
        c_t = float(a.get("docs_per_sec") or 0.0)
        rows.append(
            {
                "workload": "bulk_indexing",
                "package": k[0],
                "arm": k[1],
                "baseline_quality": round(b_q, 4),
                "candidate_quality": round(c_q, 4),
                "quality_delta": round(c_q - b_q, 4),
                "throughput_ratio_x": round(c_t / b_t, 3) if (b_t > 0.0 and c_t > 0.0) else None,
            }
        )

    # 2. shared_prefix_etl
    b_w2 = {
        (str(r.get("package")), str(r.get("arm")), r.get("batch_size"), str(r.get("decode_mode"))): r
        for r in ((b_wl.get("shared_prefix_etl") or {}).get("runs") or ())
        if isinstance(r, Mapping)
    }
    for r in (c_wl.get("shared_prefix_etl") or {}).get("runs") or ():
        if not isinstance(r, Mapping):
            continue
        k = (str(r.get("package")), str(r.get("arm")), r.get("batch_size"), str(r.get("decode_mode")))
        br = b_w2.get(k)
        if br is None:
            continue
        b_q = float(br.get("grounded_accuracy") or 0.0)
        c_q = float(r.get("grounded_accuracy") or 0.0)
        b_t = float(br.get("valid_and_accurate_docs_per_min") or br.get("tok_per_sec") or 0.0)
        c_t = float(r.get("valid_and_accurate_docs_per_min") or r.get("tok_per_sec") or 0.0)
        rows.append(
            {
                "workload": "shared_prefix_etl",
                "package": k[0],
                "arm": f"{k[1]}_B{k[2]}_{k[3]}",
                "baseline_quality": round(b_q, 4),
                "candidate_quality": round(c_q, 4),
                "quality_delta": round(c_q - b_q, 4),
                "throughput_ratio_x": round(c_t / b_t, 3) if (b_t > 0.0 and c_t > 0.0) else None,
            }
        )

    # 3. mixed_pdf_ocr
    b_w3 = {
        str(a.get("arm")): a
        for a in ((b_wl.get("mixed_pdf_ocr") or {}).get("arms") or ())
        if isinstance(a, Mapping)
    }
    for a in (c_wl.get("mixed_pdf_ocr") or {}).get("arms") or ():
        if not isinstance(a, Mapping):
            continue
        arm = str(a.get("arm"))
        ba = b_w3.get(arm)
        if ba is None:
            continue
        b_q = float(ba.get("combined_quality") or 0.0)
        c_q = float(a.get("combined_quality") or 0.0)
        b_t = float(ba.get("pages_per_sec") or 0.0)
        c_t = float(a.get("pages_per_sec") or 0.0)
        rows.append(
            {
                "workload": "mixed_pdf_ocr",
                "package": str(a.get("package")),
                "arm": arm,
                "baseline_quality": round(b_q, 4),
                "candidate_quality": round(c_q, 4),
                "quality_delta": round(c_q - b_q, 4),
                "throughput_ratio_x": round(c_t / b_t, 3) if (b_t > 0.0 and c_t > 0.0) else None,
            }
        )

    # 5. cpu_hybrid_100k
    b_w5 = {
        (str(r.get("operation")), str(r.get("backend")), int(r.get("batch_q") or 1)): r
        for r in ((b_wl.get("cpu_hybrid_100k") or {}).get("results") or ())
        if isinstance(r, Mapping)
    }
    for r in (c_wl.get("cpu_hybrid_100k") or {}).get("results") or ():
        if not isinstance(r, Mapping):
            continue
        k = (str(r.get("operation")), str(r.get("backend")), int(r.get("batch_q") or 1))
        br = b_w5.get(k)
        if br is None:
            continue
        b_q = float(br.get("recall_at_10") or 0.0)
        c_q = float(r.get("recall_at_10") or 0.0)
        b_t = float(br.get("qps") or 0.0)
        c_t = float(r.get("qps") or 0.0)
        rows.append(
            {
                "workload": "cpu_hybrid_100k",
                "package": k[0],
                "arm": f"{k[1]}_Q{k[2]}",
                "baseline_quality": round(b_q, 4),
                "candidate_quality": round(c_q, 4),
                "quality_delta": round(c_q - b_q, 4),
                "throughput_ratio_x": round(c_t / b_t, 3) if (b_t > 0.0 and c_t > 0.0) else None,
            }
        )
    # 6. interactive_multiturn
    b_w6 = {
        (str(a.get("package")), str(a.get("arm"))): a
        for a in ((b_wl.get("interactive_multiturn") or {}).get("arms") or ())
        if isinstance(a, Mapping)
    }
    for a in (c_wl.get("interactive_multiturn") or {}).get("arms") or ():
        if not isinstance(a, Mapping):
            continue
        k = (str(a.get("package")), str(a.get("arm")))
        ba = b_w6.get(k)
        if ba is None:
            continue
        b_q = 1.0 if ba.get("parity_pass") else 0.0
        c_q = 1.0 if a.get("parity_pass") else 0.0
        b_t = float(ba.get("ttft_speedup_x") or ba.get("session_suffix_tok_per_sec") or 0.0)
        c_t = float(a.get("ttft_speedup_x") or a.get("session_suffix_tok_per_sec") or 0.0)
        rows.append(
            {
                "workload": "interactive_multiturn",
                "package": k[0],
                "arm": k[1],
                "baseline_quality": round(b_q, 4),
                "candidate_quality": round(c_q, 4),
                "quality_delta": round(c_q - b_q, 4),
                "throughput_ratio_x": round(c_t / b_t, 3) if (b_t > 0.0 and c_t > 0.0) else None,
            }
        )
    return rows


def evaluate_showcase_gates(
    report: Mapping[str, Any],
    *,
    advisory: bool = False,
    quality_regression_floor: float = -0.02,
) -> dict[str, Any]:
    """Evaluate Showcase pass/fail gates (swap-free non-cliff runs, zero guard trips, no quality regressions)."""
    failures: list[str] = []
    warnings: list[str] = []
    wl = report.get("workloads") or {}

    for wname in ("bulk_indexing", "shared_prefix_etl", "mixed_pdf_ocr", "interactive_multiturn"):
        w = wl.get(wname)
        if not isinstance(w, Mapping) or w.get("status") == "dry_run":
            continue
        entries = w.get("runs") if wname == "shared_prefix_etl" else w.get("arms")
        for entry in entries or ():
            if not isinstance(entry, Mapping):
                continue
            label = f"{wname}:{entry.get('package')}:{entry.get('arm')}"
            st = str(entry.get("status") or "ok").lower()
            if st in ("failed", "timeout"):
                failures.append(f"{label} failed (status={st})")
            if entry.get("guard_tripped"):
                failures.append(f"{label} tripped DeviceMemoryGuard")
            if float(entry.get("swap_delta_mib") or 0.0) > 0.0:
                failures.append(f"{label} incurred swap_delta_mib={entry.get('swap_delta_mib')}")
            if wname == "interactive_multiturn" and entry.get("parity_pass") is False:
                failures.append(f"{label} failed exact token/SHA-256 parity check")
            if wname == "interactive_multiturn" and entry.get("arm") == "arm_6a_prefix_disk_resume" and st == "ok":
                flushed_n = int(entry.get("flushed_disk_segments") or 0)
                disk_delta = int(entry.get("disk_hits_delta") or 0)
                if flushed_n < 1 or disk_delta < 1 or entry.get("disk_resume_verified") is False:
                    failures.append(
                        f"{label} failed L2 PrefixDiskStore hit verification "
                        f"(flushed_disk_segments={flushed_n}, disk_hits_delta={disk_delta})"
                    )
            if entry.get("matched_length_status") == "unsupported_native_ignore_eos":
                warnings.append(f"{label} does not natively support ignore_eos controlled decode")
            if wname == "bulk_indexing" and st == "ok":
                pkg_s = str(entry.get("package") or "")
                arm_s = str(entry.get("arm") or "")
                enc_mode = str(entry.get("encode_mode") or "").strip().lower()
                is_ane_fast_pkg = pkg_s in ("fast-bge-small", "fast-embeddinggemma-2", "fast-pplx")
                is_hetero_arm = is_ane_fast_pkg and (
                    enc_mode == "gpu_fallback_no_ane"
                    or (arm_s == "fast" and enc_mode not in ("cpu", "gpu"))
                    or enc_mode in ("hetero", "hetero2", "hetero3")
                )
                if is_hetero_arm:
                    ane_flag = entry.get("ane_available")
                    vm_avail, neural_bytes = _extract_neural_nofootprint_bytes(entry.get("memory_4bucket_gb"))
                    fallback_mode = (enc_mode == "gpu_fallback_no_ane") or (ane_flag is False)
                    zero_neural = vm_avail and neural_bytes <= 0
                    if fallback_mode or zero_neural:
                        details: list[str] = []
                        if fallback_mode:
                            details.append(f"encode_mode={enc_mode or 'gpu_fallback_no_ane'}")
                            if ane_flag is False:
                                details.append("ane_available=False")
                        if zero_neural:
                            details.append("neural_nofootprint_bytes==0")
                        fb_reason = entry.get("ane_fallback_reason")
                        if fb_reason:
                            details.append(f"reason={_redact_host_paths(str(fb_reason))}")
                        warnings.append(
                            f"{label} hetero ANE fallback/inactive ({', '.join(details)})"
                        )

    for row in report.get("comparison") or ():
        if not isinstance(row, Mapping):
            continue
        qd = row.get("quality_delta")
        if isinstance(qd, (int, float)) and float(qd) < float(quality_regression_floor):
            failures.append(
                f"compare:{row.get('workload')}:{row.get('package')}:{row.get('arm')} "
                f"quality_delta={qd:+.4f} < {quality_regression_floor}"
            )

    return {
        "passed": len(failures) == 0,
        "advisory": bool(advisory),
        "failures": failures,
        "warnings": warnings,
    }


def render_showcase_markdown(report: Mapping[str, Any]) -> str:
    """Render a clean human-readable Markdown summary across all executed Showcase workloads."""
    host = report.get("host") or {}
    lines: list[str] = [
        "# fast-silicon Showcase Summary",
        "",
        (
            f"- **Host:** `{host.get('chip', 'unknown')}` (`{host.get('mem_gb', 0)} GB`, "
            f"`{host.get('system', '')} {host.get('machine', '')}`, `mlx={host.get('mlx_ver', 'unknown')}`, "
            f"`omlx_patched={host.get('omlx_patched', False)}`)"
        ),
        (
            f"- **Mode:** `dry_run={report.get('dry_run', False)}`, `smoke={report.get('smoke', False)}`, "
            f"`stock_mlx_only={report.get('stock_mlx_only', False)}`, `wall_sec={report.get('wall_sec', 0.0)}s`"
        ),
        f"- **Workloads:** `{', '.join(report.get('selected_workloads') or ())}`",
        "",
    ]
    wl = report.get("workloads") or {}

    if "bulk_indexing" in wl:
        w1 = wl["bulk_indexing"]
        lines.extend(["## 1. Bulk Corpus Indexing", ""])
        lines.append("| Package | Arm | Status | nDCG@10 | Docs/s | Tok/s | Peak GB | Cache Hit |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |")
        for a in w1.get("arms") or ():
            lines.append(
                f"| `{a.get('package')}` | `{a.get('arm')}` | `{a.get('status', w1.get('status'))}` | "
                f"{a.get('ndcg_at_10', '—')} | {a.get('docs_per_sec', '—')} | {a.get('tok_per_sec', '—')} | "
                f"{a.get('peak_gb', '—')} | {a.get('cache_hit', False)} |"
            )
        lines.append("")

    if "shared_prefix_etl" in wl:
        w2 = wl["shared_prefix_etl"]
        lines.extend(
            [
                f"## 2. Shared-Prefix Complex JSON ETL (`{w2.get('n_items', 128)}` docs, `{w2.get('schema_field_count', 15)}` fields)",
                "",
                "| Package | Arm | B | Mode | Valid & Acc Docs/min | Grounded Acc | Loops | Inflation | Peak GB |",
                "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in w2.get("runs") or ():
            lines.append(
                f"| `{r.get('package')}` | `{r.get('arm')}` | {r.get('batch_size')} | `{r.get('decode_mode')}` | "
                f"{r.get('valid_and_accurate_docs_per_min', '—')} | {r.get('grounded_accuracy', '—')} | "
                f"{r.get('repeat_loop_count', '—')} | {r.get('output_token_inflation_ratio', '—')} | {r.get('peak_gb', '—')} |"
            )
        lines.append("")

    if "mixed_pdf_ocr" in wl:
        w3 = wl["mixed_pdf_ocr"]
        lines.extend(["## 3. Real Mixed-PDF OCR Pipeline", ""])
        if w3.get("fast_model_id") or w3.get("stock_model_id"):
            lines.append(
                f"- **Weights:** fast=`{w3.get('fast_model_id', 'unknown')}` vs "
                f"stock=`{w3.get('stock_model_id', 'unknown')}` "
                f"(`matched_weights={w3.get('matched_weights', False)}`)"
            )
            lines.append("")
        lines.append("| Arm | Package | Backend | Pages/s | olmOCR | Gov TEDS | Gov NED | Combined | Peak GB |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for a in w3.get("arms") or ():
            lines.append(
                f"| `{a.get('arm')}` | `{a.get('package')}` | `{a.get('ocr_backend', 'auto')}` | "
                f"{a.get('pages_per_sec', '—')} | {a.get('olmocr_score', '—')} | {a.get('us_gov_teds', '—')} | "
                f"{a.get('us_gov_ned', '—')} | {a.get('combined_quality', '—')} | {a.get('peak_gb', '—')} |"
            )
        lines.append("")

    if "capacity_cliff" in wl:
        w4 = wl["capacity_cliff"]
        lines.extend(["## 4. Capacity Cliff Sweep", ""])
        if w4.get("sweeps"):
            lines.append("| Package | Max Clean Batch | First Batch Cliff | Max Clean Context | First Context Cliff |")
            lines.append("| :--- | ---: | :--- | ---: | :--- |")
            for sw in w4["sweeps"]:
                bs = sw.get("batch_summary") or {}
                cs = sw.get("context_summary") or {}
                lines.append(
                    f"| `{sw.get('package')}` | {bs.get('max_clean_batch', 0)} | "
                    f"{bs.get('first_cliff_status') or 'none'} | {cs.get('max_clean_context', 0)} | "
                    f"{cs.get('first_cliff_status') or 'none'} |"
                )
        else:
            lines.append(f"- Dry-run ladders: `batch={w4.get('batch_ladder')}`, `context={w4.get('context_ladder')}`")
        lines.append("")

    if "cpu_hybrid_100k" in wl:
        w5 = wl["cpu_hybrid_100k"]
        lines.extend(["## 5. 100K CPU Hybrid Search (`0.0 GB` GPU RAM)", ""])
        if w5.get("results"):
            import bench_cpu_hybrid_100k as cpu_bench

            lines.append(cpu_bench.render_cpu_hybrid_markdown(w5))
        else:
            lines.append(f"- Dry-run config: `{w5.get('config')}`")
            lines.append("")

    if "interactive_multiturn" in wl:
        w6 = wl["interactive_multiturn"]
        lines.extend(["## 6. Interactive Multi-Turn Resume & B=1 Speculative Decode", ""])
        lines.append("| Package | Arm | Status | Speedup | Parity | Swap MiB | Peak GB |")
        lines.append("| :--- | :--- | :--- | ---: | :---: | ---: | ---: |")
        for a in w6.get("arms") or ():
            sp = a.get("ttft_speedup_x", a.get("speedup_x", "—"))
            sp_s = f"{sp}x" if isinstance(sp, (int, float)) else str(sp)
            lines.append(
                f"| `{a.get('package')}` | `{a.get('arm')}` | `{a.get('status', w6.get('status'))}` | "
                f"{sp_s} | {a.get('parity_pass', '—')} | {a.get('swap_delta_mib', '—')} | {a.get('peak_gb', '—')} |"
            )
        lines.append("")

    if report.get("comparison"):
        lines.extend(["## Offline Comparison vs Baseline", ""])
        lines.append("| Workload | Package | Arm | Baseline | Candidate | Delta | Speedup |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
        for c in report["comparison"]:
            sp = f"{c['throughput_ratio_x']:.3f}x" if c.get("throughput_ratio_x") is not None else "—"
            lines.append(
                f"| `{c['workload']}` | `{c['package']}` | `{c['arm']}` | "
                f"{c['baseline_quality']:.4f} | {c['candidate_quality']:.4f} | "
                f"{c['quality_delta']:+.4f} | {sp} |"
            )
        lines.append("")

    gs = report.get("gate_summary")
    if isinstance(gs, Mapping):
        verdict = "PASS" if gs.get("passed") else ("ADVISORY_FAIL" if gs.get("advisory") else "FAIL")
        lines.append(f"**Gate Verdict:** `{verdict}` (failures={len(gs.get('failures') or ())}, warnings={len(gs.get('warnings') or ())})")
        for warn_msg in gs.get("warnings") or ():
            lines.append(f"- **Warning:** {warn_msg}")
        lines.append("")
    return "\n".join(lines)


def run_showcase(
    *,
    workloads: str | Sequence[str] = "all",
    packages: Sequence[str] | None = None,
    dry_run: bool = False,
    smoke: bool = False,
    stock_mlx_only: bool = False,
    refresh_stock_baseline: bool = False,
    stock_cache_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    fast_python: str = sys.executable,
    public_python: str | None = None,
    pplx_mlx_path: str | Path | None = None,
    compare_path: str | Path | None = None,
    advisory_gates: bool = False,
    cpu_backend: str = "auto",
    use_queue: bool = False,
    gpu_lock_path: str | Path | None = None,
    timeout_sec: float = 600.0,
    etl_batch_sizes: Sequence[int] | None = None,
    etl_manifest_path: str | Path | None = None,
    mixed_pdf_manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run selected Showcase workloads and return the unified JSON scorecard."""
    selected = parse_workloads_arg(workloads)
    host_meta = probe_host_metadata_no_mlx(public_python=public_python)
    try:
        _, lock_sha = load_lockfile()
    except Exception:
        lock_sha = "unpinned"

    needs_gpu = (not dry_run) and any(w != "cpu_hybrid_100k" for w in selected)
    lock_ctx = (
        gpu_validation_lock(lock_path=gpu_lock_path, label="showcase", use_queue=bool(use_queue), est_sec=600.0)
        if needs_gpu
        else nullcontext(None)
    )

    t0 = time.perf_counter()
    results_by_workload: dict[str, Any] = {}
    with lock_ctx as swap_info:
        if "bulk_indexing" in selected:
            results_by_workload["bulk_indexing"] = run_bulk_indexing_workload(
                packages=packages,
                dry_run=dry_run,
                smoke=smoke,
                stock_mlx_only=stock_mlx_only,
                refresh_stock_baseline=refresh_stock_baseline,
                stock_cache_dir=stock_cache_dir,
                cache_dir=cache_dir,
                fast_python=fast_python,
                public_python=public_python,
                pplx_mlx_path=pplx_mlx_path,
                host_meta=host_meta,
                lock_sha=lock_sha,
                timeout_sec=timeout_sec,
            )
        if "shared_prefix_etl" in selected:
            results_by_workload["shared_prefix_etl"] = run_shared_prefix_etl_workload(
                etl_manifest_path=etl_manifest_path,
                packages=packages,
                batch_sizes=etl_batch_sizes,
                dry_run=dry_run,
                smoke=smoke,
                stock_mlx_only=stock_mlx_only,
                refresh_stock_baseline=refresh_stock_baseline,
                stock_cache_dir=stock_cache_dir,
                cache_dir=cache_dir,
                fast_python=fast_python,
                public_python=public_python,
                host_meta=host_meta,
                lock_sha=lock_sha,
                timeout_sec=timeout_sec,
            )
        if "mixed_pdf_ocr" in selected:
            results_by_workload["mixed_pdf_ocr"] = run_mixed_pdf_ocr_workload(
                mixed_pdf_manifest_path=mixed_pdf_manifest_path,
                dry_run=dry_run,
                smoke=smoke,
                stock_mlx_only=stock_mlx_only,
                refresh_stock_baseline=refresh_stock_baseline,
                stock_cache_dir=stock_cache_dir,
                cache_dir=cache_dir,
                fast_python=fast_python,
                public_python=public_python,
                host_meta=host_meta,
                lock_sha=lock_sha,
                timeout_sec=timeout_sec,
            )
        if "capacity_cliff" in selected:
            results_by_workload["capacity_cliff"] = run_capacity_cliff_workload(
                packages=packages,
                dry_run=dry_run,
                smoke=smoke,
                stock_mlx_only=stock_mlx_only,
                fast_python=fast_python,
                public_python=public_python,
                pplx_mlx_path=pplx_mlx_path,
                timeout_sec=timeout_sec,
            )
        if "cpu_hybrid_100k" in selected:
            results_by_workload["cpu_hybrid_100k"] = run_cpu_hybrid_100k_workload(
                dry_run=dry_run,
                smoke=smoke,
                cpu_backend=cpu_backend,
            )
        if "interactive_multiturn" in selected:
            results_by_workload["interactive_multiturn"] = run_interactive_multiturn_workload(
                packages=packages,
                dry_run=dry_run,
                smoke=smoke,
                stock_mlx_only=stock_mlx_only,
                fast_python=fast_python,
                public_python=public_python,
                timeout_sec=timeout_sec,
            )

    swap_summary = dict(swap_info) if isinstance(swap_info, Mapping) else None
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite": "fast_silicon_showcase_5w",
        "dry_run": bool(dry_run),
        "smoke": bool(smoke),
        "stock_mlx_only": bool(stock_mlx_only),
        "selected_workloads": selected,
        "host": host_meta,
        "dataset_lock_sha256": lock_sha,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "swap_window": swap_summary,
        "workloads": results_by_workload,
    }
    if compare_path:
        cp = Path(compare_path).expanduser().resolve()
        baseline_doc = json.loads(cp.read_text(encoding="utf-8"))
        report["compare_baseline_path"] = str(cp)
        report["comparison"] = compare_showcase_reports(baseline_doc, report)
    report["gate_summary"] = evaluate_showcase_gates(report, advisory=bool(advisory_gates))
    return report


def _extract_pareto_points(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect normalized Pareto scatter points across all Showcase workloads."""
    pts: list[dict[str, Any]] = []
    wl = report.get("workloads") or {}

    # Workload 1: bulk_indexing
    w1 = wl.get("bulk_indexing") or {}
    for arm in w1.get("arms") or ():
        if isinstance(arm, Mapping) and arm.get("docs_per_sec"):
            pts.append(
                {
                    "workload": "bulk_indexing",
                    "label": f"{arm.get('package')} ({arm.get('arm')})",
                    "series": "fast" if arm.get("arm") == "fast" else str(arm.get("arm", "stock")),
                    "x": float(arm["docs_per_sec"]) * 60.0,
                    "y": float(arm.get("ndcg_at_10") or 0.0),
                    "peak_gb": float(arm.get("peak_gb") or 1.0),
                    "oom": False,
                }
            )

    # Workload 2: shared_prefix_etl
    w2 = wl.get("shared_prefix_etl") or {}
    for run in w2.get("runs") or ():
        if isinstance(run, Mapping) and run.get("decode_mode") == "free_decode":
            dpm = run.get("valid_and_accurate_docs_per_min")
            if dpm is not None:
                dpm_f = float(dpm)
                if math.isfinite(dpm_f):
                    pts.append(
                        {
                            "workload": "shared_prefix_etl",
                            "label": f"{run.get('package')} B={run.get('batch_size')} ({run.get('arm')})",
                            "series": "fast" if run.get("arm") == "fast" else str(run.get("arm", "stock")),
                            "x": max(0.1, dpm_f),
                            "y": float(run.get("grounded_accuracy") or 0.0),
                            "peak_gb": float(run.get("peak_gb") or 2.0),
                            "oom": False,
                        }
                    )

    # Workload 3: mixed_pdf_ocr
    w3 = wl.get("mixed_pdf_ocr") or {}
    for arm in w3.get("arms") or ():
        if isinstance(arm, Mapping) and arm.get("pages_per_sec"):
            pts.append(
                {
                    "workload": "mixed_pdf_ocr",
                    "label": str(arm.get("arm")),
                    "series": "fast" if str(arm.get("package", "")).startswith("fast-") else "stock_vanilla",
                    "x": float(arm["pages_per_sec"]) * 60.0,
                    "y": float(arm.get("combined_quality") or 0.0),
                    "peak_gb": float(arm.get("peak_gb") or 1.0),
                    "oom": False,
                }
            )

    # Workload 4: capacity_cliff (surface OOM / cliff markers!)
    w4 = wl.get("capacity_cliff") or {}
    for sw in w4.get("sweeps") or ():
        if not isinstance(sw, Mapping):
            continue
        pkg = str(sw.get("package") or "")
        series = "fast" if pkg.startswith("fast-") else "stock_vanilla"
        for pt in sw.get("batch_points") or ():
            st = str(pt.get("status") or "")
            if st in ("METAL_OOM", "SIGKILL_OOM", "SWAP_CLIFF", "GUARD_TRIP", "TIMEOUT"):
                b_f = float(pt.get("batch") or 1)
                if math.isfinite(b_f):
                    pts.append(
                        {
                            "workload": "capacity_cliff",
                            "label": f"{pkg} B={pt.get('batch')} [{st}]",
                            "series": series,
                            "x": max(1.0, b_f),
                            "y": 0.05,
                            "peak_gb": float(pt.get("peak_gb") or 24.0),
                            "oom": True,
                            "cliff_status": st,
                        }
                    )

    # Workload 5: cpu_hybrid_100k
    w5 = wl.get("cpu_hybrid_100k") or {}
    for row in w5.get("results") or ():
        if isinstance(row, Mapping) and row.get("qps"):
            pts.append(
                {
                    "workload": "cpu_hybrid_100k",
                    "label": f"{row.get('operation')} Q={row.get('batch_q')} ({row.get('backend')})",
                    "series": "cpu_hybrid" if row.get("backend") != "numpy" else "stock_vanilla",
                    "x": float(row["qps"]),
                    "y": float(row.get("recall_at_10") or 0.0),
                    "peak_gb": 0.0,
                    "oom": False,
                }
            )
    return pts


def _sanitize_pareto_points(raw_pts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    clean: list[dict[str, Any]] = []
    for p in raw_pts:
        try:
            xv = float(p["x"])
            yv = float(p["y"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(xv) and math.isfinite(yv)):
            continue
        try:
            pgb = float(p.get("peak_gb") or 0.0)
        except (TypeError, ValueError):
            pgb = 0.0
        if not math.isfinite(pgb) or pgb < 0.0:
            pgb = 0.0
        clean.append({**dict(p), "x": xv, "y": yv, "peak_gb": pgb})
    return clean


def render_showcase_pareto_svg(report: Mapping[str, Any]) -> str:
    """Render a deterministic pure-Python unified Showcase Pareto SVG (Accuracy vs Throughput, bubble=Peak GB, X=OOM)."""
    width, height = 920, 500
    pad_l, pad_r, pad_t, pad_b = 76, 230, 64, 62
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    pts = _sanitize_pareto_points(_extract_pareto_points(report))
    host = report.get("host") or {}
    title = "Full Silicon 5-Workload Showcase Pareto (Accuracy vs Throughput)"
    subtitle = (
        f"{host.get('chip', 'Host')} ({host.get('mem_gb', 0)} GB) | "
        f"workloads: {', '.join(report.get('selected_workloads') or WORKLOAD_NAMES)} | "
        f"bubble = Peak GB, X = OOM/Cliff"
    )

    x_vals = [max(0.1, float(p["x"])) for p in pts] or [1.0, 1000.0]
    min_lx = math.floor(math.log10(min(x_vals)))
    max_lx = math.ceil(math.log10(max(x_vals)))
    if max_lx <= min_lx:
        max_lx = min_lx + 1.0

    def _sx(x_val: float) -> float:
        lx = math.log10(max(0.1, float(x_val)))
        return pad_l + ((lx - min_lx) / (max_lx - min_lx)) * plot_w

    def _sy(y_val: float) -> float:
        clamped = max(0.0, min(1.02, float(y_val)))
        return pad_t + plot_h - (clamped / 1.02) * plot_h

    series_colors: dict[str, str] = {
        "fast": "#22c55e",
        "stock_length_sorted": "#f59e0b",
        "stock_vanilla": "#94a3b8",
        "cpu_hybrid": "#38bdf8",
    }

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="{pad_l}" y="28" fill="#f8fafc" font-family="ui-sans-serif,system-ui,sans-serif" '
        f'font-size="16" font-weight="700">{_xml_escape(title)}</text>',
        f'<text x="{pad_l}" y="47" fill="#94a3b8" font-family="ui-sans-serif,system-ui,sans-serif" '
        f'font-size="11">{_xml_escape(subtitle)}</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#1e293b" stroke="#334155" stroke-width="1"/>',
    ]

    for ty in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        py = _sy(ty)
        parts.append(
            f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + plot_w}" y2="{py:.1f}" '
            f'stroke="#334155" stroke-dasharray="3,3" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{py + 4:.1f}" text-anchor="end" fill="#cbd5e1" '
            f'font-family="ui-monospace,monospace" font-size="10">{ty:.1f}</text>'
        )

    dec = int(min_lx)
    while dec <= int(max_lx):
        px = _sx(10.0**dec)
        parts.append(
            f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + plot_h}" '
            f'stroke="#334155" stroke-dasharray="3,3" stroke-width="1"/>'
        )
        lbl = f"{int(10**dec):,}" if dec >= 0 else f"{10.0**dec:g}"
        parts.append(
            f'<text x="{px:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" fill="#cbd5e1" '
            f'font-family="ui-monospace,monospace" font-size="10">{_xml_escape(lbl)}</text>'
        )
        dec += 1

    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" fill="#e2e8f0" '
        f'font-family="ui-sans-serif,system-ui,sans-serif" font-size="12" font-weight="600">'
        f"Throughput (Docs/min or QPS, log10 scale)</text>"
    )
    parts.append(
        f'<text x="20" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" fill="#e2e8f0" '
        f'font-family="ui-sans-serif,system-ui,sans-serif" font-size="12" font-weight="600" '
        f'transform="rotate(-90 20 {pad_t + plot_h / 2:.1f})">Quality / Accuracy / Recall@10</text>'
    )

    if not pts:
        parts.append(
            f'<text x="{pad_l + plot_w / 2:.1f}" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
            f'fill="#94a3b8" font-family="ui-sans-serif,system-ui,sans-serif" font-size="13">'
            f"Dry-run plan validated (run live capture to populate Pareto measurements)</text>"
        )
    else:
        for p in pts:
            cx = _sx(float(p["x"]))
            cy = _sy(float(p["y"]))
            color = series_colors.get(str(p.get("series")), "#e2e8f0")
            if p.get("oom"):
                # Distinct red X marker for OOM / Swap / Guard cliff
                d = 6.0
                parts.append(
                    f'<g stroke="#ef4444" stroke-width="2.5">'
                    f'<line x1="{cx - d:.1f}" y1="{cy - d:.1f}" x2="{cx + d:.1f}" y2="{cy + d:.1f}"/>'
                    f'<line x1="{cx - d:.1f}" y1="{cy + d:.1f}" x2="{cx + d:.1f}" y2="{cy - d:.1f}"/>'
                    f"<title>{_xml_escape(str(p['label']))}</title></g>"
                )
            else:
                peak_gb = max(0.0, float(p.get("peak_gb") or 0.0))
                rad = 4.5 + min(12.0, math.sqrt(peak_gb) * 2.1)
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{color}" '
                    f'fill-opacity="0.82" stroke="#f8fafc" stroke-width="1">'
                    f"<title>{_xml_escape(str(p['label']))}: x={p['x']:.1f}, y={p['y']:.3f}, "
                    f"peak={peak_gb:.2f} GB</title></circle>"
                )

    lx = pad_l + plot_w + 18
    ly = pad_t + 12
    parts.append(
        f'<text x="{lx}" y="{ly}" fill="#f8fafc" font-family="ui-sans-serif,system-ui,sans-serif" '
        f'font-size="12" font-weight="700">Showcase Series</text>'
    )
    legend_rows = (
        ("Full Silicon (fast-*)", "#22c55e", False),
        ("stock MLX (length-sorted)", "#f59e0b", False),
        ("stock MLX (vanilla)", "#94a3b8", False),
        ("100K CPU Hybrid (0 GB GPU)", "#38bdf8", False),
        ("OOM / Swap / Guard Cliff", "#ef4444", True),
    )
    for idx_r, (lbl, col, is_x) in enumerate(legend_rows):
        ry = ly + 24 + idx_r * 24
        if is_x:
            parts.append(
                f'<g stroke="{col}" stroke-width="2">'
                f'<line x1="{lx + 2}" y1="{ry - 8}" x2="{lx + 10}" y2="{ry}"/>'
                f'<line x1="{lx + 2}" y1="{ry}" x2="{lx + 10}" y2="{ry - 8}"/></g>'
            )
        else:
            parts.append(f'<circle cx="{lx + 6}" cy="{ry - 4}" r="5.5" fill="{col}" stroke="#f8fafc" stroke-width="1"/>')
        parts.append(
            f'<text x="{lx + 18}" y="{ry}" fill="#cbd5e1" font-family="ui-sans-serif,system-ui,sans-serif" '
            f'font-size="10.5">{_xml_escape(lbl)}</text>'
        )
    parts.append("</svg>\n")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Isolated GPU Worker Implementations (MLX imported ONLY inside worker!)
# ---------------------------------------------------------------------------


def _extract_four_bucket_peak_gb(mem4: Mapping[str, Any] | None) -> float | None:
    if not isinstance(mem4, Mapping):
        return None
    val = (
        mem4.get("peak_combined_with_model_mapped_gb")
        or mem4.get("combined_with_model_mapped_gb")
        or mem4.get("mlx_peak_gb")
    )
    return round(float(val), 3) if isinstance(val, (int, float)) else None


_HOST_HOME_PATH_RE = re.compile(r"(?i)(?:/private)?/(?:Users|home)/[^/\s,)\"']+")
_NEURAL_VM_KEYS: tuple[str, ...] = (
    "ledger_tag_neural_nofootprint_bytes",
    "ledger_tag_neural_nofootprint_total_bytes",
    "ledger_tag_neural_footprint_bytes",
)


def _redact_host_paths(text: str) -> str:
    """Replace host home directory prefixes with ``$HOME`` so receipts & Markdown stay leak-clean."""
    out = str(text)
    home_prefixes: list[str] = []
    try:
        home_p = Path.home()
        for cand in (home_p.resolve(), home_p):
            s = str(cand).rstrip("/")
            if s and s != "/" and s not in home_prefixes:
                home_prefixes.append(s)
    except (OSError, RuntimeError):
        pass
    for prefix in sorted(home_prefixes, key=len, reverse=True):
        out = out.replace(prefix, "$HOME")
    return _HOST_HOME_PATH_RE.sub("$HOME", out)


def _extract_neural_nofootprint_bytes(mem4: Mapping[str, Any] | None) -> tuple[bool, int]:
    """Return ``(vm_available, max_neural_bytes)`` from a 4-bucket memory snapshot."""
    if not isinstance(mem4, Mapping):
        return False, 0
    vm = mem4.get("task_vm_info")
    if not isinstance(vm, Mapping) or vm.get("available") is not True:
        return False, 0
    if not any(k in vm for k in _NEURAL_VM_KEYS):
        return False, 0
    parsed: list[int] = []
    for k in _NEURAL_VM_KEYS:
        raw = vm.get(k)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            parsed.append(int(raw))
        except (TypeError, ValueError):
            continue
    if not parsed:
        return False, 0
    return True, max(0, max(parsed))


def _resolve_worker_ane_encode_mode(
    eng: Any,
    *,
    requested_mode: str,
) -> tuple[str, bool | None, str | None]:
    """Return truthful ``(encode_mode, ane_available, fallback_reason)`` for a fast-* embedding engine."""
    ane_attr = getattr(eng, "ane_available", None)
    ane_avail = bool(ane_attr) if isinstance(ane_attr, bool) else None
    reason_raw = getattr(eng, "ane_fallback_reason", None) or getattr(eng, "_ane_init_error", None)
    reason = _redact_host_paths(str(reason_raw)) if reason_raw else None

    eff_attr = getattr(eng, "effective_encode_mode", None)
    if isinstance(eff_attr, str) and eff_attr.strip():
        return eff_attr.strip(), ane_avail, reason

    if requested_mode in ("hetero", "hetero2", "hetero3"):
        resolved = getattr(eng, "default_mode", None)
        if ane_avail is False or resolved == "gpu":
            return "gpu_fallback_no_ane", (False if ane_avail is None else ane_avail), reason
    return requested_mode, ane_avail, reason


def _execute_isolated_worker_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Execute one isolated Showcase GPU task in a dedicated worker subprocess."""
    from fast_shared.bench import DeviceMemoryGuard, FourBucketMemoryProbe, wired_limit

    kind = str(task.get("kind") or "")
    pkg_name = str(task.get("package") or "")
    swap_before = read_host_swap_used_mib()
    probe = FourBucketMemoryProbe()
    guard = DeviceMemoryGuard()
    guard_tripped = False

    def _finish(body: dict[str, Any]) -> dict[str, Any]:
        snap = probe.snapshot()
        mem4 = snap.to_dict() if hasattr(snap, "to_dict") else (dict(snap) if isinstance(snap, Mapping) else {})
        swap_delta = round(max(0.0, read_host_swap_used_mib() - swap_before), 2)
        return {
            **body,
            "memory_4bucket_gb": mem4,
            "peak_gb": _extract_four_bucket_peak_gb(mem4),
            "swap_delta_mib": swap_delta,
            "guard_tripped": bool(guard_tripped),
        }

    def _safe_close(obj: Any) -> None:
        close_fn = getattr(obj, "close", None)
        if callable(close_fn):
            close_fn()

    if kind == "bulk_indexing":
        cache_dir = resolve_cache_dir(task.get("cache_dir"))
        passage_cap = int(task.get("passage_cap") or 1500)
        length_sorted = bool(task.get("length_sorted", False))
        pplx_mlx_path = task.get("pplx_mlx_path")
        ctx_lengths = [int(x) for x in (task.get("context_lengths") or DEFAULT_LONGEMBED_CONTEXT_LENGTHS)]
        req_encode_mode = str(task.get("encode_mode") or "").strip().lower()
        is_cpu_amx_arm = req_encode_mode == "cpu" and pkg_name in ("fast-embeddinggemma-2", "fast-bge-small")
        lock, _ = load_lockfile()

        wl_ctx = nullcontext(None) if is_cpu_amx_arm else wired_limit()
        with wl_ctx:
            if not is_cpu_amx_arm:
                _maybe_dvfs_prewarm_worker()
            guard.arm()
            if pkg_name == "fast-pplx" or pkg_name == "public-pplx":
                # Real LongEmbed 2wikimqa + per-context-length passkey (never cross-length pooled!)
                # Deterministically capped to all gold relevant docs + sorted distractors up to longembed_corpus_cap
                # and scored via w512_ov64 windowed MaxSim (Dead-End #26) on both fast-pplx and public-pplx.
                longembed_corpus_cap = (
                    max(1, int(task["longembed_corpus_cap"]))
                    if task.get("longembed_corpus_cap") is not None
                    else (SMOKE_LONGEMBED_CORPUS_CAP if task.get("smoke") else DEFAULT_LONGEMBED_CORPUS_CAP)
                )
                req_doc_pooling = str(task.get("doc_pooling") or DEFAULT_LONGEMBED_DOC_POOLING)
                per_len_packs = load_longembed_per_length(
                    "passkey",
                    context_lengths=ctx_lengths,
                    max_queries_per_length=8 if task.get("smoke") else 25,
                    lock=lock,
                    cache_dir=cache_dir,
                    local_files_only=True,
                )
                wiki_pack = load_longembed_subset(
                    "2wikimqa",
                    max_queries=8 if task.get("smoke") else 25,
                    lock=lock,
                    cache_dir=cache_dir,
                    local_files_only=True,
                )
                pplx_res_obj: Any = None
                enc_ctx_fn: Callable[[list[list[str]]], list[Any]] | None = None
                eng_mv: Any = None
                pplx_encode_mode: str | None = None
                pplx_ane_avail: bool | None = None
                pplx_fallback_reason: str | None = None
                if pkg_name == "fast-pplx":
                    from fast_pplx.engine import FastPplx

                    home = resolve_package_home("fast-pplx")
                    eng = FastPplx(home=home, mode="hetero2", local_files_only=True)
                    pplx_res_obj = eng
                    pplx_encode_mode, pplx_ane_avail, pplx_fallback_reason = _resolve_worker_ane_encode_mode(
                        eng, requested_mode="hetero2"
                    )
                    if pplx_encode_mode == "gpu_fallback_no_ane":
                        warnings.warn(
                            f"[showcase] bulk_indexing fast-pplx degraded from hetero2 to GPU-only "
                            f"(encode_mode='gpu_fallback_no_ane', home={_redact_host_paths(str(home))}"
                            + (f", reason={pplx_fallback_reason}" if pplx_fallback_reason else "")
                            + ")",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    enc_q = lambda txts: eng.encode_queries(txts, mode="hetero2", output_dtype="float32", normalize=True)
                    enc_d = lambda txts: eng.encode_documents(txts, mode="hetero2", output_dtype="float32", normalize=True)
                    if req_doc_pooling != "single" and hasattr(eng, "encode_documents_multivector"):
                        eng_mv = eng
                else:
                    from _outcome_public_backends import build_public_cat1_adapter

                    ad = build_public_cat1_adapter(
                        "public-pplx",
                        tier="tier1",
                        pplx_mlx_path=pplx_mlx_path,
                        length_sorted=length_sorted,
                    )
                    pplx_res_obj = ad
                    enc_q = ad.enc_q
                    enc_d = ad.enc_d
                    if req_doc_pooling != "single":
                        enc_ctx_fn = getattr(ad, "enc_ctx", None)

                use_windowed_maxsim = bool(
                    req_doc_pooling != "single" and (eng_mv is not None or enc_ctx_fn is not None)
                )
                eff_doc_pooling = DEFAULT_LONGEMBED_DOC_POOLING if use_windowed_maxsim else "single"

                try:
                    t0 = time.perf_counter()
                    ndcg_scores: list[float] = []
                    per_len_ndcg: dict[str, float] = {}
                    tot_docs = 0
                    tot_gold_seeded = 0
                    tot_chars = 0
                    for lbl, pack in [("2wikimqa", wiki_pack)] + [(f"passkey_{L}", per_len_packs[L]) for L in ctx_lengths]:
                        d_ids, n_gold = select_capped_longembed_corpus(pack, corpus_cap=longembed_corpus_cap)
                        q_ids = sorted(pack["queries"].keys())
                        d_txts = [pack["corpus"][i] for i in d_ids]
                        q_txts = [pack["queries"][i] for i in q_ids]
                        tot_docs += len(d_txts)
                        tot_gold_seeded += n_gold
                        tot_chars += sum(len(x) for x in d_txts)
                        q_vecs = enc_q(q_txts)
                        if use_windowed_maxsim:
                            if eng_mv is not None:
                                flat_wins, doc_offsets = eng_mv.encode_documents_multivector(
                                    d_txts,
                                    window_tokens=DEFAULT_LONGEMBED_WINDOW_TOKENS,
                                    context_tokens=2048,
                                    overlap=DEFAULT_LONGEMBED_WINDOW_OVERLAP,
                                    repeat_header_tokens=128,
                                    mode="hetero2",
                                    output_dtype="float32",
                                    normalize=True,
                                )
                            else:
                                assert enc_ctx_fn is not None
                                import numpy as _np

                                q_dim = int(_np.asarray(q_vecs).shape[1]) if len(q_vecs) else 1024
                                flat_wins, doc_offsets = _encode_multivector_via_ctx(
                                    d_ids,
                                    d_txts,
                                    enc_ctx_fn,
                                    window_tokens=DEFAULT_LONGEMBED_WINDOW_TOKENS,
                                    overlap=DEFAULT_LONGEMBED_WINDOW_OVERLAP,
                                    embed_dim=q_dim,
                                )
                            ev = evaluate_windowed_maxsim_rankings(
                                q_ids, q_vecs, d_ids, flat_wins, doc_offsets, pack["qrels"], agg="maxsim", k=10
                            )
                        else:
                            d_vecs = enc_d(d_txts)
                            ev = evaluate_retrieval_rankings(q_ids, q_vecs, d_ids, d_vecs, pack["qrels"])
                        sc = float(ev.get("ndcg@10", 0.0) or 0.0)
                        ndcg_scores.append(sc)
                        per_len_ndcg[lbl] = round(sc, 4)
                        _, refusal = guard.check()
                        if refusal is not None:
                            guard_tripped = True
                            break
                    wall = max(time.perf_counter() - t0, 1e-6)
                    est_tokens = max(1, tot_chars // 4)
                    pplx_body: dict[str, Any] = {
                        "status": "ok",
                        "ndcg_at_10": round(sum(ndcg_scores) / max(1, len(ndcg_scores)), 4),
                        "per_length_ndcg_at_10": per_len_ndcg,
                        "n_docs": tot_docs,
                        "n_gold_docs_seeded": tot_gold_seeded,
                        "longembed_corpus_cap": longembed_corpus_cap,
                        "doc_pooling": eff_doc_pooling,
                        "wall_sec": round(wall, 4),
                        "docs_per_sec": round(tot_docs / wall, 2),
                        "tok_per_sec": round(est_tokens / wall, 2),
                    }
                    if pkg_name == "fast-pplx" and pplx_ane_avail is not None:
                        pplx_body["encode_mode"] = pplx_encode_mode or "hetero2"
                        pplx_body["ane_available"] = pplx_ane_avail
                        if pplx_fallback_reason is not None:
                            pplx_body["ane_fallback_reason"] = pplx_fallback_reason
                    return _finish(pplx_body)
                finally:
                    _safe_close(pplx_res_obj)

            # BGE-small / EmbeddingGemma-2: 1K-2K real nanobeir_en + legalbench_rag passages
            nb = load_nanobeir_subset("NanoSciFact", lock=lock, cache_dir=cache_dir, local_files_only=True)
            lb = load_legalbench_rag(tier="tier1", max_docs=8 if task.get("smoke") else 24, lock=lock, cache_dir=cache_dir, local_files_only=True)
            nb_qids = sorted(nb["queries"].keys())[: (12 if task.get("smoke") else 50)]
            nb_corpus = nb["corpus"]
            nb_qrels = nb["qrels"]
            # Seed with ALL gold relevant doc IDs for selected queries before topping up with sorted distractors.
            gold_dids = sorted(
                {
                    did
                    for qid in nb_qids
                    for did, rel in (nb_qrels.get(qid) or {}).items()
                    if float(rel) > 0.0 and did in nb_corpus
                }
            )
            gold_set = set(gold_dids)
            nb_target = max(len(gold_dids), max(1, passage_cap // 2))
            distractors = [did for did in sorted(nb_corpus.keys()) if did not in gold_set][: max(0, nb_target - len(gold_dids))]
            nb_dids = gold_dids + distractors
            lb_chunks = [
                ch
                for did in sorted(lb["corpus_texts"].keys())
                for ch in chunk_document_char_spans(did, lb["corpus_texts"][did], chunk_chars=1024, overlap_chars=0)
            ][: max(1, passage_cap - len(nb_dids))]

            is_emb2_pkg = pkg_name in ("fast-embeddinggemma-2", "public-embeddinggemma-2")
            eff_max_len = (
                int(task["max_length"])
                if task.get("max_length") is not None
                else (DEFAULT_EMB2_MAX_LENGTH if is_emb2_pkg else DEFAULT_BGE_MAX_LENGTH)
            )

            close_obj: Any = None
            eff_encode_mode: str = req_encode_mode or "hetero"
            ane_avail_flag: bool | None = None
            ane_fallback_reason: str | None = None
            if pkg_name == "fast-bge-small":
                from fast_bge_small.engine import FastBgeSmall

                target_bge_mode = "cpu" if req_encode_mode == "cpu" else "hetero"
                bge_kw: dict[str, Any] = {
                    "home": resolve_package_home("fast-bge-small"),
                    "default_mode": target_bge_mode,
                    "warmup": True,
                    "local_files_only": True,
                }
                if target_bge_mode == "cpu":
                    bge_kw["enable_ane"] = False
                try:
                    eng = FastBgeSmall(**_filter_supported_kwargs(FastBgeSmall.__init__, bge_kw))
                except ValueError:
                    if target_bge_mode == "cpu":
                        return _finish(
                            {
                                "status": "skipped_unsupported",
                                "encode_mode": "cpu",
                                "cpu_amx": False,
                                "gpu_ram_gb": 0.0,
                                "reason": "FastBgeSmall does not support default_mode='cpu' in this build",
                            }
                        )
                    raise
                close_obj = eng
                if not is_cpu_amx_arm:
                    eff_encode_mode, ane_avail_flag, ane_fallback_reason = _resolve_worker_ane_encode_mode(
                        eng, requested_mode=target_bge_mode
                    )
                    if eff_encode_mode == "gpu_fallback_no_ane":
                        warnings.warn(
                            f"[showcase] bulk_indexing {pkg_name} degraded from hetero to GPU-only "
                            f"(encode_mode='gpu_fallback_no_ane'"
                            + (f", reason={ane_fallback_reason}" if ane_fallback_reason else "")
                            + ")",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                enc_q = lambda txts: eng.encode_texts(txts, is_query=True, add_query_prefix=True)
                enc_d = lambda txts: eng.encode_texts(txts, is_query=False, add_query_prefix=False)
            elif pkg_name == "fast-embeddinggemma-2":
                from fast_embeddinggemma_2.engine import FastEmbeddingGemma2

                target_emb2_mode = "cpu" if req_encode_mode == "cpu" else "hetero"
                emb2_kw: dict[str, Any] = {
                    "home": resolve_package_home("fast-embeddinggemma-2"),
                    "default_mode": target_emb2_mode,
                    "warmup": True,
                    "local_files_only": True,
                }
                if target_emb2_mode == "cpu":
                    emb2_kw["enable_ane"] = False
                try:
                    eng = FastEmbeddingGemma2(**_filter_supported_kwargs(FastEmbeddingGemma2.__init__, emb2_kw))
                except ValueError:
                    if target_emb2_mode == "cpu":
                        return _finish(
                            {
                                "status": "skipped_unsupported",
                                "encode_mode": "cpu",
                                "cpu_amx": False,
                                "gpu_ram_gb": 0.0,
                                "reason": "FastEmbeddingGemma2 rejected default_mode='cpu'",
                            }
                        )
                    raise
                close_obj = eng
                if not is_cpu_amx_arm:
                    eff_encode_mode, ane_avail_flag, ane_fallback_reason = _resolve_worker_ane_encode_mode(
                        eng, requested_mode=target_emb2_mode
                    )
                    if eff_encode_mode == "gpu_fallback_no_ane":
                        warnings.warn(
                            f"[showcase] bulk_indexing {pkg_name} degraded from hetero to GPU-only "
                            f"(encode_mode='gpu_fallback_no_ane'"
                            + (f", reason={ane_fallback_reason}" if ane_fallback_reason else "")
                            + ")",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                enc_q = lambda txts: eng.encode_texts(
                    txts, is_query=True, add_query_prefix=True, max_length=eff_max_len
                )
                enc_d = lambda txts: eng.encode_texts(
                    txts, is_query=False, add_document_prefix=True, max_length=eff_max_len
                )
            else:
                from _outcome_public_backends import build_public_cat1_adapter

                ad_kw: dict[str, Any] = {"tier": "tier1", "length_sorted": length_sorted}
                if is_emb2_pkg:
                    ad_kw["max_length"] = eff_max_len
                ad = build_public_cat1_adapter(pkg_name, **ad_kw)
                enc_q = ad.enc_q_nb
                enc_d = ad.enc_d_nb
                if getattr(ad, "max_length", None) is not None:
                    eff_max_len = int(ad.max_length)
                close_obj = ad

            try:
                t0 = time.perf_counter()
                nb_d_txts = [nb_corpus[i] for i in nb_dids]
                nb_q_txts = [nb["queries"][i] for i in nb_qids]
                lb_c_txts = [c.text for c in lb_chunks]
                all_d_txts = nb_d_txts + lb_c_txts
                nb_dv = enc_d(nb_d_txts)
                nb_qv = enc_q(nb_q_txts)
                if lb_c_txts:
                    _ = enc_d(lb_c_txts)
                wall = max(time.perf_counter() - t0, 1e-6)
                ev = evaluate_retrieval_rankings(nb_qids, nb_qv, nb_dids, nb_dv, nb_qrels)
                ndcg = float(ev.get("ndcg@10", 0.0) or 0.0)
                est_tokens = max(1, sum(len(x) for x in all_d_txts) // 4)
                _, refusal = guard.check()
                if refusal is not None:
                    guard_tripped = True
                w1_body: dict[str, Any] = {
                    "status": "ok",
                    "ndcg_at_10": round(ndcg, 4),
                    "n_docs": len(all_d_txts),
                    "n_gold_docs_seeded": len(gold_dids),
                    "max_length": eff_max_len,
                    "wall_sec": round(wall, 4),
                    "docs_per_sec": round(len(all_d_txts) / wall, 2),
                    "tok_per_sec": round(est_tokens / wall, 2),
                }
                if pkg_name in ("fast-bge-small", "fast-embeddinggemma-2"):
                    w1_body["encode_mode"] = eff_encode_mode
                    if ane_avail_flag is not None:
                        w1_body["ane_available"] = ane_avail_flag
                    if ane_fallback_reason is not None:
                        w1_body["ane_fallback_reason"] = ane_fallback_reason
                    if is_cpu_amx_arm:
                        w1_body["cpu_amx"] = True
                        w1_body["gpu_ram_gb"] = 0.0
                return _finish(w1_body)
            finally:
                _safe_close(close_obj)

    if kind == "shared_prefix_etl":
        manifest, _ = load_showcase_etl_manifest(task.get("etl_manifest_path"))
        items = resolve_showcase_etl_items(
            manifest,
            cache_dir=task.get("cache_dir"),
            max_items=int(task.get("max_items") or 128),
        )
        schema = manifest["shared_json_schema"]
        schema_str = json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
        sys_prompt = f"{manifest['shared_system_prompt']}\n\nJSON Schema:\n{schema_str}"
        prompts = [f"Document ID: {it['id']}\n\n{it['text']}" for it in items]
        src_texts = [it["text"] for it in items]
        bsz = int(task.get("batch_size") or 32)
        max_tokens = int(task.get("max_tokens") or manifest.get("default_max_tokens") or 768)
        ignore_eos = bool(task.get("ignore_eos", False))
        length_sorted = bool(task.get("length_sorted", False))

        with wired_limit():
            _maybe_dvfs_prewarm_worker()
            guard.arm()
            t0 = time.perf_counter()
            if pkg_name.startswith("public-"):
                from _outcome_public_backends import build_public_llm_adapter

                ad = build_public_llm_adapter(
                    pkg_name,
                    batch_size=bsz,
                    host_mem_gb=float(probe_host_metadata_no_mlx().get("mem_gb") or 24.0),
                    length_sorted=length_sorted,
                )
                try:
                    texts, reasons, ids_list, stats = ad.generate_fn(
                        prompts,
                        system_prompt=sys_prompt,
                        max_tokens=max_tokens,
                        batch_size=bsz,
                        length_sorted=length_sorted,
                        ignore_eos=ignore_eos,
                    )
                finally:
                    ad.close()
                tok_counts = [len(x) for x in ids_list]
                ignore_eos_applied = bool(stats.get("ignore_eos_applied", False))
            else:
                # Native fast-* LLM engine with shared prefix + schema grammar (in free_decode)
                texts, reasons, tok_counts, ignore_eos_applied = _run_fast_llm_etl(
                    pkg_name=pkg_name,
                    prompts=prompts,
                    system_prompt=sys_prompt,
                    schema=None if ignore_eos else schema,
                    batch_size=bsz,
                    max_tokens=max_tokens,
                    ignore_eos=ignore_eos,
                )
            wall = max(time.perf_counter() - t0, 1e-6)
            _, refusal = guard.check()
            if refusal is not None:
                guard_tripped = True
            scored = score_etl_outputs(
                texts,
                src_texts,
                schema,
                wall_sec=wall,
                token_counts=tok_counts,
                finish_reasons=reasons,
                max_tokens=max_tokens,
            )
            matched_status = (
                "free_decode"
                if not ignore_eos
                else ("ok" if ignore_eos_applied else "unsupported_native_ignore_eos")
            )
            return _finish(
                {
                    "status": "ok",
                    "ignore_eos_applied": bool(ignore_eos_applied),
                    "matched_length_status": matched_status,
                    **scored,
                }
            )

    if kind == "mixed_pdf_ocr":
        manifest, _ = load_showcase_mixed_pdf_manifest(task.get("mixed_pdf_manifest_path"))
        cdir = resolve_cache_dir(task.get("cache_dir"))
        olm_entries = list(manifest["olmocr_bench_items"])
        gov_entries = list(manifest["us_gov_ocr_items"])
        if task.get("smoke"):
            olm_entries = [x for x in olm_entries if x["expected_route"] == "native_text"][:2] + [
                x for x in olm_entries if x["expected_route"] == "ocr"
            ][:2]
            gov_entries = gov_entries[:2]

        all_entries = olm_entries + gov_entries
        native_pages = sum(1 for e in all_entries if e.get("expected_route") == "native_text")
        ocr_pages = sum(1 for e in all_entries if e.get("expected_route") == "ocr")
        outputs_by_id: dict[str, str] = {}
        eff_render_dpi: int | None = (
            None
            if pkg_name == "public-pypdfium2"
            else max(72, int(task.get("render_dpi") or DEFAULT_OCR_RENDER_DPI))
        )
        resolved_model_id: str = pkg_name

        ocr_wl_ctx = nullcontext(None) if pkg_name == "public-pypdfium2" else wired_limit()
        with ocr_wl_ctx:
            if pkg_name != "public-pypdfium2":
                _maybe_dvfs_prewarm_worker()
            guard.arm()
            t0 = time.perf_counter()
            if pkg_name == "fast-ocr":
                from fast_ocr.pipeline import FastOCR

                use_native = bool(task.get("native_text_bypass", True))
                ocr_backend = str(task.get("ocr_backend") or ("auto" if use_native else "ovis"))
                ocr = FastOCR(backend=ocr_backend)
                try:
                    try:
                        pdf_params = inspect.signature(ocr.ocr_pdf).parameters
                        supports_dpi_kw = "dpi" in pdf_params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in pdf_params.values()
                        )
                    except (TypeError, ValueError):
                        supports_dpi_kw = False
                    for e in all_entries:
                        fp = cdir / e["cache_rel_path"]
                        if fp.suffix.lower() == ".pdf":
                            pdf_kw: dict[str, Any] = {
                                "page_indices": [int(e.get("page_index") or 0)],
                                "use_native_text": use_native,
                            }
                            if supports_dpi_kw and eff_render_dpi is not None:
                                pdf_kw["dpi"] = eff_render_dpi
                            pages_out = ocr.ocr_pdf(str(fp), **pdf_kw)
                            first_pg = pages_out[0] if isinstance(pages_out, list) and pages_out else pages_out
                            outputs_by_id[e["id"]] = str(getattr(first_pg, "markdown", None) or getattr(first_pg, "text", "") or "")
                        else:
                            res = ocr.ocr_image(str(fp))
                            outputs_by_id[e["id"]] = str(getattr(res, "markdown", None) or getattr(res, "text", "") or "")
                    resolved_model_id = _resolve_fast_ocr_model_id(ocr)
                finally:
                    _safe_close(ocr)
            else:
                from PIL import Image
                from _outcome_public_backends import build_public_cat5_adapter

                ad = build_public_cat5_adapter(pkg_name)
                resolved_model_id = str(getattr(ad, "model_id", None) or getattr(ad, "default_label", pkg_name))
                pdf_scale = float(eff_render_dpi or DEFAULT_OCR_RENDER_DPI) / 72.0
                try:
                    for e in all_entries:
                        fp = cdir / e["cache_rel_path"]
                        if fp.suffix.lower() == ".pdf" and ad.ocr_pdf_page_fn is not None:
                            tx, _, _ = ad.ocr_pdf_page_fn(fp, page_index=int(e.get("page_index") or 0))
                        else:
                            if fp.suffix.lower() == ".pdf":
                                import pypdfium2 as pdfium

                                doc = pdfium.PdfDocument(str(fp))
                                try:
                                    pg = doc[int(e.get("page_index") or 0)]
                                    img = pg.render(scale=pdf_scale).to_pil()
                                    pg.close()
                                finally:
                                    doc.close()
                            else:
                                img = Image.open(fp).convert("RGB")
                            tx, _, _ = ad.ocr_image_fn(img)
                        outputs_by_id[e["id"]] = str(tx or "")
                finally:
                    ad.close()
            wall = max(time.perf_counter() - t0, 1e-6)
            _, refusal = guard.check()
            if refusal is not None:
                guard_tripped = True

        # Evaluate full olmOCR unit tests (all 42/42 pinned PDFs) + real us_gov_ocr TEDS/NED
        lock, _ = load_lockfile()
        olm_score = 0.0
        olm_matched = 0
        try:
            olm_pack = load_olmocr_bench(
                tier="tier1",
                max_pages=10000,
                download_pdfs=False,
                lock=lock,
                cache_dir=cdir,
                local_files_only=True,
            )
        except FileNotFoundError:
            olm_pack = []
        olm_by_sid = {str(x["id"]): x for x in olm_pack}
        matched_items = [olm_by_sid[e["source_id"]] for e in olm_entries if e["source_id"] in olm_by_sid]
        matched_preds = [outputs_by_id[e["id"]] for e in olm_entries if e["source_id"] in olm_by_sid]
        olm_matched = len(matched_items)
        if matched_items:
            ev_olm = evaluate_olmocr_bench(matched_items, matched_preds)
            olm_score = float(ev_olm.get("overall_macro", ev_olm.get("overall_no_hf", 0.0)) or 0.0)

        gov_teds = 0.0
        gov_ned = 0.0
        gov_overall = 0.0
        gov_matched = 0
        try:
            gov_pack = load_us_gov_ocr(cache_dir=cdir)
        except FileNotFoundError:
            gov_pack = []
        gov_by_sid = {str(x["id"]): x for x in gov_pack}
        g_items = [gov_by_sid[e["source_id"]] for e in gov_entries if e["source_id"] in gov_by_sid]
        g_preds = [outputs_by_id[e["id"]] for e in gov_entries if e["source_id"] in gov_by_sid]
        gov_matched = len(g_items)
        if g_items:
            ev_gov = evaluate_us_gov_ocr(g_items, g_preds)
            gov_teds = float(ev_gov.get("table_teds", 0.0) or 0.0)
            gov_ned = float(ev_gov.get("text_edit_distance", 0.0) or 0.0)
            gov_overall = float(ev_gov.get("us_gov_overall", 0.0) or 0.0)

        combined_q = round(0.5 * olm_score + 0.5 * gov_overall, 4)
        return _finish(
            {
                "status": "ok",
                "model_id": resolved_model_id,
                "render_dpi": eff_render_dpi,
                "n_pages": len(all_entries),
                "native_route_pages": native_pages,
                "ocr_route_pages": ocr_pages,
                "olmocr_matched_pages": olm_matched,
                "us_gov_matched_pages": gov_matched,
                "wall_sec": round(wall, 4),
                "pages_per_sec": round(len(all_entries) / wall, 2),
                "olmocr_score": round(olm_score, 4),
                "us_gov_teds": round(gov_teds, 4),
                "us_gov_ned": round(gov_ned, 4),
                "us_gov_overall": round(gov_overall, 4),
                "combined_quality": combined_q,
            }
        )

    if kind == "capacity_cliff_point":
        bsz = int(task.get("batch_size") or 1)
        ctx_len = int(task.get("context_len") or 512)
        max_tokens = int(task.get("max_tokens") or 32)
        pplx_mlx_path = task.get("pplx_mlx_path")
        synth_doc = (" ".join(f"token{i % 256}" for i in range(max(16, ctx_len))))[: ctx_len * 5]
        prompts = [f"[Item {i}] Summarize key identifiers:\n{synth_doc}" for i in range(bsz)]

        with wired_limit():
            _maybe_dvfs_prewarm_worker()
            guard.arm()
            t0 = time.perf_counter()
            if pkg_name in ("fast-pplx", "public-pplx"):
                if pkg_name == "fast-pplx":
                    from fast_pplx.engine import FastPplx

                    eng = FastPplx(home=resolve_package_home("fast-pplx"), mode="hetero2", local_files_only=True)
                    try:
                        _ = eng.encode_documents(prompts, mode="hetero2", output_dtype="float32", normalize=True)
                    finally:
                        _safe_close(eng)
                else:
                    from _outcome_public_backends import build_public_cat1_adapter

                    ad = build_public_cat1_adapter("public-pplx", tier="tier1", pplx_mlx_path=pplx_mlx_path)
                    try:
                        _ = ad.enc_d(prompts)
                    finally:
                        _safe_close(ad)
                tot_toks = bsz * ctx_len
            elif pkg_name.startswith("public-"):
                from _outcome_public_backends import build_public_llm_adapter

                ad = build_public_llm_adapter(
                    pkg_name,
                    batch_size=bsz,
                    host_mem_gb=float(probe_host_metadata_no_mlx().get("mem_gb") or 24.0),
                )
                try:
                    _, _, ids_l, _ = ad.generate_fn(prompts, max_tokens=max_tokens, batch_size=bsz)
                finally:
                    ad.close()
                tot_toks = sum(len(x) for x in ids_l)
            else:
                _, _, tok_c, _ = _run_fast_llm_etl(
                    pkg_name=pkg_name,
                    prompts=prompts,
                    system_prompt="Be concise.",
                    schema=None,
                    batch_size=bsz,
                    max_tokens=max_tokens,
                    ignore_eos=False,
                )
                tot_toks = sum(tok_c)
            wall = max(time.perf_counter() - t0, 1e-6)
            _, refusal = guard.check()
            if refusal is not None:
                guard_tripped = True
            return _finish(
                {
                    "status": "ok",
                    "wall_sec": round(wall, 4),
                    "tok_per_sec": round(tot_toks / wall, 2),
                }
            )

    if kind == "interactive_multiturn":
        arm_name = str(task.get("arm") or "arm_6a_prefix_disk_resume")
        is_smoke = bool(task.get("smoke", False))
        prompt_pack = _build_interactive_multiturn_prompts(smoke=is_smoke)
        shared_sys = str(prompt_pack["shared_context"])
        home = resolve_package_home(pkg_name)

        def _load_w6_engine(*, prefix_disk_dir: Path | None = None, disable_mtp: bool = False) -> Any:
            if pkg_name == "fast-gemma4":
                from fast_gemma4.engine import FastGemma4Engine

                kw: dict[str, Any] = {
                    "home": home,
                    "default_mode": "gpu",
                    "local_files_only": True,
                    "warmup": True,
                }
                if prefix_disk_dir is not None:
                    kw.update(
                        {
                            "prefix_cache_mb": 512,
                            "prefix_disk_dir": str(prefix_disk_dir),
                            "prefix_disk_budget_mb": 1024,
                            "prefix_disk_min_tokens": 1024,
                            "prefix_disk_admission_min_hits": 2,
                            "prefix_disk_pin_sessions": True,
                        }
                    )
                if disable_mtp:
                    kw["mtp_drafter"] = False
                return FastGemma4Engine(**_filter_supported_kwargs(FastGemma4Engine.__init__, kw))
            if pkg_name == "fast-qwen3":
                from fast_qwen3.engine import FastQwen3Engine

                kw = {
                    "home": home,
                    "default_mode": "auto",
                    "default_enable_thinking": False,
                    "local_files_only": True,
                    "warmup": True,
                }
                if prefix_disk_dir is not None:
                    kw.update(
                        {
                            "prefix_cache_mb": 512,
                            "prefix_disk_dir": str(prefix_disk_dir),
                            "prefix_disk_budget_mb": 1024,
                            "prefix_disk_min_tokens": 1024,
                            "prefix_disk_admission_min_hits": 2,
                            "prefix_disk_pin_sessions": True,
                        }
                    )
                if disable_mtp:
                    kw["mtp_drafter"] = False
                return FastQwen3Engine(**_filter_supported_kwargs(FastQwen3Engine.__init__, kw))
            raise ValueError(f"Unsupported package for interactive_multiturn: {pkg_name!r}")

        def _clear_l1_ram(eng_obj: Any) -> None:
            pt = getattr(eng_obj, "prefix_tree", None)
            if pt is not None and callable(getattr(pt, "clear", None)):
                pt.clear()
            pc = getattr(eng_obj, "_prefix_cache", None)
            if isinstance(pc, dict):
                pc.clear()

        def _clear_l2_disk(eng_obj: Any) -> None:
            pds = getattr(eng_obj, "prefix_disk_store", None)
            if pds is not None and callable(getattr(pds, "clear", None)):
                pds.clear()

        def _clear_session_drafters(eng_obj: Any) -> None:
            clear_fn = getattr(eng_obj, "clear_session_drafters", None)
            if callable(clear_fn):
                clear_fn()

        def _flush_l1_to_disk(eng_obj: Any) -> int:
            pt = getattr(eng_obj, "prefix_tree", None)
            flush_fn = getattr(pt, "flush_to_disk", None) if pt is not None else None
            return int(flush_fn()) if callable(flush_fn) else 0

        def _read_disk_hits(eng_obj: Any) -> int:
            pds = getattr(eng_obj, "prefix_disk_store", None)
            if pds is None:
                return 0
            stats_fn = getattr(pds, "stats", None)
            if callable(stats_fn):
                st = stats_fn()
                if isinstance(st, Mapping) and "disk_hits" in st:
                    return int(st["disk_hits"] or 0)
            return int(getattr(pds, "disk_hits", 0) or 0)

        def _sanitize_prefix_disk_stats(raw_stats: Any) -> dict[str, Any]:
            if not isinstance(raw_stats, Mapping):
                return {}
            return {
                str(k): v
                for k, v in raw_stats.items()
                if str(k) != "root_dir"
            }

        def _prewarm_w6_metal_shaders(eng_obj: Any) -> None:
            """Compile BOTH vanilla & speculative verify Metal shaders on a representative long prefix (Row 177)."""
            warm_p = str(prompt_pack["shader_warmup_prompt"])
            _ = eng_obj.generate(
                warm_p,
                **_filter_supported_kwargs(
                    eng_obj.generate,
                    {
                        "system_prompt": shared_sys,
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "speculative": False,
                    },
                ),
            )
            _ = eng_obj.generate(
                warm_p,
                **_filter_supported_kwargs(
                    eng_obj.generate,
                    {
                        "system_prompt": shared_sys,
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "speculative": True,
                        "session_id": "showcase_w6_shader_warmup",
                    },
                ),
            )
            _clear_session_drafters(eng_obj)
            _clear_l1_ram(eng_obj)
            _clear_l2_disk(eng_obj)

        def _hash_token_ids(tok_ids: Sequence[int]) -> str:
            h = hashlib.sha256()
            h.update(",".join(str(int(t)) for t in tok_ids).encode("ascii"))
            return h.hexdigest()

        with wired_limit():
            _maybe_dvfs_prewarm_worker()
            guard.arm()
            if arm_name == "arm_6a_prefix_disk_resume":
                disk_dir = Path(tempfile.mkdtemp(prefix="showcase_w6_pfxd_"))
                eng = _load_w6_engine(prefix_disk_dir=disk_dir, disable_mtp=True)
                try:
                    # Pre-compile long-prefix & decode Metal shaders BEFORE timed leg 0 (Dead-End Row 177)
                    _prewarm_w6_metal_shaders(eng)

                    # 1. Cold prefill TTFT (empty L1 + empty L2 SSD) using Turn-1 seed user prompt
                    t_c0 = time.perf_counter()
                    _ = eng.generate(
                        prompt_pack["turn_seed_prompt"],
                        **_filter_supported_kwargs(
                            eng.generate,
                            {
                                "system_prompt": shared_sys,
                                "max_tokens": 1,
                                "temperature": 0.0,
                                "speculative": False,
                            },
                        ),
                    )
                    cold_ttft_ms = max(1e-3, (time.perf_counter() - t_c0) * 1000.0)

                    # 2. Spill L1 prefix -> L2 PrefixDiskStore (LoomKV) and evict L1 RAM
                    flushed_segs = _flush_l1_to_disk(eng)
                    _clear_l1_ram(eng)
                    disk_hits_before = _read_disk_hits(eng)

                    # 3. Warm L2 SSD resume TTFT using DISTINCT Turn-2 prompt sharing `shared_sys`
                    t_w0 = time.perf_counter()
                    _ = eng.generate(
                        prompt_pack["turn_resume_prompt"],
                        **_filter_supported_kwargs(
                            eng.generate,
                            {
                                "system_prompt": shared_sys,
                                "max_tokens": 1,
                                "temperature": 0.0,
                                "speculative": False,
                            },
                        ),
                    )
                    warm_ttft_ms = max(1e-3, (time.perf_counter() - t_w0) * 1000.0)
                    disk_hits_after = _read_disk_hits(eng)
                    disk_hits_delta = max(0, disk_hits_after - disk_hits_before)

                    # 4. Exact token-ID parity (0 drift): cold prefill vs warm L2 SSD resume
                    _clear_l1_ram(eng)
                    _clear_l2_disk(eng)
                    parity_max = int(prompt_pack["parity_max_tokens"])
                    cold_item = eng.generate(
                        prompt_pack["parity_prompt"],
                        **_filter_supported_kwargs(
                            eng.generate,
                            {
                                "system_prompt": shared_sys,
                                "max_tokens": parity_max,
                                "temperature": 0.0,
                                "speculative": False,
                            },
                        ),
                    )
                    parity_flushed = _flush_l1_to_disk(eng)
                    _clear_l1_ram(eng)
                    parity_hits_before = _read_disk_hits(eng)
                    warm_item = eng.generate(
                        prompt_pack["parity_prompt"],
                        **_filter_supported_kwargs(
                            eng.generate,
                            {
                                "system_prompt": shared_sys,
                                "max_tokens": parity_max,
                                "temperature": 0.0,
                                "speculative": False,
                            },
                        ),
                    )
                    parity_hits_delta = max(0, _read_disk_hits(eng) - parity_hits_before)
                    cold_ids = [int(t) for t in (getattr(cold_item, "token_ids", ()) or ())]
                    warm_ids = [int(t) for t in (getattr(warm_item, "token_ids", ()) or ())]
                    min_len = min(len(cold_ids), len(warm_ids))
                    drift_cnt = sum(1 for a, b in zip(cold_ids[:min_len], warm_ids[:min_len]) if a != b) + abs(
                        len(cold_ids) - len(warm_ids)
                    )
                    cold_sha = _hash_token_ids(cold_ids)
                    warm_sha = _hash_token_ids(warm_ids)
                    exact_parity = bool(cold_ids == warm_ids and len(cold_ids) > 0)
                    disk_resume_verified = bool(
                        flushed_segs >= 1 and disk_hits_delta >= 1 and parity_flushed >= 1 and parity_hits_delta >= 1
                    )
                    arm_status = "ok" if disk_resume_verified else "failed"

                    pds = getattr(eng, "prefix_disk_store", None)
                    pds_stats = pds.stats() if (pds is not None and callable(getattr(pds, "stats", None))) else {}
                    _, refusal = guard.check()
                    if refusal is not None:
                        guard_tripped = True
                    body_6a: dict[str, Any] = {
                        "status": arm_status,
                        "arm": arm_name,
                        "cold_ttft_ms": round(cold_ttft_ms, 3),
                        "warm_disk_resume_ttft_ms": round(warm_ttft_ms, 3),
                        "ttft_speedup_x": round(cold_ttft_ms / warm_ttft_ms, 3),
                        "flushed_disk_segments": int(flushed_segs),
                        "disk_hits_delta": int(disk_hits_delta),
                        "parity_disk_hits_delta": int(parity_hits_delta),
                        "disk_resume_verified": disk_resume_verified,
                        "parity_tokens": len(cold_ids),
                        "token_drift_count": int(drift_cnt),
                        "exact_token_id_parity": exact_parity,
                        "parity_pass": bool(exact_parity and disk_resume_verified),
                        "cold_sha256": cold_sha,
                        "warm_sha256": warm_sha,
                        "prefix_disk_stats": _sanitize_prefix_disk_stats(pds_stats),
                    }
                    if not disk_resume_verified:
                        body_6a["error"] = (
                            f"L2 PrefixDiskStore hit verification failed "
                            f"(flushed={flushed_segs}, disk_hits_delta={disk_hits_delta}, "
                            f"parity_flushed={parity_flushed}, parity_hits_delta={parity_hits_delta})"
                        )
                    return _finish(body_6a)
                finally:
                    _safe_close(eng)
                    shutil.rmtree(disk_dir, ignore_errors=True)

            if arm_name == "arm_6b_session_suffix_b1":
                eng = _load_w6_engine(prefix_disk_dir=None, disable_mtp=True)
                try:
                    # Pre-compile BOTH vanilla & speculative verify Metal shaders BEFORE ABBA timing (Row 177)
                    _prewarm_w6_metal_shaders(eng)
                    turns = list(prompt_pack["code_edit_turns"])
                    max_tok = int(prompt_pack["suffix_turn_max_tokens"])

                    def _run_b1_turns(*, use_session_suffix: bool, leg_idx: int) -> tuple[float, list[int], int]:
                        _clear_session_drafters(eng)
                        _clear_l1_ram(eng)
                        all_toks: list[int] = []
                        tot_comp = 0
                        history_lines: list[str] = []
                        sess_id = f"showcase_w6_session_suffix_leg{leg_idx}"
                        t_start = time.perf_counter()
                        for turn_idx, user_turn in enumerate(turns):
                            turn_prompt = (
                                "\n\n".join(history_lines + [f"User (Turn {turn_idx + 1}): {user_turn}"])
                                if history_lines
                                else user_turn
                            )
                            gen_kw: dict[str, Any] = {
                                "system_prompt": shared_sys,
                                "max_tokens": max_tok,
                                "temperature": 0.0,
                                "speculative": bool(use_session_suffix),
                            }
                            if use_session_suffix:
                                gen_kw["session_id"] = sess_id
                            item = eng.generate(
                                turn_prompt,
                                **_filter_supported_kwargs(eng.generate, gen_kw),
                            )
                            tids = [int(t) for t in (getattr(item, "token_ids", ()) or ())]
                            all_toks.extend(tids)
                            tot_comp += int(getattr(item, "completion_tokens", 0) or len(tids))
                            history_lines.append(f"User (Turn {turn_idx + 1}): {user_turn}")
                            history_lines.append(f"Assistant (Turn {turn_idx + 1}): {getattr(item, 'text', '')}")
                        wall_s = max(1e-6, time.perf_counter() - t_start)
                        return wall_s, all_toks, tot_comp

                    # Paired ABBA schedule cancels DVFS/thermal drift with zero stale drafter carryover
                    abba_schedule: tuple[tuple[str, bool], ...] = (
                        ("vanilla", False),
                        ("session_suffix", True),
                        ("session_suffix", True),
                        ("vanilla", False),
                    )
                    van_walls: list[float] = []
                    suf_walls: list[float] = []
                    van_id_runs: list[list[int]] = []
                    suf_id_runs: list[list[int]] = []
                    van_comps: list[int] = []
                    suf_comps: list[int] = []
                    abba_walls_sec: list[dict[str, Any]] = []
                    for leg_idx, (leg_label, use_suf) in enumerate(abba_schedule):
                        w_s, tids, comp_n = _run_b1_turns(use_session_suffix=use_suf, leg_idx=leg_idx)
                        abba_walls_sec.append({"leg": leg_idx, "mode": leg_label, "wall_sec": round(w_s, 4)})
                        if use_suf:
                            suf_walls.append(w_s)
                            suf_id_runs.append(tids)
                            suf_comps.append(comp_n)
                        else:
                            van_walls.append(w_s)
                            van_id_runs.append(tids)
                            van_comps.append(comp_n)

                    van_wall = float(sum(van_walls) / max(1, len(van_walls)))
                    suf_wall = float(sum(suf_walls) / max(1, len(suf_walls)))
                    van_comp = int(van_comps[0]) if van_comps else 0
                    suf_comp = int(suf_comps[0]) if suf_comps else 0
                    van_ids = van_id_runs[0] if van_id_runs else []
                    suf_ids = suf_id_runs[0] if suf_id_runs else []
                    van_tps = round(float(van_comp) / van_wall, 2)
                    suf_tps = round(float(suf_comp) / suf_wall, 2)
                    van_sha = _hash_token_ids(van_ids)
                    suf_sha = _hash_token_ids(suf_ids)
                    all_legs_match = bool(
                        len(van_ids) > 0
                        and all(r == van_ids for r in van_id_runs)
                        and all(r == van_ids for r in suf_id_runs)
                    )
                    exact_sha_parity = bool(van_sha == suf_sha and len(van_ids) > 0 and all_legs_match)
                    exact_id_parity = bool(van_ids == suf_ids and len(van_ids) > 0 and all_legs_match)
                    _, refusal = guard.check()
                    if refusal is not None:
                        guard_tripped = True
                    return _finish(
                        {
                            "status": "ok",
                            "arm": arm_name,
                            "schedule": "ABBA",
                            "n_turns": len(turns),
                            "completion_tokens": int(suf_comp),
                            "vanilla_wall_sec": round(van_wall, 4),
                            "session_suffix_wall_sec": round(suf_wall, 4),
                            "abba_walls_sec": abba_walls_sec,
                            "vanilla_tok_per_sec": van_tps,
                            "session_suffix_tok_per_sec": suf_tps,
                            "speedup_x": round(suf_tps / max(van_tps, 1e-6), 3),
                            "vanilla_sha256": van_sha,
                            "session_suffix_sha256": suf_sha,
                            "exact_sha256_parity": exact_sha_parity,
                            "exact_token_id_parity": exact_id_parity,
                            "parity_pass": bool(exact_sha_parity and exact_id_parity),
                        }
                    )
                finally:
                    _safe_close(eng)

            raise ValueError(f"Unknown interactive_multiturn arm: {arm_name!r}")

    raise ValueError(f"Unknown showcase worker task kind: {kind!r}")


def _run_fast_llm_etl(
    *,
    pkg_name: str,
    prompts: Sequence[str],
    system_prompt: str,
    schema: Mapping[str, Any] | None,
    batch_size: int,
    max_tokens: int,
    ignore_eos: bool,
) -> tuple[list[str], list[str], list[int], bool]:
    """Run one native ``fast-*`` LLM engine across prompts with shared prefix & optional schema."""
    home = resolve_package_home(pkg_name)
    if pkg_name == "fast-gemma4":
        from fast_gemma4.engine import FastGemma4Engine

        eng: Any = FastGemma4Engine(home=home, local_files_only=True, warmup=True)
    elif pkg_name == "fast-qwen3":
        from fast_qwen3.engine import FastQwen3Engine

        eng = FastQwen3Engine(home=home, default_enable_thinking=False, local_files_only=True, warmup=True)
    elif pkg_name == "fast-gpt-oss":
        from fast_gpt_oss.engine import FastGptOssEngine

        eng = FastGptOssEngine(home=home, local_files_only=True, warmup=True)
    elif pkg_name == "fast-qwen4":
        from fast_qwen4.engine import FastQwen4Engine

        eng = FastQwen4Engine(home=home, local_files_only=True, profile="batch" if batch_size > 1 else "interactive")
    else:
        raise ValueError(f"Unsupported native LLM package for Showcase ETL: {pkg_name!r}")

    # Inspect explicit named parameter (NOT **kwargs swallowing!) to report truthful ignore_eos_applied.
    try:
        gen_params = inspect.signature(eng.generate_batch).parameters
        has_explicit_ignore_eos = (
            "ignore_eos" in gen_params
            and gen_params["ignore_eos"].kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
    except (TypeError, ValueError):
        has_explicit_ignore_eos = False
    ignore_eos_applied = bool(ignore_eos and has_explicit_ignore_eos)

    texts: list[str] = []
    reasons: list[str] = []
    tok_counts: list[int] = []
    try:
        prompt_list = list(prompts)
        if prompt_list:
            kw: dict[str, Any] = {
                "system_prompt": system_prompt,
                "max_tokens": int(max_tokens),
                "temperature": 0.0,
                "batch_size": max(1, int(batch_size)),
            }
            if schema is not None:
                kw["json_schema"] = dict(schema)
            if ignore_eos_applied:
                kw["ignore_eos"] = True
            res = eng.generate_batch(prompt_list, **kw)
            items = getattr(res, "items", res)
            for it in items:
                tx = str(getattr(it, "text", "") or "")
                fr = str(getattr(it, "finish_reason", "stop") or "stop")
                ct = int(getattr(it, "completion_tokens", 0) or len(getattr(it, "token_ids", ()) or ()))
                texts.append(tx)
                reasons.append(fr)
                tok_counts.append(ct)
    finally:
        close_fn = getattr(eng, "close", None)
        if callable(close_fn):
            close_fn()
    return texts, reasons, tok_counts, ignore_eos_applied


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Honest 5-Workload Showcase Suite for fast-silicon")
    p.add_argument(
        "--workloads",
        default="all",
        help="Comma-separated workloads or 'all': bulk_indexing,shared_prefix_etl,mixed_pdf_ocr,capacity_cliff,cpu_hybrid_100k,interactive_multiturn",
    )
    p.add_argument("--packages", default="", help="Optional comma-separated package filter for GPU workloads")
    p.add_argument("--dry-run", action="store_true", help="Validate manifests and emit execution plan on CPU (no GPU/MLX)")
    p.add_argument("--smoke", action="store_true", help="Use reduced smoke sizes for fast verification")
    p.add_argument("--stock-mlx-only", action="store_true", help="Run only stock MLX baseline arms in Workloads 1-4")
    p.add_argument("--refresh-stock-baseline", action="store_true", help="Bypass stock MLX cache and refresh stock baselines")
    p.add_argument("--stock-cache-dir", default=None, help="Optional override directory for local stock MLX cache")
    p.add_argument("--cache-dir", default=None, help="Optional outcome-benchmarks cache directory")
    p.add_argument("--public-python", default=None, help="Optional Python executable for stock MLX baselines")
    p.add_argument("--pplx-mlx-path", default=None, help="Optional local checkout path for pplx-context-mlx")
    p.add_argument("--compare", default="", help="Optional path to saved baseline Showcase JSON for offline comparison")
    p.add_argument(
        "--advisory-gates",
        action="store_true",
        help="Record gate failures as advisory without failing CLI exit code",
    )
    p.add_argument(
        "--cpu-backend",
        default="auto",
        choices=("portable_cpp", "auto", "neon", "avx2", "avx512", "all"),
        help="CPU ISA backend for Workload 5 (cpu_hybrid_100k)",
    )
    p.add_argument("--use-queue", action="store_true", help="Acquire GPU lock via SJF gpu_queue_lock")
    p.add_argument("--gpu-lock-path", default=None, help="Optional explicit GPU validation lock path")
    p.add_argument("--timeout-sec", type=float, default=600.0, help="Per-worker subprocess timeout in seconds")
    p.add_argument(
        "--etl-batch-sizes",
        default="",
        help="Optional comma-separated batch sizes for Workload 2 (shared_prefix_etl), e.g. '32' or '32,64'",
    )
    p.add_argument("--output", "--json-out", dest="output", default="", help="Optional JSON report output path")
    p.add_argument("--markdown-out", default="", help="Optional Markdown summary output path")
    p.add_argument("--svg-out", default="", help="Optional Showcase Pareto SVG output path")
    # Internal isolated worker flags (used by run_isolated_json_worker)
    p.add_argument("--_worker-task", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-out-file", default="", help=argparse.SUPPRESS)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if args._worker_task:
        task = json.loads(args._worker_task)
        try:
            payload = _execute_isolated_worker_task(task)
        except Exception as exc:
            payload = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            if args.worker_out_file:
                write_worker_json(payload, worker_out_file=args.worker_out_file)
            print(f"[showcase-worker] failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        if args.worker_out_file:
            write_worker_json(payload, worker_out_file=args.worker_out_file)
        else:
            print(json.dumps(payload, sort_keys=True))
        return 0

    pkgs = [x.strip() for x in str(args.packages or "").split(",") if x.strip()] or None
    etl_bsz = (
        [int(x.strip()) for x in str(args.etl_batch_sizes or "").split(",") if x.strip()] or None
    )
    report = run_showcase(
        workloads=args.workloads,
        packages=pkgs,
        dry_run=bool(args.dry_run),
        smoke=bool(args.smoke),
        stock_mlx_only=bool(args.stock_mlx_only),
        refresh_stock_baseline=bool(args.refresh_stock_baseline),
        stock_cache_dir=args.stock_cache_dir,
        cache_dir=args.cache_dir,
        public_python=args.public_python,
        pplx_mlx_path=args.pplx_mlx_path,
        compare_path=args.compare or None,
        advisory_gates=bool(args.advisory_gates),
        cpu_backend=str(args.cpu_backend),
        use_queue=bool(args.use_queue),
        gpu_lock_path=args.gpu_lock_path,
        timeout_sec=float(args.timeout_sec),
        etl_batch_sizes=etl_bsz,
    )
    if args.output:
        op = Path(args.output).expanduser()
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out:
        mp = Path(args.markdown_out).expanduser()
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(render_showcase_markdown(report) + "\n", encoding="utf-8")
    if args.svg_out:
        sp = Path(args.svg_out).expanduser()
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(render_showcase_pareto_svg(report), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    gate_summary = report.get("gate_summary") or {}
    if (not args.dry_run) and (not gate_summary.get("passed", True)) and (not args.advisory_gates):
        return 1
    return 0


__all__ = [
    "BULK_INDEXING_PAIRS",
    "CAPACITY_CLIFF_PAIRS",
    "CAPACITY_CLIFF_STATUSES",
    "DEFAULT_BGE_MAX_LENGTH",
    "DEFAULT_CLIFF_BATCH_LADDER",
    "DEFAULT_CLIFF_CONTEXT_LADDER",
    "DEFAULT_EMB2_MAX_LENGTH",
    "DEFAULT_ETL_BATCH_SIZES",
    "DEFAULT_ETL_CONFIG_PATH",
    "DEFAULT_LONGEMBED_CONTEXT_LENGTHS",
    "DEFAULT_LONGEMBED_CORPUS_CAP",
    "DEFAULT_LONGEMBED_DOC_POOLING",
    "DEFAULT_LONGEMBED_WINDOW_OVERLAP",
    "DEFAULT_LONGEMBED_WINDOW_TOKENS",
    "DEFAULT_MIXED_PDF_CONFIG_PATH",
    "DEFAULT_OCR_RENDER_DPI",
    "ETL_LLM_PAIRS",
    "INTERACTIVE_MULTITURN_PACKAGES",
    "SCHEMA_VERSION",
    "SMOKE_LONGEMBED_CORPUS_CAP",
    "WORKLOAD_NAMES",
    "build_longembed_per_length_specs",
    "build_showcase_stock_cache_key",
    "classify_capacity_cliff_status",
    "compare_showcase_reports",
    "compute_attribution_ladder",
    "evaluate_showcase_gates",
    "evaluate_windowed_maxsim_rankings",
    "fold_showcase_manifest_sha",
    "load_longembed_per_length",
    "load_showcase_etl_manifest",
    "load_showcase_mixed_pdf_manifest",
    "main",
    "parse_workloads_arg",
    "probe_host_metadata_no_mlx",
    "probe_public_python_telemetry",
    "render_showcase_markdown",
    "render_showcase_pareto_svg",
    "resolve_showcase_etl_items",
    "run_bulk_indexing_workload",
    "run_capacity_cliff_workload",
    "run_cpu_hybrid_100k_workload",
    "run_interactive_multiturn_workload",
    "run_mixed_pdf_ocr_workload",
    "run_shared_prefix_etl_workload",
    "run_showcase",
    "score_etl_outputs",
    "select_capped_longembed_corpus",
    "summarize_capacity_ladder",
]


if __name__ == "__main__":
    raise SystemExit(main())
