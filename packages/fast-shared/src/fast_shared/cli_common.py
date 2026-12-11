"""Shared CLI parser builders and command runners for `embed`, `parquet`, and `serve`."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import importlib
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np

from .embeddings import accepts_kwarg, truncate_and_normalize
from .parquet_pipeline import embed_parquet
from .server import EmbeddingHTTPServer


def add_embed_arguments(
    parser: argparse.ArgumentParser,
    *,
    mode_choices: Sequence[str],
    default_mode: str,
    allow_doc_prefix: bool = False,
    allow_dimensions: bool = False,
) -> None:
    parser.add_argument("texts", nargs="*")
    parser.add_argument("--stdin", action="store_true")
    parser.add_argument("--query", action="store_true")
    parser.add_argument("--query-prefix", action="store_true")
    parser.add_argument(
        "--header-col",
        default=None,
        help="Optional input Parquet column containing per-document header/title text prepended to each row or chunk",
    )
    parser.add_argument(
        "--header-text",
        default=None,
        help="Optional static document header/title text prepended to each row or chunk",
    )
    if allow_doc_prefix:
        parser.add_argument("--document-prefix", action="store_true")
        parser.add_argument("--prefix", default=None)
        parser.add_argument("--prompt-name", default=None)
    if allow_dimensions:
        parser.add_argument(
            "--dimensions",
            type=int,
            default=None,
            help="Matryoshka output embedding dimensions (e.g. 128, 256, 512, 768)",
        )
    parser.add_argument("--mode", choices=tuple(mode_choices), default=default_mode)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--json", action="store_true")


def add_parquet_arguments(
    parser: argparse.ArgumentParser,
    *,
    mode_choices: Sequence[str],
    default_mode: str,
    default_max_body_tokens: int | None = None,
    allow_doc_prefix: bool = False,
    allow_dimensions: bool = False,
) -> None:
    parser.add_argument("--input", required=True, help="Parquet file, directory of .parquet files, or glob")
    parser.add_argument("--output", required=True, help="Output .parquet file or shard directory")
    parser.add_argument("--text-col", default=None)
    parser.add_argument("--keep-cols", nargs="+", default=None)
    parser.add_argument("--drop-text-col", action="store_true")
    parser.add_argument("--mode", choices=tuple(mode_choices), default=default_mode)
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    if allow_dimensions:
        parser.add_argument(
            "--dimensions",
            type=int,
            default=None,
            help="Matryoshka output embedding dimensions (e.g. 128, 256, 512, 768)",
        )
    parser.add_argument("--batch-rows", type=int, default=4096, help="Source rows per preparation batch; use a smaller value for long documents")
    parser.add_argument("--encode-batch-rows", type=int, default=4096, help="Maximum chunks per model call, after chunk expansion")
    parser.add_argument("--shard-rows", type=int, default=65536, help="Output rows per stored shard")
    parser.add_argument("--filter-ocr", action="store_true", help="Filter is_ocr==True or len(ocr_pages)>0")
    parser.add_argument("--ocr-pages-only", action="store_true", help="Slice body_text UTF-8 page_offsets to ocr_pages")
    parser.add_argument("--per-ocr-page", action="store_true", help="Emit 1 row (or chunk) per OCR page")
    parser.add_argument("--chunk", action="store_true", help="Split documents into overlapping token windows")
    parser.add_argument("--max-chunk-tokens", type=int, default=512, help="Maximum encoded chunk length, including prompt and special tokens (default: 512)")
    parser.add_argument("--max-body-tokens", type=int, default=default_max_body_tokens, help="Optional extra limit on original body tokens per chunk")
    parser.add_argument("--overlap", "--chunk-overlap", type=int, default=51, help="Overlap in original body tokens; must be smaller than the usable body window")
    parser.add_argument("--max-length", type=int, default=None, help="Token limit for unchunked input; --max-chunk-tokens controls chunked input")
    parser.add_argument("--skip-empty", action="store_true")
    parser.add_argument("--include-chunk-text", action="store_true")
    parser.add_argument("--query-prefix", action="store_true")
    parser.add_argument(
        "--header-col",
        default=None,
        help="Optional input Parquet column containing per-document header/title text prepended to each row or chunk",
    )
    parser.add_argument(
        "--header-text",
        default=None,
        help="Optional static document header/title text prepended to each row or chunk",
    )
    if allow_doc_prefix:
        parser.add_argument("--document-prefix", action="store_true")
        parser.add_argument("--prefix", default=None)
        parser.add_argument("--prompt-name", default=None)
    parser.add_argument("--compression", default="zstd")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=1)


def add_serve_arguments(
    parser: argparse.ArgumentParser,
    *,
    mode_choices: Sequence[str],
    default_mode: str,
    allow_dimensions: bool = False,
) -> None:
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    if allow_dimensions:
        parser.add_argument(
            "--dimensions",
            type=int,
            default=None,
            help="Default Matryoshka output embedding dimensions (e.g. 128, 256, 512, 768)",
        )
    parser.add_argument("--mode", choices=tuple(mode_choices), default=default_mode)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument(
        "--idle-unload-sec",
        type=float,
        default=0.0,
        help=(
            "Auto-evict model weights into a killable subprocess after N idle seconds "
            "(0 disables; >0 enables subprocess isolation and /v1/lifecycle/evict)."
        ),
    )


def run_embed_command(args: argparse.Namespace, make_engine: Callable[[argparse.Namespace], Any]) -> int:
    texts = list(args.texts)
    if args.stdin:
        texts.extend(line.rstrip("\r\n") for line in sys.stdin if line.rstrip("\r\n"))
    if not texts:
        print("No input text provided. Pass text arguments or --stdin.", file=sys.stderr)
        return 2

    eng = make_engine(args)
    kw: dict[str, Any] = {
        "is_query": args.query,
        "add_query_prefix": args.query_prefix,
        "mode": args.mode,
    }
    if hasattr(args, "document_prefix") and args.document_prefix:
        kw["add_document_prefix"] = True
    if getattr(args, "prefix", None) is not None:
        kw["prefix"] = args.prefix
    if getattr(args, "prompt_name", None) is not None:
        kw["prompt_name"] = args.prompt_name
    req_dim = getattr(args, "dimensions", None)
    if req_dim is not None and accepts_kwarg(eng.encode_texts, "dimensions"):
        kw["dimensions"] = req_dim

    t0 = time.perf_counter()
    vecs = eng.encode_texts(texts, **kw)
    dt_ms = (time.perf_counter() - t0) * 1e3
    if vecs.ndim == 1:
        vecs = vecs[None, :]
    if req_dim is not None:
        vecs = truncate_and_normalize(vecs, req_dim)

    if args.json:
        print(
            json.dumps(
                {
                    "count": int(vecs.shape[0]),
                    "dim": int(vecs.shape[1]),
                    "mode": args.mode,
                    "latency_ms": round(dt_ms, 3),
                    "embeddings": vecs.tolist(),
                }
            )
        )
    else:
        for i, row in enumerate(vecs):
            print(f"[{i}] norm={np.linalg.norm(row):.6f} vec[:6]={np.round(row[:6], 5).tolist()}")
        print(f"Encoded {vecs.shape[0]} text(s) in {dt_ms:.2f} ms (mode={args.mode})")
    return 0


def run_parquet_command(args: argparse.Namespace, make_engine: Callable[[argparse.Namespace], Any]) -> int:
    eng = make_engine(args)
    summary = embed_parquet(
        eng,
        args.input,
        args.output,
        text_col=args.text_col,
        keep_cols=args.keep_cols,
        drop_text_col=args.drop_text_col,
        mode=args.mode,
        dtype=args.dtype,
        batch_rows=args.batch_rows,
        encode_batch_rows=args.encode_batch_rows,
        shard_rows=args.shard_rows,
        filter_ocr=args.filter_ocr,
        ocr_pages_only=args.ocr_pages_only,
        per_ocr_page=args.per_ocr_page,
        chunk=args.chunk,
        max_body_tokens=args.max_body_tokens,
        overlap=args.overlap,
        max_length=args.max_length,
        max_chunk_tokens=args.max_chunk_tokens,
        skip_empty=args.skip_empty,
        include_chunk_text=args.include_chunk_text,
        prefix=getattr(args, "prefix", None),
        prompt_name=getattr(args, "prompt_name", None),
        add_query_prefix=args.query_prefix,
        add_document_prefix=bool(getattr(args, "document_prefix", False)),
        header_col=getattr(args, "header_col", None),
        header_text=getattr(args, "header_text", None),
        dimensions=getattr(args, "dimensions", None),
        compression=args.compression,
        resume=args.resume,
        limit=args.limit,
        progress_every=args.progress_every,
    )
    print(
        f"DONE: files={summary.input_files} rows_read={summary.rows_read:,} "
        f"rows_emitted={summary.rows_emitted:,} tokens={summary.total_tokens:,} "
        f"elapsed={summary.elapsed_seconds:.2f}s throughput={summary.tokens_per_sec:,.0f} tok/s "
        f"({summary.rows_per_sec:,.0f} rows/s) -> {summary.output_path}"
    )
    return 0


def _serialize_cli_args_for_worker(args: argparse.Namespace) -> dict[str, Any]:
    """Extract JSON-serializable CLI Namespace fields for subprocess worker reconstruction."""
    out: dict[str, Any] = {}
    for key, val in vars(args).items():
        if key == "func" or callable(val):
            continue
        if isinstance(val, Path):
            out[key] = str(val)
        elif val is None or isinstance(val, (bool, int, float, str)):
            out[key] = val
        elif isinstance(val, (list, tuple)):
            items: list[Any] = []
            ok = True
            for x in val:
                if isinstance(x, Path):
                    items.append(str(x))
                elif x is None or isinstance(x, (bool, int, float, str)):
                    items.append(x)
                else:
                    ok = False
                    break
            if ok:
                out[key] = items
    return out


def _build_engine_from_cli_args(
    *,
    factory_module: str,
    factory_qualname: str,
    args_dict: Mapping[str, Any],
) -> Any:
    """Subprocess worker factory reconstructing ``argparse.Namespace`` and calling ``make_engine``."""
    mod = importlib.import_module(str(factory_module))
    fn: Any = mod
    for attr in str(factory_qualname).split("."):
        fn = getattr(fn, attr)
    return fn(argparse.Namespace(**dict(args_dict)))


def run_serve_command(
    args: argparse.Namespace,
    make_engine: Callable[[argparse.Namespace], Any],
    *,
    label: str,
) -> int:
    idle_unload_raw = getattr(args, "idle_unload_sec", 0.0)
    idle_unload_sec = float(idle_unload_raw) if idle_unload_raw is not None else 0.0
    if not math.isfinite(idle_unload_sec) or idle_unload_sec < 0.0:
        raise ValueError(f"--idle-unload-sec must be finite and >= 0, got {idle_unload_raw!r}")

    mode = getattr(args, "mode", None)
    if idle_unload_sec > 0.0:
        from .idle_evict import SubprocessIdleEngineManager

        mod_name = getattr(make_engine, "__module__", None)
        if mod_name == "__main__":
            main_mod = sys.modules.get("__main__")
            main_spec = getattr(main_mod, "__spec__", None) if main_mod is not None else None
            spec_name = getattr(main_spec, "name", None) if main_spec is not None else None
            if isinstance(spec_name, str) and spec_name and spec_name != "__main__":
                mod_name = spec_name
        qual_name = getattr(make_engine, "__qualname__", None)
        if not mod_name or mod_name == "__main__" or not qual_name or "<locals>" in qual_name:
            raise ValueError(
                f"--idle-unload-sec requires a top-level importable make_engine callable, got {make_engine!r}"
            )
        eng: Any = SubprocessIdleEngineManager(
            "fast_shared.cli_common:_build_engine_from_cli_args",
            factory_kwargs={
                "factory_module": mod_name,
                "factory_qualname": qual_name,
                "args_dict": _serialize_cli_args_for_worker(args),
            },
            idle_unload_sec=idle_unload_sec,
            model_name=label,
            preload=(not bool(getattr(args, "no_warmup", False))),
            use_rolling_in_worker=False,
        )
    else:
        eng = make_engine(args)

    srv = EmbeddingHTTPServer(eng, host=args.host, port=args.port, mode=mode)
    idle_note = f", idle_unload_sec={idle_unload_sec:g}" if idle_unload_sec > 0.0 else ""
    print(
        f"Serving {label} on http://{srv.host}:{srv.port} "
        f"(dim={getattr(eng, 'dim', '?')}, ane={eng.ane_available}, mode={mode or eng.default_mode}{idle_note})",
        flush=True,
    )
    prev_sigterm: Any = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _on_sigterm(_signum: int, _frame: Any) -> None:
            raise KeyboardInterrupt

        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        installed_sigterm = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if installed_sigterm:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
        srv.close()
        close_fn = getattr(eng, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
    return 0


def _load_corpus_input(
    input_path: str,
    *,
    text_col: str | None = None,
    id_col: str | None = None,
    title_col: str | None = None,
) -> tuple[list[str], list[str], list[str | None] | None]:
    """Load documents from `.jsonl`, `.json`, `.txt`, or `.parquet` for CLI index building."""
    from pathlib import Path

    p = Path(input_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Corpus file not found: {p}")

    texts: list[str] = []
    doc_ids: list[str] = []
    titles: list[str | None] = []
    has_title = False
    suffix = p.suffix.lower()

    if suffix == ".parquet":
        import pyarrow.parquet as pq

        tbl = pq.read_table(p)
        cols = set(tbl.column_names)
        t_col = text_col or next((c for c in ("text", "body_text", "content", "document") if c in cols), None)
        if t_col is None:
            raise ValueError(f"Could not find text column in {p} (columns={sorted(cols)}); pass --text-col")
        raw_texts = tbl[t_col].to_pylist()
        raw_ids = tbl[id_col].to_pylist() if (id_col and id_col in cols) else None
        raw_titles = tbl[title_col].to_pylist() if (title_col and title_col in cols) else None
        has_title = raw_titles is not None
        for i, txt in enumerate(raw_texts):
            texts.append("" if txt is None else str(txt))
            doc_ids.append(str(raw_ids[i]) if (raw_ids is not None and raw_ids[i] is not None) else f"doc-{i}")
            titles.append(None if (raw_titles is None or raw_titles[i] is None) else str(raw_titles[i]))
    elif suffix in (".jsonl", ".ndjson", ".json"):
        raw = p.read_text(encoding="utf-8")
        if suffix == ".json":
            rows = json.loads(raw)
            if not isinstance(rows, list):
                raise ValueError(f"JSON corpus {p} must be a list of strings or objects")
        else:
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        for i, row in enumerate(rows):
            if isinstance(row, str):
                texts.append(row)
                doc_ids.append(f"doc-{i}")
                titles.append(None)
            elif isinstance(row, dict):
                t_key = text_col or next((k for k in ("text", "body_text", "content", "document") if k in row), None)
                if t_key is None:
                    raise ValueError(f"Row {i} in {p} missing text field; pass --text-col")
                texts.append("" if row[t_key] is None else str(row[t_key]))
                id_key = id_col or next((k for k in ("id", "doc_id", "docId") if k in row), None)
                doc_ids.append(str(row[id_key]) if (id_key and row.get(id_key) is not None) else f"doc-{i}")
                ttl_key = title_col or ("title" if "title" in row else None)
                if ttl_key and row.get(ttl_key) is not None:
                    has_title = True
                    titles.append(str(row[ttl_key]))
                else:
                    titles.append(None)
            else:
                raise ValueError(f"Unsupported row type {type(row).__name__} in {p}")
    else:
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            s = line.strip()
            if s:
                texts.append(s)
                doc_ids.append(f"doc-{i}")
                titles.append(None)
    return texts, doc_ids, (titles if has_title else None)


def add_index_arguments(
    parser: argparse.ArgumentParser,
    *,
    mode_choices: Sequence[str],
    default_mode: str,
    allow_dimensions: bool = False,
    allow_vector_space: bool = False,
) -> None:
    parser.add_argument("--input", required=True, help="Corpus file (.jsonl, .json, .txt, or .parquet)")
    parser.add_argument("--output", required=True, help="Output .vpack file or IVF directory")
    parser.add_argument("--format", choices=("vpack", "ivf"), default="vpack", help="Index format: .vpack v3 or pure-CPU IVF-FastScan")
    parser.add_argument(
        "--codec",
        choices=("l5_r4", "e8_2b", "pq4d_c16", "gw1b_fwht"),
        default="l5_r4",
        help=".vpack v3 codec (default: l5_r4)",
    )
    parser.add_argument(
        "--l5-compand-mode",
        choices=("none", "dg_55_75", "dg_65_75"),
        default=None,
        help="Optional l5_r4 dual-grid companding profile (default: dg_55_75 for --codec l5_r4, none otherwise)",
    )
    parser.add_argument("--text-col", default=None, help="Text field/column name")
    parser.add_argument("--id-col", default=None, help="Document ID field/column name")
    parser.add_argument("--title-col", default=None, help="Document title field/column name")
    parser.add_argument("--nlist", type=int, default=None, help="IVF cluster count (for --format ivf)")
    parser.add_argument("--sub-chunk-chars", type=int, default=None, help="Optional sub-chunk char length for MaxSim multi-vector indexing")
    parser.add_argument("--save-docs-sidecar", action="store_true", default=True, help="Save <output>.docs.json for hybrid BM25 + dense search")
    parser.add_argument("--no-docs-sidecar", action="store_false", dest="save_docs_sidecar")
    parser.add_argument("--no-metal", action="store_true", help="Force pure-CPU index encoding (Linux / zero-MLX safe)")
    if allow_dimensions:
        parser.add_argument("--dimensions", type=int, default=None, help="Target embedding dimensions")
    if allow_vector_space:
        parser.add_argument(
            "--vector-space",
            choices=("auto", "mrl", "q512_qr", "emb2_q512_qr_v1"),
            default="auto",
            help="Vector space selector (default: auto -> lossless emb2_q512_qr_v1 at 512d)",
        )
    parser.add_argument("--mode", choices=tuple(mode_choices), default=default_mode)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--json", action="store_true")


def add_search_arguments(
    parser: argparse.ArgumentParser,
    *,
    mode_choices: Sequence[str],
    default_mode: str,
) -> None:
    parser.add_argument("queries", nargs="*", help="Query strings to search")
    parser.add_argument("--stdin", action="store_true", help="Read queries one per line from stdin")
    parser.add_argument("--index", required=True, help="Path to .vpack file or IVF index directory")
    parser.add_argument("--docs-sidecar", default=None, help="Optional corpus docs JSON for hybrid BM25/rerank modes")
    parser.add_argument("--top-k", type=int, default=10, help="Number of results per query (default: 10)")
    parser.add_argument("--nprobe", type=int, default=8, help="IVF lists to probe (for IVF indexes, default: 8)")
    parser.add_argument("--rerank-top-r", type=int, default=32, help="Stage-2 FP16 rerank shortlist size")
    parser.add_argument(
        "--retrieval-mode",
        choices=("dense", "bm25", "hybrid", "dense_rerank", "hybrid_rerank", "maxsim"),
        default="dense",
        help="Search mode (default: dense; use hybrid for BM25 + Dense fusion, maxsim for multi-vector)",
    )
    parser.add_argument(
        "--neg-query",
        "--exclude",
        dest="neg_queries",
        action="append",
        default=None,
        help="Optional exclusion/negative query text for DC-MaxSim (repeatable for multi-clause exclusion on multi-vector .vpack v3 indexes)",
    )
    parser.add_argument(
        "--neg-weight",
        type=float,
        default=1.0,
        help="DC-MaxSim exclusion penalty weight alpha >= 0 (default: 1.0)",
    )
    parser.add_argument(
        "--neg-agg",
        choices=("sum", "mean", "max"),
        default="sum",
        help="DC-MaxSim negative clause aggregation mode (default: sum)",
    )
    parser.add_argument(
        "--fusion-mode",
        choices=("tmm_cc", "rrf"),
        default="tmm_cc",
        help="Hybrid fusion algorithm (default: tmm_cc; or rrf)",
    )
    parser.add_argument(
        "--reranker",
        choices=("none", "genrm", "genrm_choice"),
        default="none",
        help="Optional Stage-2 neural reranker for dense_rerank/hybrid_rerank (default: none)",
    )
    parser.add_argument(
        "--rerank-margin-threshold",
        type=float,
        default=None,
        help="Optional Pareto margin+consensus rerank bypass threshold",
    )
    parser.add_argument("--no-metal", action="store_true", help="Force pure-CPU search")
    parser.add_argument("--mode", choices=tuple(mode_choices), default=default_mode)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--json", action="store_true")


def run_index_command(args: argparse.Namespace, make_engine: Callable[[argparse.Namespace], Any]) -> int:
    from pathlib import Path
    from .retrieval_index import save_compressed_index, save_ivf_index

    texts, doc_ids, titles = _load_corpus_input(
        args.input,
        text_col=args.text_col,
        id_col=args.id_col,
        title_col=args.title_col,
    )
    out_path = Path(args.output).expanduser().resolve()
    eng = make_engine(args)
    t0 = time.perf_counter()
    try:
        if args.format == "ivf":
            kw: dict[str, Any] = {
                "nlist": args.nlist,
                "encode_mode": args.mode,
            }
            if getattr(args, "dimensions", None) is not None and accepts_kwarg(eng.build_ivf_index, "mrl_dim"):
                kw["mrl_dim"] = args.dimensions
            if getattr(args, "vector_space", None) is not None and accepts_kwarg(eng.build_ivf_index, "vector_space"):
                kw["vector_space"] = args.vector_space
            if getattr(args, "sub_chunk_chars", None) is not None and accepts_kwarg(eng.build_ivf_index, "sub_chunk_chars"):
                kw["sub_chunk_chars"] = args.sub_chunk_chars
            if titles is not None and accepts_kwarg(eng.build_ivf_index, "titles"):
                kw["titles"] = titles
            idx = eng.build_ivf_index(texts, **kw)
            saved = save_ivf_index(out_path, idx, doc_ids=doc_ids, doc_titles=titles)
            meta_out = {
                "format": "ivf",
                "output": str(saved),
                "num_docs": len(texts),
                "dim": int(idx.dim),
                "nlist": int(idx.nlist),
                "vector_space": getattr(idx, "vector_space", None),
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
        else:
            from .retrieval_index import L5_R4_DEFAULT_COMPAND_MODE  # noqa: PLC0415

            raw_l5_cm = getattr(args, "l5_compand_mode", None)
            if raw_l5_cm is None:
                l5_cm = L5_R4_DEFAULT_COMPAND_MODE if args.codec == "l5_r4" else "none"
            else:
                l5_cm = str(raw_l5_cm)
                if l5_cm != "none" and args.codec != "l5_r4":
                    raise ValueError(
                        f"--l5-compand-mode {l5_cm!r} is only valid with --codec l5_r4, got --codec {args.codec!r}"
                    )
            kw_vp: dict[str, Any] = {
                "codec": args.codec,
                "doc_ids": doc_ids,
                "use_metal": False if args.no_metal else None,
                "fallback_to_e8": False,
                "encode_mode": args.mode,
            }
            if accepts_kwarg(eng.build_compressed_index, "l5_compand_mode"):
                kw_vp["l5_compand_mode"] = l5_cm
            if titles is not None:
                if accepts_kwarg(eng.build_compressed_index, "titles"):
                    kw_vp["titles"] = titles
                elif accepts_kwarg(eng.build_compressed_index, "doc_titles"):
                    kw_vp["doc_titles"] = titles
            if getattr(args, "dimensions", None) is not None and accepts_kwarg(eng.build_compressed_index, "mrl_dim"):
                kw_vp["mrl_dim"] = args.dimensions
            if getattr(args, "vector_space", None) is not None and accepts_kwarg(eng.build_compressed_index, "vector_space"):
                kw_vp["vector_space"] = args.vector_space
            if getattr(args, "sub_chunk_chars", None) is not None and accepts_kwarg(eng.build_compressed_index, "sub_chunk_chars"):
                kw_vp["sub_chunk_chars"] = args.sub_chunk_chars
            idx = eng.build_compressed_index(texts, **kw_vp)
            digest = save_compressed_index(out_path, idx, doc_ids=doc_ids, doc_titles=titles)
            meta_out = {
                "format": "vpack",
                "codec": str(getattr(idx, "codec", args.codec)),
                "l5_compand_mode": str(getattr(idx, "l5_compand_mode", "none")),
                "output": str(out_path),
                "digest": digest,
                "num_docs": len(texts),
                "dim": int(idx.dim),
                "vector_space": getattr(idx, "vector_space", None),
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
        if args.save_docs_sidecar:
            sidecar = out_path / "docs.json" if out_path.is_dir() else out_path.with_suffix(".docs.json")
            sidecar.write_text(
                json.dumps({"doc_ids": doc_ids, "doc_texts": texts, "doc_titles": titles}, separators=(",", ":")),
                encoding="utf-8",
            )
            meta_out["docs_sidecar"] = str(sidecar)
    finally:
        close_fn = getattr(eng, "close", None)
        if callable(close_fn):
            close_fn()

    if args.json:
        print(json.dumps(meta_out))
    else:
        print(
            f"Indexed {meta_out['num_docs']} docs -> {meta_out['output']} "
            f"(format={meta_out['format']}, dim={meta_out['dim']}, vector_space={meta_out['vector_space']}, "
            f"elapsed={meta_out['elapsed_s']:.3f}s)"
        )
    return 0


def run_search_command(
    args: argparse.Namespace,
    make_engine: Callable[[argparse.Namespace], Any],
    *,
    reranker: Any | None = None,
) -> int:
    from pathlib import Path
    from .hybrid_retrieval import BM25Index, GenRMRerankFusion, HybridRetrievalPipeline
    from .retrieval_index import open_compressed_index, open_ivf_index

    queries = list(args.queries)
    if args.stdin:
        queries.extend(line.rstrip("\r\n") for line in sys.stdin if line.rstrip("\r\n"))
    if not queries:
        print("No query provided. Pass query arguments or --stdin.", file=sys.stderr)
        return 2

    raw_neg_queries = getattr(args, "neg_queries", None)
    neg_queries: list[str] = [str(s) for s in raw_neg_queries] if raw_neg_queries else []
    neg_weight = getattr(args, "neg_weight", 1.0)
    neg_agg = str(getattr(args, "neg_agg", "sum") or "sum")
    has_dc_cli = bool(neg_queries) or (type(neg_weight) not in (int, float) or neg_weight != 1.0) or (neg_agg != "sum")
    if has_dc_cli:
        from .vpack_compressed import _validate_neg_weight, validate_dc_neg_agg  # noqa: PLC0415

        neg_weight = _validate_neg_weight(neg_weight)
        neg_agg = validate_dc_neg_agg(neg_agg)
    if neg_queries and args.retrieval_mode == "bm25":
        raise ValueError("--neg-query / --exclude (DC-MaxSim) cannot be used with --retrieval-mode bm25")

    reranker_opt = str(getattr(args, "reranker", "none") or "none")
    needs_reranker = args.retrieval_mode in ("dense_rerank", "hybrid_rerank")
    if needs_reranker and reranker is None and reranker_opt == "none":
        raise ValueError(
            f"--retrieval-mode {args.retrieval_mode} requires a Stage-2 reranker. "
            "Pass --reranker genrm or --reranker genrm_choice, or use "
            "--retrieval-mode dense / --retrieval-mode hybrid without a reranker."
        )

    idx_path = Path(args.index).expanduser().resolve()
    is_ivf = idx_path.is_dir() and (idx_path / "manifest.json").is_file()
    if neg_queries and is_ivf:
        raise ValueError(
            "--neg-query / --exclude (DC-MaxSim) requires a multi-vector .vpack v3 index, not an IVF index"
        )
    eng = make_engine(args)

    def _encode_cli_queries(
        texts_in: list[str], *, idx_dim: int, idx_vs: str | None
    ) -> tuple[np.ndarray, str | None]:
        q_vs_out: str | None = None
        if callable(getattr(eng, "encode_texts", None)):
            q_kw: dict[str, Any] = {"is_query": True, "add_query_prefix": True, "mode": args.mode}
            if accepts_kwarg(eng.encode_texts, "dimensions"):
                q_kw["dimensions"] = idx_dim
            if accepts_kwarg(eng.encode_texts, "vector_space"):
                if idx_vs:
                    q_kw["vector_space"] = idx_vs
                    q_vs_out = str(idx_vs)
                else:
                    q_kw["vector_space"] = "mrl"
            vecs_out = eng.encode_texts(texts_in, **q_kw)
        else:
            vecs_out = eng.encode_queries(texts_in, dimensions=idx_dim, mode=args.mode)
        return np.asarray(vecs_out, dtype=np.float32), q_vs_out
    t0 = time.perf_counter()
    results_out: list[dict[str, Any]] = []
    try:
        idx_handle = open_ivf_index(idx_path) if is_ivf else open_compressed_index(idx_path)
        try:
            if args.retrieval_mode == "maxsim":
                target_idx = idx_handle if is_ivf else idx_handle.index
                if not bool(
                    getattr(target_idx, "is_multi_vector", False)
                    or getattr(target_idx, "doc_offsets_i32", None) is not None
                ):
                    raise ValueError(
                        "--retrieval-mode maxsim requires a multi-vector index with doc_offsets"
                    )
            doc_ids: list[str] | None = None
            doc_texts: list[str] | None = None
            doc_titles: list[str | None] | None = None
            sidecar_cand = (
                Path(args.docs_sidecar).expanduser().resolve()
                if args.docs_sidecar
                else (idx_path / "docs.json" if is_ivf else idx_path.with_suffix(".docs.json"))
            )
            if sidecar_cand.is_file():
                sc_data = json.loads(sidecar_cand.read_text(encoding="utf-8"))
                doc_ids = sc_data.get("doc_ids")
                doc_texts = sc_data.get("doc_texts")
                doc_titles = sc_data.get("doc_titles")

            if args.retrieval_mode in ("hybrid", "bm25", "dense_rerank", "hybrid_rerank"):
                if not doc_texts:
                    raise ValueError(
                        f"--retrieval-mode {args.retrieval_mode} requires corpus texts via --docs-sidecar or {sidecar_cand}"
                    )
                dense_target = idx_handle if is_ivf else idx_handle.index
                q_vs: str | None = None
                q_neg_batch: np.ndarray | None = None
                if args.retrieval_mode == "bm25":
                    q_vecs = None
                else:
                    idx_dim = int(idx_handle.dim if is_ivf else idx_handle.index.dim)
                    idx_vs = (
                        getattr(idx_handle, "vector_space", None)
                        or getattr(dense_target, "vector_space", None)
                    )
                    q_vecs, q_vs = _encode_cli_queries(queries, idx_dim=idx_dim, idx_vs=idx_vs)
                    if neg_queries:
                        qn_mat, _ = _encode_cli_queries(neg_queries, idx_dim=idx_dim, idx_vs=idx_vs)
                        if qn_mat.ndim == 1:
                            qn_mat = qn_mat[None, :]
                        q_neg_batch = np.ascontiguousarray(
                            np.broadcast_to(
                                qn_mat[None, :, :], (len(queries), int(qn_mat.shape[0]), int(qn_mat.shape[1]))
                            ).copy(),
                            dtype=np.float32,
                        )

                eff_reranker_factory: Callable[[], Any] | None = None
                eff_genrm_mode = "choice" if reranker_opt == "genrm_choice" else "pointwise"
                if reranker is None and reranker_opt in ("genrm", "genrm_choice"):
                    eff_reranker_factory = lambda: GenRMRerankFusion(genrm_mode=eff_genrm_mode)  # noqa: E731

                pipe = HybridRetrievalPipeline(
                    dense_index=dense_target,
                    bm25_index=BM25Index(doc_texts),
                    doc_texts=doc_texts,
                    doc_ids=doc_ids,
                    doc_titles=doc_titles,
                    reranker=reranker,
                    reranker_factory=eff_reranker_factory,
                    fusion_mode=args.fusion_mode,
                    rerank_margin_threshold=args.rerank_margin_threshold,
                    genrm_mode=eff_genrm_mode,
                    query_vector_space=q_vs,
                    dense_use_metal=False if args.no_metal else None,
                )
                try:
                    pipe_kw: dict[str, Any] = {
                        "k": args.top_k,
                        "mode": args.retrieval_mode,
                        "fusion_mode": args.fusion_mode,
                        "query_vector_space": q_vs,
                    }
                    if q_neg_batch is not None:
                        pipe_kw["q_neg"] = q_neg_batch
                        pipe_kw["neg_weight"] = neg_weight
                        pipe_kw["neg_agg"] = neg_agg
                    hit_lists = pipe.search_detailed(queries, q_vecs, **pipe_kw)
                finally:
                    pipe.close()
                for q_str, hits in zip(queries, hit_lists):
                    results_out.append(
                        {
                            "query": q_str,
                            "hits": [
                                {
                                    "doc_idx": int(h.doc_idx),
                                    "doc_id": h.doc_id,
                                    "score": float(h.score),
                                    "fusion_mode": h.fusion_mode or args.fusion_mode,
                                    "rerank_decision": h.rerank_decision,
                                }
                                for h in hits
                            ],
                        }
                    )
            elif is_ivf:
                top_i, top_s = eng.search_ivf(
                    idx_handle,
                    queries,
                    k=args.top_k,
                    nprobe=args.nprobe,
                    rerank_k=args.rerank_top_r,
                    encode_mode=args.mode,
                )
                str_ids = getattr(idx_handle, "str_doc_ids", None) or doc_ids
                for qi, q_str in enumerate(queries):
                    row_hits = []
                    for di, sc in zip(top_i[qi].tolist(), top_s[qi].tolist()):
                        if int(di) < 0:
                            continue
                        row_hits.append(
                            {
                                "doc_idx": int(di),
                                "doc_id": str(str_ids[int(di)]) if (str_ids and int(di) < len(str_ids)) else str(int(di)),
                                "score": float(sc),
                            }
                        )
                    results_out.append({"query": q_str, "hits": row_hits})
            else:
                sc_kw: dict[str, Any] = {
                    "k": args.top_k,
                    "rerank_top_r": args.rerank_top_r,
                    "use_metal": False if args.no_metal else None,
                    "encode_mode": args.mode,
                }
                if neg_queries:
                    idx_dim_vp = int(idx_handle.index.dim)
                    idx_vs_vp = getattr(idx_handle.index, "vector_space", None)
                    qn_mat, qn_vs = _encode_cli_queries(
                        neg_queries, idx_dim=idx_dim_vp, idx_vs=idx_vs_vp
                    )
                    if qn_mat.ndim == 1:
                        qn_mat = qn_mat[None, :]
                    q_neg_vp = np.ascontiguousarray(
                        np.broadcast_to(
                            qn_mat[None, :, :], (len(queries), int(qn_mat.shape[0]), int(qn_mat.shape[1]))
                        ).copy(),
                        dtype=np.float32,
                    )
                    sc_kw["q_neg"] = q_neg_vp
                    sc_kw["neg_weight"] = neg_weight
                    sc_kw["neg_agg"] = neg_agg
                    if qn_vs is not None and accepts_kwarg(eng.search_compressed, "query_vector_space"):
                        sc_kw["query_vector_space"] = qn_vs
                top_i, top_s = eng.search_compressed(idx_handle, queries, **sc_kw)
                cidx_ids = getattr(idx_handle.index, "doc_ids", None) or doc_ids
                for qi, q_str in enumerate(queries):
                    row_hits = []
                    for di, sc in zip(top_i[qi].tolist(), top_s[qi].tolist()):
                        if int(di) < 0:
                            continue
                        row_hits.append(
                            {
                                "doc_idx": int(di),
                                "doc_id": str(cidx_ids[int(di)]) if (cidx_ids and int(di) < len(cidx_ids)) else str(int(di)),
                                "score": float(sc),
                            }
                        )
                    results_out.append({"query": q_str, "hits": row_hits})
        finally:
            close_idx = getattr(idx_handle, "close", None)
            if callable(close_idx):
                close_idx()
    finally:
        close_fn = getattr(eng, "close", None)
        if callable(close_fn):
            close_fn()

    dt_ms = (time.perf_counter() - t0) * 1e3
    if args.json:
        print(json.dumps({"latency_ms": round(dt_ms, 3), "results": results_out}))
    else:
        for res in results_out:
            print(f"Query: {res['query']}")
            for rank, h in enumerate(res["hits"], start=1):
                print(f"  {rank}. {h['doc_id']} (idx={h['doc_idx']}, score={h['score']:.4f})")
        print(f"Searched {len(queries)} query(s) in {dt_ms:.2f} ms")
    return 0
