#!/usr/bin/env python3
"""Head-to-head VPack vs Peer Vector Engine Benchmark Suite & Quick Settings Validator (`fs-vc72`).

Subcommands:
    validate         Fast (< 10 s) CPU settings matrix validator covering all .vpack v3, L5,
                     CompactRetrievalIndex, IVFPQ4DIndex, filtered search, MaxSim, and
                     negative/fail-closed setting combinations (--metal optional).
    prepare          Prepare shared `.npy` corpus/queries/exact-fp32 ground truth (+ MaxSim/qrels).
    run-vpack        Benchmark vpack, CompactRetrievalIndex, IVFPQ4DIndex, and MaxSim (project .venv).
    run-peers        Benchmark FAISS, USearch, turbovec, rabitqlib, sqlite-vec (isolated peer venv).
    abba             Paired alternating A-B-B-A (>= 3 reps) comparison with spread statistics.
    report           Merge JSONL + ABBA receipts into recall-target Pareto tables & website verdict.
    setup-peer-venv  Install peer benchmark wheels into $HOME/.cache/fast-silicon/peer-bench-venv.
"""

from __future__ import annotations

import argparse
import importlib.util as _ilu
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parent
_VP_PATH = _SCRIPTS_DIR / "bench_lib" / "vpack_peers.py"

# Load vpack_peers.py directly via importlib without importing `bench_lib`
# (importing `bench_lib/__init__.py` eagerly pulls in `fast_shared`, breaking zero-`fast_shared`
# isolation in the peer venv). If a caller already loaded `bench_lib.vpack_peers`, reuse it.
_existing_vp = sys.modules.get("bench_lib.vpack_peers") or sys.modules.get("vpack_peers")
if _existing_vp is not None:
    vp: Any = _existing_vp
else:
    _vp_spec = _ilu.spec_from_file_location("vpack_peers", _VP_PATH)
    if _vp_spec is None or _vp_spec.loader is None:
        raise ImportError(f"Could not load vpack_peers module from {_VP_PATH}")
    vp = _ilu.module_from_spec(_vp_spec)
    sys.modules["vpack_peers"] = vp
    _vp_spec.loader.exec_module(vp)


def _maybe_dvfs_prewarm_metal() -> None:
    """Invoke fail-soft AGX DVFS pre-warm strictly in GPU (--metal) benchmark legs (zero MLX in CPU legs)."""
    try:
        from fast_shared.worker_hooks import maybe_dvfs_prewarm_from_env

        maybe_dvfs_prewarm_from_env()
    except Exception:
        pass


def _cmd_validate(args: argparse.Namespace) -> int:
    n_docs = args.n_docs
    dim = args.dim
    n_queries = args.n_queries
    l5_matrix_n = args.l5_matrix_n
    maxsim_docs = args.maxsim_docs
    maxsim_tokens = args.maxsim_tokens_per_doc
    if args.quick:
        if n_docs == 512:
            n_docs = 256
        if dim == 256:
            dim = 128
        if n_queries == 8:
            n_queries = 4
        if l5_matrix_n == 48:
            l5_matrix_n = 32
        if maxsim_docs == 64:
            maxsim_docs = 32
        if maxsim_tokens == 16:
            maxsim_tokens = 8
    report = vp.run_quick_settings_validator(
        n_docs=n_docs,
        dim=dim,
        n_queries=n_queries,
        k=args.k,
        maxsim_docs=maxsim_docs,
        maxsim_tokens_per_doc=maxsim_tokens,
        maxsim_dim=args.maxsim_dim,
        maxsim_q_toks=args.maxsim_q_toks,
        l5_matrix_n=l5_matrix_n,
        dense_filter_n=args.dense_filter_n,
        use_metal=bool(args.metal),
    )
    print(vp.format_validator_table(report))
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"\nWrote validator receipt: {out_p}")
    summary = report["summary"]
    if summary["fail"] > 0:
        return 1
    if args.strict and summary["warn"] > 0:
        return 1
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    meta = vp.prepare_dataset(
        args.data_dir,
        source=args.source,
        dataset_name=args.dataset_name,
        n_docs=args.n_docs,
        dim=args.dim,
        n_queries=args.n_queries,
        k=args.k,
        seed=args.seed,
        include_maxsim=not args.no_maxsim,
        maxsim_docs=args.maxsim_docs,
        maxsim_tokens_per_doc=args.maxsim_tokens_per_doc,
        maxsim_dim=args.maxsim_dim,
        maxsim_queries=args.maxsim_queries,
        maxsim_q_toks=args.maxsim_q_toks,
        include_synthetic_qrels=not args.no_qrels,
        corpus_npy=args.corpus_npy,
        queries_npy=args.queries_npy,
        doc_offsets_npy=args.doc_offsets_npy,
        maxsim_tokens_npy=args.maxsim_tokens_npy,
        maxsim_queries_npy=args.maxsim_queries_npy,
        qrels_json=args.qrels_json,
    )
    print(json.dumps(meta, indent=2))
    return 0


def _cmd_run_vpack(args: argparse.Namespace) -> int:
    if args.jsonl_out and args.overwrite:
        p = Path(args.jsonl_out)
        if p.exists():
            p.unlink()
    if bool(args.metal):
        _maybe_dvfs_prewarm_metal()
    rows = vp.run_vpack_benchmarks(
        args.data_dir,
        jsonl_out=args.jsonl_out,
        preset=args.preset,
        threads=args.threads,
        cpu_backend=args.cpu_backend,
        use_metal=bool(args.metal),
        repeats=args.repeats,
        q1_samples=args.q1_samples,
        include_maxsim=not args.no_maxsim,
        include_filtered=not args.no_filtered,
        l5_max_docs=args.l5_max_docs,
    )
    ok_n = sum(1 for r in rows if r.get("status") == "ok")
    print(f"Completed run-vpack: {ok_n}/{len(rows)} rows ok" + (f" -> {args.jsonl_out}" if args.jsonl_out else ""))
    return 0


def _cmd_setup_peer_venv(args: argparse.Namespace) -> int:
    pkgs = [p.strip() for p in args.packages.split(",") if p.strip()] if args.packages else None
    manifest = vp.setup_peer_venv(
        args.venv_dir,
        python_exe=args.python,
        timeout_sec=args.timeout_sec,
        only_packages=pkgs,
    )
    print(json.dumps(manifest, indent=2))
    return 0


def _cmd_run_peers(args: argparse.Namespace) -> int:
    if args.peer_worker_stdin:
        vp.run_persistent_peer_abba_worker(
            args.peer_worker_stdin,
            args.data_dir,
            threads=args.threads,
            batch_q=args.batch_q,
        )
        return 0

    # Auto-delegate into isolated peer venv, spawning ONE clean subprocess per engine
    # (prevents macOS duplicate libomp.dylib abort between faiss & rabitqlib, isolates peak RSS,
    # and guarantees RAYON_NUM_THREADS / OMP_NUM_THREADS match --threads before native library init).
    if args.peer_python:
        peer_py = Path(args.peer_python)
        if not peer_py.is_file():
            raise FileNotFoundError(
                f"Explicit --peer-python path does not exist: {vp.sanitize_receipt_text(str(peer_py))}"
            )
    else:
        peer_py = vp.peer_venv_python(args.venv_dir)
    if not args.in_process and peer_py.is_file():
        if args.jsonl_out and args.overwrite:
            p = Path(args.jsonl_out)
            if p.exists():
                p.unlink()
        host = vp.detect_host_metadata()
        eff_threads = int(args.threads) if int(args.threads) > 0 else vp.default_matched_threads(host)
        engine_list = (
            [e.strip().lower().replace("-", "_") for e in args.engines.split(",") if e.strip()]
            if args.engines
            else ["faiss", "usearch", "turbovec", "rabitqlib", "sqlite_vec"]
        )
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["OMP_NUM_THREADS"] = str(eff_threads)
        env["RAYON_NUM_THREADS"] = str(eff_threads)
        any_error = False
        for eng in engine_list:
            cmd = [
                str(peer_py),
                str(Path(__file__).resolve()),
                "run-peers",
                "--in-process",
                "--data-dir",
                str(args.data_dir),
                "--preset",
                str(args.preset),
                "--threads",
                str(eff_threads),
                "--repeats",
                str(args.repeats),
                "--q1-samples",
                str(args.q1_samples),
                "--engines",
                eng,
            ]
            if args.jsonl_out:
                cmd.extend(["--jsonl-out", str(args.jsonl_out)])
            res = subprocess.run(cmd, env=env)
            if res.returncode != 0:
                any_error = True
                if args.jsonl_out:
                    meta_p = Path(args.data_dir) / "dataset_meta.json"
                    meta_obj = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
                    vp.append_jsonl_row(
                        args.jsonl_out,
                        vp.make_benchmark_row(
                            engine=eng,
                            config="all",
                            family="dense",
                            device="cpu",
                            backend=eng,
                            host=host,
                            dataset=str(meta_obj.get("dataset") or "unknown"),
                            n_docs=int(meta_obj.get("n_docs") or 0),
                            dim=int(meta_obj.get("dim") or 0),
                            batch_q=1,
                            threads=eff_threads,
                            k=int(meta_obj.get("k") or 10),
                            recall_at_10=None,
                            ndcg_at_10=None,
                            qps=0.0,
                            p50_ms=0.0,
                            p99_ms=0.0,
                            batch_p50_ms=0.0,
                            bytes_scanned_per_vec=0.0,
                            total_bytes_per_vec=0.0,
                            build_s=0.0,
                            status="skipped",
                            skip_reason=f"peer subprocess exited with code {res.returncode}",
                        ),
                    )
        return 1 if (any_error and not args.jsonl_out) else 0

    if args.jsonl_out and args.overwrite:
        p = Path(args.jsonl_out)
        if p.exists():
            p.unlink()
    engines = [e.strip() for e in args.engines.split(",") if e.strip()] if args.engines else None
    rows = vp.run_peer_benchmarks(
        args.data_dir,
        jsonl_out=args.jsonl_out,
        preset=args.preset,
        threads=args.threads,
        repeats=args.repeats,
        q1_samples=args.q1_samples,
        engines=engines,
    )
    ok_n = sum(1 for r in rows if r.get("status") == "ok")
    skip_n = len(rows) - ok_n
    print(
        f"Completed run-peers: {ok_n} ok, {skip_n} skipped"
        + (f" -> {args.jsonl_out}" if args.jsonl_out else "")
    )
    return 0


def _open_peer_abba_worker(
    spec: str,
    data_dir: Path | str,
    *,
    peer_py: Path,
    threads: int,
    batch_q: int,
) -> tuple[Any, float, Any]:
    """Spawn a persistent peer-venv worker that loads index once and times alternating ABBA requests."""
    if not peer_py.is_file():
        raise FileNotFoundError(
            f"Isolated peer venv python not found at {vp.sanitize_receipt_text(str(peer_py))}. "
            "Run `bench_vpack_peers.py setup-peer-venv` first."
        )
    cmd = [
        str(peer_py),
        str(Path(__file__).resolve()),
        "run-peers",
        "--peer-worker-stdin",
        spec,
        "--data-dir",
        str(data_dir),
        "--threads",
        str(threads),
        "--batch-q",
        str(batch_q),
    ]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["OMP_NUM_THREADS"] = str(threads)
    env["RAYON_NUM_THREADS"] = str(threads)
    # Redirect stderr to an unbuffered temporary file so verbose native warnings never deadlock a PIPE
    stderr_tmp = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_tmp,
            text=True,
            env=env,
        )
    except Exception:
        stderr_tmp.close()
        raise
    assert proc.stdout is not None and proc.stdin is not None

    def _read_stderr() -> str:
        try:
            stderr_tmp.flush()
            stderr_tmp.seek(0)
            return stderr_tmp.read().strip()
        except Exception:
            return ""

    def _close() -> None:
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
        except Exception:
            pass
        finally:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
            try:
                stderr_tmp.close()
            except Exception:
                pass

    ready: dict[str, Any] | None = None
    for _ in range(200):
        line = proc.stdout.readline()
        if not line:
            break
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            # Tolerate non-JSON stdout preamble lines emitted by native libraries
            continue
        if isinstance(obj, dict) and obj.get("event") == "ready":
            ready = obj
            break

    if ready is None:
        err = _read_stderr()
        _close()
        raise RuntimeError(f"Peer ABBA worker failed to start for {spec!r}: {err}")
    try:
        r10 = float(ready["recall_at_10"])
    except Exception as exc:
        err = _read_stderr()
        _close()
        raise RuntimeError(f"Peer ABBA worker returned invalid ready payload for {spec!r}: {ready!r} ({err})") from exc

    def _bench_fn() -> dict[str, float]:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({"cmd": "bench"}) + "\n")
        proc.stdin.flush()
        for _ in range(200):
            resp = proc.stdout.readline()
            if not resp:
                err = _read_stderr()
                raise RuntimeError(f"Peer ABBA worker crashed during bench: {err}")
            s = resp.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "qps" in obj:
                return obj
        raise RuntimeError("Peer ABBA worker returned no valid JSON metrics")

    return _bench_fn, r10, _close


def _cmd_abba(args: argparse.Namespace) -> int:
    bundle = vp.load_dataset_bundle(args.data_dir)
    corpus = bundle["corpus"]
    queries = bundle["queries"]
    gt_ids = bundle["gt_ids"]
    k = int(gt_ids.shape[1])
    host = vp.detect_host_metadata()
    eff_threads = int(args.threads) if int(args.threads) > 0 else vp.default_matched_threads(host)
    peer_py = Path(args.peer_python) if args.peer_python else vp.peer_venv_python(args.venv_dir)

    cleanups: list[Any] = []

    def _make_arm(spec: str) -> tuple[Any, float]:
        if spec.lower().startswith("peer:"):
            fn, r10, close_fn = _open_peer_abba_worker(
                spec, args.data_dir, peer_py=peer_py, threads=eff_threads, batch_q=args.batch_q
            )
            cleanups.append(close_fn)
            return fn, r10
        fn, r10, close_fn = vp.build_local_vpack_arm(
            spec,
            corpus,
            queries,
            gt_ids,
            k=k,
            threads=eff_threads,
            cpu_backend=args.cpu_backend,
            batch_q=args.batch_q,
        )
        cleanups.append(close_fn)
        return fn, r10

    try:
        if "metal" in str(args.arm_a).lower() or "metal" in str(args.arm_b).lower():
            _maybe_dvfs_prewarm_metal()
        fn_a, r10_a = _make_arm(args.arm_a)
        fn_b, r10_b = _make_arm(args.arm_b)
        receipt = vp.run_paired_abba(
            args.arm_a,
            fn_a,
            args.arm_b,
            fn_b,
            reps=args.reps,
            arm_a_recall=r10_a,
            arm_b_recall=r10_b,
            recall_tol=args.recall_tol,
            meta={
                "chip": host["chip"],
                "branch": host["branch"],
                "commit": host["commit"],
                "dataset": bundle["dataset"],
                "n_docs": int(corpus.shape[0]),
                "threads": eff_threads,
                "batch_q": min(int(args.batch_q), int(queries.shape[0])) if int(args.batch_q) > 0 else int(queries.shape[0]),
            },
        )
    finally:
        for fn in cleanups:
            try:
                fn()
            except Exception:
                pass

    print(json.dumps(receipt, indent=2))
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    rows = vp.load_jsonl_rows(args.jsonl)
    abba_receipts: list[dict[str, Any]] = []
    for ap in args.abba_json or []:
        p = Path(ap)
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):
                abba_receipts.extend(data)
            elif isinstance(data, dict):
                abba_receipts.append(data)

    targets = tuple(float(x.strip()) for x in args.targets.split(",") if x.strip())
    rep_json, rep_md = vp.generate_report(rows, abba_receipts=abba_receipts, targets=targets)
    if args.md_out:
        md_p = Path(args.md_out)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(rep_md, encoding="utf-8")
        print(f"Wrote Markdown report: {md_p}")
    else:
        print(rep_md)
    if args.json_out:
        j_p = Path(args.json_out)
        j_p.parent.mkdir(parents=True, exist_ok=True)
        j_p.write_text(json.dumps(rep_json, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote JSON summary: {j_p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="bench_vpack_peers.py",
        description="VPack head-to-head peer benchmark suite & quick settings validator (fs-vc72).",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # 1. validate
    p_val = sub.add_parser("validate", help="Fast (< 10 s) quick settings matrix validator.")
    p_val.add_argument("--quick", action="store_true", help="Ultra-fast compact preset (N=256, D=128, Q=4).")
    p_val.add_argument("--n-docs", type=int, default=512, help="Compact validation corpus size (default 512).")
    p_val.add_argument("--dim", type=int, default=256, help="Vector dimension, multiple of 128 (default 256).")
    p_val.add_argument("--n-queries", type=int, default=8, help="Validation query count (default 8).")
    p_val.add_argument("--k", type=int, default=10, help="Top-k depth (default 10).")
    p_val.add_argument("--l5-matrix-n", type=int, default=48, help="Corpus slice N for 12-way L5 build matrix (default 48).")
    p_val.add_argument("--dense-filter-n", type=int, default=2560, help="Corpus N to exercise C++ allow_bitset path (default 2560).")
    p_val.add_argument("--maxsim-docs", type=int, default=64, help="MaxSim doc count (default 64).")
    p_val.add_argument("--maxsim-tokens-per-doc", type=int, default=16, help="Tokens per MaxSim doc (default 16).")
    p_val.add_argument("--maxsim-dim", type=int, default=128, help="MaxSim token dim (default 128).")
    p_val.add_argument("--maxsim-q-toks", type=int, default=16, help="MaxSim query token count (default 16).")
    p_val.add_argument("--metal", action="store_true", help="Also validate use_metal=True (run via fast-worker --profile express).")
    p_val.add_argument("--strict", action="store_true", help="Exit non-zero on WARN cells as well as FAIL.")
    p_val.add_argument("--json-out", default=None, help="Optional JSON receipt output path.")
    p_val.set_defaults(func=_cmd_validate)

    # 2. prepare
    p_prep = sub.add_parser("prepare", help="Prepare shared .npy inputs + exact fp32 ground truth.")
    p_prep.add_argument("--data-dir", required=True, help="Output directory for shared .npy bundle.")
    p_prep.add_argument("--source", default="synthetic", choices=("synthetic", "npy", "nanobeir", "scifact"))
    p_prep.add_argument("--dataset-name", default=None, help="Sanitized dataset tag recorded in receipts.")
    p_prep.add_argument("--n-docs", type=int, default=20_000, help="Number of vectors (default 20000).")
    p_prep.add_argument("--dim", type=int, default=1024, help="Embedding dimension (default 1024).")
    p_prep.add_argument("--n-queries", type=int, default=1000, help="Number of queries (default 1000).")
    p_prep.add_argument("--k", type=int, default=10, help="Ground-truth top-k (default 10).")
    p_prep.add_argument("--seed", type=int, default=202612, help="Deterministic seed.")
    p_prep.add_argument("--no-maxsim", action="store_true", help="Skip MaxSim multi-vector arrays.")
    p_prep.add_argument("--maxsim-docs", type=int, default=1000)
    p_prep.add_argument("--maxsim-tokens-per-doc", type=int, default=32)
    p_prep.add_argument("--maxsim-dim", type=int, default=128)
    p_prep.add_argument("--maxsim-queries", type=int, default=16)
    p_prep.add_argument("--maxsim-q-toks", type=int, default=16)
    p_prep.add_argument("--no-qrels", action="store_true", help="Skip synthetic qrels.json.")
    p_prep.add_argument("--corpus-npy", default=None)
    p_prep.add_argument("--queries-npy", default=None)
    p_prep.add_argument("--doc-offsets-npy", default=None)
    p_prep.add_argument("--maxsim-tokens-npy", default=None)
    p_prep.add_argument("--maxsim-queries-npy", default=None)
    p_prep.add_argument("--qrels-json", default=None)
    p_prep.set_defaults(func=_cmd_prepare)

    # 3. run-vpack
    p_vp = sub.add_parser("run-vpack", help="Run vpack / Compact / IVFPQ4D / MaxSim arms (project .venv).")
    p_vp.add_argument("--data-dir", required=True, help="Prepared dataset bundle directory.")
    p_vp.add_argument("--jsonl-out", required=True, help="JSONL output path.")
    p_vp.add_argument("--overwrite", action="store_true", help="Overwrite existing JSONL instead of appending.")
    p_vp.add_argument("--preset", default="smoke", choices=vp.VALID_PRESETS)
    p_vp.add_argument("--threads", type=int, default=0, help="Matched thread count (0 = P-cores).")
    p_vp.add_argument("--cpu-backend", default="auto", help="CPU ISA backend (auto/neon/neon_i8mm/portable_cpp).")
    p_vp.add_argument("--metal", action="store_true", help="Also run use_metal=True arms.")
    p_vp.add_argument("--repeats", type=int, default=3, help="Timed repeats for batched queries.")
    p_vp.add_argument("--q1-samples", type=int, default=32, help="Distinct queries timed for Q=1 latency.")
    p_vp.add_argument("--no-maxsim", action="store_true")
    p_vp.add_argument("--no-filtered", action="store_true")
    p_vp.add_argument("--l5-max-docs", type=int, default=4096, help="Cap l5_r4 build N on CPU (0 = full corpus).")
    p_vp.set_defaults(func=_cmd_run_vpack)

    # 4. setup-peer-venv
    p_sv = sub.add_parser("setup-peer-venv", help="Create isolated peer venv and install arm64/x64 peer wheels.")
    p_sv.add_argument("--venv-dir", default=str(vp.DEFAULT_PEER_VENV_DIR))
    p_sv.add_argument("--python", default=None, help="Base Python interpreter for venv.")
    p_sv.add_argument("--timeout-sec", type=int, default=180)
    p_sv.add_argument("--packages", default=None, help="Optional comma-separated subset (e.g. faiss,usearch,sqlite_vec).")
    p_sv.set_defaults(func=_cmd_setup_peer_venv)

    # 5. run-peers
    p_pr = sub.add_parser("run-peers", help="Run peer adapters in isolated peer venv.")
    p_pr.add_argument("--data-dir", required=True)
    p_pr.add_argument("--jsonl-out", default=None)
    p_pr.add_argument("--overwrite", action="store_true")
    p_pr.add_argument("--preset", default="smoke", choices=vp.VALID_PRESETS)
    p_pr.add_argument("--threads", type=int, default=0)
    p_pr.add_argument("--repeats", type=int, default=3)
    p_pr.add_argument("--q1-samples", type=int, default=32)
    p_pr.add_argument("--engines", default=None, help="Comma-separated peer subset (faiss,usearch,turbovec,rabitqlib,sqlite_vec).")
    p_pr.add_argument("--venv-dir", default=str(vp.DEFAULT_PEER_VENV_DIR))
    p_pr.add_argument("--peer-python", default=None, help="Explicit peer venv python path.")
    p_pr.add_argument("--in-process", action="store_true", help="Run in current Python without delegating to peer venv.")
    p_pr.add_argument("--peer-worker-stdin", default=None, help=argparse.SUPPRESS)
    p_pr.add_argument("--batch-q", type=int, default=0, help=argparse.SUPPRESS)
    p_pr.set_defaults(func=_cmd_run_peers)

    # 6. abba
    p_ab = sub.add_parser("abba", help="Paired alternating A-B-B-A (>= 3 reps) comparison.")
    p_ab.add_argument("--data-dir", required=True)
    p_ab.add_argument("--arm-a", required=True, help="Arm A spec (e.g. vpack:pq4d_c16:R=50 or compact:binary_int8:R=100).")
    p_ab.add_argument("--arm-b", required=True, help="Arm B spec (e.g. vpack:gw1b_fwht:q4:R=50 or peer:faiss:pqfs:R=50).")
    p_ab.add_argument("--reps", type=int, default=3, help="Number of A-B-B-A cycles (>= 3).")
    p_ab.add_argument("--threads", type=int, default=0)
    p_ab.add_argument("--cpu-backend", default="auto")
    p_ab.add_argument("--batch-q", type=int, default=0, help="Query batch size (1 for Q=1, 0 = all prepared queries).")
    p_ab.add_argument("--recall-tol", type=float, default=0.01)
    p_ab.add_argument("--venv-dir", default=str(vp.DEFAULT_PEER_VENV_DIR))
    p_ab.add_argument("--peer-python", default=None)
    p_ab.add_argument("--json-out", default=None)
    p_ab.set_defaults(func=_cmd_abba)

    # 7. report
    p_rp = sub.add_parser("report", help="Merge JSONL + ABBA receipts into Pareto tables & website verdict.")
    p_rp.add_argument("--jsonl", nargs="+", required=True, help="One or more JSONL files from run-vpack / run-peers.")
    p_rp.add_argument("--abba-json", nargs="*", default=None, help="Optional ABBA JSON receipt files.")
    p_rp.add_argument("--targets", default="0.90,0.95,0.99", help="Comma-separated recall@10 targets.")
    p_rp.add_argument("--md-out", default=None, help="Markdown output path (stdout if omitted).")
    p_rp.add_argument("--json-out", default=None, help="Optional JSON summary output path.")
    p_rp.set_defaults(func=_cmd_report)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
