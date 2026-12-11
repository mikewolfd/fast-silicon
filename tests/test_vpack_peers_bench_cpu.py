"""Pure-CPU test suite for `scripts/bench_lib/vpack_peers.py` and `scripts/bench_vpack_peers.py` (`fs-vc72`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import types
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_FAST_SHARED_SRC = _REPO_ROOT / "packages" / "fast-shared" / "src"
for _p in (_SCRIPTS_DIR, _FAST_SHARED_SRC):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bench_lib import vpack_peers as vp  # noqa: E402
import bench_vpack_peers as cli  # noqa: E402


REQUIRED_JSONL_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "engine",
        "config",
        "family",
        "device",
        "backend",
        "chip",
        "os_arch",
        "branch",
        "commit",
        "dataset",
        "n_docs",
        "dim",
        "batch_q",
        "threads",
        "k",
        "recall_at_10",
        "ndcg_at_10",
        "qps",
        "p50_ms",
        "p99_ms",
        "batch_p50_ms",
        "bytes_scanned_per_vec",
        "total_bytes_per_vec",
        "build_s",
        "peak_rss_mb",
        "status",
        "skip_reason",
        "params",
    }
)


def test_zero_mlx_import_guard() -> None:
    assert "mlx" not in sys.modules or sys.modules["mlx"] is None
    vp.assert_zero_mlx(allow_metal=False)


def test_sanitize_receipt_strips_home_host_repo_and_tilde() -> None:
    home_str = str(Path.home())
    host_str = socket.gethostname()
    fake_user_path = "/" + "Users" + "/alice_example/secret/file.npy"
    fake_tilde = "~" + "/Desktop/private.txt"
    fake_home_path = "/" + "home" + "/bob_example/data.npy"
    payload = {
        "home": f"{home_str}/.cache/fast-silicon/peer-bench-venv",
        "repo": str(_REPO_ROOT / "scripts" / "bench_vpack_peers.py"),
        "host": f"node={host_str}",
        "nested": [fake_user_path, fake_tilde, fake_home_path],
    }
    clean = vp.sanitize_receipt_obj(payload)
    dumped = json.dumps(clean)
    assert home_str not in dumped
    assert ("/" + "Users" + "/alice_example") not in dumped
    assert ("/" + "home" + "/bob_example") not in dumped
    assert ("~" + "/") not in dumped
    if len(host_str) >= 3:
        assert host_str not in dumped
    assert "$HOME" in clean["home"]
    assert "<REPO>" in clean["repo"]


def test_recall_and_ndcg_metrics() -> None:
    gt = np.asarray([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32)
    assert vp.recall_at_k(gt, gt, k=4) == 1.0
    half = np.asarray([[0, 1, 9, 8], [4, 5, 9, 8]], dtype=np.int32)
    assert vp.recall_at_k(half, gt, k=4) == 0.5
    with_sentinels = np.asarray([[0, -1, -1, -1], [4, 5, 6, 7]], dtype=np.int32)
    assert vp.recall_at_k(with_sentinels, gt, k=4) == 0.625

    qrels = {"0": {"0": 3.0, "1": 2.0, "2": 1.0}, "1": {"4": 3.0, "5": 1.0}}
    assert vp.ndcg_at_k(gt, qrels, k=4) == 1.0
    swapped = np.asarray([[2, 1, 0, 3], [5, 4, 6, 7]], dtype=np.int32)
    ndcg_swapped = vp.ndcg_at_k(swapped, qrels, k=4)
    assert ndcg_swapped is not None and 0.5 < ndcg_swapped < 1.0
    assert vp.ndcg_at_k(gt, None, k=4) is None


def test_prepare_synthetic_and_external_npy_bundles(tmp_path: Path) -> None:
    syn_dir = tmp_path / "syn"
    meta = vp.prepare_dataset(
        syn_dir,
        source="synthetic",
        n_docs=256,
        dim=128,
        n_queries=8,
        k=10,
        maxsim_docs=32,
        maxsim_tokens_per_doc=8,
        maxsim_dim=128,
        maxsim_queries=4,
        maxsim_q_toks=8,
    )
    assert meta["n_docs"] == 256
    assert meta["dim"] == 128
    assert meta["has_qrels"] is True
    assert meta["has_maxsim"] is True

    bundle = vp.load_dataset_bundle(syn_dir)
    assert bundle["corpus"].shape == (256, 128)
    assert bundle["queries"].shape == (8, 128)
    assert bundle["gt_ids"].shape == (8, 10)
    assert bundle["maxsim_tokens"].shape == (32 * 8, 128)
    assert bundle["doc_offsets"].shape == (33,)
    assert bundle["qrels"] is not None

    # Re-prepare via external --source npy and verify exact GT parity
    npy_dir = tmp_path / "ext_npy"
    meta2 = vp.prepare_dataset(
        npy_dir,
        source="npy",
        corpus_npy=syn_dir / "corpus.npy",
        queries_npy=syn_dir / "queries.npy",
        qrels_json=syn_dir / "qrels.json",
        n_docs=256,
        n_queries=8,
        k=10,
    )
    assert meta2["source"] == "npy"
    b2 = vp.load_dataset_bundle(npy_dir)
    np.testing.assert_array_equal(b2["gt_ids"], bundle["gt_ids"])
    np.testing.assert_allclose(b2["gt_scores"], bundle["gt_scores"], atol=1e-5)


def test_quick_settings_validator_full_matrix_and_table(tmp_path: Path) -> None:
    report = vp.run_quick_settings_validator(
        n_docs=256,
        dim=128,
        n_queries=4,
        k=10,
        l5_matrix_n=32,
        dense_filter_n=2560,
        maxsim_docs=32,
        maxsim_tokens_per_doc=8,
        maxsim_dim=128,
        maxsim_q_toks=8,
        use_metal=False,
    )
    vp.assert_zero_mlx(allow_metal=False)
    assert report["elapsed_s"] < 15.0
    assert report["summary"]["fail"] == 0

    cells = report["cells"]
    groups = {c["group"] for c in cells}
    expected_groups = {
        "vpack_dense",
        "l5_matrix",
        "cpu_backends",
        "compact_modes",
        "filtered_search",
        "ivfpq4d",
        "maxsim",
        "bytes_accounting",
        "negative_fail_closed",
    }
    assert expected_groups.issubset(groups)

    # All 12 L5 encoder x compand x alpha combinations validated
    l5_cells = [c for c in cells if c["group"] == "l5_matrix"]
    assert len(l5_cells) == 12
    assert all(c["status"] == "PASS" for c in l5_cells)

    # Exact fp32 recall@10 == 1.0000
    fp32_cells = [c for c in cells if c["group"] == "compact_modes" and c["name"] == "compact/fp32"]
    assert len(fp32_cells) == 1 and fp32_cells[0]["recall_at_10"] == 1.0

    # Zero leaked disallowed IDs on every filtered cell & filter_path recorded
    filt_cells = [c for c in cells if c["group"] == "filtered_search"]
    assert len(filt_cells) >= 20
    assert all(c["leaked_disallowed"] == 0 for c in filt_cells)
    assert all(c["filter_path"] for c in filt_cells)

    # All 4 window aggregations verified in MaxSim group
    ms_names = {c["name"] for c in cells if c["group"] == "maxsim"}
    for agg in ("maxsim", "hybrid", "top2_mean", "mean"):
        assert f"compact_windows/int8/agg={agg}" in ms_names
    assert any(n.startswith("ivf_maxsim/") for n in ms_names)

    # Scannable console table + leak-free JSON output
    table_txt = vp.format_validator_table(report)
    assert "VPack Quick Settings Validator" in table_txt
    assert "PASS=" in table_txt
    assert str(Path.home()) not in json.dumps(report)


def test_run_vpack_jsonl_schema_and_report(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    vp.prepare_dataset(
        data_dir,
        source="synthetic",
        n_docs=256,
        dim=128,
        n_queries=8,
        k=10,
        maxsim_docs=32,
        maxsim_tokens_per_doc=8,
        maxsim_dim=128,
        maxsim_queries=4,
        maxsim_q_toks=8,
    )
    jsonl_p = tmp_path / "vpack.jsonl"
    rows = vp.run_vpack_benchmarks(
        data_dir,
        jsonl_out=jsonl_p,
        preset="smoke",
        threads=2,
        repeats=2,
        q1_samples=4,
        l5_max_docs=64,
    )
    vp.assert_zero_mlx(allow_metal=False)
    loaded = vp.load_jsonl_rows([jsonl_p])
    assert len(loaded) == len(rows) and len(loaded) > 10
    for row in loaded:
        assert REQUIRED_JSONL_FIELDS.issubset(row.keys())
        assert row["status"] == "ok"
        assert row["threads"] == 2
        assert row["bytes_scanned_per_vec"] > 0
        assert row["total_bytes_per_vec"] >= row["bytes_scanned_per_vec"]
        assert str(Path.home()) not in json.dumps(row)

    # Both Q=1 and batched Q=8 present for dense arms, plus filtered and maxsim families
    families = {r["family"] for r in loaded}
    assert {"dense", "filtered", "maxsim"}.issubset(families)
    dense_bqs = {r["batch_q"] for r in loaded if r["family"] == "dense"}
    assert {1, 8}.issubset(dense_bqs)

    rep_json, rep_md = vp.generate_report(loaded)
    assert rep_json["counts"]["ok"] == len(loaded)
    assert "## Website Verdict" in rep_md
    assert "## Multi-Vector MaxSim Table" in rep_md
    assert str(Path.home()) not in rep_md


def test_recall_pareto_selection_and_honest_verdict() -> None:
    host = {"chip": "Apple M4 Pro", "os_arch": "Darwin/arm64", "branch": "main", "commit": "abc1234"}

    def _row(
        eng: str,
        cfg: str,
        r10: float,
        qps: float,
        sb: float,
        tb: float,
        *,
        device: str = "cpu",
        branch: str = "main",
        family: str = "dense",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        h = {**host, "branch": branch}
        return vp.make_benchmark_row(
            engine=eng,
            config=cfg,
            family=family,
            device=device,
            backend="neon" if device == "cpu" else "metal",
            host=h,
            dataset="nq_20k_1024d",
            n_docs=20000,
            dim=1024,
            batch_q=1000,
            threads=4,
            k=10,
            recall_at_10=r10,
            ndcg_at_10=0.88,
            qps=qps,
            p50_ms=1000.0 / qps,
            p99_ms=1200.0 / qps,
            batch_p50_ms=1000.0 * 1000.0 / qps,
            bytes_scanned_per_vec=sb,
            total_bytes_per_vec=tb,
            build_s=1.0,
            params=params or {},
        )

    rows = [
        _row("vpack", "pq4d/R=20", 0.91, 9000.0, 132.0, 2180.0, params={"codec": "pq4d_c16", "rerank_top_r": 20, "query_bits": 4}),
        _row("vpack", "pq4d/R=50", 0.96, 6500.0, 132.0, 2180.0, params={"codec": "pq4d_c16", "rerank_top_r": 50, "query_bits": 4}),
        _row("vpack", "pq4d/R=200", 0.992, 4200.0, 132.0, 2180.0, params={"codec": "pq4d_c16", "rerank_top_r": 200, "query_bits": 4}),
        _row("vpack", "pq4d/metal/R=50", 0.96, 11000.0, 132.0, 2180.0, device="metal", params={"codec": "pq4d_c16", "rerank_top_r": 50, "query_bits": 4}),
        _row("vpack", "pq4d/R=50", 0.96, 7800.0, 132.0, 2180.0, branch="dp/integration", params={"codec": "pq4d_c16", "rerank_top_r": 50, "query_bits": 4}),
        _row("faiss", "PQ256x4fs/R=50", 0.96, 10500.0, 128.0, 4224.0),
        _row("faiss", "FlatIP", 1.00, 1200.0, 4096.0, 4096.0),
        _row("sqlite_vec", "float", 1.00, 160.0, 4096.0, 4096.0),
    ]
    pareto = vp.extract_recall_pareto(rows, targets=(0.90, 0.95, 0.99), family="dense", batch_q=1000)
    # Fastest vpack clearing 0.95 is metal R=50 at 11000 QPS
    assert pareto["vpack"]["0.95"]["config"] == "pq4d/metal/R=50"
    assert pareto["vpack"]["0.99"]["config"] == "pq4d/R=200"
    assert pareto["faiss"]["0.95"]["config"] == "PQ256x4fs/R=50"
    assert pareto["faiss"]["0.99"]["config"] == "FlatIP"

    # Without ABBA receipt, verdict must NOT claim unverified speed win even if metal QPS > faiss
    verdict_no_abba = vp.build_website_verdict(rows, abba_receipts=(), target=0.95)
    assert "paired ABBA" in verdict_no_abba
    assert "do not claim cpu vpack is faster" in verdict_no_abba.lower()

    # When peer leads on QPS (CPU-only rows), verdict must explicitly warn not to claim CPU vpack beats FAISS
    cpu_only_rows = [r for r in rows if r["device"] == "cpu"]
    verdict_cpu = vp.build_website_verdict(cpu_only_rows, abba_receipts=(), target=0.95)
    assert "do not claim cpu vpack is faster" in verdict_cpu.lower()

    # With defensible ABBA win + Metal lead, verdict cites ABBA-backed Metal result separately (never "matched thread count" for Metal)
    abba_ok = {
        "arm_a": "vpack:metal",
        "arm_b": "faiss:pqfs",
        "reps": 3,
        "arm_a_recall_at_10": 0.96,
        "arm_b_recall_at_10": 0.96,
        "a_median_qps": 11000.0,
        "b_median_qps": 10500.0,
        "min_speedup_x": 1.03,
        "median_speedup_x": 1.05,
        "max_speedup_x": 1.07,
        "spread_pct": 3.8,
        "defensible_win": True,
        "meta": {"chip": "Apple M4 Pro", "dataset": "nq_20k_1024d", "n_docs": 20000, "batch_q": 1000, "threads": 4},
    }
    # Add a smaller N=2048 slice row and verify report separates N=2048 from N=20000 (strict apples-to-apples!)
    small_slice = {**_row("vpack", "l5_slice/R=20", 0.99, 99999.0, 356.0, 2406.0), "n_docs": 2048}
    rep_json, rep_md = vp.generate_report([*rows, small_slice], abba_receipts=[abba_ok])
    assert "## Metal vs CPU (NEON) Comparison" in rep_md
    assert "## Branch Delta" in rep_md
    assert "## Paired Alternating ABBA Verification" in rep_md
    assert "backed by paired abba validation" in rep_json["website_verdict"].lower()
    assert "metal gpu (non-cpu accelerator)" in rep_json["website_verdict"].lower()
    assert "l5_slice/R=20" not in rep_json["website_verdict"]
    assert any("N=20,000" in k for k in rep_json["pareto"])
    assert any("N=2,048" in k for k in rep_json["pareto"])
    # Pareto table separates CPU and Metal so Metal never hides CPU vpack
    full_pareto_key = next(k for k in rep_json["pareto"] if "N=20,000" in k)
    assert "vpack|cpu" in rep_json["pareto"][full_pareto_key]
    assert "vpack|metal" in rep_json["pareto"][full_pareto_key]
    assert "| Engine | Device | Target R@10 |" in rep_md


def test_paired_abba_statistics_and_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reps >= 3"):
        vp.run_paired_abba("a", lambda: {"qps": 10.0, "p50_ms": 100.0}, "b", lambda: {"qps": 5.0, "p50_ms": 200.0}, reps=2)

    order_log: list[str] = []
    a_vals = iter([200.0, 210.0, 220.0, 230.0, 240.0, 250.0, 260.0])
    b_vals = iter([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0])

    def fn_a() -> dict[str, float]:
        order_log.append("A")
        q = next(a_vals)
        return {"qps": q, "p50_ms": 1000.0 / q}

    def fn_b() -> dict[str, float]:
        order_log.append("B")
        q = next(b_vals)
        return {"qps": q, "p50_ms": 1000.0 / q}

    res = vp.run_paired_abba("armA", fn_a, "armB", fn_b, reps=3, warmup=True, arm_a_recall=0.96, arm_b_recall=0.95)
    # Warmup: A, B; then 3 reps of A, B, B, A
    assert order_log == ["A", "B", "A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B", "A"]
    assert res["reps"] == 3
    assert res["min_speedup_x"] > 2.0
    assert res["min_speedup_x"] <= res["median_speedup_x"] <= res["max_speedup_x"]
    assert res["spread_pct"] > 0.0
    assert res["defensible_win"] is True

    # Recall regression blocks defensible_win even if faster
    res_bad_r = vp.run_paired_abba(
        "armA", lambda: {"qps": 500.0, "p50_ms": 2.0}, "armB", lambda: {"qps": 100.0, "p50_ms": 10.0},
        reps=3, warmup=False, arm_a_recall=0.80, arm_b_recall=0.95, recall_tol=0.01
    )
    assert res_bad_r["defensible_win"] is False

    # Live CLI abba subcommand on local vpack arms
    data_dir = tmp_path / "abba_data"
    vp.prepare_dataset(data_dir, source="synthetic", n_docs=256, dim=128, n_queries=8, k=10, include_maxsim=False)
    out_j = tmp_path / "abba.json"
    rc = cli.main(
        [
            "abba",
            "--data-dir",
            str(data_dir),
            "--arm-a",
            "vpack:pq4d_c16:R=20",
            "--arm-b",
            "vpack:gw1b_fwht:q4:R=20",
            "--reps",
            "3",
            "--threads",
            "2",
            "--json-out",
            str(out_j),
        ]
    )
    assert rc == 0
    abba_disk = json.loads(out_j.read_text(encoding="utf-8"))
    assert abba_disk["reps"] == 3
    assert len(abba_disk["pair_reps"]) == 3


def test_peer_adapters_missing_graceful_skip_and_mock_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "peer_data"
    vp.prepare_dataset(data_dir, source="synthetic", n_docs=128, dim=128, n_queries=6, k=10, include_maxsim=False)

    # 1. Missing all peers -> graceful status='skipped' rows for all 5 engines, never crashes
    monkeypatch.setattr(vp, "_try_import_peer", lambda name: (None, f"ModuleNotFoundError: No module named '{name}'"))
    jsonl_skip = tmp_path / "peers_skip.jsonl"
    skip_rows = vp.run_peer_benchmarks(data_dir, jsonl_out=jsonl_skip, preset="smoke", threads=2)
    assert len(skip_rows) == 5
    assert {r["engine"] for r in skip_rows} == {"faiss", "usearch", "turbovec", "rabitqlib", "sqlite_vec"}
    assert all(r["status"] == "skipped" and r["skip_reason"] for r in skip_rows)

    # 2. Mock peer adapters (faiss + turbovec + rabitqlib) -> produce valid status='ok' JSONL rows
    class _MockFlatIP:
        def __init__(self, d: int) -> None:
            self.d = d
            self.vecs: np.ndarray | None = None

        def add(self, x: np.ndarray) -> None:
            self.vecs = np.asarray(x, dtype=np.float32)

        def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
            assert self.vecs is not None
            ids, sc = vp.compute_exact_fp32_topk(self.vecs, q, k=k)
            return sc, ids.astype(np.int64)

    mock_faiss = types.SimpleNamespace(
        METRIC_INNER_PRODUCT=0,
        omp_set_num_threads=lambda n: None,
        IndexFlatIP=_MockFlatIP,
    )

    class _MockTurbo:
        def __init__(self, dim: int, bit_width: int = 4) -> None:
            self.dim = dim
            self.bit_width = bit_width
            self.vecs: np.ndarray | None = None

        def calibrate(self, sample: np.ndarray) -> None:
            pass

        def add(self, x: np.ndarray) -> None:
            self.vecs = np.asarray(x, dtype=np.float32)

        def prepare(self) -> None:
            pass

        def to_bytes(self) -> bytes:
            assert self.vecs is not None
            return b"\x00" * (self.vecs.shape[0] * (self.dim * self.bit_width // 8 + 16))

        def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
            assert self.vecs is not None
            ids, sc = vp.compute_exact_fp32_topk(self.vecs, q, k=k)
            return sc, ids.astype(np.int64)

    mock_tv = types.SimpleNamespace(TurboQuantIndex=_MockTurbo)

    class _MockRabitqIvf:
        def __init__(self, dim: int, nlist: int, *, nbits: int = 4, metric: str = "ip", seed: int = 0) -> None:
            self.vecs: np.ndarray | None = None

        def train(self, x: np.ndarray, *, num_threads: int = 1) -> None:
            pass

        def add(self, x: np.ndarray, *, num_threads: int = 1) -> None:
            self.vecs = np.asarray(x, dtype=np.float32)

        def search(self, q: np.ndarray, k: int, *, nprobe: int = 4, num_threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
            assert self.vecs is not None
            ids, sc = vp.compute_exact_fp32_topk(self.vecs, q, k=k)
            return ids.astype(np.int64), 1.0 - sc

    mock_rbq = types.SimpleNamespace(IvfIndex=_MockRabitqIvf)

    mock_map = {"faiss": mock_faiss, "turbovec": mock_tv, "rabitqlib": mock_rbq}
    monkeypatch.setattr(
        vp,
        "_try_import_peer",
        lambda name: (mock_map[name], None) if name in mock_map else (None, "not mocked"),
    )
    jsonl_ok = tmp_path / "peers_mock.jsonl"
    mock_rows = vp.run_peer_benchmarks(
        data_dir,
        jsonl_out=jsonl_ok,
        preset="smoke",
        threads=2,
        repeats=2,
        q1_samples=4,
        engines=("faiss", "turbovec", "rabitqlib"),
    )
    ok_rows = [r for r in mock_rows if r["status"] == "ok"]
    assert {r["engine"] for r in ok_rows} == {"faiss", "turbovec", "rabitqlib"}
    assert all(r["recall_at_10"] == 1.0 for r in ok_rows)
    assert all(REQUIRED_JSONL_FIELDS.issubset(r.keys()) for r in ok_rows)


def test_cli_zero_fast_shared_isolation_subprocess(tmp_path: Path) -> None:
    """P0-1: Loading bench_vpack_peers.py or running run-peers must NEVER import fast_shared or bench_lib."""
    data_dir = tmp_path / "iso_data"
    vp.prepare_dataset(data_dir, source="synthetic", n_docs=64, dim=128, n_queries=4, k=10, include_maxsim=False)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    probe_script = (
        "import importlib.util, json, sys\n"
        f"spec = importlib.util.spec_from_file_location('cli_mod', {str(_SCRIPTS_DIR / 'bench_vpack_peers.py')!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "rc = mod.main(['run-peers', '--in-process', '--engines', 'sqlite_vec', '--data-dir', "
        f"{str(data_dir)!r}, '--threads', '2'])\n"
        "out = {\n"
        "  'rc': rc,\n"
        "  'has_fast_shared': any(k == 'fast_shared' or k.startswith('fast_shared.') for k in sys.modules),\n"
        "  'has_bench_lib_pkg': 'bench_lib' in sys.modules,\n"
        "  'has_mlx': any(k == 'mlx' or k.startswith('mlx.') for k in sys.modules),\n"
        "}\n"
        "print('PROBE_JSON:' + json.dumps(out))\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe_script], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}\n{proc.stdout}"
    marker_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE_JSON:")]
    assert marker_lines, f"Missing PROBE_JSON in output: {proc.stdout}"
    info = json.loads(marker_lines[-1].split("PROBE_JSON:", 1)[1])
    assert info["rc"] == 0
    assert info["has_fast_shared"] is False
    assert info["has_bench_lib_pkg"] is False
    assert info["has_mlx"] is False


def test_recall_and_ndcg_short_prediction_width() -> None:
    """P1-4: pred.shape[1] < k must NOT inflate recall@k or nDCG@k to 1.0."""
    gt = np.asarray([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=np.int32)
    pred_1 = np.asarray([[0]], dtype=np.int32)
    assert vp.recall_at_k(pred_1, gt, k=10) == pytest.approx(0.1, abs=1e-6)

    qrels = {"0": {"0": 1.0, "1": 1.0, "2": 1.0, "3": 1.0}}
    ndcg_short = vp.ndcg_at_k(pred_1, qrels, k=4)
    expected_idcg = sum(1.0 / np.log2(r + 2.0) for r in range(4))
    assert ndcg_short is not None
    assert ndcg_short == pytest.approx(1.0 / expected_idcg, abs=1e-4)
    assert ndcg_short < 0.5


def test_check_finite_ordered_results_rejects_empty_and_duplicates() -> None:
    """P1-2: Reject all-(-1), insufficient valid IDs, and per-row duplicate valid IDs."""
    # All -1 must fail when min_valid >= 1
    ok_empty, msg_empty = vp._check_finite_ordered_results(
        np.asarray([[-1, -1, -1]], dtype=np.int32),
        np.asarray([[-1e30, -1e30, -1e30]], dtype=np.float32),
        n_items=100,
        k=3,
        min_valid=1,
    )
    assert ok_empty is False and "valid IDs" in msg_empty

    # Allowed when min_valid=0 (e.g. empty filter)
    ok_zero, _ = vp._check_finite_ordered_results(
        np.asarray([[-1, -1, -1]], dtype=np.int32),
        np.asarray([[-1e30, -1e30, -1e30]], dtype=np.float32),
        n_items=100,
        k=3,
        min_valid=0,
    )
    assert ok_zero is True

    # Fewer valid IDs than min_valid must fail
    ok_few, msg_few = vp._check_finite_ordered_results(
        np.asarray([[5, -1, -1]], dtype=np.int32),
        np.asarray([[0.9, -1e30, -1e30]], dtype=np.float32),
        n_items=100,
        k=3,
        min_valid=3,
    )
    assert ok_few is False and "valid IDs" in msg_few

    # Duplicate valid IDs in a row must fail
    ok_dup, msg_dup = vp._check_finite_ordered_results(
        np.asarray([[7, 7, 2]], dtype=np.int32),
        np.asarray([[0.9, 0.8, 0.7]], dtype=np.float32),
        n_items=100,
        k=3,
        min_valid=3,
    )
    assert ok_dup is False and "duplicate" in msg_dup

    # Valid distinct ordered IDs pass
    ok_good, _ = vp._check_finite_ordered_results(
        np.asarray([[7, 4, 2]], dtype=np.int32),
        np.asarray([[0.9, 0.8, 0.7]], dtype=np.float32),
        n_items=100,
        k=3,
        min_valid=3,
    )
    assert ok_good is True


def test_vpack_cpu_search_with_threads_pads_when_n_lt_k(monkeypatch: pytest.MonkeyPatch) -> None:
    """P2-5: R=0 and R>0 both pad to width k with -1 when n_vecs < k."""
    from fast_shared import cpu_kernels as ck  # noqa: PLC0415
    from fast_shared import vpack_compressed as vp_mod  # noqa: PLC0415
    from fast_shared.vpack_compressed import CompressedVPackIndex  # noqa: PLC0415

    rng = np.random.default_rng(7)
    vecs = vp_mod.l2_normalize_f32(rng.standard_normal((4, 128)).astype(np.float32))
    q = vp_mod.l2_normalize_f32(rng.standard_normal((2, 128)).astype(np.float32))
    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", include_rerank_fp16=True, use_metal=False)
    expected_ids, expected_scores = idx.search_dense(q, k=10, rerank_top_r=10, use_metal=False, query_bits=4)
    rerank = Mock(wraps=ck.rerank_dense_fp16_candidates_fast)
    monkeypatch.setattr(ck, "rerank_dense_fp16_candidates_fast", rerank)

    ids0, sc0 = vp._vpack_cpu_search_with_threads(
        idx, q, k=10, rerank_top_r=0, query_bits=4, fastscan=True, cpu_backend="auto", max_threads=2, ck_mod=ck, vp_mod=vp_mod
    )
    ids_r, sc_r = vp._vpack_cpu_search_with_threads(
        idx, q, k=10, rerank_top_r=10, query_bits=4, fastscan=True, cpu_backend="auto", max_threads=2, ck_mod=ck, vp_mod=vp_mod
    )
    assert ids0.shape == (2, 10) and sc0.shape == (2, 10)
    assert ids_r.shape == (2, 10) and sc_r.shape == (2, 10)
    assert np.all(ids0[:, :4] >= 0) and np.all(ids0[:, 4:] == -1)
    assert np.all(ids_r[:, :4] >= 0) and np.all(ids_r[:, 4:] == -1)
    rerank.assert_called_once()
    assert rerank.call_args.args[2].shape == (2, 4)
    assert rerank.call_args.kwargs == {"k": 10, "cpu_backend": "auto", "max_threads": 2}
    np.testing.assert_array_equal(ids_r, expected_ids)
    np.testing.assert_allclose(sc_r, expected_scores, atol=1e-6, rtol=0)


def test_abba_spec_parsing_and_fail_closed() -> None:
    """P1-3: Parse positional q1/q4 tokens accurately and fail closed on unknown tokens/modes."""
    kind, p_q1 = vp._parse_local_vpack_spec("vpack:gw1b_fwht:q1:R=50")
    assert kind == "vpack" and p_q1["codec"] == "gw1b_fwht" and p_q1["query_bits"] == 1 and p_q1["rerank_top_r"] == 50

    _, p_m = vp._parse_local_vpack_spec("vpack:pq4d_c16:nofastscan:metal:R=0")
    assert p_m["codec"] == "pq4d_c16" and p_m["fastscan"] is False and p_m["use_metal"] is True and p_m["rerank_top_r"] == 0

    for bad_local in (
        "vpack:gw1b_fwht:bogus_tok",
        "vpack:gw1b_fwht:q2:R=10",
        "vpack:gw1b_fwht:q1:q=4",
        "vpack:pq4d_c16:unknown_key=1",
        "vpack:pq4d_c16:enc=B2_1x1",
        "compact:int8:extra_tok",
        "compact:bogus_mode",
        "ivfpq4d:extra_tok",
        "ivfpq4d:bad_key=5",
        "numpy:extra",
    ):
        with pytest.raises(ValueError):
            vp._parse_local_vpack_spec(bad_local)

    # Live q1 vs q4 build_local_vpack_arm check
    corpus, queries, _, _ = vp.make_clustered_vectors(128, 128, n_queries=8, seed=19)
    gt_ids, _ = vp.compute_exact_fp32_topk(corpus, queries, k=10)
    fn1, r1, cl1 = vp.build_local_vpack_arm("vpack:gw1b_fwht:q1:R=0", corpus, queries, gt_ids, k=10, threads=2)
    fn4, r4, cl4 = vp.build_local_vpack_arm("vpack:gw1b_fwht:q4:R=0", corpus, queries, gt_ids, k=10, threads=2)
    try:
        assert 0.0 <= r1 <= 1.0 and 0.0 <= r4 <= 1.0
        assert r4 >= r1 - 0.15  # 4-bit asymmetric query is generally >= 1-bit symmetric
        assert fn1()["qps"] > 0 and fn4()["qps"] > 0
    finally:
        cl1()
        cl4()

    # Peer ABBA spec parser: valid specs + fail-closed invalid FAISS/USearch/TurboVec/RaBitQ specs
    eng, cfg = vp._parse_peer_abba_spec("peer:faiss:ivfpqfs:nl=64:np=8")
    assert eng == "faiss" and cfg["mode"] == "ivfpqfs" and cfg["nlist"] == 64 and cfg["nprobe"] == 8
    eng_u, cfg_u = vp._parse_peer_abba_spec("peer:usearch:b1:ef=32")
    assert eng_u == "usearch" and cfg_u == {"dtype": "b1", "ef": 32}
    eng_t, cfg_t = vp._parse_peer_abba_spec("peer:turbovec:2")
    assert eng_t == "turbovec" and cfg_t == {"bits": 2}

    for bad_peer in (
        "peer:faiss:ivfflat",
        "peer:faiss:pqfs:bogus=1",
        "peer:usearch:int4",
        "peer:usearch:b1:bad=1",
        "peer:turbovec:8",
        "peer:rabitqlib:extra_pos",
        "peer:unknown_engine:x",
    ):
        with pytest.raises(ValueError):
            vp._parse_peer_abba_spec(bad_peer)


def test_verdict_strict_abba_matching_and_report_join_keys() -> None:
    """P1-5 & P2-3: Reject inverted/mismatched ABBA, gate MaxSim recall, guard None formatting, fix join keys."""
    def _mk(
        eng: str,
        cfg: str,
        r10: float | None,
        qps: float,
        *,
        chip: str = "Apple M4 Pro",
        ds: str = "nq_20k",
        branch: str = "main",
        device: str = "cpu",
        family: str = "dense",
        threads: int = 4,
        batch_q: int = 100,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return vp.make_benchmark_row(
            engine=eng,
            config=cfg,
            family=family,
            device=device,
            backend="neon" if device == "cpu" else "metal",
            host={"chip": chip, "os_arch": "Darwin/arm64", "branch": branch, "commit": "abc1234"},
            dataset=ds,
            n_docs=20000,
            dim=1024,
            batch_q=batch_q,
            threads=threads,
            k=10,
            recall_at_10=r10,
            ndcg_at_10=None,
            qps=qps,
            p50_ms=1000.0 / max(qps, 1.0),
            p99_ms=1200.0 / max(qps, 1.0),
            batch_p50_ms=1000.0 * batch_q / max(qps, 1.0),
            bytes_scanned_per_vec=132.0,
            total_bytes_per_vec=2180.0,
            build_s=1.0,
            params=params or {},
        )

    rows = [
        _mk("vpack", "pq4d/R=50", 0.96, 12000.0, params={"codec": "pq4d_c16", "rerank_top_r": 50, "query_bits": 4}),
        _mk("faiss", "PQ256x4fs/R=50", 0.96, 10000.0),
        # Low-recall fast MaxSim should NOT be cited; accurate slower MaxSim SHOULD be cited
        _mk("numpy_exact", "maxsim_exact", 1.0, 10.0, family="maxsim", batch_q=1),
        _mk("vpack", "maxsim/low_recall", 0.40, 9999.0, family="maxsim", batch_q=1),
        _mk("vpack", "maxsim/good_recall", 0.92, 250.0, family="maxsim", batch_q=1),
    ]

    # 1. Inverted ABBA (arm_a=peer:faiss, arm_b=vpack) MUST NOT certify native win
    inverted_abba = {
        "arm_a": "peer:faiss:pqfs:R=50",
        "arm_b": "vpack:pq4d_c16:R=50",
        "reps": 3,
        "arm_a_recall_at_10": 0.96,
        "arm_b_recall_at_10": 0.96,
        "a_median_qps": 15000.0,
        "b_median_qps": 12000.0,
        "min_speedup_x": 1.20,
        "median_speedup_x": 1.25,
        "max_speedup_x": 1.30,
        "spread_pct": 8.0,
        "defensible_win": True,
        "meta": {"chip": "Apple M4 Pro", "dataset": "nq_20k", "n_docs": 20000, "batch_q": 100, "threads": 4},
    }
    v_inv = vp.build_website_verdict(rows, abba_receipts=[inverted_abba], target=0.95)
    assert "backed by paired abba" not in v_inv.lower()
    assert "matched paired abba" in v_inv.lower()

    # 2. Mismatched peer engine ABBA (usearch instead of faiss) MUST NOT certify win over faiss
    wrong_peer_abba = {**inverted_abba, "arm_a": "vpack:pq4d_c16:R=50", "arm_b": "peer:usearch:f16:ef=64"}
    v_wrong_peer = vp.build_website_verdict(rows, abba_receipts=[wrong_peer_abba], target=0.95)
    assert "backed by paired abba" not in v_wrong_peer.lower()

    # 3. Mismatched chip ABBA MUST NOT certify win
    wrong_chip_abba = {
        **inverted_abba,
        "arm_a": "vpack:pq4d_c16:R=50",
        "arm_b": "peer:faiss:pqfs:R=50",
        "meta": {"chip": "Apple M5 Max", "dataset": "nq_20k", "n_docs": 20000, "batch_q": 100, "threads": 4},
    }
    v_wrong_chip = vp.build_website_verdict(rows, abba_receipts=[wrong_chip_abba], target=0.95)
    assert "backed by paired abba" not in v_wrong_chip.lower()

    # 3b. P1-2 loopholes: low recall, empty meta, reps < 3, and Metal-vs-1T-FAISS against 4T FAISS MUST fail closed!
    good_cpu_abba = {**inverted_abba, "arm_a": "vpack:pq4d_c16:R=50", "arm_b": "peer:faiss:pqfs:R=50"}
    low_recall_abba = {**good_cpu_abba, "arm_a_recall_at_10": 0.80, "arm_b_recall_at_10": 0.80}
    empty_meta_abba = {**good_cpu_abba, "meta": {}}
    two_reps_abba = {**good_cpu_abba, "reps": 2}
    for bad_abba in (low_recall_abba, empty_meta_abba, two_reps_abba):
        v_bad = vp.build_website_verdict(rows, abba_receipts=[bad_abba], target=0.95)
        assert "backed by paired abba" not in v_bad.lower()

    # Metal-vs-1T-FAISS ABBA must NOT certify Metal beating 4T FAISS!
    metal_rows_slice = [
        _mk("vpack", "pq4d/R=50", 0.96, 8000.0, params={"codec": "pq4d_c16", "rerank_top_r": 50, "query_bits": 4}),
        _mk("vpack", "pq4d/metal/R=50", 0.96, 15000.0, device="metal", params={"codec": "pq4d_c16", "rerank_top_r": 50, "query_bits": 4}),
        _mk("faiss", "PQ256x4fs/R=50", 0.96, 10000.0, threads=4),
    ]
    metal_1t_abba = {
        **good_cpu_abba,
        "arm_a": "vpack:pq4d_c16:metal = 1:R=50",
        "arm_b": "peer:faiss:pqfs:R=50",
        "meta": {"chip": "Apple M4 Pro", "dataset": "nq_20k", "n_docs": 20000, "batch_q": 100, "threads": 1},
    }
    assert vp._parse_abba_arm_engine_and_device("vpack:pq4d_c16:metal = 1:R=50") == ("vpack", "metal")
    v_m1t = vp.build_website_verdict(metal_rows_slice, abba_receipts=[metal_1t_abba], target=0.95)
    assert "backed by paired abba" not in v_m1t.lower()
    metal_4t_abba = {**metal_1t_abba, "meta": {**metal_1t_abba["meta"], "threads": 4}}
    v_m4t = vp.build_website_verdict(metal_rows_slice, abba_receipts=[metal_4t_abba], target=0.95)
    assert "backed by paired abba validation" in v_m4t.lower()

    # 4. Matched CPU ABBA certifies CPU win AND MaxSim cites good_recall (NOT low_recall!)
    v_good = vp.build_website_verdict(rows, abba_receipts=[good_cpu_abba], target=0.95)
    assert "backed by paired abba validation" in v_good.lower()
    assert "at matched thread count (threads=4)" in v_good.lower()
    assert "maxsim/good_recall" in v_good
    assert "maxsim/low_recall" not in v_good

    # 4b. Unmatched Metal vs CPU dense rows must NOT emit an empty Metal-vs-CPU heading
    unmatched_metal = [
        _mk("vpack", "pq4d/R=50", 0.96, 12000.0, params={"codec": "pq4d_c16", "rerank_top_r": 50, "query_bits": 4}),
        _mk("vpack", "e8/metal/R=0", 0.90, 9000.0, device="metal", params={"codec": "e8_2b", "rerank_top_r": 0, "query_bits": 4}),
    ]
    _, md_unmatched = vp.generate_report(unmatched_metal)
    assert "## Metal vs CPU (NEON) Comparison" not in md_unmatched

    # 5. Report formatting handles None recall_at_10, L5 Metal-vs-CPU matching, and full Branch Delta join key
    extra_rows = [
        _mk("vpack", "l5/B2_1x1/none/1a/R=50", 0.96, 5000.0, params={"codec": "l5_r4", "rerank_top_r": 50, "query_bits": 4, "l5_encoder": "B2_1x1", "l5_compand_mode": "none", "l5_alpha_mode": "1a"}),
        _mk("vpack", "l5/B2_1x1/none/1a/metal/R=50", None, 9000.0, device="metal", params={"codec": "l5_r4", "rerank_top_r": 50, "query_bits": 4, "l5_encoder": "B2_1x1", "l5_compand_mode": "none", "l5_alpha_mode": "1a"}),
        _mk("vpack", "l5/B2_4x2/dg_55_75/4a/R=50", 0.97, 4500.0, params={"codec": "l5_r4", "rerank_top_r": 50, "query_bits": 4, "l5_encoder": "B2_4x2", "l5_compand_mode": "dg_55_75", "l5_alpha_mode": "4a"}),
        _mk("vpack", "pq4d/R=50", 0.96, 13000.0, branch="feat", params={"codec": "pq4d_c16", "rerank_top_r": 50, "query_bits": 4}),
        _mk("vpack", "pq4d/R=50", 0.96, 15000.0, chip="Apple M5 Max", branch="main", params={"codec": "pq4d_c16", "rerank_top_r": 50, "query_bits": 4}),
        _mk("vpack", "pq4d/R=50", 0.96, 16000.0, chip="Apple M5 Max", branch="feat", params={"codec": "pq4d_c16", "rerank_top_r": 50, "query_bits": 4}),
        _mk("compact", "int8/filtered50", None, 4000.0, family="filtered", params={"leaked_disallowed": 0}),
        _mk("vpack", "maxsim/none_recall", None, 100.0, family="maxsim", batch_q=1),
    ]
    _, md = vp.generate_report([*rows, *extra_rows], abba_receipts=[good_cpu_abba])
    assert "`l5_r4/B2_1x1/none/1a`" in md
    assert "| Apple M4 Pro |" in md and "| Apple M5 Max |" in md
    assert "| - |" in md


def test_usearch_b1_sqlite_vec_mocks_and_explicit_peer_python_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-6, P2-1, P2-2, P2-4: Verify usearch b1 bit-packing inside search, sqlite_vec cosine + threads, and explicit --peer-python fail-closed."""
    data_dir = tmp_path / "peer_mock2"
    vp.prepare_dataset(data_dir, source="synthetic", n_docs=64, dim=128, n_queries=6, k=10, include_maxsim=False)

    # 1. Explicit nonexistent --peer-python must fail closed with FileNotFoundError
    with pytest.raises(FileNotFoundError):
        cli.main(["run-peers", "--data-dir", str(data_dir), "--peer-python", str(tmp_path / "no_such_python")])

    # 2. Mock usearch verifying b1 uses metric='hamming' and receives packed uint8 [Q, D//8] inside search()
    search_dtypes_seen: list[tuple[str, Any, tuple[int, ...]]] = []

    class _MockUSearchIndex:
        def __init__(self, *, ndim: int, metric: str, dtype: str, connectivity: int = 16, expansion_add: int = 64) -> None:
            self.ndim = ndim
            self.metric = metric
            self.dtype = dtype
            self.expansion_search = 32
            self.memory_usage = 64 * ndim
            self.vecs: np.ndarray | None = None

        def add(self, keys: np.ndarray, vecs: np.ndarray, *, threads: int = 1) -> None:
            if self.dtype == "b1":
                assert self.metric == "hamming"
                assert vecs.dtype == np.uint8 and vecs.shape[1] == self.ndim // 8
            self.vecs = np.asarray(vecs)

        def search(self, q: np.ndarray, k: int, *, threads: int = 1) -> Any:
            q_arr = np.asarray(q)
            search_dtypes_seen.append((self.dtype, q_arr.dtype, tuple(q_arr.shape)))
            if self.dtype == "b1":
                assert q_arr.dtype == np.uint8 and q_arr.shape[1] == self.ndim // 8
                # Exact Hamming match over packed bits
                assert self.vecs is not None
                xor = np.bitwise_xor(q_arr[:, None, :], self.vecs[None, :, :])
                dists = np.unpackbits(xor, axis=2).sum(axis=2)
                ids = np.argsort(dists, axis=1)[:, :k].astype(np.uint64)
            else:
                assert self.vecs is not None
                ids, _ = vp.compute_exact_fp32_topk(self.vecs.astype(np.float32), q_arr.astype(np.float32), k=k)
                ids = ids.astype(np.uint64)
            return types.SimpleNamespace(keys=ids)

    mock_usearch_pkg = types.ModuleType("usearch")
    mock_usearch_index = types.ModuleType("usearch.index")
    mock_usearch_index.Index = _MockUSearchIndex  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "usearch", mock_usearch_pkg)
    monkeypatch.setitem(sys.modules, "usearch.index", mock_usearch_index)

    # 3. Mock sqlite3 + sqlite_vec verifying distance_metric=cosine on float/int8 and requested threads with actual_threads=1
    created_sqls: list[str] = []

    class _FakeCursor:
        def __init__(self, rows: list[tuple[int]]) -> None:
            self._rows = rows

        def fetchall(self) -> list[tuple[int]]:
            return self._rows

    class _FakeConn:
        def __init__(self) -> None:
            self.vecs: list[np.ndarray] = []
            self.mode: str = "float"

        def enable_load_extension(self, flag: bool) -> None:
            pass

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
            if sql.startswith("CREATE VIRTUAL TABLE"):
                created_sqls.append(sql)
                if "int8[" in sql:
                    self.mode = "int8"
                elif "bit[" in sql:
                    self.mode = "bit"
                else:
                    self.mode = "float"
                return _FakeCursor([])
            blob, k_req = params
            if self.mode == "float":
                q = np.frombuffer(blob, dtype=np.float32)
                mat = np.vstack(self.vecs).astype(np.float32)
                scores = mat @ q
                top = np.argsort(-scores)[: int(k_req)]
            elif self.mode == "int8":
                q = np.frombuffer(blob, dtype=np.int8).astype(np.float32)
                mat = np.vstack(self.vecs).astype(np.float32)
                scores = mat @ q
                top = np.argsort(-scores)[: int(k_req)]
            else:
                q = np.frombuffer(blob, dtype=np.uint8)
                mat = np.vstack(self.vecs)
                dists = np.unpackbits(np.bitwise_xor(mat, q[None, :]), axis=1).sum(axis=1)
                top = np.argsort(dists)[: int(k_req)]
            return _FakeCursor([(int(i),) for i in top])

        def executemany(self, sql: str, rows_ins: list[tuple[int, bytes]]) -> None:
            dt = np.float32 if self.mode == "float" else (np.int8 if self.mode == "int8" else np.uint8)
            self.vecs = [np.frombuffer(b, dtype=dt).copy() for _, b in rows_ins]

        def close(self) -> None:
            pass

    mock_sqlite3 = types.ModuleType("sqlite3")
    mock_sqlite3.connect = lambda _: _FakeConn()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sqlite3", mock_sqlite3)
    mock_svec = types.SimpleNamespace(load=lambda conn: None)

    mock_map = {"usearch.index": mock_usearch_index, "sqlite_vec": mock_svec}
    monkeypatch.setattr(vp, "_try_import_peer", lambda name: (mock_map[name], None) if name in mock_map else (None, "no"))

    rows = vp.run_peer_benchmarks(data_dir, preset="smoke", threads=4, repeats=2, q1_samples=4, engines=("usearch", "sqlite_vec"))
    ok = [r for r in rows if r["status"] == "ok"]
    us_b1 = [r for r in ok if r["engine"] == "usearch" and r["config"].startswith("b1/")]
    sv_rows = [r for r in ok if r["engine"] == "sqlite_vec"]
    assert us_b1 and any(dt == "b1" and arr_dt == np.uint8 for dt, arr_dt, _ in search_dtypes_seen)
    assert len(sv_rows) == 3
    assert all(r["threads"] == 4 and r["params"]["actual_threads"] == 1 for r in sv_rows)
    assert any("float[128] distance_metric=cosine" in s for s in created_sqls)
    assert any("int8[128] distance_metric=cosine" in s for s in created_sqls)
    assert any("bit[128]" in s and "distance_metric" not in s for s in created_sqls)
    sv_float = next(r for r in sv_rows if r["config"] == "float")
    sv_int8 = next(r for r in sv_rows if r["config"] == "int8")
    assert sv_float["recall_at_10"] == 1.0
    assert sv_int8["recall_at_10"] >= 0.90


def test_cli_validate_quick_flag(tmp_path: Path) -> None:
    out_j = tmp_path / "val_quick.json"
    rc = cli.main(["validate", "--quick", "--json-out", str(out_j)])
    assert rc == 0
    rep = json.loads(out_j.read_text(encoding="utf-8"))
    assert rep["summary"]["fail"] == 0
    assert rep["config"]["n_docs"] == 256 and rep["config"]["dim"] == 128


def test_faiss_rabitq_qb_updated_on_index_and_abba_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-1 & P2-1: Verify rbq.qb is set on IndexRaBitQFastScan (both eval & ABBA worker), non-FastScan fallback uses IndexRefineSearchParameters, and k_factor >= 1."""
    import io

    data_dir = tmp_path / "rbq_data"
    vp.prepare_dataset(data_dir, source="synthetic", n_docs=64, dim=128, n_queries=6, k=10, include_maxsim=False)

    qb_seen_in_search: list[int] = []
    refine_k_factors_seen: list[float] = []
    refine_search_params_seen: list[Any] = []

    class _MockFlatIP:
        def __init__(self, d: int) -> None:
            self.vecs: np.ndarray | None = None

        def add(self, x: np.ndarray) -> None:
            self.vecs = np.asarray(x, dtype=np.float32)

        def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
            assert self.vecs is not None
            ids, sc = vp.compute_exact_fp32_topk(self.vecs, q, k=k)
            return sc, ids.astype(np.int64)

    class _MockRaBitQFastScan:
        def __init__(self, d: int, metric: int) -> None:
            self.qb = 8  # mimics faiss-cpu==1.16.1 default!
            self.vecs: np.ndarray | None = None

        def train(self, x: np.ndarray) -> None:
            pass

        def add(self, x: np.ndarray) -> None:
            self.vecs = np.asarray(x, dtype=np.float32)

        def search(self, q: np.ndarray, k: int, params: Any = None) -> tuple[np.ndarray, np.ndarray]:
            qb_seen_in_search.append(int(self.qb))
            assert self.vecs is not None
            ids, sc = vp.compute_exact_fp32_topk(self.vecs, q, k=k)
            return sc, ids.astype(np.int64)

    class _MockRefineFlat:
        def __init__(self, base: Any) -> None:
            self.base = base
            self.k_factor = 1.0

        def add(self, x: np.ndarray) -> None:
            self.base.add(x)

        def search(self, q: np.ndarray, k: int, params: Any = None) -> tuple[np.ndarray, np.ndarray]:
            refine_k_factors_seen.append(float(self.k_factor))
            refine_search_params_seen.append(params)
            if hasattr(self.base, "qb"):
                qb_seen_in_search.append(int(self.base.qb))
            assert self.base.vecs is not None
            ids, sc = vp.compute_exact_fp32_topk(self.base.vecs, q, k=k)
            return sc, ids.astype(np.int64)

    class _MockRaBitQSearchParams:
        def __init__(self) -> None:
            self.qb = 8

    class _MockRefineSearchParams:
        def __init__(self, *, k_factor: float = 1.0, base_index_params: Any = None) -> None:
            self.k_factor = k_factor
            self.base_index_params = base_index_params

    # 1. _build_and_eval_faiss_arms (preset="standard") must set rbq.qb=1, rbq.qb=4, and reset rbq.qb=4 before RefineFlat
    mock_faiss_fs = types.SimpleNamespace(
        METRIC_INNER_PRODUCT=0,
        omp_set_num_threads=lambda n: None,
        IndexFlatIP=_MockFlatIP,
        IndexRaBitQFastScan=_MockRaBitQFastScan,
        IndexRefineFlat=_MockRefineFlat,
        RaBitQSearchParameters=_MockRaBitQSearchParams,
        IndexRefineSearchParameters=_MockRefineSearchParams,
    )
    monkeypatch.setattr(vp, "_try_import_peer", lambda name: (mock_faiss_fs, None) if name == "faiss" else (None, "no"))
    rows = vp.run_peer_benchmarks(data_dir, preset="standard", threads=2, repeats=2, q1_samples=4, engines=("faiss",))
    ok = [r for r in rows if r["status"] == "ok"]
    assert 1 in qb_seen_in_search and 4 in qb_seen_in_search
    assert 8 not in qb_seen_in_search  # never left at faiss default qb=8!
    refine_rows = [r for r in ok if "RefineR=" in r["config"]]
    assert refine_rows and all(r["params"].get("qb") == 4 for r in refine_rows)

    # 2. run_persistent_peer_abba_worker on FastScan with qb=1 and 0 < r < k (r=5, k=10 -> k_factor must be 1.0, not 0.5!)
    qb_seen_in_search.clear()
    refine_k_factors_seen.clear()
    monkeypatch.setitem(sys.modules, "faiss", mock_faiss_fs)
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"cmd": "quit"}\n'))
    out_buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out_buf)
    vp.run_persistent_peer_abba_worker("peer:faiss:rabitq:qb=1:r=5", data_dir, threads=2, batch_q=4)
    assert qb_seen_in_search and all(q == 1 for q in qb_seen_in_search)
    assert refine_k_factors_seen and all(kf >= 1.0 for kf in refine_k_factors_seen)
    assert json.loads(out_buf.getvalue().strip())["event"] == "ready"

    # 3. Non-FastScan IndexRaBitQ (no .qb attr) uses IndexRefineSearchParameters(k_factor=..., base_index_params=sp)
    class _MockRaBitQNoAttr:
        def __init__(self, d: int, metric: int) -> None:
            self.vecs: np.ndarray | None = None

        def train(self, x: np.ndarray) -> None:
            pass

        def add(self, x: np.ndarray) -> None:
            self.vecs = np.asarray(x, dtype=np.float32)

        def search(self, q: np.ndarray, k: int, params: Any = None) -> tuple[np.ndarray, np.ndarray]:
            assert self.vecs is not None
            ids, sc = vp.compute_exact_fp32_topk(self.vecs, q, k=k)
            return sc, ids.astype(np.int64)

    refine_search_params_seen.clear()
    mock_faiss_nofs = types.SimpleNamespace(
        METRIC_INNER_PRODUCT=0,
        omp_set_num_threads=lambda n: None,
        IndexRaBitQ=_MockRaBitQNoAttr,
        IndexRefineFlat=_MockRefineFlat,
        RaBitQSearchParameters=_MockRaBitQSearchParams,
        IndexRefineSearchParameters=_MockRefineSearchParams,
    )
    monkeypatch.setitem(sys.modules, "faiss", mock_faiss_nofs)
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"cmd": "quit"}\n'))
    out_buf2 = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out_buf2)
    vp.run_persistent_peer_abba_worker("peer:faiss:rabitq:qb=2:r=20", data_dir, threads=2, batch_q=4)
    assert refine_search_params_seen
    rsp = refine_search_params_seen[0]
    assert isinstance(rsp, _MockRefineSearchParams)
    assert rsp.k_factor == 2.0 and rsp.base_index_params.qb == 2


def test_validator_nan_scores_fail_and_exceptions_record_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-3: Non-finite NaN scores must record FAIL (never WARN) and unhandled build exceptions must record FAIL without aborting."""
    from fast_shared import retrieval_index as ri  # noqa: PLC0415
    from fast_shared import vpack_compressed as vp_mod  # noqa: PLC0415

    # 1. Inject NaN into gw1b_4bq_score_dense_cpu and into score_compressed_maxsim for gw1b_fwht
    orig_gw4 = vp_mod.gw1b_4bq_score_dense_cpu
    monkeypatch.setattr(
        vp_mod,
        "gw1b_4bq_score_dense_cpu",
        lambda *a, **kw: np.full_like(orig_gw4(*a, **kw), np.nan),
    )

    orig_ms_score = ri.score_compressed_maxsim

    def _nan_gw_maxsim(idx: Any, *a: Any, **kw: Any) -> np.ndarray:
        out = orig_ms_score(idx, *a, **kw)
        if getattr(idx, "codec", "") == "gw1b_fwht":
            return np.full_like(out, np.nan)
        return out

    monkeypatch.setattr(ri, "score_compressed_maxsim", _nan_gw_maxsim)

    # 2. Inject failure in multi-window CompactRetrievalIndex build (doc_offsets is not None)
    orig_compact_cls = ri.CompactRetrievalIndex

    def _fail_multi_window(*a: Any, **kw: Any) -> Any:
        if kw.get("doc_offsets") is not None:
            raise RuntimeError("injected multi-window build failure")
        return orig_compact_cls(*a, **kw)

    monkeypatch.setattr(ri, "CompactRetrievalIndex", _fail_multi_window)

    rep = vp.run_quick_settings_validator(
        n_docs=256, dim=128, n_queries=4, k=10, l5_matrix_n=32, dense_filter_n=2560, maxsim_docs=32, maxsim_tokens_per_doc=8
    )
    by_name = {(c["group"], c["name"]): c for c in rep["cells"]}
    assert by_name[("vpack_dense", "gw1b_fwht/q4/fastscan_parity")]["status"] == "FAIL"
    assert by_name[("maxsim", "vpack_maxsim/gw1b_fwht/fastscan_parity")]["status"] == "FAIL"
    assert by_name[("maxsim", "compact_windows/fp32/build")]["status"] == "FAIL"
    assert by_name[("filtered_search", "compact_windows/int8/allow_mask")]["status"] == "FAIL"
    # Validation completed through Group 10 without aborting!
    assert any(c["group"] == "negative_fail_closed" for c in rep["cells"])


def test_abba_alias_conflicts_bounds_and_batch_q_clamp(tmp_path: Path) -> None:
    """P2-1 & P2-2: Reject conflicting short/long aliases, invalid bounds, and clamp _cmd_abba meta['batch_q']."""
    for bad_local in (
        "vpack:l5_r4:enc=B2_1x1:l5_encoder=B2_4x2",
        "vpack:l5_r4:cm=none:l5_compand_mode=dg_55_75",
        "vpack:l5_r4:am=1a:l5_alpha_mode=4a",
        "compact:int8:r=10:rerank_top_r=20",
        "ivfpq4d:nl=32:nlist=64",
        "ivfpq4d:np=4:nprobe=8",
        "ivfpq4d:rk=16:rerank_k=32",
    ):
        with pytest.raises(ValueError, match="Conflicting"):
            vp._parse_local_vpack_spec(bad_local)

    for bad_peer in (
        "peer:faiss:ivfpqfs:nl=32:nlist=64",
        "peer:faiss:ivfpqfs:np=4:nprobe=8",
        "peer:rabitqlib:nl=32:nlist=64",
        "peer:rabitqlib:np=4:nprobe=8",
        "peer:faiss:hnsw:ef=0",
        "peer:faiss:hnsw:m=0",
        "peer:faiss:pqfs:r=-1",
        "peer:faiss:ivfpqfs:nl=0",
        "peer:faiss:ivfpqfs:np=0",
        "peer:faiss:rabitq:qb=0",
        "peer:faiss:rabitq:r=-5",
        "peer:usearch:f16:ef=0",
        "peer:rabitqlib:nbits=0",
        "peer:rabitqlib:nl=0",
        "peer:rabitqlib:np=0",
    ):
        with pytest.raises(ValueError):
            vp._parse_peer_abba_spec(bad_peer)

    # P2-2: _cmd_abba clamps meta['batch_q'] to actual query count when --batch-q > n_queries
    data_dir = tmp_path / "clamp_data"
    vp.prepare_dataset(data_dir, source="synthetic", n_docs=128, dim=128, n_queries=6, k=10, include_maxsim=False)
    out_j = tmp_path / "abba_clamp.json"
    rc = cli.main(
        [
            "abba",
            "--data-dir",
            str(data_dir),
            "--arm-a",
            "vpack:pq4d_c16:R=20",
            "--arm-b",
            "vpack:gw1b_fwht:q4:R=20",
            "--reps",
            "3",
            "--threads",
            "2",
            "--batch-q",
            "9999",
            "--json-out",
            str(out_j),
        ]
    )
    assert rc == 0
    rec = json.loads(out_j.read_text(encoding="utf-8"))
    assert rec["meta"]["batch_q"] == 6
