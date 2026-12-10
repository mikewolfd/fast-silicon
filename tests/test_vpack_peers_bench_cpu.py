"""Pure-CPU test suite for `scripts/bench_lib/vpack_peers.py` and `scripts/bench_vpack_peers.py` (`fs-vc72`)."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import sys
import types
from typing import Any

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
    payload = {
        "home": f"{home_str}/.cache/fast-silicon/peer-bench-venv",
        "repo": str(_REPO_ROOT / "scripts" / "bench_vpack_peers.py"),
        "host": f"node={host_str}",
        "nested": [fake_user_path, fake_tilde, "/home/bob/data.npy"],
    }
    clean = vp.sanitize_receipt_obj(payload)
    dumped = json.dumps(clean)
    assert home_str not in dumped
    assert ("/" + "Users" + "/alice_example") not in dumped
    assert "/home/bob" not in dumped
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

    # When peer leads on QPS (CPU-only rows), verdict must explicitly warn not to claim vpack beats FAISS
    cpu_only_rows = [r for r in rows if r["device"] == "cpu"]
    verdict_cpu = vp.build_website_verdict(cpu_only_rows, abba_receipts=(), target=0.95)
    assert "do not claim vpack is faster" in verdict_cpu.lower()

    # With defensible ABBA win + Metal lead, verdict cites ABBA-backed result
    abba_ok = {"arm_a": "vpack:metal", "arm_b": "faiss:pqfs", "reps": 3, "a_median_qps": 11000.0, "b_median_qps": 10500.0, "min_speedup_x": 1.03, "median_speedup_x": 1.05, "max_speedup_x": 1.07, "spread_pct": 3.8, "defensible_win": True}
    # Add a smaller N=2048 slice row and verify report separates N=2048 from N=20000 (strict apples-to-apples!)
    small_slice = {**_row("vpack", "l5_slice/R=20", 0.99, 99999.0, 356.0, 2406.0), "n_docs": 2048}
    rep_json, rep_md = vp.generate_report([*rows, small_slice], abba_receipts=[abba_ok])
    assert "## Metal vs CPU (NEON) Comparison" in rep_md
    assert "## Branch Delta" in rep_md
    assert "## Paired Alternating ABBA Verification" in rep_md
    assert "Backed by paired ABBA validation" in rep_json["website_verdict"]
    assert "l5_slice/R=20" not in rep_json["website_verdict"]
    assert any("N=20,000" in k for k in rep_json["pareto"])
    assert any("N=2,048" in k for k in rep_json["pareto"])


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
