"""CPU unit tests for Wave 1.0 Stream 1A substrate foundations (`fast_shared.bench` + `outcome_eval`)."""

from __future__ import annotations

import fcntl
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import warnings

import numpy as np
from PIL import Image
import pytest

import fast_shared.bench as bench_mod
from fast_shared.bench import (
    DEFAULT_GPU_LOCK_PATH,
    InsufficientUmaHeadroomError,
    SwapWindowInfo,
    gpu_validation_lock,
    resolve_hf_snapshot,
    resolve_package_home,
)
import fast_shared.outcome_eval as oe
from fast_shared.outcome_eval import (
    MIN_SEQUENTIAL_POOL_SIZE,
    PairedBettingEProcess,
    PairedBettingGateResult,
    agrapa_paired_gate,
    bb_edge_holm_gate,
    compute_clustered_paired_se,
    compute_embedding_parity,
    compute_paired_se,
    compute_per_file_kl,
    compute_shared_prefix_hit_rate,
    load_lockfile,
    load_puredocbench_en,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# 1. gpu_validation_lock: direct flock, SJF queue, re-entrancy, UMA guard, swap telemetry
# ---------------------------------------------------------------------------


def _is_flock_exclusively_held(path: Path) -> bool:
    fd = os.open(str(path), os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
    finally:
        os.close(fd)


@pytest.mark.parametrize("use_queue", [False, True])
def test_validation_lock_single_acquisition_no_deadlock_and_telemetry_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_queue: bool,
) -> None:
    # Verify default priority matches gpu_queue_lock normal priority (0, not background 1).
    assert inspect.signature(gpu_validation_lock).parameters["priority"].default == 0

    default_lock = tmp_path / f"default_{'q' if use_queue else 'd'}.lock"
    q_root = tmp_path / "queue_root"
    swap_seq = iter([512.0, 528.25])
    monkeypatch.setattr(bench_mod, "DEFAULT_GPU_LOCK_PATH", str(default_lock))
    monkeypatch.setattr(bench_mod, "read_host_swap_used_mib", lambda: next(swap_seq))
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_PATH", raising=False)

    with gpu_validation_lock(
        None,
        label="w10_test",
        min_free_mem_gib=4.0,
        use_queue=use_queue,
        est_sec=15.0,
        queue_root=q_root,
        free_mem_reader=lambda: 22.5,
        poll_sec=0.02,
    ) as info:
        assert isinstance(info, SwapWindowInfo)
        assert os.environ.get("M4_GPU_LOCK_HELD") == "1"
        assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
        assert os.path.realpath(str(default_lock)) in os.environ.get("FAST_SILICON_GPU_LOCK_PATH", "").split(os.pathsep)
        assert _is_flock_exclusively_held(default_lock) is True
        assert info["label"] == "w10_test"
        assert info["lock_path"] == str(default_lock)
        assert info["min_free_mem_gib"] == 4.0
        assert info["free_mem_gib_start"] == 22.5
        assert info["swap_start_mib"] == 512.0
        time.sleep(0.01)

    # Env vars restored, flock released, telemetry finalized with updated swap_end_mib/delta.
    assert "M4_GPU_LOCK_HELD" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_HELD" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_PATH" not in os.environ
    assert _is_flock_exclusively_held(default_lock) is False
    assert info["finalized"] is True
    assert info["hold_s"] >= 0.005
    assert info["swap_end_mib"] == 528.25
    assert info["swap_delta_mib"] == 16.25


@pytest.mark.parametrize(
    "env_key",
    ["M4_GPU_LOCK_HELD", "FAST_SILICON_GPU_LOCK_HELD"],
    ids=["legacy_lock_env", "canonical_lock_env"],
)
def test_validation_lock_reentrancy_both_env_vars_and_uma_guard_cpu(
    monkeypatch: pytest.MonkeyPatch,
    env_key: str,
) -> None:
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_PATH", raising=False)
    monkeypatch.setenv(env_key, "1")

    # Inherited on default lock (None or explicit DEFAULT_GPU_LOCK_PATH): yields None without re-locking.
    for lp in (None, DEFAULT_GPU_LOCK_PATH):
        headroom_calls = {"n": 0}

        def _reader() -> float:
            headroom_calls["n"] += 1
            return 18.0

        with gpu_validation_lock(lp, min_free_mem_gib=8.0, use_queue=True, free_mem_reader=_reader) as info:
            assert info is None
        assert headroom_calls["n"] == 1

    # Inherited lock still enforces UMA headroom failure!
    with pytest.raises(InsufficientUmaHeadroomError):
        with gpu_validation_lock(None, min_free_mem_gib=32.0, free_mem_reader=lambda: 6.0):
            pass


@pytest.mark.parametrize("use_queue", [False, True])
def test_validation_lock_releases_lock_on_uma_headroom_failure_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_queue: bool,
) -> None:
    lock_file = tmp_path / f"uma_fail_{'q' if use_queue else 'd'}.lock"
    q_root = tmp_path / "uma_q"
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_PATH", raising=False)

    with pytest.raises(InsufficientUmaHeadroomError):
        with gpu_validation_lock(
            lock_file,
            label="oom_guard",
            min_free_mem_gib=24.0,
            use_queue=use_queue,
            queue_root=q_root,
            free_mem_reader=lambda: 5.5,
            poll_sec=0.02,
        ):
            raise AssertionError("Should not enter body when UMA headroom fails")

    assert _is_flock_exclusively_held(lock_file) is False
    assert "M4_GPU_LOCK_HELD" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_HELD" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_PATH" not in os.environ


@pytest.mark.parametrize("use_queue", [False, True])
def test_validation_lock_exception_cleanup_custom_reentry_and_cross_lock_isolation_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_queue: bool,
) -> None:
    default_lock = tmp_path / f"def_{'q' if use_queue else 'd'}.lock"
    lock_a = tmp_path / f"lock_a_{'q' if use_queue else 'd'}.lock"
    lock_b = tmp_path / f"lock_b_{'q' if use_queue else 'd'}.lock"
    q_root = tmp_path / "iso_q"
    monkeypatch.setattr(bench_mod, "DEFAULT_GPU_LOCK_PATH", str(default_lock))
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_PATH", raising=False)

    # (a) Exception raised inside body still releases lock and restores all env vars.
    with pytest.raises(RuntimeError, match="boom"):
        with gpu_validation_lock(None, use_queue=use_queue, queue_root=q_root, poll_sec=0.02) as info:
            assert isinstance(info, SwapWindowInfo)
            assert _is_flock_exclusively_held(default_lock) is True
            assert os.environ.get("M4_GPU_LOCK_HELD") == "1"
            raise RuntimeError("boom")
    assert _is_flock_exclusively_held(default_lock) is False
    assert "M4_GPU_LOCK_HELD" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_HELD" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_PATH" not in os.environ

    # (b) Nested re-entry on a custom lock_path yields None without BSD flock deadlock,
    #     does NOT set default M4_GPU_LOCK_HELD / bypass default lock, and (c) acquiring
    #     lock_b while holding lock_a still acquires lock_b exclusively!
    with gpu_validation_lock(lock_a, use_queue=use_queue, queue_root=q_root, poll_sec=0.02) as info_a:
        assert isinstance(info_a, SwapWindowInfo)
        assert _is_flock_exclusively_held(lock_a) is True
        assert "M4_GPU_LOCK_HELD" not in os.environ
        if not use_queue:
            assert "FAST_SILICON_GPU_LOCK_HELD" not in os.environ
        else:
            assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH") == os.path.realpath(str(lock_a))
        assert os.path.realpath(str(lock_a)) in os.environ.get("FAST_SILICON_GPU_LOCK_PATH", "").split(os.pathsep)

        with gpu_validation_lock(lock_a, use_queue=use_queue, queue_root=q_root, poll_sec=0.02) as nested_a:
            assert nested_a is None
            assert _is_flock_exclusively_held(lock_a) is True

        with gpu_validation_lock(lock_b, use_queue=use_queue, queue_root=q_root, poll_sec=0.02) as info_b:
            assert isinstance(info_b, SwapWindowInfo)
            assert _is_flock_exclusively_held(lock_a) is True
            assert _is_flock_exclusively_held(lock_b) is True

        assert _is_flock_exclusively_held(lock_b) is False
        assert _is_flock_exclusively_held(lock_a) is True

        # Holding custom lock_a must NOT bypass acquiring default lock!
        with gpu_validation_lock(None, use_queue=use_queue, queue_root=q_root, poll_sec=0.02) as info_def:
            assert isinstance(info_def, SwapWindowInfo)
            assert _is_flock_exclusively_held(default_lock) is True
            assert os.environ.get("M4_GPU_LOCK_HELD") == "1"

        assert _is_flock_exclusively_held(default_lock) is False
        assert "M4_GPU_LOCK_HELD" not in os.environ

    assert _is_flock_exclusively_held(lock_a) is False
    assert "FAST_SILICON_GPU_LOCK_PATH" not in os.environ


# ---------------------------------------------------------------------------
# 2. resolve_package_home & resolve_hf_snapshot
# ---------------------------------------------------------------------------


def test_resolve_package_home_and_hf_snapshot_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mono_root = tmp_path / "mono"
    (mono_root / "packages" / "fast-gemma4" / "artifacts" / "vocab").mkdir(parents=True)
    (mono_root / "packages" / "fast-gemma4" / "artifacts" / "vocab" / "tok.json").write_text("{}", encoding="utf-8")

    # Sibling holds strong weights -> preferred over monorepo that only has vocab/.
    sib_weights = tmp_path / "fast-gemma4" / "artifacts" / "weights"
    sib_weights.mkdir(parents=True)
    (sib_weights / "model.safetensors").write_bytes(b"123")

    assert resolve_package_home("fast-gemma4", repo_root=mono_root, base_env={}) == (tmp_path / "fast-gemma4")
    assert resolve_package_home("public-gemma4", repo_root=mono_root, base_env={}) == (tmp_path / "fast-gemma4")

    # Explicit env var wins unconditionally.
    custom = tmp_path / "explicit_home"
    custom.mkdir()
    assert resolve_package_home(
        "fast-gemma4",
        repo_root=mono_root,
        base_env={"FAST_GEMMA4_HOME": str(custom)},
    ) == custom.resolve()

    # Custom env_var parameter overrides default env lookup.
    assert resolve_package_home(
        "fast-gemma4",
        env_var="CUSTOM_GEMMA_DIR",
        repo_root=mono_root,
        base_env={"CUSTOM_GEMMA_DIR": str(custom)},
    ) == custom.resolve()

    # HF snapshot resolution via HF_HOME and explicit cache_dir.
    hf_home = tmp_path / "hf_home"
    repo_dir = hf_home / "hub" / "models--org--demo-model"
    snap_a = repo_dir / "snapshots" / "1111aaaa"
    snap_b = repo_dir / "snapshots" / "2222bbbb"
    snap_a.mkdir(parents=True)
    snap_b.mkdir(parents=True)
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text("1111aaaa\n", encoding="utf-8")

    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    assert resolve_hf_snapshot("org/demo-model") == snap_a
    assert resolve_hf_snapshot("org/demo-model", cache_dir=hf_home) == snap_a
    assert resolve_hf_snapshot("org/demo-model", cache_dir=hf_home / "hub") == snap_a
    assert resolve_hf_snapshot("org/missing-model", cache_dir=hf_home) is None

    # Fallback to latest sorted snapshot if refs/main is absent.
    (repo_dir / "refs" / "main").unlink()
    assert resolve_hf_snapshot("org/demo-model", cache_dir=hf_home) == snap_b

    # Empty HF_HOME="" falls back cleanly to ~/.cache/huggingface rather than CWD/hub.
    monkeypatch.setenv("HF_HOME", "")
    monkeypatch.setenv("HOME", str(tmp_path / "fake_home"))
    default_snap = tmp_path / "fake_home" / ".cache" / "huggingface" / "hub" / "models--org--home-fallback" / "snapshots" / "rev0"
    default_snap.mkdir(parents=True)
    assert resolve_hf_snapshot("org/home-fallback") == default_snap


# ---------------------------------------------------------------------------
# 3. outcome_eval.parity: KL, shared prefix hit rate, embedding parity
# ---------------------------------------------------------------------------


def test_parity_kl_prefix_and_embeddings_cpu() -> None:
    ref = [
        np.array([2.0, 0.5, -1.0, 0.1], dtype=np.float32),
        np.array([-0.3, 3.0, 1.2, 0.0], dtype=np.float32),
        np.array([0.1, 0.2, 4.0, -0.5], dtype=np.float32),
        np.array([1.5, 0.2, 0.3, 0.4], dtype=np.float32),
    ]
    exact = compute_per_file_kl(ref, ref)
    assert exact["n_files"] == 4
    assert exact["mean_kl"] == 0.0
    assert exact["p95_kl"] == 0.0
    assert exact["max_kl"] == 0.0
    assert exact["greedy_invariance"] == 1.0
    assert exact["top1_agreement"] == 1.0
    assert exact["top1_flip_rate"] == 0.0
    assert exact["max_abs_diff"] == 0.0

    # Flip top-1 on 1 of 4 files.
    cand = [arr.copy() for arr in ref]
    cand[0] = np.array([0.0, 2.5, -1.0, 0.1], dtype=np.float32)
    pert = compute_per_file_kl(ref, cand)
    assert pert["mean_kl"] > 0.0
    assert pert["p95_kl"] >= pert["mean_kl"]
    assert pert["max_kl"] >= pert["p95_kl"]
    assert pert["greedy_invariance"] == pytest.approx(0.75)
    assert pert["top1_agreement"] == pytest.approx(0.75)
    assert pert["top1_flip_rate"] == pytest.approx(0.25)
    assert pert["max_abs_diff"] == pytest.approx(2.0, abs=1e-6)

    # 2D ndarray input and 1D Python list[float] input work cleanly.
    pert_2d = compute_per_file_kl(np.stack(ref), np.stack(cand))
    assert pert_2d["mean_kl"] == pert["mean_kl"]
    assert pert_2d["top1_flip_rate"] == pert["top1_flip_rate"]

    single_list_kl = compute_per_file_kl([2.0, 0.5, -1.0], [0.0, 2.5, -1.0])
    assert single_list_kl["n_files"] == 1
    assert single_list_kl["mean_kl"] > 0.0
    assert single_list_kl["top1_flip_rate"] == 1.0

    # Shared prefix hit rate (including empty prompt_lens guard).
    seqs = [[10, 20, 30, 40, 100], [10, 20, 30, 40, 200], [10, 20, 30, 40, 300]]
    ph = compute_shared_prefix_hit_rate(seqs, [4, 4, 4])
    assert ph["lcp_tokens"] == 4.0
    assert ph["prefix_hit_rate"] == 1.0
    ph_empty = compute_shared_prefix_hit_rate(seqs, [])
    assert ph_empty == {"lcp_tokens": 4.0, "mean_prompt_tokens": 0.0, "prefix_hit_rate": 0.0}

    # Embedding parity.
    e_ref = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    e_same = compute_embedding_parity(e_ref, e_ref)
    assert e_same == {"mean_cos": 1.0, "min_cos": 1.0, "max_abs_diff": 0.0, "n_items": 2}

    e_cand = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    e_diff = compute_embedding_parity(e_ref, e_cand)
    assert e_diff["mean_cos"] == pytest.approx(0.5)
    assert e_diff["min_cos"] == pytest.approx(0.0)
    assert e_diff["max_abs_diff"] == pytest.approx(1.0)
    assert e_diff["n_items"] == 2

    with pytest.raises(ValueError):
        compute_embedding_parity(e_ref, np.array([[np.nan, 0.0, 0.0], [0.0, 1.0, 0.0]]))


# ---------------------------------------------------------------------------
# 4. Clustered paired SE, BB-EDGE e-Holm, and aGRAPA re-exports
# ---------------------------------------------------------------------------


def test_clustered_paired_se_unique_vs_correlated_clusters_cpu() -> None:
    rng = np.random.default_rng(123)
    base = rng.uniform(0.2, 0.8, size=40)
    cand = np.clip(base + rng.normal(0.02, 0.05, size=40), 0.0, 1.0)
    unclustered = float(compute_paired_se(base, cand)["se_paired"])

    # None cluster_ids -> identical to compute_paired_se.
    assert compute_clustered_paired_se(base, cand, None) == pytest.approx(unclustered, rel=1e-12)
    # Unique cluster per item -> identical to compute_paired_se.
    unique_ids = [f"item_{i}" for i in range(40)]
    assert compute_clustered_paired_se(base, cand, unique_ids) == pytest.approx(unclustered, rel=1e-12)

    # Perfectly replicated clusters (10 clusters x 4 identical items each):
    # True clustered SE MUST equal SE over the 10 cluster values (roughly 2x naive SE over 40 items!).
    cluster_deltas = np.array([-0.20, -0.10, -0.05, 0.0, 0.02, 0.05, 0.08, 0.12, 0.15, 0.25], dtype=np.float64)
    base_c = np.repeat(np.full(10, 0.5), 4)
    cand_c = np.repeat(0.5 + cluster_deltas, 4)
    cids = [f"doc_{c}" for c in range(10) for _ in range(4)]

    se_naive = float(compute_paired_se(base_c, cand_c)["se_paired"])
    se_clustered = compute_clustered_paired_se(base_c, cand_c, cids)
    expected_cluster_se = float(compute_paired_se(np.full(10, 0.5), 0.5 + cluster_deltas)["se_paired"])

    assert se_clustered == pytest.approx(expected_cluster_se, rel=1e-12)
    assert se_clustered > 1.8 * se_naive

    # Edge cases: C==1 fallback, n<2, zero variance, unequal cluster sizes, mismatched cluster_ids/NaN before n<2.
    assert compute_clustered_paired_se([0.2, 0.4, 0.8], [0.3, 0.5, 0.6], ["only", "only", "only"]) == pytest.approx(
        float(compute_paired_se([0.2, 0.4, 0.8], [0.3, 0.5, 0.6])["se_paired"]),
        rel=1e-12,
    )
    assert compute_clustered_paired_se([], [], []) == 0.0
    assert compute_clustered_paired_se([0.5], [0.6], ["c0"]) == 0.0
    assert compute_clustered_paired_se([0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], ["a", "a", "b", "b"]) == 0.0

    # Unequal cluster sizes: manual Miller 2024 sandwich check.
    b_un = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)
    c_un = np.array([0.3, 0.5, 0.4, 0.3, 0.4], dtype=np.float64)
    ids_un = ["g1", "g1", "g1", "g2", "g3"]
    d_un = c_un - b_un
    cent = d_un - d_un.mean()
    s_g1 = float(cent[:3].sum())
    s_g2 = float(cent[3])
    s_g3 = float(cent[4])
    exp_un = math.sqrt((3.0 / 2.0) * (s_g1**2 + s_g2**2 + s_g3**2) / (5.0**2))
    assert compute_clustered_paired_se(b_un, c_un, ids_un) == pytest.approx(exp_un, rel=1e-12)

    with pytest.raises(ValueError, match="cluster_ids length"):
        compute_clustered_paired_se([0.5], [0.6], ["c0", "c1"])
    with pytest.raises(ValueError, match="finite"):
        compute_clustered_paired_se([math.nan], [0.6], ["c0"])


def test_bb_edge_holm_gate_step_down_weights_and_null_fwer_cpu() -> None:
    # 1. Uniform weights step-down: K=4, alpha=0.05 -> thresholds 80, 60, 40, 20.
    res = bb_edge_holm_gate({"s1": 100.0, "s2": 70.0, "s3": 45.0, "s4": 10.0}, alpha=0.05)
    assert res["any_rejected"] is True
    assert res["verdict"] == "REJECT"
    assert res["rejected_suites"] == ["s1", "s2", "s3"]
    assert res["alpha"] == 0.05
    assert res["suites"]["s1"]["rejected"] is True and res["suites"]["s1"]["threshold"] == pytest.approx(80.0)
    assert res["suites"]["s2"]["rejected"] is True and res["suites"]["s2"]["threshold"] == pytest.approx(60.0)
    assert res["suites"]["s3"]["rejected"] is True and res["suites"]["s3"]["threshold"] == pytest.approx(40.0)
    assert res["suites"]["s4"]["rejected"] is False and res["suites"]["s4"]["threshold"] == pytest.approx(20.0)

    # 2. All null below first threshold -> zero rejections.
    res_null = bb_edge_holm_gate({"a": 50.0, "b": 40.0, "c": 10.0, "d": 1.0}, alpha=0.05)
    assert res_null["any_rejected"] is False
    assert res_null["rejected_suites"] == []
    assert res_null["verdict"] == "NO_REJECT"
    assert all(not info["rejected"] for info in res_null["suites"].values())

    # 3. Weighted direct e-Holm + min_e_for_reject floor.
    w = {"critical": 3.0, "aux": 1.0}
    res_w = bb_edge_holm_gate({"critical": 30.0, "aux": 25.0}, alpha=0.05, weights=w)
    # critical threshold = 4 / (0.05 * 3) = 26.6667 -> rejects! Remaining W=1 -> aux threshold = 20 -> rejects!
    assert res_w["rejected_suites"] == ["critical", "aux"]
    assert res_w["all_rejected"] is True

    res_floor = bb_edge_holm_gate({"critical": 30.0, "aux": 25.0}, alpha=0.05, weights=w, min_e_for_reject=35.0)
    assert res_floor["any_rejected"] is False
    assert res_floor["verdict"] == "NO_REJECT"

    # 4. Saturated +inf e-value rejects cleanly.
    res_inf = bb_edge_holm_gate({"a": float("inf"), "b": 0.5}, alpha=0.05)
    assert res_inf["rejected_suites"] == ["a"]

    # 5. Empirical FWER control <= alpha under correlated null e-values (E[E_k] = 1).
    rng = np.random.default_rng(20261209)
    n_trials = 4000
    alpha = 0.05
    # Generate correlated Pareto/Reciprocal-Uniform e-values: U in (0,1), E = 0.5 * U^(-0.5) => E[E] = 1.0!
    z = rng.standard_normal((n_trials, 5))
    shared = rng.standard_normal((n_trials, 1))
    corr = 0.6 * shared + 0.8 * z
    # Transform standard normals to exact Uniform(0,1) via rank/erf approximation: 0.5*(1+erf(x/sqrt(2)))
    u = np.vectorize(lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0))))(corr)
    e_vals = 0.5 / np.sqrt(np.clip(u, 1e-12, 1.0))
    # Verify empirical FWER across 5 correlated null suites stays <= alpha.
    false_rejects = 0
    for row in e_vals:
        out = bb_edge_holm_gate({f"s{i}": float(row[i]) for i in range(5)}, alpha=alpha)
        if out["any_rejected"]:
            false_rejects += 1
    assert (false_rejects / float(n_trials)) <= alpha + 0.01

    # 6. Edge cases: empty suites, single suite, exact ties, extreme weights, validation errors.
    res_empty = bb_edge_holm_gate({}, alpha=0.05)
    assert res_empty["n_suites"] == 0 and res_empty["any_rejected"] is False and res_empty["verdict"] == "NO_REJECT"

    res_single = bb_edge_holm_gate({"only": 20.0}, alpha=0.05)
    assert res_single["rejected_suites"] == ["only"] and res_single["all_rejected"] is True

    res_tie = bb_edge_holm_gate({"b_suite": 50.0, "a_suite": 50.0}, alpha=0.05)
    assert res_tie["rejected_suites"] == ["a_suite", "b_suite"]

    # Large finite weights normalize cleanly; overflowing weight sum raises ValueError.
    res_big_w = bb_edge_holm_gate({"a": 50.0, "b": 50.0}, alpha=0.05, weights={"a": 1e200, "b": 1e200})
    assert res_big_w["rejected_suites"] == ["a", "b"]
    with pytest.raises(ValueError, match="Sum of suite weights"):
        bb_edge_holm_gate({"a": 50.0, "b": 50.0}, alpha=0.05, weights={"a": 1e308, "b": 1e308})

    with pytest.raises(ValueError):
        bb_edge_holm_gate({"a": -1.0})
    with pytest.raises(ValueError):
        bb_edge_holm_gate({"a": math.nan})
    with pytest.raises(ValueError):
        bb_edge_holm_gate({"a": 1.0}, alpha=0.0)
    with pytest.raises(ValueError):
        bb_edge_holm_gate({"a": 1.0}, weights={"a": 0.0})


def test_agrapa_reexports_from_outcome_eval_cpu() -> None:
    assert oe.PairedBettingEProcess is PairedBettingEProcess
    assert oe.PairedBettingGateResult is PairedBettingGateResult
    assert oe.agrapa_paired_gate is agrapa_paired_gate
    assert oe.MIN_SEQUENTIAL_POOL_SIZE == MIN_SEQUENTIAL_POOL_SIZE == 64

    res = agrapa_paired_gate(np.full(80, 0.5), np.full(80, 0.9), tol=0.003, alpha=0.05, shuffle_seed=1)
    assert isinstance(res, PairedBettingGateResult)
    assert res.verdict == "PASS" and res.stopped_early is True


# ---------------------------------------------------------------------------
# 5. load_puredocbench_en, hardest.py explicit missing-dataset warning, lockfile
# ---------------------------------------------------------------------------


def test_hub_loader_puredocbench_en_and_lockfile_local_datasets_cpu(tmp_path: Path) -> None:
    en_root = tmp_path / "puredocbench_en"
    gt_dir = en_root / "gt" / "01_academic" / "01_paper"
    gt_dir.mkdir(parents=True)
    img_dir = en_root / "images" / "real_degraded" / "01_academic" / "01_paper"
    img_dir.mkdir(parents=True)
    (en_root / "release_manifest_en.csv").write_text(
        "page_id,category,subcategory,gt_rel,html_rel,clean_rel,digital_rel,real_rel\n"
        "p0,01_academic,01_paper,01_academic/01_paper/p0.json,,,,01_academic/01_paper/p0_r.png\n",
        encoding="utf-8",
    )
    (gt_dir / "p0.json").write_text(
        json.dumps({"page_info": {"page_attribute": {"language": "en"}}, "layout_dets": [{"category_type": "text_block", "order": 0, "text": "Hello"}]}),
        encoding="utf-8",
    )
    Image.new("RGB", (16, 16), "white").save(img_dir / "p0_r.png")

    items = load_puredocbench_en(track="real", en_root=en_root)
    assert len(items) == 1
    assert items[0]["id"] == "p0"
    assert items[0]["track"] == "real"
    assert items[0]["image_path"].endswith("p0_r.png")

    with pytest.raises(FileNotFoundError, match="PureDocBench EN"):
        load_puredocbench_en(track="clean", cache_dir=tmp_path / "missing")

    # Lockfile preserves all 24 HF/GitHub datasets AND records local_datasets checksums.
    lock_p = _REPO_ROOT / "configs" / "outcome_benchmarks.lock.json"
    if lock_p.is_file():
        lock, _ = load_lockfile(lock_p)
        local_ds = lock.get("local_datasets") or {}
        assert {"nolima", "puredocbench_en", "us_gov_ocr"}.issubset(set(local_ds.keys()))
        for name in ("nolima", "puredocbench_en", "us_gov_ocr"):
            pinned = local_ds[name]["pinned_files"]
            assert pinned
            for meta in pinned.values():
                assert len(meta["sha256"]) == 64
                assert int(meta["size"]) > 0


def test_hardest_missing_optional_datasets_emit_warning_and_metadata_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fast_shared.outcome_eval.hardest as hm

    lock_p = tmp_path / "outcome_benchmarks.lock.json"
    lock_p.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "datasets": {
                    "nanobeir_en": {"tier1_subsets": ["NanoArguAna", "NanoHotpotQA", "NanoSciFact"]},
                },
            }
        ),
        encoding="utf-8",
    )

    # Minimal stubs for required datasets; optional datasets raise FileNotFoundError.
    monkeypatch.setattr(hm, "mine_empirical_receipts", lambda *_a, **_kw: ({}, 0))
    monkeypatch.setattr(
        hm,
        "load_nanobeir_subset",
        lambda sub, **_kw: {
            "queries": {f"{sub}_q0": "q"},
            "qrels": {f"{sub}_q0": {f"{sub}_d0": 1.0}},
            "corpus": {f"{sub}_d0": "doc text"},
        },
    )
    monkeypatch.setattr(
        hm,
        "load_legalbench_rag",
        lambda **_kw: {
            "corpus_texts": {"doc0": "legal text"},
            "queries": [{"id": "lb0", "subset": "cuad", "gold_spans": [("doc0", 0, 5)]}],
        },
    )
    monkeypatch.setattr(hm, "load_ragtruth", lambda **_kw: [{"id": "rt0", "task_type": "QA", "is_faithful": True, "context": "c", "output": "o"}])
    monkeypatch.setattr(hm, "load_clinc_oos", lambda **_kw: {"items": [{"id": "cl0", "domain": "banking", "is_oos": False}]})
    monkeypatch.setattr(hm, "load_reward_bench_2", lambda **_kw: [{"id": "rb0", "subset": "Math", "prompt": "p", "candidates": ["a"]}])
    monkeypatch.setattr(hm, "load_ifbench_test", lambda **_kw: [{"id": "if0", "instruction_id_list": ["count:words"], "primary_family": "count"}])
    monkeypatch.setattr(hm, "load_mmlu_redux", lambda **_kw: [{"id": "mm0", "subject": "math", "question": "1+1?"}])
    monkeypatch.setattr(hm, "load_math_500", lambda **_kw: [{"id": "m0", "subject": "algebra", "level": 5, "problem": "x=1"}])
    monkeypatch.setattr(hm, "load_liquidai_extraction", lambda **_kw: [{"id": "lq0", "doc_type": "inv", "document": "d", "schema": {"type": "object"}}])
    monkeypatch.setattr(hm, "load_bfcl_v3", lambda **_kw: [{"id": "bf0", "split": "simple", "functions": [], "question": []}])
    monkeypatch.setattr(hm, "load_jsonschemabench", lambda **_kw: [{"id": "js0", "subset": "Github_hard", "json_schema": "{}"}])
    monkeypatch.setattr(hm, "load_olmocr_bench", lambda **_kw: [{"id": "ol0", "category": "tables"}])
    monkeypatch.setattr(hm, "load_fintabnet_otsl", lambda **_kw: [{"id": "ft0", "size_bucket": "large", "has_span": True}])
    monkeypatch.setattr(hm, "load_omnidocbench_en", lambda **_kw: [{"id": "od0", "subset": "v1.5"}])
    monkeypatch.setattr(hm, "load_cord_v2", lambda **_kw: [{"id": "cd0", "menu_bucket": "5plus", "gt_parse": {"a": 1}}])
    monkeypatch.setattr(hm, "load_vrdu", lambda *_a, **_kw: [{"id": "vr0", "bucket": "rich", "gt_parse": {"a": 1}}])

    def _missing(name: str):
        def _fn(*_a: Any, **_kw: Any) -> Any:
            raise FileNotFoundError(f"missing {name}")

        return _fn

    monkeypatch.setattr(hm, "load_longembed_subset", _missing("longembed"))
    monkeypatch.setattr(hm, "load_banking77", _missing("banking77"))
    monkeypatch.setattr(hm, "load_ifeval", _missing("ifeval"))
    monkeypatch.setattr(hm, "load_livebench_reasoning", _missing("livebench_reasoning"))
    monkeypatch.setattr(hm, "load_doclaynet_gov", _missing("doclaynet_gov"))
    monkeypatch.setattr(hm, "load_puredocbench_legal_gov", _missing("puredocbench_legal_gov"))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manifest = hm.build_hardest_manifest(tmp_path, lockfile_path=lock_p, cache_dir=tmp_path)

    warn_msgs = [str(w.message) for w in caught]
    skipped = manifest["skipped_missing_datasets"]
    skipped_names = {entry["dataset"] for entry in skipped}
    for opt_ds in ("ifeval", "livebench_reasoning", "banking77", "longembed_passkey", "longembed_2wikimqa", "doclaynet_gov", "puredocbench_legal_gov"):
        assert opt_ds in skipped_names
        assert any(opt_ds in msg for msg in warn_msgs)


# ---------------------------------------------------------------------------
# 6. Zero-MLX / zero-torch / zero-scipy top-level import discipline
# ---------------------------------------------------------------------------


def test_substrate_modules_zero_mlx_torch_scipy_import_cpu() -> None:
    src_dir = str(_REPO_ROOT / "packages" / "fast-shared" / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    code = (
        "import sys\n"
        "for m in ('mlx', 'mlx.core', 'torch', 'scipy'):\n"
        "    sys.modules[m] = None\n"
        "import fast_shared.bench\n"
        "import fast_shared.outcome_eval\n"
        "import fast_shared.outcome_eval.parity\n"
        "import fast_shared.outcome_eval.metrics\n"
        "import fast_shared.outcome_eval.hub_loader\n"
        "import fast_shared.outcome_eval.hardest\n"
        "bad = [k for k, v in sys.modules.items() if v is not None and (k in ('mlx', 'torch', 'scipy') or k.startswith(('mlx.', 'torch.', 'scipy.')))]\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr or res.stdout


# ---------------------------------------------------------------------------
# 7. Quiescence classifier: catch paused heavy-RSS Python ML runners
# ---------------------------------------------------------------------------


def test_classify_quiescence_heavy_python_ml_runner_and_ignores_cpu() -> None:
    classify = bench_mod._classify_quiescence_line

    # 2.0 GiB RSS lora-venv python ML runner dipping to 2.0% CPU between items MUST be flagged.
    vlm_line = (
        "dev 54321 2.0 8.5 4200000 2097152 ?? S 10:00 1:42 "
        "/opt/ml/lora-venv/bin/python extract_vlm_attention.py --split test"
    )
    warn = classify(vlm_line)
    assert warn is not None
    assert "PID=54321" in warn and "RSS_KB=2097152" in warn

    # python3.13 benchmark/train/eval runners >= 1 GiB RSS and >= 0.5% CPU are also flagged.
    for pid, cmd in (
        (54322, "/opt/venvs/proj/bin/python3.13 scripts/train_adapter.py"),
        (54323, "/usr/bin/python3 scripts/eval_vlm.py"),
        (54324, "/usr/bin/python3 scripts/bench_decode.py"),
        (54325, "/usr/bin/python scripts/benchmark_suite.py"),
    ):
        line = f"dev {pid} 0.8 4.5 2500000 1048576 ?? S 10:00 0:15 {cmd}"
        assert classify(line) is not None, f"Expected contention flag for {cmd}"

    # Self-PID ignore still suppresses even heavy ML runners.
    assert classify(vlm_line, ignore_pids=frozenset({54321})) is None

    # Harness scripts themselves remain ignored even at high RSS.
    harness_line = "dev 54326 2.5 5.0 2500000 2097152 ?? S 10:00 0:10 /usr/bin/python3 ab_bench_harness.py"
    check_line = "dev 54327 2.5 5.0 2500000 2097152 ?? S 10:00 0:10 /usr/bin/python3 fast-bench-check"
    assert classify(harness_line) is None
    assert classify(check_line) is None

    # Small idle 100 MB MCP server MUST NOT be flagged even with eval_ token.
    mcp_line = "dev 60001 2.0 0.4 512000 102400 ?? S 10:00 0:05 /opt/venv/bin/python3 -m mcp_server --eval_mode"
    assert classify(mcp_line) is None

    # IDE language_server / language-server MUST NOT be flagged by heavy-python rule even at 2 GB RSS.
    lsp_line = "dev 60002 2.0 8.0 4000000 2097152 ?? S 10:00 0:20 /usr/bin/python3 -m language_server --eval_cache"
    lsp_dash_line = "dev 60006 2.0 8.0 4000000 2097152 ?? S 10:00 0:20 /usr/bin/python3 -m language-server --eval_cache"
    assert classify(lsp_line) is None
    assert classify(lsp_dash_line) is None

    # Non-ML Python server at 2 GB RSS and 2% CPU MUST NOT be flagged.
    http_line = "dev 60003 2.0 8.0 4000000 2097152 ?? S 10:00 0:20 /usr/bin/python3 -m http.server 8080"
    assert classify(http_line) is None

    # Completely idle (0.0% CPU) process and malformed RSS_KB stay safe and unflagged.
    idle_ml = "dev 60004 0.0 8.5 4200000 2097152 ?? S 10:00 1:42 /opt/ml/lora-venv/bin/python extract_vlm_attention.py"
    bad_rss = "dev 60005 2.0 8.5 4200000 N/A ?? S 10:00 1:42 /opt/ml/lora-venv/bin/python extract_vlm_attention.py"
    assert classify(idle_ml) is None
    assert classify(bad_rss) is None
