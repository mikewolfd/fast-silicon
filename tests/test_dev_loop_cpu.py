"""CPU unit tests for Wave 2 Stream 2B: Tri-Modal `<60 s` Inner-Loop & uniform `first_token_logits`."""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_PKG_SRC_DIRS = [
    _REPO_ROOT / "packages" / name / "src"
    for name in (
        "fast-shared",
        "fast-gemma4",
        "fast-qwen3",
        "fast-gpt-oss",
        "fast-qwen4",
    )
]
for _p in [str(_SCRIPTS_DIR), *(str(d) for d in _PKG_SRC_DIRS)]:
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

from bench_lib import dev_loop as dl  # type: ignore[import-not-found]
from bench_lib.stock_cache import StockCacheKey, store_stock_baseline  # type: ignore[import-not-found]

def _makefile_leak_regexes() -> tuple[re.Pattern[str], re.Pattern[str]]:
    vals = dict(
        re.findall(
            r"^(LEAK_[A-Z_]+) := (.*)$",
            (_REPO_ROOT / "Makefile").read_text(encoding="utf-8"),
            re.M,
        )
    )
    return (
        re.compile(vals["LEAK_PATTERN"], re.IGNORECASE),
        re.compile(vals["LEAK_HOME_PATTERN"]),
    )


# ---------------------------------------------------------------------------
# 1. Zero-MLX Eager Import Check
# ---------------------------------------------------------------------------


def test_dev_loop_zero_mlx_eager_import_cpu(tmp_path: Path) -> None:
    out_json = tmp_path / "dry_receipt.json"
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(_SCRIPTS_DIR)!r}); "
        f"sys.path.insert(0, {str(_REPO_ROOT / 'packages' / 'fast-shared' / 'src')!r}); "
        "import bench_lib.dev_loop as dl; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, list(sys.modules); "
        f"rc = dl.main(['--packages', 'fast-gemma4', '--dry-run', '--host-mem-gb', '24', '--output', {str(out_json)!r}]); "
        "assert rc == 0; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, 'MLX loaded during dry-run!'"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(_SCRIPTS_DIR), str(_REPO_ROOT / "packages" / "fast-shared" / "src")])
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert out_json.is_file()


# ---------------------------------------------------------------------------
# 2. Isolation Policy Resolution (Stage-0 1D Verdicts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pkg", "mem_gb", "requested", "expected"),
    [
        ("fast-gemma4", 24.0, "auto", "single"),
        ("fast-qwen3", 24.0, "auto", "single"),
        ("fast-bge-small", 24.0, "auto", "single"),
        ("fast-embeddinggemma-2", 24.0, "auto", "single"),
        ("fast-pplx", 24.0, "auto", "single"),
        ("fast-ocr", 24.0, "auto", "single"),
        ("fast-decision-models", 24.0, "auto", "single"),
        ("fast-qwen4", 24.0, "auto", "isolated"),
        ("fast-gpt-oss", 24.0, "auto", "isolated"),
        ("fast-qwen4", 32.0, "auto", "isolated"),
        ("fast-gpt-oss", 35.9, "auto", "isolated"),
        ("fast-qwen4", 36.0, "auto", "single"),
        ("fast-qwen4", 48.0, "auto", "single"),
        ("fast-gpt-oss", 48.0, "auto", "single"),
        ("fast-qwen4", 24.0, "single", "single"),
        ("fast-gemma4", 48.0, "isolated", "isolated"),
    ],
)
def test_resolve_isolation_mode_policy_cpu(pkg: str, mem_gb: float, requested: str, expected: str) -> None:
    got = dl.resolve_isolation_mode(pkg, mem_gb, requested=requested)
    assert got == expected
    expected_budget = 60.0 if got == "single" else 120.0
    assert dl.resolve_budget_sec(got) == expected_budget


def test_resolve_isolation_mode_invalid_inputs_cpu() -> None:
    with pytest.raises(ValueError, match="Unsupported isolation mode"):
        dl.resolve_isolation_mode("fast-gemma4", 24.0, requested="bogus")
    with pytest.raises(ValueError, match="host_mem_gb"):
        dl.resolve_isolation_mode("fast-gemma4", 0.0, requested="auto")


# ---------------------------------------------------------------------------
# 3. Layer-A Calibrated KL Gates & Shared-Prefix Token Exclusion
# ---------------------------------------------------------------------------


def _pair_with_exact_kl(target_kl: float, n_rows: int = 8, vocab: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Build `(ref, cand)` logits whose per-row KL(P_ref || P_cand) equals `target_kl` without flipping top-1."""
    # Two dominant bins with p0 = 0.8, p1 = 0.2; shift logit[1] by delta until KL matches target_kl.
    base = np.full(vocab, -30.0, dtype=np.float64)
    base[0] = np.log(0.8)
    base[1] = np.log(0.2)

    def _kl_for(delta: float) -> float:
        cand = base.copy()
        cand[1] += delta
        pa = np.exp(base - np.max(base))
        pa /= np.sum(pa)
        pb = np.exp(cand - np.max(cand))
        pb /= np.sum(pb)
        return float(np.sum(pa * (np.log(np.maximum(pa, 1e-30)) - np.log(np.maximum(pb, 1e-30)))))

    lo, hi = 0.0, 1.3  # delta < ln(4) ~ 1.386 keeps argmax == 0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _kl_for(mid) < target_kl:
            lo = mid
        else:
            hi = mid
    cand_row = base.copy()
    cand_row[1] += 0.5 * (lo + hi)
    ref = np.tile(base.astype(np.float32), (n_rows, 1))
    cand = np.tile(cand_row.astype(np.float32), (n_rows, 1))
    return ref, cand


def test_layer_a_kl_track_verdicts_pass_warn_kill_cpu() -> None:
    # Exact thresholds match Stage-0 1D probe receipt.
    kp = dl.resolve_kl_thresholds("kernel_parity")
    assert (kp.tau_warn, kp.tau_kill, kp.p95_kl_kill, kp.min_top1) == (0.002, 0.010, 0.025, 0.98)
    qt = dl.resolve_kl_thresholds("quantization")
    assert (qt.tau_warn, qt.tau_kill, qt.p95_kl_kill, qt.min_top1) == (0.020, 0.050, 0.150, 0.93)
    au = dl.resolve_kl_thresholds("auto")
    assert (au.tau_warn, au.tau_kill, au.p95_kl_kill, au.min_top1) == (0.005, 0.035, 0.100, 0.95)

    # 1) Small KL (~0.0005): PASS on all tracks.
    ref_ok, cand_ok = _pair_with_exact_kl(0.0005)
    for track in ("kernel_parity", "quantization", "auto"):
        res = dl.evaluate_layer_a_kl_gate(ref_ok, cand_ok, track=track)
        assert res["verdict"] == "PASS", (track, res)

    # 2) Moderate KL (~0.004): WARN on kernel_parity, PASS on auto & quantization.
    ref_mid, cand_mid = _pair_with_exact_kl(0.004)
    assert dl.evaluate_layer_a_kl_gate(ref_mid, cand_mid, track="kernel_parity")["verdict"] == "WARN"
    assert dl.evaluate_layer_a_kl_gate(ref_mid, cand_mid, track="auto")["verdict"] == "PASS"
    assert dl.evaluate_layer_a_kl_gate(ref_mid, cand_mid, track="quantization")["verdict"] == "PASS"

    # 3) Higher KL (~0.015): KILL on kernel_parity, WARN on auto, PASS on quantization.
    ref_hi, cand_hi = _pair_with_exact_kl(0.015)
    assert dl.evaluate_layer_a_kl_gate(ref_hi, cand_hi, track="kernel_parity")["verdict"] == "KILL"
    assert dl.evaluate_layer_a_kl_gate(ref_hi, cand_hi, track="auto")["verdict"] == "WARN"
    assert dl.evaluate_layer_a_kl_gate(ref_hi, cand_hi, track="quantization")["verdict"] == "PASS"

    # 4) Destructive KL (~0.07): KILL on all tracks including quantization.
    ref_bad, cand_bad = _pair_with_exact_kl(0.07)
    for track in ("kernel_parity", "quantization", "auto"):
        assert dl.evaluate_layer_a_kl_gate(ref_bad, cand_bad, track=track)["verdict"] == "KILL"

    # 5) Top-1 agreement flip kills kernel_parity even at tiny KL.
    r_flip = np.zeros((10, 16), dtype=np.float32)
    c_flip = np.zeros((10, 16), dtype=np.float32)
    r_flip[:, 0] = 0.05
    c_flip[:, 0] = 0.05
    c_flip[0, 1] = 0.06  # 9/10 = 0.90 < 0.98
    res_flip = dl.evaluate_layer_a_kl_gate(r_flip, c_flip, track="kernel_parity")
    assert res_flip["verdict"] == "KILL"
    assert any("top1_agreement" in r for r in res_flip["reasons"])


def test_layer_a_shared_prefix_token_exclusion_cpu() -> None:
    # A) 3D per-position logits: prefix positions 0..3 have huge divergence, suffix 4..6 are identical.
    rng = np.random.default_rng(7)
    ref_3d = rng.normal(0.0, 2.0, size=(4, 7, 16)).astype(np.float32)
    cand_3d = ref_3d.copy()
    cand_3d[:, :4, :] = -ref_3d[:, :4, :] * 3.0  # Massive corruption ONLY in shared prefix!
    tok_seqs = [
        [1, 2, 3, 4, 10, 11, 12],
        [1, 2, 3, 4, 20, 21, 22],
        [1, 2, 3, 4, 30, 31, 32],
        [1, 2, 3, 4, 40, 41, 42],
    ]
    res_3d = dl.evaluate_layer_a_kl_gate(ref_3d, cand_3d, track="kernel_parity", token_seqs=tok_seqs)
    assert res_3d["verdict"] == "PASS"
    assert res_3d["metrics"]["mean_kl"] == 0.0
    assert res_3d["shared_prefix_exclusion"]["lcp_tokens"] == 4
    assert res_3d["shared_prefix_exclusion"]["excluded_shared_prefix_tokens"] == 16
    assert res_3d["shared_prefix_exclusion"]["kept_positions"] == 12

    # B) 2D first_token_logits: row 0 is pure shared prefix (len == lcp), rows 1..3 have unique suffixes.
    ref_2d = rng.normal(0.0, 2.0, size=(4, 16)).astype(np.float32)
    cand_2d = ref_2d.copy()
    cand_2d[0] = -ref_2d[0] * 4.0  # Pure shared-prefix row diverges; suffix rows are exact.
    tok_seqs_2d = [
        [1, 2, 3, 4],
        [1, 2, 3, 4, 101],
        [1, 2, 3, 4, 202, 203],
        [1, 2, 3, 4, 303],
    ]
    res_2d = dl.evaluate_layer_a_kl_gate(ref_2d, cand_2d, track="kernel_parity", token_seqs=tok_seqs_2d)
    assert res_2d["verdict"] == "PASS"
    assert res_2d["metrics"]["mean_kl"] == 0.0
    assert res_2d["shared_prefix_exclusion"]["excluded_row_indices"] == [0]
    assert res_2d["shared_prefix_exclusion"]["kept_rows"] == 3


def test_layer_a_embedding_gate_and_ref_persistence_cpu(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    ref_vecs = rng.normal(0.0, 1.0, size=(8, 32)).astype(np.float32)
    exact = dl.evaluate_layer_a_embedding_gate(ref_vecs, ref_vecs.copy(), track="kernel_parity")
    assert exact["verdict"] == "PASS"
    assert exact["metrics"]["min_cos"] >= 0.999999

    flipped = ref_vecs.copy()
    flipped[0] = -flipped[0]
    bad = dl.evaluate_layer_a_embedding_gate(ref_vecs, flipped, track="kernel_parity")
    assert bad["verdict"] == "KILL"

    saved_path = dl.save_layer_a_reference(
        tmp_path,
        "fast-bge-small",
        "abcdef0123456789",
        ref_vecs,
        prompt_ids=[f"p{i}" for i in range(8)],
        metadata={"mode": "embedding_parity"},
    )
    assert saved_path.is_file()
    loaded = dl.load_layer_a_reference(tmp_path, "fast-bge-small", "abcdef0123456789")
    assert loaded is not None
    arr, pids, meta, path = loaded
    assert path == saved_path
    assert np.allclose(arr, ref_vecs)
    assert pids == [f"p{i}" for i in range(8)]
    assert meta["mode"] == "embedding_parity"


# ---------------------------------------------------------------------------
# 4. Layer-B 5-Shape Fixed BlockLock Matrix, Roofline BW & Zero-Swap Gate
# ---------------------------------------------------------------------------


def test_layer_b_five_shape_matrix_and_gates_cpu() -> None:
    lock_doc, _ = dl.load_dev_loop_lock()
    shapes_g4_24 = dl.build_layer_b_matrix("fast-gemma4", host_mem_gb=24.0, lock_doc=lock_doc)
    assert [s.shape_id for s in shapes_g4_24] == [
        "b1_short_512_64",
        "batch_knee",
        "b32_shared_prefix_nested_json",
        "ragged_skew_10pct_2k_90pct_256",
        "b1_long_context_8k_16k",
    ]
    assert shapes_g4_24[0].batch_size == 1 and shapes_g4_24[0].prompt_tokens == 512 and shapes_g4_24[0].gen_tokens == 64
    assert shapes_g4_24[1].batch_size == 32
    assert shapes_g4_24[2].batch_size == 32 and shapes_g4_24[2].structured_nested_json is True
    assert shapes_g4_24[3].long_fraction == pytest.approx(0.10) and shapes_g4_24[3].long_tokens == 2048
    assert shapes_g4_24[4].prompt_tokens == 8192

    shapes_q4_24 = dl.build_layer_b_matrix("fast-qwen4", host_mem_gb=24.0, lock_doc=lock_doc)
    assert shapes_q4_24[1].batch_size == 8
    assert shapes_q4_24[2].requested_batch_size == 32 and shapes_q4_24[2].batch_size == 4
    assert shapes_q4_24[3].requested_batch_size == 20 and shapes_q4_24[3].batch_size == 4

    shapes_q4_28 = dl.build_layer_b_matrix("fast-qwen4", host_mem_gb=28.0, lock_doc=lock_doc)
    assert shapes_q4_28[2].batch_size == 4 and shapes_q4_28[3].batch_size == 4

    shapes_q4_32 = dl.build_layer_b_matrix("fast-qwen4", host_mem_gb=32.0, lock_doc=lock_doc)
    assert shapes_q4_32[2].batch_size == 8 and shapes_q4_32[3].batch_size == 10

    shapes_q4_36 = dl.build_layer_b_matrix("fast-qwen4", host_mem_gb=36.0, lock_doc=lock_doc)
    assert shapes_q4_36[1].batch_size == 32 and shapes_q4_36[2].batch_size == 32 and shapes_q4_36[3].batch_size == 20

    shapes_q4_48 = dl.build_layer_b_matrix("fast-qwen4", host_mem_gb=48.0, lock_doc=lock_doc)
    assert shapes_q4_48[1].batch_size == 32 and shapes_q4_48[2].batch_size == 32 and shapes_q4_48[3].batch_size == 20
    assert shapes_q4_48[4].prompt_tokens == 16384

    shapes_oss_24 = dl.build_layer_b_matrix("fast-gpt-oss", host_mem_gb=24.0, lock_doc=lock_doc)
    assert shapes_oss_24[1].batch_size == 8 and shapes_oss_24[2].batch_size == 8 and shapes_oss_24[3].batch_size == 10

    bw = dl.compute_roofline_bw_pct(bytes_moved_per_step=2.5e9, steps_per_sec=40.0, dram_gbs=200.0)
    assert bw["achieved_bw_gbs"] == pytest.approx(100.0)
    assert bw["roofline_bw_pct"] == pytest.approx(50.0)

    assert dl.evaluate_layer_b_shape_gate(peak_combined_gb=12.0, swap_delta_mib=0.0, host_mem_gb=24.0)["verdict"] == "PASS"
    assert dl.evaluate_layer_b_shape_gate(peak_combined_gb=12.0, swap_delta_mib=0.5, host_mem_gb=24.0)["verdict"] == "KILL"
    assert dl.evaluate_layer_b_shape_gate(peak_combined_gb=21.0, swap_delta_mib=0.0, host_mem_gb=24.0)["verdict"] == "KILL"

    mem = dl.measure_peak_memory(include_mlx=False)
    for k in ("phys_footprint_gb", "peak_combined_with_model_mapped_gb", "swap_used_mib"):
        assert k in mem


# ---------------------------------------------------------------------------
# 5. Layer-C Exchangeable aGRAPA, BB-EDGE Holm, Miller CR1 SE, Stock Cache & IPT
# ---------------------------------------------------------------------------


def test_layer_c_exchangeable_vs_disagreement_triage_cpu() -> None:
    n = 128
    item_ids = [f"item_{i:03d}" for i in range(n)]
    strata = [["sA", "sB", "sC", "sD"][i % 4] for i in range(n)]

    # Exchangeable stratified order is deterministic, preserves exact stratum balance, and ignores scores.
    order_a = dl.build_stratified_exchangeable_order(item_ids, strata, seed=42, target_n=64)
    order_b = dl.build_stratified_exchangeable_order(item_ids, strata, seed=42, target_n=64)
    assert order_a == order_b
    assert len(order_a) == 64 and len(set(order_a)) == 64
    counts = {s: sum(1 for i in order_a if strata[i] == s) for s in ("sA", "sB", "sC", "sD")}
    assert counts == {"sA": 16, "sB": 16, "sC": 16, "sD": 16}

    # 1) Regression (-0.25) across N=128 suite -> gating exchangeable aGRAPA + BB-EDGE Holm KILLs early.
    base_reg = np.full(n, 0.90, dtype=np.float64)
    cand_reg = np.full(n, 0.65, dtype=np.float64)
    res_kill = dl.evaluate_layer_c_suites(
        {
            "cat4_liquidai_bfcl": {
                "item_ids": item_ids,
                "strata": strata,
                "cluster_ids": strata,
                "baseline_scores": base_reg,
                "candidate_scores": cand_reg,
            },
            "math_500": {
                "item_ids": [f"m_{i}" for i in range(50)],
                "strata": [f"lvl_{i % 4}" for i in range(50)],
                "baseline_scores": np.full(50, 0.80),
                "candidate_scores": np.full(50, 0.80),
                "small_pool_full_eval": True,
            },
        },
        triage_order="exchangeable",
        seed=20261209,
    )
    assert res_kill["gating"] is True
    assert res_kill["triage_only"] is False
    assert res_kill["fwer_guarantee"] is True
    assert res_kill["verdict"] == "KILL"
    assert res_kill["bb_edge_holm"]["any_rejected"] is True
    assert "cat4_liquidai_bfcl" in res_kill["bb_edge_holm"]["rejected_suites"]
    assert res_kill["suites"]["cat4_liquidai_bfcl"]["agrapa"]["stopped_early"] is True
    assert res_kill["suites"]["math_500"]["sequential_eligible"] is False
    assert res_kill["suites"]["math_500"]["verdict"] == "PASS"

    # 2) Strong positive gain (+0.15) & exact zero-drift parity both PASS gating exchangeable check.
    res_pass = dl.evaluate_layer_c_suites(
        {
            "cat4_liquidai_bfcl": {
                "item_ids": item_ids,
                "strata": strata,
                "baseline_scores": np.full(n, 0.75),
                "candidate_scores": np.full(n, 0.90),
            },
            "nanobeir_en3": {
                "item_ids": item_ids[:64],
                "strata": strata[:64],
                "baseline_scores": np.full(64, 0.82),
                "candidate_scores": np.full(64, 0.82),
            },
        },
        triage_order="exchangeable",
        seed=20261209,
    )
    assert res_pass["verdict"] == "PASS"
    assert res_pass["gating"] is True
    assert res_pass["bb_edge_holm"]["any_rejected"] is False
    assert res_pass["suites"]["nanobeir_en3"]["verdict"] == "PASS"

    # 2b) Noisy borderline (CI straddles -tol without rejection) -> WARN (unresolved).
    noisy_deltas = np.asarray([0.04 if i % 2 == 0 else -0.045 for i in range(64)], dtype=np.float64)
    res_warn = dl.evaluate_layer_c_suites(
        {
            "nanobeir_en3": {
                "item_ids": item_ids[:64],
                "strata": strata[:64],
                "cluster_ids": item_ids[:64],
                "baseline_scores": np.full(64, 0.50),
                "candidate_scores": np.full(64, 0.50) + noisy_deltas,
            }
        },
        triage_order="exchangeable",
        seed=20261209,
    )
    assert res_warn["verdict"] == "WARN"
    assert res_warn["gating"] is True

    # 3) Disagreement-first triage mode MUST mark gating=False, triage_only=True, fwer_guarantee=False!
    disagree_scores = [1.0 if i < 10 else 0.0 for i in range(n)]
    res_triage = dl.evaluate_layer_c_suites(
        {
            "reward_bench_2": {
                "item_ids": item_ids,
                "strata": strata,
                "baseline_scores": base_reg,
                "candidate_scores": cand_reg,
                "disagreement_scores": disagree_scores,
            }
        },
        triage_order="disagreement",
        seed=20261209,
    )
    assert res_triage["triage_order"] == "disagreement"
    assert res_triage["gating"] is False
    assert res_triage["triage_only"] is True
    assert res_triage["fwer_guarantee"] is False
    assert res_triage["bb_edge_holm"] is None
    assert res_triage["verdict"] == "TRIAGE_ONLY"
    # Verify high-disagreement items were ordered first.
    assert res_triage["suites"]["reward_bench_2"]["ordered_prefix_ids"][0] in {f"item_{i:03d}" for i in range(10)}


def test_layer_c_offline_stock_cache_diff_and_ipt_slot_cpu(tmp_path: Path) -> None:
    key = StockCacheKey(
        stock_pkg="public-gemma4",
        model_snapshot_sha="snap123",
        manifest_sha="man456",
        lock_sha="lock789",
        chip="Apple M5",
        mem_gb=24.0,
        macos_ver="27.2",
        mlx_ver="0.32.5",
        backend_pkg_ver="0.3.1",
        omlx_patched=False,
        length_sorted=True,
        batch_size=32,
    )
    store_stock_baseline(
        key,
        {
            "suites": {
                "cat4_liquidai_bfcl": {"per_item_effective_scores": [0.85] * 128},
                "ifbench_test": {"per_item_effective_scores": [0.80] * 96},
                "math_500": {"per_item_effective_scores": [0.75] * 50},
            }
        },
        local_cache_dir=tmp_path,
    )

    hit = dl.lookup_offline_stock_baseline(
        "fast-gemma4",
        stock_cache_key=key,
        chip="Apple M5",
        local_cache_dir=tmp_path,
    )
    assert hit is not None
    assert hit["cache_source"] == "local_cache"
    scores = dl.extract_stock_suite_scores(hit, "cat4_liquidai_bfcl")
    assert scores is not None and len(scores) == 128

    receipt = dl.run_dev_loop(
        packages=["fast-gemma4"],
        layers=["C"],
        dry_run=True,
        host_mem_gb=24.0,
        stock_cache_key=key,
        stock_cache_dir=tmp_path,
    )
    layer_c = receipt["packages"][0]["layers"]["C"]
    assert layer_c["stock_baseline_status"] == "cache_hit"
    assert layer_c["stock_cache_source"] == "local_cache"
    assert layer_c["ipt_canary_slot"]["status"] == "hook_slot_ready_unpopulated"

    # Populated IPT canary slot executes through evaluate_layer_c_suites.
    populated_lock = {
        "regression_pins": {
            "fs_jb9n_ipt_canary_slot": {
                "slot_id": "fs-jb9n-ipt-canary",
                "ticket": "fs-jb9n",
                "enabled": True,
                "items": [{"item_id": f"ipt_{i}", "stratum": f"s{i % 4}"} for i in range(64)],
            }
        }
    }
    ipt_eval = dl.evaluate_ipt_canary_slot(
        populated_lock,
        baseline_scores=[0.8] * 64,
        candidate_scores=[0.95] * 64,
    )
    assert ipt_eval["verdict"] == "PASS"
    assert ipt_eval["gating"] is True


# ---------------------------------------------------------------------------
# 6. Uniform `first_token_logits` Across All 4 LLM Engines (CPU Stubs/Mocks)
# ---------------------------------------------------------------------------


def test_fast_gemma4_first_token_logits_standard_and_remapped_cpu() -> None:
    import mlx.core as mx
    from fast_gemma4.engine import FastGemma4Engine

    v_full = 20
    hidden_dim = 6
    softcap_calls: list[bool] = []
    full_head_calls: list[bool] = []

    rng = np.random.default_rng(11)
    w_full = rng.normal(0.0, 0.5, size=(v_full, hidden_dim)).astype(np.float32)

    class _FakeGemma4Model:
        window_size = 512
        remapper = None

        def __init__(self) -> None:
            self.embed_tokens = SimpleNamespace(weight=mx.array(w_full))

        def prefill_prefix(self, sys_ids: list[int]) -> dict[str, Any]:
            assert sys_ids == []
            return {"l_sys": 0}

        def make_batch_cache(self, pkv: dict[str, Any], b_sz: int, **kwargs: Any) -> dict[str, Any]:
            return {"batch_size": b_sz, "l_sys": 0}

        def prefill_suffix_batch(
            self, wave_ids: list[list[int]], cache: dict[str, Any], *, apply_softcap: bool = True
        ) -> tuple[Any, Any]:
            softcap_calls.append(apply_softcap)
            b_sz = len(wave_ids)
            x_np = np.stack([np.full((1, hidden_dim), float(sum(ids)), dtype=np.float32) for ids in wave_ids], axis=0)
            cache["_last_x_in"] = mx.array(x_np)
            raw = x_np @ w_full.T
            if apply_softcap:
                raw = 30.0 * np.tanh(raw / 30.0)
            return mx.array(raw), mx.zeros((b_sz,), dtype=mx.int32)

        def compute_full_vocab_logits_1d(self, x_row: Any, *, apply_softcap: bool = True) -> np.ndarray:
            full_head_calls.append(apply_softcap)
            raw = np.asarray(x_row, dtype=np.float32).reshape(-1) @ w_full.T
            if apply_softcap:
                raw = 30.0 * np.tanh(raw / 30.0)
            return raw.astype(np.float32)

    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    eng.model = _FakeGemma4Model()
    eng.tokenizer = SimpleNamespace(bos_token_id=2)
    eng._gpu_lock = threading.Lock()
    eng.encode_prompts = lambda prompts, **kw: [[i + 1, i + 2] for i, _ in enumerate(prompts)]  # type: ignore[assignment]

    # Empty prompts -> (0, V_full) float32
    empty = eng.first_token_logits([])
    assert empty.shape == (0, v_full) and empty.dtype == np.float32

    # Standard path (remapper is None)
    out_std = eng.first_token_logits(["p0", "p1", "p2"], batch_size=2)
    assert out_std.shape == (3, v_full)
    assert out_std.dtype == np.float32
    assert out_std.flags.c_contiguous
    assert softcap_calls == [True, True]

    # Remapped path (remapper is not None -> must call compute_full_vocab_logits_1d(..., apply_softcap=True))
    eng.model.remapper = object()
    out_remap = eng.first_token_logits(["p0", "p1", "p2"], batch_size=2)
    assert out_remap.shape == (3, v_full)
    assert full_head_calls == [True, True, True]
    assert np.allclose(out_remap, out_std, atol=1e-5)


def test_fast_qwen3_first_token_logits_all_three_head_modes_cpu() -> None:
    import mlx.core as mx
    import mlx.nn as nn
    from fast_qwen3.engine import FastQwen3Engine
    from fast_qwen3.model import PermutedTiedEmbedding

    v_full = 16
    hidden_dim = 8
    rng = np.random.default_rng(29)
    # Exactly representable dot products isolate vocabulary ordering across GPU math modes.
    orig_w = rng.integers(-16, 17, size=(v_full, hidden_dim)).astype(np.float32) / 16
    h_vecs = rng.integers(-16, 17, size=(3, hidden_dim)).astype(np.float32) / 8
    expected_orig = (h_vecs @ orig_w.T).astype(np.float32)

    class _FakeTok:
        eos_token_id = 1

        def encode_chat(self, prompt: str, *, system_prompt: str | None = None, enable_thinking: bool = False) -> list[int]:
            assert enable_thinking is False
            idx = int(prompt.split("_")[1])
            return [10 + idx, 20 + idx]

    def _make_engine(model_obj: Any, new_to_old: np.ndarray | None = None) -> FastQwen3Engine:
        eng = FastQwen3Engine.__new__(FastQwen3Engine)
        eng.model = model_obj
        eng.tokenizer = _FakeTok()
        eng._lock = threading.RLock()
        eng._new_to_old = (
            new_to_old if new_to_old is not None else np.arange(v_full, dtype=np.int32)
        )
        eng._resolve_kv_i8 = lambda bs, kv_alloc: False  # type: ignore[assignment]
        eng._prefill_tail_chunked = (  # type: ignore[assignment]
            lambda cache, ids, keep_tail_hidden=1, **_kw: mx.array(h_vecs[ids[0] - 10]).reshape(1, 1, hidden_dim)
        )
        return eng

    # --- Case 1: PermutedTiedEmbedding tied (lm_head=None, _cold_lm_head=None) ---
    orig_emb = nn.Embedding(v_full, hidden_dim)
    orig_emb.weight = mx.array(orig_w)
    perm_to_old = np.asarray([7, 2, 15, 0, 9, 4, 12, 1, 14, 6, 3, 11, 5, 13, 8, 10], dtype=np.int32)
    perm_emb = PermutedTiedEmbedding(orig_emb, perm_to_old, leading_k=8)
    perm_emb.use_leading_slice = True  # Even when leading_slice is active, full_vocab=True returns all V in perm order!

    class _PermModel:
        cfg = SimpleNamespace(vocab_size=v_full, tie_word_embeddings=True)
        embed_tokens = perm_emb
        lm_head = None
        _cold_lm_head = None
        vocab_remap = None
        has_full_vocab_fallback = True

        def make_cache(self, **kwargs: Any) -> list[Any]:
            return []

        def project_logits(self, h: Any, *, full_vocab: bool = False) -> Any:
            assert full_vocab is True
            return self.embed_tokens.as_linear(h, full_vocab=True)

    eng_perm = _make_engine(_PermModel())
    out_perm = eng_perm.first_token_logits(["p_0", "p_1", "p_2"], batch_size=2)
    assert out_perm.shape == (3, v_full) and out_perm.dtype == np.float32
    assert np.allclose(out_perm, expected_orig, atol=1e-5)
    # Confirm raw permuted order would NOT have matched (proves un-permutation via old_to_perm ran!).
    raw_permuted = expected_orig[:, perm_to_old]
    assert not np.allclose(raw_permuted, expected_orig, atol=1e-3)

    # --- Case 2: _cold_lm_head present (already in original ID order) ---
    class _ColdModel:
        cfg = SimpleNamespace(vocab_size=v_full, tie_word_embeddings=False)
        embed_tokens = orig_emb
        lm_head = object()
        _cold_lm_head = object()
        vocab_remap = object()
        has_full_vocab_fallback = True

        def make_cache(self, **kwargs: Any) -> list[Any]:
            return []

        def project_logits(self, h: Any, *, full_vocab: bool = False) -> Any:
            assert full_vocab is True
            return mx.matmul(h, mx.array(orig_w.T))

    eng_cold = _make_engine(_ColdModel())
    out_cold = eng_cold.first_token_logits(["p_0", "p_1", "p_2"], batch_size=3)
    assert np.allclose(out_cold, expected_orig, atol=1e-5)

    # --- Case 3: standard lm_head + empty prompts + pruned-without-cold finite -1e9 fallback ---
    class _StdModel:
        cfg = SimpleNamespace(vocab_size=v_full, tie_word_embeddings=False)
        embed_tokens = orig_emb
        lm_head = object()
        _cold_lm_head = None
        vocab_remap = None
        has_full_vocab_fallback = False

        def make_cache(self, **kwargs: Any) -> list[Any]:
            return []

        def project_logits(self, h: Any, *, full_vocab: bool = False) -> Any:
            return mx.matmul(h, mx.array(orig_w.T))

    eng_std = _make_engine(_StdModel())
    assert eng_std.first_token_logits([]).shape == (0, v_full)
    out_std = eng_std.first_token_logits(["p_0", "p_1", "p_2"], batch_size=1)
    assert np.allclose(out_std, expected_orig, atol=1e-5)

    pruned_n2o = np.asarray([1, 4, 9, 12], dtype=np.int32)

    class _PrunedNoColdModel:
        cfg = SimpleNamespace(vocab_size=v_full, tie_word_embeddings=False)
        embed_tokens = orig_emb
        lm_head = object()
        _cold_lm_head = None
        vocab_remap = object()
        has_full_vocab_fallback = False

        def make_cache(self, **kwargs: Any) -> list[Any]:
            return []

        def project_logits(self, h: Any, *, full_vocab: bool = False) -> Any:
            return mx.matmul(h, mx.array(orig_w[pruned_n2o].T))

    eng_pruned = _make_engine(_PrunedNoColdModel(), new_to_old=pruned_n2o)
    out_pruned = eng_pruned.first_token_logits(["p_0", "p_1"], batch_size=2)
    assert np.all(np.isfinite(out_pruned))
    assert np.allclose(out_pruned[:, pruned_n2o], expected_orig[:2, pruned_n2o], atol=1e-5)
    cold_mask = np.ones(v_full, dtype=bool)
    cold_mask[pruned_n2o] = False
    assert np.allclose(out_pruned[:, cold_mask], -1e9)


def test_fast_gpt_oss_first_token_logits_cold_head_and_standard_cpu() -> None:
    import mlx.core as mx
    from fast_gpt_oss.engine import FastGptOssEngine

    v_full = 18
    pruned_n2o = np.asarray([0, 3, 5, 7, 11, 13], dtype=np.int32)
    rng = np.random.default_rng(41)
    full_truth = rng.normal(0.0, 1.5, size=(2, v_full)).astype(np.float32)
    seen_efforts: list[str] = []
    cold_calls: list[int] = []

    class _FakeGptOssModel:
        full_vocab_size = v_full
        new_to_old = pruned_n2o
        _cold_lm_head: Any = {"ids": np.setdiff1d(np.arange(v_full), pruned_n2o)}
        _last_hf_2d: Any = None

        def make_b1_cache(self, cap: int) -> list[dict[str, Any]]:
            return [{"cap": cap}]

        def forward_b1(self, tokens: Any, cache: Any, last_only: bool = True) -> Any:
            assert last_only is True
            idx = int(np.asarray(tokens)[0, 0]) - 10
            self._last_hf_2d = mx.array([[float(idx)]], dtype=mx.float32)
            pruned = full_truth[idx, pruned_n2o]
            return mx.array(pruned.reshape(1, 1, -1))

        def compute_full_logits_1d(self, raw: np.ndarray, *, row_idx: int = 0, hf_2d: Any = None) -> np.ndarray:
            idx = int(round(float(np.asarray(hf_2d)[0, 0])))
            cold_calls.append(idx)
            assert np.allclose(raw, full_truth[idx, pruned_n2o], atol=1e-5)
            return full_truth[idx].copy()

    eng = FastGptOssEngine.__new__(FastGptOssEngine)
    eng.model = _FakeGptOssModel()
    eng.tokenizer = SimpleNamespace(eos_token_id=199999)
    eng._lock = threading.RLock()

    def _fake_encode(prompts: list[str], *, system_prompt: str | None = None, use_chat_template: bool = True, reasoning_effort: str = "low") -> list[list[int]]:
        seen_efforts.append(reasoning_effort)
        return [[10 + i, 20 + i] for i in range(len(prompts))]

    eng.encode_prompts = _fake_encode  # type: ignore[assignment]

    assert eng.first_token_logits([]).shape == (0, v_full)
    out_cold = eng.first_token_logits(["a", "b"], batch_size=1)
    assert seen_efforts == ["skip"]
    assert cold_calls == [0, 1]
    assert out_cold.shape == (2, v_full) and out_cold.dtype == np.float32
    assert np.allclose(out_cold, full_truth, atol=1e-5)

    # Pruned without cold head -> scatters pruned values into original indices, finite -1e9 elsewhere.
    eng.model._cold_lm_head = None
    out_scatter = eng.first_token_logits(["a", "b"], batch_size=2)
    assert np.all(np.isfinite(out_scatter))
    assert np.allclose(out_scatter[:, pruned_n2o], full_truth[:, pruned_n2o], atol=1e-5)
    cold_mask = np.ones(v_full, dtype=bool)
    cold_mask[pruned_n2o] = False
    assert np.allclose(out_scatter[:, cold_mask], -1e9)
    # Finite fallback must pass compute_per_file_kl cleanly without raising.
    kl_res = dl.evaluate_layer_a_kl_gate(out_scatter, out_scatter.copy(), track="kernel_parity")
    assert kl_res["verdict"] == "PASS"

    # Chunked prefill (>512 tokens) + _last_hf_2d cleanup in finally.
    chunk_lens: list[int] = []

    def _chunk_encode(prompts: list[str], **kw: Any) -> list[list[int]]:
        return [list(range(10, 10 + 1300)) for _ in prompts]

    def _chunk_forward_b1(tokens: Any, cache: Any, last_only: bool = True) -> Any:
        assert last_only is True
        chunk_lens.append(int(tokens.shape[1]))
        eng.model._last_hf_2d = mx.array([[0.0]], dtype=mx.float32)
        return mx.array(full_truth[0, pruned_n2o].reshape(1, 1, -1))

    eng.encode_prompts = _chunk_encode  # type: ignore[assignment]
    eng.model.forward_b1 = _chunk_forward_b1  # type: ignore[assignment]
    out_long = eng.first_token_logits(["long_prompt"], batch_size=1)
    assert chunk_lens == [512, 512, 276]
    assert out_long.shape == (1, v_full)
    assert eng.model._last_hf_2d is None


def test_fast_qwen4_first_token_logits_lock_and_cold_head_cpu() -> None:
    import mlx.core as mx
    from fast_qwen4.chat import Qwen4ChatEncoder
    from fast_qwen4.engine import FastQwen4Engine

    v_full = 24
    rng = np.random.default_rng(73)
    full_truth = rng.normal(0.0, 1.0, size=(3, v_full)).astype(np.float32)
    seen_efforts: list[str] = []

    class _TrackingLock:
        def __init__(self) -> None:
            self.entries = 0
            self.held = False

        def __enter__(self) -> "_TrackingLock":
            self.entries += 1
            self.held = True
            return self

        def __exit__(self, *args: object) -> None:
            self.held = False

    lock = _TrackingLock()

    class _FakeQwen4Model:
        active_vocab_size = v_full
        sample_indices = np.asarray([0, 2, 4, 6], dtype=np.int32)
        _cold_lm_head: Any = object()
        config = SimpleNamespace(eos_id=151645)

        def compute_full_logits_1d(self, hidden: Any) -> Any:
            assert lock.held is True
            idx = int(round(float(np.asarray(hidden)[0, 0])))
            if self._cold_lm_head is None:
                return mx.array(full_truth[idx, self.sample_indices])
            return mx.array(full_truth[idx])

    eng = FastQwen4Engine.__new__(FastQwen4Engine)
    eng._lock = lock
    eng._closed = False
    eng.model = _FakeQwen4Model()
    eng.tokenizer = SimpleNamespace(bos_token_id=1)
    eng.new_to_old = eng.model.sample_indices

    def _validated_encode(p: str, **kw: Any) -> list[int]:
        effort = kw["reasoning_effort"]
        # Validate against real Qwen4ChatEncoder.normalize_thinking_controls (P0-1 regression guard!).
        norm = Qwen4ChatEncoder.normalize_thinking_controls(
            enable_thinking=kw["enable_thinking"],
            reasoning_effort=effort,
        )
        seen_efforts.append(norm)
        return [int(p.split("_")[1]), 99]

    eng._encode_batch_prompt = _validated_encode  # type: ignore[assignment]
    eng._make_b1_cache = lambda cap: {"cap": cap}  # type: ignore[assignment]
    eng._prefill = lambda ids, cache: mx.array([[float(ids[0])]], dtype=mx.float32)  # type: ignore[assignment]

    assert eng.first_token_logits([]).shape == (0, v_full)
    out = eng.first_token_logits(["q_0", "q_1", "q_2"], batch_size=2)
    assert lock.entries == 2  # empty + non-empty both acquire lock cleanly
    assert seen_efforts == ["off", "off", "off"]
    assert out.shape == (3, v_full) and out.dtype == np.float32
    assert np.allclose(out, full_truth, atol=1e-5)

    # Pruned without cold head -> finite -1e9 scatter fallback (P1-5).
    eng.model._cold_lm_head = None
    out_pruned = eng.first_token_logits(["q_0"], batch_size=1)
    assert np.all(np.isfinite(out_pruned))
    assert np.allclose(out_pruned[0, eng.new_to_old], full_truth[0, eng.new_to_old], atol=1e-5)

    # Real close() sets self._closed = True AND self.model = None (P1-3): must raise RuntimeError, not AttributeError!
    eng._closed = True
    eng.model = None
    with pytest.raises(RuntimeError, match="closed"):
        eng.first_token_logits(["q_0"])
    with pytest.raises(RuntimeError, match="closed"):
        eng.first_token_logits([])


# ---------------------------------------------------------------------------
# 7. Lockfile Schema Integrity, MINCE N >= 64 Floor & Leak Cleanliness
# ---------------------------------------------------------------------------


def test_dev_loop_canaries_lock_schema_mince_and_leak_clean_cpu() -> None:
    lock_path = dl.DEFAULT_LOCK_PATH
    raw_text = lock_path.read_text(encoding="utf-8")
    leak_re, leak_home_re = _makefile_leak_regexes()
    assert leak_re.search(raw_text) is None, "LEAK_PATTERN hit in dev_loop_canaries.lock.json!"
    assert leak_home_re.search(raw_text) is None, "LEAK_HOME_PATTERN hit in dev_loop_canaries.lock.json!"

    doc, sha = dl.load_dev_loop_lock(lock_path)
    assert doc["schema_version"] == 1
    assert len(sha) == 64

    # Verify all required MINCE-calibrated benchmarks & N >= 64 floor (or explicit <100 small-pool annotation).
    benchmarks = doc["benchmarks"]
    required_benchmarks = {
        "nanobeir_en3": (64, 150),
        "legalbench_rag_isolated": (64, 175),
        "legalbench_rag_coarse2k": (64, 175),
        "liquidai_extraction": (96, 150),
        "bfcl_v3": (128, 150),
        "cat4_liquidai_bfcl": (128, 300),
        "ifbench_test": (96, 100),
        "mmlu_redux_2": (285, 285),
        "cat3_ifbench_mmlu_math500": (435, 435),
        "ragtruth": (600, 600),
        "clinc_oos": (550, 550),
        "reward_bench_2": (250, 250),
        "math_500": (50, 50),
        "ocr_hard_slice_96": (96, 96),
    }
    for name, (exp_stage1, exp_full) in required_benchmarks.items():
        assert name in benchmarks, f"Missing benchmark {name}"
        b = benchmarks[name]
        assert int(b["stage1_n"]) == exp_stage1
        assert int(b["full_n"]) == exp_full
        if int(b["stage1_n"]) < 64:
            assert b.get("small_pool_full_eval") is True
            assert b.get("small_pool_reason")
        else:
            assert int(b["min_pool_size"]) >= 64

    # Verify 16..32 TASA prefixes covering all 5 domains + deterministic 8K needle expansion.
    tasa = doc["tasa_prefixes"]
    assert 16 <= len(tasa) <= 32
    domains = {p["domain"] for p in tasa}
    assert domains == {"prose", "code", "math", "json_mid_array", "long_needle_8k"}
    needle_entries = [p for p in tasa if p["domain"] == "long_needle_8k"]
    assert len(needle_entries) >= 2
    for ne in needle_entries:
        shared, prompt_txt = dl.expand_tasa_prefix(ne)
        assert shared
        assert ne["needle"] in prompt_txt
        assert len(prompt_txt) >= 20_000  # ~8K tokens at ~4 chars/token

    # Verify fs-jb9n IPT canary hook slot & Qwen3 nested-array JSON pins.
    pins = doc["regression_pins"]
    ipt_slot = pins["fs_jb9n_ipt_canary_slot"]
    assert ipt_slot["ticket"] == "fs-jb9n"
    assert ipt_slot["slot_id"] == "fs-jb9n-ipt-canary"
    q3_pins = pins["qwen3_nested_array_json_pins"]
    assert "fast-qwen3" in q3_pins["target_packages"]
    assert len(q3_pins["cases"]) >= 3


# ---------------------------------------------------------------------------
# 8. End-to-End `--dry-run` CLI Across All 9 Packages & Live Mock Single-Load
# ---------------------------------------------------------------------------


def test_dev_loop_cli_dry_run_all_packages_cpu(tmp_path: Path) -> None:
    out_json = tmp_path / "all_packages_dry_run.json"
    rc = dl.main(
        [
            "--packages",
            "all",
            "--layers",
            "A,B,C",
            "--track",
            "kernel_parity",
            "--isolation",
            "auto",
            "--triage-order",
            "exchangeable",
            "--host-mem-gb",
            "24",
            "--dry-run",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    receipt = json.loads(out_json.read_text(encoding="utf-8"))
    assert receipt["schema_version"] == "dev_loop_receipt.v1"
    assert receipt["dry_run"] is True
    assert receipt["gating"] is True
    assert receipt["triage_only"] is False
    assert receipt["verdict"] == "PASS"

    pkgs_by_name = {row["package"]: row for row in receipt["packages"]}
    expected_pkgs = {
        "fast-gemma4",
        "fast-qwen3",
        "fast-qwen4",
        "fast-gpt-oss",
        "fast-bge-small",
        "fast-embeddinggemma-2",
        "fast-pplx",
        "fast-ocr",
        "fast-decision-models",
    }
    assert set(pkgs_by_name.keys()) == expected_pkgs

    for pkg, row in pkgs_by_name.items():
        assert set(row["layers"].keys()) == {"A", "B", "C"}
        assert row["layers"]["B"]["n_shapes"] == 5
        if pkg in ("fast-qwen4", "fast-gpt-oss"):
            assert row["isolation_mode"] == "isolated"
            assert row["budget_sec"] == 120.0
        else:
            assert row["isolation_mode"] == "single"
            assert row["budget_sec"] == 60.0

    # Disagreement triage CLI emits non-gating receipt cleanly.
    triage_json = tmp_path / "triage_dry_run.json"
    rc_triage = dl.main(
        [
            "--packages",
            "fast-gemma4",
            "--layers",
            "C",
            "--triage-order",
            "disagreement",
            "--dry-run",
            "--output",
            str(triage_json),
        ]
    )
    assert rc_triage == 0
    t_rec = json.loads(triage_json.read_text(encoding="utf-8"))
    assert t_rec["gating"] is False
    assert t_rec["triage_only"] is True
    assert t_rec["verdict"] == "TRIAGE_ONLY"


def test_dev_loop_live_single_load_ref_capture_and_kill_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dl, "gpu_validation_lock", lambda **kw: nullcontext(None))
    monkeypatch.setattr(dl, "read_host_swap_used_mib", lambda: 0.0)

    rng = np.random.default_rng(55)
    base_logits = rng.normal(0.0, 2.0, size=(24, 32)).astype(np.float32)

    class _MockLlmEngine:
        def __init__(self, logits: np.ndarray) -> None:
            self._logits = logits
            self.closed = False

        def first_token_logits(self, prompts: list[str], **kw: Any) -> np.ndarray:
            return self._logits[: len(prompts)].copy()

        def close(self) -> None:
            self.closed = True

    ref_dir = tmp_path / "refs"
    # 1) First run captures reference logits.
    r1 = dl.run_dev_loop(
        packages=["fast-gemma4"],
        layers=["A"],
        ref_dir=ref_dir,
        capture_ref=True,
        host_mem_gb=24.0,
        engine_factory=lambda _pkg: _MockLlmEngine(base_logits),
    )
    assert r1["verdict"] == "CAPTURED_REF"
    assert r1["packages"][0]["layers"]["A"]["captured_reference"] is True

    # 2) Identical candidate passes kernel_parity gate.
    r2 = dl.run_dev_loop(
        packages=["fast-gemma4"],
        layers=["A"],
        track="kernel_parity",
        ref_dir=ref_dir,
        host_mem_gb=24.0,
        engine_factory=lambda _pkg: _MockLlmEngine(base_logits),
    )
    assert r2["verdict"] == "PASS"

    # 3) Corrupted candidate triggers KILL.
    r3 = dl.run_dev_loop(
        packages=["fast-gemma4"],
        layers=["A"],
        track="kernel_parity",
        ref_dir=ref_dir,
        host_mem_gb=24.0,
        engine_factory=lambda _pkg: _MockLlmEngine(-base_logits),
    )
    assert r3["verdict"] == "KILL"


# ---------------------------------------------------------------------------
# 9. Review Fix Regressions (P0-2..P0-5, P1-1..P1-2, P2-1..P2-5 & Wave 2D CLI)
# ---------------------------------------------------------------------------


def test_live_run_dev_loop_with_real_swap_window_info_dict_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_shared.bench import SwapWindowInfo, read_host_swap_used_mib

    cur_swap = read_host_swap_used_mib()
    real_info = SwapWindowInfo(
        label="test_dev_loop",
        lock_path=str(tmp_path / "hw.lock"),
        t_acq=0.0,
        wait_s=0.0,
        swap_start_mib=cur_swap,
    )
    real_info.finalize()
    real_info["swap_delta_mib"] = 0.0
    monkeypatch.setattr(dl, "gpu_validation_lock", lambda **kw: nullcontext(real_info))

    logits = np.ones((24, 16), dtype=np.float32)

    class _MockEng:
        def first_token_logits(self, prompts: list[str], **kw: Any) -> np.ndarray:
            return logits[: len(prompts)]

        def encode_prompts(self, prompts: list[str], **kw: Any) -> list[list[int]]:
            return [[1, 2, 3, 4, 10 + i] for i in range(len(prompts))]

    r = dl.run_dev_loop(
        packages=["fast-gemma4"],
        layers=["A"],
        ref_dir=tmp_path / "refs",
        capture_ref=True,
        host_mem_gb=24.0,
        engine_factory=lambda _pkg: _MockEng(),
    )
    assert r["verdict"] == "CAPTURED_REF"
    assert r["packages"][0]["swap_delta_mib"] == 0.0

    # Second run validates truthful LCP shared-prefix exclusion telemetry (P2-2) under default fast depth (16 prefixes).
    r2 = dl.run_dev_loop(
        packages=["fast-gemma4"],
        layers=["A"],
        ref_dir=tmp_path / "refs",
        host_mem_gb=24.0,
        engine_factory=lambda _pkg: _MockEng(),
    )
    assert r2["verdict"] == "PASS"
    assert r2["dev_depth"] == "fast"
    excl = r2["packages"][0]["layers"]["A"]["shared_prefix_exclusion"]
    assert excl["lcp_tokens"] == 4
    assert excl["excluded_shared_prefix_tokens"] == 4 * 16

    # Full depth uses its own non-colliding ref file and runs all 24 TASA prefixes.
    r_full_cap = dl.run_dev_loop(
        packages=["fast-gemma4"],
        layers=["A"],
        dev_depth="full",
        ref_dir=tmp_path / "refs",
        capture_ref=True,
        host_mem_gb=24.0,
        engine_factory=lambda _pkg: _MockEng(),
    )
    assert r_full_cap["verdict"] == "CAPTURED_REF"
    r_full = dl.run_dev_loop(
        packages=["fast-gemma4"],
        layers=["A"],
        dev_depth="full",
        ref_dir=tmp_path / "refs",
        host_mem_gb=24.0,
        engine_factory=lambda _pkg: _MockEng(),
    )
    assert r_full["verdict"] == "PASS"
    assert r_full["packages"][0]["layers"]["A"]["shared_prefix_exclusion"]["excluded_shared_prefix_tokens"] == 4 * 24

    # Mismatched reference prompt_ids must raise ValueError (P2-2).
    dl.save_layer_a_reference(
        tmp_path / "refs",
        "fast-gemma4",
        r["lock_sha256"],
        logits,
        prompt_ids=["stale_id"] * 24,
    )
    with pytest.raises(ValueError, match="prompt_ids mismatch"):
        dl.run_dev_loop(
            packages=["fast-gemma4"],
            layers=["A"],
            ref_dir=tmp_path / "refs",
            host_mem_gb=24.0,
            engine_factory=lambda _pkg: _MockEng(),
        )


def test_live_engine_registry_all_nine_packages_and_non_llm_adapters_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_classes = {
        "fast-gemma4": "FastGemma4Engine",
        "fast-qwen3": "FastQwen3Engine",
        "fast-gpt-oss": "FastGptOssEngine",
        "fast-qwen4": "FastQwen4Engine",
        "fast-bge-small": "FastBgeSmall",
        "fast-embeddinggemma-2": "FastEmbeddingGemma2",
        "fast-pplx": "FastPplx",
        "fast-ocr": "FastOCR",
        "fast-decision-models": "LayaAneBackend",
    }
    assert set(dl.LIVE_ENGINE_REGISTRY.keys()) == set(expected_classes.keys())
    for pkg, expected_cls_name in expected_classes.items():
        cls, kwargs = dl.resolve_live_engine_class(pkg)
        assert cls.__name__ == expected_cls_name
        assert isinstance(kwargs, dict)

    monkeypatch.setattr(dl, "gpu_validation_lock", lambda **kw: nullcontext(None))
    monkeypatch.setattr(dl, "read_host_swap_used_mib", lambda: 0.0)

    # Encoder exposing ONLY .encode_texts() (matching FastBgeSmall & FastEmbeddingGemma2)
    class _EncodeTextsOnlyEngine:
        def encode_texts(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
            return np.ones((len(texts), 16), dtype=np.float32)

    r_enc = dl.run_dev_loop(
        packages=["fast-bge-small"],
        layers=["A", "B"],
        ref_dir=tmp_path / "refs_enc",
        capture_ref=True,
        host_mem_gb=24.0,
        engine_factory=lambda _pkg: _EncodeTextsOnlyEngine(),
    )
    assert r_enc["packages"][0]["layers"]["A"]["verdict"] == "CAPTURED_REF"
    assert r_enc["packages"][0]["layers"]["B"]["verdict"] == "PASS"

    # OCR engine exposing .ocr_images()
    class _MockOcrEngine:
        def ocr_images(self, images: list[Any]) -> list[Any]:
            return [SimpleNamespace(text=f"INVOICE #{i} PAID") for i in range(len(images))]

    r_ocr = dl.run_dev_loop(
        packages=["fast-ocr"],
        layers=["A", "B"],
        ref_dir=tmp_path / "refs_ocr",
        capture_ref=True,
        host_mem_gb=24.0,
        engine_factory=lambda _pkg: _MockOcrEngine(),
    )
    assert r_ocr["packages"][0]["layers"]["A"]["mode"] == "ocr_parity"
    assert r_ocr["packages"][0]["layers"]["B"]["verdict"] == "PASS"

    # Decision engine exposing .encode_item() + .score_noul_batch()
    class _MockLayaEngine:
        def encode_item(self, state: dict[str, Any], qdef: dict[str, Any]) -> dict[str, Any]:
            return {"len": len(str(state.get("text", "")))}

        def score_noul_batch(self, items: list[dict[str, Any]]) -> list[float]:
            return [0.85 for _ in items]

    r_dec = dl.run_dev_loop(
        packages=["fast-decision-models"],
        layers=["A", "B"],
        ref_dir=tmp_path / "refs_dec",
        capture_ref=True,
        host_mem_gb=24.0,
        engine_factory=lambda _pkg: _MockLayaEngine(),
    )
    assert r_dec["packages"][0]["layers"]["A"]["mode"] == "decision_parity"
    assert r_dec["packages"][0]["layers"]["B"]["verdict"] == "PASS"


def test_live_layer_b_nested_json_schema_rolling_cache_and_24gb_qwen4_cap_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_doc, _ = dl.load_dev_loop_lock()
    host_info = {"brand": "Apple M5", "mem_gb": 24.0, "empirical_dram_gbs": 153.6}

    # P1-1: 22.2 decimal GB on 24 GiB M5 (25.77 decimal GB) PASSes for fast-qwen4 (92% = 23.71 GB) when swap=0,
    # KILLs if swap > 0, and KILLs for non-large model at 21.0 GB (80% = 20.62 GB).
    assert (
        dl.evaluate_layer_b_shape_gate(
            peak_combined_gb=22.2, swap_delta_mib=0.0, host_mem_gb=24.0, pkg="fast-qwen4"
        )["verdict"]
        == "PASS"
    )
    assert (
        dl.evaluate_layer_b_shape_gate(
            peak_combined_gb=22.2, swap_delta_mib=0.2, host_mem_gb=24.0, pkg="fast-qwen4"
        )["verdict"]
        == "KILL"
    )
    assert (
        dl.evaluate_layer_b_shape_gate(
            peak_combined_gb=21.0, swap_delta_mib=0.0, host_mem_gb=24.0, pkg="fast-gemma4"
        )["verdict"]
        == "KILL"
    )

    # P1-1 (_rolling_cache.clear), P1-2 (nested json_schema on shape 3), P2-4 (reasoning_effort="skip" for gpt-oss).
    seen_schemas: list[Any] = []
    seen_efforts: list[Any] = []
    cache_sizes_at_call: list[int] = []

    class _SpyBatchEngine:
        def __init__(self) -> None:
            self._rolling_cache: dict[str, Any] = {"stale": 1}

        def generate_batch(
            self,
            prompts: list[str],
            *,
            system_prompt: str | None = None,
            json_schema: dict[str, Any] | None = None,
            max_tokens: int = 64,
            temperature: float = 0.0,
            batch_size: int = 1,
            reasoning_effort: str | None = None,
        ) -> Any:
            cache_sizes_at_call.append(len(self._rolling_cache))
            self._rolling_cache["populated"] = len(prompts)
            seen_schemas.append(json_schema)
            seen_efforts.append(reasoning_effort)
            return SimpleNamespace(items=[SimpleNamespace(token_ids=[1, 2, 3]) for _ in prompts])

    monkeypatch.setattr(
        dl,
        "measure_peak_memory",
        lambda probe, include_mlx=False: {
            "peak_combined_with_model_mapped_gb": 12.0,
            "swap_used_mib": 100.0,
        },
    )
    monkeypatch.setattr(dl, "read_host_swap_used_mib", lambda: 100.0)

    eng = _SpyBatchEngine()
    res_b = dl._run_layer_b_live(
        "fast-gpt-oss",
        eng,
        host_info=host_info,
        lock_doc=lock_doc,
        long_ctx=8192,
    )
    assert res_b["verdict"] == "PASS"
    assert res_b["n_shapes"] == 5
    # Rolling cache was cleared before EVERY shape and after the final shape.
    assert cache_sizes_at_call == [0, 0, 0, 0, 0]
    assert len(eng._rolling_cache) == 0
    # Shape 3 (index 2) passed the pinned nested-array json_schema!
    assert seen_schemas[2] is not None and "properties" in seen_schemas[2]
    assert all(s is None for idx, s in enumerate(seen_schemas) if idx != 2)
    assert seen_efforts == ["skip"] * 5
    assert res_b["shapes"][2]["schema_constrained"] is True
    assert res_b["shapes"][2]["roofline"]["effective_batch_slots"] == 8
    assert res_b["shapes"][2]["roofline"]["requested_batch_size"] == 32

    # Dead-End #45: 35B fast-qwen4 on <= 28 GB clamps b32_shared_prefix_nested_json & ragged_skew to B <= 4
    q4_batch_sizes: list[int] = []
    q4_prompt_counts: list[int] = []

    class _SpyQwen4Engine:
        def generate_batch(self, prompts: list[str], *, batch_size: int = 1, **_kw: Any) -> Any:
            q4_prompt_counts.append(len(prompts))
            q4_batch_sizes.append(int(batch_size))
            return SimpleNamespace(items=[SimpleNamespace(token_ids=[1, 2, 3]) for _ in prompts])

    res_q4_b = dl._run_layer_b_live(
        "fast-qwen4",
        _SpyQwen4Engine(),
        host_info=host_info,
        lock_doc=lock_doc,
        long_ctx=8192,
    )
    assert res_q4_b["verdict"] == "PASS"
    assert q4_batch_sizes == [1, 8, 4, 4, 1]
    assert q4_prompt_counts == [1, 8, 4, 4, 1]
    assert res_q4_b["shapes"][2]["roofline"]["effective_batch_slots"] == 4
    assert res_q4_b["shapes"][2]["roofline"]["requested_batch_size"] == 32
    assert res_q4_b["shapes"][3]["roofline"]["effective_batch_slots"] == 4
    assert res_q4_b["shapes"][3]["roofline"]["requested_batch_size"] == 20


def test_live_layer_c_real_execution_cached_baseline_and_no_baseline_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dl, "gpu_validation_lock", lambda **kw: nullcontext(None))
    monkeypatch.setattr(dl, "read_host_swap_used_mib", lambda: 0.0)

    schema = {
        "type": "object",
        "required": ["entity"],
        "additionalProperties": False,
        "properties": {"entity": {"type": "string"}},
    }
    synthetic_lq_items = [
        {
            "id": f"lq_{i:03d}",
            "stratum": f"s{i % 4}",
            "document": f"Entity name is Corp-{i}.",
            "schema": schema,
            "extraction": {"entity": f"Corp-{i}"},
        }
        for i in range(64)
    ]

    def _fake_loader(suite_name: str, stage1_n: int) -> dict[str, Any]:
        if suite_name in ("cat4_liquidai_bfcl", "liquidai_extraction"):
            return {"kind": "liquidai", "items": synthetic_lq_items}
        raise FileNotFoundError(f"not staged: {suite_name}")

    class _ExactLlmEngine:
        def __init__(self, *, corrupt: bool = False) -> None:
            self.corrupt = corrupt

        def generate(self, prompt: str, **kw: Any) -> Any:
            if self.corrupt:
                return SimpleNamespace(text="not-json", finish_reason="stop", token_ids=[1])
            m = re.search(r"Corp-(\d+)", prompt)
            ent = f"Corp-{m.group(1)}" if m else "Unknown"
            return SimpleNamespace(text=json.dumps({"entity": ent}), finish_reason="stop", token_ids=[1, 2])

    key = StockCacheKey(
        stock_pkg="public-gemma4",
        model_snapshot_sha="snap_c",
        manifest_sha="man_c",
        lock_sha="lock_c",
        chip="Apple M5",
        mem_gb=24.0,
        macos_ver="27.2",
        mlx_ver="0.32.5",
        backend_pkg_ver="0.3.1",
        omlx_patched=False,
        length_sorted=True,
        batch_size=32,
    )
    store_stock_baseline(
        key,
        {"suites": {"cat4_liquidai_bfcl": {"per_item_effective_scores": [1.0] * 64}}},
        local_cache_dir=tmp_path,
    )

    # 1) Cached baseline + exact candidate -> PASS via real evaluate_structured_extraction + aGRAPA + BB-EDGE Holm!
    r_pass = dl.run_dev_loop(
        packages=["fast-gemma4"],
        layers=["C"],
        host_mem_gb=24.0,
        stock_cache_key=key,
        stock_cache_dir=tmp_path,
        engine_factory=lambda _pkg: _ExactLlmEngine(corrupt=False),
        dataset_loader=_fake_loader,
    )
    lc_pass = r_pass["packages"][0]["layers"]["C"]
    assert lc_pass["stock_baseline_status"] == "cache_hit"
    assert lc_pass["verdict"] == "PASS"
    assert lc_pass["suites"]["cat4_liquidai_bfcl"]["candidate_mean"] == pytest.approx(1.0)

    # 2) Cached baseline + broken candidate -> KILL via real aGRAPA + BB-EDGE Holm!
    r_kill = dl.run_dev_loop(
        packages=["fast-gemma4"],
        layers=["C"],
        host_mem_gb=24.0,
        stock_cache_key=key,
        stock_cache_dir=tmp_path,
        engine_factory=lambda _pkg: _ExactLlmEngine(corrupt=True),
        dataset_loader=_fake_loader,
    )
    assert r_kill["verdict"] == "KILL"
    assert r_kill["packages"][0]["layers"]["C"]["bb_edge_holm"]["any_rejected"] is True

    # 3) Missing baseline (refresh_stock_baseline=True) -> runs & scores items, returns NO_BASELINE (NEVER PASS!).
    r_miss = dl.run_dev_loop(
        packages=["fast-gemma4"],
        layers=["C"],
        host_mem_gb=24.0,
        stock_cache_key=key,
        refresh_stock_baseline=True,
        stock_cache_dir=tmp_path,
        engine_factory=lambda _pkg: _ExactLlmEngine(corrupt=False),
        dataset_loader=_fake_loader,
    )
    lc_miss = r_miss["packages"][0]["layers"]["C"]
    assert lc_miss["stock_baseline_status"] == "cache_miss"
    assert lc_miss["verdict"] == "NO_BASELINE"
    assert lc_miss["candidate_suites"]["cat4_liquidai_bfcl"]["mean_score"] == pytest.approx(1.0)


def test_layer_c_k3_early_kill_holm_bar_and_small_pool_ci_cpu() -> None:
    # P0-5: K=3 suites with 1 regressing suite MUST clear Holm step-1 bar (e_kill >= 60) -> verdict KILL, never PASS!
    n = 128
    ids = [f"it_{i:03d}" for i in range(n)]
    strata = [f"s{i % 4}" for i in range(n)]
    res = dl.evaluate_layer_c_suites(
        {
            "suite_reg": {
                "item_ids": ids,
                "strata": strata,
                "baseline_scores": np.full(n, 0.90),
                "candidate_scores": np.full(n, 0.65),
            },
            "suite_ok_1": {
                "item_ids": ids,
                "strata": strata,
                "baseline_scores": np.full(n, 0.85),
                "candidate_scores": np.full(n, 0.85),
            },
            "suite_ok_2": {
                "item_ids": ids,
                "strata": strata,
                "baseline_scores": np.full(n, 0.80),
                "candidate_scores": np.full(n, 0.80),
            },
        },
        alpha=0.05,
        triage_order="exchangeable",
    )
    assert res["verdict"] == "KILL"
    assert res["bb_edge_holm"]["any_rejected"] is True
    assert "suite_reg" in res["bb_edge_holm"]["rejected_suites"]
    assert res["suites"]["suite_reg"]["agrapa"]["e_kill"] >= 60.0

    # P2-3: Small-pool (<64) noisy borderline (point estimate -0.001 >= -0.003, CI lower < -0.003) -> UNRESOLVED/WARN!
    sp_deltas = np.asarray([0.04 if i % 2 == 0 else -0.042 for i in range(50)], dtype=np.float64)
    res_sp = dl.evaluate_layer_c_suites(
        {
            "math_500": {
                "item_ids": [f"m_{i}" for i in range(50)],
                "strata": [f"m_{i}" for i in range(50)],
                "baseline_scores": np.full(50, 0.50),
                "candidate_scores": np.full(50, 0.50) + sp_deltas,
                "small_pool_full_eval": True,
            }
        },
        triage_order="exchangeable",
    )
    assert res_sp["suites"]["math_500"]["verdict"] == "UNRESOLVED"
    assert res_sp["verdict"] == "WARN"


def test_isolated_layer_subprocess_lock_reentrancy_and_stock_key_cpu(tmp_path: Path) -> None:
    from fast_shared.bench import gpu_validation_lock

    key = StockCacheKey(
        stock_pkg="public-qwen4",
        model_snapshot_sha="s_iso",
        manifest_sha="m_iso",
        lock_sha="l_iso",
        chip="Apple M5",
        mem_gb=24.0,
        macos_ver="27.2",
        mlx_ver="0.32.5",
        backend_pkg_ver="0.3.1",
        omlx_patched=False,
        length_sorted=True,
        batch_size=8,
    )
    store_stock_baseline(
        key,
        {
            "suites": {
                "cat4_liquidai_bfcl": {"per_item_effective_scores": [0.88] * 128},
                "liquidai_extraction": {"per_item_effective_scores": [0.90] * 96},
            }
        },
        local_cache_dir=tmp_path / "stock_cache",
    )

    lock_file = tmp_path / "isolated_reentrant.lock"
    with gpu_validation_lock(lock_path=lock_file, label="parent_test"):
        layer_c = dl._run_isolated_layer_subprocess(
            "fast-qwen4",
            "C",
            track="kernel_parity",
            triage_order="exchangeable",
            lock_path=dl.DEFAULT_LOCK_PATH,
            ref_dir=tmp_path / "refs",
            capture_ref=False,
            host_mem_gb=24.0,
            long_ctx=8192,
            seed=20261209,
            stock_cache_key=key,
            stock_cache_dir=tmp_path / "stock_cache",
            dry_run=True,
        )
    assert layer_c["verdict"] == "PASS"
    assert layer_c["stock_baseline_status"] == "cache_hit"


def test_wave2d_cli_flags_markdown_advisory_and_package_validation_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # P2-1: Only the 9 native fast-* packages are accepted (reject public-* baselines).
    with pytest.raises(ValueError, match="Unsupported dev-loop package"):
        dl.run_dev_loop(packages=["public-gemma4"], dry_run=True)

    # Wave 2D CLI aliases: --json-out, --markdown-out, --kl-track, --dev-layers, --refresh-stock-baseline,
    # --public-python, --pplx-mlx-path, --advisory-gates.
    json_out = tmp_path / "wave2d.json"
    md_out = tmp_path / "wave2d.md"
    rc = dl.main(
        [
            "--packages",
            "fast-gemma4,fast-qwen4",
            "--dev-layers",
            "A,B",
            "--kl-track",
            "quant",
            "--refresh-stock-baseline",
            "--public-python",
            "/usr/bin/python3",
            "--pplx-mlx-path",
            str(tmp_path),
            "--host-mem-gb",
            "24",
            "--dry-run",
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
        ]
    )
    assert rc == 0
    rec = json.loads(json_out.read_text(encoding="utf-8"))
    assert rec["track"] == "quantization"
    assert rec["layers"] == ["A", "B"]
    assert rec["refresh_stock_baseline"] is True
    assert rec["public_python"] == "/usr/bin/python3"
    md_txt = md_out.read_text(encoding="utf-8")
    assert "# fast-silicon Tri-Modal Dev-Loop Report" in md_txt
    assert "`fast-gemma4`" in md_txt and "`fast-qwen4`" in md_txt

    # --advisory-gates returns exit code 0 even when receipt verdict is KILL.
    monkeypatch.setattr(
        dl,
        "run_dev_loop",
        lambda **kw: {
            "verdict": "KILL",
            "dry_run": False,
            "gating": True,
            "track": "kernel_parity",
            "triage_order": "exchangeable",
            "total_wall_sec": 0.1,
            "packages": [],
        },
    )
    assert dl.main(["--packages", "fast-gemma4", "--kl-track", "kernel"]) == 2
    assert dl.main(["--packages", "fast-gemma4", "--kl-track", "kernel", "--advisory-gates"]) == 0


# ---------------------------------------------------------------------------
# 10. Real-Schema Live Layer-C Scorer & Adapter Verification (Re-Review Fixes)
# ---------------------------------------------------------------------------


def test_score_live_suite_real_schemas_retrieval_cpu() -> None:
    # Deterministic orthogonal unit-vector encoder keyed by keyword ("alpha" -> e0, "beta" -> e1).
    class _OrthogonalEncoder:
        def encode_texts(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
            vecs = np.zeros((len(texts), 4), dtype=np.float32)
            for i, txt in enumerate(texts):
                low = txt.lower()
                if "alpha" in low:
                    vecs[i, 0] = 1.0
                elif "beta" in low:
                    vecs[i, 1] = 1.0
                else:
                    vecs[i, 2] = 1.0
            return vecs

    enc = _OrthogonalEncoder()

    # 1) NanoBEIR exact hub_loader schema: NO "query_ids" or "doc_ids" keys!
    nb_data = {
        "kind": "nanobeir",
        "target_n": 4,
        "packs": {
            "NanoSciFact": {
                "corpus": {"d1": "alpha optics", "d2": "beta thermal"},
                "queries": {"q1": "find alpha", "q2": "find beta"},
                "qrels": {"q1": {"d1": 1.0}, "q2": {"d2": 1.0}},
            },
            "NanoArguAna": {
                "corpus": {"d3": "alpha signal", "d4": "beta circuit"},
                "queries": {"q3": "query alpha", "q4": "query beta"},
                "qrels": {"q3": {"d3": 1.0}, "q4": {"d4": 1.0}},
            },
        },
    }
    nb_res = dl._score_live_suite_on_engine(
        "fast-bge-small", "nanobeir_en3", nb_data, enc, host_mem_gb=24.0, triage_order="exchangeable", seed=1
    )
    assert len(nb_res["per_item_scores"]) == 4
    assert nb_res["mean_score"] == pytest.approx(1.0)
    assert set(nb_res["strata"]) == {"NanoSciFact", "NanoArguAna"}

    # 2) LongEmbed exact hub_loader schema per length: NO "query_ids" or "doc_ids"!
    le_data = {
        "kind": "longembed",
        "packs_by_length": {
            2048: {
                "corpus": {"d1": "alpha needle 2k", "d2": "beta noise 2k"},
                "queries": {"q1": "alpha 2k"},
                "qrels": {"q1": {"d1": 1.0}},
            },
            4096: {
                "corpus": {"d3": "beta needle 4k", "d4": "alpha noise 4k"},
                "queries": {"q2": "beta 4k"},
                "qrels": {"q2": {"d3": 1.0}},
            },
        },
    }
    le_res = dl._score_live_suite_on_engine(
        "fast-pplx", "longembed", le_data, enc, host_mem_gb=24.0, triage_order="exchangeable", seed=1
    )
    assert le_res["strata"] == ["ctx_2048", "ctx_4096"]
    assert le_res["mean_score"] == pytest.approx(1.0)

    # 3) LegalBench-RAG exact hub_loader schema: "corpus_texts" (NOT "corpus") + real evaluate_legalbench_rankings!
    doc_a = "Clause 1: alpha indemnity covenant applies verbatim across all hardware leases."
    doc_b = "Clause 2: beta confidentiality obligation expires after thirty-six months."
    lb_data = {
        "kind": "legalbench",
        "coarse_2k": False,
        "pack": {
            "corpus_texts": {"doc_a.txt": doc_a, "doc_b.txt": doc_b},
            "queries": [
                {
                    "id": "lb_q1",
                    "subset": "contractnli",
                    "query": "alpha indemnity",
                    "gold_spans": [("doc_a.txt", 0, len(doc_a))],
                },
                {
                    "id": "lb_q2",
                    "subset": "cuad",
                    "query": "beta confidentiality",
                    "gold_spans": [("doc_b.txt", 0, len(doc_b))],
                },
            ],
        },
    }
    lb_res = dl._score_live_suite_on_engine(
        "fast-embeddinggemma-2",
        "legalbench_rag_isolated",
        lb_data,
        enc,
        host_mem_gb=24.0,
        triage_order="exchangeable",
        seed=1,
    )
    assert lb_res["item_ids"] == ["lb_q1", "lb_q2"]
    assert lb_res["strata"] == ["contractnli", "cuad"]
    assert lb_res["mean_score"] == pytest.approx(1.0)


def test_score_live_suite_real_schemas_decisions_and_probes_cpu() -> None:
    from fast_shared.outcome_eval import decisions as oe_dec

    seen_qdefs: list[dict[str, Any]] = []

    class _ExactDecisionBackend:
        def encode_item(self, state: dict[str, Any], qdef: dict[str, Any]) -> dict[str, Any]:
            # Real LayaTokenizerHelper.encode_item strictly requires qdef["instructions"]!
            assert "instructions" in qdef and str(qdef["instructions"]).strip()
            seen_qdefs.append(dict(qdef))
            return {"state": state, "qdef": qdef}

        def score_noul_batch(self, encoded: list[dict[str, Any]]) -> list[float]:
            out: list[float] = []
            for item in encoded:
                resp = str(item["state"].get("response", item["state"].get("text", "")))
                out.append(0.95 if "faithful" in resp else 0.05)
            return out

        def score_choice_batch(self, encoded: list[dict[str, Any]]) -> list[list[float]]:
            out: list[list[float]] = []
            for item in encoded:
                qdef = item["qdef"]
                qid = str(qdef.get("id", ""))
                if qid == "clinc_stage1_domain":
                    txt = str(item["state"].get("text", ""))
                    doms = list(oe_dec.CLINC_STAGE1_DOMAINS)
                    probs = np.full(len(doms), 0.01, dtype=np.float64)
                    target = "out_of_scope" if "alien" in txt else "banking"
                    probs[doms.index(target)] = 0.90
                    out.append((probs / probs.sum()).tolist())
                elif qid.startswith("clinc_stage2_"):
                    dom = qid[len("clinc_stage2_") :]
                    intents = list(oe_dec.CLINC150_DOMAINS[dom])
                    probs = np.full(len(intents), 0.01, dtype=np.float64)
                    probs[0] = 0.90
                    out.append((probs / probs.sum()).tolist())
                elif qid == "rewardbench2_quality":
                    resp = str(item["state"].get("response", ""))
                    out.append([0.01, 0.01, 0.01, 0.07, 0.90] if "BEST" in resp else [0.90, 0.04, 0.02, 0.02, 0.02])
                else:
                    raise AssertionError(f"Unexpected qdef id {qid!r}")
            return out

    eng = _ExactDecisionBackend()

    # P0-3: _score_decision_probes uses qdef["instructions"], NOT "question".
    probe_vecs = dl._score_decision_probes(eng, ["faithful statement", "bad statement"])
    assert probe_vecs.shape == (2, 2)
    assert "instructions" in seen_qdefs[0] and "question" not in seen_qdefs[0]

    # RAGTruth real schema & scorer
    rt_res = dl._score_live_suite_on_engine(
        "fast-decision-models",
        "ragtruth",
        {
            "kind": "ragtruth",
            "items": [
                {
                    "id": "rt1",
                    "task_type": "QA",
                    "context": "sky is blue",
                    "query": "color?",
                    "output": "faithful sky",
                    "is_faithful": True,
                },
                {
                    "id": "rt2",
                    "task_type": "Summary",
                    "context": "sky is blue",
                    "query": "color?",
                    "output": "wrong grass",
                    "is_faithful": False,
                },
            ],
        },
        eng,
        host_mem_gb=24.0,
        triage_order="exchangeable",
        seed=1,
    )
    assert rt_res["mean_score"] == pytest.approx(1.0)

    # P0-4: CLINC150 2-stage real schema & scorer (uses CLINC_STAGE1_DOMAINS / criteria, NOT options!)
    first_banking_intent = oe_dec.CLINC150_DOMAINS["banking"][0]
    cl_res = dl._score_live_suite_on_engine(
        "fast-decision-models",
        "clinc_oos",
        {
            "kind": "clinc",
            "pack": {
                "items": [
                    {
                        "id": "cl1",
                        "text": "check bank transfer",
                        "domain": "banking",
                        "intent_name": first_banking_intent,
                        "is_oos": False,
                    },
                    {
                        "id": "cl2",
                        "text": "call alien mothership",
                        "domain": "out_of_scope",
                        "intent_name": "oos",
                        "is_oos": True,
                    },
                ]
            },
        },
        eng,
        host_mem_gb=24.0,
        triage_order="exchangeable",
        seed=1,
    )
    assert cl_res["mean_score"] == pytest.approx(1.0)
    assert cl_res["strata"] == ["in_scope", "out_of_scope"]

    # RewardBench-2 real schema & scorer
    rb_res = dl._score_live_suite_on_engine(
        "fast-decision-models",
        "reward_bench_2",
        {
            "kind": "reward_bench_2",
            "items": [
                {
                    "id": "rb1",
                    "subset": "Factuality",
                    "prompt": "What is 2+2?",
                    "candidates": ["bad1", "BEST answer 4", "bad2", "bad3"],
                    "gold_idx": 1,
                }
            ],
        },
        eng,
        host_mem_gb=24.0,
        triage_order="exchangeable",
        seed=1,
    )
    assert rb_res["mean_score"] == pytest.approx(1.0)


def test_score_live_suite_real_schemas_ocr_and_missing_pdf_cpu(tmp_path: Path) -> None:
    pdf_file = tmp_path / "sample_page.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%%EOF\n")
    pdf_calls: list[tuple[str, Any]] = []

    class _OcrPdfEngine:
        def ocr_pdf(self, pdf_path: str | Path, *, page_indices: list[int] | None = None) -> list[Any]:
            pdf_calls.append((str(pdf_path), page_indices))
            return [SimpleNamespace(text="Invoice Total: $42.50")]

        def ocr_image(self, src: Any) -> Any:
            raise AssertionError("ocr_image must NOT be called for .pdf paths when ocr_pdf exists!")

    page_spec = {
        "id": "olm_01",
        "category": "tables",
        "pdf_path": str(pdf_file),
        "tests": [{"type": "present", "text": "Invoice Total: $42.50"}],
    }
    res = dl._score_live_suite_on_engine(
        "fast-ocr",
        "ocr_hard_slice_96",
        {"kind": "ocr", "pages": [page_spec]},
        _OcrPdfEngine(),
        host_mem_gb=24.0,
        triage_order="exchangeable",
        seed=1,
    )
    assert pdf_calls == [(str(pdf_file), [0])]
    assert res["mean_score"] == pytest.approx(1.0)

    # Missing PDF file must raise FileNotFoundError instead of silently grading synthetic text!
    missing_spec = {"id": "olm_missing", "category": "tables", "pdf_path": str(tmp_path / "nope.pdf"), "tests": []}
    with pytest.raises(FileNotFoundError, match="Missing OCR source file"):
        dl._score_live_suite_on_engine(
            "fast-ocr",
            "ocr_hard_slice_96",
            {"kind": "ocr", "pages": [missing_spec]},
            _OcrPdfEngine(),
            host_mem_gb=24.0,
            triage_order="exchangeable",
            seed=1,
        )


def test_llm_generate_texts_per_doc_grammars_and_stratification_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # P1-1: FastGemma4Engine / FastGptOssEngine / FastQwen4Engine expose `per_doc_grammars`, NOT `json_schemas`.
    batch_calls: list[dict[str, Any]] = []

    class _PerDocGrammarBatchEngine:
        def generate_batch(
            self,
            prompts: list[str],
            *,
            system_prompt: str | None = None,
            per_doc_grammars: list[Any] | None = None,
            max_tokens: int = 128,
            temperature: float = 0.0,
            batch_size: int = 32,
            reasoning_effort: str | None = None,
        ) -> Any:
            batch_calls.append(
                {
                    "n": len(prompts),
                    "per_doc_grammars": per_doc_grammars,
                    "batch_size": batch_size,
                    "reasoning_effort": reasoning_effort,
                }
            )
            return SimpleNamespace(
                items=[SimpleNamespace(text='{"ok":true}', finish_reason="stop", token_ids=[1]) for _ in prompts]
            )

        def generate(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Should batch via generate_batch(per_doc_grammars=...), not serial generate()!")

    schemas = [{"type": "object"}, {"type": "object"}]
    txts, frs, _ = dl._llm_generate_texts(
        "fast-gemma4", _PerDocGrammarBatchEngine(), ["p1", "p2"], schemas=schemas, batch_size=32
    )
    assert txts == ['{"ok":true}', '{"ok":true}']
    assert frs == ["stop", "stop"]
    assert len(batch_calls) == 1 and batch_calls[0]["per_doc_grammars"] == schemas

    # P2-1: liquidai stratifies on doc_type:language; ifbench stratifies on primary_family.
    lq_schema = {"type": "object", "required": ["x"], "properties": {"x": {"type": "string"}}}
    lq_res = dl._score_live_suite_on_engine(
        "fast-gemma4",
        "liquidai_extraction",
        {
            "kind": "liquidai",
            "items": [
                {
                    "id": "l1",
                    "doc_type": "invoice",
                    "language": "en",
                    "document": "x=ok",
                    "schema": lq_schema,
                    "extraction": {"x": "ok"},
                },
                {
                    "id": "l2",
                    "doc_type": "receipt",
                    "language": "fr",
                    "document": "x=ok",
                    "schema": lq_schema,
                    "extraction": {"x": "ok"},
                },
            ],
        },
        _PerDocGrammarBatchEngine(),
        host_mem_gb=24.0,
        triage_order="exchangeable",
        seed=1,
    )
    assert lq_res["strata"] == ["invoice:en", "receipt:fr"]

    # P2-1: _default_layer_c_suite_loader passes per_split=ceil(limit/5) to hl.load_bfcl_v3!
    from fast_shared.outcome_eval import hub_loader as hl

    seen_bfcl_kwargs: list[dict[str, Any]] = []
    fake_bfcl_splits = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]

    def _fake_load_bfcl_v3(**kw: Any) -> list[dict[str, Any]]:
        seen_bfcl_kwargs.append(dict(kw))
        ps = int(kw.get("per_split") or 1)
        return [
            {"id": f"{sp}_{i}", "split": sp, "question": [], "functions": []}
            for sp in fake_bfcl_splits
            for i in range(ps)
        ]

    monkeypatch.setattr(hl, "load_bfcl_v3", _fake_load_bfcl_v3)
    loaded_bf = dl._default_layer_c_suite_loader("bfcl_v3", stage1_n=12, local_files_only=True)
    assert seen_bfcl_kwargs == [{"tier": "tier1", "per_split": 3, "local_files_only": True}]
    assert len(loaded_bf["items"]) == 12
    assert set(it["split"] for it in loaded_bf["items"]) == set(fake_bfcl_splits)


def test_dev_loop_math_ifbench_prompts_and_dev_depth_fast_vs_full_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. _format_math_prompt wraps 'problem', None-problem fallback 'prompt', and None/None safely.
    p_prob = dl._format_math_prompt({"problem": "Compute 6 * 7."})
    assert p_prob == (
        "Solve the following math problem step by step and put your final answer inside \\boxed{}.\n\n"
        "Compute 6 * 7."
    )
    p_fallback = dl._format_math_prompt({"prompt": "Find 3 + 4."})
    assert "\\boxed{}" in p_fallback and p_fallback.endswith("Find 3 + 4.")
    p_none_prob = dl._format_math_prompt({"problem": None, "prompt": "Find 9 + 1."})
    assert p_none_prob.endswith("Find 9 + 1.") and "None" not in p_none_prob
    p_both_none = dl._format_math_prompt({"problem": None, "prompt": None})
    assert p_both_none.endswith("\n\n") and "None" not in p_both_none

    # 2. Live math_500 and ifbench_test: ONLY fast-gpt-oss receives reasoning_effort/reasoning_budget;
    #    fast-gemma4 stays non-thinking (no reasoning_effort/reasoning_budget passed!).
    seen_calls: list[dict[str, Any]] = []

    class _ReasoningAwareEngine:
        def generate_batch(
            self,
            prompts: list[str],
            *,
            system_prompt: str | None = None,
            max_tokens: int = 256,
            temperature: float = 0.0,
            batch_size: int = 32,
            reasoning_effort: str | None = None,
            reasoning_budget: int | None = None,
        ) -> Any:
            seen_calls.append(
                {
                    "prompts": list(prompts),
                    "max_tokens": max_tokens,
                    "reasoning_effort": reasoning_effort,
                    "reasoning_budget": reasoning_budget,
                }
            )
            items = [
                SimpleNamespace(
                    text="Therefore the answer is \\boxed{42}." if "\\boxed{}" in pr else "hello world",
                    finish_reason="stop",
                    token_ids=[1, 2, 3],
                )
                for pr in prompts
            ]
            return SimpleNamespace(items=items)

    math_items = [
        {"id": "m1", "level": 2, "problem": "Compute 6 * 7.", "answer": "42"},
        {"id": "m2", "level": 3, "problem": "Solve x = 40 + 2.", "answer": "42"},
    ]
    ifb_items = [
        {
            "id": "if1",
            "primary_family": "count",
            "prompt": "Reply with two lowercase words.",
            "instruction_id_list": [],
            "kwargs": [],
        }
    ]

    # 2a. fast-gpt-oss gets reasoning_effort="low" + reasoning_budget=384 (math_500) & 192 (ifbench_test).
    math_gpt = dl._score_live_suite_on_engine(
        "fast-gpt-oss",
        "math_500",
        {"kind": "math500", "items": math_items},
        _ReasoningAwareEngine(),
        host_mem_gb=24.0,
        triage_order="exchangeable",
        seed=1,
    )
    assert math_gpt["mean_score"] == pytest.approx(1.0)
    assert len(seen_calls) == 1
    assert all("put your final answer inside \\boxed{}." in p for p in seen_calls[0]["prompts"])
    assert seen_calls[0]["reasoning_effort"] == "low"
    assert seen_calls[0]["reasoning_budget"] == 384
    assert seen_calls[0]["max_tokens"] == 768

    seen_calls.clear()
    dl._score_live_suite_on_engine(
        "fast-gpt-oss",
        "ifbench_test",
        {"kind": "ifbench", "items": ifb_items},
        _ReasoningAwareEngine(),
        host_mem_gb=24.0,
        triage_order="exchangeable",
        seed=1,
    )
    assert len(seen_calls) == 1
    assert seen_calls[0]["reasoning_effort"] == "low"
    assert seen_calls[0]["reasoning_budget"] == 192
    assert seen_calls[0]["max_tokens"] == 512

    # 2b. fast-gemma4 MUST NOT receive reasoning_effort or reasoning_budget on math_500 or ifbench_test!
    seen_raw_kw: list[dict[str, Any]] = []

    class _KwSpyGemma4Engine:
        def generate_batch(self, prompts: list[str], **kwargs: Any) -> Any:
            seen_raw_kw.append(dict(kwargs))
            items = [
                SimpleNamespace(
                    text="Therefore the answer is \\boxed{42}." if "\\boxed{}" in pr else "hello world",
                    finish_reason="stop",
                    token_ids=[1, 2, 3],
                )
                for pr in prompts
            ]
            return SimpleNamespace(items=items)

    math_g4 = dl._score_live_suite_on_engine(
        "fast-gemma4",
        "math_500",
        {"kind": "math500", "items": math_items},
        _KwSpyGemma4Engine(),
        host_mem_gb=24.0,
        triage_order="exchangeable",
        seed=1,
    )
    assert math_g4["mean_score"] == pytest.approx(1.0)
    assert seen_raw_kw[-1]["max_tokens"] == 768
    assert "reasoning_effort" not in seen_raw_kw[-1]
    assert "reasoning_budget" not in seen_raw_kw[-1]

    dl._score_live_suite_on_engine(
        "fast-gemma4",
        "ifbench_test",
        {"kind": "ifbench", "items": ifb_items},
        _KwSpyGemma4Engine(),
        host_mem_gb=24.0,
        triage_order="exchangeable",
        seed=1,
    )
    assert seen_raw_kw[-1]["max_tokens"] == 512
    assert "reasoning_effort" not in seen_raw_kw[-1]
    assert "reasoning_budget" not in seen_raw_kw[-1]

    # 2c. _call_with_supported_kwargs propagates runtime ValueError after exactly 1 call (never retries!)
    #     and excludes POSITIONAL_ONLY parameters from keyword forwarding.
    call_count = {"n": 0}

    def _boom_fn(pos_only: int, /, *, allowed: int = 1) -> None:
        del pos_only, allowed
        call_count["n"] += 1
        raise ValueError("runtime boom")

    with pytest.raises(ValueError, match="runtime boom"):
        dl._call_with_supported_kwargs(_boom_fn, 7, allowed=2, pos_only=99, extra_ignored=True)
    assert call_count["n"] == 1

    # Engine without reasoning_effort / reasoning_budget parameters still works via _call_with_supported_kwargs.
    class _MinimalEngine:
        def generate(self, prompt: str, *, max_tokens: int = 128, temperature: float = 0.0) -> Any:
            assert max_tokens == 768 and "\\boxed{}" in prompt
            return SimpleNamespace(text="\\boxed{42}", finish_reason="stop", token_ids=[1])

    min_res = dl._score_live_suite_on_engine(
        "fast-qwen3",
        "math_500",
        {"kind": "math500", "items": [{"id": "m3", "level": 1, "problem": "40+2", "answer": "42"}]},
        _MinimalEngine(),
        host_mem_gb=24.0,
        triage_order="exchangeable",
        seed=1,
    )
    assert min_res["mean_score"] == pytest.approx(1.0)

    # 3. dev_depth="fast" vs "full" across Layer A (16 vs 24), Layer B (decode budgets), and Layer C suites.
    lock_doc, _ = dl.load_dev_loop_lock()
    fast_tasa = dl.select_layer_a_tasa_prefixes(lock_doc, dev_depth="fast")
    full_tasa = dl.select_layer_a_tasa_prefixes(lock_doc, dev_depth="full")
    assert len(fast_tasa) == 16
    assert len(full_tasa) == 24
    assert {e["domain"] for e in fast_tasa} == {"prose", "code", "math", "json_mid_array", "long_needle_8k"}
    expected_q3_pin_ids = {
        e["id"]
        for e in lock_doc["tasa_prefixes"]
        if "qwen3_nested_array_pin" in (e.get("tags") or ())
    }
    assert len(expected_q3_pin_ids) == 3
    assert expected_q3_pin_ids.issubset({e["id"] for e in fast_tasa})
    # Reordering json_mid_array so pins sit at the end still guarantees all 3 pins are selected.
    reordered_lock = {
        **lock_doc,
        "tasa_prefixes": list(reversed(lock_doc["tasa_prefixes"])),
    }
    fast_tasa_reordered = dl.select_layer_a_tasa_prefixes(reordered_lock, dev_depth="fast")
    assert expected_q3_pin_ids.issubset({e["id"] for e in fast_tasa_reordered})

    fast_needles = [e for e in fast_tasa if e["domain"] == "long_needle_8k"]
    full_needles = [e for e in full_tasa if e["domain"] == "long_needle_8k"]
    assert len(fast_needles) == 1 and int(fast_needles[0]["target_tokens"]) == 2048
    assert len(full_needles) == 4 and all(int(e["target_tokens"]) == 8192 for e in full_needles)
    _, fast_needle_txt = dl.expand_tasa_prefix(fast_needles[0])
    assert 6_000 <= len(fast_needle_txt) <= 12_000

    fast_shapes = dl.build_layer_b_matrix("fast-gemma4", host_mem_gb=24.0, lock_doc=lock_doc, dev_depth="fast")
    full_shapes = dl.build_layer_b_matrix("fast-gemma4", host_mem_gb=24.0, lock_doc=lock_doc, dev_depth="full")
    assert [s.shape_id for s in fast_shapes] == [s.shape_id for s in full_shapes]
    assert [s.gen_tokens for s in fast_shapes] == [32, 32, 32, 32, 16]
    assert [s.gen_tokens for s in full_shapes] == [64, 64, 128, 64, 64]

    # Layer C primary vs extended suite resolution across all 9 packages.
    for llm_pkg in ("fast-gemma4", "fast-qwen3", "fast-qwen4", "fast-gpt-oss"):
        assert dl.resolve_layer_c_suites(llm_pkg, lock_doc, dev_depth="fast") == ["cat4_liquidai_bfcl"]
    assert dl.resolve_layer_c_suites("fast-gemma4", lock_doc, dev_depth="full") == [
        "cat4_liquidai_bfcl",
        "ifbench_test",
        "math_500",
    ]
    assert dl.resolve_layer_c_suites("fast-bge-small", lock_doc, dev_depth="fast") == [
        "nanobeir_en3",
        "legalbench_rag_isolated",
    ]
    assert dl.resolve_layer_c_suites("fast-embeddinggemma-2", lock_doc, dev_depth="fast") == [
        "nanobeir_en3",
        "legalbench_rag_isolated",
    ]
    assert dl.resolve_layer_c_suites("fast-pplx", lock_doc, dev_depth="fast") == ["longembed_passkey"]
    assert dl.resolve_layer_c_suites("fast-pplx", lock_doc, dev_depth="full") == [
        "longembed_passkey",
        "nanobeir_en3",
        "legalbench_rag_coarse2k",
    ]
    assert dl.resolve_layer_c_suites("fast-ocr", lock_doc, dev_depth="fast") == ["ocr_hard_slice_96"]
    assert dl.resolve_layer_c_suites("fast-decision-models", lock_doc, dev_depth="fast") == ["clinc_oos"]
    assert dl.resolve_layer_c_suites("fast-decision-models", lock_doc, dev_depth="full") == [
        "clinc_oos",
        "ragtruth",
        "reward_bench_2",
    ]

    # Verify CLI --dev-depth fast (default) vs --dev-depth full dry-run receipts.
    fast_out = tmp_path / "fast.json"
    full_out = tmp_path / "full.json"
    assert dl.main(["--packages", "fast-gemma4", "--dry-run", "--host-mem-gb", "24", "--output", str(fast_out)]) == 0
    assert (
        dl.main(
            [
                "--packages",
                "fast-gemma4",
                "--dev-depth",
                "full",
                "--dry-run",
                "--host-mem-gb",
                "24",
                "--output",
                str(full_out),
            ]
        )
        == 0
    )
    r_fast = json.loads(fast_out.read_text(encoding="utf-8"))
    r_full = json.loads(full_out.read_text(encoding="utf-8"))
    assert r_fast["dev_depth"] == "fast"
    assert r_full["dev_depth"] == "full"
    assert r_fast["packages"][0]["layers"]["A"]["tasa_prefix_count"] == 16
    assert r_full["packages"][0]["layers"]["A"]["tasa_prefix_count"] == 24
    assert [s["geometry"]["gen_tokens"] for s in r_fast["packages"][0]["layers"]["B"]["shapes"]] == [32, 32, 32, 32, 16]
    assert [s["geometry"]["gen_tokens"] for s in r_full["packages"][0]["layers"]["B"]["shapes"]] == [64, 64, 128, 64, 64]
    assert list(r_fast["packages"][0]["layers"]["C"]["suites"].keys()) == ["cat4_liquidai_bfcl"]
    assert list(r_full["packages"][0]["layers"]["C"]["suites"].keys()) == [
        "cat4_liquidai_bfcl",
        "ifbench_test",
        "math_500",
    ]

    # Verify _run_isolated_layer_subprocess forwards --dev-depth full cleanly.
    seen_sub_cmds: list[list[str]] = []
    real_sub_run = dl.subprocess.run

    def _spy_sub_run(cmd: list[str], *a: Any, **kw: Any) -> Any:
        seen_sub_cmds.append(list(cmd))
        return real_sub_run(cmd, *a, **kw)

    monkeypatch.setattr(dl.subprocess, "run", _spy_sub_run)
    iso_a_full = dl._run_isolated_layer_subprocess(
        "fast-qwen4",
        "A",
        track="kernel_parity",
        triage_order="exchangeable",
        lock_path=dl.DEFAULT_LOCK_PATH,
        ref_dir=tmp_path / "iso_refs",
        capture_ref=False,
        host_mem_gb=24.0,
        long_ctx=8192,
        seed=20261209,
        dev_depth="full",
        dry_run=True,
    )
    assert len(seen_sub_cmds) == 1
    cmd_iso = seen_sub_cmds[0]
    assert "--dev-depth" in cmd_iso and cmd_iso[cmd_iso.index("--dev-depth") + 1] == "full"
    assert iso_a_full["dev_depth"] == "full"
    assert iso_a_full["tasa_prefix_count"] == 24

    # Verify longembed_passkey suite loader routes to hl.load_longembed_subset("passkey", ...),
    # skips empty packs, and raises RuntimeError (never unfiltered cross-length pooling) when empty.
    from fast_shared.outcome_eval import hub_loader as hl

    seen_le_subs: list[tuple[str, tuple[int, ...] | None]] = []

    def _fake_load_le(subset: str, *, context_lengths: tuple[int, ...] | None = None, **_kw: Any) -> dict[str, Any]:
        seen_le_subs.append((subset, tuple(context_lengths) if context_lengths is not None else None))
        if context_lengths == (16384,):
            return {"corpus": {}, "queries": {}, "qrels": {}}
        return {"corpus": {"d0": "doc"}, "queries": {"q0": "q"}, "qrels": {"q0": {"d0": 1.0}}}

    monkeypatch.setattr(hl, "load_longembed_subset", _fake_load_le)
    le_loaded = dl._default_layer_c_suite_loader("longembed_passkey", stage1_n=64, local_files_only=True)
    assert le_loaded["kind"] == "longembed"
    assert [sub for sub, _ in seen_le_subs] == ["passkey"] * 4
    assert sorted(le_loaded["packs_by_length"].keys()) == [2048, 4096, 8192]

    seen_le_subs.clear()

    def _empty_load_le(subset: str, *, context_lengths: tuple[int, ...] | None = None, **_kw: Any) -> dict[str, Any]:
        seen_le_subs.append((subset, tuple(context_lengths) if context_lengths is not None else None))
        return {"corpus": {}, "queries": {}, "qrels": {}}

    monkeypatch.setattr(hl, "load_longembed_subset", _empty_load_le)
    with pytest.raises(RuntimeError, match="No non-empty LongEmbed passkey packs"):
        dl._default_layer_c_suite_loader("longembed_passkey", stage1_n=64, local_files_only=True)
    assert all(ctx is not None for _, ctx in seen_le_subs)

    with pytest.raises(ValueError, match="Unsupported dev_depth"):
        dl.normalize_dev_depth("turbo")


def test_dev_loop_gpu_worker_session_wires_limit_and_dvfs_prewarm_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import contextmanager
    import fast_shared.bench as fs_bench
    import fast_shared.worker_hooks as fs_hooks

    events: list[str] = []

    @contextmanager
    def _spy_wired_limit(*_a: Any, **_kw: Any):
        events.append("wired_limit_enter")
        try:
            yield None
        finally:
            events.append("wired_limit_exit")

    def _spy_dvfs() -> dict[str, Any]:
        events.append("dvfs_prewarm")
        return {"ran": True}

    monkeypatch.setattr(fs_bench, "wired_limit", _spy_wired_limit)
    monkeypatch.setattr(fs_hooks, "maybe_dvfs_prewarm_from_env", _spy_dvfs)

    # 1. dry_run MUST NOT touch wired_limit or DVFS prewarm
    rep_dry = dl.run_dev_loop(
        packages=("fast-gemma4",),
        layers=("A",),
        isolation="single",
        dry_run=True,
        ref_dir=tmp_path / "refs",
    )
    assert rep_dry["dry_run"] is True
    assert events == []

    # 2. Live inproc GPU execution (engine_factory=None) MUST enter wired_limit & call DVFS prewarm before engine load
    class _SpyEngine:
        def close(self) -> None:
            events.append("engine_close")

    def _spy_load_live(pkg: str) -> Any:
        events.append(f"load_live:{pkg}")
        return _SpyEngine()

    def _spy_layer_a(*_a: Any, **_kw: Any) -> dict[str, Any]:
        events.append("run_layer_a")
        return {"verdict": "PASS", "reasons": []}

    monkeypatch.setattr(dl, "_load_live_engine", _spy_load_live)
    monkeypatch.setattr(dl, "_run_layer_a_live", _spy_layer_a)
    monkeypatch.setattr(dl, "_clear_mlx_cache", lambda: None)
    from contextlib import nullcontext

    monkeypatch.setattr(dl, "gpu_validation_lock", lambda **_kw: nullcontext(None))

    events.clear()
    rep_live = dl.run_dev_loop(
        packages=("fast-gemma4",),
        layers=("A",),
        isolation="single",
        dry_run=False,
        ref_dir=tmp_path / "refs",
    )
    assert rep_live["verdict"] == "PASS"
    assert events == [
        "wired_limit_enter",
        "dvfs_prewarm",
        "load_live:fast-gemma4",
        "run_layer_a",
        "engine_close",
        "wired_limit_exit",
    ]

    # 3. P1 #8: Mocked pure-CPU engine_factory run MUST skip BOTH wired_limit & DVFS prewarm
    #    even when FAST_WORKER_DVFS_PREWARM=1 is inherited from the environment!
    monkeypatch.setenv("FAST_WORKER_DVFS_PREWARM", "1")
    events.clear()
    rep_mock = dl.run_dev_loop(
        packages=("fast-gemma4",),
        layers=("A",),
        isolation="single",
        dry_run=False,
        ref_dir=tmp_path / "refs",
        engine_factory=lambda pkg: _SpyEngine(),
    )
    assert rep_mock["verdict"] == "PASS"
    assert events == ["run_layer_a", "engine_close"]


def test_layer_a_parity_gate_v2_track_and_benchmark_outcomes_cli(tmp_path: Path) -> None:
    """Verify Gate v2 wiring in dev_loop Layer A and benchmark_outcomes parity-gate-v2 / compare."""
    import benchmark_outcomes as bo

    assert dl.normalize_kl_track("gate_v2") == "batch_invariance_v2"
    assert dl.normalize_kl_track("v2") == "batch_invariance_v2"

    # 1. Near-tie top-1 flip (margin 0.08 <= 0.75, |dlogit| 0.14 <= 1.5, mutual top-2, tiny KL):
    #    kernel_parity kills on raw top1_agreement (0.50 < 0.98) while attaching parity_gate_v2=PASS;
    #    batch_invariance_v2 passes because the flip is a benign near-tie.
    ref = np.array(
        [
            [5.00, 4.92, 0.0, -2.0],  # near-tie margin=0.08
            [6.00, 1.00, 0.0, -1.0],  # high-confidence
        ],
        dtype=np.float32,
    )
    cand_near_tie = np.array(
        [
            [4.92, 5.06, 0.0, -2.0],  # flipped #0 <-> #1, max|dlogit|=0.14
            [6.02, 1.01, 0.0, -1.0],
        ],
        dtype=np.float32,
    )
    res_strict = dl.evaluate_layer_a_kl_gate(ref, cand_near_tie, track="kernel_parity")
    assert res_strict["verdict"] == "KILL"
    assert res_strict["parity_gate_v2"]["passed"] is True

    res_v2 = dl.evaluate_layer_a_kl_gate(ref, cand_near_tie, track="batch_invariance_v2")
    assert res_v2["verdict"] == "PASS"
    assert res_v2["parity_gate_v2"]["passed"] is True

    # 2. Large-margin corruption flip (|dlogit| > 1.5) MUST KILL batch_invariance_v2 too.
    cand_corrupt = np.array(
        [
            [5.00, 4.92, 0.0, -2.0],
            [1.00, 6.50, 0.0, -1.0],  # flips confident token (margin=5.0, |dlogit|=5.5)
        ],
        dtype=np.float32,
    )
    res_bad = dl.evaluate_layer_a_kl_gate(ref, cand_corrupt, track="batch_invariance_v2")
    assert res_bad["verdict"] == "KILL"
    assert res_bad["parity_gate_v2"]["passed"] is False

    # 3. benchmark_outcomes.py parity-gate-v2 CLI subcommand (PASS -> rc=0, FAIL -> rc=1)
    good_doc = {"parity_gate_v2": res_v2["parity_gate_v2"]}
    good_path = tmp_path / "good_pg2.json"
    good_out = tmp_path / "good_out.json"
    good_path.write_text(json.dumps(good_doc), encoding="utf-8")
    assert bo.main(["parity-gate-v2", str(good_path), "--json-out", str(good_out)]) == 0
    assert json.loads(good_out.read_text(encoding="utf-8"))["passed"] is True

    bad_doc = {"parity_gate_v2": res_bad["parity_gate_v2"]}
    bad_path = tmp_path / "bad_pg2.json"
    bad_path.write_text(json.dumps(bad_doc), encoding="utf-8")
    assert bo.main(["parity-gate-v2", str(bad_path)]) == 1

    # Missing required check inside an incomplete parity_gate_v2 payload fails closed.
    incomplete_doc = {
        "parity_gate_v2": {
            "passed": False,
            "gates": {"reuse_bit_exact_same_geometry": False},
            "checks": {},
        }
    }
    inc_path = tmp_path / "inc_pg2.json"
    inc_path.write_text(json.dumps(incomplete_doc), encoding="utf-8")
    assert bo.main(["parity-gate-v2", str(inc_path)]) == 1

    # 4. benchmark_outcomes.py compare rejects a candidate whose parity_gate_v2 failed.
    base_rec = {
        "package": "fast-gemma4",
        "category": 4,
        "benchmark": "liquidai",
        "status": "ok",
        "config_label": "base",
        "n_items": 4,
        "objective_score_e2e": 0.9,
        "per_item_effective_scores": [0.9, 0.9, 0.9, 0.9],
        "effective_outcome_per_sec": 10.0,
        "wall_sec": 1.0,
        "memory_4bucket_gb": {"combined_with_model_mapped_gb": 6.0},
        "diagnostics": {"backend": "mlx", "llguidance": True, "repeat_loop_count": 0},
    }
    cand_rec_bad = {
        **base_rec,
        "config_label": "cand",
        "effective_outcome_per_sec": 12.0,
        "parity_gate_v2": res_bad["parity_gate_v2"],
    }
    base_j = tmp_path / "base_outcomes.json"
    cand_j = tmp_path / "cand_outcomes.json"
    base_j.write_text(json.dumps({"environment": {"chip": "M4 Pro", "mem_gb": 48}, "results": [base_rec]}), encoding="utf-8")
    cand_j.write_text(json.dumps({"environment": {"chip": "M4 Pro", "mem_gb": 48}, "results": [cand_rec_bad]}), encoding="utf-8")
    assert bo.main(["compare", str(base_j), str(cand_j)]) == 1



