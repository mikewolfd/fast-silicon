"""Comprehensive pytest suite for `fs-6wje` (Part A `hw_bench_cli` + Part B `bench_submit`).

Covers:
  - M1-M5 roofline & capability resolution (delegating M4/M5 to `fast_shared.hw_check`)
  - Live `cpu_retrieval` repeatability (`CompactRetrievalIndex` + `BM25Index` NEON, exact SHA-256, 0 swap)
  - Fail-closed hygiene & parity rejection (swap > 0, non-quiescent, corrupted parity, unfinalized swap window, chain_ops < 16)
  - Adversarial PII/path/hostname/IP/MAC/serial/secret fuzz tests (100% blocked / zero leak)
  - Dry-run PR bundle generation, Markdown scorecard rendering, mocked `--open-pr`
  - Row-61 `fast-ir-guard` static audit (0 errors, 0 warnings across all S2 files)
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import getpass
import json
from pathlib import Path
import platform
import socket
from statistics import median
import sys
from types import SimpleNamespace
from typing import Any, Iterator

import importlib.util
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_BS_SPEC = importlib.util.spec_from_file_location("bench_submit", _REPO_ROOT / "scripts" / "bench_submit.py")
assert _BS_SPEC is not None and _BS_SPEC.loader is not None
bs = importlib.util.module_from_spec(_BS_SPEC)
_BS_SPEC.loader.exec_module(bs)
from fast_shared import hw_bench_cli as cli
from fast_shared.bench import check_system_quiescence
from fast_shared.hw_check import default_roofline_ceilings, probe_host_hardware
from fast_shared.ir_dtype_guard import check_mlx_source


class _FakeSwapWindow(dict):
    """Test double mimicking `fast_shared.bench.SwapWindowInfo` with controllable swap/finalized state."""

    def __init__(self, *, swap_start: float = 100.0, swap_delta: float = 0.0, finalize_sets_true: bool = True) -> None:
        super().__init__(
            {
                "label": "test_window",
                "swap_start_mib": swap_start,
                "swap_end_mib": swap_start + swap_delta,
                "swap_delta_mib": swap_delta,
                "hold_s": 0.1234,
                "wait_s": 0.0001,
                "finalized": False,
            }
        )
        self._finalize_sets_true = finalize_sets_true

    def finalize(self) -> dict[str, Any]:
        if self._finalize_sets_true:
            self["finalized"] = True
        return dict(self.items())


def _fake_swap_factory(*, swap_delta: float = 0.0, finalize_sets_true: bool = True):
    @contextmanager
    def _ctx(_lock_path: Any, *, label: str = "test") -> Iterator[_FakeSwapWindow]:
        win = _FakeSwapWindow(swap_delta=swap_delta, finalize_sets_true=finalize_sets_true)
        try:
            yield win
        finally:
            if finalize_sets_true:
                win.finalize()

    return _ctx


@pytest.fixture(scope="module")
def clean_receipt(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Shared genuine v1 clean receipt for fast read-only fuzz & validation tests."""
    return _make_clean_receipt(tmp_path_factory.mktemp("clean_receipt"))


def _make_clean_receipt(tmp_path: Path | None = None) -> dict[str, Any]:
    """Run a fast, real, clean-quiescence `cpu_retrieval` benchmark on CPU to obtain a genuine v1 receipt."""
    lock = (tmp_path / "cpu_test.lock") if tmp_path is not None else None
    return cli.run_benchmark(
        profile="cpu_retrieval",
        num_docs=2048,
        dim=128,
        seed=20261209,
        chain_ops=16,
        rounds=3,
        stream_buf_mib=8,
        probe_gpu=False,
        allow_non_quiescent=False,
        lock_path=lock,
        quiescence_checker=lambda: [],
        swap_window_factory=_fake_swap_factory(swap_delta=0.0),
    )


# ---------------------------------------------------------------------------
# 1. M1-M5 Roofline & Capability Matrix Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("brand", "gpu_cores", "expected_source", "expected_emp_dram", "expected_nom_dram"),
    [
        ("Apple M1", 8, "supplemental_m1_m3", 55.0, 68.25),
        ("Apple M1 Pro", 16, "supplemental_m1_m3", 160.0, 200.0),
        ("Apple M1 Max", 32, "supplemental_m1_m3", 320.0, 400.0),
        ("Apple M1 Ultra", 64, "supplemental_m1_m3", 640.0, 800.0),
        ("Apple M2", 10, "supplemental_m1_m3", 80.0, 100.0),
        ("Apple M2 Pro", 19, "supplemental_m1_m3", 160.0, 200.0),
        ("Apple M2 Max", 38, "supplemental_m1_m3", 320.0, 400.0),
        ("Apple M3", 10, "supplemental_m1_m3", 80.0, 100.0),
        ("Apple M3 Pro", 18, "supplemental_m1_m3", 120.0, 150.0),
        ("Apple M3 Max", 40, "supplemental_m1_m3", 320.0, 400.0),
        ("Apple M3 Max", 30, "supplemental_m1_m3", 240.0, 300.0),
        ("Apple M4", 10, "fast_shared.hw_check", 95.0, 120.0),
        ("Apple M4 Pro", 20, "fast_shared.hw_check", 200.0, 273.0),
        ("Apple M4 Max", 40, "fast_shared.hw_check", 420.0, 546.0),
        ("Apple M4 Max", 32, "fast_shared.hw_check", 315.0, 409.5),
        ("Apple M5", 10, "fast_shared.hw_check", 123.4, 153.0),
        ("Apple M5 Pro", 20, "fast_shared.hw_check", 245.0, 307.0),
        ("Apple M5 Max", 40, "fast_shared.hw_check", 490.0, 614.0),
        ("Apple M5 Max", 32, "fast_shared.hw_check", 367.5, 460.5),
    ],
)
def test_m1_to_m5_roofline_resolution(
    brand: str,
    gpu_cores: int,
    expected_source: str,
    expected_emp_dram: float,
    expected_nom_dram: float,
) -> None:
    fake_hw = {"brand": brand, "gpu_cores": gpu_cores, "system": "Darwin", "machine": "arm64"}
    rf = cli.resolve_silicon_roofline(fake_hw)
    assert rf["profile_source"] == expected_source
    assert rf["empirical_dram_gbs"] == pytest.approx(expected_emp_dram, rel=1e-4)
    assert rf["nominal_dram_gbs"] == pytest.approx(expected_nom_dram, rel=1e-4)
    if expected_source == "fast_shared.hw_check":
        tf, bw = default_roofline_ceilings(fake_hw)
        assert rf["empirical_gpu_tf"] == pytest.approx(tf, rel=1e-4)
        assert rf["empirical_dram_gbs"] == pytest.approx(bw, rel=1e-4)


def test_compute_roofline_utilization_math() -> None:
    rf = {"empirical_dram_gbs": 200.0, "nominal_dram_gbs": 273.0, "empirical_ridge_flop_per_byte": 37.0}
    u_bw = cli.compute_roofline_utilization(100.0, rf, arithmetic_intensity=10.0)
    assert u_bw["pct_of_empirical_dram_roofline"] == 50.0
    assert u_bw["pct_of_nominal_dram_roofline"] == pytest.approx(36.63, abs=0.01)
    assert u_bw["empirical_headroom_gbs"] == 100.0
    assert u_bw["regime"] == "MEM-BW"

    u_cmp = cli.compute_roofline_utilization(150.0, rf, arithmetic_intensity=64.0)
    assert u_cmp["pct_of_empirical_dram_roofline"] == 75.0
    assert u_cmp["regime"] == "COMPUTE"

    with pytest.raises(ValueError):
        cli.compute_roofline_utilization(-5.0, rf)


def test_live_host_hardware_summary_is_pii_free() -> None:
    hw = probe_host_hardware()
    rf = cli.resolve_silicon_roofline(hw)
    summary = cli.build_sanitized_hardware_summary(hw, rf)
    assert summary["brand"]
    assert summary["mem_gb"] > 0
    assert summary["cpu_cores"] > 0
    assert "capabilities" in summary
    assert "ane_available" in summary["capabilities"]
    bs.assert_zero_pii_leak(json.dumps(summary), context="live_hw_summary")


# ---------------------------------------------------------------------------
# 2. Live `cpu_retrieval` Repeatability, Determinism & Swap=0 Tests
# ---------------------------------------------------------------------------


def test_cpu_retrieval_repeatability_and_deterministic_sha256(tmp_path: Path) -> None:
    # Interleave two disjoint sets in ABBA order to balance slow changes in host speed.
    # The warmup is outside both sets. Each receipt contains a fresh build and queries.
    _make_clean_receipt(tmp_path)
    first, second = [], []
    for _ in range(16):
        for samples in (first, second, second, first):
            samples.append(_make_clean_receipt(tmp_path))

    reference = first[0]
    digest = reference["hygiene"]["parity_sha256"]
    assert len(digest) == 64
    for r in (*first, *second):
        assert r["hygiene"]["parity_pass"] is True
        assert r["hygiene"]["parity_sha256"] == digest
        for key in ("empirical_dram_gbs", "empirical_gpu_tf"):
            assert r["roofline"][key] == reference["roofline"][key]
        assert r["workloads"]["cpu_retrieval"]["index_ram_mb"] == reference["workloads"]["cpu_retrieval"]["index_ram_mb"]
        hy = r["hygiene"]
        assert hy["finalized"] is True
        assert hy["swap_delta_mib"] <= 0.0
        assert hy["peak_phys_footprint_gb"] > 0.0
        assert hy["end_phys_footprint_gb"] > 0.0
        assert hy["peak_phys_footprint_gb"] >= hy["end_phys_footprint_gb"] - 0.05
        assert hy["chain_ops"] >= 16
        assert hy["submission_eligible"] is True

        cr = r["workloads"]["cpu_retrieval"]
        assert cr["index_total_s"] > 0.0
        assert cr["q1_hybrid_ms"] > 0.0
        assert cr["q16_hybrid_ms_per_query"] > 0.0
        assert cr["q16_batch_speedup"] > 0.0
        assert cr["hybrid_vs_numpy_speedup"] > 0.0
        assert cr["effective_dense_scan_bw"]["pct_of_empirical_dram_roofline"] > 0.0
        if platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
            assert cr["resolved_dense_backend"] == "neon"
            assert cr["resolved_bm25_backend"] == "neon"

    # Compare representative wall times while leaving the production two-receipt gate intact.
    if not check_system_quiescence():
        def median_receipt(samples: list[dict[str, Any]]) -> dict[str, Any]:
            result = copy.deepcopy(samples[0])
            for workload, metrics in (
                ("cpu_retrieval", ("index_total_s", "q1_hybrid_ms", "q16_hybrid_ms_per_query")),
                ("cpu_dram_stream", ("measured_gbs",)),
            ):
                for key in metrics:
                    result["workloads"][workload][key] = median(r["workloads"][workload][key] for r in samples)
            return result

        drift = cli.check_repeatability_drift(median_receipt(first), median_receipt(second), max_drift_pct=2.0)
        assert drift["passed"] is True, f"Quiescent median drift exceeded 2%: {drift}"


def test_repeatability_drift_helper_enforces_2pct_kill_gate(tmp_path: Path) -> None:
    base = _make_clean_receipt(tmp_path)
    close = copy.deepcopy(base)
    close["workloads"]["cpu_retrieval"]["q1_hybrid_ms"] = round(
        base["workloads"]["cpu_retrieval"]["q1_hybrid_ms"] * 1.015, 4
    )
    ok_res = cli.check_repeatability_drift(base, close, max_drift_pct=2.0)
    assert ok_res["passed"] is True
    assert ok_res["max_drift_pct"] <= 2.0

    drifted = copy.deepcopy(base)
    drifted["workloads"]["cpu_retrieval"]["q1_hybrid_ms"] = round(
        base["workloads"]["cpu_retrieval"]["q1_hybrid_ms"] * 1.08, 4
    )
    bad_res = cli.check_repeatability_drift(base, drifted, max_drift_pct=2.0)
    assert bad_res["passed"] is False
    assert any("q1_hybrid_ms drifted" in r for r in bad_res["reasons"])

    bad_sha = copy.deepcopy(base)
    bad_sha["hygiene"]["parity_sha256"] = "0" * 64
    sha_res = cli.check_repeatability_drift(base, bad_sha, max_drift_pct=2.0)
    assert sha_res["passed"] is False
    assert sha_res["sha_match"] is False


# ---------------------------------------------------------------------------
# 3. Fail-Closed Rejection Tests (Part A & Part B)
# ---------------------------------------------------------------------------


def test_part_a_fails_closed_on_swap_growth(tmp_path: Path) -> None:
    with pytest.raises(cli.BenchmarkGateError) as exc_info:
        cli.run_benchmark(
            profile="roofline_only",
            stream_buf_mib=4,
            rounds=1,
            chain_ops=16,
            lock_path=tmp_path / "swap.lock",
            quiescence_checker=lambda: [],
            swap_window_factory=_fake_swap_factory(swap_delta=12.5),
        )
    assert any("swap_delta_mib" in r for r in exc_info.value.reasons)


def test_part_a_fails_closed_on_unfinalized_swap_window(tmp_path: Path) -> None:
    with pytest.raises(cli.BenchmarkGateError) as exc_info:
        cli.run_benchmark(
            profile="roofline_only",
            stream_buf_mib=4,
            rounds=1,
            chain_ops=16,
            lock_path=tmp_path / "unfin.lock",
            quiescence_checker=lambda: [],
            swap_window_factory=_fake_swap_factory(swap_delta=0.0, finalize_sets_true=False),
        )
    assert any("finalized" in r for r in exc_info.value.reasons)


def test_part_a_fails_closed_on_non_quiescent_and_refuses_file_emission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_user_prefix = "/" + "Users/" + "alice"
    monkeypatch.setattr(cli, "check_system_quiescence", lambda: [f"PID=999 CPU=88.0% RSS_KB=100 :: {fake_user_prefix}/heavy"])
    out_json = tmp_path / "should_not_exist.json"
    out_md = tmp_path / "should_not_exist.md"
    rc = cli.main(["--profile", "roofline_only", "--stream-buf-mib", "4", "--rounds", "1", "--json-out", str(out_json), "--markdown-out", str(out_md)])
    assert rc == 2
    assert not out_json.exists()
    assert not out_md.exists()

    # With --allow-non-quiescent, diagnostic receipt emits WITHOUT leaking the raw user path,
    # is stamped `quiescent=False, submission_eligible=False`, and Part B STILL rejects it fail-closed!
    rc2 = cli.main(
        [
            "--profile",
            "roofline_only",
            "--stream-buf-mib",
            "4",
            "--rounds",
            "1",
            "--allow-non-quiescent",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc2 == 0
    raw_txt = out_json.read_text(encoding="utf-8")
    assert fake_user_prefix not in raw_txt
    rec = json.loads(raw_txt)
    assert rec["hygiene"]["quiescent"] is False
    assert rec["hygiene"]["submission_eligible"] is False
    assert rec["hygiene"]["quiescence_contender_count"] == 1

    # Part B MUST reject non-quiescent diagnostic receipt unconditionally
    rc_sub = bs.main(["--receipt", str(out_json), "--dry-run"])
    assert rc_sub == 2


def test_part_a_rejects_chain_ops_below_16() -> None:
    with pytest.raises(ValueError, match="chain_ops"):
        cli.run_benchmark(profile="roofline_only", chain_ops=8, quiescence_checker=lambda: [])


def test_part_a_optional_gpu_profile_fails_closed_without_model() -> None:
    for prof in ("embeddings", "json_extract", "ocr"):
        with pytest.raises(cli.BenchmarkGateError):
            cli.run_benchmark(profile=prof, model=None, quiescence_checker=lambda: [])


def test_part_a_fails_closed_cli_no_files_on_swap_or_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "check_system_quiescence", lambda: [])
    monkeypatch.setattr(cli, "locked_swap_window", _fake_swap_factory(swap_delta=4.25))
    out_j = tmp_path / "swap_fail.json"
    out_m = tmp_path / "swap_fail.md"
    rc = cli.main(
        [
            "--profile",
            "roofline_only",
            "--stream-buf-mib",
            "4",
            "--rounds",
            "1",
            "--json-out",
            str(out_j),
            "--markdown-out",
            str(out_m),
        ]
    )
    assert rc == 2
    assert not out_j.exists()
    assert not out_m.exists()


def test_part_a_full_and_roofline_only_profiles(tmp_path: Path) -> None:
    rec_rf = cli.run_benchmark(
        profile="roofline_only",
        stream_buf_mib=4,
        rounds=2,
        chain_ops=16,
        lock_path=tmp_path / "rf.lock",
        quiescence_checker=lambda: [],
    )
    assert rec_rf["profile"] == "roofline_only"
    assert "cpu_dram_stream" in rec_rf["workloads"]
    assert "reference_decode_ceilings" in rec_rf["workloads"]
    assert bs.build_community_pr_bundle(rec_rf)["short_sha"]

    rec_full = cli.run_benchmark(
        profile="full",
        num_docs=1024,
        dim=128,
        stream_buf_mib=4,
        rounds=2,
        chain_ops=16,
        lock_path=tmp_path / "full.lock",
        quiescence_checker=lambda: [],
    )
    assert rec_full["profile"] == "full"
    assert "cpu_retrieval" in rec_full["workloads"]
    assert "cpu_dram_stream" in rec_full["workloads"]
    assert bs.build_community_pr_bundle(rec_full)["short_sha"]


def test_part_b_fails_closed_on_hygiene_and_parity_violations(tmp_path: Path, clean_receipt: dict[str, Any]) -> None:
    base = clean_receipt

    # 1. swap_delta_mib > 0
    bad_swap = copy.deepcopy(base)
    bad_swap["hygiene"]["swap_delta_mib"] = 0.01
    with pytest.raises(bs.SubmissionValidationError, match="swap"):
        bs.validate_and_sanitize_receipt(bad_swap)

    # 2. non-quiescent
    bad_q = copy.deepcopy(base)
    bad_q["hygiene"]["quiescent"] = False
    with pytest.raises(bs.SubmissionValidationError, match="quiescence"):
        bs.validate_and_sanitize_receipt(bad_q)

    # 3. corrupted parity_pass / parity_sha256
    bad_p = copy.deepcopy(base)
    bad_p["hygiene"]["parity_pass"] = False
    with pytest.raises(bs.SubmissionValidationError, match="parity"):
        bs.validate_and_sanitize_receipt(bad_p)

    bad_sha = copy.deepcopy(base)
    bad_sha["hygiene"]["parity_sha256"] = "not-a-valid-sha256"
    with pytest.raises(bs.SubmissionValidationError):
        bs.validate_and_sanitize_receipt(bad_sha)

    # 4. unfinalized swap window (Row 61)
    bad_fin = copy.deepcopy(base)
    bad_fin["hygiene"]["finalized"] = False
    with pytest.raises(bs.SubmissionValidationError, match="finalized"):
        bs.validate_and_sanitize_receipt(bad_fin)

    # 5. chain_ops < 16
    bad_chain = copy.deepcopy(base)
    bad_chain["hygiene"]["chain_ops"] = 4
    with pytest.raises(bs.SubmissionValidationError, match="chain_ops"):
        bs.validate_and_sanitize_receipt(bad_chain)

    # 6. omitted / zero peak_phys_footprint_gb
    bad_fp = copy.deepcopy(base)
    bad_fp["hygiene"]["peak_phys_footprint_gb"] = 0.0
    with pytest.raises(bs.SubmissionValidationError, match="footprint"):
        bs.validate_and_sanitize_receipt(bad_fp)

    # 7. invalid JSON / NaN constant rejected at load time
    nan_file = tmp_path / "nan.json"
    nan_file.write_text('{"schema_version": "fast-silicon.hw_bench.v1", "x": NaN}', encoding="utf-8")
    with pytest.raises(bs.SubmissionValidationError, match="invalid JSON"):
        bs.load_receipt_json(nan_file)

    broken_file = tmp_path / "broken.json"
    broken_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(bs.SubmissionValidationError, match="invalid JSON"):
        bs.load_receipt_json(broken_file)


# ---------------------------------------------------------------------------
# 4. Adversarial PII / Path-Leak Fuzz Suite (Part B)
# ---------------------------------------------------------------------------

_MAC_HOME_ROOT = "/" + "Users/"
_ADVERSARIAL_PII_SAMPLES: list[tuple[str, str]] = [
    ("macos_user_path", _MAC_HOME_ROOT + "secretuser/Work/fast-silicon"),
    ("alice_ssh_path", _MAC_HOME_ROOT + "alice/.ssh/id_rsa"),
    ("linux_home_path", "/home/bob/models/qwen.safetensors"),
    ("windows_user_path", r"C:\Users\charlie\Desktop\bench.json"),
    ("private_var_path", "/private/var/folders/ab/cdef1234/T/tmpfile"),
    ("tmp_lock_path", "/tmp/m4_gpu_validation.lock"),
    ("mdns_hostname", "Mikes-MacBook-Pro.local"),
    ("corp_hostname", "runner-07.corp.internal"),
    ("named_mac", "Alices-MacBook-Air"),
    ("ipv4_lan", "192.168.1.42"),
    ("ipv4_rfc1918", "10.0.0.7"),
    ("ipv6_link_local", "fe80::1ff:fe23:4567:890a"),
    ("ipv6_global", "2001:db8::1"),
    ("mac_address", "a4:83:e7:12:34:56"),
    ("email", "alice.smith@example.com"),
    ("openai_api_key_env", "API_KEY=sk-proj-abc1234567890abcdef"),
    ("github_pat", "ghp_1234567890abcdefghijklmnopqrstuv1234"),
    ("hf_token", "hf_abcdefghijklmnopqrstuvwxyz123456"),
    ("aws_key", "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE"),
    ("bearer_jwt", "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"),
    ("apple_serial", "C02ZW123MD6R"),
    ("uuid", "550e8400-e29b-41d4-a716-446655440000"),
    ("private_key_pem", "-----BEGIN OPENSSH PRIVATE KEY-----"),
]


@pytest.mark.parametrize(("case_name", "payload"), _ADVERSARIAL_PII_SAMPLES)
def test_adversarial_pii_fuzz_blocked_100_pct(clean_receipt: dict[str, Any], case_name: str, payload: str) -> None:
    base = clean_receipt

    # A) Injected into an extra top-level key -> default strict mode blocks fail-closed!
    injected_top = copy.deepcopy(base)
    injected_top["debug_note"] = f"context {payload}"
    with pytest.raises(bs.SubmissionValidationError):
        bs.build_community_pr_bundle(injected_top, fail_on_pii=True)

    # B) Injected into an allowlisted outcome detail -> ALWAYS blocked even if unknown keys are droppable!
    injected_outcome = copy.deepcopy(base)
    injected_outcome["outcomes"][0]["detail"] = f"Run on {payload} completed."
    with pytest.raises(bs.SubmissionValidationError):
        bs.build_community_pr_bundle(injected_outcome, fail_on_pii=False, allow_drop_unknown_keys=True)

    # C) Injected into an allowlisted hardware field -> ALWAYS blocked!
    injected_hw = copy.deepcopy(base)
    injected_hw["hardware"]["brand"] = f"Apple M4 Pro {payload}"
    with pytest.raises(bs.SubmissionValidationError):
        bs.build_community_pr_bundle(injected_hw, fail_on_pii=False, allow_drop_unknown_keys=True)

    # D) In allowlist-scrub mode (`fail_on_pii=False, allow_drop_unknown_keys=True`), unknown keys carrying PII
    #    are completely stripped so ZERO bytes of `payload` leak into emitted JSON or Markdown PR body!
    scrubbed_bundle = bs.build_community_pr_bundle(
        injected_top,
        fail_on_pii=False,
        allow_drop_unknown_keys=True,
    )
    assert payload not in scrubbed_bundle["sanitized_json"], f"LEAK in JSON for {case_name}"
    assert payload not in scrubbed_bundle["pr_body"], f"LEAK in PR body for {case_name}"
    assert payload not in scrubbed_bundle["pr_title"], f"LEAK in PR title for {case_name}"
    bs.assert_zero_pii_leak(scrubbed_bundle["sanitized_json"], context=f"scrub_json_{case_name}")
    bs.assert_zero_pii_leak(scrubbed_bundle["pr_body"], context=f"scrub_md_{case_name}")


def test_runtime_username_and_hostname_leak_blocked(clean_receipt: dict[str, Any]) -> None:
    base = clean_receipt
    cur_user = getpass.getuser()
    cur_host = socket.gethostname()
    cur_home = str(Path.home())

    for _label, tok in (("home", cur_home), ("host", cur_host), ("user", cur_user)):
        if len(tok) < 3 or tok.lower() in bs._GENERIC_HW_WORDS:
            continue
        tainted = copy.deepcopy(base)
        tainted["outcomes"][0]["detail"] = f"Ran benchmark for {tok} cleanly."
        with pytest.raises(bs.SubmissionValidationError):
            bs.build_community_pr_bundle(tainted)


def test_sensitive_key_names_rejected_even_with_benign_values(clean_receipt: dict[str, Any]) -> None:
    base = clean_receipt
    for k in ("username", "hostname", "serial_number", "env", "cwd", "lock_path", "raw_ps"):
        tainted = copy.deepcopy(base)
        tainted[k] = "benign_value"
        with pytest.raises(bs.SubmissionValidationError):
            bs.validate_and_sanitize_receipt(tainted, fail_on_pii=True)


# ---------------------------------------------------------------------------
# 5. Dry-Run PR Payload, End-to-End CLI, & Markdown Scorecard Tests
# ---------------------------------------------------------------------------


def test_end_to_end_cli_to_dry_run_pr_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "check_system_quiescence", lambda: [])
    receipt_path = tmp_path / "hw_receipt.json"
    md_path = tmp_path / "scorecard.md"
    sanitized_path = tmp_path / "community.json"
    pr_body_path = tmp_path / "pr_body.md"

    rc1 = cli.main(
        [
            "--profile",
            "cpu_retrieval",
            "--num-docs",
            "2048",
            "--dim",
            "128",
            "--rounds",
            "2",
            "--stream-buf-mib",
            "8",
            "--json-out",
            str(receipt_path),
            "--markdown-out",
            str(md_path),
        ]
    )
    assert rc1 == 0
    assert receipt_path.is_file()
    assert md_path.is_file()

    md_text = md_path.read_text(encoding="utf-8")
    assert "# fast-silicon Hardware Scorecard" in md_text
    assert "## Human Wall-Clock Outcomes" in md_text
    assert "## Leaderboard Row" in md_text
    bs.assert_zero_pii_leak(md_text, context="part_a_markdown_scorecard")

    # Feed receipt into bench_submit --dry-run (zero network!)
    rc2 = bs.main(
        [
            "--receipt",
            str(receipt_path),
            "--dry-run",
            "--json-out",
            str(sanitized_path),
            "--pr-body-out",
            str(pr_body_path),
        ]
    )
    assert rc2 == 0
    assert sanitized_path.is_file()
    assert pr_body_path.is_file()

    san_text = sanitized_path.read_text(encoding="utf-8")
    pr_md = pr_body_path.read_text(encoding="utf-8")
    bs.assert_zero_pii_leak(san_text, context="dry_run_sanitized_json")
    bs.assert_zero_pii_leak(pr_md, context="dry_run_pr_body")

    bundle = bs.build_community_pr_bundle(json.loads(receipt_path.read_text(encoding="utf-8")))
    assert bundle["target_rel_path"].startswith("docs/benchmarks/community/")
    assert bundle["target_rel_path"].endswith(f"_{bundle['short_sha']}.json")
    assert len(bundle["short_sha"]) == 8
    assert "### Human Wall-Clock Outcomes" in bundle["pr_body"]
    assert "### Row-61 Benchmark Hygiene & Verification" in bundle["pr_body"]
    assert "### Leaderboard Table Row" in bundle["pr_body"]


def test_open_community_pr_with_mocked_gh_runner(tmp_path: Path) -> None:
    rec = _make_clean_receipt(tmp_path)
    bundle = bs.build_community_pr_bundle(rec)
    calls: list[list[str]] = []

    def _fake_runner(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        calls.append(list(cmd))
        if cmd[:3] == ["gh", "pr", "create"]:
            return SimpleNamespace(returncode=0, stdout="https://github.com/example/fast-silicon/pull/999\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    res = bs.open_community_pr(bundle, repo_root=tmp_path, repo_slug="example/fast-silicon", runner=_fake_runner)
    assert res["opened"] is True
    assert res["pr_url"] == "https://github.com/example/fast-silicon/pull/999"
    assert (tmp_path / bundle["target_rel_path"]).is_file()
    assert calls[0] == ["gh", "auth", "status"]
    assert calls[1][:3] == ["git", "checkout", "-b"]
    assert calls[2] == ["git", "add", bundle["target_rel_path"]]
    assert calls[3][:2] == ["git", "commit"]
    assert calls[4][:3] == ["git", "push", "-u"]
    assert calls[5][:3] == ["gh", "pr", "create"]
    assert "--repo" in calls[5]


# ---------------------------------------------------------------------------
# 6. Row-61 Static Guard (`fast-ir-guard`) Audit
# ---------------------------------------------------------------------------


def test_fast_ir_guard_clean_zero_errors_and_warnings() -> None:
    targets = (
        _REPO_ROOT / "packages/fast-shared/src/fast_shared/agx_telemetry.py",
        _REPO_ROOT / "packages/fast-shared/src/fast_shared/roofline.py",
        _REPO_ROOT / "packages/fast-shared/src/fast_shared/hw_bench_cli.py",
        _REPO_ROOT / "scripts/bench_submit.py",
        Path(__file__).resolve(),
    )
    for fpath in targets:
        report = check_mlx_source(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        assert len(report.errors) == 0, f"fast-ir-guard errors in {fpath.name}: {report.errors}"
        assert len(report.warnings) == 0, f"fast-ir-guard warnings in {fpath.name}: {report.warnings}"


# ---------------------------------------------------------------------------
# 7. Chip-Aware GPU Lock, TMM-CC Fusion, & DVFS Prewarm Hooks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hw", "expected_name"),
    [
        ({"brand": "Apple M5", "chip_family": "M5"}, "m5_gpu_validation.lock"),
        ({"brand": "Apple M5 Pro", "chip_family": "M5 Pro"}, "m5_gpu_validation.lock"),
        ({"brand": "Apple M5 Max", "chip_family": "M5 Max"}, "m5_gpu_validation.lock"),
        ({"brand": "Apple M5 Ultra"}, "m5_gpu_validation.lock"),
        ({"brand": "Apple M4", "chip_family": "M4"}, "m4_gpu_validation.lock"),
        ({"brand": "Apple M4 Pro", "chip_family": "M4 Pro"}, "m4_gpu_validation.lock"),
        ({"brand": "Apple M4 Max", "chip_family": "M4 Max"}, "m4_gpu_validation.lock"),
        ({"brand": "Apple M3 Max", "chip_family": "M3 Max"}, "m4_gpu_validation.lock"),
    ],
)
def test_resolve_default_gpu_lock_path_chip_aware(hw: dict[str, Any], expected_name: str) -> None:
    resolved = cli.resolve_default_gpu_lock_path(hw, env={})
    assert resolved == Path("/tmp") / expected_name


def test_resolve_default_gpu_lock_path_honors_env_override() -> None:
    held = "/tmp/inherited_worker_gpu.lock"
    resolved = cli.resolve_default_gpu_lock_path(
        {"brand": "Apple M5 Max", "chip_family": "M5 Max"},
        env={"FAST_SILICON_GPU_LOCK_HELD_PATH": held},
    )
    assert resolved == Path(held)


def test_run_benchmark_probe_gpu_chip_lock_and_dvfs_prewarm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fast_shared.worker_hooks as fs_hooks

    seen_locks: list[Path] = []
    events: list[str] = []

    @contextmanager
    def _spy_swap(lock_path: Any, *, label: str = "test") -> Iterator[_FakeSwapWindow]:
        seen_locks.append(Path(lock_path))
        win = _FakeSwapWindow(swap_delta=0.0, finalize_sets_true=True)
        try:
            yield win
        finally:
            win.finalize()

    @contextmanager
    def _spy_wired_limit(*_a: Any, **_kw: Any) -> Iterator[None]:
        events.append("wired_limit_enter")
        try:
            yield None
        finally:
            events.append("wired_limit_exit")

    def _spy_dvfs() -> dict[str, Any]:
        events.append("dvfs_prewarm")
        return {"ran": True}

    def _fake_dram_bw(_sizes: Any) -> dict[str, Any]:
        events.append("measure_dram_bw")
        return {
            "peak_read_gbs": 240.0,
            "peak_copy_gbs": 210.0,
            "rows": [
                {"mb": 64, "mx_sum_gbs": 220.0, "metal_f4_read_gbs": 240.0, "metal_f4_copy_gbs": 210.0},
            ],
        }

    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)
    monkeypatch.setattr(cli, "wired_limit", _spy_wired_limit)
    monkeypatch.setattr(cli, "measure_dram_bw", _fake_dram_bw)
    monkeypatch.setattr(fs_hooks, "maybe_dvfs_prewarm_from_env", _spy_dvfs)

    # M5 Pro host -> MUST resolve /tmp/m5_gpu_validation.lock and call DVFS prewarm inside wired_limit()
    rec_m5 = cli.run_benchmark(
        profile="roofline_only",
        stream_buf_mib=4,
        rounds=1,
        chain_ops=16,
        probe_gpu=True,
        hardware_prober=lambda: {
            "brand": "Apple M5 Pro",
            "gpu_cores": 20,
            "mem_gb": 48,
            "cpu_cores": 14,
            "system": "Darwin",
            "machine": "arm64",
        },
        quiescence_checker=lambda: [],
        swap_window_factory=_spy_swap,
    )
    assert rec_m5["hygiene"]["parity_pass"] is True
    assert seen_locks == [Path("/tmp/m5_gpu_validation.lock")]
    assert events == ["wired_limit_enter", "dvfs_prewarm", "measure_dram_bw", "wired_limit_exit"]

    # M4 Pro host -> MUST resolve /tmp/m4_gpu_validation.lock
    seen_locks.clear()
    events.clear()
    _ = cli.run_benchmark(
        profile="roofline_only",
        stream_buf_mib=4,
        rounds=1,
        chain_ops=16,
        probe_gpu=True,
        hardware_prober=lambda: {
            "brand": "Apple M4 Pro",
            "gpu_cores": 20,
            "mem_gb": 48,
            "cpu_cores": 14,
            "system": "Darwin",
            "machine": "arm64",
        },
        quiescence_checker=lambda: [],
        swap_window_factory=_spy_swap,
    )
    assert seen_locks == [Path("/tmp/m4_gpu_validation.lock")]
    assert events == ["wired_limit_enter", "dvfs_prewarm", "measure_dram_bw", "wired_limit_exit"]


def test_cpu_retrieval_uses_tmm_cc_fusion_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_fusion_modes: list[str] = []
    real_pipeline_cls = cli.HybridRetrievalPipeline

    class _SpyHybridPipeline(real_pipeline_cls):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen_fusion_modes.append(str(kwargs.get("fusion_mode", "<unset>")))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(cli, "HybridRetrievalPipeline", _SpyHybridPipeline)
    rec = _make_clean_receipt(tmp_path)
    assert seen_fusion_modes == ["tmm_cc"]
    assert rec["workloads"]["cpu_retrieval"]["fusion_mode"] == "tmm_cc"
    card = next(c for c in rec["outcomes"] if c["id"] == "retrieval_hybrid_latency")
    assert "TMM-CC" in card["title"]
    # Verify sanitized PR submission bundle stays 100% compliant with bench_submit.py
    bundle = bs.build_community_pr_bundle(rec)
    assert bundle["short_sha"] and len(bundle["short_sha"]) == 8


# ---------------------------------------------------------------------------
# 8. fs-tj0s: Zero-Eager-MLX, AGX Total-SoC J/tok, Safe wired_limit & Fail-Closed Gates
# ---------------------------------------------------------------------------


def test_zero_eager_mlx_import_for_agx_roofline_and_hw_bench_cli() -> None:
    import subprocess
    import sys

    probe = (
        "import sys\n"
        "class _BlockMLX:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'mlx' or fullname.startswith('mlx.'):\n"
        "            raise ImportError('MLX import forbidden on pure-CPU import')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockMLX())\n"
        "import fast_shared\n"
        "from fast_shared import agx_telemetry, roofline, hw_bench_cli\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
        "pol = roofline.resolve_slc_rotation_policy({'brand': 'Apple M4 Pro', 'gpu_cores': 20, 'mem_gb': 48})\n"
        "assert pol['min_out_of_cache_mb'] >= 72\n"
        "eng = roofline.build_engine_rooflines({'brand': 'Apple M5', 'gpu_cores': 10, 'ane_cores': 16, 'mem_gb': 24})\n"
        "assert eng['gpu']['engine'] == 'gpu' and eng['ane']['engine'] == 'ane'\n"
        "en = agx_telemetry.compute_soc_energy_metrics(gpu_energy_j=0.5, cpu_energy_j=1.0, dram_energy_j=0.25, elapsed_s=0.5, tokens=50)\n"
        "assert en['gpu_j_per_tok'] == 0.01 and en['soc_j_per_tok'] == 0.035\n"
        "print('OK_ZERO_MLX')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Pure-CPU import pulled MLX: stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert "OK_ZERO_MLX" in proc.stdout


def test_hw_bench_cli_agx_soc_telemetry_slc_sizes_and_safe_wired_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fast_shared.worker_hooks as fs_hooks

    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)

    class _StubAgxWin:
        def __init__(self, payload: dict[str, Any] | None) -> None:
            self._payload = payload

        def start(self) -> _StubAgxWin:
            return self

        def stop(self) -> dict[str, Any] | None:
            return self._payload

    # 1. Non-macOS / unavailable telemetry degrades cleanly to None fields and remains submittable
    rec_linux = cli.run_benchmark(
        profile="roofline_only",
        stream_buf_mib=4,
        rounds=1,
        chain_ops=16,
        lock_path=tmp_path / "linux.lock",
        hardware_prober=lambda: {
            "brand": "Apple M4 Pro",
            "gpu_cores": 20,
            "mem_gb": 48,
            "cpu_cores": 14,
            "ane_cores": 16,
            "system": "Linux",
            "machine": "aarch64",
        },
        quiescence_checker=lambda: [],
        agx_window_factory=lambda: _StubAgxWin(None),
    )
    assert rec_linux["agx_telemetry"]["available"] is False
    assert rec_linux["agx_telemetry"]["gpu_j_per_tok"] is None
    assert rec_linux["agx_telemetry"]["soc_j_per_tok"] is None
    assert rec_linux["hygiene"]["safe_wired_limit_gb"] == pytest.approx(36.0)
    assert rec_linux["roofline"]["slc_mib"] == pytest.approx(24.0)
    assert rec_linux["roofline"]["min_out_of_cache_mb"] >= 72
    assert rec_linux["roofline"]["engine_rooflines"]["gpu"]["roofline_domain"] == "gpu_unified_dram"
    assert rec_linux["roofline"]["engine_rooflines"]["ane"]["roofline_domain"] == "ane_dual_ridge"
    assert rec_linux["hygiene"]["submission_eligible"] is True
    san_linux = bs.validate_and_sanitize_receipt(rec_linux)
    assert san_linux["agx_telemetry"]["available"] is False

    # 2. GPU probe wires recommended_safe_wired_limit_bytes, >=3x SLC sizes, fallback gpu_dvfs_prewarm(15.0),
    #    and preserves GPU + total-SoC J/tok in receipt & outcome cards
    seen_wired: list[int | None] = []
    seen_gpu_sizes: list[list[int]] = []
    fallback_prewarms: list[float] = []

    @contextmanager
    def _spy_wired(limit_bytes: int | None = None) -> Iterator[None]:
        seen_wired.append(limit_bytes)
        yield None

    @contextmanager
    def _spy_swap(_lock: Any, *, label: str = "test") -> Iterator[_FakeSwapWindow]:
        win = _FakeSwapWindow(swap_delta=0.0, finalize_sets_true=True)
        try:
            yield win
        finally:
            win.finalize()

    def _fake_dram_bw(sizes: list[int]) -> dict[str, Any]:
        seen_gpu_sizes.append(list(sizes))
        return {
            "engine": "gpu",
            "roofline_domain": "gpu_unified_dram",
            "slc_bytes": 16 * 1024 * 1024,
            "min_out_of_cache_mb": 48,
            "dvfs_prewarm_ms": 15.0,
            "bw_sanity": {"ok": True, "suspect": False, "warnings": [], "checks_count": 2},
            "peak_read_gbs": 135.0,
            "peak_copy_gbs": 122.0,
            "rows": [
                {
                    "mb": sizes[0],
                    "rotation_slots": 1,
                    "working_set_mb": sizes[0],
                    "exceeds_3x_slc": True,
                    "mx_sum_gbs": 128.0,
                    "metal_f4_read_gbs": 135.0,
                    "metal_f4_copy_gbs": 122.0,
                    "bw_sanity_ok": True,
                }
            ],
        }

    monkeypatch.setattr(cli, "wired_limit", _spy_wired)
    monkeypatch.setattr(cli, "measure_dram_bw", _fake_dram_bw)
    monkeypatch.setattr(cli, "gpu_dvfs_prewarm", lambda ms, **_kw: fallback_prewarms.append(float(ms)) or True)
    monkeypatch.setattr(fs_hooks, "maybe_dvfs_prewarm_from_env", lambda: {"ran": False})

    rich_agx = {
        "available": True,
        "elapsed_s": 0.25,
        "active_mhz": 1500.0,
        "peak_mhz": 1578.0,
        "active_mhz_pct_of_peak": 95.06,
        "active_frac": 0.92,
        "cltm_clamped": False,
        "cltm_clamped_frac": 0.0,
        "ivdm_throttles": 0,
        "total_throttles": 0,
        "spill_events": 0,
        "spill_max_kib": 0,
        "recovery_delta": 0,
        "gpu_energy_j": 1.28,
        "gpu_power_w": 5.12,
        "gpu_sram_energy_j": 0.08,
        "cpu_energy_j": 0.64,
        "ane_energy_j": 0.0,
        "dram_energy_j": 0.56,
        "soc_energy_j": 2.56,
        "soc_power_w": 10.24,
        "soc_energy_components": ["ane", "cpu", "dram", "gpu", "gpu_sram"],
        "sampler_overhead_ms": 3.5,
    }
    rec_m5 = cli.run_benchmark(
        profile="roofline_only",
        stream_buf_mib=4,
        rounds=1,
        chain_ops=16,
        probe_gpu=True,
        dvfs_prewarm_ms=5.0,  # clamped up to >=15.0 ms
        tokens=128,
        hardware_prober=lambda: {
            "brand": "Apple M5",
            "gpu_cores": 10,
            "mem_gb": 24,
            "cpu_cores": 10,
            "ane_cores": 16,
            "system": "Darwin",
            "machine": "arm64",
        },
        quiescence_checker=lambda: [],
        swap_window_factory=_spy_swap,
        agx_window_factory=lambda: _StubAgxWin(rich_agx),
    )
    assert seen_gpu_sizes == [[48, 256]]
    assert fallback_prewarms == [15.0]
    assert len(seen_wired) == 1 and seen_wired[0] is not None and seen_wired[0] > 0
    assert rec_m5["agx_telemetry"]["gpu_j_per_tok"] == pytest.approx(0.01)
    assert rec_m5["agx_telemetry"]["soc_j_per_tok"] == pytest.approx(0.02)
    assert rec_m5["agx_telemetry"]["active_mhz_pct_of_peak"] == pytest.approx(95.06)
    assert rec_m5["hygiene"]["submission_eligible"] is True
    assert any(c["id"] == "agx_power_and_dvfs" for c in rec_m5["outcomes"])
    bundle = bs.build_community_pr_bundle(rec_m5)
    assert "`agx_telemetry`:" in bundle["pr_body"]
    assert "gpu_j_per_tok=0.01" in bundle["pr_body"]
    assert "soc_j_per_tok=0.02" in bundle["pr_body"]
    assert bs.scan_text_for_pii(bundle["pr_body"]) == []
    assert bs.scan_object_for_pii(bundle["sanitized_receipt"]) == []


def test_bench_submit_agx_telemetry_allowlist_and_fail_closed_gates(tmp_path: Path) -> None:
    base = _make_clean_receipt(tmp_path)
    base["agx_telemetry"] = {
        "available": True,
        "gpu_active_workload": True,
        "dvfs_prewarm_ms": 15.0,
        "elapsed_s": 0.5,
        "active_mhz": 1500.0,
        "peak_mhz": 1578.0,
        "active_mhz_pct_of_peak": 95.06,
        "active_frac": 0.9,
        "cltm_clamped": False,
        "cltm_clamped_frac": 0.0,
        "ivdm_throttles": 0,
        "total_throttles": 0,
        "spill_events": 0,
        "spill_max_kib": 0,
        "recovery_delta": 0,
        "gpu_energy_j": 1.0,
        "gpu_power_w": 2.0,
        "gpu_j_per_tok": 0.01,
        "gpu_sram_energy_j": 0.1,
        "cpu_energy_j": 1.5,
        "ane_energy_j": 0.0,
        "dram_energy_j": 0.4,
        "soc_energy_j": 3.0,
        "soc_power_w": 6.0,
        "soc_j_per_tok": 0.03,
        "soc_energy_components": ["ane", "cpu", "dram", "gpu", "gpu_sram"],
        "sampler_overhead_ms": 3.2,
    }
    clean = bs.validate_and_sanitize_receipt(base)
    assert clean["agx_telemetry"]["gpu_j_per_tok"] == pytest.approx(0.01)
    assert clean["agx_telemetry"]["soc_j_per_tok"] == pytest.approx(0.03)
    assert bs.scan_object_for_pii(clean) == []

    # 1. Fail closed on recovery_delta > 0 (unconditional, even on CPU-only workload)
    bad_recovery = copy.deepcopy(base)
    bad_recovery["agx_telemetry"]["gpu_active_workload"] = False
    bad_recovery["agx_telemetry"]["recovery_delta"] = 1
    assert any("recovery_delta" in r for r in cli.evaluate_receipt_gates(bad_recovery))
    with pytest.raises(bs.SubmissionValidationError, match="recovery_delta"):
        bs.validate_and_sanitize_receipt(bad_recovery)

    # 2. Fail closed on severe GPU P-state collapse (< 80% of peak MHz)
    bad_pstate = copy.deepcopy(base)
    bad_pstate["agx_telemetry"]["active_mhz"] = 750.0
    bad_pstate["agx_telemetry"]["active_mhz_pct_of_peak"] = 47.53
    assert any(
        "P-state collapse" in r
        for r in cli.evaluate_receipt_gates(bad_pstate, require_gpu_clock_health=True)
    )
    with pytest.raises(bs.SubmissionValidationError, match="P-state collapse"):
        bs.validate_and_sanitize_receipt(bad_pstate)

    # 3. Fail closed on roofline BW sanity suspect flag (DCE / SLC cache mirage)
    bad_bw = copy.deepcopy(base)
    bad_bw["workloads"]["cpu_dram_stream"]["bw_sanity"] = {
        "ok": False,
        "suspect": True,
        "code": "SUSPECT_DCE_OR_CACHE_HIT",
    }
    assert any("SUSPECT_DCE_OR_CACHE_HIT" in r for r in cli.evaluate_receipt_gates(bad_bw))
    with pytest.raises(bs.SubmissionValidationError, match="SUSPECT_DCE_OR_CACHE_HIT"):
        bs.validate_and_sanitize_receipt(bad_bw)

    # 4. Fail closed on unverified parity
    bad_parity = copy.deepcopy(base)
    bad_parity["hygiene"]["parity_pass"] = False
    with pytest.raises(bs.SubmissionValidationError, match="parity"):
        bs.validate_and_sanitize_receipt(bad_parity)

    # 5. Fail closed on unknown/PII keys injected inside agx_telemetry
    bad_pii = copy.deepcopy(base)
    bad_pii["agx_telemetry"]["host_path"] = "/" + "Users/secretuser/bench.json"
    with pytest.raises(bs.SubmissionValidationError):
        bs.validate_and_sanitize_receipt(bad_pii)


def test_resolve_safe_wired_cap_bytes_honors_fast_worker_env_without_mlx_fs_a2g6(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify hw_bench_cli._resolve_safe_wired_cap_bytes respects FAST_WORKER_SAFE_WIRED_LIMIT_BYTES (fs-a2g6)."""
    import sys

    gib = 1024**3
    hw_48g = {"mem_bytes": 48 * gib, "mem_gb": 48}
    expected_48g_safe = int(0.75 * 48 * gib)

    # Guard against accidental MLX import when probe_gpu=False.
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)

    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    assert cli._resolve_safe_wired_cap_bytes(hw_48g, probe_gpu=False) == expected_48g_safe

    # Tighter fast-worker cap MUST clamp downwards.
    tighter = 16 * gib
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(tighter))
    assert cli._resolve_safe_wired_cap_bytes(hw_48g, probe_gpu=False) == tighter

    # Looser env cap MUST still clamp to safe curve ceiling.
    looser = 44 * gib
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(looser))
    assert cli._resolve_safe_wired_cap_bytes(hw_48g, probe_gpu=False) == expected_48g_safe



