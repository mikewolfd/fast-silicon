"""Synthetic, CPU-only qualification controls for both benchmark runners."""

from copy import deepcopy
import math

import pytest

from fast_shared.outcome_eval.evidence import (
    bucket_caps,
    fitting_buckets,
    validate_evidence,
    validate_manifest,
)


@pytest.fixture
def control():
    suite = dict(
        package="fast-qwen4", suite_id="tools", slice_hash="slice", backend="native",
        guidance="off", item_ids=["case-1", "case-7"], source_ids=["doc-x", "doc-z"],
        min_score=0.75, max_loss=0.05,
    )
    manifest = dict(
        version=1, workload_hash="workload", capacity_bytes=24_000_000_000,
        limit_bytes=19_200_000_000, arms={"A": "same", "B": "same"}, baseline="A",
        repeats=2, suites=[suite],
    )
    rows = [
        dict(
            **{k: deepcopy(v) for k, v in suite.items() if k not in ("min_score", "max_loss")},
            config_label=label, config_hash="same", workload_hash="workload", repeat=repeat, round=1,
            status="ok", gate_verdict="PASS", process_status="ok", returncode=0,
            wall_sec=1, n_items=2, per_item_effective_scores=[1, 1], objective_score_e2e=1,
            peak_bytes=17_000_000_000, swap_delta_mib=-1,
        )
        for repeat, label in ((1, "A"), (1, "B"), (2, "B"), (2, "A"))
    ]
    return manifest, rows


def check(control, status="PASS", reason=None, *, swap=0):
    result = validate_evidence(*control, lock_swap_delta_mib=swap)
    assert result["status"] == status, result
    if reason:
        assert reason in result["reasons"]
    else:
        assert not result["reasons"]
    return result


def test_identical_control_keyed_by_suite_and_repeat(control):
    manifest, rows = control
    manifest["suites"].append(dict(manifest["suites"][0], suite_id="knowledge"))
    rows.extend([dict(row, suite_id="knowledge") for row in rows])
    rows[2]["peak_bytes"] += 1
    frozen = deepcopy(control)
    result = check(control)
    assert frozen == control
    assert result["matched_records"] == result["expected_records"] == 8
    assert result["peak_bytes_by_arm"] == {"A": 17_000_000_000, "B": 17_000_000_001}
    manifest["arms"] = {"B": "same", "A": "same"}
    manifest["suites"].reverse()
    rows.reverse()
    assert check(control) == result


def test_reordered_multi_round_pairs(control):
    manifest, rows = control
    manifest.update(repeats=4, rounds=2)
    rows.extend([dict(row, round=2, repeat=row["repeat"] + 2) for row in rows])
    rows.reverse()
    assert check(control)["matched_records"] == 8
    rows[0]["round"] = 1
    check(control, "FAIL", "inconsistent_round")


def test_round_count_includes_final_partial_pair(control):
    manifest, rows = control
    manifest.update(repeats=3, rounds=1)
    rows.extend([dict(row, round=2, repeat=3) for row in rows[:2]])
    assert validate_manifest(manifest)["status"] == "FAIL"
    check(control, "FAIL", "inconsistent_round_count")
    manifest["rounds"] = 2
    check(control)


def test_backend_pair_must_be_declared(control):
    manifest, rows = control
    rows[1]["backend"] = rows[2]["backend"] = "stock"
    check(control, "FAIL", "unexpected_record")
    suite = manifest["suites"][0]
    suite["backend_by_arm"] = {"A": suite.pop("backend"), "B": "stock"}
    check(control)
    del suite["backend_by_arm"]["B"]
    check(control, "UNRESOLVED", "invalid_backend")


def test_repeat_loss_and_worst_peak_survive_failed_run(control):
    _, rows = control
    rows[2].update(per_item_effective_scores=[1, 0], objective_score_e2e=.5, peak_bytes=22_000_000_000)
    result = check(control, "FAIL", "below_score_floor")
    assert {"excessive_paired_loss", "peak_exceeds_limit"} <= set(result["reasons"])
    assert result["peak_bytes"] == result["peak_bytes_by_arm"]["B"] == 22_000_000_000
    rows[2].update(status="failed", gate_verdict="FAIL", returncode=1)
    assert check(control, "FAIL", "peak_exceeds_limit")["peak_bytes"] == 22_000_000_000


def test_loss_is_paired_and_inclusive(control):
    manifest, rows = control
    manifest["arms"]["B"] = "compressed"
    rows[1]["config_hash"] = rows[2]["config_hash"] = "compressed"
    rows[2].update(per_item_effective_scores=[1, .9], objective_score_e2e=.95)
    check(control)
    rows[2].update(per_item_effective_scores=[1, .89], objective_score_e2e=.945)
    check(control, "FAIL", "excessive_paired_loss")
    rows[3].update(per_item_effective_scores=[1, .89], objective_score_e2e=.945)
    check(control)


def test_exact_limit_and_tighter_guard(control):
    manifest, rows = control
    manifest["limit_bytes"] = 24_000_000_000
    rows[0]["peak_bytes"] = 19_200_000_000
    assert check(control)["effective_limit_bytes"] == 19_200_000_000
    rows[0]["peak_bytes"] += 1
    check(control, "FAIL", "peak_exceeds_limit")
    manifest.update(capacity_bytes=48_000_000_000, limit_bytes=19_200_000_000)
    check(control, "FAIL", "peak_exceeds_limit")


@pytest.mark.parametrize("field,value,reason", [
    ("workload_hash", "other", "manifest_drift"), ("config_hash", "other", "manifest_drift"),
    ("suite_id", "other", "unexpected_record"), ("guidance", "on", "unexpected_record"),
    ("slice_hash", "other", "unexpected_record"), ("package", "other", "unexpected_record"),
    ("config_label", "C", "unexpected_record"), ("repeat", 3, "unexpected_record"),
    ("item_ids", ["case-7", "case-1"], "mismatched_item_ids"),
    ("source_ids", ["doc-z", "doc-x"], "mismatched_source_ids"),
    ("objective_score_e2e", .99, "inconsistent_score"),
    ("gate_verdict", "FAIL", "gate_failed"), ("returncode", 1, "nonzero_exit"),
    ("returncode", 3, "inconsistent_skip"), ("process_status", "timeout", "timeout"),
    ("diagnostics", {"device_guard_tripped": True}, "device_guard_tripped"),
    ("diagnostics", {"memory_guard_tripped": True}, "memory_guard_tripped"),
    ("round", 2, "inconsistent_round"), ("round", True, "inconsistent_round"),
    ("round", 1.0, "inconsistent_round"), ("round", 0, "inconsistent_round"),
    ("swap_delta_mib", .0001, "positive_arm_swap"),
])
def test_explicit_failure(control, field, value, reason):
    control[1][0][field] = value
    check(control, "FAIL", reason)


@pytest.mark.parametrize("field,value,reason", [
    ("round", None, "missing_round"),
    ("peak_bytes", None, "invalid_peak_bytes"), ("peak_bytes", math.nan, "invalid_peak_bytes"),
    ("peak_bytes", math.inf, "invalid_peak_bytes"), ("peak_bytes", True, "invalid_peak_bytes"),
    ("peak_bytes", 1.2, "invalid_peak_bytes"), ("peak_bytes", 0, "invalid_peak_bytes"),
    ("peak_bytes", -1, "invalid_peak_bytes"), ("wall_sec", 0, "invalid_wall_sec"),
    ("wall_sec", math.inf, "invalid_wall_sec"), ("swap_delta_mib", None, "invalid_arm_swap"),
    ("per_item_effective_scores", [1], "invalid_item_scores"),
    ("per_item_effective_scores", [1, math.nan], "invalid_item_scores"),
    ("objective_score_e2e", None, "invalid_objective_score"),
    ("n_items", 1, "invalid_item_count"), ("source_ids", None, "missing_source_ids"),
    ("repeat", True, "missing_record_identity"), ("suite_id", [], "missing_record_identity"),
    ("returncode", False, "missing_returncode"), ("gate_verdict", "INFO", "execution_not_verified"),
])
def test_incomplete_record(control, field, value, reason):
    control[1][0][field] = value
    check(control, "UNRESOLVED", reason)


@pytest.mark.parametrize("changes", [
    {"version": True}, {"arms": {"A": "a"}}, {"arms": {"A": "a", "B": "b", "C": "c"}},
    {"baseline": "C"}, {"suites": []}, {"capacity_bytes": None}, {"capacity_bytes": 0},
    {"capacity_bytes": math.inf}, {"limit_bytes": False}, {"repeats": 0}, {"workload_hash": ""},
])
def test_invalid_plan_rejected_before_launch_and_on_replay(control, changes):
    manifest, rows = control
    manifest.update(changes)
    result = validate_manifest(manifest)
    assert result["status"] == "UNRESOLVED"
    assert validate_evidence(manifest, rows, lock_swap_delta_mib=0)["reasons"] == result["reasons"]


@pytest.mark.parametrize("flag", ["smoke", "advisory_gates"])
def test_diagnostic_runs_cannot_qualify(control, flag):
    control[0][flag] = True
    assert validate_manifest(control[0])["status"] == "BLOCKED"
    check(control, "BLOCKED", "diagnostic_only")


def test_known_breach_dominates_missing_capacity(control):
    manifest, rows = control
    del manifest["capacity_bytes"]
    rows[-1]["peak_bytes"] = 22_000_000_000
    check(control, "FAIL", "peak_exceeds_limit")


def test_invalid_suite(control):
    manifest, _ = control
    suite = manifest["suites"][0]
    suite["source_ids"] = ["doc", "doc"]  # Several cases may share a source.
    assert validate_manifest(manifest)["status"] == "PASS"
    manifest["suites"].append(deepcopy(suite))
    check(control, "FAIL", "duplicate_suite")
    manifest["suites"].pop()
    suite["item_ids"] = ["a", "a"]
    suite["min_score"] = math.nan
    result = check(control, "UNRESOLVED", "invalid_ordered_ids")
    assert "invalid_quality_policy" in result["reasons"]


def test_coverage_is_one_to_one(control):
    manifest, rows = control
    check((manifest, []), "UNRESOLVED", "missing_record")
    rows.pop()
    check(control, "UNRESOLVED", "missing_record")
    rows.append(rows[0])
    assert "missing_record" in check(control, "FAIL", "duplicate_record")["reasons"]


def test_explicit_failure_dominates_skip_and_missing_evidence(control):
    _, rows = control
    rows[0] = dict(status="skipped", process_status="skipped", gate_verdict="SKIP", returncode=3)
    check(control, "BLOCKED", "required_skip")
    rows.append({"status": "timeout"})
    check(control, "FAIL", "timeout", swap=None)
    check(({}, rows), "FAIL", "timeout", swap=None)


def test_lock_window_is_independent(control):
    check(control, "FAIL", "positive_lock_swap", swap=.0001)
    check(control, "UNRESOLVED", "invalid_lock_swap", swap=None)
    check(control, "UNRESOLVED", "invalid_lock_swap", swap=math.nan)


@pytest.mark.parametrize("percent,caps", [
    (80, [6_400_000_000, 12_800_000_000, 19_200_000_000, 28_800_000_000, 38_400_000_000]),
    (78, [6_240_000_000, 12_480_000_000, 18_720_000_000, 28_080_000_000, 37_440_000_000]),
])
def test_exact_decimal_boundaries(percent, caps):
    labels = [8, 16, 24, 36, 48]
    assert bucket_caps(percent) == dict(zip(labels, caps, strict=True))
    for i, cap in enumerate(caps):
        assert fitting_buckets(cap - 1, percent) == labels[i:]
        assert fitting_buckets(cap, percent) == labels[i:]
        assert fitting_buckets(cap + 1, percent) == labels[i + 1:]


def test_fit_distinguishes_unknown_from_measured_miss():
    assert fitting_buckets(38_400_000_001) == []
    with pytest.raises(ValueError):
        fitting_buckets(None)
    with pytest.raises(ValueError):
        bucket_caps(92)
