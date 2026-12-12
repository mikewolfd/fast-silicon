"""Synthetic offline finalist comparisons. No device or model required."""

from copy import deepcopy
import hashlib
import json

import pytest

from fast_shared.outcome_eval.qualification import policy_hash, qwen4_policy, rank_pair


GB = 1_000_000_000


def _pair(n=400, slices=("knowledge",), repeats=2):
    names = [name for name in slices for _ in range(n)]
    suite = {
        "suite_id": "held-out", "package": "qwen4", "slice_hash": "frozen", "guidance": "fixed",
        "backend": "mlx", "item_ids": [f"item{i}" for i in range(len(names))],
        "source_ids": [f"doc{i}" for i in range(len(names))], "slice_ids": names,
        "min_score": 0, "max_loss": 1,
    }
    manifest = {
        "version": 1, "arms": {"native": "original", "packed": "compressed"}, "baseline": "native",
        "workload_hash": "offline", "repeats": repeats, "capacity_bytes": 64 * GB, "limit_bytes": 50 * GB,
        "suites": [suite], "policy": qwen4_policy(slices, blind=True, speed_tie_fraction=0.01,
                                                memory_tie_bytes=10_000),
    }
    rows = []
    for i in range(1, repeats + 1):
        for arm in manifest["arms"]:
            rows.append({
                **{k: deepcopy(suite[k]) for k in ("suite_id", "package", "slice_hash", "guidance",
                                                  "backend", "item_ids", "source_ids")},
                "config_label": arm, "config_hash": manifest["arms"][arm], "workload_hash": "offline",
                "repeat": i, "round": (i + 1) // 2, "wall_sec": 10 if arm == "native" else 11,
                "status": "ok", "process_status": "ok", "gate_verdict": "PASS", "returncode": 0,
                "swap_delta_mib": 0, "peak_bytes": (17 if arm == "native" else 12) * GB,
                "diagnostics": {"slice_ids": names.copy(), "critical_substitutions": 0},
                "n_items": len(names), "per_item_effective_scores": [1] * len(names), "objective_score_e2e": 1,
            })
    return manifest, rows


def _rank(manifest, rows, *, freeze=True):
    if freeze and "policy" in manifest:
        digest = policy_hash(manifest["policy"])
        manifest = dict(manifest, policy_hash=digest)
        rows = [dict(row, policy_hash=digest) for row in rows]
    report = rank_pair(manifest, rows, lock_swap_delta_mib=0)
    assert len(report["decisions"]) == 10
    json.dumps(report, allow_nan=False)
    return report


def _decision(report, objective="memory", gb=24):
    return next(d for d in report["decisions"] if d["optimization"] == objective and d["bucket_gb"] == gb)


def _scores(row, scores):
    row["per_item_effective_scores"] = scores
    row["objective_score_e2e"] = sum(scores) / len(scores)


def test_service_limits_fit_objectives_policy_hash_and_order_independence():
    manifest, rows = _pair()
    result = _rank(manifest, rows)
    assert result["status"] == "PASS"
    assert result["fits"]["native"]["fitting_buckets_gb"] == [24, 36, 48]
    assert result["fits"]["packed"]["minimum_bucket_gb"] == 16
    assert _decision(result, gb=8)["reasons"] == ["no_eligible_candidate"]
    assert _decision(result, gb=16)["basis"] == "sole_eligible"
    assert _decision(result)["winner"] == "packed"
    assert _decision(result, "speed")["winner"] == "native"
    assert result["comparisons"]["memory"]["paired_gain_range"] == [5 * GB, 5 * GB]
    assert result["comparisons"]["speed"]["paired_gain_range"] == pytest.approx([-1 / 11] * 2)
    policy_bytes = json.dumps(manifest["policy"], sort_keys=True, separators=(",", ":")).encode()
    assert result["policy_hash"] == hashlib.sha256(policy_bytes).hexdigest()

    manifest["arms"] = dict(reversed(manifest["arms"].items()))
    assert _rank(manifest, rows[::-1]) == result
    manifest["policy"]["max_throughput_loss"] = 0.05
    stricter = _rank(manifest, rows)
    assert stricter["policy_hash"] != result["policy_hash"]
    assert stricter["fits"] == result["fits"]
    for objective in ("speed", "memory"):
        decision = _decision(stricter, objective)
        assert decision["winner"] == "native"
        assert decision["excluded"]["packed"] == ["excessive_throughput_loss"]
        assert _decision(stricter, objective, 16)["winner"] is None


def test_hidden_knowledge_loss_and_per_repeat_floor():
    manifest, rows = _pair(slices=("knowledge", "tools"))
    _scores(rows[2], [1] * 400 + [0.96] * 400)
    _scores(rows[3], [0.96] * 400 + [1] * 400)
    assert rows[2]["objective_score_e2e"] == pytest.approx(rows[3]["objective_score_e2e"])
    manifest["policy"]["slices"]["knowledge"]["min_score"] = 0.97
    result = _rank(manifest, rows)
    assert result["evidence"]["status"] == "PASS"
    assert result["quality"]["knowledge"]["alpha"] == 0.025
    assert _decision(result)["excluded"]["packed"] == ["below_floor:knowledge", "excessive_loss:knowledge"]
    assert all(d["winner"] != "packed" for d in result["decisions"])


def test_fractional_scores_and_exact_one_point_boundary():
    manifest, rows = _pair(n=1000)
    _scores(rows[1], [0.999] * 1000)
    result = _rank(manifest, rows)
    assert 0.001 < result["quality"]["knowledge"]["loss_upper"] < 0.01
    assert _decision(result)["winner"] == "packed"
    _scores(rows[1], [0.99] * 1000)
    result = _rank(manifest, rows)
    assert "packed" not in _decision(result)["excluded"]
    assert result["reasons"] == ["uncertain_loss:knowledge"]


def test_repeated_related_items_do_not_increase_independent_quality_sample():
    manifest, rows = _pair(n=600, repeats=4)
    for row in [*rows, *manifest["suites"]]:
        row["source_ids"] = [f"doc{i % 50}" for i in range(600)]
    result = _rank(manifest, rows)
    quality = result["quality"]["knowledge"]
    assert quality["sources"] == 50
    assert quality["loss_upper"] == pytest.approx(1 - 0.05 ** (1 / 50))
    assert "insufficient_sources:knowledge" in result["reasons"]
    assert all(d["winner"] is None for d in result["decisions"])


@pytest.mark.parametrize("n,passes", [(597, False), (598, True)])
def test_zero_event_bound(n, passes):
    manifest, rows = _pair(n=n)
    manifest["policy"]["slices"]["knowledge"]["max_loss"] = 0.005
    assert (_rank(manifest, rows)["status"] == "PASS") is passes


def test_explicit_critical_substitution_counts_and_missing_or_invalid_evidence():
    manifest, rows = _pair(slices=("knowledge", "tools"))
    rows[-1]["diagnostics"]["critical_substitutions"] = {"knowledge": 0, "tools": 1}
    result = _rank(manifest, rows)
    assert _decision(result)["excluded"]["packed"] == ["critical_substitutions:tools"]
    assert _decision(result)["winner"] == "native"
    for counts in [None, {}, {"knowledge": 0}, -1, False, "0"]:
        rows[-1]["diagnostics"]["critical_substitutions"] = counts
        result = _rank(manifest, rows)
        assert result["status"] == "UNRESOLVED"
        assert all(d["winner"] is None for d in result["decisions"])
    rows[-1]["diagnostics"]["critical_substitutions"] = 0
    rows[0]["diagnostics"]["critical_substitutions"] = 1
    assert _rank(manifest, rows)["status"] == "FAIL"


def test_tie_uncertainty_and_replicated_speed_gain():
    manifest, rows = _pair()
    for row in rows:
        row["wall_sec"] = 10
    tied = _rank(manifest, rows)
    assert _decision(tied, "speed")["basis"] == "memory"
    assert _decision(tied, "speed")["winner"] == "packed"
    for row in rows:
        row["peak_bytes"] = 12 * GB
    tied = _rank(manifest, rows)
    assert _decision(tied)["basis"] == "retained_incumbent"
    assert _decision(tied)["winner"] == "native"
    rows[1]["wall_sec"], rows[3]["wall_sec"] = 9, 11
    uncertain = _rank(manifest, rows)
    assert uncertain["status"] == "UNRESOLVED"
    assert _decision(uncertain)["reasons"] == ["uncertain_speed"]
    assert _decision(uncertain, "speed")["winner"] is None
    rows[3]["wall_sec"] = 9
    assert _decision(_rank(manifest, rows), "speed")["winner"] == "packed"


def test_common_suites_throughput_and_independent_worst_peak():
    manifest, rows = _pair()
    extra = deepcopy(manifest["suites"][0])
    extra.update(suite_id="extra", backend_by_arm={"native": "stock", "packed": "mlx"})
    manifest["suites"].append(extra)
    for row in deepcopy(rows):
        _scores(row, [0.5] * 400)
        row.update(suite_id="extra", backend=extra["backend_by_arm"][row["config_label"]], wall_sec=2)
        rows.append(row)
    rows[-1]["peak_bytes"] = 19_020_000_000
    result = _rank(manifest, rows)
    assert result["comparisons"]["speed"]["values"]["native"] == [600 / 12] * 2
    assert result["comparisons"]["speed"]["values"]["packed"] == [600 / 13] * 2
    assert result["quality"]["knowledge"]["sources"] == 400
    assert result["fits"]["packed"]["minimum_bucket_gb"] == 24
    assert _decision(result)["reasons"] == ["uncertain_memory"]
    manifest["policy"]["bucket_percent"] = 78
    assert _rank(manifest, rows[::-1])["fits"]["packed"]["minimum_bucket_gb"] == 36


@pytest.mark.parametrize("key,value,reason", [
    ("approved", False, "policy_not_approved"), ("version", 2, "unsupported_policy_version"),
    ("blind", False, "screening_only"), ("profile", "interactive", "unsupported_profile"),
    ("min_repeats", 3, "insufficient_repeats"), ("min_repeats", 1, "invalid_min_repeats"),
    ("speed_tie_fraction", None, "invalid_tie_margins"), ("alpha", 0, "invalid_alpha"),
    ("max_throughput_loss", True, "invalid_max_throughput_loss"), ("slices", {}, "missing_slice_policy"),
])
def test_unapproved_stale_or_invalid_policy_preserves_screening_fit(key, value, reason):
    manifest, rows = _pair()
    manifest["policy"][key] = value
    result = _rank(manifest, rows)
    assert result["reasons"] == [reason]
    assert result["fits"]["packed"]["minimum_bucket_gb"] == 16
    assert all(d["winner"] is None for d in result["decisions"])


def test_missing_rival_invalid_peak_and_drift_cannot_qualify():
    manifest, rows = _pair()
    for issue, records in [("missing_record", rows[:-1]), ("invalid_peak_bytes", [*rows[:-1], dict(rows[-1], peak_bytes=None)]),
                           ("manifest_drift", [*rows[:-1], dict(rows[-1], config_hash="old")])]:
        result = _rank(manifest, records)
        assert issue in result["reasons"]
        assert all(d["winner"] is None for d in result["decisions"])
        assert result["fits"]["packed"]["minimum_bucket_gb"] == "UNKNOWN"
        assert result["fits"]["packed"]["over_budget_buckets_gb"] == [8]
    rows[2]["diagnostics"]["slice_ids"][0] = "other"
    assert _rank(manifest, rows)["reasons"] == ["mismatched_slice_ids"]


def test_no_eligible_or_unapproved_pair():
    manifest, rows = _pair()
    for row in rows:
        row["peak_bytes"] = 40 * GB
    result = _rank(manifest, rows)
    assert result["status"] == "UNRESOLVED"
    assert result["fits"]["native"]["minimum_bucket_gb"] == "NONE"
    assert result["reasons"] == ["no_eligible_candidate"]
    manifest.pop("policy")
    assert _rank(manifest, rows)["reasons"] == ["missing_policy"]


def test_capability_judgments_and_tighter_named_rules_are_independent():
    manifest, rows = _pair(slices=("knowledge", "tools"))
    manifest["policy"] = qwen4_policy(
        ["knowledge", "tools"], blind=True, speed_tie_fraction=0.01, memory_tie_bytes=10_000,
        overrides={"tools": {"max_loss": 0.005}}, max_throughput_loss=0.05,
    )
    result = _rank(manifest, rows)
    assert result["deployment_approved"] is False
    assert result["quality"]["knowledge"]["status"] == "PASS"
    assert result["quality"]["tools"]["status"] == "UNRESOLVED"
    assert result["quality"]["tools"]["reasons"] == ["uncertain_loss"]
    assert _decision(result)["workload_hash"] == manifest["workload_hash"]
    rows[-1]["diagnostics"]["critical_substitutions"] = {"tools": 1, "knowledge": 0}
    result = _rank(manifest, rows)
    assert result["quality"]["tools"]["status"] == "FAIL"
    assert result["quality"]["tools"]["reasons"] == ["packed:critical_substitutions"]
    assert result["quality"]["knowledge"]["status"] == "PASS"


@pytest.mark.parametrize("package", ["qwen4", "fast-qwen4", "fast_qwen4", "fast-qwen-4", "Qwen4-30B"])
def test_qwen4_thresholds_cannot_be_relaxed(package):
    manifest, rows = _pair()
    for row in [*manifest["suites"], *rows]:
        row["package"] = package
    manifest["policy"]["max_throughput_loss"] = 0.11
    assert _rank(manifest, rows)["reasons"] == ["exceeds_qwen4_limits"]
    manifest["policy"]["max_throughput_loss"] = 0.1
    manifest["policy"]["slices"]["knowledge"]["max_loss"] = 0.011
    assert _rank(manifest, rows)["reasons"] == ["exceeds_qwen4_limits"]


@pytest.mark.parametrize("elapsed", [5e-324, 10**310])
def test_unrepresentable_derived_throughput_invalidates_both_rankings(elapsed):
    manifest, rows = _pair()
    rows[0]["wall_sec"] = elapsed
    result = _rank(manifest, rows)
    assert "invalid_derived_throughput" in result["reasons"]
    assert all(d["winner"] is None for d in result["decisions"])


def test_unattributed_substitution_cannot_be_assigned_to_a_specific_capability():
    manifest, rows = _pair(slices=("knowledge", "tools"))
    rows[1]["diagnostics"]["critical_substitutions"] = 1
    report = _rank(manifest, rows)
    assert _decision(report)["excluded"]["packed"] == ["critical_substitutions:unattributed"]
    assert all(cap["status"] == "UNRESOLVED" for cap in report["quality"].values())


def test_frozen_policy_digest_required_in_manifest_and_every_row():
    manifest, rows = _pair()
    digest = policy_hash(manifest["policy"])
    for row in rows:
        row["policy_hash"] = digest
    assert _rank(manifest, rows, freeze=False)["reasons"] == ["missing_policy_hash"]
    manifest["policy_hash"] = digest
    assert _rank(manifest, rows, freeze=False)["status"] == "PASS"
    del rows[0]["policy_hash"]
    assert _rank(manifest, rows, freeze=False)["reasons"] == ["missing_policy_hash"]
    rows[0]["policy_hash"] = "stale"
    assert _rank(manifest, rows, freeze=False)["reasons"] == ["policy_drift"]
    rows[0]["policy_hash"] = digest
    manifest["policy"]["max_throughput_loss"] = 0.05
    result = _rank(manifest, rows, freeze=False)
    assert result["reasons"] == ["policy_drift"]
    assert all(d["winner"] is None for d in result["decisions"])


@pytest.mark.parametrize("key,value,reason", [
    ("min_correct_per_secc", 900, "unknown_policy_field"), ("alpha", 0.051, "invalid_alpha"),
])
def test_unknown_field_or_relaxed_confidence_cannot_rank(key, value, reason):
    manifest, rows = _pair()
    manifest["policy"][key] = value
    assert _rank(manifest, rows)["reasons"] == [reason]


def test_invalid_bucket_percent_never_supplies_default_fit():
    manifest, rows = _pair()
    manifest["policy"]["bucket_percent"] = 81
    result = _rank(manifest, rows)
    assert result["reasons"] == ["invalid_bucket_percent"]
    assert all(d["cap_bytes"] is None for d in result["decisions"])
    assert all(fit["minimum_bucket_gb"] == "UNKNOWN" for fit in result["fits"].values())
    assert all(fit["over_budget_buckets_gb"] == [] for fit in result["fits"].values())


def test_complete_arm_fit_survives_missing_rival():
    manifest, rows = _pair()
    result = _rank(manifest, rows[::2])
    assert result["arms"] == manifest["arms"]
    assert result["fits"]["native"]["config_hash"] == "original"
    assert result["fits"]["native"]["minimum_bucket_gb"] == 24
    assert result["fits"]["packed"]["minimum_bucket_gb"] == "UNKNOWN"
    assert all(d["winner"] is None for d in result["decisions"])


def test_unequal_source_sizes_cannot_hide_item_weighted_uncertainty():
    manifest, rows = _pair(n=1000)
    for row in [*manifest["suites"], *rows]:
        row["source_ids"][:500] = ["common"] * 500
    _scores(rows[1], [0.98] * 500 + [1] * 500)
    result = _rank(manifest, rows)
    quality = result["quality"]["knowledge"]
    assert quality["sources"] == 501
    assert quality["effective_sources"] == 2
    assert quality["loss_upper"] > 0.01
    assert quality["status"] == "UNRESOLVED"
    assert all(d["winner"] is None for d in result["decisions"])


def test_inclusive_throughput_and_tie_thresholds_use_exact_ratios():
    manifest, rows = _pair()
    for row in rows:
        row["wall_sec"] = 10.8 if row["config_label"] == "native" else 12
    result = _rank(manifest, rows)
    assert _decision(result)["winner"] == "packed"
    assert result["comparisons"]["speed"]["paired_gain_range"] == [-0.1, -0.1]
    for row in rows:
        row["wall_sec"] = 23.331 if row["config_label"] == "native" else 23.1
    result = _rank(manifest, rows)
    assert result["comparisons"]["speed"]["result"] == "tie"
    assert _decision(result, "speed")["basis"] == "memory"


@pytest.mark.parametrize("invalid", [{}, {"wall_sec": 0}, {"swap_delta_mib": 1}])
def test_policy_drift_does_not_relabel_previous_fit(invalid):
    manifest, rows = _pair()
    for row in rows:
        row.update(invalid)
        row["peak_bytes"] = 38 * GB
        row["policy_hash"] = policy_hash(manifest["policy"])
    manifest["policy_hash"] = rows[0]["policy_hash"]
    manifest["policy"]["bucket_percent"] = 78
    report = _rank(manifest, rows, freeze=False)
    assert "policy_drift" in report["reasons"]
    for fit in report["fits"].values():
        assert fit["minimum_bucket_gb"] == "UNKNOWN"
        assert fit["over_budget_buckets_gb"] == []
