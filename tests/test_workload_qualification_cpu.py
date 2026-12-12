"""Synthetic baselines exercise the release criteria without loading any model."""

from copy import deepcopy

import pytest

from scripts.bench_lib import workload_qualification as q


def _report(*, ratio=1.2, metric="throughput", cycles=3, n=36):
    rows = []
    for arm in ("baseline", "candidate"):
        children = []
        for i in range(cycles * 2):
            candidate = arm == "candidate"
            seconds = 60.0 / (ratio if candidate else 1.0)
            children.append(
                {
                    "cycle": i // 2 + 1,
                    "repeat": 1 + i % 2,
                    "arm": arm,
                    "wall_sec": seconds,
                    "status": "ok",
                    "gate_verdict": "PASS",
                    "objective_score_e2e": 1.0,
                    "effective_outcome_per_sec": n / seconds,
                    "n_items": n,
                    "n_valid": n,
                    "per_item_valid": [True] * n,
                    "per_item_effective_scores": [1.0] * n,
                    "memory_4bucket_gb": {"combined_with_model_mapped_gb": 12},
                    "diagnostics": {
                        "device_guard_tripped": False,
                        "phase": "warm",
                        "batch_size": 1,
                        "request_count": n,
                        "wired": {"samples": 3, "unavailable": 0, "peak_fraction": 0.33, "swap_delta_mib": 0.0},
                        "item_ids": [str(j) for j in range(n)],
                        "first_useful_seconds": [0.7 if candidate else 1.0] * n,
                    },
                }
            )
        rows.append({"arm": arm, "child_records": children})
    return {
        "environment": {"mem_gb": 24, "chip": "Apple M4 Pro"},
        "expected_manifest": {
            "qualification": {"metric": metric, "held_out": True, "max_cycles": 3, "phase": "warm"}
        },
        "results": rows,
        "lock_telemetry": {"swap_delta_mib": 0.0},
    }


def test_complete_run_and_identical_baseline():
    out = q.assess_slice(_report())
    assert out["verdict"] == "PASS"
    assert out["checks"]["throughput"]["ci95"] == pytest.approx([1.2, 1.2])
    assert q.assess_slice(_report(ratio=1.0), calibration=True)["verdict"] == "PASS"
    assert q.assess_slice(_report(ratio=1.03), calibration=True)["verdict"] == "UNRESOLVED"
    slow = q.assess_slice(_report(metric="control", ratio=0.96))
    assert slow["verdict"] == "UNRESOLVED" and slow["confirm"] == ["throughput"]


def test_interactive_needs_tail_and_independent_runs():
    assert q.assess_slice(_report(metric="interactive"))["verdict"] == "PASS"
    for report in (_report(n=30, metric="interactive"), _report(cycles=2), _report(n=29)):
        assert q.assess_slice(report)["verdict"] == "UNRESOLVED"
    tail = _report(metric="interactive")
    for leg in tail["results"][1]["child_records"]:
        leg["diagnostics"]["first_useful_seconds"][-3:] = [1.4] * 3
    assert q.assess_slice(tail)["confirm"] == ["p95_first_useful"]
    del tail["results"][0]["child_records"][0]["diagnostics"]["first_useful_seconds"]
    assert q.assess_slice(tail)["verdict"] == "UNVERIFIED"


def test_noisy_spread_and_failed_child_are_not_averaged_away():
    report = _report(metric="control", ratio=1.04)
    change = report["results"][0]["child_records"][1]
    change["wall_sec"] *= 1.042
    assert q.assess_slice(report)["verdict"] == "UNRESOLVED"
    change["gate_verdict"] = "FAIL"
    assert q.assess_slice(report)["verdict"] == "FAIL"
    change["repeat"] = 1
    with pytest.raises(ValueError, match="incomplete ABBA"):
        q.assess_slice(report)


def test_memory_and_missing_measurements():
    report = _report()
    child = report["results"][1]["child_records"][0]
    child["memory_4bucket_gb"]["combined_with_model_mapped_gb"] = 24 * 0.79
    assert q.assess_slice(report)["verdict"] == "FAIL"
    child["memory_4bucket_gb"] = {}
    assert q.assess_slice(report)["verdict"] == "UNVERIFIED"
    for field, value in (("wired", {"samples": 3, "peak_fraction": 0.79}), ("device_guard_tripped", True)):
        probe = deepcopy(report)
        probe["results"][1]["child_records"][0]["diagnostics"][field] = value
        assert q.assess_slice(probe)["verdict"] == "FAIL"
    report["lock_telemetry"]["swap_delta_mib"] = 0.1
    assert q.assess_slice(report)["verdict"] == "FAIL"


def test_wired_monitor_preserves_unavailable(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(q, "sample_host_memory", lambda: SimpleNamespace(wired_bytes=None, host_mem_bytes=24))
    with q.monitor_wired() as data:
        pass
    assert data["peak_fraction"] is None and data["unavailable"] >= 2


def test_exactness_counts_sources_once_and_stops_on_first_difference():
    seq = [42] * 15_000
    doc = {"case": "p1", "document_id": "one", "off": seq, "on": seq}
    assert q.greedy_parity([doc, doc], scenario="layout-conversion")["verdict"] == "UNRESOLVED"
    other = dict(doc, document_id="two", case="p2")
    assert q.greedy_parity([doc, other], scenario="layout-conversion")["verdict"] == "PASS"

    def mismatched():
        yield dict(doc, on=seq[:90] + [86], off_top2={"90": [0.9, 0.8]}, on_top2={"90": [0.8, 0.9]})
        raise AssertionError("must stop on first difference")

    failed = q.greedy_parity(mismatched(), scenario="verbatim-transcription")
    assert failed["verdict"] == "FAIL" and failed["token_index"] == 90
    assert failed["off_top2"] == [0.9, 0.8] and failed["actual"] == 86


def test_interactive_tail_is_pooled_and_counted_by_request():
    baseline = [[1.0] * 40] * 6
    candidate = [[1.0] * 40] * 5 + [[1.0] * 37 + [2.0] * 3]
    assert q._interval(baseline, candidate, pooled_tail=True)["ratio"] == 1.0
    trial = _report(metric="interactive")
    leg = trial["results"][1]["child_records"][0]
    leg["diagnostics"]["request_count"] = 12
    assert q.assess_slice(trial)["verdict"] == "UNVERIFIED"
    leg["diagnostics"]["batch_size"] = 3
    assert q.assess_slice(trial)["verdict"] == "FAIL"
    leg["diagnostics"]["phase"] = "cold"
    assert "warmup" in str(q.assess_slice(trial)["failures"])


def test_phase_and_per_request_evidence_are_required():
    trial = _report()
    del trial["results"][1]["child_records"][0]["diagnostics"]["request_count"]
    assert q.assess_slice(trial)["verdict"] == "UNVERIFIED"
    del trial["expected_manifest"]["qualification"]["phase"]
    with pytest.raises(ValueError, match="freeze"):
        q.assess_slice(trial)


def _receipt(timestamp, ratio, scenario="question-answering"):
    from scripts.bench_lib.workloads import ID_FIELDS

    run = _report(ratio=ratio)
    run.update(
        timestamp_epoch=timestamp,
        dataset_lock_sha256="frozen",
        comparisons=[{"abba_order": list("ABBA" * 3), "verdict": "PASS"}],
        workload_flags=["--mode gpu", "--mode gpu" if timestamp == 1 else "--mode ane"],
    )
    run["lock_telemetry"]["finalized"] = True
    manifest = run["expected_manifest"]
    manifest["qualification"].update(
        baseline_flags="--mode gpu", candidate_flags="--mode ane", lossless_drafting=False
    )
    manifest["expected"] = []
    for parent in run["results"]:
        parent["gate_verdict"] = "PASS"
        for leg in parent["child_records"]:
            leg["diagnostics"]["model_checkpoint"] = "demo"
            leg["diagnostics"]["effective_options"] = {
                "mode": "gpu" if timestamp == 1 or leg["arm"] == "baseline" else "ane",
            }
            leg.update(
                scenario=scenario,
                subtask="quote",
                model="demo",
                interface="_worker",
                route="quote",
                chip="Apple M4 Pro",
                option_pair="modes",
            )
            for case in leg["diagnostics"]["item_ids"]:
                info = {k: leg[k] for k in ID_FIELDS if k != "case"}
                manifest["expected"].append(dict(info, case=case))
    return run


@pytest.mark.parametrize("phase", ["trial", "confirmation"])
def test_qualification_blocks_shared_regressions_against_calibration(phase):
    aa, ab, again = _receipt(1, 1.0), _receipt(2, 1.2), _receipt(3, 1.2)
    run = ab if phase == "trial" else again
    for parent in run["results"]:
        for leg in parent["child_records"]:
            leg["per_item_effective_scores"] = [0.5] * leg["n_items"]
            leg["objective_score_e2e"] = 0.5
            leg["effective_outcome_per_sec"] *= 0.5
    out = q.qualify(aa["expected_manifest"], aa, ab, confirmation=again)
    assert out["verdict"] == "FAIL"
    assert f"{phase} lost calibrated case '0'" in out["failures"]


def test_qualification_keeps_order_and_aggregate_evidence():
    aa, ab = _receipt(1, 1.0), _receipt(2, 1.2)
    manifest = aa["expected_manifest"]
    ab["comparisons"][0]["abba_order"] = list("AABB" * 3)
    assert q.qualify(manifest, aa, ab)["verdict"] == "FAIL"
    del ab["comparisons"][0]["abba_order"]
    assert q.qualify(manifest, aa, ab)["verdict"] == "UNVERIFIED"
    ab = _receipt(2, 1.2)
    ab["results"][1]["gate_verdict"] = "FAIL"
    assert q.qualify(manifest, aa, ab)["verdict"] == "FAIL"
    ab["results"][1]["gate_reasons"] = ["Gate3(EOT) ratio below required"]
    assert q.qualify(manifest, aa, ab)["verdict"] == "UNRESOLVED"
    ab["comparisons"][0]["verdict"] = "FAIL"
    assert q.qualify(manifest, aa, ab)["verdict"] == "FAIL"


def test_qualification_applies_the_frozen_timing_floors_and_preserves_generic_evidence():
    aa, ab = _receipt(1, 0.995), _receipt(2, 0.99)
    for run in (aa, ab):
        run["expected_manifest"]["qualification"]["metric"] = "control"
        left, right = (p["child_records"][0] for p in run["results"])
        gate = q.evaluate_promotion_gates(left, right, host_mem_gb=24, min_eot_ratio=1.0)
        assert gate.verdict == "FAIL" and gate.reasons[0].startswith("Gate3(EOT)")
        run["comparisons"][0].update(gate.to_dict())
        run["results"][1].update(gate_verdict=gate.verdict, gate_reasons=list(gate.reasons))
    out = q.qualify(aa["expected_manifest"], aa, ab)
    assert out["verdict"] == "PASS"
    assert out["trial"]["benchmark_timing_reasons"] == list(gate.reasons)
    ab["comparisons"][0]["gate2_memory_pass"] = False
    assert q.qualify(aa["expected_manifest"], aa, ab)["verdict"] == "FAIL"
    ab = _receipt(2, 1.0)
    ab["expected_manifest"]["qualification"]["metric"] = "control"
    ab["comparisons"][0].update(verdict="UNRESOLVED", quality_status="UNRESOLVED", gate1_quality_pass=False)
    assert q.qualify(aa["expected_manifest"], aa, ab)["verdict"] == "UNRESOLVED"


def test_gate_checks_calibration_before_qualification_and_confirmation():
    aa, trial, again = _receipt(1, 1.0), _receipt(2, 1.2), _receipt(3, 1.2)
    manifest = aa["expected_manifest"]
    assert q.qualify(manifest, aa, trial)["verdict"] == "PASS"
    assert q.qualify(manifest, _receipt(1, 0.9), trial)["verdict"] == "UNRESOLVED"
    stale = _receipt(1, 1.0)
    with pytest.raises(ValueError, match="ordered"):
        q.qualify(manifest, aa, stale)
    slow = _receipt(2, 0.9)
    assert q.qualify(manifest, aa, slow, confirmation=again)["verdict"] == "UNRESOLVED"
    assert q.qualify(manifest, aa, slow, confirmation=_receipt(3, 0.95))["verdict"] == "FAIL"
    trial["results"][1]["child_records"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        q.qualify(manifest, aa, trial)


def test_missing_deterministic_or_token_evidence_cannot_promote():
    for scenario in ("template-completion", "comparison-reconciliation", "calculation-reasoning"):
        aa, ab = _receipt(1, 1.0, scenario), _receipt(2, 1.2, scenario)
        assert q.qualify(aa["expected_manifest"], aa, ab)["verdict"] == "UNVERIFIED"
    aa, ab = _receipt(1, 1.0), _receipt(2, 1.2)
    for run in (aa, ab):
        run["expected_manifest"]["qualification"]["lossless_drafting"] = True
    assert q.qualify(aa["expected_manifest"], aa, ab)["verdict"] == "UNVERIFIED"


def test_qualify_cli_requires_exact_calibration_and_trial(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    aa, trial = _receipt(1, 1.0), _receipt(2, 1.2)
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_outcomes.py"
    cmd = [sys.executable, str(script), "qualify"]
    for name, payload in (("expected-manifest", aa["expected_manifest"]), ("calibration", aa), ("trial", trial)):
        path = tmp_path / name
        path.write_text(json.dumps(payload))
        cmd.extend(["--" + name, str(path)])
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["verdict"] == "PASS"
    trial["workload_flags"] = aa["workload_flags"]
    (tmp_path / "trial").write_text(json.dumps(trial))
    refused = subprocess.run(cmd, capture_output=True, text=True)
    assert refused.returncode != 0 and json.loads(refused.stdout)["verdict"] == "FAIL"


def test_deterministic_comparison_needs_actual_scores_and_matching_task():
    scenario = "template-completion"
    aa, trial = _receipt(1, 1.0, scenario), _receipt(2, 1.2, scenario)
    manifest = aa["expected_manifest"]
    reference = deepcopy(manifest)
    for row in reference["expected"]:
        if row["arm"] == "baseline":
            row["route"] = "direct-rendering"
    det = {
        "expected_manifest": reference,
        "dataset_lock_sha256": "frozen",
        "observed": [
            dict(row, status="ok", gate_verdict="PASS", valid=True, score=1, wall_sec=0.01)
            for row in reference["expected"]
        ],
    }
    assert q.qualify(manifest, aa, trial, deterministic=det)["verdict"] == "PASS"
    candidate = det["observed"][-1]
    candidate["score"] = 0
    assert q.qualify(manifest, aa, trial, deterministic=det)["verdict"] == "FAIL"
    for item in det["observed"]:
        item.update(valid=False, score=0)
    assert q.qualify(manifest, aa, trial, deterministic=det)["verdict"] == "FAIL"
    del candidate["score"]
    with pytest.raises(ValueError, match="scored"):
        q.qualify(manifest, aa, trial, deterministic=det)


def test_trimmed_prefix_is_invalid_even_with_legacy_stop_reason():
    from scripts import benchmark_outcomes as bo

    result = bo._build_record(
        package="fast-ocr",
        category=5,
        config_label="demo",
        benchmark="page",
        valid_flags=[True, True],
        item_scores=[1.0, 1.0],
        wall_sec=2.0,
        diagnostics={"per_item_complete": [True, False], "per_item_finish_reason": ["stop", "stop"]},
        memory_4bucket_gb={"combined_with_model_mapped_gb": 1.0},
        sub_benchmarks={},
        host_mem_gb=24.0,
    )
    assert result["per_item_valid"] == [True, False]
    assert result["per_item_effective_scores"] == [1.0, 0.0]


def test_qualification_rechecks_each_observation_and_does_not_trust_parent():
    for condition in ("failed", "partial", "invalid", "swap"):
        aa, ab = _receipt(1, 1.0), _receipt(2, 1.2)
        for parent in ab["results"]:
            leg = parent["child_records"][0]
            if condition == "failed":
                leg["verdict"] = "FAIL"
            elif condition == "partial":
                leg["diagnostics"]["per_item_complete"] = [False] * leg["n_items"]
            elif condition == "invalid":
                leg["per_item_valid"][0] = False
                leg["per_item_effective_scores"][0] = 0.0
                leg["n_valid"] -= 1
                leg["objective_score_e2e"] = leg["n_valid"] / leg["n_items"]
            else:
                leg["diagnostics"]["wired"]["swap_delta_mib"] = None
        verdict = q.qualify(aa["expected_manifest"], aa, ab)["verdict"]
        assert verdict == ("UNVERIFIED" if condition == "swap" else "FAIL")


def test_qualification_calibrates_first_output_and_refuses_unapplied_treatment():
    aa, ab = _receipt(1, 1.0), _receipt(2, 1.0)
    for report in (aa, ab):
        report["expected_manifest"]["qualification"]["metric"] = "interactive"
    assert q.qualify(aa["expected_manifest"], aa, ab)["verdict"] == "UNRESOLVED"
    for leg in aa["results"][1]["child_records"]:
        leg["diagnostics"]["first_useful_seconds"] = [1.0] * leg["n_items"]
    assert q.qualify(aa["expected_manifest"], aa, ab)["verdict"] == "PASS"
    for report in (aa, ab):
        report["expected_manifest"]["qualification"]["candidate_flags"] = "--mode=gpu"
    with pytest.raises(ValueError, match="differ"):
        q.qualify(aa["expected_manifest"], aa, ab)
    for report in (aa, ab):
        report["expected_manifest"]["qualification"].update(
            baseline_flags="--speculative off", candidate_flags="--speculative self"
        )
        report["workload_flags"] = [
            "--speculative off",
            "--speculative off" if report is aa else "--speculative self",
        ]
        for parent in report["results"]:
            for leg in parent["child_records"]:
                n = leg["n_items"]
                leg["diagnostics"].update(
                    per_item_speculative_mode=["off"] * n,
                    per_item_drafted_tokens=[0] * n,
                    per_item_backend=["vision"] * n,
                )
    assert q.qualify(aa["expected_manifest"], aa, ab)["verdict"] == "UNVERIFIED"


def test_absent_swap_never_counts_as_a_zero_measurement(monkeypatch):
    from fast_shared import bench

    monkeypatch.setattr(bench.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **kw: "unknown")
    assert bench.sample_host_swap_used_mib() is None
    assert bench.read_host_swap_used_mib() == 0.0
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **kw: "used = 0.00M")
    assert bench.sample_host_swap_used_mib() == 0.0


@pytest.mark.parametrize("peak", ["peak_combined_with_model_mapped_gb", "peak_footprint_gb", "phys_footprint"])
def test_peak_limit_stops_before_another_leg_even_after_memory_is_released(peak):
    row = _report()["results"][0]["child_records"][0]
    memory = row["memory_4bucket_gb"]
    for fraction, stop in ((0.78, False), (0.79, True)):
        value = 24.0 * fraction
        memory[peak] = {"peak_footprint_gb": value} if peak == "phys_footprint" else value
        assert q.hard_failure([row], {}, 24.0, {}) is stop


def test_hard_failure_stops_before_another_leg():
    row = _report()["results"][0]["child_records"][0]
    assert not q.hard_failure([row], {}, 24.0, {})
    assert q.hard_failure([row], {"swap_delta_mib": 0.1}, 24.0, {})
    assert q.hard_failure([row], {"peak_fraction": 0.79}, 24.0, {})
    assert q.hard_failure([row], {}, 14.0, {})
    row["per_item_valid"][0] = False
    assert q.hard_failure([row], {}, 24.0, {})


def test_qualification_needs_real_checkpoint_and_resolved_mode():
    aa, ab = _receipt(1, 1.0), _receipt(2, 1.2)
    manifest = aa["expected_manifest"]
    diag = ab["results"][1]["child_records"][0]["diagnostics"]
    diag["model_checkpoint"] = "different"
    with pytest.raises(ValueError, match="checkpoint"):
        q.qualify(manifest, aa, ab)
    del diag["model_checkpoint"]
    assert q.qualify(manifest, aa, ab)["verdict"] == "UNVERIFIED"
    diag["model_checkpoint"] = "demo"
    for run in (aa, ab):
        run["expected_manifest"]["qualification"]["candidate_flags"] = "--mode auto"
    ab["workload_flags"][1] = "--mode auto"
    for unresolved in (None, "auto", " ", "unknown"):
        diag["effective_options"]["mode"] = unresolved
        assert q.qualify(manifest, aa, ab)["verdict"] == "UNVERIFIED"
    diag["effective_options"]["mode"] = "ane"
    assert q.qualify(manifest, aa, ab)["verdict"] == "PASS"
