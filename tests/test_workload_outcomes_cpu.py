"""CPU controls for outcome scoring, complete schedules and evidence before repair."""

from importlib.resources import files
import json
from pathlib import Path
import subprocess
import sys

import pytest

from fast_decision_models.genrm import GenRMScorer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_outcomes as bo  # noqa: E402
from bench_lib.workloads import (  # noqa: E402
    ARMS,
    ID_FIELDS,
    REQUIRED_BASELINES,
    coverage_errors,
    deterministic_baseline,
    score_control,
    validate_manifest,
)

FIXTURES = Path(__file__).parent / "fixtures" / "workloads"
DATA = json.loads((FIXTURES / "controls.json").read_text())
INVOICE = DATA["invoice"]
CASES = DATA["cases"]


def test_all_scenarios_have_both_controls():
    catalog = json.loads(files("fast_shared").joinpath("workload_scenarios.json").read_text())
    assert len(catalog) == 15
    assert set(catalog) == {case["scenario"] for case in CASES}
    assert len({(c["scenario"], c["subtask"]) for c in CASES}) == len(CASES)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["scenario"] + "-" + c["subtask"])
def test_control(case):
    assert score_control(case, case["good"], INVOICE)["verdict"] == "PASS"
    bad = score_control(case, case["bad"], INVOICE)
    assert bad["verdict"] == "FAIL"
    if case["subtask"] == "conflicts":
        for changed in ({"email": None}, {"ship_to": ""}, {"po": None}):
            assert score_control(case, {**case["good"], **changed}, INVOICE)["verdict"] == "FAIL"
    if case["scenario"] == "structured-extraction" and case["subtask"] == "invoice":
        assert bad["checks"] == {"schema": True, "values": False}
        missing = case["good"].copy()
        del missing["ship_to"]
        assert score_control(case, missing, INVOICE)["verdict"] == "FAIL"
        for changed in ({"po": None}, {"id": "7"}, {"date": "2026-05-12"}, {"ship_to": ""}):
            assert score_control(case, {**case["good"], **changed}, INVOICE)["verdict"] == "FAIL"
    if case["scenario"] in REQUIRED_BASELINES:
        assert deterministic_baseline(case, INVOICE) == case["good"]


def test_baselines_use_inputs_and_code_is_inert():
    by_name = {case["scenario"]: case for case in CASES}
    render = by_name["template-completion"]
    assert "0023" in deterministic_baseline(render, {**INVOICE, "id": "0023"})
    with pytest.raises(KeyError, match="vendor"):
        deterministic_baseline(render, {"id": "x"})
    compare = by_name["comparison-reconciliation"]
    assert deterministic_baseline({**compare, "right": []}, INVOICE)["totals"] == [55, 0]
    calc = by_name["calculation-reasoning"]
    assert deterministic_baseline(calc, {**INVOICE, "credit": 200})["balance"] == 650
    code = {"scenario": "code-queries-tool-calls", "subtask": "code"}
    assert score_control(code, "raise RuntimeError()", INVOICE)["verdict"] == "UNVERIFIED"


def _row(arm, *, benchmark="quote", ids=("a", "b"), wall=2.0, fail=False, valid_flags=None):
    row = bo._build_record(
        package="fast-gemma4",
        category=3,
        config_label=arm,
        benchmark=benchmark,
        valid_flags=valid_flags if valid_flags is not None else [True] * len(ids),
        item_scores=[1.0] * len(ids),
        wall_sec=wall,
        diagnostics={"item_ids": list(ids), "latency": [0.25] * len(ids)},
        memory_4bucket_gb={"combined_with_model_mapped_gb": 1.0},
        sub_benchmarks={},
        host_mem_gb=48,
    )
    if fail:
        row.update(gate_verdict="FAIL", gate_reasons=["wrong answer"])
    return row


def _plan(repeats=1, ids=("a", "b")):
    return {
        "expected": [
            {
                "scenario": "question-answering",
                "subtask": "quote",
                "model": "fast-gemma4",
                "interface": "_worker",
                "route": "quote",
                "chip": "Test",
                "option_pair": "source",
                "arm": arm,
                "case": case_id,
                "cycle": i // 2 + 1,
                "repeat": i % 2 + 1,
            }
            for arm in ARMS
            for i in range(repeats)
            for case_id in ids
        ],
        "ineligible": [{"route": "vision", "reason": "text-only worker"}],
    }


def _write(path, doc):
    path.write_text(json.dumps(doc))
    return str(path)


@pytest.mark.parametrize("field", ID_FIELDS)
def test_every_dimension_is_required(field):
    expected = _plan()["expected"]
    observed = [dict(row, status="ok", gate_verdict="PASS") for row in expected]
    assert not coverage_errors(expected, observed)
    observed[0][field] = 9 if field in ("cycle", "repeat") else "wrong"
    errors = coverage_errors(expected, observed)
    assert any("missing" in error and field in error for error in errors)
    assert any("extra" in error or "invalid" in error for error in errors)


def test_manifest_validation():
    plan = _plan()
    validate_manifest(plan)
    with pytest.raises(ValueError, match="overlaps"):
        validate_manifest({**plan, "ineligible": [{"route": "quote", "reason": "late omission"}]})
    with pytest.raises(ValueError, match="reason"):
        validate_manifest({**plan, "ineligible": [{"route": "vision"}]})
    with pytest.raises(ValueError, match="unmatched"):
        validate_manifest({"expected": plan["expected"][:-1]})
    with pytest.raises(ValueError, match="duplicate"):
        validate_manifest({"expected": plan["expected"] * 2})


def _compare(tmp_path, baseline, candidate, *args):
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "benchmark_outcomes.py"),
            "compare",
            _write(tmp_path / "base.json", baseline),
            _write(tmp_path / "candidate.json", candidate),
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode in (0, 1), proc.stderr
    result = json.loads(proc.stdout)
    assert (result["verdict"] == "PASS") == (proc.returncode == 0)
    return result


def test_real_compare_keeps_surviving_pair_from_hiding_omissions(tmp_path):
    left = {"results": [_row("base"), _row("base", benchmark="skipped-case")]}
    right = {"results": [_row("cand", benchmark="skipped-case"), _row("cand")]}
    assert _compare(tmp_path, left, right)["verdict"] == "PASS"
    right["results"][0]["status"] = "skipped"
    right["results"].append(_row("cand", benchmark="missing-baseline-control"))
    result = _compare(tmp_path, left, right)
    assert result["verdict"] == "FAIL"
    assert "skipped-case" in str(result) and "missing-baseline-control" in str(result)
    assert "missing candidate" in str(_compare(tmp_path, right, left))
    duplicate = {"results": [left["results"][0]] * 2}
    assert "duplicate" in str(_compare(tmp_path, duplicate, duplicate))


def test_compare_symmetric_omission_and_extras(tmp_path):
    plan = _plan(ids=("a", "b", "missing-both"))

    def doc(arm):
        ids = ("a", "b", "extra")
        first = next(row for row in plan["expected"] if row["arm"] == arm)
        metadata = {k: v for k, v in first.items() if k != "case"}
        return {"results": [{**_row(arm, ids=ids), **metadata}]}

    base, cand = map(doc, ARMS)
    arg = _write(tmp_path / "expected.json", plan)
    result = _compare(tmp_path, base, cand, "--expected-manifest", arg)
    assert result["verdict"] == "FAIL"
    for arm in ARMS:
        assert any("missing-both" in msg and arm in msg for msg in result["coverage_errors"])
        assert any("case='extra'" in msg and arm in msg for msg in result["coverage_errors"])
    assert "requires a frozen" in str(_compare(tmp_path, base, cand))


@pytest.mark.parametrize("reverse", [True, False])
def test_failed_repeat_survives_aggregation_and_saved_compare(tmp_path, reverse):
    raw = [_row("base", wall=2), _row("base", wall=4, fail=True)]
    if reverse:
        raw.reverse()
    (summary,) = bo._aggregate_abba_records([[r] for r in raw])
    assert summary["gate_verdict"] == "FAIL"
    assert summary["wall_sec"] == 3
    for original, child in zip(raw, summary["child_records"], strict=True):
        assert all(child[k] == v for k, v in original.items())
    assert "wrong answer" in str(summary["gate_reasons"])
    # Even a stale archive whose summary was overwritten cannot hide a child.
    summary.update(gate_verdict="PASS", gate_reasons=[])
    assert "wrong answer" in str(_compare(tmp_path, {"results": [summary]}, {"results": [summary]}))


@pytest.fixture
def harness(monkeypatch, tmp_path):
    monkeypatch.setattr(bo, "_hw_lock", bo._null_ctx)
    monkeypatch.setattr(bo, "collect_env_telemetry", lambda: {"brand": "Test", "mem_gb": 48})
    monkeypatch.setattr(bo, "check_system_quiescence", lambda: [])

    def run(plan, worker, *args):
        monkeypatch.setattr(bo, "_spawn_isolated_worker", worker)
        receipt = tmp_path / "out.json"
        code = bo.main(
            [
                "run",
                "--packages",
                "fast-gemma4",
                "--cooldown-sec",
                "0",
                "--workload-scenario",
                "question-answering",
                "--workload-subtask",
                "quote",
                "--option-pair",
                "source",
                "--expected-manifest",
                _write(tmp_path / "plan.json", plan),
                "--json-out",
                str(receipt),
                *args,
            ]
        )
        return code, json.loads(receipt.read_text())

    return run


def test_run_then_compare_embedded_manifest(harness, tmp_path):
    def worker(**kw):
        return [_row(kw["label"])]

    docs = []
    for arm in ARMS:
        code, doc = harness(_plan(), worker, "--arm", arm)
        assert code == 0 and doc["expected_manifest"] == _plan()
        docs.append(doc)
    assert _compare(tmp_path, *docs)["verdict"] == "PASS"
    for doc in docs:
        doc["results"][0]["diagnostics"]["item_ids"][0] = "c"
    assert _compare(tmp_path, *docs)["verdict"] == "FAIL"


def test_abba_complete_multiple_cycles_and_preaggregation_omission(harness, monkeypatch):
    def worker(**kw):
        return [_row(kw["label"])]

    args = ["--abba-compare", "base:", "cand:", "--abba-rounds", "4"]
    code, report = harness(_plan(4), worker, *args)
    assert code == 0 and report["comparisons"][0]["verdict"] == "PASS"
    for row in report["results"]:
        assert [(r["cycle"], r["repeat"]) for r in row["child_records"]] == [(1, 1), (1, 2), (2, 1), (2, 2)]
    monkeypatch.setattr(
        bo, "_aggregate_abba_records", lambda *_: pytest.fail("aggregated incomplete observations")
    )
    code, report = harness(_plan(4, ("a", "b", "missing-both")), worker, *args)
    assert code == 1 and len(report["coverage_errors"]) == 8
    assert all("missing-both" in msg for msg in report["coverage_errors"])


@pytest.mark.parametrize("failure_at,stop_after", [(2, 2), (3, 4)])
def test_stop_as_soon_as_a_paired_case_regresses(harness, failure_at, stop_after):
    calls = []

    def worker(**kw):
        calls.append(kw["label"])
        row = _row(kw["label"])
        if len(calls) == failure_at:
            row["per_item_effective_scores"][1] = 0.9
        return [row]

    code, report = harness(_plan(4), worker, "--abba-compare", "base:", "cand:", "--abba-rounds", "4")
    assert code == 1 and len(calls) == stop_after
    assert any("lost a passing case 'b'" in err for err in report["coverage_errors"])


@pytest.mark.parametrize("mistake", ["skipped", "failed", "duplicate", "failed-verdict", "extra", "missing"])
def test_abba_failure_cannot_be_overwritten(harness, mistake):
    calls = 0

    def worker(**kw):
        nonlocal calls
        calls += 1
        row = _row(kw["label"])
        if calls == 2:
            if mistake in ("skipped", "failed"):
                row["status"] = mistake
            elif mistake == "duplicate":
                return [row, row]
            elif mistake == "failed-verdict":
                return [_row(kw["label"], fail=True)]
            elif mistake == "extra":
                return [row, _row(kw["label"], benchmark="unplanned")]
            else:
                return []
        return [row]

    code, report = harness(_plan(2), worker, "--abba-compare", "base:", "cand:", "--advisory-gates")
    assert code == 1 and report["comparisons"][0]["verdict"] == "FAIL"
    assert "candidate" in str(report["coverage_errors"])
    if mistake == "failed-verdict":
        assert "wrong answer" in str(report["results"])


def test_ocr_manifest_matches_pinned_pages_and_rejects_duplicate_ids():
    plan = json.loads((FIXTURES / "manifest.json").read_text())
    validate_manifest(plan)
    pages = json.loads((ROOT / "configs" / "ocr_hard_slice_v2.json").read_text())["pages"][:2]
    items = [{"id": p["id"].split("::", 1)[1]} for p in pages]
    diag = bo._summarize_cat5_rates([], items=items, wall_sec=1, default_family="test")
    assert diag["item_ids"] == [r["case"] for r in plan["expected"] if r["arm"] == "baseline"]
    observed = [dict(r, status="ok", gate_verdict="PASS") for r in plan["expected"]]
    observed[-1] = observed[-2]
    errors = coverage_errors(plan["expected"], observed)
    assert "duplicate" in str(errors) and "missing" in str(errors)


def test_optional_package_skip_is_harmless_only_in_standalone_runs(harness, monkeypatch, tmp_path):
    row = dict(package="fast-gemma4", category=3, config_label="default",
               status="skipped", gate_verdict="SKIP", error="optional runtime missing")
    response = dict(status="skipped", returncode=bo.EXIT_SKIP, timed_out=False, payload={"records": [row]})
    monkeypatch.setattr(bo, "run_isolated_json_worker", lambda *a, **kw: response)
    receipt = tmp_path / "single.json"
    args = ["run", "--packages", "fast-gemma4", "--cooldown-sec", "0", "--json-out", str(receipt)]
    assert bo.main(args) == 0
    report = json.loads(receipt.read_text())
    (skipped,) = report["results"]
    assert skipped["status"] == "skipped" and skipped["gate_verdict"] == "SKIP"
    assert bo._record_errors([skipped])  # Paired runs require every observation.
    response["payload"]["records"] = [_row("base")]
    assert bo.main([*args, "--advisory-gates"]) == 1  # An inconsistent exit is a failure.


def test_failed_worker_with_payload_is_not_success(monkeypatch):
    args = bo.build_parser().parse_args(["run", "--packages", "fast-gemma4"])
    response = {
        "status": "failed",
        "returncode": 7,
        "timed_out": False,
        "payload": {"records": [_row("base")]},
    }
    monkeypatch.setattr(bo, "run_isolated_json_worker", lambda *a, **kw: response)
    (row,) = bo._spawn_isolated_worker(
        python_exe=sys.executable,
        pkg_name="fast-gemma4",
        label="base",
        extra_flags="",
        args=args,
    )
    assert row["status"] == "failed" and row["gate_verdict"] == "FAIL"
    assert "exit=7" in str(row["gate_reasons"])


def test_abba_explicit_grammar_change_and_keyed_join_preserve_legitimate_comparisons():
    base = [_row("A", benchmark="schema"), _row("A", benchmark="other")]
    candidate = [_row("B", benchmark="other"), _row("B", benchmark="schema")]
    base[0]["diagnostics"]["llguidance"] = False
    candidate[1]["diagnostics"]["llguidance"] = True
    errors = []
    pairs = bo._match_records(base, candidate, errors, abba=True)
    assert not errors and len(pairs) == 2
    assert all(a["benchmark"] == b["benchmark"] for a, b in pairs)


def test_pairwise_preference_rejects_position_bias():
    pair = ("Which matches the invoice ID?", "0007", "7")
    for reverse, expected in (([0.1, 0.9], 0), ([0.9, 0.1], 0.8)):
        scorer = GenRMScorer(logit_scorer=lambda *args: [[0.9, 0.1], reverse])
        (result,) = scorer.score_pairwise_swap_invariant([pair])
        assert result.order_disagreement == pytest.approx(expected)
        assert (result.p_fwd_a > 0.5 and result.p_rev_a > 0.5) == (expected == 0)


def test_native_ocr_ids_reach_run_receipt(monkeypatch, tmp_path):
    """Use the two-page CPU control without loading images or touching a device."""
    plan = json.loads((FIXTURES / "manifest.json").read_text())
    cases = [r["case"] for r in plan["expected"] if r["arm"] == "baseline"]
    diagnostics = bo._summarize_cat5_rates(
        [
            {"backend_used": "vision", "finish_reason": "stop", "elapsed_sec": 0.1},
            {"backend_used": "ovis", "finish_reason": "stop", "elapsed_sec": 0.2},
        ],
        items=[{"id": name} for name in cases],
        wall_sec=0.32,
        default_family="qwen3.5-ovis+ane",
    )
    row = _row("base", benchmark="PureDocBench-EN(2)", ids=cases)
    row.update(category=5, package="fast-ocr", diagnostics={**diagnostics, "model_checkpoint": "x4v"})
    monkeypatch.setattr(bo, "_hw_lock", bo._null_ctx)
    monkeypatch.setattr(bo, "collect_env_telemetry", lambda: {"brand": "Test", "mem_gb": 48})
    monkeypatch.setattr(bo, "check_system_quiescence", lambda: [])
    monkeypatch.setattr(bo, "_spawn_isolated_worker", lambda **kw: [row])
    out = tmp_path / "ocr.json"
    assert (
        bo.main(
            [
                "run",
                "--packages",
                "fast-ocr",
                "--workload-scenario",
                "layout-conversion",
                "--workload-subtask",
                "page",
                "--option-pair",
                "header",
                "--arm",
                "baseline",
                "--expected-manifest",
                str(FIXTURES / "manifest.json"),
                "--json-out",
                str(out),
            ]
        )
        == 0
    )
    (result,) = json.loads(out.read_text())["results"]
    assert result["diagnostics"]["per_item_backend"] == ["vision", "ovis"]
    assert result["diagnostics"]["per_item_elapsed_sec"] == [0.1, 0.2]
    assert result["model"] == "x4v" and result["route"] == "PureDocBench-EN(2)"


@pytest.mark.parametrize("reverse", [True, False])
def test_saved_compare_checks_diagnostics_of_every_repeat(tmp_path, reverse):
    (base,) = bo._aggregate_abba_records([[_row("base")], [_row("base")]])
    rows = [_row("cand"), _row("cand")]
    rows[1]["diagnostics"]["repeat_loop_count"] = 1
    if reverse:
        rows.reverse()
    (cand,) = bo._aggregate_abba_records([[r] for r in rows])
    result = _compare(tmp_path, {"results": [base]}, {"results": [cand]})
    assert result["verdict"] == "FAIL" and "repeat_loop_count" in str(result)


def test_diagnostics_follow_cycle_and_repeat_instead_of_position():
    (base,) = bo._aggregate_abba_records([[_row("base")], [_row("base")]])
    (cand,) = bo._aggregate_abba_records([[_row("cand")], [_row("cand")]])
    base["child_records"][0]["diagnostics"]["mask_fallback_rate"] = 0.1
    cand["child_records"][0]["diagnostics"]["mask_fallback_rate"] = 0.1
    cand["child_records"].reverse()
    assert bo.evaluate_promotion_gates(base, cand, profile="quantized").verdict == "PASS"
    cand["child_records"][0]["diagnostics"]["mask_fallback_rate"] = 0.1
    ev = bo.evaluate_promotion_gates(base, cand, profile="quantized")
    assert ev.verdict == "FAIL" and "mask_fallback_rate" in str(ev.reasons)
    cand["child_records"][0]["diagnostics"]["device_guard_tripped"] = True
    cand["child_records"][0]["parity_gate_v2"] = {"passed": False}
    ev = bo.evaluate_promotion_gates(base, cand)
    assert ev.verdict == "FAIL" and not ev.gate2_memory_pass and not ev.gate1_quality_pass


def test_workload_invalid_cases_block_run_and_saved_compare(harness, tmp_path):
    def worker(**kw):
        return [_row(kw["label"], ids=("a", "b", "c"), valid_flags=[True, False, False])]

    plan = _plan(ids=("a", "b", "c"))
    reports = []
    for arm in ARMS:
        code, doc = harness(plan, worker, "--arm", arm)
        assert doc["results"][0]["gate_verdict"] == "PASS"  # A partially valid batch.
        assert code == 1
        assert all(any(f"case='{case}'" in msg for msg in doc["coverage_errors"]) for case in ("b", "c"))
        del doc["coverage_errors"]
        reports.append(doc)
    assert _compare(tmp_path, *reports)["verdict"] == "FAIL"
    for doc in reports:
        del doc["results"][0]["per_item_valid"]
    assert _compare(tmp_path, *reports)["verdict"] == "FAIL"


def test_disjoint_batches_in_one_plan_pair_by_ordered_ids(harness, tmp_path):
    def worker(**kw):
        batches = [_row(kw["label"], ids=ids) for ids in (("a", "b"), ("c", "d"))]
        return batches if kw["label"] == "base" else batches[::-1]

    (code, doc) = harness(_plan(2, tuple("abcd")), worker, "--abba-compare", "base:", "cand:")
    assert code == 0 and len(doc["comparisons"]) == 2
    reports = [
        {
            "expected_manifest": doc["expected_manifest"],
            "results": [r for r in doc["results"] if r["arm"] == arm],
        }
        for arm in ARMS
    ]
    reports[1]["results"].reverse()
    assert _compare(tmp_path, *reports)["verdict"] == "PASS"
    reports[1]["results"][0]["diagnostics"]["item_ids"].reverse()
    assert _compare(tmp_path, *reports)["verdict"] == "FAIL"


@pytest.mark.parametrize("command", [["compare", "a.json", "b.json"], ["run"]])
def test_mixed_manifests_fail_before_dispatch(command, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("mixed manifest modes reached a runner")

    monkeypatch.setattr(bo, "_cmd_run", forbidden)
    monkeypatch.setattr(bo, "_cmd_compare", forbidden)
    with pytest.raises(SystemExit) as exc:
        bo.main([*command, "--qualify", "--qualification-manifest", "a", "--expected-manifest", "b"])
    assert exc.value.code == 2
    assert "separate comparison modes" in capsys.readouterr().err


@pytest.mark.parametrize("qualifying", [False, True])
def test_cross_dataset_identity(qualifying):
    data = bo._cat3_identity("label", "mlx", qualifying, ifbench_test=[{"id": "7"}], ifeval=[{"id": "7"}])
    assert data["item_ids"] == (["7", "7"] if qualifying else ["ifbench_test:7", "ifeval:7"])
    if qualifying:
        assert data["source_ids"] == ["ifbench_test/7", "ifeval/7"]


def test_workload_cannot_hide_shared_codec_outside_arm_flags(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bo, "collect_env_telemetry", lambda: {"brand": "Test", "mem_gb": 48})
    monkeypatch.setattr(bo, "check_system_quiescence", lambda: [])
    result = bo.main([
        "run", "--packages", "fast-gemma4", "--dry-run", "--l5-dir", "shared",
        "--expected-manifest", _write(tmp_path / "plan.json", _plan(2)),
        "--abba-compare", "base:", "cand:",
    ])
    assert result == 1
    assert "labeled arms" in capsys.readouterr().err


def test_workload_single_arm_flags_dispatched_once(harness):
    def worker(**kw):
        assert kw["extra_flags"] == "--batch-size 1"
        return [_row(kw["label"])]

    code, doc = harness(_plan(), worker, "--arm", "baseline", "--extra-args=--batch-size 1")
    assert code == 0
    assert doc["workload_flags"] == ["--batch-size 1"]


def test_unknown_workload_flags_still_fail_closed():
    with pytest.raises(ValueError, match="unknown workload arguments"):
        bo._parse_extra_flags(["--unknown-codec"], strict=True)
