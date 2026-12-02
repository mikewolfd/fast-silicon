"""Pure-CPU unit tests for the ReAPO prompt-optimization evaluation harness and CLI."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import fast_shared
from fast_shared.reapo_harness import (
    DEFAULT_NW,
    EvalItem,
    ItemEvaluation,
    PromptField,
    PromptSignature,
    PromptSnapshot,
    ReAPOHarness,
    RolloutBudget,
    RolloutBudgetExceededError,
    SplitDataset,
    SplitIsolationError,
    build_deterministic_split,
    compute_multi_run_paired_bootstrap_ci,
)


def _sample_signature() -> PromptSignature:
    return PromptSignature(
        signature_id="kie_extract_v1",
        description="Structured field extraction prompt signature",
        fields=(
            PromptField(name="task_header", description="Immutable framing header", editable=False),
            PromptField(
                name="system_instructions",
                description="Editable extraction rubric",
                editable=True,
                max_chars=500,
            ),
            PromptField(
                name="format_rules",
                description="Editable JSON formatting instructions",
                editable=True,
                max_chars=250,
            ),
        ),
    )


def _sample_initial_values() -> dict[str, str]:
    return {
        "task_header": "LOCKED: Extract key fields from document text.",
        "system_instructions": "Extract vendor and total amount.",
        "format_rules": "Return a JSON object.",
    }


def _make_dataset(n_dev: int = 24, n_test: int = 20) -> SplitDataset:
    dev = [
        EvalItem(
            item_id=f"dev-{i:03d}",
            split="dev",
            payload={"text": f"doc {i}", "difficulty": i},
            reference={"total": i * 10},
            stratum="even" if i % 2 == 0 else "odd",
            source_id=f"doc_dev_{i // 2}",
        )
        for i in range(n_dev)
    ]
    test = [
        EvalItem(
            item_id=f"test-{i:03d}",
            split="test",
            payload={"text": f"heldout {i}", "difficulty": i},
            reference={"total": i * 10},
            stratum="even" if i % 2 == 0 else "odd",
            source_id=f"doc_test_{i // 2}",
        )
        for i in range(n_test)
    ]
    return SplitDataset(dev, test)


def _deterministic_eval(snapshot: PromptSnapshot, item: EvalItem, seed: int) -> ItemEvaluation:
    instr = snapshot.values["system_instructions"]
    improved = "strict schema" in instr
    idx = int(item.payload["difficulty"])
    seed_jitter = ((seed * 7 + idx * 3) % 5 - 2) * 0.01

    if improved:
        base = 0.88 if idx % 6 != 0 else 0.60
    else:
        base = 0.72 if idx % 3 != 0 else 0.25

    valid = not (not improved and idx % 9 == 0)
    score = max(0.0, min(1.0, base + seed_jitter))
    err_cat = ""
    if not valid:
        err_cat = "json_parse_error"
    elif score < 0.5:
        err_cat = "missing_total"
    elif score < 1.0:
        err_cat = "partial_match"

    return ItemEvaluation(
        item_id=item.item_id,
        split=item.split,
        score=score,
        valid=valid,
        output={"total": idx * 10 if score > 0.7 else None},
        error_category=err_cat,
        trace={"prompt_len": len(instr), "difficulty": idx, "seed": seed},
        latency_ms=1.5,
        seed=seed,
    )


def test_primitive1_and_primitive2_snapshot_immutability_and_rollback_determinism() -> None:
    harness = ReAPOHarness(_sample_signature(), _sample_initial_values(), _make_dataset())

    # Primitive 1: inspect signature, editable vs immutable fields, and v0 history.
    insp = harness.inspect_prompts()
    assert insp["active_version"] == 0
    assert insp["signature"]["editable_fields"] == ["system_instructions", "format_rules"]
    assert insp["signature"]["immutable_fields"] == ["task_header"]
    assert len(insp["version_history"]) == 1

    v0 = harness.get_snapshot(0)
    with pytest.raises(TypeError):
        v0.values["system_instructions"] = "mutated"  # type: ignore[index]

    # Locked field and max_chars validation.
    with pytest.raises(ValueError, match="locked"):
        harness.apply_prompt({"task_header": "override"})
    with pytest.raises(ValueError, match="Unknown prompt field"):
        harness.apply_prompt({"nonexistent": "x"})
    with pytest.raises(ValueError, match="max_chars"):
        harness.apply_prompt({"format_rules": "x" * 251})

    # Split isolation on mutations and rollbacks.
    with pytest.raises(SplitIsolationError):
        harness.apply_prompt({"system_instructions": "strict schema"}, target_split="test")
    with pytest.raises(SplitIsolationError):
        harness.rollback_prompt(0, target_split="test")

    # Baseline eval at v0, mutate to v1, eval v1, rollback to v0 (appending v2).
    dev_v0 = harness.evaluate_split("dev", _deterministic_eval, seed=7)
    v1 = harness.apply_prompt(
        {"system_instructions": "Extract vendor and total with strict schema checks."},
        rationale="fix missing_total and json_parse_error",
    )
    assert v1.version == 1
    assert v1.parent_version == 0
    assert harness.get_snapshot(0).values["system_instructions"] == "Extract vendor and total amount."

    diff_0_1 = harness.diff_snapshots(0, 1)
    assert list(diff_0_1.keys()) == ["system_instructions"]

    dev_v1 = harness.evaluate_split("dev", _deterministic_eval, seed=7)
    assert dev_v1.effective_mean_score > dev_v0.effective_mean_score

    v2 = harness.rollback_prompt(0, rationale="verify rollback determinism")
    assert v2.version == 2
    assert v2.is_rollback is True
    assert v2.rollback_target_version == 0
    assert dict(v2.values) == dict(v0.values)
    assert len(harness.snapshots) == 3

    dev_v2 = harness.evaluate_split("dev", _deterministic_eval, seed=7)
    assert dev_v2.effective_mean_score == pytest.approx(dev_v0.effective_mean_score, abs=1e-12)
    assert harness.get_sealed_scores(dev_v2.run_id) == harness.get_sealed_scores(dev_v0.run_id)


def test_primitive3_split_isolation_and_deterministic_splitting() -> None:
    # Overlapping item_id raises SplitIsolationError.
    with pytest.raises(SplitIsolationError, match="item_id overlap"):
        SplitDataset(
            [EvalItem(item_id="shared-1", split="dev", payload={})],
            [EvalItem(item_id="shared-1", split="test", payload={})],
        )

    # Overlapping source_id group raises SplitIsolationError.
    with pytest.raises(SplitIsolationError, match="source_id group leakage"):
        SplitDataset(
            [EvalItem(item_id="a", split="dev", payload={}, source_id="doc-42")],
            [EvalItem(item_id="b", split="test", payload={}, source_id="doc-42")],
        )

    # Deterministic group-isolated split via build_deterministic_split.
    grouped_rows = [
        {"item_id": f"item-{i}", "source_id": f"src-{i // 3}", "text": f"t{i}", "reference": i}
        for i in range(18)
    ]
    split_a = build_deterministic_split(grouped_rows, dataset_key="kie-suite", dev_fraction=0.5)
    split_b = build_deterministic_split(grouped_rows, dataset_key="kie-suite", dev_fraction=0.5)
    assert split_a.dev_ids_sha256 == split_b.dev_ids_sha256
    assert split_a.test_ids_sha256 == split_b.test_ids_sha256
    assert {x.source_id for x in split_a.dev}.isdisjoint({x.source_id for x in split_a.test})

    # Stratified split when source_id is absent.
    strat_rows = [
        {"item_id": f"s-{i}", "stratum": "cat_a" if i < 10 else "cat_b", "text": f"t{i}", "reference": "ok"}
        for i in range(20)
    ]
    strat_split = build_deterministic_split(strat_rows, dataset_key="strat-suite", dev_fraction=0.4)
    dev_cats = {x.stratum for x in strat_split.dev}
    test_cats = {x.stratum for x in strat_split.test}
    assert dev_cats == {"cat_a", "cat_b"}
    assert test_cats == {"cat_a", "cat_b"}

    # Held-out test evaluation blocked without allow_test_eval=True, and seals traces when enabled.
    harness = ReAPOHarness(_sample_signature(), _sample_initial_values(), _make_dataset(10, 8))
    with pytest.raises(SplitIsolationError, match="allow_test_eval"):
        harness.evaluate_split("test", _deterministic_eval, seed=0)

    test_summary = harness.evaluate_split("test", _deterministic_eval, seed=0, allow_test_eval=True)
    assert test_summary.split == "test"
    assert test_summary.traces_sealed is True
    assert test_summary.error_category_counts == {}
    state = harness.to_state_dict()
    assert test_summary.run_id not in state["dev_item_evals"]
    assert test_summary.run_id in state["sealed_effective_scores"]


def test_primitive4_nw15_worst_trace_inspector_and_guards() -> None:
    harness = ReAPOHarness(_sample_signature(), _sample_initial_values(), _make_dataset(n_dev=24, n_test=10))
    dev_run = harness.evaluate_split("dev", _deterministic_eval, seed=0)
    test_run = harness.evaluate_split("test", _deterministic_eval, seed=0, allow_test_eval=True)

    # Default Nw=15 returns worst 15 dev cases in ascending effective_score order.
    report = harness.inspect_worst_traces(dev_run.run_id)
    assert report.nw_requested == DEFAULT_NW == 15
    assert report.nw_returned == 15
    assert report.overfit_warning is None
    assert report.total_items == 24
    assert sum(report.error_category_counts.values()) > 0

    eff_scores = [c.effective_score for c in report.cases]
    assert eff_scores == sorted(eff_scores)
    # Invalid items (effective_score == 0.0) sort before valid positive-score items.
    assert report.cases[0].valid is False
    assert report.cases[0].effective_score == 0.0
    assert report.cases[0].error_category == "json_parse_error"

    # Cap when nw exceeds available failures.
    all_report = harness.inspect_worst_traces(dev_run.run_id, nw=100)
    assert all_report.nw_returned <= 24

    # Section 4 ablation overfitting guard for nw <= 5.
    with pytest.warns(UserWarning, match="Nw <= 5"):
        small = harness.inspect_worst_traces(dev_run.run_id, nw=5)
    assert small.nw_returned == 5
    assert small.overfit_warning is not None
    with pytest.raises(ValueError, match="Nw <= 5"):
        harness.inspect_worst_traces(dev_run.run_id, nw=5, strict_nw_guard=True)
    with pytest.raises(ValueError, match="nw must be >= 1"):
        harness.inspect_worst_traces(dev_run.run_id, nw=0)

    # Strict held-out test isolation: refusing both test run_id and split="test".
    with pytest.raises(SplitIsolationError, match="Appendix H"):
        harness.inspect_worst_traces(test_run.run_id)
    with pytest.raises(SplitIsolationError, match="Appendix H"):
        harness.inspect_worst_traces(split="test")


def test_primitive5_rollout_budget_and_multi_run_paired_bootstrap_ci() -> None:
    dataset = _make_dataset(n_dev=6, n_test=12)

    # 1. Atomic pre-check on max_rollouts (needs 2 * 3 * 12 = 72 rollouts; give 60).
    h_tight_rollouts = ReAPOHarness(
        _sample_signature(),
        _sample_initial_values(),
        dataset,
        budget=RolloutBudget(max_rollouts=60, max_eval_rounds=20),
    )
    h_tight_rollouts.apply_prompt({"system_instructions": "Extract with strict schema."})
    call_counter = {"n": 0}

    def _counting_eval(snap: PromptSnapshot, item: EvalItem, seed: int) -> ItemEvaluation:
        call_counter["n"] += 1
        return _deterministic_eval(snap, item, seed)

    with pytest.raises(RolloutBudgetExceededError, match="Rollout budget exceeded"):
        h_tight_rollouts.evaluate_heldout_with_ci(0, 1, _counting_eval, seeds=(0, 1, 2), split="test")
    assert call_counter["n"] == 0
    assert h_tight_rollouts.budget.rollouts_used == 0
    assert h_tight_rollouts.budget.eval_rounds_used == 0

    # 2. Atomic pre-check on max_eval_rounds (needs 2 * 3 = 6 rounds; give 5).
    h_tight_rounds = ReAPOHarness(
        _sample_signature(),
        _sample_initial_values(),
        dataset,
        budget=RolloutBudget(max_rollouts=500, max_eval_rounds=5),
    )
    h_tight_rounds.apply_prompt({"system_instructions": "Extract with strict schema."})
    with pytest.raises(RolloutBudgetExceededError, match="Eval-round budget exceeded"):
        h_tight_rounds.evaluate_heldout_with_ci(0, 1, _counting_eval, seeds=(0, 1, 2), split="test")
    assert call_counter["n"] == 0
    assert h_tight_rounds.budget.eval_rounds_used == 0

    # 3. Full dev + held-out multi-run CI with dev vs test rollout separation.
    harness = ReAPOHarness(
        _sample_signature(),
        _sample_initial_values(),
        dataset,
        budget=RolloutBudget(max_rollouts=100, max_eval_rounds=10),
    )
    harness.evaluate_split("dev", _deterministic_eval, seed=0)
    harness.apply_prompt({"system_instructions": "Extract with strict schema."})

    # Enforce >= 3 unique seeds.
    with pytest.raises(ValueError, match="At least 3"):
        harness.evaluate_heldout_with_ci(0, 1, _deterministic_eval, seeds=(0, 1), split="test")
    with pytest.raises(ValueError, match="unique"):
        harness.evaluate_heldout_with_ci(0, 1, _deterministic_eval, seeds=(0, 1, 1), split="test")

    ci = harness.evaluate_heldout_with_ci(
        0,
        1,
        _deterministic_eval,
        seeds=(11, 22, 33),
        split="test",
        n_bootstrap=1000,
        bootstrap_seed=42,
    )
    assert ci.n_runs == 3
    assert ci.n_items == 12
    assert ci.seeds == (11, 22, 33)
    assert ci.delta_mean > 0.15
    assert ci.ci95_low > 0.0
    assert ci.ci95_low <= ci.delta_mean <= ci.ci95_high
    assert ci.strictly_positive is True
    assert ci.paired_se_normal["n_paired"] == 12
    assert ci.paired_se_normal["delta_mean"] == pytest.approx(ci.delta_mean, abs=1e-9)

    # Verify dev vs test budget accounting.
    assert harness.budget.dev_rollouts == 6
    assert harness.budget.test_rollouts == 72
    assert harness.budget.rollouts_used == 78
    assert harness.budget.dev_eval_rounds == 1
    assert harness.budget.test_eval_rounds == 6
    assert harness.budget.eval_rounds_used == 7

    # Reproducibility check from recorded runs via standalone CI helper + harness state roundtrip.
    ci_repeat = compute_multi_run_paired_bootstrap_ci(
        [harness.get_sealed_scores(r.run_id) for r in harness.runs if r.split == "test" and r.snapshot_version == 0],
        [harness.get_sealed_scores(r.run_id) for r in harness.runs if r.split == "test" and r.snapshot_version == 1],
        seeds=(11, 22, 33),
        n_bootstrap=1000,
        bootstrap_seed=42,
    )
    assert ci_repeat.ci95_low == pytest.approx(ci.ci95_low, abs=1e-12)
    assert ci_repeat.ci95_high == pytest.approx(ci.ci95_high, abs=1e-12)

    reloaded = ReAPOHarness.from_state_dict(harness.to_state_dict())
    base_run_ids = [r.run_id for r in reloaded.runs if r.split == "test" and r.snapshot_version == 0]
    cand_run_ids = [r.run_id for r in reloaded.runs if r.split == "test" and r.snapshot_version == 1]
    ci_reloaded = reloaded.compute_paired_ci_from_runs(
        base_run_ids,
        cand_run_ids,
        n_bootstrap=1000,
        bootstrap_seed=42,
    )
    assert ci_reloaded.ci95_low == pytest.approx(ci.ci95_low, abs=1e-5)
    assert ci_reloaded.ci95_high == pytest.approx(ci.ci95_high, abs=1e-5)


def test_paired_bootstrap_degenerate_zero_variance_and_seed_instability() -> None:
    # Degenerate zero-variance identical scores -> exact 0.0 bounds, strictly_positive=False, no NaN.
    same = np.full((3, 10), 0.75, dtype=np.float64)
    zero_ci = compute_multi_run_paired_bootstrap_ci(same, same, seeds=(0, 1, 2), n_bootstrap=500)
    assert zero_ci.delta_mean == 0.0
    assert zero_ci.ci95_low == 0.0
    assert zero_ci.ci95_high == 0.0
    assert zero_ci.strictly_positive is False
    assert math.isfinite(zero_ci.ci95_low) and math.isfinite(zero_ci.ci95_high)
    assert zero_ci.paired_se_normal["se_paired"] == 0.0

    # Constant positive shift -> exact [0.05, 0.05], strictly_positive=True.
    shifted = same + 0.05
    shift_ci = compute_multi_run_paired_bootstrap_ci(same, shifted, seeds=(0, 1, 2), n_bootstrap=500)
    assert shift_ci.delta_mean == pytest.approx(0.05, abs=1e-12)
    assert shift_ci.ci95_low == pytest.approx(0.05, abs=1e-12)
    assert shift_ci.ci95_high == pytest.approx(0.05, abs=1e-12)
    assert shift_ci.strictly_positive is True

    # Seed instability: 2 positive seeds (+0.08) and 1 negative seed (-0.06).
    # Hierarchical bootstrap reflects seed variance and yields a wider CI than item_paired.
    base = np.full((3, 20), 0.50, dtype=np.float64)
    cand = np.vstack(
        [
            np.full(20, 0.58),
            np.full(20, 0.58),
            np.full(20, 0.44),
        ]
    )
    hier = compute_multi_run_paired_bootstrap_ci(
        base, cand, seeds=(0, 1, 2), n_bootstrap=2000, bootstrap_mode="hierarchical"
    )
    item_only = compute_multi_run_paired_bootstrap_ci(
        base, cand, seeds=(0, 1, 2), n_bootstrap=2000, bootstrap_mode="item_paired"
    )
    assert (hier.ci95_high - hier.ci95_low) > (item_only.ci95_high - item_only.ci95_low)
    assert hier.ci95_low < 0.0
    assert hier.strictly_positive is False


def test_cli_json_roundtrip_and_isolation_guards(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    cli_path = repo_root / "scripts" / "reapo_eval.py"
    assert cli_path.is_file()

    env = dict(os.environ)
    src_dir = str(repo_root / "packages" / "fast-shared" / "src")
    env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir

    def _run_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(cli_path), *cli_args],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    sig_path = tmp_path / "sig.json"
    vals_path = tmp_path / "vals.json"
    dev_path = tmp_path / "dev.jsonl"
    test_path = tmp_path / "test.jsonl"
    state_path = tmp_path / "state.json"

    sig_path.write_text(json.dumps(_sample_signature().to_dict()), encoding="utf-8")
    vals_path.write_text(json.dumps(_sample_initial_values()), encoding="utf-8")

    dev_rows = [
        {"item_id": f"d{i}", "split": "dev", "payload": {"x": i}, "reference": f"ans-{i}"}
        for i in range(18)
    ]
    test_rows = [
        {"item_id": f"t{i}", "split": "test", "payload": {"x": i}, "reference": f"ans-{i}"}
        for i in range(10)
    ]
    dev_path.write_text("\n".join(json.dumps(r) for r in dev_rows) + "\n", encoding="utf-8")
    test_path.write_text("\n".join(json.dumps(r) for r in test_rows) + "\n", encoding="utf-8")

    # 1. init
    res = _run_cli(
        "init",
        "--state", str(state_path),
        "--signature", str(sig_path),
        "--initial-values", str(vals_path),
        "--dev-jsonl", str(dev_path),
        "--test-jsonl", str(test_path),
        "--max-rollouts", "200",
        "--max-eval-rounds", "20",
    )
    assert res.returncode == 0, res.stderr
    init_out = json.loads(res.stdout)
    assert init_out["status"] == "initialized"

    # 2. inspect
    res = _run_cli("inspect", "--state", str(state_path))
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["active_version"] == 0

    # 3. eval dev with precomputed predictions
    dev_preds = tmp_path / "dev_preds.jsonl"
    dev_preds.write_text(
        "\n".join(
            json.dumps(
                {
                    "item_id": f"d{i}",
                    "output": f"ans-{i}" if i < 2 else "wrong",
                    "valid": i != 17,
                    "error_category": "parse_fail" if i == 17 else ("" if i < 2 else "mismatch"),
                    "trace": {"step": i},
                }
            )
            for i in range(18)
        )
        + "\n",
        encoding="utf-8",
    )
    res = _run_cli(
        "eval",
        "--state", str(state_path),
        "--split", "dev",
        "--predictions", str(dev_preds),
        "--evaluator", "exact_match",
    )
    assert res.returncode == 0, res.stderr
    dev_eval_out = json.loads(res.stdout)
    dev_run_id = dev_eval_out["run"]["run_id"]
    assert dev_eval_out["run"]["n_items"] == 18

    # 4. worst-traces (default Nw=15)
    res = _run_cli("worst-traces", "--state", str(state_path), "--run-id", dev_run_id)
    assert res.returncode == 0, res.stderr
    wt_out = json.loads(res.stdout)
    assert wt_out["nw_returned"] == 15
    assert wt_out["cases"][0]["item_id"] == "d17"

    # 5. apply on test must fail with SplitIsolationError (exit 2)
    res = _run_cli("apply", "--state", str(state_path), "--field", "format_rules=strict", "--split", "test")
    assert res.returncode == 2
    assert json.loads(res.stderr)["error"] == "SplitIsolationError"

    # 6. apply on dev, then rollback
    res = _run_cli(
        "apply",
        "--state", str(state_path),
        "--field", "format_rules=Strict JSON keys only.",
        "--rationale", "tighten format",
    )
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["snapshot"]["version"] == 1

    res = _run_cli("rollback", "--state", str(state_path), "--version", "0", "--rationale", "restore v0")
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["snapshot"]["is_rollback"] is True

    # 7. eval test without --allow-test-eval must fail with SplitIsolationError
    base_test_preds = tmp_path / "base_test_preds.jsonl"
    cand_test_preds = tmp_path / "cand_test_preds.jsonl"
    base_test_preds.write_text(
        "\n".join(json.dumps({"item_id": f"t{i}", "score": 0.4 + 0.01 * i}) for i in range(10)) + "\n",
        encoding="utf-8",
    )
    cand_test_preds.write_text(
        "\n".join(json.dumps({"item_id": f"t{i}", "score": 0.8 + 0.01 * i}) for i in range(10)) + "\n",
        encoding="utf-8",
    )
    res = _run_cli("eval", "--state", str(state_path), "--split", "test", "--predictions", str(base_test_preds))
    assert res.returncode == 2
    assert json.loads(res.stderr)["error"] == "SplitIsolationError"

    # 8. Record 3 seeds x 2 arms on held-out test and compute paired bootstrap CI
    base_ids: list[str] = []
    cand_ids: list[str] = []
    for seed in (1, 2, 3):
        rb = _run_cli(
            "eval",
            "--state", str(state_path),
            "--split", "test",
            "--version", "0",
            "--seed", str(seed),
            "--allow-test-eval",
            "--predictions", str(base_test_preds),
        )
        assert rb.returncode == 0, rb.stderr
        base_ids.append(json.loads(rb.stdout)["run"]["run_id"])

        rc = _run_cli(
            "eval",
            "--state", str(state_path),
            "--split", "test",
            "--version", "1",
            "--seed", str(seed),
            "--allow-test-eval",
            "--predictions", str(cand_test_preds),
        )
        assert rc.returncode == 0, rc.stderr
        cand_ids.append(json.loads(rc.stdout)["run"]["run_id"])

    # worst-traces on held-out test run must fail with SplitIsolationError
    res = _run_cli("worst-traces", "--state", str(state_path), "--run-id", base_ids[0])
    assert res.returncode == 2
    assert json.loads(res.stderr)["error"] == "SplitIsolationError"

    # ci subcommand across the 3 paired seeds
    res = _run_cli(
        "ci",
        "--state", str(state_path),
        "--baseline-run-ids", ",".join(base_ids),
        "--candidate-run-ids", ",".join(cand_ids),
        "--bootstrap-reps", "500",
    )
    assert res.returncode == 0, res.stderr
    ci_out = json.loads(res.stdout)
    assert ci_out["paired_ci"]["strictly_positive"] is True
    assert ci_out["paired_ci"]["delta_mean"] == pytest.approx(0.4, abs=1e-6)
    assert ci_out["budget"]["dev_rollouts"] == 18
    assert ci_out["budget"]["test_rollouts"] == 60


def test_zero_mlx_dspy_gepa_imports_in_clean_subprocess() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    src_dir = str(repo_root / "packages" / "fast-shared" / "src")
    cli_path = repo_root / "scripts" / "reapo_eval.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir

    probe = (
        "import importlib.util, json, sys; "
        "import fast_shared.reapo_harness as h; "
        f"spec = importlib.util.spec_from_file_location('reapo_eval_cli', {str(cli_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "forbidden = [m for m in sys.modules if m in ('mlx', 'dspy', 'gepa') "
        "or m.startswith(('mlx.', 'dspy.', 'gepa.'))]; "
        "print(json.dumps({'file': h.__file__, 'forbidden': forbidden}))"
    )
    res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, check=True)
    info: dict[str, Any] = json.loads(res.stdout)
    assert info["forbidden"] == [], f"Unexpected forbidden imports: {info['forbidden']}"
    assert Path(info["file"]).resolve() == (repo_root / "packages" / "fast-shared" / "src" / "fast_shared" / "reapo_harness.py").resolve()
    assert Path(fast_shared.__file__).resolve().is_relative_to(repo_root.resolve())
