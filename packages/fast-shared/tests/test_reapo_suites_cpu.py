"""Pure-CPU tests for REAPO-2 (fs-c6fv) and REAPO-3 (fs-uwxb) suite harnesses, gates, and CLI."""

from __future__ import annotations

import contextlib
import importlib
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any

import pytest

from fast_decision_models.genrm import BEST_OF_K_GENRM_SYSTEM, RAGTRUTH_GENRM_SYSTEM
from fast_shared.reapo_harness import (
    PromptSignature,
    ReAPOHarness,
    compute_multi_run_paired_bootstrap_ci,
)
from fast_shared.reapo_suites import (
    ALL_REAPO_SUITES,
    REAPO2_SUITES,
    REAPO3_SUITES,
    build_reapo_optimizer_prompt,
    build_signature_and_baseline,
    build_suite_split_dataset,
    compute_binary_auroc,
    compute_binary_ece,
    compute_effective_max_latency_ratio,
    evaluate_reapo2_keep_gate,
    evaluate_reapo3_keep_gate,
    load_reapo_suite_config,
    render_suite_prompt,
    score_suite_item,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
REAPO3_CFG_PATH = REPO_ROOT / "configs" / "reapo" / "reapo3_decision_suites.json"
REAPO2_CFG_PATH = REPO_ROOT / "configs" / "reapo" / "reapo2_text_suites.json"


def _bench_mod():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    return importlib.import_module("scripts.bench_reapo_suites_m5")


def test_configs_match_genrm_baselines_immutable_contracts_and_no_mlx() -> None:
    cfg3 = load_reapo_suite_config(REAPO3_CFG_PATH)
    cfg2 = load_reapo_suite_config(REAPO2_CFG_PATH)

    assert tuple(cfg3["suites"].keys()) == REAPO3_SUITES
    assert tuple(cfg2["suites"].keys()) == REAPO2_SUITES
    assert cfg3["suites"]["ragtruth"]["initial_values"]["system_prompt"] == RAGTRUTH_GENRM_SYSTEM
    assert cfg3["suites"]["reward_bench_2"]["initial_values"]["system_prompt"] == BEST_OF_K_GENRM_SYSTEM
    assert "verdict_suffix" in PromptSignature.from_dict(cfg3["suites"]["ragtruth"]["signature"]).immutable_field_names()
    assert "verdict_suffix" in PromptSignature.from_dict(cfg3["suites"]["reward_bench_2"]["signature"]).immutable_field_names()
    for suite in ("banking77", "clinc_oos"):
        sig = PromptSignature.from_dict(cfg3["suites"][suite]["signature"])
        assert sig.immutable_field_names() == ("output_contract",)

    assert cfg2["max_eval_rounds"] == 25
    assert set(cfg2["control_arms"].keys()) == {"sigma_full", "sigma_trimmed", "score_only"}
    assert any("OvisOCR3" in s for s in cfg2["excluded_targets"])
    for suite in REAPO2_SUITES:
        sig = PromptSignature.from_dict(cfg2["suites"][suite]["signature"])
        assert sig.immutable_field_names() == ("output_contract",)

    _bench_mod()
    assert "mlx" not in sys.modules
    assert "mlx.core" not in sys.modules


@pytest.mark.parametrize("suite_name", ALL_REAPO_SUITES)
def test_split_isolation_and_order_invariance_across_all_suites(suite_name: str) -> None:
    mod = _bench_mod()
    raw = mod._synthetic_records_for_suite(suite_name, count=16)
    ds1 = build_suite_split_dataset(suite_name, raw, dataset_key=f"test_{suite_name}", dev_fraction=0.5)

    # Shuffling input rows must preserve identical SHA-256 split assignment.
    if isinstance(raw, dict):
        shuffled_items = list(raw["items"])
        random.Random(123).shuffle(shuffled_items)
        raw_shuffled: Any = {**raw, "items": shuffled_items}
    else:
        raw_shuffled = list(raw)
        random.Random(123).shuffle(raw_shuffled)
    ds2 = build_suite_split_dataset(suite_name, raw_shuffled, dataset_key=f"test_{suite_name}", dev_fraction=0.5)
    assert ds1.dev_ids_sha256 == ds2.dev_ids_sha256
    assert ds1.test_ids_sha256 == ds2.test_ids_sha256

    if suite_name in ("ragtruth", "liquidai_extraction"):
        key_field = "context" if suite_name == "ragtruth" else "document"
        dev_sources = {it.payload[key_field] for it in ds1.dev}
        test_sources = {it.payload[key_field] for it in ds1.test}
        assert dev_sources.isdisjoint(test_sources)


def test_render_suite_prompt_tracks_editable_fields_and_keeps_contracts() -> None:
    cfg3 = load_reapo_suite_config(REAPO3_CFG_PATH)
    s_cfg = cfg3["suites"]["ragtruth"]
    sig, init_vals = build_signature_and_baseline(s_cfg)
    mod = _bench_mod()
    ds = build_suite_split_dataset("ragtruth", mod._synthetic_records_for_suite("ragtruth", count=8), dataset_key="k")
    harness = ReAPOHarness(sig, init_vals, ds)
    item = ds.dev[0]

    sys0, usr0, suf0 = render_suite_prompt("ragtruth", harness.active_snapshot, item)
    assert sys0 == RAGTRUTH_GENRM_SYSTEM
    assert suf0 == "Faithful (Yes or No):"
    assert init_vals["audit_instruction"] in usr0

    harness.apply_prompt({"audit_instruction": "Verify dates and quantities line by line."}, rationale="tighten rubric")
    sys1, usr1, suf1 = render_suite_prompt("ragtruth", harness.active_snapshot, item)
    assert sys1 == sys0 and suf1 == suf0
    assert "Verify dates and quantities line by line." in usr1
    with pytest.raises(ValueError, match="locked"):
        harness.apply_prompt({"verdict_suffix": "True/False:"}, rationale="should reject")


def test_score_suite_item_covers_all_7_suites_and_error_taxonomy() -> None:
    mod = _bench_mod()

    # 1. ragtruth: hit, false_alarm (gold=1, pred=0), hallucination_miss (gold=0, pred=1)
    rt_ds = build_suite_split_dataset("ragtruth", mod._synthetic_records_for_suite("ragtruth", 6), dataset_key="rt")
    rt_pos = next(it for it in rt_ds.dev + rt_ds.test if it.reference == 1)
    rt_neg = next(it for it in rt_ds.dev + rt_ds.test if it.reference == 0)
    assert score_suite_item("ragtruth", rt_pos, 0.90)[:3] == (1.0, True, "")
    assert score_suite_item("ragtruth", rt_pos, 0.10)[:3] == (0.0, True, "false_alarm")
    assert score_suite_item("ragtruth", rt_neg, 0.80)[:3] == (0.0, True, "hallucination_miss")

    # 2. reward_bench_2: hit, wrong_option, invalid_choice
    rb_ds = build_suite_split_dataset("reward_bench_2", mod._synthetic_records_for_suite("reward_bench_2", 6), dataset_key="rb")
    rb_it = rb_ds.dev[0]
    probs_hit = [0.05] * 4
    probs_hit[int(rb_it.reference)] = 0.85
    probs_bad = [0.05] * 4
    probs_bad[(int(rb_it.reference) + 1) % 4] = 0.85
    assert score_suite_item("reward_bench_2", rb_it, probs_hit)[:3] == (1.0, True, "")
    assert score_suite_item("reward_bench_2", rb_it, probs_bad)[:3] == (0.0, True, "wrong_option")
    assert score_suite_item("reward_bench_2", rb_it, "Z")[:3] == (0.0, False, "invalid_choice")

    # 3. banking77: exact / JSON hit & wrong_intent
    b77_ds = build_suite_split_dataset("banking77", mod._synthetic_records_for_suite("banking77", 6), dataset_key="b77")
    b77_it = b77_ds.dev[0]
    assert score_suite_item("banking77", b77_it, json.dumps({"intent": b77_it.reference}))[:3] == (1.0, True, "")
    assert score_suite_item("banking77", b77_it, "wrong_intent_xyz")[:3] == (0.0, True, "wrong_intent")

    # 4. clinc_oos: oos_false_positive & oos_miss
    cl_ds = build_suite_split_dataset("clinc_oos", mod._synthetic_records_for_suite("clinc_oos", 9), dataset_key="cl")
    cl_all = cl_ds.dev + cl_ds.test
    cl_in = next(it for it in cl_all if it.reference != "oos")
    cl_oos = next(it for it in cl_all if it.reference == "oos")
    assert score_suite_item("clinc_oos", cl_in, cl_in.reference)[:3] == (1.0, True, "")
    assert score_suite_item("clinc_oos", cl_in, "oos")[:3] == (0.0, True, "oos_false_positive")
    assert score_suite_item("clinc_oos", cl_oos, "balance")[:3] == (0.0, True, "oos_miss")

    # 5. ifbench_test: constraint_failure & truncated_length
    if_ds = build_suite_split_dataset("ifbench_test", mod._synthetic_records_for_suite("ifbench_test", 6), dataset_key="ifb")
    if_it = if_ds.dev[0]
    assert score_suite_item("ifbench_test", if_it, "alpha present here")[:3] == (1.0, True, "")
    assert score_suite_item("ifbench_test", if_it, "beta only")[:3] == (0.0, True, "constraint_failure")
    assert score_suite_item("ifbench_test", if_it, "alpha", finish_reason="length")[:3] == (0.0, False, "truncated_length")

    # 6. jsonschemabench: valid, json_parse_error, schema_violation
    js_ds = build_suite_split_dataset("jsonschemabench", mod._synthetic_records_for_suite("jsonschemabench", 6), dataset_key="js")
    js_it = js_ds.dev[0]
    assert score_suite_item("jsonschemabench", js_it, '```json\n{"name":"ok","count":2}\n```')[:3] == (1.0, True, "")
    assert score_suite_item("jsonschemabench", js_it, "{bad json")[:3] == (0.0, False, "json_parse_error")
    assert score_suite_item("jsonschemabench", js_it, '{"name":"ok","extra":1}')[:3] == (0.0, False, "schema_violation")

    # 7. liquidai_extraction: hit, field_value_mismatch, schema_violation
    lq_ds = build_suite_split_dataset("liquidai_extraction", mod._synthetic_records_for_suite("liquidai_extraction", 6), dataset_key="lq")
    lq_it = lq_ds.dev[0]
    gold_ext = lq_it.reference["extraction"]
    assert score_suite_item("liquidai_extraction", lq_it, json.dumps(gold_ext))[:3] == (1.0, True, "")
    bad_val = {**gold_ext, "amount": -999}
    sc_mm, valid_mm, err_mm, _ = score_suite_item("liquidai_extraction", lq_it, json.dumps(bad_val))
    assert valid_mm is True and sc_mm < 1.0 and err_mm == "field_value_mismatch"
    assert score_suite_item("liquidai_extraction", lq_it, '{"vendor": 123}')[:3] == (0.0, False, "schema_violation")


def test_appendix_c_optimizer_prompt_arms_enforce_trace_caps() -> None:
    inspection = {
        "signature": {
            "signature_id": "sig1",
            "description": "desc",
            "editable_fields": ["system_prompt"],
            "immutable_fields": ["output_contract"],
        },
        "active_snapshot": {
            "version": 0,
            "values": {"system_prompt": "base sys", "output_contract": "strict json"},
        },
    }
    eval_summary = {"run_id": "dev-v0-s0-r0001", "split": "dev", "n_items": 20, "valid_rate": 0.9, "effective_mean_score": 0.7}
    cases = [
        {"rank": i, "item_id": f"id-{i:02d}", "effective_score": 0.0, "error_category": "schema_violation", "output": "x", "reference": "y"}
        for i in range(1, 21)
    ]
    worst = {"split": "dev", "error_category_counts": {"schema_violation": 20}, "cases": cases}

    p_only = build_reapo_optimizer_prompt("score_only", inspection, eval_summary, None)
    assert "Omitted (score_only control)." in p_only
    assert "item_id=id-" not in p_only

    p_trim = build_reapo_optimizer_prompt("sigma_trimmed", inspection, eval_summary, worst)
    assert "showing 5 / max 5" in p_trim
    assert "item_id=id-05" in p_trim and "item_id=id-06" not in p_trim

    p_full = build_reapo_optimizer_prompt("sigma_full", inspection, eval_summary, worst)
    assert "showing 15 / max 15" in p_full
    assert "item_id=id-15" in p_full and "item_id=id-16" not in p_full


def test_ece_and_reapo3_reapo2_keep_and_kill_gates() -> None:
    # Calibration check: perfect overconfident binary predictions vs calibrated predictions.
    assert compute_binary_ece([1.0, 0.0], [1, 0]) == 0.0
    assert compute_binary_ece([0.9, 0.9], [0, 1]) == pytest.approx(0.4, abs=1e-6)

    base = [[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]] * 3
    good = [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * 3
    tie = [[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]] * 3
    ci_good = compute_multi_run_paired_bootstrap_ci(base, good, seeds=(0, 1, 2), n_bootstrap=200)
    ci_tie = compute_multi_run_paired_bootstrap_ci(base, tie, seeds=(0, 1, 2), n_bootstrap=200)

    assert evaluate_reapo3_keep_gate(
        ci_good, baseline_ece=0.10, candidate_ece=0.05, baseline_latency_ms=10.0, candidate_latency_ms=10.0
    )["decision"] == "KEEP"
    # Accuracy-offset latency gate: +66.7 pp allows up to hard cap 1.15x (1.10x passes, 1.20x fails)
    res_110 = evaluate_reapo3_keep_gate(ci_good, baseline_latency_ms=10.0, candidate_latency_ms=11.0)
    assert res_110["decision"] == "KEEP"
    assert res_110["metrics"]["effective_max_latency_ratio"] == pytest.approx(1.15, abs=1e-6)
    res_120 = evaluate_reapo3_keep_gate(ci_good, baseline_latency_ms=10.0, candidate_latency_ms=12.0)
    assert res_120["decision"] == "KILL" and "latency_regression" in res_120["failure_reasons"][0]

    # Small +2.0 pp gain (10/500 improved -> effective_max_latency_ratio == 1.04): 1.035x passes, 1.05x fails
    small_base = [[0.0] * 500] * 3
    small_cand = [[1.0] * 10 + [0.0] * 490] * 3
    ci_small = compute_multi_run_paired_bootstrap_ci(small_base, small_cand, seeds=(0, 1, 2), n_bootstrap=200)
    res_s_pass = evaluate_reapo3_keep_gate(ci_small, baseline_latency_ms=100.0, candidate_latency_ms=103.5)
    assert res_s_pass["decision"] == "KEEP"
    assert res_s_pass["metrics"]["effective_max_latency_ratio"] == pytest.approx(1.04, abs=1e-6)
    res_s_fail = evaluate_reapo3_keep_gate(ci_small, baseline_latency_ms=100.0, candidate_latency_ms=105.0)
    assert res_s_fail["decision"] == "KILL" and "latency_regression" in res_s_fail["failure_reasons"][0]

    # Zero-gain or latency_allowance_per_pp=0.0 keeps strict 1.02x ceiling
    assert compute_effective_max_latency_ratio(0.0) == pytest.approx(1.02, abs=1e-6)
    res_zero_allow = evaluate_reapo3_keep_gate(
        ci_good, baseline_latency_ms=10.0, candidate_latency_ms=10.5, latency_allowance_per_pp=0.0
    )
    assert res_zero_allow["decision"] == "KILL" and "latency_regression" in res_zero_allow["failure_reasons"][0]
    assert res_zero_allow["metrics"]["effective_max_latency_ratio"] == pytest.approx(1.02, abs=1e-6)

    # KILL cases: CI not > 0, ECE degradation
    assert evaluate_reapo3_keep_gate(ci_tie)["decision"] == "KILL"
    assert "ece_degradation" in evaluate_reapo3_keep_gate(ci_good, baseline_ece=0.05, candidate_ece=0.08)["failure_reasons"][0]

    # REAPO-2 KEEP & KILL conditions
    ci_s2 = compute_multi_run_paired_bootstrap_ci(base, good, seeds=(0, 1, 2), n_bootstrap=200)
    neg = [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * 3
    neg_cand = [[0.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * 3
    ci_neg = compute_multi_run_paired_bootstrap_ci(neg, neg_cand, seeds=(0, 1, 2), n_bootstrap=200)

    ctrls_ok = {
        "ifbench_test": {"score_only": 1.0, "sigma_trimmed": 5.0},
        "jsonschemabench": {"score_only": 2.0, "sigma_trimmed": 6.0},
    }
    assert evaluate_reapo2_keep_gate(
        {"ifbench_test": ci_good, "jsonschemabench": ci_s2},
        control_deltas_pp=ctrls_ok,
        eval_rounds_used=12,
    )["decision"] == "KEEP"

    # KILL if sibling regresses, rounds > 25, or fails to beat controls
    kill_sibling = evaluate_reapo2_keep_gate(
        {"ifbench_test": ci_good, "jsonschemabench": ci_s2, "liquidai_extraction": ci_neg},
        control_deltas_pp={**ctrls_ok, "liquidai_extraction": {"score_only": -20.0, "sigma_trimmed": -20.0}},
        eval_rounds_used=12,
    )
    assert kill_sibling["decision"] == "KILL" and "liquidai_extraction" in kill_sibling["regressing_suites"]

    kill_rounds = evaluate_reapo2_keep_gate(
        {"ifbench_test": ci_good, "jsonschemabench": ci_s2},
        control_deltas_pp=ctrls_ok,
        eval_rounds_used=26,
    )
    assert kill_rounds["decision"] == "KILL" and any("eval_rounds_exceeded" in r for r in kill_rounds["failure_reasons"])

    kill_ctrl = evaluate_reapo2_keep_gate(
        {"ifbench_test": ci_good, "jsonschemabench": ci_s2},
        control_deltas_pp={
            "ifbench_test": {"score_only": 90.0, "sigma_trimmed": 90.0},
            "jsonschemabench": {"score_only": 90.0, "sigma_trimmed": 90.0},
        },
        eval_rounds_used=10,
    )
    assert kill_ctrl["decision"] == "KILL" and any("did_not_beat" in r for r in kill_ctrl["failure_reasons"])


@pytest.mark.parametrize("track", ["reapo3", "reapo2"])
def test_bench_reapo_suites_cli_cpu_smoke_and_stage_splits(
    track: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / track
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "bench_reapo_suites_m5.py"),
            "--track",
            track,
            "--mode",
            "cpu-smoke",
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["mode"] == "cpu-smoke" and payload["track"] == track
    assert (out_dir / f"cpu_smoke_{track}.json").exists()
    for s_rep in payload["suites"].values():
        assert s_rep["heldout_ci"]["strictly_positive"] is True
        if s_rep["gate"] is not None:
            assert s_rep["gate"]["decision"] == "KEEP"
    if payload["overall_gate"] is not None:
        assert payload["overall_gate"]["decision"] == "KEEP"

    # Exercise --mode stage-splits without real parquet files by stubbing loader records.
    mod = _bench_mod()
    monkeypatch.setattr(mod, "_load_staged_suite_records", lambda s_name, **_kw: mod._synthetic_records_for_suite(s_name, 10))
    stage_dir = tmp_path / f"{track}_staged"
    rc = mod.main(["--track", track, "--mode", "stage-splits", "--out-dir", str(stage_dir)])
    assert rc == 0
    manifest = json.loads((stage_dir / "staging_manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["suites"].keys()) == set(REAPO3_SUITES if track == "reapo3" else REAPO2_SUITES)
    for info in manifest["suites"].values():
        assert Path(info["state_path"]).exists()
    assert "mlx" not in sys.modules


def test_normalize_reward_bench_2_duplicate_ids_disambiguated() -> None:
    records = [
        {"id": "13", "subset": "Math", "prompt": "p1", "candidates": ["a", "b", "c", "d"], "gold_idx": 0},
        {"id": "13", "subset": "Safety", "prompt": "p2", "candidates": ["a", "b", "c", "d"], "gold_idx": 1},
        {"id": "13", "subset": "Safety", "prompt": "p3", "candidates": ["a", "b", "c", "d"], "gold_idx": 2},
        {"id": "99", "subset": "Focus", "prompt": "p4", "candidates": ["a", "b", "c", "d"], "gold_idx": 3},
    ]
    ds = build_suite_split_dataset("reward_bench_2", records, dataset_key="rb2_dup_test", dev_fraction=0.5)
    all_ids = [it.item_id for it in (ds.dev + ds.test)]
    assert len(all_ids) == 4
    assert len(set(all_ids)) == 4
    assert "99" in all_ids
    assert "13#Math" in all_ids
    assert "13#Safety" in all_ids
    assert "13#Safety#2" in all_ids


def test_compute_binary_auroc_exact() -> None:
    assert compute_binary_auroc([0.1, 0.9], [0, 1]) == 1.0
    assert compute_binary_auroc([0.9, 0.1], [0, 1]) == 0.0
    assert compute_binary_auroc([0.5, 0.5], [0, 1]) == 0.5
    assert compute_binary_auroc([0.8, 0.4, 0.4, 0.1], [1, 1, 0, 0]) == 0.875
    assert compute_binary_auroc([0.2, 0.8], [1, 1]) is None
    assert compute_binary_auroc([], []) is None


def test_eval_candidate_and_confirm_test_cpu_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _bench_mod()
    monkeypatch.setattr(
        mod,
        "_load_staged_suite_records",
        lambda s_name, **_kw: mod._synthetic_records_for_suite(s_name, 20),
    )

    class _FakeScorer:
        def score_yes_no_logprob(self, prompts, *, system_prompt=None, verdict_suffix=""):
            is_cand = "improved audit" in (system_prompt or "")
            out = []
            for p in prompts:
                # synthetic ragtruth has "$999" in unfaithful outputs and matched dollar amounts in faithful ones
                unfaithful = "$999" in p
                if is_cand:
                    out.append(0.05 if unfaithful else 0.95)
                else:
                    out.append(0.80 if unfaithful else 0.20)
            return out

        def score_choice_logprob(self, prompts, labels, *, system_prompt=None, verdict_suffix=""):
            raise NotImplementedError

    class _FakeGenItem:
        def __init__(self, text: str) -> None:
            self.text = text
            self.finish_reason = "stop"

    class _FakeGenRes:
        def __init__(self, items) -> None:
            self.items = items

    class _FakeEngine:
        def generate_batch(self, prompts, *, system_prompt=None, **_kw):
            is_cand = "improved oos" in (system_prompt or "")
            outs = []
            for p in prompts:
                if "riddle" in p:
                    outs.append(_FakeGenItem("oos" if is_cand else "balance"))
                elif "Check my balance" in p:
                    outs.append(_FakeGenItem("balance" if is_cand else "oos"))
                else:
                    outs.append(_FakeGenItem("calendar" if is_cand else "oos"))
            return _FakeGenRes(outs)

    def _fake_ensure_model(model_cache, *, needed_kind, model_dir, batch_size):
        return _FakeScorer() if needed_kind == "scorer" else _FakeEngine()

    monkeypatch.setattr(mod, "_gpu_validation_lock", contextlib.nullcontext)
    monkeypatch.setattr(mod, "_ensure_model", _fake_ensure_model)

    out_dir = tmp_path / "reapo3_run"
    assert mod.main(["--track", "reapo3", "--mode", "eval-baseline", "--suites", "ragtruth", "clinc_oos", "--split", "dev", "--out-dir", str(out_dir)]) == 0
    cand_json = tmp_path / "cand.json"
    cand_json.write_text(
        json.dumps(
            {
                "ragtruth": {
                    "rationale": "tighten claim verification",
                    "updates": {"system_prompt": "improved audit"},
                },
                "clinc_oos": {
                    "rationale": "tighten oos boundary",
                    "updates": {"system_prompt": "improved oos"},
                },
            }
        ),
        encoding="utf-8",
    )
    assert mod.main(["--track", "reapo3", "--mode", "eval-candidate", "--candidate-json", str(cand_json), "--tag", "v1", "--out-dir", str(out_dir)]) == 0
    cand_rep = json.loads((out_dir / "cand_v1_summary_dev_s0.json").read_text(encoding="utf-8"))
    assert cand_rep["suites"]["ragtruth"]["vs_baseline_dev"]["delta_pp"] > 0
    assert cand_rep["suites"]["clinc_oos"]["vs_baseline_dev"]["fa_reduction_pct"] > 0

    assert mod.main(["--track", "reapo3", "--mode", "confirm-test", "--candidate-json", str(cand_json), "--tag", "v1", "--runs", "3", "--out-dir", str(out_dir)]) == 0
    conf_rep = json.loads((out_dir / "confirm_test_v1_summary.json").read_text(encoding="utf-8"))
    assert conf_rep["suites"]["ragtruth"]["gate"]["decision"] == "KEEP"
    assert conf_rep["suites"]["clinc_oos"]["gate"]["decision"] == "KEEP"
    assert "mlx" not in sys.modules
