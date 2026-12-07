"""Offline pure-CPU unit tests for ``fast_shared.outcome_eval`` and ``scripts/benchmark_outcomes.py``."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import pytest

from fast_shared.outcome_eval import (
    CLINC150_DOMAINS,
    CLINC150_INTENT_TO_DOMAIN,
    CLINC_STAGE1_DOMAINS,
    INSTRUCTION_VERIFIERS,
    US_GOV_PARTIAL_GOLD_SOURCES,
    build_bfcl_response_schema,
    build_clinc_stage1_qdef,
    build_clinc_stage2_qdef,
    build_cord_v2_schema,
    build_vrdu_schema,
    canonicalize_latex,
    check_bfcl_ast_match,
    check_chat_validity,
    check_embedding_validity,
    check_probability_validity,
    chunk_document_char_spans,
    compute_auroc,
    compute_auroc_delong_se,
    compute_binary_macro_f1,
    compute_brier_score,
    compute_contextual_lift,
    compute_corpus_outcome_metrics,
    compute_ece,
    compute_file_sha256,
    compute_grits,
    compute_multiclass_nll,
    compute_numeric_cell_f1,
    compute_outcome_metrics,
    compute_paired_se,
    compute_teds,
    compute_teds_structure,
    dcg_at_k,
    download_pinned_file,
    evaluate_bfcl_v3,
    evaluate_clinc_two_stage,
    evaluate_cord_v2,
    evaluate_doclaynet_gov,
    evaluate_fintabnet_otsl,
    evaluate_instruction_following,
    evaluate_jsonschemabench_compiler,
    evaluate_legalbench_spans,
    evaluate_livebench_reasoning,
    evaluate_math_500,
    evaluate_memory_gate,
    evaluate_mmlu_redux,
    evaluate_mrl_dtype_grid,
    evaluate_olmocr_bench,
    evaluate_omnidocbench,
    evaluate_promotion_gates,
    evaluate_puredocbench,
    evaluate_ragtruth_noul,
    evaluate_retrieval_rankings,
    evaluate_reward_bench_2,
    evaluate_structured_extraction,
    evaluate_us_gov_ocr,
    evaluate_vrdu,
    expected_reward_score,
    extract_boxed_answer,
    extract_mmlu_choice,
    extract_tables_from_markdown,
    filter_legalbench_subsets,
    filter_longembed_subsets,
    fuzzy_find_substring,
    gpotable_to_html,
    grounded_field_f1,
    hungarian_min_cost,
    levenshtein_distance,
    linear_sum_assignment_max,
    load_cord_v2,
    load_doclaynet_gov,
    load_fintabnet_otsl,
    load_loc_btp_items,
    load_lockfile,
    load_olmocr_bench,
    load_omnidocbench_en,
    load_puredocbench_legal_gov,
    load_us_gov_ocr,
    load_vrdu,
    math_answers_equivalent,
    merge_char_spans,
    normalize_cord_v2_parse,
    normalize_vrdu_parse,
    normalize_vrdu_value,
    parse_bfcl_tool_calls,
    parse_govinfo_xml_gold,
    parse_html_table,
    partition_banking77_clusters,
    project_mrl_dtype,
    read_arrow_ipc_rows,
    read_jsonl_rows,
    read_parquet_rows,
    reconstruct_fintabnet_html,
    repeat_4gram_rate,
    run_olmocr_unit_test,
    slice_gold_to_page_prefix,
    split_sentences,
    stratified_sha256_sample,
    validate_against_jsonschema,
    validate_ocr_markdown,
    verify_instruction,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# 1. Lockfile, Pure-Arrow IO & SHA-256 Stratified Sampling
# ---------------------------------------------------------------------------


def test_lockfile_pins_all_20_datasets_and_excludes_restricted_subsets(tmp_path: Path) -> None:
    lock_p = _REPO_ROOT / "configs" / "outcome_benchmarks.lock.json"
    if not lock_p.is_file():
        # Standalone fast-shared mirror without monorepo configs/: verify load_lockfile contract on synthetic lockfile.
        synth_p = tmp_path / "outcome_benchmarks.lock.json"
        synth_p.write_text(json.dumps({"schema_version": 1, "datasets": {"demo": {"revision": "a" * 40}}}), encoding="utf-8")
        lock, sha = load_lockfile(synth_p)
        assert len(sha) == 64 and "demo" in lock["datasets"]
        return
    lock, sha = load_lockfile(lock_p)
    assert len(sha) == 64
    ds = lock["datasets"]
    expected_keys = {
        "nanobeir_en",
        "legalbench_rag",
        "longembed",
        "ragtruth",
        "clinc_oos",
        "banking77",
        "reward_bench_2",
        "ifbench_test",
        "ifeval",
        "mmlu_redux_2",
        "math_500",
        "livebench_reasoning",
        "liquidai_extraction",
        "bfcl_v3",
        "jsonschemabench",
        "extractbench",
        "olmocr_bench",
        "fintabnet_otsl",
        "omnidocbench_en",
        "cord_v2",
        "vrdu_ad_buy",
        "vrdu_registration",
        "doclaynet_gov",
        "puredocbench_legal_gov",
    }
    assert set(ds.keys()) == expected_keys
    for key, entry in ds.items():
        assert len(entry["revision"]) == 40, f"{key} missing 40-char commit SHA"
        assert entry["gated"] is False, f"{key} must be un-gated"
        assert entry.get("license"), f"{key} missing permissive license tag"
        assert entry.get("pinned_files"), f"{key} missing pinned_files"

    assert "maud" in ds["legalbench_rag"]["excluded_subsets"]
    assert "maud" not in ds["legalbench_rag"]["allowed_subsets"]
    assert "summ_screen_fd" in ds["longembed"]["excluded_subsets"]
    assert "summ_screen_fd" not in ds["longembed"]["allowed_subsets"]
    assert ds["mmlu_redux_2"]["error_type_filter"] == "ok"
    assert len(ds["mmlu_redux_2"]["subjects"]) == 57


def test_forbidden_subsets_rejected_before_network(tmp_path: Path) -> None:
    assert filter_legalbench_subsets(["cuad", "contractnli", "privacy_qa"]) == ["cuad", "contractnli", "privacy_qa"]
    with pytest.raises(ValueError, match="maud"):
        filter_legalbench_subsets(["cuad", "maud"])

    assert filter_longembed_subsets(["2wikimqa", "passkey"]) == ["2wikimqa", "passkey"]
    with pytest.raises(ValueError, match="summ_screen_fd"):
        filter_longembed_subsets(["passkey", "summ_screen_fd"])

    fake_lock = {
        "datasets": {
            "legalbench_rag": {"repo_id": "awinml/legalbench-rag", "revision": "0" * 40, "gated": False, "pinned_files": {}},
            "longembed": {"repo_id": "dwzhu/LongEmbed", "revision": "0" * 40, "gated": False, "pinned_files": {}},
        }
    }
    with pytest.raises(ValueError, match="maud"):
        download_pinned_file("legalbench_rag", "benchmarks/maud.json", lock=fake_lock, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="summ_screen_fd"):
        download_pinned_file("longembed", "summ_screen_fd/corpus.jsonl", lock=fake_lock, cache_dir=tmp_path)


def test_pure_arrow_parquet_ipc_jsonl_and_checksum(tmp_path: Path) -> None:
    tbl = pa.table({"id": ["a", "b"], "val": [10, 20]})
    pq_path = tmp_path / "sample.parquet"
    pq.write_table(tbl, pq_path)
    assert read_parquet_rows(pq_path) == [{"id": "a", "val": 10}, {"id": "b", "val": 20}]

    arrow_path = tmp_path / "sample.arrow"
    with arrow_path.open("wb") as fp:
        with pa_ipc.new_stream(fp, tbl.schema) as writer:
            writer.write_table(tbl)
    assert read_arrow_ipc_rows(arrow_path) == [{"id": "a", "val": 10}, {"id": "b", "val": 20}]

    jl_path = tmp_path / "sample.jsonl"
    jl_path.write_text('{"x": 1}\n{"x": 2}\n', encoding="utf-8")
    assert read_jsonl_rows(jl_path) == [{"x": 1}, {"x": 2}]

    good_sha = compute_file_sha256(pq_path)
    cache_ds = tmp_path / "cache" / "demo"
    cache_ds.mkdir(parents=True)
    cached_file = cache_ds / "sample.parquet"
    cached_file.write_bytes(pq_path.read_bytes())

    fake_lock = {
        "datasets": {
            "demo": {
                "repo_id": "org/demo",
                "revision": "a" * 40,
                "gated": False,
                "pinned_files": {"sample.parquet": {"sha256": good_sha}},
            }
        }
    }
    resolved = download_pinned_file("demo", "sample.parquet", lock=fake_lock, cache_dir=tmp_path / "cache")
    assert resolved == cached_file

    fake_lock["datasets"]["demo"]["pinned_files"]["sample.parquet"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_pinned_file("demo", "sample.parquet", lock=fake_lock, cache_dir=tmp_path / "cache")


def test_stratified_sha256_sampling_is_order_invariant_and_balanced() -> None:
    items = [{"id": f"item_{i}", "grp": f"g{i % 4}"} for i in range(40)]
    s1 = stratified_sha256_sample(items, dataset_key="ds", id_fn=lambda r: r["id"], stratum_fn=lambda r: r["grp"], total_n=12)
    s2 = stratified_sha256_sample(list(reversed(items)), dataset_key="ds", id_fn=lambda r: r["id"], stratum_fn=lambda r: r["grp"], total_n=12)
    assert [x["id"] for x in s1] == [x["id"] for x in s2]
    assert len(s1) == 12
    counts = {g: sum(1 for x in s1 if x["grp"] == g) for g in ("g0", "g1", "g2", "g3")}
    assert counts == {"g0": 3, "g1": 3, "g2": 3, "g3": 3}

    per_s = stratified_sha256_sample(items, dataset_key="ds", id_fn=lambda r: r["id"], stratum_fn=lambda r: r["grp"], per_stratum=2)
    assert len(per_s) == 8


# ---------------------------------------------------------------------------
# 2. Composite EOT & Two-Gate Promotion Math
# ---------------------------------------------------------------------------


def test_eot_avoids_vrate_squared_trap_and_checks_identities() -> None:
    # 4 items, 2 valid (scores 0.8 and 0.6), 2 invalid (raw scores 1.0 and 0.9 must be zeroed!).
    valid = [True, True, False, False]
    scores = [0.8, 0.6, 1.0, 0.9]
    wall = 2.0
    res = compute_outcome_metrics(valid, scores, wall)

    assert res.n_items == 4
    assert res.n_valid == 2
    assert res.valid_rate == pytest.approx(0.5)
    assert res.objective_score_given_valid == pytest.approx(0.7)
    assert res.objective_score_e2e == pytest.approx(0.35)
    # Exact EOT = (0.8 + 0.6) / 2.0 = 0.70 (NOT valid_ops * s_e2e = 1.0 * 0.35 = 0.35!).
    assert res.effective_outcome_per_sec == pytest.approx(0.70)
    assert res.effective_outcome_per_sec == pytest.approx(res.valid_outputs_per_sec * res.objective_score_given_valid)
    assert res.effective_outcome_per_sec == pytest.approx(res.raw_items_per_sec * res.objective_score_e2e)

    corp = compute_corpus_outcome_metrics(n_items=100, n_valid=80, corpus_score_given_valid=0.85, wall_sec=4.0)
    assert corp.objective_score_e2e == pytest.approx(0.68)
    assert corp.effective_outcome_per_sec == pytest.approx((80 / 4.0) * 0.85)
    assert corp.effective_outcome_per_sec == pytest.approx((100 / 4.0) * 0.68)


def test_paired_se_and_two_gate_promotion_contract() -> None:
    rng = np.random.default_rng(7)
    base_items = rng.uniform(0.3, 0.95, size=200)
    # Tightly correlated candidate (+0.002 shift with tiny noise)
    cand_items = np.clip(base_items + 0.002 + rng.normal(0.0, 0.001, size=200), 0.0, 1.0)
    paired = compute_paired_se(base_items, cand_items)
    # Closed-form check: sqrt(sum((d - mean)^2) / (N*(N-1)))
    diff = cand_items - base_items
    expected_se = float(np.sqrt(np.sum((diff - diff.mean()) ** 2) / (200 * 199)))
    assert paired["se_paired"] == pytest.approx(expected_se, rel=1e-12)
    assert paired["se_paired"] < 0.001

    base_rec = {
        "objective_score_e2e": 0.850,
        "effective_outcome_per_sec": 10.0,
        "diagnostics": {"mask_fallback_rate": 0.001, "repeat_loop_count": 0},
        "memory_4bucket_gb": {"combined_with_model_mapped_gb": 12.0},
    }
    # Lossless PASS
    cand_pass = {
        "objective_score_e2e": 0.849,
        "effective_outcome_per_sec": 10.5,
        "diagnostics": {"mask_fallback_rate": 0.001, "repeat_loop_count": 0},
        "memory_4bucket_gb": {"combined_with_model_mapped_gb": 12.5},
    }
    g_pass = evaluate_promotion_gates(
        base_rec, cand_pass, profile="lossless", min_eot_ratio=1.03, host_mem_gb=48.0,
        base_effective_scores=[0.85, 0.85], cand_effective_scores=[0.849, 0.849],
    )
    assert g_pass.verdict == "PASS"

    # Lossless FAIL on repeat loop
    cand_loop = dict(cand_pass, diagnostics={"mask_fallback_rate": 0.001, "repeat_loop_count": 1})
    assert evaluate_promotion_gates(base_rec, cand_loop, profile="lossless", host_mem_gb=48.0).verdict == "FAIL"

    # Quantized PASS within -1.0 pp & fallback <= max(0.005, 2*base)
    cand_q_ok = {
        "objective_score_e2e": 0.842,
        "effective_outcome_per_sec": 12.0,
        "diagnostics": {"mask_fallback_rate": 0.004, "repeat_loop_count": 0},
        "memory_4bucket_gb": {"combined_with_model_mapped_gb": 10.0},
    }
    assert evaluate_promotion_gates(base_rec, cand_q_ok, profile="quantized", host_mem_gb=48.0).verdict == "PASS"

    # Quantized FAIL on mask_fallback_rate explosion (grammar-masked collapse!)
    cand_q_fb = dict(cand_q_ok, diagnostics={"mask_fallback_rate": 0.025, "repeat_loop_count": 0})
    g_fb = evaluate_promotion_gates(base_rec, cand_q_fb, profile="quantized", host_mem_gb=48.0)
    assert g_fb.verdict == "FAIL" and not g_fb.gate1_quality_pass

    # Memory Gate FAIL (> 80% of 24 GB = 19.2 GB)
    cand_oom = dict(cand_q_ok, memory_4bucket_gb={"combined_with_model_mapped_gb": 19.5})
    g_oom = evaluate_promotion_gates(base_rec, cand_oom, profile="quantized", host_mem_gb=24.0)
    assert g_oom.verdict == "FAIL" and not g_oom.gate2_memory_pass

    mem_ok, ceil_gb, _, _ = evaluate_memory_gate(
        {"combined_with_model_mapped_gb": 10.0}, host_mem_gb=48.0, device_guard_tripped=True
    )
    assert not mem_ok and ceil_gb == pytest.approx(38.4)


# ---------------------------------------------------------------------------
# 3. Category 1: Retrieval, Stable Tie-Breaking, MRL Grid & LegalBench Spans
# ---------------------------------------------------------------------------


def test_lossless_gate_uses_fixed_tolerance_and_requires_paired_evidence() -> None:
    base = {"objective_score_e2e": 0.5, "effective_outcome_per_sec": 1.0, "n_items": 4}
    cand = dict(base, effective_outcome_per_sec=2.0)

    def gate(b, c, **kwargs):
        return evaluate_promotion_gates(base, cand, base_effective_scores=b, cand_effective_scores=c, **kwargs)

    wide = gate([0, 1, 0, 1], [1, 0, 1, 0])
    assert wide.quality_floor == -0.003
    assert wide.verdict == wide.quality_status == "UNRESOLVED"
    assert wide.ci95_low < wide.quality_floor < wide.ci95_high
    assert wide.n_paired == 4
    for b, c in ((None, None), ([0.5], [0.5]), ([0.5] * 2, [0.5] * 2)):
        unknown = gate(b, c)
        assert unknown.quality_status == "UNRESOLVED" and unknown.ci95_low is None
    assert gate([0, 1, 0, 1], [0, 1, 0, 1]).verdict == "PASS"
    cand["objective_score_e2e"] = 0.497
    assert gate([0.5] * 4, [0.497] * 4).verdict == "PASS"
    cand["objective_score_e2e"] = 0.495
    assert gate([0.5] * 4, [0.495] * 4).quality_status == "FAIL"
    assert gate([0.5] * 4, [0.495] * 4, lossless_tolerance=0.01).verdict == "PASS"

    # Mean-mismatch between per_item_effective_scores and objective_score_e2e reports an explicit diagnostic reason.
    bad_base = {
        "objective_score_e2e": 0.5,
        "effective_outcome_per_sec": 1.0,
        "n_items": 4,
        "per_item_effective_scores": [0.8, 0.8, 0.8, 0.8],
    }
    good_cand = {
        "objective_score_e2e": 0.5,
        "effective_outcome_per_sec": 2.0,
        "n_items": 4,
        "per_item_effective_scores": [0.5, 0.5, 0.5, 0.5],
    }
    mismatch = evaluate_promotion_gates(bad_base, good_cand, profile="lossless")
    assert mismatch.verdict == mismatch.quality_status == "UNRESOLVED"
    assert mismatch.n_paired == 0 and mismatch.ci95_low is None
    assert any("baseline paired item scores mean (0.800000) disagrees with objective_score_e2e (0.500000)" in r for r in mismatch.reasons)
    assert not any("complete paired scores for at least two items" in r for r in mismatch.reasons)

    mismatch_both = evaluate_promotion_gates(
        bad_base,
        dict(good_cand, per_item_effective_scores=[0.2, 0.2, 0.2, 0.2]),
        profile="lossless",
    )
    joined = " | ".join(mismatch_both.reasons)
    assert "baseline paired item scores mean (0.800000) disagrees with objective_score_e2e (0.500000)" in joined
    assert "candidate paired item scores mean (0.200000) disagrees with objective_score_e2e (0.500000)" in joined

    mismatch_quant = evaluate_promotion_gates(bad_base, good_cand, profile="quantized")
    assert mismatch_quant.verdict == "PASS"
    assert any("disagrees with objective_score_e2e" in r for r in mismatch_quant.reasons)


def test_retrieval_coverage_blocks_promotion_of_partial_historical_rows() -> None:
    complete = {"category": 1, "n_items": 325, "n_valid": 325, "objective_score_e2e": 1.0,
                "effective_outcome_per_sec": 1.0}
    partial = dict(complete, n_valid=150, gate_verdict="PASS")
    for base, candidate in ((partial, complete), (complete, partial)):
        result = evaluate_promotion_gates(base, candidate, profile="quantized")
        assert result.verdict == "FAIL" and result.retrieval_coverage_pass is False
        assert "150/325" in " ".join(result.reasons)
    assert evaluate_promotion_gates(complete, complete, profile="quantized").verdict == "PASS"


def test_retrieval_ndcg_mrr_recall_stable_ties_and_mrl_grid() -> None:
    # 3 queries (q3 has empty qrels and must be skipped), 4 docs (d1 and d2 tie identically for q1).
    q_ids = ["q1", "q2", "q_empty"]
    d_ids = ["d0", "d1", "d2", "d3"]
    q_vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    d_vecs = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],  # d0: sim 0 with q1
            [1.0, 0.0, 0.0, 0.0],  # d1: sim 1 with q1 (wins tie over d2 via mergesort!)
            [1.0, 0.0, 0.0, 0.0],  # d2: sim 1 with q1
            [0.0, 1.0, 0.0, 0.0],  # d3: sim 1 with q2
        ],
        dtype=np.float32,
    )
    qrels = {
        "q1": {"d2": 1.0},  # d1 comes first (rank 1, rel 0), d2 at rank 2 (rel 1) -> DCG = 1/log2(3)
        "q2": {"d3": 2.0},  # d3 at rank 1 (rel 2) -> nDCG = 1.0
        "q_empty": {},
    }
    res = evaluate_retrieval_rankings(q_ids, q_vecs, d_ids, d_vecs, qrels, k=10)
    assert res["n_queries"] == 2
    expected_q1_ndcg = dcg_at_k([0.0, 1.0], 10) / dcg_at_k([1.0], 10)
    assert res["per_query_ndcg"][0] == pytest.approx(expected_q1_ndcg, rel=1e-9)
    assert res["per_query_mrr"][0] == pytest.approx(0.5)
    assert res["per_query_ndcg"][1] == pytest.approx(1.0)
    assert res["recall@10"] == pytest.approx(1.0)

    # Non-unit-norm / zero-norm / NaN vector detection
    bad_vecs = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 0.0], [np.nan, 0.0]], dtype=np.float32)
    assert check_embedding_validity(bad_vecs).tolist() == [True, False, False, False]
    assert check_embedding_validity(bad_vecs, expect_unit_norm=False).tolist() == [True, True, False, False]

    # Zero-recompute MRL {128, 256, 512, max} x {f32, f16, int8} grid (both sym_int8 and unnormalized native_tanh_int8)
    rng = np.random.default_rng(11)
    q_raw = rng.standard_normal((12, 768)).astype(np.float32) * 1.5
    d_raw = np.vstack([q_raw, rng.standard_normal((28, 768)).astype(np.float32) * 1.5])
    q_big = q_raw / np.linalg.norm(q_raw, axis=1, keepdims=True)
    d_big = d_raw / np.linalg.norm(d_raw, axis=1, keepdims=True)
    big_qrels = {f"q{i}": {f"d{i}": 1.0} for i in range(12)}

    # Guard: native_tanh_int8 MUST reject pre_normalized=True vectors!
    with pytest.raises(ValueError, match="native_tanh_int8"):
        project_mrl_dtype(q_big, dim=128, dtype_mode="int8", int8_mode="native_tanh_int8", pre_normalized=True)

    # Exact bit-for-bit parity with fast-pplx clip(rint(tanh(x[:, :dim]) * 127), -128, 127)
    proj_i8 = project_mrl_dtype(q_raw, dim=128, dtype_mode="int8", int8_mode="native_tanh_int8", pre_normalized=False)
    ref_i8 = np.clip(np.rint(np.tanh(q_raw[:, :128].astype(np.float64)) * 127.0), -128.0, 127.0).astype(np.int8).astype(np.float64)
    ref_i8 /= np.linalg.norm(ref_i8, axis=1, keepdims=True)
    assert np.allclose(proj_i8, ref_i8, atol=1e-12)

    grid_sym = evaluate_mrl_dtype_grid(
        [f"q{i}" for i in range(12)],
        q_big,
        [f"d{i}" for i in range(40)],
        d_big,
        big_qrels,
        dims=(128, 256, 512, "max"),
        dtypes=("f32", "f16", "int8"),
        int8_mode="sym_int8",
        pre_normalized=True,
        k=10,
    )
    assert len(grid_sym["cells"]) == 12
    assert grid_sym["cells"]["d768_f32"]["ndcg@10"] == pytest.approx(1.0)

    grid_tanh = evaluate_mrl_dtype_grid(
        [f"q{i}" for i in range(12)],
        q_raw,
        [f"d{i}" for i in range(40)],
        d_raw,
        big_qrels,
        dims=(128, 256, 512, "max"),
        dtypes=("f32", "f16", "int8"),
        int8_mode="native_tanh_int8",
        pre_normalized=False,
        k=10,
    )
    assert len(grid_tanh["cells"]) == 12
    assert grid_tanh["cells"]["d768_f32"]["ndcg@10"] == pytest.approx(1.0)
    assert grid_tanh["mrl_128_int8_delta_ndcg@10"] is not None


def test_pplx_benchmark_windows_restore_source_rows_and_refuse_partial_batches() -> None:
    from fast_shared.outcome_eval.retrieval import collect_pplx_window_vectors, plan_pplx_windows

    docs = [["Header", "first", "second", "third"], [], ["short"]]
    windows = plan_pplx_windows(docs, 600, lambda text: 300 if text != "Header" else 20)
    assert [(w.doc_index, w.has_anchor, w.chunks) for w in windows] == [
        (0, False, ["Header", "first"]), (0, True, ["Header", "second"]),
        (0, True, ["Header", "third"]), (2, False, ["short"]),
    ]
    values = [np.array([[1], [2]]), np.array([[10], [3]]), np.array([[11], [4]]), np.array([[5]])]
    restored = collect_pplx_window_vectors(windows, values, len(docs))
    assert restored[0][:, 0].tolist() == [1, 2, 3, 4]
    assert restored[1].shape == (0, 1) and restored[2][:, 0].tolist() == [5]
    # Infer non-1024 embedding width (e.g. 768-d) for empty docs, falling back to 1024 only when all docs are empty.
    values_768 = [
        np.ones((2, 768), dtype=np.float32),
        np.ones((2, 768), dtype=np.float32) * 2.0,
        np.ones((2, 768), dtype=np.float32) * 3.0,
        np.ones((1, 768), dtype=np.float32) * 4.0,
    ]
    restored_768 = collect_pplx_window_vectors(windows, values_768, len(docs))
    assert restored_768[0].shape == (4, 768)
    assert restored_768[1].shape == (0, 768) and restored_768[1].dtype == np.float32
    assert restored_768[2].shape == (1, 768)
    all_empty = collect_pplx_window_vectors([], [], 2)
    assert [m.shape for m in all_empty] == [(0, 1024), (0, 1024)]
    with pytest.raises(ValueError):
        collect_pplx_window_vectors(windows, values[1:], len(docs))
    with pytest.raises(ValueError, match="contextual chunk vectors"):
        collect_pplx_window_vectors(windows, [values[0][:1], *values[1:]], len(docs))


def test_retrieval_and_legalbench_reject_nan_corpus_and_chunk_embeddings() -> None:
    # Clean unit-norm queries vs corrupted (all-NaN or partially-NaN) corpus MUST fail validity (0 valid queries!).
    q_vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    d_nan = np.full((3, 2), np.nan, dtype=np.float32)
    qrels = {"q0": {"d0": 1.0}, "q1": {"d1": 1.0}}
    r_all_nan = evaluate_retrieval_rankings(["q0", "q1"], q_vecs, ["d0", "d1", "d2"], d_nan, qrels, k=10)
    assert r_all_nan["n_valid_queries"] == 0
    assert r_all_nan["per_query_valid"] == [False, False]
    assert r_all_nan["ndcg@10"] == pytest.approx(0.0)
    out_of_scope = evaluate_retrieval_rankings(["q0", "q1"], q_vecs, ["d0", "other"], q_vecs, qrels)
    assert out_of_scope["per_query_valid"] == [True, False]
    empty_corpus = evaluate_retrieval_rankings(["q0", "q1"], q_vecs, [], q_vecs[:0], qrels)
    assert empty_corpus["n_queries"] == 2 and empty_corpus["per_query_valid"] == [False, False]

    # Even a single NaN document corrupts the ranking matrix and invalidates queries.
    d_one_nan = np.array([[1.0, 0.0], [0.0, 1.0], [np.nan, 0.0]], dtype=np.float32)
    r_one_nan = evaluate_retrieval_rankings(["q0", "q1"], q_vecs, ["d0", "d1", "d2"], d_one_nan, qrels, k=10)
    assert r_one_nan["n_valid_queries"] == 0
    assert r_one_nan["per_query_valid"] == [False, False]
    assert r_one_nan["ndcg@10"] == pytest.approx(0.0)

    # LegalBench-RAG corrupted chunk embeddings MUST also invalidate all queries.
    chunks = chunk_document_char_spans("doc_nan", "Alpha clause text here " * 20, chunk_chars=128, overlap_chars=0)
    lb_q = [{"id": "q0", "query": "Alpha", "gold_spans": [("doc_nan", 0, 20)]}]
    c_nan = np.full((len(chunks), 2), np.nan, dtype=np.float32)
    r_lb_nan = evaluate_legalbench_spans(lb_q, chunks, q_vecs[:1], c_nan, k=10)
    assert r_lb_nan["n_valid_queries"] == 0
    assert r_lb_nan["per_query_valid"] == [False]
    assert r_lb_nan["span_ndcg@10"] == pytest.approx(0.0)
    wrong_document = [dict(lb_q[0], gold_spans=[("absent_document", 0, 20)])]
    valid_chunks = np.tile(q_vecs[0], (len(chunks), 1))
    assert evaluate_legalbench_spans(wrong_document, chunks, q_vecs[:1], valid_chunks)["per_query_valid"] == [False]
    no_chunks = evaluate_legalbench_spans(lb_q, [], q_vecs[:1], q_vecs[:0])
    assert no_chunks["n_queries"] == 1 and no_chunks["per_query_valid"] == [False]

    # project_mrl_dtype preserves non-finite rows cleanly without int8 RuntimeWarning.
    p_nan = project_mrl_dtype(np.array([[1.0, 2.0], [np.nan, 0.5]], dtype=np.float32), dim=2, dtype_mode="int8", int8_mode="sym_int8")
    assert check_embedding_validity(p_nan, expect_unit_norm=False).tolist() == [True, False]


def test_legalbench_span_ndcg_and_contextual_lift() -> None:
    doc_a = ("Alpha Party NDA boilerplate clause. " * 20) + "UNIQUE_SECRET_CLAUSE_CARDLYTICS " + ("End terms. " * 20)
    chunks = chunk_document_char_spans("doc_a", doc_a, chunk_chars=256, overlap_chars=0)
    assert len(chunks) >= 3
    idx_secret = doc_a.index("UNIQUE_SECRET_CLAUSE_CARDLYTICS")
    gold_span = (idx_secret, idx_secret + len("UNIQUE_SECRET_CLAUSE_CARDLYTICS"))
    assert merge_char_spans([(10, 25), (20, 40), (50, 60)]) == [(10, 40), (50, 60)]

    queries = [{"id": "q0", "query": "Find unique clause", "gold_spans": [("doc_a", gold_span[0], gold_span[1])]}]
    target_ci = next(i for i, ch in enumerate(chunks) if ch.start_char <= gold_span[0] < ch.end_char)

    # Isolated places target chunk at rank 2; contextual places it at rank 1.
    q_vec = np.array([[1.0, 0.0]], dtype=np.float32)
    iso_vecs = np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (len(chunks), 1))
    iso_vecs[0] = [1.0, 0.0]  # wrong boilerplate chunk ranked #1
    iso_vecs[target_ci] = [0.70710678, 0.70710678]  # target ranked #2

    ctx_vecs = np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (len(chunks), 1))
    ctx_vecs[target_ci] = [1.0, 0.0]  # target ranked #1!

    r_iso = evaluate_legalbench_spans(queries, chunks, q_vec, iso_vecs, k=10)
    r_ctx = evaluate_legalbench_spans(queries, chunks, q_vec, ctx_vecs, k=10)
    lift = compute_contextual_lift(r_iso, r_ctx, k=10)
    assert r_ctx["span_ndcg@10"] == pytest.approx(1.0)
    assert r_ctx["char_recall@10"] == pytest.approx(1.0)
    assert lift["contextual_delta_ndcg@10"] > 0.25


# ---------------------------------------------------------------------------
# 4. Category 2: SciPy-Free AUROC/DeLong/ECE, CLINC150 2-Stage & RewardBench-2
# ---------------------------------------------------------------------------


def test_scipy_free_auroc_ties_delong_brier_ece_and_ragtruth() -> None:
    assert compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert compute_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    # Tied middle pair: pairs = (0.1<0.5:1), (0.1<0.9:1), (0.5==0.5:0.5), (0.5<0.9:1) => 3.5 / 4 = 0.875
    assert compute_auroc([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9]) == pytest.approx(0.875)

    # Exact verification of fast O((m+n)log(m+n)) DeLong SE against O(m*n) textbook definition
    labels = [0, 1, 0, 1, 1, 0, 1, 0, 0, 1]
    scores = [0.2, 0.8, 0.5, 0.5, 0.9, 0.1, 0.7, 0.4, 0.3, 0.6]
    se_fast = compute_auroc_delong_se(labels, scores)
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    v10 = np.array([np.mean([(1.0 if p > n else (0.5 if p == n else 0.0)) for n in neg]) for p in pos])
    v01 = np.array([np.mean([(1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos]) for n in neg])
    se_ref = float(np.sqrt(np.var(v10, ddof=1) / len(pos) + np.var(v01, ddof=1) / len(neg)))
    assert se_fast == pytest.approx(se_ref, rel=1e-12)

    assert compute_binary_macro_f1([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])["macro_f1"] == pytest.approx(1.0)
    assert compute_brier_score([0, 1], [0.0, 1.0]) == pytest.approx(0.0)
    assert compute_brier_score([0, 1], [0.5, 0.5]) == pytest.approx(0.25)
    assert compute_ece([0, 1], [0.0, 1.0], n_bins=15) == pytest.approx(0.0)
    assert compute_ece([0, 0], [1.0, 1.0], n_bins=15) == pytest.approx(1.0)
    assert compute_multiclass_nll([0, 1], [[1.0, 0.0], [0.0, 1.0]]) == pytest.approx(0.0)
    assert check_probability_validity([[0.2, 0.8], [0.5, 0.6], [float("nan"), 1.0]]) == [True, False, False]

    rt_items = [{"id": str(i), "is_faithful": bool(y)} for i, y in enumerate(labels)]
    r_rt = evaluate_ragtruth_noul(rt_items, scores, token_counts=[128] * 5 + [768] * 5)
    assert "le_512" in r_rt["length_slices"] and "gt_512" in r_rt["length_slices"]


def test_clinc150_two_stage_and_rewardbench2_tie_breaking() -> None:
    assert len(CLINC150_DOMAINS) == 10
    assert all(len(v) == 15 for v in CLINC150_DOMAINS.values())
    assert len(CLINC150_INTENT_TO_DOMAIN) == 151

    # Verify concise stage-1 (K=11) and stage-2 (K=15) criteria stay compact for Laya head_max_len=192
    q1 = build_clinc_stage1_qdef()
    assert len(q1["criteria"]) == 11
    q2 = build_clinc_stage2_qdef("banking")
    assert len(q2["criteria"]) == 15

    # Verify Banking77 8-cluster partition covers all 77 labels cleanly
    clusters = partition_banking77_clusters([f"intent_{i}" for i in range(77)], n_clusters=8)
    assert len(clusters) == 8 and sum(len(c) for c in clusters) == 77 and max(len(c) for c in clusters) <= 10

    items = [
        {"id": "0", "domain": "banking", "intent_name": "balance", "is_oos": False},
        {"id": "1", "domain": "out_of_scope", "intent_name": "oos", "is_oos": True},
        {"id": "2", "domain": "travel", "intent_name": "book_flight", "is_oos": False},
    ]
    p1_bank = [0.9] + [0.01] * 10
    p1_oos = [0.01] * 10 + [0.9]
    p1_travel = [0.01] * 11
    p1_travel[CLINC_STAGE1_DOMAINS.index("travel")] = 0.9
    p2_bank = [0.0] * 15
    p2_bank[CLINC150_DOMAINS["banking"].index("balance")] = 1.0
    p2_travel_wrong = [0.0] * 15
    p2_travel_wrong[CLINC150_DOMAINS["travel"].index("book_hotel")] = 1.0

    r_cl = evaluate_clinc_two_stage(
        items,
        [p1_bank, p1_oos, p1_travel],
        [("banking", p2_bank), None, ("travel", p2_travel_wrong)],
    )
    assert r_cl["stage1_domain_acc"] == pytest.approx(1.0)
    assert r_cl["end_to_end_151_acc"] == pytest.approx(2.0 / 3.0)
    assert r_cl["oos_auroc"] == pytest.approx(1.0)

    # RewardBench-2 continuous expectation + FP16 saturated softmax tie-break via pre-softmax raw logits!
    er, tr = expected_reward_score([0.0, 0.0, 0.0, 0.0, 1.0], raw_logits=[0.0, 0.0, 0.0, 1.0, 12.0])
    assert er == pytest.approx(4.0)
    rb_items = [
        {"id": "0", "subset": "Factuality", "gold_idx": 2},
        {"id": "1", "subset": "Math", "gold_idx": 1},
    ]
    # Prompt 0: candidates 0 and 2 both saturate FP16 softmax to [0,0,0,0,1], but candidate 2 has higher raw logit!
    probs_0 = [
        [0.0, 0.0, 0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
    ]
    logits_0 = [
        [0.0, 0.0, 0.0, 1.0, 10.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 15.0],  # gold_idx=2 wins exact tie!
        [5.0, 0.0, 0.0, 0.0, 0.0],
    ]
    probs_1 = [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.2, 0.8],  # gold_idx=1 wins continuous R=3.8
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
    ]
    r_rb = evaluate_reward_bench_2(rb_items, [probs_0, probs_1], [logits_0, None])
    assert r_rb["macro_best_of_4_acc"] == pytest.approx(1.0)


def test_decision_metrics_expose_base_rate_and_trivial_answers() -> None:
    from fast_shared.outcome_eval.decisions import compute_grouped_auroc, oof_group_prior_scores

    # Two task types with different faithful rates; a score that only encodes task type ranks perfectly pooled
    # but is at chance inside each task.
    items = []
    for i in range(40):
        task = "A" if i < 20 else "B"
        faithful = (i % 10 < 2) if task == "A" else (i % 10 < 8)
        items.append({"id": str(i), "task_type": task, "is_faithful": faithful, "output": "x" * (10 + i % 3)})
    task_only = [0.2 if it["task_type"] == "A" else 0.8 for it in items]
    r = evaluate_ragtruth_noul(items, task_only)
    assert r["auroc"] > 0.75
    assert r["per_task"]["per_group"]["A"]["auroc"] == pytest.approx(0.5)
    assert r["per_task"]["macro_auroc"] == pytest.approx(0.5)
    # Out-of-fold (index mod 5) so it can sit below the in-sample prior; it must still beat chance clearly.
    assert r["no_reading_reference"]["task_prior_oof_auroc"] > 0.6
    assert r["trivial"]["trivial_answer"] == "always_faithful"
    assert r["trivial"]["trivial_correct"] == pytest.approx(sum(1 for it in items if it["is_faithful"]))
    prior = oof_group_prior_scores([it["is_faithful"] for it in items], [it["task_type"] for it in items])
    assert len(prior) == 40 and all(0.0 <= p <= 1.0 for p in prior)
    assert compute_grouped_auroc([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], ["a", "a", "b", "b"])["macro_auroc"] == pytest.approx(1.0)

    cl_items = [
        {"id": "0", "domain": "out_of_scope", "intent_name": "oos", "is_oos": True},
        {"id": "1", "domain": "banking", "intent_name": "balance", "is_oos": False},
    ]
    p_oos = [0.01] * 10 + [0.9]
    r_cl = evaluate_clinc_two_stage(cl_items, [p_oos, p_oos], [None, None])
    assert r_cl["trivial"]["trivial_correct"] == pytest.approx(1.0)
    assert r_cl["trivial"]["correct_over_trivial"] == pytest.approx(0.0)

    rb_items = [
        {"id": "0", "subset": "Focus", "gold_idx": 1, "candidates": ["long " * 9, "short", "long " * 5, "long " * 7]},
        {"id": "1", "subset": "Focus", "gold_idx": 0, "candidates": ["long " * 9, "short", "long " * 5, "long " * 7]},
    ]
    flat = [[0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]]
    r_rb = evaluate_reward_bench_2(rb_items, [flat, flat], None)
    assert r_rb["trivial"]["pick_shortest"]["trivial_correct"] == pytest.approx(1.0)
    assert r_rb["trivial"]["chance"]["trivial_correct"] == pytest.approx(0.5)
    assert r_rb["trivial"]["pick_shortest_subset_accuracy"]["Focus"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 5. Category 3: 83 IFEval+IFBench Verifiers, MMLU-Redux, MATH-500, Repeat Loops
# ---------------------------------------------------------------------------


def test_83_if_verifiers_and_loose_vs_strict_evaluation() -> None:
    assert len(INSTRUCTION_VERIFIERS) == 83
    assert len(split_sentences("Dr. Smith wrote 3.14 notes. Really?! Yes!")) == 3

    # Representative IFEval checks
    assert verify_instruction("detectable_format:json_format", '{"a": 1}')
    assert not verify_instruction("detectable_format:json_format", "not json")
    assert verify_instruction("detectable_format:title", "Intro <<My Title>> body")
    assert verify_instruction("punctuation:no_comma", "Hello world without punctuation")
    assert not verify_instruction("punctuation:no_comma", "Hello, world")
    assert verify_instruction("keywords:forbidden_words", "Clean text", {"forbidden_words": ["banned"]})
    assert not verify_instruction("keywords:forbidden_words", "Has banned word", {"forbidden_words": ["banned"]})
    assert verify_instruction("language:response_language", "Bonjour, le chat est dans la maison pour nous.", {"language": "fr"})
    # Loose strips intro line so startend/quotation passes loosely even when strict fails
    assert not verify_instruction("startend:quotation", 'Sure!\n"Quoted response"', loose=False)
    assert verify_instruction("startend:quotation", 'Sure!\n"Quoted response"', loose=True)

    # Representative IFBench checks
    assert verify_instruction("count:conjunctions", "for and nor but or yet", {"small_n": 5})
    assert verify_instruction("count:punctuation", "Wait, stop; look: go-now. Really? Yes! What?!")
    assert not verify_instruction("count:punctuation", "No interrobang or semicolon here.")
    assert verify_instruction("count:word_count_range", "one two three four", {"min_words": 3, "max_words": 5})
    assert verify_instruction("custom:multiples", "14, 21, 28, 35, 42, 49")
    assert not verify_instruction("custom:multiples", "7, 14, 21, 28, 35, 42, 49")
    assert verify_instruction("custom:date_format_list", "1796-04-12, 1805-12-02, 1815-06-18")
    assert verify_instruction("format:parentheses", "a (b [c {d (e [f])}])")
    assert not verify_instruction("format:parentheses", "a (b [c])")
    assert verify_instruction("format:no_whitespace", "NoSpacesHere123")
    assert verify_instruction("format:output_template", "My Answer: x My Conclusion: y Future Outlook: z")
    assert verify_instruction("format:options", "maybe", {"options": "yes/no/maybe"})
    assert verify_instruction("format:sub-bullets", "* Main\n  - Sub\n* Next\n  - Sub2")
    assert verify_instruction("repeat:repeat_span", "code and theory behind", {"prompt_to_repeat": "explain the context, code and theory behind the paper", "n_start": 3, "n_end": 6})
    assert verify_instruction("repeat:repeat_change", "Create a script now", {"prompt_to_repeat": "Write a script now"})
    assert verify_instruction("sentence:increment", "One. Two three four. Five six seven eight nine.", {"small_n": 2})
    assert verify_instruction("words:alphabet", "Apple banana cherry date")
    assert verify_instruction("words:last_first", "Cats sleep. Sleep helps.")
    assert verify_instruction("words:prime_lengths", "to cat apple")
    assert not verify_instruction("words:prime_lengths", "to cat four")
    assert verify_instruction("words:words_position", "The vibrant sky stays vibrant today", {"keyword": "vibrant"})

    # Full IF evaluator + repeat loop invalidation
    items = [
        {"id": "0", "prompt": "p0", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        {"id": "1", "prompt": "p1", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
    ]
    loop_txt = " ".join(["loop token drift error"] * 12)
    r_if = evaluate_instruction_following(items, ["Clean output without commas", loop_txt])
    assert r_if["prompt_strict_acc"] == pytest.approx(0.5)
    assert r_if["repeat_loop_count"] == 1
    assert r_if["per_item_valid"] == [True, False]


def test_mmlu_math500_livebench_and_repeat_4gram_rate() -> None:
    assert repeat_4gram_rate("This is a completely normal varied technical paragraph with distinct words.") == 0.0
    assert repeat_4gram_rate("alpha beta gamma delta " * 8) > 0.8
    ok_loop, rate_loop = check_chat_validity("a b c d " * 10, finish_reason="stop")
    assert not ok_loop and rate_loop > 0.5
    ok_len, _ = check_chat_validity("short valid text", finish_reason="length")
    assert not ok_len

    assert extract_mmlu_choice("Answer: C") == "C"
    assert extract_mmlu_choice("Therefore the answer is \\boxed{B}.") == "B"
    assert extract_mmlu_choice("D. Mitochondria") == "D"
    assert extract_mmlu_choice("Either A or B might be true") is None
    r_mm = evaluate_mmlu_redux(
        [{"id": "0", "subject": "algebra", "answer_letter": "B"}],
        ["Answer: B"],
    )
    assert r_mm["exact_accuracy"] == pytest.approx(1.0)

    # Nested-brace \boxed{} + canonical equivalence
    sol = r"Step 1... Therefore the final value is \boxed{\frac{1 + \sqrt{4}}{3}}."
    assert extract_boxed_answer(sol) == r"\frac{1 + \sqrt{4}}{3}"
    assert math_answers_equivalent(extract_boxed_answer(sol), "1")
    assert math_answers_equivalent(r"\dfrac{2}{4}", "0.5")
    assert math_answers_equivalent(r"2x + 3", r"3 + 2\cdot x")
    assert math_answers_equivalent(r"(1, \frac{4}{2})", "(1, 2)")
    assert not math_answers_equivalent("[-1, 3)", "(-1, 3]")
    r_math = evaluate_math_500([{"id": "m0", "answer": r"\frac{1}{2}", "level": 3}], [r"So $\boxed{0.5}$."])
    assert r_math["verified_accuracy"] == pytest.approx(1.0)

    r_lb = evaluate_livebench_reasoning(
        [{"id": "lb0", "task": "zebra_puzzle", "ground_truth": "1, filmmaking, journalist"}],
        ["Reasoning...\n**1, filmmaking, journalist**"],
    )
    assert r_lb["verified_accuracy"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 6. Category 4: Rectangular Hungarian, Grounded Field-F1, BFCL v3 & llguidance
# ---------------------------------------------------------------------------


def test_rectangular_hungarian_matches_brute_force_optimum() -> None:
    rng = np.random.default_rng(123)
    for shape in ((4, 4), (3, 5), (5, 3), (1, 4), (4, 1), (3, 3)):
        mat = rng.uniform(0.0, 1.0, size=shape)
        r_ind, c_ind = linear_sum_assignment_max(mat)
        got = float(np.sum(mat[r_ind, c_ind]))
        # Exact brute-force check over all injections of smaller side into larger side
        n_r, n_c = shape
        best = -1.0
        if n_r <= n_c:
            for perm in itertools.permutations(range(n_c), n_r):
                best = max(best, sum(float(mat[r, perm[r]]) for r in range(n_r)))
        else:
            for perm in itertools.permutations(range(n_r), n_c):
                best = max(best, sum(float(mat[perm[c], c]) for c in range(n_c)))
        assert got == pytest.approx(best, abs=1e-12)

    r0, c0 = hungarian_min_cost(np.zeros((0, 3)))
    assert r0.size == 0 and c0.size == 0


def test_grounded_field_f1_penalizes_hallucinated_nulls_and_matches_unordered_arrays() -> None:
    schema = {
        "type": "object",
        "properties": {
            "customer": {"type": "string"},
            "renewal_date": {"type": "string", "format": "date"},
            "amount": {"type": "number"},
            "optional_note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "line_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
                    "required": ["sku", "qty"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["customer", "renewal_date", "amount", "optional_note", "line_items"],
        "additionalProperties": False,
    }
    gold = {
        "customer": "Jan Nowicki",
        "renewal_date": "2025-01-15",
        "amount": 120.50,
        "optional_note": None,
        "line_items": [{"sku": "A1", "qty": 2}, {"sku": "B2", "qty": 5}],
    }
    # Reordered array + normalized ISO date + float within 1e-5 => 1.0!
    pred_exact = {
        "customer": "  jan   nowicki ",
        "renewal_date": "2025/01/15",
        "amount": 120.500001,
        "optional_note": None,
        "line_items": [{"sku": "B2", "qty": 5}, {"sku": "A1", "qty": 2}],
    }
    assert grounded_field_f1(pred_exact, gold, schema) == pytest.approx(1.0)

    # Hallucinated non-null on gold null strictly penalizes score (4 exact + 1 hallucinated = 4/5 = 0.8)
    pred_halluc = dict(pred_exact, optional_note="Hallucinated clause")
    assert grounded_field_f1(pred_halluc, gold, schema) == pytest.approx(0.8)

    # Invalid schema immediately returns 0.0
    pred_bad_schema = dict(pred_exact, extra_illegal_key=123)
    assert grounded_field_f1(pred_bad_schema, gold, schema) == pytest.approx(0.0)

    r_ext = evaluate_structured_extraction(
        [{"id": "e0", "schema": schema, "extraction": gold}],
        [json.dumps(pred_exact)],
    )
    assert r_ext["grounded_field_f1"] == pytest.approx(1.0)
    assert r_ext["valid_schema_rate"] == pytest.approx(1.0)


def test_bfcl_v3_ast_parallel_abstention_and_jsonschemabench_compiler() -> None:
    fn_defs = [
        {
            "name": "calc_area",
            "parameters": {
                "type": "dict",
                "properties": {"base": {"type": "integer"}, "height": {"type": "integer"}, "unit": {"type": "string"}},
                "required": ["base", "height"],
            },
        },
        {
            "name": "get_weather",
            "parameters": {
                "type": "dict",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    ]
    bfcl_schema = build_bfcl_response_schema(fn_defs)
    # Explicit empty abstention branch MUST validate!
    assert validate_against_jsonschema({"tool_calls": []}, bfcl_schema)
    assert validate_against_jsonschema(
        {"tool_calls": [{"name": "calc_area", "arguments": {"base": 10, "height": 5}}]}, bfcl_schema
    )

    ok_p, calls_p = parse_bfcl_tool_calls('[get_weather(city="Boston"), calc_area(base=10, height=5)]')
    assert ok_p and len(calls_p) == 2
    gt_parallel = [
        {"calc_area": {"base": [10], "height": [5], "unit": ["units", ""]}},
        {"get_weather": {"city": ["Boston", "Boston, MA"]}},
    ]
    assert check_bfcl_ast_match(calls_p, gt_parallel, fn_defs, is_irrelevance=False)
    assert not check_bfcl_ast_match(calls_p, [], fn_defs, is_irrelevance=True)
    assert check_bfcl_ast_match([], [], fn_defs, is_irrelevance=True)

    r_bf = evaluate_bfcl_v3(
        [
            {"id": "pm0", "split": "parallel_multiple", "functions": fn_defs, "ground_truth": gt_parallel, "is_irrelevance": False},
            {"id": "ir0", "split": "irrelevance", "functions": fn_defs, "ground_truth": [], "is_irrelevance": True},
            {"id": "ir1", "split": "irrelevance", "functions": fn_defs, "ground_truth": [], "is_irrelevance": True},
        ],
        [
            json.dumps({"tool_calls": [{"name": "get_weather", "arguments": {"city": "Boston"}}, {"name": "calc_area", "arguments": {"base": 10, "height": 5}}]}),
            json.dumps({"tool_calls": []}),
            json.dumps({"tool_calls": [{"name": "get_weather", "arguments": {"city": "Boston"}}]}),  # hallucinated tool!
        ],
    )
    assert r_bf["overall_ast_acc"] == pytest.approx(2.0 / 3.0)
    assert r_bf["abstention_acc"] == pytest.approx(0.5)

    # Real llguidance compilation diagnostic on complex schemas ($ref, anyOf, additionalProperties: false, pattern)
    complex_schemas = [
        {
            "id": "s0",
            "subset": "Github_hard",
            "json_schema": json.dumps(
                {
                    "$defs": {"Tag": {"type": "string", "pattern": "^[a-z0-9-]+$"}},
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "tags": {"type": "array", "items": {"$ref": "#/$defs/Tag"}},
                        "mode": {"anyOf": [{"type": "string", "enum": ["fast", "parity"]}, {"type": "null"}]},
                    },
                    "required": ["name", "tags"],
                    "additionalProperties": False,
                }
            ),
        },
        {
            "id": "s1",
            "subset": "Kubernetes",
            "json_schema": json.dumps(bfcl_schema),
        },
    ]
    diag = evaluate_jsonschemabench_compiler(complex_schemas)
    assert diag["compiled_ok"] == 2
    assert diag["compile_success_rate"] == pytest.approx(1.0)
    assert diag["keyword_coverage"]["has_ref"]["compiled"] == 1
    assert diag["keyword_coverage"]["has_anyof"]["compiled"] == 2


# ---------------------------------------------------------------------------
# 7. CLI Harness Dry-Run & Offline Compare Subcommand
# ---------------------------------------------------------------------------


def test_benchmark_outcomes_cli_dry_run_and_compare(tmp_path: Path) -> None:
    script = _REPO_ROOT / "scripts" / "benchmark_outcomes.py"
    if not script.is_file():
        # Standalone fast-shared mirror: verify GateEvaluation serialization contract directly.
        ev = evaluate_promotion_gates(
            {"objective_score_e2e": 0.62, "effective_outcome_per_sec": 50.0},
            {"objective_score_e2e": 0.619, "effective_outcome_per_sec": 62.0},
            profile="quantized",
            min_eot_ratio=1.03,
        )
        assert ev.verdict == "PASS" and ev.eot_ratio == pytest.approx(1.24)
        return

    proc = subprocess.run(
        [sys.executable, str(script), "run", "--tier", "tier1", "--packages", "fast-bge-small", "--dry-run"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["dry_run"] is True
    assert plan["packages"] == ["fast-bge-small"]
    assert len(plan["dataset_lock_sha256"]) == 64

    base_p = tmp_path / "base.json"
    cand_p = tmp_path / "cand.json"
    base_doc = {
        "environment": {"mem_gb": 48},
        "results": [
            {
                "package": "fast-pplx",
                "category": 1,
                "config_label": "gpu",
                "benchmark": "NanoBEIR",
                "n_items": 20,
                "n_valid": 20,
                "objective_score_e2e": 0.620,
                "effective_outcome_per_sec": 50.0,
                "per_item_effective_scores": [0.62] * 20,
                "diagnostics": {"mask_fallback_rate": 0.0, "repeat_loop_count": 0},
                "memory_4bucket_gb": {"combined_with_model_mapped_gb": 2.5},
            }
        ],
    }
    cand_doc = {
        "environment": {"mem_gb": 48},
        "results": [
            {
                "package": "fast-pplx",
                "category": 1,
                "config_label": "hetero2",
                "benchmark": "NanoBEIR",
                "n_items": 20,
                "n_valid": 20,
                "objective_score_e2e": 0.619,
                "effective_outcome_per_sec": 62.0,
                "per_item_effective_scores": [0.619] * 20,
                "diagnostics": {"mask_fallback_rate": 0.0, "repeat_loop_count": 0},
                "memory_4bucket_gb": {"combined_with_model_mapped_gb": 2.8},
            }
        ],
    }
    base_p.write_text(json.dumps(base_doc), encoding="utf-8")
    cand_p.write_text(json.dumps(cand_doc), encoding="utf-8")
    cmp_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "compare",
            str(base_p),
            str(cand_p),
            "--gate-profile",
            "quantized",
            "--min-eot-ratio",
            "1.03",
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cmp_out = json.loads(cmp_proc.stdout)
    assert cmp_out["verdict"] == "PASS"
    assert cmp_out["comparisons"][0]["eot_ratio"] == pytest.approx(1.24)

    # Multi-config self-compare (Cat 2 Laya + Kev, Cat 4 llg_on + llg_off): ZERO key overwrites!
    multi_doc = {
        "environment": {"mem_gb": 48},
        "results": [
            {
                "package": "fast-decision-models",
                "category": 2,
                "config_label": "laya_ane",
                "benchmark": "RAGTruth+CLINC150+RewardBench2",
                "objective_score_e2e": 0.65,
                "effective_outcome_per_sec": 80.0,
                "per_item_effective_scores": [0.65] * 10,
                "diagnostics": {"backend": "laya-ane", "mask_fallback_rate": 0.0, "repeat_loop_count": 0},
                "memory_4bucket_gb": {"combined_with_model_mapped_gb": 2.0},
            },
            {
                "package": "fast-decision-models",
                "category": 2,
                "config_label": "kev_08b_w8",
                "benchmark": "RAGTruth+CLINC150+RewardBench2",
                "objective_score_e2e": 0.85,
                "effective_outcome_per_sec": 30.0,
                "per_item_effective_scores": [0.85] * 10,
                "diagnostics": {"backend": "kev-0.8b", "mask_fallback_rate": 0.0, "repeat_loop_count": 0},
                "memory_4bucket_gb": {"combined_with_model_mapped_gb": 3.0},
            },
            {
                "package": "fast-gemma4",
                "category": 4,
                "config_label": "fast_gemma4_llg_on",
                "benchmark": "LiquidAI+BFCL",
                "objective_score_e2e": 0.72,
                "effective_outcome_per_sec": 4.0,
                "per_item_effective_scores": [0.72] * 10,
                "diagnostics": {"llguidance": True, "mask_fallback_rate": 0.0, "repeat_loop_count": 0},
                "memory_4bucket_gb": {"combined_with_model_mapped_gb": 10.0},
            },
            {
                "package": "fast-gemma4",
                "category": 4,
                "config_label": "fast_gemma4_llg_off",
                "benchmark": "LiquidAI+BFCL",
                "objective_score_e2e": 0.68,
                "effective_outcome_per_sec": 3.8,
                "per_item_effective_scores": [0.68] * 10,
                "diagnostics": {"llguidance": False, "mask_fallback_rate": 0.0, "repeat_loop_count": 0},
                "memory_4bucket_gb": {"combined_with_model_mapped_gb": 10.0},
            },
        ],
    }
    multi_p = tmp_path / "multi.json"
    multi_p.write_text(json.dumps(multi_doc), encoding="utf-8")
    self_cmp = subprocess.run(
        [sys.executable, str(script), "compare", str(multi_p), str(multi_p)],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    self_out = json.loads(self_cmp.stdout)
    assert self_out["verdict"] == "PASS"
    assert len(self_out["comparisons"]) == 4
    for row in self_out["comparisons"]:
        assert row["baseline_label"] == row["candidate_label"]
        assert row["delta_objective_score_e2e"] == pytest.approx(0.0)

    # Disjoint reports MUST FAIL with exit code 1 (no vacuous PASS on empty comparisons!).
    disjoint_p = tmp_path / "disjoint.json"
    disjoint_p.write_text(json.dumps({"environment": {"mem_gb": 48}, "results": []}), encoding="utf-8")
    disj_proc = subprocess.run(
        [sys.executable, str(script), "compare", str(base_p), str(disjoint_p)],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert disj_proc.returncode == 1
    disj_out = json.loads(disj_proc.stdout)
    assert disj_out["verdict"] == "FAIL"
    assert disj_out["comparisons"] == []


def test_all_83_verifiers_safe_and_zero_forbidden_imports() -> None:
    import ast as py_ast

    sample = "Hello world. This is a sample sentence! Really? Maybe."
    for iid in sorted(INSTRUCTION_VERIFIERS):
        res_empty = verify_instruction(iid, "", {}, prompt="Sample prompt", loose=False)
        res_sample = verify_instruction(iid, sample, {}, prompt="Sample prompt", loose=True)
        assert isinstance(res_empty, bool) and isinstance(res_sample, bool)

    forbidden = {"datasets", "torch", "scipy", "nltk", "transformers"}
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "fast_shared" / "outcome_eval"
    files = list(pkg_dir.glob("*.py"))
    cli_script = _REPO_ROOT / "scripts" / "benchmark_outcomes.py"
    if cli_script.is_file():
        files.append(cli_script)
    for fp in files:
        tree = py_ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for node in py_ast.walk(tree):
            if isinstance(node, py_ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"Forbidden import {top!r} in {fp.name}"
            elif isinstance(node, py_ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"Forbidden import {top!r} in {fp.name}"


def test_extractbench_middle_table_drop_and_bfcl_edge_cases() -> None:
    # Simulate multi-page repeating table extraction (ExtractBench) where SWA-128 drops middle rows.
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"line_no": {"type": "integer"}, "amount": {"type": "number"}},
                    "required": ["line_no", "amount"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["rows"],
        "additionalProperties": False,
    }
    gold = {"rows": [{"line_no": i, "amount": float(i * 10)} for i in range(1, 11)]}
    # Middle rows 4..7 dropped (6/10 retrieved); schema is still 100% valid, but F1 must drop to 2*6/(6+10) = 0.75!
    pred_drop = {"rows": [r for r in gold["rows"] if r["line_no"] not in (4, 5, 6, 7)]}
    assert validate_against_jsonschema(pred_drop, schema) is True
    assert grounded_field_f1(pred_drop, gold, schema) == pytest.approx(0.75)

    # BFCL missing required arg, extra arg, and dot-vs-underscore normalization
    fn_defs = [
        {
            "name": "math.add",
            "parameters": {
                "type": "dict",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        }
    ]
    gt = [{"math.add": {"a": [2], "b": [3]}}]
    assert check_bfcl_ast_match([("math_add", {"a": 2, "b": 3})], gt, fn_defs) is True
    assert check_bfcl_ast_match([("math.add", {"a": 2})], gt, fn_defs) is False
    assert check_bfcl_ast_match([("math.add", {"a": 2, "b": 3, "extra": 9})], gt, fn_defs) is False


def test_hungarian_nonfinite_guard_large_nested_lists_and_bfcl_nested_dicts() -> None:
    # 1. hungarian_min_cost MUST reject NaN / Inf instead of spinning in an infinite loop.
    with pytest.raises(ValueError, match="finite"):
        hungarian_min_cost(np.array([[1.0, np.nan], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="finite"):
        hungarian_min_cost(np.array([[1.0, np.inf], [0.0, 1.0]]))

    # 2. Large (>64) array of nested lists MUST NOT raise TypeError: unhashable type 'list'.
    gold_big_lists = {"matrix": [[i, i + 1] for i in range(70)]}
    pred_big_lists = {"matrix": list(reversed(gold_big_lists["matrix"]))}
    assert grounded_field_f1(pred_big_lists, gold_big_lists, None, require_schema_valid=False) == pytest.approx(1.0)
    # Large primitive array distinguishes bool True from int 1.
    assert grounded_field_f1([True] * 70, [1] * 70, None, require_schema_valid=False) == pytest.approx(0.0)

    # 3. BFCL v3 nested-dict possible_answer specs (multiple_8, parallel_multiple_135, multiple_119).
    fn_realestate = [
        {
            "name": "realestate.find_properties",
            "parameters": {"type": "dict", "properties": {"budget": {"type": "dict"}}, "required": ["budget"]},
        }
    ]
    gt_budget = [{"realestate.find_properties": {"budget": [{"min": [300000], "max": [400000], "currency": ["USD", ""]}]}}]
    assert check_bfcl_ast_match([("realestate.find_properties", {"budget": {"min": 300000, "max": 400000}})], gt_budget, fn_realestate) is True
    assert check_bfcl_ast_match([("realestate.find_properties", {"budget": {"min": 300000, "max": 400000, "currency": "USD"}})], gt_budget, fn_realestate) is True
    assert check_bfcl_ast_match([("realestate.find_properties", {"budget": {"min": 300000, "max": 500000}})], gt_budget, fn_realestate) is False
    assert check_bfcl_ast_match([("realestate.find_properties", {"budget": {"min": [300000], "max": [400000]}})], gt_budget, fn_realestate) is False
    assert check_bfcl_ast_match([("realestate.find_properties", {"budget": {"min": 300000, "max": 400000, "bogus": 1}})], gt_budget, fn_realestate) is False

    # Nested dict containing list-typed values (parallel_multiple_135 cards).
    gt_cards = [{"poker_game_winner": {"cards": [{"John": [["2 of hearts", "3 of diamonds"]]}]}}]
    assert check_bfcl_ast_match([("poker_game_winner", {"cards": {"John": ["2 of hearts", "3 of diamonds"]}})], gt_cards) is True

    # List of nested dicts (multiple_119 conditions).
    gt_conds = [{"database.query": {"conditions": [[{"field": ["age"], "operation": [">"], "value": ["25"]}]]}}]
    assert check_bfcl_ast_match([("database.query", {"conditions": [{"field": "age", "operation": ">", "value": "25"}]})], gt_conds) is True

    # 4. Qualified declared name vs unqualified GT (simple_363), rejecting ambiguous namespaces.
    fn_rest = [
        {
            "name": "restaurant_search.find_closest",
            "parameters": {"type": "dict", "properties": {"location": {"type": "string"}}, "required": ["location"]},
        }
    ]
    gt_rest = [{"find_closest": {"location": ["Boston", "Boston, MA"]}}]
    assert check_bfcl_ast_match([("restaurant_search.find_closest", {"location": "Boston"})], gt_rest, fn_rest) is True
    assert check_bfcl_ast_match([("restaurant_search.find_closest", {"location": "Boston", "bad": 1})], gt_rest, fn_rest) is False

    fn_ambig = [
        {"name": "a.find_closest", "parameters": {"type": "dict", "properties": {"location": {"type": "string"}}}},
        {"name": "b.find_closest", "parameters": {"type": "dict", "properties": {"location": {"type": "string"}}}},
    ]
    assert check_bfcl_ast_match([("a.find_closest", {"location": "Boston"})], gt_rest, fn_ambig) is False


def test_compiled_jsonschema_cache_parity_and_fallback_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from fast_shared.outcome_eval.structured import (
        _compile_jsonschema_validator,
        _validate_jsonschema,
        _validate_jsonschema_fallback,
        validate_against_jsonschema,
    )

    schema_2020 = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": {
            "Metric": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "pattern": "^[a-z_]+$"},
                    "count": {"type": "integer", "minimum": 0, "maximum": 100},
                },
                "required": ["name", "count"],
                "additionalProperties": False,
            }
        },
        "type": "object",
        "properties": {
            "title": {"type": "string", "minLength": 2},
            "metrics": {"type": "array", "items": {"$ref": "#/$defs/Metric"}, "minItems": 1},
            "status": {"anyOf": [{"const": "ok"}, {"const": "warn"}]},
        },
        "required": ["title", "metrics", "status"],
        "additionalProperties": False,
    }
    # Reordered key copy must hit the exact same canonical cache entry!
    schema_reordered = {
        "additionalProperties": False,
        "required": ["title", "metrics", "status"],
        "properties": dict(reversed(list(schema_2020["properties"].items()))),
        "type": "object",
        "$defs": schema_2020["$defs"],
        "$schema": schema_2020["$schema"],
    }

    cases = [
        ({"title": "ok_doc", "metrics": [{"name": "lat_ms", "count": 0}], "status": "ok"}, True),
        ({"title": "ok_doc", "metrics": [{"name": "lat_ms", "count": True}], "status": "ok"}, False),  # bool != integer
        ({"title": "ok_doc", "metrics": [{"name": "BAD-UPPER", "count": 5}], "status": "ok"}, False),
        ({"title": "ok_doc", "metrics": [{"name": "lat_ms", "count": 5, "extra": 1}], "status": "ok"}, False),
        ({"title": "ok_doc", "metrics": [], "status": "ok"}, False),
        ({"title": "ok_doc", "metrics": [{"name": "lat_ms", "count": 5}], "status": "bad"}, False),
    ]

    _compile_jsonschema_validator.cache_clear()
    for obj, expected in cases:
        got = validate_against_jsonschema(obj, schema_2020)
        got_reord = _validate_jsonschema(obj, schema_reordered)
        fb = _validate_jsonschema_fallback(obj, schema_2020, schema_2020)
        assert got is expected
        assert got_reord is expected
        assert fb is expected

    try:
        import jsonschema as _js_mod
    except ImportError:
        _js_mod = None

    if _js_mod is not None:
        info = _compile_jsonschema_validator.cache_info()
        assert info.currsize == 1
        assert info.hits >= len(cases) * 2 - 1
        for obj, expected in cases:
            try:
                _js_mod.validate(instance=obj, schema=schema_2020)
                ref_ok = True
            except Exception:
                ref_ok = False
            assert ref_ok is expected
        # Invalid meta-schema (`type: "not_a_type"`) must return False cleanly
        assert validate_against_jsonschema({"a": 1}, {"type": "not_a_json_type"}) is False

    # Even after caching, absent `jsonschema` module routes cleanly to `_validate_jsonschema_fallback`
    monkeypatch.setitem(sys.modules, "jsonschema", None)
    for obj, expected in cases:
        assert validate_against_jsonschema(obj, schema_2020) is expected


# ---------------------------------------------------------------------------
# 6. Category 5 OCR Benchmark Loaders, Pure-Python Scorers & CLI Wiring
# ---------------------------------------------------------------------------


def _naive_levenshtein(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]


def _naive_semiglobal_min_dist(pat: str, txt: str) -> int:
    m, n = len(pat), len(txt)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if pat[i - 1] == txt[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return min(dp[m])


def test_myers_levenshtein_and_fuzzy_substring_match_naive_dp() -> None:
    pairs = [
        ("", ""),
        ("", "abc"),
        ("abc", ""),
        ("kitten", "sitting"),
        ("Revenue $1,234.50", "Revenue $1,235.50"),
        ("aaaaaaaa", "aaabaaaa"),
        ("x" * 120 + "abc", "x" * 120 + "abd"),
        ("Total Operating Expenses", "Totl Operatng Expnses"),
    ]
    for a, b in pairs:
        assert levenshtein_distance(a, b) == _naive_levenshtein(a, b)
        assert levenshtein_distance(b, a) == _naive_levenshtein(b, a)

    hay = "Section 2: Consolidated Revenue was $4,820.5 million in FY2025 across North America."
    for pat in ("Consolidated Revenue", "Consoldated Revnue", "FY2025", "Totally Missing String"):
        ref_d = _naive_semiglobal_min_dist(pat, hay)
        ok, dist, end_idx = fuzzy_find_substring(pat, hay, max_diffs=2)
        assert ok is (ref_d <= 2)
        if not ok:
            assert dist == ref_d
        else:
            assert dist <= 2 and end_idx > 0
    # Empty text must never match a non-empty pattern.
    assert fuzzy_find_substring("abc", "", max_diffs=5)[0] is False


def test_fintabnet_reconstruct_teds_grits_and_numeric_f1() -> None:
    html_toks = [
        "<tr>", "<td>", "</td>", "<td", ' colspan="2"', ">", "</td>", "</tr>",
        "<tr>", "<td>", "</td>", "<td>", "</td>", "<td>", "</td>", "</tr>",
    ]
    cells = [[
        {"tokens": list("Metric")},
        {"tokens": list("FY 2025")},
        {"tokens": list("Cash Flow")},
        {"tokens": list("($1,250)")},
        {"tokens": list("$2,400.00")},
    ]]
    gold_html = reconstruct_fintabnet_html(html_toks, cells)
    assert gold_html.startswith("<table>") and 'colspan="2"' in gold_html and "($1,250)" in gold_html

    # Identical HTML hits 1.0 on TEDS, TEDS-S, GriTS, and numeric F1.
    assert compute_teds(gold_html, gold_html) == pytest.approx(1.0)
    assert compute_teds_structure(gold_html, gold_html) == pytest.approx(1.0)
    gr = compute_grits(gold_html, gold_html)
    assert gr["grits_top"] == pytest.approx(1.0)
    assert gr["grits_con"] == pytest.approx(1.0)
    assert compute_numeric_cell_f1(gold_html, gold_html) == pytest.approx(1.0)

    # Same structure with one digit typo: TEDS-S stays 1.0 while TEDS & numeric F1 drop.
    typo_html = gold_html.replace("$2,400.00", "$2,900.00")
    assert compute_teds_structure(typo_html, gold_html) == pytest.approx(1.0)
    assert 0.85 < compute_teds(typo_html, gold_html) < 1.0
    assert compute_numeric_cell_f1(typo_html, gold_html) < 1.0

    # Accounting parentheses `($1,250)` equals `-1250` in financial numeric F1.
    gfm_equiv = "| Metric | FY 2025 | FY 2025 |\n| --- | ---: | ---: |\n| Cash Flow | -1250 | 2400 |"
    tables = extract_tables_from_markdown(gfm_equiv)
    assert len(tables) == 1
    assert compute_numeric_cell_f1(tables[0], gold_html) == pytest.approx(1.0)

    ev = evaluate_fintabnet_otsl(
        [{"id": "t1", "gold_html": gold_html}, {"id": "t2", "gold_html": gold_html}],
        [gold_html, "no table here"],
    )
    assert ev["per_item_valid"] == [True, False]
    assert ev["per_item_scores"][0] == pytest.approx(1.0)
    assert ev["per_item_scores"][1] == pytest.approx(0.0)


def test_olmocr_bench_all_five_test_types_and_empty_guard() -> None:
    md_good = (
        "# Chapter 1\n\n"
        "First column paragraph about quantum gravity.\n\n"
        "Second column continuation discussing black hole entropy.\n\n"
        "$$\\mathcal{V}(\\psi_m) \\to +\\infty$$\n\n"
        "| Region | Q1 | Q2 |\n"
        "| --- | ---: | ---: |\n"
        "| BO | 0.569 | 0.712 |\n"
        "| EU | 0.440 | 0.610 |\n"
    )
    assert validate_ocr_markdown(md_good, allow_html_tables=False)["valid"] is True

    tests = [
        {"type": "present", "text": "quantum gravity", "case_sensitive": True, "max_diffs": 0},
        {"type": "absent", "text": "CONFIDENTIAL FOOTER 99", "case_sensitive": False, "max_diffs": 1},
        {"type": "order", "before": "First column paragraph", "after": "Second column continuation", "max_diffs": 1},
        {"type": "table", "cell": "0.569", "left_heading": "BO", "top_heading": "Q1", "right": "0.712", "down": "0.440", "max_diffs": 0},
        {"type": "math", "math": r"{\mathcal{V}}(\psi_m)\rightarrow +\infty", "max_diffs": 0},
        {"type": "baseline", "check_disallowed_characters": True},
    ]
    for ts in tests:
        assert run_olmocr_unit_test(ts, md_good) is True, f"Failed test {ts}"
        # Blank output MUST fail every assertion including `absent`!
        assert run_olmocr_unit_test(ts, "") is False

    # Swapped reading order fails `order`.
    assert run_olmocr_unit_test(
        {"type": "order", "before": "Second column continuation", "after": "First column paragraph", "max_diffs": 0},
        md_good,
    ) is False
    assert canonicalize_latex(r"\left(\frac{1}{2}\right)") == canonicalize_latex(r"(\frac{1}{2})")
    assert canonicalize_latex(r"\overline{\alpha}\colon S_0 \to S_1") == canonicalize_latex(
        r"\overline{\alpha}: S_0 \rightarrow S_1"
    )
    assert canonicalize_latex(r"x \coloneqq 1") != canonicalize_latex(r"x :eqq 1")
    assert canonicalize_latex(r"x \coloneqq 1") == canonicalize_latex(r"x\coloneqq 1")

    pages = [
        {"id": "p1", "category": "table_tests", "tests": [tests[3], tests[5]]},
        {"id": "p2", "category": "headers_footers", "tests": [tests[1]]},
    ]
    res = evaluate_olmocr_bench(pages, [md_good, md_good], allow_html_tables=False)
    assert res["overall_macro"] == pytest.approx(1.0)
    assert res["overall_no_hf"] == pytest.approx(1.0)
    assert res["per_item_valid"] == [True, True]


def test_omnidocbench_cord_v2_loaders_and_scorers(tmp_path: Path) -> None:
    # 1. Synthetic OmniDocBench-EN loader & evaluator
    od_dir = tmp_path / "cache" / "omnidocbench_en"
    (od_dir / "images").mkdir(parents=True)
    (od_dir / "images" / "page1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    od_json = [
        {
            "page_info": {
                "page_no": 1,
                "image_path": "page1.png",
                "page_attribute": {"language": "english", "data_source": "academic_literature", "layout": "single_column"},
            },
            "layout_dets": [
                {"category_type": "title", "ignore": False, "order": 1, "anno_id": "a1", "text": "Introduction to Silicon"},
                {"category_type": "text_block", "ignore": False, "order": 2, "anno_id": "a2", "text": "Unified memory enables fast OCR."},
                {"category_type": "table", "ignore": False, "order": 3, "anno_id": "a3", "html": "<table><tr><td>Chip</td><td>BW</td></tr><tr><td>M4</td><td>273</td></tr></table>"},
                {"category_type": "equation_isolated", "ignore": False, "order": 4, "anno_id": "a4", "latex": "$$E = mc^2$$"},
            ],
        },
        {
            "page_info": {"page_no": 2, "image_path": "zh.png", "page_attribute": {"language": "simplified_chinese", "data_source": "book"}},
            "layout_dets": [{"category_type": "text_block", "ignore": False, "order": 1, "text": "中文"}],
        },
    ]
    od_path = od_dir / "OmniDocBench.json"
    od_path.write_text(json.dumps(od_json), encoding="utf-8")

    # 2. Synthetic CORD-v2 loader (testing single-dict `menu` + list-valued scalar normalization!)
    cord_dir = tmp_path / "cache" / "cord_v2" / "data"
    cord_dir.mkdir(parents=True)
    cord_gt = {
        "gt_parse": {
            "menu": {"nm": "ICED LATTE", "cnt": "2", "price": "80.000"},
            "sub_total": {"subtotal_price": ["80.000"], "tax_price": "8.000"},
            "total": {"total_price": "88.000", "cashprice": ["100.000"]},
        }
    }
    cord_tbl = pa.table(
        {
            "image": [{"bytes": b"\x89PNG\r\n\x1a\n", "path": "0.png"}],
            "ground_truth": [json.dumps(cord_gt)],
        }
    )
    cord_pq = cord_dir / "test.parquet"
    pq.write_table(cord_tbl, cord_pq)

    # 3. Synthetic FinTabNet_OTSL Parquet loader
    ftn_dir = tmp_path / "cache" / "fintabnet_otsl" / "data"
    ftn_dir.mkdir(parents=True)
    ftn_tbl = pa.table(
        {
            "filename": ["t0.png"],
            "imgid": [1],
            "cols": [2],
            "rows": [2],
            "otsl": [["fcel", "fcel", "nl", "fcel", "fcel", "nl"]],
            "html": [["<tr>", "<td>", "</td>", "<td>", "</td>", "</tr>", "<tr>", "<td>", "</td>", "<td>", "</td>", "</tr>"]],
            "cells": [[[{"tokens": ["A"]}, {"tokens": ["B"]}, {"tokens": ["1"]}, {"tokens": ["2"]}]]],
            "image": [{"bytes": b"\x89PNG\r\n\x1a\n", "path": "t0.png"}],
        }
    )
    ftn_pq = ftn_dir / "test.parquet"
    pq.write_table(ftn_tbl, ftn_pq)

    # 4. Synthetic olmOCR-bench loader
    olm_dir = tmp_path / "cache" / "olmocr_bench" / "bench_data"
    (olm_dir / "pdfs" / "old_scans").mkdir(parents=True)
    (olm_dir / "pdfs" / "old_scans" / "s1.pdf").write_bytes(b"%PDF-1.4\n")
    olm_jl = olm_dir / "old_scans.jsonl"
    olm_jl.write_text(json.dumps({"pdf": "old_scans/s1.pdf", "type": "present", "text": "Hello", "max_diffs": 0}) + "\n", encoding="utf-8")

    fake_lock = {
        "datasets": {
            "omnidocbench_en": {
                "repo_id": "opendatalab/OmniDocBench",
                "revision": "a" * 40,
                "gated": False,
                "language_filter": "english",
                "files": ["OmniDocBench.json"],
                "tier1": {"n": 5},
                "pinned_files": {"OmniDocBench.json": {"sha256": compute_file_sha256(od_path)}},
            },
            "cord_v2": {
                "repo_id": "naver-clova-ix/cord-v2",
                "revision": "b" * 40,
                "gated": False,
                "files": ["data/test.parquet"],
                "tier1": {"n": 5},
                "pinned_files": {"data/test.parquet": {"sha256": compute_file_sha256(cord_pq)}},
            },
            "fintabnet_otsl": {
                "repo_id": "docling-project/FinTabNet_OTSL",
                "revision": "c" * 40,
                "gated": False,
                "files": ["data/test.parquet"],
                "tier1": {"files": ["data/test.parquet"], "n": 5},
                "pinned_files": {"data/test.parquet": {"sha256": compute_file_sha256(ftn_pq)}},
            },
            "olmocr_bench": {
                "repo_id": "allenai/olmOCR-bench",
                "revision": "d" * 40,
                "gated": False,
                "categories": ["old_scans"],
                "files": ["bench_data/old_scans.jsonl"],
                "tier1": {"per_category": 2, "n": 2},
                "pinned_files": {"bench_data/old_scans.jsonl": {"sha256": compute_file_sha256(olm_jl)}},
            },
        }
    }

    od_pages = load_omnidocbench_en(tier="tier1", lock=fake_lock, cache_dir=tmp_path / "cache", local_files_only=True)
    assert len(od_pages) == 1 and od_pages[0]["id"] == "page1.png"
    pred_od = "# Introduction to Silicon\n\nUnified memory enables fast OCR.\n\n| Chip | BW |\n| --- | ---: |\n| M4 | 273 |\n\n$$E = mc^2$$\n"
    ev_od = evaluate_omnidocbench(od_pages, [pred_od], allow_html_tables=False)
    assert ev_od["omnidoc_overall"] > 0.95
    assert ev_od["table_teds"] == pytest.approx(1.0)
    assert ev_od["formula_norm_sim"] == pytest.approx(1.0)

    cord_items = load_cord_v2(tier="tier1", lock=fake_lock, cache_dir=tmp_path / "cache", local_files_only=True)
    assert len(cord_items) == 1
    assert isinstance(cord_items[0]["gt_parse"]["menu"], list)
    assert validate_against_jsonschema(cord_items[0]["gt_parse"], build_cord_v2_schema()) is True
    assert normalize_cord_v2_parse(cord_gt["gt_parse"]) == cord_items[0]["gt_parse"]
    ev_cord = evaluate_cord_v2(cord_items, [json.dumps(cord_items[0]["gt_parse"])])
    assert ev_cord["grounded_field_f1"] == pytest.approx(1.0)
    assert ev_cord["anls"] == pytest.approx(1.0)
    assert ev_cord["valid_schema_rate"] == pytest.approx(1.0)

    ftn_items = load_fintabnet_otsl(tier="tier1", lock=fake_lock, cache_dir=tmp_path / "cache", local_files_only=True)
    assert len(ftn_items) == 1 and "<td>A</td>" in ftn_items[0]["gold_html"]

    olm_items = load_olmocr_bench(tier="tier1", lock=fake_lock, cache_dir=tmp_path / "cache", local_files_only=True)
    assert len(olm_items) == 1 and olm_items[0]["pdf_path"].endswith("old_scans/s1.pdf")


def test_cat5_cli_dry_run_and_public_comparison_pairing() -> None:
    cli_script = _REPO_ROOT / "scripts" / "benchmark_outcomes.py"
    if not cli_script.is_file():
        return
    proc = subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "run",
            "--packages",
            "fast-ocr",
            "--include-public-baselines",
            "--dry-run",
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["packages"] == ["fast-ocr", "public-ovis-mlx-vlm", "public-apple-vision", "public-pypdfium2"]

    sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    import benchmark_outcomes as bo

    fake_rows = [
        {
            "package": "fast-ocr",
            "category": 5,
            "config_label": "ovis_gfm_render",
            "benchmark": "olmOCR-bench(42)",
            "status": "ok",
            "n_items": 4,
            "objective_score_e2e": 0.875,
            "effective_outcome_per_sec": 0.42,
            "per_item_effective_scores": [1.0, 0.75, 1.0, 0.75],
            "diagnostics": {"backend": "ovis"},
        },
        {
            "package": "public-ovis-mlx-vlm",
            "category": 5,
            "config_label": "ovis_mlx_vlm",
            "benchmark": "olmOCR-bench(42)",
            "status": "ok",
            "n_items": 4,
            "objective_score_e2e": 0.875,
            "effective_outcome_per_sec": 0.14,
            "per_item_effective_scores": [1.0, 0.75, 1.0, 0.75],
            "diagnostics": {"backend": "public-ovis-mlx-vlm"},
        },
    ]
    comps = bo.compute_public_comparisons(fake_rows)
    assert len(comps) == 1
    assert comps[0]["fast_package"] == "fast-ocr"
    assert comps[0]["stock_package"] == "public-ovis-mlx-vlm"
    assert comps[0]["eot_speedup_vs_stock"] == pytest.approx(3.0)
    assert comps[0]["lossless_quality_status"] == "PASS"


def test_vrdu_loaders_and_type_normalized_evaluator(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    ad_dir = cache_root / "vrdu_ad_buy" / "ad-buy-form"
    (ad_dir / "main" / "pdfs").mkdir(parents=True)
    (ad_dir / "few_shot-splits").mkdir(parents=True)
    reg_dir = cache_root / "vrdu_registration" / "registration-form"
    (reg_dir / "main" / "pdfs").mkdir(parents=True)
    (reg_dir / "few_shot-splits").mkdir(parents=True)

    ad_meta = {
        "dataset_name": "DeepForm",
        "entity_name_to_match_func": {
            "advertiser": "GeneralStringMatch",
            "gross_amount": "PriceMatch",
            "flight_from": "DateMatch",
            "channel": "GeneralStringMatch",
            "sub_amount": "PriceMatch",
        },
        "entity_appearance_pattern": {
            "advertiser": "unrepeated",
            "gross_amount": "unrepeated",
            "flight_from": "unrepeated",
            "channel": "line_item",
            "sub_amount": "line_item",
        },
    }
    reg_meta = {
        "dataset_name": "FARA",
        "entity_name_to_match_func": {
            "file_date": "DateMatch",
            "registrant_name": "NameMatch",
            "registration_num": "NumericalStringMatch",
        },
    }
    ad_meta_p = ad_dir / "main" / "meta.json"
    ad_meta_p.write_text(json.dumps(ad_meta), encoding="utf-8")
    reg_meta_p = reg_dir / "main" / "meta.json"
    reg_meta_p.write_text(json.dumps(reg_meta), encoding="utf-8")

    ad_split_p = ad_dir / "few_shot-splits" / "split.json"
    ad_split_p.write_text(json.dumps({"test": ["ad1.pdf"]}), encoding="utf-8")
    reg_split_p = reg_dir / "few_shot-splits" / "split.json"
    reg_split_p.write_text(json.dumps({"test": ["reg1.pdf"]}), encoding="utf-8")

    ad_rec = {
        "filename": "ad1.pdf",
        "ocr": {"bad": "google cloud ocr noise"},
        "annotations": [
            ["advertiser", [["Acme Civic PAC\n", [0, 0.1, 0.1, 0.3, 0.2], []]]],
            ["gross_amount", [["$1,250.00", [0, 0.2, 0.2, 0.4, 0.3], []]]],
            ["flight_from", [["03/29/20", [0, 0.2, 0.3, 0.4, 0.4], []]]],
            ["channel", [["KMSP", [0, 0.1, 0.5, 0.2, 0.6], []]]],
            ["sub_amount", [["$500", [0, 0.4, 0.5, 0.5, 0.6], []]]],
        ],
    }
    reg_rec = {
        "filename": "reg1.pdf",
        "ocr": {"bad": "ignored"},
        "annotations": [
            ["file_date", [["23rd\nday of\nMarch\n-1962", [1, 0.1, 0.2, 0.3, 0.3], []]]],
            ["registrant_name", [["Civic Group LLP", [1, 0.1, 0.4, 0.3, 0.5], []]]],
            ["registration_num", [["3,712", [1, 0.4, 0.1, 0.5, 0.2], []]]],
            ["registration_num", [["3,712", [0, 0.4, 0.1, 0.5, 0.2], []]]],
        ],
    }
    ad_gz_p = ad_dir / "main" / "dataset.jsonl.gz"
    ad_gz_p.write_bytes(gzip.compress((json.dumps(ad_rec) + "\n").encode("utf-8")))
    reg_gz_p = reg_dir / "main" / "dataset.jsonl.gz"
    reg_gz_p.write_bytes(gzip.compress((json.dumps(reg_rec) + "\n").encode("utf-8")))
    (ad_dir / "main" / "pdfs" / "ad1.pdf").write_bytes(b"%PDF-1.4\n")
    (reg_dir / "main" / "pdfs" / "reg1.pdf").write_bytes(b"%PDF-1.4\n")

    fake_lock = {
        "datasets": {
            "vrdu_ad_buy": {
                "source": "github",
                "repo_id": "google-research-datasets/vrdu",
                "revision": "0" * 40,
                "gated": False,
                "subdir": "ad-buy-form",
                "split_file": "ad-buy-form/few_shot-splits/split.json",
                "files": [
                    "ad-buy-form/main/dataset.jsonl.gz",
                    "ad-buy-form/main/meta.json",
                    "ad-buy-form/few_shot-splits/split.json",
                ],
                "tier1": {"n": 5},
                "pinned_files": {
                    "ad-buy-form/main/dataset.jsonl.gz": {"sha256": compute_file_sha256(ad_gz_p)},
                    "ad-buy-form/main/meta.json": {"sha256": compute_file_sha256(ad_meta_p)},
                    "ad-buy-form/few_shot-splits/split.json": {"sha256": compute_file_sha256(ad_split_p)},
                },
            },
            "vrdu_registration": {
                "source": "github",
                "repo_id": "google-research-datasets/vrdu",
                "revision": "0" * 40,
                "gated": False,
                "subdir": "registration-form",
                "split_file": "registration-form/few_shot-splits/split.json",
                "files": [
                    "registration-form/main/dataset.jsonl.gz",
                    "registration-form/main/meta.json",
                    "registration-form/few_shot-splits/split.json",
                ],
                "tier1": {"n": 5},
                "pinned_files": {
                    "registration-form/main/dataset.jsonl.gz": {"sha256": compute_file_sha256(reg_gz_p)},
                    "registration-form/main/meta.json": {"sha256": compute_file_sha256(reg_meta_p)},
                    "registration-form/few_shot-splits/split.json": {"sha256": compute_file_sha256(reg_split_p)},
                },
            },
        }
    }

    ad_items = load_vrdu("vrdu_ad_buy", tier="tier1", lock=fake_lock, cache_dir=cache_root, local_files_only=True)
    assert len(ad_items) == 1 and ad_items[0]["page_index"] == 0
    assert validate_against_jsonschema(ad_items[0]["gt_parse"], build_vrdu_schema(ad_meta)) is True

    pred_ad = json.dumps(
        {
            "advertiser": "Acme Civic PAC",
            "gross_amount": "1250",
            "flight_from": "2020-03-29",
            "line_items": [{"channel": "KMSP", "sub_amount": "$500.00"}],
        }
    )
    ev_ad = evaluate_vrdu(ad_items, [pred_ad])
    assert ev_ad["grounded_field_f1"] == pytest.approx(1.0)
    assert ev_ad["anls"] == pytest.approx(1.0)

    reg_items = load_vrdu("vrdu_registration", tier="tier1", lock=fake_lock, cache_dir=cache_root, local_files_only=True)
    assert len(reg_items) == 1 and reg_items[0]["page_index"] == 1
    assert normalize_vrdu_value("1962-03-23", "DateMatch") == normalize_vrdu_value("23rd day of March -1962", "DateMatch")
    pred_reg = json.dumps({"file_date": "1962-03-23", "registrant_name": "Civic Group LLP", "registration_num": "3712"})
    ev_reg = evaluate_vrdu(reg_items, [pred_reg])
    assert ev_reg["grounded_field_f1"] == pytest.approx(1.0)
    assert normalize_vrdu_parse({"gross_amount": "($42.5)"}, ad_meta)["gross_amount"] == "-42.50"


def test_doclaynet_gov_and_puredocbench_legal_gov_loaders(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    dl_dir = cache_root / "doclaynet_gov" / "data"
    dl_dir.mkdir(parents=True)
    dl_pq = dl_dir / "test-00003-of-00006.parquet"

    dl_tbl = pa.table(
        {
            "image": [
                {"bytes": b"\x89PNG\r\n\x1a\n", "path": "0.png"},
                {"bytes": b"\x89PNG\r\n\x1a\n", "path": "1.png"},
                {"bytes": b"\x89PNG\r\n\x1a\n", "path": "2.png"},
            ],
            "pdf": [b"%PDF-1.4\n", b"%PDF-1.4\n", b"%PDF-1.4\n"],
            "category_id": [[10], [6, 8, 10, 9, 5], [10]],
            "bboxes": [[[0.0, 0.0, 1.0, 1.0]], [[0, 0, 1, 1], [0, 1, 1, 2], [0, 2, 1, 3], [0, 3, 1, 4], [0, 4, 1, 5]], [[0, 0, 1, 1]]],
            "pdf_cells": [
                [[{"text": "第六十八条 测试中文法规文档内容用于过滤验证"}]],
                [
                    [{"text": "Federal Register Vol 90"}],
                    [{"text": "Airspace Amendment"}],
                    [{"text": "The FAA amends 14 CFR part 71 for terminal operations."}],
                    [{"text": "Airport Runway 09"}],
                    [{"text": "Page 42"}],
                ],
                [[{"text": "Annual corporate earnings report"}]],
            ],
            "metadata": [
                {"doc_category": "laws_and_regulations", "collection": "chinese_laws", "image_id": 10, "original_filename": "zh.pdf", "page_no": 1},
                {"doc_category": "laws_and_regulations", "collection": "faa_regulations", "image_id": 11, "original_filename": "faa.pdf", "page_no": 2},
                {"doc_category": "financial_reports", "collection": "fin", "image_id": 12, "original_filename": "fin.pdf", "page_no": 1},
            ],
        }
    )
    pq.write_table(dl_tbl, dl_pq)

    pdb_dir = cache_root / "puredocbench_legal_gov"
    (pdb_dir / "gt").mkdir(parents=True)
    img_root = pdb_dir / "images" / "03_legal_gov" / "01_gov_document"
    img_root.mkdir(parents=True)
    (img_root / "eo_01.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    tar_p = pdb_dir / "gt" / "puredocbench_gt_latest.tar.gz"
    en_json = json.dumps(
        {
            "page_info": {"page_no": 0, "image_path": "03_legal_gov/01_gov_document/eo_01.png", "page_attribute": {"language": "english", "data_source": "synthetic_legal"}},
            "layout_dets": [
                {"category_type": "title", "order": 1, "anno_id": 1, "ignore": False, "text": "Executive Order 14110"},
                {"category_type": "text_block", "order": 2, "anno_id": 2, "ignore": False, "text": "Sec. 1. Policy and Purpose."},
                {"category_type": "table", "order": 3, "anno_id": 3, "ignore": False, "html": "<table><tr><th>Agency</th><th>Days</th></tr><tr><td>NIST</td><td>90</td></tr></table>"},
            ],
        }
    ).encode("utf-8")
    zh_json = json.dumps(
        {
            "page_info": {"page_no": 0, "image_path": "03_legal_gov/01_gov_document/zh_01.png", "page_attribute": {"language": "simplified_chinese", "data_source": "synthetic_legal"}},
            "layout_dets": [{"category_type": "text_block", "order": 1, "anno_id": 1, "ignore": False, "text": "国务院文件"}],
        }
    ).encode("utf-8")
    with tarfile.open(tar_p, "w:gz") as tf:
        for rel, payload in [
            ("gt/03_legal_gov/01_gov_document/eo_01.json", en_json),
            ("gt/03_legal_gov/01_gov_document/zh_01.json", zh_json),
        ]:
            ti = tarfile.TarInfo(rel)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))

    csv_p = pdb_dir / "release_manifest_candidate_1475.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["page_id", "category", "subcategory", "gt_rel", "clean_rel", "digital_rel", "real_rel"])
        w.writerow(
            [
                "03_legal_gov/01_gov_document/eo_01",
                "03_legal_gov",
                "01_gov_document",
                "03_legal_gov/01_gov_document/eo_01.json",
                "03_legal_gov/01_gov_document/eo_01.png",
                "03_legal_gov/01_gov_document/eo_01.png",
                "03_legal_gov/01_gov_document/eo_01.png",
            ]
        )

    fake_lock = {
        "datasets": {
            "doclaynet_gov": {
                "repo_id": "docling-project/DocLayNet-v1.2",
                "revision": "e" * 40,
                "gated": False,
                "doc_categories": ["laws_and_regulations", "government_tenders", "patents"],
                "english_only": True,
                "files": ["data/test-00003-of-00006.parquet"],
                "tier2": {"files": ["data/test-00003-of-00006.parquet"], "n": 10},
                "pinned_files": {"data/test-00003-of-00006.parquet": {"sha256": compute_file_sha256(dl_pq)}},
            },
            "puredocbench_legal_gov": {
                "repo_id": "zhihengli-casia/puredocbench",
                "revision": "f" * 40,
                "gated": False,
                "category_filter": "03_legal_gov",
                "english_only": True,
                "files": ["gt/puredocbench_gt_latest.tar.gz", "release_manifest_candidate_1475.csv"],
                "tier1": {"n": 0},
                "pinned_files": {
                    "gt/puredocbench_gt_latest.tar.gz": {"sha256": compute_file_sha256(tar_p)},
                    "release_manifest_candidate_1475.csv": {"sha256": compute_file_sha256(csv_p)},
                },
            },
        }
    }

    dl_items = load_doclaynet_gov(tier="tier2", lock=fake_lock, cache_dir=cache_root, local_files_only=True)
    assert len(dl_items) == 1 and dl_items[0]["collection"] == "faa_regulations"
    ev_dl = evaluate_doclaynet_gov(
        dl_items,
        ["# Airspace Amendment\n\nThe FAA amends 14 CFR part 71 for terminal operations.\n\nAirport Runway 09\n"],
        allow_html_tables=False,
    )
    assert ev_dl["doclaynet_overall"] > 0.95
    assert ev_dl["header_footer_leak_rate"] == pytest.approx(0.0)

    pdb_items = load_puredocbench_legal_gov(track="clean", lock=fake_lock, cache_dir=cache_root, local_files_only=True)
    assert len(pdb_items) == 1 and pdb_items[0]["image_path"] is not None
    ev_pdb = evaluate_puredocbench(
        pdb_items,
        ["# Executive Order 14110\n\nSec. 1. Policy and Purpose.\n\n| Agency | Days |\n| --- | ---: |\n| NIST | 90 |\n"],
        allow_html_tables=False,
    )
    assert ev_pdb["puredocbench_overall"] > 0.95
    assert ev_pdb["table_teds"] == pytest.approx(1.0)


def test_gov_corpora_xml_gpotable_slicing_and_manifest(tmp_path: Path) -> None:
    import xml.etree.ElementTree as ET

    fr_xml = """<RULE><PREAMB><AGENCY>FEDERAL AVIATION ADMINISTRATION</AGENCY>
    <CFR>14 CFR Part 71</CFR><SUBJECT>Airspace Rule</SUBJECT></PREAMB>
    <SUPLINF><P>This rule amends Class E airspace.</P>
    <GPOTABLE COLS="3"><BOXHD><CHED H="1">State</CHED><CHED H="1">Effective</CHED><CHED H="1">Code</CHED></BOXHD>
    <ROW EXPSTB="02"><ENT I="21">Midwest Region</ENT></ROW>
    <ROW><ENT>Missouri</ENT><ENT>2026-01-15</ENT><ENT>MO-01</ENT></ROW></GPOTABLE>
    <P>Second page trailing paragraph not on page zero.</P></SUPLINF></RULE>"""

    fr_gold = parse_govinfo_xml_gold(fr_xml)
    assert len(fr_gold["tables"]) == 1
    assert 'colspan="3"' in fr_gold["tables"][0]["html"] and "Missouri" in fr_gold["tables"][0]["html"]
    assert any("Airspace Rule" in b["text"] for b in fr_gold["text_blocks"])

    gt_root = ET.fromstring(fr_xml).find(".//GPOTABLE")
    assert gt_root is not None
    assert "<th>State</th>" in gpotable_to_html(gt_root)

    sliced = slice_gold_to_page_prefix(
        fr_gold,
        "FEDERAL AVIATION ADMINISTRATION 14 CFR Part 71 Airspace Rule This rule amends Class E airspace. Midwest Region Missouri 2026-01-15 MO-01",
        n_pdf_pages=2,
    )
    assert len(sliced["tables"]) == 1
    assert all("Second page trailing" not in b["text"] for b in sliced["text_blocks"])

    uslm_xml = """<pLaw xmlns="http://schemas.gpo.gov/xml/uslm"><meta><docNumber>35</docNumber></meta>
    <main><section><heading>Short Title</heading><content><p>Clean Fiscal Continuity Act.</p></content></section></main></pLaw>"""
    plaw_gold = parse_govinfo_xml_gold(uslm_xml)
    assert [b["text"] for b in plaw_gold["text_blocks"]] == ["Short Title", "Clean Fiscal Continuity Act."]

    cache_root = tmp_path / "cache"
    gov_dir = cache_root / "us_gov_ocr" / "files" / "fr"
    gov_dir.mkdir(parents=True)
    pdf_p = gov_dir / "fr1.pdf"
    pdf_p.write_bytes(b"%PDF-1.4\n")
    xml_p = gov_dir / "fr1.xml"
    xml_p.write_text(fr_xml, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "items": [
            {
                "id": "fr:2026-0001",
                "branch": "executive",
                "source": "govinfo_fr",
                "pdf_rel": "files/fr/fr1.pdf",
                "pdf_sha256": compute_file_sha256(pdf_p),
                "gold_rel": "files/fr/fr1.xml",
                "gold_sha256": compute_file_sha256(xml_p),
                "page_index": 0,
                **sliced,
            },
            {
                "id": "plaw:118-35",
                "branch": "legislative",
                "source": "govinfo_plaw",
                "pdf_rel": "files/fr/fr1.pdf",
                "pdf_sha256": compute_file_sha256(pdf_p),
                "gold_rel": "files/fr/fr1.xml",
                "gold_sha256": compute_file_sha256(xml_p),
                "page_index": 0,
                **plaw_gold,
            },
        ],
    }
    (cache_root / "us_gov_ocr" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    # The fixture PDF is a stub pdfium cannot open, so keep the staged slices instead of re-slicing at load.
    gov_items = load_us_gov_ocr(cache_dir=cache_root, verify_checksums=True, reslice_gold=False)
    assert len(gov_items) == 2

    pred_fr = (
        "FEDERAL AVIATION ADMINISTRATION\n\n14 CFR Part 71\n\n# Airspace Rule\n\n"
        "This rule amends Class E airspace.\n\n"
        "<table><tr><th>State</th><th>Effective</th><th>Code</th></tr>"
        "<tr><td colspan=\"3\">Midwest Region</td></tr>"
        "<tr><td>Missouri</td><td>2026-01-15</td><td>MO-01</td></tr></table>\n"
    )
    pred_pl = "# Short Title\n\nClean Fiscal Continuity Act.\n"
    preds_by_id = {"fr:2026-0001": pred_fr, "plaw:118-35": pred_pl}
    ev_gov = evaluate_us_gov_ocr(gov_items, [preds_by_id[it["id"]] for it in gov_items], allow_html_tables=True)
    assert ev_gov["us_gov_overall"] > 0.95
    assert ev_gov["per_branch"]["executive"]["score"] > 0.95
    assert ev_gov["per_branch"]["legislative"]["score"] > 0.95

    btp_pq = tmp_path / "btp.parquet"
    pq.write_table(
        pa.table(
            {
                "AssetId": ["a1", "a2"],
                "Campaign": ["Presidential Papers", "Short"],
                "Transcription": ["Dear Sir, enclosed please find the official dispatch dated April 1865.", "Too short"],
                "DownloadURL": ["https://example.org/a1.jpg", "https://example.org/a2.jpg"],
            }
        ),
        btp_pq,
    )
    btp_items = load_loc_btp_items(btp_pq, download_images=False)
    assert len(btp_items) == 1 and btp_items[0]["source"] == "loc_btp"

    # Exercise `_stage_fr_items` GPOTABLE prioritization + `loc_btp_path` manifest staging & SHA-256 verification.
    from fast_shared.outcome_eval import gov_corpora as gc

    fr_notable_xml = "<RULE><PREAMB><SUBJECT>General Notice</SUBJECT></PREAMB><SUPLINF><P>Plain notice text.</P></SUPLINF></RULE>"
    fake_fr_tbl = {
        "results": [
            {
                "document_number": "2026-9001",
                "title": "Table Rule",
                "page_length": 2,
                "pdf_url": "https://example.org/2026-9001.pdf",
                "full_text_xml_url": "https://example.org/2026-9001.xml",
            }
        ]
    }
    fake_fr_gen = {
        "results": [
            {
                "document_number": "2026-9002",
                "title": "Plain Rule",
                "page_length": 1,
                "pdf_url": "https://example.org/2026-9002.pdf",
                "full_text_xml_url": "https://example.org/2026-9002.xml",
            }
        ]
    }

    old_http = gc._http_get_bytes
    old_extract = gc.extract_born_digital_pdf_page_blocks
    try:
        def _fake_http(url: str, *, timeout: int = 30, headers: Any = None) -> bytes:
            if "term]=table" in url:
                return json.dumps(fake_fr_tbl).encode("utf-8")
            if "documents.json" in url:
                return json.dumps(fake_fr_gen).encode("utf-8")
            if url.endswith("2026-9001.xml"):
                return fr_xml.encode("utf-8")
            if url.endswith("2026-9002.xml"):
                return fr_notable_xml.encode("utf-8")
            if url.endswith(".pdf"):
                return b"%PDF-1.4\n"
            if url.endswith("a1.jpg"):
                return b"\xff\xd8\xff\xe0fake-jpeg"
            raise AssertionError(f"Unexpected URL {url}")

        def _fake_extract(pdf_path: str | Path, *, page_index: int = 0) -> tuple[int, str, list[dict[str, Any]]]:
            if page_index == 0:
                return 2, "FEDERAL AVIATION ADMINISTRATION 14 CFR Part 71 Airspace Rule First page without table.", []
            return (
                2,
                "Midwest Region Missouri 2026-01-15 MO-01 State Effective Code",
                [{"category_type": "text_block", "order": 0, "text": "Missouri"}],
            )

        gc._http_get_bytes = _fake_http  # type: ignore[assignment]
        gc.extract_born_digital_pdf_page_blocks = _fake_extract  # type: ignore[assignment]
        staged = gc.stage_us_gov_ocr(
            branches=("executive",),
            per_source=1,
            year=2025,
            cache_dir=cache_root / "staged_test",
            loc_btp_path=btp_pq,
            sources=("fr", "loc_btp"),
        )
        assert staged["n_items"] == 2
        assert staged["by_source"] == {"govinfo_fr": 1, "loc_btp": 1}
        loaded_staged = load_us_gov_ocr(cache_dir=cache_root / "staged_test", verify_checksums=True)
        assert len(loaded_staged) == 2
        fr_loaded = next(it for it in loaded_staged if it["source"] == "govinfo_fr")
        assert fr_loaded["page_index"] == 1
        assert len(fr_loaded["tables"]) == 1
        btp_loaded = next(it for it in loaded_staged if it["source"] == "loc_btp")
        assert btp_loaded["image_path"] is not None and Path(btp_loaded["image_path"]).is_file()
    finally:
        gc._http_get_bytes = old_http  # type: ignore[assignment]
        gc.extract_born_digital_pdf_page_blocks = old_extract  # type: ignore[assignment]


def test_recovered_gov_sources_uscode_budget_scotus_and_btp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import zipfile
    from fast_shared.outcome_eval import gov_corpora as gc
    from fast_shared.outcome_eval import parse_budget_xlsx_tables, parse_uscode_html_gold

    # 1. USCODE HTML parser skips pre-documentid banner and extracts headings, paragraphs & spans in tables.
    usc_htm = """<html><body>
    <span>From GPO Banner To Ignore</span>
    <!-- documentid:4_1 documentPDFPage:1 -->
    <h3 class="section-head">&sect;1. Flag; stripes and stars</h3>
    <p class="statutory-body">The flag of the United States shall be thirteen horizontal stripes.</p>
    <table class="uscflagdimensions"><tr><th rowspan="2">Size</th><th colspan="2">Dimensions</th></tr>
    <tr><td>1.0</td><td>1.9</td></tr></table>
    </body></html>"""
    usc_gold = parse_uscode_html_gold(usc_htm)
    assert [b["text"] for b in usc_gold["text_blocks"]] == [
        "§1. Flag; stripes and stars",
        "The flag of the United States shall be thirteen horizontal stripes.",
    ]
    assert len(usc_gold["tables"]) == 1
    assert 'rowspan="2"' in usc_gold["tables"][0]["html"] and 'colspan="2"' in usc_gold["tables"][0]["html"]

    # 2. BUDGET XLSX parser handles sharedStrings, mergeCells, dot-leader cleanup, and skips web-only sheets.
    xls_buf = io.BytesIO()
    with zipfile.ZipFile(xls_buf, "w") as xzf:
        xzf.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Table 10-4" r:id="rId1"/><sheet name="9-6 (web only)" r:id="rId2"/></sheets></workbook>',
        )
        xzf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
            '<Relationship Id="rId2" Target="worksheets/sheet2.xml"/></Relationships>',
        )
        xzf.writestr(
            "xl/sharedStrings.xml",
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<si><t>Table 10-4. Outlay Estimates</t></si>"
            "<si><t>(in millions of dollars)</t></si>"
            "<si><t>Program</t></si>"
            "<si><t>Energy bonds..........</t></si>"
            "<si><t>1/ Footnote omitted from table grid.</t></si>"
            "</sst>",
        )
        xzf.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>1</v></c></row>'
            '<row r="3"><c r="A3" t="s"><v>2</v></c><c r="B3"><v>2025</v></c><c r="C3"><v>2026</v></c></row>'
            '<row r="4"><c r="A4" t="s"><v>3</v></c><c r="B4"><v>30</v></c><c r="C4"><v>40</v></c></row>'
            '<row r="5"><c r="A5" t="s"><v>4</v></c></row>'
            "</sheetData></worksheet>",
        )
        xzf.writestr(
            "xl/worksheets/sheet2.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c></row>'
            "</sheetData></worksheet>",
        )
    parsed_tbls = parse_budget_xlsx_tables(xls_buf.getvalue())
    assert len(parsed_tbls) == 1
    assert parsed_tbls[0]["table_id"] == ("10", "4")
    tbl_html = parsed_tbls[0]["tables"][0]["html"]
    assert "<th>Program</th><th>2025</th><th>2026</th>" in tbl_html
    assert "<td>Energy bonds</td><td>30</td><td>40</td>" in tbl_html
    assert "Footnote" not in tbl_html

    # 3. LoC BTP accepts DownloadUrl, AssetStatus filtering, and upgrades tile.loc.gov URLs to https.
    btp_csv = tmp_path / "btp_loc.csv"
    btp_csv.write_text(
        "Campaign,AssetId,AssetStatus,DownloadUrl,Transcription\n"
        "Anthony,id1,completed,http://tile.loc.gov/image/1.jpg,My dear friend please find the enclosed resolution drafted for the convention.\n"
        "Anthony,id2,in_progress,http://tile.loc.gov/image/2.jpg,Unfinished transcription should be skipped cleanly because review is pending.\n",
        encoding="utf-8",
    )
    btp_loaded = load_loc_btp_items(btp_csv, download_images=False)
    assert len(btp_loaded) == 1
    assert btp_loaded[0]["id"] == "loc_btp:id1"
    assert btp_loaded[0]["image_url"] == "https://tile.loc.gov/image/1.jpg"

    # 4. SCOTUS opinion staging rejects OCR/image PDFs and accepts SHA-verified born-digital PDFs.
    good_pdf = b"%PDF-1.4\n%scotus-valid\n"
    bad_pdf = b"%PDF-1.4\n%scotus-scanned\n"
    pq_path = tmp_path / "OT2026.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["opinions/26pdf/26a1.pdf", "opinions/26pdf/bad.pdf"],
                "docket": ["26A1", "26A2"],
                "title": ["Case Good", "Case Scanned"],
                "image_pages": [0, 2],
                "ocr_pages": [0, 2],
                "xcheck_equal": [True, True],
                "media_type": ["application/pdf", "application/pdf"],
                "file": [good_pdf, bad_pdf],
                "file_sha256": [hashlib.sha256(good_pdf).hexdigest(), hashlib.sha256(bad_pdf).hexdigest()],
            }
        ),
        pq_path,
    )
    pq_bytes = pq_path.read_bytes()
    pq_sha = hashlib.sha256(pq_bytes).hexdigest()
    monkeypatch.setattr(gc, "_SCOTUS_PARQUETS", (("opinions-of-the-court/data/OT2026.parquet", pq_sha),))
    monkeypatch.setattr(gc, "_http_get_bytes", lambda url, **kw: pq_bytes)
    monkeypatch.setattr(
        gc,
        "extract_born_digital_pdf_page_blocks",
        lambda p, page_index=0: (
            5,
            "SUPREME COURT OF THE UNITED STATES Slip Opinion Syllabus " * 5,
            [{"category_type": "text_block", "order": 0, "text": "SUPREME COURT OF THE UNITED STATES Slip Opinion"}],
        ),
    )
    scotus_root = tmp_path / "gov_cache" / "us_gov_ocr"
    scotus_items = gc._stage_scotus_items(scotus_root, per_source=2)
    assert len(scotus_items) == 1
    assert scotus_items[0]["source"] == "scotus_opinions"
    assert scotus_items[0]["pdf_sha256"] == hashlib.sha256(good_pdf).hexdigest()






def test_clinc_flat_evaluator_matches_two_stage_headline_keys() -> None:
    from fast_shared.outcome_eval.decisions import evaluate_clinc_flat

    items = [
        {"id": "0", "domain": "banking", "intent_name": "balance", "is_oos": False},
        {"id": "1", "domain": "out_of_scope", "intent_name": "oos", "is_oos": True},
        {"id": "2", "domain": "travel", "intent_name": "book_flight", "is_oos": False},
        {"id": "3", "domain": "travel", "intent_name": "book_hotel", "is_oos": False},
    ]
    r = evaluate_clinc_flat(items, ["balance", "oos", "book_hotel", None], oos_scores=[0.1, 0.9, 0.2, 0.5])
    assert r["end_to_end_151_acc"] == pytest.approx(0.5)
    assert r["n_valid"] == 3 and r["per_item_valid"] == [True, True, True, False]
    assert r["stage1_domain_acc"] == pytest.approx(1.0)  # book_hotel is still the travel domain
    assert r["oos_auroc"] == pytest.approx(1.0) and r["oos_f1"] == pytest.approx(1.0)
    assert r["trivial"]["trivial_correct"] == pytest.approx(1.0)


def test_extract_latex_equations_splits_multiline_align_and_preserves_nested_cases() -> None:
    from fast_shared.outcome_eval.ocr import evaluate_omnidocbench, extract_latex_equations

    # 1. Multi-line aligned / align* / gather / eqnarray / split expand to individual rows,
    # keeping escaped `\&` intact while removing alignment `&`.
    for env in ("aligned", "align*", "gather", "eqnarray", "split"):
        md = (
            f"$$\n\\begin{{{env}}}\n"
            "A \\& B &= x + y \\\\[4pt]\n"
            "C &= z + w\n"
            f"\\end{{{env}}}\n$$"
        )
        got = extract_latex_equations(md)
        assert len(got) == 2, f"Expected 2 split rows for {env}, got {got}"
        assert "\\&" in got[0]
        assert canonicalize_latex(got[0]) == canonicalize_latex("A \\& B = x + y")
        assert canonicalize_latex(got[1]) == canonicalize_latex("C = z + w")

    # 2. Nested cases inside aligned splits outer rows while keeping cases intact.
    nested = (
        "$$\n\\begin{aligned}\n"
        "f(x) &= \\begin{cases} 1, & x > 0 \\\\ 0, & x \\le 0 \\end{cases} \\\\\n"
        "g(x) &= x^2\n"
        "\\end{aligned}\n$$"
    )
    got_nested = extract_latex_equations(nested)
    assert len(got_nested) == 2
    assert "\\begin{cases}" in got_nested[0] and "\\end{cases}" in got_nested[0]
    assert "x^2" in got_nested[1]

    # 3. Standalone cases / pmatrix / bmatrix / array MUST NOT be split.
    for keep_env in ("cases", "pmatrix", "bmatrix", "array"):
        inner = "{cc} a & b \\\\ c & d" if keep_env == "array" else "a & b \\\\ c & d"
        keep_md = f"$$\n\\begin{{{keep_env}}} {inner} \\end{{{keep_env}}}\n$$"
        got_keep = extract_latex_equations(keep_md)
        assert len(got_keep) == 1, f"{keep_env} must not split: {got_keep}"

    # 4. End-to-end OmniDocBench lifts synthetic multi-line aligned pred to 1.0 against separate gold rows.
    gold_page = {
        "image_name": "synth_align.png",
        "equations": [
            {"category_type": "equation_isolated", "latex": "$$A = x + y$$", "order": 1},
            {"category_type": "equation_isolated", "latex": "$$B = z + w$$", "order": 2},
        ],
    }
    pred_md = "$$\n\\begin{aligned}\nA &= x + y \\\\[4pt]\nB &= z + w\n\\end{aligned}\n$$"
    ev = evaluate_omnidocbench([gold_page], [pred_md])
    assert ev["formula_norm_sim"] == pytest.approx(1.0)
    assert ev["omnidoc_overall"] == pytest.approx(1.0)


def test_omnidocbench_gold_fused_align_rows_split_symmetrically() -> None:
    """fs-nuok: gold-side fused alignment environments split exactly like predictions.

    The landed fs-lhbz change split only predictions, so a page whose GOLD held one
    fused aligned block scored a correct prediction below 1.0 (putnam-2002 regressed
    0.747 -> 0.624). Splitting both sides restores granularity-independent scoring.
    """
    from fast_shared.outcome_eval.ocr import evaluate_omnidocbench, split_splittable_equation

    fused_gold_page = {
        "image_name": "putnam_like.png",
        "equations": [
            {
                "category_type": "equation_isolated",
                "latex": "$$\\begin{aligned}\nA &= x + y \\\\[4pt]\nB &= z + w\n\\end{aligned}$$",
                "order": 1,
            },
        ],
    }

    # Prediction as the same fused aligned block: both sides split -> perfect score.
    pred_fused = "$$\n\\begin{aligned}\nA &= x + y \\\\\nB &= z + w\n\\end{aligned}\n$$"
    ev_fused = evaluate_omnidocbench([fused_gold_page], [pred_fused])
    assert ev_fused["formula_norm_sim"] == pytest.approx(1.0)

    # Prediction as separate display equations: gold rows now match 1:1 as well.
    pred_rows = "$$A = x + y$$\n\n$$B = z + w$$"
    ev_rows = evaluate_omnidocbench([fused_gold_page], [pred_rows])
    assert ev_rows["formula_norm_sim"] == pytest.approx(1.0)

    # The helper peels gold math delimiters before matching the environment wrapper.
    parts = split_splittable_equation(str(fused_gold_page["equations"][0]["latex"]))
    assert [canonicalize_latex(p) for p in parts] == [
        canonicalize_latex("A = x + y"),
        canonicalize_latex("B = z + w"),
    ]
    assert split_splittable_equation("$$E = mc^2$$") == ["E = mc^2"]
    assert split_splittable_equation("   ") == []

    # Pages whose gold has no fused rows are untouched: plain gold vs plain pred.
    plain_page = {
        "image_name": "plain.png",
        "equations": [{"category_type": "equation_isolated", "latex": "$$E = mc^2$$", "order": 1}],
    }
    ev_plain = evaluate_omnidocbench([plain_page], ["$$E = mc^2$$"])
    assert ev_plain["formula_norm_sim"] == pytest.approx(1.0)


def _od_page(text_blocks: tuple[str, ...] = (), tables: tuple[str, ...] = (), **extra: object) -> dict:
    return {
        "image_name": "d1u6.png",
        "text_blocks": [{"category_type": "text_block", "order": i, "text": t} for i, t in enumerate(text_blocks)],
        "tables": [{"order": 100 + i, "html": h} for i, h in enumerate(tables)],
        "equations": [],
        **extra,
    }


def test_gfm_table_cells_render_like_html_cells() -> None:
    """fs-d1u6: the same rendered table scores the same as GFM and as HTML.

    ``parse_html_table`` decodes entities and turns ``<br>`` into a space; GFM cells did neither, and an
    all-empty GFM header row (GFM's only way to write a headerless table) became an extra row. Before the
    fix the GFM predictions below scored TEDS 0.829 (entities and ``<br>``) and 0.700 (blank header).
    """
    gold = "<table><tr><td>AT&amp;T</td><td>line one<br>line two</td></tr><tr><td>x &lt; 5</td><td>9</td></tr></table>"
    page = _od_page(tables=(gold,))
    gfm = "| AT&amp;T | line one<br>line two |\n| --- | --- |\n| x &lt; 5 | 9 |"
    assert evaluate_omnidocbench([page], [gold])["table_teds"] == pytest.approx(1.0)
    assert evaluate_omnidocbench([page], [gfm])["table_teds"] == pytest.approx(1.0)
    assert evaluate_omnidocbench([page], ["| AT&T | line one line two |\n| --- | --- |\n| x < 5 | 9 |"])["table_teds"] == pytest.approx(1.0)

    headerless = "<table><tr><td>Apple</td><td>3</td></tr><tr><td>Pear</td><td>5</td></tr></table>"
    page_hl = _od_page(tables=(headerless,))
    blank_header = "|  |  |\n| --- | --- |\n| Apple | 3 |\n| Pear | 5 |"
    assert evaluate_omnidocbench([page_hl], [blank_header])["table_teds"] == pytest.approx(1.0)
    assert evaluate_omnidocbench([page_hl], ["| Apple | 3 |\n| --- | --- |\n| Pear | 5 |"])["table_teds"] == pytest.approx(1.0)
    # TEDS itself is symmetric in its arguments.
    p_t, g_t = extract_tables_from_markdown(blank_header)[0], parse_html_table(headerless.replace("5", "6"))
    assert compute_teds(p_t, g_t) == pytest.approx(compute_teds(g_t, p_t))


def test_omnidoc_prose_flattens_pred_tables_only_when_gold_has_no_table() -> None:
    """fs-d1u6: prediction tables count as prose unless the gold scores them in the table pillar.

    Pred tables were deleted from the prose unconditionally (display math is deleted only when the gold has
    equations), so gold prose the engine set as a table was lost (0.475 here, and 0.475 on DocLayNet, whose
    gold prose includes table text), and extra content the gold ignores cost nothing as a table (1.0) but
    0.615 as lines. Markdown images were kept while ``<img>`` tags were stripped (0.690).
    """
    blocks = ("Population of towns", "Albany 1200", "Troy 900")
    page = _od_page(text_blocks=blocks)
    as_lines = "Population of towns\n\nAlbany 1200\n\nTroy 900"
    as_gfm = "Population of towns\n\n| Albany | 1200 |\n| --- | --- |\n| Troy | 900 |"
    as_html = "Population of towns\n\n<table><tr><td>Albany</td><td>1200</td></tr><tr><td>Troy</td><td>900</td></tr></table>"
    for pred in (as_lines, as_gfm, as_html):
        assert evaluate_omnidocbench([page], [pred])["text_similarity"] == pytest.approx(1.0)
    assert evaluate_omnidocbench([page], [as_lines + "\n\n![seal](seal.png)"])["text_similarity"] == pytest.approx(1.0)

    # Extra content the gold ignores costs the same whether written as lines or as a table.
    extra_lines = as_lines + "\n\nNOTARY PUBLIC\n\nCALIFORNIA"
    extra_table = as_lines + "\n\n| NOTARY PUBLIC |\n| --- |\n| CALIFORNIA |"
    sim_lines = evaluate_omnidocbench([page], [extra_lines])["text_similarity"]
    assert sim_lines < 1.0
    assert evaluate_omnidocbench([page], [extra_table])["text_similarity"] == pytest.approx(sim_lines)

    # Mirror: when the gold scores the table, the prediction table leaves the prose and is scored by TEDS.
    gold_table = "<table><tr><td>Albany</td><td>1200</td></tr><tr><td>Troy</td><td>900</td></tr></table>"
    page_t = _od_page(text_blocks=("Population of towns",), tables=(gold_table,))
    ev_t = evaluate_omnidocbench([page_t], [as_gfm])
    assert ev_t["text_similarity"] == pytest.approx(1.0)
    assert ev_t["table_teds"] == pytest.approx(1.0)

    # DocLayNet gold prose holds the table cell text, so its prediction tables are always flattened.
    dl_page = {
        "text_blocks": [{"category_type": "Text", "order": 0, "text": "Population of towns"}],
        "table_texts": ["Albany 1200 Troy 900"],
        "header_footer_texts": [],
    }
    assert evaluate_doclaynet_gov([dl_page], [as_gfm])["text_similarity"] == pytest.approx(1.0)


def test_doclaynet_gov_headers_footers_are_free_but_leak_rate_still_reports() -> None:
    """fs-i3kw: DocLayNet gold annotates headers/footers but does not score them, so transcribing one
    costs nothing; the leak-rate diagnostic still measures the prediction before the removal."""
    body = "The applicant shall file the required disclosures with the agency before the hearing date."
    page = {
        "text_blocks": [{"category_type": "Text", "order": 1, "text": body}],
        "table_texts": [],
        "header_footer_texts": ["Federal Register / Vol. 89, No. 12", "Page 4821"],
    }
    with_furniture = f"Federal Register / Vol. 89, No. 12\n\n{body}\n\nPage 4821"
    ev_with = evaluate_doclaynet_gov([page], [with_furniture])
    ev_without = evaluate_doclaynet_gov([page], [body])
    assert ev_with["text_similarity"] == pytest.approx(1.0)
    assert ev_with["text_similarity"] == pytest.approx(ev_without["text_similarity"])
    assert ev_with["per_item_scores"][0] == pytest.approx(ev_without["per_item_scores"][0])
    # The diagnostic still sees the transcribed header (>=4 chars); "Page 4821" is also >=4 chars.
    assert ev_with["header_footer_leak_rate"] == pytest.approx(1.0)
    assert ev_without["header_footer_leak_rate"] == pytest.approx(0.0)
    # Required body text is never removed, even when a header shares words with it.
    shared = {
        "text_blocks": [{"category_type": "Text", "order": 1, "text": "Hearing date notice"}],
        "table_texts": [],
        "header_footer_texts": ["Hearing date notice"],
    }
    ev_shared = evaluate_doclaynet_gov([shared], ["Hearing date notice"])
    assert ev_shared["text_similarity"] == pytest.approx(1.0)


def test_reading_order_matches_repeated_probes_by_occurrence() -> None:
    """fs-d1u6: a gold block whose probe also occurs earlier in the gold is matched to the same occurrence.

    Every block was located at the first occurrence of its 48-char probe, so repeated headings (U.S. Code
    "Editorial Notes", "Codification") and phrases quoted in an earlier block sent later blocks backwards:
    byte-perfect predictions scored 0.53-0.69 on all four cached U.S. Code pages and below 1.0 on 20 of 94
    cached OmniDoc-family pages; this fixture scored 0.867.
    """
    from fast_shared.outcome_eval.ocr import _reading_order_concordance

    blocks = [
        {"text": "Editorial Notes"},
        {"text": "Codification of section one appears in the original act as enacted."},
        {"text": "The Office of Personnel Management shall issue guidance under this part."},
        {"text": "Editorial Notes"},
        {"text": "Codification of section two follows the same reference rules here."},
        {"text": "Office of Personnel Management guidance applies to all covered agencies."},
    ]
    perfect = "\n\n".join(str(b["text"]) for b in blocks)
    assert _reading_order_concordance(perfect, blocks) == pytest.approx(1.0)
    swapped = "\n\n".join(str(b["text"]) for b in (blocks[0], blocks[4], blocks[2], blocks[3], blocks[1], blocks[5]))
    assert _reading_order_concordance(swapped, blocks) < 1.0


def test_reading_order_xwst_column_fixtures_both_directions() -> None:
    """fs-d1u6 / fs-xwst: the order pillar on the fs-xwst two- and three-column fixtures, both directions.

    Correct column order scores 1.0 at line- and column-granularity gold; row-interleaved output scores
    below 1.0 at line granularity. The pillar probes only block starts, so at column granularity the
    interleaved output still scores 1.0: pinned here as the known blind spot, not a pass.
    """
    from fast_shared.outcome_eval.ocr import _reading_order_concordance

    title = "ANNUAL ACOUSTIC ENGINEERING REPORT"
    left = [
        "Left column paragraph one examines thermal",
        "stability across high density ceramic wafers",
        "under repeated low frequency acoustic loads",
        "measured inside vacuum test chambers daily.",
    ]
    right = [
        "Right column paragraph one summarizes field",
        "deployment durability over twelve months in",
        "coastal humidity and variable wind regimes",
        "observed by regional engineering stations.",
    ]
    columns_first = "\n".join([title, *left, *right])
    interleaved = "\n".join([title, *(ln for pair in zip(left, right) for ln in pair)])
    fine = [{"text": t} for t in [title, *left, *right]]
    coarse = [{"text": t} for t in (title, " ".join(left), " ".join(right))]
    assert _reading_order_concordance(columns_first, fine) == pytest.approx(1.0)
    assert _reading_order_concordance(columns_first, coarse) == pytest.approx(1.0)
    assert _reading_order_concordance(interleaved, fine) < 1.0
    assert _reading_order_concordance(interleaved, coarse) == pytest.approx(1.0)  # blind spot, see docstring

    cols = [[f"Column {c} row {r} carries distinct prose" for r in range(1, 4)] for c in range(1, 4)]
    gold_3 = [{"text": "THREE COLUMN ANNUAL BRIEF"}] + [{"text": t} for col in cols for t in col]
    col_order = "\n".join(["THREE COLUMN ANNUAL BRIEF", *(t for col in cols for t in col)])
    row_order = "\n".join(["THREE COLUMN ANNUAL BRIEF", *(cols[c][r] for r in range(3) for c in range(3))])
    assert _reading_order_concordance(col_order, gold_3) == pytest.approx(1.0)
    assert _reading_order_concordance(row_order, gold_3) < 1.0


def test_us_gov_partial_gold_sources_score_recall_with_validity_guard() -> None:
    """fs-d1u6: born-digital govinfo sources with partial-by-construction gold score recall of the gold.

    Bills gold is the title and headings only, so a byte-perfect full-page transcription scored about 0.2
    under symmetric NED (the page's own PDF text layer: 0.18-0.23 on bills, fs-dvfd 2026-12-04; this
    fixture 0.271). Recall fixes that; the empty / length-stop / prose-repeat gates are what still charge
    degenerate output.
    """
    assert US_GOV_PARTIAL_GOLD_SOURCES == {"govinfo_bills", "govinfo_plaw", "govinfo_uscode", "govinfo_fr", "govinfo_budget"}
    title = "To direct the Secretary of Commerce to establish a pilot program for blue catfish."
    gold_blocks = (title, "Short title")
    full_page = (
        "119TH SESSION\n\n# H. R. 4294\n\n"
        + title
        + "\n\nIN THE HOUSE\n\nJuly 7, 2025\n\nMs. ELFRETH introduced the following bill.\n\n"
        + "1 Be it enacted by the assembly 2 SECTION 1. SHORT TITLE. 3 This Act may be cited as the"
        + " Watermen Support Act of 2025. 4 VerDate Sep 11 2014 Jkt 059200 PO 00000 Frm 00001"
    )
    bills = _od_page(text_blocks=gold_blocks, source="govinfo_bills", branch="legislative")
    ev = evaluate_us_gov_ocr([bills], [full_page])
    assert ev["per_item_scores"][0] == pytest.approx(1.0)
    assert ev["per_source"]["govinfo_bills"]["scoring"] == "recall"
    # The same gold under a full-page source keeps symmetric scoring: the extra page text is charged.
    full_gold_src = _od_page(text_blocks=gold_blocks, source="scotus_opinions", branch="judicial")
    ev_sym = evaluate_us_gov_ocr([full_gold_src], [full_page])
    assert ev_sym["per_item_scores"][0] < 0.4
    assert ev_sym["per_source"]["scotus_opinions"]["scoring"] == "symmetric"

    # Recall still charges missing gold, weighted by block length.
    assert evaluate_us_gov_ocr([bills], [full_page.replace(title, "")])["per_item_scores"][0] < 0.2
    # Guard against the direction recall cannot see: loops, length stops and empty output score 0.
    looped = full_page + ("\n\nThis Act may be cited as the Watermen Support Act of 2025." * 40)
    assert evaluate_us_gov_ocr([bills], [looped])["per_item_scores"][0] == pytest.approx(0.0)
    assert evaluate_us_gov_ocr([bills], [full_page], finish_reasons=["length"])["per_item_scores"][0] == pytest.approx(0.0)
    assert evaluate_us_gov_ocr([bills], [""])["per_item_scores"][0] == pytest.approx(0.0)

    # Budget: repetitive gold table (header "Total" x8) must not trip the repeat gate, extra prediction
    # tables are not charged under recall, and the caption is found anywhere in the prediction.
    table = "<table><tr>" + "<th>Total</th>" * 8 + "</tr>" + ("<tr>" + "<td>0</td>" * 8 + "</tr>") * 6 + "</table>"
    budget = _od_page(text_blocks=("Table 10-4. Estimates of Outlay Tax Expenditures",), tables=(table,), source="govinfo_budget")
    perfect = "Table 10-4. Estimates of Outlay Tax Expenditures\n\n" + table + "\n\nNarrative paragraph the gold omits."
    assert evaluate_us_gov_ocr([budget], [perfect])["per_item_scores"][0] == pytest.approx(1.0)
    extra_table = perfect + "\n\n<table><tr><td>Footnote table</td><td>1</td></tr></table>"
    assert evaluate_us_gov_ocr([budget], [extra_table])["table_teds"] == pytest.approx(1.0)
    budget_sym = {**budget, "source": "loc_btp"}
    assert evaluate_us_gov_ocr([budget_sym], [extra_table])["table_teds"] == pytest.approx(0.5)


def test_omnidoc_layout_gold_keeps_unscored_text_regions_optional() -> None:
    """fs-i3kw: annotated text regions the scorer does not require become optional gold, not dropped gold.

    Text-less regions (figures, ``abandon``) yield nothing: the gold records no text for them, so there is
    nothing to make optional. A figure the engine transcribes is charged like any other text the gold does
    not contain, whether written as a table or as lines (fs-d1u6 rule; ST-169 pdf_76 stays 0.324).
    """
    from fast_shared.outcome_eval import OMNIDOC_SCORED_TEXT_CATEGORIES, omnidoc_layout_gold

    page = {
        "layout_dets": [
            {"category_type": "page_number", "order": None, "text": "12"},
            {"category_type": "header", "order": None, "text": "Journal of Applied Widgets"},
            {"category_type": "title", "order": 1, "text": "Results"},
            {"category_type": "text_block", "order": 2, "text": "Widgets held up."},
            {"category_type": "figure", "order": 3, "text": ""},
            {"category_type": "table", "order": 4, "html": "<table><tr><td>a</td></tr></table>"},
            {"category_type": "table_footnote", "order": 5, "text": "Source: survey."},
            {"category_type": "equation_isolated", "order": 6, "latex": "$$x=1$$"},
            {"category_type": "abandon", "order": None, "text": ""},
            {"category_type": "footer", "order": None, "text": "Downloaded 2026", "ignore": True},
        ]
    }
    gold = omnidoc_layout_gold(page)
    assert [b["text"] for b in gold["text_blocks"]] == ["Results", "Widgets held up."]
    assert len(gold["tables"]) == 1 and len(gold["equations"]) == 1
    assert [(b["category_type"], b["text"]) for b in gold["optional_blocks"]] == [
        ("table_footnote", "Source: survey."),
        ("page_number", "12"),
        ("header", "Journal of Applied Widgets"),
    ]
    assert {"header", "footer", "page_number", "page_footnote"}.isdisjoint(OMNIDOC_SCORED_TEXT_CATEGORIES)


def test_optional_regions_cost_nothing_whether_transcribed_or_not() -> None:
    """fs-i3kw: page furniture the gold annotates but does not score is free in both directions.

    The loaders dropped header / footer / page-number / footnote regions from gold, so a prediction that
    transcribed them paid for it: 4.19 points over 177 cached OmniDoc + PureDocBench pages (fs-dvfd). This
    fixture's perfect transcription with its furniture scored text 0.489 before the fix.
    """
    body = ("Results", "Widget strength rose by 3 points in Table 3.", "We tested 40 widgets over two weeks.")
    optional = [
        {"category_type": "header", "order": None, "text": "Journal of Applied Widgets, Vol. 3"},
        {"category_type": "page_number", "order": None, "text": "3"},
        {"category_type": "page_footnote", "order": None, "text": "1 Corresponding author: widget lab, example university."},
    ]
    page = _od_page(text_blocks=body, optional_blocks=optional)
    bare = "\n\n".join(body)
    furniture = [str(b["text"]) for b in optional]

    def sim(pred: str, pg: dict = page) -> float:
        return evaluate_omnidocbench([pg], [pred])["text_similarity"]

    assert sim(bare) == pytest.approx(1.0)
    assert sim("\n\n".join([*furniture, *body])) == pytest.approx(1.0)  # top
    assert sim("\n\n".join([*body, *furniture])) == pytest.approx(1.0)  # bottom
    assert sim("\n\n".join([body[0], furniture[2], body[1], body[2]])) == pytest.approx(1.0)  # inside
    assert sim("3 Journal of Applied Widgets, Vol. 3\n\n" + bare) == pytest.approx(1.0)  # head + number, one line
    assert sim("Journal of Apllied Widgets, Vol 3\n\n" + bare) == pytest.approx(1.0)  # furniture misread
    assert sim("\n\n".join([body[0], body[1] + " Journal of Apllied Widgets, Vol 3", body[2]])) == pytest.approx(1.0)  # run in
    # A page number never matches body digits: without its own line, nothing is removed.
    assert sim(bare.replace("Table 3", "Table")) == pytest.approx(sim(bare.replace("Table 3", "Table"), _od_page(text_blocks=body)))
    # Errors elsewhere cost the same with or without the furniture.
    typo = bare.replace("widgets", "wigdets")
    assert sim(typo) < 1.0
    assert sim("\n\n".join([furniture[0], typo, furniture[1]])) == pytest.approx(sim(typo))
    # Each region is removed once: a looping running head pays for its extra copies.
    looped = "\n\n".join([furniture[0]] * 3 + [bare])
    assert sim(looped) == pytest.approx(sim("\n\n".join([furniture[0]] * 2 + [bare]), _od_page(text_blocks=body)))

    # Optional text that the required gold also contains is never taken from the required copy.
    titled = _od_page(text_blocks=body, optional_blocks=[{"category_type": "header", "order": None, "text": "Results"}])
    assert sim(bare, titled) == pytest.approx(1.0)
    assert sim("Results\n\n" + bare, titled) == pytest.approx(1.0)
    # Nor from required text that only resembles a region (a running head paraphrasing a heading).
    near = _od_page(text_blocks=body, optional_blocks=[{"category_type": "header", "order": None, "text": "We tested 40 gadgets over two weeks"}])
    assert sim(bare, near) == pytest.approx(1.0)

    # A region transcribed in part, or split over lines, is region text too; one region's worth only.
    footer = "Advanced Widget Mathematics, 10th edition by E. Kreyszig. Copyright 2011 by Wiley and Sons"
    cut = _od_page(text_blocks=body, optional_blocks=[{"category_type": "footer", "order": None, "text": footer}])
    assert sim(bare + "\n\nAdvanced Widget Mathematics, 10th edition", cut) == pytest.approx(1.0)
    assert sim(bare + "\n\nAdvanced Widget Mathematics,\n10th edition by E. Kreyszig.\nCopyright 2011 by Wiley and Sons", cut) == pytest.approx(1.0)
    twice = bare + "\n\n" + "\n\n".join(["Advanced Widget Mathematics, 10th edition by E. Kreyszig."] * 2)
    assert sim(twice, cut) == pytest.approx(sim(bare + "\n\nAdvanced Widget Mathematics, 10th edition by E. Kreyszig.", _od_page(text_blocks=body)))


def test_gold_atx_heading_markers_are_stripped_like_the_prediction_side() -> None:
    """fs-i3kw: gold titles written "## Max Range" score like the prediction's own stripped "## ".

    The prediction side drops ATX markers before scoring; the gold kept them, so a byte-perfect transcription
    lost 3 characters per heading (7 of the 10 OmniDoc pages whose gold-only transcription scored below
    1.0; this fixture scored text 0.943).
    """
    page = _od_page(text_blocks=("## Max Range", "Targets beyond this range cannot be hit.", "# Cover", "Cover halves damage taken."))
    perfect = "\n\n".join(str(b["text"]) for b in page["text_blocks"])
    ev = evaluate_omnidocbench([page], [perfect])
    assert ev["text_similarity"] == pytest.approx(1.0)
    assert ev["reading_order_sim"] == pytest.approx(1.0)
    plain = perfect.replace("## ", "").replace("# ", "")
    assert evaluate_omnidocbench([page], [plain])["text_similarity"] == pytest.approx(1.0)


def test_display_math_does_not_cross_a_blank_line() -> None:
    """fs-i3kw: a stray "$$" inside one block no longer pairs with the next equation's opening "$$".

    OmniDoc page-bd6eb36e's gold code block holds two inline maths that abut ("$a$$ b$"); the display-math
    pattern ran from that "$$" across the next prose block to the following equation, so the byte-perfect
    transcription scored 0.665 (this fixture: text 0.377, formula 0.124). A blank line ends a Markdown paragraph,
    and display math lives inside one.
    """
    from fast_shared.outcome_eval import extract_latex_equations

    code = "for c = 3 : N\n\n$a_{rc}^{(3)} = a_{rc}^{(2)} $$ m_{r2} a_{2c}^{(2)}$,\n\nend"
    prose = "The new elements are written with superscript three to mark the third storage."
    eq = "$$\\left[\\begin{array}{cc|c}a & b & c\\\\ 0 & d & e\\end{array}\\right]$$"
    page = {
        "image_name": "i3kw.png",
        "text_blocks": [{"category_type": "code_txt", "order": 0, "text": code}, {"category_type": "text_block", "order": 1, "text": prose}],
        "tables": [],
        "equations": [{"category_type": "equation_isolated", "order": 2, "latex": eq}],
    }
    ev = evaluate_omnidocbench([page], ["\n\n".join([code, prose, eq])])
    assert ev["text_similarity"] == pytest.approx(1.0)
    assert ev["formula_norm_sim"] == pytest.approx(1.0)
    assert "a\nb" in extract_latex_equations("$$a\nb$$")
    assert extract_latex_equations("$$a\n\nb$$") == []


def test_gov_slice_keeps_the_page_run_and_cuts_blocks_at_the_page_end() -> None:
    """fs-i3kw: a page's gold is its run of the document, each block cut to what the page shows.

    The probe slicer kept any block whose first 48 characters occurred anywhere on the page: boilerplate in
    the previous document's tail, a heading repeated in another section, a phrase quoted inside an earlier
    block, and a block that runs onto the next page. The page's own text layer scored 0.822 on Federal
    Register 2026-23679 and 0.884 on US Code title 43 ch. 3 under recall; this fixture scored 0.905 (and the
    unrelated page below got the first four blocks).
    """
    doc = [
        "Department of Widgets",
        "Widget safety rule for the airworthiness of all class B widgets, effective upon publication.",
        "Summary: the department adopts a rule requiring inspection of every class B widget each year, and on",
        "Effective Date",
        "This rule takes effect thirty days after publication in the register.",
        "Editorial Notes",
        "Codification of this rule follows the widget code of 1998 as amended in later years.",
    ]
    gold = {"text_blocks": [{"category_type": "text_block", "order": i, "text": t} for i, t in enumerate(doc)], "tables": []}
    previous_tail = (
        "Effective Date\nThe previous rule takes effect at once.\nEditorial Notes\n"
        "Codification of this rule follows the gadget code of 1990 as amended once.\n"
    )
    page = previous_tail + "Department of Widgets\nWidget safety rule for the airworthiness of all class B wid-\ngets, effective upon publication.\n" + (
        "Summary: the department adopts a rule requiring inspection of every class B widget each year, and on\n"
        "VerDate Sep 11 2014 Jkt 271001 PO 00000 Frm 00033\n"
    )
    doc[2] += " failure removes it from service."  # the block runs onto the next page
    gold["text_blocks"][2]["text"] = doc[2]
    sliced = slice_gold_to_page_prefix(gold, page, n_pdf_pages=3)
    assert [b["order"] for b in sliced["text_blocks"]] == [0, 1, 2]
    assert sliced["text_blocks"][2]["text"].endswith("each year, and on")
    page_rec = {**sliced, "equations": [], "source": "govinfo_fr", "branch": "executive"}
    transcription = page.replace("wid-\ngets", "widgets")  # what the page shows, without the line-end hyphen
    assert evaluate_us_gov_ocr([page_rec], [transcription])["per_item_scores"][0] == pytest.approx(1.0)
    # A page that shows none of the document keeps no gold (no fallback to the first blocks).
    assert slice_gold_to_page_prefix(gold, "An unrelated page about gadgets only.", n_pdf_pages=3)["text_blocks"] == []
    # Single-page documents are not sliced.
    assert len(slice_gold_to_page_prefix(gold, page, n_pdf_pages=1)["text_blocks"]) == len(doc)


def test_load_us_gov_ocr_reslices_cached_gold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """fs-i3kw: paged gov items re-slice their gold from the cached raw files at load, so a slicer fix reaches
    existing caches without re-staging (the Federal Register API serves different documents over time)."""
    from fast_shared.outcome_eval import gov_corpora as gc

    xml = "<RULE><PREAMB><AGENCY>DEPARTMENT OF WIDGETS</AGENCY><SUBJECT>Widget safety rule</SUBJECT></PREAMB><SUPLINF><P>Second page text only.</P></SUPLINF></RULE>"
    root = tmp_path / "us_gov_ocr"
    (root / "files" / "fr").mkdir(parents=True)
    (root / "files" / "fr" / "w.pdf").write_bytes(b"%PDF-1.4\n")
    (root / "files" / "fr" / "w.xml").write_text(xml, encoding="utf-8")
    stale = [{"category_type": "text_block", "order": 2, "text": "Second page text only."}]
    item = {"id": "fr:w", "branch": "executive", "source": "govinfo_fr", "pdf_rel": "files/fr/w.pdf", "gold_rel": "files/fr/w.xml",
            "page_index": 0, "text_blocks": stale, "tables": [], "equations": []}
    (root / "manifest.json").write_text(json.dumps({"schema_version": 1, "items": [item]}), encoding="utf-8")
    monkeypatch.setattr(gc, "extract_born_digital_pdf_page_blocks", lambda path, *, page_index=0: (2, "DEPARTMENT OF WIDGETS Widget safety rule", []))
    fresh = load_us_gov_ocr(cache_dir=tmp_path, verify_checksums=False)
    assert [b["text"] for b in fresh[0]["text_blocks"]] == ["DEPARTMENT OF WIDGETS", "Widget safety rule"]
    staged = load_us_gov_ocr(cache_dir=tmp_path, verify_checksums=False, reslice_gold=False)
    assert staged[0]["text_blocks"] == stale


def test_gold_equation_holding_several_displays_scores_as_several_equations() -> None:
    """fs-i3kw: a gold det "$$a$$\\n$$b$$" is read as the two equations a prediction with that text yields.

    Four PureDocBench dets fuse several displays; the gold side kept one fused string while the prediction
    side extracted each display, so byte-perfect transcriptions scored formula 0.28-0.63 (this fixture 0.314).
    """
    fused = "$$ROI = (Gain - Cost) / Cost$$\n$$Precision = TP / (TP + FP)$$\n$$CAGR = (V_f / V_i)^{1/n} - 1$$"
    page = {
        "image_name": "i3kw.png",
        "text_blocks": [{"category_type": "text_block", "order": 0, "text": "Key metrics"}],
        "tables": [],
        "equations": [{"category_type": "equation_isolated", "order": 1, "latex": fused}],
    }
    assert evaluate_omnidocbench([page], ["Key metrics\n\n" + fused])["formula_norm_sim"] == pytest.approx(1.0)
    # One display with text outside it is left whole, as before.
    single = {**page, "equations": [{"category_type": "equation_isolated", "order": 1, "latex": "$$a = b + c$$"}]}
    assert evaluate_omnidocbench([single], ["Key metrics\n\n$$a = b + c$$"])["formula_norm_sim"] == pytest.approx(1.0)


def test_repeat_gate_measures_table_content_not_html_markup() -> None:
    """fs-i1hm: an HTML table must not read as a loop where the same table in GFM does not.

    Rows from the BUDGET-2027-PER-4-6 p36 tax expenditure table (the gold the engine transcribes). As HTML
    every cell adds ``td`` tokens, so runs like "30 30 30" become period-3 cycles: the raw text rate is 0.214
    against 0.114 for GFM. The gates must see the cell content, which is the same in both forms.
    """
    from fast_shared.outcome_eval.ocr import content_repeat_rate, evaluate_fintabnet_otsl, evaluate_omnidocbench

    years = [str(y) for y in range(2025, 2036)] + ["2026-2035"]
    rows = [
        ("19", "Qualified energy conservation bonds", "30 30 30 30 30 30 30 30 30 30 30 300"),
        ("21", "Credit for holding clean renewable energy bonds", "40 40 30 30 30 30 30 30 30 30 30 310"),
        ("22", "Energy production credit", "0 10 10 10 10 10 10 10 10 10 10 100"),
        ("23", "Energy investment credit", "730 500 390 220 60 40 50 40 50 40 30 1420"),
        ("25", "Zero-emission nuclear power production credit", "0 500 470 440 670 440 320 240 350 0 0 3430"),
        ("29", "Clean fuel production credit", "10 690 610 650 710 180 0 0 0 0 0 2840"),
        ("30", "Clean hydrogen production credit", "470 970 1650 2400 3000 3810 4410 4710 4970 5090 4610 35620"),
        ("31", "Tax credits for clean vehicles", "2900 790 0 0 0 0 0 0 0 0 0 790"),
        ("32", "Tax credits for refueling property", "0 10 0 0 0 0 0 0 0 0 0 10"),
        ("37", "Advanced energy property credit", "0 0 0 0 0 0 0 0 0 0 0 0"),
        ("38", "Advanced manufacturing production credit", "220 3680 3000 3090 3030 2760 2340 2070 1480 360 50 21860"),
        ("45", "Carbon oxide sequestration credit", "40 760 1170 1690 2140 2820 3340 3870 4170 4300 4360 28620"),
        ("84", "Advanced manufacturing investment credit", "620 1780 3680 4410 4290 2750 700 60 40 20 10 17740"),
        ("97", "Recovery Zone Bonds", "50 50 50 50 50 40 40 40 40 40 30 430"),
        ("102", "Tax credits for post-secondary education expenses", "2570 2570 2570 2600 2570 2540 2440 2390 2350 2310 2270 24610"),
        ("107", "Credit for holders of zone academy bonds", "30 30 30 30 30 30 30 30 30 30 30 300"),
        ("114", "Qualified school construction bonds", "550 540 540 530 520 510 500 510 510 500 500 5160"),
        ("119", "Adoption credit and exclusion", "0 580 430 430 430 430 440 430 440 460 470 4540"),
        ("135", "Refundable Premium Assistance Tax Credit", "109520 89510 83660 83470 86450 89370 94540 99920 105140 110540 116310 958910"),
        ("141", "Child credit", "42540 45170 48650 48840 51330 49710 52100 53080 55820 56770 59760 521230"),
        ("164", "Earned income tax credit", "67730 68860 71670 73290 75730 78250 80840 83680 86340 89300 92310 800270"),
        ("173", "Build America Bonds", "2170 2130 2090 2050 2010 1970 1930 1890 1850 1810 1770 19500"),
    ]
    grid = [["", "Total"] + [""] * 11, ["", ""] + years] + [[a, b, *v.split()] for a, b, v in rows]
    html = (
        '<table><tr><th colspan="2"></th><th colspan="12">Total</th></tr>'
        + "<tr><th></th><th></th>" + "".join(f"<th>{y}</th>" for y in years) + "</tr>"
        + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in grid[2:])
        + "</table>"
    )
    gfm = "\n".join(["| " + " | ".join(grid[0]) + " |", "|" + " --- |" * 14] + ["| " + " | ".join(r) + " |" for r in grid[1:]])

    # The trap: the raw word tokenizer reads the markup, and only the HTML form crosses the 0.15 loop line.
    assert repeat_4gram_rate(gfm) < 0.15 <= repeat_4gram_rate(html)
    # The gate: the same content measures the same in both forms, below the line.
    assert content_repeat_rate(html) == pytest.approx(content_repeat_rate(gfm), abs=0.01)
    assert content_repeat_rate(html) < 0.15
    assert content_repeat_rate("Plain prose with distinct words only.") == repeat_4gram_rate("Plain prose with distinct words only.")

    assert run_olmocr_unit_test({"type": "baseline"}, html) is True
    page = {"text_blocks": [], "tables": [{"html": html}], "equations": []}
    for pred in (html, gfm):
        ev = evaluate_omnidocbench([page], [pred])
        assert ev["repeat_loop_count"] == 0 and ev["per_item_valid"] == [True]
    ev_ftn = evaluate_fintabnet_otsl([{"gold_html": html}], [html])
    assert ev_ftn["repeat_loop_count"] == 0 and ev_ftn["per_item_valid"] == [True]

    # A real loop still trips the gate in either form: one row emitted twelve times.
    loop_row = grid[2]
    loop_html = "<table>" + ("<tr>" + "".join(f"<td>{c}</td>" for c in loop_row) + "</tr>") * 12 + "</table>"
    loop_gfm = "\n".join(["| " + " | ".join(loop_row) + " |", "|" + " --- |" * 14] + ["| " + " | ".join(loop_row) + " |"] * 11)
    assert content_repeat_rate(loop_html) >= 0.15 and content_repeat_rate(loop_gfm) >= 0.15
    assert run_olmocr_unit_test({"type": "baseline"}, loop_html) is False
