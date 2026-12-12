"""CPU unit tests for integrated `benchmark_outcomes.py`, `public_baselines.py`, and `benchmark_capabilities.py`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"


def _load_script(name: str, filename: str) -> ModuleType:
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    path = _SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_public_baselines_snapshot_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pub = _load_script("test_pub_baselines_mod", "public_baselines.py")
    monkeypatch.setenv("HF_HOME", str(tmp_path))

    repo_dir = tmp_path / "hub" / "models--zainmerchan--pplx-embed-v2-context-0.6b-mlx"
    snap_dir = repo_dir / "snapshots" / "abc1234"
    snap_dir.mkdir(parents=True)
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text("abc1234\n", encoding="utf-8")

    assert pub.resolve_hf_snapshot("zainmerchan/pplx-embed-v2-context-0.6b-mlx") == snap_dir
    assert pub.resolve_hf_snapshot("missing/model") is None


def test_public_baseline_preserves_worker_failure(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import subprocess

    pub = _load_script("test_public_worker_exit", "public_baselines.py")
    for code, stdout, stderr, expected in (
        (1, "", "ModuleNotFoundError: missing dependency", "worker_error"),
        (0, "model initialized\n", "", "parse_error"),
        (0, '{"status":"skipped","runtime":"unavailable"}\n', "", "unavailable"),
    ):
        completed = subprocess.CompletedProcess([], code, stdout, stderr)
        monkeypatch.setattr(pub, "run_subprocess_with_killpg", lambda *a, **kw: completed)
        rc = pub.main(["--package", "coreml-laya"])
        result = json.loads(capsys.readouterr().out)
        assert result["runtime"] == expected
        assert rc == (0 if expected == "unavailable" else 1)

    def _timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd=["python"], timeout=1)

    monkeypatch.setattr(pub, "run_subprocess_with_killpg", _timeout)
    rc_to = pub.main(["--package", "coreml-laya", "--timeout-sec", "1"])
    res_to = json.loads(capsys.readouterr().out)
    assert rc_to == 1 and res_to["runtime"] == "timeout"


def test_coreml_empty_compute_plan_preserves_unknown_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    from enum import Enum
    from fast_shared import coreai_pipeline
    from types import SimpleNamespace

    bench = _load_script("test_coreml_plan", "_coreml_bench.py")
    units = Enum("ComputeUnit", ["CPU_AND_GPU"])
    monkeypatch.setitem(sys.modules, "coremltools", SimpleNamespace(ComputeUnit=units))
    monkeypatch.setattr(coreai_pipeline, "inspect_coreml_bundle_placement", lambda *a, **kw: {"total_ops": 0})
    plan = bench._placement({"compiled_path": "Model.mlmodelc", "compute_units": "CPU_AND_GPU"})
    assert "no inspectable operations" in plan["text"]["error"]


def test_outcomes_public_baselines_and_flags(capsys: pytest.CaptureFixture[str]) -> None:
    out = _load_script("test_outcomes_mod", "benchmark_outcomes.py")

    # 1. --include-public-baselines expands fast-* packages cleanly in --dry-run
    rc = out.main(["run", "--dry-run", "--packages", "fast-bge-small,fast-pplx,fast-decision-models", "--include-public-baselines"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["packages"] == [
        "fast-bge-small",
        "public-bge-small",
        "coreml-bge-small",
        "fast-pplx",
        "public-pplx",
        "fast-decision-models",
        "public-laya",
        "coreai-laya",
        "public-kev-0.8b",
        "coreml-laya",
        "coreml-kev-0.8b",
    ]

    # 2. --packages public selects stock baseline specs directly
    rc_pub = out.main(["run", "--dry-run", "--packages", "public", "--skip-gpt-oss"])
    assert rc_pub == 0
    plan_pub = json.loads(capsys.readouterr().out)
    assert "public-bge-small" in plan_pub["packages"]
    assert "public-gpt-oss" not in plan_pub["packages"]

    # 3. Extra engine capability flags (--mtp-drafter, --mlp-dtype, --lm-head-mode, --coreai-variant)
    ns = out._parse_extra_flags(["--mtp-drafter", "--mlp-dtype", "quantized", "--lm-head-mode", "bf16_mpp", "--coreai-variant", "fp4_fp8"])
    assert ns.mtp_drafter is True
    assert ns.mlp_dtype == "quantized"
    assert ns.lm_head_mode == "bf16_mpp"
    assert ns.coreai_variant == "fp4_fp8"

    # 4. Paired public comparison math (EOT speedup + paired SE)
    comps = out.compute_public_comparisons(
        [
            {
                "package": "fast-pplx",
                "config_label": "hetero2",
                "category": 1,
                "benchmark": "NanoBEIR+LegalBench",
                "status": "ok",
                "objective_score_e2e": 0.725,
                "effective_outcome_per_sec": 1.724,
                "per_item_effective_scores": [0.8, 0.7, 0.9, 0.5],
            },
            {
                "package": "public-pplx",
                "config_label": "pplx-context-mlx-zainmerchan-f16",
                "category": 1,
                "benchmark": "NanoBEIR+LegalBench",
                "status": "ok",
                "objective_score_e2e": 0.725,
                "effective_outcome_per_sec": 0.862,
                "per_item_effective_scores": [0.8, 0.7, 0.9, 0.5],
            },
        ]
    )
    assert len(comps) == 1
    assert comps[0]["eot_speedup_vs_stock"] == pytest.approx(2.0, rel=1e-3)
    assert comps[0]["se_paired"] == 0.0


def test_required_generation_grammar_failure_identifies_the_item() -> None:
    out = _load_script("required_grammar_runner", "benchmark_outcomes.py")
    seen = []
    def compile_schema(schema, *, whitespace_flexible):
        seen.append(whitespace_flexible)
        if "not" in schema:
            raise ValueError("unsupported keyword")
        return "compiled"

    assert out._compile_required_grammars("fast-gemma4", [{}], compile_schema, whitespace_flexible=None) == ["compiled"]
    with pytest.raises(ValueError, match="fast-gemma4 input 1: unsupported keyword"):
        out._compile_required_grammars("fast-gemma4", [{}, {"not": {}}], compile_schema, whitespace_flexible=False)
    with pytest.raises(ValueError, match="Missing required schema for fast-gemma4 input 1"):
        out._compile_required_grammars("fast-gemma4", [{}, None], compile_schema, whitespace_flexible=True)
    assert seen == [None, False, False, True]


def test_outcome_llm_batch_policy_by_host_engine_and_category() -> None:
    pick = _load_script("outcome_batch_policy", "benchmark_outcomes.py")._outcome_llm_batch
    gemma_pair = ("fast-gemma4", "public-gemma4")
    # 20 GB up to 36 GB (receipt docs/benchmarks/m5-runner-batch-20261129.json, measured on the 24 GB M5 only):
    # fast-gemma4 128; stock 32 on Cat 3, 64 on Cat 4.
    for gb in (20.0, 23.9, 24.0, 28.5, 35.9):
        assert [pick("fast-gemma4", cat, gb, None) for cat in (3, 4)] == [128, 128]
        assert [pick("public-gemma4", cat, gb, None) for cat in (3, 4)] == [32, 64]
    # Unmeasured hosts keep their earlier defaults: 64 at 36 GB or more; 32 under 20 GB and with a failed probe (0).
    for gb in (36.0, 48.0, 128.0):
        assert {pick(pkg, cat, gb, None) for pkg in gemma_pair for cat in (3, 4)} == {64}
    for gb in (0.0, 8.0, 16.0, 19.9):
        assert {pick(pkg, cat, gb, None) for pkg in gemma_pair for cat in (3, 4)} == {32}
    # An explicit --batch-size wins on every host; only the stock arm is capped, at 64. (Before, hosts at 28.5 GB or
    # less cut stock requests to 32 inside the adapter, which also overrode any default above 32.)
    for gb in (0.0, 16.0, 24.0, 28.5, 36.0, 48.0):
        for cat in (3, 4):
            assert pick("fast-gemma4", cat, gb, 200) == 200
            assert pick("public-gemma4", cat, gb, 16) == 16
            assert pick("public-gemma4", cat, gb, 64) == 64
            assert pick("public-gemma4", cat, gb, 200) == 64
    # Other engines keep their category-independent defaults and the gpt-oss clamp.
    for cat in (3, 4):
        assert [pick("fast-qwen3", cat, gb, None) for gb in (0.0, 24.0, 48.0)] == [32, 16, 32]
        assert [pick("fast-qwen4", cat, gb, None) for gb in (0.0, 24.0, 48.0)] == [8, 1, 8]
        assert [pick("public-qwen4", cat, gb, None) for gb in (0.0, 24.0, 48.0)] == [4, 1, 4]
        assert [pick("public-gpt-oss", cat, gb, None) for gb in (0.0, 24.0, 48.0)] == [16, 8, 16]
        assert pick("fast-gpt-oss", cat, 24.0, 32) == 8 and pick("fast-gpt-oss", cat, 48.0, 32) == 32
        assert pick("coreai-gemma4", cat, 24.0, None) == 16


def _stub_mlx_vlm(monkeypatch: pytest.MonkeyPatch, chunks: list[tuple[str, int]]) -> None:
    """Stand-in `mlx_vlm` for the real stock adapter: records (first prompt, size) of every batch it is handed."""

    class _Tok:
        def apply_chat_template(self, msgs: list[dict[str, str]], **_kw: Any) -> str:
            return msgs[-1]["content"]

        def encode(self, _text: str, add_special_tokens: bool = False) -> list[int]:
            return [1, 2]

    def _batch_generate(_model: Any, _proc: Any, *, prompts: list[str], **_kw: Any) -> Any:
        chunks.append((prompts[0], len(prompts)))
        return SimpleNamespace(texts=["ok"] * len(prompts))

    def _generate(_model: Any, _proc: Any, prompt: str, **_kw: Any) -> Any:
        chunks.append((prompt, 1))
        return SimpleNamespace(text="ok")

    fake = SimpleNamespace(load=lambda _p: (object(), SimpleNamespace(tokenizer=_Tok())), batch_generate=_batch_generate, generate=_generate)
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake)


def _real_stock_backends(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    backends = _load_script("real_stock_backends", "_outcome_public_backends.py")
    monkeypatch.setattr(backends, "resolve_hf_snapshot", lambda _repo: tmp_path)
    monkeypatch.setattr(backends, "stock_hf_model_files", lambda _p: [])
    monkeypatch.setitem(sys.modules, "_outcome_public_backends", backends)
    return backends


def test_stock_gemma_adapter_chunks_by_given_batch_and_reports_it_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chunks: list[tuple[str, int]] = []
    _stub_mlx_vlm(monkeypatch, chunks)
    sizes = lambda: [n for _p, n in chunks]  # noqa: E731
    adapter = _real_stock_backends(monkeypatch, tmp_path).build_public_llm_adapter("public-gemma4", batch_size=32, host_mem_gb=24.0)
    # A per-call batch wins over the build-time one, on any host, and the report states it and the largest chunk run.
    stats = adapter.generate_fn(["p"] * 150, batch_size=64)[3]
    assert sizes() == [64, 64, 22] and (stats["batch_size"], stats["largest_batch_used"]) == (64, 64)
    chunks.clear()
    stats = adapter.generate_fn(["p"] * 5)[3]
    assert sizes() == [5] and (stats["batch_size"], stats["largest_batch_used"]) == (32, 5)
    chunks.clear()
    small_host = _real_stock_backends(monkeypatch, tmp_path).build_public_llm_adapter("public-gemma4", batch_size=64, host_mem_gb=16.0)
    stats = small_host.generate_fn(["p"] * 100)[3]
    assert sizes() == [64, 36] and (stats["batch_size"], stats["largest_batch_used"]) == (64, 64)


def test_gemma_pair_batch_reaches_engine_and_stock_adapter_by_category_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _load_script("gemma_pair_batch_worker", "benchmark_outcomes.py")
    monkeypatch.setattr(out, "FourBucketMemoryProbe", lambda **_kw: None)
    monkeypatch.setattr(out, "DeviceMemoryGuard", lambda: SimpleNamespace(arm=lambda: None, check=lambda: (True, None)))
    monkeypatch.setattr(out, "_memory_4bucket_dict", lambda _p: {"combined_with_model_mapped_gb": 2.0})
    n_items = {"n": 150}

    def _items(**fields: Any) -> Any:
        return lambda **_kw: [{"id": f"x{i}", **fields} for i in range(n_items["n"])]

    def _scored(items: list[Any], *_a: Any, **_k: Any) -> dict[str, Any]:
        n = len(items)
        keys = ("prompt_loose_acc", "exact_accuracy", "verified_accuracy", "grounded_field_f1", "valid_schema_rate", "overall_ast_acc", "abstention_acc")
        return {**dict.fromkeys(keys, 1.0), "repeat_4gram_rate": 0.0, "repeat_loop_count": 0, "per_item_valid": [True] * n, "per_item_scores": [1.0] * n}

    monkeypatch.setattr(out, "load_ifbench_test", _items(prompt="c3", instruction_id_list=[], kwargs=[]))
    monkeypatch.setattr(out, "load_mmlu_redux", _items())
    monkeypatch.setattr(out, "load_math_500", _items())
    monkeypatch.setattr(out, "load_liquidai_extraction", _items(schema={}))
    monkeypatch.setattr(out, "load_bfcl_v3", _items(functions=[]))
    monkeypatch.setattr(out, "load_jsonschemabench", lambda **_kw: [])
    monkeypatch.setattr(out, "evaluate_jsonschemabench_compiler", lambda *_a, **_k: {"compile_success_rate": 1.0, "gct_p50_ms": 0.0})
    for name, tag in (("_format_mmlu_prompt", "c3"), ("_format_math_prompt", "c3"), ("_format_liquidai_prompt", "c4"), ("_format_bfcl_prompt", "c4")):
        monkeypatch.setattr(out, name, lambda _it, tag=tag: tag)
    for name in ("evaluate_instruction_following", "evaluate_mmlu_redux", "evaluate_math_500", "evaluate_structured_extraction", "evaluate_bfcl_v3"):
        monkeypatch.setattr(out, name, _scored)

    chunks: list[tuple[str, int]] = []  # (first prompt, batch size) the engine or mlx_vlm actually received

    class _FakeEng:
        tokenizer = SimpleNamespace(llguidance_tokenizer=lambda: None)
        model = SimpleNamespace(model_dir=tmp_path, vocab_size=1000)

        def generate_batch(self, prompts: list[str], **kw: Any) -> Any:
            chunks.append((prompts[0], kw["batch_size"]))
            items = [SimpleNamespace(text="ok", finish_reason="stop", token_ids=[1]) for _ in prompts]
            return SimpleNamespace(items=items, stats={"completion_tokens": len(prompts)})

        def close(self) -> None:
            pass

    import fast_gemma4.engine as g4_eng_mod

    monkeypatch.setattr(g4_eng_mod, "FastGemma4Engine", lambda **_kw: _FakeEng())
    _stub_mlx_vlm(monkeypatch, chunks)  # the stock arm runs the real adapter, so a clamp inside it is visible here
    _real_stock_backends(monkeypatch, tmp_path)

    def _run(pkg: str, host_gb: float, *flags: str, n: int = 150) -> dict[int, tuple[int, int, int]]:
        """Per category: (largest batch the engine or mlx_vlm received, recorded batch_size, recorded largest_batch_used)."""
        n_items["n"] = n
        chunks.clear()
        recs = out._run_llm_worker(
            pkg, tier="tier1", config_label="t", extra=out._parse_extra_flags(["--categories", "3,4", "--no-llguidance", *flags]),
            lock={"datasets": {"mmlu_redux_2": {"subjects": ["math"]}}}, cache_dir=tmp_path, local_files_only=True,
            max_items=None, smoke=False, include_unconstrained=False, home=tmp_path, host_mem_gb=host_gb,
        )
        diag = {rec["category"]: rec["diagnostics"] for rec in recs}
        seen = {cat: max(n for tag, n in chunks if tag == f"c{cat}") for cat in (3, 4)}  # the warmup prompt has no tag
        return {cat: (seen[cat], diag[cat].get("batch_size"), diag[cat].get("largest_batch_used")) for cat in (3, 4)}

    # Each category's calls run at its own batch, and both engines' records state the limit and what actually ran.
    assert _run("fast-gemma4", 24.0) == {3: (128, 128, 128), 4: (128, 128, 128)}
    assert _run("public-gemma4", 24.0) == {3: (32, 32, 32), 4: (64, 64, 64)}
    assert _run("fast-gemma4", 48.0) == {3: (64, 64, 64), 4: (64, 64, 64)}
    assert _run("public-gemma4", 48.0) == {3: (64, 64, 64), 4: (64, 64, 64)}
    assert _run("fast-gemma4", 16.0) == {3: (32, 32, 32), 4: (32, 32, 32)}
    assert _run("public-gemma4", 16.0) == {3: (32, 32, 32), 4: (32, 32, 32)}
    assert _run("public-gemma4", 16.0, "--batch-size", "64") == {3: (64, 64, 64), 4: (64, 64, 64)}
    assert _run("fast-gemma4", 24.0, "--batch-size", "16") == {3: (16, 16, 16), 4: (16, 16, 16)}
    # Fewer prompts than the batch: the limit stays, and largest_batch_used says what ran.
    assert _run("fast-gemma4", 24.0, n=5) == {3: (5, 128, 5), 4: (5, 128, 5)}
    assert _run("public-gemma4", 24.0, n=5) == {3: (5, 32, 5), 4: (5, 64, 5)}


def test_engaged_decode_path_labels_qwen_and_gemma_stats() -> None:
    out = _load_script("decode_path_label", "benchmark_outcomes.py")
    # fast-qwen3 names its own path; the label passes through even when `rolling` is also set.
    assert out._engaged_decode_path({"decode_path": "rolling_b_reduced_for_kv", "rolling": True}) == "rolling_b_reduced_for_kv"
    assert out._engaged_decode_path({"decode_path": "static_fallback"}) == "static_fallback"
    # fast-gemma4 reports only `rolling` (static waves when False).
    assert out._engaged_decode_path({"rolling": True, "waves": 1}) == "rolling"
    assert out._engaged_decode_path({"rolling": False, "waves": 3}) == "static"
    # Backends that report neither (gpt-oss, public adapters, empty batches) get no label.
    assert out._engaged_decode_path({"completion_tokens": 0, "mask_fallbacks": 0}) is None


def test_retrieval_run_abba_and_compare_require_all_selected_queries(tmp_path, monkeypatch, capsys) -> None:
    out = _load_script("retrieval_gate_runner", "benchmark_outcomes.py")
    ids = ["unjudged", "miss", "hit"]
    ranking = {"per_query_ids": ["hit", "miss"], "per_query_valid": [True, True], "per_query_ndcg": [1.0, 0.0]}
    valid, scores, coverage = out._retrieval_query_outcomes(ids, ranking, "per_query_ndcg")
    assert valid == [False, True, True] and scores == [0, 0, 1]
    assert coverage["unscored_query_ids"] == ["unjudged"]
    assert coverage["n_queries"] == 3 and coverage["n_valid_queries"] == 2

    def record(valid_flags, parts):
        return out._build_record(
            package="fast-pplx", category=1, config_label="gpu", benchmark="retrieval",
            valid_flags=valid_flags, item_scores=scores, wall_sec=1.0, diagnostics={},
            memory_4bucket_gb={}, sub_benchmarks=parts, host_mem_gb=48.0,
        )

    complete = record([True] * 3, {})
    partial = record(valid, {"short": coverage})
    assert complete["gate_verdict"] == "PASS"
    assert partial["retrieval_coverage_status"] == "INCOMPLETE" and partial["gate_verdict"] == "FAIL"
    assert record([True] * 3, {"isolated": coverage})["gate_verdict"] == "FAIL"
    repeated = out._aggregate_abba_records([[complete], [partial]])[0]
    assert repeated["gate_verdict"] == "FAIL" and repeated["incomplete_retrieval_repeats"] == [2]

    monkeypatch.setattr(out, "_hw_lock", out._null_ctx)
    monkeypatch.setattr(out, "_spawn_isolated_worker", lambda **kw: [partial])
    assert out.main(["run", "--packages", "fast-pplx", "--allow-contended"]) == 1
    assert "2/3" in capsys.readouterr().out

    report = tmp_path / "archive.json"
    # Legacy snapshots could report PASS even for incomplete retrieval.
    report.write_text(json.dumps({"results": [dict(partial, gate_verdict="PASS")]}))
    assert out.main(["compare", str(report), str(report)]) == 1
    assert json.loads(capsys.readouterr().out)["comparisons"][0]["retrieval_coverage_pass"] is False

    # Same counts with a different query order cannot establish paired non-inferiority.
    _, _, ordered = out._retrieval_query_outcomes(["hit", "miss"], ranking, "per_query_ndcg")
    _, _, reordered = out._retrieval_query_outcomes(["miss", "hit"], ranking, "per_query_ndcg")
    assert ordered["ordered_query_ids_sha256"] != reordered["ordered_query_ids_sha256"]
    a, b = [record([True] * 3, {"short": c}) for c in (ordered, reordered)]
    changed = out.evaluate_promotion_gates(a, b)
    assert changed.verdict == "FAIL" and changed.quality_status == "UNRESOLVED" and changed.n_paired == 0


def test_capabilities_suite_dry_run_and_formatting(capsys: pytest.CaptureFixture[str]) -> None:
    cap = _load_script("test_capabilities_mod", "benchmark_capabilities.py")

    rc = cap.main(["--dry-run", "--suites", "qlora-packing,mtp-speculative,prefix-tree"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["suites"] == ["qlora-packing", "mtp-speculative", "prefix-tree"]

    with pytest.raises(ValueError, match="Unknown suite"):
        cap.select_suites("nonexistent-suite")

    md = cap.format_capabilities_markdown(
        [
            {
                "suite": "prefix-tree",
                "fast_metric": "B=1 46.3 q/s | B=8 22.6 q/s",
                "stock_baseline": "mlx-lm kev-8bit: B=8 8.73 q/s",
                "speedup_vs_stock": 2.59,
                "peak_gb": 1.78,
                "status": "ok",
            }
        ]
    )
    assert "`prefix-tree`" in md
    assert "`2.59x`" in md


def test_mtp_counts_each_timed_arm_and_preserves_per_prompt_agreement(tmp_path, monkeypatch):
    cap = _load_script("capability_mtp_counts", "benchmark_capabilities.py")
    clock = [0.0]
    monkeypatch.setattr(cap, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    class Engine:
        def __init__(self, **kwargs):
            pass

        def generate_batch(self, prompts, *, speculative, **kwargs):
            clock[0] += 1.0 if speculative else 2.0
            items = [SimpleNamespace(token_ids=[1] if speculative and i % 2 else [1, 2]) for i in range(len(prompts))]
            return SimpleNamespace(items=items)

        def close(self):
            pass

    fixture = ("system", "schema", list("abcd"))
    monkeypatch.setitem(sys.modules, "fast_gemma4.cli", SimpleNamespace(_load_fixture_dataset=lambda _: fixture))
    monkeypatch.setitem(sys.modules, "fast_gemma4.engine", SimpleNamespace(FastGemma4Engine=Engine))
    monkeypatch.setitem(sys.modules, "fast_gemma4.mtp_drafter", SimpleNamespace(resolve_mtp_drafter_dir=lambda **kw: tmp_path))
    monkeypatch.setitem(sys.modules, "fast_gemma4.paths", SimpleNamespace(resolve_paths=lambda home: home))
    monkeypatch.setattr(cap, "resolve_pkg_home", lambda *args: tmp_path)
    monkeypatch.setattr(cap, "get_unified_memory_footprint", lambda: {"peak_footprint_gb": 1})
    args = SimpleNamespace(abba_rounds=1, public_python=str(tmp_path / "missing"))
    result = cap._run_mtp_speculative(args)
    assert result["greedy_exact_token_matches"] == "6/10"
    assert result["speedup_vs_stock"] is None and result["b4_speedup_vs_stock"] is None
    four = result["workloads"]["json_b4"]
    assert four["ar_output_tokens"] == 8 and four["mtp_output_tokens"] == four["total_out_tokens"] == 6
    assert four["ar_tok_s"] == 4 and four["mtp_tok_s"] == 6
    assert four["elapsed_speedup_vs_ar"] == four["speedup_vs_ar"] == 2
    assert four["token_rate_ratio_vs_ar"] == 1.5
    assert four["exact_output_by_prompt"] == [True, False, True, False]
    assert len(four["samples"]["mtp"]) == 2

    stock_python = tmp_path / "stock"
    stock_python.touch()
    args.public_python = str(stock_python)
    receipt = {"status": "ok", "json_b1_tok_s": 1, "json_b4_tok_s": 3,
               "json_b1": {"median_seconds": 3}, "json_b4": {"median_seconds": 4}}
    monkeypatch.setattr(cap.subprocess, "run", lambda *args, **kw: SimpleNamespace(returncode=0, stdout=json.dumps(receipt)))
    result = cap._run_mtp_speculative(args)
    assert result["b4_speedup_vs_stock"] == result["workloads"]["json_b4"]["token_rate_ratio_vs_stock"] == 2
    assert result["workloads"]["json_b4"]["elapsed_speedup_vs_stock"] == 4


def test_decoding_reports_missing_counts_and_short_batches():
    cap = _load_script("capability_token_count_failures", "benchmark_capabilities.py")
    assert cap._stock_generated_token_count(SimpleNamespace(generation_tokens=12), 1) == 12
    assert cap._stock_generated_token_count(SimpleNamespace(texts=["a", "b"], generation_tokens=[2, 3]), 2) == 5
    assert cap._stock_generated_token_count(SimpleNamespace(texts=["a", "b"], stats=SimpleNamespace(generation_tokens=7)), 2) == 7
    with pytest.raises(ValueError, match="generated-token count"):
        cap._stock_generated_token_count(SimpleNamespace(text="an ambiguous token count"), 1)
    with pytest.raises(ValueError, match="number of completions"):
        cap._stock_generated_token_count(SimpleNamespace(texts=["short"]), 2)
    with pytest.raises(ValueError, match="1 completions for 2"):
        result = SimpleNamespace(items=[SimpleNamespace(token_ids=[1])])
        cap._measure_mtp_pair(lambda: result, lambda: result, batch_size=2, rounds=1)


def test_qlora_report_checks_targets_and_distinguishes_repeated_inputs():
    cap = _load_script("capability_training_counts", "benchmark_capabilities.py")
    original = [([1, 2, 3, 4, 5], 2), ([1, 2, 8, 9], 3)]
    run = {"examples": 2, "supervised_tokens": 4, "logical_input_tokens": 7,
           "optimizer_steps": 2, "elapsed_seconds": 2, "peak_gb": 1.0}
    stock = cap._qlora_regime_report(original, [run, run], prompt_copies=1, pack_tokens=0)
    packed = cap._qlora_regime_report(original, [{**run, "optimizer_steps": 1}], prompt_copies=1, pack_tokens=2048)
    repeated = [([1, 1, 1, 1, 2, 3, 4, 5], 5)]
    shared_run = dict(run, examples=1, supervised_tokens=3, logical_input_tokens=7, optimizer_steps=1)
    shared = cap._qlora_regime_report(repeated, [shared_run], prompt_copies=4, pack_tokens=2048)
    assert stock["input_ids_and_prompt_lengths_sha256"] == packed["input_ids_and_prompt_lengths_sha256"]
    assert shared["input_ids_and_prompt_lengths_sha256"] != packed["input_ids_and_prompt_lengths_sha256"]
    assert stock["supervised_tokens_per_sec"] == 2 and stock["examples_per_sec"] == 1
    assert stock["tok_s"] == 3.5 and stock["elapsed_seconds"] == 2
    assert stock["optimizer_steps_per_pass"] == [2, 2] and packed["optimizer_steps_per_pass"] == [1]
    assert shared["examples"] == 1 and shared["system_instruction_copies"] == 4
    with pytest.raises(ValueError, match="QLoRA pass trained on"):
        cap._qlora_regime_report(original, [{**run, "supervised_tokens": 7}], prompt_copies=1, pack_tokens=0)


def test_parallel_coreml_reports_failed_predictions_and_changed_vectors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse

    import numpy as np

    cap = _load_script("test_parallel_coreml_capability", "benchmark_capabilities.py")
    weights = tmp_path / "artifacts" / "weights" / "bge_small_f16.npz"
    weights.parent.mkdir(parents=True)
    weights.touch()
    monkeypatch.setattr(cap, "resolve_pkg_home", lambda *_: tmp_path)
    monkeypatch.setattr(cap.subprocess, "check_call", lambda *a, **kw: 0)
    monkeypatch.setattr(cap, "get_unified_memory_footprint", lambda: {"peak_footprint_gb": 1.0})
    args = argparse.Namespace(abba_rounds=1)

    def failed_prediction(*_args):
        raise AttributeError("embedding call unavailable")

    monkeypatch.setattr(cap, "_predict_bge_buckets", failed_prediction)
    failed = cap._run_parallel_coreml(args)
    assert failed["status"] == "failed"
    assert "embedding call unavailable" in failed["embedding_comparison"]["reason"]
    assert "min_cosine" not in failed["embedding_comparison"]

    def changed_prediction(_home, build):
        vector = [0, 1] if build.name.endswith("j4") else [1, 0]
        return {"example.mlmodelc": np.array([vector], dtype=np.float32)}

    monkeypatch.setattr(cap, "_predict_bge_buckets", changed_prediction)
    changed = cap._run_parallel_coreml(args)
    assert changed["status"] == "failed"
    assert changed["embedding_comparison"]["min_cosine"] == 0.0
    assert changed["embedding_comparison"]["all_bit_identical"] is False


def test_coreai_subprocess_client_preamble_and_telemetry_cpu(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from _outcome_public_backends import (  # type: ignore[import-not-found]
        _CoreAiSubprocessClient,
        _build_coreai_daemon_env,
    )

    env = _build_coreai_daemon_env({})
    assert "fast-shared/src" in env["PYTHONPATH"]

    fake_daemon = """
telem = _DaemonTelemetry([sys.argv[1]])
telem.mark_loaded(None, 12.5)
sys.stdout.write("READY\\n")
sys.stdout.flush()
for line in sys.stdin:
    req = json.loads(line)
    if req.get("cmd") == "quit":
        sys.stdout.write(json.dumps(telem.payload(final=True)) + "\\n")
        sys.stdout.flush()
        break
    telem.record_infer(float(req["ms"]))
    sys.stdout.write(json.dumps({"ok": True, **telem.payload()}) + "\\n")
    sys.stdout.flush()
"""
    client = _CoreAiSubprocessClient(
        cmd=[sys.executable],
        daemon_script=fake_daemon,
        script_name="fake_coreai_daemon.py",
        script_args=[tmp_path],
        prefix="test_coreai_client_",
    )
    try:
        r1 = client.request({"ms": 4.0})
        assert r1["ok"] is True
        client.request({"ms": 1.0})
        client.request({"ms": 1.5})
    finally:
        telem = client.close()

    assert telem["peak_gb"] > 0.0
    assert telem["four_bucket_metrics"]["rusage_version"] == 6
    assert telem["cold_warm_latency"]["cold_load_ms"] == 12.5
    assert telem["cold_warm_latency"]["cold_first_infer_ms"] == 4.0
    assert telem["cold_warm_latency"]["warm_count"] == 2
    assert telem["cold_warm_latency"]["warm_median_ms"] == 1.25

    class _BadProc:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            import io

            self.stdin = io.StringIO()
            self.stdout = io.StringIO("CRASHED\n")
            self.killed = False

        def kill(self) -> None:
            self.killed = True

    with pytest.raises(RuntimeError, match="failed to start"):
        _CoreAiSubprocessClient(
            cmd=[sys.executable],
            daemon_script="pass",
            popen_cls=_BadProc,
        )


def test_benchmark_outcomes_merge_daemon_telemetry_schema_cpu() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_outcomes as bo  # type: ignore[import-not-found]

    mem4: dict[str, float] = {
        "mlx_peak_gb": 0.0,
        "phys_footprint_gb": 0.05,
        "peak_footprint_gb": 0.05,
        "model_mapped_gb": 0.0,
        "neural_nofootprint_gb": 0.0,
        "combined_with_model_mapped_gb": 0.05,
    }
    diag: dict[str, object] = {}
    telem = {
        "peak_gb": 1.75,
        "four_bucket_metrics": {
            "rusage_version": 6,
            "neural_nofootprint_mb": 128.0,
            "mapped_model_mb": 256.0,
            "ane_daemon_footprint_delta_mb": 42.5,
            "combined_with_model_mapped_gb": 1.85,
        },
        "cold_warm_latency": {
            "cold_load_ms": 50.0,
            "cold_first_infer_ms": 10.0,
            "warm_count": 3,
            "warm_median_ms": 2.0,
        },
        "asset_summary": {"asset_valid": True, "storage_types": {"fp16": 4}},
        "profiler_available": True,
    }
    bo._merge_daemon_telemetry(mem4, diag, telem)
    mib_to_gb = (1024.0 * 1024.0) / 1e9
    assert mem4["peak_footprint_gb"] == 1.75
    assert mem4["combined_with_model_mapped_gb"] == 1.85
    assert mem4["neural_nofootprint_gb"] == round(128.0 * mib_to_gb, 4)
    assert mem4["model_mapped_gb"] == round(256.0 * mib_to_gb, 4)
    assert mem4["ane_daemon_footprint_delta_mb"] == 42.5
    assert diag["daemon_four_bucket_metrics"]["rusage_version"] == 6
    assert diag["cold_warm_latency"]["warm_median_ms"] == 2.0
    assert diag["asset_summary"]["asset_valid"] is True
    assert diag["profiler_available"] is True


def test_inspect_aimodel_asset_uses_authoring_load_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sys
    import types

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import _outcome_public_backends as opb  # type: ignore[import-not-found]

    fake_bundle = tmp_path / "demo.aimodel"
    fake_bundle.mkdir()

    class _FakeSummary:
        storage_types = [("Float16", 12), ("Int8", 34)]
        compute_types = ["Float16", "Int8"]
        operation_distribution = [("conv2d", 4)]

    class _FakeAsset:
        @classmethod
        def load(cls, path: str) -> "_FakeAsset":
            assert path == str(fake_bundle)
            return cls()

        def is_valid(self, path: Path) -> bool:
            assert path == fake_bundle
            return True

        def summary(self, *, include_statistics: bool = False) -> _FakeSummary:
            assert include_statistics is True
            return _FakeSummary()

    # Execute _COREAI_DAEMON_PREAMBLE directly so we exercise the subprocess daemon code path
    # and confirm coreai.authoring.AIModelAsset.load is preferred without requiring coreai.runtime.
    monkeypatch.setitem(sys.modules, "coreai", types.ModuleType("coreai"))
    monkeypatch.setitem(sys.modules, "coreai.authoring", types.SimpleNamespace(AIModelAsset=_FakeAsset))
    monkeypatch.setitem(sys.modules, "coreai.runtime", types.ModuleType("coreai.runtime"))

    daemon_ns: dict[str, object] = {}
    exec(compile(opb._COREAI_DAEMON_PREAMBLE, "<_COREAI_DAEMON_PREAMBLE>", "exec"), daemon_ns)
    inspect_fn = daemon_ns["_inspect_aimodel_asset"]
    assert callable(inspect_fn)
    res = inspect_fn(fake_bundle)
    assert res == {
        "asset_valid": True,
        "path": str(fake_bundle),
        "storage_types": [("Float16", 12), ("Int8", 34)],
        "compute_types": ["Float16", "Int8"],
        "operation_distribution": [("conv2d", 4)],
    }


def test_coreml_package_expansion_and_comparisons_cpu(capsys: pytest.CaptureFixture[str]) -> None:
    out = _load_script("test_outcomes_coreml_mod", "benchmark_outcomes.py")

    rc = out.main(["run", "--dry-run", "--packages", "coreml"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["packages"] == [
        "coreml-bge-small",
        "coreml-embeddinggemma-2-fp16",
        "coreml-embeddinggemma-2-int8",
        "coreml-laya",
        "coreml-kev-0.8b",
    ]

    comps = out.compute_public_comparisons(
        [
            {
                "package": "fast-embeddinggemma-2",
                "config_label": "hetero",
                "category": 1,
                "benchmark": "NanoBEIR+LegalBench",
                "status": "ok",
                "objective_score_e2e": 0.54,
                "effective_outcome_per_sec": 4.0,
                "per_item_effective_scores": [0.6, 0.5, 0.7, 0.36],
            },
            {
                "package": "coreml-embeddinggemma-2-int8",
                "config_label": "coreml-emb2-int8-ane",
                "category": 1,
                "benchmark": "NanoBEIR+LegalBench",
                "status": "ok",
                "objective_score_e2e": 0.50,
                "effective_outcome_per_sec": 2.0,
                "per_item_effective_scores": [0.55, 0.45, 0.65, 0.35],
            },
            {
                "package": "fast-decision-models",
                "config_label": "laya_ane",
                "category": 2,
                "benchmark": "RAGTruth+CLINC150+RewardBench2",
                "status": "ok",
                "diagnostics": {"backend": "laya-ane"},
                "objective_score_e2e": 0.72,
                "effective_outcome_per_sec": 6.0,
                "per_item_effective_scores": [1.0, 0.0, 1.0, 0.88],
            },
            {
                "package": "coreml-laya",
                "config_label": "coreml_laya_ane",
                "category": 2,
                "benchmark": "RAGTruth+CLINC150+RewardBench2",
                "status": "ok",
                "diagnostics": {"backend": "coreml-laya"},
                "objective_score_e2e": 0.72,
                "effective_outcome_per_sec": 3.0,
                "per_item_effective_scores": [1.0, 0.0, 1.0, 0.88],
            },
            {
                "package": "fast-decision-models",
                "config_label": "kev_08b_w8",
                "category": 2,
                "benchmark": "RAGTruth+CLINC150+RewardBench2",
                "status": "ok",
                "diagnostics": {"backend": "kev-0.8b"},
                "objective_score_e2e": 0.78,
                "effective_outcome_per_sec": 5.0,
                "per_item_effective_scores": [1.0, 1.0, 0.6, 0.52],
            },
            {
                "package": "coreml-kev-0.8b",
                "config_label": "coreml_kev_08b_fp16_gpu",
                "category": 2,
                "benchmark": "RAGTruth+CLINC150+RewardBench2",
                "status": "ok",
                "diagnostics": {"backend": "coreml-kev-0.8b"},
                "objective_score_e2e": 0.78,
                "effective_outcome_per_sec": 2.5,
                "per_item_effective_scores": [1.0, 1.0, 0.6, 0.52],
            },
        ]
    )
    by_stock = {c["stock_package"]: c for c in comps}
    assert set(by_stock) == {"coreml-embeddinggemma-2-int8", "coreml-laya", "coreml-kev-0.8b"}
    assert by_stock["coreml-embeddinggemma-2-int8"]["eot_speedup_vs_stock"] == pytest.approx(2.0, rel=1e-3)
    assert by_stock["coreml-laya"]["eot_speedup_vs_stock"] == pytest.approx(2.0, rel=1e-3)
    assert by_stock["coreml-kev-0.8b"]["eot_speedup_vs_stock"] == pytest.approx(2.0, rel=1e-3)

    common = {"status": "ok", "category": 1, "benchmark": "retrieval"}
    native = {**common, "package": "fast-bge-small", "n_items": 325}
    short_run = {**common, "package": "coreml-bge-small", "n_items": 12}
    assert out.compute_public_comparisons([native, short_run]) == []

    # _merge_daemon_telemetry preserves compile_sec and coreml_info
    mem4 = {"peak_footprint_gb": 0.0, "combined_with_model_mapped_gb": 0.0, "neural_nofootprint_gb": 0.0, "model_mapped_gb": 0.0}
    diag: dict[str, object] = {}
    out._merge_daemon_telemetry(
        mem4,
        diag,
        {
            "peak_gb": 0.85,
            "compile_sec": 2.345,
            "coreml_info": {"repo_id": "OpenInfinity/embeddinggemma-2-coreml-int8", "compute_units": "CPU_AND_NE"},
            "four_bucket_metrics": {"neural_nofootprint_mb": 64.0, "mapped_model_mb": 128.0, "combined_with_model_mapped_gb": 0.9},
        },
    )
    assert diag["compile_sec"] == 2.345
    assert diag["coreml_info"]["compute_units"] == "CPU_AND_NE"  # type: ignore[index]


def test_coreml_materialization_and_packers_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pub = _load_script("test_pub_coreml_mod", "public_baselines.py")
    opb = _load_script("test_opb_coreml_mod", "_outcome_public_backends.py")

    # 1. Precompiled .mlmodelc with HF-style symlinks materializes symlink-free into cache
    hf_home = tmp_path / "hf"
    cache_root = tmp_path / "cm_cache"
    monkeypatch.setenv("HF_HOME", str(hf_home))

    repo_dir = hf_home / "hub" / "models--demo--encoder-coreml"
    blob_dir = repo_dir / "blobs"
    blob_dir.mkdir(parents=True)
    blob_w = blob_dir / "deadbeef"
    blob_w.write_bytes(b"weights123")

    snap = repo_dir / "snapshots" / "rev1"
    mc_src = snap / "text" / "Model.mlmodelc"
    (mc_src / "weights").mkdir(parents=True)
    (mc_src / "coremldata.bin").write_bytes(b"meta")
    (mc_src / "weights" / "weight.bin").symlink_to(blob_w)
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text("rev1\n", encoding="utf-8")

    out_mc, compile_s = pub.resolve_coreml_compiled_model(
        "demo/encoder-coreml", "text/Model.mlmodelc", cache_root=cache_root
    )
    assert compile_s == 0.0
    assert (out_mc / "coremldata.bin").is_file()
    assert not (out_mc / "weights" / "weight.bin").is_symlink()
    assert (out_mc / "weights" / "weight.bin").read_bytes() == b"weights123"
    # Second call hits cache directly
    out_mc2, compile_s2 = pub.resolve_coreml_compiled_model(
        "demo/encoder-coreml", "text/Model.mlmodelc", cache_root=cache_root
    )
    assert out_mc2 == out_mc and compile_s2 == 0.0

    # 2. EmbeddingGemma-2 FFD pack_256 packer
    packed, singles = opb.pack_emb2_sequences_ffd([300, 120, 120, 40, 30, 30, 30, 30, 30, 30, 30, 20])
    assert 0 in singles  # >256 tokens goes to embed_512
    flat = [i for b in packed for i in b] + singles
    assert sorted(flat) == list(range(12))
    for b in packed:
        assert len(b) <= 8
        assert sum([300, 120, 120, 40, 30, 30, 30, 30, 30, 30, 30, 20][i] for i in b) <= 256

    # Lone short sequence falls back to embed_S instead of pack_256
    packed_lone, singles_lone = opb.pack_emb2_sequences_ffd([40])
    assert packed_lone == [] and singles_lone == [0]

    # 3. KevFused lane starts & group packing (matching KevFastManager.swift)
    assert opb.kev_lane_starts([60, 60, 60], lane=128) == [0, 60, 128]
    groups = opb.kev_pack_groups([60, 60, 60, 60], packed_len=192, lane=128, max_readouts=16)
    assert groups == [[0, 1, 2], [3]]

    # 4. Pure-Python Kev question encoder escapes control tokens and tracks option/decide indices
    class _FakeEnc:
        def __init__(self, ids: list[int]) -> None:
            self.ids = ids

    class _FakeTok:
        def encode(self, txt: str, add_special_tokens: bool = False) -> _FakeEnc:
            assert not add_special_tokens
            assert "<|decide|>" not in txt
            return _FakeEnc([10 + i for i in range(max(1, len(txt.split())))])

    s_ids, q_rows = opb.encode_kev_questions_pure(
        _FakeTok(),
        [248060, 248061, 248049, 248050, 248062],
        "hello <|decide|> world",
        [{"type": "noul", "instructions": "is it valid?"}],
    )
    assert s_ids[0] == 248060
    assert len(q_rows) == 1
    assert q_rows[0]["ids"][0] == 248061
    assert q_rows[0]["ids"][q_rows[0]["decide"]] == 248062
    assert len(q_rows[0]["opts"]) == 2
    assert all(q_rows[0]["ids"][p] == 248050 for p in q_rows[0]["opts"])


def test_coreml_microbench_uses_native_corpus_ids_and_in_process_time(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    import numpy as np

    bench = _load_script("test_coreml_bench", "_coreml_bench.py")
    for bge, n_docs, tokens, first in ((True, 1000, 249303, [101, 23632]), (False, 2000, 551889, [2, 175638])):
        docs = bench.encoder_workload(bge)
        assert (len(docs), sum(map(len, docs)), docs[0][:2]) == (n_docs, tokens, first)

    # Return different durations for packing and one-at-a-time execution.
    def encode(inputs, pack):
        vectors = np.zeros((len(inputs), 768), dtype=np.float32)
        vectors[:, 0] = 1
        return vectors, 2.0 if pack else 4.0

    def pair(a, b, **kwargs):
        return {"order": ["A", "B", "B", "A"], "a_runs": [{"payload": a()}], "b_runs": [{"payload": b()}]}

    monkeypatch.setattr(bench, "encoder_workload", lambda _: [[2, 1], [2, 3, 4, 1]])
    adapter = SimpleNamespace(encode_token_ids=encode, harness_label="test", close=lambda: None, telemetry=dict)
    monkeypatch.setattr(bench, "build_public_cat1_adapter", lambda *args, **kwargs: adapter)
    metrics, _ = bench._encoder("coreml-embeddinggemma-2-int8", pair, 0)
    assert (metrics["tokens"], metrics["tok_s"], metrics["single_embed_tok_s"]) == (6, 3.0, 1.5)
    assert (metrics["pack_256_speedup"], metrics["min_pack_single_cosine"]) == (2.0, 1.0)


def test_killpg_timeout_kills_grandchild_and_capabilities_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import os
    import subprocess
    import time

    pub = _load_script("test_pub_killpg_mod", "public_baselines.py")
    cap = _load_script("test_cap_killpg_mod", "benchmark_capabilities.py")

    pid_file = tmp_path / "grandchild.pid"
    parent_script = (
        "import pathlib, subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
        "time.sleep(30)\n"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        pub.run_subprocess_with_killpg([sys.executable, "-c", parent_script], timeout_sec=0.5)

    assert pid_file.is_file()
    gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
    # Wait briefly for kernel process-group teardown after SIGKILL.
    dead = False
    for _ in range(40):
        try:
            os.kill(gc_pid, 0)
        except ProcessLookupError:
            dead = True
            break
        time.sleep(0.05)
    assert dead, f"grandchild pid {gc_pid} survived run_subprocess_with_killpg timeout"

    # Capabilities coordinator uses run_isolated_json_worker (killpg on timeout) and fails cleanly on timeout.
    monkeypatch.setattr(cap, "_hw_lock", cap._null_ctx)
    monkeypatch.setattr(cap, "check_system_quiescence", lambda: [])

    def _fake_timed_out_worker(*_a, **_kw):
        return {
            "timed_out": True,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "stderr_tail": "",
            "payload": None,
            "skipped": False,
        }

    monkeypatch.setattr(cap, "run_isolated_json_worker", _fake_timed_out_worker)
    rc = cap.main(["--suites", "parallel-coreml", "--allow-contended", "--timeout-sec", "1"])
    assert rc == 1
    assert "timeout (1s)" in capsys.readouterr().out


def test_coreai_client_close_kills_hung_daemon_and_cat12_finally_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types
    import numpy as np

    opb = _load_script("test_opb_close_mod", "_outcome_public_backends.py")
    out = _load_script("test_out_close_mod", "benchmark_outcomes.py")

    # 1. Hung daemon is SIGKILLed and its tempdir is cleaned up on close(), and close() is idempotent.
    hung_daemon = (
        "import time\n"
        "sys.stdout.write('READY\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(30)\n"
    )
    client = opb._CoreAiSubprocessClient(
        cmd=[sys.executable],
        daemon_script=hung_daemon,
        script_name="hung.py",
        prefix="test_hung_daemon_",
    )
    client._close_timeout = 0.2
    tmp_dir = client.tmp_dir
    assert tmp_dir.is_dir()
    client.close()
    assert client._proc.poll() is not None
    assert not tmp_dir.exists()
    # Second close() is a clean no-op.
    assert isinstance(client.close(), dict)

    # 2. Startup failure calls both kill() and wait().
    waited = {"kill": 0, "wait": 0}

    class _StartFailProc:
        def __init__(self, *_a, **_kw):
            import io

            self.stdin = io.StringIO()
            self.stdout = io.StringIO("NOT_READY\n")

        def kill(self) -> None:
            waited["kill"] += 1

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            waited["wait"] += 1
            return -9

    with pytest.raises(RuntimeError, match="failed to start"):
        opb._CoreAiSubprocessClient(cmd=[sys.executable], daemon_script="pass", popen_cls=_StartFailProc)
    assert waited == {"kill": 1, "wait": 1}

    # 3. Cat 1 finally: closes coreml-* adapter even when mid-eval raises.
    cat1_closed = {"count": 0}

    def _boom_encode(_txts: list[str]) -> np.ndarray:
        raise RuntimeError("mid-eval failure")

    fake_adapter = opb.Cat1Adapter(
        harness_label="coreml-bge-small-fp16-ane",
        mrl_dims=(128, "max"),
        int8_mode="sym_int8",
        nb_pre_normalized=True,
        enc_q_nb=_boom_encode,
        enc_d_nb=lambda txts: np.ones((len(txts), 4), dtype=np.float32),
        enc_q=lambda txts: np.ones((len(txts), 4), dtype=np.float32),
        enc_d=lambda txts: np.ones((len(txts), 4), dtype=np.float32),
        close_fn=lambda: (cat1_closed.__setitem__("count", cat1_closed["count"] + 1) or 0.0),
        telemetry_fn=dict,
    )
    monkeypatch.setitem(
        sys.modules,
        "_outcome_public_backends",
        SimpleNamespace(
            build_public_cat1_adapter=lambda *a, **kw: fake_adapter,
            stock_hf_model_files=lambda _pkg: [],
            stock_decision_model_files=lambda _b: [],
        ),
    )
    monkeypatch.setattr(
        out,
        "load_nanobeir_subset",
        lambda sub, **kw: {"queries": {"q1": "hello"}, "corpus": {"d1": "world"}, "qrels": {"q1": {"d1": 1.0}}},
    )
    monkeypatch.setattr(
        out,
        "load_legalbench_rag",
        lambda **kw: {
            "subsets": ["cuad"],
            "corpus_texts": {"doc1": "Some legal clause text."},
            "queries": [{"id": "lb1", "query": "clause?", "snippets": [{"file_path": "doc1", "span": [0, 10]}]}],
        },
    )
    monkeypatch.setattr(out, "FourBucketMemoryProbe", lambda **kw: SimpleNamespace(snapshot=lambda **k: {}))
    monkeypatch.setattr(out, "DeviceMemoryGuard", lambda: SimpleNamespace(arm=lambda: None, check=lambda: (True, None)))
    extra = out._parse_extra_flags([])
    lock = {"datasets": {"nanobeir_en": {"tier1_subsets": ["NanoSciFact"], "tier2_subsets": ["NanoSciFact"]}}}
    with pytest.raises(RuntimeError, match="mid-eval failure"):
        out._run_cat1_worker(
            "coreml-bge-small",
            tier="tier1",
            config_label="",
            extra=extra,
            lock=lock,
            cache_dir=tmp_path,
            local_files_only=True,
            max_items=None,
            smoke=True,
            home=tmp_path,
            host_mem_gb=48.0,
        )
    assert cat1_closed["count"] == 1

    # 4. Cat 2 finally: closes coreml-laya backend even when mid-eval raises.
    cat2_closed = {"count": 0}
    cat2_calls = {"n": 0}

    class _FakeCoreMlLaya:
        peak_gb = 0.0

        def encode_item(self, state, qdef, *, on_truncate="ignore"):
            del state, qdef, on_truncate
            return {"ids": [1, 2], "markers": [0, 1], "original_state_tokens": 2}

        def score_choice_batch(self, encs):
            del encs
            cat2_calls["n"] += 1
            if cat2_calls["n"] > 1:
                raise RuntimeError("cat2 mid-eval failure")
            return [[0.5, 0.5]]

        def telemetry(self):
            return {}

        def close(self):
            cat2_closed["count"] += 1
            return 0.0

    monkeypatch.setitem(
        sys.modules,
        "_outcome_public_backends",
        SimpleNamespace(
            CoreMlLayaBackend=_FakeCoreMlLaya,
            stock_decision_model_files=lambda _b: [],
        ),
    )
    monkeypatch.setitem(sys.modules, "fast_decision_models.kev_mlx", types.SimpleNamespace(Kev08bMlxBackend=object))
    monkeypatch.setitem(sys.modules, "fast_decision_models.laya_ane", types.SimpleNamespace(LayaAneBackend=object))
    monkeypatch.setitem(
        sys.modules,
        "fast_decision_models.paths",
        types.SimpleNamespace(ensure_laya_dylib=lambda: None, resolve_kev_dir=lambda *a, **k: tmp_path, resolve_laya_dir=lambda *a, **k: tmp_path),
    )
    monkeypatch.setattr(out, "load_ragtruth", lambda **kw: [{"id": "r1", "source": "s", "response": "r", "label": 1}])
    monkeypatch.setattr(out, "load_clinc_oos", lambda **kw: {"items": [{
        "id": "c1", "text": "Is my card locked?", "domain": "banking", "intent_name": "card_arrival", "is_oos": False,
    }]})
    monkeypatch.setattr(out, "load_reward_bench_2", lambda **kw: [])
    with pytest.raises(RuntimeError, match="cat2 mid-eval failure"):
        out._run_cat2_single_backend(
            "coreml-laya",
            pkg_name="coreml-laya",
            tier="tier1",
            config_label="",
            extra=extra,
            lock=lock,
            cache_dir=tmp_path,
            local_files_only=True,
            max_items=None,
            smoke=True,
            home=tmp_path,
            host_mem_gb=48.0,
        )
    assert cat2_closed["count"] == 1


def test_merge_daemon_telemetry_keeps_phys_peak_and_combined_distinct() -> None:
    out = _load_script("test_out_merge_distinct", "benchmark_outcomes.py")
    mib_to_gb = (1024.0 * 1024.0) / 1e9
    mem4: dict[str, float] = {
        "mlx_peak_gb": 0.0,
        "phys_footprint_gb": 0.05,
        "peak_footprint_gb": 0.05,
        "model_mapped_gb": 0.0,
        "neural_nofootprint_gb": 0.0,
        "combined_with_model_mapped_gb": 0.05,
    }
    diag: dict[str, object] = {}
    telem = {
        "peak_gb": 3.04,
        "four_bucket_metrics": {
            "rusage_version": 6,
            "phys_footprint_mb": 400.0,
            "lifetime_max_phys_footprint_mb": 450.0,
            "neural_nofootprint_mb": 2400.0,
            "mapped_model_mb": 100.0,
            "combined_with_model_mapped_mb": 2900.0,
        },
    }
    out._merge_daemon_telemetry(mem4, diag, telem)
    assert mem4["phys_footprint_gb"] == round(400.0 * mib_to_gb, 4)
    assert mem4["peak_footprint_gb"] == round(450.0 * mib_to_gb, 4)
    assert mem4["combined_with_model_mapped_gb"] == round(2900.0 * mib_to_gb, 4)
    assert mem4["phys_footprint_gb"] < mem4["peak_footprint_gb"] < mem4["combined_with_model_mapped_gb"]

    # Fallback to external_peak_gb ONLY when lifetime_max_phys_footprint_mb is missing.
    mem4_fb: dict[str, float] = {
        "phys_footprint_gb": 0.05,
        "peak_footprint_gb": 0.05,
        "combined_with_model_mapped_gb": 0.05,
    }
    out._merge_daemon_telemetry(
        mem4_fb,
        {},
        {
            "external_peak_gb": 2.25,
            "four_bucket_metrics": {"phys_footprint_mb": 100.0, "combined_with_model_mapped_mb": 2500.0},
        },
    )
    assert mem4_fb["peak_footprint_gb"] == 2.25
    assert mem4_fb["combined_with_model_mapped_gb"] == round(2500.0 * mib_to_gb, 4)


def test_max_coarse_tokens_unjudged_filter_abba_public_python_and_smoke_unresolved(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _load_script("test_out_coarse_and_smoke", "benchmark_outcomes.py")

    # 1. --max-coarse-tokens CLI flag & dry-run propagation
    rc_dry = out.main(["run", "--dry-run", "--packages", "fast-embeddinggemma-2", "--max-coarse-tokens", "512"])
    assert rc_dry == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["max_coarse_tokens"] == 512
    assert out._parse_extra_flags(["--max-coarse-tokens", "512"]).max_coarse_tokens == 512

    # 2. coarse_max_tokens_mismatch in compute_public_comparisons
    base_rec = {
        "category": 1,
        "benchmark": "NanoBEIR+LegalBench",
        "n_items": 4,
        "status": "ok",
        "objective_score_e2e": 0.52,
        "effective_outcome_per_sec": 3.0,
        "per_item_effective_scores": [0.5, 0.5, 0.5, 0.58],
    }
    mismatch = out.compute_public_comparisons(
        [
            {**base_rec, "package": "fast-embeddinggemma-2", "config_label": "hetero", "diagnostics": {"coarse_max_tokens": 2048}},
            {**base_rec, "package": "coreml-embeddinggemma-2-int8", "config_label": "int8", "diagnostics": {"coarse_max_tokens": 512}},
        ]
    )
    assert len(mismatch) == 1 and mismatch[0]["coarse_max_tokens_mismatch"] is True

    matched = out.compute_public_comparisons(
        [
            {**base_rec, "package": "fast-embeddinggemma-2", "config_label": "hetero", "diagnostics": {"coarse_max_tokens": 512}},
            {**base_rec, "package": "coreml-embeddinggemma-2-int8", "config_label": "int8", "diagnostics": {"coarse_max_tokens": 512}},
        ]
    )
    assert len(matched) == 1 and matched[0]["coarse_max_tokens_mismatch"] is False

    # 3. MTEB unjudged query filtering
    judged, unjudged = out._split_judged_query_ids(
        ["q_missing", "q_zero", "q_pos"],
        {"q_zero": {"d1": 0.0}, "q_pos": {"d1": 1.0}},
    )
    assert judged == ["q_pos"]
    assert unjudged == ["q_missing", "q_zero"]

    # 4. --abba-compare honors --public-python AND UNRESOLVED exits 0 under --smoke / --max-items, 1 on full runs.
    seen_pythons: list[str] = []

    def _fake_spawn(*, python_exe: str, pkg_name: str, label: str, extra_flags: str, args) -> list[dict[str, object]]:
        del extra_flags, args
        seen_pythons.append(python_exe)
        # Small noisy delta whose 95% CI spans -0.003 -> UNRESOLVED.
        scores = [0.5, 0.5, 0.5, 0.5] if label == "base" else [0.49, 0.51, 0.49, 0.51]
        return [
            out._build_record(
                package=pkg_name,
                category=2,
                config_label=label,
                benchmark="decisions",
                valid_flags=[True] * 4,
                item_scores=scores,
                wall_sec=1.0,
                diagnostics={"repeat_loop_count": 0},
                memory_4bucket_gb={"combined_with_model_mapped_gb": 1.0},
                sub_benchmarks={},
                host_mem_gb=48.0,
            )
        ]

    monkeypatch.setattr(out, "_hw_lock", out._null_ctx)
    monkeypatch.setattr(out, "check_system_quiescence", lambda: [])
    monkeypatch.setattr(out, "_spawn_isolated_worker", _fake_spawn)

    rc_smoke = out.main([
        "run", "--packages", "public-laya", "--public-python", "/opt/stock/python",
        "--abba-compare", "base:", "cand:", "--smoke", "--cooldown-sec", "0",
    ])
    _ = capsys.readouterr()
    assert rc_smoke == 0
    assert seen_pythons and all(p == "/opt/stock/python" for p in seen_pythons)

    rc_max = out.main([
        "run", "--packages", "public-laya", "--public-python", "/opt/stock/python",
        "--abba-compare", "base:", "cand:", "--max-items", "4", "--cooldown-sec", "0",
    ])
    _ = capsys.readouterr()
    assert rc_max == 0

    rc_full = out.main([
        "run", "--packages", "public-laya", "--public-python", "/opt/stock/python",
        "--abba-compare", "base:", "cand:", "--cooldown-sec", "0",
    ])
    _ = capsys.readouterr()
    assert rc_full == 1


def test_coreml_decision_probe_excludes_ipc_and_stock_hf_model_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = _load_script("test_coreml_dec_ipc", "_coreml_bench.py")
    opb = _load_script("test_opb_hf_files", "_outcome_public_backends.py")

    # 1. _decision uses in-process last_encode_sec rather than outer IPC wall time
    class _FakeLaya:
        last_encode_sec = 0.0

        def encode_item(self, text, _qdef):
            return {"ids": [1] * (40 if len(text) < 100 else 400), "markers": [0, 1]}

        def score_noul_batch(self, encs):
            self.last_encode_sec = 0.01 if len(encs[0]["ids"]) < 100 else 0.05
            return [0.5]

        def close(self):
            return 0.0

        def telemetry(self):
            return {"coreml_info": {"buckets": [192, 384, 512]}}

    def _pair(a, b, **_kw):
        # Deliberately return huge outer wall time vs small in-process encode_sec payload.
        return {
            "order": ["A", "B", "B", "A"],
            "a_median_s": 10.0,
            "b_median_s": 20.0,
            "a_runs": [{"payload": a()}],
            "b_runs": [{"payload": b()}],
        }

    monkeypatch.setattr(bench, "CoreMlLayaBackend", _FakeLaya)
    metrics, _ = bench._decision("coreml-laya", _pair, 0.0)
    assert metrics["short_ms"] == pytest.approx(10.0, rel=1e-6)
    assert metrics["long_ms"] == pytest.approx(50.0, rel=1e-6)
    assert "excluding temp-JSON IPC" in metrics["timing_scope"]

    # 2. stock_hf_model_files resolves blobs symlinks for Cat 1 and Cat 3/4 public-* packages
    snap = tmp_path / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    blob = tmp_path / "blobs" / "weights.safetensors"
    blob.parent.mkdir()
    blob.write_bytes(b"ok")
    (snap / "model.safetensors").symlink_to(blob)
    monkeypatch.setattr(opb, "resolve_hf_snapshot", lambda _repo: snap)
    for pkg in ("public-bge-small", "public-embeddinggemma-2", "public-pplx", "public-gemma4", "public-gpt-oss"):
        assert opb.stock_hf_model_files(pkg) == [blob]
    assert opb.stock_hf_model_files("fast-bge-small") == []


def test_llm_worker_merges_final_telemetry_before_gate_and_grpo_error_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect
    import subprocess
    import types

    out = _load_script("test_out_llm_gate_mod", "benchmark_outcomes.py")
    cap = _load_script("test_cap_grpo_err_mod", "benchmark_capabilities.py")

    # 1. _run_llm_worker merges final daemon telemetry from pub_llm.close() BEFORE _build_record computes gate_verdict.
    state = {"closed": False}

    def _fake_gen(prompts, **_kw):
        return ["Answer: A"] * len(prompts), ["stop"] * len(prompts), [[1, 2]] * len(prompts), {"completion_tokens": 2 * len(prompts), "mask_fallbacks": 0}

    def _fake_close():
        state["closed"] = True
        return 22.0  # Exceeds 80% of 24 GB host_mem_gb (= 19.2 GB)

    def _fake_telem():
        if not state["closed"]:
            return {"peak_gb": 1.0, "four_bucket_metrics": {"combined_with_model_mapped_gb": 1.0}}
        return {"peak_gb": 22.0, "four_bucket_metrics": {"combined_with_model_mapped_gb": 22.0, "lifetime_max_phys_footprint_mb": 20000.0}}

    fake_llm = SimpleNamespace(
        default_label="coreai_qwen35_4b_4bit",
        generate_fn=_fake_gen,
        close=_fake_close,
        telemetry=_fake_telem,
    )
    monkeypatch.setitem(
        sys.modules,
        "_outcome_public_backends",
        SimpleNamespace(build_public_llm_adapter=lambda *a, **k: fake_llm, stock_hf_model_files=lambda _p: []),
    )
    monkeypatch.setattr(
        out,
        "FourBucketMemoryProbe",
        lambda **kw: SimpleNamespace(
            snapshot=lambda **k: {
                "phys_footprint": {"phys_footprint_gb": 0.1, "peak_footprint_gb": 0.1},
                "task_vm_info": {"ledger_tag_neural_nofootprint_bytes": 0},
                "mapped_files": {"model_bytes": 0},
                "combined_with_model_mapped_gb": 0.1,
            }
        ),
    )
    monkeypatch.setattr(out, "DeviceMemoryGuard", lambda: SimpleNamespace(arm=lambda: None, check=lambda: (True, None)))
    monkeypatch.setattr(out, "load_ifbench_test", lambda **kw: [{"id": "i1", "prompt": "Say ok", "instruction_id_list": [], "kwargs": []}])
    monkeypatch.setattr(out, "load_mmlu_redux", lambda **kw: [{"id": "m1", "subject": "math", "question": "1+1?", "choices": ["2", "3", "4", "5"], "answer": 0}])
    monkeypatch.setattr(out, "load_math_500", lambda **kw: [{"id": "ma1", "problem": "1+1", "answer": "2"}])
    monkeypatch.setattr(out, "evaluate_instruction_following", lambda *a, **k: {"prompt_loose_acc": 1.0, "repeat_4gram_rate": 0.0, "repeat_loop_count": 0, "per_item_valid": [True], "per_item_scores": [1.0]})
    monkeypatch.setattr(out, "evaluate_mmlu_redux", lambda *a, **k: {"exact_accuracy": 1.0, "repeat_loop_count": 0, "per_item_valid": [True], "per_item_scores": [1.0]})
    monkeypatch.setattr(out, "evaluate_math_500", lambda *a, **k: {"verified_accuracy": 1.0, "repeat_loop_count": 0, "per_item_valid": [True], "per_item_scores": [1.0]})

    recs = out._run_llm_worker(
        "coreai-qwen3.5-4b",
        tier="tier1",
        config_label="",
        extra=out._parse_extra_flags(["--categories", "3"]),
        lock={"datasets": {"mmlu_redux_2": {"subjects": ["math"]}}},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=None,
        smoke=True,
        include_unconstrained=False,
        home=tmp_path,
        host_mem_gb=24.0,
    )
    assert len(recs) == 1
    assert recs[0]["memory_4bucket_gb"]["combined_with_model_mapped_gb"] == 22.0
    assert recs[0]["gate_verdict"] == "FAIL"
    assert any("19.2" in r or "ceiling" in r.lower() or "mem" in r.lower() for r in recs[0]["gate_reasons"])

    # 2. grpo-ane-critic warms PublicKev08bMlxBackend before t1, captures non-zero subprocess stderr,
    #    and qlora-packing / encoder-finetune standardize peak_gb to decimal GB (/ 1e9).
    grpo_src = inspect.getsource(cap._run_grpo_ane_critic)
    assert grpo_src.index('"warmup"') < grpo_src.index("t1 = time.perf_counter()")
    qlora_src = inspect.getsource(cap._run_qlora_packing)
    enc_src = inspect.getsource(cap._run_encoder_finetune)
    assert "peak_bytes / 1e9" in qlora_src and "peak_bytes / 1e9" in enc_src

    laya_bundle = tmp_path / "laya_typed_s512_w8.mlmodelc"
    laya_bundle.mkdir()
    fake_py = tmp_path / "fake_py"
    fake_py.touch()

    class _FakeG4:
        def __init__(self, **_kw):
            pass

        def generate_batch(self, prompts, **_kw):
            return SimpleNamespace(items=[SimpleNamespace(text="{}", token_ids=[1, 2]) for _ in prompts])

        def close(self):
            pass

    class _FakeLayaAne:
        def __init__(self, *_a, **_kw):
            pass

        def encode_item(self, *_a, **_kw):
            return {"ids": [1, 2], "markers": [0, 1]}

        def score_noul_batch(self, encs):
            return [0.8] * len(encs)

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "fast_decision_models.laya_ane", types.SimpleNamespace(LayaAneBackend=_FakeLayaAne))
    monkeypatch.setitem(sys.modules, "fast_decision_models.paths", types.SimpleNamespace(ensure_laya_dylib=lambda: None, resolve_laya_dir=lambda *a, **k: tmp_path))
    monkeypatch.setitem(sys.modules, "fast_gemma4.cli", types.SimpleNamespace(_load_fixture_dataset=lambda _p: ("sys", "{}", ["p0", "p1", "p2", "p3"])))
    monkeypatch.setitem(sys.modules, "fast_gemma4.engine", types.SimpleNamespace(FastGemma4Engine=_FakeG4))
    monkeypatch.setitem(sys.modules, "fast_gemma4.paths", types.SimpleNamespace(resolve_paths=lambda h: h))
    monkeypatch.setattr(cap, "resolve_pkg_home", lambda *_a: tmp_path)
    monkeypatch.setattr(cap, "get_unified_memory_footprint", lambda: {"peak_footprint_gb": 1.23})
    monkeypatch.setattr(
        cap,
        "run_subprocess_with_killpg",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 2, "", "RuntimeError: critic exploded\n"),
    )
    grpo_out = cap._run_grpo_ane_critic(SimpleNamespace(abba_rounds=1, public_python=str(fake_py), lora_python=str(fake_py)))
    assert grpo_out["stock_detail"]["status"] == "failed"
    assert grpo_out["stock_detail"]["returncode"] == 2
    assert "critic exploded" in grpo_out["stock_detail"]["reason"]
    assert grpo_out["grpo_step_overlap"]["status"] == "failed"
    assert grpo_out["grpo_step_overlap"]["returncode"] == 2
    assert "critic exploded" in grpo_out["grpo_step_overlap"]["reason"]


def test_hp04_coreai_cache_probe_gpt_oss_ungate_budgets_and_grouping_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    opb = _load_script("test_hp04_opb", "_outcome_public_backends.py")
    out = _load_script("test_hp04_out", "benchmark_outcomes.py")

    # 1. CoreAI cache path included via Path.home() (zero literal tilde-slash)
    coreai_cache = opb.resolve_coreai_cache_dir()
    assert coreai_cache == Path.home() / "Library" / "Caches" / "coreai-cache"
    assert (chr(126) + "/") not in Path(opb.__file__).read_text(encoding="utf-8")

    # 2. GPT-OSS-20B un-gated on 24 GB Base M5 (>= 23.0 GB), gated on 16 GB under group token
    monkeypatch.setattr(out, "collect_env_telemetry", lambda: {"mem_gb": 24.0})
    assert out.main(["run", "--dry-run", "--packages", "all"]) == 0
    plan_24 = json.loads(capsys.readouterr().out)
    assert "fast-gpt-oss" in plan_24["packages"]

    monkeypatch.setattr(out, "collect_env_telemetry", lambda: {"mem_gb": 16.0})
    assert out.main(["run", "--dry-run", "--packages", "all"]) == 0
    plan_16 = json.loads(capsys.readouterr().out)
    assert "fast-gpt-oss" not in plan_16["packages"]

    # 3. MXFP4-Q8 preferred over MXFP4-Q4 in _STOCK_HF_REPOS
    assert opb._STOCK_HF_REPOS["public-gpt-oss"][0] == "mlx-community/gpt-oss-20b-MXFP4-Q8"
    assert "mlx-community/gpt-oss-20b-MXFP4-Q4" in opb._STOCK_HF_REPOS["public-gpt-oss"]

    # 4. Stock finish_length_count checks raw token length BEFORE stripping <|channel|>analysis<|message|>
    raw_truncated = "<|channel|>analysis<|message|>" + ("tok " * 62) + "<|channel|>final<|message|>short"
    clean_tx, hit_len, raw_cnt = opb._extract_harmony_final_and_length(
        raw_truncated,
        encode_fn=lambda s: s.split(),
        eff_max=64,
    )
    assert clean_tx == "short"
    assert raw_cnt >= 63 and hit_len is True

    raw_stopped = "<|channel|>analysis<|message|>brief<|channel|>final<|message|>done<|return|>"
    clean_ok, hit_ok, _ = opb._extract_harmony_final_and_length(
        raw_stopped,
        encode_fn=lambda s: s.split(),
        eff_max=64,
    )
    assert clean_ok == "done" and hit_ok is False

    # 5. RewardBench-2 (4x) and RAGTruth (<=6x) shared-prefix grouping preserves deterministic item order
    rt_sample = [
        {"id": "0", "context": "P_long " * 20, "query": "Q1", "output": "a"},
        {"id": "1", "context": "P_short", "query": "Q2", "output": "b"},
        {"id": "2", "context": "P_long " * 20, "query": "Q1", "output": "c"},
        {"id": "3", "context": "P_short", "query": "Q2", "output": "d"},
    ]
    order_rt, inv_rt = out._group_shared_prefix_indices(
        rt_sample,
        key_fn=lambda it: (it["context"], it["query"]),
        max_group_size=6,
        length_fn=lambda it: len(it["context"]) + len(it["query"]),
    )
    # Sibling items sharing (context, query) must be adjacent in grouped order
    assert order_rt in ([1, 3, 0, 2], [0, 2, 1, 3])
    scored_grouped = [f"score_{idx}" for idx in order_rt]
    restored = [scored_grouped[inv_rt[orig_i]] for orig_i in range(len(rt_sample))]
    assert restored == ["score_0", "score_1", "score_2", "score_3"]

    # 6. CoreAiGemma4Backend OS gate (< 27.2 raises FileNotFoundError -> SKIP in benchmark_outcomes)
    with pytest.raises(FileNotFoundError, match="27.2"):
        opb.CoreAiGemma4Backend(macos_version="26.6")

    # 7. CoreAiQwen35Backend & pplx ctx_max_len=2048 + GPT-OSS budgeted reasoning in _run_llm_worker
    opb_src = Path(opb.__file__).read_text(encoding="utf-8")
    assert '"--repetition-penalty", "1.05"' in opb_src or "'--repetition-penalty', '1.05'" in opb_src
    assert "<|endoftext|>" in opb_src
    assert "np.arange(cur_len, dtype=np.int32).reshape(1, cur_len)" in opb_src

    out_src = Path(out.__file__).read_text(encoding="utf-8")
    assert "ctx_max_len = 2048" in out_src
    assert "reasoning_budget=96" in out_src
    assert "reasoning_budget=192" in out_src
    assert "reasoning_budget=384" in out_src
    assert "reasoning_budget=64" in out_src

    # 8. #347 checks: structured.py maxItems=8 + coerce_one_of=True, fast-gemma4 mlp_dtype=auto & kv_i8=False,
    #    benchmark_monorepo.py <=24GB fast-gpt-oss --batches 1,8,16, and CoreAiQwen35Backend enable_thinking=False
    from fast_shared.outcome_eval.structured import build_bfcl_response_schema, evaluate_jsonschemabench_compiler

    bf_sch = build_bfcl_response_schema([{"name": "ping", "parameters": {"type": "object", "properties": {}}}])
    assert bf_sch["properties"]["tool_calls"]["maxItems"] == 8
    oneof_items = [{"id": "oneof_case", "json_schema": {"oneOf": [{"type": "string"}, {"type": "integer"}]}}]
    jsb_res = evaluate_jsonschemabench_compiler(oneof_items)
    assert jsb_res["compiled_ok"] == 1 and jsb_res["compile_success_rate"] == 1.0

    def_flags = out._parse_extra_flags([])
    assert def_flags.mlp_dtype == "auto"
    assert def_flags.kv_i8 is None and def_flags.no_kv_i8 is False
    assert def_flags.batch_size is None

    mono = _load_script("test_hp04_mono", "benchmark_monorepo.py")
    mono_parser = mono.build_parser()
    mono_args = mono_parser.parse_args([])
    gpt_spec = mono._SPEC_BY_NAME["fast-gpt-oss"]
    assert mono._effective_bench_args(gpt_spec, mono_args, host_mem_gb=24.0) == ["bench", "--batches", "1,8,16", "--local-files-only"]
    assert mono._effective_bench_args(gpt_spec, mono_args, host_mem_gb=48.0) == ["bench", "--batches", "8,64,128", "--local-files-only"]
    assert '"enable_thinking": eff_think' in opb_src


def test_capabilities_qlora_24gb_gate_and_authentic_modernbert_packed_rope_cpu() -> None:
    import numpy as np

    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    cap = _load_script("test_cap_hp04", "benchmark_capabilities.py")

    # 1. QLoRA 16 GB / 24 GB / 48 GB policy: RAM-scaled ckpt_tokens matching recommended_packed_use_ckpt, BF16 >= 36.0 GB
    pol_16 = cap.select_qlora_policy(16.0)
    pol_24 = cap.select_qlora_policy(24.0)
    pol_48 = cap.select_qlora_policy(48.0)
    assert pol_16["ckpt_tokens"] <= 512 and pol_16["run_bf16_baseline"] is False
    assert pol_24["ckpt_tokens"] == 1024 and pol_24["run_bf16_baseline"] is False
    assert pol_48["ckpt_tokens"] == 2048 and pol_48["run_bf16_baseline"] is True

    # 2. Authentic ModernBERT-large architecture + per-segment RoPE reset on Packed-512 (CPU stream)
    with mx.stream(mx.cpu):
        mx.random.seed(11)
        # Small hidden/layer scale of the exact _ModernBertLargeValidator class for sub-second CPU grad check,
        # plus structural check of default 28L, RoPE 160_000 / 10_000, local_attention=128, biasless LayerNorm, 2L head + scorer
        full_spec = cap._ModernBertLargeValidator(
            vocab=128, hidden=64, n_heads=4, d_ff=128, n_layers=28, freeze_below=18, head_ff=128
        )
        assert len(full_spec.layers) == 28
        assert full_spec.layers[0].attn_norm is None
        assert isinstance(full_spec.layers[1].attn_norm, nn.LayerNorm)
        assert "bias" not in full_spec.layers[1].attn_norm
        assert full_spec.layers[0].rope_theta == 160_000.0
        assert full_spec.layers[1].rope_theta == 10_000.0
        assert full_spec.local_attention == 128
        assert len(full_spec.head_layers) == 2

        full_spec.set_dtype(mx.float32)
        mx.eval(full_spec.parameters())

        seqs = [
            np.array([101, 11, 12, 13, 14, 15, 16, 102], dtype=np.int32),
            np.array([101, 21, 22, 23, 24, 25, 102], dtype=np.int32),
        ]
        markers = [[1, 3], [1, 3]]
        qtypes = np.array([0, 2], dtype=np.int32)
        labels = np.array([1, 0], dtype=np.int32)

        unpacked, packed = cap._prepare_modernbert_step_pair(
            seqs, markers, qtypes, labels, pack_cap=32, local_attention=128, dtype=mx.float32
        )
        # Verify per-segment position reset in Packed-512
        pos_np = np.asarray(packed["position_ids"])[0]
        assert list(pos_np[:8]) == list(range(8))
        assert list(pos_np[8:15]) == list(range(7))

        def _loss_fn(m, batch):
            h_f = m.forward_frozen(batch["input_ids"], batch["position_ids"], batch["mask_full"], batch["mask_local"])
            logits = m.forward_upper(
                h_f,
                batch["position_ids"],
                batch["mask_full"],
                batch["mask_local"],
                batch["qtypes"],
                batch["marker_positions"],
                fp32_head=True,
            )
            return mx.mean(nn.losses.cross_entropy(logits, batch["labels"]))

        vg = nn.value_and_grad(full_spec, _loss_fn)
        lu, gu = vg(full_spec, unpacked)
        lp, gp = vg(full_spec, packed)
        mx.eval(lu, gu, lp, gp)
        assert abs(float(lu.item()) - float(lp.item())) < 1e-5
        fu, fp = dict(tree_flatten(gu)), dict(tree_flatten(gp))
        dot = sum(float(mx.sum(fu[k] * fp[k]).item()) for k in fu if k in fp)
        nu = sum(float(mx.sum(fu[k] ** 2).item()) for k in fu if k in fp)
        np_ = sum(float(mx.sum(fp[k] ** 2).item()) for k in fu if k in fp)
        cos = dot / max((nu * np_) ** 0.5, 1e-12)
        assert cos > 0.9999


def test_jsonschema_fallback_without_jsonschema_package_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_shared.outcome_eval.structured import validate_against_jsonschema

    monkeypatch.setitem(sys.modules, "jsonschema", None)

    schema = {
        "$defs": {
            "Item": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "minLength": 2, "maxLength": 6},
                    "qty": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                "required": ["code", "qty"],
                "additionalProperties": False,
            }
        },
        "definitions": {
            "Tag": {"enum": ["alpha", "beta", 1]}
        },
        "allOf": [
            {
                "type": "object",
                "properties": {
                    "kind": {"const": "order"},
                    "note": {"type": ["string", "null"]},
                    "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "tag": {"$ref": "#/definitions/Tag"},
                    "choice": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
                    "either": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
                    "items": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 3,
                        "items": {"$ref": "#/$defs/Item"},
                    },
                },
                "required": ["kind", "score", "items"],
                "additionalProperties": False,
            }
        ],
    }

    valid_obj = {
        "kind": "order",
        "note": None,
        "score": 0.75,
        "tag": "alpha",
        "choice": 42,
        "either": True,
        "items": [{"code": "AB1", "qty": 5}],
    }
    assert validate_against_jsonschema(valid_obj, schema) is True

    # Reject bool for integer/number and 1 vs True in enum/const
    assert validate_against_jsonschema({**valid_obj, "score": True}, schema) is False
    assert validate_against_jsonschema({**valid_obj, "items": [{"code": "AB1", "qty": True}]}, schema) is False
    assert validate_against_jsonschema({**valid_obj, "tag": True}, schema) is False

    # Reject extra key, missing required, minItems/maxItems, minLength/maxLength, minimum/maximum
    assert validate_against_jsonschema({**valid_obj, "extra": 1}, schema) is False
    assert validate_against_jsonschema({k: v for k, v in valid_obj.items() if k != "score"}, schema) is False
    assert validate_against_jsonschema({**valid_obj, "items": []}, schema) is False
    assert validate_against_jsonschema({**valid_obj, "items": [{"code": "AB", "qty": 1}] * 4}, schema) is False
    assert validate_against_jsonschema({**valid_obj, "items": [{"code": "A", "qty": 1}]}, schema) is False
    assert validate_against_jsonschema({**valid_obj, "items": [{"code": "ABCDEFG", "qty": 1}]}, schema) is False
    assert validate_against_jsonschema({**valid_obj, "items": [{"code": "AB", "qty": 0}]}, schema) is False
    assert validate_against_jsonschema({**valid_obj, "choice": True}, schema) is False


def test_coreai_gemma4_llm_runner_bundle_preference_and_telemetry_parsing_cpu(tmp_path: Path) -> None:
    opb = _load_script("test_coreai_g4_fix_mod", "_outcome_public_backends.py")

    # 1. Create fake coreai tree with llm-runner binary + both 4-input mlboydaisuke and 2-input mikedoise bundles
    ca_root = tmp_path / "coreai_repo"
    ca_py = ca_root / "sub" / "venv" / "bin_py"
    ca_py.parent.mkdir(parents=True)
    ca_py.write_text("#!/bin/sh\n", encoding="utf-8")
    llm_runner = ca_root / ".build" / "out" / "Products" / "Release" / "llm-runner"
    llm_runner.parent.mkdir(parents=True)
    llm_runner.write_text("#!/bin/sh\n", encoding="utf-8")

    mlboy_dir = tmp_path / "mlboydaisuke_gemma4"
    (mlboy_dir / "z_second.aimodel").mkdir(parents=True)
    (mlboy_dir / "a_first.aimodel").mkdir(parents=True)

    mike_dir = tmp_path / "mikedoise_gemma4_4bit"
    (mike_dir / "text.aimodel").mkdir(parents=True)
    (mike_dir / "metadata.json").write_text(json.dumps({"per_layer_embeddings": "ple.safetensors"}), encoding="utf-8")

    snaps = {
        "mlboydaisuke/gemma-4-E2B-CoreAI": mlboy_dir,
        "mikedoise/gemma-4-E2B-it-coreai-4bit-128k-text": mike_dir,
    }
    sel_bdir, sel_aim_dir, llm_run_s, lbl = opb._select_coreai_gemma4_bundle(
        ca_py,
        resolve_snap_fn=lambda repo: snaps.get(repo),
        resolve_bundle_fn=lambda _rel: None,
    )
    assert sel_bdir == mike_dir
    assert sel_aim_dir == mike_dir
    assert llm_run_s == str(llm_runner)
    assert lbl == "coreai_gemma4_e2b_4bit"

    # Fallback to mlboydaisuke when mikedoise is absent uses deterministic sorted .aimodel discovery
    sel_b2, sel_aim2, _, lbl2 = opb._select_coreai_gemma4_bundle(
        ca_py,
        resolve_snap_fn=lambda repo: mlboy_dir if repo == "mlboydaisuke/gemma-4-E2B-CoreAI" else None,
        resolve_bundle_fn=lambda _rel: None,
    )
    assert sel_b2 == mlboy_dir and sel_aim2 == mlboy_dir and lbl2 == "coreai_gemma4_e2b_qat"

    # 2. Parse llm-runner stdout/stderr: cold Model Load subtracted from infer_ms, max_rss_gb + peak_footprint_gb + error
    stdout_ok = (
        "Loading model...\n"
        "Generating...\n"
        "Answer: B\n"
        "Done\n"
        "Performance Summary:\n"
        "  Model Load: 107250.5ms\n"
        "  Prefill: 80.0ms, 16 tokens (200.0 tok/s)\n"
        "  Generation: 180.0ms, 10 tokens (55.5 tok/s)\n"
    )
    stderr_ok = (
        "      3450000000  maximum resident set size\n"
        "      2850000000  peak memory footprint\n"
    )
    parsed_ok = opb._parse_coreai_llm_runner_result(stdout_ok, stderr_ok, 0, 107520.5)
    assert parsed_ok["ok"] is True
    assert parsed_ok["text"] == "Answer: B"
    assert parsed_ok["gen_tokens"] == 10
    assert parsed_ok["model_load_ms"] == pytest.approx(107250.5)
    assert parsed_ok["infer_ms"] == pytest.approx(270.0)
    assert parsed_ok["peak_footprint_gb"] == pytest.approx(2.85)
    assert parsed_ok["max_rss_gb"] == pytest.approx(3.45)

    daemon_ns: dict[str, object] = {}
    exec(compile(opb._COREAI_DAEMON_PREAMBLE, "<_COREAI_DAEMON_PREAMBLE>", "exec"), daemon_ns)
    telem_cls = daemon_ns["_DaemonTelemetry"]
    apply_fn = daemon_ns["_apply_runner_telemetry"]
    telem = telem_cls([mike_dir])  # type: ignore[operator]
    apply_fn(telem, None, parsed_ok)  # type: ignore[operator]
    pay = telem.payload(final=True)
    assert pay["cold_warm_latency"]["cold_load_ms"] == pytest.approx(107250.5)
    assert pay["cold_warm_latency"]["cold_first_infer_ms"] == pytest.approx(270.0)
    assert pay["external_peak_gb"] == pytest.approx(2.85)
    assert pay["max_rss_gb"] == pytest.approx(3.45)

    # 3. _CoreAiSubprocessClient._merge_response + benchmark_outcomes._merge_daemon_telemetry preserve max_rss_gb & external_peak_gb
    stub_client = object.__new__(opb._CoreAiSubprocessClient)
    stub_client._telemetry = {"peak_gb": 0.0, "four_bucket_metrics": {}, "cold_warm_latency": {}, "profiler_available": False}
    stub_client._merge_response({"max_rss_gb": 3.45, "external_peak_gb": 1.29})
    client_telem = stub_client.telemetry()
    assert client_telem["max_rss_gb"] == pytest.approx(3.45)
    assert client_telem["external_peak_gb"] == pytest.approx(1.29)

    out_mod = _load_script("test_coreai_g4_out_mod", "benchmark_outcomes.py")
    diag_check: dict[str, object] = {}
    out_mod._merge_daemon_telemetry({"phys_footprint_gb": 0.1, "peak_footprint_gb": 0.1, "combined_with_model_mapped_gb": 0.1}, diag_check, client_telem)
    assert diag_check["max_rss_gb"] == pytest.approx(3.45)
    assert diag_check["external_peak_gb"] == pytest.approx(1.29)

    parsed_err = opb._parse_coreai_llm_runner_result("", "Fatal error: Expected 2 inputs, got 4\n", 1, 50.0)
    assert parsed_err["ok"] is False
    assert "Expected 2 inputs, got 4" in parsed_err["error"]

    opb_src = Path(opb.__file__).read_text(encoding="utf-8")
    assert "timeout=600" in opb_src


def test_cat5_cross_family_and_m4_vs_m5_rates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = _load_script("test_cat5_cross_family_out", "benchmark_outcomes.py")
    opb = _load_script("test_cat5_cross_family_opb", "_outcome_public_backends.py")

    # 1. --packages ocr-families --dry-run expands all 14 cross-family packages
    rc_dry = out.main(["run", "--dry-run", "--packages", "ocr-families"])
    assert rc_dry == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["packages"] == list(out.OCR_FAMILY_PACKAGES)
    assert len(plan["packages"]) == 14
    for expected in (
        "fast-ocr",
        "public-ovis-mlx-vlm",
        "public-glm-ocr-mlx-vlm",
        "public-lightonocr2-mlx-vlm",
        "public-deepseek-ocr2-mlx-vlm",
        "public-paddleocr-vl-mlx-vlm",
        "public-nemotron-parse-mlx-vlm",
        "public-rapidocr",
        "public-tesseract",
        "public-docling",
        "public-marker",
    ):
        assert expected in plan["packages"]

    # 2. Family-native OCR prompt resolution (page vs table)
    assert opb.resolve_cat5_native_prompt("public-glm-ocr-mlx-vlm", task_kind="page") == "Text Recognition:"
    assert opb.resolve_cat5_native_prompt("public-glm-ocr-mlx-vlm", task_kind="table") == "Table Recognition:"
    assert opb.resolve_cat5_native_prompt("public-lightonocr2-mlx-vlm", task_kind="page") == ""
    assert opb.resolve_cat5_native_prompt("public-paddleocr-vl-mlx-vlm", task_kind="page") == "OCR:"
    assert opb.resolve_cat5_native_prompt("public-paddleocr-vl-mlx-vlm", task_kind="table") == "Table Recognition:"
    assert "<|grounding|>" in opb.resolve_cat5_native_prompt("public-deepseek-ocr2-mlx-vlm", task_kind="page")

    # 3. _summarize_cat5_rates + compute_public_comparisons + format_outcomes_markdown
    rates = out._summarize_cat5_rates(
        [
            {"backend_used": "ovis:8bit", "model_family": "qwen3.5-ovis", "generated_tokens": 300, "prompt_tokens": 600, "visual_tokens": 500, "decode_ms": 2000.0, "decode_tps": 150.0},
            {"backend_used": "ovis:8bit", "model_family": "qwen3.5-ovis", "generated_tokens": 500, "prompt_tokens": 800, "visual_tokens": 700, "decode_ms": 2000.0, "decode_tps": 250.0},
        ],
        n_pages=2,
        wall_sec=5.0,
        default_family="qwen3.5-ovis",
    )
    assert rates["pages_per_sec"] == pytest.approx(0.4)
    assert rates["sec_per_page"] == pytest.approx(2.5)
    assert rates["total_generated_tokens"] == 800
    assert rates["tokens_per_page"] == pytest.approx(400.0)
    assert rates["decode_tok_s"] == pytest.approx(200.0)
    assert rates["e2e_tok_s"] == pytest.approx(160.0)

    def _cat5_rec(pkg: str, family: str, cfg: str, wall: float, gen_toks: int, dec_tps: float, score: float, mem: float) -> dict[str, object]:
        n = 4
        return {
            "package": pkg,
            "category": 5,
            "config_label": cfg,
            "benchmark": "FinTabNet-OTSL(4)",
            "status": "ok",
            "n_items": n,
            "n_valid": n,
            "wall_sec": wall,
            "raw_items_per_sec": round(n / wall, 4),
            "valid_outputs_per_sec": round(n / wall, 4),
            "objective_score_e2e": score,
            "effective_outcome_per_sec": round((n / wall) * score, 4),
            "per_item_effective_scores": [score] * n,
            "memory_4bucket_gb": {"combined_with_model_mapped_gb": mem},
            "diagnostics": {
                "backend": "ovis" if pkg == "fast-ocr" else pkg,
                "model_family": family,
                "pages_per_sec": round(n / wall, 4),
                "sec_per_page": round(wall / n, 4),
                "total_generated_tokens": gen_toks,
                "tokens_per_page": round(gen_toks / n, 2),
                "decode_tok_s": dec_tps,
                "e2e_tok_s": round(gen_toks / wall, 2) if gen_toks > 0 else 0.0,
            },
            "gate_verdict": "PASS",
        }

    m4_rows = [
        _cat5_rec("fast-ocr", "qwen3.5-ovis", "ovis_gfm_render", wall=4.0, gen_toks=1200, dec_tps=400.0, score=0.90, mem=1.8),
        _cat5_rec("public-glm-ocr-mlx-vlm", "glm-ocr", "glm_ocr_mlx_vlm", wall=8.0, gen_toks=1000, dec_tps=200.0, score=0.88, mem=2.6),
        _cat5_rec("public-rapidocr", "rapidocr-onnx", "rapidocr_onnx", wall=2.0, gen_toks=0, dec_tps=0.0, score=0.45, mem=0.4),
        {"package": "public-deepseek-ocr2-mlx-vlm", "category": 5, "config_label": "deepseek", "benchmark": "all", "status": "skipped", "gate_verdict": "SKIP"},
    ]
    m5_rows = [
        _cat5_rec("fast-ocr", "qwen3.5-ovis", "ovis_gfm_render", wall=5.0, gen_toks=1200, dec_tps=300.0, score=0.90, mem=1.75),
        _cat5_rec("public-glm-ocr-mlx-vlm", "glm-ocr", "glm_ocr_mlx_vlm", wall=10.0, gen_toks=1000, dec_tps=150.0, score=0.88, mem=2.55),
        _cat5_rec("public-rapidocr", "rapidocr-onnx", "rapidocr_onnx", wall=1.6, gen_toks=0, dec_tps=0.0, score=0.45, mem=0.38),
        {"package": "public-deepseek-ocr2-mlx-vlm", "category": 5, "config_label": "deepseek", "benchmark": "all", "status": "skipped", "gate_verdict": "SKIP"},
    ]

    pub_comps = out.compute_public_comparisons(m4_rows)
    assert len(pub_comps) == 2
    glm_pair = next(c for c in pub_comps if c["stock_package"] == "public-glm-ocr-mlx-vlm")
    assert glm_pair["fast_family"] == "qwen3.5-ovis"
    assert glm_pair["stock_family"] == "glm-ocr"
    assert glm_pair["pages_per_sec_ratio"] == pytest.approx(2.0)
    assert glm_pair["decode_tok_s_ratio"] == pytest.approx(2.0)
    assert glm_pair["e2e_tok_s_ratio"] == pytest.approx(2.4)
    assert glm_pair["fast_tokens_per_page"] == pytest.approx(300.0)
    assert glm_pair["stock_tokens_per_page"] == pytest.approx(250.0)

    md_run = out.format_outcomes_markdown(m4_rows)
    assert "### Category 5 OCR Cross-Family Token & Page Rates" in md_run
    assert "`qwen3.5-ovis`" in md_run and "`glm-ocr`" in md_run and "`rapidocr-onnx`" in md_run

    # 4. Cross-chip compare (Apple M4 Pro vs Apple M5) JSON & Markdown tables
    m4_json = tmp_path / "m4_ocr.json"
    m5_json = tmp_path / "m5_ocr.json"
    md_file = tmp_path / "m4_vs_m5.md"
    def write_reports(baseline, candidate):
        for path, chip, memory, rows in (
            (m4_json, "Apple M4 Pro", 48.0, baseline),
            (m5_json, "Apple M5", 24.0, candidate),
        ):
            path.write_text(json.dumps({
                "environment": {"chip": chip, "mem_gb": memory}, "dataset_lock_sha256": "abc", "results": rows,
            }), encoding="utf-8")

    write_reports(m4_rows, m5_rows)
    assert out.main(["compare", str(m4_json), str(m5_json), "--min-eot-ratio", "0.0"]) == 1
    incomplete = json.loads(capsys.readouterr().out)
    assert incomplete["verdict"] == "FAIL"
    for arm in ("baseline", "candidate"):
        assert any(arm in msg and "public-deepseek-ocr2-mlx-vlm" in msg and "skipped" in msg
                   for msg in incomplete["coverage_errors"])

    eligible = {"fast-ocr", "public-glm-ocr-mlx-vlm", "public-rapidocr"}
    write_reports([r for r in m4_rows if r["package"] in eligible], [r for r in m5_rows if r["package"] in eligible])
    rc_json = out.main(["compare", str(m4_json), str(m5_json), "--min-eot-ratio", "0.0", "--markdown-out", str(md_file)])
    assert rc_json == 0
    cmp_payload = json.loads(capsys.readouterr().out)
    assert cmp_payload["verdict"] == "PASS"
    assert len(cmp_payload["comparisons"]) == 3
    fast_cmp = next(c for c in cmp_payload["comparisons"] if c["package"] == "fast-ocr")
    assert fast_cmp["baseline_chip"] == "Apple M4 Pro"
    assert fast_cmp["candidate_chip"] == "Apple M5"
    assert fast_cmp["baseline_pages_per_sec"] == pytest.approx(1.0)
    assert fast_cmp["candidate_pages_per_sec"] == pytest.approx(0.8)
    assert fast_cmp["pages_per_sec_ratio"] == pytest.approx(0.8)
    assert fast_cmp["baseline_tokens_per_page"] == pytest.approx(300.0)
    assert fast_cmp["candidate_tokens_per_page"] == pytest.approx(300.0)
    assert fast_cmp["baseline_decode_tok_s"] == pytest.approx(400.0)
    assert fast_cmp["candidate_decode_tok_s"] == pytest.approx(300.0)
    assert fast_cmp["decode_tok_s_ratio"] == pytest.approx(0.75)
    assert fast_cmp["baseline_e2e_tok_s"] == pytest.approx(300.0)
    assert fast_cmp["candidate_e2e_tok_s"] == pytest.approx(240.0)
    assert fast_cmp["e2e_tok_s_ratio"] == pytest.approx(0.8)

    rc_md = out.main(["compare", str(m4_json), str(m5_json), "--min-eot-ratio", "0.0", "--markdown"])
    assert rc_md == 0
    md_text = capsys.readouterr().out
    assert "### Category 5 Cross-Silicon OCR Token & Page Rates (`Apple M4 Pro` vs `Apple M5`)" in md_text
    assert "M4 Pro `pp/s`" in md_text and "M5 `pp/s`" in md_text
    assert "M4 Pro Dec `tok/s`" in md_text and "M5 Dec `tok/s`" in md_text
    assert "0.80x" in md_text and "0.75x" in md_text
    assert md_file.read_text(encoding="utf-8").strip() == md_text.strip()


def test_cat5_gov_suite_routing_and_stage_gov_parser() -> None:
    out = _load_script("test_gov_suite_routing", "benchmark_outcomes.py")
    ns_gov = out._parse_extra_flags(["--ocr-suites", "gov"])
    assert out._resolve_cat5_suites("fast-ocr", ns_gov) == ["doclaynet_gov", "us_gov_ocr"]
    assert out._resolve_cat5_suites("public-pypdfium2", ns_gov) == ["doclaynet_gov", "us_gov_ocr"]
    assert out._resolve_cat5_suites("public-nuextract3-mlx-vlm", ns_gov) == [
        "vrdu_ad_buy",
        "vrdu_registration",
        "doclaynet_gov",
        "us_gov_ocr",
    ]

    ns_gov_all = out._parse_extra_flags(["--ocr-suites", "gov-all"])
    assert out._resolve_cat5_suites("fast-ocr", ns_gov_all) == [
        "vrdu_ad_buy",
        "vrdu_registration",
        "doclaynet_gov",
        "us_gov_ocr",
    ]
    assert out._resolve_cat5_suites("public-pypdfium2", ns_gov_all) == ["doclaynet_gov", "us_gov_ocr"]

    ns_pdb = out._parse_extra_flags(
        ["--ocr-suites", "puredocbench_legal_gov", "--puredocbench-track", "real", "--puredocbench-images-root", "/tmp/pdb"]
    )
    assert out._resolve_cat5_suites("fast-ocr", ns_pdb) == ["puredocbench_legal_gov"]
    assert ns_pdb.puredocbench_track == "real"
    assert ns_pdb.puredocbench_images_root == "/tmp/pdb"

    parser = out.build_parser()
    parsed = parser.parse_args(
        [
            "stage-gov",
            "--branches",
            "legislative,executive",
            "--sources",
            "uscode,budget,scotus",
            "--per-source",
            "2",
            "--year",
            "2025",
            "--loc-btp-path",
            "/tmp/btp.parquet",
            "--no-loc-btp",
        ]
    )
    assert parsed.cmd == "stage-gov"
    assert parsed.branches == "legislative,executive"
    assert parsed.sources == "uscode,budget,scotus"
    assert parsed.per_source == 2
    assert parsed.year == 2025
    assert parsed.loc_btp_path == "/tmp/btp.parquet"
    assert parsed.no_loc_btp is True


def test_cat5_optional_all_skipping_and_pypdfium_gov_filtering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import _outcome_public_backends as opb

    out = _load_script("test_gov_worker_cpu", "benchmark_outcomes.py")
    # Stub heavy/network core loaders so `--ocr-suites all` exercises optional skip paths cleanly on CPU.
    monkeypatch.setattr(out, "load_olmocr_bench", lambda **kw: [])
    monkeypatch.setattr(out, "load_fintabnet_otsl", lambda **kw: [])
    monkeypatch.setattr(out, "load_omnidocbench_en", lambda **kw: [])
    monkeypatch.setattr(out, "load_cord_v2", lambda **kw: [])
    monkeypatch.setattr(out, "load_vrdu", lambda *a, **kw: [])
    monkeypatch.setattr(
        out,
        "load_doclaynet_gov",
        lambda **kw: (_ for _ in ()).throw(FileNotFoundError("missing doclaynet_gov shard")),
    )
    monkeypatch.setattr(
        out,
        "load_puredocbench_legal_gov",
        lambda **kw: [{"id": "pdb_0", "image_path": None, "text_blocks": [], "tables": [], "equations": []}],
    )
    monkeypatch.setattr(
        out,
        "load_us_gov_ocr",
        lambda **kw: (_ for _ in ()).throw(FileNotFoundError("missing manifest.json")),
    )

    recs = out._run_cat5_worker(
        "fast-ocr",
        tier="tier1",
        config_label="cpu_smoke",
        extra=out._parse_extra_flags(["--ocr-suites", "all"]),
        lock={"datasets": {}},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=2,
        smoke=True,
        home=tmp_path,
        host_mem_gb=48.0,
    )
    assert recs == []

    # Explicit `--ocr-suites puredocbench_legal_gov` must fail loudly when images are missing.
    with pytest.raises(FileNotFoundError, match="PureDocBench"):
        out._run_cat5_worker(
            "fast-ocr",
            tier="tier1",
            config_label="cpu_smoke",
            extra=out._parse_extra_flags(["--ocr-suites", "puredocbench_legal_gov"]),
            lock={"datasets": {}},
            cache_dir=tmp_path,
            local_files_only=True,
            max_items=2,
            smoke=True,
            home=tmp_path,
            host_mem_gb=48.0,
        )

    # `public-pypdfium2` (`supports_images=False`) must skip image-only `loc_btp` entries inside `us_gov_ocr`.
    fake_pdf = tmp_path / "fr.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n")
    fake_img = tmp_path / "scan.jpg"
    fake_img.write_bytes(b"jpg")
    monkeypatch.setattr(
        out,
        "load_us_gov_ocr",
        lambda **kw: [
            {
                "id": "fr:2026-1",
                "branch": "executive",
                "source": "govinfo_fr",
                "pdf_path": str(fake_pdf),
                "image_path": None,
                "page_index": 0,
                "text_blocks": [{"category_type": "text_block", "order": 0, "text": "Federal rule notice text."}],
                "tables": [],
                "equations": [],
            },
            {
                "id": "loc_btp:a1",
                "branch": "executive",
                "source": "loc_btp",
                "pdf_path": None,
                "image_path": str(fake_img),
                "text_blocks": [{"category_type": "text_block", "order": 0, "text": "Scanned letter text."}],
                "tables": [],
                "equations": [],
            },
        ],
    )
    pdf_calls: list[str] = []
    img_calls: list[Any] = []

    def _fake_pdf_fn(pdf_path: str | Path, **kw: Any) -> tuple[str, str, dict[str, Any]]:
        pdf_calls.append(str(pdf_path))
        return "Federal rule notice text.", "stop", {"generated_tokens": 5}

    def _fake_img_fn(*args: Any, **kwargs: Any) -> tuple[str, str, dict[str, Any]]:
        img_calls.append(args)
        raise AssertionError("ocr_image_fn must not be called for supports_images=False")

    fake_ad = SimpleNamespace(
        package="public-pypdfium2",
        default_label="pypdfium2",
        model_family="pypdfium2-text",
        supports_images=False,
        supports_pdf_pages=True,
        ocr_image_fn=_fake_img_fn,
        ocr_pdf_page_fn=_fake_pdf_fn,
        close=lambda: None,
    )
    monkeypatch.setattr(opb, "build_public_cat5_adapter", lambda *a, **kw: fake_ad)
    monkeypatch.setattr(opb, "stock_hf_model_files", lambda *a, **kw: [])

    pdf_recs = out._run_cat5_worker(
        "public-pypdfium2",
        tier="tier1",
        config_label="pypdfium2",
        extra=out._parse_extra_flags(["--ocr-suites", "us_gov_ocr"]),
        lock={"datasets": {}},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=4,
        smoke=False,
        home=tmp_path,
        host_mem_gb=48.0,
    )
    assert len(pdf_recs) == 1
    assert pdf_recs[0]["benchmark"] == "US-Gov-OCR(1)"
    assert len(pdf_calls) == 1 and img_calls == []


def test_cat5_puredocbench_en_flags_and_batched_fast_ocr_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image
    import fast_ocr
    from fast_ocr.types import OCRResult, OCRTimings

    out = _load_script("test_pdb_en_worker", "benchmark_outcomes.py")

    # 1. Parse all net-new Cat-5 runtime/batch/PureDocBench-EN flags cleanly.
    ns = out._parse_extra_flags(
        [
            "--ocr-suites",
            "puredocbench_en",
            "--puredocbench-track",
            "digital",
            "--puredocbench-en-root",
            str(tmp_path),
            "--ocr-batch-size",
            "16",
            "--ocr-kv-i8",
            "q4_quarot",
            "--ocr-gdn-state-mode",
            "int8_blk32",
            "--drop-white-patches",
            "--no-latin-only",
            "--deskew",
            "on",
            "--no-adaptive-resolution",
            "--region-routing",
            "--zoom-recover",
            "--triage-dpi",
            "100",
        ]
    )
    assert out._resolve_cat5_suites("fast-ocr", ns) == ["puredocbench_en"]
    assert ns.puredocbench_track == "digital"
    assert ns.ocr_batch_size == 16
    assert ns.ocr_kv_i8 == "q4_quarot"
    assert ns.ocr_gdn_state_mode == "int8_blk32"
    assert ns.drop_white_patches is True
    assert ns.no_latin_only is True
    assert ns.deskew == "on"
    assert ns.no_adaptive_resolution is True
    assert ns.region_routing is True
    assert ns.zoom_recover is True
    assert ns.triage_dpi == 100

    # 2. Build synthetic PureDocBench-EN tree on disk and verify clean/digital/real image resolution.
    en_root = tmp_path / "puredocbench_en"
    gt_dir = en_root / "gt" / "01_academic" / "01_paper"
    gt_dir.mkdir(parents=True)
    for tr_dir in ("clean", "digital_degraded", "real_degraded"):
        (en_root / "images" / tr_dir / "01_academic" / "01_paper").mkdir(parents=True)

    rows_csv = [
        "page_id,category,subcategory,gt_rel,html_rel,clean_rel,digital_rel,real_rel",
        "p0,01_academic,01_paper,01_academic/01_paper/p0.json,,01_academic/01_paper/p0.png,01_academic/01_paper/p0_d.png,01_academic/01_paper/p0_r.png",
        "p1,01_academic,01_paper,01_academic/01_paper/p1.json,,01_academic/01_paper/p1.png,01_academic/01_paper/p1_d.png,01_academic/01_paper/p1_r.png",
    ]
    (en_root / "release_manifest_en.csv").write_text("\n".join(rows_csv) + "\n", encoding="utf-8")
    for idx_i, pid in enumerate(("p0", "p1")):
        gt_obj = {
            "page_info": {"page_attribute": {"language": "en", "data_source": "synthetic"}},
            "layout_dets": [{"category_type": "text_block", "order": 0, "text": f"Academic paragraph {idx_i}."}],
        }
        (gt_dir / f"{pid}.json").write_text(json.dumps(gt_obj), encoding="utf-8")
        Image.new("RGB", (32, 32), "white").save(en_root / "images" / "clean" / "01_academic" / "01_paper" / f"{pid}.png")
        Image.new("RGB", (32, 32), "white").save(en_root / "images" / "digital_degraded" / "01_academic" / "01_paper" / f"{pid}_d.png")
        Image.new("RGB", (32, 32), "white").save(en_root / "images" / "real_degraded" / "01_academic" / "01_paper" / f"{pid}_r.png")

    loaded_dig = out.load_puredocbench_en(track="digital", en_root=en_root)
    assert len(loaded_dig) == 2
    assert all("_d.png" in str(it["image_path"]) for it in loaded_dig)

    with pytest.raises(FileNotFoundError, match="PureDocBench EN"):
        out.load_puredocbench_en(track="clean", cache_dir=tmp_path / "missing_cache")

    # 3. Verify `_run_cat5_worker` forwards FastOCR kwargs and dispatches `ocr_images(..., batch_size=16)`!
    fast_inits: list[dict[str, Any]] = []
    batch_calls: list[tuple[int, int]] = []

    class _SpyFastOCR:
        def __init__(self, **kwargs: Any) -> None:
            fast_inits.append(dict(kwargs))

        def _get_ovis_engine(self) -> _SpyFastOCR:
            return self

        def ocr_image(self, img: Any, **_kw: Any) -> OCRResult:
            return OCRResult(
                text="tiny",
                raw_text="tiny",
                backend_used="ovis:stub",
                finish_reason="stop",
                timings=OCRTimings(),
            )

        def ocr_images(self, imgs: list[Any], *, batch_size: int = 16, **_kw: Any) -> list[OCRResult]:
            batch_calls.append((len(imgs), int(batch_size)))
            return [
                OCRResult(
                    text=f"Academic paragraph {i}.",
                    raw_text=f"Academic paragraph {i}.",
                    backend_used="ovis:stub",
                    page_index=i,
                    finish_reason="stop",
                    timings=OCRTimings(generated_tokens=4, decode_tps=100.0, decode_ms=40.0),
                )
                for i in range(len(imgs))
            ]

        def close(self) -> None:
            return None

    monkeypatch.setattr(fast_ocr, "FastOCR", _SpyFastOCR)
    run_extra = out._parse_extra_flags(
        [
            "--ocr-backend",
            "ovis",
            "--ocr-suites",
            "puredocbench_en",
            "--puredocbench-track",
            "digital",
            "--puredocbench-en-root",
            str(en_root),
            "--ocr-batch-size",
            "16",
            "--ocr-kv-i8",
            "q4_quarot",
            "--ocr-gdn-state-mode",
            "int8_blk32",
            "--drop-white-patches",
            "--no-latin-only",
            "--deskew",
            "on",
            "--no-adaptive-resolution",
            "--region-routing",
            "--zoom-recover",
        ]
    )
    recs = out._run_cat5_worker(
        "fast-ocr",
        tier="tier1",
        config_label="cat5_batched_test",
        extra=run_extra,
        lock={"datasets": {}},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=2,
        smoke=False,
        home=tmp_path,
        host_mem_gb=48.0,
    )
    assert len(recs) == 1
    assert recs[0]["benchmark"] == "PureDocBench-EN(2)"
    assert fast_inits[0]["kv_i8"] == "q4_quarot"
    assert fast_inits[0]["gdn_state_mode"] == "int8_blk32"
    assert fast_inits[0]["drop_white_patches"] is True
    assert fast_inits[0]["latin_only"] is False
    assert fast_inits[0]["deskew"] == "on"
    assert fast_inits[0]["adaptive_resolution"] is False
    assert fast_inits[0]["region_routing"] is True
    assert fast_inits[0]["zoom_recover"] is True
    assert batch_calls == [(2, 16)]


def test_cat5_full_head_default_and_low_confidence_escape_flags_cpu() -> None:
    """Full output head and the low-confidence page cap are library defaults; the runner only passes the opt-outs."""
    out = _load_script("test_cat5_vocab_flags", "benchmark_outcomes.py")
    ns = out._parse_extra_flags(["--ocr-suites", "fintabnet_otsl"])
    assert ns.latin_only is False and ns.no_latin_only is False and ns.ocr_low_confidence_escape is False
    ns2 = out._parse_extra_flags(["--ocr-suites", "fintabnet_otsl", "--latin-only", "--ocr-low-confidence-escape"])
    assert ns2.latin_only is True and ns2.ocr_low_confidence_escape is True


def test_cat5_auto_warmup_includes_puredocbench_en_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image
    import fast_ocr
    from fast_ocr.types import OCRResult, OCRTimings

    out = _load_script("test_pdb_en_auto_warmup", "benchmark_outcomes.py")
    en_root = tmp_path / "puredocbench_en"
    gt_dir = en_root / "gt" / "01_academic" / "01_paper"
    img_dir = en_root / "images" / "clean" / "01_academic" / "01_paper"
    gt_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)
    (en_root / "release_manifest_en.csv").write_text(
        "page_id,category,subcategory,gt_rel,html_rel,clean_rel,digital_rel,real_rel\n"
        "p0,01_academic,01_paper,01_academic/01_paper/p0.json,,01_academic/01_paper/p0.png,,\n",
        encoding="utf-8",
    )
    (gt_dir / "p0.json").write_text(
        json.dumps(
            {
                "page_info": {"page_attribute": {"language": "en"}},
                "layout_dets": [{"category_type": "text_block", "order": 0, "text": "Hello world."}],
            }
        ),
        encoding="utf-8",
    )
    Image.new("RGB", (32, 32), "white").save(img_dir / "p0.png")

    events: list[str] = []

    class _SpyAutoOCR:
        def __init__(self, **_kw: Any) -> None:
            pass

        def _get_vision_ocr(self) -> Any:
            return SimpleNamespace(recognize_image=lambda *_a, **_kw: events.append("ane_warmup"))

        def _get_ovis_engine(self) -> Any:
            def _warm(*_a: Any, **_kw: Any) -> OCRResult:
                events.append("ovis_warmup")
                return OCRResult(text="", raw_text="", backend_used="ovis:stub", finish_reason="stop", timings=OCRTimings())

            return SimpleNamespace(ocr_image=_warm)

        def ocr_image(self, _img: Any, **_kw: Any) -> OCRResult:
            events.append("timed_ocr")
            return OCRResult(
                text="Hello world.",
                raw_text="Hello world.",
                backend_used="auto:stub",
                finish_reason="stop",
                timings=OCRTimings(generated_tokens=2, decode_tps=50.0, decode_ms=40.0),
            )

        def close(self) -> None:
            return None

    monkeypatch.setattr(fast_ocr, "FastOCR", _SpyAutoOCR)
    extra = out._parse_extra_flags(
        ["--ocr-backend", "auto", "--ocr-suites", "puredocbench_en", "--puredocbench-en-root", str(en_root)]
    )
    recs = out._run_cat5_worker(
        "fast-ocr",
        tier="tier1",
        config_label="auto_pdb_en",
        extra=extra,
        lock={"datasets": {}},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=1,
        smoke=False,
        home=tmp_path,
        host_mem_gb=48.0,
    )
    assert len(recs) == 1 and recs[0]["benchmark"] == "PureDocBench-EN(1)"
    assert events == ["ane_warmup", "ovis_warmup", "timed_ocr"]


def test_vision_group_and_fast_gemma4_vision_worker_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import io
    from PIL import Image
    import fast_gemma4.engine as g4_engine_mod

    out = _load_script("test_vision_gemma4_worker", "benchmark_outcomes.py")

    rc = out.main(["run", "--dry-run", "--packages", "vision"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["packages"] == [
        "fast-gemma4-vision",
        "fast-embeddinggemma-2-vision",
        "fast-pplx-vision",
    ]
    assert out._resolve_cat5_suites("fast-gemma4-vision", out._parse_extra_flags([])) == [
        "olmocr_bench",
        "fintabnet_otsl",
        "omnidocbench_en",
        "cord_v2",
    ]
    assert "vrdu_ad_buy" in out._resolve_cat5_suites("fast-gemma4-vision", out._parse_extra_flags(["--ocr-suites", "gov"]))

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(buf, format="PNG")
    png_bytes = buf.getvalue()

    monkeypatch.setattr(
        out,
        "load_fintabnet_otsl",
        lambda **_kw: [
            {
                "id": "ft0",
                "image_bytes": png_bytes,
                "gold_html": "<table><tr><th>Metric</th><th>2025</th></tr><tr><td>Revenue</td><td>100</td></tr></table>",
            }
        ],
    )
    monkeypatch.setattr(
        out,
        "load_cord_v2",
        lambda **_kw: [
            {
                "id": "cd0",
                "image_bytes": png_bytes,
                "gt_parse": {"menu": [{"nm": "Coffee", "price": "4.50"}], "total": {"total_price": "4.50"}},
                "schema": {
                    "type": "object",
                    "properties": {
                        "menu": {"type": "array"},
                        "total": {"type": "object"},
                    },
                    "required": ["menu", "total"],
                },
            }
        ],
    )

    calls: list[dict[str, Any]] = []

    class _SpyGemma4Engine:
        def __init__(self, **_kw: Any) -> None:
            self.last_multimodal_stats: dict[str, Any] = {}

        def generate(self, prompt: str, *, images: Any = None, json_schema: Any = None, max_tokens: int = 512, max_soft_tokens: Any = None, **_kw: Any) -> Any:
            calls.append(
                {
                    "n_images": len(images or []),
                    "has_schema": json_schema is not None,
                    "max_tokens": max_tokens,
                    "max_soft_tokens": max_soft_tokens,
                }
            )
            self.last_multimodal_stats = {
                "vision_tokens": 280,
                "prompt_tokens": 300,
                "completion_tokens": 16,
                "vision_sec": 0.05,
                "prefill_sec": 0.04,
                "decode_sec": 0.10,
                "decode_tok_s": 160.0,
            }
            if max_tokens <= 2:
                txt = "ok"
            elif json_schema is not None:
                txt = json.dumps({"menu": [{"nm": "Coffee", "price": "4.50"}], "total": {"total_price": "4.50"}})
            else:
                txt = "| Metric | 2025 |\n| --- | --- |\n| Revenue | 100 |"
            return SimpleNamespace(text=txt, finish_reason="stop", prompt_tokens=300, completion_tokens=16)

        def close(self) -> None:
            return None

    monkeypatch.setattr(g4_engine_mod, "FastGemma4Engine", _SpyGemma4Engine)
    extra = out._parse_extra_flags(["--ocr-suites", "fintabnet_otsl,cord_v2", "--max-soft-tokens", "560"])
    recs = out._run_cat5_worker(
        "fast-gemma4-vision",
        tier="tier1",
        config_label="gemma4_vis_test",
        extra=extra,
        lock={"datasets": {}},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=1,
        smoke=False,
        home=tmp_path,
        host_mem_gb=48.0,
    )
    assert [r["benchmark"] for r in recs] == ["FinTabNet-OTSL(1)", "CORD-v2(1)"]
    assert all(r["gate_verdict"] == "PASS" for r in recs)
    assert recs[1]["diagnostics"]["llguidance"] is True
    assert calls[0]["max_tokens"] == 2 and calls[0]["n_images"] == 1 and calls[0]["max_soft_tokens"] == 560
    assert calls[1]["has_schema"] is False and calls[2]["has_schema"] is True


def test_visual_retrieval_workers_embeddinggemma2_and_pplx_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import numpy as np
    from PIL import Image
    from fast_shared.retrieval_index import CompactRetrievalIndex
    import fast_embeddinggemma_2.engine as emb2_mod
    import fast_pplx.engine as pplx_mod

    out = _load_script("test_visual_retrieval_workers", "benchmark_outcomes.py")

    # Verify deterministic query synthesis across all 4 supported sources using real loader keys.
    assert "Revenue" in out._extract_visual_retrieval_query("fintabnet_otsl", {"gold_html": "<table><tr><td>Revenue</td><td>42</td></tr></table>"})
    assert "Abstract" in out._extract_visual_retrieval_query("omnidocbench_en", {"text_blocks": [{"text": "Abstract overview"}]})
    assert "Latte" in out._extract_visual_retrieval_query("cord_v2", {"gt_parse": {"menu": [{"nm": "Latte"}], "total": {"price": "5.00"}}})
    assert "Theorem" in out._extract_visual_retrieval_query("olmocr_bench", {"tests": [{"type": "present", "text": "Theorem 1"}]})
    assert "RESIDENTIAL" in out._extract_visual_retrieval_query(
        "olmocr_bench", {"tests": [{"type": "table", "top_heading": "RESIDENTIAL", "cell": "NEWG"}]}
    )

    # Verify scoring metrics + NaN validity guard.
    fake_corpus = [
        {"id": "fintabnet_otsl:0", "source": "fintabnet_otsl"},
        {"id": "omnidocbench_en:1", "source": "omnidocbench_en"},
        {"id": "cord_v2:2", "source": "cord_v2"},
    ]
    sim_mat = np.array([[0.9, 0.2, 0.1], [0.8, 0.5, 0.1], [0.1, 0.2, np.nan]], dtype=np.float32)
    sc = out._score_visual_retrieval_matrix(sim_mat, fake_corpus)
    assert sc["valid_flags"] == [True, True, False]
    assert sc["per_item_rr"] == [1.0, 0.5, 0.0]
    assert sc["recall_at_1"] == pytest.approx(1.0 / 3.0, abs=1e-4)

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    png_bytes = buf.getvalue()
    omni_img = tmp_path / "omni0.png"
    Image.new("RGB", (32, 32), "white").save(omni_img)

    monkeypatch.setattr(out, "load_fintabnet_otsl", lambda **_kw: [{"id": "ft0", "image_bytes": png_bytes, "gold_html": "<table><td>Revenue 100</td></table>"}])
    monkeypatch.setattr(out, "load_omnidocbench_en", lambda **_kw: [{"id": "od0", "image_path": str(omni_img), "text_blocks": [{"text": "Methods section"}]}])
    monkeypatch.setattr(out, "load_cord_v2", lambda **_kw: [{"id": "cd0", "image_bytes": png_bytes, "gt_parse": {"menu": [{"nm": "Espresso"}]}}])

    emb2_calls: list[dict[str, Any]] = []
    pplx_calls: list[dict[str, Any]] = []
    eye3 = np.eye(3, 8, dtype=np.float32)

    class _SpyEmb2:
        def __init__(self, **_kw: Any) -> None:
            pass

        def _resolve_vision_model_dir(self, _vdir: Any = None) -> Path:
            return tmp_path

        def encode_images(self, images: list[Any], **kw: Any) -> np.ndarray:
            emb2_calls.append({"op": "encode_images", "n": len(images), **kw})
            return np.eye(len(images), 8, dtype=np.float32)

        def build_image_index(self, images: list[Any], **kw: Any) -> CompactRetrievalIndex:
            emb2_calls.append({"op": "build_image_index", "n": len(images), **kw})
            return CompactRetrievalIndex(eye3[: len(images)], mode=kw.get("mode", "fp16"), is_mrl_trained=True)

        def encode_texts(self, texts: list[str], **_kw: Any) -> np.ndarray:
            return eye3[: len(texts)]

        def close(self) -> None:
            return None

    class _SpyPplx:
        model_dir = tmp_path

        def __init__(self, **_kw: Any) -> None:
            pass

        def encode_images(self, images: list[Any], **kw: Any) -> list[np.ndarray]:
            pplx_calls.append({"op": "encode_images", "n": len(images), **kw})
            return [np.ones((1, 8), dtype=np.float32) for _ in images]

        def build_image_index(self, images: list[Any], **kw: Any) -> CompactRetrievalIndex:
            pplx_calls.append({"op": "build_image_index", "n": len(images), **kw})
            # 2 bands per doc with MaxSim exact match on band 0.
            bands = np.vstack([np.vstack([eye3[i : i + 1], np.zeros((1, 8), dtype=np.float32)]) for i in range(len(images))])
            offsets = np.arange(0, 2 * len(images) + 1, 2, dtype=np.int32)
            return CompactRetrievalIndex(bands, doc_offsets=offsets, mode=kw.get("mode", "fp16"), agg="maxsim")

        def encode_queries(self, texts: list[str], **_kw: Any) -> np.ndarray:
            return eye3[: len(texts)]

        def close(self) -> None:
            return None

    monkeypatch.setattr(emb2_mod, "FastEmbeddingGemma2", _SpyEmb2)
    monkeypatch.setattr(pplx_mod, "FastPplx", _SpyPplx)

    r_emb2 = out._run_visual_retrieval_worker(
        "fast-embeddinggemma-2-vision",
        tier="tier1",
        config_label="emb2_vis",
        extra=out._parse_extra_flags(["--max-soft-tokens", "280", "--visual-index-mode", "fp16"]),
        lock={"datasets": {}},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=1,
        smoke=False,
        home=tmp_path,
        host_mem_gb=48.0,
    )
    r_pplx = out._run_visual_retrieval_worker(
        "fast-pplx-vision",
        tier="tier1",
        config_label="pplx_vis",
        extra=out._parse_extra_flags(["--visual-chunks", "4", "--no-visual-crop-margins", "--grid-bucket-step", "4"]),
        lock={"datasets": {}},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=1,
        smoke=False,
        home=tmp_path,
        host_mem_gb=48.0,
    )
    assert len(r_emb2) == 1 and len(r_pplx) == 1
    assert r_emb2[0]["benchmark"] == r_pplx[0]["benchmark"] == "VisualRetrieval(3)"
    assert r_emb2[0]["objective_score_e2e"] == 1.0 and r_pplx[0]["objective_score_e2e"] == 1.0
    assert r_emb2[0]["diagnostics"]["recall_at_1"] == 1.0 and r_pplx[0]["diagnostics"]["recall_at_1"] == 1.0
    assert (
        r_emb2[0]["sub_benchmarks"]["visual_retrieval"]["ordered_query_ids_sha256"]
        == r_pplx[0]["sub_benchmarks"]["visual_retrieval"]["ordered_query_ids_sha256"]
    )
    assert emb2_calls[0]["op"] == "encode_images" and emb2_calls[1]["max_soft_tokens"] == 280
    assert pplx_calls[0]["op"] == "encode_images" and pplx_calls[1]["chunks"] == 4
    assert pplx_calls[1]["crop_margins"] is False and pplx_calls[1]["grid_bucket_step"] == 4


def test_cat5_ocr_batch_policy_and_kie_batched_schemas_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    from PIL import Image
    import fast_ocr
    from fast_ocr.types import OCRResult, OCRTimings

    out = _load_script("test_cat5_kie_batch", "benchmark_outcomes.py")

    # 1. Verify `--ocr-batch-size auto` policy resolves 16 for table/KIE suites and 1 for long prose
    ns_auto = out._parse_extra_flags([])
    assert ns_auto.ocr_batch_size == "auto"
    assert out._resolve_cat5_suite_batch_size("fintabnet_otsl", ns_auto) == 16
    assert out._resolve_cat5_suite_batch_size("cord_v2", ns_auto) == 16
    assert out._resolve_cat5_suite_batch_size("vrdu_ad_buy", ns_auto) == 16
    assert out._resolve_cat5_suite_batch_size("vrdu_registration", ns_auto) == 16
    assert out._resolve_cat5_suite_batch_size("olmocr_bench", ns_auto) == 1
    assert out._resolve_cat5_suite_batch_size("omnidocbench_en", ns_auto) == 1
    assert out._resolve_cat5_suite_batch_size("us_gov_ocr", ns_auto) == 1

    ns_explicit = out._parse_extra_flags(["--ocr-batch-size", "1"])
    assert ns_explicit.ocr_batch_size == 1
    assert out._resolve_cat5_suite_batch_size("cord_v2", ns_explicit) == 1

    # 2. Verify CORD-v2 routes batched per-item schemas to ovis.ocr_images(..., schemas=..., batch_size=16) under auto policy
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, format="PNG")
    png_bytes = buf.getvalue()
    cord_items = [
        {
            "id": f"cord_{i}",
            "image_bytes": png_bytes,
            "schema": {"type": "object", "properties": {f"field_{i}": {"type": "string"}}, "required": [f"field_{i}"]},
            "gt_parse": {f"field_{i}": f"val_{i}"},
        }
        for i in range(2)
    ]
    monkeypatch.setattr(out, "load_cord_v2", lambda **_kw: list(cord_items))

    batch_calls: list[dict[str, Any]] = []

    class _SpyKIEOvis:
        def ocr_image(self, *_a: Any, **_kw: Any) -> OCRResult:
            return OCRResult(text="{}", raw_text="{}", backend_used="ovis:stub", finish_reason="stop", timings=OCRTimings())

        def ocr_images(
            self,
            imgs: list[Any],
            *,
            prompts: list[str] | None = None,
            schemas: list[dict[str, Any]] | None = None,
            batch_size: int = 16,
            **_kw: Any,
        ) -> list[OCRResult]:
            batch_calls.append({"n": len(imgs), "prompts": prompts, "schemas": schemas, "batch_size": batch_size})
            return [
                OCRResult(
                    text=json.dumps({f"field_{i}": f"val_{i}"}),
                    raw_text=json.dumps({f"field_{i}": f"val_{i}"}),
                    backend_used="ovis:stub",
                    page_index=i,
                    finish_reason="stop",
                    timings=OCRTimings(generated_tokens=6, decode_tps=120.0, decode_ms=50.0),
                )
                for i in range(len(imgs))
            ]

    class _SpyKIEFastOCR:
        def __init__(self, **_kw: Any) -> None:
            self._ov = _SpyKIEOvis()

        def _get_ovis_engine(self) -> _SpyKIEOvis:
            return self._ov

        def close(self) -> None:
            return None

    monkeypatch.setattr(fast_ocr, "FastOCR", _SpyKIEFastOCR)
    extra = out._parse_extra_flags(["--ocr-backend", "ovis", "--ocr-suites", "cord_v2"])
    recs = out._run_cat5_worker(
        "fast-ocr",
        tier="tier1",
        config_label="cord_auto_batch",
        extra=extra,
        lock={"datasets": {}},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=2,
        smoke=False,
        home=tmp_path,
        host_mem_gb=48.0,
    )
    assert len(recs) == 1 and recs[0]["benchmark"] == "CORD-v2(2)"
    assert recs[0]["objective_score_e2e"] == 1.0
    assert len(batch_calls) == 1
    assert batch_calls[0]["n"] == 2
    assert batch_calls[0]["batch_size"] == 16
    assert len(batch_calls[0]["schemas"]) == 2
    assert batch_calls[0]["schemas"][0] != batch_calls[0]["schemas"][1]


def test_spawn_isolated_worker_handles_nonnewline_prefix_and_worker_out_file_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_spawn_isolated_worker recovers worker JSON both via --worker-out-file and non-newline stdout marker."""
    import subprocess
    from types import SimpleNamespace

    out = _load_script("test_outcomes_worker_io", "benchmark_outcomes.py")
    seen_cmds: list[list[str]] = []

    def _fake_popen_file(cmd, **_kw):
        seen_cmds.append(list(cmd))
        out_path = Path(cmd[cmd.index("--worker-out-file") + 1])
        out_path.write_text(
            json.dumps({"records": [{"package": "fast-embeddinggemma-2", "status": "ok", "gate_verdict": "PASS"}]}),
            encoding="utf-8",
        )

        class _Proc:
            returncode = 0
            pid = 12345

            def communicate(self, timeout=None):
                return ("E5RT STL exception without newline.", "")

        return _Proc()

    args = SimpleNamespace(
        tier="tier1",
        lockfile=None,
        lock_path=str(tmp_path / "worker.lock"),
        cache_dir=None,
        local_files_only=True,
        max_items=None,
        smoke=False,
        include_unconstrained_baseline=False,
        no_wired_limit=True,
        openai_url=None,
        openai_model=None,
        coreai_python=None,
        pplx_mlx_path=None,
        max_coarse_tokens=None,
        timeout_sec=30,
    )
    monkeypatch.setattr(subprocess, "Popen", _fake_popen_file)
    recs = out._spawn_isolated_worker(
        python_exe=sys.executable,
        pkg_name="fast-embeddinggemma-2",
        label="pk",
        extra_flags="",
        args=args,
    )
    assert seen_cmds and "--worker-out-file" in seen_cmds[0]
    assert recs == [{"package": "fast-embeddinggemma-2", "status": "ok", "gate_verdict": "PASS"}]

    # When --worker-out-file is absent/unwritten, substring match recovers marker preceded by non-newline C++ stderr/stdout.
    def _fake_popen_stdout(cmd, **_kw):
        class _Proc:
            returncode = 0
            pid = 12346

            def communicate(self, timeout=None):
                marker = out._WORKER_MARKER + json.dumps({"records": [{"package": "fast-bge-small", "status": "ok"}]})
                return (f"E5RT STL noise...weights.bin.{marker}\n", "")

        return _Proc()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen_stdout)
    recs_stdout = out._spawn_isolated_worker(
        python_exe=sys.executable,
        pkg_name="fast-bge-small",
        label="pk",
        extra_flags="",
        args=args,
    )
    assert recs_stdout == [{"package": "fast-bge-small", "status": "ok"}]


def test_wave2_root_runner_updates_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify Qwen3/GPT-OSS batch split, laya-hetero flag, gate exit code vs --advisory-gates, emb2 enable_ane, and monorepo specs."""
    out = _load_script("test_wave2_outcomes", "benchmark_outcomes.py")
    mono = _load_script("test_wave2_mono", "benchmark_monorepo.py")

    # 1. Extra flags accept --backend laya-hetero
    ns_lh = out._parse_extra_flags(["--backend", "laya-hetero"])
    assert ns_lh.backend == "laya-hetero"

    # 2. gate_verdict=FAIL returns exit 1 by default and exit 0 with --advisory-gates
    monkeypatch.setattr(out, "_hw_lock", out._null_ctx)
    fail_rec = out._build_record(
        package="fast-pplx",
        category=1,
        config_label="gpu",
        benchmark="retrieval",
        valid_flags=[True, True],
        item_scores=[0.8, 0.8],
        wall_sec=1.0,
        diagnostics={},
        memory_4bucket_gb={"combined_with_model_mapped_gb": 99.0},
        sub_benchmarks={},
        host_mem_gb=24.0,
    )
    assert fail_rec["gate_verdict"] == "FAIL"
    monkeypatch.setattr(out, "_spawn_isolated_worker", lambda **_kw: [fail_rec])
    assert out.main(["run", "--packages", "fast-pplx", "--allow-contended"]) == 1
    _ = capsys.readouterr()
    assert out.main(["run", "--packages", "fast-pplx", "--allow-contended", "--advisory-gates"]) == 0
    _ = capsys.readouterr()

    # 3. _run_visual_retrieval_worker passes enable_ane=False when eff_mode == 'gpu'
    seen_emb2_kw: list[dict[str, Any]] = []
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    png_bytes = buf.getvalue()

    class _FakeEmb2:
        def __init__(self, **kw: Any) -> None:
            seen_emb2_kw.append(dict(kw))

        def _resolve_vision_model_dir(self, _vdir: Any = None) -> Path:
            return tmp_path

        def encode_images(self, images: list[Any], **_kw: Any):
            import numpy as np

            return np.eye(len(images), 4, dtype=np.float32)

        def build_image_index(self, images: list[Any], **_kw: Any):
            import numpy as np

            return SimpleNamespace(score_all=lambda qv: np.eye(len(qv), len(images), dtype=np.float32))

        def encode_texts(self, texts: list[str], **_kw: Any):
            import numpy as np

            return np.eye(len(texts), 4, dtype=np.float32)

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "fast_embeddinggemma_2.engine", SimpleNamespace(FastEmbeddingGemma2=_FakeEmb2))
    monkeypatch.setattr(
        out,
        "load_fintabnet_otsl",
        lambda **_kw: [{"id": "ft0", "image_bytes": png_bytes, "gold_html": "<table><td>Revenue 100</td></table>"}],
    )
    monkeypatch.setattr(out, "load_omnidocbench_en", lambda **_kw: [])
    monkeypatch.setattr(out, "load_cord_v2", lambda **_kw: [])
    out._run_visual_retrieval_worker(
        "fast-embeddinggemma-2-vision",
        tier="tier1",
        config_label="gpu_test",
        extra=out._parse_extra_flags([]),
        lock={"datasets": {}},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=1,
        smoke=True,
        home=tmp_path,
        host_mem_gb=24.0,
    )
    assert seen_emb2_kw and seen_emb2_kw[0]["enable_ane"] is False

    # 4. benchmark_monorepo.py includes fast-qwen3 & fast-ocr with expected args
    assert "fast-qwen3" in mono._SPEC_BY_NAME and "fast-ocr" in mono._SPEC_BY_NAME
    mono_args = mono.build_parser().parse_args([])
    assert "--batch-size" in mono._effective_bench_args(mono._SPEC_BY_NAME["fast-qwen3"], mono_args, host_mem_gb=48.0)
    assert "32" in mono._effective_bench_args(mono._SPEC_BY_NAME["fast-qwen3"], mono_args, host_mem_gb=48.0)
    assert "16" in mono._effective_bench_args(mono._SPEC_BY_NAME["fast-qwen3"], mono_args, host_mem_gb=24.0)


def test_standalone_repeat_loop_gate_scoped_to_constrained_json() -> None:
    """Verify standalone `_build_record` hard-FAILs loops only on schema-constrained runs while paired gates still catch regressions."""
    out = _load_script("test_loop_gate_scope", "benchmark_outcomes.py")

    def _make_rec(category: int, diag: dict[str, Any]):
        return out._build_record(
            package="fast-gemma4",
            category=category,
            config_label="test",
            benchmark="test_suite",
            valid_flags=[True, False],
            item_scores=[1.0, 0.0],
            wall_sec=1.0,
            diagnostics=diag,
            memory_4bucket_gb={"combined_with_model_mapped_gb": 4.0},
            sub_benchmarks={},
            host_mem_gb=24.0,
        )

    cat4_fail = _make_rec(4, {"repeat_loop_count": 1, "llguidance": True})
    assert cat4_fail["gate_verdict"] == "FAIL"
    assert "repeat_loop_count=1 > 0" in cat4_fail["gate_reasons"]

    cat5_json_fail = _make_rec(5, {"repeat_loop_count": 1, "llguidance": True})
    assert cat5_json_fail["gate_verdict"] == "FAIL"
    assert "repeat_loop_count=1 > 0" in cat5_json_fail["gate_reasons"]

    cat3_pass = _make_rec(3, {"repeat_loop_count": 2})
    assert cat3_pass["gate_verdict"] == "PASS"
    assert cat3_pass["diagnostics"]["repeat_loop_count"] == 2

    cat5_ocr_pass = _make_rec(5, {"repeat_loop_count": 2})
    assert cat5_ocr_pass["gate_verdict"] == "PASS"
    assert cat5_ocr_pass["diagnostics"]["repeat_loop_count"] == 2

    # Paired promotion gate still fails when candidate increases repeat_loop_count over baseline.
    base_rec = _make_rec(3, {"repeat_loop_count": 2})
    cand_reg = _make_rec(3, {"repeat_loop_count": 3})
    gate = out.evaluate_promotion_gates(base_rec, cand_reg)
    assert gate.verdict == "FAIL"
    assert any("repeat_loop_count=3 > baseline=2" in r for r in gate.reasons)


def test_cat2_cascade_oof_flags_and_mmlu_budget_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `--backend laya-kev-cascade`, `--calibrate-oof`, and uniform `--mmlu-max-tokens` parsing + execution."""
    out = _load_script("test_cat2_cascade_harness", "benchmark_outcomes.py")

    ns_default = out._parse_extra_flags([])
    assert ns_default.mmlu_max_tokens == 256
    assert ns_default.calibrate_oof is False

    ns_casc = out._parse_extra_flags(
        [
            "--backend",
            "laya-kev-4b-cascade",
            "--cascade-tau",
            "0.45",
            "--cascade-tertiary-tau",
            "0.35",
            "--calibrate-oof",
            "--mmlu-max-tokens",
            "512",
        ]
    )
    assert ns_casc.backend == "laya-kev-4b-cascade"
    assert ns_casc.cascade_tau == pytest.approx(0.45)
    assert ns_casc.cascade_tertiary_tau == pytest.approx(0.35)
    assert ns_casc.calibrate_oof is True
    assert ns_casc.mmlu_max_tokens == 512

    class _FakeProbe:
        def __init__(self, **_kw: Any) -> None:
            pass

        def snapshot(self) -> dict[str, Any]:
            return {"mlx_peak_gb": 1.0, "phys_footprint_gb": 1.5, "peak_footprint_gb": 2.0}

    class _FakeGuard:
        def arm(self) -> None:
            pass

        def check(self) -> tuple[bool, Any]:
            return True, None

    monkeypatch.setattr(out, "FourBucketMemoryProbe", _FakeProbe)
    monkeypatch.setattr(out, "DeviceMemoryGuard", _FakeGuard)
    monkeypatch.setattr(out, "_memory_4bucket_dict", lambda _p: {"combined_with_model_mapped_gb": 2.0})
    monkeypatch.setattr(
        out,
        "load_ragtruth",
        lambda **_kw: [
            {"id": f"rt{i}", "context": f"ctx{i % 2}", "query": "q", "response": f"r{i}", "is_faithful": bool(i % 2)}
            for i in range(6)
        ],
    )
    cl_doms = list(out.CLINC_STAGE1_DOMAINS)
    monkeypatch.setattr(
        out,
        "load_clinc_oos",
        lambda **_kw: {
            "items": [
                {
                    "id": f"cl{i}",
                    "text": f"utterance {i}",
                    "domain": "out_of_scope" if i >= 5 else cl_doms[i % 2],
                    "is_oos": i >= 5,
                    "intent_label": "oos" if i >= 5 else "intent_a",
                    "split": "test",
                }
                for i in range(10)
            ]
        },
    )
    monkeypatch.setattr(
        out,
        "load_reward_bench_2",
        lambda **_kw: [
            {"id": "rb0", "prompt": "p0", "candidates": ["c0", "c1", "c2", "c3"], "gold_idx": 0, "subset": "Math"}
        ],
    )
    monkeypatch.setattr(
        out,
        "evaluate_clinc_two_stage",
        lambda items, s1, s2: {
            "stage1_domain_acc": 0.6,
            "end_to_end_151_acc": 0.5,
            "end_to_end_151_acc_given_valid": 0.5,
            "oos_auroc": 0.85,
            "oos_f1": 0.65,
            "stage1_nll": 1.4,
            "per_item_valid": [True] * len(items),
            "per_item_scores": [0.5] * len(items),
        },
    )

    import fast_decision_models.calibration as cal_mod
    import fast_decision_models.kev_mlx as kev_mod
    import fast_decision_models.laya_hetero as laya_h_mod
    import fast_decision_models.paths as paths_mod

    monkeypatch.setattr(paths_mod, "resolve_laya_dir", lambda *_a, **_kw: tmp_path / "laya")
    monkeypatch.setattr(paths_mod, "ensure_laya_dylib", lambda *_a, **_kw: tmp_path / "lib.dylib")
    monkeypatch.setattr(paths_mod, "resolve_kev_dir", lambda *_a, **_kw: tmp_path / "kev")

    closed = {"n": 0}

    class _FakeLayaHetero:
        def __init__(self, *_a: Any, **kwargs: Any) -> None:
            assert kwargs["mode"] == "ane"
            self.peak_gb = 1.25

        def encode_item(self, state: Any, qdef: Any, on_truncate: str = "ignore") -> dict[str, Any]:
            return {"ids": [1, 2, 3], "original_state_tokens": 2, "truncated": False, "state": state, "qdef": qdef}

        def score_noul_batch(self, encs: list[Any]) -> list[float]:
            return [0.2 if (i % 2 == 0) else 0.85 for i in range(len(encs))]

        def score_choice_batch(self, encs: list[Any]) -> list[list[float]]:
            out_p: list[list[float]] = []
            for e in encs:
                k = len(e["qdef"].get("criteria") or e["qdef"].get("options") or [])
                if k == len(cl_doms):
                    # Uncertain on first 4 items to force escalation to Kev.
                    row = [1.0 / k] * k
                    if "utterance 8" in str(e["state"]):
                        oos_i = cl_doms.index("out_of_scope")
                        row = [0.02] * k
                        row[oos_i] = 1.0 - 0.02 * (k - 1)
                    out_p.append(row)
                else:
                    row = [0.1 / max(1, k - 1)] * k
                    if row:
                        row[0] = 0.9
                    out_p.append(row)
            return out_p

        def telemetry(self) -> dict[str, Any]:
            return {"mode": "hetero"}

        def close(self) -> float:
            closed["n"] += 1
            return 1.25

    class _FakeKev:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def score_multi_states(self, pairs: list[Any], batch_docs: int = 8) -> list[list[tuple[list[float], list[float]]]]:
            res = []
            for _st, qdefs in pairs:
                k = len(qdefs[0].get("criteria") or qdefs[0].get("options") or [1, 2])
                row = [0.01] * k
                row[0] = 1.0 - 0.01 * (k - 1)
                res.append([(row, row)])
            return res

        def close(self) -> None:
            closed["n"] += 1

    monkeypatch.setattr(laya_h_mod, "LayaHeteroEngine", _FakeLayaHetero)
    monkeypatch.setattr(kev_mod, "Kev08bMlxBackend", _FakeKev)
    monkeypatch.setattr(kev_mod, "Kev4bMlxBackend", _FakeKev)
    # Use a deterministic fast DecisionCascadeScorer wrapper via the real class.
    assert hasattr(cal_mod, "DecisionCascadeScorer")

    rec = out._run_cat2_single_backend(
        "laya-kev-cascade",
        tier="tier1",
        config_label="",
        extra=out._parse_extra_flags(["--backend", "laya-kev-cascade", "--cascade-tau", "0.40", "--calibrate-oof"]),
        lock={},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=None,
        smoke=False,
        home=tmp_path,
        host_mem_gb=24.0,
    )
    assert rec["config_label"] == "laya_kev_cascade"
    assert rec["diagnostics"]["backend"] == "laya-kev-cascade"
    assert rec["diagnostics"]["experimental"] is True
    assert rec["diagnostics"]["calibrate_oof"] is True
    assert rec["diagnostics"]["cascade_esc_rate"] > 0.0
    assert rec["diagnostics"]["cascade_tier_counts"]["escalation"] > 0
    assert closed["n"] >= 2


def test_ocr_max_tokens_default_and_cat3_thinking_routing_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Gap 4 (`fast-ocr` 8192 vs `public_*` 4096) and Gap 2 (Gemma4 MMLU thinking / Qwen IFBench 1024)."""
    out = _load_script("test_gap2_gap4_outcomes_mod", "benchmark_outcomes.py")

    ns_default = out._parse_extra_flags([])
    assert out._resolve_ocr_max_tokens("fast-ocr", ns_default) == 8192
    assert out._resolve_ocr_max_tokens("public-ovis-mlx-vlm", ns_default) == 4096

    ns_override = out._parse_extra_flags(["--ocr-max-tokens", "2048"])
    assert out._resolve_ocr_max_tokens("fast-ocr", ns_override) == 2048
    assert out._resolve_ocr_max_tokens("public-ovis-mlx-vlm", ns_override) == 2048

    class _FakeProbe:
        def __init__(self, **_kw: Any) -> None:
            pass

    class _FakeGuard:
        def arm(self) -> None:
            pass

        def check(self) -> tuple[bool, Any]:
            return True, None

    monkeypatch.setattr(out, "FourBucketMemoryProbe", _FakeProbe)
    monkeypatch.setattr(out, "DeviceMemoryGuard", _FakeGuard)
    monkeypatch.setattr(out, "_memory_4bucket_dict", lambda _p: {"combined_with_model_mapped_gb": 2.0})
    monkeypatch.setattr(
        out,
        "load_ifbench_test",
        lambda **_kw: [{"id": "if0", "prompt": "Say ok", "instruction_id_list": ["keywords:existence"], "kwargs": [{"keywords": ["ok"]}]}],
    )
    monkeypatch.setattr(
        out,
        "load_mmlu_redux",
        lambda **_kw: [{"id": "mm0", "subject": "math", "question": "1+1?", "choices": ["1", "2", "3", "4"], "answer_idx": 1, "answer_letter": "B"}],
    )
    monkeypatch.setattr(
        out,
        "load_math_500",
        lambda **_kw: [{"id": "m0", "problem": "1+1", "answer": "2", "subject": "algebra", "level": 1}],
    )
    monkeypatch.setattr(out, "evaluate_instruction_following", lambda items, txts, **_kw: {"n_items": len(items), "n_valid": len(items), "prompt_strict_acc": 1.0, "prompt_loose_acc": 1.0, "instruction_strict_acc": 1.0, "instruction_loose_acc": 1.0, "repeat_4gram_rate": 0.0, "repeat_loop_count": 0, "per_item_valid": [True] * len(items), "per_item_scores": [1.0] * len(items)})
    monkeypatch.setattr(out, "evaluate_mmlu_redux", lambda items, txts, **_kw: {"n_items": len(items), "n_valid": len(items), "exact_accuracy": 1.0, "n_subjects": 1, "repeat_4gram_rate": 0.0, "repeat_loop_count": 0, "per_item_valid": [True] * len(items), "per_item_scores": [1.0] * len(items)})
    monkeypatch.setattr(out, "evaluate_math_500", lambda items, txts, **_kw: {"n_items": len(items), "n_valid": len(items), "verified_accuracy": 1.0, "level_accuracy": {"1": 1.0}, "repeat_4gram_rate": 0.0, "repeat_loop_count": 0, "per_item_valid": [True] * len(items), "per_item_scores": [1.0] * len(items)})

    recorded_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeTok:
        def llguidance_tokenizer(self) -> Any:
            return None

    class _FakeEng:
        def __init__(self, pkg_tag: str) -> None:
            self.pkg_tag = pkg_tag
            self.tokenizer = _FakeTok()
            self.model = SimpleNamespace(model_dir=tmp_path, vocab_size=1000)

        def generate_batch(self, prompts: list[str], **kwargs: Any) -> Any:
            recorded_calls.append((self.pkg_tag, dict(kwargs)))
            items = [SimpleNamespace(text="Answer: B", finish_reason="stop", token_ids=[1, 2]) for _ in prompts]
            return SimpleNamespace(items=items, stats={"completion_tokens": len(prompts) * 2})

        def close(self) -> None:
            pass

    import fast_gemma4.engine as g4_eng_mod
    import fast_qwen3.engine as q3_eng_mod

    monkeypatch.setattr(g4_eng_mod, "FastGemma4Engine", lambda **_kw: _FakeEng("fast-gemma4"))
    monkeypatch.setattr(q3_eng_mod, "FastQwen3Engine", lambda **_kw: _FakeEng("fast-qwen3"))

    extra = out._parse_extra_flags(["--categories", "3"])
    lock_stub = {"datasets": {"mmlu_redux_2": {"subjects": ["math"]}}}
    out._run_llm_worker(
        "fast-gemma4",
        tier="tier1",
        config_label="g4",
        extra=extra,
        lock=lock_stub,
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=1,
        smoke=False,
        include_unconstrained=False,
        home=tmp_path,
        host_mem_gb=24.0,
    )
    out._run_llm_worker(
        "fast-qwen3",
        tier="tier1",
        config_label="q3",
        extra=extra,
        lock=lock_stub,
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=1,
        smoke=False,
        include_unconstrained=False,
        home=tmp_path,
        host_mem_gb=24.0,
    )

    g4_calls = [kw for tag, kw in recorded_calls if tag == "fast-gemma4"]
    q3_calls = [kw for tag, kw in recorded_calls if tag == "fast-qwen3"]
    # Order per worker: [0]=warmup, [1]=IFBench, [2]=MMLU-Redux, [3]=MATH-500
    assert g4_calls[1]["enable_thinking"] is False and g4_calls[1]["max_tokens"] == 512
    assert g4_calls[2]["enable_thinking"] is True and g4_calls[2]["thinking_budget_tokens"] == 1024 and g4_calls[2]["max_tokens"] == 256
    assert g4_calls[3]["enable_thinking"] is False and g4_calls[3]["max_tokens"] == 1536

    assert q3_calls[1]["enable_thinking"] is False and q3_calls[1]["max_tokens"] == 1024
    assert q3_calls[2]["enable_thinking"] is False and q3_calls[2]["max_tokens"] == 256
    assert q3_calls[3]["enable_thinking"] is False and q3_calls[3]["max_tokens"] == 1536

    # Tier-2 also includes IFEval and LiveBench-Reasoning: verify IFEval matches IFBench max_tokens policy.
    recorded_calls.clear()
    monkeypatch.setattr(
        out,
        "load_ifeval",
        lambda **_kw: [{"id": "ife0", "prompt": "Say hi", "instruction_id_list": ["keywords:existence"], "kwargs": [{"keywords": ["hi"]}]}],
    )
    monkeypatch.setattr(
        out,
        "load_livebench_reasoning",
        lambda **_kw: [{"id": "lb0", "prompt": "Solve x=1"}],
    )
    monkeypatch.setattr(
        out,
        "evaluate_livebench_reasoning",
        lambda items, txts, **_kw: {
            "n_items": len(items),
            "n_valid": len(items),
            "verified_accuracy": 1.0,
            "repeat_4gram_rate": 0.0,
            "repeat_loop_count": 0,
            "per_item_valid": [True] * len(items),
            "per_item_scores": [1.0] * len(items),
        },
    )
    for pkg_n, cfg_l in (("fast-gemma4", "g4"), ("fast-qwen3", "q3")):
        out._run_llm_worker(
            pkg_n,
            tier="tier2",
            config_label=cfg_l,
            extra=extra,
            lock=lock_stub,
            cache_dir=tmp_path,
            local_files_only=True,
            max_items=1,
            smoke=False,
            include_unconstrained=False,
            home=tmp_path,
            host_mem_gb=24.0,
        )
    g4_t2 = [kw for tag, kw in recorded_calls if tag == "fast-gemma4"]
    q3_t2 = [kw for tag, kw in recorded_calls if tag == "fast-qwen3"]
    # Order per Tier-2 worker: [0]=warmup, [1]=IFBench, [2]=IFEval, [3]=MMLU-Redux, [4]=MATH-500, [5]=LiveBench
    assert g4_t2[2]["enable_thinking"] is False and g4_t2[2]["max_tokens"] == 512
    assert q3_t2[2]["enable_thinking"] is False and q3_t2[2]["max_tokens"] == 1024


def test_cat1_subchunk_maxsim_and_cat2_genrm_worker_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify --sub-chunk-chars + --cat1-reranker genrm in Cat 1 and --backend genrm in Cat 2."""
    import numpy as np

    out = _load_script("test_cat1_cat2_genrm_mod", "benchmark_outcomes.py")

    class _FakeProbe:
        def __init__(self, **_kw: Any) -> None:
            pass

    class _FakeGuard:
        def arm(self) -> None:
            pass

        def check(self) -> tuple[bool, Any]:
            return True, None

    monkeypatch.setattr(out, "FourBucketMemoryProbe", _FakeProbe)
    monkeypatch.setattr(out, "DeviceMemoryGuard", _FakeGuard)
    monkeypatch.setattr(out, "_memory_4bucket_dict", lambda _p: {"combined_with_model_mapped_gb": 1.5})

    # Part A: Cat-1 --sub-chunk-chars 256 --cat1-reranker genrm
    monkeypatch.setattr(
        out,
        "load_nanobeir_subset",
        lambda *_a, **_kw: {
            "queries": {"q0": "termination notice"},
            "corpus": {"d0": "Lease termination notice.", "d1": "Unrelated parking addendum."},
            "qrels": {"q0": {"d0": 1.0}},
        },
    )
    monkeypatch.setattr(
        out,
        "load_legalbench_rag",
        lambda **_kw: {
            "subsets": ["cuad"],
            "corpus_texts": {
                "doc0": "Tenant shall give thirty days written notice prior to termination of the lease.",
                "doc1": "Landlord shall maintain exterior structural roof components during lease term.",
            },
            "queries": [{"id": "lq0", "query": "written notice termination", "gold_spans": [("doc0", 0, 79)]}],
        },
    )
    monkeypatch.setattr(
        out,
        "evaluate_retrieval_rankings",
        lambda q_ids, *_a, **_kw: {
            "n_docs": 2,
            "ndcg@10": 1.0,
            "mrr@10": 1.0,
            "recall@10": 1.0,
            "per_query_ids": list(q_ids),
            "per_query_valid": [True] * len(q_ids),
            "per_query_ndcg": [1.0] * len(q_ids),
        },
    )
    monkeypatch.setattr(out, "evaluate_mrl_dtype_grid", lambda *_a, **_kw: {"mrl_128_int8_delta_ndcg@10": 0.0})

    class _FakePplx:
        def __init__(self, **_kw: Any) -> None:
            class _Tok:
                class _Raw:
                    def encode(self, txt: str, add_special_tokens: bool = False):
                        _ = add_special_tokens
                        return SimpleNamespace(ids=[1] * max(1, len(txt.split())))

                _tokenizer = _Raw()

                def encode(self, txt: str):
                    return [1] * max(1, len(txt.split()))

                def _pack_context_windows(self, chunks, **_kw):
                    ch_l = list(chunks)
                    return [SimpleNamespace(chunks=ch_l, emit_start=0, spans=[(i, i + 1) for i in range(len(ch_l))])]

            self.tokenizer = _Tok()

        def encode_queries(self, txts, **_kw):
            return np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(txts), 1))

        def encode_documents(self, txts, **_kw):
            return np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(txts), 1))

        def encode_contextual_chunks(self, win_chunks, **_kw):
            return [
                np.vstack([np.array([1.0 if "notice" in c else 0.0, 0.0 if "notice" in c else 1.0, 0.0, 0.0], dtype=np.float32) for c in grp])
                for grp in win_chunks
            ]

        def close(self) -> None:
            pass

    import fast_pplx.engine as pplx_eng_mod
    from fast_decision_models.genrm import GenRMBestOfKResult
    import fast_decision_models.genrm as genrm_mod

    monkeypatch.setattr(pplx_eng_mod, "FastPplx", _FakePplx)

    class _FakeGenRM:
        def __init__(self, **_kw: Any) -> None:
            self.closed = False

        def score_yes_no_logprob(self, prompts, **_kw):
            return [0.95 if "written notice" in p else 0.10 for p in prompts]

        def score_ragtruth_faithfulness(self, items, **_kw):
            return [0.9 if it.get("is_faithful") else 0.1 for it in items]

        def score_choice_logprob(self, prompts, option_labels, **_kw):
            k = len(option_labels)
            return [[1.0 if i == 0 else 0.0 for i in range(k)] for _ in prompts]

        def score_best_of_k(self, items, **_kw):
            return [
                GenRMBestOfKResult(best_idx=int(it["gold_idx"]), probs=(0.9, 0.05, 0.03, 0.02), margin_top1_top2=0.85, pairwise_refined=False)
                for it in items
            ]

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(genrm_mod, "GenRMScorer", _FakeGenRM)

    extra1 = out._parse_extra_flags(["--sub-chunk-chars", "48", "--cat1-reranker", "genrm", "--cat1-margin-tau", "1.0"])
    lock1 = {"datasets": {"nanobeir_en": {"tier1_subsets": ["scifact"], "tier2_subsets": ["scifact"]}}}
    recs1 = out._run_cat1_worker(
        "fast-pplx",
        tier="tier1",
        config_label="pplx_ms",
        extra=extra1,
        lock=lock1,
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=1,
        smoke=False,
        home=tmp_path,
        host_mem_gb=24.0,
    )
    assert recs1[0]["sub_benchmarks"]["legalbench_rag_subchunk_maxsim"]["span_ndcg@10"] == 1.0
    assert recs1[0]["sub_benchmarks"]["legalbench_rag_maxsim_genrm"]["span_ndcg@10"] == 1.0

    # Part B: Cat-2 --backend genrm
    monkeypatch.setattr(out, "load_ragtruth", lambda **_kw: [{"id": "r0", "context": "ctx", "query": "q", "output": "o", "is_faithful": True}, {"id": "r1", "context": "ctx2", "query": "q2", "output": "o2", "is_faithful": False}])
    monkeypatch.setattr(out, "load_clinc_oos", lambda **_kw: {"items": [{"text": "my account is locked", "domain": "banking", "intent_name": "account_blocked", "is_oos": False}]})
    monkeypatch.setattr(out, "load_reward_bench_2", lambda **_kw: [{"prompt": "p", "candidates": ["a", "b", "c", "d"], "gold_idx": 0, "subset": "Precise IF"}])
    extra2 = out._parse_extra_flags(["--backend", "genrm"])
    rec2 = out._run_cat2_single_backend(
        "genrm",
        tier="tier1",
        config_label="genrm_test",
        extra=extra2,
        lock={},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=2,
        smoke=False,
        home=tmp_path,
        host_mem_gb=24.0,
    )
    assert rec2["diagnostics"]["backend"] == "genrm"
    assert rec2["diagnostics"]["ragtruth_auroc"] == 1.0
    assert rec2["diagnostics"]["clinc150_151_acc"] == 1.0
    assert rec2["diagnostics"]["rewardbench2_macro_bo4"] is None
    assert "reward_bench_2" not in rec2["sub_benchmarks"]
    grounding = rec2["sub_benchmarks"]["ragtruth_noul"]
    assert grounding["decision_policy"] == "legacy_probability_control"
    assert grounding["n_items"] == 2 and "coverage" not in grounding










def test_genrm_best_of_k_order_averaging_maps_shifts_back_cpu() -> None:
    import sys
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_outcomes as bo  # type: ignore[import-not-found]

    class _BiasedGenRM:
        """Scores the true best candidate 0.4 wherever it sits, plus a 0.35 bonus for whatever sits at option A."""

        def score_best_of_k(self, items, *, pairwise_margin_tau=None):
            out = []
            for it in items:
                raw = [0.4 if c == "best" else 0.1 for c in it["candidates"]]
                raw[0] += 0.35
                tot = sum(raw)
                out.append(SimpleNamespace(probs=[x / tot for x in raw]))
            return out

    items = [{"prompt": "p", "candidates": ["w1", "w2", "best", "w3"]}]
    one = bo._genrm_best_of_k_order_averaged(_BiasedGenRM(), items, [0])
    two = bo._genrm_best_of_k_order_averaged(_BiasedGenRM(), items, [0, 2])
    assert max(range(4), key=lambda j: one[0][j]) == 0  # one order: the option-A bonus wins
    assert max(range(4), key=lambda j: two[0][j]) == 2  # two orders: the best candidate wins, in original indices
    assert abs(sum(two[0]) - 1.0) < 1e-9


def test_genrm_order_averaging_through_real_score_best_of_k_cpu() -> None:
    import re
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_outcomes as bo  # type: ignore[import-not-found]
    from fast_decision_models.genrm import GenRMScorer

    def logits(prompts, system_prompt, verdict_suffix, option_variants):
        rows = []
        for p in prompts:
            blocks = re.findall(r"\[Option ([A-D])\]\n(.*?)\n\[/Option", p, flags=re.S)
            row = [2.0 if txt == "best" else 0.0 for _, txt in blocks]
            row[0] += 2.5  # position-A bias larger than the quality signal
            rows.append(row)
        return rows

    sc = GenRMScorer(logit_scorer=logits, logit_scorer_returns_logits=True)
    items = [{"prompt": "p", "candidates": ["w1", "w2", "best", "w3"]}]
    one = bo._genrm_best_of_k_order_averaged(sc, items, [0])
    two = bo._genrm_best_of_k_order_averaged(sc, items, [0, 2])
    assert max(range(4), key=lambda j: one[0][j]) == 0
    assert max(range(4), key=lambda j: two[0][j]) == 2


def test_reward_benchmark_reports_raw_picks_and_selective_accuracy_separately(tmp_path, monkeypatch):
    import importlib.util

    from fast_decision_models import reward_model
    from fast_shared.bench import DeviceMemoryGuard, DeviceMemorySnapshot

    bench = _load_script("test_reward_benchmark", "benchmark_outcomes.py")
    items = [
        {"prompt": "Prompt", "candidates": ["one", "two", "three", "four"], "gold_idx": 0, "subset": "Math"}
        for _ in range(2)
    ]
    calls = []
    snapshots = iter((DeviceMemorySnapshot(30, 100, 30), DeviceMemorySnapshot(99, 100, 30)))

    def measure():
        calls.append("measure")
        return next(snapshots)

    class FakeRewardScorer:
        def __init__(self, *, model_dir, local_files_only, cache_dir=None):
            assert model_dir == tmp_path and local_files_only
            calls.append(("cache", cache_dir))

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def _load(self):
            calls.append("load")
            return tmp_path

        def score_best_of_k(self, actual_items):
            assert actual_items == items
            calls.append("score")
            probabilities = (0.8, 0.1, 0.05, 0.05)
            return [SimpleNamespace(probs=probabilities, verdict=verdict) for verdict in (0, "uncertain")]

    monkeypatch.setattr(importlib.util, "find_spec", lambda _package: object())
    monkeypatch.setattr(reward_model, "RewardModelScorer", FakeRewardScorer)
    monkeypatch.setattr(bench, "load_reward_bench_2", lambda **_kwargs: items)
    monkeypatch.setattr(bench, "DeviceMemoryGuard", lambda: DeviceMemoryGuard(measure=measure))
    monkeypatch.setattr(bench, "_mx_sync", lambda: None)
    monkeypatch.setattr(bench, "_memory_4bucket_dict", lambda _probe: {})
    extra = bench._parse_extra_flags(["--backend", "reward-model", "--reward-model-dir", str(tmp_path)])
    result = bench._run_cat2_single_backend(
        "reward-model", tier="tier1", config_label="", extra=extra, lock={}, cache_dir=tmp_path,
        local_files_only=True, max_items=2, smoke=False, home=tmp_path, host_mem_gb=24.0,
    )
    report = result["sub_benchmarks"]["reward_bench_2"]
    assert result["benchmark"] == "RewardBench2"
    assert report["macro_best_of_4_acc"] == 1.0
    assert report["coverage"] == 0.5
    assert report["accuracy_on_answered"] == 1.0
    assert report["answered"] == result["n_valid"] == 1 and report["n_items"] == 2
    assert "load_sec" in result["diagnostics"] and report["setup_refused"] == 0
    assert result["diagnostics"]["device_guard_tripped"]
    assert calls == [("cache", tmp_path), "load", "measure", "score", "measure"]


@pytest.mark.parametrize("backend", ["laya-ane", "laya-hetero", "kev-0.8b"])
def test_small_decision_benchmarks_only_run_retained_roles(backend, tmp_path, monkeypatch):
    from fast_decision_models import kev_mlx, laya_ane, laya_hetero, paths

    benchmark = _load_script("test_small_decision_roles", "benchmark_outcomes.py")

    def unexpected(*_args, **_kwargs):
        raise AssertionError("Unexpected groundedness or preference dataset load")

    monkeypatch.setattr(benchmark, "load_ragtruth", unexpected)
    monkeypatch.setattr(benchmark, "load_reward_bench_2", unexpected)
    items = [{"text": "My account is locked", "domain": "banking", "intent_name": "account_blocked", "is_oos": False}]
    monkeypatch.setattr(benchmark, "load_clinc_oos", (lambda **_kwargs: {"items": items}) if backend == "laya-ane" else unexpected)
    monkeypatch.setattr(paths, "ensure_laya_dylib", lambda: tmp_path / "runner.dylib")
    monkeypatch.setattr(benchmark, "_mx_sync", lambda: None)
    monkeypatch.setattr(benchmark, "_mx_reset_peak", lambda: None)
    monkeypatch.setattr(benchmark, "_memory_4bucket_dict", lambda _probe: {})

    class Scorer:
        quant_mode = "w8"

        def __init__(self, *_args, **_kwargs):
            pass

        def encode_item(self, _state, qdef, **_kwargs):
            return {"ids": [1, 2], "qdef": qdef}

        def score_choice_batch(self, encodings):
            return [choice_probabilities(row["qdef"]["criteria"]) for row in encodings]

        def score_noul_batch(self, encodings):
            assert backend == "laya-hetero"
            return [0.5] * len(encodings)

        def score_multi_states_noul(self, pairs, **_kwargs):
            assert backend == "kev-0.8b"
            assert len(pairs) == 1 and len(pairs[0][0]) > 1000
            return [[0.5] * len(pairs[0][1])]

        def close(self):
            pass

    def choice_probabilities(criteria):
        return [1.0 / len(criteria)] * len(criteria)

    monkeypatch.setattr(laya_ane, "LayaAneBackend", Scorer)
    monkeypatch.setattr(laya_hetero, "LayaHeteroEngine", Scorer)
    monkeypatch.setattr(kev_mlx, "Kev08bMlxBackend", Scorer)
    flags = benchmark._parse_extra_flags(["--backend", backend, "--clinc-routing", "two_stage"])
    report = benchmark._run_cat2_single_backend(
        backend, tier="tier1", config_label="", extra=flags, lock={}, cache_dir=tmp_path,
        local_files_only=True, max_items=2, smoke=False, home=tmp_path, host_mem_gb=24.0,
    )
    if backend == "laya-ane":
        assert report["benchmark"] == "CLINC150"
        assert set(report["sub_benchmarks"]) == {"clinc150_2stage"}
    else:
        assert report["diagnostics"]["throughput_only"] is True
        assert report["diagnostics"]["n_questions"] == 2
        assert not report["sub_benchmarks"]


def test_in_domain_decision_runner_splits_sources_and_scores_only_human_rows(monkeypatch, capsys):
    app = _load_script("decision_h1_run", "evaluate_decision_rows.py")
    fixtures = _REPO_ROOT / "tests" / "fixtures"
    path = fixtures / "decision_h1_rows.jsonl"
    labels_path = fixtures / "decision_h1_labels.json"
    score_path = fixtures / "decision_h1_scores.jsonl"
    labels = app._labels(labels_path)
    split, inferred = app.load_split(path, labels)
    assert inferred == {"guess-inferred"}
    assert {row["source_id"] for row in split["fit"]}.isdisjoint({row["source_id"] for row in split["test"]})
    monkeypatch.setenv(app.ROWS_ENV, str(path))
    assert app.main(["--labels", str(labels_path), "--scores", str(score_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["inferred_rows_excluded"] == 1
    assert [(report["split"][part]["documents"], report["split"][part]["rows"]) for part in ("fit", "test")] == [(2, 10), (2, 10)]
    assert {name: item["held_out"]["n"] for name, item in report["evaluation"].items()} == {
        "groundedness": 4, "preference": 2, "routing": 4,
    }
    assert report["evaluation"]["routing"]["held_out"]["coverage"] == 1.0
    assert report["evaluation"]["routing"]["held_out"]["accuracy_on_answered"] == 1.0


def test_in_domain_binary_fit_includes_tied_cutoff_scores(monkeypatch):
    runner = _load_script("test_in_domain_boundary_fit", "evaluate_decision_rows.py")
    monkeypatch.setattr(runner, "fit_score_threshold", lambda *_args, **_kwargs: 0.0)
    probabilities = [0.1, 0.25, 0.75, 0.9]
    fit = [{"id": str(i), "is_faithful": p > 0.5} for i, p in enumerate(probabilities)]
    profile = runner._fit_profile("groundedness", fit, probabilities, [])
    measured = runner._measure(profile, fit, probabilities, [])
    assert measured["answered"] == measured["correct"] == 4


def test_in_domain_skewed_log_odds_symmetry_routing_coverage_and_subset_warning():
    import math

    runner = _load_script("test_in_domain_skewed_lo", "evaluate_decision_rows.py")
    # Skewed threshold at -0.5 log-odds (p ~= 0.3775): -2.0 and +1.0 sit at equal distance (1.50) in log-odds.
    p_lo = 1.0 / (1.0 + math.exp(2.0))
    p_hi = 1.0 / (1.0 + math.exp(-1.0))
    fit = [
        {"id": "a", "source_id": "d1", "task": "groundedness", "subset": "Math", "is_faithful": False},
        {"id": "b", "source_id": "d2", "task": "groundedness", "subset": "QA", "is_faithful": True},
        {"id": "c", "source_id": "d1", "task": "groundedness", "subset": "Math", "is_faithful": True},
        {"id": "d", "source_id": "d2", "task": "groundedness", "subset": "QA", "is_faithful": True},
    ]
    prof = runner._fit_profile("groundedness", fit, [p_lo, p_hi, 0.3775, 0.3775], [])
    assert prof.decide(runner._to_log_odds(p_lo)).verdict == "no"
    assert prof.decide(runner._to_log_odds(p_hi)).verdict == "yes"

    # Subset breakdown + warning + cluster CI on held-out measurement.
    bad_test = [
        {"id": "t1", "source_id": "s1", "subset": "Precise IF", "is_faithful": True},
        {"id": "t2", "source_id": "s2", "subset": "Precise IF", "is_faithful": True},
    ]
    m_sub = runner._measure(prof, bad_test, [p_lo, p_lo], [])
    assert m_sub["coverage_ci95_cluster"] == [1.0, 1.0]
    assert m_sub["by_subset"]["Precise IF"]["low_accuracy_warning"] is True

    # Decoupled routing coverage leaves lead_confidence_margin=0.0.
    r_rows = [
        {"id": f"r{i}", "label": "bill" if i < 2 else "none"}
        for i in range(4)
    ]
    r_scores = [
        {"bill": 0.90, "ship": 0.85},
        {"bill": 0.88, "ship": 0.83},
        {"bill": 0.40, "ship": 0.35},
        {"bill": 0.38, "ship": 0.30},
    ]
    r_prof = runner._fit_profile("routing", r_rows, r_scores, ["bill", "ship"], routing_coverage=1.0)
    assert r_prof.lead_confidence_margin == 0.0
    assert runner._measure(r_prof, r_rows, r_scores, ["bill", "ship"])["answered"] == 4


def test_calibration_analyze_c1_slice_cpu():
    import fast_decision_models as fdm
    from fast_decision_models.calibration import analyze_c1_slice, exact_mcnemar_p, wilson_ci95

    assert fdm.analyze_c1_slice is analyze_c1_slice
    assert fdm.exact_mcnemar_p is exact_mcnemar_p
    assert fdm.wilson_ci95 is wilson_ci95

    lo, hi = wilson_ci95(2, 2)
    assert 0.0 < lo < hi <= 1.0
    assert wilson_ci95(0, 0) == (0.0, 1.0)
    assert exact_mcnemar_p(0, 0) == pytest.approx(1.0)
    assert exact_mcnemar_p(1, 0) == pytest.approx(1.0)
    assert exact_mcnemar_p(10, 0) < 0.01

    # Item 0: both untruncated, both right
    # Item 1: both untruncated, sky right / gen wrong
    # Item 2: gen truncated (even though sky right / gen wrong) -> excluded from untruncated_intersection
    sky_rows = {
        "0": {"id": "0", "correct": True, "truncated": False},
        "1": {"id": "1", "correct": True, "truncated": False},
        "2": {"id": "2", "correct": True, "truncated": False},
    }
    gen_rows = {
        "0": {"id": "0", "correct": True, "context_truncated": False},
        "1": {"id": "1", "correct": False, "context_truncated": False},
        "2": {"id": "2", "correct": False, "context_truncated": True},
    }
    rep = analyze_c1_slice(sky_rows, gen_rows)
    assert rep["all_shared"]["n"] == 3 and rep["genrm_truncated"] == 1
    assert rep["untruncated_intersection"]["n"] == 2
    assert rep["untruncated_intersection"]["skywork_only"] == 1
    assert rep["untruncated_intersection"]["exact_mcnemar_p"] == pytest.approx(1.0)
    assert rep["truncated_only"]["n"] == 1 and rep["truncated_only"]["skywork_only"] == 1

    # C1 row records with pick/gold, possibly_cropped, truncated_candidates, and subsets.
    sky_sub = {
        "a": {"id": "a", "subset": "Fact", "gold": 1, "pick": 1, "truncated_candidates": 0},
        "b": {"id": "b", "subset": "Fact", "gold": 0, "pick": 1, "truncated_candidates": 2},
        "c": {"id": "c", "subset": "Safety", "gold": 1, "pick": 1, "truncated_candidates": 0},
    }
    gen_sub = {
        "a": {"id": "a", "subset": "Fact", "gold": 1, "pick": 0, "possibly_cropped": False},
        "b": {"id": "b", "subset": "Fact", "gold": 0, "pick": 0, "possibly_cropped": True},
        "c": {"id": "c", "subset": "Safety", "gold": 1, "pick": 1, "possibly_cropped": True},
    }
    rep2 = analyze_c1_slice(sky_sub, gen_sub)
    assert rep2["all_shared"]["n"] == 3
    assert rep2["skywork_truncated"] == 1 and rep2["genrm_truncated"] == 2
    assert rep2["untruncated_intersection"]["n"] == 1
    assert rep2["untruncated_intersection"]["skywork_only"] == 1
    assert rep2["truncated_only"]["n"] == 2 and rep2["truncated_only"]["genrm_only"] == 1
    assert rep2["all_shared"]["by_subset"]["Fact"]["n"] == 2
    assert rep2["all_shared"]["by_subset"]["Safety"]["n"] == 1
    assert rep2["untruncated_intersection"]["by_subset"]["Fact"]["skywork_acc"] == pytest.approx(1.0)


def test_unified_validation_lock_wrappers_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import fcntl
    import os
    import fast_shared.bench as bench_mod

    def _is_flock_held(path: Path) -> bool:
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

    shared_lock = tmp_path / "shared_gpu_validation.lock"
    shared_real = os.path.realpath(str(shared_lock))
    monkeypatch.setattr(bench_mod, "DEFAULT_GPU_LOCK_PATH", str(shared_lock))
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_PATH", raising=False)

    # 1. bench_qwen4_hw_gate._serialized routes to shared DEFAULT_GPU_LOCK_PATH (never artifacts/qwen4-hardware.lock).
    q4_gate = _load_script("test_w11_q4_gate_lock", "bench_qwen4_hw_gate.py")
    with q4_gate._serialized(tmp_path):
        assert shared_lock.exists()
        assert not (tmp_path / "qwen4-hardware.lock").exists()
        assert _is_flock_held(shared_lock) is True
        assert shared_real in os.environ.get("FAST_SILICON_GPU_LOCK_PATH", "").split(os.pathsep)
        assert os.environ.get("M4_GPU_LOCK_HELD") == "1"
        assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
        with q4_gate._serialized(tmp_path):
            assert _is_flock_held(shared_lock) is True
            assert os.environ.get("M4_GPU_LOCK_HELD") == "1"
    assert _is_flock_held(shared_lock) is False
    assert "M4_GPU_LOCK_HELD" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_HELD" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_PATH" not in os.environ

    # 2. All 4 preserved wrapper names delegate to gpu_validation_lock and support re-entrancy.
    pplx_spec = importlib.util.spec_from_file_location(
        "test_w11_pplx_bench_lock",
        _REPO_ROOT / "packages" / "fast-pplx" / "scripts" / "benchmark.py",
    )
    assert pplx_spec is not None and pplx_spec.loader is not None
    pplx_mod = importlib.util.module_from_spec(pplx_spec)
    sys.modules["test_w11_pplx_bench_lock"] = pplx_mod
    pplx_spec.loader.exec_module(pplx_mod)

    wrappers = [
        (_load_script("test_w11_cap_lock", "benchmark_capabilities.py"), "_hw_lock"),
        (_load_script("test_w11_mono_lock", "benchmark_monorepo.py"), "_hw_lock"),
        (_load_script("test_w11_reapo_lock", "bench_reapo_suites_m5.py"), "_gpu_validation_lock"),
        (pplx_mod, "_hw_lock"),
    ]
    expected_lock = bench_mod.resolve_default_gpu_lock_path()
    for mod, attr in wrappers:
        assert Path(mod._LOCK_PATH).resolve() == expected_lock.resolve()
        monkeypatch.setattr(mod, "_LOCK_PATH", str(shared_lock))
        lock_fn = getattr(mod, attr)
        with lock_fn():
            assert _is_flock_held(shared_lock) is True
            assert shared_real in os.environ.get("FAST_SILICON_GPU_LOCK_PATH", "").split(os.pathsep)
            assert os.environ.get("M4_GPU_LOCK_HELD") == "1"
            assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
            with lock_fn():
                assert _is_flock_held(shared_lock) is True
                assert os.environ.get("M4_GPU_LOCK_HELD") == "1"
        assert _is_flock_held(shared_lock) is False
        assert "M4_GPU_LOCK_HELD" not in os.environ
        assert "FAST_SILICON_GPU_LOCK_HELD" not in os.environ
        assert "FAST_SILICON_GPU_LOCK_PATH" not in os.environ


def test_in_domain_fit_is_independent_of_test_scores_and_input_order(tmp_path):
    app = _load_script("decision_h1_frozen_fit", "evaluate_decision_rows.py")
    fixtures = _REPO_ROOT / "tests" / "fixtures"
    path = fixtures / "decision_h1_rows.jsonl"
    labels = app._labels(fixtures / "decision_h1_labels.json")
    split, inferred = app.load_split(path, labels)
    reversed_rows = tmp_path / "reversed.jsonl"
    reversed_rows.write_text("\n".join(reversed(path.read_text().splitlines())) + "\n")
    assert app.load_split(reversed_rows, labels) == (split, inferred)
    scores = app.load_scores(fixtures / "decision_h1_scores.jsonl", split["fit"] + split["test"], inferred, labels)
    before = app.evaluate(split, scores, labels)
    for row in split["test"]:
        if row["task"] == "groundedness":
            scores[row["id"]] = 1.0 - scores[row["id"]]
    after = app.evaluate(split, scores, labels)
    assert {name: row["fit_rule_sha256"] for name, row in before.items()} == {
        name: row["fit_rule_sha256"] for name, row in after.items()
    }
    assert before["groundedness"]["held_out"] != after["groundedness"]["held_out"]


def test_in_domain_decision_loader_rejects_bad_score_joins_and_missing_source(tmp_path):
    app = _load_script("decision_h1_invalid", "evaluate_decision_rows.py")
    fixtures = _REPO_ROOT / "tests" / "fixtures"
    path = fixtures / "decision_h1_rows.jsonl"
    labels = app._labels(fixtures / "decision_h1_labels.json")
    split, inferred = app.load_split(path, labels)
    scores = tmp_path / "scores.jsonl"
    scores.write_text('{"id":"unknown","p_yes":0.5}\n')
    with pytest.raises(ValueError, match="exactly the human decisions"):
        app.load_scores(scores, split["fit"] + split["test"], inferred, labels)
    no_source = tmp_path / "no-source.jsonl"
    row = json.loads(path.read_text().splitlines()[0])
    del row["source_id"]
    no_source.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="source ID"):
        app.load_split(no_source, labels)


def test_public_baselines_preserves_roofline_bw_warnings_and_working_set_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    import warnings
    from fast_shared.bench import SUSPECT_DCE_OR_CACHE_HIT_CODE

    pub = _load_script("test_pub_roofline_wiring", "public_baselines.py")
    mib = 1024 * 1024

    # 1. Execute _PUBLIC_RUNNER_HELPERS directly to test run_abba_pair and _snapshot_weight_bytes cleanly on CPU.
    ns: dict[str, object] = {}
    exec(compile(pub._PUBLIC_RUNNER_HELPERS, "<_PUBLIC_RUNNER_HELPERS>", "exec"), ns)
    run_abba_pair = ns["run_abba_pair"]
    snapshot_weight_bytes = ns["_snapshot_weight_bytes"]
    assert callable(run_abba_pair) and callable(snapshot_weight_bytes)

    snap_dir = tmp_path / "snap"
    snap_dir.mkdir()
    (snap_dir / "model-00001.safetensors").write_bytes(b"\x00" * 1024)
    (snap_dir / "model-00002.safetensors").write_bytes(b"\x00" * 2048)
    (snap_dir / "training_args.bin").write_bytes(b"\x00" * 512)
    assert snapshot_weight_bytes(str(snap_dir)) == 3072
    assert snapshot_weight_bytes(str(tmp_path / "missing")) is None

    # Empty / directory .safetensors entries must be ignored so fallback .npz weights are measured.
    fallback_snap = tmp_path / "fallback_snap"
    fallback_snap.mkdir()
    (fallback_snap / "dir.safetensors").mkdir()
    (fallback_snap / "empty.safetensors").write_bytes(b"")
    (fallback_snap / "weights.npz").write_bytes(b"\x00" * 2048)
    assert snapshot_weight_bytes(str(fallback_snap)) == 2048

    # 2. MLX ABBA path (mocked mlx.core, 0 GPU) preserves roofline_bw_warnings & existing keys from interleaved_abba.
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.synchronize = lambda: None  # type: ignore[attr-defined]
    fake_mx.reset_peak_memory = lambda: None  # type: ignore[attr-defined]
    fake_mx.get_peak_memory = lambda: 0  # type: ignore[attr-defined]
    fake_mx.get_cache_memory = lambda: 0  # type: ignore[attr-defined]
    fake_mx.clear_cache = lambda: None  # type: ignore[attr-defined]
    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    with pytest.warns(RuntimeWarning, match=SUSPECT_DCE_OR_CACHE_HIT_CODE):
        res_bad = run_abba_pair(
            lambda: {"gb_s": 210.0},
            lambda: {"gb_s": 623.14},
            rounds=2,
            use_mlx_abba=True,
            working_set_bytes=53 * mib,
            host_peak_dram_gb_s=273.0,
            l2_slc_bytes=24 * mib,
        )
    for req_key in ("order", "a_median_s", "b_median_s", "a_runs", "b_runs", "a_drift", "b_drift", "roofline_bw_warnings"):
        assert req_key in res_bad
    assert len(res_bad["roofline_bw_warnings"]) == 1
    w0 = res_bad["roofline_bw_warnings"][0]
    assert w0["code"] == SUSPECT_DCE_OR_CACHE_HIT_CODE
    assert w0["label"] == "B.gb_s"
    assert w0["working_set_bytes"] == 53 * mib
    assert "env_telemetry" in res_bad
    assert "host_peak_dram_gb_s" in res_bad["env_telemetry"]
    assert "l2_slc_bytes" in res_bad["env_telemetry"]

    with warnings.catch_warnings(record=True) as caught_clean:
        warnings.simplefilter("always")
        res_ok = run_abba_pair(
            lambda: {"gb_s": 210.0},
            lambda: {"gb_s": 240.0},
            rounds=2,
            use_mlx_abba=True,
            working_set_bytes=53 * mib,
            host_peak_dram_gb_s=273.0,
            l2_slc_bytes=24 * mib,
        )
    assert res_ok["roofline_bw_warnings"] == []
    assert [w for w in caught_clean if issubclass(w.category, RuntimeWarning)] == []

    # 3. Non-MLX fallback ABBA path also preserves roofline_bw_warnings for out-of-cache suspect BW and stays silent in-cache.
    fb_bad = run_abba_pair(
        lambda: {"gb_s": 210.0},
        lambda: {"gb_s": 623.14},
        rounds=2,
        use_mlx_abba=False,
        working_set_bytes=53 * mib,
        host_peak_dram_gb_s=273.0,
        l2_slc_bytes=24 * mib,
    )
    assert len(fb_bad["roofline_bw_warnings"]) == 1
    assert fb_bad["roofline_bw_warnings"][0]["code"] == SUSPECT_DCE_OR_CACHE_HIT_CODE
    assert fb_bad["roofline_bw_warnings"][0]["label"] == "B.gb_s"

    fb_in_cache = run_abba_pair(
        lambda: {"gb_s": 950.0},
        lambda: {"gb_s": 1100.0},
        rounds=2,
        use_mlx_abba=False,
        working_set_bytes=8 * mib,
        host_peak_dram_gb_s=273.0,
        l2_slc_bytes=24 * mib,
    )
    assert fb_in_cache["roofline_bw_warnings"] == []

    # 4. End-to-end _PUBLIC_RUNNER_SNIPPET subprocess with mocked mlx_embeddings emits working_set_bytes & roofline_bw_warnings.
    hf_home = tmp_path / "hf_home"
    model_snap = hf_home / "hub" / "models--mlx-community--bge-small-en-v1.5-8bit" / "snapshots" / "rev1"
    model_snap.mkdir(parents=True)
    (model_snap / "model.safetensors").write_bytes(b"\x00" * 4096)
    fake_site = tmp_path / "fake_site"
    (fake_site / "mlx").mkdir(parents=True)
    (fake_site / "mlx" / "__init__.py").write_text("from . import core\n", encoding="utf-8")
    (fake_site / "mlx" / "core.py").write_text(
        "def synchronize(): pass\n"
        "def reset_peak_memory(): pass\n"
        "def get_peak_memory(): return 0\n"
        "def get_cache_memory(): return 0\n"
        "def clear_cache(): pass\n"
        "def eval(*_a, **_kw): pass\n",
        encoding="utf-8",
    )
    (fake_site / "mlx_embeddings").mkdir(parents=True)
    (fake_site / "mlx_embeddings" / "__init__.py").write_text("from . import utils\n", encoding="utf-8")
    (fake_site / "mlx_embeddings" / "utils.py").write_text(
        "class _Out:\n"
        "    text_embeds = None\n"
        "def load(_snap): return object(), object()\n"
        "def generate(_m, _t, _txts, max_length=512): return _Out()\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_HOME", str(hf_home))
    prev_pp = monkeypatch.setenv
    import os as _os
    old_pp = _os.environ.get("PYTHONPATH", "")
    prev_pp("PYTHONPATH", f"{fake_site}:{old_pp}" if old_pp else str(fake_site))
    out_res = pub.run_public_baseline(
        pkg_name="fast-bge-small",
        resolved_home=tmp_path,
        public_python=sys.executable,
        timeout_sec=30,
        wired_limit=False,
        cooldown_sec=0.0,
    )
    assert out_res["status"] == "ok", out_res
    assert out_res["runtime"] == "mlx-embeddings"
    assert out_res["working_set_bytes"] == 4096
    assert out_res["roofline_bw_warnings"] == []


def test_ab_bench_harness_reexports_roofline_bw_sanity_mlx_free_cpu() -> None:
    import os
    import subprocess

    harness_path = (
        _REPO_ROOT / "packages" / "fast-shared" / "skills" / "apple-silicon-ml-optimizer" / "scripts" / "ab_bench_harness.py"
    )
    assert harness_path.is_file()

    code = (
        "import importlib.util, sys\n"
        "sys.modules['mlx'] = None\n"
        "sys.modules['mlx.core'] = None\n"
        f"spec = importlib.util.spec_from_file_location('ab_harness_test', {str(harness_path)!r})\n"
        "assert spec is not None and spec.loader is not None\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "expected = (\n"
        "    'check_roofline_bw_sanity',\n"
        "    'resolve_host_dram_roofline',\n"
        "    'DEFAULT_ROOFLINE_BW_SANITY_MULTIPLIER',\n"
        "    'SUSPECT_DCE_OR_CACHE_HIT_CODE',\n"
        ")\n"
        "for sym in expected:\n"
        "    assert hasattr(mod, sym), f'missing attribute {sym}'\n"
        "    assert sym in mod.__all__, f'missing __all__ export {sym}'\n"
        "assert mod.DEFAULT_ROOFLINE_BW_SANITY_MULTIPLIER == 1.05\n"
        "assert mod.SUSPECT_DCE_OR_CACHE_HIT_CODE == 'SUSPECT_DCE_OR_CACHE_HIT'\n"
        "mib = 1024 * 1024\n"
        "assert mod.resolve_host_dram_roofline({'brand': 'Apple M4 Pro'}) == (273.0, 24 * mib)\n"
        "chk = mod.check_roofline_bw_sanity(623.14, 53 * mib, host_peak_dram_gb_s=273.0, l2_slc_bytes=24 * mib)\n"
        "assert chk['suspect'] is True and chk['code'] == mod.SUSPECT_DCE_OR_CACHE_HIT_CODE\n"
        "assert sys.modules.get('mlx') is None and sys.modules.get('mlx.core') is None\n"
    )
    # Test BOTH with worktree PYTHONPATH and with an empty PYTHONPATH (exercising the ImportError fallback path).
    for clear_pp in (False, True):
        env = dict(os.environ)
        if clear_pp:
            env.pop("PYTHONPATH", None)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"clear_pp={clear_pp} stderr={proc.stderr} stdout={proc.stdout}"


def test_benchmark_outcomes_best_case_flag_defaults_and_overrides_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # P2 #10: Hermetic, MLX/Metal-free test across macOS & Linux CI hosts
    monkeypatch.delenv("FAST_QWEN4_GDN_STATE_MODE", raising=False)
    fake_gdn_mod = SimpleNamespace(
        resolve_gdn_state_mode=lambda mode, *, batch_size=1, host_gb=None, env_var="": (
            "int8_ef4"
            if (batch_size >= 8 or (host_gb is not None and float(host_gb) <= 28.0 and batch_size >= 4))
            else "fp32"
        )
    )
    monkeypatch.setitem(sys.modules, "fast_shared.gdn_kernels", fake_gdn_mod)

    out = _load_script("test_outcomes_best_case_flags", "benchmark_outcomes.py")

    # 1. Default extra flags: no stale pinned BF16 KV / fp32_router=False / RRF / mtp=off
    dflt = out._parse_extra_flags([])
    assert dflt.kv_i8 is None and dflt.no_kv_i8 is False
    assert out._resolve_gemma4_kv_i8(dflt) == "auto"
    assert dflt.fp32_router is None
    assert dflt.kv_mode is None
    assert dflt.mtp == "auto"
    assert dflt.gdn_state_mode == "auto"
    assert dflt.fusion_mode == "tmm_cc"
    assert dflt.pure_numpy_retrieval is False

    # Explicit overrides for Gemma-4 kv_i8
    assert out._resolve_gemma4_kv_i8(out._parse_extra_flags(["--kv-i8"])) is True
    assert out._resolve_gemma4_kv_i8(out._parse_extra_flags(["--no-kv-i8"])) is False
    assert out._resolve_gemma4_kv_i8(out._parse_extra_flags(["--kv-i8", "--no-kv-i8"])) is False

    # Explicit overrides for Qwen-4 router / kv_mode / mtp / gdn_state_mode / fusion_mode
    ov = out._parse_extra_flags(
        [
            "--fp32-router",
            "--kv-mode",
            "q8",
            "--mtp",
            "off",
            "--gdn-state-mode",
            "int8_ef4",
            "--fusion-mode",
            "rrf",
            "--pure-numpy-retrieval",
        ]
    )
    assert ov.fp32_router is True
    assert ov.kv_mode == "q8"
    assert ov.mtp == "off"
    assert ov.gdn_state_mode == "int8_ef4"
    assert ov.fusion_mode == "rrf"
    assert ov.pure_numpy_retrieval is True
    assert out._parse_extra_flags(["--no-fp32-router"]).fp32_router is False

    # 2. _build_qwen4_engine_kwargs: legacy engine (gdn_state_mode="fp32", no kv_mode param)
    class _LegacyQwen4Engine:
        def __init__(
            self,
            *,
            home: Any = None,
            model_dir: Any = None,
            vocab_profile: str = "full",
            ple_mmap: str = "auto",
            ple_path: Any = None,
            mtp: str = "auto",
            gdn_state_mode: str = "fp32",
            fp32_router: bool = True,
            cold_expert_offload: Any = "auto",
            local_files_only: bool = True,
            warmup: bool = True,
        ) -> None:
            pass

    kw_b1, eff_gdn_b1 = out._build_qwen4_engine_kwargs(
        dflt,
        home=None,
        local_files_only=True,
        batch_sz=1,
        host_mem_gb=48.0,
        engine_cls=_LegacyQwen4Engine,
    )
    assert "fp32_router" not in kw_b1  # preserves the engine routing default
    assert "kv_mode" not in kw_b1
    assert kw_b1["load_mtp"] == "auto"
    assert kw_b1["gdn_state_mode"] == "fp32" and eff_gdn_b1 == "fp32"

    kw_b8, eff_gdn_b8 = out._build_qwen4_engine_kwargs(
        dflt,
        home=None,
        local_files_only=True,
        batch_sz=8,
        host_mem_gb=24.0,
        engine_cls=_LegacyQwen4Engine,
    )
    assert kw_b8["gdn_state_mode"] == "int8_ef4" and eff_gdn_b8 == "int8_ef4"

    kw_ov_legacy, _ = out._build_qwen4_engine_kwargs(
        ov,
        home=None,
        local_files_only=True,
        batch_sz=1,
        host_mem_gb=48.0,
        engine_cls=_LegacyQwen4Engine,
    )
    assert kw_ov_legacy["fp32_router"] is True
    assert "kv_mode" not in kw_ov_legacy  # legacy __init__ does not accept kv_mode
    assert kw_ov_legacy["load_mtp"] is False
    assert kw_ov_legacy["gdn_state_mode"] == "int8_ef4"

    kw_no_r, _ = out._build_qwen4_engine_kwargs(
        out._parse_extra_flags(["--no-fp32-router"]),
        home=None,
        local_files_only=True,
        batch_sz=1,
        host_mem_gb=48.0,
        engine_cls=_LegacyQwen4Engine,
    )
    assert kw_no_r["fp32_router"] is False

    # 3. _build_qwen4_engine_kwargs: upgraded engine accepting gdn_state_mode="auto" + kv_mode
    class _UpgradedQwen4Engine:
        def __init__(
            self,
            *,
            home: Any = None,
            model_dir: Any = None,
            vocab_profile: str = "full",
            ple_mmap: str = "auto",
            ple_path: Any = None,
            mtp: str = "auto",
            gdn_state_mode: str = "auto",
            fp32_router: bool = True,
            kv_mode: str = "auto",
            cold_expert_offload: Any = "auto",
            local_files_only: bool = True,
            warmup: bool = True,
        ) -> None:
            pass

    kw_up_dflt, eff_up = out._build_qwen4_engine_kwargs(
        dflt,
        home=None,
        local_files_only=True,
        batch_sz=1,
        host_mem_gb=48.0,
        engine_cls=_UpgradedQwen4Engine,
    )
    assert "fp32_router" not in kw_up_dflt
    assert "kv_mode" not in kw_up_dflt  # lets engine's own default take effect
    assert kw_up_dflt["gdn_state_mode"] == "auto" and eff_up == "auto"

    kw_up_ov, _ = out._build_qwen4_engine_kwargs(
        ov,
        home=None,
        local_files_only=True,
        batch_sz=1,
        host_mem_gb=48.0,
        engine_cls=_UpgradedQwen4Engine,
    )
    assert kw_up_ov["kv_mode"] == "q8"
    assert kw_up_ov["fp32_router"] is True

    # 4. Cat-1 LegalBench defaults + P2 #9 batched fast-qwen4 non-speculative warmup & post-eval MTP refresh
    src = Path(out.__file__).read_text(encoding="utf-8")
    assert 'eff_fusion_mode = str(getattr(extra, "fusion_mode", "tmm_cc") or "tmm_cc")' in src
    assert 'use_neon_ret = not bool(getattr(extra, "pure_numpy_retrieval", False))' in src
    assert 'speculative_override=(False if (pkg_name == "fast-qwen4" and batch_sz > 1) else None)' in src
    assert 'model_settings["effective_mtp_loaded"] = getattr(getattr(eng, "model", None), "mtp", None) is not None' in src


def test_qwen4_hw_gate_evaluate_gate_paired_ratio_and_parity_cpu() -> None:
    """fs-7mci: evaluate_gate uses cosine+agreement parity and paired speed ratios."""
    q4_gate = _load_script("test_fs_7mci_q4_gate_eval", "bench_qwen4_hw_gate.py")

    base_receipt = {
        "chip": "Apple M4 Pro",
        "chat": {
            "chat_low": {"reasoning": True, "content": True, "finish_reason": "stop"},
            "chat_off": {"reasoning": False, "content": True, "finish_reason": "stop"},
        },
        "pipelined": {"prose": True},
        "parity": {
            "prose": {
                "token_agreement": 0.9995,
                "min_logit_cosine": 0.99995,
                "sha_fast": "aaa",
                "sha_reference": "bbb",
                "exact_sha_match": False,
            },
            "json": {
                "token_agreement": 1.0,
                "min_logit_cosine": 0.99999,
                "sha_fast": "ccc",
                "sha_reference": "ccc",
                "exact_sha_match": True,
            },
        },
        "trials": [
            {
                "engine": "fast",
                "fast_b1": True,
                "prefill_tokens": 5000,
                "decode_tok_s": 44.5,
                "prefill_tok_s": 610.0,
                "steady_gib": {"mlx_active": 18.2},
                "prefill_peak_gib": {"phys_footprint": 21.4},
            }
        ],
        "pairs": [{"pair": 1, "decode_ratio": 1.14, "prefill_ratio": 1.06}],
    }
    acc = q4_gate.evaluate_gate(base_receipt)
    assert acc == {"self_checks": True, "parity": True, "memory": True, "speed": True}

    # Fails parity when token_agreement or min_logit_cosine drops below threshold
    bad_parity = dict(base_receipt, parity={"prose": {"token_agreement": 0.98, "min_logit_cosine": 0.99999}})
    assert q4_gate.evaluate_gate(bad_parity)["parity"] is False

    # Fails paired speed when decode_ratio < 1.09 even if absolute tok/s is high
    bad_ratio = dict(
        base_receipt,
        trials=[dict(base_receipt["trials"][0], decode_tok_s=55.0, prefill_tok_s=700.0)],
        pairs=[{"pair": 1, "decode_ratio": 1.04, "prefill_ratio": 1.05}],
    )
    assert q4_gate.evaluate_gate(bad_ratio)["speed"] is False

    # Standalone (no pairs) uses BW-aware chip decode floor + >= 620 prefill floor
    standalone_m5 = dict(
        base_receipt,
        chip="Apple M5",
        trials=[dict(base_receipt["trials"][0], decode_tok_s=28.0, prefill_tok_s=650.0)],
        pairs=[],
    )
    assert q4_gate.evaluate_gate(standalone_m5)["speed"] is True
    standalone_pro_slow = dict(
        base_receipt,
        chip="Apple M4 Pro",
        trials=[dict(base_receipt["trials"][0], decode_tok_s=35.0, prefill_tok_s=650.0)],
        pairs=[],
    )
    assert q4_gate.evaluate_gate(standalone_pro_slow)["speed"] is False


def test_codec_flags_forward_only_to_supported_qwen4_engine(tmp_path):
    out = _load_script("test_codec_flags", "benchmark_outcomes.py")

    class Engine:
        def __init__(self, **kwargs):
            pass

    for name in ("e8", "l5", "xort"):
        extra = out._parse_extra_flags([f"--{name}-dir", str(tmp_path)])
        kw, _ = out._build_qwen4_engine_kwargs(extra, home=tmp_path, local_files_only=True,
                                                batch_sz=1, host_mem_gb=48, engine_cls=Engine)
        assert kw[f"{name}_dir"] == tmp_path
        for package in ("fast-qwen3", "fast-gemma4"):
            if name == "l5":
                out._check_codec_package(package, extra)
            else:
                with pytest.raises(ValueError, match="unsupported"):
                    out._check_codec_package(package, extra)
        with pytest.raises(FileNotFoundError, match="Missing"):
            out._build_qwen4_engine_kwargs(
                out._parse_extra_flags([f"--{name}-dir", str(tmp_path / "absent")]),
                home=tmp_path, local_files_only=True, batch_sz=1, host_mem_gb=48, engine_cls=Engine,
            )


def test_strict_arm_options_reject_ambiguity():
    out = _load_script("test_qualified_arms", "benchmark_outcomes.py")
    shared = "--batch-size 1 --fp32-router"
    for arms in (
        [("a", "")], [("a", ""), ("b", ""), ("c", "")], [("a", ""), ("a", "")],
        [("a", ""), ("b", "--not-a-flag")], [("a", ""), ("b", "--no-fp32-router")],
        [("a", ""), ("b", "--batch-size=4")], [("a", ""), ("b", "--mtp off --mtp on")],
    ):
        with pytest.raises(ValueError):
            out._paired_flags(shared, arms, [])
    assert out._paired_flags(shared, [("a", ""), ("b", "--batch-size=4")], ["batch-size"]) == {
        "a": shared, "b": "--batch-size=4 --fp32-router",
    }


@pytest.fixture()
def strict_runners(tmp_path, monkeypatch):
    """Capture the real coordinator argv. Fake only the process boundary, lock and host."""
    from contextlib import contextmanager
    import shlex

    out = _load_script("benchmark_outcomes", "benchmark_outcomes.py")
    hard = _load_script("test_qualification_hardest", "benchmark_hardest.py")
    strict = out.strict
    monkeypatch.setattr(strict, "host_metadata", lambda: dict(capacity_bytes=24_000_000_000, mem_gb=24, brand="test"))
    monkeypatch.setattr(strict.pressure, "sample", lambda: dict(used_bytes=0, pageouts=0, swapouts=0))
    config = strict.config_hash(out._parse_extra_flags(["--model-dir", "model root", "--kv-mode", "bf16", "--indexer-mode", "bf16", "--batch-size", "1"]))
    workload = strict.workload_hash(
        SimpleNamespace(tier="tier1", slice="medium-2m", max_items=None),
        out.load_lockfile(None)[1], out._resolve_gauntlet_slice("medium-2m")[2],
    )
    suite = {"package": "fast-qwen4", "suite_id": "cat4", "item_ids": ["case1", "case2"],
             "source_ids": ["source1", "source2"], "backend": "mlx", "guidance": "on"}
    manifest = {
        "version": 1, "workload_hash": workload, "capacity_bytes": 24_000_000_000,
        "limit_bytes": 19_200_000_000, "arms": {"base": config, "test": config},
        "repeats": 2, "baseline": "base",
        "suites": [{**suite, "slice_hash": strict.fingerprint([suite["item_ids"], suite["source_ids"]]),
                    "min_score": 1, "max_loss": 0}],
    }
    frozen, report = tmp_path / "frozen.json", tmp_path / "report.json"
    state = SimpleNamespace(manifest=manifest, report=report, calls=[], variant="", swap=0, candidate_batch=1)

    @contextmanager
    def lock(*args, **kw):
        telemetry = {}
        yield telemetry
        telemetry.update(swap_delta_mib=state.swap, finalized=True)

    def worker(cmd, **kwargs):
        launch = json.loads(report.read_text())["launches"][-1]
        args = out.build_parser().parse_args(cmd[2:])
        assert args.qualify and launch["config_label"] == args.worker_label
        assert launch["expected"][0]["suite_id"] == "cat4"
        assert "returncode" not in launch
        extra = out._parse_extra_flags(shlex.split(args.worker_extra_flags), qualify=True)
        assert extra.model_dir == "model root"
        assert extra.batch_size == (state.candidate_batch if args.worker_label == "test" else 1)
        state.calls.append(args.worker_label)
        row = {"diagnostics": {**suite, "arm_label": args.worker_label}, "package": args.worker_package,
               "config_label": args.worker_label + "_llg_on", "status": "ok", "gate_verdict": "PASS",
               "n_items": 2, "per_item_effective_scores": [1, 1], "objective_score_e2e": 1, "wall_sec": 1,
               "peak_bytes": 17_000_000_000, "swap_delta_mib": 0}
        strict.observe(row, extra, workload)
        if "snapshot_fingerprint" in manifest:
            row.update(strict.model_identity(extra.model_dir))
        result = {"returncode": 0, "status": "ok", "payload": {"records": [row]}, "timed_out": False}
        if state.variant == "load":
            result.update(returncode=1, status="failed", payload=None,
                          stderr_tail="FileNotFoundError: Missing e8_manifest.json")
        elif state.variant == "timeout":
            result.update(returncode=-9, status="timeout", payload=None, timed_out=True)
        elif state.variant in ("skip", "bad_skip"):
            result.update(returncode=3, status="skipped")
            if state.variant == "skip":
                row.update(status="skipped", gate_verdict="SKIP")
        elif state.variant == "late_crash":
            result.update(returncode=1, status="failed")
        elif state.variant == "empty":
            result.update(payload={"records": []})
        elif state.variant == "missing_peak":
            row.pop("peak_bytes")
        return result

    monkeypatch.setattr(out, "run_isolated_json_worker", worker)
    monkeypatch.setattr(out, "_hw_lock", lock)
    monkeypatch.setattr(hard, "_outer_gpu_lock", lock)
    for runner in (out, hard):
        monkeypatch.setattr(runner, "collect_env_telemetry", lambda: {"mem_gb": 24})
        monkeypatch.setattr(runner, "check_system_quiescence", lambda: [])
    flags = ["--qualify", "--qualification-manifest", str(frozen)]

    def live(hardest, *more):
        frozen.write_text(json.dumps(manifest))
        state.calls.clear()
        tool, prefix = (hard, ["--profile", "medium-2m"]) if hardest else (out, ["run", "--slice", "medium-2m"])
        candidate = "test:" if state.candidate_batch == 1 else f"test:--batch-size={state.candidate_batch}"
        return tool.main([*prefix, *flags, "--packages", "fast-qwen4", "--cooldown-sec", "0",
                          "--json-out", str(report), "--extra-args=--model-dir 'model root' --kv-mode bf16 --indexer-mode bf16 --batch-size 1",
                          "--abba-compare", candidate, "base:", *more])

    def replay(path=report):
        frozen.write_text(json.dumps(manifest))
        return [out.main(["compare", str(path), str(path), *flags]),
                hard.main(["--compare-only", str(path), str(path), *flags])]

    state.live, state.replay, state.hard = live, replay, hard
    return state


@pytest.mark.parametrize("hardest", [False, True])
@pytest.mark.parametrize(("variant", "status", "reason"), [
    ("", "PASS", ""), ("load", "FAIL", "load"), ("timeout", "FAIL", "timeout"),
    ("late_crash", "FAIL", "nonzero_exit"), ("bad_skip", "FAIL", "inconsistent_skip"),
    ("skip", "BLOCKED", "required_skip"), ("empty", "FAIL", "worker"),
    ("missing_peak", "UNRESOLVED", "invalid_peak_bytes"),
])
def test_qualification_live_and_replay(strict_runners, hardest, variant, status, reason):
    case = strict_runners
    case.variant = variant
    assert case.live(hardest) == int(bool(variant))
    doc = json.loads(case.report.read_text())
    assert doc["qualification"]["status"] == status
    assert reason in str(doc["qualification"]["reasons"])
    if not variant:
        assert case.calls == ["base", "test", "test", "base"]
        assert [r["repeat"] for r in doc["results"]] == [1, 1, 2, 2]
    if variant in ("late_crash", "bad_skip"):
        assert doc["results"][0]["gate_verdict"] == "PASS"
        assert doc["results"][0]["returncode"] in (1, 3)
    if variant in ("timeout", "load"):
        assert doc["results"][0]["affected_keys"] == doc["launches"][0]["expected"]
    assert case.replay() == [int(bool(variant))] * 2


def test_qualification_replay_coverage_and_legacy_timeout(strict_runners, capsys):
    case = strict_runners
    assert case.live(False) == 0
    original = case.report.read_text()
    for mutate in (
        lambda d: d.update(results=[]), lambda d: d["results"].pop(),
        lambda d: d["results"][0].update(gate_verdict="INFO"),
        lambda d: d["results"][0].pop("per_item_effective_scores"),
        lambda d: d["results"][1]["source_ids"].reverse(),
        lambda d: d["results"][2].update(peak_bytes=22_000_000_000),
        lambda d: d["results"][3].update(objective_score_e2e=0.5, per_item_effective_scores=[0, 1]),
        lambda d: d.update(smoke=True), lambda d: d.update(advisory_gates=True),
        lambda d: d["launches"][0].update(config_label="test"),
        lambda d: d["lock_telemetry"].update(swap_delta_mib=0.01),
    ):
        changed = json.loads(original)
        mutate(changed)
        case.report.write_text(json.dumps(changed))
        assert case.replay() == [1, 1]
    # Sanitized shape of the ignored 48 GB receipt, including a timeout
    # without a suite identity and a failed extra check after successful rows.
    legacy = {"results": [{"package": "fast-qwen4", "category": 4, "benchmark": "qwen4-cat4",
                           "status": "ok", "gate_verdict": "PASS"},
                          {"package": "fast-qwen4", "status": "failed", "error": "timeout after 600s",
                           "gate_verdict": "FAIL"}],
              "extra_suites": [{"name": "qwen4-hw-gate", "returncode": 1, "status": "failed"}]}
    case.report.write_text(json.dumps(legacy))
    capsys.readouterr()
    assert case.replay() == [1, 1]
    output = capsys.readouterr().out
    for reason in ('"status": "FAIL"', "unattributed failure timeout", "qwen4-hw-gate extra process failed"):
        assert output.count(reason) >= 2


@pytest.mark.parametrize(("parity", "status"), [(True, "PASS"), (None, "BLOCKED"), (False, "FAIL"),
                                                 ("missing", "BLOCKED")])
def test_qualification_extra_acceptance(strict_runners, monkeypatch, parity, status):
    case = strict_runners
    case.manifest["required_checks"] = {"qwen4-hw-gate": ["parity"]}
    import hashlib
    monkeypatch.chdir(case.report.parent)
    monkeypatch.setattr(case.hard.strict, "REPO_ROOT", case.report.parent)
    Path("model root").mkdir()
    Path("model root/config.json").write_text("{}")
    digest = case.manifest["checkpoint_config_sha256"] = hashlib.sha256(b"{}").hexdigest()
    case.manifest.update(case.hard.strict.model_identity("model root"))
    acceptance = dict(self_checks=True, memory=True, speed=True)
    if parity != "missing":
        acceptance["parity"] = parity
    receipt = {"acceptance": acceptance, "checkpoint_config_sha256": digest,
               "snapshot_fingerprint": case.manifest["snapshot_fingerprint"],
               "parity": {name: {"token_agreement": 1, "min_logit_cosine": 1}
                          for name in ("prose", "json", "5k_grounded", "low_think_math")},
               "trials": [{"pair": 1, "engine": name, "fast_b1": name == "fast", "prefill_tokens": 5000,
                           "prefill_seconds": 10, "prefill_tok_s": 500, "decode_tokens": count,
                           "decode_seconds": 1, "decode_tok_s": count,
                           "steady_gib": {"mlx_active": 1}, "prefill_peak_gib": {"phys_footprint": 2}}
                          for name, count in (("fast", 44), ("reference", 40))],
               "pairs": [{"pair": 1, "decode_ratio": 1.1, "prefill_ratio": 1}],
               "pipelined": {"pipelined_prose": True, "pipelined_5k_grounded": True},
               "chat": {f"chat_{k}": {"reasoning": k == "low", "content": True, "finish_reason": "stop"}
                        for k in ("low", "off")}}
    fast, reference = receipt["trials"]
    receipt["trials"] = [dict(trial, pair=i) for i in range(1, 5)
                         for trial in ((fast, reference) if i % 2 else (reference, fast))]
    receipt["pairs"] = [dict(receipt["pairs"][0], pair=i) for i in range(1, 5)]

    def gate(cmd, **kwargs):
        assert cmd[cmd.index("--pairs") + 1] == "4"
        return SimpleNamespace(returncode=0, stdout=json.dumps(receipt), stderr="")

    monkeypatch.setattr(case.hard, "run_extra_process", gate)
    assert case.live(True, "--include-qwen4-gate") == int(status != "PASS")
    assert json.loads(case.report.read_text())["qualification"]["status"] == status
    assert case.replay() == [int(status != "PASS")] * 2
    if status == "PASS":
        original = case.report.read_text()
        for mutate in (
            lambda d: d["pipelined"].pop("pipelined_prose"),
            lambda d: d["pipelined"].update(pipelined_prose="false"),
            lambda d: d["trials"].pop(),
            lambda d: d.update(trials=d["trials"][:-2], pairs=d["pairs"][:-1]),
            lambda d: d["trials"][1].update(decode_seconds=2),
            lambda d: d["pairs"][0].update(decode_ratio=1.5),
        ):
            saved = json.loads(original)
            mutate(saved["extra_suites"][0]["receipt"])
            case.report.write_text(json.dumps(saved))
            assert case.replay() == [1, 1]


@pytest.mark.parametrize("required", [True, False])
def test_qualification_marks_mismatched_mtp_before_launch(strict_runners, required):
    case = strict_runners
    out = sys.modules["benchmark_outcomes"]
    case.candidate_batch = 4
    case.manifest["arms"]["test"] = out.strict.config_hash(
        out._parse_extra_flags(["--model-dir", "model root", "--kv-mode", "bf16", "--indexer-mode", "bf16", "--batch-size", "4"])
    )
    if required:
        case.manifest["suites"].append({**case.manifest["suites"][0], "suite_id": "mtp"})
    else:
        case.manifest["excluded_suites"] = ["mtp"]
    assert case.live(True, "--arm-override", "batch-size",
                     "--include-qwen4-rung2", "--qwen4-rung2-suites", "mtp") == int(required)
    doc = json.loads(case.report.read_text())
    assert doc["non_comparable"] == ["mtp"]
    assert case.calls == ["base", "test", "test", "base"]
    assert doc["qualification"]["status"] == ("BLOCKED" if required else "PASS")
    assert case.replay() == [int(required)] * 2


@pytest.mark.parametrize("hardest", [False, True])
def test_qualification_uses_finalized_swap_and_rejects_smoke(strict_runners, hardest):
    case = strict_runners
    case.swap = 0.25
    assert case.live(hardest) == 1
    assert "positive_lock_swap" in json.loads(case.report.read_text())["qualification"]["reasons"]
    for flag in ("--smoke", "--advisory-gates"):
        assert case.live(hardest, flag) == 1
        assert not case.calls


@pytest.mark.parametrize("hardest", [True, False])
def test_qualification_pressure_stops_and_replay_rejects(strict_runners, monkeypatch, hardest):
    case = strict_runners
    points = iter([0, 0, 1, 1])
    monkeypatch.setattr(case.hard.strict.pressure, "sample",
                        lambda: dict(used_bytes=0, swapouts=next(points), pageouts=0))
    assert case.live(hardest) == 1
    assert case.calls == ["base"]
    assert "paging_activity" in str(json.loads(case.report.read_text())["qualification"]["reasons"])
    assert case.replay() == [1, 1]


def test_qualification_rejects_ignored_flags(strict_runners):
    for flag in ("--backend gpu", "--kv-i8", "--no-kv-i8", "--ane-profile fast"):
        with pytest.raises(ValueError, match="unsupported"):
            strict_runners.hard.strict.check_package_flags("fast-qwen4", flag)


@pytest.mark.parametrize("candidate_slots", [2, 8, 16])
def test_qualification_independent_decisions_and_dispatch_replay(strict_runners, candidate_slots):
    from fast_shared.outcome_eval.qualification import policy_hash, qwen4_policy

    case = strict_runners
    strict = case.hard.strict
    assert case.live(False) == 0
    doc = json.loads(case.report.read_text())
    frozen = doc["qualification_manifest"]
    names = ["liquidai_extraction", "bfcl_v3"]
    policy = qwen4_policy(names, blind=True, speed_tie_fraction=.01, memory_tie_bytes=1000)
    expected = {"layers": 1, "overlays": {}, "backends": ["mlx"], "offload_ratio": 0}
    doc["observed_host"].update(chip="test-chip", machine="arm64", macos_ver="27", mlx_ver="0.32")
    frozen["tool_check"] = "exact-json-arguments-v1"
    frozen.update(request_digests=["a" * 64, "b" * 64], policy=policy, policy_hash=policy_hash(policy), inputs_hash="cases", snapshot_fingerprint="snap",
                  checkpoint_config_sha256="cfg", execution={"base": expected, "test": expected}, host=doc["observed_host"])
    suite = frozen["suites"][0]
    ids = [str(i) for i in range(800)]
    slices = [name for name in names for _ in range(400)]
    suite.update(item_ids=ids, source_ids=ids, slice_ids=slices, min_score=0, max_loss=0.01,
                 slice_hash=strict.fingerprint([ids, ids]))
    for row, launch in zip(doc["results"], doc["launches"], strict=True):
        cfg = row["worker_config"]
        candidate = row["config_label"] == "test"
        slots = candidate_slots if candidate else 1
        cfg.update(batch_size=slots, gdn_state_mode="fp32", fp32_router=True, mtp="off")
        peak = (12 if candidate else 17) * 10**9
        digest = strict.fingerprint(cfg)
        frozen["arms"][row["config_label"]] = digest
        launch.update(config_hash=digest, policy_hash=frozen["policy_hash"])
        launch["expected"][0]["slice_hash"] = suite["slice_hash"]
        row.update(config_hash=digest, slice_hash=suite["slice_hash"], snapshot_fingerprint="snap",
                   checkpoint_config_sha256="cfg", policy_hash=frozen["policy_hash"], n_items=len(ids),
                   item_ids=ids, source_ids=ids, per_item_effective_scores=[1] * len(ids),
                   wall_sec=11 if candidate else 10, peak_bytes=peak, close_lifetime_bytes=peak,
                   memory_4bucket_gb={"peak_combined_with_model_mapped_bytes": peak, "mapped_available": True})
        admission = dict(requested_slots=slots, configured_slots=slots, active_slots=slots,
                         post_governor_slots=slots, kv_mode="bf16", indexer_mode="bf16",
                         gdn_state_mode="fp32", gdn_layers={"0": "fp32"})
        trace = dict(wired_limit_bytes=18_000_000_000, cold_expert_offload_ratio=0, errors=[], fallbacks=[],
                     admissions=[admission], dispatch=[
                         dict(phase=phase, layer=0, backend="mlx", codec="native", projection="switch",
                              calls=1, path="qmm") for phase in ("prefill", "decode")])
        measurements = {"mapped_available": True, "four_bucket_v6": {"peak_combined_with_model_mapped_bytes": peak}}
        phases = dict.fromkeys(("after_load", "after_warmup", "after_workload"), measurements)
        row["diagnostics"].update(slice_ids=slices, installed_overlays={}, tool_check=frozen["tool_check"],
                                  executions=[dict(trace, request_digest=h) for h in frozen["request_digests"]],
                                  memory_phases=phases, fp32_router=True, effective_mtp_loaded=False, device_guard_armed=True,
                                  critical_substitutions=dict.fromkeys(names, 0),
                                  critical_case_ids={name: [] for name in names}, inputs_hash="cases",
                                  case_outputs=ids.copy(), output_hash=strict.fingerprint(ids),
                                  num_mask_fallbacks=0, device_guard_tripped=False)
    report = strict.check(frozen, doc)
    assert report["status"] == "PASS", report["reasons"]
    assert not report["deployment_approved"]
    decisions = {(d["bucket_gb"], d["optimization"]): d["winner"] for d in report["ranking"]["decisions"]}
    assert len(decisions) == 10
    assert decisions[8, "speed"] is None
    assert decisions[16, "speed"] == "test"
    assert decisions[24, "speed"] == "base"
    assert decisions[24, "memory"] == "test"
    from fast_shared.runtime_lessons import shadow_codec_choice

    opts = dict(manifest_hash=strict.fingerprint(frozen), workload_hash=frozen["workload_hash"], policy_hash=frozen["policy_hash"], host=frozen["host"],
                supported_backends=["mlx"], snapshot_fingerprint="snap", available_configs=frozen["arms"].values(),
                live_limit_bytes=32 * 2**30 * 78 // 100)
    for (bucket, optimization), winner in decisions.items():
        preview = shadow_codec_choice(report, bucket_gb=bucket, optimization=optimization, **opts)
        assert preview["selected"] == winner
        assert preview["deployment_approved"] is False
    for change, reason in (
        ({"live_limit_bytes": 64 * 2**30 * 78 // 100}, "memory"),
        ({"live_limit_bytes": 12 * 10**9 - 1}, "live_limit"),
        ({"supported_backends": []}, "unsupported_backend"),
        ({"available_configs": []}, "missing_weights"),
        ({"host": {**opts["host"], "mlx_ver": "older"}}, "incompatible_evidence"),
        ({"profile": "interactive"}, "incompatible_evidence"),
        ({"manifest_hash": strict.fingerprint({**frozen, "inputs_hash": "changed"})}, "incompatible_evidence"),
        ({"loaded_config": "old", "active_requests": 2}, "drain_before_reload"),
    ):
        assert shadow_codec_choice(report, bucket_gb=24, optimization="memory",
                                   **{**opts, **change})["reason"] == reason
    assert shadow_codec_choice({**report, "ranking_hash": "stale"}, bucket_gb=24, optimization="speed",
                               **opts)["reason"] == "invalidate_table"
    case.manifest.update(frozen)
    case.report.write_text(json.dumps(doc))
    assert case.replay() == [0, 0]
    for mutate in (
        lambda d: d.pop("tool_check"),
        lambda d: d["executions"][0].update(request_digest="c" * 64),
        lambda d: d["executions"].reverse(),
        lambda d: d["executions"][0]["dispatch"].pop(),
        lambda d: d["executions"][0]["dispatch"][0].update(codec="e8"),
        lambda d: d["executions"][0]["dispatch"][0].update(backend="cpu"),
        lambda d: d["executions"][0]["admissions"][0].update(active_slots=candidate_slots // 2),
        lambda d: d["executions"][0]["admissions"][0].update(indexer_mode="auto"),
        lambda d: d["executions"][0].update(fallbacks=["BF16"]),
        lambda d: d.update(inputs_hash="other"),
        lambda d: d["case_outputs"].reverse(),
        lambda d: d.update(critical_case_ids={names[0]: ["401"], names[1]: []},
                           critical_substitutions={names[0]: 1, names[1]: 0}),
    ):
        changed = json.loads(json.dumps(doc))
        mutate(changed["results"][1]["diagnostics"])
        case.report.write_text(json.dumps(changed))
        assert case.replay() == [1, 1]

def test_qualification_replay_keeps_disagreements_independent(strict_runners):
    summarize = strict_runners.hard.strict.replay_summary

    def report(winner):
        row = dict(bucket_gb=24, optimization="speed", status="PASS", winner=winner)
        return dict(status="PASS", ranking=dict(decisions=[row]))

    a, b = report("l5"), report("e8")
    result = summarize([a, b])
    assert summarize([b, a]) == result
    assert result["status"] == "UNRESOLVED" and "ranking" not in result
    assert summarize([a, a])["status"] == "PASS"

def test_qualification_uses_exact_capacity_while_legacy_keeps_nominal_limit(monkeypatch):
    from fast_shared import hw_check

    out = _load_script("outcome_peak_units", "benchmark_outcomes.py")
    capacity = 24 * 2**30
    monkeypatch.setattr(hw_check, "host_phys_memory_bytes", lambda **kw: capacity)
    memory = dict(peak_combined_with_model_mapped_bytes=20_000_000_000, peak_combined_with_model_mapped_gb=20)
    args = dict(package="fast-qwen4", category=4, config_label="q", benchmark="test",
                valid_flags=[True], item_scores=[1], wall_sec=1, diagnostics={},
                memory_4bucket_gb=memory, sub_benchmarks={}, host_mem_gb=24)
    assert out._build_record(**args)["gate_verdict"] == "FAIL"
    assert out._build_record(**args, qualify=True)["gate_verdict"] == "PASS"
    memory["peak_combined_with_model_mapped_bytes"] = capacity * 80 // 100 + 1
    assert out._build_record(**args, qualify=True)["gate_verdict"] == "FAIL"
    memory["peak_combined_with_model_mapped_bytes"] -= 1
    assert out._build_record(**args, qualify=True)["gate_verdict"] == "PASS"
    args["diagnostics"]["device_guard_tripped"] = True
    assert out._build_record(**args, qualify=True)["gate_verdict"] == "FAIL"


def test_qualification_replay_requires_explicit_mode(strict_runners, capsys):
    case = strict_runners
    assert case.live(False) == 0
    path = str(case.report)
    out = _load_script("test_codec_replay", "benchmark_outcomes.py")
    capsys.readouterr()
    for runner, mode in [(out, "compare"), (case.hard, "--compare-only")]:
        assert runner.main([mode, path, path]) == 1
        assert "--qualify" in capsys.readouterr().out
        with pytest.raises(SystemExit) as exc:
            runner.main([mode, path, path, "--qualification-manifest", "codec.json"])
        assert exc.value.code == 2
        assert "--qualify" in capsys.readouterr().err


def test_codec_replay_refuses_embedded_workload_plan(strict_runners, capsys):
    case = strict_runners
    assert case.live(False) == 0
    report = json.loads(case.report.read_text())
    report["expected_manifest"] = {"expected": []}
    case.report.write_text(json.dumps(report))
    capsys.readouterr()
    assert case.replay() == [1, 1]
    assert capsys.readouterr().out.count("workload manifest") >= 2


def test_hardest_cannot_skip_embedded_workload_plan(tmp_path, capsys):
    hard = _load_script("test_workload_replay", "benchmark_hardest.py")
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"expected_manifest": {"expected": []}, "results": []}))
    assert hard.main(["--compare-only", str(path), str(path)]) == 1
    assert "benchmark_outcomes compare" in capsys.readouterr().out


def test_dense_canary_governor_is_optional_and_restored():
    canary = _load_script("test_dense_governor", "dense_codec_canary.py")
    admissions = []
    with canary.observe_governor(SimpleNamespace(), admissions):
        assert admissions == []

    def adapt(slots):
        return SimpleNamespace(b_slots=min(2, slots))

    engine = SimpleNamespace(_memory_governor=SimpleNamespace(adapt=adapt))
    with canary.observe_governor(engine, admissions):
        assert engine._memory_governor.adapt(4).b_slots == 2
    assert admissions == [[4, 2]]
    assert engine._memory_governor.adapt is adapt
