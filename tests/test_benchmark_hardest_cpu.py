"""Pure-CPU unit tests for the pinned hardest-gauntlet benchmark system."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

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


def test_pinned_hardest_manifest_integrity_and_nesting() -> None:
    from fast_shared.outcome_eval import (
        GAUNTLET_PROFILES,
        get_profile_datasets,
        load_hardest_manifest,
    )

    manifest, path = load_hardest_manifest()
    assert path.name == "hardest_gauntlet.lock.json"
    assert manifest["schema_version"] == 1
    assert manifest["empirical_receipt_files_mined"] > 0

    for pname in GAUNTLET_PROFILES:
        prof = manifest["profiles"][pname]
        ds = get_profile_datasets(manifest, pname)
        raw = json.dumps(ds, sort_keys=True, separators=(",", ":")).encode("utf-8")
        assert hashlib.sha256(raw).hexdigest() == prof["manifest_sha256"]

    # text-2m must contain ONLY text packages (NO decisions, NO OCR)
    t2m_prof = manifest["profiles"]["text-2m"]
    assert t2m_prof["include_decisions"] is False
    assert t2m_prof["include_ocr"] is False
    assert "fast-decision-models" not in t2m_prof["packages"]
    assert "fast-ocr" not in t2m_prof["packages"]
    for forbidden in ("ragtruth", "clinc_oos", "reward_bench_2", "olmocr_bench", "fintabnet_otsl", "omnidocbench_en", "cord_v2"):
        assert forbidden not in t2m_prof["datasets"]

    # Every text-2m dataset selection must be a strict subset of standard
    std_ds = manifest["profiles"]["standard"]["datasets"]
    t2m_ds = t2m_prof["datasets"]
    for ds_name, t2m_spec in t2m_ds.items():
        assert ds_name in std_ds
        std_spec = std_ds[ds_name]
        if "item_ids" in t2m_spec:
            assert set(t2m_spec["item_ids"]).issubset(set(std_spec["item_ids"]))
            assert len(t2m_spec["item_ids"]) <= len(std_spec["item_ids"])
            assert len(t2m_spec["item_ids"]) > 0
        else:
            assert set(t2m_spec["query_ids"]).issubset(set(std_spec["query_ids"]))
            assert len(t2m_spec["query_ids"]) <= len(std_spec["query_ids"])
            assert len(t2m_spec["query_ids"]) > 0

    # ocr-hard-full (100p) and ocr-hard-fast (25p) must match configs/ocr_hard_slice_v2.json
    ocr_full_ds = manifest["profiles"]["ocr-hard-full"]["datasets"]
    ocr_fast_ds = manifest["profiles"]["ocr-hard-fast"]["datasets"]
    assert sum(len(v["item_ids"]) for v in ocr_full_ds.values()) == 100
    assert sum(len(v["item_ids"]) for v in ocr_fast_ds.values()) == 25
    assert set(ocr_fast_ds.keys()) == set(ocr_full_ds.keys()) == {
        "olmocr_bench",
        "fintabnet_otsl",
        "omnidocbench_en",
        "us_gov_ocr",
        "puredocbench_en",
    }
    for sname in ocr_fast_ds:
        assert set(ocr_fast_ds[sname]["item_ids"]).issubset(set(ocr_full_ds[sname]["item_ids"]))
        assert std_ds[sname]["item_ids"] == ocr_fast_ds[sname]["item_ids"]

    # long-context must include LongEmbed passkey+2wikimqa and 8K/16K NoLiMa+MQAR
    lc_prof = manifest["profiles"]["long-context"]
    assert "fast-pplx" in lc_prof["packages"] and "fast-qwen4" in lc_prof["packages"]
    lc_ds = lc_prof["datasets"]
    assert "longembed_passkey" in lc_ds and "longembed_2wikimqa" in lc_ds and "llm_long_context" in lc_ds
    assert len(lc_ds["llm_long_context"]["item_ids"]) >= 12
    assert "longembed_2wikimqa" in std_ds and "llm_long_context" in std_ds and "banking77" in std_ds

    # gov-ocr (68p) and gov-ocr-fast (18p) must include public U.S. gov OCR, layout & KIE suites
    gov_prof = manifest["profiles"]["gov-ocr"]
    gov_fast_prof = manifest["profiles"]["gov-ocr-fast"]
    assert gov_prof["packages"] == ["fast-ocr"]
    assert gov_fast_prof["packages"] == ["fast-ocr"]
    gov_ds = gov_prof["datasets"]
    gov_fast_ds = gov_fast_prof["datasets"]
    assert sum(len(v["item_ids"]) for v in gov_fast_ds.values()) == 18
    for req_gov in ("us_gov_ocr", "puredocbench_en", "doclaynet_gov", "vrdu_ad_buy", "vrdu_registration", "cord_v2"):
        assert req_gov in gov_ds and len(gov_ds[req_gov]["item_ids"]) > 0
        assert req_gov in gov_fast_ds and len(gov_fast_ds[req_gov]["item_ids"]) > 0

    lc_fast_ds = manifest["profiles"]["long-context-fast"]["datasets"]
    assert len(lc_fast_ds["llm_long_context"]["item_ids"]) == 4
    assert len(lc_fast_ds["longembed_passkey"]["query_ids"]) == 2
    assert len(lc_fast_ds["longembed_2wikimqa"]["query_ids"]) == 2

    # medium-2m must cover all 9 packages and intermix easy + medium/hard items
    med_prof = manifest["profiles"]["medium-2m"]
    assert med_prof["difficulty_profile"] == "mixed_easy_medium_hard"
    assert len(med_prof["packages"]) == 9
    assert "fast-qwen4" in med_prof["packages"]
    med_ds = med_prof["datasets"]
    for ds_name in ("ifbench_test", "mmlu_redux_2", "math_500", "liquidai_extraction", "bfcl_v3", "ragtruth", "clinc_oos"):
        st = med_ds[ds_name]["stats"]
        mix = st["difficulty_mix"]
        assert mix["easy"] >= 1 and mix["hard"] >= 1, f"{ds_name} missing easy/hard mix: {mix}"
        std_emp = std_ds[ds_name]["stats"].get("emp_mean_selected")
        med_emp = st.get("emp_mean_selected")
        if std_emp is not None and med_emp is not None:
            assert med_emp > std_emp, f"{ds_name} medium-2m ({med_emp}) should be easier than standard ({std_emp})"
            assert med_emp < 0.99, f"{ds_name} medium-2m ({med_emp}) saturated at 1.0"


def test_gauntlet_filters_and_rewardbench2_composite_keys() -> None:
    from fast_shared.outcome_eval import (
        filter_clinc_pack_by_gauntlet,
        filter_legalbench_pack_by_gauntlet,
        filter_list_by_gauntlet,
        filter_longembed_pack_by_gauntlet,
        filter_nanobeir_pack_by_gauntlet,
        gauntlet_item_key,
    )

    # RewardBench-2 duplicate numeric ID across subsets stays disambiguated
    rb_items = [
        {"id": "8", "subset": "Factuality", "prompt": "p1"},
        {"id": "8", "subset": "Precise IF", "prompt": "p2"},
        {"id": "9", "subset": "Math", "prompt": "p3"},
    ]
    assert gauntlet_item_key("reward_bench_2", rb_items[0]) == "Factuality::8"
    assert gauntlet_item_key("reward_bench_2", rb_items[1]) == "Precise IF::8"

    prof_ds = {
        "reward_bench_2": {"item_ids": ["Precise IF::8", "Factuality::8"]},
        "clinc_oos": {"item_ids": ["c2", "c1"]},
        "NanoHotpotQA": {"query_ids": ["q2"], "corpus_ids": ["d9"]},
        "legalbench_rag": {"query_ids": ["lb2"], "doc_ids": ["doc_extra.txt"]},
        "longembed_passkey": {"query_ids": ["ctx32768_q0"], "corpus_ids": ["ctx32768_d9"]},
    }

    got_rb = filter_list_by_gauntlet(rb_items, "reward_bench_2", prof_ds)
    assert [x["subset"] for x in got_rb] == ["Precise IF", "Factuality"]

    with pytest.raises(ValueError, match="missing reward_bench_2"):
        filter_list_by_gauntlet(rb_items[:1], "reward_bench_2", prof_ds, strict=True)

    cl_pack = {"items": [{"id": "c1"}, {"id": "c2"}, {"id": "c3"}], "intent_names": ["a"], "domains": {"d": []}}
    got_cl = filter_clinc_pack_by_gauntlet(cl_pack, prof_ds)
    assert [x["id"] for x in got_cl["items"]] == ["c2", "c1"]
    assert got_cl["intent_names"] == ["a"]

    # NanoBEIR filter always guarantees gold docs are preserved even if not in corpus_ids
    nb_pack = {
        "subset": "NanoHotpotQA",
        "queries": {"q1": "one", "q2": "two"},
        "qrels": {"q1": {"d1": 1.0}, "q2": {"d2": 1.0}},
        "corpus": {"d1": "a", "d2": "b", "d9": "c"},
    }
    got_nb = filter_nanobeir_pack_by_gauntlet(nb_pack, "NanoHotpotQA", prof_ds)
    assert list(got_nb["queries"].keys()) == ["q2"]
    assert set(got_nb["corpus"].keys()) == {"d2", "d9"}

    # LegalBench filter preserves gold span doc + pinned doc_ids
    lb_pack = {
        "subsets": ["cuad", "contractnli"],
        "corpus_texts": {"doc_a.txt": "A", "doc_b.txt": "B", "doc_extra.txt": "E"},
        "queries": [
            {"id": "lb1", "subset": "cuad", "query": "q1", "gold_spans": [("doc_a.txt", 0, 1)]},
            {"id": "lb2", "subset": "contractnli", "query": "q2", "gold_spans": [("doc_b.txt", 0, 1)]},
        ],
    }
    got_lb = filter_legalbench_pack_by_gauntlet(lb_pack, prof_ds)
    assert [q["id"] for q in got_lb["queries"]] == ["lb2"]
    assert set(got_lb["corpus_texts"].keys()) == {"doc_b.txt", "doc_extra.txt"}
    assert got_lb["subsets"] == ["contractnli"]

    # LongEmbed filter preserves query_context_lengths + gold doc + distractor
    le_pack = {
        "subset": "passkey",
        "queries": {"ctx32768_q0": "find", "ctx1024_q0": "short"},
        "query_context_lengths": {"ctx32768_q0": 32768, "ctx1024_q0": 1024},
        "qrels": {"ctx32768_q0": {"ctx32768_d0": 1.0}, "ctx1024_q0": {"ctx1024_d0": 1.0}},
        "corpus": {"ctx32768_d0": "x", "ctx32768_d9": "y", "ctx1024_d0": "z"},
    }
    got_le = filter_longembed_pack_by_gauntlet(le_pack, "passkey", prof_ds)
    assert list(got_le["queries"].keys()) == ["ctx32768_q0"]
    assert got_le["query_context_lengths"] == {"ctx32768_q0": 32768}
    assert set(got_le["corpus"].keys()) == {"ctx32768_d0", "ctx32768_d9"}


def test_benchmark_outcomes_slice_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    out = _load_script("test_outcomes_hardest_slice", "benchmark_outcomes.py")
    rc = out.main(["run", "--dry-run", "--packages", "fast-bge-small,fast-gemma4", "--slice", "text-2m"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["slice"] == "text-2m"
    assert isinstance(plan["gauntlet_manifest_sha256"], str) and len(plan["gauntlet_manifest_sha256"]) == 64

    rc2 = out.main(["run", "--dry-run", "--packages", "fast-ocr", "--slice", "hardest"])
    assert rc2 == 0
    plan2 = json.loads(capsys.readouterr().out)
    assert plan2["slice"] == "standard"
    assert plan2["gauntlet_manifest_sha256"] != plan["gauntlet_manifest_sha256"]

    rc3 = out.main(["run", "--dry-run", "--packages", "stock-mlx", "--slice", "medium-2m"])
    assert rc3 == 0
    plan3 = json.loads(capsys.readouterr().out)
    assert plan3["slice"] == "medium-2m"
    assert "public-qwen4" in plan3["packages"]
    assert "public-ovis-mlx-vlm" in plan3["packages"]
    assert all(p.startswith("public-") for p in plan3["packages"])
    assert not any(p.startswith(("coreai-", "coreml-")) for p in plan3["packages"])

    rc4 = out.main(["run", "--dry-run", "--packages", "fast-qwen3,fast-qwen4", "--include-stock-mlx-baselines", "--slice", "medium-2m"])
    assert rc4 == 0
    plan4 = json.loads(capsys.readouterr().out)
    assert plan4["packages"] == ["fast-qwen3", "public-qwen3.5", "fast-qwen4", "public-qwen4"]


def test_benchmark_hardest_dry_run_profiles(capsys: pytest.CaptureFixture[str]) -> None:
    bh = _load_script("test_bh_mod", "benchmark_hardest.py")

    # 1. Default standard profile includes all 9 packages + cpu-vpack
    assert bh.main(["--dry-run"]) == 0
    p_std = json.loads(capsys.readouterr().out)
    assert p_std["profile"] == "standard"
    assert p_std["include_cpu_vpack"] is True
    assert "fast-decision-models" in p_std["outcome_packages"]
    assert "fast-ocr" in p_std["outcome_packages"]
    assert "fast-qwen4" in p_std["outcome_packages"]

    # 2. --text-2m excludes decisions and OCR
    assert bh.main(["--text-2m", "--dry-run"]) == 0
    p_2m = json.loads(capsys.readouterr().out)
    assert p_2m["profile"] == "text-2m"
    assert p_2m["slice_flag"] == "text-2m"
    assert p_2m["include_cpu_vpack"] is True
    assert "fast-decision-models" not in p_2m["outcome_packages"]
    assert "fast-ocr" not in p_2m["outcome_packages"]
    assert set(p_2m["outcome_packages"]) == {
        "fast-bge-small",
        "fast-embeddinggemma-2",
        "fast-pplx",
        "fast-gemma4",
        "fast-qwen3",
        "fast-gpt-oss",
        "fast-qwen4",
    }

    # 3. --text-2m --skip-heavy drops 20B/35B
    assert bh.main(["--text-2m", "--skip-heavy", "--dry-run"]) == 0
    p_fast = json.loads(capsys.readouterr().out)
    assert "fast-gpt-oss" not in p_fast["outcome_packages"]
    assert "fast-qwen4" not in p_fast["outcome_packages"]
    assert "fast-qwen3" in p_fast["outcome_packages"]

    # 4. --only-cpu needs no GPU
    assert bh.main(["--only-cpu", "--dry-run"]) == 0
    p_cpu = json.loads(capsys.readouterr().out)
    assert p_cpu["include_cpu_vpack"] is True
    assert p_cpu["outcome_packages"] == []
    assert p_cpu["needs_gpu"] is False

    # 5. --ocr-hard-fast (25p) and --ocr-hard-full (100p)
    assert bh.main(["--ocr-hard-fast", "--dry-run"]) == 0
    p_ofast = json.loads(capsys.readouterr().out)
    assert p_ofast["profile"] == "ocr-hard-fast"
    assert p_ofast["outcome_packages"] == ["fast-ocr"]
    assert p_ofast["include_cpu_vpack"] is False
    assert sum(p_ofast["dataset_item_counts"].values()) == 25

    assert bh.main(["--ocr-hard-full", "--dry-run"]) == 0
    p_ofull = json.loads(capsys.readouterr().out)
    assert p_ofull["profile"] == "ocr-hard-full"
    assert p_ofull["outcome_packages"] == ["fast-ocr"]
    assert sum(p_ofull["dataset_item_counts"].values()) == 100

    # 6. --qwen4-hard includes fast-qwen4 Cat3+4 + Rung-2 (mtp, gdn, cot) + HW gate
    assert bh.main(["--qwen4-hard", "--dry-run"]) == 0
    p_q4 = json.loads(capsys.readouterr().out)
    assert p_q4["profile"] == "qwen4-hard"
    assert p_q4["outcome_packages"] == ["fast-qwen4"]
    assert p_q4["qwen4_rung2_suites"] == ["mtp", "gdn", "cot"]
    assert p_q4["include_qwen4_gate"] is True

    # 7. --medium-2m includes all 9 packages + CPU/vpack with mixed-difficulty slice
    assert bh.main(["--medium-2m", "--dry-run"]) == 0
    p_med = json.loads(capsys.readouterr().out)
    assert p_med["profile"] == "medium-2m"
    assert p_med["slice_flag"] == "medium-2m"
    assert p_med["include_cpu_vpack"] is True
    assert len(p_med["outcome_packages"]) == 9
    assert "fast-qwen4" in p_med["outcome_packages"]

    # 8. --stock-mlx-baseline interleaves stock MLX HF baselines (no CoreAI/CoreML) across ANY profile
    assert bh.main(["--medium-2m", "--stock-mlx-baseline", "--dry-run"]) == 0
    p_vs = json.loads(capsys.readouterr().out)
    assert p_vs["stock_mlx_baseline"] is True
    assert p_vs["stock_mlx_only"] is False
    assert "public-bge-small" in p_vs["outcome_packages"]
    assert "public-qwen4" in p_vs["outcome_packages"]
    assert "public-ovis-mlx-vlm" in p_vs["outcome_packages"]
    assert "public-laya" in p_vs["outcome_packages"]
    assert "public-kev-0.8b" in p_vs["outcome_packages"]
    assert not any(p.startswith(("coreai-", "coreml-")) for p in p_vs["outcome_packages"])

    # 9. --stock-mlx-only runs ONLY stock MLX HF models (0 fast-*, 0 CPU/vpack, 0 qwen4 rung2/gate)
    assert bh.main(["--profile", "standard", "--stock-mlx-only", "--dry-run"]) == 0
    p_so = json.loads(capsys.readouterr().out)
    assert p_so["stock_mlx_only"] is True
    assert p_so["include_cpu_vpack"] is False
    assert p_so["qwen4_rung2_suites"] == []
    assert p_so["include_qwen4_gate"] is False
    assert all(p.startswith("public-") for p in p_so["outcome_packages"])
    assert "public-qwen4" in p_so["outcome_packages"]

    # 10. --qwen4-hard --stock-mlx-baseline pairs fast-qwen4 with public-qwen4
    assert bh.main(["--qwen4-hard", "--vs-stock-mlx", "--dry-run"]) == 0
    p_q4s = json.loads(capsys.readouterr().out)
    assert p_q4s["outcome_packages"] == ["fast-qwen4", "public-qwen4"]

    # 11. --long-context and --gov-ocr profiles + --external-only --stock-mlx-baseline
    assert bh.main(["--long-context", "--stock-mlx-baseline", "--dry-run"]) == 0
    p_lc = json.loads(capsys.readouterr().out)
    assert p_lc["profile"] == "long-context"
    assert p_lc["include_long_context"] is True
    assert p_lc["include_cpu_vpack"] is False
    assert "fast-pplx" in p_lc["outcome_packages"] and "public-pplx" in p_lc["outcome_packages"]
    assert "fast-qwen4" in p_lc["outcome_packages"] and "public-qwen4" in p_lc["outcome_packages"]

    assert bh.main(["--gov-ocr", "--stock-mlx-baseline", "--dry-run"]) == 0
    p_gov = json.loads(capsys.readouterr().out)
    assert p_gov["profile"] == "gov-ocr"
    assert p_gov["include_kie"] is True
    assert p_gov["outcome_packages"] == ["fast-ocr", "public-ovis-mlx-vlm"]

    assert bh.main(["--long-context-fast", "--stock-mlx-baseline", "--dry-run"]) == 0
    p_lcf = json.loads(capsys.readouterr().out)
    assert p_lcf["profile"] == "long-context-fast"
    assert p_lcf["slice_flag"] == "long-context-fast"
    assert p_lcf["dataset_item_counts"]["llm_long_context"] == 4

    assert bh.main(["--gov-ocr-fast", "--stock-mlx-baseline", "--dry-run"]) == 0
    p_govf = json.loads(capsys.readouterr().out)
    assert p_govf["profile"] == "gov-ocr-fast"
    assert p_govf["slice_flag"] == "gov-ocr-fast"
    assert sum(p_govf["dataset_item_counts"].values()) == 18

    assert bh.main(["--qwen4-fast", "--stock-mlx-baseline", "--dry-run"]) == 0
    p_q4f = json.loads(capsys.readouterr().out)
    assert p_q4f["profile"] == "qwen4-fast"
    assert p_q4f["manifest_profile"] == "medium-2m"
    assert p_q4f["outcome_packages"] == ["fast-qwen4", "public-qwen4"]
    assert p_q4f["qwen4_rung2_suites"] == ["mtp"]
    assert p_q4f["include_qwen4_gate"] is False
    assert p_q4f["include_long_context"] is True

    assert bh.main(["--external-structured-eval", "custom.jsonl", "--external-only", "--stock-mlx-baseline", "--dry-run"]) == 0
    p_ext = json.loads(capsys.readouterr().out)
    assert p_ext["external_only"] is True
    assert p_ext["include_cpu_vpack"] is False
    assert p_ext["include_genrm"] is False
    assert "fast-qwen3" in p_ext["outcome_packages"] and "public-qwen3.5" in p_ext["outcome_packages"]
    assert "fast-qwen4" in p_ext["outcome_packages"] and "public-qwen4" in p_ext["outcome_packages"]

    # 12. standard profile enables GenRM, Tier-2, and long-context by default
    assert p_std["include_genrm"] is True
    assert p_std["include_tier2"] is True
    assert p_std["include_long_context"] is True

    # 13. benchmark_monorepo.py now includes fast-qwen4 cleanly
    mono = _load_script("test_mono_qwen4", "benchmark_monorepo.py")
    assert "fast-qwen4" in mono._SPEC_BY_NAME
    mono_ns = mono.build_parser().parse_args([])
    assert "1" in mono._effective_bench_args(mono._SPEC_BY_NAME["fast-qwen4"], mono_ns, host_mem_gb=24.0)
    assert "8" in mono._effective_bench_args(mono._SPEC_BY_NAME["fast-qwen4"], mono_ns, host_mem_gb=48.0)


def test_stock_mlx_comparison_and_markdown_rendering(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bh = _load_script("test_bh_stock_cmp", "benchmark_hardest.py")
    stock_rec = {
        "package": "public-qwen4",
        "category": 4,
        "config_label": "mlx_vlm_qwen4_oq4e",
        "benchmark": "LiquidAI+BFCL",
        "status": "ok",
        "n_items": 4,
        "objective_score_e2e": 0.75,
        "wall_sec": 40.0,
        "effective_outcome_per_sec": 0.075,
        "per_item_effective_scores": [1.0, 1.0, 1.0, 0.0],
        "memory_4bucket_gb": {"peak_combined_with_model_mapped_gb": 23.1},
    }
    fast_rec = {
        "package": "fast-qwen4",
        "category": 4,
        "config_label": "fast_qwen4_oq4e",
        "benchmark": "LiquidAI+BFCL",
        "status": "ok",
        "n_items": 4,
        "objective_score_e2e": 0.75,
        "wall_sec": 20.0,
        "effective_outcome_per_sec": 0.15,
        "per_item_effective_scores": [1.0, 1.0, 1.0, 0.0],
        "memory_4bucket_gb": {"peak_combined_with_model_mapped_gb": 19.5},
    }
    comps = bh.compute_stock_mlx_comparisons([stock_rec, fast_rec])
    assert len(comps) == 1
    assert comps[0]["fast_package"] == "fast-qwen4"
    assert comps[0]["stock_package"] == "public-qwen4"
    assert comps[0]["delta_score"] == 0.0
    assert comps[0]["wall_speedup_x"] == pytest.approx(2.0, rel=0.01)
    assert comps[0]["eot_speedup_x"] == pytest.approx(2.0, rel=0.01)
    assert comps[0]["stock_peak_gb"] == 23.1
    assert comps[0]["fast_peak_gb"] == 19.5

    md = bh.render_scorecard_markdown(
        {
            "profile": "medium-2m",
            "gauntlet_manifest_sha256": "abcdef123456",
            "total_wall_sec": 60.0,
            "results": [fast_rec, stock_rec],
            "stock_mlx_comparisons": comps,
        }
    )
    assert "## Fast-Silicon vs Stock MLX (HF) Baseline" in md
    assert "`fast-qwen4`" in md and "`public-qwen4`" in md and "2.00x" in md

    # --compare-only also pairs a saved stock-mlx-only JSON against a fast-silicon JSON
    stock_j = tmp_path / "stock.json"
    fast_j = tmp_path / "fast.json"
    stock_j.write_text(json.dumps({"results": [stock_rec]}), encoding="utf-8")
    fast_j.write_text(json.dumps({"results": [fast_rec]}), encoding="utf-8")
    assert bh.main(["--compare-only", str(stock_j), str(fast_j)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["stock_mlx_comparisons"]) == 1
    assert out["stock_mlx_comparisons"][0]["eot_speedup_x"] == pytest.approx(2.0, rel=0.01)


def test_external_structured_eval_loader_and_scorer_cpu(tmp_path: Path) -> None:
    from fast_shared.outcome_eval import (
        evaluate_external_structured_eval,
        load_external_structured_eval,
    )

    schema = {
        "type": "object",
        "required": ["status", "category", "is_bundle", "title"],
        "properties": {
            "status": {"type": "string", "enum": ["usable", "blank"]},
            "category": {"type": "string", "enum": ["report", "letter"]},
            "is_bundle": {"type": "boolean"},
            "title": {"type": ["string", "null"]},
        },
        "additionalProperties": False,
    }
    rows = [
        {
            "id": "ext-1",
            "stratum": "report",
            "difficulty_tier": "hard",
            "prompt": "Document: Annual Water Quality Report 2025.",
            "source_text": "Annual Water Quality Report 2025.",
            "schema": schema,
            "gold": {"status": "usable", "category": "report", "is_bundle": False, "title": "Annual Water Quality Report 2025"},
            "exact_fields": ["status", "category", "is_bundle"],
            "tuple_fields": ["status", "category", "is_bundle"],
            "grounding_fields": ["title"],
            "prior_failure_count": 2,
        },
        {
            "id": "ext-2",
            "stratum": "letter",
            "difficulty_tier": "easy",
            "prompt": "Document: Notice of Public Meeting.",
            "source_text": "Notice of Public Meeting.",
            "schema": schema,
            "gold": {"status": "usable", "category": "letter", "is_bundle": False, "title": "Notice of Public Meeting"},
            "exact_fields": ["status", "category", "is_bundle"],
            "tuple_fields": ["status", "category", "is_bundle"],
            "grounding_fields": ["title"],
            "prior_failure_count": 0,
        },
    ]
    jsonl_p = tmp_path / "ext_eval.jsonl"
    jsonl_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    loaded = load_external_structured_eval(jsonl_p)
    assert len(loaded) == 2

    # Item 1 exact + grounded (1.0); Item 2 wrong category + ungrounded title -> 0 tuple, 2/3 fields, 0 grounding
    preds = [
        json.dumps(rows[0]["gold"]),
        json.dumps({"status": "usable", "category": "report", "is_bundle": False, "title": "Hallucinated Title"}),
    ]
    ev = evaluate_external_structured_eval(loaded, preds)
    assert ev["n_items"] == 2
    assert ev["valid_schema_rate"] == 1.0
    assert ev["exact_tuple_acc"] == pytest.approx(0.5)
    assert ev["grounding_rate"] == pytest.approx(0.5)
    assert ev["prior_failure_slice"]["n"] == 1
    assert ev["prior_failure_slice"]["exact_tuple_acc"] == 1.0
    assert ev["by_difficulty_tier"]["hard"]["score"] == pytest.approx(1.0)
    assert ev["by_difficulty_tier"]["easy"]["score"] < 0.5


def test_benchmark_hardest_only_cpu_real_execution_and_compare(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bh = _load_script("test_bh_exec", "benchmark_hardest.py")
    base_json = tmp_path / "base.json"
    cand_json = tmp_path / "cand.json"
    md_out = tmp_path / "scorecard.md"

    # Real pure-CPU IVF-PQ4D FastScan + 10% bitset filter + INT8 Top-K execution (0 GPU)
    rc = bh.main(["--only-cpu", "--text-2m", "--json-out", str(base_json), "--markdown-out", str(md_out)])
    assert rc == 0
    _ = capsys.readouterr()

    base_data = json.loads(base_json.read_text(encoding="utf-8"))
    assert len(base_data["results"]) == 1
    cpu_rec = base_data["results"][0]
    assert cpu_rec["package"] == "fast-shared-cpu"
    assert cpu_rec["status"] == "ok"
    assert cpu_rec["gate_verdict"] == "PASS"
    assert cpu_rec["diagnostics"]["bitset_mask_violations"] == 0
    assert cpu_rec["sub_benchmarks"]["ivf_pq4d_unfiltered"]["recall@10"] >= 0.90
    assert cpu_rec["sub_benchmarks"]["int8_topk_768d"]["recall@10"] >= 0.95
    assert md_out.exists() and "fast-shared-cpu" in md_out.read_text(encoding="utf-8")

    # Compare-only offline diff (synthetic slight speedup, identical scores => PASS)
    cand_data = json.loads(json.dumps(base_data))
    cand_data["results"][0]["wall_sec"] = max(0.01, base_data["results"][0]["wall_sec"] * 0.8)
    cand_data["results"][0]["effective_outcome_per_sec"] = base_data["results"][0]["effective_outcome_per_sec"] * 1.25
    cand_json.write_text(json.dumps(cand_data), encoding="utf-8")

    rc_cmp = bh.main(["--compare-only", str(base_json), str(cand_json)])
    assert rc_cmp == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert len(cmp_out["comparisons"]) == 1
    assert cmp_out["comparisons"][0]["delta_score"] == 0.0
    assert cmp_out["comparisons"][0]["wall_speedup_x"] == pytest.approx(1.25, rel=0.05)
    assert cmp_out["comparisons"][0]["verdict"] == "PASS"


def test_hardest_modules_zero_mlx_eager_import() -> None:
    code = (
        "import sys; "
        "import fast_shared.outcome_eval.hardest; "
        "sys.path.insert(0, 'scripts'); "
        "import benchmark_hardest; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, "
        "[m for m in sys.modules if m.startswith('mlx')]"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_benchmark_hardest_preserves_roofline_telemetry_and_surfaces_warnings_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fast_shared.bench import SUSPECT_DCE_OR_CACHE_HIT_CODE, check_roofline_bw_sanity

    bh = _load_script("test_bh_roofline_wiring", "benchmark_hardest.py")
    mib = 1024 * 1024
    fake_env = {
        "hw_model": "Mac16,7",
        "brand": "Apple M4 Pro",
        "mem_gb": 48.0,
        "host_peak_dram_gb_s": 273.0,
        "l2_slc_bytes": 24 * mib,
        "macos_version": "26.0",
        "mlx_version": "0.31.1",
    }
    monkeypatch.setattr(bh, "collect_env_telemetry", lambda: dict(fake_env))
    monkeypatch.setattr(bh, "check_system_quiescence", lambda: [])

    clean_rec = {
        "package": "fast-shared-cpu",
        "category": 0,
        "config_label": "cpu_neon",
        "benchmark": "IVF-PQ4D-FastScan+Bitset+INT8-TopK",
        "status": "ok",
        "n_items": 4,
        "valid_rate": 1.0,
        "objective_score_e2e": 0.98,
        "wall_sec": 0.5,
        "effective_outcome_per_sec": 7.84,
        "per_item_effective_scores": [1.0, 1.0, 1.0, 0.92],
        "gate_verdict": "PASS",
        "gate_reasons": [],
        "memory_4bucket_gb": {},
        "diagnostics": {},
        "sub_benchmarks": {},
    }
    monkeypatch.setattr(bh, "run_cpu_vpack_kernel_leg", lambda **_kw: dict(clean_rec))

    # 1. Dry-run and clean run preserve host_peak_dram_gb_s & l2_slc_bytes, and emit no warning section when clean.
    assert bh.main(["--only-cpu", "--dry-run"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["environment"]["host_peak_dram_gb_s"] == 273.0
    assert dry["environment"]["l2_slc_bytes"] == 24 * mib

    clean_json = tmp_path / "clean.json"
    clean_md = tmp_path / "clean.md"
    assert bh.main(["--only-cpu", "--text-2m", "--json-out", str(clean_json), "--markdown-out", str(clean_md)]) == 0
    _ = capsys.readouterr()
    clean_payload = json.loads(clean_json.read_text(encoding="utf-8"))
    assert clean_payload["environment"]["host_peak_dram_gb_s"] == 273.0
    assert clean_payload["environment"]["l2_slc_bytes"] == 24 * mib
    assert clean_payload["roofline_bw_warnings"] == []
    clean_md_text = clean_md.read_text(encoding="utf-8")
    assert "Roofline BW Sanity Warnings" not in clean_md_text
    assert SUSPECT_DCE_OR_CACHE_HIT_CODE not in clean_md_text

    # 2. Carried roofline_bw_warnings (including nested ABBA copies) are preserved, deduplicated, and surfaced in Markdown.
    bw_warn = check_roofline_bw_sanity(
        623.14,
        53 * mib,
        host_peak_dram_gb_s=273.0,
        l2_slc_bytes=24 * mib,
        label="B.gb_s",
    )
    assert bw_warn["suspect"] is True
    warn_rec = {
        **clean_rec,
        "roofline_bw_warnings": [bw_warn],
        "diagnostics": {
            "abba": {
                "B_median": {"gb_s": 623.14, "working_set_bytes": 53 * mib},
                "roofline_bw_warnings": [dict(bw_warn)],
            }
        },
    }
    monkeypatch.setattr(bh, "run_cpu_vpack_kernel_leg", lambda **_kw: dict(warn_rec))
    warn_json = tmp_path / "warn.json"
    warn_md = tmp_path / "warn.md"
    assert bh.main(["--only-cpu", "--text-2m", "--json-out", str(warn_json), "--markdown-out", str(warn_md)]) == 0
    _ = capsys.readouterr()
    warn_payload = json.loads(warn_json.read_text(encoding="utf-8"))
    assert len(warn_payload["roofline_bw_warnings"]) == 1
    assert warn_payload["roofline_bw_warnings"][0]["code"] == SUSPECT_DCE_OR_CACHE_HIT_CODE
    assert warn_payload["roofline_bw_warnings"][0]["package"] == "fast-shared-cpu"
    assert warn_payload["roofline_bw_warnings"][0]["measured_gb_s"] == pytest.approx(623.14)
    warn_md_text = warn_md.read_text(encoding="utf-8")
    assert "## Roofline BW Sanity Warnings" in warn_md_text
    assert SUSPECT_DCE_OR_CACHE_HIT_CODE in warn_md_text
    assert "623.14 GB/s" in warn_md_text
    assert "273.00 GB/s" in warn_md_text

    # 3. Direct out-of-cache BW metric (>1.05x DRAM peak) without pre-computed warnings is caught; in-cache / realistic / unknown host stay silent.
    direct_suspect = {
        **clean_rec,
        "package": "fast-qwen4",
        "diagnostics": {"effective_gb_s": 400.0, "working_set_bytes": 64 * mib},
        "sub_benchmarks": {
            "in_cache_micro": {"gb_s": 1100.0, "working_set_bytes": 8 * mib},
            "realistic_dram": {"gb_s": 250.0, "working_set_bytes": 64 * mib},
        },
    }
    direct_warns = bh.collect_roofline_bw_warnings(
        [direct_suspect],
        env_meta={"chip": "Apple M4 Pro", "host_peak_dram_gb_s": 273.0, "l2_slc_bytes": 24 * mib},
    )
    assert len(direct_warns) == 1
    assert direct_warns[0]["package"] == "fast-qwen4"
    assert direct_warns[0]["label"] == "diagnostics.effective_gb_s"
    assert direct_warns[0]["code"] == SUSPECT_DCE_OR_CACHE_HIT_CODE

    direct_md = bh.render_scorecard_markdown(
        {
            "profile": "standard",
            "gauntlet_manifest_sha256": "0123456789ab",
            "total_wall_sec": 1.0,
            "environment": {"chip": "Apple M4 Pro", "host_peak_dram_gb_s": 273.0, "l2_slc_bytes": 24 * mib},
            "results": [direct_suspect],
        }
    )
    assert "## Roofline BW Sanity Warnings" in direct_md
    assert "400.00 GB/s" in direct_md

    # Unknown host must stay fail-silent without probing the local Mac host.
    assert bh.collect_roofline_bw_warnings(
        [direct_suspect],
        env_meta={"chip": "Generic x86_64 CPU", "host_peak_dram_gb_s": None, "l2_slc_bytes": None},
    ) == []

    # 4. --compare-only forwards roofline_bw_warnings when present and keeps clean output backward-compatible.
    cmp_md = tmp_path / "cmp.md"
    assert bh.main(["--compare-only", str(clean_json), str(warn_json), "--markdown-out", str(cmp_md)]) == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert len(cmp_out["roofline_bw_warnings"]) == 1
    assert "## Roofline BW Sanity Warnings" in cmp_md.read_text(encoding="utf-8")

    assert bh.main(["--compare-only", str(clean_json), str(clean_json)]) == 0
    cmp_clean = json.loads(capsys.readouterr().out)
    assert "roofline_bw_warnings" not in cmp_clean


def test_benchmark_hardest_roofline_edge_cases_and_routing_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import argparse
    import fast_shared.bench as bench_mod

    bh = _load_script("test_bh_roofline_edges", "benchmark_hardest.py")
    mib = 1024 * 1024
    m4p_env = {"chip": "Apple M4 Pro", "host_peak_dram_gb_s": 273.0, "l2_slc_bytes": 24 * mib}

    # 1. P1-1: Missing / None / non-Mapping environment MUST fail silent without probing the local host.
    probe_calls = {"n": 0}

    def _forbid_probe() -> dict[str, object]:
        probe_calls["n"] += 1
        raise AssertionError("probe_host_hardware must not be called when environment is missing/None")

    monkeypatch.setattr(bench_mod, "_HOST_DRAM_ROOFLINE_CACHE", None)
    monkeypatch.setattr(bench_mod, "probe_host_hardware", _forbid_probe)

    legacy_rec = {
        "package": "fast-qwen4",
        "category": 4,
        "benchmark": "LiquidAI+BFCL",
        "status": "ok",
        "n_items": 4,
        "objective_score_e2e": 0.9,
        "wall_sec": 10.0,
        "effective_outcome_per_sec": 0.36,
        "per_item_effective_scores": [1.0, 1.0, 1.0, 0.6],
        "diagnostics": {"gb_s": 900.0, "working_set_bytes": 128 * mib},
    }
    for missing_env in (None, "invalid", 123, []):
        assert bh.collect_roofline_bw_warnings([legacy_rec], env_meta=missing_env) == []  # type: ignore[arg-type]
    legacy_md = bh.render_scorecard_markdown({"profile": "standard", "results": [legacy_rec]})
    assert "Roofline BW Sanity Warnings" not in legacy_md

    legacy_base = tmp_path / "legacy_base.json"
    legacy_cand = tmp_path / "legacy_cand.json"
    legacy_md_out = tmp_path / "legacy_cmp.md"
    legacy_base.write_text(json.dumps({"results": [legacy_rec]}), encoding="utf-8")
    legacy_cand.write_text(json.dumps({"results": [legacy_rec]}), encoding="utf-8")
    assert bh.main(["--compare-only", str(legacy_base), str(legacy_cand), "--markdown-out", str(legacy_md_out)]) == 0
    legacy_cmp = json.loads(capsys.readouterr().out)
    assert "roofline_bw_warnings" not in legacy_cmp
    assert "Roofline BW Sanity Warnings" not in legacy_md_out.read_text(encoding="utf-8")
    assert probe_calls["n"] == 0

    # 2. P1-2 & P2-3: Malformed results/extra_suites/roofline_bw_warnings and empty/ok dicts never crash or synthesize noise.
    assert bh.collect_roofline_bw_warnings(None, extra_suites=None, env_meta=m4p_env, existing_warnings=None) == []
    assert bh.collect_roofline_bw_warnings("bad", extra_suites=123, env_meta=m4p_env, existing_warnings=42) == []
    assert bh.collect_roofline_bw_warnings(
        [
            None,
            42,
            "not-a-dict",
            {
                "package": "fast-qwen4",
                "roofline_bw_warnings": [
                    {},
                    {"ok": True},
                    {"ok": True, "measured_gb_s": 210.0, "label": "A.gb_s"},
                    {"suspect": False, "warning": "clean"},
                    {"foo": "bar"},
                    "   ",
                    None,
                    99,
                ],
            },
        ],
        extra_suites=[None, "bad", {"name": "extra", "roofline_bw_warnings": {"ok": True}}],
        env_meta=m4p_env,
        existing_warnings=[{}, {"ok": True}, None, 7],
    ) == []

    # Single string or single Mapping existing_warnings wraps as 1 item (never splits string chars or iterates dict keys!).
    str_warns = bh.collect_roofline_bw_warnings(
        [],
        env_meta=m4p_env,
        existing_warnings="SUSPECT_DCE_OR_CACHE_HIT: single string warning",
    )
    assert len(str_warns) == 1
    assert str_warns[0]["warning"] == "SUSPECT_DCE_OR_CACHE_HIT: single string warning"

    dict_warns = bh.collect_roofline_bw_warnings(
        [],
        env_meta=m4p_env,
        existing_warnings={"code": "SUSPECT_DCE_OR_CACHE_HIT", "warning": "single dict warning"},
    )
    assert len(dict_warns) == 1
    assert dict_warns[0]["warning"] == "single dict warning"

    # 3. P2-1: working_set_bytes does NOT leak across non-inheriting containers like sub_benchmarks into unrelated diagnostics.
    ws_isolated_rec = {
        "package": "fast-qwen4",
        "working_set_bytes": 64 * mib,
        "sub_benchmarks": {
            "tiny_kernel": {
                "diagnostics": {"gb_s": 1200.0},
            },
        },
    }
    assert bh.collect_roofline_bw_warnings([ws_isolated_rec], env_meta=m4p_env) == []

    # Direct diagnostics on rec and diagnostics inside a sub_benchmark WITH its own working_set_bytes still inherit cleanly.
    ws_scoped_rec = {
        "package": "fast-qwen4",
        "working_set_bytes": 64 * mib,
        "diagnostics": {"gb_s": 623.14},
        "sub_benchmarks": {
            "tiny_kernel": {"diagnostics": {"gb_s": 1200.0}},
            "ooc_kernel": {"working_set_bytes": 64 * mib, "diagnostics": {"gb_s": 700.0}},
        },
    }
    scoped_warns = bh.collect_roofline_bw_warnings([ws_scoped_rec], env_meta=m4p_env)
    assert len(scoped_warns) == 2
    assert {w["label"] for w in scoped_warns} == {"diagnostics.gb_s", "sub_benchmarks.ooc_kernel.diagnostics.gb_s"}

    # 4. P2-2 & P1-2: Multi-record _run_outcome_package_subprocess routes top-level warnings by package & guards malformed existing.
    child_payload = {
        "results": [
            {
                "package": "fast-qwen4",
                "category": 4,
                "benchmark": "LiquidAI+BFCL",
                "status": "ok",
                "gb_s": 500.0,
                "working_set_bytes": 64 * mib,
                "roofline_bw_warnings": "preexisting_single_str_warning",
            },
            {
                "package": "public-qwen4",
                "category": 4,
                "benchmark": "LiquidAI+BFCL",
                "status": "ok",
            },
        ],
        "roofline_bw_warnings": [
            {
                "package": "public-qwen4",
                "code": "SUSPECT_DCE_OR_CACHE_HIT",
                "measured_gb_s": 900.0,
                "working_set_bytes": 64 * mib,
                "label": "B.gb_s",
                "warning": "public-qwen4 suspect BW",
            },
            {
                "code": "SUSPECT_DCE_OR_CACHE_HIT",
                "measured_gb_s": 750.0,
                "working_set_bytes": 64 * mib,
                "label": "unmatched.gb_s",
                "warning": "unmatched top-level warning",
            },
        ],
    }

    def _fake_subprocess_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        out_idx = cmd.index("--json-out") + 1
        Path(cmd[out_idx]).write_text(json.dumps(child_payload), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(bh.subprocess, "run", _fake_subprocess_run)
    fake_args = argparse.Namespace(
        python=sys.executable,
        timeout_sec=30,
        cache_dir=None,
        lockfile=None,
        no_wired_limit=True,
        include_public_baselines=False,
        public_python=None,
        coreai_python=None,
        pplx_mlx_path=None,
        abba_compare=None,
        abba_rounds=2,
        lock_path=None,
    )
    recs = bh._run_outcome_package_subprocess(
        pkg_name="fast-qwen4",
        slice_flag="medium-2m",
        manifest_path=tmp_path / "manifest.json",
        extra_flags="",
        args=fake_args,
    )
    assert len(recs) == 2
    assert recs[0]["roofline_bw_warnings"][0] == "preexisting_single_str_warning"
    assert len(recs[0]["roofline_bw_warnings"]) == 2
    assert len(recs[1]["roofline_bw_warnings"]) == 1
    assert recs[1]["roofline_bw_warnings"][0]["warning"] == "public-qwen4 suspect BW"

    routed = bh.collect_roofline_bw_warnings(recs, env_meta=m4p_env)
    assert len(routed) == 4
    by_pkg = {(w.get("package"), w.get("warning")) for w in routed}
    assert ("public-qwen4", "public-qwen4 suspect BW") in by_pkg
    assert ("fast-qwen4", "preexisting_single_str_warning") in by_pkg
    assert ("fast-qwen4", "unmatched top-level warning") in by_pkg
    assert any(w.get("package") == "fast-qwen4" and w.get("measured_gb_s") == pytest.approx(500.0) for w in routed)
