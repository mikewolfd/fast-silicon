"""Pure-CPU unit tests for the pinned hardest-gauntlet benchmark system."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import Any, Iterator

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
    env = dict(os.environ)
    src_paths = [str(_REPO_ROOT / "packages" / "fast-shared" / "src"), str(_SCRIPTS_DIR)]
    env["PYTHONPATH"] = os.pathsep.join(src_paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    code = (
        "import sys\n"
        "import fast_shared.outcome_eval.hardest\n"
        "import bench_lib\n"
        "import benchmark_hardest\n"
        "for sym in (\n"
        "    'run_dev_loop', 'render_dev_loop_markdown', 'SUPPORTED_DEV_LOOP_PACKAGES',\n"
        "    'run_showcase', 'render_showcase_pareto_svg', 'render_showcase_markdown',\n"
        "    'WORKLOAD_NAMES', 'ALL_WORKLOAD_NAMES',\n"
        "):\n"
        "    assert hasattr(bench_lib, sym) and sym in bench_lib.__all__, sym\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, "
        "[m for m in sys.modules if m.startswith('mlx')]\n"
        "assert 'benchmark_outcomes' not in sys.modules, 'benchmark_outcomes must be lazy-imported'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_single_hop_worker_dispatch_abba_public_routing_and_skip_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_shared.bench import EXIT_SKIP

    bh = _load_script("test_bh_single_hop", "benchmark_hardest.py")
    bo = _load_script("test_bo_single_hop", "benchmark_outcomes.py")
    monkeypatch.setitem(sys.modules, "benchmark_outcomes", bo)

    # Hard assertion: benchmark_hardest must NEVER spawn a nested `benchmark_outcomes.py run` via subprocess.run.
    def _forbid_nested_run(*_a: object, **_kw: object) -> object:
        raise AssertionError("subprocess.run must not be called inside _run_outcome_package_subprocess")

    monkeypatch.setattr(bh.subprocess, "run", _forbid_nested_run)

    spawned: list[dict[str, object]] = []

    def _fake_run_isolated_worker(
        cmd: list[str],
        *,
        worker_out_arg: str,
        marker: str,
        timeout_sec: int,
        cwd: Path,
        env: dict[str, str],
        skip_exit_codes: tuple[int, ...] = (),
        stderr_tail_lines: int = 20,
    ) -> dict[str, object]:
        pkg_idx = cmd.index("--worker-package") + 1
        lbl_idx = cmd.index("--worker-label") + 1
        pkg = cmd[pkg_idx]
        lbl = cmd[lbl_idx]
        ef_eq = next((tok for tok in cmd if tok.startswith("--worker-extra-flags=")), None)
        if ef_eq is not None:
            ef = ef_eq.split("=", 1)[1]
        else:
            ef = cmd[cmd.index("--worker-extra-flags") + 1]
        spawned.append(
            {
                "cmd": list(cmd),
                "env": dict(env),
                "pkg": pkg,
                "label": lbl,
                "extra_flags": ef,
                "skip_exit_codes": tuple(skip_exit_codes),
                "timeout_sec": timeout_sec,
            }
        )
        if pkg == "public-pypdfium2":
            return {
                "timed_out": False,
                "status": "skipped",
                "returncode": EXIT_SKIP,
                "payload": None,
                "stderr": "pypdfium2 not staged",
                "stdout": "",
                "stderr_tail": "pypdfium2 not staged",
            }
        wall = 10.0 if lbl != "cand" else 5.0
        score = 0.85
        return {
            "timed_out": False,
            "status": "ok",
            "returncode": 0,
            "payload": {
                "records": [
                    {
                        "package": pkg,
                        "category": 4,
                        "config_label": lbl or "default",
                        "benchmark": "LiquidAI+BFCL",
                        "status": "ok",
                        "n_items": 4,
                        "n_valid": 4,
                        "objective_score_e2e": score,
                        "wall_sec": wall,
                        "raw_items_per_sec": 4.0 / wall,
                        "valid_outputs_per_sec": 4.0 / wall,
                        "effective_outcome_per_sec": (4.0 / wall) * score,
                        "per_item_effective_scores": [1.0, 1.0, 0.7, 0.7],
                        "diagnostics": {"item_ids": ["i1", "i2", "i3", "i4"]},
                        "memory_4bucket_gb": {"peak_combined_with_model_mapped_gb": 4.0},
                    }
                ]
            },
            "stderr": "",
            "stdout": "",
            "stderr_tail": "",
        }

    monkeypatch.setattr(bo, "run_isolated_json_worker", _fake_run_isolated_worker)
    manifest_p = _REPO_ROOT / "configs" / "hardest_gauntlet.lock.json"

    # 1. Single-arm call: direct `_worker` hop, PYTHONPATH, M4_GPU_LOCK_HELD, home_env_var, flags propagated.
    args_single = bh.build_parser().parse_args(
        [
            "--python",
            "/fake/fast-python",
            "--coreai-python",
            "/fake/coreai-python",
            "--pplx-mlx-path",
            str(tmp_path / "pplx-mlx"),
            "--no-wired-limit",
            "--timeout-sec",
            "123",
        ]
    )
    recs = bh._run_outcome_package_subprocess(
        pkg_name="fast-qwen3",
        slice_flag="text-2m",
        manifest_path=manifest_p,
        extra_flags="--categories 4",
        args=args_single,
    )
    assert len(recs) == 1 and recs[0]["status"] == "ok"
    assert len(spawned) == 1
    call0 = spawned[0]
    cmd0 = call0["cmd"]
    assert isinstance(cmd0, list)
    assert cmd0[0] == "/fake/fast-python"
    assert str(cmd0[1]).endswith("benchmark_outcomes.py")
    assert cmd0[2] == "_worker"
    assert "run" not in cmd0[:4]
    assert "--slice" in cmd0 and cmd0[cmd0.index("--slice") + 1] == "text-2m"
    assert "--gauntlet-manifest" in cmd0 and cmd0[cmd0.index("--gauntlet-manifest") + 1] == str(manifest_p)
    assert "--local-files-only" in cmd0 and "--no-wired-limit" in cmd0
    assert "--coreai-python" in cmd0 and cmd0[cmd0.index("--coreai-python") + 1] == "/fake/coreai-python"
    assert call0["extra_flags"] == "--categories 4"
    assert call0["skip_exit_codes"] == (EXIT_SKIP,)
    assert call0["timeout_sec"] == 123
    env0 = call0["env"]
    assert isinstance(env0, dict)
    assert env0["M4_GPU_LOCK_HELD"] == "1"
    assert "FAST_QWEN3_HOME" in env0
    assert str(_REPO_ROOT / "scripts") in env0["PYTHONPATH"]
    assert str(_REPO_ROOT / "packages" / "fast-shared" / "src") in env0["PYTHONPATH"]
    assert str(tmp_path / "pplx-mlx") in env0["PYTHONPATH"]

    # 2. --include-public-baselines + --public-python routing + EXIT_SKIP handling.
    spawned.clear()
    args_pub = bh.build_parser().parse_args(
        [
            "--python",
            "/fake/fast-python",
            "--public-python",
            "/fake/public-python",
            "--include-public-baselines",
        ]
    )
    pub_recs = bh._run_outcome_package_subprocess(
        pkg_name="fast-ocr",
        slice_flag="ocr-hard-fast",
        manifest_path=manifest_p,
        extra_flags="",
        args=args_pub,
    )
    assert [c["pkg"] for c in spawned] == [
        "fast-ocr",
        "public-ovis-mlx-vlm",
        "public-apple-vision",
        "public-pypdfium2",
    ]
    py_by_pkg = {str(c["pkg"]): str(c["cmd"][0]) for c in spawned}  # type: ignore[index]
    assert py_by_pkg["fast-ocr"] == "/fake/fast-python"
    assert py_by_pkg["public-ovis-mlx-vlm"] == "/fake/public-python"
    # Excluded host-native/CPU tools MUST stay on args.python, not --public-python.
    assert py_by_pkg["public-apple-vision"] == "/fake/fast-python"
    assert py_by_pkg["public-pypdfium2"] == "/fake/fast-python"
    # EXIT_SKIP on public-pypdfium2 translates cleanly to status="skipped", gate_verdict="SKIP".
    skip_rec = next(r for r in pub_recs if r["package"] == "public-pypdfium2")
    assert skip_rec["status"] == "skipped"
    assert skip_rec["gate_verdict"] == "SKIP"

    # Also verify coreml-* stays on args.python while coreai-* routes to public_python,
    # and public-tesseract stays on args.python (including FAST_SILICON_PUBLIC_PYTHON env fallback).
    spawned.clear()
    monkeypatch.setenv("FAST_SILICON_PUBLIC_PYTHON", "/fake/env-public-python")
    args_env_pub = bh.build_parser().parse_args(
        ["--python", "/fake/fast-python", "--include-public-baselines"]
    )
    bh._run_outcome_package_subprocess(
        pkg_name="fast-gemma4",
        slice_flag="hardest",
        manifest_path=manifest_p,
        extra_flags="",
        args=args_env_pub,
    )
    bh._run_outcome_package_subprocess(
        pkg_name="fast-bge-small",
        slice_flag="hardest",
        manifest_path=manifest_p,
        extra_flags="",
        args=args_env_pub,
    )
    bh._run_outcome_package_subprocess(
        pkg_name="public-tesseract",
        slice_flag="hardest",
        manifest_path=manifest_p,
        extra_flags="",
        args=args_env_pub,
    )
    py_by_pkg2 = {str(c["pkg"]): str(c["cmd"][0]) for c in spawned}  # type: ignore[index]
    assert py_by_pkg2["public-gemma4"] == "/fake/env-public-python"
    assert py_by_pkg2["coreai-gemma4"] == "/fake/env-public-python"
    assert py_by_pkg2["public-bge-small"] == "/fake/env-public-python"
    assert py_by_pkg2["coreml-bge-small"] == "/fake/fast-python"
    assert py_by_pkg2["public-tesseract"] == "/fake/fast-python"

    # 3. --abba-compare interleaved A-B-B-A schedule + extra_flags preservation + paired gate evaluation.
    spawned.clear()
    args_abba = bh.build_parser().parse_args(
        [
            "--python",
            "/fake/fast-python",
            "--abba-compare",
            "base:--kv-mode bf16",
            "cand:--kv-mode q8",
            "--abba-rounds",
            "2",
        ]
    )
    abba_recs = bh._run_outcome_package_subprocess(
        pkg_name="fast-qwen3",
        slice_flag="text-2m",
        manifest_path=manifest_p,
        extra_flags="--categories 4",
        args=args_abba,
        host_mem_gb=24.0,
    )
    assert [c["label"] for c in spawned] == ["base", "cand", "cand", "base"]
    assert spawned[0]["extra_flags"] == "--categories 4 --kv-mode bf16"
    assert spawned[1]["extra_flags"] == "--categories 4 --kv-mode q8"
    assert len(abba_recs) == 2
    rec_a, rec_b = abba_recs
    assert rec_a["config_label"] == "base" and rec_a["abba_repeats"] == 2
    assert rec_b["config_label"] == "cand" and rec_b["abba_repeats"] == 2
    assert rec_b["wall_sec"] == pytest.approx(5.0)
    assert "se_paired_vs_baseline" in rec_b
    assert rec_b["gate_verdict"] == "PASS"

    # 4. ABBA repeat-failure FAIL verdict preservation: if _aggregate_abba_records marks arm B FAIL
    #    (e.g. a failed repeat), evaluate_promotion_gates returning PASS MUST NOT overwrite gate_verdict="FAIL".
    spawned.clear()
    cand_calls = 0

    def _fake_worker_with_failed_repeat(
        cmd: list[str],
        *,
        worker_out_arg: str,
        marker: str,
        timeout_sec: int,
        cwd: Path,
        env: dict[str, str],
        skip_exit_codes: tuple[int, ...] = (),
        stderr_tail_lines: int = 20,
    ) -> dict[str, object]:
        nonlocal cand_calls
        lbl = cmd[cmd.index("--worker-label") + 1]
        if lbl == "cand":
            cand_calls += 1
            if cand_calls == 2:
                return {
                    "timed_out": False,
                    "status": "failed",
                    "returncode": 1,
                    "payload": None,
                    "stderr": "transient worker crash",
                    "stdout": "",
                    "stderr_tail": "transient worker crash",
                }
        return _fake_run_isolated_worker(
            cmd,
            worker_out_arg=worker_out_arg,
            marker=marker,
            timeout_sec=timeout_sec,
            cwd=cwd,
            env=env,
            skip_exit_codes=skip_exit_codes,
            stderr_tail_lines=stderr_tail_lines,
        )

    monkeypatch.setattr(bo, "run_isolated_json_worker", _fake_worker_with_failed_repeat)
    abba_fail_recs = bh._run_outcome_package_subprocess(
        pkg_name="fast-qwen3",
        slice_flag="text-2m",
        manifest_path=manifest_p,
        extra_flags="--categories 4",
        args=args_abba,
        host_mem_gb=24.0,
    )
    assert len(abba_fail_recs) == 2
    rec_b_fail = abba_fail_recs[1]
    assert rec_b_fail["config_label"] == "cand"
    assert rec_b_fail["gate_verdict"] == "FAIL"
    assert any("missing ABBA repeats" in str(r) for r in rec_b_fail.get("gate_reasons", []))
    assert "se_paired_vs_baseline" in rec_b_fail


def test_benchmark_hardest_main_no_dup_genrm_no_dup_gdn_and_preserves_stock_cat6_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bh = _load_script("test_bh_dedup", "benchmark_hardest.py")
    monkeypatch.setattr(bh, "_outer_gpu_lock", lambda *_a, **_kw: bh._null_ctx())
    monkeypatch.setattr(bh, "check_system_quiescence", lambda: [])
    monkeypatch.setattr(
        bh,
        "collect_env_telemetry",
        lambda: {"hw_model": "MacTest", "brand": "Apple M5", "mem_gb": 24.0},
    )
    monkeypatch.setattr(
        bh,
        "run_cpu_vpack_kernel_leg",
        lambda *, compact=False: {
            "package": "fast-shared-cpu",
            "category": 0,
            "config_label": "cpu_stub",
            "benchmark": "cpu_stub",
            "status": "ok",
            "n_items": 1,
            "objective_score_e2e": 1.0,
            "wall_sec": 0.01,
            "effective_outcome_per_sec": 100.0,
            "gate_verdict": "PASS",
        },
    )
    monkeypatch.setattr(
        bh,
        "_run_extra_script_leg",
        lambda name, cmd, *, timeout_sec: {
            "name": name,
            "status": "ok",
            "returncode": 0,
            "wall_sec": 0.01,
            "summary": "ok",
        },
    )

    calls: list[dict[str, object]] = []

    def _record_call(
        *,
        pkg_name: str,
        slice_flag: str,
        manifest_path: Path,
        extra_flags: str,
        args: object,
        host_mem_gb: float | None = None,
        expand_public_baselines: bool = True,
    ) -> list[dict[str, object]]:
        calls.append(
            {
                "pkg": pkg_name,
                "slice": slice_flag,
                "extra_flags": extra_flags,
                "expand_public_baselines": expand_public_baselines,
            }
        )
        return [
            {
                "package": pkg_name,
                "category": 4,
                "config_label": "stub",
                "benchmark": "stub",
                "status": "ok",
                "n_items": 1,
                "objective_score_e2e": 1.0,
                "wall_sec": 0.1,
                "effective_outcome_per_sec": 10.0,
                "gate_verdict": "PASS",
            }
        ]

    monkeypatch.setattr(bh, "_run_outcome_package_subprocess", _record_call)

    # 1. Default `standard`: fast-decision-models runs ONCE (no duplicate genrm),
    #    fast-qwen4 runs Cat 3+4 without --include-long-context + Rung-2 mtp/gdn/cot isolated (gdn ONCE).
    calls.clear()
    rc = bh.main(["--profile", "standard", "--cooldown-sec", "0"])
    assert rc == 0
    _ = capsys.readouterr()
    dm_calls = [c for c in calls if c["pkg"] == "fast-decision-models"]
    assert len(dm_calls) == 1, f"Duplicate fast-decision-models/genrm dispatch: {dm_calls}"
    q4_calls = [c for c in calls if c["pkg"] == "fast-qwen4"]
    q4_primary = [c for c in q4_calls if "--qwen4-suite" not in str(c["extra_flags"])]
    q4_rung2 = [c for c in q4_calls if "--qwen4-suite" in str(c["extra_flags"])]
    assert len(q4_primary) == 1
    assert "--include-long-context" not in str(q4_primary[0]["extra_flags"])
    assert [str(c["extra_flags"]).split("--qwen4-suite ")[1].split()[0] for c in q4_rung2] == [
        "mtp",
        "gdn",
        "cot",
    ]
    assert all(c["expand_public_baselines"] is False for c in q4_rung2)

    # 2. `standard --vs-stock-mlx`: STILL no duplicate genrm; BOTH fast-qwen4 and public-qwen4
    #    keep --include-long-context for paired Cat 6 stock comparison; Rung-2 skips `gdn` (keeps mtp, cot isolated).
    calls.clear()
    rc2 = bh.main(["--profile", "standard", "--vs-stock-mlx", "--cooldown-sec", "0"])
    assert rc2 == 0
    _ = capsys.readouterr()
    assert len([c for c in calls if c["pkg"] == "fast-decision-models"]) == 1
    q4_primary_vs = [
        c for c in calls if c["pkg"] == "fast-qwen4" and "--qwen4-suite" not in str(c["extra_flags"])
    ]
    pub_q4_vs = [c for c in calls if c["pkg"] == "public-qwen4"]
    q4_rung2_vs = [
        c for c in calls if c["pkg"] == "fast-qwen4" and "--qwen4-suite" in str(c["extra_flags"])
    ]
    assert len(q4_primary_vs) == 1 and "--include-long-context" in str(q4_primary_vs[0]["extra_flags"])
    assert len(pub_q4_vs) == 1 and "--include-long-context" in str(pub_q4_vs[0]["extra_flags"])
    assert [str(c["extra_flags"]).split("--qwen4-suite ")[1].split()[0] for c in q4_rung2_vs] == [
        "mtp",
        "cot",
    ]

    # 3. `qwen4-hard` vs `qwen4-hard --vs-stock-mlx`
    calls.clear()
    assert bh.main(["--qwen4-hard", "--cooldown-sec", "0"]) == 0
    _ = capsys.readouterr()
    assert "--include-long-context" not in str(calls[0]["extra_flags"])
    assert [str(c["extra_flags"]).split("--qwen4-suite ")[1].split()[0] for c in calls[1:]] == [
        "mtp",
        "gdn",
        "cot",
    ]

    calls.clear()
    assert bh.main(["--qwen4-hard", "--vs-stock-mlx", "--cooldown-sec", "0"]) == 0
    _ = capsys.readouterr()
    assert calls[0]["pkg"] == "fast-qwen4" and "--include-long-context" in str(calls[0]["extra_flags"])
    assert calls[1]["pkg"] == "public-qwen4" and "--include-long-context" in str(calls[1]["extra_flags"])
    assert [str(c["extra_flags"]).split("--qwen4-suite ")[1].split()[0] for c in calls[2:]] == [
        "mtp",
        "cot",
    ]

    # 4. Standalone genrm leg DOES run when primary ran `--backend laya-ane` or excluded fast-decision-models,
    #    and places `--backend genrm` AFTER user `--extra-args` so genrm wins.
    calls.clear()
    assert (
        bh.main(
            [
                "--packages",
                "fast-decision-models",
                "--extra-args=--backend laya-ane",
                "--include-genrm",
                "--cooldown-sec",
                "0",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    assert len(calls) == 2
    assert "--backend laya-ane" in str(calls[0]["extra_flags"])
    assert str(calls[1]["extra_flags"]).index("--backend laya-ane") < str(calls[1]["extra_flags"]).index(
        "--backend genrm"
    )
    assert calls[1]["expand_public_baselines"] is False

    # And when primary explicitly ran `--backend=genrm`, standalone genrm leg is skipped.
    calls.clear()
    assert (
        bh.main(
            [
                "--packages",
                "fast-decision-models",
                "--extra-args=--backend=genrm",
                "--include-genrm",
                "--cooldown-sec",
                "0",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    assert len(calls) == 1

    # When fast-decision-models is not in --packages, --include-genrm runs the standalone genrm leg.
    calls.clear()
    assert bh.main(["--packages", "fast-gemma4", "--include-genrm", "--cooldown-sec", "0"]) == 0
    _ = capsys.readouterr()
    assert [c["pkg"] for c in calls] == ["fast-gemma4", "fast-decision-models"]
    assert "--backend genrm" in str(calls[1]["extra_flags"])

    # 5. --include-public-baselines on standard & qwen4-hard retains --include-long-context on fast-qwen4
    #    (so expanded public-qwen4 also runs Cat 6) and skips duplicate Rung-2 `gdn`.
    for prof_args in (["--profile", "standard"], ["--qwen4-hard"]):
        calls.clear()
        assert bh.main([*prof_args, "--include-public-baselines", "--cooldown-sec", "0"]) == 0
        _ = capsys.readouterr()
        q4_pri = [c for c in calls if c["pkg"] == "fast-qwen4" and "--qwen4-suite" not in str(c["extra_flags"])]
        q4_r2 = [c for c in calls if c["pkg"] == "fast-qwen4" and "--qwen4-suite" in str(c["extra_flags"])]
        assert len(q4_pri) == 1
        assert "--include-long-context" in str(q4_pri[0]["extra_flags"])
        assert q4_pri[0]["expand_public_baselines"] is True
        assert [str(c["extra_flags"]).split("--qwen4-suite ")[1].split()[0] for c in q4_r2] == [
            "mtp",
            "cot",
        ]
        assert all(c["expand_public_baselines"] is False for c in q4_r2)

    # 6. Offline --compare stock.json containing an "ok" public-qwen4 Cat 6 record retains
    #    --include-long-context on fast-qwen4 and skips duplicate Rung-2 `gdn`.
    stock_cat6_json = tmp_path / "stock_cat6.json"
    stock_cat6_json.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "package": "public-qwen4",
                        "category": 6,
                        "benchmark": "NoLiMa+MQAR",
                        "status": "ok",
                        "n_items": 4,
                        "objective_score_e2e": 0.75,
                        "wall_sec": 30.0,
                        "effective_outcome_per_sec": 0.1,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    calls.clear()
    assert bh.main(["--qwen4-hard", "--compare", str(stock_cat6_json), "--cooldown-sec", "0"]) == 0
    _ = capsys.readouterr()
    assert calls[0]["pkg"] == "fast-qwen4" and "--include-long-context" in str(calls[0]["extra_flags"])
    assert [str(c["extra_flags"]).split("--qwen4-suite ")[1].split()[0] for c in calls[1:]] == [
        "mtp",
        "cot",
    ]

    # Negative check: --compare JSON without an "ok" public-qwen4 Cat 6 record still delegates 8K/16K to Rung-2 `gdn`.
    stock_cat4_only_json = tmp_path / "stock_cat4_only.json"
    stock_cat4_only_json.write_text(
        json.dumps(
            {
                "results": [
                    {"package": "public-qwen4", "category": 4, "benchmark": "LiquidAI+BFCL", "status": "ok"},
                    {"package": "public-qwen4", "category": 6, "benchmark": "NoLiMa+MQAR", "status": "failed"},
                ]
            }
        ),
        encoding="utf-8",
    )
    calls.clear()
    assert bh.main(["--qwen4-hard", "--compare", str(stock_cat4_only_json), "--cooldown-sec", "0"]) == 0
    _ = capsys.readouterr()
    assert "--include-long-context" not in str(calls[0]["extra_flags"])
    assert [str(c["extra_flags"]).split("--qwen4-suite ")[1].split()[0] for c in calls[1:]] == [
        "mtp",
        "gdn",
        "cot",
    ]

    # 7. --extra-args=--include-long-context on qwen4-hard skips duplicate Rung-2 `gdn`.
    calls.clear()
    assert bh.main(["--qwen4-hard", "--extra-args=--include-long-context", "--cooldown-sec", "0"]) == 0
    _ = capsys.readouterr()
    assert calls[0]["pkg"] == "fast-qwen4" and "--include-long-context" in str(calls[0]["extra_flags"])
    assert [str(c["extra_flags"]).split("--qwen4-suite ")[1].split()[0] for c in calls[1:]] == [
        "mtp",
        "cot",
    ]

    # 8. --qwen4-fast retains --include-long-context on primary fast-qwen4 and runs isolated Rung-2 `mtp` only.
    calls.clear()
    assert bh.main(["--qwen4-fast", "--cooldown-sec", "0"]) == 0
    _ = capsys.readouterr()
    assert len(calls) == 2
    assert calls[0]["pkg"] == "fast-qwen4" and "--include-long-context" in str(calls[0]["extra_flags"])
    assert "--qwen4-suite mtp" in str(calls[1]["extra_flags"])

    # 9. --long-context --include-qwen4-rung2 uses `--categories 6` on primary fast-qwen4 and skips duplicate `gdn`.
    calls.clear()
    assert bh.main(["--long-context", "--include-qwen4-rung2", "--cooldown-sec", "0"]) == 0
    _ = capsys.readouterr()
    q4_lc_pri = [c for c in calls if c["pkg"] == "fast-qwen4" and "--qwen4-suite" not in str(c["extra_flags"])]
    q4_lc_r2 = [c for c in calls if c["pkg"] == "fast-qwen4" and "--qwen4-suite" in str(c["extra_flags"])]
    assert len(q4_lc_pri) == 1 and "--categories 6" in str(q4_lc_pri[0]["extra_flags"])
    assert [str(c["extra_flags"]).split("--qwen4-suite ")[1].split()[0] for c in q4_lc_r2] == [
        "mtp",
        "cot",
    ]


def test_benchmark_hardest_record_key_disambiguation_and_stock_pairing_cpu() -> None:
    bh = _load_script("test_bh_key_disambig", "benchmark_hardest.py")

    def _rec(
        pkg: str,
        cat: int,
        bench: str,
        score: float,
        wall: float,
        diag: dict[str, object],
        label: str,
    ) -> dict[str, object]:
        return {
            "package": pkg,
            "category": cat,
            "config_label": label,
            "benchmark": bench,
            "status": "ok",
            "n_items": 4,
            "objective_score_e2e": score,
            "wall_sec": wall,
            "effective_outcome_per_sec": (4.0 / wall) * score,
            "per_item_effective_scores": [score] * 4,
            "diagnostics": diag,
            "memory_4bucket_gb": {"peak_combined_with_model_mapped_gb": 5.0},
        }

    # Cat 2: laya-ane vs genrm on identical (package, category, benchmark) must NOT collide.
    laya_b = _rec("fast-decision-models", 2, "RAGTruth+CLINC150", 0.72, 10.0, {"backend": "laya-ane"}, "laya")
    genrm_b = _rec("fast-decision-models", 2, "RAGTruth+CLINC150", 0.88, 20.0, {"backend": "genrm"}, "genrm")
    laya_c = _rec("fast-decision-models", 2, "RAGTruth+CLINC150", 0.72, 5.0, {"backend": "laya-ane"}, "laya")
    genrm_c = _rec("fast-decision-models", 2, "RAGTruth+CLINC150", 0.88, 10.0, {"backend": "genrm"}, "genrm")
    assert bh._record_key(laya_b) != bh._record_key(genrm_b)
    assert bh._record_key(laya_b) == ("fast-decision-models", 2, "RAGTruth+CLINC150", "laya-ane", None)
    assert bh._record_key(genrm_b) == ("fast-decision-models", 2, "RAGTruth+CLINC150", "genrm", None)

    # Cat 4: llg_on vs llg_off on identical (package, category, benchmark) must NOT collide.
    g4_on_b = _rec("fast-gemma4", 4, "LiquidAI+BFCL", 0.90, 12.0, {"llguidance": True}, "llg_on")
    g4_off_b = _rec("fast-gemma4", 4, "LiquidAI+BFCL", 0.65, 10.0, {"llguidance": False}, "llg_off")
    g4_on_c = _rec("fast-gemma4", 4, "LiquidAI+BFCL", 0.90, 6.0, {"llguidance": True}, "llg_on")
    g4_off_c = _rec("fast-gemma4", 4, "LiquidAI+BFCL", 0.65, 5.0, {"llguidance": False}, "llg_off")
    assert bh._record_key(g4_on_b) != bh._record_key(g4_off_b)

    # Cat 7: llguidance_enabled must disambiguate.
    c7_on_b = _rec("fast-qwen4", 7, "ExternalJSON", 0.92, 16.0, {"llguidance_enabled": True}, "c7_on")
    c7_off_b = _rec("fast-qwen4", 7, "ExternalJSON", 0.70, 16.0, {"llguidance_enabled": False}, "c7_off")
    c7_on_c = _rec("fast-qwen4", 7, "ExternalJSON", 0.92, 8.0, {"llguidance_enabled": True}, "c7_on")
    c7_off_c = _rec("fast-qwen4", 7, "ExternalJSON", 0.70, 8.0, {"llguidance_enabled": False}, "c7_off")
    assert bh._record_key(c7_on_b) == ("fast-qwen4", 7, "ExternalJSON", None, True)
    assert bh._record_key(c7_off_b) == ("fast-qwen4", 7, "ExternalJSON", None, False)

    rows = bh.compare_gauntlet_reports(
        {"results": [laya_b, genrm_b, g4_on_b, g4_off_b, c7_on_b, c7_off_b]},
        {"results": [laya_c, genrm_c, g4_on_c, g4_off_c, c7_on_c, c7_off_c]},
    )
    assert len(rows) == 6
    assert all(r["delta_score"] == 0.0 and r["wall_speedup_x"] == pytest.approx(2.0) for r in rows)

    # Stock MLX pairing: fast-gemma4 (llg_on) still pairs cleanly against stock public-gemma4 (llg_off).
    pub_g4_off = _rec("public-gemma4", 4, "LiquidAI+BFCL", 0.75, 24.0, {"llguidance": False}, "stock_g4_off")
    stock_rows = bh.compute_stock_mlx_comparisons([g4_on_c, pub_g4_off])
    assert len(stock_rows) == 1
    assert stock_rows[0]["fast_package"] == "fast-gemma4"
    assert stock_rows[0]["stock_package"] == "public-gemma4"
    assert stock_rows[0]["delta_score"] == pytest.approx(0.15)

    # Markdown renderer handles None baseline_score (ambiguous baseline match) without TypeError.
    amb_rows = bh.compare_gauntlet_reports(
        {"results": [g4_on_b, {**g4_on_b, "config_label": "llg_on_2"}]},
        {"results": [{**g4_on_c, "config_label": "other"}]},
    )
    assert len(amb_rows) == 1 and amb_rows[0]["verdict"] == "FAIL"
    md = bh.render_scorecard_markdown({"profile": "standard", "results": [], "comparisons": amb_rows})
    assert "`FAIL`" in md


def test_benchmark_hardest_include_skywork_removed_and_lock_unified_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bh = _load_script("test_bh_skywork_lock", "benchmark_hardest.py")

    # Dead --include-skywork CLI flag must be rejected as unrecognized.
    with pytest.raises(SystemExit) as excinfo:
        bh.build_parser().parse_args(["--include-skywork"])
    assert excinfo.value.code == 2
    _ = capsys.readouterr()

    assert bh.main(["--profile", "standard", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "include_skywork" not in plan

    # _outer_gpu_lock delegates to unified fast_shared.bench.gpu_validation_lock (re-entrant, sets/restores env).
    import fast_shared.bench as bench_mod

    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_PATH", raising=False)

    captured_envs: list[dict[str, str]] = []

    def _fake_extra_subproc(
        cmd: list[str],
        *,
        cwd: str,
        env: dict[str, str],
        capture_output: bool,
        text: bool,
        timeout: int,
    ) -> object:
        captured_envs.append(dict(env))

        class _Proc:
            returncode = 0
            stdout = "ok"
            stderr = ""

        return _Proc()

    monkeypatch.setattr(bh.subprocess, "run", _fake_extra_subproc)

    # 1. Custom --lock-path sets FAST_SILICON_GPU_LOCK_PATH WITHOUT setting M4_GPU_LOCK_HELD /
    #    FAST_SILICON_GPU_LOCK_HELD, and _run_extra_script_leg MUST NOT inject default-lock bypass env vars.
    custom_lock = tmp_path / "hardest_custom.lock"
    with bh._outer_gpu_lock(custom_lock) as info_outer:
        assert info_outer is not None
        assert str(custom_lock.resolve()) in bh.os.environ.get("FAST_SILICON_GPU_LOCK_PATH", "")
        assert "M4_GPU_LOCK_HELD" not in bh.os.environ
        assert "FAST_SILICON_GPU_LOCK_HELD" not in bh.os.environ
        # Nested re-entry on same custom lock path yields None without deadlocking.
        with bh._outer_gpu_lock(custom_lock) as info_inner:
            assert info_inner is None
        res_custom = bh._run_extra_script_leg("custom-extra", ["python", "x.py"], timeout_sec=10)
        assert res_custom["status"] == "ok"
    assert "FAST_SILICON_GPU_LOCK_PATH" not in bh.os.environ
    assert "M4_GPU_LOCK_HELD" not in captured_envs[-1]
    assert "FAST_SILICON_GPU_LOCK_HELD" not in captured_envs[-1]
    assert str(custom_lock.resolve()) in captured_envs[-1].get("FAST_SILICON_GPU_LOCK_PATH", "")

    # 2. Default lock path (pointed hermetically at tmp_path) sets all three lock env vars
    #    and propagates them cleanly into _run_extra_script_leg.
    default_lock = str(tmp_path / "hardest_default.lock")
    monkeypatch.setattr(bench_mod, "DEFAULT_GPU_LOCK_PATH", default_lock)
    monkeypatch.setattr(bh, "DEFAULT_GPU_LOCK_PATH", default_lock)
    monkeypatch.setattr(bh, "_LOCK_PATH", default_lock)
    with bh._outer_gpu_lock(None) as info_def:
        assert info_def is not None
        assert bh.os.environ.get("M4_GPU_LOCK_HELD") == "1"
        assert bh.os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
        assert bh.os.path.realpath(default_lock) in bh.os.environ.get("FAST_SILICON_GPU_LOCK_PATH", "")
        res_def = bh._run_extra_script_leg("default-extra", ["python", "x.py"], timeout_sec=10)
        assert res_def["status"] == "ok"
    assert "M4_GPU_LOCK_HELD" not in bh.os.environ
    assert "FAST_SILICON_GPU_LOCK_HELD" not in bh.os.environ
    assert "FAST_SILICON_GPU_LOCK_PATH" not in bh.os.environ
    assert captured_envs[-1].get("M4_GPU_LOCK_HELD") == "1"
    assert captured_envs[-1].get("FAST_SILICON_GPU_LOCK_HELD") == "1"
    assert bh.os.path.realpath(default_lock) in captured_envs[-1].get("FAST_SILICON_GPU_LOCK_PATH", "")

    # 3. Standalone _run_extra_script_leg (no FAST_SILICON_GPU_LOCK_PATH set) sets both legacy lock-held vars.
    bh._run_extra_script_leg("standalone-extra", ["python", "x.py"], timeout_sec=10)
    assert captured_envs[-1].get("M4_GPU_LOCK_HELD") == "1"
    assert captured_envs[-1].get("FAST_SILICON_GPU_LOCK_HELD") == "1"

    # 4. Legacy M4_GPU_LOCK_HELD="1" re-entry on default lock yields None without re-acquiring or deadlocking.
    monkeypatch.setenv("M4_GPU_LOCK_HELD", "1")
    with bh._outer_gpu_lock(None) as info_legacy:
        assert info_legacy is None


def test_benchmark_hardest_all_14_profiles_dry_run_cpu(
    capsys: pytest.CaptureFixture[str],
) -> None:
    bh = _load_script("test_bh_all14", "benchmark_hardest.py")
    all_profiles = (
        "standard",
        "text-2m",
        "medium-2m",
        "long-context",
        "long-context-fast",
        "ocr-hard-fast",
        "ocr-hard-full",
        "gov-ocr",
        "gov-ocr-fast",
        "qwen4-hard",
        "qwen4-fast",
        "full",
        "dev-loop",
        "showcase",
    )
    for prof in all_profiles:
        assert bh.main(["--profile", prof, "--dry-run"]) == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["dry_run"] is True
        assert plan["profile"] == prof
        expected_mode = prof if prof in ("dev-loop", "showcase") else "gauntlet"
        assert plan["mode"] == expected_mode
        assert isinstance(plan["manifest_sha256"], str) and len(plan["manifest_sha256"]) == 64
        assert plan["refresh_stock_baseline"] is False

    # Shorthand --dev-loop with flags
    assert (
        bh.main(
            [
                "--dev-loop",
                "--packages",
                "fast-qwen3,fast-gemma4",
                "--dev-layers",
                "A,B",
                "--kl-track",
                "quant",
                "--triage-order",
                "disagreement",
                "--refresh-stock-baseline",
                "--use-gpu-queue",
                "--dry-run",
            ]
        )
        == 0
    )
    p_dev = json.loads(capsys.readouterr().out)
    assert p_dev["profile"] == "dev-loop"
    assert p_dev["mode"] == "dev-loop"
    assert p_dev["manifest_profile"] == "standard"
    assert p_dev["fast_packages"] == ["fast-qwen3", "fast-gemma4"]
    assert p_dev["dev_layers"] == ["A", "B"]
    assert p_dev["kl_track"] == "quant"
    assert p_dev["triage_order"] == "disagreement"
    assert p_dev["dev_depth"] == "fast"
    assert p_dev["refresh_stock_baseline"] is True

    assert bh.main(["--dev-loop", "--packages", "fast-gemma4", "--dev-depth", "full", "--dry-run"]) == 0
    p_dev_full = json.loads(capsys.readouterr().out)
    assert p_dev_full["dev_depth"] == "full"
    assert p_dev["use_gpu_queue"] is True
    assert p_dev["needs_gpu"] is True

    # Shorthand --showcase CPU-only workload (both canonical name and numeric alias '5') sets needs_gpu=False
    for wl_arg in ("cpu_hybrid_100k", "5"):
        assert (
            bh.main(["--showcase", "--workloads", wl_arg, "--refresh-stock-baseline", "--dry-run"])
            == 0
        )
        p_sc_cpu = json.loads(capsys.readouterr().out)
        assert p_sc_cpu["profile"] == "showcase"
        assert p_sc_cpu["mode"] == "showcase"
        assert p_sc_cpu["manifest_profile"] == "standard"
        assert p_sc_cpu["workloads"] == ["cpu_hybrid_100k"]
        assert p_sc_cpu["needs_gpu"] is False
        assert p_sc_cpu["refresh_stock_baseline"] is True

    # Mixed workload containing a GPU workload requires GPU
    assert bh.main(["--showcase", "--workloads", "bulk_indexing,cpu_hybrid_100k", "--dry-run"]) == 0
    p_sc_mix = json.loads(capsys.readouterr().out)
    assert p_sc_mix["workloads"] == ["bulk_indexing", "cpu_hybrid_100k"]
    assert p_sc_mix["needs_gpu"] is True

    # P2-3: --dev-loop + --skip-heavy filtering down to empty raises clear ValueError before GPU lock
    with pytest.raises(ValueError, match="No dev-loop packages remain after applying --skip-heavy"):
        bh.main(["--dev-loop", "--packages", "fast-qwen4", "--skip-heavy", "--dry-run"])

    # P2-4: case-insensitive 'ALL' & --skip-heavy in showcase, plus empty --svg-out normalization
    assert bh.main(["--showcase", "--packages", "ALL", "--svg-out", "", "--dry-run"]) == 0
    p_sc_all = json.loads(capsys.readouterr().out)
    assert p_sc_all["showcase_packages"] is None
    assert p_sc_all["svg_out"] is None

    assert bh.main(["--showcase", "--packages", "fast-qwen3,fast-qwen4", "--skip-heavy", "--dry-run"]) == 0
    p_sc_sh = json.loads(capsys.readouterr().out)
    assert p_sc_sh["showcase_packages"] == ["fast-qwen3"]

    assert bh.main(["--showcase", "--skip-heavy", "--dry-run"]) == 0
    p_sc_sh_def = json.loads(capsys.readouterr().out)
    assert p_sc_sh_def["showcase_packages"] is not None
    assert "fast-qwen4" not in p_sc_sh_def["showcase_packages"]
    assert "fast-gpt-oss" not in p_sc_sh_def["showcase_packages"]
    assert "fast-qwen3" in p_sc_sh_def["showcase_packages"]

    with pytest.raises(ValueError, match="No showcase packages remain after applying --skip-heavy"):
        bh.main(["--showcase", "--packages", "fast-qwen4", "--skip-heavy", "--dry-run"])


def test_benchmark_hardest_dev_loop_dispatch_and_exit_codes_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import bench_lib.dev_loop as dl  # type: ignore[import-not-found]

    bh = _load_script("test_bh_dev_dispatch", "benchmark_hardest.py")
    real_sig = inspect.signature(dl.run_dev_loop)

    lock_calls: list[dict[str, Any]] = []
    swap_delta_holder = {"delta": 0.0}

    @contextmanager
    def _fake_lock(
        lock_path: object = None,
        *,
        min_free_mem_gib: float | None = None,
        use_queue: bool = False,
        est_sec: float = 60.0,
    ) -> Iterator[dict[str, Any]]:
        lock_calls.append(
            {
                "lock_path": lock_path,
                "min_free_mem_gib": min_free_mem_gib,
                "use_queue": use_queue,
                "est_sec": est_sec,
            }
        )
        info: dict[str, Any] = {
            "label": "benchmark_hardest",
            "lock_path": str(lock_path or "/tmp/test.lock"),
            "wait_s": 0.01,
            "hold_s": 0.0,
            "swap_start_mib": 100.0,
            "swap_end_mib": 100.0,
            "swap_delta_mib": 0.0,
            "finalized": False,
        }
        try:
            yield info
        finally:
            info["hold_s"] = 1.25
            info["swap_end_mib"] = round(100.0 + swap_delta_holder["delta"], 2)
            info["swap_delta_mib"] = round(swap_delta_holder["delta"], 2)
            info["finalized"] = True

    monkeypatch.setattr(bh, "_outer_gpu_lock", _fake_lock)
    monkeypatch.setattr(bh, "check_system_quiescence", lambda: [])
    monkeypatch.setattr(bh, "host_phys_memory_gib", lambda default=0.0: 24.0)

    def _forbid_collect_env() -> dict[str, Any]:
        raise AssertionError("collect_env_telemetry() must NOT be called in dev-loop mode")

    monkeypatch.setattr(bh, "collect_env_telemetry", _forbid_collect_env)

    captured_calls: list[dict[str, Any]] = []
    verdict_holder = {"verdict": "PASS"}

    def _fake_run_dev_loop(*args: Any, **kwargs: Any) -> dict[str, Any]:
        # Verify 100% verbatim signature compatibility against real bench_lib.dev_loop.run_dev_loop
        bound = real_sig.bind(*args, **kwargs)
        captured_calls.append(dict(bound.arguments))
        pkgs = list(kwargs.get("packages") or ("fast-qwen3",))
        return {
            "schema_version": "dev_loop_receipt.v1",
            "dry_run": False,
            "gating": kwargs.get("triage_order", "exchangeable") == "exchangeable",
            "track": kwargs.get("track", "auto"),
            "triage_order": kwargs.get("triage_order", "exchangeable"),
            "layers": list(kwargs.get("layers", ("A", "B", "C"))),
            "host": {"brand": "Apple M5", "mem_gb": 24.0},
            "total_wall_sec": 12.34,
            "lock_sha256": "a" * 64,
            "verdict": verdict_holder["verdict"],
            "packages": [
                {
                    "package": pkgs[0],
                    "isolation_mode": "single",
                    "budget_sec": 60.0,
                    "wall_sec": 12.34,
                    "swap_delta_mib": 0.0,
                    "verdict": verdict_holder["verdict"],
                    "layers": {
                        "A": {"verdict": verdict_holder["verdict"]},
                        "B": {"verdict": "PASS"},
                    },
                }
            ],
        }

    monkeypatch.setattr(dl, "run_dev_loop", _fake_run_dev_loop)

    # 1. Env FAST_SILICON_PUBLIC_PYTHON + nested nonexistent parent dirs + finalized SwapWindowInfo backfill
    monkeypatch.setenv("FAST_SILICON_PUBLIC_PYTHON", "/env/public-python")
    swap_delta_holder["delta"] = 14.5
    json_out = tmp_path / "nested" / "sub" / "dev_pass.json"
    md_out = tmp_path / "md_nested" / "sub" / "dev_pass.md"
    pplx_dir = tmp_path / "pplx_mlx"
    rc = bh.main(
        [
            "--dev-loop",
            "--packages",
            "fast-qwen3",
            "--dev-layers",
            "A,B",
            "--kl-track",
            "quant",
            "--triage-order",
            "disagreement",
            "--refresh-stock-baseline",
            "--pplx-mlx-path",
            str(pplx_dir),
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
            "--use-gpu-queue",
        ]
    )
    assert rc == 0
    stdout_txt = capsys.readouterr().out
    assert "fast-qwen3" in stdout_txt
    assert len(lock_calls) == 1
    assert lock_calls[0]["use_queue"] is True
    assert lock_calls[0]["est_sec"] == 60.0
    assert len(captured_calls) == 1
    kw = captured_calls[0]
    assert kw["packages"] == ["fast-qwen3"]
    assert kw["layers"] == ["A", "B"]
    assert kw["track"] == "quant"
    assert kw["triage_order"] == "disagreement"
    assert kw["dev_depth"] == "fast"
    assert kw["refresh_stock_baseline"] is True
    assert kw["public_python"] == "/env/public-python"
    assert kw["pplx_mlx_path"] == str(pplx_dir)
    assert kw["host_mem_gb"] == 24.0
    assert kw["use_queue"] is True
    assert kw["dry_run"] is False
    assert kw["advisory_gates"] is False
    # P1-2: benchmark_hardest defers writing until AFTER _outer_gpu_lock finalizes SwapWindowInfo
    assert kw["output"] is None
    assert kw["markdown_out"] is None
    assert json_out.is_file()
    written_receipt = json.loads(json_out.read_text(encoding="utf-8"))
    assert written_receipt["verdict"] == "PASS"
    assert written_receipt["lock_swap_window"]["finalized"] is True
    assert written_receipt["lock_swap_window"]["swap_delta_mib"] == 14.5
    assert written_receipt["packages"][0]["swap_delta_mib"] == 14.5
    assert written_receipt["packages"][0]["swap_ok"] is False
    assert md_out.is_file() and "fast-qwen3" in md_out.read_text(encoding="utf-8")

    # 2. Heavy package uses est_sec=120.0; empty-string --json-out/--markdown-out never raises IsADirectoryError
    swap_delta_holder["delta"] = 0.0
    assert (
        bh.main(
            [
                "--dev-loop",
                "--packages",
                "fast-qwen4",
                "--dev-depth",
                "full",
                "--public-python",
                "/cli/public-python",
                "--json-out",
                "",
                "--markdown-out",
                "",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    assert captured_calls[-1]["public_python"] == "/cli/public-python"
    assert captured_calls[-1]["dev_depth"] == "full"
    assert lock_calls[-1]["use_queue"] is False
    assert lock_calls[-1]["est_sec"] == 120.0

    # 3. Non-failing verdicts (WARN, NO_BASELINE, TRIAGE_ONLY) -> 0; strict KILL/FAIL -> 1; --advisory-gates -> 0
    for ok_verdict in ("WARN", "NO_BASELINE", "TRIAGE_ONLY"):
        verdict_holder["verdict"] = ok_verdict
        assert bh.main(["--dev-loop", "--packages", "fast-qwen3"]) == 0
        _ = capsys.readouterr()

    for bad_verdict in ("KILL", "FAIL"):
        verdict_holder["verdict"] = bad_verdict
        assert bh.main(["--dev-loop", "--packages", "fast-qwen3"]) == 1
        _ = capsys.readouterr()
        assert bh.main(["--dev-loop", "--packages", "fast-qwen3", "--advisory-gates"]) == 0
        _ = capsys.readouterr()
        assert captured_calls[-1]["advisory_gates"] is True


def test_benchmark_hardest_showcase_dispatch_and_exit_codes_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import bench_lib.showcase as sc  # type: ignore[import-not-found]

    bh = _load_script("test_bh_sc_dispatch", "benchmark_hardest.py")
    real_sig = inspect.signature(sc.run_showcase)

    lock_calls: list[dict[str, Any]] = []
    swap_delta_holder = {"delta": 2.5}

    @contextmanager
    def _fake_lock(
        lock_path: object = None,
        *,
        min_free_mem_gib: float | None = None,
        use_queue: bool = False,
        est_sec: float = 60.0,
    ) -> Iterator[dict[str, Any]]:
        lock_calls.append(
            {
                "lock_path": lock_path,
                "min_free_mem_gib": min_free_mem_gib,
                "use_queue": use_queue,
                "est_sec": est_sec,
            }
        )
        info: dict[str, Any] = {
            "label": "benchmark_hardest",
            "lock_path": str(lock_path or "/tmp/test.lock"),
            "wait_s": 0.02,
            "hold_s": 0.0,
            "swap_start_mib": 50.0,
            "swap_end_mib": 50.0,
            "swap_delta_mib": 0.0,
            "finalized": False,
        }
        try:
            yield info
        finally:
            info["hold_s"] = 3.5
            info["swap_end_mib"] = round(50.0 + swap_delta_holder["delta"], 2)
            info["swap_delta_mib"] = round(swap_delta_holder["delta"], 2)
            info["finalized"] = True

    quiescence_holder = {"warnings": []}
    monkeypatch.setattr(bh, "_outer_gpu_lock", _fake_lock)
    monkeypatch.setattr(bh, "check_system_quiescence", lambda: list(quiescence_holder["warnings"]))
    monkeypatch.setattr(bh, "host_phys_memory_gib", lambda default=0.0: 24.0)

    def _forbid_collect_env() -> dict[str, Any]:
        raise AssertionError("collect_env_telemetry() must NOT be called in showcase mode")

    monkeypatch.setattr(bh, "collect_env_telemetry", _forbid_collect_env)

    captured_calls: list[dict[str, Any]] = []
    passed_holder = {"passed": True}

    def _fake_run_showcase(*args: Any, **kwargs: Any) -> dict[str, Any]:
        # Verify 100% verbatim signature compatibility against real bench_lib.showcase.run_showcase
        bound = real_sig.bind(*args, **kwargs)
        captured_calls.append(dict(bound.arguments))
        return {
            "schema_version": 1,
            "suite": "fast_silicon_showcase_5w",
            "dry_run": False,
            "smoke": bool(kwargs.get("smoke", False)),
            "stock_mlx_only": bool(kwargs.get("stock_mlx_only", False)),
            "selected_workloads": list(kwargs.get("workloads") or ()),
            "host": {"chip": "Apple M5", "mem_gb": 24.0, "system": "Darwin", "machine": "arm64"},
            "wall_sec": 3.5,
            "swap_window": None,
            "workloads": {},
            "gate_summary": {
                "passed": passed_holder["passed"],
                "advisory": bool(kwargs.get("advisory_gates", False)),
                "failures": [] if passed_holder["passed"] else ["bulk_indexing:swap_delta_mib=12.0"],
                "warnings": [],
            },
        }

    monkeypatch.setattr(sc, "run_showcase", _fake_run_showcase)

    # 1. GPU showcase with full flags + nested nonexistent parent dirs + finalized SwapWindowInfo backfill
    monkeypatch.setenv("FAST_SILICON_PUBLIC_PYTHON", "/env/sc-public-python")
    json_out = tmp_path / "deep" / "json" / "showcase.json"
    md_out = tmp_path / "deep" / "md" / "showcase.md"
    svg_out = tmp_path / "deep" / "svg" / "showcase.svg"
    cmp_path = tmp_path / "baseline_showcase.json"
    pplx_dir = tmp_path / "pplx_mlx"
    rc = bh.main(
        [
            "--showcase",
            "--workloads",
            "bulk_indexing,shared_prefix_etl",
            "--packages",
            "fast-qwen3,fast-bge-small",
            "--stock-mlx-only",
            "--refresh-stock-baseline",
            "--compare",
            str(cmp_path),
            "--pplx-mlx-path",
            str(pplx_dir),
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
            "--svg-out",
            str(svg_out),
            "--use-gpu-queue",
            "--timeout-sec",
            "321",
        ]
    )
    assert rc == 0
    stdout_txt = capsys.readouterr().out
    assert "fast-silicon 5-Workload Showcase Summary" in stdout_txt
    assert len(lock_calls) == 1
    assert lock_calls[0]["use_queue"] is True
    assert lock_calls[0]["est_sec"] == 600.0
    assert len(captured_calls) == 1
    kw = captured_calls[0]
    assert kw["workloads"] == ["bulk_indexing", "shared_prefix_etl"]
    assert kw["packages"] == ["fast-qwen3", "fast-bge-small"]
    assert kw["stock_mlx_only"] is True
    assert kw["refresh_stock_baseline"] is True
    assert kw["compare_path"] == str(cmp_path)
    assert kw["public_python"] == "/env/sc-public-python"
    assert kw["pplx_mlx_path"] == str(pplx_dir)
    assert kw["advisory_gates"] is False
    assert kw["use_queue"] is True
    assert kw["timeout_sec"] == 321.0
    assert json_out.is_file()
    written_report = json.loads(json_out.read_text(encoding="utf-8"))
    assert written_report["suite"] == "fast_silicon_showcase_5w"
    assert written_report["swap_window"]["finalized"] is True
    assert written_report["swap_window"]["swap_delta_mib"] == 2.5
    assert md_out.is_file() and "Showcase Summary" in md_out.read_text(encoding="utf-8")
    assert svg_out.is_file() and "<svg" in svg_out.read_text(encoding="utf-8")

    # 2. Strict gate failure -> exit 1; --advisory-gates -> exit 0; empty output paths safe
    passed_holder["passed"] = False
    assert bh.main(["--showcase", "--workloads", "bulk_indexing", "--json-out", "", "--markdown-out", "", "--svg-out", ""]) == 1
    _ = capsys.readouterr()
    assert lock_calls[-1]["use_queue"] is False
    assert bh.main(["--showcase", "--workloads", "bulk_indexing", "--advisory-gates"]) == 0
    _ = capsys.readouterr()
    assert captured_calls[-1]["advisory_gates"] is True

    # 3. CPU-only showcase (`cpu_hybrid_100k` or alias `5`) skips GPU lock AND ignores quiescence contenders
    passed_holder["passed"] = True
    quiescence_holder["warnings"] = ["contender-proc (pid 9999)"]
    lock_calls.clear()
    for wl_arg in ("cpu_hybrid_100k", "5"):
        assert bh.main(["--showcase", "--workloads", wl_arg]) == 0
        _ = capsys.readouterr()
        assert captured_calls[-1]["workloads"] == ["cpu_hybrid_100k"]
    assert lock_calls == []


def test_benchmark_hardest_mlx_free_dev_loop_showcase_and_live_cpu_hybrid_cpu(
    tmp_path: Path,
) -> None:
    """P0-1 regression: fresh-subprocess unmocked dry-run & live workload 5 stay 100% MLX-free."""
    env = dict(os.environ)
    src_paths = [str(_REPO_ROOT / "packages" / "fast-shared" / "src"), str(_SCRIPTS_DIR)]
    env["PYTHONPATH"] = os.pathsep.join(src_paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    out_json = tmp_path / "live_sub" / "nested" / "w5.json"
    out_md = tmp_path / "live_sub" / "nested" / "w5.md"
    out_svg = tmp_path / "live_sub" / "nested" / "w5.svg"
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import benchmark_hardest as bh\n"
        "assert bh.main(['--showcase', '--workloads', '5', '--dry-run']) == 0\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, "
        "[m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')]\n"
        "assert bh.main(['--dev-loop', '--dry-run']) == 0\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, "
        "[m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')]\n"
        "rc = bh.main([\n"
        "    '--showcase', '--workloads', '5', '--smoke',\n"
        f"    '--json-out', {str(out_json)!r},\n"
        f"    '--markdown-out', {str(out_md)!r},\n"
        f"    '--svg-out', {str(out_svg)!r},\n"
        "])\n"
        "assert rc == 0, f'live workload 5 showcase returned {rc}'\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, "
        "[m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')]\n"
        f"rep = json.loads(Path({str(out_json)!r}).read_text(encoding='utf-8'))\n"
        "assert rep['selected_workloads'] == ['cpu_hybrid_100k']\n"
        "assert rep['workloads']['cpu_hybrid_100k']['gpu_ram_gb'] == 0.0\n"
        f"assert '<svg' in Path({str(out_svg)!r}).read_text(encoding='utf-8')\n"
        f"assert 'Showcase Summary' in Path({str(out_md)!r}).read_text(encoding='utf-8')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_worker_single_dashed_extra_flags_and_json_extra_leg_summary_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 3B.2 regression: single-token dashed --worker-extra-flags parses cleanly and JSON extra-leg errors surface failed checks."""
    from types import SimpleNamespace

    bo = _load_script("test_bo_dashed_flags", "benchmark_outcomes.py")
    bh = _load_script("test_bh_dashed_flags", "benchmark_hardest.py")

    # 1. _spawn_isolated_worker uses --worker-extra-flags=<val> so argparse accepts "--include-long-context".
    captured_cmds: list[list[str]] = []

    def _fake_isolated_worker(cmd: list[str], **_kw: Any) -> dict[str, Any]:
        captured_cmds.append(list(cmd))
        return {"status": "ok", "timed_out": False, "returncode": 0, "payload": {"records": []}, "wall_sec": 0.1}

    monkeypatch.setattr(bo, "run_isolated_json_worker", _fake_isolated_worker)
    worker_ns = SimpleNamespace(
        tier="tier1",
        lockfile=None,
        cache_dir=None,
        local_files_only=True,
        max_items=None,
        smoke=False,
        include_unconstrained_baseline=False,
        no_wired_limit=False,
        openai_url=None,
        openai_model=None,
        coreai_python=None,
        pplx_mlx_path=None,
        max_coarse_tokens=None,
        slice="standard",
        gauntlet_manifest=None,
        timeout_sec=60,
    )
    bo._spawn_isolated_worker(
        python_exe=sys.executable,
        pkg_name="fast-qwen4",
        label="test_q4",
        extra_flags="--include-long-context",
        args=worker_ns,
    )
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--worker-extra-flags=--include-long-context" in cmd
    # Verify real benchmark_outcomes parser accepts the exact spawned _worker argv!
    parsed = bo.build_parser().parse_args(cmd[2:])
    assert parsed.worker_extra_flags == "--include-long-context"

    # 2. _run_extra_script_leg extracts failed acceptance keys from JSON stdout instead of trailing "}".
    class _FakeProc:
        returncode = 1
        stdout = json.dumps(
            {"acceptance": {"b1_parity": True, "prefill_5k_tok_s": False, "zero_swap": False}},
            indent=2,
        )
        stderr = ""

    monkeypatch.setattr(bh.subprocess, "run", lambda *_a, **_kw: _FakeProc())
    leg = bh._run_extra_script_leg("qwen4-hw-gate", ["python", "gate.py"], timeout_sec=60)
    assert leg["status"] == "failed"
    assert "prefill_5k_tok_s" in leg["summary"]
    assert "zero_swap" in leg["summary"]
    assert leg["summary"] != "}"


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
    monkeypatch.setattr(bh, "_collect_env_telemetry_no_mlx", lambda **_kw: dict(fake_env))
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
    bo = _load_script("test_bo_roofline_edges", "benchmark_outcomes.py")
    monkeypatch.setitem(sys.modules, "benchmark_outcomes", bo)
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

    # 4. P2-2 & P1-2: Multi-record single-hop _run_outcome_package_subprocess routes top-level warnings by package & guards malformed existing.
    child_payload = {
        "records": [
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

    def _fake_isolated_worker(*_a: object, **_kw: object) -> dict[str, object]:
        return {
            "timed_out": False,
            "status": "ok",
            "returncode": 0,
            "payload": json.loads(json.dumps(child_payload)),
            "stderr": "",
            "stdout": "",
            "stderr_tail": "",
        }

    monkeypatch.setattr(bo, "run_isolated_json_worker", _fake_isolated_worker)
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
