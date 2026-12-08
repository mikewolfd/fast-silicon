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
