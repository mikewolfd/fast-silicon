"""CPU unit tests for Wave 2 Stream 2C — 5-Workload Showcase Suite & 100K CPU Hybrid Search."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_FAST_SHARED_SRC = _REPO_ROOT / "packages" / "fast-shared" / "src"
for _p in (_FAST_SHARED_SRC, _SCRIPTS_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_cpu_hybrid_100k as cpu_hybrid  # type: ignore[import-not-found]
from bench_lib import showcase  # type: ignore[import-not-found]
from bench_lib.stock_cache import lookup_stock_baseline, store_stock_baseline  # type: ignore[import-not-found]


def _makefile_leak_patterns() -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Parse ``LEAK_PATTERN`` and ``LEAK_HOME_PATTERN`` from Makefile so this test holds zero literal hits."""
    mk = (_REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    vals = dict(re.findall(r"^(LEAK_[A-Z_]+) := (.*)$", mk, re.M))
    return re.compile(vals["LEAK_PATTERN"], re.I), re.compile(vals["LEAK_HOME_PATTERN"], re.I)


def _load_script(name: str, filename: str) -> ModuleType:
    path = _SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Zero-MLX eager import isolation (fresh subprocesses)
# ---------------------------------------------------------------------------


def test_showcase_and_cpu_hybrid_zero_mlx_eager_import_cpu() -> None:
    env = dict(os.environ)
    src_paths = [str(_FAST_SHARED_SRC), str(_SCRIPTS_DIR)]
    env["PYTHONPATH"] = os.pathsep.join(src_paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    code = (
        "import sys\n"
        "for m in ('mlx', 'mlx.core', 'torch', 'scipy'):\n"
        "    sys.modules[m] = None\n"
        "import bench_lib.showcase\n"
        "import bench_cpu_hybrid_100k\n"
        "import _outcome_public_backends\n"
        "bad = [k for k, v in sys.modules.items() if v is not None and "
        "(k in ('mlx', 'torch', 'scipy') or k.startswith(('mlx.', 'torch.', 'scipy.')))]\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr or res.stdout


# ---------------------------------------------------------------------------
# 2. Pinned leak-clean Showcase configs (ETL 128 + Mixed PDF)
# ---------------------------------------------------------------------------


def test_showcase_128_public_etl_config_integrity_and_leak_clean_cpu() -> None:
    leak_re, home_re = _makefile_leak_patterns()
    cfg_path = _REPO_ROOT / "configs" / "showcase_128_public_etl.json"
    raw_text = cfg_path.read_text(encoding="utf-8")
    assert leak_re.search(raw_text) is None, f"LEAK_PATTERN hit in {cfg_path}"
    assert home_re.search(raw_text) is None, f"LEAK_HOME_PATTERN hit in {cfg_path}"

    doc, sha = showcase.load_showcase_etl_manifest(cfg_path)
    assert len(sha) == 64
    items = doc["items"]
    assert len(items) == 128
    assert len({it["id"] for it in items}) == 128

    by_ds: dict[str, int] = {}
    for it in items:
        by_ds[it["dataset"]] = by_ds.get(it["dataset"], 0) + 1
        # ID-referenced only: zero embedded raw prose and zero absolute/home paths.
        assert "text" not in it and "document" not in it and "content" not in it
        rel = str(it["cache_rel_path"])
        assert not rel.startswith("/") and ".." not in rel

    assert by_ds == {
        "olmocr_bench": 41,
        "us_gov_ocr": 21,
        "legalbench_rag": 50,
        "liquidai_extraction": 16,
    }
    schema = doc["shared_json_schema"]
    assert len(schema["properties"]) == 15
    assert len(schema["required"]) == 15
    assert doc["json_formatting"]["compact_separators_forbidden"] is True
    assert doc["json_formatting"]["key_separator"] == ": "
    assert doc["json_formatting"]["item_separator"] == ", "


def test_showcase_mixed_pdf_config_integrity_and_leak_clean_cpu() -> None:
    leak_re, home_re = _makefile_leak_patterns()
    cfg_path = _REPO_ROOT / "configs" / "showcase_mixed_pdf.json"
    raw_text = cfg_path.read_text(encoding="utf-8")
    assert leak_re.search(raw_text) is None, f"LEAK_PATTERN hit in {cfg_path}"
    assert home_re.search(raw_text) is None, f"LEAK_HOME_PATTERN hit in {cfg_path}"

    doc, sha = showcase.load_showcase_mixed_pdf_manifest(cfg_path)
    assert len(sha) == 64
    olm = doc["olmocr_bench_items"]
    gov = doc["us_gov_ocr_items"]
    assert len(olm) == 42
    assert sum(1 for x in olm if x["expected_route"] == "native_text") == 31
    assert sum(1 for x in olm if x["expected_route"] == "ocr") == 11
    assert len(gov) == 21
    assert sum(1 for x in gov if x["modality"] == "pdf_native") == 17
    assert sum(1 for x in gov if x["modality"] == "image_scan") == 4
    for entry in olm + gov:
        rel = str(entry["cache_rel_path"])
        assert not rel.startswith("/") and ".." not in rel


# ---------------------------------------------------------------------------
# 3. Workload 1: Per-context-length LongEmbed enforcement (no cross-length pooling)
# ---------------------------------------------------------------------------


def test_longembed_per_length_enforcement_no_cross_pooling_cpu() -> None:
    specs = showcase.build_longembed_per_length_specs((4096, 8192, 16384, 32768))
    assert len(specs) == 4
    for spec, expected_len in zip(specs, (4096, 8192, 16384, 32768)):
        assert spec["context_lengths"] == [expected_len]
        assert spec["pooled"] is False

    seen_calls: list[list[int]] = []

    def _clean_loader(subset: str, *, context_lengths: list[int], **_kw: Any) -> dict[str, Any]:
        assert subset == "passkey"
        assert len(context_lengths) == 1
        seen_calls.append(list(context_lengths))
        L = context_lengths[0]
        return {
            "subset": subset,
            "corpus": {f"d_{L}": f"doc {L}"},
            "queries": {f"q_{L}": f"query {L}"},
            "query_context_lengths": {f"q_{L}": L},
            "qrels": {f"q_{L}": {f"d_{L}": 1.0}},
        }

    packs = showcase.load_longembed_per_length(
        "passkey",
        context_lengths=(4096, 8192, 16384, 32768),
        loader_fn=_clean_loader,
    )
    assert seen_calls == [[4096], [8192], [16384], [32768]]
    assert sorted(packs.keys()) == [4096, 8192, 16384, 32768]

    def _pooled_buggy_loader(subset: str, *, context_lengths: list[int], **_kw: Any) -> dict[str, Any]:
        return {
            "subset": subset,
            "corpus": {"d1": "a", "d2": "b"},
            "queries": {"q1": "x", "q2": "y"},
            "query_context_lengths": {"q1": 4096, "q2": 8192},
            "qrels": {},
        }

    with pytest.raises(ValueError, match="Cross-length pooling violation"):
        showcase.load_longembed_per_length(
            "passkey",
            context_lengths=(4096,),
            loader_fn=_pooled_buggy_loader,
        )


# ---------------------------------------------------------------------------
# 4. Workload 2: Attribution ladder, stock_cache decode_mode separation & ETL scoring
# ---------------------------------------------------------------------------


def test_workload2_attribution_ladder_and_stock_cache_mode_separation_cpu(tmp_path: Path) -> None:
    ladder = showcase.compute_attribution_ladder(
        stock_vanilla={"wall_sec": 120.0, "valid_and_accurate_docs_per_min": 40.0, "grounded_accuracy": 0.72},
        stock_length_sorted={"wall_sec": 80.0, "valid_and_accurate_docs_per_min": 60.0, "grounded_accuracy": 0.75},
        fast_arm={"wall_sec": 20.0, "valid_and_accurate_docs_per_min": 280.0, "grounded_accuracy": 0.91},
    )
    assert ladder["ladder_order"] == ["stock_vanilla", "stock_length_sorted", "fast"]
    assert ladder["length_sort_speedup_x"] == pytest.approx(1.5)
    assert ladder["fast_over_sorted_speedup_x"] == pytest.approx(4.0)
    assert ladder["total_speedup_x"] == pytest.approx(6.0)
    assert ladder["valid_accurate_docs_per_min"]["fast_vs_vanilla_x"] == pytest.approx(7.0)
    assert ladder["quality_delta_fast_vs_sorted"] == pytest.approx(0.16)

    # Stock cache keys MUST separate free_decode vs matched_length and different max_tokens cleanly!
    host_meta = {
        "chip": "Apple M5",
        "mem_gb": 24.0,
        "macos_ver": "27.2.1",
        "mlx_ver": "0.32.5",
        "omlx_patched": False,
        "backend_pkg_ver": "mlx-lm==0.32.2",
    }
    key_free = showcase.build_showcase_stock_cache_key(
        stock_pkg="public-qwen3.5",
        base_manifest_sha="abc123",
        lock_sha="lock1",
        workload="shared_prefix_etl",
        length_sorted=True,
        batch_size=32,
        decode_mode="free_decode",
        max_tokens=512,
        host_meta=host_meta,
        model_snapshot_sha="snap1",
        omlx_patched=False,
        backend_pkg_ver="mlx-lm==0.32.2",
    )
    key_matched = showcase.build_showcase_stock_cache_key(
        stock_pkg="public-qwen3.5",
        base_manifest_sha="abc123",
        lock_sha="lock1",
        workload="shared_prefix_etl",
        length_sorted=True,
        batch_size=32,
        decode_mode="matched_length",
        max_tokens=256,
        host_meta=host_meta,
        model_snapshot_sha="snap1",
        omlx_patched=False,
        backend_pkg_ver="mlx-lm==0.32.2",
    )
    key_free_256 = showcase.build_showcase_stock_cache_key(
        stock_pkg="public-qwen3.5",
        base_manifest_sha="abc123",
        lock_sha="lock1",
        workload="shared_prefix_etl",
        length_sorted=True,
        batch_size=32,
        decode_mode="free_decode",
        max_tokens=256,
        host_meta=host_meta,
        model_snapshot_sha="snap1",
        omlx_patched=False,
        backend_pkg_ver="mlx-lm==0.32.2",
    )
    assert key_free.manifest_sha != key_matched.manifest_sha
    assert key_free.manifest_sha != key_free_256.manifest_sha
    assert key_matched.manifest_sha != key_free_256.manifest_sha
    assert len({key_free.digest(), key_matched.digest(), key_free_256.digest()}) == 3

    local_cache = tmp_path / "stock_cache"
    store_stock_baseline(key_free, {"mode": "free_decode", "tok_per_sec": 110.0}, local_cache_dir=local_cache)
    store_stock_baseline(key_matched, {"mode": "matched_length", "tok_per_sec": 145.0}, local_cache_dir=local_cache)
    hit_free = lookup_stock_baseline(key_free, local_cache_dir=local_cache, committed_baselines_dir=tmp_path / "none")
    hit_matched = lookup_stock_baseline(key_matched, local_cache_dir=local_cache, committed_baselines_dir=tmp_path / "none")
    assert hit_free is not None and hit_free["payload"]["mode"] == "free_decode"
    assert hit_matched is not None and hit_matched["payload"]["mode"] == "matched_length"


def test_workload2_etl_scoring_inflation_ratio_and_repeat_loops_cpu() -> None:
    doc, _ = showcase.load_showcase_etl_manifest()
    schema = doc["shared_json_schema"]

    valid_grounded = json.dumps(
        {
            "document_title": "Alpha Services Agreement",
            "document_category": "legal_contract",
            "language_code": "en",
            "primary_entity": "Alpha Corp",
            "secondary_entities": ["Beta Holdings"],
            "effective_or_issue_date": "2026-04-01",
            "document_identifiers": ["AG-2026-01"],
            "jurisdiction_or_venue": "Delaware",
            "key_monetary_amounts": [{"label": "Cap", "amount": 50000.0, "currency": "USD"}],
            "key_dates": [{"event": "Start", "date": "2026-04-01"}],
            "has_tabular_data": False,
            "has_mathematical_notation": False,
            "key_obligations_or_findings": ["Deliver monthly audit logs."],
            "evidence_quotes": ["Alpha Corp enters this Alpha Services Agreement with Beta Holdings."],
            "extraction_confidence": "high",
        },
        indent=2,
    )
    looping_bad = " ".join(["repeat phrase loop cycle"] * 25)
    invalid_json = "{not valid json"

    src_1 = (
        "Alpha Services Agreement (AG-2026-01), effective 2026-04-01 in Delaware. "
        "Alpha Corp enters this Alpha Services Agreement with Beta Holdings. Cap USD 50,000."
    )
    scored = showcase.score_etl_outputs(
        [valid_grounded, looping_bad, invalid_json],
        [src_1, src_1, src_1],
        schema,
        wall_sec=30.0,
        token_counts=[120, 240, 90],
        reference_token_counts=[100, 100, 100],
        finish_reasons=["stop", "length", "stop"],
        max_tokens=512,
    )
    assert scored["n_docs"] == 3
    assert scored["valid_schema_rate"] == pytest.approx(1.0 / 3.0, abs=1e-3)
    assert scored["valid_and_accurate_docs"] == 1
    assert scored["valid_and_accurate_docs_per_min"] == pytest.approx(2.0)
    assert scored["repeat_loop_count"] == 1
    assert scored["output_token_inflation_ratio"] == pytest.approx(450.0 / 300.0)
    assert scored["per_item_effective_scores"][0] == pytest.approx(1.0)
    assert scored["per_item_effective_scores"][1] == 0.0
    assert scored["per_item_effective_scores"][2] == 0.0


# ---------------------------------------------------------------------------
# 5. Workload 4: Strict Capacity-Cliff Status Enum Classification
# ---------------------------------------------------------------------------


def test_capacity_cliff_status_enum_and_ladder_summary_cpu() -> None:
    assert showcase.CAPACITY_CLIFF_STATUSES == ("OK", "SWAP_CLIFF", "GUARD_TRIP", "METAL_OOM", "SIGKILL_OOM")
    assert showcase.classify_capacity_cliff_status(returncode=0, payload={"status": "ok"}, swap_delta_mib=0.0) == "OK"
    assert (
        showcase.classify_capacity_cliff_status(returncode=0, payload={"status": "ok"}, swap_delta_mib=12.5)
        == "SWAP_CLIFF"
    )
    assert (
        showcase.classify_capacity_cliff_status(
            returncode=0, payload={"status": "ok", "guard_tripped": True}, swap_delta_mib=0.0
        )
        == "GUARD_TRIP"
    )
    assert (
        showcase.classify_capacity_cliff_status(
            returncode=1, stderr="InsufficientUmaHeadroomError: free memory below floor"
        )
        == "GUARD_TRIP"
    )
    assert (
        showcase.classify_capacity_cliff_status(
            returncode=1,
            stderr="RuntimeError: [metal] kIOGPUCommandBufferCallbackErrorOutOfMemory",
        )
        == "METAL_OOM"
    )
    assert showcase.classify_capacity_cliff_status(returncode=-9, stderr="") == "SIGKILL_OOM"
    assert showcase.classify_capacity_cliff_status(returncode=137, stderr="Killed: 9") == "SIGKILL_OOM"

    summary = showcase.summarize_capacity_ladder(
        [
            {"batch": 1, "status": "OK"},
            {"batch": 4, "status": "OK"},
            {"batch": 8, "status": "OK"},
            {"batch": 16, "status": "SWAP_CLIFF"},
            {"batch": 32, "status": "METAL_OOM"},
        ],
        axis_key="batch",
    )
    assert summary["max_clean_batch"] == 8
    assert summary["first_cliff_at"] == 16
    assert summary["first_cliff_status"] == "SWAP_CLIFF"


# ---------------------------------------------------------------------------
# 6. _outcome_public_backends.py: Length-Sorted Batching, Ignore-EOS & oMLX Telemetry
# ---------------------------------------------------------------------------


def test_outcome_public_backends_length_sort_restores_order_and_detects_omlx_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opb = _load_script("test_showcase_opb", "_outcome_public_backends.py")

    # 1. Pure order-restoration helpers
    raw_inputs = ["long prompt number zero", "a", "medium prompt", "bb"]
    order = opb.sort_indices_by_length(raw_inputs, key_fn=len)
    assert [raw_inputs[i] for i in order] == ["a", "bb", "medium prompt", "long prompt number zero"]
    restored_list = opb.restore_original_order([f"out:{raw_inputs[i]}" for i in order], order)
    assert restored_list == [f"out:{x}" for x in raw_inputs]

    sorted_arr = np.asarray([[float(len(raw_inputs[i])), float(i)] for i in order], dtype=np.float32)
    restored_arr = opb.restore_original_array_order(sorted_arr, order)
    expected_arr = np.asarray([[float(len(x)), float(idx)] for idx, x in enumerate(raw_inputs)], dtype=np.float32)
    np.testing.assert_allclose(restored_arr, expected_arr)

    # 2. Fake MLX & mlx_embeddings verifying PublicBgeSmallBackend length-sorted batching restores order!
    class _FakeMxArray:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)
            self.shape = self._arr.shape
            self.dtype = "float32"

        def astype(self, _dt: Any) -> "_FakeMxArray":
            return self

        def __add__(self, other: "_FakeMxArray") -> "_FakeMxArray":
            return _FakeMxArray(self._arr + other._arr)

        def __array__(self, dtype: Any = None) -> np.ndarray:
            return np.asarray(self._arr, dtype=dtype or np.float32)

    fake_mx = SimpleNamespace(
        float32="float32",
        array=lambda x, dtype=None: _FakeMxArray(np.asarray(x, dtype=np.float32)),
        eval=lambda *a: None,
        synchronize=lambda: None,
        set_cache_limit=lambda _n: 0,
    )
    seen_bge_batches: list[list[str]] = []

    def _fake_emb_gen(_m: Any, _t: Any, sub: list[str], max_length: int = 512) -> Any:
        del max_length
        seen_bge_batches.append(list(sub))
        vecs = np.asarray([[float(len(s)), float(ord(s[0]))] for s in sub], dtype=np.float32)
        return SimpleNamespace(text_embeds=_FakeMxArray(vecs))

    fake_mlx_embeddings = SimpleNamespace(utils=SimpleNamespace(load=lambda _p: (object(), object()), generate=_fake_emb_gen))
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_embeddings", fake_mlx_embeddings)
    monkeypatch.setattr(opb, "resolve_hf_snapshot", lambda _repo: tmp_path)

    bge = opb.PublicBgeSmallBackend()
    txts = ["zzzzzzzzz", "aa", "mmmmm", "b"]
    emb_sorted = bge.encode_texts(txts, bsz=2, length_sorted=True)
    # Batches must be length-grouped: ["b", "aa"] then ["mmmmm", "zzzzzzzzz"]
    assert seen_bge_batches == [["b", "aa"], ["mmmmm", "zzzzzzzzz"]]
    # Returned embeddings MUST align with original input order!
    expected_bge = np.asarray([[float(len(s)), float(ord(s[0]))] for s in txts], dtype=np.float32)
    np.testing.assert_allclose(emb_sorted, expected_bge)

    # 3. Stock LLM adapter (public-qwen3.5) length_sorted + ignore_eos + order restoration + diagnostics
    seen_llm_batches: list[list[list[int]]] = []
    seen_ignore_eos_flags: list[bool] = []

    class _FakeTok:
        eos_token_id = 2

        def apply_chat_template(self, msgs: list[dict[str, str]], *, tokenize: bool = True, **_kw: Any) -> Any:
            content = msgs[-1]["content"]
            return [ord(c) for c in content] if tokenize else content

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [ord(c) for c in s]

    def _fake_lm_batch_generate(_m: Any, _t: Any, *, prompts: list[list[int]], max_tokens: int = 64, **kw: Any) -> Any:
        del max_tokens
        seen_llm_batches.append([list(p) for p in prompts])
        procs = kw.get("logits_processors") or []
        if procs:
            seen_ignore_eos_flags.append(True)
            # Exercise the additive bias processor directly to prove EOS logit suppression!
            logits = _FakeMxArray(np.zeros((1, 8), dtype=np.float32))
            biased = np.asarray(procs[0](None, logits))
            assert biased[0, 2] <= -1e3
            assert biased[0, 0] == 0.0
        else:
            seen_ignore_eos_flags.append(False)
        return SimpleNamespace(texts=["".join(chr(c) for c in p) for p in prompts])

    fake_mlx_lm = SimpleNamespace(
        load=lambda _p: (object(), _FakeTok()),
        batch_generate=_fake_lm_batch_generate,
        generate=lambda _m, _t, prompt, **_kw: "".join(chr(c) for c in prompt),
    )
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)

    adapter = opb.build_public_llm_adapter("public-qwen3.5", batch_size=2, host_mem_gb=48.0, length_sorted=True)
    llm_prompts = ["dddddddddd", "a", "ccccc", "bb"]
    out_txts, out_reasons, out_ids, stats = adapter.generate_fn(
        llm_prompts,
        max_tokens=32,
        ignore_eos=True,
        reference_token_counts=[5, 5, 5, 5],
    )
    assert [[len(p) for p in b] for b in seen_llm_batches] == [[1, 2], [5, 10]]
    assert out_txts == llm_prompts  # exact original index order restored!
    assert len(out_reasons) == 4 and len(out_ids) == 4
    assert stats["length_sorted"] is True
    assert stats["ignore_eos"] is True
    assert stats["ignore_eos_applied"] is True
    assert all(seen_ignore_eos_flags)
    assert stats["output_token_inflation_ratio"] == pytest.approx(sum(len(x) for x in llm_prompts) / 20.0)
    assert "repeat_loop_count" in stats
    assert "omlx_patched" in stats and "backend_pkg_ver" in stats

    # 4. detect_omlx_patched() cleanly distinguishes unpatched vs oMLX-patched installs
    import importlib.util as _iu

    monkeypatch.delitem(sys.modules, "omlx", raising=False)
    monkeypatch.delitem(sys.modules, "mlx_vlm", raising=False)
    monkeypatch.setattr(_iu, "find_spec", lambda name: None)
    clean_meta = opb.detect_omlx_patched("public-qwen4")
    assert clean_meta["omlx_patched"] is False
    assert clean_meta["omlx_reason"] is None

    monkeypatch.setattr(
        _iu,
        "find_spec",
        lambda name: SimpleNamespace(origin="/opt/homebrew/Cellar/omlx/0.7.3/site-packages/mlx_vlm/__init__.py")
        if name == "mlx_vlm"
        else None,
    )
    origin_meta = opb.detect_omlx_patched("public-qwen4")
    assert origin_meta["omlx_patched"] is True
    assert origin_meta["omlx_reason"] == "mlx_vlm_omlx_origin"

    monkeypatch.setattr(_iu, "find_spec", lambda name: SimpleNamespace(origin="/x/omlx/__init__.py") if name == "omlx" else None)
    pkg_meta = opb.detect_omlx_patched("public-qwen4")
    assert pkg_meta["omlx_patched"] is True
    assert pkg_meta["omlx_reason"] == "omlx_pkg_installed"


# ---------------------------------------------------------------------------
# 7. Workload 5: bench_cpu_hybrid_100k.py --cpu-backend portable_cpp --smoke & ivf.close()
# ---------------------------------------------------------------------------


def test_bench_cpu_hybrid_100k_portable_cpp_smoke_and_pareto_svg_cpu(tmp_path: Path) -> None:
    json_out = tmp_path / "cpu_hybrid_smoke.json"
    svg_out = tmp_path / "cpu_hybrid_smoke.svg"
    rc = cpu_hybrid.main(
        [
            "--cpu-backend",
            "portable_cpp",
            "--smoke",
            "--json-out",
            str(json_out),
            "--svg-out",
            str(svg_out),
        ]
    )
    assert rc == 0
    assert json_out.is_file() and svg_out.is_file()

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["workload"] == "cpu_hybrid_100k"
    assert report["gpu_ram_gb"] == 0.0
    assert report["mlx_imported"] is False
    assert report["config"]["backends_tested"] == ["portable_cpp"]

    by_op = {
        (r["operation"], r["backend"], r["batch_q"]): r
        for r in report["results"]
    }
    for op in ("bm25_index", "compact_int8", "compact_binary_int8", "ivfpq4d", "hybrid_pipeline_int8", "hybrid_pipeline_binary_int8"):
        row_q1 = by_op[(op, "portable_cpp", 1)]
        assert row_q1["recall_at_10"] >= 0.85, f"Low Recall@10 for {op}: {row_q1}"
        assert row_q1["gpu_ram_gb"] == 0.0
        assert row_q1["p50_ms_per_q"] > 0.0 and row_q1["qps"] > 0.0
    assert by_op[("maxsim_pq4d", "portable_cpp", 1)]["recall_at_10"] >= 0.80

    svg_text = svg_out.read_text(encoding="utf-8")
    assert svg_text.lstrip().startswith("<svg ")
    assert svg_text.rstrip().endswith("</svg>")
    assert "0.0 GB GPU RAM" in svg_text
    assert "<circle " in svg_text


def test_bench_cpu_hybrid_100k_always_closes_ivf_on_error_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = {"count": 0}

    class _FakeIVF:
        def search(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("injected search failure")

        def close(self) -> None:
            closed["count"] += 1

    monkeypatch.setattr(cpu_hybrid.IVFPQ4DIndex, "build", classmethod(lambda cls, *_a, **_kw: _FakeIVF()))
    with pytest.raises(RuntimeError, match="injected search failure"):
        cpu_hybrid.run_cpu_hybrid_benchmark(
            n_docs=256,
            dim=64,
            n_queries=4,
            maxsim_docs=32,
            maxsim_tokens_per_doc=8,
            repeats=1,
            cpu_backend="portable_cpp",
        )
    assert closed["count"] == 1


# ---------------------------------------------------------------------------
# 8. Showcase CLI --dry-run across all 5 workloads + live Workload 5 + Pareto SVG
# ---------------------------------------------------------------------------


def test_showcase_dry_run_all_workloads_and_pareto_svg_cpu(tmp_path: Path) -> None:
    out_json = tmp_path / "showcase_dry.json"
    out_svg = tmp_path / "showcase_dry.svg"
    rc = showcase.main(
        [
            "--dry-run",
            "--workloads",
            "all",
            "--output",
            str(out_json),
            "--svg-out",
            str(out_svg),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["dry_run"] is True
    assert set(report["workloads"].keys()) == set(showcase.WORKLOAD_NAMES)
    assert report["workloads"]["shared_prefix_etl"]["n_items"] == 128
    assert report["workloads"]["shared_prefix_etl"]["schema_field_count"] == 15
    assert report["workloads"]["mixed_pdf_ocr"]["corpus_counts"]["olmocr_bench_native"] == 31
    assert report["workloads"]["mixed_pdf_ocr"]["corpus_counts"]["olmocr_bench_scanned"] == 11
    assert report["workloads"]["capacity_cliff"]["status_enum"] == list(showcase.CAPACITY_CLIFF_STATUSES)
    assert report["workloads"]["cpu_hybrid_100k"]["gpu_ram_gb"] == 0.0

    svg_dry = out_svg.read_text(encoding="utf-8")
    assert svg_dry.lstrip().startswith("<svg ") and svg_dry.rstrip().endswith("</svg>")

    # Populated multi-workload report renders bubbles + OOM X cliff markers cleanly!
    populated = {
        "host": {"chip": "Apple M5", "mem_gb": 24.0},
        "selected_workloads": list(showcase.WORKLOAD_NAMES),
        "workloads": {
            "shared_prefix_etl": {
                "runs": [
                    {
                        "package": "fast-qwen3",
                        "arm": "fast",
                        "batch_size": 64,
                        "decode_mode": "free_decode",
                        "valid_and_accurate_docs_per_min": 240.0,
                        "grounded_accuracy": 0.92,
                        "peak_gb": 6.4,
                    },
                    {
                        "package": "public-qwen3.5",
                        "arm": "stock_length_sorted",
                        "batch_size": 64,
                        "decode_mode": "free_decode",
                        "valid_and_accurate_docs_per_min": 55.0,
                        "grounded_accuracy": 0.78,
                        "peak_gb": 8.9,
                    },
                ]
            },
            "capacity_cliff": {
                "sweeps": [
                    {
                        "package": "public-qwen4",
                        "batch_points": [{"batch": 1, "status": "METAL_OOM", "peak_gb": 23.8}],
                    }
                ]
            },
            "cpu_hybrid_100k": {
                "results": [
                    {"operation": "hybrid_pipeline_int8", "backend": "portable_cpp", "batch_q": 16, "qps": 900.0, "recall_at_10": 0.98}
                ]
            },
        },
    }
    svg_pop = showcase.render_showcase_pareto_svg(populated)
    assert svg_pop.lstrip().startswith("<svg ") and svg_pop.rstrip().endswith("</svg>")
    assert "<circle " in svg_pop
    assert "METAL_OOM" in svg_pop

    # End-to-end Workload 5 through run_showcase without GPU/MLX!
    w5_report = showcase.run_showcase(
        workloads="cpu_hybrid_100k",
        dry_run=False,
        smoke=True,
        cpu_backend="portable_cpp",
    )
    assert w5_report["workloads"]["cpu_hybrid_100k"]["gpu_ram_gb"] == 0.0
    assert w5_report["workloads"]["cpu_hybrid_100k"]["mlx_imported"] is False
