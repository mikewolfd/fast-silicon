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
    assert not any(str(it.get("source_id", "")).startswith("tables:tables/") for it in items)
    assert sum(1 for it in items if str(it.get("source_id", "")).startswith("table_tests:tables/")) == 6
    schema = doc["shared_json_schema"]
    assert len(schema["properties"]) == 15
    assert len(schema["required"]) == 15
    assert doc["default_max_tokens"] == 768
    assert doc["json_formatting"]["compact_separators_forbidden"] is True
    assert doc["json_formatting"]["indent"] is None
    assert doc["json_formatting"]["prompt_schema_separators"] == [",", ":"]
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
    assert not any(str(x.get("source_id", "")).startswith("tables:tables/") for x in olm)
    assert sum(1 for x in olm if str(x.get("source_id", "")).startswith("table_tests:tables/")) == 6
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
    assert showcase.CAPACITY_CLIFF_STATUSES == (
        "OK",
        "SWAP_CLIFF",
        "GUARD_TRIP",
        "METAL_OOM",
        "SIGKILL_OOM",
        "TIMEOUT",
    )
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
    assert showcase.classify_capacity_cliff_status(returncode=-9, stderr="", timed_out=False) == "SIGKILL_OOM"
    assert showcase.classify_capacity_cliff_status(returncode=137, stderr="Killed: 9", timed_out=False) == "SIGKILL_OOM"
    # Timed-out workers killed via SIGKILL (-9) MUST classify as TIMEOUT, never SIGKILL_OOM!
    assert showcase.classify_capacity_cliff_status(returncode=-9, stderr="Killed: 9", timed_out=True) == "TIMEOUT"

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
    ivf_q1 = by_op[("ivfpq4d", "portable_cpp", 1)]
    assert ivf_q1["rerank_k"] == 120
    assert ivf_q1["recall_at_10"] >= 0.85
    assert by_op[("ivfpq4d", "portable_cpp", 8)]["rerank_k"] == 120
    assert by_op[("maxsim_pq4d", "portable_cpp", 1)]["recall_at_10"] >= 0.80

    svg_text = svg_out.read_text(encoding="utf-8")
    assert svg_text.lstrip().startswith("<svg ")
    assert svg_text.rstrip().endswith("</svg>")
    assert "0.0 GB GPU RAM" in svg_text
    assert "<circle " in svg_text


def test_bench_cpu_hybrid_100k_always_closes_ivf_on_error_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = {"count": 0}
    seen_rerank_k: list[int | None] = []

    class _FakeIVF:
        def search(self, *_a: Any, **kw: Any) -> Any:
            seen_rerank_k.append(kw.get("rerank_k"))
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
    assert seen_rerank_k == [120]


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


# ---------------------------------------------------------------------------
# 9. Review Fix Verification: Isolated Workers, Snapshot/Guard/WriteJSON,
#    Wave 2D CLI, Smoke Cache Isolation, Dict text_blocks, SVG NaN/Inf, Recall@K
# ---------------------------------------------------------------------------


def test_isolated_worker_all_four_kinds_snapshot_guard_and_write_json_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import nullcontext
    import fast_shared.bench as fs_bench

    # Keep REAL FourBucketMemoryProbe.snapshot() and REAL write_worker_json; stub only wired_limit & guard threshold!
    monkeypatch.setattr(fs_bench, "wired_limit", lambda *_a, **_kw: nullcontext(None))

    guard_state = {"refusal": None}

    def _fake_guard_check(self: Any) -> tuple[Any, str | None]:
        return SimpleNamespace(active_gb=1.0), guard_state["refusal"]

    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "arm", lambda self: None)
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "check", _fake_guard_check)

    # 1. bulk_indexing (fast-bge-small): verify NanoSciFact gold-doc seeding, local_files_only=True, close(), & snapshot()!
    bge_events: dict[str, Any] = {"lfo": None, "closed": 0, "seen_docs": []}

    class _FakeBge:
        def __init__(self, *, home: Any = None, default_mode: str = "hetero", warmup: bool = True, local_files_only: bool = False) -> None:
            del home, default_mode, warmup
            bge_events["lfo"] = local_files_only

        def encode_texts(self, txts: list[str], **_kw: Any) -> np.ndarray:
            if not _kw.get("is_query"):
                bge_events["seen_docs"].extend(txts)
            arr = np.ones((len(txts), 8), dtype=np.float32)
            arr /= np.linalg.norm(arr, axis=1, keepdims=True)
            return arr

        def close(self) -> None:
            bge_events["closed"] += 1

    monkeypatch.setitem(sys.modules, "fast_bge_small", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_bge_small.engine", SimpleNamespace(FastBgeSmall=_FakeBge))
    monkeypatch.setattr(showcase, "load_lockfile", lambda *_a, **_kw: ({}, "locksha"))
    # Plant a gold doc whose sorted ID ("z_gold_doc") is AFTER the first passage_cap//2 distractors!
    corpus_docs = {f"d_{i:04d}": f"distractor {i}" for i in range(200)}
    corpus_docs["z_gold_doc"] = "gold scientific fact"
    monkeypatch.setattr(
        showcase,
        "load_nanobeir_subset",
        lambda *_a, **_kw: {
            "corpus": corpus_docs,
            "queries": {"q0": "gold scientific fact"},
            "qrels": {"q0": {"z_gold_doc": 1.0}},
        },
    )
    monkeypatch.setattr(
        showcase,
        "load_legalbench_rag",
        lambda *_a, **_kw: {"corpus_texts": {"lb0": "clause text"}, "queries": []},
    )
    out_bge = tmp_path / "w_bge.json"
    rc_bge = showcase.main(
        [
            "--_worker-task",
            json.dumps({"kind": "bulk_indexing", "package": "fast-bge-small", "passage_cap": 20, "smoke": True}),
            "--worker-out-file",
            str(out_bge),
        ]
    )
    assert rc_bge == 0
    p_bge = json.loads(out_bge.read_text(encoding="utf-8"))
    assert p_bge["status"] == "ok"
    assert p_bge["guard_tripped"] is False
    assert p_bge["n_gold_docs_seeded"] == 1
    assert "gold scientific fact" in bge_events["seen_docs"]
    assert bge_events["lfo"] is True
    assert bge_events["closed"] == 1
    assert isinstance(p_bge["memory_4bucket_gb"], dict)

    # 2. bulk_indexing (public-pplx): verify pplx_mlx_path forwarding + guard trip detection!
    guard_state["refusal"] = "UMA headroom below floor"
    pplx_seen: dict[str, Any] = {}

    def _fake_cat1(pkg: str, **kw: Any) -> Any:
        pplx_seen["pkg"] = pkg
        pplx_seen.update(kw)
        return SimpleNamespace(
            enc_q=lambda txts: np.ones((len(txts), 8), dtype=np.float32),
            enc_d=lambda txts: np.ones((len(txts), 8), dtype=np.float32),
            close=lambda: pplx_seen.setdefault("closed", True),
        )

    import _outcome_public_backends as opb_live

    monkeypatch.setattr(opb_live, "build_public_cat1_adapter", _fake_cat1)
    monkeypatch.setattr(
        showcase,
        "load_longembed_subset",
        lambda sub, **kw: {
            "subset": sub,
            "corpus": {"d1": "ctx doc"},
            "queries": {"q1": "ctx query"},
            "query_context_lengths": {"q1": (kw.get("context_lengths") or [4096])[0]},
            "qrels": {"q1": {"d1": 1.0}},
        },
    )
    p_pplx = showcase._execute_isolated_worker_task(
        {
            "kind": "bulk_indexing",
            "package": "public-pplx",
            "length_sorted": True,
            "context_lengths": [4096],
            "pplx_mlx_path": "/custom/pplx-checkout",
            "smoke": True,
        }
    )
    assert p_pplx["status"] == "ok"
    assert p_pplx["guard_tripped"] is True
    assert pplx_seen["pplx_mlx_path"] == "/custom/pplx-checkout"
    assert pplx_seen["length_sorted"] is True
    assert pplx_seen.get("closed") is True
    guard_state["refusal"] = None

    # 3. shared_prefix_etl (fast-qwen3): honest ignore_eos_applied=False even when generate_batch has **_ignored_kwargs!
    q3_closed = {"n": 0}

    class _FakeQwen3:
        def __init__(self, **_kw: Any) -> None:
            pass

        def generate_batch(self, prompts: list[str], *, system_prompt: str | None = None, max_tokens: int = 256, **_ignored_kwargs: Any) -> Any:
            del system_prompt, max_tokens
            return SimpleNamespace(
                items=[SimpleNamespace(text="{}", finish_reason="stop", completion_tokens=4) for _ in prompts]
            )

        def close(self) -> None:
            q3_closed["n"] += 1

    monkeypatch.setitem(sys.modules, "fast_qwen3", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_qwen3.engine", SimpleNamespace(FastQwen3Engine=_FakeQwen3))
    monkeypatch.setattr(
        showcase,
        "resolve_showcase_etl_items",
        lambda manifest, **kw: [{"id": "it0", "text": "hello world"}],
    )
    p_etl = showcase._execute_isolated_worker_task(
        {
            "kind": "shared_prefix_etl",
            "package": "fast-qwen3",
            "batch_size": 4,
            "decode_mode": "matched_length",
            "ignore_eos": True,
            "max_tokens": 64,
            "max_items": 1,
        }
    )
    assert p_etl["status"] == "ok"
    assert p_etl["ignore_eos_applied"] is False
    assert p_etl["matched_length_status"] == "unsupported_native_ignore_eos"
    assert q3_closed["n"] == 1

    # 4. mixed_pdf_ocr (fast_ocr_raster): verify backend="ovis", load_olmocr_bench(max_pages=10000),
    #    load_us_gov_ocr(cache_dir=...) without local_files_only, text_edit_distance, and close()!
    ocr_seen: dict[str, Any] = {"closed": 0}

    class _FakeFastOCR:
        def __init__(self, *, backend: str = "auto") -> None:
            ocr_seen["backend"] = backend

        def ocr_pdf(self, pdf_path: str, *, page_indices: list[int] | None = None, use_native_text: bool | None = None) -> list[Any]:
            del pdf_path, page_indices
            ocr_seen["use_native_text"] = use_native_text
            return [SimpleNamespace(markdown="extracted text", text="extracted text")]

        def ocr_image(self, img_path: str) -> Any:
            del img_path
            return SimpleNamespace(markdown="scan text", text="scan text")

        def close(self) -> None:
            ocr_seen["closed"] += 1

    monkeypatch.setitem(sys.modules, "fast_ocr", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_ocr.pipeline", SimpleNamespace(FastOCR=_FakeFastOCR))
    olm_loader_kw: dict[str, Any] = {}

    def _fake_load_olm(**kw: Any) -> list[dict[str, Any]]:
        olm_loader_kw.update(kw)
        doc, _ = showcase.load_showcase_mixed_pdf_manifest()
        return [{"id": e["source_id"], "category": e["category"], "tests": []} for e in doc["olmocr_bench_items"]]

    gov_loader_kw: dict[str, Any] = {}

    def _fake_load_gov(*, cache_dir: Any = None) -> list[dict[str, Any]]:
        # Strictly mirrors real load_us_gov_ocr signature (NO local_files_only kwarg!)
        gov_loader_kw["cache_dir"] = cache_dir
        doc, _ = showcase.load_showcase_mixed_pdf_manifest()
        return [{"id": e["source_id"], "source": e["category"], "branch": "exec"} for e in doc["us_gov_ocr_items"]]

    monkeypatch.setattr(showcase, "load_olmocr_bench", _fake_load_olm)
    monkeypatch.setattr(showcase, "evaluate_olmocr_bench", lambda items, preds: {"overall_macro": 0.88})
    monkeypatch.setattr(showcase, "load_us_gov_ocr", _fake_load_gov)
    monkeypatch.setattr(
        showcase,
        "evaluate_us_gov_ocr",
        lambda items, preds: {"table_teds": 0.84, "text_edit_distance": 0.12, "us_gov_overall": 0.86},
    )
    p_ocr = showcase._execute_isolated_worker_task(
        {
            "kind": "mixed_pdf_ocr",
            "arm": "fast_ocr_raster",
            "package": "fast-ocr",
            "ocr_backend": "ovis",
            "native_text_bypass": False,
            "smoke": True,
        }
    )
    assert p_ocr["status"] == "ok"
    assert ocr_seen["backend"] == "ovis"
    assert ocr_seen["use_native_text"] is False
    assert ocr_seen["closed"] == 1
    assert olm_loader_kw["max_pages"] == 10000
    assert p_ocr["us_gov_ned"] == pytest.approx(0.12)
    assert p_ocr["us_gov_teds"] == pytest.approx(0.84)
    assert p_ocr["combined_quality"] == pytest.approx(0.5 * 0.88 + 0.5 * 0.86)

    # 5. capacity_cliff_point worker via --_worker-task
    out_cliff = tmp_path / "w_cliff.json"
    rc_cliff = showcase.main(
        [
            "--_worker-task",
            json.dumps({"kind": "capacity_cliff_point", "package": "fast-qwen3", "batch_size": 2, "context_len": 32, "max_tokens": 8}),
            "--worker-out-file",
            str(out_cliff),
        ]
    )
    assert rc_cliff == 0
    p_cliff = json.loads(out_cliff.read_text(encoding="utf-8"))
    assert p_cliff["status"] == "ok" and p_cliff["guard_tripped"] is False


def test_public_python_telemetry_and_smoke_stock_cache_separation_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    showcase._PUBLIC_PY_TELEM_CACHE.clear()
    fake_pub_py = tmp_path / "fake_public_python"
    fake_pub_py.write_text("#!/bin/sh\n", encoding="utf-8")

    # Monkeypatch subprocess.run for the distinct public_python probe
    seen_cmd: list[list[str]] = []

    def _fake_subproc(cmd: list[str], **_kw: Any) -> Any:
        seen_cmd.append(list(cmd))
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "omlx_patched": True,
                    "omlx_reason": "omlx_pkg_installed",
                    "omlx_version": "0.7.3",
                    "mlx_ver": "0.32.5",
                    "backend_pkg": "mlx-vlm",
                    "backend_pkg_ver": "mlx-vlm==0.8.0",
                    "mlx_vlm_origin": "/opt/test/omlx/mlx_vlm/__init__.py",
                }
            )
            + "\n",
            stderr="",
        )

    monkeypatch.setattr(showcase.subprocess, "run", _fake_subproc)
    telem = showcase.probe_public_python_telemetry(fake_pub_py, "public-qwen4")
    assert len(seen_cmd) == 1 and seen_cmd[0][0] == str(fake_pub_py)
    assert telem["omlx_patched"] is True
    assert telem["backend_pkg_ver"] == "mlx-vlm==0.8.0"
    assert telem["mlx_ver"] == "0.32.5"

    # Second call uses cache (no duplicate subprocess spawn)
    telem2 = showcase.probe_public_python_telemetry(fake_pub_py, "public-qwen4")
    assert telem2 == telem and len(seen_cmd) == 1

    # --smoke MUST produce distinct stock_cache_key / manifest_sha vs full runs across Workloads 1, 2, 3!
    full_dry = showcase.run_showcase(workloads="bulk_indexing,shared_prefix_etl,mixed_pdf_ocr", dry_run=True, smoke=False)
    smoke_dry = showcase.run_showcase(workloads="bulk_indexing,shared_prefix_etl,mixed_pdf_ocr", dry_run=True, smoke=True)

    full_w2 = {
        (r["package"], r["arm"], r["batch_size"], r["decode_mode"]): r["stock_cache_manifest_sha"]
        for r in full_dry["workloads"]["shared_prefix_etl"]["runs"]
        if r["stock_cache_manifest_sha"]
    }
    smoke_w2 = {
        (r["package"], r["arm"], r["batch_size"], r["decode_mode"]): r["stock_cache_manifest_sha"]
        for r in smoke_dry["workloads"]["shared_prefix_etl"]["runs"]
        if r["stock_cache_manifest_sha"]
    }
    for k, sm_sha in smoke_w2.items():
        assert sm_sha != full_w2[k], f"Smoke ETL key collided with full key for {k}"

    full_w3 = {a["arm"]: a["stock_cache_manifest_sha"] for a in full_dry["workloads"]["mixed_pdf_ocr"]["arms"] if a["stock_cache_manifest_sha"]}
    smoke_w3 = {a["arm"]: a["stock_cache_manifest_sha"] for a in smoke_dry["workloads"]["mixed_pdf_ocr"]["arms"] if a["stock_cache_manifest_sha"]}
    for arm, sm_sha in smoke_w3.items():
        assert sm_sha != full_w3[arm], f"Smoke OCR key collided with full key for {arm}"
    showcase._PUBLIC_PY_TELEM_CACHE.clear()


def test_wave2d_cli_flags_markdown_compare_and_advisory_gates_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_json = tmp_path / "baseline.json"
    base_json.write_text(
        json.dumps(
            {
                "workloads": {
                    "cpu_hybrid_100k": {
                        "results": [
                            {"operation": "compact_int8", "backend": "portable_cpp", "batch_q": 1, "recall_at_10": 0.99, "qps": 1000.0}
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "showcase.json"
    out_md = tmp_path / "showcase.md"
    out_svg = tmp_path / "showcase.svg"

    # 1. --stock-mlx-only, --json-out, --markdown-out, --pplx-mlx-path, --compare, --advisory-gates
    rc = showcase.main(
        [
            "--dry-run",
            "--workloads",
            "all",
            "--stock-mlx-only",
            "--pplx-mlx-path",
            "/tmp/fake_pplx",
            "--compare",
            str(base_json),
            "--advisory-gates",
            "--json-out",
            str(out_json),
            "--markdown-out",
            str(out_md),
            "--svg-out",
            str(out_svg),
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["stock_mlx_only"] is True
    assert all(a["arm"] != "fast" for a in rep["workloads"]["bulk_indexing"]["arms"])
    assert all(r["arm"] != "fast" for r in rep["workloads"]["shared_prefix_etl"]["runs"])
    assert all(a["package"].startswith("public-") for a in rep["workloads"]["mixed_pdf_ocr"]["arms"])
    assert all(p["fast_package"] is None for p in rep["workloads"]["capacity_cliff"]["pairs"])
    md_text = out_md.read_text(encoding="utf-8")
    assert "# fast-silicon Showcase Summary" in md_text
    assert "## 1. Bulk Corpus Indexing" in md_text
    assert "## 5. 100K CPU Hybrid Search" in md_text

    # 2. Strict gate failure exits 1; --advisory-gates exits 0 with recorded failure!
    failing_rep = {
        "schema_version": 1,
        "suite": "fast_silicon_showcase_5w",
        "dry_run": False,
        "smoke": True,
        "stock_mlx_only": False,
        "selected_workloads": ["bulk_indexing"],
        "host": {"chip": "Apple M5", "mem_gb": 24.0},
        "workloads": {
            "bulk_indexing": {
                "status": "ok",
                "arms": [{"package": "fast-bge-small", "arm": "fast", "status": "ok", "swap_delta_mib": 16.0}],
            }
        },
    }
    monkeypatch.setattr(
        showcase,
        "run_showcase",
        lambda **kw: {
            **failing_rep,
            "gate_summary": showcase.evaluate_showcase_gates(failing_rep, advisory=bool(kw.get("advisory_gates"))),
        },
    )
    assert showcase.main(["--workloads", "bulk_indexing"]) == 1
    assert showcase.main(["--workloads", "bulk_indexing", "--advisory-gates"]) == 0


def test_us_gov_ocr_text_blocks_dict_extraction_cpu(tmp_path: Path) -> None:
    gov_dir = tmp_path / "us_gov_ocr"
    gov_dir.mkdir(parents=True)
    (gov_dir / "manifest.json").write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "loc_btp:183412",
                        "text_blocks": [
                            {"text": "First archival line.", "bbox": [0, 0, 10, 10]},
                            {"text": "Second archival line."},
                            "Plain fallback line.",
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    mini_manifest = {
        "items": [
            {
                "id": "us_gov_ocr:loc_btp:183412",
                "dataset": "us_gov_ocr",
                "source_id": "loc_btp:183412",
                "category": "loc_btp",
                "cache_rel_path": "us_gov_ocr/files/loc_btp/missing.jpg",
                "modality": "image_scan",
            }
        ]
    }
    items = showcase.resolve_showcase_etl_items(mini_manifest, cache_dir=tmp_path)
    assert len(items) == 1
    assert items[0]["text"] == "First archival line.\nSecond archival line.\nPlain fallback line."
    assert "bbox" not in items[0]["text"]


def test_svg_nan_inf_safety_and_recall_sentinel_exclusion_cpu() -> None:
    # 1. _recall_at_k sentinel (-1) exclusion & query-count mismatch guard
    with pytest.raises(ValueError, match="query count"):
        cpu_hybrid._recall_at_k(np.array([[1, 2]]), np.array([[1, 2], [3, 4]]), k=2)
    assert cpu_hybrid._recall_at_k(np.array([[5, -1, -1]]), np.array([[5, 9, -1]]), k=3) == pytest.approx(0.5)
    assert cpu_hybrid._recall_at_k(np.array([[-1, -1]]), np.array([[-1, -1]]), k=2) == pytest.approx(1.0)
    assert cpu_hybrid._recall_at_k(np.array([[3, -1]]), np.array([[-1, -1]]), k=2) == pytest.approx(0.0)

    # 2. SVG renderers safely ignore NaN / +inf / -inf without throwing or emitting invalid SVG numbers
    bad_cpu_report = {
        "host": {"cpu_model": "TestCPU", "system": "Linux", "machine": "x86_64"},
        "config": {"n_docs": 1000, "dim": 128, "backends_tested": ["portable_cpp"]},
        "results": [
            {"operation": "nan_op", "family": "bm25", "backend": "portable_cpp", "batch_q": 1, "qps": float("nan"), "recall_at_10": 0.9},
            {"operation": "inf_op", "family": "bm25", "backend": "portable_cpp", "batch_q": 1, "qps": float("inf"), "recall_at_10": float("nan")},
            {"operation": "good_op", "family": "compact_int8", "backend": "portable_cpp", "batch_q": 1, "qps": 500.0, "recall_at_10": 0.97},
        ],
    }
    cpu_svg = cpu_hybrid.render_cpu_hybrid_pareto_svg(bad_cpu_report)
    assert cpu_svg.lstrip().startswith("<svg ") and "nan" not in cpu_svg.lower() and "inf" not in cpu_svg.lower()

    bad_sc_report = {
        "host": {"chip": "Apple M5", "mem_gb": 24.0},
        "selected_workloads": ["shared_prefix_etl", "cpu_hybrid_100k"],
        "workloads": {
            "shared_prefix_etl": {
                "runs": [
                    {
                        "package": "fast-qwen3",
                        "arm": "fast",
                        "batch_size": 32,
                        "decode_mode": "free_decode",
                        "valid_and_accurate_docs_per_min": float("nan"),
                        "grounded_accuracy": 0.9,
                        "peak_gb": float("inf"),
                    },
                    {
                        "package": "fast-gemma4",
                        "arm": "fast",
                        "batch_size": 32,
                        "decode_mode": "free_decode",
                        "valid_and_accurate_docs_per_min": 120.0,
                        "grounded_accuracy": 0.88,
                        "peak_gb": float("nan"),
                    },
                ]
            }
        },
    }
    sc_svg = showcase.render_showcase_pareto_svg(bad_sc_report)
    assert sc_svg.lstrip().startswith("<svg ") and "nan" not in sc_svg.lower() and "inf" not in sc_svg.lower()


def test_ignore_eos_batch_first_single_call_clone_and_pplx_length_sort_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opb = _load_script("test_showcase_opb_fixes", "_outcome_public_backends.py")

    fake_mx = SimpleNamespace(array=lambda x: np.asarray(x, dtype=np.float32))
    calls: list[dict[str, Any]] = []

    def _batch_fn(*_a: Any, **kw: Any) -> str:
        calls.append(dict(kw))
        return "ok"

    # Batch path (BOTH mlx_vlm and mlx_lm) MUST try logits_processors FIRST in 1 call (0 wasted passes)!
    for is_vlm in (True, False):
        calls.clear()
        out, applied = opb._call_stock_generate_with_ignore_eos(
            _batch_fn,
            ignore_eos=True,
            mx=fake_mx,
            eos_ids=[2],
            is_mlx_vlm=is_vlm,
            is_batch=True,
            max_tokens=32,
        )
        assert out == "ok" and applied is True
        assert len(calls) == 1
        assert "logits_processors" in calls[0]
        assert "logit_bias" not in calls[0] and "stop_tokens" not in calls[0]
        proc = calls[0]["logits_processors"][0]
        assert proc.clone() is proc

    # Empty eos_ids MUST return applied=False without attaching logits_processors
    calls.clear()
    out_empty, applied_empty = opb._call_stock_generate_with_ignore_eos(
        _batch_fn,
        ignore_eos=True,
        mx=fake_mx,
        eos_ids=[],
        is_mlx_vlm=True,
        is_batch=True,
        max_tokens=32,
    )
    assert out_empty == "ok" and applied_empty is False and "logits_processors" not in calls[0]

    # Attribution ladder refuses unequal matched-length speedups when ignore_eos_applied differs!
    unequal = showcase.compute_attribution_ladder(
        stock_vanilla={"wall_sec": 20.0, "decode_mode": "matched_length", "ignore_eos_applied": True},
        stock_length_sorted={"wall_sec": 10.0, "decode_mode": "matched_length", "ignore_eos_applied": True},
        fast_arm={"wall_sec": 2.0, "decode_mode": "matched_length", "ignore_eos_applied": False},
    )
    assert unequal["matched_length_comparable"] is False
    assert unequal["matched_length_status"] == "unsupported_native_ignore_eos"
    assert unequal["fast_over_sorted_speedup_x"] is None
    assert unequal["total_speedup_x"] is None

    # public-pplx length_sorted=True sorts batches by length AND restores original order!
    class _FakeArr:
        def __init__(self, a: np.ndarray) -> None:
            self._a = np.asarray(a, dtype=np.float32)

        def __getitem__(self, item: Any) -> "_FakeArr":
            return _FakeArr(self._a[item])

        def astype(self, _dt: Any) -> "_FakeArr":
            return self

        def __truediv__(self, other: "_FakeArr") -> "_FakeArr":
            return _FakeArr(self._a / other._a)

        def __array__(self, dtype: Any = None) -> np.ndarray:
            return np.asarray(self._a, dtype=dtype or np.float32)

    seen_pplx_batches: list[list[str]] = []

    class _FakePplxModel:
        def project_documents(self, batch: list[list[str]]) -> _FakeArr:
            flat = [b[0] for b in batch]
            seen_pplx_batches.append(flat)
            arr = np.asarray([[[float(len(s)), float(ord(s[0]))]] for s in flat], dtype=np.float32)
            return _FakeArr(arr)

        def project_queries(self, batch: list[list[str]]) -> _FakeArr:
            return self.project_documents(batch)

    fake_mx_full = SimpleNamespace(
        float32="float32",
        eval=lambda *a: None,
        synchronize=lambda: None,
        maximum=lambda a, b: _FakeArr(np.maximum(np.asarray(a), b)),
        linalg=SimpleNamespace(norm=lambda a, axis=-1, keepdims=True: _FakeArr(np.linalg.norm(np.asarray(a), axis=axis, keepdims=keepdims))),
    )
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=fake_mx_full))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx_full)
    monkeypatch.setitem(sys.modules, "pplx_context_mlx", SimpleNamespace(load_model=lambda *_a, **_kw: _FakePplxModel()))
    monkeypatch.setattr(opb, "resolve_hf_snapshot", lambda _repo: tmp_path)
    monkeypatch.setattr(opb, "resolve_pplx_mlx_path", lambda _p: None)

    ad_pplx = opb.build_public_cat1_adapter("public-pplx", tier="tier1", length_sorted=True)
    inputs = ["zzzzzzzz", "a", "mmmm", "bb"]
    vecs = ad_pplx.enc_d_nb(inputs)
    assert seen_pplx_batches == [["a", "bb", "mmmm", "zzzzzzzz"]]
    expected = np.asarray([[float(len(s)), float(ord(s[0]))] for s in inputs], dtype=np.float32)
    np.testing.assert_allclose(vecs, expected)

    # Long-context docs (>=16K chars) cap public-pplx batch step to 1 so 32K passkey does not OOM!
    seen_pplx_batches.clear()
    long_docs = ["A" * 17000, "B" * 17000, "C" * 17000]
    vecs_long = ad_pplx.enc_d_nb(long_docs)
    assert [len(b) for b in seen_pplx_batches] == [1, 1, 1]
    assert vecs_long.shape == (3, 2)


def test_same_python_exe_symlink_venv_and_etl_batch_sizes_cpu(tmp_path: Path) -> None:
    import benchmark_hardest as bh

    # Symlink to sys.executable inside a different venv path MUST NOT collapse to same exe
    alt_venv_bin = tmp_path / "alt-venv" / "bin"
    alt_venv_bin.mkdir(parents=True, exist_ok=True)
    alt_py = alt_venv_bin / "python"
    alt_py.symlink_to(Path(sys.executable).resolve())
    assert showcase._same_python_exe(alt_py) is False
    assert showcase._same_python_exe(sys.executable) is True

    # --etl-batch-sizes propagates cleanly through benchmark_hardest & run_showcase
    args = bh.build_parser().parse_args(["--showcase", "--workloads", "shared_prefix_etl", "--etl-batch-sizes", "32"])
    manifest, _ = bh.load_hardest_manifest()
    plan = bh._resolve_plan(args, manifest, 48.0)
    assert plan["etl_batch_sizes"] == [32]
    dry = showcase.run_showcase(workloads="shared_prefix_etl", etl_batch_sizes=[32], dry_run=True, stock_mlx_only=True)
    assert dry["workloads"]["shared_prefix_etl"]["batch_sizes"] == [32]
    assert len(dry["workloads"]["shared_prefix_etl"]["runs"]) == 16  # 4 pairs x 1 bsz x 2 decode modes x 2 stock arms


# ---------------------------------------------------------------------------
# 10. fs-fnne Regression Tests: Part A (W1/W3/Snapshot) & Part B (W2 ETL)
# ---------------------------------------------------------------------------


def test_w1_longembed_corpus_cap_windowed_maxsim_and_cache_keys_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    import fast_shared.bench as fs_bench
    import _outcome_public_backends as opb_live

    # 1. select_capped_longembed_corpus seeds 100% of gold docs even when sorted past corpus_cap
    big_corpus = {f"d_{i:04d}": f"distractor body {i} " * 40 for i in range(150)}
    big_corpus["z_gold_0"] = "the secret passkey is 98765 " * 30
    big_corpus["z_gold_1"] = "second gold passkey is 54321 " * 30
    pack = {
        "corpus": big_corpus,
        "queries": {"q0": "passkey 98765", "q1": "passkey 54321"},
        "qrels": {"q0": {"z_gold_0": 1.0}, "q1": {"z_gold_1": 1.0}},
    }
    capped_50, n_gold_50 = showcase.select_capped_longembed_corpus(pack, corpus_cap=50)
    assert len(capped_50) == 50
    assert n_gold_50 == 2
    assert capped_50 == sorted(capped_50)
    assert capped_50[:2] == ["d_0000", "d_0001"]
    assert capped_50[-2:] == ["z_gold_0", "z_gold_1"]

    # Constant-vector collapsed model MUST NOT artificially get top-10 credit via gold-first index bias!
    const_q = np.ones((2, 4), dtype=np.float32) / 2.0
    const_w = np.ones((len(capped_50), 4), dtype=np.float32) / 2.0
    const_off = np.arange(len(capped_50) + 1, dtype=np.int32)
    ev_const = showcase.evaluate_windowed_maxsim_rankings(
        ["q0", "q1"], const_q, capped_50, const_w, const_off, pack["qrels"], agg="maxsim", k=10
    )
    assert ev_const["ndcg@10"] == 0.0
    ev_k5 = showcase.evaluate_windowed_maxsim_rankings(
        ["q0", "q1"], const_q, capped_50, const_w, const_off, pack["qrels"], agg="maxsim", k=5
    )
    assert set(ev_k5.keys()) == {"n_docs", "ndcg@5", "mrr@5", "recall@5"}
    ev_empty_k5 = showcase.evaluate_windowed_maxsim_rankings(
        [], np.zeros((0, 4), dtype=np.float32), [], np.zeros((0, 4), dtype=np.float32), np.zeros((1,), dtype=np.int32), {}, k=5
    )
    assert set(ev_empty_k5.keys()) == {"n_docs", "ndcg@5", "mrr@5", "recall@5"}

    # _encode_multivector_via_ctx safely skips an empty 1D array (0,) instead of reshaping to (1, 0)
    fw_empty1d, off_empty1d = showcase._encode_multivector_via_ctx(
        ["d0", "d1"],
        ["valid text", "empty out"],
        lambda _grps: [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), np.array([], dtype=np.float32)],
        embed_dim=4,
    )
    assert fw_empty1d.shape == (1, 4)
    assert off_empty1d.tolist() == [0, 1, 1]

    capped_12, n_gold_12 = showcase.select_capped_longembed_corpus(pack, corpus_cap=12)
    assert len(capped_12) == 12
    assert n_gold_12 == 2
    assert capped_12 == sorted(capped_12)
    assert "z_gold_0" in capped_12 and "z_gold_1" in capped_12

    # When gold count exceeds cap, keep 100% of gold docs in canonical sorted order (never drop gold!)
    many_gold_pack = {
        "corpus": {f"g_{i:02d}": f"gold {i}" for i in range(15)},
        "queries": {f"q_{i:02d}": f"query {i}" for i in range(15)},
        "qrels": {f"q_{i:02d}": {f"g_{i:02d}": 1.0} for i in range(15)},
    }
    capped_gold, n_gold_all = showcase.select_capped_longembed_corpus(many_gold_pack, corpus_cap=10)
    assert len(capped_gold) == 15 and n_gold_all == 15
    assert capped_gold == sorted(capped_gold)

    # 2. fast-pplx & public-pplx both run capped LongEmbed + w512_ov64 windowed MaxSim
    monkeypatch.setattr(fs_bench, "wired_limit", lambda *_a, **_kw: nullcontext(None))
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "arm", lambda self: None)
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "check", lambda self: (SimpleNamespace(active_gb=1.0), None))
    monkeypatch.setattr(showcase, "load_lockfile", lambda *_a, **_kw: ({}, "locksha"))

    def _fake_le_subset(sub: str, **kw: Any) -> dict[str, Any]:
        cl = (kw.get("context_lengths") or [4096])[0]
        return {
            "subset": sub,
            "corpus": dict(big_corpus),
            "queries": {"q0": "passkey 98765", "q1": "passkey 54321"},
            "query_context_lengths": {"q0": cl, "q1": cl},
            "qrels": {"q0": {"z_gold_0": 1.0}, "q1": {"z_gold_1": 1.0}},
        }

    monkeypatch.setattr(showcase, "load_longembed_subset", _fake_le_subset)

    def _vec_for(txt: str) -> np.ndarray:
        if "98765" in txt:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if "54321" in txt:
            return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    mv_calls: list[dict[str, Any]] = []

    class _FakeFastPplx:
        def __init__(self, **_kw: Any) -> None:
            pass

        def encode_queries(self, txts: list[str], **_kw: Any) -> np.ndarray:
            return np.vstack([_vec_for(t) for t in txts])

        def encode_documents(self, txts: list[str], **_kw: Any) -> np.ndarray:
            raise AssertionError("fast-pplx LongEmbed must use windowed MaxSim, not whole-doc encode_documents")

        def encode_documents_multivector(self, txts: list[str], **kw: Any) -> tuple[np.ndarray, np.ndarray]:
            mv_calls.append({"n_docs": len(txts), **kw})
            wins: list[np.ndarray] = []
            offs = [0]
            for t in txts:
                # Emit 2 windows per doc: distractor background + target signal window
                wins.append(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
                wins.append(_vec_for(t))
                offs.append(offs[-1] + 2)
            return np.vstack(wins), np.asarray(offs, dtype=np.int32)

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "fast_pplx", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_pplx.engine", SimpleNamespace(FastPplx=_FakeFastPplx))

    res_fast = showcase._execute_isolated_worker_task(
        {
            "kind": "bulk_indexing",
            "package": "fast-pplx",
            "context_lengths": [4096],
            "smoke": True,
        }
    )
    assert res_fast["status"] == "ok"
    assert res_fast["doc_pooling"] == showcase.DEFAULT_LONGEMBED_DOC_POOLING
    assert res_fast["longembed_corpus_cap"] == showcase.SMOKE_LONGEMBED_CORPUS_CAP
    assert res_fast["n_docs"] == 2 * showcase.SMOKE_LONGEMBED_CORPUS_CAP
    assert res_fast["n_gold_docs_seeded"] == 4
    assert res_fast["ndcg_at_10"] == pytest.approx(1.0)
    assert len(mv_calls) == 2
    assert all(c["window_tokens"] == 512 and c["overlap"] == 64 and c["context_tokens"] == 2048 for c in mv_calls)

    # public-pplx with enc_ctx also runs apples-to-apples w512_ov64 windowed MaxSim!
    ctx_calls: list[int] = []

    def _fake_enc_ctx(doc_groups: list[list[str]]) -> list[np.ndarray]:
        ctx_calls.append(len(doc_groups))
        return [np.vstack([_vec_for(ch) for ch in grp]) for grp in doc_groups]

    monkeypatch.setattr(
        opb_live,
        "build_public_cat1_adapter",
        lambda pkg, **kw: SimpleNamespace(
            enc_q=lambda txts: np.vstack([_vec_for(t) for t in txts]),
            enc_d=lambda txts: (_ for _ in ()).throw(AssertionError("should use enc_ctx windowed MaxSim")),
            enc_ctx=_fake_enc_ctx,
            close=lambda: None,
        ),
    )
    res_pub = showcase._execute_isolated_worker_task(
        {
            "kind": "bulk_indexing",
            "package": "public-pplx",
            "context_lengths": [4096],
            "smoke": True,
        }
    )
    assert res_pub["status"] == "ok"
    assert res_pub["doc_pooling"] == showcase.DEFAULT_LONGEMBED_DOC_POOLING
    assert res_pub["longembed_corpus_cap"] == showcase.SMOKE_LONGEMBED_CORPUS_CAP
    assert res_pub["n_docs"] == 2 * showcase.SMOKE_LONGEMBED_CORPUS_CAP
    assert res_pub["n_gold_docs_seeded"] == 4
    assert res_pub["ndcg_at_10"] == pytest.approx(1.0)
    assert ctx_calls == [12, 12]

    # 3. StockCacheKey separates longembed_corpus_cap and never collides with legacy uncapped keys
    dry_50 = showcase.run_bulk_indexing_workload(packages=["fast-pplx"], dry_run=True, longembed_corpus_cap=50)
    dry_100 = showcase.run_bulk_indexing_workload(packages=["fast-pplx"], dry_run=True, longembed_corpus_cap=100)
    k50 = {a["arm"]: a["stock_cache_manifest_sha"] for a in dry_50["arms"] if a["stock_cache_manifest_sha"]}
    k100 = {a["arm"]: a["stock_cache_manifest_sha"] for a in dry_100["arms"] if a["stock_cache_manifest_sha"]}
    assert k50["stock_vanilla"] != k100["stock_vanilla"]
    assert dry_50["longembed_corpus_cap"] == 50
    assert dry_50["longembed_doc_pooling"] == showcase.DEFAULT_LONGEMBED_DOC_POOLING
    # Legacy uncapped manifest_sha (extra_tag=None) must differ from capped key
    legacy_base = showcase.hashlib.sha256(
        json.dumps(
            {
                "workload": "bulk_indexing",
                "passage_cap": 1500,
                "ctx_lengths": list(showcase.DEFAULT_LONGEMBED_CONTEXT_LENGTHS),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    legacy_sha = showcase.fold_showcase_manifest_sha(legacy_base, workload="bulk_indexing", extra_tag=None)
    assert k50["stock_vanilla"] != legacy_sha


def test_w1_emb2_matched_max_length_and_cache_key_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import nullcontext
    import fast_shared.bench as fs_bench

    opb = _load_script("test_showcase_opb_emb2", "_outcome_public_backends.py")

    class _FakeMxArr:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def astype(self, _dt: Any) -> "_FakeMxArr":
            return self

        def __truediv__(self, other: "_FakeMxArr") -> "_FakeMxArr":
            return _FakeMxArr(self._arr / other._arr)

        def __array__(self, dtype: Any = None) -> np.ndarray:
            return np.asarray(self._arr, dtype=dtype or np.float32)

    fake_mx = SimpleNamespace(
        float32="float32",
        array=lambda x: _FakeMxArr(np.asarray(x, dtype=np.float32)),
        eval=lambda *a: None,
        synchronize=lambda: None,
        set_cache_limit=lambda _n: 0,
        maximum=lambda a, b: _FakeMxArr(np.maximum(np.asarray(a), b)),
        linalg=SimpleNamespace(
            norm=lambda a, axis=-1, keepdims=True: _FakeMxArr(np.linalg.norm(np.asarray(a), axis=axis, keepdims=keepdims))
        ),
    )
    tok_calls: list[dict[str, Any]] = []

    def _fake_tok(sub: list[str], *, padding: bool = True, truncation: bool = True, max_length: int = 512, return_tensors: str = "np") -> dict[str, np.ndarray]:
        del padding, truncation, return_tensors
        tok_calls.append({"n": len(sub), "max_length": max_length})
        return {"input_ids": np.ones((len(sub), 4), dtype=np.int32)}

    def _fake_mdl(**kw: Any) -> Any:
        n = int(np.asarray(kw["input_ids"]).shape[0])
        return SimpleNamespace(text_embeds=_FakeMxArr(np.ones((n, 8), dtype=np.float32)))

    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_vlm", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlx_vlm.embedding_loader", SimpleNamespace(load_embedding_model=lambda _p: _fake_mdl))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_a, **_kw: _fake_tok)),
    )
    monkeypatch.setattr(opb, "resolve_hf_snapshot", lambda _repo: tmp_path)

    # Default max_length=None preserves backwards-compatible 512
    ad_def = opb.build_public_cat1_adapter("public-embeddinggemma-2", tier="tier1")
    assert ad_def.max_length == 512
    ad_def.enc_d_nb(["short doc"] * 10)
    assert tok_calls[-1] == {"n": 10, "max_length": 512}

    # Explicit max_length=2048 encodes at 2048 and caps long-doc micro-batches to <= 8
    tok_calls.clear()
    ad_2k = opb.build_public_cat1_adapter("public-embeddinggemma-2", tier="tier1", max_length=2048)
    assert ad_2k.max_length == 2048
    vecs = ad_2k.enc_d_nb(["x" * 2500] * 12)
    assert vecs.shape == (12, 8)
    assert all(c["max_length"] == 2048 for c in tok_calls)
    assert [c["n"] for c in tok_calls] == [8, 4]

    # Showcase worker passes matched max_length=2048 to BOTH fast-embeddinggemma-2 & public-embeddinggemma-2
    monkeypatch.setattr(fs_bench, "wired_limit", lambda *_a, **_kw: nullcontext(None))
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "arm", lambda self: None)
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "check", lambda self: (SimpleNamespace(active_gb=1.0), None))
    monkeypatch.setattr(showcase, "load_lockfile", lambda *_a, **_kw: ({}, "locksha"))
    monkeypatch.setattr(
        showcase,
        "load_nanobeir_subset",
        lambda *_a, **_kw: {
            "corpus": {"d0": "science doc"},
            "queries": {"q0": "science query"},
            "qrels": {"q0": {"d0": 1.0}},
        },
    )
    monkeypatch.setattr(
        showcase,
        "load_legalbench_rag",
        lambda *_a, **_kw: {"corpus_texts": {"lb0": "clause text"}, "queries": []},
    )
    fast_emb2_ml: list[int | None] = []

    class _FakeEmb2:
        def __init__(self, **_kw: Any) -> None:
            pass

        def encode_texts(self, txts: list[str], **kw: Any) -> np.ndarray:
            fast_emb2_ml.append(kw.get("max_length"))
            arr = np.ones((len(txts), 8), dtype=np.float32)
            arr /= np.linalg.norm(arr, axis=1, keepdims=True)
            return arr

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "fast_embeddinggemma_2", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_embeddinggemma_2.engine", SimpleNamespace(FastEmbeddingGemma2=_FakeEmb2))

    p_fast = showcase._execute_isolated_worker_task(
        {"kind": "bulk_indexing", "package": "fast-embeddinggemma-2", "passage_cap": 10, "smoke": True}
    )
    assert p_fast["status"] == "ok" and p_fast["max_length"] == 2048
    assert fast_emb2_ml == [2048, 2048, 2048]

    pub_ml_seen: list[int | None] = []
    import _outcome_public_backends as opb_live

    monkeypatch.setattr(
        opb_live,
        "build_public_cat1_adapter",
        lambda pkg, **kw: (
            pub_ml_seen.append(kw.get("max_length"))
            or SimpleNamespace(
                max_length=kw.get("max_length"),
                enc_q_nb=lambda txts: np.ones((len(txts), 8), dtype=np.float32) / np.sqrt(8.0),
                enc_d_nb=lambda txts: np.ones((len(txts), 8), dtype=np.float32) / np.sqrt(8.0),
                close=lambda: None,
            )
        ),
    )
    p_pub = showcase._execute_isolated_worker_task(
        {"kind": "bulk_indexing", "package": "public-embeddinggemma-2", "passage_cap": 10, "smoke": True}
    )
    assert p_pub["status"] == "ok" and p_pub["max_length"] == 2048
    assert pub_ml_seen == [2048]

    # Stock cache key separates max_length=2048 from 512
    dry_2k = showcase.run_bulk_indexing_workload(packages=["fast-embeddinggemma-2"], dry_run=True, emb2_max_length=2048)
    dry_512 = showcase.run_bulk_indexing_workload(packages=["fast-embeddinggemma-2"], dry_run=True, emb2_max_length=512)
    s_2k = {a["arm"]: a["stock_cache_manifest_sha"] for a in dry_2k["arms"] if a["stock_cache_manifest_sha"]}
    s_512 = {a["arm"]: a["stock_cache_manifest_sha"] for a in dry_512["arms"] if a["stock_cache_manifest_sha"]}
    assert s_2k["stock_vanilla"] != s_512["stock_vanilla"]


def test_w3_ovis_weight_and_dpi_honesty_and_cache_key_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import nullcontext
    import fast_shared.bench as fs_bench
    import _outcome_public_backends as opb_live

    # 1. resolve_public_cat5_vlm_snapshot prefers staged ovisocr3_8bit, falls back to HF OvisOCR2-8bit
    staged_o3 = tmp_path / "ovisocr3_8bit"
    staged_o3.mkdir()
    (staged_o3 / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    (staged_o3 / "model.safetensors").write_bytes(b"weights")

    hf_o2 = tmp_path / "hf" / "snapshots" / "sha_o2"
    hf_o2.mkdir(parents=True)
    (hf_o2 / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    (hf_o2 / "model.safetensors").write_bytes(b"weights_o2")

    monkeypatch.setenv("FAST_OCR_OVIS3_MODEL_DIR", str(staged_o3))
    monkeypatch.setattr(
        opb_live,
        "resolve_hf_snapshot",
        lambda repo: hf_o2 if repo == "mlx-community/OvisOCR2-8bit" else None,
    )
    snap3, mid3 = opb_live.resolve_public_cat5_vlm_snapshot("public-ovis-mlx-vlm")
    assert snap3 == staged_o3.resolve() and mid3 == "ovisocr3_8bit"

    # Without staged ovisocr3_8bit, cleanly falls back to OvisOCR2-8bit
    monkeypatch.setenv("FAST_OCR_OVIS3_MODEL_DIR", str(tmp_path / "missing_o3"))
    monkeypatch.setattr(opb_live.Path, "home", classmethod(lambda cls: tmp_path / "empty_home"))
    snap2, mid2 = opb_live.resolve_public_cat5_vlm_snapshot("public-ovis-mlx-vlm")
    assert snap2 == hf_o2 and mid2 == "mlx-community/OvisOCR2-8bit"

    # 2. W3 dry-run folds BOTH model_id and render_dpi into StockCacheKey
    monkeypatch.setenv("FAST_OCR_OVIS3_MODEL_DIR", str(staged_o3))
    dry_o3_300 = showcase.run_mixed_pdf_ocr_workload(dry_run=True, render_dpi=300)
    dry_o3_144 = showcase.run_mixed_pdf_ocr_workload(dry_run=True, render_dpi=144)
    monkeypatch.setenv("FAST_OCR_OVIS3_MODEL_DIR", str(tmp_path / "missing_o3"))
    dry_o2_300 = showcase.run_mixed_pdf_ocr_workload(dry_run=True, render_dpi=300)

    arm_o3_300 = {a["arm"]: a for a in dry_o3_300["arms"]}["public_ovis_mlx_vlm"]
    arm_o3_144 = {a["arm"]: a for a in dry_o3_144["arms"]}["public_ovis_mlx_vlm"]
    arm_o2_300 = {a["arm"]: a for a in dry_o2_300["arms"]}["public_ovis_mlx_vlm"]
    assert arm_o3_300["model_id"] == "ovisocr3_8bit" and arm_o3_300["render_dpi"] == 300
    assert arm_o2_300["model_id"] == "mlx-community/OvisOCR2-8bit" and arm_o2_300["render_dpi"] == 300
    assert len({arm_o3_300["stock_cache_key"], arm_o3_144["stock_cache_key"], arm_o2_300["stock_cache_key"]}) == 3

    # 3. Worker executes fast-ocr at dpi=300 and public-ovis-mlx-vlm at scale=300/72, recording model_id & render_dpi
    monkeypatch.setattr(fs_bench, "wired_limit", lambda *_a, **_kw: nullcontext(None))
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "arm", lambda self: None)
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "check", lambda self: (SimpleNamespace(active_gb=1.0), None))
    monkeypatch.setattr(showcase, "load_lockfile", lambda *_a, **_kw: ({}, "locksha"))
    monkeypatch.setattr(showcase, "load_olmocr_bench", lambda **_kw: [])
    monkeypatch.setattr(showcase, "load_us_gov_ocr", lambda **_kw: [])

    fast_dpis: list[int | None] = []

    class _FakeFastOcrWithDpi:
        def __init__(self, *, backend: str = "auto") -> None:
            del backend
            self._ovis = SimpleNamespace(model_dir=Path("/cache/ovisocr3_x4v"))

        def ocr_pdf(
            self,
            pdf_path: str,
            *,
            dpi: int = 300,
            page_indices: list[int] | None = None,
            use_native_text: bool | None = None,
        ) -> list[Any]:
            del pdf_path, page_indices, use_native_text
            fast_dpis.append(dpi)
            return [SimpleNamespace(markdown="page md", text="page md")]

        def ocr_image(self, img_path: str) -> Any:
            del img_path
            return SimpleNamespace(markdown="img md", text="img md")

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "fast_ocr", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_ocr.pipeline", SimpleNamespace(FastOCR=_FakeFastOcrWithDpi))

    p_fast_ocr = showcase._execute_isolated_worker_task(
        {
            "kind": "mixed_pdf_ocr",
            "arm": "fast_ocr_raster",
            "package": "fast-ocr",
            "ocr_backend": "ovis",
            "native_text_bypass": False,
            "render_dpi": 300,
            "smoke": True,
        }
    )
    assert p_fast_ocr["status"] == "ok"
    assert p_fast_ocr["model_id"] == "ovisocr3_x4v"
    assert p_fast_ocr["render_dpi"] == 300
    assert fast_dpis and all(d == 300 for d in fast_dpis)

    # public-ovis-mlx-vlm must render PDF pages at scale = 300/72 (NOT 2.0!)
    seen_scales: list[float] = []

    class _FakePdfPage:
        def render(self, *, scale: float = 1.0) -> Any:
            seen_scales.append(scale)
            return SimpleNamespace(to_pil=lambda: object())

        def close(self) -> None:
            pass

    class _FakePdfDoc:
        def __init__(self, _path: str) -> None:
            pass

        def __getitem__(self, _idx: int) -> _FakePdfPage:
            return _FakePdfPage()

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "pypdfium2", SimpleNamespace(PdfDocument=_FakePdfDoc))
    monkeypatch.setitem(
        sys.modules,
        "PIL",
        SimpleNamespace(Image=SimpleNamespace(open=lambda _p: SimpleNamespace(convert=lambda _m: object()))),
    )
    monkeypatch.setattr(
        opb_live,
        "build_public_cat5_adapter",
        lambda pkg: SimpleNamespace(
            default_label="ovis_mlx_vlm",
            model_id="ovisocr3_8bit",
            ocr_pdf_page_fn=None,
            ocr_image_fn=lambda img: ("ocr text", "stop", {"model_id": "ovisocr3_8bit"}),
            close=lambda: None,
        ),
    )
    p_pub_ocr = showcase._execute_isolated_worker_task(
        {
            "kind": "mixed_pdf_ocr",
            "arm": "public_ovis_mlx_vlm",
            "package": "public-ovis-mlx-vlm",
            "render_dpi": 300,
            "smoke": True,
        }
    )
    assert p_pub_ocr["status"] == "ok"
    assert p_pub_ocr["model_id"] == "ovisocr3_8bit"
    assert p_pub_ocr["render_dpi"] == 300
    assert seen_scales and all(sc == pytest.approx(300.0 / 72.0) for sc in seen_scales)

    # HF snapshot directory under .../models--<org>--<repo>/snapshots/<sha> decodes cleanly to <org>/<repo>
    hf_ocr_mock = SimpleNamespace(
        _ovis=SimpleNamespace(
            model_dir=Path("/cache/hub/models--mlx-community--OvisOCR2-8bit/snapshots/703d23a97d7e6474c7b53e991d6606362d10773f")
        )
    )
    assert showcase._resolve_fast_ocr_model_id(hf_ocr_mock) == "mlx-community/OvisOCR2-8bit"


def test_w2b_public_gpt_oss_incomplete_snapshot_validation_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opb = _load_script("test_showcase_opb_gptoss", "_outcome_public_backends.py")

    load_calls: list[str] = []
    fake_mx = SimpleNamespace(synchronize=lambda: None)
    fake_mlx_lm = SimpleNamespace(
        load=lambda path: (load_calls.append(str(path)) or object(), SimpleNamespace(eos_token_id=2)),
        batch_generate=lambda *_a, **_kw: SimpleNamespace(texts=[]),
    )
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)

    # 1. Incomplete README.md-only Q8 cache + missing Q4 -> raises clear FileNotFoundError BEFORE mlx_lm.load!
    bad_q8 = tmp_path / "gpt_oss_q8_incomplete"
    bad_q8.mkdir()
    (bad_q8 / "README.md").write_text("# incomplete cache\n", encoding="utf-8")

    monkeypatch.setattr(
        opb,
        "resolve_hf_snapshot",
        lambda repo: bad_q8 if repo == "mlx-community/gpt-oss-20b-MXFP4-Q8" else None,
    )
    with pytest.raises(FileNotFoundError, match=r"Incomplete HF snapshot.*missing config\.json or \*\.safetensors"):
        opb.build_public_llm_adapter("public-gpt-oss", batch_size=4, host_mem_gb=48.0)
    assert load_calls == []

    # 2. Incomplete Q8 + complete Q4 -> skips broken Q8 and loads complete Q4!
    good_q4 = tmp_path / "gpt_oss_q4_complete"
    good_q4.mkdir()
    (good_q4 / "config.json").write_text('{"model_type": "gpt_oss"}', encoding="utf-8")
    (good_q4 / "model.safetensors").write_bytes(b"real_weights")

    monkeypatch.setattr(
        opb,
        "resolve_hf_snapshot",
        lambda repo: bad_q8
        if repo == "mlx-community/gpt-oss-20b-MXFP4-Q8"
        else (good_q4 if repo == "mlx-community/gpt-oss-20b-MXFP4-Q4" else None),
    )
    ad = opb.build_public_llm_adapter("public-gpt-oss", batch_size=4, host_mem_gb=48.0)
    assert ad.default_label == "mlx_lm_mxfp4_q4"
    assert load_calls == [str(good_q4)]

    # stock_hf_model_files also skips incomplete Q8 and returns files from complete Q4!
    q4_files = opb.stock_hf_model_files("public-gpt-oss")
    assert set(q4_files) == {(good_q4 / "config.json").resolve(), (good_q4 / "model.safetensors").resolve()}

    # 3. Sharded model.safetensors.index.json validation: complete, partial, corrupt/empty, & path-traversal
    sharded_ok = tmp_path / "sharded_complete"
    sharded_ok.mkdir()
    (sharded_ok / "config.json").write_text('{"model_type": "gpt_oss"}', encoding="utf-8")
    (sharded_ok / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
    (sharded_ok / "model-00002-of-00002.safetensors").write_bytes(b"shard2")
    (sharded_ok / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w1": "model-00001-of-00002.safetensors", "w2": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    assert opb._has_complete_safetensors_snapshot(sharded_ok) is True

    sharded_partial = tmp_path / "sharded_partial"
    sharded_partial.mkdir()
    (sharded_partial / "config.json").write_text('{"model_type": "gpt_oss"}', encoding="utf-8")
    (sharded_partial / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
    (sharded_partial / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w1": "model-00001-of-00002.safetensors", "w2": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    assert opb._has_complete_safetensors_snapshot(sharded_partial) is False

    # Partial sharded Q8 falls back to complete Q4 (and raises FileNotFoundError if Q4 absent!)
    load_calls.clear()
    monkeypatch.setattr(
        opb,
        "resolve_hf_snapshot",
        lambda repo: sharded_partial if repo == "mlx-community/gpt-oss-20b-MXFP4-Q8" else None,
    )
    with pytest.raises(FileNotFoundError, match=r"Incomplete HF snapshot.*missing config\.json or \*\.safetensors"):
        opb.build_public_llm_adapter("public-gpt-oss", batch_size=4, host_mem_gb=48.0)
    assert load_calls == []

    monkeypatch.setattr(
        opb,
        "resolve_hf_snapshot",
        lambda repo: sharded_partial
        if repo == "mlx-community/gpt-oss-20b-MXFP4-Q8"
        else (good_q4 if repo == "mlx-community/gpt-oss-20b-MXFP4-Q4" else None),
    )
    ad_fb = opb.build_public_llm_adapter("public-gpt-oss", batch_size=4, host_mem_gb=48.0)
    assert ad_fb.default_label == "mlx_lm_mxfp4_q4"
    assert load_calls == [str(good_q4)]

    # Corrupt JSON, empty index, empty weight_map, and path-traversal shard name MUST all return False
    for case_name, idx_content in (
        ("corrupt_json", "{not valid json"),
        ("empty_index", ""),
        ("empty_weight_map", json.dumps({"weight_map": {}})),
        ("non_str_shard", json.dumps({"weight_map": {"w1": ["bad.safetensors"]}})),
        ("path_traversal", json.dumps({"weight_map": {"w1": "../good_q4/model.safetensors"}})),
    ):
        bad_dir = tmp_path / f"sharded_{case_name}"
        bad_dir.mkdir()
        (bad_dir / "config.json").write_text('{"model_type": "gpt_oss"}', encoding="utf-8")
        (bad_dir / "model.safetensors").write_bytes(b"decoy_shard")
        (bad_dir / "model.safetensors.index.json").write_text(idx_content, encoding="utf-8")
        assert opb._has_complete_safetensors_snapshot(bad_dir) is False, case_name

    # 4. Both missing -> raises Missing cached HF snapshot
    load_calls.clear()
    monkeypatch.setattr(opb, "resolve_hf_snapshot", lambda _repo: None)
    with pytest.raises(FileNotFoundError, match="Missing cached HF snapshot"):
        opb.build_public_llm_adapter("public-gpt-oss", batch_size=4, host_mem_gb=48.0)
    assert load_calls == []


def test_w2_etl_compact_schema_default_grammar_and_single_full_batch_call_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    import fast_shared.bench as fs_bench

    monkeypatch.setattr(fs_bench, "wired_limit", lambda *_a, **_kw: nullcontext(None))
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "arm", lambda self: None)
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "check", lambda self: (SimpleNamespace(active_gb=1.0), None))

    manifest, _ = showcase.load_showcase_etl_manifest()
    expected_compact_schema = json.dumps(manifest["shared_json_schema"], separators=(",", ":"), ensure_ascii=False)
    expected_indented_schema = json.dumps(manifest["shared_json_schema"], indent=2, ensure_ascii=False)
    assert len(expected_compact_schema) < len(expected_indented_schema)

    recorded_calls: list[dict[str, Any]] = []

    class _SpyFastQwen3:
        def __init__(self, **_kw: Any) -> None:
            pass

        def generate_batch(self, prompts: list[str], **kw: Any) -> Any:
            recorded_calls.append({"prompts": list(prompts), "kw": dict(kw)})
            return SimpleNamespace(
                items=[SimpleNamespace(text="{}", finish_reason="stop", completion_tokens=10) for _ in prompts]
            )

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "fast_qwen3", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_qwen3.engine", SimpleNamespace(FastQwen3Engine=_SpyFastQwen3))
    monkeypatch.setattr(
        showcase,
        "resolve_showcase_etl_items",
        lambda _m, **_kw: [{"id": f"doc_{i}", "text": f"body {i}"} for i in range(10)],
    )

    payload = showcase._execute_isolated_worker_task(
        {
            "kind": "shared_prefix_etl",
            "package": "fast-qwen3",
            "batch_size": 3,
            "decode_mode": "free_decode",
            "ignore_eos": False,
            "max_items": 10,
        }
    )
    assert payload["status"] == "ok"
    # MUST pass all 10 prompts in ONE single generate_batch call (zero external 3-doc slicing)!
    assert len(recorded_calls) == 1
    call0 = recorded_calls[0]
    assert len(call0["prompts"]) == 10
    assert call0["kw"]["batch_size"] == 3
    # MUST NOT override engine-default spaced JSON grammar with whitespace_flexible=True!
    assert "whitespace_flexible" not in call0["kw"]
    assert call0["kw"]["json_schema"] == manifest["shared_json_schema"]
    # MUST default max_tokens to 768 from configs/showcase_128_public_etl.json
    assert call0["kw"]["max_tokens"] == 768
    # MUST embed compact JSON schema (not indent=2 bloated schema) in system_prompt
    sys_p = str(call0["kw"]["system_prompt"])
    assert expected_compact_schema in sys_p
    assert expected_indented_schema not in sys_p


def test_bench_cpu_hybrid_tmm_cc_filtered50_and_vpack_v3_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = cpu_hybrid._build_arg_parser()
    assert parser.parse_args([]).fusion_mode == "tmm_cc"
    assert parser.parse_args(["--fusion-mode", "rrf"]).fusion_mode == "rrf"

    prep_calls = 0
    real_prep = cpu_hybrid.prepare_queries_cpu

    def _spy_prep(*args: Any, **kwargs: Any) -> Any:
        nonlocal prep_calls
        prep_calls += 1
        return real_prep(*args, **kwargs)

    monkeypatch.setattr(cpu_hybrid, "prepare_queries_cpu", _spy_prep)

    # Use n_docs=500 (not multiple of 128) to also verify exact computed selectivity != hardcoded 0.5!
    rep = cpu_hybrid.run_cpu_hybrid_benchmark(
        n_docs=500,
        dim=128,
        n_queries=4,
        k=10,
        cpu_backend="portable_cpp",
        repeats=2,
        smoke=True,
    )
    assert rep["config"]["fusion_mode"] == "tmm_cc"
    assert rep["config"]["include_filtered"] is True
    assert rep["config"]["include_vpack_v3"] is True
    assert rep["vpack_v3_warnings"] == []
    # prepare_queries_cpu MUST run inside the timed loops (many more calls than 1 pre-loop prep per index)
    assert prep_calls >= 15

    expected_sel = round(float(np.mean(((np.arange(500) // 64) % 2) == 0)), 4)
    assert expected_sel != 0.5  # 256/500 = 0.512

    by_op = {str(r["operation"]): r for r in rep["results"] if int(r.get("batch_q", 1)) == 1}
    # 50% selectivity allow_bitset filtered arms (fs-shg1 Part A)
    assert "numpy_fp32_filtered50" in by_op
    assert by_op["numpy_fp32_filtered50"]["selectivity"] == pytest.approx(expected_sel)
    for op in ("compact_int8_filtered50", "compact_binary_int8_filtered50"):
        assert op in by_op
        row = by_op[op]
        assert row["selectivity"] == pytest.approx(expected_sel)
        assert row["leaked_disallowed"] == 0
        assert float(row["recall_at_10"]) >= 0.85
        assert float(row["gpu_ram_gb"]) == 0.0
        assert float(row["qps"]) > 0.0

    # .vpack v3 e8_2b & l5_r4 (dg_55_75 default) dense + per-backend MaxSim arms
    for op in ("vpack_e8_2b_dense", "vpack_l5_r4_dense", "maxsim_e8_2b", "maxsim_l5_r4"):
        assert op in by_op, f"Missing expected vpack v3 arm {op}"
        row = by_op[op]
        assert float(row["gpu_ram_gb"]) == 0.0
        assert float(row["qps"]) > 0.0
        assert float(row["recall_at_10"]) >= 0.4
    assert by_op["vpack_l5_r4_dense"]["l5_compand_mode"] == "dg_55_75"
    assert by_op["maxsim_l5_r4"]["l5_compand_mode"] == "dg_55_75"
    assert by_op["maxsim_e8_2b"]["backend"] == "portable_cpp"
    assert by_op["maxsim_l5_r4"]["backend"] == "portable_cpp"
    assert by_op["maxsim_e8_2b"]["maxsim_dispatch"] in (
        "maxsim_fastscan",
        "vpack_score_maxsim",
        "dense_fastscan_maxsim",
    )

    md = cpu_hybrid.render_cpu_hybrid_markdown(rep)
    svg = cpu_hybrid.render_cpu_hybrid_pareto_svg(rep)
    assert "compact_int8_filtered50" in md and "vpack_l5_r4_dense" in md
    assert svg.lstrip().startswith("<svg ") and "nan" not in svg.lower() and "inf" not in svg.lower()


def test_showcase_w1_cpu_amx_w3_matched_weights_and_dvfs_hook_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    import fast_shared.bench as fs_bench
    import fast_shared.worker_hooks as fs_hooks

    # 0. P0 #3: Verify FastBgeSmall-style cpu_threads/cpu_encoder signature is detected as CPU-AMX capable
    class _BgeCpuAmxStyle:
        def __init__(
            self,
            *,
            default_mode: str = "hetero",
            cpu_threads: int = 0,
            cpu_encoder: Any = None,
            enable_ane: bool | None = None,
        ) -> None:
            pass

    class _LegacyGpuOnlyEncoder:
        def __init__(self, *, default_mode: str = "hetero", enable_ane: bool | None = None) -> None:
            pass

    assert showcase._encoder_cls_supports_cpu_amx(_BgeCpuAmxStyle) is True
    assert showcase._encoder_cls_supports_cpu_amx(_LegacyGpuOnlyEncoder) is False

    fake_root = tmp_path / "fake_repo"
    bge_eng_py = fake_root / "packages" / "fast-bge-small" / "src" / "fast_bge_small" / "engine.py"
    bge_eng_py.parent.mkdir(parents=True)
    bge_eng_py.write_text(
        "class FastBgeSmall:\n"
        "    def __init__(self, *, default_mode='hetero', cpu_threads=0, cpu_encoder=None):\n"
        "        pass\n",
        encoding="utf-8",
    )
    orig_repo_root = showcase._REPO_ROOT
    monkeypatch.setattr(showcase, "_REPO_ROOT", fake_root)
    assert showcase._package_supports_cpu_amx_no_mlx("fast-bge-small") is True
    monkeypatch.setattr(showcase, "_REPO_ROOT", orig_repo_root)

    # 1. W1 dry-run plans fast_cpu_amx for FastEmbeddingGemma2, omits on stock_mlx_only
    w1_dry = showcase.run_bulk_indexing_workload(
        packages=("fast-embeddinggemma-2",),
        dry_run=True,
        smoke=True,
    )
    arm_names = [a["arm"] for a in w1_dry["arms"]]
    assert "fast" in arm_names
    assert "fast_cpu_amx" in arm_names
    cpu_arm = next(a for a in w1_dry["arms"] if a["arm"] == "fast_cpu_amx")
    assert cpu_arm["encode_mode"] == "cpu"
    assert cpu_arm["cpu_amx"] is True
    assert cpu_arm["gpu_ram_gb"] == 0.0

    w1_stock_only = showcase.run_bulk_indexing_workload(
        packages=("fast-embeddinggemma-2",),
        dry_run=True,
        smoke=True,
        stock_mlx_only=True,
    )
    assert all(a["arm"] not in ("fast", "fast_cpu_amx") for a in w1_stock_only["arms"])

    # 2. W1 worker: CPU AMX skips wired_limit & DVFS prewarm AND passes enable_ane=False; GPU hetero calls BOTH!
    events: list[str] = []

    def _spy_wired_limit(*_a: Any, **_kw: Any) -> Any:
        events.append("wired_limit")
        return nullcontext(None)

    def _spy_dvfs() -> dict[str, Any]:
        events.append("dvfs_prewarm")
        return {"ran": True}

    monkeypatch.setattr(fs_bench, "wired_limit", _spy_wired_limit)
    monkeypatch.setattr(fs_hooks, "maybe_dvfs_prewarm_from_env", _spy_dvfs)
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "arm", lambda self: None)
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "check", lambda self: (SimpleNamespace(active_gb=0.5), None))
    monkeypatch.setattr(showcase, "load_lockfile", lambda *_a, **_kw: ({}, "deadbeef"))
    monkeypatch.setattr(
        showcase,
        "load_nanobeir_subset",
        lambda *_a, **_kw: {
            "corpus": {"d0": "alpha contract clause", "d1": "beta physics note"},
            "queries": {"q0": "alpha clause"},
            "qrels": {"q0": {"d0": 1.0}},
        },
    )
    monkeypatch.setattr(
        showcase,
        "load_legalbench_rag",
        lambda *_a, **_kw: {"corpus_texts": {"l0": "indemnity covenant text"}},
    )

    seen_emb_init: list[dict[str, Any]] = []

    class _SpyEmb2:
        def __init__(
            self,
            *,
            default_mode: str = "hetero",
            enable_ane: bool | None = None,
            **_kw: Any,
        ) -> None:
            seen_emb_init.append({"default_mode": default_mode, "enable_ane": enable_ane})

        def encode_texts(self, texts: list[str], **_kw: Any) -> np.ndarray:
            arr = np.ones((len(texts), 16), dtype=np.float32)
            for i, t in enumerate(texts):
                arr[i, 0] = 2.0 if "alpha" in t.lower() else 0.2
            return arr / np.linalg.norm(arr, axis=1, keepdims=True)

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "fast_embeddinggemma_2", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_embeddinggemma_2.engine", SimpleNamespace(FastEmbeddingGemma2=_SpyEmb2))

    # CPU AMX arm -> zero wired_limit, zero DVFS prewarm, gpu_ram_gb=0.0, enable_ane=False (P1 #5)
    events.clear()
    cpu_res = showcase._execute_isolated_worker_task(
        {
            "kind": "bulk_indexing",
            "package": "fast-embeddinggemma-2",
            "encode_mode": "cpu",
            "passage_cap": 8,
            "smoke": True,
        }
    )
    assert cpu_res["status"] == "ok"
    assert cpu_res["encode_mode"] == "cpu"
    assert cpu_res["cpu_amx"] is True
    assert cpu_res["gpu_ram_gb"] == 0.0
    assert seen_emb_init[-1] == {"default_mode": "cpu", "enable_ane": False}
    assert events == []

    # GPU hetero arm -> enters wired_limit AND triggers DVFS prewarm, enable_ane stays None
    events.clear()
    gpu_res = showcase._execute_isolated_worker_task(
        {
            "kind": "bulk_indexing",
            "package": "fast-embeddinggemma-2",
            "encode_mode": "hetero",
            "passage_cap": 8,
            "smoke": True,
        }
    )
    assert gpu_res["status"] == "ok"
    assert gpu_res["encode_mode"] == "hetero"
    assert not gpu_res.get("cpu_amx", False)
    assert seen_emb_init[-1] == {"default_mode": "hetero", "enable_ane": None}
    assert events == ["wired_limit", "dvfs_prewarm"]

    # FastBgeSmall rejecting default_mode="cpu" receives enable_ane=False & degrades gracefully to skipped_unsupported
    seen_bge_init: list[dict[str, Any]] = []

    class _NoCpuBge:
        def __init__(
            self,
            *,
            default_mode: str = "hetero",
            enable_ane: bool | None = None,
            **_kw: Any,
        ) -> None:
            seen_bge_init.append({"default_mode": default_mode, "enable_ane": enable_ane})
            if default_mode == "cpu":
                raise ValueError("default_mode must be gpu/ane/hetero")

    monkeypatch.setitem(sys.modules, "fast_bge_small", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_bge_small.engine", SimpleNamespace(FastBgeSmall=_NoCpuBge))
    bge_cpu_res = showcase._execute_isolated_worker_task(
        {
            "kind": "bulk_indexing",
            "package": "fast-bge-small",
            "encode_mode": "cpu",
            "passage_cap": 8,
            "smoke": True,
        }
    )
    assert bge_cpu_res["status"] == "skipped_unsupported"
    assert bge_cpu_res["gpu_ram_gb"] == 0.0
    assert seen_bge_init[-1] == {"default_mode": "cpu", "enable_ane": False}

    # 3. W3 matched_weights transparency (False when ovisocr3_x4v vs ovisocr3_8bit, True when matched)
    import _outcome_public_backends as opb

    monkeypatch.setattr(showcase, "_resolve_fast_ocr_model_id", lambda *_a, **_kw: "ovisocr3_x4v")
    monkeypatch.setattr(opb, "resolve_public_cat5_vlm_snapshot", lambda *_a, **_kw: (Path("/tmp/fake"), "ovisocr3_8bit"))
    w3_diff = showcase.run_mixed_pdf_ocr_workload(dry_run=True, smoke=True)
    assert w3_diff["fast_model_id"] == "ovisocr3_x4v"
    assert w3_diff["stock_model_id"] == "ovisocr3_8bit"
    assert w3_diff["matched_weights"] is False
    md_diff = showcase.render_showcase_markdown(
        {"host": {"chip": "Apple M5", "mem_gb": 24.0}, "selected_workloads": ["mixed_pdf_ocr"], "workloads": {"mixed_pdf_ocr": w3_diff}}
    )
    assert "`matched_weights=False`" in md_diff and "ovisocr3_x4v" in md_diff and "ovisocr3_8bit" in md_diff

    monkeypatch.setattr(showcase, "_resolve_fast_ocr_model_id", lambda *_a, **_kw: "ovisocr3_8bit")
    w3_same = showcase.run_mixed_pdf_ocr_workload(dry_run=True, smoke=True)
    assert w3_same["matched_weights"] is True


def test_showcase_w6_interactive_multiturn_arms_and_gates_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    import fast_shared.bench as fs_bench
    import fast_shared.worker_hooks as fs_hooks

    assert showcase.parse_workloads_arg("interactive_multiturn") == ["interactive_multiturn"]
    assert "interactive_multiturn" in showcase.parse_workloads_arg("all")

    w6_dry = showcase.run_interactive_multiturn_workload(packages=("fast-gemma4",), dry_run=True, smoke=True)
    assert w6_dry["status"] == "dry_run"
    assert [a["arm"] for a in w6_dry["arms"]] == ["arm_6a_prefix_disk_resume", "arm_6b_session_suffix_b1"]
    assert w6_dry["approx_shared_tokens"] >= 1024

    w6_stock = showcase.run_interactive_multiturn_workload(dry_run=True, smoke=True, stock_mlx_only=True)
    assert w6_stock["arms"] == []

    # Live mocked worker test for both Arm 6A (PrefixDiskStore+LoomKV) & Arm 6B (SessionSuffixTree B=1 ABBA)
    events: list[str] = []

    def _spy_wired_limit(*_a: Any, **_kw: Any) -> Any:
        events.append("wired_limit")
        return nullcontext(None)

    def _spy_dvfs() -> dict[str, Any]:
        events.append("dvfs_prewarm")
        return {"ran": True}

    monkeypatch.setattr(fs_bench, "wired_limit", _spy_wired_limit)
    monkeypatch.setattr(fs_hooks, "maybe_dvfs_prewarm_from_env", _spy_dvfs)
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "arm", lambda self: None)
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "check", lambda self: (SimpleNamespace(active_gb=2.0), None))

    gen_calls: list[dict[str, Any]] = []
    init_kwargs_seen: list[dict[str, Any]] = []
    drafter_clears: list[int] = []
    simulate_disk_miss = {"enabled": False}

    class _FakePrefixDisk:
        def __init__(self, root_dir: str) -> None:
            self.root_dir = root_dir
            self.segments = 0
            self.disk_hits = 0

        def clear(self) -> None:
            self.segments = 0

        def stats(self) -> dict[str, Any]:
            return {"root_dir": self.root_dir, "segments": self.segments, "disk_hits": self.disk_hits}

    class _FakePrefixTree:
        def __init__(self, disk: _FakePrefixDisk) -> None:
            self._disk = disk
            self.ram_entries = 0

        def clear(self) -> None:
            self.ram_entries = 0

        def flush_to_disk(self) -> int:
            flushed = self.ram_entries
            self._disk.segments += flushed
            return flushed

    class _SpyW6Engine:
        def __init__(self, **kw: Any) -> None:
            init_kwargs_seen.append(dict(kw))
            self.prefix_disk_store = _FakePrefixDisk(str(kw["prefix_disk_dir"])) if kw.get("prefix_disk_dir") else None
            self.prefix_tree = _FakePrefixTree(self.prefix_disk_store or _FakePrefixDisk("/tmp/unused"))

        def clear_session_drafters(self, session_id: str | None = None) -> int:
            drafter_clears.append(1)
            return 1

        def generate(
            self,
            prompt: str,
            *,
            system_prompt: str | None = None,
            max_tokens: int = 16,
            temperature: float = 0.0,
            speculative: bool | None = None,
            session_id: str | None = None,
        ) -> Any:
            gen_calls.append(
                {
                    "prompt": prompt,
                    "has_sys": bool(system_prompt),
                    "max_tokens": max_tokens,
                    "speculative": speculative,
                    "session_id": session_id,
                }
            )
            if system_prompt:
                if (
                    not simulate_disk_miss["enabled"]
                    and self.prefix_tree.ram_entries == 0
                    and self.prefix_disk_store is not None
                    and self.prefix_disk_store.segments > 0
                ):
                    self.prefix_disk_store.disk_hits += 1
                self.prefix_tree.ram_entries = 1
            toks = [101 + (i % 7) for i in range(max(1, min(max_tokens, 6)))]
            return SimpleNamespace(text="def safe_dispatch_04(): pass", token_ids=toks, completion_tokens=len(toks))

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "fast_gemma4", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_gemma4.engine", SimpleNamespace(FastGemma4Engine=_SpyW6Engine))
    monkeypatch.setitem(sys.modules, "fast_qwen3", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_qwen3.engine", SimpleNamespace(FastQwen3Engine=_SpyW6Engine))

    # Arm 6A: PrefixDiskStore + LoomKV resume TTFT, distinct Turn-1/Turn-2 prompts, real disk_hits delta, strip root_dir
    for pkg in ("fast-gemma4", "fast-qwen3"):
        events.clear()
        gen_calls.clear()
        init_kwargs_seen.clear()
        drafter_clears.clear()
        res_6a = showcase._execute_isolated_worker_task(
            {"kind": "interactive_multiturn", "arm": "arm_6a_prefix_disk_resume", "package": pkg, "smoke": True}
        )
        # P0 #1: disable_mtp MUST pass mtp_drafter=False (not None!)
        assert init_kwargs_seen[-1]["mtp_drafter"] is False
        assert res_6a["status"] == "ok"
        assert res_6a["exact_token_id_parity"] is True
        assert res_6a["token_drift_count"] == 0
        assert res_6a["parity_pass"] is True
        assert res_6a["flushed_disk_segments"] >= 1
        assert res_6a["disk_hits_delta"] >= 1
        assert res_6a["parity_disk_hits_delta"] >= 1
        assert res_6a["disk_resume_verified"] is True
        assert res_6a["prefix_disk_stats"]["disk_hits"] >= 2
        # P2 #12: ephemeral temp root_dir MUST be stripped from serialized prefix_disk_stats
        assert "root_dir" not in res_6a["prefix_disk_stats"]
        assert res_6a["cold_ttft_ms"] > 0.0 and res_6a["warm_disk_resume_ttft_ms"] > 0.0
        # P0 #2: shader prewarm ran BOTH speculative=False AND speculative=True on shared_sys, then cleared drafters
        assert gen_calls[0]["has_sys"] is True and gen_calls[0]["speculative"] is False
        assert gen_calls[1]["has_sys"] is True and gen_calls[1]["speculative"] is True
        assert gen_calls[1]["session_id"] == "showcase_w6_shader_warmup"
        assert len(drafter_clears) >= 1
        # P1 #4: Turn-1 cold seed prompt and Turn-2 warm resume prompt MUST be distinct!
        assert gen_calls[2]["prompt"] != gen_calls[3]["prompt"]
        assert events == ["wired_limit", "dvfs_prewarm"]

    # Arm 6A fail-closed when L2 PrefixDiskStore records zero disk hits
    simulate_disk_miss["enabled"] = True
    res_6a_miss = showcase._execute_isolated_worker_task(
        {"kind": "interactive_multiturn", "arm": "arm_6a_prefix_disk_resume", "package": "fast-gemma4", "smoke": True}
    )
    simulate_disk_miss["enabled"] = False
    assert res_6a_miss["status"] == "failed"
    assert res_6a_miss["disk_hits_delta"] == 0
    assert res_6a_miss["disk_resume_verified"] is False
    assert res_6a_miss["parity_pass"] is False

    # Arm 6B: SessionSuffixTree B=1 paired ABBA speculative decode vs vanilla with exact SHA-256 parity
    events.clear()
    gen_calls.clear()
    init_kwargs_seen.clear()
    drafter_clears.clear()
    res_6b = showcase._execute_isolated_worker_task(
        {"kind": "interactive_multiturn", "arm": "arm_6b_session_suffix_b1", "package": "fast-gemma4", "smoke": True}
    )
    assert init_kwargs_seen[-1]["mtp_drafter"] is False
    assert res_6b["status"] == "ok"
    assert res_6b["schedule"] == "ABBA"
    assert [w["mode"] for w in res_6b["abba_walls_sec"]] == ["vanilla", "session_suffix", "session_suffix", "vanilla"]
    assert res_6b["exact_sha256_parity"] is True
    assert res_6b["exact_token_id_parity"] is True
    assert res_6b["parity_pass"] is True
    assert res_6b["vanilla_tok_per_sec"] > 0.0 and res_6b["session_suffix_tok_per_sec"] > 0.0
    assert res_6b["speedup_x"] > 0.0
    # Prewarm + 4 ABBA legs -> clear_session_drafters called >= 5 times with distinct per-leg session_ids
    assert len(drafter_clears) >= 5
    spec_sids = {c["session_id"] for c in gen_calls[2:] if c["speculative"] is True}
    assert spec_sids == {"showcase_w6_session_suffix_leg1", "showcase_w6_session_suffix_leg2"}
    assert events == ["wired_limit", "dvfs_prewarm"]

    # Gate evaluation + comparison + Markdown rendering for W6
    rep_ok = {
        "host": {"chip": "Apple M5", "mem_gb": 24.0},
        "selected_workloads": ["interactive_multiturn"],
        "workloads": {
            "interactive_multiturn": {
                "status": "ok",
                "arms": [
                    {**res_6a, "package": "fast-gemma4", "swap_delta_mib": 0.0},
                    {**res_6b, "package": "fast-gemma4", "swap_delta_mib": 0.0},
                ],
            }
        },
    }
    g_ok = showcase.evaluate_showcase_gates(rep_ok)
    assert g_ok["passed"] is True

    rep_bad_parity = {
        "workloads": {
            "interactive_multiturn": {
                "status": "ok",
                "arms": [
                    {
                        "package": "fast-gemma4",
                        "arm": "arm_6a_prefix_disk_resume",
                        "status": "ok",
                        "flushed_disk_segments": 1,
                        "disk_hits_delta": 1,
                        "parity_pass": False,
                        "swap_delta_mib": 0.0,
                    }
                ],
            }
        }
    }
    g_bad = showcase.evaluate_showcase_gates(rep_bad_parity)
    assert g_bad["passed"] is False
    assert any("parity check" in f for f in g_bad["failures"])

    # P1 #4: evaluate_showcase_gates MUST fail closed on Arm 6A when disk_hits_delta == 0
    rep_bad_disk = {
        "workloads": {
            "interactive_multiturn": {
                "status": "ok",
                "arms": [
                    {
                        "package": "fast-gemma4",
                        "arm": "arm_6a_prefix_disk_resume",
                        "status": "ok",
                        "flushed_disk_segments": 1,
                        "disk_hits_delta": 0,
                        "parity_pass": True,
                        "swap_delta_mib": 0.0,
                    }
                ],
            }
        }
    }
    g_bad_disk = showcase.evaluate_showcase_gates(rep_bad_disk)
    assert g_bad_disk["passed"] is False
    assert any("PrefixDiskStore hit verification" in f for f in g_bad_disk["failures"])

    cmp_rows = showcase.compare_showcase_reports(rep_ok, rep_ok)
    assert len(cmp_rows) == 2
    assert all(r["workload"] == "interactive_multiturn" for r in cmp_rows)
    md_w6 = showcase.render_showcase_markdown(rep_ok)
    assert "# fast-silicon Showcase Summary" in md_w6
    assert "## 6. Interactive Multi-Turn Resume & B=1 Speculative Decode" in md_w6
    assert "arm_6a_prefix_disk_resume" in md_w6 and "arm_6b_session_suffix_b1" in md_w6


def test_bench_cpu_hybrid_maxsim_fastscan_arg_order_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify e8_2b & l5_r4 MaxSim FastScan dispatch passes (scale_bias_f16, doc_offsets) in exact order."""
    from fast_shared.vpack_compressed import maxsim_aggregate_cpu

    e8_calls: list[dict[str, Any]] = []
    l5_calls: list[dict[str, Any]] = []
    real_e8_score = cpu_hybrid.ck.e8_2b_score_dense_fastscan
    real_l5_score = cpu_hybrid.ck.l5_r4_score_dense_fastscan

    def _fake_e8_maxsim_fastscan(
        q_c_rot: np.ndarray,
        q_const: np.ndarray,
        codes_u32: np.ndarray,
        scale_bias_f16: np.ndarray,
        doc_offsets: np.ndarray,
        *,
        symmetric: bool = True,
        cpu_backend: str = "auto",
        max_threads: int = 0,
    ) -> np.ndarray:
        assert scale_bias_f16.ndim == 2 and scale_bias_f16.shape[1] == 2
        assert doc_offsets.ndim == 1 and int(doc_offsets[0]) == 0
        e8_calls.append(
            {
                "sb_shape": tuple(scale_bias_f16.shape),
                "offs_shape": tuple(doc_offsets.shape),
                "cpu_backend": cpu_backend,
            }
        )
        tok_sc = real_e8_score(
            q_c_rot,
            q_const,
            codes_u32,
            scale_bias_f16,
            symmetric=symmetric,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
        return maxsim_aggregate_cpu(tok_sc, doc_offsets)

    def _fake_l5_maxsim_fastscan(
        q_c_rot: np.ndarray,
        q_const: np.ndarray,
        codes_u32: np.ndarray,
        scale_bias_f16: np.ndarray,
        doc_offsets: np.ndarray,
        *,
        symmetric: bool = True,
        compand_mode: str = "dg_55_75",
        cpu_backend: str = "auto",
        max_threads: int = 0,
    ) -> np.ndarray:
        assert scale_bias_f16.ndim == 2 and scale_bias_f16.shape[1] == 2
        assert doc_offsets.ndim == 1 and int(doc_offsets[0]) == 0
        l5_calls.append(
            {
                "sb_shape": tuple(scale_bias_f16.shape),
                "offs_shape": tuple(doc_offsets.shape),
                "compand_mode": compand_mode,
                "cpu_backend": cpu_backend,
            }
        )
        tok_sc = real_l5_score(
            q_c_rot,
            q_const,
            codes_u32,
            scale_bias_f16,
            symmetric=symmetric,
            compand_mode=compand_mode,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
        return maxsim_aggregate_cpu(tok_sc, doc_offsets)

    monkeypatch.setattr(cpu_hybrid.ck, "e8_2b_score_maxsim_fastscan", _fake_e8_maxsim_fastscan, raising=False)
    monkeypatch.setattr(cpu_hybrid.ck, "l5_r4_score_maxsim_fastscan", _fake_l5_maxsim_fastscan, raising=False)

    rep = cpu_hybrid.run_cpu_hybrid_benchmark(
        n_docs=256,
        dim=128,
        n_queries=4,
        k=10,
        cpu_backend="portable_cpp",
        maxsim_docs=64,
        maxsim_tokens_per_doc=16,
        repeats=2,
        smoke=True,
    )
    by_op = {str(r["operation"]): r for r in rep["results"] if int(r.get("batch_q", 1)) == 1}
    assert by_op["maxsim_e8_2b"]["maxsim_dispatch"] == "maxsim_fastscan"
    assert by_op["maxsim_l5_r4"]["maxsim_dispatch"] == "maxsim_fastscan"
    assert len(e8_calls) >= 3 and all(c["cpu_backend"] == "portable_cpp" for c in e8_calls)
    assert len(l5_calls) >= 3 and all(c["cpu_backend"] == "portable_cpp" for c in l5_calls)
    assert all(c["compand_mode"] == "dg_55_75" for c in l5_calls)


