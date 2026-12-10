"""CPU unit tests for Wave 1.0 Stream 1A `scripts/bench_lib` modules."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from bench_lib import (  # type: ignore[import-not-found]
    CANONICAL_HOME_PKG,
    CANONICAL_KEY_FIELDS,
    COREML_REPO_IDS,
    HEAVY_PACKAGES,
    LLM_PACKAGES,
    PUBLIC_FOR_FAST_PACKAGE,
    SPEC_BY_NAME,
    STOCK_MLX_FOR_FAST_PACKAGE,
    STOCK_MLX_PAIR_FILTERS,
    StockCacheKey,
    _compare_record_key,
    chip_slug,
    compare_gauntlet_reports,
    compute_stock_mlx_comparisons,
    lookup_stock_baseline,
    make_stock_cache_key,
    resolve_coreai_bundle,
    resolve_coreai_python,
    resolve_coreml_compiled_model,
    resolve_hf_snapshot,
    resolve_package_home,
    resolve_pplx_mlx_path,
    store_stock_baseline,
)


def _load_script(name: str, filename: str) -> ModuleType:
    path = _SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Registry consistency across benchmark_outcomes, benchmark_hardest, hardest.py
# ---------------------------------------------------------------------------


def test_registry_matches_outcomes_hardest_and_outcome_eval_cpu() -> None:
    import fast_shared.bench as bench_mod
    from fast_shared.outcome_eval import hardest as oe_hardest

    bo = _load_script("test_w10_reg_outcomes", "benchmark_outcomes.py")
    bh = _load_script("test_w10_reg_hardest", "benchmark_hardest.py")

    assert STOCK_MLX_FOR_FAST_PACKAGE == oe_hardest.STOCK_MLX_FOR_FAST_PACKAGE
    assert HEAVY_PACKAGES == oe_hardest.HEAVY_PACKAGES
    assert STOCK_MLX_PAIR_FILTERS == bh._STOCK_MLX_PAIR_FILTERS
    assert LLM_PACKAGES == bh._LLM_PACKAGES
    assert PUBLIC_FOR_FAST_PACKAGE == bo.PUBLIC_FOR_FAST_PACKAGE
    assert CANONICAL_HOME_PKG == bo._CANONICAL_HOME_PKG
    assert CANONICAL_HOME_PKG == bench_mod._CANONICAL_HOME_PKG_MAP
    assert set(SPEC_BY_NAME.keys()) == set(bo._SPEC_BY_NAME.keys())

    # Every stock pair filter references registered packages.
    for fast_pkg, _backend, stock_pkg in STOCK_MLX_PAIR_FILTERS:
        assert fast_pkg in SPEC_BY_NAME
        assert stock_pkg in SPEC_BY_NAME
        assert stock_pkg in STOCK_MLX_FOR_FAST_PACKAGE[fast_pkg]


# ---------------------------------------------------------------------------
# 2. Content-addressed stock MLX baseline cache
# ---------------------------------------------------------------------------


def _sample_key_kwargs() -> dict[str, Any]:
    return {
        "stock_pkg": "public-qwen4",
        "model_snapshot_sha": "snap_abc1234",
        "manifest_sha": "man_def5678",
        "lock_sha": "lock_999000",
        "chip": "Apple M4 Pro",
        "mem_gb": 48.0,
        "macos_ver": "26.6",
        "mlx_ver": "0.32.4",
        "backend_pkg_ver": "mlx-vlm==0.8.0",
        "omlx_patched": False,
        "length_sorted": True,
        "batch_size": 4,
    }


def test_stock_cache_full_12_field_invalidation_and_normalization_cpu() -> None:
    assert len(CANONICAL_KEY_FIELDS) == 12
    base_kw = _sample_key_kwargs()
    base_key = make_stock_cache_key(**base_kw)
    assert len(base_key) == 64

    # Equivalent normalized representations hash identically.
    norm_kw = {**base_kw, "mem_gb": 48, "batch_size": "4", "chip": " Apple M4 Pro "}
    assert make_stock_cache_key(**norm_kw) == base_key
    assert StockCacheKey(**base_kw).digest() == base_key

    # Mutating EVERY SINGLE ONE of the 12 canonical fields MUST invalidate the key!
    mutations: dict[str, Any] = {
        "stock_pkg": "public-gemma4",
        "model_snapshot_sha": "snap_zzz9999",
        "manifest_sha": "man_changed",
        "lock_sha": "lock_changed",
        "chip": "Apple M5",
        "mem_gb": 24.0,
        "macos_ver": "27.2.1",
        "mlx_ver": "0.33.0",
        "backend_pkg_ver": "mlx-vlm==0.8.1",
        "omlx_patched": True,
        "length_sorted": False,
        "batch_size": 8,
    }
    assert set(mutations.keys()) == set(CANONICAL_KEY_FIELDS)
    for field_name, mutated_val in mutations.items():
        mut_key = make_stock_cache_key(**{**base_kw, field_name: mutated_val})
        assert mut_key != base_key, f"Changing {field_name} failed to invalidate stock cache key"


def test_stock_cache_hit_miss_committed_readonly_and_refresh_cpu(tmp_path: Path) -> None:
    local_dir = tmp_path / "artifacts" / "stock_cache"
    committed_dir = tmp_path / "docs" / "benchmarks" / "baselines"
    key_obj = StockCacheKey(**_sample_key_kwargs())
    key_hex = key_obj.digest()

    # 1. Cold miss.
    assert (
        lookup_stock_baseline(
            key_obj,
            local_cache_dir=local_dir,
            committed_baselines_dir=committed_dir,
        )
        is None
    )

    # 2. Seed read-only committed baseline under baselines/<chip_slug>/.
    chip_dir = committed_dir / chip_slug(key_obj.chip)
    chip_dir.mkdir(parents=True)
    committed_file = chip_dir / f"{key_obj.stock_pkg}__{key_hex}.json"
    committed_payload = {"results": [{"package": "public-qwen4", "objective_score_e2e": 0.81}]}
    committed_file.write_text(
        json.dumps({"schema_version": 1, "cache_key": key_hex, "payload": committed_payload}),
        encoding="utf-8",
    )

    hit_committed = lookup_stock_baseline(
        key_obj,
        local_cache_dir=local_dir,
        committed_baselines_dir=committed_dir,
    )
    assert hit_committed is not None
    assert hit_committed["cache_source"] == "committed_baseline"
    assert hit_committed["payload"] == committed_payload

    # Lookup by raw hex key alone (without chip/pkg hints) also resolves committed baseline.
    hit_by_hex = lookup_stock_baseline(
        key_hex,
        local_cache_dir=local_dir,
        committed_baselines_dir=committed_dir,
    )
    assert hit_by_hex is not None and hit_by_hex["cache_source"] == "committed_baseline"

    # 3. refresh=True bypasses committed baseline and local cache.
    assert (
        lookup_stock_baseline(
            key_obj,
            refresh=True,
            local_cache_dir=local_dir,
            committed_baselines_dir=committed_dir,
        )
        is None
    )

    # 4. store_stock_baseline writes ONLY to local_cache_dir (never mutates committed file) and takes precedence.
    refreshed_payload = {"results": [{"package": "public-qwen4", "objective_score_e2e": 0.83}]}
    written = store_stock_baseline(key_obj, refreshed_payload, local_cache_dir=local_dir)
    assert written.parent == local_dir.resolve()
    assert json.loads(committed_file.read_text(encoding="utf-8"))["payload"] == committed_payload

    hit_local = lookup_stock_baseline(
        key_obj,
        local_cache_dir=local_dir,
        committed_baselines_dir=committed_dir,
    )
    assert hit_local is not None
    assert hit_local["cache_source"] == "local_cache"
    assert hit_local["payload"] == refreshed_payload
    assert hit_local["key_fields"]["omlx_patched"] is False

    # 5. Corrupt or mismatched cache_key JSON is safely ignored (treated as miss).
    bad_key = make_stock_cache_key(**{**_sample_key_kwargs(), "omlx_patched": True})
    (local_dir / f"public-qwen4__{bad_key}.json").write_text('{"cache_key": "wrong"}', encoding="utf-8")
    assert lookup_stock_baseline(bad_key, stock_pkg="public-qwen4", local_cache_dir=local_dir, committed_baselines_dir=committed_dir) is None

    # 6. Committed baseline stored under compact chip-memory dir (e.g. m4pro_48gb) is discovered!
    m4_key = StockCacheKey(**{**_sample_key_kwargs(), "stock_pkg": "public-gemma4", "chip": "Apple M4 Pro"})
    m4_dir = committed_dir / "m4pro_48gb"
    m4_dir.mkdir(parents=True)
    m4_payload = {"results": [{"package": "public-gemma4", "objective_score_e2e": 0.77}]}
    (m4_dir / f"public-gemma4__{m4_key.digest()}.json").write_text(
        json.dumps({"schema_version": 1, "cache_key": m4_key.digest(), "payload": m4_payload}),
        encoding="utf-8",
    )
    hit_m4 = lookup_stock_baseline(m4_key, local_cache_dir=local_dir, committed_baselines_dir=committed_dir)
    assert hit_m4 is not None
    assert hit_m4["cache_source"] == "committed_baseline"
    assert hit_m4["payload"] == m4_payload

    # 7. P2 hardening: NaN/inf mem_gb, path/glob chars in cache_key, and Unicode digits in batch_size.
    with pytest.raises(ValueError, match="mem_gb"):
        make_stock_cache_key(**{**_sample_key_kwargs(), "mem_gb": float("nan")})
    with pytest.raises(ValueError, match="mem_gb"):
        make_stock_cache_key(**{**_sample_key_kwargs(), "mem_gb": float("inf")})
    for unsafe in ("../escape", "a/b", "a\\b", "dead*", "dead?", "dead[0]"):
        with pytest.raises(ValueError, match="disallowed"):
            lookup_stock_baseline(unsafe, local_cache_dir=local_dir, committed_baselines_dir=committed_dir)
        with pytest.raises(ValueError, match="disallowed"):
            store_stock_baseline(unsafe, {"x": 1}, local_cache_dir=local_dir)
    # Non-ASCII digit string (e.g. superscript '²') does not crash _normalize_batch_size.
    uni_key = make_stock_cache_key(**{**_sample_key_kwargs(), "batch_size": "²"})
    assert len(uni_key) == 64


# ---------------------------------------------------------------------------
# 3. Resolvers
# ---------------------------------------------------------------------------


def test_bench_lib_resolvers_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "coreml-bge-small" in COREML_REPO_IDS
    assert "coreml-laya" in COREML_REPO_IDS
    assert callable(resolve_package_home)
    assert callable(resolve_hf_snapshot)

    pplx_dir = tmp_path / "pplx-context-mlx"
    pplx_dir.mkdir()
    assert resolve_pplx_mlx_path(pplx_dir) == pplx_dir

    py_bin = tmp_path / "coreai_py"
    py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    assert resolve_coreai_python(py_bin) == py_bin.absolute()

    bundle_root = tmp_path / "exports"
    (bundle_root / "gemma4.aimodel").mkdir(parents=True)
    assert resolve_coreai_bundle("gemma4.aimodel", explicit_root=bundle_root) == (bundle_root / "gemma4.aimodel")

    # Precompiled .mlmodelc materializes cleanly into cache_root with zero symlink leakage.
    hf_home = tmp_path / "hf"
    cache_root = tmp_path / "cm_cache"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    repo_dir = hf_home / "hub" / "models--demo--bge-coreml"
    blob_dir = repo_dir / "blobs"
    blob_dir.mkdir(parents=True)
    blob_file = blob_dir / "blob0"
    blob_file.write_bytes(b"coremldata")
    mc_src = repo_dir / "snapshots" / "rev123" / "model.mlmodelc"
    mc_src.mkdir(parents=True)
    (mc_src / "coremldata.bin").symlink_to(blob_file)
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text("rev123\n", encoding="utf-8")

    compiled, compile_sec = resolve_coreml_compiled_model("demo/bge-coreml", "model.mlmodelc", cache_root=cache_root)
    assert compile_sec == 0.0
    assert (compiled / "coremldata.bin").is_file()
    assert not (compiled / "coremldata.bin").is_symlink()


# ---------------------------------------------------------------------------
# 4. Canonical compare key (Cat 2 Laya/Kev & Cat 4 llguidance non-collision)
# ---------------------------------------------------------------------------


def _mk_rec(
    *,
    pkg: str,
    cat: int,
    bench: str,
    score: float,
    wall: float,
    eot: float,
    scores: list[float],
    backend: str | None = None,
    llguidance: bool | None = None,
    label: str = "cfg",
) -> dict[str, Any]:
    diag: dict[str, Any] = {}
    if backend is not None:
        diag["backend"] = backend
    if llguidance is not None:
        diag["llguidance"] = llguidance
    return {
        "package": pkg,
        "category": cat,
        "config_label": label,
        "benchmark": bench,
        "status": "ok",
        "n_items": len(scores),
        "objective_score_e2e": score,
        "wall_sec": wall,
        "effective_outcome_per_sec": eot,
        "per_item_effective_scores": scores,
        "diagnostics": diag,
        "memory_4bucket_gb": {"peak_combined_with_model_mapped_gb": 4.0},
    }


def test_compare_record_key_prevents_cat2_and_cat4_collisions_cpu() -> None:
    # Cat 2: fast-decision-models has BOTH laya-ane and kev-0.8b on the exact same benchmark name.
    laya_base = _mk_rec(pkg="fast-decision-models", cat=2, bench="RAGTruth+CLINC150", score=0.70, wall=10.0, eot=7.0, scores=[0.7, 0.7, 0.7, 0.7], backend="laya-ane", label="laya")
    kev_base = _mk_rec(pkg="fast-decision-models", cat=2, bench="RAGTruth+CLINC150", score=0.80, wall=20.0, eot=4.0, scores=[0.8, 0.8, 0.8, 0.8], backend="kev-0.8b", label="kev")
    laya_cand = _mk_rec(pkg="fast-decision-models", cat=2, bench="RAGTruth+CLINC150", score=0.70, wall=5.0, eot=14.0, scores=[0.7, 0.7, 0.7, 0.7], backend="laya-ane", label="laya")
    kev_cand = _mk_rec(pkg="fast-decision-models", cat=2, bench="RAGTruth+CLINC150", score=0.80, wall=10.0, eot=8.0, scores=[0.8, 0.8, 0.8, 0.8], backend="kev-0.8b", label="kev")

    assert _compare_record_key(laya_base) != _compare_record_key(kev_base)
    assert _compare_record_key(laya_base) == ("fast-decision-models", 2, "RAGTruth+CLINC150", "laya-ane", None)
    assert _compare_record_key(kev_base) == ("fast-decision-models", 2, "RAGTruth+CLINC150", "kev-0.8b", None)

    # Cat 4: fast-gemma4 has BOTH llguidance=True and llguidance=False on the exact same benchmark name.
    g4_on_base = _mk_rec(pkg="fast-gemma4", cat=4, bench="LiquidAI+BFCL", score=0.90, wall=12.0, eot=3.0, scores=[0.9, 0.9, 0.9, 0.9], llguidance=True, label="llg_on")
    g4_off_base = _mk_rec(pkg="fast-gemma4", cat=4, bench="LiquidAI+BFCL", score=0.60, wall=10.0, eot=2.4, scores=[0.6, 0.6, 0.6, 0.6], llguidance=False, label="llg_off")
    g4_on_cand = _mk_rec(pkg="fast-gemma4", cat=4, bench="LiquidAI+BFCL", score=0.90, wall=6.0, eot=6.0, scores=[0.9, 0.9, 0.9, 0.9], llguidance=True, label="llg_on")
    g4_off_cand = _mk_rec(pkg="fast-gemma4", cat=4, bench="LiquidAI+BFCL", score=0.60, wall=5.0, eot=4.8, scores=[0.6, 0.6, 0.6, 0.6], llguidance=False, label="llg_off")

    assert _compare_record_key(g4_on_base) != _compare_record_key(g4_off_base)
    assert _compare_record_key(g4_on_base) == ("fast-gemma4", 4, "LiquidAI+BFCL", None, True)
    assert _compare_record_key(g4_off_base) == ("fast-gemma4", 4, "LiquidAI+BFCL", None, False)

    rows = compare_gauntlet_reports(
        {"results": [laya_base, kev_base, g4_on_base, g4_off_base]},
        {"results": [laya_cand, kev_cand, g4_on_cand, g4_off_cand]},
    )
    assert len(rows) == 4
    assert all(r["delta_score"] == 0.0 for r in rows)
    assert all(r["wall_speedup_x"] == pytest.approx(2.0) for r in rows)
    assert all(r["verdict"] == "PASS" for r in rows)

    # Stock MLX comparisons pair laya-ane strictly to public-laya and kev-0.8b strictly to public-kev-0.8b.
    pub_laya = _mk_rec(pkg="public-laya", cat=2, bench="RAGTruth+CLINC150", score=0.70, wall=20.0, eot=3.5, scores=[0.7, 0.7, 0.7, 0.7], label="pub_laya")
    pub_kev = _mk_rec(pkg="public-kev-0.8b", cat=2, bench="RAGTruth+CLINC150", score=0.80, wall=30.0, eot=2.667, scores=[0.8, 0.8, 0.8, 0.8], label="pub_kev")
    stock_rows = compute_stock_mlx_comparisons([laya_cand, kev_cand, pub_laya, pub_kev])
    assert len(stock_rows) == 2
    by_stock = {r["stock_package"]: r for r in stock_rows}
    assert by_stock["public-laya"]["fast_config"] == "laya"
    assert by_stock["public-laya"]["delta_score"] == 0.0
    assert by_stock["public-kev-0.8b"]["fast_config"] == "kev"
    assert by_stock["public-kev-0.8b"]["delta_score"] == 0.0

    # P0-1: Cat 4 stock MLX baseline (llguidance=False) MUST pair with fast-gemma4 (llguidance=True)
    # when stock has no matching llguidance=True record!
    pub_g4_off = _mk_rec(pkg="public-gemma4", cat=4, bench="LiquidAI+BFCL", score=0.75, wall=24.0, eot=1.5, scores=[0.75, 0.75, 0.75, 0.75], llguidance=False, label="stock_g4")
    cat4_stock_rows = compute_stock_mlx_comparisons([g4_on_cand, pub_g4_off])
    assert len(cat4_stock_rows) == 1
    assert cat4_stock_rows[0]["fast_package"] == "fast-gemma4"
    assert cat4_stock_rows[0]["stock_package"] == "public-gemma4"
    assert cat4_stock_rows[0]["delta_score"] == pytest.approx(0.15)
    assert cat4_stock_rows[0]["wall_speedup_x"] == pytest.approx(4.0)

    # When stock DOES contain a matching llguidance mode, exact mode pairing is preferred.
    pub_g4_on = _mk_rec(pkg="public-gemma4", cat=4, bench="LiquidAI+BFCL", score=0.88, wall=24.0, eot=1.8, scores=[0.88, 0.88, 0.88, 0.88], llguidance=True, label="stock_g4_llg")
    dual_rows = compute_stock_mlx_comparisons([g4_on_cand, g4_off_cand, pub_g4_on, pub_g4_off])
    assert len(dual_rows) == 2
    by_fast_cfg = {r["fast_config"]: r["stock_config"] for r in dual_rows}
    assert by_fast_cfg == {"llg_on": "stock_g4_llg", "llg_off": "stock_g4"}

    # P1-5: Cat 7 llguidance_enabled fallback key + ambiguous baseline bucket emits explicit FAIL.
    cat7_on = {
        "package": "fast-qwen4",
        "category": 7,
        "config_label": "c7",
        "benchmark": "ExtJSON",
        "status": "ok",
        "n_items": 2,
        "objective_score_e2e": 0.9,
        "wall_sec": 5.0,
        "effective_outcome_per_sec": 0.36,
        "per_item_effective_scores": [0.9, 0.9],
        "diagnostics": {"llguidance_enabled": True},
    }
    cat7_off = {**cat7_on, "diagnostics": {"llguidance_enabled": False}}
    assert _compare_record_key(cat7_on) == ("fast-qwen4", 7, "ExtJSON", None, True)
    assert _compare_record_key(cat7_off) == ("fast-qwen4", 7, "ExtJSON", None, False)

    amb_base_1 = _mk_rec(pkg="fast-gemma4", cat=4, bench="LiquidAI+BFCL", score=0.8, wall=10.0, eot=2.0, scores=[0.8, 0.8], llguidance=True, label="dup_a")
    amb_base_2 = _mk_rec(pkg="fast-gemma4", cat=4, bench="LiquidAI+BFCL", score=0.82, wall=11.0, eot=1.9, scores=[0.82, 0.82], llguidance=True, label="dup_b")
    amb_cand = _mk_rec(pkg="fast-gemma4", cat=4, bench="LiquidAI+BFCL", score=0.85, wall=9.0, eot=2.5, scores=[0.85, 0.85], llguidance=True, label="other_label")
    amb_rows = compare_gauntlet_reports({"results": [amb_base_1, amb_base_2]}, {"results": [amb_cand]})
    assert len(amb_rows) == 1
    assert amb_rows[0]["verdict"] == "FAIL"
    assert any("Ambiguous baseline match (2 records)" in r for r in amb_rows[0]["reasons"])


# ---------------------------------------------------------------------------
# 5. Zero-MLX / zero-torch / zero-scipy top-level import discipline
# ---------------------------------------------------------------------------


def test_bench_lib_zero_mlx_torch_scipy_import_cpu() -> None:
    env = dict(os.environ)
    src_paths = [str(_REPO_ROOT / "packages" / "fast-shared" / "src"), str(_SCRIPTS_DIR)]
    env["PYTHONPATH"] = ":".join(src_paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    code = (
        "import sys\n"
        "for m in ('mlx', 'mlx.core', 'torch', 'scipy'):\n"
        "    sys.modules[m] = None\n"
        "import bench_lib\n"
        "import bench_lib.registry\n"
        "import bench_lib.stock_cache\n"
        "import bench_lib.resolvers\n"
        "import bench_lib.compare\n"
        "bad = [k for k, v in sys.modules.items() if v is not None and (k in ('mlx', 'torch', 'scipy') or k.startswith(('mlx.', 'torch.', 'scipy.')))]\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr or res.stdout
