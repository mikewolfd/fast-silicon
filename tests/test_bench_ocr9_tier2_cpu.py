"""Pure-CPU zero-MLX tests for OCR-9 Tier-2 benchmark harness (`scripts/bench_ocr9_tier2_m5.py`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import bench_ocr9_tier2_m5 as ocr9  # noqa: E402


def test_zero_mlx_import_hygiene() -> None:
    env = dict(os.environ)
    pp = [
        str(REPO_ROOT / "scripts"),
        str(REPO_ROOT / "packages" / "fast-ocr" / "src"),
        str(REPO_ROOT / "packages" / "fast-shared" / "src"),
        str(REPO_ROOT / "packages" / "fast-qwen3" / "src"),
    ]
    env["PYTHONPATH"] = os.pathsep.join(pp)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bench_ocr9_tier2_m5; "
            "bad = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')]; "
            "assert not bad, f'MLX imported at top-level: {bad}'; "
            "print(bench_ocr9_tier2_m5.__file__)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert str(REPO_ROOT / "scripts" / "bench_ocr9_tier2_m5.py") in proc.stdout


def _mk_stage_a_suite(
    base_wall: float,
    rr_wall: float,
    base_score: float,
    rr_score: float,
    *,
    ane_regions: int = 4,
    native_splice: int = 0,
    native_bypass: int = 0,
) -> dict:
    return {
        "n_items": 30,
        "arms": {
            "base": {
                "mean_wall_s": base_wall,
                "metrics": {"primary": base_score},
                "routing_counts": {"ane_regions": 0, "native_splice": 0, "native_bypass": native_bypass},
            },
            "region_routing": {
                "mean_wall_s": rr_wall,
                "metrics": {"primary": rr_score},
                "routing_counts": {
                    "ane_regions": ane_regions,
                    "native_splice": native_splice,
                    "native_bypass": native_bypass,
                },
            },
        },
    }


def test_stage_a_promotion_gate_rules() -> None:
    # 1. Passing case: >= 1.25x combined E2E speedup, >= 0.0 quality delta across all 3 suites, routed > 0.
    passing = {
        "us_gov_ocr": _mk_stage_a_suite(100.0, 75.0, 0.70, 0.71, ane_regions=3, native_splice=2, native_bypass=10),
        "olmocr_bench": _mk_stage_a_suite(120.0, 90.0, 0.76, 0.76, ane_regions=5),
        "omnidocbench_en": _mk_stage_a_suite(80.0, 65.0, 0.82, 0.83, ane_regions=6),
    }
    res_pass = ocr9.evaluate_region_routing_promotion(passing)
    assert res_pass["promote_to_default"] is True
    assert res_pass["decision"] == "PROMOTE_DEFAULT"
    assert res_pass["combined_e2e_speedup_x"] >= 1.25
    assert res_pass["routed_page_summary"]["ane_regions"] == 14
    assert res_pass["routed_page_summary"]["native_splice"] == 2
    assert res_pass["routed_page_summary"]["native_bypass"] == 10

    # 2. Boundary speedup failure (< 1.25x).
    too_slow = {
        "us_gov_ocr": _mk_stage_a_suite(100.0, 81.0, 0.70, 0.72),
        "olmocr_bench": _mk_stage_a_suite(100.0, 81.0, 0.76, 0.78),
        "omnidocbench_en": _mk_stage_a_suite(100.0, 81.0, 0.82, 0.84),
    }
    res_slow = ocr9.evaluate_region_routing_promotion(too_slow)
    assert res_slow["promote_to_default"] is False
    assert res_slow["decision"] == "KEEP_OPT_IN"
    assert any("combined_e2e_speedup" in r for r in res_slow["reasons"])

    # 3. Single-suite quality regression blocks promotion even at 2.0x speedup.
    regressed = {
        "us_gov_ocr": _mk_stage_a_suite(100.0, 50.0, 0.70, 0.72),
        "olmocr_bench": _mk_stage_a_suite(100.0, 50.0, 0.76, 0.759),
        "omnidocbench_en": _mk_stage_a_suite(100.0, 50.0, 0.82, 0.85),
    }
    res_reg = ocr9.evaluate_region_routing_promotion(regressed)
    assert res_reg["promote_to_default"] is False
    assert res_reg["quality_regressions"]

    # 4. Zero region-routed pages (only native bypass) blocks promotion.
    no_route = {
        "us_gov_ocr": _mk_stage_a_suite(100.0, 50.0, 0.70, 0.70, ane_regions=0, native_splice=0, native_bypass=25),
        "olmocr_bench": _mk_stage_a_suite(100.0, 50.0, 0.76, 0.76, ane_regions=0, native_splice=0, native_bypass=30),
        "omnidocbench_en": _mk_stage_a_suite(100.0, 50.0, 0.82, 0.82, ane_regions=0, native_splice=0),
    }
    res_nr = ocr9.evaluate_region_routing_promotion(no_route)
    assert res_nr["promote_to_default"] is False
    assert any("routed_pages == 0" in r for r in res_nr["reasons"])

    # 5. Missing required suite blocks promotion.
    partial = {"us_gov_ocr": passing["us_gov_ocr"], "olmocr_bench": passing["olmocr_bench"]}
    res_miss = ocr9.evaluate_region_routing_promotion(partial)
    assert res_miss["promote_to_default"] is False
    assert any("missing_required_suites" in r for r in res_miss["reasons"])


def test_table_qa_alignment_and_subtotal_gate() -> None:
    clean_table = "\n".join(
        [
            "| Date | Voucher | Payee | Amount |",
            "| --- | --- | --- | --- |",
            "| 01/02/2026 | V10001 | Alpha Supplies | 100.00 |",
            "| 01/03/2026 | V10002 | Beta Services | 250.50 |",
            "| 01/04/2026 | V10003 | Gamma Travel | 49.50 |",
            "| SUBTOTAL | | | 400.00 |",
        ]
    )
    broken_table = "\n".join(
        [
            "| Date | Voucher | Payee | Amount |",
            "| --- | --- | --- | --- |",
            "| OFFICE SUPPLIES | | | 100.00 |",
            "| 01/02/2026 | V10001 | Alpha Supplies | |",
            "| 01/03/2026 | V10002 | Beta Services | 250.50 |",
            "| 01/04/2026 | V10003 | Gamma Travel | 49.50 |",
            "| SUBTOTAL | | | 400.00 |",
        ]
    )
    qa = ocr9.summarize_table_qa(
        [clean_table, broken_table],
        item_ids=["clean_doc", "broken_doc"],
        categories=["budget", "ledger"],
    )
    assert qa["pages_audited"] == 2
    assert qa["pages_with_tables"] == 2
    assert qa["pages_clean"] == 1
    assert qa["pages_with_issues"] == 1
    assert qa["subtotals_verified"] == 1
    counts = qa["issue_counts_by_kind"]
    assert counts["heading_with_amount"] >= 1
    assert counts["detail_missing_amount"] >= 1
    assert counts["subtotal_mismatch"] >= 1
    assert qa["sample_issues"][0]["item_id"] == "broken_doc"


def test_error_taxonomy_ocr_and_kie() -> None:
    assert ocr9.classify_ocr_item_errors("Clean paragraph.", score=0.92, valid=True, finish_reason="stop") == [
        "clean_pass"
    ]
    bad_ocr = ocr9.classify_ocr_item_errors(
        "row data",
        score=0.45,
        valid=False,
        finish_reason="length",
        table_qa_issue_kinds=["heading_with_amount", "subtotal_mismatch"],
        repeat_rate=0.22,
        header_footer_leaked=True,
        reading_order_sim=0.60,
        native_garbled_ratio=0.30,
    )
    for expected in (
        "truncation_length",
        "repeat_loop",
        "subtotal_mismatch",
        "table_alignment_issue",
        "missing_tounicode_garbled",
        "header_footer_leak",
        "reading_order_error",
        "low_text_fidelity",
    ):
        assert expected in bad_ocr

    assert ocr9.classify_kie_item_errors(
        '{"total": "12.00"}', valid=True, score=0.95, finish_reason="stop", is_json=True, is_schema=True
    ) == ["clean_pass"]
    bad_kie = ocr9.classify_kie_item_errors(
        "{}",
        valid=False,
        score=0.0,
        finish_reason="stop",
        is_json=True,
        is_schema=False,
    )
    assert "schema_validation_fail" in bad_kie
    assert "kie_field_miss" in bad_kie

    empty_kie = ocr9.classify_kie_item_errors(
        '{"vendor": null, "items": []}',
        valid=True,
        score=0.0,
        finish_reason="stop",
        is_json=True,
        is_schema=True,
    )
    assert "kie_empty_extraction" in empty_kie

    agg = ocr9.aggregate_error_taxonomy(
        [
            {"item_id": "a", "category": "budget", "score": 0.9, "valid": True, "error_tags": ["clean_pass"]},
            {"item_id": "b", "category": "budget", "score": 0.4, "valid": False, "error_tags": ["subtotal_mismatch"]},
        ]
    )
    assert agg["n_items"] == 2
    assert agg["clean_pass_rate"] == 0.5
    assert agg["by_category"]["budget"]["tag_counts"]["subtotal_mismatch"] == 1


def test_missing_tounicode_recovery_summary() -> None:
    summary = ocr9.summarize_missing_tounicode_recovery(
        [
            {
                "suite": "us_gov_ocr",
                "item_id": "budget:1",
                "text_wall_s": 0.45,
                "markdown_wall_s": 0.52,
                "text_sim": 0.91,
                "markdown_sim": 0.87,
                "markdown_tables_detected": 2,
                "markdown_false_tables": 1,
            },
            {
                "suite": "olmocr_bench",
                "item_id": "mc:2",
                "text_wall_s": 1.20,
                "markdown_wall_s": 1.35,
                "text_sim": 0.88,
                "markdown_sim": 0.82,
                "markdown_tables_detected": 0,
                "markdown_false_tables": 0,
            },
        ]
    )
    assert summary["n_pages"] == 2
    assert summary["text_mode"]["within_envelope_count"] == 2
    assert summary["text_mode"]["within_155s_cap"] == 2
    assert summary["markdown_mode"]["false_pipe_table_pages"] == 1
    assert summary["markdown_mode"]["total_pipe_tables"] == 2


def test_extractbench_readiness_and_kie_metadata(tmp_path: Path) -> None:
    items = [
        {"id": "eb1", "pdf": "docs/short/a.pdf"},
        {"id": "eb2", "pdf": "docs/short/b.pdf"},
    ]
    r0 = ocr9.inspect_extractbench_readiness(items, tmp_path)
    assert r0["status"] == "skipped_missing_pdfs"
    assert r0["staged_pdfs"] == 0

    pdf_a = tmp_path / "extractbench" / "docs" / "short" / "a.pdf"
    pdf_a.parent.mkdir(parents=True, exist_ok=True)
    pdf_a.write_bytes(b"%PDF-1.4\n")
    r1 = ocr9.inspect_extractbench_readiness(items, tmp_path)
    assert r1["status"] == "partial_pdfs"
    assert r1["staged_pdfs"] == 1

    pdf_b = tmp_path / "extractbench" / "docs" / "short" / "b.pdf"
    pdf_b.write_bytes(b"%PDF-1.4\n")
    r2 = ocr9.inspect_extractbench_readiness(items, tmp_path)
    assert r2["status"] == "ready"
    assert r2["staged_pdfs"] == 2
    assert r2["ready_items"][0]["pdf_path"] == str(pdf_a)

    fake_outs = [
        SimpleNamespace(
            metadata={
                "field_boxes": {"total": [0.1, 0.2, 0.3, 0.4], "date": [0.5, 0.1, 0.6, 0.2]},
                "logprob_confidence": {"mean_logprob": -0.05, "p05_logprob": -0.12, "min_window_logprob": -0.14},
            }
        ),
        SimpleNamespace(
            metadata={
                "field_boxes": {},
                "logprob_confidence": {"mean_logprob": -0.15, "p05_logprob": -0.25, "min_window_logprob": -0.30},
            }
        ),
    ]
    km = ocr9.summarize_kie_metadata(fake_outs, mpp_stats={"w4a8_layers": 32})
    assert km["field_boxes_page_coverage"] == 0.5
    assert km["total_aligned_field_boxes"] == 2
    assert km["logprob_confidence_page_coverage"] == 1.0
    assert km["mpp_linear_stats"]["w4a8_layers"] == 32


def _write_fake_safetensors(path: Path, keys: list[str]) -> None:
    hdr_obj = {k: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for k in keys}
    hdr_bytes = json.dumps(hdr_obj).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\x00\x00")


def test_resolve_kie_model_spec_local_only_and_safetensors_vision_header(tmp_path: Path) -> None:
    assert ocr9.resolve_kie_model_spec("none")["status"] == "disabled"

    # 1. Fake VLM snapshot with real vision tensor keys inside .safetensors header.
    snap_vlm = tmp_path / "fake_vlm"
    snap_vlm.mkdir()
    (snap_vlm / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")
    (snap_vlm / "tokenizer.json").write_text("{}", encoding="utf-8")
    _write_fake_safetensors(
        snap_vlm / "model.safetensors",
        ["language_model.model.embed_tokens.weight", "visual.patch_embed.proj.weight"],
    )

    ok = ocr9.resolve_kie_model_spec(str(snap_vlm), local_files_only=True)
    assert ok["available"] is True
    assert ok["status"] == "ready"
    assert ok["model_type"] == "qwen3_5"
    assert ok["safetensors_vision_check"]["vision_tensor_keys"] == 1
    assert ok["safetensors_vision_check"]["total_tensor_keys"] == 2

    # 2. Text-only snapshot whose index.json falsely lists vision_tower.* but .safetensors has 0 vision keys.
    snap_txt = tmp_path / "fake_text_only"
    snap_txt.mkdir()
    (snap_txt / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "vision_config": {}}), encoding="utf-8")
    (snap_txt / "tokenizer.json").write_text("{}", encoding="utf-8")
    (snap_txt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"vision_tower.patch_embed.weight": "model.safetensors"}}),
        encoding="utf-8",
    )
    _write_fake_safetensors(
        snap_txt / "model.safetensors",
        ["language_model.model.embed_tokens.weight", "language_model.lm_head.weight"],
    )

    bad_vis = ocr9.resolve_kie_model_spec(str(snap_txt), local_files_only=True, require_vision_weights=True)
    assert bad_vis["available"] is False
    assert bad_vis["status"] == "missing_vision_weights"
    assert bad_vis["safetensors_vision_check"]["vision_tensor_keys"] == 0
    assert bad_vis["safetensors_vision_check"]["total_tensor_keys"] == 2

    missing = ocr9.resolve_kie_model_spec(str(tmp_path / "does_not_exist"), local_files_only=True)
    assert missing["available"] is False
    assert missing["status"] == "missing_local_model"


def test_atomic_checkpoint_resume_and_chunked_puredoc_loading(tmp_path: Path) -> None:
    out_json = tmp_path / "ckpt.json"
    out_md = tmp_path / "ckpt.md"
    prior = {
        "schema_version": 1,
        "ticket": "OCR-9",
        "staging_status": {
            "local_files_only": True,
            "nuextract3": "not_staged_locally",
            "qwen3.5-4b-optiq": "text_only_no_vision_weights_on_disk",
            "extractbench": "skipped_missing_pdfs (0/80)",
        },
        "stage_b": {
            "kie_models": {
                "ovisocr3-8bit": {
                    "model_label": "ovisocr3-8bit",
                    "suites": {"cord_v2": {"status": "ok", "n_items": 100, "wall_s": 94.5, "peak_gb": 2.5, "metrics": {"grounded_field_f1": 0.24, "valid_schema_rate": 1.0}, "kie_metadata": {"field_boxes_page_coverage": 0.97}}},
                }
            }
        },
    }
    ocr9._atomic_write_receipt(prior, out_json, out_md)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["staging_status"]["qwen3.5-4b-optiq"] == "text_only_no_vision_weights_on_disk"
    assert "text_only_no_vision_weights_on_disk" in out_md.read_text(encoding="utf-8")

    # Verify _run_kie_model_sweep skips already-completed suites cleanly without loading MLX/engine.
    resumed = ocr9._run_kie_model_sweep(
        "ovisocr3-8bit",
        str(tmp_path / "unused_model"),
        ["cord_v2"],
        cache_dir=tmp_path,
        lock={},
        dpi=150,
        batch_size=2,
        max_tokens=256,
        max_items=None,
        local_files_only=True,
        existing_report=loaded["stage_b"]["kie_models"]["ovisocr3-8bit"],
    )
    assert resumed["suites"]["cord_v2"]["status"] == "ok"

    # Verify _run_fast_ocr_suite passes path strings in bounded chunks for puredocbench_legal_gov.
    recorded_chunks: list[list[str]] = []

    class _FakeOCR:
        def ocr_images(self, sources, *, batch_size=8):
            assert all(isinstance(s, str) for s in sources)
            assert len(sources) <= batch_size
            recorded_chunks.append(list(sources))
            return [SimpleNamespace(text="ok", finish_reason="stop", backend_used="ovis", metadata={}) for _ in sources]

    fake_items = [{"image_path": str(tmp_path / f"img_{i}.png")} for i in range(5)]
    outs, _wall, _peak = ocr9._run_fast_ocr_suite(
        _FakeOCR(),
        "puredocbench_legal_gov",
        fake_items,
        dpi=150,
        batch_size=2,
        raster_only=False,
    )
    assert len(outs) == 5
    assert [len(c) for c in recorded_chunks] == [2, 2, 1]


def test_dry_run_cli_and_markdown_receipt_hygiene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_json = tmp_path / "ocr9_dry.json"
    out_md = tmp_path / "ocr9_dry.md"

    # Point HF cache at an empty temp dir so local-only lookup never touches real Hub cache.
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_hf"))
    monkeypatch.setenv("FAST_OCR_OVIS3_MODEL_DIR", str(tmp_path / "missing_ovis3"))

    rc = ocr9.main(
        [
            "--stage",
            "all",
            "--dry-run",
            "--cache-dir",
            str(tmp_path / "empty_bench_cache"),
            "--kie-model",
            "nuextract3",
            "--out",
            str(out_json),
            "--md-out",
            str(out_md),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["ticket"] == "OCR-9"
    assert payload["local_files_only"] is True
    assert payload["staging_status"]["nuextract3"] == "not_staged_locally"
    assert "qwen3.5-4b-optiq" in payload["staging_status"]
    assert payload["staging_status"]["extractbench"].startswith("skipped_missing_")
    assert payload["dry_run"]["mode"] == "dry_run"

    md_text = out_md.read_text(encoding="utf-8")
    assert "not_staged_locally" in md_text
    assert "qwen3.5-4b-optiq" in md_text
    assert "\u2014" not in md_text
    assert "\u2013" not in md_text
    home_str = str(Path.home())
    assert home_str not in out_json.read_text(encoding="utf-8")
    assert home_str not in md_text
