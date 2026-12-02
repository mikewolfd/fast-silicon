"""Pure-CPU tests for B=8 vs B=1 OCR batch parity, compact-VLM FP32 GDN resolution, and vertical table-split fallback."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image
import pytest

import fast_ocr
from fast_ocr.ovis_engine import FastOvisOCREngine, resolve_ovis_gdn_state_mode
from fast_ocr.table_qa import audit_table_alignment, detect_vertical_split_tables
from fast_ocr.types import OCRResult, OCRTimings
from fast_qwen3.gdn_kernels import resolve_gdn_state_mode
from fast_qwen3.multimodal_batch import BatchedMMItemResult


def _load_bisect_module():
    script_path = Path(__file__).resolve().parents[3] / "scripts" / "bisect_b8_vs_b1_ocr_m5.py"
    spec = importlib.util.spec_from_file_location("bisect_b8_vs_b1_ocr_m5", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bisect_b8_vs_b1_ocr_m5"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_arm6_style_split_html() -> str:
    """Build a synthetic 5-table vertical split matching the observed [(8,7),(32,4),(4,8),(7,2),(24,2)] failure."""
    summary_tbl = (
        "<table border=1>"
        "<tr><td></td><td></td><td></td><td></td><td>COMPENSATION</td><td>1,000.00</td><td>500.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td>BENEFITS</td><td>200.00</td><td>100.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td>SUBTOTAL:</td><td>1,200.00</td><td>600.00</td></tr>"
        "</table>"
    )
    left_detail_rows = "".join(
        f"<tr><td>01-{10 + i:02d}</td><td>P1</td><td>VCH000{100 + i}</td><td>VENDOR {i}</td></tr>"
        for i in range(6)
    )
    left_tbl = (
        "<table border=1>"
        "<tr><td colspan=\"4\">OPERATIONS</td></tr>"
        f"{left_detail_rows}"
        "</table>"
    )
    mid_tbl = (
        "<table border=1>"
        "<tr><td>01-07</td><td>P2</td><td>VCH000010</td><td>ALPHA CORP</td><td>01/01/25</td><td>01/05/25</td><td>DEVICE</td><td>37.49</td></tr>"
        "<tr><td>01-08</td><td>P2</td><td>VCH000011</td><td>ALPHA CORP</td><td>01/02/25</td><td>01/06/25</td><td>ACCESSORY</td><td>79.98</td></tr>"
        "</table>"
    )
    right_frag_1 = (
        "<table border=1>"
        "<tr><td>TRANSIT ALLOWANCE</td><td>100.00</td></tr>"
        "<tr><td>TRANSIT ALLOWANCE</td><td>150.00</td></tr>"
        "<tr><td>BENEFITS TOTALS</td><td>250.00</td></tr>"
        "</table>"
    )
    right_frag_2 = (
        "<table border=1>"
        "<tr><td>TRAVEL SUBSISTENCE</td><td>37.13</td></tr>"
        "<tr><td>AIRFARE TICKET</td><td>124.50</td></tr>"
        "<tr><td>AIRFARE RETURN</td><td>123.50</td></tr>"
        "<tr><td>TRAVEL TOTALS:</td><td>285.13</td></tr>"
        "</table>"
    )
    return "\n\n".join([summary_tbl, left_tbl, mid_tbl, right_frag_1, right_frag_2])


def _make_unified_ledger_html() -> str:
    return (
        "<table>"
        "<thead><tr><th>Date</th><th>Code</th><th>Voucher</th><th>Payee</th><th>Description</th><th>Amount</th></tr></thead>"
        "<tbody>"
        "<tr><td>01/15/25</td><td>AP</td><td>VCH000101</td><td>ACME CORP</td><td>SUPPLIES</td><td>125.00</td></tr>"
        "<tr><td>01/16/25</td><td>AP</td><td>VCH000102</td><td>BETA LLC</td><td>SERVICES</td><td>275.50</td></tr>"
        "<tr><td>01/17/25</td><td>AP</td><td>VCH000103</td><td>GAMMA INC</td><td>TRAVEL</td><td>99.50</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td>SUBTOTAL</td><td>500.00</td></tr>"
        "</tbody></table>"
    )


def test_resolve_ovis_gdn_state_mode_compact_fp32_and_overrides_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAST_QWEN3_GDN_STATE_MODE", raising=False)

    # Compact OCR VLMs (H <= 1536) stay in exact fp32 through B=8 to prevent int8_blk32 logit drift.
    assert resolve_ovis_gdn_state_mode("auto", batch_size=1, hidden_size=1024) == "fp32"
    assert resolve_ovis_gdn_state_mode("auto", batch_size=4, hidden_size=1024) == "fp32"
    assert resolve_ovis_gdn_state_mode("auto", batch_size=8, hidden_size=1024) == "fp32"
    assert resolve_ovis_gdn_state_mode(None, batch_size=8, hidden_size=1536) == "fp32"

    # Compact VLM at B > 8 (e.g. B=16 FinTabNet fast path) or larger 4B/9B models keep "auto".
    assert resolve_ovis_gdn_state_mode("auto", batch_size=16, hidden_size=1024) == "auto"
    assert resolve_ovis_gdn_state_mode("auto", batch_size=4, hidden_size=2560) == "auto"
    assert resolve_ovis_gdn_state_mode("auto", batch_size=8, hidden_size=4096) == "auto"

    # Explicit caller overrides are always preserved verbatim.
    assert resolve_ovis_gdn_state_mode("int8", batch_size=4, hidden_size=1024) == "int8"
    assert resolve_ovis_gdn_state_mode("int8_blk32", batch_size=4, hidden_size=1024) == "int8_blk32"
    assert resolve_ovis_gdn_state_mode("bf16", batch_size=4, hidden_size=1024) == "bf16"
    assert resolve_ovis_gdn_state_mode("fp32", batch_size=16, hidden_size=2560) == "fp32"

    # Explicit FAST_QWEN3_GDN_STATE_MODE env override wins over "auto", while explicit caller wins over env.
    monkeypatch.setenv("FAST_QWEN3_GDN_STATE_MODE", "int8_blk32")
    assert resolve_ovis_gdn_state_mode("auto", batch_size=4, hidden_size=1024) == "int8_blk32"
    assert resolve_ovis_gdn_state_mode("fp32", batch_size=4, hidden_size=1024) == "fp32"

    monkeypatch.setenv("FAST_QWEN3_GDN_STATE_MODE", "auto")
    assert resolve_ovis_gdn_state_mode("auto", batch_size=4, hidden_size=1024) == "fp32"

    # Core fast-qwen3 resolve_gdn_state_mode defaults for 4B/9B text models remain untouched.
    monkeypatch.delenv("FAST_QWEN3_GDN_STATE_MODE", raising=False)
    assert resolve_gdn_state_mode("auto", batch_size=1, head_k_dim=128, host_gb=24.0) == "fp32"
    assert resolve_gdn_state_mode("auto", batch_size=4, head_k_dim=128, host_gb=24.0) in ("int8_blk32", "fp32")


def test_detect_vertical_split_tables_tp_and_zero_fp_controls_cpu() -> None:
    # True Positive: 5-table arm6-style vertical split (left 4-col detail missing amounts + right 2-col fragments).
    split_html = _make_arm6_style_split_html()
    splits = detect_vertical_split_tables(split_html)
    assert len(splits) == 1
    assert splits[0].kind == "vertical_table_split"
    assert splits[0].table_index == 1

    rep_split = audit_table_alignment(split_html)
    assert rep_split.ok is False
    assert any(iss.kind == "vertical_table_split" for iss in rep_split.issues)

    # Zero FP #1: clean unified ledger table.
    unified_html = _make_unified_ledger_html()
    assert detect_vertical_split_tables(unified_html) == []
    assert audit_table_alignment(unified_html).ok is True

    # Zero FP #2: two balanced multi-column financial tables on the same page.
    two_balanced = unified_html + "\n\n" + unified_html
    assert detect_vertical_split_tables(two_balanced) == []
    assert audit_table_alignment(two_balanced).ok is True

    # Zero FP #3: complete 6-col ledger followed by a 2-col financial summary table.
    complete_plus_summary = (
        unified_html
        + "\n\n<table><tr><td>TOTAL EXPENSES</td><td>500.00</td></tr>"
        "<tr><td>PRIOR QUARTER</td><td>450.00</td></tr>"
        "<tr><td>GRAND TOTAL</td><td>950.00</td></tr></table>"
    )
    assert detect_vertical_split_tables(complete_plus_summary) == []
    assert audit_table_alignment(complete_plus_summary).ok is True

    # Zero FP #4: 4-col detail table missing amounts followed by a 2-col NON-MONEY code legend.
    left_plus_legend = (
        "<table>"
        "<tr><td>01-14</td><td>P1</td><td>VCH000101</td><td>ACME CORP</td></tr>"
        "<tr><td>01-15</td><td>P1</td><td>VCH000102</td><td>BETA LLC</td></tr>"
        "<tr><td>01-16</td><td>P1</td><td>VCH000103</td><td>GAMMA INC</td></tr>"
        "<tr><td>01-17</td><td>P1</td><td>VCH000104</td><td>DELTA CO</td></tr>"
        "</table>\n\n"
        "<table>"
        "<tr><td>P1</td><td>Travel Voucher</td></tr>"
        "<tr><td>P2</td><td>Equipment Voucher</td></tr>"
        "<tr><td>S7</td><td>Transit Benefit</td></tr>"
        "</table>"
    )
    assert detect_vertical_split_tables(left_plus_legend) == []

    # Zero FP #5: 2-col monetary fee box BEFORE a 4-col non-financial date/code schedule.
    fee_before_schedule = (
        "<table>"
        "<tr><td>FILING FEE</td><td>50.00</td></tr>"
        "<tr><td>CERTIFICATION</td><td>25.00</td></tr>"
        "</table>\n\n"
        "<table>"
        "<tr><td>01-14</td><td>S1</td><td>LOG000101</td><td>ROOM A</td></tr>"
        "<tr><td>01-15</td><td>S1</td><td>LOG000102</td><td>ROOM B</td></tr>"
        "<tr><td>01-16</td><td>S1</td><td>LOG000103</td><td>ROOM C</td></tr>"
        "<tr><td>01-17</td><td>S1</td><td>LOG000104</td><td>ROOM D</td></tr>"
        "</table>"
    )
    assert detect_vertical_split_tables(fee_before_schedule) == []


def test_detect_vertical_split_tables_zero_mlx_import_cpu() -> None:
    ocr_src = str(Path(__file__).resolve().parents[1] / "src")
    shared_src = str(Path(__file__).resolve().parents[3] / "packages" / "fast-shared" / "src")
    code = (
        "import sys\n"
        f"sys.path[:0] = [{ocr_src!r}, {shared_src!r}]\n"
        "from fast_ocr.table_qa import detect_vertical_split_tables\n"
        "assert 'mlx' not in sys.modules\n"
        "assert detect_vertical_split_tables('<table><tr><td>a</td></tr></table>') == []\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def _build_stub_ovis_engine(
    *,
    hidden_size: int = 1024,
    gdn_state_mode: str = "auto",
) -> FastOvisOCREngine:
    class _FakeTok:
        eos_token_id = 2
        stop_token_ids = frozenset({2})
        vocab_size = 64

        def __init__(self) -> None:
            self._id_to_text: dict[int, str] = {}

        def register(self, tid: int, text: str) -> None:
            self._id_to_text[tid] = text

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [3, 4]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(self._id_to_text.get(int(t), "") for t in ids)

    eng = object.__new__(FastOvisOCREngine)
    ftok = _FakeTok()
    eng.model_dir = Path("stub-ovis")
    eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [11, 11, 10]}}}
    eng.output_format = "markdown"
    eng.table_mode = "html"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.crop_pad_px = 0
    eng.auto_orient = False
    eng.adaptive_resolution = False
    eng.deskew = "off"
    eng.speculative = "off"
    eng.draft_k = 4
    eng.prefill_chunk_size = 1024
    eng.max_tokens = 256
    eng.loop_breaker = False
    eng.auto_loop_recover = False
    eng.strip_headers_footers = False
    eng.normalize_faded_scans = False
    eng.continue_on_truncation = False
    eng.kv_i8 = "auto"
    eng.gdn_state_mode = gdn_state_mode
    eng.drop_white_patches = False
    eng.collect_logprob_confidence = "off"
    eng.image_token_id = 5
    eng.tokenizer = ftok  # type: ignore[assignment]
    eng._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    eng._old_to_new = None
    eng._vision_prepass = None
    eng.vision_model = object()  # type: ignore[assignment]
    eng.lm = type(
        "LM",
        (),
        {"vocab_n": ftok.vocab_size, "cfg": type("Cfg", (), {"head_dim": 256, "hidden_size": hidden_size})()},
    )()  # type: ignore[assignment]
    return eng


def test_ocr_images_compact_fp32_gdn_and_selective_b1_split_fallback_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_ocr.ovis_engine as oe

    monkeypatch.delenv("FAST_QWEN3_GDN_STATE_MODE", raising=False)

    clean_html = _make_unified_ledger_html()
    split_html = _make_arm6_style_split_html()
    two_clean_html = clean_html + "\n\n" + clean_html

    eng = _build_stub_ovis_engine(hidden_size=1024, gdn_state_mode="auto")
    eng.tokenizer.register(10, clean_html)
    eng.tokenizer.register(11, split_html)
    eng.tokenizer.register(12, two_clean_html)

    seen_bmg_gdn: list[str] = []

    def _fake_bmg(*args: Any, **kwargs: Any) -> tuple[list[BatchedMMItemResult], dict[str, Any]]:
        seen_bmg_gdn.append(str(kwargs.get("gdn_state_mode")))
        return [
            BatchedMMItemResult(generated_ids=[10], prompt_tokens=16, hit_eos=True, hit_max_tokens=False, vit_ms=1.0, prefill_ms=2.0, decode_ms=3.0, image_grids=[(1, 4, 4)]),
            BatchedMMItemResult(generated_ids=[11], prompt_tokens=16, hit_eos=True, hit_max_tokens=False, vit_ms=1.0, prefill_ms=2.0, decode_ms=4.0, image_grids=[(1, 4, 4)]),
            BatchedMMItemResult(generated_ids=[12], prompt_tokens=16, hit_eos=True, hit_max_tokens=False, vit_ms=1.0, prefill_ms=2.0, decode_ms=3.0, image_grids=[(1, 4, 4)]),
        ], {"rolling": True, "b_slots": 3}

    b1_calls: list[dict[str, Any]] = []

    def _fake_ocr_image(source: Any, **kwargs: Any) -> OCRResult:
        b1_calls.append({"page_index": kwargs.get("page_index"), "deskew": kwargs.get("deskew"), "gdn_mode_during_retry": eng.gdn_state_mode})
        return OCRResult(
            text=clean_html,
            raw_text=clean_html,
            backend_used="ovis:stub-ovis",
            page_index=int(kwargs.get("page_index", 0)),
            output_format="markdown",
            table_mode="html",
            timings=OCRTimings(preprocess_ms=1.0, vit_ms=2.0, prefill_ms=3.0, decode_ms=10.0, postprocess_ms=1.0, total_ms=17.0, generated_tokens=50, peak_memory_gb=2.5),
            finish_reason="stop",
            metadata={"grid_thw": [1, 4, 4], "speculative_mode": "self"},
        )

    monkeypatch.setattr(oe, "batched_multimodal_generate", _fake_bmg)
    monkeypatch.setattr(eng, "ocr_image", _fake_ocr_image)

    imgs = [Image.new("RGB", (64, 64), (255, 255, 255)) for _ in range(3)]
    results = eng.ocr_images(imgs, batch_size=8, compact_active=True, table_mode="html", temperature=0.0)

    # Part A: compact OCR VLM resolves gdn_state_mode="fp32" automatically in ocr_images.
    assert seen_bmg_gdn == ["fp32"]

    # Part B: B=1 fallback triggers ONLY for flagged page 1; clean siblings (0 and 2) are untouched.
    assert len(b1_calls) == 1
    assert b1_calls[0]["page_index"] == 1
    assert b1_calls[0]["deskew"] is False
    assert b1_calls[0]["gdn_mode_during_retry"] == "fp32"

    assert results[0].raw_text == clean_html
    assert "vertical_split_b1_fallback" not in results[0].metadata
    assert results[2].raw_text == two_clean_html
    assert "vertical_split_b1_fallback" not in results[2].metadata

    assert results[1].text == clean_html
    assert results[1].metadata["vertical_split_b1_fallback"] is True
    rec = results[1].metadata["vertical_split_recovery"]
    assert rec["tables_before"] == 5
    assert rec["tables_after"] == 1
    assert rec["split_issues_before"] == 1
    assert rec["split_issues_after"] == 0
    assert audit_table_alignment(results[1].text).ok is True

    # Non-substitution guard: if B=1 retry still has the same split, keep batched output without fallback flag.
    eng_keep = _build_stub_ovis_engine(hidden_size=1024, gdn_state_mode="int8_blk32")
    eng_keep.tokenizer.register(10, clean_html)
    eng_keep.tokenizer.register(11, split_html)
    seen_bmg_gdn.clear()

    def _fake_bmg_2(*args: Any, **kwargs: Any) -> tuple[list[BatchedMMItemResult], dict[str, Any]]:
        seen_bmg_gdn.append(str(kwargs.get("gdn_state_mode")))
        return [
            BatchedMMItemResult(generated_ids=[10], prompt_tokens=16, hit_eos=True, hit_max_tokens=False, vit_ms=1.0, prefill_ms=2.0, decode_ms=3.0, image_grids=[(1, 4, 4)]),
            BatchedMMItemResult(generated_ids=[11], prompt_tokens=16, hit_eos=True, hit_max_tokens=False, vit_ms=1.0, prefill_ms=2.0, decode_ms=4.0, image_grids=[(1, 4, 4)]),
        ], {"rolling": True, "b_slots": 2}

    def _fake_ocr_still_split(source: Any, **kwargs: Any) -> OCRResult:
        return OCRResult(
            text=split_html,
            raw_text=split_html,
            backend_used="ovis:stub-ovis",
            page_index=int(kwargs.get("page_index", 0)),
            output_format="markdown",
            table_mode="html",
            timings=OCRTimings(decode_ms=10.0, total_ms=10.0, generated_tokens=50),
            finish_reason="stop",
            metadata={},
        )

    monkeypatch.setattr(oe, "batched_multimodal_generate", _fake_bmg_2)
    monkeypatch.setattr(eng_keep, "ocr_image", _fake_ocr_still_split)

    res2 = eng_keep.ocr_images(imgs[:2], batch_size=8, table_mode="html", temperature=0.0)
    assert seen_bmg_gdn == ["int8_blk32"]
    assert eng_keep.gdn_state_mode == "int8_blk32"
    assert "vertical_split_b1_fallback" not in res2[1].metadata


def test_summarize_html_tables_detects_vertical_split_vs_unified_ledger_cpu() -> None:
    assert Path(fast_ocr.__file__).is_file()
    mod = _load_bisect_module()

    uni = mod.summarize_html_tables(_make_unified_ledger_html())
    assert uni["table_count"] == 1
    assert uni["html_table_count"] == 1
    assert uni["has_vertical_split"] is False
    assert uni["detector_split_count"] == 0
    assert uni["qa_ok"] is True
    assert uni["subtotals_verified"] == 1

    spl = mod.summarize_html_tables(_make_arm6_style_split_html())
    assert spl["table_count"] == 5
    assert spl["html_table_count"] == 5
    assert spl["narrow_money_fragments"] == 2
    assert spl["has_vertical_split"] is True
    assert spl["detector_split_count"] == 1
    assert spl["qa_ok"] is False


def test_compare_token_traces_exact_and_first_divergence_cpu() -> None:
    mod = _load_bisect_module()
    vocab = {10: "<table>", 11: "<tr>", 12: "<td>", 13: "</table>", 14: "</td>"}
    decode_fn = lambda ids: "".join(vocab.get(int(t), f"<{t}>") for t in ids)

    same = mod.compare_token_traces([10, 11, 12], [10, 11, 12], decode_fn=decode_fn)
    assert same["exact_match"] is True
    assert same["first_divergent_index"] is None
    assert same["common_prefix_len"] == 3

    diff = mod.compare_token_traces([10, 11, 12, 14], [10, 11, 13, 10], decode_fn=decode_fn, context_window=2)
    assert diff["exact_match"] is False
    assert diff["first_divergent_index"] == 2
    assert diff["common_prefix_len"] == 2
    assert diff["ref_token"] == 12
    assert diff["cand_token"] == 13
    assert diff["prefix_tail"] == "<table><tr>"
    assert diff["ref_snippet"] == "<td></td>"
    assert diff["cand_snippet"] == "</table><table>"

    trunc = mod.compare_token_traces([10, 11], [10, 11, 12], decode_fn=decode_fn)
    assert trunc["exact_match"] is False
    assert trunc["first_divergent_index"] == 2
    assert trunc["ref_token"] is None
    assert trunc["cand_token"] == 12


def test_select_batch_images_and_dry_run_cli_cpu(tmp_path: Path) -> None:
    mod = _load_bisect_module()
    for name in ("a_target.png", "b_sib.png", "c_sib.png", "d_sib.png"):
        (tmp_path / name).write_bytes(b"png-stub")
    (tmp_path / "ignore.txt").write_text("not an image", encoding="utf-8")

    selected = mod.select_batch_images(tmp_path / "a_target.png", tmp_path, batch_size=6, target_slot=2)
    assert len(selected) == 6
    assert selected[2].name == "a_target.png"
    assert all(p.suffix == ".png" for p in selected)
    assert selected[0].name == "b_sib.png"
    assert selected[1].name == "c_sib.png"

    out_json = tmp_path / "dry.json"
    rc = mod.main(
        [
            "--target-image",
            str(tmp_path / "a_target.png"),
            "--batch-dir",
            str(tmp_path),
            "--batch-size",
            "8",
            "--out-json",
            str(out_json),
            "--verify-fix",
            "--dry-run",
        ]
    )
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["dry_run"] is True
    assert doc["target_image"] == "a_target.png"
    assert len(doc["batch_files"]) == 8
    assert doc["ocr_kwargs"]["table_mode"] == "html"
    assert doc["ocr_kwargs"]["deskew"] == "auto"
    assert doc["ocr_kwargs"]["latin_only"] is True


def test_single_frame_vision_proxy_splits_batched_grids_cpu() -> None:
    mod = _load_bisect_module()

    class _FakeVision:
        spatial_merge_size = 2

        def __init__(self) -> None:
            self.seen_grids: list[list[tuple[int, int, int]]] = []

        def __call__(self, pixel_values: np.ndarray, grid_thw: list[tuple[int, int, int]]) -> np.ndarray:
            self.seen_grids.append(list(grid_thw))
            return pixel_values[:, :2] + float(len(self.seen_grids))

    fake = _FakeVision()
    proxy = mod._SingleFrameVisionProxy(fake)
    assert proxy.spatial_merge_size == 2

    grids = [(1, 2, 2), (1, 2, 2), (1, 2, 4)]
    total_patches = sum(t * h * w for t, h, w in grids)
    px = np.arange(total_patches * 3, dtype=np.float32).reshape(total_patches, 3)

    out = proxy(px, grids)
    assert fake.seen_grids == [[(1, 2, 2)], [(1, 2, 2)], [(1, 2, 4)]]
    assert proxy.single_frame_calls == 3
    assert out.shape == (total_patches, 2)
    assert np.allclose(out[:4], px[:4, :2] + 1.0)
    assert np.allclose(out[4:8], px[4:8, :2] + 2.0)
    assert np.allclose(out[8:], px[8:, :2] + 3.0)
