"""CPU unit tests for Stream 4 (L-8): logprob confidence telemetry, opt-in escalation, and hybrid digital-PDF splicing."""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pytest

from fast_ocr.types import (
    OCRBox,
    OCRLine,
    OCRResult,
    OCRTimings,
    PageAnalysis,
    summarize_logprob_confidence,
)


def _write_positioned_pdf(path: Path, pages: list[list[tuple[float, float, str, int]]]) -> None:
    """Write a minimal uncompressed PDF placing Helvetica text at exact `(x_pt, y_pt)` coordinates."""
    n = len(pages)
    font_obj = 3 + 2 * n
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objs: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {n} >>\nendobj\n".encode("latin1"),
    ]
    for idx, items in enumerate(pages):
        pnum = 3 + 2 * idx
        cnum = pnum + 1
        ops: list[str] = []
        for x_pt, y_pt, txt, fsize in items:
            esc = str(txt).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"BT /F1 {int(fsize)} Tf 1 0 0 1 {x_pt:g} {y_pt:g} Tm ({esc}) Tj ET")
        stream = "\n".join(ops).encode("latin1")
        objs.append(
            f"{pnum} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_obj} 0 R >> >> /Contents {cnum} 0 R >>\nendobj\n".encode("latin1")
        )
        objs.append(
            f"{cnum} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin1") + stream + b"\nendstream\nendobj\n"
        )
    objs.append(f"{font_obj} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode("latin1"))

    buf = bytearray(b"%PDF-1.4\n")
    offs: list[int] = []
    for obj in objs:
        offs.append(len(buf))
        buf.extend(obj)
    xref = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin1"))
    for off in offs:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin1"))
    buf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin1"))
    path.write_bytes(bytes(buf))


def test_logprob_confidence_summary_and_step_kernel() -> None:
    from fast_ocr.ovis_engine import _StepConfidenceSession, _StepConfidenceWorker, compute_step_logprob_margin

    empty = summarize_logprob_confidence([])
    assert empty.n_tokens == 0
    assert empty.mean_logprob == 0.0
    assert empty.low_conf_frac == 0.0

    lps = [-0.05] * 10 + [-1.5, -1.5, -1.2, -0.8]
    margins = [8.0] * 10 + [0.4, 0.3, 0.6, 0.9]
    summ = summarize_logprob_confidence(lps, margins=margins, window_size=4)
    assert summ.n_tokens == 14
    assert summ.min_window_logprob == pytest.approx((-1.5 - 1.5 - 1.2 - 0.8) / 4.0, abs=1e-6)
    assert summ.low_conf_frac == pytest.approx(4.0 / 14.0, abs=1e-6)
    assert summ.min_window_margin == pytest.approx((0.4 + 0.3 + 0.6 + 0.9) / 4.0, abs=1e-6)
    assert summ.low_margin_frac == pytest.approx(4.0 / 14.0, abs=1e-6)
    d = summ.to_dict()
    assert d["n_tokens"] == 14
    assert d["window_size"] == 4

    # Verify Accelerate vDSP path (N >= 64) and numpy fallback match float64 reference logprob + margin
    rng = np.random.default_rng(7)
    for vocab_n, idx in ((32, 5), (140_307, 12345)):
        logits = (rng.standard_normal(vocab_n).astype(np.float32) * 2.5)
        logits[idx] = 15.0
        ref = logits.astype(np.float64)
        mx_r = float(np.max(ref))
        ref_lse = mx_r + math.log(float(np.sum(np.exp(ref - mx_r))))
        ref_lp = float(ref[idx]) - ref_lse
        ref_margin = float(ref[idx] - np.max(np.delete(ref, idx)))
        lp, margin = compute_step_logprob_margin(logits, idx)
        assert lp == pytest.approx(ref_lp, abs=1e-4)
        assert margin == pytest.approx(ref_margin, abs=1e-4)

    # Async worker session matches direct summary
    worker = _StepConfidenceWorker()
    try:
        sess = _StepConfidenceSession(worker)
        logits_a = np.full(128, -5.0, dtype=np.float32)
        logits_a[10] = 6.0
        sess.submit(logits_a, 10)
        logits_b = np.full(128, -1.0, dtype=np.float32)
        logits_b[20] = 0.0
        sess.submit(logits_b, 20)
        res = sess.finish()
        assert res.n_tokens == 2
        assert res.mean_margin is not None and res.mean_margin > 5.0
    finally:
        worker.close()


def test_ovis_engine_confidence_plumbing_b1_and_batched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx
    from tokenizers import AddedToken, Tokenizer as HfTokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from fast_qwen3.multimodal_batch import BatchedMMItemResult
    from fast_qwen3.tokenizer import FastQwen3Tokenizer
    from fast_ocr.ovis_engine import FastOvisOCREngine

    vocab: dict[str, int] = {ch: i for i, ch in enumerate(sorted(ByteLevel.alphabet()))}
    bpe = HfTokenizer(BPE(vocab=vocab, merges=[]))
    bpe.pre_tokenizer = ByteLevel(add_prefix_space=False)
    bpe.decoder = ByteLevelDecoder(add_prefix_space=False)
    bpe.add_special_tokens(
        [
            AddedToken("<|endoftext|>", special=True),
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<think>", special=True),
            AddedToken("</think>", special=True),
            AddedToken("<|vision_start|>", special=True),
            AddedToken("<|image_pad|>", special=True),
            AddedToken("<|vision_end|>", special=True),
        ]
    )
    tok_p = tmp_path / "tok_conf.json"
    bpe.save(str(tok_p))
    ftok = FastQwen3Tokenizer(tok_p, full_vocab_size=bpe.get_vocab_size(with_added_tokens=True))
    tok_hello = ftok.encode("ok", add_special_tokens=False)

    class _StubLM:
        vocab_n = ftok.vocab_size
        has_full_vocab_fallback = False

        class cfg:
            rot_dims = 64
            rope_theta = 1000000.0
            mrope_section = (11, 11, 10)

        def __init__(self) -> None:
            self.step = 0

        def make_cache(self, *, kv_step: int = 256, kv_i8: bool | str = False):
            return []

        def embed_tokens(self, x: mx.array) -> mx.array:
            return mx.zeros((int(x.shape[0]), int(x.shape[1]), 16), dtype=mx.bfloat16)

        def forward_hidden(self, _ids: Any = None, _cache: Any = None, *, inputs_embeds: mx.array | None = None, **_kw: Any) -> mx.array:
            b = int(inputs_embeds.shape[0]) if inputs_embeds is not None else 1
            s = int(inputs_embeds.shape[1]) if inputs_embeds is not None else 1
            return mx.zeros((b, s, 16), dtype=mx.bfloat16)

        def project_logits(self, h: mx.array, **_kw: Any) -> mx.array:
            out = np.full((int(h.shape[0]), int(h.shape[1]), ftok.vocab_size), -12.0, dtype=np.float32)
            idx = tok_hello[self.step] if self.step < len(tok_hello) else ftok.eos_token_id
            out[:, :, idx] = 8.0
            self.step += 1
            return mx.array(out)

    class _StubVision:
        spatial_merge_size = 2

        def __call__(self, _px: mx.array, grids: list[tuple[int, int, int]]) -> mx.array:
            n_vis = sum((t * h * w) // 4 for t, h, w in grids)
            return mx.zeros((n_vis, 16), dtype=mx.bfloat16)

    eng = object.__new__(FastOvisOCREngine)
    eng.model_dir = tmp_path
    eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [11, 11, 10]}}}
    eng.output_format = "markdown"
    eng.table_mode = "gfm"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.crop_pad_px = 0
    eng.auto_orient = False
    eng.adaptive_resolution = False
    eng.deskew = False
    eng.speculative = "off"
    eng.draft_k = 4
    eng.prefill_chunk_size = 512
    eng.max_tokens = 32
    eng.loop_breaker = False
    eng.auto_loop_recover = False
    eng.collect_logprob_confidence = "auto"
    eng._confidence_worker = None
    eng.image_token_id = int(ftok.backend_tokenizer.token_to_id("<|image_pad|>"))
    eng.tokenizer = ftok
    eng.vocab_remap = None
    eng.vision_model = _StubVision()
    eng.lm = _StubLM()
    eng._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    eng._new_to_old_mx = None
    eng._old_to_new = None
    eng._vision_prepass = None

    im = Image.new("RGB", (64, 64), "white")
    try:
        res_on = eng.ocr_image(im)
        assert "logprob_confidence" in res_on.metadata
        assert res_on.metadata["logprob_confidence"]["n_tokens"] == len(tok_hello)
        assert res_on.metadata["logprob_confidence"]["mean_margin"] > 10.0

        eng.lm.step = 0
        res_off = eng.ocr_image(im, collect_logprob_confidence="off")
        assert "logprob_confidence" not in res_off.metadata
    finally:
        eng.close()

    # Batched B>=2 enables GPU-scalar collect_telemetry in "auto" & "on" modes and disables it in "off" mode (OCR-5)
    seen_collect: list[bool] = []

    def _spy_mm(**kw: Any):
        flag = bool(kw.get("collect_telemetry", False))
        seen_collect.append(flag)
        return [
            BatchedMMItemResult(
                generated_ids=list(tok_hello),
                prompt_tokens=10,
                hit_eos=True,
                hit_max_tokens=False,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=1.0,
                image_grids=[(1, 2, 2)],
                telemetry=(
                    [{"logprob": -0.2, "prob": 0.8187, "entropy": 0.5}] * len(tok_hello)
                    if flag
                    else None
                ),
            )
            for _ in kw["images_per_item"]
        ], {"waves": 1}

    monkeypatch.setattr("fast_ocr.ovis_engine.batched_multimodal_generate", _spy_mm)
    outs_auto = eng.ocr_images([im, im], batch_size=2)
    assert seen_collect[-1] is True
    assert outs_auto[0].metadata["logprob_confidence"]["n_tokens"] == len(tok_hello)
    assert outs_auto[0].metadata["logprob_confidence"]["mean_logprob"] == pytest.approx(-0.2, abs=1e-6)

    outs_off = eng.ocr_images([im, im], batch_size=2, collect_logprob_confidence="off")
    assert seen_collect[-1] is False
    assert "logprob_confidence" not in outs_off[0].metadata

    outs_on = eng.ocr_images([im, im], batch_size=2, collect_logprob_confidence=True)
    assert seen_collect[-1] is True
    assert outs_on[0].metadata["logprob_confidence"]["n_tokens"] == len(tok_hello)
    assert outs_on[0].metadata["logprob_confidence"]["mean_logprob"] == pytest.approx(-0.2, abs=1e-6)


def test_pipeline_confidence_escalation_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_ocr.pipeline import AutoOCRPipeline

    # Gate requirement: auto-escalation stays opt-in (default None)
    assert inspect.signature(AutoOCRPipeline.__init__).parameters["confidence_escalate_dpi"].default is None

    pdf_path = tmp_path / "scan_conf.pdf"
    _write_positioned_pdf(pdf_path, [[(72, 720, "Low contrast line page 0", 11)], [(72, 720, "Clean line page 1", 11)]])

    render_dpis: list[tuple[int, list[int]]] = []
    ovis_calls: list[dict[str, Any]] = []

    def _fake_render(_p: Any, *, dpi: int, page_indices: Any = None, **_kw: Any):
        idxs = [0, 1] if page_indices is None else [int(i) for i in page_indices]
        render_dpis.append((int(dpi), idxs))
        return [Image.new("RGB", (100, 100), "white") for _ in idxs], idxs, 2.0

    class _FakeOvis:
        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            ovis_calls.append(dict(kw))
            out: list[OCRResult] = []
            for idx in kw.get("page_indices", list(range(len(sources)))):
                is_retry = kw.get("crop_margins") is False and kw.get("adaptive_resolution") is False
                lp = -0.05 if (idx == 1 or is_retry) else -0.45
                out.append(
                    OCRResult(
                        text=f"Page {idx} retry={is_retry}",
                        raw_text=f"Page {idx} retry={is_retry}",
                        backend_used="ovis:stub",
                        page_index=int(idx),
                        timings=OCRTimings(decode_ms=5.0, total_ms=10.0, generated_tokens=40),
                        metadata={
                            "logprob_confidence": summarize_logprob_confidence([lp] * 10).to_dict(),
                        },
                    )
                )
            return out

    pipe = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        confidence_escalate_threshold=-0.15,
        ovis_engine=_FakeOvis(),
    )
    monkeypatch.setattr(pipe, "_render_pdf_subset", _fake_render)
    outs = pipe.ocr_pdf(pdf_path, dpi=180, use_native_text=False)

    assert render_dpis == [(180, [0, 1]), (300, [0])]
    assert outs[0].text == "Page 0 retry=True"
    assert outs[0].metadata["confidence_escalation"]["triggered"] is True
    assert outs[0].metadata["confidence_escalation"]["escalate_dpi"] == 300
    assert outs[1].text == "Page 1 retry=False"
    assert "confidence_escalation" not in outs[1].metadata


def test_region_router_multicolumn_guard_and_digital_pdf_hybrid_splice(tmp_path: Path) -> None:
    from fast_ocr.pipeline import AutoOCRPipeline
    from fast_ocr.preprocess import extract_native_pdf_text
    from fast_ocr.region_router import analyze_digital_pdf_splice, extract_escalation_regions

    # 1. Two-column prose with fragmented horizontal spans (00f6c2-like) must NEVER interleave or crop as tables!
    two_col_lines = []
    for row_i in range(10):
        y0 = 0.08 + row_i * 0.04
        y1 = y0 + 0.015
        two_col_lines.append(
            OCRLine(f"Left column sentence number {row_i} explains model design.", 0.98, OCRBox(0.07, y0, 0.48, y1))
        )
        # Split right column row into 2 horizontal fragments like inline bold/math spans
        two_col_lines.append(OCRLine(f"Right col phrase {row_i}", 0.98, OCRBox(0.52, y0, 0.70, y1)))
        two_col_lines.append(OCRLine(f"continues topic cleanly {row_i}.", 0.98, OCRBox(0.72, y0, 0.93, y1)))

    vr_mc = OCRResult(text="", raw_text="", backend_used="apple-vision:accurate:b3", lines=tuple(two_col_lines))
    segs_mc, ok_mc = extract_escalation_regions(vr_mc, (1500, 2000))
    assert ok_mc is False and segs_mc == []

    # 2. Mixed digital PDF: Page 0 = prose+table splice; Page 1 = court caption single-col native; Page 2 = 2-col prose
    pdf_path = tmp_path / "hybrid_splice.pdf"
    p0 = [
        (56, 730, "Quarterly Operations Report", 14),
        (56, 700, "Global software revenue expanded solidly during fiscal year 2026.", 11),
        (56, 682, "Operating leverage improved sequentially as manufacturing bottlenecks eased.", 11),
        (56, 664, "Regional teams maintained strict expense discipline across core hubs.", 11),
        (56, 646, "Management expects sustained free cash flow growth over next year.", 11),
        (64, 580, "Segment", 11),
        (280, 580, "FY2025", 11),
        (430, 580, "FY2026", 11),
        (64, 554, "Cloud Platform", 11),
        (280, 554, "$1,250.00", 11),
        (430, 554, "$1,680.00", 11),
        (64, 528, "Edge Silicon", 11),
        (280, 528, "$840.50", 11),
        (430, 528, "$1,120.75", 11),
        (56, 440, "All figures follow audited consolidated GAAP financial reporting standards.", 11),
        (56, 422, "Subsidiary adjustments are reconciled inside footnote disclosures.", 11),
    ]
    p1 = [
        (180, 735, "UNITED STATES DISTRICT COURT", 13),
        (72, 695, "ACME CORPORATION,", 11),
        (245, 695, ")", 11),
        (350, 695, "Judge A. Smith", 11),
        (120, 675, "Plaintiff,", 11),
        (245, 675, ")", 11),
        (350, 675, "Case No. 1:26-cv-00412", 11),
        (72, 655, "WIDGET HOLDINGS LLC,", 11),
        (245, 655, ")", 11),
        (350, 655, "Civil Action", 11),
        (72, 590, "Because no genuine dispute of material fact remains, summary judgment is GRANTED.", 11),
    ]
    p2 = [
        (56, 700, "First column paragraph one describes", 11),
        (56, 682, "long-term productivity growth trends", 11),
        (56, 664, "across domestic fabrication plants", 11),
        (56, 646, "and regional equipment supply chains.", 11),
        (56, 628, "Capital utilization remained elevated.", 11),
        (330, 700, "Second column commentary begins cleanly", 11),
        (330, 682, "after the first column completes", 11),
        (330, 664, "with quarterly monetary policy notes", 11),
        (330, 646, "and sovereign yield curve analysis.", 11),
        (330, 628, "Inflation expectations stayed anchored.", 11),
    ]
    _write_positioned_pdf(pdf_path, [p0, p1, p2])

    native_pages = extract_native_pdf_text(pdf_path)
    specs0, disp0 = analyze_digital_pdf_splice(native_pages[0])
    specs1, disp1 = analyze_digital_pdf_splice(native_pages[1])
    specs2, disp2 = analyze_digital_pdf_splice(native_pages[2])
    assert disp0 == "splice_tables" and any(s[0] == "table" for s in specs0)
    assert disp1 == "single_column_clean" and specs1 == []
    assert disp2 == "multi_column" and specs2 == []

    # Wire into AutoOCRPipeline(region_routing=True): Page 0 splices 1 crop at min_pixels=4096, Page 1 runs native!
    crop_calls: list[dict[str, Any]] = []

    class _FakeVisionFailIfCalled:
        def recognize_image(self, *_a: Any, **_kw: Any) -> OCRResult:
            raise AssertionError("ANE Vision should not run on clean digital splice/single-column pages")

    class _FakeSpliceOvis:
        def ocr_image(self, src: Image.Image, **kw: Any) -> OCRResult:
            crop_calls.append({"size": src.size, "min_pixels": kw.get("min_pixels")})
            return OCRResult(
                text=(
                    "| Segment | FY2025 | FY2026 |\n"
                    "| --- | --- | --- |\n"
                    "| Cloud Platform | $1,250.00 | $1,680.00 |\n"
                    "| Edge Silicon | $840.50 | $1,120.75 |"
                ),
                raw_text="table",
                backend_used="ovis:stub",
                timings=OCRTimings(decode_ms=4.0, total_ms=8.0, generated_tokens=32),
            )

        def ocr_images(self, srcs: list[Image.Image], **kw: Any) -> list[OCRResult]:
            return [self.ocr_image(s, **kw) for s in srcs]

    with AutoOCRPipeline(
        backend="auto",
        region_routing=True,
        vision_ocr=_FakeVisionFailIfCalled(),
        ovis_engine=_FakeSpliceOvis(),
    ) as pipe:
        res_list = pipe.ocr_pdf(pdf_path, dpi=150, page_indices=[0, 1])

    assert len(res_list) == 2
    assert len(crop_calls) == 1
    assert crop_calls[0]["min_pixels"] == 4096
    r0, r1 = res_list
    assert r0.backend_used == "ovis:stub+native-splice"
    assert r0.metadata["region_routing"]["mode"] == "digital_pdf_splice"
    assert "Global software revenue expanded solidly" in r0.text
    assert "| Cloud Platform | $1,250.00 | $1,680.00 |" in r0.text
    assert "Subsidiary adjustments are reconciled" in r0.text
    assert r0.text.index("Global software revenue") < r0.text.index("| Cloud Platform |") < r0.text.index("Subsidiary adjustments")
    assert r1.backend_used == "native"
    assert "ACME CORPORATION" in r1.text and "summary judgment is GRANTED" in r1.text


def test_single_column_clean_guard_blocks_math_financial_table_and_vector_grids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`single_column_clean` must never bypass formula_or_math, financial_table, or dense vector-grid pages (fs-rzqv)."""
    from dataclasses import replace as dc_replace

    from fast_ocr import pipeline as pipeline_mod
    from fast_ocr.apple_vision import analyze_page_from_lines
    from fast_ocr.pipeline import AutoOCRPipeline
    from fast_ocr.preprocess import extract_native_pdf_text
    from fast_ocr.region_router import (
        SINGLE_COLUMN_CLEAN_MAX_PATHS,
        analyze_digital_pdf_splice,
        extract_escalation_regions,
    )

    assert SINGLE_COLUMN_CLEAN_MAX_PATHS == 100

    # Page 0: single-column math prose where each row has <3 math symbols so `_row_is_formula_like`
    # misses it and raw `analyze_digital_pdf_splice` returns `"single_column_clean"`, while
    # `analyze_page_from_lines` detects `formula_or_math` (mirrors arxiv_math/2503.07410_pg12.pdf).
    math_prose = [
        (72, 740, "12 LARRY GUTH", 11),
        (72, 712, "Consider polynomial time bounds for large values of Dirichlet polynomials.", 11),
        (72, 692, "For parameters with N = 200 we seek sharp bounds across all matrices.", 11),
        (72, 672, "In the standard regime we fix p = 4 and study the growth rate of the norm.", 11),
        (72, 652, "Previous bounds required setting q = 2 and bounding the tail contribution.", 11),
        (72, 632, "Combining these estimates with k = 3 gives the main theoretical theorem.", 11),
        (72, 612, "Every step of the argument remains elementary and self-contained below.", 11),
    ]
    # Page 1: clean single-column prose used to test path_count boundaries (0, 99, 100, 513) and
    # financial_table single_column_clean refusal.
    clean_prose = [
        (72, 740, "Quarterly Narrative Summary", 13),
        (72, 708, "Regional manufacturing facilities operated at high utilization throughout the period.", 11),
        (72, 688, "Supply chain lead times normalized across all domestic distribution centers.", 11),
        (72, 668, "Engineering teams shipped firmware revisions ahead of the scheduled launch window.", 11),
        (72, 648, "Customer retention remained stable across commercial and public-sector accounts.", 11),
        (72, 628, "Capital expenditures tracked strictly within the board-approved operating plan.", 11),
    ]
    # Page 2: clean prose + compact 3-row embedded financial table (5 currency hits -> financial_table).
    prose_with_fin_table = [
        (56, 740, "Consolidated Financial Highlights", 14),
        (56, 710, "Audited segment performance remained resilient across every operating division.", 11),
        (56, 692, "Working capital improved steadily as receivable collection cycles shortened.", 11),
        (56, 674, "Operating expenses were disciplined while core product investment expanded.", 11),
        (56, 656, "Summary consolidated revenue and margin metrics appear in the table below.", 11),
        (64, 596, "Division", 11),
        (260, 596, "FY2025", 11),
        (410, 596, "FY2026", 11),
        (64, 572, "Cloud Services", 11),
        (260, 572, "$1,250.00", 11),
        (410, 572, "$1,680.00", 11),
        (64, 548, "Edge Hardware", 11),
        (260, 548, "$840.50", 11),
        (410, 548, "$1,120.75", 11),
        (64, 524, "Support Total", 11),
        (260, 524, "$310.25", 11),
        (410, 524, "$425.00", 11),
        (56, 452, "All amounts conform to audited consolidated GAAP reporting conventions.", 11),
        (56, 434, "Footnote reconciliations accompany the quarterly regulatory filing.", 11),
    ]
    # Page 3: math prose + compact 3-row embedded table -> MUST NOT splice corrupted non-LaTeX prose!
    math_with_table = [
        (56, 740, "Asymptotic Bounds and Numerical Summary", 13),
        (56, 710, "For parameters with N = 200 we evaluate the discrete norm over sparse grids.", 11),
        (56, 692, "In the critical regime we set p = 4 and verify stability under perturbation.", 11),
        (56, 674, "Setting q = 2 recovers the classical baseline bound for every matrix family.", 11),
        (56, 656, "Finally fixing k = 3 produces the empirical comparison summarized below.", 11),
        (64, 596, "Method", 11),
        (260, 596, "Bound", 11),
        (410, 596, "Cost", 11),
        (64, 572, "Baseline", 11),
        (260, 572, "12.40", 11),
        (410, 572, "$150.00", 11),
        (64, 548, "Improved", 11),
        (260, 548, "8.15", 11),
        (410, 548, "$95.00", 11),
        (56, 462, "All numerical experiments ran on deterministic synthetic Dirichlet ensembles.", 11),
    ]

    pdf_path = tmp_path / "single_col_guards.pdf"
    _write_positioned_pdf(pdf_path, [math_prose, clean_prose, prose_with_fin_table, math_with_table])
    extracted = extract_native_pdf_text(pdf_path)

    # 1. Verify raw analyze_page_from_lines + analyze_digital_pdf_splice preconditions.
    pa_math = analyze_page_from_lines(extracted[0].lines, None, 612, 792, native_text=True)
    assert pa_math.needs_vlm is True and "formula_or_math" in pa_math.escalation_reasons
    assert analyze_digital_pdf_splice(extracted[0]) == ([], "single_column_clean")

    pa_fin = analyze_page_from_lines(extracted[2].lines, None, 612, 792, native_text=True)
    assert pa_fin.needs_vlm is True and "financial_table" in pa_fin.escalation_reasons
    specs_fin, disp_fin = analyze_digital_pdf_splice(extracted[2])
    assert disp_fin == "splice_tables" and any(s[0] == "table" for s in specs_fin)

    pa_math_tbl = analyze_page_from_lines(extracted[3].lines, None, 612, 792, native_text=True)
    assert pa_math_tbl.needs_vlm is True and "formula_or_math" in pa_math_tbl.escalation_reasons
    assert analyze_digital_pdf_splice(extracted[3])[1] == "splice_tables"

    # 2. Vector path_count guard in analyze_digital_pdf_splice: <100 allowed, >=100 refused ("vector_dense").
    clean_p = extracted[1]
    assert analyze_digital_pdf_splice(dc_replace(clean_p, path_count=0)) == ([], "single_column_clean")
    assert analyze_digital_pdf_splice(dc_replace(clean_p, path_count=99)) == ([], "single_column_clean")
    assert analyze_digital_pdf_splice(dc_replace(clean_p, path_count=100)) == ([], "vector_dense")
    assert analyze_digital_pdf_splice(dc_replace(clean_p, path_count=513)) == ([], "vector_dense")
    assert analyze_digital_pdf_splice(dc_replace(clean_p, path_count=0), max_single_column_clean_paths=0) == (
        [],
        "vector_dense",
    )
    assert analyze_digital_pdf_splice(dc_replace(clean_p, path_count=100), max_single_column_clean_paths=120) == (
        [],
        "single_column_clean",
    )
    # Compact vector-ruled embedded table (>=100 paths) still splices cleanly when table rows ARE detected.
    specs_vec_tbl, disp_vec_tbl = analyze_digital_pdf_splice(dc_replace(extracted[2], path_count=150))
    assert disp_vec_tbl == "splice_tables" and any(s[0] == "table" for s in specs_vec_tbl)

    # 3. End-to-end AutoOCRPipeline(backend="auto", region_routing=True):
    #    - Page 0 (formula_or_math) -> full-page VLM (NOT native bypass)
    #    - Page 1 (clean prose) -> native bypass (fast path preserved!)
    #    - Page 2 (financial_table + compact table) -> hybrid digital splice preserved!
    #    - Page 3 (formula_or_math + compact table) -> full-page VLM (NOT splice!)
    vision_seen: list[int] = []
    ovis_full_seen: list[int] = []
    ovis_crop_calls = 0

    class _SpyVisionEscalate:
        def recognize_image(self, _src: Any, *, page_index: int = 0, **_kw: Any) -> OCRResult:
            vision_seen.append(int(page_index))
            # Populate lines from extracted pages so `_try_region_route_pages` genuinely calls
            # `extract_escalation_regions` end-to-end instead of short-circuiting on empty `lines`.
            idx = int(page_index)
            pg_lines = extracted[idx].lines if 0 <= idx < len(extracted) else ()
            return OCRResult(
                text="vision stub",
                raw_text="vision stub",
                backend_used="apple-vision:stub",
                page_index=idx,
                lines=pg_lines,
                analysis=PageAnalysis(
                    width=1000,
                    height=1400,
                    line_count=max(10, len(pg_lines)),
                    char_count=400,
                    digit_ratio=0.05,
                    currency_hits=0,
                    mean_confidence=0.98,
                    low_conf_line_ratio=0.0,
                    median_line_height=0.015,
                    inferred_rotation_cw=0,
                    ink_crop_box_px=None,
                    ink_area_ratio=0.6,
                    estimated_columns=1,
                    table_score=0.1,
                    needs_vlm=True,
                    escalation_reasons=("formula_or_math",),
                ),
            )

        def recognize_images(self, srcs: Sequence[Any], *, page_indices: Sequence[int] | None = None, **kw: Any) -> list[OCRResult]:
            idxs = list(range(len(srcs))) if page_indices is None else [int(i) for i in page_indices]
            return [self.recognize_image(s, page_index=i, **kw) for s, i in zip(srcs, idxs)]

    class _SpyOvisFullAndSplice:
        def ocr_image(self, _src: Any, *, page_index: int = 0, min_pixels: int | None = None, **_kw: Any) -> OCRResult:
            nonlocal ovis_crop_calls
            if min_pixels == 4096:
                ovis_crop_calls += 1
                return OCRResult(
                    text="| Division | FY2025 | FY2026 |\n| --- | --- | --- |\n| Cloud Services | $1,250.00 | $1,680.00 |",
                    raw_text="table",
                    backend_used="ovis:stub",
                    page_index=int(page_index),
                    timings=OCRTimings(decode_ms=3.0, total_ms=6.0, generated_tokens=20),
                )
            ovis_full_seen.append(int(page_index))
            return OCRResult(
                text=f"VLM full page {page_index}",
                raw_text=f"VLM full page {page_index}",
                backend_used="ovis:stub",
                page_index=int(page_index),
                timings=OCRTimings(decode_ms=5.0, total_ms=10.0, generated_tokens=30),
            )

        def ocr_images(self, srcs: Sequence[Any], *, page_indices: Sequence[int] | None = None, **kw: Any) -> list[OCRResult]:
            idxs = list(range(len(srcs))) if page_indices is None else [int(i) for i in page_indices]
            return [self.ocr_image(s, page_index=i, **kw) for s, i in zip(srcs, idxs)]

    with AutoOCRPipeline(
        backend="auto",
        region_routing=True,
        vision_ocr=_SpyVisionEscalate(),
        ovis_engine=_SpyOvisFullAndSplice(),
    ) as pipe:
        outs = pipe.ocr_pdf(pdf_path, dpi=100)

    assert [r.backend_used for r in outs] == [
        "ovis:stub",
        "native",
        "ovis:stub+native-splice",
        "ovis:stub",
    ]
    assert vision_seen == [0, 3]
    assert ovis_full_seen == [0, 3]
    assert ovis_crop_calls == 1

    # 4. Pipeline `single_column_clean` guard on `financial_table` (0 paths) AND vector-grid (`path_count=100`
    #    with only `multi_column_table`), plus exact below-threshold (`path_count=99`, `two_column_layout` -> native).
    synth_pages = [
        dc_replace(clean_p, page_index=0, path_count=0),    # financial_table + single_column_clean -> MUST escalate!
        dc_replace(clean_p, page_index=1, path_count=100),  # multi_column_table + 100 paths -> vector_dense -> MUST escalate!
        dc_replace(clean_p, page_index=2, path_count=99),   # two_column_layout + 99 paths -> single_column_clean -> native!
    ]
    reasons_by_idx = {
        0: ("financial_table",),
        1: ("multi_column_table",),
        2: ("two_column_layout",),
    }

    def _fake_extract(_p: Any, page_indices: Any = None):
        return synth_pages

    call_idx = {"n": 0}

    def _fake_analyze(lines: Any, img: Any, w: int, h: int, *, native_text: bool = False):
        idx = call_idx["n"]
        call_idx["n"] += 1
        return PageAnalysis(
            width=w,
            height=h,
            line_count=len(lines),
            char_count=400,
            digit_ratio=0.05,
            currency_hits=5 if idx == 0 else 0,
            mean_confidence=1.0,
            low_conf_line_ratio=0.0,
            median_line_height=0.015,
            inferred_rotation_cw=0,
            ink_crop_box_px=None,
            ink_area_ratio=0.6,
            estimated_columns=3 if idx < 2 else 2,
            table_score=0.6,
            needs_vlm=True,
            escalation_reasons=reasons_by_idx[idx],
        )

    vision_seen.clear()
    ovis_full_seen.clear()
    ovis_crop_calls = 0
    monkeypatch.setattr(pipeline_mod, "extract_native_pdf_text", _fake_extract)
    monkeypatch.setattr(pipeline_mod, "analyze_page_from_lines", _fake_analyze)
    with AutoOCRPipeline(
        backend="auto",
        region_routing=True,
        vision_ocr=_SpyVisionEscalate(),
        ovis_engine=_SpyOvisFullAndSplice(),
    ) as pipe:
        monkeypatch.setattr(
            pipe,
            "_render_pdf_subset",
            lambda _p, *, dpi, page_indices=None, **_kw: (
                [Image.new("RGB", (100, 100), "white") for _ in (page_indices or [])],
                list(page_indices or []),
                1.0,
            ),
        )
        outs_synth = pipe.ocr_pdf(pdf_path, dpi=100)

    assert [r.backend_used for r in outs_synth] == ["ovis:stub", "ovis:stub", "native"]
    assert vision_seen == [0, 1]
    assert ovis_full_seen == [0, 1]
    assert ovis_crop_calls == 0

    # 5. Vision-path `extract_escalation_regions` honors `analysis.escalation_reasons` for `formula_or_math`.
    vis_math_tbl = OCRResult(
        text="math + table",
        raw_text="math + table",
        backend_used="apple-vision:accurate:b3",
        lines=extracted[3].lines,
        analysis=pa_math_tbl,
    )
    assert extract_escalation_regions(vis_math_tbl, (1000, 1400)) == ([], False)
    segs_opt_in, ok_opt_in = extract_escalation_regions(vis_math_tbl, (1000, 1400), allow_formula_regions=True)
    assert ok_opt_in is True and any(s.kind == "table" for s in segs_opt_in)


def test_single_column_clean_validation_fail_closed_allowlist_and_vision_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate fail-fast path_count guards, fail-closed allowlist, null-safe reasons, and ocr_image region routing."""
    from dataclasses import replace as dc_replace
    from types import SimpleNamespace

    from fast_ocr import pipeline as pipeline_mod
    from fast_ocr.pipeline import AutoOCRPipeline
    from fast_ocr.preprocess import extract_native_pdf_text
    from fast_ocr.region_router import (
        _classify_rows_and_group,
        _normalize_escalation_reasons,
        _passes_region_guards,
        analyze_digital_pdf_splice,
        compute_adaptive_max_pixels,
        extract_escalation_regions,
    )

    clean_prose = [
        (72, 740, "Quarterly Narrative Summary", 13),
        (72, 708, "Regional manufacturing facilities operated at high utilization throughout the period.", 11),
        (72, 688, "Supply chain lead times normalized across all domestic distribution centers.", 11),
        (72, 668, "Engineering teams shipped firmware revisions ahead of the scheduled launch window.", 11),
        (72, 648, "Customer retention remained stable across commercial and public-sector accounts.", 11),
        (72, 628, "Capital expenditures tracked strictly within the board-approved operating plan.", 11),
    ]
    prose_with_table = [
        (56, 740, "Consolidated Financial Highlights", 14),
        (56, 710, "Audited segment performance remained resilient across every operating division.", 11),
        (56, 692, "Working capital improved steadily as receivable collection cycles shortened.", 11),
        (56, 674, "Operating expenses were disciplined while core product investment expanded.", 11),
        (56, 656, "Summary consolidated revenue and margin metrics appear in the table below.", 11),
        (64, 596, "Division", 11),
        (260, 596, "FY2025", 11),
        (410, 596, "FY2026", 11),
        (64, 572, "Cloud Services", 11),
        (260, 572, "$1,250.00", 11),
        (410, 572, "$1,680.00", 11),
        (64, 548, "Edge Hardware", 11),
        (260, 548, "$840.50", 11),
        (410, 548, "$1,120.75", 11),
        (56, 452, "All amounts conform to audited consolidated GAAP reporting conventions.", 11),
        (56, 434, "Footnote reconciliations accompany the quarterly regulatory filing.", 11),
    ]
    pdf_path = tmp_path / "validation_allowlist.pdf"
    _write_positioned_pdf(pdf_path, [clean_prose, prose_with_table])
    clean_p, table_p = extract_native_pdf_text(pdf_path)

    # 1. Fail-fast validation of `max_single_column_clean_paths` (even on ineligible empty-lines pages!).
    ineligible_p = dc_replace(clean_p, lines=())
    grouped_tbl, row_kinds_tbl, rows_tbl, _ = _classify_rows_and_group(table_p.lines)
    for bad_max in (False, True, np.bool_(True), -1, None, 1.5, "100"):
        with pytest.raises(ValueError, match="max_single_column_clean_paths"):
            analyze_digital_pdf_splice(clean_p, max_single_column_clean_paths=bad_max)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_single_column_clean_paths"):
            analyze_digital_pdf_splice(ineligible_p, max_single_column_clean_paths=bad_max)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_single_column_clean_paths"):
            _passes_region_guards(
                grouped_tbl,
                row_kinds_tbl,
                rows_tbl,
                max_regions=4,
                min_prose_lines=4,
                max_vlm_row_frac=0.55,
                allow_formula_regions=False,
                max_single_column_clean_paths=bad_max,  # type: ignore[arg-type]
            )

    # 2. Safe `path_count` normalization (`None`, missing attr, negative `-1`, `np.integer`, and bool/non-int rejection).
    none_path_stub = SimpleNamespace(
        native_control_char_count=0,
        native_garbled_ratio=0.0,
        image_count=0,
        lines=clean_p.lines,
        path_count=None,
    )
    missing_path_stub = SimpleNamespace(
        native_control_char_count=0,
        native_garbled_ratio=0.0,
        image_count=0,
        lines=clean_p.lines,
    )
    assert analyze_digital_pdf_splice(none_path_stub) == ([], "single_column_clean")  # type: ignore[arg-type]
    assert analyze_digital_pdf_splice(none_path_stub, max_single_column_clean_paths=0) == ([], "vector_dense")  # type: ignore[arg-type]
    assert analyze_digital_pdf_splice(missing_path_stub) == ([], "single_column_clean")  # type: ignore[arg-type]
    assert analyze_digital_pdf_splice(missing_path_stub, max_single_column_clean_paths=0) == ([], "vector_dense")  # type: ignore[arg-type]
    assert analyze_digital_pdf_splice(dc_replace(clean_p, path_count=-1)) == ([], "single_column_clean")
    assert analyze_digital_pdf_splice(dc_replace(clean_p, path_count=-1), max_single_column_clean_paths=0) == (
        [],
        "vector_dense",
    )
    # NumPy integer scalars (`np.int64`) work cleanly for both `path_count` and `max_single_column_clean_paths`.
    assert analyze_digital_pdf_splice(dc_replace(clean_p, path_count=np.int64(99))) == ([], "single_column_clean")  # type: ignore[arg-type]
    assert analyze_digital_pdf_splice(dc_replace(clean_p, path_count=np.int64(100))) == ([], "vector_dense")  # type: ignore[arg-type]
    assert analyze_digital_pdf_splice(dc_replace(clean_p, path_count=np.int64(-1)), max_single_column_clean_paths=np.int64(0)) == (  # type: ignore[arg-type]
        [],
        "vector_dense",
    )
    assert analyze_digital_pdf_splice(dc_replace(clean_p, path_count=np.int64(99)), max_single_column_clean_paths=np.int64(100)) == (  # type: ignore[arg-type]
        [],
        "single_column_clean",
    )
    with pytest.raises(ValueError, match="max_single_column_clean_paths"):
        analyze_digital_pdf_splice(clean_p, max_single_column_clean_paths=np.int64(-1))  # type: ignore[arg-type]
    grouped_clean, row_kinds_clean, rows_clean, _ = _classify_rows_and_group(clean_p.lines)
    assert _passes_region_guards(
        grouped_clean,
        row_kinds_clean,
        rows_clean,
        max_regions=4,
        min_prose_lines=4,
        max_vlm_row_frac=0.55,
        allow_formula_regions=False,
        path_count=None,
        max_single_column_clean_paths=0,
    ) == (False, "vector_dense")
    assert _passes_region_guards(
        grouped_clean,
        row_kinds_clean,
        rows_clean,
        max_regions=4,
        min_prose_lines=4,
        max_vlm_row_frac=0.55,
        allow_formula_regions=False,
        path_count=-1,
        max_single_column_clean_paths=0,
    ) == (False, "vector_dense")
    for bad_pc in (True, False, np.bool_(False), 1.5, "5"):
        with pytest.raises(ValueError, match="path_count"):
            analyze_digital_pdf_splice(SimpleNamespace(native_control_char_count=0, native_garbled_ratio=0.0, image_count=0, lines=clean_p.lines, path_count=bad_pc))  # type: ignore[arg-type]
        # Fail-fast even on ineligible (empty-lines) pages!
        with pytest.raises(ValueError, match="path_count"):
            analyze_digital_pdf_splice(SimpleNamespace(native_control_char_count=0, native_garbled_ratio=0.0, image_count=0, lines=(), path_count=bad_pc))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="path_count"):
            _passes_region_guards(
                grouped_clean,
                row_kinds_clean,
                rows_clean,
                max_regions=4,
                min_prose_lines=4,
                max_vlm_row_frac=0.55,
                allow_formula_regions=False,
                path_count=bad_pc,  # type: ignore[arg-type]
            )

    # 2b. Shared `_normalize_escalation_reasons`: null-safe, bare str/bytes (never char-split), NumPy arrays, single-use iterators.
    assert _normalize_escalation_reasons(None) == frozenset()
    assert _normalize_escalation_reasons("") == frozenset()
    assert _normalize_escalation_reasons("formula_or_math") == frozenset({"formula_or_math"})
    assert _normalize_escalation_reasons(b"financial_table") == frozenset({"financial_table"})
    assert _normalize_escalation_reasons(np.array(["formula_or_math", "multi_column_table"])) == frozenset(
        {"formula_or_math", "multi_column_table"}
    )
    assert _normalize_escalation_reasons(np.array("tiny_font_scan")) == frozenset({"tiny_font_scan"})
    assert _normalize_escalation_reasons(np.array([], dtype=str)) == frozenset()
    assert _normalize_escalation_reasons(iter(["two_column_layout", None, ""])) == frozenset({"two_column_layout"})

    # 3. `extract_escalation_regions`: null-safe `escalation_reasons`, `()`, `financial_table` preserved,
    #    and `("financial_table", "formula_or_math")` falls back full-page `([], False)`.
    def _mk_pa(reasons: Any, *, needs_vlm: bool = True) -> PageAnalysis:
        return PageAnalysis(
            width=1000,
            height=1400,
            line_count=len(table_p.lines),
            char_count=500,
            digit_ratio=0.08,
            currency_hits=4,
            mean_confidence=0.98,
            low_conf_line_ratio=0.0,
            median_line_height=0.015,
            inferred_rotation_cw=0,
            ink_crop_box_px=None,
            ink_area_ratio=0.6,
            estimated_columns=3,
            table_score=0.5,
            needs_vlm=needs_vlm,
            escalation_reasons=reasons,
        )

    for ok_reasons in (None, (), ("financial_table",)):
        vr = OCRResult(
            text="prose + table",
            raw_text="prose + table",
            backend_used="apple-vision:accurate:b3",
            lines=table_p.lines,
            analysis=_mk_pa(ok_reasons),
        )
        segs, ok = extract_escalation_regions(vr, (1000, 1400))
        assert ok is True and any(s.kind == "table" for s in segs), f"expected region routing for {ok_reasons!r}"

    vr_fin_math = OCRResult(
        text="prose + table + math",
        raw_text="prose + table + math",
        backend_used="apple-vision:accurate:b3",
        lines=table_p.lines,
        analysis=_mk_pa(("financial_table", "formula_or_math")),
    )
    assert extract_escalation_regions(vr_fin_math, (1000, 1400)) == ([], False)
    segs_fin_math_opt, ok_fin_math_opt = extract_escalation_regions(
        vr_fin_math, (1000, 1400), allow_formula_regions=True
    )
    assert ok_fin_math_opt is True and any(s.kind == "table" for s in segs_fin_math_opt)

    # Fail-closed Vision allowlist rejects incomplete coverage, compact crops, rotated pages, bare-str/ndarray math, and unknown future reasons.
    for blocked_reasons in (
        ("incomplete_vision_coverage",),
        ("financial_table", "incomplete_vision_coverage"),
        ("compact_table_crop",),
        ("rotated_page",),
        ("empty_or_tiny_vision_text",),
        ("future_unrecognized_reason",),
        "formula_or_math",
        np.array(["financial_table", "formula_or_math"]),
    ):
        vr_blocked = OCRResult(
            text="prose + table",
            raw_text="prose + table",
            backend_used="apple-vision:accurate:b3",
            lines=table_p.lines,
            analysis=_mk_pa(blocked_reasons),
        )
        assert extract_escalation_regions(vr_blocked, (1000, 1400)) == ([], False), f"expected block for {blocked_reasons!r}"
    # Duck-typed `vision_res` lacking `analysis` or `escalation_reasons` works cleanly without AttributeError,
    # and `compute_adaptive_max_pixels` accepts None / bare str / NumPy array `escalation_reasons`.
    duck_vr = SimpleNamespace(lines=table_p.lines, analysis=SimpleNamespace())
    segs_duck, ok_duck = extract_escalation_regions(duck_vr, (1000, 1400))  # type: ignore[arg-type]
    assert ok_duck is True and any(s.kind == "table" for s in segs_duck)
    assert compute_adaptive_max_pixels(_mk_pa(None), (2000, 2800)) > 0
    assert compute_adaptive_max_pixels(_mk_pa("tiny_font_scan"), (2000, 2800)) == 8_388_608
    assert compute_adaptive_max_pixels(_mk_pa(np.array(["tiny_font_scan", "multi_column_table"])), (2000, 2800)) == 8_388_608

    # 4. End-to-end `ocr_image(..., region_routing=True)` with populated Vision lines:
    #    - `("financial_table", "formula_or_math")` declines region routing -> full-page VLM (0 crop calls)
    #    - `("financial_table",)` routes compact table crop -> `+ane-regions` (1 crop call at min_pixels=4096)
    img_crop_calls = 0
    img_full_calls = 0

    class _SpyImageOvis:
        def ocr_image(self, _src: Any, *, page_index: int = 0, min_pixels: int | None = None, **_kw: Any) -> OCRResult:
            nonlocal img_crop_calls, img_full_calls
            if min_pixels == 4096:
                img_crop_calls += 1
                return OCRResult(
                    text="| Division | FY2025 | FY2026 |\n| --- | --- | --- |\n| Cloud Services | $1,250.00 | $1,680.00 |",
                    raw_text="table",
                    backend_used="ovis:stub",
                    page_index=int(page_index),
                    timings=OCRTimings(decode_ms=3.0, total_ms=6.0, generated_tokens=20),
                )
            img_full_calls += 1
            return OCRResult(
                text="VLM full image",
                raw_text="VLM full image",
                backend_used="ovis:stub",
                page_index=int(page_index),
                timings=OCRTimings(decode_ms=5.0, total_ms=10.0, generated_tokens=30),
            )

        def ocr_images(self, srcs: Sequence[Any], *, page_indices: Sequence[int] | None = None, **kw: Any) -> list[OCRResult]:
            idxs = list(range(len(srcs))) if page_indices is None else [int(i) for i in page_indices]
            return [self.ocr_image(s, page_index=i, **kw) for s, i in zip(srcs, idxs)]

    class _StaticVision:
        def __init__(self, reasons: tuple[str, ...]) -> None:
            self._reasons = reasons

        def recognize_image(self, _src: Any, *, page_index: int = 0, **_kw: Any) -> OCRResult:
            return OCRResult(
                text="vision prose + table",
                raw_text="vision prose + table",
                backend_used="apple-vision:stub",
                page_index=int(page_index),
                lines=table_p.lines,
                analysis=_mk_pa(self._reasons),
            )

    blank_img = Image.new("RGB", (1000, 1400), "white")
    with AutoOCRPipeline(
        backend="auto",
        region_routing=True,
        deskew="off",
        normalize_faded_scans=False,
        vision_ocr=_StaticVision(("financial_table", "formula_or_math")),
        ovis_engine=_SpyImageOvis(),
    ) as pipe_math:
        r_math = pipe_math.ocr_image(blank_img)
    assert r_math.backend_used == "ovis:stub"
    assert img_full_calls == 1 and img_crop_calls == 0

    with AutoOCRPipeline(
        backend="auto",
        region_routing=True,
        deskew="off",
        normalize_faded_scans=False,
        vision_ocr=_StaticVision(("financial_table",)),
        ovis_engine=_SpyImageOvis(),
    ) as pipe_fin:
        r_fin = pipe_fin.ocr_image(blank_img)
    assert r_fin.backend_used == "ovis:stub+ane-regions"
    assert img_full_calls == 1 and img_crop_calls == 1

    # 5. Pipeline fail-closed allowlists for `single_column_clean` AND digital `splice_tables`, plus
    #    null-safe / bare-str / NumPy-array / single-use-iterator `escalation_reasons` handling:
    #    - `needs_vlm=True` with `None` or `()` reasons MUST fail closed to VLM (both clean_p and table_p).
    #    - Non-allowlisted reasons (`high_digit_density`, `compact_table_crop`, `tiny_font_scan`,
    #      `empty_or_tiny_vision_text`, `rotated_page`, `incomplete_vision_coverage`, unknown future reasons)
    #      refuse `single_column_clean`; non-splice-allowlisted reasons also skip `splice_tables`.
    #    - Bare `str`, NumPy array, and single-use iterator reasons are materialized once before 2-col check
    #      so single-use iterators are never exhausted before the splice/single_column_clean gate.
    cases: list[tuple[Any, Any, bool, str]] = [
        (clean_p, None, True, "ovis:stub"),
        (clean_p, (), True, "ovis:stub"),
        (clean_p, ("high_digit_density",), True, "ovis:stub"),
        (clean_p, ("compact_table_crop",), True, "ovis:stub"),
        (clean_p, ("tiny_font_scan",), True, "ovis:stub"),
        (clean_p, ("empty_or_tiny_vision_text",), True, "ovis:stub"),
        (clean_p, ("future_unrecognized_reason",), True, "ovis:stub"),
        (clean_p, "formula_or_math", True, "ovis:stub"),
        (clean_p, np.array(["formula_or_math"]), True, "ovis:stub"),
        (clean_p, iter(["formula_or_math"]), True, "ovis:stub"),
        (table_p, None, True, "ovis:stub"),
        (table_p, (), True, "ovis:stub"),
        (table_p, ("tiny_font_scan",), True, "ovis:stub"),
        (table_p, ("compact_table_crop",), True, "ovis:stub"),
        (table_p, ("empty_or_tiny_vision_text",), True, "ovis:stub"),
        (table_p, ("rotated_page",), True, "ovis:stub"),
        (table_p, ("incomplete_vision_coverage",), True, "ovis:stub"),
        (table_p, ("future_unrecognized_reason",), True, "ovis:stub"),
        (clean_p, None, False, "native"),
        (clean_p, ("two_column_layout",), True, "native"),
        (clean_p, ("multi_column_table",), True, "native"),
        (clean_p, iter(["two_column_layout"]), True, "native"),
        (table_p, ("financial_table",), True, "ovis:stub+native-splice"),
    ]
    synth_pages = [dc_replace(base_p, page_index=i, path_count=0) for i, (base_p, _r, _nv, _exp) in enumerate(cases)]

    idx_state = {"i": 0}

    def _fake_analyze_allowlist(lines: Any, _img: Any, w: int, h: int, *, native_text: bool = False) -> PageAnalysis:
        cur = idx_state["i"]
        idx_state["i"] += 1
        _base_p, reasons, needs_vlm, _exp = cases[cur]
        return PageAnalysis(
            width=w,
            height=h,
            line_count=len(lines),
            char_count=400,
            digit_ratio=0.05,
            currency_hits=0,
            mean_confidence=1.0,
            low_conf_line_ratio=0.0,
            median_line_height=0.015,
            inferred_rotation_cw=0,
            ink_crop_box_px=None,
            ink_area_ratio=0.6,
            estimated_columns=2,
            table_score=0.6,
            needs_vlm=needs_vlm,
            escalation_reasons=reasons,
        )

    class _SpyVisionFullOnly:
        def recognize_image(self, _src: Any, *, page_index: int = 0, **_kw: Any) -> OCRResult:
            return OCRResult(
                text="vision",
                raw_text="vision",
                backend_used="apple-vision:stub",
                page_index=int(page_index),
                lines=clean_p.lines,
                analysis=_mk_pa(("formula_or_math",)),
            )

        def recognize_images(self, srcs: Sequence[Any], *, page_indices: Sequence[int] | None = None, **kw: Any) -> list[OCRResult]:
            idxs = list(range(len(srcs))) if page_indices is None else [int(i) for i in page_indices]
            return [self.recognize_image(s, page_index=i, **kw) for s, i in zip(srcs, idxs)]

    monkeypatch.setattr(pipeline_mod, "extract_native_pdf_text", lambda _p, page_indices=None: synth_pages)
    monkeypatch.setattr(pipeline_mod, "analyze_page_from_lines", _fake_analyze_allowlist)
    with AutoOCRPipeline(
        backend="auto",
        region_routing=True,
        deskew="off",
        normalize_faded_scans=False,
        vision_ocr=_SpyVisionFullOnly(),
        ovis_engine=_SpyImageOvis(),
    ) as pipe_allow:
        monkeypatch.setattr(
            pipe_allow,
            "_render_pdf_subset",
            lambda _p, *, dpi, page_indices=None, **_kw: (
                [Image.new("RGB", (1000, 1400), "white") for _ in (page_indices or [])],
                list(page_indices or []),
                1.0,
            ),
        )
        outs_allow = pipe_allow.ocr_pdf(pdf_path, dpi=100)

    assert [r.backend_used for r in outs_allow] == [exp for _p, _r, _nv, exp in cases]

    # 6. `region_routing=False` parity check: clean (`needs_vlm=False`) stays native; all `needs_vlm=True`
    #    pages escalate full-page to VLM with zero digital-splice or `single_column_clean` overrides.
    rr_false_cases: list[tuple[Any, Any, bool, str]] = [
        (clean_p, None, False, "native"),
        (clean_p, ("two_column_layout",), True, "ovis:stub"),
        (clean_p, ("formula_or_math",), True, "ovis:stub"),
        (table_p, ("financial_table",), True, "ovis:stub"),
    ]
    rr_false_pages = [dc_replace(bp, page_index=i, path_count=0) for i, (bp, _r, _nv, _e) in enumerate(rr_false_cases)]
    rr_idx = {"i": 0}

    def _fake_analyze_rr_false(lines: Any, _img: Any, w: int, h: int, *, native_text: bool = False) -> PageAnalysis:
        cur = rr_idx["i"]
        rr_idx["i"] += 1
        _bp, reasons, needs_vlm, _e = rr_false_cases[cur]
        return PageAnalysis(
            width=w,
            height=h,
            line_count=len(lines),
            char_count=400,
            digit_ratio=0.05,
            currency_hits=0,
            mean_confidence=1.0,
            low_conf_line_ratio=0.0,
            median_line_height=0.015,
            inferred_rotation_cw=0,
            ink_crop_box_px=None,
            ink_area_ratio=0.6,
            estimated_columns=2,
            table_score=0.6,
            needs_vlm=needs_vlm,
            escalation_reasons=reasons,
        )

    monkeypatch.setattr(pipeline_mod, "extract_native_pdf_text", lambda _p, page_indices=None: rr_false_pages)
    monkeypatch.setattr(pipeline_mod, "analyze_page_from_lines", _fake_analyze_rr_false)
    with AutoOCRPipeline(
        backend="auto",
        region_routing=False,
        deskew="off",
        normalize_faded_scans=False,
        vision_ocr=_SpyVisionFullOnly(),
        ovis_engine=_SpyImageOvis(),
    ) as pipe_rr_false:
        monkeypatch.setattr(
            pipe_rr_false,
            "_render_pdf_subset",
            lambda _p, *, dpi, page_indices=None, **_kw: (
                [Image.new("RGB", (1000, 1400), "white") for _ in (page_indices or [])],
                list(page_indices or []),
                1.0,
            ),
        )
        outs_rr_false = pipe_rr_false.ocr_pdf(pdf_path, dpi=100)

    assert [r.backend_used for r in outs_rr_false] == [e for _bp, _r, _nv, e in rr_false_cases]
