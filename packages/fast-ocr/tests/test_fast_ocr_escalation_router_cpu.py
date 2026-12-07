"""CPU unit tests for `fs-iz0d` PDF confidence escalation upgrade in `AutoOCRPipeline`."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Sequence

from PIL import Image
import pytest

from fast_ocr.pipeline import (
    DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN,
    AutoOCRPipeline,
)
from fast_ocr.types import OCRBox, OCRLine, OCRResult, OCRTimings, summarize_logprob_confidence


def _make_ovis_result(
    page_index: int,
    text: str,
    *,
    logprobs: Sequence[float],
    margins: Sequence[float] | None = None,
    lines: Sequence[OCRLine] = (),
    backend_used: str = "ovis:stub",
) -> OCRResult:
    return OCRResult(
        text=text,
        raw_text=text,
        backend_used=backend_used,
        page_index=int(page_index),
        lines=tuple(lines),
        timings=OCRTimings(decode_ms=4.0, total_ms=8.0, generated_tokens=len(logprobs)),
        metadata={
            "logprob_confidence": summarize_logprob_confidence(logprobs, margins=margins).to_dict(),
        },
    )


def test_pipeline_confidence_escalate_defaults_and_localized_min_window_margin_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`min_window_margin < 2.5` catches localized blurry pages while keeping clean/garbled-AV pages untouched."""
    sig = inspect.signature(AutoOCRPipeline.__init__).parameters
    assert sig["confidence_escalate_dpi"].default is None
    assert sig["confidence_escalate_min_window_margin"].default == pytest.approx(
        DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN
    )
    assert sig["confidence_escalate_word_disagree"].default is None

    # Page 0: localized blurry patch -> high mean_logprob (-0.025 > -0.15) but min_window_margin = 1.2 < 2.5
    p0_lps = [-0.01] * 48 + [-0.07] * 16
    p0_margins = [11.0] * 48 + [1.2] * 16
    r0 = _make_ovis_result(0, "Localized blurry page", logprobs=p0_lps, margins=p0_margins)

    # Page 1: clean photocopy where AppleVision garbled lines (Weak-Judge Paradox) -> MUST NOT escalate by default
    garbled_line = OCRLine(
        "VEVUUE EaYBAS Conpery runAs Cstos Capornion Tha Resura Corapany nama ragtatrntian aumbe",
        0.78,
        OCRBox(0.0, 0.0, 1.0, 0.1),
    )
    r1 = _make_ovis_result(
        1,
        "HM Revenue Customs Company Tax Return Meridian Analytics Limited Version Three",
        logprobs=[-0.01] * 64,
        margins=[10.5] * 48 + [4.5] * 16,
        lines=(garbled_line,),
    )

    # Page 2: clean page with no margins (min_window_margin=None) -> backward compatible, no escalation
    r2 = _make_ovis_result(2, "Clean no-margin page", logprobs=[-0.03] * 32, margins=None)

    # Page 3: native PDF page -> NEVER escalated
    r3 = _make_ovis_result(3, "Native text", logprobs=[-0.5] * 32, margins=[0.5] * 32, backend_used="native")

    render_calls: list[tuple[int, list[int]]] = []

    def _fake_render(_pdf: Any, *, dpi: int, page_indices: Any = None, **_kw: Any):
        idxs = [int(i) for i in (page_indices or [])]
        render_calls.append((int(dpi), idxs))
        return [Image.new("RGB", (64, 64), "white") for _ in idxs], idxs, 1.5

    class _FakeRetryOvis:
        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            return [
                _make_ovis_result(
                    int(idx),
                    f"RETRIED_P{idx}",
                    logprobs=[-0.005] * 32,
                    margins=[11.5] * 32,
                )
                for idx in kw["page_indices"]
            ]

    pipe = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        confidence_escalate_threshold=-0.15,
        ovis_engine=_FakeRetryOvis(),
    )
    monkeypatch.setattr(pipe, "_render_pdf_subset", _fake_render)

    outs = pipe._maybe_escalate_low_confidence_pdf_pages(
        tmp_path / "dummy.pdf",
        [r0, r1, r2, r3],
        base_dpi=180,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )

    assert render_calls == [(300, [0])]
    assert outs[0].text == "RETRIED_P0"
    esc_meta = outs[0].metadata["confidence_escalation"]
    assert esc_meta["triggered"] is True
    assert esc_meta["reason"] == "min_window_margin=1.20<2.50"
    assert esc_meta["prior_min_window_margin"] == pytest.approx(1.2, abs=1e-4)
    assert esc_meta["threshold_min_window_margin"] == pytest.approx(2.5)
    assert outs[1].text.startswith("HM Revenue") and "confidence_escalation" not in outs[1].metadata
    assert outs[2].text == "Clean no-margin page" and "confidence_escalation" not in outs[2].metadata
    assert outs[3].text == "Native text" and "confidence_escalation" not in outs[3].metadata


def test_pipeline_opt_in_word_disagree_and_disable_min_window_margin_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in `confidence_escalate_word_disagree` triggers via `lines` or `vision_texts` while guarding sparse AV."""
    av_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    ov_halluc = "completely unrelated fabricated text without matching tokens anywhere in output"

    # Page 0: high Ovis confidence, high AV disagreement via r.lines
    r0 = _make_ovis_result(
        0,
        ov_halluc,
        logprobs=[-0.01] * 32,
        margins=[10.0] * 32,
        lines=(OCRLine(av_text, 0.98, OCRBox(0.0, 0.0, 1.0, 0.1)),),
    )
    # Page 1: sparse AV (<10 words) -> MUST NOT trigger even when word_disagree is opted in
    r1 = _make_ovis_result(
        1,
        ov_halluc,
        logprobs=[-0.01] * 32,
        margins=[10.0] * 32,
        lines=(OCRLine("short label", 0.98, OCRBox(0.0, 0.0, 1.0, 0.1)),),
    )
    # Page 2: localized low min_window_margin when min_window_margin gate is explicitly disabled
    r2 = _make_ovis_result(
        2,
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu",
        logprobs=[-0.02] * 32,
        margins=[10.0] * 16 + [1.1] * 16,
    )

    render_calls: list[list[int]] = []

    def _fake_render(_pdf: Any, *, dpi: int, page_indices: Any = None, **_kw: Any):
        idxs = [int(i) for i in (page_indices or [])]
        render_calls.append(idxs)
        return [Image.new("RGB", (64, 64), "white") for _ in idxs], idxs, 1.0

    class _FakeRetryOvis:
        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            return [
                _make_ovis_result(int(idx), f"FIXED_{idx}", logprobs=[-0.01] * 16, margins=[11.0] * 16)
                for idx in kw["page_indices"]
            ]

    pipe = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        confidence_escalate_threshold=-0.15,
        confidence_escalate_min_window_margin=None,
        confidence_escalate_word_disagree=0.55,
        ovis_engine=_FakeRetryOvis(),
    )
    monkeypatch.setattr(pipe, "_render_pdf_subset", _fake_render)

    outs = pipe._maybe_escalate_low_confidence_pdf_pages(
        tmp_path / "dummy.pdf",
        [r0, r1, r2],
        base_dpi=180,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )

    assert render_calls == [[0]]
    assert outs[0].text == "FIXED_0"
    assert outs[0].metadata["confidence_escalation"]["reason"].startswith("word_disagree=1.0000>0.55")
    assert outs[0].metadata["confidence_escalation"]["prior_word_disagree"] == pytest.approx(1.0)
    assert outs[1].text == ov_halluc and "confidence_escalation" not in outs[1].metadata
    assert outs[2].text.startswith("alpha beta") and "confidence_escalation" not in outs[2].metadata
