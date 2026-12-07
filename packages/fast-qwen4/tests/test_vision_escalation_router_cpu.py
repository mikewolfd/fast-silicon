"""CPU unit tests for `fs-iz0d` OCR escalation router (`min_window_margin` + opt-in `word_disagree`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from PIL import Image
import pytest

from fast_qwen4.engine import GenerationItem
from fast_qwen4.vision import (
    DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD,
    compute_ocr_word_disagreement,
    escalate_flagged_ocr_pages,
    should_escalate_ocr_result,
)


@dataclass
class _StubLine:
    text: str


@dataclass
class _StubOCRRes:
    text: str
    raw_text: str
    backend_used: str = "ovis:x4v"
    finish_reason: str = "stop"
    lines: tuple[_StubLine, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


def test_min_window_margin_catches_localized_confident_errors_with_zero_clean_fp_cpu() -> None:
    """Promoted `0.00 ms` `min_window_margin < 2.5` catches localized blurry-patch errors missed by page averages."""
    assert DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD == pytest.approx(2.5)

    # Disjoint N=68 real values: localized blurry prescription & customs packing missed by lcf>0.08 / mean_margin<7.0
    r_rx = _StubOCRRes(
        "rx text",
        "rx text",
        metadata={"logprob_confidence": {"n_tokens": 1399, "low_conf_frac": 0.0600, "mean_margin": 8.99, "min_window_margin": 2.10}},
    )
    r_customs = _StubOCRRes(
        "customs text",
        "customs text",
        metadata={"logprob_confidence": {"n_tokens": 3488, "low_conf_frac": 0.0195, "mean_margin": 10.37, "min_window_margin": 0.98}},
    )
    # Tightest clean pages across N=40 & N=68 (2.74, 2.79) + clean photocopy with garbled AppleVision lines
    r_clean_tight = _StubOCRRes(
        "Clean readable output with twelve standard English words for verification test",
        "Clean readable output",
        lines=(_StubLine("VEVUUE EaYBAS Conpery runAs Cstos Capornion Tha Resura Corapany nama ragtatrntian aumbe"),),
        metadata={"logprob_confidence": {"n_tokens": 2316, "low_conf_frac": 0.0052, "mean_margin": 11.41, "min_window_margin": 2.74}},
    )

    flag_rx, reason_rx = should_escalate_ocr_result(r_rx)
    assert flag_rx is True
    assert reason_rx == "min_window_margin=2.10<2.50"

    flag_cu, reason_cu = should_escalate_ocr_result(r_customs)
    assert flag_cu is True
    assert reason_cu == "min_window_margin=0.98<2.50"

    # Weak-Judge Paradox guard: garbled AppleVision on clean Ovis photocopy MUST NOT trigger by default
    flag_cln, reason_cln = should_escalate_ocr_result(r_clean_tight)
    assert flag_cln is False
    assert reason_cln == "below_threshold"

    # Explicit disable of min_window_margin_threshold restores legacy page-average behavior
    assert should_escalate_ocr_result(r_customs, min_window_margin_threshold=None) == (False, "below_threshold")


def test_backward_compat_missing_min_window_margin_empty_and_nan_guards_cpu() -> None:
    """Missing `min_window_margin`, empty `n_tokens==0`, and `NaN` values fail closed safely."""
    # Legacy dict without min_window_margin or n_tokens
    r_legacy_clean = _StubOCRRes("ok", "ok", metadata={"logprob_confidence": {"low_conf_frac": 0.02, "mean_margin": 9.5}})
    r_legacy_bad = _StubOCRRes("bad", "bad", metadata={"logprob_confidence": {"low_conf_frac": 0.12, "mean_margin": 8.0}})
    assert should_escalate_ocr_result(r_legacy_clean)[0] is False
    assert should_escalate_ocr_result(r_legacy_bad)[0] is True

    # Empty confidence telemetry (summarize_logprob_confidence([]) sets min_window_margin=0.0!)
    r_empty = _StubOCRRes(
        "",
        "",
        metadata={"logprob_confidence": {"n_tokens": 0, "low_conf_frac": 0.0, "mean_margin": 0.0, "min_window_margin": 0.0}},
    )
    assert should_escalate_ocr_result(r_empty) == (False, "empty_confidence_metadata")

    # Non-finite values must not trigger or raise
    r_nan = _StubOCRRes(
        "ok",
        "ok",
        metadata={
            "logprob_confidence": {
                "n_tokens": 50,
                "low_conf_frac": float("nan"),
                "mean_margin": float("nan"),
                "min_window_margin": float("nan"),
            }
        },
    )
    assert should_escalate_ocr_result(r_nan) == (False, "below_threshold")

    # Missing metadata entirely
    assert should_escalate_ocr_result(_StubOCRRes("x", "x", metadata={})) == (False, "no_confidence_metadata")


def test_opt_in_word_disagree_and_escalate_flagged_ocr_pages_handoff_cpu() -> None:
    """Opt-in `word_disagree_threshold` supports `vision_texts` & `lines`, respects sparse guard, and preserves handoff order."""
    av_good = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    ov_agree = "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu."
    ov_halluc = "completely unrelated fabricated text with zero overlapping tokens whatsoever here"

    assert compute_ocr_word_disagreement(av_good, ov_agree) == pytest.approx(0.0)
    assert compute_ocr_word_disagreement(av_good, ov_halluc) == pytest.approx(1.0)
    # Sparse AppleVision (< min_vision_words) returns None so blank/formula pages never falsely trigger
    assert compute_ocr_word_disagreement("only three words", ov_halluc, min_vision_words=10) is None
    assert compute_ocr_word_disagreement(None, ov_halluc) is None

    r_clean = _StubOCRRes(
        ov_agree,
        ov_agree,
        metadata={"logprob_confidence": {"n_tokens": 120, "low_conf_frac": 0.0, "mean_margin": 11.0, "min_window_margin": 8.0}},
    )
    r_halluc = _StubOCRRes(
        ov_halluc,
        ov_halluc,
        lines=(_StubLine(av_good),),
        metadata={"logprob_confidence": {"n_tokens": 120, "low_conf_frac": 0.0, "mean_margin": 11.0, "min_window_margin": 8.0}},
    )
    r_blur = _StubOCRRes(
        ov_agree,
        ov_agree,
        metadata={"logprob_confidence": {"n_tokens": 500, "low_conf_frac": 0.02, "mean_margin": 10.5, "min_window_margin": 1.4}},
    )

    # Default (word_disagree_threshold=None): r_halluc is NOT flagged, r_blur IS flagged via min_window_margin
    assert should_escalate_ocr_result(r_halluc)[0] is False
    assert should_escalate_ocr_result(r_blur)[0] is True

    # Opt-in word_disagree_threshold=0.55 flags r_halluc via lines fallback AND explicit vision_text
    flag_lines, reason_lines = should_escalate_ocr_result(r_halluc, word_disagree_threshold=0.55)
    assert flag_lines is True and reason_lines.startswith("word_disagree=1.0000>0.55")
    flag_vt, reason_vt = should_escalate_ocr_result(
        _StubOCRRes(ov_halluc, ov_halluc, metadata=r_halluc.metadata),
        vision_text=av_good,
        word_disagree_threshold=0.55,
    )
    assert flag_vt is True and reason_vt.startswith("word_disagree=1.0000>0.55")

    imgs = [Image.new("RGB", (32, 32), "white") for _ in range(3)]
    with pytest.raises(ValueError, match="vision_texts"):
        escalate_flagged_ocr_pages([r_clean, r_blur], imgs[:2], vision_texts=[av_good])

    events: list[str] = []

    class _FakeQ4:
        model_name = "Qwen4-35B-A3B-test"
        last_mtp_stats = None

        def __init__(self, _model_dir: Any, *, load_vision: bool = False, **_kw: Any) -> None:
            assert load_vision is True
            events.append("load_qwen4")

        def __enter__(self) -> "_FakeQ4":
            return self

        def __exit__(self, *_a: Any) -> None:
            events.append("close_qwen4")

        def ocr_image(self, _img: Any, **_kw: Any) -> GenerationItem:
            events.append("ocr_page")
            return GenerationItem("FIXED", [1], "stop", None, prompt_tokens=32, completion_tokens=1)

    # Default escalate_flagged_ocr_pages (vision_texts omitted): escalates only r_blur (idx=2)
    merged_def, sum_def = escalate_flagged_ocr_pages(
        [r_clean, r_halluc, r_blur],
        imgs,
        release_ovis_fn=lambda: events.append("release_ovis"),
        engine_factory=_FakeQ4,
    )
    assert events == ["release_ovis", "load_qwen4", "ocr_page", "close_qwen4"]
    assert sum_def["escalated_indices"] == [2]
    assert sum_def["reasons"][2] == "min_window_margin=1.40<2.50"
    assert merged_def[0].text == ov_agree
    assert merged_def[1].text == ov_halluc
    assert merged_def[2].text == "FIXED"

    # Opt-in word_disagree_threshold=0.55 with explicit vision_texts escalates both idx=1 and idx=2
    events.clear()
    merged_opt, sum_opt = escalate_flagged_ocr_pages(
        [r_clean, r_halluc, r_blur],
        imgs,
        vision_texts=[av_good, av_good, av_good],
        word_disagree_threshold=0.55,
        release_ovis_fn=lambda: events.append("release_ovis"),
        engine_factory=_FakeQ4,
    )
    assert events == ["release_ovis", "load_qwen4", "ocr_page", "ocr_page", "close_qwen4"]
    assert sum_opt["escalated_indices"] == [1, 2]
    assert merged_opt[0].text == ov_agree
    assert merged_opt[1].text == "FIXED"
    assert merged_opt[2].text == "FIXED"
