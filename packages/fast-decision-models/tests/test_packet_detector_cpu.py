"""Pure-CPU unit and adversarial stress tests for `fast_decision_models.packet_detector`."""

from __future__ import annotations

import builtins
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fast_decision_models.packet_detector import (
    DEFAULT_PACKET_DETECTOR_PROFILE,
    PacketDetectorProfile,
    clip_box,
    compute_embedding_adjacent_cosines,
    compute_lexical_adjacent_cosines,
    detect_packet_boundaries,
    extract_page_number,
    extract_pdf_pages_with_dividers,
    fit_packet_detector_profile,
    is_printed_heading_line,
    order_layout_units,
    pages_from_text_window,
    slice_pages_from_offsets,
)


def _pkg_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_packet_detector_zero_gpu_imports_cpu() -> None:
    """Importing `fast_decision_models.packet_detector` loads zero GPU, MLX, CoreML, or Torch modules."""
    src_dir = _pkg_root() / "src"
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(src_dir)!r}); "
        "import fast_decision_models.packet_detector as pd; "
        "banned = {'mlx', 'torch', 'coremltools', 'huggingface_hub', 'transformers'}; "
        "leaked = sorted(banned.intersection(sys.modules)); "
        "assert not leaked, f'Unexpected heavy imports: {leaked}'; "
        "assert pd.DEFAULT_PACKET_DETECTOR_PROFILE.decision_threshold == 3.0; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


def test_same_genre_multi_letter_packets_and_single_letter_negative_cpu() -> None:
    """Same-genre concatenated letters must be flagged; a single multi-page letter must not."""
    multi_letter_pages = [
        (
            "Midwest Health Coalition\nMay 1, 2024\n"
            "The Honorable Jane Doe\nWashington, DC 20515\n"
            "Dear Representative Doe:\nWe write in support of H.R. 100.\n"
            "Sincerely,\nAlice Smith"
        ),
        (
            "Pacific Care Alliance\nMay 3, 2024\n"
            "The Honorable John Roe\nWashington, DC 20515\n"
            "Dear Representative Roe:\nOur members urge passage of H.R. 100.\n"
            "Sincerely,\nBob Jones"
        ),
    ]
    res_multi = detect_packet_boundaries(multi_letter_pages)
    assert res_multi.is_packet is True
    assert any(c.kind == "multi_salutation" for c in res_multi.candidates)

    # Signature closing followed by new addressee letterhead without repeated salutation.
    sig_then_letter = [
        "Organization Alpha\nThe Honorable Jane Doe\nWashington, DC 20515\nThank you.\nSincerely,\nAlice Smith",
        "Organization Beta\nThe Honorable John Roe\nWashington, DC 20515\nWe urge support.",
    ]
    res_sig = detect_packet_boundaries(sig_then_letter)
    assert res_sig.is_packet is True

    # Negative control: single 3-page letter with running page header.
    single_letter_pages = [
        "Federal Agency Office\nMay 1, 2024\nThe Honorable Jane Doe\nDear Chair Doe:\nOpening paragraph.",
        "The Honorable Jane Doe - Page 2\nContinuing our reply with forty audited contract entries.",
        "The Honorable Jane Doe - Page 3\nIn conclusion, thank you.\nSincerely,\nSam Taylor",
    ]
    res_single = detect_packet_boundaries(single_letter_pages)
    assert res_single.is_packet is False


def test_bio_to_testimony_and_testimony_to_bio_transitions_cpu() -> None:
    """Both bio-then-testimony and testimony-then-bio transitions must be detected."""
    bio_first = [
        (
            "Biography\nDr. Elena Vance\n"
            "Dr. Vance currently serves as Chief Scientist at National Lab. "
            "She previously served as Deputy Director and earned a Ph.D. in Physics from State University."
        ),
        (
            "Chairman Miller, Ranking Member Davis, and members of the panel, "
            "thank you for inviting me to testify today. I am pleased to discuss grid resilience."
        ),
    ]
    res_b2t = detect_packet_boundaries(bio_first)
    assert res_b2t.is_packet is True
    assert any(c.kind == "bio_to_testimony" for c in res_b2t.candidates)

    test_first = [
        "Written Statement of Dr. Elena Vance\nThank you for the opportunity to appear today. I urge reform.",
        "Curriculum Vitae\nDr. Elena Vance graduated from State University and earned a Ph.D. in Physics.",
    ]
    res_t2b = detect_packet_boundaries(test_first)
    assert res_t2b.is_packet is True
    assert any(c.kind == "testimony_to_bio" for c in res_t2b.candidates)


def test_multi_heading_single_transcript_no_false_alarm_cpu() -> None:
    """A single multi-heading hearing transcript with inserted letters/statements must not false-alarm."""
    transcript_pages = [
        (
            "HEARING BEFORE THE SUBPANEL ON ENERGY\nU.S. GOVERNMENT PUBLISHING OFFICE\n"
            "The CHAIRMAN. The meeting will come to order.\nMr. SMITH. Thank you, Mr. Chairman."
        ),
        (
            "The CHAIRMAN. Without objection, the prepared statement of Dr. Vance is inserted.\n"
            "Statement of Dr. Elena Vance\nThank you for inviting me to testify.\n"
            "Dear Chairman Smith: We support this measure.\nExhibit A\nMr. JONES. I yield back."
        ),
        (
            "The CHAIRMAN. Senator Lee is recognized.\n"
            "Senator LEE. What GAO Found on page 1 of our record is clear.\n"
            "The CHAIRMAN. The hearing is adjourned."
        ),
    ]
    res = detect_packet_boundaries(transcript_pages)
    assert res.is_packet is False
    assert res.cohesive_guard == "transcript"


def test_inline_reference_vs_printed_heading_and_page_resets_cpu() -> None:
    """Inline citations and table number columns must not trigger false packet boundaries."""
    inline_only = [
        "Testimony of Jordan Blake\nChairman Adams, Ranking Member Clark, thank you for inviting me to testify today.",
        "In Detroit (see Exhibit C), municipal bonds faced restructuring. We will resume negotiations shortly.",
    ]
    assert detect_packet_boundaries(inline_only).is_packet is False

    assert is_printed_heading_line("Exhibit A", "Concluding paragraph.") is True
    assert is_printed_heading_line("see Exhibit C", "") is False
    assert is_printed_heading_line("Exhibit B", "attached as") is False

    # Page reset after established ascending body pages (skipping table numeric run).
    table_then_body = [
        "Annual Agency Report\nPage 1",
        "Page 2\nData Overview",
        "Page 3\nTable 1\n10\n5\n1",
        "Page 4\nSummary",
    ]
    assert detect_packet_boundaries(table_then_body).is_packet is False

    true_reset = [
        "Report Part One\n- 1 -",
        "Body text\n- 2 -",
        "More text\n- 3 -",
        "Analytics Dashboard\nPage 1\nChart 1",
    ]
    res_reset = detect_packet_boundaries(true_reset)
    assert res_reset.is_packet is True
    assert any(c.kind == "page_reset" for c in res_reset.candidates)
    assert extract_page_number("Header\nPage 1 of 4") == (1, "explicit")


def test_two_column_reading_order_and_pdf_divider_fallback_cpu(monkeypatch) -> None:
    """Two-column ordering sorts left column before right column inside spanning bands; PDF extractor falls back cleanly."""
    assert clip_box([0.1, 0.2, 0.1, 0.5]) is None
    assert clip_box([-0.2, 0.1, 1.3, 0.8]) == [0.0, 0.1, 1.0, 0.8]

    units = [
        {"id": "r1", "text": "right bottom", "bbox": [0.55, 0.70, 0.95, 0.80]},
        {"id": "l1", "text": "left top", "bbox": [0.05, 0.20, 0.45, 0.30]},
        {"id": "l2", "text": "left mid", "bbox": [0.05, 0.35, 0.45, 0.45]},
        {"id": "l3", "text": "left bot", "bbox": [0.05, 0.50, 0.45, 0.60]},
        {"id": "r2", "text": "right top", "bbox": [0.55, 0.20, 0.95, 0.30]},
        {"id": "r3", "text": "right mid", "bbox": [0.55, 0.40, 0.95, 0.50]},
        {"id": "hdr", "text": "Spanning Banner", "bbox": [0.05, 0.05, 0.95, 0.12]},
    ]
    ordered_ids = [u["id"] for u in order_layout_units(units)]
    assert ordered_ids == ["hdr", "l1", "l2", "l3", "r2", "r3", "r1"]

    # Simulate missing PyMuPDF (`fitz`) gracefully returning None.
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "fitz":
            raise ImportError("no fitz")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert extract_pdf_pages_with_dividers(b"%PDF-1.4") is None


def test_embedding_int8_fp32_drop_boost_and_window_slicing_cpu() -> None:
    """Verify INT8/FP32 adjacent cosine drop corroboration, page slicing, and deterministic fit."""
    # UTF-8 offset slicing + window splitting
    body = "Page one text\nPage two text"
    enc = body.encode("utf-8")
    split_at = len(b"Page one text\n")
    pages = slice_pages_from_offsets(body, [0, split_at])
    assert pages == ["Page one text\n", "Page two text"]
    assert len(pages_from_text_window("Part 1\n\n[... page 8 tail ...]\n\nPart 2")) == 2

    # Borderline Exhibit top heading alone scores 1.5 (< 3.0); INT8 embedding drop promotes to 3.0.
    borderline_pages = [
        "Written Statement of Jordan Blake\nChairman Adams, thank you for inviting me to testify today.\n" * 6,
        "EXHIBIT 1\nQuarterly Financial Summary Table\nRevenue 100 200 300\n" * 6,
    ]
    res_no_emb = detect_packet_boundaries(
        borderline_pages,
        profile=PacketDetectorProfile(decision_threshold=3.0, emb_drop_boost_threshold=0.07, lex_sim_boost_threshold=0.0),
    )
    assert res_no_emb.is_packet is False

    # Construct 3 INT8 512d vectors where transition 1->2 has a sharp orthogonal drop.
    v0 = np.zeros(512, dtype=np.int8)
    v0[:256] = 100
    v1 = v0.copy()
    v2 = np.zeros(512, dtype=np.int8)
    v2[256:] = 100
    chunk_rows = [
        {"page": 1, "char_start": 0, "vector": v0},
        {"page": 1, "char_start": 100, "vector": v1},
        {"page": 2, "char_start": 200, "vector": v2},
    ]
    pairs, min_cos, max_drop = compute_embedding_adjacent_cosines(chunk_rows)
    assert len(pairs) == 2
    assert min_cos == pytest.approx(0.0, abs=1e-5)
    assert max_drop == pytest.approx(0.5, abs=1e-5)

    res_with_emb = detect_packet_boundaries(
        borderline_pages,
        chunk_rows=chunk_rows,
        profile=DEFAULT_PACKET_DETECTOR_PROFILE,
    )
    assert res_with_emb.is_packet is True
    assert res_with_emb.score >= 3.0

    # Lexical cosine sanity + deterministic profile fitting
    lex = compute_lexical_adjacent_cosines(["alpha beta gamma", "alpha beta delta"])
    assert len(lex) == 1 and 0.6 < lex[0] < 0.7

    fitted = fit_packet_detector_profile(
        {"p1": borderline_pages, "n1": ["Single page text."]},
        {"p1": True, "n1": False},
        chunks_by_key={"p1": chunk_rows},
    )
    assert isinstance(fitted, PacketDetectorProfile)
    assert detect_packet_boundaries(borderline_pages, chunk_rows=chunk_rows, profile=fitted) == detect_packet_boundaries(
        borderline_pages, chunk_rows=chunk_rows, profile=fitted
    )


def test_disclosure_forms_and_cohesive_reports_cpu() -> None:
    """Test bidirectional disclosure forms, intra-window fallback, and cohesive report/APQ guards."""
    t_then_ttf = [
        "Written Statement of Witness Name\nThank you for inviting me to testify today.\n" * 4,
        "Truth in Testimony Disclosure Form\nClause 2(g)(5) of Rule XI requires disclosure of federal grants.",
    ]
    assert detect_packet_boundaries(t_then_ttf).is_packet is True

    ttf_then_t = [
        "Truth in Testimony Disclosure Form\nClause 2(g)(5) of Rule XI\nNo federal grants.",
        "Written Statement of Witness Name\nChairman Miller, Ranking Member Davis, thank you for inviting me to testify today.",
    ]
    assert detect_packet_boundaries(ttf_then_t).is_packet is True

    # Single-page window fallback where disclosure form sits after testimony prose
    single_win = [
        ("Written Statement of Jordan Blake\nThank you for inviting me to appear today. " * 20)
        + "\nTruth in Testimony Disclosure Form\nClause 2(g)(5) of Rule XI disclosure form."
    ]
    assert detect_packet_boundaries(single_win).is_packet is True

    # Negative control: standalone disclosure form with title at the bottom of page 1
    standalone_ttf = [
        "1. Name: Witness A\n2. Have you received any federal grants or contracts relevant to the subject matter?\n"
        + ("Detail line.\n" * 30)
        + "\nTruth in Testimony Disclosure Form\nClause 2(g)(5) of Rule XI",
    ]
    assert detect_packet_boundaries(standalone_ttf).is_packet is False

    # Negative control: cohesive numbered report
    cohesive_report = [
        "115TH SESSION\nR E P O R T\n[To accompany H.R. 10]\nMr. Smith submitted the following\nR E P O R T",
        "Page 1\nSection-by-Section Summary",
        "Page 1\nMinority Views",
    ]
    rep_res = detect_packet_boundaries(cohesive_report)
    assert rep_res.is_packet is False
    assert rep_res.cohesive_guard == "numbered_report"


def test_mocked_pymupdf_dividers_and_two_column_pdf_cpu(monkeypatch) -> None:
    """Verify horizontal vector divider extraction and rotation-aware reading order with mocked fitz."""

    class _FakePoint:
        def __init__(self, x: float, y: float) -> None:
            self.x = float(x)
            self.y = float(y)

        def __mul__(self, _mat):
            return self

    class _FakeRect:
        def __init__(self, seq) -> None:
            self.x0, self.y0, self.x1, self.y1 = (float(v) for v in seq)

        def __mul__(self, _mat):
            return self

    class _FakePage:
        rect = SimpleNamespace(width=100.0, height=100.0)
        rotation_matrix = 1

        def get_text(self, mode: str, flags: int = 0, sort: bool = False):
            return {
                "blocks": [
                    {
                        "lines": [
                            {"bbox": [55, 20, 95, 30], "spans": [{"text": "Right top"}]},
                            {"bbox": [5, 20, 45, 30], "spans": [{"text": "Left top"}]},
                            {"bbox": [5, 35, 45, 45], "spans": [{"text": "Left mid"}]},
                            {"bbox": [5, 50, 45, 60], "spans": [{"text": "Left bot"}]},
                            {"bbox": [55, 40, 95, 50], "spans": [{"text": "Right mid"}]},
                            {"bbox": [55, 60, 95, 70], "spans": [{"text": "Right bot"}]},
                        ]
                    }
                ]
            }

        def get_drawings(self):
            return [
                {"rect": [5, 15, 95, 15.5]},  # wide horizontal divider
                {"rect": [5, 10, 6, 90]},     # vertical line -> ignored
            ]

    class _FakePdf:
        def __enter__(self):
            return [_FakePage()]

        def __exit__(self, *args):
            return False

    fake_fitz = SimpleNamespace(
        TEXTFLAGS_TEXT=0,
        Rect=_FakeRect,
        Point=_FakePoint,
        open=lambda **kw: _FakePdf(),
    )
    monkeypatch.setitem(sys.modules, "fitz", fake_fitz)
    pages = extract_pdf_pages_with_dividers(b"%PDF-1.4")
    assert pages is not None and len(pages) == 1
    assert len(pages[0]["horizontal_dividers"]) == 1
    assert pages[0]["horizontal_dividers"][0]["y"] == pytest.approx(0.1525)
    assert [u["text"] for u in pages[0]["units"]] == [
        "Left top",
        "Left mid",
        "Left bot",
        "Right top",
        "Right mid",
        "Right bot",
    ]
