"""CPU tests for OCR-21 (span tables + hybrid mode), OCR-22 (banner table join), and OCR-23 (bbox figures + edge furniture)."""

from __future__ import annotations

from fast_ocr import (
    FastOCR,
    canonicalize_markdown,
    extract_and_strip_bbox_img_tags,
    parse_tables_from_text,
    strip_running_headers_footers,
    validate_markdown,
)
from fast_ocr.types import OCRBox, OCRLine


def test_ocr21_td_multi_row_colspan_propagation_and_html_hybrid_modes() -> None:
    """Native Ovis <td> colspan/rowspan tables propagate multi-row headers in GFM and stay lossless in html/hybrid."""
    spanned_html = (
        "<table>"
        '<tr><td rowspan="2"></td><td rowspan="2">Founder females</td><td colspan="2">Field-born females</td></tr>'
        "<tr><td>Reprod</td><td>Nonreprod</td></tr>"
        "<tr><td>50% Kernel home range</td><td>48.96 ± 2.84</td><td>43.69 ± 5.80</td><td>36.45 ± 3.87</td></tr>"
        "<tr><td>Proportion exclusive area</td><td>0.70 ± 0.03</td><td>0.46 ± 0.08</td><td>0.37 ± 0.07</td></tr>"
        "</table>"
    )
    rect_html = (
        "<table>"
        "<tr><th>Item</th><th>Qty</th><th>Amount</th></tr>"
        "<tr><td>Alpha</td><td>2</td><td>$10.00</td></tr>"
        "</table>"
    )
    doc = f"Summary text\n\n{spanned_html}\n\nBetween\n\n{rect_html}"

    # 1. GFM propagates <td> colspan across subcolumns so Nonreprod stays under Field-born females.
    gfm_out = canonicalize_markdown(doc, table_mode="gfm")
    assert "|  | Founder females | Field-born females | Field-born females |" in gfm_out
    assert "|  |  | Reprod | Nonreprod |" in gfm_out
    assert validate_markdown(gfm_out, allow_html_tables=False).valid is True

    # 2. Lossless HTML preserves rowspan and colspan attributes.
    html_out = canonicalize_markdown(doc, table_mode="html")
    assert 'rowspan="2"' in html_out
    assert 'colspan="2"' in html_out
    val_html = validate_markdown(html_out, allow_html_tables=True)
    assert val_html.valid is True and val_html.html_table_count == 2

    # 3. Hybrid keeps rectangular tables as GFM and spanned tables as lossless HTML.
    hybrid_out = canonicalize_markdown(doc, table_mode="hybrid")
    assert 'colspan="2"' in hybrid_out
    assert 'rowspan="2"' in hybrid_out
    assert "| Item | Qty | Amount |" in hybrid_out
    val_hyb = validate_markdown(hybrid_out, allow_html_tables=True)
    assert val_hyb.valid is True
    assert val_hyb.html_table_count == 1
    assert val_hyb.gfm_table_count == 1
    assert len(parse_tables_from_text(hybrid_out)) == 2

    # 4. Existing <th> "Metrics / Q1" contract remains intact in GFM and lossless in html/hybrid.
    th_spanned = (
        "<table>"
        "<tr><th colspan='2'>Metrics</th><th rowspan='2'>Notes</th></tr>"
        "<tr><th>Q1</th><th>Q2</th></tr>"
        "<tr><td>$10.00</td><td>$20.00</td><td>OK</td></tr>"
        "</table>"
    )
    assert "| Metrics / Q1 | Metrics / Q2 | Notes |" in canonicalize_markdown(th_spanned, table_mode="gfm")
    th_hyb = canonicalize_markdown(th_spanned, table_mode="hybrid")
    assert 'colspan="2"' in th_hyb and 'rowspan="2"' in th_hyb
    assert "<thead>" in th_hyb
    assert validate_markdown(th_hyb, allow_html_tables=True).valid is True

    # 5. FastOCR accepts table_mode="hybrid".
    pipe = FastOCR(backend="apple-vision", table_mode="hybrid")
    assert pipe.table_mode == "hybrid"


def test_i1hm_hybrid_is_the_default_table_mode() -> None:
    """fs-i1hm: every entry point that lets the caller omit table_mode renders hybrid, and strict keeps GFM."""
    import inspect

    from fast_ocr import DEFAULT_TABLE_MODE, FastOvisOCREngine
    from fast_ocr.cli import build_parser
    from fast_ocr.ovis_engine import DEFAULT_GFM_STRICT_PROMPT, DEFAULT_OVIS_PROMPT, _default_instruction
    from fast_ocr.types import OCRResult

    assert DEFAULT_TABLE_MODE == "hybrid"
    assert FastOCR(backend="apple-vision").table_mode == "hybrid"
    assert inspect.signature(FastOvisOCREngine).parameters["table_mode"].default == "hybrid"
    assert OCRResult(text="", raw_text="", backend_used="ovis").table_mode == "hybrid"
    assert build_parser().parse_args(["run", "page.png"]).table_mode == "hybrid"
    assert build_parser().parse_args(["run", "page.png", "--table-mode", "gfm"]).table_mode == "gfm"

    # The fs-i1hm budget page header shape (BUDGET-2027-PER-4-6 p36): the spanned "Total" banner over the year
    # columns survives only as HTML; a plain grid on the same page still renders as GFM.
    years = "".join(f"<th>{y}</th>" for y in range(2025, 2036))
    spanned = (
        '<table><tr><th colspan="2"></th><th colspan="11">Total</th></tr>'
        f"<tr><th></th><th></th>{years}</tr>"
        "<tr><td>19</td><td>Qualified energy conservation bonds</td>" + "<td>30</td>" * 11 + "</tr></table>"
    )
    plain = "<table><tr><th>Item</th><th>Amount</th></tr><tr><td>Bonds</td><td>300</td></tr></table>"
    out = canonicalize_markdown(f"{spanned}\n\n{plain}")
    assert 'colspan="11">Total</th>' in out
    assert "| Item | Amount |" in out
    val = validate_markdown(out, allow_html_tables=True)
    assert val.valid and val.html_table_count == 1 and val.gfm_table_count == 1

    # strict_markdown_grammar is a GFM column lock: it keeps the GFM prompt unless html is asked for explicitly.
    assert _default_instruction(True, "hybrid") == DEFAULT_GFM_STRICT_PROMPT
    assert _default_instruction(True, "gfm") == DEFAULT_GFM_STRICT_PROMPT
    assert _default_instruction(True, "html") == DEFAULT_OVIS_PROMPT
    assert _default_instruction(False, "hybrid") == DEFAULT_OVIS_PROMPT


def test_ocr22_banner_split_table_rejoin_and_negative_controls() -> None:
    """Consecutive same-column tables split by a 1-line banner re-join while distinct tables stay split."""
    split_html = (
        "<table>"
        "<tr><td>RESIDENTIAL</td><td>WORK ORDER CODES</td><td>MINIMUM FEE $50</td></tr>"
        "<tr><td>CODE</td><td>DESCRIPTION</td><td></td></tr>"
        "<tr><td>EBTR</td><td>Battery Storage</td><td>$50</td></tr>"
        "</table>\n\n"
        "SERVICE NOT INCLUDED OVER 400 AMPS FOR NEW DWELLING\n\n"
        "<table>"
        "<tr><td>NEWB</td><td>New residential building 500 sq. ft.</td><td>$100</td></tr>"
        "<tr><td>NEWC</td><td>Agricultural Building</td><td>$150</td></tr>"
        "</table>\n\n"
        "<table>"
        "<tr><td>COMMERCIAL</td><td>WORK ORDER CODES</td><td>MINIMUM FEE $50</td></tr>"
        "<tr><td>CODE</td><td>DESCRIPTION</td><td></td></tr>"
        "<tr><td>COMB</td><td>Commercial addition</td><td>$150</td></tr>"
        "</table>"
    )
    merged_gfm = canonicalize_markdown(split_html, table_mode="gfm")
    val_gfm = validate_markdown(merged_gfm, allow_html_tables=False)
    assert val_gfm.valid is True
    # Residential + NEWB/NEWC banner continuation merged (1 table), Commercial stayed separate -> 2 tables total.
    assert val_gfm.gfm_table_count == 2
    assert "| SERVICE NOT INCLUDED OVER 400 AMPS FOR NEW DWELLING |  |  |" in merged_gfm
    assert "| NEWB | New residential building 500 sq. ft. | $100 |" in merged_gfm

    # Also test GFM-to-GFM banner merge + multi-banner chain.
    split_gfm = (
        "| CODE | DESC | FEE |\n"
        "| --- | --- | ---: |\n"
        "| A1 | Item one | $10 |\n\n"
        "PHASE TWO ITEMS\n\n"
        "| B1 | Item two | $20 |\n"
        "| --- | --- | ---: |\n"
        "| B2 | Item two b | $25 |\n\n"
        "PHASE THREE ITEMS\n\n"
        "| C1 | Item three | $30 |\n"
        "| --- | --- | ---: |"
    )
    chained = canonicalize_markdown(split_gfm, table_mode="gfm")
    val_chained = validate_markdown(chained, allow_html_tables=False)
    assert val_chained.valid is True and val_chained.gfm_table_count == 1
    assert "| PHASE TWO ITEMS |  |  |" in chained
    assert "| PHASE THREE ITEMS |  |  |" in chained
    assert "| B2 | Item two b | $25 |" in chained
    assert "| C1 | Item three | $30 |" in chained

    # Negative control 1: explicit Table 2 caption must NOT merge.
    neg_caption = (
        "| A | B |\n| --- | --- |\n| X | 10 |\n\n"
        "Table 2. Follow-up summary\n\n"
        "| Y | 20 |\n| --- | --- |"
    )
    assert validate_markdown(canonicalize_markdown(neg_caption, table_mode="gfm")).gfm_table_count == 2

    # Negative control 2: prose sentence ending in period must NOT merge.
    neg_prose = (
        "| A | B |\n| --- | --- |\n| X | 10 |\n\n"
        "The next schedule shows secondary rates.\n\n"
        "| Y | 20 |\n| --- | --- |"
    )
    assert validate_markdown(canonicalize_markdown(neg_prose, table_mode="gfm")).gfm_table_count == 2

    # Negative control 3: HTML table 2 starting with <th> header row must NOT merge.
    neg_th = (
        "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>\n\n"
        "PART TWO BANNER\n\n"
        "<table><tr><th>C</th><th>D</th></tr><tr><td>3</td><td>4</td></tr></table>"
    )
    assert validate_markdown(canonicalize_markdown(neg_th, table_mode="html"), allow_html_tables=True).html_table_count == 2


def test_ocr23_figure_bbox_extraction_and_edge_furniture_stripping() -> None:
    """Synthetic bbox img tags become metadata['figures'] and edge GPO/datasheet furniture strips safely."""
    raw = (
        "Intro text.\n\n"
        '<img src="images/bbox_248_13_752_229.jpg" />\n\n'
        "Middle body paragraph.\n\n"
        '<img alt="chart" src="https://example.com/real.png" />\n\n'
        '<img src="images/bbox_927_945_985_989.jpg" />'
    )
    cleaned, figures = extract_and_strip_bbox_img_tags(raw)
    assert len(figures) == 2
    assert figures[0]["bbox_1000"] == [248, 13, 752, 229]
    assert figures[0]["bbox_norm"] == [0.248, 0.013, 0.752, 0.229]
    assert figures[1]["bbox_1000"] == [927, 945, 985, 989]
    assert "images/bbox_" not in cleaned
    assert "https://example.com/real.png" in cleaned

    # Stacked GPO authentication block at top is stripped while keeping real title and body.
    gpo_doc = (
        "AUTHENTICATED\n"
        "U.S. GOVERNMENT\n"
        "INFORMATION\n"
        "GPO\n\n"
        "# Public Law 118-167\n\n"
        "Be it enacted that Information stays intact in body prose."
    )
    gpo_clean = strip_running_headers_footers(gpo_doc)
    assert "AUTHENTICATED" not in gpo_clean
    assert "# Public Law 118-167" in gpo_clean
    assert "Information stays intact" in gpo_clean

    # Standalone "INFORMATION" inside body or single-line header must NOT be stripped.
    standalone_info = "INFORMATION\n\nBody paragraph detailing statutory reporting."
    assert strip_running_headers_footers(standalone_info) == standalone_info

    # Datasheet bottom furniture strips cleanly once synthetic trailing <img> tag is removed.
    ds_doc = (
        "## Electrical Characteristics\n\n"
        "| Part | Vc |\n| --- | ---: |\n| 10D | 38 |\n\n"
        "Product Datasheet/Rev.20171011A1\n"
        "Http://www.semiware.com.cn\n"
        "Page 2\n\n"
        '<img src="images/bbox_927_945_985_989.jpg" />'
    )
    ds_no_img, ds_figs = extract_and_strip_bbox_img_tags(ds_doc)
    assert len(ds_figs) == 1
    ds_clean = strip_running_headers_footers(
        ds_no_img,
        vision_lines=[
            OCRLine(text="Electrical Characteristics", confidence=0.99, box=OCRBox(0.1, 0.12, 0.6, 0.16)),
            OCRLine(text="Page 2", confidence=0.99, box=OCRBox(0.85, 0.95, 0.92, 0.97)),
        ],
    )
    assert "Product Datasheet/Rev.20171011A1" not in ds_clean
    assert "semiware.com.cn" not in ds_clean
    assert "Page 2" not in ds_clean
    assert "## Electrical Characteristics" in ds_clean
    assert "| 10D | 38 |" in ds_clean


def test_render_postprocessed_markdown_wires_h1_h2_h3_together() -> None:
    """Shared Ovis postprocessor strips edge furniture, extracts figures, and validates hybrid/gfm output cleanly."""
    from fast_ocr.ovis_engine import _render_postprocessed_markdown
    from fast_ocr.table_qa import audit_table_alignment

    raw_vlm = (
        "AUTHENTICATED\nU.S. GOVERNMENT\nINFORMATION\nGPO\n\n"
        "# Schedule\n\n"
        '<table><tr><td colspan="2">Group A</td></tr>'
        "<tr><td>Sub1</td><td>Sub2</td></tr>"
        "<tr><td>Alpha</td><td>$100</td></tr></table>\n\n"
        '<img src="images/bbox_100_200_400_500.jpg" />\n\n'
        "Product Datasheet/Rev.1\nPage 4"
    )
    rendered, figs, val = _render_postprocessed_markdown(
        raw_vlm,
        table_mode="hybrid",
        strip_headers_footers=True,
        vision_res=None,
        rot_cw=0,
    )
    assert val.valid is True and val.html_table_count == 1
    assert 'colspan="2"' in rendered
    assert "AUTHENTICATED" not in rendered
    assert "Datasheet" not in rendered and "Page 4" not in rendered
    assert "images/bbox_" not in rendered
    assert len(figs) == 1 and figs[0]["bbox_1000"] == [100, 200, 400, 500]
    qa = audit_table_alignment(rendered)
    assert qa.ok is True and len(qa.issues) == 0


def test_stripped_furniture_is_captured_not_destroyed() -> None:
    """fs-61uu audit: stripped edge furniture (GPO stamps, page numbers, URLs) is recorded for metadata."""
    from fast_ocr.preprocess import strip_multipage_headers_footers

    gpo_doc = (
        "AUTHENTICATED\n"
        "U.S. GOVERNMENT\n"
        "INFORMATION\n"
        "GPO\n\n"
        "# Public Law 118-167\n\n"
        "Be it enacted that Information stays intact in body prose."
    )
    dropped: list[str] = []
    cleaned = strip_running_headers_footers(gpo_doc, dropped=dropped)
    assert "AUTHENTICATED" not in cleaned
    # Every stripped line is preserved verbatim, in page order.
    assert dropped == ["AUTHENTICATED", "U.S. GOVERNMENT", "INFORMATION", "GPO"]
    # Output is identical with and without the capture list.
    assert cleaned == strip_running_headers_footers(gpo_doc)

    # No stripping -> capture list stays empty.
    untouched = "INFORMATION\n\nBody paragraph detailing statutory reporting."
    dropped2: list[str] = []
    assert strip_running_headers_footers(untouched, dropped=dropped2) == untouched
    assert dropped2 == []

    # The shared Ovis renderer surfaces the same lines through its out-parameter.
    from fast_ocr.ovis_engine import _render_postprocessed_markdown

    furniture: list[str] = []
    rendered, _figs, _val = _render_postprocessed_markdown(
        gpo_doc,
        table_mode="gfm",
        strip_headers_footers=True,
        vision_res=None,
        rot_cw=0,
        stripped_furniture=furniture,
    )
    assert "AUTHENTICATED" not in rendered
    assert furniture == ["AUTHENTICATED", "U.S. GOVERNMENT", "INFORMATION", "GPO"]

    # Multipage variant: dropped_by_page aligns positionally with the input pages.
    pages = [
        f"Annual Fiscal Review\n\nPage body {i} with unique prose content.\n\nOFFICE OF THE CLERK"
        for i in range(4)
    ]
    by_page: list[list[str]] = []
    out = strip_multipage_headers_footers(pages, dropped_by_page=by_page)
    assert len(by_page) == len(pages)
    for i, (txt, drops) in enumerate(zip(out, by_page)):
        for ln in drops:
            assert ln not in txt
        assert drops == [] or all(ln in ("Annual Fiscal Review", "OFFICE OF THE CLERK") for ln in drops)
    # Fewer than 3 pages: strict no-op, but the capture list still aligns.
    few: list[list[str]] = []
    assert strip_multipage_headers_footers(pages[:2], dropped_by_page=few) == pages[:2]
    assert few == [[], []]
