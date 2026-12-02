"""Deterministic zero-MLX table-alignment and accounting-balance QA for OCR outputs."""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import math
import re
from typing import Any, Literal, Sequence

IssueKind = Literal[
    "heading_with_amount",
    "detail_missing_amount",
    "subtotal_mismatch",
    "horizontal_balance_mismatch",
]

_MONEY_RE = re.compile(
    r"^\s*(?P<neg_lead>[-+])?\s*\$?\s*(?P<neg_paren>\()?\s*\$?\s*"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2})\s*"
    r"(?P<neg_paren_end>\))?\s*(?P<neg_trail>-)?\s*$"
)
_INLINE_MONEY_RE = re.compile(
    r"(?<![A-Za-z0-9.])(?P<neg_lead>-)?\$?(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2})(?![A-Za-z0-9.])"
)
_TOTAL_KEYWORD_RE = re.compile(r"\b(?:sub)?totals?\b", re.IGNORECASE)
_DATE_TOKEN_RE = re.compile(
    r"^(?:\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?|\d{4}[-/]\d{1,2}[-/]\d{1,2})$"
)
_VOUCHER_CODE_RE = re.compile(r"^(?=[A-Za-z0-9_-]{4,24}$)(?=.*\d)[A-Za-z0-9_-]+$")
_SHORT_CODE_RE = re.compile(r"^[A-Za-z0-9]{2,4}$")
_BALANCE_OPENING_RE = re.compile(
    r"\b(?:opening|beginning|available|start(?:ing)?|prior|carryover)\b",
    re.IGNORECASE,
)
_BALANCE_CLOSING_RE = re.compile(
    r"\b(?:closing|ending|unexpended|remaining|final|net\s+balance|balance)\b",
    re.IGNORECASE,
)
_GFM_SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")


@dataclass(frozen=True)
class ParsedTable:
    """Normalized rectangular table parsed from HTML or GFM Markdown."""

    rows: tuple[tuple[str, ...], ...]
    header_row_count: int
    source_format: Literal["html", "gfm"]


@dataclass(frozen=True)
class TableAlignmentIssue:
    """Single deterministic row-alignment or accounting-balance finding."""

    kind: IssueKind
    table_index: int
    row_index: int
    message: str
    expected: float | None = None
    actual: float | None = None
    row_preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "table_index": self.table_index,
            "row_index": self.row_index,
            "message": self.message,
            "row_preview": self.row_preview,
        }
        if self.expected is not None:
            out["expected"] = round(float(self.expected), 2)
        if self.actual is not None:
            out["actual"] = round(float(self.actual), 2)
        return out


@dataclass(frozen=True)
class TableAlignmentReport:
    """Aggregate QA audit report across all tables extracted from OCR text."""

    ok: bool
    tables_checked: int
    rows_checked: int
    issues: tuple[TableAlignmentIssue, ...] = ()
    subtotals_verified: int = 0
    horizontal_rows_verified: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "tables_checked": self.tables_checked,
            "rows_checked": self.rows_checked,
            "issue_count": len(self.issues),
            "subtotals_verified": self.subtotals_verified,
            "horizontal_rows_verified": self.horizontal_rows_verified,
            "issues": [iss.to_dict() for iss in self.issues],
        }


def parse_money_value(cell: str) -> float | None:
    """Parse a standalone 2-decimal accounting amount string, returning `None` for non-amounts."""
    if not cell:
        return None
    s = " ".join(str(cell).split()).strip()
    if not s:
        return None
    m = _MONEY_RE.match(s)
    if not m:
        return None
    if bool(m.group("neg_paren")) != bool(m.group("neg_paren_end")):
        return None
    try:
        val = float(m.group("num").replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    is_neg = bool(m.group("neg_lead") == "-" or m.group("neg_paren") or m.group("neg_trail"))
    return -val if is_neg else val


def _extract_inline_money(cell: str) -> float | None:
    """Extract the trailing 2-decimal amount from a combined total cell like `'TOTALS: 1,234.56'`."""
    matches = list(_INLINE_MONEY_RE.finditer(str(cell or "")))
    if not matches:
        return None
    m = matches[-1]
    try:
        val = float(m.group("num").replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return -val if m.group("neg_lead") == "-" else val


class _HTMLTableExtractor(HTMLParser):
    """Lightweight stdlib HTML `<table>` extractor expanding `colspan` and tracking `<thead>` rows."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[ParsedTable] = []
        self._table_depth = 0
        self._in_thead = False
        self._in_row = False
        self._in_cell = False
        self._cell_colspan = 1
        self._cell_buf: list[str] = []
        self._cur_row: list[str] = []
        self._cur_rows: list[list[str]] = []
        self._cur_row_is_header: list[bool] = []
        self._cur_row_has_th = False
        self._cur_row_has_td = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "table":
            self._table_depth += 1
            if self._table_depth == 1:
                self._cur_rows = []
                self._cur_row_is_header = []
                self._in_thead = False
        elif self._table_depth == 1:
            if t == "thead":
                self._in_thead = True
            elif t == "tr":
                self._in_row = True
                self._cur_row = []
                self._cur_row_has_th = False
                self._cur_row_has_td = False
            elif t in ("td", "th") and self._in_row:
                self._in_cell = True
                self._cell_buf = []
                if t == "th":
                    self._cur_row_has_th = True
                else:
                    self._cur_row_has_td = True
                colspan = 1
                for k, v in attrs:
                    if k.lower() == "colspan" and v:
                        try:
                            colspan = max(1, min(32, int(v.strip())))
                        except ValueError:
                            colspan = 1
                self._cell_colspan = colspan
            elif t == "br" and self._in_cell:
                self._cell_buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "table":
            if self._table_depth == 1 and self._cur_rows:
                max_cols = max((len(r) for r in self._cur_rows), default=0)
                if max_cols > 0:
                    norm_rows = tuple(
                        tuple(r + [""] * (max_cols - len(r))) for r in self._cur_rows
                    )
                    header_cnt = 0
                    for is_hdr in self._cur_row_is_header:
                        if is_hdr:
                            header_cnt += 1
                        else:
                            break
                    self.tables.append(
                        ParsedTable(
                            rows=norm_rows,
                            header_row_count=header_cnt,
                            source_format="html",
                        )
                    )
                self._cur_rows = []
                self._cur_row_is_header = []
            self._table_depth = max(0, self._table_depth - 1)
        elif self._table_depth == 1:
            if t == "thead":
                self._in_thead = False
            elif t in ("td", "th") and self._in_cell:
                raw_txt = "".join(self._cell_buf)
                # Preserve internal line breaks while collapsing horizontal whitespace per line.
                cleaned_lines = [" ".join(ln.split()) for ln in raw_txt.splitlines()]
                cell_txt = "\n".join(ln for ln in cleaned_lines if ln).strip()
                self._cur_row.append(cell_txt)
                for _ in range(self._cell_colspan - 1):
                    self._cur_row.append("")
                self._in_cell = False
                self._cell_buf = []
            elif t == "tr" and self._in_row:
                if self._cur_row:
                    self._cur_rows.append(self._cur_row)
                    is_hdr = bool(self._in_thead or (self._cur_row_has_th and not self._cur_row_has_td))
                    self._cur_row_is_header.append(is_hdr)
                self._in_row = False
                self._cur_row = []

    def handle_data(self, data: str) -> None:
        if self._table_depth == 1 and self._in_cell:
            self._cell_buf.append(data)


def _split_gfm_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    cells: list[str] = []
    cur: list[str] = []
    esc = False
    for ch in s:
        if esc:
            cur.append(ch)
            esc = False
        elif ch == "\\":
            esc = True
        elif ch == "|":
            cells.append(" ".join("".join(cur).split()).strip())
            cur = []
        else:
            cur.append(ch)
    cells.append(" ".join("".join(cur).split()).strip())
    return cells


def _is_gfm_separator_row(cells: Sequence[str]) -> bool:
    if len(cells) < 2:
        return False
    return all(bool(_GFM_SEP_CELL_RE.match(c.replace(" ", ""))) for c in cells if c != "") and any(
        bool(_GFM_SEP_CELL_RE.match(c.replace(" ", ""))) for c in cells
    )


def _extract_gfm_tables(text: str) -> list[ParsedTable]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    tables: list[ParsedTable] = []
    n = len(lines)
    i = 0
    while i + 1 < n:
        line = lines[i].strip()
        nxt = lines[i + 1].strip()
        if "|" in line and "|" in nxt:
            hdr_cells = _split_gfm_row(line)
            sep_cells = _split_gfm_row(nxt)
            if len(hdr_cells) >= 2 and len(sep_cells) == len(hdr_cells) and _is_gfm_separator_row(sep_cells):
                rows: list[list[str]] = [hdr_cells]
                j = i + 2
                while j < n and "|" in lines[j] and lines[j].strip():
                    rows.append(_split_gfm_row(lines[j]))
                    j += 1
                max_cols = max(len(r) for r in rows)
                norm_rows = tuple(tuple(r + [""] * (max_cols - len(r))) for r in rows)
                tables.append(ParsedTable(rows=norm_rows, header_row_count=1, source_format="gfm"))
                i = j
                continue
        i += 1
    return tables


def parse_tables_from_text(text: str) -> list[ParsedTable]:
    """Extract all HTML `<table>` and GFM pipe tables from an OCR Markdown/HTML document."""
    if not text or not text.strip():
        return []
    extractor = _HTMLTableExtractor()
    extractor.feed(text)
    extractor.close()
    tables = list(extractor.tables)
    # Strip HTML table blocks before scanning for standalone GFM tables so HTML isn't double-counted.
    stripped = re.sub(r"<table\b.*?</table>", "\n", text, flags=re.IGNORECASE | re.DOTALL)
    tables.extend(_extract_gfm_tables(stripped))
    return tables


def _row_preview(row: Sequence[str], max_len: int = 96) -> str:
    joined = " | ".join(c.replace("\n", " / ") for c in row if c)
    if len(joined) <= max_len:
        return joined
    return joined[: max_len - 3] + "..."


def _is_date_token(cell: str) -> bool:
    s = cell.strip()
    return bool(s and _DATE_TOKEN_RE.match(s))


def _is_voucher_or_code(cell: str) -> bool:
    s = cell.strip()
    if not s:
        return False
    return bool(_VOUCHER_CODE_RE.match(s) or _SHORT_CODE_RE.match(s))


def _row_is_data_like_header(row: Sequence[str]) -> bool:
    """Return True when a `<thead>` row actually contains ledger data/amounts rather than column titles."""
    money_cnt = sum(1 for c in row if parse_money_value(c) is not None)
    date_cnt = sum(1 for c in row if _is_date_token(c))
    return money_cnt >= 1 or date_cnt >= 2


def _row_has_total_label(row: Sequence[str]) -> bool:
    return any(bool(_TOTAL_KEYWORD_RE.search(c)) for c in row if c)


def _row_is_detail_signature(row: Sequence[str], n_cols: int) -> bool:
    """Return True when a row carries structured line-item identifiers (date + voucher/code) on the left."""
    if n_cols < 4:
        return False
    if _row_has_total_label(row):
        return False
    c0 = row[0].strip()
    c1 = row[1].strip() if n_cols > 1 else ""
    c2 = row[2].strip() if n_cols > 2 else ""
    if _is_date_token(c0):
        # Date in col 0 accompanied by voucher/code or description in cols 1..n-2.
        if _is_voucher_or_code(c1) or _is_voucher_or_code(c2) or any(c.strip() for c in row[1:-1]):
            return True
    if _VOUCHER_CODE_RE.match(c0) and any(c.strip() for c in row[1:-1]):
        return True
    return False


def _row_is_section_heading_candidate(row: Sequence[str], *, is_detail_ledger: bool) -> bool:
    """Return True when a row's left cell is a standalone section heading inside a detail ledger."""
    if not is_detail_ledger or len(row) < 4:
        return False
    c0 = row[0].strip()
    if not c0:
        return False
    if _is_date_token(c0) or _VOUCHER_CODE_RE.match(c0) or parse_money_value(c0) is not None:
        return False
    if _TOTAL_KEYWORD_RE.search(c0):
        return False
    alpha_cnt = sum(1 for ch in c0 if ch.isalpha())
    digit_cnt = sum(1 for ch in c0 if ch.isdigit())
    if alpha_cnt < 3 or digit_cnt > alpha_cnt // 2:
        return False
    # Detail ledgers place voucher/code/payee in columns 1..2; section headings leave them blank.
    if row[1].strip() or row[2].strip():
        return False
    return True


def _row_is_blank_section_heading(row: Sequence[str], *, is_detail_ledger: bool) -> bool:
    """Return True when a row is a clean heading-only separator (heading in col 0, all other cells empty)."""
    if not _row_is_section_heading_candidate(row, is_detail_ledger=is_detail_ledger):
        return False
    return all(not c.strip() for c in row[1:])


def _detect_money_columns(rows: Sequence[Sequence[str]], start_idx: int) -> list[int]:
    if not rows or start_idx >= len(rows):
        return []
    n_cols = len(rows[0])
    counts = [0] * n_cols
    non_empty = [0] * n_cols
    for r in rows[start_idx:]:
        for ci, c in enumerate(r):
            if c.strip():
                non_empty[ci] += 1
                if parse_money_value(c) is not None:
                    counts[ci] += 1
    money_cols: list[int] = []
    for ci in range(n_cols):
        if counts[ci] >= 3 or (counts[ci] >= 2 and counts[ci] * 2 >= max(1, non_empty[ci])):
            money_cols.append(ci)
    return money_cols


def _audit_single_table(
    table: ParsedTable,
    table_index: int,
    *,
    tolerance: float = 0.02,
) -> tuple[list[TableAlignmentIssue], int, int]:
    issues: list[TableAlignmentIssue] = []
    subtotals_verified = 0
    horizontal_rows_verified = 0

    rows = table.rows
    if len(rows) < 2:
        return issues, 0, 0
    n_cols = len(rows[0])
    if n_cols < 2:
        return issues, 0, 0

    # Treat `<thead>` rows that actually hold ledger data/amounts as body rows (common in headerless OCR tables).
    header_rows: list[tuple[str, ...]] = []
    data_start = 0
    for ri in range(min(table.header_row_count, len(rows))):
        if _row_is_data_like_header(rows[ri]):
            break
        header_rows.append(rows[ri])
        data_start = ri + 1
    # Also include a secondary sub-header row (no money, no date) immediately after header row when present.
    if data_start > 0 and data_start < len(rows):
        nxt = rows[data_start]
        if (
            not _row_is_data_like_header(nxt)
            and not _row_has_total_label(nxt)
            and sum(1 for c in nxt if c.strip()) >= 2
            and not nxt[0].strip()
        ):
            header_rows.append(nxt)
            data_start += 1

    data_rows = rows[data_start:]
    if not data_rows:
        return issues, 0, 0

    money_cols = _detect_money_columns(rows, data_start)
    if not money_cols:
        return issues, 0, 0

    # Classify whether this table contains structured line-item detail rows (date/voucher ledger).
    detail_flags = [_row_is_detail_signature(r, n_cols) for r in data_rows]
    detail_count = sum(1 for f in detail_flags if f)
    is_detail_ledger = detail_count >= 3 and n_cols >= 4

    # 1 & 2. Heading-with-amount and detail-missing-amount checks (detail ledgers).
    if is_detail_ledger:
        detail_with_amt = sum(
            1
            for r, is_d in zip(data_rows, detail_flags)
            if is_d and any(parse_money_value(r[ci]) is not None for ci in money_cols)
        )
        detail_amt_ratio = detail_with_amt / float(max(1, detail_count))

        for local_i, row in enumerate(data_rows):
            abs_i = data_start + local_i
            if _row_is_section_heading_candidate(row, is_detail_ledger=True):
                # Ignore rows that explicitly carry a TOTAL label in right cells (handled by subtotal check).
                right_has_total = any(_TOTAL_KEYWORD_RE.search(c) for c in row[1:] if c)
                right_amounts = [
                    parse_money_value(row[ci])
                    for ci in money_cols
                    if parse_money_value(row[ci]) is not None
                ]
                right_has_dates = any(_is_date_token(c) for c in row[3:] if c)
                if not right_has_total and (right_amounts or right_has_dates):
                    actual_amt = right_amounts[-1] if right_amounts else None
                    issues.append(
                        TableAlignmentIssue(
                            kind="heading_with_amount",
                            table_index=table_index,
                            row_index=abs_i,
                            message=(
                                f"Section heading row {row[0]!r} carries unexpected right-side amount/detail cells"
                            ),
                            actual=actual_amt,
                            row_preview=_row_preview(row),
                        )
                    )
            elif detail_flags[local_i] and detail_amt_ratio >= 0.70:
                row_amts = [
                    parse_money_value(row[ci])
                    for ci in money_cols
                    if parse_money_value(row[ci]) is not None
                ]
                if not row_amts:
                    issues.append(
                        TableAlignmentIssue(
                            kind="detail_missing_amount",
                            table_index=table_index,
                            row_index=abs_i,
                            message="Structured detail row has empty amount column",
                            row_preview=_row_preview(row),
                        )
                    )

    # 3. Vertical subtotal check: sum(preceding section rows) == printed TOTAL/SUBTOTAL row.
    # Track contiguous section rows cleanly per column (for multi-column summary tables) or rightmost amount (detail ledgers).
    section_rows_money: list[dict[int, float]] = []
    section_rows_rightmost: list[float] = []
    section_started_cleanly = bool(header_rows)
    prev_was_total = False

    for local_i, row in enumerate(data_rows):
        abs_i = data_start + local_i
        is_blank_row = all(not c.strip() for c in row)
        if is_blank_row:
            section_rows_money.clear()
            section_rows_rightmost.clear()
            section_started_cleanly = True
            prev_was_total = False
            continue

        has_total = _row_has_total_label(row)
        is_heading_cand = _row_is_section_heading_candidate(row, is_detail_ledger=is_detail_ledger)

        # Also recognize plain heading-only rows in summary tables (text in col 0, all money cols empty).
        is_summary_heading = (
            not is_detail_ledger
            and not has_total
            and bool(row[0].strip())
            and not any(parse_money_value(row[ci]) is not None for ci in money_cols)
            and all(not c.strip() for c in row[1:])
        )

        if (is_heading_cand or is_summary_heading) and not has_total:
            section_rows_money.clear()
            section_rows_rightmost.clear()
            section_started_cleanly = True
            prev_was_total = False
            continue

        if has_total:
            row_col_amts: dict[int, float] = {}
            for ci, c in enumerate(row):
                v = parse_money_value(c)
                if v is not None:
                    row_col_amts[ci] = v
            if not row_col_amts:
                # Fallback for combined cells like `'OTHER SERVICES TOTALS: 19,229.31'`
                for ci in range(n_cols - 1, -1, -1):
                    v = _extract_inline_money(row[ci])
                    if v is not None:
                        row_col_amts[ci] = v
                        break

            # A printed TOTAL row with zero parseable amounts after detail rows indicates shifted/missing total.
            if not row_col_amts:
                if len(section_rows_rightmost) >= 2:
                    issues.append(
                        TableAlignmentIssue(
                            kind="subtotal_mismatch",
                            table_index=table_index,
                            row_index=abs_i,
                            message="Total row is missing a printed amount",
                            expected=round(sum(section_rows_rightmost), 2),
                            actual=None,
                            row_preview=_row_preview(row),
                        )
                    )
                section_rows_money.clear()
                section_rows_rightmost.clear()
                section_started_cleanly = True
                prev_was_total = True
                continue

            # Skip consecutive hierarchical grand-total rows (e.g. OFFICE TOTALS immediately after SECTION TOTALS)
            # because grand totals often aggregate sections from prior pages.
            if not prev_was_total and len(section_rows_rightmost) >= 2:
                # Check multi-column aligned totals if the total row aligns with >= 2 money columns (summary blocks).
                aligned_cols = [
                    ci
                    for ci in money_cols
                    if ci in row_col_amts and sum(1 for rm in section_rows_money if ci in rm) >= 2
                ]
                if len(aligned_cols) >= 2:
                    all_ok = True
                    for ci in aligned_cols:
                        col_vals = [rm[ci] for rm in section_rows_money if ci in rm]
                        expected_sum = sum(col_vals)
                        printed_val = row_col_amts[ci]
                        diff = abs(expected_sum - printed_val)
                        if diff <= float(tolerance):
                            continue
                        # Guard partial top-of-page continuation unless partial non-negative sum exceeds total.
                        all_nonneg = all(v >= -1e-9 for v in col_vals)
                        if section_started_cleanly or (all_nonneg and expected_sum > printed_val + float(tolerance)):
                            all_ok = False
                            issues.append(
                                TableAlignmentIssue(
                                    kind="subtotal_mismatch",
                                    table_index=table_index,
                                    row_index=abs_i,
                                    message=(
                                        f"Column {ci} subtotal mismatch: sum={expected_sum:.2f} != printed={printed_val:.2f}"
                                    ),
                                    expected=expected_sum,
                                    actual=printed_val,
                                    row_preview=_row_preview(row),
                                )
                            )
                    if all_ok:
                        subtotals_verified += 1
                else:
                    # Single-amount detail/section total: take rightmost printed amount (tolerates 1-col horizontal drift).
                    printed_val = row_col_amts[max(row_col_amts)]
                    expected_sum = sum(section_rows_rightmost)
                    diff = abs(expected_sum - printed_val)
                    all_nonneg = all(v >= -1e-9 for v in section_rows_rightmost)
                    if diff <= float(tolerance):
                        subtotals_verified += 1
                    elif section_started_cleanly or (all_nonneg and expected_sum > printed_val + float(tolerance)):
                        issues.append(
                            TableAlignmentIssue(
                                kind="subtotal_mismatch",
                                table_index=table_index,
                                row_index=abs_i,
                                message=(
                                    f"Section subtotal mismatch: sum={expected_sum:.2f} != printed={printed_val:.2f}"
                                ),
                                expected=expected_sum,
                                actual=printed_val,
                                row_preview=_row_preview(row),
                            )
                        )

            section_rows_money.clear()
            section_rows_rightmost.clear()
            section_started_cleanly = True
            prev_was_total = True
            continue

        # Accumulate normal data row amounts into current section.
        row_amts: dict[int, float] = {}
        for ci in money_cols:
            v = parse_money_value(row[ci])
            if v is not None:
                row_amts[ci] = v
        if row_amts:
            section_rows_money.append(row_amts)
            section_rows_rightmost.append(row_amts[max(row_amts)])
            prev_was_total = False

    # 4. Horizontal accounting-balance check (`opening + sum(adjustments/net) == closing`).
    # Applies only when table has >= 4 money columns and either explicit balance-grid headers
    # OR >= 50% of >= 3 multi-amount rows satisfy `sum(amts[:-1]) == amts[-1]`.
    if len(money_cols) >= 4:
        header_blob = " ".join(" ".join(hr) for hr in header_rows)
        has_balance_headers = bool(
            _BALANCE_OPENING_RE.search(header_blob) and _BALANCE_CLOSING_RE.search(header_blob)
        )
        eligible_rows: list[tuple[int, tuple[str, ...], list[float]]] = []
        for local_i, row in enumerate(data_rows):
            if _row_has_total_label(row):
                continue
            vals = [parse_money_value(row[ci]) for ci in money_cols]
            present = [v for v in vals if v is not None]
            # Require at least 4 money values on the row and a present rightmost closing column.
            if len(present) >= 4 and vals[-1] is not None:
                eligible_rows.append((data_start + local_i, row, present))

        if len(eligible_rows) >= 3:
            balanced_mask = [
                abs(sum(vals[:-1]) - vals[-1]) <= float(tolerance) for _, _, vals in eligible_rows
            ]
            n_bal = sum(1 for ok in balanced_mask if ok)
            ratio_bal = n_bal / float(len(eligible_rows))
            if has_balance_headers or (ratio_bal >= 0.50 and n_bal >= 2):
                horizontal_rows_verified += n_bal
                for (abs_i, row, vals), is_ok in zip(eligible_rows, balanced_mask):
                    if not is_ok:
                        expected_close = sum(vals[:-1])
                        actual_close = vals[-1]
                        issues.append(
                            TableAlignmentIssue(
                                kind="horizontal_balance_mismatch",
                                table_index=table_index,
                                row_index=abs_i,
                                message=(
                                    f"Horizontal balance mismatch: sum(inputs)={expected_close:.2f} != closing={actual_close:.2f}"
                                ),
                                expected=expected_close,
                                actual=actual_close,
                                row_preview=_row_preview(row),
                            )
                        )

    return issues, subtotals_verified, horizontal_rows_verified


def audit_table_alignment(
    text: str,
    *,
    tolerance: float = 0.02,
) -> TableAlignmentReport:
    """Audit OCR Markdown/HTML tables for row misalignment and accounting-balance errors.

    Detects:
      - `heading_with_amount`: section heading rows carrying unexpected right-side amounts/details.
      - `detail_missing_amount`: structured line-item detail rows missing an amount.
      - `subtotal_mismatch`: printed section `TOTAL`/`SUBTOTAL` disagreeing with preceding rows.
      - `horizontal_balance_mismatch`: multi-column balance grid rows where `opening + adjustments != closing`.

    Zero MLX dependencies. Returns `ok=True` with zero issues on clean financial and non-financial tables.
    """
    tables = parse_tables_from_text(text)
    all_issues: list[TableAlignmentIssue] = []
    total_rows = 0
    total_subtotals = 0
    total_horiz = 0
    for idx, tbl in enumerate(tables):
        total_rows += len(tbl.rows)
        t_issues, n_sub, n_hor = _audit_single_table(tbl, idx, tolerance=tolerance)
        all_issues.extend(t_issues)
        total_subtotals += n_sub
        total_horiz += n_hor
    return TableAlignmentReport(
        ok=len(all_issues) == 0,
        tables_checked=len(tables),
        rows_checked=total_rows,
        issues=tuple(all_issues),
        subtotals_verified=total_subtotals,
        horizontal_rows_verified=total_horiz,
    )
