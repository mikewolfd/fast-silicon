"""Deterministic zero-MLX table-alignment QA and geometry-anchored truncated-amount recovery."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from html import escape as html_escape
from html.parser import HTMLParser
import math
import re
from typing import Any, Callable, Literal, Sequence

from .preprocess import rotate_box_normalized
from .types import OCRBox, OCRLine

IssueKind = Literal[
    "heading_with_amount",
    "detail_missing_amount",
    "subtotal_mismatch",
    "horizontal_balance_mismatch",
    "vertical_table_split",
    "row_alignment_drift",
]

_MONEY_RE = re.compile(
    r"^\s*(?P<neg_lead>[-+])?\s*\$?\s*(?P<neg_paren>\()?\s*\$?\s*"
    r"(?P<num>(?:[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{0,2}(?: \d{3})+|[1-9]\d{0,2}(?:\.\d{3})+|\d+)\.\d{2})\s*"
    r"(?P<neg_paren_end>\))?\s*(?P<neg_trail>-)?\s*$"
)
_INLINE_MONEY_RE = re.compile(
    r"(?<![A-Za-z0-9.])(?P<neg_lead>-)?\$?"
    r"(?P<num>(?:[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{0,2}(?: \d{3})+|[1-9]\d{0,2}(?:\.\d{3})+|\d+)\.\d{2})(?![A-Za-z0-9.])"
)
_NUMERIC_ONLY_MALFORMED_RE = re.compile(r"^\s*[-+$()0-9,.\s]+\s*$")
_VISION_SPACE_DEC_RE = re.compile(
    r"^\s*(?P<neg>-)?\$?(?P<int>(?:\d{1,3}(?:[.,\s]\d{3})*|\d+))\s+(?P<frac>\d{2})\s*$"
)
_VISION_SEP_GROUPED_RE = re.compile(
    r"^\s*(?P<neg>-)?\$?(?P<int>\d{1,3}(?:[.,\s]\d{3})+)[.,\s](?P<frac>\d{2})\s*$"
)
_VISION_DECIMAL_COMMA_RE = re.compile(
    r"^\s*(?P<neg>-)?\$?(?P<int>\d{1,3}),(?P<frac>\d{2})\s*$"
)
_VISION_MISSING_DOT_RE = re.compile(
    r"^\s*(?P<neg>-)?\$?(?P<digits>(?:\d{1,3}(?:[.,]\d{3})+|\d{4,7}))\s*$"
)
_VISION_COMMA_NODOT_RE = re.compile(
    r"^\s*(?P<neg>-)?\$?(?P<head>\d{1,3}(?:[.,]\d{3})*)(?P<tail>\d{2})\s*$"
)
_TOTAL_KEYWORD_RE = re.compile(r"\b(?:sub)?totals?\b", re.IGNORECASE)
_DATE_TOKEN_RE = re.compile(
    r"^(?:\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?|\d{4}[-/]\d{1,2}[-/]\d{1,2})$"
)
_SPACE_DATE_TOKEN_RE = re.compile(
    r"^(?:0[1-9]|1[0-2]) +(?:0[1-9]|[12]\d|3[01])$"
)
_VOUCHER_CODE_RE = re.compile(r"^(?=[A-Za-z0-9_-]{4,24}$)(?=.*\d)[A-Za-z0-9_-]+$")
_SHORT_CODE_RE = re.compile(r"^[A-Za-z0-9]{2,4}$")
_ALNUM_SHORT_CODE_RE = re.compile(r"^(?=.*[A-Z])(?=.*\d)[A-Z0-9]{2,4}$")
_BALANCE_OPENING_RE = re.compile(
    r"\b(?:opening|beginning|available|start(?:ing)?|prior|carryover)\b",
    re.IGNORECASE,
)
_BALANCE_CLOSING_RE = re.compile(
    r"\b(?:closing|ending|unexpended|remaining|final|net\s+balance|balance)\b",
    re.IGNORECASE,
)
_MONEY_HEADER_RE = re.compile(
    r"\b(?:amount|amounts|balance|expenditures?|receipts?|disbursements?|cost|costs|price|prices|"
    r"payment|payments|debit|debits|credit|credits|salary|salaries|wages|revenue|expense|expenses|"
    r"fee|fees|tax|taxes|charge|charges|ytd|qtd|subtotal|total\s+amount)\b|\(\$\)",
    re.IGNORECASE,
)
_NON_MONEY_HEADER_RE = re.compile(
    r"\b(?:date|dates|voucher|payee|vendor|name|description|title|count|qty|quantity|number|no\.|id)\b",
    re.IGNORECASE,
)
_TOTAL_COLUMN_HEADER_RE = re.compile(
    r"^\s*(?:(?:ytd|qtd|net|gross|grand)\s+)?(?:sub)?totals?(?:\s*\(\$\))?\s*$",
    re.IGNORECASE,
)
_FOOTNOTE_ROW_RE = re.compile(r"^\s*[*†‡§]*\s*(?:note|notes)\s*:", re.IGNORECASE)
_CONTINUATION_HEADING_RE = re.compile(r"(?:[—–\-]\s*CON\.?|CONTINUED)\s*$", re.IGNORECASE)
_GFM_SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")
_HTML_TABLE_BLOCK_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
_HTML_TR_RE = re.compile(r"(<tr\b[^>]*>)(.*?)(</tr>)", re.IGNORECASE | re.DOTALL)
_HTML_CELL_RE = re.compile(r"<(t[dh])\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)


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


def _split_cell_lines(cell: str) -> list[str]:
    """Split a table cell on real newlines, literal `\\n`, and HTML `<br>` line breaks."""
    normalized = re.sub(r"<br\s*/?>", "\n", str(cell or "").replace("\\n", "\n"), flags=re.IGNORECASE)
    return [ln.strip() for ln in normalized.splitlines() if ln.strip()]


def parse_money_value(cell: str) -> float | None:
    """Parse a standalone 2-decimal accounting amount string, returning `None` for non-amounts."""
    if not cell:
        return None
    raw = str(cell)
    if "\n" in raw or "\r" in raw or "\\n" in raw or "<br" in raw.lower():
        return None
    s = raw.strip()
    if not s:
        return None
    m = _MONEY_RE.match(s)
    if not m:
        return None
    if bool(m.group("neg_paren")) != bool(m.group("neg_paren_end")):
        return None
    num_raw = m.group("num")
    int_part, frac_part = num_raw.rsplit(".", 1)
    int_clean = re.sub(r"[,.\s]", "", int_part)
    try:
        val = float(f"{int_clean}.{frac_part}")
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    is_neg = bool(m.group("neg_lead") == "-" or m.group("neg_paren") or m.group("neg_trail"))
    return -val if is_neg else val


def parse_cell_money_values(cell: str) -> tuple[float, ...]:
    """Parse either a single monetary cell or a stacked multi-line list of monetary amounts."""
    if not cell:
        return ()
    raw = str(cell).strip()
    if not raw:
        return ()
    if "\n" not in raw and "\r" not in raw and "\\n" not in raw and "<br" not in raw.lower():
        val = parse_money_value(raw)
        return (val,) if val is not None else ()
    lines = _split_cell_lines(raw)
    if not lines:
        return ()
    parsed: list[float] = []
    for ln in lines:
        val = parse_money_value(ln)
        if val is None:
            return ()
        parsed.append(val)
    return tuple(parsed)


def _cell_money_sum(cell: str) -> float | None:
    """Return the exact float value (or sum of stacked line amounts) for a monetary cell, else `None`."""
    vals = parse_cell_money_values(cell)
    if not vals:
        return None
    return round(float(sum(vals)), 2)


def _cell_looks_like_corrupted_amount(cell: str) -> bool:
    """Return True when a non-empty rightmost cell already holds numeric/money-like text rather than description prose.

    Guards `recover_truncated_table_amounts()` against widening a healthy N-column table to N+1 columns
    when a single row's existing amount cell had an OCR glitch (e.g. `'1,631 32'` or `'199.20\\n1,631 32'`).
    """
    if not cell or not str(cell).strip():
        return False
    lines = _split_cell_lines(cell)
    if not lines:
        return False
    if any(parse_money_value(ln) is not None for ln in lines):
        return True
    # Single-line numeric-only malformed amount (e.g. '1,631 32', '12,345.6', '$99 00'):
    # must contain at least one digit and zero letters, and not look like a date token.
    if len(lines) == 1:
        s = lines[0]
        if (
            not _is_date_token(s)
            and any(ch.isdigit() for ch in s)
            and bool(_NUMERIC_ONLY_MALFORMED_RE.match(s))
        ):
            return True
    return False


def _extract_inline_money(cell: str) -> float | None:
    """Extract the trailing 2-decimal amount from a combined total cell like `'TOTALS: 1,234.56'`."""
    matches = list(_INLINE_MONEY_RE.finditer(str(cell or "")))
    if not matches:
        return None
    m = matches[-1]
    num_raw = m.group("num")
    int_part, frac_part = num_raw.rsplit(".", 1)
    int_clean = re.sub(r"[,.\s]", "", int_part)
    try:
        val = float(f"{int_clean}.{frac_part}")
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return -val if m.group("neg_lead") == "-" else val


def _parse_vision_money_token(text: str, *, allow_implied_cents: bool = False) -> float | None:
    """Parse a right-margin Apple Vision monetary token, tolerating faint dot/comma OCR quirks."""
    s = " ".join(str(text or "").split()).strip()
    # Strip leading/trailing scan-speck punctuation (apostrophes, quotes, middots, stray commas)
    # while strictly preserving minus/plus signs, accounting parentheses, and leading decimal points.
    s = s.lstrip("'`\"·•‘’“”~_,").rstrip("'`\"·•‘’“”~_,.").strip()
    if not s:
        return None
    exact = parse_money_value(s)
    if exact is not None:
        return exact
    # Handle thousands/decimal dot-comma swaps (e.g. '2.113.35', '7.044.34', '2,113,35', '2 113.35').
    m_grp = _VISION_SEP_GROUPED_RE.match(s)
    if m_grp:
        raw_int = re.sub(r"[.,\s]", "", m_grp.group("int"))
        try:
            val = float(f"{raw_int}.{m_grp.group('frac')}")
        except ValueError:
            return None
        if math.isfinite(val):
            return -val if m_grp.group("neg") == "-" else val
    # Handle comma read in place of decimal dot on 1-3 digit amounts (e.g. '124,50' -> 124.50).
    m_dc = _VISION_DECIMAL_COMMA_RE.match(s)
    if m_dc:
        try:
            val = float(f"{m_dc.group('int')}.{m_dc.group('frac')}")
        except ValueError:
            return None
        if math.isfinite(val):
            return -val if m_dc.group("neg") == "-" else val
    # Handle faint decimal dot read as space (e.g. '249 00' -> 249.00, '123 50' -> 123.50).
    m_sp = _VISION_SPACE_DEC_RE.match(s)
    if m_sp:
        raw_int = re.sub(r"[.,\s]", "", m_sp.group("int"))
        try:
            val = float(f"{raw_int}.{m_sp.group('frac')}")
        except ValueError:
            return None
        if math.isfinite(val):
            return -val if m_sp.group("neg") == "-" else val
    if not allow_implied_cents:
        return None
    # Handle faint decimal dot omitted entirely (e.g. '24321' -> 243.21, '3749' -> 37.49, '2,85392' -> 2853.92)
    # strictly when sibling tokens in the same right-hand column confirm 2-decimal accounting format.
    if "," in s or "." in s:
        m_c = _VISION_COMMA_NODOT_RE.match(s)
        if m_c:
            head = re.sub(r"[.,]", "", m_c.group("head"))
            try:
                val = float(f"{head}.{m_c.group('tail')}")
            except ValueError:
                return None
            if math.isfinite(val):
                return -val if m_c.group("neg") == "-" else val
    m_nd = _VISION_MISSING_DOT_RE.match(s)
    if m_nd:
        digits = re.sub(r"[.,]", "", m_nd.group("digits"))
        if len(digits) >= 4:
            try:
                val = float(f"{digits[:-2]}.{digits[-2:]}")
            except ValueError:
                return None
            if math.isfinite(val):
                return -val if m_nd.group("neg") == "-" else val
    return None


def _format_money(val: float) -> str:
    return f"{val:,.2f}"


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
    stripped = _HTML_TABLE_BLOCK_RE.sub("\n", text)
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


def _is_space_date_token(cell: str) -> bool:
    """Return True for a bounded single-line space-separated `MM DD` posting date (`01..12`, `01..31`)."""
    s = cell.strip()
    return bool(s and _SPACE_DATE_TOKEN_RE.match(s))


def _is_voucher_or_code(cell: str) -> bool:
    s = cell.strip()
    if not s:
        return False
    return bool(_VOUCHER_CODE_RE.match(s) or _SHORT_CODE_RE.match(s))


def _has_space_date_detail_companion(row: Sequence[str], n_cols: int) -> bool:
    """Return True when a row starting with `MM DD` also carries a real voucher, service date, or ledger short code."""
    c1 = row[1].strip() if n_cols > 1 else ""
    c2 = row[2].strip() if n_cols > 2 else ""
    if _VOUCHER_CODE_RE.match(c1) or _VOUCHER_CODE_RE.match(c2):
        return True
    if any(_is_date_token(c) for c in row[1:]):
        return True
    if _ALNUM_SHORT_CODE_RE.match(c1) and any(c.strip() for c in row[2:]):
        return True
    if not c1 and _ALNUM_SHORT_CODE_RE.match(c2) and any(c.strip() for c in row[3:]):
        return True
    return False


def _row_is_data_like_header(row: Sequence[str]) -> bool:
    """Return True when a `<thead>` row actually contains ledger data/amounts rather than column titles."""
    money_cnt = sum(1 for c in row if _cell_money_sum(c) is not None)
    date_cnt = sum(1 for c in row if _is_date_token(c))
    if row and _is_space_date_token(row[0]) and _row_is_detail_signature(row, len(row)):
        date_cnt += 1
    return money_cnt >= 1 or date_cnt >= 2


def _row_has_total_label(row: Sequence[str]) -> bool:
    return any(bool(_TOTAL_KEYWORD_RE.search(c)) for c in row if c)


def _is_column_header_row(row: Sequence[str]) -> bool:
    """Return True when a multi-column row matches a column header (initial or repeated mid-table)."""
    non_empty = [c.strip() for c in row if c.strip()]
    if len(non_empty) < 2:
        return False
    if any(
        _cell_money_sum(c) is not None
        or _extract_inline_money(c) is not None
        or _is_date_token(c)
        or _is_space_date_token(c)
        or _VOUCHER_CODE_RE.match(c)
        for c in non_empty
    ):
        return False
    if not any(_NON_MONEY_HEADER_RE.search(c) for c in non_empty[:-1]):
        return False
    last = non_empty[-1]
    if last.endswith(":"):
        return False
    return bool(_MONEY_HEADER_RE.search(last) or _TOTAL_COLUMN_HEADER_RE.match(last))


def _is_footnote_row(row: Sequence[str]) -> bool:
    """Return True when a row is a prose footnote/note line (e.g. `Note: Totals may not add due to rounding.`)."""
    non_empty = [c.strip() for c in row if c.strip()]
    if not non_empty:
        return False
    if any(_cell_money_sum(c) is not None for c in non_empty):
        return False
    return bool(_FOOTNOTE_ROW_RE.match(non_empty[0]))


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
        if _is_voucher_or_code(c1) or _is_voucher_or_code(c2) or any(c.strip() for c in row[1:-1]):
            return True
    if _is_space_date_token(c0) and _has_space_date_detail_companion(row, n_cols):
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
    if _is_date_token(c0) or _VOUCHER_CODE_RE.match(c0) or _cell_money_sum(c0) is not None:
        return False
    if _TOTAL_KEYWORD_RE.search(c0):
        return False
    alpha_cnt = sum(1 for ch in c0 if ch.isalpha())
    digit_cnt = sum(1 for ch in c0 if ch.isdigit())
    if alpha_cnt < 3 or digit_cnt > alpha_cnt // 2:
        return False
    if row[1].strip() or row[2].strip():
        return False
    return True


def _is_inline_summary_group_row(
    data_rows: Sequence[tuple[str, ...]],
    local_i: int,
    money_cols: Sequence[int],
) -> bool:
    """Return True when a heading-shaped row is part of a multi-column summary block.

    Supports both:
    1. Inline group + category start row: `PERSONNEL | | | | PERSONNEL COMPENSATION | 4,945,319.07 | 2,518,063.60`
       followed directly by `| | | | PERSONNEL BENEFITS | 464.31 | 0.00`.
    2. Left-aligned multi-row summary block: consecutive rows with `[LABEL, '', ..., '', YTD, QTD]`
       (all interior cells blank between col 0 and `money_cols[0]`, >= 2 money columns, zero dates).
    """
    row = data_rows[local_i]
    if any(_is_date_token(c) for c in row[1:] if c):
        return False
    row_money_cols = [ci for ci in money_cols if _cell_money_sum(row[ci]) is not None]
    if len(row_money_cols) < 2:
        return False

    # Case 1: Inline group header followed by an indented summary row with identical money columns.
    if local_i + 1 < len(data_rows):
        nxt = data_rows[local_i + 1]
        if not nxt[0].strip():
            nxt_money_cols = [ci for ci in money_cols if _cell_money_sum(nxt[ci]) is not None]
            if nxt_money_cols == row_money_cols:
                return True

    # Case 2: Left-aligned summary table block embedded inside a combined ledger (e.g. col 0 = category,
    # blank interior columns, >= 2 aligned money columns matching an adjacent sibling summary/total row).
    first_money_col = row_money_cols[0]
    if first_money_col >= 1 and all(not c.strip() for c in row[1:first_money_col]):
        for adj_i in (local_i - 1, local_i + 1):
            if 0 <= adj_i < len(data_rows):
                adj = data_rows[adj_i]
                if any(_is_date_token(c) for c in adj if c):
                    continue
                adj_money_cols = [ci for ci in money_cols if _cell_money_sum(adj[ci]) is not None]
                if adj_money_cols == row_money_cols and all(not c.strip() for c in adj[1:first_money_col]):
                    return True
    return False


def _detect_header_money_columns(header_rows: Sequence[Sequence[str]], n_cols: int) -> list[int]:
    """Identify columns explicitly titled as monetary fields in `header_rows`."""
    if not header_rows:
        return []
    cols: list[int] = []
    for ci in range(n_cols):
        joined = " ".join(hr[ci].strip() for hr in header_rows if ci < len(hr) and hr[ci].strip())
        if not joined:
            continue
        if _MONEY_HEADER_RE.search(joined) and not _NON_MONEY_HEADER_RE.search(joined):
            cols.append(ci)
    return cols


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
                if _cell_money_sum(c) is not None:
                    counts[ci] += 1
    money_cols: list[int] = []
    for ci in range(n_cols):
        if counts[ci] >= 3 or (counts[ci] >= 2 and counts[ci] * 2 >= max(1, non_empty[ci])):
            money_cols.append(ci)
    if not money_cols:
        # Handle single-section truncated tables where every detail row lost its amount column
        # and only a printed TOTAL/SUBTOTAL row retains a monetary cell.
        for r in rows[start_idx:]:
            if _row_has_total_label(r):
                for ci, c in enumerate(r):
                    if _cell_money_sum(c) is not None and ci not in money_cols:
                        money_cols.append(ci)
        money_cols.sort()
    return money_cols


def _extract_header_and_data_start(table: ParsedTable) -> tuple[list[tuple[str, ...]], int]:
    """Split table rows into header rows (excluding data-like `<thead>` rows) and body start index."""
    rows = table.rows
    header_rows: list[tuple[str, ...]] = []
    data_start = 0
    for ri in range(min(table.header_row_count, len(rows))):
        if _row_is_data_like_header(rows[ri]):
            break
        header_rows.append(rows[ri])
        data_start = ri + 1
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
    return header_rows, data_start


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

    header_rows, data_start = _extract_header_and_data_start(table)

    data_rows = rows[data_start:]
    if not data_rows:
        return issues, 0, 0

    detail_flags = [_row_is_detail_signature(r, n_cols) for r in data_rows]
    detail_count = sum(1 for f in detail_flags if f)
    is_detail_ledger = detail_count >= 3 and n_cols >= 4

    money_cols = _detect_money_columns(rows, data_start)
    header_declared_money_only = False
    if not money_cols:
        header_money_cols = _detect_header_money_columns(header_rows, n_cols)
        if header_money_cols and is_detail_ledger:
            # All detail rows dropped their rightmost amount column despite explicit monetary
            # column header(s); keep auditing so truncation is flagged & recoverable via Vision.
            money_cols = header_money_cols
            header_declared_money_only = True
        else:
            return issues, 0, 0

    inline_summary_flags = [
        _is_inline_summary_group_row(data_rows, i, money_cols) for i in range(len(data_rows))
    ]

    # 1 & 2. Heading-with-amount and detail-missing-amount checks (detail ledgers).
    if is_detail_ledger:
        detail_with_amt = sum(
            1
            for r, is_d in zip(data_rows, detail_flags)
            if is_d and any(_cell_money_sum(r[ci]) is not None for ci in money_cols)
        )
        has_any_total_amt = any(
            _row_has_total_label(r)
            and (
                any(_cell_money_sum(c) is not None for c in r)
                or any(_extract_inline_money(c) is not None for c in r)
            )
            for r in data_rows
        )
        # In any financial detail ledger (at least 2 priced detail rows, a priced subtotal row,
        # OR explicit monetary column header(s) when every detail row lost its amount column),
        # every structured detail row must carry an amount!
        check_missing_detail_amts = bool(detail_with_amt >= 2 or has_any_total_amt or header_declared_money_only)

        first_money_col = money_cols[0]

        def _is_blank_left_priced_child(cand_row: Sequence[str]) -> bool:
            if _row_has_total_label(cand_row):
                return False
            if first_money_col < 2:
                return False
            if any(c.strip() for c in cand_row[: first_money_col - 1]):
                return False
            if not cand_row[first_money_col - 1].strip():
                return False
            return any(_cell_money_sum(cand_row[ci]) is not None for ci in money_cols)

        def _first_populated_money_col(cand_row: Sequence[str]) -> tuple[int, float] | None:
            for ci in reversed(money_cols):
                v = _cell_money_sum(cand_row[ci])
                if v is not None:
                    return ci, v
            return None

        def _section_balances_to_total(start_local_i: int, col_idx: int, prefix_sum: float) -> bool:
            """Return True when the enclosing section closes with an explicit TOTAL row matching its priced items."""
            running = prefix_sum
            for scan_i in range(start_local_i + 1, len(data_rows)):
                scan_row = data_rows[scan_i]
                if all(not c.strip() for c in scan_row):
                    return False
                if _row_is_section_heading_candidate(scan_row, is_detail_ledger=True) and not inline_summary_flags[scan_i]:
                    return False
                if _row_has_total_label(scan_row):
                    tot_val = parse_money_value(scan_row[col_idx])
                    if tot_val is None:
                        for t_ci in range(n_cols - 1, -1, -1):
                            tot_val = _extract_inline_money(scan_row[t_ci])
                            if tot_val is not None:
                                break
                    return tot_val is not None and abs(running - tot_val) <= float(tolerance)
                v_scan = _cell_money_sum(scan_row[col_idx])
                if v_scan is not None:
                    running += v_scan
            return False

        run_sec_sums: dict[int, float] = {ci: 0.0 for ci in money_cols}
        run_sec_cnts: dict[int, int] = {ci: 0 for ci in money_cols}

        def _reset_run_sec() -> None:
            for ci in money_cols:
                run_sec_sums[ci] = 0.0
                run_sec_cnts[ci] = 0

        for local_i, row in enumerate(data_rows):
            abs_i = data_start + local_i
            if all(not c.strip() for c in row) or _row_has_total_label(row):
                _reset_run_sec()
                continue
            if _row_is_section_heading_candidate(row, is_detail_ledger=True) and not inline_summary_flags[local_i]:
                _reset_run_sec()
                right_has_total = any(_TOTAL_KEYWORD_RE.search(c) for c in row[1:] if c)
                right_amounts = [
                    v
                    for ci in money_cols
                    if (v := _cell_money_sum(row[ci])) is not None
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
            elif detail_flags[local_i] and check_missing_detail_amts:
                row_col_vals = [
                    (ci, v)
                    for ci in money_cols
                    if (v := _cell_money_sum(row[ci])) is not None
                ]
                if row_col_vals:
                    for ci, v in row_col_vals:
                        run_sec_sums[ci] += v
                        run_sec_cnts[ci] += 1
                else:
                    # Multi-line itemized parent rows (e.g. travel voucher itinerary header with empty
                    # amount cell followed immediately by blank-left priced child lines) are intentionally blank.
                    is_multiline_parent = False
                    if (
                        all(not row[ci].strip() for ci in money_cols)
                        and local_i + 1 < len(data_rows)
                        and _is_blank_left_priced_child(data_rows[local_i + 1])
                    ):
                        if local_i + 2 < len(data_rows) and _is_blank_left_priced_child(data_rows[local_i + 2]):
                            is_multiline_parent = True
                        else:
                            nxt_pop = _first_populated_money_col(data_rows[local_i + 1])
                            if nxt_pop is not None:
                                nxt_ci, nxt_amt = nxt_pop
                                col_sum = run_sec_sums[nxt_ci]
                                col_cnt = run_sec_cnts[nxt_ci]
                                if _section_balances_to_total(local_i, nxt_ci, col_sum):
                                    is_multiline_parent = True
                                else:
                                    looks_like_subtotal = bool(
                                        col_cnt >= 1
                                        and (
                                            abs(nxt_amt - col_sum) <= float(tolerance)
                                            or (col_sum > 0.0 and nxt_amt >= col_sum - float(tolerance))
                                            or (col_sum < 0.0 and nxt_amt <= col_sum + float(tolerance))
                                        )
                                    )
                                    is_multiline_parent = not looks_like_subtotal
                    if not is_multiline_parent:
                        issues.append(
                            TableAlignmentIssue(
                                kind="detail_missing_amount",
                                table_index=table_index,
                                row_index=abs_i,
                                message="Structured detail row has empty amount column",
                                row_preview=_row_preview(row),
                            )
                        )
            else:
                for ci in money_cols:
                    v_ci = _cell_money_sum(row[ci])
                    if v_ci is not None:
                        run_sec_sums[ci] += v_ci
                        run_sec_cnts[ci] += 1

    # 3. Vertical subtotal check: sum(preceding section rows) == printed TOTAL/SUBTOTAL row.
    section_rows_money: list[dict[int, float]] = []
    section_rows_rightmost: list[float] = []
    section_data_row_count = 0
    section_started_cleanly = bool(header_rows)
    prev_was_total = False
    prior_data_rows = 0
    prior_subtotal_rows = 0
    after_fresh_empty_heading = False

    for local_i, row in enumerate(data_rows):
        abs_i = data_start + local_i
        is_blank_row = all(not c.strip() for c in row)
        if is_blank_row:
            section_rows_money.clear()
            section_rows_rightmost.clear()
            section_data_row_count = 0
            section_started_cleanly = True
            prev_was_total = False
            continue

        if _is_column_header_row(row) or _is_footnote_row(row):
            continue

        has_total = _row_has_total_label(row)
        is_heading_cand = (
            _row_is_section_heading_candidate(row, is_detail_ledger=is_detail_ledger)
            and not inline_summary_flags[local_i]
        )
        is_summary_heading = (
            not is_detail_ledger
            and not has_total
            and bool(row[0].strip())
            and not any(_cell_money_sum(row[ci]) is not None for ci in money_cols)
            and all(not c.strip() for c in row[1:])
        )

        if (is_heading_cand or is_summary_heading) and not has_total:
            section_rows_money.clear()
            section_rows_rightmost.clear()
            section_data_row_count = 0
            section_started_cleanly = _CONTINUATION_HEADING_RE.search(row[0].strip()) is None
            prev_was_total = False
            after_fresh_empty_heading = section_started_cleanly
            continue

        if has_total:
            row_col_amts: dict[int, float] = {}
            for ci, c in enumerate(row):
                v = parse_money_value(c)
                if v is not None:
                    row_col_amts[ci] = v
            if not row_col_amts:
                for ci in range(n_cols - 1, -1, -1):
                    v = _extract_inline_money(row[ci])
                    if v is not None:
                        row_col_amts[ci] = v
                        break

            if not row_col_amts:
                has_prior_rows_for_total = section_data_row_count >= 1 or (
                    not after_fresh_empty_heading and (prior_data_rows >= 1 or prior_subtotal_rows >= 1)
                )
                if has_prior_rows_for_total:
                    issues.append(
                        TableAlignmentIssue(
                            kind="subtotal_mismatch",
                            table_index=table_index,
                            row_index=abs_i,
                            message="Total row is missing a printed amount",
                            expected=(
                                round(sum(section_rows_rightmost), 2)
                                if section_rows_rightmost
                                else None
                            ),
                            actual=None,
                            row_preview=_row_preview(row),
                        )
                    )
                    prior_subtotal_rows += 1
                after_fresh_empty_heading = False
                section_rows_money.clear()
                section_rows_rightmost.clear()
                section_data_row_count = 0
                section_started_cleanly = True
                prev_was_total = True
                continue

            if not prev_was_total and section_data_row_count >= 2:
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

            prior_subtotal_rows += 1
            after_fresh_empty_heading = False
            section_rows_money.clear()
            section_rows_rightmost.clear()
            section_data_row_count = 0
            section_started_cleanly = True
            prev_was_total = True
            continue

        row_amts: dict[int, float] = {}
        for ci in money_cols:
            v = _cell_money_sum(row[ci])
            if v is not None:
                row_amts[ci] = v
        if row_amts:
            section_rows_money.append(row_amts)
            section_rows_rightmost.append(row_amts[max(row_amts)])
            section_data_row_count += 1
            prior_data_rows += 1
            after_fresh_empty_heading = False
            prev_was_total = False
        elif detail_flags[local_i]:
            # Count structured detail rows even when their amount cell was dropped so a nonzero
            # printed section TOTAL still detects `sum=0.00 != printed`.
            section_data_row_count += 1
            prior_data_rows += 1
            after_fresh_empty_heading = False
            prev_was_total = False

    # 4. Horizontal accounting-balance check (`opening + sum(adjustments/net) == closing`).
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


def _detect_vertical_split_issues(tables: Sequence[ParsedTable]) -> list[TableAlignmentIssue]:
    """Detect vertically split side-by-side HTML financial tables across a page's parsed tables.

    Triggers strictly when a page has >= 2 HTML tables where:
      - a wide multi-row detail table (`>= 4` cols, `>= 4` data rows, `>= 3` structured detail rows)
        has `>= 3` and `>= 50%` of its detail rows missing monetary amounts, AND
      - a subsequent right-half HTML fragment carries `>= 2` non-total monetary amount rows:
          * narrow slice (`1..3` cols, `0` structured detail rows), OR
          * symmetric 4-col right slice (`n_cols == 4`, zero voucher codes, no standalone
            payee/vendor/voucher header, and `>= 2` non-total money rows starting with a
            service-date pair `[START, END, DESC, AMOUNT]` or a blank leading column).
    """
    html_entries: list[tuple[int, ParsedTable]] = [
        (idx, tbl)
        for idx, tbl in enumerate(tables)
        if tbl.source_format == "html" and len(tbl.rows) >= 2 and len(tbl.rows[0]) >= 1
    ]
    if len(html_entries) < 2:
        return []

    left_candidates: list[tuple[int, ParsedTable, int, int, int]] = []
    right_candidates: list[tuple[int, ParsedTable, int]] = []

    for idx, tbl in html_entries:
        rows = tbl.rows
        n_cols = len(rows[0])
        data_start = 0
        for ri in range(min(tbl.header_row_count, len(rows))):
            if _row_is_data_like_header(rows[ri]):
                break
            data_start = ri + 1
        data_rows = rows[data_start:]
        if len(data_rows) < 2:
            continue

        detail_flags = [_row_is_detail_signature(r, n_cols) for r in data_rows]
        detail_count = sum(1 for f in detail_flags if f)

        if n_cols >= 4 and len(data_rows) >= 4 and detail_count >= 3:
            def _is_parent_followed_by_priced_child(li: int) -> bool:
                r = data_rows[li]
                if r[-1].strip() or li + 1 >= len(data_rows):
                    return False
                nxt = data_rows[li + 1]
                return (
                    (not _row_has_total_label(nxt))
                    and all(not c.strip() for c in nxt[: max(2, n_cols - 2)])
                    and bool(nxt[-2].strip())
                    and _cell_money_sum(nxt[-1]) is not None
                )

            missing_indices = [
                li
                for li, (r, is_d) in enumerate(zip(data_rows, detail_flags))
                if is_d
                and not any(_cell_money_sum(c) is not None for c in r)
                and not _is_parent_followed_by_priced_child(li)
            ]
            detail_missing = len(missing_indices)
            if detail_missing >= 3 and (detail_missing * 2) >= detail_count:
                first_miss_abs = data_start + missing_indices[0]
                left_candidates.append((idx, tbl, first_miss_abs, detail_missing, detail_count))
                continue

        if 1 <= n_cols <= 3 and detail_count == 0:
            non_total_money_rows = sum(
                1
                for r in data_rows
                if (not _row_has_total_label(r)) and any(_cell_money_sum(c) is not None for c in r)
            )
            if non_total_money_rows >= 2:
                right_candidates.append((idx, tbl, non_total_money_rows))
        elif n_cols == 4:
            # Skip date tokens (including hyphenated/ISO dates like '01-01-25' or '2025-01-01')
            # and check only leading identifier columns 0..1 so description codes in col 2 do not veto.
            has_voucher_col = any(
                _VOUCHER_CODE_RE.match(r[ci].strip())
                for r in data_rows
                for ci in range(2)
                if r[ci].strip() and not _is_date_token(r[ci])
            )
            hdr_rows_check = list(rows[:data_start]) + ([rows[0]] if data_start == 0 and rows else [])
            hdr_blob = " ".join(" ".join(hr) for hr in hdr_rows_check)
            has_standalone_hdr = bool(re.search(r"\b(?:payee|vendor|voucher)\b", hdr_blob, re.IGNORECASE))
            if not has_voucher_col and not has_standalone_hdr:
                date_pair_money_rows = sum(
                    1
                    for r in data_rows
                    if (not _row_has_total_label(r))
                    and _is_date_token(r[0])
                    and _is_date_token(r[1])
                    and _cell_money_sum(r[3]) is not None
                )
                blank_lead_money_rows = sum(
                    1
                    for r in data_rows
                    if (not _row_has_total_label(r))
                    and (not r[0].strip())
                    and (not r[1].strip())
                    and _cell_money_sum(r[3]) is not None
                )
                if date_pair_money_rows >= 2 or (detail_count == 0 and blank_lead_money_rows >= 2):
                    non_total_money_rows = sum(
                        1
                        for r in data_rows
                        if (not _row_has_total_label(r)) and any(_cell_money_sum(c) is not None for c in r)
                    )
                    if non_total_money_rows >= 2:
                        right_candidates.append((idx, tbl, non_total_money_rows))

    if not left_candidates or not right_candidates:
        return []

    issues: list[TableAlignmentIssue] = []
    for l_idx, l_tbl, first_miss_abs, detail_missing, detail_count in left_candidates:
        trailing_rights = [(r_idx, r_tbl, r_m) for r_idx, r_tbl, r_m in right_candidates if r_idx > l_idx]
        if not trailing_rights:
            continue
        r_indices = [r_idx for r_idx, _, _ in trailing_rights]
        r_money_total = sum(r_m for _, _, r_m in trailing_rights)
        issues.append(
            TableAlignmentIssue(
                kind="vertical_table_split",
                table_index=l_idx,
                row_index=first_miss_abs,
                message=(
                    f"Vertically split HTML table: table {l_idx} ({len(l_tbl.rows[0])} cols) has "
                    f"{detail_missing}/{detail_count} detail rows missing amounts followed by "
                    f"{len(trailing_rights)} right-half monetary fragment(s) {r_indices} ({r_money_total} amount rows)"
                ),
                row_preview=_row_preview(l_tbl.rows[first_miss_abs]),
            )
        )
    return issues


def _to_cents(val: float) -> int:
    return int(round(float(val) * 100.0))


def _alpha_anchor_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", str(text or "").lower())
        if any("a" <= ch <= "z" for ch in tok)
    }


def _extract_row_vouchers(cells: Sequence[str]) -> list[str]:
    """Return ordered unique non-date voucher tokens from a slice of table cells."""
    out: list[str] = []
    seen: set[str] = set()
    for cell in cells:
        for ln in _split_cell_lines(cell):
            for tok in ln.split():
                s = tok.strip()
                if (
                    s
                    and _VOUCHER_CODE_RE.match(s)
                    and (any(ch.isalpha() for ch in s) or len(s) >= 6)
                    and not _is_date_token(s)
                    and parse_money_value(s) is None
                ):
                    key = s.lower()
                    if key not in seen:
                        seen.add(key)
                        out.append(key)
    return out


def _cell_distinct_voucher_lines(cell: str) -> list[str]:
    """Return ordered unique non-date voucher IDs when a cell contains only stacked/merged voucher codes."""
    lines = _split_cell_lines(cell)
    if not lines:
        return []
    line_vouchers: list[str] = []
    line_seen: set[str] = set()
    for ln in lines:
        s = ln.strip()
        if (
            s
            and _VOUCHER_CODE_RE.match(s)
            and (any(ch.isalpha() for ch in s) or len(s) >= 6)
            and not _is_date_token(s)
            and parse_money_value(s) is None
        ):
            key = s.lower()
            if key not in line_seen:
                line_seen.add(key)
                line_vouchers.append(s)
    if len(line_vouchers) >= 2:
        return line_vouchers

    # `canonicalize_markdown` can collapse `<br>` separators into spaces inside rendered cells;
    # detect merged voucher codes if every whitespace token in the cell is a valid voucher ID.
    words = [tok.strip() for ln in lines for tok in ln.split() if tok.strip()]
    if len(words) < 2:
        return []
    word_vouchers: list[str] = []
    word_seen: set[str] = set()
    for w in words:
        if not (
            _VOUCHER_CODE_RE.match(w)
            and (any(ch.isalpha() for ch in w) or len(w) >= 6)
            and not _is_date_token(w)
            and parse_money_value(w) is None
        ):
            return []
        key = w.lower()
        if key not in word_seen:
            word_seen.add(key)
            word_vouchers.append(w)
    return word_vouchers if len(word_vouchers) >= 2 else []


def _score_vision_band_for_row(
    row_vouchers: Sequence[str],
    row_dates: Sequence[str],
    row_toks: set[str],
    blob: str,
    btoks: set[str],
    bvouch: set[str],
) -> tuple[float, bool, int] | None:
    """Score non-money row overlap against a Vision band, returning None on voucher ID conflict."""
    score = 0.0
    has_voucher = False
    for rv in row_vouchers:
        if rv in blob:
            score += 12.0
            has_voucher = True
        elif _fuzzy_voucher_in_tokens(rv, btoks):
            score += 9.5
            has_voucher = True
    if row_vouchers and bvouch and not has_voucher:
        return None
    for rd in row_dates:
        if rd in blob:
            score += 2.5
    tok_hits = len(row_toks & btoks)
    score += float(tok_hits)
    return score, has_voucher, tok_hits


def _anchor_row_to_vision_band(
    row_vouchers: Sequence[str],
    row_dates: Sequence[str],
    row_toks: set[str],
    band_blobs: Sequence[str],
    band_tokens: Sequence[set[str]],
    band_vouchers: Sequence[set[str]],
) -> int | None:
    """Match a row using strictly non-money anchor signals to a unique Vision horizontal band."""
    if not row_vouchers and not row_dates and len(row_toks) < 2:
        return None
    best_bi: int | None = None
    best_score = 0.0
    second_score = 0.0
    best_has_voucher = False
    best_tok_hits = 0

    for bi, blob in enumerate(band_blobs):
        scored = _score_vision_band_for_row(
            row_vouchers, row_dates, row_toks, blob, band_tokens[bi], band_vouchers[bi]
        )
        if scored is None:
            continue
        score, has_voucher, tok_hits = scored
        if score > best_score:
            second_score = best_score
            best_score = score
            best_bi = bi
            best_has_voucher = has_voucher
            best_tok_hits = tok_hits
        elif score > second_score:
            second_score = score

    if best_bi is None:
        return None
    if not best_has_voucher and best_tok_hits < 2:
        return None
    if best_score < 2.0 or (best_score - second_score) <= 0.5:
        return None
    return best_bi


def _find_key_amount_band(
    row_amt: float,
    row_vouchers: Sequence[str],
    row_dates: Sequence[str],
    row_toks: set[str],
    band_blobs: Sequence[str],
    band_tokens: Sequence[set[str]],
    band_vouchers: Sequence[set[str]],
    band_amts: Sequence[Sequence[float]],
    *,
    tolerance: float,
) -> int | None:
    """Locate the unique Vision band holding a row's key identifiers and exact rendered amount."""
    tol = float(tolerance)
    best_bi: int | None = None
    best_score = -1.0
    second_score = -1.0

    for bi, amts in enumerate(band_amts):
        if not any(abs(row_amt - va) <= tol for va in amts):
            continue
        scored = _score_vision_band_for_row(
            row_vouchers, row_dates, row_toks, band_blobs[bi], band_tokens[bi], band_vouchers[bi]
        )
        if scored is None:
            continue
        score, has_voucher, tok_hits = scored
        if not has_voucher and not row_dates and tok_hits < 1:
            continue
        if score > best_score:
            second_score = best_score
            best_score = score
            best_bi = bi
        elif score > second_score:
            second_score = score

    if best_bi is None or best_score < 1.0:
        return None
    if second_score >= 0.0 and (best_score - second_score) <= 0.5:
        return None
    return best_bi


def _detect_row_alignment_drift_issues(
    tables: Sequence[ParsedTable],
    *,
    vision_lines: Sequence[OCRLine] | None = None,
    line_rotation_cw: int = 0,
    tolerance: float = 0.02,
) -> list[TableAlignmentIssue]:
    """Detect silent vertical row-alignment drift, merged categories, and duplicated/dropped amounts."""
    if not tables:
        return []

    bands: list[list[OCRLine]] = (
        _cluster_vision_bands(vision_lines, line_rotation_cw=line_rotation_cw)
        if vision_lines
        else []
    )
    band_blobs = [" ".join(ln.text for ln in b).lower() for b in bands]
    band_tokens = [_norm_anchor_tokens(blob) for blob in band_blobs]
    band_vouchers = [
        {
            t
            for t in re.findall(r"[a-z0-9_-]+", blob)
            if _VOUCHER_CODE_RE.match(t)
            and (any("a" <= ch <= "z" for ch in t) or len(t) >= 6)
            and not _is_date_token(t)
        }
        for blob in band_blobs
    ]

    tol = float(tolerance)
    issues: list[TableAlignmentIssue] = []

    for ti, tbl in enumerate(tables):
        rows = tbl.rows
        if len(rows) < 2:
            continue
        n_cols = len(rows[0])
        if n_cols < 2:
            continue

        _, data_start = _extract_header_and_data_start(tbl)
        data_rows = rows[data_start:]
        if len(data_rows) < 2:
            continue

        money_cols = _detect_money_columns(rows, data_start)
        if not money_cols:
            continue

        detail_flags = [_row_is_detail_signature(r, n_cols) for r in data_rows]
        is_detail_ledger = sum(1 for f in detail_flags if f) >= 3 and n_cols >= 4
        inline_summary_flags = [
            _is_inline_summary_group_row(data_rows, i, money_cols) for i in range(len(data_rows))
        ]
        is_body = [
            not all(not c.strip() for c in r)
            and not _row_has_total_label(r)
            and not (_row_is_section_heading_candidate(r, is_detail_ledger=is_detail_ledger) and not inline_summary_flags[li])
            for li, r in enumerate(data_rows)
        ]

        active_money_cols = [
            ci
            for ci in money_cols
            if sum(1 for li, r in enumerate(data_rows) if is_body[li] and _cell_money_sum(r[ci]) is not None) >= 2
        ]
        amt_col = active_money_cols[-1] if active_money_cols else money_cols[-1]
        money_col_set = set(money_cols)
        flagged_rows: set[tuple[int, int]] = set()

        def _emit_row_issue(abs_row_i: int, message: str, row: Sequence[str], *, expected: float | None = None, actual: float | None = None) -> None:
            key = (ti, abs_row_i)
            if key in flagged_rows:
                return
            flagged_rows.add(key)
            issues.append(
                TableAlignmentIssue(
                    kind="row_alignment_drift",
                    table_index=ti,
                    row_index=abs_row_i,
                    message=message,
                    expected=expected,
                    actual=actual,
                    row_preview=_row_preview(row),
                )
            )

        # Check 1: Pure-text merged voucher lines paired with a single rendered amount.
        for li, row in enumerate(data_rows):
            if not is_body[li]:
                continue
            if len(parse_cell_money_values(row[amt_col])) != 1:
                continue
            if any(len(parse_cell_money_values(row[ci])) >= 2 for ci in money_cols if ci != amt_col):
                continue
            for ci in range(n_cols):
                if ci in money_col_set:
                    continue
                v_lines = _cell_distinct_voucher_lines(row[ci])
                if len(v_lines) >= 2:
                    _emit_row_issue(
                        data_start + li,
                        f"Merged voucher lines ({', '.join(v_lines[:3])}) paired with a single amount cell",
                        row,
                    )
                    break

        if not bands:
            continue

        priced_body_cnt = sum(
            1 for li, r in enumerate(data_rows) if is_body[li] and bool(parse_cell_money_values(r[amt_col]))
        )
        if priced_body_cnt < 2:
            continue

        x_min = 0.50 if n_cols <= 3 else 0.60
        band_tok_amts: list[list[tuple[float, float]]] = []
        for b in bands:
            items: list[tuple[float, float]] = []
            for ln in b:
                if ln.box.x0 < x_min:
                    continue
                val = _parse_vision_money_token(ln.text, allow_implied_cents=False)
                if val is not None:
                    items.append((float(ln.box.x0), float(val)))
            band_tok_amts.append(items)

        band_amts = [[v for _, v in items] for items in band_tok_amts]
        band_right_money = [items[-1][1] if items else None for items in band_tok_amts]

        anchored_rows: list[tuple[int, int, float]] = []

        for li, row in enumerate(data_rows):
            if not is_body[li]:
                continue
            row_amts = parse_cell_money_values(row[amt_col])
            if len(row_amts) != 1:
                continue
            row_amt = float(row_amts[0])
            non_money_cells = [row[ci] for ci in range(n_cols) if ci not in money_col_set]
            row_vouchers = _extract_row_vouchers(non_money_cells)
            row_dates = [
                ln.strip().lower()
                for c in non_money_cells
                for ln in _split_cell_lines(c)
                if _is_date_token(ln)
            ]
            row_toks = _norm_anchor_tokens(" ".join(non_money_cells))

            # Check 2: Matched-band amount disagreement using strictly non-money row anchors.
            matched_bi = _anchor_row_to_vision_band(
                row_vouchers,
                row_dates,
                row_toks,
                band_blobs,
                band_tokens,
                band_vouchers,
            )
            if matched_bi is not None:
                anchored_rows.append((li, matched_bi, row_amt))
                vis_right = band_right_money[matched_bi]
                if band_amts[matched_bi]:
                    row_matches_any_vis = any(abs(row_amt - va) <= tol for va in band_amts[matched_bi])
                    vis_matches_other_col = vis_right is not None and any(
                        (_cell_money_sum(row[ci]) is not None)
                        and abs(float(_cell_money_sum(row[ci])) - vis_right) <= tol
                        for ci in money_cols
                    )
                    if not row_matches_any_vis and not vis_matches_other_col:
                        _emit_row_issue(
                            data_start + li,
                            (
                                f"Rendered amount {row_amt:.2f} disagrees with anchored Vision band "
                                f"amount {vis_right:.2f}"
                                if vis_right is not None
                                else "Rendered amount disagrees with anchored Vision band"
                            ),
                            row,
                            expected=vis_right,
                            actual=row_amt,
                        )
                        continue

            # Check 3: Split-column vertical sync drift (line-1 description anchored to a different Vision band).
            key_bi = _find_key_amount_band(
                row_amt,
                row_vouchers,
                row_dates,
                row_toks,
                band_blobs,
                band_tokens,
                band_vouchers,
                band_amts,
                tolerance=tol,
            )
            if key_bi is None:
                continue
            if matched_bi is None:
                anchored_rows.append((li, key_bi, row_amt))

            for ci in range(n_cols):
                if ci in money_col_set:
                    continue
                c = row[ci].strip()
                if not c or _is_date_token(c) or _is_voucher_or_code(c):
                    continue
                lines = _split_cell_lines(c)
                if not lines:
                    continue
                first_toks = _alpha_anchor_tokens(lines[0])
                if len(first_toks) < 2:
                    continue
                # Inspect tokens not present on the anchored key/amount band: handles both raw `<br>`
                # line-1 splits and `canonicalize_markdown()` space-flattened continuation prefixes.
                orphan_toks = first_toks - band_tokens[key_bi]
                if len(orphan_toks) < 2:
                    continue

                best_desc_bi: int | None = None
                best_desc_rank = (-1, 0)
                for b_idx, btoks in enumerate(band_tokens):
                    if b_idx == key_bi:
                        continue
                    overlap = len(orphan_toks & btoks)
                    if overlap >= 2 and (overlap / float(len(orphan_toks))) >= 0.6:
                        rank = (overlap, -abs(b_idx - key_bi))
                        if rank > best_desc_rank:
                            best_desc_rank = rank
                            best_desc_bi = b_idx
                # Exempt legitimate 2-line bottom-aligned wrapped labels in non-voucher/non-date
                # financial tables when the immediately preceding band carries zero amounts/vouchers/dates
                # and the cell's first line also shares >= 1 anchor token with the amount-bearing band.
                is_wrapped_row_prefix = (
                    best_desc_bi is not None
                    and best_desc_bi == key_bi - 1
                    and not row_vouchers
                    and not row_dates
                    and not band_amts[best_desc_bi]
                    and not band_vouchers[best_desc_bi]
                    and not band_vouchers[key_bi]
                    and not any(_is_date_token(ln.text) for ln in bands[best_desc_bi])
                    and not any(_is_date_token(ln.text) for ln in bands[key_bi])
                    and len(first_toks & band_tokens[key_bi]) >= 1
                )
                if best_desc_bi is not None and not is_wrapped_row_prefix and (
                    best_desc_bi < key_bi
                    or (
                        band_right_money[best_desc_bi] is not None
                        and abs(float(band_right_money[best_desc_bi]) - row_amt) > tol
                    )
                ):
                    _emit_row_issue(
                        data_start + li,
                        (
                            f"Vertical column sync drift: description tokens match Vision band "
                            f"{best_desc_bi} while key/amount anchors to band {key_bi}"
                        ),
                        row,
                    )
                    break

        # Check 4: Table-span amount-count & adjacent-duplication audit.
        if len(anchored_rows) >= 2:
            min_row = min(li for li, _, _ in anchored_rows)
            max_row = max(li for li, _, _ in anchored_rows)
            min_band = min(bi for _, bi, _ in anchored_rows)
            max_band = max(bi for _, bi, _ in anchored_rows)

            matched_x0s = [
                x0
                for _, bi, amt in anchored_rows
                for x0, val in band_tok_amts[bi]
                if abs(val - amt) <= tol
            ]
            col_x_min = (
                max(x_min, sorted(matched_x0s)[len(matched_x0s) // 2] - 0.08)
                if matched_x0s
                else x_min
            )
            vis_cents: list[int] = []
            for bi in range(min_band, max_band + 1):
                in_col = [val for x0, val in band_tok_amts[bi] if x0 >= col_x_min]
                if in_col:
                    vis_cents.append(_to_cents(in_col[-1]))

            ren_cents: list[int] = []
            for r in data_rows[min_row : max_row + 1]:
                cell_vals = parse_cell_money_values(r[amt_col])
                if cell_vals:
                    ren_cents.extend(_to_cents(v) for v in cell_vals)
                elif _row_has_total_label(r):
                    for c in reversed(r):
                        tot_v = _extract_inline_money(c)
                        if tot_v is not None:
                            ren_cents.append(_to_cents(tot_v))
                            break

            if vis_cents and ren_cents:
                all_table_cents = {
                    _to_cents(v)
                    for r in data_rows
                    for ci in money_cols
                    for v in parse_cell_money_values(r[ci])
                }
                vis_counter = Counter(vis_cents)
                ren_counter = Counter(ren_cents)
                missing_from_ren = vis_counter - ren_counter
                extra_in_ren = ren_counter - vis_counter

                if len(vis_cents) > len(ren_cents) and any(
                    c not in all_table_cents for c in missing_from_ren
                ):
                    issues.append(
                        TableAlignmentIssue(
                            kind="row_alignment_drift",
                            table_index=ti,
                            row_index=data_start + max_row,
                            message=(
                                f"Table span amount count mismatch: Vision={len(vis_cents)} vs "
                                f"rendered={len(ren_cents)} (possible dropped amount or merged categories)"
                            ),
                            expected=float(len(vis_cents)),
                            actual=float(len(ren_cents)),
                            row_preview=_row_preview(data_rows[min_row]),
                        )
                    )
                elif extra_in_ren and missing_from_ren:
                    has_adj_dup = any(
                        ren_cents[k] == ren_cents[k + 1] and ren_cents[k] in extra_in_ren
                        for k in range(len(ren_cents) - 1)
                    )
                    if has_adj_dup or sum(missing_from_ren.values()) >= 2:
                        issues.append(
                            TableAlignmentIssue(
                                kind="row_alignment_drift",
                                table_index=ti,
                                row_index=data_start + min_row,
                                message=(
                                    f"Table span shows duplicated/replaced amounts against Vision "
                                    f"({len(vis_cents)} vs {len(ren_cents)})"
                                ),
                                expected=float(len(vis_cents)),
                                actual=float(len(ren_cents)),
                                row_preview=_row_preview(data_rows[min_row]),
                            )
                        )

    return issues


def detect_row_alignment_drift(
    text: str,
    vision_lines: Sequence[OCRLine] | None = None,
    *,
    line_rotation_cw: int = 0,
    tolerance: float = 0.02,
) -> list[TableAlignmentIssue]:
    """Deterministically detect silent vertical row-alignment drift in HTML and GFM financial tables."""
    if not text or not text.strip():
        return []
    tables = parse_tables_from_text(text)
    return _detect_row_alignment_drift_issues(
        tables,
        vision_lines=vision_lines,
        line_rotation_cw=line_rotation_cw,
        tolerance=tolerance,
    )


def detect_vertical_split_tables(text: str) -> list[TableAlignmentIssue]:
    """Deterministically detect vertically split side-by-side HTML financial tables in OCR text.

    Zero MLX dependencies and fast-exits when fewer than two `<table` blocks are present.
    Returns an empty list on clean single-table or legitimate multi-table pages.
    """
    if not text or text.lower().count("<table") < 2:
        return []
    tables = parse_tables_from_text(text)
    return _detect_vertical_split_issues(tables)


def audit_table_alignment(
    text: str,
    *,
    tolerance: float = 0.02,
    vision_lines: Sequence[OCRLine] | None = None,
    line_rotation_cw: int = 0,
) -> TableAlignmentReport:
    """Audit OCR Markdown/HTML tables for row misalignment, vertical splits, and accounting-balance errors.

    Detects:
      - `heading_with_amount`: section heading rows carrying unexpected right-side amounts/details.
      - `detail_missing_amount`: structured line-item detail rows missing an amount.
      - `subtotal_mismatch`: printed section `TOTAL`/`SUBTOTAL` disagreeing with preceding rows.
      - `horizontal_balance_mismatch`: multi-column balance grid rows where `opening + adjustments != closing`.
      - `vertical_table_split`: wide HTML detail table missing amounts followed by narrow monetary fragment(s).
      - `row_alignment_drift`: unruled wrapped-row vertical sync drift, merged voucher lines, or dropped/duplicated amounts.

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
    all_issues.extend(_detect_vertical_split_issues(tables))
    all_issues.extend(
        _detect_row_alignment_drift_issues(
            tables,
            vision_lines=vision_lines,
            line_rotation_cw=line_rotation_cw,
            tolerance=tolerance,
        )
    )
    return TableAlignmentReport(
        ok=len(all_issues) == 0,
        tables_checked=len(tables),
        rows_checked=total_rows,
        issues=tuple(all_issues),
        subtotals_verified=total_subtotals,
        horizontal_rows_verified=total_horiz,
    )


def _norm_anchor_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{3,}", str(text or "").lower())}


def _cluster_vision_bands(
    vision_lines: Sequence[OCRLine],
    *,
    line_rotation_cw: int = 0,
) -> list[list[OCRLine]]:
    """Orient and cluster Apple Vision detections into horizontal reading bands sorted top-to-bottom."""
    rot = int(line_rotation_cw) % 360
    oriented: list[OCRLine] = []
    for ln in vision_lines:
        txt = str(getattr(ln, "text", "") or "").strip()
        box = getattr(ln, "box", None)
        if not txt or box is None:
            continue
        rx0, ry0, rx1, ry1 = rotate_box_normalized(
            (float(box.x0), float(box.y0), float(box.x1), float(box.y1)),
            rot,
        )
        if rx1 <= rx0 or ry1 <= ry0:
            continue
        # Drop vertical margin page numbers (e.g. rotated folio stamps along right edge).
        if (ry1 - ry0) > 1.5 * (rx1 - rx0) and len(txt) <= 4 and txt.isdigit():
            continue
        oriented.append(
            OCRLine(
                text=txt,
                box=OCRBox(rx0, ry0, rx1, ry1),
                confidence=float(getattr(ln, "confidence", 1.0)),
            )
        )
    if not oriented:
        return []

    heights = sorted(ln.box.height for ln in oriented if ln.box.height > 0.0)
    med_h = heights[len(heights) // 2] if heights else 0.015
    y_tol = max(0.006, 0.55 * med_h)

    oriented.sort(key=lambda ln: (0.5 * (ln.box.y0 + ln.box.y1), ln.box.x0))
    bands: list[list[OCRLine]] = []
    band_ys: list[float] = []
    for ln in oriented:
        cy = 0.5 * (ln.box.y0 + ln.box.y1)
        if bands and abs(cy - band_ys[-1]) <= y_tol:
            bands[-1].append(ln)
            band_ys[-1] = sum(0.5 * (c.box.y0 + c.box.y1) for c in bands[-1]) / float(len(bands[-1]))
        else:
            bands.append([ln])
            band_ys.append(cy)
    for b in bands:
        b.sort(key=lambda ln: ln.box.x0)
    return bands


def _extract_band_rightmost_money(
    band: Sequence[OCRLine],
    *,
    allow_implied_cents: bool,
    min_x0: float = 0.72,
) -> float | None:
    for ln in reversed(band):
        if ln.box.x0 < min_x0:
            continue
        val = _parse_vision_money_token(ln.text, allow_implied_cents=allow_implied_cents)
        if val is not None:
            return val
    return None


_OCR_CONFUSABLE_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("a", "4"),
        ("4", "a"),
        ("o", "0"),
        ("0", "o"),
        ("i", "1"),
        ("1", "i"),
        ("l", "1"),
        ("1", "l"),
        ("s", "5"),
        ("5", "s"),
        ("b", "8"),
        ("8", "b"),
        ("g", "6"),
        ("6", "g"),
        ("z", "2"),
        ("2", "z"),
    }
)


def _fuzzy_voucher_in_tokens(voucher: str, band_tokens: set[str]) -> bool:
    """Return True when a band contains a token matching `voucher` via <= 1 letter/digit OCR lookalike.

    Never confuses distinct digits (e.g. sequential vouchers `...00085` vs `...00086`).
    """
    vlen = len(voucher)
    if vlen < 6:
        return False
    for tok in band_tokens:
        if len(tok) != vlen:
            continue
        diffs = [(a, b) for a, b in zip(voucher, tok) if a != b]
        if len(diffs) == 1 and diffs[0] in _OCR_CONFUSABLE_PAIRS:
            return True
    return False


def _space_date_blob_pattern(row: Sequence[str]) -> re.Pattern[str] | None:
    """Return a boundary-anchored regex matching a detail row's leading `MM DD` date in Vision blobs."""
    if not row or not _is_space_date_token(row[0]) or not _row_is_detail_signature(row, len(row)):
        return None
    mm, dd = row[0].strip().split()
    return re.compile(rf"(?<![\d/-]){mm}(?:\s+|[-/]){dd}(?![\d/-])")


def _match_row_to_vision_band(
    row: Sequence[str],
    bands: Sequence[Sequence[OCRLine]],
    band_blobs: Sequence[str],
    band_tokens: Sequence[set[str]],
    *,
    min_band_idx: int,
    max_band_idx: int | None = None,
) -> int | None:
    """Match a truncated detail table row to its unique Vision horizontal Y-band."""
    vouchers = [c.strip().lower() for c in row[:4] if _VOUCHER_CODE_RE.match(c.strip())]
    dates = [c.strip().lower() for c in row if _is_date_token(c.strip())]
    space_date_pat = _space_date_blob_pattern(row)
    row_toks = _norm_anchor_tokens(" ".join(row))

    hi_idx = len(bands) if max_band_idx is None else min(len(bands), max_band_idx)
    best_idx: int | None = None
    best_score = 0.0
    for bi in range(max(0, min_band_idx), hi_idx):
        blob = band_blobs[bi]
        btoks = band_tokens[bi]
        score = 0.0
        for v in vouchers:
            if v in blob:
                score += 12.0
            elif _fuzzy_voucher_in_tokens(v, btoks):
                score += 9.5
        for d in dates:
            if d in blob:
                score += 2.5
        if space_date_pat is not None and space_date_pat.search(blob) is not None:
            score += 2.5
        if row_toks:
            score += 0.8 * float(len(row_toks & btoks))
        if score > best_score:
            best_score = score
            best_idx = bi
    if best_idx is None:
        return None
    is_total_row = _row_has_total_label(row)
    if is_total_row:
        # Total rows have no voucher/date; require the band to contain a total keyword plus >=2 matching tokens.
        if not _TOTAL_KEYWORD_RE.search(band_blobs[best_idx]) or best_score < 1.5:
            return None
        return best_idx
    min_score = 10.0 if vouchers else 6.5
    if best_score < min_score:
        return None
    return best_idx


def _patch_html_table_block(
    table_html: str,
    parsed: ParsedTable,
    recovered_by_row: dict[int, str],
) -> str:
    """Splice recovered rightmost amounts into an HTML `<table>` and keep column counts rectangular.

    Preserves existing table width (`target_cols = base_cols`) whenever every recovered row can be
    filled in place (its rightmost cell is empty, or a total-row label shifted into the rightmost
    cell leaving cell `-2` blank). Only expands to `base_cols + 1` when genuine column-count
    truncation occurred (a recovered row's rightmost cell already holds non-total text).
    """
    tr_matches = list(_HTML_TR_RE.finditer(table_html))
    if len(tr_matches) != len(parsed.rows):
        return table_html

    base_cols = len(parsed.rows[0])

    def _can_shift_total_left(row: Sequence[str]) -> bool:
        return (
            len(row) >= 2
            and _row_has_total_label(row)
            and bool(row[-1].strip())
            and not row[-2].strip()
            and _cell_money_sum(row[-1]) is None
        )

    def _can_fill_in_place(ri: int) -> bool:
        row = parsed.rows[ri]
        if not row:
            return False
        if not row[-1].strip():
            return True
        return _can_shift_total_left(row)

    needs_expand = any(not _can_fill_in_place(ri) for ri in recovered_by_row)
    target_cols = (base_cols + 1) if needs_expand else base_cols

    # Rebuild the HTML table cleanly row by row.
    pieces: list[str] = []
    cursor = 0
    for ri, m in enumerate(tr_matches):
        pieces.append(table_html[cursor : m.start()])
        open_tr, inner, close_tr = m.group(1), m.group(2), m.group(3)
        cell_matches = list(_HTML_CELL_RE.finditer(inner))
        row = parsed.rows[ri]
        is_th_row = bool(cell_matches and cell_matches[0].group(1).lower() == "th")
        tag = "th" if is_th_row else "td"
        empty_cell = f"<{tag}></{tag}>"

        if ri in recovered_by_row:
            amt_cell = f"<{tag}>{html_escape(recovered_by_row[ri])}</{tag}>"
            if not needs_expand and len(cell_matches) == base_cols:
                if not row[-1].strip():
                    # Fill existing blank rightmost cell in place without disturbing any other column.
                    last_m = cell_matches[-1]
                    new_inner = inner[: last_m.start()] + amt_cell + inner[last_m.end() :]
                elif _can_shift_total_left(row):
                    # Move right-shifted total label into blank cell `-2` and place recovered amount in cell `-1`.
                    prev_m = cell_matches[-2]
                    last_m = cell_matches[-1]
                    lbl_cell = f"<{tag}>{html_escape(row[-1].strip())}</{tag}>"
                    new_inner = (
                        inner[: prev_m.start()]
                        + lbl_cell
                        + inner[prev_m.end() : last_m.start()]
                        + amt_cell
                        + inner[last_m.end() :]
                    )
                else:
                    new_inner = inner
            else:
                # Truncated table expanded by +1 column: append recovered rightmost amount cell.
                new_inner = inner + amt_cell
        elif needs_expand and len(cell_matches) == base_cols:
            # Non-truncated row in an expanded table: insert empty cell to keep columns aligned with `target_cols`.
            if (
                base_cols >= 6
                and _row_is_detail_signature(row, base_cols)
                and _is_date_token(row[3])
            ):
                # Blank-payee detail row (e.g. date|code|voucher|start|end|desc|amt): insert blank payee at col 3.
                ins_pos = cell_matches[3].start()
                new_inner = inner[:ins_pos] + empty_cell + inner[ins_pos:]
            elif _row_is_detail_signature(row, base_cols) and _cell_money_sum(row[-1]) is not None:
                # Detail row that already has a rightmost amount: insert blank before the amount so it stays rightmost.
                ins_pos = cell_matches[-1].start()
                new_inner = inner[:ins_pos] + empty_cell + inner[ins_pos:]
            elif _row_is_detail_signature(row, base_cols):
                # Unrecovered truncated detail row: pad blank amount at the rightmost column so cols 0..6 stay intact.
                new_inner = inner + empty_cell
            elif row[0].strip() and all(not c.strip() for c in row[1:]):
                # Heading-only row: append trailing empty cell.
                new_inner = inner + empty_cell
            elif (
                ri >= parsed.header_row_count
                and not _is_column_header_row(row)
                and not _is_footnote_row(row)
                and _row_has_total_label(row)
                and bool(row[-1].strip())
                and _cell_money_sum(row[-1]) is None
                and _extract_inline_money(row[-1]) is None
                and not _cell_looks_like_corrupted_amount(row[-1])
            ):
                # Unrecovered label-only subtotal/total row: append trailing blank amount cell so label stays in col -2.
                new_inner = inner + empty_cell
            elif base_cols >= 3:
                # Summary / total row: insert blank cell at col 1 so right-aligned labels and amounts align to rightmost col.
                ins_pos = cell_matches[1].start()
                new_inner = inner[:ins_pos] + empty_cell + inner[ins_pos:]
            else:
                new_inner = inner + empty_cell
        else:
            new_inner = inner

        # Safety pad if row still has fewer cells than target_cols (rare malformed row).
        cur_cells = len(_HTML_CELL_RE.findall(new_inner))
        if cur_cells < target_cols:
            new_inner = new_inner + empty_cell * (target_cols - cur_cells)
        pieces.append(f"{open_tr}{new_inner}{close_tr}")
        cursor = m.end()
    pieces.append(table_html[cursor:])
    return "".join(pieces)


def recover_truncated_table_amounts(
    text: str,
    vision_lines: Sequence[OCRLine] | None,
    *,
    line_rotation_cw: int = 0,
    tolerance: float = 0.02,
) -> tuple[str, dict[str, Any] | None]:
    """Geometry-anchored zero-MLX recovery for rightmost truncated amount columns in HTML tables.

    Triggers strictly when `audit_table_alignment(text)` detects `detail_missing_amount` rows and
    `vision_lines` provide unique horizontal Y-band anchor matches (voucher/date/text) with right-margin
    monetary tokens. Self-verifies by re-running `audit_table_alignment` and accepts ONLY when the
    recovered table strictly reduces QA issues without introducing new subtotal or heading errors.
    """
    if not text or not vision_lines:
        return text, None

    before = audit_table_alignment(text, tolerance=tolerance)
    missing_issues = [
        iss
        for iss in before.issues
        if iss.kind == "detail_missing_amount"
        or (iss.kind == "subtotal_mismatch" and iss.actual is None)
    ]
    if before.ok or not missing_issues:
        return text, None

    bands = _cluster_vision_bands(vision_lines, line_rotation_cw=line_rotation_cw)
    if not bands:
        return text, None

    # Confirm right-margin column actually carries 2-decimal accounting amounts before allowing implied cents.
    right_tokens = [
        ln.text for b in bands for ln in b if ln.box.x0 >= 0.78
    ]
    exact_money_hits = sum(1 for t in right_tokens if parse_money_value(t) is not None)
    allow_implied_cents = bool(
        right_tokens and exact_money_hits >= 3 and (exact_money_hits / float(len(right_tokens))) >= 0.35
    )

    band_blobs = [" ".join(ln.text for ln in b).lower() for b in bands]
    band_tokens = [_norm_anchor_tokens(blob) for blob in band_blobs]

    parsed_tables = parse_tables_from_text(text)
    html_matches = list(_HTML_TABLE_BLOCK_RE.finditer(text))
    if not html_matches or not parsed_tables:
        return text, None

    # Map missing row indices per HTML table index.
    missing_by_table: dict[int, list[int]] = {}
    for iss in missing_issues:
        if iss.table_index < len(html_matches) and parsed_tables[iss.table_index].source_format == "html":
            missing_by_table.setdefault(iss.table_index, []).append(iss.row_index)
    if not missing_by_table:
        return text, None

    pieces: list[str] = []
    cursor = 0
    total_recovered = 0
    for ti, m in enumerate(html_matches):
        pieces.append(text[cursor : m.start()])
        tbl_html = m.group(0)
        if ti in missing_by_table:
            parsed = parsed_tables[ti]
            row_indices = sorted(set(missing_by_table[ti]))
            matched_band_by_row: dict[int, int] = {}
            next_min_band = 0
            for ri in row_indices:
                if ri < 0 or ri >= len(parsed.rows):
                    continue
                if parsed.rows[ri] and _cell_looks_like_corrupted_amount(parsed.rows[ri][-1]):
                    # Never widen a healthy table over a partially-corrupted or malformed amount cell.
                    continue
                bi = _match_row_to_vision_band(
                    parsed.rows[ri],
                    bands,
                    band_blobs,
                    band_tokens,
                    min_band_idx=next_min_band,
                )
                if bi is None:
                    continue
                matched_band_by_row[ri] = bi
                next_min_band = bi + 1

            # Second pass: recover any isolated row geometrically sandwiched 1-to-1 between
            # consecutive matched neighbor bands (`bi_next == bi_prev + 2`) when Vision had >1 char OCR noise.
            for idx_pos, ri in enumerate(row_indices):
                if ri in matched_band_by_row or ri < 0 or ri >= len(parsed.rows):
                    continue
                if parsed.rows[ri] and _cell_looks_like_corrupted_amount(parsed.rows[ri][-1]):
                    continue
                prev_ri = row_indices[idx_pos - 1] if idx_pos > 0 else None
                next_ri = row_indices[idx_pos + 1] if idx_pos + 1 < len(row_indices) else None
                if (
                    prev_ri is not None
                    and next_ri is not None
                    and prev_ri == ri - 1
                    and next_ri == ri + 1
                    and prev_ri in matched_band_by_row
                    and next_ri in matched_band_by_row
                    and matched_band_by_row[next_ri] == matched_band_by_row[prev_ri] + 2
                ):
                    bi_mid = matched_band_by_row[prev_ri] + 1
                    row = parsed.rows[ri]
                    row_dates = [c.strip().lower() for c in row if _is_date_token(c.strip())]
                    space_date_pat = _space_date_blob_pattern(row)
                    row_toks = _norm_anchor_tokens(" ".join(row))
                    if (
                        any(d in band_blobs[bi_mid] for d in row_dates)
                        or (space_date_pat is not None and space_date_pat.search(band_blobs[bi_mid]) is not None)
                        or bool(row_toks & band_tokens[bi_mid])
                    ):
                        matched_band_by_row[ri] = bi_mid

            recovered_by_row: dict[int, str] = {}
            for ri, bi in sorted(matched_band_by_row.items()):
                amt_val = _extract_band_rightmost_money(
                    bands[bi],
                    allow_implied_cents=allow_implied_cents,
                )
                if amt_val is not None:
                    recovered_by_row[ri] = _format_money(amt_val)
            if recovered_by_row:
                tbl_html = _patch_html_table_block(tbl_html, parsed, recovered_by_row)
                total_recovered += len(recovered_by_row)
        pieces.append(tbl_html)
        cursor = m.end()
    pieces.append(text[cursor:])

    if total_recovered <= 0:
        return text, None

    candidate = "".join(pieces)
    after = audit_table_alignment(candidate, tolerance=tolerance)
    before_sub_head = sum(
        1 for iss in before.issues if iss.kind in ("subtotal_mismatch", "heading_with_amount")
    )
    after_sub_head = sum(
        1 for iss in after.issues if iss.kind in ("subtotal_mismatch", "heading_with_amount")
    )
    if len(after.issues) >= len(before.issues) or after_sub_head > before_sub_head:
        return text, None

    return candidate, {
        "applied": True,
        "recovered_rows": int(total_recovered),
        "issues_before": len(before.issues),
        "issues_after": len(after.issues),
        "split_issues_before": sum(1 for iss in before.issues if iss.kind == "vertical_table_split"),
        "qa_ok_after": bool(after.ok),
        "subtotals_verified_after": int(after.subtotals_verified),
    }


def summarize_html_tables(text: str) -> dict[str, Any]:
    """Summarize parsed HTML/GFM table structure, vertical-split signature, and `table_qa` status."""
    tables = parse_tables_from_text(text)
    report = audit_table_alignment(text)

    shapes: list[dict[str, Any]] = []
    issue_counts: dict[str, int] = {}
    for iss in report.issues:
        issue_counts[iss.kind] = issue_counts.get(iss.kind, 0) + 1

    missing_amt_by_tbl: dict[int, int] = {}
    for iss in report.issues:
        if iss.kind == "detail_missing_amount":
            missing_amt_by_tbl[iss.table_index] = missing_amt_by_tbl.get(iss.table_index, 0) + 1

    wide_missing_tables = 0
    narrow_money_fragments = 0
    html_table_count = 0

    for idx, tbl in enumerate(tables):
        if tbl.source_format == "html":
            html_table_count += 1
        n_rows = len(tbl.rows)
        n_cols = len(tbl.rows[0]) if n_rows > 0 else 0
        data_rows = tbl.rows[tbl.header_row_count :] if tbl.header_row_count < n_rows else tbl.rows
        money_rows = sum(
            1
            for r in data_rows
            if any(parse_money_value(c) is not None for c in r)
        )
        miss_rows = int(missing_amt_by_tbl.get(idx, 0))
        shapes.append(
            {
                "table_index": idx,
                "format": tbl.source_format,
                "rows": n_rows,
                "cols": n_cols,
                "header_rows": int(tbl.header_row_count),
                "money_rows": int(money_rows),
                "detail_missing_amount_rows": miss_rows,
            }
        )
        if n_cols >= 4 and miss_rows >= 2:
            wide_missing_tables += 1
        if 1 <= n_cols <= 3 and money_rows >= 2:
            narrow_money_fragments += 1

    split_issues = detect_vertical_split_tables(text)
    has_vertical_split = bool(
        split_issues
        or (
            len(tables) >= 2
            and narrow_money_fragments >= 1
            and (
                wide_missing_tables >= 1
                or any(s["cols"] >= 4 and s["money_rows"] == 0 and s["rows"] >= 3 for s in shapes)
            )
        )
    )
    return {
        "table_count": len(tables),
        "html_table_count": html_table_count,
        "table_shapes": shapes,
        "wide_missing_tables": wide_missing_tables,
        "narrow_money_fragments": narrow_money_fragments,
        "has_vertical_split": has_vertical_split,
        "detector_split_count": len(split_issues),
        "qa_ok": bool(report.ok),
        "qa_issue_count": len(report.issues),
        "qa_issue_counts": issue_counts,
        "subtotals_verified": int(report.subtotals_verified),
        "horizontal_rows_verified": int(report.horizontal_rows_verified),
    }


def compare_token_traces(
    ref_ids: Sequence[int],
    cand_ids: Sequence[int],
    *,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
    context_window: int = 12,
) -> dict[str, Any]:
    """Compare two generated token-ID traces and locate the exact first divergent token index."""
    ref = [int(t) for t in ref_ids]
    cand = [int(t) for t in cand_ids]
    min_len = min(len(ref), len(cand))
    first_diff: int | None = None
    for idx in range(min_len):
        if ref[idx] != cand[idx]:
            first_diff = idx
            break
    if first_diff is None and len(ref) != len(cand):
        first_diff = min_len

    out: dict[str, Any] = {
        "exact_match": first_diff is None,
        "ref_len": len(ref),
        "cand_len": len(cand),
        "common_prefix_len": len(ref) if first_diff is None else first_diff,
        "first_divergent_index": first_diff,
        "ref_token": (ref[first_diff] if (first_diff is not None and first_diff < len(ref)) else None),
        "cand_token": (cand[first_diff] if (first_diff is not None and first_diff < len(cand)) else None),
    }
    if first_diff is not None and decode_fn is not None:
        win = max(1, int(context_window))
        pre_s = max(0, first_diff - win)
        out["prefix_tail"] = decode_fn(ref[pre_s:first_diff])
        out["ref_snippet"] = decode_fn(ref[first_diff : min(len(ref), first_diff + win)])
        out["cand_snippet"] = decode_fn(cand[first_diff : min(len(cand), first_diff + win)])
    return out
