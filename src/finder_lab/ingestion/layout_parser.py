"""Dependency-free layout-aware parser for 10-K HTML and plain-text filings.

Produces ``Block`` records (table / narrative / footnote) with absolute character offsets into the
assembled filing text, tracks the active ``Item`` heading as ``section``, renders financial tables
as Markdown (header row + unit line preserved) and strips running headers/footers (page numbers,
"Table of Contents" links) while keeping page numbers in block provenance.

Docling or Unstructured can replace this parser later; keep the ``parse_document`` contract.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

from finder_lab.schemas import Block, ElementType, SectionSpan, Span, TableSpan

PARSER_VERSION = "layout-v1"

ITEM_TITLES = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity",
    "6": "Reserved",
    "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management",
    "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}

_ITEM_RE = re.compile(r"^\s*item\s+(\d{1,2}[a-c]?)\s*[.:\-]?\s*(.{0,160})$", re.IGNORECASE)
_PAGE_ARTIFACT_RE = re.compile(
    r"^\s*(?:page\s*)?-?\s*(\d{1,3}|[ivxlc]{1,6})\s*-?\s*$|^\s*table\s+of\s+contents\s*$",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"\(?\s*(?:\$|dollars|amounts|in)?[^()]{0,40}\bin\s+(?:thousands|millions|billions)\b",
    re.IGNORECASE,
)
_FOOTNOTE_RE = re.compile(r"^\s*(?:\(\d{1,2}\)|\([a-z]\)|\*{1,3}|\d{1,2}\s|note\s*\d*\s*:)", re.I)
_TABLE_SPLIT_RE = re.compile(r"\s{2,}|\t|\|")

_BLOCK_TAGS = {
    "p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ul", "ol", "br", "hr", "section",
    "article", "center", "blockquote", "pre", "title", "body", "dl", "dt", "dd",
}
_VOID_TAGS = {"br", "hr", "img", "meta", "link", "input", "col", "area", "base", "wbr"}
_HIDDEN_TAGS = {"script", "style", "head", "ix:header", "noscript"}


@dataclass
class _RawText:
    text: str


@dataclass
class _RawTable:
    rows: list[list[str]]


@dataclass
class _PageBreak:
    pass


_RawItem = _RawText | _RawTable | _PageBreak


class _HTMLBlockExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[_RawItem] = []
        self._buf: list[str] = []
        self._stack: list[tuple[str, bool]] = []
        self._hidden = 0
        self._table_depth = 0
        self._rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def _flush(self) -> None:
        text = " ".join("".join(self._buf).split())
        self._buf = []
        if text:
            self.items.append(_RawText(text))

    def _finish_cell(self) -> None:
        if self._cell is not None:
            if self._row is None:
                self._row = []
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None

    def _finish_row(self) -> None:
        self._finish_cell()
        if self._row is not None:
            self._rows.append(self._row)
            self._row = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        style = (dict(attrs).get("style") or "").lower().replace(" ", "")
        hidden = tag in _HIDDEN_TAGS or "display:none" in style
        if tag not in _VOID_TAGS:
            self._stack.append((tag, hidden))
            if hidden:
                self._hidden += 1
        if self._hidden:
            return
        if "page-break-before" in style or "page-break-after" in style or "break-before:page" in style:
            if self._table_depth == 0:
                self._flush()
                self.items.append(_PageBreak())
        if tag == "table":
            if self._table_depth == 0:
                self._flush()
                self._rows = []
            self._table_depth += 1
            return
        if self._table_depth:
            if self._table_depth == 1 and tag == "tr":
                self._finish_row()
                self._row = []
            elif self._table_depth == 1 and tag in ("td", "th"):
                self._finish_cell()
                self._cell = []
            elif tag == "br" and self._cell is not None:
                self._cell.append(" ")
            return
        if tag in _BLOCK_TAGS:
            self._flush()
            if tag == "hr":
                self.items.append(_PageBreak())

    def handle_endtag(self, tag: str) -> None:
        if any(t == tag for t, _ in self._stack):
            while self._stack:
                t, hidden = self._stack.pop()
                if hidden:
                    self._hidden -= 1
                if t == tag:
                    break
        if self._hidden:
            return
        if tag == "table" and self._table_depth:
            self._table_depth -= 1
            if self._table_depth == 0:
                self._finish_row()
                self.items.append(_RawTable(self._rows))
                self._rows = []
            return
        if self._table_depth:
            if self._table_depth == 1 and tag in ("td", "th"):
                self._finish_cell()
            elif self._table_depth == 1 and tag == "tr":
                self._finish_row()
            return
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._hidden:
            return
        if self._table_depth:
            if self._cell is not None:
                self._cell.append(data)
            return
        self._buf.append(data)

    def close(self) -> None:
        super().close()
        self._flush()


def _html_items(html: str) -> list[_RawItem]:
    parser = _HTMLBlockExtractor()
    parser.feed(html)
    parser.close()
    return parser.items


def _text_items(text: str) -> list[_RawItem]:
    items: list[_RawItem] = []
    for page_idx, page in enumerate(text.split("\f")):
        if page_idx:
            items.append(_PageBreak())
        for para in re.split(r"\n\s*\n", page):
            lines = [ln for ln in para.splitlines() if ln.strip()]
            if not lines:
                continue
            if _looks_like_table(lines):
                rows = []
                for ln in lines:
                    stripped = ln.strip()
                    if re.fullmatch(r"\|?[\s:\-|]+\|?", stripped):
                        continue  # Markdown separator line
                    rows.append([c.strip() for c in _TABLE_SPLIT_RE.split(stripped.strip("|"))])
                items.append(_RawTable(rows))
            else:
                items.append(_RawText(" ".join(para.split())))
    return items


def _looks_like_table(lines: list[str]) -> bool:
    if len(lines) < 2:
        return False
    if all(ln.strip().startswith("|") for ln in lines):
        return True
    multi = sum(1 for ln in lines if len([c for c in _TABLE_SPLIT_RE.split(ln.strip()) if c]) >= 2)
    has_digit = any(ch.isdigit() for ln in lines for ch in ln)
    return has_digit and multi / len(lines) >= 0.6


def _is_bullet(cell: str) -> bool:
    return 0 < len(cell) <= 3 and not any(ch.isalnum() for ch in cell)


def _clean_table(rows: list[list[str]]) -> list[list[str]]:
    """Merge stray ``$`` / ``%`` / ``)`` cells and drop columns that are empty in every row."""
    merged_rows: list[list[str]] = []
    for row in rows:
        cells = list(row)
        for i, cell in enumerate(cells):
            if cell in ("$", "US$") and i + 1 < len(cells):
                j = next((k for k in range(i + 1, len(cells)) if cells[k]), None)
                if j is not None:
                    cells[j] = f"{cell}{cells[j]}"
                    cells[i] = ""
            elif cell in (")", "%", ")%", "%)") and i > 0:
                j = next((k for k in range(i - 1, -1, -1) if cells[k]), None)
                if j is not None:
                    cells[j] = f"{cells[j]}{cell}"
                    cells[i] = ""
        merged_rows.append(cells)
    if not merged_rows:
        return []
    n_cols = max(len(r) for r in merged_rows)
    padded = [r + [""] * (n_cols - len(r)) for r in merged_rows]
    keep = [c for c in range(n_cols) if any(r[c] for r in padded)]
    cleaned = [[r[c] for c in keep] for r in padded]
    return [r for r in cleaned if any(r)]


def _is_data_table(rows: list[list[str]]) -> bool:
    if not rows or max(len(r) for r in rows) < 2:
        return False
    multi = [r for r in rows if sum(1 for c in r if c) >= 2]
    if len(multi) < 2:
        return False
    first_col = [r[0] for r in rows if r and r[0]]
    return not (first_col and all(_is_bullet(c) for c in first_col))


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(c.replace("|", "/") for c in cells) + " |"


@dataclass
class _Pending:
    kind: ElementType
    section: str | None
    page: int | None
    text: str
    header_row: str | None = None
    unit_line: str | None = None
    row_lines: list[str] = field(default_factory=list)


def _section_from_heading(text: str) -> str | None:
    if len(text) > 200:
        return None
    m = _ITEM_RE.match(text)
    if not m:
        return None
    num = m.group(1).upper()
    title = ITEM_TITLES.get(num)
    if title is None:
        rest = m.group(2).strip(" .:-")
        title = rest or None
    return f"Item {num}. {title}" if title else f"Item {num}"


def _items_to_pending(items: list[_RawItem]) -> list[_Pending]:
    out: list[_Pending] = []
    section: str | None = None
    page = 1
    pending_unit: str | None = None

    def emit_text(text: str) -> None:
        nonlocal section
        heading = _section_from_heading(text)
        if heading:
            section = heading
        prev = out[-1].kind if out else None
        is_footnote = (
            prev in (ElementType.TABLE, ElementType.FOOTNOTE)
            and len(text) < 1000
            and bool(_FOOTNOTE_RE.match(text))
        )
        kind = ElementType.FOOTNOTE if is_footnote else ElementType.NARRATIVE
        out.append(_Pending(kind, section, page, text))

    for idx, item in enumerate(items):
        if isinstance(item, _PageBreak):
            page += 1
            continue
        if isinstance(item, _RawText):
            text = item.text
            if _PAGE_ARTIFACT_RE.match(text):
                continue
            nxt = next((it for it in items[idx + 1 :] if not isinstance(it, _PageBreak)), None)
            if len(text) < 150 and _UNIT_RE.search(text) and isinstance(nxt, _RawTable):
                pending_unit = text
                continue
            emit_text(text)
            continue
        rows = _clean_table(item.rows)
        if not _is_data_table(rows):
            if pending_unit:
                emit_text(pending_unit)
                pending_unit = None
            for row in rows:
                line = " ".join(c for c in row if c and not _is_bullet(c))
                if line:
                    emit_text(line)
            continue
        unit_line = pending_unit
        pending_unit = None
        body: list[list[str]] = []
        for row in rows:
            non_empty = [c for c in row if c]
            if len(non_empty) == 1 and _UNIT_RE.search(non_empty[0]) and unit_line is None:
                unit_line = non_empty[0]
                continue
            body.append(row)
        if not body:
            continue
        header = _md_row(body[0])
        sep = "| " + " | ".join("---" for _ in body[0]) + " |"
        row_lines = [_md_row(r) for r in body[1:]]
        lines = ([unit_line] if unit_line else []) + [header, sep] + row_lines
        out.append(
            _Pending(
                ElementType.TABLE,
                section,
                page,
                "\n".join(lines),
                header_row=f"{header}\n{sep}",
                unit_line=unit_line,
                row_lines=row_lines,
            )
        )
    if pending_unit:
        emit_text(pending_unit)
    return out


@dataclass
class ParsedDocument:
    text: str
    blocks: list[Block]
    sections: list[SectionSpan]
    tables: list[TableSpan]


def _assemble(pending: list[_Pending]) -> ParsedDocument:
    parts: list[str] = []
    blocks: list[Block] = []
    cursor = 0
    for i, p in enumerate(pending):
        if parts:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(p.text)
        cursor += len(p.text)
        row_offsets: list[Span] = []
        if p.kind == ElementType.TABLE:
            # Data rows are the trailing lines of the table text.
            row_start = start + len(p.text) - sum(len(r) + 1 for r in p.row_lines) + 1
            for r in p.row_lines:
                row_offsets.append(Span(start=row_start, end=row_start + len(r)))
                row_start += len(r) + 1
        blocks.append(
            Block(
                block_id=i,
                element_type=p.kind,
                section=p.section,
                start=start,
                end=cursor,
                text=p.text,
                page=p.page,
                header_row=p.header_row,
                unit_line=p.unit_line,
                row_offsets=row_offsets,
            )
        )
    text = "".join(parts)

    sections: list[SectionSpan] = []
    for b in blocks:
        if b.section is None:
            continue
        if sections and sections[-1].name == b.section:
            sections[-1].end = b.end
        else:
            sections.append(SectionSpan(name=b.section, start=b.start, end=b.end))
    tables = [
        TableSpan(start=b.start, end=b.end, n_rows=len(b.row_offsets), unit_line=b.unit_line)
        for b in blocks
        if b.element_type == ElementType.TABLE
    ]
    return ParsedDocument(text=text, blocks=blocks, sections=sections, tables=tables)


def decode_bytes(raw: bytes) -> str:
    for encoding in ("utf-8", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def is_html(content: str, filename: str = "") -> bool:
    if filename.lower().endswith((".htm", ".html", ".xhtml")):
        return True
    head = content[:2000].lower()
    return "<html" in head or "<table" in head or "<div" in head or "<p" in head


def parse_document(content: str, filename: str = "") -> ParsedDocument:
    items = _html_items(content) if is_html(content, filename) else _text_items(content)
    return _assemble(_items_to_pending(items))