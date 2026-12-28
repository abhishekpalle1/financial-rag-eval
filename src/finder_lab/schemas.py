"""Shared typed records (data contracts, spec Section 4).

Source text (Filing/Chunk) is kept strictly separate from QA labels (Query/Gold).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ElementType(str, Enum):
    TABLE = "table"
    NARRATIVE = "narrative"
    FOOTNOTE = "footnote"


class MappingStatus(str, Enum):
    EXACT = "exact"
    FUZZY = "fuzzy"  # candidate match; requires review before it is trusted
    AMBIGUOUS = "ambiguous"  # matched in more than one filing
    UNMAPPED = "unmapped"


class FilterMode(str, Enum):
    TEXT_ONLY = "text_only"
    DETERMINISTIC = "deterministic"
    LLM_PRIMARY = "llm_primary"


Confidence = Literal["high", "medium", "low"]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Span(_Record):
    start: int
    end: int


class SectionSpan(_Record):
    name: str
    start: int
    end: int


class TableSpan(_Record):
    start: int
    end: int
    n_rows: int = 0
    unit_line: str | None = None


class Block(_Record):
    """Layout block emitted by the parser; offsets refer to ``Filing.text``."""

    block_id: int
    element_type: ElementType
    section: str | None
    start: int
    end: int
    text: str
    page: int | None = None
    header_row: str | None = None  # tables only: Markdown header + separator lines
    unit_line: str | None = None  # tables only, e.g. "(in millions, except per share data)"
    row_offsets: list[Span] = Field(default_factory=list)  # tables only: one span per data row


class Filing(_Record):
    filing_id: str
    company: str | None = None
    cik: str | None = None
    ticker: str | None = None
    fiscal_year: int | None = None
    filing_date: str | None = None
    accession_no: str | None = None
    source_path: str
    text: str
    sections: list[SectionSpan] = Field(default_factory=list)
    tables: list[TableSpan] = Field(default_factory=list)
    blocks: list[Block] = Field(default_factory=list)
    content_hash: str


class Chunk(_Record):
    chunk_id: str
    filing_id: str
    start: int
    end: int
    text: str
    enriched_text: str
    section: str | None = None
    element_type: ElementType = ElementType.NARRATIVE
    parent_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class FilterSpec(_Record):
    ticker: str | None = None
    fiscal_years: list[int] = Field(default_factory=list)
    section_hint: str | None = None
    element_type_hint: ElementType | None = None
    confidence: Confidence = "low"
    source: str = "none"


class Query(_Record):
    query_id: str
    text: str
    category: str | None = None
    reasoning: bool = False
    type: str | None = None
    filter_spec: FilterSpec | None = None


class Gold(_Record):
    query_id: str
    evidence_id: str
    reference_text: str
    filing_id: str | None = None
    source_spans: list[Span] = Field(default_factory=list)
    mapping_status: MappingStatus = MappingStatus.UNMAPPED
    mapping_score: float = 0.0
    candidate_filing_ids: list[str] = Field(default_factory=list)
    reviewed: bool = False


class Hit(_Record):
    chunk_id: str
    score: float
    rank: int
    retriever: str


class Run(_Record):
    run_id: str
    phase: Literal[1, 2]
    config_hash: str
    corpus_hash: str | None = None
    model_revision: dict[str, str] = Field(default_factory=dict)
    split_hash: str | None = None
    hardware: dict[str, Any] = Field(default_factory=dict)
    timestamp: str
    config_path: str | None = None
    notes: str | None = None