from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from finder_lab.schemas import Block, Chunk, ElementType, Filing
from finder_lab.utils.hashing import hash_obj, sha256_text
from finder_lab.utils.io import read_json, read_jsonl, write_json, write_jsonl
from finder_lab.utils.tokenization import Tokenizer

STRATEGY_CODES = {"fixed": "fx", "layout_hybrid": "lh"}

_TOPIC_PATTERNS = {
    "revenue": r"\b(?:revenues?|net sales)\b",
    "net_income": r"\bnet (?:income|earnings|loss)\b",
    "eps": r"\b(?:eps|earnings per share)\b",
    "operating_income": r"\boperating (?:income|profit|loss)\b",
    "cash_flow": r"\bcash flows?\b",
    "debt": r"\b(?:debt|borrowings|notes payable)\b",
    "dividends": r"\bdividends?\b",
    "share_repurchase": r"\b(?:repurchases?|buybacks?)\b",
    "employees": r"\b(?:employees|headcount|workforce)\b",
    "risk": r"\brisks?\b",
    "segment": r"\bsegments?\b",
    "tax": r"\b(?:income tax|tax rate)\b",
    "goodwill": r"\bgoodwill\b",
    "litigation": r"\b(?:litigation|legal proceedings|lawsuits?)\b",
}
_TOPIC_RES = {k: re.compile(v, re.IGNORECASE) for k, v in _TOPIC_PATTERNS.items()}


def metrics_or_topics(text: str) -> list[str]:
    return sorted(k for k, rx in _TOPIC_RES.items() if rx.search(text))


def enrichment_header(
    ticker: str | None,
    cik: str | None,
    filing_year: int | None,
    section: str | None,
    element_type: ElementType | str,
) -> str:
    etype = element_type.value if isinstance(element_type, ElementType) else element_type
    return (
        f"[Ticker: {ticker or 'NA'} | CIK: {cik or 'NA'} | FY: {filing_year or 'NA'} "
        f"| Section: {section or 'NA'} | Type: {etype}]"
    )


def make_chunk_id(filing_id: str, strategy: str, start: int, end: int) -> str:
    return f"{filing_id}#{STRATEGY_CODES.get(strategy, strategy)}{start}-{end}"


def build_chunk(
    filing: Filing,
    strategy: str,
    start: int,
    end: int,
    text: str,
    section: str | None,
    element_type: ElementType,
    parent_id: str | None,
    enrich: bool,
    n_tokens: int,
    extra: dict[str, Any] | None = None,
) -> Chunk:
    header = enrichment_header(filing.ticker, filing.cik, filing.fiscal_year, section, element_type)
    metadata: dict[str, Any] = {
        "ticker": filing.ticker,
        "cik": filing.cik,
        "filing_year": filing.fiscal_year,
        "company": filing.company,
        "strategy": strategy,
        "n_tokens": n_tokens,
        "metrics_or_topics": metrics_or_topics(text),
    }
    if extra:
        metadata.update(extra)
    return Chunk(
        chunk_id=make_chunk_id(filing.filing_id, strategy, start, end),
        filing_id=filing.filing_id,
        start=start,
        end=end,
        text=text,
        enriched_text=f"{header}\n{text}" if enrich else text,
        section=section,
        element_type=element_type,
        parent_id=parent_id,
        metadata=metadata,
    )


class Chunker(Protocol):
    strategy: str
    tokenizer: Tokenizer

    def chunk_filing(self, filing: Filing) -> list[Chunk]: ...


def chunk_corpus(chunker: Chunker, filings: Iterable[Filing]) -> list[Chunk]:
    out: list[Chunk] = []
    for f in filings:
        out.extend(chunker.chunk_filing(f))
    return out


def chunk_manifest_hash(chunks: list[Chunk]) -> str:
    return hash_obj([(c.chunk_id, sha256_text(c.enriched_text)) for c in chunks])


def chunk_stats(chunks: list[Chunk]) -> dict[str, Any]:
    lengths = np.asarray([c.metadata.get("n_tokens", 0) for c in chunks], dtype=float)
    return {
        "n_chunks": len(chunks),
        "by_element_type": dict(Counter(c.element_type.value for c in chunks)),
        "length_mean": float(lengths.mean()) if len(lengths) else 0.0,
        "length_p95": float(np.percentile(lengths, 95)) if len(lengths) else 0.0,
        "length_max": float(lengths.max()) if len(lengths) else 0.0,
    }


def write_chunks(
    out_dir: str | Path, chunks: list[Chunk], config: dict[str, Any], corpus_hash: str | None
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    write_jsonl(out_dir / "chunks.jsonl", chunks)
    manifest = {
        "chunk_manifest_hash": chunk_manifest_hash(chunks),
        "corpus_hash": corpus_hash,
        "chunking_config": config,
        **chunk_stats(chunks),
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def load_chunks(chunk_dir: str | Path) -> tuple[list[Chunk], dict[str, Any]]:
    chunk_dir = Path(chunk_dir)
    return read_jsonl(chunk_dir / "chunks.jsonl", Chunk), read_json(chunk_dir / "manifest.json")


def dominant_block(filing: Filing, start: int, end: int) -> Block | None:
    """Block with the largest overlap with [start, end) (metadata for fixed-size chunks)."""
    best, best_overlap = None, 0
    for b in filing.blocks:
        if b.end <= start:
            continue
        if b.start >= end:
            break
        overlap = min(end, b.end) - max(start, b.start)
        if overlap > best_overlap:
            best, best_overlap = b, overlap
    return best