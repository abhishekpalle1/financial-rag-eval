"""Corpus manifest: dataset revision, file hashes and a corpus hash for run provenance."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from finder_lab.ingestion.layout_parser import PARSER_VERSION
from finder_lab.schemas import Filing
from finder_lab.utils.hashing import hash_obj, sha256_file


def corpus_hash(filings: list[Filing]) -> str:
    return hash_obj(sorted((f.filing_id, f.content_hash) for f in filings))


def build_corpus_manifest(
    filings: list[Filing],
    archive_path: str | Path,
    qa_path: str | Path,
    revision: str | None,
) -> dict[str, Any]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_revision": revision,
        "parser_version": PARSER_VERSION,
        "archive_sha256": sha256_file(archive_path),
        "qa_sha256": sha256_file(qa_path),
        "corpus_hash": corpus_hash(filings),
        "n_filings": len(filings),
        "n_with_ticker": sum(1 for f in filings if f.ticker),
        "n_with_fiscal_year": sum(1 for f in filings if f.fiscal_year),
        "n_with_cik": sum(1 for f in filings if f.cik),
        "filings": [
            {
                "filing_id": f.filing_id,
                "source_path": f.source_path,
                "ticker": f.ticker,
                "cik": f.cik,
                "fiscal_year": f.fiscal_year,
                "content_hash": f.content_hash,
                "n_chars": len(f.text),
                "n_blocks": len(f.blocks),
                "n_tables": len(f.tables),
            }
            for f in filings
        ],
    }