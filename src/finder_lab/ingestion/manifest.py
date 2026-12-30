"""Corpus manifest: dataset revision, file hashes and a corpus hash for run provenance."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from finder_lab.ingestion.layout_parser import PARSER_VERSION
from finder_lab.ingestion.provenance import corpus_provenance
from finder_lab.schemas import Filing
from finder_lab.utils.hashing import hash_obj, sha256_file


def corpus_hash(filings: list[Filing]) -> str:
    return hash_obj(sorted((f.filing_id, f.content_hash) for f in filings))


def build_corpus_manifest(
    filings: list[Filing],
    archive_path: str | Path,
    qa_path: str | Path,
    download_manifest: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """``dataset_revision`` is the verified commit SHA from ``download_manifest`` when the parsed
    files are byte-identical to the verified download, else ``None`` (never the config value)."""
    archive_sha, qa_sha = sha256_file(archive_path), sha256_file(qa_path)
    provenance = corpus_provenance(download_manifest, archive_sha, qa_sha)
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "dataset_revision": provenance.get("revision") if provenance["verified"] else None,
        "provenance": provenance,
        "parser_version": PARSER_VERSION,
        "archive_sha256": archive_sha,
        "qa_sha256": qa_sha,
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