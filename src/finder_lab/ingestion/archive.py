"""Read the FinDER ``10-k.zip`` archive with ``zipfile`` and build ``Filing`` records."""

from __future__ import annotations

import re
import zipfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any

from finder_lab.config import DatasetConfig
from finder_lab.ingestion.edgar import (
    TickerLookup,
    cover_page_metadata,
    load_10k_submissions,
    pick_submission,
)
from finder_lab.ingestion.layout_parser import decode_bytes, parse_document
from finder_lab.schemas import Filing
from finder_lab.utils.hashing import sha256_file, sha256_text, stable_id


def parse_member_name(name: str, pattern: str) -> dict[str, Any]:
    m = re.search(pattern, name)
    if not m:
        return {}
    groups = {k: v for k, v in m.groupdict().items() if v}
    out: dict[str, Any] = {}
    if "ticker" in groups:
        out["ticker"] = groups["ticker"].upper()
    if "year" in groups:
        out["year"] = int(groups["year"])
    if "cik" in groups:
        out["cik"] = groups["cik"]
    return out


def iter_archive(
    zip_path: str | Path, suffixes: list[str], limit: int | None = None
) -> Iterator[tuple[zipfile.ZipInfo, bytes]]:
    """Yield (member, bytes) in sorted member order for deterministic processing."""
    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(
            (i for i in zf.infolist() if not i.is_dir() and i.filename.lower().endswith(tuple(suffixes))),
            key=lambda i: i.filename,
        )
        for n, info in enumerate(members):
            if limit is not None and n >= limit:
                break
            yield info, zf.read(info)


def inspect_archive(zip_path: str | Path, cfg: DatasetConfig) -> dict[str, Any]:
    with zipfile.ZipFile(zip_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
    suffix_counts = Counter(PurePosixPath(i.filename).suffix.lower() for i in infos)
    parsed = [parse_member_name(i.filename, cfg.member_pattern) for i in infos]
    return {
        "archive_sha256": sha256_file(zip_path),
        "n_members": len(infos),
        "total_uncompressed_bytes": sum(i.file_size for i in infos),
        "suffix_counts": dict(suffix_counts),
        "n_with_ticker": sum(1 for p in parsed if "ticker" in p),
        "n_with_year": sum(1 for p in parsed if "year" in p),
        "sample_members": [i.filename for i in sorted(infos, key=lambda i: i.filename)[:10]],
    }


def _safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_") or "filing"


def build_filing(
    member_name: str,
    raw: bytes,
    cfg: DatasetConfig,
    lookup: TickerLookup,
    submissions_dir: str | Path | None,
) -> Filing:
    content = decode_bytes(raw)
    parsed = parse_document(content, member_name)
    from_name = parse_member_name(member_name, cfg.member_pattern)
    cover = cover_page_metadata(parsed.text)

    ticker = from_name.get("ticker") or cover.get("ticker")
    company_info = lookup.get(ticker)
    cik = company_info.cik if company_info else (from_name.get("cik") or cover.get("cik"))
    fiscal_year = cover.get("fiscal_year") or from_name.get("year")

    filing_date = accession_no = None
    if cik:
        sub = pick_submission(load_10k_submissions(submissions_dir, str(cik)), fiscal_year)
        if sub is not None:
            filing_date, accession_no = sub.filing_date, sub.accession_no
            if sub.report_date:
                fiscal_year = int(sub.report_date[:4])

    stem = PurePosixPath(member_name).stem
    filing_id = f"{ticker}_{fiscal_year}" if ticker and fiscal_year else _safe_id(stem)
    return Filing(
        filing_id=filing_id,
        company=company_info.title if company_info else None,
        cik=str(cik) if cik else None,
        ticker=ticker,
        fiscal_year=int(fiscal_year) if fiscal_year else None,
        filing_date=filing_date,
        accession_no=accession_no,
        source_path=member_name,
        text=parsed.text,
        sections=parsed.sections,
        tables=parsed.tables,
        blocks=parsed.blocks,
        content_hash=sha256_text(parsed.text),
    )


def parse_archive(
    zip_path: str | Path,
    cfg: DatasetConfig,
    lookup: TickerLookup,
    submissions_dir: str | Path | None = None,
    limit: int | None = None,
) -> list[Filing]:
    filings: list[Filing] = []
    seen: set[str] = set()
    for info, raw in iter_archive(zip_path, cfg.member_suffixes, limit):
        filing = build_filing(info.filename, raw, cfg, lookup, submissions_dir)
        if filing.filing_id in seen:
            filing.filing_id = f"{filing.filing_id}_{stable_id(info.filename, length=6)}"
        seen.add(filing.filing_id)
        filings.append(filing)
    return filings