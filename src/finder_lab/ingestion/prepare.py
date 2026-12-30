"""``prepare``: parse filings, load queries, map evidence spans, write processed artifacts.

Outputs (under ``paths.processed_dir``): ``filings.jsonl``, ``queries.jsonl``, ``answers.jsonl``,
``gold.jsonl``, ``corpus_manifest.json``, ``mapping_report.json`` and ``mapping_audit_sample.jsonl``. Reviewed
fuzzy decisions are read from ``mapping_reviews.jsonl`` when present.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from finder_lab.config import ExperimentConfig
from finder_lab.ingestion.archive import parse_archive
from finder_lab.ingestion.edgar import TickerLookup
from finder_lab.ingestion.evidence_mapping import (
    EvidenceMapper,
    apply_reviews,
    audit_sample,
    mapping_report,
)
from finder_lab.ingestion.finder_dataset import load_finder_records, parse_references, to_query
from finder_lab.ingestion.manifest import build_corpus_manifest
from finder_lab.ingestion.provenance import download_manifest_path
from finder_lab.schemas import Filing, Gold, Query
from finder_lab.utils.io import (
    ensure_dir,
    iter_jsonl,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)


def processed_paths(cfg: ExperimentConfig) -> dict[str, Path]:
    root = cfg.paths.resolve("processed_dir")
    assert root is not None
    return {
        "root": root,
        "filings": root / "filings.jsonl",
        "queries": root / "queries.jsonl",
        "gold": root / "gold.jsonl",
        "manifest": root / "corpus_manifest.json",
        "mapping_report": root / "mapping_report.json",
        "audit": root / "mapping_audit_sample.jsonl",
        "reviews": root / "mapping_reviews.jsonl",
        "splits": root / "splits.json",
        "answers": root / "answers.jsonl",
    }


def load_filings(cfg: ExperimentConfig) -> list[Filing]:
    return read_jsonl(processed_paths(cfg)["filings"], Filing)


def load_filing_texts(cfg: ExperimentConfig, filing_ids: set[str]) -> dict[str, str]:
    """Stream ``filings.jsonl`` and keep only the text of the requested filings."""
    path = processed_paths(cfg)["filings"]
    if not path.exists():
        return {}
    return {r["filing_id"]: r["text"] for r in iter_jsonl(path) if r["filing_id"] in filing_ids}


def load_queries(cfg: ExperimentConfig) -> list[Query]:
    return read_jsonl(processed_paths(cfg)["queries"], Query)


def load_gold(cfg: ExperimentConfig) -> list[Gold]:
    return read_jsonl(processed_paths(cfg)["gold"], Gold)


def load_answers(cfg: ExperimentConfig) -> dict[str, str]:
    """Gold answers for Phase 2 evaluation (kept apart from queries so retrieval never sees them)."""
    path = processed_paths(cfg)["answers"]
    return {r["query_id"]: r["answer"] for r in iter_jsonl(path)} if path.exists() else {}


def prepare(cfg: ExperimentConfig, limit_filings: int | None = None) -> dict[str, Any]:
    paths = processed_paths(cfg)
    ensure_dir(paths["root"])
    zip_path = cfg.paths.resolve("raw_zip")
    qa_path = cfg.paths.resolve("raw_qa")
    assert zip_path is not None and qa_path is not None

    lookup = TickerLookup.from_file(cfg.paths.resolve("company_tickers"))
    filings = parse_archive(
        zip_path, cfg.dataset, lookup, cfg.paths.resolve("submissions_dir"), limit=limit_filings
    )
    write_jsonl(paths["filings"], filings)

    records = load_finder_records(qa_path)
    queries = [to_query(r) for r in records]
    write_jsonl(paths["queries"], queries)
    write_jsonl(
        paths["answers"],
        [{"query_id": str(r["_id"]), "answer": str(r.get("answer") or "")} for r in records],
    )

    references = {str(r["_id"]): parse_references(r.get("references")) for r in records}
    gold = EvidenceMapper(filings, cfg.mapping).map_all(references)
    if paths["reviews"].exists():
        gold = apply_reviews(gold, iter_jsonl(paths["reviews"]))
    write_jsonl(paths["gold"], gold)

    dm_path = download_manifest_path(qa_path)
    manifest = build_corpus_manifest(
        filings, zip_path, qa_path, read_json(dm_path) if dm_path.exists() else None
    )
    write_json(paths["manifest"], manifest)
    categories = {q.query_id: q.category for q in queries}
    report = mapping_report(gold, categories)
    write_json(paths["mapping_report"], report)
    write_jsonl(
        paths["audit"],
        audit_sample(
            gold,
            {f.filing_id: f for f in filings},
            categories,
            cfg.mapping.audit_sample_per_category,
        ),
    )
    return {
        "n_filings": len(filings),
        "n_queries": len(queries),
        "corpus_hash": manifest["corpus_hash"],
        "dataset_revision": manifest["dataset_revision"],
        "provenance_verified": manifest["provenance"]["verified"],
        "mapping": report["by_status"],
        "output_dir": str(paths["root"]),
    }