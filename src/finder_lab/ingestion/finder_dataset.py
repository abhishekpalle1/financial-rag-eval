"""Load FinDER QA records from a *local* export (JSONL / JSON / CSV / Parquet)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from finder_lab.schemas import Query

REQUIRED_FIELDS = ("_id", "text", "references")


def load_finder_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else data.get("data", [])
    if suffix in (".csv", ".parquet"):
        import pandas as pd  # optional dependency

        df = pd.read_csv(path) if suffix == ".csv" else pd.read_parquet(path)
        return df.to_dict(orient="records")
    raise ValueError(f"Unsupported FinDER export format: {path}")


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def parse_references(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = ast.literal_eval(stripped)
            return [str(v) for v in parsed if str(v).strip()]
        return [stripped] if stripped else []
    return [str(v) for v in value if str(v).strip()]


def to_query(record: dict[str, Any]) -> Query:
    return Query(
        query_id=str(record["_id"]),
        text=str(record["text"]),
        category=record.get("category"),
        reasoning=_as_bool(record.get("reasoning", False)),
        type=record.get("type"),
    )


def validate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [str(r.get("_id")) for r in records]
    missing = {f: sum(1 for r in records if r.get(f) in (None, "")) for f in REQUIRED_FIELDS}
    n_refs = [len(parse_references(r.get("references"))) for r in records]
    return {
        "n_records": len(records),
        "n_unique_ids": len(set(ids)),
        "duplicate_ids": len(ids) - len(set(ids)),
        "missing_required": missing,
        "references_per_query": {
            "min": min(n_refs, default=0),
            "max": max(n_refs, default=0),
            "total": sum(n_refs),
        },
        "n_quantitative": sum(1 for r in records if _as_bool(r.get("reasoning", False))),
        "categories": sorted({str(r.get("category")) for r in records}),
        "types": sorted({str(r.get("type")) for r in records}),
    }