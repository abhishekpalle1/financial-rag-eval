"""Render spec Tables 1-3 and the Stage 1 chunking tables from run ``summary.json`` files. Cells
without a run stay as an em dash; runs that used offline stand-in components are flagged and must
not be cited as results. Summaries from an older metric schema (reference-hit Cov/AllEv) are
refused unless explicitly allowed, and their coverage cells are then marked."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from finder_lab.evaluation.metrics import (
    METRIC_SCHEMA_VERSION,
    MetricSchemaError,
    is_coverage_metric,
    metric_schema_version,
)
from finder_lab.utils.io import read_json

METRIC_COLS = [
    ("R@10", "recall@10"),
    ("P@10", "precision@10"),
    ("nDCG@10", "ndcg@10"),
    ("MRR@10", "mrr@10"),
    ("Hit@10", "hit@10"),
    ("Cov@10", "cov@10"),
    ("AllEv@10", "allev@10"),
]
TABLES: dict[str, dict[str, Any]] = {
    "ladder": {"title": "Table 1: Stage 2 Retrieval Ladder (E1-E7)", "first": "Experiment",
               "extra": ["Fallback %", "p95 ms"]},
    "filters": {"title": "Table 2: Stage 3 Metadata Filtering Ablation", "first": "Filter Arm",
                "extra": ["Fallback %", "Recall-Cliff %", "p95 ms"]},
    "embeddings": {"title": "Table 3: Stage 4 Embedding Model Comparison",
                   "first": "Embedding Model / Mode", "extra": ["Truncation %", "p95 ms"]},
}
TABLE_CHOICES = (*TABLES, "chunking")
STAGE1_KS = (5, 10, 20, 50)
STAGE1A_COLS = [
    (f"{label}@{k}", f"{key}@{k}")
    for label, key in (("PartialCov", "partialcov"), ("Cov", "cov"), ("AllEv", "allev"))
    for k in STAGE1_KS
]
STAGE1B_COLS = METRIC_COLS[:5]
DASH = "—"
LEGACY_MARK = "‡"
LEGACY_NOTE = (f"{LEGACY_MARK} Metric schema v1: Cov/AllEv used reference-hit semantics (a "
               "reference counted as covered when any relevant chunk was retrieved); not "
               f"comparable with v{METRIC_SCHEMA_VERSION} span-based coverage.")


def check_metric_schemas(
    summaries: Sequence[dict[str, Any]], allow_mismatch: bool = False
) -> list[str]:
    """Run IDs whose metric schema differs from the current one; raises unless allowed."""
    legacy = {s.get("run_id", "?"): metric_schema_version(s) for s in summaries
              if metric_schema_version(s) != METRIC_SCHEMA_VERSION}
    if legacy and not allow_mismatch:
        found = ", ".join(f"{rid} (v{v})" for rid, v in legacy.items())
        raise MetricSchemaError(
            f"metric schema mismatch: {found}; current is v{METRIC_SCHEMA_VERSION} and Cov/AllEv "
            "changed meaning. Re-evaluate these runs or pass --allow-metric-schema-mismatch"
        )
    return list(legacy)


def load_summaries(run_dirs: Sequence[str | Path]) -> list[dict[str, Any]]:
    return [read_json(Path(d) / "summary.json") for d in run_dirs]


def _pct(v: float | None) -> str:
    return DASH if v is None else f"{100 * v:.1f}"


def _extra(col: str, s: dict[str, Any], summary: dict[str, Any]) -> str:
    if col == "Fallback %":
        return _pct(s.get("fallback_rate"))
    if col == "Recall-Cliff %":
        return _pct(s.get("recall_cliff_rate"))
    if col == "Truncation %":
        return _pct(summary.get("index", {}).get("truncation_rate"))
    if col == "p95 ms":
        p95 = s.get("latency_ms", {}).get("total", {}).get("p95")
        return DASH if p95 is None else f"{p95:.1f}"
    raise KeyError(col)


def _cell(metrics: dict[str, Any], key: str, legacy: bool) -> str:
    if key not in metrics:
        return DASH
    mark = LEGACY_MARK if legacy and is_coverage_metric(key) else ""
    return f"{metrics[key]:.4f}{mark}"


def _label(summary: dict[str, Any]) -> tuple[str, bool]:
    label = summary.get("label", summary["run_id"])
    if not summary.get("reportable", False):
        return label + " †", True
    return label, False


def _footnotes(flagged: bool, legacy: bool) -> list[str]:
    notes = []
    if flagged:
        notes.append("† Offline stand-in components (smoke test) — not a reportable result.")
    if legacy:
        notes.append(LEGACY_NOTE)
    return ["", *notes] if notes else []


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def render_table(table: str, summaries: Sequence[dict[str, Any]], slice_name: str = "all") -> str:
    if table == "chunking":
        return render_chunking(summaries, slice_name)
    spec = TABLES[table]
    header = [spec["first"]] + [c for c, _ in METRIC_COLS] + spec["extra"]
    lines = [f"## {spec['title']} — slice: {slice_name}", "",
             _row(header), _row([":----"] * len(header))]
    flagged = any_legacy = False
    for summary in summaries:
        s = summary["slices"][slice_name]
        label, unreportable = _label(summary)
        flagged |= unreportable
        rung = summary.get("rung")
        if table == "ladder" and rung and rung not in label:
            label = f"{rung} {label}"
        legacy = metric_schema_version(summary) != METRIC_SCHEMA_VERSION
        any_legacy |= legacy
        metrics = s.get("metrics") or {}
        cells = [_cell(metrics, k, legacy) for _, k in METRIC_COLS]
        cells += [_extra(c, s, summary) for c in spec["extra"]]
        lines.append(_row([label, *cells]))
    lines += _footnotes(flagged, any_legacy)
    return "\n".join(lines) + "\n"


def render_chunking(summaries: Sequence[dict[str, Any]], slice_name: str = "all") -> str:
    """Stage 1A (span-based evidence coverage at 5/10/20/50) and Stage 1B (chunk diagnostics).

    With exactly two runs a delta row (second minus first) is added to Stage 1A; it is only
    meaningful when both runs share the metric schema and query set."""
    head_a = ["Chunking", *(c for c, _ in STAGE1A_COLS), "run_id", "reportable"]
    head_b = ["Chunking", *(c for c, _ in STAGE1B_COLS), "p95 ms", "run_id", "reportable"]
    part_a = [f"## Stage 1A — Evidence coverage — slice: {slice_name}", "",
              _row(head_a), _row([":----"] * len(head_a))]
    part_b = [f"## Stage 1B — Retrieval diagnostics — slice: {slice_name}", "",
              _row(head_b), _row([":----"] * len(head_b))]
    flagged = any_legacy = False
    per_run: list[dict[str, Any]] = []
    names: list[str] = []
    for summary in summaries:
        s = summary["slices"][slice_name]
        label, unreportable = _label(summary)
        flagged |= unreportable
        name = summary.get("chunking") or label
        if unreportable:
            name += " †"
        legacy = metric_schema_version(summary) != METRIC_SCHEMA_VERSION
        any_legacy |= legacy
        metrics = s.get("metrics") or {}
        tail = [summary["run_id"], str(bool(summary.get("reportable", False))).lower()]
        part_a.append(_row([name, *(_cell(metrics, k, legacy) for _, k in STAGE1A_COLS), *tail]))
        part_b.append(_row([name, *(_cell(metrics, k, legacy) for _, k in STAGE1B_COLS),
                            _extra("p95 ms", s, summary), *tail]))
        per_run.append(metrics)
        names.append(summary.get("chunking") or summary["run_id"])
    if len(per_run) == 2:
        first, second = per_run
        delta = [f"{second[k] - first[k]:+.4f}" if k in first and k in second else DASH
                 for _, k in STAGE1A_COLS]
        part_a.append(_row([f"Δ {names[1]} − {names[0]}", *delta, DASH, DASH]))
    lines = part_a + [""] + part_b + _footnotes(flagged, any_legacy)
    return "\n".join(lines) + "\n"