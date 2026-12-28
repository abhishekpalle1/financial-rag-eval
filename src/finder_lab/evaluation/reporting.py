"""Render spec Tables 1-3 from run ``summary.json`` files. Cells without a run stay as an em dash;
runs that used offline stand-in components are flagged and must not be cited as results."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
DASH = "—"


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


def render_table(table: str, summaries: Sequence[dict[str, Any]], slice_name: str = "all") -> str:
    spec = TABLES[table]
    header = [spec["first"]] + [c for c, _ in METRIC_COLS] + spec["extra"]
    lines = [f"## {spec['title']} — slice: {slice_name}", "",
             "| " + " | ".join(header) + " |", "| " + " | ".join([":----"] * len(header)) + " |"]
    flagged = False
    for summary in summaries:
        s = summary["slices"][slice_name]
        label = summary.get("label", summary["run_id"])
        rung = summary.get("rung")
        if table == "ladder" and rung and rung not in label:
            label = f"{rung} {label}"
        if not summary.get("reportable", False):
            label += " †"
            flagged = True
        metrics = s.get("metrics") or {}
        cells = [f"{metrics[k]:.4f}" if k in metrics else DASH for _, k in METRIC_COLS]
        cells += [_extra(c, s, summary) for c in spec["extra"]]
        lines.append("| " + " | ".join([label, *cells]) + " |")
    if flagged:
        lines += ["", "† Offline stand-in components (smoke test) — not a reportable result."]
    return "\n".join(lines) + "\n"