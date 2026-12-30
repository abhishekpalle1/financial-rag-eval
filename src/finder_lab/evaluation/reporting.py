"""Render spec Tables 1-3, the Stage 1 chunking tables and the Stage 6 generation table from run
``summary.json`` files. Cells without a run stay as an em dash; non-reportable runs (offline
stand-ins, incomplete judging, ...) are flagged and must not be cited as results. Summaries from an
older metric schema (reference-hit Cov/AllEv) or generation-eval schema (heuristic v1 generation
metrics) are refused unless explicitly allowed, and their cells are then marked."""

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
from finder_lab.generation.judge import GENERATION_EVAL_SCHEMA_VERSION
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
TABLE_CHOICES = (*TABLES, "chunking", "generation")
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


def generation_schema_version(summary: dict[str, Any]) -> int | None:
    """Generation-eval schema of a Phase 2 summary (1 = heuristic metrics); None for Phase 1."""
    if summary.get("phase") != 2:
        return None
    return int((summary.get("generation_eval_schema") or {}).get("version", 1))


def check_metric_schemas(
    summaries: Sequence[dict[str, Any]], allow_mismatch: bool = False
) -> list[str]:
    """Run IDs whose metric schema (or, for Phase 2, generation-eval schema) differs from the
    current one; raises unless allowed."""
    legacy = {s.get("run_id", "?"): metric_schema_version(s) for s in summaries
              if metric_schema_version(s) != METRIC_SCHEMA_VERSION}
    if legacy and not allow_mismatch:
        found = ", ".join(f"{rid} (v{v})" for rid, v in legacy.items())
        raise MetricSchemaError(
            f"metric schema mismatch: {found}; current is v{METRIC_SCHEMA_VERSION} and Cov/AllEv "
            "changed meaning. Re-evaluate these runs or pass --allow-metric-schema-mismatch"
        )
    gen_legacy = {s.get("run_id", "?"): v for s in summaries
                  if (v := generation_schema_version(s))
                  not in (None, GENERATION_EVAL_SCHEMA_VERSION)}
    if gen_legacy and not allow_mismatch:
        found = ", ".join(f"{rid} (v{v})" for rid, v in gen_legacy.items())
        raise MetricSchemaError(
            f"generation eval schema mismatch: {found}; current is "
            f"v{GENERATION_EVAL_SCHEMA_VERSION} (LLM-judged Answer Correctness/Faithfulness). "
            "Heuristic v1 generation scores are not comparable; re-run Phase 2 evaluation or "
            "pass --allow-metric-schema-mismatch"
        )
    return list(dict.fromkeys([*legacy, *gen_legacy]))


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
    if table == "generation":
        return render_generation(summaries, slice_name)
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


GENERATION_ROWS = [
    ("Answer Correctness", "answer_correctness", "f4"),
    ("Faithfulness", "faithfulness", "f4"),
    ("Citation Alignment", "citation_alignment", "f4"),
    ("Abstention Rate", "abstention_rate", "f4"),
    ("Context AllEv", "ctx_allev", "f4"),
    ("p95 Latency (ms)", "p95_latency_ms", "f1"),
    ("Cost / Query", "cost_per_query", "cost"),
    ("Error Rate", "error_rate", "f4"),
]


def _gen_cell(value: Any, fmt: str, currency: str) -> str:
    if value is None:
        return DASH
    if fmt == "cost":
        return f"{value:.5f} {currency}".strip()
    return f"{value:.1f}" if fmt == "f1" else f"{value:.4f}"


def judge_rubric(summary: dict[str, Any]) -> str | None:
    """Judge prompt version that scored a Phase 2 run; None when the judge was disabled."""
    judge = (summary.get("models") or {}).get("judge") or {}
    return judge.get("prompt_version") if judge.get("enabled") else None


def render_generation(summaries: Sequence[dict[str, Any]], slice_name: str = "all") -> str:
    """Stage 6: one column per Phase 2 run (headed by its split), one row per primary metric.
    Unknown values (no judge, unpriced models, ...) stay as an em dash, never zero."""
    if any(s.get("phase") != 2 for s in summaries):
        raise ValueError("--table generation needs Phase 2 run summaries")
    heads: list[str] = []
    cols: list[list[str]] = []
    notes: list[str] = []
    legacy = False
    rubrics = {r for s in summaries if (r := judge_rubric(s))}
    for summary in summaries:
        label, unreportable = _label(summary)
        old = generation_schema_version(summary) != GENERATION_EVAL_SCHEMA_VERSION
        legacy |= old
        heads.append(f"{summary.get('split', '?')}: {label}" + (f" {LEGACY_MARK}" if old else ""))
        block = summary.get("slices", {}).get(slice_name) or {}
        metrics = block.get("metrics") or {}
        currency = (summary.get("usage") or {}).get("currency", "")
        cells = [DASH if old else _gen_cell(metrics.get(k), fmt, currency)
                 for _, k, fmt in GENERATION_ROWS]
        sample = summary.get("sample") or {}
        n = block.get("n_queries")
        evaluated = DASH if n is None else str(n)
        if sample.get("sampled"):
            evaluated += f" (sample of {sample['population']}, seed {sample['seed']})"
        cells += [evaluated, judge_rubric(summary) or DASH, summary["run_id"],
                  str(bool(summary.get("reportable"))).lower()]
        cols.append(cells)
        if unreportable:
            notes.append(f"† {summary['run_id']}: "
                         + "; ".join(summary.get("non_reportable_reasons") or ["not reportable"]))
    if len(rubrics) > 1:
        notes.append(f"Judge rubric versions differ ({', '.join(sorted(rubrics))}): Answer "
                     "Correctness and Faithfulness are not comparable across these columns; "
                     "rescore the older runs with `evaluate --rescore`.")
    names = [n for n, _, _ in GENERATION_ROWS] + ["Queries evaluated", "Judge rubric", "run_id",
                                                  "reportable"]
    lines = [f"## Stage 6 — Grounded Generation — slice: {slice_name}", "",
             _row(["Metric", *heads]), _row([":----"] * (len(heads) + 1))]
    lines += [_row([name, *(c[i] for c in cols)]) for i, name in enumerate(names)]
    if notes or legacy:
        lines.append("")
    lines += notes
    if legacy:
        lines.append(f"{LEGACY_MARK} Generation eval schema v1 (heuristic metrics): not comparable "
                     f"with v{GENERATION_EVAL_SCHEMA_VERSION} LLM-judged metrics; cells omitted.")
    return "\n".join(lines) + "\n"