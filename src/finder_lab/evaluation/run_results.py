"""Per-run result files: ``results/<run_id>.json`` and ``results/<run_id>.md``.

Both are derived only from the authoritative ``artifacts/runs/<run_id>/summary.json``. The JSON is
exactly what ``finder-lab evaluate`` prints; ``finder-lab report --backfill`` writes missing JSON
files and refreshes the Markdown for runs already on disk.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from finder_lab.evaluation.metrics import NDCG_MAX_K, PRECISION_MAX_K, metric_schema_version
from finder_lab.evaluation.reporting import DASH, judge_rubric, render_generation
from finder_lab.utils.io import ensure_dir, read_json, write_json

SLICES = ("all", "qualitative", "quantitative")
PHASE2_OMITTED = ("qrels", "skipped_query_ids")  # large and per-query; kept in the run dir only
HEADLINE_KEYS = ["recall@10", "precision@10", "ndcg@10", "mrr@10", "hit@10", "partialcov@10",
                 "cov@10", "allev@10"]
K_FAMILIES = ["recall", "precision", "ndcg", "mrr", "map", "hit", "partialcov", "cov", "allev"]


def load_run_summary(run_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    summary = read_json(run_dir / "summary.json")
    summary["run_dir"] = str(run_dir)
    return summary


def run_result(summary: dict[str, Any]) -> dict[str, Any]:
    """The JSON ``evaluate`` prints to stdout and writes to ``results/<run_id>.json``."""
    if summary.get("phase") == 2:
        return {k: v for k, v in summary.items() if k not in PHASE2_OMITTED}
    slices = summary.get("slices") or {}
    return {
        "run_id": summary["run_id"],
        "run_dir": summary.get("run_dir"),
        "reportable": bool(summary.get("reportable", False)),
        "non_reportable_reasons": list(summary.get("non_reportable_reasons") or []),
        **{name: dict((slices.get(name) or {}).get("metrics") or {}) for name in SLICES},
    }


def _num(v: float | None) -> str:
    return DASH if v is None else f"{v:.4f}"


def _pct(v: float | None) -> str:
    return DASH if v is None else f"{100 * v:.1f}"


def _reportable_line(summary: dict[str, Any]) -> str:
    reportable = bool(summary.get("reportable", False))
    reasons = summary.get("non_reportable_reasons") or []
    return f"- reportable: **{reportable}**" + (
        "" if reportable or not reasons else f" ({'; '.join(reasons)})")


def metric_k_values(summary: dict[str, Any]) -> list[int]:
    """Every cutoff k that appears in any slice's metrics (e.g. 5, 10, 20, 50)."""
    ks: set[int] = set()
    for block in (summary.get("slices") or {}).values():
        for key in (block or {}).get("metrics") or {}:
            k = key.partition("@")[2]
            if k.isdigit():
                ks.add(int(k))
    return sorted(ks)


def retrieval_markdown(summary: dict[str, Any]) -> str:
    """Phase 1: summary bullets, the @10 slice table with fallback / cliff / p95 latency, metrics at
    every k, and failure tags. A metric that is undefined or absent is an em dash, never 0."""
    slices = summary.get("slices") or {}
    qrels = summary.get("qrels") or {}
    refs = qrels.get("references") or {}
    schema = summary.get("metric_schema") or {}
    lines = [
        f"# Run {summary['run_id']}",
        "",
        f"- label: `{summary.get('label')}`  split: `{summary.get('split')}`  "
        f"rung: `{summary.get('rung')}`",
        f"- filter_mode: `{summary.get('filter_mode')}`  text_field: `{summary.get('text_field')}`"
        f"  chunking: `{summary.get('chunking')}`",
        _reportable_line(summary),
        f"- metric schema: v{metric_schema_version(summary)} "
        f"({schema.get('coverage', 'reference_hit')})",
    ]
    if refs:
        lines.append(
            f"- qrels: {refs.get('n_coverage_queries')} queries with references "
            f"({qrels.get('n_evaluable_queries')} with chunk relevance labels); "
            f"{refs.get('n_unmapped')}/{refs.get('n_references')} references failed mapping "
            "(zero coverage)")
    lines += [
        "",
        "| slice | n | " + " | ".join(HEADLINE_KEYS) + " | fallback % | cliff % | p95 ms |",
        "|---" * (len(HEADLINE_KEYS) + 5) + "|",
    ]
    shown = [name for name in SLICES if (slices.get(name) or {}).get("n_queries")]
    for name in shown:
        s = slices[name]
        metrics = s.get("metrics") or {}
        vals = " | ".join(_num(metrics.get(k)) for k in HEADLINE_KEYS)
        p95 = ((s.get("latency_ms") or {}).get("total") or {}).get("p95")
        lines.append(
            f"| {name} | {s['n_queries']} | {vals} | {_pct(s.get('fallback_rate'))} | "
            f"{_pct(s.get('recall_cliff_rate'))} | {DASH if p95 is None else f'{p95:.1f}'} |")
    ks = metric_k_values(summary)
    if ks and shown:
        lines += ["", "## Metrics by k", "",
                  "| slice | k | " + " | ".join(K_FAMILIES) + " |",
                  "|---" * (len(K_FAMILIES) + 2) + "|"]
        for name in shown:
            metrics = slices[name].get("metrics") or {}
            for k in ks:
                vals = " | ".join(_num(metrics.get(f"{fam}@{k}")) for fam in K_FAMILIES)
                lines.append(f"| {name} | @{k} | {vals} |")
        lines += ["", f"{DASH} = not defined at this k (precision up to @{PRECISION_MAX_K}, "
                  f"nDCG up to @{NDCG_MAX_K}, MRR at @10 only) or no query in the slice defines "
                  "it."]
    tags = (slices.get("all") or {}).get("failure_tags") or {}
    if tags:
        lines += ["", "Failure tags: " + ", ".join(f"{k}={v}" for k, v in tags.items())]
    return "\n".join(lines) + "\n"


def generation_markdown(summary: dict[str, Any]) -> str:
    """Phase 2: summary bullets plus the Stage 6 generation table for this one run."""
    models = summary.get("models") or {}
    gen = models.get("generation") or {}
    judge = models.get("judge") or {}
    judge_text = (f"`{judge.get('provider')}/{judge.get('model')}` "
                  f"(`{judge_rubric(summary)}`)" if judge.get("enabled") else "disabled")
    lines = [
        f"# Run {summary['run_id']}",
        "",
        f"- label: `{summary.get('label')}`  split: `{summary.get('split')}`  phase: 2",
        f"- generator: `{gen.get('provider')}/{gen.get('model')}`  "
        f"workflow: `{gen.get('workflow')}`  judge: {judge_text}",
    ]
    if summary.get("rescored_from"):
        lines.append(f"- rescored from: `{summary['rescored_from']}`")
    lines += [_reportable_line(summary), "", render_generation([summary]).rstrip("\n")]
    tags = summary.get("failure_tags") or {}
    if tags:
        lines += ["", "Failure tags: " + ", ".join(f"{k}={v}" for k, v in tags.items())]
    return "\n".join(lines) + "\n"


def run_markdown(summary: dict[str, Any]) -> str:
    if summary.get("phase") == 2:
        return generation_markdown(summary)
    return retrieval_markdown(summary)


def result_paths(results_dir: str | Path, run_id: str) -> tuple[Path, Path]:
    results_dir = Path(results_dir)
    return results_dir / f"{run_id}.json", results_dir / f"{run_id}.md"


def write_run_results(
    run_dir: str | Path, results_dir: str | Path, write_json_file: bool = True
) -> dict[str, Any]:
    """Re-read ``run_dir/summary.json`` and write ``results/<run_id>.json`` (unless
    ``write_json_file`` is false) and ``results/<run_id>.md``. Returns the result JSON."""
    summary = load_run_summary(run_dir)
    result = run_result(summary)
    json_path, md_path = result_paths(ensure_dir(results_dir), summary["run_id"])
    if write_json_file:
        write_json(json_path, result)
    md_path.write_text(run_markdown(summary), encoding="utf-8")
    return result


def backfill_results(
    runs_dir: str | Path,
    results_dir: str | Path,
    run_dirs: Sequence[str | Path] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Write ``results/<run_id>.json`` where it is missing (existing JSON files are kept) and
    regenerate ``results/<run_id>.md`` for every run directory that has a ``summary.json``.
    ``run_dirs`` restricts the backfill to those runs; otherwise every run under ``runs_dir``."""
    if run_dirs:
        dirs = [Path(d) for d in run_dirs]
    elif Path(runs_dir).is_dir():
        dirs = sorted(p for p in Path(runs_dir).iterdir() if p.is_dir())
    else:
        dirs = []
    report: dict[str, Any] = {"runs_dir": str(runs_dir), "results_dir": str(results_dir),
                              "dry_run": dry_run, "json_written": [], "json_kept": [],
                              "md_written": [], "skipped": [], "failed": []}
    for run_dir in dirs:
        if not (run_dir / "summary.json").is_file():
            report["skipped"].append({"run_dir": str(run_dir), "reason": "no summary.json"})
            continue
        try:
            run_id = read_json(run_dir / "summary.json")["run_id"]
            missing = not result_paths(results_dir, run_id)[0].exists()
            if not dry_run:
                write_run_results(run_dir, results_dir, write_json_file=missing)
        except (KeyError, TypeError, ValueError) as exc:
            report["failed"].append({"run_dir": str(run_dir),
                                     "error": f"{type(exc).__name__}: {exc}"})
            continue
        report["json_written" if missing else "json_kept"].append(run_id)
        report["md_written"].append(run_id)
    return report
