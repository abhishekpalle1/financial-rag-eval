"""Phase 1 retrieval evaluation: runs a pipeline over a split and writes run artifacts.

``artifacts/runs/<run_id>/``: ``per_query.jsonl``, ``failures.jsonl``, ``failure_audit_sample.jsonl``,
``summary.json``, ``run.json``, ``config.json``. ``results/<run_id>.json`` (the printed result) and
``results/<run_id>.md`` (multi-k summary) are derived from ``summary.json`` by ``run_results``.
"""

from __future__ import annotations

import random
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from finder_lab.config import ExperimentConfig
from finder_lab.evaluation import failure_analysis as fa
from finder_lab.evaluation.metrics import (
    METRIC_SCHEMA,
    mean_metrics,
    metric_ks,
    missing_evidence,
    query_metrics,
)
from finder_lab.evaluation.qrels import QueryQrels, qrels_report
from finder_lab.evaluation.run_results import write_run_results
from finder_lab.evaluation.splits import guard_split
from finder_lab.indexing.store import IndexBundle, slug
from finder_lab.retrieval.pipeline import RetrievalPipeline, RetrievalResult
from finder_lab.schemas import Query, Run
from finder_lab.utils.hashing import hash_obj
from finder_lab.utils.io import ensure_dir, read_json, write_json, write_jsonl
from finder_lab.utils.timing import hardware_info, percentiles

REPORT_K = 10
STAND_IN_KINDS = {
    "dense": {"hashing"},
    "sparse": {"lexical_tf"},
    "reranker": {"token_overlap"},
    "filter_llm": {"offline_rules"},
    "llm": {"offline_extractive"},
}


def make_run_id(cfg: ExperimentConfig, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    return f"{now:%Y%m%dT%H%M%SZ}_{slug(cfg.run_name)}_{cfg.config_hash()[:8]}"


def corpus_manifest(cfg: ExperimentConfig) -> dict[str, Any] | None:
    from finder_lab.ingestion.prepare import processed_paths

    path = processed_paths(cfg)["manifest"]
    return read_json(path) if path.exists() else None


def non_reportable_reasons(cfg: ExperimentConfig, manifest: dict[str, Any] | None = None) -> list[str]:
    """Offline stand-ins or an unpinned / mismatched corpus make a run a smoke test, never a
    reportable result. ``manifest`` is the prepared ``corpus_manifest.json`` when available."""
    reasons = []
    revision = cfg.dataset.revision
    if not revision:
        reasons.append("dataset revision not pinned (corpus provenance unverified)")
    elif manifest is not None and manifest.get("dataset_revision") != revision:
        reasons.append(f"corpus was prepared from revision {manifest.get('dataset_revision')!r}, "
                       f"config pins {revision!r}")
    comps = cfg.retrieval.components
    if "dense" in comps and cfg.index.dense.kind in STAND_IN_KINDS["dense"]:
        reasons.append(f"dense encoder is offline stand-in '{cfg.index.dense.kind}'")
    if "sparse" in comps and cfg.index.sparse.kind in STAND_IN_KINDS["sparse"]:
        reasons.append(f"sparse encoder is offline stand-in '{cfg.index.sparse.kind}'")
    rr = cfg.retrieval.reranker
    if rr.enabled and rr.kind in STAND_IN_KINDS["reranker"]:
        reasons.append(f"reranker is offline stand-in '{rr.kind}'")
    if cfg.filter.mode.value == "llm_primary" and cfg.filter.llm.provider in STAND_IN_KINDS["filter_llm"]:
        reasons.append("llm_primary filter uses offline_rules stand-in")
    return reasons


class QuerySelection(list):
    """The selected queries plus ``meta``: sampling parameters, strata sizes and the ID hash."""

    meta: dict[str, Any]


def _sample(selected: list[Query], n: int, seed: int, strata_of) -> list[Query]:
    """Proportional allocation per stratum (largest remainder), seeded sampling inside each."""
    groups: dict[str, list[Query]] = {}
    for q in selected:
        groups.setdefault(strata_of(q), []).append(q)
    total = len(selected)
    quotas = {s: n * len(g) / total for s, g in groups.items()}
    alloc = {s: int(v) for s, v in quotas.items()}
    for s in sorted(groups, key=lambda s: (alloc[s] - quotas[s], s))[: n - sum(alloc.values())]:
        alloc[s] += 1
    rng = random.Random(seed)
    out: list[Query] = []
    for s in sorted(groups):
        out += rng.sample(groups[s], alloc[s])
    return out


def select_queries(
    cfg: ExperimentConfig, queries: list[Query], splits: dict[str, Any], split: str, purpose: str = "evaluation"
) -> QuerySelection:
    guard_split(split, frozen=cfg.frozen, purpose=purpose)
    wanted = frozenset(splits[split])
    selected = sorted((q for q in queries if q.query_id in wanted), key=lambda q: q.query_id)
    ev = cfg.evaluation
    n = ev.max_queries
    population = len(selected)

    def stratum(q: Query) -> str:
        return "quantitative" if is_quantitative(q, cfg.dataset.slice_field) else "qualitative"

    pop_strata = Counter(stratum(q) for q in selected)
    sampled = n is not None and n < len(selected)
    if sampled:
        assert n is not None
        picked = (_sample(selected, n, ev.subset_seed, stratum) if ev.stratify
                  else random.Random(ev.subset_seed).sample(selected, n))
        selected = sorted(picked, key=lambda q: q.query_id)
    out = QuerySelection(selected)
    ids = [q.query_id for q in selected]
    out.meta = {
        "split": split,
        "population": population,
        "n_selected": len(ids),
        "sampled": sampled,
        "max_queries": n,
        "seed": ev.subset_seed if sampled else None,
        "stratify": bool(ev.stratify and sampled),
        "strata_population": dict(sorted(pop_strata.items())),
        "strata_selected": dict(sorted(Counter(stratum(q) for q in selected).items())),
        "query_ids_hash": hash_obj(ids),
    }
    return out


def is_quantitative(q: Query, slice_field: str) -> bool:
    return bool(getattr(q, slice_field, False))


def reference_rows(
    retrieved: list[str], qrels: QueryQrels, k_values: list[int]
) -> list[dict[str, Any]]:
    """Per-reference span coverage at every k (mapping failures are listed with coverage 0)."""
    tops = {k: frozenset(retrieved[:k]) for k in metric_ks(k_values)}
    return [
        {
            "evidence_id": r.evidence_id,
            "filing_id": r.filing_id,
            "status": r.status,
            "mapped": r.mapped,
            "failure_reason": r.failure_reason,
            "basis": r.basis,
            "content_chars": r.n_chars,
            "n_occurrences": len(r.occurrences),
            "coverage": {str(k): round(r.coverage(top)[0], 6) for k, top in tops.items()},
        }
        for r in qrels.references
    ]


def per_query_row(
    q: Query,
    res: RetrievalResult,
    qrels: QueryQrels,
    bundle: IndexBundle,
    cfg: ExperimentConfig,
    reranked: bool,
) -> dict[str, Any]:
    retrieved = res.chunk_ids
    store = bundle.store
    recall_cliff = False
    if res.filter_applied and not res.fallback_triggered:
        mask = store.mask_for(res.filter_spec.ticker, res.filter_years)
        recall_cliff = any(not mask[store.pos[c]] for c in qrels.relevant if c in store.pos)
    missing = missing_evidence(retrieved, qrels, REPORT_K)
    max_tokens = cfg.index.dense.max_tokens if "dense" in cfg.retrieval.components else None
    relevant_truncated = bool(
        max_tokens
        and any(
            store.chunks[store.pos[c]].metadata.get("n_tokens", 0) > max_tokens
            for e in qrels.evidence
            if e.evidence_id in missing
            for c in e.chunk_ids
        )
    )
    gold_types = list(
        dict.fromkeys(
            store.chunks[store.pos[e.chunk_ids[0]]].element_type.value for e in qrels.evidence
        )
    )
    row: dict[str, Any] = {
        "query_id": q.query_id,
        "query": q.text,
        "category": q.category,
        "quantitative": is_quantitative(q, cfg.dataset.slice_field),
        "k": REPORT_K,
        "evidence": [vars(e) for e in qrels.evidence],
        "excluded_evidence": [list(x) for x in qrels.excluded],
        "gold_element_types": gold_types,
        "retrieved_ids": retrieved,
        "retrieved_scores": [round(h.score, 6) for h in res.hits],
        "first_stage_ids": res.first_stage_ids[: max(cfg.retrieval.candidate_depth, REPORT_K)],
        "missing_evidence": missing,
        "first_stage_missing_evidence": missing_evidence(res.first_stage_ids, qrels, REPORT_K),
        "reference_coverage": reference_rows(retrieved, qrels, cfg.evaluation.k_values),
        "metrics": query_metrics(retrieved, qrels, cfg.evaluation.k_values),
        "filter_spec": res.filter_spec.model_dump(mode="json"),
        "filter_applied": res.filter_applied,
        "filter_years": res.filter_years,
        "candidate_pool": res.candidate_pool,
        "fallback_triggered": res.fallback_triggered,
        "recall_cliff": recall_cliff,
        "reranked": reranked,
        "relevant_truncated": relevant_truncated,
        "latency_ms": {k: round(v, 3) for k, v in res.latency_ms.items()},
    }
    if fa.is_failure(row):
        row["candidate_tags"] = fa.candidate_tags(row, cfg.evaluation.qrels.chunking_miss_threshold)
        row["failure_tag"] = row["candidate_tags"][0] if row["candidate_tags"] else None
    return row


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        lat = {
            part: percentiles([r["latency_ms"].get(part, 0.0) for r in sub])
            for part in ("total", "filter", "retrieve", "rerank")
        }
        return {
            "n_queries": n,
            "n_chunk_metric_queries": sum("recall@10" in r["metrics"] for r in sub),
            "metrics": mean_metrics([r["metrics"] for r in sub]),
            "fallback_rate": sum(r["fallback_triggered"] for r in sub) / n if n else None,
            "filter_applied_rate": sum(r["filter_applied"] for r in sub) / n if n else None,
            "recall_cliff_rate": sum(r["recall_cliff"] for r in sub) / n if n else None,
            "latency_ms": lat,
            "failure_tags": fa.tag_counts(sub),
        }

    return {
        "all": stats(rows),
        "qualitative": stats([r for r in rows if not r["quantitative"]]),
        "quantitative": stats([r for r in rows if r["quantitative"]]),
    }


def evaluate_retrieval(
    cfg: ExperimentConfig,
    pipeline: RetrievalPipeline,
    bundle: IndexBundle,
    queries: list[Query],
    qrels: dict[str, QueryQrels],
    split: str,
    split_hash: str | None,
    run_id: str | None = None,
) -> dict[str, Any]:
    run_id = run_id or make_run_id(cfg)
    runs_dir = cfg.paths.resolve("runs_dir")
    results_dir = cfg.paths.resolve("results_dir")
    assert runs_dir is not None and results_dir is not None
    run_dir = ensure_dir(runs_dir / run_id)
    k = max(metric_ks(cfg.evaluation.k_values))
    reranked = pipeline.reranker is not None

    rows: list[dict[str, Any]] = []
    for q in queries:
        qq = qrels.get(q.query_id)
        if qq is None or not (qq.coverage_evaluable or qq.evaluable):
            continue
        res = pipeline.search(q.text, k, q.filter_spec)
        rows.append(per_query_row(q, res, qq, bundle, cfg, reranked))
    failures = [r for r in rows if fa.is_failure(r)]

    reasons = non_reportable_reasons(cfg, corpus_manifest(cfg))
    dense_meta = {}
    if "dense" in cfg.retrieval.components:
        dense_meta = bundle.manifest["components"]["dense"].get(slug(cfg.index.dense.model), {})
    summary = {
        "run_id": run_id,
        "label": cfg.run_name,
        "phase": 1,
        "split": split,
        "rung": cfg.retrieval.rung,
        "retriever": pipeline.name,
        "filter_mode": cfg.filter.mode.value,
        "text_field": bundle.text_field,
        "chunking": cfg.chunking.strategy,
        "metric_schema": METRIC_SCHEMA,
        "reportable": not reasons,
        "non_reportable_reasons": reasons,
        "sample": getattr(queries, "meta", None),
        "qrels": qrels_report({q.query_id: qrels[q.query_id] for q in queries if q.query_id in qrels}),
        "slices": summarize(rows),
        "index": {
            "name": cfg.index.name,
            "n_chunks": len(bundle.store),
            "disk_bytes": _dir_bytes(bundle.root),
            "dense_model": dense_meta.get("model"),
            "truncation_rate": dense_meta.get("truncation_rate"),
        },
    }
    run = Run(
        run_id=run_id,
        phase=1,
        config_hash=cfg.config_hash(),
        corpus_hash=bundle.manifest.get("corpus_hash"),
        model_revision={
            k2: v
            for k2, v in {
                "dense": cfg.index.dense.model if "dense" in cfg.retrieval.components else None,
                "sparse": cfg.index.sparse.model if "sparse" in cfg.retrieval.components else None,
                "reranker": cfg.retrieval.reranker.model if reranked else None,
                "filter_llm": cfg.filter.llm.primary_model
                if cfg.filter.mode.value == "llm_primary"
                else None,
            }.items()
            if v
        },
        split_hash=split_hash,
        hardware=hardware_info(),
        timestamp=datetime.now(UTC).isoformat(),
        config_path=cfg.source_path,
        notes=None if not reasons else "NON-REPORTABLE: " + "; ".join(reasons),
    )
    write_jsonl(run_dir / "per_query.jsonl", rows)
    write_jsonl(run_dir / "failures.jsonl", failures)
    write_jsonl(run_dir / "failure_audit_sample.jsonl", fa.audit_sample(failures))
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "run.json", run.model_dump(mode="json"))
    write_json(run_dir / "config.json", cfg.model_dump(mode="json"))
    write_run_results(run_dir, results_dir)
    summary["run_dir"] = str(run_dir)
    return summary