"""Phase 2 evaluation: deterministic numeric checks, citation audit, abstention accuracy, latency,
plus optional RAGAS (Context Recall, Faithfulness, Answer Correctness) when installed and enabled."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from finder_lab.config import ExperimentConfig
from finder_lab.evaluation import failure_analysis as fa
from finder_lab.evaluation.metrics import METRIC_SCHEMA
from finder_lab.evaluation.qrels import QueryQrels, qrels_report
from finder_lab.evaluation.runner import (
    corpus_manifest,
    is_quantitative,
    make_run_id,
    non_reportable_reasons,
    per_query_row,
)
from finder_lab.generation.citations import citation_metrics, cited_sentence_ratio
from finder_lab.generation.numeric import numeric_check
from finder_lab.generation.service import QueryService
from finder_lab.indexing.store import IndexBundle
from finder_lab.schemas import Query, Run
from finder_lab.utils.io import ensure_dir, write_json, write_jsonl
from finder_lab.utils.timing import hardware_info, percentiles


def ragas_scores(samples: list[dict[str, Any]]) -> dict[str, float]:  # pragma: no cover - optional
    """Lazy RAGAS wrapper. Requires ``pip install .[ragas]``, network and judge-model credentials."""
    from finder_lab.utils.env import require_network

    require_network("RAGAS LLM-judge metrics")
    from datasets import Dataset
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import answer_correctness, context_recall, faithfulness

    ds = Dataset.from_list(
        [
            {
                "question": s["question"],
                "answer": s["answer"],
                "contexts": s["contexts"],
                "ground_truth": s["ground_truth"],
            }
            for s in samples
        ]
    )
    result = ragas_evaluate(ds, metrics=[context_recall, faithfulness, answer_correctness])
    return {k: float(v) for k, v in result.items()}


def _rate(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(map(float, vals)) / len(vals) if vals else None


def evaluate_generation(
    cfg: ExperimentConfig,
    service: QueryService,
    bundle: IndexBundle,
    queries: list[Query],
    answers: dict[str, str],
    qrels: dict[str, QueryQrels],
    split: str,
    split_hash: str | None,
    top_k: int | None = None,
) -> dict[str, Any]:
    top_k = top_k or cfg.generation.top_k
    run_id = make_run_id(cfg)
    runs_dir = cfg.paths.resolve("runs_dir")
    assert runs_dir is not None
    run_dir = ensure_dir(runs_dir / run_id)
    num = cfg.generation.numeric
    rows: list[dict[str, Any]] = []
    for q in queries:
        qq = qrels.get(q.query_id)
        if qq is None or not qq.evaluable:
            continue
        res = service.run(q.text, top_k=top_k)
        gen = res.generation
        row = per_query_row(q, res.retrieval, qq, bundle, cfg, service.pipeline.reranker is not None)
        ctx_chunks = frozenset(c for item in gen.context for c in item.chunk_ids)
        ev_in_ctx = [any(c in ctx_chunks for c in e.chunk_ids) for e in qq.evidence]
        any_ev = any(ev_in_ctx)
        retrieved_top = frozenset(row["retrieved_ids"][:top_k])
        lost_to_budget = any(
            any(c in retrieved_top for c in e.chunk_ids) and not hit
            for e, hit in zip(qq.evidence, ev_in_ctx, strict=True)
        )
        cites = citation_metrics(
            [c.ref_id for c in gen.citations] + gen.invalid_refs,
            gen.context,
            [e.chunk_ids for e in qq.evidence],
        )
        gold_answer = answers.get(q.query_id, "")
        quantitative = is_quantitative(q, cfg.dataset.slice_field)
        ncheck = (
            numeric_check(gen.answer, gold_answer, num.rel_tol, num.abs_tol, num.match)
            if quantitative and not gen.abstained
            else None
        )
        row.update(
            {
                "answer": gen.answer,
                "gold_answer": gold_answer,
                "abstained": gen.abstained,
                "abstain_reason": gen.abstain_reason,
                "error": gen.error,
                "confidence": gen.confidence,
                "context_chunk_ids": sorted(ctx_chunks),
                "context_truncated": gen.context_truncated and lost_to_budget,
                "context_evidence_recall": sum(ev_in_ctx) / len(ev_in_ctx),
                "citations": cites,
                "unsupported_numbers": gen.unsupported_numbers,
                "numeric_check": ncheck,
                "trace": res.trace,
                "service_latency_ms": res.latency_ms,
                "numeric_ok": None if ncheck is None else bool(ncheck["ok"]),
                "abstention_ok": gen.abstained == (not any_ev) if gen.error is None else None,
                "faithfulness_ok": None
                if gen.abstained
                else (not gen.unsupported_numbers and cited_sentence_ratio(gen.answer) >= 1.0),
            }
        )
        if fa.is_failure(row):
            row["candidate_tags"] = fa.candidate_tags(row, cfg.evaluation.qrels.chunking_miss_threshold)
            row["failure_tag"] = row["candidate_tags"][0] if row["candidate_tags"] else None
        rows.append(row)

    answered = [r for r in rows if not r["abstained"]]
    with_ev = [r for r in rows if r["context_evidence_recall"] > 0]
    reasons = non_reportable_reasons(cfg, corpus_manifest(cfg))
    if cfg.generation.llm.provider == "offline_extractive":
        reasons.append("generator is offline_extractive stand-in")
    summary: dict[str, Any] = {
        "run_id": run_id,
        "label": cfg.run_name,
        "phase": 2,
        "split": split,
        "metric_schema": METRIC_SCHEMA,
        "reportable": not reasons,
        "non_reportable_reasons": reasons,
        "qrels": qrels_report({q.query_id: qrels[q.query_id] for q in queries if q.query_id in qrels}),
        "n_queries": len(rows),
        "numeric_pass_rate": _rate([r for r in rows if r["numeric_check"]], "numeric_ok"),
        "n_numeric_checked": sum(1 for r in rows if r["numeric_check"]),
        "citation_precision": _rate([{"v": r["citations"]["citation_precision"]} for r in answered], "v"),
        "citation_recall": _rate([{"v": r["citations"]["citation_recall"]} for r in answered], "v"),
        "miscitation_rate": _rate([{"v": r["citations"]["miscitation_rate"]} for r in answered], "v"),
        "ungrounded_extrapolation_rate": _rate(
            [{"v": bool(r["unsupported_numbers"])} for r in answered], "v"
        ),
        "abstention_rate": _rate(rows, "abstained"),
        "abstention_accuracy": _rate(rows, "abstention_ok"),
        "false_abstention_rate": _rate([{"v": r["abstained"]} for r in with_ev], "v"),
        "context_evidence_recall": _rate(rows, "context_evidence_recall"),
        "latency_ms": percentiles([r["service_latency_ms"]["total"] for r in rows]),
        "timeouts": sum(1 for r in rows if r["error"] == "timeout"),
        "rate_limited": sum(1 for r in rows if r["error"] == "rate_limited"),
        "llm_errors": sum(1 for r in rows if (r["error"] or "").startswith("error")),
        "retrieval_fallbacks": sum(1 for r in rows if r["fallback_triggered"]),
        "failure_tags": fa.tag_counts(rows),
        "ragas": None,
    }
    if cfg.generation.ragas_enabled:  # pragma: no cover - optional, network
        summary["ragas"] = ragas_scores(
            [
                {
                    "question": r["query"],
                    "answer": r["answer"],
                    "contexts": [bundle.store.chunks[bundle.store.pos[c]].text for c in r["context_chunk_ids"]],
                    "ground_truth": r["gold_answer"],
                }
                for r in rows
            ]
        )
    run = Run(
        run_id=run_id,
        phase=2,
        config_hash=cfg.config_hash(),
        corpus_hash=bundle.manifest.get("corpus_hash"),
        model_revision={"llm": cfg.generation.llm.model, "dense": cfg.index.dense.model},
        split_hash=split_hash,
        hardware=hardware_info(),
        timestamp=datetime.now(UTC).isoformat(),
        config_path=cfg.source_path,
        notes=None if not reasons else "NON-REPORTABLE: " + "; ".join(reasons),
    )
    write_jsonl(run_dir / "per_query.jsonl", rows)
    write_jsonl(run_dir / "failures.jsonl", [r for r in rows if r.get("failure_tag")])
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "run.json", run.model_dump(mode="json"))
    write_json(run_dir / "config.json", cfg.model_dump(mode="json"))
    summary["run_dir"] = str(run_dir)
    return summary