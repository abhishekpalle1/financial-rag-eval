"""Phase 2 grounded-generation evaluation (generation eval schema v2).

Per evaluated query: one generation call (``single_pass``) and at most one shared judge call
(``generation.judge``), which yields both primary metrics:

* Answer Correctness = correct / scored eligible queries. Eligible = queries with a FinDER
  reference answer. Genuine abstentions and generation errors score 0. Judge failures are
  unscored and reported, with lower/upper bounds.
* Faithfulness = mean, over judged answers with >= 1 factual claim, of supported / distinct
  claims, judged against the exact context supplied to the generator.

Supporting metrics make no LLM call: Citation Alignment, Abstention Rate (with reasons), Context
PartialCov/Cov/AllEv over the chunks whose text was actually supplied, p50/p95 latency, token usage
and cost, and Error Rate. The steps are ``generate_rows`` -> ``judge_rows`` -> ``summarize``;
``rescore_run`` re-judges saved generations without regenerating them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from finder_lab.config import ExperimentConfig, PricingConfig
from finder_lab.evaluation import failure_analysis as fa
from finder_lab.evaluation.metrics import METRIC_SCHEMA, reference_coverage
from finder_lab.evaluation.qrels import QueryQrels, qrels_report
from finder_lab.evaluation.run_results import write_run_results
from finder_lab.evaluation.runner import (
    corpus_manifest,
    make_run_id,
    non_reportable_reasons,
    per_query_row,
)
from finder_lab.evaluation.splits import guard_split
from finder_lab.generation.citations import citation_alignment, parse_citations
from finder_lab.generation.judge import (
    GENERATION_EVAL_SCHEMA,
    GENERATION_EVAL_SCHEMA_VERSION,
    AnswerJudge,
)
from finder_lab.generation.prompts import ContextItem, format_context
from finder_lab.generation.service import QueryService
from finder_lab.generation.usage import summarize_usage
from finder_lab.indexing.store import IndexBundle
from finder_lab.schemas import Query, Run
from finder_lab.utils.hashing import sha256_text
from finder_lab.utils.io import ensure_dir, read_json, read_jsonl, write_json, write_jsonl
from finder_lab.utils.timing import hardware_info, percentiles

GENUINE_ABSTENTIONS = (
    "no_evidence", "insufficient_evidence", "model_refusal", "no_valid_citations")
GENERATION_ERRORS = {"llm_timeout": "timeout", "llm_rate_limited": "rate_limited",
                     "llm_error": "llm_error"}
# Abstentions decided before any generation call: no context reached the generator.
PRE_GENERATION = ("no_evidence", "insufficient_evidence")
GEN_METRIC_KEYS = ("answer_correctness", "faithfulness", "citation_alignment", "ctx_partialcov",
                   "ctx_cov", "ctx_allev")
JUDGE_FIELDS = ("judge", "judge_status", "judge_cached", "answer_correct", "correctness_reason",
                "unverifiable_claims", "review_required", "claims", "faithfulness")
_ROW_LEVEL_JUDGE = {"claims", "unverifiable_claims", "review_required"}
LATENCY_SCOPE = ("query filter extraction, retrieval (+ rerank), context assembly and generation "
                 "(+ reformulation in the bounded workflow); excludes judging; rows whose "
                 "generation was a cache hit are excluded")


class UsageTap:
    """Slices each LLM client's ``usage_log`` per query, labelled with the client's role."""

    def __init__(self, clients: Sequence[tuple[str, Any]]):
        seen: set[int] = set()
        self.clients: list[tuple[str, Any]] = []
        for role, c in clients:
            if c is None or id(c) in seen or not hasattr(c, "usage_log"):
                continue
            seen.add(id(c))
            self.clients.append((role, c))

    def mark(self) -> list[int]:
        return [len(c.usage_log) for _, c in self.clients]

    def since(self, mark: list[int]) -> list[dict[str, Any]]:
        return [{**e, "role": role} for (role, c), n in zip(self.clients, mark, strict=True)
                for e in c.usage_log[n:]]


def service_clients(service: QueryService) -> list[tuple[str, Any]]:
    """Generation first: a bounded-workflow reformulator sharing that client logs as generation."""
    ext = service.pipeline.extractor
    return [("generation", service.generator.llm),
            ("reformulation", getattr(service.workflow, "reformulator", None)),
            ("filter", getattr(ext, "primary", None)),
            ("filter", getattr(ext, "step_up", None))]


def context_coverage(qq: QueryQrels, supplied: Sequence[str]) -> dict[str, Any]:
    """Phase 1 span-union coverage of every gold reference by the chunks whose text was supplied
    to the generator. Partially trimmed chunks do not count (conservative); unmapped references
    count with zero coverage; ``None`` when the query has no gold references."""
    refs = qq.references
    if not refs:
        return {"partialcov": None, "cov": None, "allev": None, "n_references": 0, "n_unmapped": 0}
    cov = reference_coverage(list(supplied), qq, len(supplied))
    return {
        "partialcov": sum(f for f, _ in cov) / len(cov),
        "cov": sum(c for _, c in cov) / len(cov),
        "allev": 1.0 if all(c for _, c in cov) else 0.0,
        "n_references": len(refs),
        "n_unmapped": sum(not r.mapped for r in refs),
    }


def _context_items(items: Sequence[ContextItem]) -> list[dict[str, Any]]:
    return [{"ref_id": it.ref_id, "chunk_id": it.chunk_id, "chunk_ids": it.chunk_ids,
             "supplied_chunk_ids": it.supplied, "filing_id": it.filing_id, "text": it.text}
            for it in items]


def generate_rows(
    cfg: ExperimentConfig,
    service: QueryService,
    bundle: IndexBundle,
    queries: Sequence[Query],
    answers: dict[str, str],
    qrels: dict[str, QueryQrels],
    top_k: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """One service call per query with a reference answer. Returns rows and the skipped IDs."""
    top_k = top_k or cfg.generation.top_k
    tap = UsageTap(service_clients(service))
    reranked = service.pipeline.reranker is not None
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for q in queries:
        reference = (answers.get(q.query_id) or "").strip()
        if not reference:
            skipped.append(q.query_id)
            continue
        qq = qrels.get(q.query_id) or QueryQrels(q.query_id)
        mark = tap.mark()
        res = service.run(q.text, top_k=top_k)
        gen = res.generation
        row = per_query_row(q, res.retrieval, qq, bundle, cfg, reranked)
        for key in ("candidate_tags", "failure_tag"):
            row.pop(key, None)
        if gen.error is not None:
            outcome = "generation_error"
            error_kind = GENERATION_ERRORS.get(gen.abstain_reason or "", "llm_error")
        else:
            outcome = "abstained" if gen.abstained else "answered"
            error_kind = None
        supplied_ctx = [] if gen.abstain_reason in PRE_GENERATION else gen.context
        ctx_text = format_context(supplied_ctx)
        supplied_ids = list(dict.fromkeys(c for it in supplied_ctx for c in it.supplied))
        cites = None
        if outcome == "answered":
            cites = citation_alignment(parse_citations(gen.answer), supplied_ctx, qq.relevant)
            cites["gold_mapped"] = bool(qq.relevant)
        top = frozenset(row["retrieved_ids"][:top_k])
        lost = any(c in top and c not in supplied_ids for c in qq.relevant)
        calls = tap.since(mark)
        row.update({
            "reference_answer": reference,
            "answer": gen.answer,
            "outcome": outcome,
            "abstained": outcome == "abstained",
            "abstain_reason": gen.abstain_reason,
            "error": gen.error,
            "error_kind": error_kind,
            "api_confidence": gen.confidence,
            "context": _context_items(supplied_ctx),
            "context_chunk_ids": supplied_ids,
            "context_hash": sha256_text(ctx_text),
            "context_text": ctx_text,
            "context_truncated": gen.context_truncated and lost,
            "citation": cites,
            "context_coverage": context_coverage(qq, supplied_ids),
            "runtime_unsupported_numbers": gen.unsupported_numbers,
            "trace": res.trace,
            "reformulations": res.reformulations,
            "service_latency_ms": res.latency_ms,
            "generation_cached": any(e.get("cached") for e in calls if e["role"] == "generation"),
            "llm_calls": calls,
        })
        rows.append(row)
    return rows, skipped


def judge_rows(
    rows: list[dict[str, Any]], judge: AnswerJudge | None, cfg: ExperimentConfig
) -> None:
    """At most one judge request per answered row (none for abstentions or generation errors).
    Replaces any earlier judgment, so saved rows can be rescored."""
    tap = UsageTap([("judge", judge.client)]) if judge is not None else None
    for row in rows:
        for key in JUDGE_FIELDS:
            row.pop(key, None)
        row["llm_calls"] = [e for e in row.get("llm_calls", []) if e["role"] != "judge"]
        verdict = None
        if row["outcome"] == "answered" and judge is not None and tap is not None:
            mark = tap.mark()
            verdict = judge.judge(row["query"], row["reference_answer"], row["answer"],
                                  row["context_text"])
            calls = tap.since(mark)
            row["llm_calls"] += calls
            row["judge_cached"] = any(e.get("cached") for e in calls)
        if row["outcome"] != "answered":
            status, correct, faith = "not_applicable", 0, None
        elif verdict is None:
            status, correct, faith = "disabled", None, None
        elif verdict.status != "ok":
            status, correct, faith = "error", None, None
        else:
            status, correct, faith = "ok", verdict.correct, verdict.faithfulness
        judged = verdict.to_dict() if verdict is not None else None
        row.update({
            "judge_status": status,
            "judge": None if judged is None else {k: v for k, v in judged.items()
                                                  if k not in _ROW_LEVEL_JUDGE},
            "answer_correct": correct,
            "correctness_reason": verdict.correctness_reason if verdict is not None else None,
            "unverifiable_claims": verdict.unverifiable_claims if verdict is not None else [],
            "review_required": verdict.review_required if verdict is not None else None,
            "claims": verdict.claims if verdict is not None else [],
            "faithfulness": faith,
        })
        cites = row.get("citation") or {}
        cov = row["context_coverage"]
        values = {
            "answer_correctness": correct,
            "faithfulness": faith,
            "citation_alignment": (cites.get("citation_alignment") if cites.get("gold_mapped")
                                   else None),
            "ctx_partialcov": cov["partialcov"],
            "ctx_cov": cov["cov"],
            "ctx_allev": cov["allev"],
        }
        metrics = row["metrics"]
        for key in GEN_METRIC_KEYS:
            metrics.pop(key, None)
        metrics.update({k: float(v) for k, v in values.items() if v is not None})
        row["usage"] = summarize_usage(row["llm_calls"], cfg.generation.pricing)
        for key in ("candidate_tags", "failure_tag"):
            row.pop(key, None)
        if fa.is_failure(row):
            row["candidate_tags"] = fa.candidate_tags(
                row, cfg.evaluation.qrels.chunking_miss_threshold)
            row["failure_tag"] = row["candidate_tags"][0] if row["candidate_tags"] else None


def _mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def usage_block(rows: Sequence[dict[str, Any]], pricing: PricingConfig) -> dict[str, Any]:
    calls = [e for r in rows for e in r.get("llm_calls", [])]
    total = summarize_usage(calls, pricing)
    return {
        "currency": pricing.currency,
        "basis": pricing.basis,
        "pricing_source": pricing.source,
        "by_role": {role: summarize_usage([e for e in calls if e["role"] == role], pricing)
                    for role in sorted({e["role"] for e in calls})},
        "total": total,
        "cost_per_query": (total["cost"] / len(rows)
                           if total["cost"] is not None and rows else None),
    }


def metric_blocks(rows: Sequence[dict[str, Any]], pricing: PricingConfig) -> dict[str, Any]:
    """All Phase 2 aggregates with explicit denominators (see module docstring)."""
    n = len(rows)
    answered = [r for r in rows if r["outcome"] == "answered"]
    abstained = [r for r in rows if r["outcome"] == "abstained"]
    errored = [r for r in rows if r["outcome"] == "generation_error"]
    judged = [r for r in answered if r.get("judge_status") == "ok"]
    judge_failed = [r for r in answered if r.get("judge_status") == "error"]
    unscored = len(answered) - len(judged)
    scorable = bool(judged) or not answered
    n_correct = sum(r["answer_correct"] for r in judged)
    n_scored = len(judged) + len(abstained) + len(errored) if scorable else 0
    faith = [r["faithfulness"] for r in judged if r["faithfulness"] is not None]
    cited = [r["citation"] for r in answered]
    cite_ok = [c for c in cited if c["gold_mapped"] and c["n_cited"]]
    covs = [r["context_coverage"] for r in rows if r["context_coverage"]["n_references"]]
    timed = [r for r in rows if not r.get("generation_cached")]
    judge_timed = [r["judge"]["latency_ms"] for r in answered
                   if r.get("judge") and not r.get("judge_cached")
                   and r["judge"].get("latency_ms") is not None]
    usage = usage_block(rows, pricing)
    blocks: dict[str, Any] = {
        "n_queries": n,
        "answer_correctness": {
            "value": _rate(n_correct, n_scored),
            "n_eligible": n,
            "n_scored": n_scored,
            "n_correct": n_correct,
            "n_unscored_judge_failure": len(judge_failed),
            "n_unscored_judge_disabled": unscored - len(judge_failed),
            "n_zero_abstained": len(abstained),
            "n_zero_generation_error": len(errored),
            "lower_bound": _rate(n_correct, n) if scorable else None,
            "upper_bound": _rate(n_correct + unscored, n) if scorable else None,
            "answered_only": _rate(n_correct, len(judged)),
            # judge-v2 audit counts (not metrics): reference-unverifiable claims never lower the
            # score; review_required answers need a human check before citing.
            "n_with_unverifiable_claims": sum(1 for r in judged if r.get("unverifiable_claims")),
            "n_review_required": sum(1 for r in judged if r.get("review_required")),
        },
        "faithfulness": {
            "value": _mean(faith),
            "n_defined": len(faith),
            "n_no_claims": len(judged) - len(faith),
            "n_unjudged": unscored,
            "n_not_applicable": len(abstained) + len(errored),
            "aggregation": "macro mean of per-query supported/claims over answers with >= 1 claim",
        },
        "citation_alignment": {
            "value": _mean([c["citation_alignment"] for c in cite_ok]),
            "n_answered": len(answered),
            "n_eligible": len(cite_ok),
            "n_uncited": sum(1 for c in cited if not c["n_cited"]),
            "n_no_valid_citations": sum(1 for c in cited if not c["n_valid"]),
            "n_no_gold_mapping": sum(1 for c in cited if not c["gold_mapped"]),
            "n_invalid_citation_ids": sum(len(c["invalid_refs"]) for c in cited),
            "aggregation": "macro mean over answered queries with >= 1 citation and mapped gold",
        },
        "abstention": {
            "rate": _rate(len(abstained), n),
            "n_abstained": len(abstained),
            "reasons": dict(sorted(Counter(r["abstain_reason"] for r in abstained).items())),
        },
        "errors": {
            "rate": _rate(len(errored), n),
            "n_generation_errors": len(errored),
            "generation_by_kind": dict(sorted(Counter(r["error_kind"] for r in errored).items())),
            "n_judge_errors": len(judge_failed),
            "judge_by_kind": dict(sorted(
                Counter(r["judge"]["error"] for r in judge_failed).items())),
        },
        "judge": {
            "n_answered": len(answered),
            "n_requested": len(judged) + len(judge_failed),
            "n_ok": len(judged),
            "n_errors": len(judge_failed),
            "n_cache_hits": sum(1 for r in answered if r.get("judge_cached")),
            "success_rate": _rate(len(judged), len(judged) + len(judge_failed)),
            "coverage": _rate(len(judged), len(answered)),
            "complete": unscored == 0,
        },
        "context_coverage": {
            "partialcov": _mean([c["partialcov"] for c in covs]),
            "cov": _mean([c["cov"] for c in covs]),
            "allev": _mean([c["allev"] for c in covs]),
            "n_evaluated": len(covs),
            "n_no_references": n - len(covs),
            "n_unmapped_references": sum(c["n_unmapped"] for c in covs),
            "n_without_supplied_context": sum(1 for r in rows if not r["context_chunk_ids"]),
        },
        "latency_ms": {
            "pipeline": percentiles([r["service_latency_ms"]["total"] for r in timed]),
            "n_measured": len(timed),
            "n_excluded_cache_hits": n - len(timed),
            "judge": percentiles(judge_timed),
            "scope": LATENCY_SCOPE,
        },
        "usage": usage,
    }
    blocks["metrics"] = {
        "answer_correctness": blocks["answer_correctness"]["value"],
        "faithfulness": blocks["faithfulness"]["value"],
        "citation_alignment": blocks["citation_alignment"]["value"],
        "abstention_rate": blocks["abstention"]["rate"],
        "ctx_partialcov": blocks["context_coverage"]["partialcov"],
        "ctx_cov": blocks["context_coverage"]["cov"],
        "ctx_allev": blocks["context_coverage"]["allev"],
        "p50_latency_ms": blocks["latency_ms"]["pipeline"]["p50"],
        "p95_latency_ms": blocks["latency_ms"]["pipeline"]["p95"],
        "cost_per_query": usage["cost_per_query"],
        "error_rate": blocks["errors"]["rate"],
        "judge_success_rate": blocks["judge"]["success_rate"],
    }
    return blocks


def judge_reasons(cfg: ExperimentConfig, blocks: dict[str, Any]) -> list[str]:
    j = cfg.generation.judge
    reasons = []
    if not blocks["n_queries"]:
        reasons.append("no evaluated queries")
    if not j.enabled:
        reasons.append("generation judge disabled: Answer Correctness and Faithfulness unscored")
    elif j.provider == "offline_mock":
        reasons.append("judge is the offline_mock stand-in (lexical heuristic, not an LLM judge)")
    jb = blocks["judge"]
    if j.enabled and jb["n_errors"]:
        reasons.append(f"incomplete judging: {jb['n_errors']}/{jb['n_answered']} answered "
                       "queries unscored (judge errors)")
    return reasons


def pipeline_reasons(cfg: ExperimentConfig) -> list[str]:
    reasons = non_reportable_reasons(cfg, corpus_manifest(cfg))
    if cfg.generation.llm.provider == "offline_extractive":
        reasons.append("generator is offline_extractive stand-in")
    return reasons


def models_block(cfg: ExperimentConfig) -> dict[str, Any]:
    g = cfg.generation
    return {
        "generation": {"provider": g.llm.provider, "model": g.llm.model,
                       "temperature": g.llm.temperature,
                       "max_output_tokens": g.llm.max_output_tokens,
                       "workflow": g.workflow, "filter_mode": cfg.filter.mode.value,
                       "top_k": g.top_k, "max_context_tokens": g.max_context_tokens},
        "judge": g.judge.model_dump(mode="json"),
    }


def summarize(
    cfg: ExperimentConfig,
    rows: list[dict[str, Any]],
    *,
    run_id: str,
    split: str,
    sample: dict[str, Any] | None,
    pipeline_non_reportable: list[str],
    models: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pricing = cfg.generation.pricing
    blocks = metric_blocks(rows, pricing)
    slices = {
        "all": blocks,
        "qualitative": metric_blocks([r for r in rows if not r["quantitative"]], pricing),
        "quantitative": metric_blocks([r for r in rows if r["quantitative"]], pricing),
    }
    reasons = [*pipeline_non_reportable, *judge_reasons(cfg, blocks)]
    if sample and sample.get("stratify"):
        pop = sample["strata_population"]
        total = sum(pop.values())
        weighted = [(pop[s] / total, slices[s]["answer_correctness"]["value"]) for s in pop]
        blocks["answer_correctness"]["population_weighted"] = (
            sum(w * v for w, v in weighted) if all(v is not None for _, v in weighted) else None)
    return {
        "run_id": run_id,
        "label": cfg.run_name,
        "phase": 2,
        "split": split,
        "generation_eval_schema": GENERATION_EVAL_SCHEMA,
        "metric_schema": METRIC_SCHEMA,
        "reportable": not reasons,
        "non_reportable_reasons": reasons,
        "pipeline_non_reportable_reasons": pipeline_non_reportable,
        "models": models,
        "sample": sample,
        **blocks,
        "slices": {k: {"n_queries": v["n_queries"], "metrics": v["metrics"],
                       **({} if k == "all" else {kk: v[kk] for kk in (
                           "answer_correctness", "faithfulness", "citation_alignment")})}
                   for k, v in slices.items()},
        "retrieval_fallbacks": sum(1 for r in rows if r.get("fallback_triggered")),
        "failure_tags": fa.tag_counts(rows),
        **(extra or {}),
    }


def write_run(
    cfg: ExperimentConfig,
    run_dir: Path,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    corpus_hash: str | None,
    split_hash: str | None,
) -> dict[str, Any]:
    models = summary["models"]
    revision = {"llm": models["generation"]["model"], "judge": models["judge"].get("model"),
                "dense": cfg.index.dense.model}
    reasons = summary["non_reportable_reasons"]
    run = Run(
        run_id=summary["run_id"],
        phase=2,
        config_hash=cfg.config_hash(),
        corpus_hash=corpus_hash,
        model_revision={k: v for k, v in revision.items() if v},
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
    results_dir = cfg.paths.resolve("results_dir")
    assert results_dir is not None
    write_run_results(run_dir, results_dir)
    summary["run_dir"] = str(run_dir)
    return summary


def new_run_dir(runs_dir: Path | None, run_id: str) -> tuple[str, Path]:
    """Never overwrite an earlier run (IDs have one-second resolution): suffix on collision."""
    assert runs_dir is not None
    candidate, n = run_id, 1
    while (runs_dir / candidate).exists():
        n += 1
        candidate = f"{run_id}-{n}"
    return candidate, ensure_dir(runs_dir / candidate)


def evaluate_generation(
    cfg: ExperimentConfig,
    service: QueryService,
    bundle: IndexBundle,
    queries: Sequence[Query],
    answers: dict[str, str],
    qrels: dict[str, QueryQrels],
    split: str,
    split_hash: str | None,
    top_k: int | None = None,
    judge: AnswerJudge | None = None,
) -> dict[str, Any]:
    run_id, run_dir = new_run_dir(cfg.paths.resolve("runs_dir"), make_run_id(cfg))
    rows, skipped = generate_rows(cfg, service, bundle, queries, answers, qrels, top_k)
    judge_rows(rows, judge, cfg)
    evaluated = {r["query_id"] for r in rows}
    summary = summarize(
        cfg, rows, run_id=run_id, split=split, sample=getattr(queries, "meta", None),
        pipeline_non_reportable=pipeline_reasons(cfg), models=models_block(cfg),
        extra={"n_skipped_no_reference": len(skipped), "skipped_query_ids": skipped,
               "qrels": qrels_report({k: v for k, v in qrels.items() if k in evaluated})},
    )
    return write_run(cfg, run_dir, rows, summary, bundle.manifest.get("corpus_hash"), split_hash)


def rescore_run(
    cfg: ExperimentConfig, source: str | Path, judge: AnswerJudge | None
) -> dict[str, Any]:
    """Re-judge a saved Phase 2 run (no retrieval, no generation) with the current judge and
    pricing config. Generation usage is carried over from the source run; latency is the source
    run's; the source run directory is left untouched."""
    source = Path(source)
    src = read_json(source / "summary.json")
    guard_split(src["split"], frozen=cfg.frozen, purpose="rescoring")
    version = (src.get("generation_eval_schema") or {}).get("version")
    if src.get("phase") != 2 or version != GENERATION_EVAL_SCHEMA_VERSION:
        raise ValueError(f"{source} is not a generation-eval-schema "
                         f"v{GENERATION_EVAL_SCHEMA_VERSION} "
                         "Phase 2 run; re-run `evaluate --phase 2` to regenerate it")
    src_run = read_json(source / "run.json")
    rows = read_jsonl(source / "per_query.jsonl")
    judge_rows(rows, judge, cfg)
    run_id, run_dir = new_run_dir(cfg.paths.resolve("runs_dir"), make_run_id(cfg) + "_rescored")
    models = {**src["models"], "judge": cfg.generation.judge.model_dump(mode="json")}
    summary = summarize(
        cfg, rows, run_id=run_id, split=src["split"], sample=src.get("sample"),
        pipeline_non_reportable=list(src.get("pipeline_non_reportable_reasons", [])),
        models=models,
        extra={"rescored_from": src["run_id"],
               "n_skipped_no_reference": src.get("n_skipped_no_reference", 0),
               "skipped_query_ids": src.get("skipped_query_ids", []),
               "qrels": src.get("qrels")},
    )
    return write_run(cfg, run_dir, rows, summary, src_run.get("corpus_hash"),
                     src_run.get("split_hash"))
