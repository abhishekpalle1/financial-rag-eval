"""Systematic retrieval/generation failure analysis (spec Section 10).

Each failed query receives one primary *candidate* root cause, chosen by fixed precedence from
signals logged per query. Labels are hypotheses to be verified on a small stratified audit sample.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from finder_lab.evaluation.qrels import MAPPING_FAILURE_REASONS

PRECEDENCE = [
    "MAPPING_ERROR",
    "FILTER_CLIFF",
    "CHUNKING_MISS",
    "RETRIEVAL_MISS",
    "RERANKER_DROP",
    "CONTEXT_TRUNCATION",
    "GENERATION_FAITHFULNESS",
    "NUMERIC_REASONING_FAIL",
    "ABSTENTION_ERROR",
]


def candidate_tags(row: dict[str, Any], chunking_miss_threshold: float = 0.5) -> list[str]:
    """All applicable tags for a per-query row (see ``runner.per_query_row``), in precedence order.

    Retrieval tags are evaluated over the evidence missing at the reporting cutoff (not completely
    covered); a missing reference is a RERANKER_DROP only when the first-stage top k covered it
    completely. Generation tags come from Phase 2 judge fields (``faithfulness`` < 1; a
    quantitative answer judged incorrect; an abstention although the supplied context covered all
    evidence) or the legacy v1 flags (``faithfulness_ok``, ``numeric_ok``, ``abstention_ok``).
    """
    tags: list[str] = []
    missing = frozenset(row.get("missing_evidence", []))
    evidence = [e for e in row.get("evidence", []) if e["evidence_id"] in missing]
    unmapped_missing = [
        reason for eid, reason in row.get("excluded_evidence", [])
        if eid in missing and reason in MAPPING_FAILURE_REASONS
    ]
    first_stage = frozenset(row.get("first_stage_ids", [])[: row.get("k", 10)])
    first_stage_missing = row.get("first_stage_missing_evidence")
    reranked = bool(row.get("reranked"))
    if unmapped_missing or any(e["status"] in ("fuzzy", "ambiguous") for e in evidence):
        tags.append("MAPPING_ERROR")
    if row.get("recall_cliff"):
        tags.append("FILTER_CLIFF")
    if any(e["best_coverage"] < chunking_miss_threshold for e in evidence):
        tags.append("CHUNKING_MISS")
    for e in evidence:
        if first_stage_missing is not None:
            in_first = e["evidence_id"] not in first_stage_missing
        else:  # rows written before span coverage
            in_first = any(c in first_stage for c in e["chunk_ids"])
        if not in_first or not reranked:
            tags.append("RETRIEVAL_MISS")
        else:
            tags.append("RERANKER_DROP")
    if row.get("relevant_truncated") or row.get("context_truncated"):
        tags.append("CONTEXT_TRUNCATION")
    faith = row.get("faithfulness")
    if row.get("faithfulness_ok") is False or (faith is not None and faith < 1.0):
        tags.append("GENERATION_FAITHFULNESS")
    wrong_numeric = (row.get("outcome") == "answered" and row.get("quantitative")
                     and row.get("answer_correct") == 0)
    if row.get("numeric_ok") is False or wrong_numeric:
        tags.append("NUMERIC_REASONING_FAIL")
    covered = (row.get("context_coverage") or {}).get("allev") == 1.0
    if row.get("abstention_ok") is False or (row.get("outcome") == "abstained" and covered):
        tags.append("ABSTENTION_ERROR")
    found = frozenset(tags)
    return [t for t in PRECEDENCE if t in found]


def classify(row: dict[str, Any], chunking_miss_threshold: float = 0.5) -> str | None:
    tags = candidate_tags(row, chunking_miss_threshold)
    return tags[0] if tags else None


def is_failure(row: dict[str, Any], metric: str = "allev@10") -> bool:
    gen_fail = any(row.get(f) is False for f in ("faithfulness_ok", "numeric_ok", "abstention_ok"))
    faith = row.get("faithfulness")
    judged_fail = row.get("answer_correct") == 0 or (faith is not None and faith < 1.0)
    return row["metrics"].get(metric, 0.0) < 1.0 or gen_fail or judged_fail


def tag_counts(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    c = Counter(r.get("failure_tag") for r in rows if r.get("failure_tag"))
    return {t: c[t] for t in PRECEDENCE if c[t]}


def _first_rel_rank(row: dict[str, Any]) -> int | None:
    rel = frozenset(c for e in row.get("evidence", []) for c in e["chunk_ids"])
    for i, cid in enumerate(row.get("retrieved_ids", []), start=1):
        if cid in rel:
            return i
    return None


def diff_runs(
    rows_a: Sequence[dict[str, Any]], rows_b: Sequence[dict[str, Any]], metric: str = "allev@10"
) -> dict[str, Any]:
    """Pairwise comparison: fixed (A fail -> B ok), regressed (A ok -> B fail), persistent misses,
    plus first-relevant rank promotions/demotions (e.g. reranker effects in E7)."""
    a = {r["query_id"]: r for r in rows_a}
    b = {r["query_id"]: r for r in rows_b}
    common = sorted(a.keys() & b.keys())
    fixed, regressed, persistent = [], [], []
    promoted, demoted = [], []
    for qid in common:
        fa, fb = is_failure(a[qid], metric), is_failure(b[qid], metric)
        if fa and not fb:
            fixed.append(qid)
        elif fb and not fa:
            regressed.append(qid)
        elif fa and fb:
            persistent.append(qid)
        ra, rb = _first_rel_rank(a[qid]), _first_rel_rank(b[qid])
        if ra != rb:
            if rb is not None and (ra is None or rb < ra):
                promoted.append({"query_id": qid, "rank_a": ra, "rank_b": rb})
            else:
                demoted.append({"query_id": qid, "rank_a": ra, "rank_b": rb})
    regressed_tags = Counter(b[q].get("failure_tag") for q in regressed)
    return {
        "metric": metric,
        "n_common": len(common),
        "only_in_a": len(a.keys() - b.keys()),
        "only_in_b": len(b.keys() - a.keys()),
        "fixed": fixed,
        "regressed": regressed,
        "persistent_misses": persistent,
        "regressed_tags": dict(regressed_tags),
        "promoted": promoted,
        "demoted": demoted,
    }


def audit_sample(
    failures: Sequence[dict[str, Any]], per_stratum: int = 10, seed: int = 42
) -> list[dict[str, Any]]:
    """Deterministic sample stratified by slice (qualitative/quantitative) x gold element type
    (table/narrative/...), ~25-50 rows in total with the default ``per_stratum``."""
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in failures:
        etypes = r.get("gold_element_types") or ["unknown"]
        key = ("quantitative" if r.get("quantitative") else "qualitative", etypes[0])
        strata[key].append(r)
    rng = random.Random(seed)
    out = []
    for key in sorted(strata):
        items = sorted(strata[key], key=lambda r: r["query_id"])
        for r in rng.sample(items, min(per_stratum, len(items))):
            out.append(
                {
                    "query_id": r["query_id"],
                    "slice": key[0],
                    "gold_element_type": key[1],
                    "failure_tag": r.get("failure_tag"),
                    "candidate_tags": r.get("candidate_tags", []),
                    "query": r.get("query"),
                    "missing_evidence": r.get("missing_evidence", []),
                    "verified_root_cause": None,
                    "auditor_notes": None,
                }
            )
    return out