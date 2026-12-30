"""IR metrics over chunk-level binary relevance plus span-level reference coverage.

Every metric is computed at every cutoff in ``metric_ks(evaluation.k_values)`` (the configured
k values plus 10, the headline and ``ndcg@10`` tuning cutoff).

Chunk-level (only for queries with chunk relevance labels; R = union of relevant chunks):

* ``recall@k``   = |top-k ∩ R| / |R|
* ``precision@k``= |top-k ∩ R| / k
* ``ndcg@k``     = binary-gain DCG / ideal DCG with min(|R|, k) relevant items
* ``mrr@k``      = 1 / rank of the first relevant chunk within the top k (0 if none)
* ``hit@k``      = 1 if any relevant chunk is in the top k
* ``map@k``      = sum_i P@i * rel_i / min(|R|, k)

Reference-level (metric schema 2; every gold reference of the query, see ``qrels``):

* ``partialcov@k`` = mean over references of |content chars covered by the union of the top-k
  chunks' source spans| / |content chars of the reference|
* ``cov@k``        = fraction of references covered 100% by that union
* ``allev@k``      = 1 if every reference is covered 100%, else 0

Unmapped references keep their place in the denominator with zero coverage. A query with no gold
references gets no coverage metrics (it is not evaluated) rather than a division by zero.
Chunk-level recall/precision/nDCG depend on chunk granularity; compare chunking strategies
primarily on the reference-level metrics.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from finder_lab.evaluation.qrels import QueryQrels

METRIC_SCHEMA_VERSION = 2
LEGACY_METRIC_SCHEMA_VERSION = 1  # summaries without ``metric_schema``
METRIC_SCHEMA: dict[str, Any] = {
    "version": METRIC_SCHEMA_VERSION,
    "coverage": "span_union",
    "description": (
        "partialcov/cov/allev from the union of retrieved chunks' source spans over each "
        "reference's canonical span (alphanumeric characters); unmapped references count with "
        "zero coverage. Version 1 cov/allev counted a reference as covered when any relevant "
        "chunk was in the top k (reference-hit)."
    ),
}
COVERAGE_PREFIXES = ("partialcov@", "cov@", "allev@")


class MetricSchemaError(ValueError):
    """Runs computed under different metric semantics were combined without explicit consent."""


def metric_schema_version(summary: Mapping[str, Any]) -> int:
    return int((summary.get("metric_schema") or {}).get("version", LEGACY_METRIC_SCHEMA_VERSION))


def is_coverage_metric(name: str) -> bool:
    return name.startswith(COVERAGE_PREFIXES)


def metric_ks(k_values: Iterable[int]) -> list[int]:
    return sorted(frozenset(k_values) | {10})


def reference_coverage(
    retrieved: Sequence[str], qrels: QueryQrels, k: int
) -> list[tuple[float, bool]]:
    """(fraction covered, completely covered) for every reference, using the top ``k`` chunks."""
    top = frozenset(retrieved[:k])
    return [r.coverage(top) for r in qrels.references]


def query_metrics(
    retrieved: Sequence[str], qrels: QueryQrels, k_values: Iterable[int]
) -> dict[str, float]:
    relevant = frozenset(qrels.relevant)
    rel_flags = [cid in relevant for cid in retrieved]
    first_rank = next((i for i, f in enumerate(rel_flags, start=1) if f), None)
    chunk_level = qrels.evaluable
    out: dict[str, float] = {}
    for k in metric_ks(k_values):
        if chunk_level:
            flags = rel_flags[:k]
            n_rel = sum(flags)
            out[f"recall@{k}"] = n_rel / len(relevant) if relevant else 0.0
            out[f"precision@{k}"] = n_rel / k
            dcg = sum(1.0 / math.log2(i + 2) for i, f in enumerate(flags) if f)
            idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
            out[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
            out[f"mrr@{k}"] = 1.0 / first_rank if first_rank and first_rank <= k else 0.0
            out[f"hit@{k}"] = 1.0 if n_rel else 0.0
            hits = 0
            ap = 0.0
            for i, f in enumerate(flags, start=1):
                if f:
                    hits += 1
                    ap += hits / i
            out[f"map@{k}"] = ap / min(len(relevant), k) if relevant else 0.0
        if qrels.references:
            cov = reference_coverage(retrieved, qrels, k)
            out[f"partialcov@{k}"] = sum(f for f, _ in cov) / len(cov)
            out[f"cov@{k}"] = sum(c for _, c in cov) / len(cov)
            out[f"allev@{k}"] = 1.0 if all(c for _, c in cov) else 0.0
    return out


def missing_evidence(retrieved: Sequence[str], qrels: QueryQrels, k: int) -> list[str]:
    """References (mapped or not) that the top ``k`` chunks do not cover completely."""
    return [
        r.evidence_id
        for r, (_, complete) in zip(
            qrels.references, reference_coverage(retrieved, qrels, k), strict=True
        )
        if not complete
    ]


def mean_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    """Per-metric mean over the rows that define it (chunk metrics are absent for queries whose
    references all failed mapping)."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        out[k] = sum(vals) / len(vals)
    return out