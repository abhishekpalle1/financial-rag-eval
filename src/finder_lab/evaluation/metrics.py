"""IR metrics over chunk-level binary relevance plus evidence-level coverage.

* ``recall@k``   = |top-k ∩ R| / |R|                (R = union of relevant chunks)
* ``precision@k``= |top-k ∩ R| / k
* ``ndcg@k``     = binary-gain DCG / ideal DCG with min(|R|, k) relevant items
* ``mrr@10``     = 1 / rank of the first relevant chunk within the top 10 (0 if none)
* ``hit@k``      = 1 if any relevant chunk is in the top k
* ``map@k``      = sum_i P@i * rel_i / min(|R|, k)
* ``cov@k``      = fraction of evidence items with >= 1 relevant chunk in the top k
* ``allev@k``    = 1 if every evidence item is covered in the top k

Chunk-level recall/precision depend on chunk granularity; compare chunking strategies primarily
on ``cov@k`` / ``allev@k`` / ``hit@k``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from finder_lab.evaluation.qrels import QueryQrels

PRECISION_MAX_K = 20
NDCG_MAX_K = 10


def metric_ks(k_values: Iterable[int]) -> list[int]:
    return sorted(frozenset(k_values) | {10})


def query_metrics(retrieved: Sequence[str], qrels: QueryQrels, k_values: Iterable[int]) -> dict[str, float]:
    relevant = frozenset(qrels.relevant)
    rel_flags = [cid in relevant for cid in retrieved]
    out: dict[str, float] = {}
    for k in metric_ks(k_values):
        flags = rel_flags[:k]
        n_rel = sum(flags)
        top = frozenset(retrieved[:k])
        out[f"recall@{k}"] = n_rel / len(relevant) if relevant else 0.0
        if k <= PRECISION_MAX_K:
            out[f"precision@{k}"] = n_rel / k
        if k <= NDCG_MAX_K:
            dcg = sum(1.0 / math.log2(i + 2) for i, f in enumerate(flags) if f)
            idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
            out[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
        out[f"hit@{k}"] = 1.0 if n_rel else 0.0
        hits = 0
        ap = 0.0
        for i, f in enumerate(flags, start=1):
            if f:
                hits += 1
                ap += hits / i
        out[f"map@{k}"] = ap / min(len(relevant), k) if relevant else 0.0
        covered = [any(c in top for c in e.chunk_ids) for e in qrels.evidence]
        out[f"cov@{k}"] = sum(covered) / len(covered) if covered else 0.0
        out[f"allev@{k}"] = 1.0 if covered and all(covered) else 0.0
    rr = 0.0
    for i, f in enumerate(rel_flags[:10], start=1):
        if f:
            rr = 1.0 / i
            break
    out["mrr@10"] = rr
    return out


def missing_evidence(retrieved: Sequence[str], qrels: QueryQrels, k: int) -> list[str]:
    top = frozenset(retrieved[:k])
    return [e.evidence_id for e in qrels.evidence if not any(c in top for c in e.chunk_ids)]


def mean_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}