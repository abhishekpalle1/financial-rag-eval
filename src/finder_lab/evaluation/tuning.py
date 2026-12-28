"""E5: dev-only grid search over BM25 k1/b and the linear fusion weight alpha (BM25 share)."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from finder_lab.config import ExperimentConfig, TuningConfig
from finder_lab.evaluation.metrics import query_metrics
from finder_lab.evaluation.qrels import QueryQrels
from finder_lab.evaluation.splits import guard_split
from finder_lab.indexing.store import IndexBundle
from finder_lab.retrieval.base import Retriever
from finder_lab.retrieval.factory import ComponentCache, build_filter_extractor
from finder_lab.retrieval.fusion import HybridRetriever
from finder_lab.retrieval.pipeline import RetrievalPipeline
from finder_lab.schemas import Query


class CachingRetriever:
    """Memoises a retriever whose output does not depend on the tuned parameters (dense)."""

    def __init__(self, inner: Retriever):
        self.inner = inner
        self.name = inner.name
        self._cache: dict[tuple[str, int, str], list[tuple[int, float]]] = {}

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        mkey = "" if mask is None else hashlib.sha1(np.packbits(mask).tobytes()).hexdigest()
        key = (query, k, mkey)
        if key not in self._cache:
            self._cache[key] = self.inner.search(query, k, mask)
        return self._cache[key]


def tune_e5(
    cfg: ExperimentConfig,
    bundle: IndexBundle,
    queries: list[Query],
    qrels: dict[str, QueryQrels],
    split: str = "dev",
    grid: TuningConfig | None = None,
) -> dict[str, Any]:
    guard_split(split, frozen=cfg.frozen, purpose="tuning")
    grid = grid or cfg.retrieval.tuning or TuningConfig()
    cache = ComponentCache(cfg, bundle)
    bm25 = cache.get("bm25")
    dense = CachingRetriever(cache.get("dense"))
    hybrid = HybridRetriever(
        [bm25, dense],
        method="linear",
        normalization=cfg.retrieval.fusion.normalization,
        depth=cfg.retrieval.candidate_depth,
    )
    extractor = build_filter_extractor(cfg, bundle)
    pipeline = RetrievalPipeline(
        bundle.store, hybrid, extractor, cfg.filter, fallback=hybrid, text_field=bundle.text_field
    )
    evaluable = [q for q in queries if q.query_id in qrels and qrels[q.query_id].evaluable]
    specs = {q.query_id: q.filter_spec or extractor.extract(q.text) for q in evaluable}
    k = 10
    index = bm25.index  # type: ignore[attr-defined]
    original = (index.k1, index.b)
    results = []
    try:
        for k1 in grid.k1_grid:
            for b in grid.b_grid:
                index.set_params(k1, b)
                for alpha in grid.alpha_grid:
                    hybrid.weights = [alpha, 1.0 - alpha]
                    vals = []
                    for q in evaluable:
                        res = pipeline.search(q.text, k, specs[q.query_id])
                        m = query_metrics(res.chunk_ids, qrels[q.query_id], [k])
                        vals.append(m[grid.objective])
                    score = float(np.mean(vals)) if vals else 0.0
                    results.append({"k1": k1, "b": b, "alpha": alpha, grid.objective: score})
    finally:
        index.set_params(*original)
    best = max(results, key=lambda r: (r[grid.objective], -abs(r["alpha"] - 0.5)))
    return {
        "split": split,
        "n_queries": len(evaluable),
        "objective": grid.objective,
        "grid": results,
        "best": best,
        "overrides": {
            "index.bm25.k1": best["k1"],
            "index.bm25.b": best["b"],
            "retrieval.fusion.method": "linear",
            "retrieval.fusion.weights": [best["alpha"], round(1.0 - best["alpha"], 6)],
        },
    }