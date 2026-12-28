"""Rank fusion: Reciprocal Rank Fusion and normalised linear score combination."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from finder_lab.retrieval.base import Retriever

Ranked = list[tuple[int, float]]


def rrf(rankings: Sequence[Ranked], k: int = 60, weights: Sequence[float] | None = None) -> Ranked:
    """score(d) = sum_i w_i / (k + rank_i(d)), ranks starting at 1."""
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    fused: dict[int, float] = {}
    for w, ranking in zip(weights, rankings, strict=True):
        for rank, (doc, _) in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + w / (k + rank)
    return sorted(fused.items(), key=lambda p: (-p[1], p[0]))


def normalize_scores(scores: np.ndarray, method: str) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if method == "none" or len(scores) == 0:
        return scores
    if method == "minmax":
        lo, hi = scores.min(), scores.max()
        return np.ones_like(scores) if hi - lo < 1e-12 else (scores - lo) / (hi - lo)
    if method == "zscore":
        sd = scores.std()
        return np.zeros_like(scores) if sd < 1e-12 else (scores - scores.mean()) / sd
    raise ValueError(f"Unknown normalization: {method}")


def linear_fusion(
    rankings: Sequence[Ranked], weights: Sequence[float], normalization: str = "minmax"
) -> Ranked:
    """Weighted sum of per-ranking normalised scores; a document missing from a ranking receives
    that ranking's minimum normalised score."""
    if len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    docs = sorted({d for r in rankings for d, _ in r})
    total = dict.fromkeys(docs, 0.0)
    for w, ranking in zip(weights, rankings, strict=True):
        if not ranking:
            continue
        norm = normalize_scores(np.asarray([s for _, s in ranking]), normalization)
        floor = float(norm.min())
        present = {d: float(v) for (d, _), v in zip(ranking, norm, strict=True)}
        for d in docs:
            total[d] += w * present.get(d, floor)
    return sorted(total.items(), key=lambda p: (-p[1], p[0]))


class HybridRetriever:
    def __init__(
        self,
        components: Sequence[Retriever],
        method: str = "rrf",
        rrf_k: int = 60,
        weights: Sequence[float] | None = None,
        normalization: str = "minmax",
        depth: int = 100,
        name: str | None = None,
    ):
        self.components = list(components)
        self.method = method
        self.rrf_k = rrf_k
        self.weights = list(weights) if weights is not None else [1.0] * len(self.components)
        self.normalization = normalization
        self.depth = depth
        self.name = name or f"hybrid_{method}(" + "+".join(c.name for c in self.components) + ")"

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> Ranked:
        depth = max(self.depth, k)
        rankings = [c.search(query, depth, mask) for c in self.components]
        if self.method == "rrf":
            fused = rrf(rankings, self.rrf_k, self.weights)
        else:
            fused = linear_fusion(rankings, self.weights, self.normalization)
        return fused[:k]