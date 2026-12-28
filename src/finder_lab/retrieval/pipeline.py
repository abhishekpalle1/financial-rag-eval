"""Retrieval pipeline: filter extraction -> (hard pre-filter | unfiltered) first stage -> zero-hit
fallback -> soft boosts -> optional rerank with context hydration."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from finder_lab.config import FilterConfig
from finder_lab.indexing.store import ChunkStore
from finder_lab.retrieval.base import Retriever
from finder_lab.retrieval.filter_extractor import FilterExtractor
from finder_lab.retrieval.fusion import normalize_scores
from finder_lab.retrieval.reranker import Reranker, rerank
from finder_lab.schemas import FilterSpec, Hit

CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}


@dataclass
class RetrievalResult:
    query: str
    hits: list[Hit]
    first_stage_ids: list[str]
    filter_spec: FilterSpec
    filter_applied: bool
    fallback_triggered: bool
    filter_years: list[int] = field(default_factory=list)
    candidate_pool: int | None = None
    latency_ms: dict[str, float] = field(default_factory=dict)

    @property
    def chunk_ids(self) -> list[str]:
        return [h.chunk_id for h in self.hits]


class RetrievalPipeline:
    def __init__(
        self,
        store: ChunkStore,
        retriever: Retriever,
        extractor: FilterExtractor,
        filter_cfg: FilterConfig,
        fallback: Retriever | None = None,
        reranker: Reranker | None = None,
        rerank_depth: int = 50,
        hydrate_neighbors: int = 0,
        text_field: str = "enriched_text",
        name: str | None = None,
    ):
        self.store = store
        self.retriever = retriever
        self.extractor = extractor
        self.filter_cfg = filter_cfg
        self.fallback = fallback or retriever
        self.reranker = reranker
        self.rerank_depth = rerank_depth
        self.hydrate_neighbors = hydrate_neighbors
        self.text_field = text_field
        self.name = name or retriever.name

    def hard_filter(self, spec: FilterSpec) -> tuple[np.ndarray | None, list[int]]:
        """Mask for the hard WHERE pre-filter, or None when the spec is not trusted enough."""
        min_conf = CONFIDENCE_RANK[self.filter_cfg.hard_filter_min_confidence]
        if not spec.ticker or CONFIDENCE_RANK[spec.confidence] < min_conf:
            return None, []
        years: list[int] = []
        if self.filter_cfg.apply_year_filter and spec.fiscal_years:
            lo, hi = min(spec.fiscal_years), max(spec.fiscal_years)
            years = list(range(lo, hi + self.filter_cfg.year_tolerance + 1))
        return self.store.mask_for(spec.ticker, years), years

    def _soft_boost(self, spec: FilterSpec, ranked: list[tuple[int, float]]) -> list[tuple[int, float]]:
        boost = self.filter_cfg.soft_boost
        if not ranked or boost <= 0 or not (spec.section_hint or spec.element_type_hint):
            return ranked
        norm = normalize_scores(np.asarray([s for _, s in ranked]), "minmax")
        boosted = []
        for (i, _), base in zip(ranked, norm, strict=True):
            c = self.store.chunks[i]
            bonus = 0.0
            if spec.section_hint and c.section and (
                c.section == spec.section_hint or c.section.startswith(spec.section_hint + ".")
            ):
                bonus += boost
            if spec.element_type_hint and c.element_type == spec.element_type_hint:
                bonus += boost
            boosted.append((i, float(base) + bonus))
        return sorted(boosted, key=lambda p: (-p[1], p[0]))

    def search(self, query: str, k: int, spec: FilterSpec | None = None) -> RetrievalResult:
        t0 = time.perf_counter()
        spec = spec if spec is not None else self.extractor.extract(query)
        t_filter = time.perf_counter()

        depth = max(k, self.rerank_depth if self.reranker is not None else k)
        mask, years = self.hard_filter(spec)
        filter_applied = mask is not None
        fallback = False
        if mask is not None and mask.any():
            ranked = self.retriever.search(query, depth, mask)
            if not ranked:
                fallback = True
        elif mask is not None:
            fallback, ranked = True, []
        else:
            ranked = self.retriever.search(query, depth, None)
        if fallback:
            ranked = self.fallback.search(query, depth, None)
        ranked = self._soft_boost(spec, ranked)
        t_retrieve = time.perf_counter()

        first_stage_ids = [self.store.ids[i] for i, _ in ranked]
        source = self.fallback.name if fallback else self.retriever.name
        if self.reranker is not None and ranked:
            head = ranked[: self.rerank_depth]
            texts = [
                self.store.hydrated_text(i, self.hydrate_neighbors, self.text_field) for i, _ in head
            ]
            ranked = rerank(self.reranker, query, head, texts) + ranked[self.rerank_depth :]
            source = f"{source}>{self.reranker.name}"
        t_end = time.perf_counter()

        hits = [
            Hit(chunk_id=self.store.ids[i], score=float(s), rank=r, retriever=source)
            for r, (i, s) in enumerate(ranked[:k], start=1)
        ]
        return RetrievalResult(
            query=query,
            hits=hits,
            first_stage_ids=first_stage_ids,
            filter_spec=spec,
            filter_applied=filter_applied,
            fallback_triggered=fallback,
            filter_years=years,
            candidate_pool=int(mask.sum()) if mask is not None else None,
            latency_ms={
                "filter": (t_filter - t0) * 1000,
                "retrieve": (t_retrieve - t_filter) * 1000,
                "rerank": (t_end - t_retrieve) * 1000,
                "total": (t_end - t0) * 1000,
            },
        )