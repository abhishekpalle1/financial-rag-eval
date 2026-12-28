"""QueryService: frozen Phase 1 retrieval + grounded generation (optionally via the bounded
workflow). Used by the FastAPI app and by Phase 2 evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from finder_lab.generation.generator import GenerationResult, GroundedGenerator
from finder_lab.indexing.store import normalize_ticker
from finder_lab.retrieval.pipeline import RetrievalPipeline, RetrievalResult
from finder_lab.schemas import FilterSpec


@dataclass
class ServiceResult:
    question: str
    retrieval: RetrievalResult
    generation: GenerationResult
    latency_ms: dict[str, float]
    trace: list[str] = field(default_factory=list)
    reformulations: list[str] = field(default_factory=list)


def spec_from_hints(
    pipeline: RetrievalPipeline, query: str, ticker_hint: str | None, fiscal_year_hint: int | None
) -> FilterSpec | None:
    """Explicit caller hints override extraction and are trusted (confidence high)."""
    if ticker_hint is None and fiscal_year_hint is None:
        return None
    base = pipeline.extractor.extract(query)
    update: dict[str, Any] = {"source": "hint"}
    if ticker_hint:
        update["ticker"] = normalize_ticker(ticker_hint)
        update["confidence"] = "high"
    if fiscal_year_hint:
        update["fiscal_years"] = [int(fiscal_year_hint)]
    return base.model_copy(update=update)


class QueryService:
    def __init__(self, pipeline: RetrievalPipeline, generator: GroundedGenerator, workflow=None):
        self.pipeline = pipeline
        self.generator = generator
        self.workflow = workflow

    def run(
        self,
        query: str,
        ticker_hint: str | None = None,
        fiscal_year_hint: int | None = None,
        top_k: int = 5,
    ) -> ServiceResult:
        t0 = time.perf_counter()
        spec = spec_from_hints(self.pipeline, query, ticker_hint, fiscal_year_hint)
        if self.workflow is not None:
            return self.workflow.run(query, spec, top_k)
        depth = max(top_k, self.generator.cfg.top_k)
        retrieval = self.pipeline.search(query, depth, spec)
        generation = self.generator.generate(query, retrieval.hits, top_k)
        lat = {k: round(v, 3) for k, v in retrieval.latency_ms.items() if k != "total"}
        lat["generate"] = round(generation.latency_ms, 3)
        lat["total"] = round((time.perf_counter() - t0) * 1000, 3)
        return ServiceResult(query, retrieval, generation, lat, ["retrieve", "generate"])