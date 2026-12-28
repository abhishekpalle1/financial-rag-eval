"""FastAPI ``POST /query`` endpoint wrapping the QueryService.

Run with ``finder-lab serve --config configs/generation/rag_baseline.yaml`` (requires built
indexes and, for Gemini, ``FINDER_ALLOW_NETWORK=1`` and ``GEMINI_API_KEY``).
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from finder_lab.generation.generator import CitationRecord
from finder_lab.generation.service import QueryService

logger = logging.getLogger("finder_lab.api")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_json_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("finder_lab")
    root.handlers[:] = [handler]
    root.setLevel(level)
    root.propagate = False


def log(level: int, msg: str, **fields: Any) -> None:
    logger.log(level, msg, extra={"extra_fields": fields})


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    ticker_hint: str | None = None
    fiscal_year_hint: int | None = Field(default=None, ge=1990, le=2100)
    top_k: int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationRecord]
    abstained: bool
    confidence: float
    latency_ms: dict[str, float]


def create_app(service: QueryService) -> FastAPI:
    app = FastAPI(title="FinDER grounded QA", version="0.1.0")

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001 - logged and converted to a 500
            logger.exception(
                "unhandled_error", extra={"extra_fields": {"request_id": rid, "path": request.url.path}}
            )
            return JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
        response.headers["x-request-id"] = rid
        log(logging.INFO, "request", request_id=rid, path=request.url.path,
            status=response.status_code, ms=round((time.perf_counter() - t0) * 1000, 2))
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "retriever": service.pipeline.name,
            "n_chunks": len(service.pipeline.store),
            "llm": service.generator.llm.name,
        }

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        res = service.run(req.query, req.ticker_hint, req.fiscal_year_hint, req.top_k)
        gen = res.generation
        if gen.error or res.retrieval.fallback_triggered:
            log(logging.WARNING, "degraded", error=gen.error,
                retrieval_fallback=res.retrieval.fallback_triggered, abstain_reason=gen.abstain_reason)
        return QueryResponse(
            answer=gen.answer,
            citations=gen.citations,
            abstained=gen.abstained,
            confidence=gen.confidence,
            latency_ms=res.latency_ms,
        )

    return app