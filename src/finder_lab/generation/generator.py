"""Grounded, cited answer generation with abstention and graceful degradation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from pydantic import BaseModel

from finder_lab.config import GenerationConfig
from finder_lab.generation.citations import cited_sentence_ratio, parse_citations
from finder_lab.generation.numeric import extract_numbers, unsupported_numbers
from finder_lab.generation.prompts import SYSTEM_PROMPT, ContextItem, build_context, build_prompt
from finder_lab.indexing.store import ChunkStore
from finder_lab.llm import (
    REFUSAL_TEXT,
    LLMClient,
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from finder_lab.schemas import Hit
from finder_lab.utils.tokenization import Tokenizer

DEGRADED_TEXT = (
    "The answer service is temporarily unavailable (upstream model timeout or rate limit); "
    "no answer was generated. The retrieved excerpts are returned as citations."
)


class CitationRecord(BaseModel):
    ref_id: int
    chunk_id: str
    chunk_ids: list[str]
    filing_id: str
    ticker: str | None = None
    fiscal_year: int | None = None
    section: str | None = None
    start: int
    end: int
    text: str


@dataclass
class GenerationResult:
    answer: str
    abstained: bool
    abstain_reason: str | None
    citations: list[CitationRecord]
    confidence: float
    context: list[ContextItem]
    context_truncated: bool
    invalid_refs: list[int] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    error: str | None = None
    latency_ms: float = 0.0


def is_refusal(text: str) -> bool:
    norm = " ".join(text.lower().split())
    return norm.startswith(" ".join(REFUSAL_TEXT.lower().split())[:60]) or (
        "cannot answer this question from the provided" in norm
    )


def to_citation(item: ContextItem, max_chars: int = 600) -> CitationRecord:
    return CitationRecord(
        ref_id=item.ref_id,
        chunk_id=item.chunk_id,
        chunk_ids=item.chunk_ids,
        filing_id=item.filing_id,
        ticker=item.ticker,
        fiscal_year=item.fiscal_year,
        section=item.section,
        start=item.start,
        end=item.end,
        text=item.text[:max_chars],
    )


class GroundedGenerator:
    def __init__(self, llm: LLMClient, cfg: GenerationConfig, store: ChunkStore, tok: Tokenizer):
        self.llm = llm
        self.cfg = cfg
        self.store = store
        self.tok = tok

    def _abstain(self, reason, context, truncated, t0, error=None, text=REFUSAL_TEXT):
        cites = [to_citation(c) for c in context] if error else []
        return GenerationResult(
            answer=text,
            abstained=True,
            abstain_reason=reason,
            citations=cites,
            confidence=0.0,
            context=context,
            context_truncated=truncated,
            error=error,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def generate(self, question: str, hits: list[Hit], top_k: int | None = None) -> GenerationResult:
        t0 = time.perf_counter()
        context, truncated = build_context(
            hits,
            self.store,
            top_k or self.cfg.top_k,
            self.cfg.hydrate_neighbors,
            self.cfg.max_context_tokens,
            self.tok,
        )
        if not context or hits[0].score < self.cfg.min_evidence_score:
            return self._abstain("no_evidence", context, truncated, t0)
        try:
            answer = self.llm.generate(
                build_prompt(question, context), SYSTEM_PROMPT, None, self.cfg.llm.timeout_s
            ).strip()
        except LLMTimeoutError:
            return self._abstain("llm_timeout", context, truncated, t0, "timeout", DEGRADED_TEXT)
        except LLMRateLimitError:
            return self._abstain("llm_rate_limited", context, truncated, t0, "rate_limited", DEGRADED_TEXT)
        except LLMError as exc:
            return self._abstain("llm_error", context, truncated, t0, f"error:{exc}", DEGRADED_TEXT)

        if not answer or is_refusal(answer):
            return self._abstain("model_refusal", context, truncated, t0)
        by_ref = {c.ref_id: c for c in context}
        cited = parse_citations(answer)
        valid = [r for r in cited if r in by_ref]
        invalid = [r for r in cited if r not in by_ref]
        if self.cfg.require_citations and not valid:
            res = self._abstain("no_valid_citations", context, truncated, t0)
            res.invalid_refs = invalid
            return res
        cited_text = "\n".join(by_ref[r].text for r in valid)
        unsupported = unsupported_numbers(answer, cited_text, self.cfg.numeric.rel_tol)
        n_numbers = len(extract_numbers(answer))
        grounded_ratio = 1.0 - len(unsupported) / n_numbers if n_numbers else 1.0
        confidence = round(0.5 * cited_sentence_ratio(answer) + 0.5 * grounded_ratio, 4)
        return GenerationResult(
            answer=answer,
            abstained=False,
            abstain_reason=None,
            citations=[to_citation(by_ref[r]) for r in valid],
            confidence=confidence,
            context=context,
            context_truncated=truncated,
            invalid_refs=invalid,
            unsupported_numbers=unsupported,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )