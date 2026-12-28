"""Second-stage rerankers. ``CrossEncoderReranker`` loads lazily; ``TokenOverlapReranker`` is a
deterministic offline stand-in for tests and dry runs (not a reportable E7 result)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol

from finder_lab.config import RerankerConfig
from finder_lab.utils.env import network_allowed
from finder_lab.utils.tokenization import lexical_tokens


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class TokenOverlapReranker:
    name = "token-overlap"

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = lexical_tokens(query)
        q_terms = frozenset(q)
        q_bigrams = frozenset(zip(q, q[1:], strict=False))
        out = []
        for text in texts:
            d = lexical_tokens(text)
            uni = len(q_terms & frozenset(d)) / math.sqrt(max(len(q_terms), 1))
            bi = len(q_bigrams & frozenset(zip(d, d[1:], strict=False)))
            out.append(uni + 0.5 * bi)
        return out


class CrossEncoderReranker:  # pragma: no cover - requires sentence-transformers + weights
    def __init__(self, cfg: RerankerConfig, max_length: int = 1024, device: str | None = None):
        self.cfg = cfg
        self.name = cfg.model
        self.max_length = max_length
        self.device = device
        self._model = None

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            local_only = not network_allowed() and not Path(self.cfg.model).exists()
            self._model = CrossEncoder(
                self.cfg.model,
                max_length=self.max_length,
                device=self.device,
                local_files_only=local_only,
            )
        scores = self._model.predict(
            [(query, t) for t in texts], batch_size=self.cfg.batch_size, show_progress_bar=False
        )
        return [float(s) for s in scores]


def build_reranker(cfg: RerankerConfig) -> Reranker | None:
    if not cfg.enabled:
        return None
    if cfg.kind == "token_overlap":
        return TokenOverlapReranker()
    return CrossEncoderReranker(cfg)


def rerank(
    reranker: Reranker, query: str, candidates: list[tuple[int, float]], texts: list[str]
) -> list[tuple[int, float]]:
    """Order by reranker score desc; ties keep first-stage order."""
    scores = reranker.score(query, texts)
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
    return [(candidates[i][0], float(scores[i])) for i in order]