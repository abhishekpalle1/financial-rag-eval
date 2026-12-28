"""Term-major inverted index with per-posting weights (numpy CSR layout)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


class InvertedIndex:
    def __init__(
        self,
        vocab: dict[str, int],
        indptr: np.ndarray,
        doc_ids: np.ndarray,
        weights: np.ndarray,
        n_docs: int,
    ):
        self.vocab = vocab
        self.indptr = indptr
        self.doc_ids = doc_ids
        self.weights = weights
        self.n_docs = n_docs

    @classmethod
    def from_doc_weights(cls, docs: Sequence[Mapping[str, float]]) -> InvertedIndex:
        vocab: dict[str, int] = {}
        term_ids: list[int] = []
        doc_ids: list[int] = []
        weights: list[float] = []
        for d, terms in enumerate(docs):
            for term, w in terms.items():
                if w == 0:
                    continue
                tid = vocab.setdefault(term, len(vocab))
                term_ids.append(tid)
                doc_ids.append(d)
                weights.append(float(w))
        t = np.asarray(term_ids, dtype=np.int64)
        order = np.argsort(t, kind="stable")
        counts = np.bincount(t, minlength=len(vocab)) if len(t) else np.zeros(len(vocab), np.int64)
        indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        return cls(
            vocab,
            indptr,
            np.asarray(doc_ids, dtype=np.int32)[order],
            np.asarray(weights, dtype=np.float32)[order],
            len(docs),
        )

    def postings(self, term: str) -> tuple[np.ndarray, np.ndarray]:
        tid = self.vocab.get(term)
        if tid is None:
            return np.zeros(0, np.int32), np.zeros(0, np.float32)
        s, e = self.indptr[tid], self.indptr[tid + 1]
        return self.doc_ids[s:e], self.weights[s:e]

    def doc_freq(self) -> np.ndarray:
        return np.diff(self.indptr)

    def score(self, query_weights: Mapping[str, float], weights: np.ndarray | None = None) -> np.ndarray:
        """Dot product of query term weights with posting weights (optionally overridden)."""
        w_all = self.weights if weights is None else weights
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term, qw in query_weights.items():
            tid = self.vocab.get(term)
            if tid is None:
                continue
            s, e = self.indptr[tid], self.indptr[tid + 1]
            scores[self.doc_ids[s:e]] += np.float32(qw) * w_all[s:e]  # doc ids unique per term
        return scores

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path / "postings.npz",
            indptr=self.indptr,
            doc_ids=self.doc_ids,
            weights=self.weights,
            n_docs=np.asarray([self.n_docs]),
        )
        (path / "vocab.json").write_text(json.dumps(self.vocab), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> InvertedIndex:
        path = Path(path)
        data = np.load(path / "postings.npz")
        vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        return cls(vocab, data["indptr"], data["doc_ids"], data["weights"], int(data["n_docs"][0]))


def top_k(
    scores: np.ndarray,
    k: int,
    mask: np.ndarray | None = None,
    min_score: float | None = 0.0,
) -> list[tuple[int, float]]:
    """Deterministic top-k (score desc, index asc).

    Masked-out docs are excluded; with ``min_score`` set, only docs scoring strictly above it count
    (lexical/sparse scores of 0 mean "no term overlap").
    """
    if k <= 0:
        return []
    keep = np.isfinite(scores)
    if mask is not None:
        keep &= mask
    if min_score is not None:
        keep &= scores > min_score
    valid = np.flatnonzero(keep)
    if len(valid) == 0:
        return []
    vals = scores[valid]
    if len(valid) > k:
        part = np.argpartition(-vals, k - 1)[:k]
        valid, vals = valid[part], vals[part]
    order = np.lexsort((valid, -vals))
    return [(int(valid[i]), float(vals[i])) for i in order]