"""BM25 (Lucene variant). Uses ``bm25s`` when installed; otherwise an equivalent numpy backend."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from finder_lab.indexing.inverted import InvertedIndex, top_k
from finder_lab.utils.tokenization import lexical_tokens


def bm25s_available() -> bool:
    try:
        import bm25s  # noqa: F401
    except ImportError:
        return False
    return True


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75, remove_stopwords: bool = True,
                 backend: str = "auto"):
        if backend == "auto":
            backend = "bm25s" if bm25s_available() else "numpy"
        self.backend = backend
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self._tf: InvertedIndex | None = None
        self._doc_len: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._bm25s: Any = None
        self._corpus_terms: list[list[str]] | None = None

    def _terms(self, text: str) -> list[str]:
        return lexical_tokens(text, self.remove_stopwords)

    @property
    def n_docs(self) -> int:
        if self._tf is not None:
            return self._tf.n_docs
        return len(self._corpus_terms or [])

    def fit(self, texts: list[str]) -> BM25Index:
        corpus_terms = [self._terms(t) for t in texts]
        if self.backend == "bm25s":
            self._corpus_terms = corpus_terms
            self._fit_bm25s()
        else:
            self._tf = InvertedIndex.from_doc_weights([Counter(t) for t in corpus_terms])
            self._doc_len = np.asarray([len(t) for t in corpus_terms], dtype=np.float32)
            self._compute_weights()
        return self

    def _fit_bm25s(self) -> None:
        import bm25s

        self._bm25s = bm25s.BM25(k1=self.k1, b=self.b, method="lucene")
        self._bm25s.index(self._corpus_terms, show_progress=False)

    def _compute_weights(self) -> None:
        assert self._tf is not None and self._doc_len is not None
        n = self._tf.n_docs
        df = self._tf.doc_freq().astype(np.float32)
        idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        term_of_posting = np.repeat(np.arange(len(df)), np.diff(self._tf.indptr))
        tf = self._tf.weights
        avgdl = float(self._doc_len.mean()) if n else 1.0
        dl = self._doc_len[self._tf.doc_ids]
        denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(avgdl, 1e-9))
        self._weights = (idf[term_of_posting] * tf * (self.k1 + 1.0) / denom).astype(np.float32)

    def set_params(self, k1: float, b: float) -> None:
        """Re-weight without re-tokenising (used by E5 dev tuning)."""
        self.k1, self.b = k1, b
        if self.backend == "bm25s":
            self._fit_bm25s()
        else:
            self._compute_weights()

    def scores(self, query: str) -> np.ndarray:
        q = self._terms(query)
        if self.backend == "bm25s":
            known = [t for t in q if t in self._bm25s.vocab_dict]
            if not known:
                return np.zeros(self.n_docs, dtype=np.float32)
            return np.asarray(self._bm25s.get_scores(known), dtype=np.float32)
        assert self._tf is not None
        return self._tf.score(Counter(q), self._weights)

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        return top_k(self.scores(query), k, mask)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        meta = {"backend": self.backend, "k1": self.k1, "b": self.b,
                "remove_stopwords": self.remove_stopwords}
        (path / "bm25.json").write_text(json.dumps(meta), encoding="utf-8")
        if self.backend == "bm25s":
            self._bm25s.save(str(path / "bm25s"))
            (path / "corpus_terms.json").write_text(json.dumps(self._corpus_terms), encoding="utf-8")
        else:
            assert self._tf is not None and self._doc_len is not None
            self._tf.save(path / "tf")
            np.save(path / "doc_len.npy", self._doc_len)

    @classmethod
    def load(cls, path: str | Path) -> BM25Index:
        path = Path(path)
        meta = json.loads((path / "bm25.json").read_text(encoding="utf-8"))
        idx = cls(meta["k1"], meta["b"], meta["remove_stopwords"], meta["backend"])
        if idx.backend == "bm25s":
            import bm25s

            idx._bm25s = bm25s.BM25.load(str(path / "bm25s"))
            idx._corpus_terms = json.loads((path / "corpus_terms.json").read_text(encoding="utf-8"))
        else:
            idx._tf = InvertedIndex.load(path / "tf")
            idx._doc_len = np.load(path / "doc_len.npy")
            idx._compute_weights()
        return idx