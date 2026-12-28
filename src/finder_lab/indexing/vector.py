"""Exact inner-product vector indexes: numpy (always available) or FAISS (optional)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from finder_lab.indexing.inverted import top_k


class VectorIndex(Protocol):
    backend: str
    vectors: np.ndarray

    def search(
        self, q: np.ndarray, k: int, mask: np.ndarray | None = None
    ) -> list[tuple[int, float]]: ...


def faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
    except ImportError:
        return False
    return True


class NumpyFlatIndex:
    backend = "numpy"

    def __init__(self, vectors: np.ndarray):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    def search(self, q: np.ndarray, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        return top_k(self.vectors @ q.astype(np.float32), k, mask, min_score=None)


class FaissFlatIndex:
    backend = "faiss"

    def __init__(self, vectors: np.ndarray):
        import faiss

        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._faiss = faiss
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)

    def search(self, q: np.ndarray, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        q = np.ascontiguousarray(q.reshape(1, -1), dtype=np.float32)
        k = min(k, self.index.ntotal)
        if k <= 0:
            return []
        if mask is None:
            scores, ids = self.index.search(q, k)
        else:
            allowed = np.flatnonzero(mask).astype(np.int64)
            if len(allowed) == 0:
                return []
            params = self._faiss.SearchParameters(sel=self._faiss.IDSelectorBatch(allowed))
            scores, ids = self.index.search(q, min(k, len(allowed)), params=params)
        pairs = [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i >= 0]
        return sorted(pairs, key=lambda p: (-p[1], p[0]))


def make_vector_index(vectors: np.ndarray, backend: str = "auto") -> VectorIndex:
    if backend == "faiss" or (backend == "auto" and faiss_available()):
        return FaissFlatIndex(vectors)
    return NumpyFlatIndex(vectors)


def save_vectors(path: str | Path, vectors: np.ndarray) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "vectors.npy", np.ascontiguousarray(vectors, dtype=np.float32))


def load_vector_index(path: str | Path, backend: str = "auto") -> VectorIndex:
    return make_vector_index(np.load(Path(path) / "vectors.npy"), backend)