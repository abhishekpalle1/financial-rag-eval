from __future__ import annotations

import numpy as np

from finder_lab.indexing.lexical import BM25Index


class BM25Retriever:
    def __init__(self, index: BM25Index, name: str = "bm25"):
        self.index = index
        self.name = name

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        return self.index.search(query, k, mask)