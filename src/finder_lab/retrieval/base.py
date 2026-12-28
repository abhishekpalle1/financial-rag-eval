from __future__ import annotations

from typing import Protocol

import numpy as np


class Retriever(Protocol):
    """First-stage retriever over chunk positions of an ``IndexBundle``."""

    name: str

    def search(
        self, query: str, k: int, mask: np.ndarray | None = None
    ) -> list[tuple[int, float]]: ...