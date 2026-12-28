"""Reproducible dev/test query split grouped by exact (normalised) duplicate questions."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from finder_lab.schemas import Query
from finder_lab.utils.hashing import hash_obj


class LeakageError(RuntimeError):
    """Raised when test data would be used for tuning or unfrozen evaluation."""


def normalize_question(text: str) -> str:
    return " ".join(text.lower().split())


def make_splits(queries: list[Query], seed: int = 42, dev_fraction: float = 0.7) -> dict[str, Any]:
    groups: dict[str, list[str]] = defaultdict(list)
    for q in queries:
        groups[normalize_question(q.text)].append(q.query_id)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target = dev_fraction * len(queries)
    dev: list[str] = []
    test: list[str] = []
    for key in keys:
        (dev if len(dev) < target else test).extend(groups[key])
    dev, test = sorted(dev), sorted(test)
    return {
        "seed": seed,
        "dev_fraction": dev_fraction,
        "n_groups": len(keys),
        "dev": dev,
        "test": test,
        "split_hash": hash_obj({"dev": dev, "test": test}),
    }


def guard_split(split: str, *, frozen: bool, purpose: str) -> None:
    """Tuning must use dev; test evaluation requires a frozen configuration."""
    if split != "test":
        return
    if purpose == "tuning":
        raise LeakageError("Tuning on the test split is not allowed (fit k1, b, weights on dev).")
    if not frozen:
        raise LeakageError(
            "Evaluating on the test split requires a frozen config: mark the config with "
            "`frozen: true` only after Phase 1 selection is final."
        )