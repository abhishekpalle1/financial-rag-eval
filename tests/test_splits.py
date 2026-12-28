from __future__ import annotations

import pytest

from finder_lab.evaluation.splits import LeakageError, guard_split, make_splits
from finder_lab.schemas import Query


def queries():
    qs = [Query(query_id=f"q{i:03d}", text=f"Question number {i}?") for i in range(20)]
    qs.append(Query(query_id="q900", text="question   NUMBER 3?"))  # duplicate of q003
    return qs


def test_splits_deterministic_and_disjoint():
    a, b = make_splits(queries(), seed=7), make_splits(queries(), seed=7)
    assert a == b
    assert not frozenset(a["dev"]) & frozenset(a["test"])
    assert len(a["dev"]) + len(a["test"]) == 21
    assert a["split_hash"] != make_splits(queries(), seed=8)["split_hash"]


def test_duplicates_share_a_split():
    s = make_splits(queries(), seed=1)
    side = "dev" if "q003" in s["dev"] else "test"
    assert "q900" in s[side]
    assert s["n_groups"] == 20


def test_guard_split():
    guard_split("dev", frozen=False, purpose="tuning")
    guard_split("test", frozen=True, purpose="evaluation")
    with pytest.raises(LeakageError):
        guard_split("test", frozen=True, purpose="tuning")
    with pytest.raises(LeakageError):
        guard_split("test", frozen=False, purpose="evaluation")
