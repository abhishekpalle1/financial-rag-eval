"""Paired significance testing between two runs over the same queries (anchored to E3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def paired_permutation_test(
    a: Sequence[float], b: Sequence[float], n_permutations: int = 10000, seed: int = 0
) -> float:
    """Two-sided paired sign-flip permutation test on mean(b - a). Returns the p-value."""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    if d.size == 0 or not np.any(d):
        return 1.0
    observed = abs(d.mean())
    rng = np.random.default_rng(seed)
    count = 0
    batch = max(1, min(n_permutations, 2_000_000 // max(d.size, 1)))
    done = 0
    while done < n_permutations:
        m = min(batch, n_permutations - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(m, d.size))
        count += int(np.sum(np.abs((signs * d).mean(axis=1)) >= observed - 1e-12))
        done += m
    return (count + 1) / (n_permutations + 1)


def bootstrap_ci(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    if d.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    batch = max(1, 2_000_000 // d.size)
    for s in range(0, n_boot, batch):
        m = min(batch, n_boot - s)
        idx = rng.integers(0, d.size, size=(m, d.size))
        means[s : s + m] = d[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def compare_runs(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    metrics: Sequence[str],
    n_permutations: int = 10000,
    slice_filter: str | None = None,
) -> dict[str, Any]:
    """Pair per-query rows by ``query_id`` and test each metric (B minus A).

    Each metric is paired over the queries where both runs define it (chunk metrics are absent for
    queries whose references all failed mapping)."""
    a = {r["query_id"]: r for r in rows_a}
    b = {r["query_id"]: r for r in rows_b}
    common = sorted(a.keys() & b.keys())
    if slice_filter in ("qualitative", "quantitative"):
        want = slice_filter == "quantitative"
        common = [q for q in common if bool(a[q].get("quantitative")) == want]
    out: dict[str, Any] = {"n_paired": len(common), "slice": slice_filter or "all", "metrics": {}}
    for m in metrics:
        qs = [q for q in common if m in a[q]["metrics"] and m in b[q]["metrics"]]
        va = [a[q]["metrics"][m] for q in qs]
        vb = [b[q]["metrics"][m] for q in qs]
        lo, hi = bootstrap_ci(va, vb, n_boot=min(n_permutations, 10000))
        out["metrics"][m] = {
            "n_paired": len(qs),
            "mean_a": float(np.mean(va)) if va else None,
            "mean_b": float(np.mean(vb)) if vb else None,
            "delta": float(np.mean(vb) - np.mean(va)) if va else None,
            "p_value": paired_permutation_test(va, vb, n_permutations),
            "ci95": [lo, hi],
        }
    return out