from __future__ import annotations

import numpy as np
import pytest

from finder_lab.retrieval.fusion import HybridRetriever, linear_fusion, normalize_scores, rrf
from finder_lab.retrieval.reranker import TokenOverlapReranker, rerank


def test_rrf_math_and_tie_break():
    a = [(1, 9.0), (2, 8.0), (3, 7.0)]
    b = [(3, 0.9), (1, 0.8)]
    fused = dict(rrf([a, b], k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 62)
    assert [d for d, _ in rrf([[(5, 1.0)], [(4, 1.0)]], k=60)] == [4, 5]  # tie -> doc id
    weighted = dict(rrf([a, b], k=60, weights=[2.0, 0.0]))
    assert weighted[1] == pytest.approx(2 / 61)
    with pytest.raises(ValueError):
        rrf([a, b], weights=[1.0])


def test_normalize_scores_edge_cases():
    assert normalize_scores(np.array([1.0, 3.0, 2.0]), "minmax").tolist() == [0.0, 1.0, 0.5]
    assert normalize_scores(np.array([4.0, 4.0]), "minmax").tolist() == [1.0, 1.0]
    assert normalize_scores(np.array([4.0, 4.0]), "zscore").tolist() == [0.0, 0.0]
    z = normalize_scores(np.array([1.0, 2.0, 3.0]), "zscore")
    assert z.mean() == pytest.approx(0.0) and z.std() == pytest.approx(1.0)
    assert normalize_scores(np.array([]), "minmax").size == 0
    with pytest.raises(ValueError):
        normalize_scores(np.array([1.0]), "bogus")


def test_linear_fusion_missing_doc_gets_floor():
    a = [(1, 10.0), (2, 5.0), (3, 0.0)]
    b = [(4, 2.0), (1, 1.0)]
    fused = dict(linear_fusion([a, b], [0.5, 0.5], "minmax"))
    assert fused[1] == pytest.approx(0.5 * 1.0 + 0.5 * 0.0)
    assert fused[4] == pytest.approx(0.5 * 0.0 + 0.5 * 1.0)  # floor of ranking a is 0
    assert fused[2] == pytest.approx(0.5 * 0.5 + 0.5 * 0.0)
    assert [d for d, _ in linear_fusion([a, b], [0.5, 0.5])][:2] == [1, 4]


class _Fixed:
    def __init__(self, name, ranking):
        self.name, self.ranking, self.calls = name, ranking, []

    def search(self, query, k, mask=None):
        self.calls.append(k)
        return self.ranking[:k]


def test_hybrid_retriever_depth_and_name():
    x, y = _Fixed("bm25", [(1, 3.0), (2, 2.0)]), _Fixed("dense", [(2, 0.9), (3, 0.1)])
    h = HybridRetriever([x, y], depth=50)
    assert h.name == "hybrid_rrf(bm25+dense)"
    out = h.search("q", 2)
    assert x.calls == [50] and len(out) == 2 and out[0][0] == 2


def test_overlap_reranker_orders_and_keeps_ties_stable():
    r = TokenOverlapReranker()
    texts = ["unrelated text here", "total revenues grew", "revenues", "unrelated words again"]
    cands = [(10, 0.4), (11, 0.3), (12, 0.2), (13, 0.1)]
    out = rerank(r, "total revenues", cands, texts)
    assert [d for d, _ in out] == [11, 12, 10, 13]
    s = r.score("total revenues", ["total revenues"])[0]
    assert s == pytest.approx(2 / np.sqrt(2) + 0.5)
