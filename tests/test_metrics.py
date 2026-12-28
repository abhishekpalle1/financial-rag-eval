"""Hand-computed IR metrics and qrels construction / exclusion reasons."""

from __future__ import annotations

import math

import pytest

from finder_lab.config import QrelsConfig
from finder_lab.evaluation.metrics import metric_ks, missing_evidence, query_metrics
from finder_lab.evaluation.qrels import EvidenceQrel, QueryQrels, build_qrels, qrels_report
from finder_lab.schemas import Chunk, Gold, MappingStatus, Span


def qq(*evidence_chunks: list[str]) -> QueryQrels:
    return QueryQrels(
        "q", [EvidenceQrel(f"q:{i}", "F", "exact", list(c), 1.0) for i, c in enumerate(evidence_chunks)]
    )


def test_metric_ks_always_includes_10():
    assert metric_ks([5, 20]) == [5, 10, 20]


def test_hand_computed_metrics():
    # relevant = {a, b, c}; retrieved hits at ranks 2 and 4
    q = qq(["a", "b"], ["c"])
    retrieved = ["x", "a", "y", "c", "z"]
    m = query_metrics(retrieved, q, [5])
    assert m["recall@5"] == pytest.approx(2 / 3)
    assert m["precision@5"] == pytest.approx(2 / 5)
    assert m["hit@5"] == 1.0
    assert m["mrr@10"] == pytest.approx(0.5)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert m["ndcg@5"] == pytest.approx(dcg / idcg)
    assert m["map@5"] == pytest.approx((1 / 2 + 2 / 4) / 3)
    assert m["cov@5"] == 1.0 and m["allev@5"] == 1.0
    for key in ("recall@10", "ndcg@10", "precision@10"):
        assert key in m


def test_partial_evidence_coverage_and_k_limits():
    q = qq(["a"], ["b"])
    retrieved = ["a"] + [f"n{i}" for i in range(30)] + ["b"]
    m = query_metrics(retrieved, q, [5, 50])
    assert m["cov@5"] == 0.5 and m["allev@5"] == 0.0
    assert m["cov@50"] == 1.0 and m["allev@50"] == 1.0
    assert "precision@50" not in m and "ndcg@50" not in m
    assert missing_evidence(retrieved, q, 5) == ["q:1"]


def test_no_hits():
    m = query_metrics(["x", "y"], qq(["a"]), [5])
    assert m["recall@5"] == m["mrr@10"] == m["ndcg@5"] == m["map@5"] == 0.0


def chunk(cid: str, filing: str, start: int, end: int) -> Chunk:
    return Chunk(chunk_id=cid, filing_id=filing, start=start, end=end, text="t", enriched_text="t")


def gold(eid: str, status: MappingStatus, spans=((100, 200),), filing="F", reviewed=False) -> Gold:
    return Gold(
        query_id=eid.split(":")[0], evidence_id=eid, reference_text="r", filing_id=filing,
        source_spans=[Span(start=s, end=e) for s, e in spans], mapping_status=status, reviewed=reviewed,
    )


def test_build_qrels_overlap_and_exclusions():
    chunks = [chunk("c1", "F", 0, 110), chunk("c2", "F", 110, 190), chunk("c3", "F", 190, 300),
              chunk("c4", "F", 300, 400)]
    golds = [
        gold("q1:0", MappingStatus.EXACT),  # c1 overlaps 10 (<20), c2 80, c3 10 -> only c2
        gold("q2:0", MappingStatus.EXACT, spans=((195, 205),)),  # short span: min(20, 10) = 10
        gold("q3:0", MappingStatus.FUZZY),
        gold("q3:1", MappingStatus.FUZZY, reviewed=True),
        gold("q4:0", MappingStatus.AMBIGUOUS),
        gold("q5:0", MappingStatus.UNMAPPED, spans=()),
        gold("q6:0", MappingStatus.EXACT, filing="OTHER"),
        gold("q7:0", MappingStatus.EXACT, spans=((500, 600),)),
    ]
    qrels = build_qrels(golds, chunks, QrelsConfig())
    assert qrels["q1"].relevant == ["c2"]
    assert qrels["q1"].evidence[0].best_coverage == pytest.approx(0.8)
    assert qrels["q2"].relevant == ["c3"]
    assert qrels["q3"].excluded == [("q3:0", "fuzzy_unreviewed")]
    assert qrels["q3"].evaluable
    assert qrels["q4"].excluded == [("q4:0", "ambiguous")]
    assert qrels["q5"].excluded == [("q5:0", "unmapped")]
    assert qrels["q6"].excluded == [("q6:0", "filing_not_indexed")]
    assert qrels["q7"].excluded == [("q7:0", "no_overlapping_chunk")]
    report = qrels_report(qrels)
    assert report["n_evaluable_queries"] == 3
    assert report["excluded_by_reason"]["ambiguous"] == 1

    incl = build_qrels(golds, chunks, QrelsConfig(fuzzy_policy="include", include_ambiguous=True))
    assert incl["q3"].relevant == ["c2"] and len(incl["q3"].evidence) == 2
    assert incl["q4"].evaluable
    excl = build_qrels(golds, chunks, QrelsConfig(fuzzy_policy="exclude"))
    assert ("q3:1", "fuzzy_excluded") in excl["q3"].excluded


def test_build_qrels_restricts_to_query_ids():
    golds = [gold("q1:0", MappingStatus.EXACT), gold("q2:0", MappingStatus.EXACT)]
    qrels = build_qrels(golds, [chunk("c", "F", 0, 300)], QrelsConfig(), query_ids=["q2", "q9"])
    assert sorted(qrels) == ["q2", "q9"]
    assert not qrels["q9"].evaluable
