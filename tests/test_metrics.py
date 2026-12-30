"""Hand-computed IR metrics, qrels construction / exclusion reasons and span-based reference
coverage (PartialCov / Cov / AllEv, metric schema 2)."""

from __future__ import annotations

import math
import random

import pytest

from finder_lab.chunking.layout_hybrid import LayoutHybridChunker
from finder_lab.config import QrelsConfig
from finder_lab.evaluation.metrics import (
    COVERAGE_PREFIXES,
    METRIC_SCHEMA,
    MetricSchemaError,
    mean_metrics,
    metric_ks,
    metric_schema_version,
    missing_evidence,
    query_metrics,
    reference_coverage,
)
from finder_lab.evaluation.qrels import (
    EvidenceQrel,
    QueryQrels,
    build_qrels,
    chunk_source_segments,
    qrels_report,
)
from finder_lab.evaluation.reporting import check_metric_schemas, render_table
from finder_lab.schemas import Chunk, ElementType, Gold, MappingStatus, Span
from test_chunking import SMALL, big_table_filing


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
    assert not any(k.startswith(COVERAGE_PREFIXES) for k in m)  # no references -> no coverage
    for key in ("recall@10", "ndcg@10", "precision@10"):
        assert key in m


def test_every_metric_at_every_k_including_ndcg_at_50():
    q = qq(["a"], ["b"])
    retrieved = ["a"] + [f"n{i}" for i in range(30)] + ["b"]  # relevant at ranks 1 and 32
    m = query_metrics(retrieved, q, [5, 20, 50])
    for k in (5, 10, 20, 50):
        chunk_fams = ("recall", "precision", "ndcg", "mrr", "map", "hit")
        assert {f"{fam}@{k}" for fam in chunk_fams} <= m.keys()
    assert m["recall@5"] == 0.5 and m["recall@50"] == 1.0
    assert m["precision@50"] == pytest.approx(2 / 50) and m["precision@20"] == pytest.approx(1 / 20)
    assert m["ndcg@20"] == pytest.approx(1 / (1 + 1 / math.log2(3)))
    assert m["ndcg@50"] == pytest.approx((1 + 1 / math.log2(33)) / (1 + 1 / math.log2(3)))
    assert m["map@50"] == pytest.approx((1 + 2 / 32) / 2)


def test_mrr_at_each_depth_uses_first_relevant_rank_within_k():
    q = qq(["a"], ["b"])
    # relevant at ranks 12 and 33
    retrieved = [f"n{i}" for i in range(11)] + ["a"] + [f"m{i}" for i in range(20)] + ["b"]
    m = query_metrics(retrieved, q, [5, 10, 20, 50])
    assert m["mrr@5"] == m["mrr@10"] == 0.0
    assert m["mrr@20"] == m["mrr@50"] == pytest.approx(1 / 12)
    early = query_metrics(["x", "a", "b"], q, [5, 50])
    assert early["mrr@5"] == early["mrr@10"] == early["mrr@50"] == pytest.approx(0.5)


def test_no_hits():
    m = query_metrics(["x", "y"], qq(["a"]), [5])
    assert m["recall@5"] == m["mrr@5"] == m["mrr@10"] == m["ndcg@5"] == m["map@5"] == 0.0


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


# --- span-based reference coverage (metric schema 2) -----------------------------------------


def ref(i: int, start: int, end: int, filing: str = "F", qid: str = "q",
        status: MappingStatus = MappingStatus.EXACT) -> Gold:
    return Gold(query_id=qid, evidence_id=f"{qid}:{i}", reference_text="r", filing_id=filing,
                source_spans=[Span(start=start, end=end)], mapping_status=status)


def tchunk(cid: str, text: str, start: int, end: int, filing: str = "F",
           enriched: str | None = None) -> Chunk:
    body = text[start:end]
    return Chunk(chunk_id=cid, filing_id=filing, start=start, end=end, text=body,
                 enriched_text=enriched or body)


def coverage_qrels(golds, chunks, texts=None, qid: str = "q") -> QueryQrels:
    return build_qrels(golds, chunks, QrelsConfig(), [qid], filing_texts=texts)[qid]


def cov_at(q: QueryQrels, retrieved: list[str], k: int = 10) -> tuple[float, float, float]:
    m = query_metrics(retrieved, q, [k])
    return m[f"partialcov@{k}"], m[f"cov@{k}"], m[f"allev@{k}"]


def n_alnum(s: str) -> int:
    return sum(ch.isalnum() for ch in s)


NOISE = [chunk(f"x{i}", "F", 5000 + 100 * i, 5100 + 100 * i) for i in range(6)]
REFS = [ref(0, 0, 300), ref(1, 1000, 1200), ref(2, 2000, 2200)]


def test_acceptance_example_fixed_512():
    # R1 = F1 + F2 + F3, R2 = F4 + F5, R3 = F6 + F7 (equal, non-overlapping portions)
    fixed = [chunk("F1", "F", 0, 100), chunk("F2", "F", 100, 200), chunk("F3", "F", 200, 300),
             chunk("F4", "F", 1000, 1100), chunk("F5", "F", 1100, 1200),
             chunk("F6", "F", 2000, 2100), chunk("F7", "F", 2100, 2200), *NOISE]
    q = coverage_qrels(REFS, fixed)
    top10 = ["F1", "F4", "F6", "x0", "F2", "F5", "x1", "x2", "x3", "x4"]
    per_ref = reference_coverage(top10, q, 10)
    assert [f for f, _ in per_ref] == pytest.approx([2 / 3, 1.0, 1 / 2])
    assert [c for _, c in per_ref] == [False, True, False]
    partial, cov, allev = cov_at(q, top10)
    assert partial == pytest.approx(((2 / 3) + 1 + (1 / 2)) / 3)
    assert partial == pytest.approx(0.722222, abs=1e-6)
    assert cov == pytest.approx(1 / 3) and allev == 0.0
    assert missing_evidence(top10, q, 10) == ["q:0", "q:2"]


def test_acceptance_example_layout_hybrid():
    layout = [chunk("L1", "F", 0, 150), chunk("L2", "F", 150, 300),
              chunk("L3", "F", 1000, 1100), chunk("L4", "F", 1100, 1200),
              chunk("L5", "F", 2000, 2100), chunk("L6", "F", 2100, 2200), *NOISE]
    q = coverage_qrels(REFS, layout)
    top10 = ["L1", "x0", "L3", "L5", "x1", "L2", "L4", "x2", "L6", "x3"]
    assert cov_at(q, top10) == (1.0, 1.0, 1.0)


def test_joint_overlapping_and_redundant_chunks():
    chunks = [chunk("a", "F", 0, 100), chunk("b", "F", 80, 200), chunk("c", "F", 180, 300),
              chunk("whole", "F", 0, 300), chunk("dup", "F", 0, 100)]
    q = coverage_qrels([ref(0, 0, 300)], chunks)
    # two of three parts; the overlap [80, 100) counts once: union [0, 200) -> 200 / 300
    assert cov_at(q, ["a", "b"]) == pytest.approx((2 / 3, 0.0, 0.0))
    assert cov_at(q, ["a", "dup"]) == pytest.approx((1 / 3, 0.0, 0.0))  # redundant: no gain
    assert cov_at(q, ["a", "b", "c"]) == (1.0, 1.0, 1.0)  # jointly complete
    assert cov_at(q, ["whole"]) == (1.0, 1.0, 1.0)  # one chunk suffices; a/b/c not required
    assert cov_at(q, ["whole", "a", "b", "c", "dup"]) == (1.0, 1.0, 1.0)  # never above 1
    assert cov_at(q, ["x0"]) == (0.0, 0.0, 0.0)  # no relevant chunk retrieved


def test_unmapped_references_stay_in_denominator():
    golds = [ref(0, 0, 300), ref(1, 0, 300, status=MappingStatus.UNMAPPED),
             ref(2, 0, 300, status=MappingStatus.AMBIGUOUS)]
    chunks = [chunk("whole", "F", 0, 300)]
    q = coverage_qrels(golds, chunks)
    assert [r.failure_reason for r in q.references] == [None, "unmapped", "ambiguous"]
    assert cov_at(q, ["whole"]) == pytest.approx((1 / 3, 1 / 3, 0.0))
    assert [e.evidence_id for e in q.evidence] == ["q:0"]  # chunk metrics: mapped evidence only
    refs = qrels_report({"q": q})["references"]
    assert (refs["n_references"], refs["n_mapped"], refs["n_unmapped"]) == (3, 1, 2)
    assert refs["mapping_failure_rate"] == pytest.approx(2 / 3)
    assert refs["mapping_failures_by_reason"] == {"ambiguous": 1, "unmapped": 1}
    # every reference failed mapping: coverage is measured as 0, chunk metrics are not computed
    only = coverage_qrels([ref(0, 0, 300, status=MappingStatus.UNMAPPED)], chunks)
    m = query_metrics(["whole"], only, [10])
    assert (m["partialcov@10"], m["cov@10"], m["allev@10"]) == (0.0, 0.0, 0.0)
    assert "recall@10" not in m and "mrr@10" not in m
    assert qrels_report({"q": only})["references"]["n_queries_all_unmapped"] == 1


def test_repeated_text_in_another_filing_earns_nothing():
    text = "Net revenue increased 12 percent to 4,100 million in fiscal 2023."
    chunks = [tchunk("g", text, 0, len(text), filing="G"), tchunk("f", text, 0, len(text))]
    q = coverage_qrels([ref(0, 0, len(text))], chunks, {"F": text, "G": text})
    assert cov_at(q, ["g"]) == (0.0, 0.0, 0.0)
    assert cov_at(q, ["f"]) == (1.0, 1.0, 1.0)


def test_enrichment_header_never_counts():
    text = "Item 7. MD&A\n\nNet revenue increased 12 percent to 4,100 million.\n\nOther text."
    start, end = text.index("Net"), text.index("\n\nOther")
    header = f"[ACME 10-K 2023 | Item 7 | {text[start:end]}]"
    other = tchunk("other", text, end + 2, len(text), enriched=f"{header}\n{text[end + 2:]}")
    q = coverage_qrels([ref(0, start, end)], [other, tchunk("ref", text, start, end)], {"F": text})
    assert chunk_source_segments(other, text) == [(other.start, other.end)]
    assert cov_at(q, ["other"]) == (0.0, 0.0, 0.0)
    assert cov_at(q, ["ref"]) == (1.0, 1.0, 1.0)


def test_content_characters_ignore_gaps_between_blocks():
    text = "Revenue was 10.\n\nNet income was 5."
    gap = text.index("\n\n")
    chunks = [tchunk("a", text, 0, gap), tchunk("b", text, gap + 2, len(text))]
    q = coverage_qrels([ref(0, 0, len(text))], chunks, {"F": text})
    assert q.references[0].basis == "alnum" and q.references[0].n_chars == n_alnum(text) == 25
    assert cov_at(q, ["a", "b"]) == (1.0, 1.0, 1.0)  # the "\n\n" gap is in no chunk
    assert cov_at(q, ["a"]) == pytest.approx((12 / 25, 0.0, 0.0))
    raw = coverage_qrels([ref(0, 0, len(text))], chunks)  # no filing text: raw characters
    assert raw.references[0].basis == "raw"
    assert cov_at(raw, ["a", "b"]) == pytest.approx(((len(text) - 2) / len(text), 0.0, 0.0))


def test_layout_table_parts_credit_only_validated_header_prefix():
    f = big_table_filing()
    parts = [c for c in LayoutHybridChunker(SMALL).chunk_filing(f)
             if c.element_type == ElementType.TABLE]
    assert len(parts) > 1
    table = next(b for b in f.blocks if b.element_type == ElementType.TABLE)
    golds = [ref(0, table.start, table.end, filing=f.filing_id)]
    texts = {f.filing_id: f.text}
    q = coverage_qrels(golds, parts, texts)
    total = q.references[0].n_chars
    assert total == n_alnum(f.text[table.start : table.end])
    ids = [c.chunk_id for c in parts]
    assert cov_at(q, ids) == (1.0, 1.0, 1.0)
    # later parts repeat the unit line + header row verbatim: credited once validated
    first_rows = f.text[table.row_offsets[0].start : parts[0].end]
    assert cov_at(q, ids[1:])[0] == pytest.approx(1 - n_alnum(first_rows) / total)
    tampered = [parts[0], *(c.model_copy(update={"text": c.text.replace("2023", "2024", 1)})
                            for c in parts[1:])]
    qt = coverage_qrels(golds, tampered, texts)
    head_and_first_rows = f.text[table.start : parts[0].end]
    assert cov_at(qt, ids[1:])[0] == pytest.approx(1 - n_alnum(head_and_first_rows) / total)


def test_zero_length_and_empty_reference_lists():
    text = "Revenue  --  |  --  rose sharply."
    chunks = [tchunk("all", text, 0, len(text))]
    q = coverage_qrels([ref(0, 7, 20), ref(1, 0, len(text))], chunks, {"F": text})
    assert [r.failure_reason for r in q.references] == ["zero_length", None]
    assert ("q:0", "zero_length") in q.excluded
    assert cov_at(q, ["all"]) == pytest.approx((0.5, 0.5, 0.0))  # kept in the denominator
    raw = coverage_qrels([ref(0, 5, 5)], chunks)
    assert raw.references[0].failure_reason == "zero_length"
    empty = build_qrels([], chunks, QrelsConfig(), ["q9"])["q9"]
    assert not empty.coverage_evaluable and not empty.evaluable
    assert query_metrics(["all"], empty, [10]) == {}  # no references: not evaluated
    assert qrels_report({"q9": empty})["references"]["mapping_failure_rate"] is None


def test_all_references_fully_covered_and_dataset_aggregation():
    text = "Alpha revenue rose. Beta margin fell. Gamma cash grew."
    starts = [text.index(w) for w in ("Alpha", "Beta", "Gamma")]
    spans = [(s, e - 1) for s, e in zip(starts, [*starts[1:], len(text) + 1], strict=True)]
    golds = [ref(i, s, e, qid=qid) for qid in ("q1", "q2") for i, (s, e) in enumerate(spans)]
    chunks = [tchunk(f"c{i}", text, s, e) for i, (s, e) in enumerate(spans)]
    qrels = build_qrels(golds, chunks, QrelsConfig(), ["q1", "q2"], filing_texts={"F": text})
    m1 = query_metrics(["c0", "c1", "c2"], qrels["q1"], [5])
    m2 = query_metrics(["c0", "c2"], qrels["q2"], [5])
    assert (m1["partialcov@5"], m1["cov@5"], m1["allev@5"]) == (1.0, 1.0, 1.0)
    assert (m2["partialcov@5"], m2["cov@5"], m2["allev@5"]) == pytest.approx((2 / 3, 2 / 3, 0.0))
    agg = mean_metrics([m1, m2, {"partialcov@5": 0.0, "cov@5": 0.0, "allev@5": 0.0}])
    assert agg["partialcov@5"] == pytest.approx((1 + 2 / 3) / 3)
    assert agg["cov@5"] == pytest.approx((1 + 2 / 3) / 3)
    assert agg["allev@5"] == pytest.approx(1 / 3)  # fraction of queries fully covered
    assert agg["recall@5"] == pytest.approx((1 + 2 / 3) / 2)  # only rows that define it


def test_coverage_invariants_and_monotonic_in_k():
    rng = random.Random(7)
    text = " ".join(f"w{i}" for i in range(300))
    chunks = []
    for i in range(40):
        s = rng.randrange(0, len(text) - 20)
        chunks.append(tchunk(f"c{i}", text, s, min(len(text), s + rng.randrange(10, 200))))
    golds = []
    for j in range(4):
        s = rng.randrange(0, len(text) - 40)
        golds.append(ref(j, s, min(len(text), s + rng.randrange(30, 300))))
    q = coverage_qrels(golds, chunks, {"F": text})
    ks = list(range(1, 41))
    ids = [c.chunk_id for c in chunks]
    for _ in range(25):
        rng.shuffle(ids)
        m = query_metrics(ids, q, ks)
        prev = (0.0, 0.0, 0.0)
        for k in ks:
            cur = (m[f"partialcov@{k}"], m[f"cov@{k}"], m[f"allev@{k}"])
            assert 0.0 <= cur[1] <= cur[0] <= 1.0 and cur[2] in (0.0, 1.0)
            assert all(c >= p - 1e-12 for c, p in zip(cur, prev, strict=True))
            prev = cur


def _summary(run_id: str, chunking: str, value: float, schema: bool = True) -> dict:
    metrics = {f"{m}@{k}": value for m in ("partialcov", "cov", "allev") for k in (5, 10, 20, 50)}
    metrics |= {f"{m}@10": value for m in ("recall", "precision", "ndcg", "mrr", "hit")}
    s = {"run_id": run_id, "label": chunking, "chunking": chunking, "reportable": False,
         "slices": {"all": {"metrics": metrics, "latency_ms": {"total": {"p95": 12.0}}}}}
    if schema:
        s["metric_schema"] = METRIC_SCHEMA
    return s


def test_metric_schema_compatibility():
    current, legacy = _summary("new", "x", 0.5), _summary("old", "x", 0.5, schema=False)
    assert metric_schema_version(current) == 2 and metric_schema_version(legacy) == 1
    assert check_metric_schemas([current]) == []
    with pytest.raises(MetricSchemaError, match="old"):
        check_metric_schemas([current, legacy])
    assert check_metric_schemas([current, legacy], allow_mismatch=True) == ["old"]
    md = render_table("ladder", [legacy])
    assert "| 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000‡ | 0.5000‡ |" in md
    assert "reference-hit" in md


def test_render_chunking_tables_with_delta():
    md = render_table("chunking", [_summary("r1", "fixed_512", 0.25),
                                   _summary("r2", "layout_hybrid", 0.75)])
    assert "Stage 1A" in md and "Stage 1B" in md and "PartialCov@50" in md
    assert "| Δ layout_hybrid − fixed_512 | " + " | ".join(["+0.5000"] * 12) + " | — | — |" in md
    assert "| fixed_512 † | 0.2500 |" in md and "| 12.0 | r1 | false |" in md
