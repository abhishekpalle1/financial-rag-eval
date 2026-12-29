from __future__ import annotations

import pytest

from finder_lab.evaluation.failure_analysis import (
    audit_sample,
    candidate_tags,
    classify,
    diff_runs,
    is_failure,
    tag_counts,
)
from finder_lab.evaluation.significance import bootstrap_ci, compare_runs, paired_permutation_test


def row(qid="q1", allev=0.0, status="exact", coverage=1.0, first_stage=(), retrieved=(), **kw):
    r = {
        "query_id": qid,
        "k": 10,
        "metrics": {"allev@10": allev, "recall@10": allev},
        "evidence": [{"evidence_id": f"{qid}:0", "status": status, "best_coverage": coverage,
                      "chunk_ids": ["gold"]}],
        "missing_evidence": [] if allev == 1.0 else [f"{qid}:0"],
        "first_stage_ids": list(first_stage),
        "retrieved_ids": list(retrieved),
    }
    r.update(kw)
    return r


def test_precedence_order():
    r = row(status="fuzzy", coverage=0.2, recall_cliff=True, relevant_truncated=True)
    assert candidate_tags(r) == ["MAPPING_ERROR", "FILTER_CLIFF", "CHUNKING_MISS", "RETRIEVAL_MISS",
                                 "CONTEXT_TRUNCATION"]
    assert classify(r) == "MAPPING_ERROR"


@pytest.mark.parametrize(
    ("kwargs", "tag"),
    [
        ({}, "RETRIEVAL_MISS"),
        ({"first_stage": ["gold"], "reranked": True}, "RERANKER_DROP"),
        ({"coverage": 0.3}, "CHUNKING_MISS"),
        ({"allev": 1.0, "faithfulness_ok": False}, "GENERATION_FAITHFULNESS"),
        ({"allev": 1.0, "numeric_ok": False}, "NUMERIC_REASONING_FAIL"),
        ({"allev": 1.0, "abstention_ok": False}, "ABSTENTION_ERROR"),
    ],
)
def test_single_tags(kwargs, tag):
    r = row(**kwargs)
    assert is_failure(r)
    assert classify(r) == tag


def test_success_is_not_failure():
    r = row(allev=1.0)
    assert not is_failure(r) and classify(r) is None


def test_tag_counts_in_precedence_order():
    rows = [{"failure_tag": "RETRIEVAL_MISS"}, {"failure_tag": "FILTER_CLIFF"},
            {"failure_tag": "RETRIEVAL_MISS"}, {}]
    assert list(tag_counts(rows).items()) == [("FILTER_CLIFF", 1), ("RETRIEVAL_MISS", 2)]


def test_diff_runs():
    a = [row("q1", 0.0, retrieved=["x", "gold"]), row("q2", 1.0, retrieved=["gold"]),
         row("q3", 0.0), row("q4", 1.0, retrieved=["x", "y", "gold"])]
    b = [row("q1", 1.0, retrieved=["gold"]), row("q2", 0.0, retrieved=["x"], failure_tag="RETRIEVAL_MISS"),
         row("q3", 0.0), row("q4", 1.0, retrieved=["x", "y", "gold"]), row("q5", 1.0)]
    d = diff_runs(a, b)
    assert d["fixed"] == ["q1"] and d["regressed"] == ["q2"] and d["persistent_misses"] == ["q3"]
    assert d["regressed_tags"] == {"RETRIEVAL_MISS": 1}
    assert d["promoted"] == [{"query_id": "q1", "rank_a": 2, "rank_b": 1}]
    assert d["demoted"] == [{"query_id": "q2", "rank_a": 1, "rank_b": None}]
    assert (d["n_common"], d["only_in_b"]) == (4, 1)


def test_audit_sample_stratified_and_deterministic():
    fails = [
        {"query_id": f"q{i}", "quantitative": i % 2 == 0,
         "gold_element_types": ["table" if i % 3 == 0 else "narrative"], "failure_tag": "RETRIEVAL_MISS"}
        for i in range(40)
    ]
    s1, s2 = audit_sample(fails, per_stratum=3), audit_sample(fails, per_stratum=3)
    assert s1 == s2 and len(s1) == 12
    assert all(r["verified_root_cause"] is None for r in s1)
    strata = {(r["slice"], r["gold_element_type"]) for r in s1}
    assert len(strata) == 4


def test_significance():
    a = [0.0] * 30
    b = [1.0] * 30
    assert paired_permutation_test(a, b, 2000) < 0.01
    assert paired_permutation_test(a, a, 2000) == 1.0
    lo, hi = bootstrap_ci([0.0, 0.0, 0.0], [1.0, 0.0, 1.0], 2000)
    assert 0.0 <= lo <= hi <= 1.0
    rows_a = [{"query_id": f"q{i}", "quantitative": i < 5, "metrics": {"m": 0.0}} for i in range(10)]
    rows_b = [{"query_id": f"q{i}", "quantitative": i < 5, "metrics": {"m": 1.0}} for i in range(10)]
    out = compare_runs(rows_a, rows_b, ["m"], 500, "quantitative")
    assert out["n_paired"] == 5 and out["metrics"]["m"]["delta"] == 1.0


def test_compare_runs_pairs_each_metric_on_queries_defining_it():
    # q1's references all failed mapping: it has coverage metrics but no chunk metrics
    rows_a = [{"query_id": "q0", "metrics": {"recall@10": 0.0, "cov@10": 0.0}},
              {"query_id": "q1", "metrics": {"cov@10": 0.0}}]
    rows_b = [{"query_id": "q0", "metrics": {"recall@10": 1.0, "cov@10": 1.0}},
              {"query_id": "q1", "metrics": {"cov@10": 0.0}}]
    out = compare_runs(rows_a, rows_b, ["recall@10", "cov@10"], 200)
    assert out["n_paired"] == 2
    assert out["metrics"]["recall@10"]["n_paired"] == 1
    assert out["metrics"]["recall@10"]["delta"] == 1.0
    assert out["metrics"]["cov@10"]["n_paired"] == 2
    assert out["metrics"]["cov@10"]["delta"] == 0.5


def test_tags_for_unmapped_and_partially_covered_references():
    r = row(excluded_evidence=[["q1:1", "unmapped"]], missing_evidence=["q1:0", "q1:1"])
    assert classify(r) == "MAPPING_ERROR"
    # a chunk of the reference reached the first stage, but the reference was never fully covered
    r = row(first_stage=["gold"], first_stage_missing_evidence=["q1:0"])
    assert classify(r) == "RETRIEVAL_MISS"
    r = row(first_stage=["gold"], reranked=True, first_stage_missing_evidence=["q1:0"])
    assert classify(r) == "RETRIEVAL_MISS"
    # first stage covered it completely; the reranker pushed part of it out of the top k
    r = row(first_stage=["gold"], reranked=True, first_stage_missing_evidence=[])
    assert classify(r) == "RERANKER_DROP"
