"""Retrieval pipeline behaviour on the built smoke index: hard filter, fallback, recall cliff."""

from __future__ import annotations

import pytest

from finder_lab.cli import index_root
from finder_lab.config import load_config
from finder_lab.evaluation.qrels import build_qrels
from finder_lab.evaluation.runner import per_query_row
from finder_lab.indexing.store import IndexAlignmentError, IndexBundle
from finder_lab.ingestion.prepare import load_gold, load_queries
from finder_lab.llm import ScriptedLLMClient
from finder_lab.retrieval.factory import ConfigError, build_filter_extractor, build_pipeline
from finder_lab.retrieval.filter_extractor import LLMFilterExtractor
from finder_lab.retrieval.reranker import TokenOverlapReranker
from finder_lab.schemas import FilterSpec


@pytest.fixture(scope="module")
def env(built):
    cfg = built["cfg"]
    bundle = IndexBundle.load(index_root(cfg))
    return cfg, bundle, build_pipeline(cfg, bundle)


def zorb(years, confidence="high"):
    return FilterSpec(ticker="ZORB", fiscal_years=years, confidence=confidence, source="test")


def test_hard_filter_restricts_candidates(env):
    cfg, bundle, pipe = env
    res = pipe.search("What were Zorbex total revenues in fiscal year 2023?", 5)
    assert res.filter_applied and not res.fallback_triggered
    assert res.filter_spec.ticker == "ZORB" and res.filter_years == [2023]
    assert res.candidate_pool == int((bundle.store.filing_ids == "ZORB_2023").sum())
    assert res.hits and all(h.chunk_id.startswith("ZORB_2023#") for h in res.hits)
    assert [h.rank for h in res.hits] == list(range(1, len(res.hits) + 1))


def test_empty_mask_triggers_fallback(env):
    _, _, pipe = env
    res = pipe.search("Zorbex revenue", 5, zorb([2019]))
    assert res.filter_applied and res.fallback_triggered and res.candidate_pool == 0
    assert res.hits  # unfiltered fallback still answers


def test_low_confidence_spec_is_not_applied(env):
    _, _, pipe = env
    res = pipe.search("revenue", 5, zorb([2023], confidence="medium"))
    assert not res.filter_applied and res.candidate_pool is None


def test_year_tolerance_widens_range(built, env):
    _, bundle, _ = env
    cfg = load_config(built["config_path"], {"filter": {"year_tolerance": 1}})
    res = build_pipeline(cfg, bundle).search("Zorbex revenue", 5, zorb([2022]))
    assert res.filter_years == [2022, 2023]


def test_recall_cliff_flagged(built, env):
    cfg, bundle, pipe = env
    q = next(q for q in load_queries(cfg) if q.query_id == "q0000002")
    qrels = build_qrels(load_gold(cfg), bundle.store.chunks, cfg.evaluation.qrels, [q.query_id])
    res = pipe.search(q.text, 10, zorb([2022]))  # gold evidence lives in the FY2023 filing
    assert res.filter_applied and not res.fallback_triggered
    row = per_query_row(q, res, qrels[q.query_id], bundle, cfg, reranked=False)
    assert row["recall_cliff"] is True
    assert row["failure_tag"] == "FILTER_CLIFF"
    ok = per_query_row(q, pipe.search(q.text, 10, zorb([2023])), qrels[q.query_id], bundle, cfg, False)
    assert ok["recall_cliff"] is False


def test_reranker_stage(env):
    cfg, bundle, _ = env
    pipe = build_pipeline(cfg, bundle, reranker=TokenOverlapReranker())
    res = pipe.search("How many employees did Zorbex have?", 5)
    assert res.hits[0].retriever.endswith(">token-overlap")
    assert len(res.first_stage_ids) >= len(res.hits)


def test_text_only_requires_plain_text_index(built, env):
    _, bundle, _ = env
    cfg = load_config(built["config_path"], {"filter": {"mode": "text_only"}})
    with pytest.raises(ConfigError):
        build_filter_extractor(cfg, bundle)
    mismatched = load_config(built["config_path"], {"index": {"text_field": "text", "name": bundle.root.name}})
    with pytest.raises(ConfigError):
        build_pipeline(mismatched, bundle)


def test_llm_primary_arm_selection(built, env):
    _, bundle, _ = env
    cfg = load_config(built["config_path"], {"filter": {"mode": "llm_primary"}})
    assert build_filter_extractor(cfg, bundle).source == "offline_rules"
    injected = build_filter_extractor(cfg, bundle, primary_llm=ScriptedLLMClient(["{}"]))
    assert isinstance(injected, LLMFilterExtractor) and injected.step_up is None


def test_index_alignment_guard(env):
    cfg, bundle, _ = env
    with pytest.raises(IndexAlignmentError):
        IndexBundle.create(bundle.root, bundle.manifest["chunks_dir"], "text")
