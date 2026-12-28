"""Bounded workflow: generate when evidence suffices, at most two reformulations, then abstain."""

from __future__ import annotations

import pytest

from finder_lab.cli import build_service, index_root
from finder_lab.config import load_config
from finder_lab.indexing.store import IndexBundle
from finder_lab.llm import LLMError, ScriptedLLMClient
from finder_lab.pipelines.workflow import (
    BoundedWorkflow,
    deterministic_reformulation,
    term_coverage,
)
from finder_lab.schemas import FilterSpec

UNANSWERABLE = "What is the zebra quantum flux capacitor yield for lunar mining?"


@pytest.fixture(scope="module")
def service(built):
    cfg = load_config(built["config_path"], {"generation": {"workflow": "bounded"}})
    return build_service(cfg, IndexBundle.load(index_root(cfg)))


def test_sufficient_evidence_generates(service):
    assert isinstance(service.workflow, BoundedWorkflow)
    res = service.run("How many employees did Zorbex have at the end of 2023?")
    assert res.trace == ["retrieve", "assess_evidence", "generate"]
    assert res.reformulations == []
    assert not res.generation.abstained and "12,400" in res.generation.answer
    assert res.latency_ms["total"] >= res.latency_ms["retrieve"]


def test_insufficient_evidence_reformulates_twice_then_abstains(service):
    res = service.run(UNANSWERABLE)
    assert res.trace.count("reformulate") == 2 and len(res.reformulations) == 2
    assert res.trace[-1] == "abstain" and res.trace.count("retrieve") == 3
    assert res.generation.abstained and res.generation.abstain_reason == "insufficient_evidence"
    assert res.generation.citations == []


def test_reformulation_cap_and_llm_reformulator(service):
    wf = BoundedWorkflow(service.pipeline, service.generator, max_reformulations=9)
    assert wf.max_reformulations == 2
    llm = ScriptedLLMClient(["zebra flux yield", LLMError("down")])
    wf = BoundedWorkflow(service.pipeline, service.generator, reformulator=llm)
    res = wf.run(UNANSWERABLE)
    assert res.reformulations[0] == "zebra flux yield"
    assert res.reformulations[1] == deterministic_reformulation(UNANSWERABLE, None, 2)
    assert len(llm.calls) == 2


def test_deterministic_reformulation_and_coverage():
    spec = FilterSpec(ticker="ZORB", fiscal_years=[2023], section_hint="Item 7")
    assert deterministic_reformulation("q", spec, 1) == "q"
    assert deterministic_reformulation("q", spec, 2) == "q ZORB 2023 Item 7"
    assert term_coverage("total revenues 2023", ["Total revenues grew"]) == pytest.approx(2 / 3)
    assert term_coverage("the of", ["x"]) == 0.0
