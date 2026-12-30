"""Citations, runtime numeric grounding and the grounded generator's answer/abstention paths."""

from __future__ import annotations

import pytest

from finder_lab.cli import index_root
from finder_lab.config import GenerationConfig, LLMConfig
from finder_lab.generation.citations import citation_alignment, cited_sentence_ratio, parse_citations
from finder_lab.generation.generator import DEGRADED_TEXT, GroundedGenerator
from finder_lab.generation.numeric import extract_numbers, unsupported_numbers
from finder_lab.generation.prompts import SYSTEM_PROMPT, ContextItem
from finder_lab.indexing.store import IndexBundle
from finder_lab.llm import REFUSAL_TEXT, LLMRateLimitError, ScriptedLLMClient
from finder_lab.schemas import Hit
from finder_lab.utils.tokenization import RegexTokenizer


def test_parse_citations():
    text = "Revenue rose [Ref 1]. Margin fell [Ref 2, 3] and [Refs 3 and 4]. See [ref id: 5]."
    assert parse_citations(text) == [1, 2, 3, 4, 5]
    assert parse_citations("no citations") == []
    assert cited_sentence_ratio("A is true [Ref 1]. B is also true.") == 0.5


def item(ref_id, chunk_ids, supplied=None):
    return ContextItem(ref_id, chunk_ids[0], chunk_ids, "F", "T", 2023, None, "x", 1.0, 0, 1,
                       supplied_chunk_ids=supplied)


def test_citation_alignment():
    ctx = [item(1, ["a", "b"]), item(2, ["c"]), item(3, ["d"])]
    m = citation_alignment([1, 3, 9, 1], ctx, {"b", "z"})
    assert m["cited_refs"] == [1, 3, 9]  # deduplicated
    assert m["invalid_refs"] == [9] and m["aligned_refs"] == [1]
    assert m["n_cited"] == 3 and m["n_valid"] == 2
    assert m["citation_alignment"] == pytest.approx(1 / 3)  # invalid ID stays in the denominator
    assert citation_alignment([2], ctx, {"b"})["citation_alignment"] == 0.0  # no gold span
    none = citation_alignment([], ctx, {"b"})
    assert none["citation_alignment"] is None and none["n_cited"] == 0


def test_citation_alignment_ignores_trimmed_neighbour():
    # Gold chunk "b" was hydrated under Ref 1 but trimmed away before reaching the generator.
    ctx = [item(1, ["a", "b"], supplied=["a"])]
    assert citation_alignment([1], ctx, {"b"})["citation_alignment"] == 0.0
    assert citation_alignment([1], ctx, {"a"})["citation_alignment"] == 1.0


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("$4,210 million", [4.21e9]),
        ("(1,200)", [-1200.0]),
        ("grew 18.9% in 2023", [18.9]),
        ("$1.2 billion and 3.84", [1.2e9, 3.84]),
        ("in 2022 it was 2,022", [2022.0]),
    ],
)
def test_extract_numbers(text, values):
    assert [n.value for n in extract_numbers(text)] == pytest.approx(values)


def test_unsupported_numbers():
    ctx = "Net income 214 180 (in millions)"
    assert unsupported_numbers("Net income was $214 million [Ref 1].", ctx) == []
    assert unsupported_numbers("Net income grew 18.9% [Ref 1].", ctx) == ["18.9%"]
    assert unsupported_numbers("It had 99,999 staff.", "about 100 sites") == ["99,999"]
    assert unsupported_numbers("Revenue was $4.2 billion.", "Revenue 4,210 (in millions)") == []


@pytest.fixture(scope="module")
def store(built):
    return IndexBundle.load(index_root(built["cfg"])).store


def hits_for(store, needle):
    cid = next(c.chunk_id for c in store.chunks if needle in c.text)
    return [Hit(chunk_id=cid, score=1.0, rank=1, retriever="test")]


def gen(store, responses, timeout_s=5.0, **cfg):
    client = ScriptedLLMClient(responses) if not isinstance(responses, ScriptedLLMClient) else responses
    g = GenerationConfig(llm=LLMConfig(provider="offline_extractive", timeout_s=timeout_s), **cfg)
    return GroundedGenerator(client, g, store, RegexTokenizer()), client


def test_grounded_answer_with_citation(store):
    g, client = gen(store, ["Zorbex had approximately 12,400 full-time employees [Ref 1]."])
    res = g.generate("How many employees?", hits_for(store, "12,400 full-time"))
    assert not res.abstained and res.error is None
    assert [c.ref_id for c in res.citations] == [1]
    assert res.citations[0].ticker == "ZORB" and res.citations[0].fiscal_year == 2023
    assert res.unsupported_numbers == [] and res.confidence == 1.0
    assert client.calls[0]["system"] == SYSTEM_PROMPT
    assert "[Ref ID: 1 | Ticker: ZORB | FY: 2023 | Section: Item 1. Business]" in client.calls[0]["prompt"]


def test_ungrounded_number_lowers_confidence(store):
    g, _ = gen(store, ["Zorbex had 99,999 employees [Ref 1]."])
    res = g.generate("How many employees?", hits_for(store, "12,400 full-time"))
    assert res.unsupported_numbers == ["99,999"] and res.confidence == 0.5


@pytest.mark.parametrize(
    ("responses", "reason"),
    [
        ([REFUSAL_TEXT], "model_refusal"),
        (["Zorbex has employees [Ref 7]."], "no_valid_citations"),
        (["Zorbex has employees."], "no_valid_citations"),
    ],
)
def test_abstention_paths(store, responses, reason):
    g, _ = gen(store, responses)
    res = g.generate("How many employees?", hits_for(store, "12,400 full-time"))
    assert res.abstained and res.abstain_reason == reason
    assert res.answer == REFUSAL_TEXT and res.citations == []
    if responses[0].endswith("[Ref 7]."):
        assert res.invalid_refs == [7]


def test_no_evidence(store):
    g, client = gen(store, ["unused"])
    assert g.generate("q", []).abstain_reason == "no_evidence"
    g2, _ = gen(store, ["unused"], min_evidence_score=5.0)
    assert g2.generate("q", hits_for(store, "12,400")).abstain_reason == "no_evidence"
    assert client.calls == []


def test_timeout_degrades_gracefully(store):
    slow = ScriptedLLMClient(["late answer [Ref 1]."], delay_s=0.5)
    g, _ = gen(store, slow, timeout_s=0.05)
    res = g.generate("How many employees?", hits_for(store, "12,400 full-time"))
    assert res.abstain_reason == "llm_timeout" and res.error == "timeout"
    assert res.answer == DEGRADED_TEXT and res.citations  # excerpts still returned


def test_rate_limit_degrades_gracefully(store):
    g, _ = gen(store, [LLMRateLimitError("429")])
    res = g.generate("How many employees?", hits_for(store, "12,400 full-time"))
    assert res.abstain_reason == "llm_rate_limited" and res.error == "rate_limited"
    assert res.answer == DEGRADED_TEXT
