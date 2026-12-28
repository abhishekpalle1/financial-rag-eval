"""Query-time filter extraction: years, aliases, ambiguous tickers and the LLM arm's fallbacks."""

from __future__ import annotations

import json

import pytest
from conftest import REPO

from finder_lab.llm import LLMError, ScriptedLLMClient
from finder_lab.retrieval.filter_extractor import (
    AliasDictionary,
    DeterministicExtractor,
    LLMFilterExtractor,
    TextOnlyExtractor,
    element_type_hint,
    extract_years,
    section_hint,
)
from finder_lab.schemas import ElementType

COMPANIES = [
    ("ZORB", "Zorbex Corporation"),
    ("QNTX", "Quantix Holdings"),
    ("VLTA", "Voltaic Energy Inc"),
    ("CAT", "Caterpillar Inc"),
    ("T", "AT&T Inc"),
]


@pytest.fixture(scope="module")
def aliases():
    return AliasDictionary.build(COMPANIES, aliases_path=REPO / "configs" / "resources" / "ticker_aliases.yaml")


@pytest.fixture(scope="module")
def det(aliases):
    return DeterministicExtractor(aliases)


@pytest.mark.parametrize(
    ("text", "years"),
    [
        ("revenue for 2021-23", [2021, 2022, 2023]),
        ("in fiscal 2022 and FY21", [2021, 2022]),
        ("from 2019 to 2020", [2019, 2020]),
        ("between 2020 and 2035", [2020, 2035]),
        ("no years here, just 12,400 employees", []),
    ],
)
def test_extract_years(text, years):
    assert extract_years(text) == years


def test_hints():
    assert section_hint("What are the main risk factors?") == "Item 1A"
    assert section_hint("Any pending litigation?") == "Item 3"
    assert section_hint("Tell me a story") is None
    assert element_type_hint("How much revenue in 2023?") == ElementType.TABLE
    assert element_type_hint("Describe the business strategy") is None


def test_alias_dictionary_restricted_to_universe(aliases):
    assert dict(aliases.find("How did Zorbex do?")) == {"zorbex": "ZORB"}
    assert aliases.find("Quantix Holdings' revenue")[0][1] == "QNTX"
    aliases.add("Some Other Co", "NOPE")
    assert "some other co" not in aliases.aliases
    aliases.add("energy", "VLTA")  # generic word blocked
    assert "energy" not in aliases.aliases


def test_single_company_high_confidence(det):
    spec = det.extract("What were Zorbex total revenues in fiscal year 2023?")
    assert (spec.ticker, spec.fiscal_years, spec.confidence) == ("ZORB", [2023], "high")
    assert spec.element_type_hint == ElementType.TABLE
    assert det.extract("ZORB risk factors").ticker == "ZORB"


def test_ambiguous_ticker_needs_marker(det):
    assert det.extract("Does CAT face supply risks?").confidence == "medium"
    marked = det.extract("Does $CAT face supply risks?")
    assert (marked.ticker, marked.confidence) == ("CAT", "high")
    assert det.extract("Caterpillar (CAT) risks").confidence == "high"
    assert det.extract("What is T doing?").ticker is None  # single-letter bare ticker ignored


def test_multiple_companies_and_years_only(det):
    multi = det.extract("Compare Zorbex and Quantix revenue")
    assert multi.ticker is None and multi.confidence == "low"
    years_only = det.extract("Which company grew fastest in 2022?")
    assert years_only.ticker is None and years_only.confidence == "medium"
    assert TextOnlyExtractor().extract("Zorbex 2023").ticker is None


def _resp(**kw):
    return json.dumps({"ticker": None, "fiscal_years": [], "confidence": "low"} | kw)


def test_llm_valid_json(det):
    client = ScriptedLLMClient([_resp(ticker="zorb", fiscal_years=[2023, 1800], confidence="high")])
    spec = LLMFilterExtractor(client, det).extract("Zorbex revenue 2023")
    assert (spec.ticker, spec.fiscal_years, spec.confidence) == ("ZORB", [2023], "high")
    assert spec.source == "llm:scripted"
    assert client.calls[0]["json_schema"]["required"] == ["ticker", "fiscal_years", "confidence"]


def test_llm_code_fence_and_unknown_ticker(det):
    fenced = "```json\n" + _resp(ticker="Quantix Holdings", confidence="high") + "\n```"
    spec = LLMFilterExtractor(ScriptedLLMClient([fenced]), det).extract("q")
    assert (spec.ticker, spec.confidence) == ("QNTX", "medium")
    spec = LLMFilterExtractor(ScriptedLLMClient([_resp(ticker="XXXX", confidence="high")]), det).extract("q")
    assert (spec.ticker, spec.confidence) == (None, "low")


def test_llm_step_up_on_medium(det):
    primary = ScriptedLLMClient([_resp(ticker="ZORB", confidence="medium")], name="lite")
    step_up = ScriptedLLMClient([_resp(ticker="ZORB", confidence="high")], name="flash")
    spec = LLMFilterExtractor(primary, det, step_up=step_up).extract("Zorbex 2023")
    assert spec.source == "llm:flash" and spec.confidence == "high"
    assert len(step_up.calls) == 1


def test_llm_errors_fall_back(det):
    spec = LLMFilterExtractor(ScriptedLLMClient([LLMError("boom")]), det).extract("Zorbex revenue 2023")
    assert spec.source == "llm_error->deterministic:LLMError"
    assert spec.ticker == "ZORB"
    step_up = ScriptedLLMClient([_resp(ticker="VLTA", confidence="high")], name="flash")
    spec = LLMFilterExtractor(ScriptedLLMClient(["not json"]), det, step_up=step_up).extract("Voltaic")
    assert spec.source == "llm:flash" and spec.ticker == "VLTA"
    both_fail = LLMFilterExtractor(ScriptedLLMClient(["[1, 2"]), det, step_up=ScriptedLLMClient([LLMError("x")]))
    assert both_fail.extract("Voltaic capex").source.startswith("llm_error->deterministic:")
