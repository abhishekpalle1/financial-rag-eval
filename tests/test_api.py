"""FastAPI contract: /health, POST /query, request validation and graceful degradation."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from finder_lab.api.app import create_app
from finder_lab.cli import build_service, index_root
from finder_lab.generation.generator import DEGRADED_TEXT, GroundedGenerator
from finder_lab.generation.service import QueryService
from finder_lab.indexing.store import IndexBundle
from finder_lab.llm import ScriptedLLMClient
from finder_lab.utils.tokenization import RegexTokenizer

QUESTION = "How many employees did Zorbex have at the end of 2023?"


@pytest.fixture(scope="module")
def service(built):
    cfg = built["cfg"]
    return build_service(cfg, IndexBundle.load(index_root(cfg)))


@pytest.fixture(scope="module")
def client(service):
    return TestClient(create_app(service))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["n_chunks"] == 29 and body["llm"] == "offline-extractive"


def test_query_contract(client):
    r = client.post("/query", json={"query": QUESTION, "top_k": 3}, headers={"x-request-id": "abc123"})
    assert r.status_code == 200
    assert r.headers["x-request-id"] == "abc123"
    body = r.json()
    assert sorted(body) == ["abstained", "answer", "citations", "confidence", "latency_ms"]
    assert body["abstained"] is False and "12,400" in body["answer"]
    assert body["citations"] and body["citations"][0]["filing_id"] == "ZORB_2023"
    for key in ("chunk_id", "ticker", "fiscal_year", "section", "start", "end", "text"):
        assert key in body["citations"][0]
    assert body["latency_ms"]["total"] > 0 and "generate" in body["latency_ms"]
    assert 0.0 <= body["confidence"] <= 1.0


def test_hints_are_applied(client):
    r = client.post("/query", json={"query": "employees", "ticker_hint": "zorb", "fiscal_year_hint": 2023})
    assert r.status_code == 200
    assert all(c["filing_id"] == "ZORB_2023" for c in r.json()["citations"])
    assert r.headers["x-request-id"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "x" * 4001},
        {"query": "q", "top_k": 0},
        {"query": "q", "top_k": 21},
        {"query": "q", "fiscal_year_hint": 1800},
        {"query": "q", "top_k": "many"},
    ],
)
def test_validation_errors(client, payload):
    assert client.post("/query", json=payload).status_code == 422


def test_unanswerable_abstains(client):
    body = client.post("/query", json={"query": "zebra quantum flux capacitor lunar"}).json()
    assert body["abstained"] is True and body["confidence"] == 0.0


def test_timeout_returns_degraded_response(service):
    slow = ScriptedLLMClient(["late [Ref 1]."], delay_s=0.5)
    cfg = service.generator.cfg.model_copy(deep=True)
    cfg.llm.timeout_s = 0.05
    gen = GroundedGenerator(slow, cfg, service.pipeline.store, RegexTokenizer())
    client = TestClient(create_app(QueryService(service.pipeline, gen)))
    r = client.post("/query", json={"query": QUESTION})
    assert r.status_code == 200
    body = r.json()
    assert body["abstained"] is True and body["answer"] == DEGRADED_TEXT
    assert body["citations"]  # retrieved excerpts still returned


def test_unhandled_error_is_500_with_request_id(service):
    class Broken(QueryService):
        def run(self, *a, **k):
            raise RuntimeError("boom")

    client = TestClient(create_app(Broken(service.pipeline, service.generator)), raise_server_exceptions=False)
    r = client.post("/query", json={"query": "q"})
    assert r.status_code == 500 and r.json()["request_id"]
